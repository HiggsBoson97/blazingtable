#!/usr/bin/env python3
"""P22-B — multi-photo MLX batching, 384 vs 512 100-ARW benchmark, and P21 R2 #7/#9 fixes.

CI-safe checks (no model weights, no MLX, no shoot corpus):
  * R2 #7: encode_rgba8_jpeg_base64 guards the JPEG base64 UTF8String pointer against nil
    before constructing std::string, and the translation unit still compiles clean.
  * R2 #9: format_cull_report_json resolves each frame's decision through an O(1) path
    index instead of an O(N^2) scan. A probe linked against the real core library proves
    identical keys/order/first-duplicate-wins decisions and linear scaling at N=2000/8000.
  * tools/decide_worker.py batch_infer: validated contract, deterministic per-item output
    ordering, per-item error isolation, caps (items/tokens/weights), fallback, non-finite and
    MAX_ASSET_BYTES guards, single-photo infer backward compatibility, banned-model absence.
  * DecideRuntime.forward_batch: padded batch rows equal single-photo rows under a numpy fake.

Optional live checks (only when the verified Q8 bundle, MLX venv and preview thumbnails exist):
  * the resident helper answers ping/infer/batch_infer/status/evict/shutdown, isolates a bad
    item, and reports bounded max |delta p| against single-photo infer.
  * when the 100-frame .ARW corpus is also present: real .ARW telemetry plus an MLX Q8
    matrix (sequential vs batched x 384 vs 512) under nice -n 10, reporting photos/s,
    p50/p95 ms/photo, peak RSS/Metal, parity and keeper/burst-winner agreement.
"""
from __future__ import annotations

import base64
import importlib.util
import json
import math
import os
import re
import shutil
import statistics
import struct
import subprocess
import sys
import tempfile
import time
import zlib
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent.parent
WORKER_PATH = ROOT / "tools" / "decide_worker.py"
SCENE_H = ROOT / "src" / "core" / "scene_intel.h"
SCENE_MM = ROOT / "src" / "core" / "scene_intel.mm"
P21_TEST = ROOT / "tests" / "test_p21_decide_runtime.py"
BUILD = ROOT / "build"
CORE = BUILD / "libblazingtable_core.a"
LIBRAW = BUILD / "third_party" / "libraw" / "libblazingtable_libraw.a"
METALLIB = BUILD / "spatial_kernels.metallib"
LIVE_ROOT = Path("/tmp") / "bt-p21-step0"
OUT_ROOT = Path(tempfile.gettempdir()) / "bt_p22"
REPO_NAME = ROOT.parent.parent / "blazingtable" / "bench" / "corpus" / "sony-a7ii-random-100"
CORPUS_CANDIDATES = (ROOT / "bench" / "corpus" / "sony-a7ii-random-100", REPO_NAME)
FRAMEWORKS = ("Foundation", "Metal", "MetalPerformanceShaders", "MetalKit", "CoreGraphics",
              "ImageIO", "CoreImage", "CoreVideo", "CoreML", "Vision", "Accelerate",
              "UniformTypeIdentifiers", "QuartzCore", "AppKit")
BANNED_MODELS = ("depth anything", "depth-anything", "depth_anything", "depthanything",
                 "clipmodel", "clipvision", "openai/clip", "lfm3", "lfm-3", "liquidai",
                 "liquid-ai", "lfm2-vl", "lfm2_vl")

PASS, FAIL = 0, 0
SKIPS: list = []


def check(name: str, ok: bool, detail: str = "") -> bool:
    global PASS, FAIL
    if ok:
        PASS += 1
        print(f"[PASS] {name}" + (f": {detail}" if detail else ""), flush=True)
    else:
        FAIL += 1
        print(f"[FAIL] {name}" + (f": {detail}" if detail else ""), flush=True)
    return bool(ok)


def skip(name: str, reason: str) -> None:
    SKIPS.append(name)
    print(f"[SKIP] {name}: {reason}", flush=True)


def run(args, timeout: int = 300, cwd: Path | None = None, env: dict | None = None):
    full_env = os.environ.copy()
    if env:
        full_env.update(env)
    try:
        return subprocess.run([str(a) for a in args], capture_output=True, text=True,
                              timeout=timeout, cwd=str(cwd or ROOT), env=full_env)
    except subprocess.TimeoutExpired as exc:
        return SimpleNamespace(returncode=124, stdout="", stderr=f"timeout: {exc}")


def load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def load_worker():
    return load_module(WORKER_PATH, "decide_worker_p22")


def load_p21_helpers():
    return load_module(P21_TEST, "test_p21_helpers")


def compile_probe(source: str, name: str, timeout: int = 300):
    """Compiles one Objective-C++ probe against the built core lib; returns (binary, error)."""
    clang = shutil.which("clang++")
    if clang is None:
        return None, "clang++ unavailable"
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    workdir = Path(tempfile.mkdtemp(prefix=name + "-", dir=str(OUT_ROOT)))
    src = workdir / (name + ".mm")
    src.write_text(source, encoding="utf-8")
    binary = workdir / name
    turbojpeg = Path("/opt/homebrew/opt/jpeg-turbo/lib")
    cmd = [clang, "-std=c++20", "-O2", "-fno-fast-math", "-fobjc-arc", "-I", str(ROOT / "src"),
           "-I", str(BUILD), str(src), str(CORE), str(LIBRAW)]
    if turbojpeg.is_dir():
        cmd += ["-L", str(turbojpeg), f"-Wl,-rpath,{turbojpeg}"]
    cmd += ["-lturbojpeg", "-lz", "-lcompression"]
    for fw in FRAMEWORKS:
        cmd += ["-framework", fw]
    cmd += ["-o", str(binary)]
    proc = run(cmd, timeout=timeout)
    if proc.returncode != 0:
        return None, (proc.stderr or proc.stdout)[-1200:]
    return binary, ""


REPORT_PROBE_SRC = r"""#include "core/scene_intel.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <string>
#include <vector>

static const char kFlagCycle[5][8] = {"pick", "reject", "review", "review", "review"};

int main(int argc, char** argv) {
  const int n = argc > 1 ? std::atoi(argv[1]) : 2000;
  const char* report_path = argc > 2 && argv[2][0] ? argv[2] : nullptr;
  const int repeats = argc > 3 ? std::atoi(argv[3]) : 3;
  std::vector<bt::CullResult> results;
  results.reserve(size_t(n));
  for (int i = n - 1; i >= 0; --i) {
    bt::CullResult r;
    r.path = "frame-" + std::to_string(i) + ".ARW";
    r.ok = true;
    r.backend = "imageio-rgb";
    r.cull_score = float(i % 97);
    r.pick_flag = (i % 3 == 0) ? "pick" : (i % 3 == 1 ? "review" : "reject");
    r.ms = 1.5;
    r.cpu_ms = 1.0;
    results.push_back(r);
  }
  std::vector<bt::CullDecisionOutput> decisions;
  decisions.reserve(size_t(n) + 1);
  for (int i = 0; i < n; ++i) {
    bt::CullDecisionOutput d;
    d.path = "frame-" + std::to_string(i) + ".ARW";
    d.burst_id = "burst-" + std::to_string(i / 3);
    d.is_burst_winner = (i % 3 == 0);
    d.composite_score = float(i % 101) * 0.5f;
    d.decision_mode = (i % 2 == 0) ? "hybrid_decisional" : "telemetry_only";
    d.flag = kFlagCycle[i % 5];
    d.star_rating = i % 6;
    d.color_label = (i % 4 == 0) ? "Green" : "";
    d.unresolved_review = (i % 7 == 0);
    decisions.push_back(d);
  }
  bt::CullDecisionOutput dup;
  dup.path = "frame-0.ARW";
  dup.flag = "reject";
  dup.composite_score = 999.0f;
  dup.burst_id = "burst-dup";
  dup.decision_mode = "duplicate_must_lose";
  decisions.push_back(dup);
  std::map<std::string, bt::CullFrameExtras> extras;
  bt::CullFrameExtras ex;
  ex.has_decisional = true;
  ex.keeper_score_1_10 = 6.5f;
  extras["frame-1.ARW"] = ex;
  bt::CullPolicyOptions opts;
  std::vector<double> times;
  std::string report;
  for (int rep = 0; rep < repeats; ++rep) {
    auto t0 = std::chrono::steady_clock::now();
    report = bt::format_cull_report_json(results, 1234.5, decisions, opts, extras, nullptr);
    auto t1 = std::chrono::steady_clock::now();
    times.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
  }
  if (report_path) {
    FILE* f = std::fopen(report_path, "wb");
    if (!f) return 2;
    std::fwrite(report.data(), 1, report.size(), f);
    std::fclose(f);
  }
  std::sort(times.begin(), times.end());
  std::printf("{\"n\":%d,\"bytes\":%zu,\"ms_min\":%.3f,\"ms_median\":%.3f,\"ms_max\":%.3f}\n",
              n, report.size(), times.front(), times[repeats / 2], times.back());
  return 0;
}
"""


def test_r2_7_utf8_guard() -> None:
    """R2 #7: the JPEG base64 UTF8String pointer is nil-guarded before std::string."""
    source = SCENE_MM.read_text(encoding="utf-8")
    anchor = source.find("base64EncodedStringWithOptions")
    check("scene_intel_has_jpeg_base64_encoder", anchor >= 0, "base64EncodedStringWithOptions missing")
    if anchor >= 0:
        window = source[anchor - 400:anchor + 400]
        check("r2_7_guards_b64_nil",
              "NSString* b64 = [(NSData*)data base64EncodedStringWithOptions:0];" in window
              and "const char* utf8 = b64 ? [b64 UTF8String] : nullptr;" in window)
        check("r2_7_constructs_from_guarded_utf8", "if (utf8) out = std::string(utf8);" in window)
        check("r2_7_no_unguarded_utf8_std_string",
              not re.search(r"std::string\(\s*\[\[\s*\(NSData\*\)data\s+base64EncodedStringWithOptions", window))
    clang = shutil.which("clang++")
    if clang is None:
        skip("scene_intel_syntax_compile", "clang++ unavailable")
    else:
        proc = run([clang, "-std=c++20", "-fobjc-arc", "-fno-fast-math", "-I", str(ROOT / "src"),
                    "-fsyntax-only", str(SCENE_MM)], timeout=300)
        check("scene_intel_syntax_compile", proc.returncode == 0, (proc.stderr or "")[-300:])


def test_r2_9_linear_report() -> None:
    """R2 #9: O(1) per-frame decision lookup with identical output and linear scaling."""
    header = SCENE_H.read_text(encoding="utf-8")
    source = SCENE_MM.read_text(encoding="utf-8")
    anchor = source.find("std::string format_cull_report_json")
    check("report_json_function_present", anchor >= 0)
    if anchor >= 0:
        window = source[anchor:anchor + 6000]
        check("r2_9_uses_unordered_map_index",
              "std::unordered_map<std::string, const CullDecisionOutput*> decision_by_path;" in window)
        check("r2_9_first_declared_decision_wins", "decision_by_path.emplace(d.path, &d);" in window)
        items_loop = window[window.find("std::unordered_map"):]
        check("r2_9_no_linear_decision_scan_in_item_loop",
              "for (const auto& d : decisions) {\n      if (d.path == results[i].path)" not in items_loop)
        check("r2_9_emitter_order_and_keys_untouched",
              'os << "  \\"items\\": [\\n";' in items_loop
              and "emit_cull_item_json(os, results[i], decision, extras);" in items_loop)
    check("r2_9_header_declares_report", "format_cull_report_json" in header)
    if not CORE.is_file() or not LIBRAW.is_file():
        check("core_lib_available_for_probe", False, "build artifacts missing; run make build")
        return
    binary, err = compile_probe(REPORT_PROBE_SRC, "p22_report_probe")
    check("report_probe_compiles", binary is not None, err[-400:])
    if binary is None:
        return
    report_path = OUT_ROOT / "p22_report_n2000.json"
    proc = run([binary, "2000", report_path, "5"], timeout=120)
    check("report_probe_n2000_runs", proc.returncode == 0, (proc.stderr or "")[-200:])
    if proc.returncode != 0:
        return
    timing_2000 = json.loads(proc.stdout.strip().splitlines()[-1])
    report = json.loads(report_path.read_text(encoding="utf-8"))
    check("report_json_count_and_keys",
          report.get("count") == 2000 and report.get("policy") == "p21-decisional-cull"
          and set(report.keys()) == {"ok", "policy", "strictness", "decision_mode", "count", "total_ms",
                                     "ms_per_image", "cpu_ms_total", "cull_to_target", "summary",
                                     "policy_summary", "items"},
          str(sorted(report.keys())))
    items = report.get("items", [])
    flags = ("pick", "reject", "review", "review", "review")
    mismatches = []
    for index, item in enumerate(items):
        i = 1999 - index
        expected = {
            "path": f"frame-{i}.ARW",
            "flag": flags[i % 5],
            "composite_score": float(i % 101) * 0.5,
            "burst_policy_id": f"burst-{i // 3}",
            "is_burst_winner": i % 3 == 0,
            "decision_mode": "hybrid_decisional" if i % 2 == 0 else "telemetry_only",
            "star_rating": i % 6,
            "color_label": "Green" if i % 4 == 0 else "",
            "unresolved_review": i % 7 == 0,
        }
        for key, want in expected.items():
            got = item.get(key)
            if isinstance(want, float):
                ok = got is not None and abs(float(got) - want) < 1e-3
            else:
                ok = got == want
            if not ok:
                mismatches.append((item.get("path"), key, got, want))
                break
        if len(mismatches) > 3:
            break
    check("r2_9_report_matches_first_decision_per_path_order_and_values", not mismatches,
          str(mismatches[:3]))
    check("r2_9_duplicate_decision_loses_to_first",
          items[-1]["path"] == "frame-0.ARW" and items[-1]["flag"] == "pick"
          and abs(float(items[-1]["composite_score"])) < 1e-6
          and items[-1]["burst_policy_id"] == "burst-0")
    extras_item = next((item for item in items if item["path"] == "frame-1.ARW"), None)
    check("r2_9_extras_by_path_unchanged",
          extras_item is not None and abs(float(extras_item.get("keeper_score_1to10", 0)) - 6.5) < 1e-4)
    proc8000 = run([binary, "8000", "", "5"], timeout=120)
    check("report_probe_n8000_runs", proc8000.returncode == 0, (proc8000.stderr or "")[-200:])
    if proc8000.returncode == 0:
        timing_8000 = json.loads(proc8000.stdout.strip().splitlines()[-1])
        ms_2000 = float(timing_2000["ms_median"])
        ms_8000 = float(timing_8000["ms_median"])
        per_item_2000 = ms_2000 / 2000.0
        per_item_8000 = ms_8000 / 8000.0
        growth = per_item_8000 / per_item_2000 if per_item_2000 > 0 else float("inf")
        check("report_n2000_under_50ms", ms_2000 < 50.0, f"{ms_2000:.2f} ms")
        check("report_n8000_under_200ms", ms_8000 < 200.0, f"{ms_8000:.2f} ms")
        check("report_scaling_is_linear_not_quadratic",
              growth < 2.0 and (ms_8000 / ms_2000 if ms_2000 > 0 else 99) < 8.0,
              f"per-item x{growth:.2f}, total x{ms_8000 / ms_2000:.2f} (quadratic would be ~4x per item)")
    print(f"[INFO] format_cull_report_json N=2000 median {timing_2000['ms_median']} ms, "
          f"N=8000 median {timing_8000['ms_median'] if proc8000.returncode == 0 else float('nan')} ms",
          flush=True)


def test_worker_contract(worker) -> None:
    """Static contract of tools/decide_worker.py after the P22 batching addition."""
    source = WORKER_PATH.read_text(encoding="utf-8")
    check("worker_batch_item_cap_4", worker.MAX_BATCH_ITEMS == 4, str(worker.MAX_BATCH_ITEMS))
    check("worker_batch_token_cap_8192", worker.MAX_BATCH_TOKENS == 8192, str(worker.MAX_BATCH_TOKENS))
    check("worker_batch_weight_cap_under_1_5gb",
          worker.MAX_BATCH_WEIGHTS_MB <= 1536.0, str(worker.MAX_BATCH_WEIGHTS_MB))
    check("worker_parity_bound_declared_and_bounded",
          0.0 < worker.PARITY_MAX_DELTA_P <= 0.02, str(worker.PARITY_MAX_DELTA_P))
    check("worker_exposes_batch_infer_rpc",
          callable(getattr(worker, "batch_infer", None))
          and callable(getattr(worker.DecideRuntime, "forward_batch", None))
          and callable(getattr(worker.DecideRuntime, "pad_token_id", None)))
    check("worker_model_is_hs_decide_1_flash",
          worker.MODEL_ID == "hs-decide-1-flash" and worker.MODEL_BACKEND == "mlx-q8")
    lowered = source.lower()
    banned_hits = [token for token in BANNED_MODELS if token in lowered]
    check("worker_excludes_banned_models", not banned_hits, ", ".join(banned_hits))
    check("worker_zero_token_contract_intact",
          '"output_tokens": 0' in source and ".generate(" not in source and "mx.generate" not in source)
    check("worker_asset_and_nonfinite_guards_intact",
          "MAX_ASSET_BYTES = 32 * 1024 * 1024" in source
          and "def softmax" in source
          and "option logits contain a NaN or infinite value" in source
          and "option logits do not normalise to a finite distribution" in source
          and "data_base64 is over the" in source)
    max_encoded = 4 * ((worker.MAX_ASSET_BYTES + 2) // 3) + 4
    try:
        worker.decode_base64("A" * (max_encoded + 8))
        rejected = False
    except worker.RequestError:
        rejected = True
    check("worker_decode_base64_size_guard_still_rejects", rejected)
    nonfinite_rejected = True
    for bad in ([], [0.0, float("nan")], [float("-inf"), 1.0], [0.0, float("inf")]):
        try:
            worker.softmax(bad)
            nonfinite_rejected = False
        except worker.ForwardError:
            pass
    check("worker_softmax_still_rejects_nonfinite_and_empty", nonfinite_rejected)


def test_forward_batch_padding() -> None:
    """forward_batch right-pads, masks padding and keeps each row identical to a single forward."""
    try:
        import numpy as np
    except Exception as exc:
        skip("forward_batch_padding_probe", f"numpy unavailable: {exc}")
        return
    worker = load_worker()

    class FakeMx:
        float32 = np.float32

        def array(self, value, dtype=None):
            return np.asarray(value, dtype=dtype)

        def eval(self, value):
            return value

    class FakeLanguageModel:
        def __init__(self, log):
            self.log = log

        def __call__(self, ids_mx, inputs_embeds=None, position_ids=None):
            self.log.append({"language_call": True,
                             "ids_shape": np.asarray(ids_mx).shape,
                             "embeds_shape": np.asarray(inputs_embeds).shape,
                             "position_shape": np.asarray(position_ids).shape})
            return np.asarray(inputs_embeds)

    class FakeLanguage:
        def __init__(self, log):
            self.model = FakeLanguageModel(log)

    class FakeModel:
        def __init__(self):
            self.records = []
            self.language_model = FakeLanguage(self.records)

        def get_input_embeddings(self, ids_mx, pixel_values=None, image_grid_thw=None, **kwargs):
            ids = np.asarray(ids_mx)
            mask = kwargs.get("mask")
            batch, width = ids.shape
            kept = np.ones((batch, width), dtype=np.int64) if mask is None else np.asarray(mask)
            positions = np.cumsum(kept, axis=1) - 1
            emb = np.zeros((batch, width, 6), dtype=np.float32)
            for t in range(width):
                emb[:, t, 0] = ids[:, t] * 0.01
                emb[:, t, 1] = kept[:, t]
                emb[:, t, 2] = positions[:, t] * 0.001
                emb[:, t, 3] = 1.0 if pixel_values is not None else 0.0
                emb[:, t, 4] = 0.5 if image_grid_thw is not None else 0.0
            self.records.append({
                "ids_shape": ids.shape,
                "mask": kept.tolist(),
                "pixel_rows": None if pixel_values is None else len(np.asarray(pixel_values)),
                "grid_rows": None if image_grid_thw is None else len(np.asarray(image_grid_thw)),
            })
            position_ids = np.where(kept == 0, 1, positions)
            return SimpleNamespace(inputs_embeds=emb, position_ids=position_ids)

    runtime = worker.DecideRuntime(Path("mock-model"), 8, [])
    runtime.mx = FakeMx()
    runtime.model = FakeModel()
    runtime.cls_rows = (np.arange(180, dtype=np.float32).reshape(30, 6) * 0.01)
    runtime.resident = True
    runtime.vision_ids = (248053, 248056, 248054)
    runtime.tokenizer = None
    item0 = {"ids": [5, 6, 7, 8], "slots": [0, 3], "pixel_values": [[1.0, 2.0], [3.0, 4.0]],
             "grid": [[1, 4, 4]], "question_defs": []}
    item1 = {"ids": [9, 10, 11, 12, 13, 14, 11], "slots": [2, 6], "pixel_values": [[5.0, 6.0], [7.0, 8.0]],
             "grid": [[1, 4, 4], [1, 4, 4]], "question_defs": []}
    single0 = [runtime.forward(item0["ids"], item0["pixel_values"], item0["grid"], item0["slots"])]
    single1 = [runtime.forward(item1["ids"], item1["pixel_values"], item1["grid"], item1["slots"])]
    single_records = list(runtime.model.records[-2:])
    runtime.model.records.clear()
    batched = runtime.forward_batch([item0, item1])
    batch_records = list(runtime.model.records)
    check("forward_batch_returns_one_row_set_per_item", len(batched) == 2, str(len(batched)))
    check("forward_batch_rows_match_single_padded_item0",
          len(batched[0]) == len(single0[0])
          and np.allclose(np.asarray(batched[0]), np.asarray(single0[0]), atol=1e-6))
    check("forward_batch_rows_match_single_unpadded_item1",
          len(batched[1]) == len(single1[0])
          and np.allclose(np.asarray(batched[1]), np.asarray(single1[0]), atol=1e-6))
    embed_record = next(rec for rec in batch_records if "mask" in rec)
    check("forward_batch_pads_to_longest_row",
          embed_record["ids_shape"] == (2, 7), str(embed_record["ids_shape"]))
    check("forward_batch_masks_right_padding",
          embed_record["mask"] == [[1, 1, 1, 1, 0, 0, 0], [1, 1, 1, 1, 1, 1, 1]],
          str(embed_record["mask"]))
    check("forward_batch_concatenates_images_in_row_order",
          embed_record["pixel_rows"] == len(item0["pixel_values"]) + len(item1["pixel_values"])
          and embed_record["grid_rows"] == len(item0["grid"]) + len(item1["grid"]),
          str(embed_record))
    single_batch = runtime.forward_batch([item0])
    check("forward_batch_single_item_delegates_to_forward",
          len(single_batch) == 1
          and np.allclose(np.asarray(single_batch[0]), np.asarray(single0[0]), atol=1e-6))
    single_mask_record = next(rec for rec in reversed(runtime.model.records) if "mask" in rec)["mask"]
    check("forward_batch_single_item_has_no_mask_kwarg",
          single_mask_record == [[1, 1, 1, 1]], str(single_mask_record))


class MockMx:
    def __init__(self):
        self.peak = 0.0
        self.cleared = 0

    def reset_peak_memory(self):
        self.peak = 0.0

    def get_peak_memory(self):
        return self.peak

    def get_active_memory(self):
        return self.peak

    def clear_cache(self):
        self.cleared += 1


GRID_CODE = {"ok": 4, "nan": 5, "raise": 6}


class MockRuntime:
    """Duck-typed DecideRuntime for mocked batch_infer tests (no MLX, no Pillow)."""

    def __init__(self, worker, tokenizer):
        self.worker = worker
        self.tokenizer = tokenizer
        self.table = worker.CodeTable(tokenizer)
        self.cls_ids = worker.classifier_ids(tokenizer)
        self.columns = {int(token): index for index, token in enumerate(self.cls_ids)}
        self.mx = MockMx()
        self.resident = True
        self.bits = 8
        self.asset_roots = []
        self.weights_mb = 1148.0
        self.requests = 0
        self.batches = 0
        self.last_latency_ms = 0.0
        self.last_input_tokens = 0
        self.output_tokens_total = 0
        self.peak_metal_mb = 0.0
        self.model_dir = Path("mock-model")
        self.vision_ids = ()
        self.forward_calls = []
        self.forward_batch_calls = []
        self.forward_batch_fail = False

    def load_model(self):
        return None

    def pad_token_id(self):
        return 0

    def rows_from(self, seed, count, tag):
        if tag == "raise":
            raise self.worker.ForwardError("simulated item forward failure")
        rows = []
        base = 0.2 + seed
        for _ in range(count):
            row = [base + 0.05 * j for j in range(len(self.cls_ids))]
            if tag == "nan":
                row[0] = float("nan")
            rows.append(row)
        return rows

    def forward_batch(self, prepared):
        self.forward_batch_calls.append([len(item["ids"]) for item in prepared])
        if self.forward_batch_fail:
            raise RuntimeError("simulated padded failure")
        out = []
        for item in prepared:
            self.mx.peak = 1.9e9
            out.append(self.rows_from(item.get("seed", 0.0), len(item["question_defs"]),
                                      item.get("tag", "ok")))
        return out

    def forward(self, ids, pixel_values, grid, slots):
        self.forward_calls.append(len(ids))
        seed = float(pixel_values[0][0]) if pixel_values and pixel_values[0] else 0.0
        code = int(grid[0][2]) if grid and len(grid[0]) > 2 else 4
        tag = {4: "ok", 5: "nan", 6: "raise"}.get(code, "ok")
        self.mx.peak = 1.9e9
        return self.rows_from(seed, len(slots), tag)


def make_fake_prepare(worker):
    """Deterministic stand-in for prepare_inputs: no Pillow, no image decoding."""

    def fake_prepare(runtime, request, long_side):
        state = request.get("state") if isinstance(request.get("state"), dict) else {}
        assets = request.get("assets")
        if not isinstance(assets, dict) or not assets:
            raise worker.RequestError("a decisional request needs at least one image asset")
        defs = worker.typed_questions(request.get("questions"), runtime.table)
        seed = float(state.get("seed", 0.0))
        tag = str(state.get("tag", "ok"))
        ids_len = int(state.get("ids_len", 6 + len(defs)))
        mentions = max(1, len(assets))
        code = GRID_CODE.get(tag, 4)
        return {
            "ids": [100 + i for i in range(ids_len)],
            "slots": [0] * len(defs),
            "pixel_values": [[seed, 0.0]] + [[0.0, 0.0]] * (mentions - 1),
            "grid": [[1, 4, code]] + [[1, 4, 4]] * (mentions - 1),
            "question_defs": defs,
            "input_tokens": ids_len + 4 * mentions,
            "image_tokens": 4 * mentions,
            "text_tokens": ids_len,
            "long_side": long_side,
            "seed": seed,
            "tag": tag,
        }

    return fake_prepare


def mock_request(p21, seed=0.0, tag="ok", ids_len=None, assets=None, questions=None):
    state = {"photo": "img-0", "seed": seed, "tag": tag}
    if ids_len is not None:
        state["ids_len"] = ids_len
    return {
        "state": state,
        "questions": questions if questions is not None else p21.sample_questions(),
        "assets": {"img-0": {"type": "image"}, "img-1": {"type": "image"}} if assets is None else assets,
    }


def test_batch_infer_mocked(worker, p21) -> None:
    """batch_infer contract: parity with infer, isolation, caps, fallback, determinism."""
    tokenizer = p21.FakeTokenizer()
    runtime = MockRuntime(worker, tokenizer)
    original_prepare = worker.prepare_inputs
    worker.prepare_inputs = make_fake_prepare(worker)
    meta = {"checkpoint_commit": worker.CHECKPOINT_COMMIT}
    try:
        reqs = [mock_request(p21, seed=0.1 * i) for i in range(3)]
        singles = [worker.infer(runtime, {"request": request}, meta) for request in reqs]
        check("mock_infer_backward_compatible",
              all(r["ok"] and r["usage"]["output_tokens"] == 0 for r in singles)
              and all(set(r["answers"]) == {"blur", "keeper", "best_crop"} for r in singles),
              str(singles[0].get("usage")))
        batch_payload = {"items": [{"id": f"p{i}", "request": request} for i, request in enumerate(reqs)]}
        batch = worker.batch_infer(runtime, batch_payload, meta)
        check("batch_top_level_contract",
              batch["ok"] is True and batch["count"] == 3 and batch["ok_count"] == 3
              and batch["failed_count"] == 0 and batch["batch_mode"] == "batched"
              and batch["batch_size"] == 3 and batch["padded_tokens"] == 27
              and batch["max_batch_items"] == worker.MAX_BATCH_ITEMS
              and batch["max_batch_tokens"] == worker.MAX_BATCH_TOKENS
              and batch["parity_bound_p"] == worker.PARITY_MAX_DELTA_P
              and batch["usage"]["output_tokens"] == 0,
              json.dumps({k: batch[k] for k in ("count", "ok_count", "batch_mode", "padded_tokens")}))
        check("batch_item_ids_and_indexes_deterministic",
              [item["index"] for item in batch["items"]] == [0, 1, 2]
              and [item["id"] for item in batch["items"]] == ["p0", "p1", "p2"])
        item_keys_ok = True
        parity_ok = True
        max_delta = 0.0
        for index, item in enumerate(batch["items"]):
            single = singles[index]
            if set(item.keys()) - {"index", "id"} != set(single.keys()):
                item_keys_ok = False
            if item["answers"] != single["answers"] or item["routes"] != single["routes"]:
                parity_ok = False
            for qid, dist in single["distributions"].items():
                for key, value in dist.items():
                    max_delta = max(max_delta, abs(value - item["distributions"][qid][key]))
            if item["usage"] != single["usage"] or item["long_side"] != single["long_side"]:
                parity_ok = False
        check("batch_item_keys_match_single_infer_shape", item_keys_ok)
        check("batch_item_parity_matches_single_infer_mocked", parity_ok
              and max_delta <= worker.PARITY_MAX_DELTA_P, f"max|delta p|={max_delta:.9f}")
        check("batch_usage_totals_match_item_sum",
              batch["usage"]["input_tokens"] == sum(i["usage"]["input_tokens"] for i in batch["items"])
              and batch["usage"]["image_tokens"] == sum(i["usage"]["image_tokens"] for i in batch["items"])
              and batch["usage"]["text_tokens"] == sum(i["usage"]["text_tokens"] for i in batch["items"]))
        check("batch_counters_track_requests_and_batches",
              runtime.requests == 6 and runtime.batches == 1 and runtime.last_input_tokens > 0,
              f"requests={runtime.requests} batches={runtime.batches}")
        again = worker.batch_infer(runtime, batch_payload, meta)
        check("batch_repeat_is_deterministic",
              [entry["answers"] for entry in again["items"]] == [entry["answers"] for entry in batch["items"]]
              and [entry["distributions"] for entry in again["items"]]
              == [entry["distributions"] for entry in batch["items"]])

        isolation_payload = {
            "items": [
                {"id": "ok0", "request": reqs[0]},
                {"id": "bad_assets", "request": mock_request(p21, assets={})},
                {"id": "bad_side", "request": reqs[1], "long_side": 4},
                {"id": "ok1", "request": reqs[2]},
            ]
        }
        isolated = worker.batch_infer(runtime, isolation_payload, meta)
        errors = [item for item in isolated["items"] if not item["ok"]]
        oks = [item for item in isolated["items"] if item["ok"]]
        check("batch_error_isolation_counts",
              isolated["ok"] is True and isolated["count"] == 4 and isolated["ok_count"] == 2
              and isolated["failed_count"] == 2 and isolated["batch_size"] == 2,
              json.dumps({k: isolated[k] for k in ("count", "ok_count", "failed_count", "batch_size")}))
        check("batch_error_isolation_indexes_and_ids_preserved",
              [item["index"] for item in isolated["items"]] == [0, 1, 2, 3]
              and [item.get("id") for item in isolated["items"]] == ["ok0", "bad_assets", "bad_side", "ok1"])
        check("batch_error_isolation_codes",
              [item["code"] for item in errors] == ["BAD_REQUEST", "BAD_REQUEST"]
              and all("answers" not in item for item in errors)
              and [item["id"] for item in oks] == ["ok0", "ok1"])
        check("batch_error_isolation_answers_match_singles",
              oks[0]["answers"] == singles[0]["answers"] and oks[1]["answers"] == singles[2]["answers"])
        bad_kind_resp = worker.batch_infer(runtime, {"items": [
            {"id": "bad_kind", "request": mock_request(
                p21, questions={"box": {"type": "box", "instructions": "where?"}})},
            {"id": "ok", "request": reqs[0]},
        ]}, meta)
        check("batch_bad_question_kind_isolated",
              bad_kind_resp["items"][0]["ok"] is False
              and bad_kind_resp["items"][0]["code"] == "BAD_REQUEST"
              and bad_kind_resp["items"][1]["ok"] is True
              and bad_kind_resp["items"][1]["answers"] == singles[0]["answers"])

        default_side = worker.batch_infer(runtime, {"items": [{"request": reqs[0]}]}, meta)
        check("batch_default_long_side_512", default_side["items"][0]["long_side"] == 512
              and default_side["items"][0]["fast"] is False)
        fast_payload = {"fast": True, "items": [{"request": reqs[0]}, {"request": reqs[1], "long_side": 768}]}
        fast_resp = worker.batch_infer(runtime, fast_payload, meta)
        check("batch_fast_and_long_side_overrides_honoured",
              fast_resp["items"][0]["long_side"] == 384 and fast_resp["items"][0]["fast"] is True
              and fast_resp["items"][1]["long_side"] == 768,
              str([(i["long_side"], i["fast"]) for i in fast_resp["items"]]))
        policy_payload = {
            "items": [
                {"id": "default", "request": reqs[0]},
                {"id": "custom", "request": reqs[1], "policy": {"noul": {"low": 0.0, "high": 0.1}}},
            ]
        }
        policy_resp = worker.batch_infer(runtime, policy_payload, meta)
        check("batch_per_item_policy_override_applied",
              policy_resp["items"][0]["routes"]["blur"]["route"] == "review"
              and policy_resp["items"][1]["routes"]["blur"]["route"] == "accept"
              and policy_resp["items"][1]["policy"]["noul"] == {"low": 0.0, "high": 0.1}
              and policy_resp["items"][1]["routes"]["blur"]["threshold"] == {"low": 0.0, "high": 0.1},
              str(policy_resp["items"][1]["routes"]["blur"]))

        nan_payload = {"items": [{"id": "nan", "request": mock_request(p21, tag="nan")},
                                 {"id": "fine", "request": reqs[0]}]}
        nan_resp = worker.batch_infer(runtime, nan_payload, meta)
        check("batch_nonfinite_item_isolated_to_DECISION_FAILED",
              nan_resp["items"][0]["ok"] is False and nan_resp["items"][0]["code"] == "DECISION_FAILED"
              and "NaN or infinite" in nan_resp["items"][0]["error"]
              and nan_resp["items"][1]["ok"] is True
              and nan_resp["items"][1]["answers"] == singles[0]["answers"],
              str(nan_resp["items"][0]))

        runtime.forward_batch_fail = True
        runtime.forward_calls.clear()
        fallback_resp = worker.batch_infer(
            runtime, {"items": [{"request": reqs[0]}, {"request": reqs[1]}]}, meta)
        runtime.forward_batch_fail = False
        check("batch_forward_failure_falls_back_to_per_item",
              fallback_resp["batch_mode"] == "sequential_fallback"
              and "simulated padded failure" in fallback_resp["fallback_error"]
              and fallback_resp["ok_count"] == 2
              and fallback_resp["items"][0]["answers"] == singles[0]["answers"]
              and fallback_resp["items"][1]["answers"] == singles[1]["answers"]
              and len(runtime.forward_calls) == 2,
              str(fallback_resp.get("batch_mode")))
        runtime.forward_calls.clear()
        raise_resp = worker.batch_infer(
            runtime, {"items": [{"id": "raise", "request": mock_request(p21, tag="raise")},
                                {"id": "ok", "request": reqs[0]}]}, meta)
        check("batch_fallback_isolates_single_item_forward_error",
              raise_resp["batch_mode"] == "sequential_fallback"
              and raise_resp["items"][0]["ok"] is False
              and raise_resp["items"][0]["code"] == "DECISION_FAILED"
              and "simulated item forward failure" in raise_resp["items"][0]["error"]
              and raise_resp["items"][1]["ok"] is True
              and raise_resp["items"][1]["answers"] == singles[0]["answers"]
              and len(runtime.forward_calls) == 2,
              str(raise_resp["items"][0]))

        bad_payloads = {
            "missing_items": {},
            "empty_items": {"items": []},
            "non_list_items": {"items": "nope"},
            "over_item_cap": {"items": [{"request": reqs[0]}] * (worker.MAX_BATCH_ITEMS + 1)},
        }
        for name, payload in bad_payloads.items():
            try:
                worker.batch_infer(runtime, payload, meta)
                rejected = False
            except worker.RequestError:
                rejected = True
            check(f"batch_rejects_{name}", rejected)
        runtime.weights_mb = worker.MAX_BATCH_WEIGHTS_MB + 1.0
        try:
            worker.batch_infer(runtime, {"items": [{"request": reqs[0]}]}, meta)
            rejected = False
        except worker.RequestError as exc:
            rejected = "batch budget" in str(exc)
        runtime.weights_mb = 1148.0
        check("batch_rejects_weights_over_budget", rejected)
        before = len(runtime.forward_batch_calls)
        huge = [{"request": mock_request(p21, ids_len=3000)} for _ in range(3)]
        try:
            worker.batch_infer(runtime, {"items": huge}, meta)
            rejected = False
        except worker.RequestError as exc:
            rejected = "token batch cap" in str(exc)
        check("batch_rejects_padded_tokens_over_cap", rejected)
        check("batch_cap_rejection_never_reaches_forward",
              len(runtime.forward_batch_calls) == before)

        status, _ = worker.handle(runtime, json.dumps({"cmd": "status"}), meta)
        check("handle_status_reports_batch_fields",
              status["ok"] and status["resident"] is True and status["batches"] == runtime.batches
              and status["max_batch_items"] == worker.MAX_BATCH_ITEMS
              and status["max_batch_tokens"] == worker.MAX_BATCH_TOKENS, str(status)[:200])
        pong, _ = worker.handle(runtime, json.dumps({"cmd": "ping"}), meta)
        check("handle_ping_unchanged", pong["ok"] and pong["pong"] is True
              and pong["checkpoint_commit"] == worker.CHECKPOINT_COMMIT)
        bad_line, _ = worker.handle(runtime, "{not json", meta)
        check("handle_invalid_json_still_bad_request", bad_line["code"] == "BAD_REQUEST")
        unknown, _ = worker.handle(runtime, json.dumps({"cmd": "nope"}), meta)
        check("handle_unknown_command_bad_request", unknown["code"] == "BAD_REQUEST")
        via_handle, _ = worker.handle(
            runtime, json.dumps({"cmd": "batch_infer", "items": []}), meta)
        check("handle_batch_infer_maps_request_error", via_handle["ok"] is False
              and via_handle["code"] == "BAD_REQUEST")
        ok_handle, _ = worker.handle(
            runtime, json.dumps({"cmd": "batch_infer", "items": [{"request": reqs[0]}]}), meta)
        check("handle_batch_infer_success_envelope",
              ok_handle["ok"] is True and ok_handle["count"] == 1 and ok_handle["items"][0]["ok"])
    finally:
        worker.prepare_inputs = original_prepare


CULL_QUESTIONS = {
    "blur": {
        "type": "noul",
        "instructions": "Is the photo blurred by camera shake or missed focus? Judge the image itself, not the telemetry.",
        "criteria": {"true": "the photo is soft, out of focus, or smeared by motion blur",
                     "false": "the photo has crisp focus and sharp detail"},
    },
    "keeper": {
        "type": "score",
        "instructions": "Rate the photo as a keeper for a client gallery on a 1 to 10 scale.",
        "criteria": ["1 = reject", "2 = poor", "3 = below average", "4 = average", "5 = decent",
                     "6 = good", "7 = strong", "8 = very good", "9 = excellent",
                     "10 = portfolio-grade keeper"],
    },
    "underexposed": {"type": "noul",
                     "instructions": "Is the photo underexposed by at least one stop (too dark, shadow detail crushed)?"},
    "highlights_clipped": {"type": "noul",
                           "instructions": "Are the highlights clipped so that bright detail cannot be recovered?"},
    "noisy": {"type": "noul", "instructions": "Is the photo visibly noisy or grainy from high ISO?"},
}


def find_live_model():
    candidates = []
    env_dir = os.environ.get("BLAZINGTABLE_DECIDE_MODEL_DIR")
    if env_dir:
        candidates.append(Path(env_dir))
    env_models = os.environ.get("BLAZINGTABLE_MODELS")
    if env_models:
        candidates.append(Path(env_models) / "hs-decide-1-flash")
    candidates.append(LIVE_ROOT / "hf_model")
    home = os.environ.get("HOME")
    if home:
        candidates.append(Path(home) / ".local" / "share" / "blazingtable" / "models" / "hs-decide-1-flash")
    for path in candidates:
        if path and (path / "model.safetensors").is_file():
            return path
    return None


def find_live_python():
    candidates = []
    env_python = os.environ.get("BLAZINGTABLE_DECIDE_PYTHON")
    if env_python:
        candidates.append(Path(env_python))
    candidates.append(LIVE_ROOT / "venv" / "bin" / "python")
    system = shutil.which("python3")
    if system:
        candidates.append(Path(system))
    for path in candidates:
        if not path.is_file():
            continue
        probe = run([path, "-c", "import mlx.core, mlx_vlm, transformers"], timeout=120)
        if probe.returncode == 0:
            return path
    return None


def find_live_thumbs():
    for side in (512, 384):
        directory = LIVE_ROOT / "thumbs" / str(side)
        if directory.is_dir():
            names = sorted(p.name for p in directory.glob("*.jpg"))
            if len(names) >= 2:
                return directory.parent, side, names
    return None


def live_requests(thumbs, p21):
    if thumbs is not None:
        root, side, names = thumbs
        requests = []
        for name in names[:3]:
            requests.append({
                "state": {"frame": "frame-0", "camera": "cull preview (imageio-rgb)",
                          "telemetry": {"thumb_w": side, "thumb_h": int(side * 2 / 3),
                                        "raw_sharpness": 3.0, "focus_sharpness": 40.0,
                                        "face_count": 0, "eyes_open": True,
                                        "eye_closed_confidence": 0.0, "mean_luma": 0.5,
                                        "highlight_clip_pct": 0.0, "shadow_clip_pct": 1.0,
                                        "iso": 400, "horizon_angle_deg": 0.0}},
                "questions": CULL_QUESTIONS,
                "assets": {"frame-0": {"type": "image", "path": f"{side}/{name}"}},
            })
        return root, side, requests
    encoded = base64.b64encode(p21.make_png_bytes()).decode()
    request = {
        "state": {"frame": "frame-0", "camera": "cull preview (imageio-rgb)",
                  "telemetry": {"thumb_w": 64, "thumb_h": 48, "raw_sharpness": 1.0,
                                "focus_sharpness": 10.0, "face_count": 0, "eyes_open": True,
                                "eye_closed_confidence": 0.0, "mean_luma": 0.4,
                                "highlight_clip_pct": 0.0, "shadow_clip_pct": 0.0,
                                "iso": 100, "horizon_angle_deg": 0.0}},
        "questions": CULL_QUESTIONS,
        "assets": {"frame-0": {"type": "image", "data_base64": encoded}},
    }
    return None, 512, [json.loads(json.dumps(request)) for _ in range(3)]


def answer_delta_p(item_a: dict, item_b: dict) -> float:
    worst = 0.0
    for qid, dist in item_a["distributions"].items():
        other = item_b["distributions"].get(qid, {})
        for key, value in dist.items():
            if key in other:
                worst = max(worst, abs(float(value) - float(other[key])))
    return worst


def test_live_batch_parity(worker, p21, live_model, live_python) -> None:
    """Live MLX Q8 helper: ping/infer/batch_infer parity, isolation and bounded delta p."""
    thumbs = find_live_thumbs()
    asset_root, side, requests = live_requests(thumbs, p21)
    commands = [
        {"cmd": "ping"},
        {"cmd": "infer", "request": requests[0], "long_side": side},
        {"cmd": "infer", "request": requests[1], "long_side": side},
        {"cmd": "infer", "request": requests[2], "long_side": side},
        {"cmd": "batch_infer", "long_side": side, "items": [
            {"id": "a", "request": requests[0]},
            {"id": "bad", "request": {"state": {"frame": "frame-0"}, "questions": CULL_QUESTIONS, "assets": {}}},
            {"id": "b", "request": requests[1]},
            {"id": "c", "request": requests[2]},
        ]},
        {"cmd": "batch_infer", "fast": True, "items": [
            {"id": "f0", "request": requests[0]},
            {"id": "f1", "request": requests[1]},
        ]},
        {"cmd": "status"},
        {"cmd": "shutdown"},
    ]
    argv = ["nice", "-n", "10", live_python, "-u", WORKER_PATH, "--model-dir", live_model]
    if asset_root is not None:
        argv += ["--asset-root", asset_root]
    proc = subprocess.run([str(a) for a in argv],
                          input="\n".join(json.dumps(c) for c in commands) + "\n",
                          capture_output=True, text=True, timeout=1800, cwd=str(ROOT))
    lines = [json.loads(line) for line in proc.stdout.strip().splitlines() if line.strip()]
    check("live_worker_batch_exit_zero", proc.returncode == 0, (proc.stderr or "")[-300:])
    if proc.returncode != 0 or len(lines) < len(commands) + 1:
        check("live_worker_batch_response_lines", False, f"rc={proc.returncode} lines={len(lines)}")
        return
    ready = lines[0]
    ping = lines[1]
    singles = lines[2:5]
    batch_one = lines[5]
    batch_fast = lines[6]
    status = lines[7]
    shutdown = lines[8]
    check("live_ready_line_q8_weights_within_budget",
          ready.get("ready") is True and ready.get("bits") == 8
          and worker.MAX_BATCH_WEIGHTS_MB >= ready.get("weights_mb", 0.0) > 1000.0,
          str({k: ready.get(k) for k in ("bits", "weights_mb", "load_s")}))
    check("live_batch_ping_unchanged",
          ping.get("ok") and ping.get("pong") is True
          and ping.get("checkpoint_commit") == worker.CHECKPOINT_COMMIT)
    check("live_single_infers_zero_output_tokens",
          all(r.get("ok") and r["usage"]["output_tokens"] == 0 for r in singles),
          str([r.get("usage", {}).get("output_tokens") for r in singles]))
    check("live_single_infers_long_side_matches_request",
          all(r.get("long_side") == side for r in singles), str([r.get("long_side") for r in singles]))
    check("live_batch_rpc_envelope",
          batch_one.get("ok") is True and batch_one.get("count") == 4
          and batch_one.get("ok_count") == 3 and batch_one.get("failed_count") == 1
          and batch_one.get("batch_mode") == "batched" and batch_one.get("batch_size") == 3
          and batch_one.get("usage", {}).get("output_tokens") == 0
          and batch_one.get("parity_bound_p") == worker.PARITY_MAX_DELTA_P,
          json.dumps({k: batch_one.get(k) for k in ("count", "ok_count", "failed_count", "batch_size", "padded_tokens")}))
    items = batch_one.get("items", [])
    check("live_batch_items_indexed_and_id_echoed",
          len(items) == 4 and [i.get("index") for i in items] == [0, 1, 2, 3]
          and [i.get("id") for i in items] == ["a", "bad", "b", "c"])
    check("live_batch_bad_item_isolated",
          len(items) == 4 and items[1].get("ok") is False
          and items[1].get("code") == "BAD_REQUEST" and "assets" not in items[1]
          and all(items[i].get("ok") for i in (0, 2, 3)), str(items[1])[:200] if len(items) == 4 else "")
    deltas = []
    route_same = 0
    if len(items) == 4:
        for item, single in zip((items[0], items[2], items[3]), singles):
            deltas.append(answer_delta_p(item, single))
            if item.get("route") == single.get("route"):
                route_same += 1
    worst_delta = max(deltas) if deltas else float("nan")
    check("live_batch_parity_vs_single_infer_bounded",
          bool(deltas) and worst_delta <= worker.PARITY_MAX_DELTA_P,
          f"max|delta p|={worst_delta:.6f} <= {worker.PARITY_MAX_DELTA_P}")
    print(f"[INFO] live batch parity: max|delta p|={worst_delta:.6f}, "
          f"route agreement {route_same}/3, peak Metal {batch_one.get('peak_metal_mb')} MB, "
          f"padded tokens {batch_one.get('padded_tokens')}", flush=True)
    check("live_batch_peak_metal_within_budget",
          0.0 < float(batch_one.get("peak_metal_mb") or 0.0) < 3000.0,
          str(batch_one.get("peak_metal_mb")))
    inputs = [i["usage"]["input_tokens"] for i in items if i.get("ok")]
    check("live_batch_padded_tokens_reported",
          bool(inputs) and batch_one.get("padded_tokens") == 3 * max(inputs), str(batch_one.get("padded_tokens")))
    check("live_batch_long_side_echoed",
          all(i.get("long_side") == side for i in items if i.get("ok")),
          str([i.get("long_side") for i in items]))
    fast_items = batch_fast.get("items", [])
    check("live_batch_fast_flag_selects_384",
          batch_fast.get("ok") is True and len(fast_items) == 2
          and all(i.get("long_side") == 384 and i.get("fast") is True
                  and i["usage"]["output_tokens"] == 0 for i in fast_items),
          str([(i.get("long_side"), i.get("fast")) for i in fast_items]))
    check("live_status_batches_counter",
          status.get("ok") is True and status.get("requests") == 8
          and status.get("batches") == 2 and status.get("output_tokens_total") == 0
          and status.get("max_batch_items") == worker.MAX_BATCH_ITEMS,
          json.dumps({k: status.get(k) for k in ("requests", "batches", "output_tokens_total")}))
    check("live_shutdown_clean", shutdown.get("ok") and shutdown.get("shutdown") is True)


ARW_PROBE_SRC = r"""#include "core/scene_intel.h"

#include <CoreGraphics/CoreGraphics.h>
#include <Foundation/Foundation.h>
#include <ImageIO/ImageIO.h>
#include <dispatch/dispatch.h>

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <unordered_map>
#include <vector>

static std::string esc(const std::string& s) {
  std::string out;
  out.reserve(s.size() + 8);
  for (unsigned char c : s) {
    if (c == '"' || c == '\\') { out += '\\'; out += char(c); }
    else if (c < 0x20) out += ' ';
    else out += char(c);
  }
  return out;
}

/// Real JPEG thumbnail of one RAW at long_side, via the same ImageIO path the CLI uses.
static std::string thumb_b64_for(const std::string& path, uint32_t long_side, uint32_t& out_edge) {
  out_edge = 0;
  std::string out;
  @autoreleasepool {
    NSString* ns_path = [NSString stringWithUTF8String:path.c_str()];
    if (!ns_path) return out;
    NSURL* url = [NSURL fileURLWithPath:ns_path];
    CGImageSourceRef src = CGImageSourceCreateWithURL((__bridge CFURLRef)url, nullptr);
    if (!src) return out;
    NSDictionary* opts = @{
      (id)kCGImageSourceCreateThumbnailFromImageAlways : @YES,
      (id)kCGImageSourceThumbnailMaxPixelSize : @(long_side),
      (id)kCGImageSourceCreateThumbnailWithTransform : @YES,
    };
    CGImageRef img = CGImageSourceCreateThumbnailAtIndex(src, 0, (__bridge CFDictionaryRef)opts);
    CFRelease(src);
    if (!img) return out;
    out_edge = uint32_t(std::max(CGImageGetWidth(img), CGImageGetHeight(img)));
    NSMutableData* data = [NSMutableData data];
    CGImageDestinationRef dest = CGImageDestinationCreateWithData(
        (__bridge CFMutableDataRef)data, CFSTR("public.jpeg"), 1, nullptr);
    if (dest) {
      NSDictionary* jopts = @{ (id)kCGImageDestinationLossyCompressionQuality : @0.72 };
      CGImageDestinationAddImage(dest, img, (__bridge CFDictionaryRef)jopts);
      if (CGImageDestinationFinalize(dest)) {
        NSString* b64 = [(NSData*)data base64EncodedStringWithOptions:0];
        const char* utf8 = b64 ? [b64 UTF8String] : nullptr;
        if (utf8) out = std::string(utf8);
      }
      CFRelease(dest);
    }
    CGImageRelease(img);
  }
  return out;
}

int main(int argc, char** argv) {
  if (argc < 4) {
    std::fprintf(stderr, "usage: arw_probe <corpus_dir> <long_side> <out.json> [limit]\n");
    return 2;
  }
  const std::filesystem::path corpus(argv[1]);
  const uint32_t long_side = uint32_t(std::atoi(argv[2]));
  const char* out_path = argv[3];
  const int limit = argc > 4 ? std::atoi(argv[4]) : 0;
  std::vector<std::string> paths;
  for (const auto& entry : std::filesystem::directory_iterator(corpus)) {
    if (!entry.is_regular_file()) continue;
    std::string ext = entry.path().extension().string();
    for (char& c : ext) c = char(std::tolower(static_cast<unsigned char>(c)));
    if (ext == ".arw" || ext == ".dng") paths.push_back(entry.path().string());
  }
  std::sort(paths.begin(), paths.end());
  if (limit > 0 && int(paths.size()) > limit) paths.resize(size_t(limit));
  const size_t count = paths.size();
  bt::CullStreamOptions opts;
  double total_ms = 0.0;
  const auto t0 = std::chrono::steady_clock::now();
  std::vector<bt::CullResult> res = bt::cull_images_streaming(paths, opts, total_ms);
  const auto t1 = std::chrono::steady_clock::now();
  const double telemetry_wall_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
  std::vector<std::string> thumbs(count);
  std::vector<uint32_t> edges(count, 0);
  const auto t2 = std::chrono::steady_clock::now();
  std::string* thumbs_ptr = thumbs.data();
  uint32_t* edges_ptr = edges.data();
  const std::string* paths_ptr = paths.data();
  dispatch_apply(count, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t idx) {
    @autoreleasepool {
      thumbs_ptr[idx] = thumb_b64_for(paths_ptr[idx], long_side, edges_ptr[idx]);
    }
  });
  const auto t3 = std::chrono::steady_clock::now();
  const double thumb_ms = std::chrono::duration<double, std::milli>(t3 - t2).count();
  const double wall_ms = std::chrono::duration<double, std::milli>(t3 - t0).count();
  std::unordered_map<std::string, size_t> idx_by_path;
  idx_by_path.reserve(count * 2 + 1);
  for (size_t i = 0; i < paths.size(); ++i) idx_by_path[paths[i]] = i;
  std::ofstream out(out_path, std::ios::binary);
  if (!out) return 3;
  out << std::fixed;
  out.precision(4);
  out << "{\"count\":" << count << ",\"long_side\":" << long_side
      << ",\"telemetry_ms\":" << total_ms << ",\"telemetry_wall_ms\":" << telemetry_wall_ms
      << ",\"thumb_ms\":" << thumb_ms << ",\"wall_ms\":" << wall_ms
      << ",\"photos_per_sec\":" << (wall_ms > 0.0 ? double(count) * 1000.0 / wall_ms : 0.0)
      << ",\"frames\":[";
  size_t emitted = 0;
  size_t missing_thumbs = 0;
  uint32_t edge_min = 0;
  uint32_t edge_max = 0;
  for (const bt::CullResult& r : res) {
    auto it = idx_by_path.find(r.path);
    if (it == idx_by_path.end()) continue;
    const size_t orig = it->second;
    if (thumbs[orig].empty()) missing_thumbs++;
    if (edges[orig] > 0) {
      edge_min = edge_min == 0 ? edges[orig] : std::min(edge_min, edges[orig]);
      edge_max = std::max(edge_max, edges[orig]);
    }
    if (emitted) out << ",";
    out << "{\"path\":\"" << esc(r.path) << "\""
        << ",\"ok\":" << (r.ok ? "true" : "false")
        << ",\"cull_score\":" << r.cull_score
        << ",\"pick_flag\":\"" << esc(r.pick_flag) << "\""
        << ",\"burst_id\":\"" << esc(r.burst_id) << "\""
        << ",\"timestamp_sec\":" << r.timestamp_sec
        << ",\"thumb_w\":" << r.thumb_w << ",\"thumb_h\":" << r.thumb_h
        << ",\"raw_sharpness\":" << r.raw_sharpness
        << ",\"focus_sharpness\":" << r.focus_sharpness
        << ",\"face_count\":" << r.face_count
        << ",\"eyes_open\":" << (r.eyes_open ? "true" : "false")
        << ",\"eye_closed_confidence\":" << r.eye_closed_confidence
        << ",\"mean_luma\":" << r.mean_luma
        << ",\"clip_hi_pct\":" << r.clip_hi_pct
        << ",\"clip_lo_pct\":" << r.clip_lo_pct
        << ",\"iso\":" << r.iso
        << ",\"horizon_angle_deg\":" << r.horizon_angle_deg
        << ",\"thumb_edge\":" << edges[orig]
        << ",\"thumb_b64\":\"" << thumbs[orig] << "\"}";
    emitted++;
  }
  out << "]}\n";
  out.close();
  std::printf("{\"ok\":true,\"count\":%zu,\"emitted\":%zu,\"missing_thumbs\":%zu,"
              "\"thumb_edge_min\":%u,\"thumb_edge_max\":%u,"
              "\"telemetry_ms\":%.1f,\"thumb_ms\":%.1f,\"wall_ms\":%.1f,"
              "\"photos_per_sec\":%.2f}\n",
              count, emitted, missing_thumbs, edge_min, edge_max, total_ms, thumb_ms, wall_ms,
              wall_ms > 0.0 ? double(count) * 1000.0 / wall_ms : 0.0);
  return 0;
}
"""


def find_corpus():
    for candidate in CORPUS_CANDIDATES:
        if candidate.is_dir():
            return candidate
    return None


def build_arw_entries(doc: dict) -> list:
    frames = sorted(doc["frames"], key=lambda frame: frame["path"])
    entries = []
    for frame in frames:
        edge = int(frame.get("thumb_edge") or doc["long_side"])
        long_side = max(64, min(2048, edge))
        state = {
            "frame": "frame-0",
            "camera": "cull preview (imageio-rgb)",
            "telemetry": {
                "thumb_w": frame["thumb_w"], "thumb_h": frame["thumb_h"],
                "raw_sharpness": frame["raw_sharpness"], "focus_sharpness": frame["focus_sharpness"],
                "face_count": frame["face_count"], "eyes_open": frame["eyes_open"],
                "eye_closed_confidence": frame["eye_closed_confidence"],
                "mean_luma": frame["mean_luma"], "highlight_clip_pct": frame["clip_hi_pct"],
                "shadow_clip_pct": frame["clip_lo_pct"], "iso": frame["iso"],
                "horizon_angle_deg": frame["horizon_angle_deg"],
            },
        }
        entries.append({
            "request": {
                "state": state,
                "questions": CULL_QUESTIONS,
                "assets": {"frame-0": {"type": "image", "data_base64": frame["thumb_b64"]}},
            },
            "long_side": long_side,
            "path": frame["path"],
            "burst_id": frame["burst_id"],
            "cull_score": frame["cull_score"],
            "timestamp_sec": frame["timestamp_sec"],
        })
    return entries


def summarize_answer(record: dict) -> dict:
    keeper = record["answers"]["keeper"]
    level = float(keeper["score"]) + 1.0
    return {
        "keeper_score": level,
        "keeper_level": int(round(level)),
        "blur_noul": float(record["answers"]["blur"]["noul"]),
        "route": record.get("route"),
        "distributions": record["distributions"],
    }


def max_delta_between(photos_a: list, photos_b: list) -> float:
    worst = 0.0
    for left, right in zip(photos_a, photos_b):
        for qid, dist in left["distributions"].items():
            other = right["distributions"].get(qid, {})
            for key, value in dist.items():
                if key in other:
                    worst = max(worst, abs(float(value) - float(other[key])))
    return worst


def keeper_agreement(photos: list, baseline: list) -> float:
    if not photos:
        return 0.0
    same = sum(1 for left, right in zip(photos, baseline) if left["keeper_level"] == right["keeper_level"])
    return same / float(len(photos))


def burst_winners(entries: list, photos: list) -> dict:
    winners = {}
    for entry, photo in zip(entries, photos):
        burst = entry.get("burst_id") or entry["path"]
        rank = (photo["keeper_score"], float(entry.get("cull_score") or 0.0), entry["path"])
        if burst not in winners or rank > winners[burst][0]:
            winners[burst] = (rank, entry["path"])
    return {burst: value[1] for burst, value in winners.items()}


def burst_agreement(entries: list, photos: list, baseline: list) -> tuple:
    current = burst_winners(entries, photos)
    reference = burst_winners(entries, baseline)
    counts = {}
    for entry in entries:
        burst = entry.get("burst_id") or entry["path"]
        counts[burst] = counts.get(burst, 0) + 1
    multi = [burst for burst, size in counts.items() if size >= 2]
    all_same = sum(1 for burst, path in reference.items() if current.get(burst) == path)
    multi_same = sum(1 for burst in multi if current.get(burst) == reference.get(burst))
    return (all_same / float(len(reference)) if reference else 0.0,
            multi_same / float(len(multi)) if multi else 0.0,
            len(multi))


def run_matrix_config(worker, live_python, live_model, entries: list, mode: str, side: int,
                      batch_size: int | None = None, timeout: int = 3600) -> dict:
    batch_size = batch_size or worker.MAX_BATCH_ITEMS
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    err_log = OUT_ROOT / f"p22_bench_{mode}_{side}_stderr.log"
    err_handle = open(err_log, "w", encoding="utf-8")
    argv = ["nice", "-n", "10", str(live_python), "-u", str(WORKER_PATH), "--model-dir", str(live_model)]
    proc = subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                            stderr=err_handle, text=True, bufsize=1, cwd=str(ROOT))

    def read_line() -> dict:
        line = proc.stdout.readline()
        if not line:
            err_handle.flush()
            detail = err_log.read_text(encoding="utf-8", errors="replace")[-400:]
            raise RuntimeError(f"worker exited early: {detail}")
        return json.loads(line)

    def send(payload: dict) -> None:
        proc.stdin.write(json.dumps(payload) + "\n")
        proc.stdin.flush()

    def sample_rss() -> float:
        sample = subprocess.run(["ps", "-o", "rss=", "-p", str(proc.pid)],
                                capture_output=True, text=True)
        try:
            return float(sample.stdout.strip()) / 1024.0
        except Exception:
            return 0.0

    try:
        ready = read_line()
        if not ready.get("ready"):
            raise RuntimeError(f"worker did not become ready: {ready}")
        send({"cmd": "ping"})
        read_line()
        warmup = min(2, len(entries))
        if mode == "sequential":
            for entry in entries[:warmup]:
                send({"cmd": "infer", "request": entry["request"],
                      "long_side": entry["long_side"], "fast": side == 384})
                read_line()
        else:
            send({"cmd": "batch_infer", "long_side": side, "fast": side == 384,
                  "items": [{"request": e["request"], "long_side": e["long_side"]}
                            for e in entries[:warmup]]})
            read_line()
        peak_rss = sample_rss()
        per_photo_ms: list = []
        records: list = []
        output_tokens = 0
        peak_metal = 0.0
        t_start = time.perf_counter()
        if mode == "sequential":
            for index, entry in enumerate(entries):
                t0 = time.perf_counter()
                send({"cmd": "infer", "request": entry["request"],
                      "long_side": entry["long_side"], "fast": side == 384})
                response = read_line()
                elapsed = (time.perf_counter() - t0) * 1000.0
                if not response.get("ok"):
                    raise RuntimeError(f"infer failed: {response.get('code')} {response.get('error')}")
                per_photo_ms.append(elapsed)
                output_tokens += int(response["usage"]["output_tokens"])
                peak_metal = max(peak_metal, float(response.get("peak_metal_mb") or 0.0))
                records.append(response)
                if index % 10 == 0:
                    peak_rss = max(peak_rss, sample_rss())
        else:
            for start in range(0, len(entries), batch_size):
                chunk = entries[start:start + batch_size]
                t0 = time.perf_counter()
                send({"cmd": "batch_infer", "long_side": side, "fast": side == 384,
                      "items": [{"id": e["path"], "request": e["request"],
                                 "long_side": e["long_side"]} for e in chunk]})
                response = read_line()
                elapsed = (time.perf_counter() - t0) * 1000.0
                if not response.get("ok"):
                    raise RuntimeError(f"batch_infer failed: {response.get('code')} {response.get('error')}")
                by_index = {item["index"]: item for item in response.get("items", [])}
                for offset in range(len(chunk)):
                    item = by_index.get(offset)
                    if item is None or not item.get("ok"):
                        raise RuntimeError(f"batch item {offset} failed: {item}")
                    per_photo_ms.append(elapsed / float(len(chunk)))
                    output_tokens += int(item["usage"]["output_tokens"])
                    records.append(item)
                peak_metal = max(peak_metal, float(response.get("peak_metal_mb") or 0.0))
                peak_rss = max(peak_rss, sample_rss())
        wall_s = time.perf_counter() - t_start
        peak_rss = max(peak_rss, sample_rss())
        send({"cmd": "status"})
        status = read_line()
        peak_metal = max(peak_metal, float(status.get("peak_metal_mb") or 0.0))
        send({"cmd": "shutdown"})
        read_line()
        proc.wait(timeout=120)
    finally:
        if proc.poll() is None:
            proc.kill()
        err_handle.close()
    ordered = sorted(per_photo_ms)
    count = len(ordered)
    def percentile(pct: float) -> float:
        if not ordered:
            return 0.0
        index = min(count - 1, max(0, int(math.ceil(pct / 100.0 * count)) - 1))
        return ordered[index]
    return {
        "mode": mode,
        "long_side": side,
        "batch_size": batch_size if mode == "batched" else 1,
        "count": count,
        "wall_s": wall_s,
        "photos_per_sec": count / wall_s if wall_s > 0 else 0.0,
        "p50_ms": percentile(50),
        "p95_ms": percentile(95),
        "mean_ms": (sum(ordered) / count) if count else 0.0,
        "peak_rss_mb": peak_rss,
        "peak_metal_mb": peak_metal,
        "weights_mb": status.get("weights_mb"),
        "output_tokens_total": output_tokens,
        "ready_load_s": ready.get("load_s"),
        "photos": [summarize_answer(record) for record in records],
    }


def test_arw_benchmark(worker, live_model, live_python, corpus) -> None:
    """Real .ARW telemetry + MLX Q8 matrix (sequential vs batched x 384 vs 512)."""
    if corpus is None:
        skip("arw_100_frame_benchmark",
             f"100-frame corpus not found (checked {', '.join(str(p) for p in CORPUS_CANDIDATES)}); "
             "no benchmark numbers reported")
        return
    if not CORE.is_file() or not LIBRAW.is_file():
        skip("arw_100_frame_benchmark", "build artifacts missing; run make build")
        return
    frames = [p for p in sorted(corpus.iterdir()) if p.suffix.lower() in (".arw", ".dng")]
    check("arw_corpus_has_100_frames", len(frames) == 100, f"{len(frames)} RAW frames")
    binary, err = compile_probe(ARW_PROBE_SRC, "p22_arw_probe", timeout=300)
    check("arw_probe_compiles", binary is not None, err[-400:])
    if binary is None:
        return
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    telemetry_docs = {}
    for side in (384, 512):
        out_path = OUT_ROOT / f"p22_arw_telemetry_{side}.json"
        proc = run(["nice", "-n", "10", binary, corpus, side, out_path, "0"], timeout=1800)
        summary = {}
        for line in (proc.stdout or "").strip().splitlines():
            if line.startswith("{"):
                summary = json.loads(line)
        ok = proc.returncode == 0 and out_path.is_file() and summary.get("ok") is True
        check(f"arw_telemetry_{side}_ran", ok, (proc.stderr or "")[-200:] or str(summary))
        if not ok:
            return
        doc = json.loads(out_path.read_text(encoding="utf-8"))
        telemetry_docs[side] = doc
        check(f"arw_telemetry_{side}_100_frames_with_thumbs",
              doc.get("count") == 100 and len(doc.get("frames", [])) == 100
              and summary.get("missing_thumbs") == 0 and doc.get("telemetry_ms", 0) > 0
              and summary.get("thumb_edge_min") == side and summary.get("thumb_edge_max") == side,
              str(summary))
        print(f"[INFO] real .ARW telemetry + {side}px thumbnails: {doc['count']} frames, telemetry "
              f"{doc['telemetry_ms']:.1f} ms + thumbnails {summary.get('thumb_ms', 0.0):.1f} ms "
              f"({doc['photos_per_sec']:.2f} frames/s, edges {summary.get('thumb_edge_min')}-"
              f"{summary.get('thumb_edge_max')})", flush=True)
    entries_by_side = {side: build_arw_entries(doc) for side, doc in telemetry_docs.items()}
    configs = [("sequential", 512), ("sequential", 384), ("batched", 512), ("batched", 384)]
    results = {}
    for mode, side in configs:
        metrics = run_matrix_config(worker, live_python, live_model, entries_by_side[side], mode, side)
        results[(mode, side)] = metrics
        print(f"[INFO] {mode:10s} {side}px: {metrics['photos_per_sec']:.2f} photos/s, "
              f"p50 {metrics['p50_ms']:.1f} ms, p95 {metrics['p95_ms']:.1f} ms, "
              f"peak RSS {metrics['peak_rss_mb']:.0f} MB, peak Metal {metrics['peak_metal_mb']:.0f} MB",
              flush=True)
    baseline = results[("sequential", 512)]
    baseline_entries = entries_by_side[512]
    rows = []
    summary_json = {
        "frames": 100,
        "batch_size": worker.MAX_BATCH_ITEMS,
        "telemetry": {str(side): {"telemetry_ms": doc["telemetry_ms"], "wall_ms": doc["wall_ms"],
                                  "photos_per_sec": doc["photos_per_sec"]}
                      for side, doc in telemetry_docs.items()},
        "configs": {},
    }
    for mode, side in configs:
        metrics = results[(mode, side)]
        same_side = results[("sequential", side)]
        parity_same = max_delta_between(metrics["photos"], same_side["photos"])
        parity_base = max_delta_between(metrics["photos"], baseline["photos"])
        keeper_agree = keeper_agreement(metrics["photos"], baseline["photos"])
        burst_all, burst_multi_agree, multi_count = burst_agreement(
            entries_by_side[side], metrics["photos"], baseline["photos"])
        summary_json["configs"][f"{mode}_{side}"] = {
            "photos_per_sec": metrics["photos_per_sec"], "p50_ms": metrics["p50_ms"],
            "p95_ms": metrics["p95_ms"], "mean_ms": metrics["mean_ms"],
            "peak_rss_mb": metrics["peak_rss_mb"], "peak_metal_mb": metrics["peak_metal_mb"],
            "weights_mb": metrics["weights_mb"], "output_tokens_total": metrics["output_tokens_total"],
            "max_delta_p_same_side_sequential": parity_same,
            "max_delta_p_vs_512_sequential_baseline": parity_base,
            "keeper_agreement_vs_512_baseline": keeper_agree,
            "burst_winner_agreement_vs_512_baseline": burst_all,
            "multi_frame_burst_winner_agreement": burst_multi_agree,
            "multi_frame_bursts": multi_count,
        }
        rows.append((mode, side, metrics, parity_same, parity_base, keeper_agree,
                     burst_all, burst_multi_agree))
        check(f"benchmark_{mode}_{side}_ran_100_photos",
              metrics["count"] == 100 and metrics["photos_per_sec"] > 0.0
              and metrics["output_tokens_total"] == 0,
              f"count={metrics['count']} photos/s={metrics['photos_per_sec']:.2f}")
        if mode == "batched":
            check(f"benchmark_batched_{side}_parity_bounded",
                  parity_same <= worker.PARITY_MAX_DELTA_P,
                  f"max|delta p|={parity_same:.6f} <= {worker.PARITY_MAX_DELTA_P}")
        check(f"benchmark_{mode}_{side}_peak_metal_sane",
              0.0 < metrics["peak_metal_mb"] < 3200.0 and metrics["peak_rss_mb"] > 0.0,
              f"metal={metrics['peak_metal_mb']:.0f}MB rss={metrics['peak_rss_mb']:.0f}MB")
    check("benchmark_batched_512_keeper_agreement_high",
          keeper_agreement(results[("batched", 512)]["photos"], baseline["photos"]) >= 0.8,
          f"{keeper_agreement(results[('batched', 512)]['photos'], baseline['photos']):.3f}")
    header = ("config            photos/s   p50 ms   p95 ms  peak RSS MB  peak Metal MB  "
              "max|dp| same-side  max|dp| vs 512  keeper agree  burst-winner agree")
    lines = [header]
    for mode, side, metrics, parity_same, parity_base, keeper_agree, burst_all, _ in rows:
        lines.append(f"{mode + ' ' + str(side) + 'px':17s} {metrics['photos_per_sec']:8.2f} "
                     f"{metrics['p50_ms']:8.1f} {metrics['p95_ms']:8.1f} "
                     f"{metrics['peak_rss_mb']:11.0f} {metrics['peak_metal_mb']:14.0f} "
                     f"{parity_same:19.6f} {parity_base:16.6f} {keeper_agree:13.3f} {burst_all:19.3f}")
    table = "\n".join(lines)
    print(table, flush=True)
    out_json = OUT_ROOT / "p22_100arw_benchmark.json"
    out_json.write_text(json.dumps(summary_json, indent=2), encoding="utf-8")
    print(f"[INFO] benchmark summary written to {out_json} (not tracked)", flush=True)
    check("benchmark_matrix_complete", len(rows) == 4 and all(r[2]["count"] == 100 for r in rows),
          table)


def main() -> int:
    worker = load_worker()
    p21 = load_p21_helpers()
    test_r2_7_utf8_guard()
    test_r2_9_linear_report()
    test_worker_contract(worker)
    test_forward_batch_padding()
    test_batch_infer_mocked(worker, p21)
    live_model = find_live_model()
    live_python = find_live_python()
    corpus = find_corpus()
    live_ready = live_model is not None and live_python is not None
    check("live_bundle_present_or_skipped", True,
          f"model={live_model} python={live_python}" if live_ready
          else "verified Q8 bundle or MLX venv absent; live checks skipped")
    if live_ready:
        test_live_batch_parity(worker, p21, live_model, live_python)
        if corpus is not None:
            test_arw_benchmark(worker, live_model, live_python, corpus)
        else:
            skip("arw_100_frame_benchmark",
                 f"100-frame corpus absent at {CORPUS_CANDIDATES[0]} and {CORPUS_CANDIDATES[1]}; "
                 "no benchmark numbers fabricated")
    else:
        skip("live_batch_parity", "verified Q8 bundle and MLX python not available locally")
        skip("arw_100_frame_benchmark", "verified Q8 bundle and MLX python not available locally")
    print(f"\nP22-B: {PASS} passed, {FAIL} failed, {len(SKIPS)} skipped", flush=True)
    if SKIPS:
        print("SKIPS: " + "; ".join(SKIPS), flush=True)
    return 1 if FAIL else 0


if __name__ == "__main__":
    sys.exit(main())
