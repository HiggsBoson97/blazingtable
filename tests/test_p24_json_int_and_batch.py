#!/usr/bin/env python3
"""P24-1 — exact-integer JSON index guard in DecisionalEngine.batch_infer.

CI-safe checks (no model weights, no MLX):
  * static surface: try_get_exact_i32(), guarded get_i(), batch_infer index parse through the
    exact-integer helper, cmath/cstdint/limits includes and zero -ffast-math reliance;
  * standalone C++17 probe over src/core/json.h accepting 0, 3, -1, INT32_MIN, INT32_MAX and
    rejecting 0.4, 1.5, -0.1, 1e30, NaN, Inf, "0", true, null and a missing field;
  * get_i() falls back to its default on 1e30, -1e30, NaN and Inf (under
    -fsanitize=undefined when the toolchain supports it) while valid integers round as before;
  * DecisionalEngine.batch_infer() against a stub helper rejects "index": 0.4, 1.0001,
    99999999999 and "0" loudly (every item DECISION_FAILED, no misattached answers) and still
    accepts exact integer echoes 0..3 attached to the right photo slot.
"""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
JSON_H = ROOT / "src" / "core" / "json.h"
ENGINE_MM = ROOT / "src" / "silicon" / "decisional_engine.mm"
PLATFORM_CPP = ROOT / "src" / "platform" / "platform_compat.cpp"
MODEL_MANAGER_MM = ROOT / "src" / "silicon" / "model_manager.mm"
OUT_DIR = Path(tempfile.gettempdir()) / "bt_p24"
PASS, FAIL = 0, 0


def check(name: str, ok: bool, detail: str = "") -> bool:
    global PASS, FAIL
    if ok:
        PASS += 1
        print(f"[PASS] {name}" + (f": {detail}" if detail else ""), flush=True)
    else:
        FAIL += 1
        print(f"[FAIL] {name}" + (f": {detail}" if detail else ""), flush=True)
    return bool(ok)


STUB_WORKER = r'''#!/usr/bin/env python3
import json
import os
import sys
from pathlib import Path

STATE = Path(os.environ["STUB_STATE_DIR"])
MODE = os.environ.get("STUB_INDEX_MODE", "exact")
COMMIT = "209dd164ddc8a203674cd15394a6aadb5896f960"
BAD_INDEX = {
    "float04": 0.4,
    "float10001": 1.0001,
    "overflow": 99999999999,
    "string": "0",
}


def record(name, text):
    with (STATE / name).open("a", encoding="utf-8") as fh:
        fh.write(text + "\n")


def emit(payload):
    sys.stdout.write(json.dumps(payload) + "\n")
    sys.stdout.flush()


def photo_number(state):
    if isinstance(state, dict):
        photo = state.get("photo", "")
        if isinstance(photo, str) and photo[:1] == "p" and photo[1:].isdigit():
            return int(photo[1:])
    return 0


def build_answers(questions, photo_num):
    answers = {}
    routes = {}
    for qid in questions:
        noul = 0.80 + 0.04 * photo_num
        answers[qid] = {"noul": noul}
        routes[qid] = {"route": "accept", "unresolved": False, "reason": "stub_confident",
                       "confidence": noul,
                       "threshold": {"low": 0.35, "high": 0.65, "min_confidence": 0.2}}
    return answers, routes


def main():
    model_dir = ""
    args = sys.argv[1:]
    for idx, arg in enumerate(args):
        if arg == "--model-dir" and idx + 1 < len(args):
            model_dir = args[idx + 1]
    emit({"ok": True, "ready": True, "protocol": 2, "model": "hs-decide-1-flash",
          "checkpoint_commit": COMMIT, "prompt_version": 2, "bits": 8,
          "weights_mb": 1148.0, "load_s": 0.02, "quantize_s": 0.01, "model_dir": model_dir})
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            payload = json.loads(line)
        except ValueError as exc:
            emit({"ok": False, "code": "BAD_REQUEST", "error": str(exc)})
            continue
        cmd = payload.get("cmd")
        if cmd == "ping":
            emit({"ok": True, "pong": True, "protocol": 2, "model": "hs-decide-1-flash",
                  "checkpoint_commit": COMMIT, "prompt_version": 2, "bits": 8,
                  "pid": os.getpid()})
            continue
        if cmd == "status":
            emit({"ok": True, "model": "hs-decide-1-flash", "resident": True,
                  "weights_mb": 1148.0, "requests": 0})
            continue
        if cmd == "evict":
            emit({"ok": True, "evicted": True, "resident": False, "freed_mb": 1148.0,
                  "weights_mb": 0.0})
            continue
        if cmd == "shutdown":
            emit({"ok": True, "shutdown": True})
            break
        if cmd == "infer":
            req = payload.get("request", {})
            photo = photo_number(req.get("state"))
            answers, routes = build_answers(req.get("questions", {}), photo)
            emit({"ok": True, "model": "hs-decide-1-flash", "checkpoint_commit": COMMIT,
                  "long_side": payload.get("long_side", 512), "latency_ms": 6.5,
                  "weights_mb": 1148.0, "peak_metal_mb": 1320.0,
                  "usage": {"input_tokens": 128, "output_tokens": 0, "image_tokens": 64},
                  "route": "accept", "answers": answers, "routes": routes})
            continue
        if cmd == "batch_infer":
            items = payload.get("items") or []
            record("batch.log", json.dumps({"mode": MODE, "count": len(items)}))
            results = []
            for pos, item in enumerate(items):
                req = item.get("request") if isinstance(item, dict) else {}
                req = req if isinstance(req, dict) else {}
                num = photo_number(req.get("state"))
                answers, routes = build_answers(req.get("questions", {}), num)
                index = pos if MODE == "exact" else BAD_INDEX[MODE]
                results.append({
                    "index": index, "id": item.get("id") if isinstance(item, dict) else "",
                    "ok": True, "model": "hs-decide-1-flash", "checkpoint_commit": COMMIT,
                    "prompt_version": 2, "answers": answers, "routes": routes,
                    "route": "accept",
                    "usage": {"input_tokens": 64, "output_tokens": 0, "image_tokens": 32},
                    "long_side": item.get("long_side", 512) if isinstance(item, dict) else 512,
                    "latency_ms": 3.5, "weights_mb": 1148.0, "peak_metal_mb": 1320.0})
            emit({"ok": True, "model": "hs-decide-1-flash", "checkpoint_commit": COMMIT,
                  "prompt_version": 2, "count": len(items), "ok_count": len(results),
                  "failed_count": 0, "items": results, "latency_ms": 4.0,
                  "weights_mb": 1148.0, "peak_metal_mb": 1320.0,
                  "usage": {"input_tokens": 64 * len(items), "output_tokens": 0,
                            "image_tokens": 32 * len(items)}})
            continue
        emit({"ok": False, "code": "BAD_REQUEST", "error": "unknown command " + repr(cmd)})
    return 0


if __name__ == "__main__":
    sys.exit(main())
'''

JSON_PROBE_SOURCE = r'''#include "core/json.h"
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <string>

namespace {

int failures = 0;

void expect(const std::string& name, bool ok) {
  std::printf("case=%s %s\n", name.c_str(), ok ? "PASS" : "FAIL");
  if (!ok) ++failures;
}

bt::JsonVal parse_doc(const std::string& text, bool& ok) {
  bt::JsonVal root;
  std::string err;
  bt::JsonParser parser(text);
  ok = parser.parse(root, err);
  return root;
}

bt::JsonVal num_val(double d) {
  bt::JsonVal v;
  v.kind = bt::JsonVal::Number;
  v.num = d;
  return v;
}

void check_accept(const std::string& name, const std::string& text, int32_t want) {
  bool parsed = false;
  bt::JsonVal root = parse_doc(text, parsed);
  int32_t out = 0;
  const bool got = parsed && root.try_get_exact_i32("v", out) && out == want;
  expect("accept_" + name, got);
}

void check_reject_val(const std::string& name, const bt::JsonVal& root) {
  int32_t out = 12345;
  const bool got = root.try_get_exact_i32("v", out);
  expect("reject_" + name, !got && out == 12345);
}

void check_reject_text(const std::string& name, const std::string& text) {
  bool parsed = false;
  bt::JsonVal root = parse_doc(text, parsed);
  check_reject_val(name, root);
}

void check_get_i_val(const std::string& name, const bt::JsonVal& root, int32_t want) {
  expect("get_i_" + name, root.get_i("v", 7) == want);
}

void check_get_i_text(const std::string& name, const std::string& text, int32_t want) {
  bool parsed = false;
  bt::JsonVal root = parse_doc(text, parsed);
  check_get_i_val(name, root, parsed && root.is_obj() ? want : -999);
}

}  // namespace

int main() {
  check_accept("zero", "{\"v\":0}", 0);
  check_accept("three", "{\"v\":3}", 3);
  check_accept("neg_one", "{\"v\":-1}", -1);
  check_accept("int32_min", "{\"v\":-2147483648}", std::numeric_limits<int32_t>::min());
  check_accept("int32_max", "{\"v\":2147483647}", std::numeric_limits<int32_t>::max());

  check_reject_text("float_0_4", "{\"v\":0.4}");
  check_reject_text("float_1_5", "{\"v\":1.5}");
  check_reject_text("float_neg_0_1", "{\"v\":-0.1}");
  check_reject_text("float_1e30", "{\"v\":1e30}");
  check_reject_text("float_neg_1e30", "{\"v\":-1e30}");
  check_reject_text("float_int32_max_plus_1", "{\"v\":2147483648}");
  check_reject_text("float_int32_min_minus_1", "{\"v\":-2147483649}");
  check_reject_text("string_zero", "{\"v\":\"0\"}");
  check_reject_text("bool_true", "{\"v\":true}");
  check_reject_text("null_value", "{\"v\":null}");
  check_reject_text("missing_key", "{}");
  check_reject_text("array_root", "[0]");

  check_reject_val("nan", [] {
    bt::JsonVal obj;
    obj.kind = bt::JsonVal::Object;
    obj.obj["v"] = num_val(std::numeric_limits<double>::quiet_NaN());
    return obj;
  }());
  check_reject_val("inf", [] {
    bt::JsonVal obj;
    obj.kind = bt::JsonVal::Object;
    obj.obj["v"] = num_val(std::numeric_limits<double>::infinity());
    return obj;
  }());
  check_reject_val("neg_inf", [] {
    bt::JsonVal obj;
    obj.kind = bt::JsonVal::Object;
    obj.obj["v"] = num_val(-std::numeric_limits<double>::infinity());
    return obj;
  }());

  check_get_i_text("int_three", "{\"v\":3}", 3);
  check_get_i_text("int_max", "{\"v\":2147483647}", std::numeric_limits<int32_t>::max());
  check_get_i_text("int_min", "{\"v\":-2147483648}", std::numeric_limits<int32_t>::min());
  check_get_i_text("rounds_positive_fraction", "{\"v\":2.6}", 3);
  check_get_i_text("rounds_negative_fraction", "{\"v\":-2.6}", -3);
  check_get_i_text("missing_key_default", "{}", 7);
  check_get_i_text("string_default", "{\"v\":\"x\"}", 7);
  check_get_i_val("overflow_1e30", [] {
    bt::JsonVal obj;
    obj.kind = bt::JsonVal::Object;
    obj.obj["v"] = num_val(1e30);
    return obj;
  }(), 7);
  check_get_i_val("overflow_neg_1e30", [] {
    bt::JsonVal obj;
    obj.kind = bt::JsonVal::Object;
    obj.obj["v"] = num_val(-1e30);
    return obj;
  }(), 7);
  check_get_i_val("nan", [] {
    bt::JsonVal obj;
    obj.kind = bt::JsonVal::Object;
    obj.obj["v"] = num_val(std::numeric_limits<double>::quiet_NaN());
    return obj;
  }(), 7);
  check_get_i_val("inf", [] {
    bt::JsonVal obj;
    obj.kind = bt::JsonVal::Object;
    obj.obj["v"] = num_val(std::numeric_limits<double>::infinity());
    return obj;
  }(), 7);
  check_get_i_val("neg_inf", [] {
    bt::JsonVal obj;
    obj.kind = bt::JsonVal::Object;
    obj.obj["v"] = num_val(-std::numeric_limits<double>::infinity());
    return obj;
  }(), 7);

  std::printf("failures=%d\n", failures);
  return failures == 0 ? 0 : 1;
}
'''

BATCH_PROBE_SOURCE = r'''#include "silicon/decisional_engine.h"
#include <cstdio>
#include <string>
#include <vector>

namespace {

bt::DecisionRequest make_request(const std::string& photo) {
  bt::DecisionRequestBuilder builder(
      "{\"photo\":\"" + photo + "\",\"telemetry\":{\"luma_mean\":42.0}}");
  builder.add_image_base64(photo, "QUJD");
  builder.add_noul("blur", "Is the photo blurred by camera shake?", "crisp", "soft");
  bt::DecisionRequest req;
  std::string err;
  if (!builder.ok() || !builder.build(req, err)) {
    std::printf("BUILD_FAIL %s\n", builder.error().empty() ? err.c_str() : builder.error().c_str());
  }
  return req;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 4) return 2;
  bt::DecisionalEngine::Config cfg;
  cfg.model_dir = argv[1];
  cfg.helper_python = argv[2];
  cfg.helper_script = argv[3];
  cfg.idle_evict_sec = 0;
  bt::DecisionalEngine& engine = bt::DecisionalEngine::shared();
  std::string err;
  if (!engine.start(cfg, err)) {
    std::printf("START_FAILED %s\n", err.c_str());
    return 3;
  }
  std::vector<bt::DecisionRequest> requests;
  for (int i = 0; i < 4; ++i) requests.push_back(make_request("p" + std::to_string(i)));
  std::vector<bt::DecisionOutcome> outcomes;
  const bool all_ok = engine.batch_infer(requests, outcomes);
  std::printf("all_ok=%d total=%zu\n", all_ok ? 1 : 0, outcomes.size());
  for (size_t i = 0; i < outcomes.size(); ++i) {
    const bt::DecisionOutcome& o = outcomes[i];
    const double noul = o.log.answers.empty() ? -1.0 : o.log.answers[0].noul;
    std::printf("item=%zu ok=%d code=%s answers=%zu noul=%.2f err=%s\n", i, o.ok ? 1 : 0,
                o.code.c_str(), o.log.answers.size(), noul, o.err.c_str());
  }
  engine.stop();
  std::printf("stopped=%d\n", engine.running() ? 0 : 1);
  return 0;
}
'''


def clang() -> str | None:
    path = shutil.which("clang++")
    check("clang_available", path is not None)
    return path


def cpp_flags() -> list[str]:
    return ["-std=c++17", "-O2", "-fno-fast-math", "-fobjc-arc", "-Wall", "-Wextra",
            "-Wno-unused-parameter", "-I", str(ROOT / "src")]


def ubsan_supported(bin_path: Path, source: Path) -> bool:
    probe_src = OUT_DIR / "ubsan_probe.cpp"
    probe_src.write_text("int main() { return 0; }\n", encoding="utf-8")
    build = subprocess.run([str(bin_path), "-std=c++17", "-fsanitize=undefined",
                            str(probe_src), "-o", str(OUT_DIR / "ubsan_probe")],
                           capture_output=True, text=True, timeout=120)
    return build.returncode == 0


def run_json_probe() -> None:
    compiler = clang()
    if compiler is None:
        return
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    source = OUT_DIR / "p24_json_probe.cpp"
    source.write_text(JSON_PROBE_SOURCE, encoding="utf-8")
    binary = OUT_DIR / "p24_json_probe"
    sanitized = ubsan_supported(Path(compiler), source)
    check("ubsan_probe_builds", True, f"supported={sanitized}")
    flags = cpp_flags() + (["-fsanitize=undefined", "-fno-sanitize-recover=undefined"]
                           if sanitized else [])
    build = subprocess.run([compiler, *flags, str(source), "-o", str(binary)],
                           capture_output=True, text=True, timeout=300)
    if not check("json_probe_compiles", build.returncode == 0, (build.stderr or "")[-300:]):
        return
    proc = subprocess.run([str(binary)], capture_output=True, text=True, timeout=120)
    out = proc.stdout or ""
    err = proc.stderr or ""
    cases = dict(re.findall(r"case=(\S+) (PASS|FAIL)", out))
    check("json_probe_exits_zero", proc.returncode == 0,
          f"rc={proc.returncode} {(err + out).strip()[-200:]}")
    check("json_probe_no_ubsan_report",
          "runtime error:" not in err and "UndefinedBehaviorSanitizer" not in err
          and "AddressSanitizer" not in err and "ThreadSanitizer" not in err,
          err.strip()[-200:])
    accepted = ("accept_zero", "accept_three", "accept_neg_one", "accept_int32_min",
                "accept_int32_max")
    check("exact_i32_accepts_integers",
          all(cases.get(name) == "PASS" for name in accepted),
          str({name: cases.get(name) for name in accepted}))
    rejected = ("reject_float_0_4", "reject_float_1_5", "reject_float_neg_0_1",
                "reject_float_1e30", "reject_float_neg_1e30", "reject_float_int32_max_plus_1",
                "reject_float_int32_min_minus_1", "reject_string_zero", "reject_bool_true",
                "reject_null_value", "reject_missing_key", "reject_array_root", "reject_nan",
                "reject_inf", "reject_neg_inf")
    check("exact_i32_rejects_non_integers",
          all(cases.get(name) == "PASS" for name in rejected),
          str({name: cases.get(name) for name in rejected if cases.get(name) != "PASS"}))
    get_i_cases = ("get_i_int_three", "get_i_int_max", "get_i_int_min",
                   "get_i_rounds_positive_fraction", "get_i_rounds_negative_fraction",
                   "get_i_missing_key_default", "get_i_string_default", "get_i_overflow_1e30",
                   "get_i_overflow_neg_1e30", "get_i_nan", "get_i_inf", "get_i_neg_inf")
    check("get_i_guards_non_finite_and_overflow",
          all(cases.get(name) == "PASS" for name in get_i_cases),
          str({name: cases.get(name) for name in get_i_cases if cases.get(name) != "PASS"}))
    check("get_i_keeps_integer_rounding", cases.get("get_i_rounds_positive_fraction") == "PASS"
          and cases.get("get_i_rounds_negative_fraction") == "PASS")


def build_engine_objects() -> bool:
    compiler = clang()
    if compiler is None:
        return False
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ok = True
    for source in (ENGINE_MM, MODEL_MANAGER_MM, PLATFORM_CPP):
        obj = OUT_DIR / (source.stem + ".o")
        proc = subprocess.run([compiler, *cpp_flags(), "-c", str(source), "-o", str(obj)],
                              capture_output=True, text=True, timeout=300)
        warnings = [line for line in (proc.stderr or "").splitlines() if "warning:" in line]
        if not check(f"engine_compiles_clean_{source.name}",
                     proc.returncode == 0 and not warnings,
                     (proc.stderr or "")[-300:] if proc.returncode != 0 else "; ".join(warnings[:3])):
            ok = False
    return ok


def build_batch_probe() -> Path | None:
    compiler = clang()
    if compiler is None:
        return None
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    source = OUT_DIR / "p24_batch_probe.cpp"
    source.write_text(BATCH_PROBE_SOURCE, encoding="utf-8")
    obj = OUT_DIR / "p24_batch_probe.o"
    build = subprocess.run([compiler, *cpp_flags(), "-c", str(source), "-o", str(obj)],
                           capture_output=True, text=True, timeout=300)
    if not check("batch_probe_compiles", build.returncode == 0, (build.stderr or "")[-300:]):
        return None
    binary = OUT_DIR / "p24_batch_probe"
    link = subprocess.run([compiler, str(obj), str(OUT_DIR / "decisional_engine.o"),
                           str(OUT_DIR / "model_manager.o"), str(OUT_DIR / "platform_compat.o"),
                           "-framework", "Foundation", "-lcompression", "-lz",
                           "-o", str(binary)],
                          capture_output=True, text=True, timeout=300)
    if not check("batch_probe_links", link.returncode == 0, (link.stderr or "")[-300:]):
        return None
    return binary


def run_batch_mode(binary: Path, mode: str, state_name: str) -> tuple[subprocess.CompletedProcess | None, Path]:
    state = OUT_DIR / state_name
    if state.exists():
        shutil.rmtree(state)
    state.mkdir(parents=True, exist_ok=True)
    (state / "stub_decide_worker.py").write_text(STUB_WORKER, encoding="utf-8")
    env = dict(os.environ)
    env["BLAZINGTABLE_DECIDE_MODEL_DIR"] = str(state / "fake_bundle")
    env["BLAZINGTABLE_DECIDE_PYTHON"] = sys.executable
    env["BLAZINGTABLE_DECIDE_WORKER"] = str(state / "stub_decide_worker.py")
    env["STUB_STATE_DIR"] = str(state)
    env["STUB_INDEX_MODE"] = mode
    argv = [str(binary), str(state / "fake_bundle"), sys.executable,
            str(state / "stub_decide_worker.py")]
    proc = subprocess.run(argv, capture_output=True, text=True, timeout=180, env=env, cwd=str(ROOT))
    return proc, state


def test_static_contract() -> None:
    json_h = JSON_H.read_text(encoding="utf-8")
    mm = ENGINE_MM.read_text(encoding="utf-8")
    check("json_header_includes_math_and_limits",
          "#include <cmath>" in json_h and "#include <cstdint>" in json_h
          and "#include <limits>" in json_h)
    check("json_header_declares_exact_i32",
          "bool try_get_exact_i32(const std::string& k, int32_t& out) const" in json_h
          and "std::isfinite(d)" in json_h and "std::trunc(d) != d" in json_h
          and "std::numeric_limits<int32_t>::max()" in json_h
          and "std::numeric_limits<int32_t>::min()" in json_h)
    check("json_get_i_guards_before_llround",
          "if (!std::isfinite(d)" in json_h and "return int32_t(std::llround(d));" in json_h)
    check("batch_infer_uses_exact_index",
          'item.try_get_exact_i32("index"' in mm
          and 'item.get_i("index", -1)' not in mm)
    check("engine_keeps_strict_index_bounds",
          "echoed < 0 || size_t(echoed) >= pending.size() || chunk_done[size_t(echoed)]" in mm
          and "helper response is missing a batch item result" in mm
          and "fallback_from = base;" in mm)
    check("engine_no_fast_math", "-ffast-math" not in mm)
    check("json_header_no_fast_math_pragma", "fast-math" not in json_h)
    banned = ("Depth Anything V2", "CLIP", "LFM3-1.7B")
    offenders = [f"{p.name}:{b}" for p in (JSON_H, ENGINE_MM)
                 for b in banned if b in p.read_text(encoding="utf-8")]
    check("p24_files_no_banned_models", not offenders, ", ".join(offenders))
    needles = ["/" + "Users/", "/" + "Volumes/"]
    bad_paths = [p.name for p in (JSON_H, ENGINE_MM, Path(__file__).resolve())
                 if any(n in p.read_text(encoding="utf-8") for n in needles)]
    check("p24_files_no_workstation_paths", not bad_paths, ", ".join(bad_paths))


def test_batch_exact_indices(binary: Path) -> None:
    proc, state = run_batch_mode(binary, "exact", "exact_state")
    if proc is None:
        return
    out = proc.stdout or ""
    check("exact_exits_zero", proc.returncode == 0,
          ((proc.stderr or "") + out)[-300:])
    check("exact_all_items_ok", "all_ok=1 total=4" in out, out[:200])
    rows = re.findall(r"item=(\d+) ok=1 code= answers=1 noul=([0-9.]+)", out)
    mapping: dict[int, float] = {int(i): float(v) for i, v in rows}
    want = {i: round(0.80 + 0.04 * i, 2) for i in range(4)}
    check("exact_indices_attach_to_right_slots",
          len(rows) == 4 and all(abs(mapping.get(i, -1.0) - want[i]) < 0.005 for i in range(4)),
          f"got={mapping} want={want}")
    batches = [re.search(r"\"count\": (\d+)", ln) for ln in
               (state / "batch.log").read_text(encoding="utf-8").splitlines()]
    counts = [int(m.group(1)) for m in batches if m]
    check("exact_single_batch_rpc", counts == [4], str(counts))


def test_batch_rejects_bad_indices(binary: Path) -> None:
    for mode, needle in (("float04", "index 0.4"),
                         ("float10001", "index 1.0001"),
                         ("overflow", "index 99999999999"),
                         ("string", "index \"0\"")):
        proc, _ = run_batch_mode(binary, mode, f"{mode}_state")
        if proc is None:
            continue
        out = proc.stdout or ""
        tag = mode
        check(f"{tag}_exits_zero", proc.returncode == 0,
              ((proc.stderr or "") + out)[-300:])
        check(f"{tag}_reports_failure", "all_ok=0 total=4" in out, out[:200])
        ok_items = re.findall(r"item=\d+ ok=1", out)
        failed = re.findall(r"item=(\d+) ok=0 code=DECISION_FAILED", out)
        check(f"{tag}_fails_every_item_no_misattachment",
              sorted(int(i) for i in failed) == [0, 1, 2, 3] and not ok_items,
              f"failed={failed} ok={ok_items} ({needle})")
        missing = re.findall(r"err=helper response is missing a batch item result", out)
        check(f"{tag}_missing_result_sweep", len(missing) == 4, str(len(missing)))


def main() -> int:
    test_static_contract()
    run_json_probe()
    if build_engine_objects():
        binary = build_batch_probe()
        if binary is not None:
            test_batch_exact_indices(binary)
            test_batch_rejects_bad_indices(binary)
    print(f"\nPASS={PASS} FAIL={FAIL}")
    return 0 if FAIL == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
