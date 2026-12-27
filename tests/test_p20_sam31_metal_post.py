#!/usr/bin/env python3
"""P20 Track B2 gate — SAM 3.1 sub-stage telemetry, Metal 4 FP32 postprocess and parity.

Contract proofs (run without model weights, CI-safe):
  * `src/metal/sam31_postprocess_fp32.metal` is precompiled into `spatial_kernels.metallib`
    (compile + link steps present in CMakeLists.txt, no `-ffast-math`, zero
    `newLibraryWithSource:` anywhere in the SAM 3.1 island);
  * every `sam31_*` kernel name is present in the linked metallib;
  * `sam31_mask_engine.mm` resolves `spatial_kernels.metallib` through
    `resolve_metallib_path()` and fail-loud `SAM31_METAL_*` diagnostics, and never
    falls back to CPU postprocess loops;
  * CoreML stays on `MLComputeUnitsCPUAndGPU` (no `MLComputeUnitsAll`), zero extra
    CoreML models (no Depth Anything / CLIP), no MetalFX.

Live proofs (when the canonical SAM 3.1 + BiRefNet v2 weights are installed):
  * warm runs of `text:person`, `text:sky` and `subject` emit the structured
    `[sam31_timing]` sub-stage breakdown (`disk_reconstruct_ms`, `text_enc_ms`,
    `detector_ms`, `decode_union_ms`, `edge_band_ms`, `jbf_ms`, `guided_ms`,
    `feather_ms`, `resize_rotate_ms`, `postprocess_ms`, `metal_postprocess`);
  * a warm text disk-cache hit never runs or maps the TextEncoder (`text_live_ms == 0`);
  * `postprocess_ms` is >= 4x faster than the documented CPU residual budget from
    `silicon-wall-breaker.md` (121.56 / 85.81 / 92.45 ms -> <= 30.42 / 21.45 / 23.11 ms);
  * repeated warm runs agree at IoU >= 0.999;
  * when `BLAZINGTABLE_P20_BASELINE_CLI` points at a pre-change binary, masks reach
    IoU >= 0.999 and max soft-mask abs error <= 5e-4 against that baseline.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "bench"))
import btio  # noqa: E402

PASS = 0
FAIL = 0
CLI = str(btio.CLI)
GEN = str(btio.GEN)
BUILD = ROOT / "build"
METALLIB = BUILD / "spatial_kernels.metallib"
METAL_SRC = ROOT / "src" / "metal" / "sam31_postprocess_fp32.metal"
SAM31_FILES = sorted((ROOT / "src" / "silicon").glob("sam31_*")) + [METAL_SRC]

KERNELS = (
    "sam31_decode_union_f16",
    "sam31_decode_union_f32",
    "sam31_edge_row_minmax_f32",
    "sam31_edge_band_f32",
    "sam31_active_upsample_u8",
    "sam31_box_blur_h_f32",
    "sam31_box_blur_v_f32",
    "sam31_mul_blur_h_f32",
    "sam31_guided_solve_f32",
    "sam31_guided_apply_f32",
    "sam31_jbf_cw_fill_f32",
    "sam31_jbf_band_f32",
    "sam31_gate_blend_f32",
    "sam31_clamp_affine_f32",
    "sam31_invert_clamp_f32",
    "sam31_resample_bilinear_f32",
    "sam31_resize_rotate_f32",
    "sam31_biref_union_f32",
)

CPU_RESIDUAL_BUDGET_MS = {
    "person": 121.56 / 4.0,
    "sky": 85.81 / 4.0,
    "subject": 92.45 / 4.0,
}


def check(name: str, ok: bool, detail: str = "") -> None:
    global PASS, FAIL
    if ok:
        PASS += 1
        print(f"[PASS] {name}" + (f": {detail}" if detail else ""), flush=True)
    else:
        FAIL += 1
        print(f"[FAIL] {name}" + (f": {detail}" if detail else ""), flush=True)


def run(cmd, timeout: int = 1200, env=None):
    try:
        p = subprocess.run([str(x) for x in cmd], capture_output=True, text=True,
                           timeout=timeout, env=env)
        return p.returncode, p.stdout, p.stderr
    except subprocess.TimeoutExpired as exc:
        return 124, "", f"timeout: {exc}"


def json_or_empty(text: str):
    try:
        return json.loads(text)
    except Exception:
        return {}


def model_root() -> Path:
    env_dir = os.environ.get("BLAZINGTABLE_MODELS")
    if env_dir:
        return Path(env_dir)
    return Path.home() / ".local" / "share" / "blazingtable" / "models"


def sam_weights_installed() -> bool:
    root = model_root()
    return (
        (root / "sam31" / "SAM3.1_ImageEncoder_FP16.mlmodelc").is_dir()
        and (root / "sam31" / "SAM3.1_Detector_FP16.mlmodelc").is_dir()
        and (root / "sam31" / "SAM3.1_TextEncoder_FP16.mlmodelc").is_dir()
        and (root / "sam31" / "bpe_simple_vocab_16e6.txt.gz").is_file()
        and (root / "birefnet_v2" / "birefnet_v2_lite_1024_fp16.mlmodelc").is_dir()
    )


def parse_timings(stderr: str) -> list[dict]:
    rows = []
    for line in stderr.splitlines():
        marker = "[sam31_timing] "
        if marker not in line:
            continue
        try:
            rows.append(json.loads(line.split(marker, 1)[1]))
        except Exception:
            continue
    return rows


def mask_stats(path: Path) -> tuple[list[int], float]:
    _w, _h, ch, px = btio.png_pixels16(path)
    assert ch == 1, f"expected single-channel mask PNG, got {ch}"
    cov = sum(1 for v in px if v >= 32768) / max(len(px), 1)
    return px, cov


def mask_compare(a: Path, b: Path) -> dict:
    pa, ca = mask_stats(a)
    pb, cb = mask_stats(b)
    if len(pa) != len(pb):
        return {"iou": 0.0, "max_abs_err": 1.0, "cov_a": ca, "cov_b": cb, "dims_match": False}
    inter = union = 0
    maxd = 0
    for x, y in zip(pa, pb):
        ax = x >= 32768
        ay = y >= 32768
        if ax and ay:
            inter += 1
        if ax or ay:
            union += 1
        d = abs(int(x) - int(y))
        if d > maxd:
            maxd = d
    return {
        "iou": 1.0 if union == 0 else inter / union,
        "max_abs_err": maxd / 65535.0,
        "cov_a": ca,
        "cov_b": cb,
        "dims_match": True,
    }


def static_checks() -> None:
    for name, path in (("blazingtable", Path(CLI)), ("spatial_kernels.metallib", METALLIB),
                       ("sam31_postprocess_fp32.metal", METAL_SRC)):
        check(f"artifact_{name}", path.is_file())
    cmake = (ROOT / "CMakeLists.txt").read_text()
    check("cmake_compiles_sam31_postprocess_air",
          "src/metal/sam31_postprocess_fp32.metal" in cmake
          and "sam31_postprocess_fp32.air" in cmake
          and re.search(r"xcrun metal [^\n]*\$\{METAL_SAM31_POST_SRC\} [^\n]*-o \$\{METAL_SAM31_POST_AIR\}", cmake) is not None,
          "compile + air rules present")
    link_line = next((l for l in cmake.splitlines() if "xcrun metallib" in l), "")
    check("cmake_links_sam31_postprocess_into_spatial_metallib",
          "METAL_SAM31_POST_AIR" in link_line, link_line[-140:])
    check("cmake_no_fast_math",
          re.search(r"(?:^|\s)(-ffast-math|-Ofast)(?:\s|$)", cmake) is None
          and "-fno-fast-math" in cmake)

    metal_text = METAL_SRC.read_text()
    missing_src = [k for k in KERNELS if k not in metal_text]
    check("metal_source_defines_all_kernels", not missing_src, f"missing={missing_src}")

    banned_hits = []
    for path in SAM31_FILES:
        code_lines = []
        for line in path.read_text().splitlines():
            stripped = line.strip()
            if stripped.startswith("//") or stripped.startswith("*") or stripped.startswith("/*"):
                continue
            code_lines.append(line.split("//", 1)[0])
        code = "\n".join(code_lines)
        for token in ("newLibraryWithSource", "MLComputeUnitsAll", "MLComputeUnitsCPUOnly",
                      "Depth Anything", "depth_anything", "MetalFX", "metal4_bayer_vst",
                      "sam21_encoder"):
            if token in code:
                banned_hits.append(f"{path.name}:{token}")
    check("sam31_island_no_runtime_compile_or_banned_tokens", not banned_hits, str(banned_hits[:4]))

    engine_text = (ROOT / "src" / "silicon" / "sam31_mask_engine.mm").read_text()
    models_text = (ROOT / "src" / "silicon" / "sam31_models.mm").read_text()
    check("sam31_engine_uses_precompiled_metallib_and_fails_loud",
          "resolve_metallib_path(" in engine_text
          and "newLibraryWithURL:" in engine_text
          and "SAM31_METAL_MISSING" in engine_text
          and "newLibraryWithFile:" not in engine_text)
    check("sam31_coreml_cpu_and_gpu_preserved",
          'compute_units = "CPU_AND_GPU"' in models_text)
    check("sam31_no_cpu_guided_or_jbf_fallback_symbols",
          "guided_filter_rgb_f32" not in (ROOT / "src" / "silicon" / "sam31_tensor_utils.mm").read_text()
          and "joint_bilateral_conf_band_f32" not in (ROOT / "src" / "silicon" / "sam31_tensor_utils.mm").read_text())

    if METALLIB.is_file():
        rc, out, _err = run(["strings", "-a", str(METALLIB)], timeout=120)
        missing = [k for k in KERNELS if k not in out]
        check("metallib_has_all_sam31_kernels", rc == 0 and not missing, f"missing={missing}")


def mask_int(px: list[int], thr: int = 32768) -> list[int]:
    return [1 if v >= thr else 0 for v in px]


def live_checks(tmp: Path) -> None:
    if not sam_weights_installed():
        check("live_checks_skipped_no_weights", True, f"weights not installed under {model_root()}")
        return
    arw = os.environ.get("BLAZINGTABLE_P20_ARW", "")
    src = Path(arw) if arw and Path(arw).is_file() else None
    if src is None:
        dng = tmp / "fixture.dng"
        rc, _out, err = run([GEN, dng, "512", "384"], timeout=180)
        check("synthetic_fixture_generated", rc == 0 and dng.is_file(), err[-160:])
        src = dng if dng.is_file() else None
    if src is None:
        check("fixture_available", False, "no ARW fixture and gen_torture_dng failed")
        return
    is_real_raw = src.suffix.lower() == ".arw"
    width = 2400 if is_real_raw else 1024
    baseline_cli = os.environ.get("BLAZINGTABLE_P20_BASELINE_CLI", "")
    baseline_ok = bool(baseline_cli) and Path(baseline_cli).is_file()

    def render(cli: str, out_png: Path, mask_png: Path, mode: str):
        rc, out, err = run([cli, "render", str(src), str(out_png), "--overwrite",
                            "--no-grade-autoload", "--width", str(width),
                            "--ai-mask", mode, "--ai-mask-out", str(mask_png),
                            "--log-json"], timeout=1800)
        return rc, json_or_empty(out), parse_timings(err), err

    coverages = {}
    for mode, name in (("text:person", "person"), ("text:sky", "sky"), ("subject", "subject")):
        out_dir = tmp / name
        out_dir.mkdir(parents=True, exist_ok=True)
        warmup = render(CLI, out_dir / "warm0.png", out_dir / "mask_warm0.png", mode)
        check(f"{name}_warmup_renders", warmup[0] == 0 and warmup[1].get("ok") is True,
              f"rc={warmup[0]} {warmup[3][-160:]}")
        rc, doc, tms, err = render(CLI, out_dir / "warm1.png", out_dir / "mask_warm1.png", mode)
        ai = doc.get("ai") or {}
        check(f"{name}_warm_renders_clean",
              rc == 0 and doc.get("ok") is True
              and doc.get("audit", {}).get("nan_count") == 0
              and doc.get("audit", {}).get("inf_count") == 0,
              f"rc={rc} mask_ms={ai.get('mask_ms')} {err[-160:]}")
        row = next((t for t in tms if t.get("phase") == "mask"), None)
        check(f"{name}_emits_sam31_timing_breakdown",
              row is not None and row.get("metal_postprocess") is True
              and all(k in row for k in ("disk_reconstruct_ms", "text_enc_ms", "detector_ms",
                                         "decode_union_ms", "edge_band_ms", "refine_ms",
                                         "jbf_ms", "guided_ms", "feather_ms",
                                         "resize_rotate_ms", "postprocess_ms")),
              json.dumps(row)[:240] if row else "no [sam31_timing] line on stderr")
        if row is None:
            continue
        post = float(row.get("postprocess_ms", 1e9))
        budget = CPU_RESIDUAL_BUDGET_MS[name]
        check(f"{name}_postprocess_beats_cpu_budget_{budget:.2f}ms",
              post <= budget,
              f"postprocess_ms={post:.3f} (budget {budget:.2f}, speedup {CPU_RESIDUAL_BUDGET_MS[name] * 4.0 / max(post, 1e-6):.1f}x vs CPU residual)")
        check(f"{name}_refine_resize_matches_postprocess",
              abs(float(row.get("refine_resize_ms", -1.0)) - post) <= 0.01
              and float(row.get("refine_resize_ms", -1.0)) > 0.0,
              f"refine_resize_ms={row.get('refine_resize_ms')} postprocess_ms={post:.3f}")
        check(f"{name}_sub_stages_non_negative_and_consistent",
              all(float(row.get(k, 0.0)) >= 0.0 for k in ("edge_band_ms", "jbf_ms", "guided_ms", "feather_ms", "resize_rotate_ms"))
              and float(row.get("edge_band_ms", 0.0)) + float(row.get("refine_ms", 0.0))
              + float(row.get("feather_ms", 0.0)) + float(row.get("resize_rotate_ms", 0.0)) <= post + 1.0,
              f"edge={row.get('edge_band_ms')} refine={row.get('refine_ms')} resize={row.get('resize_rotate_ms')}")
        if name == "subject":
            check("subject_guided_filter_ran_on_metal", float(row.get("guided_ms", 0.0)) > 0.0,
                  f"guided_ms={row.get('guided_ms')} work_mask_gpu={row.get('work_mask_gpu')}")
        else:
            check(f"{name}_jbf_band_ran_on_metal", float(row.get("jbf_ms", 0.0)) > 0.0,
                  f"jbf_ms={row.get('jbf_ms')} edge_band_ms={row.get('edge_band_ms')}")
        if row.get("text_disk_cache_hit") is True:
            check(f"{name}_text_encoder_skipped_on_warm_disk_hit",
                  float(row.get("text_live_ms", 1.0)) == 0.0 and float(row.get("text_enc_ms", 1.0)) < 5.0,
                  f"text_disk_cache_ms={row.get('text_disk_cache_ms')} text_live_ms={row.get('text_live_ms')}")
        check(f"{name}_text_cache_consistent",
              (row.get("text_disk_cache_hit") is True or row.get("text_mem_cache_hit") is True
               or float(row.get("text_live_ms", 0.0)) > 0.0))
        check(f"{name}_disk_reconstruct_measured", float(row.get("disk_reconstruct_ms", -1.0)) >= 0.0,
              f"disk_reconstruct_ms={row.get('disk_reconstruct_ms')} disk_load_ms={row.get('disk_load_ms')}")
        print(f"[LIVE] {name} timing row: {json.dumps(row)}", flush=True)

        rc2, doc2, _tms2, err2 = render(CLI, out_dir / "warm2.png", out_dir / "mask_warm2.png", mode)
        check(f"{name}_repeat_warm_render_ok", rc2 == 0 and doc2.get("ok") is True, err2[-160:])
        if rc2 == 0:
            m = mask_compare(out_dir / "mask_warm1.png", out_dir / "mask_warm2.png")
            coverages[name] = m["cov_b"]
            check(f"{name}_warm_repeat_parity",
                  m["dims_match"] and m["iou"] >= 0.999 and m["max_abs_err"] <= 1e-3,
                  f"IoU={m['iou']:.6f} max_abs_err={m['max_abs_err']:.3e} coverage={m['cov_b']:.4f}")
        if baseline_ok:
            base_dir = tmp / f"base_{name}"
            base_dir.mkdir(parents=True, exist_ok=True)
            render(baseline_cli, base_dir / "b0.png", base_dir / "mask_b0.png", mode)
            brc, _bdoc, _btms, berr = render(baseline_cli, base_dir / "b1.png", base_dir / "mask_b1.png", mode)
            check(f"{name}_baseline_reference_rendered", brc == 0, berr[-160:])
            if brc == 0:
                m = mask_compare(base_dir / "mask_b1.png", out_dir / "mask_warm1.png")
                check(f"{name}_baseline_parity_iou_ge_0.999",
                      m["dims_match"] and m["iou"] >= 0.999 and m["max_abs_err"] <= 5e-4,
                      f"IoU={m['iou']:.6f} max_abs_err={m['max_abs_err']:.3e} "
                      f"coverage base={m['cov_a']:.4f} new={m['cov_b']:.4f}")

    if is_real_raw and coverages:
        check("real_raw_exercises_non_trivial_matte",
              max(coverages.values()) >= 0.01,
              f"coverage={json.dumps({k: round(v, 4) for k, v in coverages.items()})}")
    if not baseline_ok:
        check("baseline_parity_skipped_no_baseline_cli", True,
              "set BLAZINGTABLE_P20_BASELINE_CLI to prove IoU >= 0.999 against the pre-change binary")


def main() -> int:
    static_checks()
    with tempfile.TemporaryDirectory(prefix="p20-sam31-") as tmp:
        live_checks(Path(tmp))
    print(f"P20 B2 SAM 3.1 Metal postprocess: passed={PASS} failed={FAIL}", flush=True)
    return 1 if FAIL else 0


if __name__ == "__main__":
    sys.exit(main())
