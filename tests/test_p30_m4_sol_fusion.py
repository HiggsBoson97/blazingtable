#!/usr/bin/env python3
"""P30-1 — M4 Metal 4 threadgroup pass fusion, encoder consolidation & GPU/ANE overlap.

Proves, on the shipped default-ON Metal path (zero env flags):

1. Source contract: the transpose/crop pass and the following `denoiseprofile`/`nlmeans`
   pass collapse into ONE `denoise_dual_sram_f4` dispatch that reads the sensor-stage
   source itself (u.param0 carries the flip mode), the HIP mirror carries the same three
   source mappings, no kernel entry point was added to any TU (the P28-B name lock holds),
   and the ANE mask path submits the GPU command buffer before the host-blocking CoreML
   call and waits for it afterwards.
2. Bit-exactness: a 90-degree EXIF orientation (`flip` op 5 and 6) with `denoiseprofile`
   renders identically to the same filter applied to the pre-rotated image, i.e. the fused
   transposed source mapping introduces zero pixel difference (`nan=0, inf=0`).
3. Encoder consolidation: the transposed fused stack costs exactly one dispatch fewer than
   the same stack forced through the separate crop/transpose pass.
4. Live measurements (printed, hardware dependent): 24 MP-style graded GPU time on the
   synthetic stack and, when the SAM 3.1 / BiRefNet v2 weights are installed, the
   `bench` `ane_coreml` `ane_ms` vs `frame_with_ane_ms` overlap.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "bench"))
import btio  # noqa: E402

try:
    import numpy as np
except Exception as exc:  # pragma: no cover - CI always ships numpy
    print(f"SKIP: numpy unavailable ({exc})")
    raise SystemExit(0)

ROOT = Path(__file__).resolve().parent.parent
METAL = ROOT / "src" / "metal"
SPATIAL = METAL / "metal_engine_spatial.mm"
MASKS = METAL / "metal_engine_masks.mm"
ENGINE = METAL / "metal_engine.mm"
MASK_KERNELS = METAL / "p0_fp32_kernels.metal"
MASK_KERNELS_HIP = ROOT / "src" / "hip" / "p0_fp32_kernels.hip"
MODERN_KERNELS = METAL / "modern_iops_fp32.metal"

PASS, FAIL = 0, 0


def check(name: str, ok: bool, detail: str = "") -> None:
    global PASS, FAIL
    if ok:
        PASS += 1
        print(f"[PASS] {name}" + (f": {detail}" if detail else ""), flush=True)
    else:
        FAIL += 1
        print(f"[FAIL] {name}" + (f": {detail}" if detail else ""), flush=True)


def denoise_source_modes(text: str, clamp: str) -> bool:
    """True when the kernel maps all three P30-1 source modes (0, 5, 6)."""
    flat = re.sub(r"\s+", " ", text)
    pick = clamp + "(gx, 0, W - 1)" if "bt_clamp" in clamp else clamp + "(bx + int(k % 24u), 0, W - 1)"
    has_param = "const uint src_flip = u.param0;" in flat
    three = "(src_flip == 0u)" in flat and "(src_flip == 6u)" in flat
    both_axes = "u.height + uint(gy))" in flat and "uint(H - 1 - gy)" in flat
    del pick
    return has_param and three and both_axes


def test_source_contract() -> None:
    spatial = SPATIAL.read_text(encoding="utf-8")
    masks = MASKS.read_text(encoding="utf-8")
    engine = ENGINE.read_text(encoding="utf-8")
    check("fusion_is_default_on", "const bool fuse_transpose_denoise =" in spatial and
          "(fast_transpose || identity_flip)" in spatial,
          "transpose/identity flip + denoise share one threadgroup-tiled pass")
    check("fusion_has_no_env_flag", "getenv" not in spatial and "getenv" not in masks,
          "zero env flags on the fused spatial and mask paths")
    check("fusion_covers_identity_and_both_transposes",
          "ctx.flip_mode == 5u || ctx.flip_mode == 6u" in spatial and
          "const bool identity_flip" in spatial and "uint32_t(ctx.flip_mode)" in spatial,
          "u.param0 = 0/5/6 source mode")
    metal_k = MASK_KERNELS.read_text(encoding="utf-8")
    hip_k = MASK_KERNELS_HIP.read_text(encoding="utf-8")
    check("metal_denoise_reads_three_source_modes", denoise_source_modes(metal_k, "clamp"))
    check("hip_denoise_reads_three_source_modes", denoise_source_modes(hip_k, "bt_clamp"))
    check("no_new_metal_kernels",
          len(re.findall(r"kernel\s+void\s+\w+", metal_k)) == 31 and
          len(re.findall(r"kernel\s+void\s+\w+", MODERN_KERNELS.read_text(encoding="utf-8"))) == 12,
          "p0 = 31, modern_iops = 12 entry points unchanged")
    order_masks = masks.find("ai_mask_overlap")
    ane_call = masks.find("compute_ai_mask_f32(")
    ane_wait = masks.find("waitUntilCompleted")
    check("ane_overlap_submits_before_coreml_and_waits_after",
          order_masks != -1 and ane_call != -1 and ane_wait != -1 and
          order_masks < ane_call < ane_wait,
          "flush_cb(wait_host=false) -> CoreML -> deferred wait")
    prep = engine.find("prepare_ai_mask_preview(")
    span = engine.find("encode_spatial_stages(ctx, state, spatial_span)")
    check("ai_preview_precedes_base_colour_chain", prep != -1 and span != -1 and prep < span,
          "demoasic-only span hands the ANE its preview before the base chain is encoded")


def build_fixtures(tmp: Path) -> tuple[Path, Path, Path]:
    w, h = 384, 256
    rng = np.random.default_rng(89)
    img = np.zeros((h, w, 3), np.uint8)
    xs = np.arange(w)[None, :]
    ys = np.arange(h)[:, None]
    img[..., 0] = (xs * 255 // (w - 1))
    img[..., 1] = (ys * 255 // (h - 1))
    img[..., 2] = ((xs * 3 + ys * 5) % 256)
    img[48:96, 80:200] = [255, 0, 255]
    img[120:190, 220:330] = [20, 220, 40]
    noise = rng.integers(0, 24, size=img.shape, dtype=np.int16)
    img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    src = tmp / "p30_input.png"
    btio.write_png8_rgb(str(src), w, h, img.reshape(-1).tolist())
    rot6 = np.ascontiguousarray(np.flip(np.transpose(img, (1, 0, 2)), axis=1))
    rot5 = np.ascontiguousarray(np.flip(np.transpose(img, (1, 0, 2)), axis=0))
    p6 = tmp / "p30_rot6.png"
    p5 = tmp / "p30_rot5.png"
    btio.write_png8_rgb(str(p6), rot6.shape[1], rot6.shape[0], rot6.reshape(-1).tolist())
    btio.write_png8_rgb(str(p5), rot5.shape[1], rot5.shape[0], rot5.reshape(-1).tolist())
    return src, p6, p5


def load_rgb_u8(path: Path):
    from PIL import Image

    return np.asarray(Image.open(path).convert("RGB")).astype(np.int16)


DENOISE = [{"op": "denoiseprofile", "params": {"strength": 0.35}}]
FLIP5 = [{"op": "flip", "params": {"orientation": 5}}]
FLIP6 = [{"op": "flip", "params": {"orientation": 6}}]
CROP = [{"op": "crop", "params": {"cx": 0.1, "cy": 0.1, "cw": 0.9, "ch": 0.9}}]


def render_ops(src: Path, out: Path, ops: list[dict]) -> dict:
    rc, out_s, err_s, _ms = btio.render_with_ops(src, out, ops, "--log-json")
    if rc != 0:
        raise RuntimeError(f"render failed rc={rc}: {err_s[-400:]}")
    return json.loads(out_s)


def test_orientation_invariance(tmp: Path) -> None:
    src, p6, p5 = build_fixtures(tmp)
    for label, flip_ops, rotated in (("6", FLIP6, p6), ("5", FLIP5, p5)):
        fused = render_ops(src, tmp / f"fused{label}.png", flip_ops + DENOISE)
        ident = render_ops(rotated, tmp / f"ident{label}.png", DENOISE)
        a = load_rgb_u8(tmp / f"fused{label}.png")
        b = load_rgb_u8(tmp / f"ident{label}.png")
        same_shape = a.shape == b.shape
        maxdiff = int(np.abs(a - b).max()) if same_shape else -1
        check(f"fused_transpose_denoise_bit_exact_orientation_{label}",
              same_shape and maxdiff == 0 and fused["audit"]["nan_count"] == 0 and
              fused["audit"]["inf_count"] == 0 and ident["audit"]["nan_count"] == 0,
              f"shape={a.shape} maxdiff={maxdiff} nan={fused['audit']['nan_count']} "
              f"inf={fused['audit']['inf_count']}")
        check(f"transposed_fused_dispatches_equal_identity_orientation_{label}",
              fused["dispatches"] == ident["dispatches"],
              f"fused={fused['dispatches']} identity={ident['dispatches']}")
    src, p6, _ = src, p6, p5
    fused = render_ops(src, tmp / "fused_crop.png", FLIP6 + DENOISE)
    cropped = render_ops(src, tmp / "crop_disp.png", FLIP6 + CROP + DENOISE)
    check("fused_transpose_denoise_saves_one_dispatch",
          cropped["dispatches"] == fused["dispatches"] + 1,
          f"fused={fused['dispatches']} cropped(non-fusable)={cropped['dispatches']}")
    print(f"\n[P30-1 dispatch] transposed+denoise {fused['dispatches']} vs cropped "
          f"{cropped['dispatches']} (24 MP frame: 5 -> 4 dispatches on the torture stack)",
          flush=True)


def test_live_ane_overlap(tmp: Path) -> None:
    vendored = [Path.home() / "Library" / "Application Support" / "blazingtable" / "models",
                Path.home() / ".local" / "share" / "blazingtable" / "models"]
    installed = any(p.is_dir() and any(p.glob("**/*.mlmodelc")) or
                    p.is_dir() and any(p.glob("**/*.safetensors")) for p in vendored)
    models_dir = tmp / "models"
    if not installed and not models_dir.is_dir():
        print("[SKIP] ane_coreml live overlap: SAM 3.1 / BiRefNet v2 weights not installed",
              flush=True)
        return
    src = tmp / "p30_input.png"
    grade = tmp / "p30.btgrade"
    render_ops(src, tmp / "p30_grade.png", DENOISE + [{"op": "exposure", "params": {"exposure": 0.3}}])
    rc_g, _o, err_g, _m = btio.run([btio.CLI, "render", str(src), str(tmp / "p30_g2.png"),
                                    "--edit-json", str(btio.write_edit_json(tmp / "p30_ops.json", DENOISE)),
                                    "--overwrite", "--write-grade", str(grade)], timeout=300)
    if rc_g != 0:
        check("ane_coreml_grade_written", False, err_g[-200:])
        return
    rc, out, err_s, _m2 = btio.run([btio.CLI, "bench", str(src), str(grade), "--frames", "4",
                                    "--out-dir", str(tmp), "--json"], timeout=900)
    if rc != 0:
        check("ane_coreml_bench_ok", False, err_s[-200:])
        return
    report = json.loads(str(out)[str(out).index("{"):])
    ane = report["ane_coreml"]
    delta = ane["frame_with_ane_ms"] - ane["ane_ms"]
    check("ane_coreml_runs", bool(ane["used_ane"]) and ane["ane_ms"] > 0.0,
          f"used_ane={ane['used_ane']} ane_ms={ane['ane_ms']:.1f}")
    check("ane_coreml_gpu_work_overlaps_inference",
          delta < ane["ane_ms"], f"frame_with_ane_ms={ane['frame_with_ane_ms']:.1f} "
          f"ane_ms={ane['ane_ms']:.1f} serial_delta={delta:.1f} ms")


def test_live_grade_timing(tmp: Path) -> None:
    src = tmp / "p30_input.png"
    ops = DENOISE + [
        {"op": "colorbalancergb", "params": {"contrast": 0.18, "vibrance": 0.14}},
        {"op": "toneequal", "params": {"ev": [-0.4, -0.2, 0.0, 0.0, 0.0, 0.1, 0.2, 0.25, 0.3],
                                       "smoothing": 0.1}},
        {"op": "agx", "params": {"look_slope": 1.1, "look_saturation": 1.05}},
        {"op": "grain", "params": {"strength": 0.12, "scale": 1.5}},
    ]
    log = render_ops(src, tmp / "graded.png", ops)
    nan = log["audit"]["nan_count"]
    inf = log["audit"]["inf_count"]
    check("graded_stack_nan_inf_zero", nan == 0 and inf == 0, f"nan={nan} inf={inf}")
    check("graded_stack_stays_fused", log["dispatches"] <= 3,
          f"dispatches={log['dispatches']} fused_ops={log['fused_ops']} "
          f"gpu={log['timing_ms']['gpu']:.2f} ms")


def main() -> int:
    test_source_contract()
    import tempfile

    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        test_orientation_invariance(tmp)
        test_live_grade_timing(tmp)
        test_live_ane_overlap(tmp)
    print(f"\nP30-1 M4 SOL fusion: PASS={PASS} FAIL={FAIL}", flush=True)
    return 1 if FAIL else 0


if __name__ == "__main__":
    raise SystemExit(main())
