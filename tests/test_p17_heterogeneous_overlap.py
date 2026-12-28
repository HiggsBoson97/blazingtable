#!/usr/bin/env python3
"""Track B heterogeneous Apple Silicon overlap — real CoreML behavioral oracles.

Drives the shipped `blazingtable` binary on synthetic DNGs (generated via
`build/gen_torture_dng`) with real CoreML models installed (max 2 concurrent
renders, zero hardcoded workstation paths):

  1. W4 (`ai_raw_denoise` + `ai_mask: subject`) batch parity: `--parallel 1` vs
     `--parallel 2` produces 0-LSB pixel-identical PNG16 outputs across 4 frames
     with no extra CoreML reloads.
  2. W5 (`ai_raw_denoise` + `ai_denoise` SCUNet) batch parity: `--parallel 1` vs
     `--parallel 2` produces 0-LSB pixel-identical PNG16 outputs across 3 frames.
  3. Mixed batch + `hotpixels` fallback parity: 4 frames mixing pure Metal,
     `ai_raw_denoise`, `ai_raw_denoise + hotpixels` (Stage 2a bypass), and
     `ai_raw_denoise + ai_mask: subject`, `--parallel 1` vs `--parallel 2`,
     0-LSB pixel-identical on every frame.
  4. Forced `--budget-mb 2` throttle with `ai_raw_denoise`: completes without
     deadlock and matches `--parallel 1` 0-LSB pixel-identical.
  5. Fail-loud `[MODEL_NOT_INSTALLED]` on Stage 2a: `batch --parallel 2` with
     `BLAZINGTABLE_MODELS=<empty_dir>` exits 4 and emits `[MODEL_NOT_INSTALLED]`.
  6. Honest `mask_prompt_ms` telemetry: `render --log-json` with `ai_mask: subject`
     proves `mask_image_encoder_ms + mask_birefnet_ms + mask_prompt_ms <= mask_ms + 50.0`
     (no BiRefNet double-counting).
  7. Cross-process lock-free warm inference safety: 2 concurrent `render`
     processes running `ai_raw_denoise + ai_mask: subject` both exit 0 with
     0 NaN/Inf and 0-LSB pixel-identical output to a serial run.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "bench"))
import btio  # noqa: E402

PASS, FAIL = 0, 0
CLI = str(btio.CLI)
GEN = str(btio.GEN)


def check(name: str, ok: bool, detail: str = "") -> None:
    global PASS, FAIL
    if ok:
        PASS += 1
        print(f"[PASS] {name}" + (f": {detail}" if detail else ""), flush=True)
    else:
        FAIL += 1
        print(f"[FAIL] {name}" + (f": {detail}" if detail else ""), flush=True)


def run(cmd, timeout: int = 600, env=None):
    p = subprocess.run([str(x) for x in cmd], capture_output=True, text=True,
                       timeout=timeout, env=env)
    return p.returncode, p.stdout, p.stderr


# WHY: these suites exercise only the six CoreML bundles; hs-decide-1-flash is MLX-served.
CORE_ML_MODEL_IDS = (
    "sam31",
    "birefnet_v2",
    "ansel_raw_denoise",
    "scunet_rgb_denoise",
    "realplksr_2x",
    "realplksr_4x",
)


def models_installed() -> bool:
    for mid in CORE_ML_MODEL_IDS:
        rc, _, _ = run([CLI, "models", "verify", "--model", mid, "--json"], timeout=120)
        if rc != 0:
            return False
    return True


def make_dng(folder: Path, name: str, w: int = 384, h: int = 288) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    d = folder / name
    r = btio.run_plain([GEN, d, str(w), str(h)])
    assert r.returncode == 0, f"gen_torture_dng failed: {r.stderr}"
    return d


def write_sidecar(dng: Path, ops: list[dict]) -> Path:
    sc = Path(str(dng) + ".btgrade")
    btio.write_btgrade(sc, ops)
    return sc


def parse_json_stdout(out: str) -> dict:
    s = out.strip()
    idx = s.find("{")
    if idx < 0:
        return {}
    try:
        return json.loads(s[idx:])
    except json.JSONDecodeError:
        return {}


def max_lsb_diff_png16(a: Path, b: Path) -> tuple[bool, int, str]:
    if not (a.is_file() and b.is_file()):
        return False, -1, f"missing file: {a.is_file()}/{b.is_file()}"
    if btio.sha256_file(a) == btio.sha256_file(b):
        return True, 0, "byte-identical"
    wa, ha, ca, sa = btio.png_pixels16(a)
    wb, hb, cb, sb = btio.png_pixels16(b)
    if (wa, ha, ca) != (wb, hb, cb):
        return False, -1, f"shape mismatch {wa}x{ha}x{ca} vs {wb}x{hb}x{cb}"
    worst = 0
    for xa, xb in zip(sa, sb):
        d = abs(xa - xb)
        if d > worst:
            worst = d
    return worst == 0, worst, f"max_lsb_diff={worst}"


def compare_dirs_exact(label: str, stems: list[str], d1: Path, d2: Path) -> None:
    all_ok = True
    details = []
    for st in stems:
        ok, worst, msg = max_lsb_diff_png16(d1 / f"{st}.png", d2 / f"{st}.png")
        if not ok:
            all_ok = False
        details.append(f"{st}:{msg}")
    check(label, all_ok, ", ".join(details))


def run_batch(dngs: list[Path], out_dir: Path, parallel: int,
              extra_args: list[str] | None = None,
              env=None, timeout: int = 600) -> tuple[int, dict, str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = [CLI, "batch", *[str(d) for d in dngs], str(out_dir),
           "--out-ext", "png", "--bpp", "16",
           "--parallel", str(parallel), "--json"]
    if extra_args:
        cmd.extend(extra_args)
    rc, out, err = run(cmd, timeout=timeout, env=env)
    return rc, parse_json_stdout(out), err


def test_w4_ansel_plus_sam_parity(tmp: Path) -> None:
    d_in = tmp / "w4_in"
    dngs = [make_dng(d_in, f"w4_{i}.dng", 480, 360) for i in range(4)]
    ops = [
        {"op": "ai_raw_denoise", "params": {"strength": 0.75, "blend": 1.0}},
        {"op": "ai_mask", "params": {"mode": "subject"}},
        {"op": "exposure", "params": {"exposure": 0.5}},
    ]
    for d in dngs:
        write_sidecar(d, ops)

    rc1, j1, e1 = run_batch(dngs, tmp / "w4_p1", 1)
    rc2, j2, e2 = run_batch(dngs, tmp / "w4_p2", 2)
    check("w4_p1_exit_0", rc1 == 0 and j1.get("photos_ok") == 4, f"rc={rc1} ok={j1.get('photos_ok')} {e1[-200:]}")
    check("w4_p2_exit_0", rc2 == 0 and j2.get("photos_ok") == 4, f"rc={rc2} ok={j2.get('photos_ok')} {e2[-200:]}")
    compare_dirs_exact("w4_p1_vs_p2_0lsb", [d.stem for d in dngs], tmp / "w4_p1", tmp / "w4_p2")

    loads1 = (j1.get("ai_cache") or {}).get("loads", -1)
    loads2 = (j2.get("ai_cache") or {}).get("loads", -1)
    check("w4_ai_cache_no_extra_loads", loads1 > 0 and loads2 == loads1,
          f"p1_loads={loads1} p2_loads={loads2}")


def test_w5_ansel_plus_scunet_parity(tmp: Path) -> None:
    d_in = tmp / "w5_in"
    dngs = [make_dng(d_in, f"w5_{i}.dng", 320, 240) for i in range(3)]
    ops = [
        {"op": "ai_raw_denoise", "params": {"strength": 0.75, "blend": 1.0}},
        {"op": "ai_denoise", "params": {"strength": 0.6, "chroma_strength": 0.8, "detail_recovery": 0.3}},
    ]
    for d in dngs:
        write_sidecar(d, ops)

    rc1, j1, e1 = run_batch(dngs, tmp / "w5_p1", 1)
    rc2, j2, e2 = run_batch(dngs, tmp / "w5_p2", 2)
    check("w5_p1_exit_0", rc1 == 0 and j1.get("photos_ok") == 3, f"rc={rc1} ok={j1.get('photos_ok')} {e1[-200:]}")
    check("w5_p2_exit_0", rc2 == 0 and j2.get("photos_ok") == 3, f"rc={rc2} ok={j2.get('photos_ok')} {e2[-200:]}")
    compare_dirs_exact("w5_p1_vs_p2_0lsb", [d.stem for d in dngs], tmp / "w5_p1", tmp / "w5_p2")


def test_mixed_batch_and_hotpixels_fallback(tmp: Path) -> None:
    d_in = tmp / "mix_in"
    dngs = [make_dng(d_in, f"mix_{i}.dng", 384, 288) for i in range(4)]
    # 0: pure Metal
    write_sidecar(dngs[0], [{"op": "exposure", "params": {"exposure": 0.35}}])
    # 1: Ansel only
    write_sidecar(dngs[1], [{"op": "ai_raw_denoise", "params": {"strength": 0.7, "blend": 1.0}}])
    # 2: Ansel + hotpixels (must bypass Stage 2a and execute in Stage 2b in order)
    write_sidecar(dngs[2], [
        {"op": "hotpixels", "params": {"strength": 0.5, "threshold": 0.04}},
        {"op": "ai_raw_denoise", "params": {"strength": 0.7, "blend": 1.0}},
    ])
    # 3: Ansel + ai_mask subject
    write_sidecar(dngs[3], [
        {"op": "ai_raw_denoise", "params": {"strength": 0.7, "blend": 1.0}},
        {"op": "ai_mask", "params": {"mode": "subject"}},
    ])

    rc1, j1, e1 = run_batch(dngs, tmp / "mix_p1", 1)
    rc2, j2, e2 = run_batch(dngs, tmp / "mix_p2", 2)
    check("mix_p1_exit_0", rc1 == 0 and j1.get("photos_ok") == 4, f"rc={rc1} ok={j1.get('photos_ok')} {e1[-200:]}")
    check("mix_p2_exit_0", rc2 == 0 and j2.get("photos_ok") == 4, f"rc={rc2} ok={j2.get('photos_ok')} {e2[-200:]}")
    compare_dirs_exact("mix_p1_vs_p2_0lsb", [d.stem for d in dngs], tmp / "mix_p1", tmp / "mix_p2")


def test_budget_mb_2_no_deadlock(tmp: Path) -> None:
    d_in = tmp / "bud_in"
    dngs = [make_dng(d_in, f"bud_{i}.dng", 480, 360) for i in range(3)]
    for d in dngs:
        write_sidecar(d, [{"op": "ai_raw_denoise", "params": {"strength": 0.8, "blend": 1.0}}])

    rc1, j1, e1 = run_batch(dngs, tmp / "bud_p1", 1)
    rc2, j2, e2 = run_batch(dngs, tmp / "bud_p2", 2, extra_args=["--budget-mb", "2"], timeout=300)
    check("budget2_p1_exit_0", rc1 == 0 and j1.get("photos_ok") == 3, f"rc={rc1} {e1[-200:]}")
    check("budget2_p2_no_deadlock_exit_0", rc2 == 0 and j2.get("photos_ok") == 3,
          f"rc={rc2} ok={j2.get('photos_ok')} {e2[-200:]}")
    compare_dirs_exact("budget2_p1_vs_p2_0lsb", [d.stem for d in dngs], tmp / "bud_p1", tmp / "bud_p2")


def test_stage2a_model_not_installed(tmp: Path) -> None:
    empty_models = tmp / "empty_models"
    empty_models.mkdir(parents=True, exist_ok=True)
    d_in = tmp / "miss_in"
    dngs = [make_dng(d_in, f"miss_{i}.dng", 256, 192) for i in range(2)]
    for d in dngs:
        write_sidecar(d, [{"op": "ai_raw_denoise", "params": {"strength": 0.8, "blend": 1.0}}])

    env = dict(os.environ)
    env["BLAZINGTABLE_MODELS"] = str(empty_models)
    rc, _, err = run_batch(dngs, tmp / "miss_out", 2, env=env, timeout=120)
    check("stage2a_missing_model_exit_4", rc == 4 and "[MODEL_NOT_INSTALLED]" in err,
          f"rc={rc} err_tail={err[-240:]!r}")


def test_mask_prompt_ms_no_double_count(tmp: Path) -> None:
    dng = make_dng(tmp / "tel_in", "tel.dng", 480, 360)
    out_png = tmp / "tel_out.png"
    rc, out, err = run([
        CLI, "render", str(dng), str(out_png),
        "--out-ext", "png", "--bpp", "16",
        "--ai-mask", "subject", "--overwrite", "--log-json",
    ])
    log = parse_json_stdout(out)
    ai = log.get("ai") or {}
    mask_ms = float(ai.get("mask_ms", 0.0))
    enc_ms = float(ai.get("mask_image_encoder_ms", 0.0))
    biref_ms = float(ai.get("mask_birefnet_ms", 0.0))
    prompt_ms = float(ai.get("mask_prompt_ms", 0.0))
    parts_sum = enc_ms + biref_ms + prompt_ms
    check("telemetry_subject_exit_0", rc == 0 and out_png.is_file(), f"rc={rc} err={err[-200:]}")
    check("telemetry_stages_positive",
          enc_ms > 0.0 and biref_ms > 0.0 and prompt_ms > 0.0 and mask_ms > 0.0,
          f"enc={enc_ms:.1f} biref={biref_ms:.1f} prompt={prompt_ms:.1f} total={mask_ms:.1f}")
    check("telemetry_no_double_count",
          parts_sum <= mask_ms + 50.0,
          f"sum={parts_sum:.1f} vs mask_ms={mask_ms:.1f} (diff={parts_sum - mask_ms:+.1f})")


def test_cross_process_warm_inference_safety(tmp: Path) -> None:
    dng = make_dng(tmp / "xproc_in", "xproc.dng", 480, 360)
    ops = [
        {"op": "ai_raw_denoise", "params": {"strength": 0.75, "blend": 1.0}},
        {"op": "ai_mask", "params": {"mode": "subject"}},
    ]
    spec = tmp / "xproc_spec.json"
    btio.write_edit_json(spec, ops)

    ref_out = tmp / "xproc_ref.png"
    rc_ref, out_ref, err_ref = run([
        CLI, "render", str(dng), str(ref_out),
        "--out-ext", "png", "--bpp", "16",
        "--edit-json", str(spec), "--overwrite", "--log-json",
    ])
    ref_log = parse_json_stdout(out_ref)
    ref_audit = ref_log.get("audit") or {}
    check("xproc_ref_ok",
          rc_ref == 0 and ref_audit.get("nan_count") == 0 and ref_audit.get("inf_count") == 0,
          f"rc={rc_ref} audit={ref_audit}")

    # Launch exactly 2 concurrent render processes (max 2 concurrent renders).
    outs = [tmp / "xproc_a.png", tmp / "xproc_b.png"]
    procs = [
        subprocess.Popen(
            [CLI, "render", str(dng), str(o),
             "--out-ext", "png", "--bpp", "16",
             "--edit-json", str(spec), "--overwrite", "--log-json"],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        )
        for o in outs
    ]
    results = []
    for p in procs:
        so, se = p.communicate(timeout=300)
        results.append((p.returncode, parse_json_stdout(so), se))

    for idx, (rc, log, se) in enumerate(results):
        aud = log.get("audit") or {}
        check(f"xproc_worker_{idx}_ok",
              rc == 0 and aud.get("nan_count") == 0 and aud.get("inf_count") == 0,
              f"rc={rc} audit={aud} err={se[-200:]}")
        ok, _, msg = max_lsb_diff_png16(ref_out, outs[idx])
        check(f"xproc_worker_{idx}_0lsb", ok, msg)


def main() -> int:
    if not models_installed():
        print("[FAIL] canonical CoreML models not installed (blazingtable models verify failed)", flush=True)
        return 1
    os.environ["BLAZINGTABLE_FEATURE_CACHE"] = "0"
    with tempfile.TemporaryDirectory(prefix="bt-p17-overlap-") as td:
        tmp = Path(td)
        test_w4_ansel_plus_sam_parity(tmp)
        test_w5_ansel_plus_scunet_parity(tmp)
        test_mixed_batch_and_hotpixels_fallback(tmp)
        test_budget_mb_2_no_deadlock(tmp)
        test_stage2a_model_not_installed(tmp)
        test_mask_prompt_ms_no_double_count(tmp)
        test_cross_process_warm_inference_safety(tmp)
    print(f"\nP17_HETEROGENEOUS_OVERLAP PASS={PASS} FAIL={FAIL}", flush=True)
    return 0 if FAIL == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
