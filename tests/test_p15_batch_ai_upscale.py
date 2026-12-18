#!/usr/bin/env python3
"""batch --parallel 1 vs --parallel >= 2 parity for ai_upscale (needs CoreML weights).

The parallel batch path hands the engine a caller-owned output ring slot, which used
to make MetalEngine::execute() skip the RealPLKSR 2x/4x stage silently (exit 0, no
upscaling). These checks compare what each worker count actually produces:
  * `--parallel 1` and `--parallel 2` export the same upscaled dimensions and pixels;
  * the upscale really happened (dimensions scale by 2 or 4);
  * with no weights installed both worker counts fail loudly (`MODEL_NOT_INSTALLED`, exit 4)
    and write nothing instead of silently exporting an un-upscaled file.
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


def check(name: str, ok: bool, detail: str = "") -> None:
    global PASS, FAIL
    if ok:
        PASS += 1
        print(f"[PASS] {name}" + (f": {detail}" if detail else ""), flush=True)
    else:
        FAIL += 1
        print(f"[FAIL] {name}" + (f": {detail}" if detail else ""), flush=True)


def run_batch(inputs: list[Path], out_dir: Path, parallel: int, env: dict | None = None):
    cmd = [str(btio.CLI), "batch", *[str(i) for i in inputs], str(out_dir),
           "--parallel", str(parallel), "--out-ext", "png", "--bpp", "16", "--json"]
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=600,
                       env={**os.environ, **(env or {})})
    report = None
    try:
        report = json.loads(p.stdout)
    except ValueError:
        pass
    return p.returncode, p.stdout, p.stderr, report


def png_dimensions(path: Path) -> tuple[int, int]:
    head = path.read_bytes()[:24]
    assert head[:8] == b"\x89PNG\r\n\x1a\n", f"Not a PNG: {path}"
    w = int.from_bytes(head[16:20], "big")
    h = int.from_bytes(head[20:24], "big")
    return w, h


def make_inputs(tmp: Path, n: int, scale: int, base: tuple[int, int] = (96, 72)) -> list[Path]:
    tmp.mkdir(parents=True, exist_ok=True)
    inputs = []
    for i in range(n):
        p = tmp / f"shot{i + 1}.dng"
        r = btio.run_plain([btio.GEN, p, str(base[0]), str(base[1])])
        assert r.returncode == 0, r.stderr
        btio.write_btgrade(Path(str(p) + ".btgrade"),
                           [{"op": "ai_upscale", "params": {"scale": scale}}])
        inputs.append(p)
    return inputs


def test_parallel_upscale_parity(tmp: Path, scale: int) -> None:
    base_w, base_h = 96, 72
    inputs = make_inputs(tmp / f"in_{scale}x", 2, scale)
    out_serial = tmp / f"out_serial_{scale}x"
    out_par = tmp / f"out_par_{scale}x"

    rc1, _, err1, rep1 = run_batch(inputs, out_serial, 1)
    rc2, _, err2, rep2 = run_batch(inputs, out_par, 2)
    check(f"batch_p1_{scale}x_ok", rc1 == 0 and rep1 and rep1.get("photos_ok") == 2, err1[-300:])
    check(f"batch_p2_{scale}x_ok", rc2 == 0 and rep2 and rep2.get("photos_ok") == 2, err2[-300:])

    for i, inp in enumerate(inputs, start=1):
        name = inp.stem + ".png"
        f1, f2 = out_serial / name, out_par / name
        check(f"batch_{scale}x_{i}_files_present", f1.is_file() and f2.is_file())
        if not (f1.is_file() and f2.is_file()):
            continue
        dim1, dim2 = png_dimensions(f1), png_dimensions(f2)
        expected = (base_w * scale, base_h * scale)
        check(f"batch_{scale}x_{i}_p1_upscaled", dim1 == expected, f"{dim1} != {expected}")
        check(f"batch_{scale}x_{i}_p2_upscaled", dim2 == expected, f"{dim2} != {expected}")
        check(f"batch_{scale}x_{i}_p1_p2_pixels_match",
              btio.png_signature(f1) == btio.png_signature(f2))


def test_missing_models_fails_loud(tmp: Path) -> None:
    if os.environ.get("BLAZINGTABLE_MODELS") and not Path(os.environ["BLAZINGTABLE_MODELS"]).is_dir():
        print("[SKIP] missing-models check: BLAZINGTABLE_MODELS already points nowhere", flush=True)
        return
    empty = tmp / "empty_models"
    empty.mkdir(exist_ok=True)
    inputs = make_inputs(tmp / "in_missing", 2, 2)
    for parallel in (1, 2):
        out_dir = tmp / f"out_missing_p{parallel}"
        rc, out, err, rep = run_batch(inputs, out_dir, parallel,
                                      env={"BLAZINGTABLE_MODELS": str(empty)})
        produced = sorted(p.name for p in out_dir.glob("*.png")) if out_dir.is_dir() else []
        check(f"missing_models_p{parallel}_exit4", rc == 4, f"rc={rc} {err[-200:]}")
        check(f"missing_models_p{parallel}_loud", "MODEL_NOT_INSTALLED" in err, err[-200:])
        check(f"missing_models_p{parallel}_no_silent_output", not produced, f"{produced}")
        check(f"missing_models_p{parallel}_report", isinstance(rep, dict) and rep.get("photos_ok") == 0,
              out[:120])


def main() -> int:
    with tempfile.TemporaryDirectory(prefix="bt_p15_batch_") as td:
        tmp = Path(td)
        test_parallel_upscale_parity(tmp, 2)
        test_parallel_upscale_parity(tmp, 4)
        test_missing_models_fails_loud(tmp)
    print(f"P15_BATCH_AI_UPSCALE pass={PASS} fail={FAIL}")
    return 1 if FAIL else 0


if __name__ == "__main__":
    sys.exit(main())
