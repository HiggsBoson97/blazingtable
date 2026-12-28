#!/usr/bin/env python3
"""CoreML tiled-inference seam + determinism oracle (needs CoreML weights).

SCUNet (256 px tiles) and RealPLKSR 2x/4x (512 px input tiles) process an image
in tiles. Two observable contracts follow from that:

  * seam continuity — a tile boundary must not introduce a step discontinuity:
    the local curvature (second difference along the tile axis) in a +/-2 px
    margin around every overlap-add blend band must stay inside the curvature distribution
    of the same image's interior, measured on a linear-ramp input where the
    interior curvature is flat by construction;
  * determinism — the same input rendered cold (fresh process) and warm (the
    `render --session` daemon, where the CoreML model is already resident) must
    produce byte-identical pixels: `0 LSB`.

Overlap-add blend bands use in_core = in_tile - 2 * in_halo,
in_step = in_core - in_halo, out_step = in_step * scale and
out_halo = in_halo * scale. The full bands plus a margin are excluded
from the interior baseline before measuring their peak curvature.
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


def check(name: str, ok: bool, detail: str = "") -> None:
    global PASS, FAIL
    if ok:
        PASS += 1
        print(f"[PASS] {name}" + (f": {detail}" if detail else ""), flush=True)
    else:
        FAIL += 1
        print(f"[FAIL] {name}" + (f": {detail}" if detail else ""), flush=True)


def run(cmd, timeout=1800):
    p = subprocess.run([str(x) for x in cmd], capture_output=True, text=True, timeout=timeout)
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


def write_ramp16(path: Path, w: int, h: int) -> Path:
    """Linearly varying 16-bit RGB ramp: flat curvature, so a seam stands out."""
    rows = []
    for y in range(h):
        row = []
        for x in range(w):
            v = 0.30 + 0.34 * (x / (w - 1)) + 0.26 * (y / (h - 1))
            s = int(max(0.0, min(1.0, v)) * 65535)
            row += [s, int(s * 0.96), int(s * 0.92)]
        rows.append(row)
    btio.write_png16_rgb(path, w, h, rows)
    return path


def luma_curvature(path: Path, axis: str):
    """Median curvature per line (x = curvature of column x, y = row y)."""
    w, h, ch, s = btio.png_pixels16(path)

    def luma(x, y):
        i = (y * w + x) * 3
        return 0.2126 * s[i] + 0.7152 * s[i + 1] + 0.0722 * s[i + 2]

    prof = []
    if axis == "x":
        for x in range(1, w - 1):
            vals = sorted(abs(luma(x + 1, y) - 2 * luma(x, y) + luma(x - 1, y)) for y in range(h))
            prof.append(vals[len(vals) // 2])
        origin = 1  # prof[0] is the curvature at x=1
    else:
        for y in range(1, h - 1):
            vals = sorted(abs(luma(x, y + 1) - 2 * luma(x, y) + luma(x, y - 1)) for x in range(w))
            prof.append(vals[len(vals) // 2])
        origin = 1
    return prof, origin, w, h


def overlap_bands(dim: int, in_tile: int, in_halo: int, scale: int) -> list[tuple[int, int]]:
    in_core = in_tile - 2 * in_halo
    in_step = in_core - in_halo
    out_halo = in_halo * scale
    out_step = in_step * scale
    return [(k * out_step, min(dim - 1, k * out_step + out_halo))
            for k in range(1, (dim - 1) // out_step + 1) if k * out_step < dim]


def evaluate_seam_bands(prof, origin: int, bands, margin: int = 2):
    interior = sorted(v for i, v in enumerate(prof)
                      if not any(lo - margin <= origin + i <= hi + margin for lo, hi in bands))
    assert interior, "empty interior curvature profile"
    p99 = interior[int(len(interior) * 0.99)]
    limit = max(1.35 * p99, 1.0)
    results = []
    for lo, hi in bands:
        start = max(origin, lo - margin) - origin
        end = min(origin + len(prof) - 1, hi + margin) - origin
        assert start <= end, "band outside curvature profile"
        peak = max(prof[start:end + 1])
        results.append((lo, hi, peak, peak <= limit))
    return p99, limit, results


def test_seam_oracle_catches_injected_band_step() -> None:
    prof = [1.0] * 1198
    prof[864 - 1] = 20.0
    p99, limit, results = evaluate_seam_bands(prof, 1, overlap_bands(1200, 512, 32, 2))
    assert p99 == 1.0
    assert results == [(832, 896, 20.0, False)] and 20.0 > limit


def check_seams(label: str, out: Path, bands, axis: str) -> None:
    prof, origin, _, _ = luma_curvature(out, axis)
    assert bands, "no overlap bands"
    p99, limit, results = evaluate_seam_bands(prof, origin, bands)
    for lo, hi, peak, ok in results:
        check(f"{label}_{axis}_band_{lo}_{hi}", ok,
              f"peak_curvature={peak:.2f} interior_p99={p99:.2f} limit={limit:.2f}")


def check_render_ran(label: str, out: Path) -> None:
    w, h, ch, samples = btio.png_pixels16(out)
    check(f"{label}_produced_real_pixels",
          w * h > 1000 and len(set(samples[:4000])) > 50, f"{w}x{h}x{ch}")


def cold_and_warm(tmp: Path, session: str, src: Path, args, tag: str):
    cold = tmp / f"{tag}_cold.png"
    rc, _, err = run([CLI, "render", src, cold, *args, "--out-ext", "png", "--bpp", "16",
                      "--overwrite", "--log-json"])
    check(f"{tag}_cold_render", rc == 0 and cold.is_file(), err[-200:])
    warm = tmp / f"{tag}_warm.png"
    rc, out, err = run([CLI, "render", src, warm, *args, "--out-ext", "png", "--bpp", "16",
                        "--session", session, "--overwrite", "--log-json"])
    doc = json.loads(out) if rc == 0 and out.strip().startswith("{") else {}
    check(f"{tag}_warm_render", rc == 0 and warm.is_file(), err[-200:])
    warm2 = tmp / f"{tag}_warm2.png"
    rc2, _, err2 = run([CLI, "render", src, warm2, *args, "--out-ext", "png", "--bpp", "16",
                        "--session", session, "--overwrite", "--log-json"])
    check(f"{tag}_warm_repeat_render", rc2 == 0 and warm2.is_file(), err2[-200:])
    for other, kind in ((warm, "warm"), (warm2, "warm_repeat")):
        if cold.is_file() and other.is_file():
            same = btio.sha256_file(cold) == btio.sha256_file(other)
            detail = "byte-identical" if same else "DIFFERS"
            if not same:
                _, _, _, sa = btio.png_pixels16(cold)
                _, _, _, sb = btio.png_pixels16(other)
                worst = max(abs(a - b) for a, b in zip(sa, sb)) if len(sa) == len(sb) else -1
                detail = f"max_lsb_diff={worst}"
            check(f"{tag}_cold_vs_{kind}_0lsb", same, detail)
    return cold


def main() -> int:
    test_seam_oracle_catches_injected_band_step()
    if not models_installed():
        print("[FAIL] CoreML models are not installed: run 'blazingtable models install'")
        print("P16_TILE_SEAMS pass=0 fail=1")
        return 1
    with tempfile.TemporaryDirectory(prefix="bt_p16_seams_") as td:
        tmp = Path(td)
        scunet_in = write_ramp16(tmp / "ramp800.png", 800, 600)
        sr_in = write_ramp16(tmp / "ramp600.png", 600, 520)

        session = f"p16seam-{os.getpid()}"
        try:
            out = cold_and_warm(tmp, session, scunet_in,
                                ["--ai-denoise", "0.85", "--ai-detail", "0.0"], "scunet")
            if out.is_file():
                check_render_ran("scunet", out)
                w, h, _, _ = btio.png_pixels16(out)
                check_seams("scunet", out, overlap_bands(w, 256, 32, 1), "x")
                check_seams("scunet", out, overlap_bands(h, 256, 32, 1), "y")

            out2 = cold_and_warm(tmp, session, sr_in, ["--ai-upscale", "2"], "sr2x")
            if out2.is_file():
                check_render_ran("sr2x", out2)
                w, h, _, _ = btio.png_pixels16(out2)
                check("sr2x_output_geometry", (w, h) == (1200, 1040), f"{w}x{h}")
                check_seams("sr2x", out2, overlap_bands(w, 512, 32, 2), "x")
                check_seams("sr2x", out2, overlap_bands(h, 512, 32, 2), "y")

            out4 = cold_and_warm(tmp, session, sr_in, ["--ai-upscale", "4"], "sr4x")
            if out4.is_file():
                check_render_ran("sr4x", out4)
                w, h, _, _ = btio.png_pixels16(out4)
                check("sr4x_output_geometry", (w, h) == (2400, 2080), f"{w}x{h}")
                check_seams("sr4x", out4, overlap_bands(w, 512, 32, 4), "x")
                check_seams("sr4x", out4, overlap_bands(h, 512, 32, 4), "y")
        finally:
            run([CLI, "render", "--daemon-stop", "--session", session], timeout=60)
    print(f"P16_TILE_SEAMS pass={PASS} fail={FAIL}")
    return 1 if FAIL else 0


if __name__ == "__main__":
    sys.exit(main())
