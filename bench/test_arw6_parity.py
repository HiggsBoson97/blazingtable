#!/usr/bin/env python3
"""Blazingtable v0.9.0 Native Sony A7 V (ILCE-7M5, ARW 6.0 / 32766) Parity Suite.

Verifies end-to-end native Sony A7 V `.ARW` decoding and colorimetric parity
against paired Adobe DNG Converter `.dng` renders through `blazingtable`:
  1. Zero dynamic `libraw` or forbidden library links (`otool -L`).
  2. All 8 Castelvetro frames (`DSC00950`, `DSC01081`, `DSC01134`, `DSC01322`,
     `DSC01340`, `DSC01473`, `DSC01499`, `DSC01503`) decode natively via
     `backend == "libraw"` with `compression == 32766` (zero `ciraw` fallback).
  3. Exact orientation & dimension parity (landscape EXIF 1 vs portrait EXIF 8
     on `DSC01499` and `DSC01503`), zero corrupt border strips, zero NaN/Inf.
  4. Colorimetric render parity (`mean ΔE2000 <= 0.5`, `p99 ΔE2000 <= 2.0`)
     between native `.ARW` and paired `.dng` renders (both neutral and AgX).
  5. Synthetic unsupported compression (`65001`) still fails loudly with typed
     `UNSUPPORTED_RAW_COMPRESSION` in both `render` and `cull`.

No workstation paths are embedded; pass `--castelvetro-dir` or set
`BLAZINGTABLE_CASTELVETRO_DIR` (or `CASTELVETRO_DNG_DIR`) at runtime.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import btio  # noqa: E402

FRAMES = [
    ("DSC00950", 1),
    ("DSC01081", 1),
    ("DSC01134", 1),
    ("DSC01322", 1),
    ("DSC01340", 1),
    ("DSC01473", 1),
    ("DSC01499", 8),
    ("DSC01503", 8),
]

FORBIDDEN_RE = re.compile(
    r"libraw|gtk|gdk|cairo|pango|glib|X11|OpenGL|OpenCL|onnx|lensfun|gphoto|flickcurl|colord",
    re.I,
)

SRGB_TO_XYZ_D65 = [
    [0.4124564, 0.3575761, 0.1804375],
    [0.2126729, 0.7151522, 0.0721750],
    [0.0193339, 0.1191920, 0.9503041],
]


def srgb_to_lin(v: float) -> float:
    return v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4


def srgb_to_lab(r: float, g: float, b: float) -> tuple[float, float, float]:
    lr, lg, lb = srgb_to_lin(r), srgb_to_lin(g), srgb_to_lin(b)
    m = SRGB_TO_XYZ_D65
    x = (m[0][0] * lr + m[0][1] * lg + m[0][2] * lb) / 0.95047
    y = m[1][0] * lr + m[1][1] * lg + m[1][2] * lb
    z = (m[2][0] * lr + m[2][1] * lg + m[2][2] * lb) / 1.08883

    def f(t: float) -> float:
        return t ** (1.0 / 3.0) if t > 0.008856 else 7.787 * t + 16.0 / 116.0

    fx, fy, fz = f(max(0.0, x)), f(max(0.0, y)), f(max(0.0, z))
    return (116.0 * fy - 16.0, 500.0 * (fx - fy), 200.0 * (fy - fz))


def cie_de2000(l1: float, a1: float, b1: float, l2: float, a2: float, b2: float) -> float:
    c1 = math.hypot(a1, b1)
    c2 = math.hypot(a2, b2)
    c_bar = 0.5 * (c1 + c2)
    c_bar7 = c_bar ** 7
    g = 0.5 * (1.0 - math.sqrt(c_bar7 / (c_bar7 + 25.0 ** 7)))
    ap1 = (1.0 + g) * a1
    ap2 = (1.0 + g) * a2
    cp1 = math.hypot(ap1, b1)
    cp2 = math.hypot(ap2, b2)

    def hp(ap: float, b: float) -> float:
        if ap == 0.0 and b == 0.0:
            return 0.0
        return math.degrees(math.atan2(b, ap)) % 360.0

    hp1 = hp(ap1, b1)
    hp2 = hp(ap2, b2)
    dl = l2 - l1
    dc = cp2 - cp1
    if cp1 * cp2 == 0.0:
        dhp = 0.0
    else:
        d = hp2 - hp1
        if abs(d) <= 180.0:
            dhp = d
        elif d > 180.0:
            dhp = d - 360.0
        else:
            dhp = d + 360.0
    dh = 2.0 * math.sqrt(cp1 * cp2) * math.sin(math.radians(0.5 * dhp))
    l_bar = 0.5 * (l1 + l2)
    cp_bar = 0.5 * (cp1 + cp2)
    if cp1 * cp2 == 0.0:
        hp_bar = hp1 + hp2
    elif abs(hp1 - hp2) <= 180.0:
        hp_bar = 0.5 * (hp1 + hp2)
    elif (hp1 + hp2) < 360.0:
        hp_bar = 0.5 * (hp1 + hp2 + 360.0)
    else:
        hp_bar = 0.5 * (hp1 + hp2 - 360.0)
    t = (
        1.0
        - 0.17 * math.cos(math.radians(hp_bar - 30.0))
        + 0.24 * math.cos(math.radians(2.0 * hp_bar))
        + 0.32 * math.cos(math.radians(3.0 * hp_bar + 6.0))
        - 0.20 * math.cos(math.radians(4.0 * hp_bar - 63.0))
    )
    dtheta = 30.0 * math.exp(-(((hp_bar - 275.0) / 25.0) ** 2))
    cp_bar7 = cp_bar ** 7
    rc = 2.0 * math.sqrt(cp_bar7 / (cp_bar7 + 25.0 ** 7))
    l50 = (l_bar - 50.0) ** 2
    sl = 1.0 + (0.015 * l50) / math.sqrt(20.0 + l50)
    sc = 1.0 + 0.045 * cp_bar
    sh = 1.0 + 0.015 * cp_bar * t
    rt = -math.sin(math.radians(2.0 * dtheta)) * rc
    return math.sqrt(
        (dl / sl) ** 2
        + (dc / sc) ** 2
        + (dh / sh) ** 2
        + rt * (dc / sc) * (dh / sh)
    )


def compare_png16_parity(arw_png: Path, dng_png: Path, block: int = 16) -> dict[str, float]:
    """Compare colorimetric parity across 16x16 patch means (eliminates the
    <=0.34 px Lanczos resample phase shift between ARW width 7028 and DNG
    width 7030 on high-ISO sensor noise while catching any color/exposure/crop drift).
    """
    w1, h1, ch1, s1 = btio.png_pixels16(arw_png)
    w2, h2, ch2, s2 = btio.png_pixels16(dng_png)
    if (w1, h1, ch1) != (w2, h2, ch2):
        raise AssertionError(f"Dimension mismatch: ARW {w1}x{h1}x{ch1} vs DNG {w2}x{h2}x{ch2}")

    inv = 1.0 / 65535.0
    patch_inv = 1.0 / (block * block * 65535.0)
    des = []
    for by in range(0, h1 - block + 1, block):
        for bx in range(0, w1 - block + 1, block):
            a1 = [0.0, 0.0, 0.0]
            a2 = [0.0, 0.0, 0.0]
            for dy in range(block):
                row_off = (by + dy) * w1 * ch1
                for dx in range(block):
                    p = row_off + (bx + dx) * ch1
                    a1[0] += s1[p]
                    a1[1] += s1[p + 1]
                    a1[2] += s1[p + 2]
                    a2[0] += s2[p]
                    a2[1] += s2[p + 1]
                    a2[2] += s2[p + 2]
            l1, aa1, b1 = srgb_to_lab(a1[0] * patch_inv, a1[1] * patch_inv, a1[2] * patch_inv)
            l2, aa2, b2 = srgb_to_lab(a2[0] * patch_inv, a2[1] * patch_inv, a2[2] * patch_inv)
            des.append(cie_de2000(l1, aa1, b1, l2, aa2, b2))
    des.sort()
    mean_de = sum(des) / len(des)
    p99_de = des[min(len(des) - 1, int(0.99 * len(des)))]

    # Check 8-px border strip luma parity on L/R/T/B for zero corrupt border rows/cols
    def border_means(samples):
        luma = lambda idx: (0.2126 * samples[idx] + 0.7152 * samples[idx + 1] + 0.0722 * samples[idx + 2]) * inv
        bl = [luma((y * w1 + x) * ch1) for y in range(h1) for x in range(min(8, w1))]
        br = [luma((y * w1 + x) * ch1) for y in range(h1) for x in range(max(0, w1 - 8), w1)]
        bt = [luma((y * w1 + x) * ch1) for y in range(min(8, h1)) for x in range(w1)]
        bb = [luma((y * w1 + x) * ch1) for y in range(max(0, h1 - 8), h1) for x in range(w1)]
        return [sum(v) / len(v) for v in (bl, br, bt, bb)]

    b1 = border_means(s1)
    b2 = border_means(s2)
    max_border_diff = max(abs(u - v) for u, v in zip(b1, b2))
    return {"mean_dE00": mean_de, "p99_dE00": p99_de, "max_border_luma_diff": max_border_diff}


def resolve_castelvetro_photos(arg_dir: str | None) -> Path | None:
    raw = arg_dir or os.environ.get("BLAZINGTABLE_CASTELVETRO_DIR") or os.environ.get("CASTELVETRO_DNG_DIR")
    if raw:
        p = Path(raw).expanduser()
        if (p / "src_arw").is_dir() and (p / "dng").is_dir():
            return p
        if p.name == "dng" and (p.parent / "src_arw").is_dir():
            return p.parent
        if p.name == "src_arw" and (p.parent / "dng").is_dir():
            return p.parent
    # Fallback relative to HOME (no absolute workstation path embedded)
    for rel in (
        Path("OpenBot/Shared/content-team/gioventu-musicale-20261208-castelvetro/photos"),
        Path("Shared/content-team/gioventu-musicale-20261208-castelvetro/photos"),
    ):
        cand = Path.home() / rel
        if (cand / "src_arw").is_dir() and (cand / "dng").is_dir():
            return cand
    return None


def write_fake_unsupported_tiff(path: Path, make: str = "FAKECAM", model: str = "PRO-999", comp: int = 65001) -> None:
    mk = make.encode() + b"\0"
    md = model.encode() + b"\0"
    entries_off = 8
    str_off = entries_off + 2 + 3 * 12 + 4
    ifd = struct.pack("<H", 3)
    ifd += struct.pack("<HHII", 0x010F, 2, len(mk), str_off)
    ifd += struct.pack("<HHII", 0x0110, 2, len(md), str_off + len(mk))
    ifd += struct.pack("<HHI", 0x0103, 3, 1) + struct.pack("<H", comp) + b"\0\0"
    ifd += struct.pack("<I", 0)
    path.write_bytes(b"II*\0" + struct.pack("<I", entries_off) + ifd + mk + md)


def main() -> int:
    ap = argparse.ArgumentParser(description="Sony A7 V ARW 6.0 native decode & parity test suite")
    ap.add_argument("--bin", default=str(btio.CLI), help="Path to blazingtable binary")
    ap.add_argument("--castelvetro-dir", default=None, help="Path to Castelvetro photos/ (or photos/dng)")
    ap.add_argument("--require-castelvetro", action="store_true", help="Fail instead of skip if Castelvetro is missing")
    args = ap.parse_args()

    bt_bin = Path(args.bin)
    if not bt_bin.is_file():
        print(f"FAIL: missing binary {bt_bin}")
        return 1

    failures: list[tuple[str, str]] = []
    skips: list[tuple[str, str]] = []

    def check(name: str, cond: bool, detail: str = "") -> None:
        tag = "PASS" if cond else "FAIL"
        print(f"[{tag}] {name}" + (f": {btio.sanitise(detail)}" if detail else ""))
        if not cond:
            failures.append((name, btio.sanitise(detail)))

    def run_bt(cmd_args, timeout=180):
        p = subprocess.run([str(bt_bin)] + [str(a) for a in cmd_args],
                           capture_output=True, text=True, timeout=timeout)
        return p.returncode, p.stdout, p.stderr

    # 1. Zero dynamic libraw / forbidden libs
    ot = subprocess.run(["otool", "-L", str(bt_bin)], capture_output=True, text=True, check=True)
    bad_libs = [ln.strip() for ln in ot.stdout.splitlines()[1:] if FORBIDDEN_RE.search(ln)]
    check("otool_zero_libraw_and_forbidden_libs", not bad_libs, f"hits={bad_libs}")

    with tempfile.TemporaryDirectory(prefix="bt_arw6_parity_") as td:
        tmp = Path(td)

        # 2. Synthetic unsupported compression 65001 still fails loudly
        bad_raw = tmp / "fake_65001.arw"
        write_fake_unsupported_tiff(bad_raw, "FAKECAM", "PRO-999", 65001)
        rc_bad, out_bad, err_bad = run_bt(["render", bad_raw, tmp / "nope.png", "--overwrite", "--log-json"])
        doc_bad = json.loads(out_bad) if out_bad.strip().startswith("{") else {}
        check("unsupported_65001_render_fails_loudly",
              rc_bad == 1 and doc_bad.get("code") == "UNSUPPORTED_RAW_COMPRESSION" and doc_bad.get("compression") == 65001,
              f"rc={rc_bad} doc={doc_bad} err={err_bad[:200]}")

        rc_cull, out_cull, err_cull = run_bt(["cull", bad_raw, "--json"])
        doc_cull = json.loads(out_cull) if out_cull.strip().startswith("{") else {}
        cull_item = (doc_cull.get("items") or [{}])[0]
        check("unsupported_65001_cull_diagnostic",
              rc_cull == 0 and cull_item.get("ok") is False and
              str(cull_item.get("error", "")).startswith("UNSUPPORTED_RAW_COMPRESSION: FAKECAM PRO-999") and
              "65001" in str(cull_item.get("error", "")),
              f"item={cull_item}")

        # 3. All 8 Castelvetro Sony A7 V .ARW vs .dng parity
        photos = resolve_castelvetro_photos(args.castelvetro_dir)
        if photos is None:
            msg = "Castelvetro shoot directory not found (set BLAZINGTABLE_CASTELVETRO_DIR)"
            if args.require_castelvetro:
                check("castelvetro_present", False, msg)
            else:
                print(f"[SKIP] castelvetro_arw6_parity: {msg}")
                skips.append(("castelvetro_arw6_parity", msg))
        else:
            agx_spec = tmp / "agx.json"
            agx_spec.write_text(json.dumps({
                "ops": [
                    {"op": "exposure", "enabled": True, "params": {"exposure": 0.0}},
                    {"op": "agx", "enabled": True, "params": {}},
                ]
            }))

            for stem, expected_orient in FRAMES:
                arw = photos / "src_arw" / f"{stem}.ARW"
                dng = photos / "dng" / f"{stem}.dng"
                if not arw.is_file() or not dng.is_file():
                    check(f"{stem}_pair_exists", False, f"arw={arw.is_file()} dng={dng.is_file()}")
                    continue

                arw_png = tmp / f"{stem}_arw.png"
                dng_png = tmp / f"{stem}_dng.png"
                rc_a, out_a, err_a = run_bt([
                    "render", arw, arw_png, "--no-grade-autoload",
                    "--width", "1200", "--bpp", "16", "--overwrite", "--log-json",
                ])
                rc_d, out_d, err_d = run_bt([
                    "render", dng, dng_png, "--no-grade-autoload",
                    "--width", "1200", "--bpp", "16", "--overwrite", "--log-json",
                ])
                log_a = json.loads(out_a) if out_a.strip().startswith("{") else {}
                log_d = json.loads(out_d) if out_d.strip().startswith("{") else {}

                check(f"{stem}_arw_native_libraw_decode",
                      rc_a == 0 and log_a.get("ok") is True and
                      log_a.get("backend") == "libraw" and
                      log_a.get("compression") == 32766 and
                      (log_a.get("audit") or {}).get("nan_count") == 0 and
                      (log_a.get("audit") or {}).get("inf_count") == 0,
                      f"rc={rc_a} backend={log_a.get('backend')} comp={log_a.get('compression')} err={err_a[:200]}")

                geom_a = log_a.get("geometry") or {}
                geom_d = log_d.get("geometry") or {}
                orient_ok = (geom_a.get("out_width") == geom_d.get("out_width") and
                             geom_a.get("out_height") == geom_d.get("out_height"))
                if expected_orient == 8:
                    orient_ok = orient_ok and (geom_a.get("out_height", 0) > geom_a.get("out_width", 0))
                else:
                    orient_ok = orient_ok and (geom_a.get("out_width", 0) > geom_a.get("out_height", 0))
                check(f"{stem}_geometry_and_orientation", orient_ok,
                      f"arw={geom_a} dng={geom_d} expected_orient={expected_orient}")

                if rc_a == 0 and rc_d == 0 and arw_png.is_file() and dng_png.is_file():
                    pm = compare_png16_parity(arw_png, dng_png)
                    check(f"{stem}_neutral_color_and_border_parity",
                          pm["mean_dE00"] <= 0.5 and pm["p99_dE00"] <= 2.0 and pm["max_border_luma_diff"] < 0.01,
                          f"mean_dE00={pm['mean_dE00']:.3f} p99_dE00={pm['p99_dE00']:.3f} border_diff={pm['max_border_luma_diff']:.5f}")

                if stem in ("DSC00950", "DSC01473", "DSC01503"):
                    arw_agx = tmp / f"{stem}_arw_agx.png"
                    dng_agx = tmp / f"{stem}_dng_agx.png"
                    rc_aa, out_aa, _ = run_bt([
                        "render", arw, arw_agx, "--no-grade-autoload", "--edit-json", agx_spec,
                        "--width", "1200", "--bpp", "16", "--overwrite", "--log-json",
                    ])
                    rc_da, out_da, _ = run_bt([
                        "render", dng, dng_agx, "--no-grade-autoload", "--edit-json", agx_spec,
                        "--width", "1200", "--bpp", "16", "--overwrite", "--log-json",
                    ])
                    if rc_aa == 0 and rc_da == 0:
                        pa = compare_png16_parity(arw_agx, dng_agx)
                        check(f"{stem}_agx_color_parity",
                              pa["mean_dE00"] <= 0.5 and pa["p99_dE00"] <= 2.0,
                              f"mean_dE00={pa['mean_dE00']:.3f} p99_dE00={pa['p99_dE00']:.3f}")

            # Verify `blazingtable cull` on native ARW
            rc_ca, out_ca, err_ca = run_bt(["cull", photos / "src_arw" / "DSC01473.ARW", "--json"])
            doc_ca = json.loads(out_ca) if out_ca.strip().startswith("{") else {}
            item_ca = (doc_ca.get("items") or [{}])[0]
            check("castelvetro_arw_cull_native",
                  rc_ca == 0 and item_ca.get("ok") is True and bool(item_ca.get("backend")),
                  f"item={item_ca} err={err_ca[:200]}")

    print(f"\n=== ARW6_PARITY_RESULT failures={len(failures)} skips={len(skips)} ===")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
