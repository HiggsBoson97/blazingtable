#!/usr/bin/env python3
"""Blazingtable v0.9.2 QA Precision Polish Regression Suite.

Zero external Python dependencies (stdlib + bench/btio only).
Covers all 7 v0.9.2 items:
  0. Makefile JOBS ?= ncpu - 1 parallel builds (while PY_SUITES stay serial)
  1. Defect 1.3b: .ARW vs .dng auto_lens=true optical + vignette parity & auto_lens=false identity
  2. Defect 3.1b: ansel_raw_denoise 0.8 Y<20/Y[20,40)/Y[40,80) neutrality & cheek/beard detail retention
  3. Defect 2.3b: DSC01503 text:conductor's hands finger-web / beanie edge tightness vs ai.skin
  4. Defect 2.1b: ai.hair OOF bottom-left silhouette & scarf smear elimination + beanie exclusion
  5. Defect 2.x-b: DSC01499 text:floodlit brick wall center pilaster solidity & doorway exclusion
  6. Defect 3.x-b: RealPLKSR 2x/4x exact odd-height portrait parity (2400x3599) + 4x high-ISO warning
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "bench"))
import btio  # noqa: E402

PASS_COUNT = 0
FAIL_COUNT = 0
SKIP_COUNT = 0


def check(name: str, cond: bool, detail: str = "") -> None:
    global PASS_COUNT, FAIL_COUNT
    if cond:
        PASS_COUNT += 1
        print(f"[PASS] {name}" + (f": {detail}" if detail else ""))
    else:
        FAIL_COUNT += 1
        print(f"[FAIL] {name}" + (f": {detail}" if detail else ""))


def skip(name: str, reason: str) -> None:
    global SKIP_COUNT
    SKIP_COUNT += 1
    print(f"[SKIP] {name}: {reason}")


def resolve_castelvetro_dir(cli_arg: str | None) -> Path | None:
    cands = []
    if cli_arg:
        cands.append(Path(cli_arg))
    for env_key in ("CASTELVETRO_DIR", "BLAZINGTABLE_CASTELVETRO_DIR"):
        if os.environ.get(env_key):
            cands.append(Path(os.environ[env_key]))
    cands.append(Path.home() / "OpenBot" / "Shared" / "content-team" / "gioventu-musicale-20261208-castelvetro" / "photos")
    for p in cands:
        if (p / "src_arw" / "DSC01473.ARW").is_file() and (p / "dng" / "DSC01473.dng").is_file():
            return p
    return None


def run_bt(bt_bin: Path, args: list[str], timeout: int = 180):
    env = os.environ.copy()
    models_dir = ROOT / "build" / "models"
    if models_dir.is_dir() and "BLAZINGTABLE_MODELS_DIR" not in env:
        env["BLAZINGTABLE_MODELS_DIR"] = str(models_dir)
    cmd = ["nice", "-n", "10", str(bt_bin)] + [str(a) for a in args]
    return subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=timeout, env=env)


def jpeg_dimensions(path: Path) -> tuple[int, int]:
    data = path.read_bytes()
    if data[:2] != b"\xff\xd8":
        raise ValueError(f"Not JPEG: {path}")
    pos = 2
    while pos + 4 <= len(data):
        if data[pos] != 0xFF:
            pos += 1
            continue
        while pos < len(data) and data[pos] == 0xFF:
            pos += 1
        if pos >= len(data):
            break
        marker = data[pos]
        pos += 1
        if marker in (0xD8, 0xD9) or (0xD0 <= marker <= 0xD7):
            continue
        if pos + 2 > len(data):
            break
        seg_len = struct.unpack(">H", data[pos:pos + 2])[0]
        if marker in (0xC0, 0xC1, 0xC2, 0xC3):
            h, w = struct.unpack(">HH", data[pos + 3:pos + 7])
            return w, h
        pos += seg_len
    raise ValueError(f"No SOF marker found in {path}")


def read_png_rgb8_or_u16_as_u8(png_path: Path) -> tuple[int, int, list[int]]:
    w, h, bd, ch, raw = btio.read_png16_rgb(png_path)
    out = [0] * (w * h * 3)
    if bd == 16:
        s = struct.unpack(f">{w * h * ch}H", raw[:w * h * ch * 2])
        for i in range(w * h):
            si = i * ch
            out[i * 3 + 0] = s[si] >> 8
            out[i * 3 + 1] = s[si + (1 if ch >= 3 else 0)] >> 8
            out[i * 3 + 2] = s[si + (2 if ch >= 3 else 0)] >> 8
    else:
        for i in range(w * h):
            si = i * ch
            out[i * 3 + 0] = raw[si]
            out[i * 3 + 1] = raw[si + (1 if ch >= 3 else 0)]
            out[i * 3 + 2] = raw[si + (2 if ch >= 3 else 0)]
    return w, h, out


def load_mask_norm(png_path: Path) -> tuple[int, int, list[float]]:
    w, h, bd, ch, raw = btio.read_png16_rgb(png_path)
    if bd == 16:
        s = struct.unpack(f">{w * h * ch}H", raw[:w * h * ch * 2])
        return w, h, [s[i * ch] / 65535.0 for i in range(w * h)]
    return w, h, [raw[i * ch] / 255.0 for i in range(w * h)]


def zone_stats(w: int, h: int, vals: list[float], x0f: float, y0f: float, x1f: float, y1f: float) -> dict:
    x0, y0 = max(0, int(x0f * w)), max(0, int(y0f * h))
    x1, y1 = min(w, int(x1f * w)), min(h, int(y1f * h))
    sub = [vals[y * w + x] for y in range(y0, y1) for x in range(x0, x1)]
    if not sub:
        return {"mean": 0.0, "med": 0.0, "max": 0.0, "cov50": 0.0}
    s = sorted(sub)
    return {
        "mean": sum(sub) / len(sub),
        "med": s[len(s) // 2],
        "max": s[-1],
        "cov50": sum(1 for v in sub if v > 0.5) * 100.0 / len(sub),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Blazingtable v0.9.2 QA polish regression suite")
    ap.add_argument("--bin", default=str(btio.CLI))
    ap.add_argument("--castelvetro-dir", default=None)
    args = ap.parse_args()

    bt_bin = Path(args.bin)
    if not bt_bin.is_file():
        print(f"Binary not found: {bt_bin}", file=sys.stderr)
        return 2

    # =========================================================================
    # SECTION 0 — Makefile ncpu - 1 parallel build contract
    # =========================================================================
    print("\n=== Section 0: Makefile JOBS ?= ncpu - 1 Parallel Build Contract ===")
    ncpu = int(subprocess.check_output(["sysctl", "-n", "hw.ncpu"], text=True).strip())
    expected_jobs = max(1, ncpu - 1)
    db_def = subprocess.check_output(["make", "-C", str(ROOT), "-f", "Makefile", "-pn", "build"], text=True, errors="replace")
    m_def = re.search(r"^BUILD_JOBS := -j(\d+)", db_def, re.M)
    db_ovr = subprocess.check_output(["make", "-C", str(ROOT), "-f", "Makefile", "JOBS=2", "-pn", "build"], text=True, errors="replace")
    m_ovr = re.search(r"^BUILD_JOBS := -j(\d+)", db_ovr, re.M)
    mk_text = (ROOT / "Makefile").read_text()
    check(
        "M7_makefile_jobs_ncpu_minus_1",
        bool(m_def and int(m_def.group(1)) == expected_jobs and m_ovr and int(m_ovr.group(1)) == 2
             and mk_text.count("$(BUILD_JOBS)") >= 2
             and 'for s in $(PY_SUITES_FAST)' in mk_text
             and 'for s in $(PY_SUITES_AI)' in mk_text),
        f"ncpu={ncpu} default_BUILD_JOBS=-j{m_def.group(1) if m_def else '?'} override=-j{m_ovr.group(1) if m_ovr else '?'}",
    )

    castel_dir = resolve_castelvetro_dir(args.castelvetro_dir)
    if castel_dir is None:
        skip("Castelvetro_v092_suite", "Castelvetro RAW/DNG directory not found; pass --castelvetro-dir or set CASTELVETRO_DIR")
        print(f"\n=== V092_QA_POLISH_RESULT failures={FAIL_COUNT} skips={SKIP_COUNT} passed={PASS_COUNT} ===")
        return 0 if FAIL_COUNT == 0 else 1

    arw_dir = castel_dir / "src_arw"
    dng_dir = castel_dir / "dng"
    print(f"binary: {bt_bin}")
    print(f"castelvetro: {castel_dir}")

    with tempfile.TemporaryDirectory(prefix="bt_v092_") as tmp_s:
        td = Path(tmp_s)

        # =====================================================================
        # SECTION 1 — Defect 1.3b: auto_lens=true .ARW/.dng parity + false identity
        # =====================================================================
        print("\n=== Section 1: Defect 1.3b (.ARW vs .dng auto_lens=true Parity & auto_lens=false Identity) ===")
        for stem in ("DSC01473", "DSC01499", "DSC01503", "DSC01081"):
            oa = td / f"{stem}_al_arw.png"
            od = td / f"{stem}_al_dng.png"
            ra = run_bt(bt_bin, ["render", str(arw_dir / f"{stem}.ARW"), str(oa), "--width", "600", "--no-grade-autoload", "--auto-lens", "--bpp", "8", "--json"])
            rd = run_bt(bt_bin, ["render", str(dng_dir / f"{stem}.dng"), str(od), "--width", "600", "--no-grade-autoload", "--auto-lens", "--bpp", "8", "--json"])
            ja = json.loads(ra.stdout) if ra.returncode == 0 else {}
            jd = json.loads(rd.stdout) if rd.returncode == 0 else {}
            opt_a, opt_d = ja.get("optics", {}), jd.get("optics", {})
            wa, ha, pa = read_png_rgb8_or_u16_as_u8(oa)
            wd, hd, pd = read_png_rgb8_or_u16_as_u8(od)
            mean_d = sum(abs(a - b) for a, b in zip(pa, pd)) / max(1, len(pa))
            tl_r_a = sum(pa[(y * wa + x) * 3] for y in range(60) for x in range(60)) / 3600.0
            tl_r_d = sum(pd[(y * wd + x) * 3] for y in range(60) for x in range(60)) / 3600.0
            check(
                f"D1.3b_{stem}_auto_lens_true_parity",
                ra.returncode == 0 and rd.returncode == 0
                and (wa, ha) == (wd, hd)
                and opt_a.get("auto_lens") is True and opt_d.get("auto_lens") is True
                and opt_a.get("opcodes_available") is True and opt_d.get("opcodes_available") is True
                and float(opt_d.get("vig_corr", 0.0)) > 0.05
                and abs(float(opt_a.get("k1", 0.0)) - float(opt_d.get("k1", 1.0))) < 1e-4
                and abs(float(opt_a.get("vig_corr", 0.0)) - float(opt_d.get("vig_corr", 1.0))) < 0.02
                and mean_d <= 0.5 and abs(tl_r_a - tl_r_d) <= 0.5,
                f"src_arw={opt_a.get('source')} src_dng={opt_d.get('source')} k1={opt_d.get('k1')} vig={opt_d.get('vig_corr')} mean|dRGB|={mean_d:.4f} tl_R={tl_r_a:.2f}/{tl_r_d:.2f}",
            )

        # auto_lens=false identity
        off_a = td / "1473_off_arw.png"
        off_d = td / "1473_off_dng.png"
        r_oa = run_bt(bt_bin, ["render", str(arw_dir / "DSC01473.ARW"), str(off_a), "--width", "600", "--no-grade-autoload", "--bpp", "8"])
        r_od = run_bt(bt_bin, ["render", str(dng_dir / "DSC01473.dng"), str(off_d), "--width", "600", "--no-grade-autoload", "--bpp", "8"])
        _, _, poa = read_png_rgb8_or_u16_as_u8(off_a)
        _, _, pod = read_png_rgb8_or_u16_as_u8(off_d)
        off_diffs = [abs(a - b) for a, b in zip(poa, pod)]
        off_mean = sum(off_diffs) / max(1, len(off_diffs))
        off_max = max(off_diffs, default=0)
        check(
            "D1.3b_DSC01473_auto_lens_false_identity",
            r_oa.returncode == 0 and r_od.returncode == 0 and off_mean <= 0.005 and off_max <= 1,
            f"mean|dRGB|={off_mean:.6f} max|dRGB|={off_max}",
        )

        # Synthetic DNG without opcodes/SR2 must stay honest
        syn_dng = td / "no_opcodes.dng"
        btio.run_plain([btio.GEN, str(syn_dng), "320", "240"])
        r_syn = run_bt(bt_bin, ["render", str(syn_dng), str(td / "no_op.png"), "--auto-lens", "--json"])
        j_syn = json.loads(r_syn.stdout)
        check(
            "D1.3b_synthetic_no_opcodes_never_fabricates_vignette",
            r_syn.returncode == 0
            and j_syn.get("optics", {}).get("opcodes_available") is False
            and abs(float(j_syn.get("optics", {}).get("vig_corr", 1.0))) < 1e-6
            and any((w.get("code") if isinstance(w, dict) else w) == "OPTICS_PROFILE_UNAVAILABLE" for w in j_syn.get("warnings", [])),
            f"optics={j_syn.get('optics')} warnings={j_syn.get('warnings')}",
        )

        # =====================================================================
        # SECTION 2 — Defect 3.1b: Ansel 0.8 Y[40,80) neutrality & cheek/beard retention
        # =====================================================================
        print("\n=== Section 2: Defect 3.1b (Ansel 0.8 Shadow-Band Neutrality & Cheek/Beard Detail) ===")
        for stem in ("DSC01401", "DSC01473"):
            pb_p = td / f"{stem}_base1200.png"
            pa_p = td / f"{stem}_ansel1200.png"
            rb = run_bt(bt_bin, ["render", str(arw_dir / f"{stem}.ARW"), str(pb_p), "--width", "1200", "--no-grade-autoload", "--bpp", "8"])
            ra = run_bt(bt_bin, ["render", str(arw_dir / f"{stem}.ARW"), str(pa_p), "--width", "1200", "--no-grade-autoload", "--ai-raw-denoise", "0.8", "--bpp", "8"])
            w, h, pb = read_png_rgb8_or_u16_as_u8(pb_p)
            wa, ha, pa = read_png_rgb8_or_u16_as_u8(pa_p)
            assert (w, h) == (wa, ha)

            bins = [(0, 20), (20, 40), (40, 80)]
            acc = {b: [0, 0.0, 0.0] for b in bins}
            for i in range(0, w * h * 3, 3):
                yb = 0.299 * pb[i] + 0.587 * pb[i + 1] + 0.114 * pb[i + 2]
                for lo, hi in bins:
                    if lo <= yb < hi:
                        acc[(lo, hi)][0] += 1
                        acc[(lo, hi)][1] += (pb[i + 2] - pb[i])
                        acc[(lo, hi)][2] += (pa[i + 2] - pa[i])
                        break
            dbrs = {b: ((acc[b][2] - acc[b][1]) / acc[b][0] if acc[b][0] else 0.0) for b in bins}
            check(
                f"D3.1b_{stem}_all_3_shadow_bins_neutral",
                rb.returncode == 0 and ra.returncode == 0 and all(abs(dbrs[b]) <= 1.5 for b in bins),
                " ".join(f"Y{b[0]}-{b[1]}={dbrs[b]:+.2f}" for b in bins),
            )

            if stem == "DSC01401":
                def box_grad(pix, x0f, y0f, x1f, y1f):
                    x0, y0, x1, y1 = int(x0f * w), int(y0f * h), int(x1f * w), int(y1f * h)
                    ys = [[0.299 * pix[(y * w + x) * 3] + 0.587 * pix[(y * w + x) * 3 + 1] + 0.114 * pix[(y * w + x) * 3 + 2] for x in range(x0, x1)] for y in range(y0, y1)]
                    gs = [math.hypot(0.5 * (ys[r][c + 1] - ys[r][c - 1]), 0.5 * (ys[r + 1][c] - ys[r - 1][c])) for r in range(1, len(ys) - 1) for c in range(1, len(ys[0]) - 1)]
                    return sum(gs) / len(gs)

                gb_mid, ga_mid = box_grad(pb, 0.37, 0.41, 0.50, 0.50), box_grad(pa, 0.37, 0.41, 0.50, 0.50)
                gb_rt, ga_rt = box_grad(pb, 0.65, 0.41, 0.78, 0.52), box_grad(pa, 0.65, 0.41, 0.78, 0.52)
                ret_mid = 100.0 * ga_mid / max(1e-6, gb_mid)
                ret_rt = 100.0 * ga_rt / max(1e-6, gb_rt)
                check(
                    "D3.1b_DSC01401_cheek_beard_gradient_retention",
                    ret_mid >= 70.0 and ret_rt >= 70.0,
                    f"mid_face_beard={ret_mid:.1f}% right_face_beard={ret_rt:.1f}% (target >=70%)",
                )
            else:
                def box_hf(pix, x0f, y0f, x1f, y1f):
                    x0, y0, x1, y1 = int(x0f * w), int(y0f * h), int(x1f * w), int(y1f * h)
                    ys = [[0.299 * pix[(y * w + x) * 3] + 0.587 * pix[(y * w + x) * 3 + 1] + 0.114 * pix[(y * w + x) * 3 + 2] for x in range(x0, x1)] for y in range(y0, y1)]
                    hfs = [abs(ys[r][c] - 0.25 * (ys[r - 1][c] + ys[r + 1][c] + ys[r][c - 1] + ys[r][c + 1])) for r in range(1, len(ys) - 1) for c in range(1, len(ys[0]) - 1)]
                    return sum(hfs) / len(hfs)

                hf_whole = box_hf(pa, 0.05, 0.05, 0.95, 0.95) / max(1e-6, box_hf(pb, 0.05, 0.05, 0.95, 0.95))
                hf_flat = box_hf(pa, 0.05, 0.45, 0.18, 0.65) / max(1e-6, box_hf(pb, 0.05, 0.45, 0.18, 0.65))
                check(
                    "D3.1b_DSC01473_high_iso_denoise_effective",
                    hf_whole <= 0.80 and hf_flat <= 0.78,
                    f"whole_hf_ratio={hf_whole:.3f} flat_door_hf_ratio={hf_flat:.3f} (target <=0.80/0.78)",
                )

        # =====================================================================
        # SECTION 3 — Defects 2.3b, 2.1b, 2.x-b: SAM 3.1 Mask Precision
        # =====================================================================
        print("\n=== Section 3: Defects 2.3b, 2.1b, 2.x-b (SAM 3.1 Finger-Web, Hair & Pilaster Precision) ===")
        h_img = td / "1503_h_img.png"
        h_msk = td / "1503_h_msk.png"
        s_msk = td / "1503_s_msk.png"
        r1 = run_bt(bt_bin, ["render", str(arw_dir / "DSC01503.ARW"), str(h_img), "--width", "600", "--no-grade-autoload", "--bpp", "8", "--ai-mask", "text:conductor's hands", "--ai-mask-out", str(h_msk)])
        r2 = run_bt(bt_bin, ["render", str(arw_dir / "DSC01503.ARW"), str(td / "1503_s_img.png"), "--width", "600", "--no-grade-autoload", "--bpp", "8", "--ai-mask", "skin", "--ai-mask-out", str(s_msk)])
        wh, hh, mh = load_mask_norm(h_msk)
        _, _, ms = load_mask_norm(s_msk)
        wi, hi, pix_h = read_png_rgb8_or_u16_as_u8(h_img)
        assert (wh, hh) == (wi, hi)
        x0, y0, x1, y1 = int(0.56 * wh), int(0.24 * hh), int(0.71 * wh), int(0.35 * hh)
        excess_over_skin = sum(
            1 for y in range(y0, y1) for x in range(x0, x1)
            if (0.299 * pix_h[(y * wh + x) * 3] + 0.587 * pix_h[(y * wh + x) * 3 + 1] + 0.114 * pix_h[(y * wh + x) * 3 + 2]) < 45
            and mh[y * wh + x] > 0.25 and ms[y * wh + x] < 0.15
        )
        right_beanie = zone_stats(wh, hh, mh, 0.665, 0.25, 0.705, 0.33)
        left_brick = zone_stats(wh, hh, mh, 0.57, 0.25, 0.595, 0.33)
        check(
            "D2.3b_01503_hands_finger_web_tight_vs_skin",
            r1.returncode == 0 and r2.returncode == 0 and excess_over_skin == 0 and right_beanie["med"] <= 0.02 and left_brick["med"] <= 0.02,
            f"excess_over_skin={excess_over_skin}px right_beanie_med={right_beanie['med']:.4f} left_brick_med={left_brick['med']:.4f}",
        )

        # 2.1b: 01473 ai.hair BL silhouette + clothes disjoint + 01503 ai.hair scarf smear
        m73_h = td / "1473_hair.png"
        m73_c = td / "1473_clothes.png"
        run_bt(bt_bin, ["render", str(arw_dir / "DSC01473.ARW"), str(td / "1473_ho.png"), "--width", "600", "--no-grade-autoload", "--ai-mask", "hair", "--ai-mask-out", str(m73_h)])
        run_bt(bt_bin, ["render", str(arw_dir / "DSC01473.ARW"), str(td / "1473_co.png"), "--width", "600", "--no-grade-autoload", "--ai-mask", "clothes", "--ai-mask-out", str(m73_c)])
        w7, h7, v7h = load_mask_norm(m73_h)
        _, _, v7c = load_mask_norm(m73_c)
        bl_sil = zone_stats(w7, h7, v7h, 0.08, 0.90, 0.28, 1.00)
        ov73 = sum(1 for a, b in zip(v7h, v7c) if a > 0.5 and b > 0.5) * 100.0 / len(v7h)
        check(
            "D2.1b_01473_ai_hair_oof_silhouette_and_beanies_eliminated",
            bl_sil["max"] <= 0.05 and ov73 <= 0.10,
            f"bot_left_sil_max={bl_sil['max']:.4f} hair_clothes_overlap={ov73:.4f}%",
        )

        m03_h = td / "1503_hair.png"
        run_bt(bt_bin, ["render", str(arw_dir / "DSC01503.ARW"), str(td / "1503_ho.png"), "--width", "600", "--no-grade-autoload", "--ai-mask", "hair", "--ai-mask-out", str(m03_h)])
        w3, h3, v3h = load_mask_norm(m03_h)
        scarf_r = zone_stats(w3, h3, v3h, 0.70, 0.54, 0.92, 0.84)
        all_h03 = zone_stats(w3, h3, v3h, 0.0, 0.0, 1.0, 1.0)
        check(
            "D2.1b_01503_ai_hair_scarf_smear_zero",
            scarf_r["max"] <= 0.05 and all_h03["cov50"] >= 0.50,
            f"right_scarf_max={scarf_r['max']:.4f} real_hair_cov={all_h03['cov50']:.2f}%",
        )

        # 2.x-b: 01499 floodlit brick wall pilaster solidity + doorway exclusion
        m99_b = td / "1499_brick.png"
        run_bt(bt_bin, ["render", str(arw_dir / "DSC01499.ARW"), str(td / "1499_bo.png"), "--width", "600", "--no-grade-autoload", "--ai-mask", "text:floodlit brick wall", "--ai-mask-out", str(m99_b)])
        w9, h9, v9b = load_mask_norm(m99_b)
        ul9 = zone_stats(w9, h9, v9b, 0.02, 0.02, 0.35, 0.25)
        pil9 = zone_stats(w9, h9, v9b, 0.47, 0.08, 0.56, 0.45)
        rw9 = zone_stats(w9, h9, v9b, 0.60, 0.05, 0.78, 0.35)
        door9 = zone_stats(w9, h9, v9b, 0.30, 0.38, 0.44, 0.72)
        check(
            "D2.xb_01499_floodlit_brick_wall_pilaster_and_doorway",
            ul9["med"] >= 0.85 and pil9["med"] >= 0.85 and rw9["med"] >= 0.85 and door9["med"] <= 0.15,
            f"UL_med={ul9['med']:.3f} pilaster_med={pil9['med']:.3f} right_wall_med={rw9['med']:.3f} door_med={door9['med']:.3f}",
        )

        # =====================================================================
        # SECTION 4 — Defect 3.x-b: Portrait odd-height SR parity & 4x warning
        # =====================================================================
        print("\n=== Section 4: Defect 3.x-b (Portrait RealPLKSR 2x/4x Exact Base Dimensions) ===")
        base_1401 = td / "1401_base2400.jpg"
        sr2_1401 = td / "1401_sr2x.jpg"
        sr2_1473 = td / "1473_sr2x.jpg"
        sr4_1401 = td / "1401_sr4x_800.jpg"
        rb0 = run_bt(bt_bin, ["render", str(arw_dir / "DSC01401.ARW"), str(base_1401), "--width", "2400", "--no-grade-autoload", "--json"])
        r21 = run_bt(bt_bin, ["render", str(arw_dir / "DSC01401.ARW"), str(sr2_1401), "--width", "1200", "--no-grade-autoload", "--ai-upscale", "2", "--json"])
        r27 = run_bt(bt_bin, ["render", str(arw_dir / "DSC01473.ARW"), str(sr2_1473), "--width", "1200", "--no-grade-autoload", "--ai-upscale", "2", "--json"])
        r41 = run_bt(bt_bin, ["render", str(arw_dir / "DSC01401.ARW"), str(sr4_1401), "--width", "800", "--no-grade-autoload", "--ai-upscale", "4", "--json"])
        wb0, hb0 = jpeg_dimensions(base_1401)
        w21, h21 = jpeg_dimensions(sr2_1401)
        w27, h27 = jpeg_dimensions(sr2_1473)
        w41, h41 = jpeg_dimensions(sr4_1401)
        j21 = json.loads(r21.stdout)
        j41 = json.loads(r41.stdout)
        has_hi_warn = any((w.get("code") if isinstance(w, dict) else w) == "UPSCALE_HIGH_ISO_NO_DENOISE" for w in j41.get("warnings", []))
        check(
            "D3.xb_portrait_2x_matches_base_2400x3599_and_landscape_2400x1600",
            rb0.returncode == 0 and r21.returncode == 0 and r27.returncode == 0
            and (w21, h21) == (wb0, hb0) == (2400, 3599)
            and (w27, h27) == (2400, 1600)
            and j21.get("audit", {}).get("nan_count") == 0,
            f"1401_base={wb0}x{hb0} 1401_2x={w21}x{h21} 1473_2x={w27}x{h27}",
        )
        check(
            "D3.xb_portrait_4x_800px_exact_3200x4799_and_warning",
            r41.returncode == 0 and (w41, h41) == (3200, 4799) and has_hi_warn and j41.get("audit", {}).get("nan_count") == 0,
            f"1401_4x={w41}x{h41} warn_present={has_hi_warn}",
        )

    print(f"\n=== V092_QA_POLISH_RESULT failures={FAIL_COUNT} skips={SKIP_COUNT} passed={PASS_COUNT} ===")
    return 0 if FAIL_COUNT == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
