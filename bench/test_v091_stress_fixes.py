#!/usr/bin/env python3
"""Blazingtable v0.9.1 Stress-Test & Independent 1:1 QA Regression Suite.

Covers all 12 verified stress-test & independent 1:1 QA fixes with zero
hardcoded local paths (dynamically resolves the Castelvetro fixture directory
via CASTELVETRO_DIR or $HOME):
  - 1.1 & 1.2: 2-concurrent & 4-concurrent CoreML/E5RT SAM 3.1 --json parity,
               zero stdout corruption, zero crash, no E5RT stall
  - 1.3:       Native Sony A7 V .ARW active width (7030x4688), SubIFD optics
               telemetry, and cross-format rasterfile (space=upright) parity
  - 3.1:       Ansel neural RAW denoise deep-shadow neutrality (|d(B-R)| <= 1.5)
               and high-ISO noise suppression on ARW + DNG
  - 3.x:       RealPLKSR 2x exact dimension rounding, denoise-before-upscale
               ordering, and [UPSCALE_HIGH_ISO_NO_DENOISE] warning contract
  - 2.x..2.3:  SAM 3.1 + BiRefNet v2 text/exemplar/preset precision + baselines
  - 2.4:       CLI --ai-mask-out and --ai-mask-overlay honoring --width
  - 5.1:       Strict CLI --ai-mask validation (EXIT=3, typed codes, 0 files)
  - 5.2:       Strict mask.raster schema & producer validation in CLI + agent RPC
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import os
import struct
import subprocess
import sys
import tempfile
import time
import zlib
from pathlib import Path
from typing import Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "bench"))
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


def discover_castelvetro(override: Optional[str]) -> Optional[Path]:
    candidates = []
    if override:
        candidates.append(Path(override))
    env = os.environ.get("CASTELVETRO_DIR")
    if env:
        candidates.append(Path(env))
    home = Path.home()
    candidates.append(
        home / "OpenBot" / "Shared" / "content-team" / "gioventu-musicale-20261208-castelvetro" / "photos"
    )
    for c in candidates:
        if (c / "src_arw" / "DSC01401.ARW").exists() and (c / "dng" / "DSC01401.dng").exists():
            return c
    return None


def read_png_gray_f32(path: Path) -> Tuple[int, int, List[float]]:
    """Stdlib 8-bit/16-bit grayscale (or RGB->luma) PNG reader returning flat [0,1] floats."""
    data = path.read_bytes()
    if data[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError(f"Not a PNG: {path}")
    pos = 8
    w = h = bd = ct = 0
    idat = bytearray()
    while pos + 8 <= len(data):
        ln, typ = struct.unpack(">I4s", data[pos : pos + 8])
        chunk = data[pos + 8 : pos + 8 + ln]
        pos += 12 + ln
        if typ == b"IHDR":
            w, h, bd, ct = struct.unpack(">IIBB", chunk[:10])
        elif typ == b"IDAT":
            idat.extend(chunk)
        elif typ == b"IEND":
            break
    raw = zlib.decompress(bytes(idat))
    channels = {0: 1, 2: 3, 4: 2, 6: 4}[ct]
    bpc = bd // 8
    bpp = channels * bpc
    stride = w * bpp
    recon = bytearray(h * stride)

    def paeth(a: int, b: int, c: int) -> int:
        p = a + b - c
        pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
        if pa <= pb and pa <= pc:
            return a
        return b if pb <= pc else c

    off = 0
    for y in range(h):
        ftype = raw[off]
        off += 1
        row_out = y * stride
        prev_out = (y - 1) * stride
        for x in range(stride):
            v = raw[off + x]
            a = recon[row_out + x - bpp] if x >= bpp else 0
            b = recon[prev_out + x] if y > 0 else 0
            c = recon[prev_out + x - bpp] if (y > 0 and x >= bpp) else 0
            if ftype == 0:
                r = v
            elif ftype == 1:
                r = (v + a) & 0xFF
            elif ftype == 2:
                r = (v + b) & 0xFF
            elif ftype == 3:
                r = (v + ((a + b) >> 1)) & 0xFF
            elif ftype == 4:
                r = (v + paeth(a, b, c)) & 0xFF
            else:
                raise ValueError(f"Unsupported PNG filter {ftype}")
            recon[row_out + x] = r
        off += stride

    out: List[float] = [0.0] * (w * h)
    if channels == 1 and bd == 16:
        inv = 1.0 / 65535.0
        for i, (val,) in enumerate(struct.iter_unpack(">H", recon)):
            out[i] = val * inv
    elif channels == 1 and bd == 8:
        inv = 1.0 / 255.0
        for i, val in enumerate(recon):
            out[i] = val * inv
    elif channels >= 3 and bd == 16:
        inv = 1.0 / 65535.0
        step = channels * 2
        for i in range(w * h):
            r, g, b = struct.unpack_from(">HHH", recon, i * step)
            out[i] = (0.2126 * r + 0.7152 * g + 0.0722 * b) * inv
    else:
        inv = 1.0 / 255.0
        for i in range(w * h):
            base = i * channels
            out[i] = (0.2126 * recon[base] + 0.7152 * recon[base + 1] + 0.0722 * recon[base + 2]) * inv
    return w, h, out


def jpeg_dimensions(path: Path) -> Tuple[int, int]:
    """Read SOF0/SOF2 width/height from a JPEG without external deps."""
    data = path.read_bytes()
    if data[:2] != b"\xff\xd8":
        raise ValueError(f"Not a JPEG: {path}")
    i = 2
    while i + 4 < len(data):
        if data[i] != 0xFF:
            i += 1
            continue
        while i < len(data) and data[i] == 0xFF:
            i += 1
        if i >= len(data):
            break
        marker = data[i]
        i += 1
        if marker in (0xD8, 0xD9, 0x01) or (0xD0 <= marker <= 0xD7):
            continue
        seg_len = struct.unpack(">H", data[i : i + 2])[0]
        if marker in (0xC0, 0xC1, 0xC2):
            h, w = struct.unpack(">HH", data[i + 3 : i + 7])
            return w, h
        i += seg_len
    raise ValueError(f"No SOF marker in JPEG: {path}")


def zone_stats(w: int, h: int, mask: List[float], x0: float, y0: float, x1: float, y1: float) -> Dict[str, float]:
    ix0, ix1 = max(0, int(x0 * w)), min(w, int(x1 * w))
    iy0, iy1 = max(0, int(y0 * h)), min(h, int(y1 * h))
    vals: List[float] = []
    for y in range(iy0, iy1):
        row = y * w
        vals.extend(mask[row + ix0 : row + ix1])
    if not vals:
        return {"mean": 0.0, "med": 0.0, "max": 0.0, "cov50": 0.0}
    vals.sort()
    n = len(vals)
    return {
        "mean": sum(vals) / n,
        "med": vals[n // 2],
        "max": vals[-1],
        "cov50": sum(1 for v in vals if v > 0.5) * 100.0 / n,
    }


def shadow_and_hf_metrics(png16_path: Path) -> Dict[str, float]:
    """Compute shadow B-R cast and high-frequency luma residual energy on 16-bit PNG."""
    w, h, ch, rgb = btio.png_pixels16(str(png16_path))
    inv = 255.0 / 65535.0
    # Sample every 2nd pixel for speed (~240k pixels at 1200x1800)
    y_lt20 = [0.0, 0.0, 0.0, 0]
    y_20_40 = [0.0, 0.0, 0.0, 0]
    hf_sum = 0.0
    hf_cnt = 0
    for y in range(1, h - 1, 2):
        row = y * w * ch
        row_u = (y - 1) * w * ch
        row_d = (y + 1) * w * ch
        for x in range(1, w - 1, 2):
            idx = row + x * ch
            r = rgb[idx] * inv
            g = rgb[idx + 1] * inv
            b = rgb[idx + 2] * inv
            lum = 0.2126 * r + 0.7152 * g + 0.0722 * b
            if lum < 20.0:
                y_lt20[0] += r
                y_lt20[1] += g
                y_lt20[2] += b
                y_lt20[3] += 1
            elif lum < 40.0:
                y_20_40[0] += r
                y_20_40[1] += g
                y_20_40[2] += b
                y_20_40[3] += 1
            # 4-neighbor Laplacian on luma in shadows/midtones (10 <= Y <= 160)
            if 10.0 <= lum <= 160.0:
                l_l = (0.2126 * rgb[idx - ch] + 0.7152 * rgb[idx - ch + 1] + 0.0722 * rgb[idx - ch + 2]) * inv
                l_r = (0.2126 * rgb[idx + ch] + 0.7152 * rgb[idx + ch + 1] + 0.0722 * rgb[idx + ch + 2]) * inv
                iu = row_u + x * ch
                idn = row_d + x * ch
                l_u = (0.2126 * rgb[iu] + 0.7152 * rgb[iu + 1] + 0.0722 * rgb[iu + 2]) * inv
                l_d = (0.2126 * rgb[idn] + 0.7152 * rgb[idn + 1] + 0.0722 * rgb[idn + 2]) * inv
                hf_sum += abs(lum - 0.25 * (l_l + l_r + l_u + l_d))
                hf_cnt += 1

    def br_of(acc: List[float]) -> float:
        if acc[3] == 0:
            return 0.0
        return (acc[2] - acc[0]) / acc[3]

    return {
        "br_lt20": br_of(y_lt20),
        "n_lt20": float(y_lt20[3]),
        "br_20_40": br_of(y_20_40),
        "n_20_40": float(y_20_40[3]),
        "hf": (hf_sum / hf_cnt) if hf_cnt else 0.0,
    }


def run_bt(bt_bin: str, args: List[str], timeout: int = 180) -> subprocess.CompletedProcess:
    return subprocess.run([bt_bin] + args, capture_output=True, text=True, timeout=timeout)


def main() -> int:
    ap = argparse.ArgumentParser(description="Blazingtable v0.9.1 stress-fix regression suite")
    ap.add_argument("--bin", default=str(REPO_ROOT / "build" / "blazingtable"))
    ap.add_argument("--castelvetro-dir", default=None)
    args = ap.parse_args()

    bt_bin = args.bin
    cast = discover_castelvetro(args.castelvetro_dir)
    print(f"binary: {bt_bin}")
    print(f"castelvetro: {cast if cast else 'NOT FOUND'}")

    with tempfile.TemporaryDirectory(prefix="bt_v091_reg_") as td_str:
        td = Path(td_str)

        # Build a synthetic DNG for portable checks if Castelvetro is absent
        syn_dng = td / "syn_600x400.dng"
        gen_bin = REPO_ROOT / "build" / "gen_torture_dng"
        if gen_bin.exists():
            subprocess.run([str(gen_bin), str(syn_dng), "600", "400"], check=True, capture_output=True)
        probe_raw = str(cast / "src_arw" / "DSC01401.ARW") if cast else str(syn_dng)

        # =====================================================================
        # SECTION 1 — Defect 5.1: Strict CLI --ai-mask validation (0 files)
        # =====================================================================
        print("\n=== Section 1: Defect 5.1 (Strict CLI --ai-mask Fail-Loud) ===")
        bad_masks = [
            ("nonexistent_mode_xyz", "UNKNOWN_AI_MODE"),
            ("point:notanumber", "INVALID_AI_MASK_ARG"),
            ("point:0.5", "INVALID_AI_MASK_ARG"),
            ("point:0.5,0.5,0.5", "INVALID_AI_MASK_ARG"),
            ("point:1.2,0.5", "INVALID_AI_MASK_ARG"),
            ("point:-0.1,0.5", "INVALID_AI_MASK_ARG"),
            ("point:nan,0.5", "INVALID_AI_MASK_ARG"),
            ("point:0.5,0.5junk", "INVALID_AI_MASK_ARG"),
            ("box:0.5,0.5,0.2,0.8", "INVALID_AI_MASK_ARG"),
            ("exemplar:0.1,0.2", "INVALID_AI_MASK_ARG"),
            ("exemplar:0.5,0.5,0.5,0.8", "INVALID_AI_MASK_ARG"),
            ("text:", "MISSING_AI_PROMPT"),
            ("text:   ", "MISSING_AI_PROMPT"),
            ("point", "INVALID_AI_MASK_ARG"),
            ("exemplar", "INVALID_AI_MASK_ARG"),
            ("", "INVALID_AI_MASK_ARG"),
        ]
        all_51_ok = True
        bad_51_detail = ""
        for idx, (arg, expect_code) in enumerate(bad_masks):
            out_jpg = td / f"bad51_{idx}.jpg"
            r = run_bt(bt_bin, ["render", probe_raw, str(out_jpg), "--width", "400",
                                "--no-grade-autoload", "--ai-mask", arg, "--json"])
            try:
                j = json.loads(r.stdout)
                code = j["diagnostics"][0]["code"]
            except Exception:
                j, code = None, None
            if r.returncode != 3 or out_jpg.exists() or not j or j.get("ok") is not False or code != expect_code:
                all_51_ok = False
                bad_51_detail = f"arg={arg!r} rc={r.returncode} exists={out_jpg.exists()} code={code} want={expect_code}"
                break
        check("D5.1_cli_ai_mask_strict_reject_0_files", all_51_ok,
              f"{len(bad_masks)}/{len(bad_masks)} rejected EXIT=3 with 0 output files" if all_51_ok else bad_51_detail)

        # =====================================================================
        # SECTION 2 — Defect 5.2: Orphan & misplaced mask.raster (CLI + Agent)
        # =====================================================================
        print("\n=== Section 2: Defect 5.2 (Orphan & Misplaced mask.raster Fail-Loud) ===")
        bad_grades = [
            ("misplaced_path_space", {
                "format": "blazingtable-grade", "version": 1, "exif_orientation": 1,
                "ops": [{"op": "exposure", "enabled": True, "params": {"exposure": 1.0},
                         "mask": {"raster": {"source": "rasterfile", "path": "/nonexistent/mask.png", "space": "upright"}}}]
            }),
            ("orphan_no_producer", {
                "format": "blazingtable-grade", "version": 1, "exif_orientation": 1,
                "ops": [{"op": "exposure", "enabled": True, "params": {"exposure": 1.0},
                         "mask": {"raster": {"source": "rasterfile", "instance": 0, "id": 0}}}]
            }),
            ("disabled_producer", {
                "format": "blazingtable-grade", "version": 1, "exif_orientation": 1,
                "ops": [
                    {"op": "rasterfile", "enabled": False, "instance": 0,
                     "params": {"path": str(td / "x.png"), "space": "upright"}},
                    {"op": "exposure", "enabled": True, "params": {"exposure": 1.0},
                     "mask": {"raster": {"source": "rasterfile", "instance": 0, "id": 0}}}
                ]
            }),
        ]
        cli_52_ok = True
        cli_52_detail = ""
        for name, doc in bad_grades:
            gp = td / f"{name}.btgrade"
            ej = td / f"{name}.json"
            out_jpg = td / f"{name}.jpg"
            gp.write_text(json.dumps(doc))
            ej.write_text(json.dumps({"ops": doc["ops"]}))
            r1 = run_bt(bt_bin, ["render", probe_raw, str(gp), str(out_jpg), "--width", "400", "--json"])
            r2 = run_bt(bt_bin, ["render", probe_raw, str(out_jpg), "--width", "400",
                                 "--no-grade-autoload", "--edit-json", str(ej), "--json"])
            r3 = run_bt(bt_bin, ["render", "--validate", str(gp)])
            if (r1.returncode != 3 or r2.returncode != 3 or r3.returncode != 3 or out_jpg.exists() or
                    "INVALID_RASTER_MASK_REF" not in r1.stdout or
                    "INVALID_RASTER_MASK_REF" not in r2.stdout + r2.stderr or
                    "INVALID_RASTER_MASK_REF" not in r3.stdout):
                cli_52_ok = False
                cli_52_detail = f"{name}: r1={r1.returncode} r2={r2.returncode} r3={r3.returncode} exists={out_jpg.exists()}"
                break
        check("D5.2_cli_btgrade_editjson_validate_reject_0_files", cli_52_ok,
              "3/3 cases rejected EXIT=3 INVALID_RASTER_MASK_REF with 0 output files" if cli_52_ok else cli_52_detail)

        store_dir = td / "agent_store"
        reqs = [
            {"jsonrpc": "2.0", "id": 1, "method": "doc.open", "params": {"doc": "d1", "path": probe_raw}},
            {"jsonrpc": "2.0", "id": 2, "method": "grade.apply", "params": {
                "doc": "d1", "expect_head": "", "ops": [
                    {"op": "exposure", "enabled": True, "params": {"exposure": 1.0},
                     "mask": {"raster": {"source": "rasterfile", "instance": 0, "id": 0}}}
                ]}},
            {"jsonrpc": "2.0", "id": 3, "method": "grade.apply", "params": {
                "doc": "d1", "expect_head": "", "ops": [
                    {"op": "exposure", "enabled": True, "params": {"exposure": 1.0},
                     "mask": {"raster": {"source": "rasterfile", "path": "/nonexistent/m.png", "space": "upright"}}}
                ]}},
            {"jsonrpc": "2.0", "id": 4, "method": "grade.apply", "params": {
                "doc": "d1", "expect_head": "", "ops": [
                    {"op": "rasterfile", "enabled": False, "instance": 0,
                     "params": {"path": str(td / "x.png"), "space": "upright"}},
                    {"op": "exposure", "enabled": True, "params": {"exposure": 1.0},
                     "mask": {"raster": {"source": "rasterfile", "instance": 0, "id": 0}}}
                ]}},
            {"jsonrpc": "2.0", "id": 5, "method": "doc.close", "params": {"doc": "d1"}},
        ]
        ar = subprocess.run(
            [bt_bin, "agent", "--store", str(store_dir), "--serve"],
            input="\n".join(json.dumps(x) for x in reqs) + "\n",
            capture_output=True, text=True, timeout=60,
        )
        resps = [json.loads(line) for line in ar.stdout.strip().splitlines() if line.strip()]
        agent_52_ok = (
            len(resps) == 5
            and all("error" in resps[k] and "INVALID_RASTER_MASK_REF" in resps[k]["error"]["message"] for k in (1, 2, 3))
        )
        check("D5.2_agent_rpc_validate_graph_rejects_raster_refs", agent_52_ok,
              "orphan + misplaced-keys + disabled-producer all rejected via StudioKernel" if agent_52_ok else str(resps))

        if cast is None:
            skip("Castelvetro_real_shoot_sections", "Castelvetro fixture directory not present")
            print(f"\n=== V091_STRESS_FIXES_RESULT failures={FAIL_COUNT} skips={SKIP_COUNT} ===")
            return 0 if FAIL_COUNT == 0 else 1

        arw_dir = cast / "src_arw"
        dng_dir = cast / "dng"
        grade_dir = cast / "v5.1" / "work"

        # =====================================================================
        # SECTION 3 — Defects 1.1 & 1.2: 2-concurrent & 4-concurrent CoreML/E5RT
        # =====================================================================
        print("\n=== Section 3: Defects 1.1 & 1.2 (2-Concurrent & 4-Concurrent CoreML/E5RT --json) ===")
        g1401 = str(grade_dir / "DSC01401.dng.btgrade")
        solo_out = td / "solo_1401.jpg"
        r_solo = run_bt(bt_bin, ["render", str(arw_dir / "DSC01401.ARW"), g1401, str(solo_out), "--width", "1200", "--json"])
        j_solo = json.loads(r_solo.stdout)
        check("D1.1_solo_baseline_ok", r_solo.returncode == 0 and j_solo.get("ok") is True and solo_out.stat().st_size > 10000,
              f"mask_ms={j_solo.get('ai', {}).get('mask_ms', 0):.0f}")
        solo_bytes = solo_out.read_bytes()

        def run_concurrent_batch(label: str, jobs: List[Tuple[str, str, str]]) -> None:
            t0 = time.monotonic()
            results = []
            with concurrent.futures.ThreadPoolExecutor(max_workers=len(jobs)) as ex:
                futs = [
                    ex.submit(run_bt, bt_bin, ["render", inp, grd, outp, "--width", "1200", "--json"], 240)
                    for inp, grd, outp in jobs
                ]
                for f in futs:
                    results.append(f.result())
            wall = time.monotonic() - t0
            all_ok = True
            max_mask_ms = 0.0
            detail_err = ""
            for (inp, grd, outp), r in zip(jobs, results):
                if r.returncode != 0:
                    all_ok = False
                    detail_err = f"rc={r.returncode} err={r.stderr[:200]}"
                    break
                # Strict JSON check: stdout must parse cleanly with ZERO prefix noise
                if not r.stdout.lstrip().startswith("{"):
                    all_ok = False
                    detail_err = f"stdout prefix noise: {r.stdout[:120]!r}"
                    break
                j = json.loads(r.stdout)
                if not j.get("ok") or j.get("audit", {}).get("nan_count", 1) != 0:
                    all_ok = False
                    detail_err = f"bad json payload: {j}"
                    break
                if not Path(outp).exists() or Path(outp).stat().st_size < 10000:
                    all_ok = False
                    detail_err = f"missing/empty output {outp}"
                    break
                ms = float(j.get("ai", {}).get("mask_ms", 0.0))
                if ms > max_mask_ms:
                    max_mask_ms = ms
                if inp.endswith("DSC01401.ARW") and grd == g1401:
                    if Path(outp).read_bytes() != solo_bytes:
                        all_ok = False
                        detail_err = "pixel/byte mismatch vs solo run on DSC01401.ARW"
                        break
            check(f"D1.1_D1.2_{label}_100pct_valid_json_no_stall",
                  all_ok and max_mask_ms < 25000.0,
                  f"{len(jobs)}/{len(jobs)} ok wall={wall:.1f}s max_mask_ms={max_mask_ms:.0f}" if all_ok else detail_err)

        run_concurrent_batch("2_concurrent", [
            (str(arw_dir / "DSC01401.ARW"), g1401, str(td / "c2_1401_arw.jpg")),
            (str(dng_dir / "DSC01401.dng"), g1401, str(td / "c2_1401_dng.jpg")),
        ])
        run_concurrent_batch("4_concurrent", [
            (str(arw_dir / "DSC01401.ARW"), g1401, str(td / "c4_1401_arw.jpg")),
            (str(dng_dir / "DSC01401.dng"), g1401, str(td / "c4_1401_dng.jpg")),
            (str(arw_dir / "DSC01503.ARW"), str(grade_dir / "DSC01503.dng.btgrade"), str(td / "c4_1503_arw.jpg")),
            (str(dng_dir / "DSC01503.dng"), str(grade_dir / "DSC01503.dng.btgrade"), str(td / "c4_1503_dng.jpg")),
        ])

        # =====================================================================
        # SECTION 4 — Defect 1.3: Native Sony A7 V .ARW width & SubIFD optics
        # =====================================================================
        print("\n=== Section 4: Defect 1.3 (Sony A7 V .ARW Width 7030 & SubIFD Optics Parity) ===")
        r_arw = run_bt(bt_bin, ["render", str(arw_dir / "DSC01473.ARW"), str(td / "arw_1473.jpg"),
                                "--width", "2400", "--no-grade-autoload", "--auto-lens", "--json"])
        r_dng = run_bt(bt_bin, ["render", str(dng_dir / "DSC01473.dng"), str(td / "dng_1473.jpg"),
                                "--width", "2400", "--no-grade-autoload", "--auto-lens", "--json"])
        j_arw = json.loads(r_arw.stdout)
        j_dng = json.loads(r_dng.stdout)
        g_arw = j_arw.get("geometry", {})
        g_dng = j_dng.get("geometry", {})
        opt_arw = j_arw.get("optics", {})
        check("D1.3_arw_exact_7030_width_matches_dng",
              g_arw.get("rawprepare_width") == 7030
              and g_arw.get("out_width") == 2400 and g_arw.get("out_height") == 1600
              and g_arw.get("out_width") == g_dng.get("out_width")
              and g_arw.get("out_height") == g_dng.get("out_height"),
              f"arw={g_arw.get('rawprepare_width')}x{g_arw.get('rawprepare_height')} out={g_arw.get('out_width')}x{g_arw.get('out_height')} dng_out={g_dng.get('out_width')}x{g_dng.get('out_height')}")
        check("D1.3_arw_native_subifd_optics_enabled",
              opt_arw.get("source") == "sony_arw_subifd" and opt_arw.get("opcodes_available") is True,
              f"source={opt_arw.get('source')} opcodes_available={opt_arw.get('opcodes_available')} k1={opt_arw.get('k1')} tca=({opt_arw.get('tca_r')},{opt_arw.get('tca_b')})")

        # Cross-format rasterfile (space="upright") compatibility across .ARW and .dng
        up_mask = td / "upright_1200x1799.png"
        r_mk = run_bt(bt_bin, ["render", str(arw_dir / "DSC01401.ARW"), str(td / "mk_tmp.jpg"),
                               "--width", "1200", "--no-grade-autoload", "--ai-mask", "subject",
                               "--ai-mask-out", str(up_mask), "--json"])
        rf_ej = td / "rf_cross.json"
        rf_ej.write_text(json.dumps({"ops": [
            {"op": "rasterfile", "instance": 0, "enabled": True, "params": {"path": str(up_mask), "space": "upright"}},
            {"op": "exposure", "instance": 0, "enabled": True, "params": {"exposure": 0.5},
             "mask": {"raster": {"source": "rasterfile", "instance": 0, "id": 0}}}
        ]}))
        r_rf_arw = run_bt(bt_bin, ["render", str(arw_dir / "DSC01401.ARW"), str(td / "rf_arw.jpg"),
                                   "--width", "1200", "--no-grade-autoload", "--edit-json", str(rf_ej), "--json"])
        r_rf_dng = run_bt(bt_bin, ["render", str(dng_dir / "DSC01401.dng"), str(td / "rf_dng.jpg"),
                                   "--width", "1200", "--no-grade-autoload", "--edit-json", str(rf_ej), "--json"])
        check("D1.3_cross_format_upright_rasterfile_arw_and_dng",
              r_mk.returncode == 0 and r_rf_arw.returncode == 0 and r_rf_dng.returncode == 0,
              f"arw_rc={r_rf_arw.returncode} dng_rc={r_rf_dng.returncode}")

        # =====================================================================
        # SECTION 5 — Defect 3.1: Ansel RAW Denoise Shadow Neutrality + Noise Drop
        # =====================================================================
        print("\n=== Section 5: Defect 3.1 (Ansel Deep-Shadow Neutrality & High-ISO Noise Drop) ===")
        for label, src_path in [
            ("DSC01401_ARW", arw_dir / "DSC01401.ARW"),
            ("DSC01401_DNG", dng_dir / "DSC01401.dng"),
            ("DSC01473_ARW", arw_dir / "DSC01473.ARW"),
        ]:
            base_png = td / f"s31_{label}_base.png"
            dn_png = td / f"s31_{label}_ansel.png"
            rb = run_bt(bt_bin, ["render", str(src_path), str(base_png), "--width", "1200", "--bpp", "16",
                                 "--no-grade-autoload", "--json"])
            rd = run_bt(bt_bin, ["render", str(src_path), str(dn_png), "--width", "1200", "--bpp", "16",
                                 "--no-grade-autoload", "--ai-raw-denoise", "0.8", "--json"])
            mb = shadow_and_hf_metrics(base_png)
            md = shadow_and_hf_metrics(dn_png)
            dbr_lt20 = md["br_lt20"] - mb["br_lt20"]
            dbr_20_40 = md["br_20_40"] - mb["br_20_40"]
            hf_ratio = md["hf"] / max(mb["hf"], 1e-6)
            check(f"D3.1_{label}_shadow_neutral_and_denoised",
                  rb.returncode == 0 and rd.returncode == 0
                  and abs(dbr_lt20) <= 1.5 and abs(dbr_20_40) <= 1.5 and hf_ratio <= 0.80,
                  f"Y<20 d(B-R)={dbr_lt20:+.2f} (base={mb['br_lt20']:+.2f}->ansel={md['br_lt20']:+.2f}) "
                  f"Y20-40 d(B-R)={dbr_20_40:+.2f} hf_ratio={hf_ratio:.3f}")

        # =====================================================================
        # SECTION 6 — Defect 3.x: RealPLKSR 2x rounding, 4x warning & ordering
        # =====================================================================
        print("\n=== Section 6: Defect 3.x (RealPLKSR 2x Rounding, High-ISO 4x Warning & Ordering) ===")
        r_2x = run_bt(bt_bin, ["render", str(arw_dir / "DSC01473.ARW"), str(td / "sr2x_1473.jpg"),
                               "--width", "1200", "--no-grade-autoload", "--ai-upscale", "2", "--json"])
        w2, h2 = jpeg_dimensions(td / "sr2x_1473.jpg")
        check("D3.x_realplksr_2x_exact_2400x1600", r_2x.returncode == 0 and (w2, h2) == (2400, 1600),
              f"got={w2}x{h2} want=2400x1600")

        def has_warn(jobj: dict, code: str) -> bool:
            return any((w.get("code") if isinstance(w, dict) else w) == code for w in jobj.get("warnings", []))

        r_4x_warn = run_bt(bt_bin, ["render", str(arw_dir / "DSC01401.ARW"), str(td / "sr4x_warn.jpg"),
                                    "--width", "400", "--no-grade-autoload", "--ai-upscale", "4", "--json"])
        j_4x_warn = json.loads(r_4x_warn.stdout)
        check("D3.x_high_iso_4x_no_denoise_warns",
              r_4x_warn.returncode == 0
              and has_warn(j_4x_warn, "UPSCALE_HIGH_ISO_NO_DENOISE")
              and "UPSCALE_HIGH_ISO_NO_DENOISE" in r_4x_warn.stderr,
              f"warnings={j_4x_warn.get('warnings')}")

        r_4x_dn = run_bt(bt_bin, ["render", str(arw_dir / "DSC01401.ARW"), str(td / "sr4x_dn.jpg"),
                                  "--width", "400", "--no-grade-autoload",
                                  "--ai-raw-denoise", "0.8", "--ai-upscale", "4", "--json"])
        j_4x_dn = json.loads(r_4x_dn.stdout)
        check("D3.x_high_iso_4x_with_ansel_no_warning",
              r_4x_dn.returncode == 0
              and not has_warn(j_4x_dn, "UPSCALE_HIGH_ISO_NO_DENOISE")
              and j_4x_dn.get("audit", {}).get("nan_count", 1) == 0
              and float(j_4x_dn.get("ai", {}).get("raw_denoise_ms", 0.0)) > 0.0
              and float(j_4x_dn.get("ai", {}).get("upscale_ms", 0.0)) > 0.0,
              f"warnings={j_4x_dn.get('warnings')} raw_dn_ms={j_4x_dn.get('ai', {}).get('raw_denoise_ms', 0):.0f} sr_ms={j_4x_dn.get('ai', {}).get('upscale_ms', 0):.0f}")

        r_4x_low = run_bt(bt_bin, ["render", str(arw_dir / "DSC01081.ARW"), str(td / "sr4x_low.jpg"),
                                   "--width", "400", "--no-grade-autoload", "--ai-upscale", "4", "--json"])
        j_4x_low = json.loads(r_4x_low.stdout)
        check("D3.x_low_iso_4x_no_warning",
              r_4x_low.returncode == 0 and not has_warn(j_4x_low, "UPSCALE_HIGH_ISO_NO_DENOISE"),
              f"warnings={j_4x_low.get('warnings')}")

        # =====================================================================
        # SECTION 7 — Defect 2.4: --ai-mask-out & --ai-mask-overlay honor --width
        # =====================================================================
        print("\n=== Section 7: Defect 2.4 (--ai-mask-out & --ai-mask-overlay Honor --width) ===")
        m_1200_p = td / "d24_1401_1200_mask.png"
        ov_1200_p = td / "d24_1401_1200_ov.jpg"
        r_24a = run_bt(bt_bin, ["render", str(arw_dir / "DSC01401.ARW"), str(td / "d24_1401_1200.jpg"),
                                "--width", "1200", "--no-grade-autoload", "--ai-mask", "subject",
                                "--ai-mask-out", str(m_1200_p), "--ai-mask-overlay", str(ov_1200_p), "--json"])
        mw_a, mh_a, mask_1401_subj = read_png_gray_f32(m_1200_p)
        ow_a, oh_a = jpeg_dimensions(ov_1200_p)
        rw_a, rh_a = jpeg_dimensions(td / "d24_1401_1200.jpg")
        check("D2.4_portrait_width_1200_mask_and_overlay_match_output",
              r_24a.returncode == 0 and (mw_a, mh_a) == (rw_a, rh_a) and (ow_a, oh_a) == (rw_a, rh_a) and rw_a == 1200,
              f"render={rw_a}x{rh_a} mask={mw_a}x{mh_a} overlay={ow_a}x{oh_a}")

        m_600_l = td / "d24_1473_600_mask.png"
        ov_600_l = td / "d24_1473_600_ov.jpg"
        r_24b = run_bt(bt_bin, ["render", str(arw_dir / "DSC01473.ARW"), str(td / "d24_1473_600.jpg"),
                                "--width", "600", "--no-grade-autoload", "--ai-mask", "subject",
                                "--ai-mask-out", str(m_600_l), "--ai-mask-overlay", str(ov_600_l), "--json"])
        mw_b, mh_b, _ = read_png_gray_f32(m_600_l)
        ow_b, oh_b = jpeg_dimensions(ov_600_l)
        rw_b, rh_b = jpeg_dimensions(td / "d24_1473_600.jpg")
        check("D2.4_landscape_width_600_mask_and_overlay_match_output",
              r_24b.returncode == 0 and (mw_b, mh_b) == (rw_b, rh_b) and (ow_b, oh_b) == (rw_b, rh_b) and rw_b == 600,
              f"render={rw_b}x{rh_b} mask={mw_b}x{mh_b} overlay={ow_b}x{oh_b}")

        # =====================================================================
        # SECTION 8 — Defects 2.x, 2.1, 2.2, 2.3: SAM 3.1 + BiRefNet v2 Precision
        # =====================================================================
        print("\n=== Section 8: Defects 2.x, 2.1, 2.2, 2.3 (SAM 3.1 Text/Exemplar/Preset Precision) ===")

        def render_mask(tag: str, raw_name: str, mode: str) -> Tuple[int, int, List[float]]:
            mp = td / f"m_{tag}.png"
            outp = td / f"m_{tag}.jpg"
            r = run_bt(bt_bin, ["render", str(arw_dir / raw_name), str(outp), "--width", "1200",
                                "--no-grade-autoload", "--ai-mask", mode, "--ai-mask-out", str(mp), "--json"])
            assert r.returncode == 0, f"mask {tag} failed: {r.stderr}"
            return read_png_gray_f32(mp)

        # Baselines preserved: 01401_subject (already rendered above), 01081_sky, 01503_face
        top15_subj = zone_stats(mw_a, mh_a, mask_1401_subj, 0.0, 0.0, 1.0, 0.15)
        all_subj = zone_stats(mw_a, mh_a, mask_1401_subj, 0.0, 0.0, 1.0, 1.0)
        check("D2_baseline_01401_subject_zero_brick_leak",
              top15_subj["cov50"] <= 0.1 and all_subj["cov50"] >= 35.0,
              f"cov={all_subj['cov50']:.2f}% top15_leak={top15_subj['cov50']:.3f}%")

        w, h, m_sky = render_mask("01081_sky", "DSC01081.ARW", "sky")
        sky_all = zone_stats(w, h, m_sky, 0.0, 0.0, 1.0, 1.0)
        check("D2_baseline_01081_sky_empty", sky_all["cov50"] <= 0.5, f"cov={sky_all['cov50']:.3f}%")

        w, h, m_face = render_mask("01503_face", "DSC01503.ARW", "text:conductor's face")
        face_all = zone_stats(w, h, m_face, 0.0, 0.0, 1.0, 1.0)
        check("D2_baseline_01503_conductor_face", 0.2 <= face_all["cov50"] <= 2.0, f"cov={face_all['cov50']:.2f}%")

        # 2.x Text & Exemplar
        w, h, m_sm99 = render_mask("01499_sm", "DSC01499.ARW", "text:sheet music")
        sm99_all = zone_stats(w, h, m_sm99, 0.0, 0.0, 1.0, 1.0)
        sm99_top = zone_stats(w, h, m_sm99, 0.0, 0.0, 1.0, 0.45)
        check("D2.x_01499_sheet_music_hits_stand_zero_fp",
              sm99_all["cov50"] >= 0.8 and sm99_all["max"] >= 0.95 and sm99_top["cov50"] <= 0.1,
              f"cov={sm99_all['cov50']:.2f}% max={sm99_all['max']:.3f} upper_fp={sm99_top['cov50']:.3f}%")

        w, h, m_sm03 = render_mask("01503_sm", "DSC01503.ARW", "text:sheet music")
        sm03_all = zone_stats(w, h, m_sm03, 0.0, 0.0, 1.0, 1.0)
        sm03_top = zone_stats(w, h, m_sm03, 0.0, 0.0, 1.0, 0.45)
        check("D2.x_01503_sheet_music_hits_stand_zero_fp",
              sm03_all["cov50"] >= 0.8 and sm03_all["max"] >= 0.95 and sm03_top["cov50"] <= 0.1,
              f"cov={sm03_all['cov50']:.2f}% max={sm03_all['max']:.3f} upper_fp={sm03_top['cov50']:.3f}%")

        w, h, m_rs30 = render_mask("01030_rs", "DSC01030.ARW", "text:red scarves")
        rs30_fg = zone_stats(w, h, m_rs30, 0.0, 0.35, 0.25, 0.80)
        check("D2.x_01030_red_scarves_hits_fg_left_scarf",
              rs30_fg["cov50"] >= 5.0 and rs30_fg["max"] >= 0.95,
              f"fg_left_cov={rs30_fg['cov50']:.2f}% max={rs30_fg['max']:.3f}")

        w, h, m_rs73 = render_mask("01473_rs", "DSC01473.ARW", "text:red scarves")
        rs73_all = zone_stats(w, h, m_rs73, 0.0, 0.0, 1.0, 1.0)
        rs73_folders = zone_stats(w, h, m_rs73, 0.0, 0.56, 1.0, 0.85)
        check("D2.x_01473_red_scarves_hits_scarves_excludes_folders",
              0.15 <= rs73_all["cov50"] <= 1.5 and rs73_folders["cov50"] <= 0.15,
              f"cov={rs73_all['cov50']:.2f}% lower_folder_leak={rs73_folders['cov50']:.3f}%")

        w, h, m_bw = render_mask("01499_bw", "DSC01499.ARW", "text:floodlit brick wall")
        bw_ul = zone_stats(w, h, m_bw, 0.05, 0.05, 0.42, 0.28)
        bw_door = zone_stats(w, h, m_bw, 0.80, 0.08, 0.96, 0.30)
        check("D2.x_01499_brick_wall_floodlit_solid_door_excluded",
              bw_ul["med"] >= 0.70 and bw_door["med"] <= 0.15,
              f"upper_left_med={bw_ul['med']:.3f} door_med={bw_door['med']:.3f}")

        w, h, m_ex = render_mask("01473_ex", "DSC01473.ARW", "exemplar:0.465,0.415,0.490,0.460")
        ex_face = zone_stats(w, h, m_ex, 0.465, 0.415, 0.490, 0.460)
        ex_arch = zone_stats(w, h, m_ex, 0.0, 0.0, 1.0, 0.30)
        ex_shoes = zone_stats(w, h, m_ex, 0.0, 0.75, 1.0, 0.95)
        check("D2.x_01473_exemplar_tight_face_zero_arch_shoe_leak",
              ex_face["max"] >= 0.90 and ex_arch["max"] <= 0.05 and ex_shoes["max"] <= 0.05,
              f"face_max={ex_face['max']:.3f} arch_max={ex_arch['max']:.3f} shoes_max={ex_shoes['max']:.3f}")

        # 2.1 & 2.2 Hair & Clothes (beanie exclusion + stand-leg exclusion + disjointness)
        w, h, m_h73 = render_mask("01473_hair", "DSC01473.ARW", "hair")
        w2, h2, m_c73 = render_mask("01473_clothes", "DSC01473.ARW", "clothes")
        overlap_73 = sum(1 for a, b in zip(m_h73, m_c73) if a > 0.5 and b > 0.5) * 100.0 / len(m_h73)
        c73_all = zone_stats(w2, h2, m_c73, 0.0, 0.0, 1.0, 1.0)
        check("D2.1_D2.2_01473_hair_clothes_beanie_disjoint",
              overlap_73 <= 0.25 and 15.0 <= c73_all["cov50"] <= 35.0,
              f"hair_clothes_overlap={overlap_73:.3f}% clothes_cov={c73_all['cov50']:.2f}%")

        w, h, m_h03 = render_mask("01503_hair", "DSC01503.ARW", "hair")
        w2, h2, m_c03 = render_mask("01503_clothes", "DSC01503.ARW", "clothes")
        overlap_03 = sum(1 for a, b in zip(m_h03, m_c03) if a > 0.5 and b > 0.5) * 100.0 / len(m_h03)
        face_clothes = [m_c03[i] for i in range(len(m_c03)) if m_face[i] > 0.7]
        face_clothes_med = sorted(face_clothes)[len(face_clothes) // 2] if face_clothes else 0.0
        check("D2.1_D2.2_01503_hair_clothes_clean_no_ghost",
              overlap_03 <= 0.25 and face_clothes_med <= 0.05,
              f"overlap={overlap_03:.3f}% clothes_on_face_med={face_clothes_med:.3f}")

        # 2.3 Skin & Hands precision
        w, h, m_sk01 = render_mask("01401_skin", "DSC01401.ARW", "skin")
        sk01_all = zone_stats(w, h, m_sk01, 0.0, 0.0, 1.0, 1.0)
        sk01_collar = zone_stats(w, h, m_sk01, 0.80, 0.56, 0.94, 0.68)
        check("D2.3_01401_skin_no_collar_or_gloves",
              1.0 <= sk01_all["cov50"] <= 3.0 and sk01_collar["med"] <= 0.05,
              f"cov={sk01_all['cov50']:.2f}% right_collar_med={sk01_collar['med']:.3f}")

        w, h, m_sk03 = render_mask("01503_skin", "DSC01503.ARW", "skin")
        sk03_tips = zone_stats(w, h, m_sk03, 0.46, 0.25, 0.62, 0.31)
        sk03_fp = zone_stats(w, h, m_sk03, 0.71, 0.42, 0.79, 0.48)
        check("D2.3_01503_skin_fingertips_covered_dark_fp_gone",
              sk03_tips["cov50"] >= 10.0 and sk03_fp["cov50"] <= 1.0,
              f"fingertips_cov={sk03_tips['cov50']:.2f}% dark_folder_fp={sk03_fp['cov50']:.2f}%")

        w, h, m_hd03 = render_mask("01503_hands", "DSC01503.ARW", "text:conductor's hands")
        hd_brick = zone_stats(w, h, m_hd03, 0.57, 0.25, 0.595, 0.33)
        hd_beanie = zone_stats(w, h, m_hd03, 0.665, 0.25, 0.705, 0.33)
        check("D2.3_01503_hands_clean_guided_edges",
              hd_brick["med"] <= 0.05 and hd_beanie["med"] <= 0.05,
              f"left_brick_med={hd_brick['med']:.3f} right_beanie_med={hd_beanie['med']:.3f}")

    print(f"\n=== V091_STRESS_FIXES_RESULT failures={FAIL_COUNT} skips={SKIP_COUNT} passed={PASS_COUNT} ===")
    return 0 if FAIL_COUNT == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
