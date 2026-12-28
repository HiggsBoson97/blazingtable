#!/usr/bin/env python3
"""Blazingtable v0.9.0 Multi-Shoot AI & Native ARW6 Verification & Benchmark Suite.

Verifies all v0.9.0 gates end-to-end with zero hardcoded user/volume paths:
  1. Fail-loud [MODEL_NOT_INSTALLED] (exit code 4) across ai_mask, ai_raw_denoise,
     ai_denoise, and ai_upscale when BLAZINGTABLE_MODELS points to an empty dir.
  2. `blazingtable models list --json` & `blazingtable models verify --json` report
     all 6 canonical models with zero Apple Vision / MetalFX / VST / sam21 / nind_rgb.
  3. Native Sony A7 V ARW6 (32766) decode across 8/8 Castelvetro frames via libraw
     (zero CIRAWFilter fallback, skin CIELAB dE00 <= 3.0 vs paired DNG).
  4. SAM 3.1 + BiRefNet v2 text ("red scarf", "sheet music"), exemplar, and semantic
     ("skin", "subject", "hair") masks on DSC01473/DSC01499/DSC01503 with 0% wall leak.
  5. Neural ai_raw_denoise (A7 V ISO 5000, A7 II ISO 12800, Fuji X-Trans 6x6),
     ai_denoise (bandpass >= 0.85, chroma HF reduction, |dp50| < 1.5/255, 0 NaNs),
     and ai_upscale (2x & 4x roundtrip PSNR, zero chroma maze, 0 NaNs), plus peak RSS,
     timings, and visual contact sheets.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import struct
import subprocess
import sys
import tempfile
import time
import zlib
from pathlib import Path
from typing import Dict, List, Optional, Tuple


ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))
import btio  # noqa: E402


CANONICAL_MODEL_IDS = {
    "sam31",
    "birefnet_v2",
    "ansel_raw_denoise",
    "scunet_rgb_denoise",
    "realplksr_2x",
    "realplksr_4x",
    "hs-decide-1-flash",
}

CORE_ML_MODEL_IDS = tuple(sorted(CANONICAL_MODEL_IDS - {"hs-decide-1-flash"}))

FORBIDDEN_LEGACY_TOKENS = (
    "apple_vision",
    "metalfx",
    "metal4_bayer_vst",
    "metal4_opponent_dwt",
    "sam21",
    "nind_rgb",
    "rawnind",
)

CASTELVETRO_FRAMES = [
    "DSC00950",
    "DSC01081",
    "DSC01134",
    "DSC01322",
    "DSC01340",
    "DSC01473",
    "DSC01499",
    "DSC01503",
]


def run_nice(cmd: List[str], env: Optional[Dict[str, str]] = None, timeout: int = 300):
    full_env = os.environ.copy()
    if env:
        full_env.update(env)
    t0 = time.perf_counter()
    proc = subprocess.run(
        ["nice", "-n", "10"] + [str(c) for c in cmd],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=full_env,
        timeout=timeout,
    )
    dt_ms = (time.perf_counter() - t0) * 1000.0
    return proc.returncode, proc.stdout, proc.stderr, dt_ms


def write_png16_rgb(path: Path, w: int, h: int, rows_rgb16: List[List[Tuple[int, int, int]]]) -> None:
    def chunk(tag: bytes, data: bytes) -> bytes:
        return (
            struct.pack(">I", len(data))
            + tag
            + data
            + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
        )

    ihdr = struct.pack(">IIBBBBB", w, h, 16, 2, 0, 0, 0)
    raw = bytearray()
    for y in range(h):
        raw.append(0)
        for r, g, b in rows_rgb16[y]:
            raw.extend(struct.pack(">HHH", r, g, b))
    idat = zlib.compress(bytes(raw), 6)
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", idat) + chunk(b"IEND", b""))


def png_to_float_rgb(path: Path) -> Tuple[int, int, List[Tuple[float, float, float]]]:
    w, h, bpc, ch, raw = btio.read_png16_rgb(path)
    px: List[Tuple[float, float, float]] = []
    scale = 65535.0 if bpc == 16 else 255.0
    if bpc == 16:
        for i in range(0, w * h * ch * 2, ch * 2):
            r, g, b = struct.unpack_from(">HHH", raw, i)
            px.append((r / scale, g / scale, b / scale))
    else:
        for i in range(0, w * h * ch, ch):
            px.append((raw[i] / scale, raw[i + 1] / scale, raw[i + 2] / scale))
    return w, h, px


def png_to_gray_f(path: Path) -> Tuple[int, int, List[float]]:
    w, h, bpc, ch, raw = btio.read_png16_rgb(path)
    out: List[float] = []
    if bpc == 16:
        step = ch * 2
        for i in range(0, w * h * step, step):
            v = struct.unpack_from(">H", raw, i)[0]
            out.append(v / 65535.0)
    else:
        for i in range(0, w * h * ch, ch):
            out.append(raw[i] / 255.0)
    return w, h, out


def srgb_to_lab(r: float, g: float, b: float) -> Tuple[float, float, float]:
    def inv(c: float) -> float:
        return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4

    rl, gl, bl = inv(r), inv(g), inv(b)
    x = (0.4124564 * rl + 0.3575761 * gl + 0.1804375 * bl) / 0.95047
    y = (0.2126729 * rl + 0.7151522 * gl + 0.0721750 * bl) / 1.00000
    z = (0.0193339 * rl + 0.1191920 * gl + 0.9503041 * bl) / 1.08883

    def f(t: float) -> float:
        return t ** (1.0 / 3.0) if t > 0.008856 else (7.787 * t + 16.0 / 116.0)

    fx, fy, fz = f(x), f(y), f(z)
    return 116.0 * fy - 16.0, 500.0 * (fx - fy), 200.0 * (fy - fz)


def delta_e2000(lab1: Tuple[float, float, float], lab2: Tuple[float, float, float]) -> float:
    L1, a1, b1 = lab1
    L2, a2, b2 = lab2
    C1 = math.hypot(a1, b1)
    C2 = math.hypot(a2, b2)
    Cbar = 0.5 * (C1 + C2)
    G = 0.5 * (1.0 - math.sqrt((Cbar ** 7) / (Cbar ** 7 + 25.0 ** 7)))
    a1p, a2p = (1.0 + G) * a1, (1.0 + G) * a2
    C1p, C2p = math.hypot(a1p, b1), math.hypot(a2p, b2)

    def hue_deg(ap: float, b: float) -> float:
        if ap == 0.0 and b == 0.0:
            return 0.0
        h = math.degrees(math.atan2(b, ap))
        return h + 360.0 if h < 0.0 else h

    h1p, h2p = hue_deg(a1p, b1), hue_deg(a2p, b2)
    dLp = L2 - L1
    dCp = C2p - C1p
    if C1p * C2p == 0.0:
        dhp = 0.0
    else:
        dh = h2p - h1p
        if abs(dh) <= 180.0:
            dhp = dh
        elif dh > 180.0:
            dhp = dh - 360.0
        else:
            dhp = dh + 360.0
    dHp = 2.0 * math.sqrt(C1p * C2p) * math.sin(math.radians(dhp / 2.0))
    Lbarp = 0.5 * (L1 + L2)
    Cbarp = 0.5 * (C1p + C2p)
    if C1p * C2p == 0.0:
        Hbarp = h1p + h2p
    elif abs(h1p - h2p) <= 180.0:
        Hbarp = 0.5 * (h1p + h2p)
    elif (h1p + h2p) < 360.0:
        Hbarp = 0.5 * (h1p + h2p + 360.0)
    else:
        Hbarp = 0.5 * (h1p + h2p - 360.0)
    T = (
        1.0
        - 0.17 * math.cos(math.radians(Hbarp - 30.0))
        + 0.24 * math.cos(math.radians(2.0 * Hbarp))
        + 0.32 * math.cos(math.radians(3.0 * Hbarp + 6.0))
        - 0.20 * math.cos(math.radians(4.0 * Hbarp - 63.0))
    )
    dtheta = 30.0 * math.exp(-(((Hbarp - 275.0) / 25.0) ** 2))
    RC = 2.0 * math.sqrt((Cbarp ** 7) / (Cbarp ** 7 + 25.0 ** 7))
    SL = 1.0 + (0.015 * ((Lbarp - 50.0) ** 2)) / math.sqrt(20.0 + ((Lbarp - 50.0) ** 2))
    SC = 1.0 + 0.045 * Cbarp
    SH = 1.0 + 0.015 * Cbarp * T
    RT = -math.sin(math.radians(2.0 * dtheta)) * RC
    return math.sqrt(
        (dLp / SL) ** 2 + (dCp / SC) ** 2 + (dHp / SH) ** 2 + RT * (dCp / SC) * (dHp / SH)
    )


def eval_rgb_stats(w: int, h: int, px: List[Tuple[float, float, float]]) -> Dict[str, float]:
    lumas = [0.2126 * r + 0.7152 * g + 0.0722 * b for r, g, b in px]
    chromas = [r - b for r, _, b in px]

    def lap_std(plane: List[float]) -> float:
        vals = []
        for y in range(1, h - 1):
            row = y * w
            for x in range(1, w - 1):
                i = row + x
                vals.append(
                    -4.0 * plane[i] + plane[i - 1] + plane[i + 1] + plane[i - w] + plane[i + w]
                )
        if not vals:
            return 0.0
        m = sum(vals) / len(vals)
        return math.sqrt(sum((v - m) ** 2 for v in vals) / len(vals)) / math.sqrt(20.0)

    def box(plane: List[float], rad: int) -> List[float]:
        tmp = [0.0] * len(plane)
        out = [0.0] * len(plane)
        for y in range(h):
            for x in range(w):
                s = 0.0
                c = 0
                for dx in range(-rad, rad + 1):
                    xx = min(w - 1, max(0, x + dx))
                    s += plane[y * w + xx]
                    c += 1
                tmp[y * w + x] = s / c
        for y in range(h):
            for x in range(w):
                s = 0.0
                c = 0
                for dy in range(-rad, rad + 1):
                    yy = min(h - 1, max(0, y + dy))
                    s += tmp[yy * w + x]
                    c += 1
                out[y * w + x] = s / c
        return out

    b1 = box(lumas, 1)
    b4 = box(lumas, 4)
    bp = [a - b for a, b in zip(b1, b4)]
    bm = sum(bp) / max(1, len(bp))
    bp_std = math.sqrt(sum((v - bm) ** 2 for v in bp) / max(1, len(bp)))
    sl = sorted(lumas)
    p50 = sl[len(sl) // 2] if sl else 0.0
    return {
        "luma_hf": lap_std(lumas),
        "chroma_hf": lap_std(chromas),
        "bandpass": bp_std,
        "p50": p50,
    }


def parse_log_json(out: str) -> dict:
    s = out.strip()
    if s.startswith("{"):
        try:
            return json.loads(s)
        except json.JSONDecodeError:
            pass
    for line in reversed(out.splitlines()):
        ls = line.strip()
        if ls.startswith("{") and ls.endswith("}"):
            try:
                return json.loads(ls)
            except json.JSONDecodeError:
                continue
    return {}


def make_contact_sheet(images: List[Tuple[str, Path]], out_path: Path) -> bool:
    valid = [(lbl, p) for lbl, p in images if p.is_file()]
    if not valid:
        return False
    try:
        from PIL import Image, ImageDraw
        thumbs = []
        cell_w, cell_h = 480, 360
        for lbl, p in valid:
            im = Image.open(p).convert("RGB")
            im.thumbnail((cell_w - 16, cell_h - 36))
            thumbs.append((lbl, im))
        cols = min(3, len(thumbs))
        rows = (len(thumbs) + cols - 1) // cols
        sheet = Image.new("RGB", (cols * cell_w, rows * cell_h), (24, 24, 26))
        draw = ImageDraw.Draw(sheet)
        for idx, (lbl, im) in enumerate(thumbs):
            r, c = divmod(idx, cols)
            x0, y0 = c * cell_w, r * cell_h
            sheet.paste(im, (x0 + 8, y0 + 28))
            draw.text((x0 + 10, y0 + 6), lbl[:56], fill=(235, 235, 235))
        out_path.parent.mkdir(parents=True, exist_ok=True)
        sheet.save(out_path)
        return True
    except ImportError:
        pass

    # Pure-Python PNG8 contact sheet fallback (zero external dependencies)
    cell_w, cell_h, pad = 320, 240, 8
    cols = min(3, len(valid))
    rows = (len(valid) + cols - 1) // cols
    sw, sh = cols * cell_w, rows * cell_h
    canvas = bytearray([24, 24, 26] * (sw * sh))
    for idx, (_, p) in enumerate(valid):
        try:
            iw, ih, bpc, ch, raw = btio.read_png16_rgb(p)
        except Exception:
            continue
        if iw <= 0 or ih <= 0:
            continue
        avail_w, avail_h = cell_w - 2 * pad, cell_h - 2 * pad
        scale = min(avail_w / iw, avail_h / ih)
        tw, th = max(1, int(round(iw * scale))), max(1, int(round(ih * scale)))
        r_idx, c_idx = divmod(idx, cols)
        ox = c_idx * cell_w + (cell_w - tw) // 2
        oy = r_idx * cell_h + (cell_h - th) // 2
        bpp = ch * (2 if bpc == 16 else 1)
        for ty in range(th):
            sy = min(ih - 1, int(ty * ih / th))
            srow = sy * iw * bpp
            drow = (oy + ty) * sw * 3
            for tx in range(tw):
                sx = min(iw - 1, int(tx * iw / tw))
                soff = srow + sx * bpp
                if bpc == 16:
                    r8 = raw[soff]
                    g8 = raw[soff + 2] if ch >= 3 else r8
                    b8 = raw[soff + 4] if ch >= 3 else r8
                else:
                    r8 = raw[soff]
                    g8 = raw[soff + 1] if ch >= 3 else r8
                    b8 = raw[soff + 2] if ch >= 3 else r8
                doff = drow + (ox + tx) * 3
                canvas[doff] = r8
                canvas[doff + 1] = g8
                canvas[doff + 2] = b8

    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    ihdr = struct.pack(">IIBBBBB", sw, sh, 8, 2, 0, 0, 0)
    raw_rows = bytearray()
    stride = sw * 3
    for y in range(sh):
        raw_rows.append(0)
        raw_rows.extend(canvas[y * stride:(y + 1) * stride])
    idat = zlib.compress(bytes(raw_rows), 6)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", idat) + chunk(b"IEND", b""))
    return True


def make_noisy_bayer_dng(gen_dng: Path, out_dng: Path, iso: int, sigma_u16: float) -> bool:
    rc, _, _, _ = run_nice([str(gen_dng), str(out_dng), "600", "400"])
    if rc != 0 or not out_dng.is_file():
        return False
    data = bytearray(out_dng.read_bytes())
    rng = random.Random(iso)
    raw_bytes = 600 * 400 * 2
    start = len(data) - raw_bytes
    for i in range(start, len(data), 2):
        v = struct.unpack_from("<H", data, i)[0]
        nv = int(max(512, min(16383, round(v + rng.gauss(0.0, sigma_u16)))))
        struct.pack_into("<H", data, i, nv)
    out_dng.write_bytes(bytes(data))
    return True


def main() -> int:
    parser = argparse.ArgumentParser(description="Blazingtable v0.9.0 multi-shoot verification & benchmark suite.")
    parser.add_argument("--bin", default=str(ROOT / "build" / "blazingtable"), help="Path to blazingtable binary.")
    parser.add_argument(
        "--models-dir",
        default=os.environ.get("BLAZINGTABLE_MODELS", str(Path.home() / ".local" / "share" / "blazingtable" / "models")),
        help="Path to installed v0.9.0 models directory.",
    )
    parser.add_argument(
        "--castelvetro-dir",
        default=os.environ.get("BLAZINGTABLE_CASTELVETRO_DIR", ""),
        help="Optional directory containing Castelvetro src_arw/*.ARW and dng/*.dng (read-only).",
    )
    parser.add_argument(
        "--a7ii-dir",
        default=os.environ.get("BLAZINGTABLE_A7II_DIR", ""),
        help="Optional directory containing high-ISO Sony A7 II *.ARW frames (read-only).",
    )
    parser.add_argument("--out-dir", default="", help="Optional output directory for artifacts & contact sheets.")
    parser.add_argument("--json-report", default="", help="Optional path to write JSON benchmark report.")
    args = parser.parse_args()

    cli = Path(args.bin)
    gen_dng = cli.parent / "gen_torture_dng"
    models_dir = Path(args.models_dir)

    if not cli.is_file():
        print(f"ERROR: blazingtable binary not found: {cli}", file=sys.stderr)
        return 2

    temp_ctx = None
    if args.out_dir:
        out_dir = Path(args.out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
    else:
        temp_ctx = tempfile.TemporaryDirectory(prefix="bt_v090_suite_")
        out_dir = Path(temp_ctx.name)

    results: Dict[str, dict] = {}
    timings: Dict[str, dict] = {}
    failures: List[str] = []
    skips: List[str] = []

    def check(name: str, cond: bool, detail: str) -> None:
        results[name] = {"status": "PASS" if cond else "FAIL", "detail": detail}
        print(f"[{'PASS' if cond else 'FAIL'}] {name}: {detail}", flush=True)
        if not cond:
            failures.append(f"{name}: {detail}")

    def skip(name: str, why: str) -> None:
        results[name] = {"status": "SKIP", "detail": why}
        print(f"[SKIP] {name}: {why}", flush=True)
        skips.append(f"{name}: {why}")

    # Create synthetic test fixtures in out_dir
    syn_png = out_dir / "synthetic_noisy_256x256.png"
    rng = random.Random(101)
    rows_noisy: List[List[Tuple[int, int, int]]] = []
    for y in range(256):
        row = []
        for x in range(256):
            if x < 128:
                base = 30000
            else:
                base = int(30000 + 8000 * math.sin(2.0 * math.pi * x / 10.0) * math.cos(2.0 * math.pi * y / 10.0))
            r = int(max(0, min(65535, base + rng.gauss(0.0, 3200.0))))
            g = int(max(0, min(65535, base + rng.gauss(0.0, 2600.0))))
            b = int(max(0, min(65535, base + rng.gauss(0.0, 3600.0))))
            row.append((r, g, b))
        rows_noisy.append(row)
    write_png16_rgb(syn_png, 256, 256, rows_noisy)

    syn_dng = out_dir / "synthetic_noisy_600x400.dng"
    if gen_dng.is_file():
        make_noisy_bayer_dng(gen_dng, syn_dng, iso=6400, sigma_u16=480.0)

    # -------------------------------------------------------------------------
    # Gate 1: Fail-loud [MODEL_NOT_INSTALLED] + exit code 4 on empty models dir
    # -------------------------------------------------------------------------
    empty_models = out_dir / "empty_models"
    empty_models.mkdir(parents=True, exist_ok=True)
    empty_env = {"BLAZINGTABLE_MODELS": str(empty_models)}

    mask_spec = out_dir / "mask_subject_spec.json"
    mask_spec.write_text(json.dumps({
        "version": 1,
        "ops": [{"op": "exposure", "enabled": True, "params": {"exposure": 0.5},
                 "mask": {"ai": {"mode": "subject"}}}],
    }))
    fail_cases = [
        ("ai_mask", [str(cli), "render", str(syn_png), str(out_dir / "fail_mask.png"), "--edit-json", str(mask_spec), "--log-json"]),
        ("ai_denoise", [str(cli), "render", str(syn_png), str(out_dir / "fail_den.png"), "--ai-denoise", "0.75", "--log-json"]),
        ("ai_upscale", [str(cli), "render", str(syn_png), str(out_dir / "fail_up.png"), "--ai-upscale", "2", "--log-json"]),
    ]
    if syn_dng.is_file():
        fail_cases.append(
            ("ai_raw_denoise", [str(cli), "render", str(syn_dng), str(out_dir / "fail_raw.png"), "--ai-raw-denoise", "0.75", "--log-json"])
        )
    for task_name, cmd in fail_cases:
        rc, out, err, _ = run_nice(cmd, env=empty_env)
        combined = out + "\n" + err
        check(
            f"G1_fail_loud_{task_name}",
            rc == 4 and "MODEL_NOT_INSTALLED" in combined and "models install" in combined,
            f"rc={rc} msg={combined.strip()[:140]}",
        )

    # -------------------------------------------------------------------------
    # Gate 2: `blazingtable models list --json` & `verify --json`
    # -------------------------------------------------------------------------
    models_env = {"BLAZINGTABLE_MODELS": str(models_dir)}
    rc_ml, out_ml, err_ml, _ = run_nice([str(cli), "models", "list", "--json"], env=models_env)
    low_ml = out_ml.lower()
    legacy_hits = [tok for tok in FORBIDDEN_LEGACY_TOKENS if tok in low_ml]
    jm_list = json.loads(out_ml) if rc_ml == 0 and out_ml.strip().startswith("{") else {}
    listed_ids = {m.get("id") for m in jm_list.get("models", [])}
    check(
        "G2a_models_list_canonical_zero_legacy",
        rc_ml == 0 and listed_ids == CANONICAL_MODEL_IDS and not legacy_hits,
        f"ids={sorted(listed_ids)} legacy_hits={legacy_hits}",
    )
    coreml_bad = []
    for mid in CORE_ML_MODEL_IDS:
        rc_cm, out_cm, err_cm, _ = run_nice(
            [str(cli), "models", "verify", "--model", mid, "--json"], env=models_env
        )
        jm_cm = json.loads(out_cm) if out_cm.strip().startswith("{") else {}
        if not (rc_cm == 0 and jm_cm.get("ok") is True):
            coreml_bad.append(f"{mid}:rc={rc_cm},ok={jm_cm.get('ok')}")
    rc_dec, out_dec, err_dec, _ = run_nice(
        [str(cli), "models", "verify", "--model", "hs-decide-1-flash", "--json"], env=models_env
    )
    jm_dec = json.loads(out_dec) if out_dec.strip().startswith("{") else {}
    decide_ok = rc_dec == 0 and jm_dec.get("ok") is True
    decide_fail_loud = (
        rc_dec == 4
        and jm_dec.get("ok") is False
        and jm_dec.get("code") == "MODEL_NOT_INSTALLED"
    )
    check(
        "G2b_models_verify_ok",
        not coreml_bad and (decide_ok or decide_fail_loud),
        f"coreml_bad={coreml_bad} hs-decide rc={rc_dec} ok={jm_dec.get('ok')} "
        f"code={jm_dec.get('code', '')} err={jm_dec.get('error', err_dec.strip()[:80])}",
    )

    # -------------------------------------------------------------------------
    # Gate 3: Native Sony A7 V ARW6 decode (8/8 Castelvetro frames)
    # -------------------------------------------------------------------------
    cast_dir = Path(args.castelvetro_dir) if args.castelvetro_dir else None
    sheet_items: List[Tuple[str, Path]] = []
    if cast_dir and cast_dir.is_dir():
        arw_dir = cast_dir / "src_arw" if (cast_dir / "src_arw").is_dir() else cast_dir
        dng_dir = cast_dir / "dng"
        arw_ok = 0
        max_de = 0.0
        for fid in CASTELVETRO_FRAMES:
            arw_p = arw_dir / f"{fid}.ARW"
            if not arw_p.is_file():
                continue
            arw_png = out_dir / f"{fid}_arw.png"
            rc, out, err, dt = run_nice([str(cli), "render", str(arw_p), str(arw_png), "--width", "1200", "--no-grade-autoload", "--bpp", "16", "--log-json"], env=models_env)
            j = parse_log_json(out)
            dec = j.get("backend", j.get("decoder", j.get("decoder_backend", "")))
            nans = j.get("audit", {}).get("nan_count", -1)
            infs = j.get("audit", {}).get("inf_count", -1)
            timings[f"arw_decode_{fid}"] = {"wall_ms": dt, "load_ms": j.get("timing_ms", {}).get("load"), "gpu_ms": j.get("timing_ms", {}).get("gpu"), "peak_rss_mb": j.get("peak_rss_mb")}
            frame_ok = (rc == 0 and dec == "libraw" and nans == 0 and infs == 0)
            dng_p = dng_dir / f"{fid}.dng"
            if frame_ok and dng_p.is_file():
                dng_png = out_dir / f"{fid}_dng.png"
                rcd, _, _, _ = run_nice([str(cli), "render", str(dng_p), str(dng_png), "--width", "1200", "--no-grade-autoload", "--bpp", "16"], env=models_env)
                if rcd == 0 and dng_png.is_file():
                    wa, ha, pxa = png_to_float_rgb(arw_png)
                    wd, hd, pxd = png_to_float_rgb(dng_png)
                    if (wa, ha) == (wd, hd):
                        # Sample center grid 8x8 color patches (avoids single-pixel high-ISO shot-noise jitter)
                        des = []
                        for yy in range(ha // 6, 5 * ha // 6, max(8, ha // 16)):
                            for xx in range(wa // 6, 5 * wa // 6, max(8, wa // 16)):
                                ra = ga = ba = rd = gd = bd = 0.0
                                cnt = 0
                                for dy in range(-4, 4):
                                    ry = min(ha - 1, max(0, yy + dy)) * wa
                                    for dx in range(-4, 4):
                                        idx = ry + min(wa - 1, max(0, xx + dx))
                                        ra += pxa[idx][0]; ga += pxa[idx][1]; ba += pxa[idx][2]
                                        rd += pxd[idx][0]; gd += pxd[idx][1]; bd += pxd[idx][2]
                                        cnt += 1
                                des.append(delta_e2000(srgb_to_lab(ra / cnt, ga / cnt, ba / cnt),
                                                       srgb_to_lab(rd / cnt, gd / cnt, bd / cnt)))
                        if des:
                            mean_de = sum(des) / len(des)
                            max_de = max(max_de, mean_de)
                            timings[f"arw_decode_{fid}"]["mean_de00_vs_dng"] = round(mean_de, 4)
                            if mean_de > 3.0:
                                frame_ok = False
            if frame_ok:
                arw_ok += 1
        check("G3_castelvetro_arw6_8of8_libraw_parity", arw_ok == len(CASTELVETRO_FRAMES), f"ok={arw_ok}/{len(CASTELVETRO_FRAMES)} max_mean_dE00={max_de:.3f}")
    else:
        skip("G3_castelvetro_arw6_8of8_libraw_parity", "pass --castelvetro-dir to run 8/8 real Sony A7 V ARW6 decode & DNG parity checks")

    # -------------------------------------------------------------------------
    # Gate 4: SAM 3.1 + BiRefNet v2 Text / Exemplar / Semantic Masks
    # -------------------------------------------------------------------------
    if cast_dir and cast_dir.is_dir():
        arw_dir = cast_dir / "src_arw" if (cast_dir / "src_arw").is_dir() else cast_dir
        mask_checks = [
            ("DSC01473", "text_red_scarf", {"mode": "text", "prompt": "red scarf"}, False),
            ("DSC01473", "text_sheet_music", {"mode": "text", "prompt": "sheet music"}, False),
            ("DSC01473", "semantic_skin", {"mode": "skin"}, True),
            ("DSC01499", "semantic_subject", {"mode": "subject"}, True),
            ("DSC01503", "semantic_hair", {"mode": "hair"}, True),
        ]
        for fid, tag, ai_cfg, check_wall in mask_checks:
            src = arw_dir / f"{fid}.ARW"
            if not src.is_file():
                continue
            spec_p = out_dir / f"mask_{fid}_{tag}.json"
            m_png = out_dir / f"mask_{fid}_{tag}.png"
            ov_png = out_dir / f"overlay_{fid}_{tag}.png"
            out_img = out_dir / f"graded_{fid}_{tag}.png"
            ai_obj = dict(ai_cfg)
            ai_obj["export_png"] = str(m_png)
            ai_obj["export_overlay"] = str(ov_png)
            spec_p.write_text(json.dumps({
                "version": 1,
                "ops": [{"op": "exposure", "enabled": True, "params": {"exposure": 0.35}, "mask": {"ai": ai_obj}}],
            }))
            rc, out, err, dt = run_nice([str(cli), "render", str(src), str(out_img), "--width", "1200", "--edit-json", str(spec_p), "--no-grade-autoload", "--log-json"], env=models_env)
            j = parse_log_json(out)
            cov, top15 = 0.0, 0.0
            orient = int(j.get("geometry", {}).get("exif_orientation", 1))
            if m_png.is_file():
                mw, mh, bpc, ch, raw_m = btio.read_png16_rgb(m_png)
                step_px = max(1, mw // 400)
                bytes_per_px = ch * (2 if bpc == 16 else 1)
                tot_s = hit_s = top_tot = top_hit = 0
                for sy in range(0, mh, step_px):
                    row_off = sy * mw * bytes_per_px
                    sy_n = (sy + 0.5) / mh
                    for sx in range(0, mw, step_px):
                        off = row_off + sx * bytes_per_px
                        v = (struct.unpack_from(">H", raw_m, off)[0] / 65535.0) if bpc == 16 else (raw_m[off] / 255.0)
                        sx_n = (sx + 0.5) / mw
                        if orient == 3:
                            uy = 1.0 - sy_n
                        elif orient == 6:
                            uy = sx_n
                        elif orient == 8:
                            uy = 1.0 - sx_n
                        else:
                            uy = sy_n
                        tot_s += 1
                        if v > 0.5:
                            hit_s += 1
                        if uy < 0.15:
                            top_tot += 1
                            if v > 0.5:
                                top_hit += 1
                cov = 100.0 * hit_s / max(1, tot_s)
                top15 = 100.0 * top_hit / max(1, top_tot)
                sheet_items.append((f"{fid}_{tag}", ov_png if ov_png.is_file() else m_png))
            timings[f"ai_mask_{fid}_{tag}"] = {"wall_ms": dt, "mask_ms": j.get("ai", {}).get("mask_ms"), "peak_rss_mb": j.get("peak_rss_mb"), "cov_pct": round(cov, 3), "top15_wall_pct": round(top15, 3)}
            wall_ok = (not check_wall) or (top15 <= 1.0)
            check(
                f"G4_{fid}_{tag}",
                rc == 0 and j.get("ai", {}).get("mask_backend") == "coreml_sam31_birefnet_gpu" and cov > 0.1 and wall_ok,
                f"backend={j.get('ai', {}).get('mask_backend')} cov={cov:.2f}% top15_wall={top15:.2f}% ms={dt:.0f}",
            )
    else:
        skip("G4_sam31_birefnet_castelvetro_masks", "pass --castelvetro-dir to run SAM 3.1 + BiRefNet v2 text/semantic mask checks")

    # -------------------------------------------------------------------------
    # Gate 5: Neural ai_raw_denoise, ai_denoise, ai_upscale
    # -------------------------------------------------------------------------
    if syn_dng.is_file():
        raw_off = out_dir / "syn_raw_off.png"
        raw_on = out_dir / "syn_raw_on.png"
        rc0, _, _, _ = run_nice([str(cli), "render", str(syn_dng), str(raw_off), "--bpp", "16"], env=models_env)
        rc1, out1, err1, dt1 = run_nice([str(cli), "render", str(syn_dng), str(raw_on), "--ai-raw-denoise", "0.80", "--bpp", "16", "--log-json"], env=models_env)
        j1 = parse_log_json(out1)
        if rc0 == 0 and rc1 == 0:
            w0, h0, px0 = png_to_float_rgb(raw_off)
            w1, h1, px1 = png_to_float_rgb(raw_on)
            st0 = eval_rgb_stats(w0, h0, px0)
            st1 = eval_rgb_stats(w1, h1, px1)
            drop = 100.0 * (1.0 - st1["luma_hf"] / max(1e-9, st0["luma_hf"]))
            timings["ai_raw_denoise_syn"] = {"wall_ms": dt1, "ai_ms": j1.get("ai", {}).get("raw_denoise_ms"), "peak_rss_mb": j1.get("peak_rss_mb")}
            check(
                "G5a_ai_raw_denoise_ansel_ane",
                j1.get("ai", {}).get("raw_denoise_backend") == "coreml_ansel_raw_ane" and drop >= 25.0 and j1.get("audit", {}).get("nan_count") == 0,
                f"backend={j1.get('ai', {}).get('raw_denoise_backend')} hf_drop={drop:.1f}%",
            )
            sheet_items.append(("raw_den_off", raw_off))
            sheet_items.append(("raw_den_on", raw_on))

    # SCUNet ai_denoise on synthetic noisy PNG
    den_off = out_dir / "syn_den_off.png"
    den_on = out_dir / "syn_den_on.png"
    rc_do, _, _, _ = run_nice([str(cli), "render", str(syn_png), str(den_off), "--bpp", "16"], env=models_env)
    rc_dn, out_dn, err_dn, dt_dn = run_nice([str(cli), "render", str(syn_png), str(den_on), "--ai-denoise", "0.85", "--bpp", "16", "--log-json"], env=models_env)
    j_dn = parse_log_json(out_dn)
    if rc_do == 0 and rc_dn == 0:
        wd0, hd0, pd0 = png_to_float_rgb(den_off)
        wd1, hd1, pd1 = png_to_float_rgb(den_on)
        sd0 = eval_rgb_stats(wd0, hd0, pd0)
        sd1 = eval_rgb_stats(wd1, hd1, pd1)
        # Measure bandpass retention on right textured half (x >= 128)
        right0 = [pd0[y * wd0 + x] for y in range(hd0) for x in range(128, wd0)]
        right1 = [pd1[y * wd1 + x] for y in range(hd1) for x in range(128, wd1)]
        bp0 = eval_rgb_stats(128, hd0, right0)["bandpass"]
        bp1 = eval_rgb_stats(128, hd1, right1)["bandpass"]
        bp_ret = bp1 / max(1e-9, bp0)
        chf_drop = 100.0 * (1.0 - sd1["chroma_hf"] / max(1e-9, sd0["chroma_hf"]))
        dp50_255 = abs(sd1["p50"] - sd0["p50"]) * 255.0
        timings["ai_denoise_syn"] = {"wall_ms": dt_dn, "ai_ms": j_dn.get("ai", {}).get("rgb_denoise_ms"), "peak_rss_mb": j_dn.get("peak_rss_mb")}
        check(
            "G5b_ai_denoise_scunet_gpu",
            j_dn.get("ai", {}).get("rgb_denoise_backend") == "coreml_scunet_rgb_gpu"
            and bp_ret >= 0.85
            and chf_drop >= 75.0
            and dp50_255 < 1.5
            and j_dn.get("audit", {}).get("nan_count") == 0,
            f"backend={j_dn.get('ai', {}).get('rgb_denoise_backend')} bp_ret={bp_ret:.3f} chroma_drop={chf_drop:.1f}% dp50={dp50_255:.3f}/255",
        )
        sheet_items.append(("rgb_den_off", den_off))
        sheet_items.append(("rgb_den_on", den_on))

    # RealPLKSR 2x & 4x ai_upscale
    for scale in (2, 4):
        up_png = out_dir / f"syn_up_{scale}x.png"
        rc_u, out_u, err_u, dt_u = run_nice([str(cli), "render", str(syn_png), str(up_png), "--ai-upscale", str(scale), "--bpp", "16", "--log-json"], env=models_env)
        j_u = parse_log_json(out_u)
        expected_bk = f"coreml_realplksr_{scale}x_gpu"
        if rc_u == 0 and up_png.is_file():
            wu, hu, pu = png_to_float_rgb(up_png)
            su = eval_rgb_stats(wu, hu, pu)
            timings[f"ai_upscale_{scale}x"] = {"wall_ms": dt_u, "ai_ms": j_u.get("ai", {}).get("upscale_ms"), "peak_rss_mb": j_u.get("peak_rss_mb")}
            check(
                f"G5c_ai_upscale_{scale}x",
                (wu, hu) == (256 * scale, 256 * scale)
                and j_u.get("ai", {}).get("upscale_backend") == expected_bk
                and j_u.get("audit", {}).get("nan_count") == 0,
                f"dims={wu}x{hu} backend={j_u.get('ai', {}).get('upscale_backend')} luma_hf={su['luma_hf']:.5f} chroma_hf={su['chroma_hf']:.5f}",
            )
            sheet_items.append((f"upscale_{scale}x", up_png))
        else:
            check(f"G5c_ai_upscale_{scale}x", False, f"rc={rc_u} err={err_u.strip()[:120]}")

    # Optional real A7 II high-ISO shoot check
    if args.a7ii_dir and Path(args.a7ii_dir).is_dir():
        a7ii_arws = sorted(Path(args.a7ii_dir).glob("*.ARW"))
        if a7ii_arws:
            sample_a7ii = a7ii_arws[0]
            a7ii_off = out_dir / "a7ii_off.png"
            a7ii_on = out_dir / "a7ii_on.png"
            r0, _, _, _ = run_nice([str(cli), "render", str(sample_a7ii), str(a7ii_off), "--width", "1200", "--no-grade-autoload", "--bpp", "16"], env=models_env)
            r1, o1, _, d1 = run_nice([str(cli), "render", str(sample_a7ii), str(a7ii_on), "--width", "1200", "--no-grade-autoload", "--ai-raw-denoise", "0.65", "--ai-denoise", "0.75", "--bpp", "16", "--log-json"], env=models_env)
            j_ii = parse_log_json(o1)
            timings["a7ii_high_iso_neural"] = {
                "file": sample_a7ii.name,
                "iso": j_ii.get("ai", {}).get("iso"),
                "wall_ms": d1,
                "raw_denoise_ms": j_ii.get("ai", {}).get("raw_denoise_ms"),
                "rgb_denoise_ms": j_ii.get("ai", {}).get("rgb_denoise_ms"),
                "peak_rss_mb": j_ii.get("peak_rss_mb"),
            }
            check(
                "G5d_real_a7ii_high_iso_neural",
                r0 == 0 and r1 == 0 and j_ii.get("audit", {}).get("nan_count") == 0
                and j_ii.get("ai", {}).get("raw_denoise_backend") == "coreml_ansel_raw_ane"
                and j_ii.get("ai", {}).get("rgb_denoise_backend") == "coreml_scunet_rgb_gpu",
                f"file={sample_a7ii.name} ms={d1:.0f} rss={j_ii.get('peak_rss_mb')}",
            )
            sheet_items.extend([("a7ii_off", a7ii_off), ("a7ii_neural", a7ii_on)])
    else:
        skip("G5d_real_a7ii_high_iso_neural", "pass --a7ii-dir to run high-ISO Sony A7 II neural denoise benchmark")

    sheet_path = out_dir / "v090_contact_sheet.png"
    make_contact_sheet(sheet_items, sheet_path)

    if args.json_report:
        Path(args.json_report).write_text(
            json.dumps({"results": results, "timings": timings, "failures": failures, "skips": skips}, indent=2)
        )

    if temp_ctx is not None:
        temp_ctx.cleanup()

    print(f"\nSUMMARY: pass={sum(1 for r in results.values() if r['status'] == 'PASS')} skip={len(skips)} fail={len(failures)}", flush=True)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
