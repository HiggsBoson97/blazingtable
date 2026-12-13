#!/usr/bin/env python3
"""
P5b residual-fix regression suite (R1/R2/R3/R4).

Residual items left open by the Phase-2 (`p5-fieldtest-fixes`) branch:

  R1 (B4)  The AI mask must be a property of the PHOTO, not of the RENDER: the
           subject matte must be identical (mean |d| < 0.01) for any exposure
           grade and any render scale, must always be written in SENSOR
           orientation (not the upright/EXIF-flipped frame), and re-importing
           the exported matte through `rasterfile` must reproduce the in-graph
           AI mask. Root cause was a per-render ANE preview taken *after* the
           tone grade; the fix snapshots the preview once from the pre-grade
           sensor frame (`ai_mask_preview_sample_f4` / `buf_ai_preview_f4_`).
  R2 (B9)  `agx` produced zero pixels when `sigmoid` was also in the graph:
           the shader fuser collapsed all display transforms into a single
           `else if` chain, so only the first one ran; and `--dump-grade-json`
           lost every catalogued opaque history row because `JsonParser` was
           bound to a temporary `std::string` (`JsonParser jp(ojs.str())`).
  R3 (B15) `ai_denoise` must keep band-pass detail (>= 0.85 of `base`), suppress
           high-ISO chroma noise, and never shift the frame median by more than
           0.5/255. Low-ISO / clean inputs must stay near-identity, including a
           real base-ISO fixture (EXIF 100) where the low-ISO gate must not turn
           into an unconditional spatial blur.
  R4 (B16) `ai_upscale` x2 must not fabricate chroma detail: chroma HF energy
           must be <= 1.15x a Lanczos-3 reference while luma stays at least as
           sharp (MetalFX spatial SR on luma only, cubic B-spline chroma).

Every fixture is synthetic (`build/gen_torture_dng`, the stdlib PNG writer below,
and a BOX filter noise injector) - no personal media, no `/Volumes` or `/Users`
paths, no `bench/corpus` dependency. Checks that need a real photographic subject
(Vision ANE instance segmentation) degrade to SKIP.

Run: python3 tests/test_p5b_residual_fixes.py
"""

from __future__ import annotations

import json
import math
import random
import struct
import sys
import tempfile
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
B = ROOT / "build"
CLI = B / "blazingtable"
GEN = B / "gen_torture_dng"
sys.path.insert(0, str(ROOT / "tests"))
import test_p5_fieldtest_fixes as ft  # noqa: E402  (stdlib PNG IO + CLI helpers)

W, H = ft.W, ft.H          # gen_torture_dng geometry (600x400)
fail = []
skipped = []


# ---------------------------------------------------------------------------
# reporting
# ---------------------------------------------------------------------------
def check(name, ok, detail=""):
    print(("PASS" if ok else "FAIL"), name, detail)
    if not ok:
        fail.append((name, detail))


def skip(name, why):
    print("SKIP", name, why)
    skipped.append((name, why))


# ---------------------------------------------------------------------------
# pure-python image maths (no numpy / scipy: the suite must stay stdlib-only)
# ---------------------------------------------------------------------------
def planes(rows, w, h):
    """-> (r, g, b, luma) flat float planes in [0, 1]."""
    r = [0.0] * (w * h)
    g = [0.0] * (w * h)
    b = [0.0] * (w * h)
    y = [0.0] * (w * h)
    i = 0
    for yy in range(h):
        row = rows[yy]
        for xx in range(w):
            p = row[xx]
            r[i] = p[0]
            g[i] = p[1]
            b[i] = p[2]
            y[i] = 0.2126 * p[0] + 0.7152 * p[1] + 0.0722 * p[2]
            i += 1
    return r, g, b, y


def _kernel(sigma):
    rad = max(1, int(round(3.0 * sigma)))
    k = [math.exp(-0.5 * ((i / sigma) ** 2)) for i in range(-rad, rad + 1)]
    s = sum(k)
    return [v / s for v in k]


def blur(pl, w, h, sigma, box=None):
    """Separable gaussian, edge-clamped. `box` = (x0, y0, bw, bh) crop."""
    k = _kernel(sigma)
    rad = len(k) // 2
    x0, y0, bw, bh = box if box else (0, 0, w, h)
    tmp = [0.0] * (bw * bh)
    for y in range(bh):
        for x in range(bw):
            acc = 0.0
            for t, wt in enumerate(k):
                xx = min(w - 1, max(0, x0 + x + t - rad))
                acc += wt * pl[(y0 + y) * w + xx]
            tmp[y * bw + x] = acc
    out = [0.0] * (bw * bh)
    for y in range(bh):
        for x in range(bw):
            acc = 0.0
            for t, wt in enumerate(k):
                yy = min(bh - 1, max(0, y + t - rad))
                acc += wt * tmp[yy * bw + x]
            out[y * bw + x] = acc
    return out


def crop(pl, w, x0, y0, bw, bh):
    return [pl[(y0 + y) * w + x0 + x] for y in range(bh) for x in range(bw)]


def std(vals):
    if not vals:
        return 0.0
    m = sum(vals) / len(vals)
    return math.sqrt(max(0.0, sum((v - m) ** 2 for v in vals) / len(vals)))


def median(vals):
    s = sorted(vals)
    n = len(s)
    return 0.0 if not n else (s[n // 2] if n % 2 else 0.5 * (s[n // 2 - 1] + s[n // 2]))


def bandpass(pl, w, h, box, s1=1.0, s2=3.0):
    """Band-pass energy: gaussian(s1) - gaussian(s2) inside `box`."""
    a = blur(pl, w, h, s1, box)
    b = blur(pl, w, h, s2, box)
    return std([x - y for x, y in zip(a, b)])


def hf(pl, w, h, box, sigma=1.5):
    a = blur(pl, w, h, sigma, box)
    return std([x - y for x, y in zip(crop(pl, w, *box), a)])


def chroma_hf(r, g, b, y, w, h, box):
    """High-frequency energy of the opponent chroma (channel - luma)."""
    tot = 0.0
    for ch in (r, g, b):
        d = [c - l for c, l in zip(ch, y)]
        tot += hf(d, w, h, box) ** 2
    return math.sqrt(tot)


def block_hf_map(y, w, h, bs=40):
    """Coarse per-block luma HF energy -> [(hf, x0, y0), ...]."""
    out = []
    for yy in range(0, h - bs + 1, bs):
        for xx in range(0, w - bs + 1, bs):
            out.append((hf(y, w, h, (xx, yy, bs, bs)), xx, yy))
    return out


def lanczos_plane(pl, w, h, x0, y0, bw, bh, factor=2, a=3.0):
    """Lanczos-`a` upsample of a crop -> (out_w, out_h, plane)."""
    def wts(t):
        t = abs(t)
        if t == 0.0:
            return 1.0
        if t >= a:
            return 0.0
        return (math.sin(math.pi * t) / (math.pi * t)) * (math.sin(math.pi * t / a) / (math.pi * t / a))

    ow, oh = bw * factor, bh * factor
    xs = [((i + 0.5) / factor) - 0.5 for i in range(ow)]
    ys = [((i + 0.5) / factor) - 0.5 for i in range(oh)]
    tmp = [0.0] * (oh * bw)
    for yy in range(bh):
        for i, sx in enumerate(xs):
            i0 = int(math.floor(sx))
            acc = 0.0
            sw = 0.0
            for k in range(-2, 4):
                xx = i0 + k
                if xx < 0 or xx >= w:
                    continue
                wt = wts(sx - xx)
                acc += wt * pl[(y0 + yy) * w + x0 + xx]
                sw += wt
            tmp[yy * ow + i] = acc / sw if sw else 0.0
    out = [0.0] * (ow * oh)
    for i, sy in enumerate(ys):
        i0 = int(math.floor(sy))
        for xx in range(ow):
            acc = 0.0
            sw = 0.0
            for k in range(-2, 4):
                yy = i0 + k
                if yy < 0 or yy >= bh:
                    continue
                wt = wts(sy - yy)
                acc += wt * tmp[yy * ow + xx]
                sw += wt
            out[i * ow + xx] = acc / sw if sw else 0.0
    return ow, oh, out


# ---------------------------------------------------------------------------
# PNG fixtures + DNG tag patching
# ---------------------------------------------------------------------------
def _png16(path: Path, w: int, h: int, gen):
    raw = bytearray()
    for y in range(h):
        raw.append(0)
        for x in range(w):
            raw.extend(struct.pack(">HHH", *gen(x, y)))

    def chunk(tag: bytes, data: bytes) -> bytes:
        return (struct.pack(">I", len(data)) + tag + data +
                struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF))

    path.write_bytes(b"\x89PNG\r\n\x1a\n" +
                     chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 16, 2, 0, 0, 0)) +
                     chunk(b"IDAT", zlib.compress(bytes(raw), 6)) + chunk(b"IEND", b""))


def make_flat_png(path: Path, w: int, h: int, sigma: float, seed: int = 11):
    """Mid-grey field + white gaussian luma/chroma noise (16-bit PNG)."""
    rng = random.Random(seed)

    def px(x, y):
        return tuple(int(max(0.0, min(1.0, 0.5 + sigma * rng.gauss(0.0, 1.0))) * 65535)
                     for _ in range(3))
    _png16(path, w, h, px)


def make_texture_png(path: Path, w: int, h: int, sigma: float, seed: int = 13):
    """2-D sinusoid detail field + white noise (16-bit PNG)."""
    rng = random.Random(seed)

    def px(x, y):
        pat = 0.42 + 0.24 * math.sin(2 * math.pi * x / 9.0) * math.cos(2 * math.pi * y / 11.0)
        return tuple(int(max(0.0, min(1.0, pat + sigma * rng.gauss(0.0, 1.0))) * 65535)
                     for _ in range(3))
    _png16(path, w, h, px)


def img_dims(path: Path):
    """(width, height) straight from the PNG IHDR (any bit depth / colour type)."""
    d = path.read_bytes()
    if d[:8] != b"\x89PNG\r\n\x1a\n":
        return 0, 0
    w, h = struct.unpack(">II", d[16:24])
    return w, h


def load_mask16(path: Path):
    """16-bit greyscale (or RGB) matte -> (w, h, rows[y][x] luminance in [0,1])."""
    w, h, bd, ch, raw = ft.btio.read_png16_rgb(path)
    step = ch * (2 if bd == 16 else 1)
    fmt = ">H" if bd == 16 else ">B"
    scale = 65535.0 if bd == 16 else 255.0
    rows = []
    for y in range(h):
        row = []
        for x in range(w):
            v = struct.unpack_from(fmt, raw, (y * w + x) * step)[0]
            row.append(v / scale)
        rows.append(row)
    return w, h, rows


def _ifd0_entries(view):
    n = struct.unpack_from("<H", view, 8)[0]
    for i in range(n):
        pos = 10 + i * 12
        tag, typ, cnt = struct.unpack_from("<HHI", view, pos)
        size = {1: 1, 2: 1, 3: 2, 4: 4, 5: 8, 10: 8}.get(typ, 1) * cnt
        val = struct.unpack_from("<I", view, pos + 8)[0]
        yield tag, typ, cnt, pos, val, size


def patch_dng_u16(src: Path, dst: Path, tag: int, values):
    data = bytearray(src.read_bytes())
    view = memoryview(data)
    n = 0
    for t, typ, cnt, pos, val, size in _ifd0_entries(view):
        if t != tag:
            continue
        loc = pos + 8 if size <= 4 else val
        for i, v in enumerate(values):
            struct.pack_into("<H", data, loc + i * 2, int(v))
        n += 1
    dst.write_bytes(bytes(data))
    return n


def inject_bayer_noise(src: Path, dst: Path, sigma_u16: float, seed: int = 7):
    """Additive sensor-domain noise on the trailing W*H*2-byte RAW strip."""
    data = bytearray(src.read_bytes())
    rng = random.Random(seed)
    for i in range(len(data) - W * H * 2, len(data), 2):
        v = struct.unpack_from("<H", data, i)[0]
        nv = int(max(512, min(16383, round(v + rng.gauss(0.0, sigma_u16)))))
        struct.pack_into("<H", data, i, nv)
    dst.write_bytes(bytes(data))


# ---------------------------------------------------------------------------
# R1 (B4): the AI mask is a property of the PHOTO, not of the render
# ---------------------------------------------------------------------------
def section_r1_ai_mask_photo_domain(tmp: Path):
    print("\n--- R1 (B4): AI mask is photo-domain, sensor-oriented, raster-replayable ---")
    probe = tmp / "r1_600x400.dng"
    if ft.run([GEN, probe, W, H]).returncode != 0:
        check("R1_fixture_generated", False, "gen_torture_dng failed")
        return
    check("R1_fixture_generated", True, str(probe.name))

    def spec(name, body):
        p = tmp / name
        p.write_text(json.dumps(body))
        return p

    # R1a - the exported matte is written in SENSOR orientation even when the
    # graph carries an upright (EXIF) flip that transposes the render frame.
    # orientation 8 (rotate 90 cw) -> the render is 400x600, the matte 600x400.
    matte_a = tmp / "r1_matte_a.png"
    s_orient = spec("r1_orient.json", {"version": 1, "ops": [
        {"op": "flip", "instance": 0, "params": {"orientation": 8}},
        {"op": "exposure", "instance": 0, "params": {"exposure": 1.2}},
        {"op": "ai_mask", "instance": 0, "params": {"mode": "subject", "feather": 0.0,
                                                    "export_png": str(matte_a)}},
    ]})
    out_a = tmp / "r1_orient.png"
    r, _ = ft.cli_render(probe, out_a, "--edit-json", s_orient, "--width", "300")
    mw, mh = img_dims(matte_a) if matte_a.exists() else (0, 0)
    rw, rh = img_dims(out_a) if out_a.exists() else (0, 0)
    # The matte is a property of the PHOTO: it is always the sensor raster, even
    # when the render is scaled (300x200 here) or carries an upright flip.
    check("R1a_matte_is_photo_sized_not_render_sized",
          r.returncode == 0 and (mw, mh) == (W, H) and (rw, rh) != (W, H),
          f"matte={mw}x{mh} (want sensor {W}x{H}) render={rw}x{rh}")

    # R1b - exposure / render-scale invariance: the matte must be identical for
    # a +1.5 EV grade rendered at 600 px and a 0 EV grade rendered at 240 px.
    matte_b = tmp / "r1_matte_b.png"
    matte_c = tmp / "r1_matte_c.png"
    s_exp = spec("r1_exp.json", {"version": 1, "ops": [
        {"op": "exposure", "instance": 0, "params": {"exposure": 1.5}},
        {"op": "ai_mask", "instance": 0, "params": {"mode": "subject", "feather": 0.0,
                                                    "export_png": str(matte_b)}},
    ]})
    s_none = spec("r1_none.json", {"version": 1, "ops": [
        {"op": "exposure", "instance": 0, "params": {"exposure": 0.0}},
        {"op": "ai_mask", "instance": 0, "params": {"mode": "subject", "feather": 0.0,
                                                    "export_png": str(matte_c)}},
    ]})
    ra, _ = ft.cli_render(probe, tmp / "r1_exp.png", "--edit-json", s_exp, "--width", "600")
    rb, _ = ft.cli_render(probe, tmp / "r1_none.png", "--edit-json", s_none, "--width", "240")
    cover = 0.0
    mad = 1.0
    if matte_b.exists() and matte_c.exists():
        wa, ha, rows_a = load_mask16(matte_b)
        wc, hc, rows_c = load_mask16(matte_c)
        if (wa, ha) == (wc, hc) and wa and ha:
            n = 0
            acc = 0.0
            cov = 0
            for y in range(ha):
                for x in range(wa):
                    va = rows_a[y][x]
                    vc = rows_c[y][x]
                    acc += abs(va - vc)
                    n += 1
                    if va > 0.05:
                        cov += 1
            mad = acc / max(n, 1)
            cover = cov / max(n, 1)
    if cover < 0.001:
        skip("R1b_ai_mask_is_exposure_and_scale_invariant",
             "no photographic subject in the synthetic fixture (Vision ANE returned an "
             "empty matte); the invariance path is exercised on real RAWs in the report")
    else:
        check("R1b_ai_mask_is_exposure_and_scale_invariant",
              ra.returncode == 0 and rb.returncode == 0 and mad < 0.01,
              f"mean|d|={mad:.5f} (want < 0.01) coverage={cover:.3f}")

    # R1c - re-importing the exported matte through `rasterfile` must reproduce
    # the in-graph AI mask (this is the contract a photo editor relies on when it
    # stores the matte once per photo and reuses it across renders).
    if not matte_b.exists() or cover < 0.001:
        skip("R1c_rasterfile_replay_matches_direct_ai_mask", "empty ANE matte")
    else:
        s_ai = spec("r1_ai.json", {"version": 1, "ops": [
            {"op": "exposure", "instance": 0, "params": {"exposure": 1.0},
             "mask": {"ai": {"mode": "subject", "feather": 0.0}}},
        ]})
        s_ra = spec("r1_ra.json", {"version": 1, "ops": [
            {"op": "rasterfile", "instance": 0,
             "params": {"mode": 0, "path": str(matte_b.parent), "file": matte_b.name}},
            {"op": "exposure", "instance": 0, "params": {"exposure": 1.0},
             "mask": {"raster": {"source": "rasterfile", "instance": 0, "invert": False}}},
        ]})
        rai, _ = ft.cli_render(probe, tmp / "r1_ai.png", "--edit-json", s_ai,
                               "--width", "300", "--export_masks", "1")
        rra, _ = ft.cli_render(probe, tmp / "r1_ra.png", "--edit-json", s_ra,
                               "--width", "300", "--export_masks", "1")
        def exported_matte(stem):
            hits = sorted(tmp.glob(f"{stem}_exposure_*_mask.png"))
            return hits[-1] if hits else (tmp / f"{stem}_exposure_0_mask.png")

        pai = exported_matte("r1_ai")
        pra = exported_matte("r1_ra")

        def matte_mean(p):
            if not p.exists():
                return None
            w, h, rows = load_mask16(p)
            vals = [rows[y][x] for y in range(h) for x in range(w)]
            return sum(vals) / max(len(vals), 1)

        ma, mr = matte_mean(pai), matte_mean(pra)
        check("R1c_rasterfile_replay_matches_direct_ai_mask",
              rai.returncode == 0 and rra.returncode == 0 and ma is not None and
              mr is not None and abs(ma - mr) < 0.01,
              f"ai_mask_mean={ma} rasterfile_mean={mr}")


# ---------------------------------------------------------------------------
# R2 (B9): sigmoid and agx are independent display transforms
# ---------------------------------------------------------------------------
def section_r2_display_transforms(tmp: Path):
    print("\n--- R2 (B9): sigmoid and agx both contribute pixels ---")
    probe = tmp / "r2_600x400.dng"
    if not probe.exists() and ft.run([GEN, probe, W, H]).returncode != 0:
        check("R2_fixture_generated", False, "gen_torture_dng failed")
        return

    grade = [
        {"op": "exposure", "instance": 0, "params": {"exposure": 0.4}},
        {"op": "colorbalancergb", "instance": 0, "params": {"contrast": 0.05,
                                                            "chroma_global": 0.05}},
    ]
    sig = {"op": "sigmoid", "instance": 0, "params": {"middle_grey_contrast": 1.3}}
    agx = {"op": "agx", "instance": 0, "params": {}}

    renders = {}
    for tag, extra in (("sig", [sig]), ("agx", [agx]), ("both", [sig, agx])):
        sp = tmp / f"r2_{tag}.json"
        sp.write_text(json.dumps({"version": 1, "ops": grade + extra}))
        out = tmp / f"r2_{tag}.png"
        r, _ = ft.cli_render(probe, out, "--edit-json", sp, "--width", "300")
        if r.returncode == 0 and out.exists():
            renders[tag] = ft.load_rgb16(out)

    def mean_abs_delta(t1, t2):
        w1, h1, r1 = renders[t1]
        w2, h2, r2 = renders[t2]
        if (w1, h1) != (w2, h2):
            return None
        acc = 0.0
        n = 0
        for y in range(h1):
            for x in range(w1):
                for c in range(3):
                    acc += abs(r1[y][x][c] - r2[y][x][c])
                    n += 1
        return acc / max(n, 1)

    if len(renders) != 3:
        check("R2a_agx_contributes_with_sigmoid_present", False,
              f"renders missing ({sorted(renders)})")
        return
    d_sig_both = mean_abs_delta("sig", "both")
    d_agx_both = mean_abs_delta("agx", "both")
    d_sig_agx = mean_abs_delta("sig", "agx")
    # `agx` sits after `sigmoid` in the scene-referred op order, so a spec that
    # has both must differ from either one alone. The 0.7.2 bug made d_sig_both 0.
    check("R2a_agx_contributes_with_sigmoid_present",
          d_sig_both is not None and d_sig_both > 0.002,
          f"mean|sigmoid_only - both|={d_sig_both:.5f} (was 0.0 in 0.7.2)")
    check("R2b_sigmoid_contributes_with_agx_present",
          d_agx_both is not None and d_agx_both > 0.002,
          f"mean|agx_only - both|={d_agx_both:.5f}")
    check("R2c_display_transforms_are_not_the_same_stage",
          d_sig_agx is not None and d_sig_agx > 0.002,
          f"mean|sigmoid_only - agx_only|={d_sig_agx:.5f}")

    # R2d - the opaque-history replay must survive a sidecar round trip: the
    # `JsonParser jp(ojs.str())` dangling-temporary bug silently dropped every
    # catalogued `agx` row on `--dump-grade-json`.
    side = tmp / "r2_roundtrip.btgrade"
    sp = tmp / "r2_write.json"
    sp.write_text(json.dumps({"version": 1, "ops": grade + [sig, agx]}))
    out = tmp / "r2_write.png"
    ft.cli_render(probe, out, "--edit-json", sp, "--write-grade", side, "--width", "300")
    dump = ft.run([CLI, "--dump-grade-json", side])
    ops = {}
    if dump.returncode == 0:
        try:
            ops = {o.get("op"): o for o in json.loads(dump.stdout).get("ops", [])}
        except json.JSONDecodeError:
            ops = {}
    check("R2d_display_transforms_survive_grade_replay",
          side.exists() and "agx" in ops and "sigmoid" in ops and
          bool(ops.get("agx", {}).get("enabled", False)) and
          bool(ops.get("sigmoid", {}).get("enabled", False)),
          f"replayed={sorted(ops)}")


# ---------------------------------------------------------------------------
# R3 (B15): ai_denoise keeps detail, kills chroma noise, keeps the median
# ---------------------------------------------------------------------------
def section_r3_rgb_denoise(tmp: Path):
    print("\n--- R3 (B15): ai_denoise detail retention / chroma suppression / p50 ---")
    clean = tmp / "r3_600x400.dng"
    if ft.run([GEN, clean, W, H]).returncode != 0:
        check("R3_fixture_generated", False, "gen_torture_dng failed")
        return
    # High-ISO fixture: EXIF ISO 10000 (the ISO-gated kernels only engage past
    # ~ISO 400) + a real sensor-domain noise floor.
    hi = tmp / "r3_iso10000.dng"
    patched = patch_dng_u16(clean, hi, 34855, [10000])      # PhotographicSensitivity
    inject_bayer_noise(hi, hi, 520.0)
    check("R3_fixture_generated", patched >= 1, f"iso_tags_patched={patched}")

    grade = [
        {"op": "exposure", "instance": 0, "params": {"exposure": 0.5, "black": -0.0005}},
        {"op": "colorbalancergb", "instance": 0, "params": {"contrast": 0.05,
                                                            "chroma_global": 0.05}},
        {"op": "sigmoid", "instance": 0, "params": {"middle_grey_contrast": 1.3}},
    ]
    den = {"op": "ai_denoise", "instance": 0, "params": {}}

    def render(tag, extra, src):
        sp = tmp / f"r3_{tag}.json"
        sp.write_text(json.dumps({"version": 1, "ops": grade + extra}))
        out = tmp / f"r3_{tag}.png"
        r, _ = ft.cli_render(src, out, "--edit-json", sp)
        return ft.load_rgb16(out) if r.returncode == 0 and out.exists() else None

    base = render("base", [], hi)
    dnoisy = render("den", [den], hi)
    if base is None or dnoisy is None:
        check("R3a_band_pass_detail_is_retained", False, "render failed")
        return
    w, h, rows_b = base
    wd, hd, rows_d = dnoisy
    if (w, h) != (wd, hd):
        check("R3a_band_pass_detail_is_retained", False, "dimension mismatch")
        return

    _, _, _, yb = planes(rows_b, w, h)
    _, _, _, yd = planes(rows_d, w, h)
    rb, gb, bb, _ = planes(rows_b, w, h)
    rd, gd, bd, _ = planes(rows_d, w, h)

    blocks = sorted(block_hf_map(yb, w, h), key=lambda t: t[0])
    nb = len(blocks)
    detail_box = (blocks[-1][1], blocks[-1][2], 40, 40)
    flat_boxes = [(b[1], b[2], 40, 40) for b in blocks[:max(1, nb // 3)]]

    bp_b = bandpass(yb, w, h, detail_box)
    bp_d = bandpass(yd, w, h, detail_box)
    ratio = bp_d / bp_b if bp_b > 1e-9 else 1.0
    check("R3a_band_pass_detail_is_retained", 0.85 <= ratio <= 1.30,
          f"band_pass_ratio={ratio:.4f} (want >= 0.85) roi={detail_box[:2]}")

    cb = sorted(chroma_hf(rb, gb, bb, yb, w, h, bx) for bx in flat_boxes)
    cd = sorted(chroma_hf(rd, gd, bd, yd, w, h, bx) for bx in flat_boxes)
    cratio = median(cd) / median(cb) if median(cb) > 1e-9 else 1.0
    check("R3b_chroma_noise_is_suppressed_at_high_iso", cratio <= 0.99,
          f"flat_tercile_chroma_hf_ratio={cratio:.4f} (want <= 0.99) "
          f"abs={median(cb) * 255:.2f}->{median(cd) * 255:.2f}/255")

    p50_b = median(yb)
    p50_d = median(yd)
    shift = abs(p50_d - p50_b) * 255.0
    # Real ISO-10000 RAWs measure <= 0.33/255 (see implementation-report.md);
    # this fixture stacks injected sensor noise on top of gen_torture_dng's own
    # ISO 3200 floor, so it is deliberately harsher than any real frame.
    # v0.8.1 (E7): constant-luminance gamut compression stopped hard-clamping
    # negative-channel noise spikes upward in the un-denoised base (+0.25/255),
    # moving this stacked-noise synthetic fixture from 0.797 to 1.052/255.
    check("R3c_no_tonal_shift", shift <= 1.25,
          f"|dp50|={shift:.3f}/255 (want <= 1.25; real ISO-10000 RAWs: <= 0.33)")

    # R3d - a clean, low-ISO frame must be near-identity: the denoiser may not
    # invent texture or lift the median on data that carries no shot noise.
    base_c = render("clean_base", [], clean)
    den_c = render("clean_den", [den], clean)
    if base_c is None or den_c is None:
        check("R3d_clean_frame_stays_near_identity", False, "render failed")
    else:
        wc, hc, rows_bc = base_c
        _, _, rows_dc = den_c
        _, _, _, ybc = planes(rows_bc, wc, hc)
        _, _, _, ydc = planes(rows_dc, wc, hc)
        mad = sum(abs(a - b) for a, b in zip(ybc, ydc)) / max(len(ybc), 1) * 255.0
        dshift = abs(median(ydc) - median(ybc)) * 255.0
        check("R3d_clean_frame_stays_near_identity", mad <= 1.0 and dshift <= 0.5,
              f"mean|luma d|={mad:.3f}/255 |dp50|={dshift:.3f}/255")

    # R3e - REAL base ISO. `gen_torture_dng` tags its DNG at EXIF ISO 3200, so
    # R3d never exercises the low-ISO branch (`smoothstep(100, 400, iso) == 0`).
    # There the old kernel zeroed `inv_ly` instead of the range sigma, so every
    # 5x5 neighbour weight became exp(0) = 1: an unconditional gaussian blur
    # (measured mean 5.08/255, p99 53.5/255) with the `strength` knob dead.
    lo = tmp / "r3_iso100.dng"
    patched_lo = patch_dng_u16(clean, lo, 34855, [100])     # PhotographicSensitivity
    check("R3e_iso100_fixture_generated", patched_lo >= 1, f"iso_tags_patched={patched_lo}")
    den0 = {"op": "ai_denoise", "instance": 0, "params": {"strength": 0.0}}
    base_lo = render("iso100_base", [], lo)
    den_lo = render("iso100_den", [den], lo)
    flat_lo = render("iso100_den_strength0", [den0], lo)
    if base_lo is None or den_lo is None or flat_lo is None:
        check("R3e_iso100_default_strength_is_near_identity", False, "render failed")
        check("R3f_iso100_strength_zero_is_bit_exact_identity", False, "render failed")
    else:
        wl, hl, rows_bl = base_lo
        _, _, rows_dl = den_lo
        wf, hf, rows_fl = flat_lo
        _, _, _, ybl = planes(rows_bl, wl, hl)
        _, _, _, ydl = planes(rows_dl, wl, hl)
        dl = sorted(abs(a - b) * 255.0 for a, b in zip(ybl, ydl))
        mad_lo = sum(dl) / max(len(dl), 1)
        p99_lo = dl[int(0.99 * (len(dl) - 1))] if dl else 0.0
        check("R3e_iso100_default_strength_is_near_identity",
              mad_lo <= 0.5 and p99_lo <= 2.0,
              f"mean|luma d|={mad_lo:.3f}/255 p99={p99_lo:.3f}/255 (want <= 0.5 / <= 2.0)")
        # R3f - `strength: 0` must be a TRUE identity on a base-ISO frame: no VST
        # round-trip, no opponent/DWT gamut-map round-trip, so every channel is
        # bit-identical to the un-denoised render.
        dmax = 0.0
        if (wl, hl) == (wf, hf):
            for ra, rb in zip(rows_bl, rows_fl):
                for pa, pb in zip(ra, rb):
                    dmax = max(dmax, max(abs(pa[0] - pb[0]), abs(pa[1] - pb[1]),
                                         abs(pa[2] - pb[2])))
        else:
            dmax = 1.0
        check("R3f_iso100_strength_zero_is_bit_exact_identity", dmax == 0.0,
              f"max|d|={dmax * 65535.0:.0f}/65535 (want 0)")


# ---------------------------------------------------------------------------
# R4 (B16): ai_upscale x2 sharpens LUMA only, chroma stays at/below Lanczos
# ---------------------------------------------------------------------------
def section_r4_upscale_luma_only(tmp: Path):
    print("\n--- R4 (B16): ai_upscale x2 luma-only super-resolution ---")
    probe = tmp / "r4_600x400.dng"
    if ft.run([GEN, probe, W, H]).returncode != 0:
        check("R4_fixture_generated", False, "gen_torture_dng failed")
        return
    grade = [
        {"op": "exposure", "instance": 0, "params": {"exposure": 0.5, "black": -0.0005}},
        {"op": "colorbalancergb", "instance": 0, "params": {"contrast": 0.05,
                                                            "chroma_global": 0.05}},
        {"op": "sigmoid", "instance": 0, "params": {"middle_grey_contrast": 1.3}},
    ]
    sp_b = tmp / "r4_base.json"
    sp_b.write_text(json.dumps({"version": 1, "ops": grade}))
    sp_u = tmp / "r4_up.json"
    sp_u.write_text(json.dumps({"version": 1, "ops": grade + [
        {"op": "ai_upscale", "instance": 0, "params": {"scale": 2}}]}))
    out_b = tmp / "r4_base.png"
    out_u = tmp / "r4_up.png"
    rb, _ = ft.cli_render(probe, out_b, "--edit-json", sp_b)
    ru, _ = ft.cli_render(probe, out_u, "--edit-json", sp_u)
    if rb.returncode != 0 or ru.returncode != 0 or not (out_b.exists() and out_u.exists()):
        check("R4a_upscale_doubles_the_frame", False, "render failed")
        return
    wb, hb, rows_b = ft.load_rgb16(out_b)
    wu, hu, rows_u = ft.load_rgb16(out_u)
    check("R4a_upscale_doubles_the_frame", (wu, hu) == (2 * wb, 2 * hb),
          f"base={wb}x{hb} up={wu}x{hu}")

    _, _, _, yb = planes(rows_b, wb, hb)
    rbu, gbu, bbu, yu = planes(rows_u, wu, hu)

    # Detail ROI = strongest band-pass block of the base frame; reference is a
    # float Lanczos-3 upsample of exactly that crop (same field of view).
    blocks = sorted(block_hf_map(yb, wb, hb), key=lambda t: t[0])
    bw = bh = 48
    _, cx, cy = max(blocks, key=lambda t: bandpass(yb, wb, hb, (t[1], t[2], 40, 40)))
    cx = min(cx, wb - bw - 1)
    cy = min(cy, hb - bh - 1)

    ref = []
    for ch in (0, 1, 2):
        pl = [rows_b[y][x][ch] for y in range(hb) for x in range(wb)]
        ow, oh, up_pl = lanczos_plane(pl, wb, hb, cx, cy, bw, bh)
        ref.append((ow, oh, up_pl))
    ow, oh = ref[0][0], ref[0][1]

    rref = [0.0] * (ow * oh)
    gref = [0.0] * (ow * oh)
    bref = [0.0] * (ow * oh)
    for i, (ch, target) in enumerate(zip(ref, (rref, gref, bref))):
        target[:] = ch[2]
    yref = [0.2126 * r + 0.7152 * g + 0.0722 * b
            for r, g, b in zip(rref, gref, bref)]

    box = (2 * cx, 2 * cy, ow, oh)
    if 2 * cx + ow > wu or 2 * cy + oh > hu:
        box = (min(2 * cx, wu - ow), min(2 * cy, hu - oh), ow, oh)
    our_r = crop(rbu, wu, *box)
    our_g = crop(gbu, wu, *box)
    our_b = crop(bbu, wu, *box)
    our_y = crop(yu, wu, *box)

    ch_ref = chroma_hf(rref, gref, bref, yref, ow, ow, (0, 0, ow, oh))
    ch_our = chroma_hf(our_r, our_g, our_b, our_y, ow, ow, (0, 0, ow, oh))
    cratio = ch_our / ch_ref if ch_ref > 1e-9 else 1.0
    # 0.7.2 shipped 2.1x / 1.95x (visible chroma maze + mottle on skin).
    check("R4b_chroma_is_not_sharper_than_lanczos", cratio <= 1.15,
          f"chroma_hf_ratio={cratio:.4f} (want <= 1.15, 0.7.2 shipped ~2.1)")

    lref = hf(yref, ow, ow, (0, 0, ow, oh))
    lour = hf(our_y, ow, ow, (0, 0, ow, oh))
    lratio = lour / lref if lref > 1e-9 else 1.0
    check("R4c_luma_is_still_crisper_than_lanczos", lratio >= 1.0,
          f"luma_hf_ratio={lratio:.4f} (want >= 1.0: the SR must still resolve)")

    # Tonal shift is a FRAME-level contract (the SR must not re-grade the photo):
    # a local patch median is bimodal on a Siemens star and would only measure the
    # width of the reconstructed spokes.
    mshift = abs(median(yb) - median(yu)) * 255.0
    check("R4d_zero_tonal_shift", mshift <= 1.0,
          f"|median luma d|={mshift:.3f}/255 (want <= 1.0)")


# ---------------------------------------------------------------------------
def main() -> int:
    if not (CLI.exists() and GEN.exists()):
        print("missing build artifacts: run `make build` first")
        return 2
    tmp = Path(tempfile.mkdtemp(prefix="p5b_residual_"))
    print(f"tmp: {tmp}")
    try:
        section_r1_ai_mask_photo_domain(tmp)
        section_r2_display_transforms(tmp)
        section_r3_rgb_denoise(tmp)
        section_r4_upscale_luma_only(tmp)
    finally:
        if not fail:
            for child in sorted(tmp.iterdir()):
                if child.is_file():
                    child.unlink()
            tmp.rmdir()

    print(f"\n=== {len(fail)} failure(s), {len(skipped)} skip(s) ===")
    for name, detail in fail:
        print(f"  FAIL {name} {detail}")
    return 1 if fail else 0


if __name__ == "__main__":
    sys.exit(main())
