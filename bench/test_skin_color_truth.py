#!/usr/bin/env python3
"""Blazingtable v0.8.2 Skin-Tone & Colour-Science Truth Suite (E1-E8 + v0.8.2).

Covers all verification contracts from p7-skin-color-science & p8-skin-truth-v082:
  1. Synthetic dual-illuminant DNG (E1 + E2 + E4 + v0.8.2 DNG 1.4 Profile Tables):
     ILCE-7M5 ForwardMatrix1/2 at D65 (6504 K) and StdA (2856 K), BaselineExposure
     (+0.35 EV), BaselineExposureOffset, DefaultBlackRender (Auto vs None),
     dual-illuminant ProfileHueSatMapData1/2, ProfileLookTableData, ProfileToneCurve,
     WB override, and fused == --no-fusion == general-path parity.
  2. AgX exposure sweep (-1.0..+1.5 EV, E3 + v0.8.2): highlight hue stability,
     zero midtone/shadow red surge, zero shadow/midtone skin chroma/lightness
     collapse below neutral, explicit look_saturation=0 B&W control, v0.8.1
     .btgrade backward compatibility, and fused == --no-fusion parity.
  3. Perceptual grading & gamut compression (E5 + E6 + E7):
     - colorbalancergb Oklab saturation hue-linearity, hue_angle rotation,
       luma-neutral cb_tint_vec
     - colorequal Oklab skin band separation (low yellow bleed, clean orange drop)
     - colorout constant-luminance, constant-hue gamut compression + in-gamut
       bit-exactness + Y>=1 white safety
  4. E8 AI mask validation & EXIF orientation 1/3/6/8 placement:
     - schema masks & schema ops advertise canonical 10 modes incl. "skin"
     - grade.validate & CLI reject unknown ai.mode with typed error
     - synthetic upright-quadrant skin placement across EXIF orientations 1,3,6,8
     - real portrait orientation-8 wall-leak & face-coverage check when
       CASTELVETRO_DNG_DIR is set
  5. Optional env-gated 8-frame real-DNG canary (CASTELVETRO_DNG_DIR /
     CASTELVETRO_REF_TSV / BEFORE_AFTER_TABLE_OUT): skipped cleanly in CI when
     CASTELVETRO_DNG_DIR is unset; runs serial neutral + AgX canary locally.
"""
import argparse
import json
import math
import os
import struct
import subprocess
import sys
import tempfile
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BT = ROOT / "build" / "blazingtable"

FAILS = []
SKIPS = []

# Sony ILCE-7M5 DNG 1.4 calibration matrices (public DNG tag constants)
ILCE_CM1 = [0.8784, -0.4791, 0.1177, -0.3468, 1.0693, 0.3213, 0.0009, 0.0507, 0.7395]
ILCE_CM2 = [0.7460, -0.2365, -0.0588, -0.5687, 1.3442, 0.2474, -0.0624, 0.1156, 0.6584]
ILCE_FM1 = [0.6187, 0.3611, -0.0155, 0.1834, 0.9657, -0.1491, -0.0252, -0.2037, 1.0540]
ILCE_FM2 = [0.6721, 0.3384, -0.0462, 0.2828, 0.9601, -0.2428, 0.0075, -0.0866, 0.9042]

# ColorChecker Classic skin targets in sRGB [0..1] (Babylon / BabelColor D65)
# Light Skin: L*=65.67, a*=13.67, b*=16.90; Dark Skin: L*=38.02, a*=11.80, b*=13.66
MACBETH_LIGHT_SKIN_SRGB = (194 / 255.0, 150 / 255.0, 130 / 255.0)
MACBETH_DARK_SKIN_SRGB = (115 / 255.0, 82 / 255.0, 68 / 255.0)

# Color matrices (row-major)
SRGB_TO_XYZ_D65 = [
    [0.4124564, 0.3575761, 0.1804375],
    [0.2126729, 0.7151522, 0.0721750],
    [0.0193339, 0.1191920, 0.9503041],
]
XYZ_D65_TO_SRGB = [
    [3.2404542, -1.5371385, -0.4985314],
    [-0.9692660, 1.8760108, 0.0415560],
    [0.0556434, -0.2040259, 1.0572252],
]
REC2020_TO_XYZ_D65 = [
    [0.6369580, 0.1446169, 0.1688810],
    [0.2627002, 0.6779981, 0.0593017],
    [0.0000000, 0.0280727, 1.0609851],
]
XYZ_D65_TO_REC2020 = [
    [1.7166512, -0.3556708, -0.2533663],
    [-0.6666844, 1.6164812, 0.0157685],
    [0.0176399, -0.0427706, 0.9421031],
]
# Bradford D65 -> D50 (PCS XYZ)
BRADFORD_D65_TO_D50 = [
    [1.0478112, 0.0228866, -0.0501270],
    [0.0295424, 0.9904844, -0.0170491],
    [-0.0092345, 0.0150436, 0.7521316],
]


def check(name: str, cond: bool, detail: str = ""):
    tag = "PASS" if cond else "FAIL"
    print(f"[{tag}] {name}: {detail}")
    if not cond:
        FAILS.append((name, detail))


def run(cmd, stdin_data=None):
    p = subprocess.run([str(x) for x in cmd], input=stdin_data, capture_output=True, text=True)
    return p.returncode, p.stdout, p.stderr


# ---------------------------------------------------------------------------
# Color math helpers (pure Python)
# ---------------------------------------------------------------------------
def mat3_mul_vec(m, v):
    return [
        m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
        m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
        m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
    ]


def mat3_inv(m):
    a, b, c = m[0]
    d, e, f = m[1]
    g, h, i = m[2]
    det = a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g)
    inv = 1.0 / det
    return [
        [(e * i - f * h) * inv, (c * h - b * i) * inv, (b * f - c * e) * inv],
        [(f * g - d * i) * inv, (a * i - c * g) * inv, (c * d - a * f) * inv],
        [(d * h - e * g) * inv, (b * g - a * h) * inv, (a * e - b * d) * inv],
    ]


def flat_to_m3(f):
    return [f[0:3], f[3:6], f[6:9]]


def srgb_to_lin(v: float) -> float:
    return v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4


def lin_to_srgb(v: float) -> float:
    v = max(0.0, min(1.0, v))
    return 12.92 * v if v <= 0.0031308 else 1.055 * (v ** (1.0 / 2.4)) - 0.055


def srgb_lin_to_lab(r: float, g: float, b: float):
    X, Y, Z = mat3_mul_vec(SRGB_TO_XYZ_D65, [r, g, b])
    X /= 0.95047
    Z /= 1.08883
    def f(t):
        return t ** (1.0 / 3.0) if t > 0.008856 else 7.787 * t + 16.0 / 116.0
    fx, fy, fz = f(max(0.0, X)), f(max(0.0, Y)), f(max(0.0, Z))
    L = 116.0 * fy - 16.0
    a = 500.0 * (fx - fy)
    b_l = 200.0 * (fy - fz)
    C = math.hypot(a, b_l)
    h = math.degrees(math.atan2(b_l, a)) % 360.0
    return L, a, b_l, C, h


def srgb_to_lab(r: float, g: float, b: float):
    return srgb_lin_to_lab(srgb_to_lin(r), srgb_to_lin(g), srgb_to_lin(b))


def rec2020_lin_to_oklab(r: float, g: float, b: float):
    X, Y, Z = mat3_mul_vec(REC2020_TO_XYZ_D65, [r, g, b])
    l = 0.8189330101 * X + 0.3618667424 * Y - 0.1288597137 * Z
    m = 0.0329845436 * X + 0.9293118715 * Y + 0.0361456387 * Z
    s = 0.0482003018 * X + 0.2643662691 * Y + 0.6338517070 * Z
    l_ = math.copysign(abs(l) ** (1.0 / 3.0), l)
    m_ = math.copysign(abs(m) ** (1.0 / 3.0), m)
    s_ = math.copysign(abs(s) ** (1.0 / 3.0), s)
    L = 0.2104542553 * l_ + 0.7936177850 * m_ - 0.0040720468 * s_
    a = 1.9779984951 * l_ - 2.4285922050 * m_ + 0.4505937099 * s_
    b_ = 0.0259040371 * l_ + 0.7827717662 * m_ - 0.8086757660 * s_
    C = math.hypot(a, b_)
    h = math.degrees(math.atan2(b_, a)) % 360.0
    return L, a, b_, C, h


def hue_diff_deg(h1: float, h2: float) -> float:
    d = (h1 - h2 + 180.0) % 360.0 - 180.0
    return d


def cie_de2000(L1, a1, b1, L2, a2, b2) -> float:
    C1 = math.hypot(a1, b1)
    C2 = math.hypot(a2, b2)
    Cbar = 0.5 * (C1 + C2)
    Cbar7 = Cbar ** 7
    G = 0.5 * (1.0 - math.sqrt(Cbar7 / (Cbar7 + 25.0 ** 7)))
    a1p, a2p = (1.0 + G) * a1, (1.0 + G) * a2
    C1p, C2p = math.hypot(a1p, b1), math.hypot(a2p, b2)
    h1p = math.degrees(math.atan2(b1, a1p)) % 360.0 if C1p > 1e-9 else 0.0
    h2p = math.degrees(math.atan2(b2, a2p)) % 360.0 if C2p > 1e-9 else 0.0
    dLp = L2 - L1
    dCp = C2p - C1p
    if C1p * C2p == 0.0:
        dhp = 0.0
    elif abs(h2p - h1p) <= 180.0:
        dhp = h2p - h1p
    elif h2p - h1p > 180.0:
        dhp = h2p - h1p - 360.0
    else:
        dhp = h2p - h1p + 360.0
    dHp = 2.0 * math.sqrt(C1p * C2p) * math.sin(math.radians(dhp * 0.5))
    Lbp = 0.5 * (L1 + L2)
    Cbp = 0.5 * (C1p + C2p)
    if C1p * C2p == 0.0:
        hbp = h1p + h2p
    elif abs(h1p - h2p) <= 180.0:
        hbp = 0.5 * (h1p + h2p)
    elif h1p + h2p < 360.0:
        hbp = 0.5 * (h1p + h2p + 360.0)
    else:
        hbp = 0.5 * (h1p + h2p - 360.0)
    T = (
        1.0
        - 0.17 * math.cos(math.radians(hbp - 30.0))
        + 0.24 * math.cos(math.radians(2.0 * hbp))
        + 0.32 * math.cos(math.radians(3.0 * hbp + 6.0))
        - 0.20 * math.cos(math.radians(4.0 * hbp - 63.0))
    )
    dTheta = 30.0 * math.exp(-(((hbp - 275.0) / 25.0) ** 2))
    RC = 2.0 * math.sqrt((Cbp ** 7) / (Cbp ** 7 + 25.0 ** 7))
    SL = 1.0 + (0.015 * ((Lbp - 50.0) ** 2)) / math.sqrt(20.0 + (Lbp - 50.0) ** 2)
    SC = 1.0 + 0.045 * Cbp
    SH = 1.0 + 0.015 * Cbp * T
    RT = -math.sin(math.radians(2.0 * dTheta)) * RC
    return math.sqrt(
        (dLp / SL) ** 2
        + (dCp / SC) ** 2
        + (dHp / SH) ** 2
        + RT * (dCp / SC) * (dHp / SH)
    )


# ---------------------------------------------------------------------------
# Pure-Python PNG reader / writer (8-bit and 16-bit RGB)
# ---------------------------------------------------------------------------
def write_png8_rgb(path: Path, w: int, h: int, rgb_bytes: bytes):
    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
    rows = b"".join(b"\x00" + rgb_bytes[y * w * 3 : (y + 1) * w * 3] for y in range(h))
    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(rows)) + chunk(b"IEND", b""))


def write_png16_rgb(path: Path, w: int, h: int, rgb16_rows: list):
    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
    raw = bytearray()
    for row in rgb16_rows:
        raw.append(0)
        raw.extend(struct.pack(f">{len(row)}H", *row))
    ihdr = struct.pack(">IIBBBBB", w, h, 16, 2, 0, 0, 0)
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(bytes(raw))) + chunk(b"IEND", b""))


def read_png_rgb_norm(path: Path):
    """Returns (w, h, bpp, pixels_flat_rgb_float_0_1)."""
    raw = path.read_bytes()
    pos = 8
    w = h = bpp = ctype = 0
    idat = bytearray()
    while pos < len(raw):
        n = struct.unpack(">I", raw[pos : pos + 4])[0]
        tag = raw[pos + 4 : pos + 8]
        chunk = raw[pos + 8 : pos + 8 + n]
        pos += 12 + n
        if tag == b"IHDR":
            w, h, bpp, ctype = struct.unpack(">IIBB", chunk[:10])
        elif tag == b"IDAT":
            idat.extend(chunk)
        elif tag == b"IEND":
            break
    ch = {0: 1, 2: 3, 4: 2, 6: 4}[ctype]
    bpc = bpp // 8
    bpx = ch * bpc
    stride = w * bpx
    data = zlib.decompress(bytes(idat))
    out = bytearray(h * stride)
    for y in range(h):
        ft = data[y * (stride + 1)]
        row = data[y * (stride + 1) + 1 : (y + 1) * (stride + 1)]
        dst = y * stride
        if ft == 0:
            out[dst : dst + stride] = row
        else:
            for i in range(stride):
                a = out[dst + i - bpx] if i >= bpx else 0
                b = out[dst - stride + i] if y > 0 else 0
                c = out[dst - stride + i - bpx] if (y > 0 and i >= bpx) else 0
                x = row[i]
                if ft == 1:
                    v = (x + a) & 255
                elif ft == 2:
                    v = (x + b) & 255
                elif ft == 3:
                    v = (x + ((a + b) >> 1)) & 255
                elif ft == 4:
                    p = a + b - c
                    pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
                    pr = a if (pa <= pb and pa <= pc) else (b if pb <= pc else c)
                    v = (x + pr) & 255
                else:
                    v = x
                out[dst + i] = v
    scale = 1.0 / (65535.0 if bpp == 16 else 255.0)
    return w, h, bpp, ch, out, scale


def patch_mean_rgb(png_tuple, x0: int, y0: int, x1: int, y1: int):
    w, h, bpp, ch, buf, scale = png_tuple
    bpc = bpp // 8
    stride = w * ch * bpc
    sr = sg = sb = 0.0
    cnt = 0
    for y in range(y0, y1):
        ro = y * stride
        for x in range(x0, x1):
            po = ro + x * ch * bpc
            if bpp == 16:
                r, g, b = struct.unpack_from(">HHH", buf, po)
            else:
                r, g, b = buf[po], buf[po + 1], buf[po + 2]
            sr += r * scale
            sg += g * scale
            sb += b * scale
            cnt += 1
    return sr / cnt, sg / cnt, sb / cnt


def max_png_diff_lsb(png_a, png_b) -> int:
    wa, ha, bppa, cha, bufa, _ = png_a
    wb, hb, bppb, chb, bufb, _ = png_b
    assert (wa, ha, bppa, cha) == (wb, hb, bppb, chb)
    if bppa == 16:
        md = 0
        for i in range(0, len(bufa), 2):
            va = (bufa[i] << 8) | bufa[i + 1]
            vb = (bufb[i] << 8) | bufb[i + 1]
            d = abs(va - vb)
            if d > md:
                md = d
        return md
    return max(abs(a - b) for a, b in zip(bufa, bufb))


# ---------------------------------------------------------------------------
# Pure-Python minimal valid 16-bit Bayer DNG writer (RGGB, DNG 1.4 tags)
# ---------------------------------------------------------------------------
def write_dual_illuminant_dng(
    path: Path,
    w: int,
    h: int,
    bayer_u16: list,
    as_shot_neutral: tuple,
    baseline_ev: float = 0.35,
    orientation: int = 1,
    black_level: int = 512,
    white_level: int = 16383,
    baseline_ev_offset=None,
    default_black_render=None,
    hsm_dims=None,
    hsm_data1=None,
    hsm_data2=None,
    hsm_encoding=None,
    look_dims=None,
    look_data=None,
    look_encoding=None,
    tone_curve_xy=None,
):
    """Writes an uncompressed 16-bit RGGB Bayer DNG with ILCE-7M5 dual-illuminant matrices
    and optional DNG 1.4 color profile tables (ProfileHueSatMap, ProfileLookTable, ProfileToneCurve)."""
    entries = []
    extra = bytearray()
    # We'll place IFD at offset 8, extra payload after IFD, image data after payload.
    def add_srational_arr(tag, vals):
        arr = bytearray()
        for v in vals:
            num = int(round(v * 10000))
            arr.extend(struct.pack("<ii", num, 10000))
        entries.append((tag, 10, len(vals), bytes(arr)))

    def add_rational_arr(tag, vals):
        arr = bytearray()
        for v in vals:
            num = max(1, int(round(v * 1000000)))
            arr.extend(struct.pack("<II", num, 1000000))
        entries.append((tag, 5, len(vals), bytes(arr)))

    def add_float_arr(tag, vals):
        entries.append((tag, 11, len(vals), struct.pack(f"<{len(vals)}f", *vals)))

    def add_short(tag, vals):
        if isinstance(vals, int):
            vals = [vals]
        entries.append((tag, 3, len(vals), struct.pack(f"<{len(vals)}H", *vals)))

    def add_long(tag, vals):
        if isinstance(vals, int):
            vals = [vals]
        entries.append((tag, 4, len(vals), struct.pack(f"<{len(vals)}I", *vals)))

    def add_byte(tag, vals):
        entries.append((tag, 1, len(vals), bytes(vals)))

    def add_ascii(tag, s: str):
        b = s.encode("ascii") + b"\x00"
        entries.append((tag, 2, len(b), b))

    raw_bytes = struct.pack(f"<{w * h}H", *bayer_u16)

    # Standard TIFF/DNG tags (sorted by tag id before writing)
    add_long(254, 0)                      # NewSubfileType (full-res RAW)
    add_long(256, w)                      # ImageWidth
    add_long(257, h)                      # ImageLength
    add_short(258, 16)                    # BitsPerSample
    add_short(259, 1)                     # Compression = none
    add_short(262, 32803)                 # PhotometricInterpretation = CFA
    add_ascii(271, "Synthetic")           # Make
    add_ascii(272, "ILCE-7M5-Sim")        # Model
    # 273 StripOffsets placeholder -> filled after computing offsets
    add_short(274, orientation)           # Orientation
    add_short(277, 1)                     # SamplesPerPixel
    add_long(278, h)                      # RowsPerStrip
    add_long(279, len(raw_bytes))         # StripByteCounts
    add_short(33421, [2, 2])              # CFARepeatPatternDim
    add_byte(33422, [0, 1, 1, 2])         # CFAPattern = RGGB
    add_byte(50706, [1, 4, 0, 0])         # DNGVersion = 1.4.0.0
    add_byte(50707, [1, 1, 0, 0])         # DNGBackwardVersion = 1.1.0.0
    add_ascii(50708, "Synthetic ILCE-7M5")# UniqueCameraModel
    add_long(50714, black_level)          # BlackLevel
    add_long(50717, white_level)          # WhiteLevel
    add_srational_arr(50721, ILCE_CM1)    # ColorMatrix1 (StdA)
    add_srational_arr(50722, ILCE_CM2)    # ColorMatrix2 (D65)
    add_rational_arr(50728, list(as_shot_neutral))  # AsShotNeutral
    add_srational_arr(50730, [baseline_ev])         # BaselineExposure
    add_short(50778, 17)                  # CalibrationIlluminant1 = Standard light A (2856K)
    add_short(50779, 21)                  # CalibrationIlluminant2 = D65 (6504K)
    add_srational_arr(50964, ILCE_FM1)    # ForwardMatrix1 (StdA)
    add_srational_arr(50965, ILCE_FM2)    # ForwardMatrix2 (D65)
    if hsm_dims is not None and hsm_data1 is not None:
        add_long(50937, list(hsm_dims))
        add_float_arr(50938, list(hsm_data1))
        if hsm_data2 is not None:
            add_float_arr(50939, list(hsm_data2))
        if hsm_encoding is not None:
            add_long(51107, int(hsm_encoding))
    if tone_curve_xy is not None:
        add_float_arr(50940, list(tone_curve_xy))
    if look_dims is not None and look_data is not None:
        add_long(50981, list(look_dims))
        add_float_arr(50982, list(look_data))
        if look_encoding is not None:
            add_long(51108, int(look_encoding))
    if baseline_ev_offset is not None:
        add_srational_arr(51109, [float(baseline_ev_offset)])
    if default_black_render is not None:
        add_long(51110, int(default_black_render))

    # Add StripOffsets placeholder
    entries.append((273, 4, 1, None))
    entries.sort(key=lambda e: e[0])

    ifd_offset = 8
    ifd_size = 2 + len(entries) * 12 + 4
    extra_base = ifd_offset + ifd_size
    if extra_base % 4:
        extra_base += 4 - (extra_base % 4)

    # Lay out extra data blocks
    offsets = {}
    cursor = extra_base
    for tag, typ, cnt, payload in entries:
        if payload is not None and len(payload) > 4:
            offsets[tag] = cursor
            extra.extend(payload)
            if len(payload) % 2:
                extra.append(0)
            cursor = extra_base + len(extra)
    while (extra_base + len(extra)) % 4:
        extra.append(0)
    pixel_offset = extra_base + len(extra)

    ifd_buf = bytearray()
    ifd_buf.extend(struct.pack("<H", len(entries)))
    for tag, typ, cnt, payload in entries:
        if tag == 273:
            val_field = struct.pack("<I", pixel_offset)
        elif len(payload) <= 4:
            val_field = payload + b"\x00" * (4 - len(payload))
        else:
            val_field = struct.pack("<I", offsets[tag])
        ifd_buf.extend(struct.pack("<HHI", tag, typ, cnt) + val_field)
    ifd_buf.extend(struct.pack("<I", 0))  # next IFD = 0

    header = struct.pack("<2sHI", b"II", 42, ifd_offset)
    pad = b"\x00" * (extra_base - (ifd_offset + len(ifd_buf)))
    path.write_bytes(header + bytes(ifd_buf) + pad + bytes(extra) + raw_bytes)


def build_skin_bayer(w: int, h: int, fm_flat: list, neutral: tuple, baseline_ev: float,
                     black_level: int = 512, white_level: int = 16383):
    """Synthesizes a 2-patch (Light Skin left, Dark Skin right) Bayer frame that
    maps via DNG ForwardMatrix + AsShotNeutral + BaselineExposure to exact Macbeth skin."""
    fm_inv = mat3_inv(flat_to_m3(fm_flat))
    scale_base = 2.0 ** baseline_ev
    # For each patch: sRGB -> linear sRGB -> XYZ_D65 -> XYZ_D50 -> inv(FM) -> wb-normalized cam RGB
    # -> divide by baseline_scale -> multiply by neutral (inverse of wb_mul) -> sensor DN.
    def target_cam_raw(srgb_triple):
        lin = [srgb_to_lin(c) for c in srgb_triple]
        xyz65 = mat3_mul_vec(SRGB_TO_XYZ_D65, lin)
        xyz50 = mat3_mul_vec(BRADFORD_D65_TO_D50, xyz65)
        cam_wb = mat3_mul_vec(fm_inv, xyz50)
        # Engine divides by neutral (wb_mul = 1/neutral, normalized to min=1 or green),
        # and raw_loader normalizes by (white-black) and scales by baseline_scale.
        # In DNG spec: XYZ_D50 = FM * D * cam_raw, where D = diag(1/AsShotNeutral) normalized so D * AsShotNeutral = (1,1,1).
        # Because raw_loader applies cam_to_rec2020 (which includes baseline_scale and row-normalizes neutral->D65)
        # AFTER multiplying by wb_mul = 1/neutral (wait: wb_mul is scaled so neutral -> equal channels),
        # specifically: wb_mul_c = (1/neutral_c) * min(neutral) -> wb_mul_c * neutral_c = min(neutral).
        # Wait: cam_wb = (cam_raw / neutral) * scale_base => cam_raw = cam_wb * neutral / scale_base.
        # Let's anchor DNG white reference so (1,1,1) neutral maps to white=1.0 after wb_mul & baseline_ev:
        # In LibRaw/raw_loader: wb_mul[c] = (1/neutral[c]) / (1/neutral[1]) = neutral[1]/neutral[c] (or scaled by 1/max).
        # Actually raw_loader normalizes wb_mul by min(wb_mul) OR G=1! Wait: LibRaw cam_mul -> wb_mul = cam_mul / cam_mul[1],
        # and then raw_loader divides raw by (white-black) * max_gain? Let's check exact gain via neutral grey patch!
        return [cam_wb[i] * neutral[i] / scale_base for i in range(3)]

    ls_raw = target_cam_raw(MACBETH_LIGHT_SKIN_SRGB)
    ds_raw = target_cam_raw(MACBETH_DARK_SKIN_SRGB)
    # Gray reference (0.18 linear) in top strip so we verify exact luminance too
    gy_raw = target_cam_raw((lin_to_srgb(0.18), lin_to_srgb(0.18), lin_to_srgb(0.18)))

    # Scale raw signal by (white_level - black_level) with neutral[1] == 1.0 convention:
    # LibRaw scales AsShotNeutral so G=1.0, and raw_loader normalizes wb_mul[c] = (1/neutral[c]) / (1/neutral[1]) = neutral[1]/neutral[c].
    # Thus at raw_norm = cam_raw / neutral[1], after wb_mul: raw_norm * (neutral[1]/neutral[c]) = cam_raw / neutral[c] = cam_wb / scale_base.
    # Then cam_to_rec2020 multiplies by scale_base -> cam_wb -> exact XYZ_D50 -> exact Rec2020!
    span = float(white_level - black_level)
    n_g = neutral[1]
    def to_dn(raw3):
        return [max(black_level, min(white_level, int(round(black_level + (raw3[c] / n_g) * span)))) for c in range(3)]

    dn_ls = to_dn(ls_raw)
    dn_ds = to_dn(ds_raw)
    dn_gy = to_dn(gy_raw)

    buf = [0] * (w * h)
    for y in range(h):
        for x in range(w):
            if y < h // 4:
                dn = dn_gy
            elif x < w // 2:
                dn = dn_ls
            else:
                dn = dn_ds
            # RGGB Bayer
            if (y & 1) == 0:
                val = dn[0] if (x & 1) == 0 else dn[1]
            else:
                val = dn[1] if (x & 1) == 0 else dn[2]
            buf[y * w + x] = val
    return buf


# ---------------------------------------------------------------------------
# Section 1: Synthetic Dual-Illuminant DNG (E1 + E2 + E4)
# ---------------------------------------------------------------------------
def section_1_dual_illuminant_dng(tmp: Path):
    print("\n=== Section 1: Synthetic Dual-Illuminant DNG (E1 + E2 + E4) ===")
    w, h = 256, 192
    # Compute exact camera AsShotNeutral for D65 (6504 K) and StdA (2856 K) via ILCE ColorMatrix2 / ColorMatrix1
    xyz_d65 = [0.95047, 1.00000, 1.08883]
    xyz_a = [1.09850, 1.00000, 0.35585]
    n_d65_raw = mat3_mul_vec(flat_to_m3(ILCE_CM2), xyz_d65)
    n_d65 = tuple(v / n_d65_raw[1] for v in n_d65_raw)
    n_stda_raw = mat3_mul_vec(flat_to_m3(ILCE_CM1), xyz_a)
    n_stda = tuple(v / n_stda_raw[1] for v in n_stda_raw)

    dng_d65 = tmp / "synth_d65.dng"
    dng_stda = tmp / "synth_stda.dng"
    dng_ev0 = tmp / "synth_d65_ev0.dng"
    write_dual_illuminant_dng(dng_d65, w, h, build_skin_bayer(w, h, ILCE_FM2, n_d65, 0.35), n_d65, 0.35)
    write_dual_illuminant_dng(dng_stda, w, h, build_skin_bayer(w, h, ILCE_FM1, n_stda, 0.35), n_stda, 0.35)
    write_dual_illuminant_dng(dng_ev0, w, h, build_skin_bayer(w, h, ILCE_FM2, n_d65, 0.35), n_d65, 0.0)

    ref_ls = srgb_to_lab(*MACBETH_LIGHT_SKIN_SRGB)
    ref_ds = srgb_to_lab(*MACBETH_DARK_SKIN_SRGB)

    for label, dng_p in [("D65_6504K", dng_d65), ("StdA_2856K", dng_stda)]:
        out_p = tmp / f"out_{label}.png"
        rc, _, err = run([BT, "render", dng_p, out_p, "--no-grade-autoload", "--bpp", "16"])
        if rc != 0:
            check(f"E1_{label}_render", False, err)
            continue
        png = read_png_rgb_norm(out_p)
        ls_rgb = patch_mean_rgb(png, 32, 80, 96, 160)
        ds_rgb = patch_mean_rgb(png, 160, 80, 224, 160)
        for pname, rgb, ref in [("LightSkin", ls_rgb, ref_ls), ("DarkSkin", ds_rgb, ref_ds)]:
            L, a, b, C, hue = srgb_to_lab(*rgb)
            dh = abs(hue_diff_deg(hue, ref[4]))
            da = abs(a - ref[1])
            de = cie_de2000(L, a, b, ref[0], ref[1], ref[2])
            check(
                f"E1_{label}_{pname}",
                dh <= 1.5 and da <= 1.5 and de <= 2.5,
                f"Lab=({L:.2f},{a:.2f},{b:.2f},h={hue:.2f}°) vs ref=({ref[0]:.2f},{ref[1]:.2f},{ref[2]:.2f},h={ref[4]:.2f}°) |dh|={dh:.2f}° |da|={da:.2f} dE00={de:.2f}",
            )

    # E4: BaselineExposure +0.35 EV vs 0.0 EV ratio on linear mid-grey strip
    out_ev0 = tmp / "out_ev0.png"
    out_ev35 = tmp / "out_D65_6504K.png"
    rc, _, err = run([BT, "render", dng_ev0, out_ev0, "--no-grade-autoload", "--bpp", "16"])
    if rc == 0 and out_ev35.exists():
        p0 = patch_mean_rgb(read_png_rgb_norm(out_ev0), 64, 12, 192, 36)
        p35 = patch_mean_rgb(read_png_rgb_norm(out_ev35), 64, 12, 192, 36)
        y0 = 0.2126 * srgb_to_lin(p0[0]) + 0.7152 * srgb_to_lin(p0[1]) + 0.0722 * srgb_to_lin(p0[2])
        y35 = 0.2126 * srgb_to_lin(p35[0]) + 0.7152 * srgb_to_lin(p35[1]) + 0.0722 * srgb_to_lin(p35[2])
        ratio = y35 / max(y0, 1e-9)
        expected = 2.0 ** 0.35
        check("E4_baseline_exposure_applied", abs(ratio - expected) <= 0.04,
              f"linear_luma_ratio={ratio:.4f} (expected 2^0.35={expected:.4f})")
    else:
        check("E4_baseline_exposure_applied", False, err)

    # E2: temperature WB override on a StdA-lit scene whose AsShotNeutral was D65
    # Overriding temperature to StdA multipliers must re-interpolate FM1 (StdA) and
    # hit Macbeth skin within dE2000 <= 2.5, with fused == --no-fusion.
    dng_wrong_wb = tmp / "synth_stda_with_d65_tag.dng"
    write_dual_illuminant_dng(dng_wrong_wb, w, h, build_skin_bayer(w, h, ILCE_FM1, n_stda, 0.35), n_d65, 0.35)
    # temperature mul is normalized to G=1: mul_c = n_stda[1] / n_stda[c]
    wb_spec = tmp / "e2_wb.json"
    wb_spec.write_text(json.dumps({
        "version": 1,
        "ops": [{
            "op": "temperature", "enabled": True,
            "params": {"red": n_stda[1] / n_stda[0], "green": 1.0, "blue": n_stda[1] / n_stda[2]},
        }],
    }))
    out_e2_f = tmp / "out_e2_fused.png"
    out_e2_u = tmp / "out_e2_unfused.png"
    rc1, _, e1 = run([BT, "render", dng_wrong_wb, out_e2_f, "--no-grade-autoload", "--edit-json", wb_spec, "--bpp", "16"])
    rc2, _, e2 = run([BT, "render", dng_wrong_wb, out_e2_u, "--no-grade-autoload", "--edit-json", wb_spec, "--bpp", "16", "--no-fusion"])
    if rc1 == 0 and rc2 == 0:
        pf = read_png_rgb_norm(out_e2_f)
        pu = read_png_rgb_norm(out_e2_u)
        ls = srgb_to_lab(*patch_mean_rgb(pf, 32, 80, 96, 160))
        de = cie_de2000(ls[0], ls[1], ls[2], ref_ls[0], ref_ls[1], ref_ls[2])
        dh = abs(hue_diff_deg(ls[4], ref_ls[4]))
        md = max_png_diff_lsb(pf, pu)
        check("E2_temperature_override_reinterpolates_FM", de <= 2.5 and dh <= 1.5 and md <= 1,
              f"LightSkin dE00={de:.2f} |dh|={dh:.2f}° fused_vs_unfused_maxLSB={md}")
    else:
        check("E2_temperature_override_reinterpolates_FM", False, f"{e1} {e2}")

    # --- v0.8.2 Section 1b: DNG 1.4 Profile Tables, BaselineExposureOffset & DefaultBlackRender ---
    # (a) DefaultBlackRender = 1 (None) disables automatic viewing-flare toe -> exact linear Macbeth
    dng_dbr_none = tmp / "synth_d65_dbr_none.dng"
    write_dual_illuminant_dng(dng_dbr_none, w, h, build_skin_bayer(w, h, ILCE_FM2, n_d65, 0.35),
                              n_d65, 0.35, default_black_render=1)
    out_dbr_none = tmp / "out_dbr_none.png"
    rc_dn, _, e_dn = run([BT, "render", dng_dbr_none, out_dbr_none, "--no-grade-autoload", "--bpp", "16"])
    if rc_dn == 0:
        p_dn = read_png_rgb_norm(out_dbr_none)
        ls_dn = srgb_to_lab(*patch_mean_rgb(p_dn, 32, 80, 96, 160))
        ds_dn = srgb_to_lab(*patch_mean_rgb(p_dn, 160, 80, 224, 160))
        de_ls_dn = cie_de2000(ls_dn[0], ls_dn[1], ls_dn[2], ref_ls[0], ref_ls[1], ref_ls[2])
        de_ds_dn = cie_de2000(ds_dn[0], ds_dn[1], ds_dn[2], ref_ds[0], ref_ds[1], ref_ds[2])
        p_auto = read_png_rgb_norm(tmp / "out_D65_6504K.png")
        ds_auto = srgb_to_lab(*patch_mean_rgb(p_auto, 160, 80, 224, 160))
        check("V082_dng_default_black_render_none_vs_auto",
              de_ls_dn <= 0.35 and de_ds_dn <= 0.35 and ds_auto[1] > ds_dn[1] + 0.5,
              f"None LS_dE={de_ls_dn:.3f} DS_dE={de_ds_dn:.3f} (<=0.35); Auto DS a*={ds_auto[1]:.2f} > None {ds_dn[1]:.2f}")
    else:
        check("V082_dng_default_black_render_none_vs_auto", False, e_dn)

    # (b) BaselineExposureOffset (51109) adds cleanly to BaselineExposure (50730)
    dng_beo = tmp / "synth_beo.dng"
    write_dual_illuminant_dng(dng_beo, w, h, build_skin_bayer(w, h, ILCE_FM2, n_d65, 0.35),
                              n_d65, 0.20, baseline_ev_offset=0.15, default_black_render=1)
    out_beo = tmp / "out_beo.png"
    rc_beo, _, e_beo = run([BT, "render", dng_beo, out_beo, "--no-grade-autoload", "--bpp", "16"])
    if rc_beo == 0 and out_dbr_none.exists():
        md_beo = max_png_diff_lsb(read_png_rgb_norm(out_beo), read_png_rgb_norm(out_dbr_none))
        check("V082_dng_baseline_exposure_offset", md_beo <= 2,
              f"BE=0.20+BEO=0.15 vs BE=0.35 max_16bit_LSB={md_beo} (<=2)")
    else:
        check("V082_dng_baseline_exposure_offset", False, e_beo)

    # (c) Dual-illuminant ProfileHueSatMapData1/2 + fused == --no-fusion == general colorin_f4 parity
    # Table dims (6 hue, 2 sat, 1 val): sat=0 identity, sat=1 applies illuminant-specific hue/sat shift.
    def make_hsv_table(dh_deg, sat_scale, val_scale=1.0):
        arr = []
        for _v in range(1):
            for _h in range(6):
                arr.extend([0.0, 1.0, 1.0])           # sat=0: neutral stays neutral
                arr.extend([dh_deg, sat_scale, val_scale])  # sat=1: shift
        return arr

    hsm_d1 = make_hsv_table(+15.0, 1.15, 1.0)  # StdA (illuminant 1)
    hsm_d2 = make_hsv_table(-12.0, 0.85, 1.0)  # D65  (illuminant 2)
    dng_hsm_d65 = tmp / "synth_hsm_d65.dng"
    dng_hsm_stda = tmp / "synth_hsm_stda.dng"
    write_dual_illuminant_dng(dng_hsm_d65, w, h, build_skin_bayer(w, h, ILCE_FM2, n_d65, 0.35),
                              n_d65, 0.35, default_black_render=1,
                              hsm_dims=(6, 2, 1), hsm_data1=hsm_d1, hsm_data2=hsm_d2, hsm_encoding=0)
    write_dual_illuminant_dng(dng_hsm_stda, w, h, build_skin_bayer(w, h, ILCE_FM1, n_stda, 0.35),
                              n_stda, 0.35, default_black_render=1,
                              hsm_dims=(6, 2, 1), hsm_data1=hsm_d1, hsm_data2=hsm_d2, hsm_encoding=0)
    # Multi-instance exposure (0 EV + 0 EV) forces general path (`colorin_f4`) for 3-way parity!
    gen_path_spec = tmp / "force_general_colorin.json"
    gen_path_spec.write_text(json.dumps({
        "version": 1,
        "ops": [
            {"op": "exposure", "instance": 0, "enabled": True, "params": {"exposure": 0.0}},
            {"op": "exposure", "instance": 1, "enabled": True, "params": {"exposure": 0.0}},
        ],
    }))
    o_hd65_f, o_hd65_u, o_hd65_g = tmp / "hsm_d65_f.png", tmp / "hsm_d65_u.png", tmp / "hsm_d65_g.png"
    o_ha_f = tmp / "hsm_stda_f.png"
    r1, _, er1 = run([BT, "render", dng_hsm_d65, o_hd65_f, "--no-grade-autoload", "--bpp", "16"])
    r2, _, er2 = run([BT, "render", dng_hsm_d65, o_hd65_u, "--no-grade-autoload", "--bpp", "16", "--no-fusion"])
    r3, _, er3 = run([BT, "render", dng_hsm_d65, o_hd65_g, "--no-grade-autoload", "--edit-json", gen_path_spec, "--bpp", "16"])
    r4, _, er4 = run([BT, "render", dng_hsm_stda, o_ha_f, "--no-grade-autoload", "--bpp", "16"])
    if r1 == 0 and r2 == 0 and r3 == 0 and r4 == 0:
        pf, pu, pg, pa = [read_png_rgb_norm(p) for p in (o_hd65_f, o_hd65_u, o_hd65_g, o_ha_f)]
        ls_d65 = srgb_to_lab(*patch_mean_rgb(pf, 32, 80, 96, 160))
        ls_stda = srgb_to_lab(*patch_mean_rgb(pa, 32, 80, 96, 160))
        dh_d65 = hue_diff_deg(ls_d65[4], ref_ls[4])
        dh_stda = hue_diff_deg(ls_stda[4], ref_ls[4])
        md_fu = max_png_diff_lsb(pf, pu)
        md_fg = max_png_diff_lsb(pf, pg)
        check("V082_dng_profile_hue_sat_map_dual_illuminant",
              dh_d65 < -3.0 and dh_stda > 3.0 and ls_stda[3] > ls_d65[3] + 1.5 and md_fu <= 1 and md_fg <= 1,
              f"D65(Data2) dh={dh_d65:+.2f}° C={ls_d65[3]:.2f}; StdA(Data1) dh={dh_stda:+.2f}° C={ls_stda[3]:.2f}; fuse_u_LSB={md_fu} fuse_gen_LSB={md_fg}")
    else:
        check("V082_dng_profile_hue_sat_map_dual_illuminant", False, f"{er1} {er2} {er3} {er4}")

    # (d) ProfileLookTable (sRGB encoding) + ProfileToneCurve + 3-way fused/unfused/general parity
    look_tbl = make_hsv_table(0.0, 1.12, 1.0)
    tc_xy = [0.0, 0.0, 0.25, 0.34, 0.50, 0.62, 0.75, 0.84, 1.0, 1.0]
    dng_ltc = tmp / "synth_look_tc.dng"
    write_dual_illuminant_dng(dng_ltc, w, h, build_skin_bayer(w, h, ILCE_FM2, n_d65, 0.35),
                              n_d65, 0.35, look_dims=(6, 2, 1), look_data=look_tbl, look_encoding=1,
                              tone_curve_xy=tc_xy)
    o_ltc_f, o_ltc_u, o_ltc_g = tmp / "ltc_f.png", tmp / "ltc_u.png", tmp / "ltc_g.png"
    r1, _, er1 = run([BT, "render", dng_ltc, o_ltc_f, "--no-grade-autoload", "--bpp", "16"])
    r2, _, er2 = run([BT, "render", dng_ltc, o_ltc_u, "--no-grade-autoload", "--bpp", "16", "--no-fusion"])
    r3, _, er3 = run([BT, "render", dng_ltc, o_ltc_g, "--no-grade-autoload", "--edit-json", gen_path_spec, "--bpp", "16"])
    if r1 == 0 and r2 == 0 and r3 == 0:
        pf, pu, pg = [read_png_rgb_norm(p) for p in (o_ltc_f, o_ltc_u, o_ltc_g)]
        # Mid-grey strip (0.18 linear -> sRGB 0.461 -> tone curve lifts ~+0.12 in sRGB -> ~0.58 sRGB)
        gy_ltc = patch_mean_rgb(pf, 64, 12, 192, 36)
        gy_base = patch_mean_rgb(read_png_rgb_norm(out_dbr_none), 64, 12, 192, 36)
        ls_ltc = srgb_to_lab(*patch_mean_rgb(pf, 32, 80, 96, 160))
        md_fu = max_png_diff_lsb(pf, pu)
        md_fg = max_png_diff_lsb(pf, pg)
        check("V082_dng_profile_look_table_and_tone_curve",
              (gy_ltc[1] - gy_base[1]) > 0.08 and ls_ltc[0] > ref_ls[0] + 6.0 and md_fu <= 1 and md_fg <= 1,
              f"grey_sRGB {gy_base[1]:.3f}->{gy_ltc[1]:.3f} LightSkin L*={ls_ltc[0]:.1f} (base {ref_ls[0]:.1f}) fuse_u_LSB={md_fu} fuse_gen_LSB={md_fg}")
    else:
        check("V082_dng_profile_look_table_and_tone_curve", False, f"{er1} {er2} {er3}")

    # (e) B1 Torture Regression: corrupt NaN/Inf/non-monotonic/extreme DNG 1.4 profile tables
    # Reproduces the exact R1 cold review exploit (NaN ProfileHueSatMapData1 + DefaultBlackRender=1
    # previously produced nan_count=49152/49152 on -ffast-math builds) across fused & --no-fusion.
    base_bayer = build_skin_bayer(w, h, ILCE_FM2, n_d65, 0.35)
    p_base_dn = read_png_rgb_norm(out_dbr_none) if out_dbr_none.exists() else None
    nan_lut = make_hsv_table(float("nan"), 1.0, 1.0)
    inf_lut = make_hsv_table(0.0, float("inf"), float("nan"))
    extreme_lut = make_hsv_table(1e38, 1e38, 1e38)
    nan_tc = [0.0, 0.0, float("nan"), 0.5, 1.0, 1.0]
    bad_mono_tc = [0.0, 0.0, 0.7, 0.7, 0.4, 0.8, 1.0, 1.0]

    torture_cases = [
        ("nan_hsm", {"hsm_dims": (6, 2, 1), "hsm_data1": nan_lut, "hsm_encoding": 0}, True),
        ("nan_look", {"look_dims": (6, 2, 1), "look_data": inf_lut, "look_encoding": 0}, True),
        ("nan_tc", {"tone_curve_xy": nan_tc}, True),
        ("nonmono_tc", {"tone_curve_xy": bad_mono_tc}, True),
        ("extreme_hsm", {"hsm_dims": (6, 2, 1), "hsm_data1": extreme_lut, "hsm_encoding": 0}, False),
    ]
    for tname, kwargs, expect_baseline_match in torture_cases:
        tdng = tmp / f"torture_{tname}.dng"
        write_dual_illuminant_dng(tdng, w, h, base_bayer, n_d65, 0.35, default_black_render=1, **kwargs)
        of = tmp / f"torture_{tname}_f.png"
        ou = tmp / f"torture_{tname}_u.png"
        rf, out_f, err_f = run([BT, "render", tdng, of, "--no-grade-autoload", "--bpp", "16", "--log-json"])
        ru, out_u, err_u = run([BT, "render", tdng, ou, "--no-grade-autoload", "--bpp", "16", "--log-json", "--no-fusion"])
        if rf != 0 or ru != 0:
            check(f"V082_b1_torture_{tname}", False, f"rc=({rf},{ru}) {err_f} {err_u}")
            continue
        jf = json.loads(out_f.strip().splitlines()[-1])
        ju = json.loads(out_u.strip().splitlines()[-1])
        nan_f, inf_f = jf["audit"]["nan_count"], jf["audit"]["inf_count"]
        nan_u, inf_u = ju["audit"]["nan_count"], ju["audit"]["inf_count"]
        pf = read_png_rgb_norm(of)
        pu = read_png_rgb_norm(ou)
        ls_f = patch_mean_rgb(pf, 32, 80, 96, 160)
        non_black = (ls_f[0] + ls_f[1] + ls_f[2]) / 3.0 > 0.25
        md_fu = max_png_diff_lsb(pf, pu)
        md_base = max_png_diff_lsb(pf, p_base_dn) if (expect_baseline_match and p_base_dn is not None) else 0
        ok = (nan_f == 0 and inf_f == 0 and nan_u == 0 and inf_u == 0 and
              non_black and md_fu <= 1 and (not expect_baseline_match or md_base <= 1))
        check(
            f"V082_b1_torture_{tname}",
            ok,
            f"fused(nan={nan_f},inf={inf_f}) unfused(nan={nan_u},inf={inf_u}) "
            f"LS_rgb=({ls_f[0]:.3f},{ls_f[1]:.3f},{ls_f[2]:.3f}) fuse_u_LSB={md_fu}"
            + (f" base_LSB={md_base}" if expect_baseline_match else ""),
        )


# ---------------------------------------------------------------------------
# Section 2: AgX Exposure Sweep (-1.0..+1.5 EV, E3)
# ---------------------------------------------------------------------------
def section_2_agx_exposure_sweep(tmp: Path):
    print("\n=== Section 2: AgX Exposure Sweep (E3) ===")
    w, h = 128, 64
    rgb = bytearray()
    ls8 = [int(round(c * 255)) for c in MACBETH_LIGHT_SKIN_SRGB]
    ds8 = [int(round(c * 255)) for c in MACBETH_DARK_SKIN_SRGB]
    for _y in range(h):
        for x in range(w):
            rgb.extend(ls8 if x < w // 2 else ds8)
    src = tmp / "skin_patches.png"
    write_png8_rgb(src, w, h, bytes(rgb))

    ref_ls = srgb_to_lab(*MACBETH_LIGHT_SKIN_SRGB)
    ref_ds = srgb_to_lab(*MACBETH_DARK_SKIN_SRGB)

    max_dh_ls = max_dh_ds = 0.0
    ab_p05_ls = ab_p05_ds = 0.0
    max_surge_a_pct = -999.0
    max_surge_c_pct = -999.0
    da_ev0_ls = da_ev0_ds = 0.0
    max_fuse_diff = 0

    for ev in [-1.0, -0.5, 0.0, 0.5, 1.0, 1.5]:
        sp = tmp / f"agx_{ev:+.1f}.json"
        sp.write_text(json.dumps({
            "version": 1,
            "ops": [
                {"op": "exposure", "enabled": True, "params": {"exposure": ev}},
                {"op": "agx", "enabled": True, "params": {}},
            ],
        }))
        of = tmp / f"agx_{ev:+.1f}_f.png"
        ou = tmp / f"agx_{ev:+.1f}_u.png"
        rc1, _, e1 = run([BT, "render", src, of, "--no-grade-autoload", "--edit-json", sp])
        rc2, _, e2 = run([BT, "render", src, ou, "--no-grade-autoload", "--edit-json", sp, "--no-fusion"])
        assert rc1 == 0 and rc2 == 0, f"{e1} {e2}"
        pf = read_png_rgb_norm(of)
        pu = read_png_rgb_norm(ou)
        max_fuse_diff = max(max_fuse_diff, max_png_diff_lsb(pf, pu))
        ls = srgb_to_lab(*patch_mean_rgb(pf, 12, 12, 52, 52))
        ds = srgb_to_lab(*patch_mean_rgb(pf, 76, 12, 116, 52))
        if -1.0 <= ev <= 1.0:
            max_dh_ls = max(max_dh_ls, abs(hue_diff_deg(ls[4], ref_ls[4])))
            max_dh_ds = max(max_dh_ds, abs(hue_diff_deg(ds[4], ref_ds[4])))
        if abs(ev - 0.5) < 1e-6:
            ab_p05_ls = ls[1] / max(ls[2], 1e-6)
            ab_p05_ds = ds[1] / max(ds[2], 1e-6)
        if ev <= 0.0 + 1e-6:
            # Compare against linear-exposure baseline at the same EV to catch midtone red surge!
            sp_lin = tmp / f"lin_{ev:+.1f}.json"
            sp_lin.write_text(json.dumps({"version": 1, "ops": [{"op": "exposure", "enabled": True, "params": {"exposure": ev}}]}))
            ol = tmp / f"lin_{ev:+.1f}.png"
            run([BT, "render", src, ol, "--no-grade-autoload", "--edit-json", sp_lin])
            pl = read_png_rgb_norm(ol)
            ls_lin = srgb_to_lab(*patch_mean_rgb(pl, 12, 12, 52, 52))
            ds_lin = srgb_to_lab(*patch_mean_rgb(pl, 76, 12, 116, 52))
            for cur, base in [(ls, ls_lin), (ds, ds_lin)]:
                max_surge_a_pct = max(max_surge_a_pct, 100.0 * (cur[1] - base[1]) / max(base[1], 1e-6))
                max_surge_c_pct = max(max_surge_c_pct, 100.0 * (cur[3] - base[3]) / max(base[3], 1e-6))
        if abs(ev) < 1e-6:
            da_ev0_ls = abs(ls[1] - ref_ls[1])
            da_ev0_ds = abs(ds[1] - ref_ds[1])

    check("E3_agx_highlight_hue_stability",
          max_dh_ls <= 2.5 and max_dh_ds <= 2.5 and ab_p05_ls >= 0.65 and ab_p05_ds >= 0.65,
          f"max|dh|[-1..+1EV] LS={max_dh_ls:.2f}° DS={max_dh_ds:.2f}° (<=2.5°); +0.5EV a*/b* LS={ab_p05_ls:.3f} DS={ab_p05_ds:.3f} (>=0.65)")
    check("E3_agx_no_midtone_shadow_red_surge",
          max_surge_a_pct <= 15.0 and max_surge_c_pct <= 15.0 and da_ev0_ls <= 2.5 and da_ev0_ds <= 2.5,
          f"max_surge[-1..0EV] da/a={max_surge_a_pct:+.1f}% dC/C={max_surge_c_pct:+.1f}% (<=+15%); 0EV |da| LS={da_ev0_ls:.2f} DS={da_ev0_ds:.2f} (<=2.5)")
    check("E3_agx_fused_matches_unfused", max_fuse_diff == 0, f"max_8bit_LSB={max_fuse_diff}")

    # v0.8.2 AgX skin chroma/lightness preservation (must NOT desaturate/darken dark/mid skin
    # below neutral by 6-17% like v0.8.1 did, AND must still honor explicit look_saturation=0!)
    min_agx_dL = 999.0
    min_agx_da_ls_pct = 999.0
    min_agx_da_ds_pct = 999.0
    for ev in [-0.5, 0.0]:
        pf = read_png_rgb_norm(tmp / f"agx_{ev:+.1f}_f.png")
        pl = read_png_rgb_norm(tmp / f"lin_{ev:+.1f}.png")
        ls_cur = srgb_to_lab(*patch_mean_rgb(pf, 12, 12, 52, 52))
        ls_base = srgb_to_lab(*patch_mean_rgb(pl, 12, 12, 52, 52))
        ds_cur = srgb_to_lab(*patch_mean_rgb(pf, 76, 12, 116, 52))
        ds_base = srgb_to_lab(*patch_mean_rgb(pl, 76, 12, 116, 52))
        min_agx_dL = min(min_agx_dL, ls_cur[0] - ls_base[0], ds_cur[0] - ds_base[0])
        min_agx_da_ls_pct = min(min_agx_da_ls_pct, 100.0 * (ls_cur[1] - ls_base[1]) / max(ls_base[1], 1e-6))
        min_agx_da_ds_pct = min(min_agx_da_ds_pct, 100.0 * (ds_cur[1] - ds_base[1]) / max(ds_base[1], 1e-6))
    sp_bw = tmp / "agx_bw.json"
    sp_bw.write_text(json.dumps({"version": 1, "ops": [{"op": "agx", "enabled": True, "params": {"look_saturation": 0.0}}]}))
    o_bw = tmp / "agx_bw.png"
    rc_bw, _, e_bw = run([BT, "render", src, o_bw, "--no-grade-autoload", "--edit-json", sp_bw])
    c_bw = srgb_to_lab(*patch_mean_rgb(read_png_rgb_norm(o_bw), 12, 12, 52, 52))[3] if rc_bw == 0 else 99.0
    check("V082_agx_preserves_skin_chroma_and_honors_look_sat_zero",
          rc_bw == 0 and min_agx_dL >= -1.0 and min_agx_da_ds_pct >= 0.0 and min_agx_da_ls_pct >= -5.5 and c_bw < 0.5,
          f"min_dL[-0.5..0EV]={min_agx_dL:+.2f} (>=-1.0) DS_min_da%={min_agx_da_ds_pct:+.1f}% (>=0%) LS_min_da%={min_agx_da_ls_pct:+.1f}% (>=-5.5%) look_sat=0 C*={c_bw:.3f} (<0.5)")

    # v0.8.1 .btgrade backward compatibility: explicit saved v0.8.1 AgX params preserved verbatim
    v081_grade = tmp / "legacy_v081.btgrade"
    v081_grade.write_text(json.dumps({
        "format": "blazingtable-grade",
        "version": 1,
        "ops": [{
            "op": "agx", "instance": 0, "enabled": True,
            "params": {
                "curve_contrast_around_pivot": 3.0,
                "curve_pivot_y_linear_output": 0.18,
                "look_original_hue_mix_ratio": 0.6,
                "look_chroma_gain_limit": 0.25,
            },
        }],
    }))
    rc_dg, out_dg, err_dg = run([BT, "render", "--dump-grade-json", v081_grade])
    if rc_dg == 0:
        agx_p = next((o["params"] for o in json.loads(out_dg)["ops"] if o["op"] == "agx"), {})
        ok_compat = (
            abs(agx_p.get("curve_contrast_around_pivot", 0) - 3.0) < 1e-4
            and abs(agx_p.get("curve_pivot_y_linear_output", 0) - 0.18) < 1e-4
            and abs(agx_p.get("look_original_hue_mix_ratio", 0) - 0.6) < 1e-4
            and abs(agx_p.get("look_chroma_gain_limit", 0) - 0.25) < 1e-4
        )
        check("V082_btgrade_v081_agx_backward_compat", ok_compat, f"dumped={agx_p}")
    else:
        check("V082_btgrade_v081_agx_backward_compat", False, err_dg)


# ---------------------------------------------------------------------------
# Section 3: Perceptual Grading & Gamut Compression (E5 + E6 + E7)
# ---------------------------------------------------------------------------
def section_3_perceptual_grading_and_gamut(tmp: Path):
    print("\n=== Section 3: Perceptual Grading & Gamut Compression (E5 + E6 + E7) ===")
    w, h = 128, 64
    ls8 = [int(round(c * 255)) for c in MACBETH_LIGHT_SKIN_SRGB]
    ds8 = [int(round(c * 255)) for c in MACBETH_DARK_SKIN_SRGB]
    rgb = bytearray()
    for _y in range(h):
        for x in range(w):
            rgb.extend(ls8 if x < w // 2 else ds8)
    skin_png = tmp / "e5_skin.png"
    write_png8_rgb(skin_png, w, h, bytes(rgb))

    # E5a: colorbalancergb saturation hue-linearity (0.5x..1.8x -> saturation_global -0.5..+0.8)
    ref_ls = srgb_to_lab(*MACBETH_LIGHT_SKIN_SRGB)
    ref_ds = srgb_to_lab(*MACBETH_DARK_SKIN_SRGB)
    max_dh = 0.0
    max_fuse_e5 = 0
    for sg in [-0.5, -0.25, 0.3, 0.5, 0.8]:
        sp = tmp / f"e5_sat_{sg:+.2f}.json"
        sp.write_text(json.dumps({"version": 1, "ops": [
            {"op": "colorbalancergb", "enabled": True, "params": {"saturation_global": sg, "saturation_formula": 1}},
        ]}))
        of, ou = tmp / f"e5_{sg:+.2f}_f.png", tmp / f"e5_{sg:+.2f}_u.png"
        run([BT, "render", skin_png, of, "--no-grade-autoload", "--edit-json", sp, "--bpp", "16"])
        run([BT, "render", skin_png, ou, "--no-grade-autoload", "--edit-json", sp, "--bpp", "16", "--no-fusion"])
        pf, pu = read_png_rgb_norm(of), read_png_rgb_norm(ou)
        max_fuse_e5 = max(max_fuse_e5, max_png_diff_lsb(pf, pu))
        ls = srgb_to_lab(*patch_mean_rgb(pf, 12, 12, 52, 52))
        ds = srgb_to_lab(*patch_mean_rgb(pf, 76, 12, 116, 52))
        max_dh = max(max_dh, abs(hue_diff_deg(ls[4], ref_ls[4])), abs(hue_diff_deg(ds[4], ref_ds[4])))
    check("E5a_colorbalancergb_sat_hue_linearity", max_dh <= 1.0 and max_fuse_e5 <= 1,
          f"max|dh_Lab|={max_dh:.3f}° (<=1.0°) fused_vs_unfused_16bit_LSB={max_fuse_e5}")

    # E5b: hue_angle non-zero Oklab rotation (~+20°)
    sp_hue = tmp / "e5_hue.json"
    sp_hue.write_text(json.dumps({"version": 1, "ops": [
        {"op": "colorbalancergb", "enabled": True, "params": {"hue_angle": 20.0, "saturation_formula": 1}},
    ]}))
    of, ou = tmp / "e5_hue_f.png", tmp / "e5_hue_u.png"
    run([BT, "render", skin_png, of, "--no-grade-autoload", "--edit-json", sp_hue, "--bpp", "16"])
    run([BT, "render", skin_png, ou, "--no-grade-autoload", "--edit-json", sp_hue, "--bpp", "16", "--no-fusion"])
    pf, pu = read_png_rgb_norm(of), read_png_rgb_norm(ou)
    ls_rot = patch_mean_rgb(pf, 12, 12, 52, 52)
    # Measure in Oklab (where hue_angle rotates directly)
    def srgb_to_ok(rgb3):
        lin = [srgb_to_lin(c) for c in rgb3]
        xyz = mat3_mul_vec(SRGB_TO_XYZ_D65, lin)
        r20 = mat3_mul_vec(XYZ_D65_TO_REC2020, xyz)
        return rec2020_lin_to_oklab(*r20)
    dh_ok = hue_diff_deg(srgb_to_ok(ls_rot)[4], srgb_to_ok(MACBETH_LIGHT_SKIN_SRGB)[4])
    check("E5b_colorbalancergb_hue_angle_wired", 18.0 <= dh_ok <= 22.0 and max_png_diff_lsb(pf, pu) <= 1,
          f"Oklab dh={dh_ok:+.2f}° (target +20°) fused_diff={max_png_diff_lsb(pf, pu)}")

    # E5c: cb_tint_vec luminance neutrality on mid-grey
    grey_png = tmp / "e5_grey.png"
    write_png8_rgb(grey_png, 64, 64, bytes([128, 128, 128] * (64 * 64)))
    y_ref = srgb_to_lin(128 / 255.0)
    max_dy = 0.0
    for hdeg in [0.0, 30.0, 120.0, 240.0]:
        sp_t = tmp / f"e5_tint_{int(hdeg)}.json"
        sp_t.write_text(json.dumps({"version": 1, "ops": [
            {"op": "colorbalancergb", "enabled": True, "params": {"global_C": 0.08, "global_H": hdeg}},
        ]}))
        ot = tmp / f"e5_tint_{int(hdeg)}.png"
        run([BT, "render", grey_png, ot, "--no-grade-autoload", "--edit-json", sp_t, "--bpp", "16"])
        r, g, b = patch_mean_rgb(read_png_rgb_norm(ot), 16, 16, 48, 48)
        y_out = 0.2126729 * srgb_to_lin(r) + 0.7151522 * srgb_to_lin(g) + 0.0721750 * srgb_to_lin(b)
        max_dy = max(max_dy, abs(y_out - y_ref) / y_ref)
    check("E5c_colorbalancergb_tint_luma_neutral", max_dy < 0.005, f"max|dY/Y|={max_dy:.5f} (<0.005)")

    # E6: colorequal Oklab skin band separation + neutral identity
    sp_yel = tmp / "e6_yel.json"
    sp_yel.write_text(json.dumps({"version": 1, "ops": [{"op": "colorequal", "enabled": True, "params": {"sat_yellow": 0.2}}]}))
    sp_org = tmp / "e6_org.json"
    sp_org.write_text(json.dumps({"version": 1, "ops": [{"op": "colorequal", "enabled": True, "params": {"sat_orange": 0.2}}]}))
    sp_neu = tmp / "e6_neu.json"
    sp_neu.write_text(json.dumps({"version": 1, "ops": [{"op": "colorequal", "enabled": True, "params": {}}]}))
    o_base, o_yel, o_yel_u, o_org, o_neu = [tmp / f"e6_{k}.png" for k in ["base", "yel", "yel_u", "org", "neu"]]
    run([BT, "render", skin_png, o_base, "--no-grade-autoload", "--bpp", "16"])
    run([BT, "render", skin_png, o_yel, "--no-grade-autoload", "--edit-json", sp_yel, "--bpp", "16"])
    run([BT, "render", skin_png, o_yel_u, "--no-grade-autoload", "--edit-json", sp_yel, "--bpp", "16", "--no-fusion"])
    run([BT, "render", skin_png, o_org, "--no-grade-autoload", "--edit-json", sp_org, "--bpp", "16"])
    run([BT, "render", skin_png, o_neu, "--no-grade-autoload", "--edit-json", sp_neu, "--bpp", "16"])
    pb = read_png_rgb_norm(o_base)
    py = read_png_rgb_norm(o_yel)
    pyu = read_png_rgb_norm(o_yel_u)
    po = read_png_rgb_norm(o_org)
    pn = read_png_rgb_norm(o_neu)
    c_base = srgb_to_lab(*patch_mean_rgb(pb, 12, 12, 52, 52))[3]
    c_yel = srgb_to_lab(*patch_mean_rgb(py, 12, 12, 52, 52))[3]
    c_org = srgb_to_lab(*patch_mean_rgb(po, 12, 12, 52, 52))[3]
    yel_bleed_pct = 100.0 * abs(c_base - c_yel) / max(c_base, 1e-6)
    org_drop_pct = 100.0 * (c_base - c_org) / max(c_base, 1e-6)
    neu_diff = max_png_diff_lsb(pb, pn)
    fuse_e6 = max_png_diff_lsb(py, pyu)
    check("E6_colorequal_oklab_skin_separation",
          yel_bleed_pct < 5.0 and org_drop_pct > 40.0 and neu_diff == 0 and fuse_e6 <= 1,
          f"yellow_bleed={yel_bleed_pct:.2f}% (<5%) orange_drop={org_drop_pct:.1f}% (>40%) neutral_LSB={neu_diff} fuse_LSB={fuse_e6}")

    # E7: colorout out-of-gamut warm skin (Rec2020 [0.80, 0.42, 0.22] -> sRGB R > 1.0)
    # Build an 8-bit/16-bit image at 0.5x of target and push +1.0 EV in Rec2020 so
    # linear Rec2020 reaches exact [0.80, 0.42, 0.22] before colorout!
    r20_target = [0.80, 0.42, 0.22]
    # Scale by 0.25 -> Rec2020 [0.20, 0.105, 0.055], convert to sRGB (well inside [0,1]),
    # then apply exposure +2.0 EV (4.0x) inside Rec2020!
    r20_q = [v * 0.25 for v in r20_target]
    srgb_q_lin = mat3_mul_vec(XYZ_D65_TO_SRGB, mat3_mul_vec(REC2020_TO_XYZ_D65, r20_q))
    srgb_q16 = [int(round(lin_to_srgb(c) * 65535)) for c in srgb_q_lin]
    # Also include an in-gamut patch (sRGB 0.55, 0.42, 0.35) and a Y>=1 patch
    ig16 = [int(round(0.55 * 65535)), int(round(0.42 * 65535)), int(round(0.35 * 65535))]
    rows16 = []
    for _y in range(64):
        row = []
        for x in range(128):
            row.extend(srgb_q16 if x < 64 else ig16)
        rows16.append(row)
    e7_src = tmp / "e7_src.png"
    write_png16_rgb(e7_src, 128, 64, rows16)

    sp_e7 = tmp / "e7_ev2.json"
    sp_e7.write_text(json.dumps({"version": 1, "ops": [{"op": "exposure", "enabled": True, "params": {"exposure": 2.0}}]}))
    o_e7_f, o_e7_u = tmp / "e7_f.png", tmp / "e7_u.png"
    run([BT, "render", e7_src, o_e7_f, "--no-grade-autoload", "--edit-json", sp_e7, "--bpp", "16"])
    run([BT, "render", e7_src, o_e7_u, "--no-grade-autoload", "--edit-json", sp_e7, "--bpp", "16", "--no-fusion"])
    pf7, pu7 = read_png_rgb_norm(o_e7_f), read_png_rgb_norm(o_e7_u)
    out_oog_srgb = patch_mean_rgb(pf7, 12, 12, 52, 52)
    out_oog_lin = [srgb_to_lin(c) for c in out_oog_srgb]
    out_oog_r20 = mat3_mul_vec(XYZ_D65_TO_REC2020, mat3_mul_vec(SRGB_TO_XYZ_D65, out_oog_lin))
    ok_ref = rec2020_lin_to_oklab(*r20_target)
    ok_out = rec2020_lin_to_oklab(*out_oog_r20)
    dh_ok7 = abs(hue_diff_deg(ok_out[4], ok_ref[4]))
    y_ref7 = 0.2627002 * r20_target[0] + 0.6779981 * r20_target[1] + 0.0593017 * r20_target[2]
    y_out7 = 0.2126729 * out_oog_lin[0] + 0.7151522 * out_oog_lin[1] + 0.0721750 * out_oog_lin[2]
    dy7 = abs(y_out7 - y_ref7)
    fuse_e7 = max_png_diff_lsb(pf7, pu7)
    check("E7_colorout_gamut_compress_oog_skin", dh_ok7 <= 1.0 and dy7 < 0.005 and fuse_e7 <= 1,
          f"|dh_Oklab|={dh_ok7:.3f}° (<=1.0°) |dY|={dy7:.5f} (<0.005) fuse_16bit_LSB={fuse_e7}")

    # E7 in-gamut bit-exactness (0 EV neutral round-trip)
    o_ig = tmp / "e7_ig.png"
    run([BT, "render", e7_src, o_ig, "--no-grade-autoload", "--bpp", "16"])
    pig = read_png_rgb_norm(o_ig)
    ig_out = patch_mean_rgb(pig, 76, 12, 116, 52)
    max_ig_err = max(abs(ig_out[i] - ig16[i] / 65535.0) * 65535.0 for i in range(3))
    check("E7_colorout_in_gamut_bit_exact", max_ig_err <= 2.0,
          f"in_gamut_err={max_ig_err:.2f}/65535 LSB (<=2)")


# ---------------------------------------------------------------------------
# Section 4: E8 AI Mask Validation & Orientation 1/3/6/8 Placement
# ---------------------------------------------------------------------------
def section_4_e8_ai_mask(tmp: Path):
    print("\n=== Section 4: E8 AI Mask Validation & EXIF 1/3/6/8 Placement ===")
    expected_modes = {"subject", "background", "sky", "skin", "hair", "eyes", "teeth", "clothes", "point", "box", "text", "exemplar"}

    rc_sm, out_sm, _ = run([BT, "schema", "masks"])
    sm = json.loads(out_sm) if rc_sm == 0 else {}
    advertised_mask_modes = set(sm.get("ai", {}).get("modes", []))
    check("E8a_schema_masks_advertises_canonical_modes",
          rc_sm == 0 and advertised_mask_modes == expected_modes,
          f"modes={sorted(advertised_mask_modes)}")

    rc_so, out_so, _ = run([BT, "schema", "ops"])
    so = json.loads(out_so) if rc_so == 0 else {}
    ai_op = so.get("ai_mask", {}) if isinstance(so, dict) else {}
    mode_p = ai_op.get("params", {}).get("mode", {}) if isinstance(ai_op, dict) else {}
    advertised_op_modes = set(mode_p.get("allowed", []))
    check("E8b_schema_ops_ai_mask_allowed_matches",
          rc_so == 0 and advertised_op_modes == expected_modes,
          f"allowed={sorted(advertised_op_modes)}")

    # Reject unknown ai.mode in BOTH CLI (--edit-json) AND agent grade.validate
    bad_mask_spec = tmp / "bad_ai_mask.json"
    bad_mask_spec.write_text(json.dumps({
        "version": 1,
        "ops": [{
            "op": "exposure", "enabled": True, "params": {"exposure": 0.5},
            "mask": {"ai": {"mode": "nonexistent_mode"}},
        }],
    }))
    bad_op_spec = tmp / "bad_ai_op.json"
    bad_op_spec.write_text(json.dumps({
        "version": 1,
        "ops": [{"op": "ai_mask", "enabled": True, "params": {"mode": "nonexistent_mode"}}],
    }))
    tiny_png = tmp / "tiny.png"
    write_png8_rgb(tiny_png, 32, 32, bytes([128, 128, 128] * (32 * 32)))
    rc_bm, out_bm, err_bm = run([BT, "render", tiny_png, tmp / "bad1.png", "--no-grade-autoload", "--edit-json", bad_mask_spec])
    rc_bo, out_bo, err_bo = run([BT, "render", tiny_png, tmp / "bad2.png", "--no-grade-autoload", "--edit-json", bad_op_spec])
    check("E8c_cli_rejects_unknown_ai_mode",
          rc_bm != 0 and rc_bo != 0 and "UNKNOWN_AI_MODE" in (out_bm + err_bm) and "UNKNOWN_AI_MODE" in (out_bo + err_bo),
          f"mask_rc={rc_bm} op_rc={rc_bo}")

    # Agent grade.validate rejection (both mask.ai.mode AND standalone ai_mask op)
    rpc_lines = "\n".join([
        json.dumps({"id": 1, "method": "doc.open", "params": {"doc": "e8", "path": str(tiny_png)}}),
        json.dumps({"id": 10, "method": "grade.apply", "params": {
            "doc": "e8", "expect_head": "*", "ops": [],
        }}),
        json.dumps({"id": 2, "method": "grade.validate", "params": {
            "doc": "e8",
            "ops": [{
                "op": "exposure", "instance": 0, "enabled": True,
                "params": {"exposure": 0.5},
                "mask": {"ai": {"mode": "nonexistent_mode"}},
            }],
        }}),
        json.dumps({"id": 3, "method": "grade.validate", "params": {
            "doc": "e8",
            "ops": [{"op": "ai_mask", "instance": 0, "enabled": True, "params": {"mode": "nonexistent_mode"}}],
        }}),
    ]) + "\n"
    rc_gv, out_gv, err_gv = run([BT, "agent", "--store", str(tmp / "e8_store"), "--rpc-file", "-"], stdin_data=rpc_lines)
    resps = [json.loads(line) for line in out_gv.strip().splitlines() if line.strip().startswith("{")]
    r_mask = next((r for r in resps if r.get("id") == 2), {})
    r_op = next((r for r in resps if r.get("id") == 3), {})
    m_rej = (r_mask.get("result", {}).get("valid") is False) or ("error" in r_mask)
    o_rej = (r_op.get("result", {}).get("valid") is False) or ("error" in r_op)
    check("E8d_grade_validate_rejects_unknown_ai_mode",
          rc_gv == 0 and m_rej and o_rej
          and "nonexistent_mode" in json.dumps(r_mask)
          and "nonexistent_mode" in json.dumps(r_op),
          f"mask_resp={json.dumps(r_mask)[:140]} op_resp={json.dumps(r_op)[:140]}")

    # Synthetic EXIF orientation 1, 3, 6, 8 placement test:
    # Build a 240x160 sensor Bayer DNG where the upright UPPER-LEFT quadrant contains a
    # salient foreground patch and the other 3 quadrants are cool blue sky.
    # For each EXIF orientation (1, 3, 6, 8), place the target patch in the sensor
    # coordinates that map to upright upper-left, render with `ai.mode = "subject"`
    # (BiRefNet v2 salient foreground; real human `skin` is tested on Castelvetro
    # portraits in Section 5) on `exposure +2.0`, and verify the mask hits the
    # upright upper-left quadrant (>= 60%) and stays off the opposite lower-right
    # sky quadrant (< 2%).
    sw, sh = 240, 160
    xyz_d65 = [0.95047, 1.00000, 1.08883]
    n_d65_raw = mat3_mul_vec(flat_to_m3(ILCE_CM2), xyz_d65)
    n_d65 = tuple(v / n_d65_raw[1] for v in n_d65_raw)
    fm_inv = mat3_inv(flat_to_m3(ILCE_FM2))
    black, white = 512, 16383
    span = float(white - black)

    def srgb_to_dn(srgb3):
        lin = [srgb_to_lin(c) for c in srgb3]
        xyz50 = mat3_mul_vec(BRADFORD_D65_TO_D50, mat3_mul_vec(SRGB_TO_XYZ_D65, lin))
        cam_wb = mat3_mul_vec(fm_inv, xyz50)
        return [max(black, min(white, int(round(black + (cam_wb[c] * n_d65[c] / n_d65[1]) * span)))) for c in range(3)]

    dn_skin = srgb_to_dn((212 / 255.0, 162 / 255.0, 130 / 255.0))
    dn_sky = srgb_to_dn((60 / 255.0, 120 / 255.0, 210 / 255.0))

    skin_spec = tmp / "e8_orient_skin.json"
    skin_spec.write_text(json.dumps({
        "version": 1,
        "ops": [{
            "op": "exposure", "enabled": True, "params": {"exposure": 2.0},
            "mask": {"ai": {"mode": "subject", "feather": 0.02}},
        }],
    }))

    for orient in [1, 3, 6, 8]:
        # Map sensor (sx, sy) -> upright (ux, uy) matching ai_mask_sensor_refine_f4:
        # orient 1 (flip 0): ux = sx,     uy = sy
        # orient 3 (flip 3): ux = 1 - sx, uy = 1 - sy
        # orient 6 (flip 6): ux = 1 - sy, uy = sx
        # orient 8 (flip 5): ux = sy,     uy = 1 - sx
        bayer = [0] * (sw * sh)
        for y in range(sh):
            sy = (y + 0.5) / sh
            for x in range(sw):
                sx = (x + 0.5) / sw
                if orient == 1:
                    ux, uy = sx, sy
                elif orient == 3:
                    ux, uy = 1.0 - sx, 1.0 - sy
                elif orient == 6:
                    ux, uy = 1.0 - sy, sx
                else:  # orient == 8
                    ux, uy = sy, 1.0 - sx
                in_skin = (0.08 <= ux <= 0.42) and (0.08 <= uy <= 0.42)
                dn = dn_skin if in_skin else dn_sky
                if (y & 1) == 0:
                    val = dn[0] if (x & 1) == 0 else dn[1]
                else:
                    val = dn[1] if (x & 1) == 0 else dn[2]
                bayer[y * sw + x] = val
        dng_o = tmp / f"orient_{orient}.dng"
        write_dual_illuminant_dng(dng_o, sw, sh, bayer, n_d65, 0.0, orientation=orient)
        ob, om = tmp / f"orient_{orient}_base.png", tmp / f"orient_{orient}_mask.png"
        rc1, _, e1 = run([BT, "render", dng_o, ob, "--no-grade-autoload"])
        rc2, _, e2 = run([BT, "render", dng_o, om, "--no-grade-autoload", "--edit-json", skin_spec])
        if rc1 != 0 or rc2 != 0:
            check(f"E8e_orientation_{orient}_placement", False, f"{e1} {e2}")
            continue
        pb, pm = read_png_rgb_norm(ob), read_png_rgb_norm(om)
        ow, oh = pb[0], pb[1]
        # Measure fraction of pixels shifted (> 8/255) in upright skin box vs opposite BR sky box
        def box_hit(rx0, ry0, rx1, ry1):
            x0, x1 = int(rx0 * ow), int(rx1 * ow)
            y0, y1 = int(ry0 * oh), int(ry1 * oh)
            hit = tot = 0
            bpc = pb[2] // 8
            ch = pb[3]
            stride = ow * ch * bpc
            for yy in range(y0, y1):
                ro = yy * stride
                for xx in range(x0, x1):
                    po = ro + xx * ch * bpc
                    d = (abs(pm[4][po] - pb[4][po]) + abs(pm[4][po + 1] - pb[4][po + 1]) + abs(pm[4][po + 2] - pb[4][po + 2])) / 3.0
                    if d > 8.0:
                        hit += 1
                    tot += 1
            return 100.0 * hit / max(1, tot)
        skin_hit = box_hit(0.12, 0.12, 0.38, 0.38)
        bg_hit = box_hit(0.58, 0.58, 0.90, 0.90)
        dims_ok = (ow < oh) if orient in (6, 8) else (ow > oh)
        check(f"E8e_orientation_{orient}_placement",
              dims_ok and skin_hit >= 60.0 and bg_hit < 2.0,
              f"out={ow}x{oh} upright_skin_hit={skin_hit:.1f}% (>=60%) opposite_bg_hit={bg_hit:.2f}% (<2%)")


# ---------------------------------------------------------------------------
# Section 5: Env-Gated Castelvetro 8-Frame Real-DNG Canary + E8 Portrait Check
# ---------------------------------------------------------------------------
SWIFT_VISION_PROBE = r'''
import Foundation
import Vision
import CoreGraphics
import ImageIO

func loadRGBA(_ path: String) -> (w: Int, h: Int, data: [UInt8]) {
    let url = URL(fileURLWithPath: path)
    let src = CGImageSourceCreateWithURL(url as CFURL, nil)!
    let props = (CGImageSourceCopyPropertiesAtIndex(src, 0, nil) as? [CFString: Any]) ?? [:]
    let orient = (props[kCGImagePropertyOrientation] as? Int) ?? 1
    let rawW = (props[kCGImagePropertyPixelWidth] as? Int) ?? 0
    let rawH = (props[kCGImagePropertyPixelHeight] as? Int) ?? 0
    let cg: CGImage
    if orient != 1 && max(rawW, rawH) > 0 {
        let opts: [CFString: Any] = [
            kCGImageSourceCreateThumbnailFromImageAlways: true,
            kCGImageSourceCreateThumbnailWithTransform: true,
            kCGImageSourceThumbnailMaxPixelSize: max(rawW, rawH)
        ]
        cg = CGImageSourceCreateThumbnailAtIndex(src, 0, opts as CFDictionary)!
    } else {
        cg = CGImageSourceCreateImageAtIndex(src, 0, nil)!
    }
    let w = cg.width, h = cg.height
    var buf = [UInt8](repeating: 0, count: w * h * 4)
    let cs = CGColorSpace(name: CGColorSpace.sRGB)!
    let ctx = CGContext(data: &buf, width: w, height: h, bitsPerComponent: 8, bytesPerRow: w * 4,
                        space: cs, bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue)!
    ctx.draw(cg, in: CGRect(x: 0, y: 0, width: w, height: h))
    return (w, h, buf)
}

func srgbToLin(_ v: Double) -> Double {
    v <= 0.04045 ? v / 12.92 : pow((v + 0.055) / 1.055, 2.4)
}

func rgbToLab(_ r8: UInt8, _ g8: UInt8, _ b8: UInt8) -> (Double, Double, Double) {
    let R = srgbToLin(Double(r8) / 255.0)
    let G = srgbToLin(Double(g8) / 255.0)
    let B = srgbToLin(Double(b8) / 255.0)
    let X = (0.4124564 * R + 0.3575761 * G + 0.1804375 * B) / 0.95047
    let Y =  0.2126729 * R + 0.7151522 * G + 0.0721750 * B
    let Z = (0.0193339 * R + 0.1191920 * G + 0.9503041 * B) / 1.08883
    func f(_ t: Double) -> Double { t > 0.008856 ? cbrt(t) : 7.787 * t + 16.0 / 116.0 }
    let fx = f(max(0, X)), fy = f(max(0, Y)), fz = f(max(0, Z))
    return (116.0 * fy - 16.0, 500.0 * (fx - fy), 200.0 * (fy - fz))
}

func median(_ arr: [Double]) -> Double {
    guard !arr.isEmpty else { return 0 }
    let s = arr.sorted()
    let m = s.count / 2
    return s.count % 2 == 1 ? s[m] : 0.5 * (s[m - 1] + s[m])
}

func loadLinearRGB(_ path: String) -> (w: Int, h: Int, data: [Double]) {
    let url = URL(fileURLWithPath: path)
    let src = CGImageSourceCreateWithURL(url as CFURL, nil)!
    let props = (CGImageSourceCopyPropertiesAtIndex(src, 0, nil) as? [CFString: Any]) ?? [:]
    let orient = (props[kCGImagePropertyOrientation] as? Int) ?? 1
    let rawW = (props[kCGImagePropertyPixelWidth] as? Int) ?? 0
    let rawH = (props[kCGImagePropertyPixelHeight] as? Int) ?? 0
    let cg: CGImage
    if orient != 1 && max(rawW, rawH) > 0 {
        let opts: [CFString: Any] = [
            kCGImageSourceCreateThumbnailFromImageAlways: true,
            kCGImageSourceCreateThumbnailWithTransform: true,
            kCGImageSourceThumbnailMaxPixelSize: max(rawW, rawH)
        ]
        cg = CGImageSourceCreateThumbnailAtIndex(src, 0, opts as CFDictionary)!
    } else {
        cg = CGImageSourceCreateImageAtIndex(src, 0, nil)!
    }
    let w = cg.width, h = cg.height
    var buf16 = [UInt16](repeating: 0, count: w * h * 4)
    let cs = CGColorSpace(name: CGColorSpace.sRGB)!
    let bi = CGBitmapInfo(rawValue: CGImageAlphaInfo.premultipliedLast.rawValue | CGBitmapInfo.byteOrder16Little.rawValue)
    let ctx = CGContext(data: &buf16, width: w, height: h, bitsPerComponent: 16, bytesPerRow: w * 8,
                        space: cs, bitmapInfo: bi.rawValue)!
    ctx.draw(cg, in: CGRect(x: 0, y: 0, width: w, height: h))
    var lin = [Double](repeating: 0, count: w * h * 3)
    for i in 0..<(w * h) {
        lin[i * 3 + 0] = srgbToLin(Double(buf16[i * 4 + 0]) / 65535.0)
        lin[i * 3 + 1] = srgbToLin(Double(buf16[i * 4 + 1]) / 65535.0)
        lin[i * 3 + 2] = srgbToLin(Double(buf16[i * 4 + 2]) / 65535.0)
    }
    return (w, h, lin)
}

func linToLab(_ R: Double, _ G: Double, _ B: Double) -> (Double, Double, Double) {
    let X = (0.4124564 * R + 0.3575761 * G + 0.1804375 * B) / 0.95047
    let Y =  0.2126729 * R + 0.7151522 * G + 0.0721750 * B
    let Z = (0.0193339 * R + 0.1191920 * G + 0.9503041 * B) / 1.08883
    func f(_ t: Double) -> Double { t > 0.008856 ? cbrt(t) : 7.787 * t + 16.0 / 116.0 }
    let fx = f(max(0, X)), fy = f(max(0, Y)), fz = f(max(0, Z))
    return (116.0 * fy - 16.0, 500.0 * (fx - fy), 200.0 * (fy - fz))
}

func sampleLinearFace(_ im: (w: Int, h: Int, data: [Double]), _ boxes: [CGRect], scale: Double) -> [String: Any] {
    var Ls: [Double] = [], As: [Double] = [], Bs: [Double] = []
    for bb in boxes {
        let x0 = max(0, Int((bb.origin.x + 0.24 * bb.size.width) * Double(im.w)))
        let x1 = min(im.w, Int((bb.origin.x + 0.76 * bb.size.width) * Double(im.w)))
        let y0 = max(0, Int((1.0 - (bb.origin.y + 0.76 * bb.size.height)) * Double(im.h)))
        let y1 = min(im.h, Int((1.0 - (bb.origin.y + 0.24 * bb.size.height)) * Double(im.h)))
        guard x1 > x0 && y1 > y0 else { continue }
        for y in y0..<y1 {
            for x in x0..<x1 {
                let i = (y * im.w + x) * 3
                let R = min(1.0, max(0.0, im.data[i + 0] * scale))
                let G = min(1.0, max(0.0, im.data[i + 1] * scale))
                let B = min(1.0, max(0.0, im.data[i + 2] * scale))
                let (L, a, b) = linToLab(R, G, B)
                let h = (atan2(b, a) * 180.0 / .pi).truncatingRemainder(dividingBy: 360.0)
                let hd = h < 0 ? h + 360.0 : h
                if (hd > 54.0 && a < 9.0) || (a > 26.0 && hd < 22.0) { continue }
                Ls.append(L); As.append(a); Bs.append(b)
            }
        }
    }
    let mL = median(Ls), mA = median(As), mB = median(Bs)
    let mC = hypot(mA, mB)
    var mH = atan2(mB, mA) * 180.0 / .pi
    if mH < 0 { mH += 360.0 }
    return [
        "faces": boxes.count, "pts": Ls.count,
        "L": mL, "a": mA, "b": mB, "C": mC, "h": mH, "ab": mA / max(mB, 1e-6)
    ]
}

let mode = CommandLine.arguments[1]
if mode == "skin" {
    let imgPath = CommandLine.arguments[2]
    let faceDetectPath = CommandLine.arguments[3]
    let im = loadLinearRGB(imgPath)
    let req = VNDetectFaceRectanglesRequest()
    let handler = VNImageRequestHandler(url: URL(fileURLWithPath: faceDetectPath), options: [:])
    try handler.perform([req])
    let boxes = (req.results ?? []).map { $0.boundingBox }
    let out = sampleLinearFace(im, boxes, scale: 1.0)
    let d = try JSONSerialization.data(withJSONObject: out)
    print(String(data: d, encoding: .utf8)!)
} else if mode == "matchL" {
    let imgPath = CommandLine.arguments[2]
    let faceDetectPath = CommandLine.arguments[3]
    let targetL = Double(CommandLine.arguments[4])!
    let im = loadLinearRGB(imgPath)
    let req = VNDetectFaceRectanglesRequest()
    let handler = VNImageRequestHandler(url: URL(fileURLWithPath: faceDetectPath), options: [:])
    try handler.perform([req])
    let boxes = (req.results ?? []).map { $0.boundingBox }
    var lo = 0.05, hi = 12.0
    for _ in 0..<22 {
        let mid = 0.5 * (lo + hi)
        let r = sampleLinearFace(im, boxes, scale: mid)
        if (r["L"] as! Double) < targetL { lo = mid } else { hi = mid }
    }
    let k = 0.5 * (lo + hi)
    var out = sampleLinearFace(im, boxes, scale: k)
    out["ev"] = log2(k)
    let d = try JSONSerialization.data(withJSONObject: out)
    print(String(data: d, encoding: .utf8)!)
} else if mode == "mask" {
    let basePath = CommandLine.arguments[2]
    let maskPath = CommandLine.arguments[3]
    let facePath = CommandLine.arguments[4]
    let a = loadRGBA(basePath)
    let b = loadRGBA(maskPath)
    let w = a.w, h = a.h
    var diff = [UInt8](repeating: 0, count: w * h)
    var hit = 0, tlHit = 0, tlTot = 0, trHit = 0, trTot = 0
    for y in 0..<h {
        for x in 0..<w {
            let i = (y * w + x) * 4
            let d = (abs(Int(b.data[i]) - Int(a.data[i])) + abs(Int(b.data[i+1]) - Int(a.data[i+1])) + abs(Int(b.data[i+2]) - Int(a.data[i+2]))) / 3
            if d > 3 {
                diff[y * w + x] = 1
                hit += 1
                if y < h/4 && x < w/4 { tlHit += 1 }
                if y < h/4 && x >= 3*w/4 { trHit += 1 }
            }
            if y < h/4 && x < w/4 { tlTot += 1 }
            if y < h/4 && x >= 3*w/4 { trTot += 1 }
        }
    }
    let req = VNDetectFaceRectanglesRequest()
    let handler = VNImageRequestHandler(url: URL(fileURLWithPath: facePath), options: [:])
    try handler.perform([req])
    var fcovs: [Double] = []
    for obs in req.results ?? [] {
        let bb = obs.boundingBox
        let x0 = max(0, Int((bb.origin.x + 0.24 * bb.size.width) * Double(w)))
        let x1 = min(w, Int((bb.origin.x + 0.76 * bb.size.width) * Double(w)))
        let y0 = max(0, Int((1.0 - (bb.origin.y + 0.76 * bb.size.height)) * Double(h)))
        let y1 = min(h, Int((1.0 - (bb.origin.y + 0.24 * bb.size.height)) * Double(h)))
        if x1 > x0 && y1 > y0 {
            var fh = 0
            for yy in y0..<y1 { for xx in x0..<x1 { fh += Int(diff[yy * w + xx]) } }
            fcovs.append(100.0 * Double(fh) / Double((x1 - x0) * (y1 - y0)))
        }
    }
    let out: [String: Any] = [
        "w": w, "h": h,
        "total_pct": 100.0 * Double(hit) / Double(w * h),
        "tl_pct": 100.0 * Double(tlHit) / Double(max(1, tlTot)),
        "tr_pct": 100.0 * Double(trHit) / Double(max(1, trTot)),
        "face_covs": fcovs
    ]
    let d = try JSONSerialization.data(withJSONObject: out)
    print(String(data: d, encoding: .utf8)!)
}
'''


def parse_ref_tsv(path: Path):
    refs = {}
    if not path or not path.exists():
        return refs
    for line in path.read_text().splitlines():
        parts = line.strip().split("\t")
        if len(parts) < 10:
            continue
        frame, renderer = parts[0], parts[1]
        rec = {}
        for tok in parts[2:]:
            if "=" in tok:
                k, v = tok.split("=", 1)
                try:
                    rec[k] = float(v)
                except ValueError:
                    rec[k] = v
        refs.setdefault(frame, {})[renderer] = rec
    return refs


def section_5_castelvetro_canary(tmp: Path):
    print("\n=== Section 5: Env-Gated Castelvetro 8-Frame Real-DNG Canary ===")
    dng_env = os.environ.get("CASTELVETRO_DNG_DIR", "").strip()
    if not dng_env:
        print("[SKIP] CASTELVETRO_DNG_DIR not set (CI mode) — skipping real-DNG canary.")
        SKIPS.append("section_5_castelvetro_canary")
        return
    dng_dir = Path(dng_env)
    if not dng_dir.is_dir():
        check("CANARY_dng_dir_exists", False, f"directory missing: {dng_dir}")
        return

    ref_env = os.environ.get("CASTELVETRO_REF_TSV", "").strip()
    ref_tsv_path = Path(ref_env) if ref_env else None
    refs = parse_ref_tsv(ref_tsv_path) if ref_tsv_path else {}
    probe_root = ref_tsv_path.parent if ref_tsv_path else None
    sony_jpg_dir = (probe_root / "sony_jpg") if (probe_root and (probe_root / "sony_jpg").is_dir()) else None
    ciraw_dir = (probe_root / "ciraw") if (probe_root and (probe_root / "ciraw").is_dir()) else None
    old_bt_dir = (probe_root / "bt_neutral") if (probe_root and (probe_root / "bt_neutral").is_dir()) else None

    sw = tmp / "vision_probe.swift"
    sw.write_text(SWIFT_VISION_PROBE)
    sw_bin = tmp / "vision_probe"
    rc_sw, _, err_sw = run(["swiftc", "-O", sw, "-o", sw_bin])
    if rc_sw != 0:
        check("CANARY_swift_probe_compile", False, err_sw)
        return

    # 8 reference frames from skin_measurements.tsv + DSC01401 for E8 portrait mask check
    canary_frames = [
        ("DSC00950", "Daylight"),
        ("DSC01081", "Daylight"),
        ("DSC01134", "Daylight"),
        ("DSC01322", "Evening"),
        ("DSC01340", "Evening"),
        ("DSC01473", "Floodlight"),
        ("DSC01499", "Floodlight"),
        ("DSC01503", "Floodlight"),
    ]
    exp_spec = tmp / "canary_exp15.json"
    exp_spec.write_text(json.dumps({"version": 1, "ops": [{"op": "exposure", "enabled": True, "params": {"exposure": 1.5}}]}))
    agx_spec = tmp / "canary_agx.json"
    agx_spec.write_text(json.dumps({"version": 1, "ops": [{"op": "agx", "enabled": True, "params": {}}]}))
    skin_mask_spec = tmp / "canary_skin_mask.json"
    skin_mask_spec.write_text(json.dumps({
        "version": 1,
        "ops": [{
            "op": "exposure", "enabled": True, "params": {"exposure": 2.0},
            "mask": {"ai": {"mode": "skin", "feather": 0.02}},
        }],
    }))

    rows_md = []
    # Serial renders (CPU cap: max 1 concurrent render!)
    for stem, scene in canary_frames:
        dng = dng_dir / f"{stem}.dng"
        if not dng.exists():
            dng = dng_dir / f"{stem}.DNG"
        if not dng.exists():
            check(f"CANARY_{stem}_exists", False, f"missing {stem}.dng")
            continue
        out_n = tmp / f"{stem}_neutral.png"
        out_f = tmp / f"{stem}_face_detect.png"
        out_a = tmp / f"{stem}_agx.png"
        rc1, _, e1 = run([BT, "render", dng, out_n, "--no-grade-autoload", "--width", "1600", "--bpp", "16"])
        rc3, _, e3 = run([BT, "render", dng, out_a, "--no-grade-autoload", "--edit-json", agx_spec, "--width", "1600", "--bpp", "16"])
        sony_jpg = (sony_jpg_dir / f"{stem}.jpg") if sony_jpg_dir else None
        if sony_jpg and sony_jpg.exists():
            face_src = sony_jpg
            rc2, e2 = 0, ""
        else:
            rc2, _, e2 = run([BT, "render", dng, out_f, "--no-grade-autoload", "--edit-json", exp_spec, "--width", "1600"])
            face_src = out_f
        if rc1 != 0 or rc2 != 0 or rc3 != 0:
            check(f"CANARY_{stem}_render", False, f"{e1} {e2} {e3}")
            continue
        _, pn_s, _ = run([sw_bin, "skin", out_n, face_src])
        _, pa_s, _ = run([sw_bin, "skin", out_a, face_src])
        m_n = json.loads(pn_s.strip())
        m_a = json.loads(pa_s.strip())

        # When sibling reference renders exist (sony_jpg / ciraw / bt_neutral), measure them
        # on the EXACT SAME Vision face boxes so every column is apples-to-apples identical pixels!
        def probe_ref_img(ref_dir, fallback_rec):
            if ref_dir:
                cand = ref_dir / f"{stem}.jpg"
                if cand.exists():
                    rc_r, pr_s, _ = run([sw_bin, "skin", cand, face_src])
                    if rc_r == 0 and pr_s.strip().startswith("{"):
                        return json.loads(pr_s.strip())
            return fallback_rec

        r_sony = probe_ref_img(sony_jpg_dir, refs.get(stem, {}).get("sony_jpg"))
        r_ciraw = probe_ref_img(ciraw_dir, refs.get(stem, {}).get("ciraw"))
        r_old = probe_ref_img(old_bt_dir, refs.get(stem, {}).get("bt_neutral"))
        if r_sony:
            dh_sony = hue_diff_deg(m_n["h"], r_sony["h"])
            de_sony = cie_de2000(m_n["L"], m_n["a"], m_n["b"], r_sony["L"], r_sony["a"], r_sony["b"])
            dh_old = hue_diff_deg(r_old["h"], r_sony["h"]) if r_old else 0.0
            de_old = cie_de2000(r_old["L"], r_old["a"], r_old["b"], r_sony["L"], r_sony["a"], r_sony["b"]) if r_old else 0.0
            if r_old:
                r_old["dh"] = dh_old
                r_old["dE00"] = de_old
            da_sony = m_n["a"] - r_sony["a"]
            # Check hue stability vs Sony/CIRAW & zero AgX red surge
            ref_anchor = r_ciraw if r_ciraw else r_sony
            dh_anchor = abs(hue_diff_deg(m_n["h"], ref_anchor["h"]))
            de_anchor = cie_de2000(m_n["L"], m_n["a"], m_n["b"], ref_anchor["L"], ref_anchor["a"], ref_anchor["b"])
            # Note: neutral render has no tone-curve S-lift (unlike camera JPEG/CIRAW), so L* is lower on
            # linear neutral; compare hue directly against Sony JPEG AND verify huge improvement over v0.8.0!
            hue_ok = (abs(dh_sony) <= 6.5) or (dh_anchor <= 4.5)
            improved = (de_sony < de_old) if r_old else True
            if stem in ("DSC01499", "DSC01503"):
                # Floodlight frames: v0.8.0 lost -12.4..-13.0 a* and drifted +8.6° yellow
                hue_ok = abs(dh_sony) <= 4.5
                check(f"CANARY_{stem}_floodlight_hue_and_a",
                      hue_ok and improved and m_n["a"] > (r_old["a"] + 3.0 if r_old else 11.0),
                      f"v0.8.2 L={m_n['L']:.1f} a={m_n['a']:.2f} b={m_n['b']:.2f} h={m_n['h']:.2f}° (dh_sony={dh_sony:+.2f}°, was {dh_old:+.2f}°; dE_sony={de_sony:.2f}, was {de_old:.2f})")
            else:
                check(f"CANARY_{stem}_neutral_skin",
                      hue_ok and improved and m_n["pts"] > 0,
                      f"v0.8.2 L={m_n['L']:.1f} a={m_n['a']:.2f} b={m_n['b']:.2f} h={m_n['h']:.2f}° (dh_sony={dh_sony:+.2f}°, was {dh_old:+.2f}°; dE_sony={de_sony:.2f}, was {de_old:.2f})")

            # v0.8.2 Luminance-matched parity vs Apple CIRAWFilter (hard bar: dE00 <= 3.0 on every frame!)
            m_ml = None
            de_ci_ml = 0.0
            if r_ciraw:
                _, pml_s, _ = run([sw_bin, "matchL", out_n, face_src, f"{r_ciraw['L']:.6f}"])
                m_ml = json.loads(pml_s.strip())
                de_ci_ml = cie_de2000(m_ml["L"], m_ml["a"], m_ml["b"], r_ciraw["L"], r_ciraw["a"], r_ciraw["b"])
                check(f"CANARY_{stem}_v082_ciraw_matched_L",
                      de_ci_ml <= 3.0,
                      f"v0.8.2@CI_L({m_ml['ev']:+.2f}EV) L={m_ml['L']:.1f} a={m_ml['a']:.2f} b={m_ml['b']:.2f} h={m_ml['h']:.2f}° vs CIRAW({r_ciraw['L']:.1f},{r_ciraw['a']:.2f},{r_ciraw['b']:.2f},h={r_ciraw['h']:.2f}°) dE00={de_ci_ml:.2f} (<=3.0)")

            # AgX midtone red-surge AND no skin desaturation/darkening check across all 8 frames
            agx_a_surge_pct = 100.0 * (m_a["a"] - m_n["a"]) / max(m_n["a"], 1e-6)
            agx_dL = m_a["L"] - m_n["L"]
            check(f"CANARY_{stem}_v082_agx_preserves_skin",
                  agx_dL >= -1.0 and -2.0 <= agx_a_surge_pct <= 25.0,
                  f"AgX L={m_a['L']:.1f} (dL={agx_dL:+.1f}) a={m_a['a']:.2f} (vs neutral {m_n['a']:.2f}, {agx_a_surge_pct:+.1f}%), h={m_a['h']:.2f}° (Sony {r_sony['h']:.2f}°)")
            if stem in ("DSC01081", "DSC01134", "DSC01340"):
                check(f"CANARY_{stem}_agx_no_red_surge",
                      agx_a_surge_pct <= 25.0 and abs(hue_diff_deg(m_a["h"], r_sony["h"])) <= 6.5,
                      f"AgX L={m_a['L']:.1f} a={m_a['a']:.2f} (vs neutral {m_n['a']:.2f}, {agx_a_surge_pct:+.1f}%), h={m_a['h']:.2f}° (Sony {r_sony['h']:.2f}°)")

            rows_md.append({
                "stem": stem, "scene": scene,
                "sony": r_sony, "ciraw": r_ciraw, "old": r_old,
                "new_n": m_n, "new_ml": m_ml, "new_a": m_a,
                "dh_sony": dh_sony, "de_sony": de_sony,
                "de_ci_ml": de_ci_ml,
                "agx_surge_pct": agx_a_surge_pct, "agx_dL": agx_dL,
            })

    # E8 real-DNG portrait orientation-8 mask placement check on DSC01401 & DSC01503
    for stem in ["DSC01401", "DSC01503"]:
        dng = dng_dir / f"{stem}.dng"
        if not dng.exists():
            dng = dng_dir / f"{stem}.DNG"
        if not dng.exists():
            continue
        ob = tmp / f"{stem}_m_base.png"
        om = tmp / f"{stem}_m_skin.png"
        oe = tmp / f"{stem}_m_exp.png"
        run([BT, "render", dng, ob, "--no-grade-autoload", "--width", "1200"])
        run([BT, "render", dng, oe, "--no-grade-autoload", "--edit-json", exp_spec, "--width", "1200"])
        run([BT, "render", dng, om, "--no-grade-autoload", "--edit-json", skin_mask_spec, "--width", "1200"])
        _, pm_s, _ = run([sw_bin, "mask", ob, om, oe])
        mm = json.loads(pm_s.strip())
        max_face = max(mm["face_covs"]) if mm["face_covs"] else 0.0
        check(f"CANARY_E8_{stem}_orient8_skin_mask",
              mm["tl_pct"] < 5.0 and mm["tr_pct"] < 5.0 and mm["total_pct"] < 8.0 and max_face >= 50.0,
              f"total={mm['total_pct']:.2f}% (was 24.4-24.6%) TL={mm['tl_pct']:.2f}% TR={mm['tr_pct']:.2f}% face_covs={[round(x,1) for x in mm['face_covs']]}")

    table_out = os.environ.get("BEFORE_AFTER_TABLE_OUT", "").strip()
    if table_out and rows_md:
        lines = [
            "# Blazingtable v0.8.0 -> v0.8.1 -> v0.8.2 — 8-Frame Castelvetro Skin-Tone Before/After Table",
            "",
            "Measured on Apple Vision inner-52% face boxes (16-bit linear CIE L*a*b* median, SkinTruth v2 methodology).",
            "",
            "| Frame | Scene | Sony JPEG (`L / a / b / h°`) | Apple CIRAW (`L / a / b / h°`) | v0.8.0 Neutral (`L / a / b / h°`, `Δh`, `ΔE00`) | **v0.8.2 Neutral (`L / a / b / h°`, `Δh`, `ΔE00_sony`)** | **v0.8.2 Neutral @ CIRAW `L*` (`ΔEV`, `L / a / b / h°`, `ΔE00_ci`)** | **v0.8.2 + AgX (`L / a / b / h°`, `ΔL`, `Δa%`)** |",
            "|---|---|---|---|---|---|---|---|",
        ]
        for r in rows_md:
            s = r["sony"]
            c = r["ciraw"] or {"L": 0, "a": 0, "b": 0, "h": 0}
            o = r["old"] or {"L": 0, "a": 0, "b": 0, "h": 0, "dh": 0, "dE00": 0}
            n = r["new_n"]
            ml = r["new_ml"] or {"L": 0, "a": 0, "b": 0, "h": 0, "ev": 0}
            a = r["new_a"]
            lines.append(
                f"| `{r['stem']}` | {r['scene']} | "
                f"`{s['L']:.1f} / {s['a']:.1f} / {s['b']:.1f} / {s['h']:.1f}°` | "
                f"`{c['L']:.1f} / {c['a']:.1f} / {c['b']:.1f} / {c['h']:.1f}°` | "
                f"`{o['L']:.1f} / {o['a']:.1f} / {o['b']:.1f} / {o['h']:.1f}°` (`{o.get('dh',0):+.1f}°`, `{o.get('dE00',0):.1f}`) | "
                f"**`{n['L']:.1f} / {n['a']:.1f} / {n['b']:.1f} / {n['h']:.1f}°` (`{r['dh_sony']:+.1f}°`, `{r['de_sony']:.1f}`)** | "
                f"**`{ml.get('ev',0):+.2f} EV`: `{ml['L']:.1f} / {ml['a']:.1f} / {ml['b']:.1f} / {ml['h']:.1f}°` (`ΔE00={r['de_ci_ml']:.2f}`)** | "
                f"**`{a['L']:.1f} / {a['a']:.1f} / {a['b']:.1f} / {a['h']:.1f}°` (`{r['agx_dL']:+.1f}`, `{r['agx_surge_pct']:+.1f}%`)** |"
            )
        Path(table_out).write_text("\n".join(lines) + "\n")
        print(f"Wrote before/after skin table to {table_out}")


def main():
    global BT
    ap = argparse.ArgumentParser(description="Blazingtable Skin-Tone & Colour-Science Truth Suite")
    ap.add_argument("--bin", dest="bt_bin", default=str(BT), help="Path to blazingtable binary")
    ap.add_argument("--castelvetro-dir", dest="castelvetro_dir", default="",
                    help="Optional Castelvetro photos root (or dng/ dir) to run Section 5 canary")
    args = ap.parse_args()
    BT = Path(args.bt_bin)
    if args.castelvetro_dir:
        cdir = Path(args.castelvetro_dir)
        if (cdir / "dng").is_dir():
            cdir = cdir / "dng"
        os.environ["CASTELVETRO_DNG_DIR"] = str(cdir)
    assert BT.exists(), f"Missing binary: {BT} (run make build first)"
    with tempfile.TemporaryDirectory(prefix="bt_skin_truth_") as td:
        tmp = Path(td)
        section_1_dual_illuminant_dng(tmp)
        section_2_agx_exposure_sweep(tmp)
        section_3_perceptual_grading_and_gamut(tmp)
        section_4_e8_ai_mask(tmp)
        section_5_castelvetro_canary(tmp)

    print(f"\n=== SKIN_COLOR_TRUTH_RESULT failures={len(FAILS)} skips={len(SKIPS)} ===")
    for name, detail in FAILS:
        print(f"  FAIL {name}: {detail}")
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
