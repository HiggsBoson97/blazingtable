#!/usr/bin/env python3
"""P18 Track B - Programmable Pro Color Engine behavioral, colorimetric and
120 Hz performance proof.

Covers, on real blazingtable render output (no model weights needed, so this
suite is CI-safe / Tier 1):

  * curves            monotone Fritsch-Carlson spline: exact knot interpolation
                      + zero overshoot + zero inversion; all-default parity
                      (0 LSB vs disabled); S-curve contrast without clipping;
                      periodic hue curves isolate the target hue.
  * colorslice        Subtractive Dye Density deepens saturated patches strictly
                      more than neutral grey, enriches dye purity and never
                      clips a channel; the hue window isolates the target hue.
  * skinuniformity    a synthetic multi-patch skin chart proves the 3D window
                      shrinks inter-patch skin Oklab hue spread and dE2000 by
                      >= 50% while blue / green control patches stay < 0.5 dE.
  * halation          bright specular on dark ground -> red-orange radial glow
                      (R > G > B), bloom -> neutral glow (R == G == B), dark
                      regions untouched, 0 NaN / Inf.
  * 120 Hz proof      blazingtable bench of the full Track B stack (curves +
                      colorslice + skinuniformity + halation + agx) on a 4K
                      synthetic DNG and, when the local read-only corpus is
                      present, on a real 24 MP Sony A7 II .ARW frame.
"""

import json
import math
import os
import pathlib
import shutil
import sys
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "bench"))

import btio  # noqa: E402

# Rec.2020 <-> sRGB linear matrices (identical to the engine, src/core/dng_color.cpp).
REC2020_TO_SRGB = (1.6604910, -0.5876411, -0.0728499,
                   -0.1245505, 1.1328999, -0.0083494,
                   -0.0181508, -0.1005789, 1.1187297)
SRGB_TO_REC2020 = (0.6274039, 0.3292830, 0.0433131,
                   0.0690973, 0.9195404, 0.0113623,
                   0.0163914, 0.0880133, 0.8955953)
# sRGB linear -> XYZ (D65) for CIELAB / CIEDE2000 on displayed output.
SRGB_TO_XYZ = (0.4124564, 0.3575761, 0.1804375,
               0.2126729, 0.7151522, 0.0721750,
               0.0193339, 0.1191920, 0.9503041)
D65_WHITE = (0.95047, 1.0, 1.08883)

TRACK_B_OPS = ("curves", "colorslice", "skinuniformity", "halation")
EXPECTED_PARAMS = {
    "curves": ["luma", "red", "green", "blue", "hue_vs_hue", "hue_vs_sat", "hue_vs_luma"],
    "colorslice": ["hue_shift", "sat_shift", "luma_shift", "density", "hue_center",
                   "hue_range", "chroma_min", "luma_min", "luma_max", "falloff"],
    "skinuniformity": ["hue_uniformity", "chroma_uniformity", "luma_uniformity", "smoothness",
                       "anchor_hue", "anchor_chroma", "anchor_luma", "hue_range"],
    "halation": ["halation_strength", "bloom_strength", "threshold", "halation_radius",
                 "halation_hue", "bloom_radius"],
}

# The full Track B scrub stack (identical to bench/stacks/p18_track_b_color.json).
STACK_PATH = ROOT / "bench" / "stacks" / "p18_track_b_color.json"

# Synthetic skin chart patches: (name, Oklab L, Oklab C, Oklab hue deg).
# Hue anchors at 42 deg with a reddish (32) and a yellowish (54) shifted skin
# patch, plus blue / green control patches and a neutral patch.
CHART_PATCHES = [
    ("skin_reddish", 0.58, 0.070, 32.0),
    ("skin_yellowish", 0.68, 0.100, 54.0),
    ("skin_anchor", 0.62, 0.085, 42.0),
    ("control_blue", 0.60, 0.120, 260.0),
    ("control_green", 0.60, 0.120, 145.0),
    ("neutral", 0.60, 0.000, 0.0),
]


# ----------------------------------------------------------------------------- color math
def _mul3(m, v):
    return (m[0] * v[0] + m[1] * v[1] + m[2] * v[2],
            m[3] * v[0] + m[4] * v[1] + m[5] * v[2],
            m[6] * v[0] + m[7] * v[1] + m[8] * v[2])


def srgb_oetf(x):
    x = min(max(x, 0.0), 1.0)
    return 12.92 * x if x <= 0.0031308 else 1.055 * (x ** (1.0 / 2.4)) - 0.055


def srgb_eotf(x):
    return x / 12.92 if x <= 0.04045 else ((x + 0.055) / 1.055) ** 2.4


def oklab_to_rec2020(L, C, hue_deg):
    """OKLab/OKLCH -> Rec.2020 linear, using the engine Oklab matrices."""
    h = math.radians(hue_deg)
    a, b = C * math.cos(h), C * math.sin(h)
    l_ = L + 0.3963377922 * a + 0.2158037581 * b
    m_ = L - 0.1055613423 * a - 0.0638541748 * b
    s_ = L - 0.0894841821 * a - 1.2914855379 * b
    l, m, s = l_ ** 3, m_ ** 3, s_ ** 3
    return (max(2.1401404110 * l - 1.2463559505 * m + 0.1064317259 * s, 0.0),
            max(-0.8848324528 * l + 2.1631727207 * m - 0.2783615921 * s, 0.0),
            max(-0.0485790580 * l - 0.4544909080 * m + 1.5023562946 * s, 0.0))


def rec2020_to_oklab(rgb):
    r, g, b = rgb
    l = 0.6166884418 * r + 0.3601590705 * g + 0.0230432935 * b
    m = 0.2651401962 * r + 0.6358564847 * g + 0.0990302336 * b
    s = 0.1001506451 * r + 0.2040043234 * g + 0.6963246774 * b
    l, m, s = [math.copysign(abs(v) ** (1.0 / 3.0), v) for v in (l, m, s)]
    L = 0.2104542553 * l + 0.7936177850 * m - 0.0040720468 * s
    a = 1.9779984951 * l - 2.4285922050 * m + 0.4505937099 * s
    bb = 0.0259040371 * l + 0.7827717662 * m - 0.8086757660 * s
    return L, math.hypot(a, bb), math.degrees(math.atan2(bb, a))


def png_to_rec2020_oklab(rgb16):
    lin = [srgb_eotf(v / 65535.0) for v in rgb16]
    return rec2020_to_oklab(_mul3(SRGB_TO_REC2020, lin))


def png_to_cielab(rgb16):
    lin = [srgb_eotf(v / 65535.0) for v in rgb16]
    X, Y, Z = _mul3(SRGB_TO_XYZ, lin)
    xn, yn, zn = D65_WHITE

    def f(t):
        t = max(t, 0.0)
        return t ** (1.0 / 3.0) if t > 216.0 / 24389.0 else (t * 24389.0 / 27.0 + 16.0) / 116.0

    fx, fy, fz = f(X / xn), f(Y / yn), f(Z / zn)
    return (116.0 * fy - 16.0, 500.0 * (fx - fy), 200.0 * (fy - fz))


def ciede2000(lab1, lab2):
    L1, a1, b1 = lab1
    L2, a2, b2 = lab2
    C1, C2 = math.hypot(a1, b1), math.hypot(a2, b2)
    cbar = (C1 + C2) / 2.0
    G = 0.5 * (1.0 - math.sqrt(cbar ** 7 / (cbar ** 7 + 25.0 ** 7)))
    a1p, a2p = (1.0 + G) * a1, (1.0 + G) * a2
    C1p, C2p = math.hypot(a1p, b1), math.hypot(a2p, b2)

    def hue_of(a, b):
        if a == 0.0 and b == 0.0:
            return 0.0
        h = math.degrees(math.atan2(b, a))
        return h + 360.0 if h < 0.0 else h

    h1p, h2p = hue_of(a1p, b1), hue_of(a2p, b2)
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
    dHp = 2.0 * math.sqrt(C1p * C2p) * math.sin(math.radians(dhp / 2.0))
    Lbp = (L1 + L2) / 2.0
    Cbp = (C1p + C2p) / 2.0
    if C1p * C2p == 0.0:
        hbp = h1p + h2p
    elif abs(h1p - h2p) <= 180.0:
        hbp = (h1p + h2p) / 2.0
    elif h1p + h2p < 360.0:
        hbp = (h1p + h2p + 360.0) / 2.0
    else:
        hbp = (h1p + h2p - 360.0) / 2.0
    T = (1.0 - 0.17 * math.cos(math.radians(hbp - 30.0))
         + 0.24 * math.cos(math.radians(2.0 * hbp))
         + 0.32 * math.cos(math.radians(3.0 * hbp + 6.0))
         - 0.20 * math.cos(math.radians(4.0 * hbp - 63.0)))
    dtheta = 30.0 * math.exp(-(((hbp - 275.0) / 25.0) ** 2))
    RC = 2.0 * math.sqrt(Cbp ** 7 / (Cbp ** 7 + 25.0 ** 7))
    SL = 1.0 + (0.015 * (Lbp - 50.0) ** 2) / math.sqrt(20.0 + (Lbp - 50.0) ** 2)
    SC = 1.0 + 0.045 * Cbp
    SH = 1.0 + 0.015 * Cbp * T
    RT = -math.sin(math.radians(2.0 * dtheta)) * RC
    return math.sqrt((dLp / SL) ** 2 + (dCp / SC) ** 2 + (dHp / SH) ** 2
                     + RT * (dCp / SC) * (dHp / SH))


# ----------------------------------------------------------------------------- fixtures
def write_chart(path, patch_w=100, patch_h=40):
    """Synthetic multi-patch skin chart: engine-space OKLCH patches encoded so
    the engine recovers exactly those linear Rec.2020 values."""
    enc = []
    for _name, L, C, hue in CHART_PATCHES:
        rec = oklab_to_rec2020(L, C, hue)
        srgb_lin = _mul3(REC2020_TO_SRGB, rec)
        enc.append([int(round(srgb_oetf(c) * 65535)) for c in srgb_lin])
    width, height = patch_w * len(CHART_PATCHES), patch_h
    rows = []
    for _y in range(height):
        row = []
        for i in range(len(CHART_PATCHES)):
            r, g, b = enc[i]
            for _x in range(patch_w):
                row.extend((r, g, b))
        rows.append(row)
    btio.write_png16_rgb(path, width, height, rows)
    return width, height


def write_ramp(path, width=257, height=16):
    """Neutral perceptual ramp: column x lands on perceptual code v = x/(W-1)
    of the exponent-2 tone domain, i.e. scene-linear v^2 (so the 257 columns
    hit all nine spline knots exactly at x = 32k)."""
    rows = []
    for _y in range(height):
        row = []
        for x in range(width):
            v = x / (width - 1)
            code = int(round(srgb_oetf(v * v) * 65535))
            row.extend((code, code, code))
        rows.append(row)
    btio.write_png16_rgb(path, width, height, rows)
    return width, height


def write_specular(path, width=360, height=240):
    """Bright specular on dark ground (neutral, scene-linear up to ~6.0)."""
    rows = []
    cx, cy, sigma = 250.0, 80.0, 4.0
    for y in range(height):
        row = []
        for x in range(width):
            d2 = (x - cx) ** 2 + (y - cy) ** 2
            v = 0.02 + 6.0 * math.exp(-d2 / (2.0 * sigma * sigma))
            s = int(round(srgb_oetf(min(v, 1.0)) * 65535))
            row.extend((s, s, s))
        rows.append(row)
    btio.write_png16_rgb(path, width, height, rows)
    return width, height


class TrackBColorEngineTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = pathlib.Path(tempfile.mkdtemp(prefix="bt_p18_track_b_"))
        cls.patch_w = 100
        cls.chart = cls.tmp / "chart.png"
        cls.chart_w, cls.chart_h = write_chart(cls.chart, cls.patch_w, 40)
        cls.ramp = cls.tmp / "ramp.png"
        cls.ramp_w, cls.ramp_h = write_ramp(cls.ramp)
        cls.dot = cls.tmp / "specular.png"
        cls.dot_w, cls.dot_h = write_specular(cls.dot)
        cls.dng = cls.tmp / "torture.dng"
        rc, _out, err, _ = btio.run([btio.GEN, str(cls.dng), "512", "352"])
        if rc != 0:
            raise RuntimeError("gen_torture_dng failed: " + err)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    # -------------------------------------------------------------- render helpers
    def render(self, ops, image=None, tag="r", extra=()):
        spec = self.tmp / f"spec_{tag}.json"
        spec.write_text(json.dumps({"ops": ops}))
        out = self.tmp / f"out_{tag}.png"
        cmd = [btio.CLI, str(image or self.chart), str(out), "--edit-json", str(spec),
               "--overwrite", "--no-grade-autoload", *extra]
        rc, _so, se, _ = btio.run(cmd)
        self.assertEqual(rc, 0, f"render failed: {se[-600:]}")
        return btio.png_pixels16(out)

    def patch_rgb(self, rendered, idx, row=20):
        x0 = idx * self.patch_w + self.patch_w // 2
        w, ch, samples = rendered[0], rendered[2], rendered[3]
        i = (row * w + x0) * ch
        return samples[i], samples[i + 1], samples[i + 2]

    def patch_oklab(self, rendered, idx):
        return png_to_rec2020_oklab(self.patch_rgb(rendered, idx))

    def patch_lab(self, rendered, idx):
        return png_to_cielab(self.patch_rgb(rendered, idx))

    def log_json_render(self, ops, image):
        spec = self.tmp / "spec_log.json"
        spec.write_text(json.dumps({"ops": ops}))
        out = self.tmp / "out_log.png"
        rc, so, se, _ = btio.run([btio.CLI, str(image), str(out), "--edit-json", str(spec),
                                  "--overwrite", "--no-grade-autoload", "--log-json"])
        self.assertEqual(rc, 0, f"render failed: {se[-600:]}")
        return json.loads(so)

    # ------------------------------------------------------------------ 1. schema
    def test_01_schema_publishes_track_b_ops(self):
        rc, so, se, _ = btio.run([btio.CLI, "schema", "ops"])
        self.assertEqual(rc, 0, se[-400:])
        ops = json.loads(so)
        for op in TRACK_B_OPS:
            self.assertIn(op, ops, f"{op} missing from blazingtable schema ops")
            self.assertTrue(ops[op].get("mask"), f"{op} must publish ModuleMask support")
            self.assertEqual(list(ops[op]["params"].keys()), EXPECTED_PARAMS[op],
                             f"{op} parameter surface drifted")

    # ------------------------------------------------------------------ 2. curves identity
    def test_02_curves_defaults_are_bit_identical_to_disabled(self):
        identity = {
            "luma": [0.0, 0.125, 0.25, 0.375, 0.5, 0.625, 0.75, 0.875, 1.0],
            "red": [0.0, 0.125, 0.25, 0.375, 0.5, 0.625, 0.75, 0.875, 1.0],
            "green": [0.0, 0.125, 0.25, 0.375, 0.5, 0.625, 0.75, 0.875, 1.0],
            "blue": [0.0, 0.125, 0.25, 0.375, 0.5, 0.625, 0.75, 0.875, 1.0],
            "hue_vs_hue": [0.0] * 8,
            "hue_vs_sat": [1.0] * 8,
            "hue_vs_luma": [0.0] * 8,
        }
        off = self.render([], self.dng, tag="curves_off")
        explicit = self.render([{"op": "curves", "params": identity}], self.dng, tag="curves_id")
        defaults = self.render([{"op": "curves", "params": {}}], self.dng, tag="curves_default")
        self.assertEqual(off[3], explicit[3], "identity curves must be bit-identical to disabled")
        self.assertEqual(off[3], defaults[3], "all-default curves must be a strict no-op")

    # ------------------------------------------------------------------ 3. monotone spline
    def test_03_curves_monotone_spline_exact_knots_zero_overshoot(self):
        knots = [0.0, 0.04, 0.13, 0.30, 0.52, 0.74, 0.86, 0.95, 1.0]
        out = self.render([{"op": "curves", "params": {"luma": knots}}], self.ramp, tag="ramp_scurve")
        w, ch, s = out[0], out[2], out[3]
        row = 8
        vals = [s[(row * w + x) * ch] for x in range(w)]
        for x in range(1, w):
            self.assertGreaterEqual(vals[x] + 1, vals[x - 1],
                                    f"monotone spline inverted at ramp column {x}")
        # Column k*32 lands on perceptual code k/8, so the monotone cubic must
        # interpolate knot k exactly: output linear = knot^2 -> display knot^2 OETF.
        for k, knot in enumerate(knots):
            x = k * 32
            expected = srgb_oetf(knot * knot) * 65535.0
            self.assertLessEqual(abs(vals[x] - expected), 6.0,
                                 f"knot {k} not interpolated exactly: {vals[x]} vs {expected:.0f}")
        # Zero overshoot: output stays inside the knot range (no ring above the
        # top knot, no dip below the bottom knot).
        self.assertGreaterEqual(min(vals), srgb_oetf(knots[0] ** 2) * 65535.0 - 4.0)
        self.assertLessEqual(max(vals), srgb_oetf(knots[-1] ** 2) * 65535.0 + 4.0)

    # ------------------------------------------------------------------ 4. S-curve contrast
    def test_04_curves_scurve_raises_contrast_without_clipping(self):
        base = self.render([], self.chart, tag="scurve_base")
        scurve = self.render([{"op": "curves", "params": {
            "luma": [0.0, 0.06, 0.16, 0.31, 0.5, 0.69, 0.84, 0.94, 1.0]}}],
            self.chart, tag="scurve_out")
        L0 = [self.patch_oklab(base, i)[0] for i in range(len(CHART_PATCHES))]
        L1 = [self.patch_oklab(scurve, i)[0] for i in range(len(CHART_PATCHES))]
        self.assertGreater(max(L1) - min(L1), (max(L0) - min(L0)) * 1.10,
                           "S-curve did not raise patch contrast")
        self.assertLess(max(scurve[3]), 65535, "S-curve clipped a channel")
        for i in range(len(CHART_PATCHES) - 1):   # neutral patch has undefined hue
            _, _, h0 = self.patch_oklab(base, i)
            _, _, h1 = self.patch_oklab(scurve, i)
            d = abs((h1 - h0 + 180.0) % 360.0 - 180.0)
            self.assertLess(d, 2.0, f"ratio-preserving luma curve shifted patch {i} hue by {d:.2f} deg")
        self.assertEqual(sorted(range(len(L0)), key=lambda i: L0[i]),
                         sorted(range(len(L1)), key=lambda i: L1[i]),
                         "S-curve inverted the patch luminance order")

    # ------------------------------------------------------------------ 5. hue curves isolation
    def test_05_curves_hue_curves_isolate_target_hue(self):
        base = self.render([], self.chart, tag="hue_base")
        skin, blue, green, neutral = 2, 3, 4, 5
        sat = self.render([{"op": "curves", "params": {
            "hue_vs_sat": [1.6, 1.6, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]}}], self.chart, tag="hue_sat")
        _, C0, _ = self.patch_oklab(base, skin)
        _, C1, _ = self.patch_oklab(sat, skin)
        self.assertGreater(C1, C0 * 1.25, "hue_vs_sat did not lift chroma at the target hue")
        for ctrl, name in ((blue, "blue"), (green, "green")):
            _, Cc0, _ = self.patch_oklab(base, ctrl)
            _, Cc1, _ = self.patch_oklab(sat, ctrl)
            self.assertLess(abs(Cc1 - Cc0) / Cc0, 0.08, f"hue_vs_sat leaked into {name}")
        self.assertEqual(self.patch_rgb(base, neutral), self.patch_rgb(sat, neutral),
                         "hue_vs_sat touched a neutral patch")
        hue = self.render([{"op": "curves", "params": {
            "hue_vs_hue": [8.0, 8.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]}}], self.chart, tag="hue_shift")
        _, _, h0 = self.patch_oklab(base, skin)
        _, _, h1 = self.patch_oklab(hue, skin)
        self.assertGreater(abs((h1 - h0 + 180.0) % 360.0 - 180.0), 3.0,
                           "hue_vs_hue did not rotate the target hue")
        _, _, hb0 = self.patch_oklab(base, blue)
        _, _, hb1 = self.patch_oklab(hue, blue)
        self.assertLess(abs((hb1 - hb0 + 180.0) % 360.0 - 180.0), 1.0,
                        "hue_vs_hue leaked into blue")
        luma = self.render([{"op": "curves", "params": {
            "hue_vs_luma": [0.3, 0.3, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]}}], self.chart, tag="hue_luma")
        L0, _, _ = self.patch_oklab(base, skin)
        L1, _, _ = self.patch_oklab(luma, skin)
        self.assertGreater(L1, L0 + 0.02, "hue_vs_luma did not lift target lightness")
        Lg0, _, _ = self.patch_oklab(base, green)
        Lg1, _, _ = self.patch_oklab(luma, green)
        self.assertLess(abs(Lg1 - Lg0), 0.01, "hue_vs_luma leaked into green")

    # ------------------------------------------------------------------ 6. colorslice dye density
    def test_06_colorslice_subtractive_dye_density(self):
        base = self.render([], self.chart, tag="slice_base")
        dense = self.render([{"op": "colorslice", "params": {
            "hue_center": 42.0, "hue_range": 45.0, "chroma_min": 0.02, "density": 0.6}}],
            self.chart, tag="slice_dense")
        skin, neutral = 2, 5
        L0, C0, _ = self.patch_oklab(base, skin)
        L1, C1, _ = self.patch_oklab(dense, skin)
        self.assertLess(L1, L0 - 0.05, "positive density did not deepen the saturated patch")
        self.assertGreater(C1, C0, "positive density did not enrich dye purity")
        Ln0, _, _ = self.patch_oklab(base, neutral)
        Ln1, _, _ = self.patch_oklab(dense, neutral)
        self.assertAlmostEqual(Ln0, Ln1, places=3, msg="dye density touched neutral grey")
        self.assertGreater(L0 - L1, abs(Ln0 - Ln1) + 0.05)
        tonemapped = self.render([{"op": "colorslice", "params": {
            "hue_center": 42.0, "hue_range": 60.0, "chroma_min": 0.01, "density": 1.0,
            "sat_shift": 0.5}}, {"op": "agx", "params": {}}], self.chart, tag="slice_agx")
        self.assertLess(max(tonemapped[3]), 65535, "dye density clipped a channel under AgX")
        self.assertGreater(min(tonemapped[3][3::4]), 0, "dye density crushed a channel to black")

    # ------------------------------------------------------------------ 7. colorslice window isolation
    def test_07_colorslice_hue_window_isolates_target(self):
        base = self.render([], self.chart, tag="slice_base2")
        warm = self.render([{"op": "colorslice", "params": {
            "hue_center": 42.0, "hue_range": 30.0, "chroma_min": 0.02, "sat_shift": 0.6}}],
            self.chart, tag="slice_warm")
        cool = self.render([{"op": "colorslice", "params": {
            "hue_center": 260.0, "hue_range": 30.0, "chroma_min": 0.02, "sat_shift": 0.6}}],
            self.chart, tag="slice_cool")
        _, Cs0, _ = self.patch_oklab(base, 2)
        _, Cs1, _ = self.patch_oklab(warm, 2)
        self.assertGreater(Cs1, Cs0 * 1.3, "warm slice missed the skin hue")
        self.assertEqual(self.patch_rgb(base, 3), self.patch_rgb(warm, 3), "warm slice leaked into blue")
        _, Cb0, _ = self.patch_oklab(base, 3)
        _, Cb1, _ = self.patch_oklab(cool, 3)
        self.assertGreater(Cb1, Cb0 * 1.3, "cool slice missed the blue hue")
        self.assertEqual(self.patch_rgb(base, 2), self.patch_rgb(cool, 2), "cool slice leaked into skin")

    # ------------------------------------------------------------------ 8. skinuniformity
    def test_08_skinuniformity_reduces_skin_manifold_spread(self):
        base = self.render([], self.chart, tag="skin_base")
        uni = self.render([{"op": "skinuniformity", "params": {
            "hue_uniformity": 0.8, "chroma_uniformity": 0.6, "luma_uniformity": 0.4}}],
            self.chart, tag="skin_uniform")
        red_idx, yel_idx, anchor_idx = 0, 1, 2
        _, _, h_red0 = self.patch_oklab(base, red_idx)
        _, _, h_yel0 = self.patch_oklab(base, yel_idx)
        _, _, h_red1 = self.patch_oklab(uni, red_idx)
        _, _, h_yel1 = self.patch_oklab(uni, yel_idx)
        spread0 = abs((h_yel0 - h_red0 + 180.0) % 360.0 - 180.0)
        spread1 = abs((h_yel1 - h_red1 + 180.0) % 360.0 - 180.0)
        self.assertLessEqual(spread1, spread0 * 0.5,
                             f"skin hue spread only went {spread0:.2f} -> {spread1:.2f} deg")
        de0 = ciede2000(self.patch_lab(base, red_idx), self.patch_lab(base, yel_idx))
        de1 = ciede2000(self.patch_lab(uni, red_idx), self.patch_lab(uni, yel_idx))
        self.assertGreater(de0, 5.0, "synthetic chart patches are too close to prove anything")
        self.assertLessEqual(de1, de0 * 0.5, f"skin dE2000 only went {de0:.2f} -> {de1:.2f}")
        de_anchor = ciede2000(self.patch_lab(base, anchor_idx), self.patch_lab(uni, anchor_idx))
        self.assertLess(de_anchor, 0.8, "anchor skin patch moved unexpectedly")
        for idx, name in ((3, "blue"), (4, "green")):
            de_ctrl = ciede2000(self.patch_lab(base, idx), self.patch_lab(uni, idx))
            self.assertLess(de_ctrl, 0.5, f"skin uniformity moved {name} by {de_ctrl:.3f} dE2000")
        self.assertEqual(self.patch_rgb(base, 5), self.patch_rgb(uni, 5), "neutral patch moved")

    # ------------------------------------------------------------------ 9. halation / bloom
    def test_09_halation_red_orange_glow_and_neutral_bloom(self):
        base = self.render([], self.dot, tag="hal_base")
        hal = self.render([{"op": "halation", "params": {
            "halation_strength": 0.8, "halation_radius": 24.0, "threshold": 0.85}}],
            self.dot, tag="hal_glow")
        bloom = self.render([{"op": "halation", "params": {
            "bloom_strength": 0.8, "bloom_radius": 24.0, "threshold": 0.85}}],
            self.dot, tag="hal_bloom")
        w, ch = base[0], base[2]

        def px(r, x, y):
            i = (y * w + x) * ch
            return r[3][i], r[3][i + 1], r[3][i + 2]

        # The core of the specular is already at display white, so the visible
        # halo is measured on the ring just outside it.
        glow_pts = [(241, 80), (259, 80), (250, 71), (250, 89), (242, 76)]
        red_orange = 0
        neutral = 0
        for x, y in glow_pts:
            b0, h0, bl0 = px(base, x, y), px(hal, x, y), px(bloom, x, y)
            dh = [h0[c] - b0[c] for c in range(3)]
            db = [bl0[c] - b0[c] for c in range(3)]
            if dh[0] > 200:
                red_orange += 1
                self.assertGreater(dh[0], dh[1], f"halation glow not red-dominant at {x},{y}")
                self.assertGreater(dh[1], dh[2], f"halation glow not orange (G > B) at {x},{y}")
            if db[0] > 200:
                neutral += 1
                self.assertLessEqual(abs(db[0] - db[1]), 2, "bloom glow is not neutral (R vs G)")
                self.assertLessEqual(abs(db[1] - db[2]), 2, "bloom glow is not neutral (G vs B)")
        self.assertGreater(red_orange, 0, "halation produced no red-orange radial glow")
        self.assertGreater(neutral, 0, "bloom produced no neutral radial glow")
        for x, y in ((4, 4), (355, 235), (20, 200), (330, 20)):
            self.assertEqual(px(base, x, y), px(hal, x, y), f"halation touched dark pixel {x},{y}")
            self.assertEqual(px(base, x, y), px(bloom, x, y), f"bloom touched dark pixel {x},{y}")
        above = self.render([{"op": "halation", "params": {
            "halation_strength": 0.8, "bloom_strength": 0.8, "threshold": 8.0}}],
            self.dot, tag="hal_above")
        self.assertEqual(base[3], above[3], "halation fired above its threshold")
        log = self.log_json_render([{"op": "halation", "params": {
            "halation_strength": 1.2, "bloom_strength": 1.0, "halation_radius": 64.0,
            "bloom_radius": 96.0}}, {"op": "agx", "params": {}}], self.dot)
        self.assertEqual(log["audit"]["nan_count"], 0)
        self.assertEqual(log["audit"]["inf_count"], 0)

    # ------------------------------------------------------------------ 10. .btgrade round trip
    def test_10_full_stack_round_trips_and_reports_zero_nan(self):
        if not STACK_PATH.is_file():
            self.skipTest("bench/stacks/p18_track_b_color.json missing")
        out_png = self.tmp / "stack.png"
        grade = self.tmp / "stack.btgrade"
        rc, so, se, _ = btio.run([btio.CLI, str(self.dng), str(out_png),
                                  "--edit-json", str(STACK_PATH), "--overwrite",
                                  "--write-grade", str(grade), "--log-json"])
        self.assertEqual(rc, 0, se[-600:])
        log = json.loads(so)
        self.assertEqual(log["audit"]["nan_count"], 0)
        self.assertEqual(log["audit"]["inf_count"], 0)
        # Grade is positional: blazingtable render <input> [<grade.btgrade>] <output>
        out_replay = self.tmp / "stack_replay.png"
        rc, _so, se, _ = btio.run([btio.CLI, str(self.dng), str(grade), str(out_replay),
                                   "--overwrite", "--no-grade-autoload"])
        self.assertEqual(rc, 0, se[-600:])
        self.assertEqual(btio.png_signature(out_png), btio.png_signature(out_replay),
                         ".btgrade replay drifted from the edit-json render")

    # ------------------------------------------------------------------ 11. 120 Hz bench
    def bench(self, image, tag):
        grade = self.tmp / f"{tag}.btgrade"
        rc, _so, se, _ = btio.run([btio.CLI, str(image), str(self.tmp / f"{tag}_warm.png"),
                                   "--edit-json", str(STACK_PATH), "--overwrite",
                                   "--write-grade", str(grade)])
        self.assertEqual(rc, 0, se[-600:])
        rc, so, se, _ = btio.run([btio.CLI, "bench", str(image), str(grade),
                                  "--frames", "8", "--out-dir", str(self.tmp), "--json"])
        self.assertEqual(rc, 0, se[-600:])
        return json.loads(so)

    def test_11_track_b_stack_scrubs_at_120hz(self):
        if not STACK_PATH.is_file():
            self.skipTest("bench/stacks/p18_track_b_color.json missing")
        dng4k = self.tmp / "synth4k.dng"
        rc, _so, se, _ = btio.run([btio.GEN, str(dng4k), "3840", "2160"])
        self.assertEqual(rc, 0, se[-400:])
        bench = self.bench(dng4k, "synth4k")
        p50_retina = bench["retina_2560_fused"]["p50_ms"]
        p50_4k = bench["retina_4k_fused"]["p50_ms"]
        dispatches = bench["retina_4k_fused"]["dispatches"]
        print(f"\n[P18 Track B bench 4K DNG] retina_2560 p50={p50_retina:.2f} ms "
              f"4K p50={p50_4k:.2f} ms dispatches={dispatches}")
        # WHY: shared virtualized GITHUB_ACTIONS runners are not bare-metal M4 120 Hz targets.
        if os.environ.get("GITHUB_ACTIONS") == "true":
            self.assertTrue(math.isfinite(p50_retina) and p50_retina > 0,
                            f"4K DNG retina p50 not finite/positive: {p50_retina}")
            self.assertTrue(math.isfinite(p50_4k) and p50_4k > 0,
                            f"4K DNG 4K p50 not finite/positive: {p50_4k}")
            self.assertEqual(dispatches, 6, "4K DNG fused stack dispatch count drifted")
            print("[P18 Track B bench 4K DNG] bare-metal M4 120 Hz wall-clock gate deferred on "
                  "GITHUB_ACTIONS=true; measured ms shown above")
        else:
            self.assertLessEqual(p50_retina, 8.33, "Retina scrub missed the 120 Hz budget")
            self.assertLessEqual(p50_4k, 9.5, "4K scrub missed the 120 Hz budget")
        corpus = next((p for p in (
            ROOT / "bench" / "corpus" / "sony-a7ii-random-100",
            ROOT.parent.parent / "blazingtable" / "bench" / "corpus" / "sony-a7ii-random-100",
        ) if p.is_dir()), ROOT / "bench" / "corpus" / "sony-a7ii-random-100")
        frames = sorted(corpus.glob("*.ARW")) if corpus.is_dir() else []
        if not frames:
            print("[P18 Track B bench] real ARW corpus not present locally - skipped")
            return
        bench = self.bench(frames[0], "arw")
        p50_retina = bench["retina_2560_fused"]["p50_ms"]
        p50_4k = bench["retina_4k_fused"]["p50_ms"]
        print(f"[P18 Track B bench 24MP ARW] retina_2560 p50={p50_retina:.2f} ms "
              f"4K p50={p50_4k:.2f} ms peak_rss={bench['peak_rss_mb']:.1f} MB")
        self.assertLessEqual(p50_retina, 8.33, "ARW Retina scrub missed the 120 Hz budget")
        self.assertLessEqual(p50_4k, 9.5, "ARW 4K scrub missed the 120 Hz budget")


if __name__ == "__main__":
    unittest.main(verbosity=2)
