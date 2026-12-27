#!/usr/bin/env python3
"""P19 Track C - differentiable Metal FP32 inverse-grading solver proof.

Covers, on the one blazingtable binary (no CoreML weights, CI-safe / Tier 1):

  * CLI surface      blazingtable match --help / usage errors / honest refusal
                     diagnostics.
  * synthetic solve  exposure + white balance + colorbalancergb + curves look
                     recovered on a RAW frame: before_de00 -> after_de00 drop,
                     skin_de00 < 1.0, temperature params near the ground truth.
  * multi-frame      3 synthetic shoot frames with exposure / colour-cast drift
                     matched against one anchor frame: skin-tone lock < 1.0 dE2000
                     on every frame.
  * round trip       the emitted ops[] render identically through --edit-json and
                     through the --out-grade .btgrade sidecar; .btgrade validates;
                     an independent Python CIEDE2000 confirms the full-res drop.
  * determinism      repeated solves emit bit-identical ops / metrics (solve_ms
                     excluded as it is a wall-clock measurement).
  * performance      < 200 ms solve per frame on M4 (wall-clock assertion deferred
                     on GITHUB_ACTIONS==true) and zero NaN / Inf anywhere.
"""

import json
import math
import os
import pathlib
import re
import shutil
import sys
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "bench"))

import btio  # noqa: E402

REC2020_TO_SRGB = (1.6604910, -0.5876411, -0.0728499,
                   -0.1245505, 1.1328999, -0.0083494,
                   -0.0181508, -0.1005789, 1.1187297)
SRGB_TO_REC2020 = (0.6274039, 0.3292830, 0.0433131,
                   0.0690973, 0.9195404, 0.0113623,
                   0.0163914, 0.0880133, 0.8955953)
SRGB_TO_XYZ = (0.4124564, 0.3575761, 0.1804375,
               0.2126729, 0.7151522, 0.0721750,
               0.0193339, 0.1191920, 0.9503041)
D65_WHITE = (0.95047, 1.0, 1.08883)

SKIN_PATCHES = [
    ("skin_reddish", 0.58, 0.070, 32.0),
    ("skin_yellowish", 0.68, 0.100, 54.0),
    ("skin_anchor", 0.62, 0.085, 42.0),
    ("control_blue", 0.60, 0.120, 260.0),
    ("control_green", 0.60, 0.120, 145.0),
    ("neutral", 0.60, 0.000, 0.0),
]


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
    h = math.radians(hue_deg)
    a, b = C * math.cos(h), C * math.sin(h)
    l_ = L + 0.3963377922 * a + 0.2158037581 * b
    m_ = L - 0.1055613423 * a - 0.0638541748 * b
    s_ = L - 0.0894841821 * a - 1.2914855379 * b
    l, m, s = l_ ** 3, m_ ** 3, s_ ** 3
    return (max(2.1401404110 * l - 1.2463559505 * m + 0.1064317259 * s, 0.0),
            max(-0.8848324528 * l + 2.1631727207 * m - 0.2783615921 * s, 0.0),
            max(-0.0485790580 * l - 0.4544909080 * m + 1.5023562946 * s, 0.0))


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
    h1p = 0.0 if (b1 == 0.0 and a1p == 0.0) else math.degrees(math.atan2(b1, a1p)) % 360.0
    h2p = 0.0 if (b2 == 0.0 and a2p == 0.0) else math.degrees(math.atan2(b2, a2p)) % 360.0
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


def mean_de00_png16(path_a, path_b):
    wa, ha, cha, sa = btio.png_pixels16(path_a)
    wb, hb, chb, sb = btio.png_pixels16(path_b)
    assert (wa, ha) == (wb, hb), f"size mismatch {wa}x{ha} vs {wb}x{hb}"
    total = 0.0
    count = wa * ha
    for i in range(count):
        ia, ib = i * cha, i * chb
        la = png_to_cielab((sa[ia], sa[ia + 1], sa[ia + 2]))
        lb = png_to_cielab((sb[ib], sb[ib + 1], sb[ib + 2]))
        total += ciede2000(la, lb)
    return total / count


def odd_knot_curve(d1, d3, d5, d7):
    o1, o3, o5, o7 = 0.125 + d1, 0.375 + d3, 0.625 + d5, 0.875 + d7
    return [0.0, o1, (o1 + o3) / 2.0, o3, (o3 + o5) / 2.0, o5, (o5 + o7) / 2.0, o7, 1.0]


def write_skin_chart(path, gain=(1.0, 1.0, 1.0), patch_w=64, patch_h=48):
    encoded = []
    for _name, L, C, hue in SKIN_PATCHES:
        rec = oklab_to_rec2020(L, C, hue)
        rec = (rec[0] * gain[0], rec[1] * gain[1], rec[2] * gain[2])
        lin = _mul3(REC2020_TO_SRGB, rec)
        encoded.append([int(round(srgb_oetf(c) * 65535)) for c in lin])
    width, height = patch_w * len(SKIN_PATCHES), patch_h
    rows = []
    for _y in range(height):
        row = []
        for r, g, b in encoded:
            for _x in range(patch_w):
                row.extend((r, g, b))
        rows.append(row)
    btio.write_png16_rgb(path, width, height, rows)
    return width, height


GT_LOOK = [
    {"op": "temperature", "enabled": True, "params": {"red": 2.15, "green": 1.0, "blue": 1.45}},
    {"op": "exposure", "enabled": True, "params": {"exposure": 0.30, "black": 0.0}},
    {"op": "colorbalancergb", "enabled": True,
     "params": {"global_Y": 0.04, "global_C": 0.025, "global_H": 50.0,
                "saturation_global": 0.12, "contrast": 0.10}},
    {"op": "curves", "enabled": True, "params": {"luma": odd_knot_curve(-0.015, -0.010, 0.020, 0.030)}},
]


class TrackCDiffGradingTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = pathlib.Path(tempfile.mkdtemp(prefix="bt_p19_track_c_"))
        cls.dng = cls.tmp / "torture.dng"
        rc, _out, err, _ = btio.run([btio.GEN, str(cls.dng), "512", "352"])
        if rc != 0:
            raise RuntimeError("gen_torture_dng failed: " + err)
        cls.look_spec = btio.write_edit_json(cls.tmp / "look.json", GT_LOOK)
        cls.look_ref = cls.tmp / "look_ref.png"
        rc, _so, se, _ = btio.run([btio.CLI, str(cls.dng), str(cls.look_ref),
                                   "--edit-json", str(cls.look_spec),
                                   "--overwrite", "--no-grade-autoload"])
        if rc != 0:
            raise RuntimeError("reference render failed: " + se[-400:])

        cls.frames = []
        for i, gain in enumerate(((1.0, 1.0, 1.0), (0.72, 0.72, 0.72), (1.18, 1.10, 1.04))):
            f = cls.tmp / f"frame{i}.png"
            write_skin_chart(f, gain)
            cls.frames.append(f)
        anchor_look = [
            {"op": "exposure", "enabled": True, "params": {"exposure": 0.25, "black": 0.0}},
            {"op": "colorbalancergb", "enabled": True,
             "params": {"global_Y": 0.04, "global_C": 0.03, "global_H": 50.0,
                        "saturation_global": 0.10, "contrast": 0.08}},
            {"op": "curves", "enabled": True,
             "params": {"luma": odd_knot_curve(-0.015, -0.010, 0.020, 0.030)}},
            {"op": "skinuniformity", "enabled": True,
             "params": {"hue_uniformity": 0.15, "chroma_uniformity": 0.20, "luma_uniformity": 0.10}},
        ]
        cls.anchor_spec = btio.write_edit_json(cls.tmp / "anchor_look.json", anchor_look)
        cls.anchor = cls.tmp / "anchor.png"
        rc, _so, se, _ = btio.run([btio.CLI, str(cls.frames[0]), str(cls.anchor),
                                   "--edit-json", str(cls.anchor_spec),
                                   "--overwrite", "--no-grade-autoload"])
        if rc != 0:
            raise RuntimeError("anchor render failed: " + se[-400:])

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def match(self, source, reference, *extra, out_grade=None):
        cmd = [str(btio.CLI), "match", "--source", str(source), "--reference", str(reference),
               "--json", *[str(x) for x in extra]]
        if out_grade is not None:
            cmd += ["--out-grade", str(out_grade)]
        proc = btio.run_plain(cmd, timeout=180)
        return proc, proc.stdout

    def match_json(self, source, reference, *extra, out_grade=None):
        proc, stdout = self.match(source, reference, *extra, out_grade=out_grade)
        self.assertEqual(proc.returncode, 0, f"match failed: {proc.stderr[-800:]}")
        doc = json.loads(stdout)
        self.assertTrue(doc.get("ok"), f"match not ok: {stdout[:400]}")
        return doc

    def assert_finite_doc(self, doc):
        text = json.dumps(doc)
        self.assertNotRegex(text, r"(?i)\b(nan|inf|infinity)\b", "non-finite number in the report")
        for key in ("before_de00", "after_de00", "skin_de00", "before_skin_de00", "solve_ms"):
            self.assertTrue(math.isfinite(float(doc[key])), f"{key} is not finite")

    def test_01_cli_surface_and_usage_errors(self):
        proc = btio.run_plain([str(btio.CLI), "match", "--help"])
        self.assertEqual(proc.returncode, 0, proc.stderr[-400:])
        for flag in ("--source", "--reference", "--anchor", "--skin-weight",
                     "--out-grade", "--json", "--max-dim", "--iters"):
            self.assertIn(flag, proc.stdout)
        proc = btio.run_plain([str(btio.CLI), "match", "--reference", str(self.look_ref)])
        self.assertEqual(proc.returncode, 2)
        self.assertIn("MISSING_ARG", proc.stderr)
        proc = btio.run_plain([str(btio.CLI), "match", "--source", str(self.dng)])
        self.assertEqual(proc.returncode, 2)
        proc = btio.run_plain([str(btio.CLI), "match", "--source", str(self.dng),
                               "--reference", str(self.look_ref), "--bogus"])
        self.assertEqual(proc.returncode, 2)
        proc = btio.run_plain([str(btio.CLI), "match", "--source",
                               str(self.tmp / "missing.dng"), "--reference", str(self.look_ref)])
        self.assertEqual(proc.returncode, 2)
        self.assertIn("INPUT_NOT_FOUND", proc.stderr)

    def test_02_raw_exposure_wb_curve_recovery(self):
        doc = self.match_json(self.dng, self.look_ref)
        self.assert_finite_doc(doc)
        self.assertTrue(doc["temperature_solved"], "RAW white balance must be solved")
        self.assertGreater(doc["before_de00"], 4.0, "ground-truth look must differ from neutral")
        self.assertLess(doc["after_de00"], doc["before_de00"] * 0.25,
                        f"after_de00 {doc['after_de00']} did not drop vs {doc['before_de00']}")
        self.assertLess(doc["after_de00"], 1.2)
        self.assertGreater(doc["skin_pixels"], 500, "analysis frame must contain skin pixels")
        self.assertLess(doc["skin_de00"], 1.0,
                        f"skin-tone lock failed: skin_de00={doc['skin_de00']}")
        ops = {op["op"]: op["params"] for op in doc["ops"]}
        self.assertIn("temperature", ops)
        self.assertIn("exposure", ops)
        self.assertIn("colorbalancergb", ops)
        self.assertIn("curves", ops)
        red = ops["temperature"]["red"]
        blue = ops["temperature"]["blue"]
        self.assertTrue(1.85 <= red <= 2.45, f"recovered red WB {red} left the neighbourhood of 2.15")
        self.assertTrue(1.15 <= blue <= 1.75, f"recovered blue WB {blue} left the neighbourhood of 1.45")
        self.assertAlmostEqual(ops["temperature"]["green"], 1.0, places=6)
        self.assertTrue(0.10 <= ops["exposure"]["exposure"] <= 0.55)
        self.assertEqual(len(ops["curves"]["luma"]), 9)

    def test_03_multiframe_skin_tone_lock_against_one_anchor(self):
        self.assertGreater(len(self.frames), 2)
        for idx, frame in enumerate(self.frames):
            doc = self.match_json(frame, self.anchor)
            self.assert_finite_doc(doc)
            self.assertGreater(doc["skin_pixels"], 500, f"frame {idx} has no skin gate pixels")
            self.assertGreater(doc["before_de00"], 3.0)
            self.assertLess(doc["after_de00"], doc["before_de00"] * 0.7,
                            f"frame {idx}: after {doc['after_de00']} vs before {doc['before_de00']}")
            self.assertLess(doc["skin_de00"], 1.0,
                            f"frame {idx} skin-tone lock failed: {doc['skin_de00']}")
            self.assertEqual(doc["skin_de00"] < doc["before_skin_de00"], True,
                             f"frame {idx} skin dE2000 did not improve")
            self.assertTrue(doc["ops"], f"frame {idx} emitted no ops")

    def test_04_ops_roundtrip_edit_json_and_btgrade_sidecar(self):
        grade = self.tmp / "solved.btgrade"
        doc = self.match_json(self.dng, self.look_ref, out_grade=grade)
        self.assertTrue(grade.is_file(), "--out-grade did not write the sidecar")

        ops_spec = btio.write_edit_json(self.tmp / "solved_ops.json", doc["ops"])
        out_edit = self.tmp / "round_edit.png"
        rc, _so, se, _ = btio.run([btio.CLI, str(self.dng), str(out_edit),
                                   "--edit-json", str(ops_spec),
                                   "--overwrite", "--no-grade-autoload"])
        self.assertEqual(rc, 0, se[-500:])

        out_grade = self.tmp / "round_grade.png"
        rc, _so, se, _ = btio.run([btio.CLI, str(self.dng), str(grade), str(out_grade),
                                   "--overwrite", "--no-grade-autoload"])
        self.assertEqual(rc, 0, se[-500:])

        rc, _so, se, _ = btio.run([btio.CLI, "render", "--validate", str(grade)])
        self.assertEqual(rc, 0, f".btgrade sidecar rejected: {se[-500:]}")

        self.assertEqual(btio.png_pixels16(out_edit), btio.png_pixels16(out_grade),
                         "ops[] via --edit-json and the .btgrade sidecar must render identically")

        neutral = self.tmp / "neutral.png"
        rc, _so, se, _ = btio.run([btio.CLI, str(self.dng), str(neutral),
                                   "--overwrite", "--no-grade-autoload"])
        self.assertEqual(rc, 0, se[-500:])
        before_full = mean_de00_png16(neutral, self.look_ref)
        after_full = mean_de00_png16(out_edit, self.look_ref)
        self.assertLess(after_full, before_full * 0.35,
                        f"full-res dE2000 {after_full} did not drop vs {before_full}")
        self.assertLess(after_full, 2.0)
        # WHY: the reported analysis-resolution dE2000 must track the independent full-res check.
        self.assertLess(abs(after_full - doc["after_de00"]), 1.2,
                        f"reported {doc['after_de00']} disagrees with full-res {after_full}")

    def test_05_repeated_solves_are_bit_identical(self):
        doc_a = self.match_json(self.dng, self.look_ref)
        doc_b = self.match_json(self.dng, self.look_ref)
        doc_a.pop("solve_ms", None)
        doc_b.pop("solve_ms", None)
        self.assertEqual(json.dumps(doc_a, sort_keys=True), json.dumps(doc_b, sort_keys=True),
                         "repeated inverse-grade solves diverged")

    def test_06_solve_budget_and_zero_nan_inf(self):
        doc = self.match_json(self.dng, self.look_ref)
        self.assert_finite_doc(doc)
        self.assertGreaterEqual(doc["iters"], 4)
        if os.environ.get("GITHUB_ACTIONS") != "true":
            self.assertLess(doc["solve_ms"], 200.0,
                            f"solve_ms {doc['solve_ms']} exceeded the 200 ms per-frame budget")
        ops_spec = btio.write_edit_json(self.tmp / "finite_ops.json", doc["ops"])
        out = self.tmp / "finite_out.png"
        rc, _so, se, _ = btio.run([btio.CLI, str(self.dng), str(out),
                                   "--edit-json", str(ops_spec),
                                   "--overwrite", "--no-grade-autoload"])
        self.assertEqual(rc, 0, se[-400:])
        w, h, ch, samples = btio.png_pixels16(out)
        self.assertEqual((w, h), (512, 352))
        self.assertGreater(max(samples), 30000, "solved render looks empty / black")

    def test_07_rgb_source_white_balance_note_and_option_gates(self):
        doc = self.match_json(self.frames[0], self.anchor)
        self.assert_finite_doc(doc)
        self.assertFalse(doc["temperature_solved"],
                         "RGB sources ignore white-balance overrides in the engine")
        self.assertIn("RGB", doc.get("note", ""))
        self.assertNotIn("temperature", [op["op"] for op in doc["ops"]],
                         "no useless temperature op may be emitted for RGB sources")

        gated = self.match_json(self.dng, self.look_ref, "--no-curves", "--no-colorslice",
                                "--no-skinuniformity", "--iters", "16", "--max-dim", "128")
        self.assert_finite_doc(gated)
        names = [op["op"] for op in gated["ops"]]
        for frozen in ("curves", "colorslice", "skinuniformity"):
            self.assertNotIn(frozen, names, f"--no-{frozen} was not honoured")

        for weight in ("0", "1"):
            doc = self.match_json(self.dng, self.look_ref, "--skin-weight", weight,
                                  "--max-dim", "128", "--iters", "16")
            self.assert_finite_doc(doc)
            self.assertTrue(doc["ops"])

    def test_09_invalid_numeric_flags_are_rejected_loudly(self):
        bad_cases = (
            ("--skin-weight", "nan"),
            ("--skin-weight", "-1"),
            ("--skin-weight", "inf"),
            ("--skin-weight", "1.5"),
            ("--skin-weight", "abc"),
            ("--max-dim", "10"),
            ("--iters", "0"),
            ("--max-dim", "abc"),
            ("--iters", "xyz"),
        )
        for flag, value in bad_cases:
            with self.subTest(flag=flag, value=value):
                proc, stdout = self.match(self.dng, self.look_ref, flag, value)
                self.assertNotEqual(proc.returncode, 0,
                                    f"{flag} {value} was silently accepted: {stdout[:300]}")
                doc = json.loads(stdout)
                self.assertIs(doc.get("ok"), False,
                              f"{flag} {value} emitted ok!=false: {stdout[:300]}")
                self.assertIn("error", doc, stdout[:300])

    def test_08_studio_rpc_grade_solve_match_matches_cli(self):
        cli_doc = self.match_json(self.dng, self.look_ref, "--max-dim", "128", "--iters", "16")
        store = self.tmp / "studio-store"
        req = {
            "jsonrpc": "2.0",
            "id": 9,
            "method": "grade.solve_match",
            "params": {
                "source": str(self.dng),
                "reference": str(self.look_ref),
                "max_dim": 128,
                "iters": 16,
            },
        }
        rc, so, se, _ = btio.run(
            [btio.CLI, "agent", "--store", str(store), "--rpc", json.dumps(req)],
            timeout=120,
        )
        self.assertEqual(rc, 0, se[-500:] + so[-500:])
        rpc = json.loads(so)
        res = rpc.get("result", {})
        self.assertTrue(res.get("ok"), f"grade.solve_match failed: {rpc}")
        self.assertEqual(res.get("ops"), cli_doc["ops"],
                         "grade.solve_match RPC ops diverged from blazingtable match CLI")
        self.assertAlmostEqual(res["after_de00"], cli_doc["after_de00"], places=3)
        self.assertAlmostEqual(res["skin_de00"], cli_doc["skin_de00"], places=3)


if __name__ == "__main__":
    unittest.main(verbosity=2)
