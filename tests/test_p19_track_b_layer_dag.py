#!/usr/bin/env python3
"""P19 Track B — Unlimited Multi-Instance Compiled Layer DAG proof suite.

Covers, on the real blazingtable engine (Tier 1 / CI-safe):

  * legacy .btgrade byte compatibility: legacy single-op and P18-stack documents
    keep their canonical dump, replay and recompile pixel-identical.
  * multi-instance round-trip across all 9 grading ops (exposure, colorbalancergb,
    toneequal, curves, colorslice, skinuniformity, channelmixerrgb, colorequal,
    lut3d): two stacked instances render, dump both rows, replay from .btgrade
    and recompile from canonical JSON pixel-identically with 0 NaN / 0 Inf.
  * canonical graph hash: invariant under parameter key ordering, sensitive to
    layer ordering (Studio Kernel grade.apply graph_hash).
  * layer DAG validation: duplicate (op, instance) and unknown ops fail loud.
  * ordered masked layer semantics: layer order changes pixels, a drawn ellipse
    mask isolates its region exactly, gradient / path / blurred masks render
    with 0 NaN / 0 Inf.
  * 120 Hz proof: a 10-masked-layer 4K stack scrubs at <= 8.33 ms p50 on the
    bare-metal M4 in one dispatch, with 0 NaN / 0 Inf. Wall-clock is deferred
    only on virtualized GITHUB_ACTIONS runners, exactly like P18.
"""
import json
import math
import os
import pathlib
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
import zlib
from array import array
from concurrent.futures import ThreadPoolExecutor
from itertools import accumulate

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "bench"))

import btio  # noqa: E402

BT = btio.CLI
GEN = btio.GEN
STACK_P18 = ROOT / "bench" / "stacks" / "p18_track_b_color.json"

LAYER_OPS = ("exposure", "colorbalancergb", "toneequal", "curves", "colorslice",
             "skinuniformity", "channelmixerrgb", "colorequal", "lut3d")

LUMAS = {
    "a": [0.0, 0.055, 0.15, 0.315, 0.5, 0.685, 0.85, 0.945, 1.0],
    "b": [0.0, 0.08, 0.2, 0.38, 0.55, 0.72, 0.86, 0.95, 1.0],
}


PARALLEL_RENDERS = min(4, os.cpu_count() or 2)
_PIXEL_CACHE = {}
_FAST_DECODE_CROSSCHECKS = 1


def par_map(fn, items, workers=PARALLEL_RENDERS):
    """Run `fn` over `items` with bounded in-flight renders, re-raising the first failure."""
    if workers <= 1 or len(items) <= 1:
        return [fn(item) for item in items]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(fn, item) for item in items]
    return [f.result() for f in futures]


def _fast_png16(blob):
    """Decode a 16-bit PNG with a C-level Sub/None unfilter; None for any other layout.

    WHY: btio.png_pixels16 unfilters every byte in Python (~57 ms for a 320x220 frame),
    which was 42% of this suite's wall clock across ~86 decodes of the same renders.
    """
    if blob[:8] != b"\x89PNG\r\n\x1a\n":
        return None
    pos = 8
    w = h = bd = ct = 0
    idat = bytearray()
    while pos + 8 <= len(blob):
        ln = struct.unpack(">I", blob[pos:pos + 4])[0]
        tag = blob[pos + 4:pos + 8]
        body = blob[pos + 8:pos + 8 + ln]
        pos += 12 + ln
        if tag == b"IHDR":
            w, h, bd, ct = struct.unpack(">IIBB", body[:10])
        elif tag == b"IDAT":
            idat += body
        elif tag == b"IEND":
            break
    if bd != 16 or ct not in (0, 2, 4, 6):
        return None
    chans = {0: 1, 2: 3, 4: 2, 6: 4}[ct]
    bpp = chans * 2
    stride = w * bpp
    raw = zlib.decompress(bytes(idat))
    recon = bytearray(h * stride)
    for y in range(h):
        head = y * (stride + 1)
        ftype = raw[head]
        row = raw[head + 1:head + 1 + stride]
        base = y * stride
        if ftype == 0:
            recon[base:base + stride] = row
        elif ftype == 1:
            for k in range(bpp):
                acc = array("I", accumulate(row[k::bpp]))
                recon[base + k:base + stride:bpp] = acc.tobytes()[0::4]
        else:
            return None
    n = w * h * chans
    samples = array("H")
    samples.frombytes(bytes(recon[:n * 2]))
    if sys.byteorder == "little":
        samples.byteswap()
    return w, h, chans, samples


def pixels16(path):
    """`btio.png_pixels16` output, memoised by PNG content and decoded by `_fast_png16`."""
    blob = pathlib.Path(path).read_bytes()
    hit = _PIXEL_CACHE.get(blob)
    if hit is not None:
        return hit
    out = _fast_png16(blob)
    if out is None:
        w, h, ch, samples = btio.png_pixels16(path)
        out = (w, h, ch, array("H", samples))
    elif _FAST_DECODE_CROSSCHECKS > 0:
        globals()["_FAST_DECODE_CROSSCHECKS"] = _FAST_DECODE_CROSSCHECKS - 1
        w, h, ch, samples = btio.png_pixels16(path)
        assert (w, h, ch, tuple(samples)) == (w, h, ch, tuple(out[3])), \
            f"fast PNG16 decode drifted on {path}"
    _PIXEL_CACHE[blob] = out
    return out


def write_cube(path, swap):
    lines = ["LUT_3D_SIZE 2"]
    for b in (0, 1):
        for g in (0, 1):
            for r in (0, 1):
                rgb = (g, b, r) if swap else (r, g, b)
                lines.append(" ".join(f"{c:.1f}" for c in rgb))
    path.write_text("\n".join(lines) + "\n")


def op_two_param_sets(op, cube_a, cube_b):
    if op == "exposure":
        return ({"exposure": 0.4}, {"exposure": -0.3, "black": 0.02})
    if op == "colorbalancergb":
        return ({"contrast": 0.1, "vibrance": 0.2, "global_C": 0.05},
                {"global_Y": -0.05, "shadows_C": 0.04})
    if op == "toneequal":
        return ({"ev": [0.1, 0.1, 0.05, 0.0, 0.0, 0.0, -0.05, -0.1, -0.1]},
                {"ev": [-0.1, -0.05, 0.0, 0.0, 0.0, 0.05, 0.1, 0.1, 0.05],
                 "exposure_boost": 0.2})
    if op == "curves":
        return ({"luma": LUMAS["a"]}, {"hue_vs_sat": [1.1, 1.1, 1.0, 1.0, 1.0, 1.0, 1.0, 1.05]})
    if op == "colorslice":
        return ({"hue_center": 30.0, "hue_range": 60.0, "hue_shift": 2.0,
                 "sat_shift": 0.1, "density": 0.25},
                {"hue_center": 250.0, "hue_range": 40.0, "hue_shift": -3.0,
                 "sat_shift": -0.2, "luma_shift": 0.05})
    if op == "skinuniformity":
        return ({"hue_uniformity": 0.5, "chroma_uniformity": 0.4, "luma_uniformity": 0.2},
                {"anchor_hue": 38.0, "hue_uniformity": 0.8,
                 "chroma_uniformity": 0.6, "smoothness": 0.5})
    if op == "channelmixerrgb":
        return ({"adaptation": 4, "clip": True},
                {"adaptation": 1, "x": 0.45, "y": 0.41, "clip": True})
    if op == "colorequal":
        return ({"hue_shift": 2.0, "smoothing_hue": 1.0, "threshold": 0.1,
                 "sat_red": 1.2, "hue_red": 6.0, "bright_red": 1.1},
                {"hue_shift": -1.0, "smoothing_hue": 0.8, "threshold": 0.05,
                 "sat_blue": 0.8, "bright_blue": 0.9})
    if op == "lut3d":
        return ({"filepath": str(cube_a), "colorspace": 0},
                {"filepath": str(cube_b), "colorspace": 0})
    raise AssertionError(op)


def ellipse(cx, cy, rx, ry, feather=0.08, opacity=100.0, state=3):
    return {"shapes": [{"kind": 0, "cx": cx, "cy": cy, "rx": rx, "ry": ry,
                        "feather": feather, "opacity": opacity, "state": state}]}


def layer_stack_10_masked():
    """Ten ordered masked grading layers covering the multi-instance op family."""
    return [
        {"op": "exposure", "instance": 0, "params": {"exposure": 0.25},
         "mask": ellipse(0.20, 0.35, 0.22, 0.20, 0.10)},
        {"op": "curves", "instance": 0, "params": {"luma": LUMAS["a"]},
         "mask": ellipse(0.27, 0.35, 0.22, 0.20, 0.10)},
        {"op": "colorbalancergb", "instance": 0, "params": {"contrast": 0.08, "vibrance": 0.12},
         "mask": ellipse(0.34, 0.35, 0.22, 0.20, 0.10)},
        {"op": "exposure", "instance": 1, "params": {"exposure": -0.2},
         "mask": ellipse(0.41, 0.35, 0.22, 0.20, 0.10)},
        {"op": "colorslice", "instance": 0,
         "params": {"hue_center": 30.0, "hue_range": 60.0, "hue_shift": 2.0,
                    "sat_shift": 0.1, "density": 0.25},
         "mask": ellipse(0.48, 0.35, 0.22, 0.20, 0.10)},
        {"op": "curves", "instance": 1,
         "params": {"hue_vs_sat": [1.08, 1.08, 1.0, 1.0, 1.0, 1.0, 1.0, 1.05]},
         "mask": ellipse(0.55, 0.35, 0.22, 0.20, 0.10)},
        {"op": "skinuniformity", "instance": 0,
         "params": {"hue_uniformity": 0.5, "chroma_uniformity": 0.4, "luma_uniformity": 0.2},
         "mask": ellipse(0.62, 0.35, 0.22, 0.20, 0.10)},
        {"op": "channelmixerrgb", "instance": 0,
         "params": {"adaptation": 1, "x": 0.31, "y": 0.33, "clip": True},
         "mask": ellipse(0.69, 0.35, 0.22, 0.20, 0.10)},
        {"op": "colorequal", "instance": 0,
         "params": {"hue_shift": 1.0, "smoothing_hue": 1.0, "threshold": 0.1, "sat_red": 1.1},
         "mask": ellipse(0.76, 0.35, 0.22, 0.20, 0.10)},
        {"op": "colorbalancergb", "instance": 1, "params": {"vibrance": 0.1, "contrast": 0.05},
         "mask": ellipse(0.83, 0.35, 0.22, 0.20, 0.10)},
    ]


class TrackBLayerDagTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = pathlib.Path(tempfile.mkdtemp(prefix="bt_p19_track_b_"))
        cls.dng = cls.tmp / "torture.dng"
        rc, _so, se, _ = btio.run([GEN, str(cls.dng), "320", "220"])
        if rc != 0:
            raise RuntimeError("gen_torture_dng failed: " + se)
        cls.cube_a = cls.tmp / "lut_a.cube"
        cls.cube_b = cls.tmp / "lut_b.cube"
        write_cube(cls.cube_a, False)
        write_cube(cls.cube_b, True)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def render(self, ops, tag="r", image=None, grade_out=None, extra=()):
        spec = self.tmp / f"spec_{tag}.json"
        spec.write_text(json.dumps({"ops": ops}))
        out = self.tmp / f"out_{tag}.png"
        cmd = [BT, "render", str(image or self.dng), str(out), "--edit-json", str(spec),
               "--overwrite", "--no-grade-autoload", "--log-json"]
        if grade_out is not None:
            cmd += ["--write-grade", str(grade_out)]
        cmd += list(extra)
        rc, so, se, _ = btio.run(cmd, timeout=300)
        self.assertEqual(rc, 0, f"render failed: {se[-600:]}")
        return pixels16(out), json.loads(so), out

    def replay(self, grade, tag="rp"):
        out = self.tmp / f"out_{tag}.png"
        rc, _so, se, _ = btio.run([BT, "render", str(self.dng), str(grade), str(out),
                                   "--overwrite", "--no-grade-autoload", "--log-json"], timeout=300)
        self.assertEqual(rc, 0, f"replay failed: {se[-600:]}")
        return pixels16(out)

    def dump(self, grade):
        rc, so, se, _ = btio.run([BT, "render", "--dump-grade-json", str(grade)], timeout=120)
        self.assertEqual(rc, 0, f"dump failed: {se[-400:]}")
        return json.loads(so)

    def validate(self, ops):
        spec = self.tmp / "validate.json"
        spec.write_text(json.dumps({"ops": ops}))
        rc, so, se, _ = btio.run([BT, "render", "--validate", str(spec)], timeout=120)
        return rc, (so + se)

    def px(self, img, x, y):
        w, ch, s = img[0], img[2], img[3]
        i = (y * w + x) * ch
        return (s[i], s[i + 1], s[i + 2])


    def test_01_schema_publishes_nine_multi_instance_grading_ops(self):
        rc, so, se, _ = btio.run([BT, "schema", "ops"])
        self.assertEqual(rc, 0, se[-400:])
        ops = json.loads(so)
        for op in LAYER_OPS:
            self.assertIn(op, ops, f"{op} missing from schema ops")
            self.assertTrue(ops[op].get("multi_instance"), f"{op} not published multi_instance")
            self.assertTrue(ops[op].get("mask"), f"{op} missing ModuleMask support")
        rc, so, se, _ = btio.run([BT, "agent", "--describe"])
        self.assertEqual(rc, 0, se[-400:])
        desc = json.loads(so)
        self.assertTrue(set(LAYER_OPS) <= set(desc.get("multi_instance_ops") or ()),
                        desc.get("multi_instance_ops"))


    def test_02_legacy_btgrade_round_trip_is_pixel_and_dump_exact(self):
        legacy_docs = {
            "p18_stack": json.loads(STACK_P18.read_text())["ops"] if STACK_P18.is_file() else None,
            "canonical_pair": [
                {"op": "exposure", "params": {"exposure": 0.35, "black": 0.01}},
                {"op": "colorbalancergb", "params": {"contrast": 0.08, "vibrance": 0.1}},
                {"op": "curves", "params": {"luma": LUMAS["a"]}},
                {"op": "agx", "params": {}},
            ],
        }
        def legacy_round_trip(item):
            name, ops = item
            if ops is None:
                return
            grade = self.tmp / f"legacy_{name}.btgrade"
            direct, log, out_png = self.render(ops, tag=f"legacy_{name}", grade_out=grade)
            self.assertEqual(log["audit"]["nan_count"], 0, name)
            self.assertEqual(log["audit"]["inf_count"], 0, name)
            dumped = self.dump(grade)
            self.assertEqual(dumped.get("format", "blazingtable-grade"), "blazingtable-grade")
            replay = self.replay(grade, tag=f"legacy_{name}_rp")
            self.assertEqual(direct[3], replay[3], f"{name}: .btgrade replay drifted")
            recompiled, log2, _ = self.render(dumped["ops"], tag=f"legacy_{name}_rc")
            self.assertEqual(direct[3], recompiled[3], f"{name}: canonical JSON recompile drifted")
            again_grade = self.tmp / f"legacy_{name}_again.btgrade"
            self.render(dumped["ops"], tag=f"legacy_{name}_again", grade_out=again_grade)
            self.assertEqual(self.dump(again_grade)["ops"], dumped["ops"],
                             f"{name}: canonical dump is not a fixpoint")
            self.assertEqual(log2["audit"]["nan_count"], 0, name)

        par_map(legacy_round_trip, list(legacy_docs.items()))

    def test_03_legacy_single_op_documents_emit_one_canonical_row(self):
        def single_op_round_trip(op):
            p0, _p1 = op_two_param_sets(op, self.cube_a, self.cube_b)
            grade = self.tmp / f"single_{op}.btgrade"
            direct, log, _ = self.render([{"op": op, "params": p0}], tag=f"single_{op}", grade_out=grade)
            self.assertEqual(log["audit"]["nan_count"], 0, op)
            dumped = self.dump(grade)
            rows = [o for o in dumped["ops"] if o["op"] == op]
            self.assertEqual(len(rows), 1, f"{op}: expected one canonical row, got {rows}")
            self.assertTrue(rows[0].get("enabled", True), op)
            self.assertEqual(rows[0].get("instance", 0), 0, op)
            replay = self.replay(grade, tag=f"single_{op}_rp")
            self.assertEqual(direct[3], replay[3], f"{op}: single-op .btgrade replay drifted")

        par_map(single_op_round_trip, LAYER_OPS)

    def test_04_multi_instance_round_trip_across_all_nine_ops(self):
        def two_instance_round_trip(op):
            p0, p1 = op_two_param_sets(op, self.cube_a, self.cube_b)
            one, log1, _ = self.render([{"op": op, "instance": 0, "params": p0}],
                                       tag=f"mi1_{op}")
            self.assertEqual(log1["audit"]["nan_count"], 0, op)
            two_ops = [{"op": op, "instance": 0, "params": p0},
                       {"op": op, "instance": 1, "params": p1}]
            grade = self.tmp / f"mi_{op}.btgrade"
            direct, log, _ = self.render(two_ops, tag=f"mi2_{op}", grade_out=grade)
            self.assertEqual(log["audit"]["nan_count"], 0, op)
            self.assertEqual(log["audit"]["inf_count"], 0, op)
            self.assertNotEqual(one[3], direct[3],
                                f"{op}: second instance had no pixel effect")
            dumped = self.dump(grade)
            rows = [o for o in dumped["ops"] if o["op"] == op]
            self.assertEqual([r.get("instance", 0) for r in rows], [0, 1],
                             f"{op}: instance rows lost in canonical dump: {rows}")
            self.assertTrue(all(r.get("enabled", True) for r in rows), op)
            replay = self.replay(grade, tag=f"mi_rp_{op}")
            self.assertEqual(direct[3], replay[3], f"{op}: multi-instance .btgrade replay drifted")
            recompiled, log2, _ = self.render(dumped["ops"], tag=f"mi_rc_{op}")
            self.assertEqual(log2["audit"]["nan_count"], 0, op)
            self.assertEqual(direct[3], recompiled[3],
                             f"{op}: multi-instance canonical JSON recompile drifted")

        par_map(two_instance_round_trip, LAYER_OPS)

    def test_05_multi_instance_mask_carries_per_layer(self):
        p0 = {"exposure": -1.2}
        p1 = {"exposure": -1.2}
        base, _l0, _ = self.render([
            {"op": "curves", "instance": 0, "params": {}},
            {"op": "exposure", "instance": 0, "params": {"exposure": 0.0}},
            {"op": "exposure", "instance": 1, "params": {"exposure": 0.0}},
        ], tag="mi_mask_base")
        masked_ops = [
            {"op": "curves", "instance": 0, "params": {}},
            {"op": "exposure", "instance": 0, "params": p0, "mask": ellipse(0.2, 0.2, 0.15, 0.15)},
            {"op": "exposure", "instance": 1, "params": p1, "mask": ellipse(0.8, 0.8, 0.15, 0.15)},
        ]
        grade = self.tmp / "mi_mask.btgrade"
        direct, log, _ = self.render(masked_ops, tag="mi_mask", grade_out=grade)
        self.assertEqual(log["audit"]["nan_count"], 0)
        dumped = self.dump(grade)
        rows = [o for o in dumped["ops"] if o["op"] == "exposure"]
        self.assertEqual([r.get("instance", 0) for r in rows], [0, 1])
        self.assertIn("mask", rows[0])
        self.assertIn("mask", rows[1])
        replay = self.replay(grade, tag="mi_mask_rp")
        self.assertEqual(direct[3], replay[3], "per-layer masks lost across .btgrade")
        w, h = base[0], base[1]
        self.assertEqual(self.px(base, w // 2, h // 2), self.px(direct, w // 2, h // 2),
                         "masked instances touched the unmasked centre")
        self.assertNotEqual(self.px(base, int(0.2 * w), int(0.2 * h)),
                            self.px(direct, int(0.2 * w), int(0.2 * h)),
                            "first masked instance was not applied")


    def test_06_graph_hash_is_param_order_invariant_and_layer_order_sensitive(self):
        store = self.tmp / "hash_store"
        ops_a = [
            {"op": "exposure", "instance": 0, "params": {"exposure": 0.2, "black": 0.01}},
            {"op": "curves", "instance": 0, "params": {"luma": LUMAS["a"]}},
            {"op": "colorbalancergb", "instance": 0, "params": {"contrast": 0.08, "vibrance": 0.1}},
        ]
        ops_same_reordered_params = [
            {"op": "exposure", "instance": 0, "params": {"black": 0.01, "exposure": 0.2}},
            {"op": "curves", "instance": 0, "params": {"luma": LUMAS["a"]}},
            {"op": "colorbalancergb", "instance": 0, "params": {"vibrance": 0.1, "contrast": 0.08}},
        ]
        ops_swapped = list(reversed(ops_a))
        reqs = []
        rid = 1
        docs = [("a", ops_a), ("b", ops_same_reordered_params), ("c", ops_swapped)]
        for doc, ops in docs:
            reqs.append({"jsonrpc": "2.0", "id": rid, "method": "doc.open",
                         "params": {"doc": doc, "path": str(self.dng)}})
            rid += 1
            reqs.append({"jsonrpc": "2.0", "id": rid, "method": "grade.apply",
                         "params": {"doc": doc, "expect_head": "*", "ops": ops,
                                    "actor": {"kind": "human", "id": "p19-track-b"}}})
            rid += 1
        body = "\n".join(json.dumps(q) for q in reqs)
        r = subprocess.run([str(BT), "agent", "--store", str(store), "--rpc-file", "-"],
                           input=body, capture_output=True, text=True, timeout=300)
        self.assertEqual(r.returncode, 0, r.stderr[-400:])
        lines = [json.loads(ln) for ln in r.stdout.splitlines() if ln.strip()]
        self.assertEqual(len(lines), 6, r.stdout[-400:])
        gh = {}
        for i, (_doc, _ops) in enumerate(docs):
            res = lines[1 + 2 * i].get("result") or {}
            gh[_doc] = res.get("graph_hash", "")
            self.assertEqual(len(gh[_doc]), 64, str(lines[1 + 2 * i])[:300])
        self.assertEqual(gh["a"], gh["b"],
                         "graph hash changed under parameter key reordering")
        self.assertNotEqual(gh["a"], gh["c"],
                            "graph hash did not change when layer order was swapped")


    def test_07_layer_dag_rejects_invalid_documents(self):
        dup = [
            {"op": "curves", "instance": 0, "params": {"luma": LUMAS["a"]}},
            {"op": "curves", "instance": 0, "params": {"luma": LUMAS["b"]}},
        ]
        rc, out = self.validate(dup)
        self.assertEqual(rc, 3, out[-300:])
        self.assertIn("LAYER_DAG_DUPLICATE_PRIORITY", out)

        rc, out = self.validate([{"op": "definitely_not_an_op", "params": {}}])
        self.assertNotEqual(rc, 0, out[-300:])

        rc, out = self.validate([
            {"op": "curves", "instance": 0, "params": {"luma": LUMAS["a"]}},
            {"op": "curves", "instance": 1, "params": {}, "mask": {"space": "bogus"}},
        ])
        self.assertNotEqual(rc, 0, out[-300:])

        bad_spec = self.tmp / "bad_float.json"
        bad_spec.write_text('{"ops":[{"op":"curves","instance":0,"params":{"luma":'
                            '[0.0,1e400,0.25,0.375,0.5,0.625,0.75,0.875,1.0]}},'
                            '{"op":"exposure","instance":0,"params":{"exposure":0.0}}]}')
        rc, so, se, _ = btio.run([BT, "render", "--validate", str(bad_spec)], timeout=120)
        self.assertNotEqual(rc, 0, (so + se)[-300:])


    def test_08_layer_order_and_mask_isolation(self):
        base_ops = [
            {"op": "exposure", "instance": 0, "params": {"exposure": -1.2}},
            {"op": "curves", "instance": 0, "params": {"luma": LUMAS["a"]}},
        ]
        neutral = [
            {"op": "exposure", "instance": 0, "params": {"exposure": 0.0}},
            {"op": "curves", "instance": 0, "params": {"luma": LUMAS["a"]}},
            {"op": "exposure", "instance": 1, "params": {"exposure": 0.0}},
        ]
        masked = [
            {"op": "exposure", "instance": 0, "params": {"exposure": 0.0}},
            {"op": "curves", "instance": 0, "params": {"luma": LUMAS["a"]}},
            {"op": "exposure", "instance": 1, "params": {"exposure": -1.0},
             "mask": ellipse(0.5, 0.5, 0.3, 0.28, 0.05)},
        ]
        gradient = {"shapes": [{"kind": 2, "cx": 0.5, "cy": 0.5, "rx": 0.5, "ry": 0.5,
                                "rotation": 0.0, "feather": 0.25, "opacity": 1.0, "state": 3}]}
        path = {"shapes": [{"kind": 4, "cx": 0.5, "cy": 0.5, "rx": 0.3, "ry": 0.3,
                            "feather": 0.04, "opacity": 1.0, "state": 3,
                            "points": [[0.25, 0.25], [0.75, 0.25], [0.75, 0.75], [0.25, 0.75]]}]}
        blurred = {"opacity": 100.0,
                   "shapes": [{"kind": 0, "cx": 0.5, "cy": 0.5, "rx": 0.3, "ry": 0.28,
                               "feather": 0.08, "opacity": 1.0, "state": 3}],
                   "blend": {"blur_radius": 6.0}}
        shape_jobs = [
            (name, [
                {"op": "exposure", "instance": 0, "params": {"exposure": 0.0}},
                {"op": "curves", "instance": 0, "params": {"luma": LUMAS["a"]}},
                {"op": "exposure", "instance": 1, "params": {"exposure": -0.8}, "mask": mask},
            ], f"mask_{name}")
            for name, mask in (("gradient", gradient), ("path", path), ("blurred", blurred))
        ]
        rendered = par_map(lambda job: self.render(job[0], tag=job[1]), [
            (base_ops, "ord_a"), (list(reversed(base_ops)), "ord_b"),
            (neutral, "mask_base"), (masked, "mask_ellipse"),
        ] + [(ops, tag) for _name, ops, tag in shape_jobs])
        (a_img, loga, _), (b_img, logb, _), (base, _l, _), (mk, logm, _) = rendered[:4]
        self.assertEqual(loga["audit"]["nan_count"], 0)
        self.assertNotEqual(a_img[3], b_img[3], "layer ordering did not affect pixels")
        self.assertEqual(logm["audit"]["nan_count"], 0)
        w, h = base[0], base[1]
        for yy in range(2, 8):
            for xx in range(2, 8):
                self.assertEqual(self.px(base, xx, yy), self.px(mk, xx, yy),
                                 f"ellipse mask leaked into corner pixel ({xx},{yy})")
        self.assertNotEqual(self.px(base, w // 2, h // 2), self.px(mk, w // 2, h // 2),
                            "ellipse mask did not act at its centre")

        for (name, _ops, _tag), (img, log, _) in zip(shape_jobs, rendered[4:]):
            self.assertEqual(log["audit"]["nan_count"], 0, name)
            self.assertEqual(log["audit"]["inf_count"], 0, name)
            self.assertNotEqual(base[3], img[3], f"{name} mask had no effect")


    def test_09_single_pass_matches_multipass_tail_and_colorin(self):
        layers = [
            {"op": "exposure", "instance": 0, "params": {"exposure": 0.3},
             "mask": ellipse(0.3, 0.4, 0.25, 0.22, 0.1)},
            {"op": "curves", "instance": 0, "params": {"luma": LUMAS["a"]},
             "mask": ellipse(0.6, 0.5, 0.25, 0.22, 0.1)},
            {"op": "colorbalancergb", "instance": 0, "params": {"contrast": 0.1, "vibrance": 0.15}},
        ]
        tail = [
            {"op": "primaries", "params": {"red_purity": 0.2}},
            {"op": "rgblevels", "params": {"black": 0.02, "gray": 0.45, "white": 0.98}},
            {"op": "filmicrgb", "params": {"contrast": 1.2}},
        ]
        single = layers + tail
        force_multipass_layer = {
            "op": "exposure", "instance": 9, "params": {"exposure": 0.0},
            "mask": {"opacity": 0.0,
                     "shapes": [{"kind": 0, "cx": 0.5, "cy": 0.5, "rx": 0.2, "ry": 0.2,
                                 "feather": 0.05, "opacity": 1.0, "state": 3}],
                     "blend": {"blur_radius": 0.5}},
        }
        (img_single, log_s, _), (img_multi, log_m, _) = par_map(
            lambda job: self.render(job[0], tag=job[1]),
            [(single, "sp_single"), (single + [force_multipass_layer], "sp_multi")])
        self.assertEqual(log_s["audit"]["nan_count"], 0)
        self.assertEqual(log_m["audit"]["nan_count"], 0)
        self.assertEqual(img_single[3], img_multi[3],
                         "single-dispatch finish drifted from the multi-pass tail path")


    def pixel_diff_stats(self, a, b):
        self.assertEqual((a[0], a[1], a[2]), (b[0], b[1], b[2]), "frame geometry drifted")
        sa, sb = a[3], b[3]
        self.assertEqual(len(sa), len(sb), "pixel sample count drifted")
        diffs = sorted(abs(x - y) for x, y in zip(sa, sb))
        worst = diffs[-1] if diffs else 0
        total = sum(diffs)
        p99 = diffs[min(len(diffs) - 1, int(len(diffs) * 0.99))] if diffs else 0
        return worst, total / max(1, len(diffs)), p99

    def blurred_ellipse(self, cx, cy, rx, ry, blur=2.0):
        return {"opacity": 100.0,
                "shapes": [{"kind": 0, "cx": cx, "cy": cy, "rx": rx, "ry": ry,
                            "feather": 0.04, "opacity": 1.0, "state": 3}],
                "blend": {"blur_radius": blur}}

    def test_11_multi_group_18_and_19_layers_match_single_exposure(self):
        ref_img, lr, _ = self.render(
            [{"op": "exposure", "instance": 0, "params": {"exposure": 1.6}}], tag="mg_ref")
        self.assertEqual(lr["audit"]["nan_count"], 0)
        self.assertEqual(lr["audit"]["inf_count"], 0)

        ops18 = [{"op": "exposure", "instance": i, "params": {"exposure": 0.1}}
                 for i in range(16)]
        ops18 += [
            {"op": "curves", "instance": 0, "params": {}},
            {"op": "exposure", "instance": 16, "params": {"exposure": 0.0}},
        ]
        self.assertEqual(len(ops18), 18)
        img18, log18, _ = self.render(ops18, tag="mg_18")
        self.assertEqual(log18["audit"]["nan_count"], 0)
        self.assertEqual(log18["audit"]["inf_count"], 0)
        self.assertGreaterEqual(log18["dispatches"], 2,
                                "18-layer stack did not paginate into multiple groups")
        worst18, mean18, p99_18 = self.pixel_diff_stats(ref_img, img18)
        print(f"\n[P19 Track B multi-group 18] worst={worst18} p99={p99_18} mean={mean18:.4f} "
              f"dispatches={log18['dispatches']} fused_ops={log18['fused_ops']}")
        # WHY: 16 chained FP32 +0.10 EV multiplies differ from one +1.60 EV multiply only
        # WHY: by rounding, which amplifies to a few LSB at the clipped highlight ceiling.
        self.assertLessEqual(p99_18, 2, f"18-layer DAG drifted from +1.60 EV: p99={p99_18}")
        self.assertLessEqual(worst18, 16, f"18-layer DAG highlight drift too high: worst={worst18}")
        self.assertLess(mean18, 0.1, f"18-layer DAG mean drift too high: mean={mean18}")

        ops19 = [{"op": "curves", "instance": 0, "params": {}}]
        ops19 += [{"op": "exposure", "instance": i, "params": {"exposure": 0.1}}
                  for i in range(16)]
        ops19 += [
            {"op": "exposure", "instance": 16, "params": {"exposure": 0.0}},
            {"op": "exposure", "instance": 17, "params": {"exposure": 0.0}},
        ]
        self.assertEqual(len(ops19), 19)
        img19, log19, _ = self.render(ops19, tag="mg_19")
        self.assertEqual(log19["audit"]["nan_count"], 0)
        self.assertEqual(log19["audit"]["inf_count"], 0)
        self.assertGreaterEqual(log19["dispatches"], 2,
                                "19-layer stack did not paginate into multiple groups")
        worst19, mean19, p99_19 = self.pixel_diff_stats(ref_img, img19)
        print(f"\n[P19 Track B multi-group 19] worst={worst19} p99={p99_19} mean={mean19:.4f} "
              f"dispatches={log19['dispatches']} fused_ops={log19['fused_ops']}")
        self.assertLessEqual(p99_19, 2, f"19-layer DAG drifted from +1.60 EV: p99={p99_19}")
        self.assertLessEqual(worst19, 16, f"19-layer DAG highlight drift too high: worst={worst19}")
        self.assertLess(mean19, 0.1, f"19-layer DAG mean drift too high: mean={mean19}")

    def test_12_mid_stack_lut3d_preserves_surrounding_layers(self):
        ref_ops = [
            {"op": "exposure", "instance": 0, "params": {"exposure": 1.5}},
            {"op": "lut3d", "instance": 0,
             "params": {"filepath": str(self.cube_a), "colorspace": 0}},
        ]
        with_tail = ref_ops + [
            {"op": "exposure", "instance": 1, "params": {"exposure": 0.0}},
        ]
        ref_img, log_r, _ = self.render(ref_ops, tag="lut_mid_ref")
        img, log_t, _ = self.render(with_tail, tag="lut_mid_tail")
        self.assertEqual(log_r["audit"]["nan_count"], 0)
        self.assertEqual(log_t["audit"]["nan_count"], 0)
        self.assertEqual(log_t["audit"]["inf_count"], 0)
        worst, mean, _p99 = self.pixel_diff_stats(ref_img, img)
        print(f"\n[P19 Track B mid-stack lut3d] worst={worst} mean={mean:.4f}")
        self.assertLessEqual(worst, 2,
                             "mid-stack lut3d lost the +1.5 EV layers before it")
        neutral, _ln, _ = self.render(
            [{"op": "exposure", "instance": 0, "params": {"exposure": 0.0}}], tag="lut_mid_neutral")
        self.assertNotEqual(neutral[3], img[3], "mid-stack lut3d stack had no pixel effect")

    def test_13_multi_group_buffered_mask_slots_stay_isolated(self):
        mask_a = self.blurred_ellipse(0.22, 0.35, 0.14, 0.16, 2.0)
        mask_b = self.blurred_ellipse(0.78, 0.62, 0.14, 0.16, 2.0)
        mask_zero = self.blurred_ellipse(0.50, 0.50, 0.20, 0.20, 2.0)
        ops = [
            {"op": "curves", "instance": 0, "params": {}},
            {"op": "exposure", "instance": 0, "params": {"exposure": 1.0}, "mask": mask_a},
        ]
        for i in range(1, 8):
            ops.append({"op": "exposure", "instance": i, "params": {"exposure": 0.0},
                        "mask": mask_zero})
        ops.append({"op": "exposure", "instance": 8, "params": {"exposure": 0.5}, "mask": mask_b})
        self.assertEqual(len(ops), 10)
        img, log, _ = self.render(ops, tag="mask_groups")
        self.assertEqual(log["audit"]["nan_count"], 0)
        self.assertEqual(log["audit"]["inf_count"], 0)
        self.assertGreaterEqual(log["dispatches"], 2,
                                "9 buffered masks did not paginate into multiple groups")

        ref_ops = [
            {"op": "curves", "instance": 0, "params": {}},
            {"op": "exposure", "instance": 0, "params": {"exposure": 1.0}, "mask": mask_a},
            {"op": "exposure", "instance": 1, "params": {"exposure": 0.5}, "mask": mask_b},
        ]
        ref_img, log_r, _ = self.render(ref_ops, tag="mask_groups_ref")
        self.assertEqual(log_r["audit"]["nan_count"], 0)
        worst, mean, _p99 = self.pixel_diff_stats(ref_img, img)
        print(f"\n[P19 Track B multi-group buffered masks] worst={worst} mean={mean:.4f}")
        self.assertLessEqual(worst, 2,
                             f"buffered mask slots leaked across groups: worst={worst}")
        self.assertLess(mean, 0.25, f"buffered mask slot drift too high: mean={mean}")

        base_img, _lb, _ = self.render(
            [{"op": "curves", "instance": 0, "params": {}}], tag="mask_groups_base")
        w, h = img[0], img[1]
        self.assertNotEqual(self.px(base_img, int(0.22 * w), int(0.35 * h)),
                            self.px(img, int(0.22 * w), int(0.35 * h)),
                            "group 0 slot 0 (+1.0 EV) mask had no effect")
        self.assertNotEqual(self.px(base_img, int(0.78 * w), int(0.62 * h)),
                            self.px(img, int(0.78 * w), int(0.62 * h)),
                            "group 1 slot 0 (+0.5 EV) mask had no effect")
        self.assertNotEqual(self.px(img, int(0.22 * w), int(0.35 * h)),
                            self.px(img, int(0.78 * w), int(0.62 * h)),
                            "asymmetric +1.0 EV / +0.5 EV masked layers collapsed to one value")

    def test_14_patch_add_instance_stacks_layers(self):
        spec = self.tmp / "patch_stack.json"
        spec.write_text(json.dumps({
            "ops": [{"op": "curves", "instance": 0, "params": {}}],
            "patches": [{"action": "add_instance", "op": "curves", "instance": 1,
                         "params": {"luma": LUMAS["a"]}}],
        }))
        out = self.tmp / "out_patch_stack.png"
        rc, so, se, _ = btio.run([BT, "render", str(self.dng), str(out), "--edit-json", str(spec),
                                  "--overwrite", "--no-grade-autoload", "--log-json"], timeout=300)
        self.assertEqual(rc, 0, se[-600:])
        log = json.loads(so)
        self.assertEqual(log["audit"]["nan_count"], 0)
        patched = pixels16(out)
        direct, _ld, _ = self.render([
            {"op": "curves", "instance": 0, "params": {}},
            {"op": "curves", "instance": 1, "params": {"luma": LUMAS["a"]}},
        ], tag="patch_stack_ref")
        id_only, _li, _ = self.render(
            [{"op": "curves", "instance": 0, "params": {}}], tag="patch_stack_id")
        self.assertNotEqual(id_only[3], patched[3],
                            "patch add_instance curves was silently overwritten")
        self.assertEqual(direct[3], patched[3],
                         "patch add_instance did not stack identically to two ops[] layers")

    def bench(self, image, grade, tag, stack_path=None):
        if stack_path is not None and not pathlib.Path(stack_path).is_file():
            (self.tmp / f"{tag}_stack.json").write_text(
                json.dumps({"ops": layer_stack_10_masked()}))
        rc, _so, se, _ = btio.run([BT, "render", str(image), str(self.tmp / f"{tag}_warm.png"),
                                   "--edit-json", str(self.tmp / f"{tag}_stack.json"),
                                   "--overwrite", "--write-grade", str(grade)], timeout=300)
        self.assertEqual(rc, 0, se[-600:])
        rc, so, se, _ = btio.run([BT, "bench", str(image), str(grade),
                                  "--frames", "10", "--out-dir", str(self.tmp), "--json"], timeout=300)
        self.assertEqual(rc, 0, se[-600:])
        return json.loads(so)

    def test_10_ten_masked_layers_scrub_at_120hz_on_4k(self):
        stack = layer_stack_10_masked()
        (self.tmp / "synth4k_stack.json").write_text(json.dumps({"ops": stack}))
        dng4k = self.tmp / "synth4k.dng"
        rc, _so, se, _ = btio.run([GEN, str(dng4k), "3840", "2160"], timeout=300)
        self.assertEqual(rc, 0, se[-400:])
        grade = self.tmp / "synth4k.btgrade"
        out_png = self.tmp / "synth4k_out.png"
        rc, so, se, _ = btio.run([BT, "render", str(dng4k), str(out_png),
                                  "--edit-json", str(self.tmp / "synth4k_stack.json"),
                                  "--overwrite", "--write-grade", str(grade), "--log-json"], timeout=300)
        self.assertEqual(rc, 0, se[-600:])
        log = json.loads(so)
        self.assertEqual(log["audit"]["nan_count"], 0)
        self.assertEqual(log["audit"]["inf_count"], 0)
        dumped = self.dump(grade)
        self.assertEqual(len([o for o in dumped["ops"] if o["op"] in LAYER_OPS]), 10,
                         "10-layer stack lost layers on the canonical dump")
        bench = self.bench(dng4k, grade, "synth4k")
        p50_retina = bench["retina_2560_fused"]["p50_ms"]
        p95_retina = bench["retina_2560_fused"]["p95_ms"]
        p50_4k = bench["retina_4k_fused"]["p50_ms"]
        p95_4k = bench["retina_4k_fused"]["p95_ms"]
        dispatches = bench["retina_4k_fused"]["dispatches"]
        fused_ops = bench["retina_4k_fused"]["fused_ops"]
        print(f"\n[P19 Track B 10 masked layers 4K] retina p50={p50_retina:.2f} p95={p95_retina:.2f} ms "
              f"4K p50={p50_4k:.2f} p95={p95_4k:.2f} ms dispatches={dispatches} fused_ops={fused_ops} "
              f"nan={log['audit']['nan_count']} inf={log['audit']['inf_count']}")
        # WHY: shared virtualized GITHUB_ACTIONS runners are not bare-metal M4 120 Hz targets.
        if os.environ.get("GITHUB_ACTIONS") == "true":
            self.assertTrue(math.isfinite(p50_retina) and p50_retina > 0, p50_retina)
            self.assertTrue(math.isfinite(p50_4k) and p50_4k > 0, p50_4k)
            self.assertEqual(dispatches, 1, "4K single-pass layer DAG dispatch count drifted")
            self.assertEqual(fused_ops, 10, "4K layer DAG fused op count drifted")
            print("[P19 Track B] bare-metal M4 120 Hz wall-clock gate deferred on GITHUB_ACTIONS=true")
        else:
            self.assertLessEqual(p50_retina, 8.33, "10 masked layers missed 120 Hz at Retina")
            self.assertLessEqual(p50_4k, 8.33, "10 masked layers missed 120 Hz at 4K")
            self.assertEqual(dispatches, 1, "10 masked layers must finish in one dispatch")
        corpus = next((p for p in (
            ROOT / "bench" / "corpus" / "sony-a7ii-random-100",
            ROOT.parent.parent / "blazingtable" / "bench" / "corpus" / "sony-a7ii-random-100",
        ) if p.is_dir()), ROOT / "bench" / "corpus" / "sony-a7ii-random-100")
        frames = sorted(corpus.glob("*.ARW")) if corpus.is_dir() else []
        if not frames:
            print("[P19 Track B] real ARW corpus not present locally - skipped")
            return
        arw_grade = self.tmp / "arw.btgrade"
        ab = self.bench(frames[0], arw_grade, "arw", stack_path=self.tmp / "arw_stack.json")
        arw_retina = ab["retina_2560_fused"]["p50_ms"]
        arw_4k = ab["retina_4k_fused"]["p50_ms"]
        print(f"[P19 Track B 10 masked layers 24MP ARW] retina p50={arw_retina:.2f} ms "
              f"4K p50={arw_4k:.2f} ms peak_rss={ab['peak_rss_mb']:.0f} MB")
        self.assertLessEqual(arw_retina, 8.33, "ARW layered stack missed 120 Hz at Retina")
        self.assertLessEqual(arw_4k, 9.5, "ARW layered stack missed the 4K budget")


if __name__ == "__main__":
    unittest.main(verbosity=2)
