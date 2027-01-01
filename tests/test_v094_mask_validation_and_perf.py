#!/usr/bin/env python3
"""
Blazingtable v0.9.4 — Canonical Mask Validation, Brush Width & Export Sanity Suite

Tests:
  1. `blazingtable schema masks` enum/documentation consistency with the validator.
  2. Strict fail-loud pre-coercion mask validation across CLI (`--validate`,
     `render --edit-json`, `render <bad.btgrade>`, `batch` exit 3 + 0 outputs):
     - INVALID_MASK_SHAPE_TYPE ("box", "rect" with 4-point path hint, non-string)
     - INVALID_MASK_SHAPE_OP ("xor", "exclusion", etc.)
     - INVALID_MASK_COMBINE ("intersect" with mask.combine vs shapes[].op hint)
     - INVALID_MASK_BLEND_MODE ("screen", etc.)
     - INVALID_MASK_NUMERIC (1e500 / 1e50 / bad string numerics on shape/feather/opacity)
     - INVALID_MASK_BRUSH_POINT (3-tuple [x, y, r] brush point)
  3. StudioKernel RPC (`blazingtable agent`) typed errors + hints on `grade.apply`,
     `grade.patch`, and `grade.validate`.
  4. Valid `shapes[].op` (`union`, `intersect`, `intersection`, `diff`, `difference`),
     `mask.combine` (`exclusive`, `inclusive`), and `mask.blend_mode`
     (`normal`, `multiply`, `luminance`, `lightness`, `chroma`).
  5. Pixel-verified brush stroke width (`width=0.16` / `rx=0.08` / `radius=0.08` vs
     default omitted `rx=0.01`, plus 1-point brush disc & `.btgrade` round-trip).
  6. PNG16 `iCCP` + JPEG EXIF/ICC embedding + `nan_count == inf_count == 0`.
"""

import json
import os
import shutil
import struct
import sys
import tempfile
import unittest
import zlib
from array import array
from concurrent.futures import ThreadPoolExecutor
from itertools import accumulate
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "bench"))
import btio  # noqa: E402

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

    WHY: btio.png_pixels16 unfilters every byte in Python (~250 ms for a 640x480 frame),
    which cost more than the renders themselves and repeated the same fixtures.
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
    """`btio.png_pixels16` result, memoised by PNG content and decoded by `_fast_png16`."""
    blob = Path(path).read_bytes()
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


def parse_jpeg_markers(raw: bytes) -> dict:
    assert raw[:2] == b"\xFF\xD8", "Not a JPEG SOI"
    i = 2
    exif = False
    icc = False
    while i + 4 <= len(raw):
        if raw[i] != 0xFF:
            break
        while i < len(raw) and raw[i] == 0xFF:
            i += 1
        if i >= len(raw):
            break
        marker = raw[i]
        i += 1
        if marker in (0xD8, 0xD9, 0x00) or (0xD0 <= marker <= 0xD7):
            continue
        if marker == 0xDA:  # SOS
            break
        if i + 2 > len(raw):
            break
        seglen = struct.unpack(">H", raw[i : i + 2])[0]
        body = raw[i + 2 : i + seglen]
        i += seglen
        if marker == 0xE1 and body.startswith(b"Exif\x00\x00"):
            exif = True
        elif marker == 0xE2 and body.startswith(b"ICC_PROFILE\x00"):
            icc = True
    return {"exif": exif, "icc": icc}


def png_has_iccp(path: Path) -> bool:
    raw = path.read_bytes()
    assert raw[:8] == b"\x89PNG\r\n\x1a\n"
    pos = 8
    while pos + 8 <= len(raw):
        length = struct.unpack(">I", raw[pos : pos + 4])[0]
        tag = raw[pos + 4 : pos + 8]
        if tag == b"iCCP":
            return True
        pos += 12 + length
    return False


def agent_rpc_batch(store_dir: Path, calls: list) -> list:
    lines = "\n".join(json.dumps(c) for c in calls) + "\n"
    rc, out, err, _ = btio.run(
        [btio.CLI, "agent", "--store", str(store_dir), "--rpc-file", "-"],
        stdin=lines,
    )
    assert rc == 0, f"agent exited {rc}: stderr={err}\nstdout={out}"
    replies = []
    for line in out.splitlines():
        line = line.strip()
        if line:
            replies.append(json.loads(line))
    return replies


def pixel_brightened_fraction(base_png: Path, graded_png: Path, thresh_16: int = 1200) -> float:
    w1, h1, ch1, s1 = pixels16(base_png)
    w2, h2, ch2, s2 = pixels16(graded_png)
    assert (w1, h1, ch1) == (w2, h2, ch2)
    bright = 0
    total = w1 * h1
    for a, b, c, d, e, f in zip(s1[0::ch1], s1[1::ch1], s1[2::ch1],
                                s2[0::ch1], s2[1::ch1], s2[2::ch1]):
        y1 = (a + b + c) / 3.0
        y2 = (d + e + f) / 3.0
        if (y2 - y1) > thresh_16:
            bright += 1
    return bright / max(1, total)


def invalid_mask_cases():
    return [
        (
            "shape_box",
            {
                "ops": [{
                    "op": "exposure",
                    "params": {"exposure": 1.0},
                    "mask": {"shapes": [{"type": "box", "cx": 0.5, "cy": 0.5, "rx": 0.2, "ry": 0.2}]},
                }]
            },
            "INVALID_MASK_SHAPE_TYPE",
            ["path", "[[x0,y0]"],
            True,
        ),
        (
            "shape_rect",
            {
                "ops": [{
                    "op": "exposure",
                    "params": {"exposure": 1.0},
                    "mask": {"shapes": [{"type": "rect", "cx": 0.5, "cy": 0.5}]},
                }]
            },
            "INVALID_MASK_SHAPE_TYPE",
            ["path"],
            True,
        ),
        (
            "shape_nonstring",
            {
                "ops": [{
                    "op": "exposure",
                    "params": {"exposure": 1.0},
                    "mask": {"shapes": [{"type": 123, "cx": 0.5, "cy": 0.5}]},
                }]
            },
            "INVALID_MASK_SHAPE_TYPE",
            [],
            True,
        ),
        (
            "shape_op_xor",
            {
                "ops": [{
                    "op": "exposure",
                    "params": {"exposure": 1.0},
                    "mask": {"shapes": [{"type": "circle", "op": "xor", "cx": 0.5, "cy": 0.5, "rx": 0.2}]},
                }]
            },
            "INVALID_MASK_SHAPE_OP",
            ["union", "intersect"],
            True,
        ),
        (
            "combine_intersect",
            {
                "ops": [{
                    "op": "exposure",
                    "params": {"exposure": 1.0},
                    "mask": {"combine": "intersect", "shapes": [{"type": "circle", "cx": 0.5, "cy": 0.5, "rx": 0.2}]},
                }]
            },
            "INVALID_MASK_COMBINE",
            ["exclusive", "inclusive", "shapes[].op"],
            True,
        ),
        (
            "blend_mode_screen",
            {
                "ops": [{
                    "op": "exposure",
                    "params": {"exposure": 1.0},
                    "mask": {"blend_mode": "screen", "shapes": [{"type": "circle", "cx": 0.5, "cy": 0.5, "rx": 0.2}]},
                }]
            },
            "INVALID_MASK_BLEND_MODE",
            ["luminance", "chroma"],
            True,
        ),
        (
            "numeric_string_cx",
            {
                "ops": [{
                    "op": "exposure",
                    "params": {"exposure": 1.0},
                    "mask": {"shapes": [{"type": "circle", "cx": "half", "cy": 0.5, "rx": 0.2}]},
                }]
            },
            "INVALID_MASK_NUMERIC",
            [],
            True,
        ),
        (
            "numeric_overflow_float32",
            {
                "ops": [{
                    "op": "exposure",
                    "params": {"exposure": 1.0},
                    "mask": {"shapes": [{"type": "circle", "cx": 1e50, "cy": 0.5, "rx": 0.2}]},
                }]
            },
            "INVALID_MASK_NUMERIC",
            [],
            True,
        ),
        (
            "numeric_overflow_json_raw",
            '{"ops":[{"op":"exposure","params":{"exposure":1.0},"mask":{"shapes":[{"type":"circle","cx":0.5,"cy":0.5,"rx":1e500}]}}]}',
            ("INVALID_MASK_NUMERIC", "JSON_PARSE", "GRADE_VALIDATION_FAILED"),
            [],
            False,  # 1e500 is non-standard for strict JSON parsers; test on CLI + file path
        ),
        (
            "brush_point_3tuple",
            {
                "ops": [{
                    "op": "exposure",
                    "params": {"exposure": 1.0},
                    "mask": {"shapes": [{"type": "brush", "points": [[0.2, 0.5, 0.08], [0.8, 0.5, 0.08]]}]},
                }]
            },
            "INVALID_MASK_BRUSH_POINT",
            ["width", "rx"],
            True,
        ),
    ]


class MaskValidationAndPerfTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not btio.CLI.exists() or not btio.GEN.exists():
            raise unittest.SkipTest("blazingtable binary or gen_torture_dng not built yet")
        cls.tmp = Path(tempfile.mkdtemp(prefix="bt_v094_"))
        cls.dng = cls.tmp / "neutral.dng"
        rc = btio.run_plain([btio.GEN, str(cls.dng), "640", "480"]).returncode
        if rc != 0:
            raise RuntimeError("gen_torture_dng failed")
        cls.small = cls.tmp / "tiny.dng"
        rc = btio.run_plain([btio.GEN, str(cls.small), "128", "96"]).returncode
        if rc != 0:
            raise RuntimeError("gen_torture_dng tiny failed")

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def test_01_schema_masks_matches_validator(self):
        rc, out, err, _ = btio.run([btio.CLI, "schema", "masks"])
        self.assertEqual(rc, 0, err)
        schema = json.loads(out)
        self.assertEqual(schema["space"], ["upright", "sensor"])
        self.assertEqual(schema["combine"], ["exclusive", "inclusive"])
        self.assertEqual(schema["blend_modes"], ["normal", "multiply", "luminance", "lightness", "chroma"])
        self.assertEqual(schema["shapes"], ["ellipse", "circle", "gradient", "brush", "path"])
        self.assertEqual(schema["shape_ops"], ["union", "intersect", "intersection", "diff", "difference"])
        self.assertIn("width", schema["shape_fields"])
        self.assertAlmostEqual(schema["brush_defaults"]["default_half_width"], 0.01, places=5)
        self.assertIn("width", schema["brush_defaults"]["width_fields"])
        self.assertIn("INVALID_MASK_BRUSH_POINT", schema["shape_notes"]["brush"])
        self.assertIn("path", schema["shape_notes"]["box_or_rect"])

    def test_02_cli_rejects_invalid_masks_zero_outputs(self):
        for name, spec_or_raw, expected_codes, hint_terms, _ in invalid_mask_cases():
            codes = (expected_codes,) if isinstance(expected_codes, str) else tuple(expected_codes)
            with self.subTest(case=name):
                spec_path = self.tmp / f"bad_{name}.json"
                if isinstance(spec_or_raw, str):
                    spec_path.write_text(spec_or_raw)
                    grade_text = json.dumps({"format": "blazingtable-grade", "version": 1})[:-1] + f', "ops": {spec_or_raw[spec_or_raw.index("["):spec_or_raw.rindex("]")+1]}}}'
                else:
                    spec_path.write_text(json.dumps(spec_or_raw))
                    grade_text = json.dumps({"format": "blazingtable-grade", "version": 1, "ops": spec_or_raw["ops"]})
                grade_path = self.tmp / f"bad_{name}.btgrade"
                grade_path.write_text(grade_text)

                def assert_has_code(text: str):
                    self.assertTrue(any(c in text for c in codes), f"{name}: expected one of {codes} in {text}")

                # 1) --validate spec.json
                rc, out, err, _ = btio.run([btio.CLI, "render", "--validate", str(spec_path), "--log-json"])
                self.assertEqual(rc, 3, f"{name} --validate rc={rc}: {out} {err}")
                combined = out + "\n" + err
                assert_has_code(combined)
                for h in hint_terms:
                    self.assertIn(h, combined, f"missing hint '{h}' in {combined}")

                # 2) render --edit-json writes 0 files
                out_edit = self.tmp / f"out_edit_{name}" / "img.png"
                rc, out, err, _ = btio.run([
                    btio.CLI, "render", str(self.dng), str(out_edit),
                    "--edit-json", str(spec_path), "--overwrite", "--no-grade-autoload", "--log-json",
                ])
                self.assertEqual(rc, 3, f"{name} render --edit-json rc={rc}: {out} {err}")
                assert_has_code(out + "\n" + err)
                self.assertFalse(out_edit.exists(), f"{name} must not create output file")
                self.assertFalse(out_edit.parent.exists(), f"{name} must not create output dir")

                # 3) render <input> <bad.btgrade> <output> writes 0 files
                out_side = self.tmp / f"out_side_{name}" / "img.png"
                rc, out, err, _ = btio.run([
                    btio.CLI, "render", str(self.dng), str(grade_path), str(out_side),
                    "--overwrite", "--log-json",
                ])
                self.assertEqual(rc, 3, f"{name} render sidecar rc={rc}: {out} {err}")
                assert_has_code(out + "\n" + err)
                self.assertFalse(out_side.exists())

                # 4) batch with auto-loaded bad .btgrade exits 3 with 0 outputs
                batch_in = self.tmp / f"batch_in_{name}"
                batch_in.mkdir(exist_ok=True)
                shutil.copyfile(self.dng, batch_in / "shot.dng")
                (batch_in / "shot.dng.btgrade").write_text(grade_text)
                batch_out = self.tmp / f"batch_out_{name}"
                rc, out, err, _ = btio.run([
                    btio.CLI, "batch", str(batch_in), str(batch_out), "--out-ext", "png", "--json",
                ])
                self.assertEqual(rc, 3, f"{name} batch rc={rc}: {out} {err}")
                assert_has_code(out + "\n" + err)
                self.assertFalse(batch_out.exists(), f"{name} batch must create 0 output files/dirs")

    def test_03_studio_kernel_rpc_rejects_invalid_masks_with_hints(self):
        store = self.tmp / "rpc_store"
        cases = [(name, spec, code, hint_terms) for (name, spec, code, hint_terms, json_safe) in invalid_mask_cases() if json_safe]
        calls = [
            {"jsonrpc": "2.0", "id": 1, "method": "doc.open", "params": {"doc": "d1", "path": str(self.dng)}},
            {
                "jsonrpc": "2.0", "id": 2, "method": "grade.apply",
                "params": {"doc": "d1", "expect_head": "*", "ops": [{"op": "exposure", "params": {"exposure": 0.0}}]},
            },
        ]
        for idx, (name, spec, _code, _hint_terms) in enumerate(cases):
            ops = spec["ops"]
            calls.extend([
                {
                    "jsonrpc": "2.0", "id": 100 + idx * 3, "method": "grade.apply",
                    "params": {"doc": "d1", "expect_head": "*", "ops": ops},
                },
                {
                    "jsonrpc": "2.0", "id": 101 + idx * 3, "method": "grade.patch",
                    "params": {
                        "doc": "d1", "expect_head": "*",
                        "patches": [{"action": "set", "ops": ops}],
                    },
                },
                {
                    "jsonrpc": "2.0", "id": 102 + idx * 3, "method": "grade.validate",
                    "params": {"doc": "d1", "ops": ops},
                },
            ])

        replies = agent_rpc_batch(store, calls)
        by_id = {r["id"]: r for r in replies}
        self.assertIn("result", by_id[1], by_id[1])
        self.assertIn("result", by_id[2], by_id[2])

        for idx, (name, _spec, code, hint_terms) in enumerate(cases):
            with self.subTest(rpc_case=name):
                for rid in (100 + idx * 3, 101 + idx * 3, 102 + idx * 3):
                    r = by_id[rid]
                    self.assertIn("error", r, f"{name} (id={rid}) expected RPC error, got {r}")
                    self.assertEqual(r["error"]["code"], -32602, r)
                    self.assertEqual(r["error"]["data"]["type"], "INVALID_PARAM", r)
                    msg = r["error"]["message"]
                    hints = " ".join(r["error"]["data"].get("hints", []))
                    self.assertIn(code, msg, r)
                    for h in hint_terms:
                        self.assertIn(h, msg + " " + hints, r)

    def test_04_valid_mask_modes_and_pixel_verified_brush_width(self):
        # Neutral baseline
        base_png = self.tmp / "base.png"
        rc, _, err, _ = btio.render_with_ops(self.dng, base_png, [{"op": "exposure", "params": {"exposure": 0.0}}], "--bpp", "16")
        self.assertEqual(rc, 0, err)

        # Valid shape ops, combines & blend modes
        combos = [(op_mode, combine, blend_mode)
                  for op_mode in ("union", "intersect", "intersection", "diff", "difference")
                  for combine in ("exclusive", "inclusive")
                  for blend_mode in ("normal", "multiply", "luminance", "lightness", "chroma")]

        def render_combo(combo):
            """Wiring probe: only exit code, ok and NaN audit are asserted, so the tiny DNG suffices."""
            op_mode, combine, blend_mode = combo
            ops = [{
                "op": "exposure",
                "params": {"exposure": 1.2},
                "mask": {
                    "combine": combine,
                    "blend_mode": blend_mode,
                    "shapes": [
                        {"type": "circle", "cx": 0.5, "cy": 0.5, "rx": 0.25, "op": "union"},
                        {"type": "ellipse", "cx": 0.55, "cy": 0.5, "rx": 0.15, "ry": 0.2, "op": op_mode},
                    ],
                },
            }]
            out_p = self.tmp / f"valid_{op_mode}_{combine}_{blend_mode}.png"
            return btio.render_with_ops(self.small, out_p, ops, "--bpp", "16", "--log-json")

        for (op_mode, combine, blend_mode), (rc, out, err, _) in zip(combos,
                                                                     par_map(render_combo, combos)):
            self.assertEqual(rc, 0, f"{op_mode}/{combine}/{blend_mode}: {err}")
            rep = json.loads(out)
            self.assertTrue(rep["ok"], rep)
            self.assertEqual(rep["audit"]["nan_count"], 0)

        # Brush width comparison: default 0.01 vs wide rx=0.08 vs width=0.16 vs radius=0.08
        stroke_pts = [[0.2, 0.5], [0.8, 0.5]]
        thin_png = self.tmp / "brush_thin.png"
        wide_width_png = self.tmp / "brush_width_016.png"
        wide_rx_png = self.tmp / "brush_rx_008.png"
        wide_rad_png = self.tmp / "brush_rad_008.png"

        brush_jobs = [
            (thin_png, {}),
            (wide_width_png, {"width": 0.16}),
            (wide_rx_png, {"rx": 0.08}),
            (wide_rad_png, {"radius": 0.08}),
        ]

        def render_brush(job):
            target, shape_extra = job
            return btio.render_with_ops(
                self.dng,
                target,
                [{
                    "op": "exposure",
                    "params": {"exposure": 2.5},
                    "mask": {"shapes": [{"type": "brush", "points": stroke_pts, "feather": 0.01, **shape_extra}]},
                }],
                "--bpp", "16",
            )

        for rc, _out, err, _ms in par_map(render_brush, brush_jobs):
            self.assertEqual(rc, 0, err)

        frac_thin = pixel_brightened_fraction(base_png, thin_png)
        frac_width = pixel_brightened_fraction(base_png, wide_width_png)
        frac_rx = pixel_brightened_fraction(base_png, wide_rx_png)
        frac_rad = pixel_brightened_fraction(base_png, wide_rad_png)

        self.assertGreater(frac_thin, 0.005, "default brush stroke must brighten a visible stroke")
        self.assertGreater(frac_width, frac_thin * 3.5, f"width=0.16 ({frac_width:.3f}) must widen far beyond default ({frac_thin:.3f})")
        self.assertAlmostEqual(frac_width, frac_rx, delta=0.01)
        self.assertAlmostEqual(frac_width, frac_rad, delta=0.01)

        # 1-point brush disc + .btgrade round-trip
        dot_png = self.tmp / "brush_dot.png"
        dot_grade = self.tmp / "brush_dot.btgrade"
        rc, _, err, _ = btio.render_with_ops(
            self.dng,
            dot_png,
            [{
                "op": "exposure",
                "params": {"exposure": 2.5},
                "mask": {"shapes": [{"type": "brush", "points": [[0.5, 0.5]], "rx": 0.08, "feather": 0.01}]},
            }],
            "--bpp", "16",
            grade_out=dot_grade,
        )
        self.assertEqual(rc, 0, err)
        frac_dot = pixel_brightened_fraction(base_png, dot_png)
        self.assertGreater(frac_dot, 0.01, f"1-point brush disc must illuminate center ({frac_dot:.4f})")

        rc, dump_out, err, _ = btio.run([btio.CLI, "render", "--dump-grade-json", str(dot_grade)])
        self.assertEqual(rc, 0, err)
        dumped = json.loads(dump_out)
        exp_ops = [op for op in dumped["ops"] if op.get("op") == "exposure" and op.get("mask")]
        self.assertTrue(exp_ops, f"expected masked exposure op in dump: {dumped['ops']}")
        brush_shape = exp_ops[0]["mask"]["shapes"][0]
        self.assertEqual(brush_shape["type"], "brush")
        self.assertEqual(len(brush_shape["points"]), 1)
        self.assertAlmostEqual(brush_shape["rx"], 0.08, places=4)
        self.assertAlmostEqual(brush_shape["width"], 0.16, places=4)

    def test_05_png16_and_jpeg_icc_exif_and_perf_sanity(self):
        png_out = self.tmp / "export16.png"
        jpg_out = self.tmp / "export.jpg"
        ops = [{"op": "exposure", "params": {"exposure": 0.35}}, {"op": "colorbalancergb", "params": {"contrast": 0.1}}]

        rc, out_p, err, _ = btio.render_with_ops(self.dng, png_out, ops, "--bpp", "16", "--log-json")
        self.assertEqual(rc, 0, err)
        rep_p = json.loads(out_p)
        self.assertTrue(rep_p["ok"])
        self.assertEqual(rep_p["audit"]["nan_count"], 0)
        self.assertEqual(rep_p["audit"]["inf_count"], 0)
        self.assertTrue(png_has_iccp(png_out), "PNG16 export must embed iCCP chunk")

        rc, out_j, err, wall_ms = btio.render_with_ops(self.dng, jpg_out, ops, "--quality", "92", "--log-json")
        self.assertEqual(rc, 0, err)
        rep_j = json.loads(out_j)
        self.assertTrue(rep_j["ok"])
        self.assertEqual(rep_j["audit"]["nan_count"], 0)
        self.assertEqual(rep_j["audit"]["inf_count"], 0)
        markers = parse_jpeg_markers(jpg_out.read_bytes())
        self.assertTrue(markers["exif"], "JPEG export must contain APP1 Exif")
        self.assertTrue(markers["icc"], "JPEG export must contain APP2 ICC")
        self.assertLess(wall_ms, 15000.0, f"640x480 synthetic render took unusually long: {wall_ms:.1f} ms")


if __name__ == "__main__":
    unittest.main(verbosity=2)
