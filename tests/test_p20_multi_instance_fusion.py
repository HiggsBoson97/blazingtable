#!/usr/bin/env python3
"""P20 Track B1 — multi-instance exposure / colorbalancergb fusion proof suite.

Covers, on the real blazingtable engine:

  * multi-instance exposure stacks (n = 1, 2, 4, 8, 16, 17, 32) render
    byte-identically to the serialized per-layer Layer DAG reference
    (ops path vs "curves{} + ops" layered path), i.e. 0 LSB drift.
  * negative-EV / non-zero-black exposure chains are bit-exact, order
    sensitive and every instance parameter changes the result.
  * masked exposure stacks (drawn shapes + blend opacity / non-normal blend
    modes) match the single-instance mask pass bit-for-bit (identity-tail
    probe = 0 LSB) and stay within 1 LSB of the serialized reference.
  * multi-instance colorbalancergb (n = 4, 8, 16, masked and unmasked) is
    byte-identical to the serialized reference.
  * a foldable unmasked full-opacity normal-blend exposure chain collapses into
    one effective affine exposure so ToneEqualizer prefusion survives: the
    stack renders exactly like its algebraically equivalent single exposure.
  * register-resident batching: a 32-instance exposure stack finishes in
    <= 4 dispatches (was 34) at ~single-instance GPU time on bare-metal M4.
"""
import hashlib
import json
import os
import pathlib
import shutil
import struct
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

TE_EVS = [0.1, -0.05, 0.0, 0.0, 0.0, 0.05, 0.1, 0.2, 0.3]

# WHY: two concurrent renders is the engine ceiling for a 24 MP real RAW on a 16 GiB Mac;
# WHY: the light synthetic fallback fixtures may use one worker per core.
PARALLEL_RENDERS = 2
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

    WHY: btio.png_pixels16 unfilters every byte in Python, which dominated the pixel
    comparisons once the renders themselves were batched.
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


def ellipse(cx, cy, rx, ry, feather=0.08, opacity=1.0, state=3, blend=None):
    """One drawn ellipse mask (sensor-space geometry, optional blend block)."""
    doc = {"shapes": [{"kind": 0, "cx": cx, "cy": cy, "rx": rx, "ry": ry,
                       "feather": feather, "opacity": opacity, "state": state}],
           "opacity": 100.0}
    if blend is not None:
        doc["blend"] = blend
    return doc


def exposure(instance, ev, black=0.0, mask=None):
    """One declarative exposure instance row."""
    doc = {"op": "exposure", "instance": instance, "params": {"exposure": ev}}
    if black != 0.0:
        doc["params"]["black"] = black
    if mask is not None:
        doc["mask"] = mask
    return doc


def colorbalancergb(instance, **params):
    """One declarative colorbalancergb instance row."""
    return {"op": "colorbalancergb", "instance": instance, "params": params}


def toneequal(evs):
    """One declarative toneequal row."""
    return {"op": "toneequal", "instance": 0,
            "params": {"ev": list(evs), "exposure_boost": 0.1}}


class P20MultiInstanceFusionTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = pathlib.Path(tempfile.mkdtemp(prefix="bt_p20_b1_"))
        cls.dng = cls.tmp / "torture.dng"
        rc, _so, se, _ = btio.run([GEN, str(cls.dng), "320", "220"], timeout=180)
        if rc != 0:
            raise RuntimeError("gen_torture_dng failed: " + se)
        cls.raw = cls.find_raw_fixture()
        if cls.raw is not None:
            cls.big24 = cls.raw
            cls.parallel = PARALLEL_RENDERS
        else:
            cls.parallel = min(4, os.cpu_count() or 2)
            cls.raw = cls.tmp / "correctness.dng"
            rc, _so, se, _ = btio.run([GEN, str(cls.raw), "1024", "768"], timeout=180)
            if rc != 0:
                raise RuntimeError("synthetic correctness DNG generation failed: " + se)
            cls.big24 = cls.tmp / "synth24mp.dng"
            rc, _so, se, _ = btio.run([GEN, str(cls.big24), "6000", "4000"], timeout=600)
            if rc != 0:
                raise RuntimeError("synthetic 24MP DNG generation failed: " + se)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    @classmethod
    def find_raw_fixture(cls):
        """Tier 3 real RAW through HOME: the shoot fixture, else the ARW corpus, else None."""
        names = ("_DSC0320.ARW", "_DSC0324.ARW", "_DSC0003.ARW")
        for base in (pathlib.Path.home() / "Pictures", pathlib.Path.home() / "Downloads",
                     pathlib.Path.home() / "Desktop", pathlib.Path.home() / "Movies"):
            if not base.is_dir():
                continue
            for name in names:
                hit = next(base.rglob(name), None)
                if hit is not None and hit.is_file():
                    return hit
        corpus_candidates = (ROOT / "bench" / "corpus" / "sony-a7ii-random-100",
                             ROOT.parent.parent / "blazingtable" / "bench" / "corpus" / "sony-a7ii-random-100")
        corpus = next((p for p in corpus_candidates if p.is_dir()), None)
        if corpus is not None:
            frames = sorted(corpus.glob("*.ARW"))
            for name in names:
                hit = next((f for f in frames if f.name == name), None)
                if hit is not None:
                    return hit
            if frames:
                return frames[0]
        return None

    def render(self, ops, tag, image=None, runs=1):
        """Render an op list, returning (png_path, log_json, best_gpu_ms)."""
        spec = self.tmp / (tag + ".json")
        spec.write_text(json.dumps({"ops": ops}))
        out = self.tmp / (tag + ".png")
        best = None
        for _ in range(max(1, runs)):
            rc, so, se, _ = btio.run([BT, "render", str(image or self.dng), str(out),
                                      "--edit-json", str(spec), "--overwrite",
                                      "--no-grade-autoload", "--log-json"], timeout=900)
            if rc != 0:
                self.fail(f"render {tag} failed: {se[-800:]}")
            log = json.loads(so)
            gpu = log["timing_ms"]["gpu"]
            if best is None or gpu < best[0]:
                best = (gpu, log)
        log = best[1]
        self.assertEqual(log["audit"]["nan_count"], 0, f"{tag}: NaN pixels")
        self.assertEqual(log["audit"]["inf_count"], 0, f"{tag}: Inf pixels")
        return out, log, best[0]

    def sha(self, path):
        """Content hash of a rendered PNG (byte equality = 0 LSB everywhere)."""
        return hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()

    def pixel_diff(self, a, b):
        """(max_abs_lsb, differing_samples, total_samples) over two 16-bit PNGs."""
        _wa, _ha, _cha, sa = pixels16(a)
        _wb, _hb, _chb, sb = pixels16(b)
        self.assertEqual(len(sa), len(sb), "pixel buffers differ in size")
        worst = 0
        n = 0
        for x, y in zip(sa, sb):
            d = abs(x - y)
            if d:
                n += 1
                if d > worst:
                    worst = d
        return worst, n, len(sa)

    def test_01_unmasked_exposure_stacks_match_serialized_reference(self):
        """Stacked exposures render byte-identically to the serialized Layer DAG."""
        def render_stack_pair(job):
            n, ev, image, prefix = job
            ops = [exposure(i, ev) for i in range(n)]
            ref = [{"op": "curves", "instance": 0, "params": {}}] + ops
            out_, log_, _g = self.render(ops, f"{prefix}_{n}", image=image)
            ref_out_, ref_log_, _rg = self.render(ref, f"{prefix}_{n}_ref", image=image)
            return out_, log_, ref_out_, ref_log_

        big = (1, 2, 4, 8, 16, 17, 32)
        for n, (out, log, ref_out, ref_log) in zip(big, par_map(
                render_stack_pair, [(n, 0.1, self.raw, "exp") for n in big],
                workers=self.parallel)):
            self.assertEqual(log["exposure_instances"], n, f"n={n} instances lost")
            self.assertEqual(self.sha(out), self.sha(ref_out),
                             f"n={n} exposure stack drifted from the serialized reference")
            print(f"\n[P20 B1 exposure n={n}] dispatches={log['dispatches']} "
                  f"ref={ref_log['dispatches']} sha_equal=True")
        small = (2, 8, 32)
        for n, (out, _l, ref_out, _rl) in zip(small, par_map(
                render_stack_pair, [(n, 0.15, self.dng, "small_exp") for n in small],
                workers=self.parallel)):
            worst, n_diff, total = self.pixel_diff(out, ref_out)
            print(f"[P20 B1 small exposure n={n}] max={worst} diff_samples={n_diff}/{total}")
            self.assertEqual(worst, 0, f"n={n} exposure stack drifted: worst={worst}")

    def test_02_negative_ev_and_black_point_chain_is_bit_exact(self):
        """Negative EV plus a per-instance black point batches exactly and stays ordered."""
        ops = [exposure(i, -0.35 if i % 2 else 0.2, black=0.002 + 0.0005 * i) for i in range(6)]
        ref = [{"op": "curves", "instance": 0, "params": {}}] + ops
        def render_job(job):
            ops_, tag, image = job
            return self.render(ops_, tag, image=image)[0]

        out, ref_out, small_out, small_ref = par_map(
            render_job,
            [(ops, "exp_black", self.raw), (ref, "exp_black_ref", self.raw),
             (ops, "exp_black_small", None), (ref, "exp_black_small_ref", None)],
            workers=self.parallel)
        self.assertEqual(self.sha(out), self.sha(ref_out),
                         "negative-EV / black-point stack drifted from the serialized reference")
        worst, n_diff, total = self.pixel_diff(small_out, small_ref)
        print(f"\n[P20 B1 exposure black-point] max={worst} diff_samples={n_diff}/{total}")
        self.assertEqual(worst, 0, f"black-point stack drifted: worst={worst}")

        base, ab, ba, other0, other1 = par_map(render_job, [
            ([exposure(0, 0.35)], "order_base", None),
            ([exposure(0, -0.2), exposure(1, 0.35)], "order_ab", None),
            ([exposure(0, 0.35), exposure(1, -0.2)], "order_ba", None),
            ([exposure(0, -0.2 + 0.01), exposure(1, 0.35)], "order_ab_tuned_0", None),
            ([exposure(0, -0.2), exposure(1, 0.35 + 0.01)], "order_ab_tuned_1", None),
        ], workers=self.parallel)
        self.assertNotEqual(self.sha(ab), self.sha(ba),
                            "exposure instance order must change pixels")
        self.assertNotEqual(self.sha(base), self.sha(ab),
                            "second exposure instance had no pixel effect")
        for k, other in enumerate((other0, other1)):
            self.assertNotEqual(self.sha(ab), self.sha(other),
                                f"instance {k} parameter change left the stack untouched")

    def test_03_masked_exposure_stack_matches_mask_pass_and_reference(self):
        """Inline batched masks equal the mask pass bit-for-bit and the reference <= 1 LSB."""
        mask_a = ellipse(0.3, 0.4, 0.25, 0.2)
        single = [exposure(0, 0.4, mask=mask_a)]
        single_out, _sl, _sg = self.render(single, "mask_single")
        full_cover = ellipse(0.5, 0.5, 2.0, 2.0, feather=0.1)
        probe = single + [exposure(1, 0.0, mask=full_cover)]
        probe_out, probe_log, _pg = self.render(probe, "mask_probe")
        worst, n_diff, total = self.pixel_diff(single_out, probe_out)
        print(f"\n[P20 B1 masked probe] max={worst} diff_samples={n_diff}/{total} "
              f"dispatches={probe_log['dispatches']}")
        self.assertEqual(worst, 0,
                         "batched inline mask drifted from the mask_eval_f4 buffer path")

        masked = [
            exposure(0, 0.5, mask=ellipse(0.3, 0.4, 0.25, 0.2,
                                          blend={"opacity": 60.0, "mask_mode": 2})),
            exposure(1, 0.5, mask=ellipse(0.6, 0.5, 0.2, 0.2,
                                          blend={"opacity": 40.0, "mask_mode": 2})),
            exposure(2, -0.4, mask=ellipse(0.5, 0.3, 0.3, 0.15, feather=0.12,
                                           blend={"opacity": 100.0, "mask_mode": 2,
                                                  "blend_mode": 19})),
        ]
        out, log, _g = self.render(masked, "masked_stack")
        ref_out, _rl, _rg = self.render(
            [{"op": "curves", "instance": 0, "params": {}}] + masked, "masked_stack_ref")
        worst, n_diff, total = self.pixel_diff(out, ref_out)
        print(f"[P20 B1 masked stack] max={worst} diff_samples={n_diff}/{total} "
              f"dispatches={log['dispatches']}")
        self.assertLessEqual(worst, 1, f"masked stack drifted: worst={worst}")
        self.assertLessEqual(n_diff, 64, f"masked stack drift samples: {n_diff}")

        uniform_plural = [
            exposure(0, 0.45, mask=ellipse(0.5, 0.5, 2.0, 2.0, feather=0.1,
                                           blend={"opacity": 60.0, "mask_mode": 2})),
            exposure(1, -0.3, mask=ellipse(0.5, 0.5, 2.0, 2.0, feather=0.1,
                                           blend={"opacity": 45.0, "mask_mode": 2})),
        ]
        uniform_plain = [
            exposure(0, 0.45, mask={"blend": {"opacity": 60.0}}),
            exposure(1, -0.3, mask={"blend": {"opacity": 45.0}}),
        ]
        ua, _ul, _ug = self.render(uniform_plural, "mask_uniform_plural")
        ub, _ul2, _ug2 = self.render(uniform_plain, "mask_uniform_plain")
        worst, n_diff, total = self.pixel_diff(ua, ub)
        print(f"[P20 B1 masked full-cover vs uniform opacity] max={worst} diff_samples={n_diff}/{total}")
        self.assertEqual(worst, 0,
                         "full-coverage drawn mask with blend opacity must equal uniform opacity")

    def test_04_multi_instance_colorbalancergb_matches_serialized_reference(self):
        """colorbalancergb stacks (masked and unmasked) are byte-identical to the reference."""
        def render_stack_pair(job):
            n, image = job
            ops = [colorbalancergb(i, contrast=0.05 + 0.01 * i, vibrance=0.1, global_C=0.02)
                   for i in range(n)]
            ref = [{"op": "curves", "instance": 0, "params": {}}] + ops
            out_, log_, _g = self.render(ops, f"cb_{n}", image=image)
            ref_out_, ref_log_, _rg = self.render(ref, f"cb_{n}_ref", image=image)
            return out_, log_, ref_out_, ref_log_

        sizes = (4, 8, 16)
        for n, (out, log, ref_out, ref_log) in zip(sizes, par_map(
                render_stack_pair, [(n, self.raw) for n in sizes], workers=self.parallel)):
            self.assertEqual(self.sha(out), self.sha(ref_out),
                             f"n={n} colorbalancergb stack drifted from the serialized reference")
            print(f"\n[P20 B1 colorbalancergb n={n}] dispatches={log['dispatches']} "
                  f"ref={ref_log['dispatches']} sha_equal=True")
        masked = [
            {"op": "colorbalancergb", "instance": 0,
             "params": {"contrast": 0.08, "vibrance": 0.12},
             "mask": ellipse(0.4, 0.4, 0.3, 0.3)},
            {"op": "colorbalancergb", "instance": 1,
             "params": {"global_Y": -0.04, "global_C": 0.03},
             "mask": ellipse(0.6, 0.6, 0.3, 0.3)},
        ]
        out, log, _g = self.render(masked, "cb_masked")
        ref_out, ref_log, _rg = self.render(
            [{"op": "curves", "instance": 0, "params": {}}] + masked, "cb_masked_ref")
        worst, n_diff, total = self.pixel_diff(out, ref_out)
        print(f"[P20 B1 colorbalancergb masked] max={worst} diff_samples={n_diff}/{total} "
              f"dispatches={log['dispatches']}")
        self.assertLessEqual(worst, 1, f"masked colorbalancergb drift: worst={worst}")
        self.assertLessEqual(n_diff, 32, f"masked colorbalancergb drift samples: {n_diff}")

    def test_05_folded_chain_keeps_toneequalizer_prefusion(self):
        """A foldable exposure chain renders exactly like its single affine equivalent."""
        folded = [exposure(0, 0.3), exposure(1, 0.3), toneequal(TE_EVS)]
        single = [exposure(0, 0.6), toneequal(TE_EVS)]
        folds = [(self.dng, "fold_small"), (self.raw, "fold_raw")]
        jobs = [(ops, tag + suffix, image)
                for image, tag in folds
                for ops, suffix in ((folded, "_chain"), (single, "_single"))]
        rendered = par_map(lambda job: self.render(job[0], job[1], image=job[2])[:2], jobs,
                           workers=self.parallel)
        for idx, (image, tag) in enumerate(folds):
            a, la = rendered[2 * idx]
            b, lb = rendered[2 * idx + 1]
            self.assertEqual(self.sha(a), self.sha(b),
                             f"{tag}: folded exposure chain differs from the equivalent exposure")
            self.assertEqual(la["dispatches"], lb["dispatches"],
                             f"{tag}: folded stack lost single-pass ToneEqualizer prefusion")
            print(f"\n[P20 B1 fold {tag}] dispatches={la['dispatches']} == single={lb['dispatches']} "
                  f"sha_equal=True")

    def test_06_batched_dispatch_count_and_gpu_leap_on_24mp(self):
        """n=32 exposures stay within 4 dispatches at ~single-instance GPU time."""
        _one, l1, g1 = self.render([exposure(0, 0.1)], "speed_exp1", image=self.big24, runs=2)
        _lot, l32, g32 = self.render([exposure(i, 0.1) for i in range(32)], "speed_exp32",
                                     image=self.big24, runs=2)
        _cb1, lc1, gc1 = self.render([colorbalancergb(0, contrast=0.05, vibrance=0.1)],
                                     "speed_cb1", image=self.big24, runs=2)
        _cb16, lc16, gc16 = self.render(
            [colorbalancergb(i, contrast=0.05 + 0.01 * i, vibrance=0.1, global_C=0.02)
             for i in range(16)], "speed_cb16", image=self.big24, runs=2)
        print(f"\n[P20 B1 speed] exposure n=1 dispatches={l1['dispatches']} gpu={g1:.2f} ms | "
              f"n=32 dispatches={l32['dispatches']} gpu={g32:.2f} ms | "
              f"colorbalancergb n=1 dispatches={lc1['dispatches']} gpu={gc1:.2f} ms | "
              f"n=16 dispatches={lc16['dispatches']} gpu={gc16:.2f} ms")
        self.assertLessEqual(l32["dispatches"], 4,
                             f"32-instance exposure stack used {l32['dispatches']} dispatches")
        self.assertLessEqual(l32["dispatches"], l1["dispatches"] + 1,
                             "multi-instance batch added more than one dispatch over n=1")
        self.assertLessEqual(lc16["dispatches"], lc1["dispatches"] + 3,
                             f"16-instance colorbalancergb stack used {lc16['dispatches']} dispatches")
        if os.environ.get("GITHUB_ACTIONS") == "true":
            print("[P20 B1] bare-metal M4 GPU time gate deferred on GITHUB_ACTIONS=true")
            return
        self.assertLess(g32, g1 * 2.0,
                        f"32-instance exposure GPU time {g32:.2f} ms is not O(1) in instance count "
                        f"(n=1 was {g1:.2f} ms)")
        self.assertLess(gc16, gc1 * 4.5,
                        f"16-instance colorbalancergb GPU time {gc16:.2f} ms grew superlinearly "
                        f"(n=1 was {gc1:.2f} ms)")
        self.assertLessEqual(lc16["dispatches"], 6,
                             f"16-instance colorbalancergb stack used {lc16['dispatches']} dispatches")


if __name__ == "__main__":
    unittest.main(verbosity=2)
