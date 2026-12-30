#!/usr/bin/env python3
"""
Blazingtable P29-1 - range-guided separable bilateral: accuracy, speed, parity.

Tests:
  1. The two-pass bilat_l1_1x2_f4 kernel reproduces the pre-change brute-force
     25x25 joint bilateral to CIEDE2000 mean <= 0.5 and p99 <= 1.5 across step
     edges, flat gradients, high-ISO noise, skin tones and moderate texture,
     for four parameter sets (including the torture-stack 25x25 case), with
     zero NaN/Inf and an exact detail=0 identity.
  2. No halo overshoot and no ringing: global extrema, bright/dark block flats
     and the step-edge profile track the exact reference.
  3. Unclipped border paths stay clean for odd and degenerate extents.
  4. Real 24.24 MP (4024x6024) Metal render cost: the bilat delta is a small
     fraction of the no-bilat baseline instead of dominating the frame.
  5. Metal/HIP source parity: kernel + launcher surface frozen at the P28-B
     contract, mirrored float literals/exp2/dot counts, no fast-math tokens.
"""

import json
import math
import os
import re
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "bench"))
import btio  # noqa: E402

HIP_TU = ROOT / "src" / "hip" / "modern_iops_fp32.hip"
METAL_TU = ROOT / "src" / "metal" / "modern_iops_fp32.metal"

# WHY: the P28-B kernel contract freezes modern_iops_fp32 to 12 kernels + 12
# WHY: launchers in this exact order, mirrored one for one in the Metal TU.
KERNEL_ORDER = [
    "hotpixels_bayer_u16", "cacorrect_rgb_f4", "ashift_lens_warp_f4",
    "lens_radial_blur_h_f4", "lens_radial_sharpen_v_f4", "hazeremoval_f4",
    "lut3d_apply_f4", "local_contrast_f4", "bilat_l1_1x2_f4", "blurs_censor_f4",
    "grain_dither_f4", "borders_enlarge_f4",
]

# WHY: sRGB OETF to linear Rec2020 and its inverse exactly as the engine
# WHY: publishes them (src/metal/modern_iops_fp32.metal srgb_oetf_to_lin_rec2020
# WHY: and lin_rec2020_to_srgb_oetf), so the reference model runs the filter in
# WHY: the same working space the kernel sees.
SRGB_TO_LIN_REC2020 = (
    (0.6274039, 0.3292830, 0.0433131),
    (0.0690973, 0.9195404, 0.0113623),
    (0.0163914, 0.0880133, 0.8955953),
)
LIN_REC2020_TO_SRGB = (
    (1.6604910, -0.5876411, -0.0728499),
    (-0.1245505, 1.1328999, -0.0083494),
    (-0.0181508, -0.1005789, 1.1187297),
)

# WHY: parameter sets cover the 25x25 torture-stack case, the widest support
# WHY: with a negative detail, the plain mode-2 response and the shipped defaults.
PARAM_SETS = {
    "torture": (8.0, 0.25, 0.6, 0.4, 1),
    "wide": (12.0, 0.55, -0.3, 0.4, 1),
    "small": (2.0, 0.15, 0.4, 0.1, 2),
    "default": (0.5, 0.5, 0.25, 0.2, 1),
}

IMG_W, IMG_H = 280, 200

# WHY: P29-C cut the fixed DRAM traffic of the bilat pass (1939 -> 775.6 MB), which
# WHY: shrank the sigma_s 0.5 delta on bare-metal M4 from ~12-14 ms down to 4.94-10.30 ms
# WHY: (rs12/rs1 1.61-3.19x while rs12 stayed 15.76-16.56 ms). The separable two-pass
# WHY: ceiling is (25+25)/(3+3) = 50/6 = 8.33x and the brute-force 25x25 loop is
# WHY: 625/9 = 69.4x, so 5.0x sits above post-P29-C M4 spread and strictly below 8.33x.
BARE_METAL_SCALE_GATE = 5.0


def is_hosted_runner():
    """Return True only on shared virtualized GitHub Actions runners."""
    # WHY: shared virtualized GITHUB_ACTIONS runners are not bare-metal M4 targets.
    return os.environ.get("GITHUB_ACTIONS") == "true"


def scale_gate():
    """Return the sigma_s 0.5 -> 8 tap-growth ceiling, or None on hosted CI."""
    # WHY: after P29-C cut fixed DRAM traffic, the rs=1 delta shrank below the
    # WHY: +/-10% VM jitter floor on macos-15 (run 52779793915 measured rs=1 at
    # WHY: -5.46 ms on a 401.87 ms frame, blowing up wide/thin to 18078000x).
    # WHY: Mirror test_p29c_bilat_15ms.py: enforce wide>0 and ratio<=0.45 on CI,
    # WHY: and keep the 5.0x rs12/rs1 ceiling on bare-metal M4.
    if is_hosted_runner():
        return None
    return BARE_METAL_SCALE_GATE


def format_scale_ratio(wide_med, thin_med):
    """Format rs12/rs1 without hiding a non-positive denominator as 1e7x."""
    if thin_med <= 0.0:
        return "n/a(thin<=0)"
    return f"{wide_med / thin_med:.2f}"


def have_numpy():
    try:
        import numpy  # noqa: F401
        return True
    except Exception:
        return False


def bilat_op(params, enabled=True):
    return {"op": "bilat", "enabled": enabled, "params": dict(params)}


def cli_render(src, dst, ops, extra=()):
    spec = dst.with_suffix(".spec.json")
    spec.write_text(json.dumps({"ops": ops}))
    rc, out, err, _ = btio.run(
        [btio.CLI, "render", str(src), str(dst), "--edit-json", str(spec), "--bpp", "16",
         "--overwrite", "--log-json"] + list(extra), timeout=900)
    if rc != 0:
        raise AssertionError(f"render failed rc={rc}: {err[-400:]}\n{out[-400:]}")
    return json.loads(out[out.index("{"):])


class P29Bilateral(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.td = Path(tempfile.mkdtemp(prefix="bt_p29_"))
        cls.cli_ok = btio.CLI.is_file()
        cls.np = None
        cls.fixture = None
        if cls.cli_ok and have_numpy():
            import numpy as np
            cls.np = np
            cls._build_fixture()
        elif cls.cli_ok and btio.GEN.is_file():
            dng = cls.td / "p29_input.dng"
            gen = btio.run_plain([btio.GEN, str(dng), str(IMG_W), str(IMG_H), "iso=400"], timeout=300)
            if gen.returncode == 0 and dng.is_file():
                cls.fixture = dng

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(str(getattr(cls, "td", "")), ignore_errors=True)

    # WHY: one synthetic frame carries every content class the issue names: a
    # WHY: vertical and a horizontal hard step edge, a flat sky/ground gradient,
    # WHY: a skin-tone patch with a smooth radial ramp, a moderate-frequency
    # WHY: texture and additive high-ISO sensor noise, with no near-black floor.
    @classmethod
    def _build_fixture(cls):
        np = cls.np
        rng = np.random.default_rng(20290129)
        H, W = IMG_H, IMG_W
        img = np.zeros((H, W, 3), np.float32)
        t = np.linspace(0.0, 1.0, H, dtype=np.float32)[:, None]
        img[..., 0] = 0.62 + 0.10 * t
        img[..., 1] = 0.70 - 0.08 * t
        img[..., 2] = 0.80 - 0.38 * t
        img[20:120, 20:70] = np.array([0.13, 0.13, 0.14], np.float32)
        img[20:120, 70:120] = np.array([0.92, 0.92, 0.90], np.float32)
        img[130:140, 20:200] = np.array([0.15, 0.15, 0.16], np.float32)
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        d = np.sqrt((xx - 200) ** 2 + (yy - 80) ** 2)
        m = d < 42
        ramp = 1.0 - d[m] / 42.0
        img[m] = np.array([0.72, 0.52, 0.41], np.float32) * (0.82 + 0.30 * ramp)[:, None]
        ty = np.arange(H, dtype=np.float32)[:, None]
        tx = np.arange(W, dtype=np.float32)[None, :]
        tex = 0.56 + 0.075 * np.sin(tx * 0.55) * np.cos(ty * 0.42)
        img[152:190, 20:170, 0] = tex[152:190, 20:170]
        img[152:190, 20:170, 1] = tex[152:190, 20:170] * 0.90
        img[152:190, 20:170, 2] = tex[152:190, 20:170] * 0.80
        img += rng.normal(0.0, 0.010, img.shape).astype(np.float32)
        img = np.clip(img, 0.06, 0.98)
        u16 = np.clip(np.round(img * 65535.0), 0, 65535).astype(np.uint16)
        rows = [tuple(int(v) for v in u16[y].reshape(-1)) for y in range(H)]
        cls.fixture = cls.td / "p29_input.png"
        btio.write_png16_rgb(str(cls.fixture), W, H, rows)
        flat = np.array([v for row in rows for v in row], np.float32)
        cls.inp = (flat / 65535.0).reshape(H, W, 3)

    # WHY: the pre-change brute-force kernel: exact 25x25 joint bilateral with
    # WHY: edge-clamped taps, the 2D spatial sigma and the RGB range sigma.
    @classmethod
    def exact_base(cls, lin, sig_s, sig_r):
        np = cls.np
        rs = int(np.clip(math.ceil(2.0 * sig_s), 1, 12))
        H, W = lin.shape[:2]
        inv2ss = 1.0 / (2.0 * sig_s * sig_s)
        inv2sr = 1.0 / (2.0 * sig_r * sig_r)
        offs = np.arange(-rs, rs + 1)
        ys = np.clip(np.arange(H)[:, None] + offs[None, :], 0, H - 1)
        xs = np.clip(np.arange(W)[:, None] + offs[None, :], 0, W - 1)
        acc = np.zeros_like(lin)
        wsum = np.zeros((H, W), np.float32)
        for j, dy in enumerate(offs):
            rows = lin[ys[:, j]]
            sy = -float(dy * dy) * inv2ss
            for i, dx in enumerate(offs):
                p = rows[:, xs[:, i]]
                dd = p - lin
                w = np.exp(sy - float(dx * dx) * inv2ss - (dd * dd).sum(-1) * inv2sr)
                acc += p * w[..., None]
                wsum += w
        return acc / np.maximum(wsum, 1e-6)[..., None], rs

    @classmethod
    def finish(cls, c, base, detail, midtone, mode):
        np = cls.np
        if mode >= 2:
            return np.clip(c + (c - base) * detail, 0.0, 4.0)
        f = float(np.clip(midtone, 0.0, 1.0))
        lum = (np.clip(c, 0.0, 1.0) * np.array([0.2126, 0.7152, 0.0722], np.float32)).sum(-1)
        lo = f * 0.5
        hi = max(lo + 0.05, f * 2.0)
        t = np.clip((lum - lo) / (hi - lo), 0.0, 1.0)
        gate = t * t * (3.0 - 2.0 * t)
        gain = 1.0 + detail * ((1.0 - f) * (1.0 - gate) + (1.0 + f) * gate)
        return np.clip(base + (c - base) * gain[..., None], 0.0, 4.0)

    @classmethod
    def srgb_encode(cls, x):
        np = cls.np
        x = np.clip(x, 0.0, 1.0)
        return np.where(x <= 0.0031308, x * 12.92,
                        1.055 * np.power(np.maximum(x, 1e-12), 1.0 / 2.4) - 0.055)

    @classmethod
    def srgb_decode(cls, x):
        np = cls.np
        x = np.clip(x, 0.0, 1.0)
        return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)

    @classmethod
    def to_lab(cls, rgb):
        np = cls.np
        lin = cls.srgb_decode(rgb)
        m = np.array([[0.4124564, 0.3575761, 0.1804375],
                      [0.2126729, 0.7151522, 0.0721750],
                      [0.0193339, 0.1191920, 0.9503041]], np.float32)
        xyz = lin @ m.T / np.array([0.95047, 1.0, 1.08883], np.float32)
        f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16.0 / 116.0)
        return np.stack([116.0 * f[..., 1] - 16.0, 500.0 * (f[..., 0] - f[..., 1]),
                         200.0 * (f[..., 1] - f[..., 2])], -1).astype(np.float32)

    @classmethod
    def de2000(cls, lab1, lab2):
        np = cls.np
        L1, a1, b1 = lab1[..., 0], lab1[..., 1], lab1[..., 2]
        L2, a2, b2 = lab2[..., 0], lab2[..., 1], lab2[..., 2]
        C1 = np.hypot(a1, b1)
        C2 = np.hypot(a2, b2)
        Cb = (C1 + C2) / 2.0
        G = 0.5 * (1.0 - np.sqrt(Cb ** 7 / (Cb ** 7 + 25.0 ** 7 + 1e-30)))
        a1p = (1.0 + G) * a1
        a2p = (1.0 + G) * a2
        C1p = np.hypot(a1p, b1)
        C2p = np.hypot(a2p, b2)
        h1p = np.degrees(np.arctan2(b1, a1p)) % 360.0
        h2p = np.degrees(np.arctan2(b2, a2p)) % 360.0
        dLp = L2 - L1
        dCp = C2p - C1p
        dh = np.where(np.abs(h2p - h1p) <= 180.0, h2p - h1p,
                      np.where(h2p - h1p > 180.0, h2p - h1p - 360.0, h2p - h1p + 360.0))
        dhp = np.where(C1p * C2p == 0.0, 0.0, dh)
        dHp = 2.0 * np.sqrt(C1p * C2p) * np.sin(np.radians(dhp) / 2.0)
        Lbp = (L1 + L2) / 2.0
        Cbp = (C1p + C2p) / 2.0
        hsum = np.where(np.abs(h1p - h2p) > 180.0, h1p + h2p + 360.0, h1p + h2p)
        hbp = np.where(C1p * C2p == 0.0, h1p + h2p, hsum / 2.0) % 360.0
        T = (1.0 - 0.17 * np.cos(np.radians(hbp - 30.0))
             + 0.24 * np.cos(np.radians(2.0 * hbp))
             + 0.32 * np.cos(np.radians(3.0 * hbp + 6.0))
             - 0.20 * np.cos(np.radians(4.0 * hbp - 63.0)))
        dtheta = 30.0 * np.exp(-(((hbp - 275.0) / 25.0) ** 2))
        Rc = 2.0 * np.sqrt(Cbp ** 7 / (Cbp ** 7 + 25.0 ** 7 + 1e-30))
        Sl = 1.0 + (0.015 * (Lbp - 50.0) ** 2) / np.sqrt(20.0 + (Lbp - 50.0) ** 2)
        Sc = 1.0 + 0.045 * Cbp
        Sh = 1.0 + 0.015 * Cbp * T
        Rt = -np.sin(np.radians(2.0 * dtheta)) * Rc
        return np.sqrt((dLp / Sl) ** 2 + (dCp / Sc) ** 2 + (dHp / Sh) ** 2
                       + Rt * (dCp / Sc) * (dHp / Sh))

    def reference(self, params):
        np = self.np
        sig_s, sig_r, detail, midtone, mode = params
        lin = (self.srgb_decode(self.inp) @ np.array(SRGB_TO_LIN_REC2020, np.float32).T)
        lin = np.ascontiguousarray(lin.astype(np.float32))
        base, rs = self.exact_base(lin, sig_s, sig_r)
        out = self.finish(lin, base, detail, midtone, mode)
        lin_out = out @ np.array(LIN_REC2020_TO_SRGB, np.float32).T
        return self.srgb_encode(np.clip(lin_out, 0.0, 1.0)), rs

    def gpu_render(self, params, name, detail_override=None):
        p = dict(zip(("sigma_s", "sigma_r", "detail", "midtone", "mode"), params))
        if detail_override is not None:
            p["detail"] = detail_override
        dst = self.td / f"p29_{name}.png"
        rep = cli_render(self.fixture, dst, [bilat_op(p)])
        w, h, ch, samples = btio.png_pixels16(str(dst))
        got = self.np.array(samples, self.np.float32).reshape(h, w, ch)[:, :, :3] / 65535.0
        return got, rep

    def test_accuracy_vs_exact_25x25(self):
        if not self.cli_ok:
            self.skipTest("blazingtable binary not built")
        if self.np is None:
            self.skipTest("numpy unavailable: the exact 25x25 reference model needs it")
        np = self.np
        for name, params in PARAM_SETS.items():
            got, rep = self.gpu_render(params, name)
            self.assertEqual(rep["audit"]["nan_count"], 0, f"{name}: NaN in bilat render")
            self.assertEqual(rep["audit"]["inf_count"], 0, f"{name}: Inf in bilat render")
            ref, rs = self.reference(params)
            d = self.de2000(self.to_lab(ref), self.to_lab(got))
            mean = float(d.mean())
            p99 = float(np.percentile(d, 99.0))
            over = float((d > 1.5).mean())
            print(f"\n[P29 bilat {name}] rs={rs} taps={(2 * rs + 1) ** 2}->{4 * rs + 4} "
                  f"dE2000 mean={mean:.4f} p99={p99:.4f} max={float(d.max()):.2f} "
                  f"frac>1.5={over:.4f}", flush=True)
            self.assertLessEqual(mean, 0.5, f"{name}: dE2000 mean {mean:.4f} > 0.5")
            self.assertLessEqual(p99, 1.5, f"{name}: dE2000 p99 {p99:.4f} > 1.5")
            self.assertLessEqual(over, 0.01, f"{name}: {over:.3%} pixels exceed 1.5 dE")

    def test_zero_strength_identity(self):
        if not self.cli_ok:
            self.skipTest("blazingtable binary not built")
        if self.np is None:
            self.skipTest("numpy unavailable")
        np = self.np
        got, rep = self.gpu_render(PARAM_SETS["torture"], "ident", detail_override=0.0)
        self.assertEqual(rep["audit"]["nan_count"], 0, "NaN at detail=0")
        diff = np.abs(got - self.inp)
        print(f"\n[P29 bilat identity] detail=0 max={float(diff.max()):.6f} "
              f"mean={float(diff.mean()):.8f}", flush=True)
        self.assertLessEqual(float(diff.max()), 1e-3, "detail=0 is not an identity")
        self.assertLessEqual(float(diff.mean()), 1e-5, "detail=0 drifts the frame")

    def test_no_halo_or_ringing(self):
        if not self.cli_ok:
            self.skipTest("blazingtable binary not built")
        if self.np is None:
            self.skipTest("numpy unavailable")
        np = self.np

        def flips(profile):
            dd = np.sign(np.diff(profile))
            dd = dd[dd != 0]
            return int(np.sum(dd[1:] != dd[:-1]))

        for name, params in PARAM_SETS.items():
            got, _ = self.gpu_render(params, name)
            ref, _ = self.reference(params)
            dmax = float(np.abs(got.max() - ref.max()))
            dmin = float(np.abs(got.min() - ref.min()))
            bright = float(np.abs(got[20:120, 70:120].max() - ref[20:120, 70:120].max()))
            dark = float(np.abs(got[20:120, 20:70].min() - ref[20:120, 20:70].min()))
            prof_g = got[60, 45:95, 1]
            prof_r = ref[60, 45:95, 1]
            dprof = float(np.abs(prof_g - prof_r).max())
            print(f"\n[P29 bilat halo {name}] max={dmax:.5f} min={dmin:.5f} bright={bright:.5f} "
                  f"dark={dark:.5f} edge_profile={dprof:.5f} "
                  f"flips={flips(prof_g)}/{flips(prof_r)}", flush=True)
            self.assertLessEqual(dmax, 0.01, f"{name}: bilat overshoots more than the reference")
            self.assertLessEqual(dmin, 0.01, f"{name}: bilat undershoots more than the reference")
            self.assertLessEqual(bright, 0.01, f"{name}: halo in the bright flat")
            self.assertLessEqual(dark, 0.01, f"{name}: halo in the dark flat")
            self.assertLessEqual(dprof, 0.01, f"{name}: step-edge profile drifts")
            self.assertEqual(flips(prof_g), flips(prof_r), f"{name}: bilat adds ringing")

    def test_odd_and_degenerate_extents(self):
        if not self.cli_ok or self.fixture is None:
            self.skipTest("blazingtable binary or fixture unavailable")
        p = dict(zip(("sigma_s", "sigma_r", "detail", "midtone", "mode"), PARAM_SETS["torture"]))
        for width in (1, 2, 3, 5, 17, 333):
            dst = self.td / f"p29_odd_{width}.png"
            spec = dst.with_suffix(".spec.json")
            spec.write_text(json.dumps({"ops": [bilat_op(p)]}))
            rc, out, err, _ = btio.run(
                [btio.CLI, "render", str(self.fixture), str(dst), "--edit-json", str(spec),
                 "--bpp", "16", "--overwrite", "--log-json", "--width", str(width)], timeout=600)
            self.assertEqual(rc, 0, f"width={width}: render failed: {err[-300:]}")
            rep = json.loads(out[out.index("{"):])
            self.assertEqual(rep["audit"]["nan_count"], 0, f"width={width}: NaN")
            self.assertEqual(rep["audit"]["inf_count"], 0, f"width={width}: Inf")
        p2 = dict(p, mode=2, sigma_s=3.0, sigma_r=0.4, detail=0.35, midtone=0.1)
        dst = self.td / "p29_mode2_5.png"
        rep = cli_render(self.fixture, dst, [bilat_op(p2)])
        self.assertEqual(rep["audit"]["nan_count"], 0, "mode 2 NaN")
        self.assertEqual(rep["audit"]["inf_count"], 0, "mode 2 Inf")

    def _gpu_ms(self, dng, ops, tag, i):
        spec = self.td / f"p29_24mp_{tag}.spec.json"
        spec.write_text(json.dumps({"ops": ops}))
        dst = self.td / f"p29_24mp_{tag}_{i}.png"
        rc, out, err, _ = btio.run(
            [btio.CLI, "render", str(dng), str(dst), "--edit-json", str(spec),
             "--bpp", "8", "--overwrite", "--log-json"], timeout=900)
        self.assertEqual(rc, 0, f"{tag}: 24 MP render failed: {err[-400:]}")
        report = json.loads(out[out.index("{"):])
        self.assertEqual(report["audit"]["nan_count"], 0, f"{tag}: NaN at 24 MP")
        self.assertEqual(report["audit"]["inf_count"], 0, f"{tag}: Inf at 24 MP")
        return report["timing_ms"]["gpu"]

    def test_24mp_bilat_cost(self):
        if not self.cli_ok or not btio.GEN.is_file():
            self.skipTest("blazingtable binary or gen_torture_dng not built")
        dng = self.td / "p29_24mp.dng"
        gen = btio.run_plain([btio.GEN, str(dng), "4024", "6024", "iso=400"], timeout=900)
        if gen.returncode != 0 or not dng.is_file():
            self.skipTest(f"gen_torture_dng unavailable: {gen.stderr[-200:]}")
        stack = json.loads((ROOT / "bench" / "stacks" / "torture_multi_tier.json").read_text())
        with_b = stack["ops"]
        without_b = [o for o in with_b if o.get("op") != "bilat"]
        # WHY: a 3-tap run (sigma_s 0.5) shares every plane byte of the 25-tap run
        # WHY: (sigma_s 8), so comparing the two isolates tap work from the fixed
        # WHY: memory traffic: the brute-force 25x25 loop would scale ~69x here.
        narrow = json.loads(json.dumps(stack))
        for op in narrow["ops"]:
            if op.get("op") == "bilat":
                op["params"] = {"detail": 0.6, "sigma_r": 0.25, "sigma_s": 0.5, "midtone": 0.4}

        def median(values):
            return sorted(values)[len(values) // 2]

        # WHY: interleaved pairs + a discarded warm-up keep GPU clock drift out of
        # WHY: the delta, so the median pair delta is the pass cost, not the frame.
        self._gpu_ms(dng, without_b, "warm", 0)
        self._gpu_ms(dng, with_b, "warm", 1)
        self._gpu_ms(dng, narrow["ops"], "warm", 2)
        base, wide, thin = [], [], []
        for i in range(8):
            b = self._gpu_ms(dng, without_b, "nobilat", i)
            f = self._gpu_ms(dng, with_b, "bilat", i)
            t = self._gpu_ms(dng, narrow["ops"], "narrow", i)
            base.append(b)
            wide.append(f - b)
            thin.append(t - b)
        base_med, wide_med, thin_med = median(base), median(wide), median(thin)
        ratio = wide_med / max(base_med, 1e-6)
        scale_ceiling = scale_gate()
        scale_text = format_scale_ratio(wide_med, thin_med)
        gate_text = "deferred" if scale_ceiling is None else f"<={scale_ceiling:.1f}"
        # WHY: the pre-change brute-force pass measured ~1.9x the no-bilat baseline
        # WHY: (126.5 ms of 192.9 ms) and scales ~69x between sigma_s 0.5 and 8.
        print(f"\n[P29 bilat 24MP] no-bilat gpu={base_med:.2f} ms  bilat delta(rs=12)={wide_med:.2f} ms  "
              f"delta(rs=1)={thin_med:.2f} ms  delta/baseline={ratio:.4f}  rs12/rs1={scale_text}  "
              f"rs12/rs1 gate={gate_text}  total_with_bilat={base_med + wide_med:.2f} ms",
              flush=True)
        self.assertGreater(wide_med, 0.0, "bilat delta is not positive")
        # WHY: the gate is set for the ~10% GPU clock spread measured on this
        # WHY: hardware (ratio 0.25-0.38 across sessions); the pass must at least
        # WHY: stop dominating the frame, which the brute-force kernel did at 1.9x.
        self.assertLessEqual(ratio, 0.45,
                             f"bilat costs {ratio:.2f}x the no-bilat baseline ({wide_med:.2f} ms); "
                             "the pre-change brute-force pass was ~1.9x")
        if scale_ceiling is None:
            print(f"[P29 bilat 24MP] bare-metal M4 rs12/rs1 gate ({BARE_METAL_SCALE_GATE:.1f}x) "
                  f"deferred on GITHUB_ACTIONS=true; ratio={ratio:.4f} rs12/rs1={scale_text}",
                  flush=True)
        else:
            self.assertGreater(thin_med, 0.0,
                               f"bilat delta(rs=1) is not positive ({thin_med:.2f} ms) on bare metal")
            scale = wide_med / thin_med
            self.assertLessEqual(scale, scale_ceiling,
                                 f"sigma_s 0.5 -> 8 grew the pass {scale:.2f}x; a tap-bound 25x25 "
                                 f"loop grows 625/9 = 69.4x and the separable ceiling is 50/6 = 8.33x, "
                                 f"so this is the separable O(rs) path (gate {scale_ceiling:.1f}x)")

    def test_scale_gate_tracks_runner_class(self):
        # WHY: keep the bare-metal M4 ceiling locked at 5.0x and confirm non-positive
        # WHY: rs=1 deltas never print as bogus 1e7x ratios.
        saved = os.environ.get("GITHUB_ACTIONS")
        try:
            os.environ["GITHUB_ACTIONS"] = "true"
            self.assertIsNone(scale_gate())
            os.environ.pop("GITHUB_ACTIONS", None)
            self.assertEqual(scale_gate(), BARE_METAL_SCALE_GATE)
        finally:
            if saved is None:
                os.environ.pop("GITHUB_ACTIONS", None)
            else:
                os.environ["GITHUB_ACTIONS"] = saved
        self.assertEqual(format_scale_ratio(18.08, -5.46), "n/a(thin<=0)")
        self.assertEqual(format_scale_ratio(18.08, 0.0), "n/a(thin<=0)")
        self.assertEqual(format_scale_ratio(16.56, 10.30), "1.61")

    def test_metal_hip_source_parity(self):
        hip = HIP_TU.read_text(encoding="utf-8")
        metal = METAL_TU.read_text(encoding="utf-8")
        hip_kernels = re.findall(r'extern "C" __global__ void (\w+)\(', hip)
        metal_kernels = re.findall(r"kernel\s+void\s+(\w+)", metal)
        hip_launchers = re.findall(r'extern "C" int bt_hip_launch_(\w+)\(', hip)
        self.assertEqual(hip_kernels, KERNEL_ORDER, "modern_iops_fp32.hip kernel surface changed")
        self.assertEqual(metal_kernels, KERNEL_ORDER, "modern_iops_fp32.metal kernel surface changed")
        self.assertEqual(sorted(hip_launchers), sorted(KERNEL_ORDER),
                         "modern_iops_fp32.hip launcher surface changed")
        self.assertIn("1.4426950408889634f", hip, "kLog2E literal must stay")

        lit_re = re.compile(r"(?<![A-Za-z0-9_.])(\d+\.\d*|\.\d+)(?:[eE][-+]?\d+)?f?")
        def code_only(src):
            # WHY: prose in the mirrored WHY: blocks must not distort the parity counts.
            return re.sub(r"//[^\n]*", "", src)

        hip_reg = code_only(hip[hip.index("static __device__ inline float4 bilat_finish_px"):
                                hip.index('extern "C" __global__ void blurs_censor_f4')])
        metal_reg = code_only(metal[metal.index("static inline float4 bilat_finish_px"):
                                    metal.index("kernel void blurs_censor_f4")])
        hip_lits = {m.group(1) for m in lit_re.finditer(hip_reg)}
        metal_lits = {m.group(1) for m in lit_re.finditer(metal_reg)}
        missing = sorted(metal_lits - hip_lits)
        self.assertFalse(missing, f"Metal bilat literals missing in the HIP mirror: {missing}")
        self.assertEqual(metal_reg.count("exp2("), hip_reg.count("exp2("),
                         "Metal/HIP bilat exp2 counts differ")
        self.assertEqual(metal_reg.count("dot("), hip_reg.count("bt_dot("),
                         "Metal/HIP bilat dot counts differ")
        self.assertEqual(metal_reg.count("u.mode"), hip_reg.count("u.mode"),
                         "Metal/HIP bilat pass selector differs")
        self.assertIn("u.mode <= 1u", metal_reg)
        self.assertIn("u.mode <= 1u", hip_reg)
        for tok in ("-ffast-math", "--use_fast_math", "-Ofast", "unsafe-math"):
            self.assertNotIn(tok, hip_reg + metal_reg, f"fast-math token {tok} in the bilat path")
        # WHY: the launcher ABI is frozen by the P28-B probes at four parameters.
        self.assertIn('extern "C" int bt_hip_launch_bilat_l1_1x2_f4(\n'
                      "    const float4* src, float4* dst, const LocalContrastUniforms* u, "
                      "hipStream_t stream)", hip)


if __name__ == "__main__":
    unittest.main(verbosity=2)
