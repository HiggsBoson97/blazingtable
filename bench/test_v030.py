#!/usr/bin/env python3
"""
Blazingtable v0.3.0 Native Apple Silicon AI Verification Suite
Proves all 4 native AI features end-to-end (0 ONNX Runtime, 0 forbidden libs):
  A1. --list-ai-models discovery & native Apple Silicon backend report
  A2. ai_raw_denoise: pre-demosaic Bayer 4-plane VST denoiser reduces high-ISO noise (>30%)
  A3. ai_denoise + DWT detail recovery: reduces flat noise (>40%) while DWT preserves fine texture
  A4. ai_mask: promptable point/box/subject ANE mask + 16-bit PNG export + selective exposure isolation
  A5. ai_upscale: native Apple MetalFX hardware spatial scaler 2x and 4x exact dimensions & crisp edges
  A6. Non-destructive .btgrade persistence round-trip for AI ops
"""

import json
import math
import os
import random
import struct
import subprocess
import sys
import tempfile
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BUILD = ROOT / "build"
BT_CLI = BUILD / "blazingtable"
GEN_DNG = BUILD / "gen_torture_dng"

sys.path.insert(0, str(Path(__file__).resolve().parent))
import btio


def write_png16_rgb_rows(path: Path, w: int, h: int, rows_rgb16):
    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
    ihdr = struct.pack(">IIBBBBB", w, h, 16, 2, 0, 0, 0)
    raw = bytearray()
    for y in range(h):
        raw.append(0)
        row = rows_rgb16[y]
        raw.extend(struct.pack(f">{w * 3}H", *row))
    idat = zlib.compress(bytes(raw), 6)
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", idat) + chunk(b"IEND", b""))


def region_stats(png_path: Path, x0: int, y0: int, x1: int, y1: int):
    w, h, bd, ch, raw = btio.read_png16_rgb(png_path)
    vals = []
    for y in range(max(0, y0), min(h, y1)):
        for x in range(max(0, x0), min(w, x1)):
            off = (y * w + x) * ch * 2
            r, g, b = struct.unpack_from(">HHH", raw, off)
            lum = (0.2126 * r + 0.7152 * g + 0.0722 * b) / 65535.0
            vals.append(lum)
    mean = sum(vals) / max(len(vals), 1)
    var = sum((v - mean) ** 2 for v in vals) / max(len(vals), 1)
    return mean, math.sqrt(var)


def inject_dng_bayer_noise(src_dng: Path, dst_dng: Path, sigma_u16: float = 420.0):
    """Inject deterministic high-ISO shot noise directly into the uncompressed uint16 Bayer strip of a torture DNG."""
    data = bytearray(src_dng.read_bytes())
    # gen_torture_dng stores raw strip immediately at the end: w*h*2 bytes
    rng = random.Random(42)
    raw_bytes = 600 * 400 * 2
    start = len(data) - raw_bytes
    for i in range(start, len(data), 2):
        v = struct.unpack_from("<H", data, i)[0]
        nv = int(max(512, min(16383, round(v + rng.gauss(0.0, sigma_u16)))))
        struct.pack_into("<H", data, i, nv)
    dst_dng.write_bytes(bytes(data))


def main():
    results = {}
    failures = []

    def check(name, cond, detail):
        results[name] = {"pass": bool(cond), "detail": detail}
        print(f"[{'PASS' if cond else 'FAIL'}] {name}: {detail}")
        if not cond:
            failures.append(f"{name}: {detail}")

    with tempfile.TemporaryDirectory(prefix="bt_v030_") as td:
        tmp = Path(td)

        # ---------------------------------------------------------------------
        # A0: Fail-loud [MODEL_NOT_INSTALLED] (exit code 4) on empty models dir
        # ---------------------------------------------------------------------
        empty_models = tmp / "empty_models"
        empty_models.mkdir()
        empty_env = dict(os.environ, BLAZINGTABLE_MODELS=str(empty_models))
        fl_dng = tmp / "fl_256x176.dng"
        assert btio.run([str(GEN_DNG), str(fl_dng), "256", "176"])[0] == 0
        fl_ok = True
        fl_details = []
        for tag, extra_args in (
            ("models_verify", ["models", "verify", "--json"]),
            ("ai_mask", ["render", str(fl_dng), str(tmp / "fl1.png"), "--ai-mask", "subject", "--log-json"]),
            ("ai_raw_denoise", ["render", str(fl_dng), str(tmp / "fl2.png"), "--ai-raw-denoise", "0.5", "--log-json"]),
            ("ai_denoise", ["render", str(fl_dng), str(tmp / "fl3.png"), "--ai-denoise", "0.5", "--log-json"]),
            ("ai_upscale", ["render", str(fl_dng), str(tmp / "fl4.png"), "--ai-upscale", "2", "--log-json"]),
        ):
            p = subprocess.run([str(BT_CLI)] + extra_args, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                               text=True, env=empty_env)
            comb = p.stdout + "\n" + p.stderr
            ok_one = (p.returncode == 4 and "MODEL_NOT_INSTALLED" in comb)
            fl_ok = fl_ok and ok_one
            fl_details.append(f"{tag}=rc{p.returncode}")
        check("A0_fail_loud_model_not_installed", fl_ok, ", ".join(fl_details))

        # ---------------------------------------------------------------------
        # A1: --list-ai-models discovery (canonical v0.9.0 CoreML backends)
        # ---------------------------------------------------------------------
        rc, out, err, _ = btio.run([str(BT_CLI), "--list-ai-models"])
        jm = json.loads(out)
        tasks = {t["task"]: t["active_backend"] for t in jm.get("tasks", [])}
        check("A1_list_ai_models",
              rc == 0 and jm.get("onnx_runtime") is False and jm.get("apple_silicon_native") is True
              and len(tasks) == 4
              and tasks.get("ai_mask") == "coreml_sam31_birefnet_gpu"
              and tasks.get("ai_raw_denoise") == "coreml_ansel_raw_ane"
              and tasks.get("ai_denoise") == "coreml_scunet_rgb_gpu"
              and tasks.get("ai_upscale") in ("coreml_realplksr_2x_gpu", "coreml_realplksr_4x_gpu"),
              f"tasks={tasks}")

        # ---------------------------------------------------------------------
        # A2: Pre-Demosaic Bayer RAW Denoise (--ai-raw-denoise)
        # ---------------------------------------------------------------------
        clean_dng = tmp / "clean_600x400.dng"
        noisy_dng = tmp / "noisy_600x400.dng"
        assert btio.run([str(GEN_DNG), str(clean_dng), "600", "400"])[0] == 0
        inject_dng_bayer_noise(clean_dng, noisy_dng, sigma_u16=520.0)

        raw_off = tmp / "raw_off.png"
        raw_on = tmp / "raw_on.png"
        assert btio.run([str(BT_CLI), str(noisy_dng), str(raw_off)])[0] == 0
        rc_rd, out_rd, _, ms_rd = btio.run([
            str(BT_CLI), str(noisy_dng), str(raw_on),
            "--ai-raw-denoise", "0.85", "--log-json"
        ])
        j_rd = json.loads(out_rd)
        # Measure high-frequency local noise residual (pixel - 3x3 mean, gradient-invariant!)
        def hf_noise_std(png_path, x0, y0, x1, y1):
            w, h, _, ch, raw = btio.read_png16_rgb(png_path)
            def lum(x, y):
                r, g, b = struct.unpack_from(">HHH", raw, (y * w + x) * ch * 2)
                return (0.2126 * r + 0.7152 * g + 0.0722 * b) / 65535.0
            res = []
            for y in range(y0 + 1, y1 - 1):
                for x in range(x0 + 1, x1 - 1):
                    c = lum(x, y)
                    nb = (lum(x - 1, y) + lum(x + 1, y) + lum(x, y - 1) + lum(x, y + 1)) * 0.25
                    res.append(c - nb)
            mean = sum(res) / max(len(res), 1)
            return math.sqrt(sum((v - mean) ** 2 for v in res) / max(len(res), 1))

        std_off = hf_noise_std(raw_off, 20, 20, 120, 100)
        std_on = hf_noise_std(raw_on, 20, 20, 120, 100)
        reduction = (1.0 - std_on / max(std_off, 1e-6)) * 100.0
        check("A2_ai_raw_denoise_bayer_noise_reduction",
              rc_rd == 0 and j_rd["ok"] and j_rd["ai"]["raw_denoise_backend"] == "coreml_ansel_raw_ane"
              and reduction >= 40.0 and j_rd["audit"]["nan_count"] == 0 and j_rd["audit"]["inf_count"] == 0,
              f"hf_noise_off={std_off:.4f} -> hf_noise_on={std_on:.4f} ({reduction:.1f}% Bayer noise reduction), wall={ms_rd:.1f}ms")

        # ---------------------------------------------------------------------
        # A3: AI RGB Denoise + Exact Wavelet DWT Detail Recovery
        # ---------------------------------------------------------------------
        rng = random.Random(7)
        w, h = 400, 300
        rows = []
        for y in range(h):
            row = []
            for x in range(w):
                if x < 200:
                    # Flat noisy gray patch
                    base = 28000
                    r = int(max(0, min(65535, base + rng.gauss(0, 4200))))
                    g = int(max(0, min(65535, base + rng.gauss(0, 4200))))
                    b = int(max(0, min(65535, base + rng.gauss(0, 4200))))
                else:
                    # High-frequency fine checkerboard micro-texture
                    v = 34000 if ((x + y) & 1) == 0 else 22000
                    r = g = b = v
                row.extend([r, g, b])
            rows.append(row)
        noisy_rgb = tmp / "noisy_rgb.png"
        write_png16_rgb_rows(noisy_rgb, w, h, rows)

        rgb_off = tmp / "rgb_off.png"
        rgb_d0 = tmp / "rgb_d0.png"
        rgb_d7 = tmp / "rgb_d7.png"
        assert btio.run([str(BT_CLI), str(noisy_rgb), str(rgb_off)])[0] == 0
        rc_d0, out_d0, _, _ = btio.run([
            str(BT_CLI), str(noisy_rgb), str(rgb_d0),
            "--ai-denoise", "0.85", "--ai-detail", "0.0", "--log-json"
        ])
        rc_d7, out_d7, _, _ = btio.run([
            str(BT_CLI), str(noisy_rgb), str(rgb_d7),
            "--ai-denoise", "0.85", "--ai-detail", "0.75", "--log-json"
        ])
        jd0 = json.loads(out_d0)
        jd7 = json.loads(out_d7)
        _, flat_off = region_stats(rgb_off, 20, 20, 180, 280)
        _, flat_d0 = region_stats(rgb_d0, 20, 20, 180, 280)
        _, tex_d0 = region_stats(rgb_d0, 220, 20, 380, 280)
        _, tex_d7 = region_stats(rgb_d7, 220, 20, 380, 280)
        flat_red = (1.0 - flat_d0 / max(flat_off, 1e-6)) * 100.0
        check("A3_ai_rgb_denoise_and_dwt_detail_recovery",
              rc_d0 == 0 and rc_d7 == 0 and jd7["ai"]["rgb_denoise_backend"] == "coreml_scunet_rgb_gpu"
              and flat_red >= 40.0 and tex_d7 > tex_d0 * 1.15
              and jd7["audit"]["nan_count"] == 0 and jd7["audit"]["inf_count"] == 0,
              f"flat_noise_reduction={flat_red:.1f}%, texture_std(detail=0)={tex_d0:.4f} -> texture_std(detail=0.75)={tex_d7:.4f}")

        # ---------------------------------------------------------------------
        # A4: Promptable AI Mask (Point/Box/Subject) + 16-bit PNG Export + Exposure Isolation
        # ---------------------------------------------------------------------
        sw, sh = 600, 400
        srows = []
        for y in range(sh):
            row = []
            for x in range(sw):
                # Distinct crimson disk centered at (180, 160), radius 65 on cool slate background
                dist2 = (x - 180) ** 2 + (y - 160) ** 2
                if dist2 <= 65 ** 2:
                    row.extend([42000, 14000, 14000])
                else:
                    row.extend([18000, 22000, 30000])
            srows.append(row)
        scene_png = tmp / "scene_obj.png"
        write_png16_rgb_rows(scene_png, sw, sh, srows)

        mask_png = tmp / "ai_mask_export.png"
        ai_spec = tmp / "ai_mask_spec.json"
        ai_spec.write_text(json.dumps({
            "ops": [
                {
                    "op": "exposure", "instance": 0, "params": {"exposure": 1.4},
                    "mask": {
                        "opacity": 100,
                        "ai": {
                            "mode": "point",
                            "points": [{"x": 0.30, "y": 0.40, "label": 1}, {"x": 0.85, "y": 0.85, "label": 0}],
                            "export_png": str(mask_png)
                        }
                    }
                }
            ]
        }))
        scene_base = tmp / "scene_base.png"
        scene_masked = tmp / "scene_masked.png"
        assert btio.run([str(BT_CLI), str(scene_png), str(scene_base)])[0] == 0
        rc_am, out_am, err_am, ms_am = btio.run([
            str(BT_CLI), str(scene_png), str(scene_masked),
            "--edit-json", str(ai_spec), "--log-json"
        ])
        jam = json.loads(out_am) if out_am.strip().startswith("{") else {"ok": False, "ai": {"mask_backend": ""}, "audit": {"nan_count": -1}, "err": f"rc={rc_am} err={err_am[:300]}"}
        mw, mh, mbd, _, _ = btio.read_png16_rgb(mask_png)
        fg_base, _ = region_stats(scene_base, 160, 140, 200, 180)
        fg_mask, _ = region_stats(scene_masked, 160, 140, 200, 180)
        bg_base, _ = region_stats(scene_base, 480, 310, 560, 370)
        bg_mask, _ = region_stats(scene_masked, 480, 310, 560, 370)
        fg_gain = fg_mask - fg_base
        bg_drift = abs(bg_mask - bg_base)
        check("A4_ai_mask_promptable_isolation_and_png16_export",
              rc_am == 0 and jam["ok"] and jam["ai"]["mask_backend"] == "coreml_sam31_birefnet_gpu"
              and mask_png.exists() and mw == sw and mh == sh and mbd == 16
              and fg_gain > 0.12 and bg_drift < 0.05 and jam["audit"]["nan_count"] == 0,
              f"backend={jam['ai']['mask_backend']}, mask={mw}x{mh}@{mbd}b, fg_gain=+{fg_gain:.3f}, bg_drift={bg_drift:.4f}, wall={ms_am:.1f}ms")

        # ---------------------------------------------------------------------
        # A5: Native Apple MetalFX Hardware Spatial Upscaler (2x AND 4x!)
        # ---------------------------------------------------------------------
        uw, uh = 320, 240
        urows = []
        for y in range(uh):
            row = []
            for x in range(uw):
                v = 52000 if (x > 120 and x < 200 and y > 80 and y < 160) else 16000
                row.extend([v, v, v])
            urows.append(row)
        up_in = tmp / "up_in_320x240.png"
        write_png16_rgb_rows(up_in, uw, uh, urows)

        up_2x = tmp / "up_2x.png"
        up_4x = tmp / "up_4x.png"
        rc_u2, out_u2, _, ms_u2 = btio.run([str(BT_CLI), str(up_in), str(up_2x), "--ai-upscale", "2", "--log-json"])
        rc_u4, out_u4, _, ms_u4 = btio.run([str(BT_CLI), str(up_in), str(up_4x), "--ai-upscale", "4", "--log-json"])
        ju2 = json.loads(out_u2)
        ju4 = json.loads(out_u4)
        w2, h2, _, _, _ = btio.read_png16_rgb(up_2x)
        w4, h4, _, _, _ = btio.read_png16_rgb(up_4x)
        in_mean, _ = region_stats(up_2x, 280, 200, 360, 280)
        out_mean, _ = region_stats(up_2x, 20, 20, 100, 100)
        check("A5_realplksr_neural_upscale_2x_and_4x",
              rc_u2 == 0 and rc_u4 == 0 and w2 == 640 and h2 == 480 and w4 == 1280 and h4 == 960
              and ju2["ai"]["upscale_backend"] == "coreml_realplksr_2x_gpu"
              and ju4["ai"]["upscale_backend"] == "coreml_realplksr_4x_gpu"
              and (in_mean - out_mean) > 0.45
              and ju2["audit"]["nan_count"] == 0 and ju4["audit"]["nan_count"] == 0,
              f"2x={w2}x{h2} ({ms_u2:.1f}ms), 4x={w4}x{h4} ({ms_u4:.1f}ms), edge_contrast={in_mean - out_mean:.3f}")

        # ---------------------------------------------------------------------
        # A6: Non-Destructive .btgrade Persistence Round-Trip for All AI Ops
        # ---------------------------------------------------------------------
        ai_grade = tmp / "ai_persist.btgrade"
        ai_rt_spec = tmp / "ai_rt.json"
        ai_rt_spec.write_text(json.dumps({
            "ops": [
                {"op": "ai_raw_denoise", "params": {"strength": 0.7, "blend": 0.9}},
                {"op": "ai_denoise", "params": {"strength": 0.6, "detail_recovery": 0.4}},
                {"op": "ai_upscale", "params": {"scale": 2, "sharpness": 0.3}},
            ]
        }))
        out_rt1 = tmp / "rt1.png"
        out_rt2 = tmp / "rt2.png"
        rc_rt1, _, _, _ = btio.run([str(BT_CLI), str(clean_dng), str(out_rt1),
                                     "--edit-json", str(ai_rt_spec), "--write-grade", str(ai_grade)])
        rc_dmp, out_dmp, _, _ = btio.run([str(BT_CLI), "--dump-grade-json", str(ai_grade)])
        jdmp = json.loads(out_dmp)
        op_names = {o["op"] for o in jdmp["ops"]}
        rc_rt2, out_rt2_j, err_rt2, _ = btio.run([str(BT_CLI), str(clean_dng), str(ai_grade), str(out_rt2), "--log-json"])
        jrt2 = json.loads(out_rt2_j) if out_rt2_j.strip().startswith("{") else {"ok": False, "geometry": {"out_width": 0, "out_height": 0}, "ai": {}, "err": f"rc={rc_rt2} err={err_rt2[:300]}"}
        check("A6_ai_grade_persistence_roundtrip",
              rc_rt1 == 0 and rc_dmp == 0 and rc_rt2 == 0
              and {"ai_raw_denoise", "ai_denoise", "ai_upscale"}.issubset(op_names)
              and jrt2["geometry"]["out_width"] == 1200 and jrt2["geometry"]["out_height"] == 800
              and jrt2["ai"]["raw_denoise_backend"] == "coreml_ansel_raw_ane"
              and jrt2["ai"]["rgb_denoise_backend"] == "coreml_scunet_rgb_gpu"
              and jrt2["ai"]["upscale_backend"] == "coreml_realplksr_2x_gpu",
              f"persisted_ops={sorted(op_names & {'ai_raw_denoise','ai_denoise','ai_upscale'})}, replay_out={jrt2['geometry']['out_width']}x{jrt2['geometry']['out_height']}")

    print("\n=== v0.3.0 AI SUMMARY ===")
    print(f"Passed: {sum(1 for r in results.values() if r['pass'])}/{len(results)}")
    if failures:
        print("FAILURES:")
        for f in failures:
            print("  -", f)
        sys.exit(1)
    print("ALL v0.3.0 NATIVE APPLE SILICON AI GATES PASSED!")


if __name__ == "__main__":
    main()
