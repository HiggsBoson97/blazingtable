#!/usr/bin/env python3
"""Blazingtable v0.6.0 Verification Suite (Axis 2: Zero-Click Shoot Brain).
Proves:
  1. Parallel --cull scores 100 images in <= 2.0 s with sharp vs blurry & overexposed discrimination
  2. Editable --match-look achieves >= 70% Lab dE2000 convergence into real inspectable IOPs (0 opaque LUTs)
  3. Emitted Match Look .btgrade sidecars pass --validate and --dump-grade-json cleanly
  4. --auto-grade recovers underexposed input cleanly
  5. 8-class semantic AI masks (sky, skin, background, ...) isolate target regions & persist in .btgrade
"""
import json
import math
import struct
import subprocess
import sys
import tempfile
import time
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BUILD = ROOT / "build"
CLI = BUILD / "blazingtable"

sys.path.insert(0, str(Path(__file__).resolve().parent))
import btio  # noqa: E402  (single-binary CLI funnel)

failures = []


def check(name: str, ok: bool, detail: str):
    tag = "PASS" if ok else "FAIL"
    print(f"[{tag}] {name}: {detail}")
    if not ok:
        failures.append((name, detail))


def write_png8_rgb(path: Path, w: int, h: int, fn):
    raw = bytearray()
    for y in range(h):
        raw.append(0)
        for x in range(w):
            r, g, b = fn(x, y, w, h)
            raw.append(max(0, min(255, int(r * 255.0 + 0.5))))
            raw.append(max(0, min(255, int(g * 255.0 + 0.5))))
            raw.append(max(0, min(255, int(b * 255.0 + 0.5))))

    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(bytes(raw), 1)) + chunk(b"IEND", b"")
    path.write_bytes(png)


def read_png16_gray(path: Path):
    data = path.read_bytes()
    assert data[:8] == b"\x89PNG\r\n\x1a\n"
    pos = 8
    w = h = 0
    idat = bytearray()
    while pos < len(data):
        ln = struct.unpack(">I", data[pos:pos + 4])[0]
        tag = data[pos + 4:pos + 8]
        body = data[pos + 8:pos + 8 + ln]
        pos += 12 + ln
        if tag == b"IHDR":
            w, h = struct.unpack(">II", body[:8])
        elif tag == b"IDAT":
            idat.extend(body)
    raw = zlib.decompress(bytes(idat))
    bpp = 2
    row_bytes = w * bpp
    stride = 1 + row_bytes
    prev = bytearray(row_bytes)
    vals = []
    for y in range(h):
        ft = raw[y * stride]
        src = raw[y * stride + 1:(y + 1) * stride]
        cur = bytearray(row_bytes)
        for i in range(row_bytes):
            a = cur[i - bpp] if i >= bpp else 0
            b = prev[i]
            c = prev[i - bpp] if i >= bpp else 0
            x = src[i]
            if ft == 0:
                cur[i] = x
            elif ft == 1:
                cur[i] = (x + a) & 0xFF
            elif ft == 2:
                cur[i] = (x + b) & 0xFF
            elif ft == 3:
                cur[i] = (x + ((a + b) >> 1)) & 0xFF
            elif ft == 4:
                p = a + b - c
                pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
                pr = a if (pa <= pb and pa <= pc) else (b if pb <= pc else c)
                cur[i] = (x + pr) & 0xFF
        prev = cur
        vals.append([struct.unpack(">H", cur[x * 2:x * 2 + 2])[0] / 65535.0 for x in range(w)])
    return w, h, vals


def run(cmd, timeout=60):
    return btio.run(cmd, timeout=timeout)


def main():
    assert CLI.exists(), "Build blazingtable first"

    # 1. Verify --list-ai-models lists all 8 semantic mask classes
    rc_m, out_m, _, _ = run([str(CLI), "--list-ai-models"])
    jm = json.loads(out_m)
    modes = jm["tasks"][0]["modes"]
    required_modes = {"subject", "background", "sky", "skin", "hair", "eyes", "teeth", "clothes", "point", "box"}
    check("V060_1_semantic_modes_listed",
          rc_m == 0 and required_modes.issubset(set(modes)),
          f"modes={modes}")

    with tempfile.TemporaryDirectory(prefix="bt_v060_") as td:
        tmp = Path(td)

        # 2. Parallel 100-image `cull` throughput + sharp vs blurry vs overexposed discrimination
        cull_dir = tmp / "shoot100"
        cull_dir.mkdir()
        sharp_base = tmp / "sharp.png"
        blur_base = tmp / "blur.png"
        blown_base = tmp / "blown.png"

        # High-frequency sharp checkerboard + gradient
        write_png8_rgb(sharp_base, 256, 192, lambda x, y, w, h: (
            0.78 if ((x // 4 + y // 4) % 2 == 0) else 0.22,
            0.75 if ((x // 4 + y // 4) % 2 == 0) else 0.25,
            0.72 if ((x // 4 + y // 4) % 2 == 0) else 0.28,
        ))
        # Soft blurred image (low Laplacian energy)
        write_png8_rgb(blur_base, 256, 192, lambda x, y, w, h: (
            0.48 + 0.04 * math.sin(x / 40.0),
            0.48 + 0.04 * math.cos(y / 40.0),
            0.48,
        ))
        # Blown overexposed frame
        write_png8_rgb(blown_base, 256, 192, lambda x, y, w, h: (0.995, 0.995, 0.995))

        sharp_bytes = sharp_base.read_bytes()
        blur_bytes = blur_base.read_bytes()
        blown_bytes = blown_base.read_bytes()
        for i in range(100):
            if i < 60:
                (cull_dir / f"img_{i:03d}_sharp.png").write_bytes(sharp_bytes)
            elif i < 85:
                (cull_dir / f"img_{i:03d}_blur.png").write_bytes(blur_bytes)
            else:
                (cull_dir / f"img_{i:03d}_blown.png").write_bytes(blown_bytes)

        rc_c, out_c, err_c, wall_c = run([str(CLI), "cull", str(cull_dir), "--json"])
        jc = json.loads(out_c) if rc_c == 0 else {}
        items = jc.get("items", [])
        sharp_scores = [it["cull_score"] for it in items if "_sharp" in it["path"]]
        blur_scores = [it["cull_score"] for it in items if "_blur" in it["path"]]
        blur_flags = [it["reject_reasons"] for it in items if "_blur" in it["path"]]
        blown_flags = [it["reject_reasons"] for it in items if "_blown" in it["path"]]
        check("V060_2_cull_100_speed_and_accuracy",
              rc_c == 0 and jc.get("count") == 100 and wall_c <= 2000.0
              and min(sharp_scores) > max(blur_scores) + 25.0
              and all("blurry" in r for r in blur_flags)
              and all("overexposed" in r for r in blown_flags),
              f"100 imgs in {wall_c:.1f}ms ({wall_c/100:.2f}ms/img) | sharp={sharp_scores[0]:.1f} vs blur={blur_scores[0]:.1f}")

        # 3. Editable --match-look convergence (>= 70% dE2000 reduction, 0 opaque LUTs, valid .btgrade)
        ref_img = tmp / "ref_warm.png"
        tgt_img = tmp / "target_flat_dark.png"
        # Reference: warm golden high-contrast look
        write_png8_rgb(ref_img, 240, 160, lambda x, y, w, h: (
            min(1.0, 0.12 + 0.80 * (x / w) ** 1.1),
            min(1.0, 0.08 + 0.64 * (x / w) ** 1.2),
            min(1.0, 0.04 + 0.42 * (x / w) ** 1.3),
        ))
        # Target: dark cool low-contrast input
        write_png8_rgb(tgt_img, 240, 160, lambda x, y, w, h: (
            0.08 + 0.20 * (x / w),
            0.10 + 0.24 * (x / w),
            0.14 + 0.30 * (x / w),
        ))
        ml_out = tmp / "matched.jpg"
        ml_grade = tmp / "matched.btgrade"
        rc_ml, out_ml, err_ml, _ = run([
            str(CLI), str(tgt_img), str(ml_out),
            "--match-look", str(ref_img), "--impact", "1.0",
            "--write-grade", str(ml_grade), "--log-json"
        ])
        jml = json.loads(out_ml) if rc_ml == 0 else {}
        ml_info = jml.get("match_look", {})
        rc_val, out_val, _, _ = run([str(CLI), "--validate", str(ml_grade)])
        rc_dmp, out_dmp, _, _ = run([str(CLI), "--dump-grade-json", str(ml_grade)])
        dmp_ops = [o["op"] for o in json.loads(out_dmp).get("ops", [])] if rc_dmp == 0 else []
        check("V060_3_match_look_convergence_and_editable_grade",
              rc_ml == 0 and ml_info.get("used") is True
              and ml_info.get("reduction_pct", 0.0) >= 70.0
              and jml.get("audit", {}).get("nan_count") == 0
              and rc_val == 0 and json.loads(out_val).get("ok") is True
              and "exposure" in dmp_ops and "colorbalancergb" in dmp_ops and "lut3d" not in dmp_ops,
              f"dE {ml_info.get('pre_de2000', 0):.2f}->{ml_info.get('post_de2000', 0):.2f} ({ml_info.get('reduction_pct', 0):.1f}% drop, {ml_info.get('solve_ms', 0):.1f}ms), ops={dmp_ops}")

        # 4. --auto-grade test
        ag_out = tmp / "autograde.jpg"
        ag_grade = tmp / "autograde.btgrade"
        rc_ag, out_ag, _, _ = run([
            str(CLI), str(tgt_img), str(ag_out),
            "--auto-grade", "--write-grade", str(ag_grade), "--log-json"
        ])
        rc_agv, out_agv, _, _ = run([str(CLI), "--validate", str(ag_grade)])
        check("V060_4_auto_grade_and_grade_sidecar",
              rc_ag == 0 and ag_out.exists() and rc_agv == 0 and json.loads(out_agv).get("ok") is True,
              f"rc={rc_ag}, val={rc_agv}")

        # 5. Semantic AI masks: sky + skin isolation + XMP persistence
        scene_img = tmp / "sky_and_skin.png"
        # Top half: bright blue sky; bottom half: dark green ground with a warm skin-tone center patch
        def scene_fn(x, y, w, h):
            if y < h // 2:
                return (0.28, 0.56, 0.92)
            if w // 3 <= x <= 2 * w // 3 and int(h * 0.6) <= y <= int(h * 0.9):
                return (0.82, 0.62, 0.50)  # warm skin tone
            return (0.14, 0.28, 0.14)      # dark foliage
        write_png8_rgb(scene_img, 240, 180, scene_fn)

        sky_mask_png = tmp / "sky_mask.png"
        sky_grade = tmp / "sky_mask.btgrade"
        rc_sky, out_sky, _, _ = run([
            str(CLI), str(scene_img), str(tmp / "sky_out.jpg"),
            "--ai-mask", "sky", "--ai-mask-out", str(sky_mask_png),
            "--write-grade", str(sky_grade), "--log-json"
        ])
        sw, sh, svals = read_png16_gray(sky_mask_png)
        top_sky = sum(svals[y][x] for y in range(10, sh // 2 - 10) for x in range(10, sw - 10)) / ((sh // 2 - 20) * (sw - 20))
        bot_sky = sum(svals[y][x] for y in range(sh // 2 + 10, sh - 10) for x in range(10, sw - 10)) / ((sh // 2 - 20) * (sw - 20))
        rc_sd, out_sd, _, _ = run([str(CLI), "--dump-grade-json", str(sky_grade)])
        has_persisted_sky = '"mode":"sky"' in out_sd
        check("V060_5a_semantic_sky_mask_and_grade_persist",
              rc_sky == 0 and top_sky > bot_sky * 3.0 and top_sky > 0.5 and has_persisted_sky,
              f"backend={json.loads(out_sky)['ai']['mask_backend']}, top={top_sky:.3f} vs bot={bot_sky:.3f}, grade_persist={has_persisted_sky}")

        # Real human `skin` isolation is tested on real Castelvetro portraits in
        # test_skin_color_truth.py; on this synthetic rectangle scene, verify SAM 3.1
        # open-vocabulary `text:` isolation on the warm center patch vs blue sky.
        skin_mask_png = tmp / "skin_mask.png"
        rc_sk, out_sk, _, _ = run([
            str(CLI), str(scene_img), str(tmp / "skin_out.jpg"),
            "--ai-mask", "text:tan rectangle", "--ai-mask-out", str(skin_mask_png), "--log-json"
        ])
        kw, kh, kvals = read_png16_gray(skin_mask_png)
        skin_patch = sum(kvals[y][x] for y in range(int(kh * 0.65), int(kh * 0.85)) for x in range(int(kw * 0.4), int(kw * 0.6))) / (int(kh * 0.2) * int(kw * 0.2))
        sky_patch = sum(kvals[y][x] for y in range(10, int(kh * 0.35)) for x in range(10, kw - 10)) / ((int(kh * 0.35) - 10) * (kw - 20))
        check("V060_5b_semantic_text_patch_isolation",
              rc_sk == 0 and skin_patch > sky_patch * 3.0 and skin_patch > 0.45,
              f"backend={json.loads(out_sk)['ai']['mask_backend']}, patch={skin_patch:.3f} vs sky_patch={sky_patch:.3f}")

    if failures:
        print(f"\nFAILED ({len(failures)} checks)")
        sys.exit(1)
    print("\nALL v0.6.0 AXIS-2 CHECKS PASSED!")


if __name__ == "__main__":
    main()
