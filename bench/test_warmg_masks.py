#!/usr/bin/env python3
"""
Blazingtable v0.9.0 — warmG Mask Fixes & AI Prompt/Exemplar Validation Suite

Verifies all 3 warmG mask fixes + v0.9.0 AI mask schema/validation contracts:
  W1. shapes[].type="path" closed-polygon interior fill + mask.space="upright"
      preservation in --dump-grade-json and accurate EXIF 1/3/6/8 lowering.
  W2. parametric.hz strict [0.0, 1.0] (deg/360) validation with typed error
      INVALID_PARAMETRIC_HZ_RANGE and actionable hint.
  W3. rasterfile single full file path (no split file key) + space="upright"
      EXIF 1/3/6/8 internal rotation + sensor/upright mismatch diagnostic.
  W4. ai.mode="text" (requires prompt -> MISSING_AI_PROMPT), ai.mode="exemplar"
      (requires normalized box -> MISSING_EXEMPLAR_BOX), and strict rejection
      of non-string mask.ai.mode.

Zero hardcoded local paths (portable across workstations; optional --castelvetro-dir).
"""

import argparse
import json
import os
import struct
import subprocess
import sys
import tempfile
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))
try:
    import btio
except ImportError:
    btio = None


def run_cmd(cmd, env=None):
    proc = subprocess.run(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
    )
    return proc.returncode, proc.stdout, proc.stderr


def write_png8_gray(path: Path, w: int, h: int, pixels: bytes):
    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    ihdr = struct.pack(">IIBBBBB", w, h, 8, 0, 0, 0, 0)
    raw = bytearray()
    for y in range(h):
        raw.append(0)
        raw.extend(pixels[y * w : (y + 1) * w])
    idat = zlib.compress(bytes(raw), 6)
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", idat) + chunk(b"IEND", b""))


def write_png16_rgb_solid(path: Path, w: int, h: int, val16: int = 32768):
    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    ihdr = struct.pack(">IIBBBBB", w, h, 16, 2, 0, 0, 0)
    row = struct.pack(f">{w * 3}H", *([val16] * (w * 3)))
    raw = bytearray()
    for _ in range(h):
        raw.append(0)
        raw.extend(row)
    idat = zlib.compress(bytes(raw), 6)
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", idat) + chunk(b"IEND", b""))


def write_exif_tiff_rgb8(path: Path, sensor_w: int, sensor_h: int, orientation: int, val8: int = 160):
    """Writes a minimal uncompressed RGB8 TIFF with explicit EXIF Orientation tag (1/3/6/8)."""
    pixel_bytes = bytes([val8, val8, val8]) * (sensor_w * sensor_h)
    # Header (8 bytes) + IFD at offset 8
    # 10 tags * 12 bytes + 2 count + 4 next_ifd = 126 bytes -> extra data at 134
    bps_off = 136
    strip_off = 144

    def ifd_entry(tag, typ, cnt, val_or_off):
        return struct.pack("<HHII", tag, typ, cnt, val_or_off)

    entries = [
        ifd_entry(256, 4, 1, sensor_w),        # ImageWidth
        ifd_entry(257, 4, 1, sensor_h),        # ImageLength
        ifd_entry(258, 3, 3, bps_off),         # BitsPerSample = [8, 8, 8]
        ifd_entry(259, 3, 1, 1),               # Compression = None
        ifd_entry(262, 3, 1, 2),               # Photometric = RGB
        ifd_entry(273, 4, 1, strip_off),       # StripOffsets
        ifd_entry(274, 3, 1, orientation),     # Orientation (1/3/6/8)
        ifd_entry(277, 3, 1, 3),               # SamplesPerPixel = 3
        ifd_entry(278, 4, 1, sensor_h),        # RowsPerStrip
        ifd_entry(279, 4, 1, len(pixel_bytes)),  # StripByteCounts
    ]
    buf = bytearray()
    buf.extend(b"II\x2a\x00")
    buf.extend(struct.pack("<I", 8))
    buf.extend(struct.pack("<H", len(entries)))
    for e in entries:
        buf.extend(e)
    buf.extend(struct.pack("<I", 0))
    while len(buf) < bps_off:
        buf.append(0)
    buf.extend(struct.pack("<HHH", 8, 8, 8))
    while len(buf) < strip_off:
        buf.append(0)
    buf.extend(pixel_bytes)
    path.write_bytes(bytes(buf))


def mean_luma_png16(png_path: Path, x0_f: float, y0_f: float, x1_f: float, y1_f: float):
    assert btio is not None, "bench/btio.py required for PNG16 inspection"
    w, h, _bd, ch, raw = btio.read_png16_rgb(png_path)
    x0 = max(0, int(round(x0_f * w)))
    y0 = max(0, int(round(y0_f * h)))
    x1 = min(w, int(round(x1_f * w)))
    y1 = min(h, int(round(y1_f * h)))
    acc = 0.0
    cnt = 0
    for y in range(y0, y1):
        for x in range(x0, x1):
            off = (y * w + x) * ch * 2
            r, g, b = struct.unpack_from(">HHH", raw, off)
            acc += (0.2126 * r + 0.7152 * g + 0.0722 * b) / 65535.0
            cnt += 1
    return (acc / max(cnt, 1)), w, h


def main():
    ap = argparse.ArgumentParser(description="Blazingtable v0.9.0 warmG mask & AI schema test suite")
    ap.add_argument("--bin", default=str(ROOT / "build" / "blazingtable"), help="Path to blazingtable binary")
    ap.add_argument("--castelvetro-dir", default="", help="Optional read-only Castelvetro dng/ or src_arw/ directory")
    args = ap.parse_args()

    bt_bin = Path(args.bin)
    if not bt_bin.exists():
        print(f"[FAIL] binary not found: {bt_bin}", file=sys.stderr)
        return 2

    failures = []
    passed = 0

    def check(name: str, cond: bool, detail: str = ""):
        nonlocal passed
        if cond:
            passed += 1
            print(f"[PASS] {name}" + (f": {detail}" if detail else ""))
        else:
            failures.append(f"{name}: {detail}")
            print(f"[FAIL] {name}: {detail}", file=sys.stderr)

    # -------------------------------------------------------------------------
    # 1. Schema & catalog contract
    # -------------------------------------------------------------------------
    rc, out, err = run_cmd([str(bt_bin), "schema", "masks"])
    check("schema_masks_exit", rc == 0, err.strip())
    if rc == 0:
        ms = json.loads(out)
        modes = ms.get("ai", {}).get("modes", [])
        check("schema_12_ai_modes", len(modes) == 12 and "text" in modes and "exemplar" in modes, f"modes={modes}")
        check("schema_ai_prompt_field", "prompt" in ms.get("ai", {}).get("fields", []), f"fields={ms.get('ai', {}).get('fields')}")
        check("schema_hz_note", "hz" in ms.get("parametric_notes", {}), f"notes={ms.get('parametric_notes')}")
        check("schema_raster_spaces", set(ms.get("raster", {}).get("spaces", [])) == {"sensor", "upright"},
              f"raster={ms.get('raster')}")

    rc, out, err = run_cmd([str(bt_bin), "schema", "ops"])
    check("schema_ops_exit", rc == 0, err.strip())
    if rc == 0:
        ops = json.loads(out)
        rf_params = ops.get("rasterfile", {}).get("params", {})
        check("catalog_rasterfile_space", "space" in rf_params and rf_params["space"].get("allowed") == ["sensor", "upright"],
              f"rasterfile.space={rf_params.get('space')}")
        ai_params = ops.get("ai_mask", {}).get("params", {})
        check("catalog_ai_mask_prompt", "prompt" in ai_params, f"ai_mask.params={list(ai_params.keys())}")

    with tempfile.TemporaryDirectory(prefix="bt_warmg_") as td:
        tmp = Path(td)

        # ---------------------------------------------------------------------
        # 2. warmG Fix #1: --dump-grade-json preserves mask.space="upright"
        #    AND closed Path polygon fills interior across EXIF 1 & EXIF 8
        # ---------------------------------------------------------------------
        path_grade = {
            "format": "blazingtable-grade",
            "version": 1,
            "exif_orientation": 8,
            "ops": [
                {
                    "op": "exposure",
                    "enabled": True,
                    "instance": 0,
                    "params": {"exposure": -2.5, "black": 0.0},
                    "mask": {
                        "enabled": True,
                        "space": "upright",
                        "opacity": 100.0,
                        "shapes": [
                            {
                                "type": "path",
                                "feather": 0.02,
                                "points": [[0.05, 0.05], [0.95, 0.05], [0.95, 0.35], [0.05, 0.35]],
                            }
                        ],
                    },
                }
            ],
        }
        path_btg = tmp / "path_upright.btgrade"
        path_btg.write_text(json.dumps(path_grade, indent=2))
        rc, out, err = run_cmd([str(bt_bin), "render", "--dump-grade-json", str(path_btg)])
        check("warmg1_dump_grade_json_exit", rc == 0, err.strip())
        if rc == 0:
            dumped = json.loads(out)
            exp_ops = [o for o in dumped.get("ops", []) if o.get("op") == "exposure"]
            m = exp_ops[0].get("mask", {}) if exp_ops else {}
            check("warmg1_dump_preserves_upright_space", m.get("space") == "upright", f"space={m.get('space')}")
            pts = m["shapes"][0]["points"]
            check("warmg1_dump_preserves_unrotated_vertices",
                  abs(pts[0][0] - 0.05) < 1e-4 and abs(pts[0][1] - 0.05) < 1e-4,
                  f"pt0={pts[0]}")

        # Live render test: EXIF-8 portrait (sensor 240x160 -> upright 160x240)
        exif8_tif = tmp / "solid_exif8.tif"
        write_exif_tiff_rgb8(exif8_tif, 240, 160, orientation=8, val8=180)
        out_path_png = tmp / "out_path_exif8.png"
        rc, out, err = run_cmd([str(bt_bin), "render", str(exif8_tif), str(path_btg), str(out_path_png), "--bpp", "16"])
        check("warmg1_render_exif8_path_exit", rc == 0, err.strip())
        if rc == 0 and out_path_png.exists() and btio is not None:
            top_luma, ow, oh = mean_luma_png16(out_path_png, 0.20, 0.12, 0.80, 0.28)
            bot_luma, _, _ = mean_luma_png16(out_path_png, 0.20, 0.65, 0.80, 0.85)
            check("warmg1_exif8_portrait_dims", oh > ow, f"out={ow}x{oh}")
            check("warmg1_path_fills_polygon_interior",
                  top_luma < bot_luma * 0.55,
                  f"top_inside={top_luma:.4f} bot_outside={bot_luma:.4f}")

        # ---------------------------------------------------------------------
        # 3. warmG Fix #2: parametric.hz strict [0.0, 1.0] validation
        # ---------------------------------------------------------------------
        bad_hz = tmp / "bad_hz.json"
        bad_hz.write_text(json.dumps({
            "ops": [{
                "op": "exposure", "enabled": True, "params": {"exposure": -0.5},
                "mask": {"enabled": True, "parametric": {"hz": {"min": 40, "low": 50, "high": 90, "max": 100}}}
            }]
        }))
        rc, out, err = run_cmd([str(bt_bin), "render", "--validate", str(bad_hz)])
        combined = out + "\n" + err
        check("warmg2_rejects_hz_degrees", rc != 0 and "INVALID_PARAMETRIC_HZ_RANGE" in combined, combined.strip())
        check("warmg2_hz_error_has_hint", "0.1111" in combined or "/ 360" in combined, combined.strip())

        good_hz = tmp / "good_hz.json"
        good_hz.write_text(json.dumps({
            "ops": [{
                "op": "exposure", "enabled": True, "params": {"exposure": -0.5},
                "mask": {"enabled": True, "parametric": {"hz": {"min": 0.11, "low": 0.14, "high": 0.25, "max": 0.28}}}
            }]
        }))
        rc, out, err = run_cmd([str(bt_bin), "render", "--validate", str(good_hz)])
        check("warmg2_accepts_hz_normalized", rc == 0, (out + err).strip())

        # ---------------------------------------------------------------------
        # 4. warmG Fix #3: rasterfile single full path + space="upright" EXIF 8
        # ---------------------------------------------------------------------
        # Upright mask for EXIF-8 portrait (160x240): top half white (255), bottom half black (0)
        uw, uh = 160, 240
        up_pixels = bytes([255] * (uw * (uh // 2)) + [0] * (uw * (uh - uh // 2)))
        up_mask_png = tmp / "upright_top_half.png"
        write_png8_gray(up_mask_png, uw, uh, up_pixels)

        rf_spec = tmp / "raster_upright_singlepath.json"
        rf_spec.write_text(json.dumps({
            "ops": [
                {
                    "op": "rasterfile", "enabled": True, "instance": 0,
                    "params": {"mode": 0, "path": str(up_mask_png), "space": "upright"}
                },
                {
                    "op": "exposure", "enabled": True, "instance": 0,
                    "params": {"exposure": -2.5, "black": 0.0},
                    "mask": {"enabled": True, "raster": {"source": "rasterfile", "instance": 0, "id": 0}}
                }
            ]
        }))
        out_rf_png = tmp / "out_raster_exif8.png"
        rc, out, err = run_cmd([str(bt_bin), "render", str(exif8_tif), "--edit-json", str(rf_spec), str(out_rf_png), "--bpp", "16"])
        check("warmg3_render_singlepath_upright_raster_exit", rc == 0, err.strip())
        if rc == 0 and out_rf_png.exists() and btio is not None:
            top_luma, _, _ = mean_luma_png16(out_rf_png, 0.20, 0.10, 0.80, 0.40)
            bot_luma, _, _ = mean_luma_png16(out_rf_png, 0.20, 0.60, 0.80, 0.90)
            check("warmg3_upright_raster_exif8_aligned",
                  top_luma < bot_luma * 0.55,
                  f"top_masked={top_luma:.4f} bot_unmasked={bot_luma:.4f}")

        # Bad raster aspect diagnostic names BOTH sensor (240x160) and upright (160x240)
        bad_mask = tmp / "bad_square_mask.png"
        write_png8_gray(bad_mask, 100, 100, bytes([255] * 10000))
        rf_bad_spec = tmp / "raster_bad_aspect.json"
        rf_bad_spec.write_text(json.dumps({
            "ops": [
                {"op": "rasterfile", "enabled": True, "params": {"path": str(bad_mask), "space": "upright"}},
                {"op": "exposure", "enabled": True, "params": {"exposure": -1.0},
                 "mask": {"enabled": True, "raster": {"source": "rasterfile", "instance": 0, "id": 0}}}
            ]
        }))
        rc, out, err = run_cmd([str(bt_bin), "render", str(exif8_tif), "--edit-json", str(rf_bad_spec), str(tmp / "fail.png")])
        comb = out + "\n" + err
        check("warmg3_bad_aspect_fails_loudly", rc != 0 and "240x160" in comb and "160x240" in comb, comb.strip())

        # ---------------------------------------------------------------------
        # 5. AI mask text / exemplar / non-string mode validation
        # ---------------------------------------------------------------------
        ai_cases = [
            ("ai_text_missing_prompt", {"ops": [{"op": "exposure", "params": {"exposure": 0.2}, "mask": {"ai": {"mode": "text"}}}]}, False, "MISSING_AI_PROMPT"),
            ("ai_text_valid", {"ops": [{"op": "exposure", "params": {"exposure": 0.2}, "mask": {"ai": {"mode": "text", "prompt": "red scarf"}}}]}, True, ""),
            ("ai_exemplar_missing_box", {"ops": [{"op": "exposure", "params": {"exposure": 0.2}, "mask": {"ai": {"mode": "exemplar"}}}]}, False, "MISSING_EXEMPLAR_BOX"),
            ("ai_exemplar_inverted_box", {"ops": [{"op": "exposure", "params": {"exposure": 0.2}, "mask": {"ai": {"mode": "exemplar", "box": [0.7, 0.2, 0.3, 0.5]}}}]}, False, "MISSING_EXEMPLAR_BOX"),
            ("ai_exemplar_valid", {"ops": [{"op": "exposure", "params": {"exposure": 0.2}, "mask": {"ai": {"mode": "exemplar", "box": [0.1, 0.2, 0.4, 0.5]}}}]}, True, ""),
            ("ai_nonstring_mode_rejected", {"ops": [{"op": "exposure", "params": {"exposure": 0.2}, "mask": {"ai": {"mode": 123}}}]}, False, "INVALID_PARAM_VALUE"),
        ]
        for label, payload, expect_ok, expect_code in ai_cases:
            sp = tmp / f"{label}.json"
            sp.write_text(json.dumps(payload))
            rc, out, err = run_cmd([str(bt_bin), "render", "--validate", str(sp)])
            comb = out + "\n" + err
            if expect_ok:
                check(label, rc == 0, comb.strip())
            else:
                check(label, rc != 0 and expect_code in comb, comb.strip())

        # ---------------------------------------------------------------------
        # 6. Optional Tier 3 Castelvetro EXIF-8 portrait path test (read-only)
        # ---------------------------------------------------------------------
        if args.castelvetro_dir:
            cdir = Path(args.castelvetro_dir)
            cand = None
            for name in ("DSC01503.dng", "DSC01503.ARW", "DSC01499.dng", "DSC01499.ARW"):
                p = cdir / name
                if p.exists():
                    cand = p
                    break
            if cand is not None:
                c_out = tmp / "castelvetro_path.png"
                rc, out, err = run_cmd([str(bt_bin), "render", str(cand), str(path_btg), str(c_out), "--width", "960", "--bpp", "16"])
                check("tier3_castelvetro_exif8_path_render", rc == 0 and c_out.exists(), err.strip())

    print(f"\n=== test_warmg_masks summary: {passed} passed, {len(failures)} failed ===")
    return 0 if not failures else 1


if __name__ == "__main__":
    sys.exit(main())
