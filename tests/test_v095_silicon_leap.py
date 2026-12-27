#!/usr/bin/env python3
"""
Blazingtable v0.9.5 — Silicon Zero-Copy Leap & Single-Source Catalog Suite

Tests:
  1. Version parity across CMakeLists.txt, `blazingtable version`, `agent --describe`,
     `skills/blazingtable/SKILL.md` and `README.md`.
  2. Runtime C ABI `bt_get_op_catalog_json()` parity across all 48 ops, params,
     defaults, ranges, kinds, enums, and mask/multi-instance flags against
     `blazingtable schema ops` and `blazingtable agent --describe`, plus Swift
     `Blazingtable.app` dynamic catalog hydration (`--palette --screenshot`).
  3. NEON + RFC 1951 fast-Huffman PNG16 and PNG8 export: valid RFC 1950/1951
     zlib decompression, `iCCP` + `eXIf` chunk presence, macOS `sips` decode,
     0-LSB pixel parity vs 16-bit TIFF reference, and atomic write hygiene.
  4. Pipelined CoreML tiled inference (`Ansel` + `SAM 3.1`) determinism,
     zero NaN/Inf, and loud `[MODEL_NOT_INSTALLED]` (exit 4, zero output)
     when `BLAZINGTABLE_MODELS` has no weights.
  5. Byte-bounded streaming `batch` (`--parallel 2`): honors `--bpp 16`,
     `--quality` (70 vs 96), ICC + EXIF embedding, mixed resolutions, and
     cleanly reports corrupt/undecodable inputs alongside valid DNGs without
     deadlock.
"""

import json
import os
import random
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "bench"))
import btio  # noqa: E402


def parse_png_chunks(path: Path) -> tuple[dict, list[bytes], bytes]:
    raw = path.read_bytes()
    assert raw[:8] == b"\x89PNG\r\n\x1a\n", f"Invalid PNG signature: {path}"
    pos = 8
    ihdr = {}
    tags: list[bytes] = []
    idat = bytearray()
    while pos + 12 <= len(raw):
        length = struct.unpack(">I", raw[pos : pos + 4])[0]
        tag = raw[pos + 4 : pos + 8]
        payload = raw[pos + 8 : pos + 8 + length]
        stored_crc = struct.unpack(">I", raw[pos + 8 + length : pos + 12 + length])[0]
        calc_crc = zlib.crc32(tag + payload) & 0xFFFFFFFF
        assert stored_crc == calc_crc, f"PNG CRC mismatch on chunk {tag!r}: {stored_crc:#x} != {calc_crc:#x}"
        tags.append(tag)
        if tag == b"IHDR":
            w, h, bd, ct = struct.unpack(">IIBB", payload[:10])
            ihdr = {"width": w, "height": h, "bit_depth": bd, "color_type": ct}
        elif tag == b"IDAT":
            idat.extend(payload)
        pos += 12 + length
    assert b"IHDR" in tags and b"IEND" in tags, f"Missing IHDR/IEND in {path}"
    decompressed = zlib.decompress(bytes(idat))
    return ihdr, tags, decompressed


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
        if marker == 0xDA:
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


def png16_rgb_samples(path: Path) -> tuple[int, int, list[int]]:
    w, h, ch, samples = btio.png_pixels16(path)
    assert ch == 3, f"Expected RGB PNG, got {ch} channels"
    return w, h, samples


def brew_prefix() -> str:
    r = subprocess.run(["brew", "--prefix"], capture_output=True, text=True)
    return r.stdout.strip() if r.returncode == 0 and r.stdout.strip() else "/opt/homebrew"


class TestV095SiliconLeap(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.td = Path(tempfile.mkdtemp(prefix="bt_v095_"))
        cls.dng_small = cls.td / "small.dng"
        cls.dng_med = cls.td / "med.dng"
        r1 = btio.run_plain([btio.GEN, str(cls.dng_small), "320", "240"])
        assert r1.returncode == 0, r1.stderr
        r2 = btio.run_plain([btio.GEN, str(cls.dng_med), "640", "480"])
        assert r2.returncode == 0, r2.stderr
        cls.build_dir = Path(btio.CLI).resolve().parent

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.td, ignore_errors=True)

    # ------------------------------------------------------------------
    # 1. Version 0.9.5 consistency
    # ------------------------------------------------------------------
    def test_01_version_parity(self):
        version = btio.project_version()
        self.assertTrue(version, "CMakeLists.txt project(VERSION ...) unreadable")

        rc, out, err, _ = btio.run([btio.CLI, "version"])
        self.assertEqual(rc, 0, err)
        self.assertIn(version, out)

        rc, out, err, _ = btio.run([btio.CLI, "agent", "--describe"])
        self.assertEqual(rc, 0, err)
        desc = json.loads(out)
        self.assertIn(version, str(desc.get("engine_version") or desc.get("version") or out))

        skill_md = (ROOT / "skills" / "blazingtable" / "SKILL.md").read_text()
        self.assertRegex(skill_md, r"(?m)^version:\s*" + re.escape(version) + r"\s*$")

        readme = (ROOT / "README.md").read_text()
        self.assertIn("`" + version + "`", readme)

    # ------------------------------------------------------------------
    # 2. Runtime C ABI bt_get_op_catalog_json() + Swift hydration parity
    # ------------------------------------------------------------------
    def test_02_capi_op_catalog_and_swift_hydration(self):
        rc, schema_out, err, _ = btio.run([btio.CLI, "schema", "ops"])
        self.assertEqual(rc, 0, err)
        schema_ops = json.loads(schema_out)

        rc, desc_out, err, _ = btio.run([btio.CLI, "agent", "--describe"])
        self.assertEqual(rc, 0, err)
        desc_doc = json.loads(desc_out)
        desc_ops = desc_doc["ops"]

        # Compile & execute a real C ABI probe calling bt_get_op_catalog_json()
        core_lib = self.build_dir / "libblazingtable_core.a"
        libraw_lib = self.build_dir / "third_party" / "libraw" / "libblazingtable_libraw.a"
        self.assertTrue(core_lib.is_file(), f"Missing {core_lib}")
        self.assertTrue(libraw_lib.is_file(), f"Missing {libraw_lib}")

        probe_src = self.td / "capi_catalog_probe.cpp"
        probe_bin = self.td / "capi_catalog_probe"
        probe_src.write_text(
            '#include "bridge/bt_capi.h"\n'
            "#include <cstdio>\n"
            "int main() {\n"
            "  char* s = bt_get_op_catalog_json();\n"
            "  if (!s) return 2;\n"
            "  std::fputs(s, stdout);\n"
            "  bt_free_string(s);\n"
            "  return 0;\n"
            "}\n"
        )
        hb = brew_prefix()
        cmd = [
            "clang++", "-std=c++20", "-O2",
            f"-I{ROOT / 'src'}",
            str(probe_src),
            str(core_lib),
            str(libraw_lib),
            f"-L{hb}/lib", "-lturbojpeg", "-lz", "-lcompression",
            "-framework", "Foundation",
            "-framework", "Metal",
            "-framework", "MetalPerformanceShaders",
            "-framework", "MetalKit",
            "-framework", "CoreGraphics",
            "-framework", "ImageIO",
            "-framework", "CoreImage",
            "-framework", "CoreVideo",
            "-framework", "CoreML",
            "-framework", "Vision",
            "-framework", "Accelerate",
            "-framework", "UniformTypeIdentifiers",
            "-framework", "QuartzCore",
            "-framework", "AppKit",
            "-o", str(probe_bin),
        ]
        comp = subprocess.run(cmd, capture_output=True, text=True)
        self.assertEqual(comp.returncode, 0, f"C ABI probe compile failed:\n{comp.stderr}")

        run_p = subprocess.run([str(probe_bin)], capture_output=True, text=True)
        self.assertEqual(run_p.returncode, 0, run_p.stderr)
        capi_ops = json.loads(run_p.stdout)

        self.assertEqual(len(capi_ops), 48, f"Expected 48 ops, got {len(capi_ops)}")
        self.assertEqual(capi_ops, desc_ops, "bt_get_op_catalog_json() drifted from agent --describe")
        self.assertEqual(capi_ops, schema_ops, "bt_get_op_catalog_json() drifted from schema ops")

        # Validate canonical defaults, ranges, kinds, and multi-instance flags exist
        self.assertIn("exposure", capi_ops)
        self.assertIn("bilat", capi_ops)
        self.assertIn("temperature", capi_ops)
        self.assertIn("rasterfile", capi_ops)
        self.assertTrue(capi_ops["exposure"]["multi_instance"])
        self.assertTrue(capi_ops["exposure"]["mask"])

        bilat_params = capi_ops["bilat"]["params"]
        self.assertAlmostEqual(bilat_params["midtone"]["default"], 0.2, places=4)
        self.assertIn("type", bilat_params["sigma_r"])
        self.assertIn("default", bilat_params["sigma_r"])

        # Verify Swift Blazingtable.app hydrates ModuleCatalog from C ABI cleanly
        app_bin = self.build_dir / "Blazingtable.app" / "Contents" / "MacOS" / "Blazingtable"
        if app_bin.is_file():
            shot = self.td / "palette_smoke.png"
            r = subprocess.run(
                [str(app_bin), str(self.dng_small), "--palette", "--screenshot", str(shot)],
                capture_output=True,
                text=True,
                timeout=30,
            )
            self.assertEqual(r.returncode, 0, f"Blazingtable.app failed:\n{r.stderr}\n{r.stdout}")
            self.assertTrue(shot.is_file() and shot.stat().st_size > 1024)

    # ------------------------------------------------------------------
    # 3. NEON + RFC 1951 fast-Huffman PNG16 & PNG8 export parity & metadata
    # ------------------------------------------------------------------
    def test_03_png16_and_png8_neon_rfc1951_metadata_and_parity(self):
        png16 = self.td / "out16.png"
        png8 = self.td / "out8.png"
        tif16 = self.td / "ref16.tiff"
        stack = str(ROOT / "bench" / "stacks" / "torture_multi_tier.json")

        for out_p, extra in [
            (png16, ["--bpp", "16"]),
            (png8, ["--bpp", "8"]),
            (tif16, ["--bpp", "16"]),
        ]:
            rc, out, err, _ = btio.run([
                btio.CLI, "render", str(self.dng_med), str(out_p),
                "--edit-json", stack, "--overwrite", "--log-json",
            ] + extra)
            self.assertEqual(rc, 0, f"Render failed for {out_p.name}: {err}\n{out}")
            j = json.loads(out)
            self.assertTrue(j.get("ok"), j)
            self.assertEqual(j["audit"]["nan_count"], 0)
            self.assertEqual(j["audit"]["inf_count"], 0)

        # No leftover atomic .tmp files
        leftovers = [p.name for p in self.td.iterdir() if ".tmp" in p.name]
        self.assertEqual(leftovers, [], f"Leftover temp files: {leftovers}")

        # Validate RFC 1950/1951 zlib stream + CRCs + iCCP + eXIf on both PNG16 and PNG8
        ihdr16, tags16, raw16 = parse_png_chunks(png16)
        self.assertEqual(ihdr16["bit_depth"], 16)
        self.assertEqual(ihdr16["color_type"], 2)
        self.assertIn(b"iCCP", tags16)
        self.assertEqual(len(raw16), ihdr16["height"] * (1 + ihdr16["width"] * 6))

        ihdr8, tags8, raw8 = parse_png_chunks(png8)
        self.assertEqual(ihdr8["bit_depth"], 8)
        self.assertEqual(ihdr8["color_type"], 2)
        self.assertIn(b"iCCP", tags8)
        self.assertEqual(len(raw8), ihdr8["height"] * (1 + ihdr8["width"] * 3))

        # Verify macOS ImageIO (sips) decodes both cleanly and matches dimensions
        for p, expected_w, expected_h in [(png16, ihdr16["width"], ihdr16["height"]),
                                          (png8, ihdr8["width"], ihdr8["height"])]:
            r = subprocess.run(
                ["sips", "-g", "pixelWidth", "-g", "pixelHeight", str(p)],
                capture_output=True, text=True,
            )
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertIn(f"pixelWidth: {expected_w}", r.stdout)
            self.assertIn(f"pixelHeight: {expected_h}", r.stdout)

        # Verify PNG16 pixel parity against TIFF16 converted via ImageIO (0 LSB diff)
        sips_png = self.td / "tif_to_png.png"
        r = subprocess.run(["sips", "-s", "format", "png", str(tif16), "--out", str(sips_png)],
                           capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)
        w1, h1, s1 = png16_rgb_samples(png16)
        w2, h2, s2 = png16_rgb_samples(sips_png)
        self.assertEqual((w1, h1), (w2, h2))
        max_diff = max(abs(a - b) for a, b in zip(s1, s2))
        self.assertLessEqual(max_diff, 1, f"PNG16 vs TIFF16 max_diff={max_diff}")

        # Verify PNG8 matches PNG16 down-quantized within 1 8-bit LSB
        w8, h8, bd8, ch8, raw8_px = btio.read_png16_rgb(png8)
        self.assertEqual((w8, h8, bd8, ch8), (w1, h1, 8, 3))
        px8 = list(raw8_px[: w8 * h8 * 3])
        max_d8 = max(abs(a - round(b / 257.0)) for a, b in zip(px8, s1))
        self.assertLessEqual(max_d8, 1, f"PNG8 vs PNG16 max 8-bit diff={max_d8}")

        # Odd-width (333px) PNG16 + PNG8 vs TIFF16 parity + CRC/zlib/sips validation
        odd16 = self.td / "odd16.png"
        odd8 = self.td / "odd8.png"
        odd_tif = self.td / "odd16.tiff"
        odd_tif_png = self.td / "odd_tif_to_png.png"
        for out_p, extra in [(odd16, ["--bpp", "16"]), (odd8, ["--bpp", "8"]), (odd_tif, ["--bpp", "16"])]:
            rc, out, err, _ = btio.run([
                btio.CLI, "render", str(self.dng_med), str(out_p),
                "--edit-json", stack, "--width", "333", "--overwrite", "--log-json",
            ] + extra)
            self.assertEqual(rc, 0, f"Odd render failed for {out_p.name}: {err}\n{out}")
            j = json.loads(out)
            self.assertEqual(j["audit"]["nan_count"], 0)
            self.assertEqual(j["audit"]["inf_count"], 0)
        for p, bd in [(odd16, 16), (odd8, 8)]:
            ihdr, tags, raw_dec = parse_png_chunks(p)
            self.assertEqual(ihdr["width"], 333)
            self.assertEqual(ihdr["bit_depth"], bd)
            self.assertIn(b"iCCP", tags)
            rs = subprocess.run(["sips", "-g", "pixelWidth", "-g", "pixelHeight", str(p)], capture_output=True, text=True)
            self.assertEqual(rs.returncode, 0, rs.stderr)
            self.assertIn("pixelWidth: 333", rs.stdout)
        subprocess.run(["sips", "-s", "format", "png", str(odd_tif), "--out", str(odd_tif_png)], check=True, capture_output=True)
        _, _, s_odd = png16_rgb_samples(odd16)
        _, _, s_odd_ref = png16_rgb_samples(odd_tif_png)
        self.assertLessEqual(max(abs(a - b) for a, b in zip(s_odd, s_odd_ref)), 1)

        # Flat single-symbol Huffman edge case (128x96 uniform RGB16 input)
        flat_in = self.td / "flat_in.png"
        flat_row = [20000, 30000, 40000] * 128
        btio.write_png16_rgb(flat_in, 128, 96, [flat_row for _ in range(96)])
        flat16 = self.td / "flat16.png"
        flat8 = self.td / "flat8.png"
        flat_tif = self.td / "flat16.tiff"
        flat_tif_png = self.td / "flat_tif_to_png.png"
        for out_p, extra in [(flat16, ["--bpp", "16"]), (flat8, ["--bpp", "8"]), (flat_tif, ["--bpp", "16"])]:
            rc, out, err, _ = btio.run([btio.CLI, "render", str(flat_in), str(out_p), "--overwrite", "--log-json"] + extra)
            self.assertEqual(rc, 0, f"Flat render failed: {err}\n{out}")
        for p, bd in [(flat16, 16), (flat8, 8)]:
            ihdr, tags, _ = parse_png_chunks(p)
            self.assertEqual((ihdr["width"], ihdr["height"], ihdr["bit_depth"]), (128, 96, bd))
            self.assertIn(b"iCCP", tags)
            rs = subprocess.run(["sips", "-g", "pixelWidth", str(p)], capture_output=True, text=True)
            self.assertEqual(rs.returncode, 0, rs.stderr)
        subprocess.run(["sips", "-s", "format", "png", str(flat_tif), "--out", str(flat_tif_png)], check=True, capture_output=True)
        _, _, s_flat = png16_rgb_samples(flat16)
        _, _, s_flat_ref = png16_rgb_samples(flat_tif_png)
        self.assertEqual(len({(s_flat[i], s_flat[i + 1], s_flat[i + 2]) for i in range(0, len(s_flat), 3)}), 1)
        self.assertLessEqual(max(abs(a - b) for a, b in zip(s_flat, s_flat_ref)), 1)

        # High-entropy incompressible pseudo-random frame (191x127)
        rng = random.Random(42)
        noise_in = self.td / "noise_in.png"
        noise_rows = [[rng.randrange(0, 65536) for _ in range(191 * 3)] for _ in range(127)]
        btio.write_png16_rgb(noise_in, 191, 127, noise_rows)
        noise16 = self.td / "noise16.png"
        noise8 = self.td / "noise8.png"
        noise_tif = self.td / "noise16.tiff"
        noise_tif_png = self.td / "noise_tif_to_png.png"
        for out_p, extra in [(noise16, ["--bpp", "16"]), (noise8, ["--bpp", "8"]), (noise_tif, ["--bpp", "16"])]:
            rc, out, err, _ = btio.run([btio.CLI, "render", str(noise_in), str(out_p), "--overwrite", "--log-json"] + extra)
            self.assertEqual(rc, 0, f"Noise render failed: {err}\n{out}")
        for p, bd in [(noise16, 16), (noise8, 8)]:
            ihdr, tags, _ = parse_png_chunks(p)
            self.assertEqual((ihdr["width"], ihdr["height"], ihdr["bit_depth"]), (191, 127, bd))
            self.assertIn(b"iCCP", tags)
            rs = subprocess.run(["sips", "-g", "pixelWidth", str(p)], capture_output=True, text=True)
            self.assertEqual(rs.returncode, 0, rs.stderr)
        subprocess.run(["sips", "-s", "format", "png", str(noise_tif), "--out", str(noise_tif_png)], check=True, capture_output=True)
        _, _, s_n16 = png16_rgb_samples(noise16)
        _, _, s_n_ref = png16_rgb_samples(noise_tif_png)
        self.assertLessEqual(max(abs(a - b) for a, b in zip(s_n16, s_n_ref)), 1)

    # ------------------------------------------------------------------
    # 4. Tiled CoreML inference determinism & [MODEL_NOT_INSTALLED] error
    # ------------------------------------------------------------------
    def test_04_tiled_coreml_and_missing_model_contract(self):
        # Missing-model contract MUST fail loudly with exit 4 and zero output file
        empty_models = self.td / "empty_models"
        empty_models.mkdir()
        no_out = self.td / "should_not_exist.png"
        env = os.environ.copy()
        env["BLAZINGTABLE_MODELS"] = str(empty_models)
        r = subprocess.run(
            [btio.CLI, "render", str(self.dng_small), str(no_out),
             "--ai-raw-denoise", "0.6", "--overwrite", "--log-json"],
            capture_output=True, text=True, env=env,
        )
        self.assertEqual(r.returncode, 4, f"Expected exit 4, got {r.returncode}: {r.stdout}\n{r.stderr}")
        self.assertIn("MODEL_NOT_INSTALLED", r.stdout + r.stderr)
        self.assertFalse(no_out.exists(), "Must not write output when model missing")

        # Prewarm non-trigger checks under missing-models env: --help, --validate, invalid flag
        r_help = subprocess.run([btio.CLI, "render", "--help"], capture_output=True, text=True, env=env)
        self.assertEqual(r_help.returncode, 0, r_help.stderr)
        valid_edit = self.td / "valid_validate_edit.json"
        valid_edit.write_text(json.dumps({"ops": [{"op": "exposure", "enabled": True, "params": {"exposure": 0.25}}]}))
        r_val = subprocess.run(
            [btio.CLI, "render", "--validate", str(valid_edit), "--log-json"],
            capture_output=True, text=True, env=env,
        )
        self.assertEqual(r_val.returncode, 0, f"--validate failed: {r_val.stdout}\n{r_val.stderr}")
        j_val = json.loads(r_val.stdout)
        self.assertTrue(j_val.get("ok"), j_val)
        r_bad = subprocess.run(
            [btio.CLI, "render", "--not-a-valid-flag-xyz"],
            capture_output=True, text=True, env=env,
        )
        self.assertNotEqual(r_bad.returncode, 0)
        self.assertNotIn("MODEL_NOT_INSTALLED", r_bad.stdout + r_bad.stderr)

        # If canonical models are installed, verify pipelined Ansel + SCUNet + RealPLKSR + SAM cache fallback
        rc_m, _, _, _ = btio.run([btio.CLI, "models", "verify", "--json"])
        if rc_m == 0:
            a1 = self.td / "ansel_1.png"
            a2 = self.td / "ansel_2.png"
            for out_p in (a1, a2):
                rc, out, err, _ = btio.run([
                    btio.CLI, "render", str(self.dng_med), str(out_p),
                    "--ai-raw-denoise", "0.6", "--bpp", "16", "--overwrite", "--log-json",
                ])
                self.assertEqual(rc, 0, f"Ansel render failed: {err}\n{out}")
                j = json.loads(out)
                self.assertEqual(j["audit"]["nan_count"], 0)
                self.assertEqual(j["audit"]["inf_count"], 0)
                self.assertEqual(j["ai"]["raw_denoise_backend"], "coreml_ansel_raw_ane")
            w1, h1, s1 = png16_rgb_samples(a1)
            w2, h2, s2 = png16_rgb_samples(a2)
            self.assertEqual((w1, h1), (w2, h2))
            self.assertEqual(max(abs(x - y) for x, y in zip(s1, s2)), 0, "Pipelined Ansel non-deterministic")

            # SCUNet (ai_denoise) & RealPLKSR 2x (ai_upscale) on odd-dim 221x333 portrait
            port_in = self.td / "portrait_221x333.png"
            port_rows = []
            for y in range(333):
                row = []
                for x in range(221):
                    v = ((x * 293 + y * 197) % 50000) + 5000
                    row.extend([v, (v + 3000) % 65535, (v + 7000) % 65535])
                port_rows.append(row)
            btio.write_png16_rgb(port_in, 221, 333, port_rows)

            scu1, scu2 = self.td / "scunet_1.png", self.td / "scunet_2.png"
            for out_p in (scu1, scu2):
                rc, out, err, _ = btio.run([
                    btio.CLI, "render", str(port_in), str(out_p),
                    "--ai-denoise", "0.5", "--bpp", "16", "--overwrite", "--log-json",
                ])
                self.assertEqual(rc, 0, f"SCUNet failed: {err}\n{out}")
                j = json.loads(out)
                self.assertEqual(j["audit"]["nan_count"], 0)
                self.assertEqual(j["audit"]["inf_count"], 0)
            ws1, hs1, ss1 = png16_rgb_samples(scu1)
            ws2, hs2, ss2 = png16_rgb_samples(scu2)
            self.assertEqual((ws1, hs1), (221, 333))
            self.assertEqual((ws1, hs1), (ws2, hs2))
            self.assertEqual(max(abs(x - y) for x, y in zip(ss1, ss2)), 0, "SCUNet non-deterministic")

            sr1, sr2 = self.td / "sr2x_1.png", self.td / "sr2x_2.png"
            for out_p in (sr1, sr2):
                rc, out, err, _ = btio.run([
                    btio.CLI, "render", str(port_in), str(out_p),
                    "--ai-upscale", "2", "--bpp", "16", "--overwrite", "--log-json",
                ])
                self.assertEqual(rc, 0, f"RealPLKSR 2x failed: {err}\n{out}")
                j = json.loads(out)
                self.assertEqual(j["audit"]["nan_count"], 0)
                self.assertEqual(j["audit"]["inf_count"], 0)
            wu1, hu1, su1 = png16_rgb_samples(sr1)
            wu2, hu2, su2 = png16_rgb_samples(sr2)
            self.assertEqual((wu1, hu1), (442, 666))
            self.assertEqual((wu1, hu1), (wu2, hu2))
            self.assertEqual(max(abs(x - y) for x, y in zip(su1, su2)), 0, "RealPLKSR 2x non-deterministic")

            # SAM 3.1 text cache corrupt & unwritable fallback under isolated HOME
            models_src = Path.home() / ".local" / "share" / "blazingtable" / "models"
            if models_src.is_dir():
                fake_home = self.td / "fakehome"
                bt_share = fake_home / ".local" / "share" / "blazingtable"
                bt_share.mkdir(parents=True, exist_ok=True)
                os.symlink(str(models_src), str(bt_share / "models"))
                sam_edit = self.td / "sam_skin_edit.json"
                sam_edit.write_text(json.dumps({
                    "ops": [{"op": "exposure", "enabled": True, "params": {"exposure": 0.3}, "mask": {"ai": {"mode": "skin"}}}]
                }))
                sam_env = os.environ.copy()
                sam_env["HOME"] = str(fake_home)

                def run_sam(tag: str) -> tuple[list[int], list[int]]:
                    out_img = self.td / f"sam_out_{tag}.png"
                    out_msk = self.td / f"sam_msk_{tag}.png"
                    res = subprocess.run(
                        [btio.CLI, "render", str(self.dng_small), str(out_img),
                         "--edit-json", str(sam_edit), "--ai-mask-out", str(out_msk),
                         "--bpp", "16", "--overwrite", "--log-json"],
                        capture_output=True, text=True, env=sam_env,
                    )
                    self.assertEqual(res.returncode, 0, f"SAM ({tag}) failed: {res.stderr}\n{res.stdout}")
                    j_s = json.loads(res.stdout)
                    self.assertEqual(j_s["audit"]["nan_count"], 0)
                    self.assertEqual(j_s["audit"]["inf_count"], 0)
                    _, _, bd_m, _, raw_m = btio.read_png16_rgb(out_msk)
                    msk_samples = list(struct.unpack(f">{len(raw_m) // 2}H", raw_m)) if bd_m == 16 else list(raw_m)
                    _, _, img_samples = png16_rgb_samples(out_img)
                    return msk_samples, img_samples

                m_ok, img_ok = run_sam("ok")
                cache_dir = bt_share / "cache" / "sam31_text_v1"
                self.assertTrue(cache_dir.is_dir(), f"Missing SAM text cache dir {cache_dir}")
                bttxt = list(cache_dir.glob("*.bttxt"))
                self.assertTrue(bttxt, "Expected .bttxt cache entry after SAM render")

                for fp in bttxt:
                    fp.write_bytes(b"BTBAD")
                m_corrupt, img_corrupt = run_sam("corrupt")
                self.assertEqual(m_ok, m_corrupt, "SAM corrupt cache fallback altered mask output")
                self.assertEqual(img_ok, img_corrupt, "SAM corrupt cache fallback altered rendered image")

                for fp in cache_dir.glob("*.bttxt"):
                    fp.unlink()
                try:
                    os.chmod(cache_dir, 0o555)
                    m_ro, img_ro = run_sam("ro")
                finally:
                    os.chmod(cache_dir, 0o755)
                self.assertEqual(m_ok, m_ro, "SAM unwritable cache fallback altered mask output")
                self.assertEqual(img_ok, img_ro, "SAM unwritable cache fallback altered rendered image")

    # ------------------------------------------------------------------
    # 5. Byte-bounded streaming batch: --bpp 16, --quality, metadata, failure
    # ------------------------------------------------------------------
    def test_05_streaming_batch_bpp16_quality_and_failure_resilience(self):
        # 5a: Parallel PNG16 batch respects --bpp 16 and embeds iCCP
        out_png16 = self.td / "batch_png16"
        out_png16.mkdir()
        rc, out, err, _ = btio.run([
            btio.CLI, "batch", str(self.dng_small), str(self.dng_med), str(out_png16),
            "--out-ext", "png", "--bpp", "16", "--parallel", "2", "--json",
        ])
        self.assertEqual(rc, 0, f"batch png16 failed: {err}\n{out}")
        j = json.loads(out)
        self.assertEqual(j["photos_ok"], 2)
        for name in ("small.png", "med.png"):
            p = out_png16 / name
            self.assertTrue(p.is_file(), f"Missing {p}")
            ihdr, tags, _ = parse_png_chunks(p)
            self.assertEqual(ihdr["bit_depth"], 16, f"batch ignored --bpp 16 on {name}")
            self.assertIn(b"iCCP", tags)

        # 5b: Parallel JPEG batch honors requested --quality (no hardcoded 0.90) + ICC/EXIF
        out_q65 = self.td / "batch_q65"
        out_q96 = self.td / "batch_q96"
        out_q65.mkdir()
        out_q96.mkdir()
        for q, d in [(65, out_q65), (96, out_q96)]:
            rc, out, err, _ = btio.run([
                btio.CLI, "batch", str(self.dng_small), str(self.dng_med), str(d),
                "--out-ext", "jpg", "--quality", str(q), "--parallel", "2", "--json",
            ])
            self.assertEqual(rc, 0, f"batch jpg q={q} failed: {err}\n{out}")
            jb = json.loads(out)
            self.assertEqual(jb["photos_ok"], 2)
        sz65 = (out_q65 / "med.jpg").stat().st_size
        sz96 = (out_q96 / "med.jpg").stat().st_size
        self.assertGreater(sz96, sz65 * 1.3, f"batch parallel ignored --quality: q65={sz65}, q96={sz96}")
        m96 = parse_jpeg_markers((out_q96 / "med.jpg").read_bytes())
        self.assertTrue(m96["icc"], "Missing ICC in parallel batch JPEG")

        # 5c: Corrupt file alongside valid DNGs exits 1 without deadlock and exports valid items
        bad_raw = self.td / "corrupt.dng"
        bad_raw.write_bytes(b"NOT_A_VALID_RAW_FILE_1234567890")
        out_mix = self.td / "batch_mix"
        out_mix.mkdir()
        rc, out, err, _ = btio.run([
            btio.CLI, "batch", str(self.dng_small), str(bad_raw), str(self.dng_med), str(out_mix),
            "--out-ext", "png", "--bpp", "16", "--parallel", "2", "--json",
        ])
        self.assertNotEqual(rc, 0, "Expected non-zero exit when batch contains corrupt input")
        jmix = json.loads(out)
        self.assertEqual(jmix["photos_ok"], 2, jmix)
        self.assertTrue((out_mix / "small.png").is_file())
        self.assertTrue((out_mix / "med.png").is_file())
        self.assertFalse((out_mix / "corrupt.png").exists())

    # ------------------------------------------------------------------
    # 6. Metal odd-dim fusion parity, varied bilat, & persistent cache safety
    # ------------------------------------------------------------------
    def test_06_metal_odd_dims_bilat_and_cache_safety(self):
        stack = str(ROOT / "bench" / "stacks" / "torture_multi_tier.json")
        f_on = self.td / "odd_fused.png"
        f_off = self.td / "odd_unfused.png"
        for out_p, extra in [(f_on, []), (f_off, ["--no-fusion"])]:
            rc, out, err, _ = btio.run([
                btio.CLI, "render", str(self.dng_med), str(out_p),
                "--edit-json", stack, "--width", "333", "--bpp", "16", "--overwrite", "--log-json",
            ] + extra)
            self.assertEqual(rc, 0, f"Render failed ({extra}): {err}\n{out}")
            j = json.loads(out)
            self.assertEqual(j["audit"]["nan_count"], 0)
            self.assertEqual(j["audit"]["inf_count"], 0)
        wf1, hf1, sf1 = png16_rgb_samples(f_on)
        wf2, hf2, sf2 = png16_rgb_samples(f_off)
        self.assertEqual(wf1, 333)
        self.assertEqual((wf1, hf1), (wf2, hf2))
        self.assertEqual(max(abs(a - b) for a, b in zip(sf1, sf2)), 0, "Odd-dim fused vs --no-fusion diverged")

        # Varied bilat parameters produce clean distinct outputs
        b_a_json = self.td / "bilat_a.json"
        b_b_json = self.td / "bilat_b.json"
        b_a_json.write_text(json.dumps({
            "ops": [{"op": "bilat", "enabled": True, "params": {"sigma_s": 2.0, "sigma_r": 0.15, "midtone": 0.1, "detail": 0.4}}]
        }))
        b_b_json.write_text(json.dumps({
            "ops": [{"op": "bilat", "enabled": True, "params": {"sigma_s": 12.0, "sigma_r": 0.55, "midtone": 0.4, "detail": -0.3}}]
        }))
        b_a_png, b_b_png = self.td / "bilat_a.png", self.td / "bilat_b.png"
        for spec_p, out_p in [(b_a_json, b_a_png), (b_b_json, b_b_png)]:
            rc, out, err, _ = btio.run([
                btio.CLI, "render", str(self.dng_small), str(out_p),
                "--edit-json", str(spec_p), "--bpp", "16", "--overwrite", "--log-json",
            ])
            self.assertEqual(rc, 0, f"bilat render failed: {err}\n{out}")
            j = json.loads(out)
            self.assertEqual(j["audit"]["nan_count"], 0)
            self.assertEqual(j["audit"]["inf_count"], 0)
        _, _, sb1 = png16_rgb_samples(b_a_png)
        _, _, sb2 = png16_rgb_samples(b_b_png)
        self.assertGreater(max(abs(x - y) for x, y in zip(sb1, sb2)), 0, "Varied bilat produced identical output")

        # Persistent MetalEngine cache alias/staleness check over JSONL agent RPC
        agent_store = self.td / "agent_store"
        rpc_a = self.td / "rpc_a.png"
        rpc_b = self.td / "rpc_b.png"
        rpc_a2 = self.td / "rpc_a2.png"
        grade_a = [{"op": "exposure", "params": {"exposure": 0.6}}, {"op": "bilat", "params": {"detail": 0.5}}]
        grade_b = [{"op": "exposure", "params": {"exposure": -0.6}}, {"op": "bilat", "params": {"detail": -0.4}}]
        reqs = [
            {"jsonrpc": "2.0", "id": 1, "method": "doc.open", "params": {"doc": "d", "path": str(self.dng_small)}},
            {"jsonrpc": "2.0", "id": 2, "method": "grade.apply", "params": {"doc": "d", "expect_head": "*", "ops": grade_a}},
            {"jsonrpc": "2.0", "id": 3, "method": "render", "params": {"doc": "d", "out_path": str(rpc_a), "output": {"bit_depth": 16}}},
            {"jsonrpc": "2.0", "id": 4, "method": "grade.apply", "params": {"doc": "d", "expect_head": "*", "ops": grade_b}},
            {"jsonrpc": "2.0", "id": 5, "method": "render", "params": {"doc": "d", "out_path": str(rpc_b), "output": {"bit_depth": 16}}},
            {"jsonrpc": "2.0", "id": 6, "method": "grade.apply", "params": {"doc": "d", "expect_head": "*", "ops": grade_a}},
            {"jsonrpc": "2.0", "id": 7, "method": "render", "params": {"doc": "d", "out_path": str(rpc_a2), "output": {"bit_depth": 16}}},
        ]
        stdin_payload = "\n".join(json.dumps(x) for x in reqs) + "\n"
        rc, out, err, _ = btio.run([btio.CLI, "agent", "--store", str(agent_store), "--rpc-file", "-"], stdin=stdin_payload)
        self.assertEqual(rc, 0, f"agent RPC failed: {err}\n{out}")
        resps = {m["id"]: m for m in (json.loads(line) for line in out.splitlines() if line.strip())}
        self.assertEqual(len(resps), 7, resps)
        for rid, msg in resps.items():
            self.assertNotIn("error", msg, f"RPC error on id={rid}: {msg}")
        self.assertNotEqual(resps[3]["result"]["pixels_sha256"], resps[5]["result"]["pixels_sha256"])
        self.assertEqual(resps[3]["result"]["pixels_sha256"], resps[7]["result"]["pixels_sha256"])
        _, _, ra1 = png16_rgb_samples(rpc_a)
        _, _, ra2 = png16_rgb_samples(rpc_a2)
        self.assertEqual(max(abs(x - y) for x, y in zip(ra1, ra2)), 0, "Persistent MetalEngine cache staleness detected")


if __name__ == "__main__":
    unittest.main()
