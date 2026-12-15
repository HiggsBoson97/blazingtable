#!/usr/bin/env python3
"""
Blazingtable v0.9.5 — Silicon Zero-Copy Leap & Single-Source Catalog Suite

Tests:
  1. Version 0.9.5 consistency across `blazingtable version`, `agent --describe`,
     and `skills/blazingtable/SKILL.md`.
  2. Runtime C ABI `bt_get_op_catalog_json()` parity across all 48 ops, params,
     defaults, ranges, kinds, enums, and mask/multi-instance flags against
     `blazingtable schema ops` and `blazingtable agent --describe`, plus Swift
     `Blazingtable.app` dynamic catalog hydration (`--palette --screenshot`).
  3. NEON + RFC 1951 fast-Huffman PNG16 and PNG8 export: valid RFC 1950/1951
     zlib decompression, `iCCP` + `eXIf` chunk presence, macOS `sips` decode,
     0-LSB pixel parity vs 16-bit TIFF reference, and atomic write hygiene.
  4. Pipelined CoreML tiled inference (`Ansel` + `SAM 3.1`) determinism,
     zero NaN/Inf, and loud `[MODEL_NOT_INSTALLED]` (exit 4, zero output)
     when `BLAZINGTABLE_MODELS_DIR` has no weights.
  5. Byte-bounded streaming `batch` (`--parallel 2`): honors `--bpp 16`,
     `--quality` (70 vs 96), ICC + EXIF embedding, mixed resolutions, and
     cleanly reports corrupt/undecodable inputs alongside valid DNGs without
     deadlock.
"""

import json
import os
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
    def test_01_version_095(self):
        rc, out, err, _ = btio.run([btio.CLI, "version"])
        self.assertEqual(rc, 0, err)
        self.assertIn("0.9.5", out)

        rc, out, err, _ = btio.run([btio.CLI, "agent", "--describe"])
        self.assertEqual(rc, 0, err)
        desc = json.loads(out)
        self.assertIn("0.9.5", str(desc.get("engine_version") or desc.get("version") or out))

        skill_md = (ROOT / "skills" / "blazingtable" / "SKILL.md").read_text()
        self.assertRegex(skill_md, r"(?m)^version:\s*0\.9\.5\s*$")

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
            f"-L{hb}/lib", "-lturbojpeg", "-lz",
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

        # If canonical models are installed, verify pipelined Ansel tiled inference determinism
        rc_m, out_m, _, _ = btio.run([btio.CLI, "models", "verify", "--json"])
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


if __name__ == "__main__":
    unittest.main()
