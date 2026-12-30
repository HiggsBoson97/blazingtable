#!/usr/bin/env python3
"""P28-B2 — portable RAW decode, raster mask, PNG16/JPEG export and Linux I/O stubs.

Compiles ONE portable C++20 probe straight against the five Linux translation units
(raw_loader_linux.cpp, raster_mask_loader_linux.cpp, scene_intel_linux.cpp,
media_export_linux.cpp, icc_softproof_linux.cpp) plus the vendored static LibRaw 0.23+,
platform_compat.cpp, dng_color.cpp, camera_profiles.cpp, cull_policy.cpp and
sidecar_mode.cpp — no Apple framework, no core archive — and drives it live:

  * a synthetic 14-bit RGGB Bayer DNG written by this test decodes through vendored
    LibRaw (camera identity, CFA phase, black/white, WB, DNG colour matrix) and the host
    sensor buffer is released by free_loaded_raw_host;
  * 8-bit and 16-bit gray PNG masks and a PFM mask decode to the exact float samples, and
    an upright mask rotates into sensor layout for EXIF 1/3/6/8;
  * PNG8, PNG16 (with ExportMetadata -> iCCP + eXIf) and JPEG (APP1 EXIF + APP2 ICC) export
    from a synthetic pixel buffer, and the PNG bytes are decoded back here with zlib to
    prove every sample round-trips exactly;
  * TIFF16, HEIF_HW, the ISO 21496-1 gain map, PQ10 and an unbacked CustomICC space fail
    loud with a typed message instead of writing a look-alike container;
  * icc_softproof resolves canonical targets, returns the identity grid and refuses the
    ColorSync-only LUT build with an explicit error;
  * cull telemetry on the exported JPEG reports the honest Linux sentinels for every
    Vision-only field and a real measured focus / histogram / dHash / score;
  * ldd / otool on the probe binary shows zero forbidden libraries.

The offline path runs the whole probe on the host (macOS regression + portable C++20
proof). `--live-linux` syncs a minimal snapshot to a Linux host, compiles and runs the
same probe there and checks the Linux link surface with ldd.
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
OUT_DIR = Path(tempfile.gettempdir()) / "bt_p28b_b2_portable_io"
PASS, FAIL = 0, 0

LOCAL_PATHS = ("/" + "Users/", "/" + "Volumes/")
BANNED_MODELS = ("depth anything", "depth_anything", "lfm3-1.7b", "clip-vit", "openai/clip")
APPLE_HEADERS = ("Foundation", "Metal", "CoreGraphics", "CoreImage", "ImageIO", "Vision",
                 "Accelerate", "UniformTypeIdentifiers", "CoreML", "CoreVideo", "simd/")
FORBIDDEN_LIBS = ("libgtk", "libgdk", "libcairo", "libpango", "libglib", "libX11", "libGL",
                  "libOpenGL", "libOpenCL", "libonnx", "liblensfun", "libgphoto",
                  "libflickcurl", "libcolord", "libraw.so", "liblcms", "libpng")

LINUX_TUS = ("src/core/raw_loader_linux.cpp",
             "src/core/raster_mask_loader_linux.cpp",
             "src/core/scene_intel_linux.cpp",
             "src/silicon/media_export_linux.cpp",
             "src/silicon/icc_softproof_linux.cpp")
MAC_TUS = ("src/core/raw_loader.mm",
           "src/core/raster_mask_loader.mm",
           "src/core/scene_intel.mm",
           "src/silicon/media_export.mm",
           "src/silicon/icc_softproof.mm")
PROBE_DEPS = ("src/platform/platform_compat.cpp",
              "src/core/dng_color.cpp",
              "src/core/camera_profiles.cpp",
              "src/core/cull_policy.cpp",
              "src/core/sidecar_mode.cpp")

DNG_W, DNG_H = 64, 48
EXP_W, EXP_H = 8, 4


def check(name: str, ok: bool, detail: str = "") -> None:
    global PASS, FAIL
    if ok:
        PASS += 1
        print(f"[PASS] {name}", flush=True)
    else:
        FAIL += 1
        print(f"[FAIL] {name}" + (f": {detail}" if detail else ""), flush=True)


def read(rel: str) -> str:
    return (ROOT / rel).read_text(encoding="utf-8")

PROBE_SRC = r'''
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "core/raw_loader.h"
#include "core/raster_mask_loader.h"
#include "core/scene_intel.h"
#include "silicon/icc_softproof.h"
#include "silicon/media_export.h"

namespace {

std::string q(const std::string& s) {
  std::string out = "\"";
  for (unsigned char c : s) {
    if (c == '"' || c == '\\') {
      out.push_back('\\');
      out.push_back(char(c));
    } else if (c < 0x20) {
      char buf[8];
      std::snprintf(buf, sizeof(buf), "\\u%04x", unsigned(c));
      out += buf;
    } else {
      out.push_back(char(c));
    }
  }
  out.push_back('"');
  return out;
}

const char* flag(bool v) { return v ? "true" : "false"; }

std::string num(double v) {
  char buf[64];
  std::snprintf(buf, sizeof(buf), "%.6f", v);
  return buf;
}

std::string hex_of(const std::vector<uint8_t>& b) {
  static const char* kHex = "0123456789abcdef";
  std::string out;
  out.reserve(b.size() * 2);
  for (uint8_t v : b) {
    out.push_back(kHex[v >> 4]);
    out.push_back(kHex[v & 0x0F]);
  }
  return out;
}

std::string list_of(const std::vector<int>& v) {
  std::string out = "[";
  for (size_t i = 0; i < v.size(); ++i) {
    if (i) out += ",";
    out += std::to_string(v[i]);
  }
  out += "]";
  return out;
}

}  // namespace

int main(int argc, char** argv) {
  using namespace bt;
  const std::string dng = argc > 1 ? argv[1] : "";
  const std::string dir = argc > 2 ? argv[2] : ".";
  std::string out = "{";

  {
    LoadedRaw raw;
    std::string err;
    const bool ok = load_raw_host(dng, raw, err);
    out += "\"raw_ok\":" + std::string(flag(ok));
    out += ",\"raw_err\":" + q(err);
    out += ",\"raw_w\":" + std::to_string(raw.info.raw_width);
    out += ",\"raw_h\":" + std::to_string(raw.info.raw_height);
    out += ",\"active_w\":" + std::to_string(raw.info.width);
    out += ",\"active_h\":" + std::to_string(raw.info.height);
    out += ",\"cfa\":" + std::to_string(int(raw.info.cfa));
    out += ",\"make\":" + q(raw.info.make);
    out += ",\"model\":" + q(raw.info.model);
    out += ",\"backend\":" + q(raw.info.decoder_backend);
    out += ",\"diag_backend\":" + q(raw_backend_json_name(raw.diag.backend));
    out += ",\"iso\":" + num(raw.info.iso);
    out += ",\"white\":" + num(raw.info.white);
    out += ",\"black0\":" + num(raw.info.black[0]);
    out += ",\"wb_r\":" + num(raw.info.wb_mul[0]);
    out += ",\"wb_b\":" + num(raw.info.wb_mul[2]);
    out += ",\"dng_valid\":" + std::string(flag(raw.info.dng.valid));
    out += ",\"matrix00\":" + num(raw.info.cam_to_rec2020[0]);
    out += ",\"load_ms\":" + num(raw.info.load_ms);
    out += ",\"host_bytes\":" + std::to_string(loaded_raw_host_bytes(raw));
    const bool have_ptr = raw.raw_buffer != nullptr;
    uint16_t first = 0, mid = 0;
    if (have_ptr) {
      const uint16_t* p = static_cast<const uint16_t*>(raw.raw_buffer);
      first = p[0];
      mid = p[size_t(raw.info.raw_width) * (raw.info.raw_height / 2) + raw.info.raw_width / 2];
    }
    out += ",\"raw_ptr\":" + std::string(flag(have_ptr));
    out += ",\"raw_first\":" + std::to_string(int(first));
    out += ",\"raw_mid\":" + std::to_string(int(mid));
    free_loaded_raw_host(raw);
    out += ",\"free_ok\":" + std::string(flag(raw.raw_buffer == nullptr));
  }

  {
    LoadedRaw missing;
    std::string merr;
    const bool ok = load_raw_host(dir + "/absent_file.dng", missing, merr);
    out += ",\"missing_ok\":" + std::string(flag(ok));
    out += ",\"missing_err\":" + q(merr);
    out += ",\"missing_code\":" + q(raw_decode_status_name(missing.diag.status));
  }

  {
    std::vector<float> px;
    uint32_t mw = 0, mh = 0;
    std::string e;
    const bool ok = decode_raster_mask_file_f32(dir + "/mask_gray8.png", px, mw, mh, e);
    std::vector<int> vals;
    for (float v : px) vals.push_back(int(std::lround(v * 255.0f)));
    out += ",\"mask8_ok\":" + std::string(flag(ok));
    out += ",\"mask8_w\":" + std::to_string(mw);
    out += ",\"mask8_h\":" + std::to_string(mh);
    out += ",\"mask8_vals\":" + list_of(vals);
    out += ",\"mask8_err\":" + q(e);
  }

  {
    std::vector<float> px;
    uint32_t mw = 0, mh = 0;
    std::string e;
    const bool ok = decode_raster_mask_file_f32(dir + "/mask_gray16.png", px, mw, mh, e);
    std::vector<int> vals;
    for (float v : px) vals.push_back(int(std::lround(v * 65535.0f)));
    out += ",\"mask16_ok\":" + std::string(flag(ok));
    out += ",\"mask16_w\":" + std::to_string(mw);
    out += ",\"mask16_h\":" + std::to_string(mh);
    out += ",\"mask16_vals\":" + list_of(vals);
    out += ",\"mask16_err\":" + q(e);
  }

  {
    std::vector<float> px;
    uint32_t mw = 0, mh = 0;
    std::string e;
    const bool ok = decode_raster_mask_file_f32(dir + "/mask.pfm", px, mw, mh, e);
    std::vector<int> vals;
    for (float v : px) vals.push_back(int(std::lround(v * 1000.0f)));
    out += ",\"pfm_ok\":" + std::string(flag(ok));
    out += ",\"pfm_w\":" + std::to_string(mw);
    out += ",\"pfm_h\":" + std::to_string(mh);
    out += ",\"pfm_vals\":" + list_of(vals);
    out += ",\"pfm_err\":" + q(e);
  }

  {
    std::vector<float> px;
    uint32_t mw = 0, mh = 0;
    std::string e;
    const bool ok = decode_raster_mask_file_f32(dir + "/mask_rgb8.png", px, mw, mh, e);
    std::vector<int> vals;
    for (float v : px) vals.push_back(int(std::lround(v * 1000.0f)));
    out += ",\"maskrgb_ok\":" + std::string(flag(ok));
    out += ",\"maskrgb_vals\":" + list_of(vals);
    out += ",\"maskrgb_err\":" + q(e);
  }

  {
    std::vector<float> px;
    uint32_t mw = 0, mh = 0;
    std::string e;
    const bool ok = decode_raster_mask_file_f32(dir + "/mask_rgba16.png", px, mw, mh, e);
    std::vector<int> vals;
    for (float v : px) vals.push_back(int(std::lround(v * 65535.0f)));
    out += ",\"maskrgba_ok\":" + std::string(flag(ok));
    out += ",\"maskrgba_vals\":" + list_of(vals);
    out += ",\"maskrgba_err\":" + q(e);
  }

  {
    uint32_t pw = 0, ph = 0;
    std::string e;
    const bool ok = probe_raster_mask_dims(dir + "/mask_gray16.png", pw, ph, e);
    out += ",\"probe_dims_ok\":" + std::string(flag(ok));
    out += ",\"probe_dims_w\":" + std::to_string(pw);
    out += ",\"probe_dims_h\":" + std::to_string(ph);
    uint32_t qw = 0, qh = 0;
    std::string qe;
    const bool qok = probe_raster_mask_dims(dir + "/mask.pfm", qw, qh, qe);
    out += ",\"probe_pfm_dims_ok\":" + std::string(flag(qok));
    out += ",\"probe_pfm_dims_w\":" + std::to_string(qw);
    out += ",\"probe_pfm_dims_h\":" + std::to_string(qh);
  }

  {
    const uint32_t sw = 4, sh = 8;
    for (uint32_t exif : {1u, 3u, 6u, 8u}) {
      uint32_t uw = 0, uh = 0;
      sensor_dims_to_upright_dims(sw, sh, exif, uw, uh);
      const std::string mask = (uw == 4 && uh == 8) ? (dir + "/up_4x8.png") : (dir + "/up_8x4.png");
      std::vector<float> up;
      uint32_t mw = 0, mh = 0;
      std::string e;
      bool ok = decode_raster_mask_file_f32(mask, up, mw, mh, e) && mw == uw && mh == uh;
      std::vector<float> sensor(size_t(sw) * sh, 0.0f);
      if (ok) {
        ok = rotate_upright_mask_to_sensor_f32(up.data(), uw, uh, exif, sensor.data(), sw, sh, e);
      }
      std::vector<int> vals;
      for (float v : sensor) vals.push_back(int(std::lround(v * 255.0f)));
      out += ",\"rot" + std::to_string(exif) + "_ok\":" + std::string(flag(ok));
      out += ",\"rot" + std::to_string(exif) + "_vals\":" + list_of(vals);
    }
  }

  const uint32_t EW = 8, EH = 4;
  std::vector<uint8_t> rgba8(size_t(EW) * EH * 4);
  for (uint32_t i = 0; i < EW * EH; ++i) {
    rgba8[i * 4 + 0] = uint8_t(((i * 7u) + 13u) & 0xFFu);
    rgba8[i * 4 + 1] = uint8_t(((i * 11u) + 29u) & 0xFFu);
    rgba8[i * 4 + 2] = uint8_t(((i * 5u) + 71u) & 0xFFu);
    rgba8[i * 4 + 3] = 255;
  }
  std::vector<uint16_t> rgba16(size_t(EW) * EH * 4);
  for (uint32_t i = 0; i < EW * EH; ++i) {
    rgba16[i * 4 + 0] = uint16_t(((i * 257u) + 1000u) & 0xFFFFu);
    rgba16[i * 4 + 1] = uint16_t(((i * 509u) + 20000u) & 0xFFFFu);
    rgba16[i * 4 + 2] = uint16_t(((i * 1301u) + 500u) & 0xFFFFu);
    rgba16[i * 4 + 3] = 65535;
  }
  std::vector<uint8_t> expect8;
  std::vector<uint8_t> expect16;
  for (uint32_t i = 0; i < EW * EH; ++i) {
    expect8.push_back(rgba8[i * 4 + 0]);
    expect8.push_back(rgba8[i * 4 + 1]);
    expect8.push_back(rgba8[i * 4 + 2]);
    for (int c = 0; c < 3; ++c) {
      expect16.push_back(uint8_t(rgba16[i * 4 + c] >> 8));
      expect16.push_back(uint8_t(rgba16[i * 4 + c] & 0xFF));
    }
  }
  out += ",\"expect8_hex\":" + q(hex_of(expect8));
  out += ",\"expect16_hex\":" + q(hex_of(expect16));
  out += ",\"expect_w\":" + std::to_string(EW);
  out += ",\"expect_h\":" + std::to_string(EH);

  ExportMetadata meta;
  meta.make = "BTProbe";
  meta.model = "SyntheticBayer";
  meta.lens = "Portable 50mm";
  meta.iso = 400.0f;
  meta.aperture = 2.8f;
  meta.shutter = 0.008f;
  meta.orientation = 1;
  meta.timestamp = "2024-05-06T07:08:09Z";
  meta.software = "blazingtable P28-B2 probe";

  {
    double ms = 0.0;
    std::string err;
    const bool ok = export_image_media_engine(dir + "/out8.png", ExportFormat::PNG8, rgba8.data(),
                                              EW, EH, OutputColorSpace::SRGB, 1.0f, ms, err);
    out += ",\"png8_ok\":" + std::string(flag(ok));
    out += ",\"png8_err\":" + q(err);
    out += ",\"png8_ms\":" + num(ms);
  }
  {
    double ms = 0.0;
    std::string err;
    bool icc_embedded = false;
    const bool ok = export_image_media_engine(
        dir + "/out16.png", ExportFormat::PNG16, rgba16.data(), EW, EH,
        OutputColorSpace::SRGB, 1.0f, ms, err, std::string(), 0, &meta, &icc_embedded);
    out += ",\"png16_ok\":" + std::string(flag(ok));
    out += ",\"png16_err\":" + q(err);
    out += ",\"png16_icc\":" + std::string(flag(icc_embedded));
    out += ",\"png16_ms\":" + num(ms);
  }
  {
    double ms = 0.0;
    std::string err;
    bool icc_embedded = false;
    const bool ok = export_image_media_engine(
        dir + "/out.jpg", ExportFormat::JPEG_HW, rgba8.data(), EW, EH,
        OutputColorSpace::SRGB, 0.85f, ms, err, std::string(), 0, &meta, &icc_embedded);
    out += ",\"jpeg_ok\":" + std::string(flag(ok));
    out += ",\"jpeg_err\":" + q(err);
    out += ",\"jpeg_icc\":" + std::string(flag(icc_embedded));
    out += ",\"jpeg_ms\":" + num(ms);
  }
  {
    double ms = 0.0;
    std::string err;
    const uint32_t CW = 64, CH = 48;
    std::vector<uint8_t> cull_px(size_t(CW) * CH * 4);
    for (uint32_t y = 0; y < CH; ++y) {
      for (uint32_t x = 0; x < CW; ++x) {
        const size_t i = size_t(y) * CW + x;
        const uint8_t base = uint8_t(((x + y) & 1) ? 210 : 45);
        const uint8_t ramp = uint8_t((x * 3 + y * 5) & 0x3F);
        cull_px[i * 4 + 0] = uint8_t(base + ramp);
        cull_px[i * 4 + 1] = uint8_t(base);
        cull_px[i * 4 + 2] = uint8_t(255 - base);
        cull_px[i * 4 + 3] = 255;
      }
    }
    const bool ok = export_image_media_engine(dir + "/cull.jpg", ExportFormat::JPEG_HW,
                                              cull_px.data(), CW, CH, OutputColorSpace::SRGB,
                                              0.9f, ms, err);
    out += ",\"cull_jpeg_ok\":" + std::string(flag(ok));
    out += ",\"cull_jpeg_w\":" + std::to_string(CW);
    out += ",\"cull_jpeg_h\":" + std::to_string(CH);
  }
  {
    /// WHY: a 4096x2000 PNG8 needs more than one row band (the band is capped at 16 MiB), so
    /// WHY: this export proves the streaming encoder emits one continuous zlib IDAT stream
    /// WHY: across band boundaries instead of corrupting every row after the first band.
    const uint32_t BW = 4096, BH = 2000;
    std::vector<uint8_t> big(size_t(BW) * BH * 4);
    for (uint32_t y = 0; y < BH; ++y) {
      for (uint32_t x = 0; x < BW; ++x) {
        const size_t i = size_t(y) * BW + x;
        big[i * 4 + 0] = uint8_t((x * 7u + y) & 0xFFu);
        big[i * 4 + 1] = uint8_t(y & 0xFFu);
        big[i * 4 + 2] = uint8_t(x & 0xFFu);
        big[i * 4 + 3] = 255;
      }
    }
    double ms = 0.0;
    std::string err;
    const bool ok = export_image_media_engine(dir + "/big8.png", ExportFormat::PNG8, big.data(),
                                              BW, BH, OutputColorSpace::SRGB, 1.0f, ms, err);
    out += ",\"big8_ok\":" + std::string(flag(ok));
    out += ",\"big8_err\":" + q(err);
    out += ",\"big8_w\":" + std::to_string(BW);
    out += ",\"big8_h\":" + std::to_string(BH);
    out += ",\"big8_ms\":" + num(ms);
    for (uint32_t ry : {0u, 1u, 1365u, 1999u}) {
      std::vector<uint8_t> row;
      row.reserve(size_t(BW) * 3);
      for (uint32_t x = 0; x < BW; ++x) {
        const size_t i = size_t(ry) * BW + x;
        row.push_back(big[i * 4 + 0]);
        row.push_back(big[i * 4 + 1]);
        row.push_back(big[i * 4 + 2]);
      }
      out += ",\"big8_row" + std::to_string(ry) + "\":" + q(hex_of(row));
    }
  }
  {
    double ms = 0.0;
    std::string err;
    const bool ok = export_image_media_engine(dir + "/out16.tif", ExportFormat::TIFF16,
                                              rgba16.data(), EW, EH, OutputColorSpace::SRGB,
                                              1.0f, ms, err, std::string(), 0, &meta, nullptr);
    out += ",\"tiff_ok\":" + std::string(flag(ok));
    out += ",\"tiff_err\":" + q(err);
  }
  {
    double ms = 0.0;
    std::string err;
    const bool ok = export_image_media_engine(dir + "/out.heic", ExportFormat::HEIF_HW,
                                              rgba8.data(), EW, EH, OutputColorSpace::SRGB,
                                              0.85f, ms, err);
    out += ",\"heif_ok\":" + std::string(flag(ok));
    out += ",\"heif_err\":" + q(err);
  }
  {
    double ms = 0.0;
    std::string err;
    std::vector<float> hdr(size_t(EW) * EH * 4, 0.05f);
    const bool ok = export_hdr_gainmap_media_engine(dir + "/gain.jpg", ExportFormat::JPEG_HW,
                                                    rgba8.data(), hdr.data(), EW, EH,
                                                    OutputColorSpace::SRGB, 2.0f, 0.9f, ms, err);
    out += ",\"gainmap_ok\":" + std::string(flag(ok));
    out += ",\"gainmap_err\":" + q(err);
  }
  {
    double ms = 0.0;
    std::string err;
    std::vector<uint16_t> pq(size_t(EW) * EH * 4, 0);
    const bool ok = export_hdr_pq10_media_engine(dir + "/pq.heic", pq.data(), EW, EH, 0.9f, ms, err);
    out += ",\"pq10_ok\":" + std::string(flag(ok));
    out += ",\"pq10_err\":" + q(err);
  }
  {
    double ms = 0.0;
    std::string err;
    const bool ok = export_image_media_engine(dir + "/custom.png", ExportFormat::PNG8,
                                              rgba8.data(), EW, EH, OutputColorSpace::CustomICC,
                                              1.0f, ms, err);
    out += ",\"custom_icc_ok\":" + std::string(flag(ok));
    out += ",\"custom_icc_err\":" + q(err);
  }
  {
    out += ",\"detect_png8\":" + std::to_string(int(detect_export_format("x.PNG", 8)));
    out += ",\"detect_png16\":" + std::to_string(int(detect_export_format("x.png", 16)));
    out += ",\"detect_jpeg\":" + std::to_string(int(detect_export_format("x.JPG", 8)));
    out += ",\"detect_tiff\":" + std::to_string(int(detect_export_format("x.tif", 16)));
    out += ",\"detect_heic\":" + std::to_string(int(detect_export_format("x.HEIC", 8)));
  }

  {
    std::string label, icc_file, e;
    const bool ok = softproof_resolve_target("sRGB", std::string(), label, icc_file, e);
    out += ",\"sp_resolve_srgb_ok\":" + std::string(flag(ok));
    out += ",\"sp_resolve_srgb_label\":" + q(label);
    SoftProofLut lut = softproof_identity_lut();
    out += ",\"sp_identity_texels\":" + std::to_string(lut.rgba.size() / 4);
    const float* t0 = lut.rgba.data();
    const size_t last = (size_t(SoftProofLut::kSize) * SoftProofLut::kSize * SoftProofLut::kSize - 1) * 4;
    out += ",\"sp_identity_first\":" + num(t0[0] + t0[1] + t0[2] + t0[3]);
    out += ",\"sp_identity_last\":" + num(lut.rgba[last] + lut.rgba[last + 1] + lut.rgba[last + 2]);
    out += ",\"sp_identity_gamut\":" + std::string(flag(lut.gamut_valid));
    std::string l2, f2, e2;
    const bool rc = softproof_resolve_target(std::string(), dir + "/custom.icc", l2, f2, e2);
    out += ",\"sp_resolve_custom_ok\":" + std::string(flag(rc));
    out += ",\"sp_resolve_custom_file\":" + q(f2);
    SoftProofLut lut2;
    std::string e3;
    const bool bl = softproof_build_lut(std::string(), dir + "/custom.icc", 1, lut2, e3);
    out += ",\"sp_build_custom_ok\":" + std::string(flag(bl));
    out += ",\"sp_build_custom_err\":" + q(e3);
    std::string l3, f3, e4;
    const bool rm = softproof_resolve_target(std::string(), dir + "/absent.icc", l3, f3, e4);
    out += ",\"sp_resolve_missing_ok\":" + std::string(flag(rm));
    out += ",\"sp_resolve_missing_err\":" + q(e4);
    SoftProofLut lut3;
    std::string e5;
    const bool bs = softproof_build_lut("display-p3", std::string(), 0, lut3, e5);
    out += ",\"sp_build_builtin_ok\":" + std::string(flag(bs));
    out += ",\"sp_build_builtin_err\":" + q(e5);
    softproof_clear_cache();
  }

  {
    double total_ms = 0.0;
    std::vector<CullResult> res = cull_images({dir + "/cull.jpg"}, total_ms);
    out += ",\"cull_count\":" + std::to_string(res.size());
    if (!res.empty()) {
      const CullResult& r = res[0];
      out += ",\"cull_ok\":" + std::string(flag(r.ok));
      out += ",\"cull_backend\":" + q(r.backend);
      out += ",\"cull_error\":" + q(r.error);
      out += ",\"cull_thumb_w\":" + std::to_string(r.thumb_w);
      out += ",\"cull_thumb_h\":" + std::to_string(r.thumb_h);
      out += ",\"cull_face_count\":" + std::to_string(r.face_count);
      out += ",\"cull_eyes_open\":" + std::string(flag(r.eyes_open));
      out += ",\"cull_eyes_detected\":" + std::to_string(r.eyes_detected_count);
      out += ",\"cull_eyes_closed\":" + std::to_string(r.eyes_closed_count);
      out += ",\"cull_eye_conf\":" + num(r.eye_closed_confidence);
      out += ",\"cull_min_ear\":" + num(r.min_eye_aspect_ratio);
      out += ",\"cull_horizon\":" + num(r.horizon_angle_deg);
      out += ",\"cull_subject_box\":" + std::string(flag(r.has_subject_box));
      out += ",\"cull_has_dhash\":" + std::string(flag(r.has_dhash));
      out += ",\"cull_mean_luma\":" + num(r.mean_luma);
      out += ",\"cull_focus\":" + num(r.focus_sharpness);
      out += ",\"cull_raw_sharpness\":" + num(r.raw_sharpness);
      out += ",\"cull_score\":" + num(r.cull_score);
      out += ",\"cull_flag\":" + q(r.pick_flag);
      out += ",\"cull_burst\":" + q(r.burst_id);
      out += ",\"cull_iso\":" + std::to_string(r.iso);
      std::string cj = format_cull_json(res, total_ms);
      out += ",\"cull_json\":" + q(cj);

      std::vector<CullDecisionOutput> decisions;
      CullDecisionOutput d;
      d.path = r.path;
      d.burst_id = "burst_001";
      d.is_burst_winner = true;
      d.composite_score = r.cull_score;
      d.decision_mode = "telemetry_only";
      d.flag = "review";
      d.star_rating = 3;
      d.color_label = "";
      d.reasons.push_back("linux-portable");
      d.review_notes.push_back("vision_unavailable");
      decisions.push_back(d);
      CullPolicyOptions opts;
      std::map<std::string, CullFrameExtras> extras;
      CullFrameExtras ex;
      ex.has_decisional = true;
      ex.keeper_score_1_10 = 6.0f;
      extras[r.path] = ex;
      CullPipelineStats pipe;
      pipe.mode = "serial";
      pipe.wall_ms = total_ms > 0.0 ? total_ms : 1.0;
      out += ",\"cull_report\":" + q(format_cull_report_json(res, total_ms, decisions, opts, extras, &pipe));
    }
  }

  {
    PipeState state;
    MatchLookReport rep;
    const bool ok = solve_auto_grade(dir + "/cull.jpg", 1.0f, state, rep);
    out += ",\"solve_ok\":" + std::string(flag(ok));
    out += ",\"solve_err\":" + q(rep.error);
    MatchLookReport rep2;
    MatchLookOptions mopts;
    const bool ok2 = solve_match_look({dir + "/cull.jpg"}, dir + "/cull.jpg", mopts, state, rep2, nullptr);
    out += ",\"match_ok\":" + std::string(flag(ok2));
    out += ",\"match_err\":" + q(rep2.error);
  }

  out += "}";
  std::printf("%s\n", out.c_str());
  return 0;
}
'''


def _chunk(tag: bytes, data: bytes) -> bytes:
    return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)


def _paeth(a: int, b: int, c: int) -> int:
    p = a + b - c
    pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
    if pa <= pb and pa <= pc:
        return a
    return b if pb <= pc else c


def _filter_rows(rows: list[bytes], bpp: int, filters: list[int]) -> bytes:
    out = bytearray()
    prev = bytes(len(rows[0])) if rows else b""
    for i, row in enumerate(rows):
        f = filters[i % len(filters)]
        line = bytearray(len(row))
        for x, v in enumerate(row):
            a = row[x - bpp] if x >= bpp else 0
            b = prev[x] if prev else 0
            c = prev[x - bpp] if (prev and x >= bpp) else 0
            if f == 0:
                line[x] = v
            elif f == 1:
                line[x] = (v - a) & 0xFF
            elif f == 2:
                line[x] = (v - b) & 0xFF
            elif f == 3:
                line[x] = (v - ((a + b) >> 1)) & 0xFF
            else:
                line[x] = (v - _paeth(a, b, c)) & 0xFF
        out.append(f)
        out.extend(line)
        prev = row
    return bytes(out)


def write_png(path: Path, w: int, h: int, bit_depth: int, color_type: int,
              rows: list[bytes]) -> None:
    channels = {0: 1, 2: 3, 4: 2, 6: 4}[color_type]
    bpp = channels * (bit_depth // 8)
    with open(path, "wb") as fp:
        fp.write(b"\x89PNG\r\n\x1a\n")
        ihdr = struct.pack(">IIBBBBB", w, h, bit_depth, color_type, 0, 0, 0)
        fp.write(_chunk(b"IHDR", ihdr))
        raw = _filter_rows(rows, bpp, [0, 1, 2, 3, 4])
        fp.write(_chunk(b"IDAT", zlib.compress(raw, 6)))
        fp.write(_chunk(b"IEND", b""))


def decode_png(path: Path) -> dict:
    data = path.read_bytes()
    assert data[:8] == b"\x89PNG\r\n\x1a\n", "bad PNG signature"
    at = 8
    chunks = []
    payloads = {}
    w = h = bit_depth = color_type = 0
    idat = bytearray()
    while at + 12 <= len(data):
        length = struct.unpack(">I", data[at:at + 4])[0]
        tag = data[at + 4:at + 8]
        payload = data[at + 8:at + 8 + length]
        crc = struct.unpack(">I", data[at + 8 + length:at + 12 + length])[0]
        assert crc == (zlib.crc32(tag + payload) & 0xFFFFFFFF), f"bad CRC in {tag!r}"
        chunks.append(tag.decode("latin-1"))
        payloads.setdefault(tag.decode("latin-1"), payload)
        if tag == b"IHDR":
            w, h, bit_depth, color_type, comp, filt, inter = struct.unpack(">IIBBBBB", payload)
            assert comp == 0 and filt == 0 and inter == 0, "unexpected IHDR modes"
        elif tag == b"IDAT":
            idat.extend(payload)
        at += 12 + length
    raw = zlib.decompress(bytes(idat))
    channels = {0: 1, 2: 3, 4: 2, 6: 4}[color_type]
    bpp = channels * (bit_depth // 8)
    stride = w * bpp
    out = bytearray()
    prev = bytearray(stride)
    pos = 0
    for y in range(h):
        f = raw[pos]
        pos += 1
        line = bytearray(raw[pos:pos + stride])
        pos += stride
        for x in range(stride):
            a = line[x - bpp] if x >= bpp else 0
            b = prev[x]
            c = prev[x - bpp] if x >= bpp else 0
            if f == 1:
                line[x] = (line[x] + a) & 0xFF
            elif f == 2:
                line[x] = (line[x] + b) & 0xFF
            elif f == 3:
                line[x] = (line[x] + ((a + b) >> 1)) & 0xFF
            elif f == 4:
                line[x] = (line[x] + _paeth(a, b, c)) & 0xFF
        out.extend(line)
        prev = line
    return {"w": w, "h": h, "bit_depth": bit_depth, "color_type": color_type,
            "pixels": bytes(out), "chunks": chunks, "idat": bytes(idat),
            "payloads": payloads}


def write_png_gray8(path: Path, w: int, h: int, values: list[int]) -> None:
    rows = [bytes(values[y * w:(y + 1) * w]) for y in range(h)]
    write_png(path, w, h, 8, 0, rows)


def write_png_gray16(path: Path, w: int, h: int, values: list[int]) -> None:
    rows = []
    for y in range(h):
        row = bytearray()
        for v in values[y * w:(y + 1) * w]:
            row.extend(struct.pack(">H", v))
        rows.append(bytes(row))
    write_png(path, w, h, 16, 0, rows)


def write_pfm(path: Path, w: int, h: int, values: list[float]) -> None:
    header = f"Pf\n{w}\n{h}\n-1.0\n".encode("ascii")
    body = bytearray()
    for y in range(h - 1, -1, -1):
        for x in range(w):
            body.extend(struct.pack("<f", values[y * w + x]))
    path.write_bytes(header + bytes(body))


def _tiff_entry(tag: int, typ: int, count: int, data: bytes) -> bytes:
    return struct.pack("<HHI", tag, typ, count) + data


def write_synthetic_dng(path: Path, w: int, h: int) -> None:
    black, white = 512.0, 16383.0
    span = white - black
    pixels = bytearray()
    for y in range(h):
        v = (y + 0.5) / h
        for x in range(w):
            u = (x + 0.5) / w
            r = 0.20 + 0.70 * u
            g = 0.30 + 0.50 * v
            b = 0.10 + 0.45 * (0.5 * (u + v))
            if (y % 2 == 0) and (x % 2 == 0):
                sig = r * 0.50
            elif (y % 2 == 1) and (x % 2 == 1):
                sig = b * 0.625
            else:
                sig = g
            dn = int(round(black + sig * span))
            pixels.extend(struct.pack("<H", max(0, min(16383, dn))))

    entries: list[tuple[int, int, bytes]] = [
        (254, 4, struct.pack("<I", 0)),
        (256, 4, struct.pack("<I", w)),
        (257, 4, struct.pack("<I", h)),
        (258, 3, struct.pack("<H", 16)),
        (259, 3, struct.pack("<H", 1)),
        (262, 3, struct.pack("<H", 32803)),
        (271, 2, b"BTProbeTest\x00"),
        (272, 2, b"SyntheticBayer\x00"),
        (273, 4, struct.pack("<I", 0)),
        (274, 3, struct.pack("<H", 1)),
        (277, 3, struct.pack("<H", 1)),
        (278, 4, struct.pack("<I", h)),
        (279, 4, struct.pack("<I", len(pixels))),
        (284, 3, struct.pack("<H", 1)),
        (305, 2, b"blazingtable p28b b2 probe\x00"),
        (33421, 3, struct.pack("<HH", 2, 2)),
        (33422, 1, bytes([0, 1, 1, 2])),
        (34855, 3, struct.pack("<H", 400)),
        (50706, 1, bytes([1, 4, 0, 0])),
        (50707, 1, bytes([1, 1, 0, 0])),
        (50708, 2, b"BTProbeTest SyntheticBayer\x00"),
        (50713, 3, struct.pack("<HH", 2, 2)),
        (50714, 4, struct.pack("<4I", 512, 512, 512, 512)),
        (50717, 4, struct.pack("<I", 16383)),
        (50718, 5, struct.pack("<4I", 1, 1, 1, 1)),
        (50719, 5, struct.pack("<4I", 0, 1, 0, 1)),
        (50720, 5, struct.pack("<4I", w, 1, h, 1)),
        (50721, 10, b"".join(struct.pack("<ii", n, d) for n, d in (
            (16203, 10000), (-7686, 10000), (-2493, 10000),
            (-9689, 10000), (18758, 10000), (415, 10000),
            (348, 10000), (-1275, 10000), (6606, 10000)))),
        (50728, 5, struct.pack("<6I", 500, 1000, 1000, 1000, 625, 1000)),
        (50730, 10, struct.pack("<ii", 0, 1)),
        (50778, 3, struct.pack("<H", 21)),
        (50829, 4, struct.pack("<4I", 0, 0, h, w)),
    ]
    entries.sort(key=lambda e: e[0])
    types = {1: 1, 2: 1, 3: 2, 4: 4, 5: 8, 10: 8}
    ifd_offset = 8
    ifd_size = 2 + len(entries) * 12 + 4
    cursor = ifd_offset + ifd_size
    offsets = {}
    blobs = bytearray(ifd_offset + ifd_size)
    for tag, typ, data in entries:
        if len(data) > 4:
            cursor = (cursor + 3) & ~3
            pad = cursor - len(blobs)
            blobs.extend(b"\x00" * pad)
            offsets[tag] = cursor
            blobs.extend(data)
            cursor += len(data)
    strip = (cursor + 4095) & ~4095
    blobs.extend(b"\x00" * (strip - len(blobs)))
    blobs.extend(pixels)
    out = bytearray(blobs)
    out[0:8] = b"II\x2a\x00" + struct.pack("<I", ifd_offset)
    pos = ifd_offset
    out[pos:pos + 2] = struct.pack("<H", len(entries))
    pos += 2
    for tag, typ, data in entries:
        if tag == 273:
            data = struct.pack("<I", strip)
            if len(data) > 4:
                offsets[tag] = strip
        count = len(data) // types[typ] if typ != 2 else len(data)
        out[pos:pos + 2] = struct.pack("<H", tag)
        out[pos + 2:pos + 4] = struct.pack("<H", typ)
        out[pos + 4:pos + 8] = struct.pack("<I", count)
        if len(data) <= 4:
            out[pos + 8:pos + 12] = data + b"\x00" * (4 - len(data))
        else:
            out[pos + 8:pos + 12] = struct.pack("<I", offsets[tag])
        pos += 12
    out[pos:pos + 4] = struct.pack("<I", 0)
    path.write_bytes(bytes(out))


def write_fixtures(work: Path) -> None:
    work.mkdir(parents=True, exist_ok=True)
    write_synthetic_dng(work / "synthetic_bayer.dng", DNG_W, DNG_H)
    write_png_gray8(work / "mask_gray8.png", 3, 2, [0, 85, 170, 255, 51, 204])
    write_png_gray16(work / "mask_gray16.png", 2, 2, [0, 1000, 32768, 65535])
    write_png(work / "mask_rgb8.png", 2, 1, 8, 2, [bytes([255, 0, 0, 0, 255, 0])])
    write_png(work / "mask_rgba16.png", 1, 1, 16, 6, [struct.pack(">4H", 65535, 65535, 65535, 65535)])
    write_pfm(work / "mask.pfm", 3, 2, [0.1, 0.25, 0.5, 0.75, 0.9, 0.999])
    write_png_gray8(work / "up_4x8.png", 4, 8, [((y * 4 + x) * 7 + 5) for y in range(8) for x in range(4)])
    write_png_gray8(work / "up_8x4.png", 8, 4, [((y * 8 + x) * 7 + 5) for y in range(4) for x in range(8)])
    (work / "custom.icc").write_bytes(b"\x00" * 128 + b"not a colour profile" * 4)


def expected_rotation(exif: int) -> list[int]:
    sw, sh = 4, 8
    if exif in (6, 8):
        uw, uh = sh, sw
        up = [((y * uw + x) * 7 + 5) for y in range(uh) for x in range(uw)]
    else:
        uw, uh = sw, sh
        up = [((y * uw + x) * 7 + 5) for y in range(uh) for x in range(uw)]
    out = []
    for sy in range(sh):
        for sx in range(sw):
            if exif == 3:
                v = up[(uh - 1 - sy) * uw + (uw - 1 - sx)]
            elif exif == 6:
                v = up[sx * uw + (uw - 1 - sy)]
            elif exif == 8:
                v = up[(uh - 1 - sx) * uw + sy]
            else:
                v = up[sy * uw + sx]
            out.append(v)
    return out


def icc_s15(icc: bytes, at: int) -> float:
    return struct.unpack(">i", icc[at:at + 4])[0] / 65536.0


def iccp_to_icc(iccp_payload: bytes) -> bytes:
    """Unwrap a PNG iCCP chunk payload: name\\0, compression method 0, deflate stream."""
    nul = iccp_payload.find(b"\x00")
    assert nul > 0, "iCCP profile name is not NUL-terminated"
    assert iccp_payload[nul + 1] == 0, "iCCP compression method must be deflate (0)"
    return zlib.decompress(iccp_payload[nul + 2:])


def jpeg_app2_to_icc(jpeg: bytes) -> bytes:
    """Concatenate every APP2 ICC_PROFILE segment of a JPEG in sequence order."""
    parts = {}
    total = None
    at = 2
    while at + 4 <= len(jpeg):
        if jpeg[at] != 0xFF:
            break
        marker = jpeg[at + 1]
        if marker == 0xDA:
            break
        seg_len = struct.unpack(">H", jpeg[at + 2:at + 4])[0]
        body = jpeg[at + 4:at + 2 + seg_len]
        if marker == 0xE2 and body[:12] == b"ICC_PROFILE\x00":
            seq, count = body[12], body[13]
            total = count
            parts[seq] = body[14:]
        at += 2 + seg_len
    assert total is not None, "no APP2 ICC_PROFILE segment"
    return b"".join(parts[i] for i in sorted(parts))


def parse_icc(icc: bytes) -> dict:
    """Parse an ICC header + tag table with bounds checks (no colour library needed)."""
    info = {
        "length": len(icc), "size": struct.unpack(">I", icc[0:4])[0],
        "cmm": icc[4:8].decode("latin-1"), "version": struct.unpack(">I", icc[8:12])[0],
        "device_class": icc[12:16].decode("latin-1"),
        "color_space": icc[16:20].decode("latin-1"), "pcs": icc[20:24].decode("latin-1"),
        "date": struct.unpack(">6H", icc[24:36]), "acsp": icc[36:40],
        "platform": icc[40:44].decode("latin-1"),
        "flags": struct.unpack(">I", icc[44:48])[0],
        "intent": struct.unpack(">I", icc[64:68])[0],
        "illuminant": (icc_s15(icc, 68), icc_s15(icc, 72), icc_s15(icc, 76)),
        "creator": struct.unpack(">I", icc[80:84])[0],
        "tag_count": struct.unpack(">I", icc[128:132])[0],
    }
    tags = {}
    for i in range(info["tag_count"]):
        at = 132 + i * 12
        sig = icc[at:at + 4].decode("latin-1")
        off, sz = struct.unpack(">II", icc[at + 4:at + 12])
        assert off % 4 == 0, f"tag {sig} offset {off} is not 4-byte aligned"
        assert off + sz <= len(icc), f"tag {sig} runs past the end of the profile"
        tags[sig] = icc[off:off + sz]
    info["tags"] = tags
    return info


def icc_desc_text(desc: bytes) -> str:
    count = struct.unpack(">I", desc[8:12])[0]
    return desc[12:12 + count].split(b"\x00")[0].decode("latin-1")


def icc_builds_transform(icc: bytes) -> tuple[bool, str]:
    """Independent colour-engine read: littlecms (via Pillow) must accept the profile."""
    try:
        from PIL import Image, ImageCms
    except Exception as exc:
        return (True, f"skipped: Pillow ImageCms not installed ({exc})")
    import io
    try:
        profile = ImageCms.ImageCmsProfile(io.BytesIO(icc))
        transform = ImageCms.buildTransform(profile, ImageCms.createProfile("sRGB"), "RGB", "RGB")
        image = Image.new("RGB", (2, 2), (128, 64, 32))
        ImageCms.applyTransform(image, transform)
        return (True, f"{ImageCms.getProfileDescription(profile).strip() or 'no-description'}")
    except Exception as exc:
        return (False, str(exc))


def turbojpeg_flags() -> tuple[list[str], list[str]]:
    if sys.platform != "darwin":
        return ([], ["-lturbojpeg"])
    cands = []
    brew = shutil.which("brew")
    if brew:
        proc = subprocess.run([brew, "--prefix", "jpeg-turbo"], capture_output=True, text=True)
        if proc.returncode == 0 and proc.stdout.strip():
            cands.append(proc.stdout.strip())
    cands += ["/opt/homebrew", "/usr/local"]
    for prefix in cands:
        inc, lib = Path(prefix) / "include", Path(prefix) / "lib"
        if (inc / "turbojpeg.h").is_file() and any(lib.glob("libturbojpeg*")):
            return (["-I", str(inc)], ["-L", str(lib), "-lturbojpeg"])
    return ([], ["-lturbojpeg"])


def libraw_sources() -> list[str]:
    text = (ROOT / "third_party/libraw/CMakeLists.txt").read_text(encoding="utf-8")
    block = text.split("set(LIBRAW_SOURCES", 1)[1].split(")", 1)[0]
    return [tok.strip() for tok in block.split() if tok.strip().endswith(".cpp")]


def build_libraw_archive(work: Path, cxx: str) -> Path | None:
    prebuilt = ROOT / "build" / "third_party" / "libraw" / "libblazingtable_libraw.a"
    if prebuilt.is_file():
        return prebuilt
    archive = work / "libblazingtable_libraw.a"
    if archive.is_file():
        return archive
    objdir = work / "libraw_obj"
    objdir.mkdir(parents=True, exist_ok=True)
    srcs = libraw_sources()
    root_core = SRC / "third_party" / "libraw"

    def one(rel: str):
        obj = objdir / (rel.replace("/", "_") + ".o")
        proc = subprocess.run(
            [cxx, "-std=c++17", "-O1", "-w", "-DUSE_ZLIB",
             "-I", str(ROOT / "third_party" / "libraw"), "-c",
             str(ROOT / "third_party" / "libraw" / rel), "-o", str(obj)],
            capture_output=True, text=True, timeout=600)
        return obj if proc.returncode == 0 else None

    with ThreadPoolExecutor(max_workers=min(8, os.cpu_count() or 4)) as pool:
        objs = list(pool.map(one, srcs))
    if any(o is None for o in objs) or not objs:
        return None
    lib = subprocess.run(["ar", "rcs", str(archive)] + [str(o) for o in objs],
                         capture_output=True, text=True)
    return archive if lib.returncode == 0 else None


def compile_local_probe(work: Path) -> tuple[Path | None, str]:
    cxx = shutil.which("clang++") or shutil.which("g++")
    if cxx is None:
        return (None, "no C++ compiler on PATH")
    archive = build_libraw_archive(work, cxx)
    if archive is None:
        return (None, "could not build the vendored static LibRaw archive")
    probe_src = work / "p28b2_probe.cpp"
    probe_src.write_text(PROBE_SRC, encoding="utf-8")
    inc, lib = turbojpeg_flags()
    binary = work / "p28b2_probe"
    cmd = [cxx, "-std=c++20", "-O2", "-fno-fast-math", "-Wall", "-Wextra",
           "-Wno-unused-parameter", "-Werror=uninitialized",
           "-I", str(SRC), "-I", str(ROOT / "third_party" / "libraw"), *inc,
           str(probe_src),
           *[str(ROOT / rel) for rel in LINUX_TUS],
           *[str(ROOT / rel) for rel in PROBE_DEPS],
           str(archive), *lib, "-lz", "-o", str(binary)]
    if sys.platform == "darwin":
        cmd += ["-lcompression"]
    else:
        cmd += ["-lcrypto", "-pthread"]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=1800)
    if proc.returncode != 0:
        return (None, (proc.stderr or proc.stdout)[-1500:])
    warnings = [line for line in (proc.stderr or "").splitlines() if "warning:" in line]
    return (binary, "; ".join(warnings[:3]))


def forbidden_link_hits(binary: Path) -> list[str]:
    if sys.platform == "darwin":
        proc = subprocess.run(["otool", "-L", str(binary)], capture_output=True, text=True)
    else:
        proc = subprocess.run(["ldd", str(binary)], capture_output=True, text=True)
    text = (proc.stdout or "") + (proc.stderr or "")
    return [lib for lib in FORBIDDEN_LIBS if lib in text]


def check_probe_locally(probe: Path, work: Path, label: str) -> None:
    proc = subprocess.run([str(probe), str(work / "synthetic_bayer.dng"), str(work)],
                          capture_output=True, text=True, timeout=300)
    check(f"{label}_probe_exit0", proc.returncode == 0, (proc.stderr or proc.stdout)[-400:])
    if proc.returncode != 0:
        return
    try:
        doc = json.loads(proc.stdout)
    except json.JSONDecodeError as exc:
        check(f"{label}_probe_json", False, f"{exc}: {proc.stdout[:300]}")
        return
    check(f"{label}_probe_json", True)
    evaluate_probe(doc, work, label)


def evaluate_probe(doc: dict, work: Path, label: str) -> None:
    check(f"{label}_raw_decodes", doc.get("raw_ok") is True, str(doc.get("raw_err")))
    check(f"{label}_raw_dims_match",
          doc.get("raw_w", 0) >= DNG_W and doc.get("raw_h", 0) >= DNG_H
          and doc.get("active_w") == DNG_W and doc.get("active_h") == DNG_H,
          f"{doc.get('raw_w')}x{doc.get('raw_h')} active {doc.get('active_w')}x{doc.get('active_h')}")
    check(f"{label}_raw_cfa_rggb", doc.get("cfa") == 0, str(doc.get("cfa")))
    check(f"{label}_raw_identity",
          doc.get("make") == "BTProbeTest" and doc.get("model") == "SyntheticBayer",
          f"{doc.get('make')} / {doc.get('model')}")
    check(f"{label}_raw_iso", abs(float(doc.get("iso", 0)) - 400.0) < 1.0, str(doc.get("iso")))
    check(f"{label}_raw_white", abs(float(doc.get("white", 0)) - 16383.0) < 1.0, str(doc.get("white")))
    check(f"{label}_raw_black", abs(float(doc.get("black0", 0)) - 512.0) < 1.0, str(doc.get("black0")))
    check(f"{label}_raw_backend", doc.get("backend") == "libraw" and doc.get("diag_backend") == "libraw",
          f"{doc.get('backend')} / {doc.get('diag_backend')}")
    check(f"{label}_raw_dng_profile", doc.get("dng_valid") is True, str(doc.get("dng_valid")))
    check(f"{label}_raw_matrix_finite",
          isinstance(doc.get("matrix00"), (int, float)) and abs(float(doc["matrix00"])) > 1e-3,
          str(doc.get("matrix00")))
    check(f"{label}_raw_host_bytes",
          doc.get("host_bytes") == doc.get("raw_w", 0) * doc.get("raw_h", 0) * 2
          and doc.get("raw_ptr") is True, f"{doc.get('host_bytes')}")
    check(f"{label}_raw_pixels_are_sensor_data",
          isinstance(doc.get("raw_first"), int) and isinstance(doc.get("raw_mid"), int)
          and 512 <= doc["raw_first"] <= 16383 and 512 <= doc["raw_mid"] <= 16383,
          f"first={doc.get('raw_first')} mid={doc.get('raw_mid')}")
    check(f"{label}_raw_host_buffer_freed", doc.get("free_ok") is True, str(doc.get("free_ok")))

    check(f"{label}_missing_file_typed",
          doc.get("missing_ok") is False and doc.get("missing_code") == "FILE_NOT_FOUND"
          and str(doc.get("missing_err", "")).startswith("FILE_NOT_FOUND"),
          f"{doc.get('missing_code')} {doc.get('missing_err')}")

    check(f"{label}_mask8_exact",
          doc.get("mask8_ok") is True and doc.get("mask8_vals") == [0, 85, 170, 255, 51, 204]
          and doc.get("mask8_w") == 3 and doc.get("mask8_h") == 2,
          f"{doc.get('mask8_vals')} {doc.get('mask8_err')}")
    check(f"{label}_mask16_exact",
          doc.get("mask16_ok") is True
          and doc.get("mask16_vals") == [0, 1000, 32768, 65535],
          f"{doc.get('mask16_vals')} {doc.get('mask16_err')}")
    check(f"{label}_pfm_exact",
          doc.get("pfm_ok") is True and doc.get("pfm_vals") == [100, 250, 500, 750, 900, 999],
          f"{doc.get('pfm_vals')} {doc.get('pfm_err')}")
    check(f"{label}_mask_rgb_folds_luma",
          doc.get("maskrgb_ok") is True
          and doc.get("maskrgb_vals") == [213, 715], f"{doc.get('maskrgb_vals')} {doc.get('maskrgb_err')}")
    check(f"{label}_mask_rgba16_gray",
          doc.get("maskrgba_ok") is True and doc.get("maskrgba_vals") == [65535],
          f"{doc.get('maskrgba_vals')} {doc.get('maskrgba_err')}")
    check(f"{label}_probe_mask_dims",
          doc.get("probe_dims_ok") is True and doc.get("probe_dims_w") == 2
          and doc.get("probe_dims_h") == 2,
          f"{doc.get('probe_dims_w')}x{doc.get('probe_dims_h')}")
    check(f"{label}_probe_pfm_dims",
          doc.get("probe_pfm_dims_ok") is True and doc.get("probe_pfm_dims_w") == 3
          and doc.get("probe_pfm_dims_h") == 2,
          f"{doc.get('probe_pfm_dims_w')}x{doc.get('probe_pfm_dims_h')}")

    for exif in (1, 3, 6, 8):
        want = expected_rotation(exif)
        got = doc.get(f"rot{exif}_vals")
        check(f"{label}_rotate_exif{exif}",
              doc.get(f"rot{exif}_ok") is True and got == want, f"{got} != {want}")

    check(f"{label}_png8_written", doc.get("png8_ok") is True, str(doc.get("png8_err")))
    png8_path = work / "out8.png"
    if png8_path.is_file():
        p8 = decode_png(png8_path)
        check(f"{label}_png8_ihdr",
              p8["w"] == EXP_W and p8["h"] == EXP_H and p8["bit_depth"] == 8
              and p8["color_type"] == 2, f"{p8['w']}x{p8['h']} {p8['bit_depth']} {p8['color_type']}")
        check(f"{label}_png8_pixels_exact",
              p8["pixels"].hex() == str(doc.get("expect8_hex")),
              p8["pixels"].hex()[:32])
        check(f"{label}_png8_iccp", "iCCP" in p8["chunks"], str(p8["chunks"]))
        check(f"{label}_png8_no_exif", "eXIf" not in p8["chunks"], str(p8["chunks"]))
        iccp8 = p8["payloads"].get("iCCP", b"")
        check(f"{label}_png8_iccp_named",
              iccp8.startswith(b"ICC Profile\x00\x00"), iccp8[:20].hex())
        check(f"{label}_png8_icc_parses",
              iccp8 and parse_icc(iccp_to_icc(iccp8))["acsp"] == b"acsp", "iCCP profile unreadable")

    check(f"{label}_png16_written", doc.get("png16_ok") is True, str(doc.get("png16_err")))
    check(f"{label}_png16_icc_flag", doc.get("png16_icc") is True, str(doc.get("png16_icc")))
    png16_path = work / "out16.png"
    p16 = None
    if png16_path.is_file():
        p16 = decode_png(png16_path)
        check(f"{label}_png16_ihdr",
              p16["w"] == EXP_W and p16["h"] == EXP_H and p16["bit_depth"] == 16
              and p16["color_type"] == 2, f"{p16['w']}x{p16['h']} {p16['bit_depth']}")
        check(f"{label}_png16_pixels_exact",
              p16["pixels"].hex() == str(doc.get("expect16_hex")),
              p16["pixels"].hex()[:32])
        check(f"{label}_png16_exif_chunk", "eXIf" in p16["chunks"], str(p16["chunks"]))
        check(f"{label}_png16_iccp_chunk", "iCCP" in p16["chunks"], str(p16["chunks"]))
        raw = png16_path.read_bytes()
        check(f"{label}_png16_exif_payload",
              b"II*\x00" in raw and b"BTProbe" in raw and b"SyntheticBayer" in raw,
              "EXIF blob missing TIFF header or camera identity")
        iccp_at = raw.find(b"iCCP")
        check(f"{label}_png16_iccp_named",
              iccp_at > 0 and b"ICC Profile\x00" in raw[iccp_at:iccp_at + 64], "iCCP name missing")
        icc = iccp_to_icc(p16["payloads"]["iCCP"])
        info = parse_icc(icc)
        check(f"{label}_icc_header_consistent",
              info["size"] == info["length"] and info["acsp"] == b"acsp"
              and info["device_class"] == "mntr" and info["color_space"] == "RGB "
              and info["pcs"] == "XYZ " and info["version"] == 0x02100000
              and info["date"][0] == 2024 and info["date"][1] == 1,
              f"size={info['size']}/{info['length']} acsp={info['acsp']!r} "
              f"class={info['device_class']!r} cs={info['color_space']!r} pcs={info['pcs']!r}")
        illum = info["illuminant"]
        check(f"{label}_icc_pcs_illuminant_d50",
              abs(illum[0] - 0.9642) < 1e-3 and abs(illum[1] - 1.0) < 1e-3
              and abs(illum[2] - 0.8249) < 1e-3, str(illum))
        check(f"{label}_icc_creator_and_intent_zero",
              info["creator"] == 0 and info["intent"] == 0 and info["flags"] == 0,
              f"creator={info['creator']} intent={info['intent']} flags={info['flags']}")
        tags = info["tags"]
        check(f"{label}_icc_tag_table_complete",
              set(tags) == {"desc", "cprt", "wtpt", "rXYZ", "gXYZ", "bXYZ",
                            "rTRC", "gTRC", "bTRC"}, str(sorted(tags)))
        desc = tags.get("desc", b"")
        desc_count = struct.unpack(">I", desc[8:12])[0] if len(desc) >= 12 else 0
        desc_text = icc_desc_text(desc) if desc else ""
        check(f"{label}_icc_desc_count_big_endian",
              desc[:4] == b"desc" and desc[4:8] == b"\x00" * 4
              and 2 <= desc_count <= 64 and desc_count == len(desc_text) + 1
              and desc_text == "sRGB IEC61966-2.1",
              f"count={desc_count} text={desc_text!r}")
        desc_tail = desc[12 + desc_count:] if desc_count else b""
        check(f"{label}_icc_desc_tail_valid",
              len(desc_tail) == 78 and set(desc_tail) == {0}, f"tail={len(desc_tail)}B")
        cprt = tags.get("cprt", b"")
        cprt_count = struct.unpack(">I", cprt[8:12])[0] if len(cprt) >= 12 else 0
        check(f"{label}_icc_cprt_text",
              cprt[:4] == b"text" and cprt[4:8] == b"\x00" * 4 and cprt_count >= 8
              and cprt[12:12 + cprt_count - 1].decode("latin-1").startswith("blazingtable"),
              f"count={cprt_count} {cprt[12:40]!r}")
        gammas = {}
        curv_ok = True
        for sig in ("rTRC", "gTRC", "bTRC"):
            t = tags.get(sig, b"")
            if len(t) != 14 or t[:4] != b"curv" or t[4:8] != b"\x00" * 4:
                curv_ok = False
                continue
            if struct.unpack(">I", t[8:12])[0] != 1:
                curv_ok = False
                continue
            gammas[sig] = struct.unpack(">H", t[12:16 - 2])[0]
        check(f"{label}_icc_curv_counts",
              curv_ok and len(gammas) == 3
              and all(400 <= g <= 800 for g in gammas.values()),
              f"ok={curv_ok} gammas={gammas}")
        cols = {}
        xyz_ok = True
        for sig in ("wtpt", "rXYZ", "gXYZ", "bXYZ"):
            t = tags.get(sig, b"")
            if len(t) != 20 or t[:4] != b"XYZ " or t[4:8] != b"\x00" * 4:
                xyz_ok = False
                continue
            cols[sig] = (icc_s15(t, 8), icc_s15(t, 12), icc_s15(t, 16))
        primaries = cols.get("rXYZ", (0, 0, 0)) + cols.get("gXYZ", (0, 0, 0)) + cols.get("bXYZ", (0, 0, 0))
        wtpt = cols.get("wtpt", (0, 0, 0))
        sums_ok = all(abs(primaries[i] + primaries[i + 3] + primaries[i + 6] - wtpt[i]) < 5e-3
                      for i in range(3)) if xyz_ok else False
        check(f"{label}_icc_xyz_tags",
              xyz_ok and sums_ok and all(v > 0 for v in primaries)
              and all(v > 0 for v in wtpt),
              f"xyz_ok={xyz_ok} wtpt={wtpt} r={cols.get('rXYZ')}")
        transforms, detail = icc_builds_transform(icc)
        check(f"{label}_icc_builds_transform", transforms, detail)

    check(f"{label}_streaming_png_written", doc.get("big8_ok") is True, str(doc.get("big8_err")))
    big_path = work / "big8.png"
    if big_path.is_file() and doc.get("big8_ok") is True:
        big = big_path.read_bytes()
        bw, bh = doc["big8_w"], doc["big8_h"]
        idat_count = 0
        idat = bytearray()
        at = 8
        while at + 12 <= len(big):
            length = struct.unpack(">I", big[at:at + 4])[0]
            tag = big[at + 4:at + 8]
            payload = big[at + 8:at + 8 + length]
            if tag == b"IDAT":
                idat_count += 1
                idat.extend(payload)
            at += 12 + length
        check(f"{label}_streaming_png_multiple_idat", idat_count >= 2, f"{idat_count} IDAT chunks")
        raw = zlib.decompress(bytes(idat))
        stride = 1 + bw * 3
        check(f"{label}_streaming_png_one_zlib_stream", len(raw) == bh * stride,
              f"{len(raw)} != {bh * stride}")
        rows_ok = True
        for ry in (0, 1, 1365, 1999):
            row = raw[ry * stride:(ry + 1) * stride]
            if row[0] != 1:
                rows_ok = False
                break
            data = row[1:]
            decoded = bytearray(len(data))
            for i, v in enumerate(data):
                decoded[i] = (v + (decoded[i - 3] if i >= 3 else 0)) & 0xFF
            if decoded.hex() != str(doc.get(f"big8_row{ry}")):
                rows_ok = False
                break
        check(f"{label}_streaming_png_rows_exact_after_band_break", rows_ok,
              "a row decoded differently across the band boundary")

    check(f"{label}_jpeg_written", doc.get("jpeg_ok") is True, str(doc.get("jpeg_err")))
    check(f"{label}_jpeg_icc_flag", doc.get("jpeg_icc") is True, str(doc.get("jpeg_icc")))
    jpg_path = work / "out.jpg"
    if jpg_path.is_file():
        jb = jpg_path.read_bytes()
        check(f"{label}_jpeg_magic", jb[:2] == b"\xff\xd8" and jb[-2:] == b"\xff\xd9",
              jb[:4].hex())
        check(f"{label}_jpeg_app1_exif", b"Exif\x00\x00" in jb, "no APP1 Exif segment")
        check(f"{label}_jpeg_app2_icc", b"ICC_PROFILE\x00" in jb, "no APP2 ICC segment")
        jpeg_icc = parse_icc(jpeg_app2_to_icc(jb))
        check(f"{label}_jpeg_icc_profile_valid",
              jpeg_icc["acsp"] == b"acsp" and jpeg_icc["size"] == jpeg_icc["length"]
              and jpeg_icc["tag_count"] >= 9
              and abs(jpeg_icc["illuminant"][0] - 0.9642) < 1e-3
              and abs(jpeg_icc["illuminant"][2] - 0.8249) < 1e-3,
              f"acsp={jpeg_icc['acsp']!r} illum={jpeg_icc['illuminant']}")
        check(f"{label}_jpeg_icc_matches_png_icc",
              p16 is not None and jpeg_app2_to_icc(jb) == iccp_to_icc(p16["payloads"]["iCCP"]),
              "JPEG APP2 profile differs from the PNG iCCP profile")
        dims = None
        at = 2
        while at + 4 < len(jb):
            if jb[at] != 0xFF:
                break
            marker = jb[at + 1]
            seg_len = struct.unpack(">H", jb[at + 2:at + 4])[0]
            if marker in (0xC0, 0xC1, 0xC2):
                h_, w_ = struct.unpack(">HH", jb[at + 5:at + 9])
                dims = (w_, h_)
                break
            at += 2 + seg_len
        check(f"{label}_jpeg_dims", dims == (EXP_W, EXP_H), str(dims))

    check(f"{label}_tiff_fails_loud",
          doc.get("tiff_ok") is False and "UNSUPPORTED_EXPORT_FORMAT" in str(doc.get("tiff_err", "")),
          str(doc.get("tiff_err")))
    check(f"{label}_heif_fails_loud",
          doc.get("heif_ok") is False and "UNSUPPORTED_EXPORT_FORMAT" in str(doc.get("heif_err", "")),
          str(doc.get("heif_err")))
    check(f"{label}_gainmap_fails_loud",
          doc.get("gainmap_ok") is False
          and "UNSUPPORTED_EXPORT_FORMAT" in str(doc.get("gainmap_err", "")),
          str(doc.get("gainmap_err")))
    check(f"{label}_pq10_fails_loud",
          doc.get("pq10_ok") is False
          and "UNSUPPORTED_EXPORT_FORMAT" in str(doc.get("pq10_err", "")),
          str(doc.get("pq10_err")))
    check(f"{label}_custom_icc_needs_file",
          doc.get("custom_icc_ok") is False and "custom ICC" in str(doc.get("custom_icc_err", "")),
          str(doc.get("custom_icc_err")))
    check(f"{label}_detect_format",
          (doc.get("detect_png8"), doc.get("detect_png16"), doc.get("detect_jpeg"),
           doc.get("detect_tiff"), doc.get("detect_heic")) == (0, 1, 5, 3, 4),
          str([doc.get("detect_png8"), doc.get("detect_png16"), doc.get("detect_jpeg"),
               doc.get("detect_tiff"), doc.get("detect_heic")]))

    check(f"{label}_softproof_resolve_srgb",
          doc.get("sp_resolve_srgb_ok") is True and doc.get("sp_resolve_srgb_label") == "srgb",
          str(doc.get("sp_resolve_srgb_label")))
    check(f"{label}_softproof_identity_shape",
          doc.get("sp_identity_texels") == 33 ** 3 and abs(float(doc.get("sp_identity_first", 0))) < 1e-6
          and abs(float(doc.get("sp_identity_last", 0)) - 3.0) < 1e-4
          and doc.get("sp_identity_gamut") is False,
          f"{doc.get('sp_identity_texels')} {doc.get('sp_identity_first')} {doc.get('sp_identity_last')}")
    check(f"{label}_softproof_custom_resolves",
          doc.get("sp_resolve_custom_ok") is True, str(doc.get("sp_resolve_custom_file")))
    check(f"{label}_softproof_lut_fails_loud",
          doc.get("sp_build_custom_ok") is False
          and "SOFT_PROOF_UNSUPPORTED_ON_LINUX" in str(doc.get("sp_build_custom_err", "")),
          str(doc.get("sp_build_custom_err")))
    check(f"{label}_softproof_builtin_lut_fails_loud",
          doc.get("sp_build_builtin_ok") is False
          and "SOFT_PROOF_UNSUPPORTED_ON_LINUX" in str(doc.get("sp_build_builtin_err", "")),
          str(doc.get("sp_build_builtin_err")))
    check(f"{label}_softproof_missing_profile_typed",
          doc.get("sp_resolve_missing_ok") is False
          and "SOFT_PROOF_PROFILE_UNREADABLE" in str(doc.get("sp_resolve_missing_err", "")),
          str(doc.get("sp_resolve_missing_err")))

    check(f"{label}_cull_one_frame", doc.get("cull_count") == 1, str(doc.get("cull_count")))
    check(f"{label}_cull_decodes", doc.get("cull_ok") is True, str(doc.get("cull_error")))
    check(f"{label}_cull_backend_named",
          doc.get("cull_backend") in ("turbojpeg-jpeg", "libraw-thumb"), str(doc.get("cull_backend")))
    check(f"{label}_cull_thumb_dims",
          doc.get("cull_jpeg_ok") is True and doc.get("cull_thumb_w") == doc.get("cull_jpeg_w")
          and doc.get("cull_thumb_h") == doc.get("cull_jpeg_h"),
          f"{doc.get('cull_thumb_w')}x{doc.get('cull_thumb_h')}")
    check(f"{label}_cull_vision_fields_honest",
          doc.get("cull_face_count") == 0 and doc.get("cull_eyes_detected") == 0
          and doc.get("cull_eyes_closed") == 0 and abs(float(doc.get("cull_eye_conf", 1))) < 1e-6
          and abs(float(doc.get("cull_min_ear", 0)) - 1.0) < 1e-6
          and abs(float(doc.get("cull_horizon", 1))) < 1e-6
          and doc.get("cull_subject_box") is False and doc.get("cull_eyes_open") is True,
          "a Linux Vision field carries a value that was never measured")
    check(f"{label}_cull_measured_telemetry",
          doc.get("cull_has_dhash") is True and 0.0 < float(doc.get("cull_mean_luma", 0)) < 1.0
          and float(doc.get("cull_raw_sharpness", 0)) > 0.0
          and float(doc.get("cull_score", 0)) >= 0.0 and doc.get("cull_flag") in ("pick", "review", "reject"),
          f"focus={doc.get('cull_focus')} luma={doc.get('cull_mean_luma')}")
    check(f"{label}_cull_burst_id", doc.get("cull_burst") == "burst_001", str(doc.get("cull_burst")))
    try:
        cj = json.loads(str(doc.get("cull_json", "")))
        check(f"{label}_cull_json_shape",
              cj.get("ok") is True and cj.get("count") == 1
              and cj["items"][0]["backend"] == doc.get("cull_backend")
              and cj["summary"]["picks"] + cj["summary"]["reviews"] + cj["summary"]["rejects"] == 1,
              str(cj)[:200])
    except json.JSONDecodeError as exc:
        check(f"{label}_cull_json_shape", False, f"{exc}: {str(doc.get('cull_json'))[:200]}")
    try:
        rj = json.loads(str(doc.get("cull_report", "")))
        check(f"{label}_cull_report_shape",
              rj.get("ok") is True and rj.get("policy") == "p21-decisional-cull"
              and rj["items"][0]["flag"] == "review"
              and rj["items"][0]["keeper_score_1to10"] == 6.0
              and rj["pipeline"]["mode"] == "serial"
              and rj["items"][0]["is_burst_winner"] is True,
              str(rj)[:260])
    except json.JSONDecodeError as exc:
        check(f"{label}_cull_report_shape", False, f"{exc}: {str(doc.get('cull_report'))[:200]}")

    check(f"{label}_solve_auto_fails_loud",
          doc.get("solve_ok") is False
          and "MATCH_SOLVER_UNSUPPORTED_ON_LINUX" in str(doc.get("solve_err", "")),
          str(doc.get("solve_err")))
    check(f"{label}_solve_match_fails_loud",
          doc.get("match_ok") is False
          and "MATCH_SOLVER_UNSUPPORTED_ON_LINUX" in str(doc.get("match_err", "")),
          str(doc.get("match_err")))


def test_source_contract() -> None:
    cmake = read("CMakeLists.txt")
    makefile = read("Makefile")
    for rel in (*LINUX_TUS, *MAC_TUS, "src/core/raw_loader.h", "src/core/raster_mask_loader.h",
                "src/silicon/media_export.h", "src/silicon/icc_softproof.h",
                "src/core/scene_intel.h"):
        check(f"file_present_{Path(rel).name}", (ROOT / rel).is_file(), rel)

    for rel in LINUX_TUS:
        text = read(rel)
        suffix = Path(rel).name
        includes = "\n".join(line for line in text.splitlines() if line.strip().startswith("#include"))
        check(f"no_apple_includes_{suffix}",
              "#import" not in text and not any(h in includes for h in APPLE_HEADERS),
              includes[:200])
        check(f"no_banned_deps_{suffix}",
              not any(tok in includes.lower()
                      for tok in ("libpng", "png.h", "lcms", "colord", "dispatch/",
                                  "corefoundation", "iquartz"))
              and "dispatch_apply(" not in text)
        check(f"no_banned_models_{suffix}", all(tok not in text.lower() for tok in BANNED_MODELS))
        check(f"no_local_paths_{suffix}", all(n not in text for n in LOCAL_PATHS))

    raw_linux = read("src/core/raw_loader_linux.cpp")
    check("raw_linux_uses_vendored_libraw",
          "#include <libraw/libraw.h>" in raw_linux and "open_file" in raw_linux
          and "unpack_thumb" in raw_linux and "libraw_strerror" in raw_linux
          and "libraw.so" not in raw_linux)
    check("raw_linux_host_ownership",
          "std::malloc" in raw_linux and "std::free" in raw_linux
          and raw_linux.count("free_loaded_raw_host") >= 1
          and "loaded_raw_host_bytes" in raw_linux)
    check("raw_linux_preview_via_turbojpeg",
          "tjDecompress2" in raw_linux and "tjInitDecompress" in raw_linux)
    check("raw_linux_tiff_diagnosis",
          "tiff_scan_header" in raw_linux and "diagnose_raw_file" in raw_linux
          and "UNSUPPORTED_RAW_COMPRESSION" in raw_linux)

    mask_linux = read("src/core/raster_mask_loader_linux.cpp")
    check("mask_linux_zlib_png",
          "<zlib.h>" in mask_linux and "uncompress" in mask_linux
          and "crc32" in mask_linux and "paeth_predictor" in mask_linux)
    check("mask_linux_pfm_and_rotate",
          "parse_pfm_header" in mask_linux and "swap_f32_endian" in mask_linux
          and "resample_mask_bilinear_f32" in mask_linux
          and "rotate_upright_mask_to_sensor_f32" in mask_linux
          and "resolve_raster_mask_path" in mask_linux)

    export_linux = read("src/silicon/media_export_linux.cpp")
    check("export_linux_zlib_png_and_iccp_exif",
          "<zlib.h>" in export_linux and '"iCCP"' in export_linux and '"eXIf"' in export_linux
          and "compress2" in export_linux)
    check("export_linux_jpeg_turbo",
          "<turbojpeg.h>" in export_linux and "tjCompress2" in export_linux
          and "TJPF_RGBX" in export_linux and "Exif" in export_linux)
    check("export_linux_parallel_row_filter",
          "platform/platform_compat.h" in export_linux
          and "platform::parallel_for" in export_linux)
    check("export_linux_typed_unsupported_errors",
          export_linux.count("UNSUPPORTED_EXPORT_FORMAT") >= 4)
    check("export_linux_icc_descriptor_honest",
          "build_standard_icc" in export_linux and "Bradford" in export_linux
          and "acsp" in export_linux)
    icc_builder = export_linux.split("bool build_standard_icc(", 1)[1].split("\nstruct CachedIcc", 1)[0]
    check("export_linux_icc_tags_big_endian",
          "push_u32le" not in icc_builder and "push_u16le" not in icc_builder
          and "push_be32" in icc_builder and "push_be16" in icc_builder
          and "put_be32(out, 68," in icc_builder and "put_be32(out, 72," in icc_builder
          and "put_be32(out, 76," in icc_builder and "put_be32(out, 80," in icc_builder,
          "an ICC tag payload or the PCS illuminant is written little-endian / misplaced")
    check("export_linux_png_streams_not_buffers",
          "deflateInit(&zs" in export_linux and "write_chunk(fp, \"IDAT\"" in export_linux
          and "compressBound(uLong(filtered.size()))" not in export_linux
          and "rows_per_band" in export_linux)

    soft_linux = read("src/silicon/icc_softproof_linux.cpp")
    check("softproof_linux_surface",
          "softproof_resolve_target(" in soft_linux and "softproof_identity_lut(" in soft_linux
          and "softproof_build_lut(" in soft_linux and "softproof_clear_cache(" in soft_linux)
    check("softproof_linux_fails_loud",
          "SOFT_PROOF_UNSUPPORTED_ON_LINUX" in soft_linux and "lcms2" in soft_linux)

    scene_linux = read("src/core/scene_intel_linux.cpp")
    check("scene_linux_cull_portable",
          "compute_roi_rms_lap" in scene_linux and "compute_dhash_from_luma" in scene_linux
          and "format_cull_json" in scene_linux and "format_cull_report_json" in scene_linux
          and "extract_embedded_preview" in scene_linux)
    check("scene_linux_no_fake_vision",
          "VNDetect" not in scene_linux and "face_count" in scene_linux
          and "MATCH_SOLVER_UNSUPPORTED_ON_LINUX" in scene_linux)

    headers = {rel: read(rel) for rel in ("src/core/raw_loader.h", "src/core/raster_mask_loader.h",
                                          "src/silicon/media_export.h",
                                          "src/silicon/icc_softproof.h", "src/core/scene_intel.h")}
    for rel, text in headers.items():
        name = Path(rel).name
        outside = []
        depth = 0
        objc_depth = None
        for line in text.splitlines():
            stripped = line.strip()
            if stripped.startswith("#if"):
                depth += 1
                if "__OBJC__" in stripped:
                    objc_depth = depth
            elif stripped.startswith("#endif"):
                if objc_depth == depth:
                    objc_depth = None
                depth -= 1
            elif stripped.startswith(("#import", "#include")) and objc_depth is None:
                if any(h in stripped for h in APPLE_HEADERS) or stripped.startswith("#import"):
                    outside.append(stripped)
        check(f"header_no_apple_outside_objc_{name}", not outside, "; ".join(outside[:3]))
    check("raw_header_host_declarations",
          "bool load_raw_host(" in headers["src/core/raw_loader.h"]
          and "void free_loaded_raw_host(" in headers["src/core/raw_loader.h"]
          and "size_t loaded_raw_host_bytes(" in headers["src/core/raw_loader.h"])
    check("mask_header_host_declaration",
          "bool load_raster_mask_oriented_f32(" in headers["src/core/raster_mask_loader.h"])
    check("export_header_documents_linux_surface",
          "P28-B2" in headers["src/silicon/media_export.h"]
          and "UNSUPPORTED_EXPORT_FORMAT" in headers["src/silicon/media_export.h"])
    check("scene_header_documents_linux_cull",
          "P28-B2" in headers["src/core/scene_intel.h"]
          and "solve_match_look" in headers["src/core/scene_intel.h"])

    for rel in MAC_TUS:
        text = read(rel)
        check(f"macos_tu_untouched_surface_{Path(rel).name}",
              "#import <Foundation/Foundation.h>" in text or "#import <Metal/Metal.h>" in text
              or "#import <CoreGraphics/CoreGraphics.h>" in text,
              "the Apple Objective-C++ TU lost its framework imports")

    check("cmake_gates_five_mm_behind_apple",
          re.search(r"if\(APPLE\)\s*\n\s*set\(BT_P28B2_IO_SOURCES\s*\n(?:\s*src/\S+\n)+\s*\)", cmake) is not None
          and all(rel in cmake for rel in MAC_TUS) and all(rel in cmake for rel in LINUX_TUS)
          and re.search(r"else\(\)\s*\n\s*set\(BT_P28B2_IO_SOURCES\s*\n(?:\s*src/\S+_linux\.cpp\n)+\s*\)", cmake) is not None)
    check("cmake_uses_io_source_variable", "${BT_P28B2_IO_SOURCES}" in cmake)
    check("cmake_pins_no_fast_math_on_linux_io_tus",
          all(rel in cmake for rel in LINUX_TUS)
          and re.search(r"set_source_files_properties\((?:[^)]*)\)\s*\n\s*\S", cmake) is not None
          and all(rel in cmake.split('PROPERTIES COMPILE_OPTIONS "-fno-fast-math"')[0] for rel in LINUX_TUS))
    for variant in ("AMD GUI+CLI", "AMD CLI"):
        line = [l for l in cmake.splitlines() if l.strip().startswith(f"#   {variant}")]
        check(f"cmake_{variant.replace(' ', '_').lower()}_notes_coreml_off",
              bool(line) and "-DBT_ENABLE_COREML=OFF" in line[0],
              line[0] if line else "variant comment missing")
    check("makefile_wires_p28b_b2_suite",
          "tests/test_p28b_b2_portable_io.py" in makefile
          and "PY_SUITES_FAST" in makefile.split("tests/test_p28b_b2_portable_io.py")[0])


def ssh(host: str, cmd: str, stdin: bytes | None = None, timeout: int = 2400):
    return subprocess.run(["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=15", host, cmd],
                          input=stdin, capture_output=True, timeout=timeout)


REMOTE_DIR = "~/builds/blazingtable/b2-io"
SIMD_STUB = '''#pragma once
/// EXT: stand-in for the Apple SDK header <simd/simd.h>. src/core/types.h still routes
/// EXT: through src/metal/gpu_uniforms.h, which includes it unconditionally; that header is
/// EXT: outside P28-B2 ownership, and gpu_uniforms_portable.h already carries its own
/// EXT: portable vector types. Nothing from this file is used by the portable probe.
'''

BUILD_SCRIPT_HEAD = '''#!/bin/sh
set -e
cd "$(dirname "$0")/.."
if [ -z "$CXX" ]; then CXX=g++; fi
mkdir -p probe/obj
if [ ! -f libraw.a ]; then
  cat probe/libraw_sources.txt | xargs -P 12 -n 1 sh -c 'src="$0"; obj="probe/obj/$(echo "$src" | tr / _).o"; if [ ! -f "$obj" ]; then g++ -std=c++17 -O1 -w -DUSE_ZLIB -I third_party/libraw -c "$src" -o "$obj"; fi'
  ar rcs libraw.a probe/obj/third_party_libraw_*.o
fi
'''

BUILD_SCRIPT_LINK = '''$CXX -std=c++20 -O2 -fno-fast-math -Wall -Wextra -Wno-unused-parameter -Werror=uninitialized -I src -I support -I third_party/libraw probe/p28b2_probe.cpp '''


def build_remote_script() -> str:
    return (BUILD_SCRIPT_HEAD
            + BUILD_SCRIPT_LINK
            + " ".join((*LINUX_TUS, *PROBE_DEPS))
            + " libraw.a -lz -lturbojpeg -lcrypto -llz4 -pthread -o probe/p28b2_probe\n")


def test_live_linux(host: str) -> None:
    staging = Path(tempfile.mkdtemp(prefix="bt_p28b_b2_sync_"))
    try:
        probe_dir = staging / "probe"
        probe_dir.mkdir(parents=True)
        (probe_dir / "p28b2_probe.cpp").write_text(PROBE_SRC, encoding="utf-8")
        (probe_dir / "libraw_sources.txt").write_text(
            "\n".join(f"third_party/libraw/{rel}" for rel in libraw_sources()) + "\n",
            encoding="utf-8")
        (probe_dir / "build.sh").write_text(build_remote_script(), encoding="utf-8")
        support = staging / "support" / "simd"
        support.mkdir(parents=True)
        (support / "simd.h").write_text(SIMD_STUB, encoding="utf-8")
        fixtures = staging / "fixtures"
        write_fixtures(fixtures)

        proc = ssh(host, f"mkdir -p {REMOTE_DIR}/probe {REMOTE_DIR}/support {REMOTE_DIR}/fixtures")
        check("linux_ssh_reachable", proc.returncode == 0, (proc.stderr or b"").decode()[-300:])
        if proc.returncode != 0:
            return

        def push(paths: list[str], cwd: Path) -> None:
            tar = subprocess.run(["tar", "-czf", "-", "-C", str(cwd), *paths],
                                 capture_output=True, timeout=600)
            assert tar.returncode == 0, tar.stderr
            res = ssh(host, f"tar -xzf - -C {REMOTE_DIR}", stdin=tar.stdout)
            assert res.returncode == 0, (res.stderr or b"")[-400:]

        push(["src", "third_party/libraw"], ROOT)
        push(["probe", "support", "fixtures"], staging)

        proc = ssh(host, f"sh {REMOTE_DIR}/probe/build.sh", timeout=2400)
        body = ((proc.stdout or b"") + (proc.stderr or b"")).decode(errors="replace")
        check("linux_probe_compiles", proc.returncode == 0, body[-1200:])
        if proc.returncode != 0:
            return

        proc = ssh(host, f"ldd {REMOTE_DIR}/probe/p28b2_probe 2>&1 || true", timeout=300)
        ldd_text = (proc.stdout or b"").decode(errors="replace")
        hits = [lib for lib in FORBIDDEN_LIBS if lib in ldd_text]
        check("linux_probe_zero_forbidden_libs", not hits, f"{hits} :: {ldd_text[-300:]}")
        check("linux_probe_no_dynamic_libraw",
              "libraw.so" not in ldd_text and "libturbojpeg" in ldd_text, ldd_text[-300:])
        check("linux_probe_static_libraw_linked", "libraw.a" in build_remote_script())

        proc = ssh(host,
                   f"cd {REMOTE_DIR}/fixtures && {REMOTE_DIR}/probe/p28b2_probe "
                   f"{REMOTE_DIR}/fixtures/synthetic_bayer.dng {REMOTE_DIR}/fixtures",
                   timeout=600)
        out = (proc.stdout or b"").decode(errors="replace")
        err = (proc.stderr or b"").decode(errors="replace")
        check("linux_probe_runs", proc.returncode == 0, (err or out)[-600:])
        if proc.returncode != 0:
            return
        try:
            doc = json.loads(out.strip().splitlines()[-1])
        except (json.JSONDecodeError, IndexError) as exc:
            check("linux_probe_json", False, f"{exc}: {out[:300]}")
            return
        check("linux_probe_json", True)

        fetched = OUT_DIR / "linux"
        fetched.mkdir(parents=True, exist_ok=True)
        for name in ("out8.png", "out16.png", "out.jpg", "big8.png"):
            proc = ssh(host, f"base64 -w0 {REMOTE_DIR}/fixtures/{name}", timeout=300)
            if proc.returncode == 0 and proc.stdout:
                (fetched / name).write_bytes(base64.b64decode(proc.stdout))
        evaluate_probe(doc, fetched, "linux")
    finally:
        shutil.rmtree(staging, ignore_errors=True)


def main() -> int:
    parser = argparse.ArgumentParser(description="P28-B2 portable I/O contract probe")
    parser.add_argument("--live-linux", action="store_true",
                        help="also sync, compile and run the probe on a Linux host over ssh")
    parser.add_argument("--host", default="catherine", help="ssh host for --live-linux")
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    test_source_contract()
    work = OUT_DIR / "host"
    write_fixtures(work)
    probe, detail = compile_local_probe(work)
    check("host_probe_compiles", probe is not None, detail)
    if probe is not None:
        hits = forbidden_link_hits(probe)
        check("host_probe_zero_forbidden_libs", not hits, ", ".join(hits))
        check_probe_locally(probe, work, "host")
    if args.live_linux:
        test_live_linux(args.host)
    print(f"\nP28-B2 portable I/O: {PASS} passed, {FAIL} failed", flush=True)
    return 0 if FAIL == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
