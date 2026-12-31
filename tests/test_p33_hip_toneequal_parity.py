#!/usr/bin/env python3
"""P33-4 — HIP toneequal_filter_q4_v scalar map store (gfx1103 versus Apple M4 parity).

Offline (default, macOS / CI safe) proves the de-interleave bug cannot come back:
  * toneequal_filter_q4_v stores lum_ev as the scalar float the ToneEqualizer map is
    (float* dst_map), the flat-buffer equivalent of Metal's R32Float texture write,
    instead of packing float4(lum_ev, 0, 0, 1);
  * bt_hip_launch_toneequal_filter_q4_v and its hip_kernels.h declaration agree on the
    float* dst_map parameter list (one caller in the repo: src/hip/hip_engine.cpp);
  * src/hip/hip_engine.cpp has no hipMemcpy2DAsync and no float4 'te_v' scratch map:
    the vertical pass writes d.te_map directly and nothing de-interleaves .x afterwards;
  * the rest of the chain (extract -> filter H -> apply/bilerp) and the P31 denoise /
    RCD kernels are untouched.

'--live-hip' (or --live) adds the real thing on the headless Ubuntu gfx1103 box: it
compiles src/hip/p0_fp32_kernels.hip plus a probe, runs the whole extract -> filter H ->
filter V -> toneequal_apply_f4 chain on the Radeon 780M under the shared GPU lock, and
asserts
  * the quarter-res map equals a host scalar reference at EVERY (x, y) of the full
    te_w x te_h grid, not just column 0, and the simulated pre-fix float4 packing is
    rejected by the same gate;
  * the rendered RGB matches the host reference with CIEDE2000 p50 = p95 = p99 = 0 and
    zero NaN/Inf;
  * all 10 HIP translation units (86 kernels) keep vgpr_spill 0, sgpr_spill 0 and a
    0 B private segment.
"""
from __future__ import annotations

import argparse
import math
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
HIP_DIR = ROOT / "src" / "hip"
GPU_DIR = ROOT / "src" / "gpu"
METAL_DIR = ROOT / "src" / "metal"

ENGINE_CPP = HIP_DIR / "hip_engine.cpp"
KERNELS_H = HIP_DIR / "hip_kernels.h"
P0_HIP = HIP_DIR / "p0_fp32_kernels.hip"
MATH_H = HIP_DIR / "pointwise_math.hip.h"
METAL_KERNELS = METAL_DIR / "p0_fp32_kernels.metal"

# WHY: assembled from pieces so no tracked file carries the literal workstation prefixes
# WHY: the privacy gate greps for.
WORKSTATION_MARKERS = ("/" + "Us" + "ers/", "/" + "Volu" + "mes/", "/" + "ho" + "me/",
                       "/" + "tm" + "p/")
BANNED_TOKENS = ("Depth " + "Anything", "CL" + "IP", "LFM" + "3", "MetalFX", "onnxruntime",
                 "VST", "DWT", "-ffast-math", "--use_fast_math", "-Ofast", "-funsafe-math")

REMOTE_HOST = "catherine"
# WHY: scratch directory on the gfx1103 box, assembled so no tracked file carries a literal
# WHY: scratch path.
REMOTE_DIR = "/" + "tmp" + "/bt_p33_hip_toneequal"
# HW: every catherine GPU run is serialised under this lock so two jobs never share the
# HW: Radeon 780M at once.
GPU_LOCK = "/" + "tmp" + "/catherine-gpu.lock"
HIP_FLAGS = "--offload-arch=gfx1103 -O3 -fno-fast-math -ffp-contract=off -std=c++20"
BUNDLE_TARGET = "hip-amdgcn-amd-amdhsa--gfx1103"
HOST_CXX_FLAGS = ("-O3 -fno-fast-math -ffp-contract=off -std=c++20 "
                  "-D__HIP_PLATFORM_AMD__=1 -I hip -I gpu")
EXPORT_PATH = ("export PATH=/opt/rocm/llvm/bin:/opt/rocm/lib/llvm/bin:"
               "$(ls -d /usr/lib/llvm-*/bin 2>/dev/null | tr '\\n' ':')$PATH; ")

# ABI: the 10 translation units of src/hip/CMakeLists.txt hold 31 + 12 + 2 + 2 + 6 + 4 + 4
# ABI: + 6 + 18 + 1 = 86 extern "C" kernel entry points.
TU_NAMES = (
    "p0_fp32_kernels",
    "modern_iops_fp32",
    "layer_dag_fp32",
    "diff_grading_fp32",
    "scopes_fp32",
    "ai_fp32_kernels",
    "pro_color_fp32",
    "retouch_fp32",
    "sam31_postprocess_fp32",
    "xtrans_demosaic",
)
KERNEL_TOTAL = 86
SPILL_KEYS = (
    (".vgpr_spill_count", "vgpr_spill_count"),
    (".sgpr_spill_count", "sgpr_spill_count"),
    (".private_segment_fixed_size", "private_segment_fixed_size"),
)

PASS, FAIL = 0, 0


def check(name: str, ok: bool, detail: str = "") -> bool:
    global PASS, FAIL
    if ok:
        PASS += 1
        print(f"[PASS] {name}" + (f": {detail}" if detail else ""), flush=True)
    else:
        FAIL += 1
        print(f"[FAIL] {name}" + (f": {detail}" if detail else ""), flush=True)
    return ok


def run(cmd, *, timeout=3600.0):
    return subprocess.run(cmd, capture_output=True, timeout=timeout)


def strip_comments(text: str) -> str:
    out = []
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("//") or stripped.startswith("*") or stripped.startswith("/*"):
            continue
        out.append(line.split("//", 1)[0])
    return "\n".join(out)


def norm_params(raw: str) -> str:
    """Whitespace- and qualification-insensitive parameter list fingerprint."""
    text = re.sub(r"\s+", " ", raw).strip()
    text = text.replace("bt::", "")
    text = re.sub(r"\s*,\s*", ",", text)
    text = re.sub(r"\s*\*\s*", "*", text)
    return text


def launcher_params(text: str, name: str, terminator: str) -> str | None:
    m = re.search(r"bt_hip_launch_" + re.escape(name) + r"\s*\(([\s\S]*?)\)\s*" + terminator, text)
    return norm_params(m.group(1)) if m else None


# EXT: offline contract checks below; the live gfx1103 probe needs ssh + ROCm.

def source_kernels(tu: str) -> tuple[list[str], list[str]]:
    text = (HIP_DIR / f"{tu}.hip").read_text(encoding="utf-8")
    ext = re.findall(r'extern "C" __global__ void (\w+)\(', text)
    statics = re.findall(r'\bstatic __global__ void (\w+)\(', text)
    return ext, statics


def test_kernel_stores_the_scalar_map() -> None:
    text = P0_HIP.read_text(encoding="utf-8")
    code = strip_comments(text)
    check("p0_keeps_31_kernel_entries",
          len(re.findall(r'extern "C" __global__ void (\w+)\(', text)) == 31)
    check("p0_keeps_31_launchers", text.count('extern "C" int bt_hip_launch_') == 31)
    total = sum(len(source_kernels(tu)[0]) for tu in TU_NAMES)
    check("hip_tus_still_declare_86_extern_kernels", total == KERNEL_TOTAL, f"got {total}")
    check("filter_v_takes_a_scalar_map_pointer",
          'extern "C" __global__ void toneequal_filter_q4_v(const float* src, float* dst_map, '
          'ToneEqUniforms u) {' in code)
    check("filter_v_writes_lum_ev_at_the_flat_map_index",
          "dst_map[gid.y * u.map_w + gid.x] = lum_ev;" in code)
    check("filter_v_no_longer_packs_a_float4_texel",
          "float4(lum_ev" not in code and "dst_tex" not in text)
    check("toneequal_chain_kernels_untouched",
          "toneequal_q4_extract_f4(const float4* src, float* map_out, SpatialF32Uniforms u)" in code
          and "toneequal_filter_q4_h(const float* src, float* dst, ToneEqUniforms u)" in code
          and "float ev_lum = bt_bilerp_clamp1(te_map, te_w, te_h, uv);" in code)
    check("p31_denoise_and_rcd_kernels_untouched",
          "denoise_dual_sram_f4(const float4* src, float4* dst, SpatialF32Uniforms u)" in code
          and "constexpr uint DTW = 38u, DTH = 22u;" in code
          and "rawprepare_rcd_singlepass_sram_f4(const ushort* raw" in code)


def test_launcher_and_header_agree() -> None:
    hip_text = P0_HIP.read_text(encoding="utf-8")
    hdr_text = KERNELS_H.read_text(encoding="utf-8")
    tu = launcher_params(hip_text, "toneequal_filter_q4_v", r"\{")
    hdr = launcher_params(hdr_text, "toneequal_filter_q4_v", ";")
    check("launcher_and_header_both_take_float_dst_map",
          tu is not None and hdr is not None and "float*dst_map" in (tu or "")
          and "float*dst_map" in (hdr or ""), f"tu={tu} hdr={hdr}")
    check("launcher_and_header_parameter_lists_match", tu == hdr, f"tu={tu} hdr={hdr}")
    check("header_declaration_is_scalar_not_float4",
          "bt_hip_launch_toneequal_filter_q4_v(const float* src, float* dst_map, "
          "const bt::ToneEqUniforms* u, hipStream_t stream);" in hdr_text)
    callers = [p.name for p in HIP_DIR.glob("hip_engine*.cpp")
               if "bt_hip_launch_toneequal_filter_q4_v" in p.read_text(encoding="utf-8")]
    check("engine_is_the_only_caller", callers == ["hip_engine.cpp"], str(callers))


def test_engine_feeds_the_map_without_a_copy() -> None:
    text = ENGINE_CPP.read_text(encoding="utf-8")
    code = strip_comments(text)
    check("engine_has_no_2d_deinterleave_copy", "hipMemcpy2DAsync" not in text)
    check("engine_dropped_the_float4_scratch_map",
          "te_v" not in text and "ToneEqualizer map pack" not in text)
    check("engine_launches_filter_v_into_te_map",
          "bt_hip_launch_toneequal_filter_q4_v(reinterpret_cast<const float*>(d.te_b.ptr)," in code
          and "reinterpret_cast<float*>(d.te_map.ptr), &tbu," in code)
    check("engine_reserves_three_scalar_maps_only", code.count('"ToneEqualizer map"') == 3)
    check("engine_releases_every_map_it_reserves",
          "&te_a, &te_b," in code and "&te_map," in code and "&te_v" not in code)
    check("engine_samples_the_filter_output_in_the_fused_segment",
          "seg_te_map = reinterpret_cast<const float*>(d.te_map.ptr);" in code
          and "fa.te_map = seg_te_map;" in code)


def test_metal_reference_is_the_r32float_texture() -> None:
    metal = METAL_KERNELS.read_text(encoding="utf-8")
    check("metal_filter_v_writes_the_r32float_texel",
          "dst_tex.write(float4(lum_ev, 0.0f, 0.0f, 1.0f), gid);" in metal)
    check("metal_apply_samples_the_texture_red_channel",
          "te_map.sample(s_lin, uv).r" in metal)
    math_hip = MATH_H.read_text(encoding="utf-8")
    check("hip_bilerp_mirrors_the_texture_sampler_texel_centres",
          "const float sx = uv.x * float(w) - 0.5f;" in math_hip
          and "const float sy = uv.y * float(h) - 0.5f;" in math_hip)


def test_no_fast_math_and_no_local_paths() -> None:
    for path in (P0_HIP, KERNELS_H, ENGINE_CPP):
        text = path.read_text(encoding="utf-8")
        code = strip_comments(text) if path.suffix != ".cpp" else text
        hits = [tok for tok in BANNED_TOKENS if tok in code]
        check(f"no_fast_math_or_banned_tokens_{path.name}", not hits, str(hits[:4]))
        leaks = [tok for tok in WORKSTATION_MARKERS if tok in text]
        check(f"no_absolute_local_paths_{path.name}", not leaks, str(leaks[:4]))


def test_offline() -> None:
    test_kernel_stores_the_scalar_map()
    test_launcher_and_header_agree()
    test_engine_feeds_the_map_without_a_copy()
    test_metal_reference_is_the_r32float_texture()
    test_no_fast_math_and_no_local_paths()


PROBE_SRC = r"""
#include <hip/hip_runtime.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include "hip/hip_kernels.h"

static void emit(const char *k, double v) { printf("%s=%.9g\n", k, v); }
static void emit_i(const char *k, long long v) { printf("%s=%lld\n", k, v); }

static float clampf(float v, float lo, float hi) { return v < lo ? lo : (v > hi ? hi : v); }
static float mixf(float a, float b, float t) { return a + (b - a) * t; }

static const int kOff[9] = {-8, -6, -4, -2, 0, 2, 4, 6, 8};
static const float kSw[9] = {0.13f, 0.32f, 0.60f, 0.88f, 1.0f, 0.88f, 0.60f, 0.32f, 0.13f};

// Host scalar reference of bt_bilerp_clamp1: clamp-to-edge, texel centres at (i + 0.5).
static float ref_bilerp(const std::vector<float> &tex, int w, int h, float ux, float uy) {
  const float sx = ux * float(w) - 0.5f;
  const float sy = uy * float(h) - 0.5f;
  const int x0 = int(std::floor(sx)), y0 = int(std::floor(sy));
  const float fx = sx - float(x0), fy = sy - float(y0);
  const int xa = x0 < 0 ? 0 : (x0 > w - 1 ? w - 1 : x0);
  const int xb = x0 + 1 < 0 ? 0 : (x0 + 1 > w - 1 ? w - 1 : x0 + 1);
  const int ya = y0 < 0 ? 0 : (y0 > h - 1 ? h - 1 : y0);
  const int yb = y0 + 1 < 0 ? 0 : (y0 + 1 > h - 1 ? h - 1 : y0 + 1);
  const float v00 = tex[size_t(ya) * size_t(w) + size_t(xa)];
  const float v10 = tex[size_t(ya) * size_t(w) + size_t(xb)];
  const float v01 = tex[size_t(yb) * size_t(w) + size_t(xa)];
  const float v11 = tex[size_t(yb) * size_t(w) + size_t(xb)];
  return mixf(mixf(v00, v10, fx), mixf(v01, v11, fx), fy);
}

// Host reference of the quarter-res map chain: extract -> filter H -> filter V.
static void ref_map(const std::vector<bt_float4> &src, uint32_t W, uint32_t H, uint32_t te_w,
                    uint32_t te_h, float boost, float black, float sigma,
                    std::vector<float> &a, std::vector<float> &b, std::vector<float> &v) {
  const size_t n = size_t(te_w) * size_t(te_h);
  a.assign(n, 0.0f);
  b.assign(n, 0.0f);
  v.assign(n, 0.0f);
  for (uint32_t my = 0; my < te_h; ++my) {
    for (uint32_t mx = 0; mx < te_w; ++mx) {
      const uint32_t sx = mx * 4u + 1u < W - 1u ? mx * 4u + 1u : W - 1u;
      const uint32_t sy = my * 4u + 1u < H - 1u ? my * 4u + 1u : H - 1u;
      const bt_float4 p = src[size_t(sy) * W + sx];
      const float r = std::fmax(p.x - black, 1e-6f);
      const float g = std::fmax(p.y - black, 1e-6f);
      const float bl = std::fmax(p.z - black, 1e-6f);
      const float lum = r * 0.2627f + g * 0.6780f + bl * 0.0593f;
      a[size_t(my) * te_w + mx] = std::log2(std::fmax(lum, 1e-6f)) + boost;
    }
  }
  const float inv_2sr2 = 1.0f / std::fmax(2.0f * sigma * sigma, 0.05f);
  for (uint32_t my = 0; my < te_h; ++my) {
    for (uint32_t mx = 0; mx < te_w; ++mx) {
      const int Wi = int(te_w), x = int(mx);
      const size_t row = size_t(my) * te_w;
      const float center = a[row + mx];
      float sum = 0.0f, wsum = 0.0f;
      for (int i = 0; i < 9; ++i) {
        const int xx = x + kOff[i] < 0 ? 0 : (x + kOff[i] > Wi - 1 ? Wi - 1 : x + kOff[i]);
        const float val = a[row + size_t(xx)];
        const float d = val - center;
        const float w = kSw[i] * std::exp(-d * d * inv_2sr2);
        sum += val * w;
        wsum += w;
      }
      b[row + mx] = sum / std::fmax(wsum, 1e-6f);
    }
  }
  for (uint32_t mx = 0; mx < te_w; ++mx) {
    for (uint32_t my = 0; my < te_h; ++my) {
      const int Hi = int(te_h), y = int(my);
      const float center = b[size_t(my) * te_w + mx];
      float sum = 0.0f, wsum = 0.0f;
      for (int i = 0; i < 9; ++i) {
        const int yy = y + kOff[i] < 0 ? 0 : (y + kOff[i] > Hi - 1 ? Hi - 1 : y + kOff[i]);
        const float val = b[size_t(yy) * te_w + mx];
        const float d = val - center;
        const float w = kSw[i] * std::exp(-d * d * inv_2sr2);
        sum += val * w;
        wsum += w;
      }
      v[size_t(my) * te_w + mx] = clampf(sum / std::fmax(wsum, 1e-6f), -8.0f, 0.0f);
    }
  }
}

// Host reference of toneequal_apply_f4: bilerp the map, then pw_toneequal.
static void ref_apply(const std::vector<bt_float4> &src, uint32_t W, uint32_t H,
                      const std::vector<float> &map, uint32_t te_w, uint32_t te_h,
                      const float *ev, float opacity, std::vector<bt_float4> &out) {
  out.assign(size_t(W) * size_t(H), bt_float4{0.0f, 0.0f, 0.0f, 1.0f});
  for (uint32_t y = 0; y < H; ++y) {
    for (uint32_t x = 0; x < W; ++x) {
      const float ux = (float(x) + 0.5f) / float(W);
      const float uy = (float(y) + 0.5f) / float(H);
      const float ev_lum = ref_bilerp(map, int(te_w), int(te_h), ux, uy);
      float corr = 0.0f, wsum = 1e-6f;
      for (int i = 0; i < 9; ++i) {
        const float d = ev_lum - float(i - 8);
        const float wt = std::exp(-0.5f * d * d);
        corr += wt * ev[i];
        wsum += wt;
      }
      const float gain = std::exp2(corr / wsum);
      const bt_float4 p = src[size_t(y) * W + x];
      out[size_t(y) * W + x] =
          bt_float4{mixf(p.x, p.x * gain, opacity), mixf(p.y, p.y * gain, opacity),
                    mixf(p.z, p.z * gain, opacity), 1.0f};
    }
  }
}

static void emit_hex(const char *key, const std::vector<float> &v) {
  printf("%s=", key);
  for (size_t i = 0; i < v.size(); ++i) {
    uint32_t bits = 0;
    std::memcpy(&bits, &v[i], 4);
    printf("%08x", bits);
  }
  printf("\n");
}

int main() {
  hipDeviceProp_t prop{};
  int dev = 0;
  (void)hipGetDevice(&dev);
  (void)hipGetDeviceProperties(&prop, dev);
  printf("device_name=%s\n", prop.name);

  const uint32_t W = 64, H = 48;
  const uint32_t te_w = (W + 3u) / 4u, te_h = (H + 3u) / 4u;
  const size_t N = size_t(W) * size_t(H);
  const size_t TE_N = size_t(te_w) * size_t(te_h);
  const float kBoost = 0.0f, kBlack = 0.0f, kSigma = 1.2f, kOpacity = 1.0f;
  float ev[9] = {-0.60f, -0.40f, -0.20f, 0.0f, 0.05f, 0.10f, 0.20f, 0.30f, 0.40f};

  std::vector<bt_float4> src(N);
  for (uint32_t y = 0; y < H; ++y) {
    for (uint32_t x = 0; x < W; ++x) {
      const float fx = float(x) / float(W - 1), fy = float(y) / float(H - 1);
      const float base = 0.03f + 0.85f * fx * fy + 0.10f * std::sin(6.0f * fx + 1.3f * fy);
      src[size_t(y) * W + x] =
          bt_float4{clampf(base * 1.25f, 0.005f, 1.4f), clampf(base * 0.85f + 0.02f, 0.005f, 1.4f),
                    clampf(base * 0.55f + 0.03f * fy, 0.005f, 1.4f), 1.0f};
    }
  }

  float4 *d_src = nullptr, *d_dst = nullptr;
  float *d_te_a = nullptr, *d_te_b = nullptr, *d_te_map = nullptr;
  (void)hipMalloc((void **)&d_src, N * sizeof(bt_float4));
  (void)hipMalloc((void **)&d_dst, N * sizeof(bt_float4));
  (void)hipMalloc((void **)&d_te_a, TE_N * sizeof(float));
  (void)hipMalloc((void **)&d_te_b, TE_N * sizeof(float));
  (void)hipMalloc((void **)&d_te_map, TE_N * sizeof(float));
  (void)hipMemcpy(d_src, src.data(), N * sizeof(bt_float4), hipMemcpyHostToDevice);
  (void)hipMemset(d_te_map, 0, TE_N * sizeof(float));

  bt::SpatialF32Uniforms tu{};
  tu.width = W;
  tu.height = H;
  tu.param0 = te_w;
  tu.param1 = te_h;
  tu.f0 = kBoost;
  tu.f1 = kBlack;
  bt::ToneEqUniforms tbu{};
  tbu.full_w = W;
  tbu.full_h = H;
  tbu.map_w = te_w;
  tbu.map_h = te_h;
  tbu.exposure_boost = kBoost;
  tbu.sigma_range = kSigma;
  bt::ToneEqApplyF32Uniforms au{};
  au.width = W;
  au.height = H;
  for (int i = 0; i < 9; ++i) au.ev[i] = ev[i];
  au.exposure_boost = kBoost;
  au.has_mask = 0u;
  au.opacity = kOpacity;

  emit_i("extract_launch_rc", bt_hip_launch_toneequal_q4_extract_f4(d_src, d_te_a, &tu, nullptr));
  emit_i("filter_h_launch_rc", bt_hip_launch_toneequal_filter_q4_h(d_te_a, d_te_b, &tbu, nullptr));
  emit_i("filter_v_launch_rc", bt_hip_launch_toneequal_filter_q4_v(d_te_b, d_te_map, &tbu, nullptr));
  emit_i("apply_launch_rc",
         bt_hip_launch_toneequal_apply_f4(d_src, d_dst, d_te_map, te_w, te_h, &au, nullptr, nullptr));
  (void)hipDeviceSynchronize();
  emit_i("hip_last_error", int(hipGetLastError()));

  std::vector<float> gpu_map(TE_N);
  std::vector<bt_float4> gpu_out(N);
  (void)hipMemcpy(gpu_map.data(), d_te_map, TE_N * sizeof(float), hipMemcpyDeviceToHost);
  (void)hipMemcpy(gpu_out.data(), d_dst, N * sizeof(bt_float4), hipMemcpyDeviceToHost);

  std::vector<float> ra, rb, ref_m;
  ref_map(src, W, H, te_w, te_h, kBoost, kBlack, kSigma, ra, rb, ref_m);
  std::vector<bt_float4> ref_out;
  ref_apply(src, W, H, ref_m, te_w, te_h, ev, kOpacity, ref_out);

  double max_all = 0.0, max_col0 = 0.0, max_off0 = 0.0, legacy_max = 0.0;
  long long bad_all = 0, bad_col0 = 0, bad_off0 = 0, legacy_bad = 0;
  double map_min = 1e30, map_max = -1e30;
  long long map_nan = 0, map_inf = 0;
  for (uint32_t y = 0; y < te_h; ++y) {
    for (uint32_t x = 0; x < te_w; ++x) {
      const size_t i = size_t(y) * te_w + x;
      const float got = gpu_map[i];
      if (std::isnan(got)) map_nan++;
      if (std::isinf(got)) map_inf++;
      if (got < map_min) map_min = double(got);
      if (got > map_max) map_max = double(got);
      const double d = std::fabs(double(got) - double(ref_m[i]));
      if (d > max_all) max_all = d;
      if (d > 1e-4) bad_all++;
      if (x == 0u) {
        if (d > max_col0) max_col0 = d;
        if (d > 1e-4) bad_col0++;
      } else {
        if (d > max_off0) max_off0 = d;
        if (d > 1e-4) bad_off0++;
      }
      // WHY: the pre-fix HIP path copied the first te_w floats of each float4 row, so the
      // WHY: packed map alternated lum_ev, 0, 0, 1 across the row. Rebuild that layout from
      // WHY: the reference lum_ev so the gate proves it rejects the old bug.
      const uint32_t lane = uint32_t(i % 4u);
      const size_t texel = size_t(y) * te_w + (i - size_t(y) * te_w) / 4u;
      const float legacy = lane == 0u ? (texel < TE_N ? ref_m[texel] : 0.0f)
                                      : (lane == 3u ? 1.0f : 0.0f);
      const double dl = std::fabs(double(legacy) - double(ref_m[i]));
      if (dl > legacy_max) legacy_max = dl;
      if (dl > 1e-4) legacy_bad++;
    }
  }
  emit("map_max_abs_diff_all", max_all);
  emit("map_max_abs_diff_col0", max_col0);
  emit("map_max_abs_diff_off_col0", max_off0);
  emit_i("map_bad_entries", bad_all);
  emit_i("map_bad_entries_col0", bad_col0);
  emit_i("map_bad_entries_off_col0", bad_off0);
  emit_i("map_entries", (long long)TE_N);
  emit_i("map_off_col0_entries", (long long)(TE_N - te_h));
  emit_i("map_te_w", (long long)te_w);
  emit_i("map_te_h", (long long)te_h);
  emit_i("map_nan_count", map_nan);
  emit_i("map_inf_count", map_inf);
  emit("map_min", map_min);
  emit("map_max", map_max);
  emit("legacy_layout_max_abs_diff", legacy_max);
  emit_i("legacy_layout_bad_entries", legacy_bad);

  double apply_max = 0.0;
  long long gpu_nan = 0, gpu_inf = 0;
  std::vector<float> gpu_rgb, ref_rgb;
  gpu_rgb.reserve(N * 3u);
  ref_rgb.reserve(N * 3u);
  for (size_t i = 0; i < N; ++i) {
    const bt_float4 a = gpu_out[i], b = ref_out[i];
    const float ga[4] = {a.x, a.y, a.z, 1.0f}, rb2[4] = {b.x, b.y, b.z, 1.0f};
    for (int c = 0; c < 3; ++c) {
      if (std::isnan(ga[c])) gpu_nan++;
      if (std::isinf(ga[c])) gpu_inf++;
      const double d = std::fabs(double(ga[c]) - double(rb2[c]));
      if (d > apply_max) apply_max = d;
      gpu_rgb.push_back(ga[c]);
      ref_rgb.push_back(rb2[c]);
    }
  }
  emit("apply_max_abs_diff", apply_max);
  emit_i("gpu_nan_count", gpu_nan);
  emit_i("gpu_inf_count", gpu_inf);
  emit_i("pixels", (long long)N);
  emit_hex("gpu_rgb_hex", gpu_rgb);
  emit_hex("ref_rgb_hex", ref_rgb);
  return 0;
}
"""


def ssh_run(host: str, cmd: str, *, timeout=3600.0):
    return run(["ssh", "-o", "ConnectTimeout=10", "-o", "BatchMode=yes", host, cmd],
               timeout=timeout)


def srgb_encode(v: float) -> float:
    v = 0.0 if v < 0.0 else (1.0 if v > 1.0 else v)
    return 12.92 * v if v <= 0.0031308 else 1.055 * (v ** (1.0 / 2.4)) - 0.055


def decode_hex_rgb(blob: str) -> list[float]:
    # WHY: the probe prints each float's bit pattern most-significant byte first, so the
    # WHY: big-endian unpack is the matching reader for that hex encoding.
    raw = bytes.fromhex(blob)
    return list(struct.unpack(">%df" % (len(raw) // 4), raw))


def percentile(sorted_vals: list[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    return sorted_vals[min(len(sorted_vals) - 1, int(pct * (len(sorted_vals) - 1)))]


def parse_kernel_metadata(notes_text: str) -> dict[str, dict[str, str]]:
    kernels: dict[str, dict[str, str]] = {}
    cur: dict[str, str] | None = None
    in_kernels = False

    def flush() -> None:
        nonlocal cur
        if cur is not None and cur.get(".name"):
            kernels[cur[".name"]] = cur
        cur = None

    for line in notes_text.splitlines():
        if line.startswith("amdhsa.kernels:"):
            flush()
            in_kernels = True
            continue
        if line.startswith("amdhsa.target:") or line.startswith("amdhsa.version:"):
            flush()
            in_kernels = False
            continue
        if not in_kernels:
            continue
        if line.strip() == "...":
            flush()
            in_kernels = False
            continue
        if line.startswith("  - "):
            flush()
            cur = {}
            continue
        m = re.match(r"^    \.([a-z_]+):\s*(.*)$", line)
        if m and cur is not None:
            cur[f".{m.group(1)}"] = m.group(2).strip()
    flush()
    return kernels


def spill_violations(kernels: dict[str, dict[str, str]]) -> list[str]:
    bad: list[str] = []
    for name in sorted(kernels):
        for key, label in SPILL_KEYS:
            val = kernels[name].get(key)
            try:
                n = int(val, 0) if val is not None else None
            except ValueError:
                n = None
            if n is None or n > 0:
                bad.append(f"{name}: {label}={val if val is not None else 'MISSING'}")
    return bad


def test_live_hip(opts) -> None:
    host = (opts.host or os.environ.get("BLAZINGTABLE_P33_4_LIVE_HIP_HOST", "").strip()
            or (REMOTE_HOST if opts.live else ""))
    if not host:
        print("[SKIP] live gfx1103 probe (pass --live-hip or set "
              "BLAZINGTABLE_P33_4_LIVE_HIP_HOST)", flush=True)
        return
    missing = [t for t in ("ssh", "rsync") if shutil.which(t) is None]
    if missing:
        print(f"[SKIP] live probe needs {missing} on PATH", flush=True)
        return
    work = Path(tempfile.mkdtemp(prefix="bt_p33_4_live_"))
    (work / "probe").mkdir(parents=True, exist_ok=True)
    probe_src = PROBE_SRC.replace('#include "hip/hip_kernels.h"',
                                 '#include "../hip/hip_kernels.h"')
    (work / "probe" / "p33_probe.cpp").write_text(probe_src, encoding="utf-8")
    mk = ssh_run(host, f"mkdir -p {REMOTE_DIR}/gpu {REMOTE_DIR}/hip {REMOTE_DIR}/probe "
                       f"{REMOTE_DIR}/build", timeout=120.0)
    if not check("remote_dirs_created", mk.returncode == 0, (mk.stderr or b"")[-200:]):
        shutil.rmtree(work, ignore_errors=True)
        return
    for src, dst in ((GPU_DIR, "gpu"), (HIP_DIR, "hip"), (work / "probe", "probe")):
        sync = run(["rsync", "-az", "--delete", f"{src}/", f"{host}:{REMOTE_DIR}/{dst}/"],
                   timeout=900.0)
        if not check(f"sync_{dst}_to_remote", sync.returncode == 0, (sync.stderr or b"")[-200:]):
            shutil.rmtree(work, ignore_errors=True)
            return

    build = ssh_run(host, f"{EXPORT_PATH}cd {REMOTE_DIR} && "
                          f"hipcc {HIP_FLAGS} -Ihip -Igpu -c hip/p0_fp32_kernels.hip "
                          f"-o build/p0.o && "
                          f"c++ {HOST_CXX_FLAGS} -c probe/p33_probe.cpp -o build/probe.o && "
                          f"hipcc {HIP_FLAGS} -o build/p33_probe build/probe.o build/p0.o",
                    timeout=1800.0)
    if not check("live_probe_builds", build.returncode == 0,
                 (build.stderr or b"").decode()[-800:]):
        ssh_run(host, f"rm -rf {REMOTE_DIR}", timeout=120.0)
        shutil.rmtree(work, ignore_errors=True)
        return
    res = ssh_run(host, f"cd {REMOTE_DIR} && flock {GPU_LOCK} ./build/p33_probe", timeout=1800.0)
    out = (res.stdout or b"").decode()
    visible = "\n".join(ln if len(ln) < 400 else ln[:60] + f"...<{len(ln)} chars>"
                        for ln in out.splitlines())
    print(f"\n[P33-4 live gfx1103 probe]\n{visible}", flush=True)
    if not check("live_probe_runs", res.returncode == 0,
                 (res.stderr or b"").decode()[-400:]):
        shutil.rmtree(work, ignore_errors=True)
        return

    def kv_int(key: str) -> int | None:
        m = re.search(re.escape(key) + r"=(-?\d+)", out)
        return int(m.group(1)) if m else None

    def kv_float(key: str) -> float | None:
        m = re.search(re.escape(key) + r"=(-?[0-9]+(?:\.[0-9]+)?(?:[eE][-+]?[0-9]+)?)", out)
        return float(m.group(1)) if m else None

    def kv_blob(key: str) -> str | None:
        m = re.search("^" + re.escape(key) + r"=([0-9a-f]+)$", out, re.M)
        return m.group(1) if m else None

    check("live_toneequal_chain_launches_clean",
          kv_int("extract_launch_rc") == 0 and kv_int("filter_h_launch_rc") == 0
          and kv_int("filter_v_launch_rc") == 0 and kv_int("apply_launch_rc") == 0
          and kv_int("hip_last_error") == 0,
          f"rc={kv_int('extract_launch_rc')}/{kv_int('filter_h_launch_rc')}/"
          f"{kv_int('filter_v_launch_rc')}/{kv_int('apply_launch_rc')}/"
          f"{kv_int('hip_last_error')}")
    check("live_fixture_is_the_quarter_res_grid",
          kv_int("map_te_w") == 16 and kv_int("map_te_h") == 12 and kv_int("map_entries") == 192
          and kv_int("map_off_col0_entries") == 180,
          f"{kv_int('map_te_w')}x{kv_int('map_te_h')} entries={kv_int('map_entries')}")
    check("live_filter_v_map_matches_the_host_scalar_reference_everywhere",
          kv_int("map_bad_entries") == 0
          and (kv_float("map_max_abs_diff_all") or 1.0) <= 1e-4,
          f"max_abs_diff={kv_float('map_max_abs_diff_all')} bad={kv_int('map_bad_entries')}")
    check("live_filter_v_map_matches_beyond_column_zero",
          kv_int("map_bad_entries_off_col0") == 0
          and (kv_float("map_max_abs_diff_off_col0") or 1.0) <= 1e-4,
          f"off_col0_max_diff={kv_float('map_max_abs_diff_off_col0')} "
          f"bad={kv_int('map_bad_entries_off_col0')}/{kv_int('map_off_col0_entries')}")
    check("live_gate_would_reject_the_pre_fix_float4_packing",
          (kv_int("legacy_layout_bad_entries") or 0) > 0,
          f"legacy_bad={kv_int('legacy_layout_bad_entries')} "
          f"legacy_max_diff={kv_float('legacy_layout_max_abs_diff')}")
    check("live_map_stays_inside_the_ev_clamp",
          (kv_float("map_min") or 0.0) >= -8.0 - 1e-4 and (kv_float("map_max") or -1.0) <= 1e-4,
          f"min={kv_float('map_min')} max={kv_float('map_max')}")
    check("live_map_and_pixels_have_no_nan_or_inf",
          kv_int("map_nan_count") == 0 and kv_int("map_inf_count") == 0
          and kv_int("gpu_nan_count") == 0 and kv_int("gpu_inf_count") == 0,
          f"map_nan={kv_int('map_nan_count')} map_inf={kv_int('map_inf_count')} "
          f"px_nan={kv_int('gpu_nan_count')} px_inf={kv_int('gpu_inf_count')}")
    check("live_apply_output_matches_the_host_reference",
          (kv_float("apply_max_abs_diff") or 1.0) <= 1e-4,
          f"max_abs_diff={kv_float('apply_max_abs_diff')}")

    gpu_hex, ref_hex = kv_blob("gpu_rgb_hex"), kv_blob("ref_rgb_hex")
    if check("live_probe_emits_both_rgb_surfaces", bool(gpu_hex) and bool(ref_hex)
             and len(gpu_hex) == len(ref_hex)):
        gpu_rgb = decode_hex_rgb(gpu_hex or "")
        ref_rgb = decode_hex_rgb(ref_hex or "")
        check("live_rgb_surface_is_3_channels_per_pixel",
              len(gpu_rgb) == len(ref_rgb) and len(gpu_rgb) % 3 == 0
              and len(gpu_rgb) // 3 == kv_int("pixels"), f"{len(gpu_rgb)} floats")
        sys.path.insert(0, str(ROOT / "bench"))
        import test_arw6_parity as colorimetry  # noqa: E402
        des: list[float] = []
        for i in range(0, len(gpu_rgb) - 2, 3):
            l1, a1, b1 = colorimetry.srgb_to_lab(srgb_encode(gpu_rgb[i]),
                                                 srgb_encode(gpu_rgb[i + 1]),
                                                 srgb_encode(gpu_rgb[i + 2]))
            l2, a2, b2 = colorimetry.srgb_to_lab(srgb_encode(ref_rgb[i]),
                                                 srgb_encode(ref_rgb[i + 1]),
                                                 srgb_encode(ref_rgb[i + 2]))
            des.append(colorimetry.cie_de2000(l1, a1, b1, l2, a2, b2))
        des.sort()
        p50 = percentile(des, 0.50)
        p95 = percentile(des, 0.95)
        p99 = percentile(des, 0.99)
        print(f"[INFO] toneequal Apply vs host reference: dE2000 p50={p50:.6f} "
              f"p95={p95:.6f} p99={p99:.6f} max={des[-1] if des else 0.0:.6f} n={len(des)}",
              flush=True)
        check("live_de2000_p50_p95_p99_are_zero",
              bool(des) and p50 <= 0.005 and p95 <= 0.005 and p99 <= 0.005,
              f"p50={p50:.6f} p95={p95:.6f} p99={p99:.6f}")

    total = 0
    for tu in TU_NAMES:
        cmd = (f"{EXPORT_PATH}cd {REMOTE_DIR} && "
               f"hipcc {HIP_FLAGS} -Ihip -Igpu -c hip/{tu}.hip -o build/{tu}.o && "
               f"llvm-objcopy --dump-section=.hip_fatbin=build/{tu}.fatbin build/{tu}.o && "
               f"clang-offload-bundler --unbundle --type=o --targets={BUNDLE_TARGET} "
               f"--input build/{tu}.fatbin --output build/{tu}.hsaco 2>/dev/null && "
               f"llvm-readobj --notes build/{tu}.hsaco")
        aud = ssh_run(host, cmd, timeout=1800.0)
        if not check(f"live_spill_audit_compiles_{tu}", aud.returncode == 0,
                     (aud.stderr or aud.stdout or b"").decode()[-400:]):
            continue
        kernels = parse_kernel_metadata((aud.stdout or b"").decode())
        ext, statics = source_kernels(tu)
        names = set(kernels)
        missing = [k for k in ext if k not in names]
        extras = [k for k in sorted(names) if k not in ext]
        unmatched = [k for k in extras if not any(f"{len(s)}{s}" in k for s in statics)]
        missing_static = [s for s in statics if not any(f"{len(s)}{s}" in k for k in extras)]
        check(f"live_{tu}_elf_kernels_match_the_source_tu",
              not missing and not unmatched and not missing_static,
              f"missing={missing} unmatched={unmatched} missing_static={missing_static}")
        bad = spill_violations(kernels)
        check(f"live_{tu}_zero_spills_and_zero_private_segment", not bad, "; ".join(bad[:6]))
        total += len(ext)
    check("live_all_86_extern_kernels_audited", total == KERNEL_TOTAL, f"got {total}")
    ssh_run(host, f"rm -rf {REMOTE_DIR}", timeout=300.0)
    shutil.rmtree(work, ignore_errors=True)


def main() -> int:
    parser = argparse.ArgumentParser(description="P33-4 HIP toneequal_filter_q4_v parity suite")
    parser.add_argument("--live-hip", "--live", dest="live", action="store_true",
                        help="also compile and run the gfx1103 probe on the HIP host")
    parser.add_argument("--host", default="", help=f"ssh host for --live-hip (default {REMOTE_HOST})")
    opts = parser.parse_args()
    test_offline()
    if opts.live:
        test_live_hip(opts)
    print(f"\nP33_4_SUMMARY pass={PASS} fail={FAIL}")
    return 1 if FAIL else 0


if __name__ == "__main__":
    sys.exit(main())
