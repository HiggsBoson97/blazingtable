#!/usr/bin/env python3
"""P28-B4a — HIP pointwise_math.hip.h + p0_fp32_kernels.hip (31 kernels, gfx1103).

Offline (default, macOS / CI safe): proves the HIP translation surface is real —
all 31 'kernel void' entry points from 'src/metal/p0_fp32_kernels.metal' are
present with matching names, one extern "C" host launcher each, zero Apple /
Metal headers or Metal-only constructs, zero fast-math flags, zero banned model
tokens, zero absolute workstation paths, balanced braces, and the runtime
33-flag stage mask agrees with 'FusedStageBits' in 'src/gpu/gpu_uniforms_portable.h'.

'--live-hip' adds the real thing: sync 'src/gpu' + 'src/hip' + a small HIP smoke
driver to the headless ROCm box ('catherine'), build the object with
'hipcc --offload-arch=gfx1103 -O3 -fno-fast-math -ffp-contract=off -std=c++20',
link the driver against it and run the GPU micro-tests on the Radeon 780M:
RCD demosaic -> finite linear RGB, colorin identity, exposure +1 EV doubling
0.18 -> 0.36, AgX/Sigmoid monotonic in [0, 1], pack16/pack8 range + NaN audit,
fused vs unfused exposure -> AgX parity, scopes histogram sum, and sizeof of the
key uniform blocks under __HIPCC__.
"""
from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
HIP_DIR = ROOT / "src" / "hip"
GPU_DIR = ROOT / "src" / "gpu"
MATH_H = HIP_DIR / "pointwise_math.hip.h"
KERNELS = HIP_DIR / "p0_fp32_kernels.hip"
CMAKE = HIP_DIR / "CMakeLists.txt"
PORTABLE_H = GPU_DIR / "gpu_uniforms_portable.h"
METAL_KERNELS = ROOT / "src" / "metal" / "p0_fp32_kernels.metal"
METAL_MATH = ROOT / "src" / "metal" / "pointwise_math.h"
OUT_DIR = Path(tempfile.gettempdir()) / "bt_p28b_b4a_hip_p0"

REMOTE_HOST = "catherine"
REMOTE_DIR = "~/builds/blazingtable/b4a-hip"
HIP_ARCH = "gfx1103"
HIP_FLAGS = "--offload-arch=gfx1103 -O3 -fno-fast-math -ffp-contract=off -std=c++20"

KERNEL_NAMES = [
    "rawprepare_rcd_singlepass_sram_f4",
    "flip_transpose_tiled_f4",
    "flip_crop_scale_f4",
    "mask_eval_f4",
    "mask_blur_sep_f4",
    "combine_ai_and_drawn_mask_f32",
    "colorin_f4",
    "exposure_inst_f4",
    "channelmixerrgb_f4",
    "colorequal_f4",
    "colorbalancergb_inst_f4",
    "exposure_multi_f4",
    "colorbalancergb_multi_f4",
    "agx_f4",
    "sigmoid_f4",
    "filmicrgb_f4",
    "toneequal_q4_extract_f4",
    "toneequal_filter_q4_h",
    "toneequal_filter_q4_v",
    "toneequal_apply_f4",
    "denoise_dual_sram_f4",
    "diffuse_sram4_f4",
    "colorout_pack16_f4",
    "colorout_pack8_f4",
    "colorout_blit_f4",
    "compute_scopes_f4",
    "fused_pointwise_f4",
    "fused_pointwise_pack16",
    "fused_pointwise_pack8",
    "fused_pointwise_blit",
    "hdr_gainmap_from_sdr_f4",
]

# ABI: helper surface the B4b TUs reuse from pointwise_math.hip.h.
MATH_HELPERS = [
    "bt_make_float2", "bt_make_float3", "bt_make_float4", "bt_dot2", "bt_dot3",
    "bt_clamp", "bt_mix", "bt_smoothstep", "bt_max", "bt_min", "bt_length2",
    "bt_bilerp_clamp1", "bt_any_nan", "bt_any_inf",
    "oklab_from_linear", "linear_from_oklab", "restore_hue_chroma",
    "dng_srgb_oetf_1", "dng_srgb_eotf_1", "dng_apply_hsv_lut", "dng_eval_tc_1",
    "dng_apply_profile_colorin", "cb_chroma_oklab", "cb_chroma_linear",
    "gamut_compress_out", "agx_sigmoid", "dt_gen_loglogistic", "pq_st2084_oetf",
    "apply_oetf", "apply_eotf_inv",
    "pw_grain_dither", "pw_exposure", "pw_toneequal", "pw_channelmixer",
    "pw_colorequal", "pw_colorbalancergb", "pw_sigmoid", "pw_agx",
    "pw_filmicrgb", "pw_colorout_oetf",
    "pc_eval_curves", "pc_eval_oklab_stages", "pc_eval_halation",
    "eval_fused_pointwise_stages_dyn", "eval_fused_pointwise_stages",
]

EXPECTED_SIZES = {
    "sizeof_RawPrepFP32Uniforms": 80,
    "sizeof_ColorInUniforms": 112,
    "sizeof_ExposureInstUniforms": 32,
    "sizeof_AgXUniforms": 176,
    "sizeof_SigmoidUniforms": 128,
    "sizeof_ColorOutUniforms": 160,
    "sizeof_FusedPointwiseUniforms": 1408,
    "sizeof_HdrGainMapUniforms": 96,
    "sizeof_MaskEvalUniforms": 400,
    "sizeof_ColorBalanceRGBUniforms": 160,
}

PASS, FAIL = 0, 0


def check(name: str, ok: bool, detail: str = "") -> None:
    global PASS, FAIL
    if ok:
        PASS += 1
        print(f"[PASS] {name}" + (f": {detail}" if detail else ""), flush=True)
    else:
        FAIL += 1
        print(f"[FAIL] {name}" + (f": {detail}" if detail else ""), flush=True)


def run(cmd, *, timeout=1800.0):
    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)


def strip_comments(text: str) -> str:
    out = []
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("//") or stripped.startswith("*") or stripped.startswith("/*"):
            continue
        out.append(line.split("//", 1)[0])
    return "\n".join(out)


def balanced(text: str) -> tuple[bool, str]:
    depth = 0
    for ch in text:
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth < 0:
                return False, "extra closing brace"
    return depth == 0, f"depth={depth}"


def include_targets(text: str) -> set[str]:
    return {
        re.sub(r"^#include\s+", "", line.strip())
        for line in text.splitlines()
        if line.strip().startswith("#include")
    }


def test_files_present() -> None:
    for path in (MATH_H, KERNELS, CMAKE, PORTABLE_H):
        check(f"file_present_{path.name}", path.is_file(), str(path))


def test_kernel_surface() -> None:
    hip_text = KERNELS.read_text(encoding="utf-8")
    names = re.findall(r'extern "C" __global__ void (\w+)\(', hip_text)
    check("hip_kernel_count_31", len(names) == 31, f"got {len(names)}")
    check("hip_kernel_names_match_issue_list", names == KERNEL_NAMES,
          f"diff={sorted(set(names) ^ set(KERNEL_NAMES))}")
    if METAL_KERNELS.is_file():
        metal_names = re.findall(r"kernel\s+void\s+(\w+)", METAL_KERNELS.read_text(encoding="utf-8"))
        check("metal_kernel_count_31", len(metal_names) == 31, f"got {len(metal_names)}")
        check("hip_kernel_names_match_metal", names == metal_names,
              f"diff={sorted(set(names) ^ set(metal_names))}")
    launchers = re.findall(r"int bt_hip_launch_(\w+)\(", hip_text)
    check("launcher_per_kernel", sorted(launchers) == sorted(KERNEL_NAMES),
          f"count={len(launchers)} diff={sorted(set(launchers) ^ set(KERNEL_NAMES))}")
    check("launchers_are_extern_c", hip_text.count('extern "C" int bt_hip_launch_') == 31,
          str(hip_text.count('extern "C" int bt_hip_launch_')))
    check("kernel_translation_units_balanced", balanced(hip_text)[0], balanced(hip_text)[1])


def test_no_apple_or_metal_surface() -> None:
    math_text = MATH_H.read_text(encoding="utf-8")
    hip_text = KERNELS.read_text(encoding="utf-8")
    cmake_text = CMAKE.read_text(encoding="utf-8")
    allowed_includes = {
        "<hip/hip_runtime.h>",
        '"../gpu/gpu_uniforms_portable.h"',
        '"pointwise_math.hip.h"',
        "<cstddef>",
        "<cstdint>",
    }
    for path, text in ((MATH_H, math_text), (KERNELS, hip_text)):
        includes = include_targets(text)
        check(f"includes_are_hip_only_{path.name}", includes <= allowed_includes,
              str(sorted(includes - allowed_includes)))
    banned_metal = ["texture2d", "[[buffer(", "threadgroup_", "function_constant",
                    "using namespace metal", "kernel void", "simd_float", "simd_uint",
                    "metal_stdlib", "MTL", "#import", "@interface", "Objective"]
    hits = []
    for path, text in ((MATH_H, math_text), (KERNELS, hip_text)):
        code = strip_comments(text)
        for token in banned_metal:
            if token in code:
                hits.append(f"{path.name}:{token}")
    for line in cmake_text.splitlines():
        code = line.split("#", 1)[0]
        for token in banned_metal:
            if token in code:
                hits.append(f"CMakeLists.txt:{token}")
    check("zero_apple_or_metal_tokens", not hits, str(hits[:6]))
    check("math_header_balances_braces", balanced(math_text)[0], balanced(math_text)[1])
    check("math_header_pragma_once", math_text.lstrip().startswith("#pragma once"))
    check("math_header_includes_portable_uniforms",
          '"../gpu/gpu_uniforms_portable.h"' in include_targets(math_text))
    check("math_header_defines_abi_locks",
          math_text.count("FusedPointwiseUniforms, cam_r0") >= 1 and
          "static_assert" in math_text)


def test_math_helper_parity() -> None:
    math_text = MATH_H.read_text(encoding="utf-8")
    missing = [name for name in MATH_HELPERS if f"{name}(" not in math_text]
    check("hip_math_helpers_present", not missing, f"missing={missing}")
    check("bilinear_helper_uses_texel_center",
          "bt_bilerp_clamp1" in math_text and "- 0.5f" in math_text)
    check("runtime_and_template_stage_evaluators",
          "eval_fused_pointwise_stages_dyn" in math_text and
          re.search(r"template <uint64_t kStageMask, uint32_t kMaskBits>", math_text) is not None and
          "if constexpr" in math_text)
    if METAL_MATH.is_file():
        metal_text = METAL_MATH.read_text(encoding="utf-8")
        metal_fns = set(re.findall(r"(?:static\s+inline|inline)\s+\w+\s+(\w+)\s*\(", metal_text))
        missing_metal = sorted(fn for fn in metal_fns
                               if fn.startswith(("pw_", "pc_", "dng_")) and f"{fn}(" not in math_text)
        check("every_metal_pointwise_helper_translated", not missing_metal,
              f"missing={missing_metal[:8]}")


def test_stage_bit_parity() -> None:
    portable = PORTABLE_H.read_text(encoding="utf-8")
    math_text = MATH_H.read_text(encoding="utf-8")
    hip_text = KERNELS.read_text(encoding="utf-8")
    enum_body = portable.split("enum FusedStageBits", 1)[1].split("};", 1)[0]
    members = re.findall(r"(STAGE_\w+)\s*=\s*1u\s*<<\s*(\d+)", enum_body)
    values = dict((name, 1 << int(bit)) for name, bit in members)
    check("portable_stage_enum_has_30_bits", len(members) == 30, f"got {len(members)}")
    emitters = ("STAGE_COLOROUT_PACK16", "STAGE_COLOROUT_PACK8", "STAGE_COLOROUT_BLIT")
    stages = [name for name, _ in members if name not in emitters]
    missing = [name for name in stages if name not in math_text]
    check("hip_math_covers_every_stage_bit", not missing, f"missing={missing}")
    locked = [(name, 1 << int(bit)) for name, bit in
              re.findall(r"(STAGE_\w+)\s*==\s*\(1u\s*<<\s*(\d+)\)", math_text)]
    locked += [(name, int(val)) for name, val in
               re.findall(r"(STAGE_\w+)\s*==\s*(\d+)u?\b", math_text)]
    mismatch = [name for name, val in locked
                if name not in values or values[name] != val]
    check("hip_stage_static_asserts_match_portable_values",
          len(locked) >= 6 and not mismatch, f"locked={len(locked)} mismatch={mismatch}")
    check("output_stage_markers_are_emitter_bits",
          all(name in values for name in emitters) and
          all(f"{name}(" not in math_text for name in emitters))
    mask_bits = re.findall(r"PC_MASK_(\w+)\s*=\s*1u\s*<<\s*(\d+)", portable)
    check("pro_color_mask_bits_shared",
          len(mask_bits) == 4 and all(f"PC_MASK_{n}" in math_text for n, _ in mask_bits),
          str(mask_bits))
    check("runtime_mask_bits_cover_both_slots",
          "BT_HIP_MASK_EXP" in math_text and "BT_HIP_MASK_CB" in math_text)
    check("no_function_constants_left",
          "function_constant" not in strip_comments(math_text) and
          "function_constant" not in strip_comments(hip_text))


def test_no_fast_math_and_no_paths() -> None:
    cmake_text = CMAKE.read_text(encoding="utf-8")
    code = "\n".join(line.split("#", 1)[0] for line in cmake_text.splitlines())
    bad = [tok for tok in ("-ffast-math", "--use_fast_math", "-Ofast", "-funsafe-math") if tok in code]
    check("cmake_has_zero_fast_math_flags", not bad, str(bad))
    want = ["-O3", "-fno-fast-math", "-ffp-contract=off", "-std=c++20"]
    missing = [tok for tok in want if tok not in code]
    check("cmake_numeric_flags_locked", not missing, f"missing={missing}")
    check("cmake_default_arch_gfx1103",
          re.search(r'set\(BT_HIP_ARCH "gfx1103"', cmake_text) is not None)
    check("cmake_object_library",
          "add_library(bt_hip_p0 OBJECT p0_fp32_kernels.hip)" in cmake_text and
          "PROPERTIES LANGUAGE HIP" in cmake_text and
          'CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR' in cmake_text)
    for path in (MATH_H, KERNELS, CMAKE):
        text = path.read_text(encoding="utf-8")
        tokens = ["/Us" + "ers/", "/Vol" + "umes/", "/ho" + "me/", "C:\\\\"]
        hits = [tok for tok in tokens if tok in text]
        check(f"no_absolute_local_paths_{path.name}", not hits, str(hits))


def test_no_banned_tokens() -> None:
    banned = ["Depth " + "Anything", "depth_" + "anything", "CL" + "IP", "LFM" + "3",
              "MetalFX", "onnxruntime", "VST", "DWT", "dark" + "table"]
    hits = []
    for path in (MATH_H, KERNELS, CMAKE):
        text = path.read_text(encoding="utf-8")
        for token in banned:
            if token in text:
                hits.append(f"{path.name}:{token}")
    check("zero_banned_model_or_fallback_tokens", not hits, str(hits[:6]))


def test_kernel_abi_static_asserts() -> None:
    hip_text = KERNELS.read_text(encoding="utf-8")
    asserts = re.findall(r'static_assert\(sizeof\((\w+)\) == (\d+)', hip_text)
    got = dict((name, int(val)) for name, val in asserts)
    expected = {
        "RawPrepFP32Uniforms": 80, "FlipCropUniforms": 40, "MaskShapeF32": 48,
        "MaskEvalUniforms": 400, "MaskBlurUniforms": 32, "CombineAiDrawnMaskUniforms": 32,
        "SpatialF32Uniforms": 32, "ToneEqUniforms": 32, "ExposureInstUniforms": 32,
        "ColorInUniforms": 112, "Mat3Uniforms": 80, "ColorEqualUniforms": 128,
        "ColorBalanceRGBUniforms": 160, "PointwiseBatchUniforms": 16, "BatchMaskRef": 48,
        "AgXUniforms": 176, "SigmoidUniforms": 128, "FilmicUniforms": 32,
        "ToneEqApplyF32Uniforms": 64, "ColorOutUniforms": 160, "HdrGainMapUniforms": 96,
    }
    missing = {k: v for k, v in expected.items() if got.get(k) != v}
    check("hip_kernel_abi_locks_present", not missing, str(missing))
    check("hip_uses_shared_memory_and_barriers",
          "__shared__" in hip_text and "__syncthreads()" in hip_text)
    check("scopes_use_atomics", "atomicAdd" in hip_text)
    check("write_textures_are_flat_buffers",
          "float4* dst" in hip_text and "ushort4* dst" in hip_text and "uchar4* dst" in hip_text)
    check("fused_launch_args_bundle_declared",
          "struct BtHipFusedLaunchArgs" in MATH_H.read_text(encoding="utf-8"))


def test_offline() -> None:
    test_files_present()
    test_kernel_surface()
    test_no_apple_or_metal_surface()
    test_math_helper_parity()
    test_stage_bit_parity()
    test_no_fast_math_and_no_paths()
    test_no_banned_tokens()
    test_kernel_abi_static_asserts()


# WHY: --live-hip is the only place this suite needs the network — the offline
# WHY: surface checks stay runnable on macOS and in CI.
# HW: the target is the headless ROCm box, arch gfx1103, wave32.

SMOKE_SRC = r"""// Blazingtable P28-B4a — HIP P0 GPU micro-test driver for gfx1103 (Radeon 780M).
//
// Links the 31-kernel object library built from p0_fp32_kernels.hip through its
// thin extern "C" launchers and prints key=value lines the Python harness
// asserts on. Allocations stay far below 64 MiB: decide-engine.service shares
// the 14 GiB UMA pool on this box.
#include "../hip/pointwise_math.hip.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

extern "C" {
int bt_hip_launch_rawprepare_rcd_singlepass_sram_f4(const ushort*, float4*,
                                                    const RawPrepFP32Uniforms*, hipStream_t);
int bt_hip_launch_colorin_f4(const float4*, float4*, const ColorInUniforms*, const float4*,
                             const float4*, const float*, hipStream_t);
int bt_hip_launch_exposure_inst_f4(const float4*, float4*, const float*,
                                   const ExposureInstUniforms*, hipStream_t);
int bt_hip_launch_agx_f4(const float4*, float4*, const AgXUniforms*, hipStream_t);
int bt_hip_launch_sigmoid_f4(const float4*, float4*, const SigmoidUniforms*, hipStream_t);
int bt_hip_launch_colorout_pack16_f4(const float4*, ushort4*, unsigned int*,
                                     const ColorOutUniforms*, hipStream_t);
int bt_hip_launch_colorout_pack8_f4(const float4*, uchar4*, unsigned int*,
                                    const ColorOutUniforms*, hipStream_t);
int bt_hip_launch_compute_scopes_f4(const float4*, unsigned int*, const ColorOutUniforms*,
                                    hipStream_t);
int bt_hip_launch_fused_pointwise_f4(const float4*, float4*, const FusedPointwiseUniforms*,
                                     const BtHipFusedLaunchArgs*, hipStream_t);
int bt_hip_launch_fused_pointwise_pack16(const float4*, ushort4*, const FusedPointwiseUniforms*,
                                         const BtHipFusedLaunchArgs*, hipStream_t);
}

namespace {

void* d_new(size_t bytes) {
  void* p = nullptr;
  const hipError_t e = hipMalloc(&p, bytes);
  if (e != hipSuccess) {
    printf("alloc_failed=%d\n", int(e));
    fflush(stdout);
    exit(9);
  }
  (void)hipMemset(p, 0, bytes);
  return p;
}

float4* upload_f4(const std::vector<bt_float4>& v) {
  float4* d = reinterpret_cast<float4*>(d_new(v.size() * sizeof(bt_float4)));
  if (!v.empty()) (void)hipMemcpy(d, v.data(), v.size() * sizeof(bt_float4), hipMemcpyHostToDevice);
  return d;
}

std::vector<bt_float4> download_f4(const float4* d, size_t n) {
  std::vector<bt_float4> v(n);
  if (n) (void)hipMemcpy(v.data(), d, n * sizeof(bt_float4), hipMemcpyDeviceToHost);
  return v;
}

bt_float4 f4v(float r, float g, float b, float a = 1.0f) {
  bt_float4 v;
  v.x = r;
  v.y = g;
  v.z = b;
  v.w = a;
  return v;
}

void emit(const char* key, double value) { printf("%s=%.9g\n", key, value); }
void emit_i(const char* key, long long value) { printf("%s=%lld\n", key, value); }

uint cfa_col_h(uint x, uint y, uint pat) {
  static const uint lut[4][4] = {{0, 1, 1, 2}, {2, 1, 1, 0}, {1, 0, 2, 1}, {1, 2, 0, 1}};
  return lut[pat & 3u][((y & 1u) << 1u) | (x & 1u)];
}

void test_rawprepare() {
  const uint RW = 64, RH = 48, W = 64, H = 48;
  std::vector<unsigned short> h_raw(size_t(RW) * RH);
  for (uint y = 0; y < RH; ++y) {
    for (uint x = 0; x < RW; ++x) {
      const uint ch = cfa_col_h(x, y, 0u);
      const int base = ch == 0u ? 1500 : (ch == 1u ? 2200 : 1200);
      h_raw[size_t(y) * RW + x] = (unsigned short)(base + int((x * 7u + y * 3u) % 97u));
    }
  }
  ushort* d_raw = reinterpret_cast<ushort*>(d_new(size_t(RW) * RH * sizeof(unsigned short)));
  (void)hipMemcpy(d_raw, h_raw.data(), h_raw.size() * sizeof(unsigned short), hipMemcpyHostToDevice);
  float4* d_rgb = reinterpret_cast<float4*>(d_new(size_t(W) * H * sizeof(bt_float4)));

  RawPrepFP32Uniforms u{};
  u.raw_width = RW;
  u.raw_height = RH;
  u.crop_left = 0;
  u.crop_top = 0;
  u.out_width = W;
  u.out_height = H;
  u.cfa_pattern = 0;
  u.hl_enabled = 0;
  u.black.x = 256.0f; u.black.y = 256.0f; u.black.z = 256.0f; u.black.w = 256.0f;
  u.wb_mul.x = 1.9f; u.wb_mul.y = 1.0f; u.wb_mul.z = 1.7f; u.wb_mul.w = 1.0f;
  u.white = 4095.0f;
  u.hl_clip = 1.0f;
  u.rcd_inv_scale = 1.0f / 1.9f;
  u._pad = 0.0f;

  const int rc = bt_hip_launch_rawprepare_rcd_singlepass_sram_f4(d_raw, d_rgb, &u, nullptr);
  emit_i("rawprepare_launch_rc", rc);
  (void)hipDeviceSynchronize();

  const std::vector<bt_float4> out = download_f4(d_rgb, size_t(W) * H);
  long long nan_cnt = 0, inf_cnt = 0, written = 0;
  double lo = 1e30, hi = -1e30;
  for (const bt_float4& p : out) {
    for (int c = 0; c < 3; ++c) {
      const float v = c == 0 ? p.x : (c == 1 ? p.y : p.z);
      if (std::isnan(v)) nan_cnt++;
      else if (std::isinf(v)) inf_cnt++;
      else {
        lo = v < lo ? v : lo;
        hi = v > hi ? v : hi;
      }
    }
    if (p.x > 0.0f || p.y > 0.0f || p.z > 0.0f) written++;
  }
  emit_i("raw_nan", nan_cnt);
  emit_i("raw_inf", inf_cnt);
  emit_i("raw_written", written);
  emit("raw_min", lo);
  emit("raw_max", hi);
}

void test_colorin_and_exposure() {
  const uint W = 32, H = 32, N = W * H;
  std::vector<bt_float4> h_src(N, f4v(0.18f, 0.18f, 0.18f, 1.0f));
  const float4* d_src = upload_f4(h_src);
  float4* d_mid = reinterpret_cast<float4*>(d_new(size_t(N) * sizeof(bt_float4)));
  float4* d_dst = reinterpret_cast<float4*>(d_new(size_t(N) * sizeof(bt_float4)));

  // Dummy device tables: the profile/look LUTs are disabled by zero dims.
  const float4* d_dummy = reinterpret_cast<const float4*>(d_new(64));

  ColorInUniforms cu{};
  cu.width = W;
  cu.height = H;
  cu.has_tc = 0u;
  cu.row0.x = 1.0f; cu.row1.y = 1.0f; cu.row2.z = 1.0f;
  emit_i("colorin_launch_rc",
         bt_hip_launch_colorin_f4(d_src, d_mid, &cu, d_dummy, d_dummy, nullptr, nullptr));
  (void)hipDeviceSynchronize();

  std::vector<bt_float4> mid = download_f4(d_mid, N);
  double id_err = 0.0;
  for (const bt_float4& p : mid) {
    id_err = std::fmax(id_err, std::fabs(double(p.x) - 0.18));
    id_err = std::fmax(id_err, std::fabs(double(p.y) - 0.18));
    id_err = std::fmax(id_err, std::fabs(double(p.z) - 0.18));
  }
  emit("colorin_identity_err", id_err);

  ExposureInstUniforms eu{};
  eu.width = W;
  eu.height = H;
  eu.has_mask = 0u;
  eu.blend_mode = 3u;
  eu.black = 0.0f;
  eu.scale = 2.0f;
  eu.opacity = 1.0f;
  emit_i("exposure_launch_rc", bt_hip_launch_exposure_inst_f4(d_mid, d_dst, nullptr, &eu, nullptr));
  (void)hipDeviceSynchronize();

  const std::vector<bt_float4> out = download_f4(d_dst, N);
  double ev_err = 0.0, max_v = 0.0;
  for (const bt_float4& p : out) {
    ev_err = std::fmax(ev_err, std::fabs(double(p.x) - 0.36));
    ev_err = std::fmax(ev_err, std::fabs(double(p.y) - 0.36));
    ev_err = std::fmax(ev_err, std::fabs(double(p.z) - 0.36));
    max_v = std::fmax(max_v, double(p.x));
  }
  emit("exposure_ev1_err", ev_err);
  emit("exposure_ev1_value", max_v);
}

std::vector<bt_float4> make_ev_ramp(uint W, uint H) {
  std::vector<bt_float4> v(size_t(W) * H);
  for (uint y = 0; y < H; ++y) {
    for (uint x = 0; x < W; ++x) {
      const float ev = (float(x) - float(W / 2u)) / 4.0f;
      const float lin = 0.18f * std::exp2(ev);
      v[size_t(y) * W + x] = f4v(lin, lin, lin, 1.0f);
    }
  }
  return v;
}

void test_view_transforms() {
  const uint W = 48, H = 4, N = W * H;
  const float4* d_src = upload_f4(make_ev_ramp(W, H));
  float4* d_agx = reinterpret_cast<float4*>(d_new(size_t(N) * sizeof(bt_float4)));
  float4* d_sig = reinterpret_cast<float4*>(d_new(size_t(N) * sizeof(bt_float4)));

  AgXUniforms au{};
  au.width = W;
  au.height = H;
  au.look_lift = 0.0f;
  au.look_slope = 1.0f;
  au.look_brightness = 1.0f;
  au.look_saturation = 1.0f;
  au.look_hue_mix = 0.0f;
  au.black_ev = -10.0f;
  au.white_ev = 6.5f;
  au.pivot_x = 0.606060606061f;
  au.pivot_y = 0.18f;
  au.contrast = 2.65f;
  au.toe_power = 1.15f;
  au.shoulder_power = 3.3f;
  au.gamma = 2.2f;
  au.target_black = 0.0f;
  au.target_white = 1.0f;
  au.chroma_gain = 1.0f;
  au.inset_row0.x = 1.0f; au.inset_row1.y = 1.0f; au.inset_row2.z = 1.0f;
  au.outset_row0.x = 1.0f; au.outset_row1.y = 1.0f; au.outset_row2.z = 1.0f;
  emit_i("agx_launch_rc", bt_hip_launch_agx_f4(d_src, d_agx, &au, nullptr));
  (void)hipDeviceSynchronize();

  SigmoidUniforms su{};
  su.width = W;
  su.height = H;
  su.color_processing = 0u;
  su.contrast = 1.5f;
  su.skew = 0.0f;
  su.white_target = 1.0f;
  su.black_target = 0.000152f;
  su.hue_preservation = 0.0f;
  su.inset_row0.x = 1.0f; su.inset_row1.y = 1.0f; su.inset_row2.z = 1.0f;
  su.outset_row0.x = 1.0f; su.outset_row1.y = 1.0f; su.outset_row2.z = 1.0f;
  emit_i("sigmoid_launch_rc", bt_hip_launch_sigmoid_f4(d_src, d_sig, &su, nullptr));
  (void)hipDeviceSynchronize();

  for (int which = 0; which < 2; ++which) {
    const std::vector<bt_float4> out = download_f4(which == 0 ? d_agx : d_sig, N);
    long long nan_cnt = 0, inf_cnt = 0, mono = 1;
    double lo = 1e30, hi = -1e30;
    for (uint y = 0; y < H; ++y) {
      for (uint x = 0; x < W; ++x) {
        const bt_float4& p = out[size_t(y) * W + x];
        const float c[3] = {p.x, p.y, p.z};
        for (int k = 0; k < 3; ++k) {
          if (std::isnan(c[k])) nan_cnt++;
          else if (std::isinf(c[k])) inf_cnt++;
          lo = c[k] < lo ? c[k] : lo;
          hi = c[k] > hi ? c[k] : hi;
        }
        if (x > 0) {
          const bt_float4& q = out[size_t(y) * W + (x - 1)];
          if (!(p.x >= q.x - 1e-7f && p.y >= q.y - 1e-7f && p.z >= q.z - 1e-7f)) mono = 0;
        }
      }
    }
    if (which == 0) {
      emit_i("agx_nan", nan_cnt);
      emit_i("agx_inf", inf_cnt);
      emit_i("agx_monotonic", mono);
      emit("agx_min", lo);
      emit("agx_max", hi);
    } else {
      emit_i("sigmoid_nan", nan_cnt);
      emit_i("sigmoid_inf", inf_cnt);
      emit_i("sigmoid_monotonic", mono);
      emit("sigmoid_min", lo);
      emit("sigmoid_max", hi);
    }
  }
}

ColorOutUniforms identity_colorout(uint W, uint H, uint transfer) {
  ColorOutUniforms u{};
  u.width = W;
  u.height = H;
  u.transfer_mode = transfer;
  u.flags = 0u;
  u.row0.x = 1.0f; u.row1.y = 1.0f; u.row2.z = 1.0f;
  u.ox0.x = 1.0f; u.ox1.y = 1.0f; u.ox2.z = 1.0f;
  u.ix0.x = 1.0f; u.ix1.y = 1.0f; u.ix2.z = 1.0f;
  return u;
}

void test_colorout_pack() {
  const uint W = 16, H = 16, N = W * H;
  std::vector<bt_float4> h_src(N);
  for (uint i = 0; i < N; ++i) {
    const float v = 0.05f + 0.9f * float(i) / float(N);
    h_src[i] = f4v(v, v * 0.5f, 1.0f - v, 1.0f);
  }
  h_src[0] = f4v(0.5f, 0.5f, 0.5f, 1.0f);
  const float4* d_src = upload_f4(h_src);
  ushort4* d_p16 = reinterpret_cast<ushort4*>(d_new(size_t(N) * sizeof(ushort4)));
  uchar4* d_p8 = reinterpret_cast<uchar4*>(d_new(size_t(N) * sizeof(uchar4)));
  unsigned int* d_audit = reinterpret_cast<unsigned int*>(d_new(64));

  const ColorOutUniforms u = identity_colorout(W, H, 3u);
  emit_i("pack16_launch_rc", bt_hip_launch_colorout_pack16_f4(d_src, d_p16, d_audit, &u, nullptr));
  (void)hipDeviceSynchronize();
  emit_i("pack8_launch_rc", bt_hip_launch_colorout_pack8_f4(d_src, d_p8, d_audit, &u, nullptr));
  (void)hipDeviceSynchronize();

  unsigned int audit[4] = {0, 0, 0, 0};
  (void)hipMemcpy(audit, d_audit, sizeof(audit), hipMemcpyDeviceToHost);
  emit_i("pack_audit_nan", audit[0]);
  emit_i("pack_audit_inf", audit[1]);

  std::vector<unsigned short> p16(size_t(N) * 4);
  (void)hipMemcpy(p16.data(), d_p16, p16.size() * sizeof(unsigned short), hipMemcpyDeviceToHost);
  std::vector<unsigned char> p8(size_t(N) * 4);
  (void)hipMemcpy(p8.data(), d_p8, p8.size() * sizeof(unsigned char), hipMemcpyDeviceToHost);

  const long long exp16 = (long long)(0.5f * 65535.0f + 0.5f);
  const long long exp8 = (long long)(0.5f * 255.0f + 0.5f);
  emit_i("pack16_mid_err_lsb", std::llabs((long long)p16[0] - exp16));
  emit_i("pack8_mid_err_lsb", std::llabs((long long)p8[0] - exp8));
  long long alpha16 = 0, alpha8 = 0, range_ok = 1;
  for (uint i = 0; i < N; ++i) {
    if (p16[i * 4 + 3] != 65535) alpha16++;
    if (p8[i * 4 + 3] != 255) alpha8++;
    for (int k = 0; k < 4; ++k) {
      if (p16[i * 4 + k] > 65535u) range_ok = 0;
      if (p8[i * 4 + k] > 255u) range_ok = 0;
    }
  }
  emit_i("pack16_alpha_bad", alpha16);
  emit_i("pack8_alpha_bad", alpha8);
  emit_i("pack_range_ok", range_ok);
}

void test_fused_vs_unfused() {
  const uint W = 32, H = 16, N = W * H;
  const float4* d_src = upload_f4(make_ev_ramp(W, H));
  float4* d_unf_a = reinterpret_cast<float4*>(d_new(size_t(N) * sizeof(bt_float4)));
  float4* d_unf_b = reinterpret_cast<float4*>(d_new(size_t(N) * sizeof(bt_float4)));
  float4* d_fused = reinterpret_cast<float4*>(d_new(size_t(N) * sizeof(bt_float4)));
  ushort4* d_p16 = reinterpret_cast<ushort4*>(d_new(size_t(N) * sizeof(ushort4)));
  ushort4* d_p16_unf = reinterpret_cast<ushort4*>(d_new(size_t(N) * sizeof(ushort4)));
  unsigned int* d_audit = reinterpret_cast<unsigned int*>(d_new(64));
  const float4* d_dummy = reinterpret_cast<const float4*>(d_new(64));
  const float* d_dummyf = reinterpret_cast<const float*>(d_new(64));

  ExposureInstUniforms eu{};
  eu.width = W; eu.height = H; eu.has_mask = 0u; eu.blend_mode = 3u;
  eu.black = 0.0f; eu.scale = 2.0f; eu.opacity = 1.0f;
  bt_hip_launch_exposure_inst_f4(d_src, d_unf_a, nullptr, &eu, nullptr);

  AgXUniforms au{};
  au.width = W; au.height = H;
  au.look_lift = 0.0f; au.look_slope = 1.0f; au.look_brightness = 1.0f; au.look_saturation = 1.0f;
  au.look_hue_mix = 0.0f;
  au.black_ev = -10.0f; au.white_ev = 6.5f;
  au.pivot_x = 0.606060606061f; au.pivot_y = 0.18f;
  au.contrast = 2.65f; au.toe_power = 1.15f; au.shoulder_power = 3.3f; au.gamma = 2.2f;
  au.target_black = 0.0f; au.target_white = 1.0f; au.chroma_gain = 1.0f;
  au.inset_row0.x = 1.0f; au.inset_row1.y = 1.0f; au.inset_row2.z = 1.0f;
  au.outset_row0.x = 1.0f; au.outset_row1.y = 1.0f; au.outset_row2.z = 1.0f;
  bt_hip_launch_agx_f4(d_unf_a, d_unf_b, &au, nullptr);

  const ColorOutUniforms cout_u = identity_colorout(W, H, 3u);
  bt_hip_launch_colorout_pack16_f4(d_unf_b, d_p16_unf, d_audit, &cout_u, nullptr);
  (void)hipDeviceSynchronize();

  FusedPointwiseUniforms fu{};
  fu.width = W;
  fu.height = H;
  fu.flags = 0u;
  fu.mask_flags = 0u;
  fu.transfer_mode = 3u;
  fu.exp_blend_mode = 3u;
  fu.exp_black = 0.0f;
  fu.exp_scale = 2.0f;
  fu.exp_opacity = 1.0f;
  fu.agx_lift = 0.0f; fu.agx_slope = 1.0f; fu.agx_brightness = 1.0f; fu.agx_sat = 1.0f;
  fu.agx_black_ev = -10.0f; fu.agx_white_ev = 6.5f;
  fu.agx_pivot_x = 0.606060606061f; fu.agx_pivot_y = 0.18f;
  fu.agx_contrast = 2.65f; fu.agx_toe_p = 1.15f; fu.agx_sh_p = 3.3f; fu.agx_gamma = 2.2f;
  fu.agx_target_black = 0.0f; fu.agx_target_white = 1.0f;
  fu.agx_hue_mix = 0.0f; fu.agx_chroma_gain = 1.0f;
  fu.agx_in0.x = 1.0f; fu.agx_in1.y = 1.0f; fu.agx_in2.z = 1.0f;
  fu.agx_out0.x = 1.0f; fu.agx_out1.y = 1.0f; fu.agx_out2.z = 1.0f;
  fu.out_r0.x = 1.0f; fu.out_r1.y = 1.0f; fu.out_r2.z = 1.0f;
  fu.out_ox0.x = 1.0f; fu.out_ox1.y = 1.0f; fu.out_ox2.z = 1.0f;
  fu.out_ix0.x = 1.0f; fu.out_ix1.y = 1.0f; fu.out_ix2.z = 1.0f;
  fu.grain_en = 0u;
  fu.dither_en = 0u;

  BtHipFusedLaunchArgs args{};
  args.mask_exp = d_dummyf;
  args.mask_cb = d_dummyf;
  args.audit = d_audit;
  args.dng_hsm = nullptr;
  args.dng_look = nullptr;
  args.dng_tc = nullptr;
  args.pc_lut = d_dummyf;
  args.pc_mask_curves = d_dummyf;
  args.pc_mask_slice = d_dummyf;
  args.pc_mask_skin = d_dummyf;
  args.pc_hal_q4 = nullptr;
  args.pc_bloom_q4 = nullptr;
  args.pc_mask_hal = d_dummyf;
  args.te_map = d_dummyf;
  args.te_w = 1u;
  args.te_h = 1u;
  args.stage_mask = uint64_t(STAGE_EXPOSURE) | uint64_t(STAGE_AGX);

  emit_i("fused_launch_rc",
         bt_hip_launch_fused_pointwise_f4(d_src, d_fused, &fu, &args, nullptr));
  (void)hipDeviceSynchronize();

  const std::vector<bt_float4> unf = download_f4(d_unf_b, N);
  const std::vector<bt_float4> fus = download_f4(d_fused, N);
  double diff = 0.0;
  for (uint i = 0; i < N; ++i) {
    diff = std::fmax(diff, std::fabs(double(unf[i].x) - double(fus[i].x)));
    diff = std::fmax(diff, std::fabs(double(unf[i].y) - double(fus[i].y)));
    diff = std::fmax(diff, std::fabs(double(unf[i].z) - double(fus[i].z)));
  }
  emit("fused_unfused_max_abs_diff", diff);

  args.stage_mask = uint64_t(STAGE_EXPOSURE) | uint64_t(STAGE_AGX) | uint64_t(STAGE_COLOROUT_PACK16);
  emit_i("fused_pack16_launch_rc",
         bt_hip_launch_fused_pointwise_pack16(d_src, d_p16, &fu, &args, nullptr));
  (void)hipDeviceSynchronize();

  std::vector<unsigned short> a16(size_t(N) * 4), b16(size_t(N) * 4);
  (void)hipMemcpy(a16.data(), d_p16, a16.size() * sizeof(unsigned short), hipMemcpyDeviceToHost);
  (void)hipMemcpy(b16.data(), d_p16_unf, b16.size() * sizeof(unsigned short), hipMemcpyDeviceToHost);
  long long lsb = 0;
  for (size_t i = 0; i < a16.size(); ++i) {
    lsb = std::max(lsb, (long long)std::llabs((long long)a16[i] - (long long)b16[i]));
  }
  emit_i("fused_pack16_lsb_diff", lsb);

  unsigned int audit[4] = {0, 0, 0, 0};
  (void)hipMemcpy(audit, d_audit, sizeof(audit), hipMemcpyDeviceToHost);
  emit_i("fused_audit_nan", audit[0]);
  emit_i("fused_audit_inf", audit[1]);
}

void test_scopes() {
  const uint W = 64, H = 48, N = W * H;
  std::vector<bt_float4> h_src(N);
  for (uint y = 0; y < H; ++y) {
    for (uint x = 0; x < W; ++x) {
      h_src[size_t(y) * W + x] = f4v(float(x) / float(W), float(y) / float(H), 0.25f, 1.0f);
    }
  }
  const float4* d_src = upload_f4(h_src);
  unsigned int* d_hist = reinterpret_cast<unsigned int*>(d_new(1024 * sizeof(unsigned int)));
  const ColorOutUniforms u = identity_colorout(W, H, 3u);
  emit_i("scopes_launch_rc", bt_hip_launch_compute_scopes_f4(d_src, d_hist, &u, nullptr));
  (void)hipDeviceSynchronize();

  std::vector<unsigned int> hist(1024, 0);
  (void)hipMemcpy(hist.data(), d_hist, hist.size() * sizeof(unsigned int), hipMemcpyDeviceToHost);
  long long sum[4] = {0, 0, 0, 0}, nonzero = 0;
  for (int ch = 0; ch < 4; ++ch) {
    for (int b = 0; b < 256; ++b) {
      const unsigned int c = hist[ch * 256 + b];
      sum[ch] += c;
      if (c > 0) nonzero++;
    }
  }
  emit_i("scopes_sum_r", sum[0]);
  emit_i("scopes_sum_g", sum[1]);
  emit_i("scopes_sum_b", sum[2]);
  emit_i("scopes_sum_luma", sum[3]);
  emit_i("scopes_nonzero_bins", nonzero);
  emit_i("scopes_expected", (long long)((W / 2u) * (H / 2u)));
}

}  // namespace

int main() {
  hipDeviceProp_t prop{};
  int dev = 0;
  (void)hipGetDevice(&dev);
  (void)hipGetDeviceProperties(&prop, dev);
  printf("device_name=%s\n", prop.name);
  printf("device_arch=%s\n", prop.gcnArchName);
  printf("device_cus=%d\n", prop.multiProcessorCount);
  printf("device_warp=%d\n", prop.warpSize);

  printf("sizeof_RawPrepFP32Uniforms=%zu\n", sizeof(RawPrepFP32Uniforms));
  printf("sizeof_ColorInUniforms=%zu\n", sizeof(ColorInUniforms));
  printf("sizeof_ExposureInstUniforms=%zu\n", sizeof(ExposureInstUniforms));
  printf("sizeof_AgXUniforms=%zu\n", sizeof(AgXUniforms));
  printf("sizeof_SigmoidUniforms=%zu\n", sizeof(SigmoidUniforms));
  printf("sizeof_ColorOutUniforms=%zu\n", sizeof(ColorOutUniforms));
  printf("sizeof_FusedPointwiseUniforms=%zu\n", sizeof(FusedPointwiseUniforms));
  printf("sizeof_HdrGainMapUniforms=%zu\n", sizeof(HdrGainMapUniforms));
  printf("sizeof_MaskEvalUniforms=%zu\n", sizeof(MaskEvalUniforms));
  printf("sizeof_ColorBalanceRGBUniforms=%zu\n", sizeof(ColorBalanceRGBUniforms));
  printf("sizeof_BtHipFusedLaunchArgs=%zu\n", sizeof(BtHipFusedLaunchArgs));
  fflush(stdout);

  test_rawprepare();
  test_colorin_and_exposure();
  test_view_transforms();
  test_colorout_pack();
  test_fused_vs_unfused();
  test_scopes();

  const hipError_t last = hipGetLastError();
  printf("hip_last_error=%d\n", int(last));
  printf("hip_last_error_name=%s\n", hipGetErrorName(last));
  fflush(stdout);
  return last == hipSuccess ? 0 : 1;
}
"""


def remote(cmd: str, *, timeout: float = 1800.0):
    return run(["ssh", "-o", "ConnectTimeout=10", "-o", "BatchMode=yes", REMOTE_HOST, cmd],
               timeout=timeout)


def test_live_hip() -> None:
    ssh = shutil.which("ssh")
    rsync = shutil.which("rsync")
    check("ssh_available", ssh is not None, ssh or "ssh not on PATH")
    check("rsync_available", rsync is not None, rsync or "rsync not on PATH")
    if not ssh or not rsync:
        return
    probe = remote("hipcc --version | head -1")
    check("remote_hipcc_available", probe.returncode == 0,
          (probe.stdout or probe.stderr).strip()[:200])
    if probe.returncode != 0:
        return
    version = " ".join((probe.stdout or "").split())
    print(f"[INFO] remote compiler: {version}", flush=True)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    driver = OUT_DIR / "smoke_main.hip"
    driver.write_text(SMOKE_SRC, encoding="utf-8")
    setup = remote(f"mkdir -p {REMOTE_DIR}/gpu {REMOTE_DIR}/hip {REMOTE_DIR}/smoke {REMOTE_DIR}/build")
    check("remote_dirs_created", setup.returncode == 0, (setup.stderr or "")[:200])
    for src, dst in ((GPU_DIR, "gpu"), (HIP_DIR, "hip"), (OUT_DIR, "smoke")):
        proc = run(["rsync", "-az", "--delete", f"{src}/",
                    f"{REMOTE_HOST}:{REMOTE_DIR}/{dst}/"], timeout=600.0)
        check(f"sync_{dst}_to_remote", proc.returncode == 0, (proc.stderr or "")[:200])

    build = remote(
        f"cd {REMOTE_DIR} && "
        f"hipcc {HIP_FLAGS} -Ihip -Igpu -c hip/p0_fp32_kernels.hip -o build/p0.o && "
        f"hipcc {HIP_FLAGS} -Ihip -Igpu -c smoke/smoke_main.hip -o build/smoke.o && "
        f"hipcc {HIP_FLAGS} -o build/smoke_test build/p0.o build/smoke.o && "
        f"nm build/p0.o | grep -c bt_hip_launch",
        timeout=2400.0)
    check("hipcc_compiles_kernels_and_launchers", build.returncode == 0,
          (build.stderr or build.stdout)[-1200:])
    if build.returncode != 0:
        return
    warnings = [ln for ln in (build.stderr or "").splitlines() if "warning:" in ln]
    check("hipcc_build_is_warning_free", not warnings, str(warnings[:2]))
    check("launcher_symbols_31_on_remote", build.stdout.strip().endswith("31"),
          build.stdout.strip()[-40:])

    smoke = remote(f"cd {REMOTE_DIR} && ./build/smoke_test", timeout=1200.0)
    check("gpu_smoke_driver_exit0", smoke.returncode == 0,
          (smoke.stderr or smoke.stdout)[-1200:])
    values = {}
    for line in smoke.stdout.splitlines():
        if "=" in line:
            key, value = line.split("=", 1)
            values[key.strip()] = value.strip()
    print(f"[INFO] gpu smoke output: {len(values)} keys", flush=True)
    for key in ("device_name", "device_arch", "device_cus", "device_warp"):
        print(f"[INFO] {key}={values.get(key)}", flush=True)
    check("gpu_is_gfx1103", values.get("device_arch", "").startswith(HIP_ARCH),
          values.get("device_arch", ""))

    for key, want in EXPECTED_SIZES.items():
        got = values.get(key)
        check(f"hipcc_{key}", got is not None and int(got) == want, f"got {got}, want {want}")

    check("rcd_demosaic_finite_linear_rgb",
          values.get("raw_nan") == "0" and values.get("raw_inf") == "0" and
          values.get("raw_written") == str(64 * 48) and float(values.get("raw_max", "0")) > 0.0,
          f"nan={values.get('raw_nan')} inf={values.get('raw_inf')} "
          f"written={values.get('raw_written')} max={values.get('raw_max')}")
    print(f"[INFO] rawprepare max={values.get('raw_max')} min={values.get('raw_min')}", flush=True)

    check("colorin_identity_passthrough", float(values.get("colorin_identity_err", "1")) <= 1e-6,
          values.get("colorin_identity_err", ""))
    check("exposure_plus1ev_doubles_midgrey",
          float(values.get("exposure_ev1_err", "1")) <= 1e-5,
          f"value={values.get('exposure_ev1_value')} err={values.get('exposure_ev1_err')}")

    for tag in ("agx", "sigmoid"):
        check(f"{tag}_finite_monotonic_in_unit_range",
              values.get(f"{tag}_nan") == "0" and values.get(f"{tag}_inf") == "0" and
              values.get(f"{tag}_monotonic") == "1" and
              float(values.get(f"{tag}_min", "-1")) >= 0.0 and
              float(values.get(f"{tag}_max", "9")) <= 1.0,
              f"nan={values.get(f'{tag}_nan')} inf={values.get(f'{tag}_inf')} "
              f"mono={values.get(f'{tag}_monotonic')} "
              f"min={values.get(f'{tag}_min')} max={values.get(f'{tag}_max')}")

    check("colorout_pack16_clean",
          values.get("pack_audit_nan") == "0" and values.get("pack_audit_inf") == "0" and
          int(values.get("pack16_mid_err_lsb", "9")) <= 1 and
          values.get("pack16_alpha_bad") == "0" and values.get("pack_range_ok") == "1",
          f"nan={values.get('pack_audit_nan')} inf={values.get('pack_audit_inf')} "
          f"mid_lsb={values.get('pack16_mid_err_lsb')}")
    check("colorout_pack8_clean",
          int(values.get("pack8_mid_err_lsb", "9")) <= 1 and
          values.get("pack8_alpha_bad") == "0",
          f"mid_lsb={values.get('pack8_mid_err_lsb')}")

    check("fused_pointwise_matches_unfused_chain",
          float(values.get("fused_unfused_max_abs_diff", "1")) <= 1e-5,
          f"max_abs_diff={values.get('fused_unfused_max_abs_diff')}")
    check("fused_pointwise_pack16_matches_unfused",
          int(values.get("fused_pack16_lsb_diff", "9")) <= 1 and
          values.get("fused_audit_nan") == "0" and values.get("fused_audit_inf") == "0",
          f"lsb={values.get('fused_pack16_lsb_diff')} nan={values.get('fused_audit_nan')} "
          f"inf={values.get('fused_audit_inf')}")

    expected_scopes = int(values.get("scopes_expected", "0"))
    sums = [int(values.get(f"scopes_sum_{c}", "-1")) for c in ("r", "g", "b", "luma")]
    check("compute_scopes_histogram_sums_to_pixels",
          expected_scopes > 0 and all(s == expected_scopes for s in sums) and
          int(values.get("scopes_nonzero_bins", "0")) > 0,
          f"expected={expected_scopes} sums={sums} "
          f"nonzero_bins={values.get('scopes_nonzero_bins')}")

    check("hip_api_reports_success", values.get("hip_last_error") == "0",
          f"{values.get('hip_last_error_name')} ({values.get('hip_last_error')})")
    print(f"[INFO] fused_vs_unfused_max_abs_diff={values.get('fused_unfused_max_abs_diff')} "
          f"exposure_ev1_delta={values.get('exposure_ev1_value')} "
          f"scope_sum={sums[0]} nan_count={values.get('pack_audit_nan')} "
          f"inf_count={values.get('pack_audit_inf')}", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description="P28-B4a HIP pointwise_math + p0 kernels")
    parser.add_argument("--live-hip", action="store_true",
                        help="compile and run the GPU micro-tests on the remote gfx1103 box")
    args = parser.parse_args()
    test_offline()
    if args.live_hip:
        test_live_hip()
    print(f"\nP28-B4a HIP P0 kernels: {PASS} passed, {FAIL} failed", flush=True)
    return 0 if FAIL == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
