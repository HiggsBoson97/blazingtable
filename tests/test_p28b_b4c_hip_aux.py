#!/usr/bin/env python3
"""P28-B4c — HIP auxiliary FP32 kernels (33 kernels across 5 translation units).

Offline (default, macOS / CI safe) proves the HIP translation surface is real:
the 5 auxiliary TUs carry exactly the 33 'kernel' entry points of their
reference shader sources with matching names, one extern "C" bt_hip_launch_*
host launcher each, include only HIP headers, contain zero Apple-only tokens,
zero fast-math flags, zero banned model/fallback tokens, zero absolute
workstation paths, balanced braces, the sizeof/offsetof ABI locks on every
uniform block they consume, __shared__ LDS scratch with __syncthreads() in the
pro_color and xtrans TUs, and __half input only in sam31_decode_union_f16.

'--live-hip' adds the real thing: sync 'src/gpu' + 'src/hip' + a HIP GPU smoke
driver to the headless ROCm box ('catherine'), compile all 5 TUs warning-free
with 'hipcc --offload-arch=gfx1103 -O3 -fno-fast-math -ffp-contract=off
-std=c++20', confirm the 33 launcher symbols, then run the Radeon 780M
micro-tests: X-Trans flat-grey demosaic, the halation pyramid chain, clone
pass-through / copy, BGRA8 preview packing, FP16 vs FP32 decode-union parity,
clamp_affine / invert_clamp exactness, and a launch-plus-finiteness sweep over
the remaining kernels.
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
PORTABLE_H = GPU_DIR / "gpu_uniforms_portable.h"
METAL_DIR = ROOT / "src" / "metal"
OUT_DIR = Path(tempfile.gettempdir()) / "bt_p28b_b4c_hip_aux"

REMOTE_HOST = "catherine"
REMOTE_DIR = "~/builds/blazingtable/b4c-hip"
HIP_ARCH = "gfx1103"
HIP_FLAGS = "--offload-arch=gfx1103 -O3 -fno-fast-math -ffp-contract=off -std=c++20"

TU_KERNELS = [
    ("ai_fp32_kernels.hip", [
        "ai_mask_preview_sample_f4",
        "ai_preview_bgra8_from_f4",
        "ai_mask_guided_refine_f4",
        "ai_mask_sensor_refine_f4",
    ]),
    ("pro_color_fp32.hip", [
        "halation_extract_q4_f4",
        "halation_blur_h_f4",
        "halation_blur_v_f4",
        "halation_composite_f4",
    ]),
    ("retouch_fp32.hip", [
        "retouch_clone_f4",
        "retouch_heal_seed_f4",
        "retouch_heal_relax_f4",
        "retouch_heal_apply_f4",
        "retouch_pm_search_f4",
        "retouch_pm_apply_f4",
    ]),
    ("sam31_postprocess_fp32.hip", [
        "sam31_decode_union_f16",
        "sam31_decode_union_f32",
        "sam31_edge_row_minmax_f32",
        "sam31_edge_band_f32",
        "sam31_active_upsample_u8",
        "sam31_box_blur_h_f32",
        "sam31_box_blur_v_f32",
        "sam31_mul_blur_h_f32",
        "sam31_guided_solve_f32",
        "sam31_guided_apply_f32",
        "sam31_jbf_cw_fill_f32",
        "sam31_jbf_band_f32",
        "sam31_gate_blend_f32",
        "sam31_clamp_affine_f32",
        "sam31_invert_clamp_f32",
        "sam31_resample_bilinear_f32",
        "sam31_resize_rotate_f32",
        "sam31_biref_union_f32",
    ]),
    ("xtrans_demosaic.hip", ["xtrans_demosaic_f4"]),
]

KERNEL_NAMES = [name for _, names in TU_KERNELS for name in names]

EXPECTED_ABI = {
    "AiMaskPreviewSampleUniforms": 192,
    "AiPreviewUniforms": 32,
    "AiMaskRefineUniforms": 96,
    "AiMaskSensorRefineUniforms": 192,
    "HalationUniforms": 56,
    "HalationBlurUniforms": 16,
    "RetouchSpotGPU": 40,
    "RetouchUniforms": 56,
    "XTransPrepUniforms": 128,
    "Sam31JbfTapF32": 12,
}

EXPECTED_SIZES = {
    "sizeof_AiMaskPreviewSampleUniforms": 192,
    "sizeof_AiPreviewUniforms": 32,
    "sizeof_AiMaskRefineUniforms": 96,
    "sizeof_AiMaskSensorRefineUniforms": 192,
    "sizeof_HalationUniforms": 56,
    "sizeof_HalationBlurUniforms": 16,
    "sizeof_RetouchSpotGPU": 40,
    "sizeof_RetouchUniforms": 56,
    "sizeof_XTransPrepUniforms": 128,
    "sizeof_Sam31JbfTapF32": 12,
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


def tu_texts() -> dict[str, str]:
    return {name: (HIP_DIR / name).read_text(encoding="utf-8") for name, _ in TU_KERNELS}


def test_files_present() -> None:
    for name, _ in TU_KERNELS:
        path = HIP_DIR / name
        check(f"file_present_{name}", path.is_file(), str(path))
    check("pointer_file_present_pointwise_math", MATH_H.is_file(), str(MATH_H))
    check("pointer_file_present_uniforms", PORTABLE_H.is_file(), str(PORTABLE_H))


def test_kernel_surface() -> None:
    total = 0
    for name, expected in TU_KERNELS:
        text = (HIP_DIR / name).read_text(encoding="utf-8")
        got = re.findall(r'extern "C" __global__ void (\w+)\(', text)
        total += len(got)
        check(f"kernel_names_match_issue_list_{name}", got == expected,
              f"got={len(got)} diff={sorted(set(got) ^ set(expected))}")
        launchers = re.findall(r"int bt_hip_launch_(\w+)\(", text)
        check(f"launcher_per_kernel_{name}", sorted(launchers) == sorted(expected),
              f"count={len(launchers)} diff={sorted(set(launchers) ^ set(expected))}")
        check(f"launchers_are_extern_c_{name}",
              text.count('extern "C" int bt_hip_launch_') == len(expected),
              str(text.count('extern "C" int bt_hip_launch_')))
        ok, detail = balanced(text)
        check(f"translation_unit_balanced_{name}", ok, detail)
        metal = METAL_DIR / name.replace(".hip", ".metal")
        if metal.is_file():
            metal_names = re.findall(r"kernel\s+void\s+(\w+)", metal.read_text(encoding="utf-8"))
            check(f"kernel_names_match_reference_{name}", got == metal_names,
                  f"diff={sorted(set(got) ^ set(metal_names))}")
            check(f"reference_kernel_count_{name}", len(metal_names) == len(expected),
                  f"got={len(metal_names)}")
    check("total_kernel_count_33", total == 33, f"got {total}")
    check("total_launcher_count_33",
          sum(1 for name, _ in TU_KERNELS
              for _ in re.findall(r'int bt_hip_launch_(\w+)\(', (HIP_DIR / name).read_text(encoding="utf-8"))) == 33)


def test_no_apple_or_metal_surface() -> None:
    allowed_includes = {'"pointwise_math.hip.h"', "<hip/hip_fp16.h>"}
    banned_metal = ["texture2d", "[[buffer(", "threadgroup_", "threadgroup ", "function_constant",
                    "using namespace metal", "kernel void", "simd_float", "simd_uint",
                    "metal_stdlib", "MTL", "#import", "@interface", "Objective", "precise::",
                    "thread_position", "threadgroup_barrier", "mem_flags"]
    hits = []
    for name, text in tu_texts().items():
        includes = include_targets(text)
        check(f"includes_are_hip_only_{name}", includes <= allowed_includes,
              str(sorted(includes - allowed_includes)))
        code = strip_comments(text)
        for token in banned_metal:
            if token in code:
                hits.append(f"{name}:{token}")
    check("zero_apple_or_metal_tokens", not hits, str(hits[:6]))
    check("math_header_is_the_shared_surface",
          '"../gpu/gpu_uniforms_portable.h"' in include_targets(MATH_H.read_text(encoding="utf-8")))


def test_numeric_contract() -> None:
    bad_flags = []
    for name, text in tu_texts().items():
        code = strip_comments(text)
        for token in ("-ffast-math", "--use_fast_math", "-Ofast", "-funsafe-math"):
            if token in code:
                bad_flags.append(f"{name}:{token}")
    check("zero_fast_math_flags_in_tus", not bad_flags, str(bad_flags))
    cmake = (HIP_DIR / "CMakeLists.txt")
    if cmake.is_file():
        code = "\n".join(line.split("#", 1)[0] for line in cmake.read_text(encoding="utf-8").splitlines())
        missing = [tok for tok in ("-O3", "-fno-fast-math", "-ffp-contract=off", "-std=c++20")
                   if tok not in code]
        check("cmake_numeric_flags_locked", not missing, f"missing={missing}")
    fp16 = tu_texts()["sam31_postprocess_fp32.hip"]
    check("sam31_includes_hip_fp16", "<hip/hip_fp16.h>" in include_targets(fp16))
    check("sam31_uses_half_input_and_fp32_compute",
          "const __half* rows" in fp16 and "__half2float(" in fp16)
    half_kernels = [name for name, text in tu_texts().items() if "__half" in strip_comments(text)]
    check("fp16_confined_to_sam31_tu", half_kernels == ["sam31_postprocess_fp32.hip"],
          str(half_kernels))


def test_no_banned_tokens_and_paths() -> None:
    banned = ["Depth " + "Anything", "depth_" + "anything", "CL" + "IP", "LFM" + "3",
              "MetalFX", "onnxruntime", "VST", "DWT", "dark" + "table"]
    tokens = ["/Us" + "ers/", "/Vol" + "umes/", "/ho" + "me/", "C:\\\\"]
    hits = []
    for name, text in tu_texts().items():
        for token in banned:
            if token in text:
                hits.append(f"{name}:{token}")
        for token in tokens:
            if token in text:
                hits.append(f"{name}:path")
    check("zero_banned_model_or_fallback_tokens", not hits, str(hits[:6]))
    check("zero_absolute_local_paths", not hits, str(hits[:6]))


def test_lds_and_barriers() -> None:
    pro = tu_texts()["pro_color_fp32.hip"]
    check("pro_color_wtab_in_shared", "__shared__ float wtab[41];" in pro)
    check("pro_color_tile_in_shared", "__shared__ float4 tile[96 * 16];" in pro)
    check("pro_color_barriers_match_reference", pro.count("__syncthreads();") == 2,
          str(pro.count("__syncthreads();")))
    xt = tu_texts()["xtrans_demosaic.hip"]
    check("xtrans_patches_in_shared",
          "__shared__ float cfa[XT_TN];" in xt and "__shared__ float green[XT_TN];" in xt and
          "__shared__ unsigned char tags[XT_TN];" in xt)
    check("xtrans_barriers_match_reference", xt.count("__syncthreads();") == 2,
          str(xt.count("__syncthreads();")))
    check("xtrans_6x6_pattern_indexing_kept",
          "(sy % 6u) * 6u + (sx % 6u)" in xt and "XT_TW 24" in xt and "XT_HALO 4" in xt)
    check("xtrans_uses_ushort_cfa_plane", "const ushort* raw_in" in xt)
    check("retouch_keeps_float4_io", "const float4* src, float4* dst" in tu_texts()["retouch_fp32.hip"])


def test_abi_locks() -> None:
    asserts = {}
    for name, text in tu_texts().items():
        for struct, value in re.findall(r'static_assert\(sizeof\((\w+)\) == (\d+)', text):
            asserts[struct] = int(value)
    missing = {k: v for k, v in EXPECTED_ABI.items() if asserts.get(k) != v}
    check("uniform_abi_size_locks_present", not missing, str(missing))
    offsets = 0
    for text in tu_texts().values():
        offsets += len(re.findall(r"offsetof\((\w+),\s*\w+\)\s*==\s*\d+", text))
    check("uniform_abi_offset_locks_present", offsets >= 12, f"offsetof_locks={offsets}")
    check("uniform_abi_locks_use_shared_blocks",
          all(f"sizeof({name}) == {value}" in "".join(tu_texts().values())
              for name, value in EXPECTED_ABI.items()))


def test_offline() -> None:
    test_files_present()
    test_kernel_surface()
    test_no_apple_or_metal_surface()
    test_numeric_contract()
    test_no_banned_tokens_and_paths()
    test_lds_and_barriers()
    test_abi_locks()


# WHY: --live-hip is the only place this suite needs the network; the offline
# WHY: surface checks stay runnable on macOS and in CI.
# HW: the target is the headless ROCm box, arch gfx1103, wave32.

SMOKE_SRC = r"""// Blazingtable P28-B4c — HIP auxiliary FP32 GPU micro-test driver (gfx1103).
//
// Links the 33 kernels built from the 5 auxiliary TUs through their thin
// extern "C" launchers and prints key=value lines the Python harness asserts
// on. Allocations stay far below 64 MiB: decide-engine.service shares the
// 14 GiB UMA pool on this box.
#include "../hip/pointwise_math.hip.h"
#include <hip/hip_fp16.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

// ABI: host-side mirror of the joint-bilateral tap descriptor.
struct Sam31JbfTapF32 {
  int32_t dx;
  int32_t dy;
  float sw;
};

extern "C" {
int bt_hip_launch_ai_mask_preview_sample_f4(const float4*, float4*,
                                            const AiMaskPreviewSampleUniforms*, hipStream_t);
int bt_hip_launch_ai_preview_bgra8_from_f4(const float4*, uchar4*, const AiPreviewUniforms*,
                                           hipStream_t);
int bt_hip_launch_ai_mask_guided_refine_f4(const float4*, const float*, float*,
                                           const AiMaskRefineUniforms*, hipStream_t);
int bt_hip_launch_ai_mask_sensor_refine_f4(const float4*, const float*, float*,
                                           const AiMaskSensorRefineUniforms*, hipStream_t);
int bt_hip_launch_halation_extract_q4_f4(const float4*, float4*, float4*,
                                         const HalationUniforms*, hipStream_t);
int bt_hip_launch_halation_blur_h_f4(const float4*, float4*, const HalationBlurUniforms*,
                                     hipStream_t);
int bt_hip_launch_halation_blur_v_f4(const float4*, float4*, const HalationBlurUniforms*,
                                     hipStream_t);
int bt_hip_launch_halation_composite_f4(const float4*, float4*, const float4*, const float4*,
                                        const float*, const HalationUniforms*, hipStream_t);
int bt_hip_launch_retouch_clone_f4(const float4*, float4*, const RetouchSpotGPU*, const float*,
                                   const RetouchUniforms*, hipStream_t);
int bt_hip_launch_retouch_heal_seed_f4(const float4*, float4*, const RetouchSpotGPU*,
                                       const RetouchUniforms*, hipStream_t);
int bt_hip_launch_retouch_heal_relax_f4(const float4*, float4*, const RetouchUniforms*,
                                        hipStream_t);
int bt_hip_launch_retouch_heal_apply_f4(const float4*, float4*, const float4*,
                                        const RetouchSpotGPU*, const float*, const RetouchUniforms*,
                                        hipStream_t);
int bt_hip_launch_retouch_pm_search_f4(const float4*, const float4*, float4*,
                                       const RetouchSpotGPU*, const RetouchUniforms*, hipStream_t);
int bt_hip_launch_retouch_pm_apply_f4(const float4*, float4*, const float4*,
                                      const RetouchSpotGPU*, const float*, const RetouchUniforms*,
                                      hipStream_t);
int bt_hip_launch_sam31_decode_union_f16(const __half*, float*, uint32_t, uint32_t, uint32_t,
                                         hipStream_t);
int bt_hip_launch_sam31_decode_union_f32(const float*, float*, uint32_t, uint32_t, uint32_t,
                                         hipStream_t);
int bt_hip_launch_sam31_edge_row_minmax_f32(const float*, float*, float*, uint32_t, uint32_t,
                                            uint32_t, hipStream_t);
int bt_hip_launch_sam31_edge_band_f32(const float*, const float*, uchar*, uint32_t, uint32_t,
                                      uint32_t, float, hipStream_t);
int bt_hip_launch_sam31_active_upsample_u8(const uchar*, uchar*, uint32_t, uint32_t, uint32_t,
                                           hipStream_t);
int bt_hip_launch_sam31_box_blur_h_f32(const float*, float*, uint32_t, uint32_t, uint32_t,
                                       hipStream_t);
int bt_hip_launch_sam31_box_blur_v_f32(const float*, float*, uint32_t, uint32_t, uint32_t,
                                       hipStream_t);
int bt_hip_launch_sam31_mul_blur_h_f32(const float*, const float*, float*, uint32_t, uint32_t,
                                       uint32_t, hipStream_t);
int bt_hip_launch_sam31_guided_solve_f32(
    const float*, const float*, const float*, const float*, const float*, const float*,
    const float*, const float*, const float*, const float*, const float*, const float*,
    const float*, float*, float*, float*, float*, float, uint32_t, hipStream_t);
int bt_hip_launch_sam31_guided_apply_f32(const float*, const float*, const float*, const float*,
                                         const float*, const float*, const float*, float*, uint32_t,
                                         hipStream_t);
int bt_hip_launch_sam31_jbf_cw_fill_f32(const float*, float*, const float*, uint32_t, uint32_t,
                                        hipStream_t);
int bt_hip_launch_sam31_jbf_band_f32(const float*, const float*, const float*, const float*,
                                     const float*, const uchar*, const Sam31JbfTapF32*,
                                     const float*, float*, uint32_t, uint32_t, uint32_t, uint32_t,
                                     float, float, hipStream_t);
int bt_hip_launch_sam31_gate_blend_f32(const float*, const float*, float*, uint32_t, hipStream_t);
int bt_hip_launch_sam31_clamp_affine_f32(float*, float, float, uint32_t, hipStream_t);
int bt_hip_launch_sam31_invert_clamp_f32(float*, uint32_t, uint32_t, hipStream_t);
int bt_hip_launch_sam31_resample_bilinear_f32(const float*, float*, uint32_t, uint32_t, uint32_t,
                                              uint32_t, hipStream_t);
int bt_hip_launch_sam31_resize_rotate_f32(const float*, float*, uint32_t, uint32_t, uint32_t,
                                          uint32_t, uint32_t, uint32_t, uint32_t, hipStream_t);
int bt_hip_launch_sam31_biref_union_f32(const float*, const float*, float*, uint32_t, uint32_t,
                                        hipStream_t);
int bt_hip_launch_xtrans_demosaic_f4(const ushort*, float4*, const XTransPrepUniforms*,
                                     hipStream_t);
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

bt_float4 f4v(float r, float g, float b, float a = 1.0f) {
  bt_float4 v;
  v.x = r;
  v.y = g;
  v.z = b;
  v.w = a;
  return v;
}

float4* upload_f4(const std::vector<bt_float4>& v) {
  float4* d = reinterpret_cast<float4*>(d_new(v.size() * sizeof(bt_float4)));
  if (!v.empty()) {
    (void)hipMemcpy(d, v.data(), v.size() * sizeof(bt_float4), hipMemcpyHostToDevice);
  }
  return d;
}

std::vector<bt_float4> download_f4(const float4* d, size_t n) {
  std::vector<bt_float4> v(n);
  if (n) (void)hipMemcpy(v.data(), d, n * sizeof(bt_float4), hipMemcpyDeviceToHost);
  return v;
}

float* upload_f32(const std::vector<float>& v) {
  float* d = reinterpret_cast<float*>(d_new(v.size() * sizeof(float)));
  if (!v.empty()) (void)hipMemcpy(d, v.data(), v.size() * sizeof(float), hipMemcpyHostToDevice);
  return d;
}

std::vector<float> download_f32(const float* d, size_t n) {
  std::vector<float> v(n);
  if (n) (void)hipMemcpy(v.data(), d, n * sizeof(float), hipMemcpyDeviceToHost);
  return v;
}

unsigned char* upload_u8(const std::vector<unsigned char>& v) {
  unsigned char* d = reinterpret_cast<unsigned char*>(d_new(v.size()));
  if (!v.empty()) (void)hipMemcpy(d, v.data(), v.size(), hipMemcpyHostToDevice);
  return d;
}

std::vector<unsigned char> download_u8(const uchar* d, size_t n) {
  std::vector<unsigned char> v(n);
  if (n) (void)hipMemcpy(v.data(), d, n, hipMemcpyDeviceToHost);
  return v;
}

void emit(const char* key, double value) { printf("%s=%.9g\n", key, value); }
void emit_i(const char* key, long long value) { printf("%s=%lld\n", key, value); }

struct Scan {
  long long nan = 0;
  long long inf = 0;
  double lo = 1e30;
  double hi = -1e30;
  long long bad_range = 0;
};

Scan scan_f4(const std::vector<bt_float4>& v, bool check_unit) {
  Scan s;
  for (const bt_float4& p : v) {
    const float c[3] = {p.x, p.y, p.z};
    for (int k = 0; k < 3; ++k) {
      if (std::isnan(c[k])) { s.nan++; continue; }
      if (std::isinf(c[k])) { s.inf++; continue; }
      s.lo = c[k] < s.lo ? c[k] : s.lo;
      s.hi = c[k] > s.hi ? c[k] : s.hi;
      if (check_unit && (c[k] < 0.0f || c[k] > 1.0f)) s.bad_range++;
    }
  }
  return s;
}

Scan scan_f32(const std::vector<float>& v, bool check_unit) {
  Scan s;
  for (const float c : v) {
    if (std::isnan(c)) { s.nan++; continue; }
    if (std::isinf(c)) { s.inf++; continue; }
    s.lo = c < s.lo ? c : s.lo;
    s.hi = c > s.hi ? c : s.hi;
    if (check_unit && (c < 0.0f || c > 1.0f)) s.bad_range++;
  }
  return s;
}

void test_xtrans() {
  const uint W = 32, H = 32, N = W * H;
  // HW: X-Trans 6x6 CFA tags (0 = R, 1 = G, 2 = B).
  static const int pat[6][6] = {
      {1, 2, 1, 1, 0, 1},
      {0, 1, 0, 2, 1, 2},
      {2, 1, 2, 0, 1, 0},
      {1, 0, 1, 2, 1, 2},
      {1, 2, 1, 0, 1, 0},
      {0, 1, 0, 1, 2, 1},
  };
  std::vector<unsigned short> h_raw(static_cast<size_t>(N), 10000);
  ushort* d_raw = reinterpret_cast<ushort*>(d_new(size_t(N) * sizeof(unsigned short)));
  (void)hipMemcpy(d_raw, h_raw.data(), h_raw.size() * sizeof(unsigned short),
                  hipMemcpyHostToDevice);
  float4* d_rgb = reinterpret_cast<float4*>(d_new(size_t(N) * sizeof(bt_float4)));

  XTransPrepUniforms u{};
  u.raw_width = W;
  u.raw_height = H;
  u.crop_left = 0;
  u.crop_top = 0;
  u.out_width = W;
  u.out_height = H;
  u.hl_enabled = 0;
  u._pad0 = 0;
  u.black.x = 0.0f; u.black.y = 0.0f; u.black.z = 0.0f; u.black.w = 0.0f;
  u.wb_mul.x = 1.0f; u.wb_mul.y = 1.0f; u.wb_mul.z = 1.0f; u.wb_mul.w = 1.0f;
  u.white = 65535.0f;
  u.hl_clip = 1.0f;
  u.rcd_inv_scale = 1.0f;
  u._pad1 = 0.0f;
  for (int i = 0; i < 36; ++i) u.xtrans[i] = (uint8_t)pat[i / 6][i % 6];
  for (int i = 0; i < 12; ++i) u._pad2[i] = 0;

  emit_i("xtrans_launch_rc", bt_hip_launch_xtrans_demosaic_f4(d_raw, d_rgb, &u, nullptr));
  (void)hipDeviceSynchronize();
  const std::vector<bt_float4> out = download_f4(d_rgb, N);
  const Scan s = scan_f4(out, false);
  const double expect = 10000.0 / 65535.0;
  double dev = 0.0;
  long long neutral = 1;
  for (const bt_float4& p : out) {
    dev = std::fmax(dev, std::fabs(double(p.x) - expect));
    dev = std::fmax(dev, std::fabs(double(p.y) - expect));
    dev = std::fmax(dev, std::fabs(double(p.z) - expect));
    if (!(std::fabs(double(p.x - p.y)) <= 1e-4 && std::fabs(double(p.y - p.z)) <= 1e-4)) neutral = 0;
  }
  emit_i("xtrans_nan", s.nan);
  emit_i("xtrans_inf", s.inf);
  emit_i("xtrans_neutral", neutral);
  emit("xtrans_expect", expect);
  emit("xtrans_neutral_dev", dev);
  emit("xtrans_min", s.lo);
  emit("xtrans_max", s.hi);
}

void test_halation() {
  const uint W = 64, H = 64, QW = 16, QH = 16;
  std::vector<bt_float4> h_src(static_cast<size_t>(W) * H);
  for (uint y = 0; y < H; ++y) {
    for (uint x = 0; x < W; ++x) {
      float v = 0.02f + 0.03f * float(x) / float(W);
      if (x >= 28 && x < 36 && y >= 28 && y < 36) {
        h_src[size_t(y) * W + x] = f4v(8.0f, 6.0f, 4.0f, 1.0f);
      } else {
        h_src[size_t(y) * W + x] = f4v(v, v, v, 1.0f);
      }
    }
  }
  const float4* d_src = upload_f4(h_src);
  float4* d_hal = reinterpret_cast<float4*>(d_new(size_t(QW) * QH * sizeof(bt_float4)));
  float4* d_bloom = reinterpret_cast<float4*>(d_new(size_t(QW) * QH * sizeof(bt_float4)));
  float4* d_hal_c = reinterpret_cast<float4*>(d_new(size_t(QW) * QH * sizeof(bt_float4)));
  float4* d_bloom_c = reinterpret_cast<float4*>(d_new(size_t(QW) * QH * sizeof(bt_float4)));
  float4* d_hal_o = reinterpret_cast<float4*>(d_new(size_t(QW) * QH * sizeof(bt_float4)));
  float4* d_bloom_o = reinterpret_cast<float4*>(d_new(size_t(QW) * QH * sizeof(bt_float4)));
  float4* d_dst = reinterpret_cast<float4*>(d_new(size_t(W) * H * sizeof(bt_float4)));

  HalationUniforms hu{};
  hu.width = W;
  hu.height = H;
  hu.q_w = QW;
  hu.q_h = QH;
  hu.threshold = 0.6f;
  hu.hal_strength = 1.0f;
  hu.hal_sigma = 2.0f;
  hu.hal_tint_r = 1.0f;
  hu.hal_tint_g = 0.35f;
  hu.hal_tint_b = 0.15f;
  hu.bloom_strength = 0.8f;
  hu.bloom_sigma = 2.0f;
  hu.has_mask = 0u;
  hu._pad0 = 0u;
  HalationBlurUniforms hb{};
  hb.q_w = QW;
  hb.q_h = QH;
  hb.sigma = hu.hal_sigma;
  hb._pad0 = 0u;

  emit_i("hal_extract_rc", bt_hip_launch_halation_extract_q4_f4(d_src, d_hal, d_bloom, &hu, nullptr));
  emit_i("hal_blur_h_rc", bt_hip_launch_halation_blur_h_f4(d_hal, d_hal_c, &hb, nullptr));
  emit_i("hal_blur_v_rc", bt_hip_launch_halation_blur_v_f4(d_hal_c, d_hal_o, &hb, nullptr));
  emit_i("bloom_blur_h_rc", bt_hip_launch_halation_blur_h_f4(d_bloom, d_bloom_c, &hb, nullptr));
  emit_i("bloom_blur_v_rc", bt_hip_launch_halation_blur_v_f4(d_bloom_c, d_bloom_o, &hb, nullptr));
  emit_i("hal_composite_rc",
         bt_hip_launch_halation_composite_f4(d_src, d_dst, d_hal_o, d_bloom_o, nullptr, &hu,
                                             nullptr));
  (void)hipDeviceSynchronize();

  const std::vector<bt_float4> comp = download_f4(d_dst, size_t(W) * H);
  const std::vector<bt_float4> bl = download_f4(d_bloom_o, size_t(QW) * QH);
  const Scan sc = scan_f4(comp, false);
  const Scan sb = scan_f4(bl, false);
  const Scan ss = scan_f4(h_src, false);
  const uint hidx = 32u * W + 32u;
  emit_i("hal_composite_nan", sc.nan);
  emit_i("hal_composite_inf", sc.inf);
  emit_i("hal_bloom_nan", sb.nan + sb.inf);
  emit("hal_composite_max", sc.hi);
  emit("hal_source_max", ss.hi);
  emit("hal_bloom_max", sb.hi);
  emit("hal_added_at_highlight",
       double(comp[hidx].x) - double(h_src[hidx].x) + double(comp[hidx].y) -
           double(h_src[hidx].y) + double(comp[hidx].z) - double(h_src[hidx].z));
  long long baseline_ok = 1;
  for (size_t i = 0; i < comp.size(); ++i) {
    if (comp[i].x < h_src[i].x - 1e-6f || comp[i].y < h_src[i].y - 1e-6f ||
        comp[i].z < h_src[i].z - 1e-6f) {
      baseline_ok = 0;
    }
  }
  emit_i("hal_never_below_baseline", baseline_ok);
}

void test_retouch_clone() {
  const uint W = 32, H = 32, N = W * H;
  std::vector<bt_float4> h_src(N);
  for (uint y = 0; y < H; ++y) {
    for (uint x = 0; x < W; ++x) {
      h_src[size_t(y) * W + x] = f4v(0.01f * float(x) + 0.002f * float(y),
                                     0.9f - 0.02f * float(x), 0.25f + 0.01f * float(y), 1.0f);
    }
  }
  const float4* d_src = upload_f4(h_src);
  float4* d_dst = reinterpret_cast<float4*>(d_new(size_t(N) * sizeof(bt_float4)));
  const float* d_mask = reinterpret_cast<const float*>(d_new(64));

  RetouchSpotGPU spot{};
  spot.kind = 1u;
  spot._pad0 = 0u;
  spot.cx = 16.0f;
  spot.cy = 16.0f;
  spot.sx = 26.0f;
  spot.sy = 16.0f;
  spot.radius_px = 6.0f;
  spot.feather = 0.2f;
  spot.opacity = 1.0f;
  spot._pad1 = 0.0f;
  RetouchSpotGPU* d_spots = reinterpret_cast<RetouchSpotGPU*>(d_new(sizeof(RetouchSpotGPU)));
  (void)hipMemcpy(d_spots, &spot, sizeof(spot), hipMemcpyHostToDevice);

  RetouchUniforms u{};
  u.width = W;
  u.height = H;
  u.kind = 1u;
  u.flags = 0u;
  u.spot_index = 0u;
  u.patch_w = 15u;
  u.patch_h = 15u;
  u.hx = 9u;
  u.hy = 9u;
  u.omega = 1.5f;

  emit_i("clone_launch_rc", bt_hip_launch_retouch_clone_f4(d_src, d_dst, d_spots, d_mask, &u,
                                                          nullptr));
  (void)hipDeviceSynchronize();
  const std::vector<bt_float4> out = download_f4(d_dst, N);
  long long passthrough_bad = 0;
  for (uint y = 0; y < H; ++y) {
    for (uint x = 0; x < W; ++x) {
      const float dx = float(x) + 0.5f - spot.cx;
      const float dy = float(y) + 0.5f - spot.cy;
      const float t = std::sqrt(dx * dx + dy * dy) / spot.radius_px;
      if (t >= 1.0f) {
        const bt_float4& p = out[size_t(y) * W + x];
        const bt_float4& q = h_src[size_t(y) * W + x];
        if (p.x != q.x || p.y != q.y || p.z != q.z || p.w != q.w) passthrough_bad++;
      }
    }
  }
  const uint cidx = 16u * W + 16u;
  const uint sidx = 16u * W + 26u;
  emit_i("clone_passthrough_bad", passthrough_bad);
  emit("clone_center_x", out[cidx].x);
  emit("clone_center_y", out[cidx].y);
  emit("clone_center_z", out[cidx].z);
  emit("clone_source_x", h_src[sidx].x);
  emit("clone_source_y", h_src[sidx].y);
  emit("clone_source_z", h_src[sidx].z);
  emit_i("clone_alpha_kept", out[cidx].w == h_src[cidx].w ? 1 : 0);
  const Scan sc = scan_f4(out, false);
  emit_i("clone_nan", sc.nan);
  emit_i("clone_inf", sc.inf);
}

void test_ai_preview() {
  const uint W = 16, H = 16, N = W * H;
  std::vector<bt_float4> h_src(static_cast<size_t>(N), f4v(0.18f, 0.18f, 0.18f, 1.0f));
  const float4* d_src = upload_f4(h_src);
  uchar4* d_bgra = reinterpret_cast<uchar4*>(d_new(size_t(N) * sizeof(uchar4)));
  AiPreviewUniforms u{};
  u.src_w = W;
  u.src_h = H;
  u.dst_w = W;
  u.dst_h = H;
  u.exposure = 1.0f;
  u._pad0 = 0.0f;
  u._pad1 = 0.0f;
  u._pad2 = 0.0f;
  emit_i("bgra_launch_rc", bt_hip_launch_ai_preview_bgra8_from_f4(d_src, d_bgra, &u, nullptr));
  (void)hipDeviceSynchronize();
  const std::vector<unsigned char> px = download_u8(reinterpret_cast<const uchar*>(d_bgra),
                                                   static_cast<size_t>(N) * 4);
  long long uniform = 1;
  for (uint i = 0; i < N; ++i) {
    for (int k = 0; k < 4; ++k) {
      if (px[i * 4 + k] != px[k]) uniform = 0;
    }
  }
  emit_i("bgra_b", px[0]);
  emit_i("bgra_g", px[1]);
  emit_i("bgra_r", px[2]);
  emit_i("bgra_a", px[3]);
  emit_i("bgra_uniform", uniform);

  // Scene-linear preview sample over the same frame (identity matrices).
  float4* d_prev = reinterpret_cast<float4*>(d_new(size_t(N) * sizeof(bt_float4)));
  AiMaskPreviewSampleUniforms pu{};
  pu.dst_w = W;
  pu.dst_h = H;
  pu.src_w = W;
  pu.src_h = H;
  pu.flip_mode = 0u;
  pu.crop = f4v(0.0f, 0.0f, 1.0f, 1.0f);
  pu.row0 = f4v(1.0f, 0.0f, 0.0f, 0.0f);
  pu.row1 = f4v(0.0f, 1.0f, 0.0f, 0.0f);
  pu.row2 = f4v(0.0f, 0.0f, 1.0f, 0.0f);
  pu.exposure = 1.0f;
  pu.has_geo_warp = 0u;
  pu.geo_row0 = f4v(1.0f, 0.0f, 0.0f, 0.0f);
  pu.geo_row1 = f4v(0.0f, 1.0f, 0.0f, 0.0f);
  pu.geo_row2 = f4v(0.0f, 0.0f, 1.0f, 0.0f);
  pu.par = 1.0f;
  pu.k1 = 0.0f;
  pu.k2 = 0.0f;
  emit_i("preview_sample_rc",
         bt_hip_launch_ai_mask_preview_sample_f4(d_src, d_prev, &pu, nullptr));
  (void)hipDeviceSynchronize();
  const std::vector<bt_float4> prev = download_f4(d_prev, N);
  const Scan sp = scan_f4(prev, false);
  double err = 0.0;
  for (uint i = 0; i < N; ++i) {
    err = std::fmax(err, std::fabs(double(prev[i].x) - 0.18));
    err = std::fmax(err, std::fabs(double(prev[i].y) - 0.18));
    err = std::fmax(err, std::fabs(double(prev[i].z) - 0.18));
  }
  emit_i("preview_sample_nan", sp.nan + sp.inf);
  emit("preview_sample_err", err);
}

void test_ai_refine() {
  const uint W = 16, H = 16, N = W * H, MW = 8, MH = 8;
  std::vector<bt_float4> h_img(N);
  for (uint y = 0; y < H; ++y) {
    for (uint x = 0; x < W; ++x) {
      const float v = 0.05f + 0.04f * float(x) + 0.01f * float(y);
      h_img[size_t(y) * W + x] = f4v(v, v * 0.8f, v * 0.6f, 1.0f);
    }
  }
  const float4* d_img = upload_f4(h_img);
  std::vector<float> h_mask(static_cast<size_t>(MW) * MH, 1.0f);
  const float* d_coarse = upload_f32(h_mask);
  float* d_out = reinterpret_cast<float*>(d_new(size_t(N) * sizeof(float)));

  AiMaskRefineUniforms u{};
  u.width = W;
  u.height = H;
  u.raw_mask_w = MW;
  u.raw_mask_h = MH;
  u.invert = 0u;
  u.has_box = 0u;
  u.has_fg_seed = 0u;
  u._pad0 = 0u;
  u.feather = 0.1f;
  u.opacity = 1.0f;
  u.box = f4v(0.0f, 0.0f, 0.0f, 0.0f);
  u.fg_color = f4v(0.0f, 0.0f, 0.0f, 0.0f);
  u.bg_color = f4v(0.0f, 0.0f, 0.0f, 0.0f);
  emit_i("refine_launch_rc",
         bt_hip_launch_ai_mask_guided_refine_f4(d_img, d_coarse, d_out, &u, nullptr));
  (void)hipDeviceSynchronize();
  const Scan r = scan_f32(download_f32(d_out, N), true);
  emit_i("refine_nan", r.nan);
  emit_i("refine_inf", r.inf);
  emit_i("refine_range_bad", r.bad_range);
  emit("refine_max", r.hi);
  emit("refine_min", r.lo);

  float* d_out2 = reinterpret_cast<float*>(d_new(size_t(N) * sizeof(float)));
  AiMaskSensorRefineUniforms su{};
  su.width = W;
  su.height = H;
  su.src_w = W;
  su.src_h = H;
  su.raw_mask_w = MW;
  su.raw_mask_h = MH;
  su.flip_mode = 0u;
  su.invert = 0u;
  su.has_box = 0u;
  su.has_fg_seed = 0u;
  su.feather = 0.1f;
  su._pad0 = 0.0f;
  su.crop = f4v(0.0f, 0.0f, 1.0f, 1.0f);
  su.box = f4v(0.0f, 0.0f, 0.0f, 0.0f);
  su.fg_color = f4v(0.0f, 0.0f, 0.0f, 0.0f);
  su.bg_color = f4v(0.0f, 0.0f, 0.0f, 0.0f);
  su.has_geo_warp = 0u;
  su.geo_row0 = f4v(1.0f, 0.0f, 0.0f, 0.0f);
  su.geo_row1 = f4v(0.0f, 1.0f, 0.0f, 0.0f);
  su.geo_row2 = f4v(0.0f, 0.0f, 1.0f, 0.0f);
  su.par = 1.0f;
  su.k1 = 0.0f;
  su.k2 = 0.0f;
  emit_i("sensor_refine_launch_rc",
         bt_hip_launch_ai_mask_sensor_refine_f4(d_img, d_coarse, d_out2, &su, nullptr));
  (void)hipDeviceSynchronize();
  const Scan sr = scan_f32(download_f32(d_out2, N), true);
  emit_i("sensor_refine_nan", sr.nan);
  emit_i("sensor_refine_inf", sr.inf);
  emit_i("sensor_refine_range_bad", sr.bad_range);
  emit("sensor_refine_max", sr.hi);
}

void test_retouch_heal_and_pm() {
  const uint W = 32, H = 32, N = W * H;
  const uint PW = 15, PH = 15, PN = PW * PH;
  std::vector<bt_float4> h_src(N);
  for (uint y = 0; y < H; ++y) {
    for (uint x = 0; x < W; ++x) {
      h_src[size_t(y) * W + x] = f4v(0.05f + 0.02f * float(x), 0.60f - 0.01f * float(y),
                                     0.30f + 0.005f * float(x + y), 1.0f);
    }
  }
  const float4* d_src = upload_f4(h_src);
  float4* d_c0 = reinterpret_cast<float4*>(d_new(size_t(PN) * sizeof(bt_float4)));
  float4* d_c1 = reinterpret_cast<float4*>(d_new(size_t(PN) * sizeof(bt_float4)));
  float4* d_dst = reinterpret_cast<float4*>(d_new(size_t(N) * sizeof(bt_float4)));
  float4* d_nnf0 = reinterpret_cast<float4*>(d_new(size_t(PN) * sizeof(bt_float4)));
  float4* d_nnf1 = reinterpret_cast<float4*>(d_new(size_t(PN) * sizeof(bt_float4)));
  const float* d_mask = reinterpret_cast<const float*>(d_new(64));

  RetouchSpotGPU spot{};
  spot.kind = 0u;
  spot._pad0 = 0u;
  spot.cx = 16.0f;
  spot.cy = 16.0f;
  spot.sx = 26.0f;
  spot.sy = 16.0f;
  spot.radius_px = 5.0f;
  spot.feather = 0.2f;
  spot.opacity = 1.0f;
  spot._pad1 = 0.0f;
  RetouchSpotGPU* d_spots = reinterpret_cast<RetouchSpotGPU*>(d_new(sizeof(RetouchSpotGPU)));
  (void)hipMemcpy(d_spots, &spot, sizeof(spot), hipMemcpyHostToDevice);

  RetouchUniforms u{};
  u.width = W;
  u.height = H;
  u.kind = 0u;
  u.flags = 0u;
  u.spot_index = 0u;
  u.iters = 0u;
  u.patch_w = PW;
  u.patch_h = PH;
  u.hx = 9u;
  u.hy = 9u;
  u.patch_half = 2u;
  u.seed = 0x1234u;
  u.omega = 1.5f;

  emit_i("heal_seed_rc", bt_hip_launch_retouch_heal_seed_f4(d_src, d_c0, d_spots, &u, nullptr));
  emit_i("heal_relax_rc", bt_hip_launch_retouch_heal_relax_f4(d_c0, d_c1, &u, nullptr));
  emit_i("heal_relax2_rc", bt_hip_launch_retouch_heal_relax_f4(d_c1, d_c0, &u, nullptr));
  emit_i("heal_apply_rc",
         bt_hip_launch_retouch_heal_apply_f4(d_src, d_dst, d_c0, d_spots, d_mask, &u, nullptr));
  (void)hipDeviceSynchronize();
  const std::vector<bt_float4> healed = download_f4(d_dst, N);
  const Scan hs = scan_f4(healed, false);
  long long passthrough_bad = 0;
  for (uint y = 0; y < H; ++y) {
    for (uint x = 0; x < W; ++x) {
      const float dx = float(x) + 0.5f - spot.cx;
      const float dy = float(y) + 0.5f - spot.cy;
      const float t = std::sqrt(dx * dx + dy * dy) / spot.radius_px;
      if (t >= 1.0f) {
        const bt_float4& p = healed[size_t(y) * W + x];
        const bt_float4& q = h_src[size_t(y) * W + x];
        if (p.x != q.x || p.y != q.y || p.z != q.z) passthrough_bad++;
      }
    }
  }
  emit_i("heal_nan", hs.nan);
  emit_i("heal_inf", hs.inf);
  emit_i("heal_passthrough_bad", passthrough_bad);

  spot.kind = 2u;
  spot.radius_px = 4.0f;
  (void)hipMemcpy(d_spots, &spot, sizeof(spot), hipMemcpyHostToDevice);
  u.kind = 2u;
  u.flags = 2u;
  emit_i("pm_search_rc",
         bt_hip_launch_retouch_pm_search_f4(d_src, d_nnf0, d_nnf1, d_spots, &u, nullptr));
  (void)hipDeviceSynchronize();
  const std::vector<bt_float4> nnf = download_f4(d_nnf1, PN);
  long long valid = 0, cost_bad = 0;
  double cost_hi = 0.0;
  for (const bt_float4& n : nnf) {
    if (n.w > 0.5f) valid++;
    if (!std::isfinite(n.z)) cost_bad++;
    if (n.w > 0.5f && n.z > cost_hi) cost_hi = n.z;
  }
  emit_i("pm_valid", valid);
  emit_i("pm_cost_bad", cost_bad);
  emit("pm_cost_max", cost_hi);
  u.flags = 0u;
  emit_i("pm_apply_rc",
         bt_hip_launch_retouch_pm_apply_f4(d_src, d_dst, d_nnf1, d_spots, d_mask, &u, nullptr));
  (void)hipDeviceSynchronize();
  const Scan ps = scan_f4(download_f4(d_dst, N), false);
  emit_i("pm_nan", ps.nan);
  emit_i("pm_inf", ps.inf);
  emit("pm_min", ps.lo);
  emit("pm_max", ps.hi);
}

void test_sam31_decode() {
  const uint E = 64, R = 3, N = E * R;
  std::vector<float> h_rows(static_cast<size_t>(N));
  for (uint r = 0; r < R; ++r) {
    for (uint i = 0; i < E; ++i) {
      h_rows[size_t(r) * E + i] = -6.0f + 12.0f * float((i * 7u + r * 13u) % 97u) / 96.0f;
    }
  }
  std::vector<unsigned short> h_half(static_cast<size_t>(N));
  for (size_t i = 0; i < size_t(N); ++i) {
    const __half hf = __float2half(h_rows[i]);
    unsigned short bits = 0;
    std::memcpy(&bits, &hf, 2);
    h_half[i] = bits;
  }
  const float* d_rows_f32 = upload_f32(h_rows);
  __half* d_rows_f16 = reinterpret_cast<__half*>(d_new(size_t(N) * 2));
  (void)hipMemcpy(d_rows_f16, h_half.data(), h_half.size() * 2, hipMemcpyHostToDevice);
  float* d_out_f32 = reinterpret_cast<float*>(d_new(size_t(E) * sizeof(float)));
  float* d_out_f16 = reinterpret_cast<float*>(d_new(size_t(E) * sizeof(float)));

  emit_i("decode_f32_rc", bt_hip_launch_sam31_decode_union_f32(d_rows_f32, d_out_f32, R, E, 1u,
                                                              nullptr));
  emit_i("decode_f16_rc", bt_hip_launch_sam31_decode_union_f16(d_rows_f16, d_out_f16, R, E, 1u,
                                                              nullptr));
  (void)hipDeviceSynchronize();
  const std::vector<float> o32 = download_f32(d_out_f32, E);
  const std::vector<float> o16 = download_f32(d_out_f16, E);
  const Scan s32 = scan_f32(o32, true);
  const Scan s16 = scan_f32(o16, true);
  double diff = 0.0;
  for (uint i = 0; i < E; ++i) diff = std::fmax(diff, std::fabs(double(o32[i]) - double(o16[i])));
  emit_i("decode_f32_nan", s32.nan + s32.inf + s32.bad_range);
  emit_i("decode_f16_nan", s16.nan + s16.inf + s16.bad_range);
  emit("decode_f16_f32_max_diff", diff);
  emit("decode_union_max", s32.hi);
  emit("decode_union_min", s32.lo);
  emit("decode_union_expect_row0", 1.0f / (1.0f + std::exp(-h_rows[0])));
}

void test_sam31_affine() {
  const uint N = 96;
  std::vector<float> h_data(static_cast<size_t>(N));
  for (uint i = 0; i < N; ++i) h_data[i] = -0.4f + 1.8f * float(i) / float(N - 1u);
  float* d_data = upload_f32(h_data);
  emit_i("clamp_affine_rc",
         bt_hip_launch_sam31_clamp_affine_f32(d_data, 0.25f, 0.5f, N, nullptr));
  (void)hipDeviceSynchronize();
  const std::vector<float> aff = download_f32(d_data, N);
  double aff_err = 0.0;
  long long aff_bad = 0;
  for (uint i = 0; i < N; ++i) {
    const float expect = std::min(1.0f, std::max(0.0f, (h_data[i] - 0.25f) / 0.5f));
    aff_err = std::fmax(aff_err, std::fabs(double(aff[i]) - double(expect)));
    if (!(aff[i] >= 0.0f && aff[i] <= 1.0f)) aff_bad++;
  }
  emit("clamp_affine_err", aff_err);
  emit_i("clamp_affine_range_bad", aff_bad);

  emit_i("invert_clamp_rc", bt_hip_launch_sam31_invert_clamp_f32(d_data, 1u, N, nullptr));
  (void)hipDeviceSynchronize();
  const std::vector<float> inv = download_f32(d_data, N);
  double inv_err = 0.0;
  long long inv_bad = 0;
  for (uint i = 0; i < N; ++i) {
    const float expect = std::min(1.0f, std::max(0.0f, 1.0f - aff[i]));
    inv_err = std::fmax(inv_err, std::fabs(double(inv[i]) - double(expect)));
    if (!(inv[i] >= 0.0f && inv[i] <= 1.0f)) inv_bad++;
  }
  emit("invert_clamp_err", inv_err);
  emit_i("invert_clamp_range_bad", inv_bad);
}

void test_sam31_extras() {
  long long nan = 0, inf = 0, rc_bad = 0, range_bad = 0, exact_bad = 0;
  const uint W = 32, H = 32, N = W * H;
  std::vector<float> h_img(static_cast<size_t>(N));
  for (uint y = 0; y < H; ++y) {
    for (uint x = 0; x < W; ++x) {
      h_img[size_t(y) * W + x] = (x >= 12 && x < 20 && y >= 12 && y < 20) ? 0.95f : 0.15f;
    }
  }
  const float* d_img = upload_f32(h_img);
  float* d_rmin = reinterpret_cast<float*>(d_new(size_t(N) * sizeof(float)));
  float* d_rmax = reinterpret_cast<float*>(d_new(size_t(N) * sizeof(float)));
  uchar* d_edge = reinterpret_cast<uchar*>(d_new(size_t(N)));
  const uint UW = 64, UH = 64;
  uchar* d_active = reinterpret_cast<uchar*>(d_new(size_t(UW) * UH));
  float* d_blur = reinterpret_cast<float*>(d_new(size_t(N) * sizeof(float)));
  float* d_blur2 = reinterpret_cast<float*>(d_new(size_t(N) * sizeof(float)));

  rc_bad += bt_hip_launch_sam31_edge_row_minmax_f32(d_img, d_rmin, d_rmax, W, H, 2u, nullptr) != 0;
  rc_bad += bt_hip_launch_sam31_edge_band_f32(d_rmin, d_rmax, d_edge, W, H, 2u, 0.05f, nullptr) != 0;
  rc_bad += bt_hip_launch_sam31_active_upsample_u8(d_edge, d_active, W, UW, UH, nullptr) != 0;
  rc_bad += bt_hip_launch_sam31_box_blur_h_f32(d_img, d_blur, W, H, 2u, nullptr) != 0;
  (void)hipDeviceSynchronize();
  const Scan b1 = scan_f32(download_f32(d_blur, N), true);
  nan += b1.nan;
  inf += b1.inf;
  range_bad += b1.bad_range;
  rc_bad += bt_hip_launch_sam31_box_blur_v_f32(d_blur, d_blur2, W, H, 2u, nullptr) != 0;
  (void)hipDeviceSynchronize();
  const Scan b2 = scan_f32(download_f32(d_blur2, N), true);
  nan += b2.nan;
  inf += b2.inf;
  range_bad += b2.bad_range;
  const std::vector<unsigned char> edge = download_u8(d_edge, N);
  long long edge_ones = 0, edge_bad = 0;
  for (const unsigned char e : edge) {
    if (e > 1) edge_bad++;
    if (e == 1) edge_ones++;
  }
  exact_bad += edge_bad;
  emit_i("sam31_edge_ones", edge_ones);
  const std::vector<unsigned char> active = download_u8(d_active, size_t(UW) * UH);
  long long active_bad = 0, active_ones = 0;
  for (const unsigned char a : active) {
    if (a > 1) active_bad++;
    if (a == 1) active_ones++;
  }
  exact_bad += active_bad;
  emit_i("sam31_active_ones", active_ones);

  const uint MN = 16;
  std::vector<float> h_a(static_cast<size_t>(MN));
  std::vector<float> h_b(static_cast<size_t>(MN));
  for (uint i = 0; i < MN; ++i) {
    h_a[i] = 0.2f + 0.01f * float(i);
    h_b[i] = 0.9f - 0.01f * float(i);
  }
  const float* d_a = upload_f32(h_a);
  const float* d_b = upload_f32(h_b);
  float* d_mb = reinterpret_cast<float*>(d_new(size_t(MN) * sizeof(float)));
  rc_bad += bt_hip_launch_sam31_mul_blur_h_f32(d_a, d_b, d_mb, 4u, 4u, 1u, nullptr) != 0;
  (void)hipDeviceSynchronize();
  const Scan mb = scan_f32(download_f32(d_mb, MN), false);
  nan += mb.nan + mb.inf;

  // HW: He-Sun-Tang 3x3 range solve on a constant moment field.
  std::vector<float> h_mean(static_cast<size_t>(MN), 0.2f);
  std::vector<float> h_meanp(static_cast<size_t>(MN), 0.2f);
  std::vector<float> h_diag(static_cast<size_t>(MN), 0.05f);
  std::vector<float> h_cross(static_cast<size_t>(MN), 0.0f);
  std::vector<float> h_crossp(static_cast<size_t>(MN), 0.05f);
  const float* d_mr = upload_f32(h_mean);
  const float* d_mg = upload_f32(h_mean);
  const float* d_mb2 = upload_f32(h_mean);
  const float* d_mp = upload_f32(h_meanp);
  const float* d_diag = upload_f32(h_diag);
  const float* d_cross = upload_f32(h_cross);
  const float* d_crossp = upload_f32(h_crossp);
  float* d_ar = reinterpret_cast<float*>(d_new(size_t(MN) * sizeof(float)));
  float* d_ag = reinterpret_cast<float*>(d_new(size_t(MN) * sizeof(float)));
  float* d_ab = reinterpret_cast<float*>(d_new(size_t(MN) * sizeof(float)));
  float* d_bv = reinterpret_cast<float*>(d_new(size_t(MN) * sizeof(float)));
  float* d_gout = reinterpret_cast<float*>(d_new(size_t(MN) * sizeof(float)));
  rc_bad += bt_hip_launch_sam31_guided_solve_f32(d_mr, d_mg, d_mb2, d_mp, d_diag, d_cross, d_cross,
                                                  d_diag, d_cross, d_diag, d_crossp, d_crossp,
                                                  d_crossp, d_ar, d_ag, d_ab, d_bv, 1e-3f, MN,
                                                  nullptr) != 0;
  (void)hipDeviceSynchronize();
  const Scan gs = scan_f32(download_f32(d_bv, MN), false);
  nan += gs.nan + gs.inf;
  const float* d_gr = upload_f32(h_mean);
  const float* d_gg = upload_f32(h_mean);
  const float* d_gb = upload_f32(h_mean);
  rc_bad += bt_hip_launch_sam31_guided_apply_f32(d_ar, d_ag, d_ab, d_bv, d_gr, d_gg, d_gb, d_gout,
                                                 MN, nullptr) != 0;
  (void)hipDeviceSynchronize();
  const Scan ga = scan_f32(download_f32(d_gout, MN), true);
  nan += ga.nan + ga.inf;
  range_bad += ga.bad_range;

  // HW: JBF confidence fill + band + gate blend.
  std::vector<float> h_mask4(static_cast<size_t>(MN));
  std::vector<float> h_lut(9);
  for (uint i = 0; i < MN; ++i) h_mask4[i] = float(i % 17u) / 16.0f;
  for (int i = 0; i < 9; ++i) h_lut[size_t(i)] = 1.0f - 0.09f * float(i);
  const float* d_m4 = upload_f32(h_mask4);
  const float* d_lut9 = upload_f32(h_lut);
  float* d_cw = reinterpret_cast<float*>(d_new(size_t(MN) * sizeof(float)));
  rc_bad += bt_hip_launch_sam31_jbf_cw_fill_f32(d_m4, d_cw, d_lut9, MN, 8u, nullptr) != 0;
  (void)hipDeviceSynchronize();
  const Scan cw = scan_f32(download_f32(d_cw, MN), false);
  nan += cw.nan + cw.inf;

  std::vector<unsigned char> h_act8(static_cast<size_t>(MN), 1);
  for (uint i = 0; i < MN; i += 5u) h_act8[i] = 0;
  const uchar* d_act8 = upload_u8(h_act8);
  std::vector<Sam31JbfTapF32> h_taps(3);
  h_taps[0].dx = 0; h_taps[0].dy = 0; h_taps[0].sw = 1.0f;
  h_taps[1].dx = 1; h_taps[1].dy = 1; h_taps[1].sw = 0.5f;
  h_taps[2].dx = -1; h_taps[2].dy = 1; h_taps[2].sw = 0.5f;
  Sam31JbfTapF32* d_taps = reinterpret_cast<Sam31JbfTapF32*>(d_new(3 * sizeof(Sam31JbfTapF32)));
  (void)hipMemcpy(d_taps, h_taps.data(), 3 * sizeof(Sam31JbfTapF32), hipMemcpyHostToDevice);
  std::vector<float> h_col(5);
  for (int i = 0; i < 5; ++i) h_col[size_t(i)] = 1.0f - 0.2f * float(i);
  const float* d_col = upload_f32(h_col);
  float* d_jb = reinterpret_cast<float*>(d_new(size_t(MN) * sizeof(float)));
  rc_bad += bt_hip_launch_sam31_jbf_band_f32(d_gr, d_gg, d_gb, d_m4, d_cw, d_act8, d_taps, d_col,
                                             d_jb, 4u, 4u, 3u, 4u, 1.0f, 4.0f, nullptr) != 0;
  (void)hipDeviceSynchronize();
  const std::vector<float> jb = download_f32(d_jb, MN);
  const Scan js = scan_f32(jb, false);
  nan += js.nan + js.inf;
  for (uint i = 0; i < MN; ++i) {
    if (h_act8[i] == 0 && jb[i] != h_mask4[i]) exact_bad++;
  }

  float* d_gate = reinterpret_cast<float*>(d_new(size_t(MN) * sizeof(float)));
  rc_bad += bt_hip_launch_sam31_gate_blend_f32(d_jb, d_m4, d_gate, MN, nullptr) != 0;
  (void)hipDeviceSynchronize();
  const Scan gt = scan_f32(download_f32(d_gate, MN), true);
  nan += gt.nan + gt.inf;
  range_bad += gt.bad_range;

  // HW: bilinear resample + EXIF fused rotate + BiRefNet union.
  const uint SW = 8, SH = 8, DW = 16, DH = 16;
  std::vector<float> h_small(static_cast<size_t>(SW) * SH);
  for (uint y = 0; y < SH; ++y) {
    for (uint x = 0; x < SW; ++x) h_small[size_t(y) * SW + x] = 0.1f + 0.01f * float(x + y);
  }
  const float* d_small = upload_f32(h_small);
  float* d_big = reinterpret_cast<float*>(d_new(size_t(DW) * DH * sizeof(float)));
  rc_bad += bt_hip_launch_sam31_resample_bilinear_f32(d_small, d_big, SW, SH, DW, DH, nullptr) != 0;
  (void)hipDeviceSynchronize();
  const Scan rbs = scan_f32(download_f32(d_big, size_t(DW) * DH), true);
  nan += rbs.nan + rbs.inf;
  range_bad += rbs.bad_range;

  float* d_rot = reinterpret_cast<float*>(d_new(size_t(SW) * SH * sizeof(float)));
  rc_bad += bt_hip_launch_sam31_resize_rotate_f32(d_small, d_rot, SW, SH, SW, SH, SW, SH, 6u,
                                                  nullptr) != 0;
  (void)hipDeviceSynchronize();
  const Scan rot = scan_f32(download_f32(d_rot, size_t(SW) * SH), true);
  nan += rot.nan + rot.inf;
  range_bad += rot.bad_range;

  std::vector<float> h_br(static_cast<size_t>(MN));
  std::vector<float> h_sam(static_cast<size_t>(MN));
  for (uint i = 0; i < MN; ++i) {
    h_br[i] = float(i) / float(MN);
    h_sam[i] = 1.0f - float(i) / float(MN);
  }
  const float* d_brf = upload_f32(h_br);
  const float* d_samf = upload_f32(h_sam);
  float* d_union = reinterpret_cast<float*>(d_new(size_t(MN) * sizeof(float)));
  rc_bad += bt_hip_launch_sam31_biref_union_f32(d_brf, d_samf, d_union, MN, 0u, nullptr) != 0;
  (void)hipDeviceSynchronize();
  const std::vector<float> uni = download_f32(d_union, MN);
  const Scan un = scan_f32(uni, true);
  nan += un.nan + un.inf;
  range_bad += un.bad_range;
  rc_bad += bt_hip_launch_sam31_biref_union_f32(d_brf, d_samf, d_union, MN, 1u, nullptr) != 0;
  (void)hipDeviceSynchronize();
  const std::vector<float> uni_inv = download_f32(d_union, MN);
  double inv_err = 0.0;
  for (uint i = 0; i < MN; ++i) {
    inv_err = std::fmax(inv_err, std::fabs(double(uni[i]) + double(uni_inv[i]) - 1.0));
  }
  emit("sam31_biref_invert_err", inv_err);

  emit_i("sam31_extra_nan", nan);
  emit_i("sam31_extra_inf", inf);
  emit_i("sam31_extra_rc_bad", rc_bad);
  emit_i("sam31_extra_range_bad", range_bad);
  emit_i("sam31_extra_exact_bad", exact_bad);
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

  printf("sizeof_AiMaskPreviewSampleUniforms=%zu\n", sizeof(AiMaskPreviewSampleUniforms));
  printf("sizeof_AiPreviewUniforms=%zu\n", sizeof(AiPreviewUniforms));
  printf("sizeof_AiMaskRefineUniforms=%zu\n", sizeof(AiMaskRefineUniforms));
  printf("sizeof_AiMaskSensorRefineUniforms=%zu\n", sizeof(AiMaskSensorRefineUniforms));
  printf("sizeof_HalationUniforms=%zu\n", sizeof(HalationUniforms));
  printf("sizeof_HalationBlurUniforms=%zu\n", sizeof(HalationBlurUniforms));
  printf("sizeof_RetouchSpotGPU=%zu\n", sizeof(RetouchSpotGPU));
  printf("sizeof_RetouchUniforms=%zu\n", sizeof(RetouchUniforms));
  printf("sizeof_XTransPrepUniforms=%zu\n", sizeof(XTransPrepUniforms));
  printf("sizeof_Sam31JbfTapF32=%zu\n", sizeof(Sam31JbfTapF32));
  fflush(stdout);

  test_xtrans();
  test_halation();
  test_retouch_clone();
  test_ai_preview();
  test_ai_refine();
  test_retouch_heal_and_pm();
  test_sam31_decode();
  test_sam31_affine();
  test_sam31_extras();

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
    print(f"[INFO] remote compiler: {' '.join((probe.stdout or '').split())}", flush=True)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    driver = OUT_DIR / "smoke_main.hip"
    driver.write_text(SMOKE_SRC, encoding="utf-8")
    setup = remote(f"mkdir -p {REMOTE_DIR}/gpu {REMOTE_DIR}/hip {REMOTE_DIR}/smoke {REMOTE_DIR}/build")
    check("remote_dirs_created", setup.returncode == 0, (setup.stderr or "")[:200])
    for src, dst in ((GPU_DIR, "gpu"), (HIP_DIR, "hip"), (OUT_DIR, "smoke")):
        proc = run(["rsync", "-az", "--delete", f"{src}/",
                    f"{REMOTE_HOST}:{REMOTE_DIR}/{dst}/"], timeout=600.0)
        check(f"sync_{dst}_to_remote", proc.returncode == 0, (proc.stderr or "")[:200])

    tu_names = [name for name, _ in TU_KERNELS]
    compile_parts = []
    for name in tu_names:
        obj = name.replace(".hip", ".o")
        compile_parts.append(f"hipcc {HIP_FLAGS} -Ihip -Igpu -c hip/{name} -o build/{obj}")
    compile_parts.append(f"hipcc {HIP_FLAGS} -Ihip -Igpu -c smoke/smoke_main.hip -o build/smoke.o")
    objs = " ".join(f"build/{name.replace('.hip', '.o')}" for name in tu_names)
    compile_parts.append(f"hipcc {HIP_FLAGS} -o build/smoke_test {objs} build/smoke.o")
    obj_list = " ".join(f"build/{name.replace('.hip', '.o')}" for name in tu_names)
    compile_parts.append(f"nm {obj_list} | grep -c ' T bt_hip_launch'")
    build = remote(f"cd {REMOTE_DIR} && " + " && ".join(compile_parts), timeout=2400.0)
    check("hipcc_compiles_all_five_tus_and_driver", build.returncode == 0,
          (build.stderr or build.stdout)[-1500:])
    if build.returncode != 0:
        return
    warnings = [ln for ln in (build.stderr or "").splitlines() if "warning:" in ln]
    check("hipcc_build_is_warning_free", not warnings, str(warnings[:2]))
    check("launcher_symbols_33_on_remote", build.stdout.strip().endswith("33"),
          build.stdout.strip()[-40:])

    smoke = remote(f"cd {REMOTE_DIR} && ./build/smoke_test", timeout=1200.0)
    check("gpu_smoke_driver_exit0", smoke.returncode == 0,
          (smoke.stderr or smoke.stdout)[-1500:])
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

    check("xtrans_flat_grey_finite_neutral",
          values.get("xtrans_nan") == "0" and values.get("xtrans_inf") == "0" and
          values.get("xtrans_neutral") == "1" and
          float(values.get("xtrans_neutral_dev", "1")) <= 1e-4 and
          float(values.get("xtrans_min", "0")) > 0.0,
          f"nan={values.get('xtrans_nan')} inf={values.get('xtrans_inf')} "
          f"neutral={values.get('xtrans_neutral')} dev={values.get('xtrans_neutral_dev')}")
    print(f"[INFO] xtrans expect={values.get('xtrans_expect')} "
          f"dev={values.get('xtrans_neutral_dev')} max={values.get('xtrans_max')}", flush=True)

    rcs = [values.get(k) for k in ("hal_extract_rc", "hal_blur_h_rc", "hal_blur_v_rc",
                                  "bloom_blur_h_rc", "bloom_blur_v_rc", "hal_composite_rc")]
    check("halation_chain_launches_ok", all(v == "0" for v in rcs), str(rcs))
    check("halation_chain_finite_and_never_below_baseline",
          values.get("hal_composite_nan") == "0" and values.get("hal_composite_inf") == "0" and
          values.get("hal_bloom_nan") == "0" and values.get("hal_never_below_baseline") == "1" and
          float(values.get("hal_composite_max", "0")) >= float(values.get("hal_source_max", "1")),
          f"nan={values.get('hal_composite_nan')} inf={values.get('hal_composite_inf')} "
          f"comp_max={values.get('hal_composite_max')} src_max={values.get('hal_source_max')}")
    check("halation_highlights_bloom",
          float(values.get("hal_bloom_max", "0")) > 0.0 and
          float(values.get("hal_added_at_highlight", "0")) > 0.0,
          f"bloom_max={values.get('hal_bloom_max')} "
          f"added={values.get('hal_added_at_highlight')}")

    check("retouch_clone_passthrough_and_copy",
          values.get("clone_launch_rc") == "0" and values.get("clone_passthrough_bad") == "0" and
          values.get("clone_alpha_kept") == "1" and values.get("clone_nan") == "0" and
          values.get("clone_inf") == "0" and
          abs(float(values.get("clone_center_x", "9")) - float(values.get("clone_source_x", "0"))) <= 1e-7 and
          abs(float(values.get("clone_center_y", "9")) - float(values.get("clone_source_y", "0"))) <= 1e-7 and
          abs(float(values.get("clone_center_z", "9")) - float(values.get("clone_source_z", "0"))) <= 1e-7,
          f"passthrough_bad={values.get('clone_passthrough_bad')} "
          f"center=({values.get('clone_center_x')},{values.get('clone_center_y')},"
          f"{values.get('clone_center_z')}) "
          f"src=({values.get('clone_source_x')},{values.get('clone_source_y')},"
          f"{values.get('clone_source_z')})")

    grey_expect = 0.18 * (0.18 / 1.18) / 0.18
    rgb_lin = 0.18 * (0.18 / 1.18) / 0.18
    srgb_expect = 1.055 * (rgb_lin ** (1.0 / 2.4)) - 0.055
    byte_expect = int(srgb_expect * 255.0 + 0.5)
    got_b = int(values.get("bgra_b", "-1"))
    got_g = int(values.get("bgra_g", "-1"))
    got_r = int(values.get("bgra_r", "-1"))
    got_a = int(values.get("bgra_a", "-1"))
    check("ai_preview_bgra8_packs_mid_grey",
          values.get("bgra_launch_rc") == "0" and values.get("bgra_uniform") == "1" and
          got_a == 255 and abs(got_r - byte_expect) <= 1 and abs(got_g - byte_expect) <= 1 and
          abs(got_b - byte_expect) <= 1,
          f"packed=({got_b},{got_g},{got_r},{got_a}) expect={byte_expect} "
          f"srgb={srgb_expect:.6f} grey={grey_expect:.6f}")

    check("ai_preview_sample_identity_matrix",
          values.get("preview_sample_rc") == "0" and
          values.get("preview_sample_nan") == "0" and
          float(values.get("preview_sample_err", "1")) <= 1e-6,
          f"err={values.get('preview_sample_err')}")

    check("ai_mask_refine_upright_and_sensor_finite_in_range",
          values.get("refine_launch_rc") == "0" and values.get("sensor_refine_launch_rc") == "0" and
          values.get("refine_nan") == "0" and values.get("refine_inf") == "0" and
          values.get("refine_range_bad") == "0" and values.get("sensor_refine_nan") == "0" and
          values.get("sensor_refine_inf") == "0" and values.get("sensor_refine_range_bad") == "0" and
          float(values.get("refine_max", "0")) >= 0.9 and
          float(values.get("sensor_refine_max", "0")) >= 0.9,
          f"refine_max={values.get('refine_max')} "
          f"sensor_max={values.get('sensor_refine_max')}")

    check("retouch_heal_finite_passthrough",
          values.get("heal_seed_rc") == "0" and values.get("heal_relax_rc") == "0" and
          values.get("heal_relax2_rc") == "0" and values.get("heal_apply_rc") == "0" and
          values.get("heal_nan") == "0" and values.get("heal_inf") == "0" and
          values.get("heal_passthrough_bad") == "0",
          f"nan={values.get('heal_nan')} inf={values.get('heal_inf')} "
          f"passthrough_bad={values.get('heal_passthrough_bad')}")
    check("retouch_patchmatch_finite_with_candidates",
          values.get("pm_search_rc") == "0" and values.get("pm_apply_rc") == "0" and
          int(values.get("pm_valid", "0")) > 0 and values.get("pm_cost_bad") == "0" and
          values.get("pm_nan") == "0" and values.get("pm_inf") == "0",
          f"valid={values.get('pm_valid')} cost_max={values.get('pm_cost_max')} "
          f"nan={values.get('pm_nan')}")

    check("sam31_decode_f16_and_f32_agree",
          values.get("decode_f16_rc") == "0" and values.get("decode_f32_rc") == "0" and
          values.get("decode_f32_nan") == "0" and values.get("decode_f16_nan") == "0" and
          float(values.get("decode_f16_f32_max_diff", "1")) <= 1e-3 and
          float(values.get("decode_union_min", "0")) >= 0.0 and
          float(values.get("decode_union_max", "2")) <= 1.0,
          f"max_diff={values.get('decode_f16_f32_max_diff')} "
          f"row0={values.get('decode_union_expect_row0')} "
          f"range=[{values.get('decode_union_min')},{values.get('decode_union_max')}]")

    check("sam31_clamp_affine_exact",
          values.get("clamp_affine_rc") == "0" and
          float(values.get("clamp_affine_err", "1")) <= 1e-6 and
          values.get("clamp_affine_range_bad") == "0",
          f"err={values.get('clamp_affine_err')}")
    check("sam31_invert_clamp_exact",
          values.get("invert_clamp_rc") == "0" and
          float(values.get("invert_clamp_err", "1")) <= 1e-6 and
          values.get("invert_clamp_range_bad") == "0",
          f"err={values.get('invert_clamp_err')}")

    check("sam31_remaining_kernels_clean",
          values.get("sam31_extra_nan") == "0" and values.get("sam31_extra_inf") == "0" and
          values.get("sam31_extra_rc_bad") == "0" and values.get("sam31_extra_range_bad") == "0" and
          values.get("sam31_extra_exact_bad") == "0" and
          float(values.get("sam31_biref_invert_err", "1")) <= 1e-6 and
          int(values.get("sam31_edge_ones", "0")) > 0 and
          int(values.get("sam31_active_ones", "0")) > 0,
          f"nan={values.get('sam31_extra_nan')} inf={values.get('sam31_extra_inf')} "
          f"rc_bad={values.get('sam31_extra_rc_bad')} "
          f"range_bad={values.get('sam31_extra_range_bad')} "
          f"exact_bad={values.get('sam31_extra_exact_bad')}")

    check("hip_api_reports_success", values.get("hip_last_error") == "0",
          f"{values.get('hip_last_error_name')} ({values.get('hip_last_error')})")
    print(f"[INFO] halation bloom_max={values.get('hal_bloom_max')} "
          f"added={values.get('hal_added_at_highlight')} "
          f"decode_diff={values.get('decode_f16_f32_max_diff')} "
          f"xtrans_dev={values.get('xtrans_neutral_dev')} "
          f"bgra=({got_b},{got_g},{got_r},{got_a})", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description="P28-B4c HIP auxiliary FP32 kernels")
    parser.add_argument("--live-hip", action="store_true",
                        help="compile and run the GPU micro-tests on the remote gfx1103 box")
    args = parser.parse_args()
    test_offline()
    if args.live_hip:
        test_live_hip()
    print(f"\nP28-B4c HIP auxiliary kernels: {PASS} passed, {FAIL} failed", flush=True)
    return 0 if FAIL == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
