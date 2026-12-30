#!/usr/bin/env python3
"""P28-B4b — HIP core pipeline kernels (modern_iops, layer_dag, diff_grading, scopes).

Offline (default, macOS / CI safe): proves the four HIP translation units are a
real, complete port of the four Metal core-pipeline files — 22 'kernel void'
entry points (12 + 2 + 2 + 6) with matching names and order, one extern "C"
bt_hip_launch_* launcher each, zero Apple / Metal headers or Metal-only
constructs (no texture2d/texture3d, no [[buffer(, no threadgroup_*), flat LUT
buffer trilinear helpers, HIP atomics and barriers, ABI-locked uniform blocks,
zero banned / fallback tokens, zero absolute workstation paths, balanced braces,
and every Metal FP32 literal preserved in the HIP source.

'--live-hip' adds the real thing: sync 'src/gpu' + 'src/hip' + a small HIP smoke
driver to the headless ROCm box ('catherine'), build all four TUs warning-free
with 'hipcc --offload-arch=gfx1103 -O3 -fno-fast-math -ffp-contract=off
-std=c++20', confirm all 22 bt_hip_launch_* symbols, link the driver and run the
Radeon 780M GPU micro-tests across every kernel family.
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
METAL_DIR = ROOT / "src" / "metal"
MATH_H = HIP_DIR / "pointwise_math.hip.h"
PORTABLE_H = GPU_DIR / "gpu_uniforms_portable.h"
OUT_DIR = Path(tempfile.gettempdir()) / "bt_p28b_b4b_hip_core"

REMOTE_HOST = "catherine"
REMOTE_DIR = "~/builds/blazingtable/b4b-hip"
HIP_ARCH = "gfx1103"
HIP_FLAGS = "--offload-arch=gfx1103 -O3 -fno-fast-math -ffp-contract=off -std=c++20"

TU_NAMES = ["modern_iops_fp32", "layer_dag_fp32", "diff_grading_fp32", "scopes_fp32"]

KERNELS = {
    "modern_iops_fp32": [
        "hotpixels_bayer_u16",
        "cacorrect_rgb_f4",
        "ashift_lens_warp_f4",
        "lens_radial_blur_h_f4",
        "lens_radial_sharpen_v_f4",
        "hazeremoval_f4",
        "lut3d_apply_f4",
        "local_contrast_f4",
        "bilat_l1_1x2_f4",
        "blurs_censor_f4",
        "grain_dither_f4",
        "borders_enlarge_f4",
    ],
    "layer_dag_fp32": ["layer_dag_apply_f4", "layer_dag_finish_f4"],
    "diff_grading_fp32": ["diff_loss_grad_f4", "diff_de00_metric_f4"],
    "scopes_fp32": [
        "clear_pro_scopes_f4",
        "compute_pro_scopes_f4",
        "render_pro_scopes_tex_f4",
        "softproof_colorout_blit_f4",
        "softproof_colorout_pack16_f4",
        "softproof_colorout_pack8_f4",
    ],
}

# ABI: every uniform block these kernels consume is sizeof/offset-locked in its TU.
EXPECTED_UNIFORM_SIZES = {
    "modern_iops_fp32": {
        "HotPixelsUniforms": 16, "CaCorrectRgbUniforms": 16, "AShiftLensUniforms": 96,
        "LensSharpUniforms": 16, "HazeUniforms": 32, "Lut3DUniforms": 64,
        "LocalContrastUniforms": 32, "BlurCensorUniforms": 32, "GrainDitherUniforms": 32,
        "BordersUniforms": 48,
    },
    "layer_dag_fp32": {
        "LayerDagUniforms": 48, "LayerGpuLayer": 560, "MaskShapeF32": 48,
        "MaskEvalUniforms": 400, "FusedPointwiseUniforms": 1408,
    },
    "diff_grading_fp32": {},
    "scopes_fp32": {
        "ProScopeClearUniforms": 16, "ProScopesUniforms": 32, "ProScopeRenderUniforms": 16,
        "SoftProofUniforms": 32, "ColorOutUniforms": 160,
    },
}

EXPECTED_SIZEOF_KEYS = {
    "sizeof_HotPixelsUniforms": 16,
    "sizeof_AShiftLensUniforms": 96,
    "sizeof_Lut3DUniforms": 64,
    "sizeof_DiffGradeUniforms": 368,
    "sizeof_LayerDagUniforms": 48,
    "sizeof_LayerGpuLayer": 560,
    "sizeof_MaskEvalUniforms": 400,
    "sizeof_FusedPointwiseUniforms": 1408,
    "sizeof_ProScopesUniforms": 32,
    "sizeof_SoftProofUniforms": 32,
    "sizeof_ColorOutUniforms": 160,
}

BANNED_METAL = [
    "texture2d", "texture3d", "access::", "[[buffer(", "[[texture(", "threadgroup_",
    "thread_index_in_threadgroup", "threadgroup_position_in_grid", "function_constant",
    "using namespace metal", "kernel void", "simd_float", "simd_uint", "metal_stdlib",
    "MTL", "#import", "@interface", "Objective", "mem_flags", "atomic_fetch_",
]

BANNED_FALLBACK = [
    "Depth " + "Anything", "depth_" + "anything", "CL" + "IP", "LFM" + "3", "MetalFX",
    "onnxruntime", "VST", "DWT", "dark" + "table", "--use_fast_math", "-ffast-math",
    "-Ofast", "-funsafe-math",
]

FP16_RE = re.compile(r"\b(?:half|__half|half2|_Float16|f16|fp16)\b")
FLOAT_LIT_RE = re.compile(r"(?<![A-Za-z0-9_.])(\d+\.\d*|\.\d+)(?:[eE][-+]?\d+)?f?")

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


def hip_text(tu: str) -> str:
    return (HIP_DIR / f"{tu}.hip").read_text(encoding="utf-8")


def metal_text(tu: str) -> str:
    return (METAL_DIR / f"{tu}.metal").read_text(encoding="utf-8")


def trilerp_body(text: str) -> str:
    start = text.find("static __device__ inline float4 bt_trilerp_clamp4_rgba")
    if start < 0:
        return ""
    end = text.find("\n}\n", start)
    return "" if end < 0 else re.sub(r"\s+", " ", text[start:end])


def test_files_present() -> None:
    for path in (MATH_H, PORTABLE_H):
        check(f"file_present_{path.name}", path.is_file(), str(path))
    for tu in TU_NAMES:
        path = HIP_DIR / f"{tu}.hip"
        check(f"hip_file_present_{path.name}", path.is_file(), str(path))
        metal = METAL_DIR / f"{tu}.metal"
        check(f"metal_source_present_{metal.name}", metal.is_file(), str(metal))


def test_kernel_surface() -> None:
    total = 0
    for tu in TU_NAMES:
        text = hip_text(tu)
        names = re.findall(r'extern "C" __global__ void (\w+)\(', text)
        want = KERNELS[tu]
        total += len(names)
        check(f"{tu}_kernel_count_{len(want)}", names == want, f"got {names}")
        if (METAL_DIR / f"{tu}.metal").is_file():
            metal_names = re.findall(r"kernel\s+void\s+(\w+)", metal_text(tu))
            check(f"{tu}_kernel_names_match_metal", names == metal_names,
                  f"diff={sorted(set(names) ^ set(metal_names))}")
        launchers = re.findall(r'extern "C" int bt_hip_launch_(\w+)\(', text)
        check(f"{tu}_launcher_per_kernel", sorted(launchers) == sorted(want),
              f"count={len(launchers)} diff={sorted(set(launchers) ^ set(want))}")
        check(f"{tu}_launchers_are_extern_c",
              text.count('extern "C" int bt_hip_launch_') == len(want),
              str(text.count('extern "C" int bt_hip_launch_')))
        ok, detail = balanced(text)
        check(f"{tu}_braces_balanced", ok, detail)
        check(f"{tu}_launchers_device_guarded",
              "#ifndef __HIP_DEVICE_COMPILE__" in text and text.rstrip().endswith(
                  "#endif  // __HIP_DEVICE_COMPILE__"),
              "host launchers must not compile in the device pass")
        check(f"{tu}_includes_pointwise_math_header",
              include_targets(text) == {'"pointwise_math.hip.h"'}, str(sorted(include_targets(text))))
    check("total_kernel_count_22", total == 22, f"got {total}")


def test_no_apple_or_metal_surface() -> None:
    hits = []
    for tu in TU_NAMES:
        code = strip_comments(hip_text(tu))
        for token in BANNED_METAL:
            if token in code:
                hits.append(f"{tu}:{token}")
    check("zero_apple_or_metal_tokens", not hits, str(hits[:6]))

    uint_hits = []
    for tu in TU_NAMES:
        code = strip_comments(hip_text(tu))
        for token in BANNED_FALLBACK:
            if token in code:
                uint_hits.append(f"{tu}:{token}")
    check("zero_banned_model_or_fallback_tokens", not uint_hits, str(uint_hits[:6]))

    fp16_hits = []
    for tu in TU_NAMES:
        code = strip_comments(hip_text(tu))
        if FP16_RE.search(code):
            fp16_hits.append(f"{tu}:{FP16_RE.search(code).group(0)}")
    check("zero_fp16_quantization", not fp16_hits, str(fp16_hits[:4]))

    path_hits = []
    tokens = ["/Us" + "ers/", "/Vol" + "umes/", "/ho" + "me/", "C:\\\\"]
    for tu in TU_NAMES:
        text = hip_text(tu)
        for token in tokens:
            if token in text:
                path_hits.append(f"{tu}:{token}")
    check("zero_absolute_local_paths", not path_hits, str(path_hits[:4]))


def test_flat_buffers_replace_textures() -> None:
    mi = hip_text("modern_iops_fp32")
    sc = hip_text("scopes_fp32")
    check("trilerp_helper_in_lut3d_tu",
          "static __device__ inline float4 bt_trilerp_clamp4_rgba" in mi and
          "static __device__ inline float3 bt_trilerp_clamp4(" in mi)
    check("trilerp_helper_in_scopes_tu",
          "static __device__ inline float4 bt_trilerp_clamp4_rgba" in sc and
          "static __device__ inline float3 bt_trilerp_clamp4(" in sc)
    check("trilerp_helpers_identical_across_tus",
          bool(trilerp_body(mi)) and trilerp_body(mi) == trilerp_body(sc),
          "helper bodies must match exactly")
    check("trilerp_uses_texel_centre_and_r_fastest",
          "- 0.5f" in trilerp_body(mi) and "bt_clamp(x0, 0, last)" in trilerp_body(mi) and
          "uint(ya) * d + uint(za) * d2" in trilerp_body(mi))
    check("lut_dim_parameterised",
          "uint lut_dim" in mi and "uint lut_dim" in sc and
          "gamut_lut_dim" in sc, "flat LUT buffers carry an explicit edge dimension")
    check("write_textures_are_flat_buffers",
          "float4* dst, const unsigned int* density" in sc and
          "float4* out_buf" in hip_text("layer_dag_fp32"))


def test_atomics_and_barriers() -> None:
    sc = hip_text("scopes_fp32")
    ld = hip_text("layer_dag_fp32")
    df = hip_text("diff_grading_fp32")
    check("scopes_use_hip_atomics",
          "atomicAdd(&vs[" in sc and "atomicAdd(&wf[" in sc and "atomicAdd(&pd[" in sc and
          "atomicMin(&metrics[6], lq)" in sc and "atomicMax(&metrics[7], lq)" in sc)
    check("layer_dag_audit_uses_atomicadd", "atomicAdd(&audit[0], 1u)" in ld)
    check("diff_reduction_uses_shared_and_syncthreads",
          "__shared__ float tg[kDiffGroupThreads]" in df and df.count("__syncthreads()") >= 2)
    check("no_metal_atomic_or_barrier_left",
          all("atomic_fetch_" not in hip_text(t) and "threadgroup_barrier" not in hip_text(t)
              for t in TU_NAMES))


def test_abi_locks() -> None:
    for tu, expected in EXPECTED_UNIFORM_SIZES.items():
        text = hip_text(tu)
        asserts = dict((n, int(v)) for n, v in
                       re.findall(r"sizeof\((\w+)\) == (\d+)", text))
        missing = {k: v for k, v in expected.items() if asserts.get(k) != v}
        check(f"{tu}_uniform_abi_locks", not missing, str(missing))
    check("diff_grade_uniforms_lock",
          "static_assert(sizeof(DiffGradeUniforms) == 92 * sizeof(float)" in
          hip_text("diff_grading_fp32"))
    check("offset_locks_present",
          "offsetof(AShiftLensUniforms, h_row0) == 16" in hip_text("modern_iops_fp32") and
          "offsetof(LayerGpuLayer, mf_cx) == 512" in hip_text("layer_dag_fp32") and
          "offsetof(ColorOutUniforms, ix2) == 144" in hip_text("scopes_fp32"))


def test_numeric_literal_parity() -> None:
    # WHY: the shared pointwise_math.hip.h carries the canonical colour-science
    # WHY: constants (curve node hues, sigma scales), so a literal moved into the
    # WHY: shared header still counts as preserved.
    header_lits = {m.group(1).rstrip("f") for m in
                   FLOAT_LIT_RE.finditer(strip_comments(MATH_H.read_text(encoding="utf-8")))}
    for tu in TU_NAMES:
        if not (METAL_DIR / f"{tu}.metal").is_file():
            continue
        metal_lits = {m.group(1).rstrip("f") for m in
                      FLOAT_LIT_RE.finditer(strip_comments(metal_text(tu)))}
        hip_lits = {m.group(1).rstrip("f") for m in
                    FLOAT_LIT_RE.finditer(strip_comments(hip_text(tu)))}
        hip_lits |= header_lits
        missing = sorted(lit for lit in metal_lits if lit not in hip_lits)
        check(f"{tu}_every_metal_fp32_literal_preserved", not missing, str(missing[:10]))


def test_numerics_contract() -> None:
    for tu in TU_NAMES:
        code = strip_comments(hip_text(tu))
        check(f"{tu}_no_fast_math_tokens",
              all(tok not in code for tok in ("-ffast-math", "--use_fast_math", "-Ofast")),
              "translation units carry no fast-math flags")
    mi = hip_text("modern_iops_fp32")
    check("hotpixels_threshold_guard_preserved",
          "bt_max(u.threshold * 16383.0f, 16.0f)" in mi and "1152921504606846976" not in mi)
    check("cacorrect_weight_epsilon_preserved",
          "dg * dg / 0.002f" in mi and "0.25f" in mi)
    check("bilat_log2e_constant_preserved", "1.4426950408889634f" in mi)
    check("diff_de2000_constant_preserved",
          "6103515625.0f" in hip_text("diff_grading_fp32") and
          "0.008856451679f" in hip_text("diff_grading_fp32"))
    check("scopes_hue_targets_preserved",
          "0.0859f" in hip_text("scopes_fp32") and "0.0174532925f" in hip_text("scopes_fp32"))
    # WHY: MSL select(hi, lo, c) is (c ? lo : hi); the sRGB transfer helpers must
    # WHY: keep that polarity or the default colorspace-0 LUT3D path inverts.
    mi_code = strip_comments(mi)
    check("srgb_transfer_select_polarity_preserved",
          "v.x <= 0.0031308f ? lo.x : hi.x" in mi_code and
          "s.x <= 0.04045f ? lo.x : hi.x" in mi_code and
          "v.x <= 0.0031308f ? hi.x : lo.x" not in mi_code and
          "s.x <= 0.04045f ? hi.x : lo.x" not in mi_code,
          "lin_rec2020_to_srgb_oetf / srgb_oetf_to_lin_rec2020 must use lo below the knee")


def test_offline() -> None:
    test_files_present()
    test_kernel_surface()
    test_no_apple_or_metal_surface()
    test_flat_buffers_replace_textures()
    test_atomics_and_barriers()
    test_abi_locks()
    test_numeric_literal_parity()
    test_numerics_contract()


# WHY: --live-hip is the only place this suite needs the network — the offline
# WHY: surface checks stay runnable on macOS and in CI.
# HW: the target is the headless ROCm box, arch gfx1103, wave32.

SMOKE_SRC = r"""// Blazingtable P28-B4b — HIP core pipeline GPU micro-test driver for gfx1103.
//
// Links the four core-pipeline HIP objects through their thin extern "C"
// launchers and prints key=value lines the Python harness asserts on. Every
// allocation stays far below 64 MiB: decide-engine.service shares the 14 GiB
// UMA pool on this box.
#include "../hip/pointwise_math.hip.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

struct DiffGradeUniforms {
  uint width;
  uint height;
  uint group_count;
  uint temp_active;
  uint wb_toe;
  float skin_weight;
  float p[19];
  float eps[19];
  float hi[19];
  float wb_cam[9];
  float wb_cam_inv[9];
  float cs_hue_center_rad;
  float cs_hue_range_rad;
  float cs_chroma_min;
  float cs_luma_min;
  float cs_luma_max;
  float cs_falloff;
  float sk_anchor_hue_rad;
  float sk_anchor_chroma;
  float sk_anchor_luma;
  float sk_hue_range_rad;
  float sk_smoothness;
};

extern "C" {
int bt_hip_launch_hotpixels_bayer_u16(const ushort*, ushort*, const HotPixelsUniforms*, hipStream_t);
int bt_hip_launch_cacorrect_rgb_f4(const float4*, float4*, const CaCorrectRgbUniforms*, hipStream_t);
int bt_hip_launch_ashift_lens_warp_f4(const float4*, float4*, const AShiftLensUniforms*, hipStream_t);
int bt_hip_launch_lens_radial_blur_h_f4(const float4*, float4*, const LensSharpUniforms*, hipStream_t);
int bt_hip_launch_lens_radial_sharpen_v_f4(const float4*, const float4*, float4*,
                                           const LensSharpUniforms*, hipStream_t);
int bt_hip_launch_hazeremoval_f4(const float4*, float4*, const HazeUniforms*, hipStream_t);
int bt_hip_launch_lut3d_apply_f4(const float4*, float4*, const float*, const float4*, uint32_t,
                                 const Lut3DUniforms*, hipStream_t);
int bt_hip_launch_local_contrast_f4(const float4*, float4*, const LocalContrastUniforms*, hipStream_t);
int bt_hip_launch_bilat_l1_1x2_f4(const float4*, float4*, const LocalContrastUniforms*, hipStream_t);
int bt_hip_launch_blurs_censor_f4(const float4*, float4*, const float*, const BlurCensorUniforms*,
                                  hipStream_t);
int bt_hip_launch_grain_dither_f4(const float4*, float4*, const GrainDitherUniforms*, hipStream_t);
int bt_hip_launch_borders_enlarge_f4(const float4*, float4*, const BordersUniforms*, hipStream_t);
int bt_hip_launch_layer_dag_apply_f4(const float4*, float4*, const LayerDagUniforms*,
                                     const LayerGpuLayer*, const MaskEvalUniforms*,
                                     const MaskShapeF32*, const float2*, const float*,
                                     const float*, const float*, const float*, const float*,
                                     const float*, const float*, const float*, const float*,
                                     const float*, hipStream_t);
int bt_hip_launch_layer_dag_finish_f4(const float4*, float4*, const LayerDagUniforms*,
                                      const LayerGpuLayer*, const MaskEvalUniforms*,
                                      const MaskShapeF32*, const float2*, const float*,
                                      const float*, const float*, const float*, const float*,
                                      const float*, const float*, const float*, const float*,
                                      const FusedPointwiseUniforms*, const float4*, const float4*,
                                      const float*, unsigned int*, const float*, float4*,
                                      uint32_t, uint32_t, hipStream_t);
int bt_hip_launch_diff_loss_grad_f4(const float4*, const float4*, float*,
                                    const DiffGradeUniforms*, hipStream_t);
int bt_hip_launch_diff_de00_metric_f4(const float4*, const float4*, float*,
                                      const DiffGradeUniforms*, hipStream_t);
int bt_hip_launch_clear_pro_scopes_f4(unsigned int*, unsigned int*, unsigned int*,
                                      const ProScopeClearUniforms*, hipStream_t);
int bt_hip_launch_compute_pro_scopes_f4(const float4*, unsigned int*, unsigned int*,
                                        unsigned int*, unsigned int*, const ColorOutUniforms*,
                                        const ProScopesUniforms*, const float4*, uint32_t,
                                        hipStream_t);
int bt_hip_launch_render_pro_scopes_tex_f4(float4*, uint32_t, uint32_t, const unsigned int*,
                                           const ProScopeRenderUniforms*, hipStream_t);
int bt_hip_launch_softproof_colorout_blit_f4(const float4*, unsigned int*, unsigned int*,
                                             const SoftProofUniforms*, float4*, uint32_t, uint32_t,
                                             const float4*, uint32_t, hipStream_t);
int bt_hip_launch_softproof_colorout_pack16_f4(const float4*, ushort4*, unsigned int*,
                                               unsigned int*, const SoftProofUniforms*,
                                               const float4*, uint32_t, hipStream_t);
int bt_hip_launch_softproof_colorout_pack8_f4(const float4*, uchar4*, unsigned int*,
                                              unsigned int*, const SoftProofUniforms*,
                                              const float4*, uint32_t, hipStream_t);
}

namespace {

int g_rc_bad = 0;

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

void* upload_raw(const void* src, size_t bytes) {
  void* d = d_new(bytes);
  if (bytes) (void)hipMemcpy(d, src, bytes, hipMemcpyHostToDevice);
  return d;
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
  v.x = r; v.y = g; v.z = b; v.w = a;
  return v;
}

void emit(const char* key, double value) { printf("%s=%.9g\n", key, value); }
void emit_i(const char* key, long long value) { printf("%s=%lld\n", key, value); }

void note(const char* tag, int rc) {
  if (rc != 0) { ++g_rc_bad; printf("launch_rc_bad_%s=%d\n", tag, rc); }
  const hipError_t e = hipGetLastError();
  if (e != hipSuccess) { ++g_rc_bad; printf("last_error_bad_%s=%d\n", tag, int(e)); }
}

void audit_f4(const std::vector<bt_float4>& v, const char* tag) {
  long long nan_c = 0, inf_c = 0;
  float mn = 1e30f, mx = -1e30f;
  for (const bt_float4& p : v) {
    const float c[4] = {p.x, p.y, p.z, p.w};
    for (int i = 0; i < 4; ++i) {
      if (std::isnan(c[i])) ++nan_c;
      else if (std::isinf(c[i])) ++inf_c;
      else { if (c[i] < mn) mn = c[i]; if (c[i] > mx) mx = c[i]; }
    }
  }
  printf("%s_nan=%lld\n", tag, nan_c);
  printf("%s_inf=%lld\n", tag, inf_c);
  printf("%s_min=%.9g\n", tag, double(mn));
  printf("%s_max=%.9g\n", tag, double(mx));
}

void audit_u16(const std::vector<unsigned short>& v, const char* tag) {
  long long mx = 0, mn = 65535;
  for (unsigned short s : v) {
    const long long v64 = static_cast<long long>(s);
    if (v64 > mx) mx = v64;
    if (v64 < mn) mn = v64;
  }
  printf("%s_min=%lld\n", tag, mn);
  printf("%s_max=%lld\n", tag, mx);
}

std::vector<bt_float4> make_gradient(uint w, uint h) {
  std::vector<bt_float4> v(size_t(w) * h);
  for (uint y = 0; y < h; ++y)
    for (uint x = 0; x < w; ++x)
      v[size_t(y) * w + x] = f4v(float(x + 1) / float(w + 2), float(y + 1) / float(h + 2),
                                 0.05f + 0.2f * float((x + y) % 5), 1.0f);
  return v;
}

std::vector<bt_float4> make_identity_lut(uint n) {
  std::vector<bt_float4> lut(size_t(n) * n * n);
  for (uint z = 0; z < n; ++z)
    for (uint y = 0; y < n; ++y)
      for (uint x = 0; x < n; ++x)
        lut[size_t(x) + size_t(y) * n + size_t(z) * n * n] =
            f4v(float(x) / float(n - 1u), float(y) / float(n - 1u), float(z) / float(n - 1u), 1.0f);
  return lut;
}

ColorOutUniforms identity_colorout(uint w, uint h, uint transfer_mode) {
  ColorOutUniforms u{};
  u.width = w; u.height = h; u.transfer_mode = transfer_mode; u.flags = 0;
  u.row0 = f4v(1, 0, 0, 0); u.row1 = f4v(0, 1, 0, 0); u.row2 = f4v(0, 0, 1, 0);
  u.ox0 = f4v(1, 0, 0, 0); u.ox1 = f4v(0, 1, 0, 0); u.ox2 = f4v(0, 0, 1, 0);
  u.ix0 = f4v(1, 0, 0, 0); u.ix1 = f4v(0, 1, 0, 0); u.ix2 = f4v(0, 0, 1, 0);
  return u;
}

// WHY: a 3D texture filter places texel centres at (i + 0.5) / N, so an
// WHY: identity transfer function is encoded as value[i] = (i + 0.5) / N and the
// WHY: probe values stay inside [0.5/N, 1 - 0.5/N] where clamp-to-edge cannot
// WHY: saturate; the interpolated result must then equal the input exactly.
std::vector<bt_float4> make_identity_lut_centred(uint n) {
  std::vector<bt_float4> lut(size_t(n) * n * n);
  for (uint z = 0; z < n; ++z)
    for (uint y = 0; y < n; ++y)
      for (uint x = 0; x < n; ++x)
        lut[size_t(x) + size_t(y) * n + size_t(z) * n * n] =
            f4v((float(x) + 0.5f) / float(n), (float(y) + 0.5f) / float(n),
                (float(z) + 0.5f) / float(n), 1.0f);
  return lut;
}

void test_lut3d() {
  const uint N = 17, W = 16, H = 12, NP = W * H;
  const std::vector<bt_float4> lut = make_identity_lut_centred(N);
  std::vector<bt_float4> h_src(size_t(NP), f4v(0.5f, 0.5f, 0.5f, 1.0f));
  for (uint y = 0; y < H; ++y) {
    for (uint x = 0; x < W; ++x) {
      const float r = 0.06f + 0.88f * float(x) / float(W - 1u);
      const float g = 0.06f + 0.88f * float(y) / float(H - 1u);
      const float b = 0.06f + 0.88f * float((x * 7u + y * 3u) % 97u) / 96.0f;
      h_src[size_t(y) * W + x] = f4v(r, g, b, 1.0f);
    }
  }
  const float4* d_src = upload_f4(h_src);
  float4* d_dst = reinterpret_cast<float4*>(d_new(size_t(NP) * sizeof(bt_float4)));
  const float* d_mask = reinterpret_cast<const float*>(d_new(size_t(NP) * sizeof(float)));
  const float4* d_lut = reinterpret_cast<const float4*>(upload_raw(lut.data(),
                                                   lut.size() * sizeof(bt_float4)));
  Lut3DUniforms u{};
  u.width = W; u.height = H; u.colorspace = 2u; u.has_mask = 0u; u.opacity = 1.0f;
  u.dom_min = f4v(0, 0, 0, 0);
  u.dom_max = f4v(1, 1, 1, 0);
  note("lut3d", bt_hip_launch_lut3d_apply_f4(d_src, d_dst, d_mask, d_lut, N, &u, nullptr));
  (void)hipDeviceSynchronize();
  const std::vector<bt_float4> out = download_f4(d_dst, NP);
  float max_err = 0.0f;
  for (size_t i = 0; i < out.size(); ++i) {
    max_err = std::max(max_err, std::fabs(out[i].x - h_src[i].x));
    max_err = std::max(max_err, std::fabs(out[i].y - h_src[i].y));
    max_err = std::max(max_err, std::fabs(out[i].z - h_src[i].z));
  }
  emit("lut3d_identity_max_err", double(max_err));
  audit_f4(out, "lut3d");
}

// WHY: colorspace 0 (sRGB, the Lut3DParams default) is the path that routes through
// WHY: lin_rec2020_to_srgb_oetf / srgb_oetf_to_lin_rec2020; an identity 3D LUT must
// WHY: round-trip scene-linear values, which pins the Metal select(hi, lo, c) polarity.
void test_lut3d_srgb() {
  const uint N = 17, W = 4, H = 1, NP = W * H;
  const std::vector<bt_float4> lut = make_identity_lut_centred(N);
  const float probes[W] = {0.05f, 0.18f, 0.5f, 0.9f};
  std::vector<bt_float4> h_src(static_cast<size_t>(NP), f4v(0, 0, 0, 1));
  for (uint x = 0; x < W; ++x) h_src[x] = f4v(probes[x], probes[x], probes[x], 1.0f);
  const float4* d_src = upload_f4(h_src);
  float4* d_dst = reinterpret_cast<float4*>(d_new(size_t(NP) * sizeof(bt_float4)));
  const float* d_mask = reinterpret_cast<const float*>(d_new(size_t(NP) * sizeof(float)));
  const float4* d_lut = reinterpret_cast<const float4*>(upload_raw(lut.data(),
                                                   lut.size() * sizeof(bt_float4)));
  Lut3DUniforms u{};
  u.width = W; u.height = H; u.colorspace = 0u; u.has_mask = 0u; u.opacity = 1.0f;
  u.dom_min = f4v(0, 0, 0, 0);
  u.dom_max = f4v(1, 1, 1, 0);
  note("lut3d_srgb", bt_hip_launch_lut3d_apply_f4(d_src, d_dst, d_mask, d_lut, N, &u, nullptr));
  (void)hipDeviceSynchronize();
  const std::vector<bt_float4> out = download_f4(d_dst, NP);
  float max_err = 0.0f;
  for (size_t i = 0; i < out.size(); ++i) {
    max_err = std::max(max_err, std::fabs(out[i].x - h_src[i].x));
    max_err = std::max(max_err, std::fabs(out[i].y - h_src[i].y));
    max_err = std::max(max_err, std::fabs(out[i].z - h_src[i].z));
  }
  emit("lut3d_srgb_identity_max_err", double(max_err));
  emit("lut3d_srgb_0p18", double(out[1].x));
  emit("lut3d_srgb_0p5", double(out[2].x));
  emit("lut3d_srgb_0p9", double(out[3].x));
  audit_f4(out, "lut3d_srgb");
}

void test_modern_misc() {
  const uint W = 32, H = 24, NP = W * H;
  const std::vector<bt_float4> h_src = make_gradient(W, H);
  const float4* d_src = upload_f4(h_src);
  float4* d_dst = reinterpret_cast<float4*>(d_new(size_t(NP) * sizeof(bt_float4)));
  const float* d_zero_mask = reinterpret_cast<const float*>(d_new(size_t(NP) * sizeof(float)));

  CaCorrectRgbUniforms cu{};
  cu.width = W; cu.height = H; cu.radius = 4.0f; cu.strength = 0.75f;
  note("cacorrect", bt_hip_launch_cacorrect_rgb_f4(d_src, d_dst, &cu, nullptr));
  (void)hipDeviceSynchronize();
  audit_f4(download_f4(d_dst, NP), "cacorrect");

  AShiftLensUniforms au{};
  au.src_w = W; au.src_h = H; au.dst_w = W; au.dst_h = H;
  au.h_row0 = f4v(1, 0, 0, 1); au.h_row1 = f4v(0, 1, 0, 1); au.h_row2 = f4v(0, 0, 1, 1);
  au.k1 = 0.0f; au.k2 = 0.0f; au.tca_r = 1.0f; au.tca_b = 1.0f; au.vig_corr = 0.0f; au.par = 1.0f;
  au.lens_sharpness = 0.0f; au._pad1 = 0.0f;
  note("ashift", bt_hip_launch_ashift_lens_warp_f4(d_src, d_dst, &au, nullptr));
  (void)hipDeviceSynchronize();
  const std::vector<bt_float4> aout = download_f4(d_dst, NP);
  float aerr = 0.0f;
  for (size_t i = 0; i < aout.size(); ++i) {
    aerr = std::max(aerr, std::fabs(aout[i].x - h_src[i].x));
    aerr = std::max(aerr, std::fabs(aout[i].y - h_src[i].y));
    aerr = std::max(aerr, std::fabs(aout[i].z - h_src[i].z));
  }
  emit("ashift_identity_err", double(aerr));

  float4* tmp = reinterpret_cast<float4*>(d_new(size_t(NP) * sizeof(bt_float4)));
  LensSharpUniforms ls{};
  ls.width = W; ls.height = H; ls.strength = 1.0f; ls._pad0 = 0.0f;
  note("lens_h", bt_hip_launch_lens_radial_blur_h_f4(d_src, tmp, &ls, nullptr));
  (void)hipDeviceSynchronize();
  audit_f4(download_f4(tmp, NP), "lens_h");
  note("lens_v", bt_hip_launch_lens_radial_sharpen_v_f4(d_src, tmp, d_dst, &ls, nullptr));
  (void)hipDeviceSynchronize();
  audit_f4(download_f4(d_dst, NP), "lens_sharpen");

  HazeUniforms hu{};
  hu.width = W; hu.height = H; hu.strength = 0.30f; hu.distance = 0.5f;
  hu.airlight = f4v(0.95f, 0.95f, 0.98f, 1.0f);
  note("haze", bt_hip_launch_hazeremoval_f4(d_src, d_dst, &hu, nullptr));
  (void)hipDeviceSynchronize();
  audit_f4(download_f4(d_dst, NP), "haze");

  LocalContrastUniforms lc{};
  lc.width = W; lc.height = H; lc.mode = 0u; lc.radius = 4u;
  lc.f0 = 0.20f; lc.f1 = 0.0f; lc.f2 = 0.50f; lc.f3 = 0.04f;
  note("local_contrast", bt_hip_launch_local_contrast_f4(d_src, d_dst, &lc, nullptr));
  (void)hipDeviceSynchronize();
  audit_f4(download_f4(d_dst, NP), "local_contrast");

  LocalContrastUniforms bl{};
  bl.width = W; bl.height = H; bl.mode = 1u; bl.radius = 1u;
  bl.f0 = 0.30f; bl.f1 = 0.20f; bl.f2 = 0.05f; bl.f3 = 2.0f;
  note("bilat", bt_hip_launch_bilat_l1_1x2_f4(d_src, d_dst, &bl, nullptr));
  (void)hipDeviceSynchronize();
  audit_f4(download_f4(d_dst, NP), "bilat");

  BlurCensorUniforms bu{};
  bu.width = W; bu.height = H; bu.mode = 0u; bu.radius = 2u;
  bu.angle_rad = 0.3f; bu.pixelate = 0.0f; bu.has_mask = 0u; bu.opacity = 1.0f;
  note("blurs", bt_hip_launch_blurs_censor_f4(d_src, d_dst, d_zero_mask, &bu, nullptr));
  (void)hipDeviceSynchronize();
  audit_f4(download_f4(d_dst, NP), "blurs");

  std::vector<unsigned short> h_raw(size_t(W) * H);
  for (size_t i = 0; i < h_raw.size(); ++i) h_raw[i] = (unsigned short)(1000u + ((i * 37u) % 2000u));
  const ushort* d_raw = reinterpret_cast<const ushort*>(upload_raw(h_raw.data(),
                                                                  h_raw.size() * sizeof(unsigned short)));
  ushort* d_raw_out = reinterpret_cast<ushort*>(d_new(h_raw.size() * sizeof(unsigned short)));
  HotPixelsUniforms hp{};
  hp.raw_width = W; hp.raw_height = H; hp.threshold = 0.001f; hp.strength = 0.5f;
  note("hotpixels", bt_hip_launch_hotpixels_bayer_u16(d_raw, d_raw_out, &hp, nullptr));
  (void)hipDeviceSynchronize();
  std::vector<unsigned short> h_out(h_raw.size(), 0);
  (void)hipMemcpy(h_out.data(), d_raw_out, h_out.size() * sizeof(unsigned short),
                  hipMemcpyDeviceToHost);
  long long changed = 0;
  for (size_t i = 0; i < h_out.size(); ++i) if (h_out[i] != h_raw[i]) ++changed;
  emit_i("hotpixels_changed", changed);
  audit_u16(h_out, "hotpixels_out");
}

void test_grain_and_borders() {
  const uint W = 24, H = 16, NP = W * H;
  const std::vector<bt_float4> h_src = make_gradient(W, H);
  const float4* d_src = upload_f4(h_src);
  float4* d_a = reinterpret_cast<float4*>(d_new(size_t(NP) * sizeof(bt_float4)));
  float4* d_b = reinterpret_cast<float4*>(d_new(size_t(NP) * sizeof(bt_float4)));

  GrainDitherUniforms gu{};
  gu.width = W; gu.height = H; gu.grain_en = 1u; gu.dither_en = 1u;
  gu.grain_strength = 0.40f; gu.grain_scale = 1600.0f; gu.midtones_bias = 0.5f;
  gu.dither_amp = 0.002f;
  note("grain_a", bt_hip_launch_grain_dither_f4(d_src, d_a, &gu, nullptr));
  note("grain_b", bt_hip_launch_grain_dither_f4(d_src, d_b, &gu, nullptr));
  (void)hipDeviceSynchronize();
  const std::vector<bt_float4> a = download_f4(d_a, NP);
  const std::vector<bt_float4> b = download_f4(d_b, NP);
  audit_f4(a, "grain");
  long long same = 1;
  for (size_t i = 0; i < a.size(); ++i) {
    if (a[i].x != b[i].x || a[i].y != b[i].y || a[i].z != b[i].z || a[i].w != b[i].w) same = 0;
  }
  emit_i("grain_deterministic", same);

  const uint SW = 8, SH = 8, DW = 12, DH = 12, OX = 2, OY = 2;
  const std::vector<bt_float4> b_src = make_gradient(SW, SH);
  const float4* d_bsrc = upload_f4(b_src);
  float4* d_bdst = reinterpret_cast<float4*>(d_new(size_t(DW) * DH * sizeof(bt_float4)));
  BordersUniforms bdr{};
  bdr.src_w = SW; bdr.src_h = SH; bdr.dst_w = DW; bdr.dst_h = DH;
  bdr.off_x = OX; bdr.off_y = OY; bdr._pad0 = 0u; bdr._pad1 = 0u;
  bdr.fill_color = f4v(0.20f, 0.30f, 0.40f, 1.0f);
  note("borders", bt_hip_launch_borders_enlarge_f4(d_bsrc, d_bdst, &bdr, nullptr));
  (void)hipDeviceSynchronize();
  const std::vector<bt_float4> bout = download_f4(d_bdst, DW * DH);
  audit_f4(bout, "borders");
  emit("borders_fill_err", double(std::fabs(bout[0].x - 0.20f) + std::fabs(bout[0].y - 0.30f) +
                                  std::fabs(bout[0].z - 0.40f)));
  const bt_float4 inner = bout[size_t(OY) * DW + OX];
  emit("borders_inner_err", double(std::fabs(inner.x - b_src[0].x) +
                                   std::fabs(inner.y - b_src[0].y) +
                                   std::fabs(inner.z - b_src[0].z)));
}

void test_layer_dag() {
  const uint W = 16, H = 12, NP = W * H;
  const std::vector<bt_float4> h_src = make_gradient(W, H);
  const float4* d_src = upload_f4(h_src);
  float4* d_dst = reinterpret_cast<float4*>(d_new(size_t(NP) * sizeof(bt_float4)));
  float4* d_dst2 = reinterpret_cast<float4*>(d_new(size_t(NP) * sizeof(bt_float4)));

  LayerGpuLayer* d_layers = reinterpret_cast<LayerGpuLayer*>(d_new(sizeof(LayerGpuLayer)));
  const MaskEvalUniforms* d_masks =
      reinterpret_cast<const MaskEvalUniforms*>(d_new(sizeof(MaskEvalUniforms)));
  const MaskShapeF32* d_shapes =
      reinterpret_cast<const MaskShapeF32*>(d_new(sizeof(MaskShapeF32)));
  const float2* d_verts = reinterpret_cast<const float2*>(d_new(sizeof(float2)));
  const float* d_curve = reinterpret_cast<const float*>(d_new(16 * sizeof(float)));
  const float* d_m = reinterpret_cast<const float*>(d_new(64 * sizeof(float)));
  const float* d_aux = reinterpret_cast<const float*>(d_new(32 * sizeof(float)));

  LayerDagUniforms h{};
  h.width = W; h.height = H; h.layer_count = 0u; h.flip_mode = 0u;
  h.crop_cx = 0.0f; h.crop_cy = 0.0f; h.crop_cw = 1.0f; h.crop_ch = 1.0f;
  h.flags = 0u; h.tail_sbits = 0u;
  note("layer_apply", bt_hip_launch_layer_dag_apply_f4(
                          d_src, d_dst, &h, d_layers, d_masks, d_shapes, d_verts, d_curve,
                          d_m, d_m, d_m, d_m, d_m, d_m, d_m, d_m, d_aux, nullptr));
  (void)hipDeviceSynchronize();
  const std::vector<bt_float4> aout = download_f4(d_dst, NP);
  audit_f4(aout, "layer_apply");
  float pass_err = 0.0f;
  for (size_t i = 0; i < aout.size(); ++i) {
    pass_err = std::max(pass_err, std::fabs(aout[i].x - h_src[i].x));
    pass_err = std::max(pass_err, std::fabs(aout[i].y - h_src[i].y));
    pass_err = std::max(pass_err, std::fabs(aout[i].z - h_src[i].z));
  }
  emit("layer_apply_pass_err", double(pass_err));

  LayerGpuLayer layer{};
  layer.op = LAYER_OP_EXPOSURE;
  layer.flags = 0u;
  layer.exp_black = 0.0f; layer.exp_scale = 2.0f; layer.exp_blend = 0.0f; layer.exp_opacity = 1.0f;
  (void)hipMemcpy(d_layers, &layer, sizeof(layer), hipMemcpyHostToDevice);
  h.layer_count = 1u;
  note("layer_apply_exposure", bt_hip_launch_layer_dag_apply_f4(
                                   d_src, d_dst, &h, d_layers, d_masks, d_shapes, d_verts, d_curve,
                                   d_m, d_m, d_m, d_m, d_m, d_m, d_m, d_m, d_aux, nullptr));
  (void)hipDeviceSynchronize();
  const std::vector<bt_float4> eout = download_f4(d_dst, NP);
  float scale_err = 0.0f;
  for (size_t i = 0; i < eout.size(); ++i)
    scale_err = std::max(scale_err, std::fabs(eout[i].x - 2.0f * h_src[i].x));
  emit("layer_apply_exposure_err", double(scale_err));
  audit_f4(eout, "layer_exposure");

  h.layer_count = 0u;
  const FusedPointwiseUniforms* d_u =
      reinterpret_cast<const FusedPointwiseUniforms*>(d_new(sizeof(FusedPointwiseUniforms)));
  const float4* d_dhsm = reinterpret_cast<const float4*>(d_new(sizeof(bt_float4)));
  const float4* d_dlook = reinterpret_cast<const float4*>(d_new(sizeof(bt_float4)));
  const float* d_dtc = reinterpret_cast<const float*>(d_new(sizeof(float)));
  unsigned int* d_audit = reinterpret_cast<unsigned int*>(d_new(4 * sizeof(unsigned int)));
  float4* d_outbuf = reinterpret_cast<float4*>(d_new(size_t(NP) * sizeof(bt_float4)));
  note("layer_finish", bt_hip_launch_layer_dag_finish_f4(
                           d_src, d_dst2, &h, d_layers, d_masks, d_shapes, d_verts, d_curve,
                           d_m, d_m, d_m, d_m, d_m, d_m, d_m, d_m, d_u, d_dhsm, d_dlook, d_dtc,
                           d_audit, d_aux, d_outbuf, W, H, nullptr));
  (void)hipDeviceSynchronize();
  const std::vector<bt_float4> fout = download_f4(d_dst2, NP);
  audit_f4(fout, "layer_finish");
  float ferr = 0.0f;
  for (size_t i = 0; i < fout.size(); ++i) {
    ferr = std::max(ferr, std::fabs(fout[i].x - h_src[i].x));
    ferr = std::max(ferr, std::fabs(fout[i].y - h_src[i].y));
    ferr = std::max(ferr, std::fabs(fout[i].z - h_src[i].z));
  }
  emit("layer_finish_pass_err", double(ferr));
  unsigned int audit[4] = {0, 0, 0, 0};
  (void)hipMemcpy(audit, d_audit, sizeof(audit), hipMemcpyDeviceToHost);
  emit_i("layer_finish_audit_nan", audit[0]);
  emit_i("layer_finish_audit_inf", audit[1]);
  const std::vector<bt_float4> blit = download_f4(d_outbuf, NP);
  long long blit_nonzero = 0;
  for (const bt_float4& p : blit) if (p.w != 0.0f) ++blit_nonzero;
  emit_i("layer_finish_blit_untouched", blit_nonzero == 0 ? 1 : 0);
}

void test_diff() {
  const uint W = 8, H = 8, NP = W * H;
  const uint groups = (NP + 31u) / 32u;
  const std::vector<bt_float4> h_ref = make_gradient(W, H);
  const float4* d_ref = upload_f4(h_ref);
  const float4* d_cand = upload_f4(h_ref);

  DiffGradeUniforms u{};
  u.width = W; u.height = H; u.group_count = groups;
  u.temp_active = 0u; u.wb_toe = 0u; u.skin_weight = 1.0f;
  for (int i = 0; i < 19; ++i) { u.p[i] = 0.0f; u.eps[i] = 0.0f; u.hi[i] = 4.0f; }

  float* d_part_metric = reinterpret_cast<float*>(d_new(size_t(groups) * 5u * sizeof(float)));
  note("diff_metric", bt_hip_launch_diff_de00_metric_f4(d_cand, d_ref, d_part_metric, &u, nullptr));
  (void)hipDeviceSynchronize();
  std::vector<float> metric(size_t(groups) * 5u, 1.0f);
  (void)hipMemcpy(metric.data(), d_part_metric, metric.size() * sizeof(float),
                  hipMemcpyDeviceToHost);
  double de_sum = 0.0, de_skin_sum = 0.0, gate_sum = 0.0, pix_sum = 0.0;
  float de_max = 0.0f;
  for (uint g = 0; g < groups; ++g) {
    de_sum += double(metric[size_t(g) * 5 + 0]);
    de_skin_sum += double(metric[size_t(g) * 5 + 1]);
    gate_sum += double(metric[size_t(g) * 5 + 2]);
    pix_sum += double(metric[size_t(g) * 5 + 3]);
    de_max = std::max(de_max, std::fabs(metric[size_t(g) * 5 + 0]));
  }
  emit("diff_de00_self_sum", de_sum);
  emit("diff_de00_self_skin_sum", de_skin_sum);
  emit("diff_de00_self_gate_sum", gate_sum);
  emit("diff_de00_self_pix_sum", pix_sum);
  emit("diff_de00_self_max_partial", double(de_max));

  float* d_part_loss = reinterpret_cast<float*>(d_new(size_t(groups) * 80u * sizeof(float)));
  note("diff_loss", bt_hip_launch_diff_loss_grad_f4(d_cand, d_ref, d_part_loss, &u, nullptr));
  (void)hipDeviceSynchronize();
  std::vector<float> loss(size_t(groups) * 80u, 0.0f);
  (void)hipMemcpy(loss.data(), d_part_loss, loss.size() * sizeof(float), hipMemcpyDeviceToHost);
  long long f_nan = 0, f_inf = 0;
  double loss_all = 0.0, gate_all = 0.0;
  for (uint g = 0; g < groups; ++g) {
    for (int a = 0; a < 80; ++a) {
      const float v = loss[size_t(g) * 80u + a];
      if (std::isnan(v)) ++f_nan;
      else if (std::isinf(v)) ++f_inf;
    }
    loss_all += double(loss[size_t(g) * 80u + 76]);
    gate_all += double(loss[size_t(g) * 80u + 78]);
  }
  emit_i("diff_loss_nan", f_nan);
  emit_i("diff_loss_inf", f_inf);
  emit("diff_loss_all", loss_all);
  emit("diff_loss_gate_sum", gate_all);
  emit("diff_pixel_count", double(NP));
}

void test_scopes() {
  const uint W = 64, H = 48, NP = W * H;
  const uint VS_N = 256u * 256u, WF_N = 256u * 128u, PD_N = 384u * 128u;
  const std::vector<bt_float4> h_src = make_gradient(W, H);
  const float4* d_src = upload_f4(h_src);
  unsigned int* d_vs = reinterpret_cast<unsigned int*>(d_new(size_t(VS_N) * sizeof(unsigned int)));
  unsigned int* d_wf = reinterpret_cast<unsigned int*>(d_new(size_t(WF_N) * sizeof(unsigned int)));
  unsigned int* d_pd = reinterpret_cast<unsigned int*>(d_new(size_t(PD_N) * sizeof(unsigned int)));
  unsigned int* d_metrics =
      reinterpret_cast<unsigned int*>(d_new(16u * sizeof(unsigned int)));
  unsigned int seed[16] = {0};
  seed[6] = 0xFFFFFFFFu;
  (void)hipMemcpy(d_metrics, seed, sizeof(seed), hipMemcpyHostToDevice);

  ProScopeClearUniforms clr{};
  clr.vs_n = VS_N; clr.wf_n = WF_N; clr.pd_n = PD_N; clr.pad = 0u;
  note("clear_scopes", bt_hip_launch_clear_pro_scopes_f4(d_vs, d_wf, d_pd, &clr, nullptr));
  (void)hipDeviceSynchronize();
  const std::vector<bt_float4> lut = make_identity_lut(33u);
  const float4* d_lut = reinterpret_cast<const float4*>(upload_raw(lut.data(),
                                                 lut.size() * sizeof(bt_float4)));

  const ColorOutUniforms cou = identity_colorout(W, H, 3u);
  ProScopesUniforms pu{};
  pu.width = W; pu.height = H; pu.flags = 4u; pu.sample_mask = 0u;
  pu.gamut_threshold = 0.5f; pu.scope_gain = 0.75f;
  pu.lut_scale = 32.0f / 33.0f; pu.lut_offset = 0.5f / 33.0f;
  note("compute_scopes", bt_hip_launch_compute_pro_scopes_f4(
                             d_src, d_vs, d_wf, d_pd, d_metrics, &cou, &pu, d_lut, 33u, nullptr));
  (void)hipDeviceSynchronize();

  std::vector<unsigned int> vs(VS_N, 0), wf(WF_N, 0), pd(PD_N, 0);
  (void)hipMemcpy(vs.data(), d_vs, vs.size() * sizeof(unsigned int), hipMemcpyDeviceToHost);
  (void)hipMemcpy(wf.data(), d_wf, wf.size() * sizeof(unsigned int), hipMemcpyDeviceToHost);
  (void)hipMemcpy(pd.data(), d_pd, pd.size() * sizeof(unsigned int), hipMemcpyDeviceToHost);
  long long vs_sum = 0, wf_sum = 0, pd_sum = 0;
  for (unsigned int c : vs) vs_sum += c;
  for (unsigned int c : wf) wf_sum += c;
  for (unsigned int c : pd) pd_sum += c;
  emit_i("scopes_vs_sum", vs_sum);
  emit_i("scopes_wf_sum", wf_sum);
  emit_i("scopes_pd_sum", pd_sum);
  emit_i("scopes_expected_pixels", NP);

  unsigned int metrics[16] = {0};
  (void)hipMemcpy(metrics, d_metrics, sizeof(metrics), hipMemcpyDeviceToHost);
  emit_i("scopes_samples", metrics[0]);
  emit_i("scopes_gamut_total", metrics[5]);
  emit_i("scopes_luma_min", metrics[6]);
  emit_i("scopes_luma_max", metrics[7]);
  emit_i("scopes_hue_sum", metrics[2]);
  emit_i("scopes_luma_min_le_max", metrics[6] <= metrics[7] ? 1 : 0);

  const uint TW = 256, TH = 256;
  float4* d_img = reinterpret_cast<float4*>(d_new(size_t(TW) * TH * sizeof(bt_float4)));
  ProScopeRenderUniforms ru{};
  ru.kind = 0u; ru.out_w = TW; ru.out_h = TH; ru.gain = 0.85f;
  note("render_vs", bt_hip_launch_render_pro_scopes_tex_f4(d_img, TW, TH, d_vs, &ru, nullptr));
  (void)hipDeviceSynchronize();
  const std::vector<bt_float4> vimg = download_f4(d_img, TW * TH);
  audit_f4(vimg, "scopes_render_vs");
  long long nonbg = 0;
  for (const bt_float4& p : vimg) {
    if (std::fabs(p.x - 0.030f) > 1e-3f || std::fabs(p.y - 0.034f) > 1e-3f ||
        std::fabs(p.z - 0.042f) > 1e-3f) ++nonbg;
  }
  emit_i("scopes_render_vs_nonbg", nonbg);

  ProScopeRenderUniforms rw{};
  rw.kind = 1u; rw.out_w = 256u; rw.out_h = 128u; rw.gain = 0.85f;
  float4* d_wimg = reinterpret_cast<float4*>(d_new(size_t(256u) * 128u * sizeof(bt_float4)));
  note("render_wf", bt_hip_launch_render_pro_scopes_tex_f4(d_wimg, 256u, 128u, d_wf, &rw, nullptr));
  (void)hipDeviceSynchronize();
  audit_f4(download_f4(d_wimg, 256u * 128u), "scopes_render_wf");

  ProScopeRenderUniforms rp{};
  rp.kind = 2u; rp.out_w = 384u; rp.out_h = 128u; rp.gain = 0.85f;
  float4* d_pimg = reinterpret_cast<float4*>(d_new(size_t(384u) * 128u * sizeof(bt_float4)));
  note("render_pd", bt_hip_launch_render_pro_scopes_tex_f4(d_pimg, 384u, 128u, d_pd, &rp, nullptr));
  (void)hipDeviceSynchronize();
  audit_f4(download_f4(d_pimg, 384u * 128u), "scopes_render_pd");
}

void test_softproof() {
  const uint N = 33u, W = 8, H = 6, NP = W * H;
  const std::vector<bt_float4> lut = make_identity_lut(N);
  const float4* d_lut = reinterpret_cast<const float4*>(upload_raw(lut.data(),
                                                 lut.size() * sizeof(bt_float4)));
  std::vector<bt_float4> h_src(size_t(NP), f4v(0.5f, 0.5f, 0.5f, 1.0f));
  for (uint i = 0; i < NP; ++i) h_src[i] = f4v(0.5f, 0.5f, 0.5f, 1.0f);
  const float4* d_src = upload_f4(h_src);

  SoftProofUniforms sp{};
  sp.width = W; sp.height = H; sp.flags = 0u; sp.gamut_threshold = 0.5f;
  sp.lut_scale = float(N - 1u) / float(N); sp.lut_offset = 0.5f / float(N);
  sp.warn_strength = 1.0f; sp._pad0 = 0.0f;
  unsigned int* d_audit = reinterpret_cast<unsigned int*>(d_new(4u * sizeof(unsigned int)));
  unsigned int* d_counters = reinterpret_cast<unsigned int*>(d_new(16u * sizeof(unsigned int)));

  ushort4* d_p16 = reinterpret_cast<ushort4*>(d_new(size_t(NP) * sizeof(ushort4)));
  note("sp_pack16", bt_hip_launch_softproof_colorout_pack16_f4(
                        d_src, d_p16, d_audit, d_counters, &sp, d_lut, N, nullptr));
  (void)hipDeviceSynchronize();
  std::vector<unsigned short> p16(size_t(NP) * 4u, 0);
  (void)hipMemcpy(p16.data(), d_p16, p16.size() * sizeof(unsigned short), hipMemcpyDeviceToHost);
  long long lsb16 = 0, alpha16_bad = 0;
  for (uint i = 0; i < NP; ++i) {
    for (int c = 0; c < 3; ++c) {
      const long long got = (long long)p16[size_t(i) * 4 + c];
      const long long want = (long long)std::lround(0.5 * 65535.0);
      const long long d = got > want ? got - want : want - got;
      if (d > lsb16) lsb16 = d;
    }
    if (p16[size_t(i) * 4 + 3] != 65535) ++alpha16_bad;
  }
  emit_i("sp_pack16_mid_lsb", lsb16);
  emit_i("sp_pack16_alpha_bad", alpha16_bad);

  uchar4* d_p8 = reinterpret_cast<uchar4*>(d_new(size_t(NP) * sizeof(uchar4)));
  note("sp_pack8", bt_hip_launch_softproof_colorout_pack8_f4(
                       d_src, d_p8, d_audit, d_counters, &sp, d_lut, N, nullptr));
  (void)hipDeviceSynchronize();
  std::vector<unsigned char> p8(size_t(NP) * 4u, 0);
  (void)hipMemcpy(p8.data(), d_p8, p8.size(), hipMemcpyDeviceToHost);
  long long lsb8 = 0, alpha8_bad = 0;
  for (uint i = 0; i < NP; ++i) {
    for (int c = 0; c < 3; ++c) {
      const long long got = (long long)p8[size_t(i) * 4 + c];
      const long long want = (long long)std::lround(0.5 * 255.0);
      const long long d = got > want ? got - want : want - got;
      if (d > lsb8) lsb8 = d;
    }
    if (p8[size_t(i) * 4 + 3] != 255) ++alpha8_bad;
  }
  emit_i("sp_pack8_mid_lsb", lsb8);
  emit_i("sp_pack8_alpha_bad", alpha8_bad);

  float4* d_blit = reinterpret_cast<float4*>(d_new(size_t(NP) * sizeof(bt_float4)));
  note("sp_blit", bt_hip_launch_softproof_colorout_blit_f4(
                      d_src, d_counters, d_audit, &sp, d_blit, W, H, d_lut, N, nullptr));
  (void)hipDeviceSynchronize();
  const std::vector<bt_float4> blit = download_f4(d_blit, NP);
  audit_f4(blit, "sp_blit");
  float blit_err = 0.0f;
  for (const bt_float4& p : blit) {
    blit_err = std::max(blit_err, std::fabs(p.x - 0.5f));
    blit_err = std::max(blit_err, std::fabs(p.y - 0.5f));
    blit_err = std::max(blit_err, std::fabs(p.z - 0.5f));
  }
  emit("sp_blit_mid_err", double(blit_err));

  unsigned int audit[4] = {0, 0, 0, 0};
  (void)hipMemcpy(audit, d_audit, sizeof(audit), hipMemcpyDeviceToHost);
  emit_i("sp_audit_nan", audit[0]);
  emit_i("sp_audit_inf", audit[1]);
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

  printf("sizeof_HotPixelsUniforms=%zu\n", sizeof(HotPixelsUniforms));
  printf("sizeof_AShiftLensUniforms=%zu\n", sizeof(AShiftLensUniforms));
  printf("sizeof_Lut3DUniforms=%zu\n", sizeof(Lut3DUniforms));
  printf("sizeof_DiffGradeUniforms=%zu\n", sizeof(DiffGradeUniforms));
  printf("sizeof_LayerDagUniforms=%zu\n", sizeof(LayerDagUniforms));
  printf("sizeof_LayerGpuLayer=%zu\n", sizeof(LayerGpuLayer));
  printf("sizeof_MaskEvalUniforms=%zu\n", sizeof(MaskEvalUniforms));
  printf("sizeof_FusedPointwiseUniforms=%zu\n", sizeof(FusedPointwiseUniforms));
  printf("sizeof_ProScopesUniforms=%zu\n", sizeof(ProScopesUniforms));
  printf("sizeof_SoftProofUniforms=%zu\n", sizeof(SoftProofUniforms));
  printf("sizeof_ColorOutUniforms=%zu\n", sizeof(ColorOutUniforms));
  fflush(stdout);

  test_lut3d();
  test_lut3d_srgb();
  test_modern_misc();
  test_grain_and_borders();
  test_layer_dag();
  test_diff();
  test_scopes();
  test_softproof();

  printf("launch_rc_bad=%d\n", g_rc_bad);
  const hipError_t last = hipGetLastError();
  printf("hip_last_error=%d\n", int(last));
  printf("hip_last_error_name=%s\n", hipGetErrorName(last));
  fflush(stdout);
  return (last == hipSuccess && g_rc_bad == 0) ? 0 : 1;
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
        proc = run(["rsync", "-az", "--delete", f"{src}/", f"{REMOTE_HOST}:{REMOTE_DIR}/{dst}/"],
                   timeout=600.0)
        check(f"sync_{dst}_to_remote", proc.returncode == 0, (proc.stderr or "")[:200])

    compile_cmds = " && ".join(
        f"hipcc {HIP_FLAGS} -Ihip -Igpu -c hip/{tu}.hip -o build/{tu}.o" for tu in TU_NAMES)
    build = remote(
        f"cd {REMOTE_DIR} && rm -f build/*.o && "
        f"{compile_cmds} && "
        f"hipcc {HIP_FLAGS} -Ihip -Igpu -c smoke/smoke_main.hip -o build/smoke.o && "
        f"hipcc {HIP_FLAGS} -o build/smoke_core build/{TU_NAMES[0]}.o build/{TU_NAMES[1]}.o "
        f"build/{TU_NAMES[2]}.o build/{TU_NAMES[3]}.o build/smoke.o && "
        f"nm build/{TU_NAMES[0]}.o build/{TU_NAMES[1]}.o build/{TU_NAMES[2]}.o "
        f"build/{TU_NAMES[3]}.o | grep ' T bt_hip_launch_' | awk '{{print $3}}' | sort",
        timeout=2400.0)
    check("hipcc_compiles_four_core_tus_and_links_driver", build.returncode == 0,
          (build.stderr or build.stdout)[-1500:])
    if build.returncode != 0:
        return
    warnings = [ln for ln in (build.stderr or "").splitlines() if "warning:" in ln]
    check("hipcc_build_is_warning_free", not warnings, str(warnings[:3]))

    symbols = {ln.strip() for ln in build.stdout.splitlines() if ln.strip().startswith("bt_hip_")}
    want_symbols = {f"bt_hip_launch_{k}" for tu in TU_NAMES for k in KERNELS[tu]}
    check("launcher_symbols_22_on_remote", symbols == want_symbols,
          f"got={len(symbols)} missing={sorted(want_symbols - symbols)[:6]} "
          f"extra={sorted(symbols - want_symbols)[:6]}")

    smoke = remote(f"cd {REMOTE_DIR} && ./build/smoke_core", timeout=1200.0)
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

    for key, want in EXPECTED_SIZEOF_KEYS.items():
        got = values.get(key)
        check(f"hipcc_{key}", got is not None and int(got) == want, f"got {got}, want {want}")

    check("lut3d_identity_lut_exact",
          float(values.get("lut3d_identity_max_err", "1")) < 1e-5 and
          values.get("lut3d_nan") == "0" and values.get("lut3d_inf") == "0",
          f"err={values.get('lut3d_identity_max_err')} nan={values.get('lut3d_nan')} "
          f"inf={values.get('lut3d_inf')}")
    check("lut3d_srgb_default_colorspace_identity_exact",
          float(values.get("lut3d_srgb_identity_max_err", "1")) < 1e-5 and
          abs(float(values.get("lut3d_srgb_0p18", "1")) - 0.18) < 1e-5 and
          abs(float(values.get("lut3d_srgb_0p5", "1")) - 0.5) < 1e-5 and
          abs(float(values.get("lut3d_srgb_0p9", "1")) - 0.9) < 1e-5 and
          values.get("lut3d_srgb_nan") == "0" and values.get("lut3d_srgb_inf") == "0",
          f"err={values.get('lut3d_srgb_identity_max_err')} "
          f"0.18={values.get('lut3d_srgb_0p18')} 0.5={values.get('lut3d_srgb_0p5')} "
          f"0.9={values.get('lut3d_srgb_0p9')}")

    check("borders_enlarge_clean",
          values.get("borders_nan") == "0" and values.get("borders_inf") == "0" and
          float(values.get("borders_fill_err", "9")) < 1e-6 and
          float(values.get("borders_inner_err", "9")) < 1e-6,
          f"nan={values.get('borders_nan')} inf={values.get('borders_inf')} "
          f"fill={values.get('borders_fill_err')} inner={values.get('borders_inner_err')}")
    check("grain_dither_clean_and_deterministic",
          values.get("grain_nan") == "0" and values.get("grain_inf") == "0" and
          values.get("grain_deterministic") == "1",
          f"nan={values.get('grain_nan')} inf={values.get('grain_inf')} "
          f"deterministic={values.get('grain_deterministic')}")

    check("layer_dag_apply_passthrough_finite",
          values.get("layer_apply_nan") == "0" and values.get("layer_apply_inf") == "0" and
          float(values.get("layer_apply_pass_err", "9")) == 0.0,
          f"nan={values.get('layer_apply_nan')} inf={values.get('layer_apply_inf')} "
          f"pass_err={values.get('layer_apply_pass_err')}")
    check("layer_dag_exposure_layer_doubles",
          float(values.get("layer_apply_exposure_err", "9")) < 1e-6 and
          values.get("layer_exposure_nan") == "0" and values.get("layer_exposure_inf") == "0",
          f"err={values.get('layer_apply_exposure_err')}")
    check("layer_dag_finish_passthrough_finite",
          values.get("layer_finish_nan") == "0" and values.get("layer_finish_inf") == "0" and
          float(values.get("layer_finish_pass_err", "9")) == 0.0 and
          values.get("layer_finish_audit_nan") == "0" and
          values.get("layer_finish_audit_inf") == "0",
          f"nan={values.get('layer_finish_nan')} inf={values.get('layer_finish_inf')} "
          f"pass_err={values.get('layer_finish_pass_err')}")

    check("diff_de00_self_comparison_zero",
          float(values.get("diff_de00_self_sum", "1")) == 0.0 and
          float(values.get("diff_de00_self_max_partial", "1")) == 0.0 and
          float(values.get("diff_de00_self_skin_sum", "1")) == 0.0,
          f"sum={values.get('diff_de00_self_sum')} "
          f"max={values.get('diff_de00_self_max_partial')}")
    npix_diff = float(values.get("diff_pixel_count", "0"))
    check("diff_de00_self_counts_exact",
          npix_diff > 0.0 and
          float(values.get("diff_de00_self_pix_sum", "0")) == npix_diff and
          0.0 <= float(values.get("diff_de00_self_gate_sum", "-1")) <= npix_diff and
          0.0 <= float(values.get("diff_loss_gate_sum", "-1")) <= npix_diff,
          f"pix={values.get('diff_de00_self_pix_sum')}/{npix_diff} "
          f"gates={values.get('diff_de00_self_gate_sum')},{values.get('diff_loss_gate_sum')}")
    check("diff_loss_grad_finite",
          values.get("diff_loss_nan") == "0" and values.get("diff_loss_inf") == "0" and
          float(values.get("diff_loss_all", "-1")) >= 0.0,
          f"nan={values.get('diff_loss_nan')} inf={values.get('diff_loss_inf')} "
          f"loss={values.get('diff_loss_all')}")

    npix = int(values.get("scopes_expected_pixels", "0"))
    check("clear_compute_scopes_exact_counts",
          npix > 0 and int(values.get("scopes_vs_sum", "-1")) == npix and
          int(values.get("scopes_wf_sum", "-1")) == npix and
          int(values.get("scopes_pd_sum", "-1")) == 3 * npix,
          f"pix={npix} vs={values.get('scopes_vs_sum')} wf={values.get('scopes_wf_sum')} "
          f"pd={values.get('scopes_pd_sum')}")
    check("compute_pro_scopes_metrics_exact",
          int(values.get("scopes_samples", "-1")) == npix and
          int(values.get("scopes_gamut_total", "-1")) == npix and
          values.get("scopes_luma_min_le_max") == "1" and
          int(values.get("scopes_hue_sum", "0")) > 0 and
          int(values.get("scopes_luma_min", "-1")) >= 0 and
          int(values.get("scopes_luma_max", "-1")) <= 65535,
          f"samples={values.get('scopes_samples')} gamut={values.get('scopes_gamut_total')} "
          f"luma=[{values.get('scopes_luma_min')},{values.get('scopes_luma_max')}]")
    check("render_pro_scopes_tex_finite",
          values.get("scopes_render_vs_nan") == "0" and values.get("scopes_render_vs_inf") == "0" and
          values.get("scopes_render_wf_nan") == "0" and values.get("scopes_render_wf_inf") == "0" and
          values.get("scopes_render_pd_nan") == "0" and values.get("scopes_render_pd_inf") == "0" and
          int(values.get("scopes_render_vs_nonbg", "0")) > 0,
          f"nonbg={values.get('scopes_render_vs_nonbg')}")

    check("softproof_pack16_mid_grey_identity_lut",
          int(values.get("sp_pack16_mid_lsb", "99")) <= 1 and
          values.get("sp_pack16_alpha_bad") == "0" and
          values.get("sp_audit_nan") == "0" and values.get("sp_audit_inf") == "0",
          f"lsb={values.get('sp_pack16_mid_lsb')} alpha_bad={values.get('sp_pack16_alpha_bad')} "
          f"nan={values.get('sp_audit_nan')} inf={values.get('sp_audit_inf')}")
    check("softproof_pack8_mid_grey_identity_lut",
          int(values.get("sp_pack8_mid_lsb", "99")) <= 1 and
          values.get("sp_pack8_alpha_bad") == "0",
          f"lsb={values.get('sp_pack8_mid_lsb')} alpha_bad={values.get('sp_pack8_alpha_bad')}")
    check("softproof_blit_mid_grey_identity_lut",
          float(values.get("sp_blit_mid_err", "9")) < 1e-5 and
          values.get("sp_blit_nan") == "0" and values.get("sp_blit_inf") == "0",
          f"err={values.get('sp_blit_mid_err')} nan={values.get('sp_blit_nan')} "
          f"inf={values.get('sp_blit_inf')}")

    check("ashift_identity_passthrough",
          float(values.get("ashift_identity_err", "9")) < 1e-6,
          values.get("ashift_identity_err", ""))
    for tag in ("cacorrect", "lens_h", "lens_sharpen", "haze", "local_contrast", "bilat",
                "blurs"):
        check(f"{tag}_finite",
              values.get(f"{tag}_nan") == "0" and values.get(f"{tag}_inf") == "0",
              f"nan={values.get(f'{tag}_nan')} inf={values.get(f'{tag}_inf')}")
    check("hotpixels_bayer_u16_ran",
          values.get("hotpixels_changed") is not None and
          int(values.get("hotpixels_out_max", "0")) <= 65535,
          f"changed={values.get('hotpixels_changed')} "
          f"min={values.get('hotpixels_out_min')} max={values.get('hotpixels_out_max')}")

    check("hip_api_reports_success_every_launch",
          values.get("launch_rc_bad") == "0" and values.get("hip_last_error") == "0",
          f"rc_bad={values.get('launch_rc_bad')} "
          f"{values.get('hip_last_error_name')} ({values.get('hip_last_error')})")
    print(f"[INFO] lut3d_err={values.get('lut3d_identity_max_err')} "
          f"scopes_vs={values.get('scopes_vs_sum')} "
          f"sp_pack16_lsb={values.get('sp_pack16_mid_lsb')} "
          f"sp_pack8_lsb={values.get('sp_pack8_mid_lsb')} "
          f"de_sum={values.get('diff_de00_self_sum')}", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description="P28-B4b HIP core pipeline kernels")
    parser.add_argument("--live-hip", action="store_true",
                        help="compile and run the GPU micro-tests on the remote gfx1103 box")
    args = parser.parse_args()
    test_offline()
    if args.live_hip:
        test_live_hip()
    print(f"\nP28-B4b HIP core kernels: {PASS} passed, {FAIL} failed", flush=True)
    return 0 if FAIL == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
