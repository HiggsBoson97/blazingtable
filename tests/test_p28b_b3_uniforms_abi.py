#!/usr/bin/env python3
"""P28-B3 — portable GPU uniform ABI + bt::ComputeEngine contract (zero Apple headers).

Proves the P28 Track B decoupling of the GPU uniform layouts and the compute
engine surface from Apple headers:

  * 'src/gpu/gpu_uniforms_portable.h' declares every uniform block with zero
    '<simd/simd.h>', '<Metal/...>', '<Foundation/...>' or '<CoreGraphics/...>'
    dependency and locks all 48 layouts with 'static_assert';
  * a plain C++20 ABI probe compiled against that header alone (no framework
    include paths, no Objective-C++) reproduces the Metal-era byte sizes and
    field offsets exactly, on the clang 'ext_vector_type' path and on the
    aligned POD-vector path;
  * the same field list rebuilt in a reference namespace with Apple
    'simd_float4' / 'simd_uint4' (the Metal host layout) is byte-identical, and on
    the clang path the vector helpers are the very same types as 'simd_float4' /
    'simd_uint4';
  * 'src/gpu/compute_engine.h' compiles and dispatches standalone: a null backend
    implements the pure-virtual core, every capability hook defaults to an honest
    'unsupported', and deletion through the base pointer is clean;
  * 'bt::MetalEngine' derives from 'bt::ComputeEngine' (Objective-C++ syntax
    check) with no behavioural regression, and 'xcrun metal' still compiles every
    '.metal' shader through the forwarding 'src/metal/gpu_uniforms.h'.
"""
from __future__ import annotations

import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = Path(tempfile.gettempdir()) / "bt_p28b_b3_uniforms_abi"
PORTABLE_H = ROOT / "src/gpu/gpu_uniforms_portable.h"
ENGINE_H = ROOT / "src/gpu/compute_engine.h"
METAL_H = ROOT / "src/metal/gpu_uniforms.h"
METAL_ENGINE_H = ROOT / "src/metal/metal_engine.h"

PASS, FAIL = 0, 0

# ABI: byte sizes (S:), field offsets (O:) and vector helper geometry (V:/A:) of the
# ABI: Metal host layout before the split, so every backend reproduces them exactly.
EXPECTED_ABI = {
    "A:float3": 16,
    "A:float4": 16,
    "A:uint4": 16,
    "O:AShiftLensUniforms._pad1": 92,
    "O:AShiftLensUniforms.h_row0": 16,
    "O:AShiftLensUniforms.k1": 64,
    "O:AgXUniforms.inset_row0": 80,
    "O:AgXUniforms.outset_row0": 128,
    "O:AgXUniforms.outset_row2": 160,
    "O:AiMaskPreviewSampleUniforms.crop": 32,
    "O:AiMaskPreviewSampleUniforms.geo_row0": 128,
    "O:AiMaskPreviewSampleUniforms.par": 176,
    "O:AiMaskPreviewSampleUniforms.row0": 48,
    "O:AiMaskRefineUniforms.bg_color": 80,
    "O:AiMaskRefineUniforms.box": 48,
    "O:AiMaskRefineUniforms.fg_color": 64,
    "O:AiMaskSensorRefineUniforms.box": 64,
    "O:AiMaskSensorRefineUniforms.crop": 48,
    "O:AiMaskSensorRefineUniforms.geo_row0": 128,
    "O:AiMaskSensorRefineUniforms.par": 176,
    "O:AiPreviewUniforms.exposure": 16,
    "O:BatchMaskRef.crop_cx": 24,
    "O:BatchMaskRef.opacity": 20,
    "O:BlurCensorUniforms.angle_rad": 16,
    "O:BlurCensorUniforms.has_mask": 24,
    "O:BordersUniforms.fill_color": 32,
    "O:CaCorrectRgbUniforms.radius": 8,
    "O:ColorBalanceRGBUniforms._pad1": 156,
    "O:ColorBalanceRGBUniforms.sat_formula": 148,
    "O:ColorBalanceRGBUniforms.shadows_Y": 20,
    "O:ColorEqualUniforms.bright": 96,
    "O:ColorEqualUniforms.hue": 64,
    "O:ColorEqualUniforms.sat": 32,
    "O:ColorInUniforms._pad2": 108,
    "O:ColorInUniforms.flare_k": 96,
    "O:ColorInUniforms.hsm_dims": 64,
    "O:ColorInUniforms.look_dims": 80,
    "O:ColorInUniforms.row0": 16,
    "O:ColorInUniforms.row2": 48,
    "O:ColorOutUniforms.ix0": 112,
    "O:ColorOutUniforms.ix2": 144,
    "O:ColorOutUniforms.ox0": 64,
    "O:ColorOutUniforms.row0": 16,
    "O:CombineAiDrawnMaskUniforms.opacity": 16,
    "O:ExposureInstUniforms.black": 16,
    "O:ExposureInstUniforms.scale": 20,
    "O:FilmicUniforms.grey_source": 8,
    "O:FlipCropUniforms.ch": 36,
    "O:FlipCropUniforms.cx": 24,
    "O:FusedPointwiseUniforms.agx_in0": 768,
    "O:FusedPointwiseUniforms.agx_lift": 704,
    "O:FusedPointwiseUniforms.cam_r0": 96,
    "O:FusedPointwiseUniforms.cb_sat_formula": 1168,
    "O:FusedPointwiseUniforms.cb_shadows_Y": 432,
    "O:FusedPointwiseUniforms.ce_threshold": 320,
    "O:FusedPointwiseUniforms.cm_r0": 144,
    "O:FusedPointwiseUniforms.dng_has_tc": 1216,
    "O:FusedPointwiseUniforms.dng_hsm_dims": 1184,
    "O:FusedPointwiseUniforms.filmic_grey": 992,
    "O:FusedPointwiseUniforms.gnd_density": 656,
    "O:FusedPointwiseUniforms.grain_en": 1232,
    "O:FusedPointwiseUniforms.lv_black": 272,
    "O:FusedPointwiseUniforms.neg_dmin": 624,
    "O:FusedPointwiseUniforms.out_r0": 1024,
    "O:FusedPointwiseUniforms.pc_curve_slope_luma": 1264,
    "O:FusedPointwiseUniforms.pc_hal_q_w": 1392,
    "O:FusedPointwiseUniforms.pc_hal_strength": 1376,
    "O:FusedPointwiseUniforms.pc_hal_tint": 1360,
    "O:FusedPointwiseUniforms.pr_r0": 208,
    "O:FusedPointwiseUniforms.sig_contrast": 864,
    "O:FusedPointwiseUniforms.sig_in0": 896,
    "O:GrainDitherUniforms.dither_amp": 28,
    "O:GrainDitherUniforms.grain_strength": 16,
    "O:HalationBlurUniforms.sigma": 8,
    "O:HalationUniforms.bloom_strength": 40,
    "O:HalationUniforms.hal_tint_r": 28,
    "O:HalationUniforms.has_mask": 48,
    "O:HalationUniforms.threshold": 16,
    "O:HazeUniforms.airlight": 16,
    "O:HazeUniforms.strength": 8,
    "O:HdrGainMapUniforms.lum_w": 80,
    "O:HdrGainMapUniforms.row0": 32,
    "O:HotPixelsUniforms.strength": 12,
    "O:LayerDagUniforms.flags": 32,
    "O:LayerDagUniforms.tail_sbits": 36,
    "O:LayerGpuLayer.cb_sat_formula": 400,
    "O:LayerGpuLayer.cb_shadows_Y": 272,
    "O:LayerGpuLayer.cm_r0": 96,
    "O:LayerGpuLayer.mf_affine_b": 548,
    "O:LayerGpuLayer.mf_cx": 512,
    "O:LayerGpuLayer.pc_curve_slope_luma": 416,
    "O:LensSharpUniforms.strength": 8,
    "O:LocalContrastUniforms.f0": 16,
    "O:LocalContrastUniforms.mode": 8,
    "O:Lut3DUniforms.dom_max": 48,
    "O:Lut3DUniforms.dom_min": 32,
    "O:MaskBlurUniforms.inv_sigma_s": 20,
    "O:MaskBlurUniforms.radius": 8,
    "O:MaskEvalUniforms.blendif_boost": 336,
    "O:MaskEvalUniforms.blendif_params": 80,
    "O:MaskEvalUniforms.opacity": 40,
    "O:MaskShapeF32._pad": 44,
    "O:MaskShapeF32.cx": 16,
    "O:Mat3Uniforms.gamut": 64,
    "O:Mat3Uniforms.row0": 16,
    "O:Mat3Uniforms.row2": 48,
    "O:PointwiseBatchUniforms.count": 8,
    "O:PointwiseBatchUniforms.flags": 12,
    "O:ProColorUniforms.cs_hue_center_rad": 32,
    "O:ProColorUniforms.curve_slope_luma": 16,
    "O:ProColorUniforms.sk_anchor_hue_rad": 80,
    "O:ProScopeClearUniforms.pd_n": 8,
    "O:ProScopeRenderUniforms.gain": 12,
    "O:ProScopesUniforms.gamut_threshold": 16,
    "O:RawPrepFP32Uniforms.black": 32,
    "O:RawPrepFP32Uniforms.rcd_inv_scale": 72,
    "O:RawPrepFP32Uniforms.wb_mul": 48,
    "O:RawPrepFP32Uniforms.white": 64,
    "O:RetouchSpotGPU.cx": 8,
    "O:RetouchSpotGPU.radius_px": 24,
    "O:RetouchUniforms.omega": 48,
    "O:RetouchUniforms.patch_w": 24,
    "O:SigmoidUniforms.inset_row0": 32,
    "O:SigmoidUniforms.outset_row0": 80,
    "O:SoftProofUniforms.lut_scale": 16,
    "O:SpatialF32Uniforms.f0": 16,
    "O:ToneEqApplyF32Uniforms.ev": 8,
    "O:ToneEqApplyF32Uniforms.exposure_boost": 44,
    "O:ToneEqUniforms.exposure_boost": 16,
    "O:XTransPrepUniforms._pad2": 116,
    "O:XTransPrepUniforms.black": 32,
    "O:XTransPrepUniforms.wb_mul": 48,
    "O:XTransPrepUniforms.xtrans": 80,
    "S:AShiftLensUniforms": 96,
    "S:AgXUniforms": 176,
    "S:AiMaskPreviewSampleUniforms": 192,
    "S:AiMaskRefineUniforms": 96,
    "S:AiMaskSensorRefineUniforms": 192,
    "S:AiPreviewUniforms": 32,
    "S:BatchMaskRef": 48,
    "S:BlurCensorUniforms": 32,
    "S:BordersUniforms": 48,
    "S:CaCorrectRgbUniforms": 16,
    "S:ColorBalanceRGBUniforms": 160,
    "S:ColorEqualUniforms": 128,
    "S:ColorInUniforms": 112,
    "S:ColorOutUniforms": 160,
    "S:CombineAiDrawnMaskUniforms": 32,
    "S:ExposureInstUniforms": 32,
    "S:FilmicUniforms": 32,
    "S:FlipCropUniforms": 40,
    "S:FusedPointwiseUniforms": 1408,
    "S:GrainDitherUniforms": 32,
    "S:HalationBlurUniforms": 16,
    "S:HalationUniforms": 56,
    "S:HazeUniforms": 32,
    "S:HdrGainMapUniforms": 96,
    "S:HotPixelsUniforms": 16,
    "S:LayerDagUniforms": 48,
    "S:LayerGpuLayer": 560,
    "S:LensSharpUniforms": 16,
    "S:LocalContrastUniforms": 32,
    "S:Lut3DUniforms": 64,
    "S:MaskBlurUniforms": 32,
    "S:MaskEvalUniforms": 400,
    "S:MaskShapeF32": 48,
    "S:Mat3Uniforms": 80,
    "S:PointwiseBatchUniforms": 16,
    "S:ProColorUniforms": 112,
    "S:ProScopeClearUniforms": 16,
    "S:ProScopeRenderUniforms": 16,
    "S:ProScopesUniforms": 32,
    "S:RawPrepFP32Uniforms": 80,
    "S:RetouchSpotGPU": 40,
    "S:RetouchUniforms": 56,
    "S:SigmoidUniforms": 128,
    "S:SoftProofUniforms": 32,
    "S:SpatialF32Uniforms": 32,
    "S:ToneEqApplyF32Uniforms": 64,
    "S:ToneEqUniforms": 32,
    "S:XTransPrepUniforms": 128,
    "V:float2": 8,
    "V:float3": 16,
    "V:float4": 16,
    "V:float4x4": 64,
    "V:uint4": 16
}

ALLOWED_PORTABLE_INCLUDES = {"<cstddef>", "<cstdint>", "<metal_stdlib>", "<hip/hip_vector_types.h>"}
BANNED_MODEL_TOKENS = ("depthanything", "depth_anything", "midas", "zoedepth", "u2net", "isnet", "rembg", "sam2")
LOCAL_PATH_TOKENS = ("/Use" + "rs/", "/Volu" + "mes/")

ENGINE_PROBE_CHECKS = (
    "default_backend_name_unknown",
    "default_zero_copy_false",
    "default_drawable_present_false",
    "default_gpu_scopes_false",
    "default_lut3d_false",
    "default_drawn_masks_false",
    "default_ai_masks_false",
    "default_retouch_false",
    "default_device_summary_empty",
    "default_present_drawable_false",
    "default_linear_hdr_null",
    "default_gainmap_null",
    "default_scope_metrics_false",
    "default_scope_texture_null",
    "default_scopes_histogram_false",
    "pure_load_raw_dispatch",
    "pure_process_dispatch",
    "pure_export_dispatch",
    "pure_raw_info_dispatch",
    "preload_default_noop",
    "invalidate_default_noop",
    "virtual_destructor_delete_through_base",
)

ENGINE_PROBE_SRC = r"""
// ABI: standalone portable compile + virtual dispatch of bt::ComputeEngine.
#include <cstdint>
#include <cstdio>
#include <string>
#include <utility>

#include "gpu/compute_engine.h"

namespace bt {
struct PipeState {
  uint32_t width = 0;
  uint32_t height = 0;
};
struct PipeStats {
  uint32_t nan_count = 0;
  uint32_t inf_count = 0;
};
struct RawImageInfo {
  uint32_t width = 0;
  uint32_t height = 0;
};
struct DecodeDiagnostic {
  int backend = 0;
};
struct LoadedRaw {
  int handle = 0;
};
struct ScopeMetrics {
  float peak = 0.0f;
};
}  // namespace bt

namespace {

int kFailures = 0;

void expect(const char* name, bool ok) {
  std::printf("%s=%d\n", name, ok ? 1 : 0);
  if (!ok) ++kFailures;
}

// WHY: a backend with no GPU at all must answer every optional capability hook with
// an honest "no" instead of pretending the feature exists.
class NullEngine : public bt::ComputeEngine {
 public:
  bool load_raw(const std::string& path, std::string& err) override {
    err = "NOT_SUPPORTED:" + path;
    return false;
  }
  const bt::RawImageInfo& raw_info() const override { return info_; }
  const bt::DecodeDiagnostic& raw_diagnostic() const override { return diag_; }
  bool has_raw() const override { return false; }
  bool process(const bt::PipeState& state,
               uint32_t,
               uint32_t,
               bool,
               bt::PipeStats& stats,
               std::string& err) override {
    stats.nan_count = 0;
    stats.inf_count = 0;
    err = state.width == 0 ? std::string("EMPTY") : std::string();
    return state.width != 0;
  }
  const void* output_pixels() const override { return pixels_; }
  uint32_t output_width() const override { return 8; }
  uint32_t output_height() const override { return 4; }

 private:
  bt::RawImageInfo info_{};
  bt::DecodeDiagnostic diag_{};
  uint8_t pixels_[4] = {0, 0, 0, 0};
};

}  // namespace

int main() {
  NullEngine engine;
  bt::ComputeEngine* base = &engine;
  expect("default_backend_name_unknown", std::string(base->backend_name()) == "unknown");
  expect("default_zero_copy_false", !base->supports_zero_copy_unified_memory());
  expect("default_drawable_present_false", !base->supports_drawable_present());
  expect("default_gpu_scopes_false", !base->supports_gpu_scopes());
  expect("default_lut3d_false", !base->supports_lut3d());
  expect("default_drawn_masks_false", !base->supports_drawn_masks());
  expect("default_ai_masks_false", !base->supports_ai_masks());
  expect("default_retouch_false", !base->supports_retouch());
  expect("default_device_summary_empty", base->device_summary().empty());
  bt::PipeState state;
  state.width = 8;
  state.height = 4;
  bt::PipeStats stats;
  std::string err;
  expect("default_present_drawable_false", !base->present_drawable(state, nullptr, true, stats, err));
  expect("default_linear_hdr_null", base->linear_hdr_pixels() == nullptr);
  expect("default_gainmap_null", base->hdr_gainmap_pixels() == nullptr);
  bt::ScopeMetrics metrics;
  expect("default_scope_metrics_false", !base->scope_metrics(metrics));
  expect("default_scope_texture_null", base->scope_texture(0) == nullptr);
  uint32_t hist[1024] = {};
  expect("default_scopes_histogram_false", !base->copy_scopes_histogram(hist));
  expect("pure_load_raw_dispatch", !base->load_raw("x.dng", err) && err == "NOT_SUPPORTED:x.dng");
  expect("pure_process_dispatch", base->process(state, 64, 64, true, stats, err) && stats.nan_count == 0);
  expect("pure_export_dispatch",
         base->output_width() == 8 && base->output_height() == 4 && base->output_pixels() != nullptr);
  expect("pure_raw_info_dispatch",
         base->raw_info().width == 0 && base->raw_diagnostic().backend == 0 && !base->has_raw());
  bt::LoadedRaw preloaded;
  base->set_preloaded_raw(std::move(preloaded));
  expect("preload_default_noop", true);
  base->invalidate_demosaic_cache();
  expect("invalidate_default_noop", true);
  // WHY: the contract owns a virtual destructor, so deleting through the base is safe.
  bt::ComputeEngine* heap = new NullEngine();
  delete heap;
  expect("virtual_destructor_delete_through_base", true);
  return kFailures == 0 ? 0 : 1;
}
"""

ENGINE_BRIDGE_SRC = r"""
// WHY: bt::MetalEngine must satisfy the portable bt::ComputeEngine contract without
// changing any Metal behaviour existing bt_capi / studio_kernel callers rely on.
#include <type_traits>

#include "metal/metal_engine.h"

static_assert(std::is_base_of<bt::ComputeEngine, bt::MetalEngine>::value,
              "MetalEngine must derive from bt::ComputeEngine");

void bt_compute_engine_surface(bt::MetalEngine& engine) {
  bt::ComputeEngine* base = &engine;
  (void)base->backend_name();
  (void)base->supports_zero_copy_unified_memory();
  (void)base->supports_drawable_present();
  (void)base->supports_gpu_scopes();
  (void)base->supports_lut3d();
  (void)base->supports_drawn_masks();
  (void)base->supports_ai_masks();
  (void)base->supports_retouch();
  (void)base->device_summary();
  base->invalidate_demosaic_cache();
}
"""


def check(name: str, ok: bool, detail: str = "") -> None:
    global PASS, FAIL
    if ok:
        PASS += 1
        print(f"[PASS] {name}" + (f": {detail}" if detail else ""), flush=True)
    else:
        FAIL += 1
        print(f"[FAIL] {name}" + (f": {detail}" if detail else ""), flush=True)


def run(cmd, *, stdin_text=None, timeout=900.0):
    return subprocess.run(cmd, input=stdin_text, capture_output=True, text=True, timeout=timeout)


def warnings_of(proc) -> list[str]:
    return [line for line in (proc.stderr or "").splitlines() if "warning:" in line]


APPLE_DIRECTIVE_TOKENS = ("simd/", "Metal/", "Foundation", "CoreGraphics", "objc/",
                           "dispatch/", "@interface", "@import")


def include_targets(text: str) -> set[str]:
    return {
        re.sub(r"^#include\s+", "", line.strip())
        for line in text.splitlines()
        if line.strip().startswith("#include")
    }


def preprocessor_lines(text: str) -> list[str]:
    return [line.strip() for line in text.splitlines() if line.strip().startswith("#")]


def compile_probe(source: Path, binary, flags: list[str], label: str, language: str = "c++"):
    clang = shutil.which("clang++")
    check("clangxx_available", clang is not None, clang or "clang++ not on PATH")
    if not clang:
        return None
    cmd = [clang, "-std=c++20", "-fno-fast-math", "-Wall", "-Wextra", "-Wno-unused-parameter",
           "-Werror=uninitialized", *flags, "-I", str(ROOT / "src"), "-x", language, str(source)]
    if binary is None:
        cmd += ["-fsyntax-only"]
    else:
        cmd += ["-o", str(binary)]
    proc = run(cmd)
    warnings = warnings_of(proc)
    check(label, proc.returncode == 0 and not warnings,
          (proc.stderr or proc.stdout)[-800:] or "; ".join(warnings[:3]))
    return binary

def abi_probe_source(keys: list[str]) -> str:
    lines = [
        "// ABI: prints sizeof / offsetof for every portable uniform block.",
        "#include <cstddef>",
        "#include <cstdio>",
        '#include "gpu/gpu_uniforms_portable.h"',
        "",
        "int main() {",
    ]
    for key in keys:
        kind, rest = key.split(":", 1)
        if kind == "S":
            expr = f"(unsigned long long)sizeof(bt::{rest})"
        elif kind == "O":
            name, field = rest.split(".", 1)
            expr = f"(unsigned long long)offsetof(bt::{name}, {field})"
        elif kind == "V":
            expr = f"(unsigned long long)sizeof(bt_{rest})"
        elif kind == "A":
            expr = f"(unsigned long long)alignof(bt_{rest})"
        else:
            raise ValueError(key)
        lines.append(f'  printf("%s=%llu\\n", "{key}", {expr});')
    lines += ["  return 0;", "}", ""]
    return "\n".join(lines)


def metal_reference_body(portable: str) -> str:
    start = portable.index("/// Stage bitmask for fused pointwise execution")
    end = portable.index("#ifndef __METAL_VERSION__")
    return portable[start:end].rstrip() + "\n"


def test_source_contract() -> None:
    portable = PORTABLE_H.read_text(encoding="utf-8")
    engine = ENGINE_H.read_text(encoding="utf-8")
    metal = METAL_H.read_text(encoding="utf-8")
    metal_engine = METAL_ENGINE_H.read_text(encoding="utf-8")

    targets = include_targets(portable)
    portable_preproc = preprocessor_lines(portable)
    apple_preproc = [line for line in portable_preproc
                     if any(token in line for token in APPLE_DIRECTIVE_TOKENS)]
    check("portable_header_zero_apple_headers",
          bool(targets) and targets <= ALLOWED_PORTABLE_INCLUDES
          and not apple_preproc and "#import" not in portable,
          "; ".join(sorted(targets)) + " | " + "; ".join(apple_preproc[:3]))
    check("portable_header_has_shader_and_host_paths",
          "#ifdef __METAL_VERSION__" in portable and "#ifndef __METAL_VERSION__" in portable
          and "namespace bt {" in portable and "}  // namespace bt" in portable)
    for helper in ("bt_float2", "bt_float3", "bt_float4", "bt_uint4", "bt_float4x4"):
        check(f"portable_declares_{helper}", helper in portable)

    engine_targets = include_targets(engine)
    engine_apple = [line for line in preprocessor_lines(engine)
                    if any(token in line for token in APPLE_DIRECTIVE_TOKENS)]
    check("compute_engine_header_pure_cpp20",
          engine_targets <= {"<cstdint>", "<string>"} and "#import" not in engine
          and not engine_apple and "@interface" not in engine
          and "class ComputeEngine" in engine
          and "virtual ~ComputeEngine() = default;" in engine,
          "; ".join(sorted(engine_targets)) + " | " + "; ".join(engine_apple[:3]))
    for hook in ("backend_name", "load_raw", "set_preloaded_raw", "raw_info", "raw_diagnostic",
                 "has_raw", "process", "output_pixels", "output_width", "output_height",
                 "linear_hdr_pixels", "hdr_gainmap_pixels", "present_drawable",
                 "supports_drawable_present", "supports_gpu_scopes", "scope_metrics",
                 "scope_texture", "copy_scopes_histogram", "supports_lut3d",
                 "supports_drawn_masks", "supports_ai_masks", "supports_retouch",
                 "invalidate_demosaic_cache", "supports_zero_copy_unified_memory",
                 "device_summary"):
        check(f"compute_engine_declares_{hook}", hook in engine)

    simd_includes = {target for target in include_targets(metal) if "simd" in target}
    check("metal_header_forwards_portable_layout",
          '#include "../gpu/gpu_uniforms_portable.h"' in metal
          and "struct " not in metal and "static_assert" not in metal
          and simd_includes == {"<simd/simd.h>"}
          and re.search(r"#ifndef __METAL_VERSION__\s*#include <simd/simd\.h>\s*#endif", metal) is not None,
          metal[:200])
    check("metal_engine_implements_compute_engine",
          "class MetalEngine : public ComputeEngine" in metal_engine
          and '#include "gpu/compute_engine.h"' in metal_engine
          and "backend_name() const noexcept override" in metal_engine
          and "supports_zero_copy_unified_memory() const noexcept override" in metal_engine
          and "device_summary() const override;" in metal_engine)

    structs = re.findall(r"^struct\s+(\w+)\s*\{", portable, re.M)
    check("portable_header_declares_48_uniform_blocks", len(structs) == 48, str(len(structs)))
    unlocked = [name for name in structs
                if f"sizeof({name})" not in portable and f"offsetof({name}," not in portable]
    check("static_assert_locks_every_uniform_block", not unlocked, "; ".join(unlocked))
    checked = [name for name in structs if name in EXPECTED_ABI.values() or f"S:{name}" in EXPECTED_ABI]
    check("abi_table_covers_every_uniform_block", len(checked) == len(structs),
          f"{len(checked)}/{len(structs)}")

    banned = [token for token in BANNED_MODEL_TOKENS
              if token in (portable + engine).lower()]
    check("no_banned_models_in_new_headers", not banned, "; ".join(banned))
    local = [token for token in LOCAL_PATH_TOKENS
             if token in portable or token in engine or token in Path(__file__).read_text(encoding="utf-8")]
    check("no_local_absolute_paths", not local, "; ".join(local))


def build_and_run_abi_probe(flags: list[str], label: str) -> dict:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    source = OUT_DIR / "abi_probe.cpp"
    source.write_text(abi_probe_source(list(EXPECTED_ABI)), encoding="utf-8")
    binary = compile_probe(source, OUT_DIR / f"abi_probe_{label}", flags,
                           f"abi_probe_{label}_compiles_clean_portable_cpp20")
    if binary is None:
        return {}
    proc = run([str(binary)])
    check(f"abi_probe_{label}_runs", proc.returncode == 0, (proc.stderr or "")[-300:])
    values = {}
    for line in proc.stdout.splitlines():
        if "=" in line:
            key, value = line.split("=", 1)
            values[key] = int(value)
    return values


def test_abi_parity() -> None:
    check("abi_table_is_metal_layout_locks",
          EXPECTED_ABI["V:float4"] == 16 and EXPECTED_ABI["A:float4"] == 16
          and EXPECTED_ABI["V:uint4"] == 16 and EXPECTED_ABI["A:uint4"] == 16
          and EXPECTED_ABI["V:float3"] == 16 and EXPECTED_ABI["A:float3"] == 16
          and EXPECTED_ABI["V:float2"] == 8 and EXPECTED_ABI["V:float4x4"] == 64
          and EXPECTED_ABI["S:FusedPointwiseUniforms"] == 1408
          and EXPECTED_ABI["S:LayerGpuLayer"] == 560
          and EXPECTED_ABI["S:MaskEvalUniforms"] == 400)
    vector = build_and_run_abi_probe([], "vector")
    pod = build_and_run_abi_probe(["-DBT_GPU_PORTABLE_POD_VECTORS"], "pod")
    for label, values in (("vector", vector), ("pod", pod)):
        if not values:
            continue
        missing = [key for key in EXPECTED_ABI if key not in values]
        check(f"abi_probe_{label}_reports_every_key", not missing, "; ".join(missing[:4]))
        drift = [f"{key}: got {values.get(key)} want {want}"
                 for key, want in EXPECTED_ABI.items() if values.get(key) != want]
        check(f"abi_{label}_matches_metal_layout", not drift, "; ".join(drift[:4]))
    if vector and pod:
        diff = [key for key in EXPECTED_ABI if vector.get(key) != pod.get(key)]
        check("abi_clang_and_pod_vector_paths_byte_identical", not diff, "; ".join(diff[:4]))


def test_metal_layout_parity() -> None:
    portable = PORTABLE_H.read_text(encoding="utf-8")
    body = metal_reference_body(portable)
    asserts = []
    for key in EXPECTED_ABI:
        kind, rest = key.split(":", 1)
        if kind == "S":
            asserts.append(f'static_assert(sizeof(metal_ref::{rest}) == sizeof(bt::{rest}), '
                           f'"metal_ref::{rest} size");')
        elif kind == "O":
            name, field = rest.split(".", 1)
            asserts.append(f'static_assert(offsetof(metal_ref::{name}, {field}) == '
                           f'offsetof(bt::{name}, {field}), "metal_ref::{name}.{field} offset");')
    source_text = "\n".join([
        "// ABI: rebuild the Metal host layout from the same field list with Apple simd vectors.",
        "#include <cstddef>",
        "#include <cstdint>",
        "#include <type_traits>",
        "#include <simd/simd.h>",
        '#include "gpu/gpu_uniforms_portable.h"',
        "",
        "#define BT_UINT   uint32_t",
        "#define BT_INT    int32_t",
        "#define BT_UCHAR  uint8_t",
        "#define BT_FLOAT4 simd_float4",
        "#define BT_UINT4  simd_uint4",
        "",
        "namespace metal_ref {",
        body,
        "}  // namespace metal_ref",
        "",
        "#if !defined(BT_GPU_PORTABLE_POD_VECTORS)",
        'static_assert(std::is_same<bt_float4, simd_float4>::value, "bt_float4 is not simd_float4");',
        'static_assert(std::is_same<bt_uint4, simd_uint4>::value, "bt_uint4 is not simd_uint4");',
        "#endif",
        "",
        *asserts,
        "",
        "int main() { return 0; }",
        "",
    ])
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    source = OUT_DIR / "metal_layout_probe.cpp"
    source.write_text(source_text, encoding="utf-8")
    check("metal_layout_probe_compares_every_block", len(asserts) > 150, str(len(asserts)))
    for label, flags in (("vector", []), ("pod", ["-DBT_GPU_PORTABLE_POD_VECTORS"])):
        compile_probe(source, OUT_DIR / f"metal_layout_{label}", flags,
                      f"metal_layout_parity_{label}_matches_apple_simd_layout")


def test_compute_engine_probe() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    source = OUT_DIR / "engine_probe.cpp"
    source.write_text(ENGINE_PROBE_SRC, encoding="utf-8")
    binary = compile_probe(source, OUT_DIR / "engine_probe", [],
                           "compute_engine_probe_compiles_clean_portable_cpp20")
    if binary is None:
        return
    proc = run([str(binary)])
    check("compute_engine_probe_exit0", proc.returncode == 0, (proc.stderr or "")[-400:])
    results = {}
    for line in proc.stdout.splitlines():
        if "=" in line:
            key, value = line.split("=", 1)
            results[key] = value.strip()
    for key in ENGINE_PROBE_CHECKS:
        check(f"engine_{key}", results.get(key) == "1", f"got {results.get(key)!r}")
    check("compute_engine_probe_reports_all_checks",
          len(results) == len(ENGINE_PROBE_CHECKS), str(len(results)))


def test_metal_engine_bridge_probe() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    source = OUT_DIR / "bridge_probe.mm"
    source.write_text(ENGINE_BRIDGE_SRC, encoding="utf-8")
    compile_probe(source, None, ["-fobjc-arc"], "metal_engine_bridge_objcxx_compiles_clean",
                  language="objective-c++")


def test_metal_shaders() -> None:
    xcrun = shutil.which("xcrun")
    check("xcrun_available", xcrun is not None, xcrun or "xcrun not on PATH")
    if xcrun is None:
        return
    shaders = sorted((ROOT / "src/metal").glob("*.metal"))
    check("metal_shader_sources_present", len(shaders) >= 10, str(len(shaders)))
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    forwarded = []
    failures = []
    for shader in shaders:
        text = shader.read_text(encoding="utf-8")
        if "gpu_uniforms.h" in text or "pointwise_math.h" in text:
            forwarded.append(shader.name)
        air = OUT_DIR / (shader.stem + ".air")
        proc = run(["xcrun", "metal", "-O3", "-std=metal3.2", "-I", str(ROOT / "src"),
                    "-I", str(ROOT / "src/metal"), "-c", str(shader), "-o", str(air)])
        if proc.returncode != 0:
            failures.append(f"{shader.name}: {(proc.stderr or proc.stdout).strip()[:200]}")
    check("metal_shaders_use_forwarded_uniforms", len(forwarded) >= 4, "; ".join(forwarded))
    check("xcrun_metal_compiles_every_shader", not failures, "; ".join(failures[:3]))


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    test_source_contract()
    test_abi_parity()
    test_metal_layout_parity()
    test_compute_engine_probe()
    test_metal_engine_bridge_probe()
    test_metal_shaders()
    print(f"\nP28-B3 uniforms ABI + bt::ComputeEngine: {PASS} passed, {FAIL} failed", flush=True)
    return 0 if FAIL == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
