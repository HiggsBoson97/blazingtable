#pragma once

/// Blazingtable P28-B5a — pure C/C++ declaration surface of the 86 ROCm/HIP
/// kernel launchers defined in `src/hip/*.hip`.
///
/// One declaration per `extern "C" int bt_hip_launch_*` definition, with the
/// parameter list copied verbatim from the translation unit that defines it, so a
/// host engine (`src/hip/hip_engine*.cpp`) links against the device objects
/// without re-deriving a single dispatch decision: grid, block and geometry live
/// in the launchers themselves and mirror the Metal dispatch sites one for one.
///
/// Zero Apple, Metal, Foundation or Objective-C surface — only the ROCm HIP runtime
/// types (`hipStream_t`, `float4`, `ushort4`, …) and the portable uniform ABI from
/// `src/gpu/gpu_uniforms_portable.h`.
///
/// ABI: two uniform blocks that live inside a kernel translation unit rather than in
/// the portable header (`DiffGradeUniforms`, `Sam31JbfTapF32`) are forward-declared
/// here because every launcher only takes a pointer to them; a caller that needs their
/// layout includes the defining header. `BtHipFusedLaunchArgs` is spelled out in full
/// below (byte for byte the layout `pointwise_math.hip.h` defines for the kernel side),
/// so the portable host engine can fill the fused launch bundle without a device header.
///
/// The uniform blocks are declared inside `namespace bt` and are written qualified
/// (`bt::RawPrepFP32Uniforms`) — the same type the `.hip` definitions name through
/// `using namespace bt;`, so the declarations and definitions are one C++ type and
/// the `extern "C"` symbols match exactly.

#include <cstdint>

// ABI: the project targets AMD gfx1103 (Radeon 780M) only, so a host TU that includes
// ABI: the ROCm runtime directly (not through the hipcc driver) pins the AMD platform
// ABI: selector instead of getting the "Must define exactly one of ..." error.
#if !defined(__HIP_PLATFORM_AMD__) && !defined(__HIP_PLATFORM_NVIDIA__)
#define __HIP_PLATFORM_AMD__ 1
#endif

// ABI: a host ABI probe with no ROCm install may pre-define
// ABI: BT_HIP_KERNELS_HOST_STUB_TYPES and supply hipStream_t plus the vector types
// ABI: itself, so the declaration surface still type-checks against the portable
// ABI: uniform blocks. Production translation units never define that macro.
#if !defined(BT_HIP_KERNELS_HOST_STUB_TYPES)
#if defined(__has_include)
#if __has_include(<hip/hip_runtime.h>)
#include <hip/hip_runtime.h>
#if __has_include(<hip/hip_fp16.h>)
#include <hip/hip_fp16.h>
#endif
#else
#error "src/hip/hip_kernels.h needs the ROCm HIP runtime headers (<hip/hip_runtime.h>); install ROCm or build the host ABI probe with BT_HIP_KERNELS_HOST_STUB_TYPES"
#endif
#endif
#endif

#include "../gpu/gpu_uniforms_portable.h"

// ABI: the ROCm/hipcc front end defines these scalar aliases in its runtime wrapper rather
// ABI: than in a header a plain host TU sees, so one declaration list has to name them here.
// ABI: Redeclaring them as the very same types is legal C++, so the header type-checks both
// ABI: under hipcc and from a plain C++20 translation unit.
#if !defined(BT_HIP_KERNELS_HOST_STUB_TYPES)
typedef unsigned char uchar;
typedef unsigned short ushort;
typedef unsigned int uint;
typedef unsigned long ulong;
#endif

/// Uniform blocks owned by a single kernel translation unit (pointer parameters only).
/// P30-3 — the fused pointwise launch bundle is spelled out here too (byte for byte the
/// layout `src/hip/pointwise_math.hip.h` defines for the kernel side) so the host engine can
/// fill it without including a device header.
struct BtHipFusedLaunchArgs {
  const float* mask_exp;
  const float* mask_cb;
  unsigned int* audit;
  const bt_float4* dng_hsm;
  const bt_float4* dng_look;
  const float* dng_tc;
  const float* pc_lut;
  const float* pc_mask_curves;
  const float* pc_mask_slice;
  const float* pc_mask_skin;
  bt_float4* pc_hal_q4;
  bt_float4* pc_bloom_q4;
  const float* pc_mask_hal;
  const float* te_map;
  uint32_t te_w;
  uint32_t te_h;
  uint64_t stage_mask;
  unsigned int* scope_hist;
};
struct DiffGradeUniforms;
struct Sam31JbfTapF32;

/// 86 launchers: 31 P0, 22 core, 33 aux / retouch / X-Trans / pro_color / SAM3.1 / AI.

/// p0_fp32_kernels.hip — 31 launchers
extern "C" int bt_hip_launch_rawprepare_rcd_singlepass_sram_f4(const ushort* raw_in, float4* rgb_out, const bt::RawPrepFP32Uniforms* u, hipStream_t stream);
extern "C" int bt_hip_launch_flip_transpose_tiled_f4(const float4* src, float4* dst, const bt::FlipCropUniforms* u, hipStream_t stream);
extern "C" int bt_hip_launch_flip_crop_scale_f4(const float4* src, float4* dst, const bt::FlipCropUniforms* u, hipStream_t stream);
extern "C" int bt_hip_launch_mask_eval_f4(const float4* img, float* mask_out, const bt::MaskShapeF32* shapes, const float2* vertices,
                                          const float* raster_buf, const bt::MaskEvalUniforms* u, hipStream_t stream);
extern "C" int bt_hip_launch_mask_blur_sep_f4(const float* src, float* dst, const float4* guide, const bt::MaskBlurUniforms* u,
                                              hipStream_t stream);
extern "C" int bt_hip_launch_combine_ai_and_drawn_mask_f32(const float* ai_mask, const float* drawn_mask, float* dst_mask,
                                                           const bt::CombineAiDrawnMaskUniforms* u, hipStream_t stream);
extern "C" int bt_hip_launch_colorin_f4(const float4* src, float4* dst, const bt::ColorInUniforms* u, const float4* dng_hsm,
                                        const float4* dng_look, const float* dng_tc, hipStream_t stream);
extern "C" int bt_hip_launch_exposure_inst_f4(const float4* src, float4* dst, const float* mask_buf, const bt::ExposureInstUniforms* u,
                                              hipStream_t stream);
extern "C" int bt_hip_launch_channelmixerrgb_f4(const float4* src, float4* dst, const float* mask_buf, const bt::Mat3Uniforms* u,
                                                hipStream_t stream);
extern "C" int bt_hip_launch_colorequal_f4(const float4* src, float4* dst, const float* mask_buf, const bt::ColorEqualUniforms* u,
                                           hipStream_t stream);
extern "C" int bt_hip_launch_colorbalancergb_inst_f4(const float4* src, float4* dst, const float* mask_buf, const bt::ColorBalanceRGBUniforms* u,
                                                     hipStream_t stream);
extern "C" int bt_hip_launch_exposure_multi_f4(const float4* src, float4* dst, const bt::FusedPointwiseUniforms* insts,
                                               const bt::BatchMaskRef* mask_refs, const bt::MaskShapeF32* shapes, const float2* vertices,
                                               const float4* dng_hsm, const float4* dng_look, const float* dng_tc,
                                               const bt::PointwiseBatchUniforms* u, const bt::FusedPointwiseUniforms* cin, hipStream_t stream);
extern "C" int bt_hip_launch_colorbalancergb_multi_f4(const float4* src, float4* dst, const bt::FusedPointwiseUniforms* insts,
                                                      const bt::BatchMaskRef* mask_refs, const bt::MaskShapeF32* shapes, const float2* vertices,
                                                      const float4* dng_hsm, const float4* dng_look, const float* dng_tc,
                                                      const bt::PointwiseBatchUniforms* u, const bt::FusedPointwiseUniforms* cin, hipStream_t stream);
extern "C" int bt_hip_launch_agx_f4(const float4* src, float4* dst, const bt::AgXUniforms* u, hipStream_t stream);
extern "C" int bt_hip_launch_sigmoid_f4(const float4* src, float4* dst, const bt::SigmoidUniforms* u, hipStream_t stream);
extern "C" int bt_hip_launch_filmicrgb_f4(const float4* src, float4* dst, const bt::FilmicUniforms* u, hipStream_t stream);
extern "C" int bt_hip_launch_toneequal_q4_extract_f4(const float4* src, float* map_out, const bt::SpatialF32Uniforms* u, hipStream_t stream);
extern "C" int bt_hip_launch_toneequal_filter_q4_h(const float* src, float* dst, const bt::ToneEqUniforms* u, hipStream_t stream);
extern "C" int bt_hip_launch_toneequal_filter_q4_v(const float* src, float4* dst_tex, const bt::ToneEqUniforms* u, hipStream_t stream);
extern "C" int bt_hip_launch_toneequal_apply_f4(const float4* src, float4* dst, const float* te_map, uint32_t te_w, uint32_t te_h,
                                                const bt::ToneEqApplyF32Uniforms* u, const float* mask_buf, hipStream_t stream);
extern "C" int bt_hip_launch_denoise_dual_sram_f4(const float4* src, float4* dst, const bt::SpatialF32Uniforms* u, hipStream_t stream);
extern "C" int bt_hip_launch_diffuse_sram4_f4(const float4* src, float4* dst, const bt::SpatialF32Uniforms* u, const float* mask_buf,
                                              hipStream_t stream);
extern "C" int bt_hip_launch_colorout_pack16_f4(const float4* src, ushort4* dst, unsigned int* audit, const bt::ColorOutUniforms* u,
                                                hipStream_t stream);
extern "C" int bt_hip_launch_colorout_pack8_f4(const float4* src, uchar4* dst, unsigned int* audit, const bt::ColorOutUniforms* u,
                                               hipStream_t stream);
extern "C" int bt_hip_launch_colorout_blit_f4(const float4* src, float4* dst, uint32_t dst_w, uint32_t dst_h, unsigned int* audit,
                                              const bt::ColorOutUniforms* u, hipStream_t stream);
extern "C" int bt_hip_launch_compute_scopes_f4(const float4* src, unsigned int* hist4, const bt::ColorOutUniforms* u, hipStream_t stream);
extern "C" int bt_hip_launch_fused_pointwise_f4(const float4* src, float4* dst, const bt::FusedPointwiseUniforms* u,
                                                const BtHipFusedLaunchArgs* a, hipStream_t stream);
extern "C" int bt_hip_launch_fused_pointwise_pack16(const float4* src, ushort4* dst, const bt::FusedPointwiseUniforms* u,
                                                    const BtHipFusedLaunchArgs* a, hipStream_t stream);
extern "C" int bt_hip_launch_fused_pointwise_pack8(const float4* src, uchar4* dst, const bt::FusedPointwiseUniforms* u,
                                                   const BtHipFusedLaunchArgs* a, hipStream_t stream);
extern "C" int bt_hip_launch_fused_pointwise_blit(const float4* src, float4* dst, const bt::FusedPointwiseUniforms* u,
                                                  const BtHipFusedLaunchArgs* a, float4* out_tex, uint32_t out_w, uint32_t out_h,
                                                  hipStream_t stream);
extern "C" int bt_hip_launch_hdr_gainmap_from_sdr_f4(const uchar4* sdr_rgba8, const float4* hdr_scene_f4, uchar* gainmap_u8,
                                                     const bt::HdrGainMapUniforms* u, hipStream_t stream);

/// modern_iops_fp32.hip — 12 launchers
extern "C" int bt_hip_launch_hotpixels_bayer_u16(const ushort* raw_in, ushort* raw_out, const bt::HotPixelsUniforms* u, hipStream_t stream);
extern "C" int bt_hip_launch_cacorrect_rgb_f4(const float4* src, float4* dst, const bt::CaCorrectRgbUniforms* u, hipStream_t stream);
extern "C" int bt_hip_launch_ashift_lens_warp_f4(const float4* src, float4* dst, const bt::AShiftLensUniforms* u, hipStream_t stream);
extern "C" int bt_hip_launch_lens_radial_blur_h_f4(const float4* src, float4* tmp_luma, const bt::LensSharpUniforms* u, hipStream_t stream);
extern "C" int bt_hip_launch_lens_radial_sharpen_v_f4(const float4* src, const float4* tmp_luma, float4* dst, const bt::LensSharpUniforms* u,
                                                      hipStream_t stream);
extern "C" int bt_hip_launch_hazeremoval_f4(const float4* src, float4* dst, const bt::HazeUniforms* u, hipStream_t stream);
extern "C" int bt_hip_launch_lut3d_apply_f4(const float4* src, float4* dst, const float* mask_buf, const float4* lut, uint32_t lut_dim,
                                            const bt::Lut3DUniforms* u, hipStream_t stream);
/// P30-3 — TMU 3D LUT cache invalidation, called by the engine whenever it replaces the
/// device table behind the same pointer (a second .cube of the same edge dimension).
extern "C" void bt_lut3d_tex_invalidate(void);
extern "C" int bt_hip_launch_local_contrast_f4(const float4* src, float4* dst, const bt::LocalContrastUniforms* u, hipStream_t stream);
extern "C" int bt_hip_launch_bilat_l1_1x2_f4(const float4* src, float4* dst, const bt::LocalContrastUniforms* u, hipStream_t stream);
extern "C" int bt_hip_launch_blurs_censor_f4(const float4* src, float4* dst, const float* mask_buf, const bt::BlurCensorUniforms* u,
                                             hipStream_t stream);
extern "C" int bt_hip_launch_grain_dither_f4(const float4* src, float4* dst, const bt::GrainDitherUniforms* u, hipStream_t stream);
extern "C" int bt_hip_launch_borders_enlarge_f4(const float4* src, float4* dst, const bt::BordersUniforms* u, hipStream_t stream);

/// layer_dag_fp32.hip — 2 launchers
extern "C" int bt_hip_launch_layer_dag_apply_f4(const float4* src, float4* dst, const bt::LayerDagUniforms* h, const bt::LayerGpuLayer* layers,
                                                const bt::MaskEvalUniforms* masks, const bt::MaskShapeF32* shapes, const float2* vertices,
                                                const float* curve_lut, const float* m0, const float* m1, const float* m2, const float* m3,
                                                const float* m4, const float* m5, const float* m6, const float* m7, const float* shape_aux,
                                                hipStream_t stream);
extern "C" int bt_hip_launch_layer_dag_finish_f4(const float4* src, float4* dst, const bt::LayerDagUniforms* h, const bt::LayerGpuLayer* layers,
                                                 const bt::MaskEvalUniforms* masks, const bt::MaskShapeF32* shapes, const float2* vertices,
                                                 const float* curve_lut, const float* m0, const float* m1, const float* m2, const float* m3,
                                                 const float* m4, const float* m5, const float* m6, const float* m7,
                                                 const bt::FusedPointwiseUniforms* u, const float4* dng_hsm, const float4* dng_look,
                                                 const float* dng_tc, unsigned int* audit, const float* shape_aux, float4* out_buf,
                                                 uint32_t out_w, uint32_t out_h, hipStream_t stream);

/// diff_grading_fp32.hip — 2 launchers
extern "C" int bt_hip_launch_diff_loss_grad_f4(const float4* src_lin, const float4* ref_display, float* partials,
                                               const DiffGradeUniforms* u, hipStream_t stream);
extern "C" int bt_hip_launch_diff_de00_metric_f4(const float4* cand_display, const float4* ref_display, float* partials,
                                                 const DiffGradeUniforms* u, hipStream_t stream);

/// scopes_fp32.hip — 6 launchers
extern "C" int bt_hip_launch_clear_pro_scopes_f4(unsigned int* vs, unsigned int* wf, unsigned int* pd, const bt::ProScopeClearUniforms* u,
                                                 hipStream_t stream);
extern "C" int bt_hip_launch_compute_pro_scopes_f4(const float4* src, unsigned int* vs, unsigned int* wf, unsigned int* pd,
                                                   unsigned int* metrics, const bt::ColorOutUniforms* cou, const bt::ProScopesUniforms* pu,
                                                   const float4* gamut_lut, uint32_t gamut_lut_dim, hipStream_t stream);
extern "C" int bt_hip_launch_render_pro_scopes_tex_f4(float4* dst, uint32_t dst_w, uint32_t dst_h, const unsigned int* density,
                                                      const bt::ProScopeRenderUniforms* ru, hipStream_t stream);
extern "C" int bt_hip_launch_softproof_colorout_blit_f4(const float4* src, unsigned int* counters, unsigned int* audit, const bt::SoftProofUniforms* sp,
                                                        float4* dst, uint32_t dst_w, uint32_t dst_h, const float4* lut, uint32_t lut_dim,
                                                        hipStream_t stream);
extern "C" int bt_hip_launch_softproof_colorout_pack16_f4(const float4* src, ushort4* dst, unsigned int* audit, unsigned int* counters,
                                                          const bt::SoftProofUniforms* sp, const float4* lut, uint32_t lut_dim, hipStream_t stream);
extern "C" int bt_hip_launch_softproof_colorout_pack8_f4(const float4* src, uchar4* dst, unsigned int* audit, unsigned int* counters,
                                                         const bt::SoftProofUniforms* sp, const float4* lut, uint32_t lut_dim, hipStream_t stream);

/// ai_fp32_kernels.hip — 4 launchers
extern "C" int bt_hip_launch_ai_mask_preview_sample_f4(const float4* src, float4* dst, const bt::AiMaskPreviewSampleUniforms* u, hipStream_t stream);
extern "C" int bt_hip_launch_ai_preview_bgra8_from_f4(const float4* src, uchar4* dst_bgra, const bt::AiPreviewUniforms* u, hipStream_t stream);
extern "C" int bt_hip_launch_ai_mask_guided_refine_f4(const float4* img, const float* coarse_mask, float* mask_out, const bt::AiMaskRefineUniforms* u,
                                                      hipStream_t stream);
extern "C" int bt_hip_launch_ai_mask_sensor_refine_f4(const float4* img, const float* coarse_mask, float* mask_out,
                                                      const bt::AiMaskSensorRefineUniforms* u, hipStream_t stream);

/// pro_color_fp32.hip — 4 launchers
extern "C" int bt_hip_launch_halation_extract_q4_f4(const float4* src, float4* out_hal, float4* out_bloom, const bt::HalationUniforms* u,
                                                    hipStream_t stream);
extern "C" int bt_hip_launch_halation_blur_h_f4(const float4* src, float4* dst, const bt::HalationBlurUniforms* u, hipStream_t stream);
extern "C" int bt_hip_launch_halation_blur_v_f4(const float4* src, float4* dst, const bt::HalationBlurUniforms* u, hipStream_t stream);
extern "C" int bt_hip_launch_halation_composite_f4(const float4* src, float4* dst, const float4* hal, const float4* bloom, const float* mask,
                                                   const bt::HalationUniforms* u, hipStream_t stream);

/// retouch_fp32.hip — 6 launchers
extern "C" int bt_hip_launch_retouch_clone_f4(const float4* src, float4* dst, const bt::RetouchSpotGPU* spots, const float* mask,
                                              const bt::RetouchUniforms* u, hipStream_t stream);
extern "C" int bt_hip_launch_retouch_heal_seed_f4(const float4* src, float4* cfield, const bt::RetouchSpotGPU* spots, const bt::RetouchUniforms* u,
                                                  hipStream_t stream);
extern "C" int bt_hip_launch_retouch_heal_relax_f4(const float4* cin, float4* cout, const bt::RetouchUniforms* u, hipStream_t stream);
extern "C" int bt_hip_launch_retouch_heal_apply_f4(const float4* src, float4* dst, const float4* cfield, const bt::RetouchSpotGPU* spots,
                                                   const float* mask, const bt::RetouchUniforms* u, hipStream_t stream);
extern "C" int bt_hip_launch_retouch_pm_search_f4(const float4* src, const float4* nnf_in, float4* nnf_out, const bt::RetouchSpotGPU* spots,
                                                  const bt::RetouchUniforms* u, hipStream_t stream);
extern "C" int bt_hip_launch_retouch_pm_apply_f4(const float4* src, float4* dst, const float4* nnf, const bt::RetouchSpotGPU* spots,
                                                 const float* mask, const bt::RetouchUniforms* u, hipStream_t stream);

/// sam31_postprocess_fp32.hip — 18 launchers
extern "C" int bt_hip_launch_sam31_decode_union_f16(const __half* rows, float* dst, uint32_t row_count, uint32_t elem_count, uint32_t reset,
                                                    hipStream_t stream);
extern "C" int bt_hip_launch_sam31_decode_union_f32(const float* rows, float* dst, uint32_t row_count, uint32_t elem_count, uint32_t reset,
                                                    hipStream_t stream);
extern "C" int bt_hip_launch_sam31_edge_row_minmax_f32(const float* src, float* rmin, float* rmax, uint32_t w, uint32_t h, uint32_t rad,
                                                       hipStream_t stream);
extern "C" int bt_hip_launch_sam31_edge_band_f32(const float* rmin, const float* rmax, uchar* edge, uint32_t w, uint32_t h, uint32_t rad,
                                                 float thresh, hipStream_t stream);
extern "C" int bt_hip_launch_sam31_active_upsample_u8(const uchar* edge, uchar* active, uint32_t src_size, uint32_t dst_w, uint32_t dst_h,
                                                      hipStream_t stream);
extern "C" int bt_hip_launch_sam31_box_blur_h_f32(const float* src, float* dst, uint32_t w, uint32_t h, uint32_t radius, hipStream_t stream);
extern "C" int bt_hip_launch_sam31_box_blur_v_f32(const float* src, float* dst, uint32_t w, uint32_t h, uint32_t radius, hipStream_t stream);
extern "C" int bt_hip_launch_sam31_mul_blur_h_f32(const float* a, const float* b, float* dst, uint32_t w, uint32_t h, uint32_t radius,
                                                  hipStream_t stream);
extern "C" int bt_hip_launch_sam31_guided_solve_f32(const float* mr, const float* mg, const float* mb, const float* mp, const float* crr,
                                                    const float* crg, const float* crb, const float* cgg, const float* cgb, const float* cbb,
                                                    const float* crp, const float* cgp, const float* cbp, float* ar, float* ag, float* ab,
                                                    float* bval, float eps, uint32_t n, hipStream_t stream);
extern "C" int bt_hip_launch_sam31_guided_apply_f32(const float* mar, const float* mag, const float* mab, const float* mbval, const float* gr,
                                                    const float* gg, const float* gb, float* out, uint32_t n, hipStream_t stream);
extern "C" int bt_hip_launch_sam31_jbf_cw_fill_f32(const float* mask, float* cw, const float* cw_lut, uint32_t n, uint32_t bins,
                                                   hipStream_t stream);
extern "C" int bt_hip_launch_sam31_jbf_band_f32(const float* gr, const float* gg, const float* gb, const float* mask, const float* cw,
                                                const uchar* active, const Sam31JbfTapF32* taps, const float* col_lut, float* dst,
                                                uint32_t w, uint32_t h, uint32_t n_taps, uint32_t col_bins, float d2_max, float inv_d2_step,
                                                hipStream_t stream);
extern "C" int bt_hip_launch_sam31_gate_blend_f32(const float* refined, const float* support, float* dst, uint32_t n, hipStream_t stream);
extern "C" int bt_hip_launch_sam31_clamp_affine_f32(float* data, float offset, float scale, uint32_t n, hipStream_t stream);
extern "C" int bt_hip_launch_sam31_invert_clamp_f32(float* data, uint32_t invert, uint32_t n, hipStream_t stream);
extern "C" int bt_hip_launch_sam31_resample_bilinear_f32(const float* src, float* dst, uint32_t sw, uint32_t sh, uint32_t dw, uint32_t dh,
                                                         hipStream_t stream);
extern "C" int bt_hip_launch_sam31_resize_rotate_f32(const float* src, float* dst, uint32_t sw, uint32_t sh, uint32_t uw, uint32_t uh,
                                                     uint32_t sensor_w, uint32_t sensor_h, uint32_t exif, hipStream_t stream);
extern "C" int bt_hip_launch_sam31_biref_union_f32(const float* br, const float* sam_up, float* dst, uint32_t n, uint32_t invert_bg,
                                                   hipStream_t stream);

/// xtrans_demosaic.hip — 1 launcher
extern "C" int bt_hip_launch_xtrans_demosaic_f4(const ushort* raw_in, float4* rgb_out, const bt::XTransPrepUniforms* u, hipStream_t stream);
