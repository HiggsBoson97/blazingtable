#pragma once
// WHY: P20 W2 audit Medium #15 — the engine monolith is split into cohesive units that share
// WHY: one engine-internal surface: the cache/command-buffer FSMs live in metal_engine.h and the
// WHY: free helpers below are private to src/metal/metal_engine_*.mm.
#import "metal/metal_engine.h"
#include "core/module_catalog.h"
#include "core/raster_mask_loader.h"
#include "core/spline_lut.h"
#include "core/time_util.h"
#include "silicon/icc_softproof.h"
#import <Foundation/Foundation.h>
#include <mach-o/dyld.h>
#include <mach/mach.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <vector>

namespace bt {
namespace me {

uint64_t fnv_mix(uint64_t h, const void* data, size_t n);

template <typename T>
inline uint64_t fnv_one(uint64_t h, const T& v) { return fnv_mix(h, &v, sizeof(T)); }
inline uint64_t fnv_one(uint64_t h, const std::string& s) { return fnv_mix(h, s.data(), s.size()); }

template <typename... Args>
inline uint64_t fnv_pack(uint64_t h, const Args&... args) {
  ((h = fnv_one(h, args)), ...);
  return h;
}
struct ExposureFold {
  bool foldable = false;
  size_t count = 0;
  ExposureParams eff{};
};

// WHY: bind/ensure constants and exact linear matrices shared by every split unit (D65).
inline constexpr size_t kBatchMaxInstances = 64u;
inline constexpr float kRec2020ToSrgb[9] = {
     1.6604910f, -0.5876411f, -0.0728499f,
    -0.1245505f,  1.1328999f, -0.0083494f,
    -0.0181508f, -0.1005789f,  1.1187297f,
};
inline constexpr float kRec2020ToDisplayP3[9] = {
     1.3435782f, -0.2821797f, -0.0613986f,
    -0.0652975f,  1.0757879f, -0.0104905f,
     0.0028218f, -0.0195985f,  1.0167767f,
};
inline constexpr float kRec2020ToAdobeRGB[9] = {
     1.1797160f, -0.1292556f, -0.0504604f,
     0.0000000f,  1.0000000f,  0.0000000f,
    -0.0183735f, -0.0445770f,  1.0629505f,
};
inline constexpr float kIdentity3[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
inline constexpr float kRec2020ToXYZ[9] = {
    0.6369580f, 0.1446169f, 0.1688810f,
    0.2627002f, 0.6779981f, 0.0593017f,
    0.0000000f, 0.0280727f, 1.0609851f,
};
inline constexpr float kXYZToRec2020[9] = {
     1.7166512f, -0.3556708f, -0.2533663f,
    -0.6666844f,  1.6164812f,  0.0157685f,
     0.0176399f, -0.0427706f,  0.9421031f,
};
inline constexpr float kCAT16[9] = {
     0.401288f,  0.650173f, -0.051461f,
    -0.250268f,  1.204414f,  0.045854f,
    -0.002079f,  0.048952f,  0.953127f,
};
inline constexpr float kCAT16Inv[9] = {
     1.8620679f, -1.0112546f,  0.1491868f,
     0.3875265f,  0.6214474f, -0.0089740f,
    -0.0158415f, -0.0341229f,  1.0499644f,
};
inline constexpr double kAgXWhiteXY[2] = {0.3127, 0.3290};  // D65
inline constexpr uint32_t kPointwiseStageOrder[] = {
    STAGE_COLORIN, STAGE_EXPOSURE, STAGE_TONEEQUAL, STAGE_CHANNELMIXER,
    STAGE_PRIMARIES, STAGE_NEGADOCTOR, STAGE_RGBLEVELS, STAGE_COLOREQUAL,
    STAGE_COLORBALANCERGB, STAGE_COLORHARMONIZER, STAGE_MONOCHROME,
    STAGE_COLORCONTRAST, STAGE_SPLITTONING, STAGE_GRADUATEDND,
    STAGE_VIGNETTE,
    // WHY: P18 Track B — Pro Color Engine stages sit right before the view transform in stage order.
    STAGE_CURVES_LUMA, STAGE_CURVES_RGB, STAGE_CURVES_HUE,
    STAGE_COLORSLICE, STAGE_SKINUNIFORMITY, STAGE_HALATION,
    STAGE_SIGMOID, STAGE_AGX, STAGE_FILMICRGB,
    STAGE_SPEKTRAFILM, STAGE_GRAIN_DITHER};

template <typename T>
void mat3_mul(const T A[9], const T B[9], T C[9]) {
  for (int r = 0; r < 3; ++r)
    for (int c = 0; c < 3; ++c)
      C[r * 3 + c] = A[r * 3 + 0] * B[0 * 3 + c] + A[r * 3 + 1] * B[1 * 3 + c] + A[r * 3 + 2] * B[2 * 3 + c];
}

template <typename T>
bool mat3_inv(const T m[9], T inv[9]) {
  const double a = m[0], b = m[1], c = m[2], d = m[3], e = m[4], f = m[5], g = m[6], h = m[7], i = m[8];
  const double det = a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g);
  if (std::fabs(det) < 1e-14) return false;
  const double id = 1.0 / det;
  inv[0] = T((e * i - f * h) * id); inv[1] = T((c * h - b * i) * id); inv[2] = T((b * f - c * e) * id);
  inv[3] = T((f * g - d * i) * id); inv[4] = T((a * i - c * g) * id); inv[5] = T((c * d - a * f) * id);
  inv[6] = T((d * h - e * g) * id); inv[7] = T((b * g - a * h) * id); inv[8] = T((a * e - b * d) * id);
  return true;
}

double current_rss_mb();
uint64_t fnv_mix(uint64_t h, const void* data, size_t n);
uint64_t hash_mask(const ModuleMask& m, uint32_t w, uint32_t h, uint32_t flip_mode, const CropParams& crop);
uint64_t hash_retouch(const RetouchParams& rt, uint32_t w, uint32_t h, uint32_t flip_mode,
                             const CropParams& crop);
bool mask_has_active(const ModuleMask& m);
bool mask_has_non_ai(const ModuleMask& m);
bool mask_needs_pixels(const ModuleMask& m);
bool mask_batch_inlinable(const ModuleMask& m, bool export_masks);
ExposureFold fold_exposure_stack(const std::vector<ExposureParams>& list, bool export_masks);
MaskEvalUniforms build_mask_eval_uniforms(const ModuleMask& mask, uint32_t w, uint32_t h,
                                                 uint32_t flip_mode, const CropParams& crop);
void ensure_buf_opts(id<MTLDevice> dev,
                                   id<MTLBuffer> __strong& buf,
                                   size_t bytes,
                                   MTLResourceOptions opts);
uint64_t hash_ai_geo_key(uint64_t raw_gen, bool is_rgb, const float cam_to_rec2020[9],
                                uint32_t flip_mode, const CropParams& crop, uint32_t pw, uint32_t ph,
                                uint32_t extra_a, uint32_t extra_b, const AShiftLensUniforms* geo_alu, bool geo_has_warp);
void mat3_vec(const float M[9], const float v[3], float o[3]);
void compute_channelmixerrgb_matrix(const ChannelMixerRGBParams& p, float out_m[9]);
void agx_base_primaries_xy(int32_t base_primaries, double xy[3][2]);
void agx_primaries_to_xyz(const double xy[3][2], double m[9]);
void agx_shifted_xy(const double base_xy[3][2], const double widen[3],
                           const double rot_deg[3], double out_xy[3][2]);
void build_agx_matrices(const AgXParams& p, float inset[9], float outset[9]);
void build_inset_matrix(float r_in, float g_in, float b_in, float out_m[9]);
void set_mat3_rows(simd_float4& r0, simd_float4& r1, simd_float4& r2, const float m[9]);
bool build_ashift_lens_uniforms(const PipeState& state,
                                       const LoadedRaw& raw,
                                       uint32_t work_w, uint32_t work_h,
                                       AShiftLensUniforms& alu,
                                       bool& need_geo,
                                       bool& identity_geo);
void compute_gamut_xyz_mats(const float omat[9], float ox[9], float ix[9]);
uint32_t resolve_effective_flip(const FlipParams& fp, const RawImageInfo& info);
float ai_preview_exposure_gain_rec2020(const float* px, uint32_t w, uint32_t h);

void dispatch_2d(id<MTLComputeCommandEncoder> enc, id<MTLComputePipelineState> pso, uint32_t w, uint32_t h,
                 uint32_t tw = 16, uint32_t th = 16);
void bind_dispatch(id<MTLComputeCommandEncoder> enc, id<MTLComputePipelineState> pso, uint32_t gw, uint32_t gh,
                   RenderCtx& ctx, std::initializer_list<id<MTLBuffer>> bufs, const void* udata, size_t ulen,
                   std::initializer_list<id<MTLTexture>> texs = {}, id<MTLBuffer> trailing_buf = nil,
                   uint32_t tw = 16, uint32_t th = 16);
void flush_cb(id<MTLCommandQueue> q, RenderCtx& ctx, bool wait_host, const char* tag);

}  // namespace me
}  // namespace bt
