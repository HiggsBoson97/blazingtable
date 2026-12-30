// =============================================================================
// Blazingtable — HIP (ROCm, gfx1103 / RDNA3 wave32) pure FP32 AI mask bridge &
// guided refinement (4 kernels).
//
// The 4 compute entry points of src/metal/ai_fp32_kernels.metal, one for one,
// with the same 16x16 workgroup geometry and the same IEEE FP32 math:
//   ai_mask_preview_sample_f4   scene-linear -> scene-referred preview resample
//   ai_preview_bgra8_from_f4    scene-linear -> packed BGRA8 CoreML preview
//   ai_mask_guided_refine_f4    5x5 perceptual joint-bilateral mask refine
//   ai_mask_sensor_refine_f4    the same refine over the sensor-space frame
//
// Reference constant-buffer bindings become by-value kernel parameters (HIP
// kernarg memory) and write textures become flat float4* / uchar4* buffers, so
// the headless CLI parity stays exact.
// =============================================================================

#include "pointwise_math.hip.h"

// =============================================================================
// ABI: uniform blocks consumed by these 4 kernels (host/device parity).
// =============================================================================
static_assert(sizeof(AiMaskPreviewSampleUniforms) == 192, "AiMaskPreviewSampleUniforms size mismatch");
static_assert(sizeof(AiPreviewUniforms) == 32, "AiPreviewUniforms size mismatch");
static_assert(sizeof(AiMaskRefineUniforms) == 96, "AiMaskRefineUniforms size mismatch");
static_assert(sizeof(AiMaskSensorRefineUniforms) == 192, "AiMaskSensorRefineUniforms size mismatch");
static_assert(offsetof(AiMaskPreviewSampleUniforms, crop) == 32 &&
              offsetof(AiMaskPreviewSampleUniforms, row0) == 48 &&
              offsetof(AiMaskPreviewSampleUniforms, geo_row0) == 128 &&
              offsetof(AiMaskPreviewSampleUniforms, par) == 176,
              "AiMaskPreviewSampleUniforms layout mismatch");
static_assert(offsetof(AiMaskRefineUniforms, box) == 48 &&
              offsetof(AiMaskRefineUniforms, fg_color) == 64 &&
              offsetof(AiMaskRefineUniforms, bg_color) == 80,
              "AiMaskRefineUniforms layout mismatch");
static_assert(offsetof(AiMaskSensorRefineUniforms, crop) == 48 &&
              offsetof(AiMaskSensorRefineUniforms, box) == 64 &&
              offsetof(AiMaskSensorRefineUniforms, geo_row0) == 128 &&
              offsetof(AiMaskSensorRefineUniforms, par) == 176,
              "AiMaskSensorRefineUniforms layout mismatch");
static_assert(offsetof(AiPreviewUniforms, exposure) == 16, "AiPreviewUniforms layout mismatch");

// =============================================================================
// Shared FP32 helpers (Rec.2020 -> sRGB preview OETF, coarse-matte bilinear).
// =============================================================================
__device__ __forceinline__ float3 rec2020_to_srgb_approx(float3 rgb) {
  const float r = 1.6604910f * rgb.x - 0.5876411f * rgb.y - 0.0728499f * rgb.z;
  const float g = -0.1245505f * rgb.x + 1.1328999f * rgb.y - 0.0083494f * rgb.z;
  const float b = -0.0181508f * rgb.x - 0.1005789f * rgb.y + 1.1187297f * rgb.z;
  const float3 v = bt_clamp(float3(r, g, b), 0.0f, 1.0f);
  const float3 lo = v * 12.92f;
  const float3 hi = 1.055f * bt_pow(bt_max(v, 1e-7f), bt_splat3(1.0f / 2.4f)) - 0.055f;
  return float3(v.x <= 0.0031308f ? lo.x : hi.x, v.y <= 0.0031308f ? lo.y : hi.y,
                v.z <= 0.0031308f ? lo.z : hi.z);
}

__device__ __forceinline__ float3 ai_to_perceptual(float3 lin) {
  const float3 c = bt_max(lin, 0.0f);
  return c / (c + 0.10f);
}

__device__ __forceinline__ float ai_sample_coarse(const float* coarse_mask, uint raw_mask_w,
                                                  uint raw_mask_h, float2 p_uv) {
  const float rx = bt_clamp(p_uv.x * float(raw_mask_w) - 0.5f, 0.0f, float(raw_mask_w - 1u));
  const float ry = bt_clamp(p_uv.y * float(raw_mask_h) - 0.5f, 0.0f, float(raw_mask_h - 1u));
  const uint x0 = uint(floor(rx)), y0 = uint(floor(ry));
  const uint x1 = bt_min(x0 + 1u, raw_mask_w - 1u), y1 = bt_min(y0 + 1u, raw_mask_h - 1u);
  const float fx = rx - float(x0), fy = ry - float(y0);
  const float m00 = coarse_mask[y0 * raw_mask_w + x0];
  const float m10 = coarse_mask[y0 * raw_mask_w + x1];
  const float m01 = coarse_mask[y1 * raw_mask_w + x0];
  const float m11 = coarse_mask[y1 * raw_mask_w + x1];
  return bt_mix(bt_mix(m00, m10, fx), bt_mix(m01, m11, fx), fy);
}

// =============================================================================
// 1. FAST SCENE-LINEAR FP32 -> CoreML preview sample (SAM 3.1 + BiRefNet v2)
// =============================================================================
extern "C" __global__ void ai_mask_preview_sample_f4(const float4* src, float4* dst,
                                                     AiMaskPreviewSampleUniforms u) {
  const uint2 gid = uint2(blockIdx.x * blockDim.x + threadIdx.x,
                          blockIdx.y * blockDim.y + threadIdx.y);

  if (gid.x >= u.dst_w || gid.y >= u.dst_h) return;
  const float2 out_uv = bt_make_float2((float(gid.x) + 0.5f) / float(u.dst_w),
                                       (float(gid.y) + 0.5f) / float(u.dst_h));
  // WHY: the AI preview must show the SAME composition the graded render shows, so
  // WHY: when stage 2.5 warped the work frame the sampler maps out_uv through the
  // WHY: identical inverse geometry (ashift homography H + Brown-Conrady k1/k2 +
  // WHY: pixel aspect). The identity warp takes the un-warped fast path.
  float2 up_uv;
  if (u.has_geo_warp != 0u) {
    float2 p = bt_make_float2(out_uv.x * 2.0f - 1.0f, out_uv.y * 2.0f - 1.0f);
    p.x *= u.par;
    const float3 hp = float3(bt_dot3(bt_xyz(u.geo_row0), float3(p.x, p.y, 1.0f)),
                             bt_dot3(bt_xyz(u.geo_row1), float3(p.x, p.y, 1.0f)),
                             bt_dot3(bt_xyz(u.geo_row2), float3(p.x, p.y, 1.0f)));
    const float hz = bt_max(fabsf(hp.z), 1e-5f);
    const float hs = bt_sign(hp.z);
    const float2 q = bt_make_float2((hp.x / hz) * hs, (hp.y / hz) * hs);
    const float r2 = bt_dot2(q, q);
    const float dist = 1.0f + u.k1 * r2 + u.k2 * r2 * r2;
    const float2 uv_g = (q * dist) * 0.5f + 0.5f;
    up_uv = bt_make_float2(bt_mix(u.crop.x, u.crop.z, uv_g.x),
                           bt_mix(u.crop.y, u.crop.w, uv_g.y));
  } else {
    up_uv = bt_make_float2(bt_mix(u.crop.x, u.crop.z, out_uv.x),
                           bt_mix(u.crop.y, u.crop.w, out_uv.y));
  }
  float2 sen_uv = up_uv;
  if (u.flip_mode == 3u) sen_uv = bt_make_float2(1.0f - up_uv.x, 1.0f - up_uv.y);
  else if (u.flip_mode == 6u) sen_uv = bt_make_float2(up_uv.y, 1.0f - up_uv.x);
  else if (u.flip_mode == 5u) sen_uv = bt_make_float2(1.0f - up_uv.y, up_uv.x);

  const float sx = sen_uv.x * float(u.src_w) - 0.5f;
  const float sy = sen_uv.y * float(u.src_h) - 0.5f;
  const int x0 = bt_clamp(int(floor(sx)), 0, int(u.src_w) - 1);
  const int y0 = bt_clamp(int(floor(sy)), 0, int(u.src_h) - 1);
  const int x1 = bt_min(x0 + 1, int(u.src_w) - 1);
  const int y1 = bt_min(y0 + 1, int(u.src_h) - 1);
  const float fx = bt_clamp(sx - float(x0), 0.0f, 1.0f);
  const float fy = bt_clamp(sy - float(y0), 0.0f, 1.0f);
  const float4 c00 = src[uint(y0) * u.src_w + uint(x0)];
  const float4 c10 = src[uint(y0) * u.src_w + uint(x1)];
  const float4 c01 = src[uint(y1) * u.src_w + uint(x0)];
  const float4 c11 = src[uint(y1) * u.src_w + uint(x1)];
  const float3 cam = bt_mix(bt_mix(bt_xyz(c00), bt_xyz(c10), fx),
                            bt_mix(bt_xyz(c01), bt_xyz(c11), fx), fy);
  const float3 rec2020 = float3(bt_dot3(bt_xyz(u.row0), cam), bt_dot3(bt_xyz(u.row1), cam),
                                bt_dot3(bt_xyz(u.row2), cam));
  dst[gid.y * u.dst_w + gid.x] = bt_f4(bt_max(rec2020 * u.exposure, 0.0f), 1.0f);
}

extern "C" __global__ void ai_preview_bgra8_from_f4(const float4* src, uchar4* dst_bgra,
                                                    AiPreviewUniforms u) {
  const uint2 gid = uint2(blockIdx.x * blockDim.x + threadIdx.x,
                          blockIdx.y * blockDim.y + threadIdx.y);

  if (gid.x >= u.dst_w || gid.y >= u.dst_h) return;
  const uint sx = bt_min(uint((float(gid.x) + 0.5f) * (float(u.src_w) / float(u.dst_w))),
                         u.src_w - 1u);
  const uint sy = bt_min(uint((float(gid.y) + 0.5f) * (float(u.src_h) / float(u.dst_h))),
                         u.src_h - 1u);
  float3 rgb = bt_max(bt_xyz(src[sy * u.src_w + sx]) * u.exposure, 0.0f);
  // WHY: chromaticity-intact luminance Reinhard (asymptote 1.0) keeps liftable
  // WHY: highlights from hard-clipping to flat 255 while saturated fabric stays vivid.
  const float y_in = bt_max(0.2627f * rgb.x + 0.6780f * rgb.y + 0.0593f * rgb.z, 0.0f);
  const float y_out = y_in / (1.0f + y_in);
  rgb = (y_in > 1e-6f) ? (rgb * (y_out / y_in)) : bt_splat3(0.0f);
  // WHY: soft per-channel shoulder only above 1.0 so no channel clips flat.
  rgb = rgb / bt_max(bt_splat3(1.0f), 0.15f + 0.85f * bt_max(rgb, 1.0f));
  const float3 srgb = rec2020_to_srgb_approx(rgb);
  dst_bgra[gid.y * u.dst_w + gid.x] = uchar4(uchar(srgb.z * 255.0f + 0.5f),
                                             uchar(srgb.y * 255.0f + 0.5f),
                                             uchar(srgb.x * 255.0f + 0.5f),
                                             255);
}

// =============================================================================
// 2. EDGE-AWARE BILATERAL GUIDED AI MASK REFINEMENT (full-res FP32)
// =============================================================================
__device__ __forceinline__ float ai_mask_refine_value(const float4* img, uint w, uint h, uint2 gid,
                                                      const float* coarse_mask, uint raw_mask_w,
                                                      uint raw_mask_h, float2 uv, float2 uv_step_x,
                                                      float2 uv_step_y, uint has_box, uint has_fg_seed,
                                                      float feather, bt_float4 box,
                                                      bt_float4 fg_color, bt_float4 bg_color,
                                                      uint invert) {
  (void)has_fg_seed;
  (void)fg_color;
  (void)bg_color;

  const uint idx = gid.y * w + gid.x;
  const float3 c_perc = ai_to_perceptual(bt_xyz(img[idx]));
  // WHY: 5x5 perceptual joint bilateral (1 px step) snaps the neural matte edges to
  // WHY: high-contrast boundaries without blurring across narrow inter-finger gaps.
  float acc = 0.0f;
  float wsum = 0.0f;
  const float inv_col = 1.0f / 0.008f;
  for (int dy = -2; dy <= 2; ++dy) {
    const int ny = bt_clamp(int(gid.y) + dy, 0, int(h) - 1);
    for (int dx = -2; dx <= 2; ++dx) {
      const int nx = bt_clamp(int(gid.x) + dx, 0, int(w) - 1);
      const float3 nb_perc = ai_to_perceptual(bt_xyz(img[uint(ny) * w + uint(nx)]));
      const float3 dc = nb_perc - c_perc;
      const float wgt = expf(-float(dx * dx + dy * dy) * 0.25f - bt_dot3(dc, dc) * inv_col);
      const float2 tap_uv = uv + uv_step_x * float(dx) + uv_step_y * float(dy);
      const float m = ai_sample_coarse(coarse_mask, raw_mask_w, raw_mask_h, tap_uv);
      acc += m * wgt;
      wsum += wgt;
    }
  }
  float val = acc / bt_max(wsum, 1e-6f);

  // WHY: optional box prompt constraint (mode == "box" only, never "exemplar").
  if (has_box) {
    const float f = bt_max(feather, 0.005f);
    const float bx = bt_smoothstep(box.x - f, box.x + f, uv.x) *
                     (1.0f - bt_smoothstep(box.z - f, box.z + f, uv.x));
    const float by = bt_smoothstep(box.y - f, box.y + f, uv.y) *
                     (1.0f - bt_smoothstep(box.w - f, box.w + f, uv.y));
    val *= bx * by;
  }

  if (invert) val = 1.0f - val;
  return bt_clamp(val, 0.0f, 1.0f);
}

extern "C" __global__ void ai_mask_guided_refine_f4(const float4* img, const float* coarse_mask,
                                                    float* mask_out, AiMaskRefineUniforms u) {
  const uint2 gid = uint2(blockIdx.x * blockDim.x + threadIdx.x,
                          blockIdx.y * blockDim.y + threadIdx.y);

  if (gid.x >= u.width || gid.y >= u.height) return;
  const uint idx = gid.y * u.width + gid.x;
  const float2 uv = bt_make_float2((float(gid.x) + 0.5f) / float(u.width),
                                   (float(gid.y) + 0.5f) / float(u.height));
  const float2 uv_step_x = bt_make_float2(1.0f / float(u.width), 0.0f);
  const float2 uv_step_y = bt_make_float2(0.0f, 1.0f / float(u.height));
  const float val = ai_mask_refine_value(img, u.width, u.height, gid, coarse_mask,
                                         u.raw_mask_w, u.raw_mask_h, uv, uv_step_x, uv_step_y,
                                         u.has_box, u.has_fg_seed, u.feather,
                                         u.box, u.fg_color, u.bg_color, u.invert);
  mask_out[idx] = bt_clamp(val * u.opacity, 0.0f, 1.0f);
}

// Inverse of the stage 2.5 forward map (out_uv -> unwarped crop uv): radial k1/k2
// is inverted with 2 fixed-point iterations and H with the host-computed inverse
// homography (par is un-multiplied after H^-1, mirroring p.x *= par).
__device__ __forceinline__ float2 ai_geo_warp_inverse_uv(float2 s_uv,
                                                         const AiMaskSensorRefineUniforms& u) {
  const float2 p_g = bt_make_float2(s_uv.x * 2.0f - 1.0f, s_uv.y * 2.0f - 1.0f);
  float2 q = p_g;
  for (int it = 0; it < 2; ++it) {
    const float r2 = bt_dot2(q, q);
    const float dist = 1.0f + u.k1 * r2 + u.k2 * r2 * r2;
    const float idist = bt_max(fabsf(dist), 1e-6f);
    q = bt_make_float2(p_g.x / idist, p_g.y / idist);
  }
  const float3 v = float3(bt_dot3(bt_xyz(u.geo_row0), float3(q.x, q.y, 1.0f)),
                          bt_dot3(bt_xyz(u.geo_row1), float3(q.x, q.y, 1.0f)),
                          bt_dot3(bt_xyz(u.geo_row2), float3(q.x, q.y, 1.0f)));
  const float vz = bt_max(fabsf(v.z), 1e-5f);
  const float vs = bt_sign(v.z);
  const float2 pj = bt_make_float2((v.x / vz) * vs, (v.y / vz) * vs);
  const float2 p = bt_make_float2(pj.x / bt_max(u.par, 1e-6f), pj.y);
  return p * 0.5f + 0.5f;
}

extern "C" __global__ void ai_mask_sensor_refine_f4(const float4* img, const float* coarse_mask,
                                                    float* mask_out, AiMaskSensorRefineUniforms u) {
  const uint2 gid = uint2(blockIdx.x * blockDim.x + threadIdx.x,
                          blockIdx.y * blockDim.y + threadIdx.y);

  if (gid.x >= u.width || gid.y >= u.height) return;
  const float2 sen_uv = bt_make_float2((float(gid.x) + 0.5f) / float(u.width),
                                       (float(gid.y) + 0.5f) / float(u.height));
  float2 up_uv = sen_uv;
  float2 up_step_x = bt_make_float2(1.0f / float(u.width), 0.0f);
  float2 up_step_y = bt_make_float2(0.0f, 1.0f / float(u.height));
  if (u.flip_mode == 3u) {
    up_uv = bt_make_float2(1.0f - sen_uv.x, 1.0f - sen_uv.y);
    up_step_x = bt_make_float2(-up_step_x.x, 0.0f);
    up_step_y = bt_make_float2(0.0f, -up_step_y.y);
  } else if (u.flip_mode == 6u) {
    up_uv = bt_make_float2(1.0f - sen_uv.y, sen_uv.x);
    up_step_x = bt_make_float2(0.0f, up_step_x.x);
    up_step_y = bt_make_float2(-up_step_y.y, 0.0f);
  } else if (u.flip_mode == 5u) {
    up_uv = bt_make_float2(sen_uv.y, 1.0f - sen_uv.x);
    up_step_x = bt_make_float2(0.0f, -up_step_x.x);
    up_step_y = bt_make_float2(up_step_y.y, 0.0f);
  }
  const float2 crop_dim = bt_max(bt_make_float2(u.crop.z - u.crop.x, u.crop.w - u.crop.y),
                                 bt_splat2(1e-5f));
  float2 uv = bt_clamp(bt_make_float2((up_uv.x - u.crop.x) / crop_dim.x,
                                      (up_uv.y - u.crop.y) / crop_dim.y),
                       0.0f, 1.0f);
  float2 uv_step_x = bt_make_float2(up_step_x.x / crop_dim.x, up_step_x.y / crop_dim.y);
  float2 uv_step_y = bt_make_float2(up_step_y.x / crop_dim.x, up_step_y.y / crop_dim.y);
  if (u.has_geo_warp != 0u) {
    // WHY: the coarse matte lives in the WARPED photo space; map the unwarped crop
    // WHY: uv (and its feather derivative probes) through the inverse warp.
    const float2 uv0 = ai_geo_warp_inverse_uv(uv, u);
    uv_step_x = ai_geo_warp_inverse_uv(uv + uv_step_x, u) - uv0;
    uv_step_y = ai_geo_warp_inverse_uv(uv + uv_step_y, u) - uv0;
    uv_step_x = bt_make_float2(bt_clamp(uv0.x + uv_step_x.x, 0.0f, 1.0f),
                               bt_clamp(uv0.y + uv_step_x.y, 0.0f, 1.0f)) - uv0;
    uv_step_y = bt_make_float2(bt_clamp(uv0.x + uv_step_y.x, 0.0f, 1.0f),
                               bt_clamp(uv0.y + uv_step_y.y, 0.0f, 1.0f)) - uv0;
    uv = uv0;
  }
  const uint2 gg = uint2(bt_min(u.src_w - 1u, uint(sen_uv.x * float(u.src_w))),
                         bt_min(u.src_h - 1u, uint(sen_uv.y * float(u.src_h))));
  mask_out[gid.y * u.width + gid.x] =
      bt_clamp(ai_mask_refine_value(img, u.src_w, u.src_h, gg, coarse_mask,
                                    u.raw_mask_w, u.raw_mask_h, uv, uv_step_x, uv_step_y,
                                    u.has_box, u.has_fg_seed, u.feather,
                                    u.box, u.fg_color, u.bg_color, u.invert),
               0.0f, 1.0f);
}

// =============================================================================
// Thin extern "C" host launchers for the B5 HIP engine.
// Every grid/block decision for these 4 kernels lives here and mirrors the
// reference dispatch geometry one for one: 16x16 workgroups over the pass
// extent (the dst extent for the two preview kernels, the work extent for the
// two refine kernels).
// =============================================================================
#ifndef __HIP_DEVICE_COMPILE__

namespace {
constexpr uint32_t kBtHipAuxTw = 16u;
constexpr uint32_t kBtHipAuxTh = 16u;

inline dim3 bt_hip_aux_blocks(uint32_t tw = kBtHipAuxTw, uint32_t th = kBtHipAuxTh) {
  return dim3(tw, th, 1u);
}

inline dim3 bt_hip_aux_grid(uint32_t w, uint32_t h, uint32_t tw = kBtHipAuxTw,
                            uint32_t th = kBtHipAuxTh) {
  return dim3((w + tw - 1u) / tw, (h + th - 1u) / th, 1u);
}
}  // namespace

#define BT_HIP_AUX_EMPTY_EXTENT(w, h) \
  do {                                \
    if ((w) == 0u || (h) == 0u) return int(hipSuccess); \
  } while (0)

extern "C" int bt_hip_launch_ai_mask_preview_sample_f4(
    const float4* src, float4* dst, const AiMaskPreviewSampleUniforms* u, hipStream_t stream) {
  if (!u) return int(hipErrorInvalidValue);
  BT_HIP_AUX_EMPTY_EXTENT(u->dst_w, u->dst_h);
  hipLaunchKernelGGL(ai_mask_preview_sample_f4, bt_hip_aux_grid(u->dst_w, u->dst_h),
                     bt_hip_aux_blocks(), 0, stream, src, dst, *u);
  return int(hipGetLastError());
}

extern "C" int bt_hip_launch_ai_preview_bgra8_from_f4(
    const float4* src, uchar4* dst_bgra, const AiPreviewUniforms* u, hipStream_t stream) {
  if (!u) return int(hipErrorInvalidValue);
  BT_HIP_AUX_EMPTY_EXTENT(u->dst_w, u->dst_h);
  hipLaunchKernelGGL(ai_preview_bgra8_from_f4, bt_hip_aux_grid(u->dst_w, u->dst_h),
                     bt_hip_aux_blocks(), 0, stream, src, dst_bgra, *u);
  return int(hipGetLastError());
}

extern "C" int bt_hip_launch_ai_mask_guided_refine_f4(
    const float4* img, const float* coarse_mask, float* mask_out, const AiMaskRefineUniforms* u,
    hipStream_t stream) {
  if (!u) return int(hipErrorInvalidValue);
  BT_HIP_AUX_EMPTY_EXTENT(u->width, u->height);
  hipLaunchKernelGGL(ai_mask_guided_refine_f4, bt_hip_aux_grid(u->width, u->height),
                     bt_hip_aux_blocks(), 0, stream, img, coarse_mask, mask_out, *u);
  return int(hipGetLastError());
}

extern "C" int bt_hip_launch_ai_mask_sensor_refine_f4(
    const float4* img, const float* coarse_mask, float* mask_out,
    const AiMaskSensorRefineUniforms* u, hipStream_t stream) {
  if (!u) return int(hipErrorInvalidValue);
  BT_HIP_AUX_EMPTY_EXTENT(u->width, u->height);
  hipLaunchKernelGGL(ai_mask_sensor_refine_f4, bt_hip_aux_grid(u->width, u->height),
                     bt_hip_aux_blocks(), 0, stream, img, coarse_mask, mask_out, *u);
  return int(hipGetLastError());
}

#endif  // __HIP_DEVICE_COMPILE__
