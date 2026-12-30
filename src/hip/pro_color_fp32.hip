// =============================================================================
// Blazingtable — HIP (ROCm, gfx1103 / RDNA3 wave32) pure FP32 Pro Color engine
// (4 kernels: red-orange halation + neutral optical bloom quarter-res pyramid).
//
// The 4 compute entry points of src/metal/pro_color_fp32.metal, one for one,
// with the same 16x16 workgroup geometry and the same IEEE FP32 math:
//   halation_extract_q4_f4   full 4x4 box average of thresholded luminance excess
//   halation_blur_h_f4       separable Gaussian, horizontal pass (LDS weight table)
//   halation_blur_v_f4       separable Gaussian, vertical pass (LDS row band)
//   halation_composite_f4    linear-light re-composite, bilinear on the q4 grid
//
// The Gaussian weights (wtab[41]) and the 16-row source band (tile[96 * 16])
// live in __shared__ memory (~24 KiB LDS, well under the 64 KiB workgroup
// limit) with __syncthreads() at exactly the barrier points of the reference.
// =============================================================================

#include "pointwise_math.hip.h"

// =============================================================================
// ABI: uniform blocks consumed by these 4 kernels (host/device parity).
// =============================================================================
static_assert(sizeof(HalationUniforms) == 56, "HalationUniforms size mismatch");
static_assert(sizeof(HalationBlurUniforms) == 16, "HalationBlurUniforms size mismatch");
static_assert(offsetof(HalationUniforms, threshold) == 16 &&
              offsetof(HalationUniforms, hal_tint_r) == 28 &&
              offsetof(HalationUniforms, bloom_strength) == 40 &&
              offsetof(HalationUniforms, has_mask) == 48,
              "HalationUniforms layout mismatch");
static_assert(offsetof(HalationBlurUniforms, sigma) == 8, "HalationBlurUniforms layout mismatch");

// =============================================================================
// 1. QUARTER-RES HIGHLIGHT EXCESS EXTRACTION
// =============================================================================
extern "C" __global__ void halation_extract_q4_f4(const float4* src, float4* out_hal,
                                                  float4* out_bloom, HalationUniforms u) {
  const uint2 gid = uint2(blockIdx.x * blockDim.x + threadIdx.x,
                          blockIdx.y * blockDim.y + threadIdx.y);

  if (gid.x >= u.q_w || gid.y >= u.q_h) return;
  // WHY: full 4x4 box average of the per-pixel thresholded excess — the same
  // WHY: statistic the fused pass forms over the block's real in-bounds pixels
  // WHY: only, so the unfused pyramid matches the fused side output.
  const uint x0 = gid.x * 4u;
  const uint y0 = gid.y * 4u;
  const uint bw = bt_min(4u, u.width > x0 ? u.width - x0 : 0u);
  const uint bh = bt_min(4u, u.height > y0 ? u.height - y0 : 0u);
  float acc = 0.0f;
  for (uint dy = 0u; dy < bh; ++dy) {
    for (uint dx = 0u; dx < bw; ++dx) {
      const float3 c = bt_max(bt_xyz(src[(y0 + dy) * u.width + (x0 + dx)]), 0.0f);
      acc += bt_max(bt_dot3(c, float3(0.2627f, 0.6780f, 0.0593f)) - u.threshold, 0.0f);
    }
  }
  const float excess = bt_max(acc / bt_max(float(bw * bh), 1.0f), 0.0f);
  const uint qi = gid.y * u.q_w + gid.x;
  out_hal[qi] = bt_f4(excess * float3(u.hal_tint_r, u.hal_tint_g, u.hal_tint_b), 1.0f);
  out_bloom[qi] = float4(excess, excess, excess, 1.0f);
}

// =============================================================================
// 2. SEPARABLE GAUSSIAN BLUR — HORIZONTAL PASS
// =============================================================================
// Tap weights are computed once per workgroup into shared memory and every tap
// is read symmetrically (halves both the expf() calls and the global loads).
extern "C" __global__ void halation_blur_h_f4(const float4* src, float4* dst,
                                              HalationBlurUniforms u) {
  const uint2 gid = uint2(blockIdx.x * blockDim.x + threadIdx.x,
                          blockIdx.y * blockDim.y + threadIdx.y);
  const uint2 tid = uint2(threadIdx.x, threadIdx.y);

  __shared__ float wtab[41];
  const float sigma = bt_max(u.sigma, 0.05f);
  const float inv = 0.5f / (sigma * sigma);
  const int R = bt_clamp(int(ceilf(2.0f * sigma)), 1, 40);
  const uint ltid = tid.y * 16u + tid.x;
  if (ltid <= uint(R)) wtab[ltid] = (ltid == 0u) ? 1.0f : expf(-float(int(ltid * ltid)) * inv);
  __syncthreads();
  if (gid.x >= u.q_w || gid.y >= u.q_h) return;
  const int W = int(u.q_w);
  const int x = int(gid.x);
  const uint row = gid.y * u.q_w;
  float4 sum = src[row + gid.x];
  float wsum = 1.0f;
  for (int k = 1; k <= R; ++k) {
    const float w = wtab[k];
    const uint xa = uint(bt_clamp(x - k, 0, W - 1));
    const uint xb = uint(bt_clamp(x + k, 0, W - 1));
    sum += (src[row + xa] + src[row + xb]) * w;
    wsum += 2.0f * w;
  }
  dst[row + gid.x] = sum / bt_max(wsum, 1e-6f);
}

// =============================================================================
// 3. SEPARABLE GAUSSIAN BLUR — VERTICAL PASS
// =============================================================================
// The source rows for a 16-row workgroup band are staged in shared memory once,
// so the taps read LDS instead of striding the q4 buffer by a full row each.
extern "C" __global__ void halation_blur_v_f4(const float4* src, float4* dst,
                                              HalationBlurUniforms u) {
  const uint2 gid = uint2(blockIdx.x * blockDim.x + threadIdx.x,
                          blockIdx.y * blockDim.y + threadIdx.y);
  const uint2 tid = uint2(threadIdx.x, threadIdx.y);
  const uint2 tg = uint2(blockIdx.x, blockIdx.y);

  __shared__ float wtab[41];
  __shared__ float4 tile[96 * 16];
  const float sigma = bt_max(u.sigma, 0.05f);
  const float inv = 0.5f / (sigma * sigma);
  const int R = bt_clamp(int(ceilf(2.0f * sigma)), 1, 40);
  const uint ltid = tid.y * 16u + tid.x;
  if (ltid <= uint(R)) wtab[ltid] = (ltid == 0u) ? 1.0f : expf(-float(int(ltid * ltid)) * inv);
  const int H = int(u.q_h);
  const int y_base = int(tg.y) * 16 - R;
  const int band = 16 + 2 * R;
  const int nload = (band * 16 + 255) / 256;
  for (int s = 0; s < nload; ++s) {
    const int slot = s * 256 + int(ltid);
    const int col = slot & 15;
    const int row = slot >> 4;
    if (row < band) {
      const int sy = bt_clamp(y_base + row, 0, H - 1);
      const int sx = int(tg.x) * 16 + col;
      tile[row * 16 + col] = (sx < int(u.q_w)) ? src[uint(sy) * u.q_w + uint(sx)]
                                               : bt_splat4(0.0f);
    }
  }
  __syncthreads();
  if (gid.x >= u.q_w || gid.y >= u.q_h) return;
  const int ly = int(tid.y);
  const int col = int(tid.x);
  const int base = ly + R;
  float4 sum = tile[base * 16 + col];
  float wsum = 1.0f;
  for (int k = 1; k <= R; ++k) {
    const float w = wtab[k];
    sum += (tile[(base - k) * 16 + col] + tile[(base + k) * 16 + col]) * w;
    wsum += 2.0f * w;
  }
  dst[gid.y * u.q_w + gid.x] = sum / bt_max(wsum, 1e-6f);
}

// =============================================================================
// 4. LINEAR-LIGHT RE-COMPOSITE (bilinear on the q4 pyramid)
// =============================================================================
extern "C" __global__ void halation_composite_f4(const float4* src, float4* dst,
                                                 const float4* hal, const float4* bloom,
                                                 const float* mask, HalationUniforms u) {
  const uint2 gid = uint2(blockIdx.x * blockDim.x + threadIdx.x,
                          blockIdx.y * blockDim.y + threadIdx.y);

  if (gid.x >= u.width || gid.y >= u.height) return;
  const uint idx = gid.y * u.width + gid.x;
  const float3 base = bt_max(bt_xyz(src[idx]), 0.0f);
  const float w = u.has_mask ? bt_clamp(mask[idx], 0.0f, 1.0f) : 1.0f;
  float3 add = bt_splat3(0.0f);
  if (w > 1e-6f && (u.hal_strength > 0.0f || u.bloom_strength > 0.0f)) {
    const float sx = (float(gid.x) + 0.5f) * (float(u.q_w) / float(u.width)) - 0.5f;
    const float sy = (float(gid.y) + 0.5f) * (float(u.q_h) / float(u.height)) - 0.5f;
    const float3 gh = (u.hal_strength > 0.0f)
                          ? pc_hal_bilerp(hal, u.q_w, u.q_h, sx, sy) : bt_splat3(0.0f);
    const float3 gb = (u.bloom_strength > 0.0f)
                          ? pc_hal_bilerp(bloom, u.q_w, u.q_h, sx, sy) : bt_splat3(0.0f);
    add = w * (u.hal_strength * gh + u.bloom_strength * gb);
  }
  float3 rgb = base + add;
  if (bt_any_nan(rgb) || bt_any_inf(rgb)) rgb = base;
  dst[idx] = bt_f4(bt_max(rgb, 0.0f), 1.0f);
}

// =============================================================================
// Thin extern "C" host launchers for the B5 HIP engine.
// Grid/block decisions mirror the reference dispatch one for one: 16x16
// workgroups over the q4 pyramid extent for extract/blur and over the full
// working extent for the composite.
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

extern "C" int bt_hip_launch_halation_extract_q4_f4(
    const float4* src, float4* out_hal, float4* out_bloom, const HalationUniforms* u,
    hipStream_t stream) {
  if (!u) return int(hipErrorInvalidValue);
  BT_HIP_AUX_EMPTY_EXTENT(u->q_w, u->q_h);
  hipLaunchKernelGGL(halation_extract_q4_f4, bt_hip_aux_grid(u->q_w, u->q_h),
                     bt_hip_aux_blocks(), 0, stream, src, out_hal, out_bloom, *u);
  return int(hipGetLastError());
}

extern "C" int bt_hip_launch_halation_blur_h_f4(
    const float4* src, float4* dst, const HalationBlurUniforms* u, hipStream_t stream) {
  if (!u) return int(hipErrorInvalidValue);
  BT_HIP_AUX_EMPTY_EXTENT(u->q_w, u->q_h);
  hipLaunchKernelGGL(halation_blur_h_f4, bt_hip_aux_grid(u->q_w, u->q_h), bt_hip_aux_blocks(),
                     0, stream, src, dst, *u);
  return int(hipGetLastError());
}

extern "C" int bt_hip_launch_halation_blur_v_f4(
    const float4* src, float4* dst, const HalationBlurUniforms* u, hipStream_t stream) {
  if (!u) return int(hipErrorInvalidValue);
  BT_HIP_AUX_EMPTY_EXTENT(u->q_w, u->q_h);
  hipLaunchKernelGGL(halation_blur_v_f4, bt_hip_aux_grid(u->q_w, u->q_h), bt_hip_aux_blocks(),
                     0, stream, src, dst, *u);
  return int(hipGetLastError());
}

extern "C" int bt_hip_launch_halation_composite_f4(
    const float4* src, float4* dst, const float4* hal, const float4* bloom, const float* mask,
    const HalationUniforms* u, hipStream_t stream) {
  if (!u) return int(hipErrorInvalidValue);
  BT_HIP_AUX_EMPTY_EXTENT(u->width, u->height);
  hipLaunchKernelGGL(halation_composite_f4, bt_hip_aux_grid(u->width, u->height),
                     bt_hip_aux_blocks(), 0, stream, src, dst, hal, bloom, mask, *u);
  return int(hipGetLastError());
}

#endif  // __HIP_DEVICE_COMPILE__
