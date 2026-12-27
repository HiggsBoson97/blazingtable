#include "pointwise_math.h"

// =============================================================================
// Blazingtable P18 Track B - Programmable Pro Color Engine (Metal 4 FP32)
//
// Scene-referred linear Rec.2020 kernels that run BEFORE the view transform so
// every stage rolls off through AgX/sigmoid/filmic with zero digital clipping.
//   - curves / colorslice / skinuniformity evaluate as function-constant stages
//     of the ONE fused pointwise pass (pc_eval_curves, pc_eval_oklab_stages and
//     pc_eval_halation in pointwise_math.h), so the whole Pro Color stack rides
//     the same 120 Hz fused dispatch as the rest of the grade.
//   - The physical red-orange halation + neutral optical bloom pyramids below
//     extract scene-referred luminance excess into a quarter-resolution grid,
//     blur it with separable Gaussian passes (threadgroup weight table) and add
//     it back in linear light (pc_eval_halation, bilinear on the q4 grid).
//
// The 7 x 256 FP32 spline LUTs are baked on the host (src/core/spline_lut.cpp)
// and uploaded once into a shared unified-memory buffer for O(1) sampling.
// =============================================================================

kernel void halation_extract_q4_f4(device const float4* src [[buffer(0)]],
                                   device float4* out_hal [[buffer(1)]],
                                   device float4* out_bloom [[buffer(2)]],
                                   constant HalationUniforms& u [[buffer(3)]],
                                   uint2 gid [[thread_position_in_grid]]) {
  if (gid.x >= u.q_w || gid.y >= u.q_h) return;
  // Full 4x4 box average of the per-pixel thresholded excess — the exact same
  // statistic pc_hal_extract_blocks() forms inside the fused pass, averaged over
  // the block's real in-bounds pixels only, so --no-fusion matches fused output.
  const uint x0 = gid.x * 4u;
  const uint y0 = gid.y * 4u;
  const uint bw = min(4u, u.width > x0 ? u.width - x0 : 0u);
  const uint bh = min(4u, u.height > y0 ? u.height - y0 : 0u);
  float acc = 0.0f;
  for (uint dy = 0u; dy < bh; ++dy) {
    for (uint dx = 0u; dx < bw; ++dx) {
      const float3 c = max(src[(y0 + dy) * u.width + (x0 + dx)].rgb, 0.0f);
      acc += max(dot(c, float3(0.2627f, 0.6780f, 0.0593f)) - u.threshold, 0.0f);
    }
  }
  const float excess = max(acc / max(float(bw * bh), 1.0f), 0.0f);
  const uint qi = gid.y * u.q_w + gid.x;
  out_hal[qi] = float4(excess * float3(u.hal_tint_r, u.hal_tint_g, u.hal_tint_b), 1.0f);
  out_bloom[qi] = float4(excess, excess, excess, 1.0f);
}

// Separable Gaussian blur on the quarter-res pyramid. The tap weights are
// computed once per threadgroup into threadgroup memory and the kernel is
// evaluated symmetrically (halves both the exp() calls and the loads).
kernel void halation_blur_h_f4(device const float4* src [[buffer(0)]],
                               device float4* dst [[buffer(1)]],
                               constant HalationBlurUniforms& u [[buffer(2)]],
                               uint2 gid [[thread_position_in_grid]],
                               uint2 tid [[thread_position_in_threadgroup]]) {
  threadgroup float wtab[41];
  const float sigma = max(u.sigma, 0.05f);
  const float inv = 0.5f / (sigma * sigma);
  int R = clamp(int(ceil(2.0f * sigma)), 1, 40);
  const uint ltid = tid.y * 16u + tid.x;
  if (ltid <= uint(R)) wtab[ltid] = (ltid == 0u) ? 1.0f : exp(-float(int(ltid * ltid)) * inv);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (gid.x >= u.q_w || gid.y >= u.q_h) return;
  const int W = int(u.q_w);
  const int x = int(gid.x);
  const uint row = gid.y * u.q_w;
  float4 sum = src[row + gid.x];
  float wsum = 1.0f;
  for (int k = 1; k <= R; ++k) {
    const float w = wtab[k];
    const uint xa = uint(clamp(x - k, 0, W - 1));
    const uint xb = uint(clamp(x + k, 0, W - 1));
    sum += (src[row + xa] + src[row + xb]) * w;
    wsum += 2.0f * w;
  }
  dst[row + gid.x] = sum / max(wsum, 1e-6f);
}

// Vertical pass: the source rows for a 16-row threadgroup band are staged in
// threadgroup memory once, so the Gaussian taps read shared memory instead of
// striding the q4 buffer by a full row per tap.
kernel void halation_blur_v_f4(device const float4* src [[buffer(0)]],
                               device float4* dst [[buffer(1)]],
                               constant HalationBlurUniforms& u [[buffer(2)]],
                               uint2 gid [[thread_position_in_grid]],
                               uint2 tid [[thread_position_in_threadgroup]],
                               uint2 tg [[threadgroup_position_in_grid]]) {
  threadgroup float wtab[41];
  threadgroup float4 tile[96 * 16];
  const float sigma = max(u.sigma, 0.05f);
  const float inv = 0.5f / (sigma * sigma);
  const int R = clamp(int(ceil(2.0f * sigma)), 1, 40);
  const uint ltid = tid.y * 16u + tid.x;
  if (ltid <= uint(R)) wtab[ltid] = (ltid == 0u) ? 1.0f : exp(-float(int(ltid * ltid)) * inv);
  const int H = int(u.q_h);
  const int y_base = int(tg.y) * 16 - R;
  const int band = 16 + 2 * R;
  const int nload = (band * 16 + 255) / 256;
  for (int s = 0; s < nload; ++s) {
    const int slot = s * 256 + int(ltid);
    const int col = slot & 15;
    const int row = slot >> 4;
    if (row < band) {
      const int sy = clamp(y_base + row, 0, H - 1);
      const int sx = int(tg.x) * 16 + col;
      tile[row * 16 + col] = (sx < int(u.q_w)) ? src[uint(sy) * u.q_w + uint(sx)] : float4(0.0f);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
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
  dst[gid.y * u.q_w + gid.x] = sum / max(wsum, 1e-6f);
}

kernel void halation_composite_f4(device const float4* src [[buffer(0)]],
                                  device float4* dst [[buffer(1)]],
                                  device const float4* hal [[buffer(2)]],
                                  device const float4* bloom [[buffer(3)]],
                                  device const float* mask [[buffer(4)]],
                                  constant HalationUniforms& u [[buffer(5)]],
                                  uint2 gid [[thread_position_in_grid]]) {
  if (gid.x >= u.width || gid.y >= u.height) return;
  const uint idx = gid.y * u.width + gid.x;
  const float3 base = max(src[idx].rgb, 0.0f);
  const float w = u.has_mask ? clamp(mask[idx], 0.0f, 1.0f) : 1.0f;
  float3 add = float3(0.0f);
  if (w > 1e-6f && (u.hal_strength > 0.0f || u.bloom_strength > 0.0f)) {
    const float sx = (float(gid.x) + 0.5f) * (float(u.q_w) / float(u.width)) - 0.5f;
    const float sy = (float(gid.y) + 0.5f) * (float(u.q_h) / float(u.height)) - 0.5f;
    const float3 gh = (u.hal_strength > 0.0f) ? pc_hal_bilerp(hal, u.q_w, u.q_h, sx, sy) : float3(0.0f);
    const float3 gb = (u.bloom_strength > 0.0f) ? pc_hal_bilerp(bloom, u.q_w, u.q_h, sx, sy) : float3(0.0f);
    add = w * (u.hal_strength * gh + u.bloom_strength * gb);
  }
  float3 rgb = base + add;
  if (any(isnan(rgb)) || any(isinf(rgb))) rgb = base;
  dst[idx] = float4(max(rgb, 0.0f), 1.0f);
}
