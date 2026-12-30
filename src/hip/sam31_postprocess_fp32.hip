// =============================================================================
// Blazingtable — HIP (ROCm, gfx1103 / RDNA3 wave32) FP32 SAM 3.1 postprocess
// (18 kernels, 1D grid, bit-faithful CPU parity in the clamp/gate/smoothstep
// math).
//
// The 18 compute entry points of src/metal/sam31_postprocess_fp32.metal, one
// for one, with the same 1D launch geometry and the same IEEE FP32 math. The
// scalar uniform arguments (row_count, elem_count, w, h, rad, thresh, eps, n,
// ...) become by-value kernel parameters (HIP kernarg memory) exactly where the
// reference passes a constant reference. sam31_decode_union_f16 is the only
// FP16 input kernel: it reads __half logits and computes strictly in FP32.
// =============================================================================

#include "pointwise_math.hip.h"
#include <hip/hip_fp16.h>

// =============================================================================
// ABI: joint-bilateral tap descriptor (host/device parity).
// =============================================================================
struct Sam31JbfTapF32 {
  int32_t dx;
  int32_t dy;
  float sw;
};
static_assert(sizeof(Sam31JbfTapF32) == 12, "Sam31JbfTapF32 size mismatch");

__device__ __forceinline__ float s31_clamp01(float v) {
  return (v != v) ? 0.0f : bt_clamp(v, 0.0f, 1.0f);
}

__device__ __forceinline__ float s31_smoothstep(float e0, float e1, float x) {
  const float denom = e1 - e0;
  if (denom <= 1e-7f) return x >= e1 ? 1.0f : 0.0f;
  const float t = s31_clamp01((x - e0) / denom);
  return t * t * (3.0f - 2.0f * t);
}

// HW: FP16 detector logits [row_count, elem_count] -> fast sigmoid max-union reduction.
extern "C" __global__ void sam31_decode_union_f16(const __half* rows, float* dst, uint row_count,
                                                  uint elem_count, uint reset) {
  const uint gid = blockIdx.x * blockDim.x + threadIdx.x;
  if (gid >= elem_count) return;
  float acc = reset != 0u ? 0.0f : dst[gid];
  for (uint r = 0; r < row_count; ++r) {
    const float x = __half2float(rows[size_t(r) * size_t(elem_count) + gid]);
    const float c = bt_clamp(-x, -20.0f, 20.0f);
    const float s = 1.0f / (1.0f + expf(c));
    acc = bt_max(acc, s);
  }
  dst[gid] = acc;
}

extern "C" __global__ void sam31_decode_union_f32(const float* rows, float* dst, uint row_count,
                                                  uint elem_count, uint reset) {
  const uint gid = blockIdx.x * blockDim.x + threadIdx.x;
  if (gid >= elem_count) return;
  float acc = reset != 0u ? 0.0f : dst[gid];
  for (uint r = 0; r < row_count; ++r) {
    const float x = rows[size_t(r) * size_t(elem_count) + gid];
    const float c = bt_clamp(-x, -20.0f, 20.0f);
    const float s = 1.0f / (1.0f + expf(c));
    acc = bt_max(acc, s);
  }
  dst[gid] = acc;
}

// HW: 288x288 separable min/max edge band: horizontal pass then vertical pass.
extern "C" __global__ void sam31_edge_row_minmax_f32(const float* src, float* rmin, float* rmax,
                                                     uint w, uint h, uint rad) {
  const uint gid = blockIdx.x * blockDim.x + threadIdx.x;
  if (gid >= w * h) return;
  const uint x = gid % w;
  const uint y = gid / w;
  const float* row = src + size_t(y) * size_t(w);
  const uint x0 = x > rad ? (x - rad) : 0u;
  const uint x1 = bt_min(w - 1u, x + rad);
  float mn = 1.0f;
  float mx = 0.0f;
  for (uint xx = x0; xx <= x1; ++xx) {
    const float v = row[xx];
    mn = bt_min(mn, v);
    mx = bt_max(mx, v);
  }
  rmin[gid] = mn;
  rmax[gid] = mx;
}

extern "C" __global__ void sam31_edge_band_f32(const float* rmin, const float* rmax, uchar* edge,
                                               uint w, uint h, uint rad, float thresh) {
  const uint gid = blockIdx.x * blockDim.x + threadIdx.x;
  if (gid >= w * h) return;
  const uint x = gid % w;
  const uint y = gid / w;
  const uint y0 = y > rad ? (y - rad) : 0u;
  const uint y1 = bt_min(h - 1u, y + rad);
  float mn = 1.0f;
  float mx = 0.0f;
  for (uint yy = y0; yy <= y1; ++yy) {
    mn = bt_min(mn, rmin[size_t(yy) * size_t(w) + x]);
    mx = bt_max(mx, rmax[size_t(yy) * size_t(w) + x]);
  }
  edge[gid] = (mx - mn) > thresh ? uchar(1) : uchar(0);
}

extern "C" __global__ void sam31_active_upsample_u8(const uchar* edge, uchar* active,
                                                    uint src_size, uint dst_w, uint dst_h) {
  const uint gid = blockIdx.x * blockDim.x + threadIdx.x;
  if (gid >= dst_w * dst_h) return;
  const uint x = gid % dst_w;
  const uint y = gid / dst_w;
  const uint sy = bt_min(src_size - 1u,
                         uint((float(y) + 0.5f) * float(src_size) / float(dst_h)));
  const uint sx = bt_min(src_size - 1u,
                         uint((float(x) + 0.5f) * float(src_size) / float(dst_w)));
  active[gid] = edge[size_t(sy) * size_t(src_size) + sx];
}

// HW: separable box blur (clamped window, direct sum).
extern "C" __global__ void sam31_box_blur_h_f32(const float* src, float* dst, uint w, uint h,
                                                uint radius) {
  const uint gid = blockIdx.x * blockDim.x + threadIdx.x;
  if (gid >= w * h) return;
  const uint x = gid % w;
  const uint y = gid / w;
  const uint x0 = x > radius ? (x - radius) : 0u;
  const uint x1 = bt_min(w - 1u, x + radius);
  const float* row = src + size_t(y) * size_t(w);
  float sum = 0.0f;
  for (uint xx = x0; xx <= x1; ++xx) sum += row[xx];
  dst[gid] = sum / float(x1 - x0 + 1u);
}

extern "C" __global__ void sam31_box_blur_v_f32(const float* src, float* dst, uint w, uint h,
                                                uint radius) {
  const uint gid = blockIdx.x * blockDim.x + threadIdx.x;
  if (gid >= w * h) return;
  const uint x = gid % w;
  const uint y = gid / w;
  const uint y0 = y > radius ? (y - radius) : 0u;
  const uint y1 = bt_min(h - 1u, y + radius);
  float sum = 0.0f;
  for (uint yy = y0; yy <= y1; ++yy) sum += src[size_t(yy) * size_t(w) + x];
  dst[gid] = sum / float(y1 - y0 + 1u);
}

// HW: fused elementwise product + horizontal box mean (guided-filter moment pass).
extern "C" __global__ void sam31_mul_blur_h_f32(const float* a, const float* b, float* dst,
                                                uint w, uint h, uint radius) {
  const uint gid = blockIdx.x * blockDim.x + threadIdx.x;
  if (gid >= w * h) return;
  const uint x = gid % w;
  const uint y = gid / w;
  const uint x0 = x > radius ? (x - radius) : 0u;
  const uint x1 = bt_min(w - 1u, x + radius);
  const size_t base = size_t(y) * size_t(w);
  float sum = 0.0f;
  for (uint xx = x0; xx <= x1; ++xx) sum += a[base + xx] * b[base + xx];
  dst[gid] = sum / float(x1 - x0 + 1u);
}

// HW: He-Sun-Tang 3-channel guided filter: per-pixel 3x3 range solve.
extern "C" __global__ void sam31_guided_solve_f32(
    const float* mr, const float* mg, const float* mb, const float* mp, const float* crr,
    const float* crg, const float* crb, const float* cgg, const float* cgb, const float* cbb,
    const float* crp, const float* cgp, const float* cbp, float* ar, float* ag, float* ab,
    float* bval, float eps, uint n) {
  const uint gid = blockIdx.x * blockDim.x + threadIdx.x;
  if (gid >= n) return;
  const float vrr = crr[gid] - mr[gid] * mr[gid] + eps;
  const float vrg = crg[gid] - mr[gid] * mg[gid];
  const float vrb = crb[gid] - mr[gid] * mb[gid];
  const float vgg = cgg[gid] - mg[gid] * mg[gid] + eps;
  const float vgb = cgb[gid] - mg[gid] * mb[gid];
  const float vbb = cbb[gid] - mb[gid] * mb[gid] + eps;
  const float vrp = crp[gid] - mr[gid] * mp[gid];
  const float vgp = cgp[gid] - mg[gid] * mp[gid];
  const float vbp = cbp[gid] - mb[gid] * mp[gid];

  const float i00 = vgg * vbb - vgb * vgb;
  const float i01 = vrb * vgb - vrg * vbb;
  const float i02 = vrg * vgb - vrb * vgg;
  const float i11 = vrr * vbb - vrb * vrb;
  const float i12 = vrb * vrg - vrr * vgb;
  const float i22 = vrr * vgg - vrg * vrg;
  const float det = vrr * i00 + vrg * i01 + vrb * i02;
  const float inv_det = fabsf(det) > 1e-12f ? (1.0f / det) : 0.0f;

  const float a_r = (i00 * vrp + i01 * vgp + i02 * vbp) * inv_det;
  const float a_g = (i01 * vrp + i11 * vgp + i12 * vbp) * inv_det;
  const float a_b = (i02 * vrp + i12 * vgp + i22 * vbp) * inv_det;
  ar[gid] = a_r;
  ag[gid] = a_g;
  ab[gid] = a_b;
  bval[gid] = mp[gid] - a_r * mr[gid] - a_g * mg[gid] - a_b * mb[gid];
}

extern "C" __global__ void sam31_guided_apply_f32(const float* mar, const float* mag,
                                                  const float* mab, const float* mbval,
                                                  const float* gr, const float* gg,
                                                  const float* gb, float* out, uint n) {
  const uint gid = blockIdx.x * blockDim.x + threadIdx.x;
  if (gid >= n) return;
  out[gid] = s31_clamp01(mar[gid] * gr[gid] + mag[gid] * gg[gid] + mab[gid] * gb[gid] + mbval[gid]);
}

extern "C" __global__ void sam31_jbf_cw_fill_f32(const float* mask, float* cw, const float* cw_lut,
                                                 uint n, uint bins) {
  const uint gid = blockIdx.x * blockDim.x + threadIdx.x;
  if (gid >= n) return;
  const float m = s31_clamp01(mask[gid]);
  const float f = m * float(bins);
  const int idx = bt_min(int(bins) - 1, int(f));
  const float frac = f - float(idx);
  cw[gid] = cw_lut[idx] + frac * (cw_lut[idx + 1] - cw_lut[idx]);
}

extern "C" __global__ void sam31_jbf_band_f32(const float* gr, const float* gg, const float* gb,
                                              const float* mask, const float* cw,
                                              const uchar* active, const Sam31JbfTapF32* taps,
                                              const float* col_lut, float* dst, uint w, uint h,
                                              uint n_taps, uint col_bins, float d2_max,
                                              float inv_d2_step) {
  const uint gid = blockIdx.x * blockDim.x + threadIdx.x;
  if (gid >= w * h) return;
  const float m0 = mask[gid];
  if (active[gid] == 0u) {
    dst[gid] = m0;
    return;
  }
  const int x = int(gid % w);
  const int y = int(gid / w);
  const float r0 = gr[gid];
  const float g0 = gg[gid];
  const float b0 = gb[gid];
  float num = 0.0f;
  float den = 0.0f;
  for (uint t = 0; t < n_taps; ++t) {
    const int dx = taps[t].dx;
    const int dy = taps[t].dy;
    const float sw = taps[t].sw;
    const int xx = bt_clamp(x + dx, 0, int(w) - 1);
    const int yy = bt_clamp(y + dy, 0, int(h) - 1);
    const size_t j = size_t(yy) * size_t(w) + size_t(xx);
    const float dr = gr[j] - r0;
    const float dg = gg[j] - g0;
    const float db = gb[j] - b0;
    const float d2 = dr * dr + dg * dg + db * db;
    if (d2 >= d2_max) continue;
    const float fidx = d2 * inv_d2_step;
    const int idx = bt_min(int(col_bins) - 1, int(fidx));
    const float frac = fidx - float(idx);
    const float cw_exp = col_lut[idx] + frac * (col_lut[idx + 1] - col_lut[idx]);
    const float wt = cw[j] * sw * cw_exp;
    num += wt * mask[j];
    den += wt;
  }
  dst[gid] = num / bt_max(den, 1e-8f);
}

extern "C" __global__ void sam31_gate_blend_f32(const float* refined, const float* support,
                                                float* dst, uint n) {
  const uint gid = blockIdx.x * blockDim.x + threadIdx.x;
  if (gid >= n) return;
  const float sup_gate = s31_smoothstep(0.12f, 0.34f, support[gid]);
  const float v = refined[gid] * sup_gate;
  dst[gid] = s31_clamp01((v - 0.15f) / 0.65f);
}

extern "C" __global__ void sam31_clamp_affine_f32(float* data, float offset, float scale,
                                                  uint n) {
  const uint gid = blockIdx.x * blockDim.x + threadIdx.x;
  if (gid >= n) return;
  data[gid] = s31_clamp01((data[gid] - offset) / scale);
}

extern "C" __global__ void sam31_invert_clamp_f32(float* data, uint invert, uint n) {
  const uint gid = blockIdx.x * blockDim.x + threadIdx.x;
  if (gid >= n) return;
  const float v = invert != 0u ? (1.0f - data[gid]) : data[gid];
  data[gid] = s31_clamp01(v);
}

extern "C" __global__ void sam31_resample_bilinear_f32(const float* src, float* dst, uint sw,
                                                       uint sh, uint dw, uint dh) {
  const uint gid = blockIdx.x * blockDim.x + threadIdx.x;
  if (gid >= dw * dh) return;
  const uint dx = gid % dw;
  const uint dy = gid / dw;
  const float sx_scale = float(sw) / float(dw);
  const float sy_scale = float(sh) / float(dh);
  const float sx = bt_clamp((float(dx) + 0.5f) * sx_scale - 0.5f, 0.0f, float(sw - 1u));
  const float sy = bt_clamp((float(dy) + 0.5f) * sy_scale - 0.5f, 0.0f, float(sh - 1u));
  const uint x0 = uint(floorf(sx));
  const uint x1 = bt_min(x0 + 1u, sw - 1u);
  const float fx = sx - float(x0);
  const uint y0 = uint(floorf(sy));
  const uint y1 = bt_min(y0 + 1u, sh - 1u);
  const float fy = sy - float(y0);
  const float* row0 = src + size_t(y0) * size_t(sw);
  const float* row1 = src + size_t(y1) * size_t(sw);
  const float top = row0[x0] + fx * (row0[x1] - row0[x0]);
  const float bot = row1[x0] + fx * (row1[x1] - row1[x0]);
  dst[gid] = bt_clamp(top + fy * (bot - top), 0.0f, 1.0f);
}

// HW: fused bilinear resample + EXIF upright->sensor orientation rotate.
extern "C" __global__ void sam31_resize_rotate_f32(const float* src, float* dst, uint sw,
                                                   uint sh, uint uw, uint uh, uint sensor_w,
                                                   uint sensor_h, uint exif) {
  const uint gid = blockIdx.x * blockDim.x + threadIdx.x;
  if (gid >= sensor_w * sensor_h) return;
  const uint sx = gid % sensor_w;
  const uint sy = gid / sensor_w;
  uint ux = sx;
  uint uy = sy;
  if (exif == 3u) {
    ux = uw - 1u - sx;
    uy = uh - 1u - sy;
  } else if (exif == 6u) {
    ux = uw - 1u - sy;
    uy = sx;
  } else if (exif == 8u) {
    ux = sy;
    uy = uh - 1u - sx;
  }
  const float sx_scale = float(sw) / float(uw);
  const float sy_scale = float(sh) / float(uh);
  const float fx_pos = bt_clamp((float(ux) + 0.5f) * sx_scale - 0.5f, 0.0f, float(sw - 1u));
  const float fy_pos = bt_clamp((float(uy) + 0.5f) * sy_scale - 0.5f, 0.0f, float(sh - 1u));
  const uint x0 = uint(floorf(fx_pos));
  const uint x1 = bt_min(x0 + 1u, sw - 1u);
  const float fx = fx_pos - float(x0);
  const uint y0 = uint(floorf(fy_pos));
  const uint y1 = bt_min(y0 + 1u, sh - 1u);
  const float fy = fy_pos - float(y0);
  const float* row0 = src + size_t(y0) * size_t(sw);
  const float* row1 = src + size_t(y1) * size_t(sw);
  const float top = row0[x0] + fx * (row0[x1] - row0[x0]);
  const float bot = row1[x0] + fx * (row1[x1] - row1[x0]);
  dst[gid] = bt_clamp(top + fy * (bot - top), 0.0f, 1.0f);
}

// HW: BiRefNet alpha + SAM person core union (subject / background modes).
extern "C" __global__ void sam31_biref_union_f32(const float* br, const float* sam_up, float* dst,
                                                 uint n, uint invert_bg) {
  const uint gid = blockIdx.x * blockDim.x + threadIdx.x;
  if (gid >= n) return;
  const float sam_core = s31_smoothstep(0.55f, 0.85f, sam_up[gid]);
  const float subj = bt_max(br[gid], sam_core);
  dst[gid] = invert_bg != 0u ? (1.0f - subj) : subj;
}

// =============================================================================
// Thin extern "C" host launchers for the B5 HIP engine.
// One 1D grid decision per kernel: 256 threads per workgroup over the element
// count of the pass, mirroring the reference 1D thread-per-element dispatch.
// =============================================================================
#ifndef __HIP_DEVICE_COMPILE__

namespace {
constexpr uint32_t kBtHipAuxBlock1d = 256u;

inline dim3 bt_hip_aux_blocks1d() { return dim3(kBtHipAuxBlock1d, 1u, 1u); }

inline dim3 bt_hip_aux_grid1d(uint64_t n) {
  return dim3(uint32_t((n + uint64_t(kBtHipAuxBlock1d) - 1u) / uint64_t(kBtHipAuxBlock1d)), 1u,
              1u);
}
}  // namespace

#define BT_HIP_AUX_SKIP_EMPTY(n)          \
  do {                                    \
    if ((n) == 0u) return int(hipSuccess); \
  } while (0)

extern "C" int bt_hip_launch_sam31_decode_union_f16(const __half* rows, float* dst,
                                                     uint32_t row_count, uint32_t elem_count,
                                                     uint32_t reset, hipStream_t stream) {
  BT_HIP_AUX_SKIP_EMPTY(elem_count);
  hipLaunchKernelGGL(sam31_decode_union_f16, bt_hip_aux_grid1d(elem_count), bt_hip_aux_blocks1d(),
                     0, stream, rows, dst, row_count, elem_count, reset);
  return int(hipGetLastError());
}

extern "C" int bt_hip_launch_sam31_decode_union_f32(const float* rows, float* dst,
                                                     uint32_t row_count, uint32_t elem_count,
                                                     uint32_t reset, hipStream_t stream) {
  BT_HIP_AUX_SKIP_EMPTY(elem_count);
  hipLaunchKernelGGL(sam31_decode_union_f32, bt_hip_aux_grid1d(elem_count), bt_hip_aux_blocks1d(),
                     0, stream, rows, dst, row_count, elem_count, reset);
  return int(hipGetLastError());
}

extern "C" int bt_hip_launch_sam31_edge_row_minmax_f32(const float* src, float* rmin, float* rmax,
                                                        uint32_t w, uint32_t h, uint32_t rad,
                                                        hipStream_t stream) {
  BT_HIP_AUX_SKIP_EMPTY(w * h);
  hipLaunchKernelGGL(sam31_edge_row_minmax_f32, bt_hip_aux_grid1d(uint64_t(w) * h),
                     bt_hip_aux_blocks1d(), 0, stream, src, rmin, rmax, w, h, rad);
  return int(hipGetLastError());
}

extern "C" int bt_hip_launch_sam31_edge_band_f32(const float* rmin, const float* rmax,
                                                 uchar* edge, uint32_t w, uint32_t h, uint32_t rad,
                                                 float thresh, hipStream_t stream) {
  BT_HIP_AUX_SKIP_EMPTY(w * h);
  hipLaunchKernelGGL(sam31_edge_band_f32, bt_hip_aux_grid1d(uint64_t(w) * h),
                     bt_hip_aux_blocks1d(), 0, stream, rmin, rmax, edge, w, h, rad, thresh);
  return int(hipGetLastError());
}

extern "C" int bt_hip_launch_sam31_active_upsample_u8(const uchar* edge, uchar* active,
                                                       uint32_t src_size, uint32_t dst_w,
                                                       uint32_t dst_h, hipStream_t stream) {
  BT_HIP_AUX_SKIP_EMPTY(dst_w * dst_h);
  hipLaunchKernelGGL(sam31_active_upsample_u8, bt_hip_aux_grid1d(uint64_t(dst_w) * dst_h),
                     bt_hip_aux_blocks1d(), 0, stream, edge, active, src_size, dst_w, dst_h);
  return int(hipGetLastError());
}

extern "C" int bt_hip_launch_sam31_box_blur_h_f32(const float* src, float* dst, uint32_t w,
                                                   uint32_t h, uint32_t radius,
                                                   hipStream_t stream) {
  BT_HIP_AUX_SKIP_EMPTY(w * h);
  hipLaunchKernelGGL(sam31_box_blur_h_f32, bt_hip_aux_grid1d(uint64_t(w) * h),
                     bt_hip_aux_blocks1d(), 0, stream, src, dst, w, h, radius);
  return int(hipGetLastError());
}

extern "C" int bt_hip_launch_sam31_box_blur_v_f32(const float* src, float* dst, uint32_t w,
                                                   uint32_t h, uint32_t radius,
                                                   hipStream_t stream) {
  BT_HIP_AUX_SKIP_EMPTY(w * h);
  hipLaunchKernelGGL(sam31_box_blur_v_f32, bt_hip_aux_grid1d(uint64_t(w) * h),
                     bt_hip_aux_blocks1d(), 0, stream, src, dst, w, h, radius);
  return int(hipGetLastError());
}

extern "C" int bt_hip_launch_sam31_mul_blur_h_f32(const float* a, const float* b, float* dst,
                                                   uint32_t w, uint32_t h, uint32_t radius,
                                                   hipStream_t stream) {
  BT_HIP_AUX_SKIP_EMPTY(w * h);
  hipLaunchKernelGGL(sam31_mul_blur_h_f32, bt_hip_aux_grid1d(uint64_t(w) * h),
                     bt_hip_aux_blocks1d(), 0, stream, a, b, dst, w, h, radius);
  return int(hipGetLastError());
}

extern "C" int bt_hip_launch_sam31_guided_solve_f32(
    const float* mr, const float* mg, const float* mb, const float* mp, const float* crr,
    const float* crg, const float* crb, const float* cgg, const float* cgb, const float* cbb,
    const float* crp, const float* cgp, const float* cbp, float* ar, float* ag, float* ab,
    float* bval, float eps, uint32_t n, hipStream_t stream) {
  BT_HIP_AUX_SKIP_EMPTY(n);
  hipLaunchKernelGGL(sam31_guided_solve_f32, bt_hip_aux_grid1d(n), bt_hip_aux_blocks1d(), 0,
                     stream, mr, mg, mb, mp, crr, crg, crb, cgg, cgb, cbb, crp, cgp, cbp, ar, ag,
                     ab, bval, eps, n);
  return int(hipGetLastError());
}

extern "C" int bt_hip_launch_sam31_guided_apply_f32(
    const float* mar, const float* mag, const float* mab, const float* mbval, const float* gr,
    const float* gg, const float* gb, float* out, uint32_t n, hipStream_t stream) {
  BT_HIP_AUX_SKIP_EMPTY(n);
  hipLaunchKernelGGL(sam31_guided_apply_f32, bt_hip_aux_grid1d(n), bt_hip_aux_blocks1d(), 0,
                     stream, mar, mag, mab, mbval, gr, gg, gb, out, n);
  return int(hipGetLastError());
}

extern "C" int bt_hip_launch_sam31_jbf_cw_fill_f32(const float* mask, float* cw,
                                                    const float* cw_lut, uint32_t n,
                                                    uint32_t bins, hipStream_t stream) {
  BT_HIP_AUX_SKIP_EMPTY(n);
  hipLaunchKernelGGL(sam31_jbf_cw_fill_f32, bt_hip_aux_grid1d(n), bt_hip_aux_blocks1d(), 0,
                     stream, mask, cw, cw_lut, n, bins);
  return int(hipGetLastError());
}

extern "C" int bt_hip_launch_sam31_jbf_band_f32(
    const float* gr, const float* gg, const float* gb, const float* mask, const float* cw,
    const uchar* active, const Sam31JbfTapF32* taps, const float* col_lut, float* dst, uint32_t w,
    uint32_t h, uint32_t n_taps, uint32_t col_bins, float d2_max, float inv_d2_step,
    hipStream_t stream) {
  BT_HIP_AUX_SKIP_EMPTY(w * h);
  hipLaunchKernelGGL(sam31_jbf_band_f32, bt_hip_aux_grid1d(uint64_t(w) * h),
                     bt_hip_aux_blocks1d(), 0, stream, gr, gg, gb, mask, cw, active, taps, col_lut,
                     dst, w, h, n_taps, col_bins, d2_max, inv_d2_step);
  return int(hipGetLastError());
}

extern "C" int bt_hip_launch_sam31_gate_blend_f32(const float* refined, const float* support,
                                                   float* dst, uint32_t n, hipStream_t stream) {
  BT_HIP_AUX_SKIP_EMPTY(n);
  hipLaunchKernelGGL(sam31_gate_blend_f32, bt_hip_aux_grid1d(n), bt_hip_aux_blocks1d(), 0,
                     stream, refined, support, dst, n);
  return int(hipGetLastError());
}

extern "C" int bt_hip_launch_sam31_clamp_affine_f32(float* data, float offset, float scale,
                                                     uint32_t n, hipStream_t stream) {
  BT_HIP_AUX_SKIP_EMPTY(n);
  hipLaunchKernelGGL(sam31_clamp_affine_f32, bt_hip_aux_grid1d(n), bt_hip_aux_blocks1d(), 0,
                     stream, data, offset, scale, n);
  return int(hipGetLastError());
}

extern "C" int bt_hip_launch_sam31_invert_clamp_f32(float* data, uint32_t invert, uint32_t n,
                                                     hipStream_t stream) {
  BT_HIP_AUX_SKIP_EMPTY(n);
  hipLaunchKernelGGL(sam31_invert_clamp_f32, bt_hip_aux_grid1d(n), bt_hip_aux_blocks1d(), 0,
                     stream, data, invert, n);
  return int(hipGetLastError());
}

extern "C" int bt_hip_launch_sam31_resample_bilinear_f32(const float* src, float* dst, uint32_t sw,
                                                           uint32_t sh, uint32_t dw, uint32_t dh,
                                                           hipStream_t stream) {
  BT_HIP_AUX_SKIP_EMPTY(dw * dh);
  hipLaunchKernelGGL(sam31_resample_bilinear_f32, bt_hip_aux_grid1d(uint64_t(dw) * dh),
                     bt_hip_aux_blocks1d(), 0, stream, src, dst, sw, sh, dw, dh);
  return int(hipGetLastError());
}

extern "C" int bt_hip_launch_sam31_resize_rotate_f32(const float* src, float* dst, uint32_t sw,
                                                      uint32_t sh, uint32_t uw, uint32_t uh,
                                                      uint32_t sensor_w, uint32_t sensor_h,
                                                      uint32_t exif, hipStream_t stream) {
  BT_HIP_AUX_SKIP_EMPTY(sensor_w * sensor_h);
  hipLaunchKernelGGL(sam31_resize_rotate_f32, bt_hip_aux_grid1d(uint64_t(sensor_w) * sensor_h),
                     bt_hip_aux_blocks1d(), 0, stream, src, dst, sw, sh, uw, uh, sensor_w, sensor_h,
                     exif);
  return int(hipGetLastError());
}

extern "C" int bt_hip_launch_sam31_biref_union_f32(const float* br, const float* sam_up,
                                                    float* dst, uint32_t n, uint32_t invert_bg,
                                                    hipStream_t stream) {
  BT_HIP_AUX_SKIP_EMPTY(n);
  hipLaunchKernelGGL(sam31_biref_union_f32, bt_hip_aux_grid1d(n), bt_hip_aux_blocks1d(), 0,
                     stream, br, sam_up, dst, n, invert_bg);
  return int(hipGetLastError());
}

#endif  // __HIP_DEVICE_COMPILE__
