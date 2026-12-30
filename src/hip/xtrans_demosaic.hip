// =============================================================================
// Blazingtable — HIP (ROCm, gfx1103 / RDNA3 wave32) native Fujifilm X-Trans
// (6x6 CFA) demosaic, pure FP32 (1 kernel).
//
// The compute entry point of src/metal/xtrans_demosaic.metal, one for one, with
// the same 16x16 workgroup geometry (24x24 tiled patch -> 16x16 output core,
// 2 px halo) and the same IEEE FP32 math:
//   1. Normalize + black-subtract + white-balance each CFA sample on the fly.
//   2. Interpolate the green plane with 4-direction (+-H, +-V, +-D1, +-D2) linear
//      estimates weighted by the inverse of the directional green gradient.
//   3. Reconstruct R/B by interpolating (colour - green) differences with
//      inverse distance * inverse local green-difference weighting, so chroma
//      never bleeds across edges.
// The 24x24 CFA / green / tag patches live in __shared__ memory (~5 KiB LDS)
// so 60+ MP sensors are dispatched in a single pass with no host round-trips.
// =============================================================================

#include "pointwise_math.hip.h"

// =============================================================================
// ABI: uniform block consumed by the demosaic kernel (host/device parity).
// =============================================================================
static_assert(sizeof(XTransPrepUniforms) == 128, "XTransPrepUniforms size mismatch");
static_assert(offsetof(XTransPrepUniforms, black) == 32 && offsetof(XTransPrepUniforms, wb_mul) == 48 &&
              offsetof(XTransPrepUniforms, xtrans) == 80 && offsetof(XTransPrepUniforms, _pad2) == 116,
              "XTransPrepUniforms layout mismatch");

#define XT_TW 24                 // workgroup patch width (16 core + 2*4 halo)
#define XT_TN (XT_TW * XT_TW)    // 576
#define XT_TGS 256u              // 16x16 threads
#define XT_HALO 4                // patch pixels before the first core pixel
#define XT_GREEN_LO 2            // green plane is computed on [2 .. 21]
#define XT_GREEN_HI 21

__device__ __forceinline__ int xt_cx(int x) { return bt_clamp(x, 0, XT_TW - 1); }

__device__ __forceinline__ int xt_tag(const unsigned char* tags, int x, int y) {
  return int(tags[xt_cx(y) * XT_TW + xt_cx(x)]);
}

__device__ __forceinline__ float xt_val(const float* plane, int x, int y) {
  return plane[xt_cx(y) * XT_TW + xt_cx(x)];
}

// Nearest green sample on both sides of a directional axis (+-d within 3 px).
__device__ __forceinline__ void xt_nearest_green(const unsigned char* tags, const float* cfa,
                                                 int x, int y, int dx, int dy, int& dpos,
                                                 float& vpos, int& dneg, float& vneg) {
  dpos = 0; dneg = 0; vpos = 0.0f; vneg = 0.0f;
  for (int d = 1; d <= 3; ++d) {
    if (dpos == 0 && xt_tag(tags, x + dx * d, y + dy * d) == 1) {
      dpos = d;
      vpos = xt_val(cfa, x + dx * d, y + dy * d);
    }
    if (dneg == 0 && xt_tag(tags, x - dx * d, y - dy * d) == 1) {
      dneg = d;
      vneg = xt_val(cfa, x - dx * d, y - dy * d);
    }
  }
}

// Green at an R/B site: 4 directional linear estimates, inverse-gradient blend.
__device__ __forceinline__ float xt_green_at_color_site(const unsigned char* tags,
                                                        const float* cfa, int x, int y) {
  const int ax[4] = {1, 0, 1, 1};
  const int ay[4] = {0, 1, 1, -1};
  const float centre = xt_val(cfa, x, y);
  float sum = 0.0f, wsum = 0.0f;
  for (int a = 0; a < 4; ++a) {
    int dpos, dneg;
    float vpos, vneg;
    xt_nearest_green(tags, cfa, x, y, ax[a], ay[a], dpos, vpos, dneg, vneg);
    float est, grad;
    if (dpos > 0 && dneg > 0) {
      const float sp = float(dpos), sn = float(dneg);
      est = (sn * vpos + sp * vneg) / (sp + sn);
      grad = fabsf(vpos - vneg) / (sp + sn);
    } else if (dpos > 0) {
      est = vpos;
      grad = fabsf(vpos - centre);
    } else if (dneg > 0) {
      est = vneg;
      grad = fabsf(vneg - centre);
    } else {
      continue;  // WHY: axis has no green sample in reach (cannot happen on X-Trans)
    }
    const float g1 = 1e-5f + grad;
    const float w = 1.0f / (g1 * sqrtf(g1));  // ~inverse gradient^1.5
    sum += w * est;
    wsum += w;
  }
  return (wsum > 0.0f) ? (sum / wsum) : centre;
}

// Colour-difference reconstruction of the target plane (0 = R, 2 = B) at (x, y).
__device__ __forceinline__ float xt_chroma(const unsigned char* tags, const float* cfa,
                                           const float* green, int x, int y, float g0,
                                           int target) {
  float sum = 0.0f, wsum = 0.0f;
  for (int dy = -2; dy <= 2; ++dy) {
    for (int dx = -2; dx <= 2; ++dx) {
      if (dx == 0 && dy == 0) continue;
      const int sx = x + dx, sy = y + dy;
      if (xt_tag(tags, sx, sy) != target) continue;
      const float sp = xt_val(cfa, sx, sy);
      const float sg = xt_val(green, sx, sy);
      const float dist = sqrtf(float(dx * dx + dy * dy));
      const float dg = fabsf(sg - g0);
      const float w = 1.0f / (dist * (1e-4f + dg));
      sum += w * (sp - sg);
      wsum += w;
    }
  }
  return (wsum > 0.0f) ? (g0 + sum / wsum) : g0;
}

extern "C" __global__ void xtrans_demosaic_f4(const ushort* raw_in, float4* rgb_out,
                                              XTransPrepUniforms u) {
  const uint2 tid = uint2(threadIdx.x, threadIdx.y);
  const uint2 tgid = uint2(blockIdx.x, blockIdx.y);
  __shared__ float cfa[XT_TN];
  __shared__ float green[XT_TN];
  __shared__ unsigned char tags[XT_TN];

  const int core_x = int(tgid.x) * 16;
  const int core_y = int(tgid.y) * 16;
  const int W = int(u.out_width);
  const int H = int(u.out_height);
  const uint ltid = tid.y * 16u + tid.x;

  // Stage A: normalized CFA patch (black subtraction + white balance, no clamp of
  // the sensor range so highlight roll-off stays in FP32).
  for (uint k = ltid; k < uint(XT_TN); k += XT_TGS) {
    const int px = int(k % uint(XT_TW));
    const int py = int(k / uint(XT_TW));
    const int ox = bt_clamp(core_x - XT_HALO + px, 0, W - 1);
    const int oy = bt_clamp(core_y - XT_HALO + py, 0, H - 1);
    const uint sx = uint(ox) + u.crop_left;
    const uint sy = uint(oy) + u.crop_top;
    const uint t = uint(u.xtrans[(sy % 6u) * 6u + (sx % 6u)]);
    const float bl = (t == 0u) ? u.black.x : ((t == 1u) ? u.black.y : u.black.z);
    const float wb = (t == 0u) ? u.wb_mul.x : ((t == 1u) ? u.wb_mul.y : u.wb_mul.z);
    float v = (float(raw_in[sy * u.raw_width + sx]) - bl) / bt_max(u.white - bl, 1.0f);
    v *= wb;
    if (u.hl_enabled) v = bt_min(v, u.hl_clip);
    tags[k] = uchar(t);
    cfa[k] = bt_max(v, 0.0f);
  }
  __syncthreads();

  // Stage B: green plane on the core + 2 px halo (all sites, incl. chroma sites).
  for (uint k = ltid; k < 400u; k += XT_TGS) {
    const int px = XT_GREEN_LO + int(k % 20u);
    const int py = XT_GREEN_LO + int(k / 20u);
    const int o = py * XT_TW + px;
    green[o] = (tags[o] == uchar(1)) ? cfa[o] : xt_green_at_color_site(tags, cfa, px, py);
  }
  __syncthreads();

  // Stage C: full FP32 RGB for the 16x16 output core.
  const int px = XT_HALO + int(tid.x);
  const int py = XT_HALO + int(tid.y);
  const int gx = core_x + int(tid.x);
  const int gy = core_y + int(tid.y);
  if (gx >= W || gy >= H) return;

  const int o = py * XT_TW + px;
  const int t0 = int(tags[o]);
  const float g0 = green[o];
  const float c0 = cfa[o];
  float r = (t0 == 0) ? c0 : xt_chroma(tags, cfa, green, px, py, g0, 0);
  float g = g0;
  float b = (t0 == 2) ? c0 : xt_chroma(tags, cfa, green, px, py, g0, 2);

  // NaN/Inf guard + physically sane scene-linear range (no negative light).
  r = bt_clamp(r, 0.0f, 64.0f);
  g = bt_clamp(g, 0.0f, 64.0f);
  b = bt_clamp(b, 0.0f, 64.0f);
  const float3 rgb = float3(r, g, b);
  if (bt_any_nan(rgb) || bt_any_inf(rgb)) { r = 0.0f; g = 0.0f; b = 0.0f; }

  rgb_out[uint(gy) * u.out_width + uint(gx)] = float4(r, g, b, 1.0f);
}

// =============================================================================
// Thin extern "C" host launcher for the B5 HIP engine.
// One 16x16 workgroup per 16x16 output core over the full output extent,
// mirroring the reference dispatch geometry one for one.
// =============================================================================
#ifndef __HIP_DEVICE_COMPILE__

namespace {
constexpr uint32_t kBtHipAuxTw = 16u;
constexpr uint32_t kBtHipAuxTh = 16u;

inline dim3 bt_hip_aux_blocks() { return dim3(kBtHipAuxTw, kBtHipAuxTh, 1u); }

inline dim3 bt_hip_aux_grid(uint32_t w, uint32_t h) {
  return dim3((w + kBtHipAuxTw - 1u) / kBtHipAuxTw, (h + kBtHipAuxTh - 1u) / kBtHipAuxTh, 1u);
}
}  // namespace

extern "C" int bt_hip_launch_xtrans_demosaic_f4(const ushort* raw_in, float4* rgb_out,
                                                const XTransPrepUniforms* u, hipStream_t stream) {
  if (!u) return int(hipErrorInvalidValue);
  if (u->out_width == 0u || u->out_height == 0u) return int(hipSuccess);
  hipLaunchKernelGGL(xtrans_demosaic_f4, bt_hip_aux_grid(u->out_width, u->out_height),
                     bt_hip_aux_blocks(), 0, stream, raw_in, rgb_out, *u);
  return int(hipGetLastError());
}

#endif  // __HIP_DEVICE_COMPILE__
