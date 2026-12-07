#include <metal_stdlib>
using namespace metal;

// =============================================================================
// Blazingtable — Native Fujifilm X-Trans (6x6 CFA) demosaic, pure FP32 Metal 4.
//
// Runs entirely on the GPU inside the same zero-copy unified-memory pipeline as
// the Bayer RCD kernel: the 16-bit CFA plane uploaded by raw_loader stays in
// MTLResourceStorageModeShared / Private and is never touched by the CPU.
//
// Algorithm (edge-aware, chroma via colour-difference):
//   1. Normalize + black-subtract + white-balance each CFA sample on the fly.
//   2. Interpolate the green plane with 4-direction (±H, ±V, ±D1, ±D2) linear
//      estimates weighted by the inverse of the directional green gradient,
//      which resolves X-Trans' 1/2-pixel green sampling gaps.
//   3. Reconstruct R/B by interpolating (colour - green) differences with
//      inverse distance * inverse local green-difference weighting, so chroma
//      never bleeds across edges.
// The kernel is tiled (24x24 threadgroup patch -> 16x16 output core, 2 px halo)
// so threadgroup SRAM stays ~5 KB and 60+ MP sensors are dispatched in a single
// pass with no host round-trips.
// =============================================================================

// Mirrors `XTransPrepUniformsGPU` in src/metal/metal_engine.mm (byte-identical).
struct XTransPrepUniforms {
  uint raw_width;
  uint raw_height;
  uint crop_left;
  uint crop_top;
  uint out_width;
  uint out_height;
  uint hl_enabled;
  uint _pad0;
  float4 black;      // per channel: x=R, y=G, z=B
  float4 wb_mul;     // per channel: x=R, y=G, z=B
  float white;
  float hl_clip;
  float rcd_inv_scale;  // unused here, kept for parity of the shared uniform layout
  float _pad1;
  uchar xtrans[36];  // 6x6 CFA tags: 0 = R, 1 = G, 2 = B
  uchar _pad2[12];
};

#define XT_TW 24                 // threadgroup patch width (16 core + 2*4 halo)
#define XT_TN (XT_TW * XT_TW)    // 576
#define XT_TGS 256u              // 16x16 threads
#define XT_HALO 4                // patch pixels before the first core pixel
#define XT_GREEN_LO 2            // green plane is computed on [2 .. 21]
#define XT_GREEN_HI 21

static inline int xt_cx(int x) { return clamp(x, 0, XT_TW - 1); }

static inline int xt_tag(threadgroup const uchar* tags, int x, int y) {
  return int(tags[xt_cx(y) * XT_TW + xt_cx(x)]);
}

static inline float xt_val(threadgroup const float* plane, int x, int y) {
  return plane[xt_cx(y) * XT_TW + xt_cx(x)];
}

// Nearest green sample on both sides of a directional axis (±d within 3 px).
static inline void xt_nearest_green(threadgroup const uchar* tags,
                                    threadgroup const float* cfa,
                                    int x, int y, int dx, int dy,
                                    thread int& dpos, thread float& vpos,
                                    thread int& dneg, thread float& vneg) {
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
static inline float xt_green_at_color_site(threadgroup const uchar* tags,
                                           threadgroup const float* cfa,
                                           int x, int y) {
  constexpr int ax[4] = {1, 0, 1, 1};
  constexpr int ay[4] = {0, 1, 1, -1};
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
      grad = fabs(vpos - vneg) / (sp + sn);
    } else if (dpos > 0) {
      est = vpos;
      grad = fabs(vpos - centre);
    } else if (dneg > 0) {
      est = vneg;
      grad = fabs(vneg - centre);
    } else {
      continue;  // axis has no green sample in reach (cannot happen on X-Trans)
    }
    const float g1 = 1e-5f + grad;
    const float w = 1.0f / (g1 * sqrt(g1));  // ~inverse gradient^1.5
    sum += w * est;
    wsum += w;
  }
  return (wsum > 0.0f) ? (sum / wsum) : centre;
}

// Colour-difference reconstruction of `target` (0 = R, 2 = B) at (x, y).
static inline float xt_chroma(threadgroup const uchar* tags,
                              threadgroup const float* cfa,
                              threadgroup const float* green,
                              int x, int y, float g0, int target) {
  float sum = 0.0f, wsum = 0.0f;
  for (int dy = -2; dy <= 2; ++dy) {
    for (int dx = -2; dx <= 2; ++dx) {
      if (dx == 0 && dy == 0) continue;
      const int sx = x + dx, sy = y + dy;
      if (xt_tag(tags, sx, sy) != target) continue;
      const float sp = xt_val(cfa, sx, sy);
      const float sg = xt_val(green, sx, sy);
      const float dist = sqrt(float(dx * dx + dy * dy));
      const float dg = fabs(sg - g0);
      const float w = 1.0f / (dist * (1e-4f + dg));
      sum += w * (sp - sg);
      wsum += w;
    }
  }
  return (wsum > 0.0f) ? (g0 + sum / wsum) : g0;
}

kernel void xtrans_demosaic_f4(device const ushort* raw_in [[buffer(0)]],
                               device float4* rgb_out [[buffer(1)]],
                               constant XTransPrepUniforms& u [[buffer(2)]],
                               uint2 tid [[thread_position_in_threadgroup]],
                               uint2 tgid [[threadgroup_position_in_grid]]) {
  threadgroup float cfa[XT_TN];
  threadgroup float green[XT_TN];
  threadgroup uchar tags[XT_TN];

  const int core_x = int(tgid.x) * 16;
  const int core_y = int(tgid.y) * 16;
  const int W = int(u.out_width);
  const int H = int(u.out_height);
  const uint ltid = tid.y * 16u + tid.x;

  // Stage A: normalized CFA patch (black subtraction + white balance, no clamp
  // of the sensor range so highlight roll-off stays in FP32).
  for (uint k = ltid; k < uint(XT_TN); k += XT_TGS) {
    const int px = int(k % uint(XT_TW));
    const int py = int(k / uint(XT_TW));
    const int ox = clamp(core_x - XT_HALO + px, 0, W - 1);
    const int oy = clamp(core_y - XT_HALO + py, 0, H - 1);
    const uint sx = uint(ox) + u.crop_left;
    const uint sy = uint(oy) + u.crop_top;
    const uint t = uint(u.xtrans[(sy % 6u) * 6u + (sx % 6u)]);
    const float bl = (t == 0u) ? u.black.x : ((t == 1u) ? u.black.y : u.black.z);
    const float wb = (t == 0u) ? u.wb_mul.x : ((t == 1u) ? u.wb_mul.y : u.wb_mul.z);
    float v = (float(raw_in[sy * u.raw_width + sx]) - bl) / max(u.white - bl, 1.0f);
    v *= wb;
    if (u.hl_enabled) v = min(v, u.hl_clip);
    tags[k] = uchar(t);
    cfa[k] = max(v, 0.0f);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Stage B: green plane on the core + 2 px halo (all sites, incl. chroma sites).
  for (uint k = ltid; k < 400u; k += XT_TGS) {
    const int px = XT_GREEN_LO + int(k % 20u);
    const int py = XT_GREEN_LO + int(k / 20u);
    const int o = py * XT_TW + px;
    green[o] = (tags[o] == uchar(1)) ? cfa[o] : xt_green_at_color_site(tags, cfa, px, py);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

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
  r = clamp(r, 0.0f, 64.0f);
  g = clamp(g, 0.0f, 64.0f);
  b = clamp(b, 0.0f, 64.0f);
  const float bad = float(isnan(r) | isinf(r) | isnan(g) | isinf(g) | isnan(b) | isinf(b));
  if (bad > 0.0f) { r = 0.0f; g = 0.0f; b = 0.0f; }

  rgb_out[uint(gy) * u.out_width + uint(gx)] = float4(r, g, b, 1.0f);
}
