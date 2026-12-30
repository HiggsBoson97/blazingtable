// =============================================================================
// Blazingtable — HIP (ROCm, gfx1103 / RDNA3 wave32) non-destructive Pro Retouch
// (6 kernels: clone, heal seed / relax / apply, PatchMatch search / apply).
//
// The 6 compute entry points of src/metal/retouch_fp32.metal, one for one,
// with the same 16x16 workgroup geometry and the same IEEE FP32 math. Every
// arithmetic step is deterministic (no atomics, no thread-order dependence,
// seed derived from the spot geometry on the host), so a .btgrade replay stays
// 0-LSB identical.
// =============================================================================

#include "pointwise_math.hip.h"

// =============================================================================
// ABI: uniform blocks consumed by these 6 kernels (host/device parity).
// =============================================================================
static_assert(sizeof(RetouchSpotGPU) == 40, "RetouchSpotGPU size mismatch");
static_assert(sizeof(RetouchUniforms) == 56, "RetouchUniforms size mismatch");
static_assert(offsetof(RetouchSpotGPU, cx) == 8 && offsetof(RetouchSpotGPU, radius_px) == 24,
              "RetouchSpotGPU layout mismatch");
static_assert(offsetof(RetouchUniforms, patch_w) == 24 && offsetof(RetouchUniforms, omega) == 48,
              "RetouchUniforms layout mismatch");

// Cosine feather: 1.0 inside the core, smooth roll to 0.0 at the perimeter.
__device__ __forceinline__ float retouch_feather_weight(float t, float feather) {
  if (t >= 1.0f) return 0.0f;
  const float f = bt_clamp(feather, 0.0f, 1.0f);
  const float edge = 1.0f - f;
  if (t <= edge) return 1.0f;
  const float s = bt_clamp((t - edge) / bt_max(f, 1e-4f), 0.0f, 1.0f);
  return 0.5f * (1.0f + cosf(3.14159265358979323846f * s));
}

// Bilinear sample with clamped edges (finite for any coordinate).
__device__ __forceinline__ float4 retouch_sample(const float4* src, uint w, uint h,
                                                 float x, float y) {
  if (w == 0u || h == 0u) return float4(0.0f, 0.0f, 0.0f, 1.0f);
  const float fx0 = bt_clamp(x, 0.0f, float(w - 1u));
  const float fy0 = bt_clamp(y, 0.0f, float(h - 1u));
  const uint x0 = uint(floor(fx0)), y0 = uint(floor(fy0));
  const uint x1 = bt_min(x0 + 1u, w - 1u), y1 = bt_min(y0 + 1u, h - 1u);
  const float fx = fx0 - float(x0), fy = fy0 - float(y0);
  const float4 p00 = src[y0 * w + x0];
  const float4 p10 = src[y0 * w + x1];
  const float4 p01 = src[y1 * w + x0];
  const float4 p11 = src[y1 * w + x1];
  const float4 top = bt_mix(p00, p10, fx);
  const float4 bot = bt_mix(p01, p11, fx);
  const float4 out = bt_mix(top, bot, fy);
  return bt_f4(bt_max(bt_xyz(out), 0.0f), 1.0f);
}

__device__ __forceinline__ uint retouch_hash_u32(uint x) {
  x += 0x9e3779b9u;
  x = (x ^ (x >> 16)) * 0x85ebca6bu;
  x = (x ^ (x >> 13)) * 0xc2b2ae35u;
  return x ^ (x >> 16);
}

__device__ __forceinline__ float retouch_rand01(uint h) {
  return float(retouch_hash_u32(h) & 0x00FFFFFFu) / 16777216.0f;
}

// =============================================================================
// 1. CLONE — cosine-feathered offset stamp in scene-linear FP32
// =============================================================================
extern "C" __global__ void retouch_clone_f4(const float4* src, float4* dst,
                                            const RetouchSpotGPU* spots, const float* mask,
                                            RetouchUniforms u) {
  const uint2 gid = uint2(blockIdx.x * blockDim.x + threadIdx.x,
                          blockIdx.y * blockDim.y + threadIdx.y);

  if (gid.x >= u.width || gid.y >= u.height) return;
  const uint idx = gid.y * u.width + gid.x;
  const float4 dp = src[idx];
  const RetouchSpotGPU sp = spots[u.spot_index];
  const float2 d = bt_make_float2(float(gid.x) + 0.5f - sp.cx, float(gid.y) + 0.5f - sp.cy);
  const float t = bt_length2(d) / bt_max(sp.radius_px, 1e-4f);
  float4 out = dp;
  if (t < 1.0f) {
    const float4 samp = retouch_sample(src, u.width, u.height,
                                       float(gid.x) + (sp.sx - sp.cx),
                                       float(gid.y) + (sp.sy - sp.cy));
    float a = bt_clamp(sp.opacity, 0.0f, 1.0f) * retouch_feather_weight(t, sp.feather);
    if (u.flags & 1u) a *= bt_clamp(mask[idx], 0.0f, 1.0f);
    out = bt_f4(bt_mix(bt_xyz(dp), bt_xyz(samp), a), dp.w);
  }
  dst[idx] = out;
}

// =============================================================================
// 2. HEAL — gradient-domain Poisson blend
// =============================================================================
// The correction field c = dst - src_sample is pinned on the patch rect ring
// (always outside the spot because the patch carries a 2 px margin) and seeded
// inside with a transfinite (Coons) interpolation of that ring, so a linear
// boundary delta starts out exact. The Jacobi passes relax c toward the harmonic
// member (Laplacian c = 0 inside, c = perimeter delta on the ring). Compositing
// src_sample + c keeps the low-frequency gradient of the untouched frame while
// the interior receives sampled texture, so the patch meets its surroundings
// with no seam ring and no NaN/Inf.
__device__ __forceinline__ float4 retouch_heal_delta(const float4* src, uint w, uint h,
                                                     float x, float y, float offx, float offy) {
  const float px = bt_clamp(x, 0.0f, float(w - 1u));
  const float py = bt_clamp(y, 0.0f, float(h - 1u));
  const float4 dp = src[uint(py) * w + uint(px)];
  const float4 sp = retouch_sample(src, w, h, px + offx, py + offy);
  return bt_f4(bt_xyz(dp) - bt_xyz(sp), 0.0f);
}

extern "C" __global__ void retouch_heal_seed_f4(const float4* src, float4* cfield,
                                                const RetouchSpotGPU* spots, RetouchUniforms u) {
  const uint2 gid = uint2(blockIdx.x * blockDim.x + threadIdx.x,
                          blockIdx.y * blockDim.y + threadIdx.y);

  if (gid.x >= u.patch_w || gid.y >= u.patch_h) return;
  const RetouchSpotGPU sp = spots[u.spot_index];
  const float offx = sp.sx - sp.cx, offy = sp.sy - sp.cy;
  const float x0 = float(u.hx), y0 = float(u.hy);
  const float x1 = float(u.hx + u.patch_w - 1u), y1 = float(u.hy + u.patch_h - 1u);
  const float x = float(u.hx + gid.x), y = float(u.hy + gid.y);
  const float fx = (u.patch_w > 1u) ? float(gid.x) / float(u.patch_w - 1u) : 0.0f;
  const float fy = (u.patch_h > 1u) ? float(gid.y) / float(u.patch_h - 1u) : 0.0f;

  const float4 c_left = retouch_heal_delta(src, u.width, u.height, x0, y, offx, offy);
  const float4 c_right = retouch_heal_delta(src, u.width, u.height, x1, y, offx, offy);
  const float4 c_top = retouch_heal_delta(src, u.width, u.height, x, y0, offx, offy);
  const float4 c_bot = retouch_heal_delta(src, u.width, u.height, x, y1, offx, offy);
  const float4 c00 = retouch_heal_delta(src, u.width, u.height, x0, y0, offx, offy);
  const float4 c10 = retouch_heal_delta(src, u.width, u.height, x1, y0, offx, offy);
  const float4 c01 = retouch_heal_delta(src, u.width, u.height, x0, y1, offx, offy);
  const float4 c11 = retouch_heal_delta(src, u.width, u.height, x1, y1, offx, offy);
  float4 seeded = bt_mix(c_left, c_right, fx) + bt_mix(c_top, c_bot, fy) -
                  bt_mix(bt_mix(c00, c10, fx), bt_mix(c01, c11, fx), fy);

  const float2 d = bt_make_float2(x + 0.5f - sp.cx, y + 0.5f - sp.cy);
  const float t = bt_length2(d) / bt_max(sp.radius_px, 1e-4f);
  const bool pinned = (t >= 1.0f) || gid.x == 0u || gid.y == 0u ||
                      gid.x + 1u == u.patch_w || gid.y + 1u == u.patch_h;
  if (pinned) {
    seeded = retouch_heal_delta(src, u.width, u.height, x, y, offx, offy);
  }
  cfield[gid.y * u.patch_w + gid.x] = seeded;
}

extern "C" __global__ void retouch_heal_relax_f4(const float4* cin, float4* cout,
                                                 RetouchUniforms u) {
  const uint2 gid = uint2(blockIdx.x * blockDim.x + threadIdx.x,
                          blockIdx.y * blockDim.y + threadIdx.y);

  if (gid.x >= u.patch_w || gid.y >= u.patch_h) return;
  const uint idx = gid.y * u.patch_w + gid.x;
  const float4 c = cin[idx];
  if (gid.x == 0u || gid.y == 0u || gid.x + 1u == u.patch_w || gid.y + 1u == u.patch_h) {
    cout[idx] = c;
    return;
  }
  const uint xl = gid.x - 1u, xr = gid.x + 1u, yu = gid.y - 1u, yd = gid.y + 1u;
  const float4 avg = 0.25f * (cin[gid.y * u.patch_w + xl] + cin[gid.y * u.patch_w + xr] +
                              cin[yu * u.patch_w + gid.x] + cin[yd * u.patch_w + gid.x]);
  const float w = bt_clamp(u.omega, 0.0f, 1.9f);
  cout[idx] = bt_mix(c, avg, w);
}

extern "C" __global__ void retouch_heal_apply_f4(const float4* src, float4* dst,
                                                 const float4* cfield, const RetouchSpotGPU* spots,
                                                 const float* mask, RetouchUniforms u) {
  const uint2 gid = uint2(blockIdx.x * blockDim.x + threadIdx.x,
                          blockIdx.y * blockDim.y + threadIdx.y);

  if (gid.x >= u.width || gid.y >= u.height) return;
  const uint idx = gid.y * u.width + gid.x;
  const float4 dp = src[idx];
  const RetouchSpotGPU sp = spots[u.spot_index];
  const float2 d = bt_make_float2(float(gid.x) + 0.5f - sp.cx, float(gid.y) + 0.5f - sp.cy);
  const float t = bt_length2(d) / bt_max(sp.radius_px, 1e-4f);
  float4 out = dp;
  const bool in_patch = gid.x >= u.hx && gid.y >= u.hy &&
                        gid.x < u.hx + u.patch_w && gid.y < u.hy + u.patch_h;
  if (t < 1.0f && in_patch) {
    const float4 samp = retouch_sample(src, u.width, u.height,
                                       float(gid.x) + (sp.sx - sp.cx),
                                       float(gid.y) + (sp.sy - sp.cy));
    const float4 c = cfield[(gid.y - u.hy) * u.patch_w + (gid.x - u.hx)];
    const float4 healed = bt_f4(bt_max(bt_xyz(samp) + bt_xyz(c), 0.0f), dp.w);
    float a = bt_clamp(sp.opacity, 0.0f, 1.0f) * retouch_feather_weight(t, sp.feather);
    if (u.flags & 1u) a *= bt_clamp(mask[idx], 0.0f, 1.0f);
    out = bt_f4(bt_mix(bt_xyz(dp), bt_xyz(healed), a), dp.w);
  }
  dst[idx] = out;
}

// =============================================================================
// 3. REMOVE — deterministic on-device FP32 PatchMatch object removal
// =============================================================================
// Each patch pixel stores (dx, dy, cost, valid) in a float4 NNF buffer. One
// search dispatch per iteration considers the previous best offset, a
// neighbour's offset (propagation) and two deterministic hash-seeded random
// offsets. A candidate is legal only when its whole comparison patch sits
// outside the spot disc and inside the frame, so no occluded pixel can ever be
// sampled back into the fill.
// The target patch pixels actually read by retouch_pm_cost() (uint() truncation,
// i.e. floor) and retouch_pm_apply_f4() (bilinear floor + 1) are indexed by
//   px = floor(clamp(bx + t, 0, w-1)),  t in [-ph, ph]
// and their centres are (px + 0.5, py + 0.5). A candidate is legal only when
// that exact integer-indexed pixel-centre rectangle stays clear of the spot
// disc, so no masked pixel can ever be sampled back into the fill.
__device__ __forceinline__ bool retouch_pm_legal(float bx, float by, float cx, float cy,
                                                 float radius_px, float ph, float wf, float hf) {
  if (bx - ph < 0.0f || by - ph < 0.0f || bx + ph > wf - 1.0f || by + ph > hf - 1.0f) {
    return false;
  }
  const float min_px = floorf(bt_clamp(bx - ph, 0.0f, wf - 1.0f));
  const float max_px = bt_min(floorf(bt_clamp(bx + ph, 0.0f, wf - 1.0f)) + 1.0f, wf - 1.0f);
  const float min_py = floorf(bt_clamp(by - ph, 0.0f, hf - 1.0f));
  const float max_py = bt_min(floorf(bt_clamp(by + ph, 0.0f, hf - 1.0f)) + 1.0f, hf - 1.0f);
  const float nx = bt_clamp(cx, min_px + 0.5f, bt_max(max_px, min_px) + 0.5f);
  const float ny = bt_clamp(cy, min_py + 0.5f, bt_max(max_py, min_py) + 0.5f);
  const float dx = nx - cx, dy = ny - cy;
  return (dx * dx + dy * dy) >= radius_px * radius_px;
}

__device__ __forceinline__ float retouch_pm_cost(const float4* src, uint w, uint h,
                                                 float ax, float ay, float dx, float dy,
                                                 int ph, float cx, float cy, float radius_px) {
  float cost = 0.0f;
  float used = 0.0f;
  for (int ty = -ph; ty <= ph; ++ty) {
    for (int tx = -ph; tx <= ph; ++tx) {
      // WHY: a reference tap inside the spot disc is the object being removed, not
      // WHY: texture: score only the known surroundings, never the masked interior.
      const float rx = ax + float(tx) + 0.5f - cx;
      const float ry = ay + float(ty) + 0.5f - cy;
      if (rx * rx + ry * ry < radius_px * radius_px) continue;
      const float sx = bt_clamp(ax + float(tx), 0.0f, float(w - 1u));
      const float sy = bt_clamp(ay + float(ty), 0.0f, float(h - 1u));
      const float txp = bt_clamp(ax + float(tx) + dx, 0.0f, float(w - 1u));
      const float typ = bt_clamp(ay + float(ty) + dy, 0.0f, float(h - 1u));
      const float4 a = src[uint(sy) * w + uint(sx)];
      const float4 b = src[uint(typ) * w + uint(txp)];
      const float3 diff = bt_xyz(a) - bt_xyz(b);
      cost += diff.x * diff.x + diff.y * diff.y + diff.z * diff.z;
      used += 1.0f;
    }
  }
  return cost / bt_max(used, 1.0f);
}

extern "C" __global__ void retouch_pm_search_f4(const float4* src, const float4* nnf_in,
                                                float4* nnf_out, const RetouchSpotGPU* spots,
                                                RetouchUniforms u) {
  const uint2 gid = uint2(blockIdx.x * blockDim.x + threadIdx.x,
                          blockIdx.y * blockDim.y + threadIdx.y);

  if (gid.x >= u.patch_w || gid.y >= u.patch_h) return;
  const uint idx = gid.y * u.patch_w + gid.x;
  const RetouchSpotGPU sp = spots[u.spot_index];
  const float wf = float(u.width), hf = float(u.height);
  const float ax = float(u.hx + gid.x), ay = float(u.hy + gid.y);
  const float phf = float(u.patch_half);
  const int ph = int(u.patch_half);
  const bool first_pass = (u.flags & 2u) != 0u;
  const bool even = (u.iters & 1u) == 0u;

  float best_dx = 0.0f, best_dy = 0.0f;
  float best_cost = 1e30f;
  bool found = false;

  // Candidate 0: the previous best at this pixel.
  if (!first_pass) {
    const float4 prev = nnf_in[idx];
    if (prev.w > 0.5f && retouch_pm_legal(ax + prev.x, ay + prev.y, sp.cx, sp.cy,
                                          sp.radius_px, phf, wf, hf)) {
      best_dx = prev.x; best_dy = prev.y;
      best_cost = retouch_pm_cost(src, u.width, u.height, ax, ay, prev.x, prev.y, ph, sp.cx,
                                  sp.cy, sp.radius_px);
      found = true;
    }
    // Candidate 1: propagation from a neighbouring pixel (alternating axis).
    float pdx = 0.0f, pdy = 0.0f;
    bool has_prop = false;
    if (even && gid.x + 1u < u.patch_w) {
      const float4 nb = nnf_in[gid.y * u.patch_w + gid.x + 1u];
      if (nb.w > 0.5f) { pdx = nb.x - 1.0f; pdy = nb.y; has_prop = true; }
    } else if (!even && gid.y + 1u < u.patch_h) {
      const float4 nb = nnf_in[(gid.y + 1u) * u.patch_w + gid.x];
      if (nb.w > 0.5f) { pdx = nb.x; pdy = nb.y - 1.0f; has_prop = true; }
    }
    if (has_prop && (pdx != 0.0f || pdy != 0.0f) &&
        retouch_pm_legal(ax + pdx, ay + pdy, sp.cx, sp.cy, sp.radius_px, phf, wf, hf)) {
      const float c = retouch_pm_cost(src, u.width, u.height, ax, ay, pdx, pdy, ph, sp.cx, sp.cy,
                                      sp.radius_px);
      if (!found || c < best_cost) { best_cost = c; best_dx = pdx; best_dy = pdy; found = true; }
    }
  }

  // Candidates 2 + 3: deterministic hash-seeded random offsets (seed = geometry hash).
  const uint base = retouch_hash_u32(u.seed ^ (uint(gid.x) * 73856093u) ^
                                     (uint(gid.y) * 19349663u) ^ (u.iters * 83492791u));
  const float reach = bt_max(4.0f, sp.radius_px * 3.0f);
  for (uint k = 0u; k < 2u; ++k) {
    const float r1 = retouch_rand01(base + k * 2654435761u);
    const float r2 = retouch_rand01(base + k * 40503u + 0x9e3779b9u);
    const float rx = bt_clamp(ax + (r1 * 2.0f - 1.0f) * reach, phf, wf - 1.0f - phf);
    const float ry = bt_clamp(ay + (r2 * 2.0f - 1.0f) * reach, phf, hf - 1.0f - phf);
    const float cdx = rx - ax, cdy = ry - ay;
    if ((cdx == 0.0f && cdy == 0.0f) ||
        !retouch_pm_legal(rx, ry, sp.cx, sp.cy, sp.radius_px, phf, wf, hf)) {
      continue;
    }
    const float c = retouch_pm_cost(src, u.width, u.height, ax, ay, cdx, cdy, ph, sp.cx, sp.cy,
                                    sp.radius_px);
    if (!found || c < best_cost) { best_cost = c; best_dx = cdx; best_dy = cdy; found = true; }
  }

  nnf_out[idx] = found ? float4(best_dx, best_dy, best_cost, 1.0f)
                       : float4(0.0f, 0.0f, 1e30f, 0.0f);
}

extern "C" __global__ void retouch_pm_apply_f4(const float4* src, float4* dst,
                                               const float4* nnf, const RetouchSpotGPU* spots,
                                               const float* mask, RetouchUniforms u) {
  const uint2 gid = uint2(blockIdx.x * blockDim.x + threadIdx.x,
                          blockIdx.y * blockDim.y + threadIdx.y);

  if (gid.x >= u.width || gid.y >= u.height) return;
  const uint idx = gid.y * u.width + gid.x;
  const float4 dp = src[idx];
  const RetouchSpotGPU sp = spots[u.spot_index];
  const float2 d = bt_make_float2(float(gid.x) + 0.5f - sp.cx, float(gid.y) + 0.5f - sp.cy);
  const float t = bt_length2(d) / bt_max(sp.radius_px, 1e-4f);
  float4 out = dp;
  const bool in_patch = gid.x >= u.hx && gid.y >= u.hy &&
                        gid.x < u.hx + u.patch_w && gid.y < u.hy + u.patch_h;
  if (t < 1.0f && in_patch) {
    // WHY: confidence-weighted discard vote over the 3x3 patch neighbourhood —
    // WHY: every neighbour's match votes a source pixel for this location.
    float4 acc = bt_splat4(0.0f);
    float wsum = 0.0f;
    const int gx = int(gid.x - u.hx), gy = int(gid.y - u.hy);
    for (int oy = -1; oy <= 1; ++oy) {
      for (int ox = -1; ox <= 1; ++ox) {
        const int qx = gx + ox, qy = gy + oy;
        if (qx < 0 || qy < 0 || qx >= int(u.patch_w) || qy >= int(u.patch_h)) continue;
        const float4 n = nnf[uint(qy) * u.patch_w + uint(qx)];
        if (n.w < 0.5f) continue;
        const float4 s = retouch_sample(src, u.width, u.height,
                                        float(gid.x) + n.x, float(gid.y) + n.y);
        const float wgt = 1.0f / (1.0f + bt_max(n.z, 0.0f));
        acc += bt_f4(bt_xyz(s) * wgt, 0.0f);
        wsum += wgt;
      }
    }
    if (wsum > 0.0f) {
      const float4 vote = bt_f4(bt_xyz(acc) / wsum, dp.w);
      float a = bt_clamp(sp.opacity, 0.0f, 1.0f) * retouch_feather_weight(t, sp.feather);
      if (u.flags & 1u) a *= bt_clamp(mask[idx], 0.0f, 1.0f);
      out = bt_f4(bt_mix(bt_xyz(dp), bt_xyz(vote), a), dp.w);
    }
  }
  dst[idx] = out;
}

// =============================================================================
// Thin extern "C" host launchers for the B5 HIP engine.
// Grid/block decisions mirror the reference dispatch one for one: 16x16
// workgroups over the working extent for clone/apply and over the patch rect
// extent for the heal seed / relax / PatchMatch search scratch passes.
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

extern "C" int bt_hip_launch_retouch_clone_f4(
    const float4* src, float4* dst, const RetouchSpotGPU* spots, const float* mask,
    const RetouchUniforms* u, hipStream_t stream) {
  if (!u) return int(hipErrorInvalidValue);
  BT_HIP_AUX_EMPTY_EXTENT(u->width, u->height);
  hipLaunchKernelGGL(retouch_clone_f4, bt_hip_aux_grid(u->width, u->height),
                     bt_hip_aux_blocks(), 0, stream, src, dst, spots, mask, *u);
  return int(hipGetLastError());
}

extern "C" int bt_hip_launch_retouch_heal_seed_f4(
    const float4* src, float4* cfield, const RetouchSpotGPU* spots, const RetouchUniforms* u,
    hipStream_t stream) {
  if (!u) return int(hipErrorInvalidValue);
  BT_HIP_AUX_EMPTY_EXTENT(u->patch_w, u->patch_h);
  hipLaunchKernelGGL(retouch_heal_seed_f4, bt_hip_aux_grid(u->patch_w, u->patch_h),
                     bt_hip_aux_blocks(), 0, stream, src, cfield, spots, *u);
  return int(hipGetLastError());
}

extern "C" int bt_hip_launch_retouch_heal_relax_f4(
    const float4* cin, float4* cout, const RetouchUniforms* u, hipStream_t stream) {
  if (!u) return int(hipErrorInvalidValue);
  BT_HIP_AUX_EMPTY_EXTENT(u->patch_w, u->patch_h);
  hipLaunchKernelGGL(retouch_heal_relax_f4, bt_hip_aux_grid(u->patch_w, u->patch_h),
                     bt_hip_aux_blocks(), 0, stream, cin, cout, *u);
  return int(hipGetLastError());
}

extern "C" int bt_hip_launch_retouch_heal_apply_f4(
    const float4* src, float4* dst, const float4* cfield, const RetouchSpotGPU* spots,
    const float* mask, const RetouchUniforms* u, hipStream_t stream) {
  if (!u) return int(hipErrorInvalidValue);
  BT_HIP_AUX_EMPTY_EXTENT(u->width, u->height);
  hipLaunchKernelGGL(retouch_heal_apply_f4, bt_hip_aux_grid(u->width, u->height),
                     bt_hip_aux_blocks(), 0, stream, src, dst, cfield, spots, mask, *u);
  return int(hipGetLastError());
}

extern "C" int bt_hip_launch_retouch_pm_search_f4(
    const float4* src, const float4* nnf_in, float4* nnf_out, const RetouchSpotGPU* spots,
    const RetouchUniforms* u, hipStream_t stream) {
  if (!u) return int(hipErrorInvalidValue);
  BT_HIP_AUX_EMPTY_EXTENT(u->patch_w, u->patch_h);
  hipLaunchKernelGGL(retouch_pm_search_f4, bt_hip_aux_grid(u->patch_w, u->patch_h),
                     bt_hip_aux_blocks(), 0, stream, src, nnf_in, nnf_out, spots, *u);
  return int(hipGetLastError());
}

extern "C" int bt_hip_launch_retouch_pm_apply_f4(
    const float4* src, float4* dst, const float4* nnf, const RetouchSpotGPU* spots,
    const float* mask, const RetouchUniforms* u, hipStream_t stream) {
  if (!u) return int(hipErrorInvalidValue);
  BT_HIP_AUX_EMPTY_EXTENT(u->width, u->height);
  hipLaunchKernelGGL(retouch_pm_apply_f4, bt_hip_aux_grid(u->width, u->height),
                     bt_hip_aux_blocks(), 0, stream, src, dst, nnf, spots, mask, *u);
  return int(hipGetLastError());
}

#endif  // __HIP_DEVICE_COMPILE__
