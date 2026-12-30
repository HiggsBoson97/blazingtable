// =============================================================================
// Blazingtable — HIP (ROCm, gfx1103 / RDNA3 wave32) pure FP32 live pro scopes
// and ICC soft-proofing kernels.
//
// The 6 kernel entry points of src/metal/scopes_fp32.metal, one for one, with
// the same block geometry and the same IEEE FP32 math: density clear, per-pixel
// scope scatter + strided metrics, density -> RGBA scope image, and the ICC
// soft-proof colorout (LUT + out-of-gamut warning) blit/pack16/pack8 outputs.
// texture3d<float, access::sample> becomes a flat const float4* LUT buffer read
// through bt_trilerp_clamp4_rgba(), Metal atomics become atomicAdd / atomicMin /
// atomicMax, and texture2d<float, access::write> becomes a flat float4* buffer.
// =============================================================================

#include "pointwise_math.hip.h"

// ABI: pro-scope / soft-proof / colorout uniform locks, host-verified above.
static_assert(sizeof(ProScopeClearUniforms) == 16, "ProScopeClearUniforms size mismatch");
static_assert(sizeof(ProScopesUniforms) == 32, "ProScopesUniforms size mismatch");
static_assert(sizeof(ProScopeRenderUniforms) == 16, "ProScopeRenderUniforms size mismatch");
static_assert(sizeof(SoftProofUniforms) == 32, "SoftProofUniforms size mismatch");
static_assert(offsetof(ColorOutUniforms, row0) == 16 &&
              offsetof(ColorOutUniforms, ix2) == 144 &&
              sizeof(ColorOutUniforms) == 160,
              "ColorOutUniforms layout mismatch");

/// --- flat-buffer replacement for texture3d<float, access::sample> ------------
/// Clamp-to-edge 3D linear filtering: Metal places texel centres at
/// (i + 0.5) / dim, so the fractional coordinate is (uv * dim - 0.5) per axis.
/// A .cube / ICC 3D LUT is stored R fastest (x), G middle (y), B slowest (z),
/// i.e. index = x + y * dim + z * dim * dim, the exact order Metal's 3D texture
/// replaceRegion lays down.
static __device__ inline float4 bt_trilerp_clamp4_rgba(const float4* lut, uint lut_dim, float3 uvw) {
  if (lut_dim == 0u) return float4(0.0f, 0.0f, 0.0f, 0.0f);
  const float sx = uvw.x * float(lut_dim) - 0.5f;
  const float sy = uvw.y * float(lut_dim) - 0.5f;
  const float sz = uvw.z * float(lut_dim) - 0.5f;
  const int x0 = int(floor(sx));
  const int y0 = int(floor(sy));
  const int z0 = int(floor(sz));
  const float fx = sx - float(x0);
  const float fy = sy - float(y0);
  const float fz = sz - float(z0);
  const int last = int(lut_dim) - 1;
  const int xa = bt_clamp(x0, 0, last), xb = bt_clamp(x0 + 1, 0, last);
  const int ya = bt_clamp(y0, 0, last), yb = bt_clamp(y0 + 1, 0, last);
  const int za = bt_clamp(z0, 0, last), zb = bt_clamp(z0 + 1, 0, last);
  const uint d = lut_dim;
  const uint d2 = d * d;
  const uint oa = uint(ya) * d + uint(za) * d2;
  const uint ob = uint(yb) * d + uint(za) * d2;
  const uint oc = uint(ya) * d + uint(zb) * d2;
  const uint od = uint(yb) * d + uint(zb) * d2;
  const float4 v_a0 = bt_mix(lut[oa + uint(xa)], lut[oa + uint(xb)], fx);
  const float4 v_b0 = bt_mix(lut[ob + uint(xa)], lut[ob + uint(xb)], fx);
  const float4 v_a1 = bt_mix(lut[oc + uint(xa)], lut[oc + uint(xb)], fx);
  const float4 v_b1 = bt_mix(lut[od + uint(xa)], lut[od + uint(xb)], fx);
  return bt_mix(bt_mix(v_a0, v_b0, fy), bt_mix(v_a1, v_b1, fy), fz);
}

static __device__ inline float3 bt_trilerp_clamp4(const float4* lut, uint lut_dim, float3 uvw) {
  const float4 v = bt_trilerp_clamp4_rgba(lut, lut_dim, uvw);
  return float3(v.x, v.y, v.z);
}

// -----------------------------------------------------------------------------
// Shared scope color math
// -----------------------------------------------------------------------------
static __device__ inline float2 pro_rgb_to_cbcr(float3 s) {
  const float y = 0.2126f * s.x + 0.7152f * s.y + 0.0722f * s.z;
  return float2((s.z - y) / 1.8556f, (s.x - y) / 1.5748f);
}

static __device__ inline float3 pro_hue_color(float hue_deg) {
  const float h = fmodf(fmodf(hue_deg, 360.0f) + 360.0f, 360.0f) / 60.0f;
  const float kx = bt_clamp(bt_abs(fmodf(h + 0.0f, 6.0f) - 3.0f) - 1.0f, 0.0f, 1.0f);
  const float ky = bt_clamp(bt_abs(fmodf(h + 4.0f, 6.0f) - 3.0f) - 1.0f, 0.0f, 1.0f);
  const float kz = bt_clamp(bt_abs(fmodf(h + 2.0f, 6.0f) - 3.0f) - 1.0f, 0.0f, 1.0f);
  return bt_mix(bt_splat3(0.92f), float3(kx, ky, kz), 0.86f);
}

// -----------------------------------------------------------------------------
// 1. Density buffer clear (vs 256x256, wf 256x128, parade 384x128)
// -----------------------------------------------------------------------------
extern "C" __global__ void clear_pro_scopes_f4(unsigned int* vs, unsigned int* wf,
                                               unsigned int* pd, ProScopeClearUniforms u) {
  const uint2 gid = uint2(blockIdx.x * blockDim.x + threadIdx.x, blockIdx.y * blockDim.y + threadIdx.y);
  if (gid.y != 0u) return;
  const uint i = gid.x;
  if (i < u.vs_n) vs[i] = 0u;
  if (i < u.wf_n) wf[i] = 0u;
  if (i < u.pd_n) pd[i] = 0u;
}

// -----------------------------------------------------------------------------
// 2. Per-pixel scope scatter + lightweight atomic scope metrics
//
//    metrics[0] samples        metrics[1] skin-line samples (+-5deg of 123deg)
//    metrics[2] hue sum x 10   metrics[3] chroma sum x 1000
//    metrics[4] out-of-gamut   metrics[5] gamut total (sampled)
//    metrics[6] luma min q16   metrics[7] luma max q16
//    metrics[8] export OOG     metrics[9] export total   (softproof kernels)
// -----------------------------------------------------------------------------
extern "C" __global__ void compute_pro_scopes_f4(const float4* src, unsigned int* vs,
                                                 unsigned int* wf, unsigned int* pd,
                                                 unsigned int* metrics, ColorOutUniforms cou,
                                                 ProScopesUniforms pu, const float4* gamut_lut,
                                                 uint gamut_lut_dim) {
  const uint2 gid = uint2(blockIdx.x * blockDim.x + threadIdx.x, blockIdx.y * blockDim.y + threadIdx.y);
  if (gid.x >= cou.width || gid.y >= cou.height) return;
  const uint idx = gid.y * cou.width + gid.x;
  const float3 lin = bt_xyz(src[idx]);
  if (bt_any_nan(lin) || bt_any_inf(lin)) return;
  const float3 s = bt_clamp(pw_colorout_oetf(lin,
                                             bt_xyz(cou.row0), bt_xyz(cou.row1), bt_xyz(cou.row2),
                                             bt_xyz(cou.ox0), bt_xyz(cou.ox1), bt_xyz(cou.ox2),
                                             bt_xyz(cou.ix0), bt_xyz(cou.ix1), bt_xyz(cou.ix2),
                                             cou.transfer_mode), 0.0f, 1.0f);
  const float2 cbcr = pro_rgb_to_cbcr(s);
  const float luma = bt_clamp(0.2126f * s.x + 0.7152f * s.y + 0.0722f * s.z, 0.0f, 1.0f);

  // Vectorscope scatter (256x256, Cb horizontal, Cr vertical-up).
  {
    const int vx = bt_clamp(int(floor(cbcr.x * 255.0f + 128.0f)), 0, 255);
    const int vy = bt_clamp(int(floor(128.0f - cbcr.y * 255.0f)), 0, 255);
    atomicAdd(&vs[uint(vy) * 256u + uint(vx)], 1u);
  }
  // Luma waveform scatter (256 columns x 128 rows, 0 IRE at the bottom).
  {
    const float u = (float(gid.x) + 0.5f) / float(cou.width);
    const uint wx = bt_min(255u, uint(u * 256.0f));
    const uint row = uint(bt_clamp((1.0f - luma) * 127.0f + 0.5f, 0.0f, 127.0f));
    atomicAdd(&wf[row * 256u + wx], 1u);
  }
  // RGB parade scatter (3 x 128-wide lanes, 128 rows each).
  {
    const float u = (float(gid.x) + 0.5f) / float(cou.width);
    const uint px = bt_min(127u, uint(u * 128.0f));
    const uint rr = uint(bt_clamp((1.0f - s.x) * 127.0f + 0.5f, 0.0f, 127.0f));
    const uint rg = uint(bt_clamp((1.0f - s.y) * 127.0f + 0.5f, 0.0f, 127.0f));
    const uint rb = uint(bt_clamp((1.0f - s.z) * 127.0f + 0.5f, 0.0f, 127.0f));
    atomicAdd(&pd[rr * 384u + px], 1u);
    atomicAdd(&pd[rg * 384u + 128u + px], 1u);
    atomicAdd(&pd[rb * 384u + 256u + px], 1u);
  }

  // Deterministic strided sample for scalar metrics (never a full-frame readback).
  if (((gid.x + gid.y * 3u) & pu.sample_mask) == 0u) {
    float hue = atan2(cbcr.y, cbcr.x) * 57.2957795131f;
    if (hue < 0.0f) hue += 360.0f;
    const float chroma = bt_length2(cbcr);
    atomicAdd(&metrics[0], 1u);
    float dh = bt_abs(hue - 123.0f);
    if (dh > 180.0f) dh = 360.0f - dh;
    if (dh <= 5.0f && chroma >= 0.02f) atomicAdd(&metrics[1], 1u);
    atomicAdd(&metrics[2], uint(hue * 10.0f + 0.5f));
    atomicAdd(&metrics[3], uint(chroma * 1000.0f + 0.5f));
    const uint lq = uint(luma * 65535.0f + 0.5f);
    atomicMin(&metrics[6], lq);
    atomicMax(&metrics[7], lq);
    if ((pu.flags & 4u) != 0u) {
      const float3 c = bt_clamp(lin, 0.0f, 1.0f);
      const float3 coord = c * pu.lut_scale + bt_splat3(pu.lut_offset);
      const float4 l = bt_trilerp_clamp4_rgba(gamut_lut, gamut_lut_dim, coord);
      atomicAdd(&metrics[5], 1u);
      if (l.w > pu.gamut_threshold) atomicAdd(&metrics[4], 1u);
    }
  }
}

// -----------------------------------------------------------------------------
// 3. GPU scope texture render: density -> RGBA8 scope image with graticules
//    The Metal texture2d<float, access::write> becomes the flat float4* dst.
// -----------------------------------------------------------------------------
extern "C" __global__ void render_pro_scopes_tex_f4(float4* dst, const unsigned int* density,
                                                    uint dst_w, uint dst_h,
                                                    ProScopeRenderUniforms ru) {
  const uint2 gid = uint2(blockIdx.x * blockDim.x + threadIdx.x, blockIdx.y * blockDim.y + threadIdx.y);
  if (gid.x >= ru.out_w || gid.y >= ru.out_h) return;
  const float gain = bt_max(ru.gain, 1e-4f);
  const float3 bg = float3(0.030f, 0.034f, 0.042f);
  const float3 grate = float3(0.42f, 0.46f, 0.52f);
  float3 col = bg;

  if (ru.kind == 0u) {
    // ---- Vectorscope (256x256) ----
    const float cb = (float(gid.x) - 127.5f) / 255.0f;
    const float cr = (127.5f - float(gid.y)) / 255.0f;
    const uint d = density[gid.y * 256u + gid.x];
    if (d > 0u) {
      float hue = atan2(cr, cb) * 57.2957795131f;
      if (hue < 0.0f) hue += 360.0f;
      const float a = bt_clamp(1.0f - exp(-float(d) * gain), 0.0f, 1.0f);
      col = bt_mix(col, pro_hue_color(hue), a);
    }
    // Circular outer graticule + quarter ring.
    const float rad = bt_length2(float2(cb, cr));
    const float ring = bt_clamp(1.0f - bt_abs(rad - 0.4975f) / 0.006f, 0.0f, 1.0f);
    const float ring_q = bt_clamp(1.0f - bt_abs(rad - 0.2487f) / 0.0045f, 0.0f, 1.0f);
    col = bt_mix(col, grate, 0.55f * bt_max(ring, 0.5f * ring_q));
    // Axes crosshair.
    const float ax = bt_clamp(1.0f - bt_abs(cb) / 0.0045f, 0.0f, 1.0f);
    const float ay = bt_clamp(1.0f - bt_abs(cr) / 0.0045f, 0.0f, 1.0f);
    col = bt_mix(col, grate, 0.30f * bt_max(ax, ay));
    // 75% color-bar targets (Rec.709 CbCr coordinates) in their own hue.
    const float2 tg[6] = {
        float2(-0.0859f, 0.3753f), float2(0.2865f, 0.3408f), float2(0.3750f, -0.0344f),
        float2(0.0859f, -0.3750f), float2(-0.2891f, -0.3407f), float2(-0.3750f, 0.0344f)};
    const float hu[6] = {0.0f, 300.0f, 240.0f, 180.0f, 120.0f, 60.0f};
    for (uint ti = 0u; ti < 6u; ++ti) {
      if (bt_abs(cb - tg[ti].x) < 0.017f && bt_abs(cr - tg[ti].y) < 0.017f) {
        col = bt_mix(col, pro_hue_color(hu[ti]) * 1.05f, 0.92f);
      }
    }
    // Crisp I-line skin-tone indicator at 123 degrees.
    const float2 iv = float2(cos(123.0f * 0.0174532925f), sin(123.0f * 0.0174532925f));
    const float along = cb * iv.x + cr * iv.y;
    const float perp = bt_abs(cb * iv.y - cr * iv.x);
    if (perp < 0.0060f && along > 0.0f && along < 0.455f) {
      const float t = bt_clamp(1.0f - perp / 0.0060f, 0.0f, 1.0f);
      col = bt_mix(col, float3(1.0f, 0.72f, 0.48f), 0.30f + 0.62f * t);
    }
  } else if (ru.kind == 1u) {
    // ---- Luma waveform (256x128) with 0/25/50/75/100 IRE graticule ----
    const float ire = 100.0f * (1.0f - float(gid.y) / float(bt_max(ru.out_h - 1u, 1u)));
    const uint d = density[gid.y * 256u + gid.x];
    if (d > 0u) {
      const float a = bt_clamp(1.0f - exp(-float(d) * gain), 0.0f, 1.0f);
      col = bt_mix(col, float3(0.24f, 0.94f, 0.62f), a);
    }
    const float levels[5] = {0.0f, 25.0f, 50.0f, 75.0f, 100.0f};
    for (uint li = 0u; li < 5u; ++li) {
      if (bt_abs(ire - levels[li]) <= 0.55f) col = bt_mix(col, grate, 0.40f);
    }
  } else {
    // ---- RGB parade (384x128): R | G | B lanes with IRE graticules ----
    const uint lane = gid.x / 128u;
    const uint px = gid.x - lane * 128u;
    const float ire = 100.0f * (1.0f - float(gid.y) / float(bt_max(ru.out_h - 1u, 1u)));
    const uint d = density[gid.y * 384u + gid.x];
    if (d > 0u) {
      const float a = bt_clamp(1.0f - exp(-float(d) * gain), 0.0f, 1.0f);
      const float3 c = (lane == 0u) ? float3(1.0f, 0.28f, 0.24f)
                       : (lane == 1u) ? float3(0.28f, 0.98f, 0.40f)
                                      : float3(0.32f, 0.48f, 1.0f);
      col = bt_mix(col, c, a);
    }
    const float levels[5] = {0.0f, 25.0f, 50.0f, 75.0f, 100.0f};
    for (uint li = 0u; li < 5u; ++li) {
      if (bt_abs(ire - levels[li]) <= 0.55f) col = bt_mix(col, grate, 0.36f);
    }
    if (px == 0u || px == 127u) col = bt_mix(col, grate, 0.45f);
  }
  if (dst_w > gid.x && dst_h > gid.y) dst[gid.y * dst_w + gid.x] = bt_f4(col, 1.0f);
}

// -----------------------------------------------------------------------------
// 4. ICC Soft-Proof colorout (3D LUT + optional out-of-gamut warning overlay)
// -----------------------------------------------------------------------------
static __device__ inline float4 pro_softproof_sample(const float4* src, uint dst_w, uint dst_h,
                                                     uint2 gid, uint src_w, uint src_h,
                                                     const float4* lut, uint lut_dim,
                                                     SoftProofUniforms sp) {
  const float sx = (float(gid.x) + 0.5f) * (float(src_w) / float(dst_w)) - 0.5f;
  const float sy = (float(gid.y) + 0.5f) * (float(src_h) / float(dst_h)) - 0.5f;
  const int x0 = bt_clamp(int(floor(sx)), 0, int(src_w) - 1);
  const int y0 = bt_clamp(int(floor(sy)), 0, int(src_h) - 1);
  const int x1 = bt_min(x0 + 1, int(src_w) - 1);
  const int y1 = bt_min(y0 + 1, int(src_h) - 1);
  const float fx = bt_clamp(sx - float(x0), 0.0f, 1.0f);
  const float fy = bt_clamp(sy - float(y0), 0.0f, 1.0f);
  const float3 rgb = bt_mix(
      bt_mix(bt_xyz(src[uint(y0) * src_w + uint(x0)]), bt_xyz(src[uint(y0) * src_w + uint(x1)]), fx),
      bt_mix(bt_xyz(src[uint(y1) * src_w + uint(x0)]), bt_xyz(src[uint(y1) * src_w + uint(x1)]), fx),
      fy);
  const float3 c = bt_clamp(rgb, 0.0f, 1.0f);
  float4 l = bt_trilerp_clamp4_rgba(lut, lut_dim, c * sp.lut_scale + bt_splat3(sp.lut_offset));
  if (!isfinite(l.x) || !isfinite(l.y) || !isfinite(l.z)) { l.x = c.x; l.y = c.y; l.z = c.z; }
  l.x = bt_clamp(l.x, 0.0f, 1.0f);
  l.y = bt_clamp(l.y, 0.0f, 1.0f);
  l.z = bt_clamp(l.z, 0.0f, 1.0f);
  l.w = isfinite(l.w) ? bt_clamp(l.w, 0.0f, 1.0f) : 0.0f;
  return l;
}

static __device__ inline float3 pro_softproof_final(float4 l, uint2 gid, SoftProofUniforms sp) {
  if ((sp.flags & 1u) != 0u && l.w > sp.gamut_threshold) {
    const bool stripe = (((gid.x + gid.y) >> 2u) & 1u) == 0u;
    const float3 warn = stripe ? float3(1.0f, 0.16f, 0.82f) : float3(0.10f, 0.92f, 1.0f);
    return bt_mix(float3(l.x, l.y, l.z), warn, bt_clamp(sp.warn_strength, 0.0f, 1.0f));
  }
  return float3(l.x, l.y, l.z);
}

static __device__ inline void pro_softproof_count(float4 l, unsigned int* counters,
                                                  SoftProofUniforms sp) {
  if (counters == nullptr || (sp.flags & 2u) == 0u) return;
  atomicAdd(&counters[9], 1u);
  if (l.w > sp.gamut_threshold) atomicAdd(&counters[8], 1u);
}

extern "C" __global__ void softproof_colorout_blit_f4(const float4* src, unsigned int* counters,
                                                      unsigned int* audit, SoftProofUniforms sp,
                                                      float4* dst, uint dst_w, uint dst_h,
                                                      const float4* lut, uint lut_dim) {
  const uint2 gid = uint2(blockIdx.x * blockDim.x + threadIdx.x, blockIdx.y * blockDim.y + threadIdx.y);
  const uint dw = dst_w, dh = dst_h;
  if (gid.x >= dw || gid.y >= dh) return;
  // The drawable is a fitted copy of the full-res frame, so audit the source
  // texel behind each drawable pixel: soft-proofing must never hide a NaN/Inf.
  if (audit != nullptr) {
    const uint sx = bt_min(uint((float(gid.x) + 0.5f) * float(sp.width) / float(dw)), sp.width - 1u);
    const uint sy = bt_min(uint((float(gid.y) + 0.5f) * float(sp.height) / float(dh)), sp.height - 1u);
    const float3 a = bt_xyz(src[sy * sp.width + sx]);
    if (bt_any_nan(a)) atomicAdd(&audit[0], 1u);
    if (bt_any_inf(a)) atomicAdd(&audit[1], 1u);
  }
  const float4 l = pro_softproof_sample(src, dw, dh, gid, sp.width, sp.height, lut, lut_dim, sp);
  pro_softproof_count(l, counters, sp);
  dst[gid.y * dw + gid.x] = bt_f4(pro_softproof_final(l, gid, sp), 1.0f);
}

extern "C" __global__ void softproof_colorout_pack16_f4(const float4* src, ushort4* dst,
                                                        unsigned int* audit, unsigned int* counters,
                                                        SoftProofUniforms sp, const float4* lut,
                                                        uint lut_dim) {
  const uint2 gid = uint2(blockIdx.x * blockDim.x + threadIdx.x, blockIdx.y * blockDim.y + threadIdx.y);
  if (gid.x >= sp.width || gid.y >= sp.height) return;
  const uint idx = gid.y * sp.width + gid.x;
  const float3 rgb = bt_xyz(src[idx]);
  if (bt_any_nan(rgb)) atomicAdd(&audit[0], 1u);
  if (bt_any_inf(rgb)) atomicAdd(&audit[1], 1u);
  const float3 c = bt_clamp(rgb, 0.0f, 1.0f);
  float4 l = bt_trilerp_clamp4_rgba(lut, lut_dim, c * sp.lut_scale + bt_splat3(sp.lut_offset));
  // Same non-finite fallback as pro_softproof_sample(): a bad LUT sample falls
  // back to the clamped source colour instead of writing NaN/Inf.
  if (!isfinite(l.x) || !isfinite(l.y) || !isfinite(l.z)) { l.x = c.x; l.y = c.y; l.z = c.z; }
  l.x = bt_clamp(l.x, 0.0f, 1.0f);
  l.y = bt_clamp(l.y, 0.0f, 1.0f);
  l.z = bt_clamp(l.z, 0.0f, 1.0f);
  l.w = isfinite(l.w) ? bt_clamp(l.w, 0.0f, 1.0f) : 0.0f;
  if (counters != nullptr && (sp.flags & 2u) != 0u) {
    atomicAdd(&counters[9], 1u);
    if (l.w > sp.gamut_threshold) atomicAdd(&counters[8], 1u);
  }
  const float3 out = pro_softproof_final(l, gid, sp);
  dst[idx] = ushort4(ushort(out.x * 65535.0f + 0.5f),
                     ushort(out.y * 65535.0f + 0.5f),
                     ushort(out.z * 65535.0f + 0.5f),
                     65535);
}

extern "C" __global__ void softproof_colorout_pack8_f4(const float4* src, uchar4* dst,
                                                       unsigned int* audit, unsigned int* counters,
                                                       SoftProofUniforms sp, const float4* lut,
                                                       uint lut_dim) {
  const uint2 gid = uint2(blockIdx.x * blockDim.x + threadIdx.x, blockIdx.y * blockDim.y + threadIdx.y);
  if (gid.x >= sp.width || gid.y >= sp.height) return;
  const uint idx = gid.y * sp.width + gid.x;
  const float3 rgb = bt_xyz(src[idx]);
  if (bt_any_nan(rgb)) atomicAdd(&audit[0], 1u);
  if (bt_any_inf(rgb)) atomicAdd(&audit[1], 1u);
  const float3 c = bt_clamp(rgb, 0.0f, 1.0f);
  float4 l = bt_trilerp_clamp4_rgba(lut, lut_dim, c * sp.lut_scale + bt_splat3(sp.lut_offset));
  // Same non-finite fallback as pro_softproof_sample(): a bad LUT sample falls
  // back to the clamped source colour instead of writing NaN/Inf.
  if (!isfinite(l.x) || !isfinite(l.y) || !isfinite(l.z)) { l.x = c.x; l.y = c.y; l.z = c.z; }
  l.x = bt_clamp(l.x, 0.0f, 1.0f);
  l.y = bt_clamp(l.y, 0.0f, 1.0f);
  l.z = bt_clamp(l.z, 0.0f, 1.0f);
  l.w = isfinite(l.w) ? bt_clamp(l.w, 0.0f, 1.0f) : 0.0f;
  if (counters != nullptr && (sp.flags & 2u) != 0u) {
    atomicAdd(&counters[9], 1u);
    if (l.w > sp.gamut_threshold) atomicAdd(&counters[8], 1u);
  }
  const float3 out = pro_softproof_final(l, gid, sp);
  dst[idx] = uchar4(uchar(out.x * 255.0f + 0.5f),
                    uchar(out.y * 255.0f + 0.5f),
                    uchar(out.z * 255.0f + 0.5f),
                    255);
}

// =============================================================================
// Thin extern "C" host launchers. Geometry mirrors the Metal dispatch sites:
// 64x1 threadgroups over the 65536-texel density clear, 16x16 over every scope
// and soft-proof output extent.
// =============================================================================
#ifndef __HIP_DEVICE_COMPILE__

namespace {
constexpr uint32_t kBtHipTw = 16u;
constexpr uint32_t kBtHipTh = 16u;

inline dim3 bt_hip_blocks(uint32_t tw = kBtHipTw, uint32_t th = kBtHipTh) {
  return dim3(tw, th, 1u);
}

inline dim3 bt_hip_grid(uint32_t w, uint32_t h, uint32_t tw = kBtHipTw, uint32_t th = kBtHipTh) {
  return dim3((w + tw - 1u) / tw, (h + th - 1u) / th, 1u);
}

inline uint32_t bt_hip_clear_extent(const ProScopeClearUniforms* u) {
  // HW: the Metal clear dispatches 256*256 x 1 texels, the widest of the three
  // HW: fixed density buffers (vs 256x256, wf 256x128, parade 384x128).
  uint32_t n = u->vs_n;
  if (u->wf_n > n) n = u->wf_n;
  if (u->pd_n > n) n = u->pd_n;
  return n;
}
}  // namespace

extern "C" int bt_hip_launch_clear_pro_scopes_f4(unsigned int* vs, unsigned int* wf,
                                                 unsigned int* pd,
                                                 const ProScopeClearUniforms* u,
                                                 hipStream_t stream) {
  if (!u) return int(hipErrorInvalidValue);
  const uint32_t n = bt_hip_clear_extent(u);
  if (n == 0u) return int(hipSuccess);
  hipLaunchKernelGGL(clear_pro_scopes_f4, bt_hip_grid(n, 1u, 64u, 1u), bt_hip_blocks(64u, 1u),
                     0, stream, vs, wf, pd, *u);
  return int(hipGetLastError());
}

extern "C" int bt_hip_launch_compute_pro_scopes_f4(
    const float4* src, unsigned int* vs, unsigned int* wf, unsigned int* pd,
    unsigned int* metrics, const ColorOutUniforms* cou, const ProScopesUniforms* pu,
    const float4* gamut_lut, uint32_t gamut_lut_dim, hipStream_t stream) {
  if (!cou || !pu) return int(hipErrorInvalidValue);
  if (cou->width == 0u || cou->height == 0u) return int(hipSuccess);
  hipLaunchKernelGGL(compute_pro_scopes_f4, bt_hip_grid(cou->width, cou->height), bt_hip_blocks(),
                     0, stream, src, vs, wf, pd, metrics, *cou, *pu, gamut_lut, gamut_lut_dim);
  return int(hipGetLastError());
}

extern "C" int bt_hip_launch_render_pro_scopes_tex_f4(
    float4* dst, uint32_t dst_w, uint32_t dst_h, const unsigned int* density,
    const ProScopeRenderUniforms* ru, hipStream_t stream) {
  if (!ru) return int(hipErrorInvalidValue);
  if (ru->out_w == 0u || ru->out_h == 0u) return int(hipSuccess);
  hipLaunchKernelGGL(render_pro_scopes_tex_f4, bt_hip_grid(ru->out_w, ru->out_h), bt_hip_blocks(),
                     0, stream, dst, density, dst_w, dst_h, *ru);
  return int(hipGetLastError());
}

extern "C" int bt_hip_launch_softproof_colorout_blit_f4(
    const float4* src, unsigned int* counters, unsigned int* audit, const SoftProofUniforms* sp,
    float4* dst, uint32_t dst_w, uint32_t dst_h, const float4* lut, uint32_t lut_dim,
    hipStream_t stream) {
  if (!sp) return int(hipErrorInvalidValue);
  if (dst_w == 0u || dst_h == 0u) return int(hipSuccess);
  hipLaunchKernelGGL(softproof_colorout_blit_f4, bt_hip_grid(dst_w, dst_h), bt_hip_blocks(), 0, stream,
                     src, counters, audit, *sp, dst, dst_w, dst_h, lut, lut_dim);
  return int(hipGetLastError());
}

extern "C" int bt_hip_launch_softproof_colorout_pack16_f4(
    const float4* src, ushort4* dst, unsigned int* audit, unsigned int* counters,
    const SoftProofUniforms* sp, const float4* lut, uint32_t lut_dim, hipStream_t stream) {
  if (!sp) return int(hipErrorInvalidValue);
  if (sp->width == 0u || sp->height == 0u) return int(hipSuccess);
  hipLaunchKernelGGL(softproof_colorout_pack16_f4, bt_hip_grid(sp->width, sp->height),
                     bt_hip_blocks(), 0, stream, src, dst, audit, counters, *sp, lut, lut_dim);
  return int(hipGetLastError());
}

extern "C" int bt_hip_launch_softproof_colorout_pack8_f4(
    const float4* src, uchar4* dst, unsigned int* audit, unsigned int* counters,
    const SoftProofUniforms* sp, const float4* lut, uint32_t lut_dim, hipStream_t stream) {
  if (!sp) return int(hipErrorInvalidValue);
  if (sp->width == 0u || sp->height == 0u) return int(hipSuccess);
  hipLaunchKernelGGL(softproof_colorout_pack8_f4, bt_hip_grid(sp->width, sp->height),
                     bt_hip_blocks(), 0, stream, src, dst, audit, counters, *sp, lut, lut_dim);
  return int(hipGetLastError());
}

#endif  // __HIP_DEVICE_COMPILE__
