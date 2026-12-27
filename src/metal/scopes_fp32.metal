// =============================================================================
// Blazingtable P18 Track C — Live GPU Pro Scopes & ICC Soft-Proofing Kernels
//
// Every scope (256x256 Vectorscope, 256x128 Luma Waveform, 384x128 RGB Parade)
// is computed on the Metal GPU inside the same command buffer as the drawable
// render, so the UI never reads a single pixel back to the CPU. The 1024-bin
// histogram stays in `p0_fp32_kernels.metal` (compute_scopes_f4) untouched.
//
// `softproof_colorout_*` apply the 33^3 ColorSync ICC 3D LUT (built by
// `silicon/icc_softproof.mm`) + the optional out-of-gamut warning overlay on
// the display-encoded output, in FP32 on the GPU.
// =============================================================================

#include <metal_stdlib>
#include "gpu_uniforms.h"
#include "pointwise_math.h"

using namespace metal;

// Linear (clamp-to-edge) filtering for the ICC 3D LUT and a normalized sampler.
constexpr sampler kProScopeSampler(coord::normalized, address::clamp_to_edge, filter::linear);

// -----------------------------------------------------------------------------
// Shared scope color math
// -----------------------------------------------------------------------------
static inline float2 pro_rgb_to_cbcr(float3 s) {
  const float y = 0.2126f * s.r + 0.7152f * s.g + 0.0722f * s.b;
  return float2((s.b - y) / 1.8556f, (s.r - y) / 1.5748f);
}

static inline float3 pro_hue_color(float hue_deg) {
  const float h = fmod(fmod(hue_deg, 360.0f) + 360.0f, 360.0f) / 60.0f;
  const float3 k = clamp(abs(fmod(float3(h) + float3(0.0f, 4.0f, 2.0f), float3(6.0f)) - 3.0f) - 1.0f,
                         0.0f, 1.0f);
  return mix(float3(0.92f), float3(k.r, k.g, k.b), 0.86f);
}

// -----------------------------------------------------------------------------
// 1. Density buffer clear (vs 256x256, wf 256x128, parade 384x128)
// -----------------------------------------------------------------------------
kernel void clear_pro_scopes_f4(device uint* vs [[buffer(0)]],
                                device uint* wf [[buffer(1)]],
                                device uint* pd [[buffer(2)]],
                                constant ProScopeClearUniforms& u [[buffer(3)]],
                                uint2 gid [[thread_position_in_grid]]) {
  if (gid.y != 0u) return;
  const uint i = gid.x;
  if (i < u.vs_n) vs[i] = 0u;
  if (i < u.wf_n) wf[i] = 0u;
  if (i < u.pd_n) pd[i] = 0u;
}

// -----------------------------------------------------------------------------
// 2. Per-pixel scope scatter + lightweight atomic scope metrics
//
//    metrics[0] samples        metrics[1] skin-line samples (±5deg of 123deg)
//    metrics[2] hue sum x 10   metrics[3] chroma sum x 1000
//    metrics[4] out-of-gamut   metrics[5] gamut total (sampled)
//    metrics[6] luma min q16   metrics[7] luma max q16
//    metrics[8] export OOG     metrics[9] export total   (softproof kernels)
// -----------------------------------------------------------------------------
kernel void compute_pro_scopes_f4(device const float4* src [[buffer(0)]],
                                  device atomic_uint* vs [[buffer(1)]],
                                  device atomic_uint* wf [[buffer(2)]],
                                  device atomic_uint* pd [[buffer(3)]],
                                  device atomic_uint* metrics [[buffer(4)]],
                                  constant ColorOutUniforms& cou [[buffer(5)]],
                                  constant ProScopesUniforms& pu [[buffer(6)]],
                                  texture3d<float, access::sample> gamut_lut [[texture(0)]],
                                  uint2 gid [[thread_position_in_grid]]) {
  if (gid.x >= cou.width || gid.y >= cou.height) return;
  const uint idx = gid.y * cou.width + gid.x;
  const float3 lin = src[idx].rgb;
  if (any(isnan(lin)) || any(isinf(lin))) return;
  const float3 s = clamp(pw_colorout_oetf(lin,
                                          cou.row0.xyz, cou.row1.xyz, cou.row2.xyz,
                                          cou.ox0.xyz, cou.ox1.xyz, cou.ox2.xyz,
                                          cou.ix0.xyz, cou.ix1.xyz, cou.ix2.xyz,
                                          cou.transfer_mode), 0.0f, 1.0f);
  const float2 cbcr = pro_rgb_to_cbcr(s);
  const float luma = clamp(0.2126f * s.r + 0.7152f * s.g + 0.0722f * s.b, 0.0f, 1.0f);

  // Vectorscope scatter (256x256, Cb horizontal, Cr vertical-up).
  {
    const int vx = clamp(int(floor(cbcr.x * 255.0f + 128.0f)), 0, 255);
    const int vy = clamp(int(floor(128.0f - cbcr.y * 255.0f)), 0, 255);
    atomic_fetch_add_explicit(&vs[uint(vy) * 256u + uint(vx)], 1u, memory_order_relaxed);
  }
  // Luma waveform scatter (256 columns x 128 rows, 0 IRE at the bottom).
  {
    const float u = (float(gid.x) + 0.5f) / float(cou.width);
    const uint wx = min(255u, uint(u * 256.0f));
    const uint row = uint(clamp((1.0f - luma) * 127.0f + 0.5f, 0.0f, 127.0f));
    atomic_fetch_add_explicit(&wf[row * 256u + wx], 1u, memory_order_relaxed);
  }
  // RGB parade scatter (3 x 128-wide lanes, 128 rows each).
  {
    const float u = (float(gid.x) + 0.5f) / float(cou.width);
    const uint px = min(127u, uint(u * 128.0f));
    const uint rr = uint(clamp((1.0f - s.r) * 127.0f + 0.5f, 0.0f, 127.0f));
    const uint rg = uint(clamp((1.0f - s.g) * 127.0f + 0.5f, 0.0f, 127.0f));
    const uint rb = uint(clamp((1.0f - s.b) * 127.0f + 0.5f, 0.0f, 127.0f));
    atomic_fetch_add_explicit(&pd[rr * 384u + px], 1u, memory_order_relaxed);
    atomic_fetch_add_explicit(&pd[rg * 384u + 128u + px], 1u, memory_order_relaxed);
    atomic_fetch_add_explicit(&pd[rb * 384u + 256u + px], 1u, memory_order_relaxed);
  }

  // Deterministic strided sample for scalar metrics (never a full-frame readback).
  if (((gid.x + gid.y * 3u) & pu.sample_mask) == 0u) {
    float hue = atan2(cbcr.y, cbcr.x) * 57.2957795131f;
    if (hue < 0.0f) hue += 360.0f;
    const float chroma = length(cbcr);
    atomic_fetch_add_explicit(&metrics[0], 1u, memory_order_relaxed);
    float dh = fabs(hue - 123.0f);
    if (dh > 180.0f) dh = 360.0f - dh;
    if (dh <= 5.0f && chroma >= 0.02f) atomic_fetch_add_explicit(&metrics[1], 1u, memory_order_relaxed);
    atomic_fetch_add_explicit(&metrics[2], uint(hue * 10.0f + 0.5f), memory_order_relaxed);
    atomic_fetch_add_explicit(&metrics[3], uint(chroma * 1000.0f + 0.5f), memory_order_relaxed);
    const uint lq = uint(luma * 65535.0f + 0.5f);
    atomic_fetch_min_explicit(&metrics[6], lq, memory_order_relaxed);
    atomic_fetch_max_explicit(&metrics[7], lq, memory_order_relaxed);
    if ((pu.flags & 4u) != 0u) {
      const float3 c = clamp(lin, 0.0f, 1.0f);
      const float3 coord = c * pu.lut_scale + pu.lut_offset;
      const float4 l = gamut_lut.sample(kProScopeSampler, coord);
      atomic_fetch_add_explicit(&metrics[5], 1u, memory_order_relaxed);
      if (l.a > pu.gamut_threshold) atomic_fetch_add_explicit(&metrics[4], 1u, memory_order_relaxed);
    }
  }
}

// -----------------------------------------------------------------------------
// 3. GPU scope texture render: density -> RGBA8 scope image with graticules
// -----------------------------------------------------------------------------
kernel void render_pro_scopes_tex_f4(texture2d<float, access::write> dst [[texture(0)]],
                                     device const uint* density [[buffer(0)]],
                                     constant ProScopeRenderUniforms& ru [[buffer(1)]],
                                     uint2 gid [[thread_position_in_grid]]) {
  if (gid.x >= ru.out_w || gid.y >= ru.out_h) return;
  const float gain = max(ru.gain, 1e-4f);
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
      const float a = clamp(1.0f - exp(-float(d) * gain), 0.0f, 1.0f);
      col = mix(col, pro_hue_color(hue), a);
    }
    // Circular outer graticule + quarter ring.
    const float rad = length(float2(cb, cr));
    const float ring = clamp(1.0f - fabs(rad - 0.4975f) / 0.006f, 0.0f, 1.0f);
    const float ring_q = clamp(1.0f - fabs(rad - 0.2487f) / 0.0045f, 0.0f, 1.0f);
    col = mix(col, grate, 0.55f * max(ring, 0.5f * ring_q));
    // Axes crosshair.
    const float ax = clamp(1.0f - fabs(cb) / 0.0045f, 0.0f, 1.0f);
    const float ay = clamp(1.0f - fabs(cr) / 0.0045f, 0.0f, 1.0f);
    col = mix(col, grate, 0.30f * max(ax, ay));
    // 75% color-bar targets (Rec.709 CbCr coordinates) in their own hue.
    const float2 tg[6] = {
        float2(-0.0859f, 0.3753f), float2(0.2865f, 0.3408f), float2(0.3750f, -0.0344f),
        float2(0.0859f, -0.3750f), float2(-0.2891f, -0.3407f), float2(-0.3750f, 0.0344f)};
    const float hu[6] = {0.0f, 300.0f, 240.0f, 180.0f, 120.0f, 60.0f};
    for (uint ti = 0u; ti < 6u; ++ti) {
      if (fabs(cb - tg[ti].x) < 0.017f && fabs(cr - tg[ti].y) < 0.017f) {
        col = mix(col, pro_hue_color(hu[ti]) * 1.05f, 0.92f);
      }
    }
    // Crisp I-line skin-tone indicator at 123 degrees.
    const float2 iv = float2(cos(123.0f * 0.0174532925f), sin(123.0f * 0.0174532925f));
    const float along = cb * iv.x + cr * iv.y;
    const float perp = fabs(cb * iv.y - cr * iv.x);
    if (perp < 0.0060f && along > 0.0f && along < 0.455f) {
      const float t = clamp(1.0f - perp / 0.0060f, 0.0f, 1.0f);
      col = mix(col, float3(1.0f, 0.72f, 0.48f), 0.30f + 0.62f * t);
    }
  } else if (ru.kind == 1u) {
    // ---- Luma waveform (256x128) with 0/25/50/75/100 IRE graticule ----
    const float ire = 100.0f * (1.0f - float(gid.y) / float(max(ru.out_h - 1u, 1u)));
    const uint d = density[gid.y * 256u + gid.x];
    if (d > 0u) {
      const float a = clamp(1.0f - exp(-float(d) * gain), 0.0f, 1.0f);
      col = mix(col, float3(0.24f, 0.94f, 0.62f), a);
    }
    const float levels[5] = {0.0f, 25.0f, 50.0f, 75.0f, 100.0f};
    for (uint li = 0u; li < 5u; ++li) {
      if (fabs(ire - levels[li]) <= 0.55f) col = mix(col, grate, 0.40f);
    }
  } else {
    // ---- RGB parade (384x128): R | G | B lanes with IRE graticules ----
    const uint lane = gid.x / 128u;
    const uint px = gid.x - lane * 128u;
    const float ire = 100.0f * (1.0f - float(gid.y) / float(max(ru.out_h - 1u, 1u)));
    const uint d = density[gid.y * 384u + gid.x];
    if (d > 0u) {
      const float a = clamp(1.0f - exp(-float(d) * gain), 0.0f, 1.0f);
      const float3 c = (lane == 0u) ? float3(1.0f, 0.28f, 0.24f)
                       : (lane == 1u) ? float3(0.28f, 0.98f, 0.40f)
                                      : float3(0.32f, 0.48f, 1.0f);
      col = mix(col, c, a);
    }
    const float levels[5] = {0.0f, 25.0f, 50.0f, 75.0f, 100.0f};
    for (uint li = 0u; li < 5u; ++li) {
      if (fabs(ire - levels[li]) <= 0.55f) col = mix(col, grate, 0.36f);
    }
    if (px == 0u || px == 127u) col = mix(col, grate, 0.45f);
  }
  dst.write(float4(col, 1.0f), gid);
}

// -----------------------------------------------------------------------------
// 4. ICC Soft-Proof colorout (3D LUT + optional out-of-gamut warning overlay)
// -----------------------------------------------------------------------------
static inline float4 pro_softproof_sample(device const float4* src, uint dst_w, uint dst_h,
                                          uint2 gid, uint src_w, uint src_h,
                                          texture3d<float, access::sample> lut,
                                          constant SoftProofUniforms& sp) {
  const float sx = (float(gid.x) + 0.5f) * (float(src_w) / float(dst_w)) - 0.5f;
  const float sy = (float(gid.y) + 0.5f) * (float(src_h) / float(dst_h)) - 0.5f;
  const int x0 = clamp(int(floor(sx)), 0, int(src_w) - 1);
  const int y0 = clamp(int(floor(sy)), 0, int(src_h) - 1);
  const int x1 = min(x0 + 1, int(src_w) - 1);
  const int y1 = min(y0 + 1, int(src_h) - 1);
  const float fx = clamp(sx - float(x0), 0.0f, 1.0f);
  const float fy = clamp(sy - float(y0), 0.0f, 1.0f);
  const float3 rgb = mix(mix(src[uint(y0) * src_w + uint(x0)].rgb, src[uint(y0) * src_w + uint(x1)].rgb, fx),
                         mix(src[uint(y1) * src_w + uint(x0)].rgb, src[uint(y1) * src_w + uint(x1)].rgb, fx), fy);
  const float3 c = clamp(rgb, 0.0f, 1.0f);
  float4 l = lut.sample(kProScopeSampler, c * sp.lut_scale + sp.lut_offset);
  if (!isfinite(l.r) || !isfinite(l.g) || !isfinite(l.b)) l.rgb = c;
  l.rgb = clamp(l.rgb, 0.0f, 1.0f);
  l.a = isfinite(l.a) ? clamp(l.a, 0.0f, 1.0f) : 0.0f;
  return l;
}

static inline float3 pro_softproof_final(float4 l, uint2 gid, constant SoftProofUniforms& sp) {
  if ((sp.flags & 1u) != 0u && l.a > sp.gamut_threshold) {
    const bool stripe = (((gid.x + gid.y) >> 2u) & 1u) == 0u;
    const float3 warn = stripe ? float3(1.0f, 0.16f, 0.82f) : float3(0.10f, 0.92f, 1.0f);
    return mix(l.rgb, warn, clamp(sp.warn_strength, 0.0f, 1.0f));
  }
  return l.rgb;
}

static inline void pro_softproof_count(float4 l, device atomic_uint* counters,
                                       constant SoftProofUniforms& sp) {
  if (counters == nullptr || (sp.flags & 2u) == 0u) return;
  atomic_fetch_add_explicit(&counters[9], 1u, memory_order_relaxed);
  if (l.a > sp.gamut_threshold) atomic_fetch_add_explicit(&counters[8], 1u, memory_order_relaxed);
}

kernel void softproof_colorout_blit_f4(device const float4* src [[buffer(0)]],
                                       device atomic_uint* counters [[buffer(1)]],
                                       device atomic_uint* audit [[buffer(2)]],
                                       constant SoftProofUniforms& sp [[buffer(3)]],
                                       texture2d<float, access::write> dst [[texture(0)]],
                                       texture3d<float, access::sample> lut [[texture(1)]],
                                        uint2 gid [[thread_position_in_grid]]) {
  const uint dw = dst.get_width(), dh = dst.get_height();
  if (gid.x >= dw || gid.y >= dh) return;
  // The drawable is a fitted copy of the full-res frame, so audit the source
  // texel behind each drawable pixel: soft-proofing must never hide a NaN/Inf.
  if (audit != nullptr) {
    const uint sx = min(uint((float(gid.x) + 0.5f) * float(sp.width) / float(dw)), sp.width - 1u);
    const uint sy = min(uint((float(gid.y) + 0.5f) * float(sp.height) / float(dh)), sp.height - 1u);
    const float3 a = src[sy * sp.width + sx].rgb;
    if (any(isnan(a))) atomic_fetch_add_explicit(&audit[0], 1u, memory_order_relaxed);
    if (any(isinf(a))) atomic_fetch_add_explicit(&audit[1], 1u, memory_order_relaxed);
  }
  const float4 l = pro_softproof_sample(src, dw, dh, gid, sp.width, sp.height, lut, sp);
  pro_softproof_count(l, counters, sp);
  dst.write(float4(pro_softproof_final(l, gid, sp), 1.0f), gid);
}

kernel void softproof_colorout_pack16_f4(device const float4* src [[buffer(0)]],
                                         device ushort4* dst [[buffer(1)]],
                                         device atomic_uint* audit [[buffer(2)]],
                                         device atomic_uint* counters [[buffer(3)]],
                                         constant SoftProofUniforms& sp [[buffer(4)]],
                                         texture3d<float, access::sample> lut [[texture(0)]],
                                         uint2 gid [[thread_position_in_grid]]) {
  if (gid.x >= sp.width || gid.y >= sp.height) return;
  const uint idx = gid.y * sp.width + gid.x;
  const float3 rgb = src[idx].rgb;
  if (any(isnan(rgb))) atomic_fetch_add_explicit(&audit[0], 1u, memory_order_relaxed);
  if (any(isinf(rgb))) atomic_fetch_add_explicit(&audit[1], 1u, memory_order_relaxed);
  const float3 c = clamp(rgb, 0.0f, 1.0f);
  float4 l = lut.sample(kProScopeSampler, c * sp.lut_scale + sp.lut_offset);
  // Same non-finite fallback as pro_softproof_sample(): a bad LUT sample falls
    // back to the clamped source colour instead of writing NaN/Inf.
    if (!isfinite(l.r) || !isfinite(l.g) || !isfinite(l.b)) l.rgb = c;
  l.rgb = clamp(l.rgb, 0.0f, 1.0f);
  l.a = isfinite(l.a) ? clamp(l.a, 0.0f, 1.0f) : 0.0f;
  if (counters != nullptr && (sp.flags & 2u) != 0u) {
    atomic_fetch_add_explicit(&counters[9], 1u, memory_order_relaxed);
    if (l.a > sp.gamut_threshold) atomic_fetch_add_explicit(&counters[8], 1u, memory_order_relaxed);
  }
  const float3 out = pro_softproof_final(l, gid, sp);
  dst[idx] = ushort4(ushort(out.r * 65535.0f + 0.5f),
                     ushort(out.g * 65535.0f + 0.5f),
                     ushort(out.b * 65535.0f + 0.5f),
                     65535);
}

kernel void softproof_colorout_pack8_f4(device const float4* src [[buffer(0)]],
                                        device uchar4* dst [[buffer(1)]],
                                        device atomic_uint* audit [[buffer(2)]],
                                        device atomic_uint* counters [[buffer(3)]],
                                        constant SoftProofUniforms& sp [[buffer(4)]],
                                        texture3d<float, access::sample> lut [[texture(0)]],
                                        uint2 gid [[thread_position_in_grid]]) {
  if (gid.x >= sp.width || gid.y >= sp.height) return;
  const uint idx = gid.y * sp.width + gid.x;
  const float3 rgb = src[idx].rgb;
  if (any(isnan(rgb))) atomic_fetch_add_explicit(&audit[0], 1u, memory_order_relaxed);
  if (any(isinf(rgb))) atomic_fetch_add_explicit(&audit[1], 1u, memory_order_relaxed);
  const float3 c = clamp(rgb, 0.0f, 1.0f);
  float4 l = lut.sample(kProScopeSampler, c * sp.lut_scale + sp.lut_offset);
  // Same non-finite fallback as pro_softproof_sample(): a bad LUT sample falls
    // back to the clamped source colour instead of writing NaN/Inf.
    if (!isfinite(l.r) || !isfinite(l.g) || !isfinite(l.b)) l.rgb = c;
  l.rgb = clamp(l.rgb, 0.0f, 1.0f);
  l.a = isfinite(l.a) ? clamp(l.a, 0.0f, 1.0f) : 0.0f;
  if (counters != nullptr && (sp.flags & 2u) != 0u) {
    atomic_fetch_add_explicit(&counters[9], 1u, memory_order_relaxed);
    if (l.a > sp.gamut_threshold) atomic_fetch_add_explicit(&counters[8], 1u, memory_order_relaxed);
  }
  const float3 out = pro_softproof_final(l, gid, sp);
  dst[idx] = uchar4(uchar(out.r * 255.0f + 0.5f),
                    uchar(out.g * 255.0f + 0.5f),
                    uchar(out.b * 255.0f + 0.5f),
                    255);
}
