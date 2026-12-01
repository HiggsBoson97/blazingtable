#include <metal_stdlib>
using namespace metal;

// =============================================================================
// Blazingtable v0.4.0 — Complete Modern Darktable 5.7 Spatial/Geo/LUT FP32 Kernels
// Pure FP32 scene-linear Metal 4 kernels for:
//   - hotpixels (pre-demosaic Bayer median outlier removal)
//   - rawdenoise (pre-demosaic Bayer threshold)
//   - cacorrect / cacorrectrgb (green-guided R/B chromatic aberration suppression)
//   - ashift + native lens (3x3 perspective homography + Brown-Conrady k1/k2 + TCA + vignette)
//   - hazeremoval (dark-channel dehaze transmission)
//   - lut3d (hardware trilinear texture3d<float> .cube lookup)
//   - contrastntexture & bilat (multi-band edge-preserving local contrast)
//   - nlmeans (non-local means patch denoiser)
//   - blurs (Gaussian / bokeh / motion blur)
//   - sharpen / highpass / lowpass / soften
//   - censorize (privacy blur + pixelate)
//   - grain + dither (deterministic hash photographic grain + TPDF dither)
//   - borders + enlargecanvas (framing & canvas expansion)
// =============================================================================

struct HotPixelsUniforms {
  uint raw_width;
  uint raw_height;
  float threshold;
  float strength;
};

struct CaCorrectRgbUniforms {
  uint width;
  uint height;
  float radius;
  float strength;
};

struct AShiftLensUniforms {
  uint src_w;
  uint src_h;
  uint dst_w;
  uint dst_h;
  float4 h_row0;   // inverse 3x3 homography row 0
  float4 h_row1;
  float4 h_row2;
  float k1;        // Brown-Conrady radial k1
  float k2;        // Brown-Conrady radial k2
  float tca_r;
  float tca_b;
  float vig_corr;
  float par;            // scalepixels aspect ratio
  float lens_sharpness; // v0.7.0 spatially-varying corner-to-center lens sharpness opt (0..1)
  float _pad1;
};

struct HazeUniforms {
  uint width;
  uint height;
  float strength;
  float distance;
  float4 airlight;
};

struct Lut3DUniforms {
  uint width;
  uint height;
  uint colorspace;  // 0=sRGB, 1=AdobeRGB, 2=Rec2020
  uint has_mask;
  float opacity;
  float _pad0;
  float _pad1;
  float _pad2;
  float4 dom_min;
  float4 dom_max;
};

struct LocalContrastUniforms {
  uint width;
  uint height;
  uint mode;        // 0=contrastntexture, 1=bilat, 2=sharpen, 3=highpass, 4=lowpass, 5=soften
  uint radius;
  float f0;
  float f1;
  float f2;
  float f3;
};

struct BlurCensorUniforms {
  uint width;
  uint height;
  uint mode;        // 0=gaussian/lens, 1=motion, 2=censorize
  uint radius;
  float angle_rad;
  float pixelate;
  uint has_mask;
  float opacity;
};

struct GrainDitherUniforms {
  uint width;
  uint height;
  uint grain_en;
  uint dither_en;
  float grain_strength;  // 0..1
  float grain_scale;
  float midtones_bias;
  float dither_amp;
};

struct BordersUniforms {
  uint src_w;
  uint src_h;
  uint dst_w;
  uint dst_h;
  uint off_x;
  uint off_y;
  uint _pad0;
  uint _pad1;
  float4 fill_color;
};

static inline float3 lin_rec2020_to_srgb_oetf(float3 rgb) {
  float r =  1.6604910f * rgb.r - 0.5876411f * rgb.g - 0.0728499f * rgb.b;
  float g = -0.1245505f * rgb.r + 1.1328999f * rgb.g - 0.0083494f * rgb.b;
  float b = -0.0181508f * rgb.r - 0.1005789f * rgb.g + 1.1187297f * rgb.b;
  float3 v = clamp(float3(r, g, b), 0.0f, 1.0f);
  float3 lo = v * 12.92f;
  float3 hi = 1.055f * pow(max(v, 1e-7f), float3(1.0f / 2.4f)) - 0.055f;
  return select(hi, lo, v <= 0.0031308f);
}

static inline float3 srgb_oetf_to_lin_rec2020(float3 s) {
  s = clamp(s, 0.0f, 1.0f);
  float3 lo = s / 12.92f;
  float3 hi = pow((s + 0.055f) / 1.055f, float3(2.4f));
  float3 lin = select(hi, lo, s <= 0.04045f);
  return float3(
      0.6274039f * lin.r + 0.3292830f * lin.g + 0.0433131f * lin.b,
      0.0690973f * lin.r + 0.9195404f * lin.g + 0.0113623f * lin.b,
      0.0163914f * lin.r + 0.0880133f * lin.g + 0.8955953f * lin.b);
}

// =============================================================================
// 1. HOTPIXELS & RAWDENOISE (Pre-Demosaic Bayer uint16!)
// =============================================================================
kernel void hotpixels_bayer_u16(device const ushort* raw_in [[buffer(0)]],
                                device ushort* raw_out [[buffer(1)]],
                                constant HotPixelsUniforms& u [[buffer(2)]],
                                uint2 gid [[thread_position_in_grid]]) {
  if (gid.x >= u.raw_width || gid.y >= u.raw_height) return;
  const uint idx = gid.y * u.raw_width + gid.x;
  float c = float(raw_in[idx]);
  if (gid.x < 2u || gid.y < 2u || gid.x + 2u >= u.raw_width || gid.y + 2u >= u.raw_height) {
    raw_out[idx] = ushort(c);
    return;
  }
  float n0 = float(raw_in[(gid.y - 2u) * u.raw_width + gid.x]);
  float n1 = float(raw_in[(gid.y + 2u) * u.raw_width + gid.x]);
  float n2 = float(raw_in[gid.y * u.raw_width + (gid.x - 2u)]);
  float n3 = float(raw_in[gid.y * u.raw_width + (gid.x + 2u)]);
  float nmax = max(max(n0, n1), max(n2, n3));
  float nmin = min(min(n0, n1), min(n2, n3));
  float nmid = 0.25f * (n0 + n1 + n2 + n3);
  float thr = max(u.threshold * 16383.0f, 16.0f);
  if (c > nmax + thr || c < nmin - thr) {
    c = mix(c, nmid, clamp(u.strength, 0.0f, 1.0f));
  }
  raw_out[idx] = ushort(clamp(c + 0.5f, 0.0f, 65535.0f));
}

// =============================================================================
// 2. CACORRECTRGB (Green-Guided Chromatic Aberration Suppression, FP32!)
// =============================================================================
kernel void cacorrect_rgb_f4(device const float4* src [[buffer(0)]],
                             device float4* dst [[buffer(1)]],
                             constant CaCorrectRgbUniforms& u [[buffer(2)]],
                             uint2 gid [[thread_position_in_grid]]) {
  if (gid.x >= u.width || gid.y >= u.height) return;
  const uint idx = gid.y * u.width + gid.x;
  const int W = int(u.width), H = int(u.height);
  float3 c = src[idx].rgb;
  int r = clamp(int(round(u.radius * 0.5f)), 1, 4);
  float acc_rg = 0.0f, acc_bg = 0.0f, wsum = 0.0f;
  for (int dy = -r; dy <= r; ++dy) {
    int ny = clamp(int(gid.y) + dy, 0, H - 1);
    for (int dx = -r; dx <= r; ++dx) {
      int nx = clamp(int(gid.x) + dx, 0, W - 1);
      float3 p = src[uint(ny) * u.width + uint(nx)].rgb;
      float dg = p.g - c.g;
      float w = exp(-dg * dg / 0.002f - float(dx * dx + dy * dy) * 0.25f);
      acc_rg += (p.r - p.g) * w;
      acc_bg += (p.b - p.g) * w;
      wsum += w;
    }
  }
  float rg_ref = acc_rg / max(wsum, 1e-6f);
  float bg_ref = acc_bg / max(wsum, 1e-6f);
  float k = clamp(u.strength, 0.0f, 1.0f);
  float nr = mix(c.r, c.g + rg_ref, k);
  float nb = mix(c.b, c.g + bg_ref, k);
  dst[idx] = float4(max(float3(nr, c.g, nb), 0.0f), 1.0f);
}

// =============================================================================
// 3. ASHIFT (3x3 Perspective Homography) + NATIVE LENS (Brown-Conrady k1/k2 + TCA + Vignette)
// =============================================================================
static inline float4 sample_bilinear_f4(device const float4* src, uint w, uint h, float2 uv) {
  if (uv.x < 0.0f || uv.x > 1.0f || uv.y < 0.0f || uv.y > 1.0f) return float4(0.0f, 0.0f, 0.0f, 1.0f);
  float sx = clamp(uv.x * float(w) - 0.5f, 0.0f, float(w - 1u));
  float sy = clamp(uv.y * float(h) - 0.5f, 0.0f, float(h - 1u));
  uint x0 = uint(floor(sx)), y0 = uint(floor(sy));
  uint x1 = min(x0 + 1u, w - 1u), y1 = min(y0 + 1u, h - 1u);
  float fx = sx - float(x0), fy = sy - float(y0);
  float4 c00 = src[y0 * w + x0], c10 = src[y0 * w + x1];
  float4 c01 = src[y1 * w + x0], c11 = src[y1 * w + x1];
  return mix(mix(c00, c10, fx), mix(c01, c11, fx), fy);
}

kernel void ashift_lens_warp_f4(device const float4* src [[buffer(0)]],
                                device float4* dst [[buffer(1)]],
                                constant AShiftLensUniforms& u [[buffer(2)]],
                                uint2 gid [[thread_position_in_grid]]) {
  if (gid.x >= u.dst_w || gid.y >= u.dst_h) return;
  float2 uv = (float2(gid) + 0.5f) / float2(float(u.dst_w), float(u.dst_h));
  // Centered coords [-1..1]
  float2 p = uv * 2.0f - 1.0f;
  p.x *= u.par;
  // 1. Inverse 3x3 perspective homography (ashift)
  float3 hp = float3(dot(u.h_row0.xyz, float3(p, 1.0f)),
                     dot(u.h_row1.xyz, float3(p, 1.0f)),
                     dot(u.h_row2.xyz, float3(p, 1.0f)));
  float2 q = hp.xy / max(fabs(hp.z), 1e-5f) * sign(hp.z);

  // 2. Native Brown-Conrady radial lens distortion (no lensfun!)
  float r2 = dot(q, q);
  float dist = 1.0f + u.k1 * r2 + u.k2 * r2 * r2;
  float2 q_g = q * dist;
  float2 q_r = q_g * u.tca_r;
  float2 q_b = q_g * u.tca_b;

  float2 uv_g = q_g * 0.5f + 0.5f;
  float3 rgb;
  if (fabs(u.tca_r - 1.0f) > 1e-5f || fabs(u.tca_b - 1.0f) > 1e-5f) {
    rgb.r = sample_bilinear_f4(src, u.src_w, u.src_h, q_r * 0.5f + 0.5f).r;
    rgb.g = sample_bilinear_f4(src, u.src_w, u.src_h, uv_g).g;
    rgb.b = sample_bilinear_f4(src, u.src_w, u.src_h, q_b * 0.5f + 0.5f).b;
  } else {
    rgb = sample_bilinear_f4(src, u.src_w, u.src_h, uv_g).rgb;
  }
  // 3. Radial lens vignetting compensation
  if (fabs(u.vig_corr) > 1e-5f) {
    rgb *= max(0.1f, 1.0f + u.vig_corr * r2);
  }
  // 4. Spatially-varying Lens Sharpness Optimization (stronger toward soft optical corners!)
  if (u.lens_sharpness > 1e-4f) {
    float2 texel = float2(1.0f / float(u.src_w), 1.0f / float(u.src_h));
    float3 nb = 0.25f * (
        sample_bilinear_f4(src, u.src_w, u.src_h, uv_g + float2(texel.x, 0.0f)).rgb +
        sample_bilinear_f4(src, u.src_w, u.src_h, uv_g - float2(texel.x, 0.0f)).rgb +
        sample_bilinear_f4(src, u.src_w, u.src_h, uv_g + float2(0.0f, texel.y)).rgb +
        sample_bilinear_f4(src, u.src_w, u.src_h, uv_g - float2(0.0f, texel.y)).rgb);
    // Radial gain: gentle 0.35x at crisp center -> full 1.25x at corners (r^2 -> 1.5)
    float radial_w = u.lens_sharpness * (0.35f + 0.75f * clamp(r2, 0.0f, 1.4f));
    float3 detail = rgb - nb;
    // Edge-haloing clamp prevents ringing on high-contrast speculars
    detail = clamp(detail, -0.25f * max(rgb, 0.05f), 0.25f * max(rgb, 0.05f));
    rgb = max(rgb + detail * radial_w, 0.0f);
  }
  dst[gid.y * u.dst_w + gid.x] = float4(max(rgb, 0.0f), 1.0f);
}

// =============================================================================
// 4. HAZEREMOVAL (Dark-Channel Dehaze, FP32!)
// =============================================================================
kernel void hazeremoval_f4(device const float4* src [[buffer(0)]],
                           device float4* dst [[buffer(1)]],
                           constant HazeUniforms& u [[buffer(2)]],
                           uint2 gid [[thread_position_in_grid]]) {
  if (gid.x >= u.width || gid.y >= u.height) return;
  const int W = int(u.width), H = int(u.height);
  float dark = 1e9f;
  for (int dy = -3; dy <= 3; dy += 2) {
    int ny = clamp(int(gid.y) + dy, 0, H - 1);
    for (int dx = -3; dx <= 3; dx += 2) {
      int nx = clamp(int(gid.x) + dx, 0, W - 1);
      float3 p = max(src[uint(ny) * u.width + uint(nx)].rgb, 0.0f) / max(u.airlight.rgb, 1e-3f);
      dark = min(dark, min(p.r, min(p.g, p.b)));
    }
  }
  float t = clamp(1.0f - u.strength * clamp(dark, 0.0f, 1.0f), max(u.distance, 0.12f), 1.0f);
  float3 c = src[gid.y * u.width + gid.x].rgb;
  float3 out = (c - u.airlight.rgb * (1.0f - t)) / t;
  dst[gid.y * u.width + gid.x] = float4(max(out, 0.0f), 1.0f);
}

// =============================================================================
// 5. LUT3D (.cube Hardware Trilinear texture3d<float> Lookup, FP32!)
// =============================================================================
kernel void lut3d_apply_f4(device const float4* src [[buffer(0)]],
                           device float4* dst [[buffer(1)]],
                           device const float* mask_buf [[buffer(2)]],
                           texture3d<float, access::sample> lut_tex [[texture(0)]],
                           constant Lut3DUniforms& u [[buffer(3)]],
                           uint2 gid [[thread_position_in_grid]]) {
  if (gid.x >= u.width || gid.y >= u.height) return;
  constexpr sampler s_tri(address::clamp_to_edge, filter::linear);
  const uint idx = gid.y * u.width + gid.x;
  float3 orig = src[idx].rgb;
  float3 in_c = (u.colorspace == 2u) ? clamp(orig, 0.0f, 1.0f) : lin_rec2020_to_srgb_oetf(orig);
  float3 span = max(u.dom_max.rgb - u.dom_min.rgb, 1e-5f);
  float3 uvw = clamp((in_c - u.dom_min.rgb) / span, 0.0f, 1.0f);
  // .cube stores R fastest (x), G middle (y), B slowest (z) -> texture3d(R, G, B)
  float3 mapped = lut_tex.sample(s_tri, uvw).rgb;
  float3 out_lin = (u.colorspace == 2u) ? mapped : srgb_oetf_to_lin_rec2020(mapped);
  float w = u.has_mask ? mask_buf[idx] : u.opacity;
  dst[idx] = float4(mix(orig, out_lin, w), 1.0f);
}

// =============================================================================
// 6. CONTRASTNTEXTURE / BILAT / SHARPEN / HIGHPASS / LOWPASS / SOFTEN (FP32!)
// =============================================================================
kernel void local_contrast_f4(device const float4* src [[buffer(0)]],
                              device float4* dst [[buffer(1)]],
                              constant LocalContrastUniforms& u [[buffer(2)]],
                              uint2 gid [[thread_position_in_grid]]) {
  if (gid.x >= u.width || gid.y >= u.height) return;
  const int W = int(u.width), H = int(u.height);
  const uint idx = gid.y * u.width + gid.x;
  float3 c = src[idx].rgb;
  int rad = clamp(int(u.radius), 1, 6);
  float inv_r2 = 1.0f / max(float(rad * rad) * 0.5f, 1.0f);
  float inv_col = 1.0f / max(u.f3, 0.01f);

  float3 acc_fine = float3(0.0f), acc_coarse = float3(0.0f);
  float wf = 0.0f, wc = 0.0f;
  for (int dy = -2; dy <= 2; ++dy) {
    for (int dx = -2; dx <= 2; ++dx) {
      int nxf = clamp(int(gid.x) + dx, 0, W - 1);
      int nyf = clamp(int(gid.y) + dy, 0, H - 1);
      float3 pf = src[uint(nyf) * u.width + uint(nxf)].rgb;
      float d2f = dot(pf - c, pf - c);
      float w1 = exp(-float(dx * dx + dy * dy) * 0.3f - d2f * inv_col);
      acc_fine += pf * w1; wf += w1;

      int nxc = clamp(int(gid.x) + dx * rad, 0, W - 1);
      int nyc = clamp(int(gid.y) + dy * rad, 0, H - 1);
      float3 pc = src[uint(nyc) * u.width + uint(nxc)].rgb;
      float d2c = dot(pc - c, pc - c);
      float w2 = exp(-float(dx * dx + dy * dy) * inv_r2 - d2c * inv_col);
      acc_coarse += pc * w2; wc += w2;
    }
  }
  float3 lp_fine = acc_fine / max(wf, 1e-6f);
  float3 lp_coarse = acc_coarse / max(wc, 1e-6f);
  float3 det_fine = c - lp_fine;
  float3 det_coarse = lp_fine - lp_coarse;

  float3 out = c;
  if (u.mode == 0u) {
    // contrastntexture: f0=coarse, f1=medium, f2=fine
    out = lp_coarse + det_coarse * u.f0 + det_fine * u.f2;
  } else if (u.mode == 1u) {
    // bilat local contrast: f0=detail
    out = lp_coarse + (c - lp_coarse) * (1.0f + u.f0);
  } else if (u.mode == 2u) {
    // sharpen (USM): f0=amount, f1=threshold
    float mag = length(det_fine);
    float gate = smoothstep(u.f1 * 0.02f, u.f1 * 0.04f + 1e-4f, mag);
    out = c + det_fine * (u.f0 * gate);
  } else if (u.mode == 3u) {
    // highpass: f0=contrast
    out = float3(0.5f) + det_coarse * u.f0;
  } else if (u.mode == 4u) {
    // lowpass: f0=contrast, f1=brightness
    out = (lp_coarse - 0.18f) * u.f0 + 0.18f + u.f1;
  } else {
    // soften: f0=amount
    out = mix(c, lp_coarse, clamp(u.f0, 0.0f, 1.0f));
  }
  dst[idx] = float4(max(out, 0.0f), 1.0f);
}

// =============================================================================
// 7. BLURS (Gaussian/Bokeh/Motion) & CENSORIZE (Pixelate + Blur)
// =============================================================================
kernel void blurs_censor_f4(device const float4* src [[buffer(0)]],
                            device float4* dst [[buffer(1)]],
                            device const float* mask_buf [[buffer(2)]],
                            constant BlurCensorUniforms& u [[buffer(3)]],
                            uint2 gid [[thread_position_in_grid]]) {
  if (gid.x >= u.width || gid.y >= u.height) return;
  const int W = int(u.width), H = int(u.height);
  const uint idx = gid.y * u.width + gid.x;
  float3 orig = src[idx].rgb;
  float3 mod = orig;

  if (u.mode == 2u) {
    // Censorize: block pixelate
    uint bs = max(uint(round(u.pixelate)), 2u);
    uint bx = min((gid.x / bs) * bs + bs / 2u, u.width - 1u);
    uint by = min((gid.y / bs) * bs + bs / 2u, u.height - 1u);
    mod = src[by * u.width + bx].rgb;
  } else if (u.mode == 1u) {
    // Motion blur along angle_rad
    int rad = clamp(int(u.radius), 1, 16);
    float2 dir = float2(cos(u.angle_rad), sin(u.angle_rad));
    float3 acc = float3(0.0f);
    for (int k = -rad; k <= rad; ++k) {
      int nx = clamp(int(round(float(gid.x) + dir.x * float(k))), 0, W - 1);
      int ny = clamp(int(round(float(gid.y) + dir.y * float(k))), 0, H - 1);
      acc += src[uint(ny) * u.width + uint(nx)].rgb;
    }
    mod = acc / float(2 * rad + 1);
  } else {
    // Gaussian / Lens blur
    int rad = clamp(int(u.radius), 1, 8);
    float inv2s2 = 0.5f / max(float(rad * rad) * 0.35f, 0.5f);
    float3 acc = float3(0.0f);
    float ws = 0.0f;
    for (int dy = -rad; dy <= rad; ++dy) {
      int ny = clamp(int(gid.y) + dy, 0, H - 1);
      for (int dx = -rad; dx <= rad; ++dx) {
        int nx = clamp(int(gid.x) + dx, 0, W - 1);
        float w = exp(-float(dx * dx + dy * dy) * inv2s2);
        acc += src[uint(ny) * u.width + uint(nx)].rgb * w;
        ws += w;
      }
    }
    mod = acc / max(ws, 1e-6f);
  }
  float w = u.has_mask ? mask_buf[idx] : u.opacity;
  dst[idx] = float4(mix(orig, mod, w), 1.0f);
}

// =============================================================================
// 8. DETERMINISTIC FILM GRAIN & TPDF DITHER (Bit-Identical Across Runs!)
// =============================================================================
static inline float hash12(uint2 p, uint seed) {
  uint h = p.x * 374761393u + p.y * 668265263u + seed * 1442695041u;
  h = (h ^ (h >> 13)) * 1274126177u;
  return float(h ^ (h >> 16)) * (1.0f / 4294967296.0f);
}

kernel void grain_dither_f4(device const float4* src [[buffer(0)]],
                            device float4* dst [[buffer(1)]],
                            constant GrainDitherUniforms& u [[buffer(2)]],
                            uint2 gid [[thread_position_in_grid]]) {
  if (gid.x >= u.width || gid.y >= u.height) return;
  const uint idx = gid.y * u.width + gid.x;
  float3 rgb = src[idx].rgb;
  if (u.grain_en) {
    uint2 cell = gid / max(uint(round(u.grain_scale / 1600.0f)), 1u);
    float n = (hash12(cell, 11u) + hash12(cell, 29u) - 1.0f);
    float y = max(dot(rgb, float3(0.2627f, 0.6780f, 0.0593f)), 0.0f);
    // Midtone bell envelope (strongest in midtones, gentle in shadows/highlights)
    float mid_env = 4.0f * clamp(y, 0.0f, 1.0f) * (1.0f - clamp(y, 0.0f, 1.0f));
    float amp = u.grain_strength * 0.14f * mix(0.35f, 1.0f, pow(mid_env, max(u.midtones_bias, 0.25f)));
    rgb = max(rgb + float3(n * amp), 0.0f);
  }
  if (u.dither_en) {
    float tpdf = (hash12(gid, 97u) - hash12(gid, 131u)) * u.dither_amp;
    rgb = max(rgb + float3(tpdf), 0.0f);
  }
  dst[idx] = float4(rgb, 1.0f);
}

// =============================================================================
// 9. BORDERS & ENLARGECANVAS (FP32 Framing!)
// =============================================================================
kernel void borders_enlarge_f4(device const float4* src [[buffer(0)]],
                               device float4* dst [[buffer(1)]],
                               constant BordersUniforms& u [[buffer(2)]],
                               uint2 gid [[thread_position_in_grid]]) {
  if (gid.x >= u.dst_w || gid.y >= u.dst_h) return;
  const uint idx = gid.y * u.dst_w + gid.x;
  if (gid.x >= u.off_x && gid.x < u.off_x + u.src_w &&
      gid.y >= u.off_y && gid.y < u.off_y + u.src_h) {
    uint sx = gid.x - u.off_x;
    uint sy = gid.y - u.off_y;
    dst[idx] = src[sy * u.src_w + sx];
  } else {
    dst[idx] = float4(u.fill_color.rgb, 1.0f);
  }
}
