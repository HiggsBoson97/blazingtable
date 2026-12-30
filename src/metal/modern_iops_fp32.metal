#include "pointwise_math.h"

// =============================================================================
// Blazingtable v0.9.4 — Complete Modern Spatial/Geo/LUT FP32 Kernels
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
// 3. ASHIFT (3x3 Perspective Homography) + NATIVE LENS (16-tap Catmull-Rom + Radial Multi-Scale Sharpen)
// =============================================================================
static inline float4 catmull_weights(float t) {
  float t2 = t * t;
  float t3 = t2 * t;
  return float4(
      -0.5f * t + t2 - 0.5f * t3,
      1.0f - 2.5f * t2 + 1.5f * t3,
      0.5f * t + 2.0f * t2 - 1.5f * t3,
      -0.5f * t2 + 0.5f * t3);
}

static inline float4 sample_catmull_rom_f4(device const float4* src, uint w, uint h, float2 uv) {
  if (uv.x < 0.0f || uv.x > 1.0f || uv.y < 0.0f || uv.y > 1.0f) return float4(0.0f, 0.0f, 0.0f, 1.0f);
  float sx = clamp(uv.x * float(w) - 0.5f, 0.0f, float(w - 1u));
  float sy = clamp(uv.y * float(h) - 0.5f, 0.0f, float(h - 1u));
  int ix = int(floor(sx));
  int iy = int(floor(sy));
  float4 wx = catmull_weights(sx - float(ix));
  float4 wy = catmull_weights(sy - float(iy));
  int max_x = int(w) - 1;
  int max_y = int(h) - 1;
  float4 acc = float4(0.0f);
  for (int dy = -1; dy <= 2; ++dy) {
    uint yy = uint(clamp(iy + dy, 0, max_y));
    float4 row_acc = float4(0.0f);
    for (int dx = -1; dx <= 2; ++dx) {
      uint xx = uint(clamp(ix + dx, 0, max_x));
      row_acc += src[yy * w + xx] * wx[dx + 1];
    }
    acc += row_acc * wy[dy + 1];
  }
  return float4(max(acc.rgb, 0.0f), 1.0f);
}

kernel void ashift_lens_warp_f4(device const float4* src [[buffer(0)]],
                                device float4* dst [[buffer(1)]],
                                constant AShiftLensUniforms& u [[buffer(2)]],
                                uint2 gid [[thread_position_in_grid]]) {
  if (gid.x >= u.dst_w || gid.y >= u.dst_h) return;
  float2 uv = (float2(gid) + 0.5f) / float2(float(u.dst_w), float(u.dst_h));
  float2 p = uv * 2.0f - 1.0f;
  float r2_out = dot(p, p);

  const bool is_identity_geo =
      (u.src_w == u.dst_w && u.src_h == u.dst_h) &&
      fabs(u.k1) < 1e-6f && fabs(u.k2) < 1e-6f &&
      fabs(u.tca_r - 1.0f) < 1e-6f && fabs(u.tca_b - 1.0f) < 1e-6f &&
      fabs(u.par - 1.0f) < 1e-6f &&
      fabs(u.h_row0.x - 1.0f) < 1e-6f && fabs(u.h_row0.y) < 1e-6f && fabs(u.h_row0.z) < 1e-6f &&
      fabs(u.h_row1.x) < 1e-6f && fabs(u.h_row1.y - 1.0f) < 1e-6f && fabs(u.h_row1.z) < 1e-6f &&
      fabs(u.h_row2.x) < 1e-6f && fabs(u.h_row2.y) < 1e-6f && fabs(u.h_row2.z - 1.0f) < 1e-6f;

  float3 rgb;
  float r2 = r2_out;
  if (is_identity_geo) {
    rgb = src[gid.y * u.src_w + gid.x].rgb;
  } else {
    p.x *= u.par;
    float3 hp = float3(dot(u.h_row0.xyz, float3(p, 1.0f)),
                       dot(u.h_row1.xyz, float3(p, 1.0f)),
                       dot(u.h_row2.xyz, float3(p, 1.0f)));
    float2 q = hp.xy / max(fabs(hp.z), 1e-5f) * sign(hp.z);
    r2 = dot(q, q);
    float dist = 1.0f + u.k1 * r2 + u.k2 * r2 * r2;
    float2 q_g = q * dist;
    float2 q_r = q_g * u.tca_r;
    float2 q_b = q_g * u.tca_b;
    float2 uv_g = q_g * 0.5f + 0.5f;
    if (fabs(u.tca_r - 1.0f) > 1e-5f || fabs(u.tca_b - 1.0f) > 1e-5f) {
      rgb.r = sample_catmull_rom_f4(src, u.src_w, u.src_h, q_r * 0.5f + 0.5f).r;
      rgb.g = sample_catmull_rom_f4(src, u.src_w, u.src_h, uv_g).g;
      rgb.b = sample_catmull_rom_f4(src, u.src_w, u.src_h, q_b * 0.5f + 0.5f).b;
    } else {
      rgb = sample_catmull_rom_f4(src, u.src_w, u.src_h, uv_g).rgb;
    }
  }
  if (fabs(u.vig_corr) > 1e-5f) {
    rgb *= max(0.1f, 1.0f + u.vig_corr * r2);
  }
  dst[gid.y * u.dst_w + gid.x] = float4(max(rgb, 0.0f), 1.0f);
}

// 2-Pass Separable Multi-Scale Luminance Radial Optical Deconvolution / USM (sigma=1.35 + 2.85 px)
// with Adaptive Noise-Floor Coring & 5x5 Local Anti-Halo Clamping (<1% overshoot, zero color fringe)
static inline float rec2020_y(float3 rgb) {
  return dot(max(rgb, 0.0f), float3(0.2627f, 0.6780f, 0.0593f));
}

kernel void lens_radial_blur_h_f4(device const float4* src [[buffer(0)]],
                                  device float4* tmp_luma [[buffer(1)]],
                                  constant LensSharpUniforms& u [[buffer(2)]],
                                  uint2 gid [[thread_position_in_grid]]) {
  if (gid.x >= u.width || gid.y >= u.height) return;
  const int w = int(u.width);
  const uint row = gid.y * u.width;
  const int x = int(gid.x);

  // Fine Gaussian sigma = 1.35 px (radius 4)
  constexpr float wf[5] = {0.2957f, 0.2248f, 0.0989f, 0.0252f, 0.0037f};
  // Coarse Gaussian sigma = 2.85 px (radius 7)
  constexpr float wc[8] = {0.1404f, 0.1320f, 0.1098f, 0.0807f, 0.0525f, 0.0302f, 0.0154f, 0.0069f};

  float y0 = rec2020_y(src[row + gid.x].rgb);
  float yf = y0 * wf[0];
  float yc = y0 * wc[0];
  for (int k = 1; k <= 7; ++k) {
    int xl = max(0, x - k);
    int xr = min(w - 1, x + k);
    float ys = rec2020_y(src[row + uint(xl)].rgb) + rec2020_y(src[row + uint(xr)].rgb);
    if (k <= 4) yf += ys * wf[k];
    yc += ys * wc[k];
  }
  tmp_luma[row + gid.x] = float4(y0, yf, yc, 1.0f);
}

kernel void lens_radial_sharpen_v_f4(device const float4* src [[buffer(0)]],
                                     device const float4* tmp_luma [[buffer(1)]],
                                     device float4* dst [[buffer(2)]],
                                     constant LensSharpUniforms& u [[buffer(3)]],
                                     uint2 gid [[thread_position_in_grid]]) {
  if (gid.x >= u.width || gid.y >= u.height) return;
  const int h = int(u.height);
  const int w = int(u.width);
  const int x = int(gid.x);
  const int y = int(gid.y);
  const uint idx = gid.y * u.width + gid.x;

  constexpr float wf[5] = {0.2957f, 0.2248f, 0.0989f, 0.0252f, 0.0037f};
  constexpr float wc[8] = {0.1404f, 0.1320f, 0.1098f, 0.0807f, 0.0525f, 0.0302f, 0.0154f, 0.0069f};

  float4 c_tmp = tmp_luma[idx];
  float y_orig = c_tmp.x;
  float yf = c_tmp.y * wf[0];
  float yc = c_tmp.z * wc[0];
  for (int k = 1; k <= 7; ++k) {
    uint yu = uint(max(0, y - k)) * u.width + gid.x;
    uint yd = uint(min(h - 1, y + k)) * u.width + gid.x;
    float4 tu = tmp_luma[yu];
    float4 td = tmp_luma[yd];
    if (k <= 4) yf += (tu.y + td.y) * wf[k];
    yc += (tu.z + td.z) * wc[k];
  }

  // 5x5 local luminance bounds for strict anti-halo clamping (<1% overshoot on optical edges!)
  float y_min5 = y_orig;
  float y_max5 = y_orig;
  for (int dy = -2; dy <= 2; ++dy) {
    uint yy = uint(clamp(y + dy, 0, h - 1)) * u.width;
    for (int dx = -2; dx <= 2; ++dx) {
      float yv = tmp_luma[yy + uint(clamp(x + dx, 0, w - 1))].x;
      y_min5 = min(y_min5, yv);
      y_max5 = max(y_max5, yv);
    }
  }

  float d_fine = y_orig - yf;
  float d_coarse = yf - yc;
  float detail = 0.55f * d_fine + 0.45f * d_coarse;

  // Adaptive photon-shot + readout noise floor coring (preserves clean bokeh & smooth sky!)
  float noise_floor = 0.0055f + 0.014f * sqrt(max(y_orig, 0.0f));
  float edge_energy = fabs(d_fine) + 0.90f * fabs(d_coarse);
  float core_w = smoothstep(noise_floor, noise_floor * 2.6f, edge_energy);

  // Radial optical weighting: gentle at crisp center, strong optical deconvolution in corners
  float2 uv = (float2(gid) + 0.5f) / float2(float(u.width), float(u.height));
  float2 p = uv * 2.0f - 1.0f;
  float r2 = dot(p, p);
  float radial_gain = u.strength * (0.20f + 2.15f * smoothstep(0.06f, 1.45f, r2));

  float y_sharp = y_orig + detail * radial_gain * core_w;
  float span5 = max(y_max5 - y_min5, 1e-4f);
  float overshoot = 0.0015f * span5;
  y_sharp = clamp(y_sharp, max(0.0f, y_min5 - overshoot), y_max5 + overshoot);

  float3 rgb = max(src[idx].rgb, 0.0f);
  float scale = (y_orig > 1e-5f) ? (y_sharp / y_orig) : 1.0f;
  dst[idx] = float4(max(rgb * scale, 0.0f), 1.0f);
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
    // bilat: f0=detail, f1=midtone fulcrum, f2=sigma_r (range), f3=sigma_s (spatial)
    //
    // Real joint spatial/range bilateral filter. sigma_r gates which neighbours
    // count as "same tone" (edge preservation), sigma_s sets the spatial support,
    // and the midtone fulcrum weights where the recovered detail lands so that a
    // low-ISO shot is never shadow-crushed. The detail control is applied as a
    // gain on the true base/detail split, never as a raw neighbourhood average.
    const float sig_s = clamp(u.f3, 0.25f, 12.0f);
    const float sig_r = clamp(u.f2, 0.01f, 4.0f);
    const int rs = clamp(int(ceil(2.0f * sig_s)), 1, 12);
    const float inv2ss = 1.0f / (2.0f * sig_s * sig_s);
    const float inv2sr = 1.0f / (2.0f * sig_r * sig_r);
    float3 bacc = float3(0.0f);
    float bw = 0.0f;
    for (int dy = -rs; dy <= rs; ++dy) {
      int ny = clamp(int(gid.y) + dy, 0, H - 1);
      for (int dx = -rs; dx <= rs; ++dx) {
        int nx = clamp(int(gid.x) + dx, 0, W - 1);
        float3 p = src[uint(ny) * u.width + uint(nx)].rgb;
        float3 d = p - c;
        float ws = exp(-float(dx * dx + dy * dy) * inv2ss);
        float wr = exp(-dot(d, d) * inv2sr);
        float w = ws * wr + 1e-8f;
        bacc += p * w; bw += w;
      }
    }
    float3 base = bacc / max(bw, 1e-6f);
    // Two distinct bilat responses, selected by `mode` (carried in u.radius here
    // because the laplacian radius has no meaning for a bilateral base):
    //   mode 1 (default) = fulcrum-weighted detail return: the midtone fulcrum
    //            protects shadows, which is what a hand-held high-ISO shot wants.
    //   mode 2 = plain bilateral detail boost: identical range-gated base, no
    //            fulcrum gate, so detail is returned evenly across the range.
    if (u.radius >= 2u) {
      out = clamp(c + (c - base) * u.f0, 0.0f, 4.0f);
    } else {
      // Midtone fulcrum: 0 protects shadows, 1 protects highlights. Default 0.2
      // keeps hand-held high-ISO shots from crushing blacks.
      const float fulcrum = clamp(u.f1, 0.0f, 1.0f);
      const float lum = dot(clamp(c, 0.0f, 1.0f), float3(0.2126f, 0.7152f, 0.0722f));
      const float lo = fulcrum * 0.5f;
      const float hi = max(lo + 0.05f, fulcrum * 2.0f);
      const float gate = smoothstep(lo, hi, lum);
      const float gain = 1.0f + u.f0 * mix(1.0f - fulcrum, 1.0f + fulcrum, gate);
      out = clamp(base + (c - base) * gain, 0.0f, 4.0f);
    }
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

// WHY: range-guided separable bilateral — two 25-tap passes instead of 625
// WHY: gated taps. The exact 2D joint bilateral needs one exp2 + one dot per
// WHY: tap, 625 gated
// WHY: taps per output pixel, and measured 67% of a 24 MP render. The 2D range
// WHY: gate does not factor across the two image axes, so the filter is split:
// WHY:   pass 1 (u.mode == 1) filters each row against its own centre pixel and
// WHY:          stores the gated row ratio;
// WHY:   pass 2 (u.mode == 2) filters those row ratios down each column, gated
// WHY:          by the raw column pixel, then applies the unchanged transfer.
// WHY: What survives is the second-order within-row deviation times the column
// WHY: colour step; the spatial Gaussian, range sigma and detail/fulcrum finish
// WHY: stay identical to the brute-force pass. Pass selection rides in u.mode
// WHY: because LocalContrastUniforms is ABI-locked at 32 bytes and bilat never
// WHY: used that slot; src/hip/modern_iops_fp32.hip mirrors every constant.
static inline float4 bilat_finish_px(float3 c, float3 bacc, float bw, constant LocalContrastUniforms& u) {
  const float3 base = bacc / max(bw, 1e-6f);
  float3 out;
  if (u.radius >= 2u) {
    out = clamp(c + (c - base) * u.f0, 0.0f, 4.0f);
  } else {
    const float fulcrum = clamp(u.f1, 0.0f, 1.0f);
    const float lum = dot(clamp(c, 0.0f, 1.0f), float3(0.2126f, 0.7152f, 0.0722f));
    const float lo = fulcrum * 0.5f;
    const float hi = max(lo + 0.05f, fulcrum * 2.0f);
    const float gate = smoothstep(lo, hi, lum);
    const float gain = 1.0f + u.f0 * mix(1.0f - fulcrum, 1.0f + fulcrum, gate);
    out = clamp(base + (c - base) * gain, 0.0f, 4.0f);
  }
  return float4(max(out, 0.0f), 1.0f);
}

/// Row-filter pair: the gated row mean of pixels cx and cx+1 at virtual row vrow.
/// Both pixels share every loaded tap, and the tap order, spatial/range exponents
/// and clamp bounds match u.mode 1 one for one.
struct BilatRowPair {
  float4 lo;
  float4 hi;
};

static inline BilatRowPair bilat_row_pair(device const float4* src, uint width, int W, int H,
                                          int vrow, int cx, int rs, float inv2ss_l2,
                                          float inv2sr_l2) {
  const int ry = clamp(vrow, 0, H - 1);
  const uint rrow = uint(ry) * width;
  const int cx1 = min(cx + 1, W - 1);
  const float3 c0 = src[rrow + uint(cx)].rgb;
  const float3 c1 = src[rrow + uint(cx1)].rgb;
  float3 a0 = float3(0.0f), a1 = float3(0.0f);
  float w0 = 0.0f, w1 = 0.0f;
  if (cx >= rs && cx + rs + 1 < W) {
    const float rs2 = float(rs * rs) * inv2ss_l2;
    device const float4* rp = src + rrow + uint(cx - rs);
    {
      const float3 p = rp[0].rgb;
      const float3 d = p - c0;
      const float k = exp2(-rs2 - dot(d, d) * inv2sr_l2);
      a0 += p * k; w0 += k;
    }
    rp += 1u;
    for (int sx = -rs + 1; sx <= rs + 1; ++sx, rp += 1u) {
      const float3 p = rp[0].rgb;
      const float ndx1 = -float((sx - 1) * (sx - 1)) * inv2ss_l2;
      const float3 d1 = p - c1;
      const float k1 = exp2(ndx1 - dot(d1, d1) * inv2sr_l2);
      a1 += p * k1; w1 += k1;
      if (sx <= rs) {
        const float ndx0 = -float(sx * sx) * inv2ss_l2;
        const float3 d0 = p - c0;
        const float k0 = exp2(ndx0 - dot(d0, d0) * inv2sr_l2);
        a0 += p * k0; w0 += k0;
      }
    }
  } else {
    for (int dx = -rs; dx <= rs + 1; ++dx) {
      const float3 p = src[rrow + uint(clamp(cx + dx, 0, W - 1))].rgb;
      if (dx <= rs) {
        const float3 d0 = p - c0;
        const float k0 = exp2(-float(dx * dx) * inv2ss_l2 - dot(d0, d0) * inv2sr_l2);
        a0 += p * k0; w0 += k0;
      }
      if (dx >= -rs + 1) {
        const float3 d1 = p - c1;
        const float k1 = exp2(-float((dx - 1) * (dx - 1)) * inv2ss_l2 - dot(d1, d1) * inv2sr_l2);
        a1 += p * k1; w1 += k1;
      }
    }
  }
  BilatRowPair out;
  out.lo = float4(a0 / max(w0, 1e-6f), 1.0f);
  out.hi = float4(a1 / max(w1, 1e-6f), 1.0f);
  return out;
}

/// bilat_l1_1x2_f4 — range-guided separable bilateral, unit-stride coalesced.
/// u.mode 1 = row pass, u.mode 2 = column pass: both tile a 1x2 pixel pair per
/// thread (columns on the row pass, rows on the column pass) so one loaded tap
/// feeds two output pixels. u.mode > 2 runs the fused tiled path, which keeps the
/// row-filter rows of a 32x32 tile in threadgroup memory instead of staging a
/// full-resolution plane between two passes.
/// src = working-space frame, mid = row-ratio staging plane, dst = result.
/// HW: the fused path dispatches 32x16 threadgroups over 32x32 tiles and reads
/// HW: gpos/ti for the tile origin and the thread's slot in it, tpg for the
/// HW: threadgroup shape guard and ntg for the row-block count.
kernel void bilat_l1_1x2_f4(device const float4* src [[buffer(0)]],
                            device const float4* mid [[buffer(1)]],
                            device float4* dst [[buffer(2)]],
                            constant LocalContrastUniforms& u [[buffer(3)]],
                            uint2 gid [[thread_position_in_grid]],
                            uint2 gpos [[threadgroup_position_in_grid]],
                            uint2 tpg [[threads_per_threadgroup]],
                            uint2 ntg [[threadgroups_per_grid]],
                            uint ti [[thread_index_in_threadgroup]]) {
  const uint gx = gid.x;
  const int W = int(u.width), H = int(u.height);
  const float sig_s = clamp(u.f3, 0.25f, 12.0f), sig_r = clamp(u.f2, 0.01f, 4.0f);
  const int rs = clamp(int(ceil(2.0f * sig_s)), 1, 12);
  constexpr float kLog2E = 1.4426950408889634f;
  const float inv2ss_l2 = kLog2E / (2.0f * sig_s * sig_s);
  const float inv2sr_l2 = kLog2E / (2.0f * sig_r * sig_r);
  constexpr int kTileW = 32;
  constexpr int kTileH = 32;
  constexpr int kTileRows = kTileH + 24;
  threadgroup float4 m_ring[kTileRows * kTileW];
  if (u.mode <= 1u) {
    const uint gy = gid.y;
    const uint gx0 = gx * 2u;
    if (gx0 >= u.width || gy >= u.height) return;
    const uint gx1 = min(gx0 + 1u, u.width - 1u);
    const uint row = gy * u.width;
    const float3 c0 = src[row + gx0].rgb;
    const float3 c1 = src[row + gx1].rgb;
    float3 a0 = float3(0.0f), a1 = float3(0.0f);
    float w0 = 0.0f, w1 = 0.0f;
    if (int(gx0) >= rs && int(gx0) + rs + 1 < W) {
      const float rs2 = float(rs * rs) * inv2ss_l2;
      device const float4* rp = src + row + (gx0 - uint(rs));
      {
        const float3 p = rp[0].rgb;
        const float3 d = p - c0;
        const float k = exp2(-rs2 - dot(d, d) * inv2sr_l2);
        a0 += p * k; w0 += k;
      }
      rp += 1u;
      for (int sx = -rs + 1; sx <= rs + 1; ++sx, rp += 1u) {
        const float3 p = rp[0].rgb;
        const float ndx1 = -float((sx - 1) * (sx - 1)) * inv2ss_l2;
        const float3 d1 = p - c1;
        const float k1 = exp2(ndx1 - dot(d1, d1) * inv2sr_l2);
        a1 += p * k1; w1 += k1;
        if (sx <= rs) {
          const float ndx0 = -float(sx * sx) * inv2ss_l2;
          const float3 d0 = p - c0;
          const float k0 = exp2(ndx0 - dot(d0, d0) * inv2sr_l2);
          a0 += p * k0; w0 += k0;
        }
      }
    } else {
      for (int dx = -rs; dx <= rs + 1; ++dx) {
        const float3 p = src[row + uint(clamp(int(gx0) + dx, 0, W - 1))].rgb;
        if (dx <= rs) {
          const float3 d0 = p - c0;
          const float k0 = exp2(-float(dx * dx) * inv2ss_l2 - dot(d0, d0) * inv2sr_l2);
          a0 += p * k0; w0 += k0;
        }
        if (dx >= -rs + 1) {
          const float3 d1 = p - c1;
          const float k1 = exp2(-float((dx - 1) * (dx - 1)) * inv2ss_l2 - dot(d1, d1) * inv2sr_l2);
          a1 += p * k1; w1 += k1;
        }
      }
    }
    dst[row + gx0] = float4(a0 / max(w0, 1e-6f), 1.0f);
    if (gx0 + 1u < u.width) dst[row + gx1] = float4(a1 / max(w1, 1e-6f), 1.0f);
    return;
  }
  if (u.mode > 2u) {
    // WHY: P29-C — the two-pass path staged a full-resolution float4 row plane
    // WHY: (387.8 MB at 24.24 MP) and read src twice, so DRAM traffic was five
    // WHY: planes (1.94 GB, 23.83 ms). This tile keeps the row-filter rows of its
    // WHY: columns in a 56-row threadgroup ring (kTileH + 2rs), so src is read once
    // WHY: and dst written once. Every tap order, spatial/range exponent, clamp
    // WHY: bound and bilat_finish_px is unchanged, so the result matches the
    // WHY: two-pass path tap for tap.
    // HW: 32x16 threads hold one 32x32 chunk; a block walks as many chunks as its
    // HW: row slice needs and refills only the kTileH rows that scrolled out of
    // HW: the ring. The slice comes from the grid's y extent, so no host/kernel
    // HW: chunk count can drift, and a wrong threadgroup shape bails out.
    if (int(tpg.x) != kTileW || int(tpg.y) != kTileH / 2) return;
    const int tx = int(ti) % kTileW;
    const int ty = int(ti) / kTileW;
    const int x0 = int(gpos.x) * kTileW;
    const int nblocks = int(ntg.y);
    const int chunks = max(1, (H + nblocks * kTileH - 1) / (nblocks * kTileH));
    const int block_y = int(gpos.y) * kTileH * chunks;
    const int pairs = kTileW / 2;
    const int stride = kTileW * kTileH / 2;
    if (block_y < H) {
      for (int t = int(ti); t < (kTileH + 2 * rs) * pairs; t += stride) {
        const int row_local = t / pairs;
        const int cpair = t - row_local * pairs;
        const int vrow = block_y - rs + row_local;
        const int cx = x0 + 2 * cpair;
        if (cx < W) {
          const BilatRowPair pr = bilat_row_pair(src, u.width, W, H, vrow, cx, rs, inv2ss_l2, inv2sr_l2);
          const int slot = (vrow + kTileRows) % kTileRows;
          m_ring[slot * kTileW + 2 * cpair] = pr.lo;
          if (cx + 1 < W) m_ring[slot * kTileW + 2 * cpair + 1] = pr.hi;
        }
      }
      for (int chunk = 0; chunk < chunks; ++chunk) {
        const int chunk_y = block_y + chunk * kTileH;
        if (chunk > 0 && chunk_y < H) {
          const int row_local = int(ti) / pairs;
          const int cpair = int(ti) - row_local * pairs;
          const int vrow = chunk_y + rs + row_local;
          const int cx = x0 + 2 * cpair;
          if (cx < W) {
            const BilatRowPair pr = bilat_row_pair(src, u.width, W, H, vrow, cx, rs, inv2ss_l2, inv2sr_l2);
            const int slot = (vrow + kTileRows) % kTileRows;
            m_ring[slot * kTileW + 2 * cpair] = pr.lo;
            if (cx + 1 < W) m_ring[slot * kTileW + 2 * cpair + 1] = pr.hi;
          }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (chunk_y < H) {
          const int col = x0 + tx;
          const int ya = chunk_y + 2 * ty;
          if (col < W && ya < H) {
            const int yb = min(ya + 1, H - 1);
            const uint orow = uint(ya) * u.width;
            const float3 c0 = src[orow + uint(col)].rgb;
            const float3 c1 = src[uint(yb) * u.width + uint(col)].rgb;
            float3 b0 = float3(0.0f), b1 = float3(0.0f);
            float w0 = 0.0f, w1 = 0.0f;
            int slot = (ya - rs + kTileRows) % kTileRows;
            if (ya >= rs && ya + rs + 1 < H) {
              const float rs2 = float(rs * rs) * inv2ss_l2;
              {
                const float3 m = m_ring[slot * kTileW + tx].rgb;
                const float3 v = src[uint(ya - rs) * u.width + uint(col)].rgb;
                const float3 d = v - c0;
                const float k = exp2(-rs2 - dot(d, d) * inv2sr_l2);
                b0 += m * k; w0 += k;
              }
              slot += 1;
              if (slot >= kTileRows) slot -= kTileRows;
              for (int sy = -rs + 1; sy <= rs + 1; ++sy) {
                const float3 v = src[uint(ya + sy) * u.width + uint(col)].rgb;
                const float3 m = m_ring[slot * kTileW + tx].rgb;
                const float ndy1 = -float((sy - 1) * (sy - 1)) * inv2ss_l2;
                const float3 d1 = v - c1;
                const float k1 = exp2(ndy1 - dot(d1, d1) * inv2sr_l2);
                b1 += m * k1; w1 += k1;
                if (sy <= rs) {
                  const float ndy0 = -float(sy * sy) * inv2ss_l2;
                  const float3 d0 = v - c0;
                  const float k0 = exp2(ndy0 - dot(d0, d0) * inv2sr_l2);
                  b0 += m * k0; w0 += k0;
                }
                slot += 1;
                if (slot >= kTileRows) slot -= kTileRows;
              }
            } else {
              for (int dy = -rs; dy <= rs + 1; ++dy) {
                const float3 v = src[uint(clamp(ya + dy, 0, H - 1)) * u.width + uint(col)].rgb;
                if (dy <= rs) {
                  const float3 m = m_ring[slot * kTileW + tx].rgb;
                  const float3 d0 = v - c0;
                  const float k0 = exp2(-float(dy * dy) * inv2ss_l2 - dot(d0, d0) * inv2sr_l2);
                  b0 += m * k0; w0 += k0;
                }
                if (dy >= -rs + 1) {
                  const float3 m = m_ring[slot * kTileW + tx].rgb;
                  const float3 d1 = v - c1;
                  const float k1 = exp2(-float((dy - 1) * (dy - 1)) * inv2ss_l2 - dot(d1, d1) * inv2sr_l2);
                  b1 += m * k1; w1 += k1;
                }
                slot += 1;
                if (slot >= kTileRows) slot -= kTileRows;
              }
            }
            dst[orow + uint(col)] = bilat_finish_px(c0, b0, w0, u);
            if (ya + 1 < H) dst[uint(ya + 1) * u.width + uint(col)] = bilat_finish_px(c1, b1, w1, u);
          }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }
    }
    return;
  }
  const uint gy0 = gid.y * 2u;
  if (gx >= u.width || gy0 >= u.height) return;
  const uint gy1 = min(gy0 + 1u, u.height - 1u);
  const float3 c0 = src[gy0 * u.width + gx].rgb;
  const float3 c1 = src[gy1 * u.width + gx].rgb;
  float3 b0 = float3(0.0f), b1 = float3(0.0f);
  float w0 = 0.0f, w1 = 0.0f;
  const bool interior = (int(gy0) >= rs && int(gy0) + rs + 1 < H);
  if (interior) {
    const float rs2 = float(rs * rs) * inv2ss_l2;
    device const float4* sp = src + uint(int(gy0) - rs) * u.width + gx;
    device const float4* mp = mid + uint(int(gy0) - rs) * u.width + gx;
    {
      const float3 v = sp[0].rgb;
      const float3 m = mp[0].rgb;
      const float3 d = v - c0;
      const float k = exp2(-rs2 - dot(d, d) * inv2sr_l2);
      b0 += m * k; w0 += k;
    }
    sp += u.width; mp += u.width;
    for (int sy = -rs + 1; sy <= rs + 1; ++sy, sp += u.width, mp += u.width) {
      const float3 v = sp[0].rgb;
      const float3 m = mp[0].rgb;
      const float ndy1 = -float((sy - 1) * (sy - 1)) * inv2ss_l2;
      const float3 d1 = v - c1;
      const float k1 = exp2(ndy1 - dot(d1, d1) * inv2sr_l2);
      b1 += m * k1; w1 += k1;
      if (sy <= rs) {
        const float ndy0 = -float(sy * sy) * inv2ss_l2;
        const float3 d0 = v - c0;
        const float k0 = exp2(ndy0 - dot(d0, d0) * inv2sr_l2);
        b0 += m * k0; w0 += k0;
      }
    }
  } else {
    for (int dy = -rs; dy <= rs + 1; ++dy) {
      const uint row = uint(clamp(int(gy0) + dy, 0, H - 1)) * u.width + gx;
      const float3 v = src[row].rgb;
      const float3 m = mid[row].rgb;
      const bool r0 = (dy <= rs), r1 = (dy >= -rs + 1);
      if (r0) {
        const float3 d0 = v - c0;
        const float k0 = exp2(-float(dy * dy) * inv2ss_l2 - dot(d0, d0) * inv2sr_l2);
        b0 += m * k0; w0 += k0;
      }
      if (r1) {
        const float3 d1 = v - c1;
        const float k1 = exp2(-float((dy - 1) * (dy - 1)) * inv2ss_l2 - dot(d1, d1) * inv2sr_l2);
        b1 += m * k1; w1 += k1;
      }
    }
  }
  dst[gy0 * u.width + gx] = bilat_finish_px(c0, b0, w0, u);
  if (gy0 + 1u < u.height) dst[(gy0 + 1u) * u.width + gx] = bilat_finish_px(c1, b1, w1, u);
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
kernel void grain_dither_f4(device const float4* src [[buffer(0)]],
                            device float4* dst [[buffer(1)]],
                            constant GrainDitherUniforms& u [[buffer(2)]],
                            uint2 gid [[thread_position_in_grid]]) {
  if (gid.x >= u.width || gid.y >= u.height) return;
  const uint idx = gid.y * u.width + gid.x;
  float3 rgb = pw_grain_dither(src[idx].rgb, gid, u.grain_en, u.dither_en,
                               u.grain_strength, u.grain_scale,
                               u.midtones_bias, u.dither_amp);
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
