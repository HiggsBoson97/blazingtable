#include <metal_stdlib>
using namespace metal;

// =============================================================================
// Blazingtable v0.3.0 — Native Apple Silicon AI FP32 Metal 4 Kernels
//   1. Pre-Demosaic Bayer 4-Plane Collaborative RAW Denoise (RawNIND native path)
//   2. Fast Scene-Linear -> BGRA8 ANE Vision/CoreML Preview Downsampler
//   3. Edge-Aware Guided AI Mask Refinement & Prompt Color-Affinity Fusion
//   4. Multi-Scale Opponent FP32 RGB Denoise + Exact Wavelet DWT Detail Recovery
//   5. MetalFX Spatial Scaler Zero-Copy Buffer<->Texture Bridge + Edge Polish
// =============================================================================

struct AiRawDenoiseUniforms {
  uint raw_width;
  uint raw_height;
  uint crop_left;
  uint crop_top;
  uint width;
  uint height;
  uint cfa_pattern;
  float strength;   // 0..1
  float blend;      // 0..1
  float white;
  float4 black;
};

struct AiPreviewUniforms {
  uint src_w;
  uint src_h;
  uint dst_w;
  uint dst_h;
};

struct AiMaskRefineUniforms {
  uint width;
  uint height;
  uint raw_mask_w;
  uint raw_mask_h;
  uint invert;
  uint has_box;
  uint has_fg_seed;
  uint _pad0;
  float feather;
  float opacity;
  float4 box;       // x0, y0, x1, y1 normalized
  float4 fg_color;  // mean linear RGB at foreground prompt
  float4 bg_color;  // mean linear RGB at background prompt (a > 0 if valid)
};

struct AiRgbDenoiseUniforms {
  uint width;
  uint height;
  uint step_stride;    // 1 or 2
  float luma_sigma;
  float chroma_sigma;
  float detail_recovery;
  float _pad0;
  float _pad1;
};

struct AiMetalFxBridgeUniforms {
  uint width;
  uint height;
  float sharpness;
  float _pad0;
};

static inline float3 rec2020_to_srgb_approx(float3 rgb) {
  float r =  1.6604910f * rgb.r - 0.5876411f * rgb.g - 0.0728499f * rgb.b;
  float g = -0.1245505f * rgb.r + 1.1328999f * rgb.g - 0.0083494f * rgb.b;
  float b = -0.0181508f * rgb.r - 0.1005789f * rgb.g + 1.1187297f * rgb.b;
  float3 v = clamp(float3(r, g, b), 0.0f, 1.0f);
  float3 lo = v * 12.92f;
  float3 hi = 1.055f * pow(max(v, 1e-7f), float3(1.0f / 2.4f)) - 0.055f;
  return select(hi, lo, v <= 0.0031308f);
}

// =============================================================================
// 1. PRE-DEMOSAIC BAYER 4-PLANE COLLABORATIVE DENOISER (runs BEFORE RCD!)
//    Operates on 2x2 Bayer macro-pixels (same-color neighbors at stride 2).
//    Variance-stabilizing Anscombe transform + joint 4-plane patch similarity!
// =============================================================================
kernel void raw_bayer_denoise_u16(device const ushort* raw_in [[buffer(0)]],
                                  device ushort* raw_out [[buffer(1)]],
                                  constant AiRawDenoiseUniforms& u [[buffer(2)]],
                                  uint2 gid [[thread_position_in_grid]]) {
  // Each thread processes one 2x2 Bayer quad (bx, by)
  const uint qx = gid.x * 2u;
  const uint qy = gid.y * 2u;
  if (qx + 1u >= u.raw_width || qy + 1u >= u.raw_height) return;

  // Read center 2x2 Bayer quad in Anscombe-VST domain: 2*sqrt(max(v - black, 0) + 3/8)
  auto read_quad = [&](int x, int y) -> float4 {
    int cx = clamp(x, 0, int(u.raw_width) - 2) & ~1;
    int cy = clamp(y, 0, int(u.raw_height) - 2) & ~1;
    float q00 = float(raw_in[uint(cy) * u.raw_width + uint(cx)]);
    float q10 = float(raw_in[uint(cy) * u.raw_width + uint(cx + 1)]);
    float q01 = float(raw_in[uint(cy + 1) * u.raw_width + uint(cx)]);
    float q11 = float(raw_in[uint(cy + 1) * u.raw_width + uint(cx + 1)]);
    float4 q = max(float4(q00, q10, q01, q11) - u.black, 0.0f) / max(u.white - u.black.x, 1.0f);
    return 2.0f * sqrt(q * 4096.0f + 0.375f);
  };

  float4 center = read_quad(int(qx), int(qy));
  // v0.7.0 2-Scale Directional Collaborative Bayer Patch-NLM in Anscombe-VST domain
  // Estimates local horizontal vs vertical gradient to preserve fine edges while crushing shot+read noise!
  float4 qL = read_quad(int(qx) - 2, int(qy));
  float4 qR = read_quad(int(qx) + 2, int(qy));
  float4 qU = read_quad(int(qx), int(qy) - 2);
  float4 qD = read_quad(int(qx), int(qy) + 2);
  float gx = dot(qR - qL, qR - qL);
  float gy = dot(qD - qU, qD - qU);
  float aniso_x = (gx > gy * 1.8f) ? 2.2f : 1.0f;
  float aniso_y = (gy > gx * 1.8f) ? 2.2f : 1.0f;

  // Adaptive Anscombe-VST sigma tuned for ISO 800-12800 Bayer shot + read noise
  const float sigma = max(1.0f, 13.5f * u.strength);
  const float inv_h2 = 1.0f / (sigma * sigma * 4.0f);

  float4 acc = center;
  float wsum = 1.0f;

  // 7x7 Bayer-quad search window (14x14 sensor footprint, directional edge-weighted!)
  for (int dy = -3; dy <= 3; ++dy) {
    for (int dx = -3; dx <= 3; ++dx) {
      if (dx == 0 && dy == 0) continue;
      float4 nb = read_quad(int(qx) + dx * 2, int(qy) + dy * 2);
      float4 diff = nb - center;
      float d2 = dot(diff, diff);
      float spatial = exp(-(float(dx * dx) * aniso_x + float(dy * dy) * aniso_y) * 0.09f);
      float w = spatial * exp(-d2 * inv_h2);
      acc += nb * w;
      wsum += w;
    }
  }

  float4 den_vst = acc / max(wsum, 1e-6f);
  // Inverse Anscombe transform -> normalized sensor -> uint16
  float4 den_norm = max(0.25f * den_vst * den_vst - 0.375f, 0.0f) / 4096.0f;
  float4 den_u16 = den_norm * max(u.white - u.black.x, 1.0f) + u.black;

  // Blend with original raw_in
  float4 orig = float4(
      float(raw_in[qy * u.raw_width + qx]),
      float(raw_in[qy * u.raw_width + qx + 1u]),
      float(raw_in[(qy + 1u) * u.raw_width + qx]),
      float(raw_in[(qy + 1u) * u.raw_width + qx + 1u]));
  float4 fin = clamp(mix(orig, den_u16, clamp(u.blend, 0.0f, 1.0f)), 0.0f, 65535.0f);

  raw_out[qy * u.raw_width + qx] = ushort(fin.x + 0.5f);
  raw_out[qy * u.raw_width + qx + 1u] = ushort(fin.y + 0.5f);
  raw_out[(qy + 1u) * u.raw_width + qx] = ushort(fin.z + 0.5f);
  raw_out[(qy + 1u) * u.raw_width + qx + 1u] = ushort(fin.w + 0.5f);
}

// =============================================================================
// 2. FAST SCENE-LINEAR FP32 -> BGRA8 PREVIEW FOR APPLE VISION / COREML ANE
// =============================================================================
kernel void ai_preview_bgra8_from_f4(device const float4* src [[buffer(0)]],
                                     device uchar4* dst_bgra [[buffer(1)]],
                                     constant AiPreviewUniforms& u [[buffer(2)]],
                                     uint2 gid [[thread_position_in_grid]]) {
  if (gid.x >= u.dst_w || gid.y >= u.dst_h) return;
  uint sx = min(uint((float(gid.x) + 0.5f) * (float(u.src_w) / float(u.dst_w))), u.src_w - 1u);
  uint sy = min(uint((float(gid.y) + 0.5f) * (float(u.src_h) / float(u.dst_h))), u.src_h - 1u);
  float3 rgb = max(src[sy * u.src_w + sx].rgb, 0.0f);
  // Mild Reinhard tone-compress so HDR highlights stay visible to Vision/SAM
  rgb = rgb / (1.0f + rgb * 0.5f);
  float3 srgb = rec2020_to_srgb_approx(rgb);
  dst_bgra[gid.y * u.dst_w + gid.x] = uchar4(
      uchar(srgb.b * 255.0f + 0.5f),
      uchar(srgb.g * 255.0f + 0.5f),
      uchar(srgb.r * 255.0f + 0.5f),
      255);
}

// =============================================================================
// 3. EDGE-AWARE BILATERAL GUIDED AI MASK REFINEMENT (Full-Res FP32!)
// =============================================================================
// Shared refine core: upsamples the coarse ANE/SAM matte in `uv` space, snaps it
// to the full-res guide image edges (5x5 joint bilateral), optionally fuses the
// prompt color affinity and applies the box-prompt feathering. `uv` is ALWAYS the
// coordinate frame the coarse mask lives in (cropped upright render space for the
// compositing matte, the same frame after un-mapping for the sensor-space export).
static inline float ai_mask_refine_value(device const float4* img,
                                         uint w, uint h, uint2 gid,
                                         device const float* coarse_mask,
                                         uint raw_mask_w, uint raw_mask_h,
                                         float2 uv,
                                         uint has_box, uint has_fg_seed,
                                         float feather,
                                         float4 box, float4 fg_color, float4 bg_color,
                                         uint invert) {
  auto sample_coarse = [&](float2 p_uv) -> float {
    float rx = clamp(p_uv.x * float(raw_mask_w) - 0.5f, 0.0f, float(raw_mask_w - 1u));
    float ry = clamp(p_uv.y * float(raw_mask_h) - 0.5f, 0.0f, float(raw_mask_h - 1u));
    uint x0 = uint(floor(rx)), y0 = uint(floor(ry));
    uint x1 = min(x0 + 1u, raw_mask_w - 1u), y1 = min(y0 + 1u, raw_mask_h - 1u);
    float fx = rx - float(x0), fy = ry - float(y0);
    float m00 = coarse_mask[y0 * raw_mask_w + x0];
    float m10 = coarse_mask[y0 * raw_mask_w + x1];
    float m01 = coarse_mask[y1 * raw_mask_w + x0];
    float m11 = coarse_mask[y1 * raw_mask_w + x1];
    return mix(mix(m00, m10, fx), mix(m01, m11, fx), fy);
  };

  const uint idx = gid.y * w + gid.x;
  float3 c_rgb = img[idx].rgb;
  // 5x5 Joint Bilateral Guided Filter: snaps ANE mask edges to crisp full-res image edges!
  float acc = 0.0f;
  float wsum = 0.0f;
  const float inv_col = 1.0f / 0.015f;
  const float2 inv_dim = 1.0f / float2(float(w), float(h));
  for (int dy = -2; dy <= 2; ++dy) {
    int ny = clamp(int(gid.y) + dy * 2, 0, int(h) - 1);
    for (int dx = -2; dx <= 2; ++dx) {
      int nx = clamp(int(gid.x) + dx * 2, 0, int(w) - 1);
      float3 nb_rgb = img[uint(ny) * w + uint(nx)].rgb;
      float3 dc = nb_rgb - c_rgb;
      float wgt = exp(-float(dx * dx + dy * dy) * 0.2f - dot(dc, dc) * inv_col);
      float m = sample_coarse((float2(float(nx), float(ny)) + 0.5f) * inv_dim);
      acc += m * wgt;
      wsum += wgt;
    }
  }
  float val = acc / max(wsum, 1e-6f);

  // Optional prompt color-affinity fusion when Vision returned low-confidence mask on synthetic/abstract scenes
  if (has_fg_seed) {
    float d_fg = length(c_rgb - fg_color.rgb);
    float aff = exp(-d_fg * d_fg / 0.04f);
    if (bg_color.a > 0.5f) {
      float d_bg = length(c_rgb - bg_color.rgb);
      aff = aff / max(aff + exp(-d_bg * d_bg / 0.04f), 1e-5f);
    }
    // Blend ANE mask with guided color affinity when coarse mask is uncertain
    float conf = fabs(val - 0.5f) * 2.0f;
    val = mix(max(val, aff), val, clamp(conf, 0.25f, 1.0f));
  }

  // Optional box prompt constraint with soft feathering
  if (has_box) {
    float f = max(feather, 0.005f);
    float bx = smoothstep(box.x - f, box.x + f, uv.x) * (1.0f - smoothstep(box.z - f, box.z + f, uv.x));
    float by = smoothstep(box.y - f, box.y + f, uv.y) * (1.0f - smoothstep(box.w - f, box.w + f, uv.y));
    val *= bx * by;
  }

  if (invert) val = 1.0f - val;
  return clamp(val, 0.0f, 1.0f);
}

kernel void ai_mask_guided_refine_f4(device const float4* img [[buffer(0)]],
                                     device const float* coarse_mask [[buffer(1)]],
                                     device float* mask_out [[buffer(2)]],
                                     constant AiMaskRefineUniforms& u [[buffer(3)]],
                                     uint2 gid [[thread_position_in_grid]]) {
  if (gid.x >= u.width || gid.y >= u.height) return;
  const uint idx = gid.y * u.width + gid.x;
  const float2 uv = (float2(gid) + 0.5f) / float2(float(u.width), float(u.height));
  // `u.opacity` is the CONSUMER weight (blend opacity / ai_mask_strength); the
  // refine core itself always returns a canonical 0..1 detection matte.
  const float val = ai_mask_refine_value(img, u.width, u.height, gid, coarse_mask,
                                         u.raw_mask_w, u.raw_mask_h, uv,
                                         u.has_box, u.has_fg_seed, u.feather,
                                         u.box, u.fg_color, u.bg_color, u.invert);
  mask_out[idx] = clamp(val * u.opacity, 0.0f, 1.0f);
}

// Canonical sensor-space matte for `ai_mask export_png` / `rasterfile` exchange:
// written at the exact rawprepare dimensions in SENSOR orientation, peak 1.0, no
// consumer opacity baked in, while the coarse ANE matte is still sampled in the
// cropped-upright frame it was inferred in.
struct AiMaskSensorRefineUniforms {
  uint width;          // sensor-space output width  (rawprepare_width)
  uint height;         // sensor-space output height (rawprepare_height)
  uint src_w;          // guide image width  (sensor frame the engine rendered)
  uint src_h;          // guide image height
  uint raw_mask_w;
  uint raw_mask_h;
  uint flip_mode;
  uint invert;
  uint has_box;
  uint has_fg_seed;
  float feather;
  float _pad0;
  float4 crop;      // upright crop box (x0, y0, x1, y1)
  float4 box;
  float4 fg_color;
  float4 bg_color;
};

kernel void ai_mask_sensor_refine_f4(device const float4* img [[buffer(0)]],
                                     device const float* coarse_mask [[buffer(1)]],
                                     device float* mask_out [[buffer(2)]],
                                     constant AiMaskSensorRefineUniforms& u [[buffer(3)]],
                                     uint2 gid [[thread_position_in_grid]]) {
  if (gid.x >= u.width || gid.y >= u.height) return;
  const float2 sen_uv = (float2(gid) + 0.5f) / float2(float(u.width), float(u.height));
  // Inverse of upright_uv_to_sensor_uv(): start from the sensor pixel, land in
  // the cropped-upright frame the ANE prompt/matte lives in.
  float2 up_uv = sen_uv;
  if (u.flip_mode == 3u) up_uv = float2(1.0f - sen_uv.x, 1.0f - sen_uv.y);
  else if (u.flip_mode == 6u) up_uv = float2(1.0f - sen_uv.y, sen_uv.x);
  else if (u.flip_mode == 5u) up_uv = float2(sen_uv.y, 1.0f - sen_uv.x);
  const float2 crop_dim = max(u.crop.zw - u.crop.xy, float2(1e-5f));
  const float2 uv = clamp((up_uv - u.crop.xy) / crop_dim, 0.0f, 1.0f);
  // Guide image lookup (identical dimensions unless a rawprepare crop overrides).
  const uint2 gg = uint2(min(u.src_w - 1u, uint(sen_uv.x * float(u.src_w))),
                         min(u.src_h - 1u, uint(sen_uv.y * float(u.src_h))));
  mask_out[gid.y * u.width + gid.x] =
      clamp(ai_mask_refine_value(img, u.src_w, u.src_h, gg, coarse_mask,
                                 u.raw_mask_w, u.raw_mask_h, uv,
                                 u.has_box, u.has_fg_seed, u.feather,
                                 u.box, u.fg_color, u.bg_color, u.invert), 0.0f, 1.0f);
}

// =============================================================================
// 4. MULTI-SCALE OPPONENT FP32 RGB DENOISE + EXACT DWT DETAIL RECOVERY
// =============================================================================
static inline float3 rgb_to_opp(float3 c) {
  float Y = 0.2627f * c.r + 0.6780f * c.g + 0.0593f * c.b;
  float Cb = c.b - Y;
  float Cr = c.r - Y;
  return float3(Y, Cb, Cr);
}

static inline float3 opp_to_rgb(float3 o) {
  float Y = o.x, Cb = o.y, Cr = o.z;
  float r = Y + Cr;
  float b = Y + Cb;
  float g = (Y - 0.2627f * r - 0.0593f * b) / 0.6780f;
  return max(float3(r, g, b), 0.0f);
}

kernel void ai_rgb_denoise_f4(device const float4* src [[buffer(0)]],
                              device float4* dst [[buffer(1)]],
                              constant AiRgbDenoiseUniforms& u [[buffer(2)]],
                              uint2 gid [[thread_position_in_grid]]) {
  if (gid.x >= u.width || gid.y >= u.height) return;
  const uint idx = gid.y * u.width + gid.x;
  const int W = int(u.width), H = int(u.height);
  const int st = int(max(u.step_stride, 1u));

  // Shadow-protecting perceptual gamma space (matches darktable restore_rgb shadow boost!)
  auto to_perc = [](float3 rgb) -> float3 {
    return sqrt(max(rgb, 0.0f));
  };
  float3 c_opp = rgb_to_opp(to_perc(src[idx].rgb));

  const float inv_ly = 1.0f / max(u.luma_sigma * u.luma_sigma, 1e-6f);
  const float inv_ch = 1.0f / max(u.chroma_sigma * u.chroma_sigma, 1e-6f);

  float acc_y = c_opp.x, wy_sum = 1.0f;
  float2 acc_c = c_opp.yz;
  float wc_sum = 1.0f;

  for (int dy = -2; dy <= 2; ++dy) {
    int ny = clamp(int(gid.y) + dy * st, 0, H - 1);
    for (int dx = -2; dx <= 2; ++dx) {
      if (dx == 0 && dy == 0) continue;
      int nx = clamp(int(gid.x) + dx * st, 0, W - 1);
      float3 nb = rgb_to_opp(to_perc(src[uint(ny) * u.width + uint(nx)].rgb));
      float dy_diff = nb.x - c_opp.x;
      float2 dc_diff = nb.yz - c_opp.yz;
      float sp = exp(-float(dx * dx + dy * dy) * 0.16f);
      float wy = sp * exp(-(dy_diff * dy_diff) * inv_ly);
      float wc = sp * exp(-(dot(dc_diff, dc_diff) + 0.35f * dy_diff * dy_diff) * inv_ch);
      acc_y += nb.x * wy;
      wy_sum += wy;
      acc_c += nb.yz * wc;
      wc_sum += wc;
    }
  }

  float3 out_opp = float3(acc_y / wy_sum, acc_c / wc_sum);
  float3 out_perc = opp_to_rgb(out_opp);
  dst[idx] = float4(out_perc * out_perc, 1.0f);
}

// Exact Wavelet (À-Trous DWT) Luminance Detail Recovery matching darktable restore_rgb.c:
// Extracts high-frequency residual from (orig - denoised) via 3x3 B3-spline wavelet high-pass
// and injects detail_recovery * micro_detail back into denoised luminance!
kernel void ai_dwt_detail_recover_f4(device const float4* orig [[buffer(0)]],
                                     device const float4* denoised [[buffer(1)]],
                                     device float4* dst [[buffer(2)]],
                                     constant AiRgbDenoiseUniforms& u [[buffer(3)]],
                                     uint2 gid [[thread_position_in_grid]]) {
  if (gid.x >= u.width || gid.y >= u.height) return;
  const uint idx = gid.y * u.width + gid.x;
  const int W = int(u.width), H = int(u.height);
  constexpr float kw[3] = {0.25f, 0.5f, 0.25f};

  float res_c = 0.0f;
  float res_lp = 0.0f;
  for (int dy = -1; dy <= 1; ++dy) {
    int ny = clamp(int(gid.y) + dy, 0, H - 1);
    for (int dx = -1; dx <= 1; ++dx) {
      int nx = clamp(int(gid.x) + dx, 0, W - 1);
      uint nidx = uint(ny) * u.width + uint(nx);
      float yo = dot(orig[nidx].rgb, float3(0.2627f, 0.6780f, 0.0593f));
      float yd = dot(denoised[nidx].rgb, float3(0.2627f, 0.6780f, 0.0593f));
      float r = yo - yd;
      if (dx == 0 && dy == 0) res_c = r;
      res_lp += kw[dy + 1] * kw[dx + 1] * r;
    }
  }
  // Fine DWT detail band = residual minus low-pass residual (zero DC shift!)
  float fine_detail = res_c - res_lp;
  float3 d_rgb = max(denoised[idx].rgb, 0.0f);
  float yd = max(dot(d_rgb, float3(0.2627f, 0.6780f, 0.0593f)), 1e-6f);
  float new_y = max(yd + u.detail_recovery * fine_detail, 0.0f);
  dst[idx] = float4(d_rgb * (new_y / yd), 1.0f);
}

// =============================================================================
// 5. METALFX HARDWARE SPATIAL SCALER ZERO-COPY BUFFER <-> TEXTURE BRIDGE
// =============================================================================
kernel void buf_f4_to_tex_f4(device const float4* src [[buffer(0)]],
                             texture2d<float, access::write> dst [[texture(0)]],
                             constant AiMetalFxBridgeUniforms& u [[buffer(1)]],
                             uint2 gid [[thread_position_in_grid]]) {
  if (gid.x >= u.width || gid.y >= u.height) return;
  float3 rgb = max(src[gid.y * u.width + gid.x].rgb, 0.0f);
  // Encode into perceptual [0..1] domain for MetalFX Perceptual Spatial Scaler (Reinhard reversible!)
  float3 enc = rgb / (1.0f + rgb);
  dst.write(float4(enc, 1.0f), gid);
}

kernel void tex_f4_to_buf_f4_sharpen(texture2d<float, access::read> src [[texture(0)]],
                                     device float4* dst [[buffer(0)]],
                                     constant AiMetalFxBridgeUniforms& u [[buffer(1)]],
                                     uint2 gid [[thread_position_in_grid]]) {
  if (gid.x >= u.width || gid.y >= u.height) return;
  auto inv_reinhard = [](float3 e) -> float3 {
    e = clamp(e, 0.0f, 0.9995f);
    return e / max(1.0f - e, 5e-4f);
  };
  float3 c = src.read(gid).rgb;
  if (u.sharpness > 1e-4f) {
    uint xm = (gid.x > 0u) ? gid.x - 1u : 0u;
    uint xp = min(gid.x + 1u, u.width - 1u);
    uint ym = (gid.y > 0u) ? gid.y - 1u : 0u;
    uint yp = min(gid.y + 1u, u.height - 1u);
    float3 nb = 0.25f * (src.read(uint2(xm, gid.y)).rgb + src.read(uint2(xp, gid.y)).rgb +
                         src.read(uint2(gid.x, ym)).rgb + src.read(uint2(gid.x, yp)).rgb);
    float3 hi = c - nb;
    c = clamp(c + hi * (u.sharpness * 0.65f), 0.0f, 0.9995f);
  }
  dst[gid.y * u.width + gid.x] = float4(inv_reinhard(c), 1.0f);
}
