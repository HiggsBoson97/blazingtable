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
  float strength;    // 0..1
  float blend;       // 0..1
  float white;
  float iso;         // EXIF ISO (<=0 means "unknown", neutral 1600)
  float noise_sigma; // precomputed VST sigma (<=0 means "derive from ISO+strength")
  float4 black;      // channel order R, G1, B, G2 (LibRaw cblack order)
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
  float detail_recovery;   // luminance DWT detail return 0..1
  float chroma_detail;     // chroma DWT detail return 0..1
  float iso;               // EXIF ISO (<=0 means "unknown", neutral 1600)
};

struct AiMetalFxBridgeUniforms {
  uint width;
  uint height;
  float sharpness;
  float scale;   // 2 or 4 (output px per source px; used for the sharpen radius)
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
// CFA filter code (0=R, 1=G1, 2=B, 3=G2) at active-area coordinates. This is the
// exact LibRaw `fcol()` order used for white-balance lanes, so B14 crops/margins
// map the right colour lane for any RGGB/BGGR/GRBG/GBRG sensor.
static inline uint ai_cfa_code(uint ax, uint ay, uint pat) {
  const uint idx = ((ay & 1u) << 1) | (ax & 1u);
  constexpr uint lut[4][4] = {
      {0u, 1u, 3u, 2u},  // RGGB
      {2u, 1u, 3u, 0u},  // BGGR
      {1u, 0u, 2u, 3u},  // GRBG
      {1u, 2u, 0u, 3u},  // GBRG
  };
  return lut[pat & 3u][idx];
}

// Black level for a raw sensor coordinate, resolved through the ACTIVE-area
// parity so an odd left/top margin (or a rawprepare crop) can never shift lanes.
//
// CRITICAL (B14): `RawImageInfo::black[4]` is populated in LibRaw 2x2 CFA
// *position* order (raster: (0,0),(1,0),(0,1),(1,1)), exactly like the RCD
// demosaic kernel's `u.black[q]` with `q = ((gy&1)<<1) | (gx&1)`. It is NOT
// channel-code ordered, so indexing it with ai_cfa_code() swaps the G2/B lanes
// on RGGB-family patterns and injects a colour cast whenever black levels are
// asymmetric between green2 and blue (phone/quad-Bayer DNGs, blackframes).
static inline float ai_black_at(constant AiRawDenoiseUniforms& u, int x, int y) {
  float ba[4] = {u.black.x, u.black.y, u.black.z, u.black.w};
  int ax = x - int(u.crop_left);
  int ay = y - int(u.crop_top);
  return ba[((uint(ay & 1) << 1) | uint(ax & 1)) & 3u];
}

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
    float4 raws = float4(
        float(raw_in[uint(cy) * u.raw_width + uint(cx)]),
        float(raw_in[uint(cy) * u.raw_width + uint(cx + 1)]),
        float(raw_in[uint(cy + 1) * u.raw_width + uint(cx)]),
        float(raw_in[uint(cy + 1) * u.raw_width + uint(cx + 1)]));
    float4 bl = float4(ai_black_at(u, cx, cy), ai_black_at(u, cx + 1, cy),
                       ai_black_at(u, cx, cy + 1), ai_black_at(u, cx + 1, cy + 1));
    float4 range = max(float4(u.white) - bl, float4(1.0f));
    float4 q = max(raws - bl, 0.0f) / range;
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

  // B13/B14: noise-adaptive Anscombe-VST sigma, calibrated to EXIF ISO + strength.
  //
  // The VST here is vst = 2*sqrt(q*4096 + 3/8) with q the normalized sensor value,
  // so one unit of VST noise corresponds to a signal-DEPENDENT normalized sigma:
  //   d(vst)/dq = 64 / sqrt(q)   =>   sigma_vst = 64 * sigma_q / sqrt(q).
  // A fixed VST sigma (the old 13.5*strength) therefore over-smooths highlights
  // and under-smooths shadows, which is exactly the B13 waxiness. Deriving
  // sigma_q from ISO (photon sqrt scaling: sigma_q ~ sqrt(ISO)) and converting
  // per quad keeps the filter's selectivity constant across the whole tone range.
  const float iso = (u.iso > 1.0f) ? u.iso : 1600.0f;   // unknown ISO -> neutral
  const float s = clamp(u.strength, 0.0f, 1.0f);
  const float low_iso = smoothstep(100.0f, 400.0f, iso);  // 0 at ISO<=100 (clean frames)
  const float eff_s = s * mix(0.15f, 1.0f, low_iso);      // smooth low-ISO guard
  // 0.0065 @ ISO 160 -> 0.0206 @ 1600 -> 0.029 @ 3200 -> 0.058 @ 12800
  float sigma_q = 0.0065f * sqrt(max(iso, 160.0f) / 160.0f) * eff_s;
  if (u.noise_sigma > 0.0005f) sigma_q = u.noise_sigma * eff_s;  // explicit override
  // Per-quad conversion into VST units, using the quad's own signal level.
  float4 q_c = max(0.25f * center * center - 0.375f, 0.0f) / 4096.0f;
  float q_bar = max(dot(q_c, float4(0.25f)), 1.0f / 4096.0f);
  float sigma = clamp(165.0f * sigma_q / sqrt(q_bar), 1.0f, 24.0f);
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
  // Inverse Anscombe transform -> normalized sensor value in [0, 1].
  float4 den_norm = min(max(0.25f * den_vst * den_vst - 0.375f, 0.0f) / 4096.0f, 1.0f);

  // B14: keep the high-frequency band the collaborative filter removed and put
  // it back at a fixed fraction BEFORE the single final u16 write. Doing the
  // whole thing in the normalized float domain means RCD never reads the 1-DN
  // quantization plateaus that used to staircase finger edges at ISO 160.
  float4 orig_raw = float4(
      float(raw_in[qy * u.raw_width + qx]),
      float(raw_in[qy * u.raw_width + qx + 1u]),
      float(raw_in[(qy + 1u) * u.raw_width + qx]),
      float(raw_in[(qy + 1u) * u.raw_width + qx + 1u]));
  float4 bl_c = float4(ai_black_at(u, int(qx), int(qy)), ai_black_at(u, int(qx) + 1, int(qy)),
                       ai_black_at(u, int(qx), int(qy) + 1), ai_black_at(u, int(qx) + 1, int(qy) + 1));
  float4 range_c = max(float4(u.white) - bl_c, float4(1.0f));
  float4 orig_norm = clamp((orig_raw - bl_c) / range_c, 0.0f, 1.0f);

  // Fraction of the removed band that is real texture vs noise: full detail
  // return at the low-ISO floor, attenuated as the VST sigma grows at high ISO
  // (there the residual IS the shot noise we are trying to remove).
  const float keep = 0.25f * (1.0f - 0.70f * clamp((sigma - 1.0f) / 6.0f, 0.0f, 1.0f));
  float4 detail = clamp(orig_norm - den_norm, -0.5f, 0.5f);
  float4 target_norm = clamp(den_norm + keep * detail, 0.0f, 1.0f);
  float4 fin_norm = mix(orig_norm, target_norm, clamp(u.blend, 0.0f, 1.0f));
  float4 fin = clamp(fin_norm * range_c + bl_c, 0.0f, 65535.0f);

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
static inline float3 rgb_to_opp_linear(float3 c) {
  float Y = 0.2627f * c.r + 0.6780f * c.g + 0.0593f * c.b;
  float Cb = c.b - Y;
  float Cr = c.r - Y;
  return float3(Y, Cb, Cr);
}

static inline float3 opp_to_rgb_linear(float3 o) {
  float Y = o.x, Cb = o.y, Cr = o.z;
  float r = Y + Cr;
  float b = Y + Cb;
  float g = (Y - 0.2627f * r - 0.0593f * b) / 0.6780f;
  return float3(r, g, b);
}

static inline float3 opp_to_rgb(float3 o) { return max(opp_to_rgb_linear(o), 0.0f); }

// B15: ONE consistent perceptual transfer. The old path did `sqrt(rgb)` on the
// RGB triple and only then computed Rec.2020 luma, which mixes transfer-domain
// channels into a "luminance" that was never luminance. Now luma/chroma are
// separated in the LINEAR Rec.2020 domain and both are encoded with the exact
// sRGB piecewise OETF (signed for the two opponent chroma planes), so the
// bilateral distances are perceptual AND the decode is the exact inverse.
static inline float srgb_oetf_f(float v) {
  v = clamp(v, 0.0f, 1.0f);
  return (v <= 0.0031308f) ? (12.92f * v) : (1.055f * pow(v, 1.0f / 2.4f) - 0.055f);
}

static inline float srgb_eotf_f(float v) {
  v = clamp(v, 0.0f, 1.0f);
  return (v <= 0.04045f) ? (v / 12.92f) : pow((v + 0.055f) / 1.055f, 2.4f);
}

static inline float perc_encode_signed(float c) {
  return copysign(srgb_oetf_f(min(fabs(c), 1.0f)), c);
}

static inline float perc_decode_signed(float e) {
  return copysign(srgb_eotf_f(min(fabs(e), 1.0f)), e);
}

static inline float3 rgb_to_opp_perc(float3 rgb) {
  float3 c = rgb_to_opp_linear(max(rgb, 0.0f));
  return float3(srgb_oetf_f(clamp(c.x, 0.0f, 1.0f)),
                perc_encode_signed(c.y), perc_encode_signed(c.z));
}

static inline float3 opp_perc_to_rgb(float3 o) {
  float3 c = float3(srgb_eotf_f(clamp(o.x, 0.0f, 1.0f)),
                    perc_decode_signed(o.y), perc_decode_signed(o.z));
  return max(opp_to_rgb_linear(c), 0.0f);
}

kernel void ai_rgb_denoise_f4(device const float4* src [[buffer(0)]],
                              device float4* dst [[buffer(1)]],
                              constant AiRgbDenoiseUniforms& u [[buffer(2)]],
                              uint2 gid [[thread_position_in_grid]]) {
  if (gid.x >= u.width || gid.y >= u.height) return;
  const uint idx = gid.y * u.width + gid.x;
  const int W = int(u.width), H = int(u.height);
  const int st = int(max(u.step_stride, 1u));

  float3 c_opp = rgb_to_opp_perc(src[idx].rgb);

  // ISO + strength conditioning: ISO 160 is near identity, ISO 1600 matches the
  // historical operating point, ISO 10000 gets more noise rejection while the
  // fixed 5x5 footprint (plus gated stride-2 pass) stops the 9x9 smear that ate
  // face/mortar micro-texture. Unknown ISO (RGB input, iso <= 1) is neutral.
  const float iso = (u.iso > 1.0f) ? u.iso : 1600.0f;
  const float iso_n = sqrt(max(iso, 100.0f) / 1600.0f);
  const float low_iso = smoothstep(100.0f, 400.0f, iso);
  const float gain = mix(0.25f, 1.0f, clamp(iso_n, 0.0f, 1.0f)) *
                     (1.0f + 0.35f * clamp(iso_n - 1.0f, 0.0f, 2.0f));
  const float eff = low_iso * gain;

  const float inv_ly = 1.0f / max(u.luma_sigma * u.luma_sigma * eff * eff, 1e-6f);
  const float inv_ch = 1.0f / max(u.chroma_sigma * u.chroma_sigma * eff * eff, 1e-6f);

  float acc_y = c_opp.x, wy_sum = 1.0f;
  float2 acc_c = c_opp.yz;
  float wc_sum = 1.0f;

  for (int dy = -2; dy <= 2; ++dy) {
    int ny = clamp(int(gid.y) + dy * st, 0, H - 1);
    for (int dx = -2; dx <= 2; ++dx) {
      if (dx == 0 && dy == 0) continue;
      int nx = clamp(int(gid.x) + dx * st, 0, W - 1);
      float3 nb = rgb_to_opp_perc(src[uint(ny) * u.width + uint(nx)].rgb);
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
  dst[idx] = float4(opp_perc_to_rgb(out_opp), 1.0f);
}

// Exact Wavelet (À-Trous DWT) detail recovery matching darktable restore_rgb.c:
// Extracts the high-frequency residual from (orig - denoised) via a 3x3 B3-spline
// wavelet high-pass. Luminance is re-injected hue-preservingly (multiplicative
// gain, exactly as before) and CHROMA texture is re-injected additively, so
// colour detail is not luminance-only anymore.
kernel void ai_dwt_detail_recover_f4(device const float4* orig [[buffer(0)]],
                                     device const float4* denoised [[buffer(1)]],
                                     device float4* dst [[buffer(2)]],
                                     constant AiRgbDenoiseUniforms& u [[buffer(3)]],
                                     uint2 gid [[thread_position_in_grid]]) {
  if (gid.x >= u.width || gid.y >= u.height) return;
  const uint idx = gid.y * u.width + gid.x;
  const int W = int(u.width), H = int(u.height);
  constexpr float kw[3] = {0.25f, 0.5f, 0.25f};

  float3 res_c = float3(0.0f);
  float3 res_lp = float3(0.0f);
  for (int dy = -1; dy <= 1; ++dy) {
    int ny = clamp(int(gid.y) + dy, 0, H - 1);
    for (int dx = -1; dx <= 1; ++dx) {
      int nx = clamp(int(gid.x) + dx, 0, W - 1);
      uint nidx = uint(ny) * u.width + uint(nx);
      float3 r = max(orig[nidx].rgb, 0.0f) - max(denoised[nidx].rgb, 0.0f);
      if (dx == 0 && dy == 0) res_c = r;
      res_lp += kw[dy + 1] * kw[dx + 1] * r;
    }
  }
  // Fine DWT detail band = residual minus low-pass residual (zero DC shift!)
  float3 fine_opp = rgb_to_opp_linear(res_c - res_lp);
  float dY = clamp(u.detail_recovery, 0.0f, 1.0f) * fine_opp.x;
  float2 dC = clamp(u.chroma_detail, 0.0f, 1.0f) * fine_opp.yz;

  float3 base = max(denoised[idx].rgb, 0.0f);
  float yd = max(dot(base, float3(0.2627f, 0.6780f, 0.0593f)), 1e-6f);
  float new_y = max(yd + dY, 0.0f);
  // Luminance: hue-preserving gain. Chroma: bounded additive opponent delta.
  float3 outc = base * (new_y / yd) + opp_to_rgb_linear(float3(0.0f, dC.x, dC.y));
  // Bound the recovered band so no colour fringe / overshoot can reach ColorOut.
  outc = clamp(outc, 0.0f, base * 4.0f + 0.05f);
  dst[idx] = float4(outc, 1.0f);
}

// =============================================================================
// 5. METALFX HARDWARE SPATIAL SCALER ZERO-COPY BUFFER <-> TEXTURE BRIDGE
// =============================================================================
kernel void buf_f4_to_tex_f4(device const float4* src [[buffer(0)]],
                             texture2d<float, access::write> dst [[texture(0)]],
                             constant AiMetalFxBridgeUniforms& u [[buffer(1)]],
                             uint2 gid [[thread_position_in_grid]]) {
  if (gid.x >= u.width || gid.y >= u.height) return;
  // B16: Apple's MetalFX contract in HDR mode is SCENE-LINEAR non-negative RGB.
  // No hand-written Reinhard encode, no Perceptual double tone-map.
  float3 rgb = max(src[gid.y * u.width + gid.x].rgb, 0.0f);
  dst.write(float4(rgb, 1.0f), gid);
}

// Decode: MetalFX outputs scene-linear HDR RGB. The optional sharpness is a mild
// LUMINANCE-ONLY unsharp mask sampled at the SOURCE pixel pitch (u.scale), with a
// bounded gain, so it can neither invent cheek maze noise nor clip a channel
// independently (which is what produced the coloured fringes).
kernel void tex_f4_to_buf_f4_sharpen(texture2d<float, access::read> src [[texture(0)]],
                                     device float4* dst [[buffer(0)]],
                                     constant AiMetalFxBridgeUniforms& u [[buffer(1)]],
                                     uint2 gid [[thread_position_in_grid]]) {
  if (gid.x >= u.width || gid.y >= u.height) return;
  float3 c = max(src.read(gid).rgb, 0.0f);
  if (u.sharpness > 1e-4f) {
    const int r = max(1, int(u.scale + 0.5f));
    int xm = max(int(gid.x) - r, 0);
    int xp = min(int(gid.x) + r, int(u.width) - 1);
    int ym = max(int(gid.y) - r, 0);
    int yp = min(int(gid.y) + r, int(u.height) - 1);
    float3 n0 = max(src.read(uint2(uint(xm), gid.y)).rgb, 0.0f);
    float3 n1 = max(src.read(uint2(uint(xp), gid.y)).rgb, 0.0f);
    float3 n2 = max(src.read(uint2(gid.x, uint(ym))).rgb, 0.0f);
    float3 n3 = max(src.read(uint2(gid.x, uint(yp))).rgb, 0.0f);
    const float3 L = float3(0.2627f, 0.6780f, 0.0593f);
    float y = max(dot(c, L), 1e-5f);
    float y_nb = 0.25f * (dot(n0, L) + dot(n1, L) + dot(n2, L) + dot(n3, L));
    // Bounded relative high-pass: |ratio| <= 0.25, pure luma gain (hue-safe).
    float ratio = clamp((y - y_nb) / max(y, 0.02f), -0.25f, 0.25f);
    c = max(c * (1.0f + clamp(u.sharpness, 0.0f, 1.0f) * 0.30f * ratio), 0.0f);
  }
  dst[gid.y * u.width + gid.x] = float4(c, 1.0f);
}
