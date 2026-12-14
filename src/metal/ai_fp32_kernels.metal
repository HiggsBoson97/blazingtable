#include <metal_stdlib>
using namespace metal;

// =============================================================================
// Blazingtable v0.9.0 — Native Apple Silicon AI Mask Bridge & Guided Refine
//   1. Fast Scene-Linear -> BGRA8 CoreML SAM 3.1 / BiRefNet v2 Preview Sampler
//   2. Full-Res FP32 Edge-Aware Guided AI Mask Refinement (Upright & Sensor)
//
// Zero non-neural fallback kernels remain here;
// all neural denoise & SR run via native CoreML (Ansel, SCUNet, RealPLKSR).
// =============================================================================

struct AiPreviewUniforms {
  uint src_w;
  uint src_h;
  uint dst_w;
  uint dst_h;
  float exposure;
  float _pad0;
  float _pad1;
  float _pad2;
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
  float4 box;       // x0, y0, x1, y1 normalized (only used for mode == "box")
  float4 fg_color;  // unused (SAM 3.1 handles point prompts natively)
  float4 bg_color;  // unused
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
// 1. FAST SCENE-LINEAR FP32 -> BGRA8 PREVIEW FOR COREML SAM 3.1 + BIREFNET V2
// =============================================================================
struct AiMaskPreviewSampleUniforms {
  uint dst_w;
  uint dst_h;
  uint src_w;
  uint src_h;
  uint flip_mode;
  uint _pad0;
  uint _pad1;
  uint _pad2;
  float4 crop;   // upright crop box (x0, y0, x1, y1), identity when disabled
  float4 row0;
  float4 row1;
  float4 row2;
  float exposure;
  float _pad3;
  float _pad4;
  float _pad5;
  // Stage 2.5 ashift+lens warp (filled from the SAME AShiftLensUniforms the render
  // pipeline dispatches ashift_lens_warp_f4 with, via build_ashift_lens_uniforms).
  // has_geo_warp == 0 reproduces the pre-v0.9.3 un-warped sampling bit-exactly.
  uint has_geo_warp;
  uint _pad6;
  uint _pad7;
  uint _pad8;
  float4 geo_row0;
  float4 geo_row1;
  float4 geo_row2;
  float par;
  float k1;
  float k2;
  float _pad9;
};

kernel void ai_mask_preview_sample_f4(device const float4* src [[buffer(0)]],
                                      device float4* dst [[buffer(1)]],
                                      constant AiMaskPreviewSampleUniforms& u [[buffer(2)]],
                                      uint2 gid [[thread_position_in_grid]]) {
  if (gid.x >= u.dst_w || gid.y >= u.dst_h) return;
  const float2 out_uv = (float2(gid) + 0.5f) / float2(float(u.dst_w), float(u.dst_h));
  // The AI preview must show the SAME composition the graded render shows: when
  // Stage 2.5 warped the work frame (ashift homography H + Brown-Conrady k1/k2 +
  // pixel aspect), map out_uv through the identical inverse sampling geometry
  // (line-for-line with ashift_lens_warp_f4) so AI masks stay pixel-tight on the
  // warped content. Identity warp takes the un-warped fast path (bit-exact v0.9.2).
  float2 up_uv;
  if (u.has_geo_warp != 0u) {
    float2 p = out_uv * 2.0f - 1.0f;
    p.x *= u.par;
    float3 hp = float3(dot(u.geo_row0.xyz, float3(p, 1.0f)),
                       dot(u.geo_row1.xyz, float3(p, 1.0f)),
                       dot(u.geo_row2.xyz, float3(p, 1.0f)));
    float2 q = hp.xy / max(fabs(hp.z), 1e-5f) * sign(hp.z);
    float r2 = dot(q, q);
    float dist = 1.0f + u.k1 * r2 + u.k2 * r2 * r2;
    float2 uv_g = (q * dist) * 0.5f + 0.5f;
    up_uv = float2(mix(u.crop.x, u.crop.z, uv_g.x), mix(u.crop.y, u.crop.w, uv_g.y));
  } else {
    up_uv = float2(mix(u.crop.x, u.crop.z, out_uv.x), mix(u.crop.y, u.crop.w, out_uv.y));
  }
  float2 sen_uv = up_uv;
  if (u.flip_mode == 3u) sen_uv = float2(1.0f - up_uv.x, 1.0f - up_uv.y);
  else if (u.flip_mode == 6u) sen_uv = float2(up_uv.y, 1.0f - up_uv.x);
  else if (u.flip_mode == 5u) sen_uv = float2(1.0f - up_uv.y, up_uv.x);

  const float sx = sen_uv.x * float(u.src_w) - 0.5f;
  const float sy = sen_uv.y * float(u.src_h) - 0.5f;
  const int x0 = clamp(int(floor(sx)), 0, int(u.src_w) - 1);
  const int y0 = clamp(int(floor(sy)), 0, int(u.src_h) - 1);
  const int x1 = min(x0 + 1, int(u.src_w) - 1);
  const int y1 = min(y0 + 1, int(u.src_h) - 1);
  const float fx = clamp(sx - float(x0), 0.0f, 1.0f);
  const float fy = clamp(sy - float(y0), 0.0f, 1.0f);
  const float4 c00 = src[uint(y0) * u.src_w + uint(x0)];
  const float4 c10 = src[uint(y0) * u.src_w + uint(x1)];
  const float4 c01 = src[uint(y1) * u.src_w + uint(x0)];
  const float4 c11 = src[uint(y1) * u.src_w + uint(x1)];
  const float3 cam = mix(mix(c00.rgb, c10.rgb, fx), mix(c01.rgb, c11.rgb, fx), fy);
  const float3 rec2020 = float3(dot(u.row0.xyz, cam), dot(u.row1.xyz, cam), dot(u.row2.xyz, cam));
  dst[gid.y * u.dst_w + gid.x] = float4(max(rec2020 * u.exposure, 0.0f), 1.0f);
}

kernel void ai_preview_bgra8_from_f4(device const float4* src [[buffer(0)]],
                                     device uchar4* dst_bgra [[buffer(1)]],
                                     constant AiPreviewUniforms& u [[buffer(2)]],
                                     uint2 gid [[thread_position_in_grid]]) {
  if (gid.x >= u.dst_w || gid.y >= u.dst_h) return;
  uint sx = min(uint((float(gid.x) + 0.5f) * (float(u.src_w) / float(u.dst_w))), u.src_w - 1u);
  uint sy = min(uint((float(gid.y) + 0.5f) * (float(u.src_h) / float(u.dst_h))), u.src_h - 1u);
  float3 rgb = max(src[sy * u.src_w + sx].rgb * u.exposure, 0.0f);
  // Highlight-preserving chromaticity-intact luminance Reinhard (asymptote = 1.0):
  // prevents exposure-lifted glowing sheet music & floodlit bricks from hard-clipping
  // to flat (255,255,255) while keeping saturated fabrics (e.g. red scarves) vivid.
  const float y_in = max(0.2627f * rgb.r + 0.6780f * rgb.g + 0.0593f * rgb.b, 0.0f);
  const float y_out = y_in / (1.0f + y_in);
  rgb = (y_in > 1e-6f) ? (rgb * (y_out / y_in)) : float3(0.0f);
  // Soft per-channel shoulder only for out-of-gamut spikes > 1.0 so no channel clips flat.
  rgb = rgb / max(float3(1.0f), 0.15f + 0.85f * max(rgb, float3(1.0f)));
  float3 srgb = rec2020_to_srgb_approx(rgb);
  dst_bgra[gid.y * u.dst_w + gid.x] = uchar4(
      uchar(srgb.b * 255.0f + 0.5f),
      uchar(srgb.g * 255.0f + 0.5f),
      uchar(srgb.r * 255.0f + 0.5f),
      255);
}

// =============================================================================
// 2. EDGE-AWARE BILATERAL GUIDED AI MASK REFINEMENT (Full-Res FP32!)
// =============================================================================
static inline float ai_mask_refine_value(device const float4* img,
                                         uint w, uint h, uint2 gid,
                                         device const float* coarse_mask,
                                         uint raw_mask_w, uint raw_mask_h,
                                         float2 uv, float2 uv_step_x, float2 uv_step_y,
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

  (void)has_fg_seed;
  (void)fg_color;
  (void)bg_color;

  const uint idx = gid.y * w + gid.x;
  auto to_perceptual = [](float3 lin) -> float3 {
    float3 c = max(lin, 0.0f);
    return c / (c + 0.10f);
  };
  float3 c_perc = to_perceptual(img[idx].rgb);
  // 5x5 Perceptual Joint Bilateral Guided Filter (1px step): snaps SAM 3.1 / BiRefNet v2
  // edges cleanly to high-contrast boundaries (e.g. bright fingers over dark headwear)
  // without blurring across narrow inter-finger gaps.
  float acc = 0.0f;
  float wsum = 0.0f;
  const float inv_col = 1.0f / 0.008f;
  for (int dy = -2; dy <= 2; ++dy) {
    int ny = clamp(int(gid.y) + dy, 0, int(h) - 1);
    for (int dx = -2; dx <= 2; ++dx) {
      int nx = clamp(int(gid.x) + dx, 0, int(w) - 1);
      float3 nb_perc = to_perceptual(img[uint(ny) * w + uint(nx)].rgb);
      float3 dc = nb_perc - c_perc;
      float wgt = exp(-float(dx * dx + dy * dy) * 0.25f - dot(dc, dc) * inv_col);
      float2 tap_uv = uv + uv_step_x * float(dx) + uv_step_y * float(dy);
      float m = sample_coarse(tap_uv);
      acc += m * wgt;
      wsum += wgt;
    }
  }
  float val = acc / max(wsum, 1e-6f);

  // Optional box prompt constraint (for mode == "box" only; never set for mode == "exemplar")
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
  const float2 uv_step_x = float2(1.0f / float(u.width), 0.0f);
  const float2 uv_step_y = float2(0.0f, 1.0f / float(u.height));
  const float val = ai_mask_refine_value(img, u.width, u.height, gid, coarse_mask,
                                         u.raw_mask_w, u.raw_mask_h, uv, uv_step_x, uv_step_y,
                                         u.has_box, u.has_fg_seed, u.feather,
                                         u.box, u.fg_color, u.bg_color, u.invert);
  mask_out[idx] = clamp(val * u.opacity, 0.0f, 1.0f);
}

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
  // Stage 2.5 inverse geometry (only filled when has_geo_warp != 0): geo_row0..2
  // hold the INVERSE of the ashift homography H (host-computed), par/k1/k2 match
  // the forward AShiftLensUniforms so the canonical sensor matte tracks the same
  // warp the render (and the AI preview) applied. Identity warp = legacy path.
  uint has_geo_warp;
  uint _pad1;
  // Explicit pads so Metal matches the C++ AiMaskSensorRefineUniformsGPU
  // field-for-field (zero implicit padding): geo_row0 sits at byte 128 in both.
  uint _pad1a;
  uint _pad1b;
  float4 geo_row0;
  float4 geo_row1;
  float4 geo_row2;
    float par;
    float k1;
    float k2;
    float _pad2;
};

// Inverse of the Stage 2.5 forward map (out_uv -> unwarped crop uv): given an
// UNWARPED crop-region uv, recover the warped out_uv whose ashift_lens_warp_f4
// sample landed there. Radial k1/k2 is inverted with 2 fixed-point iterations
// (converges to <0.01 px at photographic distortion and stays finite and bounded
// even under extreme warp, thanks to the max(|dist|,1e-6)/max(|v.z|,1e-5) guards),
// H with the host-computed inverse homography (par is un-multiplied after H^-1,
// mirroring p.x *= par).
static inline float2 ai_geo_warp_inverse_uv(float2 s_uv,
                                            constant AiMaskSensorRefineUniforms& u) {
  float2 p_g = s_uv * 2.0f - 1.0f;
  float2 q = p_g;
  for (int it = 0; it < 2; ++it) {
    float r2 = dot(q, q);
    float dist = 1.0f + u.k1 * r2 + u.k2 * r2 * r2;
    q = p_g / max(fabs(dist), 1e-6f);
  }
  float3 v = float3(dot(u.geo_row0.xyz, float3(q, 1.0f)),
                    dot(u.geo_row1.xyz, float3(q, 1.0f)),
                    dot(u.geo_row2.xyz, float3(q, 1.0f)));
  float2 pj = v.xy / max(fabs(v.z), 1e-5f) * sign(v.z);
  float2 p = float2(pj.x / max(u.par, 1e-6f), pj.y);
  return p * 0.5f + 0.5f;
}

kernel void ai_mask_sensor_refine_f4(device const float4* img [[buffer(0)]],
                                     device const float* coarse_mask [[buffer(1)]],
                                     device float* mask_out [[buffer(2)]],
                                     constant AiMaskSensorRefineUniforms& u [[buffer(3)]],
                                     uint2 gid [[thread_position_in_grid]]) {
  if (gid.x >= u.width || gid.y >= u.height) return;
  const float2 sen_uv = (float2(gid) + 0.5f) / float2(float(u.width), float(u.height));
  float2 up_uv = sen_uv;
  float2 up_step_x = float2(1.0f / float(u.width), 0.0f);
  float2 up_step_y = float2(0.0f, 1.0f / float(u.height));
  if (u.flip_mode == 3u) {
    up_uv = float2(1.0f - sen_uv.x, 1.0f - sen_uv.y);
    up_step_x = float2(-up_step_x.x, 0.0f);
    up_step_y = float2(0.0f, -up_step_y.y);
  } else if (u.flip_mode == 6u) {
    up_uv = float2(1.0f - sen_uv.y, sen_uv.x);
    up_step_x = float2(0.0f, up_step_x.x);
    up_step_y = float2(-up_step_y.y, 0.0f);
  } else if (u.flip_mode == 5u) {
    up_uv = float2(sen_uv.y, 1.0f - sen_uv.x);
    up_step_x = float2(0.0f, -up_step_x.x);
    up_step_y = float2(up_step_y.y, 0.0f);
  }
  const float2 crop_dim = max(u.crop.zw - u.crop.xy, float2(1e-5f));
  float2 uv = clamp((up_uv - u.crop.xy) / crop_dim, 0.0f, 1.0f);
  float2 uv_step_x = up_step_x / crop_dim;
  float2 uv_step_y = up_step_y / crop_dim;
  if (u.has_geo_warp != 0u) {
    // The coarse matte lives in the WARPED photo space; map the unwarped
    // crop uv (and its feather derivative probes) through the inverse warp.
    const float2 uv0 = ai_geo_warp_inverse_uv(uv, u);
    uv_step_x = ai_geo_warp_inverse_uv(uv + uv_step_x, u) - uv0;
    uv_step_y = ai_geo_warp_inverse_uv(uv + uv_step_y, u) - uv0;
    uv_step_x = float2(clamp(uv0.x + uv_step_x.x, 0.0f, 1.0f), clamp(uv0.y + uv_step_x.y, 0.0f, 1.0f)) - uv0;
    uv_step_y = float2(clamp(uv0.x + uv_step_y.x, 0.0f, 1.0f), clamp(uv0.y + uv_step_y.y, 0.0f, 1.0f)) - uv0;
    uv = uv0;
  }
  const uint2 gg = uint2(min(u.src_w - 1u, uint(sen_uv.x * float(u.src_w))),
                         min(u.src_h - 1u, uint(sen_uv.y * float(u.src_h))));
  mask_out[gid.y * u.width + gid.x] =
      clamp(ai_mask_refine_value(img, u.src_w, u.src_h, gg, coarse_mask,
                                 u.raw_mask_w, u.raw_mask_h, uv, uv_step_x, uv_step_y,
                                 u.has_box, u.has_fg_seed, u.feather,
                                 u.box, u.fg_color, u.bg_color, u.invert), 0.0f, 1.0f);
}
