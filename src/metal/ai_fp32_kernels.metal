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
  // B15 residual: when the file carries no usable EXIF ISO (PNG/TIFF/HEIC and
  // any already-processed export) the range sigmas cannot come from an ISO
  // model, so the frame's own noise floor is measured by
  // `ai_noise_hist_f4`/`ai_noise_resolve_f4` and lands in `noise_est[0]`.
  // In that mode luma_sigma/chroma_sigma carry the *gain* applied to that
  // estimate instead of an absolute perceptual distance.
  uint use_measured_noise;
  // Weight of the 1-3 px ("Nyquist octave") detail band returned by the DWT
  // stage. 1.0 for RAW frames whose EXIF ISO pins the noise model; lower when the
  // noise floor is measured on an already-processed export, where the finest
  // octave of the denoise residual is indistinguishable from the grain the user
  // asked to remove (see ai_dwt_detail_recover_f4).
  float fine_gain;
  uint _pad1;
  uint _pad2;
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
// Black level for a raw sensor coordinate, resolved through the ACTIVE-area
// parity so an odd left/top margin (or a rawprepare crop) can never shift lanes.
//
// CRITICAL (B14): `RawImageInfo::black[4]` is populated in LibRaw 2x2 CFA
// *position* order (raster: (0,0),(1,0),(0,1),(1,1)), exactly like the RCD
// demosaic kernel's `u.black[q]` with `q = ((gy&1)<<1) | (gx&1)`. It is NOT
// channel-code ordered, so indexing it with a channel code (0=R 1=G 2=B 3=G2)
// swaps the G2/B lanes on RGGB-family patterns and injects a colour cast whenever
// black levels are asymmetric between green2 and blue (quad-Bayer/phone DNGs,
// blackframes).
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
// The Vision/CoreML segmenter is not invariant to its input: run the SAME photo
// through a graph that grades +1.5 EV first and the instance matte collapses
// (measured on _DSC1657: 0.743 -> 0.425 coverage), and the matte also drifts
// with the render scale because a 750px preview and a full-res preview are built
// from differently resampled pixels. A mask must be a property of the PHOTO, not
// of the render: `ai_mask_preview_sample_f4` therefore snapshots the ANE preview
// from the pre-grade sensor frame (post-demosaic, pre-anything-else) in SENSOR
// orientation, honouring the final upright flip and the crop box. Every AI mask
// in a render — and the canonical `ai_mask export_png` matte — then sees exactly
// the same bytes at exactly the same resolution, whatever ran before it.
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
  // The render's OWN `colorin` matrix (camera primaries -> linear Rec2020). The
  // demosaiced sensor frame is un-converted camera RGB, so skipping this handed
  // Vision an out-of-gamut image: floodlit ISO-4000 portraits then produced zero
  // face detections and `ai.skin` fell through to a whole-frame Lab locus.
  float4 row0;
  float4 row1;
  float4 row2;
  // Host-computed scene-linear auto-exposure (>= 1.0, highlight-capped) so a
  // dark frame lands in the display range Vision/CoreML expect.
  float exposure;
  float _pad3;
  float _pad4;
  float _pad5;
};

kernel void ai_mask_preview_sample_f4(device const float4* src [[buffer(0)]],
                                      device float4* dst [[buffer(1)]],
                                      constant AiMaskPreviewSampleUniforms& u [[buffer(2)]],
                                      uint2 gid [[thread_position_in_grid]]) {
  if (gid.x >= u.dst_w || gid.y >= u.dst_h) return;
  const float2 out_uv = (float2(gid) + 0.5f) / float2(float(u.dst_w), float(u.dst_h));
  // Preview frame == cropped upright work frame; walk back to the sensor frame.
  const float2 up_uv = float2(mix(u.crop.x, u.crop.z, out_uv.x), mix(u.crop.y, u.crop.w, out_uv.y));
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
  // Same conversion the pipeline's `colorin` performs (identity for already-Rec2020
  // RGB input), then the auto-exposure lift. Both are cached with the preview, so
  // every AI mask in a render and the `export_png` matte share identical bytes.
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
// The bilateral taps must walk the coarse frame, not the guide frame: the guide
// and the coarse matte only share a coordinate frame for the upright compositing
// matte (where `uv_step_*` degenerates to 1/width, 1/height). The sensor-space
// export renders the guide in SENSOR orientation while the matte lives in upright
// space, so the caller passes the rotated (and crop-scaled) per-pixel steps.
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

  const uint idx = gid.y * w + gid.x;
  float3 c_rgb = img[idx].rgb;
  // 5x5 Joint Bilateral Guided Filter: snaps ANE mask edges to crisp full-res image edges!
  float acc = 0.0f;
  float wsum = 0.0f;
  const float inv_col = 1.0f / 0.015f;
  for (int dy = -2; dy <= 2; ++dy) {
    int ny = clamp(int(gid.y) + dy * 2, 0, int(h) - 1);
    for (int dx = -2; dx <= 2; ++dx) {
      int nx = clamp(int(gid.x) + dx * 2, 0, int(w) - 1);
      float3 nb_rgb = img[uint(ny) * w + uint(nx)].rgb;
      float3 dc = nb_rgb - c_rgb;
      float wgt = exp(-float(dx * dx + dy * dy) * 0.2f - dot(dc, dc) * inv_col);
      // Walk the COARSE frame: center uv plus the per-guide-pixel steps.
      float2 tap_uv = uv + uv_step_x * float(dx * 2) + uv_step_y * float(dy * 2);
      float m = sample_coarse(tap_uv);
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
  // Guide frame == coarse frame here, so one guide pixel is one 1/dim step.
  const float2 uv_step_x = float2(1.0f / float(u.width), 0.0f);
  const float2 uv_step_y = float2(0.0f, 1.0f / float(u.height));
  // `u.opacity` is the CONSUMER weight (blend opacity / ai_mask_strength); the
  // refine core itself always returns a canonical 0..1 detection matte.
  const float val = ai_mask_refine_value(img, u.width, u.height, gid, coarse_mask,
                                         u.raw_mask_w, u.raw_mask_h, uv, uv_step_x, uv_step_y,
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
  // the cropped-upright frame the ANE prompt/matte lives in, and carry the same
  // rotation into the per-pixel step so the bilateral taps walk upright space.
  float2 up_uv = sen_uv;
  float2 up_step_x = float2(1.0f / float(u.width), 0.0f);   // guide column (sensor +x)
  float2 up_step_y = float2(0.0f, 1.0f / float(u.height));  // guide row    (sensor +y)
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
  const float2 uv = clamp((up_uv - u.crop.xy) / crop_dim, 0.0f, 1.0f);
  const float2 uv_step_x = up_step_x / crop_dim;
  const float2 uv_step_y = up_step_y / crop_dim;
  // Guide image lookup (identical dimensions unless a rawprepare crop overrides).
  const uint2 gg = uint2(min(u.src_w - 1u, uint(sen_uv.x * float(u.src_w))),
                         min(u.src_h - 1u, uint(sen_uv.y * float(u.src_h))));
  mask_out[gid.y * u.width + gid.x] =
      clamp(ai_mask_refine_value(img, u.src_w, u.src_h, gg, coarse_mask,
                                 u.raw_mask_w, u.raw_mask_h, uv, uv_step_x, uv_step_y,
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

// B15: ONE consistent perceptual transfer. The old path did `sqrt(rgb)` on the
// RGB triple and only then computed Rec.2020 luma, which mixes transfer-domain
// channels into a "luminance" that was never luminance. Now luma/chroma are
// separated in the LINEAR Rec.2020 domain and both are encoded with the exact
// sRGB piecewise OETF (signed for the two opponent chroma planes), so the
// bilateral distances are perceptual. The matching exact inverse (EOTF) is not
// needed: the encode/decode round trip happens in `rgb_to_opp_perc` ->
// `opp_gamut_map`, both of which stay in linear light.
static inline float srgb_oetf_f(float v) {
  v = clamp(v, 0.0f, 1.0f);
  return (v <= 0.0031308f) ? (12.92f * v) : (1.055f * pow(v, 1.0f / 2.4f) - 0.055f);
}

// Signed perceptual encode of an opponent chroma plane (magnitude-only OETF, so
// negative chroma keeps its sign and decodes back to itself).
static inline float perc_encode_signed(float c) {
  return copysign(srgb_oetf_f(min(fabs(c), 1.0f)), c);
}

// Anscombe-style variance-stabilising transform for shot-noise-dominated data.
#define BT_VST_ALPHA 0.44f


static inline float3 vst_encode(float3 c) { return pow(max(c, 0.0f), BT_VST_ALPHA); }
static inline float3 vst_decode(float3 c) { return pow(max(c, 0.0f), 1.0f / BT_VST_ALPHA); }

static inline float3 rgb_to_opp_perc(float3 rgb) {
  float3 c = rgb_to_opp_linear(max(rgb, 0.0f));
  return float3(srgb_oetf_f(clamp(c.x, 0.0f, 1.0f)),
                perc_encode_signed(c.y), perc_encode_signed(c.z));
}

// Gamut-map an opponent triple by scaling ONLY chroma, so every RGB channel stays
// >= 0 while luma is reproduced exactly. Clamping a negative channel to 0 (the
// old behaviour) injected one-sided energy: on noisy frames the clamp fires far
// more often on the dark side of the noise distribution than on the bright side,
// which is what lifted the median of the whole render (+1.3/255 p50 on ISO 10000).
static inline float3 opp_gamut_map(float3 o) {
  const float Y = o.x, Cb = o.y, Cr = o.z;
  // r = Y + Cr, b = Y + Cb, g = Y - 0.38754*Cr - 0.08746*Cb (exact Rec.2020 inverse)
  const float g_cr = -0.38754f, g_cb = -0.08746f;
  const float mc = min(min(Cr, Cb), g_cr * Cr + g_cb * Cb);
  float t = 1.0f;
  if (mc < 0.0f && Y > 0.0f) t = clamp(-Y / mc, 0.0f, 1.0f);
  return opp_to_rgb_linear(float3(Y, t * Cb, t * Cr));
}

// -----------------------------------------------------------------------------
// FRAME NOISE FLOOR (perceptual Rec.2020 luma, robust median-of-Laplacian)
// -----------------------------------------------------------------------------
// The RGB denoiser needs to know how much noise the frame actually carries. EXIF
// ISO gives that for RAW, but processed inputs (PNG/TIFF/HEIC, and every export
// that already went through another converter) carry either no ISO or a bogus
// "ISO 100" tag - which is exactly the B15a bug: the denoiser silently switched
// itself off for the files a user denoises by hand.
//
// The estimate is a robust MODE of the 4-neighbour Laplacian residual histogram
// in the same perceptual luma domain the bilateral measures distances in. For
// additive noise of std `s` the residual has std `1.118*s`, so
// `sigma = d_peak/0.754`, where `d_peak` is the most populated residual scale.
//
// Why the MODE and not the median: a frame is not one noise field, it is noise
// PLUS content. Content (texture, a high-frequency checker, a brick wall) has no
// characteristic scale - its residual energy is spread over a whole octave-range
// of bins - while the noise of a flat area lands in ONE bin. The median silently
// answers "what does the 50th percentile pixel look like", so a frame that is
// half smooth-noise and half fine texture reported the *texture* scale and the
// denoiser kept second-guessing itself; the mode answers "what is the dominant
// residual scale", which is the noise.
//
// Pixels at the quantization floor (bin 0: `|d|` of a 8/16-bit deck, i.e. dead
// flat areas) are excluded because they carry no noise information, and a frame
// whose peak holds < 2% of the samples is treated as noise-free (sigma 0 => the
// denoiser is a bit-exact identity). `|d|` maps to bin `(log2(|d|)+16)*8`
// (8 bins/octave over 1.5e-5 .. 1.0) so the estimate spans 0.02/255 (pristine
// synthetic render) to 200/255 (pure noise) with 9% steps.
//
// Everything stays on the GPU: the histogram is resolved into a 4-byte FP32
// buffer that the denoise kernel reads in the SAME command buffer (Metal
// guarantees dispatch order), so there is no CPU readback and no sync.
struct AiNoiseEstUniforms {
  uint width;         // row stride of `src`
  uint height;
  uint sampling;      // pixel stride of the measurement lattice (>= 1)
};

#define BT_NOISE_HIST_BINS 128u
#define BT_NOISE_BINS_PER_OCT 8.0f
#define BT_NOISE_HIST_LO_LOG2 16.0f

kernel void ai_noise_hist_f4(device const float4* src [[buffer(0)]],
                             device atomic_uint* hist [[buffer(1)]],
                             constant AiNoiseEstUniforms& u [[buffer(2)]],
                             uint2 gid [[thread_position_in_grid]]) {
  const int s = int(max(u.sampling, 1u));
  const int x = int(gid.x) * s;
  const int y = int(gid.y) * s;
  const int W = int(u.width), H = int(u.height);
  if (x < 1 || y < 1 || x >= W - 1 || y >= H - 1) return;
  const uint row = u.width;
  const uint i = uint(y) * row + uint(x);
  const float3 L = float3(0.2627f, 0.6780f, 0.0593f);
  const float3 c = max(src[i].rgb, 0.0f);
  const float cl = srgb_oetf_f(clamp(dot(c, L), 0.0f, 1.0f));
  const float nb = 0.25f * (srgb_oetf_f(clamp(dot(max(src[i - 1u].rgb, 0.0f), L), 0.0f, 1.0f)) +
                            srgb_oetf_f(clamp(dot(max(src[i + 1u].rgb, 0.0f), L), 0.0f, 1.0f)) +
                            srgb_oetf_f(clamp(dot(max(src[i - row].rgb, 0.0f), L), 0.0f, 1.0f)) +
                            srgb_oetf_f(clamp(dot(max(src[i + row].rgb, 0.0f), L), 0.0f, 1.0f)));
  const float d = fabs(cl - nb);
  const uint bin = uint(clamp((log2(max(d, 1e-6f)) + BT_NOISE_HIST_LO_LOG2) *
                                  BT_NOISE_BINS_PER_OCT, 0.0f,
                              float(BT_NOISE_HIST_BINS - 1u)));
  atomic_fetch_add_explicit(&hist[bin], 1u, memory_order_relaxed);
}

kernel void ai_noise_resolve_f4(device atomic_uint* hist [[buffer(0)]],
                                device float* out [[buffer(1)]],
                                constant AiNoiseEstUniforms& u [[buffer(2)]]) {
  uint total = 0u;
  uint peak_bin = 0u;
  uint peak_count = 0u;
  for (uint i = 0u; i < BT_NOISE_HIST_BINS; ++i) {
    const uint c = atomic_load_explicit(&hist[i], memory_order_relaxed);
    total += c;
    // Bin 0 is the quantization floor (dead flat areas): no noise information.
    if (i >= 1u && c > peak_count) { peak_count = c; peak_bin = i; }
  }
  float sigma = 0.0f;
  // A peak that holds under 2% of the samples means the frame has no dominant
  // residual scale at all: a clean render (all of it at the quantization floor)
  // or pure content without noise. Report "no measurable noise" and stay an
  // identity instead of denoising a pristine file.
  if (total > 0u && peak_count >= (total + 49u) / 50u) {
    const float dpeak = exp2((float(peak_bin) + 0.5f) / BT_NOISE_BINS_PER_OCT -
                             BT_NOISE_HIST_LO_LOG2);
    sigma = dpeak / 0.754f;
  }
  out[0] = sigma;
  out[1] = float(total);
}

kernel void ai_rgb_denoise_f4(device const float4* src [[buffer(0)]],
                              device float4* dst [[buffer(1)]],
                              constant AiRgbDenoiseUniforms& u [[buffer(2)]],
                              device const float* noise_est [[buffer(3)]],
                              uint2 gid [[thread_position_in_grid]]) {
  if (gid.x >= u.width || gid.y >= u.height) return;
  const uint idx = gid.y * u.width + gid.x;
  const int W = int(u.width), H = int(u.height);
  const int st = int(max(u.step_stride, 1u));

  // Neighbour DISTANCES are measured in the perceptual (sRGB-OETF-encoded) domain
  // so the range kernel matches what the eye tolerates, but the ACCUMULATION is
  // linear. Averaging in the encoded domain is biased: the OETF is concave, so by
  // Jensen the decoded average of encoded samples is always brighter than the true
  // mean, which is what lifted the whole frame's median by ~0.7/255 even at zero
  // strength. Linear accumulation keeps the average physically exact.
  float3 c_perc = rgb_to_opp_perc(src[idx].rgb);
  float3 c_opp = rgb_to_opp_linear(vst_encode(src[idx].rgb));

  // Range sigmas arrive as PERCEPTUAL (sRGB-encoded) distances calibrated against
  // the sensor noise the frame actually carries, so the bilateral keeps rejecting
  // noise instead of degenerating into a box blur. The old code multiplied a
  // `0.16`-of-full-scale luma sigma by an ISO gain, producing range sigmas ~10x
  // the noise excursion: every neighbour got weight ~1, the 5x5 (plus stride-2
  // 9x9) pass became a box blur and 1-3 px skin/mortar texture collapsed
  // (band-pass retention 0.57 vs 0.91 for `denoiseprofile`).
  const float iso = (u.iso > 1.0f) ? u.iso : 1600.0f;
  const float low_iso = smoothstep(100.0f, 400.0f, iso);
  // Absolute perceptual range sigmas. With EXIF ISO they arrive precomputed from
  // the ISO noise model; without it (processed inputs) they are GAINS over the
  // noise floor measured on this very frame, so a clean PNG stays a bit-exact
  // identity while a noisy export denoises as hard as the user asked.
  float lsig = u.luma_sigma, csig = u.chroma_sigma;
  if (u.use_measured_noise != 0u) {
    const float nm = max(noise_est[0], 1e-5f);
    // The recorded floor is a sigma, and the measured-path gains are multiples of
    // it (see metal_engine.mm), so the range sigmas may legitimately reach well
    // past the ISO model's ~0.09 ceiling on a badly noisy export. The floor is
    // applied ONLY to a channel the user actually enabled: `strength: 0` /
    // `chroma_strength: 0` must stay an exact zero, not a hidden 0.0015/0.004
    // range sigma that averages a little anyway.
    lsig = (u.luma_sigma > 1e-6f) ? clamp(u.luma_sigma * nm, 0.0015f, 0.30f) : 0.0f;
    csig = (u.chroma_sigma > 1e-6f) ? clamp(u.chroma_sigma * nm, 0.004f, 0.35f) : 0.0f;
  } else {
    // EXIF-ISO path: below the low-ISO knee the noise model has nothing left to
    // remove, so the range sigma is faded towards 0 with the ISO. Fading the
    // WEIGHT instead (the previous bug) zeroed `inv_ly`, which made every 5x5
    // neighbour weight exp(0) = 1: an unconditional spatial gaussian blur on
    // every base-ISO frame, with the user's `strength` disconnected there.
    lsig *= low_iso;
  }
  // Both channels inert: a true bit-exact identity with no VST round-trip.
  if (lsig <= 1e-6f && csig <= 1e-6f) { dst[idx] = src[idx]; return; }
  const float inv_ly = 1.0f / max(lsig * lsig, 1e-8f);
  const float inv_ch = 1.0f / max(csig * csig, 1e-8f);

  float acc_y = c_opp.x, wy_sum = 1.0f;
  float2 acc_c = c_opp.yz;
  float wc_sum = 1.0f;

  for (int dy = -2; dy <= 2; ++dy) {
    int ny = clamp(int(gid.y) + dy * st, 0, H - 1);
    for (int dx = -2; dx <= 2; ++dx) {
      if (dx == 0 && dy == 0) continue;
      int nx = clamp(int(gid.x) + dx * st, 0, W - 1);
      const float3 nsrc = src[uint(ny) * u.width + uint(nx)].rgb;
      float3 nb = rgb_to_opp_perc(nsrc);
      float dy_diff = nb.x - c_perc.x;
      float2 dc_diff = nb.yz - c_perc.yz;
      float sp = exp(-float(dx * dx + dy * dy) * 0.16f);
      // A disabled channel takes no neighbour weight at all, so its accumulator
      // collapses to the centre pixel exactly (the sums stay 1).
      float wy = (lsig > 1e-6f) ? sp * exp(-(dy_diff * dy_diff) * inv_ly) : 0.0f;
      float wc = (csig > 1e-6f)
                     ? sp * exp(-(dot(dc_diff, dc_diff) + 0.35f * dy_diff * dy_diff) * inv_ch)
                     : 0.0f;
      const float3 nlin = rgb_to_opp_linear(vst_encode(nsrc));
      acc_y += nlin.x * wy;
      wy_sum += wy;
      acc_c += nlin.yz * wc;
      wc_sum += wc;
    }
  }

  // Variance-stabilised averaging: the accumulation above happens on sqrt(linear),
  // which is the Anscombe-style stabiliser for shot noise, and `vst_decode` squares
  // it back. This is not cosmetic: averaging noise in the linear domain and then
  // passing it through the concave display OETF makes every denoised frame report a
  // higher median than the noisy one (a plain 5x5 linear box blur lifts this frame's
  // p50 by +1.9/255 even though its linear mean is bit-exact). The sqrt domain
  // supplies the matching convex bias, so the render keeps the noisy frame's median
  // while the linear mean stays preserved.
  const float3 out_lin = vst_decode(opp_to_rgb_linear(float3(acc_y / wy_sum, acc_c / wc_sum)));
  dst[idx] = float4(opp_gamut_map(rgb_to_opp_linear(out_lin)), 1.0f);
}

// Exact Wavelet (À-Trous DWT) detail recovery matching the reference detail-recovery stage:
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
  constexpr float kw5[5] = {0.0625f, 0.25f, 0.375f, 0.25f, 0.0625f};

  float3 res_c = float3(0.0f);
  float3 res_lp = float3(0.0f);
  float3 res_lp5 = float3(0.0f);
  for (int dy = -2; dy <= 2; ++dy) {
    int ny = clamp(int(gid.y) + dy, 0, H - 1);
    for (int dx = -2; dx <= 2; ++dx) {
      int nx = clamp(int(gid.x) + dx, 0, W - 1);
      uint nidx = uint(ny) * u.width + uint(nx);
      float3 r = max(orig[nidx].rgb, 0.0f) - max(denoised[nidx].rgb, 0.0f);
      if (dx == 0 && dy == 0) res_c = r;
      res_lp5 += kw5[dy + 2] * kw5[dx + 2] * r;
      if (dx >= -1 && dx <= 1 && dy >= -1 && dy <= 1) {
        res_lp += kw[dy + 1] * kw[dx + 1] * r;
      }
    }
  }
  // Two zero-DC wavelet bands of the denoise residual: `fine` (the 1-3 px band the
  // 5x5 bilateral always eats) and `mid` (3-7 px structure, which the stride-2
  // pass removes as well). Both low-pass kernels have unity DC gain, so neither
  // band can shift the frame's mean/median. The old single fine band at
  // `detail_recovery` could only ever return ~35% of the highest octave, which is
  // why high-ISO skin stayed waxy: everything the denoiser removed at 3-7 px was
  // simply gone.
  const float dr = clamp(u.detail_recovery, 0.0f, 1.0f);
  const float dr_mid = clamp(2.0f * dr, 0.0f, 1.0f);
  const float dr_fine = dr * clamp(u.fine_gain, 0.0f, 1.0f);
  float3 fine = res_c - res_lp;
  float3 mid = res_lp - res_lp5;
  float3 fine_opp = rgb_to_opp_linear(fine);
  float3 mid_opp = rgb_to_opp_linear(mid);
  float dY = dr_fine * fine_opp.x + dr_mid * mid_opp.x;
  // Chroma detail is returned on the SAME two bands, but the mid band only at a
  // reduced gain: returning 3-7 px chroma at full weight resurrects the very
  // low-frequency colour mottling chroma NR just removed, while withholding it
  // entirely (the previous `fine`-only behaviour) made `chroma_strength` an
  // irreversible chroma eraser - an 8 px colour checker came back with 0% of its
  // colour texture. Half gain keeps the contract "detail returns, blotches do not".
  const float cd = clamp(u.chroma_detail, 0.0f, 1.0f);
  float2 dC = cd * (fine_opp.yz + 0.75f * mid_opp.yz);

  float3 base = max(denoised[idx].rgb, 0.0f);
  float yd = max(dot(base, float3(0.2627f, 0.6780f, 0.0593f)), 1e-6f);
  float new_y = max(yd + dY, 0.0f);
  // Luminance: hue-preserving gain. Chroma: bounded additive opponent delta.
  float3 outc = base * (new_y / yd) + opp_to_rgb_linear(float3(0.0f, dC.x, dC.y));
  // Bound the recovered band so no colour fringe / overshoot can reach ColorOut,
  // and gamut-map (luma-preserving) instead of clamping negative channels to zero.
  outc = min(outc, base * 4.0f + 0.05f);
  dst[idx] = float4(opp_gamut_map(rgb_to_opp_linear(outc)), 1.0f);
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

// =============================================================================
// 6. B16 RESIDUAL: LUMA/CHROMA SEPARATED SPATIAL SUPER-RESOLUTION
// =============================================================================
// A single MetalFX pass over RGB is a *detail-inventing* edge-directed scaler: it
// synthesizes plausible high-frequency structure on every plane it is handed. On
// clean brick/architecture that is exactly what "SR" should do, but on noisy
// high-ISO skin the chroma planes carry per-pixel sensor noise, and MetalFX
// happily reconstructs a maze pattern out of it (field report V12: chroma
// high-frequency energy 2.1x a plain Lanczos resample on a face, 1.95x on the
// brick, worst in the specular nose highlight).
//
// The fix keeps MetalFX on LUMA ONLY — where sharpness is wanted and where the
// eye reads detail — and resamples the two opponent chroma planes with a clean
// separable cubic B-spline (weights >= 0, no ringing, no edge-directed invention)
// after a light 3x3 gaussian pre-smoothing of the (noise carrying) chroma. Merging is an
// exact luma-preserving recombination through `opp_gamut_map`, so the output
// luma is bit-for-bit MetalFX's luma: zero tonal shift by construction.

struct AiUpscaleSplitUniforms {
  uint width;
  uint height;
};

// Full-res Rec.2020 linear RGB -> (Y in a replicated RGB texture) + (Cb,Cr).
kernel void ai_upscale_split_f4(device const float4* src [[buffer(0)]],
                                texture2d<float, access::write> y_tex [[texture(0)]],
                                texture2d<float, access::write> c_tex [[texture(1)]],
                                constant AiUpscaleSplitUniforms& u [[buffer(2)]],
                                uint2 gid [[thread_position_in_grid]]) {
  if (gid.x >= u.width || gid.y >= u.height) return;
  float3 rgb = max(src[gid.y * u.width + gid.x].rgb, 0.0f);
  float3 o = rgb_to_opp_linear(rgb);
  // Luma is replicated across RGB so MetalFX sees a normal colour texture.
  y_tex.write(float4(o.x, o.x, o.x, 1.0f), gid);
  c_tex.write(float4(o.y, o.z, 0.0f, 1.0f), gid);
}

// 3x3 gaussian [1,2,1]^2/16 on the opponent chroma planes at source resolution.
// Chroma noise is at the pixel Nyquist; any interpolation of unsmoothed chroma
// reproduces (or amplifies) it as low-frequency colour mottle.
struct AiUpscaleChromaUniforms {
  uint src_w;
  uint src_h;
  uint dst_w;
  uint dst_h;
  float radius;   // interpolation stretch: dst/src (2.0 or 4.0)
};

static inline float2 read_chroma(texture2d<float, access::read> t, int x, int y, uint w, uint h) {
  const int cx = clamp(x, 0, int(w) - 1);
  const int cy = clamp(y, 0, int(h) - 1);
  return t.read(uint2(uint(cx), uint(cy))).rg;
}

kernel void ai_upscale_chroma_smooth_f4(texture2d<float, access::read> src [[texture(0)]],
                                        texture2d<float, access::write> dst [[texture(1)]],
                                        constant AiUpscaleChromaUniforms& u [[buffer(0)]],
                                        uint2 gid [[thread_position_in_grid]]) {
  if (gid.x >= u.dst_w || gid.y >= u.dst_h) return;
  const int W = int(u.src_w), H = int(u.src_h);
  const int x = int(gid.x), y = int(gid.y);
  float2 acc = float2(0.0f);
  const float k[3] = {0.25f, 0.5f, 0.25f};
  for (int j = -1; j <= 1; ++j)
    for (int i = -1; i <= 1; ++i)
      acc += k[i + 1] * k[j + 1] * read_chroma(src, x + i, y + j, uint(W), uint(H));
  dst.write(float4(acc, 0.0f, 1.0f), gid);
}

// Mitchell-Netravali B=1, C=0: the pure cubic B-SPLINE. All weights are >= 0 and
// sum to 1, so the reconstruction is C2-continuous and cannot overshoot. That is
// exactly what chroma wants: a Catmull-Rom (B=0,C=0.5) kernel peaks near the
// passband edge and put back part of the chroma high-frequency energy this split
// is trying to remove.
static inline float cr_w(int i, float f) {
  // weights for taps at offsets -1,0,1,2 with fractional position f
  const float f2 = f * f, f3 = f2 * f;
  switch (i) {
    case -1: return (1.0f - 3.0f * f + 3.0f * f2 - f3) / 6.0f;
    case 0: return (4.0f - 6.0f * f2 + 3.0f * f3) / 6.0f;
    case 1: return (1.0f + 3.0f * f + 3.0f * f2 - 3.0f * f3) / 6.0f;
    default: return f3 / 6.0f;
  }
}

// Cubic B-spline chroma resample (edge-clamped). Deliberately NOT edge directed:
// an interpolator can only reproduce what is already there, so it can neither
// invent chroma maze nor ring on high-contrast edges the way Lanczos does.
kernel void ai_upscale_chroma_f4(texture2d<float, access::read> src [[texture(0)]],
                                 texture2d<float, access::write> dst [[texture(1)]],
                                 constant AiUpscaleChromaUniforms& u [[buffer(0)]],
                                 uint2 gid [[thread_position_in_grid]]) {
  if (gid.x >= u.dst_w || gid.y >= u.dst_h) return;
  const int W = int(u.src_w), H = int(u.src_h);
  const float sx = clamp((float(gid.x) + 0.5f) / u.radius - 0.5f, 0.0f, float(W - 1));
  const float sy = clamp((float(gid.y) + 0.5f) / u.radius - 0.5f, 0.0f, float(H - 1));
  const int x0 = int(floor(sx)), y0 = int(floor(sy));
  const float fx = sx - float(x0), fy = sy - float(y0);
  float2 acc = float2(0.0f);
  float wsum = 0.0f;
  for (int j = -1; j <= 2; ++j) {
    const float wy = cr_w(j, fy);
    for (int i = -1; i <= 2; ++i) {
      const float w = cr_w(i, fx) * wy;
      acc += w * read_chroma(src, x0 + i, y0 + j, uint(W), uint(H));
      wsum += w;
    }
  }
  // Guard against a degenerate weight sum (all-clamped corners); keeps chroma DC.
  acc = (fabs(wsum) > 1e-6f) ? acc / wsum : read_chroma(src, x0, y0, uint(W), uint(H));
  dst.write(float4(acc, 0.0f, 1.0f), gid);
}

// Merge: MetalFX luma + bicubic chroma, exactly luma preserving, then the bounded
// LUMINANCE-ONLY unsharp of B16 (hue-safe, cannot clip a channel independently).
kernel void ai_upscale_merge_f4(texture2d<float, access::read> y_tex [[texture(0)]],
                                texture2d<float, access::read> c_tex [[texture(1)]],
                                device float4* dst [[buffer(0)]],
                                constant AiMetalFxBridgeUniforms& u [[buffer(1)]],
                                uint2 gid [[thread_position_in_grid]]) {
  if (gid.x >= u.width || gid.y >= u.height) return;
  float3 o = float3(max(y_tex.read(gid).r, 0.0f), c_tex.read(gid).rg);
  if (u.sharpness > 1e-4f) {
    const int r = max(1, int(u.scale + 0.5f));
    const int xm = max(int(gid.x) - r, 0);
    const int xp = min(int(gid.x) + r, int(u.width) - 1);
    const int ym = max(int(gid.y) - r, 0);
    const int yp = min(int(gid.y) + r, int(u.height) - 1);
    const float y = o.x;
    const float y_nb = 0.25f * (y_tex.read(uint2(uint(xm), gid.y)).r + y_tex.read(uint2(uint(xp), gid.y)).r +
                               y_tex.read(uint2(gid.x, uint(ym))).r + y_tex.read(uint2(gid.x, uint(yp))).r);
    // Bounded relative high-pass on LUMA only: |ratio| <= 0.25.
    const float ratio = clamp((y - y_nb) / max(y, 0.02f), -0.25f, 0.25f);
    o.x = max(y * (1.0f + clamp(u.sharpness, 0.0f, 1.0f) * 0.30f * ratio), 0.0f);
  }
  dst[gid.y * u.width + gid.x] = float4(opp_gamut_map(o), 1.0f);
}
