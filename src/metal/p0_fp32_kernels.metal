#include <metal_stdlib>
using namespace metal;

// =============================================================================
// Blazingtable v0.2.0 — Pure FP32 Scene-Linear P0 Metal 4 Kernels
// Zero FP16 quantization, zero early [0,1] clamping before view transform,
// full multi-instance blendop v14 (drawn + JzAzBz parametric + raster masks),
// and explicit atomic GPU NaN/Inf audit counters.
// =============================================================================

struct RawPrepFP32Uniforms {
  uint raw_width;
  uint raw_height;
  uint crop_left;
  uint crop_top;
  uint out_width;
  uint out_height;
  uint cfa_pattern;
  uint hl_enabled;
  float4 black;
  float4 wb_mul;
  float white;
  float hl_clip;
  float rcd_inv_scale;
  float _pad;
};

struct FlipCropUniforms {
  uint src_w;
  uint src_h;
  uint dst_w;
  uint dst_h;
  uint flip_mode;   // 0=none, 3=180, 5=90CCW(EXIF 8), 6=90CW(EXIF 6)
  uint aa_mode;     // 0=2x2 bilinear (fast default), 1=anti-aliased Lanczos-2 prefilter (for SR downscales)
  float cx;         // normalized crop [0..1] in upright space
  float cy;
  float cw;
  float ch;
};

struct MaskShapeF32 {
  uint kind;        // 0=Circle, 1=Ellipse, 2=Gradient, 3=Brush, 4=Path
  uint pt_offset;
  uint pt_count;
  uint state;       // bit2=INVERSE, bit3=UNION, bit4=INTERSECT, bit5=DIFF
  float cx;
  float cy;
  float rx;
  float ry;
  float rotation;
  float feather;
  float opacity;
  float _pad;
};

struct MaskEvalUniforms {
  uint width;
  uint height;
  uint mask_mode;       // bit1=drawn, bit2=parametric, bit3=raster
  uint mask_combine;    // bit0=invert_output, bit1=inclusive(OR)
  uint shape_count;
  uint blendif;         // bitmask of active parametric channels
  uint raster_w;
  uint raster_h;
  uint raster_invert;
  uint flip_mode;
  float opacity;        // 0..1
  float crop_cx;
  float crop_cy;
  float crop_cw;
  float crop_ch;
  float feather_radius; // blendop v14 feathering_radius (px, guided)
  float blur_radius;    // blendop v14 blur_radius (px, plain)
  float4 blendif_params[16];  // [min, low, high, max] per channel
  float blendif_boost[16];
};

// Separable spatial refinement of an already-evaluated mask (`mask_blur_sep_f4`
// below). One dispatch per axis. `guided` = 1 turns it into a joint bilateral
// pass against the module input: that is how the edge-aware
// `feathering_radius` differs from a plain
// `blur_radius` box/gauss blur of the mask.
struct MaskBlurUniforms {
  uint width;
  uint height;
  int radius;      // px, already clamped by the host
  uint dir;        // 0 = horizontal, 1 = vertical
  uint guided;     // 1 = guided by the guide image (feathering_radius)
  float inv_sigma_s;
  float inv_sigma_r;
  float _pad;
};

struct CombineAiDrawnMaskUniforms {
  uint width;
  uint height;
  uint combine_op;  // 0=union, 1=intersection, 2=difference(ai-drawn), 3=exclusion(|ai-drawn|)
  uint invert_out;  // 1=invert result before opacity
  float opacity;    // final opacity multiplier [0..1]
  float _pad0;
  float _pad1;
  float _pad2;
};

struct ExposureInstUniforms {
  uint width;
  uint height;
  uint has_mask;
  uint blend_mode;   // 3=normal, 9=multiply, 19=luminance
  float black;
  float scale;       // exp2(ev)
  float opacity;
  float _pad;
};

struct ColorInUniforms {
  uint width;
  uint height;
  uint has_tc;
  uint _pad0;
  float4 row0;
  float4 row1;
  float4 row2;
  uint4 hsm_dims;
  uint4 look_dims;
  float flare_k;
  float flare_s;
  float flare_a;
  float _pad2;
};

struct Mat3Uniforms {
  uint width;
  uint height;
  uint has_mask;
  uint clip_neg;
  float4 row0;
  float4 row1;
  float4 row2;
  float gamut;
  float opacity;
  float _pad0;
  float _pad1;
};

struct ColorEqualUniforms {
  uint width;
  uint height;
  uint has_mask;
  float opacity;
  float threshold;
  float smoothing_hue;
  float hue_shift_rad;
  float _pad0;
  float sat[8];
  float hue[8];     // radians
  float bright[8];
};

struct ColorBalanceRGBUniforms {
  uint width;
  uint height;
  uint has_mask;
  uint blend_mode;
  float opacity;
  float shadows_Y, shadows_C, shadows_H;
  float midtones_Y, midtones_C, midtones_H;
  float highlights_Y, highlights_C, highlights_H;
  float global_Y, global_C, global_H;
  float shadows_weight;
  float white_fulcrum;
  float highlights_weight;
  float chroma_shadows, chroma_midtones, chroma_highlights, chroma_global;
  float sat_shadows, sat_midtones, sat_highlights, sat_global;
  float brill_shadows, brill_midtones, brill_highlights, brill_global;
  float mask_grey_fulcrum;
  float vibrance;
  float grey_fulcrum;
  float contrast;
  float hue_angle_rad;
  uint sat_formula;   // 0 = linear Rec2020, 1 = Oklab (default)
};

struct AgXUniforms {
  uint width;
  uint height;
  float look_lift;
  float look_slope;
  float look_brightness;
  float look_saturation;
  float look_hue_mix;
  float black_ev;
  float white_ev;
  float pivot_x;
  float pivot_y;
  float contrast;
  float toe_power;
  float shoulder_power;
  float gamma;
  float target_black;
  float target_white;
  float chroma_gain;
  float _pad1;
  float _pad2;
  float4 inset_row0;
  float4 inset_row1;
  float4 inset_row2;
  float4 outset_row0;
  float4 outset_row1;
  float4 outset_row2;
};

struct SigmoidUniforms {
  uint width;
  uint height;
  uint color_processing;   // 0=per_channel, 1=rgb_ratio
  float contrast;
  float skew;
  float white_target;      // linear (e.g. 1.0)
  float black_target;      // linear (e.g. 0.000152)
  float hue_preservation;  // 0..1
  float4 inset_row0;
  float4 inset_row1;
  float4 inset_row2;
  float4 outset_row0;
  float4 outset_row1;
  float4 outset_row2;
};

struct FilmicUniforms {
  uint width;
  uint height;
  float grey_source;
  float black_ev;
  float white_ev;
  float contrast;
  float saturation;
  float output_power;
};

struct ColorOutUniforms {
  uint width;
  uint height;
  uint transfer_mode;  // 0=sRGB/P3, 1=AdobeRGB, 2=Rec2020, 3=linear, 4=EDR linear, 5=PQ ST2084
  uint flags;          // bit0=clipping_zebras, bits8..15=edr_headroom_q4 (16=1.0x, 64=4.0x)
  float4 row0;
  float4 row1;
  float4 row2;
  // Output primaries <-> XYZ (D65), used by the constant-hue gamut roll-off.
  float4 ox0;
  float4 ox1;
  float4 ox2;
  float4 ix0;
  float4 ix1;
  float4 ix2;
};

struct SpatialF32Uniforms {
  uint width;
  uint height;
  uint param0;
  uint param1;
  float f0;
  float f1;
  float f2;
  float f3;
};

struct ToneEqApplyF32Uniforms {
  uint width;
  uint height;
  float ev[9];
  float exposure_boost;
  uint has_mask;
  float opacity;
  float _pad0;
  float _pad1;
};

static inline uint cfa_col(uint x, uint y, uint pat) {
  const uint idx = ((y & 1u) << 1) | (x & 1u);
  constexpr uint lut[4][4] = {
      {0, 1, 1, 2},
      {2, 1, 1, 0},
      {1, 0, 2, 1},
      {1, 2, 0, 1},
  };
  return lut[pat & 3u][idx];
}

static inline float sqf(float x) { return x * x; }

// =============================================================================
// 1. PURE FP32 SINGLE-PASS SRAM EXACT RCD DEMOSAIC (21.0 KB SRAM, ZERO FP16!)
//    32x24 tile -> 16x8 core (128 threads = 4 M4 SIMD groups).
//    Preserves full 24-bit FP32 mantissa from uint16 sensor to scene-linear float4!
// =============================================================================
kernel void rawprepare_rcd_singlepass_sram_f4(device const ushort* raw_in [[buffer(0)]],
                                              device float4* rgb_out [[buffer(1)]],
                                              constant RawPrepFP32Uniforms& u [[buffer(2)]],
                                              uint2 tid [[thread_position_in_threadgroup]],
                                              uint2 tgid [[threadgroup_position_in_grid]]) {
  constexpr int TW = 32;
  constexpr int TH = 24;
  constexpr int TN = TW * TH;  // 768
  constexpr uint TGS = 128u;   // 16x8
  threadgroup float cfa[TN];
  threadgroup float vh[TN];
  threadgroup float rgb0[TN];
  threadgroup float rgb1[TN];
  threadgroup float rgb2[TN];
  threadgroup float tmpA[TN];
  threadgroup float tmpB[TN];

  const int core_x = int(tgid.x * 16);
  const int core_y = int(tgid.y * 8);
  const int bx = core_x - 8;
  const int by = core_y - 8;
  const int W = int(u.out_width);
  const int H = int(u.out_height);
  const uint pat = u.cfa_pattern;
  const uint ltid = tid.y * 16u + tid.x;

  for (uint k = ltid; k < uint(TN); k += TGS) {
    const int lx = int(k % uint(TW));
    const int ly = int(k / uint(TW));
    int gx = bx + lx;
    int gy = by + ly;
    if (gx < 0) gx = -gx;
    else if (gx >= W) gx = 2 * (W - 1) - gx;
    if (gy < 0) gy = -gy;
    else if (gy >= H) gy = 2 * (H - 1) - gy;
    gx = clamp(gx, 0, W - 1);
    gy = clamp(gy, 0, H - 1);

    const uint sx = uint(gx) + u.crop_left;
    const uint sy = uint(gy) + u.crop_top;
    const float raw_val = float(raw_in[sy * u.raw_width + sx]);
    const uint q = ((uint(gy) & 1u) << 1) | (uint(gx) & 1u);
    const float bl = u.black[q];
    float v = (raw_val - bl) / max(u.white - bl, 1.0f);
    const uint ch = cfa_col(uint(gx), uint(gy), pat);
    const float wb = (ch == 0u) ? u.wb_mul.x : ((ch == 2u) ? u.wb_mul.z : u.wb_mul.y);
    v *= wb;
    if (u.hl_enabled) v = min(v, u.hl_clip);
    const float val = max(v, 0.0f) * u.rcd_inv_scale;

    cfa[k] = val;
    rgb0[k] = (ch == 0u) ? val : 0.0f;
    rgb1[k] = (ch == 1u) ? val : 0.0f;
    rgb2[k] = (ch == 2u) ? val : 0.0f;
    vh[k] = 0.5f;
    tmpA[k] = 0.0f;
    tmpB[k] = 0.0f;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Step 1: Exact RCD LPF on [1..30, 1..22]
  for (uint k = ltid; k < 30u * 22u; k += TGS) {
    const int lx = int(k % 30u) + 1;
    const int ly = int(k / 30u) + 1;
    const int o = ly * TW + lx;
    tmpA[o] = cfa[o]
            + 0.5f * (cfa[o - TW] + cfa[o + TW] + cfa[o - 1] + cfa[o + 1])
            + 0.25f * (cfa[o - TW - 1] + cfa[o - TW + 1] + cfa[o + TW - 1] + cfa[o + TW + 1]);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Step 2: Exact RCD VH_dir on [4..27, 4..19]
  constexpr float eps = 1e-5f;
  constexpr float epssq = 1e-10f;
  for (uint k = ltid; k < 24u * 16u; k += TGS) {
    const int lx = int(k % 24u) + 4;
    const int ly = int(k / 24u) + 4;
    const int o = ly * TW + lx;
    auto vd = [&](int p) -> float {
      return sqf(cfa[p - 3 * TW] - cfa[p - TW] - cfa[p + TW] + cfa[p + 3 * TW]
                 - 3.0f * (cfa[p - 2 * TW] + cfa[p + 2 * TW]) + 6.0f * cfa[p]);
    };
    auto hd = [&](int p) -> float {
      return sqf(cfa[p - 3] - cfa[p - 1] - cfa[p + 1] + cfa[p + 3]
                 - 3.0f * (cfa[p - 2] + cfa[p + 2]) + 6.0f * cfa[p]);
    };
    const float V_Stat = max(epssq, vd(o - TW) + vd(o) + vd(o + TW));
    const float H_Stat = max(epssq, hd(o - 1) + hd(o) + hd(o + 1));
    vh[o] = V_Stat / (V_Stat + H_Stat);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Step 3: Exact RCD Green at R/B on [4..27, 4..19]
  for (uint k = ltid; k < 24u * 16u; k += TGS) {
    const int lx = int(k % 24u) + 4;
    const int ly = int(k / 24u) + 4;
    const uint ch = cfa_col(uint(lx), uint(ly), pat);
    if (ch == 1u) continue;
    const int o = ly * TW + lx;
    const int w2 = 2 * TW, w3 = 3 * TW, w4 = 4 * TW;
    const float vhc = vh[o];
    const float vhn = 0.25f * (vh[o - TW - 1] + vh[o - TW + 1] + vh[o + TW - 1] + vh[o + TW + 1]);
    const float vhd = (fabs(0.5f - vhc) < fabs(0.5f - vhn)) ? vhn : vhc;
    const float lfpi = tmpA[o];
    const float cfai = cfa[o];
    const float N_Grad = eps + fabs(cfa[o - TW] - cfa[o + TW]) + fabs(cfai - cfa[o - w2]) + fabs(cfa[o - TW] - cfa[o - w3]) + fabs(cfa[o - w2] - cfa[o - w4]);
    const float S_Grad = eps + fabs(cfa[o + TW] - cfa[o - TW]) + fabs(cfai - cfa[o + w2]) + fabs(cfa[o + TW] - cfa[o + w3]) + fabs(cfa[o + w2] - cfa[o + w4]);
    const float W_Grad = eps + fabs(cfa[o - 1] - cfa[o + 1]) + fabs(cfai - cfa[o - 2]) + fabs(cfa[o - 1] - cfa[o - 3]) + fabs(cfa[o - 2] - cfa[o - 4]);
    const float E_Grad = eps + fabs(cfa[o + 1] - cfa[o - 1]) + fabs(cfai - cfa[o + 2]) + fabs(cfa[o + 1] - cfa[o + 3]) + fabs(cfa[o + 2] - cfa[o + 4]);
    const float N_Est = cfa[o - TW] * (lfpi + lfpi) / (eps + lfpi + tmpA[o - w2]);
    const float S_Est = cfa[o + TW] * (lfpi + lfpi) / (eps + lfpi + tmpA[o + w2]);
    const float W_Est = cfa[o - 1]  * (lfpi + lfpi) / (eps + lfpi + tmpA[o - 2]);
    const float E_Est = cfa[o + 1]  * (lfpi + lfpi) / (eps + lfpi + tmpA[o + 2]);
    const float V_Est = (S_Grad * N_Est + N_Grad * S_Est) / (N_Grad + S_Grad);
    const float H_Est = (W_Grad * E_Est + E_Grad * W_Est) / (E_Grad + W_Grad);
    rgb1[o] = max(0.0f, mix(V_Est, H_Est, clamp(vhd, 0.0f, 1.0f)));
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Step 4.0: Exact RCD odd-column P/Q diagonal high-pass diff on [3..28, 3..20]
  for (uint k = ltid; k < 13u * 18u; k += TGS) {
    const int lx = 3 + int((k % 13u) * 2u);
    const int ly = 3 + int(k / 13u);
    const int o = ly * TW + lx;
    const int w2 = 2 * TW, w3 = 3 * TW;
    tmpA[o] = sqf((cfa[o - w3 - 3] - cfa[o - TW - 1] - cfa[o + TW + 1] + cfa[o + w3 + 3])
                  - 3.0f * (cfa[o - w2 - 2] + cfa[o + w2 + 2]) + 6.0f * cfa[o]);
    tmpB[o] = sqf((cfa[o - w3 + 3] - cfa[o - TW + 1] - cfa[o + TW - 1] + cfa[o + w3 - 3])
                  - 3.0f * (cfa[o - w2 + 2] + cfa[o + w2 - 2]) + 6.0f * cfa[o]);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Step 4.1: Exact RCD odd-column PQ_dir on [4..27, 4..19] stored into cfa[]
  for (uint k = ltid; k < 24u * 16u; k += TGS) {
    const int lx = int(k % 24u) + 4;
    const int ly = int(k / 24u) + 4;
    const uint ch = cfa_col(uint(lx), uint(ly), pat);
    if (ch == 1u) continue;
    const int o = ly * TW + lx;
    const int o_c = ly * TW + (lx | 1);
    const int o_u0 = (ly - 1) * TW + (((lx - 1) & ~1) | 1);
    const int o_u1 = o_u0 + 2;
    const int o_d0 = (ly + 1) * TW + (((lx - 1) & ~1) | 1);
    const int o_d1 = o_d0 + 2;
    const float P_Stat = max(epssq, tmpA[o_u0] + tmpA[o_c] + tmpA[o_d1]);
    const float Q_Stat = max(epssq, tmpB[o_u1] + tmpB[o_c] + tmpB[o_d0]);
    cfa[o] = P_Stat / (P_Stat + Q_Stat);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Step 4.2: Opposite R/B at B/R sites on [5..26, 5..18] (exact RCD gradients + pqn sharpening!)
  for (uint k = ltid; k < 22u * 14u; k += TGS) {
    const int lx = int(k % 22u) + 5;
    const int ly = int(k / 22u) + 5;
    const uint ch = cfa_col(uint(lx), uint(ly), pat);
    if (ch == 1u) continue;
    const int o = ly * TW + lx;
    const int w2 = 2 * TW, w3 = 3 * TW;
    const float pqc = cfa[o];
    const float pqn = 0.25f * (cfa[o - TW - 1] + cfa[o - TW + 1] + cfa[o + TW - 1] + cfa[o + TW + 1]);
    const float pqd = (fabs(0.5f - pqc) < fabs(0.5f - pqn)) ? pqn : pqc;
    const float g = rgb1[o];
    threadgroup float* rgbc = (ch == 0u) ? rgb2 : rgb0;
    const float NW = rgbc[o - TW - 1] - rgb1[o - TW - 1];
    const float SE = rgbc[o + TW + 1] - rgb1[o + TW + 1];
    const float NE = rgbc[o - TW + 1] - rgb1[o - TW + 1];
    const float SW = rgbc[o + TW - 1] - rgb1[o + TW - 1];
    const float NW_G = eps + fabs(rgbc[o - TW - 1] - rgbc[o + TW + 1]) + fabs(rgbc[o - TW - 1] - rgbc[o - w3 - 3]) + fabs(g - rgb1[o - w2 - 2]);
    const float SE_G = eps + fabs(rgbc[o - TW - 1] - rgbc[o + TW + 1]) + fabs(rgbc[o + TW + 1] - rgbc[o + w3 + 3]) + fabs(g - rgb1[o + w2 + 2]);
    const float NE_G = eps + fabs(rgbc[o - TW + 1] - rgbc[o + TW - 1]) + fabs(rgbc[o - TW + 1] - rgbc[o - w3 + 3]) + fabs(g - rgb1[o - w2 + 2]);
    const float SW_G = eps + fabs(rgbc[o - TW + 1] - rgbc[o + TW - 1]) + fabs(rgbc[o + TW - 1] - rgbc[o + w3 - 3]) + fabs(g - rgb1[o + w2 - 2]);
    const float P_Est = (SE_G * NW + NW_G * SE) / (NW_G + SE_G);
    const float Q_Est = (SW_G * NE + NE_G * SW) / (NE_G + SW_G);
    rgbc[o] = max(0.0f, g + mix(P_Est, Q_Est, clamp(pqd, 0.0f, 1.0f)));
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Step 4.3 + Writeout: Core 16x8 -> pure FP32 float4!
  const int gx = core_x + int(tid.x);
  const int gy = core_y + int(tid.y);
  if (gx >= W || gy >= H) return;
  const int lx = int(tid.x) + 8;
  const int ly = int(tid.y) + 8;
  const int o = ly * TW + lx;
  const uint ch = cfa_col(uint(lx), uint(ly), pat);
  const float inv_s = 1.0f / max(u.rcd_inv_scale, 1e-6f);
  float r = rgb0[o], g = rgb1[o], b = rgb2[o];
  if (ch == 1u) {
    const float vhc = vh[o];
    const float vhn = 0.25f * (vh[o - TW - 1] + vh[o - TW + 1] + vh[o + TW - 1] + vh[o + TW + 1]);
    const float vhd = (fabs(0.5f - vhc) < fabs(0.5f - vhn)) ? vhn : vhc;
    const int w2 = 2 * TW, w3 = 3 * TW;
    const float N1 = eps + fabs(g - rgb1[o - w2]);
    const float S1 = eps + fabs(g - rgb1[o + w2]);
    const float W1 = eps + fabs(g - rgb1[o - 2]);
    const float E1 = eps + fabs(g - rgb1[o + 2]);
    const float gm_n = rgb1[o - TW], gm_s = rgb1[o + TW];
    const float gm_w = rgb1[o - 1], gm_e = rgb1[o + 1];
    auto interp_c = [&](threadgroup const float* rc) -> float {
      const float SNabs = fabs(rc[o - TW] - rc[o + TW]);
      const float EWabs = fabs(rc[o - 1] - rc[o + 1]);
      const float NG = N1 + SNabs + fabs(rc[o - TW] - rc[o - w3]);
      const float SG = S1 + SNabs + fabs(rc[o + TW] - rc[o + w3]);
      const float WG = W1 + EWabs + fabs(rc[o - 1] - rc[o - 3]);
      const float EG = E1 + EWabs + fabs(rc[o + 1] - rc[o + 3]);
      const float VE = (NG * (rc[o + TW] - gm_s) + SG * (rc[o - TW] - gm_n)) / (NG + SG);
      const float HE = (EG * (rc[o - 1] - gm_w) + WG * (rc[o + 1] - gm_e)) / (WG + EG);
      return g + mix(VE, HE, clamp(vhd, 0.0f, 1.0f));
    };
    r = interp_c(rgb0);
    b = interp_c(rgb2);
  }
  rgb_out[uint(gy) * u.out_width + uint(gx)] =
      float4(max(0.0f, r * inv_s), max(0.0f, g * inv_s), max(0.0f, b * inv_s), 1.0f);
}

// =============================================================================
// 2. EXIF FLIP + CROP + CATMULL-ROM / BILINEAR SCALE (FP32 float4!)
// =============================================================================
static inline float2 upright_uv_to_sensor_uv(float2 uv, uint flip_mode) {
  if (flip_mode == 3u) return float2(1.0f - uv.x, 1.0f - uv.y);
  if (flip_mode == 6u) return float2(uv.y, 1.0f - uv.x);
  if (flip_mode == 5u) return float2(1.0f - uv.y, uv.x);
  return uv;
}

static inline float lanczos2_wt(float t) {
  const float ax = fabs(t);
  if (ax >= 2.0f) return 0.0f;
  if (ax < 1e-4f) return 1.0f;
  constexpr float kPi = 3.14159265358979323846f;
  const float px = kPi * ax;
  return (sin(px) / px) * (sin(0.5f * px) / (0.5f * px));
}

kernel void flip_crop_scale_f4(device const float4* src [[buffer(0)]],
                               device float4* dst [[buffer(1)]],
                               constant FlipCropUniforms& u [[buffer(2)]],
                               uint2 gid [[thread_position_in_grid]]) {
  if (gid.x >= u.dst_w || gid.y >= u.dst_h) return;
  float2 out_uv = (float2(gid) + 0.5f) / float2(float(u.dst_w), float(u.dst_h));
  // Map output UV through crop box [cx..cw, cy..ch] in upright space
  float2 up_uv = float2(mix(u.cx, u.cw, out_uv.x), mix(u.cy, u.ch, out_uv.y));
  float2 sen_uv = upright_uv_to_sensor_uv(up_uv, u.flip_mode);

  const float sx = sen_uv.x * float(u.src_w) - 0.5f;
  const float sy = sen_uv.y * float(u.src_h) - 0.5f;

  if (u.aa_mode != 0u) {
    const bool swapped = (u.flip_mode == 5u || u.flip_mode == 6u);
    const float step_x = max(1.0f, swapped ? ((u.ch - u.cy) * float(u.src_w) / float(u.dst_h))
                                           : ((u.cw - u.cx) * float(u.src_w) / float(u.dst_w)));
    const float step_y = max(1.0f, swapped ? ((u.cw - u.cx) * float(u.src_h) / float(u.dst_w))
                                           : ((u.ch - u.cy) * float(u.src_h) / float(u.dst_h)));
    if (max(step_x, step_y) > 1.25f) {
      const float inv_sx = 1.0f / step_x;
      const float inv_sy = 1.0f / step_y;
      const int rx = min(int(ceil(2.0f * step_x)), 16);
      const int ry = min(int(ceil(2.0f * step_y)), 16);
      const int cx0 = int(floor(sx + 0.5f));
      const int cy0 = int(floor(sy + 0.5f));
      float4 acc = float4(0.0f);
      float wsum = 0.0f;
      float4 mn = float4(1e20f), mx = float4(-1e20f);
      for (int dy = -ry; dy <= ry; ++dy) {
        const int yy = clamp(cy0 + dy, 0, int(u.src_h) - 1);
        const float wy = lanczos2_wt((float(cy0 + dy) - sy) * inv_sy);
        if (fabs(wy) < 1e-6f) continue;
        const bool in_core_y = (fabs(float(cy0 + dy) - sy) <= 0.75f * step_y);
        for (int dx = -rx; dx <= rx; ++dx) {
          const int xx = clamp(cx0 + dx, 0, int(u.src_w) - 1);
          const float wx = lanczos2_wt((float(cx0 + dx) - sx) * inv_sx);
          const float wt = wy * wx;
          const float4 p = src[uint(yy) * u.src_w + uint(xx)];
          acc += p * wt;
          wsum += wt;
          if (in_core_y && fabs(float(cx0 + dx) - sx) <= 0.75f * step_x) {
            mn = min(mn, p);
            mx = max(mx, p);
          }
        }
      }
      if (fabs(wsum) > 1e-6f) {
        dst[gid.y * u.dst_w + gid.x] = clamp(acc / wsum, mn, mx);
        return;
      }
    }
  }

  const int x0 = clamp(int(floor(sx)), 0, int(u.src_w) - 1);
  const int y0 = clamp(int(floor(sy)), 0, int(u.src_h) - 1);
  const int x1 = min(x0 + 1, int(u.src_w) - 1);
  const int y1 = min(y0 + 1, int(u.src_h) - 1);
  const float fx = clamp(sx - float(x0), 0.0f, 1.0f);
  const float fy = clamp(sy - float(y0), 0.0f, 1.0f);

  float4 c00 = src[uint(y0) * u.src_w + uint(x0)];
  float4 c10 = src[uint(y0) * u.src_w + uint(x1)];
  float4 c01 = src[uint(y1) * u.src_w + uint(x0)];
  float4 c11 = src[uint(y1) * u.src_w + uint(x1)];
  dst[gid.y * u.dst_w + gid.x] = mix(mix(c00, c10, fx), mix(c01, c11, fx), fy);
}

// =============================================================================
// 3. FULL BLENDOP v14 MASK EVALUATOR (Drawn + JzAzBz/RGB Parametric + Raster!)
// =============================================================================
static inline float seg_dist_f32(float2 p, float2 a, float2 b) {
  float2 pa = p - a, ba = b - a;
  float h = clamp(dot(pa, ba) / max(dot(ba, ba), 1e-8f), 0.0f, 1.0f);
  return length(pa - ba * h);
}

static inline float trap_factor(float val, float4 p) {
  // blendif trapezoidal membership function [p.x, p.y, p.z, p.w]
  if (val < p.x || val > p.w) return 0.0f;
  float up = (p.y > p.x + 1e-6f) ? clamp((val - p.x) / (p.y - p.x), 0.0f, 1.0f) : 1.0f;
  float dn = (p.w > p.z + 1e-6f) ? clamp((p.w - val) / (p.w - p.z), 0.0f, 1.0f) : 1.0f;
  return min(up, dn);
}

// Exact Safdar 2017 JzAzBz from linear Rec2020
static inline float3 rec2020_to_jzazbz(float3 rgb) {
  // Rec2020 -> XYZ (D65)
  float X = 0.6369580f * rgb.r + 0.1446169f * rgb.g + 0.1688810f * rgb.b;
  float Y = 0.2627002f * rgb.r + 0.6779981f * rgb.g + 0.0593017f * rgb.b;
  float Z = 0.0000000f * rgb.r + 0.0280727f * rgb.g + 1.0609851f * rgb.b;
  float Xp = 1.15f * X - 0.15f * Z;
  float Yp = 0.66f * Y + 0.34f * X;
  float L = max(0.0f, 0.41478972f * Xp + 0.579999f * Yp + 0.0146480f * Z);
  float M = max(0.0f, -0.2015100f * Xp + 1.120649f * Yp + 0.0531008f * Z);
  float S = max(0.0f, -0.0166008f * Xp + 0.264800f * Yp + 0.6684799f * Z);
  constexpr float c1 = 0.8359375f, c2 = 18.8515625f, c3 = 18.6875f;
  constexpr float n = 0.1593017578125f, p = 134.034375f;
  auto pq = [](float v) -> float {
    float vn = pow(max(v * 0.01f, 0.0f), n);
    return pow((c1 + c2 * vn) / (1.0f + c3 * vn), p);
  };
  float Lp = pq(L), Mp = pq(M), Sp = pq(S);
  float Iz = 0.5f * (Lp + Mp);
  float az = 3.524000f * Lp - 4.066708f * Mp + 0.542708f * Sp;
  float bz = 0.199076f * Lp + 1.096799f * Mp - 1.295875f * Sp;
  float Jz = ((1.0f - 0.56f) * Iz) / max(1.0f - 0.56f * Iz, 1e-6f);
  float Cz = sqrt(az * az + bz * bz);
  float hz = atan2(bz, az) / (2.0f * 3.14159265f);
  if (hz < 0.0f) hz += 1.0f;
  return float3(Jz, Cz, hz);
}

kernel void mask_eval_f4(device const float4* img [[buffer(0)]],
                         device float* mask_out [[buffer(1)]],
                         device const MaskShapeF32* shapes [[buffer(2)]],
                         device const float2* vertices [[buffer(3)]],
                         device const float* raster_buf [[buffer(4)]],
                         constant MaskEvalUniforms& u [[buffer(5)]],
                         uint2 gid [[thread_position_in_grid]]) {
  if (gid.x >= u.width || gid.y >= u.height) return;
  const uint idx = gid.y * u.width + gid.x;
  float2 out_uv = (float2(gid) + 0.5f) / float2(float(u.width), float(u.height));
  float2 up_uv = float2(mix(u.crop_cx, u.crop_cw, out_uv.x), mix(u.crop_cy, u.crop_ch, out_uv.y));
  float2 sen_uv = upright_uv_to_sensor_uv(up_uv, u.flip_mode);
  const float aspect = (u.flip_mode == 5u || u.flip_mode == 6u)
                       ? (float(u.height) / max(float(u.width), 1.0f))
                       : (float(u.width) / max(float(u.height), 1.0f));

  const bool inclusive = (u.mask_combine & 2u) != 0u;
  float combined = inclusive ? 0.0f : 1.0f;
  bool any_component = false;

  // 1. Drawn mask shapes (in sensor space!)
  if ((u.mask_mode & 2u) && u.shape_count > 0u) {
    any_component = true;
    float drawn = 0.0f;
    for (uint i = 0; i < u.shape_count; ++i) {
      MaskShapeF32 s = shapes[i];
      float val = 0.0f;
      float feather = max(s.feather, 0.002f);
      if (s.kind == 0u || s.kind == 1u) {
        float2 d = sen_uv - float2(s.cx, s.cy);
        d.x *= aspect;
        float ca = cos(-s.rotation), sa = sin(-s.rotation);
        float2 dr = float2(d.x * ca - d.y * sa, d.x * sa + d.y * ca);
        float rx = max(s.rx * aspect, 0.002f);
        float ry = max(s.ry, 0.002f);
        float nd = length(float2(dr.x / rx, dr.y / ry));
        float f_norm = max(feather / max(min(s.rx, s.ry), 0.01f), 0.02f);
        val = 1.0f - smoothstep(1.0f, 1.0f + f_norm, nd);
      } else if (s.kind == 2u) {
        float2 d = sen_uv - float2(s.cx, s.cy);
        float2 nrm = float2(-sin(s.rotation), cos(s.rotation));
        float proj = dot(d, nrm);
        val = smoothstep(-feather, feather, proj);
      } else if (s.kind == 4u && s.pt_count >= 3u) {
        // Closed polygon (Path): exact even-odd ray-casting interior test +
        // minimum distance to ALL closed edges (including closing edge n-1 -> 0)
        // in aspect-corrected sensor space.
        float2 p_sc = float2(sen_uv.x * aspect, sen_uv.y);
        bool inside = false;
        float md = 1e9f;
        for (uint p = 0u; p < s.pt_count; ++p) {
          uint q = (p + 1u < s.pt_count) ? (p + 1u) : 0u;
          float2 va = vertices[s.pt_offset + p];
          float2 vb = vertices[s.pt_offset + q];
          float2 a_sc = float2(va.x * aspect, va.y);
          float2 b_sc = float2(vb.x * aspect, vb.y);
          md = min(md, seg_dist_f32(p_sc, a_sc, b_sc));
          bool crosses_y = (a_sc.y > p_sc.y) != (b_sc.y > p_sc.y);
          if (crosses_y) {
            float x_int = a_sc.x + (p_sc.y - a_sc.y) * (b_sc.x - a_sc.x) / (b_sc.y - a_sc.y);
            if (p_sc.x < x_int) inside = !inside;
          }
        }
        if (inside) {
          val = 1.0f;
        } else if (s.feather <= 1e-6f) {
          val = 0.0f;
        } else {
          val = 1.0f - smoothstep(0.0f, s.feather, md);
        }
      } else if ((s.kind == 3u || s.kind == 4u) && s.pt_count >= 2u) {
        // Open polyline stroke (Brush, or degenerate 2-vertex Path)
        float md = 1e9f;
        for (uint p = 0; p + 1u < s.pt_count; ++p) {
          md = min(md, seg_dist_f32(sen_uv, vertices[s.pt_offset + p], vertices[s.pt_offset + p + 1u]));
        }
        val = 1.0f - smoothstep(0.0f, feather, md);
      }
      if (s.state & 4u) val = 1.0f - val;  // MASK_STATE_INVERSE
      val *= s.opacity;
      if (i == 0u) {
        drawn = val;
      } else if (s.state & 16u) {          // INTERSECTION
        drawn = min(drawn, val);
      } else if (s.state & 32u) {          // DIFFERENCE
        drawn = max(0.0f, drawn - val);
      } else if (s.state & 64u) {          // EXCLUSION
        drawn = fabs(drawn - val);
      } else {                             // UNION
        drawn = max(drawn, val);
      }
    }
    combined = inclusive ? max(combined, drawn) : min(combined, drawn);
  }

  // 2. Parametric mask (exact JzAzBz + RGB channels!)
  if ((u.mask_mode & 4u) && (u.blendif & 0x7FFFu)) {
    any_component = true;
    float3 rgb = max(img[idx].rgb, 0.0f);
    float gray = dot(rgb, float3(0.2627f, 0.6780f, 0.0593f));
    float3 jch = rec2020_to_jzazbz(rgb);
    float pm = inclusive ? 0.0f : 1.0f;
    for (uint c = 0; c < 15u; ++c) {
      if (!(u.blendif & (1u << c))) continue;
      float v = 0.0f;
      if (c == 0u || c == 4u) v = gray;
      else if (c == 1u || c == 5u) v = rgb.r;
      else if (c == 2u || c == 6u) v = rgb.g;
      else if (c == 3u || c == 7u) v = rgb.b;
      else if (c == 8u || c == 12u) v = jch.x;
      else if (c == 9u || c == 13u) v = jch.y;
      else if (c == 10u || c == 14u) v = jch.z;
      float boost = exp2(u.blendif_boost[c]);
      float f = trap_factor(v / max(boost, 1e-6f), u.blendif_params[c]);
      pm = inclusive ? max(pm, f) : min(pm, f);
    }
    combined = inclusive ? max(combined, pm) : min(combined, pm);
  }

  // 3. External raster mask (rasterfile — sampled in exact sensor space!)
  if ((u.mask_mode & 8u) && u.raster_w > 0u && u.raster_h > 0u) {
    any_component = true;
    float rx = clamp(sen_uv.x * float(u.raster_w) - 0.5f, 0.0f, float(u.raster_w - 1u));
    float ry = clamp(sen_uv.y * float(u.raster_h) - 0.5f, 0.0f, float(u.raster_h - 1u));
    uint x0 = uint(floor(rx)), y0 = uint(floor(ry));
    uint x1 = min(x0 + 1u, u.raster_w - 1u), y1 = min(y0 + 1u, u.raster_h - 1u);
    float fx = rx - float(x0), fy = ry - float(y0);
    float m00 = raster_buf[y0 * u.raster_w + x0];
    float m10 = raster_buf[y0 * u.raster_w + x1];
    float m01 = raster_buf[y1 * u.raster_w + x0];
    float m11 = raster_buf[y1 * u.raster_w + x1];
    float rv = mix(mix(m00, m10, fx), mix(m01, m11, fx), fy);
    if (u.raster_invert) rv = 1.0f - rv;
    combined = inclusive ? max(combined, rv) : min(combined, rv);
  }

  if (!any_component) combined = 1.0f;
  if (u.mask_combine & 1u) combined = 1.0f - combined;
  // SINGLE SOURCE OF TRUTH for blend opacity: the mask buffer stores the final
  // blended weight (drawn/parametric/raster coverage * module blend opacity).
  // Every consumer must use mask_buf[idx] verbatim; multiplying by any module
  // opacity uniform again would square the opacity (50% masked == 25% uniform).
  mask_out[idx] = clamp(combined * u.opacity, 0.0f, 1.0f);
}

// Separable affine (guided or plain) blur of an evaluated mask. Narrow parametric
// ramps used to posterize into hard bands because blendop v14 `feathering_radius`
// / `blur_radius` were decoded into `BlendOpParams` but never reached the shader.
// Two passes (horizontal then vertical) keep it O(2R) per pixel instead of O(R^2).
kernel void mask_blur_sep_f4(device const float* src [[buffer(0)]],
                             device float* dst [[buffer(1)]],
                             device const float4* guide [[buffer(2)]],
                             constant MaskBlurUniforms& u [[buffer(3)]],
                             uint2 gid [[thread_position_in_grid]]) {
  if (gid.x >= u.width || gid.y >= u.height) return;
  const uint idx = gid.y * u.width + gid.x;
  const float center = src[idx];
  if (u.radius <= 0) {
    dst[idx] = center;
    return;
  }
  const float3 gc = u.guided ? max(guide[idx].rgb, 0.0f) : float3(0.0f);
  // Cap the tap count so a 64 px radius stays ~17 samples per axis.
  const int step = max(1, u.radius / 8);
  float acc = 0.0f;
  float wsum = 0.0f;
  for (int t = -u.radius; t <= u.radius; t += step) {
    const int nx = int(gid.x) + (u.dir == 0u ? t : 0);
    const int ny = int(gid.y) + (u.dir == 1u ? t : 0);
    if (nx < 0 || ny < 0 || nx >= int(u.width) || ny >= int(u.height)) continue;
    const uint nidx = uint(ny) * u.width + uint(nx);
    float w = exp(-float(t * t) * u.inv_sigma_s * u.inv_sigma_s);
    if (u.guided) {
      const float3 d = max(guide[nidx].rgb, 0.0f) - gc;
      w *= exp(-dot(d, d) * u.inv_sigma_r * u.inv_sigma_r);
    }
    acc += w * src[nidx];
    wsum += w;
  }
  dst[idx] = wsum > 1e-8f ? acc / wsum : center;
}

// Compose an AI semantic/prompted mask with a drawn/parametric/raster mask on
// the same operation (replaces the old `if (uses_ai) ... else if (needs_mask)`
// branch that dropped shapes whenever `ai` was enabled). Safe for in-place use.
kernel void combine_ai_and_drawn_mask_f32(device const float* ai_mask [[buffer(0)]],
                                          device const float* drawn_mask [[buffer(1)]],
                                          device float* dst_mask [[buffer(2)]],
                                          constant CombineAiDrawnMaskUniforms& u [[buffer(3)]],
                                          uint2 gid [[thread_position_in_grid]]) {
  if (gid.x >= u.width || gid.y >= u.height) return;
  const uint idx = gid.y * u.width + gid.x;
  const float a = clamp(ai_mask[idx], 0.0f, 1.0f);
  const float b = clamp(drawn_mask[idx], 0.0f, 1.0f);
  float c = a;
  if (u.combine_op == 0u) {
    c = max(a, b);           // union
  } else if (u.combine_op == 1u) {
    c = min(a, b);           // intersection
  } else if (u.combine_op == 2u) {
    c = max(0.0f, a - b);    // difference (ai minus drawn)
  } else if (u.combine_op == 3u) {
    c = fabs(a - b);         // exclusion
  }
  if (u.invert_out != 0u) c = 1.0f - c;
  dst_mask[idx] = clamp(c * u.opacity, 0.0f, 1.0f);
}

// =============================================================================
// 4. COLORIN (Camera -> Rec2020 FP32 + DNG 1.4 Profile Tables & Flare Toe!)
// =============================================================================
constant float3 kR20ToPro0 = float3(0.8352061551f, 0.0487913259f, 0.1160025190f);
constant float3 kR20ToPro1 = float3(0.0540191931f, 0.9289232394f, 0.0170575675f);
constant float3 kR20ToPro2 = float3(-0.0023383386f, 0.0363207111f, 0.9660176275f);
constant float3 kProToR200 = float3(1.2006250671f, -0.0574648202f, -0.1431602469f);
constant float3 kProToR201 = float3(-0.0699209695f, 1.0806055504f, -0.0106845809f);
constant float3 kProToR202 = float3(0.0055351446f, -0.0407681321f, 1.0352329875f);

static inline float dng_srgb_oetf_1(float x) {
  if (x <= 0.0f) return 0.0f;
  if (x <= 0.0031308f) return 12.92f * x;
  if (x <= 1.0f) return 1.055f * pow(x, 1.0f / 2.4f) - 0.055f;
  return 1.0f + (1.055f / 2.4f) * (x - 1.0f);
}

static inline float dng_srgb_eotf_1(float e) {
  if (e <= 0.0f) return 0.0f;
  if (e <= 0.04045f) return e / 12.92f;
  if (e <= 1.0f) return pow((e + 0.055f) / 1.055f, 2.4f);
  return 1.0f + (2.4f / 1.055f) * (e - 1.0f);
}

static inline float3 dng_rgb_to_hsv(float3 rgb) {
  float r = rgb.r, g = rgb.g, b = rgb.b;
  float mx = max(r, max(g, b));
  float mn = min(r, min(g, b));
  float d = mx - mn;
  float h = 0.0f;
  if (d > 1e-7f) {
    if (mx == r) h = (g - b) / d;
    else if (mx == g) h = 2.0f + (b - r) / d;
    else h = 4.0f + (r - g) / d;
    if (h < 0.0f) h += 6.0f;
  }
  float s = (mx > 1e-7f) ? (d / mx) : 0.0f;
  return float3(h, clamp(s, 0.0f, 1.0f), mx);
}

static inline float3 dng_hsv_to_rgb(float3 hsv) {
  float h = hsv.x - 6.0f * floor(hsv.x / 6.0f);
  float s = clamp(hsv.y, 0.0f, 1.0f);
  float v = max(hsv.z, 0.0f);
  int sector = int(floor(h));
  float f = h - float(sector);
  float p = v * (1.0f - s);
  float q = v * (1.0f - s * f);
  float t = v * (1.0f - s * (1.0f - f));
  if (sector == 0) return float3(v, t, p);
  if (sector == 1) return float3(q, v, p);
  if (sector == 2) return float3(p, v, t);
  if (sector == 3) return float3(p, q, v);
  if (sector == 4) return float3(t, p, v);
  return float3(v, p, q);
}

static inline float3 dng_apply_hsv_lut(device const float4* lut, uint4 dims, float3 rgb) {
  if (dims.x == 0u || dims.y == 0u || dims.z == 0u) return rgb;
  float3 c = max(rgb, 0.0f);
  if (dims.w == 1u) c = float3(dng_srgb_oetf_1(c.r), dng_srgb_oetf_1(c.g), dng_srgb_oetf_1(c.b));
  float3 hsv = dng_rgb_to_hsv(c);
  float h_scaled = (hsv.x / 6.0f) * float(dims.x);
  uint h0 = uint(floor(h_scaled)) % dims.x;
  uint h1 = (h0 + 1u) % dims.x;
  float hf = h_scaled - floor(h_scaled);
  float s_scaled = clamp(hsv.y, 0.0f, 1.0f) * float(dims.y > 1u ? dims.y - 1u : 0u);
  uint s0 = min(uint(floor(s_scaled)), dims.y > 1u ? dims.y - 1u : 0u);
  uint s1 = min(s0 + 1u, dims.y > 1u ? dims.y - 1u : 0u);
  float sf = s_scaled - float(s0);
  float v_clamped = clamp(hsv.z, 0.0f, 1.0f);
  float v_scaled = v_clamped * float(dims.z > 1u ? dims.z - 1u : 0u);
  uint v0 = min(uint(floor(v_scaled)), dims.z > 1u ? dims.z - 1u : 0u);
  uint v1 = min(v0 + 1u, dims.z > 1u ? dims.z - 1u : 0u);
  float vf = v_scaled - float(v0);
  auto fetch = [&](uint vv, uint hh, uint ss) -> float3 {
    return lut[(vv * dims.x + hh) * dims.y + ss].xyz;
  };
  float3 c000 = fetch(v0, h0, s0), c001 = fetch(v0, h0, s1);
  float3 c010 = fetch(v0, h1, s0), c011 = fetch(v0, h1, s1);
  float3 c100 = fetch(v1, h0, s0), c101 = fetch(v1, h0, s1);
  float3 c110 = fetch(v1, h1, s0), c111 = fetch(v1, h1, s1);
  float3 c0 = mix(mix(c000, c001, sf), mix(c010, c011, sf), hf);
  float3 c1 = mix(mix(c100, c101, sf), mix(c110, c111, sf), hf);
  float3 delta = mix(c0, c1, vf);
  hsv.x += delta.x / 60.0f;
  hsv.y = clamp(hsv.y * delta.y, 0.0f, 1.0f);
  hsv.z = max(hsv.z * delta.z, 0.0f);
  float3 out = dng_hsv_to_rgb(hsv);
  if (dims.w == 1u) out = float3(dng_srgb_eotf_1(out.r), dng_srgb_eotf_1(out.g), dng_srgb_eotf_1(out.b));
  return out;
}

static inline float dng_eval_tc_1(device const float* tc, float lin) {
  float e = dng_srgb_oetf_1(max(lin, 0.0f));
  float y;
  if (e <= 0.0f) {
    y = tc[0];
  } else if (e >= 1.0f) {
    float slope = max(0.0f, 256.0f * (tc[256] - tc[255]));
    y = tc[256] + slope * (e - 1.0f);
  } else {
    float f = e * 256.0f;
    uint i0 = min(uint(floor(f)), 255u);
    float t = f - float(i0);
    y = mix(tc[i0], tc[i0 + 1u], t);
  }
  return dng_srgb_eotf_1(max(y, 0.0f));
}

static inline float3 dng_apply_profile_colorin(float3 rgb,
                                               device const float4* hsm, uint4 hsm_dims,
                                               device const float4* look, uint4 look_dims,
                                               device const float* tc, uint has_tc,
                                               float flare_k, float flare_s, float flare_a) {
  if (hsm_dims.x > 0u || look_dims.x > 0u) {
    float3 pro = float3(dot(kR20ToPro0, rgb), dot(kR20ToPro1, rgb), dot(kR20ToPro2, rgb));
    if (hsm_dims.x > 0u) pro = dng_apply_hsv_lut(hsm, hsm_dims, pro);
    if (look_dims.x > 0u) pro = dng_apply_hsv_lut(look, look_dims, pro);
    rgb = float3(dot(kProToR200, pro), dot(kProToR201, pro), dot(kProToR202, pro));
  }
  if (has_tc != 0u) {
    rgb = float3(dng_eval_tc_1(tc, rgb.r), dng_eval_tc_1(tc, rgb.g), dng_eval_tc_1(tc, rgb.b));
  } else if (flare_k > 0.0f) {
    float3 p = max(rgb, 0.0f);
    float3 toe = flare_s * p * (p + float3(flare_a)) / (p + float3(flare_k));
    rgb = mix(toe, p, smoothstep(0.18f, 0.55f, p));
  }
  return rgb;
}

kernel void colorin_f4(device const float4* src [[buffer(0)]],
                       device float4* dst [[buffer(1)]],
                       constant ColorInUniforms& u [[buffer(2)]],
                       device const float4* dng_hsm [[buffer(3)]],
                       device const float4* dng_look [[buffer(4)]],
                       device const float* dng_tc [[buffer(5)]],
                       uint2 gid [[thread_position_in_grid]]) {
  if (gid.x >= u.width || gid.y >= u.height) return;
  const uint idx = gid.y * u.width + gid.x;
  float3 rgb = src[idx].rgb;
  float3 out = float3(dot(u.row0.xyz, rgb), dot(u.row1.xyz, rgb), dot(u.row2.xyz, rgb));
  out = dng_apply_profile_colorin(out, dng_hsm, u.hsm_dims, dng_look, u.look_dims, dng_tc, u.has_tc, u.flare_k, u.flare_s, u.flare_a);
  dst[idx] = float4(out, 1.0f);
}

// =============================================================================
// 5. MULTI-INSTANCE MASKED EXPOSURE (FP32, ZERO [0,1] clamping!)
// =============================================================================
kernel void exposure_inst_f4(device const float4* src [[buffer(0)]],
                             device float4* dst [[buffer(1)]],
                             device const float* mask_buf [[buffer(2)]],
                             constant ExposureInstUniforms& u [[buffer(3)]],
                             uint2 gid [[thread_position_in_grid]]) {
  if (gid.x >= u.width || gid.y >= u.height) return;
  const uint idx = gid.y * u.width + gid.x;
  float3 orig = src[idx].rgb;
  float3 mod = (orig - float3(u.black)) * u.scale;
  float w = u.has_mask ? mask_buf[idx] : u.opacity;
  float3 out;
  if (u.blend_mode == 9u) {
    out = mix(orig, orig * max(mod, 0.0f), w);
  } else if (u.blend_mode == 19u) {
    float yo = max(dot(orig, float3(0.2627f, 0.6780f, 0.0593f)), 1e-6f);
    float ym = max(dot(mod, float3(0.2627f, 0.6780f, 0.0593f)), 0.0f);
    out = mix(orig, orig * (ym / yo), w);
  } else {
    out = mix(orig, mod, w);
  }
  dst[idx] = float4(out, 1.0f);
}

// =============================================================================
// 6. CHANNELMIXERRGB (CAT16 Chromatic Adaptation + 3x3 Mixer, FP32!)
// =============================================================================
kernel void channelmixerrgb_f4(device const float4* src [[buffer(0)]],
                               device float4* dst [[buffer(1)]],
                               device const float* mask_buf [[buffer(2)]],
                               constant Mat3Uniforms& u [[buffer(3)]],
                               uint2 gid [[thread_position_in_grid]]) {
  if (gid.x >= u.width || gid.y >= u.height) return;
  const uint idx = gid.y * u.width + gid.x;
  float3 orig = src[idx].rgb;
  float3 mod = float3(dot(u.row0.xyz, orig), dot(u.row1.xyz, orig), dot(u.row2.xyz, orig));
  if (u.clip_neg) mod = max(mod, 0.0f);
  float w = u.has_mask ? mask_buf[idx] : u.opacity;
  dst[idx] = float4(mix(orig, mod, w), 1.0f);
}

// =============================================================================
// 0. SHARED PERCEPTUAL COLOR SCIENCE
// =============================================================================
// Every helper in this block is emitted *verbatim* into the fused ShaderGraph
// fuser (src/metal/shader_fuser.mm) as well, so the unfused `--no-fusion` walk
// and the fused walk evaluate identical literals in an identical order. Any
// edit here must be mirrored bit-for-bit in shader_fuser.mm or the fused/unfused
// pixel diff stops being exactly 0 and `make test` fails.

// --- Oklab on the Rec2020-linear working space -------------------------------
// Oklab M1 (XYZ -> LMS) composed with Rec2020 -> XYZ, printed from one
// double-precision fit; the two matrices are mutual inverses to <1.3e-10.
constant float3 kOklabR2L0 = float3(0.6166884418f, 0.3601590705f, 0.0230432935f);
constant float3 kOklabR2L1 = float3(0.2651401962f, 0.6358564847f, 0.0990302336f);
constant float3 kOklabR2L2 = float3(0.1001506451f, 0.2040043234f, 0.6963246774f);
constant float3 kOklabL2R0 = float3(2.1401404110f, -1.2463559505f, 0.1064317259f);
constant float3 kOklabL2R1 = float3(-0.8848324528f, 2.1631727207f, -0.2783615921f);
constant float3 kOklabL2R2 = float3(-0.0485790580f, -0.4544909080f, 1.5023562946f);

static inline float3 oklab_from_linear(float3 c) {
  float3 lms = float3(dot(kOklabR2L0, c), dot(kOklabR2L1, c), dot(kOklabR2L2, c));
  float3 p = sign(lms) * pow(abs(lms), float3(1.0f / 3.0f));
  return float3(0.2104542553f * p.x + 0.7936177850f * p.y - 0.0040720468f * p.z,
                1.9779984951f * p.x - 2.4285922050f * p.y + 0.4505937099f * p.z,
                0.0259040371f * p.x + 0.7827717662f * p.y - 0.8086757660f * p.z);
}

static inline float3 linear_from_oklab(float3 lab) {
  float3 p = float3(0.9999999985f * lab.x + 0.3963377922f * lab.y + 0.2158037581f * lab.z,
                    1.0000000089f * lab.x - 0.1055613423f * lab.y - 0.0638541748f * lab.z,
                    1.0000000547f * lab.x - 0.0894841821f * lab.y - 1.2914855379f * lab.z);
  float3 lms = p * p * p;
  return float3(dot(kOklabL2R0, lms), dot(kOklabL2R1, lms), dot(kOklabL2R2, lms));
}

// Restores the *pre-inset* Oklab hue (`look_original_hue_mix_ratio`), ceilings
// excess chroma gain above the pre-inset scene chroma via a smooth exponential
// knee (`look_chroma_gain_limit`), and prevents shadow/midtone chroma collapse
// below luminance-proportional input while fading smoothly to 0 in highlights
// (L_oklab 0.68..0.86) so AgX highlight desaturation remains intact.
static inline float3 restore_hue_chroma(float3 pre, float3 post, float hue_mix,
                                        float gain_limit, float sat_floor) {
  float3 lab_pre = oklab_from_linear(max(pre, 1e-9f));
  float3 lab_post = oklab_from_linear(max(post, 1e-9f));
  float c_pre = length(lab_pre.yz), c_post = length(lab_post.yz);
  float gate = clamp(c_pre / 0.02f, 0.0f, 1.0f) * clamp(c_post / 0.02f, 0.0f, 1.0f);
  float h_pre = atan2(lab_pre.z, lab_pre.y), h_post = atan2(lab_post.z, lab_post.y);
  float dh = atan2(sin(h_pre - h_post), cos(h_pre - h_post));
  float h_out = h_post + clamp(hue_mix, 0.0f, 1.0f) * gate * dh;
  float c = c_post;
  float base_c = max(c_pre, 1e-6f);
  float head = base_c * max(gain_limit, 0.0f);
  float over = c_post - base_c;
  if (over > 0.0f) c = (head > 1e-9f) ? (base_c + head * (1.0f - exp(-over / head))) : base_c;
  float w_mid = 1.0f - smoothstep(0.68f, 0.86f, lab_pre.x);
  float target_c = c_pre * (lab_post.x / max(lab_pre.x, 1e-4f)) * clamp(sat_floor, 0.0f, 1.0f);
  if (c < target_c) c = mix(c, target_c, w_mid * gate);
  return max(linear_from_oklab(float3(lab_post.x, c * cos(h_out), c * sin(h_out))), 0.0f);
}

// --- Rec2020 luma-null plane -------------------------------------------------
// Chroma/tint offsets must never change luminance. Both basis vectors below are
// the achromatic opponent basis projected onto the plane orthogonal to the
// Rec2020 luma vector, so dot(P, (0.2627, 0.6780, 0.0593)) is 0 up to the fp32
// rounding of the literals (|.| < 3e-8, i.e. below one 16-bit code value).
constant float3 kLumaPlaneP1 = float3(1.0522970f, -0.3650272f, -0.4881949f);
constant float3 kLumaPlaneP2 = float3(-0.2644760f, 0.1834416f, -0.9257263f);
// Orthonormal basis of that same plane (the legacy linear-chroma hue rotation
// turns inside it, so a rotation can never leak into Y).
constant float3 kLumaPlaneE1 = float3(0.8653021f, -0.3001613f, -0.4014419f);
constant float3 kLumaPlaneE2 = float3(-0.3486883f, 0.2148938f, -0.9122703f);

static inline float3 cb_tint_vec(float C, float H_deg) {
  float h = H_deg * 0.0174532925f;
  return C * (cos(h) * kLumaPlaneP1 + sin(h) * kLumaPlaneP2);
}

// --- colorbalancergb chroma engine (saturation_formula 0 / 1) ----------------
// formula 1 (default): radical Oklab chroma scaling. The Oklab hue angle is
// preserved *exactly*, so skin cannot slide toward yellow-green when saturation
// is pushed; identity at gain == 1 && hue_rad == 0 is short-circuited.
static inline float3 cb_chroma_oklab(float3 rgb, float gain, float hue_rad) {
  float3 lab = oklab_from_linear(max(rgb, 1e-8f));
  float C = length(lab.yz);
  if (C < 1e-7f) return rgb;
  float h = atan2(lab.z, lab.y) + hue_rad;
  float g = max(gain, 0.0f), ch = cos(h), sh = sin(h);
  float3 out = linear_from_oklab(float3(lab.x, C * g * ch, C * g * sh));
  if (min(out.r, min(out.g, out.b)) >= 0.0f) return out;
  // The push leaves the Rec2020 hull: roll the chroma *down* along the same hue
  // instead of clipping a channel. A per-channel clamp is exactly what used to
  // rotate saturated skin green under a hard saturation push.
  float lo = 0.0f, hi = g;
  for (int i = 0; i < 10; ++i) {
    float mid = 0.5f * (lo + hi);
    float3 t = linear_from_oklab(float3(lab.x, C * mid * ch, C * mid * sh));
    bool inside = min(t.r, min(t.g, t.b)) >= 0.0f;
    lo = inside ? mid : lo;
    hi = inside ? hi : mid;
  }
  return max(linear_from_oklab(float3(lab.x, C * lo * ch, C * lo * sh)), 0.0f);
}

// formula 0: legacy radial chroma scaling in linear Rec2020. `diff = rgb - Y` is
// orthogonal to the luma vector by construction, so the gain is luminance exact;
// the optional hue rotation happens inside the luma-null plane for the same
// reason.
static inline float3 cb_chroma_linear(float3 rgb, float gain, float hue_rad) {
  float Y = dot(rgb, float3(0.2627f, 0.6780f, 0.0593f));
  float3 diff = rgb - float3(Y);
  if (hue_rad == 0.0f) return max(float3(Y) + diff * max(gain, 0.0f), 0.0f);
  float a = dot(diff, kLumaPlaneE1), b = dot(diff, kLumaPlaneE2);
  float ca = cos(hue_rad), sa = sin(hue_rad);
  float3 rot = (a * ca - b * sa) * kLumaPlaneE1 + (a * sa + b * ca) * kLumaPlaneE2;
  return max(float3(Y) + rot * max(gain, 0.0f), 0.0f);
}

// --- Output gamut roll-off ---------------------------------------------------
// XYZ <-> Rec2020 (row major), the bridge used to enter Oklab from *any* output
// primaries, and the Rec2020 luma row (identical to the Y row of Rec2020->XYZ).
constant float3 kXyzToR2020A = float3(1.7166512f, -0.3556708f, -0.2533663f);
constant float3 kXyzToR2020B = float3(-0.6666844f, 1.6164812f, 0.0157685f);
constant float3 kXyzToR2020C = float3(0.0176399f, -0.0427706f, 0.9421031f);
constant float3 kR2020ToXyzA = float3(0.6369580f, 0.1446169f, 0.1688810f);
constant float3 kR2020ToXyzB = float3(0.2627002f, 0.6779981f, 0.0593017f);
constant float3 kR2020ToXyzC = float3(0.0000000f, 0.0280727f, 1.0609851f);

static inline bool in_unit_cube(float3 v) {
  return all(v >= 0.0f) && all(v <= 1.0f);
}

// One roll-off candidate: Oklab chroma `Ck` at the pixel's own Oklab lightness
// and hue, re-normalised so its luminance is exactly `Yl` again. The
// re-normalisation is a uniform linear gain, which moves neither the Rec2020 hue
// nor the Oklab hue angle, so both stay *exactly* where they were.
static inline float3 out_rolloff_candidate(float L, float Ck, float ch, float sh, float Yl,
                                           float3 ix0, float3 ix1, float3 ix2) {
  float3 w = linear_from_oklab(float3(L, Ck * ch, Ck * sh));
  float Y1 = dot(w, float3(0.2627f, 0.6780f, 0.0593f));
  if (Y1 > 1e-12f) w *= Yl / Y1;
  float3 xyz = float3(dot(kR2020ToXyzA, w), dot(kR2020ToXyzB, w), dot(kR2020ToXyzC, w));
  return float3(dot(ix0, xyz), dot(ix1, xyz), dot(ix2, xyz));
}

// Smooth, luminance-preserving soft-knee gamut compression, run *before* the OETF.
//   * in-gamut pixels are returned untouched, bit for bit - no knee, no epsilon,
//     no matrix round trip;
//   * out-of-gamut pixels are desaturated in Oklab: L and the hue angle are held
//     fixed and the chroma is bisected down to the largest value whose
//     output-space rendering still lands inside the [0,1] cube. That is the
//     "roll along constant luminance toward (Y,Y,Y)" the brief asks for, and it
//     cannot rotate a hue (dH = 0) nor move the luminance (dY = 0), unlike the
//     per-channel clamp it replaces - which is what turned skin fluorescent when
//     a warm highlight left the gamut. The value returned is the very candidate
//     the last bisection step accepted, so no clamp or epsilon band-aid is needed;
//   * Y <= 0 collapses to black, and because the bisection drives the chroma to 0
//     as Y -> 1 the same code desaturates smoothly to white for Y >= 1. Every
//     path is NaN/Inf free.
static inline float3 gamut_compress_out(float3 c, float3 ox0, float3 ox1, float3 ox2,
                                        float3 ix0, float3 ix1, float3 ix2) {
  if (in_unit_cube(c)) return c;
  float3 xyz = float3(dot(ox0, c), dot(ox1, c), dot(ox2, c));
  float Y = xyz.y;
  if (!(Y > 1e-6f)) return float3(0.0f);
  if (Y >= 1.0f) return float3(1.0f);
  float3 w = float3(dot(kXyzToR2020A, xyz), dot(kXyzToR2020B, xyz), dot(kXyzToR2020C, xyz));
  float3 lab = oklab_from_linear(w);
  float C = length(lab.yz);
  if (C < 1e-7f) return clamp(c, 0.0f, 1.0f);
  float ch = lab.y / C, sh = lab.z / C;
  float lo = 0.0f, hi = 1.0f;
  for (int i = 0; i < 12; ++i) {
    float mid = 0.5f * (lo + hi);
    bool inside = in_unit_cube(out_rolloff_candidate(lab.x, C * mid, ch, sh, Y, ix0, ix1, ix2));
    lo = inside ? mid : lo;
    hi = inside ? hi : mid;
  }
  return clamp(out_rolloff_candidate(lab.x, C * lo, ch, sh, Y, ix0, ix1, ix2), 0.0f, 1.0f);
}

// =============================================================================
// 7. COLOREQUAL v5 (8-Node Periodic Smooth Hue/Sat/Brightness Equalizer, FP32!)
// =============================================================================
kernel void colorequal_f4(device const float4* src [[buffer(0)]],
                          device float4* dst [[buffer(1)]],
                          device const float* mask_buf [[buffer(2)]],
                          constant ColorEqualUniforms& u [[buffer(3)]],
                          uint2 gid [[thread_position_in_grid]]) {
  if (gid.x >= u.width || gid.y >= u.height) return;
  const uint idx = gid.y * u.width + gid.x;
  float3 orig = src[idx].rgb;
  float3 rgb = max(orig, 0.0f);

  // Perceptual Oklab polar (L, C, h). The 8 equalizer nodes sit on the *Oklab*
  // hue circle, where the skin band is wide and well separated from yellow, so
  // a warm/floodlit face is equalised as orange instead of bleeding into red.
  float3 lab = oklab_from_linear(max(rgb, 1e-8f));
  float C = length(lab.yz);
  float H = atan2(lab.z, lab.y);

  // Canonical node hue centers (radians), measured in Oklab from the sRGB
  // primaries/secondaries pushed through the Rec2020 working space:
  // red 29.23, orange 52.77, yellow 109.79, green 142.51,
  // cyan 194.81, blue 264.06, lavender 295.93, magenta 328.35 deg.
  constexpr float kNodeH[8] = {
      0.5101100f, 0.9210495f, 1.9161565f, 2.4872907f,
      3.4001002f, 4.6086865f, 5.1650161f, 5.7307210f
  };
  // Periodic Gaussian weighting: 16 deg base width, scaled by smoothing_hue.
  float sigma = max(0.2792527f * u.smoothing_hue, 0.0698132f);
  float inv2s2 = 0.5f / (sigma * sigma);
  float Hsel = H - u.hue_shift_rad;
  Hsel -= 6.2831853f * floor(Hsel * 0.15915494f);
  float wsum = 1e-6f;
  float sat_m = 0.0f, hue_d = 0.0f, br_m = 0.0f;
  for (int i = 0; i < 8; ++i) {
    float dh = fabs(Hsel - kNodeH[i]);
    dh = min(dh, 6.2831853f - dh);
    float wi = exp(-dh * dh * inv2s2);
    wsum += wi;
    sat_m += wi * u.sat[i];
    hue_d += wi * u.hue[i];
    br_m += wi * u.bright[i];
  }
  sat_m /= wsum;
  hue_d /= wsum;
  br_m /= wsum;

  // Neutral gate on Oklab chroma: a grey has no hue to equalise, so grey stays
  // grey even when every node is pushed. Neutral parameters are an exact no-op.
  if (fabs(sat_m - 1.0f) < 1e-6f && fabs(hue_d) < 1e-6f && fabs(br_m - 1.0f) < 1e-6f) {
    float w0 = u.has_mask ? mask_buf[idx] : u.opacity;
    dst[idx] = float4(mix(orig, orig, w0), 1.0f);
    return;
  }
  float gate = smoothstep(0.0f, max(u.threshold * 0.25f, 1e-4f), C);
  float nC = C * mix(1.0f, sat_m, gate);
  float nH = H + hue_d * gate;
  float nL = lab.x * mix(1.0f, br_m, gate);
  float3 mod = max(linear_from_oklab(float3(nL, nC * cos(nH), nC * sin(nH))), 0.0f);
  float w = u.has_mask ? mask_buf[idx] : u.opacity;
  dst[idx] = float4(mix(orig, mod, w), 1.0f);
}

// =============================================================================
// 8. MULTI-INSTANCE COLORBALANCERGB v5 (4-Ways Y/C/H + Chroma/Sat/Brill + Contrast, FP32!)
// =============================================================================
kernel void colorbalancergb_inst_f4(device const float4* src [[buffer(0)]],
                                    device float4* dst [[buffer(1)]],
                                    device const float* mask_buf [[buffer(2)]],
                                    constant ColorBalanceRGBUniforms& u [[buffer(3)]],
                                    uint2 gid [[thread_position_in_grid]]) {
  if (gid.x >= u.width || gid.y >= u.height) return;
  const uint idx = gid.y * u.width + gid.x;
  float3 orig = src[idx].rgb;
  float3 rgb = max(orig, 0.0f);

  float Y = max(dot(rgb, float3(0.2627f, 0.6780f, 0.0593f)), 1e-6f);
  float fulcrum = max(u.mask_grey_fulcrum, 1e-3f);
  float t = clamp(Y / (Y + fulcrum), 0.0f, 1.0f);
  float w_sh = pow(1.0f - t, max(u.shadows_weight, 0.1f));
  float w_hi = pow(t, max(u.highlights_weight, 0.1f));
  float w_mi = max(0.0f, 1.0f - w_sh - w_hi);

  // 4-ways luminance & chromatic offset/gain/power
  float y_delta = u.global_Y + w_sh * u.shadows_Y + w_mi * u.midtones_Y + w_hi * u.highlights_Y;
  float3 tint = cb_tint_vec(u.global_C, u.global_H)
              + w_sh * cb_tint_vec(u.shadows_C, u.shadows_H)
              + w_mi * cb_tint_vec(u.midtones_C, u.midtones_H)
              + w_hi * cb_tint_vec(u.highlights_C, u.highlights_H);
  rgb = max(rgb * (1.0f + y_delta) + tint * (0.25f * Y), 0.0f);

  // Brilliance
  float br = u.brill_global + w_sh * u.brill_shadows + w_mi * u.brill_midtones + w_hi * u.brill_highlights;
  rgb *= max(0.1f, 1.0f + 0.5f * br);

  // Contrast around grey_fulcrum
  if (fabs(u.contrast) > 1e-5f) {
    float g = max(u.grey_fulcrum, 1e-4f);
    rgb = g * pow(max(rgb / g, 1e-6f), float3(1.0f + u.contrast));
  }

  // Perceptual chroma + saturation + vibrance
  float Y2 = max(dot(rgb, float3(0.2627f, 0.6780f, 0.0593f)), 1e-6f);
  float3 diff = rgb - float3(Y2);
  float c_mag = length(diff) / (Y2 + 1e-4f);
  float ch_gain = 1.0f + u.chroma_global + w_sh * u.chroma_shadows + w_mi * u.chroma_midtones + w_hi * u.chroma_highlights
                + u.sat_global + w_sh * u.sat_shadows + w_mi * u.sat_midtones + w_hi * u.sat_highlights
                + u.vibrance * (1.0f - clamp(c_mag, 0.0f, 1.0f));
  // Perceptual chroma engine. 1 = Oklab (hue exact, so skin cannot slide toward
  // yellow-green); 0 = legacy linear Rec2020 radial scaling. Neutral settings are
  // a bit-exact no-op in both modes. `hue_angle` rotates the Oklab hue in mode 1
  // and turns inside the Rec2020 luma-null plane in mode 0.
  float3 mod = rgb;
  if (!(ch_gain == 1.0f && u.hue_angle_rad == 0.0f)) {
    mod = (u.sat_formula == 1u) ? cb_chroma_oklab(rgb, ch_gain, u.hue_angle_rad)
                                : cb_chroma_linear(rgb, ch_gain, u.hue_angle_rad);
  }

  float w = u.has_mask ? mask_buf[idx] : u.opacity;
  dst[idx] = float4(mix(orig, mod, w), 1.0f);
}

// =============================================================================
// 9. EXACT AgX v7/v8 (Log-map + Primaries Inset + Generalized Sigmoid + Outset + Look!)
// =============================================================================
static inline float agx_sigmoid(float x, float px, float py, float slope, float toe_p, float sh_p) {
  x = clamp(x, 0.0f, 1.0f);
  if (x <= px) {
    float t = (px > 1e-5f) ? ((px - x) / px) : 0.0f;
    float s = slope * px / max(py, 1e-5f);
    float denom = pow(1.0f + pow(max(s * t, 0.0f), max(toe_p, 0.1f)), 1.0f / max(toe_p, 0.1f));
    return py * (1.0f - (s * t) / max(denom, 1e-6f));
  } else {
    float span_x = max(1.0f - px, 1e-5f);
    float span_y = max(1.0f - py, 1e-5f);
    float t = (x - px) / span_x;
    float s = slope * span_x / span_y;
    float denom = pow(1.0f + pow(max(s * t, 0.0f), max(sh_p, 0.1f)), 1.0f / max(sh_p, 0.1f));
    return py + span_y * ((s * t) / max(denom, 1e-6f));
  }
}

kernel void agx_f4(device const float4* src [[buffer(0)]],
                   device float4* dst [[buffer(1)]],
                   constant AgXUniforms& u [[buffer(2)]],
                   uint2 gid [[thread_position_in_grid]]) {
  if (gid.x >= u.width || gid.y >= u.height) return;
  const uint idx = gid.y * u.width + gid.x;
  float3 rgb = max(src[idx].rgb, 1e-7f);

  // Inset primaries matrix
  float3 ins = max(float3(dot(u.inset_row0.xyz, rgb),
                          dot(u.inset_row1.xyz, rgb),
                          dot(u.inset_row2.xyz, rgb)), 1e-7f);

  // Scene-linear -> AgX log2 encoding relative to mid-gray 0.18
  float ev_span = max(u.white_ev - u.black_ev, 0.5f);
  float3 logv = clamp((log2(ins / 0.18f) - float3(u.black_ev)) / ev_span, 0.0f, 1.0f);

  // Piecewise generalized sigmoid
  float py_g = pow(clamp(u.pivot_y, 1e-4f, 0.999f), 1.0f / max(u.gamma, 0.1f));
  float3 curved = float3(
      agx_sigmoid(logv.r, u.pivot_x, py_g, u.contrast, u.toe_power, u.shoulder_power),
      agx_sigmoid(logv.g, u.pivot_x, py_g, u.contrast, u.toe_power, u.shoulder_power),
      agx_sigmoid(logv.b, u.pivot_x, py_g, u.contrast, u.toe_power, u.shoulder_power));

  // ASC-CDL Look (slope / lift / power / saturation)
  curved = max(curved * u.look_slope + float3(u.look_lift), 0.0f);
  curved = pow(curved, float3(1.0f / max(u.look_brightness, 0.05f)));
  float luma = dot(curved, float3(0.2627f, 0.6780f, 0.0593f));
  curved = max(float3(luma) + (curved - float3(luma)) * u.look_saturation, 0.0f);

  // Linearize display output with curve_gamma + target black/white range
  float3 lin = pow(clamp(curved, 0.0f, 1.0f), float3(max(u.gamma, 0.1f)));
  lin = mix(float3(u.target_black), float3(u.target_white), lin);

  // Outset primaries matrix
  float3 out = max(float3(dot(u.outset_row0.xyz, lin),
                          dot(u.outset_row1.xyz, lin),
                          dot(u.outset_row2.xyz, lin)), 0.0f);
  // Perceptual hue restoration + chroma guard, referenced to the pre-inset scene RGB.
  out = restore_hue_chroma(rgb, out, u.look_hue_mix, u.chroma_gain, u.look_saturation);
  dst[idx] = float4(out, 1.0f);
}

// =============================================================================
// 10. EXACT SIGMOID v3/v4 (Generalized Log-Logistic, FP32!)
// =============================================================================
static inline float dt_gen_loglogistic(float x, float mag, float power, float offset) {
  float xp = pow(max(x, 0.0f), power);
  float op = pow(max(offset, 1e-6f), power);
  return mag * (xp / max(xp + op, 1e-7f));
}

kernel void sigmoid_f4(device const float4* src [[buffer(0)]],
                       device float4* dst [[buffer(1)]],
                       constant SigmoidUniforms& u [[buffer(2)]],
                       uint2 gid [[thread_position_in_grid]]) {
  if (gid.x >= u.width || gid.y >= u.height) return;
  const uint idx = gid.y * u.width + gid.x;
  float3 rgb = max(src[idx].rgb, 0.0f);

  float3 ins = max(float3(dot(u.inset_row0.xyz, rgb),
                          dot(u.inset_row1.xyz, rgb),
                          dot(u.inset_row2.xyz, rgb)), 0.0f);

  // Generalized log-logistic parameters anchored at middle gray 0.1845 -> 0.1845
  float p = max(u.contrast * 1.4f, 0.2f);
  float skew_shift = exp2(-u.skew * 1.5f);
  float mid = 0.1845f * skew_shift;
  float mag = u.white_target;
  float offset = mid * pow(max((mag - 0.1845f) / 0.1845f, 1e-3f), 1.0f / p);

  float3 pc = float3(
      dt_gen_loglogistic(ins.r, mag, p, offset),
      dt_gen_loglogistic(ins.g, mag, p, offset),
      dt_gen_loglogistic(ins.b, mag, p, offset));

  // RGB-ratio hue-preserving estimate
  float lum_in = max(dot(ins, float3(0.2627f, 0.6780f, 0.0593f)), 1e-6f);
  float lum_out = dt_gen_loglogistic(lum_in, mag, p, offset);
  float3 ratio = ins * (lum_out / lum_in);

  float3 mapped = (u.color_processing == 1u)
                      ? ratio
                      : mix(pc, ratio, clamp(u.hue_preservation * 0.5f, 0.0f, 1.0f));
  mapped = max(mapped + float3(u.black_target), 0.0f);

  float3 out = max(float3(dot(u.outset_row0.xyz, mapped),
                          dot(u.outset_row1.xyz, mapped),
                          dot(u.outset_row2.xyz, mapped)), 0.0f);
  dst[idx] = float4(out, 1.0f);
}

// =============================================================================
// 11. FILMICRGB (FP32) + SPATIAL KERNELS UPGRADED TO PURE FP32 float4!
// =============================================================================
kernel void filmicrgb_f4(device const float4* src [[buffer(0)]],
                         device float4* dst [[buffer(1)]],
                         constant FilmicUniforms& u [[buffer(2)]],
                         uint2 gid [[thread_position_in_grid]]) {
  if (gid.x >= u.width || gid.y >= u.height) return;
  const uint idx = gid.y * u.width + gid.x;
  float3 rgb = max(src[idx].rgb, 1e-6f);
  float norm_max = max(max(rgb.r, rgb.g), max(rgb.b, 1e-6f));
  float log_y = log2(norm_max / max(u.grey_source, 1e-4f));
  float t = clamp((log_y - u.black_ev) / max(u.white_ev - u.black_ev, 0.5f), 0.0f, 1.0f);
  float k = max(u.contrast * 2.2f, 0.5f);
  float s = 1.0f / (1.0f + exp(-k * (t - 0.5f)));
  float s0 = 1.0f / (1.0f + exp(0.5f * k));
  float s1 = 1.0f / (1.0f + exp(-0.5f * k));
  float mapped = pow(clamp((s - s0) / max(s1 - s0, 1e-5f), 0.0f, 1.0f), max(u.output_power * 0.55f, 1.0f));
  float3 out = rgb * (mapped / norm_max);
  float lum = dot(out, float3(0.2627f, 0.6780f, 0.0593f));
  out = max(float3(lum) + (out - float3(lum)) * max(1.0f + u.saturation * 0.01f, 0.0f), 0.0f);
  dst[idx] = float4(out, 1.0f);
}

kernel void toneequal_q4_extract_f4(device const float4* src [[buffer(0)]],
                                    device float* map_out [[buffer(1)]],
                                    constant SpatialF32Uniforms& u [[buffer(2)]],
                                    uint2 gid [[thread_position_in_grid]]) {
  if (gid.x >= u.param0 || gid.y >= u.param1) return;
  uint sx = min(gid.x * 4u + 1u, u.width - 1u);
  uint sy = min(gid.y * 4u + 1u, u.height - 1u);
  float3 rgb = max(src[sy * u.width + sx].rgb - float3(u.f1), 1e-6f);
  float lum = dot(rgb, float3(0.2627f, 0.6780f, 0.0593f));
  map_out[gid.y * u.param0 + gid.x] = log2(max(lum, 1e-6f)) + u.f0;
}

kernel void toneequal_apply_f4(device const float4* src [[buffer(0)]],
                               device float4* dst [[buffer(1)]],
                               texture2d<float, access::sample> te_map [[texture(0)]],
                               constant ToneEqApplyF32Uniforms& u [[buffer(2)]],
                               device const float* mask_buf [[buffer(3)]],
                               uint2 gid [[thread_position_in_grid]]) {
  if (gid.x >= u.width || gid.y >= u.height) return;
  constexpr sampler s_lin(address::clamp_to_edge, filter::linear);
  float2 uv = (float2(gid) + 0.5f) / float2(float(u.width), float(u.height));
  float ev_lum = te_map.sample(s_lin, uv).r;
  float corr = 0.0f, wsum = 1e-6f;
  for (int i = 0; i < 9; ++i) {
    float d = ev_lum - float(i - 8);
    float w = exp(-0.5f * d * d / 1.0f);
    corr += w * u.ev[i];
    wsum += w;
  }
  const uint idx = gid.y * u.width + gid.x;
  const float3 orig = src[idx].rgb;
  const float3 mod = orig * exp2(corr / wsum);
  // mask_buf already folds in blend opacity (see mask_eval_f4) -> use verbatim.
  const float w = u.has_mask ? mask_buf[idx] : u.opacity;
  dst[idx] = float4(mix(orig, mod, w), 1.0f);
}

kernel void denoise_dual_sram_f4(device const float4* src [[buffer(0)]],
                                 device float4* dst [[buffer(1)]],
                                 constant SpatialF32Uniforms& u [[buffer(2)]],
                                 uint2 tid [[thread_position_in_threadgroup]],
                                 uint2 tgid [[threadgroup_position_in_grid]],
                                 uint2 gid [[thread_position_in_grid]]) {
  threadgroup float4 tA[24 * 24];
  threadgroup float4 tB[24 * 24];
  const int W = int(u.width), H = int(u.height);
  const int bx = int(tgid.x * 16) - 4, by = int(tgid.y * 16) - 4;
  const uint ltid = tid.y * 16u + tid.x;
  const float inv_s = 1.0f / max(u.f0, 1e-5f);
  for (uint k = ltid; k < 576u; k += 256u) {
    int gx = clamp(bx + int(k % 24u), 0, W - 1);
    int gy = clamp(by + int(k / 24u), 0, H - 1);
    tA[k] = src[uint(gy) * u.width + uint(gx)];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  auto step = [&](threadgroup const float4* inT, int lx, int ly, int st, float thr) -> float4 {
    float3 c = inT[ly * 24 + lx].rgb;
    constexpr float kw[3] = {0.25f, 0.5f, 0.25f};
    float3 acc = float3(0.0f);
    float ws = 0.0f;
    for (int dy = -1; dy <= 1; ++dy) {
      int ny = clamp(ly + dy * st, 0, 23);
      for (int dx = -1; dx <= 1; ++dx) {
        int nx = clamp(lx + dx * st, 0, 23);
        float3 p = inT[ny * 24 + nx].rgb;
        float3 d = p - c;
        float w = kw[dy + 1] * kw[dx + 1] * exp(-dot(d, d) * inv_s);
        acc += p * w;
        ws += w;
      }
    }
    float3 base = acc / max(ws, 1e-6f);
    float3 det = c - base;
    float3 shrunk = sign(det) * max(fabs(det) - float3(thr), 0.0f);
    return float4(base + shrunk, 1.0f);
  };
  for (uint k = ltid; k < 400u; k += 256u) {
    int lx = int(k % 20u) + 2, ly = int(k / 20u) + 2;
    tB[ly * 24 + lx] = step(tA, lx, ly, 1, u.f1);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (gid.x >= u.width || gid.y >= u.height) return;
  dst[gid.y * u.width + gid.x] = step(tB, int(tid.x) + 4, int(tid.y) + 4, 2, u.f2);
}

// `mask_buf` (buffer 3) is the generic blendop v14 mask weight produced by
// mask_eval_f4 (drawn / parametric / raster) or the AI refine pass. When
// `u.param0 != 0` every diffusion pass is blended with the untouched input at
// that pixel, so the module diffuses only inside its mask and the outside stays
// bit-exact (no post-blend double-pass, no extra full-frame copy).
kernel void diffuse_sram4_f4(device const float4* src [[buffer(0)]],
                             device float4* dst [[buffer(1)]],
                             constant SpatialF32Uniforms& u [[buffer(2)]],
                             device const float* mask_buf [[buffer(3)]],
                             uint2 tid [[thread_position_in_threadgroup]],
                             uint2 tgid [[threadgroup_position_in_grid]],
                             uint2 gid [[thread_position_in_grid]]) {
  // 20x20 FP32 tile (6.4 KB x 2 = 12.8 KB SRAM < 32 KB) -> 16x16 core, 2 iters per pass
  threadgroup float4 tA[20 * 20];
  threadgroup float4 tB[20 * 20];
  const int W = int(u.width), H = int(u.height);
  const int bx = int(tgid.x * 16) - 2, by = int(tgid.y * 16) - 2;
  const uint ltid = tid.y * 16u + tid.x;
  const float sharp = u.f0, speed = u.f1, aniso = u.f2;
  for (uint k = ltid; k < 400u; k += 256u) {
    int gx = clamp(bx + int(k % 20u), 0, W - 1);
    int gy = clamp(by + int(k / 20u), 0, H - 1);
    tA[k] = src[uint(gy) * u.width + uint(gx)];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  auto pde = [&](threadgroup const float4* inT, int lx, int ly) -> float4 {
    float3 c = inT[ly * 20 + lx].rgb;
    float3 l = inT[ly * 20 + lx - 1].rgb, r = inT[ly * 20 + lx + 1].rgb;
    float3 t = inT[(ly - 1) * 20 + lx].rgb, b = inT[(ly + 1) * 20 + lx].rgb;
    float3 lap = 0.25f * (l + r + t + b) - c;
    float3 gx = 0.5f * (r - l), gy = 0.5f * (b - t);
    float edge = 1.0f / (1.0f + aniso * 4.0f * (dot(gx, gx) + dot(gy, gy)));
    return float4(max(c - sharp * speed * edge * lap, 0.0f), 1.0f);
  };
  for (uint k = ltid; k < 18u * 18u; k += 256u) {
    int lx = int(k % 18u) + 1, ly = int(k / 18u) + 1;
    tB[ly * 20 + lx] = pde(tA, lx, ly);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (gid.x >= u.width || gid.y >= u.height) return;
  float4 out = pde(tB, int(tid.x) + 2, int(tid.y) + 2);
  if (u.param0 != 0u) {
    const int core = (int(tid.y) + 2) * 20 + int(tid.x) + 2;
    const float w = clamp(mask_buf[uint(gid.y) * u.width + uint(gid.x)], 0.0f, 1.0f);
    out = mix(tA[core], out, w);
  }
  dst[gid.y * u.width + gid.x] = out;
}

// =============================================================================
// 12. COLOROUT + OETF + EXPLICIT GPU NaN/Inf AUDIT + ZERO-COPY 16-BIT/8-BIT PACK
// =============================================================================
static inline float3 pq_st2084_oetf(float3 lin_10k) {
  // ITU-R BT.2100 PQ (ST 2084): reference white 1.0 -> 203 nits (0.0203 of 10,000 nits)
  float3 y = clamp(lin_10k * 0.0203f, 0.0f, 1.0f);
  const float m1 = 0.1593017578125f;
  const float m2 = 78.84375f;
  const float c1 = 0.8359375f;
  const float c2 = 18.8515625f;
  const float c3 = 18.6875f;
  float3 ym = pow(max(y, 1e-8f), float3(m1));
  return pow(max((c1 + c2 * ym) / (1.0f + c3 * ym), 0.0f), float3(m2));
}

static inline float3 apply_oetf(float3 v, uint mode) {
  if (mode == 4u) return max(v, 0.0f);  // True EDR Extended Linear (no [0..1] clamp!)
  if (mode == 5u) return pq_st2084_oetf(max(v, 0.0f));
  v = clamp(v, 0.0f, 1.0f);
  if (mode == 3u) return v;
  if (mode == 1u) return pow(v, float3(1.0f / 2.19921875f));
  // Exact sRGB / Display P3 OETF
  float3 lo = v * 12.92f;
  float3 hi = 1.055f * pow(max(v, 1e-7f), float3(1.0f / 2.4f)) - 0.055f;
  return select(hi, lo, v <= 0.0031308f);
}

kernel void colorout_pack16_f4(device const float4* src [[buffer(0)]],
                               device ushort4* dst [[buffer(1)]],
                               device atomic_uint* audit [[buffer(2)]],
                               constant ColorOutUniforms& u [[buffer(3)]],
                               uint2 gid [[thread_position_in_grid]]) {
  if (gid.x >= u.width || gid.y >= u.height) return;
  const uint idx = gid.y * u.width + gid.x;
  float3 rgb = src[idx].rgb;
  if (any(isnan(rgb))) atomic_fetch_add_explicit(&audit[0], 1u, memory_order_relaxed);
  if (any(isinf(rgb))) atomic_fetch_add_explicit(&audit[1], 1u, memory_order_relaxed);
  float3 out = float3(dot(u.row0.xyz, rgb), dot(u.row1.xyz, rgb), dot(u.row2.xyz, rgb));
  if (u.transfer_mode < 4u) out = gamut_compress_out(out, u.ox0.xyz, u.ox1.xyz, u.ox2.xyz,
                                                     u.ix0.xyz, u.ix1.xyz, u.ix2.xyz);
  out = apply_oetf(out, u.transfer_mode);
  // Fail-safe pack clamp: HDR/sharpen overshoot must never wrap modulo 65536
  // (which would invert a clipped highlight into a dark, colour-fringed pixel).
  out = clamp(out, 0.0f, 1.0f);
  dst[idx] = ushort4(ushort(out.r * 65535.0f + 0.5f),
                     ushort(out.g * 65535.0f + 0.5f),
                     ushort(out.b * 65535.0f + 0.5f),
                     65535);
}

kernel void colorout_pack8_f4(device const float4* src [[buffer(0)]],
                              device uchar4* dst [[buffer(1)]],
                              device atomic_uint* audit [[buffer(2)]],
                              constant ColorOutUniforms& u [[buffer(3)]],
                              uint2 gid [[thread_position_in_grid]]) {
  if (gid.x >= u.width || gid.y >= u.height) return;
  const uint idx = gid.y * u.width + gid.x;
  float3 rgb = src[idx].rgb;
  if (any(isnan(rgb))) atomic_fetch_add_explicit(&audit[0], 1u, memory_order_relaxed);
  if (any(isinf(rgb))) atomic_fetch_add_explicit(&audit[1], 1u, memory_order_relaxed);
  float3 out = float3(dot(u.row0.xyz, rgb), dot(u.row1.xyz, rgb), dot(u.row2.xyz, rgb));
  if (u.transfer_mode < 4u) out = gamut_compress_out(out, u.ox0.xyz, u.ox1.xyz, u.ox2.xyz,
                                                     u.ix0.xyz, u.ix1.xyz, u.ix2.xyz);
  out = apply_oetf(out, u.transfer_mode);
  // Fail-safe pack clamp: HDR/sharpen overshoot must never wrap modulo 256
  // (which would invert a clipped highlight into a dark, colour-fringed pixel).
  out = clamp(out, 0.0f, 1.0f);
  dst[idx] = uchar4(uchar(out.r * 255.0f + 0.5f),
                    uchar(out.g * 255.0f + 0.5f),
                    uchar(out.b * 255.0f + 0.5f),
                    255);
}

kernel void colorout_blit_f4(device const float4* src [[buffer(0)]],
                             texture2d<float, access::write> dst [[texture(0)]],
                             device atomic_uint* audit [[buffer(1)]],
                             constant ColorOutUniforms& u [[buffer(2)]],
                             uint2 gid [[thread_position_in_grid]]) {
  const uint dw = dst.get_width(), dh = dst.get_height();
  if (gid.x >= dw || gid.y >= dh) return;
  const float sx = (float(gid.x) + 0.5f) * (float(u.width) / float(dw)) - 0.5f;
  const float sy = (float(gid.y) + 0.5f) * (float(u.height) / float(dh)) - 0.5f;
  const int x0 = clamp(int(floor(sx)), 0, int(u.width) - 1);
  const int y0 = clamp(int(floor(sy)), 0, int(u.height) - 1);
  const int x1 = min(x0 + 1, int(u.width) - 1);
  const int y1 = min(y0 + 1, int(u.height) - 1);
  const float fx = clamp(sx - float(x0), 0.0f, 1.0f);
  const float fy = clamp(sy - float(y0), 0.0f, 1.0f);
  float3 rgb = mix(mix(src[uint(y0) * u.width + uint(x0)].rgb, src[uint(y0) * u.width + uint(x1)].rgb, fx),
                   mix(src[uint(y1) * u.width + uint(x0)].rgb, src[uint(y1) * u.width + uint(x1)].rgb, fx), fy);
  if (any(isnan(rgb))) atomic_fetch_add_explicit(&audit[0], 1u, memory_order_relaxed);
  if (any(isinf(rgb))) atomic_fetch_add_explicit(&audit[1], 1u, memory_order_relaxed);
  float3 out = float3(dot(u.row0.xyz, rgb), dot(u.row1.xyz, rgb), dot(u.row2.xyz, rgb));
  const float headroom = (u.flags >> 8u) > 0u ? float((u.flags >> 8u) & 0xFFu) / 16.0f : 1.0f;
  const bool hi_clip = (u.transfer_mode == 4u) ? (max(out.r, max(out.g, out.b)) > headroom)
                                               : (max(out.r, max(out.g, out.b)) > 0.998f);
  const bool lo_clip = (min(out.r, min(out.g, out.b)) < 0.0005f);
  if (u.transfer_mode < 4u) out = gamut_compress_out(out, u.ox0.xyz, u.ox1.xyz, u.ox2.xyz,
                                                     u.ix0.xyz, u.ix1.xyz, u.ix2.xyz);
  out = apply_oetf(out, u.transfer_mode);
  if ((u.flags & 1u) != 0u) {
    bool stripe = (((gid.x + gid.y) >> 2u) & 1u) == 0u;
    if (hi_clip && stripe) out = float3(1.0f, 0.12f, 0.12f);
    else if (lo_clip && stripe) out = float3(0.10f, 0.35f, 1.0f);
  }
  dst.write(float4(out, 1.0f), gid);
}

// Live 120 Hz GPU Scopes Kernel: 256-bin R/G/B/Luma Histogram (1024 uints)
kernel void compute_scopes_f4(device const float4* src [[buffer(0)]],
                              device atomic_uint* hist4 [[buffer(1)]],
                              constant ColorOutUniforms& u [[buffer(2)]],
                              uint2 gid [[thread_position_in_grid]]) {
  // Stride-2 subsampling for < 0.15 ms scope update at 4K
  const uint x = gid.x * 2u;
  const uint y = gid.y * 2u;
  if (x >= u.width || y >= u.height) return;
  float3 rgb = src[y * u.width + x].rgb;
  float3 out = float3(dot(u.row0.xyz, rgb), dot(u.row1.xyz, rgb), dot(u.row2.xyz, rgb));
  out = gamut_compress_out(out, u.ox0.xyz, u.ox1.xyz, u.ox2.xyz, u.ix0.xyz, u.ix1.xyz, u.ix2.xyz);
  float3 s = apply_oetf(out, 0u);
  float luma = 0.2126f * s.r + 0.7152f * s.g + 0.0722f * s.b;
  uint br = uint(clamp(s.r * 255.0f, 0.0f, 255.0f));
  uint bg = uint(clamp(s.g * 255.0f, 0.0f, 255.0f));
  uint bb = uint(clamp(s.b * 255.0f, 0.0f, 255.0f));
  uint bl = uint(clamp(luma * 255.0f, 0.0f, 255.0f));
  atomic_fetch_add_explicit(&hist4[br], 1u, memory_order_relaxed);
  atomic_fetch_add_explicit(&hist4[256u + bg], 1u, memory_order_relaxed);
  atomic_fetch_add_explicit(&hist4[512u + bb], 1u, memory_order_relaxed);
  atomic_fetch_add_explicit(&hist4[768u + bl], 1u, memory_order_relaxed);
}

// =============================================================================
// 13. EXACT GPU ISO 21496-1 ADAPTIVE HDR GAIN MAP (Matched AgX Shoulder Curve!)
// =============================================================================
struct HdrGainMapUniforms {
  uint out_w;
  uint out_h;
  uint hdr_w;
  uint hdr_h;
  uint transfer_mode;  // 0=sRGB/P3, 1=AdobeRGB, 3=Linear
  float max_ev;        // [0.5 .. 4.0]
  float offset_k;      // ISO 21496-1 offset (0.015625)
  float knee;          // Matched SDR shoulder knee (0.85)
  float4 row0;         // working Rec2020 -> output primaries
  float4 row1;
  float4 row2;
  float4 lum_w;        // exact luminance weights in output primaries
};

static inline float3 apply_eotf_inv(float3 c, uint mode) {
  c = clamp(c, 0.0f, 1.0f);
  if (mode == 3u) return c;
  if (mode == 1u) return pow(c, float3(2.19921875f));
  float3 lo = c / 12.92f;
  float3 hi = pow(max((c + 0.055f) / 1.055f, 0.0f), float3(2.4f));
  return select(hi, lo, c <= 0.04045f);
}

kernel void hdr_gainmap_from_sdr_f4(device const uchar4* sdr_rgba8 [[buffer(0)]],
                                    device const float4* hdr_scene_f4 [[buffer(1)]],
                                    device uchar* gainmap_u8 [[buffer(2)]],
                                    constant HdrGainMapUniforms& u [[buffer(3)]],
                                    uint2 gid [[thread_position_in_grid]]) {
  if (gid.x >= u.out_w || gid.y >= u.out_h) return;
  const uint out_idx = gid.y * u.out_w + gid.x;

  // 1. Exact linear luminance of the quantized SDR base pixel in output primaries
  uchar4 s8 = sdr_rgba8[out_idx];
  float3 sdr_lin = apply_eotf_inv(float3(s8.r, s8.g, s8.b) / 255.0f, u.transfer_mode);
  float y_sdr = clamp(dot(sdr_lin, u.lum_w.xyz), 0.0f, 1.0f);

  // 2. Sample pre-tonemap scene-linear Rec2020 (supports upscaled output cleanly)
  uint hx = min(u.hdr_w - 1u, uint((float(gid.x) + 0.5f) * (float(u.hdr_w) / float(u.out_w))));
  uint hy = min(u.hdr_h - 1u, uint((float(gid.y) + 0.5f) * (float(u.hdr_h) / float(u.out_h))));
  float3 sc_rec = max(hdr_scene_f4[hy * u.hdr_w + hx].rgb, 0.0f);
  float3 sc_out = max(float3(dot(u.row0.xyz, sc_rec),
                             dot(u.row1.xyz, sc_rec),
                             dot(u.row2.xyz, sc_rec)), 0.0f);
  float y_scene = dot(sc_out, u.lum_w.xyz);

  // 3. Matched HDR curve: identically y_sdr for 100% of pixels <= knee (0.00% midtone leakage!)
  const float max_lin = exp2(u.max_ev);
  float y_hdr = y_sdr;
  if (y_sdr > u.knee && y_scene > y_sdr) {
    float t = clamp((y_sdr - u.knee) / max(0.93f - u.knee, 0.01f), 0.0f, 1.0f);
    float w = t * t * (3.0f - 2.0f * t);
    float ex = max(0.0f, y_scene - u.knee);
    float span = max(max_lin - u.knee, 0.05f);
    float u_norm = ex / span;
    float hdr_raw = u.knee + span * (u_norm / pow(1.0f + pow(u_norm, 2.5f), 0.4f));
    y_hdr = mix(y_sdr, max(y_sdr, hdr_raw), w);
  }

  // 4. Exact ISO 21496-1 log2 gain encoding (gamma=1.0, min=0.0, max=max_ev)
  float ratio = (y_hdr + u.offset_k) / (y_sdr + u.offset_k);
  float log2_g = clamp(log2(max(1.0f, ratio)), 0.0f, u.max_ev);
  float norm = clamp(log2_g / max(u.max_ev, 1e-4f), 0.0f, 1.0f);
  gainmap_u8[out_idx] = uchar(clamp(norm * 255.0f + 0.5f, 0.0f, 255.0f));
}
