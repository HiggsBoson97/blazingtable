#import "metal/shader_fuser.h"
#import <Foundation/Foundation.h>
#include <cstdio>
#include <sstream>
#include <string>

namespace bt {

namespace {

static std::string generate_fused_msl_fp32(uint32_t stage_bits, uint32_t mask_bits) {
  std::ostringstream ss;
  ss << R"MSL(
#include <metal_stdlib>
using namespace metal;

struct FusedPointwiseUniforms {
  uint width;
  uint height;
  uint flags;
  uint mask_flags;

  uint transfer_mode;
  uint sig_color_proc;
  uint exp_blend_mode;
  uint cb_blend_mode;

  float te_ev[9];
  float te_exposure_boost;
  float _pad_te[2];

  float exp_black;
  float exp_scale;
  float exp_opacity;
  float _pad_exp;

  float4 cam_r0;
  float4 cam_r1;
  float4 cam_r2;

  float4 cm_r0;
  float4 cm_r1;
  float4 cm_r2;
  float chmix_clip;
  float chmix_opacity;
  float _pad_cm[2];

  float4 pr_r0;
  float4 pr_r1;
  float4 pr_r2;
  float4 primaries_tint;

  float4 lv_black;
  float4 lv_gamma;
  float4 lv_white;

  float ce_threshold;
  float ce_smoothing;
  float ce_hue_shift;
  float ce_opacity;
  float ce_sat[8];
  float ce_hue[8];
  float ce_bright[8];

  float cb_shadows_Y, cb_shadows_C, cb_shadows_H, cb_shadows_weight;
  float cb_midtones_Y, cb_midtones_C, cb_midtones_H, cb_mask_grey;
  float cb_highlights_Y, cb_highlights_C, cb_highlights_H, cb_highlights_weight;
  float cb_global_Y, cb_global_C, cb_global_H, cb_opacity;
  float cb_chroma_sh, cb_chroma_mi, cb_chroma_hi, cb_chroma_gl;
  float cb_sat_sh, cb_sat_mi, cb_sat_hi, cb_sat_gl;
  float cb_brill_sh, cb_brill_mi, cb_brill_hi, cb_brill_gl;
  float cb_vibrance, cb_grey_fulcrum, cb_contrast, cb_hue_rad;

  float harm_anchor_rad, harm_pull, harm_neutral_prot, mono_highlights;
  float mono_a, mono_b, cc_a_steep, cc_b_steep;
  float split_sh_h, split_sh_s, split_hi_h, split_hi_s;
  float split_balance, neg_dmax, neg_black, neg_gamma;
  float4 neg_dmin;
  float4 neg_wb;

  float gnd_density, gnd_hardness, gnd_rot_rad, gnd_offset;
  float vig_scale, vig_falloff, vig_brightness, vig_sat;
  float vig_cx, vig_cy, vig_ratio, _pad_v;

  float agx_lift, agx_slope, agx_brightness, agx_sat;
  float agx_black_ev, agx_white_ev, agx_pivot_x, agx_pivot_y;
  float agx_contrast, agx_toe_p, agx_sh_p, agx_gamma;
  float agx_target_black, agx_target_white, agx_hue_mix, agx_chroma_gain;
  float4 agx_in0, agx_in1, agx_in2;
  float4 agx_out0, agx_out1, agx_out2;

  float sig_contrast, sig_skew, sig_white, sig_black;
  float sig_hue_pres, _pad_sig0, _pad_sig1, _pad_sig2;
  float4 sig_in0, sig_in1, sig_in2;
  float4 sig_out0, sig_out1, sig_out2;

  float filmic_grey, filmic_black_ev, filmic_white_ev, filmic_contrast;
  float filmic_sat, filmic_out_pow, spektra_contrast, spektra_sat;

  float4 out_r0;
  float4 out_r1;
  float4 out_r2;
  float4 out_ox0, out_ox1, out_ox2;
  float4 out_ix0, out_ix1, out_ix2;

  uint cb_sat_formula;
  uint _pad_cb0, _pad_cb1, _pad_cb2;
  uint4 dng_hsm_dims;
  uint4 dng_look_dims;
  uint dng_has_tc;
  float dng_flare_k;
  float dng_flare_s;
  float dng_flare_a;
};

static inline float agx_sigmoid(float x, float px, float py, float slope, float toe_p, float sh_p) {
  x = clamp(x, 0.0f, 1.0f);
  if (x <= px) {
    float t = (px > 1e-5f) ? ((px - x) / px) : 0.0f;
    float s = slope * px / max(py, 1e-5f);
    float d = pow(1.0f + pow(max(s * t, 0.0f), max(toe_p, 0.1f)), 1.0f / max(toe_p, 0.1f));
    return py * (1.0f - (s * t) / max(d, 1e-6f));
  } else {
    float sx = max(1.0f - px, 1e-5f), sy = max(1.0f - py, 1e-5f);
    float t = (x - px) / sx;
    float s = slope * sx / sy;
    float d = pow(1.0f + pow(max(s * t, 0.0f), max(sh_p, 0.1f)), 1.0f / max(sh_p, 0.1f));
    return py + sy * ((s * t) / max(d, 1e-6f));
  }
}

static inline float dt_gen_loglogistic(float x, float mag, float power, float offset) {
  float xp = pow(max(x, 0.0f), power);
  float op = pow(max(offset, 1e-6f), power);
  return mag * (xp / max(xp + op, 1e-7f));
}

static inline float3 apply_oetf(float3 v, uint mode) {
  v = clamp(v, 0.0f, 1.0f);
  if (mode == 3u) return v;
  if (mode == 1u) return pow(v, float3(1.0f / 2.19921875f));
  float3 lo = v * 12.92f;
  float3 hi = 1.055f * pow(max(v, 1e-7f), float3(1.0f / 2.4f)) - 0.055f;
  return select(hi, lo, v <= 0.0031308f);
}
)MSL";

ss << R"MSL(
// 0. SHARED PERCEPTUAL COLOR SCIENCE (mirrored from p0_fp32_kernels.metal)
// =============================================================================
// Byte-identical to the shared block at the top of p0_fp32_kernels.metal: any
// edit here must be mirrored there bit for bit, or the fused and unfused walks
// stop agreeing and `--no-fusion` diffs become non-zero.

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
// excess chroma gain via a smooth exponential knee (`look_chroma_gain_limit`),
// and prevents shadow/midtone chroma collapse below luminance-proportional input
// while fading smoothly to 0 in highlights (L_oklab 0.68..0.86) so AgX highlight
// desaturation remains intact.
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

// --- DNG 1.4 Color Profile Helpers (ProPhoto HSV LUTs + ProfileToneCurve + Flare Toe) ---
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

)MSL";

  const bool out_pack16 = (stage_bits & STAGE_COLOROUT_PACK16) != 0;
  const bool out_pack8 = (stage_bits & STAGE_COLOROUT_PACK8) != 0;
  const bool out_blit = (stage_bits & STAGE_COLOROUT_BLIT) != 0;

  ss << "kernel void fused_pointwise_fp32(\n"
     << "    device const float4* src [[buffer(0)]],\n";
  if (out_pack16) {
    ss << "    device ushort4* dst [[buffer(1)]],\n";
  } else if (out_pack8) {
    ss << "    device uchar4* dst [[buffer(1)]],\n";
  } else {
    ss << "    device float4* dst [[buffer(1)]],\n";
  }
  ss << "    constant FusedPointwiseUniforms& u [[buffer(2)]],\n"
     << "    device const float* mask_exp [[buffer(3)]],\n"
     << "    device const float* mask_cb [[buffer(4)]],\n"
     << "    device atomic_uint* audit [[buffer(5)]],\n"
     << "    device const float4* dng_hsm [[buffer(6)]],\n"
     << "    device const float4* dng_look [[buffer(7)]],\n"
     << "    device const float* dng_tc [[buffer(8)]],\n"
     << "    texture2d<float, access::sample> te_map [[texture(0)]],\n";
  if (out_blit) {
    ss << "    texture2d<float, access::write> out_tex [[texture(1)]],\n";
  }
  ss << "    uint2 gid [[thread_position_in_grid]]) {\n";

  if (out_blit) {
    ss << "  const uint dw = out_tex.get_width(), dh = out_tex.get_height();\n"
       << "  if (gid.x >= dw || gid.y >= dh) return;\n"
       << "  const uint sx = min(uint((float(gid.x) + 0.5f) * (float(u.width) / float(dw))), u.width - 1u);\n"
       << "  const uint sy = min(uint((float(gid.y) + 0.5f) * (float(u.height) / float(dh))), u.height - 1u);\n"
       << "  const uint idx = sy * u.width + sx;\n"
       << "  const float2 uv = (float2(float(sx), float(sy)) + 0.5f) / float2(float(u.width), float(u.height));\n";
  } else {
    ss << "  if (gid.x >= u.width || gid.y >= u.height) return;\n"
       << "  const uint idx = gid.y * u.width + gid.x;\n"
       << "  const float2 uv = (float2(gid) + 0.5f) / float2(float(u.width), float(u.height));\n";
  }
  ss << "  (void)uv;\n  float3 rgb = src[idx].rgb;\n";

  if (stage_bits & STAGE_COLORIN) {
    ss << "  rgb = float3(dot(u.cam_r0.xyz, rgb), dot(u.cam_r1.xyz, rgb), dot(u.cam_r2.xyz, rgb));\n"
       << "  rgb = dng_apply_profile_colorin(rgb, dng_hsm, u.dng_hsm_dims, dng_look, u.dng_look_dims, dng_tc, u.dng_has_tc, u.dng_flare_k, u.dng_flare_s, u.dng_flare_a);\n";
  }

  if (stage_bits & STAGE_EXPOSURE) {
    ss << "  {\n"
       << "    float3 orig = rgb;\n"
       << "    float3 mod = (orig - float3(u.exp_black)) * u.exp_scale;\n";
    if (mask_bits & 1u) {
      ss << "    float w = mask_exp[idx];\n";
    } else {
      ss << "    float w = u.exp_opacity;\n";
    }
    ss << "    if (u.exp_blend_mode == 9u) rgb = mix(orig, orig * max(mod, 0.0f), w);\n"
       << "    else if (u.exp_blend_mode == 19u) {\n"
       << "      float yo = max(dot(orig, float3(0.2627f, 0.6780f, 0.0593f)), 1e-6f);\n"
       << "      float ym = max(dot(mod, float3(0.2627f, 0.6780f, 0.0593f)), 0.0f);\n"
       << "      rgb = mix(orig, orig * (ym / yo), w);\n"
       << "    } else rgb = mix(orig, mod, w);\n"
       << "  }\n";
  }

  if (stage_bits & STAGE_TONEEQUAL) {
    ss << "  {\n"
       << "    constexpr sampler s_lin(address::clamp_to_edge, filter::linear);\n"
       << "    float ev_lum = te_map.sample(s_lin, uv).r;\n"
       << "    float corr = 0.0f, wsum = 1e-6f;\n"
       << "    for (int i = 0; i < 9; ++i) {\n"
       << "      float d = ev_lum - float(i - 8);\n"
       << "      float w = exp(-0.5f * d * d);\n"
       << "      corr += w * u.te_ev[i];\n"
       << "      wsum += w;\n"
       << "    }\n"
       << "    rgb *= exp2(corr / wsum);\n"
       << "  }\n";
  }

  if (stage_bits & STAGE_CHANNELMIXER) {
    ss << "  {\n"
       << "    float3 mod = float3(dot(u.cm_r0.xyz, rgb), dot(u.cm_r1.xyz, rgb), dot(u.cm_r2.xyz, rgb));\n"
       << "    if (u.chmix_clip > 0.5f) mod = max(mod, 0.0f);\n"
       << "    rgb = mix(rgb, mod, u.chmix_opacity);\n"
       << "  }\n";
  }

  if (stage_bits & STAGE_PRIMARIES) {
    ss << "  {\n"
       << "    rgb = float3(dot(u.pr_r0.xyz, rgb), dot(u.pr_r1.xyz, rgb), dot(u.pr_r2.xyz, rgb));\n"
       << "    rgb = max(rgb + u.primaries_tint.rgb * dot(rgb, float3(0.2627f, 0.6780f, 0.0593f)), 0.0f);\n"
       << "  }\n";
  }

  if (stage_bits & STAGE_NEGADOCTOR) {
    ss << "  {\n"
       << "    float3 d = max(u.neg_dmin.rgb / max(rgb, 1e-5f), 1.0f);\n"
       << "    float3 dens = log10(d) / max(u.neg_dmax, 0.1f);\n"
       << "    float3 pr = pow(max((dens + u.neg_black) * u.neg_wb.rgb, 1e-5f), float3(u.neg_gamma));\n"
       << "    rgb = clamp(pr / (1.0f + pr), 0.0f, 1.0f);\n"
       << "  }\n";
  }

  if (stage_bits & STAGE_RGBLEVELS) {
    ss << "  {\n"
       << "    float3 n = clamp((rgb - u.lv_black.rgb) / max(u.lv_white.rgb - u.lv_black.rgb, 1e-5f), 0.0f, 16.0f);\n"
       << "    rgb = pow(max(n, 0.0f), u.lv_gamma.rgb);\n"
       << "  }\n";
  }

  if (stage_bits & STAGE_COLOREQUAL) {
    ss << "  {\n"
       << "    float3 orig = rgb, c = max(orig, 0.0f);\n"
       << "    float3 lab = oklab_from_linear(max(c, 1e-8f));\n"
       << "    float C = length(lab.yz);\n"
       << "    float H = atan2(lab.z, lab.y);\n"
       << "    constexpr float kNodeH[8] = {0.5101100f, 0.9210495f, 1.9161565f, 2.4872907f, 3.4001002f, 4.6086865f, 5.1650161f, 5.7307210f};\n"
       << "    float sigma = max(0.2792527f * u.ce_smoothing, 0.0698132f), inv2s2 = 0.5f / (sigma * sigma);\n"
       << "    float Hsel = H - u.ce_hue_shift;\n"
       << "    Hsel -= 6.2831853f * floor(Hsel * 0.15915494f);\n"
       << "    float wsum = 1e-6f, sm = 0.0f, hd = 0.0f, bm = 0.0f;\n"
       << "    for (int i = 0; i < 8; ++i) {\n"
       << "      float dh = fabs(Hsel - kNodeH[i]); dh = min(dh, 6.2831853f - dh);\n"
       << "      float wi = exp(-dh * dh * inv2s2);\n"
       << "      wsum += wi; sm += wi * u.ce_sat[i]; hd += wi * u.ce_hue[i]; bm += wi * u.ce_bright[i];\n"
       << "    }\n"
       << "    sm /= wsum; hd /= wsum; bm /= wsum;\n"
       << "    float3 mod = orig;\n"
       << "    if (!(fabs(sm - 1.0f) < 1e-6f && fabs(hd) < 1e-6f && fabs(bm - 1.0f) < 1e-6f)) {\n"
       << "      float gate = smoothstep(0.0f, max(u.ce_threshold * 0.25f, 1e-4f), C);\n"
       << "      float nC = C * mix(1.0f, sm, gate), nH = H + hd * gate, nL = lab.x * mix(1.0f, bm, gate);\n"
       << "      mod = max(linear_from_oklab(float3(nL, nC * cos(nH), nC * sin(nH))), 0.0f);\n"
       << "    }\n"
       << "    rgb = mix(orig, mod, u.ce_opacity);\n"
       << "  }\n";
  }

  if (stage_bits & STAGE_COLORBALANCERGB) {
    ss << "  {\n"
       << "    float3 orig = rgb, c = max(orig, 0.0f);\n"
       << "    float Y = max(dot(c, float3(0.2627f, 0.6780f, 0.0593f)), 1e-6f);\n"
       << "    float t = clamp(Y / (Y + max(u.cb_mask_grey, 1e-3f)), 0.0f, 1.0f);\n"
       << "    float w_sh = pow(1.0f - t, max(u.cb_shadows_weight, 0.1f));\n"
       << "    float w_hi = pow(t, max(u.cb_highlights_weight, 0.1f));\n"
       << "    float w_mi = max(0.0f, 1.0f - w_sh - w_hi);\n"
       << "    float yd = u.cb_global_Y + w_sh * u.cb_shadows_Y + w_mi * u.cb_midtones_Y + w_hi * u.cb_highlights_Y;\n"
       << "    float3 tint = cb_tint_vec(u.cb_global_C, u.cb_global_H) + w_sh * cb_tint_vec(u.cb_shadows_C, u.cb_shadows_H) + w_mi * cb_tint_vec(u.cb_midtones_C, u.cb_midtones_H) + w_hi * cb_tint_vec(u.cb_highlights_C, u.cb_highlights_H);\n"
       << "    c = max(c * (1.0f + yd) + tint * (0.25f * Y), 0.0f);\n"
       << "    float br = u.cb_brill_gl + w_sh * u.cb_brill_sh + w_mi * u.cb_brill_mi + w_hi * u.cb_brill_hi;\n"
       << "    c *= max(0.1f, 1.0f + 0.5f * br);\n"
       << "    if (fabs(u.cb_contrast) > 1e-5f) { float g = max(u.cb_grey_fulcrum, 1e-4f); c = g * pow(max(c / g, 1e-6f), float3(1.0f + u.cb_contrast)); }\n"
       << "    float Y2 = max(dot(c, float3(0.2627f, 0.6780f, 0.0593f)), 1e-6f);\n"
       << "    float3 diff = c - float3(Y2);\n"
       << "    float cmag = length(diff) / (Y2 + 1e-4f);\n"
       << "    float cg = 1.0f + u.cb_chroma_gl + w_sh * u.cb_chroma_sh + w_mi * u.cb_chroma_mi + w_hi * u.cb_chroma_hi + u.cb_sat_gl + w_sh * u.cb_sat_sh + w_mi * u.cb_sat_mi + w_hi * u.cb_sat_hi + u.cb_vibrance * (1.0f - clamp(cmag, 0.0f, 1.0f));\n"
       << "    float3 mod = c;\n"
       << "    if (!(cg == 1.0f && u.cb_hue_rad == 0.0f)) mod = (u.cb_sat_formula == 1u) ? cb_chroma_oklab(c, cg, u.cb_hue_rad) : cb_chroma_linear(c, cg, u.cb_hue_rad);\n";
    if (mask_bits & 2u) {
      ss << "    float w = mask_cb[idx];\n";
    } else {
      ss << "    float w = u.cb_opacity;\n";
    }
    ss << "    rgb = mix(orig, mod, w);\n  }\n";
  }

  if (stage_bits & STAGE_COLORHARMONIZER) {
    ss << "  {\n"
       << "    float3 c = max(rgb, 0.0f);\n"
       << "    float Y = dot(c, float3(0.2627f, 0.6780f, 0.0593f));\n"
       << "    float a = c.r - 0.5f * (c.g + c.b), b = 0.8660254f * (c.g - c.b);\n"
       << "    float C = sqrt(a * a + b * b), H = atan2(b, a);\n"
       << "    float dh = atan2(sin(u.harm_anchor_rad - H), cos(u.harm_anchor_rad - H));\n"
       << "    float gate = smoothstep(0.0f, max(u.harm_neutral_prot, 0.02f), C / max(Y + 1e-4f, 1e-4f));\n"
       << "    float nH = H + dh * u.harm_pull * gate;\n"
       << "    float na = C * cos(nH), nb = C * sin(nH), dg = nb * 1.1547005f;\n"
       << "    rgb = max(float3(Y + 0.7373f * na - 0.30935f * dg, Y - 0.2627f * na + 0.19065f * dg, Y - 0.2627f * na - 0.80935f * dg), 0.0f);\n"
       << "  }\n";
  }

  if (stage_bits & STAGE_MONOCHROME) {
    ss << "  {\n"
       << "    float wr = clamp(0.2627f + 0.004f * u.mono_a, 0.02f, 0.90f);\n"
       << "    float wb = clamp(0.0593f - 0.004f * u.mono_b, 0.02f, 0.90f);\n"
       << "    float wg = max(1.0f - wr - wb, 0.05f);\n"
       << "    float y = dot(max(rgb, 0.0f), float3(wr, wg, wb));\n"
       << "    rgb = float3(y);\n"
       << "  }\n";
  }

  if (stage_bits & STAGE_COLORCONTRAST) {
    ss << "  {\n"
       << "    float Y = dot(rgb, float3(0.2627f, 0.6780f, 0.0593f));\n"
       << "    float3 d = rgb - float3(Y);\n"
       << "    rgb = max(float3(Y) + float3(d.r * u.cc_a_steep, d.g * 0.5f * (u.cc_a_steep + u.cc_b_steep), d.b * u.cc_b_steep), 0.0f);\n"
       << "  }\n";
  }

  if (stage_bits & STAGE_SPLITTONING) {
    ss << "  {\n"
       << "    float Y = clamp(dot(rgb, float3(0.2627f, 0.6780f, 0.0593f)), 0.0f, 1.0f);\n"
       << "    float hi = smoothstep(max(u.split_balance - 0.25f, 0.0f), min(u.split_balance + 0.25f, 1.0f), Y);\n"
       << "    float3 tsh = cb_tint_vec(u.split_sh_s * 0.35f, u.split_sh_h * 360.0f);\n"
       << "    float3 thi = cb_tint_vec(u.split_hi_s * 0.35f, u.split_hi_h * 360.0f);\n"
       << "    rgb = max(rgb + mix(tsh, thi, hi) * (0.25f * Y + 0.05f), 0.0f);\n"
       << "  }\n";
  }

  if (stage_bits & STAGE_GRADUATEDND) {
    ss << "  {\n"
       << "    float2 p = uv - float2(0.5f, u.gnd_offset * 0.01f);\n"
       << "    float proj = dot(p, float2(sin(u.gnd_rot_rad), -cos(u.gnd_rot_rad)));\n"
       << "    float span = mix(0.35f, 0.02f, clamp(u.gnd_hardness * 0.01f, 0.0f, 1.0f));\n"
       << "    float g = smoothstep(-span, span, proj);\n"
       << "    rgb *= exp2(-u.gnd_density * g);\n"
       << "  }\n";
  }

  if (stage_bits & STAGE_VIGNETTE) {
    ss << "  {\n"
       << "    float2 d = (uv - (float2(0.5f) + float2(u.vig_cx, u.vig_cy) * 0.5f)) * 2.0f;\n"
       << "    d.x *= max(u.vig_ratio, 0.2f);\n"
       << "    float r = length(d);\n"
       << "    float s0 = max(u.vig_scale * 0.01f, 0.05f);\n"
       << "    float f0 = max(u.vig_falloff * 0.01f, 0.05f);\n"
       << "    float vf = smoothstep(s0, s0 + f0, r);\n"
       << "    rgb *= exp2(u.vig_brightness * vf);\n"
       << "  }\n";
  }

  if (stage_bits & STAGE_SIGMOID) {
    ss << "  {\n"
       << "    float3 c = max(rgb, 0.0f);\n"
       << "    float3 ins = max(float3(dot(u.sig_in0.xyz, c), dot(u.sig_in1.xyz, c), dot(u.sig_in2.xyz, c)), 0.0f);\n"
       << "    float p = max(u.sig_contrast * 1.4f, 0.2f);\n"
       << "    float mid = 0.1845f * exp2(-u.sig_skew * 1.5f);\n"
       << "    float mag = u.sig_white;\n"
       << "    float off = mid * pow(max((mag - 0.1845f) / 0.1845f, 1e-3f), 1.0f / p);\n"
       << "    float3 pc = float3(dt_gen_loglogistic(ins.r, mag, p, off), dt_gen_loglogistic(ins.g, mag, p, off), dt_gen_loglogistic(ins.b, mag, p, off));\n"
       << "    float li = max(dot(ins, float3(0.2627f, 0.6780f, 0.0593f)), 1e-6f);\n"
       << "    float3 ratio = ins * (dt_gen_loglogistic(li, mag, p, off) / li);\n"
       << "    float3 m = (u.sig_color_proc == 1u) ? ratio : mix(pc, ratio, clamp(u.sig_hue_pres * 0.5f, 0.0f, 1.0f));\n"
       << "    m = max(m + float3(u.sig_black), 0.0f);\n"
       << "    rgb = max(float3(dot(u.sig_out0.xyz, m), dot(u.sig_out1.xyz, m), dot(u.sig_out2.xyz, m)), 0.0f);\n"
       << "  }\n";
  }
  // Independent display transforms, in canonical module order (sigmoid 45.3 ->
  // agx 45.5 -> filmicrgb 46.5 -> spektrafilm 46.7). An else-if chain here made
  // the second one a rendered no-op.
  if (stage_bits & STAGE_AGX) {
    ss << "  {\n"
       << "    float3 c = max(rgb, 1e-7f);\n"
       << "    float3 ins = max(float3(dot(u.agx_in0.xyz, c), dot(u.agx_in1.xyz, c), dot(u.agx_in2.xyz, c)), 1e-7f);\n"
       << "    float span = max(u.agx_white_ev - u.agx_black_ev, 0.5f);\n"
       << "    float3 lv = clamp((log2(ins / 0.18f) - float3(u.agx_black_ev)) / span, 0.0f, 1.0f);\n"
       << "    float pyg = pow(clamp(u.agx_pivot_y, 1e-4f, 0.999f), 1.0f / max(u.agx_gamma, 0.1f));\n"
       << "    float3 cv = float3(agx_sigmoid(lv.r, u.agx_pivot_x, pyg, u.agx_contrast, u.agx_toe_p, u.agx_sh_p),\n"
       << "                       agx_sigmoid(lv.g, u.agx_pivot_x, pyg, u.agx_contrast, u.agx_toe_p, u.agx_sh_p),\n"
       << "                       agx_sigmoid(lv.b, u.agx_pivot_x, pyg, u.agx_contrast, u.agx_toe_p, u.agx_sh_p));\n"
       << "    cv = pow(max(cv * u.agx_slope + float3(u.agx_lift), 0.0f), float3(1.0f / max(u.agx_brightness, 0.05f)));\n"
       << "    float lu = dot(cv, float3(0.2627f, 0.6780f, 0.0593f));\n"
       << "    cv = max(float3(lu) + (cv - float3(lu)) * u.agx_sat, 0.0f);\n"
       << "    float3 lin = mix(float3(u.agx_target_black), float3(u.agx_target_white), pow(clamp(cv, 0.0f, 1.0f), float3(max(u.agx_gamma, 0.1f))));\n"
       << "    float3 out = max(float3(dot(u.agx_out0.xyz, lin), dot(u.agx_out1.xyz, lin), dot(u.agx_out2.xyz, lin)), 0.0f);\n"
       << "    out = restore_hue_chroma(c, out, u.agx_hue_mix, u.agx_chroma_gain, u.agx_sat);\n"
       << "    rgb = out;\n"
       << "  }\n";
  }
  if (stage_bits & STAGE_FILMICRGB) {
    ss << "  {\n"
       << "    float3 c = max(rgb, 1e-6f);\n"
       << "    float nm = max(max(c.r, c.g), max(c.b, 1e-6f));\n"
       << "    float ly = log2(nm / max(u.filmic_grey, 1e-4f));\n"
       << "    float t = clamp((ly - u.filmic_black_ev) / max(u.filmic_white_ev - u.filmic_black_ev, 0.5f), 0.0f, 1.0f);\n"
       << "    float k = max(u.filmic_contrast * 2.2f, 0.5f);\n"
       << "    float s = 1.0f / (1.0f + exp(-k * (t - 0.5f)));\n"
       << "    float s0 = 1.0f / (1.0f + exp(0.5f * k)), s1 = 1.0f / (1.0f + exp(-0.5f * k));\n"
       << "    float m = pow(clamp((s - s0) / max(s1 - s0, 1e-5f), 0.0f, 1.0f), max(u.filmic_out_pow * 0.55f, 1.0f));\n"
       << "    float3 o = c * (m / nm);\n"
       << "    float lu = dot(o, float3(0.2627f, 0.6780f, 0.0593f));\n"
       << "    rgb = max(float3(lu) + (o - float3(lu)) * max(1.0f + u.filmic_sat * 0.01f, 0.0f), 0.0f);\n"
       << "  }\n";
  }
  if (stage_bits & STAGE_SPEKTRAFILM) {
    ss << "  {\n"
       << "    float3 c = max(rgb, 0.0f);\n"
       << "    float3 mapped = pow(c / (c + 0.35f), float3(max(u.spektra_contrast, 0.5f)));\n"
       << "    float lu = dot(mapped, float3(0.2627f, 0.6780f, 0.0593f));\n"
       << "    rgb = max(float3(lu) + (mapped - float3(lu)) * u.spektra_sat, 0.0f);\n"
       << "  }\n";
  }

  if (out_pack16 || out_pack8 || out_blit) {
    ss << "  if (any(isnan(rgb))) atomic_fetch_add_explicit(&audit[0], 1u, memory_order_relaxed);\n"
       << "  if (any(isinf(rgb))) atomic_fetch_add_explicit(&audit[1], 1u, memory_order_relaxed);\n"
       << "  float3 o = float3(dot(u.out_r0.xyz, rgb), dot(u.out_r1.xyz, rgb), dot(u.out_r2.xyz, rgb));\n"
       << "  if (u.transfer_mode < 4u) o = gamut_compress_out(o, u.out_ox0.xyz, u.out_ox1.xyz, u.out_ox2.xyz, u.out_ix0.xyz, u.out_ix1.xyz, u.out_ix2.xyz);\n"
       << "  o = apply_oetf(o, u.transfer_mode);\n";
    if (out_pack16) {
      ss << "  dst[idx] = ushort4(ushort(o.r * 65535.0f + 0.5f), ushort(o.g * 65535.0f + 0.5f), ushort(o.b * 65535.0f + 0.5f), 65535);\n";
    } else if (out_pack8) {
      ss << "  dst[idx] = uchar4(uchar(o.r * 255.0f + 0.5f), uchar(o.g * 255.0f + 0.5f), uchar(o.b * 255.0f + 0.5f), 255);\n";
    } else {
      ss << "  out_tex.write(float4(o, 1.0f), gid);\n";
    }
  } else {
    ss << "  dst[idx] = float4(rgb, 1.0f);\n";
  }
  ss << "}\n";
  return ss.str();
}

}  // namespace

ShaderGraphFuser::ShaderGraphFuser(id<MTLDevice> device) : device_(device) {}

id<MTLComputePipelineState> ShaderGraphFuser::compile_variant(uint32_t stage_bits,
                                                              uint32_t mask_bits) {
  @autoreleasepool {
    std::string src = generate_fused_msl_fp32(stage_bits, mask_bits);
    NSString* ns_src = [NSString stringWithUTF8String:src.c_str()];
    MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
    opts.mathMode = MTLMathModeFast;
    opts.languageVersion = MTLLanguageVersion3_2;
    NSError* err = nil;
    id<MTLLibrary> lib = [device_ newLibraryWithSource:ns_src options:opts error:&err];
    if (!lib) {
      std::fprintf(stderr, "[blazingtable] FP32 ShaderGraphFuser compile error: %s\n",
                   err ? err.localizedDescription.UTF8String : "unknown");
      return nil;
    }
    id<MTLFunction> fn = [lib newFunctionWithName:@"fused_pointwise_fp32"];
    if (!fn) return nil;
    id<MTLComputePipelineState> pso = [device_ newComputePipelineStateWithFunction:fn error:&err];
    if (!pso) {
      std::fprintf(stderr, "[blazingtable] FP32 ShaderGraphFuser PSO error: %s\n",
                   err ? err.localizedDescription.UTF8String : "unknown");
    }
    return pso;
  }
}

id<MTLComputePipelineState> ShaderGraphFuser::get_fused_pipeline(uint32_t stage_bits,
                                                                 uint32_t mask_bits,
                                                                 uint32_t& out_ops_fused) {
  out_ops_fused = uint32_t(__builtin_popcount(stage_bits));
  const uint64_t key = (uint64_t(stage_bits) << 8) | uint64_t(mask_bits & 0xFFu);
  auto it = cache_.find(key);
  if (it != cache_.end()) return it->second;
  id<MTLComputePipelineState> pso = compile_variant(stage_bits, mask_bits);
  if (pso) cache_[key] = pso;
  return pso;
}

}  // namespace bt
