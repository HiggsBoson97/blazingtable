#pragma once

// =============================================================================
// Blazingtable v0.9.4 — Single Authoritative FP32 Pointwise Math & Color Science
//
// Shared by:
//   - Precompiled function-constant fused kernels in `p0_fp32_kernels.metal`
//   - Standalone precompiled kernels (`colorin_f4`, `exposure_inst_f4`,
//     `toneequal_apply_f4`, `channelmixerrgb_f4`, `colorequal_f4`,
//     `colorbalancergb_inst_f4`, `agx_f4`, `sigmoid_f4`, `filmicrgb_f4`,
//     `colorout_*`, `compute_scopes_f4`) in `p0_fp32_kernels.metal`
//   - `grain_dither_f4` in `modern_iops_fp32.metal`
//
// Zero MSL runtime string duplication: fused and `--no-fusion` paths execute
// the exact same inline math functions.
// =============================================================================

#include "gpu_uniforms.h"

// =============================================================================
// 1. Shared Perceptual Color Science (Oklab, DNG 1.4 LUTs, Gamut Roll-off, OETF)
// =============================================================================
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

// --- DNG 1.4 Color Profile Helpers ---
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

// --- Rec2020 Luma-Null Plane & ColorBalanceRGB Chroma Engine ---
constant float3 kLumaPlaneP1 = float3(1.0522970f, -0.3650272f, -0.4881949f);
constant float3 kLumaPlaneP2 = float3(-0.2644760f, 0.1834416f, -0.9257263f);
constant float3 kLumaPlaneE1 = float3(0.8653021f, -0.3001613f, -0.4014419f);
constant float3 kLumaPlaneE2 = float3(-0.3486883f, 0.2148938f, -0.9122703f);

static inline float3 cb_tint_vec(float C, float H_deg) {
  float h = H_deg * 0.0174532925f;
  return C * (cos(h) * kLumaPlaneP1 + sin(h) * kLumaPlaneP2);
}

static inline float3 cb_chroma_oklab(float3 rgb, float gain, float hue_rad) {
  float3 lab = oklab_from_linear(max(rgb, 1e-8f));
  float C = length(lab.yz);
  if (C < 1e-7f) return rgb;
  float h = atan2(lab.z, lab.y) + hue_rad;
  float g = max(gain, 0.0f), ch = cos(h), sh = sin(h);
  float3 out = linear_from_oklab(float3(lab.x, C * g * ch, C * g * sh));
  if (min(out.r, min(out.g, out.b)) >= 0.0f) return out;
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

static inline float3 cb_chroma_linear(float3 rgb, float gain, float hue_rad) {
  float Y = dot(rgb, float3(0.2627f, 0.6780f, 0.0593f));
  float3 diff = rgb - float3(Y);
  if (hue_rad == 0.0f) return max(float3(Y) + diff * max(gain, 0.0f), 0.0f);
  float a = dot(diff, kLumaPlaneE1), b = dot(diff, kLumaPlaneE2);
  float ca = cos(hue_rad), sa = sin(hue_rad);
  float3 rot = (a * ca - b * sa) * kLumaPlaneE1 + (a * sa + b * ca) * kLumaPlaneE2;
  return max(float3(Y) + rot * max(gain, 0.0f), 0.0f);
}

// --- Output Gamut Roll-off & OETFs ---
constant float3 kXyzToR2020A = float3(1.7166512f, -0.3556708f, -0.2533663f);
constant float3 kXyzToR2020B = float3(-0.6666844f, 1.6164812f, 0.0157685f);
constant float3 kXyzToR2020C = float3(0.0176399f, -0.0427706f, 0.9421031f);
constant float3 kR2020ToXyzA = float3(0.6369580f, 0.1446169f, 0.1688810f);
constant float3 kR2020ToXyzB = float3(0.2627002f, 0.6779981f, 0.0593017f);
constant float3 kR2020ToXyzC = float3(0.0000000f, 0.0280727f, 1.0609851f);

static inline bool in_unit_cube(float3 v) {
  return all(v >= 0.0f) && all(v <= 1.0f);
}

static inline float3 out_rolloff_candidate(float L, float Ck, float ch, float sh, float Yl,
                                           float3 ix0, float3 ix1, float3 ix2) {
  float3 w = linear_from_oklab(float3(L, Ck * ch, Ck * sh));
  float Y1 = dot(w, float3(0.2627f, 0.6780f, 0.0593f));
  if (Y1 > 1e-12f) w *= Yl / Y1;
  float3 xyz = float3(dot(kR2020ToXyzA, w), dot(kR2020ToXyzB, w), dot(kR2020ToXyzC, w));
  return float3(dot(ix0, xyz), dot(ix1, xyz), dot(ix2, xyz));
}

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

static inline float3 pq_st2084_oetf(float3 lin_10k) {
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
  if (mode == 4u) return max(v, 0.0f);
  if (mode == 5u) return pq_st2084_oetf(max(v, 0.0f));
  v = clamp(v, 0.0f, 1.0f);
  if (mode == 3u) return v;
  if (mode == 1u) return pow(v, float3(1.0f / 2.19921875f));
  float3 lo = v * 12.92f;
  float3 hi = 1.055f * pow(max(v, 1e-7f), float3(1.0f / 2.4f)) - 0.055f;
  return select(hi, lo, v <= 0.0031308f);
}

static inline float3 apply_eotf_inv(float3 c, uint mode) {
  c = clamp(c, 0.0f, 1.0f);
  if (mode == 3u) return c;
  if (mode == 1u) return pow(c, float3(2.19921875f));
  float3 lo = c / 12.92f;
  float3 hi = pow(max((c + 0.055f) / 1.055f, 0.0f), float3(2.4f));
  return select(hi, lo, c <= 0.04045f);
}

// =============================================================================
// 2. Deterministic Film Grain + TPDF Dither (Shared with modern_iops_fp32.metal)
// =============================================================================
static inline float hash12(uint2 p, uint seed) {
  uint h = p.x * 374761393u + p.y * 668265263u + seed * 1442695041u;
  h = (h ^ (h >> 13)) * 1274126177u;
  return float(h ^ (h >> 16)) * (1.0f / 4294967296.0f);
}

static inline float3 pw_grain_dither(float3 rgb, uint2 gid,
                                     uint grain_en, uint dither_en,
                                     float grain_strength, float grain_scale,
                                     float midtones_bias, float dither_amp) {
  if (grain_en != 0u) {
    uint2 cell = gid / max(uint(round(grain_scale / 1600.0f)), 1u);
    float n = (hash12(cell, 11u) + hash12(cell, 29u) - 1.0f);
    float y = max(dot(rgb, float3(0.2627f, 0.6780f, 0.0593f)), 0.0f);
    float mid_env = 4.0f * clamp(y, 0.0f, 1.0f) * (1.0f - clamp(y, 0.0f, 1.0f));
    float amp = grain_strength * 0.14f * mix(0.35f, 1.0f, pow(mid_env, max(midtones_bias, 0.25f)));
    rgb = max(rgb + float3(n * amp), 0.0f);
  }
  if (dither_en != 0u) {
    float tpdf = (hash12(gid, 97u) - hash12(gid, 131u)) * dither_amp;
    rgb = max(rgb + float3(tpdf), 0.0f);
  }
  return rgb;
}

// =============================================================================
// 3. Single Canonical Per-Stage Pointwise Evaluators
// =============================================================================
static inline float3 pw_exposure(float3 orig, float black, float scale, uint blend_mode, float w) {
  float3 mod = (orig - float3(black)) * scale;
  if (blend_mode == 9u) return mix(orig, orig * max(mod, 0.0f), w);
  if (blend_mode == 19u) {
    float yo = max(dot(orig, float3(0.2627f, 0.6780f, 0.0593f)), 1e-6f);
    float ym = max(dot(mod, float3(0.2627f, 0.6780f, 0.0593f)), 0.0f);
    return mix(orig, orig * (ym / yo), w);
  }
  return mix(orig, mod, w);
}

static inline float3 pw_toneequal(float3 orig, float ev_lum, constant const float* ev, float w) {
  float corr = 0.0f, wsum = 1e-6f;
  for (int i = 0; i < 9; ++i) {
    float d = ev_lum - float(i - 8);
    float wt = exp(-0.5f * d * d);
    corr += wt * ev[i];
    wsum += wt;
  }
  float3 mod = orig * exp2(corr / wsum);
  return mix(orig, mod, w);
}

static inline float3 pw_channelmixer(float3 orig, float3 r0, float3 r1, float3 r2, bool clip_neg, float w) {
  float3 mod = float3(dot(r0, orig), dot(r1, orig), dot(r2, orig));
  if (clip_neg) mod = max(mod, 0.0f);
  return mix(orig, mod, w);
}

static inline float3 pw_colorequal(float3 orig, float threshold, float smoothing_hue,
                                   float hue_shift_rad,
                                   constant const float* sat,
                                   constant const float* hue,
                                   constant const float* bright,
                                   float w) {
  float3 c = max(orig, 0.0f);
  float3 lab = oklab_from_linear(max(c, 1e-8f));
  float C = length(lab.yz);
  float H = atan2(lab.z, lab.y);
  constexpr float kNodeH[8] = {
      0.5101100f, 0.9210495f, 1.9161565f, 2.4872907f,
      3.4001002f, 4.6086865f, 5.1650161f, 5.7307210f
  };
  float sigma = max(0.2792527f * smoothing_hue, 0.0698132f);
  float inv2s2 = 0.5f / (sigma * sigma);
  float Hsel = H - hue_shift_rad;
  Hsel -= 6.2831853f * floor(Hsel * 0.15915494f);
  float wsum = 1e-6f, sm = 0.0f, hd = 0.0f, bm = 0.0f;
  for (int i = 0; i < 8; ++i) {
    float dh = fabs(Hsel - kNodeH[i]);
    dh = min(dh, 6.2831853f - dh);
    float wi = exp(-dh * dh * inv2s2);
    wsum += wi;
    sm += wi * sat[i];
    hd += wi * hue[i];
    bm += wi * bright[i];
  }
  sm /= wsum;
  hd /= wsum;
  bm /= wsum;
  float3 mod = orig;
  if (!(fabs(sm - 1.0f) < 1e-6f && fabs(hd) < 1e-6f && fabs(bm - 1.0f) < 1e-6f)) {
    float gate = smoothstep(0.0f, max(threshold * 0.25f, 1e-4f), C);
    float nC = C * mix(1.0f, sm, gate);
    float nH = H + hd * gate;
    float nL = lab.x * mix(1.0f, bm, gate);
    mod = max(linear_from_oklab(float3(nL, nC * cos(nH), nC * sin(nH))), 0.0f);
  }
  return mix(orig, mod, w);
}

static inline float3 pw_colorbalancergb(float3 orig,
                                        float shadows_Y, float shadows_C, float shadows_H, float shadows_weight,
                                        float midtones_Y, float midtones_C, float midtones_H, float mask_grey,
                                        float highlights_Y, float highlights_C, float highlights_H, float highlights_weight,
                                        float global_Y, float global_C, float global_H,
                                        float chroma_sh, float chroma_mi, float chroma_hi, float chroma_gl,
                                        float sat_sh, float sat_mi, float sat_hi, float sat_gl,
                                        float brill_sh, float brill_mi, float brill_hi, float brill_gl,
                                        float vibrance, float grey_fulcrum, float contrast, float hue_rad,
                                        uint sat_formula, float w) {
  float3 c = max(orig, 0.0f);
  float Y = max(dot(c, float3(0.2627f, 0.6780f, 0.0593f)), 1e-6f);
  float t = clamp(Y / (Y + max(mask_grey, 1e-3f)), 0.0f, 1.0f);
  float w_sh = pow(1.0f - t, max(shadows_weight, 0.1f));
  float w_hi = pow(t, max(highlights_weight, 0.1f));
  float w_mi = max(0.0f, 1.0f - w_sh - w_hi);

  float yd = global_Y + w_sh * shadows_Y + w_mi * midtones_Y + w_hi * highlights_Y;
  float3 tint = cb_tint_vec(global_C, global_H)
              + w_sh * cb_tint_vec(shadows_C, shadows_H)
              + w_mi * cb_tint_vec(midtones_C, midtones_H)
              + w_hi * cb_tint_vec(highlights_C, highlights_H);
  c = max(c * (1.0f + yd) + tint * (0.25f * Y), 0.0f);

  float br = brill_gl + w_sh * brill_sh + w_mi * brill_mi + w_hi * brill_hi;
  c *= max(0.1f, 1.0f + 0.5f * br);

  if (fabs(contrast) > 1e-5f) {
    float g = max(grey_fulcrum, 1e-4f);
    c = g * pow(max(c / g, 1e-6f), float3(1.0f + contrast));
  }

  float Y2 = max(dot(c, float3(0.2627f, 0.6780f, 0.0593f)), 1e-6f);
  float3 diff = c - float3(Y2);
  float cmag = length(diff) / (Y2 + 1e-4f);
  float cg = 1.0f + chroma_gl + w_sh * chroma_sh + w_mi * chroma_mi + w_hi * chroma_hi
           + sat_gl + w_sh * sat_sh + w_mi * sat_mi + w_hi * sat_hi
           + vibrance * (1.0f - clamp(cmag, 0.0f, 1.0f));
  float3 mod = c;
  if (!(cg == 1.0f && hue_rad == 0.0f)) {
    mod = (sat_formula == 1u) ? cb_chroma_oklab(c, cg, hue_rad)
                              : cb_chroma_linear(c, cg, hue_rad);
  }
  return mix(orig, mod, w);
}

static inline float3 pw_sigmoid(float3 rgb,
                                float3 in0, float3 in1, float3 in2,
                                float3 out0, float3 out1, float3 out2,
                                float contrast, float skew, float white_t, float black_t,
                                float hue_pres, uint color_proc) {
  float3 c = max(rgb, 0.0f);
  float3 ins = max(float3(dot(in0, c), dot(in1, c), dot(in2, c)), 0.0f);
  float p = max(contrast * 1.4f, 0.2f);
  float mid = 0.1845f * exp2(-skew * 1.5f);
  float mag = white_t;
  float off = mid * pow(max((mag - 0.1845f) / 0.1845f, 1e-3f), 1.0f / p);
  float3 pc = float3(dt_gen_loglogistic(ins.r, mag, p, off),
                     dt_gen_loglogistic(ins.g, mag, p, off),
                     dt_gen_loglogistic(ins.b, mag, p, off));
  float li = max(dot(ins, float3(0.2627f, 0.6780f, 0.0593f)), 1e-6f);
  float3 ratio = ins * (dt_gen_loglogistic(li, mag, p, off) / li);
  float3 m = (color_proc == 1u) ? ratio : mix(pc, ratio, clamp(hue_pres * 0.5f, 0.0f, 1.0f));
  m = max(m + float3(black_t), 0.0f);
  return max(float3(dot(out0, m), dot(out1, m), dot(out2, m)), 0.0f);
}

static inline float3 pw_agx(float3 rgb,
                            float3 in0, float3 in1, float3 in2,
                            float3 out0, float3 out1, float3 out2,
                            float black_ev, float white_ev, float pivot_x, float pivot_y,
                            float contrast, float toe_p, float sh_p,
                            float slope, float lift, float brightness, float sat,
                            float gamma, float target_black, float target_white,
                            float hue_mix, float chroma_gain) {
  float3 c = max(rgb, 1e-7f);
  float3 ins = max(float3(dot(in0, c), dot(in1, c), dot(in2, c)), 1e-7f);
  float span = max(white_ev - black_ev, 0.5f);
  float3 lv = clamp((log2(ins / 0.18f) - float3(black_ev)) / span, 0.0f, 1.0f);
  float pyg = pow(clamp(pivot_y, 1e-4f, 0.999f), 1.0f / max(gamma, 0.1f));
  float3 cv = float3(agx_sigmoid(lv.r, pivot_x, pyg, contrast, toe_p, sh_p),
                     agx_sigmoid(lv.g, pivot_x, pyg, contrast, toe_p, sh_p),
                     agx_sigmoid(lv.b, pivot_x, pyg, contrast, toe_p, sh_p));
  cv = pow(max(cv * slope + float3(lift), 0.0f), float3(1.0f / max(brightness, 0.05f)));
  float lu = dot(cv, float3(0.2627f, 0.6780f, 0.0593f));
  cv = max(float3(lu) + (cv - float3(lu)) * sat, 0.0f);
  float3 lin = mix(float3(target_black), float3(target_white), pow(clamp(cv, 0.0f, 1.0f), float3(max(gamma, 0.1f))));
  float3 out = max(float3(dot(out0, lin), dot(out1, lin), dot(out2, lin)), 0.0f);
  return restore_hue_chroma(c, out, hue_mix, chroma_gain, sat);
}

static inline float3 pw_filmicrgb(float3 rgb, float grey, float black_ev, float white_ev,
                                  float contrast, float sat, float out_pow) {
  float3 c = max(rgb, 1e-6f);
  float nm = max(max(c.r, c.g), max(c.b, 1e-6f));
  float ly = log2(nm / max(grey, 1e-4f));
  float t = clamp((ly - black_ev) / max(white_ev - black_ev, 0.5f), 0.0f, 1.0f);
  float k = max(contrast * 2.2f, 0.5f);
  float s = 1.0f / (1.0f + exp(-k * (t - 0.5f)));
  float s0 = 1.0f / (1.0f + exp(0.5f * k)), s1 = 1.0f / (1.0f + exp(-0.5f * k));
  float m = pow(clamp((s - s0) / max(s1 - s0, 1e-5f), 0.0f, 1.0f), max(out_pow * 0.55f, 1.0f));
  float3 o = c * (m / nm);
  float lu = dot(o, float3(0.2627f, 0.6780f, 0.0593f));
  return max(float3(lu) + (o - float3(lu)) * max(1.0f + sat * 0.01f, 0.0f), 0.0f);
}

static inline float3 pw_colorout_oetf(float3 rgb,
                                      float3 r0, float3 r1, float3 r2,
                                      float3 ox0, float3 ox1, float3 ox2,
                                      float3 ix0, float3 ix1, float3 ix2,
                                      uint transfer_mode) {
  float3 out = float3(dot(r0, rgb), dot(r1, rgb), dot(r2, rgb));
  if (transfer_mode < 4u) out = gamut_compress_out(out, ox0, ox1, ox2, ix0, ix1, ix2);
  return apply_oetf(out, transfer_mode);
}

// =============================================================================
// 3b. P18 Track B — Programmable Pro Color Engine (scene-referred, pre-tonemap)
// =============================================================================
// Baked on the host by src/core/spline_lut.cpp into a 7 x 256 FP32 table
// (channels: luma, red, green, blue, hue_vs_hue, hue_vs_sat, hue_vs_luma).
//
// The tone curves live in an exponent-2.0 perceptual domain: v = sqrt(scene
// linear), scene linear = v^2. That is a perceptually uniform [0..1] domain
// (mid grey 0.18 sits at 0.42, just under the centre knot), it is EXACTLY
// invertible, and it costs a single hardware sqrt instead of two pow() per
// channel - which is what keeps the whole Pro Color stack on the 120 Hz budget.
// HDR values above 1.0 extend smoothly (sqrt keeps the shoulder monotone).
static inline float pc_tone_encode(float x) {
  return sqrt(max(x, 0.0f));
}

static inline float pc_tone_decode(float v) {
  v = max(v, 0.0f);
  return v * v;
}

// Wraps an angle difference into [-pi, pi] without atan2/sin/cos.
static inline float pc_wrap_pi(float x) {
  return x - 6.2831853071795864f * rint(x * 0.15915494309189535f);
}

static inline float pc_lut_tone(device const float* lut, uint ch, float t) {
  t = clamp(t, 0.0f, 1.0f);
  const float f = t * 255.0f;
  int i = int(floor(f));
  i = clamp(i, 0, 254);
  const float frac = f - float(i);
  const uint base = ch * 256u + uint(i);
  return mix(lut[base], lut[base + 1u], frac);
}

static inline float pc_lut_hue(device const float* lut, uint ch, float t) {
  t = t - floor(t);
  const float f = t * 256.0f;
  const int i = int(floor(f)) & 255;
  const float frac = f - floor(f);
  const uint base = ch * 256u;
  return mix(lut[base + uint(i)], lut[base + uint((i + 1) & 255)], frac);
}

// Monotone cubic tone curve over the perceptual domain, extended above scene
// white along the endpoint tangent so HDR highlights keep a smooth shoulder.
static inline float pc_curve_apply(device const float* lut, uint ch, float x, float end_slope) {
  const float v = pc_tone_encode(x);
  float v2;
  if (v <= 1.0f) {
    v2 = pc_lut_tone(lut, ch, v);
  } else {
    v2 = pc_lut_tone(lut, ch, 1.0f) + (v - 1.0f) * end_slope;
  }
  return pc_tone_decode(max(v2, 0.0f));
}

static inline float3 pc_hal_bilerp(device const float4* buf, uint qw, uint qh, float sx, float sy) {
  const int x0 = int(floor(sx));
  const int y0 = int(floor(sy));
  const float fx = sx - float(x0);
  const float fy = sy - float(y0);
  const int xa = clamp(x0, 0, int(qw) - 1);
  const int xb = clamp(x0 + 1, 0, int(qw) - 1);
  const int ya = clamp(y0, 0, int(qh) - 1);
  const int yb = clamp(y0 + 1, 0, int(qh) - 1);
  const float3 v00 = buf[uint(ya) * qw + uint(xa)].rgb;
  const float3 v10 = buf[uint(ya) * qw + uint(xb)].rgb;
  const float3 v01 = buf[uint(yb) * qw + uint(xa)].rgb;
  const float3 v11 = buf[uint(yb) * qw + uint(xb)].rgb;
  return mix(mix(v00, v10, fx), mix(v01, v11, fx), fy);
}

// curves: ratio-preserving monotone luma + per-channel RGB curves and the
// periodic Oklab hue curves (hue shift / chroma / EV).
static inline float3 pc_eval_curves(float3 rgb, uint idx, constant FusedPointwiseUniforms& u,
                                    device const float* lut, device const float* mask_curves) {
  if ((u.flags & (STAGE_CURVES_LUMA | STAGE_CURVES_RGB)) == 0u) return rgb;
  const float3 in_rgb = rgb;
  const float w = (u.mask_flags & PC_MASK_CURVES) ? clamp(mask_curves[idx], 0.0f, 1.0f) : 1.0f;
  if (w <= 1e-6f) return rgb;
  float3 c = rgb;
  if ((u.flags & STAGE_CURVES_LUMA) != 0u) {
    // Ratio-preserving luma curve: contrast in the perceptual tone domain scales
    // every channel by the same luminance ratio, so midtone contrast never
    // introduces a hue or chroma shift.
    const float Y = max(dot(c, float3(0.2627f, 0.6780f, 0.0593f)), 1e-6f);
    const float Y2 = max(pc_curve_apply(lut, 0u, Y, u.pc_curve_slope_luma), 0.0f);
    c = c * (Y2 / Y);
  }
  if ((u.flags & STAGE_CURVES_RGB) != 0u) {
    c = float3(pc_curve_apply(lut, 1u, c.r, u.pc_curve_slope_red),
               pc_curve_apply(lut, 2u, c.g, u.pc_curve_slope_green),
               pc_curve_apply(lut, 3u, c.b, u.pc_curve_slope_blue));
  }
  return mix(in_rgb, c, w);
}

// (The Oklab stages live in slab form below: one Oklab evaluation serves the
//  hue curves, colorslice and skinuniformity in that exact order.)
static inline float3 pc_eval_oklab_stages(float3 rgb, uint idx, constant FusedPointwiseUniforms& u,
                                          device const float* lut, device const float* mask_curves,
                                          device const float* mask_slice, device const float* mask_skin) {
  const bool curves_hue = (u.flags & STAGE_CURVES_HUE) != 0u;
  const bool slice_on = (u.flags & STAGE_COLORSLICE) != 0u;
  const bool skin_on = (u.flags & STAGE_SKINUNIFORMITY) != 0u;
  if (!curves_hue && !slice_on && !skin_on) return rgb;
  const float w_curves = (u.mask_flags & PC_MASK_CURVES) ? clamp(mask_curves[idx], 0.0f, 1.0f) : 1.0f;
  const float w_slice = (u.mask_flags & PC_MASK_SLICE) ? clamp(mask_slice[idx], 0.0f, 1.0f) : 1.0f;
  const float w_skin = (u.mask_flags & PC_MASK_SKIN) ? clamp(mask_skin[idx], 0.0f, 1.0f) : 1.0f;
  if (w_curves <= 1e-6f && w_slice <= 1e-6f && w_skin <= 1e-6f) return rgb;
  const float3 lab = oklab_from_linear(max(rgb, 1e-9f));
  float L = lab.x;
  float C = length(lab.yz);
  float h = atan2(lab.z, lab.y);
  bool touched = false;

  // curves: periodic cubic hue curves (hue shift deg, chroma multiplier, EV)
  if (curves_hue && w_curves > 1e-6f) {
    float t = h * 0.15915494309189535f;   // Oklab hue -> [0, 1) (knot 0 = 0 deg)
    t = t - floor(t);
    const float dh = pc_lut_hue(lut, 4u, t) * 0.017453292519943295f;
    const float sm = pc_lut_hue(lut, 5u, t);
    const float ev = pc_lut_hue(lut, 6u, t);
    const float gate = smoothstep(0.004f, 0.02f, C) * w_curves;
    h += dh * gate;
    C *= max(mix(1.0f, sm, gate), 0.0f);
    L *= exp2(ev * gate * 0.33333334f);
    touched = true;
  }

  // colorslice: Point Color / Color Slice with Subtractive Dye Density
  if (slice_on && w_slice > 1e-6f) {
    const float dHue = abs(pc_wrap_pi(h - u.pc_cs_hue_center_rad));
    const float hr = max(u.pc_cs_hue_range_rad, 0.02f);
    const float fo = clamp(u.pc_cs_falloff, 0.05f, 1.0f);
    const float wHue = 1.0f - smoothstep(hr * (1.0f - fo), hr, dHue);
    const float wChroma = smoothstep(u.pc_cs_chroma_min * 0.5f, u.pc_cs_chroma_min * 1.5f + 0.005f, C);
    const float edge = clamp(0.08f * fo + 0.01f, 0.01f, 0.30f);
    const float wLuma = smoothstep(u.pc_cs_luma_min - edge, u.pc_cs_luma_min + edge, L) *
                        (1.0f - smoothstep(u.pc_cs_luma_max - edge, u.pc_cs_luma_max + edge, L));
    const float w = wHue * wChroma * wLuma * w_slice;
    if (w > 1e-6f) {
      h += u.pc_cs_hue_shift_rad * w;
      C *= max(1.0f + u.pc_cs_sat_shift * w, 0.0f);
      L *= exp2(u.pc_cs_luma_shift * w);
      // Subtractive Dye Density: positive density deepens perceptual lightness
      // proportionally to chroma (L_new = L * exp(-k * density * C_norm)) while
      // gently enriching dye purity - film-like density build-up that AgX then
      // rolls off, so saturated color never clips into neon.
      const float Cnorm = clamp(C / 0.25f, 0.0f, 1.0f);
      const float dens = u.pc_cs_density * w;
      L *= exp(-1.6f * dens * Cnorm);
      C *= (1.0f + 0.35f * dens * Cnorm);
      touched = true;
    }
  }

  // skinuniformity: 3D skin tone uniformity around the Oklab anchor
  if (skin_on && w_skin > 1e-6f) {
    const float dh_anchor = pc_wrap_pi(u.pc_sk_anchor_hue_rad - h);
    const float dHue = abs(dh_anchor);
    const float hr = max(u.pc_sk_hue_range_rad, 0.02f);
    const float soft = clamp(u.pc_sk_smoothness, 0.0f, 1.0f);
    const float wHue = 1.0f - smoothstep(hr * (1.0f - soft), hr, dHue);
    const float wChroma = smoothstep(0.004f, 0.02f, C);   // neutrals stay neutral
    const float w = wHue * wChroma * w_skin;
    if (w > 1e-6f) {
      h += dh_anchor * clamp(u.pc_sk_hue_unif, 0.0f, 1.0f) * w;
      C = max(mix(C, max(u.pc_sk_anchor_chroma, 0.0f), clamp(u.pc_sk_chroma_unif, 0.0f, 1.0f) * w), 0.0f);
      // Power-law contraction toward the anchor lightness keeps multiplicative
      // micro-contrast (no plastic flattening).
      const float ul = clamp(u.pc_sk_luma_unif, 0.0f, 1.0f) * w;
      if (ul > 1e-6f) {
        const float anchor = max(u.pc_sk_anchor_luma, 1e-3f);
        const float ratio = max(L, 1e-3f) / anchor;
        L = anchor * pow(ratio, 1.0f - ul);
      }
      touched = true;
    }
  }

  if (!touched) return rgb;
  C = max(C, 0.0f);
  L = clamp(L, 0.0f, 4.0f);
  return max(linear_from_oklab(float3(L, C * cos(h), C * sin(h))), 0.0f);
}

// Scalar luminance excess above the halation threshold for a post-pro-color
// scene-linear pixel.
static inline float pc_hal_excess(float3 rgb, constant FusedPointwiseUniforms& u) {
  if (u.pc_hal_strength <= 0.0f && u.pc_bloom_strength <= 0.0f) return 0.0f;
  return max(dot(max(rgb, 0.0f), float3(0.2627f, 0.6780f, 0.0593f)) - u.pc_hal_threshold, 0.0f);
}

// Threadgroup-cooperative quarter-resolution extraction: every 16x16 threadgroup
// holds four 4x4 pixel blocks, so the block average is staged in threadgroup
// memory and one thread per block writes the tinted halation excess and the
// neutral bloom excess. Runs inside the fused pass that ends just before the
// halation blur, which removes an entire full-resolution read from the frame.
static inline void pc_hal_extract_blocks(threadgroup float* ex, uint2 tid, uint2 tg, float excess,
                                         constant FusedPointwiseUniforms& u,
                                         device float4* hal_q4, device float4* bloom_q4) {
  ex[tid.y * 16u + tid.x] = excess;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if ((tid.x & 3u) != 0u || (tid.y & 3u) != 0u) return;
  float acc = 0.0f;
  for (uint dy = 0u; dy < 4u; ++dy) {
    const uint row = (tid.y + dy) * 16u + tid.x;
    acc += ex[row] + ex[row + 1u] + ex[row + 2u] + ex[row + 3u];
  }
  const uint qx = (tg.x * 16u + tid.x) / 4u;
  const uint qy = (tg.y * 16u + tid.y) / 4u;
  if (qx >= u.pc_hal_q_w || qy >= u.pc_hal_q_h) return;
  // Average over the block's real in-bounds pixels only: a border block that
  // covers 2 valid columns must not be dimmed by the two out-of-frame zeros.
  const uint bx = qx * 4u, by = qy * 4u;
  const uint bw = min(4u, u.width > bx ? u.width - bx : 0u);
  const uint bh = min(4u, u.height > by ? u.height - by : 0u);
  const float inv = 1.0f / max(float(bw * bh), 1.0f);
  const float e = max(acc * inv, 0.0f);
  const uint qi = qy * u.pc_hal_q_w + qx;
  hal_q4[qi] = float4(e * u.pc_hal_tint.xyz, 1.0f);
  bloom_q4[qi] = float4(e, e, e, 1.0f);
}

// halation: additive red-orange emulsion scatter + neutral optical bloom from
// the quarter-resolution Gaussian pyramids, bilinear-sampled at this pixel.
static inline float3 pc_eval_halation(float3 rgb, uint idx, uint2 gid, constant FusedPointwiseUniforms& u,
                                      device const float4* hal_q4, device const float4* bloom_q4,
                                      device const float* mask_hal) {
  if (u.pc_hal_strength <= 0.0f && u.pc_bloom_strength <= 0.0f) return rgb;
  const float w = (u.pc_hal_has_mask != 0u) ? clamp(mask_hal[idx], 0.0f, 1.0f) : 1.0f;
  if (w <= 1e-6f) return rgb;
  const float sx = (float(gid.x) + 0.5f) * (float(u.pc_hal_q_w) / float(u.width)) - 0.5f;
  const float sy = (float(gid.y) + 0.5f) * (float(u.pc_hal_q_h) / float(u.height)) - 0.5f;
  const float3 gh = (u.pc_hal_strength > 0.0f) ? pc_hal_bilerp(hal_q4, u.pc_hal_q_w, u.pc_hal_q_h, sx, sy) : float3(0.0f);
  const float3 gb = (u.pc_bloom_strength > 0.0f) ? pc_hal_bilerp(bloom_q4, u.pc_hal_q_w, u.pc_hal_q_h, sx, sy) : float3(0.0f);
  return max(rgb + w * (u.pc_hal_strength * gh + u.pc_bloom_strength * gb), 0.0f);
}

// =============================================================================
// 4. Function-Constant Fused Pointwise Graph (Precompiled AIR, Zero JIT!)
// =============================================================================
#ifdef BT_DEFINE_FUSED_KERNELS

constant bool fc_stage_colorin         [[function_constant(0)]];
constant bool fc_stage_exposure        [[function_constant(1)]];
constant bool fc_stage_toneequal       [[function_constant(2)]];
constant bool fc_stage_channelmixer    [[function_constant(3)]];
constant bool fc_stage_primaries       [[function_constant(4)]];
constant bool fc_stage_rgblevels       [[function_constant(5)]];
constant bool fc_stage_colorequal      [[function_constant(6)]];
constant bool fc_stage_colorbalancergb [[function_constant(7)]];
constant bool fc_stage_colorharmonizer [[function_constant(8)]];
constant bool fc_stage_negadoctor      [[function_constant(9)]];
constant bool fc_stage_monochrome      [[function_constant(10)]];
constant bool fc_stage_colorcontrast   [[function_constant(11)]];
constant bool fc_stage_splittoning     [[function_constant(12)]];
constant bool fc_stage_graduatednd     [[function_constant(13)]];
constant bool fc_stage_vignette        [[function_constant(14)]];
constant bool fc_stage_sigmoid         [[function_constant(15)]];
constant bool fc_stage_agx             [[function_constant(16)]];
constant bool fc_stage_filmicrgb       [[function_constant(17)]];
constant bool fc_stage_spektrafilm     [[function_constant(18)]];
constant bool fc_stage_grain_dither    [[function_constant(19)]];
constant bool fc_mask_exp              [[function_constant(20)]];
constant bool fc_mask_cb               [[function_constant(21)]];
// P18 Track B — Programmable Pro Color Engine (stage bits 23..28, mask bits 2..5)
constant bool fc_stage_curves_luma     [[function_constant(22)]];
constant bool fc_stage_curves_rgb      [[function_constant(23)]];
constant bool fc_stage_curves_hue      [[function_constant(24)]];
constant bool fc_stage_colorslice      [[function_constant(25)]];
constant bool fc_stage_skinuniformity  [[function_constant(26)]];
constant bool fc_stage_halation        [[function_constant(27)]];
constant bool fc_mask_curves           [[function_constant(28)]];
constant bool fc_mask_slice            [[function_constant(29)]];
constant bool fc_mask_skin             [[function_constant(30)]];
constant bool fc_mask_hal              [[function_constant(31)]];
constant bool fc_hal_extract           [[function_constant(32)]];

static inline float3 eval_fused_pointwise_stages(
    float3 rgb,
    uint idx,
    uint2 gid,
    float2 uv,
    constant FusedPointwiseUniforms& u,
    device const float* mask_exp,
    device const float* mask_cb,
    device const float4* dng_hsm,
    device const float4* dng_look,
    device const float* dng_tc,
    texture2d<float, access::sample> te_map,
    device const float* pc_lut,
    device const float* pc_mask_curves,
    device const float* pc_mask_slice,
    device const float* pc_mask_skin,
    device const float4* pc_hal_q4,
    device const float4* pc_bloom_q4,
    device const float* pc_mask_hal) {
  if (fc_stage_colorin) {
    rgb = float3(dot(u.cam_r0.xyz, rgb), dot(u.cam_r1.xyz, rgb), dot(u.cam_r2.xyz, rgb));
    rgb = dng_apply_profile_colorin(rgb, dng_hsm, u.dng_hsm_dims, dng_look, u.dng_look_dims,
                                    dng_tc, u.dng_has_tc, u.dng_flare_k, u.dng_flare_s, u.dng_flare_a);
  }
  if (fc_stage_exposure) {
    float w = fc_mask_exp ? mask_exp[idx] : u.exp_opacity;
    rgb = pw_exposure(rgb, u.exp_black, u.exp_scale, u.exp_blend_mode, w);
  }
  if (fc_stage_toneequal) {
    constexpr sampler s_lin(address::clamp_to_edge, filter::linear);
    float ev_lum = te_map.sample(s_lin, uv).r;
    rgb = pw_toneequal(rgb, ev_lum, u.te_ev, 1.0f);
  }
  if (fc_stage_channelmixer) {
    rgb = pw_channelmixer(rgb, u.cm_r0.xyz, u.cm_r1.xyz, u.cm_r2.xyz,
                          u.chmix_clip > 0.5f, u.chmix_opacity);
  }
  if (fc_stage_primaries) {
    rgb = float3(dot(u.pr_r0.xyz, rgb), dot(u.pr_r1.xyz, rgb), dot(u.pr_r2.xyz, rgb));
    rgb = max(rgb + u.primaries_tint.rgb * dot(rgb, float3(0.2627f, 0.6780f, 0.0593f)), 0.0f);
  }
  if (fc_stage_negadoctor) {
    float3 d = max(u.neg_dmin.rgb / max(rgb, 1e-5f), 1.0f);
    float3 dens = log10(d) / max(u.neg_dmax, 0.1f);
    float3 pr = pow(max((dens + u.neg_black) * u.neg_wb.rgb, 1e-5f), float3(u.neg_gamma));
    rgb = clamp(pr / (1.0f + pr), 0.0f, 1.0f);
  }
  if (fc_stage_rgblevels) {
    float3 n = clamp((rgb - u.lv_black.rgb) / max(u.lv_white.rgb - u.lv_black.rgb, 1e-5f), 0.0f, 16.0f);
    rgb = pow(max(n, 0.0f), u.lv_gamma.rgb);
  }
  if (fc_stage_colorequal) {
    rgb = pw_colorequal(rgb, u.ce_threshold, u.ce_smoothing, u.ce_hue_shift,
                        u.ce_sat, u.ce_hue, u.ce_bright, u.ce_opacity);
  }
  if (fc_stage_colorbalancergb) {
    float w = fc_mask_cb ? mask_cb[idx] : u.cb_opacity;
    rgb = pw_colorbalancergb(
        rgb,
        u.cb_shadows_Y, u.cb_shadows_C, u.cb_shadows_H, u.cb_shadows_weight,
        u.cb_midtones_Y, u.cb_midtones_C, u.cb_midtones_H, u.cb_mask_grey,
        u.cb_highlights_Y, u.cb_highlights_C, u.cb_highlights_H, u.cb_highlights_weight,
        u.cb_global_Y, u.cb_global_C, u.cb_global_H,
        u.cb_chroma_sh, u.cb_chroma_mi, u.cb_chroma_hi, u.cb_chroma_gl,
        u.cb_sat_sh, u.cb_sat_mi, u.cb_sat_hi, u.cb_sat_gl,
        u.cb_brill_sh, u.cb_brill_mi, u.cb_brill_hi, u.cb_brill_gl,
        u.cb_vibrance, u.cb_grey_fulcrum, u.cb_contrast, u.cb_hue_rad,
        u.cb_sat_formula, w);
  }
  if (fc_stage_colorharmonizer) {
    float3 c = max(rgb, 0.0f);
    float Y = dot(c, float3(0.2627f, 0.6780f, 0.0593f));
    float a = c.r - 0.5f * (c.g + c.b), b = 0.8660254f * (c.g - c.b);
    float C = sqrt(a * a + b * b), H = atan2(b, a);
    float dh = atan2(sin(u.harm_anchor_rad - H), cos(u.harm_anchor_rad - H));
    float gate = smoothstep(0.0f, max(u.harm_neutral_prot, 0.02f), C / max(Y + 1e-4f, 1e-4f));
    float nH = H + dh * u.harm_pull * gate;
    float na = C * cos(nH), nb = C * sin(nH), dg = nb * 1.1547005f;
    rgb = max(float3(Y + 0.7373f * na - 0.30935f * dg,
                     Y - 0.2627f * na + 0.19065f * dg,
                     Y - 0.2627f * na - 0.80935f * dg), 0.0f);
  }
  if (fc_stage_monochrome) {
    float wr = clamp(0.2627f + 0.004f * u.mono_a, 0.02f, 0.90f);
    float wb = clamp(0.0593f - 0.004f * u.mono_b, 0.02f, 0.90f);
    float wg = max(1.0f - wr - wb, 0.05f);
    rgb = float3(dot(max(rgb, 0.0f), float3(wr, wg, wb)));
  }
  if (fc_stage_colorcontrast) {
    float Y = dot(rgb, float3(0.2627f, 0.6780f, 0.0593f));
    float3 d = rgb - float3(Y);
    rgb = max(float3(Y) + float3(d.r * u.cc_a_steep,
                                 d.g * 0.5f * (u.cc_a_steep + u.cc_b_steep),
                                 d.b * u.cc_b_steep), 0.0f);
  }
  if (fc_stage_splittoning) {
    float Y = clamp(dot(rgb, float3(0.2627f, 0.6780f, 0.0593f)), 0.0f, 1.0f);
    float hi = smoothstep(max(u.split_balance - 0.25f, 0.0f), min(u.split_balance + 0.25f, 1.0f), Y);
    float3 tsh = cb_tint_vec(u.split_sh_s * 0.35f, u.split_sh_h * 360.0f);
    float3 thi = cb_tint_vec(u.split_hi_s * 0.35f, u.split_hi_h * 360.0f);
    rgb = max(rgb + mix(tsh, thi, hi) * (0.25f * Y + 0.05f), 0.0f);
  }
  if (fc_stage_graduatednd) {
    float2 p = uv - float2(0.5f, u.gnd_offset * 0.01f);
    float proj = dot(p, float2(sin(u.gnd_rot_rad), -cos(u.gnd_rot_rad)));
    float span = mix(0.35f, 0.02f, clamp(u.gnd_hardness * 0.01f, 0.0f, 1.0f));
    float g = smoothstep(-span, span, proj);
    rgb *= exp2(-u.gnd_density * g);
  }
  if (fc_stage_vignette) {
    float2 d = (uv - (float2(0.5f) + float2(u.vig_cx, u.vig_cy) * 0.5f)) * 2.0f;
    d.x *= max(u.vig_ratio, 0.2f);
    float r = length(d);
    float s0 = max(u.vig_scale * 0.01f, 0.05f);
    float f0 = max(u.vig_falloff * 0.01f, 0.05f);
    float vf = smoothstep(s0, s0 + f0, r);
    rgb *= exp2(u.vig_brightness * vf);
  }
  // P18 Track B — Programmable Pro Color Engine, scene-referred and strictly
  // before the view transform (sigmoid/agx/filmicrgb) so every stage rolls off
  // filmically. Tone curves act in scene-linear; the hue curves, colorslice and
  // skinuniformity share ONE Oklab evaluation; halation adds its quarter-res
  // pyramid glow in linear light.
  if (fc_stage_curves_luma || fc_stage_curves_rgb) {
    rgb = pc_eval_curves(rgb, idx, u, pc_lut, pc_mask_curves);
  }
  if (fc_stage_curves_hue || fc_stage_colorslice || fc_stage_skinuniformity) {
    rgb = pc_eval_oklab_stages(rgb, idx, u, pc_lut, pc_mask_curves, pc_mask_slice, pc_mask_skin);
  }
  if (fc_stage_halation) {
    rgb = pc_eval_halation(rgb, idx, gid, u, pc_hal_q4, pc_bloom_q4, pc_mask_hal);
  }
  if (fc_stage_sigmoid) {
    rgb = pw_sigmoid(rgb, u.sig_in0.xyz, u.sig_in1.xyz, u.sig_in2.xyz,
                     u.sig_out0.xyz, u.sig_out1.xyz, u.sig_out2.xyz,
                     u.sig_contrast, u.sig_skew, u.sig_white, u.sig_black,
                     u.sig_hue_pres, u.sig_color_proc);
  }
  if (fc_stage_agx) {
    rgb = pw_agx(rgb, u.agx_in0.xyz, u.agx_in1.xyz, u.agx_in2.xyz,
                 u.agx_out0.xyz, u.agx_out1.xyz, u.agx_out2.xyz,
                 u.agx_black_ev, u.agx_white_ev, u.agx_pivot_x, u.agx_pivot_y,
                 u.agx_contrast, u.agx_toe_p, u.agx_sh_p,
                 u.agx_slope, u.agx_lift, u.agx_brightness, u.agx_sat,
                 u.agx_gamma, u.agx_target_black, u.agx_target_white,
                 u.agx_hue_mix, u.agx_chroma_gain);
  }
  if (fc_stage_filmicrgb) {
    rgb = pw_filmicrgb(rgb, u.filmic_grey, u.filmic_black_ev, u.filmic_white_ev,
                       u.filmic_contrast, u.filmic_sat, u.filmic_out_pow);
  }
  if (fc_stage_spektrafilm) {
    float3 c = max(rgb, 0.0f);
    float3 mapped = pow(c / (c + 0.35f), float3(max(u.spektra_contrast, 0.5f)));
    float lu = dot(mapped, float3(0.2627f, 0.6780f, 0.0593f));
    rgb = max(float3(lu) + (mapped - float3(lu)) * u.spektra_sat, 0.0f);
  }
  if (fc_stage_grain_dither) {
    rgb = pw_grain_dither(rgb, gid, u.grain_en, u.dither_en,
                          u.grain_strength, u.grain_scale, u.midtones_bias, u.dither_amp);
  }
  return rgb;
}

#endif  // BT_DEFINE_FUSED_KERNELS
