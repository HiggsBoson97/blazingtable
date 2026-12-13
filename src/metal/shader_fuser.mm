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
};

static inline float3 cb_tint_vec(float C, float H_deg) {
  float h = H_deg * 0.0174532925f;
  float a = C * cos(h), b = C * sin(h);
  return float3(a, -0.5f * a + 0.8660254f * b, -0.5f * a - 0.8660254f * b);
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
// --- Oklab on the Rec2020-linear working space -------------------------------
// Kept byte-identical to the unfused `agx_f4` in p0_fp32_kernels.metal: the
// fused and unfused walks must evaluate the exact same hue-restoration and
// chroma-ceiling maths, in the same order, from the same literals.
constant float3 kAgxR2L0 = float3(0.6166884418f, 0.3601590705f, 0.0230432935f);
constant float3 kAgxR2L1 = float3(0.2651401962f, 0.6358564847f, 0.0990302336f);
constant float3 kAgxR2L2 = float3(0.1001506451f, 0.2040043234f, 0.6963246774f);
constant float3 kAgxL2R0 = float3(2.1401404110f, -1.2463559505f, 0.1064317259f);
constant float3 kAgxL2R1 = float3(-0.8848324528f, 2.1631727207f, -0.2783615921f);
constant float3 kAgxL2R2 = float3(-0.0485790580f, -0.4544909080f, 1.5023562946f);

static inline float3 agx_oklab_from_linear(float3 c) {
  float3 lms = float3(dot(kAgxR2L0, c), dot(kAgxR2L1, c), dot(kAgxR2L2, c));
  float3 p = sign(lms) * pow(abs(lms), float3(1.0f / 3.0f));
  return float3(0.2104542553f * p.x + 0.7936177850f * p.y - 0.0040720468f * p.z,
                1.9779984951f * p.x - 2.4285922050f * p.y + 0.4505937099f * p.z,
                0.0259040371f * p.x + 0.7827717662f * p.y - 0.8086757660f * p.z);
}

static inline float3 agx_linear_from_oklab(float3 lab) {
  float3 p = float3(0.9999999985f * lab.x + 0.3963377922f * lab.y + 0.2158037581f * lab.z,
                    1.0000000089f * lab.x - 0.1055613423f * lab.y - 0.0638541748f * lab.z,
                    1.0000000547f * lab.x - 0.0894841821f * lab.y - 1.2914855379f * lab.z);
  float3 lms = p * p * p;
  return float3(dot(kAgxL2R0, lms), dot(kAgxL2R1, lms), dot(kAgxL2R2, lms));
}

static inline float3 agx_restore_hue_chroma(float3 pre, float3 post, float hue_mix, float gain_limit) {
  float3 lab_pre = agx_oklab_from_linear(max(pre, 1e-9f));
  float3 lab_post = agx_oklab_from_linear(max(post, 1e-9f));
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
  return max(agx_linear_from_oklab(float3(lab_post.x, c * cos(h_out), c * sin(h_out))), 0.0f);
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
    ss << "  rgb = float3(dot(u.cam_r0.xyz, rgb), dot(u.cam_r1.xyz, rgb), dot(u.cam_r2.xyz, rgb));\n";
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
       << "    float Y = dot(c, float3(0.2627f, 0.6780f, 0.0593f));\n"
       << "    float a = c.r - 0.5f * (c.g + c.b), b = 0.8660254f * (c.g - c.b);\n"
       << "    float C = sqrt(a * a + b * b);\n"
       << "    float H = atan2(b, a) - u.ce_hue_shift;\n"
       << "    if (H < 0.0f) H += 6.2831853f;\n"
       << "    constexpr float kNodeH[8] = {0.00f, 0.55f, 1.10f, 2.09f, 3.14f, 4.19f, 4.95f, 5.65f};\n"
       << "    float sigma = max(0.35f * u.ce_smoothing, 0.12f), inv2s2 = 0.5f / (sigma * sigma);\n"
       << "    float wsum = 1e-6f, sm = 0.0f, hd = 0.0f, bm = 0.0f;\n"
       << "    for (int i = 0; i < 8; ++i) {\n"
       << "      float dh = fabs(H - kNodeH[i]); dh = min(dh, 6.2831853f - dh);\n"
       << "      float wi = exp(-dh * dh * inv2s2);\n"
       << "      wsum += wi; sm += wi * u.ce_sat[i]; hd += wi * u.ce_hue[i]; bm += wi * u.ce_bright[i];\n"
       << "    }\n"
       << "    sm /= wsum; hd /= wsum; bm /= wsum;\n"
       << "    float gate = smoothstep(0.0f, max(u.ce_threshold, 1e-4f), C / max(Y + 1e-4f, 1e-4f));\n"
       << "    float nC = C * mix(1.0f, sm, gate), nH = H + u.ce_hue_shift + hd * gate, nY = Y * mix(1.0f, bm, gate);\n"
       << "    float na = nC * cos(nH), nb = nC * sin(nH), dg = nb * 1.1547005f;\n"
       << "    float3 mod = max(float3(nY + 0.7373f * na - 0.30935f * dg, nY - 0.2627f * na + 0.19065f * dg, nY - 0.2627f * na - 0.80935f * dg), 0.0f);\n"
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
       << "    float3 mod = max(float3(Y2) + diff * max(cg, 0.0f), 0.0f);\n";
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
       << "    out = agx_restore_hue_chroma(ins, out, u.agx_hue_mix, u.agx_chroma_gain);\n"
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
