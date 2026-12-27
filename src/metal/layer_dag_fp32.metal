#include "gpu_uniforms.h"
#include "pointwise_math.h"

static inline float2 ld_upright_to_sensor(float2 uv, uint flip_mode) {
  if (flip_mode == 3u) return float2(1.0f - uv.x, 1.0f - uv.y);
  if (flip_mode == 6u) return float2(uv.y, 1.0f - uv.x);
  if (flip_mode == 5u) return float2(1.0f - uv.y, uv.x);
  return uv;
}

static inline float ld_seg_dist(float2 p, float2 a, float2 b) {
  float2 pa = p - a, ba = b - a;
  float h = clamp(dot(pa, ba) / max(dot(ba, ba), 1e-8f), 0.0f, 1.0f);
  return length(pa - ba * h);
}

static inline float ld_trap(float val, float4 p) {
  if (val < p.x || val > p.w) return 0.0f;
  float up = (p.y > p.x + 1e-6f) ? clamp((val - p.x) / (p.y - p.x), 0.0f, 1.0f) : 1.0f;
  float dn = (p.w > p.z + 1e-6f) ? clamp((p.w - val) / (p.w - p.z), 0.0f, 1.0f) : 1.0f;
  return min(up, dn);
}

static inline float3 ld_jzazbz(float3 rgb) {
  float X = 0.6369580f * rgb.r + 0.1446169f * rgb.g + 0.1688810f * rgb.b;
  float Y = 0.2627002f * rgb.r + 0.6779981f * rgb.g + 0.0593017f * rgb.b;
  float Z = 0.0000000f * rgb.r + 0.0280727f * rgb.g + 1.0609851f * rgb.b;
  float Xp = 1.15f * X - 0.15f * Z;
  float Yp = 0.66f * Y + 0.34f * X;
  float L = max(0.0f, 0.41478972f * Xp + 0.579999f * Yp + 0.0146480f * Z);
  float M = max(0.0f, -0.2015100f * Xp + 1.120649f * Yp + 0.0531008f * Z);
  float S = max(0.0f, -0.0166008f * Xp + 0.264800f * Yp + 0.6684799f * Z);
  constexpr float c1 = 0.8359375f, c2 = 18.8515625f, c3 = 18.6875f;
  constexpr float nn = 0.1593017578125f, pp = 134.034375f;
  auto pq = [](float v) -> float {
    float vn = pow(max(v * 0.01f, 0.0f), nn);
    return pow((c1 + c2 * vn) / (1.0f + c3 * vn), pp);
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

template <typename LP, typename MP>
static inline float ld_inline_mask_weight(float3 rgb, float2 sen_uv, LP L, MP mu,
                                          device const MaskShapeF32* shapes,
                                          device const float2* vertices,
                                          device const float* shape_aux) {
  const uint mask_mode = mu->mask_mode;
  const bool inclusive = (mu->mask_combine & 2u) != 0u;
  float combined = inclusive ? 0.0f : 1.0f;
  bool any_component = false;

  if ((mask_mode & 2u) && mu->shape_count > 0u) {
    any_component = true;
    float drawn = 0.0f;
    device const MaskShapeF32* shp = shapes + L->shape_offset;
    for (uint i = 0; i < mu->shape_count; ++i) {
      device const MaskShapeF32* sp = shp + i;
      const uint kind = sp->kind;
      float val = 0.0f;
      float feather = max(sp->feather, 0.002f);
      if (kind == 0u || kind == 1u) {
        const uint sbase = (L->shape_offset + i) * 8u;
        device const float4* sa = (device const float4*)(shape_aux + sbase);
        const float4 a0 = sa[0];
        const float4 a1 = sa[1];
        float2 d = sen_uv - float2(sp->cx, sp->cy);
        float2 q = float2(d.x * a0.x - d.y * a0.y, d.x * a0.z + d.y * a0.w);
        float nd = length(q);
        val = 1.0f - smoothstep(1.0f, 1.0f + a1.x, nd);
      } else if (kind == 2u) {
        float2 d = sen_uv - float2(sp->cx, sp->cy);
        float2 nrm = float2(-sin(sp->rotation), cos(sp->rotation));
        float proj = dot(d, nrm);
        val = smoothstep(-feather, feather, proj);
      } else if (kind == 4u && sp->pt_count >= 3u) {
        const float aspect = (mu->flip_mode == 5u || mu->flip_mode == 6u)
                                 ? (float(mu->height) / max(float(mu->width), 1.0f))
                                 : (float(mu->width) / max(float(mu->height), 1.0f));
        float2 p_sc = float2(sen_uv.x * aspect, sen_uv.y);
        bool inside = false;
        float md = 1e9f;
        for (uint p = 0u; p < sp->pt_count; ++p) {
          uint q = (p + 1u < sp->pt_count) ? (p + 1u) : 0u;
          float2 va = vertices[sp->pt_offset + p];
          float2 vb = vertices[sp->pt_offset + q];
          float2 a_sc = float2(va.x * aspect, va.y);
          float2 b_sc = float2(vb.x * aspect, vb.y);
          md = min(md, ld_seg_dist(p_sc, a_sc, b_sc));
          bool crosses_y = (a_sc.y > p_sc.y) != (b_sc.y > p_sc.y);
          if (crosses_y) {
            float x_int = a_sc.x + (p_sc.y - a_sc.y) * (b_sc.x - a_sc.x) / (b_sc.y - a_sc.y);
            if (p_sc.x < x_int) inside = !inside;
          }
        }
        if (inside) {
          val = 1.0f;
        } else if (sp->feather <= 1e-6f) {
          val = 0.0f;
        } else {
          val = 1.0f - smoothstep(0.0f, sp->feather, md);
        }
      } else if (kind == 3u && sp->pt_count >= 1u) {
        const float aspect = (mu->flip_mode == 5u || mu->flip_mode == 6u)
                                 ? (float(mu->height) / max(float(mu->width), 1.0f))
                                 : (float(mu->width) / max(float(mu->height), 1.0f));
        const float2 p_sc = float2(sen_uv.x * aspect, sen_uv.y);
        float md = 1e9f;
        if (sp->pt_count == 1u) {
          const float2 v0 = vertices[sp->pt_offset];
          md = length(p_sc - float2(v0.x * aspect, v0.y));
        } else {
          for (uint p = 0u; p + 1u < sp->pt_count; ++p) {
            const float2 va = vertices[sp->pt_offset + p];
            const float2 vb = vertices[sp->pt_offset + p + 1u];
            md = min(md, ld_seg_dist(p_sc, float2(va.x * aspect, va.y), float2(vb.x * aspect, vb.y)));
          }
        }
        const float half_w = max(sp->rx, 0.002f);
        val = 1.0f - smoothstep(max(half_w - feather, 0.0f), half_w + feather, md);
      } else if (kind == 4u && sp->pt_count == 2u) {
        const float md = ld_seg_dist(sen_uv, vertices[sp->pt_offset], vertices[sp->pt_offset + 1u]);
        val = 1.0f - smoothstep(0.0f, feather, md);
      }
      const uint state = sp->state;
      if (state & 4u) val = 1.0f - val;
      val *= sp->opacity;
      if (i == 0u) {
        drawn = val;
      } else if (state & 16u) {
        drawn = min(drawn, val);
      } else if (state & 32u) {
        drawn = max(0.0f, drawn - val);
      } else if (state & 64u) {
        drawn = fabs(drawn - val);
      } else {
        drawn = max(drawn, val);
      }
    }
    combined = inclusive ? max(combined, drawn) : min(combined, drawn);
  }

  if ((mask_mode & 4u) && (mu->blendif & 0x7FFFu)) {
    any_component = true;
    float3 c = max(rgb, 0.0f);
    float gray = dot(c, float3(0.2627f, 0.6780f, 0.0593f));
    float3 jch = ld_jzazbz(c);
    float pm = inclusive ? 0.0f : 1.0f;
    for (uint cidx = 0; cidx < 15u; ++cidx) {
      if (!(mu->blendif & (1u << cidx))) continue;
      float v = 0.0f;
      if (cidx == 0u || cidx == 4u) v = gray;
      else if (cidx == 1u || cidx == 5u) v = c.r;
      else if (cidx == 2u || cidx == 6u) v = c.g;
      else if (cidx == 3u || cidx == 7u) v = c.b;
      else if (cidx == 8u || cidx == 12u) v = jch.x;
      else if (cidx == 9u || cidx == 13u) v = jch.y;
      else if (cidx == 10u || cidx == 14u) v = jch.z;
      float boost = exp2(mu->blendif_boost[cidx]);
      float f = ld_trap(v / max(boost, 1e-6f), mu->blendif_params[cidx]);
      pm = inclusive ? max(pm, f) : min(pm, f);
    }
    combined = inclusive ? max(combined, pm) : min(combined, pm);
  }

  if (!any_component) combined = 1.0f;
  if (mu->mask_combine & 1u) combined = 1.0f - combined;
  return clamp(combined * mu->opacity, 0.0f, 1.0f);
}

template <typename P>
static inline float3 ld_toneequal(float3 orig, float ev_lum, P ev, float w) {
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

template <typename P>
static inline float3 ld_colorequal(float3 orig, float threshold, float smoothing_hue,
                                   float hue_shift_rad, P sat, P hue, P bright, float w) {
  float3 c = max(orig, 0.0f);
  float3 lab = oklab_from_linear(max(c, 1e-8f));
  float C = length(lab.yz);
  float H = atan2(lab.z, lab.y);
  constexpr float kNodeH[8] = {
      0.5101100f, 0.9210495f, 1.9161565f, 2.4872907f,
      3.4001002f, 4.6086865f, 5.1650161f, 5.7307210f};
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

template <typename LP>
static inline float3 ld_eval_curves(float3 rgb, LP L, device const float* curve_lut, float w) {
  if (w <= 1e-6f) return rgb;
  const uint fl = L->flags;
  const bool luma_on = (fl & LAYER_FLAG_CURVES_LUMA) != 0u;
  const bool rgb_on = (fl & LAYER_FLAG_CURVES_RGB) != 0u;
  const bool hue_on = (fl & LAYER_FLAG_CURVES_HUE) != 0u;
  if (!luma_on && !rgb_on && !hue_on) return rgb;
  device const float* lut = curve_lut + L->curve_lut_offset;
  float3 out = rgb;
  if (luma_on || rgb_on) {
    const float3 in_rgb = out;
    float3 c = out;
    if (luma_on) {
      const float Y = max(dot(c, float3(0.2627f, 0.6780f, 0.0593f)), 1e-6f);
      const float Y2 = max(pc_curve_apply(lut, 0u, Y, L->pc_curve_slope_luma), 0.0f);
      c = c * (Y2 / Y);
    }
    if (rgb_on) {
      c = float3(pc_curve_apply(lut, 1u, c.r, L->pc_curve_slope_red),
                 pc_curve_apply(lut, 2u, c.g, L->pc_curve_slope_green),
                 pc_curve_apply(lut, 3u, c.b, L->pc_curve_slope_blue));
    }
    out = mix(in_rgb, c, w);
  }
  if (hue_on) {
    float3 lab = oklab_from_linear(max(out, 1e-9f));
    float Lc = lab.x;
    float C = length(lab.yz);
    float h = atan2(lab.z, lab.y);
    float t = h * 0.15915494309189535f;
    t = t - floor(t);
    const float dh = pc_lut_hue(lut, 4u, t) * 0.017453292519943295f;
    const float sm = pc_lut_hue(lut, 5u, t);
    const float ev = pc_lut_hue(lut, 6u, t);
    const float gate = smoothstep(0.004f, 0.02f, C) * w;
    h += dh * gate;
    C *= max(mix(1.0f, sm, gate), 0.0f);
    Lc *= exp2(ev * gate * 0.33333334f);
    out = max(linear_from_oklab(float3(clamp(Lc, 0.0f, 4.0f), max(C, 0.0f) * cos(h), max(C, 0.0f) * sin(h))), 0.0f);
  }
  return out;
}

template <typename LP>
static inline float3 ld_eval_colorslice(float3 rgb, LP L, float w) {
  if (w <= 1e-6f) return rgb;
  const float3 lab = oklab_from_linear(max(rgb, 1e-9f));
  float Lc = lab.x;
  float C = length(lab.yz);
  float h = atan2(lab.z, lab.y);
  const float dHue = abs(pc_wrap_pi(h - L->pc_cs_hue_center_rad));
  const float hr = max(L->pc_cs_hue_range_rad, 0.02f);
  const float fo = clamp(L->pc_cs_falloff, 0.05f, 1.0f);
  const float wHue = 1.0f - smoothstep(hr * (1.0f - fo), hr, dHue);
  const float wChroma = smoothstep(L->pc_cs_chroma_min * 0.5f, L->pc_cs_chroma_min * 1.5f + 0.005f, C);
  const float edge = clamp(0.08f * fo + 0.01f, 0.01f, 0.30f);
  const float wLuma = smoothstep(L->pc_cs_luma_min - edge, L->pc_cs_luma_min + edge, Lc) *
                      (1.0f - smoothstep(L->pc_cs_luma_max - edge, L->pc_cs_luma_max + edge, Lc));
  const float we = wHue * wChroma * wLuma * w;
  if (we <= 1e-6f) return rgb;
  h += L->pc_cs_hue_shift_rad * we;
  C *= max(1.0f + L->pc_cs_sat_shift * we, 0.0f);
  Lc *= exp2(L->pc_cs_luma_shift * we);
  const float Cnorm = clamp(C / 0.25f, 0.0f, 1.0f);
  const float dens = L->pc_cs_density * we;
  Lc *= exp(-1.6f * dens * Cnorm);
  C *= (1.0f + 0.35f * dens * Cnorm);
  Lc = clamp(Lc, 0.0f, 4.0f);
  C = max(C, 0.0f);
  return max(linear_from_oklab(float3(Lc, C * cos(h), C * sin(h))), 0.0f);
}

template <typename LP>
static inline float3 ld_eval_skinuniformity(float3 rgb, LP L, float w) {
  if (w <= 1e-6f) return rgb;
  const float3 lab = oklab_from_linear(max(rgb, 1e-9f));
  float Lc = lab.x;
  float C = length(lab.yz);
  float h = atan2(lab.z, lab.y);
  const float dh_anchor = pc_wrap_pi(L->pc_sk_anchor_hue_rad - h);
  const float dHue = abs(dh_anchor);
  const float hr = max(L->pc_sk_hue_range_rad, 0.02f);
  const float soft = clamp(L->pc_sk_smoothness, 0.0f, 1.0f);
  const float wHue = 1.0f - smoothstep(hr * (1.0f - soft), hr, dHue);
  const float wChroma = smoothstep(0.004f, 0.02f, C);
  const float we = wHue * wChroma * w;
  if (we <= 1e-6f) return rgb;
  h += dh_anchor * clamp(L->pc_sk_hue_unif, 0.0f, 1.0f) * we;
  C = max(mix(C, max(L->pc_sk_anchor_chroma, 0.0f), clamp(L->pc_sk_chroma_unif, 0.0f, 1.0f) * we), 0.0f);
  const float ul = clamp(L->pc_sk_luma_unif, 0.0f, 1.0f) * we;
  if (ul > 1e-6f) {
    const float anchor = max(L->pc_sk_anchor_luma, 1e-3f);
    const float ratio = max(Lc, 1e-3f) / anchor;
    Lc = anchor * pow(ratio, 1.0f - ul);
  }
  Lc = clamp(Lc, 0.0f, 4.0f);
  C = max(C, 0.0f);
  return max(linear_from_oklab(float3(Lc, C * cos(h), C * sin(h))), 0.0f);
}

static inline device const float* ld_mask_buffer(device const float* m0, device const float* m1,
                                                 device const float* m2, device const float* m3,
                                                 device const float* m4, device const float* m5,
                                                 device const float* m6, device const float* m7,
                                                 uint slot) {
  if (slot == 0u) return m0;
  if (slot == 1u) return m1;
  if (slot == 2u) return m2;
  if (slot == 3u) return m3;
  if (slot == 4u) return m4;
  if (slot == 5u) return m5;
  if (slot == 6u) return m6;
  return m7;
}

static inline float3 ld_apply_layers(float3 rgb, uint idx, float2 sen_uv,
                                     constant LayerDagUniforms& h,
                                     device const LayerGpuLayer* layers,
                                     device const MaskEvalUniforms* masks,
                                     device const MaskShapeF32* shapes,
                                     device const float2* vertices,
                                     device const float* curve_lut,
                                     device const float* shape_aux,
                                     device const float* m0, device const float* m1,
                                     device const float* m2, device const float* m3,
                                     device const float* m4, device const float* m5,
                                     device const float* m6, device const float* m7) {
  const uint lcount = h.layer_count;
  for (uint i = 0; i < lcount; ++i) {
    device const LayerGpuLayer* L = layers + i;
    const uint op = L->op;
    const uint lflags = L->flags;
    const bool masked = (lflags & LAYER_FLAG_MASKED) != 0u;
    float w = 1.0f;
    if (masked) {
      if ((lflags & LAYER_FLAG_MASK_ELLIPSE) != 0u) {
        float2 d = sen_uv - float2(L->mf_cx, L->mf_cy);
        float2 q = float2(d.x * L->mf_a - d.y * L->mf_b, d.x * L->mf_c + d.y * L->mf_d);
        float nd2 = dot(q, q);
        float val = 0.0f;
        if (nd2 < L->mf_fn2) {
          val = 1.0f - smoothstep(1.0f, 1.0f + L->mf_fn, sqrt(nd2));
        }
        w = clamp(L->mf_affine_a + L->mf_affine_b * val, 0.0f, 1.0f);
      } else if ((lflags & LAYER_FLAG_MASK_BUFFER) != 0u) {
        device const float* mb = ld_mask_buffer(m0, m1, m2, m3, m4, m5, m6, m7, L->mask_slot);
        w = clamp(mb[idx], 0.0f, 1.0f);
      } else {
        w = ld_inline_mask_weight(rgb, sen_uv, L, masks + i, shapes, vertices, shape_aux);
      }
      if (w <= 1e-6f) continue;
    }
    switch (op) {
      case uint(LAYER_OP_EXPOSURE): {
        const float ew = masked ? w : L->exp_opacity;
        rgb = pw_exposure(rgb, L->exp_black, L->exp_scale, uint(L->exp_blend), ew);
        break;
      }
      case uint(LAYER_OP_TONEEQUAL): {
        const float lum = max(dot(max(rgb, 0.0f), float3(0.2627f, 0.6780f, 0.0593f)), 1e-6f);
        const float ev_lum = clamp(log2(lum) + L->te_exposure_boost, -8.0f, 0.0f);
        rgb = ld_toneequal(rgb, ev_lum, L->te_ev, masked ? w : 1.0f);
        break;
      }
      case uint(LAYER_OP_CHANNELMIXER): {
        const float ew = masked ? w : L->chmix_opacity;
        rgb = pw_channelmixer(rgb, L->cm_r0.xyz, L->cm_r1.xyz, L->cm_r2.xyz, L->chmix_clip > 0.5f, ew);
        break;
      }
      case uint(LAYER_OP_COLOREQUAL): {
        const float ew = masked ? w : L->ce_opacity;
        rgb = ld_colorequal(rgb, L->ce_threshold, L->ce_smoothing, L->ce_hue_shift,
                            L->ce_sat, L->ce_hue, L->ce_bright, ew);
        break;
      }
      case uint(LAYER_OP_COLORBALANCERGB): {
        const float ew = masked ? w : L->cb_opacity;
        rgb = pw_colorbalancergb(
            rgb,
            L->cb_shadows_Y, L->cb_shadows_C, L->cb_shadows_H, L->cb_shadows_weight,
            L->cb_midtones_Y, L->cb_midtones_C, L->cb_midtones_H, L->cb_mask_grey,
            L->cb_highlights_Y, L->cb_highlights_C, L->cb_highlights_H, L->cb_highlights_weight,
            L->cb_global_Y, L->cb_global_C, L->cb_global_H,
            L->cb_chroma_sh, L->cb_chroma_mi, L->cb_chroma_hi, L->cb_chroma_gl,
            L->cb_sat_sh, L->cb_sat_mi, L->cb_sat_hi, L->cb_sat_gl,
            L->cb_brill_sh, L->cb_brill_mi, L->cb_brill_hi, L->cb_brill_gl,
            L->cb_vibrance, L->cb_grey_fulcrum, L->cb_contrast, L->cb_hue_rad,
            L->cb_sat_formula, ew);
        break;
      }
      case uint(LAYER_OP_CURVES):
        rgb = ld_eval_curves(rgb, L, curve_lut, masked ? w : 1.0f);
        break;
      case uint(LAYER_OP_COLORSLICE):
        rgb = ld_eval_colorslice(rgb, L, masked ? w : 1.0f);
        break;
      case uint(LAYER_OP_SKINUNIFORMITY):
        rgb = ld_eval_skinuniformity(rgb, L, masked ? w : 1.0f);
        break;
      default:
        break;
    }
  }
  return rgb;
}

static inline float3 ld_colorin_rgb(float3 rgb, constant FusedPointwiseUniforms& u,
                                    device const float4* dng_hsm, device const float4* dng_look,
                                    device const float* dng_tc) {
  rgb = float3(dot(u.cam_r0.xyz, rgb), dot(u.cam_r1.xyz, rgb), dot(u.cam_r2.xyz, rgb));
  return dng_apply_profile_colorin(rgb, dng_hsm, u.dng_hsm_dims, dng_look, u.dng_look_dims,
                                   dng_tc, u.dng_has_tc, u.dng_flare_k, u.dng_flare_s, u.dng_flare_a);
}

static inline float3 ld_eval_tail(float3 rgb, uint2 gid, float2 uv, constant FusedPointwiseUniforms& u, uint bits) {
  if ((bits & STAGE_PRIMARIES) != 0u) {
    rgb = float3(dot(u.pr_r0.xyz, rgb), dot(u.pr_r1.xyz, rgb), dot(u.pr_r2.xyz, rgb));
    rgb = max(rgb + u.primaries_tint.rgb * dot(rgb, float3(0.2627f, 0.6780f, 0.0593f)), 0.0f);
  }
  if ((bits & STAGE_NEGADOCTOR) != 0u) {
    float3 d = max(u.neg_dmin.rgb / max(rgb, 1e-5f), 1.0f);
    float3 dens = log10(d) / max(u.neg_dmax, 0.1f);
    float3 pr = pow(max((dens + u.neg_black) * u.neg_wb.rgb, 1e-5f), float3(u.neg_gamma));
    rgb = clamp(pr / (1.0f + pr), 0.0f, 1.0f);
  }
  if ((bits & STAGE_RGBLEVELS) != 0u) {
    float3 n = clamp((rgb - u.lv_black.rgb) / max(u.lv_white.rgb - u.lv_black.rgb, 1e-5f), 0.0f, 16.0f);
    rgb = pow(max(n, 0.0f), u.lv_gamma.rgb);
  }
  if ((bits & STAGE_COLORHARMONIZER) != 0u) {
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
  if ((bits & STAGE_MONOCHROME) != 0u) {
    float wr = clamp(0.2627f + 0.004f * u.mono_a, 0.02f, 0.90f);
    float wb = clamp(0.0593f - 0.004f * u.mono_b, 0.02f, 0.90f);
    float wg = max(1.0f - wr - wb, 0.05f);
    rgb = float3(dot(max(rgb, 0.0f), float3(wr, wg, wb)));
  }
  if ((bits & STAGE_COLORCONTRAST) != 0u) {
    float Y = dot(rgb, float3(0.2627f, 0.6780f, 0.0593f));
    float3 d = rgb - float3(Y);
    rgb = max(float3(Y) + float3(d.r * u.cc_a_steep,
                                 d.g * 0.5f * (u.cc_a_steep + u.cc_b_steep),
                                 d.b * u.cc_b_steep), 0.0f);
  }
  if ((bits & STAGE_SPLITTONING) != 0u) {
    float Y = clamp(dot(rgb, float3(0.2627f, 0.6780f, 0.0593f)), 0.0f, 1.0f);
    float hi = smoothstep(max(u.split_balance - 0.25f, 0.0f), min(u.split_balance + 0.25f, 1.0f), Y);
    float3 tsh = cb_tint_vec(u.split_sh_s * 0.35f, u.split_sh_h * 360.0f);
    float3 thi = cb_tint_vec(u.split_hi_s * 0.35f, u.split_hi_h * 360.0f);
    rgb = max(rgb + mix(tsh, thi, hi) * (0.25f * Y + 0.05f), 0.0f);
  }
  if ((bits & STAGE_GRADUATEDND) != 0u) {
    float2 p = uv - float2(0.5f, u.gnd_offset * 0.01f);
    float proj = dot(p, float2(sin(u.gnd_rot_rad), -cos(u.gnd_rot_rad)));
    float span = mix(0.35f, 0.02f, clamp(u.gnd_hardness * 0.01f, 0.0f, 1.0f));
    float g = smoothstep(-span, span, proj);
    rgb *= exp2(-u.gnd_density * g);
  }
  if ((bits & STAGE_VIGNETTE) != 0u) {
    float2 d = (uv - (float2(0.5f) + float2(u.vig_cx, u.vig_cy) * 0.5f)) * 2.0f;
    d.x *= max(u.vig_ratio, 0.2f);
    float r = length(d);
    float s0 = max(u.vig_scale * 0.01f, 0.05f);
    float f0 = max(u.vig_falloff * 0.01f, 0.05f);
    float vf = smoothstep(s0, s0 + f0, r);
    rgb *= exp2(u.vig_brightness * vf);
  }
  if ((bits & STAGE_SIGMOID) != 0u) {
    rgb = pw_sigmoid(rgb, u.sig_in0.xyz, u.sig_in1.xyz, u.sig_in2.xyz,
                     u.sig_out0.xyz, u.sig_out1.xyz, u.sig_out2.xyz,
                     u.sig_contrast, u.sig_skew, u.sig_white, u.sig_black,
                     u.sig_hue_pres, u.sig_color_proc);
  }
  if ((bits & STAGE_AGX) != 0u) {
    rgb = pw_agx(rgb, u.agx_in0.xyz, u.agx_in1.xyz, u.agx_in2.xyz,
                 u.agx_out0.xyz, u.agx_out1.xyz, u.agx_out2.xyz,
                 u.agx_black_ev, u.agx_white_ev, u.agx_pivot_x, u.agx_pivot_y,
                 u.agx_contrast, u.agx_toe_p, u.agx_sh_p,
                 u.agx_slope, u.agx_lift, u.agx_brightness, u.agx_sat,
                 u.agx_gamma, u.agx_target_black, u.agx_target_white,
                 u.agx_hue_mix, u.agx_chroma_gain);
  }
  if ((bits & STAGE_FILMICRGB) != 0u) {
    rgb = pw_filmicrgb(rgb, u.filmic_grey, u.filmic_black_ev, u.filmic_white_ev,
                       u.filmic_contrast, u.filmic_sat, u.filmic_out_pow);
  }
  if ((bits & STAGE_SPEKTRAFILM) != 0u) {
    float3 c = max(rgb, 0.0f);
    float3 mapped = pow(c / (c + 0.35f), float3(max(u.spektra_contrast, 0.5f)));
    float lu = dot(mapped, float3(0.2627f, 0.6780f, 0.0593f));
    rgb = max(float3(lu) + (mapped - float3(lu)) * u.spektra_sat, 0.0f);
  }
  if ((bits & STAGE_GRAIN_DITHER) != 0u) {
    rgb = pw_grain_dither(rgb, gid, u.grain_en, u.dither_en,
                          u.grain_strength, u.grain_scale, u.midtones_bias, u.dither_amp);
  }
  return rgb;
}

kernel void layer_dag_apply_f4(device const float4* src [[buffer(0)]],
                               device float4* dst [[buffer(1)]],
                               constant LayerDagUniforms& h [[buffer(2)]],
                               device const LayerGpuLayer* layers [[buffer(3)]],
                               device const MaskEvalUniforms* masks [[buffer(4)]],
                               device const MaskShapeF32* shapes [[buffer(5)]],
                               device const float2* vertices [[buffer(6)]],
                               device const float* curve_lut [[buffer(7)]],
                               device const float* m0 [[buffer(8)]],
                               device const float* m1 [[buffer(9)]],
                               device const float* m2 [[buffer(10)]],
                               device const float* m3 [[buffer(11)]],
                               device const float* m4 [[buffer(12)]],
                               device const float* m5 [[buffer(13)]],
                               device const float* m6 [[buffer(14)]],
                               device const float* m7 [[buffer(15)]],
                               device const float* shape_aux [[buffer(16)]],
                               uint2 gid [[thread_position_in_grid]]) {
  if (gid.x >= h.width || gid.y >= h.height) return;
  const uint idx = gid.y * h.width + gid.x;
  float3 rgb = src[idx].rgb;
  const float2 out_uv = (float2(gid) + 0.5f) / float2(float(h.width), float(h.height));
  const float2 up_uv = float2(mix(h.crop_cx, h.crop_cw, out_uv.x), mix(h.crop_cy, h.crop_ch, out_uv.y));
  const float2 sen_uv = ld_upright_to_sensor(up_uv, h.flip_mode);
  rgb = ld_apply_layers(rgb, idx, sen_uv, h, layers, masks, shapes, vertices, curve_lut, shape_aux,
                        m0, m1, m2, m3, m4, m5, m6, m7);
  dst[idx] = float4(rgb, 1.0f);
}

kernel void layer_dag_finish_f4(device const float4* src [[buffer(0)]],
                                device float4* dst [[buffer(1)]],
                                constant LayerDagUniforms& h [[buffer(2)]],
                                device const LayerGpuLayer* layers [[buffer(3)]],
                                device const MaskEvalUniforms* masks [[buffer(4)]],
                                device const MaskShapeF32* shapes [[buffer(5)]],
                                device const float2* vertices [[buffer(6)]],
                                device const float* curve_lut [[buffer(7)]],
                                device const float* m0 [[buffer(8)]],
                                device const float* m1 [[buffer(9)]],
                                device const float* m2 [[buffer(10)]],
                                device const float* m3 [[buffer(11)]],
                                device const float* m4 [[buffer(12)]],
                                device const float* m5 [[buffer(13)]],
                                device const float* m6 [[buffer(14)]],
                                device const float* m7 [[buffer(15)]],
                                constant FusedPointwiseUniforms& u [[buffer(16)]],
                                device const float4* dng_hsm [[buffer(17)]],
                                device const float4* dng_look [[buffer(18)]],
                                device const float* dng_tc [[buffer(19)]],
                                device atomic_uint* audit [[buffer(20)]],
                                device const float* shape_aux [[buffer(21)]],
                                texture2d<float, access::write> out_tex [[texture(1)]],
                                uint2 gid [[thread_position_in_grid]]) {
  if (gid.x >= h.width || gid.y >= h.height) return;
  const uint idx = gid.y * h.width + gid.x;
  const float2 uv = (float2(gid) + 0.5f) / float2(float(h.width), float(h.height));
  const float2 up_uv = float2(mix(h.crop_cx, h.crop_cw, uv.x), mix(h.crop_cy, h.crop_ch, uv.y));
  const float2 sen_uv = ld_upright_to_sensor(up_uv, h.flip_mode);
  float3 rgb = src[idx].rgb;
  if ((h.flags & LAYER_DAG_FLAG_COLORIN) != 0u) {
    rgb = ld_colorin_rgb(rgb, u, dng_hsm, dng_look, dng_tc);
  }
  rgb = ld_apply_layers(rgb, idx, sen_uv, h, layers, masks, shapes, vertices, curve_lut, shape_aux,
                        m0, m1, m2, m3, m4, m5, m6, m7);
  if (h.tail_sbits != 0u) rgb = ld_eval_tail(rgb, gid, uv, u, h.tail_sbits);

  const bool write_pack16 = (h.flags & LAYER_DAG_FINISH_PACK16) != 0u;
  const bool write_pack8 = (h.flags & LAYER_DAG_FINISH_PACK8) != 0u;
  const bool write_blit = (h.flags & LAYER_DAG_FINISH_BLIT) != 0u;
  if (write_pack16 || write_pack8 || write_blit) {
    if (any(isnan(rgb))) atomic_fetch_add_explicit(&audit[0], 1u, memory_order_relaxed);
    if (any(isinf(rgb))) atomic_fetch_add_explicit(&audit[1], 1u, memory_order_relaxed);
    float3 o = clamp(pw_colorout_oetf(rgb, u.out_r0.xyz, u.out_r1.xyz, u.out_r2.xyz,
                                      u.out_ox0.xyz, u.out_ox1.xyz, u.out_ox2.xyz,
                                      u.out_ix0.xyz, u.out_ix1.xyz, u.out_ix2.xyz, u.transfer_mode),
                     0.0f, 1.0f);
    if (write_pack16) {
      device ushort4* d = (device ushort4*)dst;
      d[idx] = ushort4(ushort(o.r * 65535.0f + 0.5f), ushort(o.g * 65535.0f + 0.5f),
                       ushort(o.b * 65535.0f + 0.5f), 65535);
    } else if (write_pack8) {
      device uchar4* d = (device uchar4*)dst;
      d[idx] = uchar4(uchar(o.r * 255.0f + 0.5f), uchar(o.g * 255.0f + 0.5f),
                      uchar(o.b * 255.0f + 0.5f), 255);
    } else if (out_tex.get_width() > gid.x && out_tex.get_height() > gid.y) {
      out_tex.write(float4(o, 1.0f), gid);
    }
  } else {
    dst[idx] = float4(rgb, 1.0f);
  }
}
