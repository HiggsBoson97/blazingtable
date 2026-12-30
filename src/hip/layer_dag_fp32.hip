// =============================================================================
// Blazingtable — HIP (ROCm, gfx1103 / RDNA3 wave32) pure FP32 compiled layer
// DAG kernels.
//
// The 2 kernel entry points of src/metal/layer_dag_fp32.metal, one for one,
// with the same block geometry and the same IEEE FP32 math: the unlimited
// multi-instance layer evaluator (exposure, colorbalancergb, toneequal, curves,
// colorslice, skinuniformity, channelmixer, colorequal) plus the finish pass
// (colorin, pro-color tail stages, pack16/pack8/blit outputs, NaN/Inf audit).
// The Metal texture2d<float, access::write> blit target becomes a flat float4*
// buffer, and every uniform-block lock matches the host translation unit.
// =============================================================================

#include "pointwise_math.hip.h"

// ABI: layer-DAG uniform-block locks, identical to the host translation unit.
static_assert(offsetof(LayerDagUniforms, flags) == 32 && sizeof(LayerDagUniforms) == 48,
              "LayerDagUniforms size mismatch");
static_assert(offsetof(LayerGpuLayer, cm_r0) == 96 &&
              offsetof(LayerGpuLayer, cb_shadows_Y) == 272 &&
              offsetof(LayerGpuLayer, cb_sat_formula) == 400 &&
              offsetof(LayerGpuLayer, pc_curve_slope_luma) == 416 &&
              offsetof(LayerGpuLayer, mf_cx) == 512 &&
              sizeof(LayerGpuLayer) == 560,
              "LayerGpuLayer layout mismatch");
static_assert(sizeof(MaskShapeF32) == 48, "MaskShapeF32 size mismatch");
static_assert(offsetof(MaskEvalUniforms, blendif_params) == 80 &&
              offsetof(MaskEvalUniforms, blendif_boost) == 336 &&
              sizeof(MaskEvalUniforms) == 400,
              "MaskEvalUniforms layout mismatch");
static_assert(offsetof(FusedPointwiseUniforms, cam_r0) == 96 &&
              offsetof(FusedPointwiseUniforms, out_r0) == 1024 &&
              sizeof(FusedPointwiseUniforms) == 1408,
              "FusedPointwiseUniforms layout mismatch");

// =============================================================================
// Shared geometry / mask / pro-color helpers (exact Metal FP32 expressions)
// =============================================================================
static __device__ inline float2 ld_upright_to_sensor(float2 uv, uint flip_mode) {
  if (flip_mode == 3u) return float2(1.0f - uv.x, 1.0f - uv.y);
  if (flip_mode == 6u) return float2(uv.y, 1.0f - uv.x);
  if (flip_mode == 5u) return float2(1.0f - uv.y, uv.x);
  return uv;
}

static __device__ inline float ld_seg_dist(float2 p, float2 a, float2 b) {
  const float2 pa = p - a, ba = b - a;
  const float h = bt_clamp(bt_dot2(pa, ba) / bt_max(bt_dot2(ba, ba), 1e-8f), 0.0f, 1.0f);
  return bt_length2(pa - ba * h);
}

static __device__ inline float ld_trap(float val, bt_float4 p) {
  if (val < p.x || val > p.w) return 0.0f;
  const float up = (p.y > p.x + 1e-6f) ? bt_clamp((val - p.x) / (p.y - p.x), 0.0f, 1.0f) : 1.0f;
  const float dn = (p.w > p.z + 1e-6f) ? bt_clamp((p.w - val) / (p.w - p.z), 0.0f, 1.0f) : 1.0f;
  return bt_min(up, dn);
}

/// Exact Safdar 2017 JzAzBz from linear Rec.2020 (identical to the Metal helper).
static __device__ inline float3 ld_jzazbz(float3 rgb) {
  const float X = 0.6369580f * rgb.x + 0.1446169f * rgb.y + 0.1688810f * rgb.z;
  const float Y = 0.2627002f * rgb.x + 0.6779981f * rgb.y + 0.0593017f * rgb.z;
  const float Z = 0.0000000f * rgb.x + 0.0280727f * rgb.y + 1.0609851f * rgb.z;
  const float Xp = 1.15f * X - 0.15f * Z;
  const float Yp = 0.66f * Y + 0.34f * X;
  const float L = bt_max(0.0f, 0.41478972f * Xp + 0.579999f * Yp + 0.0146480f * Z);
  const float M = bt_max(0.0f, -0.2015100f * Xp + 1.120649f * Yp + 0.0531008f * Z);
  const float S = bt_max(0.0f, -0.0166008f * Xp + 0.264800f * Yp + 0.6684799f * Z);
  constexpr float c1 = 0.8359375f, c2 = 18.8515625f, c3 = 18.6875f;
  constexpr float nn = 0.1593017578125f, pp = 134.034375f;
  auto pq = [](float v) -> float {
    const float vn = bt_pow(bt_max(v * 0.01f, 0.0f), nn);
    return bt_pow((c1 + c2 * vn) / (1.0f + c3 * vn), pp);
  };
  const float Lp = pq(L), Mp = pq(M), Sp = pq(S);
  const float Iz = 0.5f * (Lp + Mp);
  const float az = 3.524000f * Lp - 4.066708f * Mp + 0.542708f * Sp;
  const float bz = 0.199076f * Lp + 1.096799f * Mp - 1.295875f * Sp;
  const float Jz = ((1.0f - 0.56f) * Iz) / bt_max(1.0f - 0.56f * Iz, 1e-6f);
  const float Cz = sqrt(az * az + bz * bz);
  float hz = atan2(bz, az) / (2.0f * 3.14159265f);
  if (hz < 0.0f) hz += 1.0f;
  return float3(Jz, Cz, hz);
}

/// Blendop v14 inline mask: drawn shapes + JzAzBz/RGB parametric blendif.
static __device__ inline float ld_inline_mask_weight(float3 rgb, float2 sen_uv,
                                                     const LayerGpuLayer* L,
                                                     MaskEvalUniforms mu,
                                                     const MaskShapeF32* shapes,
                                                     const float2* vertices,
                                                     const float* shape_aux) {
  const uint mask_mode = mu.mask_mode;
  const bool inclusive = (mu.mask_combine & 2u) != 0u;
  float combined = inclusive ? 0.0f : 1.0f;
  bool any_component = false;

  if ((mask_mode & 2u) && mu.shape_count > 0u) {
    any_component = true;
    float drawn = 0.0f;
    const MaskShapeF32* shp = shapes + L->shape_offset;
    for (uint i = 0; i < mu.shape_count; ++i) {
      const MaskShapeF32* sp = shp + i;
      const uint kind = sp->kind;
      float val = 0.0f;
      const float feather = bt_max(sp->feather, 0.002f);
      if (kind == 0u || kind == 1u) {
        const uint sbase = (L->shape_offset + i) * 8u;
        const float4* sa = reinterpret_cast<const float4*>(shape_aux + sbase);
        const float4 a0 = sa[0];
        const float4 a1 = sa[1];
        const float2 d = sen_uv - float2(sp->cx, sp->cy);
        const float2 q = float2(d.x * a0.x - d.y * a0.y, d.x * a0.z + d.y * a0.w);
        const float nd = bt_length2(q);
        val = 1.0f - bt_smoothstep(1.0f, 1.0f + a1.x, nd);
      } else if (kind == 2u) {
        const float2 d = sen_uv - float2(sp->cx, sp->cy);
        const float2 nrm = float2(-sin(sp->rotation), cos(sp->rotation));
        const float proj = bt_dot2(d, nrm);
        val = bt_smoothstep(-feather, feather, proj);
      } else if (kind == 4u && sp->pt_count >= 3u) {
        const float aspect = (mu.flip_mode == 5u || mu.flip_mode == 6u)
                                 ? (float(mu.height) / bt_max(float(mu.width), 1.0f))
                                 : (float(mu.width) / bt_max(float(mu.height), 1.0f));
        const float2 p_sc = float2(sen_uv.x * aspect, sen_uv.y);
        bool inside = false;
        float md = 1e9f;
        for (uint p = 0u; p < sp->pt_count; ++p) {
          const uint q = (p + 1u < sp->pt_count) ? (p + 1u) : 0u;
          const float2 va = vertices[sp->pt_offset + p];
          const float2 vb = vertices[sp->pt_offset + q];
          const float2 a_sc = float2(va.x * aspect, va.y);
          const float2 b_sc = float2(vb.x * aspect, vb.y);
          md = bt_min(md, ld_seg_dist(p_sc, a_sc, b_sc));
          const bool crosses_y = (a_sc.y > p_sc.y) != (b_sc.y > p_sc.y);
          if (crosses_y) {
            const float x_int = a_sc.x + (p_sc.y - a_sc.y) * (b_sc.x - a_sc.x) / (b_sc.y - a_sc.y);
            if (p_sc.x < x_int) inside = !inside;
          }
        }
        if (inside) {
          val = 1.0f;
        } else if (sp->feather <= 1e-6f) {
          val = 0.0f;
        } else {
          val = 1.0f - bt_smoothstep(0.0f, sp->feather, md);
        }
      } else if (kind == 3u && sp->pt_count >= 1u) {
        const float aspect = (mu.flip_mode == 5u || mu.flip_mode == 6u)
                                 ? (float(mu.height) / bt_max(float(mu.width), 1.0f))
                                 : (float(mu.width) / bt_max(float(mu.height), 1.0f));
        const float2 p_sc = float2(sen_uv.x * aspect, sen_uv.y);
        float md = 1e9f;
        if (sp->pt_count == 1u) {
          const float2 v0 = vertices[sp->pt_offset];
          md = bt_length2(p_sc - float2(v0.x * aspect, v0.y));
        } else {
          for (uint p = 0u; p + 1u < sp->pt_count; ++p) {
            const float2 va = vertices[sp->pt_offset + p];
            const float2 vb = vertices[sp->pt_offset + p + 1u];
            md = bt_min(md, ld_seg_dist(p_sc, float2(va.x * aspect, va.y),
                                        float2(vb.x * aspect, vb.y)));
          }
        }
        const float half_w = bt_max(sp->rx, 0.002f);
        val = 1.0f - bt_smoothstep(bt_max(half_w - feather, 0.0f), half_w + feather, md);
      } else if (kind == 4u && sp->pt_count == 2u) {
        const float md = ld_seg_dist(sen_uv, vertices[sp->pt_offset], vertices[sp->pt_offset + 1u]);
        val = 1.0f - bt_smoothstep(0.0f, feather, md);
      }
      const uint state = sp->state;
      if (state & 4u) val = 1.0f - val;
      val *= sp->opacity;
      if (i == 0u) {
        drawn = val;
      } else if (state & 16u) {
        drawn = bt_min(drawn, val);
      } else if (state & 32u) {
        drawn = bt_max(0.0f, drawn - val);
      } else if (state & 64u) {
        drawn = bt_abs(drawn - val);
      } else {
        drawn = bt_max(drawn, val);
      }
    }
    combined = inclusive ? bt_max(combined, drawn) : bt_min(combined, drawn);
  }

  if ((mask_mode & 4u) && (mu.blendif & 0x7FFFu)) {
    any_component = true;
    const float3 c = bt_max(rgb, 0.0f);
    const float gray = bt_dot(c, float3(0.2627f, 0.6780f, 0.0593f));
    const float3 jch = ld_jzazbz(c);
    float pm = inclusive ? 0.0f : 1.0f;
    for (uint cidx = 0u; cidx < 15u; ++cidx) {
      if (!(mu.blendif & (1u << cidx))) continue;
      float v = 0.0f;
      if (cidx == 0u || cidx == 4u) v = gray;
      else if (cidx == 1u || cidx == 5u) v = c.x;
      else if (cidx == 2u || cidx == 6u) v = c.y;
      else if (cidx == 3u || cidx == 7u) v = c.z;
      else if (cidx == 8u || cidx == 12u) v = jch.x;
      else if (cidx == 9u || cidx == 13u) v = jch.y;
      else if (cidx == 10u || cidx == 14u) v = jch.z;
      const float boost = exp2(mu.blendif_boost[cidx]);
      const float f = ld_trap(v / bt_max(boost, 1e-6f), mu.blendif_params[cidx]);
      pm = inclusive ? bt_max(pm, f) : bt_min(pm, f);
    }
    combined = inclusive ? bt_max(combined, pm) : bt_min(combined, pm);
  }

  if (!any_component) combined = 1.0f;
  if (mu.mask_combine & 1u) combined = 1.0f - combined;
  return bt_clamp(combined * mu.opacity, 0.0f, 1.0f);
}

/// Pro Color curves (luma / RGB / hue families) on the shared 7x256 curve LUT.
static __device__ inline float3 ld_eval_curves(float3 rgb, const LayerGpuLayer* L,
                                               const float* curve_lut, float w) {
  if (w <= 1e-6f) return rgb;
  const uint fl = L->flags;
  const bool luma_on = (fl & LAYER_FLAG_CURVES_LUMA) != 0u;
  const bool rgb_on = (fl & LAYER_FLAG_CURVES_RGB) != 0u;
  const bool hue_on = (fl & LAYER_FLAG_CURVES_HUE) != 0u;
  if (!luma_on && !rgb_on && !hue_on) return rgb;
  const float* lut = curve_lut + L->curve_lut_offset;
  float3 out = rgb;
  if (luma_on || rgb_on) {
    const float3 in_rgb = out;
    float3 c = out;
    if (luma_on) {
      const float Y = bt_max(bt_dot(c, float3(0.2627f, 0.6780f, 0.0593f)), 1e-6f);
      const float Y2 = bt_max(pc_curve_apply(lut, 0u, Y, L->pc_curve_slope_luma), 0.0f);
      c = c * (Y2 / Y);
    }
    if (rgb_on) {
      c = float3(pc_curve_apply(lut, 1u, c.x, L->pc_curve_slope_red),
                 pc_curve_apply(lut, 2u, c.y, L->pc_curve_slope_green),
                 pc_curve_apply(lut, 3u, c.z, L->pc_curve_slope_blue));
    }
    out = bt_mix(in_rgb, c, w);
  }
  if (hue_on) {
    const float3 lab = oklab_from_linear(bt_max(out, 1e-9f));
    float Lc = lab.x;
    float C = bt_length2(bt_yz(lab));
    float h = atan2(lab.z, lab.y);
    float t = h * 0.15915494309189535f;
    t = t - floor(t);
    const float dh = pc_lut_hue(lut, 4u, t) * 0.017453292519943295f;
    const float sm = pc_lut_hue(lut, 5u, t);
    const float ev = pc_lut_hue(lut, 6u, t);
    const float gate = bt_smoothstep(0.004f, 0.02f, C) * w;
    h += dh * gate;
    C *= bt_max(bt_mix(1.0f, sm, gate), 0.0f);
    Lc *= exp2(ev * gate * 0.33333334f);
    out = bt_max(linear_from_oklab(float3(bt_clamp(Lc, 0.0f, 4.0f), bt_max(C, 0.0f) * cos(h),
                                             bt_max(C, 0.0f) * sin(h))), 0.0f);
  }
  return out;
}

static __device__ inline float3 ld_eval_colorslice(float3 rgb, const LayerGpuLayer* L, float w) {
  if (w <= 1e-6f) return rgb;
  const float3 lab = oklab_from_linear(bt_max(rgb, 1e-9f));
  float Lc = lab.x;
  float C = bt_length2(bt_yz(lab));
  float h = atan2(lab.z, lab.y);
  const float dHue = bt_abs(pc_wrap_pi(h - L->pc_cs_hue_center_rad));
  const float hr = bt_max(L->pc_cs_hue_range_rad, 0.02f);
  const float fo = bt_clamp(L->pc_cs_falloff, 0.05f, 1.0f);
  const float wHue = 1.0f - bt_smoothstep(hr * (1.0f - fo), hr, dHue);
  const float wChroma = bt_smoothstep(L->pc_cs_chroma_min * 0.5f, L->pc_cs_chroma_min * 1.5f + 0.005f, C);
  const float edge = bt_clamp(0.08f * fo + 0.01f, 0.01f, 0.30f);
  const float wLuma = bt_smoothstep(L->pc_cs_luma_min - edge, L->pc_cs_luma_min + edge, Lc) *
                      (1.0f - bt_smoothstep(L->pc_cs_luma_max - edge, L->pc_cs_luma_max + edge, Lc));
  const float we = wHue * wChroma * wLuma * w;
  if (we <= 1e-6f) return rgb;
  h += L->pc_cs_hue_shift_rad * we;
  C *= bt_max(1.0f + L->pc_cs_sat_shift * we, 0.0f);
  Lc *= exp2(L->pc_cs_luma_shift * we);
  const float Cnorm = bt_clamp(C / 0.25f, 0.0f, 1.0f);
  const float dens = L->pc_cs_density * we;
  Lc *= exp(-1.6f * dens * Cnorm);
  C *= (1.0f + 0.35f * dens * Cnorm);
  Lc = bt_clamp(Lc, 0.0f, 4.0f);
  C = bt_max(C, 0.0f);
  return bt_max(linear_from_oklab(float3(Lc, C * cos(h), C * sin(h))), 0.0f);
}

static __device__ inline float3 ld_eval_skinuniformity(float3 rgb, const LayerGpuLayer* L, float w) {
  if (w <= 1e-6f) return rgb;
  const float3 lab = oklab_from_linear(bt_max(rgb, 1e-9f));
  float Lc = lab.x;
  float C = bt_length2(bt_yz(lab));
  float h = atan2(lab.z, lab.y);
  const float dh_anchor = pc_wrap_pi(L->pc_sk_anchor_hue_rad - h);
  const float dHue = bt_abs(dh_anchor);
  const float hr = bt_max(L->pc_sk_hue_range_rad, 0.02f);
  const float soft = bt_clamp(L->pc_sk_smoothness, 0.0f, 1.0f);
  const float wHue = 1.0f - bt_smoothstep(hr * (1.0f - soft), hr, dHue);
  const float wChroma = bt_smoothstep(0.004f, 0.02f, C);
  const float we = wHue * wChroma * w;
  if (we <= 1e-6f) return rgb;
  h += dh_anchor * bt_clamp(L->pc_sk_hue_unif, 0.0f, 1.0f) * we;
  C = bt_max(bt_mix(C, bt_max(L->pc_sk_anchor_chroma, 0.0f), bt_clamp(L->pc_sk_chroma_unif, 0.0f, 1.0f) * we), 0.0f);
  const float ul = bt_clamp(L->pc_sk_luma_unif, 0.0f, 1.0f) * we;
  if (ul > 1e-6f) {
    const float anchor = bt_max(L->pc_sk_anchor_luma, 1e-3f);
    const float ratio = bt_max(Lc, 1e-3f) / anchor;
    Lc = anchor * bt_pow(ratio, 1.0f - ul);
  }
  Lc = bt_clamp(Lc, 0.0f, 4.0f);
  C = bt_max(C, 0.0f);
  return bt_max(linear_from_oklab(float3(Lc, C * cos(h), C * sin(h))), 0.0f);
}

static __device__ inline const float* ld_mask_buffer(const float* m0, const float* m1,
                                                     const float* m2, const float* m3,
                                                     const float* m4, const float* m5,
                                                     const float* m6, const float* m7,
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

static __device__ inline float3 ld_apply_layers(float3 rgb, uint idx, float2 sen_uv,
                                                LayerDagUniforms h,
                                                const LayerGpuLayer* layers,
                                                const MaskEvalUniforms* masks,
                                                const MaskShapeF32* shapes,
                                                const float2* vertices,
                                                const float* curve_lut,
                                                const float* shape_aux,
                                                const float* m0, const float* m1,
                                                const float* m2, const float* m3,
                                                const float* m4, const float* m5,
                                                const float* m6, const float* m7) {
  const uint lcount = h.layer_count;
  for (uint i = 0; i < lcount; ++i) {
    const LayerGpuLayer* L = layers + i;
    const uint op = L->op;
    const uint lflags = L->flags;
    const bool masked = (lflags & LAYER_FLAG_MASKED) != 0u;
    float w = 1.0f;
    if (masked) {
      if ((lflags & LAYER_FLAG_MASK_ELLIPSE) != 0u) {
        const float2 d = sen_uv - float2(L->mf_cx, L->mf_cy);
        const float2 q = float2(d.x * L->mf_a - d.y * L->mf_b, d.x * L->mf_c + d.y * L->mf_d);
        const float nd2 = bt_dot2(q, q);
        float val = 0.0f;
        if (nd2 < L->mf_fn2) {
          val = 1.0f - bt_smoothstep(1.0f, 1.0f + L->mf_fn, sqrt(nd2));
        }
        w = bt_clamp(L->mf_affine_a + L->mf_affine_b * val, 0.0f, 1.0f);
      } else if ((lflags & LAYER_FLAG_MASK_BUFFER) != 0u) {
        const float* mb = ld_mask_buffer(m0, m1, m2, m3, m4, m5, m6, m7, L->mask_slot);
        w = bt_clamp(mb[idx], 0.0f, 1.0f);
      } else {
        w = ld_inline_mask_weight(rgb, sen_uv, L, masks[i], shapes, vertices, shape_aux);
      }
      if (w <= 1e-6f) continue;
    }
    switch (op) {
      case LAYER_OP_EXPOSURE: {
        const float ew = masked ? w : L->exp_opacity;
        rgb = pw_exposure(rgb, L->exp_black, L->exp_scale, uint(L->exp_blend), ew);
        break;
      }
      case LAYER_OP_TONEEQUAL: {
        const float lum = bt_max(bt_dot(bt_max(rgb, 0.0f), float3(0.2627f, 0.6780f, 0.0593f)), 1e-6f);
        const float ev_lum = bt_clamp(bt_log2(lum) + L->te_exposure_boost, -8.0f, 0.0f);
        rgb = pw_toneequal(rgb, ev_lum, L->te_ev, masked ? w : 1.0f);
        break;
      }
      case LAYER_OP_CHANNELMIXER: {
        const float ew = masked ? w : L->chmix_opacity;
        rgb = pw_channelmixer(rgb, bt_xyz(L->cm_r0), bt_xyz(L->cm_r1), bt_xyz(L->cm_r2),
                              L->chmix_clip > 0.5f, ew);
        break;
      }
      case LAYER_OP_COLOREQUAL: {
        const float ew = masked ? w : L->ce_opacity;
        rgb = pw_colorequal(rgb, L->ce_threshold, L->ce_smoothing, L->ce_hue_shift,
                            L->ce_sat, L->ce_hue, L->ce_bright, ew);
        break;
      }
      case LAYER_OP_COLORBALANCERGB: {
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
      case LAYER_OP_CURVES:
        rgb = ld_eval_curves(rgb, L, curve_lut, masked ? w : 1.0f);
        break;
      case LAYER_OP_COLORSLICE:
        rgb = ld_eval_colorslice(rgb, L, masked ? w : 1.0f);
        break;
      case LAYER_OP_SKINUNIFORMITY:
        rgb = ld_eval_skinuniformity(rgb, L, masked ? w : 1.0f);
        break;
      default:
        break;
    }
  }
  return rgb;
}

static __device__ inline float3 ld_colorin_rgb(float3 rgb, FusedPointwiseUniforms u,
                                               const float4* dng_hsm, const float4* dng_look,
                                               const float* dng_tc) {
  rgb = float3(bt_dot3(bt_xyz(u.cam_r0), rgb), bt_dot3(bt_xyz(u.cam_r1), rgb),
               bt_dot3(bt_xyz(u.cam_r2), rgb));
  return dng_apply_profile_colorin(rgb, dng_hsm, u.dng_hsm_dims, dng_look, u.dng_look_dims,
                                   dng_tc, u.dng_has_tc, u.dng_flare_k, u.dng_flare_s, u.dng_flare_a);
}

/// Scene-referred tail stages evaluated in the finish pass (bit-exact port).
static __device__ inline float3 ld_eval_tail(float3 rgb, uint2 gid, float2 uv,
                                             FusedPointwiseUniforms u, uint bits) {
  if ((bits & STAGE_PRIMARIES) != 0u) {
    rgb = float3(bt_dot3(bt_xyz(u.pr_r0), rgb), bt_dot3(bt_xyz(u.pr_r1), rgb),
                 bt_dot3(bt_xyz(u.pr_r2), rgb));
    rgb = bt_max(rgb + bt_xyz(u.primaries_tint) * bt_dot(rgb, float3(0.2627f, 0.6780f, 0.0593f)), 0.0f);
  }
  if ((bits & STAGE_NEGADOCTOR) != 0u) {
    const float3 d = bt_max(bt_xyz(u.neg_dmin) / bt_max(rgb, 1e-5f), 1.0f);
    const float3 dens = bt_log10(d) / bt_max(u.neg_dmax, 0.1f);
    const float3 pr = bt_pow(bt_max((dens + bt_splat3(u.neg_black)) * bt_xyz(u.neg_wb), 1e-5f),
                             bt_splat3(u.neg_gamma));
    rgb = bt_clamp(pr / (bt_splat3(1.0f) + pr), 0.0f, 1.0f);
  }
  if ((bits & STAGE_RGBLEVELS) != 0u) {
    const float3 n = bt_clamp((rgb - bt_xyz(u.lv_black)) /
                                  bt_max(bt_xyz(u.lv_white) - bt_xyz(u.lv_black), 1e-5f),
                              0.0f, 16.0f);
    rgb = bt_pow(bt_max(n, 0.0f), bt_xyz(u.lv_gamma));
  }
  if ((bits & STAGE_COLORHARMONIZER) != 0u) {
    const float3 c = bt_max(rgb, 0.0f);
    const float Y = bt_dot(c, float3(0.2627f, 0.6780f, 0.0593f));
    const float a = c.x - 0.5f * (c.y + c.z), b = 0.8660254f * (c.y - c.z);
    const float C = sqrt(a * a + b * b), H = atan2(b, a);
    const float dh = atan2(sin(u.harm_anchor_rad - H), cos(u.harm_anchor_rad - H));
    const float gate = bt_smoothstep(0.0f, bt_max(u.harm_neutral_prot, 0.02f),
                                     C / bt_max(Y + 1e-4f, 1e-4f));
    const float nH = H + dh * u.harm_pull * gate;
    const float na = C * cos(nH), nb = C * sin(nH), dg = nb * 1.1547005f;
    rgb = bt_max(float3(Y + 0.7373f * na - 0.30935f * dg,
                        Y - 0.2627f * na + 0.19065f * dg,
                        Y - 0.2627f * na - 0.80935f * dg), 0.0f);
  }
  if ((bits & STAGE_MONOCHROME) != 0u) {
    const float wr = bt_clamp(0.2627f + 0.004f * u.mono_a, 0.02f, 0.90f);
    const float wb = bt_clamp(0.0593f - 0.004f * u.mono_b, 0.02f, 0.90f);
    const float wg = bt_max(1.0f - wr - wb, 0.05f);
    rgb = bt_splat3(bt_dot(bt_max(rgb, 0.0f), float3(wr, wg, wb)));
  }
  if ((bits & STAGE_COLORCONTRAST) != 0u) {
    const float Y = bt_dot(rgb, float3(0.2627f, 0.6780f, 0.0593f));
    const float3 d = rgb - bt_splat3(Y);
    rgb = bt_max(bt_splat3(Y) + float3(d.x * u.cc_a_steep,
                                        d.y * 0.5f * (u.cc_a_steep + u.cc_b_steep),
                                        d.z * u.cc_b_steep), 0.0f);
  }
  if ((bits & STAGE_SPLITTONING) != 0u) {
    const float Y = bt_clamp(bt_dot(rgb, float3(0.2627f, 0.6780f, 0.0593f)), 0.0f, 1.0f);
    const float hi = bt_smoothstep(bt_max(u.split_balance - 0.25f, 0.0f),
                                   bt_min(u.split_balance + 0.25f, 1.0f), Y);
    const float3 tsh = cb_tint_vec(u.split_sh_s * 0.35f, u.split_sh_h * 360.0f);
    const float3 thi = cb_tint_vec(u.split_hi_s * 0.35f, u.split_hi_h * 360.0f);
    rgb = bt_max(rgb + bt_mix(tsh, thi, hi) * (0.25f * Y + 0.05f), 0.0f);
  }
  if ((bits & STAGE_GRADUATEDND) != 0u) {
    const float2 p = uv - float2(0.5f, u.gnd_offset * 0.01f);
    const float proj = bt_dot2(p, float2(sin(u.gnd_rot_rad), -cos(u.gnd_rot_rad)));
    const float span = bt_mix(0.35f, 0.02f, bt_clamp(u.gnd_hardness * 0.01f, 0.0f, 1.0f));
    const float g = bt_smoothstep(-span, span, proj);
    rgb = rgb * exp2(-u.gnd_density * g);
  }
  if ((bits & STAGE_VIGNETTE) != 0u) {
    float2 d = (uv - (bt_splat2(0.5f) + float2(u.vig_cx, u.vig_cy) * 0.5f)) * 2.0f;
    d.x *= bt_max(u.vig_ratio, 0.2f);
    const float r = bt_length2(d);
    const float s0 = bt_max(u.vig_scale * 0.01f, 0.05f);
    const float f0 = bt_max(u.vig_falloff * 0.01f, 0.05f);
    const float vf = bt_smoothstep(s0, s0 + f0, r);
    rgb = rgb * exp2(u.vig_brightness * vf);
  }
  if ((bits & STAGE_SIGMOID) != 0u) {
    rgb = pw_sigmoid(rgb, bt_xyz(u.sig_in0), bt_xyz(u.sig_in1), bt_xyz(u.sig_in2),
                     bt_xyz(u.sig_out0), bt_xyz(u.sig_out1), bt_xyz(u.sig_out2),
                     u.sig_contrast, u.sig_skew, u.sig_white, u.sig_black,
                     u.sig_hue_pres, u.sig_color_proc);
  }
  if ((bits & STAGE_AGX) != 0u) {
    rgb = pw_agx(rgb, bt_xyz(u.agx_in0), bt_xyz(u.agx_in1), bt_xyz(u.agx_in2),
                 bt_xyz(u.agx_out0), bt_xyz(u.agx_out1), bt_xyz(u.agx_out2),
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
    const float3 c = bt_max(rgb, 0.0f);
    const float3 mapped = bt_pow(c / (c + bt_splat3(0.35f)), bt_splat3(bt_max(u.spektra_contrast, 0.5f)));
    const float lu = bt_dot(mapped, float3(0.2627f, 0.6780f, 0.0593f));
    rgb = bt_max(bt_splat3(lu) + (mapped - bt_splat3(lu)) * u.spektra_sat, 0.0f);
  }
  if ((bits & STAGE_GRAIN_DITHER) != 0u) {
    rgb = pw_grain_dither(rgb, gid, u.grain_en, u.dither_en,
                          u.grain_strength, u.grain_scale, u.midtones_bias, u.dither_amp);
  }
  return rgb;
}

// =============================================================================
// 1. Compiled layer DAG: apply the ordered layer stack to every pixel.
// =============================================================================
extern "C" __global__ void layer_dag_apply_f4(const float4* src, float4* dst, LayerDagUniforms h,
                                              const LayerGpuLayer* layers,
                                              const MaskEvalUniforms* masks,
                                              const MaskShapeF32* shapes,
                                              const float2* vertices, const float* curve_lut,
                                              const float* m0, const float* m1,
                                              const float* m2, const float* m3,
                                              const float* m4, const float* m5,
                                              const float* m6, const float* m7,
                                              const float* shape_aux) {
  const uint2 gid = uint2(blockIdx.x * blockDim.x + threadIdx.x, blockIdx.y * blockDim.y + threadIdx.y);
  if (gid.x >= h.width || gid.y >= h.height) return;
  const uint idx = gid.y * h.width + gid.x;
  float3 rgb = bt_xyz(src[idx]);
  const float2 out_uv = (bt_f2_from_u2(gid) + 0.5f) / float2(float(h.width), float(h.height));
  const float2 up_uv = float2(bt_mix(h.crop_cx, h.crop_cw, out_uv.x),
                              bt_mix(h.crop_cy, h.crop_ch, out_uv.y));
  const float2 sen_uv = ld_upright_to_sensor(up_uv, h.flip_mode);
  rgb = ld_apply_layers(rgb, idx, sen_uv, h, layers, masks, shapes, vertices, curve_lut, shape_aux,
                        m0, m1, m2, m3, m4, m5, m6, m7);
  dst[idx] = bt_f4(rgb, 1.0f);
}

// =============================================================================
// 2. Compiled layer DAG finish: colorin, layer stack, pro-color tail, outputs.
//    The Metal texture2d<float, access::write> blit target becomes the flat
//    float4* out_buf with explicit out_w / out_h extents.
// =============================================================================
extern "C" __global__ void layer_dag_finish_f4(const float4* src, float4* dst, LayerDagUniforms h,
                                               const LayerGpuLayer* layers,
                                               const MaskEvalUniforms* masks,
                                               const MaskShapeF32* shapes,
                                               const float2* vertices, const float* curve_lut,
                                               const float* m0, const float* m1,
                                               const float* m2, const float* m3,
                                               const float* m4, const float* m5,
                                               const float* m6, const float* m7,
                                               FusedPointwiseUniforms u,
                                               const float4* dng_hsm, const float4* dng_look,
                                               const float* dng_tc, unsigned int* audit,
                                               const float* shape_aux, float4* out_buf,
                                               uint out_w, uint out_h) {
  const uint2 gid = uint2(blockIdx.x * blockDim.x + threadIdx.x, blockIdx.y * blockDim.y + threadIdx.y);
  if (gid.x >= h.width || gid.y >= h.height) return;
  const uint idx = gid.y * h.width + gid.x;
  const float2 uv = (bt_f2_from_u2(gid) + 0.5f) / float2(float(h.width), float(h.height));
  const float2 up_uv = float2(bt_mix(h.crop_cx, h.crop_cw, uv.x), bt_mix(h.crop_cy, h.crop_ch, uv.y));
  const float2 sen_uv = ld_upright_to_sensor(up_uv, h.flip_mode);
  float3 rgb = bt_xyz(src[idx]);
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
    if (bt_any_nan(rgb)) atomicAdd(&audit[0], 1u);
    if (bt_any_inf(rgb)) atomicAdd(&audit[1], 1u);
    const float3 o = bt_clamp(pw_colorout_oetf(rgb, bt_xyz(u.out_r0), bt_xyz(u.out_r1),
                                              bt_xyz(u.out_r2), bt_xyz(u.out_ox0),
                                              bt_xyz(u.out_ox1), bt_xyz(u.out_ox2),
                                              bt_xyz(u.out_ix0), bt_xyz(u.out_ix1),
                                              bt_xyz(u.out_ix2), u.transfer_mode), 0.0f, 1.0f);
    if (write_pack16) {
      ushort4* d = reinterpret_cast<ushort4*>(dst);
      d[idx] = ushort4(ushort(o.x * 65535.0f + 0.5f), ushort(o.y * 65535.0f + 0.5f),
                       ushort(o.z * 65535.0f + 0.5f), 65535);
    } else if (write_pack8) {
      uchar4* d = reinterpret_cast<uchar4*>(dst);
      d[idx] = uchar4(uchar(o.x * 255.0f + 0.5f), uchar(o.y * 255.0f + 0.5f),
                      uchar(o.z * 255.0f + 0.5f), 255);
    } else if (out_w > gid.x && out_h > gid.y) {
      out_buf[gid.y * out_w + gid.x] = bt_f4(o, 1.0f);
    }
  } else {
    dst[idx] = bt_f4(rgb, 1.0f);
  }
}

// =============================================================================
// Thin extern "C" host launchers. Geometry mirrors the Metal dispatch sites:
// 16x16 threadgroups over the full pass extent for both kernels.
// =============================================================================
#ifndef __HIP_DEVICE_COMPILE__

namespace {
constexpr uint32_t kBtHipTw = 16u;
constexpr uint32_t kBtHipTh = 16u;

inline dim3 bt_hip_blocks(uint32_t tw = kBtHipTw, uint32_t th = kBtHipTh) {
  return dim3(tw, th, 1u);
}

inline dim3 bt_hip_grid(uint32_t w, uint32_t h, uint32_t tw = kBtHipTw, uint32_t th = kBtHipTh) {
  return dim3((w + tw - 1u) / tw, (h + th - 1u) / th, 1u);
}
}  // namespace

#define BT_HIP_EMPTY_EXTENT(w, h) \
  do {                            \
    if ((w) == 0u || (h) == 0u) return int(hipSuccess); \
  } while (0)

extern "C" int bt_hip_launch_layer_dag_apply_f4(
    const float4* src, float4* dst, const LayerDagUniforms* h, const LayerGpuLayer* layers,
    const MaskEvalUniforms* masks, const MaskShapeF32* shapes, const float2* vertices,
    const float* curve_lut, const float* m0, const float* m1, const float* m2, const float* m3,
    const float* m4, const float* m5, const float* m6, const float* m7, const float* shape_aux,
    hipStream_t stream) {
  if (!h) return int(hipErrorInvalidValue);
  BT_HIP_EMPTY_EXTENT(h->width, h->height);
  hipLaunchKernelGGL(layer_dag_apply_f4, bt_hip_grid(h->width, h->height), bt_hip_blocks(), 0, stream,
                     src, dst, *h, layers, masks, shapes, vertices, curve_lut,
                     m0, m1, m2, m3, m4, m5, m6, m7, shape_aux);
  return int(hipGetLastError());
}

extern "C" int bt_hip_launch_layer_dag_finish_f4(
    const float4* src, float4* dst, const LayerDagUniforms* h, const LayerGpuLayer* layers,
    const MaskEvalUniforms* masks, const MaskShapeF32* shapes, const float2* vertices,
    const float* curve_lut, const float* m0, const float* m1, const float* m2, const float* m3,
    const float* m4, const float* m5, const float* m6, const float* m7,
    const FusedPointwiseUniforms* u, const float4* dng_hsm, const float4* dng_look,
    const float* dng_tc, unsigned int* audit, const float* shape_aux, float4* out_buf,
    uint32_t out_w, uint32_t out_h, hipStream_t stream) {
  if (!h || !u) return int(hipErrorInvalidValue);
  BT_HIP_EMPTY_EXTENT(h->width, h->height);
  hipLaunchKernelGGL(layer_dag_finish_f4, bt_hip_grid(h->width, h->height), bt_hip_blocks(), 0, stream,
                     src, dst, *h, layers, masks, shapes, vertices, curve_lut,
                     m0, m1, m2, m3, m4, m5, m6, m7, *u, dng_hsm, dng_look, dng_tc, audit,
                     shape_aux, out_buf, out_w, out_h);
  return int(hipGetLastError());
}

#endif  // __HIP_DEVICE_COMPILE__
