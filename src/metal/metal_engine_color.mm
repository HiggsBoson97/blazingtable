#import "metal/metal_engine_internal.h"

namespace bt {
using namespace me;
void MetalEngine::update_active_color_matrix(const PipeState& state) {
  std::memcpy(cam_to_rec2020_active_, raw_.info.cam_to_rec2020, sizeof(cam_to_rec2020_active_));
  const DngColorProfile& prof = raw_.info.dng;
  float active_w1 = prof.frame_weight1;
  if (!raw_.info.is_rgb_input && prof.valid && prof.has_dual && state.temperature.override_wb) {
    float neutral[3];
    bool ok = true;
    for (int i = 0; i < 3; ++i) {
      const float gain = state.temperature.mul[i];
      if (!(gain > 1e-6f) || !std::isfinite(gain)) { ok = false; break; }
      neutral[i] = 1.0f / gain;
    }
    if (ok) {
      float m[9];
      if (dng_camera_to_rec2020(prof, neutral, m)) std::memcpy(cam_to_rec2020_active_, m, sizeof(m));
      float cct = 0.0f, tint = 0.0f, w1 = 0.0f;
      if (dng_frame_solve(prof, neutral, cct, tint, w1)) active_w1 = w1;
    }
  }

  if (dng_lut_generation_ != raw_generation_) {
    dng_has_hsm_ = dng_has_look_ = dng_has_tc_ = false;
    buf_dng_hsm_f4_ = buf_dng_look_f4_ = buf_dng_tc_f32_ = nil;
    cached_dng_hsm_weight_ = -1.0f;
    if (!raw_.info.is_rgb_input && prof.valid) {
      if (prof.has_look_table) {
        std::vector<float> look_rgba;
        if (dng_bake_look_table_f4(prof, look_rgba)) {
          buf_dng_look_f4_ = [device_ newBufferWithBytes:look_rgba.data()
                                                  length:look_rgba.size() * sizeof(float)
                                                 options:MTLResourceStorageModeShared];
          dng_has_look_ = (buf_dng_look_f4_ != nil);
        }
      }
      if (prof.has_tone_curve) {
        float tc_lut[257];
        if (dng_bake_tone_curve_lut(prof, tc_lut)) {
          buf_dng_tc_f32_ = [device_ newBufferWithBytes:tc_lut
                                                 length:sizeof(tc_lut)
                                                options:MTLResourceStorageModeShared];
          dng_has_tc_ = (buf_dng_tc_f32_ != nil);
        }
      }
    }
    dng_lut_generation_ = raw_generation_;
  }

  if (!raw_.info.is_rgb_input && prof.valid && prof.has_hue_sat_map &&
      (!dng_has_hsm_ || std::fabs(cached_dng_hsm_weight_ - active_w1) > 1e-5f)) {
    std::vector<float> hsm_rgba;
    if (dng_bake_hue_sat_map_f4(prof, active_w1, hsm_rgba)) {
      const size_t bytes = hsm_rgba.size() * sizeof(float);
      ensure_buf_opts(device_, buf_dng_hsm_f4_, bytes, MTLResourceStorageModeShared);
      if (buf_dng_hsm_f4_) {
        std::memcpy(buf_dng_hsm_f4_.contents, hsm_rgba.data(), bytes);
        dng_has_hsm_ = true;
        cached_dng_hsm_weight_ = active_w1;
      }
    } else {
      dng_has_hsm_ = false;
      buf_dng_hsm_f4_ = nil;
      cached_dng_hsm_weight_ = -1.0f;
    }
  }
}

void MetalEngine::fill_colorin_stage(FusedPointwiseUniforms& u) const {
  set_mat3_rows(u.cam_r0, u.cam_r1, u.cam_r2, cam_to_rec2020_active_);
  const DngColorProfile& prof = raw_.info.dng;
  u.dng_hsm_dims = (dng_has_hsm_ && prof.has_hue_sat_map)
      ? simd_uint4{prof.hsm_dims[0], prof.hsm_dims[1], prof.hsm_dims[2], prof.hsm_encoding}
      : simd_uint4{0, 0, 0, 0};
  u.dng_look_dims = (dng_has_look_ && prof.has_look_table)
      ? simd_uint4{prof.look_dims[0], prof.look_dims[1], prof.look_dims[2], prof.look_encoding}
      : simd_uint4{0, 0, 0, 0};
  u.dng_has_tc = dng_has_tc_ ? 1u : 0u;
  const bool apply_flare = !raw_.info.is_rgb_input && !dng_has_tc_ &&
                           !(prof.valid && prof.has_default_black_render && prof.default_black_render == 1);
  u.dng_flare_k = apply_flare ? 0.016f : 0.0f;
  u.dng_flare_a = apply_flare ? 0.004f : 0.0f;
  u.dng_flare_s = apply_flare ? ((0.18f + 0.016f) / (0.18f + 0.004f)) : 1.0f;
}

void MetalEngine::fill_exposure_stage(const ExposureParams& ep, bool has_mask, FusedPointwiseUniforms& u) const {
  u.exp_black = ep.black;
  u.exp_scale = std::exp2(ep.ev);
  u.exp_blend_mode = ep.mask.has_blend ? ep.mask.blend.blend_mode : 24u;
  u.exp_opacity = ep.mask.has_blend ? std::clamp(ep.mask.blend.opacity / 100.0f, 0.0f, 1.0f) : 1.0f;
  if (has_mask) u.mask_flags |= 1u; else u.mask_flags &= ~1u;
}

void MetalEngine::fill_toneequal_stage(const ToneEqualParams& te, FusedPointwiseUniforms& u) const {
  std::memcpy(u.te_ev, te.ev, sizeof(u.te_ev));
  u.te_exposure_boost = te.exposure_boost;
}

void MetalEngine::fill_channelmixer_stage(const ChannelMixerRGBParams& cm, FusedPointwiseUniforms& u) const {
  if (!matrix_memo_.chmix_valid || matrix_memo_.chmix_adapt != cm.adaptation ||
      matrix_memo_.chmix_xy[0] != cm.x || matrix_memo_.chmix_xy[1] != cm.y ||
      std::memcmp(matrix_memo_.chmix_in, cm.matrix, sizeof(cm.matrix)) != 0) {
    compute_channelmixerrgb_matrix(cm, matrix_memo_.chmix_out);
    std::memcpy(matrix_memo_.chmix_in, cm.matrix, sizeof(cm.matrix));
    matrix_memo_.chmix_adapt = cm.adaptation;
    matrix_memo_.chmix_xy[0] = cm.x; matrix_memo_.chmix_xy[1] = cm.y;
    matrix_memo_.chmix_valid = true;
  }
  set_mat3_rows(u.cm_r0, u.cm_r1, u.cm_r2, matrix_memo_.chmix_out);
  u.chmix_clip = cm.clip ? 1.0f : 0.0f;
  u.chmix_opacity = cm.mask.has_blend ? std::clamp(cm.mask.blend.opacity / 100.0f, 0.0f, 1.0f) : 1.0f;
}

void MetalEngine::fill_colorequal_stage(const ColorEqualParams& ce, FusedPointwiseUniforms& u) const {
  constexpr float kDeg = 3.14159265f / 180.0f;
  u.ce_threshold = ce.threshold;
  u.ce_smoothing = ce.smoothing_hue;
  u.ce_hue_shift = ce.hue_shift * kDeg;
  u.ce_opacity = ce.mask.has_blend ? std::clamp(ce.mask.blend.opacity / 100.0f, 0.0f, 1.0f) : 1.0f;
  for (int i = 0; i < 8; ++i) {
    u.ce_sat[i] = ce.sat[i];
    u.ce_hue[i] = ce.hue[i] * kDeg;
    u.ce_bright[i] = ce.bright[i];
  }
}

void MetalEngine::fill_colorbalancergb_stage(const ColorBalanceRGBParams& cb, bool has_mask, FusedPointwiseUniforms& u) const {
  u.cb_shadows_Y = cb.shadows_Y; u.cb_shadows_C = cb.shadows_C; u.cb_shadows_H = cb.shadows_H; u.cb_shadows_weight = cb.shadows_weight;
  u.cb_midtones_Y = cb.midtones_Y; u.cb_midtones_C = cb.midtones_C; u.cb_midtones_H = cb.midtones_H; u.cb_mask_grey = cb.mask_grey_fulcrum;
  u.cb_highlights_Y = cb.highlights_Y; u.cb_highlights_C = cb.highlights_C; u.cb_highlights_H = cb.highlights_H; u.cb_highlights_weight = cb.highlights_weight;
  u.cb_global_Y = cb.global_Y; u.cb_global_C = cb.global_C; u.cb_global_H = cb.global_H;
  u.cb_opacity = cb.mask.has_blend ? std::clamp(cb.mask.blend.opacity / 100.0f, 0.0f, 1.0f) : 1.0f;
  u.cb_blend_mode = cb.mask.has_blend ? cb.mask.blend.blend_mode : 24u;
  u.cb_chroma_sh = cb.chroma_shadows; u.cb_chroma_mi = cb.chroma_midtones; u.cb_chroma_hi = cb.chroma_highlights; u.cb_chroma_gl = cb.chroma_global;
  u.cb_sat_sh = cb.saturation_shadows; u.cb_sat_mi = cb.saturation_midtones; u.cb_sat_hi = cb.saturation_highlights; u.cb_sat_gl = cb.saturation_global;
  u.cb_brill_sh = cb.brilliance_shadows; u.cb_brill_mi = cb.brilliance_midtones; u.cb_brill_hi = cb.brilliance_highlights; u.cb_brill_gl = cb.brilliance_global;
  u.cb_vibrance = cb.vibrance; u.cb_grey_fulcrum = cb.grey_fulcrum; u.cb_contrast = cb.contrast;
  u.cb_hue_rad = cb.hue_angle * 3.14159265f / 180.0f;
  u.cb_sat_formula = (cb.saturation_formula != 0) ? 1u : 0u;
  if (has_mask) u.mask_flags |= 2u; else u.mask_flags &= ~2u;
}


uint32_t MetalEngine::fill_creative_tail_stages(const PipeState& state, bool allow_tonemappers, FusedPointwiseUniforms& u) const {
  constexpr float kDeg = 3.14159265f / 180.0f;
  uint32_t sb = 0u;
  if (state.primaries.enabled) {
    sb |= STAGE_PRIMARIES;
    float pm[9];
    build_inset_matrix(-state.primaries.red_purity * 0.5f,
                       -state.primaries.green_purity * 0.5f,
                       -state.primaries.blue_purity * 0.5f, pm);
    set_mat3_rows(u.pr_r0, u.pr_r1, u.pr_r2, pm);
    float th = state.primaries.achromatic_tint_hue * kDeg;
    float tp = state.primaries.achromatic_tint_purity * 0.25f;
    u.primaries_tint = simd_float4{
        tp * std::cos(th),
        tp * (-0.5f * std::cos(th) + 0.866f * std::sin(th)),
        tp * (-0.5f * std::cos(th) - 0.866f * std::sin(th)), 0.0f};
  }
  if (state.negadoctor.enabled) {
    sb |= STAGE_NEGADOCTOR;
    u.neg_dmax = state.negadoctor.dmax; u.neg_black = state.negadoctor.black; u.neg_gamma = state.negadoctor.gamma;
    u.neg_dmin = simd_float4{state.negadoctor.dmin[0], state.negadoctor.dmin[1], state.negadoctor.dmin[2], state.negadoctor.dmin[3]};
    u.neg_wb = simd_float4{state.negadoctor.wb_high[0], state.negadoctor.wb_high[1], state.negadoctor.wb_high[2], state.negadoctor.wb_high[3]};
  }
  if (state.rgblevels.enabled) {
    sb |= STAGE_RGBLEVELS;
    float lb[4]{}, lg[4]{}, lw[4]{};
    for (int c = 0; c < 3; ++c) {
      lb[c] = state.rgblevels.levels[c][0];
      lg[c] = std::log(0.5f) / std::log(std::clamp(state.rgblevels.levels[c][1], 0.05f, 0.95f));
      lw[c] = std::max(state.rgblevels.levels[c][2], lb[c] + 1e-4f);
    }
    u.lv_black = simd_float4{lb[0], lb[1], lb[2], 0.0f};
    u.lv_gamma = simd_float4{lg[0], lg[1], lg[2], 0.0f};
    u.lv_white = simd_float4{lw[0], lw[1], lw[2], 1.0f};
  }
  if (state.colorharmonizer.enabled) {
    sb |= STAGE_COLORHARMONIZER;
    u.harm_anchor_rad = state.colorharmonizer.anchor_hue * kDeg;
    u.harm_pull = state.colorharmonizer.pull_strength;
    u.harm_neutral_prot = state.colorharmonizer.neutral_protection;
  }
  if (state.monochrome.enabled) {
    sb |= STAGE_MONOCHROME;
    u.mono_a = state.monochrome.a; u.mono_b = state.monochrome.b; u.mono_highlights = state.monochrome.highlights;
  }
  if (state.colorcontrast.enabled) {
    sb |= STAGE_COLORCONTRAST;
    u.cc_a_steep = state.colorcontrast.a_steepness; u.cc_b_steep = state.colorcontrast.b_steepness;
  }
  if (state.splittoning.enabled) {
    sb |= STAGE_SPLITTONING;
    u.split_sh_h = state.splittoning.shadow_hue; u.split_sh_s = state.splittoning.shadow_saturation;
    u.split_hi_h = state.splittoning.highlight_hue; u.split_hi_s = state.splittoning.highlight_saturation;
    u.split_balance = state.splittoning.balance;
  }
  if (state.graduatednd.enabled) {
    sb |= STAGE_GRADUATEDND;
    u.gnd_density = state.graduatednd.density; u.gnd_hardness = state.graduatednd.hardness;
    u.gnd_rot_rad = state.graduatednd.rotation * kDeg; u.gnd_offset = state.graduatednd.offset;
  }
  if (state.vignette.enabled) {
    sb |= STAGE_VIGNETTE;
    u.vig_scale = state.vignette.scale; u.vig_falloff = state.vignette.falloff_scale;
    u.vig_brightness = state.vignette.brightness; u.vig_sat = state.vignette.saturation;
    u.vig_cx = state.vignette.cx; u.vig_cy = state.vignette.cy; u.vig_ratio = state.vignette.ratio;
  }
  if (allow_tonemappers) {
    if (state.sigmoid.enabled) {
      sb |= STAGE_SIGMOID;
      u.sig_color_proc = uint32_t(state.sigmoid.color_processing);
      u.sig_contrast = state.sigmoid.middle_grey_contrast; u.sig_skew = state.sigmoid.contrast_skewness;
      u.sig_white = std::max(state.sigmoid.display_white_target * 0.01f, 0.2f);
      u.sig_black = std::max(state.sigmoid.display_black_target * 0.01f, 0.0f);
      u.sig_hue_pres = std::clamp(state.sigmoid.hue_preservation * 0.01f, 0.0f, 1.0f);
      const float sk[3] = {state.sigmoid.red_inset, state.sigmoid.green_inset, state.sigmoid.blue_inset};
      if (!matrix_memo_.sig_valid || std::memcmp(matrix_memo_.sig_key, sk, sizeof(sk)) != 0) {
        build_inset_matrix(sk[0], sk[1], sk[2], matrix_memo_.sig_inset);
        if (!mat3_inv(matrix_memo_.sig_inset, matrix_memo_.sig_outset))
          std::memcpy(matrix_memo_.sig_outset, kIdentity3, sizeof(matrix_memo_.sig_outset));
        std::memcpy(matrix_memo_.sig_key, sk, sizeof(sk));
        matrix_memo_.sig_valid = true;
      }
      set_mat3_rows(u.sig_in0, u.sig_in1, u.sig_in2, matrix_memo_.sig_inset);
      set_mat3_rows(u.sig_out0, u.sig_out1, u.sig_out2, matrix_memo_.sig_outset);
    }
    if (state.agx.enabled) {
      sb |= STAGE_AGX;
      u.agx_lift = state.agx.look_lift; u.agx_slope = state.agx.look_slope;
      u.agx_brightness = state.agx.look_brightness; u.agx_sat = state.agx.look_saturation;
      u.agx_black_ev = state.agx.range_black_relative_ev; u.agx_white_ev = state.agx.range_white_relative_ev;
      u.agx_pivot_x = state.agx.curve_pivot_x; u.agx_pivot_y = state.agx.curve_pivot_y_linear_output;
      u.agx_contrast = state.agx.curve_contrast_around_pivot; u.agx_toe_p = state.agx.curve_toe_power;
      u.agx_sh_p = state.agx.curve_shoulder_power; u.agx_gamma = state.agx.curve_gamma;
      u.agx_target_black = state.agx.curve_target_display_black_ratio; u.agx_target_white = state.agx.curve_target_display_white_ratio;
      u.agx_hue_mix = std::clamp(state.agx.look_original_hue_mix_ratio, 0.0f, 1.0f);
      u.agx_chroma_gain = std::max(state.agx.look_chroma_gain_limit, 0.0f);
      const float ak[14] = {
          state.agx.red_inset, state.agx.green_inset, state.agx.blue_inset,
          state.agx.red_outset, state.agx.green_outset, state.agx.blue_outset,
          state.agx.red_rotation, state.agx.green_rotation, state.agx.blue_rotation,
          state.agx.red_unrotation, state.agx.green_unrotation, state.agx.blue_unrotation,
          state.agx.master_outset_ratio, state.agx.master_unrotation_ratio};
      if (!matrix_memo_.agx_valid ||
          matrix_memo_.agx_disable_primaries != state.agx.disable_primaries_adjustments ||
          matrix_memo_.agx_base_primaries != state.agx.base_primaries ||
          std::memcmp(matrix_memo_.agx_key, ak, sizeof(ak)) != 0) {
        build_agx_matrices(state.agx, matrix_memo_.agx_inset, matrix_memo_.agx_outset);
        matrix_memo_.agx_disable_primaries = state.agx.disable_primaries_adjustments;
        matrix_memo_.agx_base_primaries = state.agx.base_primaries;
        std::memcpy(matrix_memo_.agx_key, ak, sizeof(ak));
        matrix_memo_.agx_valid = true;
      }
      set_mat3_rows(u.agx_in0, u.agx_in1, u.agx_in2, matrix_memo_.agx_inset);
      set_mat3_rows(u.agx_out0, u.agx_out1, u.agx_out2, matrix_memo_.agx_outset);
    }
    if (state.filmicrgb.enabled) {
      sb |= STAGE_FILMICRGB;
      u.filmic_grey = state.filmicrgb.grey_source; u.filmic_black_ev = state.filmicrgb.black_ev;
      u.filmic_white_ev = state.filmicrgb.white_ev; u.filmic_contrast = state.filmicrgb.contrast;
      u.filmic_sat = state.filmicrgb.saturation; u.filmic_out_pow = state.filmicrgb.output_power;
    }
    if (state.spektrafilm.enabled) {
      sb |= STAGE_SPEKTRAFILM;
      u.spektra_contrast = state.spektrafilm.contrast; u.spektra_sat = state.spektrafilm.saturation;
    }
  }
  return sb;
}

void MetalEngine::fill_grain_dither_stage(const PipeState& state, bool pack_16bit, FusedPointwiseUniforms& u) const {
  u.grain_en = state.grain.enabled ? 1u : 0u;
  u.dither_en = state.dither.enabled ? 1u : 0u;
  u.grain_strength = state.grain.strength * 0.01f;
  u.grain_scale = state.grain.scale;
  u.midtones_bias = state.grain.midtones_bias;
  u.dither_amp = pack_16bit ? (1.0f / 65535.0f) : (1.0f / 255.0f);
}

void MetalEngine::resolve_colorout_mats(const PipeState& state,
                                        bool allow_hdr_pq,
                                        OutputColorSpace& ocs,
                                        const float*& omat,
                                        uint32_t& transfer_mode) const {
  ocs = state.colorout.color_space;
  if (state.colorout.display_p3 && ocs == OutputColorSpace::SRGB) ocs = OutputColorSpace::DisplayP3;
  omat = kRec2020ToSrgb;
  transfer_mode = (allow_hdr_pq && state.colorout.hdr_pq) ? 5u
                : (state.colorout.edr_linear ? (allow_hdr_pq ? 4u : 3u) : 0u);
  if (allow_hdr_pq && state.colorout.hdr_pq) {
    omat = kIdentity3;
  } else if (ocs == OutputColorSpace::DisplayP3) {
    omat = kRec2020ToDisplayP3;
  } else if (ocs == OutputColorSpace::AdobeRGB) {
    omat = kRec2020ToAdobeRGB;
    if (!state.colorout.edr_linear) transfer_mode = 1u;
  } else if (ocs == OutputColorSpace::Rec2020) {
    omat = kIdentity3;
  }
  const int32_t ocs_key = (allow_hdr_pq && state.colorout.hdr_pq) ? int32_t(OutputColorSpace::Rec2020) : int32_t(ocs);
  if (!matrix_memo_.colorout_valid || matrix_memo_.colorout_key != ocs_key) {
    compute_gamut_xyz_mats(omat, matrix_memo_.colorout_ox, matrix_memo_.colorout_ix);
    matrix_memo_.colorout_key = ocs_key;
    matrix_memo_.colorout_valid = true;
  }
}

void MetalEngine::fill_colorout_stage(const PipeState& state, FusedPointwiseUniforms& u) const {
  OutputColorSpace ocs{};
  const float* omat = nullptr;
  resolve_colorout_mats(state, false, ocs, omat, u.transfer_mode);
  set_mat3_rows(u.out_r0, u.out_r1, u.out_r2, omat);
  set_mat3_rows(u.out_ox0, u.out_ox1, u.out_ox2, matrix_memo_.colorout_ox);
  set_mat3_rows(u.out_ix0, u.out_ix1, u.out_ix2, matrix_memo_.colorout_ix);
}

// HW: P18 Track A — Non-destructive retouch (spot heal / clone / PatchMatch remove)
//
// WHY: Runs in scene-linear FP32 on the post-geometry working buffer, before the
// WHY: spatial cache swap. "sensor"-space spots are mapped to upright working pixels
// WHY: on the host through the active EXIF flip and crop, so a dust spot authored on
// WHY: the sensor plane lands on the same physical sensor site for EXIF 1/3/6/8 and
// WHY: any cropped view.

bool MetalEngine::upload_pro_color_lut(const PipeState& state) {
  uint64_t h = 14695981039346656037ULL;
  h = fnv_mix(h, state.curves.luma, sizeof(state.curves.luma));
  h = fnv_mix(h, state.curves.red, sizeof(state.curves.red));
  h = fnv_mix(h, state.curves.green, sizeof(state.curves.green));
  h = fnv_mix(h, state.curves.blue, sizeof(state.curves.blue));
  h = fnv_mix(h, state.curves.hue_vs_hue, sizeof(state.curves.hue_vs_hue));
  h = fnv_mix(h, state.curves.hue_vs_sat, sizeof(state.curves.hue_vs_sat));
  h = fnv_mix(h, state.curves.hue_vs_luma, sizeof(state.curves.hue_vs_luma));
  if (pro_color_lut_cache_.matches(h, raw_generation_) && buf_pro_color_lut_f32_ != nil) return true;
  SplineLutTable table;
  bake_pro_color_lut(state.curves, table);
  buf_pro_color_lut_f32_ = [device_ newBufferWithBytes:table.data
                                                length:sizeof(table.data)
                                               options:MTLResourceStorageModeShared];
  if (buf_pro_color_lut_f32_ == nil) return false;
  pro_color_lut_cache_.store(h, raw_generation_);
  return true;
}

bool MetalEngine::prep_pro_color_stages(RenderCtx& ctx, const PipeState& state,
                                        id<MTLBuffer> img_buf, FusedPointwiseUniforms& u,
                                        uint32_t& sbits) {
  constexpr float kDeg = 3.14159265f / 180.0f;
  const size_t npix = size_t(ctx.work_w) * ctx.work_h;
  const ColorSliceParams& csl = state.colorslice;
  const SkinUniformityParams& sku = state.skinuniformity;
  // WHY: Every sub-curve family is its own stage bit, so an untouched curve compiles
  // WHY: out entirely (an all-default curves op is bit-identical to disabled).
  const bool luma_on = state.curves.enabled && !curves_luma_identity(state.curves);
  const bool rgb_on = state.curves.enabled && !curves_rgb_identity(state.curves);
  const bool hue_on = state.curves.enabled && !curves_hue_default(state.curves);
  const bool slice_on = csl.enabled && (csl.hue_shift != 0.0f || csl.sat_shift != 0.0f ||
                                        csl.luma_shift != 0.0f || csl.density != 0.0f);
  const bool skin_on = sku.enabled && (sku.hue_uniformity != 0.0f || sku.chroma_uniformity != 0.0f ||
                                       sku.luma_uniformity != 0.0f);
  if (!(luma_on || rgb_on || hue_on || slice_on || skin_on)) return true;

  if (!upload_pro_color_lut(state)) {
    ctx.err = "Failed to allocate Pro Color spline LUT buffer";
    return false;
  }
  pc_bind_lut_ = buf_pro_color_lut_f32_;
  if (luma_on) sbits |= STAGE_CURVES_LUMA;
  if (rgb_on) sbits |= STAGE_CURVES_RGB;
  if (hue_on) sbits |= STAGE_CURVES_HUE;
  if (slice_on) sbits |= STAGE_COLORSLICE;
  if (skin_on) sbits |= STAGE_SKINUNIFORMITY;

  auto prep_mask = [&](const ModuleMask& m, const char* op_name, id<MTLBuffer> __strong& slot,
                       uint32_t mask_bit, id<MTLBuffer> __strong& bind_slot) -> bool {
    if (!mask_has_active(m)) return true;
    ensure_buf_opts(device_, slot, npix * sizeof(float), MTLResourceStorageModeShared);
    if (slot == nil) {
      ctx.err = std::string("Failed to allocate ") + op_name + " mask buffer";
      return false;
    }
    bool needs = false;
    if (!encode_module_mask(ctx, state, img_buf, m, op_name, 0, slot, needs)) return false;
    if (needs) {
      bind_slot = slot;
      u.mask_flags |= mask_bit;
    }
    return true;
  };
  if (!prep_mask(state.curves.mask, "curves", buf_mask_curves_f32_, PC_MASK_CURVES, pc_bind_mask_curves_)) return false;
  if (!prep_mask(state.colorslice.mask, "colorslice", buf_mask_slice_f32_, PC_MASK_SLICE, pc_bind_mask_slice_)) return false;
  if (!prep_mask(state.skinuniformity.mask, "skinuniformity", buf_mask_skin_f32_, PC_MASK_SKIN, pc_bind_mask_skin_)) return false;

  u.pc_curve_slope_luma = monotone_cubic_end_slope(state.curves.luma);
  u.pc_curve_slope_red = monotone_cubic_end_slope(state.curves.red);
  u.pc_curve_slope_green = monotone_cubic_end_slope(state.curves.green);
  u.pc_curve_slope_blue = monotone_cubic_end_slope(state.curves.blue);
  u.pc_cs_hue_center_rad = csl.hue_center * kDeg;
  u.pc_cs_hue_range_rad = std::clamp(csl.hue_range, 5.0f, 180.0f) * kDeg;
  u.pc_cs_chroma_min = std::clamp(csl.chroma_min, 0.0f, 4.0f);
  u.pc_cs_luma_min = std::clamp(csl.luma_min, 0.0f, 1.0f);
  u.pc_cs_luma_max = std::max(std::clamp(csl.luma_max, 0.0f, 1.0f), u.pc_cs_luma_min + 0.02f);
  u.pc_cs_falloff = std::clamp(csl.falloff, 0.05f, 1.0f);
  u.pc_cs_hue_shift_rad = csl.hue_shift * kDeg;
  u.pc_cs_sat_shift = csl.sat_shift;
  u.pc_cs_luma_shift = csl.luma_shift;
  u.pc_cs_density = csl.density;
  u.pc_sk_anchor_hue_rad = sku.anchor_hue * kDeg;
  u.pc_sk_anchor_chroma = std::max(sku.anchor_chroma, 0.0f);
  u.pc_sk_anchor_luma = std::max(sku.anchor_luma, 0.0f);
  u.pc_sk_hue_range_rad = std::clamp(sku.hue_range, 5.0f, 90.0f) * kDeg;
  u.pc_sk_hue_unif = std::clamp(sku.hue_uniformity, 0.0f, 1.0f);
  u.pc_sk_chroma_unif = std::clamp(sku.chroma_uniformity, 0.0f, 1.0f);
  u.pc_sk_luma_unif = std::clamp(sku.luma_uniformity, 0.0f, 1.0f);
  u.pc_sk_smoothness = std::clamp(sku.smoothness, 0.05f, 1.0f);
  return true;
}

// WHY: Emulsion scatter tint shared by the fused halation stage and the unfused
// WHY: quarter-res extract: halation_hue spans deep crimson (-30 deg) to amber
// WHY: (+45 deg), always luma-normalized R > G > B.
static simd_float4 halation_scatter_tint(float halation_hue) {
  const float t = std::clamp((halation_hue + 30.0f) / 75.0f, 0.0f, 1.0f);
  const float tr = 1.0f;
  const float tg = 0.08f + (0.50f - 0.08f) * t;
  const float tb = 0.035f + (0.12f - 0.035f) * t;
  const float tl = std::max(0.2627f * tr + 0.6780f * tg + 0.0593f * tb, 1e-4f);
  return simd_float4{tr / tl, tg / tl, tb / tl, 0.0f};
}

void MetalEngine::fill_halation_stage(const PipeState& state, bool has_mask,
                                      FusedPointwiseUniforms& u) const {
  const HalationParams& hp = state.halation;
  const float hs = std::max(hp.halation_strength, 0.0f);
  const float bs = std::max(hp.bloom_strength, 0.0f);
  u.pc_hal_tint = halation_scatter_tint(hp.halation_hue);
  u.pc_hal_strength = hs;
  u.pc_bloom_strength = bs;
  u.pc_hal_threshold = hp.threshold;
  u.pc_hal_q_w = hal_q_w_;
  u.pc_hal_q_h = hal_q_h_;
  u.pc_hal_has_mask = has_mask ? 1u : 0u;
  if (has_mask) u.mask_flags |= PC_MASK_HAL;
}

bool MetalEngine::encode_halation_pyramids(RenderCtx& ctx, const PipeState& state,
                                           id<MTLBuffer> img_buf) {
  const HalationParams& hp = state.halation;
  const float hs = std::max(hp.halation_strength, 0.0f);
  const float bs = std::max(hp.bloom_strength, 0.0f);
  if (hs <= 1e-6f && bs <= 1e-6f) return true;
  const float scale = float(std::max(ctx.work_w, ctx.work_h)) / 2400.0f;
  const float hal_px = std::clamp(hp.halation_radius, 1.0f, 64.0f) * scale;
  const float bloom_px = std::clamp(hp.bloom_radius, 1.0f, 96.0f) * scale;
  // WHY: A quarter-res texel is 4 working pixels; the sigma floor keeps the smallest
  // WHY: radii a real (band-free) blur instead of a texel copy.
  const float hal_sigma = std::max(hal_px * 0.25f, 0.30f);
  const float bloom_sigma = std::max(bloom_px * 0.25f, 0.30f);

  if (!ctx.fusion_allowed) {
    // WHY: Unfused verification path: the fused segment could not write the extract
    // WHY: as a side output, so fill the quarter-res pyramids here (same math, 4x4
    // WHY: box average, then blur).
    HalationUniforms hu{};
    hu.width = ctx.work_w;
    hu.height = ctx.work_h;
    hu.q_w = hal_q_w_;
    hu.q_h = hal_q_h_;
    const simd_float4 tint = halation_scatter_tint(hp.halation_hue);
    hu.hal_tint_r = tint.x;
    hu.hal_tint_g = tint.y;
    hu.hal_tint_b = tint.z;
    hu.threshold = hp.threshold;
    hu.hal_strength = hs;
    hu.hal_sigma = hal_sigma;
    hu.bloom_strength = bs;
    hu.bloom_sigma = bloom_sigma;
    bind_dispatch(ctx.enc, pso_hal_extract_q4_f4_, hal_q_w_, hal_q_h_, ctx, {img_buf, buf_hal_q4_a_, buf_hal_q4_b_}, &hu, sizeof(hu));
  }
  const HalationBlurUniforms hbs{hal_q_w_, hal_q_h_, hal_sigma, 0u};
  bind_dispatch(ctx.enc, pso_hal_blur_h_f4_, hal_q_w_, hal_q_h_, ctx, {buf_hal_q4_a_, buf_hal_q4_c_}, &hbs, sizeof(hbs));
  bind_dispatch(ctx.enc, pso_hal_blur_v_f4_, hal_q_w_, hal_q_h_, ctx, {buf_hal_q4_c_, buf_hal_q4_a_}, &hbs, sizeof(hbs));
  const HalationBlurUniforms bbs{hal_q_w_, hal_q_h_, bloom_sigma, 0u};
  bind_dispatch(ctx.enc, pso_hal_blur_h_f4_, hal_q_w_, hal_q_h_, ctx, {buf_hal_q4_b_, buf_hal_q4_d_}, &bbs, sizeof(bbs));
  bind_dispatch(ctx.enc, pso_hal_blur_v_f4_, hal_q_w_, hal_q_h_, ctx, {buf_hal_q4_d_, buf_hal_q4_b_}, &bbs, sizeof(bbs));
  return true;
}

}  // namespace bt
