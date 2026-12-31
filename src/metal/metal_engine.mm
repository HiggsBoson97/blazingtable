#import "metal/metal_engine_internal.h"

namespace bt {
using namespace me;

namespace {
// WHY: P21 Wave 2 — one drawable render at a time owns the shared FP32 scratch buffers; the
// WHY: gate is acquired before encoding and released by whoever finishes the frame (sync wait,
// WHY: on_done handler or the interactive completion handler), so every return path frees it.
struct DrawableGateGuard {
  dispatch_semaphore_t sem = nil;
  bool held = false;
  explicit DrawableGateGuard(dispatch_semaphore_t s) : sem(s) {
    if (sem) {
      dispatch_semaphore_wait(sem, DISPATCH_TIME_FOREVER);
      held = true;
    }
  }
  void release() {
    if (!held) return;
    held = false;
    dispatch_semaphore_signal(sem);
  }
  /// WHY: P21 Wave 2 — a committed completion handler signals the gate once the GPU frame ends,
  /// WHY: so the guard must drop its claim without signalling a second time.
  void disarm() { held = false; }
  ~DrawableGateGuard() { release(); }
};

  // WHY: P21 Wave 3 — a failed Metal command buffer may carry a nil NSError or a nil
  // WHY: localizedDescription; std::string(nullptr) aborts, so every error text funnels
  // WHY: through this non-null fallback.
  const char* metal_error_text(NSError* err) {
    static const char* const kUnknown = "unknown Metal error";
    if (err == nil) return kUnknown;
    NSString* desc = err.localizedDescription;
    if (desc == nil) return kUnknown;
    const char* text = desc.UTF8String;
    return text != nullptr ? text : kUnknown;
  }
}  // namespace

void* MetalEngine::scope_texture(int32_t kind) const {
id<MTLTexture> t = nil;
if (kind == 0) t = tex_scope_vs_;
else if (kind == 1) t = tex_scope_wf_;
else if (kind == 2) t = tex_scope_pd_;
if (!t) return nullptr;
return (__bridge void*)t;
}

bool MetalEngine::scope_metrics(ScopeMetrics& out) const {
out = ScopeMetrics{};
if (!buf_scope_metrics_ || !buf_scopes_hist_) return false;
if (!scopes_rendered_) return false;
const uint32_t* mp = static_cast<const uint32_t*>(buf_scope_metrics_.contents);
const uint32_t samples = mp[0];
if (samples == 0u) return false;
out.vectorscope_skin_line_pct = 100.0f * float(mp[1]) / float(samples);
out.vectorscope_mean_hue_deg = float(mp[2]) / (10.0f * float(samples));
out.vectorscope_mean_chroma = float(mp[3]) / (1000.0f * float(samples));
uint32_t oog = mp[8], total = mp[9];
if (total == 0u) { oog = mp[4]; total = mp[5]; }
out.gamut_out_of_gamut_pixels = oog;
out.gamut_total_pixels = total;
out.gamut_out_of_gamut_pct = total ? (100.0f * float(oog) / float(total)) : 0.0f;
out.luma_min = float(mp[6]) / 65535.0f;
out.luma_max = float(mp[7]) / 65535.0f;
if (out.luma_min > out.luma_max) std::swap(out.luma_min, out.luma_max);
const uint32_t* hist = static_cast<const uint32_t*>(buf_scopes_hist_.contents);
uint64_t tot = 0;
for (int i = 768; i < 1024; ++i) tot += hist[i];
if (tot > 0) {
  uint64_t acc = 0;
  for (int i = 768; i < 1024; ++i) {
    acc += hist[i];
    if (acc * 2u >= tot) {
      out.luma_p50 = float(i - 768) / 255.0f;
      break;
    }
  }
}
out.valid = true;
return true;
}


bool MetalEngine::execute(const PipeState& state, uint32_t viewport_w, uint32_t viewport_h,
                          bool pack_16bit, id<MTLTexture> drawable_tex, id<MTLBuffer> custom_out_buf,
                          void (^on_done)(const PipeStats&), PipeStats& stats, std::string& err,
                          bool wait_for_completion) {
  const double t_wall0 = now_ms();
  if (!drawable_gate_) drawable_gate_ = dispatch_semaphore_create(1);
  DrawableGateGuard gate_guard(drawable_gate_);
  RenderCtx ctx(stats, err);
  mask_pool_.cursor = 0;
  batch_pool_cursor_ = 0;
  // WHY: P18 Track B/C: every per-render binding is re-established by this frame, so
  // WHY: clear them up front — a stage that ends up compiled out can never read a
  // WHY: buffer (or report scopes) left over from a previous render.
  pc_bind_lut_ = nil;
  pc_bind_mask_curves_ = nil;
  pc_bind_mask_slice_ = nil;
  pc_bind_mask_skin_ = nil;
  pc_bind_hal_q4_ = nil;
  pc_bind_bloom_q4_ = nil;
  pc_bind_mask_hal_ = nil;
  scopes_rendered_ = false;
  scopes_hist_valid_ = false;
  auto abort_render = [&](const std::string& msg) { invalidate_cache_state(); err = msg; return false; };

  // WHY: P21 Wave 2 — the gate wait above means any earlier interactive frame has completed,
  // WHY: so its cache commit (or failure) is applied here before this render reads the caches.
  if (async_drawable_slot_) {
    PipeStats drained{};
    std::string drain_err;
    const bool drain_ok = apply_async_drawable_slot(&drained, drain_err);
    async_drawable_slot_.reset();
    if (!drain_ok) return abort_render(drain_err);
  }

  if (!has_raw()) return abort_render("No image loaded");
  if (!ensure_rasters(state, err)) return abort_render(err);
  if (!ensure_lut3d(state.lut3d, err)) return abort_render(err);

  const uint32_t rp_l = (!raw_.info.is_rgb_input && state.rawprepare.enabled) ? uint32_t(std::max(0, state.rawprepare.crop_left)) : 0u;
  const uint32_t rp_t = (!raw_.info.is_rgb_input && state.rawprepare.enabled) ? uint32_t(std::max(0, state.rawprepare.crop_top)) : 0u;
  const uint32_t rp_r = (!raw_.info.is_rgb_input && state.rawprepare.enabled) ? uint32_t(std::max(0, state.rawprepare.crop_right)) : 0u;
  const uint32_t rp_b = (!raw_.info.is_rgb_input && state.rawprepare.enabled) ? uint32_t(std::max(0, state.rawprepare.crop_bottom)) : 0u;
  const uint32_t full_w = (raw_.info.width > rp_l + rp_r) ? (raw_.info.width - rp_l - rp_r) : raw_.info.width;
  const uint32_t full_h = (raw_.info.height > rp_t + rp_b) ? (raw_.info.height - rp_t - rp_b) : raw_.info.height;
  const uint32_t flip_mode = resolve_effective_flip(state.flip, raw_.info);
  const bool swapped_axes = (flip_mode == 5u || flip_mode == 6u);
  const uint32_t up_w = swapped_axes ? full_h : full_w, up_h = swapped_axes ? full_w : full_h;
  const float crop_w_frac = state.crop.enabled ? std::clamp(state.crop.cw - state.crop.cx, 0.01f, 1.0f) : 1.0f;
  const float crop_h_frac = state.crop.enabled ? std::clamp(state.crop.ch - state.crop.cy, 0.01f, 1.0f) : 1.0f;
  const uint32_t cropped_w = std::max(1u, uint32_t(std::lround(double(up_w) * crop_w_frac)));
  const uint32_t cropped_h = std::max(1u, uint32_t(std::lround(double(up_h) * crop_h_frac)));

  uint32_t work_w = cropped_w, work_h = cropped_h;
  if (viewport_w > 0 || viewport_h > 0) {
    const double sx = (viewport_w > 0) ? (double(viewport_w) / double(cropped_w)) : 1e9;
    const double sy = (viewport_h > 0) ? (double(viewport_h) / double(cropped_h)) : 1e9;
    double s = std::min(sx, sy);
    if (!state.upscale) s = std::min(s, 1.0);
    work_w = std::max(1u, uint32_t(std::lround(double(cropped_w) * s)));
    work_h = std::max(1u, uint32_t(std::lround(double(cropped_h) * s)));
  }

  ensure_buffers(full_w, full_h, work_w, work_h);
  cur_w_ = work_w; cur_h_ = work_h;
  auto* audit_ptr = static_cast<uint32_t*>(buf_audit_.contents);
  audit_ptr[0] = 0; audit_ptr[1] = 0;

  stats = PipeStats{};
  stats.out_width = work_w; stats.out_height = work_h;
  stats.fp32_pipeline = true; stats.used_fusion = state.enable_fusion;
  update_active_color_matrix(state);

  const uint32_t fcu_aa_mode =
      (state.ane.upscale.enabled &&
       (double(cropped_w) > double(work_w) * 1.25 || double(cropped_h) > double(work_h) * 1.25)) ? 1u : 0u;

  uint64_t sh = fnv_pack(
      14695981039346656037ULL, raw_generation_, full_w, full_h, work_w, work_h, flip_mode, fcu_aa_mode,
      state.crop.enabled, state.crop.cx, state.crop.cy, state.crop.cw, state.crop.ch,
      state.temperature.enabled, state.temperature.override_wb, state.temperature.mul,
      state.highlights.enabled, state.highlights.mode, state.highlights.blendL, state.highlights.blendC,
      state.highlights.strength, state.highlights.clip,
      state.rawprepare.enabled, state.rawprepare.override_levels,
      state.rawprepare.crop_left, state.rawprepare.crop_top, state.rawprepare.crop_right, state.rawprepare.crop_bottom,
      state.rawprepare.black, state.rawprepare.white,
      state.hotpixels.enabled, state.hotpixels.strength, state.hotpixels.threshold,
      state.rawdenoise.enabled, state.rawdenoise.threshold,
      state.ane.raw_denoise.enabled, state.ane.raw_denoise.strength, state.ane.raw_denoise.blend,
      state.denoiseprofile.enabled, state.denoiseprofile.strength,
      state.cacorrect.enabled, state.cacorrectrgb.enabled, state.cacorrectrgb.guide_channel,
      state.cacorrectrgb.radius, state.cacorrectrgb.strength,
      state.ashift.enabled, state.ashift.rotation, state.ashift.lensshift_v, state.ashift.lensshift_h, state.ashift.shear,
      state.scalepixels.enabled, state.scalepixels.pixel_aspect_ratio,
      state.lens.enabled, state.lens.auto_lens, state.lens.k1, state.lens.k2, state.lens.tca_r, state.lens.tca_b,
      state.lens.vignette_corr, state.lens.lens_sharpness,
      state.hazeremoval.enabled, state.hazeremoval.strength, state.hazeremoval.distance,
      state.diffuse.enabled, state.diffuse.iterations, state.diffuse.radius, state.diffuse.sharpness,
      state.diffuse.speed, state.diffuse.anisotropy, hash_mask(state.diffuse.mask, work_w, work_h, flip_mode, state.crop),
      state.contrastntexture.enabled, state.contrastntexture.gain_coarse, state.contrastntexture.gain_medium,
      state.contrastntexture.gain_fine,
      state.bilat.enabled, state.bilat.mode, state.bilat.detail, state.bilat.midtone, state.bilat.sigma_r, state.bilat.sigma_s,
      state.nlmeans.enabled, state.nlmeans.strength,
      state.blurs.enabled, state.blurs.type, state.blurs.radius, state.blurs.angle,
      state.sharpen.enabled, state.sharpen.radius, state.sharpen.amount, state.sharpen.threshold,
      state.highpass.enabled, state.highpass.contrast, state.highpass.sharpness,
      state.lowpass.enabled, state.lowpass.radius, state.lowpass.contrast, state.lowpass.brightness,
      state.soften.enabled, state.soften.amount,
      state.censorize.enabled, state.censorize.pixelate, hash_mask(state.censorize.mask, work_w, work_h, flip_mode, state.crop));
  // WHY: P18 Track A — retouch state joins the spatial cache hash.
  sh = fnv_pack(sh, state.retouch.enabled, state.retouch.patchmatch_iters,
               hash_retouch(state.retouch, work_w, work_h, flip_mode, state.crop),
               hash_mask(state.retouch.mask, work_w, work_h, flip_mode, state.crop));

  ctx.full_w = full_w; ctx.full_h = full_h; ctx.work_w = work_w; ctx.work_h = work_h;
  ctx.rp_l = rp_l; ctx.rp_t = rp_t; ctx.flip_mode = flip_mode; ctx.fcu_aa_mode = fcu_aa_mode;
  ctx.sh = sh; ctx.fusion_allowed = state.enable_fusion;

  const ExposureParams& exp0 = state.exposure_instances.empty() ? state.exposure : state.exposure_instances.front();
  const ColorBalanceRGBParams& cb0 = state.colorbalancergb_instances.empty() ? state.colorbalancergb : state.colorbalancergb_instances.front();
  bool any_inst_ai_mask = exp0.mask.ai.enabled || cb0.mask.ai.enabled ||
                          state.diffuse.mask.ai.enabled || state.toneequal.mask.ai.enabled ||
                          state.channelmixerrgb.mask.ai.enabled || state.colorequal.mask.ai.enabled ||
                          state.lut3d.mask.ai.enabled;
  for (const auto& ep : state.exposure_instances) if (ep.mask.ai.enabled) any_inst_ai_mask = true;
  for (const auto& cb_p : state.colorbalancergb_instances) if (cb_p.mask.ai.enabled) any_inst_ai_mask = true;
  for (const auto& te : state.toneequal_instances) if (te.mask.ai.enabled) any_inst_ai_mask = true;
  const bool has_ai_ops = state.ane.mask.enabled || state.ane.ai_subject_mask ||
                          state.ane.rgb_denoise.enabled || state.ane.upscale.enabled || any_inst_ai_mask;
  // WHY: P33-1 — the scene-linear HDR readbacks need the graded plane itself, so they must not
  // WHY: ride a fused pass; every drawable is also routed down the tail path (below), which is
  // WHY: why the fused-scope test asks THIS scalar and not has_hdr_or_edr.
  const bool scene_linear_hdr = state.colorout.hdr_gainmap || state.colorout.hdr_pq ||
                                state.colorout.edr_linear;
  const bool has_hdr_or_edr = scene_linear_hdr || state.colorout.clipping_zebras || drawable_tex != nil;
    // WHY: P18 Track C — an active ICC soft proof runs its own colorout pass (3D LUT +
    // WHY: gamut warning), so an export must take the tail path, not the fused pack stage.
    const bool soft_proof_path = state.soft_proof.enabled;

  @autoreleasepool {
    ctx.cb = [queue_ commandBuffer];
    ctx.enc = [ctx.cb computeCommandEncoder];

    const bool spatial_miss = !spatial_cache_.matches(sh, raw_generation_);
    uint32_t spatial_span = 0u;
    // WHY: P30-1 — an AI mask frame needs a 1280 px preview on the host before CoreML can run.
    // WHY: Building it right after the sensor stage lets the demosaic land in the same submit,
    // WHY: and the base colour chain below is then encoded into its own command buffer that the
    // WHY: mask path submits before the blocking ANE call, so the GPU works during the inference.
    const bool ai_mask_frame = spatial_miss && ai_preview_sensor_frame() != nil &&
                               (state.ane.mask.enabled || (state.ane.enabled && state.ane.ai_subject_mask) ||
                                any_inst_ai_mask);
    if (ai_mask_frame) {
      if (!encode_spatial_stages(ctx, state, 1u)) {
        if (ctx.enc) [ctx.enc endEncoding];
        return abort_render(err);
      }
      AShiftLensUniforms pre_geo{};
      bool pre_need = false, pre_ident = false;
      build_ashift_lens_uniforms(state, raw_, work_w, work_h, pre_geo, pre_need, pre_ident);
      uint32_t pre_pw = 0, pre_ph = 0;
      id<MTLBuffer> pre_bgra = nil;
      uint64_t pre_key = 0;
      if (!prepare_ai_mask_preview(ctx, ai_preview_sensor_frame(), state.crop, &pre_geo,
                                   pre_need && !pre_ident, pre_pw, pre_ph, pre_bgra, pre_key)) {
        if (ctx.enc) [ctx.enc endEncoding];
        return abort_render(err);
      }
      spatial_span = 2u;
    }
    if (spatial_miss && !encode_spatial_stages(ctx, state, spatial_span)) {
      if (ctx.enc) [ctx.enc endEncoding];
      return abort_render(err);
    }

    id<MTLBuffer> cur = buf_spatial_cache_f4_, nxt = buf_ping_f4_;
    auto advance_io = [&]() { cur = nxt; nxt = (cur == buf_ping_f4_) ? buf_pong_f4_ : buf_ping_f4_; };
    uint64_t content_hash = sh;
    uint32_t seg_sbits = 0u, seg_mbits = 0u;
    FusedPointwiseUniforms seg_u{};
    seg_u.width = work_w; seg_u.height = work_h;
    id<MTLBuffer> seg_exp_mask = buf_dummy_f32_, seg_cb_mask = buf_dummy_f32_;

    auto flush_segment = [&](uint32_t out_mode_bit = 0u, id<MTLBuffer> custom_pack_out = nil,
                             bool fused_scopes = false) -> bool {
      if (seg_sbits == 0u && out_mode_bit == 0u && !fused_scopes) return true;
      if (out_mode_bit != 0u) { seg_sbits |= out_mode_bit; fill_colorout_stage(state, seg_u); }
      // WHY: P33-1 — the pass that owns the graded frame also merges the threadgroup 1024-bin
      // WHY: scope histogram (fc_pack_scopes), so the live scopes cost no second plane read.
      // WHY: The bins are the mode-0 OETF of the graded pixel, so this segment needs the
      // WHY: colorout matrices even when it does not pack (grade-only drawable frames).
      if (fused_scopes) {
        seg_sbits |= STAGE_FUSED_SCOPES;
        if (out_mode_bit == 0u) fill_colorout_stage(state, seg_u);
        // WHY: encode_pointwise_segment's bind table ends at index 15 and the encoder keeps
        // WHY: its compute bindings across dispatches, so index 16 is bound here once for the
        // WHY: fused scope-histogram buffer the P33-1 kernels merge their bins into.
        [ctx.enc setBuffer:buf_scopes_hist_ offset:0 atIndex:16];
      }
      seg_u.flags = seg_sbits; seg_u.mask_flags = seg_mbits;
      if (!encode_pointwise_segment(ctx, seg_sbits, seg_mbits, seg_u, cur, nxt, custom_pack_out, nil,
                                    seg_exp_mask, seg_cb_mask, true)) return false;
      seg_sbits = seg_mbits = 0u;
      seg_u = FusedPointwiseUniforms{}; seg_u.width = work_w; seg_u.height = work_h;
      seg_exp_mask = seg_cb_mask = buf_dummy_f32_;
      return true;
    };

    if (!raw_.info.is_rgb_input) {
      seg_sbits |= STAGE_COLORIN;
      fill_colorin_stage(seg_u);
      content_hash = fnv_pack(content_hash, STAGE_COLORIN, dng_has_hsm_, cached_dng_hsm_weight_, dng_has_look_, dng_has_tc_);
      content_hash = fnv_mix(content_hash, cam_to_rec2020_active_, sizeof(cam_to_rec2020_active_));
    }

    if (state.ane.mask.enabled || (state.ane.enabled && state.ane.ai_subject_mask)) {
      if (!flush_segment()) { [ctx.enc endEncoding]; return abort_render(err); }
      AiMaskSpec top_spec = state.ane.mask;
      if (!top_spec.enabled) { top_spec.enabled = true; top_spec.mode = "subject"; }
      AShiftLensUniforms s_geo{}; bool s_need = false, s_ident = false;
      build_ashift_lens_uniforms(state, raw_, work_w, work_h, s_geo, s_need, s_ident);
      if (!compute_ai_mask_into_buf(ctx, cur, top_spec, state.ane.ai_mask_strength, false,
                                    state.crop, &s_geo, s_need && !s_ident)) {
        [ctx.enc endEncoding]; return abort_render(err);
      }
      if (state.ane.ai_subject_mask && std::fabs(state.ane.ai_mask_exposure_boost) > 1e-4f) {
        ExposureInstUniforms eu{work_w, work_h, 1u, 24u, 0.0f, std::exp2(state.ane.ai_mask_exposure_boost),
                                state.ane.ai_mask_strength, 0.0f};
        bind_dispatch(ctx.enc, pso_exposure_f4_, work_w, work_h, ctx,
                      {cur, nxt, buf_mask_f32_}, &eu, sizeof(eu));
        advance_io();
        content_hash = fnv_pack(content_hash, state.ane.ai_mask_exposure_boost, state.ane.ai_mask_strength);
      }
    }

    const bool has_layers = !state.layers.empty();
    bool layered_single_pass = false;
    if (has_layers) {
      const bool hal_on = state.halation.enabled &&
                          (state.halation.halation_strength > 1e-6f || state.halation.bloom_strength > 1e-6f);
      bool any_lut3d = false, any_complex_mask = false;
      int enabled_layers = 0;
      for (const auto& l : state.layers) {
        if (!l.enabled) continue;
        ++enabled_layers;
        if (l.op == "lut3d") any_lut3d = true;
        if (layer_dag_mask_active(l.mask)) {
          const ModuleMask& lm = l.mask;
          const bool inline_ok = !lm.ai.enabled && (lm.blend.mask_mode & 8u) == 0u &&
                                 !(lm.blend.feathering_radius > 0.0f) && !(lm.blend.blur_radius > 0.0f);
          if (!inline_ok || layer_dag_mask_needs_pixels(lm) || lm.parametric.enabled) any_complex_mask = true;
        }
      }
      const bool rgb_denoise_on = state.ane.rgb_denoise.enabled &&
                                  std::clamp(state.ane.rgb_denoise.strength, 0.0f, 1.0f) > 1e-6f;
      const bool tail_pending_only = (seg_sbits == 0u) || (seg_sbits == uint32_t(STAGE_COLORIN));
      layered_single_pass = state.enable_fusion && enabled_layers > 0 && enabled_layers <= 16 && tail_pending_only &&
                            !any_lut3d && !any_complex_mask && !hal_on && !rgb_denoise_on &&
                            !has_hdr_or_edr && !soft_proof_path && !state.borders.enabled &&
                            !state.enlargecanvas.enabled && !state.ane.upscale.enabled &&
                            drawable_tex == nil && !state.export_masks;
      // SAFETY: layered_single_pass selects exactly one of encode_layer_dag_finish (finish)
      // SAFETY: or encode_layer_dag (multi-pass), so they never share a command buffer.
      if (layered_single_pass) {
        const uint32_t pending_sbits = seg_sbits;
        uint32_t tail_bits = fill_creative_tail_stages(state, !(state.colorout.hdr_pq || state.colorout.edr_linear), seg_u);
        if (state.grain.enabled || state.dither.enabled) {
          tail_bits |= STAGE_GRAIN_DITHER;
          fill_grain_dither_stage(state, pack_16bit, seg_u);
        }
        fill_colorout_stage(state, seg_u);
        seg_u.flags = pending_sbits | tail_bits;
        seg_u.mask_flags = seg_mbits;
        id<MTLBuffer> target_out = custom_out_buf ? custom_out_buf : buf_out_pack_;
        if (custom_out_buf) {
          const size_t need = size_t(work_w) * work_h * (pack_16bit ? 8u : 4u);
          if (custom_out_buf.length < need) {
            [ctx.enc endEncoding];
            return abort_render("Custom output buffer too small for export: need " + std::to_string(need) +
                                " bytes, have " + std::to_string(custom_out_buf.length));
          }
        }
        content_hash = fnv_one(content_hash, layer_dag_content_hash(state.layers));
        if (!encode_layer_dag_finish(ctx, state, seg_u, pending_sbits | tail_bits, pack_16bit, target_out, cur)) {
          [ctx.enc endEncoding]; return abort_render(err);
        }
        seg_sbits = 0u;
        seg_mbits = 0u;
        seg_u = FusedPointwiseUniforms{};
        seg_u.width = work_w; seg_u.height = work_h;
        seg_exp_mask = seg_cb_mask = buf_dummy_f32_;
      } else {
        if (!flush_segment()) { [ctx.enc endEncoding]; return abort_render(err); }
        content_hash = fnv_one(content_hash, layer_dag_content_hash(state.layers));
        if (!encode_layer_dag(ctx, state, cur, nxt, content_hash)) {
          [ctx.enc endEncoding]; return abort_render(err);
        }
      }
    }

    // WHY: ToneEqualizer census (feeds the exposure-stack reduction and single-pass eligibility below)
    std::vector<ToneEqualParams> te_list = state.toneequal_instances;
    if (te_list.empty() && state.toneequal.enabled) te_list.push_back(state.toneequal);
    size_t enabled_te_count = 0;
    const ToneEqualParams* te_first_enabled = nullptr;
    for (const auto& te : te_list) {
      if (!te.enabled) continue;
      ++enabled_te_count;
      if (te_first_enabled == nullptr) te_first_enabled = &te;
    }
    const bool te_prefusible = enabled_te_count == 1 && te_first_enabled != nullptr &&
                               !mask_has_active(te_first_enabled->mask) &&
                               !(te_first_enabled->mask.has_blend && te_first_enabled->mask.blend.opacity < 99.99f);

    // HW: Multi-Instance Exposure
    std::vector<ExposureParams> exp_list = state.exposure_instances;
    if (exp_list.empty() && state.exposure.enabled) exp_list.push_back(state.exposure);
    size_t exp_enabled_count = 0;
    for (const auto& ep : exp_list) if (ep.enabled && !has_layers) ++exp_enabled_count;
    // WHY: an unmasked full-opacity normal-blend exposure chain folds exactly into one
    // WHY: affine exposure, so a multi-instance stack keeps the single-pass segment with
    // WHY: ToneEqualizer prefusion intact. Without a prefusable ToneEqualizer the exact
    // WHY: register-resident batch below evaluates every instance (0 LSB parity).
    const ExposureFold exp_fold = fold_exposure_stack(exp_list, state.export_masks);
    const bool exp_fold_active =
        exp_fold.foldable && exp_enabled_count >= 2u && !has_layers && te_prefusible &&
        (state.colorbalancergb_instances.size() <= 1) && (state.toneequal_instances.size() <= 1) &&
        !has_ai_ops && !has_hdr_or_edr &&
        !(state.borders.enabled || state.enlargecanvas.enabled || state.lut3d.enabled || state.export_masks) &&
        !((state.toneequal.enabled && state.toneequal.mask.enabled) ||
          (state.channelmixerrgb.enabled && state.channelmixerrgb.mask.enabled) ||
          (state.colorequal.enabled && state.colorequal.mask.enabled));
    size_t exp_idx = 0;
    for (size_t ei = 0; ei < exp_list.size();) {
      const ExposureParams& ep = exp_list[ei];
      if (!ep.enabled || has_layers) { ++ei; continue; }
      if (exp_fold_active) {
        if ((seg_sbits & STAGE_EXPOSURE) != 0u && !flush_segment()) { [ctx.enc endEncoding]; return abort_render(err); }
        seg_sbits |= STAGE_EXPOSURE;
        fill_exposure_stage(exp_fold.eff, false, seg_u);
        seg_mbits = seg_u.mask_flags;
        for (const auto& oi : exp_list) {
          if (!oi.enabled) continue;
          content_hash = fnv_pack(content_hash, oi.black, oi.ev,
                                  oi.mask.has_blend ? oi.mask.blend.blend_mode : 24u,
                                  oi.mask.has_blend ? oi.mask.blend.opacity : 100.0f);
        }
        break;
      }
      size_t run_end = ei;
      while (run_end < exp_list.size() && exp_list[run_end].enabled &&
             mask_batch_inlinable(exp_list[run_end].mask, state.export_masks)) {
        ++run_end;
      }
      if (run_end - ei >= 2u) {
        // WHY: colorin is the only stage that can be pending before exposure, so the
        // WHY: batch kernel runs it first and the whole stack stays one read + one write.
        const bool fuse_colorin = (seg_sbits == uint32_t(STAGE_COLORIN));
        if (!fuse_colorin && !flush_segment()) { [ctx.enc endEncoding]; return abort_render(err); }
        FusedPointwiseUniforms cin_u{};
        if (fuse_colorin) {
          cin_u = seg_u;
          seg_sbits = seg_mbits = 0u;
          seg_u = FusedPointwiseUniforms{};
          seg_u.width = work_w; seg_u.height = work_h;
          seg_exp_mask = seg_cb_mask = buf_dummy_f32_;
        }
        for (size_t k = ei; k < run_end; k += kBatchMaxInstances) {
          const size_t last = std::min(run_end, k + kBatchMaxInstances);
          std::vector<const ExposureParams*> run;
          run.reserve(last - k);
          for (size_t j = k; j < last; ++j) run.push_back(&exp_list[j]);
          const FusedPointwiseUniforms* cin_ptr = (fuse_colorin && k == ei) ? &cin_u : nullptr;
          if (!encode_exposure_batch(ctx, state, run, cin_ptr, cur, nxt)) {
            [ctx.enc endEncoding]; return abort_render(err);
          }
        }
        for (size_t j = ei; j < run_end; ++j) {
          const ExposureParams& rj = exp_list[j];
          content_hash = fnv_pack(content_hash, rj.black, rj.ev,
                                  rj.mask.has_blend ? rj.mask.blend.blend_mode : 24u,
                                  rj.mask.has_blend ? rj.mask.blend.opacity : 100.0f);
          if (mask_has_active(rj.mask)) {
            content_hash = fnv_one(content_hash, hash_mask(rj.mask, work_w, work_h, flip_mode, state.crop));
          }
        }
        exp_idx += run_end - ei;
        ei = run_end;
        continue;
      }
      if ((seg_sbits & STAGE_EXPOSURE) != 0u && !flush_segment()) { [ctx.enc endEncoding]; return abort_render(err); }
      const bool m_active = mask_has_active(ep.mask);
      if (m_active && (mask_needs_pixels(ep.mask) || state.export_masks) && !flush_segment()) {
        [ctx.enc endEncoding]; return abort_render(err);
      }
      bool needs_mask = false;
      id<MTLBuffer> exp_mbuf = buf_mask_f32_;
      const bool cache_exp = (exp_idx == 0 && !ep.mask.ai.enabled && !state.export_masks);
      if (!encode_cached_mask(ctx, state, cur, ep.mask, "exposure", ep.multi_priority, content_hash,
                              cache_exp, buf_mask_exp_f32_, mask_exp_cache_,
                              ctx.commit.mask_exp, exp_mbuf, needs_mask)) {
        [ctx.enc endEncoding]; return abort_render(err);
      }
      seg_sbits |= STAGE_EXPOSURE;
      fill_exposure_stage(ep, needs_mask, seg_u);
      seg_mbits = seg_u.mask_flags;
      if (needs_mask) seg_exp_mask = exp_mbuf;
      content_hash = fnv_pack(content_hash, ep.black, ep.ev,
                              ep.mask.has_blend ? ep.mask.blend.blend_mode : 24u,
                              ep.mask.has_blend ? ep.mask.blend.opacity : 100.0f);
      if (needs_mask) content_hash = fnv_one(content_hash, hash_mask(ep.mask, work_w, work_h, flip_mode, state.crop));
      ++exp_idx;
      ++ei;
    }

    // WHY: ToneEqualizer (allows single-pass fusion with unmasked exposure when extracted directly on spatial cache)
    const size_t exp_effective_count = exp_fold_active ? 1u : exp_enabled_count;
    const bool single_pass_eligible =
        (exp_effective_count <= 1u) && (state.colorbalancergb_instances.size() <= 1) &&
        (state.toneequal_instances.size() <= 1) && !has_ai_ops && !has_hdr_or_edr &&
        !(state.borders.enabled || state.enlargecanvas.enabled || state.lut3d.enabled || state.export_masks) &&
        !((state.toneequal.enabled && state.toneequal.mask.enabled) ||
          (state.channelmixerrgb.enabled && state.channelmixerrgb.mask.enabled) ||
          (state.colorequal.enabled && state.colorequal.mask.enabled));
    const ExposureParams& exp_eff = exp_fold_active ? exp_fold.eff : exp0;
    const bool exp0_partial = exp_eff.enabled && (mask_has_active(exp_eff.mask) || (exp_eff.mask.has_blend && exp_eff.mask.blend.opacity < 99.99f));
    for (const auto& te : te_list) {
      if (!te.enabled || has_layers) continue;
      const bool te_m_active = mask_has_active(te.mask);
      const bool te_has_blend_op = te.mask.has_blend && (te.mask.blend.opacity < 99.99f);
      const bool te_prefused = (single_pass_eligible && enabled_te_count == 1 && !te_m_active && !te_has_blend_op &&
                                !exp0_partial && cur == buf_spatial_cache_f4_);
      if (!te_prefused && !flush_segment()) { [ctx.enc endEncoding]; return abort_render(err); }
      const float eff_boost = te.exposure_boost + (te_prefused && exp_eff.enabled ? exp_eff.ev : 0.0f);
      const float eff_black = (te_prefused && exp_eff.enabled) ? exp_eff.black : 0.0f;
      bool run_te_map = true;
      if (enabled_te_count == 1) {
        uint64_t teh = fnv_pack(te_prefused ? sh : content_hash, te.smoothing, eff_boost, eff_black, te.multi_priority);
        if (teh == 0ULL) teh = 1ULL;
        if (te_cache_.matches(teh, raw_generation_)) run_te_map = false;
        else ctx.commit.te.store(teh, raw_generation_);
      } else {
        ctx.commit.te.store(0, raw_generation_);
      }
      if (run_te_map) encode_toneequal_map(ctx, cur, eff_boost, eff_black, te.smoothing);
      stats.spatial_passes += 1;
      if (te_m_active || te_has_blend_op) {
        bool te_needs_mask = false;
        if (!encode_module_mask(ctx, state, cur, te.mask, "toneequal", te.multi_priority, buf_mask_f32_, te_needs_mask)) {
          [ctx.enc endEncoding]; return abort_render(err);
        }
        ToneEqApplyF32Uniforms tau{work_w, work_h, {}, te.exposure_boost, te_needs_mask ? 1u : 0u,
                                   te.mask.has_blend ? std::clamp(te.mask.blend.opacity / 100.0f, 0.0f, 1.0f) : 1.0f, 0, 0};
        std::memcpy(tau.ev, te.ev, sizeof(tau.ev));
        bind_dispatch(ctx.enc, pso_te_apply_f4_, work_w, work_h, ctx,
                      {cur, nxt}, &tau, sizeof(tau), {tex_te_q4_}, te_needs_mask ? buf_mask_f32_ : buf_dummy_f32_);
        advance_io();
      } else {
        seg_sbits |= STAGE_TONEEQUAL;
        fill_toneequal_stage(te, seg_u);
      }
      content_hash = fnv_pack(content_hash, te.smoothing, te.exposure_boost, te.ev);
      if (te_m_active) content_hash = fnv_one(content_hash, hash_mask(te.mask, work_w, work_h, flip_mode, state.crop));
    }

    if (state.channelmixerrgb.enabled && !has_layers) {
      if (mask_has_active(state.channelmixerrgb.mask)) {
        if (!flush_segment()) { [ctx.enc endEncoding]; return abort_render(err); }
        bool cm_needs_mask = false;
        if (!encode_module_mask(ctx, state, cur, state.channelmixerrgb.mask, "channelmixerrgb",
                                state.channelmixerrgb.multi_priority, buf_mask_f32_, cm_needs_mask)) {
          [ctx.enc endEncoding]; return abort_render(err);
        }
        FusedPointwiseUniforms tmp_cm{};
        fill_channelmixer_stage(state.channelmixerrgb, tmp_cm);
        Mat3Uniforms mu{work_w, work_h, cm_needs_mask ? 1u : 0u, state.channelmixerrgb.clip ? 1u : 0u,
                        tmp_cm.cm_r0, tmp_cm.cm_r1, tmp_cm.cm_r2, 0.0f, tmp_cm.chmix_opacity, 0.0f, 0.0f};
        bind_dispatch(ctx.enc, pso_chmix_f4_, work_w, work_h, ctx,
                      {cur, nxt, cm_needs_mask ? buf_mask_f32_ : buf_dummy_f32_}, &mu, sizeof(mu));
        advance_io();
      } else {
        seg_sbits |= STAGE_CHANNELMIXER;
        fill_channelmixer_stage(state.channelmixerrgb, seg_u);
      }
      content_hash = fnv_pack(content_hash, state.channelmixerrgb.adaptation, state.channelmixerrgb.x,
                              state.channelmixerrgb.y, state.channelmixerrgb.matrix, state.channelmixerrgb.clip);
    }

    if (state.lut3d.enabled && lut3d_cache_.tex != nil && !has_layers) {
      if (!flush_segment()) { [ctx.enc endEncoding]; return abort_render(err); }
      bool lm = false;
      if (!encode_module_mask(ctx, state, cur, state.lut3d.mask, "lut3d", 0, buf_mask_f32_, lm)) {
        [ctx.enc endEncoding]; return abort_render(err);
      }
      Lut3DUniforms lu{work_w, work_h, uint32_t(state.lut3d.colorspace), lm ? 1u : 0u,
                       state.lut3d.mask.has_blend ? std::clamp(state.lut3d.mask.blend.opacity / 100.0f, 0.0f, 1.0f) : 1.0f,
                       0, 0, 0,
                       simd_float4{lut3d_cache_.dom_min[0], lut3d_cache_.dom_min[1], lut3d_cache_.dom_min[2], 0.0f},
                       simd_float4{lut3d_cache_.dom_max[0], lut3d_cache_.dom_max[1], lut3d_cache_.dom_max[2], 0.0f}};
      bind_dispatch(ctx.enc, pso_lut3d_f4_, work_w, work_h, ctx,
                    {cur, nxt, lm ? buf_mask_f32_ : buf_dummy_f32_}, &lu, sizeof(lu), {lut3d_cache_.tex});
      advance_io();
      content_hash = fnv_pack(content_hash, state.lut3d.colorspace, state.lut3d.filepath);
    }

    if (state.colorequal.enabled && !has_layers) {
      if (mask_has_active(state.colorequal.mask)) {
        if (!flush_segment()) { [ctx.enc endEncoding]; return abort_render(err); }
        bool ce_needs_mask = false;
        if (!encode_module_mask(ctx, state, cur, state.colorequal.mask, "colorequal",
                                state.colorequal.multi_priority, buf_mask_f32_, ce_needs_mask)) {
          [ctx.enc endEncoding]; return abort_render(err);
        }
        FusedPointwiseUniforms tmp_ce{};
        fill_colorequal_stage(state.colorequal, tmp_ce);
        ColorEqualUniforms ceu{work_w, work_h, ce_needs_mask ? 1u : 0u, tmp_ce.ce_opacity,
                               tmp_ce.ce_threshold, tmp_ce.ce_smoothing, tmp_ce.ce_hue_shift, 0.0f, {}, {}, {}};
        std::memcpy(ceu.sat, tmp_ce.ce_sat, sizeof(ceu.sat));
        std::memcpy(ceu.hue, tmp_ce.ce_hue, sizeof(ceu.hue));
        std::memcpy(ceu.bright, tmp_ce.ce_bright, sizeof(ceu.bright));
        bind_dispatch(ctx.enc, pso_colorequal_f4_, work_w, work_h, ctx,
                      {cur, nxt, ce_needs_mask ? buf_mask_f32_ : buf_dummy_f32_}, &ceu, sizeof(ceu));
        advance_io();
      } else {
        seg_sbits |= STAGE_COLOREQUAL;
        fill_colorequal_stage(state.colorequal, seg_u);
      }
      content_hash = fnv_pack(content_hash, state.colorequal.threshold, state.colorequal.smoothing_hue,
                              state.colorequal.hue_shift, state.colorequal.sat, state.colorequal.hue, state.colorequal.bright);
    }

    // HW: Multi-Instance ColorBalanceRGB
    std::vector<ColorBalanceRGBParams> cb_list = state.colorbalancergb_instances;
    if (cb_list.empty() && state.colorbalancergb.enabled) cb_list.push_back(state.colorbalancergb);
    size_t cb_idx = 0;
    for (size_t ci = 0; ci < cb_list.size();) {
      const ColorBalanceRGBParams& cb_p = cb_list[ci];
      if (!cb_p.enabled || has_layers) { ++ci; continue; }
      size_t cb_run_end = ci;
      while (cb_run_end < cb_list.size() && cb_list[cb_run_end].enabled &&
             mask_batch_inlinable(cb_list[cb_run_end].mask, state.export_masks)) {
        ++cb_run_end;
      }
      if (cb_run_end - ci >= 2u) {
        if (!flush_segment()) { [ctx.enc endEncoding]; return abort_render(err); }
        for (size_t k = ci; k < cb_run_end; k += kBatchMaxInstances) {
          const size_t last = std::min(cb_run_end, k + kBatchMaxInstances);
          std::vector<const ColorBalanceRGBParams*> run;
          run.reserve(last - k);
          for (size_t j = k; j < last; ++j) run.push_back(&cb_list[j]);
          if (!encode_colorbalancergb_batch(ctx, state, run, cur, nxt)) {
            [ctx.enc endEncoding]; return abort_render(err);
          }
        }
        for (size_t j = ci; j < cb_run_end; ++j) {
          const ColorBalanceRGBParams& rj = cb_list[j];
          content_hash = fnv_pack(content_hash, rj.contrast, rj.vibrance, rj.shadows_Y,
                                  rj.midtones_Y, rj.highlights_Y, rj.global_Y);
          if (mask_has_active(rj.mask)) {
            content_hash = fnv_one(content_hash, hash_mask(rj.mask, work_w, work_h, flip_mode, state.crop));
          }
        }
        cb_idx += cb_run_end - ci;
        ci = cb_run_end;
        continue;
      }
      if ((seg_sbits & STAGE_COLORBALANCERGB) != 0u && !flush_segment()) { [ctx.enc endEncoding]; return abort_render(err); }
      const bool m_active = mask_has_active(cb_p.mask);
      if (m_active && (mask_needs_pixels(cb_p.mask) || state.export_masks) && !flush_segment()) {
        [ctx.enc endEncoding]; return abort_render(err);
      }
      const bool cache_cb = (cb_idx == 0 && !cb_p.mask.ai.enabled && !state.export_masks);
      if (m_active && !cache_cb && (seg_mbits & 1u) && seg_exp_mask == buf_mask_f32_ && !flush_segment()) {
        [ctx.enc endEncoding]; return abort_render(err);
      }
      bool needs_mask = false;
      id<MTLBuffer> cb_mbuf = buf_mask_f32_;
      if (!encode_cached_mask(ctx, state, cur, cb_p.mask, "colorbalancergb", cb_p.multi_priority, content_hash,
                              cache_cb, buf_mask_cb_f32_, mask_cb_cache_,
                              ctx.commit.mask_cb, cb_mbuf, needs_mask)) {
        [ctx.enc endEncoding]; return abort_render(err);
      }
      seg_sbits |= STAGE_COLORBALANCERGB;
      fill_colorbalancergb_stage(cb_p, needs_mask, seg_u);
      seg_mbits = seg_u.mask_flags;
      if (needs_mask) seg_cb_mask = cb_mbuf;
      content_hash = fnv_pack(content_hash, cb_p.contrast, cb_p.vibrance, cb_p.shadows_Y,
                              cb_p.midtones_Y, cb_p.highlights_Y, cb_p.global_Y);
      if (needs_mask) content_hash = fnv_one(content_hash, hash_mask(cb_p.mask, work_w, work_h, flip_mode, state.crop));
      ++cb_idx;
      ++ci;
    }

    if (state.colorout.hdr_gainmap) {
      if (!flush_segment()) { [ctx.enc endEncoding]; return abort_render(err); }
      const size_t hdr_bytes = size_t(work_w) * work_h * sizeof(float) * 4;
      ensure_buf_opts(device_, buf_hdr_linear_f4_, hdr_bytes, MTLResourceStorageModeShared);
      [ctx.enc endEncoding];
      id<MTLBlitCommandEncoder> bl = [ctx.cb blitCommandEncoder];
      [bl copyFromBuffer:cur sourceOffset:0 toBuffer:buf_hdr_linear_f4_ destinationOffset:0 size:hdr_bytes];
      [bl endEncoding];
      ctx.mark_work_encoded();
      ctx.enc = [ctx.cb computeCommandEncoder];
    }

    // WHY: P18 Track B: Programmable Pro Color Engine. curves / colorslice /
    // WHY: skinuniformity join this fused segment as scene-referred linear stages
    // WHY: right before the view transform (agx/sigmoid/filmicrgb), so they
    // WHY: forward-compose into the tonemapper with zero clipping in a single
    // WHY: dispatch. Halation/bloom is the only stage that needs an intermediate
    // WHY: frame: flush, build the quarter-resolution pyramids in linear light, then
    // WHY: add the scatter inside the final segment (also before the view transform).
    if (state.halation.enabled ||
        (!has_layers && (state.curves.enabled || state.colorslice.enabled || state.skinuniformity.enabled))) {
      if (!prep_pro_color_stages(ctx, state, cur, seg_u, seg_sbits)) { [ctx.enc endEncoding]; return abort_render(err); }
      seg_mbits = seg_u.mask_flags;
      const HalationParams& hp = state.halation;
      const bool hal_on = hp.enabled && (hp.halation_strength > 1e-6f || hp.bloom_strength > 1e-6f);
      if (hal_on) {
        // WHY: The pass that ends here also writes the quarter-res highlight extract
        // WHY: (fc_hal_extract), so the halation pyramid costs no extra full-res read.
        fill_halation_stage(state, false, seg_u);
        seg_sbits |= STAGE_HAL_EXTRACT;
        seg_mbits = seg_u.mask_flags;
        pc_bind_hal_q4_ = buf_hal_q4_a_;
        pc_bind_bloom_q4_ = buf_hal_q4_b_;
        if (!flush_segment()) { [ctx.enc endEncoding]; return abort_render(err); }
        if (!encode_halation_pyramids(ctx, state, cur)) { [ctx.enc endEncoding]; return abort_render(err); }
        id<MTLBuffer> hmask = buf_dummy_f32_;
        bool has_mask = false;
        if (mask_has_active(hp.mask)) {
          bool needs = false;
          if (!encode_module_mask(ctx, state, cur, hp.mask, "halation", 0, buf_mask_f32_, needs)) {
            [ctx.enc endEncoding]; return abort_render(err);
          }
          if (needs) { hmask = buf_mask_f32_; has_mask = true; }
        }
        fill_halation_stage(state, has_mask, seg_u);
        seg_sbits |= STAGE_HALATION;
        seg_mbits = seg_u.mask_flags;
        pc_bind_mask_hal_ = hmask;
      }
    }

    if (!layered_single_pass) {
      seg_sbits |= fill_creative_tail_stages(state, !(state.colorout.hdr_pq || state.colorout.edr_linear), seg_u);
    }

    if (state.ane.rgb_denoise.enabled && std::clamp(state.ane.rgb_denoise.strength, 0.0f, 1.0f) > 1e-6f) {
      if (!flush_segment()) { [ctx.enc endEncoding]; return abort_render(err); }
      flush_cb(queue_, ctx, true, "ai_denoise");
      if (ctx.failed()) { if (ctx.enc) [ctx.enc endEncoding]; return abort_render(ctx.sync_err); }
      std::string sc_bk; double sc_ms = 0.0;
      const float sc_iso = (raw_.info.iso > 1.0f && !raw_.info.is_rgb_input) ? raw_.info.iso : 0.0f;
      if (!neural_->run_scunet_rgb_denoise_f4(
              static_cast<const float*>(cur.contents), static_cast<float*>(nxt.contents),
              work_w, work_h, state.ane.rgb_denoise, sc_bk, sc_ms, err, "", sc_iso)) {
        [ctx.enc endEncoding]; return abort_render(err);
      }
      advance_io();
      stats.used_ane = true; stats.ane_ms += sc_ms; stats.ai_rgb_denoise_ms += sc_ms;
      stats.ai_rgb_denoise_backend = sc_bk; stats.ai_rgb_denoise_iso = sc_iso;
    }

    if (!layered_single_pass && (state.grain.enabled || state.dither.enabled)) {
      seg_sbits |= STAGE_GRAIN_DITHER;
      fill_grain_dither_stage(state, pack_16bit, seg_u);
    }

    if (layered_single_pass) {
      /// single-pass finish already wrote the packed output (or the terminal f4 tail was applied)
    } else {
    const bool has_borders = state.borders.enabled || state.enlargecanvas.enabled;
    // WHY: A caller-supplied `custom_out_buf` (batch ring slot) is sized for the post-upscale
    // WHY: geometry; the export path below re-checks it against the real output size, so the
    // WHY: neural 2x/4x stage runs there exactly as it does for the engine-owned buffer.
    const bool has_upscale = state.ane.upscale.enabled &&
                             (state.ane.upscale.scale == 2u || state.ane.upscale.scale == 4u) &&
                             drawable_tex == nil;
    if (!has_borders && !has_upscale && !has_hdr_or_edr && !soft_proof_path && drawable_tex == nil) {
      id<MTLBuffer> target_out = custom_out_buf ? custom_out_buf : buf_out_pack_;
      if (custom_out_buf) {
        const size_t need = size_t(work_w) * work_h * (pack_16bit ? 8u : 4u);
        if (custom_out_buf.length < need) {
          [ctx.enc endEncoding];
          return abort_render("Custom output buffer too small for export: need " + std::to_string(need) +
                              " bytes, have " + std::to_string(custom_out_buf.length));
        }
      }
      // WHY: P33-1 — the fused pack grades, packs AND histograms the frame in one dispatch, so
      // WHY: the 1024-bin scopes come out of the same full-plane read that writes the output (the
      // WHY: standalone compute_scopes_f4 leg of the P31 HIP reference pair is the second read
      // WHY: this wins back). Cleared on the host before the commit, so no dispatch pays for it.
      const bool fused_scopes = ctx.fusion_allowed && buf_scopes_hist_ != nil;
      if (fused_scopes) std::memset(buf_scopes_hist_.contents, 0, sizeof(uint32_t) * 1024);
      if (!flush_segment(pack_16bit ? STAGE_COLOROUT_PACK16 : STAGE_COLOROUT_PACK8, target_out,
                         fused_scopes)) {
        [ctx.enc endEncoding]; return abort_render(err);
      }
      scopes_hist_valid_ = fused_scopes;
    } else {
      // WHY: P33-1 — the fused grade pass over the native working grid samples the exact 2x2
      // WHY: grid compute_scopes_f4 walks, so when nothing re-frames the plane after the grade
      // WHY: (borders / enlarge canvas / neural upscale / soft-proof / scene-linear HDR) and
      // WHY: fusion is on, the histogram rides the grade dispatch and the standalone scopes
      // WHY: pass below is skipped. Every other caller keeps the standalone compute_scopes_f4.
      const bool scopes_fused = drawable_tex != nil && ctx.fusion_allowed && !has_borders &&
                                !has_upscale && !scene_linear_hdr && !soft_proof_path &&
                                buf_scopes_hist_ != nil;
      if (scopes_fused) std::memset(buf_scopes_hist_.contents, 0, sizeof(uint32_t) * 1024);
      if (!flush_segment(0u, nil, scopes_fused)) { [ctx.enc endEncoding]; return abort_render(err); }
      uint32_t out_w = work_w, out_h = work_h;
      id<MTLBuffer> final_f4 = cur;

      if (has_borders) {
        uint32_t pl = 0, pr = 0, pt = 0, pb = 0; float fc[4] = {1, 1, 1, 1};
        if (state.borders.enabled) {
          pl = pr = pt = pb = std::max(1u, uint32_t(std::lround(std::min(out_w, out_h) * std::clamp(state.borders.size, 0.005f, 0.4f))));
          fc[0] = state.borders.color[0]; fc[1] = state.borders.color[1]; fc[2] = state.borders.color[2];
        } else {
          pl = uint32_t(std::lround(out_w * std::max(0.0f, state.enlargecanvas.percent_left * 0.01f)));
          pr = uint32_t(std::lround(out_w * std::max(0.0f, state.enlargecanvas.percent_right * 0.01f)));
          pt = uint32_t(std::lround(out_h * std::max(0.0f, state.enlargecanvas.percent_top * 0.01f)));
          pb = uint32_t(std::lround(out_h * std::max(0.0f, state.enlargecanvas.percent_bottom * 0.01f)));
          fc[0] = state.enlargecanvas.color[0]; fc[1] = state.enlargecanvas.color[1]; fc[2] = state.enlargecanvas.color[2];
        }
        uint32_t nw = out_w + pl + pr, nh = out_h + pt + pb;
        // WHY: P21 Wave 2 — the border/enlarge scratch buffer is reused across frames so a
        // WHY: 120 Hz drawable scrub performs zero Metal buffer allocations per frame.
        ensure_buf_opts(device_, buf_borders_f4_, size_t(nw) * nh * sizeof(float) * 4,
                        MTLResourceStorageModeShared);
        id<MTLBuffer> bbuf = buf_borders_f4_;
        BordersUniforms bu{out_w, out_h, nw, nh, pl, pt, 0u, 0u, simd_float4{fc[0], fc[1], fc[2], 1.0f}};
        bind_dispatch(ctx.enc, pso_borders_f4_, nw, nh, ctx, {final_f4, bbuf}, &bu, sizeof(bu));
        final_f4 = bbuf; out_w = nw; out_h = nh;
        cur_w_ = out_w; cur_h_ = out_h; stats.out_width = out_w; stats.out_height = out_h;
        ensure_buf_opts(device_, buf_out_pack_, size_t(out_w) * out_h * sizeof(uint16_t) * 4, MTLResourceStorageModeShared);
      }

      if (has_upscale) {
        const uint32_t scale = state.ane.upscale.scale;
        uint32_t target_w = out_w * scale, target_h = out_h * scale;
        if (!state.borders.enabled && !state.enlargecanvas.enabled && (viewport_w > 0u || viewport_h > 0u)) {
          const double sx = (viewport_w > 0u) ? (double(viewport_w) / double(cropped_w)) : 1e9;
          const double sy = (viewport_h > 0u) ? (double(viewport_h) / double(cropped_h)) : 1e9;
          double base_s = std::min(sx, sy);
          if (!state.upscale) base_s = std::min(base_s, 1.0);
          target_w = std::max(1u, uint32_t(std::lround(double(cropped_w) * base_s * double(scale))));
          target_h = std::max(1u, uint32_t(std::lround(double(cropped_h) * base_s * double(scale))));
        }
        ensure_buf_opts(device_, buf_sr_out_, size_t(target_w) * target_h * sizeof(float) * 4, MTLResourceStorageModeShared);
        flush_cb(queue_, ctx, true, "ai_upscale");
        if (ctx.failed()) { if (ctx.enc) [ctx.enc endEncoding]; return abort_render(ctx.sync_err); }
        std::string up_backend; double up_ms = 0.0;
        if (!neural_->run_realplksr_upscale_f4(
                static_cast<const float*>(final_f4.contents), static_cast<float*>(buf_sr_out_.contents),
                out_w, out_h, state.ane.upscale, up_backend, up_ms, err, "", target_w, target_h)) {
          [ctx.enc endEncoding]; return abort_render(err);
        }
        final_f4 = buf_sr_out_; out_w = target_w; out_h = target_h;
        cur_w_ = out_w; cur_h_ = out_h; stats.out_width = out_w; stats.out_height = out_h;
        ensure_buf_opts(device_, buf_out_pack_, size_t(out_w) * out_h * sizeof(uint16_t) * 4, MTLResourceStorageModeShared);
        stats.used_ane = true; stats.ane_ms += up_ms; stats.ai_upscale_ms += up_ms;
        stats.ai_upscale_backend = up_backend;
      }

      ColorOutUniforms cou{};
      cou.width = out_w; cou.height = out_h;
      OutputColorSpace ocs{}; const float* omat = nullptr;
      resolve_colorout_mats(state, true, ocs, omat, cou.transfer_mode);
      const uint32_t headroom_q4 = uint32_t(std::clamp(std::exp2(state.colorout.hdr_headroom_ev) * 16.0f, 16.0f, 255.0f));
      cou.flags = (state.colorout.clipping_zebras ? 1u : 0u) | (headroom_q4 << 8u);
      set_mat3_rows(cou.row0, cou.row1, cou.row2, omat);
      set_mat3_rows(cou.ox0, cou.ox1, cou.ox2, matrix_memo_.colorout_ox);
      set_mat3_rows(cou.ix0, cou.ix1, cou.ix2, matrix_memo_.colorout_ix);

      // WHY: P18 Track C — ICC soft-proof 3D LUT + live GPU pro scopes. Both run inside
      // WHY: this command buffer; the UI reads zero pixels back to the CPU.
      const bool soft_proof_on = state.soft_proof.enabled;
      if (!ensure_scope_resources()) {
        [ctx.enc endEncoding];
        return abort_render("Live scope GPU buffers could not be allocated");
      }
      if (!ensure_softproof_lut(state.soft_proof, state.colorout, soft_proof_on, err)) {
        [ctx.enc endEncoding];
        return abort_render(err);
      }
      const float lut_scale = float(bt::SoftProofLut::kSize - 1) / float(bt::SoftProofLut::kSize);
      const float lut_offset = 0.5f / float(bt::SoftProofLut::kSize);
      SoftProofUniforms spu{};
      spu.width = out_w; spu.height = out_h;
      spu.flags = (state.soft_proof.gamut_warning ? 1u : 0u) | (soft_proof_on ? 2u : 0u);
      spu.gamut_threshold = state.soft_proof.gamut_threshold;
      spu.lut_scale = lut_scale;
      spu.lut_offset = lut_offset;
      spu.warn_strength = 0.85f;
      {
        uint32_t* mp = static_cast<uint32_t*>(buf_scope_metrics_.contents);
        for (int mi = 0; mi < 16; ++mi) mp[mi] = 0u;
        mp[6] = 0xFFFFu;  // luma-min sentinel consumed by atomic_fetch_min
      }

      if (drawable_tex != nil) {
        if (!scopes_fused) std::memset(buf_scopes_hist_.contents, 0, sizeof(uint32_t) * 1024);
        if (soft_proof_on) {
          spu.flags |= 2u;
          bind_dispatch(ctx.enc, pso_softproof_blit_, uint32_t(drawable_tex.width), uint32_t(drawable_tex.height),
                        ctx, {final_f4, buf_scope_metrics_, buf_audit_}, &spu,
                        sizeof(spu), {drawable_tex, tex_softproof_lut_});
          stats.soft_proof_enabled = true;
          stats.soft_proof_profile = state.soft_proof.icc_path.empty()
                                         ? softproof_profile_label_
                                         : state.soft_proof.icc_path;
        } else {
          bind_dispatch(ctx.enc, pso_blit_f4_, uint32_t(drawable_tex.width), uint32_t(drawable_tex.height),
                        ctx, {final_f4, buf_audit_}, &cou, sizeof(cou), {drawable_tex});
        }
        // WHY: P33-1 — the fused grade merged the same 1024 bins over the same native 2x2
          // WHY: samples, so the standalone scopes pass (and its full-plane read) is skipped;
          // WHY: soft-proof, borders/upscale and --no-fusion keep it as the reference.
        if (!scopes_fused) {
          bind_dispatch(ctx.enc, pso_scopes_f4_, (out_w + 1u) / 2u, (out_h + 1u) / 2u,
                        ctx, {final_f4, buf_scopes_hist_}, &cou, sizeof(cou));
        }
        scopes_hist_valid_ = true;

        // WHY: Live GPU pro scopes: clear densities -> scatter -> render textures.
        ProScopeClearUniforms clr{256u * 256u, 256u * 128u, 384u * 128u, 0u};
        bind_dispatch(ctx.enc, pso_clear_pro_scopes_, 256u * 256u, 1u, ctx,
                      {buf_vs_density_, buf_wf_density_, buf_pd_density_}, &clr, sizeof(clr), {}, nil, 64u, 1u);
        ProScopesUniforms pu{};
        pu.width = out_w; pu.height = out_h;
        pu.flags = (soft_proof_on ? 1u : 0u) | (state.soft_proof.gamut_warning ? 2u : 0u) |
                   (softproof_lut_gamut_valid_ ? 4u : 0u);
        pu.sample_mask = 0u;
        {
          const uint64_t npix = uint64_t(out_w) * uint64_t(out_h);
          uint64_t div = 1u;
          while ((npix / div) > 250000u && pu.sample_mask < 255u) {
            pu.sample_mask = (pu.sample_mask << 1u) | 1u;
            div <<= 1u;
          }
        }
        pu.gamut_threshold = state.soft_proof.gamut_threshold;
        pu.scope_gain = 0.75f;
        pu.lut_scale = lut_scale;
        pu.lut_offset = lut_offset;
        [ctx.enc setComputePipelineState:pso_compute_pro_scopes_];
        [ctx.enc setBuffer:final_f4 offset:0 atIndex:0];
        [ctx.enc setBuffer:buf_vs_density_ offset:0 atIndex:1];
        [ctx.enc setBuffer:buf_wf_density_ offset:0 atIndex:2];
        [ctx.enc setBuffer:buf_pd_density_ offset:0 atIndex:3];
        [ctx.enc setBuffer:buf_scope_metrics_ offset:0 atIndex:4];
        [ctx.enc setBytes:&cou length:sizeof(cou) atIndex:5];
        [ctx.enc setBytes:&pu length:sizeof(pu) atIndex:6];
        [ctx.enc setTexture:tex_softproof_lut_ atIndex:0];
        dispatch_2d(ctx.enc, pso_compute_pro_scopes_, out_w, out_h);
        ctx.mark_work_encoded();
        stats.dispatch_count += 1;
        auto render_scope = [&](uint32_t kind, uint32_t tw, uint32_t th, id<MTLBuffer> dens, id<MTLTexture> tex) {
          ProScopeRenderUniforms ru{kind, tw, th, 0.85f};
          bind_dispatch(ctx.enc, pso_render_pro_scopes_, tw, th, ctx,
                        {dens}, &ru, sizeof(ru), {tex});
        };
        render_scope(0u, 256u, 256u, buf_vs_density_, tex_scope_vs_);
        render_scope(1u, 256u, 128u, buf_wf_density_, tex_scope_wf_);
        render_scope(2u, 384u, 128u, buf_pd_density_, tex_scope_pd_);
        scopes_rendered_ = true;
      } else {
        id<MTLBuffer> target_out = custom_out_buf ? custom_out_buf : buf_out_pack_;
        scopes_hist_valid_ = false;
        if (custom_out_buf) {
          const size_t need = size_t(out_w) * out_h * (pack_16bit ? 8u : 4u);
          if (custom_out_buf.length < need) {
            [ctx.enc endEncoding];
            return abort_render("Custom output buffer too small for export: need " + std::to_string(need) +
                                " bytes, have " + std::to_string(custom_out_buf.length));
          }
        }
        if (soft_proof_on) {
          spu.flags |= 2u;  // count out-of-gamut pixels for the export telemetry
          bind_dispatch(ctx.enc, pack_16bit ? pso_softproof_pack16_ : pso_softproof_pack8_, out_w, out_h,
                        ctx,
                        {final_f4, target_out, buf_audit_, buf_scope_metrics_}, &spu, sizeof(spu),
                        {tex_softproof_lut_});
          stats.soft_proof_enabled = true;
          stats.soft_proof_profile = state.soft_proof.icc_path.empty()
                                         ? softproof_profile_label_
                                         : state.soft_proof.icc_path;
        } else {
          bind_dispatch(ctx.enc, pack_16bit ? pso_pack16_f4_ : pso_pack8_f4_, out_w, out_h,
                        ctx, {final_f4, target_out, buf_audit_}, &cou, sizeof(cou));
        }

        if (state.colorout.hdr_gainmap && !pack_16bit && buf_hdr_linear_f4_) {
          ensure_buf_opts(device_, buf_hdr_gainmap_u8_, size_t(out_w) * out_h, MTLResourceStorageModeShared);
          HdrGainMapUniforms gmu{out_w, out_h, work_w, work_h, cou.transfer_mode,
                                 std::clamp(state.colorout.hdr_headroom_ev, 0.5f, 4.0f), 0.015625f, 0.85f, {}, {}, {}, {}};
          set_mat3_rows(gmu.row0, gmu.row1, gmu.row2, omat);
          gmu.lum_w = (ocs == OutputColorSpace::DisplayP3) ? simd_float4{0.2289746f, 0.6917385f, 0.0792869f, 0.0f}
                    : (ocs == OutputColorSpace::AdobeRGB)  ? simd_float4{0.2973449f, 0.6273636f, 0.0752915f, 0.0f}
                    : (ocs == OutputColorSpace::Rec2020)   ? simd_float4{0.2627002f, 0.6779981f, 0.0593017f, 0.0f}
                                                           : simd_float4{0.2126729f, 0.7151522f, 0.0721750f, 0.0f};
          bind_dispatch(ctx.enc, pso_hdr_gainmap_f4_, out_w, out_h, ctx,
                        {target_out, buf_hdr_linear_f4_, buf_hdr_gainmap_u8_}, &gmu, sizeof(gmu));
        }
      }
    }
    }
      [ctx.enc endEncoding];

    if (ctx.failed()) return abort_render(ctx.sync_err);

    if (on_done != nil) {
      PipeStats base_stats = stats;
      id<MTLBuffer> audit_ref = buf_audit_;
      const CacheCommit pending = ctx.commit;
      dispatch_semaphore_t gate = drawable_gate_;
      [ctx.cb addCompletedHandler:^(id<MTLCommandBuffer> completed) {
        PipeStats fin = base_stats;
        const bool failed = completed.error != nil;
        if (failed) invalidate_cache_state(); else commit_cache_state(pending);
        if (completed.GPUEndTime > completed.GPUStartTime) fin.gpu_ms = (completed.GPUEndTime - completed.GPUStartTime) * 1000.0;
        auto* ap = static_cast<const uint32_t*>(audit_ref.contents);
        fin.nan_count = failed ? UINT32_MAX : ap[0];
        fin.inf_count = failed ? UINT32_MAX : ap[1];
        // WHY: P18 Track C — soft-proof out-of-gamut telemetry from the GPU counters.
        id<MTLBuffer> metrics_ref = buf_scope_metrics_;
        if (base_stats.soft_proof_enabled && metrics_ref) {
          const uint32_t* mp = static_cast<const uint32_t*>(metrics_ref.contents);
          fin.soft_proof_out_of_gamut_pixels = mp[8];
          fin.soft_proof_total_pixels = mp[9];
        }
        fin.wall_ms = now_ms() - t_wall0;
        fin.peak_rss_mb = current_rss_mb();
        // WHY: P21 Wave 3 — every audit/metrics read above already finished into fin and the
        // WHY: cache state was committed before this point, so release the gate BEFORE on_done:
        // WHY: a re-entrant callback (submitting the next frame from the completion) would
        // WHY: otherwise block forever on drawable_gate_.
        dispatch_semaphore_signal(gate);
        on_done(fin);
      }];
      [ctx.cb commit];
      gate_guard.disarm();
      stats.wall_ms = now_ms() - t_wall0;
      stats.peak_rss_mb = current_rss_mb();
      return true;
    }

    if (!wait_for_completion) {
      // WHY: P21 Wave 2 — interactive drawable presentation commits and returns; the completion
      // WHY: handler publishes GPU telemetry into a shared slot and releases the single in-flight
      // WHY: gate, so no host wait sits on the main thread and nothing touches `this` later.
      auto slot = std::make_shared<AsyncDrawableSlot>();
      slot->pending = ctx.commit;
      slot->raw_generation = raw_generation_;
      slot->soft_proof_counters = stats.soft_proof_enabled;
      id<MTLBuffer> audit_ref = buf_audit_;
      id<MTLBuffer> metrics_ref = buf_scope_metrics_;
      const bool soft_proof_counters = slot->soft_proof_counters;
      dispatch_semaphore_t gate = drawable_gate_;
      async_drawable_slot_ = slot;
      [ctx.cb addCompletedHandler:^(id<MTLCommandBuffer> completed) {
        if (completed.error != nil) {
          slot->failed = true;
          slot->error = metal_error_text(completed.error);
          slot->nan_count = UINT32_MAX;
          slot->inf_count = UINT32_MAX;
        } else {
          const uint32_t* ap = audit_ref ? static_cast<const uint32_t*>(audit_ref.contents) : nullptr;
          slot->nan_count = ap ? ap[0] : 0u;
          slot->inf_count = ap ? ap[1] : 0u;
          if (soft_proof_counters && metrics_ref) {
            const uint32_t* mp = static_cast<const uint32_t*>(metrics_ref.contents);
            slot->oog_pixels = mp[8];
            slot->total_pixels = mp[9];
          }
          if (completed.GPUEndTime > completed.GPUStartTime) {
            slot->gpu_ms = (completed.GPUEndTime - completed.GPUStartTime) * 1000.0;
          }
        }
        dispatch_semaphore_signal(gate);
      }];
      [ctx.cb commit];
      gate_guard.disarm();
      stats.wall_ms = now_ms() - t_wall0;
      stats.peak_rss_mb = current_rss_mb();
      return true;
    }

    [ctx.cb commit];
    [ctx.cb waitUntilCompleted];
    if (ctx.cb.error) {
      return abort_render(std::string("Metal command buffer error: ") +
                          metal_error_text(ctx.cb.error));
    }
    commit_cache_state(ctx.commit);
    if (ctx.cb.GPUEndTime > ctx.cb.GPUStartTime) stats.gpu_ms = (ctx.cb.GPUEndTime - ctx.cb.GPUStartTime) * 1000.0;
    stats.nan_count = audit_ptr[0];
    stats.inf_count = audit_ptr[1];
    // WHY: P18 Track C — soft-proof out-of-gamut telemetry from the GPU counters.
    if (stats.soft_proof_enabled && buf_scope_metrics_) {
      const uint32_t* mp = static_cast<const uint32_t*>(buf_scope_metrics_.contents);
      stats.soft_proof_out_of_gamut_pixels = mp[8];
      stats.soft_proof_total_pixels = mp[9];
    }
  }

  stats.wall_ms = now_ms() - t_wall0;
  stats.peak_rss_mb = current_rss_mb();
  return true;
}

bool MetalEngine::submit_async(const PipeState& state, uint32_t viewport_w, uint32_t viewport_h,
                               bool pack_16bit, id<MTLBuffer> custom_out_buf,
                               void (^on_done)(const PipeStats&), std::string& err) {
  PipeStats dummy{};
  return execute(state, viewport_w, viewport_h, pack_16bit, nil, custom_out_buf, on_done, dummy, err);
}

bool MetalEngine::process(const PipeState& state, uint32_t viewport_w, uint32_t viewport_h,
                          bool pack_16bit, PipeStats& stats, std::string& err) {
  return execute(state, viewport_w, viewport_h, pack_16bit, nil, nil, nil, stats, err);
}

bool MetalEngine::render_to_drawable(const PipeState& state, id<MTLTexture> drawable_tex,
                                     PipeStats& stats, std::string& err) {
  return execute(state, uint32_t(drawable_tex.width), uint32_t(drawable_tex.height),
                 false, drawable_tex, nil, nil, stats, err, true);
}

bool MetalEngine::render_to_drawable(const PipeState& state, id<MTLTexture> drawable_tex,
                                     bool wait_for_completion, PipeStats& stats,
                                     std::string& err) {
  return execute(state, uint32_t(drawable_tex.width), uint32_t(drawable_tex.height),
                 false, drawable_tex, nil, nil, stats, err, wait_for_completion);
}

bool MetalEngine::apply_async_drawable_slot(PipeStats* out_stats, std::string& err) {
  if (!async_drawable_slot_) return true;
  const AsyncDrawableSlot& slot = *async_drawable_slot_;
  if (slot.failed) {
    invalidate_cache_state();
    err = slot.error.empty() ? std::string("Metal drawable command buffer failed") : slot.error;
    if (out_stats) {
      PipeStats s = *out_stats;
      s.nan_count = UINT32_MAX;
      s.inf_count = UINT32_MAX;
      *out_stats = s;
    }
    return false;
  }
  // WHY: a cache commit recorded by an interactive frame is only valid for the RAW generation
  // WHY: it was encoded against; a swapped RAW forces a clean cache instead of a stale hit.
  if (slot.raw_generation == raw_generation_) {
    commit_cache_state(slot.pending);
  } else {
    invalidate_cache_state();
  }
  if (out_stats) {
    PipeStats s = *out_stats;
    s.nan_count = slot.nan_count;
    s.inf_count = slot.inf_count;
    if (slot.gpu_ms > 0.0) s.gpu_ms = slot.gpu_ms;
    if (slot.soft_proof_counters) {
      s.soft_proof_enabled = true;
      s.soft_proof_out_of_gamut_pixels = slot.oog_pixels;
      s.soft_proof_total_pixels = slot.total_pixels;
    }
    *out_stats = s;
  }
  return true;
}

bool MetalEngine::wait_for_drawable_completion(PipeStats* out_stats, std::string& err,
                                               bool* out_had_frame) {
  if (out_had_frame) *out_had_frame = false;
  if (!async_drawable_slot_ || !drawable_gate_) return true;
  // WHY: the gate is free only once the frame's completion handler has published its slot, so
  // WHY: acquiring it is the host wait; releasing it immediately keeps the engine drainable.
  dispatch_semaphore_wait(drawable_gate_, DISPATCH_TIME_FOREVER);
  const bool ok = apply_async_drawable_slot(out_stats, err);
  async_drawable_slot_.reset();
  dispatch_semaphore_signal(drawable_gate_);
  if (out_had_frame) *out_had_frame = true;
  return ok;
}

void MetalEngine::drain_async_drawable_slot() {
  if (!async_drawable_slot_) return;
  std::string drain_err;
  // WHY: a failed in-flight frame invalidates the cache on its own and the caller invalidates it
  // WHY: too, so the drain exists purely for ordering: the frame must finish before its RAW
  // WHY: buffers, caches and generation counter are swapped out from under it.
  wait_for_drawable_completion(nullptr, drain_err);
}

const void* MetalEngine::output_pixels() const { return buf_out_pack_ ? buf_out_pack_.contents : nullptr; }
const float* MetalEngine::linear_hdr_pixels() const { return buf_hdr_linear_f4_ ? static_cast<const float*>(buf_hdr_linear_f4_.contents) : nullptr; }
const uint8_t* MetalEngine::hdr_gainmap_pixels() const { return buf_hdr_gainmap_u8_ ? static_cast<const uint8_t*>(buf_hdr_gainmap_u8_.contents) : nullptr; }
bool MetalEngine::copy_scopes_histogram(uint32_t out_hist1024[1024]) const {
  // WHY: P33-1 — the histogram is valid only when this render produced it (fused grade, fused
  // WHY: pack or the standalone scopes pass); a render that never touched it must not hand back
  // WHY: a previous frame's bins.
  if (!buf_scopes_hist_ || !out_hist1024 || !scopes_hist_valid_) return false;
  std::memcpy(out_hist1024, buf_scopes_hist_.contents, sizeof(uint32_t) * 1024);
  return true;
}

}  // namespace bt
