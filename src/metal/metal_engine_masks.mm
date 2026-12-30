#import "metal/metal_engine_internal.h"

namespace bt {
using namespace me;
void MetalEngine::encode_mask_f4(RenderCtx& ctx, id<MTLBuffer> img_buf, id<MTLBuffer> dst_mask_buf,
                                 const ModuleMask& mask, const CropParams& crop) {
  auto& gpu_shapes = mask_pool_.scratch_shapes;
  auto& verts = mask_pool_.scratch_verts;
  gpu_shapes.clear(); verts.clear();
  for (const auto& s : mask.shapes) {
    MaskShapeF32 gs{uint32_t(s.kind), uint32_t(verts.size() / 2), uint32_t(s.points.size() / 2),
                    s.state | (s.invert ? MASK_STATE_INVERSE : 0u),
                    s.cx, s.cy, s.rx, s.ry, s.rotation, s.feather, s.opacity, 0.0f};
    gpu_shapes.push_back(gs);
    verts.insert(verts.end(), s.points.begin(), s.points.end());
  }
  if (gpu_shapes.empty()) gpu_shapes.push_back(MaskShapeF32{});
  if (verts.empty()) verts.resize(2, 0.0f);

  const size_t shapes_bytes = gpu_shapes.size() * sizeof(MaskShapeF32);
  const size_t verts_bytes = verts.size() * sizeof(float);
  auto bind_pooled = [&](std::vector<id<MTLBuffer>>& pool, size_t slot, const void* src, size_t bytes, NSUInteger idx) {
    if (bytes <= 4096u) { [ctx.enc setBytes:src length:bytes atIndex:idx]; return; }
    if (slot >= pool.size()) pool.resize(slot + 1, nil);
    ensure_buf_opts(device_, pool[slot], std::max<size_t>(bytes, 256u), MTLResourceStorageModeShared);
    std::memcpy(pool[slot].contents, src, bytes);
    [ctx.enc setBuffer:pool[slot] offset:0 atIndex:idx];
  };

  MaskEvalUniforms mu = build_mask_eval_uniforms(mask, ctx.work_w, ctx.work_h, ctx.flip_mode, crop);

  id<MTLBuffer> raster_buf = buf_dummy_f32_;
  if (mu.mask_mode & 8u) {
    auto it = raster_cache_.find(mask.blend.raster_mask_instance);
    if (it != raster_cache_.end() && it->second.buf) {
      raster_buf = it->second.buf;
      mu.raster_w = it->second.w; mu.raster_h = it->second.h;
      mu.raster_invert = mask.blend.raster_mask_invert ? 1u : 0u;
    }
  }

  [ctx.enc setBuffer:img_buf offset:0 atIndex:0];
  [ctx.enc setBuffer:dst_mask_buf offset:0 atIndex:1];
  bind_pooled(mask_pool_.shape_bufs, mask_pool_.cursor, gpu_shapes.data(), shapes_bytes, 2);
  bind_pooled(mask_pool_.vert_bufs, mask_pool_.cursor, verts.data(), verts_bytes, 3);
  if (shapes_bytes > 4096u || verts_bytes > 4096u) ++mask_pool_.cursor;
  [ctx.enc setBuffer:raster_buf offset:0 atIndex:4];
  [ctx.enc setBytes:&mu length:sizeof(mu) atIndex:5];
  dispatch_2d(ctx.enc, pso_mask_eval_f4_, ctx.work_w, ctx.work_h);
  ctx.mark_work_encoded();
  ctx.stats.dispatch_count += 1; ctx.stats.mask_passes += 1;

  const float feather_px = std::clamp(mask.blend.feathering_radius, 0.0f, 64.0f);
  const float blur_px = std::clamp(mask.blend.blur_radius, 0.0f, 64.0f);
  if (feather_px > 0.0f || blur_px > 0.0f) {
    const int radius = int(std::lround(std::min(64.0f, std::max(feather_px, blur_px))));
    if (radius > 0) {
      ensure_buf_opts(device_, buf_mask_scratch_a_f32_, size_t(ctx.work_w) * ctx.work_h * sizeof(float),
                      MTLResourceStorageModeShared);
      if (!buf_mask_scratch_a_f32_) return;
      const float sigma_s = std::max(radius * 0.5f, 0.5f);
      MaskBlurUniforms bu{ctx.work_w, ctx.work_h, int32_t(radius), 0u, feather_px > 0.0f ? 1u : 0u,
                          1.0f / sigma_s, 1.0f / 0.08f, 0.0f};
      bind_dispatch(ctx.enc, pso_mask_blur_sep_f4_, ctx.work_w, ctx.work_h, ctx,
                    {dst_mask_buf, buf_mask_scratch_a_f32_, img_buf}, &bu, sizeof(bu));
      bu.dir = 1u;
      bind_dispatch(ctx.enc, pso_mask_blur_sep_f4_, ctx.work_w, ctx.work_h, ctx,
                    {buf_mask_scratch_a_f32_, dst_mask_buf, img_buf}, &bu, sizeof(bu));
      ctx.stats.mask_passes += 2;
    }
  }
}


bool MetalEngine::prepare_ai_mask_preview(RenderCtx& ctx, id<MTLBuffer> img_buf, const CropParams& crop,
                                          const AShiftLensUniforms* geo_alu, bool geo_has_warp,
                                          uint32_t& out_pw, uint32_t& out_ph,
                                          id<MTLBuffer> __strong& out_bgra,
                                          uint64_t& out_frame_key) {
  const uint32_t max_side = 1280u, w = ctx.work_w, h = ctx.work_h;
  id<MTLBuffer> sensor_img = ai_preview_sensor_frame();
  const uint32_t sensor_w = ctx.full_w, sensor_h = ctx.full_h;
  const bool can_snapshot = (sensor_img != nil) && sensor_w > 0 && sensor_h > 0;
  const simd_float4 crop_v{crop.enabled ? crop.cx : 0.0f, crop.enabled ? crop.cy : 0.0f,
                           crop.enabled ? crop.cw : 1.0f, crop.enabled ? crop.ch : 1.0f};
  auto flush_wait = [&](const char* tag) -> bool {
    flush_cb(queue_, ctx, true, tag);
    if (ctx.failed()) { ctx.err = ctx.sync_err; return false; }
    return true;
  };

  uint32_t photo_w = w, photo_h = h;
  if (can_snapshot) {
    const bool swapped = (ctx.flip_mode == 5u || ctx.flip_mode == 6u);
    const uint32_t up_w0 = swapped ? sensor_h : sensor_w, up_h0 = swapped ? sensor_w : sensor_h;
    photo_w = std::max(16u, uint32_t(std::lround(double(up_w0) * (crop_v.z - crop_v.x))));
    photo_h = std::max(16u, uint32_t(std::lround(double(up_h0) * (crop_v.w - crop_v.y))));
  }
  uint32_t pw = photo_w, ph = photo_h;
  if (std::max(photo_w, photo_h) > max_side) {
    const double s = double(max_side) / double(std::max(photo_w, photo_h));
    pw = std::max(16u, uint32_t(std::lround(photo_w * s)));
    ph = std::max(16u, uint32_t(std::lround(photo_h * s)));
  }
  if (!buf_ai_preview_bgra_ || ai_preview_bgra_w_ != pw || ai_preview_bgra_h_ != ph) {
    buf_ai_preview_bgra_ = [device_ newBufferWithLength:size_t(pw) * ph * 4 options:MTLResourceStorageModeShared];
    ai_preview_bgra_w_ = pw; ai_preview_bgra_h_ = ph;
    ai_preview_bgra_cache_.invalidate();
  }

  id<MTLBuffer> prev_buf = buf_ai_preview_bgra_, preview_src = img_buf;
  uint32_t preview_src_w = w, preview_src_h = h;
  if (can_snapshot && pw > 0 && ph > 0) {
    if (!buf_ai_preview_f4_ || ai_preview_w_ != pw || ai_preview_h_ != ph) {
      buf_ai_preview_f4_ = [device_ newBufferWithLength:size_t(pw) * ph * sizeof(float) * 4
                                               options:MTLResourceStorageModeShared];
      ai_preview_w_ = pw; ai_preview_h_ = ph;
      ai_preview_cache_.invalidate();
      ai_preview_bgra_cache_.invalidate();
      ai_preview_exposure_ = 1.0f;
    }
    const uint64_t geo_key = hash_ai_geo_key(
        raw_generation_, raw_.info.is_rgb_input, cam_to_rec2020_active_,
        ctx.flip_mode, crop, pw, ph, sensor_w, sensor_h, geo_alu, geo_has_warp);
    if (ai_preview_cache_.key != geo_key) {
      ai_preview_cache_.invalidate();
      ai_preview_bgra_cache_.invalidate();
    }
    if (!ai_preview_cache_.valid()) {
      AiMaskPreviewSampleUniforms su{};
      su.dst_w = pw; su.dst_h = ph; su.src_w = sensor_w; su.src_h = sensor_h;
      su.flip_mode = ctx.flip_mode; su.crop = crop_v;
      su.has_geo_warp = (geo_alu && geo_has_warp) ? 1u : 0u;
      if (geo_alu) {
        su.geo_row0 = geo_alu->h_row0; su.geo_row1 = geo_alu->h_row1; su.geo_row2 = geo_alu->h_row2;
        su.par = geo_alu->par; su.k1 = geo_alu->k1; su.k2 = geo_alu->k2;
      } else {
        su.par = 1.0f;
      }
      set_mat3_rows(su.row0, su.row1, su.row2, raw_.info.is_rgb_input ? kIdentity3 : cam_to_rec2020_active_);
      su.exposure = 1.0f;
      bind_dispatch(ctx.enc, pso_ai_mask_preview_sample_, pw, ph, ctx,
                    {sensor_img, buf_ai_preview_f4_}, &su, sizeof(su));
      if (!flush_wait("ai_preview_sample")) return false;
      ai_preview_exposure_ = raw_.info.is_rgb_input
          ? 1.0f
          : ai_preview_exposure_gain_rec2020(static_cast<const float*>(buf_ai_preview_f4_.contents), pw, ph);
      ai_preview_cache_.store(geo_key, raw_generation_);
      ai_preview_bgra_cache_.invalidate();
    }
    if (std::fabs(ai_preview_exposure_ - 1.0f) > 1e-4f) ctx.stats.ai_preview_exposure = ai_preview_exposure_;
    preview_src = buf_ai_preview_f4_;
    preview_src_w = pw; preview_src_h = ph;
  }

  const uint64_t frame_key = hash_ai_geo_key(
      raw_generation_, raw_.info.is_rgb_input, cam_to_rec2020_active_, ctx.flip_mode, crop, pw, ph,
      uint32_t(std::lround((can_snapshot ? ai_preview_exposure_ : 1.0f) * 10000.0f)), 0u, geo_alu, geo_has_warp);
  if (!can_snapshot || !ai_preview_bgra_cache_.matches(frame_key, raw_generation_)) {
    AiPreviewUniforms pu{preview_src_w, preview_src_h, pw, ph, can_snapshot ? ai_preview_exposure_ : 1.0f, 0, 0, 0};
    bind_dispatch(ctx.enc, pso_ai_preview_bgra_, pw, ph, ctx,
                  {preview_src, prev_buf}, &pu, sizeof(pu));
    if (!flush_wait("ai_preview_bgra")) { ai_preview_bgra_cache_.invalidate(); return false; }
    if (can_snapshot) ai_preview_bgra_cache_.store(frame_key, raw_generation_);
    else ai_preview_bgra_cache_.invalidate();
  }
  out_pw = pw; out_ph = ph; out_bgra = prev_buf; out_frame_key = frame_key;
  return true;
}

bool MetalEngine::compute_ai_mask_into_buf(RenderCtx& ctx, id<MTLBuffer> img_buf, const AiMaskSpec& spec,
                                           float opacity, bool invert_override, const CropParams& crop,
                                           const AShiftLensUniforms* geo_alu, bool geo_has_warp) {
  const double t0 = now_ms();
  const uint32_t w = ctx.work_w, h = ctx.work_h;
  id<MTLBuffer> sensor_img = ai_preview_sensor_frame();
  const uint32_t sensor_w = ctx.full_w, sensor_h = ctx.full_h;
  const bool can_snapshot = (sensor_img != nil) && sensor_w > 0 && sensor_h > 0;
  const simd_float4 crop_v{crop.enabled ? crop.cx : 0.0f, crop.enabled ? crop.cy : 0.0f,
                           crop.enabled ? crop.cw : 1.0f, crop.enabled ? crop.ch : 1.0f};
  auto flush_wait = [&](const char* tag) -> bool {
    flush_cb(queue_, ctx, true, tag);
    if (ctx.failed()) { ctx.err = ctx.sync_err; return false; }
    return true;
  };
  uint32_t pw = 0, ph = 0;
  id<MTLBuffer> prev_buf = nil;
  uint64_t frame_key = 0;
  if (!prepare_ai_mask_preview(ctx, img_buf, crop, geo_alu, geo_has_warp, pw, ph, prev_buf, frame_key)) {
    return false;
  }

  AiMaskRefineUniforms ru{};
  ru.width = w; ru.height = h;
  ru.invert = (spec.invert ^ invert_override) ? 1u : 0u;
  ru.has_box = (spec.has_box && spec.mode == "box") ? 1u : 0u;
  ru.feather = spec.feather;
  ru.opacity = std::clamp(opacity, 0.0f, 1.0f);
  ru.box = simd_float4{spec.box[0], spec.box[1], spec.box[2], spec.box[3]};
  const uint8_t* pbytes = static_cast<const uint8_t*>(prev_buf.contents);

  AiMaskSpec sam_spec = spec;
  sam_spec.invert = false;
  id<MTLBuffer> coarse_buf = nil;
  uint32_t mw = 0, mh = 0;
  std::string backend;
  double ane_ms = 0.0;
  double encoder_ms = 0.0, prompt_ms = 0.0, birefnet_ms = 0.0;
  double disk_load_ms = 0.0;
  bool disk_cache_hit = false, biref_disk_cache_hit = false;
  // WHY: P30-1 — everything encoded so far (demosaic, base colour/spatial work, preview passes) is
  // WHY: independent of the mask, so it is submitted BEFORE the host-blocking CoreML call and the
  // WHY: GPU runs it while the ANE/Neural Engine produces the mask instead of after it. The
  // WHY: deferred wait below is free (the buffer finished long ago) and still error-checked.
  id<MTLCommandBuffer> overlap_cb = ctx.has_work() ? ctx.cb : nil;
  if (overlap_cb != nil) flush_cb(queue_, ctx, false, "ai_mask_overlap");
  const bool mask_ok =
      ane_->compute_ai_mask_f32(pbytes, pw, ph, 1u, sam_spec, coarse_buf, mw, mh,
                                backend, ane_ms, ctx.err, frame_key, &encoder_ms, &prompt_ms,
                                &birefnet_ms, &disk_cache_hit, &biref_disk_cache_hit,
                                &disk_load_ms) && coarse_buf;
  if (overlap_cb != nil) {
    [overlap_cb waitUntilCompleted];
    if (!ctx.failed() && overlap_cb.error) {
      NSString* odesc = overlap_cb.error.localizedDescription;
      const char* otext = (odesc != nil && odesc.UTF8String != nullptr) ? odesc.UTF8String
                                                                       : "unknown Metal error";
      ctx.mark_failed(std::string("Metal command buffer error (ai_mask_overlap): ") + otext);
    }
  }
  if (!mask_ok) {
    if (ctx.err.empty()) ctx.err = "AI mask CoreML inference failed";
    return false;
  }
  if (ctx.failed()) { ctx.err = ctx.sync_err; return false; }

  // WHY: Encode guided refinement directly onto ctx.enc (zero CPU/GPU sync bubble unless host export needs it).
  ru.raw_mask_w = mw; ru.raw_mask_h = mh;
  bind_dispatch(ctx.enc, pso_ai_mask_refine_, w, h, ctx,
                {img_buf, coarse_buf, buf_mask_f32_}, &ru, sizeof(ru));
  ctx.stats.mask_passes += 1;

  const bool need_host_work = (!spec.export_png_path.empty() && spec.export_match_output_size) || !spec.export_overlay_path.empty();
  if (need_host_work && !flush_wait("ai_mask_export")) return false;

  if (!spec.export_png_path.empty()) {
    if (spec.export_match_output_size) {
      std::vector<float> unscaled(size_t(w) * h);
      const float* src_m = static_cast<const float*>(buf_mask_f32_.contents);
      const float inv_op = (ru.opacity > 1e-4f) ? (1.0f / ru.opacity) : 1.0f;
      for (size_t i = 0; i < unscaled.size(); ++i) unscaled[i] = std::clamp(src_m[i] * inv_op, 0.0f, 1.0f);
      if (!export_mask_png16(spec.export_png_path, unscaled.data(), w, h, ctx.err)) return false;
    } else if (can_snapshot) {
      id<MTLBuffer> sensor_mask = [device_ newBufferWithLength:size_t(sensor_w) * sensor_h * sizeof(float)
                                                  options:MTLResourceStorageModeShared];
      AiMaskSensorRefineUniforms su{};
      su.width = sensor_w; su.height = sensor_h; su.src_w = sensor_w; su.src_h = sensor_h;
      su.raw_mask_w = mw; su.raw_mask_h = mh; su.flip_mode = ctx.flip_mode;
      su.invert = ru.invert; su.has_box = ru.has_box; su.has_fg_seed = ru.has_fg_seed;
      su.feather = ru.feather; su.crop = crop_v;
      su.has_geo_warp = (geo_alu && geo_has_warp) ? 1u : 0u;
      float geo_hinv[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
      if (geo_alu && geo_has_warp) {
        const float h_mat[9] = {
            geo_alu->h_row0[0], geo_alu->h_row0[1], geo_alu->h_row0[2],
            geo_alu->h_row1[0], geo_alu->h_row1[1], geo_alu->h_row1[2],
            geo_alu->h_row2[0], geo_alu->h_row2[1], geo_alu->h_row2[2]};
        mat3_inv(h_mat, geo_hinv);
      }
      set_mat3_rows(su.geo_row0, su.geo_row1, su.geo_row2, geo_hinv);
      su.par = geo_alu ? geo_alu->par : 1.0f;
      su.k1 = geo_alu ? geo_alu->k1 : 0.0f; su.k2 = geo_alu ? geo_alu->k2 : 0.0f;
      su.box = ru.box; su.fg_color = ru.fg_color; su.bg_color = ru.bg_color;
      bind_dispatch(ctx.enc, pso_ai_mask_sensor_refine_, sensor_w, sensor_h, ctx,
                    {sensor_img, coarse_buf, sensor_mask}, &su, sizeof(su));
      if (!flush_wait("ai_mask_sensor_refine")) return false;
      ctx.stats.mask_passes += 1;
      if (!export_mask_png16(spec.export_png_path, static_cast<const float*>(sensor_mask.contents),
                              sensor_w, sensor_h, ctx.err)) return false;
    } else {
      if (!flush_wait("ai_mask_fallback_exp")) return false;
      if (!export_mask_png16(spec.export_png_path, static_cast<const float*>(buf_mask_f32_.contents), w, h, ctx.err)) return false;
    }
  }
  if (!spec.export_overlay_path.empty()) {
    const uint32_t ov_w = spec.export_match_output_size ? w : pw;
    const uint32_t ov_h = spec.export_match_output_size ? h : ph;
    if (!export_mask_overlay_image(spec.export_overlay_path, pbytes, pw, ph,
                                   static_cast<const float*>(buf_mask_f32_.contents), w, h, ctx.err, ov_w, ov_h)) return false;
  }
  ctx.stats.used_ane = true; ctx.stats.ane_ms += ane_ms;
  ctx.stats.ai_mask_image_encoder_ms += encoder_ms;
  ctx.stats.ai_mask_prompt_ms += prompt_ms;
  ctx.stats.ai_mask_birefnet_ms += birefnet_ms;
  ctx.stats.ai_mask_disk_load_ms += disk_load_ms;
  ctx.stats.ai_mask_disk_cache_hit = ctx.stats.ai_mask_disk_cache_hit || disk_cache_hit;
  ctx.stats.ai_mask_birefnet_disk_cache_hit =
      ctx.stats.ai_mask_birefnet_disk_cache_hit || biref_disk_cache_hit;
  ctx.stats.ai_mask_ms += (now_ms() - t0); ctx.stats.ai_mask_backend = backend;
  return true;
}

bool MetalEngine::encode_module_mask(RenderCtx& ctx, const PipeState& state, id<MTLBuffer> img_buf,
                                     const ModuleMask& m, const std::string& op_name, int32_t inst,
                                     id<MTLBuffer> dst_mask_buf, bool& out_needs_mask) {
  const bool uses_ai = m.ai.enabled, non_ai = mask_has_non_ai(m);
  out_needs_mask = uses_ai || non_ai;
  if (!out_needs_mask) return true;
  const float op = m.has_blend ? std::clamp(m.blend.opacity / 100.0f, 0.0f, 1.0f) : m.opacity;
  if (uses_ai) {
    AShiftLensUniforms geo{};
    bool need_geo = false, ident_geo = false;
    build_ashift_lens_uniforms(state, raw_, ctx.work_w, ctx.work_h, geo, need_geo, ident_geo);
    if (!compute_ai_mask_into_buf(ctx, img_buf, m.ai, non_ai ? 1.0f : op, non_ai ? false : m.invert,
                                  state.crop, &geo, need_geo && !ident_geo)) return false;
    if (non_ai) {
      ModuleMask drawn_only = m;
      drawn_only.invert = false; drawn_only.opacity = 1.0f;
      if (drawn_only.has_blend) { drawn_only.blend.opacity = 100.0f; drawn_only.blend.mask_combine &= ~1u; }
      encode_mask_f4(ctx, img_buf, buf_mask_drawn_f32_, drawn_only, state.crop);
      CombineAiDrawnMaskUniforms cmu{};
      cmu.width = ctx.work_w; cmu.height = ctx.work_h;
      cmu.combine_op = (m.has_blend && (m.blend.mask_combine & 2u)) ? 0u : 1u;
      if (!m.shapes.empty()) {
        if (m.shapes.front().state & 32u) cmu.combine_op = 2u;
        else if (m.shapes.front().state & 64u) cmu.combine_op = 3u;
      }
      cmu.invert_out = (m.invert || (m.has_blend && (m.blend.mask_combine & 1u))) ? 1u : 0u;
      cmu.opacity = op;
      bind_dispatch(ctx.enc, pso_combine_ai_drawn_mask_, ctx.work_w, ctx.work_h, ctx,
                    {buf_mask_f32_, buf_mask_drawn_f32_, dst_mask_buf}, &cmu, sizeof(cmu));
      ctx.stats.mask_passes += 1;
    }
  } else {
    encode_mask_f4(ctx, img_buf, dst_mask_buf, m, state.crop);
  }
  if (state.export_masks && !state.export_masks_prefix.empty() && !op_name.empty()) {
    flush_cb(queue_, ctx, true, "export_mask");
    if (ctx.failed()) { ctx.err = ctx.sync_err; return false; }
    id<MTLBuffer> mbuf = (uses_ai && !non_ai) ? buf_mask_f32_ : dst_mask_buf;
    std::string merr;
    export_mask_png16(state.export_masks_prefix + "_" + op_name + "_" + std::to_string(inst) + "_mask.png",
                      static_cast<const float*>(mbuf.contents), ctx.work_w, ctx.work_h, merr);
  }
  return true;
}

bool MetalEngine::encode_cached_mask(RenderCtx& ctx, const PipeState& state, id<MTLBuffer> img_buf,
                                     const ModuleMask& m, const char* op_name, int32_t priority,
                                     uint64_t content_hash, bool cache_slot, id<MTLBuffer> cache_buf,
                                     const CacheTag<uint64_t>& cache, CacheTag<uint64_t>& commit,
                                     id<MTLBuffer> __strong& out_mask_buf, bool& out_needs_mask) {
  out_needs_mask = false;
  out_mask_buf = buf_mask_f32_;
  if (!mask_has_active(m)) return true;
  if (cache_slot) {
    out_mask_buf = cache_buf;
    uint64_t mh = hash_mask(m, ctx.work_w, ctx.work_h, ctx.flip_mode, state.crop) ^
                  (mask_needs_pixels(m) ? content_hash : 0ULL);
    if (mh == 0ULL) mh = 1ULL;
    if (cache.matches(mh, raw_generation_)) { out_needs_mask = true; return true; }
    commit.store(mh, raw_generation_);
  }
  return encode_module_mask(ctx, state, img_buf, m, op_name, priority, out_mask_buf, out_needs_mask);
}

}  // namespace bt
