#import "metal/metal_engine_internal.h"

namespace bt {
using namespace me;
void MetalEngine::encode_toneequal_map(RenderCtx& ctx, id<MTLBuffer> src, float boost, float black, float smoothing) {
  SpatialF32Uniforms tu{ctx.work_w, ctx.work_h, te_map_w_, te_map_h_, boost, black, 0.0f, 0.0f};
  bind_dispatch(ctx.enc, pso_te_ext_f4_, te_map_w_, te_map_h_, ctx,
                {src, buf_te_q4_a_}, &tu, sizeof(tu));
  ToneEqUniforms tbu{ctx.work_w, ctx.work_h, te_map_w_, te_map_h_, boost, std::max(0.25f, smoothing), 0.0f, 0.0f};
  bind_dispatch(ctx.enc, pso_te_q4_h_, te_map_w_, te_map_h_, ctx,
                {buf_te_q4_a_, buf_te_q4_b_}, &tbu, sizeof(tbu));
  bind_dispatch(ctx.enc, pso_te_q4_v_, te_map_w_, te_map_h_, ctx,
                {buf_te_q4_b_}, &tbu, sizeof(tbu), {tex_te_q4_});
}


bool MetalEngine::encode_spatial_stages(RenderCtx& ctx, const PipeState& state, uint32_t span) {
  id<MTLBuffer> cur = buf_ping_f4_, nxt = buf_pong_f4_;
  auto swap_io = [&]() { std::swap(cur, nxt); };
  auto dispatch_spatial_io = [&](id<MTLComputePipelineState> pso, const void* udata, size_t ulen,
                                 uint32_t gw = 0, uint32_t gh = 0) {
    bind_dispatch(ctx.enc, pso, gw ? gw : ctx.work_w, gh ? gh : ctx.work_h, ctx, {cur, nxt}, udata, ulen);
    swap_io();
    ctx.stats.spatial_passes += 1;
  };

  // HW: Stage 0 + 1: Pre-Demosaic Bayer + Pure FP32 RCD / X-Trans
  // WHY: P30-1 — span 1 stops after the sensor stage so execute() can hand the ANE its preview
  // WHY: before the base colour chain, and span 2 replays that chain only.
  if (span != 2u && !raw_.info.is_rgb_input) {
    float wb[3] = {
        state.temperature.override_wb ? state.temperature.mul[0] : raw_.info.wb_mul[0],
        state.temperature.override_wb ? state.temperature.mul[1] : raw_.info.wb_mul[1],
        state.temperature.override_wb ? state.temperature.mul[2] : raw_.info.wb_mul[2],
    };
    const bool raw_den = state.ane.raw_denoise.enabled;
    const float raw_den_str = raw_den ? state.ane.raw_denoise.strength : 0.0f;
    const float raw_den_blend = raw_den ? std::clamp(state.ane.raw_denoise.blend, 0.0f, 1.0f) : 0.0f;
    DemosaicKey dkey;
    dkey.wb[0] = wb[0]; dkey.wb[1] = wb[1]; dkey.wb[2] = wb[2];
    dkey.hl = state.highlights.enabled; dkey.raw_denoise = raw_den;
    dkey.raw_denoise_str = raw_den_str; dkey.raw_denoise_blend = raw_den_blend;
    // WHY: the hot-pixel pass rewrites the CFA scratch every time, so it always replays.
    const bool demosaic_dirty = state.hotpixels.enabled || !demosaic_cache_.matches(dkey, raw_generation_);

    if (demosaic_dirty) {
      ai_preview_cache_.invalidate();
      ai_preview_bgra_cache_.invalidate();
      id<MTLBuffer> cfa_source = raw_.raw_buffer;
      const size_t raw_bytes = size_t(raw_.info.raw_width) * raw_.info.raw_height * sizeof(uint16_t);
      if (state.hotpixels.enabled) {
        ensure_buf_opts(device_, buf_raw_denoised_, raw_bytes, MTLResourceStorageModeShared);
        HotPixelsUniforms hpu{raw_.info.raw_width, raw_.info.raw_height, state.hotpixels.threshold, state.hotpixels.strength};
        bind_dispatch(ctx.enc, pso_hotpixels_u16_, raw_.info.raw_width, raw_.info.raw_height,
                      ctx, {cfa_source, buf_raw_denoised_}, &hpu, sizeof(hpu));
        cfa_source = buf_raw_denoised_;
      }
      if (raw_den) {
        id<MTLBuffer> shared_in = raw_.raw_buffer;
        if (cfa_source != raw_.raw_buffer || shared_in.storageMode != MTLStorageModeShared) {
          shared_in = [device_ newBufferWithLength:raw_bytes options:MTLResourceStorageModeShared];
          [ctx.enc endEncoding];
          id<MTLBlitCommandEncoder> bl = [ctx.cb blitCommandEncoder];
          [bl copyFromBuffer:cfa_source sourceOffset:0 toBuffer:shared_in destinationOffset:0 size:raw_bytes];
          [bl endEncoding];
          ctx.mark_work_encoded();
          ctx.enc = nil;
          flush_cb(queue_, ctx, true, "ai_raw_denoise");
          if (ctx.failed()) { ctx.err = ctx.sync_err; return false; }
        }
        ensure_buf_opts(device_, buf_raw_denoised_, raw_bytes, MTLResourceStorageModeShared);
        if (buf_raw_denoised_ == cfa_source && cfa_source != raw_.raw_buffer) {
          buf_raw_denoised_ = [device_ newBufferWithLength:raw_bytes options:MTLResourceStorageModeShared];
        }
        RawImageInfo eff_info = raw_.info;
        if (state.rawprepare.override_levels) {
          for (int i = 0; i < 4; ++i) eff_info.black[i] = state.rawprepare.black[i];
          eff_info.white = state.rawprepare.white;
        }
        std::string ansel_bk; double ansel_ms = 0.0;
        if (!neural_->run_ansel_raw_denoise_u16(
                static_cast<const uint16_t*>(shared_in.contents),
                static_cast<uint16_t*>(buf_raw_denoised_.contents),
                raw_.info.raw_width, raw_.info.raw_height, eff_info,
                state.ane.raw_denoise, ansel_bk, ansel_ms, ctx.err)) return false;
        cfa_source = buf_raw_denoised_;
        ctx.stats.used_ane = true; ctx.stats.ane_ms += ansel_ms; ctx.stats.ai_raw_denoise_ms += ansel_ms;
        ctx.stats.ai_raw_denoise_backend = ansel_bk;
        const float raw_iso = raw_.info.iso > 1.0f ? raw_.info.iso : 0.0f;
        ctx.stats.ai_raw_denoise_iso = raw_iso;
        const float iso_eff = raw_iso > 1.0f ? raw_iso : 1600.0f;
        const float eff_s = std::clamp(state.ane.raw_denoise.strength, 0.0f, 1.0f);
        ctx.stats.ai_raw_denoise_sigma_q =
            (eff_s <= 1e-6f) ? 0.0f : (0.0065f * std::sqrt(std::max(iso_eff, 160.0f) / 160.0f) * eff_s);
      }

      const float* blk = state.rawprepare.override_levels ? state.rawprepare.black : raw_.info.black;
      const float rcd_inv = 1.0f / std::max(1.0f, std::max({wb[0], wb[1], wb[2]}));
      const float white_lv = state.rawprepare.override_levels ? state.rawprepare.white : raw_.info.white;
      if (raw_.info.is_xtrans) {
        XTransPrepUniforms xtu{
            raw_.info.raw_width, raw_.info.raw_height, raw_.info.crop_left + ctx.rp_l, raw_.info.crop_top + ctx.rp_t,
            ctx.full_w, ctx.full_h, state.highlights.enabled ? 1u : 0u, 0u,
            simd_float4{blk[0], blk[1], blk[2], blk[3]}, simd_float4{wb[0], wb[1], wb[2], 1.0f},
            white_lv, state.highlights.clip, rcd_inv, 0.0f, {}, {}};
        for (int y = 0; y < 6; ++y)
          for (int x = 0; x < 6; ++x) xtu.xtrans[y * 6 + x] = raw_.info.xtrans[y][x];
        bind_dispatch(ctx.enc, pso_xtrans_f4_, ctx.full_w, ctx.full_h, ctx,
                      {cfa_source, buf_demosaic_f4_}, &xtu, sizeof(xtu));
      } else {
        RawPrepFP32Uniforms rpu{
            raw_.info.raw_width, raw_.info.raw_height, raw_.info.crop_left + ctx.rp_l, raw_.info.crop_top + ctx.rp_t,
            ctx.full_w, ctx.full_h, uint32_t(raw_.info.cfa), state.highlights.enabled ? 1u : 0u,
            simd_float4{blk[0], blk[1], blk[2], blk[3]}, simd_float4{wb[0], wb[1], wb[2], 1.0f},
            white_lv, state.highlights.clip, rcd_inv, 0.0f};
        bind_dispatch(ctx.enc, pso_rcd_f4_, ctx.full_w, ctx.full_h, ctx,
                      {cfa_source, buf_demosaic_f4_}, &rpu, sizeof(rpu), {}, nil, 16, 8);
      }
      ctx.stats.spatial_passes += 1;
      ctx.commit.demosaic.store(dkey, raw_generation_);
    }
  }
  if (span == 1u) return true;

  // HW: Stage 2: EXIF Flip + Crop + Scale (tiled coalesced transpose when 90-deg uncropped 1:1)
  const bool fast_transpose = (ctx.fcu_aa_mode == 0u) && (ctx.flip_mode == 5u || ctx.flip_mode == 6u) &&
                              !state.crop.enabled && (ctx.work_w == ctx.full_h && ctx.work_h == ctx.full_w);
  const bool identity_flip = (ctx.fcu_aa_mode == 0u) && ctx.flip_mode == 0u && !state.crop.enabled &&
                             ctx.work_w == ctx.full_w && ctx.work_h == ctx.full_h;
  const bool denoise_stage = state.denoiseprofile.enabled || state.nlmeans.enabled;
  const bool geometry_stage = state.ashift.enabled || state.lens.enabled || state.lens.auto_lens ||
                              state.scalepixels.enabled;
  const bool retouch_stage = state.retouch.enabled && !state.retouch.spots.empty();
  // WHY: P30-1 — with nothing between the crop/transpose and the denoise, the denoise kernel reads
  // WHY: the demosaic/RGB source itself (u.param0 carries the flip mode and its own tile is the
  // WHY: only halo needed), so the 387.8 MB 24 MP plane between the two passes never leaves memory
  // WHY: and one threadgroup-tiled dispatch replaces two.
  const bool fuse_transpose_denoise =
      (fast_transpose || identity_flip) && denoise_stage && !geometry_stage && !retouch_stage;
  if (!fuse_transpose_denoise) {
    FlipCropUniforms fcu{ctx.full_w, ctx.full_h, ctx.work_w, ctx.work_h, ctx.flip_mode, ctx.fcu_aa_mode,
                         state.crop.enabled ? state.crop.cx : 0.0f, state.crop.enabled ? state.crop.cy : 0.0f,
                         state.crop.enabled ? state.crop.cw : 1.0f, state.crop.enabled ? state.crop.ch : 1.0f};
    id<MTLBuffer> src_full = raw_.info.is_rgb_input ? raw_.raw_buffer : buf_demosaic_f4_;
    bind_dispatch(ctx.enc, fast_transpose ? pso_flip_transpose_f4_ : pso_flip_crop_f4_, ctx.work_w, ctx.work_h,
                  ctx, {src_full, cur}, &fcu, sizeof(fcu));
  }

  // HW: Stage 2.5: Geometry & Lens
  if (state.ashift.enabled || state.lens.enabled || state.lens.auto_lens || state.scalepixels.enabled) {
    AShiftLensUniforms alu{};
    bool need_geo = false, ident_geo = false;
    build_ashift_lens_uniforms(state, raw_, ctx.work_w, ctx.work_h, alu, need_geo, ident_geo);
    if (need_geo) dispatch_spatial_io(pso_ashift_lens_f4_, &alu, sizeof(alu));
    if (alu.lens_sharpness > 1e-4f) {
      LensSharpUniforms lsu{ctx.work_w, ctx.work_h, std::clamp(alu.lens_sharpness, 0.0f, 1.5f), 0.0f};
      bind_dispatch(ctx.enc, pso_lens_blur_h_f4_, ctx.work_w, ctx.work_h, ctx,
                    {cur, buf_orig_f4_}, &lsu, sizeof(lsu));
      bind_dispatch(ctx.enc, pso_lens_sharp_v_f4_, ctx.work_w, ctx.work_h, ctx,
                    {cur, buf_orig_f4_, nxt}, &lsu, sizeof(lsu));
      swap_io();
      ctx.stats.spatial_passes += 2;
    }
  }

  // WHY: P18 Track A — non-destructive retouch right after geometry/flip/crop/lens and
  // WHY: BEFORE the spatial cache swap, so spot heal/clone/PatchMatch are cached across
  // WHY: 120 Hz color scrubs (0.0 ms per-scrub retouch overhead).
  if (state.retouch.enabled && !state.retouch.spots.empty()) {
    if (!encode_retouch_stage(ctx, state, cur, nxt)) return false;
  }

  if (denoise_stage) {
    const float str = state.denoiseprofile.enabled ? state.denoiseprofile.strength : (state.nlmeans.strength * 0.02f);
    if (fuse_transpose_denoise) {
      SpatialF32Uniforms du{ctx.work_w, ctx.work_h, uint32_t(ctx.flip_mode), 0u,
                            0.002f * std::max(str, 0.1f), 0.0025f * str, 0.0015f * str, 0.0f};
      id<MTLBuffer> src_full = raw_.info.is_rgb_input ? raw_.raw_buffer : buf_demosaic_f4_;
      bind_dispatch(ctx.enc, pso_denoise_f4_, ctx.work_w, ctx.work_h, ctx, {src_full, nxt}, &du, sizeof(du));
      swap_io();
      ctx.stats.spatial_passes += 1;
    } else {
      SpatialF32Uniforms du{ctx.work_w, ctx.work_h, 0u, 0u, 0.002f * std::max(str, 0.1f), 0.0025f * str, 0.0015f * str, 0.0f};
      dispatch_spatial_io(pso_denoise_f4_, &du, sizeof(du));
    }
  }
  if (state.cacorrectrgb.enabled || state.cacorrect.enabled) {
    CaCorrectRgbUniforms cau{ctx.work_w, ctx.work_h, state.cacorrectrgb.enabled ? state.cacorrectrgb.radius : 4.0f,
                             state.cacorrectrgb.enabled ? state.cacorrectrgb.strength : 0.75f};
    dispatch_spatial_io(pso_cacorrect_rgb_f4_, &cau, sizeof(cau));
  }
  if (state.hazeremoval.enabled) {
    HazeUniforms hu{ctx.work_w, ctx.work_h, state.hazeremoval.strength, state.hazeremoval.distance,
                    simd_float4{0.95f, 0.95f, 0.98f, 1.0f}};
    dispatch_spatial_io(pso_hazeremoval_f4_, &hu, sizeof(hu));
  }
  if (state.diffuse.enabled) {
    const int passes = std::max(1, (state.diffuse.iterations + 1) / 2);
    bool d_needs_mask = false;
    if (!encode_module_mask(ctx, state, cur, state.diffuse.mask, "", 0, buf_mask_f32_, d_needs_mask)) return false;
    SpatialF32Uniforms du{ctx.work_w, ctx.work_h, d_needs_mask ? 1u : 0u, 0u,
                          state.diffuse.sharpness, state.diffuse.speed, state.diffuse.anisotropy, 0.0f};
    for (int p = 0; p < passes; ++p) {
      bind_dispatch(ctx.enc, pso_diffuse_f4_, ctx.work_w, ctx.work_h, ctx,
                    {cur, nxt}, &du, sizeof(du), {}, buf_mask_f32_);
      swap_io();
      ctx.stats.spatial_passes += 1;
    }
  }

  auto run_lc = [&](uint32_t mode, uint32_t rad, float f0, float f1, float f2, float f3) {
    LocalContrastUniforms lcu{ctx.work_w, ctx.work_h, mode, rad, f0, f1, f2, f3};
    dispatch_spatial_io(pso_local_contrast_f4_, &lcu, sizeof(lcu));
  };
  if (state.contrastntexture.enabled) run_lc(0, 4, state.contrastntexture.gain_coarse, state.contrastntexture.gain_medium, state.contrastntexture.gain_fine, 0.04f);
  if (state.bilat.enabled) {
    // WHY: P29-C — the fused tiled kernel keeps the 56 row-filter rows
    // WHY: (kTileH + 2rs) of each tile column in threadgroup memory and walks its
    // WHY: row slice in 32-row chunks, so a 24 MP frame reads src once and writes
    // WHY: dst once instead of staging a 387.8 MB full-resolution plane between
    // WHY: two passes. u.mode > 2 selects the fused path; the separable filter is
    // WHY: still two logical passes, hence the unchanged pass accounting.
    LocalContrastUniforms lcu{ctx.work_w, ctx.work_h, 3u, uint32_t(std::clamp(state.bilat.mode, 1, 2)),
                              state.bilat.detail, state.bilat.midtone, state.bilat.sigma_r, state.bilat.sigma_s};
    // HW: 32x16 threadgroups; the kernel derives its chunk count from the grid's y
    // HW: extent, so the host only picks how many row blocks to spend (1024 rows
    // HW: each). The tile ring lives in threadgroup memory: no staging plane bound.
    const uint32_t blocks_y = std::max<uint32_t>(1u, (ctx.work_h + 1023u) / 1024u);
    bind_dispatch(ctx.enc, pso_bilat_f4_, ctx.work_w, blocks_y * 16u, ctx, {cur, cur, nxt}, &lcu,
                  sizeof(lcu), {}, nil, 32u, 16u);
    swap_io();
    ctx.stats.spatial_passes += 2;
  }
  if (state.sharpen.enabled) run_lc(2, uint32_t(std::max(1.0f, state.sharpen.radius)), state.sharpen.amount, state.sharpen.threshold, 0, 0.08f);
  if (state.highpass.enabled) run_lc(3, 3, state.highpass.contrast * 0.02f, 0, 0, 0.08f);
  if (state.lowpass.enabled) run_lc(4, uint32_t(std::clamp(state.lowpass.radius * 0.4f, 1.0f, 6.0f)), state.lowpass.contrast, state.lowpass.brightness, 0, 0.25f);
  if (state.soften.enabled) run_lc(5, 4, state.soften.amount * 0.01f, 0, 0, 0.2f);
  if (state.blurs.enabled || state.censorize.enabled) {
    BlurCensorUniforms bcu{};
    bcu.width = ctx.work_w; bcu.height = ctx.work_h; bcu.opacity = 1.0f;
    if (state.censorize.enabled) {
      bcu.mode = 2u; bcu.pixelate = state.censorize.pixelate;
      const bool cm = state.censorize.mask.enabled && !state.censorize.mask.shapes.empty();
      if (cm) encode_mask_f4(ctx, cur, buf_mask_f32_, state.censorize.mask, state.crop);
      bcu.has_mask = cm ? 1u : 0u;
    } else {
      bcu.mode = (state.blurs.type == 1) ? 1u : 0u;
      bcu.radius = uint32_t(std::clamp(state.blurs.radius, 1, 12));
      bcu.angle_rad = state.blurs.angle * 3.14159265f / 180.0f;
    }
    bind_dispatch(ctx.enc, pso_blurs_censor_f4_, ctx.work_w, ctx.work_h, ctx,
                  {cur, nxt, bcu.has_mask ? buf_mask_f32_ : buf_dummy_f32_}, &bcu, sizeof(bcu));
    swap_io();
    ctx.stats.spatial_passes += 1;
  }

  // WHY: Zero-blit buffer-handle swap into buf_spatial_cache_f4_!
  if (cur == buf_ping_f4_) std::swap(buf_ping_f4_, buf_spatial_cache_f4_);
  else if (cur == buf_pong_f4_) std::swap(buf_pong_f4_, buf_spatial_cache_f4_);
  ctx.commit.spatial.store(ctx.sh, raw_generation_);
  return true;
}

}  // namespace bt
