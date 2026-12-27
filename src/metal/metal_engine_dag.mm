#import "metal/metal_engine_internal.h"

namespace bt {
using namespace me;
bool MetalEngine::encode_layer_dag(RenderCtx& ctx, const PipeState& state,
                                   id<MTLBuffer> __strong& cur, id<MTLBuffer> __strong& nxt,
                                   uint64_t content_hash) {
  (void)content_hash;
  auto advance = [&]() {
    cur = nxt;
    nxt = (cur == buf_ping_f4_) ? buf_pong_f4_ : buf_ping_f4_;
  };
  LayerDagPackContext pctx;
  pctx.width = ctx.work_w;
  pctx.height = ctx.work_h;
  pctx.flip_mode = ctx.flip_mode;
  pctx.crop_cx = state.crop.enabled ? state.crop.cx : 0.0f;
  pctx.crop_cy = state.crop.enabled ? state.crop.cy : 0.0f;
  pctx.crop_cw = state.crop.enabled ? state.crop.cw : 1.0f;
  pctx.crop_ch = state.crop.enabled ? state.crop.ch : 1.0f;
  LayerDagPacked packed;
  std::string perr;
  if (!layer_dag_pack_gpu(state.layers, pctx, packed, perr)) {
    ctx.err = "Layer DAG packing failed: " + perr;
    return false;
  }
  const size_t npix = size_t(ctx.work_w) * ctx.work_h;
  auto upload = [&](id<MTLBuffer> __strong& buf, const void* src, size_t bytes) -> bool {
    if (bytes == 0u) return true;
    ensure_buf_opts(device_, buf, bytes, MTLResourceStorageModeShared);
    if (!buf) return false;
    std::memcpy(buf.contents, src, bytes);
    return true;
  };
  constexpr size_t kMaxGroup = 16u;
  constexpr uint32_t kMaxSlots = 8u;
  constexpr size_t kAlign = 256u;
  struct LayerGroup {
    size_t start = 0;
    size_t count = 0;
    bool is_lut3d = false;
    size_t layer_offset = 0;
    size_t mask_offset = 0;
  };
  std::vector<LayerGroup> groups;
  groups.reserve(packed.layers.size());
  size_t total_layer_bytes = 0u;
  size_t total_mask_bytes = 0u;
  {
    auto align_up = [](size_t v) { return (v + kAlign - 1u) & ~(kAlign - 1u); };
    auto push_group = [&](size_t start, size_t count, bool is_lut3d) {
      LayerGroup g;
      g.start = start;
      g.count = count;
      g.is_lut3d = is_lut3d;
      g.layer_offset = align_up(total_layer_bytes);
      total_layer_bytes = g.layer_offset + count * sizeof(LayerGpuLayer);
      g.mask_offset = align_up(total_mask_bytes);
      total_mask_bytes = g.mask_offset + count * sizeof(MaskEvalUniforms);
      groups.push_back(g);
    };
    size_t i = 0;
    while (i < packed.layers.size()) {
      if (packed.layers[i].op == uint32_t(LAYER_OP_LUT3D)) {
        push_group(i, 1u, true);
        ++i;
        continue;
      }
      size_t j = i;
      uint32_t buffered = 0u;
      while (j < packed.layers.size() && (j - i) < kMaxGroup) {
        if (packed.layers[j].op == uint32_t(LAYER_OP_LUT3D)) break;
        const bool needs_buf = (packed.layers[j].flags & LAYER_FLAG_MASK_BUFFER) != 0u;
        if (needs_buf && buffered >= kMaxSlots) break;
        if (needs_buf) packed.layers[j].mask_slot = buffered++;
        ++j;
      }
      push_group(i, j - i, false);
      i = j;
    }
  }
  // SAFETY: full aligned slabs are allocated once before any dispatch so ensure_buf_opts
  // SAFETY: never reallocates a buffer an earlier group in this command buffer still binds.
  ensure_buf_opts(device_, buf_layer_dag_layers_, total_layer_bytes, MTLResourceStorageModeShared);
  ensure_buf_opts(device_, buf_layer_dag_masks_, total_mask_bytes, MTLResourceStorageModeShared);
  if (total_layer_bytes > 0u && !buf_layer_dag_layers_) {
    ctx.err = "Failed to allocate layer DAG uniforms";
    return false;
  }
  if (total_mask_bytes > 0u && !buf_layer_dag_masks_) {
    ctx.err = "Failed to allocate layer DAG uniforms";
    return false;
  }
  // HW: shared shape/vertex/curve-LUT/shape-aux arrays use global offsets from LayerGpuLayer,
  // HW: so they are uploaded exactly once for the whole stack.
  if (!packed.shapes.empty() &&
      !upload(buf_layer_dag_shapes_, packed.shapes.data(), packed.shapes.size() * sizeof(MaskShapeF32))) {
    ctx.err = "Failed to upload layer DAG mask shapes";
    return false;
  }
  if (!packed.vertices.empty() &&
      !upload(buf_layer_dag_verts_, packed.vertices.data(), packed.vertices.size() * sizeof(float))) {
    ctx.err = "Failed to upload layer DAG mask vertices";
    return false;
  }
  if (!packed.curve_luts.empty() &&
      !upload(buf_layer_dag_lut_, packed.curve_luts.data(), packed.curve_luts.size() * sizeof(float))) {
    ctx.err = "Failed to upload layer DAG curve LUT";
    return false;
  }
  if (!packed.shape_aux.empty() &&
      !upload(buf_layer_dag_shape_aux_, packed.shape_aux.data(), packed.shape_aux.size() * sizeof(float))) {
    ctx.err = "Failed to upload layer DAG mask shape aux";
    return false;
  }
  for (const LayerGroup& g : groups) {
    if (g.is_lut3d) {
      const LayerInstance& li = state.layers[size_t(packed.source_index[g.start])];
      Lut3DParams lp = li.lut3d;
      lp.enabled = true;
      if (!ensure_lut3d(lp, ctx.err)) return false;
      if (lut3d_cache_.tex != nil) {
        bool lm = false;
        if (layer_dag_mask_active(li.mask)) {
          if (!encode_module_mask(ctx, state, cur, li.mask, "lut3d", li.priority, buf_mask_f32_, lm)) return false;
        }
        const float opacity = li.mask.has_blend ? std::clamp(li.mask.blend.opacity / 100.0f, 0.0f, 1.0f) : 1.0f;
        Lut3DUniforms lu{uint32_t(ctx.work_w), uint32_t(ctx.work_h), uint32_t(li.lut3d.colorspace),
                         lm ? 1u : 0u, opacity, 0.0f, 0.0f, 0.0f,
                         simd_float4{lut3d_cache_.dom_min[0], lut3d_cache_.dom_min[1], lut3d_cache_.dom_min[2], 0.0f},
                         simd_float4{lut3d_cache_.dom_max[0], lut3d_cache_.dom_max[1], lut3d_cache_.dom_max[2], 0.0f}};
        bind_dispatch(ctx.enc, pso_lut3d_f4_, ctx.work_w, ctx.work_h, ctx,
                      {cur, nxt, lm ? buf_mask_f32_ : buf_dummy_f32_}, &lu, sizeof(lu), {lut3d_cache_.tex});
        advance();
      }
      continue;
    }
    // SAFETY: buf_layer_dag_mask_slots_[0..7] and the shared mask intermediates are written
    // SAFETY: only by GPU compute dispatches inside this single serial compute encoder, so
    // SAFETY: slot reuse across groups keeps each mask encode -> layer_dag pair ordered.
    // SAFETY: no CPU memcpy targets those buffers between dispatches in this command buffer.
    for (size_t k = g.start; k < g.start + g.count; ++k) {
      if ((packed.layers[k].flags & LAYER_FLAG_MASK_BUFFER) == 0u) continue;
      const uint32_t slot = packed.layers[k].mask_slot;
      ensure_buf_opts(device_, buf_layer_dag_mask_slots_[slot], npix * sizeof(float), MTLResourceStorageModeShared);
      if (!buf_layer_dag_mask_slots_[slot]) {
        ctx.err = "Failed to allocate layer DAG mask buffer";
        return false;
      }
      const LayerInstance& li = state.layers[size_t(packed.source_index[k])];
      bool needs = false;
      if (!encode_module_mask(ctx, state, cur, li.mask, li.op, li.priority,
                              buf_layer_dag_mask_slots_[slot], needs))
        return false;
      if (!needs) packed.layers[k].flags &= ~uint32_t(LAYER_FLAG_MASKED);
    }
    // SAFETY: [cb commit] defers GPU reads until later, so a CPU memcpy into a shared
    // SAFETY: MTLBuffer must never overwrite bytes an earlier group still binds; each group
    // SAFETY: writes only its own disjoint 256-byte-aligned slice once before its dispatch.
    std::memcpy(static_cast<uint8_t*>(buf_layer_dag_layers_.contents) + g.layer_offset,
                packed.layers.data() + g.start, g.count * sizeof(LayerGpuLayer));
    std::memcpy(static_cast<uint8_t*>(buf_layer_dag_masks_.contents) + g.mask_offset,
                packed.masks.data() + g.start, g.count * sizeof(MaskEvalUniforms));
    LayerDagUniforms h{uint32_t(ctx.work_w), uint32_t(ctx.work_h), uint32_t(g.count), ctx.flip_mode,
                       pctx.crop_cx, pctx.crop_cy, pctx.crop_cw, pctx.crop_ch, 0u, 0u, 0u, 0u};
    [ctx.enc setBuffer:cur offset:0 atIndex:0];
    [ctx.enc setBuffer:nxt offset:0 atIndex:1];
    [ctx.enc setBytes:&h length:sizeof(h) atIndex:2];
    [ctx.enc setBuffer:buf_layer_dag_layers_ offset:g.layer_offset atIndex:3];
    [ctx.enc setBuffer:buf_layer_dag_masks_ offset:g.mask_offset atIndex:4];
    [ctx.enc setBuffer:(packed.shapes.empty() ? buf_dummy_f32_ : buf_layer_dag_shapes_) offset:0 atIndex:5];
    [ctx.enc setBuffer:(packed.vertices.empty() ? buf_dummy_f32_ : buf_layer_dag_verts_) offset:0 atIndex:6];
    [ctx.enc setBuffer:(packed.curve_luts.empty() ? buf_dummy_f32_ : buf_layer_dag_lut_) offset:0 atIndex:7];
    for (uint32_t s = 0; s < kMaxSlots; ++s) {
      id<MTLBuffer> mb = buf_layer_dag_mask_slots_[s] != nil ? buf_layer_dag_mask_slots_[s] : buf_dummy_f32_;
      [ctx.enc setBuffer:mb offset:0 atIndex:(8 + s)];
    }
    [ctx.enc setBuffer:(packed.shape_aux.empty() ? buf_dummy_f32_ : buf_layer_dag_shape_aux_) offset:0 atIndex:16];
    dispatch_2d(ctx.enc, pso_layer_dag_f4_, ctx.work_w, ctx.work_h);
    ctx.mark_work_encoded();
    ctx.stats.dispatch_count += 1u;
    if (ctx.fusion_allowed) ctx.stats.fused_ops_count += uint32_t(g.count);
    advance();
  }
  return true;
}

bool MetalEngine::encode_layer_dag_finish(RenderCtx& ctx, const PipeState& state,
                                          const FusedPointwiseUniforms& fu, uint32_t sbits,
                                          bool pack_16bit, id<MTLBuffer> target_out,
                                          id<MTLBuffer> src_img) {
  LayerDagPackContext pctx;
  pctx.width = ctx.work_w;
  pctx.height = ctx.work_h;
  pctx.flip_mode = ctx.flip_mode;
  pctx.crop_cx = state.crop.enabled ? state.crop.cx : 0.0f;
  pctx.crop_cy = state.crop.enabled ? state.crop.cy : 0.0f;
  pctx.crop_cw = state.crop.enabled ? state.crop.cw : 1.0f;
  pctx.crop_ch = state.crop.enabled ? state.crop.ch : 1.0f;
  LayerDagPacked packed;
  std::string perr;
  if (!layer_dag_pack_gpu(state.layers, pctx, packed, perr)) {
    ctx.err = "Layer DAG packing failed: " + perr;
    return false;
  }
  if (packed.layers.empty() || packed.layers.size() > 16u) {
    ctx.err = "Layer DAG single-pass group must hold 1..16 enabled layers";
    return false;
  }
  for (const auto& l : packed.layers) {
    if (l.op == uint32_t(LAYER_OP_LUT3D) || (l.flags & LAYER_FLAG_MASK_BUFFER) != 0u) {
      ctx.err = "Layer DAG single-pass received a layer that needs the multi-pass path";
      return false;
    }
  }
  auto upload = [&](id<MTLBuffer> __strong& buf, const void* src, size_t bytes) -> bool {
    if (bytes == 0u) return true;
    ensure_buf_opts(device_, buf, bytes, MTLResourceStorageModeShared);
    if (!buf) return false;
    std::memcpy(buf.contents, src, bytes);
    return true;
  };
  if (!upload(buf_layer_dag_layers_, packed.layers.data(), packed.layers.size() * sizeof(LayerGpuLayer)) ||
      !upload(buf_layer_dag_masks_, packed.masks.data(), packed.masks.size() * sizeof(MaskEvalUniforms))) {
    ctx.err = "Failed to upload layer DAG uniforms";
    return false;
  }
  if (!packed.shapes.empty() &&
      !upload(buf_layer_dag_shapes_, packed.shapes.data(), packed.shapes.size() * sizeof(MaskShapeF32))) {
    ctx.err = "Failed to upload layer DAG mask shapes";
    return false;
  }
  if (!packed.vertices.empty() &&
      !upload(buf_layer_dag_verts_, packed.vertices.data(), packed.vertices.size() * sizeof(float))) {
    ctx.err = "Failed to upload layer DAG mask vertices";
    return false;
  }
  if (!packed.curve_luts.empty() &&
      !upload(buf_layer_dag_lut_, packed.curve_luts.data(), packed.curve_luts.size() * sizeof(float))) {
    ctx.err = "Failed to upload layer DAG curve LUT";
    return false;
  }
  if (!packed.shape_aux.empty() &&
      !upload(buf_layer_dag_shape_aux_, packed.shape_aux.data(), packed.shape_aux.size() * sizeof(float))) {
    ctx.err = "Failed to upload layer DAG mask shape aux";
    return false;
  }
  uint32_t flags = 0u;
  if ((sbits & STAGE_COLORIN) != 0u) flags |= LAYER_DAG_FLAG_COLORIN;
  flags |= pack_16bit ? LAYER_DAG_FINISH_PACK16 : LAYER_DAG_FINISH_PACK8;
  LayerDagUniforms h{uint32_t(ctx.work_w), uint32_t(ctx.work_h), uint32_t(packed.layers.size()),
                     ctx.flip_mode, pctx.crop_cx, pctx.crop_cy, pctx.crop_cw, pctx.crop_ch,
                     flags, uint32_t(sbits & ~uint32_t(STAGE_COLORIN)), 0u, 0u};
  [ctx.enc setBuffer:src_img offset:0 atIndex:0];
  [ctx.enc setBuffer:target_out offset:0 atIndex:1];
  [ctx.enc setBytes:&h length:sizeof(h) atIndex:2];
  [ctx.enc setBuffer:buf_layer_dag_layers_ offset:0 atIndex:3];
  [ctx.enc setBuffer:buf_layer_dag_masks_ offset:0 atIndex:4];
  [ctx.enc setBuffer:(packed.shapes.empty() ? buf_dummy_f32_ : buf_layer_dag_shapes_) offset:0 atIndex:5];
  [ctx.enc setBuffer:(packed.vertices.empty() ? buf_dummy_f32_ : buf_layer_dag_verts_) offset:0 atIndex:6];
  [ctx.enc setBuffer:(packed.curve_luts.empty() ? buf_dummy_f32_ : buf_layer_dag_lut_) offset:0 atIndex:7];
  for (uint32_t s = 0; s < 8u; ++s) [ctx.enc setBuffer:buf_dummy_f32_ offset:0 atIndex:(8 + s)];
  [ctx.enc setBytes:&fu length:sizeof(fu) atIndex:16];
  [ctx.enc setBuffer:(dng_has_hsm_ && buf_dng_hsm_f4_ ? buf_dng_hsm_f4_ : buf_dummy_f32_) offset:0 atIndex:17];
  [ctx.enc setBuffer:(dng_has_look_ && buf_dng_look_f4_ ? buf_dng_look_f4_ : buf_dummy_f32_) offset:0 atIndex:18];
  [ctx.enc setBuffer:(dng_has_tc_ && buf_dng_tc_f32_ ? buf_dng_tc_f32_ : buf_dummy_f32_) offset:0 atIndex:19];
  [ctx.enc setBuffer:buf_audit_ offset:0 atIndex:20];
  [ctx.enc setBuffer:(packed.shape_aux.empty() ? buf_dummy_f32_ : buf_layer_dag_shape_aux_) offset:0 atIndex:21];
  [ctx.enc setTexture:tex_layer_dummy_ atIndex:1];
  dispatch_2d(ctx.enc, pso_layer_dag_finish_f4_, ctx.work_w, ctx.work_h);
  ctx.mark_work_encoded();
  ctx.stats.dispatch_count += 1u;
  if (ctx.fusion_allowed && packed.layers.size() > 1u) {
    ctx.stats.fused_ops_count += uint32_t(packed.layers.size());
  }
  return true;
}

bool MetalEngine::encode_pointwise_segment(RenderCtx& ctx, uint32_t sbits, uint32_t mbits,
                                           const FusedPointwiseUniforms& fu,
                                           id<MTLBuffer> __strong& cur, id<MTLBuffer> __strong& nxt,
                                           id<MTLBuffer> custom_dst, id<MTLTexture> drawable_tex,
                                           id<MTLBuffer> exp_mask, id<MTLBuffer> cb_mask, bool advance_after) {
  constexpr uint32_t kOutMask = STAGE_COLOROUT_PACK16 | STAGE_COLOROUT_PACK8 | STAGE_COLOROUT_BLIT;
  const uint32_t out_mode_bit = sbits & kOutMask, pw_bits = sbits & ~out_mode_bit;
  auto advance_io = [&]() { cur = nxt; nxt = (cur == buf_ping_f4_) ? buf_pong_f4_ : buf_ping_f4_; };
  auto bind_and_dispatch = [&](id<MTLComputePipelineState> pso, id<MTLBuffer> src, id<MTLBuffer> dst,
                               id<MTLBuffer> m_exp, id<MTLBuffer> m_cb, bool bind_dng, bool use_drawable) {
    [ctx.enc setBuffer:src offset:0 atIndex:0];
    [ctx.enc setBuffer:dst offset:0 atIndex:1];
    [ctx.enc setBytes:&fu length:sizeof(fu) atIndex:2];
    [ctx.enc setBuffer:m_exp offset:0 atIndex:3];
    [ctx.enc setBuffer:m_cb offset:0 atIndex:4];
    [ctx.enc setBuffer:buf_audit_ offset:0 atIndex:5];
    [ctx.enc setBuffer:(bind_dng && dng_has_hsm_ ? buf_dng_hsm_f4_ : buf_dummy_f32_) offset:0 atIndex:6];
    [ctx.enc setBuffer:(bind_dng && dng_has_look_ ? buf_dng_look_f4_ : buf_dummy_f32_) offset:0 atIndex:7];
    [ctx.enc setBuffer:(bind_dng && dng_has_tc_ ? buf_dng_tc_f32_ : buf_dummy_f32_) offset:0 atIndex:8];
    // WHY: P18 Track B — Pro Color Engine bindings (spline LUT, per-op masks,
    // WHY: halation/bloom quarter-res pyramids); the function constants gate use.
    [ctx.enc setBuffer:(pc_bind_lut_ ? pc_bind_lut_ : buf_dummy_f32_) offset:0 atIndex:9];
    [ctx.enc setBuffer:(pc_bind_mask_curves_ ? pc_bind_mask_curves_ : buf_dummy_f32_) offset:0 atIndex:10];
    [ctx.enc setBuffer:(pc_bind_mask_slice_ ? pc_bind_mask_slice_ : buf_dummy_f32_) offset:0 atIndex:11];
    [ctx.enc setBuffer:(pc_bind_mask_skin_ ? pc_bind_mask_skin_ : buf_dummy_f32_) offset:0 atIndex:12];
    [ctx.enc setBuffer:(pc_bind_hal_q4_ ? pc_bind_hal_q4_ : buf_dummy_f32_) offset:0 atIndex:13];
    [ctx.enc setBuffer:(pc_bind_bloom_q4_ ? pc_bind_bloom_q4_ : buf_dummy_f32_) offset:0 atIndex:14];
    [ctx.enc setBuffer:(pc_bind_mask_hal_ ? pc_bind_mask_hal_ : buf_dummy_f32_) offset:0 atIndex:15];
    [ctx.enc setTexture:tex_te_q4_ atIndex:0];
    if (use_drawable && drawable_tex != nil) {
      [ctx.enc setTexture:drawable_tex atIndex:1];
      dispatch_2d(ctx.enc, pso, uint32_t(drawable_tex.width), uint32_t(drawable_tex.height));
    } else {
      dispatch_2d(ctx.enc, pso, ctx.work_w, ctx.work_h);
    }
    ctx.mark_work_encoded();
    ctx.stats.dispatch_count += 1;
  };

  id<MTLBuffer> final_dst = (out_mode_bit != 0u && custom_dst != nil) ? custom_dst : nxt;
  if (ctx.fusion_allowed) {
    uint32_t fops = 0u;
    id<MTLComputePipelineState> pso = fuser_->get_fused_pipeline(sbits, mbits, fops);
    if (!pso) { ctx.err = "FP32 ShaderGraphFuser pipeline compile failed"; return false; }
    bind_and_dispatch(pso, cur, final_dst,
                      (mbits & 1u) ? exp_mask : buf_dummy_f32_,
                      (mbits & 2u) ? cb_mask : buf_dummy_f32_,
                      (sbits & STAGE_COLORIN) != 0u, out_mode_bit != 0u);
    ctx.stats.fused_ops_count += fops;
    if (advance_after && out_mode_bit == 0u) advance_io();
    return true;
  }

  for (uint32_t stage_bit : kPointwiseStageOrder) {
    if ((pw_bits & stage_bit) == 0u) continue;
    uint32_t smb = (stage_bit == STAGE_EXPOSURE && (mbits & 1u)) ? 1u
                 : ((stage_bit == STAGE_COLORBALANCERGB && (mbits & 2u)) ? 2u : 0u);
    uint32_t unused_ops = 0u;
    id<MTLComputePipelineState> pso = fuser_->get_fused_pipeline(stage_bit, smb, unused_ops);
    if (!pso) { ctx.err = "FP32 single-stage pipeline compile failed for unfused stage plan"; return false; }
    bind_and_dispatch(pso, cur, nxt,
                      (smb & 1u) ? exp_mask : buf_dummy_f32_,
                      (smb & 2u) ? cb_mask : buf_dummy_f32_,
                      stage_bit == STAGE_COLORIN, false);
    advance_io();
  }
  if (out_mode_bit != 0u) {
    uint32_t unused_ops = 0u;
    id<MTLComputePipelineState> pso = fuser_->get_fused_pipeline(out_mode_bit, 0u, unused_ops);
    if (!pso) { ctx.err = "FP32 colorout pipeline compile failed for unfused stage plan"; return false; }
    bind_and_dispatch(pso, cur, final_dst, buf_dummy_f32_, buf_dummy_f32_, false, true);
  }
  return true;
}


MetalEngine::BatchSlot* MetalEngine::next_batch_slot() {
  if (batch_pool_cursor_ >= batch_pool_.size()) batch_pool_.emplace_back();
  return &batch_pool_[batch_pool_cursor_++];
}

bool MetalEngine::encode_pointwise_batch(RenderCtx& ctx,
                                         id<MTLComputePipelineState> pso,
                                         const std::vector<FusedPointwiseUniforms>& insts,
                                         const std::vector<const ModuleMask*>& masks,
                                         const CropParams& crop,
                                         const FusedPointwiseUniforms* colorin_u,
                                         id<MTLBuffer> __strong& cur,
                                         id<MTLBuffer> __strong& nxt) {
  const size_t n = insts.size();
  if (pso == nil || n == 0u || n != masks.size()) {
    ctx.err = "P20 multi-instance batch kernel unavailable";
    return false;
  }
  BatchSlot* slot = next_batch_slot();
  ensure_buf_opts(device_, slot->inst_u, n * sizeof(FusedPointwiseUniforms), MTLResourceStorageModeShared);
  ensure_buf_opts(device_, slot->masks, n * sizeof(BatchMaskRef), MTLResourceStorageModeShared);
  if (!slot->inst_u || !slot->masks) {
    ctx.err = "P20 multi-instance batch uniform allocation failed";
    return false;
  }
  std::memcpy(slot->inst_u.contents, insts.data(), n * sizeof(FusedPointwiseUniforms));
  BatchMaskRef* refs = static_cast<BatchMaskRef*>(slot->masks.contents);
  std::vector<MaskShapeF32> shapes;
  std::vector<float> verts;
  for (size_t i = 0; i < n; ++i) {
    refs[i] = BatchMaskRef{};
    const ModuleMask* m = masks[i];
    if (!m || !mask_has_active(*m)) continue;
    const MaskEvalUniforms mu = build_mask_eval_uniforms(*m, ctx.work_w, ctx.work_h, ctx.flip_mode, crop);
    refs[i].shape_base = uint32_t(shapes.size());
    refs[i].shape_count = mu.shape_count;
    refs[i].mask_mode = mu.mask_mode;
    refs[i].mask_combine = mu.mask_combine;
    refs[i].flip_mode = mu.flip_mode;
    refs[i].opacity = mu.opacity;
    refs[i].crop_cx = mu.crop_cx; refs[i].crop_cy = mu.crop_cy;
    refs[i].crop_cw = mu.crop_cw; refs[i].crop_ch = mu.crop_ch;
    for (const auto& s : m->shapes) {
      MaskShapeF32 gs{uint32_t(s.kind), uint32_t(verts.size() / 2), uint32_t(s.points.size() / 2),
                      s.state | (s.invert ? MASK_STATE_INVERSE : 0u),
                      s.cx, s.cy, s.rx, s.ry, s.rotation, s.feather, s.opacity, 0.0f};
      shapes.push_back(gs);
      verts.insert(verts.end(), s.points.begin(), s.points.end());
    }
  }
  const size_t shapes_bytes = shapes.size() * sizeof(MaskShapeF32);
  const size_t verts_bytes = verts.size() * sizeof(float);
  id<MTLBuffer> shape_buf = buf_dummy_f32_, vert_buf = buf_dummy_f32_;
  if (shapes_bytes > 0u) {
    ensure_buf_opts(device_, slot->shapes, shapes_bytes, MTLResourceStorageModeShared);
    if (!slot->shapes) { ctx.err = "P20 multi-instance batch mask shape allocation failed"; return false; }
    std::memcpy(slot->shapes.contents, shapes.data(), shapes_bytes);
    shape_buf = slot->shapes;
  }
  if (verts_bytes > 0u) {
    ensure_buf_opts(device_, slot->vertices, verts_bytes, MTLResourceStorageModeShared);
    if (!slot->vertices) { ctx.err = "P20 multi-instance batch mask vertex allocation failed"; return false; }
    std::memcpy(slot->vertices.contents, verts.data(), verts_bytes);
    vert_buf = slot->vertices;
  }
  // WHY: The pending colorin stage rides in the same dispatch (flags bit0): its uniform
  // WHY: block is the segment's own fill_colorin_stage output, so the math is identical.
  id<MTLBuffer> cin_buf = buf_dummy_f32_;
  if (colorin_u != nullptr) {
    ensure_buf_opts(device_, slot->cin_u, sizeof(FusedPointwiseUniforms), MTLResourceStorageModeShared);
    if (!slot->cin_u) { ctx.err = "P20 multi-instance batch colorin allocation failed"; return false; }
    std::memcpy(slot->cin_u.contents, colorin_u, sizeof(FusedPointwiseUniforms));
    cin_buf = slot->cin_u;
  }
  PointwiseBatchUniforms bu{ctx.work_w, ctx.work_h, uint32_t(n), colorin_u != nullptr ? 1u : 0u};
  const bool bind_dng = colorin_u != nullptr;
  bind_dispatch(ctx.enc, pso, ctx.work_w, ctx.work_h, ctx,
                {cur, nxt, slot->inst_u, slot->masks, shape_buf, vert_buf,
                 (bind_dng && dng_has_hsm_ ? buf_dng_hsm_f4_ : buf_dummy_f32_),
                 (bind_dng && dng_has_look_ ? buf_dng_look_f4_ : buf_dummy_f32_),
                 (bind_dng && dng_has_tc_ ? buf_dng_tc_f32_ : buf_dummy_f32_)},
                &bu, sizeof(bu), {}, cin_buf);
  cur = nxt;
  nxt = (cur == buf_ping_f4_) ? buf_pong_f4_ : buf_ping_f4_;
  return true;
}

bool MetalEngine::encode_exposure_batch(RenderCtx& ctx, const PipeState& state,
                                        const std::vector<const ExposureParams*>& run,
                                        const FusedPointwiseUniforms* colorin_u,
                                        id<MTLBuffer> __strong& cur, id<MTLBuffer> __strong& nxt) {
  std::vector<FusedPointwiseUniforms> insts;
  std::vector<const ModuleMask*> masks;
  insts.reserve(run.size());
  masks.reserve(run.size());
  for (const ExposureParams* ep : run) {
    FusedPointwiseUniforms u{};
    fill_exposure_stage(*ep, mask_has_active(ep->mask), u);
    insts.push_back(u);
    masks.push_back(&ep->mask);
  }
  return encode_pointwise_batch(ctx, pso_exposure_multi_f4_, insts, masks, state.crop, colorin_u, cur, nxt);
}

bool MetalEngine::encode_colorbalancergb_batch(RenderCtx& ctx, const PipeState& state,
                                               const std::vector<const ColorBalanceRGBParams*>& run,
                                               id<MTLBuffer> __strong& cur, id<MTLBuffer> __strong& nxt) {
  std::vector<FusedPointwiseUniforms> insts;
  std::vector<const ModuleMask*> masks;
  insts.reserve(run.size());
  masks.reserve(run.size());
  for (const ColorBalanceRGBParams* cb : run) {
    FusedPointwiseUniforms u{};
    fill_colorbalancergb_stage(*cb, mask_has_active(cb->mask), u);
    insts.push_back(u);
    masks.push_back(&cb->mask);
  }
  return encode_pointwise_batch(ctx, pso_colorbalancergb_multi_f4_, insts, masks, state.crop, nullptr, cur, nxt);
}

}  // namespace bt
