#import "metal/metal_engine_internal.h"

namespace bt {
using namespace me;
bool MetalEngine::encode_retouch_stage(RenderCtx& ctx, const PipeState& state,
                                       id<MTLBuffer> __strong& cur, id<MTLBuffer> __strong& nxt) {
  const RetouchParams& rt = state.retouch;
  const uint32_t W = ctx.work_w, H = ctx.work_h;
  if (!rt.enabled || rt.spots.empty() || W == 0u || H == 0u) return true;

  const bool swap_wh = (ctx.flip_mode == 5u || ctx.flip_mode == 6u);
  const float Uw = swap_wh ? float(ctx.full_h) : float(ctx.full_w);
  const float Uh = swap_wh ? float(ctx.full_w) : float(ctx.full_h);
  // WHY: CropParams carries the crop RECT (cx, cy = left/top, cw, ch = right/bottom),
  // WHY: exactly like the mask contract; the working frame spans the difference.
  const float ccx = state.crop.enabled ? state.crop.cx : 0.0f;
  const float ccy = state.crop.enabled ? state.crop.cy : 0.0f;
  const float ccw = state.crop.enabled ? std::max(1e-3f, state.crop.cw - state.crop.cx) : 1.0f;
  const float cch = state.crop.enabled ? std::max(1e-3f, state.crop.ch - state.crop.cy) : 1.0f;
  const float scale = float(W) / std::max(ccw * Uw, 1e-3f);  // upright full px -> working px
  const float sensor_min = float(std::min(ctx.full_w, ctx.full_h));
  const float upright_min = std::min(Uw, Uh);
  const int32_t exif_eff =
      (ctx.flip_mode == 5u) ? 8 : (ctx.flip_mode == 6u) ? 6 : (ctx.flip_mode == 3u) ? 3 : 1;

  std::vector<RetouchSpotGPU> gpu;
  gpu.reserve(rt.spots.size());
  for (const auto& s : rt.spots) {
    RetouchSpotGPU g{};
    g.kind = (s.kind == "clone") ? 1u : ((s.kind == "remove") ? 2u : 0u);
    auto map_point = [&](float ax, float ay, float& px, float& py) {
      float ux = ax, uy = ay;
      if (s.space == "sensor") sensor_to_upright_point(ax, ay, exif_eff, ux, uy);
      px = (ux - ccx) / std::max(ccw, 1e-3f) * float(W);
      py = (uy - ccy) / std::max(cch, 1e-3f) * float(H);
    };
    map_point(s.x, s.y, g.cx, g.cy);
    map_point(s.src_x, s.src_y, g.sx, g.sy);
    const float rad = (s.space == "sensor") ? (s.radius * sensor_min) : (s.radius * upright_min);
    g.radius_px = std::max(1.5f, rad * scale);
    g.feather = std::clamp(s.feather, 0.0f, 1.0f);
    g.opacity = std::clamp(s.opacity, 0.0f, 1.0f);
    gpu.push_back(g);
  }

  ensure_buf_opts(device_, buf_retouch_spots_, gpu.size() * sizeof(RetouchSpotGPU), MTLResourceStorageModeShared);
  if (!buf_retouch_spots_) { ctx.err = "retouch spot buffer allocation failed"; return false; }
  std::memcpy(buf_retouch_spots_.contents, gpu.data(), gpu.size() * sizeof(RetouchSpotGPU));

  bool has_mask = false;
  if (!encode_module_mask(ctx, state, cur, rt.mask, "retouch", 0, buf_mask_f32_, has_mask)) return false;

  auto bind_retouch = [&](id<MTLComputePipelineState> pso, uint32_t gw, uint32_t gh,
                          std::initializer_list<id<MTLBuffer>> bufs, const RetouchUniforms& u) {
    NSUInteger bi = 0;
    for (id<MTLBuffer> b : bufs) [ctx.enc setBuffer:b offset:0 atIndex:bi++];
    [ctx.enc setBytes:&u length:sizeof(u) atIndex:bi++];
    dispatch_2d(ctx.enc, pso, gw, gh);
    ctx.mark_work_encoded();
    ctx.stats.dispatch_count += 1;
  };

  const uint32_t pm_half = 2u;                                  // 5x5 comparison patch
  const int pm_iters = std::clamp(int(rt.patchmatch_iters), 1, 16);
  id<MTLBuffer> mask_buf = has_mask ? buf_mask_f32_ : buf_dummy_f32_;

  for (size_t si = 0; si < gpu.size(); ++si) {
    const RetouchSpotGPU sp = gpu[si];
    const float r_px = sp.radius_px;
    const int32_t pad = int32_t(std::ceil(r_px)) + 2;
    const int32_t hx0 = std::max<int32_t>(0, int32_t(std::floor(sp.cx)) - pad);
    const int32_t hy0 = std::max<int32_t>(0, int32_t(std::floor(sp.cy)) - pad);
    const int32_t hx1 = std::min<int32_t>(int32_t(W) - 1, int32_t(std::ceil(sp.cx)) + pad);
    const int32_t hy1 = std::min<int32_t>(int32_t(H) - 1, int32_t(std::ceil(sp.cy)) + pad);
    if (hx1 <= hx0 || hy1 <= hy0) continue;                     // spot entirely off-frame
    const uint32_t patch_w = uint32_t(hx1 - hx0 + 1);
    const uint32_t patch_h = uint32_t(hy1 - hy0 + 1);

    RetouchUniforms u{};
    u.width = W; u.height = H; u.kind = sp.kind;
    u.flags = has_mask ? 1u : 0u;
    u.spot_index = uint32_t(si);
    u.patch_w = patch_w; u.patch_h = patch_h;
    u.hx = uint32_t(hx0); u.hy = uint32_t(hy0);
    u.patch_half = pm_half;

    if (sp.kind == 1u) {                                       // clone
      bind_retouch(pso_retouch_clone_f4_, W, H, {cur, nxt, buf_retouch_spots_, mask_buf}, u);
      std::swap(cur, nxt);
      ctx.stats.spatial_passes += 1;
      continue;
    }

    if (patch_w < 3u || patch_h < 3u) continue;                // degenerate patch
    const size_t patch_bytes = size_t(patch_w) * patch_h * sizeof(float) * 4;
    ensure_buf_opts(device_, buf_retouch_a_f4_, patch_bytes, MTLResourceStorageModePrivate);
    ensure_buf_opts(device_, buf_retouch_b_f4_, patch_bytes, MTLResourceStorageModePrivate);
    if (!buf_retouch_a_f4_ || !buf_retouch_b_f4_) {
      ctx.err = "retouch patch scratch allocation failed";
      return false;
    }

    if (sp.kind == 0u) {                                       // heal (Poisson)
      u.omega = 1.5f;
      bind_retouch(pso_retouch_heal_seed_f4_, patch_w, patch_h, {cur, buf_retouch_a_f4_, buf_retouch_spots_}, u);
      id<MTLBuffer> ca = buf_retouch_a_f4_, cbuf = buf_retouch_b_f4_;
      const int relax = std::clamp(int(r_px * 0.5f), 6, 48);
      for (int it = 0; it < relax; ++it) {
        bind_retouch(pso_retouch_heal_relax_f4_, patch_w, patch_h, {ca, cbuf}, u);
        std::swap(ca, cbuf);
      }
      bind_retouch(pso_retouch_heal_apply_f4_, W, H, {cur, nxt, ca, buf_retouch_spots_, mask_buf}, u);
      std::swap(cur, nxt);
      ctx.stats.spatial_passes += 1;
      continue;
    }

    // WHY: remove — deterministic on-device PatchMatch (seed from spot geometry).
    u.seed = uint32_t((fnv_pack(14695981039346656037ULL, sp.cx, sp.cy, r_px, sp.feather) >> 32) ^
                      0xA5A5A5A5u);
    id<MTLBuffer> na = buf_retouch_a_f4_, nb = buf_retouch_b_f4_;
    for (int it = 0; it < pm_iters; ++it) {
      u.iters = uint32_t(it);
      u.flags = (has_mask ? 1u : 0u) | (it == 0 ? 2u : 0u);    // bit1 = NNF init pass
      bind_retouch(pso_retouch_pm_search_f4_, patch_w, patch_h,
                   {cur, na, nb, buf_retouch_spots_}, u);
      std::swap(na, nb);
    }
    u.flags = has_mask ? 1u : 0u;
    bind_retouch(pso_retouch_pm_apply_f4_, W, H, {cur, nxt, na, buf_retouch_spots_, mask_buf}, u);
    std::swap(cur, nxt);
    ctx.stats.spatial_passes += 1;
  }
  return true;
}

// HW: ---- P18 Track B: Programmable Pro Color Engine --------------------------------
// WHY: curves / colorslice / skinuniformity join the fused pointwise pass as
// WHY: function-constant stages (scene-referred linear, right before the view
// WHY: transform), so the whole Pro Color stack scrubs at 120 Hz in the same
// WHY: dispatch as the rest of the grade. Halation and bloom are the only stage that
// WHY: needs an intermediate frame: their quarter-resolution Gaussian pyramids run
// WHY: in linear light between the two fused segments.

}  // namespace bt
