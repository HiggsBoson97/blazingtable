#import "metal/metal_engine_internal.h"

namespace bt {

std::string resolve_metallib_path(const std::string& explicit_hint) {
  namespace fs = std::filesystem;
  if (!explicit_hint.empty() && fs::exists(explicit_hint)) return explicit_hint;
  if (const char* env_p = std::getenv("BLAZINGTABLE_METALLIB"); env_p && env_p[0]) {
    if (fs::exists(env_p)) return std::string(env_p);
  }
  uint32_t sz = 0;
  _NSGetExecutablePath(nullptr, &sz);
  std::string exe(sz, '\0');
  if (_NSGetExecutablePath(exe.data(), &sz) == 0) {
    std::error_code ec;
    fs::path exe_p = fs::canonical(fs::path(exe.c_str()), ec);
    if (ec) exe_p = fs::path(exe.c_str());
    const fs::path exe_dir = exe_p.parent_path();
    const fs::path candidates[] = {
        exe_dir / "spatial_kernels.metallib",
        exe_dir / ".." / "share" / "blazingtable" / "spatial_kernels.metallib",
        exe_dir / ".." / "Resources" / "spatial_kernels.metallib",
        fs::path("/opt/homebrew/share/blazingtable/spatial_kernels.metallib"),
        fs::path("/usr/local/share/blazingtable/spatial_kernels.metallib"),
    };
    for (const auto& c : candidates) {
      if (fs::exists(c, ec)) return c.lexically_normal().string();
    }
    return (exe_dir / "spatial_kernels.metallib").string();
  }
  return "spatial_kernels.metallib";
}

namespace me {

double current_rss_mb() {
  mach_task_basic_info info;
  mach_msg_type_number_t count = MACH_TASK_BASIC_INFO_COUNT;
  if (task_info(mach_task_self(), MACH_TASK_BASIC_INFO, (task_info_t)&info, &count) == KERN_SUCCESS) {
    return double(info.resident_size) / (1024.0 * 1024.0);
  }
  return 0.0;
}

uint64_t fnv_mix(uint64_t h, const void* data, size_t n) {
  const auto* p = static_cast<const uint8_t*>(data);
  for (size_t i = 0; i < n; ++i) { h ^= p[i]; h *= 1099511628211ULL; }
  return h;
}

uint64_t hash_mask(const ModuleMask& m, uint32_t w, uint32_t h, uint32_t flip_mode, const CropParams& crop) {
  uint64_t k = fnv_pack(14695981039346656037ULL, w, h, flip_mode, crop.enabled, crop.cx, crop.cy, crop.cw, crop.ch,
                        m.enabled, m.opacity, m.invert, m.blend.mask_mode, m.blend.mask_combine, m.blend.opacity,
                        m.blend.blendif, m.blend.raster_mask_instance, m.blend.raster_mask_invert,
                        m.blend.feathering_radius, m.blend.blur_radius, m.parametric.enabled, m.space);
  for (const auto& s : m.shapes) {
    k = fnv_pack(k, s.kind, s.cx, s.cy, s.rx, s.ry, s.rotation, s.feather, s.opacity, s.state);
    for (float p : s.points) k = fnv_one(k, p);
  }
  if (m.blend.blendif != 0u || m.parametric.enabled) {
    k = fnv_mix(k, m.blend.blendif_parameters.data(), sizeof(m.blend.blendif_parameters));
    k = fnv_mix(k, m.blend.blendif_boost_factors.data(), sizeof(m.blend.blendif_boost_factors));
  }
  const auto& ai = m.ai;
  k = fnv_pack(k, ai.enabled, ai.has_box, ai.invert, ai.feather, ai.refine_radius, ai.box, ai.mode, ai.prompt);
  for (const auto& p : ai.points) k = fnv_pack(k, p.x, p.y, p.label);
  return k;
}

// WHY: P18 Track A — retouch state joins the spatial cache hash, so a 120 Hz color
// WHY: scrub never re-runs a spot heal/clone/PatchMatch pass (0.0 ms scrub cost).
uint64_t hash_retouch(const RetouchParams& rt, uint32_t w, uint32_t h, uint32_t flip_mode,
                             const CropParams& crop) {
  uint64_t k = fnv_pack(14695981039346656037ULL, rt.enabled, rt.patchmatch_iters, w, h, flip_mode,
                        crop.enabled, crop.cx, crop.cy, crop.cw, crop.ch);
  for (const auto& s : rt.spots) {
    k = fnv_pack(k, s.kind, s.space, s.x, s.y, s.src_x, s.src_y, s.radius, s.feather, s.opacity);
  }
  return k;
}

bool mask_has_active(const ModuleMask& m) {
  return m.ai.enabled ||
         (m.enabled && ((m.has_blend && (m.blend.mask_mode & 0x0Eu)) || !m.shapes.empty() || m.parametric.enabled));
}

bool mask_has_non_ai(const ModuleMask& m) {
  return m.enabled && ((m.has_blend && (m.blend.mask_mode & 0x0Eu)) || !m.shapes.empty() || m.parametric.enabled);
}

bool mask_needs_pixels(const ModuleMask& m) {
  return m.ai.enabled ||
         (m.has_blend && (m.blend.mask_mode & 4u) && (m.blend.blendif & 0x7FFFu)) ||
         m.parametric.enabled ||
         (m.blend.feathering_radius > 0.0f);
}

// WHY: P20 Track B1 — an instance mask may ride inside the register-resident batch
// WHY: kernel only when every contribution is a pure function of pixel coordinates
// WHY: plus shape uniforms: drawn shapes only, so no pixel reads (parametric blendif),
// WHY: no AI pass, no raster lookup, no blur/feather refinement and no mask export.
bool mask_batch_inlinable(const ModuleMask& m, bool export_masks) {
  if (!mask_has_active(m)) return true;
  if (export_masks) return false;
  if (mask_needs_pixels(m)) return false;
  if (m.parametric.enabled) return false;
  if (m.blend.feathering_radius > 0.0f || m.blend.blur_radius > 0.0f) return false;
  if (m.has_blend && ((m.blend.mask_mode & 4u) != 0u || (m.blend.mask_mode & 8u) != 0u)) return false;
  if (m.has_blend && (m.blend.blendif & 0x7FFFu) != 0u) return false;
  return true;
}

// WHY: P20 Track B1 — exact algebraic fold of a consecutive unmasked, full-opacity,
// WHY: normal-blend exposure chain. pw_exposure's default branch is
// WHY:   f(x) = mix(x, (x - b) * s, w) = (x - b) * s   for w = 1
// WHY: and composing two of them is again affine with no intermediate clamp:
// WHY:   f2(f1(x)) = ((x - b1) * s1 - b2) * s2 = (x - (b1 + b2 / s1)) * (s1 * s2).
// WHY: The fold is refused for masked, partial-opacity, non-normal blend modes and
// WHY: non-finite parameters, where the intermediate value would be observable.
ExposureFold fold_exposure_stack(const std::vector<ExposureParams>& list, bool export_masks) {
  ExposureFold out;
  if (list.empty() || export_masks) return out;
  float s_acc = 1.0f, b_acc = 0.0f, ev_acc = 0.0f;
  size_t n = 0;
  for (const auto& ep : list) {
    if (!ep.enabled) continue;
    if (mask_has_active(ep.mask)) return ExposureFold{};
    if (ep.mask.has_blend) {
      if (ep.mask.blend.blend_mode != 0x18u) return ExposureFold{};
      if (!(ep.mask.blend.opacity >= 99.99f)) return ExposureFold{};
    }
    const float s = std::exp2(ep.ev);
    if (!std::isfinite(ep.ev) || !std::isfinite(ep.black) || !(s > 0.0f) || !std::isfinite(s)) {
      return ExposureFold{};
    }
    b_acc = b_acc + ep.black / s_acc;
    s_acc = s_acc * s;
    ev_acc = ev_acc + ep.ev;
    ++n;
  }
  if (n < 2 || !std::isfinite(b_acc) || !std::isfinite(ev_acc) || !std::isfinite(s_acc) ||
      !(s_acc > 0.0f)) {
    return out;
  }
  out.foldable = true;
  out.count = n;
  out.eff = list.front();
  out.eff.enabled = true;
  out.eff.ev = ev_acc;
  out.eff.black = b_acc;
  return out;
}

// WHY: P20 Track B1 — the one mask uniform block every mask consumer derives from:
// WHY: mask_eval_f4 (mask pass) and the batched multi-instance kernels both read it,
// WHY: so an inline batch mask cannot drift from the mask buffer a pass would write.
MaskEvalUniforms build_mask_eval_uniforms(const ModuleMask& mask, uint32_t w, uint32_t h,
                                                 uint32_t flip_mode, const CropParams& crop) {
  MaskEvalUniforms mu{};
  mu.width = w; mu.height = h;
  mu.mask_mode = mask.has_blend ? mask.blend.mask_mode : (mask.shapes.empty() ? 0u : 3u);
  if (mask.parametric.enabled) mu.mask_mode |= 5u;
  mu.mask_combine = mask.has_blend ? mask.blend.mask_combine : (mask.invert ? 1u : 0u);
  mu.shape_count = uint32_t(mask.shapes.size());
  mu.blendif = mask.blend.blendif;
  mu.opacity = mask.has_blend ? std::clamp(mask.blend.opacity / 100.0f, 0.0f, 1.0f) : mask.opacity;
  mu.flip_mode = flip_mode;
  mu.crop_cx = crop.enabled ? crop.cx : 0.0f; mu.crop_cy = crop.enabled ? crop.cy : 0.0f;
  mu.crop_cw = crop.enabled ? crop.cw : 1.0f; mu.crop_ch = crop.enabled ? crop.ch : 1.0f;
  static_assert(sizeof(mu.blendif_params) == sizeof(mask.blend.blendif_parameters));
  std::memcpy(mu.blendif_params, mask.blend.blendif_parameters.data(), sizeof(mu.blendif_params));
  std::memcpy(mu.blendif_boost, mask.blend.blendif_boost_factors.data(), sizeof(mu.blendif_boost));
  mu.feather_radius = mask.blend.feathering_radius; mu.blur_radius = mask.blend.blur_radius;
  return mu;
}

// WHY: P20 Track B1 — batch kernels loop over this many instances per dispatch.
void ensure_buf_opts(id<MTLDevice> dev,
                                   id<MTLBuffer> __strong& buf,
                                   size_t bytes,
                                   MTLResourceOptions opts) {
  if (!buf || buf.length < bytes) {
    buf = [dev newBufferWithLength:std::max<size_t>(bytes, 64u) options:opts];
  }
}

uint64_t hash_ai_geo_key(uint64_t raw_gen, bool is_rgb, const float cam_to_rec2020[9],
                                uint32_t flip_mode, const CropParams& crop, uint32_t pw, uint32_t ph,
                                uint32_t extra_a, uint32_t extra_b, const AShiftLensUniforms* geo_alu, bool geo_has_warp) {
  uint64_t k = fnv_pack(14695981039346656037ULL, raw_gen, is_rgb, flip_mode,
                        crop.enabled, crop.cx, crop.cy, crop.cw, crop.ch, pw, ph, extra_a, extra_b,
                        uint32_t(geo_alu && geo_has_warp ? 1 : 0));
  if (!is_rgb) k = fnv_mix(k, cam_to_rec2020, sizeof(float) * 9);
  if (geo_alu) {
    for (int i = 0; i < 4; ++i) k = fnv_pack(k, geo_alu->h_row0[i], geo_alu->h_row1[i], geo_alu->h_row2[i]);
    k = fnv_pack(k, geo_alu->k1, geo_alu->k2, geo_alu->par);
  }
  return k;
}

void mat3_vec(const float M[9], const float v[3], float o[3]) {
  o[0] = M[0] * v[0] + M[1] * v[1] + M[2] * v[2];
  o[1] = M[3] * v[0] + M[4] * v[1] + M[5] * v[2];
  o[2] = M[6] * v[0] + M[7] * v[1] + M[8] * v[2];
}

void compute_channelmixerrgb_matrix(const ChannelMixerRGBParams& p, float out_m[9]) {
  float user_m[9];
  std::memcpy(user_m, p.matrix, sizeof(user_m));
  if (p.adaptation != 4 && p.y > 0.05f && p.x > 0.05f) {
    float src_xyz[3] = {p.x / p.y, 1.0f, (1.0f - p.x - p.y) / p.y};
    float d65_xyz[3] = {0.95047f, 1.00000f, 1.08883f};
    float src_lms[3], dst_lms[3];
    mat3_vec(kCAT16, src_xyz, src_lms);
    mat3_vec(kCAT16, d65_xyz, dst_lms);
    float diag[9] = {
        dst_lms[0] / std::max(src_lms[0], 1e-5f), 0, 0,
        0, dst_lms[1] / std::max(src_lms[1], 1e-5f), 0,
        0, 0, dst_lms[2] / std::max(src_lms[2], 1e-5f),
    };
    float t1[9], cat_xyz[9], t2[9], cat_rec2020[9];
    mat3_mul(diag, kCAT16, t1);
    mat3_mul(kCAT16Inv, t1, cat_xyz);
    mat3_mul(cat_xyz, kRec2020ToXYZ, t2);
    mat3_mul(kXYZToRec2020, t2, cat_rec2020);
    mat3_mul(user_m, cat_rec2020, out_m);
  } else {
    std::memcpy(out_m, user_m, sizeof(user_m));
  }
}


void agx_base_primaries_xy(int32_t base_primaries, double xy[3][2]) {
  if (base_primaries == 2) {
    xy[0][0] = 0.640; xy[0][1] = 0.330;
    xy[1][0] = 0.300; xy[1][1] = 0.600;
    xy[2][0] = 0.150; xy[2][1] = 0.060;
    return;
  }
  xy[0][0] = 0.708; xy[0][1] = 0.292;
  xy[1][0] = 0.170; xy[1][1] = 0.797;
  xy[2][0] = 0.131; xy[2][1] = 0.046;
}

void agx_primaries_to_xyz(const double xy[3][2], double m[9]) {
  double P[9] = {xy[0][0] / xy[0][1], xy[1][0] / xy[1][1], xy[2][0] / xy[2][1],
                 1.0, 1.0, 1.0,
                 (1.0 - xy[0][0] - xy[0][1]) / xy[0][1],
                 (1.0 - xy[1][0] - xy[1][1]) / xy[1][1],
                 (1.0 - xy[2][0] - xy[2][1]) / xy[2][1]};
  const double wx = kAgXWhiteXY[0], wy = kAgXWhiteXY[1];
  const double w[3] = {wx / wy, 1.0, (1.0 - wx - wy) / wy};
  const double c0[3] = {P[0], P[3], P[6]}, c1[3] = {P[1], P[4], P[7]}, c2[3] = {P[2], P[5], P[8]};
  const double det = c0[0] * (c1[1] * c2[2] - c2[1] * c1[2]) -
                     c1[0] * (c0[1] * c2[2] - c2[1] * c0[2]) +
                     c2[0] * (c0[1] * c1[2] - c1[1] * c0[2]);
  if (std::fabs(det) < 1e-12) {
    for (int i = 0; i < 9; ++i) m[i] = (i % 4 == 0) ? 1.0 : 0.0;
    return;
  }
  auto det3 = [&](const double a[3], const double b[3], const double c[3]) {
    return a[0] * (b[1] * c[2] - c[1] * b[2]) - b[0] * (a[1] * c[2] - c[1] * a[2]) +
           c[0] * (a[1] * b[2] - b[1] * a[2]);
  };
  const double s[3] = {det3(w, c1, c2) / det, det3(c0, w, c2) / det, det3(c0, c1, w) / det};
  for (int r = 0; r < 3; ++r)
    for (int c = 0; c < 3; ++c) m[r * 3 + c] = P[r * 3 + c] * s[c];
}

void agx_shifted_xy(const double base_xy[3][2], const double widen[3],
                           const double rot_deg[3], double out_xy[3][2]) {
  for (int i = 0; i < 3; ++i) {
    const double dx = (base_xy[i][0] - kAgXWhiteXY[0]) * (1.0 + widen[i]);
    const double dy = (base_xy[i][1] - kAgXWhiteXY[1]) * (1.0 + widen[i]);
    const double th = rot_deg[i] * 3.14159265358979323846 / 180.0;
    const double c = std::cos(th), s = std::sin(th);
    out_xy[i][0] = kAgXWhiteXY[0] + (c * dx - s * dy);
    out_xy[i][1] = kAgXWhiteXY[1] + (s * dx + c * dy);
  }
}

void build_agx_matrices(const AgXParams& p, float inset[9], float outset[9]) {
  if (p.disable_primaries_adjustments) {
    std::memcpy(inset, kIdentity3, sizeof(kIdentity3));
    std::memcpy(outset, kIdentity3, sizeof(kIdentity3));
    return;
  }
  double base_xy[3][2], Pbase[9];
  agx_base_primaries_xy(p.base_primaries, base_xy);
  agx_primaries_to_xyz(base_xy, Pbase);

  const double unrot_scale = static_cast<double>(p.master_unrotation_ratio);
  const double widen_in[3] = {p.red_inset, p.green_inset, p.blue_inset};
  const double widen_out[3] = {p.red_inset + p.red_outset, p.green_inset + p.green_outset,
                               p.blue_inset + p.blue_outset};
  const double rot_in[3] = {p.red_rotation, p.green_rotation, p.blue_rotation};
  const double rot_out[3] = {p.red_rotation + p.red_unrotation * unrot_scale,
                             p.green_rotation + p.green_unrotation * unrot_scale,
                             p.blue_rotation + p.blue_unrotation * unrot_scale};

  double xy_in[3][2], xy_out[3][2], Pin[9], Pout[9], Pinv[9], Pbase_inv[9];
  agx_shifted_xy(base_xy, widen_in, rot_in, xy_in);
  agx_shifted_xy(base_xy, widen_out, rot_out, xy_out);
  agx_primaries_to_xyz(xy_in, Pin);
  agx_primaries_to_xyz(xy_out, Pout);
  if (!mat3_inv(Pin, Pinv) || !mat3_inv(Pbase, Pbase_inv)) {
    std::memcpy(inset, kIdentity3, sizeof(kIdentity3));
    std::memcpy(outset, kIdentity3, sizeof(kIdentity3));
    return;
  }
  double M_in[9], M_out[9];
  mat3_mul(Pinv, Pbase, M_in);
  mat3_mul(Pbase_inv, Pout, M_out);

  const float ratio = std::clamp(p.master_outset_ratio, 0.0f, 1.0f);
  for (int i = 0; i < 9; ++i) {
    const double id = (i % 4 == 0) ? 1.0 : 0.0;
    inset[i] = static_cast<float>(M_in[i]);
    outset[i] = static_cast<float>(id + ratio * (M_out[i] - id));
  }
}

void build_inset_matrix(float r_in, float g_in, float b_in, float out_m[9]) {
  const float r = std::clamp(r_in, -0.5f, 0.9f);
  const float g = std::clamp(g_in, -0.5f, 0.9f);
  const float b = std::clamp(b_in, -0.5f, 0.9f);
  out_m[0] = 1.0f - r; out_m[1] = 0.5f * g; out_m[2] = 0.5f * b;
  out_m[3] = 0.5f * r; out_m[4] = 1.0f - g; out_m[5] = 0.5f * b;
  out_m[6] = 0.5f * r; out_m[7] = 0.5f * g; out_m[8] = 1.0f - b;
  for (int row = 0; row < 3; ++row) {
    float s = out_m[row * 3 + 0] + out_m[row * 3 + 1] + out_m[row * 3 + 2];
    if (std::fabs(s) > 1e-5f) {
      out_m[row * 3 + 0] /= s; out_m[row * 3 + 1] /= s; out_m[row * 3 + 2] /= s;
    }
  }
}

void set_mat3_rows(simd_float4& r0, simd_float4& r1, simd_float4& r2, const float m[9]) {
  r0 = simd_float4{m[0], m[1], m[2], 0.0f};
  r1 = simd_float4{m[3], m[4], m[5], 0.0f};
  r2 = simd_float4{m[6], m[7], m[8], 0.0f};
}

// WHY: Stage 2.5 shared geometry builder - the ONE source of truth for the ashift
// WHY: homography H, Brown-Conrady k1/k2 and pixel aspect par used by BOTH the
// WHY: render pipeline (ashift_lens_warp_f4, Stage 2.5) and the AI mask snapshot /
// WHY: canonical sensor export (ai_mask_preview_sample_f4 / ai_mask_sensor_refine_f4),
// WHY: so AI masks can never drift from the render geometry again (v0.9.3 fix).
// WHY: Returns need_geo (the Stage 2.5 dispatch condition) and identity_geo (the
// WHY: ashift_lens_warp_f4 is_identity_geo fast path, mirrored host-side).
bool build_ashift_lens_uniforms(const PipeState& state,
                                       const LoadedRaw& raw,
                                       uint32_t work_w, uint32_t work_h,
                                       AShiftLensUniforms& alu,
                                       bool& need_geo,
                                       bool& identity_geo) {
  alu.src_w = work_w; alu.src_h = work_h; alu.dst_w = work_w; alu.dst_h = work_h;
  float rad = -state.ashift.rotation * 3.14159265f / 180.0f;
  float ca = std::cos(rad), sa = std::sin(rad);
  float shx = state.ashift.enabled ? state.ashift.shear : 0.0f;
  float kv = state.ashift.enabled ? state.ashift.lensshift_v * 0.35f : 0.0f;
  float kh = state.ashift.enabled ? state.ashift.lensshift_h * 0.35f : 0.0f;
  float H[9] = { ca, -sa + shx, 0.0f, sa, ca, 0.0f, kh, kv, 1.0f };
  set_mat3_rows(alu.h_row0, alu.h_row1, alu.h_row2, H);
  const bool run_lens = state.lens.enabled || state.lens.auto_lens;
  if (state.lens.auto_lens && raw.info.has_auto_lens && !state.lens.enabled) {
    alu.k1 = raw.info.auto_lens_k1;
    alu.k2 = raw.info.auto_lens_k2;
    alu.tca_r = raw.info.auto_lens_tca_r;
    alu.tca_b = raw.info.auto_lens_tca_b;
    alu.vig_corr = raw.info.auto_lens_vig;
    alu.lens_sharpness = raw.info.auto_lens_sharpness;
  } else {
    alu.k1 = run_lens ? (state.lens.k1 != 0.0f ? state.lens.k1 : (state.lens.auto_lens ? raw.info.auto_lens_k1 : 0.0f)) : 0.0f;
    alu.k2 = run_lens ? (state.lens.k2 != 0.0f ? state.lens.k2 : (state.lens.auto_lens ? raw.info.auto_lens_k2 : 0.0f)) : 0.0f;
    alu.tca_r = run_lens ? (std::fabs(state.lens.tca_r - 1.0f) > 1e-6f ? state.lens.tca_r : (state.lens.auto_lens ? raw.info.auto_lens_tca_r : 1.0f)) : 1.0f;
    alu.tca_b = run_lens ? (std::fabs(state.lens.tca_b - 1.0f) > 1e-6f ? state.lens.tca_b : (state.lens.auto_lens ? raw.info.auto_lens_tca_b : 1.0f)) : 1.0f;
    alu.vig_corr = run_lens ? (state.lens.vignette_corr != 0.0f ? state.lens.vignette_corr : (state.lens.auto_lens ? raw.info.auto_lens_vig : 0.0f)) : 0.0f;
    alu.lens_sharpness = run_lens ? (state.lens.lens_sharpness > 0.0f ? state.lens.lens_sharpness : (state.lens.auto_lens ? raw.info.auto_lens_sharpness : 0.0f)) : 0.0f;
  }
  alu.par = state.scalepixels.enabled ? std::max(0.25f, state.scalepixels.pixel_aspect_ratio) : 1.0f;
  need_geo =
      state.ashift.enabled || state.scalepixels.enabled ||
      std::fabs(alu.k1) > 1e-6f || std::fabs(alu.k2) > 1e-6f ||
      std::fabs(alu.tca_r - 1.0f) > 1e-6f || std::fabs(alu.tca_b - 1.0f) > 1e-6f ||
      std::fabs(alu.vig_corr) > 1e-6f;
  identity_geo =
      (alu.src_w == alu.dst_w && alu.src_h == alu.dst_h) &&
      std::fabs(alu.k1) < 1e-6f && std::fabs(alu.k2) < 1e-6f &&
      std::fabs(alu.tca_r - 1.0f) < 1e-6f && std::fabs(alu.tca_b - 1.0f) < 1e-6f &&
      std::fabs(alu.par - 1.0f) < 1e-6f &&
      std::fabs(alu.h_row0[0] - 1.0f) < 1e-6f && std::fabs(alu.h_row0[1]) < 1e-6f && std::fabs(alu.h_row0[2]) < 1e-6f &&
      std::fabs(alu.h_row1[0]) < 1e-6f && std::fabs(alu.h_row1[1] - 1.0f) < 1e-6f && std::fabs(alu.h_row1[2]) < 1e-6f &&
      std::fabs(alu.h_row2[0]) < 1e-6f && std::fabs(alu.h_row2[1]) < 1e-6f && std::fabs(alu.h_row2[2] - 1.0f) < 1e-6f;
  return need_geo;
}

void compute_gamut_xyz_mats(const float omat[9], float ox[9], float ix[9]) {
  for (int r = 0; r < 3; ++r) {
    for (int c = 0; c < 3; ++c) {
      double acc = 0.0;
      for (int k = 0; k < 3; ++k) acc += double(omat[r * 3 + k]) * double(kXYZToRec2020[k * 3 + c]);
      ix[r * 3 + c] = float(acc);
    }
  }
  if (!mat3_inv(ix, ox)) {
    std::memcpy(ix, kIdentity3, sizeof(kIdentity3));
    std::memcpy(ox, kIdentity3, sizeof(kIdentity3));
  }
}

void dispatch_2d(id<MTLComputeCommandEncoder> enc, id<MTLComputePipelineState> pso, uint32_t w, uint32_t h,
                 uint32_t tw, uint32_t th) {
  [enc setComputePipelineState:pso];
  [enc dispatchThreadgroups:MTLSizeMake((w + tw - 1) / tw, (h + th - 1) / th, 1)
      threadsPerThreadgroup:MTLSizeMake(tw, th, 1)];
}

void bind_dispatch(id<MTLComputeCommandEncoder> enc, id<MTLComputePipelineState> pso, uint32_t gw, uint32_t gh,
                   RenderCtx& ctx, std::initializer_list<id<MTLBuffer>> bufs, const void* udata, size_t ulen,
                   std::initializer_list<id<MTLTexture>> texs, id<MTLBuffer> trailing_buf,
                   uint32_t tw, uint32_t th) {
  NSUInteger bi = 0, ti = 0;
  for (id<MTLBuffer> b : bufs) [enc setBuffer:b offset:0 atIndex:bi++];
  if (udata && ulen) [enc setBytes:udata length:ulen atIndex:bi++];
  if (trailing_buf) [enc setBuffer:trailing_buf offset:0 atIndex:bi++];
  for (id<MTLTexture> t : texs) [enc setTexture:t atIndex:ti++];
  dispatch_2d(enc, pso, gw, gh, tw, th);
  ctx.mark_work_encoded();
  ctx.stats.dispatch_count += 1;
}

uint32_t resolve_effective_flip(const FlipParams& fp, const RawImageInfo& info) {
  if (!fp.enabled) return 0u;
  if (fp.orientation < 0) return uint32_t(info.flip);
  if (fp.orientation == 3) return 3u;
  if (fp.orientation == 5) return 5u;
  if (fp.orientation == 6) return 6u;
  return 0u;
}

void flush_cb(id<MTLCommandQueue> q, RenderCtx& ctx, bool wait_host, const char* tag) {
  if (!ctx.has_work()) return;
  [ctx.enc endEncoding];
  [ctx.cb commit];
  ctx.mark_submitted();
  if (wait_host) {
    [ctx.cb waitUntilCompleted];
    if (!ctx.failed() && ctx.cb.error) {
      ctx.mark_failed(std::string("Metal command buffer error (") + tag + "): " +
                      ctx.cb.error.localizedDescription.UTF8String);
    } else {
      ctx.mark_completed();
    }
  }
  ctx.cb = [q commandBuffer];
  ctx.enc = [ctx.cb computeCommandEncoder];
  ctx.begin_encoding();
}

float ai_preview_exposure_gain_rec2020(const float* px, uint32_t w, uint32_t h) {
  if (px == nullptr || w < 8 || h < 8) return 1.0f;
  const uint32_t step = std::max<uint32_t>(1u, uint32_t(std::sqrt(double(w) * double(h) / 40000.0)));
  std::vector<float> luma;
  luma.reserve(size_t((w / step + 1) * (h / step + 1)));
  for (uint32_t y = 0; y < h; y += step) {
    const float* row = px + size_t(y) * w * 4;
    for (uint32_t x = 0; x < w; x += step) {
      const float* p = row + size_t(x) * 4;
      luma.push_back(std::max(0.0f, 0.2627f * p[0] + 0.6780f * p[1] + 0.0593f * p[2]));
    }
  }
  if (luma.size() < 64) return 1.0f;
  const size_t n = luma.size();
  auto quantile = [&](double f) {
    const size_t k = std::min(n - 1, size_t(f * double(n)));
    std::nth_element(luma.begin(), luma.begin() + std::ptrdiff_t(k), luma.end());
    return luma[k];
  };
  const float p50 = quantile(0.50), p98 = quantile(0.98);
  float gain = std::clamp(0.18f / std::max(p50, 1e-5f), 1.0f, 8.0f);
  if (p98 > 1e-5f) gain = std::min(gain, 2.5f / p98);
  return std::max(1.0f, gain);
}


}  // namespace me

/// P28 Track B — telemetry hook of `bt::ComputeEngine`: names the real MTLDevice.
std::string MetalEngine::device_summary() const {
  if (!device_) return std::string();
  NSString* name = device_.name;
  return name != nil ? std::string(name.UTF8String) : std::string();
}

}  // namespace bt
