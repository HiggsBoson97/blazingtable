#import "metal/metal_engine.h"
#include "core/module_catalog.h"
#include "core/raster_mask_loader.h"
#include "core/spline_lut.h"   // P18 Track B: monotone/periodic spline LUT baker
#include "silicon/icc_softproof.h"  // P18 Track C — ColorSync ICC soft-proof LUT
#include "core/time_util.h"
#import <Foundation/Foundation.h>
#include <mach-o/dyld.h>
#include <mach/mach.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <vector>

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

namespace {

static double current_rss_mb() {
  mach_task_basic_info info;
  mach_msg_type_number_t count = MACH_TASK_BASIC_INFO_COUNT;
  if (task_info(mach_task_self(), MACH_TASK_BASIC_INFO, (task_info_t)&info, &count) == KERN_SUCCESS) {
    return double(info.resident_size) / (1024.0 * 1024.0);
  }
  return 0.0;
}

static inline uint64_t fnv_mix(uint64_t h, const void* data, size_t n) {
  const auto* p = static_cast<const uint8_t*>(data);
  for (size_t i = 0; i < n; ++i) { h ^= p[i]; h *= 1099511628211ULL; }
  return h;
}

template <typename T>
static inline uint64_t fnv_one(uint64_t h, const T& v) { return fnv_mix(h, &v, sizeof(T)); }
static inline uint64_t fnv_one(uint64_t h, const std::string& s) { return fnv_mix(h, s.data(), s.size()); }

template <typename... Args>
static inline uint64_t fnv_pack(uint64_t h, const Args&... args) {
  ((h = fnv_one(h, args)), ...);
  return h;
}

static uint64_t hash_mask(const ModuleMask& m, uint32_t w, uint32_t h, uint32_t flip_mode, const CropParams& crop) {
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

// P18 Track A — retouch state joins the spatial cache hash, so a 120 Hz color
// scrub never re-runs a spot heal/clone/PatchMatch pass (0.0 ms scrub cost).
static uint64_t hash_retouch(const RetouchParams& rt, uint32_t w, uint32_t h, uint32_t flip_mode,
                             const CropParams& crop) {
  uint64_t k = fnv_pack(14695981039346656037ULL, rt.enabled, rt.patchmatch_iters, w, h, flip_mode,
                        crop.enabled, crop.cx, crop.cy, crop.cw, crop.ch);
  for (const auto& s : rt.spots) {
    k = fnv_pack(k, s.kind, s.space, s.x, s.y, s.src_x, s.src_y, s.radius, s.feather, s.opacity);
  }
  return k;
}

static inline bool mask_has_active(const ModuleMask& m) {
  return m.ai.enabled ||
         (m.enabled && ((m.has_blend && (m.blend.mask_mode & 0x0Eu)) || !m.shapes.empty() || m.parametric.enabled));
}

static inline bool mask_has_non_ai(const ModuleMask& m) {
  return m.enabled && ((m.has_blend && (m.blend.mask_mode & 0x0Eu)) || !m.shapes.empty() || m.parametric.enabled);
}

static inline bool mask_needs_pixels(const ModuleMask& m) {
  return m.ai.enabled ||
         (m.has_blend && (m.blend.mask_mode & 4u) && (m.blend.blendif & 0x7FFFu)) ||
         m.parametric.enabled ||
         (m.blend.feathering_radius > 0.0f);
}

// WHY: P20 Track B1 — an instance mask may ride inside the register-resident batch
// WHY: kernel only when every contribution is a pure function of pixel coordinates
// WHY: plus shape uniforms: drawn shapes only, so no pixel reads (parametric blendif),
// WHY: no AI pass, no raster lookup, no blur/feather refinement and no mask export.
static inline bool mask_batch_inlinable(const ModuleMask& m, bool export_masks) {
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
struct ExposureFold {
  bool foldable = false;
  size_t count = 0;
  ExposureParams eff{};
};

static ExposureFold fold_exposure_stack(const std::vector<ExposureParams>& list, bool export_masks) {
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
  if (n < 2 || !std::isfinite(b_acc) || !std::isfinite(ev_acc) || !(s_acc > 0.0f)) return out;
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
static MaskEvalUniforms build_mask_eval_uniforms(const ModuleMask& mask, uint32_t w, uint32_t h,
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
static constexpr size_t kBatchMaxInstances = 64u;

static inline void ensure_buf_opts(id<MTLDevice> dev,
                                   id<MTLBuffer> __strong& buf,
                                   size_t bytes,
                                   MTLResourceOptions opts) {
  if (!buf || buf.length < bytes) {
    buf = [dev newBufferWithLength:std::max<size_t>(bytes, 64u) options:opts];
  }
}

static uint64_t hash_ai_geo_key(uint64_t raw_gen, bool is_rgb, const float cam_to_rec2020[9],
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

// Matrix & Color Space Helpers (Exact Linear Matrices, D65)
static constexpr float kRec2020ToSrgb[9] = {
     1.6604910f, -0.5876411f, -0.0728499f,
    -0.1245505f,  1.1328999f, -0.0083494f,
    -0.0181508f, -0.1005789f,  1.1187297f,
};
static constexpr float kRec2020ToDisplayP3[9] = {
     1.3435782f, -0.2821797f, -0.0613986f,
    -0.0652975f,  1.0757879f, -0.0104905f,
     0.0028218f, -0.0195985f,  1.0167767f,
};
static constexpr float kRec2020ToAdobeRGB[9] = {
     1.1797160f, -0.1292556f, -0.0504604f,
     0.0000000f,  1.0000000f,  0.0000000f,
    -0.0183735f, -0.0445770f,  1.0629505f,
};
static constexpr float kIdentity3[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
static constexpr float kRec2020ToXYZ[9] = {
    0.6369580f, 0.1446169f, 0.1688810f,
    0.2627002f, 0.6779981f, 0.0593017f,
    0.0000000f, 0.0280727f, 1.0609851f,
};
static constexpr float kXYZToRec2020[9] = {
     1.7166512f, -0.3556708f, -0.2533663f,
    -0.6666844f,  1.6164812f,  0.0157685f,
     0.0176399f, -0.0427706f,  0.9421031f,
};
static constexpr float kCAT16[9] = {
     0.401288f,  0.650173f, -0.051461f,
    -0.250268f,  1.204414f,  0.045854f,
    -0.002079f,  0.048952f,  0.953127f,
};
static constexpr float kCAT16Inv[9] = {
     1.8620679f, -1.0112546f,  0.1491868f,
     0.3875265f,  0.6214474f, -0.0089740f,
    -0.0158415f, -0.0341229f,  1.0499644f,
};

template <typename T>
static void mat3_mul(const T A[9], const T B[9], T C[9]) {
  for (int r = 0; r < 3; ++r)
    for (int c = 0; c < 3; ++c)
      C[r * 3 + c] = A[r * 3 + 0] * B[0 * 3 + c] + A[r * 3 + 1] * B[1 * 3 + c] + A[r * 3 + 2] * B[2 * 3 + c];
}

template <typename T>
static bool mat3_inv(const T m[9], T inv[9]) {
  const double a = m[0], b = m[1], c = m[2], d = m[3], e = m[4], f = m[5], g = m[6], h = m[7], i = m[8];
  const double det = a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g);
  if (std::fabs(det) < 1e-14) return false;
  const double id = 1.0 / det;
  inv[0] = T((e * i - f * h) * id); inv[1] = T((c * h - b * i) * id); inv[2] = T((b * f - c * e) * id);
  inv[3] = T((f * g - d * i) * id); inv[4] = T((a * i - c * g) * id); inv[5] = T((c * d - a * f) * id);
  inv[6] = T((d * h - e * g) * id); inv[7] = T((b * g - a * h) * id); inv[8] = T((a * e - b * d) * id);
  return true;
}

static void mat3_vec(const float M[9], const float v[3], float o[3]) {
  o[0] = M[0] * v[0] + M[1] * v[1] + M[2] * v[2];
  o[1] = M[3] * v[0] + M[4] * v[1] + M[5] * v[2];
  o[2] = M[6] * v[0] + M[7] * v[1] + M[8] * v[2];
}

static void compute_channelmixerrgb_matrix(const ChannelMixerRGBParams& p, float out_m[9]) {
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

static constexpr double kAgXWhiteXY[2] = {0.3127, 0.3290};  // D65

static void agx_base_primaries_xy(int32_t base_primaries, double xy[3][2]) {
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

static void agx_primaries_to_xyz(const double xy[3][2], double m[9]) {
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

static void agx_shifted_xy(const double base_xy[3][2], const double widen[3],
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

static void build_agx_matrices(const AgXParams& p, float inset[9], float outset[9]) {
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

static void build_inset_matrix(float r_in, float g_in, float b_in, float out_m[9]) {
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

static void set_mat3_rows(simd_float4& r0, simd_float4& r1, simd_float4& r2, const float m[9]) {
  r0 = simd_float4{m[0], m[1], m[2], 0.0f};
  r1 = simd_float4{m[3], m[4], m[5], 0.0f};
  r2 = simd_float4{m[6], m[7], m[8], 0.0f};
}

// ============================================================================
// Stage 2.5 shared geometry builder - the ONE source of truth for the ashift
// homography H, Brown-Conrady k1/k2 and pixel aspect par used by BOTH the
// render pipeline (ashift_lens_warp_f4, Stage 2.5) and the AI mask snapshot /
// canonical sensor export (ai_mask_preview_sample_f4 / ai_mask_sensor_refine_f4),
// so AI masks can never drift from the render geometry again (v0.9.3 fix).
// Returns need_geo (the Stage 2.5 dispatch condition) and identity_geo (the
// ashift_lens_warp_f4 is_identity_geo fast path, mirrored host-side).
// ============================================================================
static bool build_ashift_lens_uniforms(const PipeState& state,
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

static void compute_gamut_xyz_mats(const float omat[9], float ox[9], float ix[9]) {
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

static const uint32_t kPointwiseStageOrder[] = {
    STAGE_COLORIN, STAGE_EXPOSURE, STAGE_TONEEQUAL, STAGE_CHANNELMIXER,
    STAGE_PRIMARIES, STAGE_NEGADOCTOR, STAGE_RGBLEVELS, STAGE_COLOREQUAL,
    STAGE_COLORBALANCERGB, STAGE_COLORHARMONIZER, STAGE_MONOCHROME,
    STAGE_COLORCONTRAST, STAGE_SPLITTONING, STAGE_GRADUATEDND,
    STAGE_VIGNETTE,
    // P18 Track B — Pro Color Engine stages sit right before the view transform
    STAGE_CURVES_LUMA, STAGE_CURVES_RGB, STAGE_CURVES_HUE,
    STAGE_COLORSLICE, STAGE_SKINUNIFORMITY, STAGE_HALATION,
    STAGE_SIGMOID, STAGE_AGX, STAGE_FILMICRGB,
    STAGE_SPEKTRAFILM, STAGE_GRAIN_DITHER};

static void dispatch_2d(id<MTLComputeCommandEncoder> enc,
                        id<MTLComputePipelineState> pso,
                        uint32_t w, uint32_t h,
                        uint32_t tw = 16, uint32_t th = 16) {
  [enc setComputePipelineState:pso];
  [enc dispatchThreadgroups:MTLSizeMake((w + tw - 1) / tw, (h + th - 1) / th, 1)
      threadsPerThreadgroup:MTLSizeMake(tw, th, 1)];
}

static void bind_dispatch(id<MTLComputeCommandEncoder> enc,
                          id<MTLComputePipelineState> pso,
                          uint32_t gw, uint32_t gh,
                          bool& cb_has_work, uint32_t& dispatch_count,
                          std::initializer_list<id<MTLBuffer>> bufs,
                          const void* udata, size_t ulen,
                          std::initializer_list<id<MTLTexture>> texs = {},
                          id<MTLBuffer> trailing_buf = nil,
                          uint32_t tw = 16, uint32_t th = 16) {
  NSUInteger bi = 0, ti = 0;
  for (id<MTLBuffer> b : bufs) [enc setBuffer:b offset:0 atIndex:bi++];
  if (udata && ulen) [enc setBytes:udata length:ulen atIndex:bi++];
  if (trailing_buf) [enc setBuffer:trailing_buf offset:0 atIndex:bi++];
  for (id<MTLTexture> t : texs) [enc setTexture:t atIndex:ti++];
  dispatch_2d(enc, pso, gw, gh, tw, th);
  cb_has_work = true;
  dispatch_count += 1;
}

static uint32_t resolve_effective_flip(const FlipParams& fp, const RawImageInfo& info) {
  if (!fp.enabled) return 0u;
  if (fp.orientation < 0) return uint32_t(info.flip);
  if (fp.orientation == 3) return 3u;
  if (fp.orientation == 5) return 5u;
  if (fp.orientation == 6) return 6u;
  return 0u;
}

static void flush_cb(id<MTLCommandQueue> q,
                     id<MTLCommandBuffer> __strong& cb,
                     id<MTLComputeCommandEncoder> __strong& enc,
                     bool& cb_has_work,
                     bool wait_host,
                     bool& sync_failed,
                     std::string& sync_err,
                     const char* tag) {
  if (!cb_has_work) return;
  [enc endEncoding];
  [cb commit];
  if (wait_host) {
    [cb waitUntilCompleted];
    if (!sync_failed && cb.error) {
      sync_failed = true;
      sync_err = std::string("Metal command buffer error (") + tag + "): " +
                 cb.error.localizedDescription.UTF8String;
    }
  }
  cb = [q commandBuffer];
  enc = [cb computeCommandEncoder];
  cb_has_work = false;
}

}  // namespace

MetalEngine::MetalEngine() = default;
MetalEngine::~MetalEngine() = default;

void MetalEngine::commit_cache_state(const CacheCommit& c) {
  if (c.demosaic) {
    demosaic_cache_valid_ = true;
    cached_wb_[0] = c.wb[0]; cached_wb_[1] = c.wb[1]; cached_wb_[2] = c.wb[2];
    cached_hl_ = c.hl; cached_raw_denoise_ = c.raw_denoise;
    cached_raw_denoise_str_ = c.raw_denoise_str;
    cached_raw_denoise_blend_ = c.raw_denoise_blend;
  }
  if (c.spatial) { spatial_cache_valid_ = true; cached_spatial_hash_ = c.spatial_hash; }
  if (c.te) cached_te_hash_ = c.te_hash;
  if (c.mask_exp) cached_mask_exp_hash_ = c.mask_exp_hash;
  if (c.mask_cb) cached_mask_cb_hash_ = c.mask_cb_hash;
}

void MetalEngine::invalidate_cache_state() {
  demosaic_cache_valid_ = false;
  spatial_cache_valid_ = false;
  ai_preview_valid_ = false;
  ai_preview_bgra_valid_ = false;
  cached_spatial_hash_ = 0;
  cached_te_hash_ = 0;
  cached_mask_exp_hash_ = 0;
  cached_mask_cb_hash_ = 0;
  cached_wb_[0] = cached_wb_[1] = cached_wb_[2] = 0.0f;
  cached_hl_ = false;
  cached_raw_denoise_ = false;
  cached_raw_denoise_str_ = 0.0f;
  cached_raw_denoise_blend_ = 0.0f;
}

bool MetalEngine::init(const std::string& metallib_path, std::string& err) {
  id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
  if (!dev) { err = "No Apple Silicon Metal device found"; return false; }
  id<MTLCommandQueue> q = [dev newCommandQueue];
  if (!q) { err = "Failed to create Metal command queue"; return false; }
  return init_shared(dev, q, metallib_path, err);
}

bool MetalEngine::init_shared(id<MTLDevice> dev, id<MTLCommandQueue> shared_q,
                              const std::string& metallib_path, std::string& err) {
  device_ = dev;
  queue_ = shared_q;
  if (!device_ || !queue_) { err = "Invalid Metal device or command queue"; return false; }

  NSError* nserr = nil;
  NSURL* url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:metallib_path.c_str()]];
  spatial_lib_ = [device_ newLibraryWithURL:url error:&nserr];
  if (!spatial_lib_) {
    err = std::string("Failed to load spatial_kernels.metallib at '") + metallib_path + "': " +
          (nserr ? nserr.localizedDescription.UTF8String : "unknown");
    return false;
  }

  struct PsoSlot {
    id<MTLComputePipelineState> __strong* slot;
    NSString* name;
  };
  const PsoSlot kPsoTable[] = {
      {&pso_rcd_f4_, @"rawprepare_rcd_singlepass_sram_f4"},
      {&pso_xtrans_f4_, @"xtrans_demosaic_f4"},
      {&pso_flip_crop_f4_, @"flip_crop_scale_f4"},
      {&pso_flip_transpose_f4_, @"flip_transpose_tiled_f4"},
      {&pso_mask_eval_f4_, @"mask_eval_f4"},
      {&pso_mask_blur_sep_f4_, @"mask_blur_sep_f4"},
      {&pso_combine_ai_drawn_mask_, @"combine_ai_and_drawn_mask_f32"},
      {&pso_exposure_f4_, @"exposure_inst_f4"},
      // WHY: P20 Track B1 — register-resident multi-instance batch pipelines
      {&pso_exposure_multi_f4_, @"exposure_multi_f4"},
      {&pso_colorbalancergb_multi_f4_, @"colorbalancergb_multi_f4"},
      {&pso_te_ext_f4_, @"toneequal_q4_extract_f4"},
      {&pso_te_q4_h_, @"toneequal_filter_q4_h"},
      {&pso_te_q4_v_, @"toneequal_filter_q4_v"},
      {&pso_te_apply_f4_, @"toneequal_apply_f4"},
      {&pso_denoise_f4_, @"denoise_dual_sram_f4"},
      {&pso_diffuse_f4_, @"diffuse_sram4_f4"},
      {&pso_chmix_f4_, @"channelmixerrgb_f4"},
      {&pso_colorequal_f4_, @"colorequal_f4"},
      {&pso_pack16_f4_, @"colorout_pack16_f4"},
      {&pso_pack8_f4_, @"colorout_pack8_f4"},
      {&pso_blit_f4_, @"colorout_blit_f4"},
      {&pso_scopes_f4_, @"compute_scopes_f4"},
      {&pso_hdr_gainmap_f4_, @"hdr_gainmap_from_sdr_f4"},
      {&pso_ai_preview_bgra_, @"ai_preview_bgra8_from_f4"},
      {&pso_ai_mask_preview_sample_, @"ai_mask_preview_sample_f4"},
      {&pso_ai_mask_refine_, @"ai_mask_guided_refine_f4"},
      {&pso_ai_mask_sensor_refine_, @"ai_mask_sensor_refine_f4"},
      {&pso_hotpixels_u16_, @"hotpixels_bayer_u16"},
      {&pso_cacorrect_rgb_f4_, @"cacorrect_rgb_f4"},
      {&pso_ashift_lens_f4_, @"ashift_lens_warp_f4"},
      {&pso_lens_blur_h_f4_, @"lens_radial_blur_h_f4"},
      {&pso_lens_sharp_v_f4_, @"lens_radial_sharpen_v_f4"},
      {&pso_hazeremoval_f4_, @"hazeremoval_f4"},
      {&pso_lut3d_f4_, @"lut3d_apply_f4"},
      {&pso_local_contrast_f4_, @"local_contrast_f4"},
      {&pso_bilat_f4_, @"bilat_l1_1x2_f4"},
      {&pso_blurs_censor_f4_, @"blurs_censor_f4"},
      {&pso_borders_f4_, @"borders_enlarge_f4"},
        // P18 Track A — non-destructive retouch (heal / clone / PatchMatch remove)
      {&pso_retouch_clone_f4_, @"retouch_clone_f4"},
      {&pso_retouch_heal_seed_f4_, @"retouch_heal_seed_f4"},
      {&pso_retouch_heal_relax_f4_, @"retouch_heal_relax_f4"},
      {&pso_retouch_heal_apply_f4_, @"retouch_heal_apply_f4"},
      {&pso_retouch_pm_search_f4_, @"retouch_pm_search_f4"},
      {&pso_retouch_pm_apply_f4_, @"retouch_pm_apply_f4"},
      // P18 Track B — Programmable Pro Color Engine (pro_color_fp32.metal)
      {&pso_hal_extract_q4_f4_, @"halation_extract_q4_f4"},
      {&pso_hal_blur_h_f4_, @"halation_blur_h_f4"},
      {&pso_hal_blur_v_f4_, @"halation_blur_v_f4"},
      {&pso_hal_composite_f4_, @"halation_composite_f4"},
    // P18 Track C — live GPU pro scopes + ICC soft-proof
    {&pso_clear_pro_scopes_, @"clear_pro_scopes_f4"},
    {&pso_compute_pro_scopes_, @"compute_pro_scopes_f4"},
    {&pso_render_pro_scopes_, @"render_pro_scopes_tex_f4"},
    {&pso_softproof_blit_, @"softproof_colorout_blit_f4"},
    {&pso_softproof_pack16_, @"softproof_colorout_pack16_f4"},
    {&pso_softproof_pack8_, @"softproof_colorout_pack8_f4"},
      /// P19 Track B — unlimited multi-instance compiled layer DAG
    {&pso_layer_dag_f4_, @"layer_dag_apply_f4"},
    {&pso_layer_dag_finish_f4_, @"layer_dag_finish_f4"},
  };
  for (const auto& entry : kPsoTable) {
    id<MTLFunction> fn = [spatial_lib_ newFunctionWithName:entry.name];
    if (!fn) { err = std::string("Missing Metal kernel: ") + entry.name.UTF8String; return false; }
    NSError* pe = nil;
    *entry.slot = [device_ newComputePipelineStateWithFunction:fn error:&pe];
    if (!*entry.slot) {
      err = std::string("PSO compile failed for ") + entry.name.UTF8String;
      return false;
    }
  }

  buf_dummy_f32_ = [device_ newBufferWithLength:64 options:MTLResourceStorageModePrivate];
  buf_audit_ = [device_ newBufferWithLength:sizeof(uint32_t) * 2 options:MTLResourceStorageModeShared];
  {
    MTLTextureDescriptor* ldtd = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                                                  width:1 height:1 mipmapped:NO];
    ldtd.usage = MTLTextureUsageShaderWrite;
    ldtd.storageMode = MTLStorageModeShared;
    tex_layer_dummy_ = [device_ newTextureWithDescriptor:ldtd];
  }
  buf_scopes_hist_ = [device_ newBufferWithLength:sizeof(uint32_t) * 1024 options:MTLResourceStorageModeShared];
  // P18 Track C — lightweight scope metrics + identity soft-proof 3D LUT fallback.
  buf_scope_metrics_ = [device_ newBufferWithLength:sizeof(uint32_t) * 16 options:MTLResourceStorageModeShared];
  {
    SoftProofLut ident = softproof_identity_lut();
    const int kn = SoftProofLut::kSize;
    MTLTextureDescriptor* ltd = [MTLTextureDescriptor new];
    ltd.textureType = MTLTextureType3D;
    ltd.pixelFormat = MTLPixelFormatRGBA32Float;
    ltd.width = kn; ltd.height = kn; ltd.depth = kn;
    ltd.mipmapLevelCount = 1;
    ltd.storageMode = MTLStorageModeShared;
    ltd.usage = MTLTextureUsageShaderRead;
    tex_softproof_lut_ = [device_ newTextureWithDescriptor:ltd];
    if (tex_softproof_lut_) {
      [tex_softproof_lut_ replaceRegion:MTLRegionMake3D(0, 0, 0, kn, kn, kn)
                            mipmapLevel:0 slice:0
                              withBytes:ident.rgba.data()
                            bytesPerRow:size_t(kn) * 4 * sizeof(float)
                          bytesPerImage:size_t(kn) * kn * 4 * sizeof(float)];
    }
    softproof_lut_key_ = "identity";
    softproof_profile_label_ = "identity";
    softproof_lut_gamut_valid_ = false;
  }

  fuser_ = std::make_unique<ShaderGraphFuser>(device_, spatial_lib_);
  ane_ = std::make_unique<AneEngine>(device_);
  neural_ = std::make_unique<NeuralDenoiseSrEngine>();
  return true;
}

bool MetalEngine::load_raw(const std::string& path, std::string& err) {
  invalidate_cache_state();
  raster_cache_.clear();
  if (!load_raw_zero_copy(device_, path, raw_, err)) return false;
  ++raw_generation_;
  return true;
}

void MetalEngine::set_preloaded_raw(LoadedRaw&& raw) {
  invalidate_cache_state();
  raster_cache_.clear();
  raw_ = std::move(raw);
  ++raw_generation_;
}

bool MetalEngine::ensure_buffers(uint32_t full_w, uint32_t full_h, uint32_t work_w, uint32_t work_h) {
  const MTLResourceOptions priv = MTLResourceStorageModePrivate;
  const MTLResourceOptions shared = MTLResourceStorageModeShared;

  if (full_w != alloc_full_w_ || full_h != alloc_full_h_) {
    buf_demosaic_f4_ = [device_ newBufferWithLength:size_t(full_w) * full_h * sizeof(float) * 4 options:priv];
    alloc_full_w_ = full_w;
    alloc_full_h_ = full_h;
    demosaic_cache_valid_ = false;
    spatial_cache_valid_ = false;
  }

  if (work_w != alloc_work_w_ || work_h != alloc_work_h_) {
    const size_t npix = size_t(work_w) * work_h;
    const size_t f4_bytes = npix * sizeof(float) * 4;
    for (id<MTLBuffer> __strong* b : {&buf_spatial_cache_f4_, &buf_ping_f4_, &buf_pong_f4_}) {
      *b = [device_ newBufferWithLength:f4_bytes options:shared];
    }
    buf_orig_f4_ = [device_ newBufferWithLength:f4_bytes options:priv];
    for (id<MTLBuffer> __strong* b : {&buf_mask_f32_, &buf_mask_drawn_f32_, &buf_mask_exp_f32_, &buf_mask_cb_f32_}) {
      *b = [device_ newBufferWithLength:npix * sizeof(float) options:shared];
    }
    ensure_buf_opts(device_, buf_out_pack_, npix * sizeof(uint16_t) * 4, shared);

    te_map_w_ = std::max(1u, (work_w + 3u) / 4u);
    te_map_h_ = std::max(1u, (work_h + 3u) / 4u);
    const size_t te_bytes = size_t(te_map_w_) * te_map_h_ * sizeof(float);
    buf_te_q4_a_ = [device_ newBufferWithLength:te_bytes options:priv];
    buf_te_q4_b_ = [device_ newBufferWithLength:te_bytes options:priv];
    MTLTextureDescriptor* td =
        [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatR32Float
                                                           width:te_map_w_ height:te_map_h_ mipmapped:NO];
    td.storageMode = MTLStorageModePrivate;
    td.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
    tex_te_q4_ = [device_ newTextureWithDescriptor:td];

    // P18 Track B: quarter-resolution halation / bloom pyramid scratch (private,
    // GPU-only). Sized from the working resolution like the tone-equalizer map.
    hal_q_w_ = std::max(1u, (work_w + 3u) / 4u);
    hal_q_h_ = std::max(1u, (work_h + 3u) / 4u);
    const size_t hal_bytes = size_t(hal_q_w_) * hal_q_h_ * sizeof(float) * 4;
    for (id<MTLBuffer> __strong* b : {&buf_hal_q4_a_, &buf_hal_q4_b_, &buf_hal_q4_c_, &buf_hal_q4_d_}) {
      *b = [device_ newBufferWithLength:hal_bytes options:priv];
    }

    alloc_work_w_ = work_w;
    alloc_work_h_ = work_h;
    spatial_cache_valid_ = false;
    cached_te_hash_ = 0;
    cached_mask_exp_hash_ = 0;
    cached_mask_cb_hash_ = 0;
  }
  return true;
}

bool MetalEngine::ensure_rasters(const PipeState& state, std::string& err) {
  namespace fs = std::filesystem;
  for (const auto& rf : state.rasterfiles) {
    if (!rf.enabled) continue;
    std::string full_path;
    if (!resolve_raster_mask_path(rf, raster_root_override_, full_path, err)) return false;
    std::error_code ec;
    uint64_t fsz = fs::file_size(full_path, ec);
    auto it = raster_cache_.find(rf.multi_priority);
    if (it != raster_cache_.end() && it->second.path == full_path &&
        it->second.file_size == fsz && it->second.space == rf.space &&
        it->second.exif_orientation == raw_.info.exif_orientation) {
      continue;
    }
    LoadedRaster lr{nil, 0, 0, full_path, rf.space, raw_.info.exif_orientation, fsz};
    if (!load_raster_mask_oriented_zero_copy(device_, full_path, rf.space,
                                             raw_.info.rawprepare_width, raw_.info.rawprepare_height,
                                             raw_.info.exif_orientation, lr.buf, lr.w, lr.h, err)) {
      return false;
    }
    raster_cache_[rf.multi_priority] = std::move(lr);
    cached_mask_exp_hash_ = 0;
    cached_mask_cb_hash_ = 0;
  }
  return true;
}

bool MetalEngine::ensure_lut3d(const Lut3DParams& p, std::string& err) {
  if (!p.enabled || p.filepath.empty()) return true;
  if (lut3d_cache_.tex != nil && lut3d_cache_.path == p.filepath) return true;
  CubeLut3D cube;
  if (!load_cube_lut3d(p.filepath, cube, err)) return false;
  MTLTextureDescriptor* td = [[MTLTextureDescriptor alloc] init];
  td.textureType = MTLTextureType3D;
  td.pixelFormat = MTLPixelFormatRGBA32Float;
  td.width = cube.size;
  td.height = cube.size;
  td.depth = cube.size;
  td.storageMode = MTLStorageModeShared;
  td.usage = MTLTextureUsageShaderRead;
  id<MTLTexture> tex = [device_ newTextureWithDescriptor:td];
  if (!tex) { err = "Failed to allocate Metal 3D LUT texture"; return false; }
  [tex replaceRegion:MTLRegionMake3D(0, 0, 0, cube.size, cube.size, cube.size)
         mipmapLevel:0 slice:0
           withBytes:cube.rgba.data()
         bytesPerRow:size_t(cube.size) * 4 * sizeof(float)
       bytesPerImage:size_t(cube.size) * cube.size * 4 * sizeof(float)];
  lut3d_cache_.tex = tex;
  lut3d_cache_.path = p.filepath;
  std::memcpy(lut3d_cache_.dom_min, cube.domain_min, sizeof(cube.domain_min));
  std::memcpy(lut3d_cache_.dom_max, cube.domain_max, sizeof(cube.domain_max));
  return true;
}

// -----------------------------------------------------------------------------
// P18 Track C — live GPU pro scopes + ColorSync ICC soft-proof 3D LUT
// -----------------------------------------------------------------------------
bool MetalEngine::ensure_scope_resources() {
if (!buf_scope_metrics_) {
  buf_scope_metrics_ = [device_ newBufferWithLength:sizeof(uint32_t) * 16
                                           options:MTLResourceStorageModeShared];
}
if (!buf_vs_density_) {
  buf_vs_density_ = [device_ newBufferWithLength:256u * 256u * sizeof(uint32_t)
                                         options:MTLResourceStorageModeShared];
  buf_wf_density_ = [device_ newBufferWithLength:256u * 128u * sizeof(uint32_t)
                                         options:MTLResourceStorageModeShared];
  buf_pd_density_ = [device_ newBufferWithLength:384u * 128u * sizeof(uint32_t)
                                         options:MTLResourceStorageModeShared];
}
if (!tex_scope_vs_) {
  auto make = [&](uint32_t w, uint32_t h) -> id<MTLTexture> {
    MTLTextureDescriptor* td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                                                 width:w
                                                                                height:h
                                                                             mipmapped:NO];
    td.storageMode = MTLStorageModeShared;
    td.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
    return [device_ newTextureWithDescriptor:td];
  };
  tex_scope_vs_ = make(256u, 256u);
  tex_scope_wf_ = make(256u, 128u);
  tex_scope_pd_ = make(384u, 128u);
}
return buf_scope_metrics_ && buf_vs_density_ && buf_wf_density_ && buf_pd_density_ &&
       tex_scope_vs_ && tex_scope_wf_ && tex_scope_pd_;
}

bool MetalEngine::ensure_softproof_lut(const SoftProofParams& sp, const ColorOutParams& co,
                                     bool soft_proof_active, std::string& err) {
std::string target;
std::string icc_path;
int32_t intent = 1;  // relative colorimetric for the gamut probe
if (soft_proof_active) {
  target = sp.profile;
  icc_path = sp.icc_path;
  intent = sp.intent;
} else {
  if (!co.icc_file.empty()) {
    target = co.icc_file;
  } else {
    switch (co.color_space) {
      case OutputColorSpace::DisplayP3: target = "display-p3"; break;
      case OutputColorSpace::AdobeRGB: target = "adobe-rgb"; break;
      case OutputColorSpace::Rec2020: target = "rec2020"; break;
      case OutputColorSpace::CustomICC: target = co.icc_file; break;
      case OutputColorSpace::SRGB:
      default: target = co.display_p3 ? "display-p3" : "srgb"; break;
    }
  }
}
std::string label, icc_file, rerr;
if (!softproof_resolve_target(target, icc_path, label, icc_file, rerr)) {
  if (soft_proof_active) { err = rerr; return false; }
  // An unresolvable display gamut must never fail a render: keep identity metrics.
  if (softproof_lut_key_ != "identity") {
    SoftProofLut ident = softproof_identity_lut();
    const int kn = SoftProofLut::kSize;
    if (tex_softproof_lut_) {
      [tex_softproof_lut_ replaceRegion:MTLRegionMake3D(0, 0, 0, kn, kn, kn)
                            mipmapLevel:0 slice:0
                              withBytes:ident.rgba.data()
                            bytesPerRow:size_t(kn) * 4 * sizeof(float)
                          bytesPerImage:size_t(kn) * kn * 4 * sizeof(float)];
    }
    softproof_lut_key_ = "identity";
    softproof_profile_label_ = "identity";
    softproof_lut_gamut_valid_ = false;
  }
  return true;
}
const std::string key = label + "|" + icc_file + "|" + std::to_string(intent);
if (key == softproof_lut_key_ && tex_softproof_lut_ != nil) return true;
SoftProofLut lut;
std::string lerr;
if (!softproof_build_lut(target, icc_path, intent, lut, lerr) || !tex_softproof_lut_) {
  if (soft_proof_active) {
    err = lerr.empty() ? "SOFT_PROOF_LUT_FAILED: cannot build the soft-proof 3D LUT" : lerr;
    return false;
  }
  softproof_lut_key_ = key;
  softproof_profile_label_ = label;
  softproof_lut_gamut_valid_ = false;
  return true;
}
const int kn = SoftProofLut::kSize;
[tex_softproof_lut_ replaceRegion:MTLRegionMake3D(0, 0, 0, kn, kn, kn)
                      mipmapLevel:0 slice:0
                        withBytes:lut.rgba.data()
                      bytesPerRow:size_t(kn) * 4 * sizeof(float)
                    bytesPerImage:size_t(kn) * kn * 4 * sizeof(float)];
softproof_lut_key_ = key;
softproof_profile_label_ = label;
softproof_lut_gamut_valid_ = lut.gamut_valid;
return true;
}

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
  ctx.cb_has_work = true;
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
      bind_dispatch(ctx.enc, pso_mask_blur_sep_f4_, ctx.work_w, ctx.work_h, ctx.cb_has_work, ctx.stats.dispatch_count,
                    {dst_mask_buf, buf_mask_scratch_a_f32_, img_buf}, &bu, sizeof(bu));
      bu.dir = 1u;
      bind_dispatch(ctx.enc, pso_mask_blur_sep_f4_, ctx.work_w, ctx.work_h, ctx.cb_has_work, ctx.stats.dispatch_count,
                    {buf_mask_scratch_a_f32_, dst_mask_buf, img_buf}, &bu, sizeof(bu));
      ctx.stats.mask_passes += 2;
    }
  }
}

static float ai_preview_exposure_gain_rec2020(const float* px, uint32_t w, uint32_t h) {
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

bool MetalEngine::compute_ai_mask_into_buf(RenderCtx& ctx, id<MTLBuffer> img_buf, const AiMaskSpec& spec,
                                           float opacity, bool invert_override, const CropParams& crop,
                                           const AShiftLensUniforms* geo_alu, bool geo_has_warp) {
  const double t0 = now_ms();
  const uint32_t max_side = 1280u, w = ctx.work_w, h = ctx.work_h;
  id<MTLBuffer> sensor_img = ai_preview_sensor_frame();
  const uint32_t sensor_w = ctx.full_w, sensor_h = ctx.full_h;
  const bool can_snapshot = (sensor_img != nil) && sensor_w > 0 && sensor_h > 0;
  const simd_float4 crop_v{crop.enabled ? crop.cx : 0.0f, crop.enabled ? crop.cy : 0.0f,
                           crop.enabled ? crop.cw : 1.0f, crop.enabled ? crop.ch : 1.0f};
  auto flush_wait = [&](const char* tag) -> bool {
    flush_cb(queue_, ctx.cb, ctx.enc, ctx.cb_has_work, true, ctx.sync_failed, ctx.sync_err, tag);
    if (ctx.sync_failed) { ctx.err = ctx.sync_err; return false; }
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
    ai_preview_bgra_valid_ = false;
  }

  id<MTLBuffer> prev_buf = buf_ai_preview_bgra_, preview_src = img_buf;
  uint32_t preview_src_w = w, preview_src_h = h;
  if (can_snapshot && pw > 0 && ph > 0) {
    if (!buf_ai_preview_f4_ || ai_preview_w_ != pw || ai_preview_h_ != ph) {
      buf_ai_preview_f4_ = [device_ newBufferWithLength:size_t(pw) * ph * sizeof(float) * 4
                                               options:MTLResourceStorageModeShared];
      ai_preview_w_ = pw; ai_preview_h_ = ph;
      ai_preview_valid_ = ai_preview_bgra_valid_ = false;
      ai_preview_exposure_ = 1.0f;
    }
    const uint64_t geo_key = hash_ai_geo_key(
        raw_generation_, raw_.info.is_rgb_input, cam_to_rec2020_active_,
        ctx.flip_mode, crop, pw, ph, sensor_w, sensor_h, geo_alu, geo_has_warp);
    if (ai_preview_geo_key_ != geo_key) {
      ai_preview_geo_key_ = geo_key;
      ai_preview_valid_ = ai_preview_bgra_valid_ = false;
    }
    if (!ai_preview_valid_) {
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
      bind_dispatch(ctx.enc, pso_ai_mask_preview_sample_, pw, ph, ctx.cb_has_work, ctx.stats.dispatch_count,
                    {sensor_img, buf_ai_preview_f4_}, &su, sizeof(su));
      if (!flush_wait("ai_preview_sample")) return false;
      ai_preview_exposure_ = raw_.info.is_rgb_input
          ? 1.0f
          : ai_preview_exposure_gain_rec2020(static_cast<const float*>(buf_ai_preview_f4_.contents), pw, ph);
      ai_preview_valid_ = true;
      ai_preview_bgra_valid_ = false;
    }
    if (std::fabs(ai_preview_exposure_ - 1.0f) > 1e-4f) ctx.stats.ai_preview_exposure = ai_preview_exposure_;
    preview_src = buf_ai_preview_f4_;
    preview_src_w = pw; preview_src_h = ph;
  }

  const uint64_t frame_key = hash_ai_geo_key(
      raw_generation_, raw_.info.is_rgb_input, cam_to_rec2020_active_, ctx.flip_mode, crop, pw, ph,
      uint32_t(std::lround((can_snapshot ? ai_preview_exposure_ : 1.0f) * 10000.0f)), 0u, geo_alu, geo_has_warp);
  if (!can_snapshot || !ai_preview_bgra_valid_ || ai_preview_bgra_key_ != frame_key) {
    AiPreviewUniforms pu{preview_src_w, preview_src_h, pw, ph, can_snapshot ? ai_preview_exposure_ : 1.0f, 0, 0, 0};
    bind_dispatch(ctx.enc, pso_ai_preview_bgra_, pw, ph, ctx.cb_has_work, ctx.stats.dispatch_count,
                  {preview_src, prev_buf}, &pu, sizeof(pu));
    if (!flush_wait("ai_preview_bgra")) { ai_preview_bgra_valid_ = false; return false; }
    ai_preview_bgra_valid_ = can_snapshot;
    if (can_snapshot) ai_preview_bgra_key_ = frame_key;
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
    if (!ane_->compute_ai_mask_f32(pbytes, pw, ph, 1u, sam_spec, coarse_buf, mw, mh,
                                 backend, ane_ms, ctx.err, frame_key, &encoder_ms, &prompt_ms,
                                 &birefnet_ms, &disk_cache_hit, &biref_disk_cache_hit,
                                 &disk_load_ms) || !coarse_buf) {
    if (ctx.err.empty()) ctx.err = "AI mask CoreML inference failed";
    return false;
  }

  // Encode guided refinement directly onto ctx.enc (zero CPU/GPU sync bubble unless host export needs it).
  ru.raw_mask_w = mw; ru.raw_mask_h = mh;
  bind_dispatch(ctx.enc, pso_ai_mask_refine_, w, h, ctx.cb_has_work, ctx.stats.dispatch_count,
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
      bind_dispatch(ctx.enc, pso_ai_mask_sensor_refine_, sensor_w, sensor_h, ctx.cb_has_work, ctx.stats.dispatch_count,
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
      bind_dispatch(ctx.enc, pso_combine_ai_drawn_mask_, ctx.work_w, ctx.work_h, ctx.cb_has_work, ctx.stats.dispatch_count,
                    {buf_mask_f32_, buf_mask_drawn_f32_, dst_mask_buf}, &cmu, sizeof(cmu));
      ctx.stats.mask_passes += 1;
    }
  } else {
    encode_mask_f4(ctx, img_buf, dst_mask_buf, m, state.crop);
  }
  if (state.export_masks && !state.export_masks_prefix.empty() && !op_name.empty()) {
    flush_cb(queue_, ctx.cb, ctx.enc, ctx.cb_has_work, true, ctx.sync_failed, ctx.sync_err, "export_mask");
    if (ctx.sync_failed) { ctx.err = ctx.sync_err; return false; }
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
                                     uint64_t cached_hash, bool& commit_flag, uint64_t& commit_hash,
                                     id<MTLBuffer> __strong& out_mask_buf, bool& out_needs_mask) {
  out_needs_mask = false;
  out_mask_buf = buf_mask_f32_;
  if (!mask_has_active(m)) return true;
  if (cache_slot) {
    out_mask_buf = cache_buf;
    uint64_t mh = hash_mask(m, ctx.work_w, ctx.work_h, ctx.flip_mode, state.crop) ^
                  (mask_needs_pixels(m) ? content_hash : 0ULL);
    if (mh == 0ULL) mh = 1ULL;
    if (mh == cached_hash) { out_needs_mask = true; return true; }
    commit_flag = true; commit_hash = mh;
  }
  return encode_module_mask(ctx, state, img_buf, m, op_name, priority, out_mask_buf, out_needs_mask);
}

void MetalEngine::encode_toneequal_map(RenderCtx& ctx, id<MTLBuffer> src, float boost, float black, float smoothing) {
  SpatialF32Uniforms tu{ctx.work_w, ctx.work_h, te_map_w_, te_map_h_, boost, black, 0.0f, 0.0f};
  bind_dispatch(ctx.enc, pso_te_ext_f4_, te_map_w_, te_map_h_, ctx.cb_has_work, ctx.stats.dispatch_count,
                {src, buf_te_q4_a_}, &tu, sizeof(tu));
  ToneEqUniforms tbu{ctx.work_w, ctx.work_h, te_map_w_, te_map_h_, boost, std::max(0.25f, smoothing), 0.0f, 0.0f};
  bind_dispatch(ctx.enc, pso_te_q4_h_, te_map_w_, te_map_h_, ctx.cb_has_work, ctx.stats.dispatch_count,
                {buf_te_q4_a_, buf_te_q4_b_}, &tbu, sizeof(tbu));
  bind_dispatch(ctx.enc, pso_te_q4_v_, te_map_w_, te_map_h_, ctx.cb_has_work, ctx.stats.dispatch_count,
                {buf_te_q4_b_}, &tbu, sizeof(tbu), {tex_te_q4_});
}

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
        bind_dispatch(ctx.enc, pso_lut3d_f4_, ctx.work_w, ctx.work_h, ctx.cb_has_work, ctx.stats.dispatch_count,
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
    ctx.cb_has_work = true;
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
  ctx.cb_has_work = true;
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
    // P18 Track B — Pro Color Engine bindings (spline LUT, per-op masks,
    // halation/bloom quarter-res pyramids); the function constants gate use.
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
    ctx.cb_has_work = true;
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
  bind_dispatch(ctx.enc, pso, ctx.work_w, ctx.work_h, ctx.cb_has_work, ctx.stats.dispatch_count,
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

// ===========================================================================
// P18 Track A — Non-destructive retouch (spot heal / clone / PatchMatch remove)
//
// Runs in scene-linear FP32 on the post-geometry working buffer, before the
// spatial cache swap. "sensor"-space spots are mapped to upright working pixels
// on the host through the active EXIF flip and crop, so a dust spot authored on
// the sensor plane lands on the same physical sensor site for EXIF 1/3/6/8 and
// any cropped view.
// ===========================================================================
bool MetalEngine::encode_retouch_stage(RenderCtx& ctx, const PipeState& state,
                                       id<MTLBuffer> __strong& cur, id<MTLBuffer> __strong& nxt) {
  const RetouchParams& rt = state.retouch;
  const uint32_t W = ctx.work_w, H = ctx.work_h;
  if (!rt.enabled || rt.spots.empty() || W == 0u || H == 0u) return true;

  const bool swap_wh = (ctx.flip_mode == 5u || ctx.flip_mode == 6u);
  const float Uw = swap_wh ? float(ctx.full_h) : float(ctx.full_w);
  const float Uh = swap_wh ? float(ctx.full_w) : float(ctx.full_h);
  // CropParams carries the crop RECT (cx, cy = left/top, cw, ch = right/bottom),
  // exactly like the mask contract; the working frame spans the difference.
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
    ctx.cb_has_work = true;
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

    // remove — deterministic on-device PatchMatch (seed from spot geometry).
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

// ---- P18 Track B: Programmable Pro Color Engine --------------------------------
// curves / colorslice / skinuniformity join the fused pointwise pass as
// function-constant stages (scene-referred linear, right before the view
// transform), so the whole Pro Color stack scrubs at 120 Hz in the same
// dispatch as the rest of the grade. Halation and bloom are the only stage that
// needs an intermediate frame: their quarter-resolution Gaussian pyramids run
// in linear light between the two fused segments.

bool MetalEngine::upload_pro_color_lut(const PipeState& state) {
  uint64_t h = 14695981039346656037ULL;
  h = fnv_mix(h, state.curves.luma, sizeof(state.curves.luma));
  h = fnv_mix(h, state.curves.red, sizeof(state.curves.red));
  h = fnv_mix(h, state.curves.green, sizeof(state.curves.green));
  h = fnv_mix(h, state.curves.blue, sizeof(state.curves.blue));
  h = fnv_mix(h, state.curves.hue_vs_hue, sizeof(state.curves.hue_vs_hue));
  h = fnv_mix(h, state.curves.hue_vs_sat, sizeof(state.curves.hue_vs_sat));
  h = fnv_mix(h, state.curves.hue_vs_luma, sizeof(state.curves.hue_vs_luma));
  if (pro_color_lut_valid_ && h == pro_color_lut_hash_ && buf_pro_color_lut_f32_ != nil) return true;
  SplineLutTable table;
  bake_pro_color_lut(state.curves, table);
  buf_pro_color_lut_f32_ = [device_ newBufferWithBytes:table.data
                                                length:sizeof(table.data)
                                               options:MTLResourceStorageModeShared];
  if (buf_pro_color_lut_f32_ == nil) return false;
  pro_color_lut_hash_ = h;
  pro_color_lut_valid_ = true;
  return true;
}

bool MetalEngine::prep_pro_color_stages(RenderCtx& ctx, const PipeState& state,
                                        id<MTLBuffer> img_buf, FusedPointwiseUniforms& u,
                                        uint32_t& sbits) {
  constexpr float kDeg = 3.14159265f / 180.0f;
  const size_t npix = size_t(ctx.work_w) * ctx.work_h;
  const ColorSliceParams& csl = state.colorslice;
  const SkinUniformityParams& sku = state.skinuniformity;
  // Every sub-curve family is its own stage bit, so an untouched curve compiles
  // out entirely (an all-default curves op is bit-identical to disabled).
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

// Emulsion scatter tint shared by the fused halation stage and the unfused
// quarter-res extract: halation_hue spans deep crimson (-30 deg) to amber
// (+45 deg), always luma-normalized R > G > B.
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
  // A quarter-res texel is 4 working pixels; the sigma floor keeps the smallest
  // radii a real (band-free) blur instead of a texel copy.
  const float hal_sigma = std::max(hal_px * 0.25f, 0.30f);
  const float bloom_sigma = std::max(bloom_px * 0.25f, 0.30f);

  if (!ctx.fusion_allowed) {
    // Unfused verification path: the fused segment could not write the extract
    // as a side output, so fill the quarter-res pyramids here (same math, 4x4
    // box average, then blur).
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
    bind_dispatch(ctx.enc, pso_hal_extract_q4_f4_, hal_q_w_, hal_q_h_, ctx.cb_has_work,
                  ctx.stats.dispatch_count, {img_buf, buf_hal_q4_a_, buf_hal_q4_b_}, &hu, sizeof(hu));
  }
  const HalationBlurUniforms hbs{hal_q_w_, hal_q_h_, hal_sigma, 0u};
  bind_dispatch(ctx.enc, pso_hal_blur_h_f4_, hal_q_w_, hal_q_h_, ctx.cb_has_work,
                ctx.stats.dispatch_count, {buf_hal_q4_a_, buf_hal_q4_c_}, &hbs, sizeof(hbs));
  bind_dispatch(ctx.enc, pso_hal_blur_v_f4_, hal_q_w_, hal_q_h_, ctx.cb_has_work,
                ctx.stats.dispatch_count, {buf_hal_q4_c_, buf_hal_q4_a_}, &hbs, sizeof(hbs));
  const HalationBlurUniforms bbs{hal_q_w_, hal_q_h_, bloom_sigma, 0u};
  bind_dispatch(ctx.enc, pso_hal_blur_h_f4_, hal_q_w_, hal_q_h_, ctx.cb_has_work,
                ctx.stats.dispatch_count, {buf_hal_q4_b_, buf_hal_q4_d_}, &bbs, sizeof(bbs));
  bind_dispatch(ctx.enc, pso_hal_blur_v_f4_, hal_q_w_, hal_q_h_, ctx.cb_has_work,
                ctx.stats.dispatch_count, {buf_hal_q4_d_, buf_hal_q4_b_}, &bbs, sizeof(bbs));
  return true;
}

bool MetalEngine::encode_spatial_stages(RenderCtx& ctx, const PipeState& state) {
  id<MTLBuffer> cur = buf_ping_f4_, nxt = buf_pong_f4_;
  auto swap_io = [&]() { std::swap(cur, nxt); };
  auto dispatch_spatial_io = [&](id<MTLComputePipelineState> pso, const void* udata, size_t ulen,
                                 uint32_t gw = 0, uint32_t gh = 0) {
    bind_dispatch(ctx.enc, pso, gw ? gw : ctx.work_w, gh ? gh : ctx.work_h, ctx.cb_has_work,
                  ctx.stats.dispatch_count, {cur, nxt}, udata, ulen);
    swap_io();
    ctx.stats.spatial_passes += 1;
  };

  // Stage 0 + 1: Pre-Demosaic Bayer + Pure FP32 RCD / X-Trans
  if (!raw_.info.is_rgb_input) {
    float wb[3] = {
        state.temperature.override_wb ? state.temperature.mul[0] : raw_.info.wb_mul[0],
        state.temperature.override_wb ? state.temperature.mul[1] : raw_.info.wb_mul[1],
        state.temperature.override_wb ? state.temperature.mul[2] : raw_.info.wb_mul[2],
    };
    const bool raw_den = state.ane.raw_denoise.enabled;
    const float raw_den_str = raw_den ? state.ane.raw_denoise.strength : 0.0f;
    const float raw_den_blend = raw_den ? std::clamp(state.ane.raw_denoise.blend, 0.0f, 1.0f) : 0.0f;
    const bool demosaic_dirty = !demosaic_cache_valid_ ||
        cached_wb_[0] != wb[0] || cached_wb_[1] != wb[1] || cached_wb_[2] != wb[2] ||
        cached_hl_ != state.highlights.enabled || cached_raw_denoise_ != raw_den ||
        cached_raw_denoise_str_ != raw_den_str || cached_raw_denoise_blend_ != raw_den_blend ||
        state.hotpixels.enabled;

    if (demosaic_dirty) {
      ai_preview_valid_ = ai_preview_bgra_valid_ = false;
      id<MTLBuffer> cfa_source = raw_.raw_buffer;
      const size_t raw_bytes = size_t(raw_.info.raw_width) * raw_.info.raw_height * sizeof(uint16_t);
      if (state.hotpixels.enabled) {
        ensure_buf_opts(device_, buf_raw_denoised_, raw_bytes, MTLResourceStorageModeShared);
        HotPixelsUniforms hpu{raw_.info.raw_width, raw_.info.raw_height, state.hotpixels.threshold, state.hotpixels.strength};
        bind_dispatch(ctx.enc, pso_hotpixels_u16_, raw_.info.raw_width, raw_.info.raw_height,
                      ctx.cb_has_work, ctx.stats.dispatch_count, {cfa_source, buf_raw_denoised_}, &hpu, sizeof(hpu));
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
          ctx.cb_has_work = true;
          ctx.enc = nil;
          flush_cb(queue_, ctx.cb, ctx.enc, ctx.cb_has_work, true, ctx.sync_failed, ctx.sync_err, "ai_raw_denoise");
          if (ctx.sync_failed) { ctx.err = ctx.sync_err; return false; }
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
        bind_dispatch(ctx.enc, pso_xtrans_f4_, ctx.full_w, ctx.full_h, ctx.cb_has_work, ctx.stats.dispatch_count,
                      {cfa_source, buf_demosaic_f4_}, &xtu, sizeof(xtu));
      } else {
        RawPrepFP32Uniforms rpu{
            raw_.info.raw_width, raw_.info.raw_height, raw_.info.crop_left + ctx.rp_l, raw_.info.crop_top + ctx.rp_t,
            ctx.full_w, ctx.full_h, uint32_t(raw_.info.cfa), state.highlights.enabled ? 1u : 0u,
            simd_float4{blk[0], blk[1], blk[2], blk[3]}, simd_float4{wb[0], wb[1], wb[2], 1.0f},
            white_lv, state.highlights.clip, rcd_inv, 0.0f};
        bind_dispatch(ctx.enc, pso_rcd_f4_, ctx.full_w, ctx.full_h, ctx.cb_has_work, ctx.stats.dispatch_count,
                      {cfa_source, buf_demosaic_f4_}, &rpu, sizeof(rpu), {}, nil, 16, 8);
      }
      ctx.stats.spatial_passes += 1;
      ctx.commit.demosaic = true;
      ctx.commit.wb[0] = wb[0]; ctx.commit.wb[1] = wb[1]; ctx.commit.wb[2] = wb[2];
      ctx.commit.hl = state.highlights.enabled;
      ctx.commit.raw_denoise = raw_den; ctx.commit.raw_denoise_str = raw_den_str; ctx.commit.raw_denoise_blend = raw_den_blend;
    }
  }

  // Stage 2: EXIF Flip + Crop + Scale (tiled coalesced transpose when 90-deg uncropped 1:1)
  {
    FlipCropUniforms fcu{ctx.full_w, ctx.full_h, ctx.work_w, ctx.work_h, ctx.flip_mode, ctx.fcu_aa_mode,
                         state.crop.enabled ? state.crop.cx : 0.0f, state.crop.enabled ? state.crop.cy : 0.0f,
                         state.crop.enabled ? state.crop.cw : 1.0f, state.crop.enabled ? state.crop.ch : 1.0f};
    id<MTLBuffer> src_full = raw_.info.is_rgb_input ? raw_.raw_buffer : buf_demosaic_f4_;
    const bool fast_transpose = (ctx.fcu_aa_mode == 0u) && (ctx.flip_mode == 5u || ctx.flip_mode == 6u) &&
                                !state.crop.enabled && (ctx.work_w == ctx.full_h && ctx.work_h == ctx.full_w);
    bind_dispatch(ctx.enc, fast_transpose ? pso_flip_transpose_f4_ : pso_flip_crop_f4_, ctx.work_w, ctx.work_h,
                  ctx.cb_has_work, ctx.stats.dispatch_count, {src_full, cur}, &fcu, sizeof(fcu));
  }

  // Stage 2.5: Geometry & Lens
  if (state.ashift.enabled || state.lens.enabled || state.lens.auto_lens || state.scalepixels.enabled) {
    AShiftLensUniforms alu{};
    bool need_geo = false, ident_geo = false;
    build_ashift_lens_uniforms(state, raw_, ctx.work_w, ctx.work_h, alu, need_geo, ident_geo);
    if (need_geo) dispatch_spatial_io(pso_ashift_lens_f4_, &alu, sizeof(alu));
    if (alu.lens_sharpness > 1e-4f) {
      LensSharpUniforms lsu{ctx.work_w, ctx.work_h, std::clamp(alu.lens_sharpness, 0.0f, 1.5f), 0.0f};
      bind_dispatch(ctx.enc, pso_lens_blur_h_f4_, ctx.work_w, ctx.work_h, ctx.cb_has_work, ctx.stats.dispatch_count,
                    {cur, buf_orig_f4_}, &lsu, sizeof(lsu));
      bind_dispatch(ctx.enc, pso_lens_sharp_v_f4_, ctx.work_w, ctx.work_h, ctx.cb_has_work, ctx.stats.dispatch_count,
                    {cur, buf_orig_f4_, nxt}, &lsu, sizeof(lsu));
      swap_io();
      ctx.stats.spatial_passes += 2;
    }
  }

  // P18 Track A — non-destructive retouch right after geometry/flip/crop/lens and
  // BEFORE the spatial cache swap, so spot heal/clone/PatchMatch are cached across
  // 120 Hz color scrubs (0.0 ms per-scrub retouch overhead).
  if (state.retouch.enabled && !state.retouch.spots.empty()) {
    if (!encode_retouch_stage(ctx, state, cur, nxt)) return false;
  }

  if (state.denoiseprofile.enabled || state.nlmeans.enabled) {
    const float str = state.denoiseprofile.enabled ? state.denoiseprofile.strength : (state.nlmeans.strength * 0.02f);
    SpatialF32Uniforms du{ctx.work_w, ctx.work_h, 0u, 0u, 0.002f * std::max(str, 0.1f), 0.0025f * str, 0.0015f * str, 0.0f};
    dispatch_spatial_io(pso_denoise_f4_, &du, sizeof(du));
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
      bind_dispatch(ctx.enc, pso_diffuse_f4_, ctx.work_w, ctx.work_h, ctx.cb_has_work, ctx.stats.dispatch_count,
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
    LocalContrastUniforms lcu{ctx.work_w, ctx.work_h, 1u, uint32_t(std::clamp(state.bilat.mode, 1, 2)),
                              state.bilat.detail, state.bilat.midtone, state.bilat.sigma_r, state.bilat.sigma_s};
    dispatch_spatial_io(pso_bilat_f4_, &lcu, sizeof(lcu), ctx.work_w, (ctx.work_h + 1u) / 2u);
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
    bind_dispatch(ctx.enc, pso_blurs_censor_f4_, ctx.work_w, ctx.work_h, ctx.cb_has_work, ctx.stats.dispatch_count,
                  {cur, nxt, bcu.has_mask ? buf_mask_f32_ : buf_dummy_f32_}, &bcu, sizeof(bcu));
    swap_io();
    ctx.stats.spatial_passes += 1;
  }

  // Zero-blit buffer-handle swap into buf_spatial_cache_f4_!
  if (cur == buf_ping_f4_) std::swap(buf_ping_f4_, buf_spatial_cache_f4_);
  else if (cur == buf_pong_f4_) std::swap(buf_pong_f4_, buf_spatial_cache_f4_);
  ctx.commit.spatial = true; ctx.commit.spatial_hash = ctx.sh;
  return true;
}

bool MetalEngine::execute(const PipeState& state, uint32_t viewport_w, uint32_t viewport_h,
                          bool pack_16bit, id<MTLTexture> drawable_tex, id<MTLBuffer> custom_out_buf,
                          void (^on_done)(const PipeStats&), PipeStats& stats, std::string& err) {
  const double t_wall0 = now_ms();
  RenderCtx ctx(stats, err);
  mask_pool_.cursor = 0;
  batch_pool_cursor_ = 0;
  // P18 Track B/C: every per-render binding is re-established by this frame, so
  // clear them up front — a stage that ends up compiled out can never read a
  // buffer (or report scopes) left over from a previous render.
  pc_bind_lut_ = nil;
  pc_bind_mask_curves_ = nil;
  pc_bind_mask_slice_ = nil;
  pc_bind_mask_skin_ = nil;
  pc_bind_hal_q4_ = nil;
  pc_bind_bloom_q4_ = nil;
  pc_bind_mask_hal_ = nil;
  scopes_rendered_ = false;
  auto abort_render = [&](const std::string& msg) { invalidate_cache_state(); err = msg; return false; };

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
  // P18 Track A — retouch state joins the spatial cache hash.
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
  const bool has_hdr_or_edr = state.colorout.hdr_gainmap || state.colorout.hdr_pq ||
                              state.colorout.edr_linear || state.colorout.clipping_zebras || drawable_tex != nil;
    // P18 Track C — an active ICC soft proof runs its own colorout pass (3D LUT +
    // gamut warning), so an export must take the tail path, not the fused pack stage.
    const bool soft_proof_path = state.soft_proof.enabled;

  @autoreleasepool {
    ctx.cb = [queue_ commandBuffer];
    ctx.enc = [ctx.cb computeCommandEncoder];

    if ((!spatial_cache_valid_ || cached_spatial_hash_ != sh) && !encode_spatial_stages(ctx, state)) {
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

    auto flush_segment = [&](uint32_t out_mode_bit = 0u, id<MTLBuffer> custom_pack_out = nil) -> bool {
      if (seg_sbits == 0u && out_mode_bit == 0u) return true;
      if (out_mode_bit != 0u) { seg_sbits |= out_mode_bit; fill_colorout_stage(state, seg_u); }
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
        bind_dispatch(ctx.enc, pso_exposure_f4_, work_w, work_h, ctx.cb_has_work, stats.dispatch_count,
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

    // Multi-Instance Exposure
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
                              cache_exp, buf_mask_exp_f32_, cached_mask_exp_hash_,
                              ctx.commit.mask_exp, ctx.commit.mask_exp_hash, exp_mbuf, needs_mask)) {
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

    // ToneEqualizer (allows single-pass fusion with unmasked exposure when extracted directly on spatial cache)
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
        if (teh == cached_te_hash_) run_te_map = false;
        else { ctx.commit.te = true; ctx.commit.te_hash = teh; }
      } else {
        ctx.commit.te = true; ctx.commit.te_hash = 0;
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
        bind_dispatch(ctx.enc, pso_te_apply_f4_, work_w, work_h, ctx.cb_has_work, stats.dispatch_count,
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
        bind_dispatch(ctx.enc, pso_chmix_f4_, work_w, work_h, ctx.cb_has_work, stats.dispatch_count,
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
      bind_dispatch(ctx.enc, pso_lut3d_f4_, work_w, work_h, ctx.cb_has_work, stats.dispatch_count,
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
        bind_dispatch(ctx.enc, pso_colorequal_f4_, work_w, work_h, ctx.cb_has_work, stats.dispatch_count,
                      {cur, nxt, ce_needs_mask ? buf_mask_f32_ : buf_dummy_f32_}, &ceu, sizeof(ceu));
        advance_io();
      } else {
        seg_sbits |= STAGE_COLOREQUAL;
        fill_colorequal_stage(state.colorequal, seg_u);
      }
      content_hash = fnv_pack(content_hash, state.colorequal.threshold, state.colorequal.smoothing_hue,
                              state.colorequal.hue_shift, state.colorequal.sat, state.colorequal.hue, state.colorequal.bright);
    }

    // Multi-Instance ColorBalanceRGB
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
                              cache_cb, buf_mask_cb_f32_, cached_mask_cb_hash_,
                              ctx.commit.mask_cb, ctx.commit.mask_cb_hash, cb_mbuf, needs_mask)) {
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
      ctx.cb_has_work = true;
      ctx.enc = [ctx.cb computeCommandEncoder];
    }

    // P18 Track B: Programmable Pro Color Engine. curves / colorslice /
    // skinuniformity join this fused segment as scene-referred linear stages
    // right before the view transform (agx/sigmoid/filmicrgb), so they
    // forward-compose into the tonemapper with zero clipping in a single
    // dispatch. Halation/bloom is the only stage that needs an intermediate
    // frame: flush, build the quarter-resolution pyramids in linear light, then
    // add the scatter inside the final segment (also before the view transform).
    if (state.halation.enabled ||
        (!has_layers && (state.curves.enabled || state.colorslice.enabled || state.skinuniformity.enabled))) {
      if (!prep_pro_color_stages(ctx, state, cur, seg_u, seg_sbits)) { [ctx.enc endEncoding]; return abort_render(err); }
      seg_mbits = seg_u.mask_flags;
      const HalationParams& hp = state.halation;
      const bool hal_on = hp.enabled && (hp.halation_strength > 1e-6f || hp.bloom_strength > 1e-6f);
      if (hal_on) {
        // The pass that ends here also writes the quarter-res highlight extract
        // (fc_hal_extract), so the halation pyramid costs no extra full-res read.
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
      flush_cb(queue_, ctx.cb, ctx.enc, ctx.cb_has_work, true, ctx.sync_failed, ctx.sync_err, "ai_denoise");
      if (ctx.sync_failed) { if (ctx.enc) [ctx.enc endEncoding]; return abort_render(ctx.sync_err); }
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
    // A caller-supplied `custom_out_buf` (batch ring slot) is sized for the post-upscale
    // geometry; the export path below re-checks it against the real output size, so the
    // neural 2x/4x stage runs there exactly as it does for the engine-owned buffer.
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
      if (!flush_segment(pack_16bit ? STAGE_COLOROUT_PACK16 : STAGE_COLOROUT_PACK8, target_out)) {
        [ctx.enc endEncoding]; return abort_render(err);
      }
    } else {
      if (!flush_segment()) { [ctx.enc endEncoding]; return abort_render(err); }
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
        id<MTLBuffer> bbuf = [device_ newBufferWithLength:size_t(nw) * nh * sizeof(float) * 4
                                                 options:MTLResourceStorageModeShared];
        BordersUniforms bu{out_w, out_h, nw, nh, pl, pt, 0u, 0u, simd_float4{fc[0], fc[1], fc[2], 1.0f}};
        bind_dispatch(ctx.enc, pso_borders_f4_, nw, nh, ctx.cb_has_work, stats.dispatch_count, {final_f4, bbuf}, &bu, sizeof(bu));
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
        flush_cb(queue_, ctx.cb, ctx.enc, ctx.cb_has_work, true, ctx.sync_failed, ctx.sync_err, "ai_upscale");
        if (ctx.sync_failed) { if (ctx.enc) [ctx.enc endEncoding]; return abort_render(ctx.sync_err); }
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

      // P18 Track C — ICC soft-proof 3D LUT + live GPU pro scopes. Both run inside
      // this command buffer; the UI reads zero pixels back to the CPU.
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
        std::memset(buf_scopes_hist_.contents, 0, sizeof(uint32_t) * 1024);
        if (soft_proof_on) {
          spu.flags |= 2u;
          bind_dispatch(ctx.enc, pso_softproof_blit_, uint32_t(drawable_tex.width), uint32_t(drawable_tex.height),
                        ctx.cb_has_work, stats.dispatch_count, {final_f4, buf_scope_metrics_, buf_audit_}, &spu,
                        sizeof(spu), {drawable_tex, tex_softproof_lut_});
          stats.soft_proof_enabled = true;
          stats.soft_proof_profile = state.soft_proof.icc_path.empty()
                                         ? softproof_profile_label_
                                         : state.soft_proof.icc_path;
        } else {
          bind_dispatch(ctx.enc, pso_blit_f4_, uint32_t(drawable_tex.width), uint32_t(drawable_tex.height),
                        ctx.cb_has_work, stats.dispatch_count, {final_f4, buf_audit_}, &cou, sizeof(cou), {drawable_tex});
        }
        bind_dispatch(ctx.enc, pso_scopes_f4_, (out_w + 1u) / 2u, (out_h + 1u) / 2u,
                      ctx.cb_has_work, stats.dispatch_count, {final_f4, buf_scopes_hist_}, &cou, sizeof(cou));

        // Live GPU pro scopes: clear densities -> scatter -> render textures.
        ProScopeClearUniforms clr{256u * 256u, 256u * 128u, 384u * 128u, 0u};
        bind_dispatch(ctx.enc, pso_clear_pro_scopes_, 256u * 256u, 1u, ctx.cb_has_work, stats.dispatch_count,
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
        ctx.cb_has_work = true;
        stats.dispatch_count += 1;
        auto render_scope = [&](uint32_t kind, uint32_t tw, uint32_t th, id<MTLBuffer> dens, id<MTLTexture> tex) {
          ProScopeRenderUniforms ru{kind, tw, th, 0.85f};
          bind_dispatch(ctx.enc, pso_render_pro_scopes_, tw, th, ctx.cb_has_work, stats.dispatch_count,
                        {dens}, &ru, sizeof(ru), {tex});
        };
        render_scope(0u, 256u, 256u, buf_vs_density_, tex_scope_vs_);
        render_scope(1u, 256u, 128u, buf_wf_density_, tex_scope_wf_);
        render_scope(2u, 384u, 128u, buf_pd_density_, tex_scope_pd_);
        scopes_rendered_ = true;
      } else {
        id<MTLBuffer> target_out = custom_out_buf ? custom_out_buf : buf_out_pack_;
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
                        ctx.cb_has_work, stats.dispatch_count,
                        {final_f4, target_out, buf_audit_, buf_scope_metrics_}, &spu, sizeof(spu),
                        {tex_softproof_lut_});
          stats.soft_proof_enabled = true;
          stats.soft_proof_profile = state.soft_proof.icc_path.empty()
                                         ? softproof_profile_label_
                                         : state.soft_proof.icc_path;
        } else {
          bind_dispatch(ctx.enc, pack_16bit ? pso_pack16_f4_ : pso_pack8_f4_, out_w, out_h,
                        ctx.cb_has_work, stats.dispatch_count, {final_f4, target_out, buf_audit_}, &cou, sizeof(cou));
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
          bind_dispatch(ctx.enc, pso_hdr_gainmap_f4_, out_w, out_h, ctx.cb_has_work, stats.dispatch_count,
                        {target_out, buf_hdr_linear_f4_, buf_hdr_gainmap_u8_}, &gmu, sizeof(gmu));
        }
      }
    }
    }
    [ctx.enc endEncoding];

    if (ctx.sync_failed) return abort_render(ctx.sync_err);

    if (on_done != nil) {
      PipeStats base_stats = stats;
      id<MTLBuffer> audit_ref = buf_audit_;
      const CacheCommit pending = ctx.commit;
      [ctx.cb addCompletedHandler:^(id<MTLCommandBuffer> completed) {
        PipeStats fin = base_stats;
        const bool failed = completed.error != nil;
        if (failed) invalidate_cache_state(); else commit_cache_state(pending);
        if (completed.GPUEndTime > completed.GPUStartTime) fin.gpu_ms = (completed.GPUEndTime - completed.GPUStartTime) * 1000.0;
        auto* ap = static_cast<const uint32_t*>(audit_ref.contents);
        fin.nan_count = failed ? UINT32_MAX : ap[0];
        fin.inf_count = failed ? UINT32_MAX : ap[1];
        // P18 Track C — soft-proof out-of-gamut telemetry from the GPU counters.
        id<MTLBuffer> metrics_ref = buf_scope_metrics_;
        if (base_stats.soft_proof_enabled && metrics_ref) {
          const uint32_t* mp = static_cast<const uint32_t*>(metrics_ref.contents);
          fin.soft_proof_out_of_gamut_pixels = mp[8];
          fin.soft_proof_total_pixels = mp[9];
        }
        fin.wall_ms = now_ms() - t_wall0;
        fin.peak_rss_mb = current_rss_mb();
        on_done(fin);
      }];
      [ctx.cb commit];
      return true;
    }

    [ctx.cb commit];
    [ctx.cb waitUntilCompleted];
    if (ctx.cb.error) {
      return abort_render(std::string("Metal command buffer error: ") +
                          ctx.cb.error.localizedDescription.UTF8String);
    }
    commit_cache_state(ctx.commit);
    if (ctx.cb.GPUEndTime > ctx.cb.GPUStartTime) stats.gpu_ms = (ctx.cb.GPUEndTime - ctx.cb.GPUStartTime) * 1000.0;
    stats.nan_count = audit_ptr[0];
    stats.inf_count = audit_ptr[1];
    // P18 Track C — soft-proof out-of-gamut telemetry from the GPU counters.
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
                 false, drawable_tex, nil, nil, stats, err);
}

const void* MetalEngine::output_pixels() const { return buf_out_pack_ ? buf_out_pack_.contents : nullptr; }
const float* MetalEngine::linear_hdr_pixels() const { return buf_hdr_linear_f4_ ? static_cast<const float*>(buf_hdr_linear_f4_.contents) : nullptr; }
const uint8_t* MetalEngine::hdr_gainmap_pixels() const { return buf_hdr_gainmap_u8_ ? static_cast<const uint8_t*>(buf_hdr_gainmap_u8_.contents) : nullptr; }
bool MetalEngine::copy_scopes_histogram(uint32_t out_hist1024[1024]) const {
  if (!buf_scopes_hist_ || !out_hist1024) return false;
  std::memcpy(out_hist1024, buf_scopes_hist_.contents, sizeof(uint32_t) * 1024);
  return true;
}

}  // namespace bt
