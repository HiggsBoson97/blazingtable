#import "metal/metal_engine.h"
#include "core/raster_mask_loader.h"
#include "silicon/coreml_guard.h"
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

static double now_ms() {
  using clk = std::chrono::steady_clock;
  return std::chrono::duration<double, std::milli>(clk::now().time_since_epoch()).count();
}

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
  for (size_t i = 0; i < n; ++i) {
    h ^= p[i];
    h *= 1099511628211ULL;
  }
  return h;
}

template <typename T>
static inline uint64_t fnv_val(uint64_t h, const T& v) {
  return fnv_mix(h, &v, sizeof(T));
}

static uint64_t hash_mask(const ModuleMask& m, uint32_t w, uint32_t h, uint32_t flip_mode, const CropParams& crop) {
  uint64_t k = 14695981039346656037ULL;
  k = fnv_val(k, w); k = fnv_val(k, h); k = fnv_val(k, flip_mode);
  k = fnv_val(k, crop.enabled); k = fnv_val(k, crop.cx); k = fnv_val(k, crop.cy);
  k = fnv_val(k, crop.cw); k = fnv_val(k, crop.ch);
  k = fnv_val(k, m.enabled); k = fnv_val(k, m.opacity); k = fnv_val(k, m.invert);
  k = fnv_val(k, m.blend.mask_mode); k = fnv_val(k, m.blend.mask_combine);
  k = fnv_val(k, m.blend.opacity); k = fnv_val(k, m.blend.blendif);
  k = fnv_val(k, m.blend.raster_mask_instance); k = fnv_val(k, m.blend.raster_mask_invert);
  for (const auto& s : m.shapes) {
    k = fnv_val(k, s.kind); k = fnv_val(k, s.cx); k = fnv_val(k, s.cy);
    k = fnv_val(k, s.rx); k = fnv_val(k, s.ry); k = fnv_val(k, s.rotation);
    k = fnv_val(k, s.feather); k = fnv_val(k, s.opacity); k = fnv_val(k, s.state);
    for (float p : s.points) k = fnv_val(k, p);
  }
  // Parametric mask blendif parameters & boost factors also affect mask output
  if (m.blend.blendif != 0u || m.parametric.enabled) {
    k = fnv_mix(k, m.blend.blendif_parameters.data(), sizeof(m.blend.blendif_parameters));
    k = fnv_mix(k, m.blend.blendif_boost_factors.data(), sizeof(m.blend.blendif_boost_factors));
  }
  k = fnv_val(k, m.blend.feathering_radius); k = fnv_val(k, m.blend.blur_radius);
  k = fnv_val(k, m.parametric.enabled);
  // AI (CoreML SAM 3.1 + BiRefNet v2) prompts & authored mask space
  for (char c : m.space) k = fnv_val(k, c);
  const auto& ai = m.ai;
  k = fnv_val(k, ai.enabled); k = fnv_val(k, ai.has_box); k = fnv_val(k, ai.invert);
  k = fnv_val(k, ai.feather); k = fnv_val(k, ai.refine_radius);
  for (int i = 0; i < 4; ++i) k = fnv_val(k, ai.box[i]);
  for (char c : ai.mode) k = fnv_val(k, c);
  for (char c : ai.prompt) k = fnv_val(k, c);
  for (const auto& p : ai.points) { k = fnv_val(k, p.x); k = fnv_val(k, p.y); k = fnv_val(k, p.label); }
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

static void mat3_mul(const float A[9], const float B[9], float C[9]) {
  for (int r = 0; r < 3; ++r)
    for (int c = 0; c < 3; ++c)
      C[r * 3 + c] = A[r * 3 + 0] * B[0 * 3 + c] + A[r * 3 + 1] * B[1 * 3 + c] + A[r * 3 + 2] * B[2 * 3 + c];
}

static bool mat3_inv(const float m[9], float inv[9]) {
  const double a = m[0], b = m[1], c = m[2], d = m[3], e = m[4], f = m[5], g = m[6], h = m[7], i = m[8];
  const double det = a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g);
  if (std::fabs(det) < 1e-12) return false;
  const double id = 1.0 / det;
  inv[0] = float((e * i - f * h) * id); inv[1] = float((c * h - b * i) * id); inv[2] = float((b * f - c * e) * id);
  inv[3] = float((f * g - d * i) * id); inv[4] = float((a * i - c * g) * id); inv[5] = float((c * d - a * f) * id);
  inv[6] = float((d * h - e * g) * id); inv[7] = float((b * g - a * h) * id); inv[8] = float((a * e - b * d) * id);
  return true;
}

static void mat3_vec(const float M[9], const float v[3], float o[3]) {
  o[0] = M[0] * v[0] + M[1] * v[1] + M[2] * v[2];
  o[1] = M[3] * v[0] + M[4] * v[1] + M[5] * v[2];
  o[2] = M[6] * v[0] + M[7] * v[1] + M[8] * v[2];
}

// Double-precision companions used by the AgX primaries ladder: the inset/outset
// pair has to be an exact numerical inverse of one another, which the float-only
// helpers cannot guarantee once two 3x3 products are chained.
static void mat3_mul_d(const double A[9], const double B[9], double C[9]) {
  for (int r = 0; r < 3; ++r)
    for (int c = 0; c < 3; ++c)
      C[r * 3 + c] = A[r * 3 + 0] * B[c] + A[r * 3 + 1] * B[3 + c] + A[r * 3 + 2] * B[6 + c];
}

static bool mat3_inv_d(const double m[9], double inv[9]) {
  const double a = m[0], b = m[1], c = m[2], d = m[3], e = m[4], f = m[5], g = m[6], h = m[7], i = m[8];
  const double det = a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g);
  if (std::fabs(det) < 1e-14) return false;
  const double id = 1.0 / det;
  inv[0] = (e * i - f * h) * id; inv[1] = (c * h - b * i) * id; inv[2] = (b * f - c * e) * id;
  inv[3] = (f * g - d * i) * id; inv[4] = (a * i - c * g) * id; inv[5] = (c * d - a * f) * id;
  inv[6] = (d * h - e * g) * id; inv[7] = (b * g - a * h) * id; inv[8] = (a * e - b * d) * id;
  return true;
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

// --- AgX primaries ladder ----------------------------------------------------
// AgX manipulates chromaticity *displacements from the white point*, not the
// primaries themselves: the inset pulls every primary toward white (that is the
// chroma compression), each primary may then be rotated in the xy plane, and the
// outset is the inverse transform that pushes the tonal curve's result back onto
// the original primaries.  The previous implementation only built a hard-coded
// linear stand-in (`build_inset_matrix`) plus its exact inverse, so
// `*_rotation`, `*_outset`, `*_unrotation`, `master_*_ratio` and
// `base_primaries` were accepted, stored and re-emitted but never applied: the
// shipped transform sat up to 2.3 degrees away from the fitted AgX inset and
// every rotated primary pair was silently ignored.  The ladder below builds both
// matrices from the modified chromaticities, in double precision, on the CPU.
static constexpr double kAgXWhiteXY[2] = {0.3127, 0.3290};  // D65

// Base primary chromaticities for `base_primaries` (0=WORK_PROFILE, 1=REC2020,
// 2=SRGB).  The engine's working space is Rec2020 linear, so WORK_PROFILE and
// REC2020 share the same primaries; both enum values stay addressable so the
// contract and the `.btgrade` dump never change meaning.
static void agx_base_primaries_xy(int32_t base_primaries, double xy[3][2]) {
  if (base_primaries == 2) {  // SRGB / Rec709
    xy[0][0] = 0.640; xy[0][1] = 0.330;
    xy[1][0] = 0.300; xy[1][1] = 0.600;
    xy[2][0] = 0.150; xy[2][1] = 0.060;
    return;
  }
  // REC2020 (and WORK_PROFILE, which *is* Rec2020 in this engine)
  xy[0][0] = 0.708; xy[0][1] = 0.292;
  xy[1][0] = 0.170; xy[1][1] = 0.797;
  xy[2][0] = 0.131; xy[2][1] = 0.046;
}

// RGB -> XYZ for a set of chromaticities, normalised so that [1,1,1] lands on
// the D65 white point (row sums are exactly the white XYZ).
static void agx_primaries_to_xyz(const double xy[3][2], double m[9]) {
  double P[9] = {xy[0][0] / xy[0][1], xy[1][0] / xy[1][1], xy[2][0] / xy[2][1],
                 1.0, 1.0, 1.0,
                 (1.0 - xy[0][0] - xy[0][1]) / xy[0][1],
                 (1.0 - xy[1][0] - xy[1][1]) / xy[1][1],
                 (1.0 - xy[2][0] - xy[2][1]) / xy[2][1]};
  const double wx = kAgXWhiteXY[0], wy = kAgXWhiteXY[1];
  const double w[3] = {wx / wy, 1.0, (1.0 - wx - wy) / wy};
  // Cramer's rule: P * s = w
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

// Widen each base primary by `1 + widen` (positive pushes it AWAY from the white
// point, which is what makes the base->inset change of primaries a channel
// *mixing* matrix, i.e. chroma compression before the curve), then rotate that
// displacement by `rot_deg` around the white point (AgX's per-primary rotation).
// Row sums stay exactly the white XYZ for any widen/rot, so a neutral input stays
// exactly neutral.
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

// Builds the pair of change-of-primaries matrices the AgX stage consumes.
//   inset  : base RGB -> inset RGB  (chroma compression before the curve)
//   outset : inset RGB -> base RGB (the inverse, applied after the curve)
// `*_outset` adds to the corresponding inset depth and `*_unrotation` adds to the
// rotation *of the inverse transform*, so the defaults (0/0) make the outset the
// exact inverse of the inset — the only setting that fully cancels the inset's
// chroma shear.  `master_outset_ratio` blends the outset toward identity and
// `master_unrotation_ratio` scales the unrotation angles.
static void build_agx_matrices(const AgXParams& p, float inset[9], float outset[9]) {
  if (p.disable_primaries_adjustments) {
    std::memcpy(inset, kIdentity3, sizeof(kIdentity3));
    std::memcpy(outset, kIdentity3, sizeof(kIdentity3));
    return;
  }
  double base_xy[3][2];
  agx_base_primaries_xy(p.base_primaries, base_xy);
  double Pbase[9];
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
  if (!mat3_inv_d(Pin, Pinv) || !mat3_inv_d(Pbase, Pbase_inv)) {
    std::memcpy(inset, kIdentity3, sizeof(kIdentity3));
    std::memcpy(outset, kIdentity3, sizeof(kIdentity3));
    return;
  }
  double M_in[9], M_out[9];
  mat3_mul_d(Pinv, Pbase, M_in);        // base RGB -> inset RGB (chroma compression)
  mat3_mul_d(Pbase_inv, Pout, M_out);   // outset RGB -> base RGB (its exact inverse at defaults)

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

// Canonical pointwise stage order. The fused kernel, the --no-fusion reference
// walk and the general segment fuser all iterate exactly this order, so every
// fusion mode evaluates the same math in the same sequence.
static const uint32_t kPointwiseStageOrder[] = {
    STAGE_COLORIN, STAGE_EXPOSURE, STAGE_TONEEQUAL, STAGE_CHANNELMIXER,
    STAGE_PRIMARIES, STAGE_NEGADOCTOR, STAGE_RGBLEVELS, STAGE_COLOREQUAL,
    STAGE_COLORBALANCERGB, STAGE_COLORHARMONIZER, STAGE_MONOCHROME,
    STAGE_COLORCONTRAST, STAGE_SPLITTONING, STAGE_GRADUATEDND,
    STAGE_VIGNETTE, STAGE_SIGMOID, STAGE_AGX, STAGE_FILMICRGB,
    STAGE_SPEKTRAFILM, STAGE_GRAIN_DITHER};

static void dispatch_2d(id<MTLComputeCommandEncoder> enc,
                        id<MTLComputePipelineState> pso,
                        uint32_t w, uint32_t h,
                        uint32_t tw = 16, uint32_t th = 16) {
  [enc setComputePipelineState:pso];
  MTLSize tg = MTLSizeMake(tw, th, 1);
  MTLSize grid = MTLSizeMake((w + tw - 1) / tw, (h + th - 1) / th, 1);
  [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];
}

static uint32_t resolve_effective_flip(const FlipParams& fp, const RawImageInfo& info) {
  if (!fp.enabled) return 0u;
  if (fp.orientation < 0) return uint32_t(info.flip);
  if (fp.orientation == 3) return 3u;
  if (fp.orientation == 5) return 5u;
  if (fp.orientation == 6) return 6u;
  return 0u;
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
  // The recorded demosaic inputs are dropped too, so a stale wb/hl/rawdenoise
  // fingerprint can never make a later render believe buf_demosaic_f4_ is fresh.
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

  auto make_pso = [&](NSString* name) -> id<MTLComputePipelineState> {
    id<MTLFunction> fn = [spatial_lib_ newFunctionWithName:name];
    if (!fn) { err = std::string("Missing Metal kernel: ") + name.UTF8String; return nil; }
    NSError* pe = nil;
    id<MTLComputePipelineState> pso = [device_ newComputePipelineStateWithFunction:fn error:&pe];
    if (!pso) err = std::string("PSO compile failed for ") + name.UTF8String;
    return pso;
  };

  if (!(pso_rcd_f4_ = make_pso(@"rawprepare_rcd_singlepass_sram_f4"))) return false;
  if (!(pso_xtrans_f4_ = make_pso(@"xtrans_demosaic_f4"))) return false;
  if (!(pso_flip_crop_f4_ = make_pso(@"flip_crop_scale_f4"))) return false;
  if (!(pso_mask_eval_f4_ = make_pso(@"mask_eval_f4"))) return false;
  if (!(pso_mask_blur_sep_f4_ = make_pso(@"mask_blur_sep_f4"))) return false;
  if (!(pso_combine_ai_drawn_mask_ = make_pso(@"combine_ai_and_drawn_mask_f32"))) return false;
  if (!(pso_colorin_f4_ = make_pso(@"colorin_f4"))) return false;
  if (!(pso_exposure_f4_ = make_pso(@"exposure_inst_f4"))) return false;
  if (!(pso_te_ext_f4_ = make_pso(@"toneequal_q4_extract_f4"))) return false;
  if (!(pso_te_q4_h_ = make_pso(@"toneequal_filter_q4_h"))) return false;
  if (!(pso_te_q4_v_ = make_pso(@"toneequal_filter_q4_v"))) return false;
  if (!(pso_te_apply_f4_ = make_pso(@"toneequal_apply_f4"))) return false;
  if (!(pso_denoise_f4_ = make_pso(@"denoise_dual_sram_f4"))) return false;
  if (!(pso_diffuse_f4_ = make_pso(@"diffuse_sram4_f4"))) return false;
  if (!(pso_chmix_f4_ = make_pso(@"channelmixerrgb_f4"))) return false;
  if (!(pso_colorequal_f4_ = make_pso(@"colorequal_f4"))) return false;
  if (!(pso_cbrgb_f4_ = make_pso(@"colorbalancergb_inst_f4"))) return false;
  if (!(pso_agx_f4_ = make_pso(@"agx_f4"))) return false;
  if (!(pso_sigmoid_f4_ = make_pso(@"sigmoid_f4"))) return false;
  if (!(pso_filmic_f4_ = make_pso(@"filmicrgb_f4"))) return false;
  if (!(pso_pack16_f4_ = make_pso(@"colorout_pack16_f4"))) return false;
  if (!(pso_pack8_f4_ = make_pso(@"colorout_pack8_f4"))) return false;
  if (!(pso_blit_f4_ = make_pso(@"colorout_blit_f4"))) return false;
  if (!(pso_scopes_f4_ = make_pso(@"compute_scopes_f4"))) return false;
  if (!(pso_hdr_gainmap_f4_ = make_pso(@"hdr_gainmap_from_sdr_f4"))) return false;

  // v0.9.0 AI Mask Bridge PSOs (SAM 3.1 + BiRefNet v2 preview & guided refine)
  if (!(pso_ai_preview_bgra_ = make_pso(@"ai_preview_bgra8_from_f4"))) return false;
  if (!(pso_ai_mask_preview_sample_ = make_pso(@"ai_mask_preview_sample_f4"))) return false;
  if (!(pso_ai_mask_refine_ = make_pso(@"ai_mask_guided_refine_f4"))) return false;
  if (!(pso_ai_mask_sensor_refine_ = make_pso(@"ai_mask_sensor_refine_f4"))) return false;

  // v0.4.0 Complete Modern IOP PSOs
  if (!(pso_hotpixels_u16_ = make_pso(@"hotpixels_bayer_u16"))) return false;
  if (!(pso_cacorrect_rgb_f4_ = make_pso(@"cacorrect_rgb_f4"))) return false;
  if (!(pso_ashift_lens_f4_ = make_pso(@"ashift_lens_warp_f4"))) return false;
  if (!(pso_lens_blur_h_f4_ = make_pso(@"lens_radial_blur_h_f4"))) return false;
  if (!(pso_lens_sharp_v_f4_ = make_pso(@"lens_radial_sharpen_v_f4"))) return false;
  if (!(pso_hazeremoval_f4_ = make_pso(@"hazeremoval_f4"))) return false;
  if (!(pso_lut3d_f4_ = make_pso(@"lut3d_apply_f4"))) return false;
  if (!(pso_local_contrast_f4_ = make_pso(@"local_contrast_f4"))) return false;
  if (!(pso_blurs_censor_f4_ = make_pso(@"blurs_censor_f4"))) return false;
  if (!(pso_grain_dither_f4_ = make_pso(@"grain_dither_f4"))) return false;
  if (!(pso_borders_f4_ = make_pso(@"borders_enlarge_f4"))) return false;

  buf_dummy_f32_ = [device_ newBufferWithLength:64 options:MTLResourceStorageModePrivate];
  buf_audit_ = [device_ newBufferWithLength:sizeof(uint32_t) * 2 options:MTLResourceStorageModeShared];
  buf_scopes_hist_ = [device_ newBufferWithLength:sizeof(uint32_t) * 1024 options:MTLResourceStorageModeShared];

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
    buf_spatial_cache_f4_ = [device_ newBufferWithLength:npix * sizeof(float) * 4 options:priv];
    buf_ping_f4_ = [device_ newBufferWithLength:npix * sizeof(float) * 4 options:priv];
    buf_pong_f4_ = [device_ newBufferWithLength:npix * sizeof(float) * 4 options:priv];
    buf_orig_f4_ = [device_ newBufferWithLength:npix * sizeof(float) * 4 options:priv];
    buf_mask_f32_ = [device_ newBufferWithLength:npix * sizeof(float) options:shared];
    buf_mask_drawn_f32_ = [device_ newBufferWithLength:npix * sizeof(float) options:shared];
    buf_mask_exp_f32_ = [device_ newBufferWithLength:npix * sizeof(float) options:shared];
    buf_mask_cb_f32_ = [device_ newBufferWithLength:npix * sizeof(float) options:shared];
    const size_t out_bytes = npix * sizeof(uint16_t) * 4;
    if (out_bytes > alloc_out_pack_bytes_ || !buf_out_pack_) {
      buf_out_pack_ = [device_ newBufferWithLength:out_bytes options:shared];
      alloc_out_pack_bytes_ = out_bytes;
    }

    te_map_w_ = std::max(1u, (work_w + 3u) / 4u);
    te_map_h_ = std::max(1u, (work_h + 3u) / 4u);
    const size_t te_bytes = size_t(te_map_w_) * te_map_h_ * sizeof(float);
    buf_te_q4_a_ = [device_ newBufferWithLength:te_bytes options:priv];
    buf_te_q4_b_ = [device_ newBufferWithLength:te_bytes options:priv];
    MTLTextureDescriptor* td =
        [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatR32Float
                                                           width:te_map_w_
                                                          height:te_map_h_
                                                       mipmapped:NO];
    td.storageMode = MTLStorageModePrivate;
    td.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
    tex_te_q4_ = [device_ newTextureWithDescriptor:td];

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
    if (!resolve_raster_mask_path(rf, raster_root_override_, full_path, err)) {
      return false;
    }
    std::error_code ec;
    uint64_t fsz = fs::file_size(full_path, ec);
    // Keyed by exact multi_priority + path + space + exif_orientation + file size
    auto it = raster_cache_.find(rf.multi_priority);
    if (it != raster_cache_.end() && it->second.path == full_path &&
        it->second.file_size == fsz && it->second.space == rf.space &&
        it->second.exif_orientation == raw_.info.exif_orientation) {
      continue;
    }
    LoadedRaster lr;
    lr.path = full_path;
    lr.file_size = fsz;
    lr.space = rf.space;
    lr.exif_orientation = raw_.info.exif_orientation;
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
         mipmapLevel:0
               slice:0
           withBytes:cube.rgba.data()
         bytesPerRow:size_t(cube.size) * 4 * sizeof(float)
       bytesPerImage:size_t(cube.size) * cube.size * 4 * sizeof(float)];
  lut3d_cache_.tex = tex;
  lut3d_cache_.path = p.filepath;
  std::memcpy(lut3d_cache_.dom_min, cube.domain_min, sizeof(cube.domain_min));
  std::memcpy(lut3d_cache_.dom_max, cube.domain_max, sizeof(cube.domain_max));
  return true;
}

void MetalEngine::encode_mask_f4(id<MTLComputeCommandEncoder> enc,
                                 id<MTLBuffer> img_buf,
                                 id<MTLBuffer> dst_mask_buf,
                                 const ModuleMask& mask,
                                 uint32_t w,
                                 uint32_t h,
                                 uint32_t flip_mode,
                                 const CropParams& crop,
                                 uint32_t& dispatch_count,
                                 uint32_t& mask_passes) {
  auto& gpu_shapes = mask_pool_.scratch_shapes;
  auto& verts = mask_pool_.scratch_verts;
  gpu_shapes.clear();
  verts.clear();
  for (const auto& s : mask.shapes) {
    MaskShapeF32 gs{};
    gs.kind = uint32_t(s.kind);
    gs.pt_offset = uint32_t(verts.size() / 2);
    gs.pt_count = uint32_t(s.points.size() / 2);
    gs.state = s.state | (s.invert ? MASK_STATE_INVERSE : 0u);
    gs.cx = s.cx; gs.cy = s.cy; gs.rx = s.rx; gs.ry = s.ry;
    gs.rotation = s.rotation; gs.feather = s.feather; gs.opacity = s.opacity;
    gpu_shapes.push_back(gs);
    verts.insert(verts.end(), s.points.begin(), s.points.end());
  }
  if (gpu_shapes.empty()) gpu_shapes.push_back(MaskShapeF32{});
  if (verts.empty()) verts.resize(2, 0.0f);

  const size_t shapes_bytes = gpu_shapes.size() * sizeof(MaskShapeF32);
  const size_t verts_bytes = verts.size() * sizeof(float);
  auto bind_pooled = [&](std::vector<id<MTLBuffer>>& pool, size_t slot,
                         const void* src, size_t bytes, NSUInteger idx) {
    if (bytes <= 4096u) {
      [enc setBytes:src length:bytes atIndex:idx];
      return;
    }
    if (slot >= pool.size()) pool.resize(slot + 1, nil);
    id<MTLBuffer> b = pool[slot];
    if (!b || b.length < bytes) {
      b = [device_ newBufferWithLength:std::max<size_t>(bytes, 256u)
                               options:MTLResourceStorageModeShared];
      pool[slot] = b;
    }
    std::memcpy(b.contents, src, bytes);
    [enc setBuffer:b offset:0 atIndex:idx];
  };

  MaskEvalUniforms mu{};
  mu.width = w; mu.height = h;
  mu.mask_mode = mask.has_blend ? mask.blend.mask_mode : (mask.shapes.empty() ? 0u : 3u);
  if (mask.parametric.enabled) mu.mask_mode |= 5u;
  mu.mask_combine = mask.has_blend ? mask.blend.mask_combine : (mask.invert ? 1u : 0u);
  mu.shape_count = uint32_t(mask.shapes.size());
  mu.blendif = mask.blend.blendif;
  mu.opacity = mask.has_blend ? std::clamp(mask.blend.opacity / 100.0f, 0.0f, 1.0f) : mask.opacity;
  mu.flip_mode = flip_mode;
  mu.crop_cx = crop.enabled ? crop.cx : 0.0f;
  mu.crop_cy = crop.enabled ? crop.cy : 0.0f;
  mu.crop_cw = crop.enabled ? crop.cw : 1.0f;
  mu.crop_ch = crop.enabled ? crop.ch : 1.0f;
  static_assert(sizeof(mu.blendif_params) == sizeof(mask.blend.blendif_parameters));
  std::memcpy(mu.blendif_params, mask.blend.blendif_parameters.data(), sizeof(mu.blendif_params));
  std::memcpy(mu.blendif_boost, mask.blend.blendif_boost_factors.data(), sizeof(mu.blendif_boost));
  mu.feather_radius = mask.blend.feathering_radius;
  mu.blur_radius = mask.blend.blur_radius;

  id<MTLBuffer> raster_buf = buf_dummy_f32_;
  if (mu.mask_mode & 8u) {
    auto it = raster_cache_.find(mask.blend.raster_mask_instance);
    if (it != raster_cache_.end() && it->second.buf) {
      raster_buf = it->second.buf;
      mu.raster_w = it->second.w;
      mu.raster_h = it->second.h;
      mu.raster_invert = mask.blend.raster_mask_invert ? 1u : 0u;
    }
  }

  [enc setBuffer:img_buf offset:0 atIndex:0];
  [enc setBuffer:dst_mask_buf offset:0 atIndex:1];
  bind_pooled(mask_pool_.shape_bufs, mask_pool_.cursor, gpu_shapes.data(), shapes_bytes, 2);
  bind_pooled(mask_pool_.vert_bufs, mask_pool_.cursor, verts.data(), verts_bytes, 3);
  if (shapes_bytes > 4096u || verts_bytes > 4096u) ++mask_pool_.cursor;
  [enc setBuffer:raster_buf offset:0 atIndex:4];
  [enc setBytes:&mu length:sizeof(mu) atIndex:5];
  dispatch_2d(enc, pso_mask_eval_f4_, w, h);
  dispatch_count += 1;
  mask_passes += 1;

  // Parametric mask spatial refinement (blendop v14 feathering_radius/
  // blur_radius). Both radii are 0 in every catalog default and in every mask
  // this engine authors today, so the fast path stays BIT-EXACT: nothing below
  // runs unless the grade actually asked for feathering or blur.
  const float feather_px = std::clamp(mask.blend.feathering_radius, 0.0f, 64.0f);
  const float blur_px = std::clamp(mask.blend.blur_radius, 0.0f, 64.0f);
  if (feather_px > 0.0f || blur_px > 0.0f) {
    const int radius = int(std::lround(std::min(64.0f, std::max(feather_px, blur_px))));
    if (radius > 0) {
      const size_t need = size_t(w) * size_t(h) * sizeof(float);
      if (!buf_mask_scratch_a_f32_ || buf_mask_scratch_a_bytes_ < need) {
        buf_mask_scratch_a_f32_ = [device_ newBufferWithLength:need options:MTLResourceStorageModeShared];
        buf_mask_scratch_a_bytes_ = need;
      }
      if (!buf_mask_scratch_b_f32_ || buf_mask_scratch_b_bytes_ < need) {
        buf_mask_scratch_b_f32_ = [device_ newBufferWithLength:need options:MTLResourceStorageModeShared];
        buf_mask_scratch_b_bytes_ = need;
      }
      if (!buf_mask_scratch_a_f32_ || !buf_mask_scratch_b_f32_) return;  // out of memory: keep the sharp mask
      const float sigma_s = std::max(radius * 0.5f, 0.5f);
      const float sigma_r = 0.08f;  // edge tolerance on the scene-linear guide
      MaskBlurUniforms bu{};
      bu.width = w;
      bu.height = h;
      bu.radius = int32_t(radius);
      bu.inv_sigma_s = 1.0f / sigma_s;
      bu.inv_sigma_r = 1.0f / sigma_r;
      // Pass 1: horizontal, pass 2: vertical. `guided` only for feathering: a
      // plain `blur_radius` is the non-edge-aware blur of the mask.
      bu.guided = feather_px > 0.0f ? 1u : 0u;
      bu.dir = 0;
      [enc setBuffer:dst_mask_buf offset:0 atIndex:0];
      [enc setBuffer:buf_mask_scratch_a_f32_ offset:0 atIndex:1];
      [enc setBuffer:img_buf offset:0 atIndex:2];
      [enc setBytes:&bu length:sizeof(bu) atIndex:3];
      dispatch_2d(enc, pso_mask_blur_sep_f4_, w, h);
      bu.dir = 1;
      [enc setBuffer:buf_mask_scratch_a_f32_ offset:0 atIndex:0];
      [enc setBuffer:dst_mask_buf offset:0 atIndex:1];
      [enc setBytes:&bu length:sizeof(bu) atIndex:3];
      dispatch_2d(enc, pso_mask_blur_sep_f4_, w, h);
      dispatch_count += 2;
      mask_passes += 2;
    }
  }
}

// Scene-linear auto-exposure for the ANE preview (computed on the shared
// Rec2020 preview buffer AFTER cam_to_rec2020 + upright flip + crop).
//
// Vision/CoreML are trained on display-range images. A floodlit ISO-4000 RAW
// frame is still normalised to a clipping white of 1.0, so its faces sit 2-4
// stops under mid-gray and both `VNDetectFaceLandmarksRequest` and
// `VNDetectFaceRectanglesRequest` return nothing (measured on DSC01401/01503:
// zero faces, `ai.skin` 0.0% on target faces). Lift the scene median toward
// 0.18 (clamped to [1, 8]) with a Reinhard-safe p98 highlight cap (2.5 / p98).
static float ai_preview_exposure_gain_rec2020(const float* px, uint32_t w, uint32_t h) {
  if (px == nullptr || w < 8 || h < 8) return 1.0f;
  const double npix = double(w) * double(h);
  const uint32_t step = std::max<uint32_t>(1u, uint32_t(std::sqrt(npix / 40000.0)));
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
  const float p50 = quantile(0.50);
  const float p98 = quantile(0.98);
  float gain = 0.18f / std::max(p50, 1e-5f);
  gain = std::clamp(gain, 1.0f, 8.0f);
  if (p98 > 1e-5f) gain = std::min(gain, 2.5f / p98);
  return std::max(1.0f, gain);
}

bool MetalEngine::compute_ai_mask_into_buf(id<MTLBuffer> img_buf,
                                           const AiMaskSpec& spec,
                                           float opacity,
                                           bool invert_override,
                                           uint32_t w,
                                           uint32_t h,
                                           PipeStats& stats,
                                           std::string& err,
                                           id<MTLBuffer> sensor_img,
                                           uint32_t sensor_w,
                                           uint32_t sensor_h,
                                           uint32_t sensor_src_w,
                                           uint32_t sensor_src_h,
                                           uint32_t flip_mode,
                                           const CropParams& crop,
                                           const AShiftLensUniforms* geo_alu,
                                           bool geo_has_warp) {
  const double t0 = now_ms();
  // 1280 keeps ~2.1x the linear detail of the old 768 preview: faces that only
  // occupy 2-3% of a wide stage shot stay inside Vision's reliable range.
  const uint32_t max_side = 1280u;
  const bool can_snapshot = (sensor_img != nil) && sensor_w > 0 && sensor_h > 0;
  // Derive AI preview dimensions from the PHOTO (post-flip, post-crop) rather than
  // the render viewport so AI masks are strictly invariant to render scale (--width).
  uint32_t photo_w = w, photo_h = h;
  if (can_snapshot) {
    const uint32_t s_w0 = sensor_src_w ? sensor_src_w : sensor_w;
    const uint32_t s_h0 = sensor_src_h ? sensor_src_h : sensor_h;
    const bool swapped = (flip_mode == 5u || flip_mode == 6u);
    const uint32_t up_w0 = swapped ? s_h0 : s_w0;
    const uint32_t up_h0 = swapped ? s_w0 : s_h0;
    const float cw_f = crop.enabled ? std::clamp(crop.cw - crop.cx, 0.01f, 1.0f) : 1.0f;
    const float ch_f = crop.enabled ? std::clamp(crop.ch - crop.cy, 0.01f, 1.0f) : 1.0f;
    photo_w = std::max(16u, uint32_t(std::lround(double(up_w0) * cw_f)));
    photo_h = std::max(16u, uint32_t(std::lround(double(up_h0) * ch_f)));
  }
  uint32_t pw = photo_w, ph = photo_h;
  if (std::max(photo_w, photo_h) > max_side) {
    double s = double(max_side) / double(std::max(photo_w, photo_h));
    pw = std::max(16u, uint32_t(std::lround(photo_w * s)));
    ph = std::max(16u, uint32_t(std::lround(photo_h * s)));
  }
  const size_t bgra_bytes = size_t(pw) * ph * 4;
  if (!buf_ai_preview_bgra_ || ai_preview_bgra_w_ != pw || ai_preview_bgra_h_ != ph ||
      buf_ai_preview_bgra_.length < bgra_bytes) {
    buf_ai_preview_bgra_ = [device_ newBufferWithLength:bgra_bytes options:MTLResourceStorageModeShared];
    ai_preview_bgra_w_ = pw;
    ai_preview_bgra_h_ = ph;
    ai_preview_bgra_valid_ = false;
  }
  id<MTLBuffer> prev_buf = buf_ai_preview_bgra_;
  // The ANE preview is snapshotted ONCE per render from the pre-grade sensor
  // frame (see ai_mask_preview_sample_f4): identical bytes for every AI mask in
  // this render and for the canonical `ai_mask export_png` matte, independent of
  // the render scale and of any exposure/grade running before the mask. Falls
  // back to the current module input when the sensor frame is unavailable.
  id<MTLBuffer> preview_src = img_buf;
  uint32_t preview_src_w = w, preview_src_h = h;
  if (can_snapshot && pw > 0 && ph > 0) {
    if (!buf_ai_preview_f4_ || ai_preview_w_ != pw || ai_preview_h_ != ph) {
      buf_ai_preview_f4_ = [device_ newBufferWithLength:size_t(pw) * ph * sizeof(float) * 4
                                               options:MTLResourceStorageModeShared];
      ai_preview_w_ = pw; ai_preview_h_ = ph;
      ai_preview_valid_ = false;
      ai_preview_bgra_valid_ = false;
      ai_preview_exposure_ = 1.0f;
    }
    // Geometry + color-matrix guard: rebuild snapshot whenever Stage 2.5
    // ashift/lens/crop/flip geometry, WB active color matrix, or raw source changes.
    uint64_t geo_key = 14695981039346656037ULL;
    geo_key = fnv_val(geo_key, raw_generation_);
    geo_key = fnv_val(geo_key, raw_.info.is_rgb_input);
    if (!raw_.info.is_rgb_input) {
      geo_key = fnv_mix(geo_key, cam_to_rec2020_active_, sizeof(cam_to_rec2020_active_));
    }
    geo_key = fnv_val(geo_key, flip_mode);
    geo_key = fnv_val(geo_key, crop.enabled);
    geo_key = fnv_val(geo_key, crop.cx); geo_key = fnv_val(geo_key, crop.cy);
    geo_key = fnv_val(geo_key, crop.cw); geo_key = fnv_val(geo_key, crop.ch);
    geo_key = fnv_val(geo_key, pw); geo_key = fnv_val(geo_key, ph);
    geo_key = fnv_val(geo_key, sensor_src_w); geo_key = fnv_val(geo_key, sensor_src_h);
    geo_key = fnv_val(geo_key, uint32_t(geo_alu && geo_has_warp ? 1 : 0));
    if (geo_alu) {
      for (int i = 0; i < 4; ++i) {
        geo_key = fnv_val(geo_key, geo_alu->h_row0[i]);
        geo_key = fnv_val(geo_key, geo_alu->h_row1[i]);
        geo_key = fnv_val(geo_key, geo_alu->h_row2[i]);
      }
      geo_key = fnv_val(geo_key, geo_alu->k1);
      geo_key = fnv_val(geo_key, geo_alu->k2);
      geo_key = fnv_val(geo_key, geo_alu->par);
    }
    if (ai_preview_geo_key_ != geo_key) {
      ai_preview_geo_key_ = geo_key;
      ai_preview_valid_ = false;
      ai_preview_bgra_valid_ = false;
    }
    if (!ai_preview_valid_) {
      AiMaskPreviewSampleUniforms su{};
      su.dst_w = pw; su.dst_h = ph;
      su.src_w = sensor_src_w ? sensor_src_w : sensor_w;
      su.src_h = sensor_src_h ? sensor_src_h : sensor_h;
      su.flip_mode = flip_mode;
      su.crop = simd_float4{crop.enabled ? crop.cx : 0.0f, crop.enabled ? crop.cy : 0.0f,
                            crop.enabled ? crop.cw : 1.0f, crop.enabled ? crop.ch : 1.0f};
      su.has_geo_warp = (geo_alu && geo_has_warp) ? 1u : 0u;
      if (geo_alu) {
        su.geo_row0 = geo_alu->h_row0;
        su.geo_row1 = geo_alu->h_row1;
        su.geo_row2 = geo_alu->h_row2;
        su.par = geo_alu->par; su.k1 = geo_alu->k1; su.k2 = geo_alu->k2;
      } else {
        su.geo_row0 = simd_float4{0.0f, 0.0f, 0.0f, 0.0f};
        su.geo_row1 = simd_float4{0.0f, 0.0f, 0.0f, 0.0f};
        su.geo_row2 = simd_float4{0.0f, 0.0f, 0.0f, 0.0f};
        su.par = 1.0f; su.k1 = 0.0f; su.k2 = 0.0f;
      }
      const float* cm = raw_.info.is_rgb_input ? kIdentity3 : cam_to_rec2020_active_;
      set_mat3_rows(su.row0, su.row1, su.row2, cm);
      su.exposure = 1.0f;
      id<MTLCommandBuffer> scb = [queue_ commandBuffer];
      id<MTLComputeCommandEncoder> senc = [scb computeCommandEncoder];
      [senc setBuffer:sensor_img offset:0 atIndex:0];
      [senc setBuffer:buf_ai_preview_f4_ offset:0 atIndex:1];
      [senc setBytes:&su length:sizeof(su) atIndex:2];
      dispatch_2d(senc, pso_ai_mask_preview_sample_, pw, ph);
      [senc endEncoding];
      [scb commit];
      [scb waitUntilCompleted];
      stats.dispatch_count += 1;
      ai_preview_exposure_ = raw_.info.is_rgb_input
          ? 1.0f
          : ai_preview_exposure_gain_rec2020(
                static_cast<const float*>(buf_ai_preview_f4_.contents), pw, ph);
      ai_preview_valid_ = true;
      ai_preview_bgra_valid_ = false;
    }
    if (std::fabs(ai_preview_exposure_ - 1.0f) > 1e-4f) stats.ai_preview_exposure = ai_preview_exposure_;
    preview_src = buf_ai_preview_f4_;
    preview_src_w = pw; preview_src_h = ph;
  }

  // Stable per-frame key so SAM 3.1 ImageEncoder, BiRefNet v2 features AND the
  // Metal ai_preview_bgra8_from_f4 output are all cached across AI masks / scrub!
  uint64_t frame_key = 14695981039346656037ULL;
  frame_key = fnv_val(frame_key, raw_generation_);
  frame_key = fnv_val(frame_key, raw_.info.is_rgb_input);
  if (!raw_.info.is_rgb_input) {
    frame_key = fnv_mix(frame_key, cam_to_rec2020_active_, sizeof(cam_to_rec2020_active_));
  }
  frame_key = fnv_val(frame_key, pw);
  frame_key = fnv_val(frame_key, ph);
  frame_key = fnv_val(frame_key, flip_mode);
  frame_key = fnv_val(frame_key, crop.enabled);
  frame_key = fnv_val(frame_key, crop.cx);
  frame_key = fnv_val(frame_key, crop.cy);
  frame_key = fnv_val(frame_key, crop.cw);
  frame_key = fnv_val(frame_key, crop.ch);
  frame_key = fnv_val(frame_key, can_snapshot ? ai_preview_exposure_ : 1.0f);
  frame_key = fnv_val(frame_key, uint32_t(geo_alu && geo_has_warp ? 1 : 0));
  if (geo_alu) {
    for (int i = 0; i < 4; ++i) {
      frame_key = fnv_val(frame_key, geo_alu->h_row0[i]);
      frame_key = fnv_val(frame_key, geo_alu->h_row1[i]);
      frame_key = fnv_val(frame_key, geo_alu->h_row2[i]);
    }
    frame_key = fnv_val(frame_key, geo_alu->k1);
    frame_key = fnv_val(frame_key, geo_alu->k2);
    frame_key = fnv_val(frame_key, geo_alu->par);
  }

  if (!can_snapshot || !ai_preview_bgra_valid_ || ai_preview_bgra_key_ != frame_key) {
    id<MTLCommandBuffer> pcb = [queue_ commandBuffer];
    id<MTLComputeCommandEncoder> penc = [pcb computeCommandEncoder];
    AiPreviewUniforms pu{preview_src_w, preview_src_h, pw, ph,
                         can_snapshot ? ai_preview_exposure_ : 1.0f, 0.0f, 0.0f, 0.0f};
    [penc setBuffer:preview_src offset:0 atIndex:0];
    [penc setBuffer:prev_buf offset:0 atIndex:1];
    [penc setBytes:&pu length:sizeof(pu) atIndex:2];
    dispatch_2d(penc, pso_ai_preview_bgra_, pw, ph);
    [penc endEncoding];
    [pcb commit];
    [pcb waitUntilCompleted];
    stats.dispatch_count += 1;
    if (can_snapshot && pcb.error == nil) {
      ai_preview_bgra_valid_ = true;
      ai_preview_bgra_key_ = frame_key;
    } else {
      ai_preview_bgra_valid_ = false;
    }
  }

  AiMaskRefineUniforms ru{};
  ru.width = w; ru.height = h;
  ru.invert = (spec.invert ^ invert_override) ? 1u : 0u;
  // Clip to box ONLY for explicit mode=="box"; exemplar matches across the ENTIRE frame!
  ru.has_box = (spec.has_box && spec.mode == "box") ? 1u : 0u;
  ru.has_fg_seed = 0u;
  ru.feather = spec.feather;
  ru.opacity = std::clamp(opacity, 0.0f, 1.0f);
  ru.box = simd_float4{spec.box[0], spec.box[1], spec.box[2], spec.box[3]};
  const uint8_t* pbytes = static_cast<const uint8_t*>(prev_buf.contents);

  // `pbytes` is already in cropped upright orientation (ai_mask_preview_sample_f4 applied flip_mode),
  // and ai_mask_guided_refine_f4 / ai_mask_sensor_refine_f4 expect upright coarse_buf.
  // Clear spec.invert here so invert is applied exactly once in ai_mask_refine_value (avoiding double-invert).
  AiMaskSpec sam_spec = spec;
  sam_spec.invert = false;

  id<MTLBuffer> coarse_buf = nil;
  uint32_t mw = 0, mh = 0;
  std::string backend;
  double ane_ms = 0.0;
  if (!ane_->compute_ai_mask_f32(pbytes, pw, ph, 1u, sam_spec, coarse_buf, mw, mh,
                                 backend, ane_ms, err, frame_key) || !coarse_buf) {
    if (err.empty()) err = "AI mask CoreML inference failed";
    return false;
  }

  ru.raw_mask_w = mw; ru.raw_mask_h = mh;
  {
    id<MTLCommandBuffer> rcb = [queue_ commandBuffer];
    id<MTLComputeCommandEncoder> renc = [rcb computeCommandEncoder];
    [renc setBuffer:img_buf offset:0 atIndex:0];
    [renc setBuffer:coarse_buf offset:0 atIndex:1];
    [renc setBuffer:buf_mask_f32_ offset:0 atIndex:2];
    [renc setBytes:&ru length:sizeof(ru) atIndex:3];
    dispatch_2d(renc, pso_ai_mask_refine_, w, h);
    [renc endEncoding];
    [rcb commit];
    [rcb waitUntilCompleted];
    stats.dispatch_count += 1;
    stats.mask_passes += 1;
  }

  if (!spec.export_png_path.empty()) {
    if (spec.export_match_output_size) {
      // CLI `--ai-mask-out` with explicit `--width`/`--height`: export upright matte
      // matching the rendered output geometry (w x h) with unscaled [0, 1] alpha.
      std::vector<float> unscaled(size_t(w) * h);
      const float* src_m = static_cast<const float*>(buf_mask_f32_.contents);
      const float inv_op = (ru.opacity > 1e-4f) ? (1.0f / ru.opacity) : 1.0f;
      for (size_t i = 0; i < unscaled.size(); ++i) {
        unscaled[i] = std::clamp(src_m[i] * inv_op, 0.0f, 1.0f);
      }
      if (!export_mask_png16(spec.export_png_path, unscaled.data(), w, h, err)) {
        return false;
      }
    } else {
      // Canonical interchange asset (`op: ai_mask export_png` or CLI without --width):
      // 0..1 detection matte at exact rawprepare sensor dimensions in SENSOR orientation.
      const bool can_export_sensor = (sensor_img != nil) && sensor_w > 0 && sensor_h > 0;
      if (can_export_sensor) {
        id<MTLBuffer> sensor_mask = [device_ newBufferWithLength:size_t(sensor_w) * sensor_h * sizeof(float)
                                                    options:MTLResourceStorageModeShared];
        AiMaskSensorRefineUniforms su{};
        su.width = sensor_w; su.height = sensor_h;
        su.src_w = sensor_src_w ? sensor_src_w : sensor_w;
        su.src_h = sensor_src_h ? sensor_src_h : sensor_h;
        su.raw_mask_w = mw; su.raw_mask_h = mh;
        su.flip_mode = flip_mode;
        su.invert = ru.invert; su.has_box = ru.has_box; su.has_fg_seed = ru.has_fg_seed;
        su.feather = ru.feather;
        su.crop = simd_float4{crop.enabled ? crop.cx : 0.0f, crop.enabled ? crop.cy : 0.0f,
                              crop.enabled ? crop.cw : 1.0f, crop.enabled ? crop.ch : 1.0f};
        // Canonical sensor matte: apply the INVERSE of the Stage 2.5 warp so the
        // exported sensor-space matte aligns with the same warped content the
        // render (and the AI preview) saw. H is inverted host-side below.
        su.has_geo_warp = (geo_alu && geo_has_warp) ? 1u : 0u;
        float geo_hinv[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
        if (geo_alu && geo_has_warp) {
          const float* m0 = reinterpret_cast<const float*>(&geo_alu->h_row0);
          const float* m1 = reinterpret_cast<const float*>(&geo_alu->h_row1);
          const float* m2 = reinterpret_cast<const float*>(&geo_alu->h_row2);
          const float a = m0[0], b = m0[1], c = m0[2];
          const float d = m1[0], e = m1[1], f = m1[2];
          const float g = m2[0], h2 = m2[1], i2 = m2[2];
          const float A =  (e * i2 - f * h2), B = -(d * i2 - f * g), C =  (d * h2 - e * g);
          const float D = -(b * i2 - c * h2), E =  (a * i2 - c * g), F = -(a * h2 - b * g);
          const float G =  (b * f - c * e), H2 = -(a * f - c * d), I =  (a * e - b * d);
          float det = a * A + b * B + c * C;
          if (std::fabs(det) < 1e-12f) det = 1e-12f * (det >= 0.0f ? 1.0f : -1.0f);
          const float invdet = 1.0f / det;
          geo_hinv[0] = A * invdet; geo_hinv[1] = D * invdet; geo_hinv[2] = G * invdet;
          geo_hinv[3] = B * invdet; geo_hinv[4] = E * invdet; geo_hinv[5] = H2 * invdet;
          geo_hinv[6] = C * invdet; geo_hinv[7] = F * invdet; geo_hinv[8] = I * invdet;
        }
        set_mat3_rows(su.geo_row0, su.geo_row1, su.geo_row2, geo_hinv);
        su.par = geo_alu ? geo_alu->par : 1.0f;
        su.k1 = geo_alu ? geo_alu->k1 : 0.0f;
        su.k2 = geo_alu ? geo_alu->k2 : 0.0f;
        su.box = ru.box; su.fg_color = ru.fg_color; su.bg_color = ru.bg_color;
        id<MTLCommandBuffer> ecb = [queue_ commandBuffer];
        id<MTLComputeCommandEncoder> eenc = [ecb computeCommandEncoder];
        [eenc setBuffer:sensor_img offset:0 atIndex:0];
        [eenc setBuffer:coarse_buf offset:0 atIndex:1];
        [eenc setBuffer:sensor_mask offset:0 atIndex:2];
        [eenc setBytes:&su length:sizeof(su) atIndex:3];
        dispatch_2d(eenc, pso_ai_mask_sensor_refine_, sensor_w, sensor_h);
        [eenc endEncoding];
        [ecb commit];
        [ecb waitUntilCompleted];
        stats.dispatch_count += 1;
        stats.mask_passes += 1;
        if (!export_mask_png16(spec.export_png_path, static_cast<const float*>(sensor_mask.contents),
                                sensor_w, sensor_h, err)) {
          return false;
        }
      } else if (!export_mask_png16(spec.export_png_path, static_cast<const float*>(buf_mask_f32_.contents), w, h, err)) {
        return false;
      }
    }
  }
  if (!spec.export_overlay_path.empty()) {
    const uint32_t ov_w = spec.export_match_output_size ? w : pw;
    const uint32_t ov_h = spec.export_match_output_size ? h : ph;
    if (!export_mask_overlay_image(spec.export_overlay_path, pbytes, pw, ph,
                                   static_cast<const float*>(buf_mask_f32_.contents), w, h, err,
                                   ov_w, ov_h)) {
      return false;
    }
  }
  stats.used_ane = true;
  stats.ane_ms += ane_ms;
  stats.ai_mask_ms += (now_ms() - t0);
  stats.ai_mask_backend = backend;
  return true;
}

void MetalEngine::update_active_color_matrix(const PipeState& state) {
  std::memcpy(cam_to_rec2020_active_, raw_.info.cam_to_rec2020, sizeof(cam_to_rec2020_active_));
  const DngColorProfile& prof = raw_.info.dng;
  float active_w1 = prof.frame_weight1;
  // Dual-illuminant RAW DNGs only: RGB/CIRAW inputs are already in linear Rec2020
  // with identity cam_to_rec2020, and single-illuminant DNGs have nothing to interpolate.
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

  // Sync DNG 1.4 ProfileLookTable & ProfileToneCurve buffers once per loaded RAW.
  if (dng_lut_generation_ != raw_generation_) {
    dng_has_hsm_ = false;
    dng_has_look_ = false;
    dng_has_tc_ = false;
    buf_dng_hsm_f4_ = nil;
    buf_dng_look_f4_ = nil;
    buf_dng_tc_f32_ = nil;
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

  // Sync illuminant-interpolated DNG 1.4 ProfileHueSatMap buffer on load or WB change.
  if (!raw_.info.is_rgb_input && prof.valid && prof.has_hue_sat_map &&
      (!dng_has_hsm_ || std::fabs(cached_dng_hsm_weight_ - active_w1) > 1e-5f)) {
    std::vector<float> hsm_rgba;
    if (dng_bake_hue_sat_map_f4(prof, active_w1, hsm_rgba)) {
      const size_t bytes = hsm_rgba.size() * sizeof(float);
      if (!buf_dng_hsm_f4_ || buf_dng_hsm_f4_.length < bytes) {
        buf_dng_hsm_f4_ = [device_ newBufferWithLength:bytes options:MTLResourceStorageModeShared];
      }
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
  if (dng_has_hsm_ && prof.has_hue_sat_map) {
    u.dng_hsm_dims = simd_uint4{prof.hsm_dims[0], prof.hsm_dims[1], prof.hsm_dims[2], prof.hsm_encoding};
  } else {
    u.dng_hsm_dims = simd_uint4{0, 0, 0, 0};
  }
  if (dng_has_look_ && prof.has_look_table) {
    u.dng_look_dims = simd_uint4{prof.look_dims[0], prof.look_dims[1], prof.look_dims[2], prof.look_encoding};
  } else {
    u.dng_look_dims = simd_uint4{0, 0, 0, 0};
  }
  u.dng_has_tc = dng_has_tc_ ? 1u : 0u;
  // DNG 1.4 DefaultBlackRender = Auto (0 / absent): smooth C^inf optical viewing-flare
  // toe f(p) = s * p * (p + a) / (p + k) with positive shadow slope m0 = s*a/k (~0.266,
  // zero deep-shadow crush), anchored at mid-gray 0.18 (f(0.18) = 0.18), and smoothly
  // blended back to exact identity f(x) = x above 0.55 (zero HDR knee boost). Skipped
  // for RGB inputs, when a DNG ships ProfileToneCurve, or when DefaultBlackRender == 1.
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
  for (int i = 0; i < 9; ++i) u.te_ev[i] = te.ev[i];
  u.te_exposure_boost = te.exposure_boost;
}

void MetalEngine::fill_channelmixer_stage(const ChannelMixerRGBParams& cm, FusedPointwiseUniforms& u) const {
  if (!matrix_memo_.chmix_valid ||
      matrix_memo_.chmix_adapt != cm.adaptation ||
      matrix_memo_.chmix_xy[0] != cm.x ||
      matrix_memo_.chmix_xy[1] != cm.y ||
      std::memcmp(matrix_memo_.chmix_in, cm.matrix, sizeof(cm.matrix)) != 0) {
    compute_channelmixerrgb_matrix(cm, matrix_memo_.chmix_out);
    std::memcpy(matrix_memo_.chmix_in, cm.matrix, sizeof(cm.matrix));
    matrix_memo_.chmix_adapt = cm.adaptation;
    matrix_memo_.chmix_xy[0] = cm.x;
    matrix_memo_.chmix_xy[1] = cm.y;
    matrix_memo_.chmix_valid = true;
  }
  set_mat3_rows(u.cm_r0, u.cm_r1, u.cm_r2, matrix_memo_.chmix_out);
  u.chmix_clip = cm.clip ? 1.0f : 0.0f;
  u.chmix_opacity = cm.mask.has_blend ? std::clamp(cm.mask.blend.opacity / 100.0f, 0.0f, 1.0f) : 1.0f;
}

void MetalEngine::fill_colorequal_stage(const ColorEqualParams& ce, FusedPointwiseUniforms& u) const {
  u.ce_threshold = ce.threshold;
  u.ce_smoothing = ce.smoothing_hue;
  u.ce_hue_shift = ce.hue_shift * 3.14159265f / 180.0f;
  u.ce_opacity = ce.mask.has_blend ? std::clamp(ce.mask.blend.opacity / 100.0f, 0.0f, 1.0f) : 1.0f;
  for (int i = 0; i < 8; ++i) {
    u.ce_sat[i] = ce.sat[i];
    u.ce_hue[i] = ce.hue[i] * 3.14159265f / 180.0f;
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
  uint32_t sb = 0u;
  if (state.primaries.enabled) {
    sb |= STAGE_PRIMARIES;
    float pm[9];
    build_inset_matrix(-state.primaries.red_purity * 0.5f,
                       -state.primaries.green_purity * 0.5f,
                       -state.primaries.blue_purity * 0.5f, pm);
    set_mat3_rows(u.pr_r0, u.pr_r1, u.pr_r2, pm);
    float th = state.primaries.achromatic_tint_hue * 3.14159265f / 180.0f;
    float tp = state.primaries.achromatic_tint_purity * 0.25f;
    u.primaries_tint = simd_float4{
        tp * std::cos(th),
        tp * (-0.5f * std::cos(th) + 0.866f * std::sin(th)),
        tp * (-0.5f * std::cos(th) - 0.866f * std::sin(th)),
        0.0f};
  }
  if (state.negadoctor.enabled) {
    sb |= STAGE_NEGADOCTOR;
    u.neg_dmax = state.negadoctor.dmax;
    u.neg_black = state.negadoctor.black;
    u.neg_gamma = state.negadoctor.gamma;
    u.neg_dmin = simd_float4{state.negadoctor.dmin[0], state.negadoctor.dmin[1], state.negadoctor.dmin[2], state.negadoctor.dmin[3]};
    u.neg_wb = simd_float4{state.negadoctor.wb_high[0], state.negadoctor.wb_high[1], state.negadoctor.wb_high[2], state.negadoctor.wb_high[3]};
  }
  if (state.rgblevels.enabled) {
    sb |= STAGE_RGBLEVELS;
    float lb[4]{}, lg[4]{}, lw[4]{};
    for (int c = 0; c < 3; ++c) {
      lb[c] = state.rgblevels.levels[c][0];
      float mid = std::clamp(state.rgblevels.levels[c][1], 0.05f, 0.95f);
      lg[c] = std::log(0.5f) / std::log(mid);
      lw[c] = std::max(state.rgblevels.levels[c][2], lb[c] + 1e-4f);
    }
    u.lv_black = simd_float4{lb[0], lb[1], lb[2], 0.0f};
    u.lv_gamma = simd_float4{lg[0], lg[1], lg[2], 0.0f};
    u.lv_white = simd_float4{lw[0], lw[1], lw[2], 1.0f};
  }
  if (state.colorharmonizer.enabled) {
    sb |= STAGE_COLORHARMONIZER;
    u.harm_anchor_rad = state.colorharmonizer.anchor_hue * 3.14159265f / 180.0f;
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
    u.gnd_rot_rad = state.graduatednd.rotation * 3.14159265f / 180.0f; u.gnd_offset = state.graduatednd.offset;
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
        if (!mat3_inv(matrix_memo_.sig_inset, matrix_memo_.sig_outset)) {
          std::memcpy(matrix_memo_.sig_outset, kIdentity3, sizeof(matrix_memo_.sig_outset));
        }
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

void MetalEngine::fill_colorout_stage(const PipeState& state, uint32_t out_mode_bit, FusedPointwiseUniforms& u) const {
  OutputColorSpace ocs = state.colorout.color_space;
  if (state.colorout.display_p3 && ocs == OutputColorSpace::SRGB) ocs = OutputColorSpace::DisplayP3;
  const float* omat = kRec2020ToSrgb;
  u.transfer_mode = state.colorout.edr_linear ? 3u : 0u;
  if (ocs == OutputColorSpace::DisplayP3) omat = kRec2020ToDisplayP3;
  else if (ocs == OutputColorSpace::AdobeRGB) { omat = kRec2020ToAdobeRGB; u.transfer_mode = 1u; }
  else if (ocs == OutputColorSpace::Rec2020) { omat = kIdentity3; }
  const int32_t ocs_key = int32_t(ocs);
  if (!matrix_memo_.colorout_valid || matrix_memo_.colorout_key != ocs_key) {
    compute_gamut_xyz_mats(omat, matrix_memo_.colorout_ox, matrix_memo_.colorout_ix);
    matrix_memo_.colorout_key = ocs_key;
    matrix_memo_.colorout_valid = true;
  }
  set_mat3_rows(u.out_r0, u.out_r1, u.out_r2, omat);
  set_mat3_rows(u.out_ox0, u.out_ox1, u.out_ox2, matrix_memo_.colorout_ox);
  set_mat3_rows(u.out_ix0, u.out_ix1, u.out_ix2, matrix_memo_.colorout_ix);
  (void)out_mode_bit;
}

void MetalEngine::fill_fused_fp32_uniforms(const PipeState& state,
                                           uint32_t w,
                                           uint32_t h,
                                           bool include_colorin,
                                           bool has_exp_mask,
                                           bool has_cb_mask,
                                           bool pack_16bit,
                                           uint32_t out_mode_bit,
                                           uint32_t& out_stage_bits,
                                           uint32_t& out_mask_bits,
                                           FusedPointwiseUniforms& u) const {
  u = FusedPointwiseUniforms{};
  u.width = w; u.height = h;
  uint32_t sb = 0u;

  if (include_colorin) {
    sb |= STAGE_COLORIN;
    fill_colorin_stage(u);
  }
  const ExposureParams& ep = state.exposure_instances.empty() ? state.exposure : state.exposure_instances.front();
  if (ep.enabled) {
    sb |= STAGE_EXPOSURE;
    fill_exposure_stage(ep, has_exp_mask, u);
  }
  if (state.toneequal.enabled) {
    sb |= STAGE_TONEEQUAL;
    fill_toneequal_stage(state.toneequal, u);
  }
  if (state.channelmixerrgb.enabled) {
    sb |= STAGE_CHANNELMIXER;
    fill_channelmixer_stage(state.channelmixerrgb, u);
  }
  if (state.colorequal.enabled) {
    sb |= STAGE_COLOREQUAL;
    fill_colorequal_stage(state.colorequal, u);
  }
  const ColorBalanceRGBParams& cb = state.colorbalancergb_instances.empty() ? state.colorbalancergb : state.colorbalancergb_instances.front();
  if (cb.enabled) {
    sb |= STAGE_COLORBALANCERGB;
    fill_colorbalancergb_stage(cb, has_cb_mask, u);
  }
  sb |= fill_creative_tail_stages(state, true, u);
  if (state.grain.enabled || state.dither.enabled) {
    sb |= STAGE_GRAIN_DITHER;
    fill_grain_dither_stage(state, pack_16bit, u);
  }
  if (out_mode_bit != 0u) {
    sb |= out_mode_bit;
    fill_colorout_stage(state, out_mode_bit, u);
  }

  u.flags = sb;
  out_stage_bits = sb;
  out_mask_bits = u.mask_flags;
}

bool MetalEngine::execute(const PipeState& state,
                          uint32_t viewport_w,
                          uint32_t viewport_h,
                          bool pack_16bit,
                          id<MTLTexture> drawable_tex,
                          id<MTLBuffer> custom_out_buf,
                          void (^on_done)(const PipeStats&),
                          PipeStats& stats,
                          std::string& err) {
  const double t_wall0 = now_ms();

  // Cache validity for the demosaic / spatial / tone-equalizer / mask stages is
  // accumulated here while encoding and applied only once the GPU work has
  // actually completed. A render that returns early (or whose command buffer
  // errors) invalidates instead, so a warm retry can never reuse pixels that
  // were never written by an abandoned render.
  CacheCommit commit{};
  mask_pool_.cursor = 0;
  auto abort_render = [&](const std::string& msg) {
    // Nothing this render encoded can be trusted to have reached its
    // destination buffer (the command buffer is dropped uncommitted, or it
    // errored), so every downstream cache is dropped rather than reused.
    invalidate_cache_state();
    err = msg;
    return false;
  };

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
  const uint32_t up_w = swapped_axes ? full_h : full_w;
  const uint32_t up_h = swapped_axes ? full_w : full_h;

  const float crop_w_frac = state.crop.enabled ? std::clamp(state.crop.cw - state.crop.cx, 0.01f, 1.0f) : 1.0f;
  const float crop_h_frac = state.crop.enabled ? std::clamp(state.crop.ch - state.crop.cy, 0.01f, 1.0f) : 1.0f;
  uint32_t cropped_w = std::max(1u, uint32_t(std::lround(double(up_w) * crop_w_frac)));
  uint32_t cropped_h = std::max(1u, uint32_t(std::lround(double(up_h) * crop_h_frac)));

  uint32_t work_w = cropped_w, work_h = cropped_h;
  if (viewport_w > 0 || viewport_h > 0) {
    double sx = (viewport_w > 0) ? (double(viewport_w) / double(cropped_w)) : 1e9;
    double sy = (viewport_h > 0) ? (double(viewport_h) / double(cropped_h)) : 1e9;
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

  // Compute DAG hash of ALL upstream spatial/sensor/geometry stages!
  uint64_t sh = 14695981039346656037ULL;
  sh = fnv_val(sh, raw_generation_);
  sh = fnv_val(sh, full_w); sh = fnv_val(sh, full_h); sh = fnv_val(sh, work_w); sh = fnv_val(sh, work_h);
  sh = fnv_val(sh, flip_mode); sh = fnv_val(sh, fcu_aa_mode); sh = fnv_val(sh, state.crop.enabled); sh = fnv_val(sh, state.crop.cx);
  sh = fnv_val(sh, state.crop.cy); sh = fnv_val(sh, state.crop.cw); sh = fnv_val(sh, state.crop.ch);
  sh = fnv_val(sh, state.temperature.enabled); sh = fnv_val(sh, state.temperature.override_wb);
  for (float v : state.temperature.mul) sh = fnv_val(sh, v);
  sh = fnv_val(sh, state.highlights.enabled); sh = fnv_val(sh, state.highlights.mode);
  sh = fnv_val(sh, state.highlights.blendL); sh = fnv_val(sh, state.highlights.blendC);
  sh = fnv_val(sh, state.highlights.strength); sh = fnv_val(sh, state.highlights.clip);
  sh = fnv_val(sh, state.rawprepare.enabled); sh = fnv_val(sh, state.rawprepare.override_levels);
  sh = fnv_val(sh, state.rawprepare.crop_left); sh = fnv_val(sh, state.rawprepare.crop_top);
  sh = fnv_val(sh, state.rawprepare.crop_right); sh = fnv_val(sh, state.rawprepare.crop_bottom);
  for (float v : state.rawprepare.black) sh = fnv_val(sh, v);
  sh = fnv_val(sh, state.rawprepare.white);
  sh = fnv_val(sh, state.hotpixels.enabled); sh = fnv_val(sh, state.hotpixels.strength); sh = fnv_val(sh, state.hotpixels.threshold);
  sh = fnv_val(sh, state.rawdenoise.enabled); sh = fnv_val(sh, state.rawdenoise.threshold);
  sh = fnv_val(sh, state.ane.raw_denoise.enabled); sh = fnv_val(sh, state.ane.raw_denoise.strength); sh = fnv_val(sh, state.ane.raw_denoise.blend);
  sh = fnv_val(sh, state.denoiseprofile.enabled); sh = fnv_val(sh, state.denoiseprofile.strength);
  sh = fnv_val(sh, state.cacorrect.enabled); sh = fnv_val(sh, state.cacorrectrgb.enabled);
  sh = fnv_val(sh, state.cacorrectrgb.guide_channel); sh = fnv_val(sh, state.cacorrectrgb.radius); sh = fnv_val(sh, state.cacorrectrgb.strength);
  sh = fnv_val(sh, state.ashift.enabled);
  sh = fnv_val(sh, state.ashift.rotation); sh = fnv_val(sh, state.ashift.lensshift_v); sh = fnv_val(sh, state.ashift.lensshift_h); sh = fnv_val(sh, state.ashift.shear);
  sh = fnv_val(sh, state.scalepixels.enabled); sh = fnv_val(sh, state.scalepixels.pixel_aspect_ratio);
  sh = fnv_val(sh, state.lens.enabled); sh = fnv_val(sh, state.lens.auto_lens); sh = fnv_val(sh, state.lens.k1); sh = fnv_val(sh, state.lens.k2);
  sh = fnv_val(sh, state.lens.tca_r); sh = fnv_val(sh, state.lens.tca_b); sh = fnv_val(sh, state.lens.vignette_corr); sh = fnv_val(sh, state.lens.lens_sharpness);
  sh = fnv_val(sh, state.hazeremoval.enabled); sh = fnv_val(sh, state.hazeremoval.strength); sh = fnv_val(sh, state.hazeremoval.distance);
  sh = fnv_val(sh, state.diffuse.enabled); sh = fnv_val(sh, state.diffuse.iterations); sh = fnv_val(sh, state.diffuse.radius);
  sh = fnv_val(sh, state.diffuse.sharpness); sh = fnv_val(sh, state.diffuse.speed); sh = fnv_val(sh, state.diffuse.anisotropy);
  // A mask edit alone must invalidate the cached spatial snapshot (the mask is
  // consumed inside the diffusion passes, not as a pointwise afterthought).
  sh = fnv_val(sh, hash_mask(state.diffuse.mask, work_w, work_h, flip_mode, state.crop));
  sh = fnv_val(sh, state.contrastntexture.enabled); sh = fnv_val(sh, state.contrastntexture.gain_coarse);
  sh = fnv_val(sh, state.contrastntexture.gain_medium); sh = fnv_val(sh, state.contrastntexture.gain_fine);
  // bilat fingerprint: mode, detail, midtone fulcrum, bilateral range/spatial
  // sigmas. A cached spatial snapshot must never be reused across two grades that
  // differ only in sigma_r/sigma_s.
  sh = fnv_val(sh, state.bilat.enabled); sh = fnv_val(sh, state.bilat.mode);
  sh = fnv_val(sh, state.bilat.detail); sh = fnv_val(sh, state.bilat.midtone);
  sh = fnv_val(sh, state.bilat.sigma_r); sh = fnv_val(sh, state.bilat.sigma_s);
  sh = fnv_val(sh, state.nlmeans.enabled); sh = fnv_val(sh, state.nlmeans.strength);
  sh = fnv_val(sh, state.blurs.enabled); sh = fnv_val(sh, state.blurs.type); sh = fnv_val(sh, state.blurs.radius); sh = fnv_val(sh, state.blurs.angle);
  sh = fnv_val(sh, state.sharpen.enabled); sh = fnv_val(sh, state.sharpen.radius); sh = fnv_val(sh, state.sharpen.amount); sh = fnv_val(sh, state.sharpen.threshold);
  sh = fnv_val(sh, state.highpass.enabled); sh = fnv_val(sh, state.highpass.contrast); sh = fnv_val(sh, state.highpass.sharpness);
  sh = fnv_val(sh, state.lowpass.enabled); sh = fnv_val(sh, state.lowpass.radius); sh = fnv_val(sh, state.lowpass.contrast); sh = fnv_val(sh, state.lowpass.brightness);
  sh = fnv_val(sh, state.soften.enabled); sh = fnv_val(sh, state.soften.amount);
  sh = fnv_val(sh, state.censorize.enabled); sh = fnv_val(sh, state.censorize.pixelate);
  sh = fnv_val(sh, hash_mask(state.censorize.mask, work_w, work_h, flip_mode, state.crop));

  // Check if we can take the ULTRA-FAST 1-DISPATCH FUSED FP32 PATH!
  const bool has_multi_exp = state.exposure_instances.size() > 1;
  const bool has_multi_cb = state.colorbalancergb_instances.size() > 1;
  const bool has_multi_te = state.toneequal_instances.size() > 1;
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
                          state.ane.rgb_denoise.enabled ||
                          state.ane.upscale.enabled || any_inst_ai_mask;
  const bool has_post_spatial = state.borders.enabled || state.enlargecanvas.enabled ||
                                state.lut3d.enabled || state.export_masks;
  const bool has_hdr_or_edr = state.colorout.hdr_gainmap || state.colorout.hdr_pq ||
                              state.colorout.edr_linear || state.colorout.clipping_zebras ||
                              drawable_tex != nil;
  const bool masked_pointwise_needs_reference_path =
      (state.toneequal.enabled && state.toneequal.mask.enabled) ||
      (state.channelmixerrgb.enabled && state.channelmixerrgb.mask.enabled) ||
      (state.colorequal.enabled && state.colorequal.mask.enabled);
  // PipeState::enable_fusion is the --no-fusion contract. It must not change
  // WHICH pipe is selected (that would silently swap in the general path, whose
  // stage order differs from the fused one); it only decides whether the
  // pointwise stages of the selected pipe are collapsed into one dispatch or
  // walked one stage per dispatch, in the exact same order. fused_ops_count is
  // only ever incremented when a stage really was fused.
  const bool fusion_allowed = state.enable_fusion;
  const bool single_pass_eligible = !has_multi_exp && !has_multi_cb && !has_multi_te &&
                                    !has_ai_ops && !has_post_spatial && !has_hdr_or_edr &&
                                    !masked_pointwise_needs_reference_path;

  // Mid-pipeline synchronisation points (Vision/CoreML AI masks, mask PNG
  // export) commit intermediate command buffers. A failure there means the
  // pixels handed to the following stage are garbage, so it is recorded and
  // turned into a full cache invalidation instead of being swallowed.
  bool sync_failed = false;
  std::string sync_err;

  // Serialize cross-process CoreML/E5RT work per render burst so N concurrent
  // processes finish sequentially without loading N copies of SAM 3.1 / BiRefNet
  // (~2.2 GB each) into Unified Memory simultaneously and thrashing GPU memory.
  const bool uses_coreml_ai = has_ai_ops || state.ane.raw_denoise.enabled;
  std::unique_ptr<CoreMlProcessLock> render_coreml_lock;
  if (uses_coreml_ai) {
    render_coreml_lock = std::make_unique<CoreMlProcessLock>();
  }

  @autoreleasepool {
    id<MTLCommandBuffer> cb = [queue_ commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

    id<MTLBuffer> cur = buf_ping_f4_;
    id<MTLBuffer> nxt = buf_pong_f4_;
    auto swap_io = [&]() { std::swap(cur, nxt); };

    const bool spatial_dirty = !spatial_cache_valid_ || (cached_spatial_hash_ != sh);

    if (spatial_dirty) {
      // Stage 0 + 1: Pre-Demosaic Bayer (hotpixels / rawdenoise / ai_raw_denoise) + Pure FP32 RCD
      if (!raw_.info.is_rgb_input) {
        float wb[3] = {
            state.temperature.override_wb ? state.temperature.mul[0] : raw_.info.wb_mul[0],
            state.temperature.override_wb ? state.temperature.mul[1] : raw_.info.wb_mul[1],
            state.temperature.override_wb ? state.temperature.mul[2] : raw_.info.wb_mul[2],
        };
        const bool raw_den = state.ane.raw_denoise.enabled;
        const float raw_den_str = state.ane.raw_denoise.enabled ? state.ane.raw_denoise.strength : 0.0f;
        const float raw_den_blend = state.ane.raw_denoise.enabled
            ? std::clamp(state.ane.raw_denoise.blend, 0.0f, 1.0f) : 0.0f;
        const bool demosaic_dirty = !demosaic_cache_valid_ ||
            cached_wb_[0] != wb[0] || cached_wb_[1] != wb[1] || cached_wb_[2] != wb[2] ||
            cached_hl_ != state.highlights.enabled || cached_raw_denoise_ != raw_den ||
            cached_raw_denoise_str_ != raw_den_str ||
            cached_raw_denoise_blend_ != raw_den_blend || state.hotpixels.enabled;

        if (demosaic_dirty) {
          ai_preview_valid_ = false;
          ai_preview_bgra_valid_ = false;
          id<MTLBuffer> cfa_source = raw_.raw_buffer;
          const size_t raw_bytes = size_t(raw_.info.raw_width) * raw_.info.raw_height * sizeof(uint16_t);
          if (state.hotpixels.enabled) {
            if (!buf_raw_denoised_ || buf_raw_denoised_.length < raw_bytes)
              buf_raw_denoised_ = [device_ newBufferWithLength:raw_bytes options:MTLResourceStorageModeShared];
            HotPixelsUniforms hpu{raw_.info.raw_width, raw_.info.raw_height, state.hotpixels.threshold, state.hotpixels.strength};
            [enc setBuffer:cfa_source offset:0 atIndex:0];
            [enc setBuffer:buf_raw_denoised_ offset:0 atIndex:1];
            [enc setBytes:&hpu length:sizeof(hpu) atIndex:2];
            dispatch_2d(enc, pso_hotpixels_u16_, raw_.info.raw_width, raw_.info.raw_height);
            cfa_source = buf_raw_denoised_;
            stats.dispatch_count += 1;
          }
          // v0.9.0 Pre-demosaic Neural RAW Denoise (Ansel CoreML ANE — unified Bayer + Fuji X-Trans!).
          // Zero Metal VST fallback; fails loudly with [MODEL_NOT_INSTALLED] when model is missing.
          if (state.ane.raw_denoise.enabled) {
            id<MTLBuffer> shared_in = raw_.raw_buffer;
            if (cfa_source != raw_.raw_buffer || shared_in.storageMode != MTLStorageModeShared) {
              shared_in = [device_ newBufferWithLength:raw_bytes options:MTLResourceStorageModeShared];
              [enc endEncoding];
              id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
              [bl copyFromBuffer:cfa_source sourceOffset:0 toBuffer:shared_in destinationOffset:0 size:raw_bytes];
              [bl endEncoding];
              [cb commit];
              [cb waitUntilCompleted];
              if (!sync_failed && cb.error) {
                sync_failed = true;
                sync_err = std::string("Metal command buffer error (ai_raw_denoise sync): ") +
                           cb.error.localizedDescription.UTF8String;
              }
              cb = [queue_ commandBuffer];
              enc = [cb computeCommandEncoder];
            }
            id<MTLBuffer> dst_raw =
                (cfa_source == buf_raw_denoised_ || !buf_raw_denoised_ ||
                 buf_raw_denoised_.length < raw_bytes ||
                 buf_raw_denoised_.storageMode != MTLStorageModeShared)
                    ? [device_ newBufferWithLength:raw_bytes options:MTLResourceStorageModeShared]
                    : buf_raw_denoised_;
            buf_raw_denoised_ = dst_raw;

            RawImageInfo eff_info = raw_.info;
            if (state.rawprepare.override_levels) {
              for (int i = 0; i < 4; ++i) eff_info.black[i] = state.rawprepare.black[i];
              eff_info.white = state.rawprepare.white;
            }
            std::string ansel_bk;
            double ansel_ms = 0.0;
            if (!neural_->run_ansel_raw_denoise_u16(
                    static_cast<const uint16_t*>(shared_in.contents),
                    static_cast<uint16_t*>(dst_raw.contents),
                    raw_.info.raw_width, raw_.info.raw_height, eff_info,
                    state.ane.raw_denoise, ansel_bk, ansel_ms, err)) {
              [enc endEncoding];
              return abort_render(err);
            }
            cfa_source = dst_raw;
            stats.used_ane = true;
            stats.ane_ms += ansel_ms;
            stats.ai_raw_denoise_ms += ansel_ms;
            stats.ai_raw_denoise_backend = ansel_bk;
            const float raw_iso = raw_.info.iso > 1.0f ? raw_.info.iso : 0.0f;
            stats.ai_raw_denoise_iso = raw_iso;
            const float iso_eff = raw_iso > 1.0f ? raw_iso : 1600.0f;
            const float eff_s = std::clamp(state.ane.raw_denoise.strength, 0.0f, 1.0f);
            stats.ai_raw_denoise_sigma_q =
                (eff_s <= 1e-6f) ? 0.0f : (0.0065f * std::sqrt(std::max(iso_eff, 160.0f) / 160.0f) * eff_s);
          }

          if (raw_.info.is_xtrans) {
            XTransPrepUniforms xtu{};
            xtu.raw_width = raw_.info.raw_width; xtu.raw_height = raw_.info.raw_height;
            xtu.crop_left = raw_.info.crop_left + rp_l; xtu.crop_top = raw_.info.crop_top + rp_t;
            xtu.out_width = full_w; xtu.out_height = full_h;
            xtu.hl_enabled = state.highlights.enabled ? 1u : 0u;
            const float* blk = state.rawprepare.override_levels ? state.rawprepare.black : raw_.info.black;
            xtu.black = simd_float4{blk[0], blk[1], blk[2], blk[3]};
            xtu.white = state.rawprepare.override_levels ? state.rawprepare.white : raw_.info.white;
            xtu.wb_mul = simd_float4{wb[0], wb[1], wb[2], 1.0f};
            xtu.hl_clip = state.highlights.clip;
            xtu.rcd_inv_scale = 1.0f / std::max(1.0f, std::max({wb[0], wb[1], wb[2]}));
            for (int y = 0; y < 6; ++y)
              for (int x = 0; x < 6; ++x)
                xtu.xtrans[y * 6 + x] = raw_.info.xtrans[y][x];
            [enc setComputePipelineState:pso_xtrans_f4_];
            [enc setBuffer:cfa_source offset:0 atIndex:0];
            [enc setBuffer:buf_demosaic_f4_ offset:0 atIndex:1];
            [enc setBytes:&xtu length:sizeof(xtu) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake((full_w + 15) / 16, (full_h + 15) / 16, 1)
                threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
          } else {
            RawPrepFP32Uniforms rpu{};
            rpu.raw_width = raw_.info.raw_width; rpu.raw_height = raw_.info.raw_height;
            rpu.crop_left = raw_.info.crop_left + rp_l; rpu.crop_top = raw_.info.crop_top + rp_t;
            rpu.out_width = full_w; rpu.out_height = full_h; rpu.cfa_pattern = uint32_t(raw_.info.cfa);
            rpu.hl_enabled = state.highlights.enabled ? 1u : 0u;
            const float* blk = state.rawprepare.override_levels ? state.rawprepare.black : raw_.info.black;
            rpu.black = simd_float4{blk[0], blk[1], blk[2], blk[3]};
            rpu.white = state.rawprepare.override_levels ? state.rawprepare.white : raw_.info.white;
            rpu.wb_mul = simd_float4{wb[0], wb[1], wb[2], 1.0f};
            rpu.hl_clip = state.highlights.clip;
            rpu.rcd_inv_scale = 1.0f / std::max(1.0f, std::max({wb[0], wb[1], wb[2]}));
            [enc setComputePipelineState:pso_rcd_f4_];
            [enc setBuffer:cfa_source offset:0 atIndex:0];
            [enc setBuffer:buf_demosaic_f4_ offset:0 atIndex:1];
            [enc setBytes:&rpu length:sizeof(rpu) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake((full_w + 15) / 16, (full_h + 7) / 8, 1)
                threadsPerThreadgroup:MTLSizeMake(16, 8, 1)];
          }
          stats.dispatch_count += 1; stats.spatial_passes += 1;
          commit.demosaic = true;
          commit.wb[0] = wb[0]; commit.wb[1] = wb[1]; commit.wb[2] = wb[2];
          commit.hl = state.highlights.enabled;
          commit.raw_denoise = raw_den; commit.raw_denoise_str = raw_den_str;
          commit.raw_denoise_blend = raw_den_blend;
        }
      }

      // Stage 2: EXIF Flip + Crop + Scale
      {
        FlipCropUniforms fcu{};
        fcu.src_w = full_w; fcu.src_h = full_h; fcu.dst_w = work_w; fcu.dst_h = work_h; fcu.flip_mode = flip_mode;
        fcu.aa_mode = fcu_aa_mode;
        fcu.cx = state.crop.enabled ? state.crop.cx : 0.0f; fcu.cy = state.crop.enabled ? state.crop.cy : 0.0f;
        fcu.cw = state.crop.enabled ? state.crop.cw : 1.0f; fcu.ch = state.crop.enabled ? state.crop.ch : 1.0f;
        id<MTLBuffer> src_full = raw_.info.is_rgb_input ? raw_.raw_buffer : buf_demosaic_f4_;
        [enc setBuffer:src_full offset:0 atIndex:0];
        [enc setBuffer:cur offset:0 atIndex:1];
        [enc setBytes:&fcu length:sizeof(fcu) atIndex:2];
        dispatch_2d(enc, pso_flip_crop_f4_, work_w, work_h);
        stats.dispatch_count += 1;
      }

      // Stage 2.5: Geometry & Lens (ashift homography + native Brown-Conrady / --auto-lens + Lens Sharpness Opt)
      const bool run_lens = state.lens.enabled || state.lens.auto_lens;
      if (state.ashift.enabled || run_lens || state.scalepixels.enabled) {
        AShiftLensUniforms alu{};   // filled by the ONE shared Stage 2.5 helper
        bool stage25_need_geo = false, stage25_identity_geo = false;
        build_ashift_lens_uniforms(state, raw_, work_w, work_h, alu,
                                     stage25_need_geo, stage25_identity_geo);
        if (stage25_need_geo) {
          [enc setBuffer:cur offset:0 atIndex:0];
          [enc setBuffer:nxt offset:0 atIndex:1];
          [enc setBytes:&alu length:sizeof(alu) atIndex:2];
          dispatch_2d(enc, pso_ashift_lens_f4_, work_w, work_h);
          swap_io();
          stats.dispatch_count += 1; stats.spatial_passes += 1;
        }
        if (alu.lens_sharpness > 1e-4f) {
          LensSharpUniforms lsu{work_w, work_h, std::clamp(alu.lens_sharpness, 0.0f, 1.5f), 0.0f};
          [enc setBuffer:cur offset:0 atIndex:0];
          [enc setBuffer:buf_orig_f4_ offset:0 atIndex:1];
          [enc setBytes:&lsu length:sizeof(lsu) atIndex:2];
          dispatch_2d(enc, pso_lens_blur_h_f4_, work_w, work_h);
          [enc setBuffer:cur offset:0 atIndex:0];
          [enc setBuffer:buf_orig_f4_ offset:0 atIndex:1];
          [enc setBuffer:nxt offset:0 atIndex:2];
          [enc setBytes:&lsu length:sizeof(lsu) atIndex:3];
          dispatch_2d(enc, pso_lens_sharp_v_f4_, work_w, work_h);
          swap_io();
          stats.dispatch_count += 2; stats.spatial_passes += 2;
        }
      }

      // Stage 3: Pre-ColorIn Denoise / CA / Haze / Spatial Filters
      if (state.denoiseprofile.enabled || state.nlmeans.enabled) {
        SpatialF32Uniforms du{};
        du.width = work_w; du.height = work_h;
        float str = state.denoiseprofile.enabled ? state.denoiseprofile.strength : (state.nlmeans.strength * 0.02f);
        du.f0 = 0.002f * std::max(str, 0.1f); du.f1 = 0.0025f * str; du.f2 = 0.0015f * str;
        [enc setBuffer:cur offset:0 atIndex:0];
        [enc setBuffer:nxt offset:0 atIndex:1];
        [enc setBytes:&du length:sizeof(du) atIndex:2];
        dispatch_2d(enc, pso_denoise_f4_, work_w, work_h);
        swap_io();
        stats.dispatch_count += 1; stats.spatial_passes += 1;
      }
      if (state.cacorrectrgb.enabled || state.cacorrect.enabled) {
        CaCorrectRgbUniforms cau{work_w, work_h, state.cacorrectrgb.enabled ? state.cacorrectrgb.radius : 4.0f,
                                 state.cacorrectrgb.enabled ? state.cacorrectrgb.strength : 0.75f};
        [enc setBuffer:cur offset:0 atIndex:0];
        [enc setBuffer:nxt offset:0 atIndex:1];
        [enc setBytes:&cau length:sizeof(cau) atIndex:2];
        dispatch_2d(enc, pso_cacorrect_rgb_f4_, work_w, work_h);
        swap_io();
        stats.dispatch_count += 1; stats.spatial_passes += 1;
      }
      if (state.hazeremoval.enabled) {
        HazeUniforms hu{work_w, work_h, state.hazeremoval.strength, state.hazeremoval.distance,
                        simd_float4{0.95f, 0.95f, 0.98f, 1.0f}};
        [enc setBuffer:cur offset:0 atIndex:0];
        [enc setBuffer:nxt offset:0 atIndex:1];
        [enc setBytes:&hu length:sizeof(hu) atIndex:2];
        dispatch_2d(enc, pso_hazeremoval_f4_, work_w, work_h);
        swap_io();
        stats.dispatch_count += 1; stats.spatial_passes += 1;
      }
      if (state.diffuse.enabled) {
        int passes = std::max(1, (state.diffuse.iterations + 1) / 2);
        // `diffuse` advertises mask:true, so the blendop v14 mask must gate the
        // diffusion itself. The kernel blends every pass with the untouched input
        // (`mix(src, diffused, mask)`), which keeps the outside bit-exact instead
        // of a second full-frame pass.
        const ModuleMask& dm = state.diffuse.mask;
        const bool d_uses_ai = dm.ai.enabled;
        const bool d_has_non_ai = dm.enabled &&
            ((dm.has_blend && (dm.blend.mask_mode & 0x0Eu)) || !dm.shapes.empty() ||
             dm.parametric.enabled);
        const bool d_needs_mask = d_uses_ai || d_has_non_ai;
        if (d_needs_mask) {
          if (d_uses_ai) {
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if (!sync_failed && cb.error) {
              sync_failed = true;
              sync_err = std::string("Metal command buffer error (diffuse AI mask sync): ") +
                         cb.error.localizedDescription.UTF8String;
            }
            cb = [queue_ commandBuffer];
            enc = [cb computeCommandEncoder];
            const float d_op = dm.has_blend ? std::clamp(dm.blend.opacity / 100.0f, 0.0f, 1.0f)
                                           : dm.opacity;
            AShiftLensUniforms d_geo{}; bool d_need = false, d_ident = false;
            build_ashift_lens_uniforms(state, raw_, work_w, work_h, d_geo, d_need, d_ident);
            if (!compute_ai_mask_into_buf(cur, dm.ai, d_has_non_ai ? 1.0f : d_op,
                                          d_has_non_ai ? false : dm.invert,
                                          work_w, work_h, stats, err,
                                          ai_preview_sensor_frame(), full_w, full_h, full_w, full_h,
                                          flip_mode, state.crop,
                                          &d_geo, d_need && !d_ident)) {
              [enc endEncoding];
              return abort_render(err);
            }
            if (d_has_non_ai) {
              ModuleMask drawn_only = dm;
              drawn_only.invert = false;
              drawn_only.opacity = 1.0f;
              if (drawn_only.has_blend) {
                drawn_only.blend.opacity = 100.0f;
                drawn_only.blend.mask_combine &= ~1u;
              }
              encode_mask_f4(enc, cur, buf_mask_drawn_f32_, drawn_only, work_w, work_h, flip_mode, state.crop,
                             stats.dispatch_count, stats.mask_passes);
              CombineAiDrawnMaskUniforms cmu{};
              cmu.width = work_w;
              cmu.height = work_h;
              const bool inclusive = dm.has_blend && ((dm.blend.mask_combine & 2u) != 0u);
              cmu.combine_op = inclusive ? 0u : 1u;
              if (!dm.shapes.empty()) {
                if (dm.shapes.front().state & 32u) cmu.combine_op = 2u;       // difference
                else if (dm.shapes.front().state & 64u) cmu.combine_op = 3u;  // exclusion
              }
              cmu.invert_out = (dm.invert || (dm.has_blend && (dm.blend.mask_combine & 1u))) ? 1u : 0u;
              cmu.opacity = d_op;
              [enc setBuffer:buf_mask_f32_ offset:0 atIndex:0];
              [enc setBuffer:buf_mask_drawn_f32_ offset:0 atIndex:1];
              [enc setBuffer:buf_mask_f32_ offset:0 atIndex:2];
              [enc setBytes:&cmu length:sizeof(cmu) atIndex:3];
              dispatch_2d(enc, pso_combine_ai_drawn_mask_, work_w, work_h);
              stats.dispatch_count += 1;
              stats.mask_passes += 1;
            }
          } else {
            encode_mask_f4(enc, cur, buf_mask_f32_, dm, work_w, work_h, flip_mode, state.crop,
                           stats.dispatch_count, stats.mask_passes);
          }
        }
        SpatialF32Uniforms du{work_w, work_h, d_needs_mask ? 1u : 0u, 0u,
                              state.diffuse.sharpness, state.diffuse.speed,
                              state.diffuse.anisotropy, 0.0f};
        for (int p = 0; p < passes; ++p) {
          [enc setBuffer:cur offset:0 atIndex:0];
          [enc setBuffer:nxt offset:0 atIndex:1];
          [enc setBytes:&du length:sizeof(du) atIndex:2];
          [enc setBuffer:buf_mask_f32_ offset:0 atIndex:3];
          dispatch_2d(enc, pso_diffuse_f4_, work_w, work_h);
          swap_io();
          stats.dispatch_count += 1; stats.spatial_passes += 1;
        }
      }
      // Multi-band local contrast / sharpen / highpass / lowpass / soften
      auto run_lc = [&](uint32_t mode, uint32_t rad, float f0, float f1, float f2, float f3) {
        LocalContrastUniforms lcu{work_w, work_h, mode, rad, f0, f1, f2, f3};
        [enc setBuffer:cur offset:0 atIndex:0];
        [enc setBuffer:nxt offset:0 atIndex:1];
        [enc setBytes:&lcu length:sizeof(lcu) atIndex:2];
        dispatch_2d(enc, pso_local_contrast_f4_, work_w, work_h);
        swap_io();
        stats.dispatch_count += 1; stats.spatial_passes += 1;
      };
      if (state.contrastntexture.enabled) run_lc(0, 4, state.contrastntexture.gain_coarse, state.contrastntexture.gain_medium, state.contrastntexture.gain_fine, 0.04f);
      // bilat: f0=detail, f1=midtone fulcrum, f2=sigma_r (range), f3=sigma_s (spatial).
      if (state.bilat.enabled)
        run_lc(1, uint32_t(std::clamp(state.bilat.mode, 1, 2)), state.bilat.detail,
               state.bilat.midtone, state.bilat.sigma_r, state.bilat.sigma_s);
      if (state.sharpen.enabled) run_lc(2, uint32_t(std::max(1.0f, state.sharpen.radius)), state.sharpen.amount, state.sharpen.threshold, 0, 0.08f);
      if (state.highpass.enabled) run_lc(3, 3, state.highpass.contrast * 0.02f, 0, 0, 0.08f);
      if (state.lowpass.enabled) run_lc(4, uint32_t(std::clamp(state.lowpass.radius * 0.4f, 1.0f, 6.0f)), state.lowpass.contrast, state.lowpass.brightness, 0, 0.25f);
      if (state.soften.enabled) run_lc(5, 4, state.soften.amount * 0.01f, 0, 0, 0.2f);
      if (state.blurs.enabled || state.censorize.enabled) {
        BlurCensorUniforms bcu{};
        bcu.width = work_w; bcu.height = work_h;
        if (state.censorize.enabled) {
          bcu.mode = 2u; bcu.pixelate = state.censorize.pixelate; bcu.opacity = 1.0f;
          const bool cm = state.censorize.mask.enabled && !state.censorize.mask.shapes.empty();
          if (cm) encode_mask_f4(enc, cur, buf_mask_f32_, state.censorize.mask, work_w, work_h, flip_mode, state.crop, stats.dispatch_count, stats.mask_passes);
          bcu.has_mask = cm ? 1u : 0u;
        } else {
          bcu.mode = (state.blurs.type == 1) ? 1u : 0u;
          bcu.radius = uint32_t(std::clamp(state.blurs.radius, 1, 12));
          bcu.angle_rad = state.blurs.angle * 3.14159265f / 180.0f;
          bcu.opacity = 1.0f;
        }
        [enc setBuffer:cur offset:0 atIndex:0];
        [enc setBuffer:nxt offset:0 atIndex:1];
        [enc setBuffer:(bcu.has_mask ? buf_mask_f32_ : buf_dummy_f32_) offset:0 atIndex:2];
        [enc setBytes:&bcu length:sizeof(bcu) atIndex:3];
        dispatch_2d(enc, pso_blurs_censor_f4_, work_w, work_h);
        swap_io();
        stats.dispatch_count += 1; stats.spatial_passes += 1;
      }

      // Snapshot post-spatial FP32 result into persistent buf_spatial_cache_f4_ (enables 1-dispatch 120 Hz scrubbing!)
      [enc endEncoding];
      id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
      [blit copyFromBuffer:cur sourceOffset:0 toBuffer:buf_spatial_cache_f4_ destinationOffset:0
                      size:size_t(work_w) * work_h * sizeof(float) * 4];
      [blit endEncoding];
      enc = [cb computeCommandEncoder];
      commit.spatial = true;
      commit.spatial_hash = sh;
    }

    // =========================================================================
    // POINTWISE STAGE PLAN: PRECOMPILED FUNCTION-CONSTANT FUSED FP32 PIPELINE
    // =========================================================================
    if (single_pass_eligible) {
      id<MTLBuffer> base_in = buf_spatial_cache_f4_;

      // 1/4-res Tone Equalizer guided map (dirty-tracked, includes pre-stage exposure.ev & black for exact fused==unfused parity!)
      if (state.toneequal.enabled) {
        const float eff_te_boost = state.toneequal.exposure_boost + (exp0.enabled ? exp0.ev : 0.0f);
        const float eff_te_black = exp0.enabled ? exp0.black : 0.0f;
        uint64_t teh = fnv_val(fnv_val(fnv_val(sh, state.toneequal.smoothing), eff_te_boost), eff_te_black);
        if (teh != cached_te_hash_) {
          SpatialF32Uniforms tu{work_w, work_h, te_map_w_, te_map_h_, eff_te_boost, eff_te_black, 0.0f, 0.0f};
          [enc setBuffer:base_in offset:0 atIndex:0];
          [enc setBuffer:buf_te_q4_a_ offset:0 atIndex:1];
          [enc setBytes:&tu length:sizeof(tu) atIndex:2];
          dispatch_2d(enc, pso_te_ext_f4_, te_map_w_, te_map_h_);

          ToneEqUniforms tbu{work_w, work_h, te_map_w_, te_map_h_, eff_te_boost, std::max(0.25f, state.toneequal.smoothing), 0.0f, 0.0f};
          [enc setBuffer:buf_te_q4_a_ offset:0 atIndex:0];
          [enc setBuffer:buf_te_q4_b_ offset:0 atIndex:1];
          [enc setBytes:&tbu length:sizeof(tbu) atIndex:2];
          dispatch_2d(enc, pso_te_q4_h_, te_map_w_, te_map_h_);

          [enc setBuffer:buf_te_q4_b_ offset:0 atIndex:0];
          [enc setTexture:tex_te_q4_ atIndex:0];
          [enc setBytes:&tbu length:sizeof(tbu) atIndex:1];
          dispatch_2d(enc, pso_te_q4_v_, te_map_w_, te_map_h_);
          stats.dispatch_count += 3;
          commit.te = true;
          commit.te_hash = teh;
        }
      }

      // Exposure & ColorBalanceRGB masks (dirty-tracked!)
      const bool exp_has_mask = exp0.enabled && exp0.mask.enabled &&
          ((exp0.mask.has_blend && (exp0.mask.blend.mask_mode & 0x0Eu)) || !exp0.mask.shapes.empty());
      if (exp_has_mask) {
        uint64_t mh = hash_mask(exp0.mask, work_w, work_h, flip_mode, state.crop) ^ (exp0.mask.blend.mask_mode & 4u ? sh : 0ULL);
        if (mh != cached_mask_exp_hash_) {
          encode_mask_f4(enc, base_in, buf_mask_exp_f32_, exp0.mask, work_w, work_h, flip_mode, state.crop, stats.dispatch_count, stats.mask_passes);
          commit.mask_exp = true;
          commit.mask_exp_hash = mh;
        }
      }
      const bool cb_has_mask = cb0.enabled && cb0.mask.enabled &&
          ((cb0.mask.has_blend && (cb0.mask.blend.mask_mode & 0x0Eu)) || !cb0.mask.shapes.empty());
      if (cb_has_mask) {
        uint64_t mh = hash_mask(cb0.mask, work_w, work_h, flip_mode, state.crop) ^ (cb0.mask.blend.mask_mode & 4u ? sh : 0ULL);
        if (mh != cached_mask_cb_hash_) {
          encode_mask_f4(enc, base_in, buf_mask_cb_f32_, cb0.mask, work_w, work_h, flip_mode, state.crop, stats.dispatch_count, stats.mask_passes);
          commit.mask_cb = true;
          commit.mask_cb_hash = mh;
        }
      }

      uint32_t out_mode_bit = (drawable_tex != nil) ? STAGE_COLOROUT_BLIT
                            : (pack_16bit ? STAGE_COLOROUT_PACK16 : STAGE_COLOROUT_PACK8);
      uint32_t sbits = 0, mbits = 0, fused_ops = 0;
      FusedPointwiseUniforms fu{};
      fill_fused_fp32_uniforms(state, work_w, work_h, !raw_.info.is_rgb_input,
                               exp_has_mask, cb_has_mask, pack_16bit, out_mode_bit, sbits, mbits, fu);

      id<MTLBuffer> target_out = custom_out_buf ? custom_out_buf : buf_out_pack_;
      if (custom_out_buf && drawable_tex == nil) {
        const size_t need = size_t(work_w) * work_h * (pack_16bit ? 8u : 4u);
        if (custom_out_buf.length < need) {
          [enc endEncoding];
          return abort_render("Custom output buffer too small for fused export: need " + std::to_string(need) +
                              " bytes, have " + std::to_string(custom_out_buf.length));
        }
      }

      if (fusion_allowed) {
        id<MTLComputePipelineState> pso = fuser_->get_fused_pipeline(sbits, mbits, fused_ops);
        if (!pso) {
          [enc endEncoding];
          return abort_render("FP32 ShaderGraphFuser pipeline compile failed");
        }
        [enc setBuffer:base_in offset:0 atIndex:0];
        [enc setBuffer:target_out offset:0 atIndex:1];
        [enc setBytes:&fu length:sizeof(fu) atIndex:2];
        [enc setBuffer:(exp_has_mask ? buf_mask_exp_f32_ : buf_dummy_f32_) offset:0 atIndex:3];
        [enc setBuffer:(cb_has_mask ? buf_mask_cb_f32_ : buf_dummy_f32_) offset:0 atIndex:4];
        [enc setBuffer:buf_audit_ offset:0 atIndex:5];
        [enc setBuffer:(dng_has_hsm_ ? buf_dng_hsm_f4_ : buf_dummy_f32_) offset:0 atIndex:6];
        [enc setBuffer:(dng_has_look_ ? buf_dng_look_f4_ : buf_dummy_f32_) offset:0 atIndex:7];
        [enc setBuffer:(dng_has_tc_ ? buf_dng_tc_f32_ : buf_dummy_f32_) offset:0 atIndex:8];
        [enc setTexture:tex_te_q4_ atIndex:0];
        if (drawable_tex != nil) {
          [enc setTexture:drawable_tex atIndex:1];
          dispatch_2d(enc, pso, uint32_t(drawable_tex.width), uint32_t(drawable_tex.height));
        } else {
          dispatch_2d(enc, pso, work_w, work_h);
        }
        stats.dispatch_count += 1;
        stats.fused_ops_count = fused_ops;
      } else {
        // `--no-fusion`: the SAME stage plan, one dispatch per stage, in exact
        // canonical order, zero cross-stage fusion (`fused_ops_count == 0`).
        const uint32_t pointwise_bits = sbits & ~out_mode_bit;
        id<MTLBuffer> step_src = base_in;
        id<MTLBuffer> step_dst = buf_ping_f4_;
        bool use_ping = true;
        for (uint32_t stage_bit : kPointwiseStageOrder) {
          if ((pointwise_bits & stage_bit) == 0u) continue;
          uint32_t stage_mask_bits = 0u;
          if (stage_bit == STAGE_EXPOSURE && (mbits & 1u)) stage_mask_bits = 1u;
          else if (stage_bit == STAGE_COLORBALANCERGB && (mbits & 2u)) stage_mask_bits = 2u;
          uint32_t stage_ops = 0;
          id<MTLComputePipelineState> pso = fuser_->get_fused_pipeline(stage_bit, stage_mask_bits, stage_ops);
          if (!pso) {
            [enc endEncoding];
            return abort_render("FP32 single-stage pipeline compile failed for unfused stage plan");
          }
          [enc setBuffer:step_src offset:0 atIndex:0];
          [enc setBuffer:step_dst offset:0 atIndex:1];
          [enc setBytes:&fu length:sizeof(fu) atIndex:2];
          [enc setBuffer:((stage_mask_bits & 1u) ? buf_mask_exp_f32_ : buf_dummy_f32_) offset:0 atIndex:3];
          [enc setBuffer:((stage_mask_bits & 2u) ? buf_mask_cb_f32_ : buf_dummy_f32_) offset:0 atIndex:4];
          [enc setBuffer:buf_audit_ offset:0 atIndex:5];
          [enc setBuffer:(dng_has_hsm_ ? buf_dng_hsm_f4_ : buf_dummy_f32_) offset:0 atIndex:6];
          [enc setBuffer:(dng_has_look_ ? buf_dng_look_f4_ : buf_dummy_f32_) offset:0 atIndex:7];
          [enc setBuffer:(dng_has_tc_ ? buf_dng_tc_f32_ : buf_dummy_f32_) offset:0 atIndex:8];
          [enc setTexture:tex_te_q4_ atIndex:0];
          dispatch_2d(enc, pso, work_w, work_h);
          stats.dispatch_count += 1;
          step_src = step_dst;
          step_dst = use_ping ? buf_pong_f4_ : buf_ping_f4_;
          use_ping = !use_ping;
        }
        if (out_mode_bit != 0u) {
          uint32_t out_ops = 0;
          id<MTLComputePipelineState> pso = fuser_->get_fused_pipeline(out_mode_bit, 0u, out_ops);
          if (!pso) {
            [enc endEncoding];
            return abort_render("FP32 colorout pipeline compile failed for unfused stage plan");
          }
          [enc setBuffer:step_src offset:0 atIndex:0];
          [enc setBuffer:target_out offset:0 atIndex:1];
          [enc setBytes:&fu length:sizeof(fu) atIndex:2];
          [enc setBuffer:buf_dummy_f32_ offset:0 atIndex:3];
          [enc setBuffer:buf_dummy_f32_ offset:0 atIndex:4];
          [enc setBuffer:buf_audit_ offset:0 atIndex:5];
          [enc setBuffer:buf_dummy_f32_ offset:0 atIndex:6];
          [enc setBuffer:buf_dummy_f32_ offset:0 atIndex:7];
          [enc setBuffer:buf_dummy_f32_ offset:0 atIndex:8];
          [enc setTexture:tex_te_q4_ atIndex:0];
          if (drawable_tex != nil) {
            [enc setTexture:drawable_tex atIndex:1];
            dispatch_2d(enc, pso, uint32_t(drawable_tex.width), uint32_t(drawable_tex.height));
          } else {
            dispatch_2d(enc, pso, work_w, work_h);
          }
          stats.dispatch_count += 1;
        }
      }
      [enc endEncoding];
    } else {
      // =======================================================================
      // GENERAL MULTI-INSTANCE / AI / LUT3D / POST-TONE FP32 PATH
      // Reads buf_spatial_cache_f4_ directly without a blit copy, and fuses
      // contiguous pointwise segments around spatial/multi-instance/AI barriers!
      // =======================================================================
      cur = buf_spatial_cache_f4_;
      nxt = buf_ping_f4_;
      auto advance_io = [&]() {
        cur = nxt;
        nxt = (cur == buf_ping_f4_) ? buf_pong_f4_ : buf_ping_f4_;
      };
      uint64_t content_hash = sh;

      uint32_t seg_sbits = 0u;
      uint32_t seg_mbits = 0u;
      FusedPointwiseUniforms seg_u{};
      seg_u.width = work_w;
      seg_u.height = work_h;
      id<MTLBuffer> seg_exp_mask = buf_dummy_f32_;
      id<MTLBuffer> seg_cb_mask = buf_dummy_f32_;

      auto reset_segment = [&]() {
        seg_sbits = 0u;
        seg_mbits = 0u;
        seg_u = FusedPointwiseUniforms{};
        seg_u.width = work_w;
        seg_u.height = work_h;
        seg_exp_mask = buf_dummy_f32_;
        seg_cb_mask = buf_dummy_f32_;
      };

      auto flush_segment = [&](uint32_t out_mode_bit = 0u, id<MTLBuffer> custom_pack_out = nil) -> bool {
        if (seg_sbits == 0u && out_mode_bit == 0u) return true;
        if (out_mode_bit != 0u) {
          seg_sbits |= out_mode_bit;
          fill_colorout_stage(state, out_mode_bit, seg_u);
        }
        seg_u.flags = seg_sbits;
        seg_u.mask_flags = seg_mbits;
        id<MTLBuffer> dst_buf = (out_mode_bit != 0u && custom_pack_out != nil) ? custom_pack_out : nxt;

        if (fusion_allowed) {
          uint32_t fops = 0u;
          id<MTLComputePipelineState> pso = fuser_->get_fused_pipeline(seg_sbits, seg_mbits, fops);
          if (!pso) {
            err = "FP32 ShaderGraphFuser segment pipeline compile failed";
            return false;
          }
          [enc setBuffer:cur offset:0 atIndex:0];
          [enc setBuffer:dst_buf offset:0 atIndex:1];
          [enc setBytes:&seg_u length:sizeof(seg_u) atIndex:2];
          [enc setBuffer:((seg_mbits & 1u) ? seg_exp_mask : buf_dummy_f32_) offset:0 atIndex:3];
          [enc setBuffer:((seg_mbits & 2u) ? seg_cb_mask : buf_dummy_f32_) offset:0 atIndex:4];
          [enc setBuffer:buf_audit_ offset:0 atIndex:5];
          [enc setBuffer:((dng_has_hsm_ && (seg_sbits & STAGE_COLORIN)) ? buf_dng_hsm_f4_ : buf_dummy_f32_) offset:0 atIndex:6];
          [enc setBuffer:((dng_has_look_ && (seg_sbits & STAGE_COLORIN)) ? buf_dng_look_f4_ : buf_dummy_f32_) offset:0 atIndex:7];
          [enc setBuffer:((dng_has_tc_ && (seg_sbits & STAGE_COLORIN)) ? buf_dng_tc_f32_ : buf_dummy_f32_) offset:0 atIndex:8];
          [enc setTexture:tex_te_q4_ atIndex:0];
          dispatch_2d(enc, pso, work_w, work_h);
          stats.dispatch_count += 1;
          stats.fused_ops_count += fops;
          if (out_mode_bit == 0u) advance_io();
        } else {
          const uint32_t pw_bits = seg_sbits & ~out_mode_bit;
          for (uint32_t stage_bit : kPointwiseStageOrder) {
            if ((pw_bits & stage_bit) == 0u) continue;
            uint32_t smb = 0u;
            if (stage_bit == STAGE_EXPOSURE && (seg_mbits & 1u)) smb = 1u;
            else if (stage_bit == STAGE_COLORBALANCERGB && (seg_mbits & 2u)) smb = 2u;
            uint32_t unused_ops = 0u;
            id<MTLComputePipelineState> pso = fuser_->get_fused_pipeline(stage_bit, smb, unused_ops);
            if (!pso) {
              err = "FP32 single-stage pipeline compile failed for unfused general segment";
              return false;
            }
            [enc setBuffer:cur offset:0 atIndex:0];
            [enc setBuffer:nxt offset:0 atIndex:1];
            [enc setBytes:&seg_u length:sizeof(seg_u) atIndex:2];
            [enc setBuffer:((smb & 1u) ? seg_exp_mask : buf_dummy_f32_) offset:0 atIndex:3];
            [enc setBuffer:((smb & 2u) ? seg_cb_mask : buf_dummy_f32_) offset:0 atIndex:4];
            [enc setBuffer:buf_audit_ offset:0 atIndex:5];
            [enc setBuffer:((dng_has_hsm_ && stage_bit == STAGE_COLORIN) ? buf_dng_hsm_f4_ : buf_dummy_f32_) offset:0 atIndex:6];
            [enc setBuffer:((dng_has_look_ && stage_bit == STAGE_COLORIN) ? buf_dng_look_f4_ : buf_dummy_f32_) offset:0 atIndex:7];
            [enc setBuffer:((dng_has_tc_ && stage_bit == STAGE_COLORIN) ? buf_dng_tc_f32_ : buf_dummy_f32_) offset:0 atIndex:8];
            [enc setTexture:tex_te_q4_ atIndex:0];
            dispatch_2d(enc, pso, work_w, work_h);
            advance_io();
            stats.dispatch_count += 1;
          }
          if (out_mode_bit != 0u) {
            uint32_t unused_ops = 0u;
            id<MTLComputePipelineState> pso = fuser_->get_fused_pipeline(out_mode_bit, 0u, unused_ops);
            if (!pso) {
              err = "FP32 colorout pipeline compile failed for unfused general segment";
              return false;
            }
            [enc setBuffer:cur offset:0 atIndex:0];
            [enc setBuffer:dst_buf offset:0 atIndex:1];
            [enc setBytes:&seg_u length:sizeof(seg_u) atIndex:2];
            [enc setBuffer:buf_dummy_f32_ offset:0 atIndex:3];
            [enc setBuffer:buf_dummy_f32_ offset:0 atIndex:4];
            [enc setBuffer:buf_audit_ offset:0 atIndex:5];
            [enc setBuffer:buf_dummy_f32_ offset:0 atIndex:6];
            [enc setBuffer:buf_dummy_f32_ offset:0 atIndex:7];
            [enc setBuffer:buf_dummy_f32_ offset:0 atIndex:8];
            [enc setTexture:tex_te_q4_ atIndex:0];
            dispatch_2d(enc, pso, work_w, work_h);
            stats.dispatch_count += 1;
          }
        }
        reset_segment();
        return true;
      };

      auto flush_for_sync = [&]() {
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (!sync_failed && cb.error) {
          sync_failed = true;
          sync_err = std::string("Metal command buffer error (pipeline sync): ") +
                     cb.error.localizedDescription.UTF8String;
        }
        cb = [queue_ commandBuffer];
        enc = [cb computeCommandEncoder];
      };
      auto maybe_export_mask = [&](const std::string& op_name, int32_t inst, id<MTLBuffer> mbuf) {
        if (!state.export_masks || state.export_masks_prefix.empty()) return;
        flush_for_sync();
        std::string mpath = state.export_masks_prefix + "_" + op_name + "_" + std::to_string(inst) + "_mask.png";
        std::string merr;
        export_mask_png16(mpath, static_cast<const float*>(mbuf.contents), work_w, work_h, merr);
      };

      // ColorIn (RAW -> linear Rec2020 + DNG 1.4 Profile Tables & Flare Toe)
      if (!raw_.info.is_rgb_input) {
        seg_sbits |= STAGE_COLORIN;
        fill_colorin_stage(seg_u);
        content_hash = fnv_val(content_hash, STAGE_COLORIN);
        content_hash = fnv_mix(content_hash, cam_to_rec2020_active_, sizeof(cam_to_rec2020_active_));
        content_hash = fnv_val(content_hash, dng_has_hsm_);
        content_hash = fnv_val(content_hash, cached_dng_hsm_weight_);
        content_hash = fnv_val(content_hash, dng_has_look_);
        content_hash = fnv_val(content_hash, dng_has_tc_);
      }

      // Standalone AI Mask (--ai-mask / --ane)
      if (state.ane.mask.enabled || (state.ane.enabled && state.ane.ai_subject_mask)) {
        if (!flush_segment()) {
          [enc endEncoding];
          return abort_render(err);
        }
        AiMaskSpec top_spec = state.ane.mask;
        if (!top_spec.enabled) { top_spec.enabled = true; top_spec.mode = "subject"; }
        flush_for_sync();
        id<MTLBuffer> sensor_frame = ai_preview_sensor_frame();
        AShiftLensUniforms s_geo{}; bool s_need = false, s_ident = false;
        build_ashift_lens_uniforms(state, raw_, work_w, work_h, s_geo, s_need, s_ident);
        if (!compute_ai_mask_into_buf(cur, top_spec, state.ane.ai_mask_strength, false, work_w, work_h,
                                      stats, err, sensor_frame,
                                      full_w, full_h, full_w, full_h, flip_mode, state.crop,
                                      &s_geo, s_need && !s_ident)) {
          [enc endEncoding];
          return abort_render(err);
        }
        if (state.ane.ai_subject_mask && std::fabs(state.ane.ai_mask_exposure_boost) > 1e-4f) {
          ExposureInstUniforms eu{work_w, work_h, 1u, 24u, 0.0f, std::exp2(state.ane.ai_mask_exposure_boost), state.ane.ai_mask_strength, 0.0f};
          [enc setBuffer:cur offset:0 atIndex:0]; [enc setBuffer:nxt offset:0 atIndex:1];
          [enc setBuffer:buf_mask_f32_ offset:0 atIndex:2]; [enc setBytes:&eu length:sizeof(eu) atIndex:3];
          dispatch_2d(enc, pso_exposure_f4_, work_w, work_h);
          advance_io(); stats.dispatch_count += 1;
          content_hash = fnv_val(content_hash, state.ane.ai_mask_exposure_boost);
          content_hash = fnv_val(content_hash, state.ane.ai_mask_strength);
        }
      }

      auto eval_module_mask_to = [&](const ModuleMask& m, const std::string& op_name, int32_t inst,
                                      id<MTLBuffer> dst_mask_buf, bool& out_needs_mask) -> bool {
        const bool uses_ai = m.ai.enabled;
        const bool has_non_ai = m.enabled &&
            ((m.has_blend && (m.blend.mask_mode & 0x0Eu)) || !m.shapes.empty() || m.parametric.enabled);
        out_needs_mask = uses_ai || has_non_ai;
        if (!out_needs_mask) return true;
        const float op = m.has_blend ? std::clamp(m.blend.opacity / 100.0f, 0.0f, 1.0f) : m.opacity;
        if (uses_ai) {
          flush_for_sync();
          AShiftLensUniforms m_geo{}; bool m_need = false, m_ident = false;
          build_ashift_lens_uniforms(state, raw_, work_w, work_h, m_geo, m_need, m_ident);
          if (!compute_ai_mask_into_buf(cur, m.ai, has_non_ai ? 1.0f : op,
                                        has_non_ai ? false : m.invert,
                                        work_w, work_h, stats, err,
                                        ai_preview_sensor_frame(), full_w, full_h, full_w, full_h,
                                        flip_mode, state.crop,
                                        &m_geo, m_need && !m_ident)) {
            return false;
          }
          if (has_non_ai) {
            ModuleMask drawn_only = m;
            drawn_only.invert = false;
            drawn_only.opacity = 1.0f;
            if (drawn_only.has_blend) {
              drawn_only.blend.opacity = 100.0f;
              drawn_only.blend.mask_combine &= ~1u;
            }
            encode_mask_f4(enc, cur, buf_mask_drawn_f32_, drawn_only, work_w, work_h, flip_mode, state.crop,
                           stats.dispatch_count, stats.mask_passes);
            CombineAiDrawnMaskUniforms cmu{};
            cmu.width = work_w;
            cmu.height = work_h;
            const bool inclusive = m.has_blend && ((m.blend.mask_combine & 2u) != 0u);
            cmu.combine_op = inclusive ? 0u : 1u;
            if (!m.shapes.empty()) {
              if (m.shapes.front().state & 32u) cmu.combine_op = 2u;       // difference
              else if (m.shapes.front().state & 64u) cmu.combine_op = 3u;  // exclusion
            }
            cmu.invert_out = (m.invert || (m.has_blend && (m.blend.mask_combine & 1u))) ? 1u : 0u;
            cmu.opacity = op;
            [enc setBuffer:buf_mask_f32_ offset:0 atIndex:0];
            [enc setBuffer:buf_mask_drawn_f32_ offset:0 atIndex:1];
            [enc setBuffer:dst_mask_buf offset:0 atIndex:2];
            [enc setBytes:&cmu length:sizeof(cmu) atIndex:3];
            dispatch_2d(enc, pso_combine_ai_drawn_mask_, work_w, work_h);
            stats.dispatch_count += 1;
            stats.mask_passes += 1;
          }
          maybe_export_mask(op_name, inst, has_non_ai ? dst_mask_buf : buf_mask_f32_);
        } else {
          encode_mask_f4(enc, cur, dst_mask_buf, m, work_w, work_h, flip_mode, state.crop,
                         stats.dispatch_count, stats.mask_passes);
          maybe_export_mask(op_name, inst, dst_mask_buf);
        }
        return true;
      };

      auto mask_needs_pixels = [](const ModuleMask& m) -> bool {
        return m.ai.enabled ||
               (m.has_blend && (m.blend.mask_mode & 4u) && (m.blend.blendif & 0x7FFFu)) ||
               m.parametric.enabled ||
               (m.blend.feathering_radius > 0.0f);
      };
      auto mask_has_active = [](const ModuleMask& m) -> bool {
        return m.ai.enabled ||
               (m.enabled && ((m.has_blend && (m.blend.mask_mode & 0x0Eu)) || !m.shapes.empty() || m.parametric.enabled));
      };

      // Multi-Instance Exposure (prefix fuses directly with ColorIn!)
      std::vector<ExposureParams> exp_list = state.exposure_instances;
      if (exp_list.empty() && state.exposure.enabled) exp_list.push_back(state.exposure);
      size_t exp_idx = 0;
      for (const auto& ep : exp_list) {
        if (!ep.enabled) continue;
        if ((seg_sbits & STAGE_EXPOSURE) != 0u) {
          if (!flush_segment()) { [enc endEncoding]; return abort_render(err); }
        }
        const bool m_active = mask_has_active(ep.mask);
        const bool m_pix = m_active && mask_needs_pixels(ep.mask);
        if (m_active && (m_pix || state.export_masks)) {
          if (!flush_segment()) { [enc endEncoding]; return abort_render(err); }
        }
        bool needs_mask = false;
        id<MTLBuffer> exp_mbuf = buf_mask_f32_;
        if (m_active) {
          const bool cache_exp = (exp_idx == 0 && !ep.mask.ai.enabled && !state.export_masks);
          if (cache_exp) {
            exp_mbuf = buf_mask_exp_f32_;
            uint64_t mh = hash_mask(ep.mask, work_w, work_h, flip_mode, state.crop) ^ (m_pix ? content_hash : 0ULL);
            if (mh == 0ULL) mh = 1ULL;
            if (mh != cached_mask_exp_hash_) {
              if (!eval_module_mask_to(ep.mask, "exposure", ep.multi_priority, buf_mask_exp_f32_, needs_mask)) {
                [enc endEncoding];
                return abort_render(err);
              }
              commit.mask_exp = true;
              commit.mask_exp_hash = mh;
            } else {
              needs_mask = true;
            }
          } else {
            if (!eval_module_mask_to(ep.mask, "exposure", ep.multi_priority, buf_mask_f32_, needs_mask)) {
              [enc endEncoding];
              return abort_render(err);
            }
          }
        }
        seg_sbits |= STAGE_EXPOSURE;
        fill_exposure_stage(ep, needs_mask, seg_u);
        seg_mbits = seg_u.mask_flags;
        if (needs_mask) seg_exp_mask = exp_mbuf;
        content_hash = fnv_val(content_hash, ep.black);
        content_hash = fnv_val(content_hash, ep.ev);
        content_hash = fnv_val(content_hash, ep.mask.has_blend ? ep.mask.blend.blend_mode : 24u);
        content_hash = fnv_val(content_hash, ep.mask.has_blend ? ep.mask.blend.opacity : 100.0f);
        if (needs_mask) content_hash = fnv_val(content_hash, hash_mask(ep.mask, work_w, work_h, flip_mode, state.crop));
        ++exp_idx;
      }

      // ToneEqualizer — dirty-tracked 1/4-res guide map + fused apply when unmasked!
      std::vector<ToneEqualParams> te_list = state.toneequal_instances;
      if (te_list.empty() && state.toneequal.enabled) te_list.push_back(state.toneequal);
      size_t enabled_te_count = 0;
      for (const auto& te : te_list) if (te.enabled) ++enabled_te_count;
      for (const auto& te : te_list) {
        if (!te.enabled) continue;
        // Guide extract reads post-ColorIn/Exposure pixels from `cur`.
        if (!flush_segment()) { [enc endEncoding]; return abort_render(err); }
        bool run_te_map = true;
        if (enabled_te_count == 1) {
          uint64_t teh = fnv_val(fnv_val(fnv_val(content_hash, te.smoothing), te.exposure_boost), te.multi_priority);
          if (teh == 0ULL) teh = 1ULL;
          if (teh == cached_te_hash_) {
            run_te_map = false;
          } else {
            commit.te = true;
            commit.te_hash = teh;
          }
        } else {
          commit.te = true;
          commit.te_hash = 0;
        }
        if (run_te_map) {
          SpatialF32Uniforms tu{work_w, work_h, te_map_w_, te_map_h_, te.exposure_boost, 0.0f, 0.0f, 0.0f};
          [enc setBuffer:cur offset:0 atIndex:0]; [enc setBuffer:buf_te_q4_a_ offset:0 atIndex:1]; [enc setBytes:&tu length:sizeof(tu) atIndex:2];
          dispatch_2d(enc, pso_te_ext_f4_, te_map_w_, te_map_h_);
          ToneEqUniforms tbu{work_w, work_h, te_map_w_, te_map_h_, te.exposure_boost, std::max(0.25f, te.smoothing), 0.0f, 0.0f};
          [enc setBuffer:buf_te_q4_a_ offset:0 atIndex:0]; [enc setBuffer:buf_te_q4_b_ offset:0 atIndex:1]; [enc setBytes:&tbu length:sizeof(tbu) atIndex:2];
          dispatch_2d(enc, pso_te_q4_h_, te_map_w_, te_map_h_);
          [enc setBuffer:buf_te_q4_b_ offset:0 atIndex:0]; [enc setTexture:tex_te_q4_ atIndex:0]; [enc setBytes:&tbu length:sizeof(tbu) atIndex:1];
          dispatch_2d(enc, pso_te_q4_v_, te_map_w_, te_map_h_);
          stats.dispatch_count += 3; stats.spatial_passes += 1;
        }
        const bool te_m_active = mask_has_active(te.mask);
        const bool te_has_blend_op = te.mask.has_blend && (te.mask.blend.opacity < 99.99f);
        if (te_m_active || te_has_blend_op) {
          bool te_needs_mask = false;
          if (!eval_module_mask_to(te.mask, "toneequal", te.multi_priority, buf_mask_f32_, te_needs_mask)) {
            [enc endEncoding];
            return abort_render(err);
          }
          ToneEqApplyF32Uniforms tau{};
          tau.width = work_w; tau.height = work_h; tau.exposure_boost = te.exposure_boost;
          tau.has_mask = te_needs_mask ? 1u : 0u;
          tau.opacity = te.mask.has_blend ? std::clamp(te.mask.blend.opacity / 100.0f, 0.0f, 1.0f) : 1.0f;
          for (int i = 0; i < 9; ++i) tau.ev[i] = te.ev[i];
          [enc setBuffer:cur offset:0 atIndex:0]; [enc setBuffer:nxt offset:0 atIndex:1];
          [enc setTexture:tex_te_q4_ atIndex:0]; [enc setBytes:&tau length:sizeof(tau) atIndex:2];
          [enc setBuffer:(te_needs_mask ? buf_mask_f32_ : buf_dummy_f32_) offset:0 atIndex:3];
          dispatch_2d(enc, pso_te_apply_f4_, work_w, work_h);
          advance_io(); stats.dispatch_count += 1;
        } else {
          seg_sbits |= STAGE_TONEEQUAL;
          fill_toneequal_stage(te, seg_u);
        }
        if (!run_te_map) stats.spatial_passes += 1;
        content_hash = fnv_val(content_hash, te.smoothing);
        content_hash = fnv_val(content_hash, te.exposure_boost);
        for (int i = 0; i < 9; ++i) content_hash = fnv_val(content_hash, te.ev[i]);
        if (te_m_active) content_hash = fnv_val(content_hash, hash_mask(te.mask, work_w, work_h, flip_mode, state.crop));
      }

      // ChannelMixerRGB
      if (state.channelmixerrgb.enabled) {
        const bool cm_active = mask_has_active(state.channelmixerrgb.mask);
        if (cm_active) {
          if (!flush_segment()) { [enc endEncoding]; return abort_render(err); }
          bool cm_needs_mask = false;
          if (!eval_module_mask_to(state.channelmixerrgb.mask, "channelmixerrgb", state.channelmixerrgb.multi_priority, buf_mask_f32_, cm_needs_mask)) {
            [enc endEncoding];
            return abort_render(err);
          }
          FusedPointwiseUniforms tmp_cm{};
          fill_channelmixer_stage(state.channelmixerrgb, tmp_cm);
          Mat3Uniforms mu{}; mu.width = work_w; mu.height = work_h;
          mu.clip_neg = state.channelmixerrgb.clip ? 1u : 0u;
          mu.has_mask = cm_needs_mask ? 1u : 0u;
          mu.row0 = tmp_cm.cm_r0; mu.row1 = tmp_cm.cm_r1; mu.row2 = tmp_cm.cm_r2;
          mu.opacity = tmp_cm.chmix_opacity;
          [enc setBuffer:cur offset:0 atIndex:0]; [enc setBuffer:nxt offset:0 atIndex:1];
          [enc setBuffer:(cm_needs_mask ? buf_mask_f32_ : buf_dummy_f32_) offset:0 atIndex:2]; [enc setBytes:&mu length:sizeof(mu) atIndex:3];
          dispatch_2d(enc, pso_chmix_f4_, work_w, work_h);
          advance_io(); stats.dispatch_count += 1;
        } else {
          seg_sbits |= STAGE_CHANNELMIXER;
          fill_channelmixer_stage(state.channelmixerrgb, seg_u);
        }
        content_hash = fnv_val(content_hash, state.channelmixerrgb.adaptation);
        content_hash = fnv_val(content_hash, state.channelmixerrgb.x);
        content_hash = fnv_val(content_hash, state.channelmixerrgb.y);
        content_hash = fnv_mix(content_hash, state.channelmixerrgb.matrix, sizeof(state.channelmixerrgb.matrix));
        content_hash = fnv_val(content_hash, state.channelmixerrgb.clip);
      }

      // LUT3D (.cube Hardware 3D Texture — flush pointwise barrier first!)
      if (state.lut3d.enabled && lut3d_cache_.tex != nil) {
        if (!flush_segment()) { [enc endEncoding]; return abort_render(err); }
        bool lm = false;
        if (!eval_module_mask_to(state.lut3d.mask, "lut3d", 0, buf_mask_f32_, lm)) {
          [enc endEncoding];
          return abort_render(err);
        }
        Lut3DUniforms lu{};
        lu.width = work_w; lu.height = work_h; lu.colorspace = uint32_t(state.lut3d.colorspace);
        lu.has_mask = lm ? 1u : 0u;
        lu.opacity = state.lut3d.mask.has_blend ? std::clamp(state.lut3d.mask.blend.opacity / 100.0f, 0.0f, 1.0f) : 1.0f;
        lu.dom_min = simd_float4{lut3d_cache_.dom_min[0], lut3d_cache_.dom_min[1], lut3d_cache_.dom_min[2], 0.0f};
        lu.dom_max = simd_float4{lut3d_cache_.dom_max[0], lut3d_cache_.dom_max[1], lut3d_cache_.dom_max[2], 0.0f};
        [enc setBuffer:cur offset:0 atIndex:0]; [enc setBuffer:nxt offset:0 atIndex:1];
        [enc setBuffer:(lm ? buf_mask_f32_ : buf_dummy_f32_) offset:0 atIndex:2];
        [enc setTexture:lut3d_cache_.tex atIndex:0];
        [enc setBytes:&lu length:sizeof(lu) atIndex:3];
        dispatch_2d(enc, pso_lut3d_f4_, work_w, work_h);
        advance_io(); stats.dispatch_count += 1;
        content_hash = fnv_val(content_hash, state.lut3d.colorspace);
        content_hash = fnv_mix(content_hash, state.lut3d.filepath.data(), state.lut3d.filepath.size());
      }

      // ColorEqual (fuses with ToneEqual + ColorBalanceRGB when unmasked!)
      if (state.colorequal.enabled) {
        const bool ce_active = mask_has_active(state.colorequal.mask);
        if (ce_active) {
          if (!flush_segment()) { [enc endEncoding]; return abort_render(err); }
          bool ce_needs_mask = false;
          if (!eval_module_mask_to(state.colorequal.mask, "colorequal", state.colorequal.multi_priority, buf_mask_f32_, ce_needs_mask)) {
            [enc endEncoding];
            return abort_render(err);
          }
          ColorEqualUniforms ceu{}; ceu.width = work_w; ceu.height = work_h;
          ceu.has_mask = ce_needs_mask ? 1u : 0u;
          ceu.opacity = state.colorequal.mask.has_blend ? std::clamp(state.colorequal.mask.blend.opacity / 100.0f, 0.0f, 1.0f) : 1.0f;
          ceu.threshold = state.colorequal.threshold; ceu.smoothing_hue = state.colorequal.smoothing_hue;
          ceu.hue_shift_rad = state.colorequal.hue_shift * 3.14159265f / 180.0f;
          for (int i = 0; i < 8; ++i) {
            ceu.sat[i] = state.colorequal.sat[i]; ceu.hue[i] = state.colorequal.hue[i] * 3.14159265f / 180.0f;
            ceu.bright[i] = state.colorequal.bright[i];
          }
          [enc setBuffer:cur offset:0 atIndex:0]; [enc setBuffer:nxt offset:0 atIndex:1];
          [enc setBuffer:(ce_needs_mask ? buf_mask_f32_ : buf_dummy_f32_) offset:0 atIndex:2]; [enc setBytes:&ceu length:sizeof(ceu) atIndex:3];
          dispatch_2d(enc, pso_colorequal_f4_, work_w, work_h);
          advance_io(); stats.dispatch_count += 1;
        } else {
          seg_sbits |= STAGE_COLOREQUAL;
          fill_colorequal_stage(state.colorequal, seg_u);
        }
        content_hash = fnv_val(content_hash, state.colorequal.threshold);
        content_hash = fnv_val(content_hash, state.colorequal.smoothing_hue);
        content_hash = fnv_val(content_hash, state.colorequal.hue_shift);
        content_hash = fnv_mix(content_hash, state.colorequal.sat, sizeof(state.colorequal.sat));
        content_hash = fnv_mix(content_hash, state.colorequal.hue, sizeof(state.colorequal.hue));
        content_hash = fnv_mix(content_hash, state.colorequal.bright, sizeof(state.colorequal.bright));
      }

      // Multi-Instance ColorBalanceRGB (every instance fuses with surrounding unmasked stages!)
      std::vector<ColorBalanceRGBParams> cb_list = state.colorbalancergb_instances;
      if (cb_list.empty() && state.colorbalancergb.enabled) cb_list.push_back(state.colorbalancergb);
      size_t cb_idx = 0;
      for (const auto& cb_p : cb_list) {
        if (!cb_p.enabled) continue;
        if ((seg_sbits & STAGE_COLORBALANCERGB) != 0u) {
          if (!flush_segment()) { [enc endEncoding]; return abort_render(err); }
        }
        const bool m_active = mask_has_active(cb_p.mask);
        const bool m_pix = m_active && mask_needs_pixels(cb_p.mask);
        if (m_active && (m_pix || state.export_masks)) {
          if (!flush_segment()) { [enc endEncoding]; return abort_render(err); }
        }
        bool needs_mask = false;
        id<MTLBuffer> cb_mbuf = buf_mask_f32_;
        if (m_active) {
          const bool cache_cb = (cb_idx == 0 && !cb_p.mask.ai.enabled && !state.export_masks);
          if (cache_cb) {
            cb_mbuf = buf_mask_cb_f32_;
            uint64_t mh = hash_mask(cb_p.mask, work_w, work_h, flip_mode, state.crop) ^ (m_pix ? content_hash : 0ULL);
            if (mh == 0ULL) mh = 1ULL;
            if (mh != cached_mask_cb_hash_) {
              if (!eval_module_mask_to(cb_p.mask, "colorbalancergb", cb_p.multi_priority, buf_mask_cb_f32_, needs_mask)) {
                [enc endEncoding];
                return abort_render(err);
              }
              commit.mask_cb = true;
              commit.mask_cb_hash = mh;
            } else {
              needs_mask = true;
            }
          } else {
            if ((seg_mbits & 1u) && seg_exp_mask == buf_mask_f32_) {
              if (!flush_segment()) { [enc endEncoding]; return abort_render(err); }
            }
            if (!eval_module_mask_to(cb_p.mask, "colorbalancergb", cb_p.multi_priority, buf_mask_f32_, needs_mask)) {
              [enc endEncoding];
              return abort_render(err);
            }
          }
        }
        seg_sbits |= STAGE_COLORBALANCERGB;
        fill_colorbalancergb_stage(cb_p, needs_mask, seg_u);
        seg_mbits = seg_u.mask_flags;
        if (needs_mask) seg_cb_mask = cb_mbuf;
        content_hash = fnv_val(content_hash, cb_p.contrast);
        content_hash = fnv_val(content_hash, cb_p.vibrance);
        content_hash = fnv_val(content_hash, cb_p.shadows_Y);
        content_hash = fnv_val(content_hash, cb_p.midtones_Y);
        content_hash = fnv_val(content_hash, cb_p.highlights_Y);
        content_hash = fnv_val(content_hash, cb_p.global_Y);
        if (needs_mask) content_hash = fnv_val(content_hash, hash_mask(cb_p.mask, work_w, work_h, flip_mode, state.crop));
        ++cb_idx;
      }

      // v0.7.0 Snapshot pure FP32 scene-linear Rec2020 BEFORE SDR tone-mapping for ISO 21496-1 Gain Map!
      if (state.colorout.hdr_gainmap) {
        if (!flush_segment()) { [enc endEncoding]; return abort_render(err); }
        const size_t hdr_bytes = size_t(work_w) * work_h * sizeof(float) * 4;
        if (!buf_hdr_linear_f4_ || alloc_hdr_linear_bytes_ < hdr_bytes) {
          buf_hdr_linear_f4_ = [device_ newBufferWithLength:hdr_bytes options:MTLResourceStorageModeShared];
          alloc_hdr_linear_bytes_ = hdr_bytes;
        }
        [enc endEncoding];
        id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
        [bl copyFromBuffer:cur sourceOffset:0 toBuffer:buf_hdr_linear_f4_ destinationOffset:0 size:hdr_bytes];
        [bl endEncoding];
        enc = [cb computeCommandEncoder];
      }

      // Modern Creative Pointwise Tail (fuses cleanly with trailing CBRGB + Grain/Dither!)
      const bool allow_tm = !(state.colorout.hdr_pq || state.colorout.edr_linear);
      seg_sbits |= fill_creative_tail_stages(state, allow_tm, seg_u);

      // v0.9.0 Neural Post-Demosaic RGB Denoise (CoreML SCUNet-color-real-psnr, CPU_AND_GPU).
      const float rgb_denoise_strength = state.ane.rgb_denoise.strength;
      if (state.ane.rgb_denoise.enabled &&
          std::clamp(rgb_denoise_strength, 0.0f, 1.0f) > 1e-6f) {
        if (!flush_segment()) { [enc endEncoding]; return abort_render(err); }
        const size_t f4_bytes = size_t(work_w) * work_h * sizeof(float) * 4;
        id<MTLBuffer> scunet_in = [device_ newBufferWithLength:f4_bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> scunet_out = [device_ newBufferWithLength:f4_bytes options:MTLResourceStorageModeShared];
        [enc endEncoding];
        id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
        [bl copyFromBuffer:cur sourceOffset:0 toBuffer:scunet_in destinationOffset:0 size:f4_bytes];
        [bl endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (!sync_failed && cb.error) {
          sync_failed = true;
          sync_err = std::string("Metal command buffer error (ai_denoise sync): ") +
                     cb.error.localizedDescription.UTF8String;
        }
        std::string sc_bk;
        double sc_ms = 0.0;
        const float sc_iso = (raw_.info.iso > 1.0f && !raw_.info.is_rgb_input) ? raw_.info.iso : 0.0f;
        if (!neural_->run_scunet_rgb_denoise_f4(
                static_cast<const float*>(scunet_in.contents),
                static_cast<float*>(scunet_out.contents),
                work_w, work_h, state.ane.rgb_denoise, sc_bk, sc_ms, err, "", sc_iso)) {
          return abort_render(err);
        }
        cb = [queue_ commandBuffer];
        id<MTLBlitCommandEncoder> bl2 = [cb blitCommandEncoder];
        [bl2 copyFromBuffer:scunet_out sourceOffset:0 toBuffer:nxt destinationOffset:0 size:f4_bytes];
        [bl2 endEncoding];
        enc = [cb computeCommandEncoder];
        advance_io();
        stats.used_ane = true;
        stats.ane_ms += sc_ms;
        stats.ai_rgb_denoise_ms += sc_ms;
        stats.ai_rgb_denoise_backend = sc_bk;
        stats.ai_rgb_denoise_iso = (raw_.info.iso > 1.0f && !raw_.info.is_rgb_input) ? raw_.info.iso : 0.0f;
      }

      // Film Grain & TPDF Dither (part of FusedPointwiseUniforms!)
      if (state.grain.enabled || state.dither.enabled) {
        seg_sbits |= STAGE_GRAIN_DITHER;
        fill_grain_dither_stage(state, pack_16bit, seg_u);
      }

      const bool has_borders = state.borders.enabled || state.enlargecanvas.enabled;
      const bool has_upscale = state.ane.upscale.enabled &&
                               (state.ane.upscale.scale == 2u || state.ane.upscale.scale == 4u) &&
                               drawable_tex == nil && custom_out_buf == nil;
      if (!has_borders && !has_upscale && !has_hdr_or_edr && drawable_tex == nil) {
        // Direct fused pack to output buffer (zero intermediate float4 round-trip!)
        id<MTLBuffer> target_out = custom_out_buf ? custom_out_buf : buf_out_pack_;
        if (custom_out_buf) {
          const size_t need = size_t(work_w) * work_h * (pack_16bit ? 8u : 4u);
          if (custom_out_buf.length < need) {
            [enc endEncoding];
            return abort_render("Custom output buffer too small for export: need " + std::to_string(need) +
                                " bytes, have " + std::to_string(custom_out_buf.length));
          }
        }
        const uint32_t out_mode_bit = pack_16bit ? STAGE_COLOROUT_PACK16 : STAGE_COLOROUT_PACK8;
        if (!flush_segment(out_mode_bit, target_out)) {
          [enc endEncoding];
          return abort_render(err);
        }
      } else {
        if (!flush_segment()) {
          [enc endEncoding];
          return abort_render(err);
        }
        uint32_t out_w = work_w, out_h = work_h;
        id<MTLBuffer> final_f4 = cur;

        // Borders & EnlargeCanvas
        if (has_borders) {
          uint32_t pl = 0, pr = 0, pt = 0, pb = 0;
          float fc[4] = {1, 1, 1, 1};
          if (state.borders.enabled) {
            uint32_t bpx = std::max(1u, uint32_t(std::lround(std::min(out_w, out_h) * std::clamp(state.borders.size, 0.005f, 0.4f))));
            pl = pr = pt = pb = bpx;
            fc[0] = state.borders.color[0]; fc[1] = state.borders.color[1]; fc[2] = state.borders.color[2];
          } else {
            pl = uint32_t(std::lround(out_w * std::max(0.0f, state.enlargecanvas.percent_left * 0.01f)));
            pr = uint32_t(std::lround(out_w * std::max(0.0f, state.enlargecanvas.percent_right * 0.01f)));
            pt = uint32_t(std::lround(out_h * std::max(0.0f, state.enlargecanvas.percent_top * 0.01f)));
            pb = uint32_t(std::lround(out_h * std::max(0.0f, state.enlargecanvas.percent_bottom * 0.01f)));
            fc[0] = state.enlargecanvas.color[0]; fc[1] = state.enlargecanvas.color[1]; fc[2] = state.enlargecanvas.color[2];
          }
          uint32_t nw = out_w + pl + pr, nh = out_h + pt + pb;
          id<MTLBuffer> bbuf = [device_ newBufferWithLength:size_t(nw) * nh * sizeof(float) * 4 options:MTLResourceStorageModePrivate];
          BordersUniforms bu{out_w, out_h, nw, nh, pl, pt, 0u, 0u, simd_float4{fc[0], fc[1], fc[2], 1.0f}};
          [enc setBuffer:final_f4 offset:0 atIndex:0]; [enc setBuffer:bbuf offset:0 atIndex:1]; [enc setBytes:&bu length:sizeof(bu) atIndex:2];
          dispatch_2d(enc, pso_borders_f4_, nw, nh);
          final_f4 = bbuf; out_w = nw; out_h = nh;
          cur_w_ = out_w; cur_h_ = out_h; stats.out_width = out_w; stats.out_height = out_h;
          size_t need = size_t(out_w) * out_h * sizeof(uint16_t) * 4;
          if (need > alloc_out_pack_bytes_ || !buf_out_pack_) {
            buf_out_pack_ = [device_ newBufferWithLength:need options:MTLResourceStorageModeShared];
            alloc_out_pack_bytes_ = need;
          }
          stats.dispatch_count += 1;
        }

        // v0.9.0 Print-Safe Neural Super-Resolution (CoreML RealPLKSR 2x / 4x, CPU_AND_GPU).
        if (has_upscale) {
          const uint32_t scale = state.ane.upscale.scale;
          uint32_t target_w = out_w * scale, target_h = out_h * scale;
          if (!state.borders.enabled && !state.enlargecanvas.enabled &&
              (viewport_w > 0u || viewport_h > 0u)) {
            const double sx = (viewport_w > 0u) ? (double(viewport_w) / double(cropped_w)) : 1e9;
            const double sy = (viewport_h > 0u) ? (double(viewport_h) / double(cropped_h)) : 1e9;
            double base_s = std::min(sx, sy);
            if (!state.upscale) base_s = std::min(base_s, 1.0);
            target_w = std::max(1u, uint32_t(std::lround(double(cropped_w) * base_s * double(scale))));
            target_h = std::max(1u, uint32_t(std::lround(double(cropped_h) * base_s * double(scale))));
          }
          const size_t in_bytes = size_t(out_w) * out_h * sizeof(float) * 4;
          const size_t out_bytes = size_t(target_w) * target_h * sizeof(float) * 4;
          id<MTLBuffer> sr_in = [device_ newBufferWithLength:in_bytes options:MTLResourceStorageModeShared];
          id<MTLBuffer> sr_out = [device_ newBufferWithLength:out_bytes options:MTLResourceStorageModeShared];
          [enc endEncoding];
          id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
          [bl copyFromBuffer:final_f4 sourceOffset:0 toBuffer:sr_in destinationOffset:0 size:in_bytes];
          [bl endEncoding];
          [cb commit];
          [cb waitUntilCompleted];
          if (!sync_failed && cb.error) {
            sync_failed = true;
            sync_err = std::string("Metal command buffer error (ai_upscale sync): ") +
                       cb.error.localizedDescription.UTF8String;
          }
          std::string up_backend;
          double up_ms = 0.0;
          if (!neural_->run_realplksr_upscale_f4(
                  static_cast<const float*>(sr_in.contents),
                  static_cast<float*>(sr_out.contents),
                  out_w, out_h, state.ane.upscale, up_backend, up_ms, err, "",
                  target_w, target_h)) {
            return abort_render(err);
          }
          cb = [queue_ commandBuffer];
          enc = [cb computeCommandEncoder];
          final_f4 = sr_out;
          out_w = target_w; out_h = target_h;
          cur_w_ = out_w; cur_h_ = out_h;
          stats.out_width = out_w; stats.out_height = out_h;
          const size_t need = size_t(out_w) * out_h * sizeof(uint16_t) * 4;
          if (need > alloc_out_pack_bytes_ || !buf_out_pack_) {
            buf_out_pack_ = [device_ newBufferWithLength:need options:MTLResourceStorageModeShared];
            alloc_out_pack_bytes_ = need;
          }
          stats.used_ane = true;
          stats.ane_ms += up_ms;
          stats.ai_upscale_ms += up_ms;
          stats.ai_upscale_backend = up_backend;
        }

        // ColorOut + OETF + Atomic NaN/Inf Audit + Zero-Copy Pack
        ColorOutUniforms cou{}; cou.width = out_w; cou.height = out_h;
        OutputColorSpace ocs = state.colorout.color_space;
        if (state.colorout.display_p3 && ocs == OutputColorSpace::SRGB) ocs = OutputColorSpace::DisplayP3;
        const float* omat = kRec2020ToSrgb;
        cou.transfer_mode = state.colorout.hdr_pq ? 5u : (state.colorout.edr_linear ? 4u : 0u);
        const uint32_t headroom_q4 = uint32_t(std::clamp(std::exp2(state.colorout.hdr_headroom_ev) * 16.0f, 16.0f, 255.0f));
        cou.flags = (state.colorout.clipping_zebras ? 1u : 0u) | (headroom_q4 << 8u);
        if (state.colorout.hdr_pq) { omat = kIdentity3; }
        else if (ocs == OutputColorSpace::DisplayP3) omat = kRec2020ToDisplayP3;
        else if (ocs == OutputColorSpace::AdobeRGB) { omat = kRec2020ToAdobeRGB; if (!state.colorout.edr_linear) cou.transfer_mode = 1u; }
        else if (ocs == OutputColorSpace::Rec2020) { omat = kIdentity3; }
        set_mat3_rows(cou.row0, cou.row1, cou.row2, omat);
        const int32_t ocs_key = state.colorout.hdr_pq ? int32_t(OutputColorSpace::Rec2020) : int32_t(ocs);
        if (!matrix_memo_.colorout_valid || matrix_memo_.colorout_key != ocs_key) {
          compute_gamut_xyz_mats(omat, matrix_memo_.colorout_ox, matrix_memo_.colorout_ix);
          matrix_memo_.colorout_key = ocs_key;
          matrix_memo_.colorout_valid = true;
        }
        set_mat3_rows(cou.ox0, cou.ox1, cou.ox2, matrix_memo_.colorout_ox);
        set_mat3_rows(cou.ix0, cou.ix1, cou.ix2, matrix_memo_.colorout_ix);

        if (drawable_tex != nil) {
          std::memset(buf_scopes_hist_.contents, 0, sizeof(uint32_t) * 1024);
          [enc setBuffer:final_f4 offset:0 atIndex:0]; [enc setTexture:drawable_tex atIndex:0];
          [enc setBuffer:buf_audit_ offset:0 atIndex:1]; [enc setBytes:&cou length:sizeof(cou) atIndex:2];
          dispatch_2d(enc, pso_blit_f4_, uint32_t(drawable_tex.width), uint32_t(drawable_tex.height));
          // Live 120 Hz GPU Scopes (256-bin R/G/B/Luma histogram, < 0.15 ms!)
          [enc setBuffer:final_f4 offset:0 atIndex:0];
          [enc setBuffer:buf_scopes_hist_ offset:0 atIndex:1];
          [enc setBytes:&cou length:sizeof(cou) atIndex:2];
          dispatch_2d(enc, pso_scopes_f4_, (out_w + 1u) / 2u, (out_h + 1u) / 2u);
          stats.dispatch_count += 2;
        } else {
          id<MTLBuffer> target_out = custom_out_buf ? custom_out_buf : buf_out_pack_;
          if (custom_out_buf) {
            const size_t need = size_t(out_w) * out_h * (pack_16bit ? 8u : 4u);
            if (custom_out_buf.length < need) {
              [enc endEncoding];
              return abort_render("Custom output buffer too small for export: need " + std::to_string(need) +
                                  " bytes, have " + std::to_string(custom_out_buf.length));
            }
          }
          [enc setBuffer:final_f4 offset:0 atIndex:0]; [enc setBuffer:target_out offset:0 atIndex:1];
          [enc setBuffer:buf_audit_ offset:0 atIndex:2]; [enc setBytes:&cou length:sizeof(cou) atIndex:3];
          dispatch_2d(enc, pack_16bit ? pso_pack16_f4_ : pso_pack8_f4_, out_w, out_h);
          stats.dispatch_count += 1;

          if (state.colorout.hdr_gainmap && !pack_16bit && buf_hdr_linear_f4_) {
            const size_t gm_bytes = size_t(out_w) * out_h;
            if (!buf_hdr_gainmap_u8_ || alloc_hdr_gainmap_bytes_ < gm_bytes) {
              buf_hdr_gainmap_u8_ = [device_ newBufferWithLength:gm_bytes options:MTLResourceStorageModeShared];
              alloc_hdr_gainmap_bytes_ = gm_bytes;
            }
            HdrGainMapUniforms gmu{};
            gmu.out_w = out_w; gmu.out_h = out_h;
            gmu.hdr_w = work_w; gmu.hdr_h = work_h;
            gmu.transfer_mode = cou.transfer_mode;
            gmu.max_ev = std::clamp(state.colorout.hdr_headroom_ev, 0.5f, 4.0f);
            gmu.offset_k = 0.015625f;
            gmu.knee = 0.85f;
            set_mat3_rows(gmu.row0, gmu.row1, gmu.row2, omat);
            if (ocs == OutputColorSpace::DisplayP3) {
              gmu.lum_w = simd_float4{0.2289746f, 0.6917385f, 0.0792869f, 0.0f};
            } else if (ocs == OutputColorSpace::AdobeRGB) {
              gmu.lum_w = simd_float4{0.2973449f, 0.6273636f, 0.0752915f, 0.0f};
            } else if (ocs == OutputColorSpace::Rec2020) {
              gmu.lum_w = simd_float4{0.2627002f, 0.6779981f, 0.0593017f, 0.0f};
            } else {
              gmu.lum_w = simd_float4{0.2126729f, 0.7151522f, 0.0721750f, 0.0f};
            }
            [enc setBuffer:target_out offset:0 atIndex:0];
            [enc setBuffer:buf_hdr_linear_f4_ offset:0 atIndex:1];
            [enc setBuffer:buf_hdr_gainmap_u8_ offset:0 atIndex:2];
            [enc setBytes:&gmu length:sizeof(gmu) atIndex:3];
            dispatch_2d(enc, pso_hdr_gainmap_f4_, out_w, out_h);
            stats.dispatch_count += 1;
          }
        }
      }
      [enc endEncoding];
    }

    if (sync_failed) {
      [enc endEncoding];
      return abort_render(sync_err);
    }

    if (on_done != nil) {
      PipeStats base_stats = stats;
      id<MTLBuffer> audit_ref = buf_audit_;
      const CacheCommit pending = commit;
      [cb addCompletedHandler:^(id<MTLCommandBuffer> completed) {
        PipeStats fin = base_stats;
        const bool failed = completed.error != nil;
        // Publish (or drop) cache validity BEFORE releasing the caller, which is
        // what hands this engine to the next submission.
        if (failed) invalidate_cache_state(); else commit_cache_state(pending);
        if (completed.GPUEndTime > completed.GPUStartTime) fin.gpu_ms = (completed.GPUEndTime - completed.GPUStartTime) * 1000.0;
        auto* ap = static_cast<const uint32_t*>(audit_ref.contents);
        fin.nan_count = ap[0]; fin.inf_count = ap[1];
        fin.wall_ms = now_ms() - t_wall0;
        fin.peak_rss_mb = current_rss_mb();
        if (failed) {
          fin.nan_count = UINT32_MAX;
          fin.inf_count = UINT32_MAX;
        }
        on_done(fin);
      }];
      [cb commit];
      return true;
    }

    [cb commit];
    [cb waitUntilCompleted];
    if (cb.error) {
      return abort_render(std::string("Metal command buffer error: ") +
                          cb.error.localizedDescription.UTF8String);
    }
    commit_cache_state(commit);
    if (cb.GPUEndTime > cb.GPUStartTime) stats.gpu_ms = (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
    stats.nan_count = audit_ptr[0];
    stats.inf_count = audit_ptr[1];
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

const void* MetalEngine::output_pixels() const {
  return buf_out_pack_ ? buf_out_pack_.contents : nullptr;
}

const float* MetalEngine::linear_hdr_pixels() const {
  return buf_hdr_linear_f4_ ? static_cast<const float*>(buf_hdr_linear_f4_.contents) : nullptr;
}

const uint8_t* MetalEngine::hdr_gainmap_pixels() const {
  return buf_hdr_gainmap_u8_ ? static_cast<const uint8_t*>(buf_hdr_gainmap_u8_.contents) : nullptr;
}

bool MetalEngine::copy_scopes_histogram(uint32_t out_hist1024[1024]) const {
  if (!buf_scopes_hist_ || !out_hist1024) return false;
  std::memcpy(out_hist1024, buf_scopes_hist_.contents, sizeof(uint32_t) * 1024);
  return true;
}

}  // namespace bt
