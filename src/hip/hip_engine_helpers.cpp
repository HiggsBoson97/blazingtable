/// Blazingtable P28-B5a — pure host math and uniform builders for the HIP engine.
///
/// Nothing here touches a device: these are the shared, deterministic helpers the
/// `hip_engine.cpp` stage pipeline and the `hip_engine_color` / `hip_engine_spatial`
/// uniform builders rely on, lifted from `src/metal/metal_engine_helpers.mm` so the
/// HIP engine packs byte-identical uniform blocks to the Metal engine.

#include "hip/hip_engine.h"

#include "core/dng_color.h"
#include "core/types.h"
#include "platform/platform_compat.h"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace bt {
namespace hipd {
namespace {

inline constexpr float kIdentity3[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
// WHY: bind/ensure constants shared with src/metal/metal_engine_internal.h so the
// WHY: HIP backend cannot drift from the Metal matrices by a single bit (D65).
inline constexpr float kRec2020ToSrgb[9] = {
     1.6604910f, -0.5876411f, -0.0728499f,
    -0.1245505f,  1.1328999f, -0.0083494f,
    -0.0181508f, -0.1005789f,  1.1187297f,
};
inline constexpr float kRec2020ToDisplayP3[9] = {
     1.3435782f, -0.2821797f, -0.0613986f,
    -0.0652975f,  1.0757879f, -0.0104905f,
     0.0028218f, -0.0195985f,  1.0167767f,
};
inline constexpr float kRec2020ToAdobeRGB[9] = {
     1.1797160f, -0.1292556f, -0.0504604f,
     0.0000000f,  1.0000000f,  0.0000000f,
    -0.0183735f, -0.0445770f,  1.0629505f,
};
inline constexpr float kRec2020ToXYZ[9] = {
    0.6369580f, 0.1446169f, 0.1688810f,
    0.2627002f, 0.6779981f, 0.0593017f,
    0.0000000f, 0.0280727f, 1.0609851f,
};
inline constexpr float kXYZToRec2020[9] = {
     1.7166512f, -0.3556708f, -0.2533663f,
    -0.6666844f,  1.6164812f,  0.0157685f,
     0.0176399f, -0.0427706f,  0.9421031f,
};
inline constexpr float kCAT16[9] = {
     0.401288f,  0.650173f, -0.051461f,
    -0.250268f,  1.204414f,  0.045854f,
    -0.002079f,  0.048952f,  0.953127f,
};
inline constexpr float kCAT16Inv[9] = {
     1.8620679f, -1.0112546f,  0.1491868f,
     0.3875265f,  0.6214474f, -0.0089740f,
    -0.0158415f, -0.0341229f,  1.0499644f,
};
inline constexpr double kAgXWhiteXY[2] = {0.3127, 0.3290};  // D65

void mat3_vec(const float M[9], const float v[3], float o[3]) {
  o[0] = M[0] * v[0] + M[1] * v[1] + M[2] * v[2];
  o[1] = M[3] * v[0] + M[4] * v[1] + M[5] * v[2];
  o[2] = M[6] * v[0] + M[7] * v[1] + M[8] * v[2];
}

template <typename T>
void mat3_mul(const T A[9], const T B[9], T C[9]) {
  for (int r = 0; r < 3; ++r)
    for (int c = 0; c < 3; ++c)
      C[r * 3 + c] = A[r * 3 + 0] * B[0 * 3 + c] + A[r * 3 + 1] * B[1 * 3 + c] +
                     A[r * 3 + 2] * B[2 * 3 + c];
}

template <typename T>
bool mat3_inv(const T m[9], T inv[9]) {
  const double a = m[0], b = m[1], c = m[2], d = m[3], e = m[4], f = m[5], g = m[6], h = m[7],
               i = m[8];
  const double det = a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g);
  if (std::fabs(det) < 1e-14) return false;
  const double id = 1.0 / det;
  inv[0] = T((e * i - f * h) * id); inv[1] = T((c * h - b * i) * id); inv[2] = T((b * f - c * e) * id);
  inv[3] = T((f * g - d * i) * id); inv[4] = T((a * i - c * g) * id); inv[5] = T((c * d - a * f) * id);
  inv[6] = T((d * h - e * g) * id); inv[7] = T((b * g - a * h) * id); inv[8] = T((a * e - b * d) * id);
  return true;
}

bt_float4 pack4(float a, float b, float c, float d) {
  bt_float4 v{};
  v.x = a; v.y = b; v.z = c; v.w = d;
  return v;
}

void set_mat3_rows(bt_float4& r0, bt_float4& r1, bt_float4& r2, const float m[9]) {
  r0 = pack4(m[0], m[1], m[2], 0.0f);
  r1 = pack4(m[3], m[4], m[5], 0.0f);
  r2 = pack4(m[6], m[7], m[8], 0.0f);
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

void agx_shifted_xy(const double base_xy[3][2], const double widen[3], const double rot_deg[3],
                    double out_xy[3][2]) {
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
    const float s = out_m[row * 3 + 0] + out_m[row * 3 + 1] + out_m[row * 3 + 2];
    if (std::fabs(s) > 1e-5f) {
      out_m[row * 3 + 0] /= s; out_m[row * 3 + 1] /= s; out_m[row * 3 + 2] /= s;
    }
  }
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

}  // namespace

double available_ram_mb() { return bt::platform::available_ram_mb(); }

bool ram_headroom_ok(double floor_mb, double* out_available_mb) {
  const double avail = available_ram_mb();
  if (out_available_mb) *out_available_mb = avail;
  if (!(floor_mb > 0.0)) return true;
  // WHY: an unreadable /proc/meminfo must fail closed on the 14 GiB UMA host rather
  // WHY: than letting a heavy allocation run blind next to decide-engine.service.
  if (!(avail > 0.0)) return false;
  return avail >= floor_mb;
}

std::string format_device_summary(const char* device_name, const char* gcn_arch, uint32_t cu_count,
                                  uint64_t vram_mb, bool uma) {
  std::string s;
  s += (device_name && device_name[0]) ? device_name : "unknown HIP device";
  s += " | gcnArchName=";
  s += (gcn_arch && gcn_arch[0]) ? gcn_arch : "unknown";
  s += " | CUs=";
  s += std::to_string(cu_count);
  s += " | VRAM=";
  s += std::to_string(vram_mb);
  s += "MiB";
  s += uma ? " | unified-host-memory" : " | discrete";
  return s;
}

uint32_t resolve_effective_flip(const FlipParams& fp, const RawImageInfo& info) {
  if (!fp.enabled) return 0u;
  if (fp.orientation < 0) return uint32_t(info.flip);
  if (fp.orientation == 3) return 3u;
  if (fp.orientation == 5) return 5u;
  if (fp.orientation == 6) return 6u;
  return 0u;
}

ColorOutPlan plan_colorout(const PipeState& state, bool allow_hdr_pq) {
  ColorOutPlan plan;
  OutputColorSpace ocs = state.colorout.color_space;
  if (state.colorout.display_p3 && ocs == OutputColorSpace::SRGB) ocs = OutputColorSpace::DisplayP3;
  const float* omat = kRec2020ToSrgb;
  plan.transfer_mode = (allow_hdr_pq && state.colorout.hdr_pq)
                           ? 5u
                           : (state.colorout.edr_linear ? (allow_hdr_pq ? 4u : 3u) : 0u);
  if (allow_hdr_pq && state.colorout.hdr_pq) {
    omat = kIdentity3;
  } else if (ocs == OutputColorSpace::DisplayP3) {
    omat = kRec2020ToDisplayP3;
  } else if (ocs == OutputColorSpace::AdobeRGB) {
    omat = kRec2020ToAdobeRGB;
    if (!state.colorout.edr_linear) plan.transfer_mode = 1u;
  } else if (ocs == OutputColorSpace::Rec2020) {
    omat = kIdentity3;
  }
  std::memcpy(plan.out_rgb_to_display, omat, sizeof(plan.out_rgb_to_display));
  compute_gamut_xyz_mats(plan.out_rgb_to_display, plan.gamut_out, plan.gamut_in);
  const uint32_t headroom_q4 =
      uint32_t(std::clamp(std::exp2(state.colorout.hdr_headroom_ev) * 16.0f, 16.0f, 255.0f));
  plan.flags = (state.colorout.clipping_zebras ? 1u : 0u) | (headroom_q4 << 8u);
  return plan;
}

ColorOutUniforms make_colorout_uniforms(const PipeState& state, uint32_t w, uint32_t h,
                                        bool allow_hdr_pq) {
  const ColorOutPlan plan = plan_colorout(state, allow_hdr_pq);
  ColorOutUniforms u{};
  u.width = w;
  u.height = h;
  u.transfer_mode = plan.transfer_mode;
  u.flags = plan.flags;
  set_mat3_rows(u.row0, u.row1, u.row2, plan.out_rgb_to_display);
  set_mat3_rows(u.ox0, u.ox1, u.ox2, plan.gamut_out);
  set_mat3_rows(u.ix0, u.ix1, u.ix2, plan.gamut_in);
  return u;
}

bool build_ashift_lens_uniforms(const PipeState& state, const RawImageInfo& info, uint32_t work_w,
                                uint32_t work_h, AShiftLensUniforms& alu, bool& need_geo,
                                bool& identity_geo) {
  std::memset(&alu, 0, sizeof(alu));
  alu.src_w = work_w; alu.src_h = work_h; alu.dst_w = work_w; alu.dst_h = work_h;
  const float rad = -state.ashift.rotation * 3.14159265f / 180.0f;
  const float ca = std::cos(rad), sa = std::sin(rad);
  const float shx = state.ashift.enabled ? state.ashift.shear : 0.0f;
  const float kv = state.ashift.enabled ? state.ashift.lensshift_v * 0.35f : 0.0f;
  const float kh = state.ashift.enabled ? state.ashift.lensshift_h * 0.35f : 0.0f;
  const float H[9] = {ca, -sa + shx, 0.0f, sa, ca, 0.0f, kh, kv, 1.0f};
  set_mat3_rows(alu.h_row0, alu.h_row1, alu.h_row2, H);
  const bool run_lens = state.lens.enabled || state.lens.auto_lens;
  if (state.lens.auto_lens && info.has_auto_lens && !state.lens.enabled) {
    alu.k1 = info.auto_lens_k1;
    alu.k2 = info.auto_lens_k2;
    alu.tca_r = info.auto_lens_tca_r;
    alu.tca_b = info.auto_lens_tca_b;
    alu.vig_corr = info.auto_lens_vig;
    alu.lens_sharpness = info.auto_lens_sharpness;
  } else {
    alu.k1 = run_lens ? (state.lens.k1 != 0.0f ? state.lens.k1
                                               : (state.lens.auto_lens ? info.auto_lens_k1 : 0.0f))
                      : 0.0f;
    alu.k2 = run_lens ? (state.lens.k2 != 0.0f ? state.lens.k2
                                               : (state.lens.auto_lens ? info.auto_lens_k2 : 0.0f))
                      : 0.0f;
    alu.tca_r = run_lens ? (std::fabs(state.lens.tca_r - 1.0f) > 1e-6f
                               ? state.lens.tca_r
                               : (state.lens.auto_lens ? info.auto_lens_tca_r : 1.0f))
                         : 1.0f;
    alu.tca_b = run_lens ? (std::fabs(state.lens.tca_b - 1.0f) > 1e-6f
                               ? state.lens.tca_b
                               : (state.lens.auto_lens ? info.auto_lens_tca_b : 1.0f))
                         : 1.0f;
    alu.vig_corr = run_lens ? (state.lens.vignette_corr != 0.0f
                                   ? state.lens.vignette_corr
                                   : (state.lens.auto_lens ? info.auto_lens_vig : 0.0f))
                            : 0.0f;
    alu.lens_sharpness =
        run_lens ? (state.lens.lens_sharpness > 0.0f
                        ? state.lens.lens_sharpness
                        : (state.lens.auto_lens ? info.auto_lens_sharpness : 0.0f))
                 : 0.0f;
  }
  alu.par = state.scalepixels.enabled ? std::max(0.25f, state.scalepixels.pixel_aspect_ratio) : 1.0f;
  need_geo = state.ashift.enabled || state.scalepixels.enabled || std::fabs(alu.k1) > 1e-6f ||
             std::fabs(alu.k2) > 1e-6f || std::fabs(alu.tca_r - 1.0f) > 1e-6f ||
             std::fabs(alu.tca_b - 1.0f) > 1e-6f || std::fabs(alu.vig_corr) > 1e-6f;
  identity_geo = (alu.src_w == alu.dst_w && alu.src_h == alu.dst_h) &&
                 std::fabs(alu.k1) < 1e-6f && std::fabs(alu.k2) < 1e-6f &&
                 std::fabs(alu.tca_r - 1.0f) < 1e-6f && std::fabs(alu.tca_b - 1.0f) < 1e-6f &&
                 std::fabs(alu.par - 1.0f) < 1e-6f &&
                 std::fabs(alu.h_row0.x - 1.0f) < 1e-6f && std::fabs(alu.h_row0.y) < 1e-6f &&
                 std::fabs(alu.h_row0.z) < 1e-6f && std::fabs(alu.h_row1.x) < 1e-6f &&
                 std::fabs(alu.h_row1.y - 1.0f) < 1e-6f && std::fabs(alu.h_row1.z) < 1e-6f &&
                 std::fabs(alu.h_row2.x) < 1e-6f && std::fabs(alu.h_row2.y) < 1e-6f &&
                 std::fabs(alu.h_row2.z - 1.0f) < 1e-6f;
  return need_geo;
}

// WHY: the colour stage uniforms live in this TU (the P28-B5a ownership surface is
// WHY: hip_engine.h plus the hip_engine_* splits, so there is no second header).

ExposureInstUniforms make_exposure_uniforms(uint32_t w, uint32_t h, const ExposureParams& ep,
                                            bool has_mask) {
  ExposureInstUniforms u{};
  u.width = w;
  u.height = h;
  u.has_mask = has_mask ? 1u : 0u;
  u.blend_mode = ep.mask.has_blend ? ep.mask.blend.blend_mode : 24u;
  u.black = ep.black;
  u.scale = std::exp2(ep.ev);
  u.opacity = ep.mask.has_blend ? std::clamp(ep.mask.blend.opacity / 100.0f, 0.0f, 1.0f) : 1.0f;
  return u;
}

ColorBalanceRGBUniforms make_colorbalancergb_uniforms(uint32_t w, uint32_t h,
                                                      const ColorBalanceRGBParams& cb,
                                                      bool has_mask) {
  ColorBalanceRGBUniforms u{};
  u.width = w; u.height = h;
  u.has_mask = has_mask ? 1u : 0u;
  u.blend_mode = cb.mask.has_blend ? cb.mask.blend.blend_mode : 24u;
  u.opacity = cb.mask.has_blend ? std::clamp(cb.mask.blend.opacity / 100.0f, 0.0f, 1.0f) : 1.0f;
  u.shadows_Y = cb.shadows_Y; u.shadows_C = cb.shadows_C; u.shadows_H = cb.shadows_H;
  u.shadows_weight = cb.shadows_weight;
  u.midtones_Y = cb.midtones_Y; u.midtones_C = cb.midtones_C; u.midtones_H = cb.midtones_H;
  u.mask_grey_fulcrum = cb.mask_grey_fulcrum;
  u.highlights_Y = cb.highlights_Y; u.highlights_C = cb.highlights_C;
  u.highlights_H = cb.highlights_H; u.highlights_weight = cb.highlights_weight;
  u.global_Y = cb.global_Y; u.global_C = cb.global_C; u.global_H = cb.global_H;
  u.chroma_shadows = cb.chroma_shadows; u.chroma_midtones = cb.chroma_midtones;
  u.chroma_highlights = cb.chroma_highlights; u.chroma_global = cb.chroma_global;
  u.sat_shadows = cb.saturation_shadows; u.sat_midtones = cb.saturation_midtones;
  u.sat_highlights = cb.saturation_highlights; u.sat_global = cb.saturation_global;
  u.brill_shadows = cb.brilliance_shadows; u.brill_midtones = cb.brilliance_midtones;
  u.brill_highlights = cb.brilliance_highlights; u.brill_global = cb.brilliance_global;
  u.grey_fulcrum = cb.grey_fulcrum;
  u.contrast = cb.contrast;
  u.hue_angle_rad = cb.hue_angle * 3.14159265f / 180.0f;
  u.vibrance = cb.vibrance;
  u.sat_formula = (cb.saturation_formula != 0) ? 1u : 0u;
  return u;
}

Mat3Uniforms make_channelmixer_uniforms(uint32_t w, uint32_t h, const ChannelMixerRGBParams& cm,
                                        bool has_mask) {
  float m[9];
  compute_channelmixerrgb_matrix(cm, m);
  Mat3Uniforms u{};
  u.width = w; u.height = h;
  u.has_mask = has_mask ? 1u : 0u;
  u.clip_neg = cm.clip ? 1u : 0u;
  set_mat3_rows(u.row0, u.row1, u.row2, m);
  u.gamut = cm.gamut;
  u.opacity = cm.mask.has_blend ? std::clamp(cm.mask.blend.opacity / 100.0f, 0.0f, 1.0f) : 1.0f;
  return u;
}

ColorEqualUniforms make_colorequal_uniforms(uint32_t w, uint32_t h, const ColorEqualParams& ce,
                                            bool has_mask) {
  constexpr float kDeg = 3.14159265f / 180.0f;
  ColorEqualUniforms u{};
  u.width = w; u.height = h;
  u.has_mask = has_mask ? 1u : 0u;
  u.opacity = ce.mask.has_blend ? std::clamp(ce.mask.blend.opacity / 100.0f, 0.0f, 1.0f) : 1.0f;
  u.threshold = ce.threshold;
  u.smoothing_hue = ce.smoothing_hue;
  u.hue_shift_rad = ce.hue_shift * kDeg;
  for (int i = 0; i < 8; ++i) {
    u.sat[i] = ce.sat[i];
    u.hue[i] = ce.hue[i] * kDeg;
    u.bright[i] = ce.bright[i];
  }
  return u;
}

ToneEqApplyF32Uniforms make_toneequal_apply_uniforms(uint32_t w, uint32_t h,
                                                     const ToneEqualParams& te, bool has_mask,
                                                     float opacity) {
  ToneEqApplyF32Uniforms u{};
  u.width = w; u.height = h;
  std::memcpy(u.ev, te.ev, sizeof(u.ev));
  u.exposure_boost = te.exposure_boost;
  u.has_mask = has_mask ? 1u : 0u;
  u.opacity = opacity;
  return u;
}

AgXUniforms make_agx_uniforms(uint32_t w, uint32_t h, const AgXParams& p) {
  AgXUniforms u{};
  u.width = w; u.height = h;
  u.look_lift = p.look_lift;
  u.look_slope = p.look_slope;
  u.look_brightness = p.look_brightness;
  u.look_saturation = p.look_saturation;
  u.look_hue_mix = std::clamp(p.look_original_hue_mix_ratio, 0.0f, 1.0f);
  u.black_ev = p.range_black_relative_ev;
  u.white_ev = p.range_white_relative_ev;
  u.pivot_x = p.curve_pivot_x;
  u.pivot_y = p.curve_pivot_y_linear_output;
  u.contrast = p.curve_contrast_around_pivot;
  u.toe_power = p.curve_toe_power;
  u.shoulder_power = p.curve_shoulder_power;
  u.gamma = p.curve_gamma;
  u.target_black = p.curve_target_display_black_ratio;
  u.target_white = p.curve_target_display_white_ratio;
  u.chroma_gain = std::max(p.look_chroma_gain_limit, 0.0f);
  float inset[9], outset[9];
  build_agx_matrices(p, inset, outset);
  set_mat3_rows(u.inset_row0, u.inset_row1, u.inset_row2, inset);
  set_mat3_rows(u.outset_row0, u.outset_row1, u.outset_row2, outset);
  return u;
}

SigmoidUniforms make_sigmoid_uniforms(uint32_t w, uint32_t h, const SigmoidParams& p) {
  SigmoidUniforms u{};
  u.width = w; u.height = h;
  u.color_processing = uint32_t(p.color_processing);
  u.contrast = p.middle_grey_contrast;
  u.skew = p.contrast_skewness;
  u.white_target = std::max(p.display_white_target * 0.01f, 0.2f);
  u.black_target = std::max(p.display_black_target * 0.01f, 0.0f);
  u.hue_preservation = std::clamp(p.hue_preservation * 0.01f, 0.0f, 1.0f);
  float inset[9], outset[9];
  build_inset_matrix(p.red_inset, p.green_inset, p.blue_inset, inset);
  if (!mat3_inv(inset, outset)) std::memcpy(outset, kIdentity3, sizeof(kIdentity3));
  set_mat3_rows(u.inset_row0, u.inset_row1, u.inset_row2, inset);
  set_mat3_rows(u.outset_row0, u.outset_row1, u.outset_row2, outset);
  return u;
}

FilmicUniforms make_filmicrgb_uniforms(uint32_t w, uint32_t h, const FilmicRGBParams& p) {
  FilmicUniforms u{};
  u.width = w; u.height = h;
  u.grey_source = p.grey_source;
  u.black_ev = p.black_ev;
  u.white_ev = p.white_ev;
  u.contrast = p.contrast;
  u.saturation = p.saturation;
  u.output_power = p.output_power;
  return u;
}

// ABI: P30-3 — fused pointwise segment uniform fillers, one per stage, packed field for
// ABI: field like MetalEngine::fill_*_stage so both backends build the same uniform block.

void fill_colorin_stage(const float cam_to_rec2020[9], const DngColorProfile& prof,
                        bool has_hsm, bool has_look, bool has_tc, bool is_rgb_input,
                        FusedPointwiseUniforms& u) {
  set_mat3_rows(u.cam_r0, u.cam_r1, u.cam_r2, cam_to_rec2020);
  u.dng_hsm_dims = (has_hsm && prof.has_hue_sat_map)
                       ? bt_uint4{prof.hsm_dims[0], prof.hsm_dims[1], prof.hsm_dims[2],
                                  prof.hsm_encoding}
                       : bt_uint4{0u, 0u, 0u, 0u};
  u.dng_look_dims = (has_look && prof.has_look_table)
                        ? bt_uint4{prof.look_dims[0], prof.look_dims[1], prof.look_dims[2],
                                   prof.look_encoding}
                        : bt_uint4{0u, 0u, 0u, 0u};
  u.dng_has_tc = has_tc ? 1u : 0u;
  const bool apply_flare = !is_rgb_input && !has_tc &&
                           !(prof.valid && prof.has_default_black_render &&
                             prof.default_black_render == 1);
  u.dng_flare_k = apply_flare ? 0.016f : 0.0f;
  u.dng_flare_a = apply_flare ? 0.004f : 0.0f;
  u.dng_flare_s = apply_flare ? ((0.18f + 0.016f) / (0.18f + 0.004f)) : 1.0f;
}

void fill_exposure_stage(const ExposureParams& ep, bool has_mask, FusedPointwiseUniforms& u) {
  u.exp_black = ep.black;
  u.exp_scale = std::exp2(ep.ev);
  u.exp_blend_mode = ep.mask.has_blend ? ep.mask.blend.blend_mode : 24u;
  u.exp_opacity = ep.mask.has_blend ? std::clamp(ep.mask.blend.opacity / 100.0f, 0.0f, 1.0f)
                                    : 1.0f;
  if (has_mask) u.mask_flags |= 1u; else u.mask_flags &= ~1u;
}

void fill_toneequal_stage(const ToneEqualParams& te, FusedPointwiseUniforms& u) {
  std::memcpy(u.te_ev, te.ev, sizeof(u.te_ev));
  u.te_exposure_boost = te.exposure_boost;
}

void fill_channelmixer_stage(const ChannelMixerRGBParams& cm, FusedPointwiseUniforms& u) {
  float m[9];
  compute_channelmixerrgb_matrix(cm, m);
  set_mat3_rows(u.cm_r0, u.cm_r1, u.cm_r2, m);
  u.chmix_clip = cm.clip ? 1.0f : 0.0f;
  u.chmix_opacity = cm.mask.has_blend ? std::clamp(cm.mask.blend.opacity / 100.0f, 0.0f, 1.0f)
                                      : 1.0f;
}

void fill_colorequal_stage(const ColorEqualParams& ce, FusedPointwiseUniforms& u) {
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

void fill_colorbalancergb_stage(const ColorBalanceRGBParams& cb, bool has_mask,
                                FusedPointwiseUniforms& u) {
  u.cb_shadows_Y = cb.shadows_Y; u.cb_shadows_C = cb.shadows_C; u.cb_shadows_H = cb.shadows_H;
  u.cb_shadows_weight = cb.shadows_weight;
  u.cb_midtones_Y = cb.midtones_Y; u.cb_midtones_C = cb.midtones_C; u.cb_midtones_H = cb.midtones_H;
  u.cb_mask_grey = cb.mask_grey_fulcrum;
  u.cb_highlights_Y = cb.highlights_Y; u.cb_highlights_C = cb.highlights_C;
  u.cb_highlights_H = cb.highlights_H; u.cb_highlights_weight = cb.highlights_weight;
  u.cb_global_Y = cb.global_Y; u.cb_global_C = cb.global_C; u.cb_global_H = cb.global_H;
  u.cb_opacity = cb.mask.has_blend ? std::clamp(cb.mask.blend.opacity / 100.0f, 0.0f, 1.0f) : 1.0f;
  u.cb_blend_mode = cb.mask.has_blend ? cb.mask.blend.blend_mode : 24u;
  u.cb_chroma_sh = cb.chroma_shadows; u.cb_chroma_mi = cb.chroma_midtones;
  u.cb_chroma_hi = cb.chroma_highlights; u.cb_chroma_gl = cb.chroma_global;
  u.cb_sat_sh = cb.saturation_shadows; u.cb_sat_mi = cb.saturation_midtones;
  u.cb_sat_hi = cb.saturation_highlights; u.cb_sat_gl = cb.saturation_global;
  u.cb_brill_sh = cb.brilliance_shadows; u.cb_brill_mi = cb.brilliance_midtones;
  u.cb_brill_hi = cb.brilliance_highlights; u.cb_brill_gl = cb.brilliance_global;
  u.cb_vibrance = cb.vibrance; u.cb_grey_fulcrum = cb.grey_fulcrum; u.cb_contrast = cb.contrast;
  u.cb_hue_rad = cb.hue_angle * 3.14159265f / 180.0f;
  u.cb_sat_formula = (cb.saturation_formula != 0) ? 1u : 0u;
  if (has_mask) u.mask_flags |= 2u; else u.mask_flags &= ~2u;
}

// WHY: only the view transforms the HIP engine can really run join the fused tail; every
// WHY: other creative op is refused loud by unsupported_op() before this is reached, so
// WHY: the stage bits here never promise a stage the fused kernel would evaluate with
// WHY: zeroed uniforms.
uint32_t fill_view_tail_stages(const PipeState& state, bool allow_tonemappers,
                               FusedPointwiseUniforms& u) {
  uint32_t sb = 0u;
  if (!allow_tonemappers) return sb;
  if (state.sigmoid.enabled) {
    sb |= STAGE_SIGMOID;
    u.sig_color_proc = uint32_t(state.sigmoid.color_processing);
    u.sig_contrast = state.sigmoid.middle_grey_contrast;
    u.sig_skew = state.sigmoid.contrast_skewness;
    u.sig_white = std::max(state.sigmoid.display_white_target * 0.01f, 0.2f);
    u.sig_black = std::max(state.sigmoid.display_black_target * 0.01f, 0.0f);
    u.sig_hue_pres = std::clamp(state.sigmoid.hue_preservation * 0.01f, 0.0f, 1.0f);
    float inset[9], outset[9];
    build_inset_matrix(state.sigmoid.red_inset, state.sigmoid.green_inset,
                       state.sigmoid.blue_inset, inset);
    if (!mat3_inv(inset, outset)) std::memcpy(outset, kIdentity3, sizeof(kIdentity3));
    set_mat3_rows(u.sig_in0, u.sig_in1, u.sig_in2, inset);
    set_mat3_rows(u.sig_out0, u.sig_out1, u.sig_out2, outset);
  }
  if (state.agx.enabled) {
    sb |= STAGE_AGX;
    u.agx_lift = state.agx.look_lift; u.agx_slope = state.agx.look_slope;
    u.agx_brightness = state.agx.look_brightness; u.agx_sat = state.agx.look_saturation;
    u.agx_black_ev = state.agx.range_black_relative_ev;
    u.agx_white_ev = state.agx.range_white_relative_ev;
    u.agx_pivot_x = state.agx.curve_pivot_x; u.agx_pivot_y = state.agx.curve_pivot_y_linear_output;
    u.agx_contrast = state.agx.curve_contrast_around_pivot; u.agx_toe_p = state.agx.curve_toe_power;
    u.agx_sh_p = state.agx.curve_shoulder_power; u.agx_gamma = state.agx.curve_gamma;
    u.agx_target_black = state.agx.curve_target_display_black_ratio;
    u.agx_target_white = state.agx.curve_target_display_white_ratio;
    u.agx_hue_mix = std::clamp(state.agx.look_original_hue_mix_ratio, 0.0f, 1.0f);
    u.agx_chroma_gain = std::max(state.agx.look_chroma_gain_limit, 0.0f);
    float inset[9], outset[9];
    build_agx_matrices(state.agx, inset, outset);
    set_mat3_rows(u.agx_in0, u.agx_in1, u.agx_in2, inset);
    set_mat3_rows(u.agx_out0, u.agx_out1, u.agx_out2, outset);
  }
  if (state.filmicrgb.enabled) {
    sb |= STAGE_FILMICRGB;
    u.filmic_grey = state.filmicrgb.grey_source;
    u.filmic_black_ev = state.filmicrgb.black_ev;
    u.filmic_white_ev = state.filmicrgb.white_ev;
    u.filmic_contrast = state.filmicrgb.contrast;
    u.filmic_sat = state.filmicrgb.saturation;
    u.filmic_out_pow = state.filmicrgb.output_power;
  }
  return sb;
}

void fill_grain_dither_stage(const PipeState& state, bool pack_16bit,
                             FusedPointwiseUniforms& u) {
  u.grain_en = state.grain.enabled ? 1u : 0u;
  u.dither_en = state.dither.enabled ? 1u : 0u;
  u.grain_strength = state.grain.strength * 0.01f;
  u.grain_scale = state.grain.scale;
  u.midtones_bias = state.grain.midtones_bias;
  u.dither_amp = pack_16bit ? (1.0f / 65535.0f) : (1.0f / 255.0f);
}

void fill_colorout_stage(const PipeState& state, FusedPointwiseUniforms& u, bool allow_hdr_pq) {
  const ColorOutPlan plan = plan_colorout(state, allow_hdr_pq);
  set_mat3_rows(u.out_r0, u.out_r1, u.out_r2, plan.out_rgb_to_display);
  set_mat3_rows(u.out_ox0, u.out_ox1, u.out_ox2, plan.gamut_out);
  set_mat3_rows(u.out_ix0, u.out_ix1, u.out_ix2, plan.gamut_in);
  u.transfer_mode = plan.transfer_mode;
  // WHY: FusedPointwiseUniforms.flags carries the stage-mask word for the fused kernel, so the
  // WHY: colorout zebra/headroom bits have no slot here: unsupported_op() refuses clipping
  // WHY: zebras on this backend, so the fused pack only needs the transfer mode and matrices.
}

}  // namespace hipd
}  // namespace bt
