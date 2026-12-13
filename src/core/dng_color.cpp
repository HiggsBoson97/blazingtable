#include "dng_color.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <fstream>
#include <vector>

namespace bt {
namespace {

// ---------------------------------------------------------------------------
// Small double-precision 3x3 algebra. Everything here runs once per frame, so
// doubles are free and keep the neutral round-trip exact to well below float
// epsilon before the matrix is packed for the GPU.
// ---------------------------------------------------------------------------
using Mat3 = std::array<double, 9>;
using Vec3 = std::array<double, 3>;

// Bit-level IEEE-754 finiteness checks (belt-and-suspenders alongside
// -fno-fast-math so NaN/Inf exponent patterns are rejected even before float
// conversion or memcpy).
inline bool f32_bits_finite(uint32_t bits) {
  return ((bits >> 23) & 0xFFu) != 0xFFu;
}

inline bool f64_bits_finite(uint64_t bits) {
  return ((bits >> 52) & 0x7FFull) != 0x7FFull;
}

inline bool f32_is_finite(float v) {
  uint32_t bits = 0;
  std::memcpy(&bits, &v, sizeof(bits));
  return f32_bits_finite(bits) && std::isfinite(v);
}

inline bool f64_is_finite(double v) {
  uint64_t bits = 0;
  std::memcpy(&bits, &v, sizeof(bits));
  return f64_bits_finite(bits) && std::isfinite(v);
}

// Safe bounds for baked DNG 1.4 3D HSV LUT entries so extreme finite values
// (e.g. 1e38f) cannot overflow to Inf/NaN in GPU trilinear interpolation or
// HSV/matrix math while preserving every valid DNG profile with wide headroom.
constexpr float kMaxLutDeltaHueDeg = 360.0f;
constexpr float kMaxLutSatScale = 64.0f;
constexpr float kMaxLutValScale = 64.0f;

inline void sanitize_hsv_entry(float dh_in, float ss_in, float vs_in,
                               float& dh_out, float& ss_out, float& vs_out) {
  dh_out = f32_is_finite(dh_in) ? std::clamp(dh_in, -kMaxLutDeltaHueDeg, kMaxLutDeltaHueDeg) : 0.0f;
  ss_out = (f32_is_finite(ss_in) && ss_in >= 0.0f) ? std::clamp(ss_in, 0.0f, kMaxLutSatScale) : 1.0f;
  vs_out = (f32_is_finite(vs_in) && vs_in >= 0.0f) ? std::clamp(vs_in, 0.0f, kMaxLutValScale) : 1.0f;
}

bool valid_tone_curve_knots(const std::vector<float>& xy) {
  if (xy.size() < 4 || (xy.size() & 1u) != 0u) return false;
  const size_t n = xy.size() / 2;
  double prev_x = -1.0;
  for (size_t i = 0; i < n; ++i) {
    const float fx = xy[i * 2 + 0];
    const float fy = xy[i * 2 + 1];
    if (!f32_is_finite(fx) || !f32_is_finite(fy)) return false;
    const double x = double(fx);
    const double y = double(fy);
    if (x < 0.0 || x > 1.0 || y < 0.0 || y > 1.0) return false;
    if (i > 0 && !(x > prev_x + 1e-7)) return false;
    prev_x = x;
  }
  return true;
}

Mat3 load_mat(const float* m) {
  Mat3 r{};
  for (int i = 0; i < 9; ++i) r[size_t(i)] = double(m[i]);
  return r;
}

Mat3 load_mat_d(const double* m) {
  Mat3 r{};
  for (int i = 0; i < 9; ++i) r[size_t(i)] = m[i];
  return r;
}

Mat3 mat_mul(const Mat3& a, const Mat3& b) {
  Mat3 r{};
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j) {
      double s = 0.0;
      for (int k = 0; k < 3; ++k) s += a[size_t(i * 3 + k)] * b[size_t(k * 3 + j)];
      r[size_t(i * 3 + j)] = s;
    }
  return r;
}

Vec3 mat_mul_vec(const Mat3& a, const Vec3& v) {
  Vec3 r{};
  for (int i = 0; i < 3; ++i)
    r[size_t(i)] = a[size_t(i * 3)] * v[0] + a[size_t(i * 3 + 1)] * v[1] + a[size_t(i * 3 + 2)] * v[2];
  return r;
}

Mat3 mat_diag(const Vec3& d) {
  return Mat3{d[0], 0, 0, 0, d[1], 0, 0, 0, d[2]};
}

bool mat_inv(const Mat3& a, Mat3& out) {
  const double c00 = a[4] * a[8] - a[5] * a[7];
  const double c01 = a[5] * a[6] - a[3] * a[8];
  const double c02 = a[3] * a[7] - a[4] * a[6];
  const double det = a[0] * c00 + a[1] * c01 + a[2] * c02;
  if (!std::isfinite(det) || std::fabs(det) < 1e-12) return false;
  const double inv_det = 1.0 / det;
  out[0] = c00 * inv_det;
  out[1] = (a[2] * a[7] - a[1] * a[8]) * inv_det;
  out[2] = (a[1] * a[5] - a[2] * a[4]) * inv_det;
  out[3] = c01 * inv_det;
  out[4] = (a[0] * a[8] - a[2] * a[6]) * inv_det;
  out[5] = (a[2] * a[3] - a[0] * a[5]) * inv_det;
  out[6] = c02 * inv_det;
  out[7] = (a[1] * a[6] - a[0] * a[7]) * inv_det;
  out[8] = (a[0] * a[4] - a[1] * a[3]) * inv_det;
  for (double v : out)
    if (!std::isfinite(v)) return false;
  return true;
}

Vec3 xy_to_xyz(double x, double y) {
  if (!(y > 1e-6)) y = 1e-6;
  return Vec3{x / y, 1.0, (1.0 - x - y) / y};
}

void xyz_to_xy(const Vec3& v, double& x, double& y) {
  const double s = v[0] + v[1] + v[2];
  if (!(std::fabs(s) > 1e-12)) { x = 0.0; y = 0.0; return; }
  x = v[0] / s;
  y = v[1] / s;
}

// DNG reference white (PCS) and the two published conversions used by every
// DNG renderer: CIE illuminant D50 -> D65 (Bradford), XYZ(D65) -> Rec2020.
constexpr double kPcsX = 0.96422;
constexpr double kPcsY = 1.0;
constexpr double kPcsZ = 0.82521;
constexpr double kPcsXy[2] = {0.34567, 0.35850};

constexpr double kBradford[9] = {0.8951, 0.2664, -0.1614,
                                 -0.7502, 1.7135, 0.0367,
                                 0.0389, -0.0685, 1.0296};

// Linearized-Bradford white adaptation, ratio-pinned to [0.1, 10] exactly like
// the reference `MapWhiteMatrix`.
Mat3 map_white_matrix(double x1, double y1, double x2, double y2) {
  const Mat3 mb = load_mat_d(kBradford);
  Mat3 mb_inv;
  if (!mat_inv(mb, mb_inv)) return Mat3{1, 0, 0, 0, 1, 0, 0, 0, 1};
  Vec3 w1 = mat_mul_vec(mb, xy_to_xyz(x1, y1));
  Vec3 w2 = mat_mul_vec(mb, xy_to_xyz(x2, y2));
  for (int i = 0; i < 3; ++i) {
    w1[size_t(i)] = std::max(0.0, w1[size_t(i)]);
    w2[size_t(i)] = std::max(0.0, w2[size_t(i)]);
  }
  Vec3 ratio{};
  for (int i = 0; i < 3; ++i) {
    const double r = w1[size_t(i)] > 0.0 ? w2[size_t(i)] / w1[size_t(i)] : 10.0;
    ratio[size_t(i)] = std::min(10.0, std::max(0.1, r));
  }
  return mat_mul(mat_mul(mb_inv, mat_diag(ratio)), mb);
}

// Wyszecki & Stiles (1982) p. 228 table of the Planckian locus in CIE 1960 UCS,
// identical to the reference implementation. (r-units, u, v, dv/du).
constexpr double kTempTable[31][4] = {
    {0, 0.18006, 0.26352, -0.24341},   {10, 0.18066, 0.26589, -0.25479},
    {20, 0.18133, 0.26846, -0.26876},  {30, 0.18208, 0.27119, -0.28539},
    {40, 0.18293, 0.27407, -0.30470},  {50, 0.18388, 0.27709, -0.32675},
    {60, 0.18494, 0.28021, -0.35156},  {70, 0.18611, 0.28342, -0.37915},
    {80, 0.18740, 0.28668, -0.40955},  {90, 0.18880, 0.28997, -0.44278},
    {100, 0.19032, 0.29326, -0.47888}, {125, 0.19462, 0.30141, -0.58204},
    {150, 0.19962, 0.30921, -0.70471}, {175, 0.20525, 0.31647, -0.84901},
    {200, 0.21142, 0.32312, -1.0182},  {225, 0.21807, 0.32909, -1.2168},
    {250, 0.22511, 0.33439, -1.4512},  {275, 0.23247, 0.33904, -1.7298},
    {300, 0.24010, 0.34308, -2.0637},  {325, 0.24702, 0.34655, -2.4681},
    {350, 0.25591, 0.34951, -2.9641},  {375, 0.26400, 0.35200, -3.5814},
    {400, 0.27218, 0.35407, -4.3633},  {425, 0.28039, 0.35577, -5.3762},
    {450, 0.28863, 0.35714, -6.7262},  {475, 0.29685, 0.35823, -8.5955},
    {500, 0.30505, 0.35907, -11.324},  {525, 0.31320, 0.35968, -15.628},
    {550, 0.32129, 0.36011, -23.325},  {575, 0.32931, 0.36038, -40.770},
    {600, 0.33724, 0.36051, -116.45}};

constexpr double kTintScale = -3000.0;

// Inverse of the table: xy -> correlated colour temperature (K) + tint.
void xy_to_cct(double x, double y, double& out_cct, double& out_tint) {
  out_cct = 5000.0;
  out_tint = 0.0;
  const double denom = 1.5 - x + 6.0 * y;
  if (!(std::fabs(denom) > 1e-9)) return;
  const double u = 2.0 * x / denom;
  const double v = 3.0 * y / denom;
  double last_dt = 0.0, last_du = 0.0, last_dv = 0.0;
  for (int index = 1; index <= 30; ++index) {
    double du = 1.0;
    double dv = kTempTable[index][3];
    double ln = std::sqrt(1.0 + dv * dv);
    du /= ln;
    dv /= ln;
    const double uu = u - kTempTable[index][1];
    const double vv = v - kTempTable[index][2];
    double dt = -uu * dv + vv * du;
    if (dt <= 0.0 || index == 30) {
      if (dt > 0.0) dt = 0.0;
      const double dt_abs = -dt;
      const double f = (index == 1) ? 0.0 : dt_abs / (last_dt + dt_abs);
      const double t_hi = kTempTable[index - 1][0];
      const double t_lo = kTempTable[index][0];
      out_cct = 1.0e6 / (t_hi * f + t_lo * (1.0 - f));
      const double su = kTempTable[index - 1][1] * f + kTempTable[index][1] * (1.0 - f);
      const double sv = kTempTable[index - 1][2] * f + kTempTable[index][2] * (1.0 - f);
      double ru = du * (1.0 - f) + last_du * f;
      double rv = dv * (1.0 - f) + last_dv * f;
      ln = std::sqrt(ru * ru + rv * rv);
      if (ln > 0.0) { ru /= ln; rv /= ln; }
      out_tint = ((u - su) * ru + (v - sv) * rv) * kTintScale;
      return;
    }
    last_dt = dt;
    last_du = du;
    last_dv = dv;
  }
}

// Per-row rescale so the forward matrix maps white-balanced camera (1,1,1) to
// PCS white, mirroring `dng_camera_profile::NormalizeForwardMatrix`.
Mat3 normalize_forward_matrix(const Mat3& m) {
  const Vec3 xyz = mat_mul_vec(m, Vec3{1.0, 1.0, 1.0});
  Mat3 out = m;
  for (int i = 0; i < 3; ++i) {
    const double pcs = (i == 0) ? kPcsX : (i == 1 ? kPcsY : kPcsZ);
    const double s = (std::fabs(xyz[size_t(i)]) > 1e-9) ? pcs / xyz[size_t(i)] : 1.0;
    for (int j = 0; j < 3; ++j) out[size_t(i * 3 + j)] *= s;
  }
  return out;
}

// The interpolated calibration for one white point.
struct Calibration {
  Mat3 color;          // XYZ(reference) -> camera
  Mat3 forward;        // white-balanced camera -> XYZ(D50), zero when absent
  Mat3 calibration;    // per-illuminant sensor calibration
  bool has_forward = false;
  double cct = 5000.0;
  double tint = 0.0;
  double weight1 = 1.0;  // 1 = illuminant 1, 0 = illuminant 2
};

Mat3 mix(const Mat3& m1, const Mat3& m2, double g) {
  if (g >= 1.0) return m1;
  if (g <= 0.0) return m2;
  Mat3 r{};
  for (int i = 0; i < 9; ++i)
    r[size_t(i)] = g * m1[size_t(i)] + (1.0 - g) * m2[size_t(i)];
  return r;
}

Calibration interpolate(const DngColorProfile& p, double wx, double wy) {
  Calibration cal;
  const Mat3 cm1 = load_mat(p.color_matrix1);
  const Mat3 cm2 = load_mat(p.color_matrix2);
  const Mat3 cc1 = load_mat(p.calibration1);
  const Mat3 cc2 = load_mat(p.calibration2);
  // Camera calibration is applied *before* the color matrix, and the analog
  // balance before that:  CM' = AB * CC * CM.
  const Mat3 ab = mat_diag(Vec3{double(p.analog_balance[0]), double(p.analog_balance[1]),
                                double(p.analog_balance[2])});

  double t1 = double(p.cct1) > 0.0f ? double(p.cct1) : 0.0;
  double t2 = double(p.cct2) > 0.0f ? double(p.cct2) : 0.0;
  Mat3 a1 = mat_mul(ab, mat_mul(cc1, cm1));
  Mat3 a2 = mat_mul(ab, mat_mul(cc2, cm2));
  Mat3 c1 = mat_mul(ab, cc1);
  Mat3 c2 = mat_mul(ab, cc2);
  Mat3 f1{}, f2{};
  bool has_f1 = p.has_forward;
  bool has_f2 = p.has_forward_dual;
  if (has_f1) f1 = normalize_forward_matrix(load_mat(p.forward_matrix1));
  if (has_f2) f2 = normalize_forward_matrix(load_mat(p.forward_matrix2));

  if (!p.has_dual || !(t1 > 0.0) || !(t2 > 0.0) || std::fabs(t1 - t2) < 1.0) {
    // Single illuminant: one calibration, no temperature weighting (the
    // reference implementation substitutes 5000/5000 so g collapses to 1).
    t1 = 5000.0;
    t2 = 5000.0;
    a2 = a1;
    c2 = c1;
    f2 = f1;
    has_f2 = has_f1;
  } else if (t1 > t2) {
    std::swap(t1, t2);
    std::swap(a1, a2);
    std::swap(c1, c2);
    std::swap(f1, f2);
    std::swap(has_f1, has_f2);
  }

  double cct = 0.0, tint = 0.0;
  xy_to_cct(wx, wy, cct, tint);
  double g;
  if (cct <= t1) {
    g = 1.0;
  } else if (cct >= t2) {
    g = 0.0;
  } else {
    const double inv_t = 1.0 / cct;
    g = (inv_t - 1.0 / t2) / ((1.0 / t1) - (1.0 / t2));
  }

  cal.cct = cct;
  cal.tint = tint;
  cal.weight1 = g;
  cal.color = mix(a1, a2, g);
  cal.calibration = mix(c1, c2, g);
  if (has_f1 && has_f2) {
    cal.forward = mix(f1, f2, g);
    cal.has_forward = true;
  } else if (has_f1) {
    cal.forward = f1;
    cal.has_forward = true;
  } else if (has_f2) {
    cal.forward = f2;
    cal.has_forward = true;
  }
  return cal;
}

// Camera-space neutral -> white xy. The white point and the interpolated
// matrices define each other, so iterate to the fixed point exactly like the
// reference renderer (it converges in 3-5 passes on real data).
bool neutral_to_xy(const DngColorProfile& p, const Vec3& neutral, double& wx, double& wy) {
  double x = kPcsXy[0];
  double y = kPcsXy[1];
  for (int pass = 0; pass < 30; ++pass) {
    const Calibration cal = interpolate(p, x, y);
    Mat3 inv;
    if (!mat_inv(cal.color, inv)) return false;
    const Vec3 xyz = mat_mul_vec(inv, neutral);
    double nx = 0.0, ny = 0.0;
    xyz_to_xy(xyz, nx, ny);
    if (!std::isfinite(nx) || !std::isfinite(ny) || ny <= 1e-4) return false;
    if (std::fabs(nx - x) + std::fabs(ny - y) < 1e-7) {
      wx = nx;
      wy = ny;
      return true;
    }
    if (pass == 29) {
      // Two-value oscillation: average and accept, like the reference.
      wx = (x + nx) * 0.5;
      wy = (y + ny) * 0.5;
      return std::isfinite(wx) && std::isfinite(wy);
    }
    x = nx;
    y = ny;
  }
  return false;
}

// Camera -> XYZ(D50) for the given white point, *after* the white-balance gains
// have driven the neutral to 1: this is the matrix the shader wants.
bool camera_to_pcs(const DngColorProfile& p, const Vec3& neutral, Mat3& out) {
  double wx = 0.0, wy = 0.0;
  if (!neutral_to_xy(p, neutral, wx, wy)) return false;
  const Calibration cal = interpolate(p, wx, wy);
  const Vec3 white_xyz = xy_to_xyz(wx, wy);

  // Reference camera white, normalized so the largest channel is 1 (and pinned
  // away from zero, the reference clamps to [0.001, 1]).
  Vec3 camera_white = mat_mul_vec(cal.color, white_xyz);
  double max_entry = 0.0;
  for (double v : camera_white) max_entry = std::max(max_entry, v);
  if (!(max_entry > 1e-9)) return false;
  for (int i = 0; i < 3; ++i)
    camera_white[size_t(i)] = std::min(1.0, std::max(0.001, camera_white[size_t(i)] / max_entry));

  Mat3 to_pcs;
  if (cal.has_forward) {
    // individual -> reference camera, then forward matrix, with the reference
    // white scaled out so saturated first channels just reach PCS white.
    Mat3 individual_to_ref;
    if (!mat_inv(cal.calibration, individual_to_ref)) return false;
    const Vec3 ref_white = mat_mul_vec(individual_to_ref, camera_white);
    Vec3 inv_white{};
    for (int i = 0; i < 3; ++i) {
      if (std::fabs(ref_white[size_t(i)]) < 1e-9) return false;
      inv_white[size_t(i)] = 1.0 / ref_white[size_t(i)];
    }
    to_pcs = mat_mul(mat_mul(cal.forward, mat_diag(inv_white)), individual_to_ref);
  } else {
    // No forward matrix: adapt XYZ(D50) -> the frame white, invert to
    // PCS -> camera, and scale so PCS white lands on the saturation limit.
    Mat3 pcs_to_camera = mat_mul(cal.color, map_white_matrix(kPcsXy[0], kPcsXy[1], wx, wy));
    const Vec3 pcs_white = mat_mul_vec(pcs_to_camera, Vec3{kPcsX, kPcsY, kPcsZ});
    double scale = 0.0;
    for (double v : pcs_white) scale = std::max(scale, v);
    if (!(scale > 1e-9)) return false;
    for (double& v : pcs_to_camera) v /= scale;
    if (!mat_inv(pcs_to_camera, to_pcs)) return false;
  }

  // Fold the white-balance gains into the matrix. The pipeline drives the
  // demosaiced RGB through diag(1/neutral) before this matrix, so the matrix
  // handed to the shader is  M = CameraToPCS * diag(neutral). Row-normalising
  // to PCS white afterwards pins neutral sensor values to PCS white: no cast,
  // and no accidental exposure step beyond 2^BaselineExposure.
  Mat3 post = mat_mul(to_pcs, mat_diag(neutral));
  for (int i = 0; i < 3; ++i) {
    const double row_sum = post[size_t(i * 3)] + post[size_t(i * 3 + 1)] + post[size_t(i * 3 + 2)];
    const double pcs = (i == 0) ? kPcsX : (i == 1 ? kPcsY : kPcsZ);
    if (std::fabs(row_sum) < 1e-12) return false;
    for (int j = 0; j < 3; ++j) post[size_t(i * 3 + j)] *= pcs / row_sum;
  }
  for (double v : post)
    if (!std::isfinite(v)) return false;
  out = post;
  return true;
}

// ---------------------------------------------------------------------------
// Bounds-checked TIFF IFD0 reader (DNG color tags only).
// ---------------------------------------------------------------------------
enum : uint16_t {
  kTagColorMatrix1 = 50721,
  kTagColorMatrix2 = 50722,
  kTagCameraCalibration1 = 50723,
  kTagCameraCalibration2 = 50724,
  kTagAnalogBalance = 50727,
  kTagAsShotNeutral = 50728,
  kTagAsShotWhiteXY = 50729,
  kTagBaselineExposure = 50730,
  kTagCalibrationIlluminant1 = 50778,
  kTagCalibrationIlluminant2 = 50779,
  kTagProfileHueSatMapDims = 50937,
  kTagProfileHueSatMapData1 = 50938,
  kTagProfileHueSatMapData2 = 50939,
  kTagProfileToneCurve = 50940,
  kTagForwardMatrix1 = 50964,
  kTagForwardMatrix2 = 50965,
  kTagProfileLookTableDims = 50981,
  kTagProfileLookTableData = 50982,
  kTagProfileHueSatMapEncoding = 51107,
  kTagProfileLookTableEncoding = 51108,
  kTagBaselineExposureOffset = 51109,
  kTagDefaultBlackRender = 51110,
};

enum : uint16_t { kTypeShort = 3, kTypeLong = 4, kTypeRational = 5, kTypeSShort = 8,
                  kTypeSLong = 9, kTypeSRational = 10, kTypeFloat = 11, kTypeDouble = 12 };

size_t type_size(uint16_t type) {
  switch (type) {
    case 1: case 2: case 6: case 7: return 1;
    case kTypeShort: case kTypeSShort: return 2;
    case kTypeLong: case kTypeSLong: case 11: return 4;
    case kTypeRational: case kTypeSRational: case 12: return 8;
    default: return 0;
  }
}

struct TiffTag {
  uint16_t tag = 0;
  uint16_t type = 0;
  uint32_t count = 0;
  uint8_t inline_raw[4] = {0, 0, 0, 0};  // verbatim 4-byte payload when inline
  uint64_t offset = 0;                   // value offset when it does not fit
  bool is_inline = false;
};

}  // namespace

float dng_illuminant_cct(int32_t light_source) {
  // EXIF LightSource -> CCT, per the reference illuminant table.
  switch (light_source) {
    case 1: return 5500.0f;   // Daylight
    case 2: return 4150.0f;   // Fluorescent
    case 3: return 2856.0f;   // Tungsten (Standard Light A)
    case 4: return 5500.0f;   // Flash
    case 9: return 5500.0f;   // Fine weather daylight
    case 10: return 6500.0f;  // Cloudy weather
    case 11: return 7500.0f;  // Shade
    case 12: return 6500.0f;  // Daylight fluorescent
    case 13: return 5000.0f;  // Day white fluorescent
    case 14: return 4150.0f;  // Cool white fluorescent
    case 15: return 5000.0f;  // White fluorescent
    case 17: return 2856.0f;  // Standard Light A
    case 18: return 4874.0f;  // Standard Light B
    case 19: return 6774.0f;  // Standard Light C
    case 20: return 5503.0f;  // D55
    case 21: return 6504.0f;  // D65
    case 22: return 7504.0f;  // D75
    case 23: return 5003.0f;  // D50
    case 24: return 3200.0f;  // ISO studio tungsten
    default: return 0.0f;
  }
}

float dng_baseline_scale(const DngColorProfile& profile) {
  if (!profile.has_baseline_exposure && !profile.has_baseline_exposure_offset) return 1.0f;
  double ev = 0.0;
  if (profile.has_baseline_exposure && f32_is_finite(profile.baseline_exposure))
    ev += double(profile.baseline_exposure);
  if (profile.has_baseline_exposure_offset && f32_is_finite(profile.baseline_exposure_offset))
    ev += double(profile.baseline_exposure_offset);
  if (!f64_is_finite(ev)) return 1.0f;
  const double scale = std::exp2(std::min(8.0, std::max(-8.0, ev)));
  return f64_is_finite(scale) ? float(scale) : 1.0f;
}

bool dng_bake_hue_sat_map_f4(const DngColorProfile& profile, float weight1,
                             std::vector<float>& out_rgba) {
  out_rgba.clear();
  if (!profile.has_hue_sat_map) return false;
  const size_t n = size_t(profile.hsm_dims[0]) * profile.hsm_dims[1] * profile.hsm_dims[2];
  if (n == 0 || profile.hsm_data1.size() < n * 3) return false;
  const bool dual = profile.has_hue_sat_map_dual && profile.hsm_data2.size() >= n * 3;
  // When illuminants were swapped in interpolate() (t1 > t2), weight1 still refers
  // to the lower-CCT illuminant; align with the profile's stored data1/data2 order.
  float w1 = f32_is_finite(weight1) ? std::clamp(weight1, 0.0f, 1.0f) : 1.0f;
  if (dual && profile.has_dual && profile.cct1 > 0.0f && profile.cct2 > 0.0f &&
      profile.cct1 > profile.cct2) {
    w1 = 1.0f - w1;
  }
  const float w2 = 1.0f - w1;
  out_rgba.resize(n * 4);
  for (size_t i = 0; i < n; ++i) {
    float dh1 = 0.0f, ss1 = 1.0f, vs1 = 1.0f;
    sanitize_hsv_entry(profile.hsm_data1[i * 3 + 0],
                       profile.hsm_data1[i * 3 + 1],
                       profile.hsm_data1[i * 3 + 2], dh1, ss1, vs1);
    float dh = dh1, ss = ss1, vs = vs1;
    if (dual) {
      float dh2 = 0.0f, ss2 = 1.0f, vs2 = 1.0f;
      sanitize_hsv_entry(profile.hsm_data2[i * 3 + 0],
                         profile.hsm_data2[i * 3 + 1],
                         profile.hsm_data2[i * 3 + 2], dh2, ss2, vs2);
      dh = w1 * dh1 + w2 * dh2;
      ss = w1 * ss1 + w2 * ss2;
      vs = w1 * vs1 + w2 * vs2;
      sanitize_hsv_entry(dh, ss, vs, dh, ss, vs);
    }
    out_rgba[i * 4 + 0] = dh;
    out_rgba[i * 4 + 1] = ss;
    out_rgba[i * 4 + 2] = vs;
    out_rgba[i * 4 + 3] = 0.0f;
  }
  return true;
}

bool dng_bake_look_table_f4(const DngColorProfile& profile,
                            std::vector<float>& out_rgba) {
  out_rgba.clear();
  if (!profile.has_look_table) return false;
  const size_t n = size_t(profile.look_dims[0]) * profile.look_dims[1] * profile.look_dims[2];
  if (n == 0 || profile.look_data.size() < n * 3) return false;
  out_rgba.resize(n * 4);
  for (size_t i = 0; i < n; ++i) {
    float dh = 0.0f, ss = 1.0f, vs = 1.0f;
    sanitize_hsv_entry(profile.look_data[i * 3 + 0],
                       profile.look_data[i * 3 + 1],
                       profile.look_data[i * 3 + 2], dh, ss, vs);
    out_rgba[i * 4 + 0] = dh;
    out_rgba[i * 4 + 1] = ss;
    out_rgba[i * 4 + 2] = vs;
    out_rgba[i * 4 + 3] = 0.0f;
  }
  return true;
}

bool dng_bake_tone_curve_lut(const DngColorProfile& profile, float out_lut[257]) {
  if (!profile.has_tone_curve || !valid_tone_curve_knots(profile.tone_curve_xy)) {
    return false;
  }
  const size_t n = profile.tone_curve_xy.size() / 2;
  std::vector<double> xs(n), ys(n);
  for (size_t i = 0; i < n; ++i) {
    xs[i] = double(profile.tone_curve_xy[i * 2 + 0]);
    ys[i] = double(profile.tone_curve_xy[i * 2 + 1]);
  }
  // Fritsch-Carlson monotonic cubic Hermite tangents (matches DNG SDK spline).
  std::vector<double> d(n - 1), m(n, 0.0);
  for (size_t i = 0; i + 1 < n; ++i) {
    d[i] = (ys[i + 1] - ys[i]) / (xs[i + 1] - xs[i]);
    if (!f64_is_finite(d[i])) return false;
  }
  m[0] = d[0];
  m[n - 1] = d[n - 2];
  for (size_t i = 1; i + 1 < n; ++i) {
    if (d[i - 1] * d[i] <= 0.0 || std::fabs(d[i - 1]) < 1e-12 || std::fabs(d[i]) < 1e-12) {
      m[i] = 0.0;
    } else {
      const double h0 = xs[i] - xs[i - 1];
      const double h1 = xs[i + 1] - xs[i];
      const double w1 = 2.0 * h1 + h0;
      const double w2 = h1 + 2.0 * h0;
      m[i] = (w1 + w2) / (w1 / d[i - 1] + w2 / d[i]);
      if (!f64_is_finite(m[i])) return false;
    }
  }
  for (size_t i = 0; i + 1 < n; ++i) {
    if (std::fabs(d[i]) < 1e-12) {
      m[i] = 0.0;
      m[i + 1] = 0.0;
    } else {
      const double a = m[i] / d[i];
      const double b = m[i + 1] / d[i];
      const double r = std::hypot(a, b);
      if (!f64_is_finite(r)) return false;
      if (r > 3.0) {
        const double tau = 3.0 / r;
        m[i] = tau * a * d[i];
        m[i + 1] = tau * b * d[i];
      }
    }
  }
  float tmp_lut[257];
  for (int k = 0; k < 257; ++k) {
    const double x = double(k) / 256.0;
    double y = x;
    if (x <= xs.front()) {
      y = ys.front();
    } else if (x >= xs.back()) {
      y = ys.back();
    } else {
      size_t seg = 0;
      while (seg + 1 < n && xs[seg + 1] < x) ++seg;
      const double h = xs[seg + 1] - xs[seg];
      const double t = (x - xs[seg]) / h;
      const double t2 = t * t, t3 = t2 * t;
      const double h00 = 2.0 * t3 - 3.0 * t2 + 1.0;
      const double h10 = t3 - 2.0 * t2 + t;
      const double h01 = -2.0 * t3 + 3.0 * t2;
      const double h11 = t3 - t2;
      y = h00 * ys[seg] + h10 * h * m[seg] + h01 * ys[seg + 1] + h11 * h * m[seg + 1];
    }
    if (!f64_is_finite(y)) return false;
    tmp_lut[k] = float(std::clamp(y, 0.0, 1.0));
  }
  std::memcpy(out_lut, tmp_lut, sizeof(tmp_lut));
  return true;
}

bool dng_frame_solve(const DngColorProfile& profile, const float neutral_in[3],
                     float& out_cct, float& out_tint, float& out_weight1) {
  out_cct = 0.0f;
  out_tint = 0.0f;
  out_weight1 = 0.0f;
  if (!profile.valid || !neutral_in) return false;
  Vec3 neutral{double(neutral_in[0]), double(neutral_in[1]), double(neutral_in[2])};
  double max_entry = 0.0;
  for (double v : neutral) {
    if (!std::isfinite(v)) return false;
    max_entry = std::max(max_entry, v);
  }
  if (!(max_entry > 1e-9)) return false;
  for (double& v : neutral) v = std::max(1e-4, v / max_entry);
  double wx = 0.0, wy = 0.0;
  if (!neutral_to_xy(profile, neutral, wx, wy)) return false;
  const Calibration cal = interpolate(profile, wx, wy);
  out_cct = float(cal.cct);
  out_tint = float(cal.tint);
  out_weight1 = float(cal.weight1);
  return true;
}

bool dng_camera_to_rec2020(const DngColorProfile& profile, const float neutral_in[3],
                           float out_rec2020[9]) {
  if (!profile.valid || !neutral_in) return false;
  // Normalize the neutral to max channel = 1 (scale cancels in the math but
  // keeps the inversion well conditioned).
  Vec3 neutral{double(neutral_in[0]), double(neutral_in[1]), double(neutral_in[2])};
  double max_entry = 0.0;
  for (double v : neutral) {
    if (!std::isfinite(v)) return false;
    max_entry = std::max(max_entry, v);
  }
  if (!(max_entry > 1e-9)) return false;
  for (double& v : neutral) v = std::max(1e-4, v / max_entry);

  Mat3 post;
  if (!camera_to_pcs(profile, neutral, post)) return false;

  // XYZ(D50) -> XYZ(D65) -> linear Rec2020, then pin Rec2020 white to
  // (1,1,1) so float rounding in the published constants can never tint a
  // neutral. The row scaling is uniform to ~1e-4 and therefore colour-safe.
  const Mat3 pcs_to_rec2020 = {
      1.7166511879712674, -0.35567078377639233, -0.25336628137365974,
      -0.66668435183248901, 1.61648123663493919, 0.01576854581391113,
      0.01763985744531078, -0.04277061325780852, 0.94210312123524404};

  // D50 (PCS) -> D65, the white point the Rec2020 primaries are defined on.
  const Mat3 adapt = map_white_matrix(kPcsXy[0], kPcsXy[1], 0.31270, 0.32900);
  Mat3 m = mat_mul(pcs_to_rec2020, mat_mul(adapt, post));
  for (int i = 0; i < 3; ++i) {
    const double row_sum = m[size_t(i * 3)] + m[size_t(i * 3 + 1)] + m[size_t(i * 3 + 2)];
    if (!(std::fabs(row_sum) > 1e-9)) return false;
    for (int j = 0; j < 3; ++j) m[size_t(i * 3 + j)] /= row_sum;
  }
  const double be = double(dng_baseline_scale(profile));
  for (int i = 0; i < 9; ++i) {
    const double v = m[size_t(i)] * be;
    if (!std::isfinite(v)) return false;
    out_rec2020[i] = float(v);
  }
  return true;
}

bool dng_read_tiff_color(const std::string& path, DngColorProfile& out) {
  std::ifstream f(path, std::ios::binary);
  if (!f) return false;
  f.seekg(0, std::ios::end);
  const std::streamoff file_size = f.tellg();
  if (file_size < 8) return false;
  f.seekg(0, std::ios::beg);

  auto read_at = [&](uint64_t off, uint64_t len, std::vector<uint8_t>& dst) -> bool {
    if (off + len > uint64_t(file_size) || len > (64u << 20)) return false;
    dst.assign(size_t(len), 0);
    f.clear();
    f.seekg(std::streamoff(off), std::ios::beg);
    if (!f.read(reinterpret_cast<char*>(dst.data()), std::streamsize(len))) return false;
    return true;
  };

  std::vector<uint8_t> head;
  if (!read_at(0, 8, head)) return false;
  const bool little = head[0] == 'I' && head[1] == 'I';
  const bool big = head[0] == 'M' && head[1] == 'M';
  if (!little && !big) return false;
  auto rd16 = [&](const uint8_t* p) -> uint16_t {
    return little ? uint16_t(p[0] | (p[1] << 8)) : uint16_t((p[0] << 8) | p[1]);
  };
  auto rd32 = [&](const uint8_t* p) -> uint32_t {
    return little ? (uint32_t(p[0]) | (uint32_t(p[1]) << 8) | (uint32_t(p[2]) << 16) | (uint32_t(p[3]) << 24))
                  : (uint32_t(p[0]) << 24) | (uint32_t(p[1]) << 16) | (uint32_t(p[2]) << 8) | uint32_t(p[3]);
  };
  if (rd16(head.data() + 2) != 42) return false;
  const uint32_t ifd0 = rd32(head.data() + 4);
  std::vector<uint8_t> count_block;
  if (!read_at(ifd0, 2, count_block)) return false;
  const uint32_t n_entries = rd16(count_block.data());
  if (n_entries == 0 || n_entries > 4096) return false;
  std::vector<uint8_t> ifd;
  if (!read_at(ifd0 + 2, uint64_t(n_entries) * 12, ifd)) return false;

  std::vector<TiffTag> tags;
  tags.reserve(n_entries);
  for (uint32_t i = 0; i < n_entries; ++i) {
    const uint8_t* e = ifd.data() + uint64_t(i) * 12;
    TiffTag t;
    t.tag = rd16(e);
    t.type = rd16(e + 2);
    t.count = rd32(e + 4);
    const size_t esize = type_size(t.type);
    const bool is_lut_tag = (t.tag == kTagProfileHueSatMapData1 ||
                             t.tag == kTagProfileHueSatMapData2 ||
                             t.tag == kTagProfileLookTableData ||
                             t.tag == kTagProfileToneCurve);
    const uint32_t max_count = is_lut_tag ? (4u << 20) : 4096u;
    if (esize == 0 || t.count > max_count) continue;
    const uint64_t total = uint64_t(esize) * t.count;
    if (total <= 4) {
      t.is_inline = true;
      for (int b = 0; b < 4; ++b) t.inline_raw[b] = e[8 + b];
    } else {
      t.offset = rd32(e + 8);
      // Reject values that cannot fit in the file.
      if (t.offset + total > uint64_t(file_size)) continue;
    }
    tags.push_back(t);
  }

  auto find_tag = [&](uint16_t id) -> const TiffTag* {
    for (const auto& t : tags)
      if (t.tag == id) return &t;
    return nullptr;
  };

  // Reads `n` numeric entries of the tag, converting RATIONAL/SRATIONAL to
  // double. Returns false when the payload is malformed.
  auto read_numbers = [&](const TiffTag& t, size_t want, double* dst) -> bool {
    if (t.count < want) return false;
    const size_t esize = type_size(t.type);
    std::vector<uint8_t> payload;
    const uint8_t* base = t.inline_raw;
    if (!t.is_inline) {
      if (!read_at(t.offset, uint64_t(esize) * want, payload)) return false;
      base = payload.data();
    }
    for (size_t i = 0; i < want; ++i) {
      const uint8_t* p = base + i * esize;
      double v = 0.0;
      switch (t.type) {
        case kTypeShort: v = double(little ? uint16_t(p[0] | (p[1] << 8)) : uint16_t((p[0] << 8) | p[1])); break;
        case kTypeSShort:
          v = double(little ? int16_t(p[0] | (p[1] << 8)) : int16_t((p[0] << 8) | p[1]));
          break;
        case kTypeLong:
        case 13:
          v = double(little ? (uint32_t(p[0]) | (uint32_t(p[1]) << 8) | (uint32_t(p[2]) << 16) | (uint32_t(p[3]) << 24))
                            : (uint32_t(p[0]) << 24) | (uint32_t(p[1]) << 16) | (uint32_t(p[2]) << 8) | uint32_t(p[3]));
          break;
        case kTypeSLong:
          v = double(little ? int32_t(uint32_t(p[0]) | (uint32_t(p[1]) << 8) | (uint32_t(p[2]) << 16) | (uint32_t(p[3]) << 24))
                            : int32_t((uint32_t(p[0]) << 24) | (uint32_t(p[1]) << 16) | (uint32_t(p[2]) << 8) | uint32_t(p[3])));
          break;
        case kTypeRational:
        case kTypeSRational: {
          uint32_t num = 0, den = 0;
          if (little) {
            num = uint32_t(p[0]) | (uint32_t(p[1]) << 8) | (uint32_t(p[2]) << 16) | (uint32_t(p[3]) << 24);
            den = uint32_t(p[4]) | (uint32_t(p[5]) << 8) | (uint32_t(p[6]) << 16) | (uint32_t(p[7]) << 24);
          } else {
            num = (uint32_t(p[0]) << 24) | (uint32_t(p[1]) << 16) | (uint32_t(p[2]) << 8) | uint32_t(p[3]);
            den = (uint32_t(p[4]) << 24) | (uint32_t(p[5]) << 16) | (uint32_t(p[6]) << 8) | uint32_t(p[7]);
          }
          const double n = (t.type == kTypeSRational) ? double(int32_t(num)) : double(num);
          const double d = (t.type == kTypeSRational) ? double(int32_t(den)) : double(den);
          v = (std::fabs(d) > 1e-12) ? n / d : 0.0;
          break;
        }
        case kTypeFloat: {
          uint32_t bits = little
              ? (uint32_t(p[0]) | (uint32_t(p[1]) << 8) | (uint32_t(p[2]) << 16) | (uint32_t(p[3]) << 24))
              : ((uint32_t(p[0]) << 24) | (uint32_t(p[1]) << 16) | (uint32_t(p[2]) << 8) | uint32_t(p[3]));
          if (!f32_bits_finite(bits)) return false;
          float fv = 0.0f;
          std::memcpy(&fv, &bits, sizeof(fv));
          v = double(fv);
          break;
        }
        case kTypeDouble: {
          uint64_t bits = 0;
          if (little) {
            for (int b = 0; b < 8; ++b) bits |= (uint64_t(p[b]) << (8 * b));
          } else {
            for (int b = 0; b < 8; ++b) bits |= (uint64_t(p[b]) << (8 * (7 - b)));
          }
          if (!f64_bits_finite(bits)) return false;
          double dv = 0.0;
          std::memcpy(&dv, &bits, sizeof(dv));
          v = dv;
          break;
        }
        default: return false;
      }
      if (!f64_is_finite(v)) return false;
      // Inline payloads were already byte-swapped into big-endian order above.
      dst[i] = v;
    }
    return true;
  };

  auto read_mat = [&](uint16_t id, float* dst9, bool& any) -> bool {
    const TiffTag* t = find_tag(id);
    if (!t) return false;
    double vals[9] = {0};
    if (!read_numbers(*t, 9, vals)) return false;
    float fvals[9];
    for (int i = 0; i < 9; ++i) {
      fvals[i] = float(vals[i]);
      if (!f32_is_finite(fvals[i])) return false;
    }
    for (int i = 0; i < 9; ++i) dst9[i] = fvals[i];
    any = true;
    return true;
  };

  DngColorProfile prof;
  bool any_cm = false;
  read_mat(kTagColorMatrix1, prof.color_matrix1, any_cm);
  bool has2 = false;
  read_mat(kTagColorMatrix2, prof.color_matrix2, has2);
  if (!any_cm) return false;
  prof.has_dual = has2;

  bool any_fm = false;
  read_mat(kTagForwardMatrix1, prof.forward_matrix1, any_fm);
  bool fm2 = false;
  read_mat(kTagForwardMatrix2, prof.forward_matrix2, fm2);
  prof.has_forward = any_fm;
  prof.has_forward_dual = any_fm && fm2;

  bool any_cc = false;
  read_mat(kTagCameraCalibration1, prof.calibration1, any_cc);
  bool cc2 = false;
  read_mat(kTagCameraCalibration2, prof.calibration2, cc2);
  prof.has_calibration = any_cc;
  if (any_cc && !cc2) {
    for (int i = 0; i < 9; ++i) prof.calibration2[i] = prof.calibration1[i];
  }

  if (const TiffTag* t = find_tag(kTagAnalogBalance)) {
    double v[3] = {1, 1, 1};
    if (read_numbers(*t, 3, v) && v[0] > 0.0 && v[1] > 0.0 && v[2] > 0.0 &&
        f32_is_finite(float(v[0])) && f32_is_finite(float(v[1])) && f32_is_finite(float(v[2]))) {
      for (int i = 0; i < 3; ++i) prof.analog_balance[i] = float(v[i]);
    }
  }
  if (const TiffTag* t = find_tag(kTagAsShotNeutral)) {
    double v[3] = {1, 1, 1};
    if (read_numbers(*t, 3, v) && v[0] > 0.0 && v[1] > 0.0 && v[2] > 0.0 &&
        f32_is_finite(float(v[0])) && f32_is_finite(float(v[1])) && f32_is_finite(float(v[2]))) {
      for (int i = 0; i < 3; ++i) prof.as_shot_neutral[i] = float(v[i]);
      prof.has_as_shot_neutral = true;
    }
  }
  if (const TiffTag* t = find_tag(kTagBaselineExposure)) {
    double v = 0.0;
    if (read_numbers(*t, 1, &v) && f32_is_finite(float(v))) {
      prof.baseline_exposure = float(v);
      prof.has_baseline_exposure = true;
    }
  }
  if (const TiffTag* t = find_tag(kTagBaselineExposureOffset)) {
    double v = 0.0;
    if (read_numbers(*t, 1, &v) && f32_is_finite(float(v))) {
      prof.baseline_exposure_offset = float(v);
      prof.has_baseline_exposure_offset = true;
    }
  }
  if (const TiffTag* t = find_tag(kTagDefaultBlackRender)) {
    double v = 0.0;
    if (read_numbers(*t, 1, &v) && v >= -1e9 && v <= 1e9) {
      prof.default_black_render = int32_t(v);
      prof.has_default_black_render = true;
    }
  }

  // Helper to read float arrays for ProfileHueSatMapData / ProfileLookTableData / ProfileToneCurve.
  auto read_float_vec = [&](const TiffTag& t, size_t want, std::vector<float>& dst) -> bool {
    if (t.type != kTypeFloat || t.count < want || want == 0 || want > (4u << 20)) return false;
    std::vector<uint8_t> payload;
    const uint8_t* base = t.inline_raw;
    if (!t.is_inline) {
      if (!read_at(t.offset, uint64_t(want) * 4u, payload)) return false;
      base = payload.data();
    }
    std::vector<float> tmp(want);
    for (size_t i = 0; i < want; ++i) {
      const uint8_t* p = base + i * 4u;
      uint32_t bits = little
          ? (uint32_t(p[0]) | (uint32_t(p[1]) << 8) | (uint32_t(p[2]) << 16) | (uint32_t(p[3]) << 24))
          : ((uint32_t(p[0]) << 24) | (uint32_t(p[1]) << 16) | (uint32_t(p[2]) << 8) | uint32_t(p[3]));
      if (!f32_bits_finite(bits)) return false;
      float fv = 0.0f;
      std::memcpy(&fv, &bits, sizeof(fv));
      if (!std::isfinite(fv)) return false;
      tmp[i] = fv;
    }
    dst = std::move(tmp);
    return true;
  };

  // DNG 1.4 ProfileHueSatMap (3D HSV LUT, optional dual illuminant)
  if (const TiffTag* td = find_tag(kTagProfileHueSatMapDims)) {
    double dims[3] = {0, 0, 0};
    if (read_numbers(*td, 3, dims) && dims[0] >= 1.0 && dims[1] >= 1.0 && dims[2] >= 1.0 &&
        dims[0] <= 360.0 && dims[1] <= 128.0 && dims[2] <= 128.0) {
      const uint32_t hd = uint32_t(dims[0]), sd = uint32_t(dims[1]), vd = uint32_t(dims[2]);
      const size_t want = size_t(hd) * sd * vd * 3u;
      if (const TiffTag* t1 = find_tag(kTagProfileHueSatMapData1)) {
        if (read_float_vec(*t1, want, prof.hsm_data1)) {
          prof.hsm_dims[0] = hd; prof.hsm_dims[1] = sd; prof.hsm_dims[2] = vd;
          prof.has_hue_sat_map = true;
          if (const TiffTag* t2 = find_tag(kTagProfileHueSatMapData2)) {
            if (read_float_vec(*t2, want, prof.hsm_data2)) prof.has_hue_sat_map_dual = true;
          }
          if (const TiffTag* te = find_tag(kTagProfileHueSatMapEncoding)) {
            double enc = 0.0;
            if (read_numbers(*te, 1, &enc)) prof.hsm_encoding = (int32_t(enc) == 1) ? 1u : 0u;
          }
        }
      }
    }
  }

  // DNG 1.4 ProfileLookTable (3D HSV LUT)
  if (const TiffTag* td = find_tag(kTagProfileLookTableDims)) {
    double dims[3] = {0, 0, 0};
    if (read_numbers(*td, 3, dims) && dims[0] >= 1.0 && dims[1] >= 1.0 && dims[2] >= 1.0 &&
        dims[0] <= 360.0 && dims[1] <= 128.0 && dims[2] <= 128.0) {
      const uint32_t hd = uint32_t(dims[0]), sd = uint32_t(dims[1]), vd = uint32_t(dims[2]);
      const size_t want = size_t(hd) * sd * vd * 3u;
      if (const TiffTag* t1 = find_tag(kTagProfileLookTableData)) {
        if (read_float_vec(*t1, want, prof.look_data)) {
          prof.look_dims[0] = hd; prof.look_dims[1] = sd; prof.look_dims[2] = vd;
          prof.has_look_table = true;
          if (const TiffTag* te = find_tag(kTagProfileLookTableEncoding)) {
            double enc = 0.0;
            if (read_numbers(*te, 1, &enc)) prof.look_encoding = (int32_t(enc) == 1) ? 1u : 0u;
          }
        }
      }
    }
  }

  // DNG 1.4 ProfileToneCurve (pairs of float x, y in [0, 1], strictly increasing x)
  if (const TiffTag* tc = find_tag(kTagProfileToneCurve)) {
    if (tc->count >= 4 && (tc->count & 1u) == 0u && tc->count <= 4096u) {
      std::vector<float> tc_tmp;
      if (read_float_vec(*tc, tc->count, tc_tmp) && valid_tone_curve_knots(tc_tmp)) {
        prof.tone_curve_xy = std::move(tc_tmp);
        prof.has_tone_curve = true;
      }
    }
  }
  if (const TiffTag* t = find_tag(kTagCalibrationIlluminant1)) {
    double v = 0.0;
    if (read_numbers(*t, 1, &v) && v >= -1e9 && v <= 1e9) prof.illuminant1 = int32_t(v);
  }
  if (const TiffTag* t = find_tag(kTagCalibrationIlluminant2)) {
    double v = 0.0;
    if (read_numbers(*t, 1, &v) && v >= -1e9 && v <= 1e9) prof.illuminant2 = int32_t(v);
  } else {
    prof.illuminant2 = prof.illuminant1;
  }
  prof.cct1 = dng_illuminant_cct(prof.illuminant1);
  prof.cct2 = dng_illuminant_cct(prof.illuminant2);
  if (prof.has_dual && (!(prof.cct1 > 0.0f) || !(prof.cct2 > 0.0f))) {
    // Unknown illuminant codes: fall back to the standard A/D65 calibration
    // pair rather than silently collapsing to a single matrix.
    if (!(prof.cct1 > 0.0f)) prof.cct1 = 2856.0f;
    if (!(prof.cct2 > 0.0f)) prof.cct2 = 6504.0f;
  }
  prof.valid = true;
  prof.from_tiff = true;
  out = prof;
  return true;
}

}  // namespace bt
