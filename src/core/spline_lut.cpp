// P18 Track B — Spline LUT baking (Fritsch-Carlson monotone cubic + periodic cubic).

#include "core/spline_lut.h"

#include <algorithm>
#include <cmath>

namespace bt {
namespace {

constexpr double kPi = 3.14159265358979323846;
constexpr float kToneStep = 1.0f / float(kSplineToneKnots - 1);   // uniform knot spacing over [0..1]

// Fritsch-Carlson monotone cubic Hermite tangents (guaranteed C1, no overshoot,
// no new extrema: knot values are interpolated exactly and a monotone knot
// sequence stays monotone everywhere between the knots).
void monotone_tangents(const float y[kSplineToneKnots], float m[kSplineToneKnots]) {
  float d[kSplineToneKnots - 1];
  for (int i = 0; i < kSplineToneKnots - 1; ++i) d[i] = (y[i + 1] - y[i]) / kToneStep;
  m[0] = d[0];
  m[kSplineToneKnots - 1] = d[kSplineToneKnots - 2];
  for (int i = 1; i < kSplineToneKnots - 1; ++i) {
    // A local extremum keeps a horizontal tangent: otherwise the cubic would
    // leave the knot interval and overshoot the neighbouring knot.
    m[i] = (d[i - 1] * d[i] <= 0.0f) ? 0.0f : (0.5f * (d[i - 1] + d[i]));
  }
  for (int i = 0; i < kSplineToneKnots - 1; ++i) {
    if (d[i] == 0.0f) { m[i] = 0.0f; m[i + 1] = 0.0f; continue; }
    const float a = m[i] / d[i];
    const float b = m[i + 1] / d[i];
    const float s = a * a + b * b;
    if (s > 9.0f) {
      const float tau = 3.0f / std::sqrt(s);
      m[i] = tau * a * d[i];
      m[i + 1] = tau * b * d[i];
    }
  }
}

float hermite_segment(const float y[kSplineToneKnots], const float m[kSplineToneKnots], int k, float t) {
  const float t2 = t * t;
  const float t3 = t2 * t;
  const float h00 = 2.0f * t3 - 3.0f * t2 + 1.0f;
  const float h10 = t3 - 2.0f * t2 + t;
  const float h01 = -2.0f * t3 + 3.0f * t2;
  const float h11 = t3 - t2;
  return h00 * y[k] + h10 * kToneStep * m[k] + h01 * y[k + 1] + h11 * kToneStep * m[k + 1];
}

// Solves the cyclic tridiagonal system of the C2 periodic cubic spline through
// the 8 uniform knots:  M[i-1] + 4 M[i] + M[i+1] = 6/h^2 (y[i-1] - 2 y[i] + y[i+1]).
void periodic_second_derivatives(const float y[kSplineHueKnots], double M[kSplineHueKnots]) {
  const int n = kSplineHueKnots;
  const double h = 2.0 * kPi / double(n);
  double A[kSplineHueKnots][kSplineHueKnots + 1] = {};
  for (int i = 0; i < n; ++i) {
    A[i][(i + n - 1) % n] = 1.0;
    A[i][i] = 4.0;
    A[i][(i + 1) % n] = 1.0;
    A[i][n] = (6.0 / (h * h)) * (double(y[(i + n - 1) % n]) - 2.0 * double(y[i]) + double(y[(i + 1) % n]));
  }
  for (int col = 0; col < n; ++col) {
    int piv = col;
    for (int r = col + 1; r < n; ++r)
      if (std::fabs(A[r][col]) > std::fabs(A[piv][col])) piv = r;
    if (piv != col)
      for (int c = col; c <= n; ++c) std::swap(A[col][c], A[piv][c]);
    const double diag = A[col][col];
    if (std::fabs(diag) < 1e-12) { for (int i = 0; i < n; ++i) M[i] = 0.0; return; }
    for (int r = 0; r < n; ++r) {
      if (r == col) continue;
      const double f = A[r][col] / diag;
      if (f == 0.0) continue;
      for (int c = col; c <= n; ++c) A[r][c] -= f * A[col][c];
    }
  }
  for (int i = 0; i < n; ++i) M[i] = A[i][n] / A[i][i];
}

float periodic_segment(const float y[kSplineHueKnots], const double M[kSplineHueKnots], int i, float tt) {
  const int n = kSplineHueKnots;
  const double h = 2.0 * kPi / double(n);
  const int j = (i + 1) % n;
  const double t = double(tt);
  const double v = M[i] * h * h * (1.0 - t) * (1.0 - t) * (1.0 - t) / 6.0 +
                   M[j] * h * h * t * t * t / 6.0 +
                   (double(y[i]) - M[i] * h * h / 6.0) * (1.0 - t) +
                   (double(y[j]) - M[j] * h * h / 6.0) * t;
  return float(v);
}

}  // namespace

float monotone_cubic_eval(const float knots[kSplineToneKnots], float x) {
  float m[kSplineToneKnots];
  monotone_tangents(knots, m);
  if (!(x > 0.0f)) return knots[0];
  if (x >= 1.0f) return knots[kSplineToneKnots - 1] + m[kSplineToneKnots - 1] * (x - 1.0f);
  const float u = x * float(kSplineToneKnots - 1);
  int k = int(std::floor(u));
  if (k < 0) k = 0;
  if (k > kSplineToneKnots - 2) k = kSplineToneKnots - 2;
  return hermite_segment(knots, m, k, u - float(k));
}

float monotone_cubic_end_slope(const float knots[kSplineToneKnots]) {
  float m[kSplineToneKnots];
  monotone_tangents(knots, m);
  return m[kSplineToneKnots - 1];
}

float periodic_cubic_eval(const float knots[kSplineHueKnots], float t) {
  double M[kSplineHueKnots];
  periodic_second_derivatives(knots, M);
  t = t - std::floor(t);
  const float u = t * float(kSplineHueKnots);
  int i = int(std::floor(u));
  if (i < 0) i = 0;
  if (i > kSplineHueKnots - 1) i = kSplineHueKnots - 1;
  return periodic_segment(knots, M, i, u - float(i));
}

void bake_pro_color_lut(const CurvesParams& curves, SplineLutTable& out) {
  const float* tone[4] = {curves.luma, curves.red, curves.green, curves.blue};
  for (int ch = 0; ch < 4; ++ch) {
    float m[kSplineToneKnots];
    monotone_tangents(tone[ch], m);
    for (int i = 0; i < kSplineLutSize; ++i) {
      const float x = float(i) / float(kSplineLutSize - 1);
      const float u = x * float(kSplineToneKnots - 1);
      int k = int(std::floor(u));
      if (k > kSplineToneKnots - 2) k = kSplineToneKnots - 2;
      out.data[ch * kSplineLutSize + i] = hermite_segment(tone[ch], m, k, u - float(k));
    }
  }
  const float* hue[3] = {curves.hue_vs_hue, curves.hue_vs_sat, curves.hue_vs_luma};
  for (int ch = 0; ch < 3; ++ch) {
    double M[kSplineHueKnots];
    periodic_second_derivatives(hue[ch], M);
    for (int i = 0; i < kSplineLutSize; ++i) {
      // Periodic sample grid: entry i is the curve at hue i/256 of a full turn,
      // so the kernel wraps by masking the table index (seamless 0/360 deg).
      const float t = float(i) / float(kSplineLutSize);
      const float u = t * float(kSplineHueKnots);
      int k = int(std::floor(u));
      if (k < 0) k = 0;
      if (k > kSplineHueKnots - 1) k = kSplineHueKnots - 1;
      out.data[(4 + ch) * kSplineLutSize + i] = periodic_segment(hue[ch], M, k, u - float(k));
    }
  }
}

bool curves_luma_identity(const CurvesParams& c) {
  for (int i = 0; i < kSplineToneKnots; ++i) {
    if (c.luma[i] != float(i) / float(kSplineToneKnots - 1)) return false;
  }
  return true;
}

bool curves_tone_identity(const CurvesParams& c) {
  return curves_luma_identity(c) && curves_rgb_identity(c);
}

bool curves_rgb_identity(const CurvesParams& c) {
  for (int i = 0; i < kSplineToneKnots; ++i) {
    const float identity = float(i) / float(kSplineToneKnots - 1);
    if (c.red[i] != identity || c.green[i] != identity || c.blue[i] != identity) return false;
  }
  return true;
}

bool curves_hue_default(const CurvesParams& c) {
  for (int i = 0; i < kSplineHueKnots; ++i) {
    if (c.hue_vs_hue[i] != 0.0f || c.hue_vs_sat[i] != 1.0f || c.hue_vs_luma[i] != 0.0f) return false;
  }
  return true;
}

}  // namespace bt
