#pragma once

// P18 Track B — Host-baked monotone & periodic spline LUTs for the Pro Color Engine.
//
// The Metal kernels never evaluate a spline: this TU bakes the four 9-knot
// Fritsch-Carlson monotone cubic tone curves (luma, red, green, blue) and the
// three 8-knot periodic cubic hue curves (hue-vs-hue, hue-vs-sat, hue-vs-luma)
// into a compact 7 x 256 FP32 table (7 KB) that the engine uploads once into a
// shared unified-memory Metal buffer (MTLResourceStorageModeShared) for O(1)
// branchless GPU sampling.
//
// * Monotone cubic Hermite (Fritsch-Carlson): C1 continuous, exact at every
//   knot, and guaranteed zero overshoot / zero inversion on monotone input.
// * Periodic cubic spline: C2 continuous across the 0 deg / 360 deg seam.

#include "core/types.h"

namespace bt {

constexpr int kSplineToneKnots = 9;
constexpr int kSplineHueKnots = 8;
constexpr int kSplineLutSize = 256;

enum SplineLutChannel : int {
  kSplineLutLuma = 0,
  kSplineLutRed = 1,
  kSplineLutGreen = 2,
  kSplineLutBlue = 3,
  kSplineLutHueVsHue = 4,
  kSplineLutHueVsSat = 5,
  kSplineLutHueVsLuma = 6,
};
constexpr int kSplineLutChannels = 7;

// 7 x 256 FP32 = 7168 bytes, uploaded verbatim as one unified-memory buffer.
struct SplineLutTable {
  float data[kSplineLutChannels * kSplineLutSize] = {};
};

// Monotone cubic Hermite evaluation of the 9 uniform knots y[0..8] over the
// normalized domain [0..1]. x > 1 extends along the last knot tangent (the HDR
// shoulder the engine evaluates explicitly), x < 0 clamps to y[0].
float monotone_cubic_eval(const float knots[kSplineToneKnots], float x);

// End-point derivative of the monotone spline at x = 1 (per unit of the
// normalized tone domain): the HDR shoulder slope the kernel uses above 1.0.
float monotone_cubic_end_slope(const float knots[kSplineToneKnots]);

// C2 periodic cubic spline through the 8 uniform knots over a full turn.
// t is normalized hue in [0..1); wraps seamlessly at 0 and 1.
float periodic_cubic_eval(const float knots[kSplineHueKnots], float t);

// Bake the whole 7 x 256 table for the current curves parameters.
void bake_pro_color_lut(const CurvesParams& curves, SplineLutTable& out);

// Identity predicates: the engine skips a stage entirely (bit-exact parity
// with the op disabled) whenever its parameters still hold the neutral default.
bool curves_luma_identity(const CurvesParams& curves);   // luma array == identity ramp
bool curves_rgb_identity(const CurvesParams& curves);    // red/green/blue == identity ramp
bool curves_tone_identity(const CurvesParams& curves);   // luma + red/green/blue == identity ramp
bool curves_hue_default(const CurvesParams& curves);     // hue_vs_hue=0, hue_vs_sat=1, hue_vs_luma=0

}  // namespace bt
