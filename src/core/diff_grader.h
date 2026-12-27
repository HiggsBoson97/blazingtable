#pragma once

/// P19 Track C — deterministic Metal FP32 differentiable inverse-grading solver.
///
/// Fits human-editable `.btgrade` op parameters (exposure, temperature,
/// colorbalancergb, curves, colorslice, skinuniformity) against a reference /
/// shoot-anchor frame on a compact analysis pyramid. The output is ALWAYS pure
/// declarative ops (`{"ops":[...]}`) accepted verbatim by `render --edit-json`
/// and `.btgrade`; no opaque black-box LUT is ever produced.
///
/// The forward model is the engine's own scene-linear math, the loss is a
/// skin-weighted Oklab squared error, the reported metric is CIEDE2000 on the
/// real rendered frames, and the optimizer is a deterministic projected L-BFGS
/// schedule (no RNG, no wall-clock-dependent branching), so repeated runs on
/// the same inputs emit bit-identical ops.

#include "core/types.h"

#include <cstdint>
#include <string>
#include <vector>

namespace bt {

constexpr int32_t kInverseGradeParamCount = 19;

struct InverseGradeOptions {
  std::string source_path;                   // RAW or RGB source frame (read-only)
  std::vector<std::string> reference_paths;  // reference / anchor frame(s), averaged
  float skin_weight = 0.5f;                  // weight of the skin-tone loss term [0..1]
  uint32_t analysis_long_edge = 256;         // analysis pyramid long edge in px [128..512]
  int32_t max_iters = 48;                    // bounded projected L-BFGS schedule length [1..128]
  bool solve_curves = true;                  // curves.luma (3 basis weights)
  bool solve_temperature = true;             // temperature red/blue ratio (RAW only)
  bool solve_colorslice = true;              // colorslice hue/sat/luma/density shifts
  bool solve_skinuniformity = true;          // skinuniformity hue/chroma/luma uniformity
};

struct InverseGradeResult {
  bool ok = false;
  std::string error;
  /// The solved grade as the ONE declarative contract: `{"ops":[...]}`.
  std::string ops_json;
  /// Lowered from ops_json through the shared catalog lowering (single source of truth).
  PipeState solved_state;
  int32_t iters = 0;
  double solve_ms = 0.0;
  uint32_t analysis_w = 0;
  uint32_t analysis_h = 0;
  uint32_t skin_pixels = 0;
  /// CIEDE2000 on the REAL rendered frames at analysis resolution.
  float before_de00 = 0.0f;      // source with no grade vs reference
  float before_skin_de00 = 0.0f; // skin-gated mean, no grade
  float after_de00 = 0.0f;       // source with the solved ops vs reference
  float skin_de00 = 0.0f;        // skin-gated mean, solved ops
  float solved_params[kInverseGradeParamCount] = {};
  bool temperature_solved = false;  // false for RGB sources / dual-illuminant DNGs
  std::string note;                 // honest diagnostics about disabled coordinates
  RawImageInfo source_info;         // decoded source identity for .btgrade metadata
};

/// Runs the inverse-grade solve. Returns false with `err` set on invalid input
/// or Metal failure; never emits non-finite numbers.
bool solve_inverse_grade(const InverseGradeOptions& opts,
                         InverseGradeResult& out,
                         std::string& err);

}  // namespace bt
