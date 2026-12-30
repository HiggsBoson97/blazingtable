/// P28-B6a — portable C++20 inverse-grade entry points for headless Linux.
///
/// WHAT CANNOT RUN HERE, AND IS NEVER FAKED: the differentiable inverse-grading solver.
/// `solve_inverse_grade` optimizes 19 human-editable `.btgrade` coordinates against a
/// reference frame through the engine's own scene-linear forward model plus a
/// skin-weighted Oklab loss and a deterministic projected L-BFGS schedule. The Apple
/// solver drives that forward model on the Metal 4 FP32 pipeline; no equivalent HIP
/// forward/backward pass exists in this build, and a host reimplementation would be a
/// DIFFERENT forward model whose solved ops would not match the renderer.
///
/// So this translation unit fails loud with a typed error, leaves `ops_json` empty and
/// every solved parameter at zero, and never publishes a solved grade, a metric or a
/// note that would imply a solve happened.

#include "core/diff_grader.h"

#include <string>

namespace bt {

bool solve_inverse_grade(const InverseGradeOptions& opts,
                         InverseGradeResult& out,
                         std::string& err) {
  out = InverseGradeResult();
  out.ok = false;
  out.iters = 0;
  out.solve_ms = 0.0;
  out.analysis_w = 0;
  out.analysis_h = 0;
  out.skin_pixels = 0;
  out.before_de00 = 0.0f;
  out.before_skin_de00 = 0.0f;
  out.after_de00 = 0.0f;
  out.skin_de00 = 0.0f;
  out.temperature_solved = false;
  out.ops_json.clear();
  const std::string why =
      "INVERSE_GRADE_UNSUPPORTED_ON_LINUX: the inverse-grade solver optimizes the 19 editable "
      "grade coordinates against the engine's own scene-linear forward model on the GPU, and "
      "this build has no differentiable forward/backward pass to optimize through. Nothing was "
      "solved: no ops were emitted, no de00 metric was measured — zero solved parameters invented";
  out.error = why + " (source='" + opts.source_path + "', references=" +
              std::to_string(opts.reference_paths.size()) + ", max_iters=" +
              std::to_string(opts.max_iters) + ", analysis_long_edge=" +
              std::to_string(opts.analysis_long_edge) + ")";
  out.note = out.error;
  err = out.error;
  return false;
}

}  // namespace bt
