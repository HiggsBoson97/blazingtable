#pragma once

#include "core/types.h"
#include <string>
#include <vector>

namespace bt {

struct CullResult {
  std::string path;
  bool ok = false;
  std::string error;
  uint32_t thumb_w = 0;
  uint32_t thumb_h = 0;
  double ms = 0.0;

  // Focus & Vision ANE Face/Eye telemetry
  float focus_sharpness = 0.0f;  // 0..100 (eye-ROI weighted when faces exist)
  int32_t face_count = 0;
  bool eyes_open = true;
  float min_eye_aspect_ratio = 1.0f;

  // 256-bin exposure / WB telemetry
  float mean_luma = 0.0f;
  float p05_luma = 0.0f;
  float p50_luma = 0.0f;
  float p95_luma = 0.0f;
  float clip_hi_pct = 0.0f;
  float clip_lo_pct = 0.0f;
  float dynamic_range_stops = 0.0f;
  float suggested_ev = 0.0f;
  float suggested_wb_r = 1.0f;
  float suggested_wb_b = 1.0f;

  // Composite ranking
  float cull_score = 0.0f;  // 0..100
  std::string pick_flag = "review";  // "pick" | "review" | "reject"
  std::vector<std::string> reject_reasons;
};

struct MatchLookOptions {
  float impact = 1.0f;
  bool group_normalize = true;  // exposure + white balance
  bool group_tone = true;       // toneequal + global contrast
  bool group_color = true;      // global saturation + 3-way tint + residual colorequal
  bool force_match = false;     // bypass low-scene-similarity attenuation
};

struct MatchLookReport {
  bool ok = false;
  std::string error;
  float impact = 1.0f;
  float pre_de2000 = 0.0f;
  float post_de2000 = 0.0f;
  float reduction_pct = 0.0f;
  float scene_similarity = 1.0f;
  bool low_similarity_attenuated = false;
  float effective_color_scale = 1.0f;
  float solver_renderer_drift_de = 0.0f;
  std::string groups = "normalize,tone,color";
  double solve_ms = 0.0f;
};

#ifdef __OBJC__
class MetalEngine;
#else
class MetalEngine;
#endif

// Parallel Apple Silicon shoot culling (embedded previews + Vision ANE eye/face + focus + 256-bin histogram).
std::vector<CullResult> cull_images(const std::vector<std::string>& paths, double& out_total_ms);

// Formats culling results as machine-readable JSON (ranked best-first).
std::string format_cull_json(const std::vector<CullResult>& results, double total_ms);

// Zero-drift Metal-native Match Look solver: optimizes directly against the real Metal 4 FP32 pipeline
// into strict single-home inspectable IOPs (exposure, channelmixerrgb, toneequal, colorbalancergb, colorequal, neutral agx).
bool solve_match_look(const std::vector<std::string>& ref_paths,
                      const std::string& target_path,
                      const MatchLookOptions& opts,
                      PipeState& out_state,
                      MatchLookReport& out_report,
                      MetalEngine* engine_opt = nullptr);

// Backward-compatible overload
inline bool solve_match_look(const std::vector<std::string>& ref_paths,
                             const std::string& target_path,
                             float impact,
                             PipeState& out_state,
                             MatchLookReport& out_report) {
  MatchLookOptions opts;
  opts.impact = impact;
  return solve_match_look(ref_paths, target_path, opts, out_state, out_report, nullptr);
}

// Solves a clean zero-click auto-grade directly into editable IOPs.
bool solve_auto_grade(const std::string& target_path,
                      float impact,
                      PipeState& out_state,
                      MatchLookReport& out_report);

}  // namespace bt
