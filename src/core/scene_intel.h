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

struct MatchLookReport {
  bool ok = false;
  std::string error;
  float impact = 1.0f;
  float pre_de2000 = 0.0f;
  float post_de2000 = 0.0f;
  float reduction_pct = 0.0f;
  double solve_ms = 0.0f;
};

// Parallel Apple Silicon shoot culling (embedded previews + Vision ANE eye/face + focus + 256-bin histogram).
std::vector<CullResult> cull_images(const std::vector<std::string>& paths, double& out_total_ms);

// Formats culling results as machine-readable JSON (ranked best-first).
std::string format_cull_json(const std::vector<CullResult>& results, double total_ms);

// Solves an editable Match Look fit from 1+ reference images onto target_path,
// emitting ONLY standard inspectable IOPs (exposure, toneequal, colorbalancergb, colorequal, agx).
bool solve_match_look(const std::vector<std::string>& ref_paths,
                      const std::string& target_path,
                      float impact,
                      PipeState& out_state,
                      MatchLookReport& out_report);

// Solves a clean zero-click auto-grade directly into editable IOPs.
bool solve_auto_grade(const std::string& target_path,
                      float impact,
                      PipeState& out_state,
                      MatchLookReport& out_report);

}  // namespace bt
