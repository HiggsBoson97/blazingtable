#pragma once

// Blazingtable — P21 Wave 1: decisional crop candidates, curated styles and
// smart-pipeline auto-triggers (pure C++17, zero ObjC/Metal/CoreML).
//
// Three deterministic helpers the decisional model and the CLI share:
//   1. a 3–5 candidate crop + horizon-straighten generator that is always
//      inside [0,1] and never exposes black corners (inscribed safe rect),
//   2. the Jev 'choice' question builders that embed an image asset slot in each
//      option's criteria and pin an explicit "none" escape option — the measured
//      Step 0 fix for the last-position / state-only bias (18/18 vs 7/18),
//   3. the 8-style curated parametric library (only real catalog ops/params),
//      the P19 'blazingtable match' handoff plan, and the smart-pipeline
//      auto-trigger evaluator whose denoise gate is ISO/noise telemetry driven
//      (denoise noul is flat 0.13–0.17 across ISO 320–25,600 on 512 px thumbs).
//
// Nothing here reads or writes a file; every output is a pure function of the input.

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace bt {

inline constexpr float kHorizonMinAngleDeg = -15.0f;
inline constexpr float kHorizonMaxAngleDeg = 15.0f;
inline constexpr float kHorizonDeadbandDeg = 0.4f;

// Normalized crop rectangle in source (upright) coordinates. The engine's crop
// op stores cx/cy = left/top and cw/ch = right/bottom, never width/height.
struct CropRect {
  float x0 = 0.0f;
  float y0 = 0.0f;
  float x1 = 1.0f;
  float y1 = 1.0f;
};

float crop_rect_width(const CropRect& r);
float crop_rect_height(const CropRect& r);
bool crop_rect_valid(const CropRect& r);

struct CropCandidateRequest {
  int image_w = 0;
  int image_h = 0;
  bool has_subject_box = false;
  float subject_box[4] = {0.0f, 0.0f, 0.0f, 0.0f};  // x, y, w, h normalized [0,1]
  std::vector<std::array<float, 4>> face_boxes;    // x, y, w, h normalized [0,1]
  float horizon_angle_deg = 0.0f;
};

struct CropCandidate {
  std::string id;                 // original_leveled, rule_of_thirds_subject, ...
  std::string label;              // human label
  CropRect rect;                  // normalized [0,1], always valid
  std::string aspect;             // "3:2", "16:9", "4:5", ...
  float aspect_ratio = 0.0f;      // pixel w/h of the candidate rect
  float safe_margin_score = 0.0f; // 0..1 focus containment + margin quality
  bool horizon_straightened = false;
  float applied_angle_deg = 0.0f; // counter-rotation applied by the leveling
  std::string rationale;          // geometry rationale
  std::string crop_op_json;       // {"op":"crop","enabled":true,"params":{...}}
};

// Detected horizon tilt -> bounded counter-rotation in [-15, 15] deg (0 inside
// the 0.4 deg deadband). Never returns NaN/Inf.
float horizon_straighten_correction_deg(float horizon_angle_deg);

// 3–5 distinct, strictly valid candidates inside [0,1]. Empty only when the
// image dimensions are not positive.
std::vector<CropCandidate> generate_crop_candidates(const CropCandidateRequest& req);
bool crop_candidates_all_valid(const std::vector<CropCandidate>& candidates);

std::string crop_op_json_for_rect(const CropRect& rect);
std::string crop_option_image_asset(const std::string& frame_id, const std::string& option_id);

// Jev 'choice' question for the crop candidates: every option carries an
// embedded image asset slot in criteria, a "none" escape option is pinned last,
// and the real options are deterministically rotated to defeat position bias.
std::string build_crop_choice_question_json(const std::string& frame_id,
                                            const std::string& question_id,
                                            const std::vector<CropCandidate>& candidates,
                                            bool include_asset_slots = true);

// ---------------------------------------------------------------------------
// Curated parametric style library (8 styles, real catalog ops/params only).
// ---------------------------------------------------------------------------

struct CuratedStyle {
  std::string slug;                  // "clean-natural", ...
  std::string name;                  // "Clean Natural"
  std::string description;           // one-line intent
  std::vector<std::string> scene_tags;  // portrait|landscape|golden|night|bw|editorial
  float match_skin_weight = 0.35f;   // P19 match --skin-weight handoff
  bool match_normalize_temperature = true;
  std::string ops_array_json;        // "[{...}, ...]" declarative op array
};

const std::vector<CuratedStyle>& curated_styles();
const CuratedStyle* find_curated_style(const std::string& slug);

// Jev 'choice' question over the 8 styles with embedded preview asset slots and
// the "none" escape option pinned last. Optional scene-tag hints only reorder
// the real options (deterministically); "none" always stays last.
std::string build_style_choice_question_json(const std::string& frame_id,
                                             const std::string& question_id,
                                             const std::vector<std::string>& scene_tags_hint = {});

// Deterministic P19 'blazingtable match' handoff: the chosen style's ops array
// as the ONE declarative contract plus optional WB/exposure normalization flags.
struct AdaptiveStylePlan {
  std::string chosen_style_slug;      // "" when the operator escaped as "none"
  std::string chosen_style_name;
  bool escaped_none = false;
  std::string ops_array_json;         // "[]" when escaped
  std::string edit_spec_json;         // {"ops":[...]} accepted by --edit-json / .btgrade
  bool normalize_wb = true;
  bool normalize_exposure = true;
  std::string source;
  std::vector<std::string> references;
  std::vector<std::string> match_flags;  // flags after 'blazingtable match --source ...'
  std::string rationale;
};

AdaptiveStylePlan plan_adaptive_style(const std::string& choice,
                                      const std::string& source,
                                      const std::vector<std::string>& references = {},
                                      const std::vector<std::string>& scene_tags_hint = {});

// ---------------------------------------------------------------------------
// Smart pipeline auto-triggers.
// ---------------------------------------------------------------------------

struct AutoTriggerInput {
  int32_t iso = 0;
  float mean_luma = 0.0f;          // 0..1; 0 == unknown
  float clip_hi_pct = 0.0f;        // percent clipped at white
  float clip_lo_pct = 0.0f;        // percent crushed at black
  bool has_subject_box = false;
  float subject_box[4] = {0.0f, 0.0f, 0.0f, 0.0f};  // x, y, w, h normalized
  float horizon_angle_deg = 0.0f;
  bool has_decisional = false;
  float denoise_noul = 0.0f;
  float hiclip_noul = 0.0f;
  float under_noul = 0.0f;
  float blur_noul = 0.0f;
};

struct AutoTriggerPlan {
  bool ansel_raw_denoise = false;
  float ansel_raw_denoise_strength = 0.0f;
  bool highlight_recovery = false;
  float highlight_recovery_ev = 0.0f;
  bool subject_lift = false;
  float subject_lift_ev = 0.0f;
  bool horizon_straighten = false;
  float horizon_straighten_deg = 0.0f;
  std::vector<std::string> reasons;
  std::string ops_array_json;
  std::string edit_spec_json;
};

AutoTriggerPlan evaluate_auto_triggers(const AutoTriggerInput& in);

}  // namespace bt
