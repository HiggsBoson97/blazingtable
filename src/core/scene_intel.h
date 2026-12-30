#pragma once

#include "core/cull_policy.h"
#include "core/types.h"
#include <cstdint>
#include <functional>
#include <map>
#include <string>
#include <vector>

namespace bt {

struct CullResult {
  std::string path;
  bool ok = false;
  std::string error;
  uint32_t thumb_w = 0;
  uint32_t thumb_h = 0;
  double ms = 0.0;      // per-item work time (cpu_ms when measured, else wall_ms)
  double cpu_ms = 0.0;  // per-item CLOCK_THREAD_CPUTIME_ID (never the batch wall time)
  double wall_ms = 0.0; // per-item elapsed wall time
  std::string burst_id; // burst grouping (>= 2.0 s gap starts a new burst)
  /// Preview decode backend. macOS: "imageio-rgb" (Media Engine / ImageIO thumbnail, the
  /// only path culling uses). Linux (P28-B2): "libraw-thumb" for a RAW's embedded preview
  /// and "turbojpeg-jpeg" for a plain JPEG. "failed" when no preview could be decoded.
  std::string backend = "failed";

  // Focus & Vision ANE Face/Eye telemetry
  float raw_sharpness = 0.0f;     // continuous RMS Laplacian (no 0..100 saturation)
  float focus_sharpness = 0.0f;   // 0..100 asymptotic map of raw_sharpness
  int32_t face_count = 0;
  bool eyes_open = true;
  float min_eye_aspect_ratio = 1.0f;
  int32_t eyes_detected_count = 0;
  int32_t eyes_closed_count = 0;
  float eye_closed_confidence = 0.0f;  // 0 (open) .. 1 (clearly closed)

  /// P21 decisional telemetry: the deterministic state packet the cull policy and
  /// the hs-decide-1-flash helper both read. Unknown values stay at their sentinel
  /// (0 / false) instead of a guess.
  double timestamp_sec = 0.0;      // EXIF capture epoch seconds; 0 == unknown
  uint64_t dhash_64 = 0;           // 9x8 grayscale difference hash, one bit per pair
  bool has_dhash = false;
  int32_t iso = 0;                 // EXIF ISO speed; 0 == not present
  bool has_subject_box = false;
  float subject_box[4] = {0.0f, 0.0f, 0.0f, 0.0f};  // x, y, w, h normalized [0,1]
  float horizon_angle_deg = 0.0f;  // Vision horizon tilt, bounded [-45, 45]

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
  std::vector<std::string> reject_reasons;  // hard rejects only
  std::vector<std::string> suspect_reasons; // review-only (e.g. closed_eyes_suspect)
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

/// P28-B2 Linux/portable cull (scene_intel_linux.cpp): the same parallel decode, burst
/// grouping, Laplacian focus, 256-bin histogram, dHash and composite score, driven by
/// the LibRaw preview instead of ImageIO. The Vision-only fields (`face_count`,
/// `eyes_open`, `eyes_detected_count`, `eyes_closed_count`, `eye_closed_confidence`,
/// `min_eye_aspect_ratio`, `has_subject_box`, `horizon_angle_deg`) stay at their
/// unknown sentinels — no Linux face/eye/horizon model exists, so none are invented.
/// `solve_match_look` / `solve_auto_grade` need the GPU inverse-grade solver and fail
/// loud on Linux until the HIP engine lands.
///
/// Parallel Apple Silicon shoot culling (embedded previews + Vision ANE eye/face + focus + 256-bin histogram).
/// Decodes each frame once, fills `burst_id` from capture timestamps and returns the
/// results ranked by `cull_score` (descending).
std::vector<CullResult> cull_images(const std::vector<std::string>& paths, double& out_total_ms);

/// P21 Wave 3: streaming cull options. A default-constructed value is exactly the
/// legacy `cull_images` behaviour (no thumbnail, no callback).
struct CullStreamOptions {
  /// Long side the caller wants each frame's JPEG thumbnail at; 0 = encode none.
  /// The thumbnail is encoded from the SAME decoded preview `analyze_one_cull`
  /// already holds, so a cull never opens the RAW twice and never re-decodes it.
  uint32_t thumb_long_side = 0;
  /// Called once per frame, on the worker that finished it, as soon as its telemetry
  /// is ready (so it must be thread-safe). `orig_index` is the frame's position in
  /// `paths`; `thumb_long_side` is the long edge the JPEG actually carries (never
  /// larger than the preview the frame was decoded at). `res.burst_id` is still
  /// empty here: burst grouping needs every frame's timestamp, so it runs once all
  /// frames finished.
  std::function<void(size_t orig_index, const CullResult& res, std::string thumb_b64,
                     uint32_t thumb_long_side)> on_ready;
};

/// P21 Wave 3: same parallel decode + Vision telemetry as `cull_images`, plus a
/// per-frame `on_ready` hand-off (and optional single-decode JPEG thumbnail) so a
/// consumer can start judging frame 0 while frame 1 is still being decoded.
std::vector<CullResult> cull_images_streaming(const std::vector<std::string>& paths,
                                              const CullStreamOptions& opts,
                                              double& out_total_ms);

// Formats culling results as machine-readable JSON (ranked best-first).
std::string format_cull_json(const std::vector<CullResult>& results, double total_ms);

/// P21: per-frame extras the CLI appends to a cull report item. Each field is a
/// ready JSON value ("" == omitted), so the emitter never re-parses them.
struct CullFrameExtras {
  bool has_decisional = false;
  float keeper_score_1_10 = 0.0f;
  float blur_noul = 0.0f;
  float under_noul = 0.0f;
  float hiclip_noul = 0.0f;
  float denoise_noul = 0.0f;
  std::string crop_candidates_json;  // "[{...}]" JSON array text, "" == omitted
  std::string auto_triggers_json;    // "{...}" JSON object text, "" == omitted
  std::string style_suggest_json;    // "{...}" JSON object text, "" == omitted
};

/// P21 Wave 3: additive throughput telemetry of the cull pipeline. Every value is
/// measured, never estimated; `mode` names the staging that actually ran.
struct CullPipelineStats {
  std::string mode = "telemetry_only";  // "pipelined" | "serial" | "telemetry_only"
  double telemetry_ms = 0.0;            // decode + Vision telemetry phase
  double model_start_ms = 0.0;          // cold hs-decide-1-flash load/quantize
  double infer_total_ms = 0.0;          // sum of the per-frame helper round-trips
  double wall_ms = 0.0;                 // whole cull work, telemetry + model + infer
};

/// P21: the single cull report = the legacy telemetry items merged with the
/// decisions from bt::evaluate_cull_policy (burst winner, flag, stars, colour
/// label, unresolved review, reasons, review notes). One emitter owns both halves
/// so the legacy keys and the decisional keys can never disagree.
std::string format_cull_report_json(const std::vector<CullResult>& results,
                                    double total_ms,
                                    const std::vector<CullDecisionOutput>& decisions,
                                    const CullPolicyOptions& opts,
                                    const std::map<std::string, CullFrameExtras>& extras_by_path,
                                    const CullPipelineStats* pipeline = nullptr);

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
