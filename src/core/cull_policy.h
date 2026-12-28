#pragma once

/// Blazingtable — P21 Wave 1: decisional culling policy (pure C++17, zero ObjC/Metal).
//
/// Owns the deterministic half of decisional culling so it can be unit-proven
/// without CoreML, Metal or a live Jev endpoint:
///   * perceptual-hash (dHash) + timestamp burst clustering,
///   * the hybrid telemetry/decisional composite scorer (honest decision_mode),
///   * Jev threshold routing with the measured hs-decide-1-flash (MLX Q8)
///     unresolved band [0.35, 0.65] and the near-uniform burst tie-break,
///   * strictness presets whose pick/reject rates move monotonically,
///   * the strictly validated cull-to-target (10..60 %) non-destructive selector,
///   * the 'blazingtable cull --json' policy report.
//
/// A frame is NEVER discarded before the decisional model sees it: telemetry
/// enriches the state packet and breaks unresolved ties, it never prunes upstream.

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace bt {

enum class CullStrictness { Lenient, Moderate, Strict, Extreme };

/// Measured on hs-decide-1-flash (MLX Q8): a noul head inside this band carries no
/// usable yes/no signal, so the frame routes to user review instead of a verdict.
inline constexpr float kCullNoulBandLow = 0.35f;
inline constexpr float kCullNoulBandHigh = 0.65f;

inline constexpr int kCullTargetMinPct = 10;
inline constexpr int kCullTargetMaxPct = 60;

inline constexpr double kCullBurstGapSec = 2.5;
inline constexpr double kCullBurstHashWindowSec = 10.0;
inline constexpr int kCullBurstHammingMax = 10;

/// Strict parser: exactly "lenient" | "moderate" | "strict" | "extreme".
bool parse_cull_strictness(const std::string& text, CullStrictness& out);
const char* cull_strictness_name(CullStrictness strictness);

/// Strict parser for cull-to-target: exactly the integer percent 10..60.
bool parse_cull_target_pct(const std::string& text, int& out_pct, std::string& err);
bool validate_cull_target_pct(int pct, std::string& err);

struct CullTelemetryInput {
  std::string path;
  double timestamp_sec = 0.0;  // capture time; 0 == unknown
  uint64_t dhash_64 = 0;       // 64-bit difference hash (row of left>right comparisons)
  bool has_dhash = false;
  float raw_sharpness = 0.0f;  // continuous RMS Laplacian
  float focus_sharpness = 0.0f;  // 0..100 asymptotic map of raw_sharpness
  int32_t face_count = 0;
  bool eyes_open = true;
  float eye_closed_confidence = 0.0f;  // 0 (open) .. 1 (clearly closed)
  float mean_luma = 0.0f;      // 0..1; 0 == unknown
  float clip_hi_pct = 0.0f;    // percent of pixels clipped at white
  float clip_lo_pct = 0.0f;    // percent of pixels crushed at black
  int32_t iso = 0;
  bool has_subject_box = false;
  float subject_box[4] = {0.0f, 0.0f, 0.0f, 0.0f};  // x, y, w, h normalized [0,1]
};

/// One decisional-model verdict for a frame. present == false keeps the frame in
/// telemetry_only mode and the report never pretends the model ran.
struct DecisionalCullScores {
  bool present = false;
  float keeper_score_1_10 = 0.0f;
  float blur_noul = 0.0f;
  float under_noul = 0.0f;
  float hiclip_noul = 0.0f;
  float denoise_noul = 0.0f;
  float choice_confidence = 0.0f;
  bool has_decision_meta = false;
  std::string model_commit;
  double latency_ms = 0.0;
};

struct CullPolicyOptions {
  CullStrictness strictness = CullStrictness::Moderate;
  double burst_time_gap_sec = kCullBurstGapSec;
  double burst_hash_window_sec = kCullBurstHashWindowSec;
  int hamming_threshold = kCullBurstHammingMax;
  int cull_to_target_pct = 0;  // 0 == off, else 10..60
  float noul_low = kCullNoulBandLow;
  float noul_high = kCullNoulBandHigh;
  float near_uniform_margin = 0.15f;  // normalized composite gap [0..1]
  float confidence_floor = 0.20f;
};

struct CullDecisionOutput {
  std::string path;
  std::string burst_id;             // "burst-001", ...
  bool is_burst_winner = false;
  float composite_score = 0.0f;     // 0..100
  std::string decision_mode;        // "telemetry_only" | "hybrid_decisional"
  std::string flag;                 // "pick" | "review" | "reject"
  int star_rating = 0;              // 0..5
  std::string color_label;          // "" | "Green" | "Yellow" | "Red" | "Blue"
  bool unresolved_review = false;
  std::vector<std::string> reasons;
  std::vector<std::string> review_notes;
};

uint64_t dhash_hamming(uint64_t a, uint64_t b);

bool validate_cull_policy_options(const CullPolicyOptions& opts, std::string& err);

/// Deterministic burst ids in input order ("burst-001", "burst-002", ...).
std::vector<std::string> assign_burst_ids(const std::vector<CullTelemetryInput>& frames,
                                          const CullPolicyOptions& opts);

/// Number of frames cull-to-target selects: ceil(N * pct / 100), clamped to [0, N].
int cull_target_count(size_t frame_count, int pct);

/// Evaluates one shoot. decisional may be empty or shorter than frames; missing
/// entries mean "the decisional model produced no verdict for this frame".
/// Output order matches frames.
std::vector<CullDecisionOutput> evaluate_cull_policy(
    const std::vector<CullTelemetryInput>& frames,
    const std::vector<DecisionalCullScores>& decisional,
    const CullPolicyOptions& opts);

/// Machine-readable policy report for 'blazingtable cull --json'.
std::string format_cull_policy_json(const std::vector<CullDecisionOutput>& decisions,
                                    const CullPolicyOptions& opts);

}  // namespace bt
