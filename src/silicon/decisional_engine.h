#pragma once

/// Decisional engine — the one client of the resident hs-decide-1-flash helper
/// (tools/decide_worker.py, MLX Q8 on the Apple M4 GPU).
///
/// The helper is a separate process so the 1,148 MB of MLX weights never sit in the
/// renderer: a single forward pass answers every typed question (noul, score, choice)
/// at the colon ending each Qn line — zero generated tokens. Mechanical checks (burst
/// timestamps, pHash, clipping, ISO, file counts) stay in deterministic code; this
/// engine only asks the model for semantic judgements.
///
/// Contract points enforced here and in the helper:
///   * typed request layout (state JSON plus [Qn] (noul|score|choice) blocks, option
///     codes no/yes, digits, letter pairs) is the verified decision.json prompt_version 2;
///   * choice options may name image assets inside their criteria description, and a
///     none escape option is always present so the model can reject every candidate;
///   * a noul probability inside [kNoUlReviewLow, kNoUlReviewHigh] is unresolved and
///     routes to the user review band; score/choice route on their own confidence
///     thresholds (separate calibrated numbers per type);
///   * a cooperative render-pause gate (set_interactive_scrubbing) keeps MLX off the GPU
///     while the darkroom scrubs 120 Hz RAW frames — Step 0 measured a 4K scrub p95 jump
///     from 3.31 ms to 11.41 ms under concurrent MLX;
///   * missing weights, manifest mismatches or an unavailable MLX runtime fail loudly
///     with [MODEL_NOT_INSTALLED]; there is no text-only, Vision or non-neural fallback.
///
/// This header is plain C++17 (no Apple framework types) so a .cpp can drive it.
/// Every platform question (helper script next to the executable) goes through
/// src/platform/platform_compat.h, so no Apple header is needed to include this.

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <map>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace bt {

/// Question kinds hs-decide-1-flash answers in one forward pass.
enum class DecisionKind { Noul, Score, Choice };

/// Review band defaults, mirrored by tools/decide_worker.py (asserted by the P21 tests).
inline constexpr double kNoUlReviewLow = 0.35;
inline constexpr double kNoUlReviewHigh = 0.65;
inline constexpr double kRouteMinConfidence = 0.2;

/// One typed question in request order.
struct DecisionQuestion {
  std::string id;
  DecisionKind kind = DecisionKind::Noul;
  std::string instructions;
  /// Option keys in canonical order: choice option keys, score digits "0".."n-1", or
  /// {"false", "true"} for a noul.
  std::vector<std::string> options;
  /// Parallel to options: choice descriptions (may name image assets), score legend text,
  /// or {false description, true description} for a noul.
  std::vector<std::string> descriptions;
};

/// One decisional request: deterministic telemetry plus semantic questions and thumbnails.
struct DecisionRequest {
  std::string state_json;
  std::vector<DecisionQuestion> questions;
  std::map<std::string, std::string> asset_base64;
  /// Asset name -> path relative to the engine's configured asset root.
  std::map<std::string, std::string> asset_paths;
  int long_side = 512;
  bool fast = false;
};

/// The calibrated route of one answer.
struct DecisionRoute {
  std::string route;        // "accept" | "review"
  std::string reason;       // "noul_confident" | "noul_review_band" | "choice_below_min_confidence" | ...
  bool unresolved = false;
  double confidence = 0.0;  // noul: p(true); score/choice: the schema confidence
  double low = 0.0;
  double high = 0.0;
  double min_confidence = 0.0;
};

/// One answered question with its full probability distribution and route.
struct DecisionAnswer {
  std::string question_id;
  DecisionKind kind = DecisionKind::Noul;
  std::vector<std::string> option_keys;
  std::vector<double> probabilities;
  double noul = 0.0;
  double score = 0.0;
  std::string choice;
  double confidence = 0.0;
  DecisionRoute route;
};

/// Per-type calibrated thresholds (defaults are the measured Jev policy).
struct DecisionCalibration {
  double noul_low = kNoUlReviewLow;
  double noul_high = kNoUlReviewHigh;
  double score_min_confidence = kRouteMinConfidence;
  double choice_min_confidence = kRouteMinConfidence;
};

/// The audit record of one decision: distribution, threshold, route, latency, checkpoint.
struct DecisionLog {
  std::string model_id = "hs-decide-1-flash";
  std::string checkpoint_commit;
  std::string route;  // aggregate: "review" when any answer needs user review
  int input_tokens = 0;
  int output_tokens = 0;
  int image_tokens = 0;
  int long_side = 512;
  double latency_ms = 0.0;
  double weights_mb = 0.0;
  double peak_metal_mb = 0.0;
  std::vector<DecisionAnswer> answers;
  std::string to_json() const;
};

/// Result of one inference: fail-loud error code and text, or the log.
struct DecisionOutcome {
  bool ok = false;
  std::string err;
  std::string code;  // "MODEL_NOT_INSTALLED" | "DECISION_PAUSED" | "DECISION_FAILED" | "BAD_REQUEST"
  DecisionLog log;
};

/// Lightweight warm-residency snapshot polled by the session host, Studio Kernel RPC
/// and the C ABI without serializing the full calibration/audit payload.
struct DecisionalStatus {
  bool running = false;
  bool resident = false;
  bool paused_for_scrub = false;
  std::string model_id;
  double cold_start_ms = 0.0;
  uint64_t warm_infer_count = 0;
};

/// Routes one answer from its option probabilities (noul: p(true) in [low, high] is unresolved).
void route_decision_answer(DecisionKind kind, const std::vector<double>& probabilities,
                           double confidence, const DecisionCalibration& calibration,
                           DecisionRoute& out);

/// Builds a validated request (deterministic telemetry stays outside the questions).
class DecisionRequestBuilder {
 public:
  explicit DecisionRequestBuilder(std::string state_json);

  void add_image_base64(const std::string& name, const std::string& base64);
  void add_image_path(const std::string& name, const std::string& relative_path);
  void set_long_side(int long_side);
  void set_fast(bool fast);

  bool add_noul(const std::string& id, const std::string& instructions,
                const std::string& criteria_false = "", const std::string& criteria_true = "");
  /// Levels are 2 to 10 legend texts ("1 = reject" .. "10 = portfolio-grade keeper").
  bool add_score(const std::string& id, const std::string& instructions,
                 const std::vector<std::string>& levels);
  /// Options are key/description pairs; a none escape option is appended unless present.
  bool add_choice(const std::string& id, const std::string& instructions,
                  const std::vector<std::pair<std::string, std::string>>& options,
                  const std::string& escape_key = "none",
                  const std::string& escape_description = "none of these are usable");

  bool ok() const { return error_.empty(); }
  const std::string& error() const { return error_; }
  bool build(DecisionRequest& out, std::string& err) const;

 private:
  void fail(const std::string& message);
  bool question_id_taken(const std::string& id) const;

  std::string state_json_;
  std::vector<DecisionQuestion> questions_;
  std::map<std::string, std::string> asset_base64_;
  std::map<std::string, std::string> asset_paths_;
  int long_side_ = 512;
  bool fast_ = false;
  std::string error_;
};

/// Resident helper owner: process lifecycle, idle eviction, render-pause gate, audit logs.
class DecisionalEngine {
 public:
  static constexpr const char* kModelId = "hs-decide-1-flash";
  static constexpr const char* kTask = "decisional_cull";
  static constexpr const char* kBackend = "mlx-q8";
  static constexpr const char* kCheckpointCommit = "209dd164ddc8a203674cd15394a6aadb5896f960";
  static constexpr int kPromptVersion = 2;
  static constexpr int kDefaultLongSide = 512;
  static constexpr int kFastLongSide = 384;
  static constexpr int kDefaultBits = 8;
  static constexpr int kDefaultIdleEvictSec = 300;
  static constexpr int kMaxScrubWaitMs = 2000;
  static constexpr int kStartTimeoutMs = 120000;
  static constexpr int kInferTimeoutMs = 30000;
  /// Batch RPC item cap mirroring tools/decide_worker.py MAX_BATCH_ITEMS.
  static constexpr std::size_t kMaxBatchItems = 4;

  struct Config {
    /// Bundle dir; empty resolves through ModelManager under models_dir.
    std::string model_dir;
    std::string models_dir;
    /// Python with mlx + mlx-vlm + transformers; empty uses ModelManager::default_mlx_python().
    std::string helper_python;
    /// tools/decide_worker.py; empty searches the install tree and the working directory.
    std::string helper_script;
    /// Root directory asset path entries may resolve inside; empty allows base64 only.
    std::string asset_root;
    int bits = kDefaultBits;
    int idle_evict_sec = kDefaultIdleEvictSec;
  };

  static DecisionalEngine& shared();
  ~DecisionalEngine();

  DecisionalEngine(const DecisionalEngine&) = delete;
  DecisionalEngine& operator=(const DecisionalEngine&) = delete;

  /// Spawns the helper and waits for its ready line. Fails loudly with [MODEL_NOT_INSTALLED].
  bool start(const Config& cfg, std::string& err);
  /// Asks the helper to shut down and joins its threads (weights are released first).
  void stop();
  bool running() const;
  /// True while the helper still holds the quantized weights in Metal memory.
  bool resident() const;

  /// One request through the resident helper; never generates tokens.
  bool infer(const DecisionRequest& req, DecisionOutcome& out);
  /// Answers requests in bounded chunks of kMaxBatchItems per helper RPC. outcomes keeps
  /// input order, per-item failures stay isolated, and a scrub pause marks pending items
  /// DECISION_PAUSED. Returns true only when every request answered ok.
  bool batch_infer(const std::vector<DecisionRequest>& requests,
                   std::vector<DecisionOutcome>& outcomes);
  /// Releases the MX weights (idle timer or an explicit user eviction); next infer reloads.
  bool evict(std::string* err_out = nullptr);
  /// Round-trips {"cmd":"ping"}; the helper JSON is returned verbatim.
  bool ping(std::string& out_json, std::string& err);

  /// Cooperative render-pause gate: no inference is issued while interactive scrubbing is on.
  static void set_interactive_scrubbing(bool active);
  static bool interactive_scrubbing();

  DecisionCalibration calibration() const;
  void set_calibration(const DecisionCalibration& calibration);

  /// The last inference's full audit record as JSON (empty until the first answer).
  std::string last_log() const;

  /// Compact operational status for CLI JSON and the Studio Kernel.
  std::string status_json() const;
  /// Residency-only status snapshot (running, resident, scrub pause, cold start, infer count).
  DecisionalStatus status() const;
  /// JSON object carrying exactly the six lightweight residency fields.
  std::string status_light_json() const;
  /// Builds a Config from BLAZINGTABLE_DECIDE_* environment overrides.
  static Config config_from_env();

 private:
  DecisionalEngine();
  struct Helper;
  bool spawn_helper(std::string& err);
  bool wait_for_scrub_gate(std::string& err);
  void idle_loop();
  void stop_locked();
  bool send_and_receive(const std::string& command_json, std::string& response_json,
                        int timeout_ms, std::string& err, bool* timed_out = nullptr);
  void terminate_helper_locked(int grace_ms);

  Config cfg_;
  /// Serializes start()/stop() and every cfg_/bits_/model_dir_/helper_*/idle_thread_ mutation.
  /// Lock order: lifecycle_mutex_ -> io_mutex_ -> helper_->mutex; io_mutex_ -> log_mutex_.
  std::mutex lifecycle_mutex_;
  mutable std::mutex io_mutex_;
  Helper* helper_ = nullptr;
  std::thread idle_thread_;
  std::mutex idle_mutex_;
  std::condition_variable idle_cv_;
  std::atomic<bool> stop_idle_{false};
  std::atomic<bool> running_{false};
  std::atomic<bool> resident_{false};
  std::atomic<int64_t> last_used_ms_{0};
  mutable std::mutex calibration_mutex_;
  DecisionCalibration calibration_;
  mutable std::mutex log_mutex_;
  std::string last_log_json_;
  std::string model_dir_;
  std::string helper_script_;
  std::string helper_python_;
  std::atomic<uint64_t> requests_{0};
  std::atomic<uint64_t> evictions_{0};
  std::atomic<uint64_t> errors_{0};
  std::atomic<double> cold_start_ms_{0.0};
  std::atomic<uint64_t> warm_infer_count_{0};
  double last_latency_ms_ = 0.0;
  double last_weights_mb_ = 0.0;
  double last_peak_metal_mb_ = 0.0;
  int bits_ = kDefaultBits;
};

}  // namespace bt
