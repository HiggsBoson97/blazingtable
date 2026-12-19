#pragma once

// Warm-AI CoreML Residency Controller — the ONE owner of resident `MLModel*`
// handles in a Blazingtable process.
//
// Every CoreML runner (Ansel, SCUNet, RealPLKSR 2x/4x, SAM 3.1 ImageEncoder /
// TextEncoder / Detector, BiRefNet v2) borrows its model through
// `AiResidency::acquire()`. A lease pins the handle while an inference call is
// running; when the lease drops the model becomes evictable again and stays warm
// for the next photo until exactly one of:
//   * the Unified-Memory budget (`budget_mb`) is exceeded -> the least-recently
//     used idle model is evicted,
//   * `idle_sec` elapses with no use -> the idle model is evicted,
//   * an explicit `AiResidency::evict()`.
//
// Nothing here weakens a safety invariant: `AiResidency` takes
// `CoreMlProcessLock` around model load/compile/eviction/deallocation (warm
// `predictionFromFeatures:` runs lock-free for ANE||GPU overlap), `compute_units` is part
// of the cache key so a `CPU_AND_GPU` model can never alias an `ALL` one, and a
// missing bundle still fails loudly with `[MODEL_NOT_INSTALLED]`.
//
// This header is deliberately plain C++ (no Objective-C types) so a `.cpp`
// translation unit can inspect the cache without importing CoreML.

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace bt {

// Identity of one CoreML bundle that may be resident.
struct AiModelSpec {
  std::string model_id;                // "ansel_raw_denoise", "sam31_image_encoder", ...
  std::string task;                    // "ai_raw_denoise" | "ai_denoise" | "ai_upscale" | "ai_mask"
  std::string path;                    // resolved `.mlmodelc` path on disk
  std::string compute_units = "CPU_AND_GPU";  // "CPU_AND_GPU" (SAM 3.1 / BiRefNet / SR) | "ALL" (Ansel)
};

// RAII borrow of one resident model. The opaque `model()` handle stays valid
// (and the model stays pinned against LRU / idle eviction) until the lease is
// destroyed or reset.
class AiModelLease {
 public:
  AiModelLease() = default;
  ~AiModelLease() = default;
  AiModelLease(AiModelLease&&) noexcept = default;
  AiModelLease& operator=(AiModelLease&&) noexcept = default;

  // A pin is movable state, never duplicated: two owners would double-release.
  AiModelLease(const AiModelLease&) = delete;
  AiModelLease& operator=(const AiModelLease&) = delete;

  explicit operator bool() const { return model_ != nullptr; }
  void* model() const { return model_; }
  const std::string& model_id() const { return model_id_; }
  const std::string& path() const { return path_; }
  double load_ms() const { return load_ms_; }     // 0.0 on a warm hit
  bool warm_hit() const { return warm_hit_; }

  void reset() {
    pin_.reset();
    model_ = nullptr;
    model_id_.clear();
    path_.clear();
    load_ms_ = 0.0;
    warm_hit_ = false;
  }

 private:
  friend class AiResidency;
  // Defined in ai_residency.mm: installs the type-erased pin whose destructor
  // releases the borrow (and updates the LRU timestamp).
  void attach(std::shared_ptr<void> pin, void* model, std::string model_id,
              std::string path, double load_ms, bool warm_hit);

  std::shared_ptr<void> pin_;
  void* model_ = nullptr;
  std::string model_id_;
  std::string path_;
  double load_ms_ = 0.0;
  bool warm_hit_ = false;
};

class AiResidency {
 public:
  // A bounded default that holds the full SAM 3.1 + BiRefNet set (image encoder
  // 877 MB + text encoder 674 MB + detector 62 MB + BiRefNet 69 MB) plus Ansel
  // and the SR models on a 16-128 GB Apple Silicon Unified Memory pool.
  static constexpr uint64_t kDefaultBudgetMb = 2048;
  // Idle models are released after ten minutes without a use.
  static constexpr uint64_t kDefaultIdleSec = 600;

  struct Limits {
    uint64_t budget_mb = kDefaultBudgetMb;
    uint64_t idle_sec = kDefaultIdleSec;
  };

  struct ModelInfo {
    std::string model_id;
    std::string task;
    std::string path;
    std::string compute_units;
    uint64_t bytes = 0;
    uint64_t hits = 0;
    uint64_t loads = 0;
    uint32_t pins = 0;
    double load_ms = 0.0;   // duration of the last cold load
    double idle_ms = 0.0;   // time since the model was last used
  };

  struct Stats {
    Limits limits;
    uint64_t budget_bytes = 0;
    uint64_t resident_bytes = 0;
    uint64_t resident_models = 0;
    uint32_t pinned_models = 0;
    uint64_t hits = 0;
    uint64_t misses = 0;
    uint64_t loads = 0;
    uint64_t evictions = 0;
    uint64_t evictions_lru = 0;
    uint64_t evictions_idle = 0;
    uint64_t evictions_explicit = 0;
    double load_ms_total = 0.0;
    double load_ms_last = 0.0;
    double rss_mb = 0.0;
    double peak_rss_mb = 0.0;
    bool over_budget = false;
    std::vector<ModelInfo> models;
  };

  // Borrows `spec` from the residency cache, loading it only on a cold miss.
  // Fails loudly with the CoreML load diagnostic; never falls back.
  static bool acquire(const AiModelSpec& spec, AiModelLease& lease, std::string& err);

  // Configures the Apple Silicon Unified-Memory budget and idle TTL. Lowering
  // the budget immediately evicts the coldest idle models down to the new cap.
  static void set_limits(uint64_t budget_mb, uint64_t idle_sec);
  static Limits limits();

  // Snapshot for telemetry. Always reaps models past `idle_sec` first, so a
  // status query after the TTL observes the eviction.
  static Stats stats();

  // Evicts every idle model when `model_id` is empty, else every idle model
  // with that id. Never evicts a pinned (in-flight) model. Returns the count.
  static uint64_t evict(const std::string& model_id);

  // Evicts models idle for longer than `idle_sec`. Returns the count.
  static uint64_t reap_idle();

  static double rss_mb();
  static double peak_rss_mb();
};

// Compact JSON object with the full cache telemetry, used by `render --log-json`,
// `batch --json`, `agent`'s `ai.cache_status` and the Studio Kernel render result.
std::string ai_cache_stats_json(bool include_models = true);

}  // namespace bt
