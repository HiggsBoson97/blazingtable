/// Warm-AI residency controller — Linux implementation (P28-B5b).
///
/// The macOS TU (src/silicon/ai_residency.mm) owns real CoreML `MLModel*` handles. On a
/// headless Linux build no neural runtime exists at all, so this TU keeps the whole
/// telemetry and budget contract (limits, counters, LRU/idle eviction calls, RSS reporting)
/// while `acquire()` fails loudly with `[MODEL_NOT_INSTALLED]` instead of inventing a
/// resident model. Nothing here can ever hand back a fake handle or a fallback inference.
///
/// Zero Apple headers: RSS comes from bt::platform::current_rss_mb() and the peak comes
/// from the POSIX `getrusage` high-water mark; the macOS Mach task-info query stays in the .mm.

#include "silicon/ai_residency.h"

#include <sys/resource.h>

#include <algorithm>
#include <cstdio>
#include <mutex>
#include <sstream>
#include <string>
#include <vector>

#include "platform/platform_compat.h"

namespace bt {
namespace {

struct Registry {
  std::recursive_mutex mu;
  uint64_t budget_mb = AiResidency::kDefaultBudgetMb;
  uint64_t idle_sec = AiResidency::kDefaultIdleSec;
  uint64_t hits = 0;
  uint64_t misses = 0;
  uint64_t loads = 0;
  uint64_t evictions_lru = 0;
  uint64_t evictions_idle = 0;
  uint64_t evictions_explicit = 0;
  double load_ms_total = 0.0;
  double load_ms_last = 0.0;
};

Registry& registry() {
  static Registry* instance = new Registry();
  return *instance;
}

/// Peak resident set size in MiB. WHY: `ru_maxrss` is KiB on Linux, so the conversion is
/// WHY: the only difference from the macOS bytes-based mach_task_basic_info call.
double peak_rss_mib() {
  struct rusage usage {};
  if (getrusage(RUSAGE_SELF, &usage) != 0) return 0.0;
  return static_cast<double>(usage.ru_maxrss) / 1024.0;
}

std::string json_str(const std::string& s) {
  std::string out;
  out.reserve(s.size() + 2);
  out.push_back('"');
  for (const char c : s) {
    switch (c) {
      case '"': out += "\\\""; break;
      case '\\': out += "\\\\"; break;
      case '\n': out += "\\n"; break;
      case '\r': out += "\\r"; break;
      case '\t': out += "\\t"; break;
      default:
        if (static_cast<unsigned char>(c) < 0x20) {
          char buf[8];
          std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned char>(c));
          out += buf;
        } else {
          out.push_back(c);
        }
    }
  }
  out.push_back('"');
  return out;
}

}  // namespace

void AiModelLease::attach(std::shared_ptr<void> pin, void* model, std::string model_id,
                          std::string path, double load_ms, bool warm_hit) {
  reset();
  pin_ = std::move(pin);
  model_ = model;
  model_id_ = std::move(model_id);
  path_ = std::move(path);
  load_ms_ = load_ms;
  warm_hit_ = warm_hit;
}

bool AiResidency::acquire(const AiModelSpec& spec, AiModelLease& lease, std::string& err) {
  lease.reset();
  if (spec.path.empty()) {
    err = "AiResidency: empty CoreML model path for '" + spec.model_id + "'";
    return false;
  }
  {
    auto& reg = registry();
    std::lock_guard<std::recursive_mutex> lock(reg.mu);
    ++reg.misses;
  }
  // WHY: a Linux build has no CoreML runtime, so every acquire is a loud refusal naming the
  // WHY: model and task; the macOS resident-model path never runs here.
  err = "[MODEL_NOT_INSTALLED] CoreML model '" + spec.model_id + "' for '" + spec.task +
        "' cannot run on this Linux build: there is no CoreML runtime and no fallback "
        "inference is ever substituted.";
  return false;
}

void AiResidency::set_limits(uint64_t budget_mb, uint64_t idle_sec) {
  auto& reg = registry();
  std::lock_guard<std::recursive_mutex> lock(reg.mu);
  reg.budget_mb = budget_mb;
  reg.idle_sec = idle_sec;
}

AiResidency::Limits AiResidency::limits() {
  auto& reg = registry();
  std::lock_guard<std::recursive_mutex> lock(reg.mu);
  Limits out;
  out.budget_mb = reg.budget_mb;
  out.idle_sec = reg.idle_sec;
  return out;
}

uint64_t AiResidency::evict(const std::string& model_id) {
  (void)model_id;
  // WHY: Linux keeps zero resident models, so there is never anything to evict.
  return 0;
}

uint64_t AiResidency::reap_idle() { return 0; }

AiResidency::Stats AiResidency::stats() {
  auto& reg = registry();
  Stats out;
  std::lock_guard<std::recursive_mutex> lock(reg.mu);
  out.limits.budget_mb = reg.budget_mb;
  out.limits.idle_sec = reg.idle_sec;
  out.budget_bytes = reg.budget_mb * 1024ull * 1024ull;
  out.hits = reg.hits;
  out.misses = reg.misses;
  out.loads = reg.loads;
  out.evictions_lru = reg.evictions_lru;
  out.evictions_idle = reg.evictions_idle;
  out.evictions_explicit = reg.evictions_explicit;
  out.evictions = out.evictions_lru + out.evictions_idle + out.evictions_explicit;
  out.load_ms_total = reg.load_ms_total;
  out.load_ms_last = reg.load_ms_last;
  out.rss_mb = platform::current_rss_mb();
  out.peak_rss_mb = peak_rss_mib();
  out.resident_bytes = 0;
  out.resident_models = 0;
  out.pinned_models = 0;
  out.over_budget = false;
  return out;
}

double AiResidency::rss_mb() { return platform::current_rss_mb(); }

double AiResidency::peak_rss_mb() { return peak_rss_mib(); }

std::string ai_cache_stats_json(bool include_models) {
  const AiResidency::Stats s = AiResidency::stats();
  std::ostringstream os;
  char buf[512];
  os << "{";
  std::snprintf(buf, sizeof(buf),
                "\"budget_mb\":%llu,\"idle_sec\":%llu,\"budget_bytes\":%llu,"
                "\"resident_models\":%llu,\"resident_bytes\":%llu,\"resident_mb\":%.2f,"
                "\"pinned_models\":%u,",
                (unsigned long long)s.limits.budget_mb, (unsigned long long)s.limits.idle_sec,
                (unsigned long long)s.budget_bytes, (unsigned long long)s.resident_models,
                (unsigned long long)s.resident_bytes, double(s.resident_bytes) / (1024.0 * 1024.0),
                s.pinned_models);
  os << buf;
  std::snprintf(buf, sizeof(buf),
                "\"hits\":%llu,\"misses\":%llu,\"loads\":%llu,\"evictions\":%llu,"
                "\"evictions_lru\":%llu,\"evictions_idle\":%llu,\"evictions_explicit\":%llu,"
                "\"load_ms_total\":%.2f,\"load_ms_last\":%.2f,\"over_budget\":%s,"
                "\"rss_mb\":%.1f,\"peak_rss_mb\":%.1f",
                (unsigned long long)s.hits, (unsigned long long)s.misses,
                (unsigned long long)s.loads, (unsigned long long)s.evictions,
                (unsigned long long)s.evictions_lru, (unsigned long long)s.evictions_idle,
                (unsigned long long)s.evictions_explicit, s.load_ms_total, s.load_ms_last,
                s.over_budget ? "true" : "false", s.rss_mb, s.peak_rss_mb);
  os << buf;
  if (include_models) {
    os << ",\"models\":[";
    for (size_t i = 0; i < s.models.size(); ++i) {
      const auto& m = s.models[i];
      if (i) os << ",";
      os << "{\"model_id\":" << json_str(m.model_id) << ",\"task\":" << json_str(m.task)
         << ",\"compute_units\":" << json_str(m.compute_units) << ",";
      std::snprintf(buf, sizeof(buf),
                    "\"bytes\":%llu,\"hits\":%llu,\"loads\":%llu,\"pins\":%u,"
                    "\"load_ms\":%.2f,\"idle_ms\":%.1f",
                    (unsigned long long)m.bytes, (unsigned long long)m.hits,
                    (unsigned long long)m.loads, m.pins, m.load_ms, m.idle_ms);
      os << buf << "}";
    }
    os << "]";
  }
  os << "}";
  return os.str();
}

}  // namespace bt
