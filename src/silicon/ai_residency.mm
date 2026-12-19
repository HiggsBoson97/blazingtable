// Warm-AI CoreML Residency Controller — implementation.
//
// One registry, one mutex, one LRU. Every CoreML model handle in the process is
// owned by an `Entry` in `registry().entries`; callers never touch `MLModel*`
// directly, they borrow an `AiModelLease`.

#import <CoreML/CoreML.h>
#import <Foundation/Foundation.h>

#include <mach/mach.h>

#include "core/time_util.h"
#include "silicon/ai_residency.h"
#include "silicon/coreml_guard.h"

#include <algorithm>
#include <cstdio>
#include <filesystem>
#include <memory>
#include <mutex>
#include <sstream>
#include <unordered_map>
#include <vector>

namespace bt {
namespace {

struct Entry {
  AiModelSpec spec;
  std::string key;
  void* handle = nullptr;  // +1 retained `MLModel*` (CFBridgingRetain)
  uint64_t bytes = 0;      // on-disk bundle footprint = resident Unified Memory estimate
  double last_used_ms = 0.0;
  double load_ms = 0.0;
  uint64_t hits = 0;
  uint64_t loads = 0;
  uint32_t pins = 0;

  ~Entry() {
    if (!handle) return;
    // Deallocating a CoreML plan can touch the shared E5RT bundle cache, so it
    // runs under the same cross-process lock that every load/inference holds.
    // `CoreMlProcessLock` is re-entrant, so eviction from inside inference is safe.
    CoreMlProcessLock coreml_lock;
    CFBridgingRelease(handle);
    handle = nullptr;
  }
};

struct Registry {
  std::recursive_mutex mu;
  std::unordered_map<std::string, std::shared_ptr<Entry>> entries;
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

// Deliberately leaked: the ObjC runtime may already be tearing down at exit, and
// a late static destructor must never release an `MLModel*`.
Registry& registry() {
  static Registry* r = new Registry();
  return *r;
}

uint64_t resident_bytes_locked(const Registry& reg);
uint64_t evict_lru_locked(Registry& reg, std::vector<std::shared_ptr<Entry>>& doomed);

// Type-erased pin held by `AiModelLease`: keeps the entry alive and unpins on
// destruction, so a model can never be evicted while inference is using it.
struct LeasePin {
  std::shared_ptr<Entry> entry;
  ~LeasePin() {
    std::vector<std::shared_ptr<Entry>> doomed;
    {
      auto& reg = registry();
      std::lock_guard<std::recursive_mutex> lk(reg.mu);
      if (entry->pins > 0) --entry->pins;
      entry->last_used_ms = now_ms();
      if (entry->pins == 0 &&
          resident_bytes_locked(reg) > reg.budget_mb * 1024ull * 1024ull) {
        evict_lru_locked(reg, doomed);
      }
    }
    doomed.clear();
  }
};

std::shared_ptr<void> make_pin(std::shared_ptr<Entry> entry) {
  auto* p = new LeasePin{std::move(entry)};
  return std::shared_ptr<void>(static_cast<void*>(p),
                              [](void* raw) { delete static_cast<LeasePin*>(raw); });
}

std::string make_key(const AiModelSpec& spec) {
  return spec.model_id + "|" + spec.compute_units + "|" + spec.path;
}

uint64_t bundle_bytes(const std::string& path) {
  namespace fs = std::filesystem;
  std::error_code ec;
  const fs::path p(path);
  if (!fs::exists(p, ec)) return 0;
  if (fs::is_regular_file(p, ec)) {
    const auto sz = fs::file_size(p, ec);
    return ec ? 0 : uint64_t(sz);
  }
  uint64_t total = 0;
  fs::recursive_directory_iterator it(p, ec), end;
  for (; !ec && it != end; it.increment(ec)) {
    std::error_code fec;
    if (it->is_regular_file(fec)) {
      const auto sz = it->file_size(fec);
      if (!fec) total += uint64_t(sz);
    }
  }
  return total;
}

uint64_t resident_bytes_locked(const Registry& reg) {
  uint64_t total = 0;
  for (const auto& kv : reg.entries) {
    if (kv.second && kv.second->handle) total += kv.second->bytes;
  }
  return total;
}

// Removes every MODEL_ID match (or all when empty) that is idle from the map and
// moves the handles into `doomed`, so the caller drops them outside `mu`.
uint64_t evict_locked(Registry& reg, const std::string& model_id, bool idle_only,
                      uint64_t* counter, std::vector<std::shared_ptr<Entry>>& doomed) {
  uint64_t removed = 0;
  for (auto it = reg.entries.begin(); it != reg.entries.end();) {
    const auto& e = it->second;
    const bool match = (model_id.empty() || e->spec.model_id == model_id);
    const bool evictable = (e->pins == 0) && (!idle_only);
    if (match && evictable && e->handle) {
      doomed.push_back(e);
      it = reg.entries.erase(it);
      ++removed;
      if (counter) ++(*counter);
    } else {
      ++it;
    }
  }
  return removed;
}

// Idle eviction: drops entries whose LRU timestamp is older than `idle_sec`.
uint64_t reap_idle_locked(Registry& reg, double now, bool count_telemetry,
                          std::vector<std::shared_ptr<Entry>>& doomed) {
  if (reg.idle_sec == 0) return 0;
  const double ttl_ms = double(reg.idle_sec) * 1000.0;
  uint64_t removed = 0;
  for (auto it = reg.entries.begin(); it != reg.entries.end();) {
    const auto& e = it->second;
    const bool stale = (now - e->last_used_ms) > ttl_ms;
    if (e->pins == 0 && e->handle && stale) {
      doomed.push_back(e);
      it = reg.entries.erase(it);
      ++removed;
      if (count_telemetry) ++reg.evictions_idle;
    } else {
      ++it;
    }
  }
  return removed;
}

// Budget eviction: drops the coldest idle entries until the resident footprint
// fits `budget_mb`. Never evicts a pinned model; when every candidate is pinned
// the cache reports over_budget instead of breaking an in-flight inference.
uint64_t evict_lru_locked(Registry& reg, std::vector<std::shared_ptr<Entry>>& doomed) {
  const uint64_t budget_bytes = reg.budget_mb * 1024ull * 1024ull;
  uint64_t removed = 0;
  while (resident_bytes_locked(reg) > budget_bytes) {
    std::shared_ptr<Entry> victim;
    for (const auto& kv : reg.entries) {
      const auto& e = kv.second;
      if (!e || !e->handle || e->pins != 0) continue;
      if (!victim || e->last_used_ms < victim->last_used_ms) victim = e;
    }
    if (!victim) break;
    reg.entries.erase(victim->key);
    doomed.push_back(victim);
    ++removed;
    ++reg.evictions_lru;
  }
  return removed;
}

double rss_locked(bool peak) {
  mach_task_basic_info info;
  mach_msg_type_number_t count = MACH_TASK_BASIC_INFO_COUNT;
  if (task_info(mach_task_self(), MACH_TASK_BASIC_INFO, reinterpret_cast<task_info_t>(&info),
                &count) == KERN_SUCCESS) {
    const uint64_t bytes = peak ? info.resident_size_max : info.resident_size;
    return double(bytes) / (1024.0 * 1024.0);
  }
  return 0.0;
}

std::string json_str(const std::string& s) {
  std::string out;
  out.reserve(s.size() + 2);
  out.push_back('"');
  for (char c : s) {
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

// ---------------------------------------------------------------------------
// AiModelLease
// ---------------------------------------------------------------------------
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

// ---------------------------------------------------------------------------
// AiResidency
// ---------------------------------------------------------------------------
bool AiResidency::acquire(const AiModelSpec& spec, AiModelLease& lease, std::string& err) {
  lease.reset();
  if (spec.path.empty()) {
    err = "AiResidency: empty CoreML model path for '" + spec.model_id + "'";
    return false;
  }
  auto& reg = registry();
  const std::string key = make_key(spec);

  // Fast path (warm hit): one mutex, zero CoreML work, zero lock contention with
  // a concurrent inference.
  {
    std::lock_guard<std::recursive_mutex> lk(reg.mu);
    auto it = reg.entries.find(key);
    if (it != reg.entries.end() && it->second && it->second->handle) {
      auto e = it->second;
      const double now = now_ms();
      const bool expired = (reg.idle_sec > 0 && e->pins == 0 &&
                            (now - e->last_used_ms) > double(reg.idle_sec) * 1000.0);
      if (!expired) {
        e->hits++;
        e->last_used_ms = now;
        e->pins++;
        reg.hits++;
        lease.attach(make_pin(e), e->handle, e->spec.model_id, e->spec.path, 0.0, true);
        return true;
      }
    }
  }

  // Slow path: a cold miss needs compilation, which is serialized cross-process.
  // Lock order is always CoreMlProcessLock -> registry.mu.
  CoreMlProcessLock coreml_lock;
  std::vector<std::shared_ptr<Entry>> doomed;
  {
    std::lock_guard<std::recursive_mutex> lk(reg.mu);
    const double now = now_ms();
    reap_idle_locked(reg, now, true, doomed);
    auto it = reg.entries.find(key);
    if (it != reg.entries.end() && it->second && it->second->handle) {
      // Another thread loaded it while we waited for the process lock: a real hit.
      auto e = it->second;
      e->hits++;
      e->last_used_ms = now;
      e->pins++;
      reg.hits++;
      lease.attach(make_pin(e), e->handle, e->spec.model_id, e->spec.path, 0.0, true);
      return true;
    }
    reg.misses++;
  }

  // Load outside `mu` (compilation is slow); CoreMlProcessLock still serializes it.
  MLModel* loaded = nil;
  double load_ms = 0.0;
  {
    @autoreleasepool {
      NSURL* url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:spec.path.c_str()]];
      MLModelConfiguration* cfg = [[MLModelConfiguration alloc] init];
      cfg.computeUnits = (spec.compute_units == "ALL") ? MLComputeUnitsAll : MLComputeUnitsCPUAndGPU;
      NSError* nserr = nil;
      const double t_load0 = now_ms();
      loaded = [MLModel modelWithContentsOfURL:url configuration:cfg error:&nserr];
      load_ms = now_ms() - t_load0;
      if (!loaded) {
        err = "Failed to load CoreML model '" + spec.model_id + "' from '" + spec.path + "': " +
              (nserr ? std::string(nserr.localizedDescription.UTF8String) : "unknown CoreML error");
        return false;
      }
    }
  }

  std::shared_ptr<Entry> entry;
  {
    std::lock_guard<std::recursive_mutex> lk(reg.mu);
    auto it = reg.entries.find(key);
    if (it != reg.entries.end() && it->second && it->second->handle) {
      // Lost a load race against another thread; ARC releases ours on return.
      auto e = it->second;
      e->hits++;
      e->last_used_ms = now_ms();
      e->pins++;
      reg.hits++;
      lease.attach(make_pin(e), e->handle, e->spec.model_id, e->spec.path, 0.0, true);
      doomed.clear();
      return true;
    }
    entry = std::make_shared<Entry>();
    entry->spec = spec;
    entry->key = key;
    entry->handle = const_cast<void*>(CFBridgingRetain(loaded));
    entry->bytes = bundle_bytes(spec.path);
    entry->last_used_ms = now_ms();
    entry->load_ms = load_ms;
    entry->loads = 1;
    entry->pins = 1;  // pinned by the lease we hand back below
    reg.entries[key] = entry;
    reg.loads++;
    reg.load_ms_total += load_ms;
    reg.load_ms_last = load_ms;
    evict_lru_locked(reg, doomed);
    lease.attach(make_pin(entry), entry->handle, entry->spec.model_id, entry->spec.path, load_ms,
                 false);
  }
  doomed.clear();  // handles released here, under CoreMlProcessLock
  return true;
}

void AiResidency::set_limits(uint64_t budget_mb, uint64_t idle_sec) {
  auto& reg = registry();
  std::vector<std::shared_ptr<Entry>> doomed;
  {
    CoreMlProcessLock coreml_lock;
    std::lock_guard<std::recursive_mutex> lk(reg.mu);
    reg.budget_mb = budget_mb;
    reg.idle_sec = idle_sec;
    evict_lru_locked(reg, doomed);
    reap_idle_locked(reg, now_ms(), true, doomed);
  }
  doomed.clear();
}

AiResidency::Limits AiResidency::limits() {
  auto& reg = registry();
  std::lock_guard<std::recursive_mutex> lk(reg.mu);
  Limits l;
  l.budget_mb = reg.budget_mb;
  l.idle_sec = reg.idle_sec;
  return l;
}

uint64_t AiResidency::reap_idle() {
  auto& reg = registry();
  std::vector<std::shared_ptr<Entry>> doomed;
  uint64_t removed = 0;
  {
    CoreMlProcessLock coreml_lock;
    std::lock_guard<std::recursive_mutex> lk(reg.mu);
    removed = reap_idle_locked(reg, now_ms(), true, doomed);
  }
  doomed.clear();
  return removed;
}

uint64_t AiResidency::evict(const std::string& model_id) {
  auto& reg = registry();
  std::vector<std::shared_ptr<Entry>> doomed;
  uint64_t removed = 0;
  {
    CoreMlProcessLock coreml_lock;
    std::lock_guard<std::recursive_mutex> lk(reg.mu);
    removed = evict_locked(reg, model_id, /*idle_only=*/false, &reg.evictions_explicit, doomed);
  }
  doomed.clear();
  return removed;
}

AiResidency::Stats AiResidency::stats() {
  auto& reg = registry();
  Stats s;
  std::vector<std::shared_ptr<Entry>> doomed;
  {
    CoreMlProcessLock coreml_lock;
    std::lock_guard<std::recursive_mutex> lk(reg.mu);
    const double now = now_ms();
    reap_idle_locked(reg, now, true, doomed);
    s.limits.budget_mb = reg.budget_mb;
    s.limits.idle_sec = reg.idle_sec;
    s.budget_bytes = reg.budget_mb * 1024ull * 1024ull;
    s.hits = reg.hits;
    s.misses = reg.misses;
    s.loads = reg.loads;
    s.evictions_lru = reg.evictions_lru;
    s.evictions_idle = reg.evictions_idle;
    s.evictions_explicit = reg.evictions_explicit;
    s.evictions = s.evictions_lru + s.evictions_idle + s.evictions_explicit;
    s.load_ms_total = reg.load_ms_total;
    s.load_ms_last = reg.load_ms_last;
    s.rss_mb = rss_locked(false);
    s.peak_rss_mb = rss_locked(true);
    for (const auto& kv : reg.entries) {
      const auto& e = kv.second;
      if (!e || !e->handle) continue;
      ModelInfo mi;
      mi.model_id = e->spec.model_id;
      mi.task = e->spec.task;
      mi.path = e->spec.path;
      mi.compute_units = e->spec.compute_units;
      mi.bytes = e->bytes;
      mi.hits = e->hits;
      mi.loads = e->loads;
      mi.pins = e->pins;
      mi.load_ms = e->load_ms;
      mi.idle_ms = now - e->last_used_ms;
      s.resident_bytes += mi.bytes;
      s.resident_models++;
      if (mi.pins > 0) s.pinned_models++;
      s.models.push_back(std::move(mi));
    }
    s.over_budget = (s.resident_bytes > s.budget_bytes);
  }
  std::sort(s.models.begin(), s.models.end(),
            [](const ModelInfo& a, const ModelInfo& b) { return a.model_id < b.model_id; });
  doomed.clear();
  return s;
}

double AiResidency::rss_mb() { return rss_locked(false); }
double AiResidency::peak_rss_mb() { return rss_locked(true); }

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
      std::snprintf(buf, sizeof(buf),
                    "\"model_id\":%s,\"task\":%s,\"compute_units\":%s,\"bytes\":%llu,"
                    "\"hits\":%llu,\"loads\":%llu,\"pins\":%u,\"load_ms\":%.2f,"
                    "\"idle_ms\":%.1f",
                    json_str(m.model_id).c_str(), json_str(m.task).c_str(),
                    json_str(m.compute_units).c_str(), (unsigned long long)m.bytes,
                    (unsigned long long)m.hits, (unsigned long long)m.loads, m.pins, m.load_ms,
                    m.idle_ms);
      os << "{" << buf << "}";
    }
    os << "]";
  }
  os << "}";
  return os.str();
}

}  // namespace bt
