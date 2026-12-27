#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace bt {

/// Runtime configuration for the content-addressed `.btcache/` neural feature store.
struct FeatureCacheOptions {
  std::string root;
  uint64_t budget_bytes = 10ull * 1024ull * 1024ull * 1024ull;
  bool enabled = true;
};

/// Resolves the store root, byte budget and enable flag from the environment:
///   BLAZINGTABLE_BTCACHE_DIR          override the `.btcache` directory
///   BLAZINGTABLE_BTCACHE_BUDGET_MB    LRU byte budget in MiB (default 10240 = 10 GiB)
///   BLAZINGTABLE_BTCACHE_BUDGET_BYTES LRU byte budget in bytes (takes precedence)
///   BLAZINGTABLE_FEATURE_CACHE=0      disable disk feature caching for this process
FeatureCacheOptions feature_cache_options_from_env();

/// Content-addressed, compressed (`COMPRESSION_LZ4`) disk store for sensor-space neural
/// features. Entries are keyed by a SHA-256 hex key, written through `.tmp` + `rename`,
/// integrity-checked on read (magic/version/key/length + CRC32, SHA-256 for small
/// entries and `verify_and_repair`), auto-delete corrupt files, and stay inside a bounded
/// LRU byte budget.
class FeatureCache {
 public:
  explicit FeatureCache(const FeatureCacheOptions& opts = feature_cache_options_from_env());

  bool enabled() const { return opts_.enabled; }
  const std::string& root() const { return opts_.root; }
  uint64_t budget_bytes() const { return opts_.budget_bytes; }

  /// Reads and validates an entry into `out_payload`. A missing or corrupt entry returns
  /// false; corrupt files are removed so the caller can fall back to a live encode.
  bool get(const std::string& key, std::vector<uint8_t>& out_payload, double* out_load_ms = nullptr);

  /// Atomically stores `payload` under `key`, compressing with LZ4 when it shrinks the
  /// payload, then enforces the LRU byte budget.
  bool put(const std::string& key, const uint8_t* payload, size_t len, double* out_store_ms = nullptr);

  /// Removes one entry.
  bool erase(const std::string& key);

  /// Full integrity sweep: verifies magic/version/key/CRC32/SHA-256 and deletes corrupt files.
  bool verify_and_repair(uint64_t* entries_out, uint64_t* corrupt_removed_out);

  /// Evicts least-recently-used entries until the on-disk byte total is within
  /// `budget_bytes_override` (0 keeps the configured budget). Returns entries evicted.
  uint64_t evict_to_budget(uint64_t budget_bytes_override = 0);

  /// Removes every entry in the store. Returns entries removed.
  uint64_t evict_all();

  /// Honest JSON statistics for `cache status` and the `ai.cache_status` RPC.
  std::string stats_json(bool include_entries = false) const;

  /// SHA-256 hex digest of an arbitrary buffer.
  static std::string sha256_hex(const void* data, size_t len);

  /// Stable frame feature key: SHA-256(source frame pixels + EXIF-normalized dims +
  /// orientation_norm + encoder_id + encoder_version) as lowercase hex.
  static std::string make_key(const uint8_t* frame_pixels,
                              size_t frame_bytes,
                              uint32_t w,
                              uint32_t h,
                              uint32_t channels,
                              bool is_bgra,
                              uint32_t exif_orientation,
                              const std::string& encoder_id,
                              const std::string& encoder_version);

 private:
  FeatureCacheOptions opts_;
  mutable uint64_t hits_ = 0;
  mutable uint64_t misses_ = 0;
  mutable uint64_t writes_ = 0;
  mutable uint64_t evictions_ = 0;
  mutable uint64_t corrupt_evictions_ = 0;
  mutable uint64_t budget_evictions_ = 0;
};

}  // namespace bt
