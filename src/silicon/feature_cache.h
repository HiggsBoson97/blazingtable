#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace bt {

/// On-disk payload layout of one `.btcache` entry; the enum values are the
/// authoritative `codec` field stored in the entry header.
enum class CacheCodec : uint32_t {
  /// Uncompressed payload directly after the 108-byte v1 header (no padding).
  Raw = 0u,
  /// `COMPRESSION_LZ4` block after the 108-byte v1 header.
  Lz4 = 1u,
  /// Uncompressed payload at a 16 KiB (Apple Silicon page) aligned file offset
  /// recorded as `payload_offset` in the v2 header, so `mmap` + offset lands on
  /// a page-aligned address a zero-copy consumer can point at directly.
  RawAligned = 2u,
  /// Write-only policy, never stored in a header: resolves per payload to `Lz4` when
  /// LZ4 removes at least 1/8 of the bytes, otherwise to `RawAligned` at or above
  /// `FeatureCache::kAutoAlignedMinBytes` and to `Raw` below it.
  Auto = 3u,
};

/// How thoroughly `FeatureCache::get_mapped` re-reads an entry's payload bytes.
enum class CacheVerify : uint32_t {
  /// CRC32 over the whole payload (plus SHA-256 for entries <= 8 MiB), the same
  /// rule `get()` applies. Touches every mapped page.
  Full = 0u,
  /// Header, key, exact file length, codec and alignment only; the mapped payload
  /// bytes are trusted without a second scan (`checksum_verified()` stays false).
  /// Only mapped views are affected: owned decode paths and `get()` always verify
  /// CRC32 because they already hold the bytes.
  BoundsOnly = 1u,
};

/// Backing store of a `MappedEntry` view.
enum class MappedEntryStorage : uint32_t {
  /// Read-only `mmap` view of the `.btcache` file: zero copies, page-aligned.
  Mapped = 0u,
  /// Decoded heap copy (legacy `lz4` / unaligned entries, or a host whose
  /// `mmap` base is not 16 KiB aligned).
  Owned = 1u,
};

/// Runtime configuration for the content-addressed `.btcache/` neural feature store.
struct FeatureCacheOptions {
  std::string root;
  uint64_t budget_bytes = 10ull * 1024ull * 1024ull * 1024ull;
  bool enabled = true;
  /// Codec used for NEW entries; every codec stays readable regardless of it.
  CacheCodec codec = CacheCodec::Lz4;
  /// True when `BLAZINGTABLE_BTCACHE_CODEC` carried a valid token: the operator override
  /// pins every new entry to `codec` and beats a per-call `CacheCodec::Auto` request.
  bool codec_env_override = false;
};

/// Stable lowercase token for a codec: `"raw"`, `"lz4"`, `"raw_aligned"` or the
/// `"auto"` write policy.
const char* feature_cache_codec_name(CacheCodec codec);

/// Resolves the store root, byte budget, codec and enable flag from the environment:
///   BLAZINGTABLE_BTCACHE_DIR          override the `.btcache` directory
///   BLAZINGTABLE_BTCACHE_BUDGET_MB    LRU byte budget in MiB (default 10240 = 10 GiB)
///   BLAZINGTABLE_BTCACHE_BUDGET_BYTES LRU byte budget in bytes (takes precedence)
///   BLAZINGTABLE_BTCACHE_CODEC        `lz4` (default), `raw_aligned` or `auto`
///   BLAZINGTABLE_FEATURE_CACHE=0      disable disk feature caching for this process
FeatureCacheOptions feature_cache_options_from_env();

/// RAII, move-only view of one validated `.btcache` payload. `data()` is either a
/// 16 KiB page-aligned read-only `mmap` view (`is_mapped()`, zero copies, for
/// `raw_aligned` entries) or an owned decoded copy (legacy `lz4`/`raw` entries);
/// the destructor releases whichever it holds, so no pointer outlives the view.
class MappedEntry {
 public:
  MappedEntry() = default;
  ~MappedEntry();
  MappedEntry(const MappedEntry&) = delete;
  MappedEntry& operator=(const MappedEntry&) = delete;
  MappedEntry(MappedEntry&& other) noexcept;
  MappedEntry& operator=(MappedEntry&& other) noexcept;

  /// Pointer to the payload bytes (16 KiB page-aligned when `is_mapped()`).
  const uint8_t* data() const;
  size_t size() const { return size_bytes_; }
  bool valid() const { return data() != nullptr && size_bytes_ > 0; }
  bool is_mapped() const { return storage_ == MappedEntryStorage::Mapped; }
  MappedEntryStorage storage() const { return storage_; }
  CacheCodec codec() const { return codec_; }
  /// True only when the payload bytes were re-read and matched the stored CRC32
  /// (and SHA-256 for entries <= 8 MiB).
  bool checksum_verified() const { return checksum_verified_; }

  /// Releases the mapping / owned copy and leaves an empty view.
  void reset();

 private:
  friend class FeatureCache;
  bool adopt_owned(std::vector<uint8_t>&& owned, CacheCodec codec, bool verified);
  bool adopt_mapped(void* map_base,
                    size_t map_len,
                    uint64_t payload_offset,
                    uint64_t payload_len,
                    CacheCodec codec,
                    bool verified);

  void* map_base_ = nullptr;
  size_t map_len_ = 0;
  uint64_t payload_offset_ = 0;
  std::vector<uint8_t> owned_;
  size_t size_bytes_ = 0;
  CacheCodec codec_ = CacheCodec::Lz4;
  MappedEntryStorage storage_ = MappedEntryStorage::Owned;
  bool checksum_verified_ = false;
};

/// Content-addressed disk store for sensor-space neural features. Entries are keyed
/// by a SHA-256 hex key, written through `.tmp` + `rename`, integrity-checked on read
/// (magic/version/key/length/alignment + CRC32, SHA-256 for small entries and
/// `verify_and_repair`), auto-delete corrupt files, and stay inside a bounded LRU
/// byte budget. Payloads are stored `COMPRESSION_LZ4` (default, v1 header) or
/// uncompressed at a 16 KiB page-aligned offset (`CacheCodec::RawAligned`, v2 header),
/// which `get_mapped()` serves as a zero-copy read-only view; `CacheCodec::Auto` picks
/// between the two per payload.
class FeatureCache {
 public:
  /// Alignment of `raw_aligned` payloads inside a `.btcache` file (16 KiB page).
  static constexpr uint64_t kPayloadAlignment = 16384ull;

  /// Payloads at or above 1 MiB are written `raw_aligned` by `CacheCodec::Auto` unless
  /// LZ4 removes at least 1/8 of the bytes.
  static constexpr size_t kAutoAlignedMinBytes = 1024u * 1024u;

  explicit FeatureCache(const FeatureCacheOptions& opts = feature_cache_options_from_env());

  bool enabled() const { return opts_.enabled; }
  const std::string& root() const { return opts_.root; }
  uint64_t budget_bytes() const { return opts_.budget_bytes; }
  CacheCodec write_codec() const { return opts_.codec; }

  /// Reads and validates an entry into `out_payload`. A missing or corrupt entry returns
  /// false; corrupt files are removed so the caller can fall back to a live encode.
  bool get(const std::string& key, std::vector<uint8_t>& out_payload, double* out_load_ms = nullptr);

  /// Validated zero-copy read of `key`. A `raw_aligned` entry is `mmap`ed and returned
  /// as a page-aligned read-only view (`MappedEntry::is_mapped()`); every other codec
  /// (and any host whose `mmap` base is not 16 KiB aligned) is decoded into an owned copy
  /// byte-identical to `get()`. `verify` selects CRC32 over the payload bytes
  /// (`CacheVerify::Full`, default) versus header/key/length/alignment only
  /// (`CacheVerify::BoundsOnly`). Missing or corrupt entries return false, and corrupt
  /// files are removed, exactly like `get()`.
  bool get_mapped(const std::string& key,
                  MappedEntry& out_entry,
                  double* out_load_ms = nullptr,
                  CacheVerify verify = CacheVerify::Full);

  /// Atomically stores `payload` under `key` with `FeatureCacheOptions::codec`:
  /// `RawAligned` writes a page-aligned uncompressed payload, `Lz4` compresses with LZ4
  /// when it shrinks the payload (falling back to unaligned raw when it does not),
  /// `Raw` writes it unaligned uncompressed, `Auto` chooses per payload, then the LRU
  /// byte budget is enforced.
  bool put(const std::string& key, const uint8_t* payload, size_t len, double* out_store_ms = nullptr);

  /// Same as `put()`, but `codec` overrides the configured write codec for this entry.
  /// `Auto` keeps LZ4 only when it removes at least 1/8 of the payload, so the large
  /// incompressible tensors stay page-aligned and zero-copy readable while the small
  /// compressible ones keep their 0.02x-0.5x disk footprint. A valid
  /// `BLAZINGTABLE_BTCACHE_CODEC` token still wins over a per-call `Auto`.
  bool put_with_codec(const std::string& key,
                      const uint8_t* payload,
                      size_t len,
                      CacheCodec codec,
                      double* out_store_ms = nullptr);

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
  mutable uint64_t mapped_hits_ = 0;
  mutable uint64_t mapped_fallbacks_ = 0;
};

}  // namespace bt
