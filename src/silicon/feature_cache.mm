#include "silicon/feature_cache.h"

#include "core/time_util.h"

#include <CommonCrypto/CommonDigest.h>
#include <compression.h>
#include <zlib.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

#include <unistd.h>

namespace bt {

namespace {

namespace fs = std::filesystem;

constexpr char kMagic[8] = {'B', 'T', 'C', 'A', 'C', 'H', 'E', '1'};
constexpr uint32_t kVersion = 1u;
constexpr uint32_t kCodecRaw = 0u;
constexpr uint32_t kCodecLz4 = 1u;
constexpr size_t kShaHotVerifyLimit = 8u * 1024u * 1024u;
constexpr uint64_t kMaxEntryBytes = 512ull * 1024ull * 1024ull;

#pragma pack(push, 1)
struct BtcacheHeader {
  char magic[8];
  uint32_t version;
  uint32_t header_bytes;
  uint32_t codec;
  uint32_t reserved;
  uint64_t raw_bytes;
  uint64_t stored_bytes;
  uint32_t crc32;
  uint8_t sha256[32];
  uint8_t key[32];
};
#pragma pack(pop)

static_assert(sizeof(BtcacheHeader) == 108, "BtcacheHeader must stay packed");

std::atomic<uint64_t> g_tmp_counter{0};

bool hex_nibble(char c, uint8_t& out) {
  if (c >= '0' && c <= '9') { out = uint8_t(c - '0'); return true; }
  if (c >= 'a' && c <= 'f') { out = uint8_t(10 + (c - 'a')); return true; }
  if (c >= 'A' && c <= 'F') { out = uint8_t(10 + (c - 'A')); return true; }
  return false;
}

bool key_to_bytes(const std::string& key, uint8_t out[32]) {
  if (key.size() != 64) return false;
  for (size_t i = 0; i < 32; ++i) {
    uint8_t hi = 0, lo = 0;
    if (!hex_nibble(key[i * 2], hi) || !hex_nibble(key[i * 2 + 1], lo)) return false;
    out[i] = uint8_t((hi << 4) | lo);
  }
  return true;
}

std::string lower_hex_key(const std::string& key) {
  std::string out = key;
  for (char& c : out) {
    if (c >= 'A' && c <= 'F') c = char(c - 'A' + 'a');
  }
  return out;
}

void sha256_update_chunked(CC_SHA256_CTX& ctx, const void* data, size_t len) {
  const uint8_t* p = static_cast<const uint8_t*>(data);
  while (len > 0) {
    const CC_LONG chunk = CC_LONG(std::min<size_t>(len, size_t(1u << 30)));
    CC_SHA256_Update(&ctx, p, chunk);
    p += chunk;
    len -= chunk;
  }
}

void sha256_hex_bytes(const uint8_t digest[32], char out_hex[65]) {
  static const char* kHex = "0123456789abcdef";
  for (int i = 0; i < 32; ++i) {
    out_hex[i * 2] = kHex[digest[i] >> 4];
    out_hex[i * 2 + 1] = kHex[digest[i] & 0x0F];
  }
  out_hex[64] = '\0';
}

uint32_t crc32_bytes(const uint8_t* data, size_t len) {
  uLong crc = crc32(0L, Z_NULL, 0);
  const uInt max_chunk = 1u << 30;
  const uint8_t* p = data;
  size_t remaining = len;
  while (remaining > 0) {
    const uInt chunk = uInt(std::min<size_t>(remaining, max_chunk));
    crc = crc32(crc, p, chunk);
    p += chunk;
    remaining -= chunk;
  }
  return uint32_t(crc);
}

/// Parsed env budget token: `present` separates "genuinely omitted" (keep the
/// configured default) from "present but malformed" (rejected loudly).
struct EnvU64 {
  bool present = false;
  bool valid = false;
  uint64_t value = 0;
};

EnvU64 parse_env_u64(const char* name) {
  EnvU64 out;
  const char* v = std::getenv(name);
  if (!v || v[0] == '\0') return out;
  out.present = true;
  // WHY: strtoull silently wraps a leading '-' into a huge value and stops at the
  // WHY: first non-digit ("2GB" -> 2), so the whole token has to be validated here.
  if (v[0] == '-' || v[0] == ' ' || v[0] == '\t' || v[0] == '\n') return out;
  char* end = nullptr;
  errno = 0;
  const unsigned long long parsed = std::strtoull(v, &end, 10);
  if (errno != 0 || end == v || *end != '\0') return out;
  if (v[0] == '+') return out;
  out.value = uint64_t(parsed);
  out.valid = true;
  return out;
}

void warn_invalid_budget(const char* name, const char* raw, const char* why, uint64_t kept) {
  std::fprintf(stderr,
               "[FEATURE_CACHE_INVALID_BUDGET] %s='%s' %s; keeping the default budget of %llu "
               "bytes\n",
               name, raw ? raw : "", why, static_cast<unsigned long long>(kept));
}

bool parse_env_bool(const char* name, bool def) {
  const char* v = std::getenv(name);
  if (!v || v[0] == '\0') return def;
  std::string s(v);
  for (char& c : s) {
    if (c >= 'A' && c <= 'Z') c = char(c - 'A' + 'a');
  }
  if (s == "0" || s == "false" || s == "no" || s == "off") return false;
  if (s == "1" || s == "true" || s == "yes" || s == "on") return true;
  return def;
}

std::string default_root() {
  const char* home = std::getenv("HOME");
  if (home && home[0] != '\0') {
    return (fs::path(home) / ".local" / "share" / "blazingtable" / "cache" / ".btcache").string();
  }
  const char* tmpdir = std::getenv("TMPDIR");
  if (tmpdir && tmpdir[0] != '\0') {
    return (fs::path(tmpdir) / "blazingtable_btcache").string();
  }
  return (fs::temp_directory_path() / "blazingtable_btcache").string();
}

struct EntryStat {
  fs::path path;
  uint64_t bytes = 0;
  fs::file_time_type mtime{};
};

std::vector<EntryStat> scan_entries(const std::string& root) {
  std::vector<EntryStat> out;
  std::error_code ec;
  if (root.empty() || !fs::is_directory(root, ec)) return out;
  for (const auto& entry : fs::directory_iterator(root, ec)) {
    if (ec) break;
    if (!entry.is_regular_file(ec)) continue;
    const fs::path p = entry.path();
    if (p.extension().string() != ".btf") continue;
    std::error_code sec;
    const uint64_t sz = uint64_t(fs::file_size(p, sec));
    if (sec) continue;
    EntryStat st;
    st.path = p;
    st.bytes = sz;
    st.mtime = fs::last_write_time(p, sec);
    if (sec) st.mtime = fs::file_time_type::min();
    out.push_back(std::move(st));
  }
  std::sort(out.begin(), out.end(), [](const EntryStat& a, const EntryStat& b) {
    if (a.mtime != b.mtime) return a.mtime < b.mtime;
    return a.path.filename().string() < b.path.filename().string();
  });
  return out;
}

bool read_entry_file(const fs::path& path,
                     const uint8_t expected_key[32],
                     bool verify_sha_all,
                     std::vector<uint8_t>& out_payload,
                     std::string* err) {
  std::error_code ec;
  if (!fs::is_regular_file(path, ec)) {
    if (err) *err = "missing";
    return false;
  }
  const uint64_t file_size = uint64_t(fs::file_size(path, ec));
  if (ec || file_size < sizeof(BtcacheHeader)) {
    if (err) *err = "bad_size";
    return false;
  }
  std::ifstream ifs(path, std::ios::binary);
  if (!ifs.is_open()) {
    if (err) *err = "open_failed";
    return false;
  }
  BtcacheHeader hdr{};
  ifs.read(reinterpret_cast<char*>(&hdr), std::streamsize(sizeof(hdr)));
  if (!ifs.good() || std::memcmp(hdr.magic, kMagic, 8) != 0 ||
      hdr.version != kVersion || hdr.header_bytes != uint32_t(sizeof(hdr)) ||
      hdr.reserved != 0u ||
      (hdr.codec != kCodecRaw && hdr.codec != kCodecLz4)) {
    if (err) *err = "bad_header";
    return false;
  }
  if (expected_key && std::memcmp(hdr.key, expected_key, 32) != 0) {
    if (err) *err = "key_mismatch";
    return false;
  }
  if (hdr.raw_bytes == 0 || hdr.raw_bytes > kMaxEntryBytes || hdr.stored_bytes == 0 ||
      hdr.stored_bytes > kMaxEntryBytes) {
    if (err) *err = "bad_payload_size";
    return false;
  }
  if (file_size != uint64_t(sizeof(BtcacheHeader)) + hdr.stored_bytes) {
    if (err) *err = "trailing_or_short";
    return false;
  }

  std::vector<uint8_t> stored(size_t(hdr.stored_bytes));
  ifs.read(reinterpret_cast<char*>(stored.data()), std::streamsize(stored.size()));
  if (!ifs.good()) {
    if (err) *err = "short_read";
    return false;
  }

  out_payload.resize(size_t(hdr.raw_bytes));
  if (hdr.codec == kCodecLz4) {
    const size_t decoded = compression_decode_buffer(out_payload.data(), out_payload.size(),
                                                     stored.data(), stored.size(), nullptr,
                                                     COMPRESSION_LZ4);
    if (decoded != out_payload.size()) {
      if (err) *err = "lz4_decode_failed";
      return false;
    }
  } else {
    if (stored.size() != out_payload.size()) {
      if (err) *err = "raw_size_mismatch";
      return false;
    }
    std::memcpy(out_payload.data(), stored.data(), stored.size());
  }

  if (crc32_bytes(out_payload.data(), out_payload.size()) != hdr.crc32) {
    if (err) *err = "crc_mismatch";
    return false;
  }
  if (verify_sha_all || out_payload.size() <= kShaHotVerifyLimit) {
    uint8_t digest[32];
    CC_SHA256_CTX ctx;
    CC_SHA256_Init(&ctx);
    sha256_update_chunked(ctx, out_payload.data(), out_payload.size());
    CC_SHA256_Final(digest, &ctx);
    if (std::memcmp(digest, hdr.sha256, 32) != 0) {
      if (err) *err = "sha256_mismatch";
      return false;
    }
  }
  return true;
}

}  // namespace

FeatureCacheOptions feature_cache_options_from_env() {
  FeatureCacheOptions opts;
  opts.enabled = parse_env_bool("BLAZINGTABLE_FEATURE_CACHE", true);
  const char* dir = std::getenv("BLAZINGTABLE_BTCACHE_DIR");
  opts.root = (dir && dir[0] != '\0') ? std::string(dir) : default_root();
  // WHY: bytes take precedence over MiB (see feature_cache.h); an omitted or zero
  // WHY: token keeps the configured default, a malformed one is rejected loudly
  // WHY: and never silently becomes a different budget.
  const EnvU64 bytes_env = parse_env_u64("BLAZINGTABLE_BTCACHE_BUDGET_BYTES");
  const EnvU64 mb_env = parse_env_u64("BLAZINGTABLE_BTCACHE_BUDGET_MB");
  if (bytes_env.present && !bytes_env.valid) {
    warn_invalid_budget("BLAZINGTABLE_BTCACHE_BUDGET_BYTES",
                        std::getenv("BLAZINGTABLE_BTCACHE_BUDGET_BYTES"),
                        "is not a non-negative integer byte count", opts.budget_bytes);
    return opts;
  }
  if (bytes_env.valid && bytes_env.value > 0) {
    opts.budget_bytes = bytes_env.value;
    return opts;
  }
  if (mb_env.present && !mb_env.valid) {
    warn_invalid_budget("BLAZINGTABLE_BTCACHE_BUDGET_MB",
                        std::getenv("BLAZINGTABLE_BTCACHE_BUDGET_MB"),
                        "is not a non-negative integer MiB count", opts.budget_bytes);
    return opts;
  }
  if (mb_env.valid && mb_env.value > 0) {
    constexpr uint64_t kMaxBudgetMb = (1ull << 50) / (1024ull * 1024ull);
    if (mb_env.value > kMaxBudgetMb) {
      warn_invalid_budget("BLAZINGTABLE_BTCACHE_BUDGET_MB",
                          std::getenv("BLAZINGTABLE_BTCACHE_BUDGET_MB"),
                          "exceeds the 1 PiB budget ceiling", opts.budget_bytes);
      return opts;
    }
    opts.budget_bytes = mb_env.value * 1024ull * 1024ull;
  }
  return opts;
}

FeatureCache::FeatureCache(const FeatureCacheOptions& opts) : opts_(opts) {}

std::string FeatureCache::sha256_hex(const void* data, size_t len) {
  uint8_t digest[32];
  CC_SHA256_CTX ctx;
  CC_SHA256_Init(&ctx);
  if (data && len > 0) sha256_update_chunked(ctx, data, len);
  CC_SHA256_Final(digest, &ctx);
  char hex[65];
  sha256_hex_bytes(digest, hex);
  return std::string(hex, 64);
}

std::string FeatureCache::make_key(const uint8_t* frame_pixels,
                                   size_t frame_bytes,
                                   uint32_t w,
                                   uint32_t h,
                                   uint32_t channels,
                                   bool is_bgra,
                                   uint32_t exif_orientation,
                                   const std::string& encoder_id,
                                   const std::string& encoder_version) {
  CC_SHA256_CTX ctx;
  CC_SHA256_Init(&ctx);
  auto mix_bytes = [&](const void* data, size_t len) {
    if (len > 0) sha256_update_chunked(ctx, data, len);
  };
  auto mix_u32 = [&](uint32_t v) { mix_bytes(&v, sizeof(v)); };
  auto mix_u64 = [&](uint64_t v) { mix_bytes(&v, sizeof(v)); };
  auto mix_str = [&](const std::string& s) {
    mix_u64(uint64_t(s.size()));
    mix_bytes(s.data(), s.size());
  };

  mix_str("btcache-key-v1");
  mix_str(encoder_id);
  mix_str(encoder_version);

  const uint32_t orient_norm =
      (exif_orientation == 3u || exif_orientation == 6u || exif_orientation == 8u) ? exif_orientation : 1u;
  const uint32_t norm_w = (orient_norm == 6u || orient_norm == 8u) ? h : w;
  const uint32_t norm_h = (orient_norm == 6u || orient_norm == 8u) ? w : h;
  mix_u32(w);
  mix_u32(h);
  mix_u32(channels);
  mix_u32(is_bgra ? 1u : 0u);
  mix_u32(orient_norm);
  mix_u32(norm_w);
  mix_u32(norm_h);
  mix_u64(uint64_t(frame_bytes));
  if (frame_pixels && frame_bytes > 0) mix_bytes(frame_pixels, frame_bytes);

  uint8_t digest[32];
  CC_SHA256_Final(digest, &ctx);
  char hex[65];
  sha256_hex_bytes(digest, hex);
  return std::string(hex, 64);
}

bool FeatureCache::get(const std::string& key, std::vector<uint8_t>& out_payload, double* out_load_ms) {
  if (!opts_.enabled || opts_.root.empty()) {
    ++misses_;
    return false;
  }
  const std::string norm = lower_hex_key(key);
  uint8_t key_bytes[32];
  if (!key_to_bytes(norm, key_bytes)) {
    ++misses_;
    return false;
  }
  const fs::path path = fs::path(opts_.root) / (norm + ".btf");
  const double t0 = now_ms();
  std::string why;
  const bool ok = read_entry_file(path, key_bytes, false, out_payload, &why);
  const double elapsed = now_ms() - t0;
  if (!ok) {
    ++misses_;
    std::error_code ec;
    if (why != "missing" && fs::exists(path, ec)) {
      fs::remove(path, ec);
      ++corrupt_evictions_;
    }
    return false;
  }
  std::error_code ec;
  const fs::file_time_type now_ft = fs::file_time_type::clock::now();
  fs::last_write_time(path, now_ft, ec);
  ++hits_;
  if (out_load_ms) *out_load_ms = elapsed;
  return true;
}

bool FeatureCache::put(const std::string& key, const uint8_t* payload, size_t len, double* out_store_ms) {
  if (!opts_.enabled || opts_.root.empty() || !payload || len == 0 || len > kMaxEntryBytes) {
    return false;
  }
  const std::string norm = lower_hex_key(key);
  uint8_t key_bytes[32];
  if (!key_to_bytes(norm, key_bytes)) return false;
  const double t0 = now_ms();

  std::vector<uint8_t> compressed;
  const uint8_t* stored_ptr = payload;
  size_t stored_bytes = len;
  uint32_t codec = kCodecRaw;
  if (len >= 64) {
    const size_t cap = len + len / 8 + 65536;
    compressed.resize(cap);
    const size_t enc = compression_encode_buffer(compressed.data(), cap, payload, len, nullptr,
                                                COMPRESSION_LZ4);
    if (enc > 0 && enc < len) {
      codec = kCodecLz4;
      stored_bytes = enc;
      compressed.resize(enc);
      stored_ptr = compressed.data();
    } else {
      compressed.clear();
      compressed.shrink_to_fit();
    }
  }

  const uint64_t entry_bytes = uint64_t(sizeof(BtcacheHeader)) + stored_bytes;
  if (opts_.budget_bytes > 0 && entry_bytes > opts_.budget_bytes) return false;

  BtcacheHeader hdr{};
  std::memcpy(hdr.magic, kMagic, 8);
  hdr.version = kVersion;
  hdr.header_bytes = uint32_t(sizeof(BtcacheHeader));
  hdr.codec = codec;
  hdr.reserved = 0u;
  hdr.raw_bytes = uint64_t(len);
  hdr.stored_bytes = uint64_t(stored_bytes);
  hdr.crc32 = crc32_bytes(payload, len);
  {
    CC_SHA256_CTX ctx;
    CC_SHA256_Init(&ctx);
    sha256_update_chunked(ctx, payload, len);
    CC_SHA256_Final(hdr.sha256, &ctx);
  }
  std::memcpy(hdr.key, key_bytes, 32);

  std::error_code ec;
  fs::create_directories(opts_.root, ec);
  if (ec) return false;
  const fs::path dst = fs::path(opts_.root) / (norm + ".btf");
  const fs::path tmp = fs::path(opts_.root) /
                       (norm + ".tmp." + std::to_string(long(::getpid())) + "." +
                        std::to_string(uint64_t(g_tmp_counter.fetch_add(1))));
  {
    std::ofstream ofs(tmp, std::ios::binary | std::ios::trunc);
    if (!ofs.is_open()) return false;
    ofs.write(reinterpret_cast<const char*>(&hdr), std::streamsize(sizeof(hdr)));
    ofs.write(reinterpret_cast<const char*>(stored_ptr), std::streamsize(stored_bytes));
    ofs.flush();
    if (!ofs.good()) {
      ofs.close();
      fs::remove(tmp, ec);
      return false;
    }
  }
  fs::rename(tmp, dst, ec);
  if (ec) {
    fs::remove(tmp, ec);
    return false;
  }
  {
    std::error_code tec;
    fs::last_write_time(dst, fs::file_time_type::clock::now(), tec);
  }
  ++writes_;
  if (out_store_ms) *out_store_ms = now_ms() - t0;
  evict_to_budget(0);
  return true;
}

bool FeatureCache::erase(const std::string& key) {
  const std::string norm = lower_hex_key(key);
  uint8_t key_bytes[32];
  if (!key_to_bytes(norm, key_bytes) || opts_.root.empty()) return false;
  std::error_code ec;
  return fs::remove(fs::path(opts_.root) / (norm + ".btf"), ec) && !ec;
}

bool FeatureCache::verify_and_repair(uint64_t* entries_out, uint64_t* corrupt_removed_out) {
  uint64_t scanned = 0;
  uint64_t removed = 0;
  for (const EntryStat& st : scan_entries(opts_.root)) {
    ++scanned;
    const std::string stem = st.path.stem().string();
    uint8_t key_bytes[32];
    std::vector<uint8_t> payload;
    std::string why;
    const bool ok = key_to_bytes(lower_hex_key(stem), key_bytes) &&
                    read_entry_file(st.path, key_bytes, true, payload, &why);
    if (!ok) {
      std::error_code ec;
      if (fs::remove(st.path, ec) && !ec) {
        ++removed;
        ++corrupt_evictions_;
      }
    }
  }
  if (entries_out) *entries_out = scanned;
  if (corrupt_removed_out) *corrupt_removed_out = removed;
  return true;
}

uint64_t FeatureCache::evict_to_budget(uint64_t budget_bytes_override) {
  const uint64_t budget = budget_bytes_override > 0 ? budget_bytes_override : opts_.budget_bytes;
  if (budget == 0) return 0;
  std::vector<EntryStat> entries = scan_entries(opts_.root);
  uint64_t total = 0;
  for (const auto& e : entries) total += e.bytes;
  uint64_t removed = 0;
  for (const auto& e : entries) {
    if (total <= budget) break;
    std::error_code ec;
    if (fs::remove(e.path, ec) && !ec) {
      total -= e.bytes;
      ++removed;
    }
  }
  evictions_ += removed;
  budget_evictions_ += removed;
  return removed;
}

uint64_t FeatureCache::evict_all() {
  uint64_t removed = 0;
  std::error_code ec;
  if (opts_.root.empty() || !fs::is_directory(opts_.root, ec)) return 0;
  for (const auto& entry : fs::directory_iterator(opts_.root, ec)) {
    if (ec) break;
    if (!entry.is_regular_file(ec)) continue;
    const fs::path p = entry.path();
    const std::string name = p.filename().string();
    const bool is_entry = p.extension().string() == ".btf";
    const bool is_tmp = name.find(".tmp.") != std::string::npos;
    if (!is_entry && !is_tmp) continue;
    std::error_code rec;
    if (fs::remove(p, rec) && !rec) ++removed;
  }
  evictions_ += removed;
  return removed;
}

std::string FeatureCache::stats_json(bool include_entries) const {
  const std::vector<EntryStat> entries = scan_entries(opts_.root);
  uint64_t total = 0;
  for (const auto& e : entries) total += e.bytes;
  std::string out;
  out.reserve(360 + (include_entries ? entries.size() * 68 : 0));
  out += "{\"enabled\":";
  out += opts_.enabled ? "true" : "false";
  out += ",\"entries\":" + std::to_string(entries.size());
  out += ",\"bytes\":" + std::to_string(total);
  out += ",\"budget_bytes\":" + std::to_string(opts_.budget_bytes);
  out += ",\"hits\":" + std::to_string(hits_);
  out += ",\"misses\":" + std::to_string(misses_);
  out += ",\"writes\":" + std::to_string(writes_);
  out += ",\"evictions\":" + std::to_string(evictions_);
  out += ",\"budget_evictions\":" + std::to_string(budget_evictions_);
  out += ",\"corrupt_evictions\":" + std::to_string(corrupt_evictions_);
  out += ",\"codec\":\"lz4\"";
  if (include_entries) {
    out += ",\"keys\":[";
    for (size_t i = 0; i < entries.size(); ++i) {
      if (i) out += ",";
      out += "\"";
      out += entries[i].path.stem().string();
      out += "\"";
    }
    out += "]";
  }
  out += "}";
  return out;
}

}  // namespace bt
