#include "silicon/feature_cache.h"

#include "core/time_util.h"
#include "platform/platform_compat.h"

#if defined(__APPLE__)
#include <CommonCrypto/CommonDigest.h>
#else
#include <openssl/evp.h>
#endif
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

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace bt {

namespace {

namespace fs = std::filesystem;

constexpr char kMagic[8] = {'B', 'T', 'C', 'A', 'C', 'H', 'E', '1'};
// WHY: v1 stays byte-identical for every entry already on disk; v2 only appends
// WHY: payload_offset and is written for 16 KiB page-aligned uncompressed entries.
constexpr uint32_t kVersionV1 = 1u;
constexpr uint32_t kVersionV2 = 2u;
constexpr uint32_t kCodecRaw = 0u;
constexpr uint32_t kCodecLz4 = 1u;
constexpr uint32_t kCodecRawAligned = 2u;
constexpr uint64_t kPayloadAlign = 16384ull;
constexpr size_t kShaHotVerifyLimit = 8u * 1024u * 1024u;
constexpr uint64_t kMaxEntryBytes = 512ull * 1024ull * 1024ull;
constexpr uint64_t kMaxPayloadOffset = kMaxEntryBytes + kPayloadAlign;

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

struct BtcacheHeaderV2 {
  BtcacheHeader v1;
  uint64_t payload_offset;
};
#pragma pack(pop)

static_assert(sizeof(BtcacheHeader) == 108, "BtcacheHeader must stay packed");
static_assert(sizeof(BtcacheHeaderV2) == 116, "BtcacheHeaderV2 must extend v1 by payload_offset");
static_assert(FeatureCache::kPayloadAlignment == kPayloadAlign,
              "header contract and store must agree on the 16 KiB payload alignment");

std::atomic<uint64_t> g_tmp_counter{0};

uint64_t align_up_u64(uint64_t value, uint64_t alignment) {
  return ((value + alignment - 1u) / alignment) * alignment;
}

CacheCodec codec_from_header(uint32_t codec) {
  if (codec == kCodecRaw) return CacheCodec::Raw;
  if (codec == kCodecLz4) return CacheCodec::Lz4;
  return CacheCodec::RawAligned;
}

/// Version-agnostic view of a validated entry header: byte offset, sizes and hashes,
/// with `payload_offset` already resolved for the on-disk version.
struct ParsedHeader {
  uint32_t version = 0;
  uint32_t codec = 0;
  uint64_t raw_bytes = 0;
  uint64_t stored_bytes = 0;
  uint64_t payload_offset = 0;
  uint32_t crc32 = 0;
  uint8_t sha256[32] = {0};
  uint8_t key[32] = {0};
};

/// Fail-closed header and length validation. Unknown version/codec, a misaligned or
/// out-of-range payload offset, a payload size mismatch, or a file that is short or
/// carries trailing bytes all reject the entry before a single payload byte is trusted.
bool parse_entry_header(const uint8_t* bytes,
                        size_t have,
                        uint64_t file_size,
                        ParsedHeader& out,
                        std::string* err) {
  const auto fail = [&](const char* token) {
    if (err) *err = token;
    return false;
  };
  if (have < sizeof(BtcacheHeader)) return fail("bad_size");
  BtcacheHeader v1{};
  std::memcpy(&v1, bytes, sizeof(v1));
  if (std::memcmp(v1.magic, kMagic, 8) != 0 || v1.reserved != 0u) return fail("bad_header");
  if (v1.version != kVersionV1 && v1.version != kVersionV2) return fail("bad_header");
  const bool aligned_codec = v1.codec == kCodecRawAligned;
  if (v1.codec != kCodecRaw && v1.codec != kCodecLz4 && !aligned_codec) return fail("bad_header");
  // WHY: only the v2 header records payload_offset, so a page-aligned payload can
  // WHY: never be smuggled into a v1 entry whose implied offset is 108 bytes.
  if (aligned_codec && v1.version != kVersionV2) return fail("bad_header");
  const uint32_t expected_header_bytes =
      uint32_t(v1.version == kVersionV1 ? sizeof(BtcacheHeader) : sizeof(BtcacheHeaderV2));
  if (v1.header_bytes != expected_header_bytes) return fail("bad_header");

  uint64_t payload_offset = uint64_t(sizeof(BtcacheHeader));
  if (v1.version == kVersionV2) {
    if (have < sizeof(BtcacheHeaderV2)) return fail("bad_size");
    BtcacheHeaderV2 v2{};
    std::memcpy(&v2, bytes, sizeof(v2));
    payload_offset = v2.payload_offset;
  }
  if (v1.raw_bytes == 0 || v1.raw_bytes > kMaxEntryBytes || v1.stored_bytes == 0 ||
      v1.stored_bytes > kMaxEntryBytes) {
    return fail("bad_payload_size");
  }
  if (payload_offset < uint64_t(v1.header_bytes) || payload_offset > kMaxPayloadOffset) {
    return fail("bad_payload_offset");
  }
  if (aligned_codec) {
    if (payload_offset % kPayloadAlign != 0) return fail("bad_alignment");
    if (v1.stored_bytes != v1.raw_bytes) return fail("raw_size_mismatch");
  } else if (payload_offset != uint64_t(v1.header_bytes)) {
    return fail("bad_payload_offset");
  }
  // WHY: both operands are bounded above, so this sum cannot wrap; the single equality
  // WHY: is what rejects truncation and trailing garbage.
  const uint64_t expected_file_size = payload_offset + v1.stored_bytes;
  if (file_size != expected_file_size) return fail("trailing_or_short");

  out.version = v1.version;
  out.codec = v1.codec;
  out.raw_bytes = v1.raw_bytes;
  out.stored_bytes = v1.stored_bytes;
  out.payload_offset = payload_offset;
  out.crc32 = v1.crc32;
  std::memcpy(out.sha256, v1.sha256, 32);
  std::memcpy(out.key, v1.key, 32);
  return true;
}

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

struct Sha256Stream {
#if defined(__APPLE__)
  CC_SHA256_CTX ctx{};
  Sha256Stream() { CC_SHA256_Init(&ctx); }
  void update(const void* data, size_t len) {
    const uint8_t* p = static_cast<const uint8_t*>(data);
    while (len > 0) {
      const CC_LONG chunk = CC_LONG(std::min<size_t>(len, size_t(1u << 30)));
      CC_SHA256_Update(&ctx, p, chunk);
      p += chunk;
      len -= chunk;
    }
  }
  void final(uint8_t digest[32]) { CC_SHA256_Final(digest, &ctx); }
#else
  EVP_MD_CTX* ctx = nullptr;
  Sha256Stream() : ctx(EVP_MD_CTX_new()) {
    if (ctx) EVP_DigestInit_ex(ctx, EVP_sha256(), nullptr);
  }
  ~Sha256Stream() {
    if (ctx) EVP_MD_CTX_free(ctx);
  }
  Sha256Stream(const Sha256Stream&) = delete;
  Sha256Stream& operator=(const Sha256Stream&) = delete;
  void update(const void* data, size_t len) {
    if (!ctx) return;
    const uint8_t* p = static_cast<const uint8_t*>(data);
    while (len > 0) {
      const size_t chunk = std::min<size_t>(len, size_t(1u << 30));
      EVP_DigestUpdate(ctx, p, chunk);
      p += chunk;
      len -= chunk;
    }
  }
  void final(uint8_t digest[32]) {
    unsigned int out_len = 0;
    if (ctx) EVP_DigestFinal_ex(ctx, digest, &out_len);
  }
#endif
};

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
                     CacheCodec* out_codec,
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
  uint8_t header_bytes[sizeof(BtcacheHeaderV2)];
  const size_t header_have = size_t(std::min<uint64_t>(file_size, sizeof(header_bytes)));
  ifs.read(reinterpret_cast<char*>(header_bytes), std::streamsize(header_have));
  if (!ifs.good()) {
    if (err) *err = "bad_header";
    return false;
  }
  ParsedHeader hdr;
  if (!parse_entry_header(header_bytes, header_have, file_size, hdr, err)) return false;
  if (expected_key && std::memcmp(hdr.key, expected_key, 32) != 0) {
    if (err) *err = "key_mismatch";
    return false;
  }

  std::vector<uint8_t> stored(size_t(hdr.stored_bytes));
  ifs.seekg(std::streamoff(hdr.payload_offset), std::ios::beg);
  ifs.read(reinterpret_cast<char*>(stored.data()), std::streamsize(stored.size()));
  if (!ifs.good()) {
    if (err) *err = "short_read";
    return false;
  }

  out_payload.resize(size_t(hdr.raw_bytes));
  if (hdr.codec == kCodecLz4) {
    const size_t decoded = platform::lz4_decompress(stored.data(), stored.size(),
                                                    out_payload.data(), out_payload.size());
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
    Sha256Stream sha;
    sha.update(out_payload.data(), out_payload.size());
    sha.final(digest);
    if (std::memcmp(digest, hdr.sha256, 32) != 0) {
      if (err) *err = "sha256_mismatch";
      return false;
    }
  }
  if (out_codec) *out_codec = codec_from_header(hdr.codec);
  return true;
}

/// Validated `mmap` of one page-aligned `raw_aligned` entry, before ownership moves
/// into a `MappedEntry`. The caller adopts it (or `munmap`s it) on every path.
struct MappedMapping {
  void* map_base = nullptr;
  size_t map_len = 0;
  uint64_t payload_offset = 0;
  uint64_t payload_len = 0;
  bool verified = false;
};

/// Maps one page-aligned `raw_aligned` entry as a read-only view. Returns false with
/// `*err = "not_mappable"` for a legacy codec or a host whose `mmap` base is not
/// 16 KiB aligned, so the caller decodes it into an owned copy instead of a bad view.
bool map_entry_file(const fs::path& path,
                    const uint8_t expected_key[32],
                    CacheVerify verify,
                    MappedMapping& out,
                    std::string* err) {
  std::error_code ec;
  if (!fs::is_regular_file(path, ec)) {
    if (err) *err = "missing";
    return false;
  }
  const int fd = ::open(path.c_str(), O_RDONLY);
  if (fd < 0) {
    if (err) *err = "open_failed";
    return false;
  }
  struct stat st {};
  if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size <= 0 ||
      uint64_t(st.st_size) < sizeof(BtcacheHeader)) {
    ::close(fd);
    if (err) *err = "bad_size";
    return false;
  }
  const uint64_t file_size = uint64_t(st.st_size);
  uint8_t header_bytes[sizeof(BtcacheHeaderV2)];
  const size_t header_have = size_t(std::min<uint64_t>(file_size, sizeof(header_bytes)));
  if (::pread(fd, header_bytes, header_have, 0) != ssize_t(header_have)) {
    ::close(fd);
    if (err) *err = "bad_header";
    return false;
  }
  ParsedHeader hdr;
  if (!parse_entry_header(header_bytes, header_have, file_size, hdr, err)) {
    ::close(fd);
    return false;
  }
  if (std::memcmp(hdr.key, expected_key, 32) != 0) {
    ::close(fd);
    if (err) *err = "key_mismatch";
    return false;
  }
  if (hdr.codec != kCodecRawAligned) {
    ::close(fd);
    if (err) *err = "not_mappable";
    return false;
  }
  void* map = ::mmap(nullptr, size_t(file_size), PROT_READ, MAP_PRIVATE, fd, 0);
  ::close(fd);
  if (map == MAP_FAILED) {
    if (err) *err = "mmap_failed";
    return false;
  }
  const uint8_t* payload = static_cast<const uint8_t*>(map) + size_t(hdr.payload_offset);
  // WHY: a 16 KiB page host always returns a 16 KiB aligned base, but the guarantee
  // WHY: is checked rather than assumed; a 4 KiB base host falls back to the owned
  // WHY: decode path instead of handing out a pointer that only looks aligned.
  if (reinterpret_cast<uintptr_t>(payload) % kPayloadAlign != 0) {
    ::munmap(map, size_t(file_size));
    if (err) *err = "not_mappable";
    return false;
  }
  bool verified = false;
  if (verify == CacheVerify::Full) {
    if (crc32_bytes(payload, size_t(hdr.stored_bytes)) != hdr.crc32) {
      ::munmap(map, size_t(file_size));
      if (err) *err = "crc_mismatch";
      return false;
    }
    if (hdr.raw_bytes <= kShaHotVerifyLimit) {
      uint8_t digest[32];
      Sha256Stream sha;
      sha.update(payload, size_t(hdr.raw_bytes));
      sha.final(digest);
      if (std::memcmp(digest, hdr.sha256, 32) != 0) {
        ::munmap(map, size_t(file_size));
        if (err) *err = "sha256_mismatch";
        return false;
      }
    }
    verified = true;
  }
  out.map_base = map;
  out.map_len = size_t(file_size);
  out.payload_offset = hdr.payload_offset;
  out.payload_len = hdr.raw_bytes;
  out.verified = verified;
  return true;
}

/// Counts entries written with the 16 KiB aligned codec, from their on-disk headers.
uint64_t count_raw_aligned_entries(const std::vector<EntryStat>& entries) {
  uint64_t count = 0;
  for (const EntryStat& e : entries) {
    std::ifstream ifs(e.path, std::ios::binary);
    if (!ifs.is_open()) continue;
    uint8_t head[20] = {0};
    ifs.read(reinterpret_cast<char*>(head), std::streamsize(sizeof(head)));
    if (!ifs.good()) continue;
    uint32_t version = 0;
    uint32_t codec = 0;
    std::memcpy(&version, head + 8, 4);
    std::memcpy(&codec, head + 16, 4);
    if (std::memcmp(head, kMagic, 8) == 0 && version == kVersionV2 && codec == kCodecRawAligned) {
      ++count;
    }
  }
  return count;
}

}  // namespace

/// Parses one codec token; `valid_out` tells the caller whether the env var carried a
/// value that was accepted (which is what arms the operator override).
static CacheCodec parse_env_codec(const char* name, CacheCodec def, bool* valid_out) {
  if (valid_out) *valid_out = false;
  const char* v = std::getenv(name);
  if (!v || v[0] == '\0') return def;
  std::string s(v);
  for (char& c : s) {
    if (c >= 'A' && c <= 'Z') c = char(c - 'A' + 'a');
  }
  if (s == "lz4") {
    if (valid_out) *valid_out = true;
    return CacheCodec::Lz4;
  }
  if (s == "raw_aligned") {
    if (valid_out) *valid_out = true;
    return CacheCodec::RawAligned;
  }
  if (s == "auto") {
    if (valid_out) *valid_out = true;
    return CacheCodec::Auto;
  }
  // WHY: an unknown token is rejected loudly instead of silently picking a codec,
  // WHY: matching the strict budget-token validation in this same function.
  std::fprintf(stderr,
               "[FEATURE_CACHE_INVALID_CODEC] %s='%s' is not lz4|raw_aligned|auto; keeping "
               "the default codec lz4\n",
               name, v);
  return def;
}

FeatureCacheOptions feature_cache_options_from_env() {
  FeatureCacheOptions opts;
  opts.enabled = parse_env_bool("BLAZINGTABLE_FEATURE_CACHE", true);
  bool codec_env_valid = false;
  opts.codec = parse_env_codec("BLAZINGTABLE_BTCACHE_CODEC", CacheCodec::Lz4, &codec_env_valid);
  // WHY: only an accepted token is an operator override; an absent or rejected one leaves
  // WHY: the per-call codec (including CacheCodec::Auto) in charge of new entries.
  opts.codec_env_override = codec_env_valid;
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

const char* feature_cache_codec_name(CacheCodec codec) {
  switch (codec) {
    case CacheCodec::Raw: return "raw";
    case CacheCodec::Lz4: return "lz4";
    case CacheCodec::RawAligned: return "raw_aligned";
      case CacheCodec::Auto: return "auto";
  }
  return "lz4";
}

MappedEntry::~MappedEntry() { reset(); }

MappedEntry::MappedEntry(MappedEntry&& other) noexcept { *this = std::move(other); }

MappedEntry& MappedEntry::operator=(MappedEntry&& other) noexcept {
  if (this == &other) return *this;
  reset();
  map_base_ = other.map_base_;
  map_len_ = other.map_len_;
  payload_offset_ = other.payload_offset_;
  owned_ = std::move(other.owned_);
  size_bytes_ = other.size_bytes_;
  codec_ = other.codec_;
  storage_ = other.storage_;
  checksum_verified_ = other.checksum_verified_;
  other.map_base_ = nullptr;
  other.map_len_ = 0;
  other.payload_offset_ = 0;
  other.owned_.clear();
  other.size_bytes_ = 0;
  other.codec_ = CacheCodec::Lz4;
  other.storage_ = MappedEntryStorage::Owned;
  other.checksum_verified_ = false;
  return *this;
}

const uint8_t* MappedEntry::data() const {
  if (storage_ == MappedEntryStorage::Mapped) {
    return map_base_ ? static_cast<const uint8_t*>(map_base_) + size_t(payload_offset_) : nullptr;
  }
  return owned_.empty() ? nullptr : owned_.data();
}

void MappedEntry::reset() {
  if (map_base_) ::munmap(map_base_, map_len_);
  map_base_ = nullptr;
  map_len_ = 0;
  payload_offset_ = 0;
  owned_.clear();
  size_bytes_ = 0;
  codec_ = CacheCodec::Lz4;
  storage_ = MappedEntryStorage::Owned;
  checksum_verified_ = false;
}

bool MappedEntry::adopt_owned(std::vector<uint8_t>&& owned, CacheCodec codec, bool verified) {
  reset();
  owned_ = std::move(owned);
  size_bytes_ = owned_.size();
  codec_ = codec;
  storage_ = MappedEntryStorage::Owned;
  checksum_verified_ = verified;
  return size_bytes_ > 0;
}

bool MappedEntry::adopt_mapped(void* map_base,
                               size_t map_len,
                               uint64_t payload_offset,
                               uint64_t payload_len,
                               CacheCodec codec,
                               bool verified) {
  reset();
  if (!map_base || payload_len == 0 || payload_offset == 0 || payload_offset > map_len ||
      payload_len > uint64_t(map_len) - payload_offset) {
    return false;
  }
  map_base_ = map_base;
  map_len_ = map_len;
  payload_offset_ = payload_offset;
  size_bytes_ = size_t(payload_len);
  codec_ = codec;
  storage_ = MappedEntryStorage::Mapped;
  checksum_verified_ = verified;
  return true;
}

FeatureCache::FeatureCache(const FeatureCacheOptions& opts) : opts_(opts) {}

std::string FeatureCache::sha256_hex(const void* data, size_t len) {
  uint8_t digest[32];
  Sha256Stream sha;
  if (data && len > 0) sha.update(data, len);
  sha.final(digest);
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
  Sha256Stream sha;
  auto mix_bytes = [&](const void* data, size_t len) {
    if (len > 0) sha.update(data, len);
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
  sha.final(digest);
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
  const bool ok = read_entry_file(path, key_bytes, false, out_payload, nullptr, &why);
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

bool FeatureCache::get_mapped(const std::string& key,
                              MappedEntry& out_entry,
                              double* out_load_ms,
                              CacheVerify verify) {
  out_entry.reset();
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
  bool ok = false;
  bool owned_fallback = false;
  MappedMapping mapping;
  if (map_entry_file(path, key_bytes, verify, mapping, &why)) {
    if (out_entry.adopt_mapped(mapping.map_base, mapping.map_len, mapping.payload_offset,
                               mapping.payload_len, CacheCodec::RawAligned, mapping.verified)) {
      ok = true;
    } else {
      ::munmap(mapping.map_base, mapping.map_len);
      why = "bad_payload_size";
    }
  } else if (why == "not_mappable") {
    // WHY: legacy lz4/raw entries (and a host whose mmap base is only 4 KiB aligned)
    // WHY: are decoded into an owned copy, so every codec stays readable through
    // WHY: get_mapped() and never yields a view with a broken alignment promise.
    std::vector<uint8_t> payload;
    CacheCodec codec = CacheCodec::Lz4;
    std::string decode_why;
    ok = read_entry_file(path, key_bytes, false, payload, &codec, &decode_why);
    why = decode_why;
    if (ok) {
      out_entry.adopt_owned(std::move(payload), codec, true);
      owned_fallback = true;
    }
  }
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
  fs::last_write_time(path, fs::file_time_type::clock::now(), ec);
  ++hits_;
  if (owned_fallback) {
    ++mapped_fallbacks_;
  } else if (out_entry.is_mapped()) {
    ++mapped_hits_;
  }
  if (out_load_ms) *out_load_ms = elapsed;
  return true;
}

bool FeatureCache::put(const std::string& key, const uint8_t* payload, size_t len, double* out_store_ms) {
  return put_with_codec(key, payload, len, opts_.codec, out_store_ms);
}

bool FeatureCache::put_with_codec(const std::string& key,
                                  const uint8_t* payload,
                                  size_t len,
                                  CacheCodec write_codec,
                                  double* out_store_ms) {
  if (!opts_.enabled || opts_.root.empty() || !payload || len == 0 || len > kMaxEntryBytes) {
    return false;
  }
  const std::string norm = lower_hex_key(key);
  uint8_t key_bytes[32];
  if (!key_to_bytes(norm, key_bytes)) return false;
  const double t0 = now_ms();

  // WHY: an accepted BLAZINGTABLE_BTCACHE_CODEC token is the operator escape hatch and
  // WHY: pins every new entry to one codec, so it beats a per-call Auto request.
  const CacheCodec requested = opts_.codec_env_override ? opts_.codec : write_codec;

  std::vector<uint8_t> compressed;
  const uint8_t* stored_ptr = payload;
  size_t stored_bytes = len;
  uint32_t codec = kCodecRaw;
  uint32_t header_version = kVersionV1;
  uint64_t payload_offset = uint64_t(sizeof(BtcacheHeader));
  if (requested == CacheCodec::RawAligned) {
    // WHY: the payload starts on the next 16 KiB page boundary so mmap plus
    // WHY: payload_offset is directly usable as a zero-copy tensor view.
    codec = kCodecRawAligned;
    header_version = kVersionV2;
    payload_offset = align_up_u64(uint64_t(sizeof(BtcacheHeaderV2)), kPayloadAlign);
  } else if ((requested == CacheCodec::Lz4 || requested == CacheCodec::Auto) && len >= 64) {
    const size_t cap = len + len / 8 + 65536;
    compressed.resize(cap);
    const size_t enc = platform::lz4_compress(payload, len, compressed.data(), cap);
    // WHY: Auto keeps LZ4 only when it removes at least 1/8 of the payload; a marginal
    // WHY: compressor win is not worth giving up the zero-copy mmap view of a big entry
    // WHY: (the 0.51x matte and 0.025x const_762 qualify, the 55.7 MB FPN container does
    // WHY: not compress at all and becomes page-aligned raw instead).
    const bool shrinks = enc > 0 && enc < len &&
                         (requested != CacheCodec::Auto || (len - enc) * 8 >= len);
    if (shrinks) {
      codec = kCodecLz4;
      stored_bytes = enc;
      compressed.resize(enc);
      stored_ptr = compressed.data();
    } else {
      compressed.clear();
      compressed.shrink_to_fit();
    }
  }
  if (requested == CacheCodec::Auto && codec != kCodecLz4 && len >= kAutoAlignedMinBytes) {
    codec = kCodecRawAligned;
    header_version = kVersionV2;
    payload_offset = align_up_u64(uint64_t(sizeof(BtcacheHeaderV2)), kPayloadAlign);
  }

  const uint64_t entry_bytes = payload_offset + uint64_t(stored_bytes);
  if (opts_.budget_bytes > 0 && entry_bytes > opts_.budget_bytes) return false;

  BtcacheHeader hdr{};
  std::memcpy(hdr.magic, kMagic, 8);
  hdr.version = header_version;
  hdr.header_bytes = uint32_t(header_version == kVersionV1 ? sizeof(BtcacheHeader)
                                                           : sizeof(BtcacheHeaderV2));
  hdr.codec = codec;
  hdr.reserved = 0u;
  hdr.raw_bytes = uint64_t(len);
  hdr.stored_bytes = uint64_t(stored_bytes);
  hdr.crc32 = crc32_bytes(payload, len);
  {
    Sha256Stream sha;
    sha.update(payload, len);
    sha.final(hdr.sha256);
  }
  std::memcpy(hdr.key, key_bytes, 32);
  BtcacheHeaderV2 hdr_v2{};
  const uint8_t* header_ptr = reinterpret_cast<const uint8_t*>(&hdr);
  size_t header_len = sizeof(BtcacheHeader);
  if (header_version == kVersionV2) {
    hdr_v2.v1 = hdr;
    hdr_v2.payload_offset = payload_offset;
    header_ptr = reinterpret_cast<const uint8_t*>(&hdr_v2);
    header_len = sizeof(BtcacheHeaderV2);
  }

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
    ofs.write(reinterpret_cast<const char*>(header_ptr), std::streamsize(header_len));
    if (payload_offset > uint64_t(header_len)) {
      static const uint8_t kZeroPad[kPayloadAlign] = {0};
      size_t remaining = size_t(payload_offset - uint64_t(header_len));
      while (remaining > 0) {
        const size_t chunk = std::min<size_t>(remaining, sizeof(kZeroPad));
        ofs.write(reinterpret_cast<const char*>(kZeroPad), std::streamsize(chunk));
        remaining -= chunk;
      }
    }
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
                    read_entry_file(st.path, key_bytes, true, payload, nullptr, &why);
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
  const uint64_t raw_aligned_entries = count_raw_aligned_entries(entries);
  std::string out;
  out.reserve(460 + (include_entries ? entries.size() * 68 : 0));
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
  out += ",\"codec\":\"";
  out += feature_cache_codec_name(opts_.codec);
  out += "\"";
  out += ",\"storage_codec\":\"";
  out += feature_cache_codec_name(opts_.codec);
  out += "\"";
  out += ",\"raw_aligned_entries\":" + std::to_string(raw_aligned_entries);
  out += ",\"mapped_hits\":" + std::to_string(mapped_hits_);
  out += ",\"mapped_fallbacks\":" + std::to_string(mapped_fallbacks_);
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
