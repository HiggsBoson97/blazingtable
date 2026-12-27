#!/usr/bin/env python3
"""P20 B3 — 16 KiB page-aligned mmap FPN feature cache (raw_aligned codec + get_mapped).

CI-safe proofs (no model weights required). A focus probe is compiled from the real
src/silicon/feature_cache.mm into a throwaway temp dir (zero repo artifacts) and asserts:
  * byte-identical (0 LSB) round trip for lz4 and raw_aligned entries through BOTH
    get() and get_mapped();
  * cross-compatibility: an lz4 entry is readable via get_mapped() (owned copy, never a
    fake mapped view) and a raw_aligned entry via get();
  * every mapped pointer is 16 KiB page aligned and is_mapped()/codec()/checksum_verified()
    describe the backing store honestly;
  * fail-closed rejection (and no crash) for corrupt payload, truncated/short files,
    trailing bytes, bad key, misaligned or overflowing payload_offset, v1 headers claiming
    the aligned codec, raw/stored size mismatch and unknown version/codec;
  * LRU byte-budget eviction with padded raw_aligned entries, over-budget refusal,
    verify_and_repair on a mixed-codec store, MappedEntry move/reset/reuse lifetime;
  * cache status JSON keeps codec and adds storage_codec / raw_aligned_entries /
    mapped_hits / mapped_fallbacks while staying free of absolute paths;
  * the locked CLI store contract (cache selftest), the strict A1 env budget validation
    and the new env codec token validation still pass.

Live M4 microbenchmark (58.4 MB FP16 FPN slab: fpn_feat0[1,256,288,288],
fpn_feat1[1,256,144,144], fpn_feat2[1,256,72,72], vis_pos[1,256,72,72]):
put_ms, disk_bytes, lz4_get_ms, raw_aligned_get_ms, raw_aligned_get_mapped_ms for the lazy
header-only path (BoundsOnly) AND the full-page-touched verified path (Full), plus the
measured CRC32 / SHA-256 / LZ4 decode / ifstream-read / mmap breakdown.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "bench"))
import btio  # noqa: E402

PASS, FAIL = 0, 0
CLI = str(btio.CLI)

PROBE_SRC = r"""#include "silicon/feature_cache.h"

#include <CommonCrypto/CommonDigest.h>
#include <compression.h>
#include <zlib.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using bt::CacheCodec;
using bt::CacheVerify;
using bt::FeatureCache;
using bt::FeatureCacheOptions;
using bt::MappedEntry;

namespace {

constexpr uint64_t kAlign = FeatureCache::kPayloadAlignment;

struct Check {
  std::string name;
  bool ok = false;
  std::string detail;
};
std::vector<Check> g_checks;

void check(const std::string& name, bool ok, const std::string& detail = "") {
  g_checks.push_back({name, ok, detail});
}

double now_ms() {
  using clk = std::chrono::steady_clock;
  static const clk::time_point t0 = clk::now();
  return std::chrono::duration<double, std::milli>(clk::now() - t0).count();
}

std::string json_escape(const std::string& s) {
  std::string out;
  for (char c : s) {
    if (c == '"' || c == '\\') { out.push_back('\\'); out.push_back(c); }
    else if (c == '\n') out += "\\n";
    else if (c == '\t') out += "\\t";
    else out.push_back(c);
  }
  return out;
}

uint16_t f32_to_f16(float f) {
  uint32_t x;
  std::memcpy(&x, &f, 4);
  const uint32_t sign = (x >> 16) & 0x8000u;
  const int32_t exp = int32_t((x >> 23) & 0xFF) - 127 + 15;
  const uint32_t mant = x & 0x7FFFFFu;
  if (exp <= 0) return uint16_t(sign);
  if (exp >= 31) return uint16_t(sign | 0x7C00u);
  return uint16_t(sign | (uint32_t(exp) << 10) | (mant >> 13));
}

// Spatially correlated FP16 feature slab: bilinear-upsampled low-res field plus a
// small per-pixel perturbation, the byte texture real SAM FPN activations have.
std::vector<uint8_t> smooth_fp16(int channels, int h, int w, uint32_t seed, float noise) {
  const size_t n = size_t(channels) * size_t(h) * size_t(w);
  std::vector<uint16_t> v(n);
  uint32_t x = seed ? seed : 0x1234567u;
  auto rnd = [&]() {
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    return float(double(x) / 4294967295.0);
  };
  const int lh = std::max(2, h / 8), lw = std::max(2, w / 8);
  std::vector<float> lo(size_t(channels) * size_t(lh) * size_t(lw));
  for (auto& f : lo) f = (rnd() - 0.5f) * 4.0f;
  for (int c = 0; c < channels; ++c) {
    for (int y = 0; y < h; ++y) {
      for (int xx = 0; xx < w; ++xx) {
        const float fy = float(y) * float(lh) / float(h);
        const float fx = float(xx) * float(lw) / float(w);
        const int y0 = std::min(int(fy), lh - 1), x0 = std::min(int(fx), lw - 1);
        const int y1 = std::min(y0 + 1, lh - 1), x1 = std::min(x0 + 1, lw - 1);
        const float ty = fy - float(y0), tx = fx - float(x0);
        const float* p = &lo[size_t(c) * lh * lw];
        const float a = p[size_t(y0) * lw + x0] * (1 - tx) + p[size_t(y0) * lw + x1] * tx;
        const float b = p[size_t(y1) * lw + x0] * (1 - tx) + p[size_t(y1) * lw + x1] * tx;
        v[(size_t(c) * h + y) * w + xx] = f32_to_f16(a * (1 - ty) + b * ty + (rnd() - 0.5f) * noise);
      }
    }
  }
  std::vector<uint8_t> out(n * 2);
  std::memcpy(out.data(), v.data(), n * 2);
  return out;
}

std::vector<uint8_t> random_bytes(size_t n, uint32_t seed) {
  std::vector<uint8_t> out(n);
  uint32_t x = seed ? seed : 0x9E3779B9u;
  for (size_t i = 0; i < n; ++i) {
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    out[i] = uint8_t(x & 0xFF);
  }
  return out;
}

// Byte-smooth compressible payload (LZ4 actually shrinks it, unlike real FP16 noise).
std::vector<uint8_t> compressible_payload(size_t n, uint32_t seed) {
  std::vector<uint8_t> out(n);
  uint32_t x = seed ? seed : 0xABCDEF01u;
  int level = 0;
  for (size_t i = 0; i < n; ++i) {
    if (i % 64 == 0) {
      x ^= x << 13;
      x ^= x >> 17;
      x ^= x << 5;
      level = int(x % 7) * 9 - 27;
    }
    out[i] = uint8_t(int(level) & 0xFF);
  }
  return out;
}

double median(std::vector<double> v) {
  if (v.empty()) return 0.0;
  std::sort(v.begin(), v.end());
  const size_t n = v.size();
  return n % 2 ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

uint32_t crc_of(const uint8_t* p, size_t n) {
  uLong crc = crc32(0L, Z_NULL, 0);
  crc = crc32(crc, p, uInt(std::min<size_t>(n, 1u << 30)));
  return uint32_t(crc);
}

void sha_of(const uint8_t* p, size_t n, uint8_t out[32]) {
  CC_SHA256_CTX ctx;
  CC_SHA256_Init(&ctx);
  CC_SHA256_Update(&ctx, p, CC_LONG(std::min<size_t>(n, 1u << 30)));
  CC_SHA256_Final(out, &ctx);
}

uint32_t read_header_codec(const fs::path& p) {
  std::ifstream ifs(p, std::ios::binary);
  char head[20] = {0};
  ifs.read(head, sizeof(head));
  uint32_t codec = 0;
  std::memcpy(&codec, head + 16, 4);
  return codec;
}

uint32_t read_header_version(const fs::path& p) {
  std::ifstream ifs(p, std::ios::binary);
  char head[20] = {0};
  ifs.read(head, sizeof(head));
  uint32_t version = 0;
  std::memcpy(&version, head + 8, 4);
  return version;
}

uint64_t read_header_u64(const fs::path& p, size_t off) {
  std::ifstream ifs(p, std::ios::binary);
  char head[120] = {0};
  ifs.read(head, sizeof(head));
  uint64_t v = 0;
  std::memcpy(&v, head + off, 8);
  return v;
}

void write_bytes(const fs::path& p, const std::vector<uint8_t>& bytes) {
  std::ofstream ofs(p, std::ios::binary | std::ios::trunc);
  ofs.write(reinterpret_cast<const char*>(bytes.data()), std::streamsize(bytes.size()));
  ofs.flush();
}

// Hand-built entry, byte-identical to what put() writes, so structural attacks can be
// expressed directly (bad alignment, v1 raw_aligned, overflow, size mismatch, ...).
std::vector<uint8_t> craft_entry(uint32_t version,
                                 uint32_t codec,
                                 uint32_t header_bytes,
                                 uint32_t reserved,
                                 uint64_t raw_bytes,
                                 uint64_t stored_bytes,
                                 uint64_t payload_offset,
                                 const uint8_t key[32],
                                 const uint8_t sha256[32],
                                 const std::vector<uint8_t>& payload) {
  // WHY: a hostile payload_offset can be astronomically large; the crafted file is
  // WHY: sized from the clamped offset only, and the parser must reject it on metadata.
  const size_t alloc = std::max<size_t>(256, size_t(std::min<uint64_t>(payload_offset, 1ull << 20)) + payload.size());
  std::vector<uint8_t> out(alloc, 0);
  std::memcpy(out.data(), "BTCHACHE1", 8);
  std::memcpy(out.data() + 8, &version, 4);
  std::memcpy(out.data() + 12, &header_bytes, 4);
  std::memcpy(out.data() + 16, &codec, 4);
  std::memcpy(out.data() + 20, &reserved, 4);
  std::memcpy(out.data() + 24, &raw_bytes, 8);
  std::memcpy(out.data() + 32, &stored_bytes, 8);
  const uint32_t crc = crc_of(payload.data(), payload.size());
  std::memcpy(out.data() + 40, &crc, 4);
  std::memcpy(out.data() + 44, sha256, 32);
  std::memcpy(out.data() + 76, key, 32);
  if (version == 2 && out.size() >= 116) std::memcpy(out.data() + 108, &payload_offset, 8);
  if (payload_offset + payload.size() <= out.size()) {
    std::memcpy(out.data() + payload_offset, payload.data(), payload.size());
  }
  return out;
}

// One structural attack: both get() and get_mapped() must reject and delete, never crash.
void expect_reject(const fs::path& root, const fs::path& path, const std::string& key,
                   const std::string& label, const std::vector<uint8_t>& bytes,
                   FeatureCache& cache, bool bounds_only_still_rejects) {
  bool any_survived = false;
  // get()
  write_bytes(path, bytes);
  std::vector<uint8_t> out;
  const bool got = cache.get(key, out);
  if (got) {
    any_survived = true;
    check("reject_" + label + "_via_get", false, "get() accepted a malformed entry");
  }
  // get_mapped(Full)
  write_bytes(path, bytes);
  MappedEntry entry;
  const bool mapped = cache.get_mapped(key, entry, nullptr, CacheVerify::Full);
  if (mapped) {
    any_survived = true;
    check("reject_" + label + "_via_get_mapped", false, "get_mapped() accepted a malformed entry");
  }
  if (bounds_only_still_rejects) {
    write_bytes(path, bytes);
    MappedEntry entry2;
    const bool lazy = cache.get_mapped(key, entry2, nullptr, CacheVerify::BoundsOnly);
    if (lazy) {
      any_survived = true;
      check("reject_" + label + "_via_bounds_only", false, "BoundsOnly accepted a malformed entry");
    }
  }
  if (!any_survived) {
    const bool removed = !fs::exists(path);
    check("reject_" + label, removed, removed ? "fail-closed and removed" : "rejected but not removed");
  }
  (void)root;
}

std::string hex_of(const uint8_t d[32]) {
  static const char* kHex = "0123456789abcdef";
  std::string s(64, '0');
  for (int i = 0; i < 32; ++i) {
    s[size_t(i) * 2] = kHex[d[i] >> 4];
    s[size_t(i) * 2 + 1] = kHex[d[i] & 0x0F];
  }
  return s;
}

std::string key_hex(const std::string& s) {
  uint8_t d[32];
  sha_of(reinterpret_cast<const uint8_t*>(s.data()), s.size(), d);
  return hex_of(d);
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) {
    std::fprintf(stderr, "usage: probe <tempdir>\n");
    return 2;
  }
  const fs::path tmp = fs::path(argv[1]);
  fs::create_directories(tmp);

  // ---------------------------------------------------------------- round trips
  FeatureCacheOptions lz4_opts;
  lz4_opts.root = (tmp / "store_lz4").string();
  lz4_opts.codec = CacheCodec::Lz4;
  FeatureCache lz4(lz4_opts);

  FeatureCacheOptions raw_opts;
  raw_opts.root = (tmp / "store_raw").string();
  raw_opts.codec = CacheCodec::RawAligned;
  FeatureCache raw(raw_opts);

  const std::vector<uint8_t> small_compressible = compressible_payload(12288, 3u);
  const std::vector<uint8_t> medium_compressible = compressible_payload(1u << 20, 5u);
  const std::vector<uint8_t> fpn_like = smooth_fp16(64, 96, 96, 0xC0FFEEu, 0.05f);  // 1.18 MB fp16
  const std::vector<uint8_t> incompressible = random_bytes(1u << 20, 7u);

  struct Case {
    std::string label;
    std::vector<uint8_t> payload;
  };
  const std::vector<Case> cases = {
      {"compressible_12k", small_compressible},
      {"compressible_1m", medium_compressible},
      {"fp16_1m", fpn_like},
      {"incompressible_1m", incompressible},
  };

  for (const Case& c : cases) {
    const std::string k = key_hex("roundtrip_" + c.label);
    double put_lz4 = 0.0, put_raw = 0.0;
    const bool put_l = lz4.put(k, c.payload.data(), c.payload.size(), &put_lz4);
    const bool put_r = raw.put(k, c.payload.data(), c.payload.size(), &put_raw);
    const fs::path lz4_path = tmp / "store_lz4" / (k + ".btf");
    const fs::path raw_path = tmp / "store_raw" / (k + ".btf");
    const uint32_t lz4_codec = read_header_codec(lz4_path);
    const uint32_t raw_codec = read_header_codec(raw_path);
    const uint32_t raw_version = read_header_version(raw_path);
    const uint64_t raw_offset = read_header_u64(raw_path, 108);

    std::vector<uint8_t> got_l, got_r;
    const bool get_l = lz4.get(k, got_l);
    const bool get_r = raw.get(k, got_r);
    MappedEntry ml, mr, cl, cr;
    double load_l = 0, load_r = 0;
    const bool gm_l = lz4.get_mapped(k, ml, &load_l);
    const bool gm_r = raw.get_mapped(k, mr, &load_r);

    check("put_" + c.label + "_lz4", put_l && put_lz4 >= 0.0);
    check("put_" + c.label + "_raw_aligned", put_r && put_raw >= 0.0);
    check("get_" + c.label + "_lz4_byte_identical", get_l && got_l == c.payload,
          get_l ? ("codec=" + std::to_string(lz4_codec)) : "get failed");
    check("get_" + c.label + "_raw_aligned_byte_identical", get_r && got_r == c.payload,
          get_r ? ("codec=" + std::to_string(raw_codec)) : "get failed");
    check("get_mapped_" + c.label + "_lz4_owned_fallback",
        gm_l && ml.valid() && ml.size() == c.payload.size() && !ml.is_mapped() &&
            ml.storage() == bt::MappedEntryStorage::Owned &&
            std::memcmp(ml.data(), c.payload.data(), c.payload.size()) == 0,
        "is_mapped=" + std::to_string(int(ml.is_mapped())) + " load_ms=" + std::to_string(load_l));
    check("get_mapped_" + c.label + "_raw_aligned_mapped",
        gm_r && mr.valid() && mr.size() == c.payload.size() && mr.is_mapped() &&
            mr.storage() == bt::MappedEntryStorage::Mapped && mr.codec() == CacheCodec::RawAligned &&
            mr.checksum_verified() &&
            std::memcmp(mr.data(), c.payload.data(), c.payload.size()) == 0,
        "is_mapped=" + std::to_string(int(mr.is_mapped())) + " load_ms=" + std::to_string(load_r));
    check("raw_aligned_header_is_v2_and_page_aligned_" + c.label,
        raw_version == 2u && raw_codec == 2u && raw_offset % kAlign == 0 && raw_offset == kAlign,
        "version=" + std::to_string(raw_version) + " codec=" + std::to_string(raw_codec) +
            " payload_offset=" + std::to_string(raw_offset));
    check("raw_aligned_pointer_16k_aligned_" + c.label,
        gm_r && (reinterpret_cast<uintptr_t>(mr.data()) % kAlign) == 0,
        "ptr_mod_16k=" + std::to_string(uint64_t(reinterpret_cast<uintptr_t>(mr.data()) % kAlign)));
    check("lz4_entry_written_with_legacy_codec_" + c.label,
        lz4_codec == 0u || lz4_codec == 1u,
        "codec=" + std::to_string(lz4_codec) + " v=" + std::to_string(read_header_version(lz4_path)));

    // cross-compatibility: legacy entry via get_mapped(), aligned entry via get()
    const std::string kc = key_hex("cross_" + c.label);
    lz4.put(kc, c.payload.data(), c.payload.size());
    raw.put(kc, c.payload.data(), c.payload.size());
    check("cross_lz4_entry_readable_by_get_mapped_" + c.label,
        lz4.get_mapped(kc, cl) && cl.valid() && !cl.is_mapped() && cl.size() == c.payload.size() &&
            std::memcmp(cl.data(), c.payload.data(), c.payload.size()) == 0);
    check("cross_raw_aligned_entry_readable_by_get_" + c.label,
        raw.get(kc, got_r) && got_r == c.payload);
  }

  // ------------------------------------------------------------- fail-closed set
  FeatureCacheOptions fail_opts;
  fail_opts.root = (tmp / "store_fail").string();
  fail_opts.codec = CacheCodec::RawAligned;
  FeatureCache fail_cache(fail_opts);
  fs::create_directories(fail_opts.root);

  {
    const std::vector<uint8_t> payload = compressible_payload(4096, 9u);
    uint8_t digest[32];
    sha_of(payload.data(), payload.size(), digest);
    const uint64_t off = kAlign;

    auto attack = [&](const std::string& label, uint32_t version, uint32_t codec,
                      uint32_t header_bytes, uint32_t reserved, uint64_t raw_bytes,
                      uint64_t stored_bytes, uint64_t payload_offset,
                      const std::vector<uint8_t>& body, bool bounds_only_rejects) {
      const std::string key = key_hex("attack_" + label);
      uint8_t kb[32];
      sha_of(reinterpret_cast<const uint8_t*>(key.data()), key.size(), kb);
      std::vector<uint8_t> bytes = craft_entry(version, codec, header_bytes, reserved, raw_bytes,
                                               stored_bytes, payload_offset, kb, digest, body);
      expect_reject(tmp / "store_fail", fs::path(fail_opts.root) / (key + ".btf"), key, label, bytes,
                    fail_cache, bounds_only_rejects);
    };

    // payload corruption (CRC mismatch) on a structurally valid raw_aligned entry
    {
      std::vector<uint8_t> corrupt = payload;
      corrupt[17] ^= 0x5A;
      const std::string key = key_hex("attack_corrupt_payload");
      uint8_t kb[32];
      sha_of(reinterpret_cast<const uint8_t*>(key.data()), key.size(), kb);
      std::vector<uint8_t> bytes = craft_entry(2, 2, 116, 0, payload.size(), payload.size(), off, kb,
                                              digest, payload);
      bytes[size_t(off) + 17] ^= 0x5A;
      expect_reject(tmp / "store_fail", fs::path(fail_opts.root) / (key + ".btf"), key,
                    "corrupt_payload", bytes, fail_cache, /*bounds_only_still_rejects=*/false);
      (void)corrupt;
    }
    attack("bad_magic", 2, 2, 116, 0, payload.size(), payload.size(), off, payload, true);
    attack("v1_raw_aligned", 1, 2, 108, 0, payload.size(), payload.size(), off, payload, true);
    attack("v3_header", 3, 1, 116, 0, payload.size(), payload.size(), off, payload, true);
    attack("unknown_codec", 2, 3, 116, 0, payload.size(), payload.size(), off, payload, true);
    attack("reserved_nonzero", 2, 2, 116, 7, payload.size(), payload.size(), off, payload, true);
    attack("header_bytes_wrong_v2", 2, 2, 108, 0, payload.size(), payload.size(), off, payload, true);
    attack("unaligned_offset_108", 2, 2, 116, 0, payload.size(), payload.size(), 108, payload, true);
    attack("unaligned_offset_20k", 2, 2, 116, 0, payload.size(), payload.size(), 20480, payload, true);
    attack("offset_beyond_max", 2, 2, 116, 0, payload.size(), payload.size(),
           0xFFFFFFFFFFFFF000ull, payload, true);
    attack("offset_before_header", 2, 2, 116, 0, payload.size(), payload.size(), 0, payload, true);
    attack("raw_bytes_overflow", 2, 2, 116, 0, 0xFFFFFFFFFFFFFFFFull, payload.size(), off, payload, true);
    attack("stored_bytes_overflow", 2, 2, 116, 0, payload.size(), 0xFFFFFFFFFFFFFFFFull, off,
           payload, true);
    attack("raw_bytes_zero", 2, 2, 116, 0, 0, payload.size(), off, payload, true);
    attack("raw_over_512mb", 2, 2, 116, 0, 512ull * 1024ull * 1024ull + 1, payload.size(), off,
           payload, true);
    attack("stored_ne_raw", 2, 2, 116, 0, payload.size(), payload.size() - 1, off, payload, true);
    attack("lz4_codec_with_shifted_offset", 2, 1, 116, 0, payload.size(), payload.size(), off,
           payload, true);

    // truncation: valid header, payload cut short
    {
      const std::string key = key_hex("attack_truncated");
      uint8_t kb[32];
      sha_of(reinterpret_cast<const uint8_t*>(key.data()), key.size(), kb);
      std::vector<uint8_t> bytes = craft_entry(2, 2, 116, 0, payload.size(), payload.size(), off, kb,
                                               digest, payload);
      bytes.resize(bytes.size() - 100);
      expect_reject(tmp / "store_fail", fs::path(fail_opts.root) / (key + ".btf"), key, "truncated",
                    bytes, fail_cache, true);
    }
    // trailing garbage after a valid entry
    {
      const std::string key = key_hex("attack_trailing");
      uint8_t kb[32];
      sha_of(reinterpret_cast<const uint8_t*>(key.data()), key.size(), kb);
      std::vector<uint8_t> bytes = craft_entry(2, 2, 116, 0, payload.size(), payload.size(), off, kb,
                                               digest, payload);
      bytes.push_back(0x00);
      expect_reject(tmp / "store_fail", fs::path(fail_opts.root) / (key + ".btf"), key, "trailing",
                    bytes, fail_cache, true);
    }
    // file shorter than any header
    {
      const std::string key = key_hex("attack_short_file");
      uint8_t kb[32];
      sha_of(reinterpret_cast<const uint8_t*>(key.data()), key.size(), kb);
      std::vector<uint8_t> bytes(50, 0x41);
      expect_reject(tmp / "store_fail", fs::path(fail_opts.root) / (key + ".btf"), key, "short_file",
                    bytes, fail_cache, true);
      (void)kb;
    }
    // wrong key: a structurally valid entry stored under a different key's file name
    {
      const std::string key_a = key_hex("attack_key_a");
      const std::string key_b = key_hex("attack_key_b");
      uint8_t kb[32];
      sha_of(reinterpret_cast<const uint8_t*>(key_a.data()), key_a.size(), kb);
      std::vector<uint8_t> bytes = craft_entry(2, 2, 116, 0, payload.size(), payload.size(), off, kb,
                                               digest, payload);
      const fs::path path_b = fs::path(fail_opts.root) / (key_b + ".btf");
      write_bytes(path_b, bytes);
      std::vector<uint8_t> out;
      const bool accepted_get = fail_cache.get(key_b, out);
      write_bytes(path_b, bytes);
      MappedEntry e;
      const bool accepted_map = fail_cache.get_mapped(key_b, e);
      check("reject_bad_key_get_and_get_mapped", !accepted_get && !accepted_map,
            "get=" + std::to_string(int(accepted_get)) + " mapped=" + std::to_string(int(accepted_map)));
    }
    // empty / non-existent key: miss, not crash
    {
      std::vector<uint8_t> out;
      MappedEntry e;
      check("missing_key_is_clean_miss",
            !fail_cache.get(key_hex("no_such_key"), out) &&
                !fail_cache.get_mapped(key_hex("no_such_key"), e) && !e.valid());
      check("malformed_key_is_clean_miss",
            !fail_cache.get("not-a-sha256", out) && !fail_cache.get_mapped("not-a-sha256", e));
    }
  }

  // ---------------------------------------------- MappedEntry lifetime / moves
  {
    const std::string k = key_hex("lifetime_probe");
    const std::vector<uint8_t> payload = compressible_payload(16384, 13u);
    raw.put(k, payload.data(), payload.size());
    MappedEntry a;
    const bool ok_a = raw.get_mapped(k, a);
    const uintptr_t ptr_a = reinterpret_cast<uintptr_t>(a.data());
    MappedEntry b(std::move(a));
    check("mapped_entry_move_leaves_source_empty_and_target_valid",
          ok_a && a.data() == nullptr && a.size() == 0 && b.valid() && b.is_mapped() &&
              std::memcmp(b.data(), payload.data(), payload.size()) == 0 &&
              reinterpret_cast<uintptr_t>(b.data()) == ptr_a);
    b.reset();
    check("mapped_entry_reset_releases", !b.valid() && b.data() == nullptr && b.size() == 0);
    // reuse of one MappedEntry across a mapped -> owned switch must not leak or dangle
    MappedEntry reuse;
    const std::string kl = key_hex("lifetime_lz4");
    lz4.put(kl, payload.data(), payload.size());
    const bool reuse_l = lz4.get_mapped(kl, reuse);
    const uint8_t* owned_ptr = reuse.data();
    const bool keep_owned = reuse_l && reuse.valid() && !reuse.is_mapped() &&
                            std::memcmp(owned_ptr, payload.data(), payload.size()) == 0;
    const bool reuse_r = raw.get_mapped(k, reuse);
    check("mapped_entry_reuse_owned_then_mapped",
          keep_owned && reuse_r && reuse.is_mapped() && reuse.codec() == CacheCodec::RawAligned &&
              std::memcmp(reuse.data(), payload.data(), payload.size()) == 0);
  }

  // --------------------------------- LRU size bounds with padded raw_aligned entries
  {
    FeatureCacheOptions lru_opts;
    lru_opts.root = (tmp / "store_lru").string();
    lru_opts.codec = CacheCodec::RawAligned;
    lru_opts.budget_bytes = 2ull * (kAlign + 4096ull);  // room for exactly 2 entries
    FeatureCache lru(lru_opts);
    const std::vector<uint8_t> p = compressible_payload(4096, 17u);
    const std::string ka = key_hex("lru_a"), kb = key_hex("lru_b"), kc = key_hex("lru_c");
    const bool pa = lru.put(ka, p.data(), p.size());
    fs::last_write_time(fs::path(lru_opts.root) / (ka + ".btf"),
                        fs::file_time_type::clock::now() - std::chrono::hours(3));
    const bool pb = lru.put(kb, p.data(), p.size());
    fs::last_write_time(fs::path(lru_opts.root) / (kb + ".btf"),
                        fs::file_time_type::clock::now() - std::chrono::hours(2));
    const bool pc = lru.put(kc, p.data(), p.size());
    fs::last_write_time(fs::path(lru_opts.root) / (kc + ".btf"),
                        fs::file_time_type::clock::now() - std::chrono::hours(1));
    check("lru_budget_evicts_oldest_with_raw_aligned_entries",
          pa && pb && pc && !fs::exists(fs::path(lru_opts.root) / (ka + ".btf")) &&
              fs::exists(fs::path(lru_opts.root) / (kb + ".btf")) &&
              fs::exists(fs::path(lru_opts.root) / (kc + ".btf")));
    FeatureCacheOptions tiny_opts;
    tiny_opts.root = (tmp / "store_tiny").string();
    tiny_opts.codec = CacheCodec::RawAligned;
    tiny_opts.budget_bytes = kAlign;  // smaller than one 16 KiB-padded entry
    FeatureCache tiny(tiny_opts);
    const std::string kt = key_hex("tiny_entry");
    const bool tiny_put = tiny.put(kt, p.data(), p.size());
    check("raw_aligned_entry_over_budget_is_refused",
          !tiny_put && !fs::exists(fs::path(tiny_opts.root) / (kt + ".btf")));
  }

  // ------------------------------------------- verify_and_repair on a mixed store
  {
    FeatureCacheOptions mix_opts;
    mix_opts.root = (tmp / "store_mix").string();
    mix_opts.codec = CacheCodec::Lz4;
    FeatureCache mix(mix_opts);
    const std::vector<uint8_t> p = smooth_fp16(4, 32, 32, 31u, 0.05f);
    mix.put(key_hex("mix_lz4"), p.data(), p.size());
    FeatureCacheOptions mix_raw_opts = mix_opts;
    mix_raw_opts.codec = CacheCodec::RawAligned;
    FeatureCache mix_raw(mix_raw_opts);
    mix_raw.put(key_hex("mix_raw"), p.data(), p.size());
    uint64_t scanned = 0, removed = 0;
    const bool ok = mix.verify_and_repair(&scanned, &removed);
    check("verify_and_repair_mixed_codecs_keeps_good_entries",
          ok && scanned == 2 && removed == 0, "scanned=" + std::to_string(scanned) +
                                                 " removed=" + std::to_string(removed));
  }

  // --------------------------------------------------------- status JSON surface
  {
    FeatureCacheOptions st_opts;
    st_opts.root = (tmp / "store_status").string();
    st_opts.codec = CacheCodec::RawAligned;
    FeatureCache st(st_opts);
    const std::vector<uint8_t> p = compressible_payload(8192, 23u);
    const std::string k = key_hex("status_entry");
    st.put(k, p.data(), p.size());
    MappedEntry e;
    st.get_mapped(k, e);
    const std::string js = st.stats_json(true);
    check("status_json_codec_fields",
          js.find("\"codec\":\"raw_aligned\"") != std::string::npos &&
              js.find("\"storage_codec\":\"raw_aligned\"") != std::string::npos &&
              js.find("\"raw_aligned_entries\":1") != std::string::npos &&
              js.find("\"mapped_hits\":1") != std::string::npos &&
              js.find("\"mapped_fallbacks\":0") != std::string::npos,
          js.substr(0, 260));
    check("status_json_has_no_absolute_path", js.find(st_opts.root) == std::string::npos);
  }

  // ----------------------------------------------------------------- benchmark
  struct Tensor {
    const char* name;
    int dims[3];
    size_t bytes;
    std::vector<uint8_t> data;
  };
  std::vector<Tensor> tensors;
  auto add_tensor = [&](const char* name, int c, int h, int w, uint32_t seed) {
    Tensor t;
    t.name = name;
    t.dims[0] = c;
    t.dims[1] = h;
    t.dims[2] = w;
    t.bytes = size_t(c) * size_t(h) * size_t(w) * 2u;
    t.data = smooth_fp16(c, h, w, seed, 0.05f);
    tensors.push_back(std::move(t));
  };
  add_tensor("fpn_feat0", 256, 288, 288, 0xC0FFEEu);
  add_tensor("fpn_feat1", 256, 144, 144, 0xBEEF01u);
  add_tensor("fpn_feat2", 256, 72, 72, 0xBEEF02u);
  add_tensor("vis_pos", 256, 72, 72, 0xBEEF03u);

  size_t payload_total = 0;
  for (const Tensor& t : tensors) payload_total += t.bytes;

  FeatureCacheOptions bench_lz4_opts;
  bench_lz4_opts.root = (tmp / "bench_lz4").string();
  bench_lz4_opts.codec = CacheCodec::Lz4;
  FeatureCache bench_lz4(bench_lz4_opts);
  FeatureCacheOptions bench_raw_opts;
  bench_raw_opts.root = (tmp / "bench_raw").string();
  bench_raw_opts.codec = CacheCodec::RawAligned;
  FeatureCache bench_raw(bench_raw_opts);

  std::vector<double> lz4_put_ms, raw_put_ms;
  for (const Tensor& t : tensors) {
    const std::string k = key_hex(std::string("bench_") + t.name);
    double ms = 0.0;
    bench_lz4.put(k, t.data.data(), t.data.size(), &ms);
    lz4_put_ms.push_back(ms);
    double ms2 = 0.0;
    bench_raw.put(k, t.data.data(), t.data.size(), &ms2);
    raw_put_ms.push_back(ms2);
  }
  uint64_t lz4_disk_total = 0, raw_disk_total = 0;
  for (const auto& p : fs::directory_iterator(bench_lz4_opts.root)) lz4_disk_total += uint64_t(fs::file_size(p.path()));
  for (const auto& p : fs::directory_iterator(bench_raw_opts.root)) raw_disk_total += uint64_t(fs::file_size(p.path()));

  const int kReps = 5;
  std::vector<std::vector<double>> lz4_get_runs(tensors.size()), lz4_mapped_runs(tensors.size()),
      raw_get_runs(tensors.size()), raw_mapped_full_runs(tensors.size()),
      raw_mapped_lazy_runs(tensors.size());
  std::vector<uint32_t> lz4_stored_codec(tensors.size(), 0);
  std::vector<uint64_t> lz4_entry_bytes(tensors.size(), 0), raw_entry_bytes(tensors.size(), 0);
  for (size_t i = 0; i < tensors.size(); ++i) {
    lz4_stored_codec[i] = read_header_codec(fs::path(bench_lz4_opts.root) / (key_hex(std::string("bench_") + tensors[i].name) + ".btf"));
    lz4_entry_bytes[i] = uint64_t(fs::file_size(fs::path(bench_lz4_opts.root) / (key_hex(std::string("bench_") + tensors[i].name) + ".btf")));
    raw_entry_bytes[i] = uint64_t(fs::file_size(fs::path(bench_raw_opts.root) / (key_hex(std::string("bench_") + tensors[i].name) + ".btf")));
  }
  // warm the OS page cache once before timing
  {
    std::vector<uint8_t> out;
    MappedEntry e;
    for (const Tensor& t : tensors) {
      const std::string k = key_hex(std::string("bench_") + t.name);
      bench_lz4.get(k, out);
      bench_raw.get_mapped(k, e, nullptr, CacheVerify::Full);
    }
  }
  for (int rep = 0; rep < kReps; ++rep) {
    std::vector<uint8_t> out;
    for (size_t i = 0; i < tensors.size(); ++i) {
      const std::string k = key_hex(std::string("bench_") + tensors[i].name);
      double ms = 0.0;
      bench_lz4.get(k, out, &ms);
      lz4_get_runs[i].push_back(ms);
    }
    for (size_t i = 0; i < tensors.size(); ++i) {
      const std::string k = key_hex(std::string("bench_") + tensors[i].name);
      MappedEntry e;
      double ms = 0.0;
      bench_lz4.get_mapped(k, e, &ms);
      lz4_mapped_runs[i].push_back(ms);
    }
    for (size_t i = 0; i < tensors.size(); ++i) {
      const std::string k = key_hex(std::string("bench_") + tensors[i].name);
      double ms = 0.0;
      bench_raw.get(k, out, &ms);
      raw_get_runs[i].push_back(ms);
    }
    for (size_t i = 0; i < tensors.size(); ++i) {
      const std::string k = key_hex(std::string("bench_") + tensors[i].name);
      MappedEntry e;
      double ms = 0.0;
      bench_raw.get_mapped(k, e, &ms, CacheVerify::Full);
      raw_mapped_full_runs[i].push_back(ms);
    }
    for (size_t i = 0; i < tensors.size(); ++i) {
      const std::string k = key_hex(std::string("bench_") + tensors[i].name);
      MappedEntry e;
      double ms = 0.0;
      bench_raw.get_mapped(k, e, &ms, CacheVerify::BoundsOnly);
      raw_mapped_lazy_runs[i].push_back(ms);
    }
  }

  // ------------------------------------------------------- component breakdown
  std::vector<uint8_t> slab;
  slab.reserve(payload_total);
  for (const Tensor& t : tensors) slab.insert(slab.end(), t.data.begin(), t.data.end());
  std::vector<double> crc_runs, sha_runs, mmap_runs, mmap_crc_runs, read_runs;
  for (int rep = 0; rep < 3; ++rep) {
    double t0 = now_ms();
    volatile uint32_t c = crc_of(slab.data(), slab.size());
    (void)c;
    crc_runs.push_back(now_ms() - t0);
    t0 = now_ms();
    uint8_t d[32];
    sha_of(slab.data(), slab.size(), d);
    sha_runs.push_back(now_ms() - t0);
  }
  const fs::path slab_file = tmp / "slab.bin";
  write_bytes(slab_file, slab);
  for (int rep = 0; rep < 3; ++rep) {
    // warm page cache
    {
      std::ifstream ifs(slab_file, std::ios::binary);
      std::vector<uint8_t> buf(size_t(fs::file_size(slab_file)));
      ifs.read(reinterpret_cast<char*>(buf.data()), std::streamsize(buf.size()));
    }
    double t0 = now_ms();
    {
      std::ifstream ifs(slab_file, std::ios::binary);
      std::vector<uint8_t> buf(size_t(fs::file_size(slab_file)));
      ifs.read(reinterpret_cast<char*>(buf.data()), std::streamsize(buf.size()));
    }
    read_runs.push_back(now_ms() - t0);
    t0 = now_ms();
    int fd = ::open(slab_file.c_str(), O_RDONLY);
    struct stat st {};
    ::fstat(fd, &st);
    void* m = ::mmap(nullptr, size_t(st.st_size), PROT_READ, MAP_PRIVATE, fd, 0);
    ::close(fd);
    const double map_ms = now_ms() - t0;
    mmap_runs.push_back(map_ms);
    t0 = now_ms();
    volatile uint32_t c2 = crc_of(static_cast<const uint8_t*>(m), size_t(st.st_size));
    (void)c2;
    mmap_crc_runs.push_back(now_ms() - t0);
    ::munmap(m, size_t(st.st_size));
  }

  // LZ4 encode/decode on a compressible slab and on incompressible bytes
  double lz4_enc_compressible_ms = 0, lz4_dec_compressible_ms = 0, lz4_ratio_compressible = 0;
  double lz4_enc_incompressible_ms = 0, lz4_ratio_incompressible = 0, lz4_dec_incompressible_ms = 0;
  {
    const size_t n = 4u << 20;
    const std::vector<uint8_t> comp_src = compressible_payload(n, 41u);
    std::vector<uint8_t> comp(n + n / 8 + 65536);
    double t0 = now_ms();
    const size_t enc = compression_encode_buffer(comp.data(), comp.size(), comp_src.data(), n,
                                                 nullptr, COMPRESSION_LZ4);
    lz4_enc_compressible_ms = now_ms() - t0;
    lz4_ratio_compressible = double(enc) / double(n);
    std::vector<uint8_t> back(n);
    t0 = now_ms();
    const size_t dec = compression_decode_buffer(back.data(), back.size(), comp.data(), enc,
                                                 nullptr, COMPRESSION_LZ4);
    lz4_dec_compressible_ms = now_ms() - t0;
    check("lz4_compressible_roundtrip_is_exact",
          enc > 0 && enc < n && dec == n && back == comp_src,
          "ratio=" + std::to_string(lz4_ratio_compressible));

    const std::vector<uint8_t> rand_src = random_bytes(n, 43u);
    std::vector<uint8_t> comp2(n + n / 8 + 65536);
    t0 = now_ms();
    const size_t enc2 = compression_encode_buffer(comp2.data(), comp2.size(), rand_src.data(), n,
                                                 nullptr, COMPRESSION_LZ4);
    lz4_enc_incompressible_ms = now_ms() - t0;
    lz4_ratio_incompressible = double(enc2) / double(n);
    t0 = now_ms();
    const size_t dec2 = compression_decode_buffer(back.data(), back.size(), comp2.data(), enc2,
                                                  nullptr, COMPRESSION_LZ4);
    lz4_dec_incompressible_ms = now_ms() - t0;
    (void)dec2;
  }
  // real FP16-shaped payload ratio (honest: LZ4 on noisy FP16 often does not shrink)
  double lz4_ratio_fp16 = 0;
  {
    std::vector<uint8_t> comp(smooth_fp16(64, 96, 96, 0xC0FFEEu, 0.05f).size() + 65536);
    const std::vector<uint8_t> fp = smooth_fp16(64, 96, 96, 0xC0FFEEu, 0.05f);
    const size_t enc = compression_encode_buffer(comp.data(), comp.size(), fp.data(), fp.size(),
                                                 nullptr, COMPRESSION_LZ4);
    lz4_ratio_fp16 = double(enc) / double(fp.size());
  }

  // --------------------------------------------------------------------- output
  std::printf("{\"checks\":[");
  for (size_t i = 0; i < g_checks.size(); ++i) {
    if (i) std::printf(",");
    std::printf("{\"name\":\"%s\",\"ok\":%s,\"detail\":\"%s\"}", json_escape(g_checks[i].name).c_str(),
                g_checks[i].ok ? "true" : "false", json_escape(g_checks[i].detail).c_str());
  }
  std::printf("],\"bench\":{\"payload_bytes\":%zu,\"kReps\":%d,\"tensors\":[", payload_total, kReps);
  for (size_t i = 0; i < tensors.size(); ++i) {
    if (i) std::printf(",");
    std::printf(
        "{\"name\":\"%s\",\"bytes\":%zu,\"lz4_entry_bytes\":%llu,\"lz4_stored_codec\":%u,"
        "\"raw_entry_bytes\":%llu,\"lz4_put_ms\":%.3f,\"raw_put_ms\":%.3f,\"lz4_get_ms\":%.3f,"
        "\"lz4_get_mapped_ms\":%.3f,\"raw_get_ms\":%.3f,\"raw_get_mapped_full_ms\":%.3f,"
        "\"raw_get_mapped_lazy_ms\":%.3f}",
        tensors[i].name, tensors[i].bytes, (unsigned long long)lz4_entry_bytes[i],
        lz4_stored_codec[i], (unsigned long long)raw_entry_bytes[i], lz4_put_ms[i], raw_put_ms[i],
        median(lz4_get_runs[i]), median(lz4_mapped_runs[i]), median(raw_get_runs[i]),
        median(raw_mapped_full_runs[i]), median(raw_mapped_lazy_runs[i]));
  }
  double lz4_get_total = 0, lz4_mapped_total = 0, raw_get_total = 0, raw_full_total = 0,
         raw_lazy_total = 0;
  for (size_t i = 0; i < tensors.size(); ++i) {
    lz4_get_total += median(lz4_get_runs[i]);
    lz4_mapped_total += median(lz4_mapped_runs[i]);
    raw_get_total += median(raw_get_runs[i]);
    raw_full_total += median(raw_mapped_full_runs[i]);
    raw_lazy_total += median(raw_mapped_lazy_runs[i]);
  }
  std::printf(
      "],\"totals\":{\"lz4_disk_bytes\":%llu,\"raw_disk_bytes\":%llu,\"disk_bloat_ratio\":%.4f,"
      "\"lz4_get_ms\":%.3f,\"lz4_get_mapped_ms\":%.3f,\"raw_get_ms\":%.3f,"
      "\"raw_get_mapped_full_ms\":%.3f,\"raw_get_mapped_lazy_ms\":%.3f,"
      "\"speedup_full_vs_lz4_get\":%.3f,\"speedup_lazy_vs_lz4_get\":%.3f},"
      "\"breakdown\":{\"crc32_slab_ms\":%.3f,\"sha256_slab_ms\":%.3f,\"ifstream_read_slab_ms\":%.3f,"
      "\"mmap_slab_ms\":%.4f,\"mmap_plus_crc_slab_ms\":%.3f,"
      "\"lz4_encode_compressible_4mb_ms\":%.3f,\"lz4_ratio_compressible\":%.4f,"
      "\"lz4_decode_compressible_4mb_ms\":%.3f,"
      "\"lz4_encode_incompressible_4mb_ms\":%.3f,\"lz4_ratio_incompressible\":%.4f,"
      "\"lz4_decode_incompressible_4mb_ms\":%.3f,\"lz4_ratio_fp16_smooth\":%.4f}}}\n",
      (unsigned long long)lz4_disk_total, (unsigned long long)raw_disk_total,
      double(raw_disk_total) / double(lz4_disk_total), lz4_get_total, lz4_mapped_total,
      raw_get_total, raw_full_total, raw_lazy_total, lz4_get_total / raw_full_total,
      lz4_get_total / raw_lazy_total, median(crc_runs), median(sha_runs), median(read_runs),
      median(mmap_runs), median(mmap_crc_runs), lz4_enc_compressible_ms, lz4_ratio_compressible,
      lz4_dec_compressible_ms, lz4_enc_incompressible_ms, lz4_ratio_incompressible,
      lz4_dec_incompressible_ms, lz4_ratio_fp16);
  return 0;
}
"""


def check(name: str, ok: bool, detail: str = "") -> None:
    global PASS, FAIL
    if ok:
        PASS += 1
        print(f"[PASS] {name}" + (f": {detail}" if detail else ""), flush=True)
    else:
        FAIL += 1
        print(f"[FAIL] {name}" + (f": {detail}" if detail else ""), flush=True)


def run(cmd, timeout: int = 900, env=None):
    p = subprocess.run([str(x) for x in cmd], capture_output=True, text=True,
                       timeout=timeout, env=env)
    return p.returncode, p.stdout, p.stderr


def json_strict(text: str, label: str):
    try:
        return json.loads(text)
    except Exception as exc:  # noqa: BLE001 - the payload + exception ARE the detail
        check(f"{label}_json_payload_parses", False,
              f"{type(exc).__name__}: {exc} | payload={text[:200]!r}")
        return {}


def build_probe(tmp: Path) -> Path | None:
    clang = shutil.which("clang++")
    check("clangxx_available", clang is not None, clang or "clang++ not on PATH")
    if not clang:
        return None
    probe_cpp = tmp / "p20_b3_probe.cpp"
    probe_cpp.write_text(PROBE_SRC)
    obj = tmp / "feature_cache.o"
    inc = f"-I{ROOT / 'src'}"
    common = ["-std=c++20", "-O3", "-fno-fast-math", "-Wall", "-Wextra", "-Wno-unused-parameter"]
    rc, out, err = run([clang, *common, "-fobjc-arc", inc, "-c",
                        str(ROOT / "src/silicon/feature_cache.mm"), "-o", str(obj)], timeout=300)
    check("feature_cache_mm_compiles_clean", rc == 0 and "warning:" not in err,
          (err or out)[-300:] or "no warnings")
    if rc != 0:
        return None
    binary = tmp / "p20_b3_probe"
    rc, out, err = run([clang, *common, inc, str(probe_cpp), str(obj),
                        "-lcompression", "-lz", "-o", str(binary)], timeout=300)
    check("probe_compiles_clean", rc == 0 and "warning:" not in err,
          (err or out)[-300:] or "no warnings")
    return binary if rc == 0 else None


REQUIRED_PROBE_CHECKS = (
    "get_compressible_1m_lz4_byte_identical",
    "get_compressible_1m_raw_aligned_byte_identical",
    "get_mapped_compressible_1m_lz4_owned_fallback",
    "get_mapped_compressible_1m_raw_aligned_mapped",
    "raw_aligned_header_is_v2_and_page_aligned_compressible_1m",
    "raw_aligned_pointer_16k_aligned_compressible_1m",
    "cross_lz4_entry_readable_by_get_mapped_compressible_1m",
    "cross_raw_aligned_entry_readable_by_get_compressible_1m",
    "reject_corrupt_payload",
    "reject_bad_magic",
    "reject_v1_raw_aligned",
    "reject_v3_header",
    "reject_unknown_codec",
    "reject_reserved_nonzero",
    "reject_header_bytes_wrong_v2",
    "reject_unaligned_offset_108",
    "reject_unaligned_offset_20k",
    "reject_offset_beyond_max",
    "reject_offset_before_header",
    "reject_raw_bytes_overflow",
    "reject_stored_bytes_overflow",
    "reject_raw_bytes_zero",
    "reject_raw_over_512mb",
    "reject_stored_ne_raw",
    "reject_lz4_codec_with_shifted_offset",
    "reject_truncated",
    "reject_trailing",
    "reject_short_file",
    "reject_bad_key_get_and_get_mapped",
    "missing_key_is_clean_miss",
    "malformed_key_is_clean_miss",
    "mapped_entry_move_leaves_source_empty_and_target_valid",
    "mapped_entry_reset_releases",
    "mapped_entry_reuse_owned_then_mapped",
    "lru_budget_evicts_oldest_with_raw_aligned_entries",
    "raw_aligned_entry_over_budget_is_refused",
    "verify_and_repair_mixed_codecs_keeps_good_entries",
    "status_json_codec_fields",
    "status_json_has_no_absolute_path",
    "lz4_compressible_roundtrip_is_exact",
)


def test_probe(tmp: Path) -> None:
    binary = build_probe(tmp)
    if not binary:
        return
    run_dir = tmp / "probe_run"
    run_dir.mkdir(parents=True, exist_ok=True)
    rc, out, err = run(["nice", "-n", "10", str(binary), str(run_dir)], timeout=600)
    check("probe_exit_zero", rc == 0, err[-300:] or "rc=0")
    doc = json_strict(out, "probe")
    if not doc:
        return
    checks = doc.get("checks") or []
    failed = [c for c in checks if not c.get("ok")]
    check("probe_all_contract_checks_pass",
          len(checks) >= len(REQUIRED_PROBE_CHECKS) and not failed,
          f"passed={len(checks) - len(failed)} failed={len(failed)} {[c.get('name') for c in failed][:4]}")
    names = {c.get("name") for c in checks}
    for required in REQUIRED_PROBE_CHECKS:
        check(f"probe_covers_{required}", required in names)

    bench = doc.get("bench") or {}
    totals = bench.get("totals") or {}
    breakdown = bench.get("breakdown") or {}
    tensors = bench.get("tensors") or []
    if not totals:
        check("bench_totals_present", False, json.dumps(bench)[:200])
        return

    print("", flush=True)
    print("[BENCH] SAM 3.1 FPN slab (live M4, warm OS page cache, median of "
          f"{bench.get('kReps')} runs, payload={totals.get('lz4_disk_bytes')} disk bytes)", flush=True)
    print(f"{'tensor':<12} {'MB':>6} {'lz4_get_ms':>11} {'lz4_owned_ms':>13} "
          f"{'raw_get_ms':>11} {'raw_map_full_ms':>16} {'raw_map_lazy_ms':>16} {'lz4_codec':>10}", flush=True)
    for t in tensors:
        print(f"{t['name']:<12} {t['bytes'] / 1048576.0:6.2f} {t['lz4_get_ms']:11.3f} "
              f"{t['lz4_get_mapped_ms']:13.3f} {t['raw_get_ms']:11.3f} "
              f"{t['raw_get_mapped_full_ms']:16.3f} {t['raw_get_mapped_lazy_ms']:16.3f} "
              f"{t['lz4_stored_codec']:10d}", flush=True)
    print(f"[BENCH] totals: lz4_get={totals['lz4_get_ms']:.3f} ms, "
          f"lz4_get_mapped(owned)={totals['lz4_get_mapped_ms']:.3f} ms, "
          f"raw_get={totals['raw_get_ms']:.3f} ms, "
          f"raw_get_mapped(Full, CRC verified)={totals['raw_get_mapped_full_ms']:.3f} ms, "
          f"raw_get_mapped(BoundsOnly, lazy)={totals['raw_get_mapped_lazy_ms']:.3f} ms", flush=True)
    print(f"[BENCH] speedup vs lz4 get: Full verified={totals['speedup_full_vs_lz4_get']:.2f}x, "
          f"lazy={totals['speedup_lazy_vs_lz4_get']:.2f}x; disk bytes lz4={totals['lz4_disk_bytes']} "
          f"raw_aligned={totals['raw_disk_bytes']} bloat={totals['disk_bloat_ratio']:.4f}x", flush=True)
    print(f"[BENCH] breakdown 58.4 MB: crc32={breakdown['crc32_slab_ms']:.3f} ms, "
          f"sha256={breakdown['sha256_slab_ms']:.3f} ms, ifstream_read={breakdown['ifstream_read_slab_ms']:.3f} ms, "
          f"mmap={breakdown['mmap_slab_ms']:.4f} ms, mmap+crc(touch)={breakdown['mmap_plus_crc_slab_ms']:.3f} ms",
          flush=True)
    print(f"[BENCH] LZ4 4 MB: compressible encode={breakdown['lz4_encode_compressible_4mb_ms']:.3f} ms "
          f"ratio={breakdown['lz4_ratio_compressible']:.4f} decode={breakdown['lz4_decode_compressible_4mb_ms']:.3f} ms; "
          f"incompressible encode={breakdown['lz4_encode_incompressible_4mb_ms']:.3f} ms "
          f"ratio={breakdown['lz4_ratio_incompressible']:.4f}; smooth FP16 ratio={breakdown['lz4_ratio_fp16_smooth']:.4f}",
          flush=True)
    print("", flush=True)

    check("bench_mapped_full_verified_not_slower_than_lz4_get",
          totals["raw_get_mapped_full_ms"] <= totals["lz4_get_ms"],
          f"{totals['raw_get_mapped_full_ms']:.3f} ms vs {totals['lz4_get_ms']:.3f} ms")
    check("bench_disk_bloat_bounded_under_2pct",
          totals["disk_bloat_ratio"] <= 1.02,
          f"bloat={totals['disk_bloat_ratio']:.4f}x")
    check("bench_mapped_lazy_is_sub_millisecond",
          totals["raw_get_mapped_lazy_ms"] < 1.0,
          f"{totals['raw_get_mapped_lazy_ms']:.3f} ms for 58.4 MB")
    check("bench_payload_slab_is_58mb",
          bench.get("payload_bytes") == 42467328 + 10616832 + 2654208 + 2654208,
          str(bench.get("payload_bytes")))
    check("bench_reports_2x_win_with_verified_checksum",
          totals["speedup_full_vs_lz4_get"] >= 2.0,
          f"{totals['speedup_full_vs_lz4_get']:.2f}x after touching every mapped page")


def test_cli_surface(tmp: Path) -> None:
    check("cli_binary_present", Path(CLI).is_file(), CLI)
    cache_dir = tmp / "cli_cache"
    env = dict(os.environ, BLAZINGTABLE_BTCACHE_DIR=str(cache_dir),
               BLAZINGTABLE_BTCACHE_BUDGET_MB="2")
    env.pop("BLAZINGTABLE_BTCACHE_CODEC", None)

    rc, out, err = run([CLI, "cache", "selftest", "--json"], timeout=120, env=env)
    doc = json_strict(out, "cache_selftest")
    checks = doc.get("checks") or []
    failed = [c for c in checks if not c.get("ok")]
    check("locked_store_selftest_still_green",
          rc == 0 and len(checks) >= 17 and not failed and doc.get("failed_count") == 0,
          f"passed={doc.get('passed_count')} failed={doc.get('failed_count')} {failed[:2]} {err[-160:]}")

    rc, out, err = run([CLI, "cache", "status", "--json"], env=env)
    fc = (json_strict(out, "cache_status_default").get("feature_cache") or {})
    check("status_reports_lz4_default_codec",
          rc == 0 and fc.get("codec") == "lz4" and fc.get("storage_codec") == "lz4"
          and fc.get("raw_aligned_entries") == 0 and fc.get("mapped_hits") == 0
          and fc.get("mapped_fallbacks") == 0,
          json.dumps({k: fc.get(k) for k in ("codec", "storage_codec", "raw_aligned_entries",
                                             "mapped_hits", "mapped_fallbacks")}))
    check("status_is_privacy_clean", str(cache_dir) not in out and str(tmp) not in out, out[:160])

    env_raw = dict(env, BLAZINGTABLE_BTCACHE_CODEC="raw_aligned")
    rc, out, err = run([CLI, "cache", "status", "--json"], env=env_raw)
    fc_raw = (json_strict(out, "cache_status_raw").get("feature_cache") or {})
    check("status_honours_raw_aligned_env_codec",
          rc == 0 and fc_raw.get("codec") == "raw_aligned"
          and fc_raw.get("storage_codec") == "raw_aligned",
          json.dumps({k: fc_raw.get(k) for k in ("codec", "storage_codec")}))

    env_bad = dict(env, BLAZINGTABLE_BTCACHE_CODEC="snappy")
    rc, out, err = run([CLI, "cache", "status", "--json"], env=env_bad)
    fc_bad = (json_strict(out, "cache_status_bad_codec").get("feature_cache") or {})
    check("invalid_env_codec_rejected_loudly_and_default_kept",
          rc == 0 and fc_bad.get("codec") == "lz4"
          and "[FEATURE_CACHE_INVALID_CODEC]" in err,
          (err.strip() or "no stderr")[-200:])

    env_budget_bad = dict(env, BLAZINGTABLE_BTCACHE_BUDGET_MB="2GB")
    env_budget_bad.pop("BLAZINGTABLE_BTCACHE_CODEC", None)
    rc, out, err = run([CLI, "cache", "status", "--json"], env=env_budget_bad)
    fc_b = (json_strict(out, "cache_status_bad_budget").get("feature_cache") or {})
    check("a1_strict_budget_validation_still_loud",
          rc == 0 and fc_b.get("budget_bytes") == 10 * 1024 * 1024 * 1024
          and "[FEATURE_CACHE_INVALID_BUDGET]" in err,
          f"budget={fc_b.get('budget_bytes')} {err.strip()[-160:]}")

    rc, out, err = run([CLI, "cache", "verify", "--json"], env=env)
    vr = json_strict(out, "cache_verify")
    check("cache_verify_cli_ok", rc == 0 and vr.get("ok") is True and vr.get("corrupt_removed") == 0,
          out[:160])


def main() -> int:
    tmp = Path(tempfile.mkdtemp(prefix="p20_b3_"))
    try:
        test_probe(tmp)
        test_cli_surface(tmp)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print(f"\nP20 B3 mmap FPN cache: {PASS} passed, {FAIL} failed", flush=True)
    return 0 if FAIL == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
