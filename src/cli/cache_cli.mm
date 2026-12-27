#include "cli/cli.h"
#include "cli/cli_parse.h"

#include "silicon/feature_cache.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include <unistd.h>

namespace bt {
namespace cli {

namespace {

namespace fs = std::filesystem;

struct CacheCheck {
  std::string name;
  bool ok = false;
};

std::string quote_json(const std::string& s) {
  std::string out;
  out.reserve(s.size() + 8);
  for (char c : s) {
    if (c == '"' || c == '\\') { out.push_back('\\'); out.push_back(c); }
    else if (c == '\n') out += "\\n";
    else out.push_back(c);
  }
  return out;
}

std::vector<uint8_t> synthetic_payload(size_t n, uint32_t seed) {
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

std::string entry_path(const std::string& root, const std::string& key) {
  return (fs::path(root) / (key + ".btf")).string();
}

bool corrupt_file_byte(const std::string& path, long offset_from_end) {
  std::ifstream ifs(path, std::ios::binary);
  if (!ifs.is_open()) return false;
  std::vector<uint8_t> bytes((std::istreambuf_iterator<char>(ifs)),
                             std::istreambuf_iterator<char>());
  ifs.close();
  if (bytes.size() < 16) return false;
  const long idx = offset_from_end < 0
                       ? long(bytes.size()) + offset_from_end
                       : offset_from_end;
  if (idx < 0 || size_t(idx) >= bytes.size()) return false;
  bytes[size_t(idx)] ^= 0x5A;
  std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
  if (!ofs.is_open()) return false;
  ofs.write(reinterpret_cast<const char*>(bytes.data()), std::streamsize(bytes.size()));
  ofs.flush();
  return ofs.good();
}

bool run_selftest(std::string& json_out) {
  const fs::path base = fs::temp_directory_path() /
                        ("btcache_selftest_" + std::to_string(long(::getpid())));
  std::error_code ec;
  fs::remove_all(base, ec);
  fs::create_directories(base, ec);
  std::vector<CacheCheck> checks;
  auto add = [&](const std::string& name, bool ok) { checks.push_back({name, ok}); };

  add("sha256_known_vector",
      FeatureCache::sha256_hex("abc", 3) ==
          "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");

  std::vector<uint8_t> pixels = synthetic_payload(4096, 7u);
  const std::string k1 = FeatureCache::make_key(pixels.data(), pixels.size(), 64, 32, 4, true, 1,
                                                "sam31_image_encoder", "v1");
  const std::string k1b = FeatureCache::make_key(pixels.data(), pixels.size(), 64, 32, 4, true, 1,
                                                 "sam31_image_encoder", "v1");
  const std::string k1_v2 = FeatureCache::make_key(pixels.data(), pixels.size(), 64, 32, 4, true, 1,
                                                   "sam31_image_encoder", "v2");
  const std::string k1_ori6 = FeatureCache::make_key(pixels.data(), pixels.size(), 64, 32, 4, true, 6,
                                                     "sam31_image_encoder", "v1");
  std::vector<uint8_t> pixels_other = pixels;
  pixels_other[123] ^= 0x7F;
  const std::string k1_other = FeatureCache::make_key(pixels_other.data(), pixels_other.size(), 64, 32, 4, true, 1,
                                                      "sam31_image_encoder", "v1");
  add("make_key_deterministic", k1.size() == 64 && k1 == k1b);
  add("key_invalidates_encoder_version", k1 != k1_v2);
  add("key_invalidates_orientation_norm", k1 != k1_ori6);
  add("key_invalidates_frame_pixels", k1 != k1_other);

  FeatureCacheOptions opts;
  opts.root = (base / "store").string();
  opts.budget_bytes = 16ull * 1024ull * 1024ull;
  FeatureCache cache(opts);

  const std::string key_a = FeatureCache::sha256_hex("unit-a", 6);
  const std::string key_b = FeatureCache::sha256_hex("unit-b", 6);
  const std::string key_c = FeatureCache::sha256_hex("unit-c", 6);
  const std::string key_missing = FeatureCache::sha256_hex("unit-missing", 12);
  std::vector<uint8_t> payload_a = synthetic_payload(8192, 11u);
  std::vector<uint8_t> payload_b = synthetic_payload(8192, 13u);
  double store_ms = 0.0, load_ms = 0.0;
  const bool put_a = cache.put(key_a, payload_a.data(), payload_a.size(), &store_ms);
  std::vector<uint8_t> got_a;
  const bool get_a = cache.get(key_a, got_a, &load_ms);
  add("roundtrip_put_get",
      put_a && get_a && got_a == payload_a && store_ms >= 0.0 && load_ms >= 0.0);
  std::vector<uint8_t> got_missing;
  add("missing_key_is_miss", !cache.get(key_missing, got_missing));
  std::string entry_a = entry_path(opts.root, key_a);
  add("entry_is_content_addressed_file", fs::is_regular_file(entry_a));

  {
    std::ifstream ifs(entry_a, std::ios::binary);
    std::string blob((std::istreambuf_iterator<char>(ifs)),
                     std::istreambuf_iterator<char>());
    const std::string stats_a = cache.stats_json(true);
    add("entry_has_no_absolute_path",
        !blob.empty() && blob.find(opts.root) == std::string::npos &&
            stats_a.find(opts.root) == std::string::npos &&
            stats_a.find(base.string()) == std::string::npos);
  }

  const bool put_b = cache.put(key_b, payload_b.data(), payload_b.size());
  const bool corrupted = corrupt_file_byte(entry_path(opts.root, key_b), -5);
  std::vector<uint8_t> got_b;
  const bool get_b_after_corrupt = cache.get(key_b, got_b);
  const bool removed_b = !fs::exists(entry_path(opts.root, key_b));
  const bool re_put_b = cache.put(key_b, payload_b.data(), payload_b.size());
  std::vector<uint8_t> got_b2;
  const bool re_get_b = cache.get(key_b, got_b2);
  add("corrupt_payload_crc_recovery",
      put_b && corrupted && !get_b_after_corrupt && removed_b && re_put_b && re_get_b &&
          got_b2 == payload_b);

  const bool put_c = cache.put(key_c, payload_a.data(), payload_a.size());
  const bool hdr_bad = corrupt_file_byte(entry_path(opts.root, key_c), 0);
  std::vector<uint8_t> got_c;
  add("corrupt_header_recovery",
      put_c && hdr_bad && !cache.get(key_c, got_c) && !fs::exists(entry_path(opts.root, key_c)));

  const std::string stats_text = cache.stats_json(true);
  add("stats_json_fields",
      stats_text.find("\"entries\"") != std::string::npos &&
          stats_text.find("\"bytes\"") != std::string::npos &&
          stats_text.find("\"budget_bytes\"") != std::string::npos &&
          stats_text.find("\"hits\"") != std::string::npos &&
          stats_text.find("\"misses\"") != std::string::npos &&
          stats_text.find("\"writes\"") != std::string::npos &&
          stats_text.find("\"evictions\"") != std::string::npos &&
          stats_text.find("\"budget_evictions\"") != std::string::npos &&
          stats_text.find("\"corrupt_evictions\"") != std::string::npos);

  {
    FeatureCacheOptions lru_opts;
    lru_opts.root = (base / "lru").string();
    lru_opts.budget_bytes = 8500;
    FeatureCache lru(lru_opts);
    std::vector<uint8_t> p = synthetic_payload(4096, 17u);
    const std::string la = FeatureCache::sha256_hex("lru-a", 5);
    const std::string lb = FeatureCache::sha256_hex("lru-b", 5);
    const std::string lc = FeatureCache::sha256_hex("lru-c", 5);
    const bool pa = lru.put(la, p.data(), p.size());
    fs::last_write_time(entry_path(lru_opts.root, la),
                        fs::file_time_type::clock::now() - std::chrono::hours(3), ec);
    const bool pb = lru.put(lb, p.data(), p.size());
    fs::last_write_time(entry_path(lru_opts.root, lb),
                        fs::file_time_type::clock::now() - std::chrono::hours(2), ec);
    const bool pc = lru.put(lc, p.data(), p.size());
    fs::last_write_time(entry_path(lru_opts.root, lc),
                        fs::file_time_type::clock::now() - std::chrono::hours(1), ec);
    std::vector<uint8_t> out;
    const bool oldest_evicted = pa && pb && pc && !fs::exists(entry_path(lru_opts.root, la));
    const bool newer_kept = fs::exists(entry_path(lru_opts.root, lb)) &&
                            fs::exists(entry_path(lru_opts.root, lc));
    const std::string lru_stats = lru.stats_json(false);
    const bool budget_evicted = lru_stats.find("\"budget_evictions\":1") != std::string::npos;
    add("lru_budget_evicts_oldest", oldest_evicted && newer_kept && budget_evicted);
    add("lru_budget_get_kept", lru.get(lb, out) && out == p);
    const uint64_t evicted_all = lru.evict_all();
    add("evict_all_clears_store", evicted_all >= 1 && lru.stats_json(false).find("\"entries\":0") != std::string::npos);
  }

  {
    FeatureCacheOptions vr_opts;
    vr_opts.root = (base / "verify").string();
    vr_opts.budget_bytes = 1024ull * 1024ull;
    FeatureCache vr(vr_opts);
    std::vector<uint8_t> p = synthetic_payload(2048, 19u);
    const std::string good = FeatureCache::sha256_hex("verify-good", 11);
    const std::string bad = FeatureCache::sha256_hex("verify-bad", 10);
    const bool pg = vr.put(good, p.data(), p.size());
    const bool pb = vr.put(bad, p.data(), p.size());
    const bool corrupt_ok = corrupt_file_byte(entry_path(vr_opts.root, bad), -2);
    uint64_t scanned = 0, removed = 0;
    vr.verify_and_repair(&scanned, &removed);
    std::vector<uint8_t> out;
    add("verify_repair_removes_corrupt",
        pg && pb && corrupt_ok && scanned == 2 && removed == 1 &&
            fs::exists(entry_path(vr_opts.root, good)) &&
            !fs::exists(entry_path(vr_opts.root, bad)) && vr.get(good, out) && out == p);
  }

  FeatureCacheOptions dis_opts;
  dis_opts.root = (base / "disabled").string();
  dis_opts.enabled = false;
  FeatureCache disabled(dis_opts);
  std::vector<uint8_t> out;
  add("disabled_cache_never_hits",
      !disabled.put(key_a, payload_a.data(), payload_a.size()) &&
          !disabled.get(key_a, out));

  fs::remove_all(base, ec);

  std::ostringstream os;
  int passed = 0, failed = 0;
  for (const auto& c : checks) (c.ok ? passed : failed) += 1;
  os << "{\"ok\":true";
  os << ",\"passed_count\":" << passed << ",\"failed_count\":" << failed << ",\"checks\":[";
  for (size_t i = 0; i < checks.size(); ++i) {
    if (i) os << ",";
    os << "{\"name\":\"" << quote_json(checks[i].name) << "\",\"ok\":"
       << (checks[i].ok ? "true" : "false") << "}";
  }
  os << "]}";
  json_out = os.str();
  return failed == 0;
}

int parse_cache_flags(int argc, char** argv, bool& json, bool& all, uint64_t& budget_bytes,
                      bool& budget_set, std::string& mask_arg, uint32_t& width, uint32_t& height,
                      std::vector<std::string>& positional) {
  for (int i = 2; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "--json" || a == "--log-json") { json = true; }
    else if (a == "--all") { all = true; }
    else if (a == "--budget-mb") {
      if (i + 1 >= argc) {
        std::fprintf(stderr, "blazingtable cache: --budget-mb requires a value\n");
        return kExitUsage;
      }
      uint64_t bytes = 0;
      if (!parse_mebibytes_to_bytes(argv[++i], bytes)) {
        std::fprintf(stderr,
                     "blazingtable cache: --budget-mb must be a finite number of MiB in "
                     "(0, %llu]\n",
                     static_cast<unsigned long long>(kMaxBudgetMb));
        return kExitUsage;
      }
      budget_bytes = bytes;
      budget_set = true;
    } else if (a == "--mask") {
      if (i + 1 >= argc) return kExitUsage;
      mask_arg = argv[++i];
    } else if (a == "--width") {
      if (i + 1 >= argc || !parse_strict_u32(argv[++i], width)) {
        std::fprintf(stderr, "blazingtable cache: --width requires a non-negative integer\n");
        return kExitUsage;
      }
    } else if (a == "--height") {
      if (i + 1 >= argc || !parse_strict_u32(argv[++i], height)) {
        std::fprintf(stderr, "blazingtable cache: --height requires a non-negative integer\n");
        return kExitUsage;
      }
    } else if (!a.empty() && a[0] == '-') {
      std::fprintf(stderr, "blazingtable cache: unknown flag '%s'\n", a.c_str());
      return kExitUsage;
    } else {
      positional.push_back(a);
    }
  }
  return kExitOk;
}

}  // namespace

int run_cache_cli(int argc, char** argv) {
  const std::string sub = (argc >= 2) ? argv[1] : "status";
  if (sub == "--help" || sub == "-h" || sub == "help") {
    std::printf(
        "blazingtable cache -- content-addressed .btcache neural feature store\n"
        "\n"
        "Usage:\n"
        "  blazingtable cache status [--json]\n"
        "  blazingtable cache evict [--all] [--budget-mb N] [--json]\n"
        "  blazingtable cache verify [--json]\n"
        "  blazingtable cache selftest [--json]\n"
        "  blazingtable cache precompute <input> [--mask subject|box:...|...]\n"
        "                              [--width N --height N] [--json]\n");
    return kExitOk;
  }
  bool json = false, all = false;
  uint64_t budget_bytes = 0;
  bool budget_set = false;
  std::string mask_arg;
  uint32_t width = 0, height = 0;
  std::vector<std::string> positional;
  const int parse_rc = parse_cache_flags(argc, argv, json, all, budget_bytes, budget_set, mask_arg,
                                         width, height, positional);
  if (parse_rc != kExitOk) return parse_rc;

  if (sub == "status") {
    FeatureCache cache;
    const std::string stats = cache.stats_json(true);
    if (json) {
      std::printf("{\"ok\":true,\"feature_cache\":%s}\n", stats.c_str());
    } else {
      std::printf("%s\n", stats.c_str());
    }
    return kExitOk;
  }
  if (sub == "evict") {
    FeatureCache cache;
    // WHY: 0 keeps the configured budget; --budget-mb is parsed strictly, so a
    // WHY: malformed value can never reach this fallback.
    const uint64_t evicted = all ? cache.evict_all()
                                 : cache.evict_to_budget(budget_set ? budget_bytes : 0);
    const std::string stats = cache.stats_json(false);
    if (json) {
      std::printf("{\"ok\":true,\"evicted\":%llu,\"feature_cache\":%s}\n",
                  static_cast<unsigned long long>(evicted), stats.c_str());
    } else {
      std::printf("evicted=%llu %s\n", static_cast<unsigned long long>(evicted), stats.c_str());
    }
    return kExitOk;
  }
  if (sub == "verify") {
    FeatureCache cache;
    uint64_t scanned = 0, removed = 0;
    cache.verify_and_repair(&scanned, &removed);
    const std::string stats = cache.stats_json(false);
    if (json) {
      std::printf("{\"ok\":true,\"scanned\":%llu,\"corrupt_removed\":%llu,\"feature_cache\":%s}\n",
                  static_cast<unsigned long long>(scanned),
                  static_cast<unsigned long long>(removed), stats.c_str());
    } else {
      std::printf("scanned=%llu corrupt_removed=%llu %s\n",
                  static_cast<unsigned long long>(scanned),
                  static_cast<unsigned long long>(removed), stats.c_str());
    }
    return kExitOk;
  }
  if (sub == "selftest") {
    std::string payload;
    const bool ok = run_selftest(payload);
    if (json) {
      std::printf("%s\n", payload.c_str());
    } else {
      std::printf("%s\n", payload.c_str());
    }
    return ok ? kExitOk : kExitFailure;
  }
  if (sub == "precompute") {
    if (positional.empty()) {
      std::fprintf(stderr, "blazingtable cache precompute: needs an input path\n");
      return kExitUsage;
    }
    const std::string input = positional.front();
    fs::path out = fs::temp_directory_path() /
                   ("btcache_precompute_" + std::to_string(long(::getpid())) + ".png");
    std::vector<std::string> args;
    args.push_back("render");
    args.push_back(input);
    args.push_back(out.string());
    args.push_back("--overwrite");
    args.push_back("--no-grade-autoload");
    if (width > 0 && height > 0) {
      args.push_back("--width");
      args.push_back(std::to_string(width));
      args.push_back("--height");
      args.push_back(std::to_string(height));
    }
    args.push_back("--ai-mask");
    args.push_back(mask_arg.empty() ? std::string("box:0.25,0.25,0.75,0.75") : mask_arg);
    args.push_back("--json");
    std::vector<char*> argv_vec;
    for (auto& s : args) argv_vec.push_back(const_cast<char*>(s.c_str()));
    argv_vec.push_back(nullptr);
    const int rc = run_render(int(args.size()), argv_vec.data());
    std::error_code ec;
    fs::remove(out, ec);
    return rc;
  }
  std::fprintf(stderr, "blazingtable cache: unknown subcommand '%s'\n", sub.c_str());
  return kExitUsage;
}

}  // namespace cli
}  // namespace bt
