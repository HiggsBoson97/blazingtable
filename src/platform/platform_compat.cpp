#include "platform/platform_compat.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <exception>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#if defined(__APPLE__)
#include <CommonCrypto/CommonDigest.h>
#include <compression.h>
#include <mach-o/dyld.h>
#include <mach/mach.h>
#include <mach/mach_host.h>
#include <sys/sysctl.h>
#else
#include <limits.h>
#include <lz4.h>
#include <openssl/evp.h>
#include <unistd.h>
#endif

namespace bt {
namespace platform {

namespace {

std::string hex_of(const unsigned char* bytes, size_t count) {
  static const char kHex[] = "0123456789abcdef";
  std::string out(count * 2, '\0');
  for (size_t i = 0; i < count; ++i) {
    out[2 * i] = kHex[bytes[i] >> 4];
    out[2 * i + 1] = kHex[bytes[i] & 0x0Fu];
  }
  return out;
}

}  // namespace

#if defined(__APPLE__)

std::string sha256_bytes(const void* data, size_t size) {
  if (data == nullptr && size != 0) return std::string();
  CC_SHA256_CTX ctx;
  CC_SHA256_Init(&ctx);
  const unsigned char* p = static_cast<const unsigned char*>(data);
  // WHY: CC_SHA256_Update takes a 32-bit CC_LONG, so a >4 GiB buffer would silently
  // WHY: hash a truncated prefix; feed the digest in bounded chunks instead.
  size_t offset = 0;
  while (offset < size) {
    const size_t chunk = std::min<size_t>(size - offset, size_t(1) << 30);
    CC_SHA256_Update(&ctx, p + offset, static_cast<CC_LONG>(chunk));
    offset += chunk;
  }
  unsigned char digest[CC_SHA256_DIGEST_LENGTH];
  CC_SHA256_Final(digest, &ctx);
  return hex_of(digest, CC_SHA256_DIGEST_LENGTH);
}

bool sha256_file(const std::string& path, std::string& out_hex, std::string& err) {
  if (path.empty()) {
    err = "open_failed";
    return false;
  }
  std::FILE* f = std::fopen(path.c_str(), "rb");
  if (f == nullptr) {
    err = "open_failed";
    return false;
  }
  CC_SHA256_CTX ctx;
  CC_SHA256_Init(&ctx);
  std::vector<unsigned char> buf(size_t(64) << 10);
  bool read_ok = true;
  for (;;) {
    const size_t got = std::fread(buf.data(), 1, buf.size(), f);
    if (got > 0) CC_SHA256_Update(&ctx, buf.data(), static_cast<CC_LONG>(got));
    if (got < buf.size()) {
      if (std::ferror(f) != 0) {
        err = "read_failed";
        read_ok = false;
      }
      break;
    }
  }
  std::fclose(f);
  if (!read_ok) return false;
  unsigned char digest[CC_SHA256_DIGEST_LENGTH];
  CC_SHA256_Final(digest, &ctx);
  out_hex = hex_of(digest, CC_SHA256_DIGEST_LENGTH);
  return true;
}

std::string executable_path() {
  uint32_t size = 0;
  _NSGetExecutablePath(nullptr, &size);
  // WHY: the required size can shrink between the two calls when the executable moves,
  // WHY: so retry the bounded loop instead of trusting one sizing call.
  for (int attempt = 0; attempt < 4 && size > 0; ++attempt) {
    std::string buf(size_t(size) + 1, '\0');
    uint32_t cap = size;
    if (_NSGetExecutablePath(buf.data(), &cap) == 0) {
      buf.resize(std::strlen(buf.c_str()));
      return buf;
    }
    size = cap;
  }
  return std::string();
}

double current_rss_mb() {
  mach_task_basic_info info{};
  mach_msg_type_number_t count = MACH_TASK_BASIC_INFO_COUNT;
  const kern_return_t kr =
      task_info(mach_task_self(), MACH_TASK_BASIC_INFO, reinterpret_cast<task_info_t>(&info), &count);
  if (kr != KERN_SUCCESS) return 0.0;
  return static_cast<double>(info.resident_size) / (1024.0 * 1024.0);
}

double available_ram_mb() {
  // WHY: os_proc_available_memory is API_UNAVAILABLE(macos) in the SDK, so the macOS headroom
  // WHY: comes from the Mach VM counters: free + inactive + speculative pages are what the
  // WHY: kernel can still hand out without paging the wired Metal / MLX footprint.
  const mach_port_t host_port = mach_host_self();
  vm_size_t page_size = 0;
  if (host_page_size(host_port, &page_size) != KERN_SUCCESS || page_size == 0) {
    page_size = vm_size_t(16384);
  }
  vm_statistics64_data_t vm{};
  mach_msg_type_number_t count = HOST_VM_INFO64_COUNT;
  if (host_statistics64(host_port, HOST_VM_INFO64, reinterpret_cast<host_info64_t>(&vm), &count) ==
      KERN_SUCCESS) {
    const double pages = static_cast<double>(vm.free_count) +
                         static_cast<double>(vm.inactive_count) +
                         static_cast<double>(vm.speculative_count);
    return pages * static_cast<double>(page_size) / (1024.0 * 1024.0);
  }
  int64_t hw_memsize = 0;
  size_t len = sizeof(hw_memsize);
  if (sysctlbyname("hw.memsize", &hw_memsize, &len, nullptr, 0) == 0 && hw_memsize > 0) {
    return static_cast<double>(hw_memsize) / (1024.0 * 1024.0);
  }
  return 0.0;
}

size_t lz4_compress(const void* src, size_t src_len, void* dst, size_t dst_cap) {
  if (src == nullptr || dst == nullptr || src_len == 0 || dst_cap == 0) return 0;
  return compression_encode_buffer(static_cast<uint8_t*>(dst), dst_cap,
                                   static_cast<const uint8_t*>(src), src_len, nullptr,
                                   COMPRESSION_LZ4);
}

size_t lz4_decompress(const void* src, size_t src_len, void* dst, size_t dst_cap) {
  if (src == nullptr || dst == nullptr || src_len == 0 || dst_cap == 0) return 0;
  return compression_decode_buffer(static_cast<uint8_t*>(dst), dst_cap,
                                   static_cast<const uint8_t*>(src), src_len, nullptr,
                                   COMPRESSION_LZ4);
}

#else  // !__APPLE__

std::string sha256_bytes(const void* data, size_t size) {
  if (data == nullptr && size != 0) return std::string();
  EVP_MD_CTX* ctx = EVP_MD_CTX_new();
  if (ctx == nullptr) return std::string();
  unsigned char digest[EVP_MAX_MD_SIZE];
  unsigned int digest_len = 0;
  bool ok = EVP_DigestInit_ex(ctx, EVP_sha256(), nullptr) == 1;
  if (ok && size != 0) ok = EVP_DigestUpdate(ctx, data, size) == 1;
  if (ok) ok = EVP_DigestFinal_ex(ctx, digest, &digest_len) == 1;
  EVP_MD_CTX_free(ctx);
  if (!ok || digest_len != 32) return std::string();
  return hex_of(digest, digest_len);
}

bool sha256_file(const std::string& path, std::string& out_hex, std::string& err) {
  if (path.empty()) {
    err = "open_failed";
    return false;
  }
  std::FILE* f = std::fopen(path.c_str(), "rb");
  if (f == nullptr) {
    err = "open_failed";
    return false;
  }
  EVP_MD_CTX* ctx = EVP_MD_CTX_new();
  if (ctx == nullptr || EVP_DigestInit_ex(ctx, EVP_sha256(), nullptr) != 1) {
    if (ctx != nullptr) EVP_MD_CTX_free(ctx);
    std::fclose(f);
    err = "digest_init_failed";
    return false;
  }
  std::vector<unsigned char> buf(size_t(64) << 10);
  bool ok = true;
  for (;;) {
    const size_t got = std::fread(buf.data(), 1, buf.size(), f);
    if (got > 0 && EVP_DigestUpdate(ctx, buf.data(), got) != 1) {
      err = "digest_update_failed";
      ok = false;
      break;
    }
    if (got < buf.size()) {
      if (std::ferror(f) != 0) {
        err = "read_failed";
        ok = false;
      }
      break;
    }
  }
  std::fclose(f);
  unsigned char digest[EVP_MAX_MD_SIZE];
  unsigned int digest_len = 0;
  if (ok) ok = EVP_DigestFinal_ex(ctx, digest, &digest_len) == 1;
  EVP_MD_CTX_free(ctx);
  if (!ok || digest_len != 32) {
    if (err.empty()) err = "digest_final_failed";
    return false;
  }
  out_hex = hex_of(digest, digest_len);
  return true;
}

std::string executable_path() {
  std::vector<char> buf(PATH_MAX, '\0');
  const ssize_t n = ::readlink("/proc/self/exe", buf.data(), buf.size() - 1);
  if (n <= 0) return std::string();
  return std::string(buf.data(), size_t(n));
}

namespace {

double proc_status_kb(const char* path, const char* key) {
  std::FILE* f = std::fopen(path, "rb");
  if (f == nullptr) return 0.0;
  char line[256];
  double kb = 0.0;
  const size_t key_len = std::strlen(key);
  while (std::fgets(line, sizeof(line), f) != nullptr) {
    if (std::strncmp(line, key, key_len) != 0) continue;
    unsigned long long value = 0;
    if (std::sscanf(line + key_len, "%llu", &value) == 1) kb = static_cast<double>(value);
    break;
  }
  std::fclose(f);
  return kb;
}

}  // namespace

double current_rss_mb() { return proc_status_kb("/proc/self/status", "VmRSS:") / 1024.0; }

double available_ram_mb() { return proc_status_kb("/proc/meminfo", "MemAvailable:") / 1024.0; }

size_t lz4_compress(const void* src, size_t src_len, void* dst, size_t dst_cap) {
  if (src == nullptr || dst == nullptr || src_len == 0 || dst_cap == 0) return 0;
  if (src_len > size_t(INT_MAX) || dst_cap > size_t(INT_MAX)) return 0;
  const int written = LZ4_compress_default(static_cast<const char*>(src), static_cast<char*>(dst),
                                           static_cast<int>(src_len), static_cast<int>(dst_cap));
  return written > 0 ? size_t(written) : 0;
}

size_t lz4_decompress(const void* src, size_t src_len, void* dst, size_t dst_cap) {
  if (src == nullptr || dst == nullptr || src_len == 0 || dst_cap == 0) return 0;
  if (src_len > size_t(INT_MAX) || dst_cap > size_t(INT_MAX)) return 0;
  const int written = LZ4_decompress_safe(static_cast<const char*>(src), static_cast<char*>(dst),
                                          static_cast<int>(src_len), static_cast<int>(dst_cap));
  return written > 0 ? size_t(written) : 0;
}

#endif  // __APPLE__

void run_parallel(size_t count, size_t max_threads, const std::function<void(size_t)>& fn) {
  if (count == 0 || !fn) return;
  size_t threads = max_threads;
  if (threads == 0) threads = size_t(std::thread::hardware_concurrency());
  threads = std::min(threads == 0 ? size_t(1) : threads, kMaxParallelThreads);
  threads = std::min(threads, count);
  if (threads <= 1) {
    for (size_t i = 0; i < count; ++i) fn(i);
    return;
  }
  std::mutex error_mutex;
  std::exception_ptr first_error;
  auto work = [&](size_t worker) {
    const size_t lo = count * worker / threads;
    const size_t hi = count * (worker + 1) / threads;
    try {
      for (size_t i = lo; i < hi; ++i) fn(i);
    } catch (...) {
      std::lock_guard<std::mutex> lock(error_mutex);
      if (!first_error) first_error = std::current_exception();
    }
  };
  std::vector<std::thread> pool;
  pool.reserve(threads - 1);
  for (size_t worker = 1; worker < threads; ++worker) pool.emplace_back(work, worker);
  work(0);
  for (auto& t : pool) t.join();
  if (first_error) std::rethrow_exception(first_error);
}

}  // namespace platform
}  // namespace bt
