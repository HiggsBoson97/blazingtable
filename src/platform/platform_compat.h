#pragma once

/// Portable platform shim layer (P28-B1) — the ONE place where the engine asks the
/// operating system for something instead of the Apple frameworks.
///
/// Every helper here has exactly two implementations, both in platform_compat.cpp:
///   * macOS: CommonCrypto (sha256), `_NSGetExecutablePath`, `mach_task_basic_info`,
///     Mach VM counters + `sysctl` (headroom), `<compression.h>` LZ4;
///   * Linux: OpenSSL EVP (sha256), `/proc/self/exe`, `/proc/self/status` VmRSS,
///     `/proc/meminfo` MemAvailable, `<lz4.h>` LZ4.
///
/// This header is pure C++20: no Apple header, no framework type, no Objective-C import
/// directive, so a plain `.cpp` translation unit includes it on either platform.
///
/// HW: `available_ram_mb()` reports the memory the process may still allocate, not raw
/// HW: physical RAM, so a headless 14 GiB unified-memory host reports its real headroom
/// HW: and can fail loud below the 1536 MB AI residency floor instead of over-committing.

#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace bt {
namespace platform {

/// Largest worker count `parallel_for` will spawn, whatever the host reports.
inline constexpr size_t kMaxParallelThreads = 16;

/// Lowercase hex SHA-256 of `size` bytes at `data` (64 chars). Empty when `data` is
/// null with a non-zero size, because that is a caller bug and not an empty digest.
std::string sha256_bytes(const void* data, size_t size);

/// Convenience overloads over the same digest (no NUL terminator is ever hashed).
inline std::string sha256_bytes(const std::string& text) {
  return sha256_bytes(text.data(), text.size());
}
inline std::string sha256_bytes(const std::vector<uint8_t>& bytes) {
  return sha256_bytes(bytes.data(), bytes.size());
}

/// Streaming lowercase hex SHA-256 of a whole file in 64 KiB chunks, so a multi-gigabyte
/// weight or RAW file never has to sit in memory. False plus a short `err` token
/// (`open_failed`, `read_failed`) on any I/O failure; `out_hex` is untouched then.
bool sha256_file(const std::string& path, std::string& out_hex, std::string& err);

/// Absolute path of the running executable, or "" when the OS refuses to answer.
std::string executable_path();

/// Resident set size of this process in MiB (mach_task_basic_info / /proc/self/status).
double current_rss_mb();

/// Memory this process may still allocate in MiB (Mach VM free + inactive + speculative
/// pages, sysctl hw.memsize fallback / /proc/meminfo MemAvailable). Zero means the query
/// itself failed.
double available_ram_mb();

/// Worst-case LZ4 block size for `src_len` bytes, so a caller can size its buffer once.
inline size_t lz4_compress_bound(size_t src_len) { return src_len + src_len / 255 + 16; }

/// LZ4 block compress `src` into `dst`. Returns the bytes written, or 0 when the
/// destination is too small, the block is malformed or the arguments are unusable.
size_t lz4_compress(const void* src, size_t src_len, void* dst, size_t dst_cap);

/// LZ4 block decompress `src` into `dst`. Returns the bytes written, or 0 on malformed
/// input, a truncated destination or bad arguments.
size_t lz4_decompress(const void* src, size_t src_len, void* dst, size_t dst_cap);

/// Runs `fn(index)` for every index in [0, count) over a bounded pool of std::threads
/// (count == 0 or count == 1 never spawns one). A worker handles one static contiguous
/// range, so results land by index and a reduction is bit-identical to the sequential
/// loop. The first exception thrown by `fn` is rethrown after every worker joins.
/// `max_threads` 0 means `hardware_concurrency()`, clamped to kMaxParallelThreads.
void run_parallel(size_t count, size_t max_threads, const std::function<void(size_t)>& fn);

/// Typed front door: parallel_for(count, [&](size_t i) { ... }).
template <typename Fn>
void parallel_for(size_t count, Fn&& fn, size_t max_threads = 0) {
  std::function<void(size_t)> task = [&fn](size_t index) { fn(index); };
  run_parallel(count, max_threads, task);
}

}  // namespace platform
}  // namespace bt
