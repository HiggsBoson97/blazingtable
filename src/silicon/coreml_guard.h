#pragma once

#include <cerrno>
#include <cstdlib>
#include <fcntl.h>
#include <filesystem>
#include <mutex>
#include <string>
#include <sys/file.h>
#include <unistd.h>

namespace bt {

// Cross-process + in-process re-entrant RAII guard around Apple CoreML / E5RT
// model loading, bundle compilation, eviction, and deallocation (NOT warm inference).
//
// macOS CoreML E5RT compiles/caches `.mlmodelc` plans into a shared per-app
// directory (`~/Library/Caches/blazingtable/com.apple.e5rt.e5bundlecache/`)
// using non-atomic directory renames. Concurrent `blazingtable` processes
// racing into that cache trigger E5RT STL `rename: Directory not empty`
// exceptions, `MPSGraphTensorData` zero-rank assertions, and 10x stalls.
// Serializing via `flock()` on a dedicated user lock file eliminates the race
// deterministically while remaining exception-safe and re-entrant per process.
class CoreMlProcessLock {
 public:
  CoreMlProcessLock() {
    auto& st = state();
    st.mu.lock();
    locked_mu_ = true;
    if (st.depth == 0) {
      st.fd = acquire_file_lock();
    }
    ++st.depth;
  }

  ~CoreMlProcessLock() {
    if (!locked_mu_) return;
    auto& st = state();
    --st.depth;
    if (st.depth == 0 && st.fd >= 0) {
      ::flock(st.fd, LOCK_UN);
      ::close(st.fd);
      st.fd = -1;
    }
    st.mu.unlock();
  }

  CoreMlProcessLock(const CoreMlProcessLock&) = delete;
  CoreMlProcessLock& operator=(const CoreMlProcessLock&) = delete;

 private:
  struct State {
    std::recursive_mutex mu;
    int depth = 0;
    int fd = -1;
  };

  static State& state() {
    static State s;
    return s;
  }

  static std::string resolve_lock_path() {
    if (const char* env_lock = std::getenv("BLAZINGTABLE_COREML_LOCK");
        env_lock && *env_lock) {
      return std::string(env_lock);
    }
    if (const char* home = std::getenv("HOME"); home && *home) {
      std::filesystem::path dir =
          std::filesystem::path(home) / ".local" / "share" / "blazingtable";
      std::error_code ec;
      std::filesystem::create_directories(dir, ec);
      if (!ec) return (dir / ".coreml.lock").string();
    }
    return "/tmp/blazingtable-coreml-" + std::to_string(::geteuid()) + ".lock";
  }

  static int acquire_file_lock() {
    const std::string path = resolve_lock_path();
    int fd = ::open(path.c_str(), O_CREAT | O_RDWR | O_CLOEXEC, 0600);
    if (fd < 0) return -1;
    while (::flock(fd, LOCK_EX) != 0) {
      if (errno == EINTR) continue;
      ::close(fd);
      return -1;
    }
    return fd;
  }

  bool locked_mu_ = false;
};

}  // namespace bt
