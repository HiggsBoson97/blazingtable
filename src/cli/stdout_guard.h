#pragma once

#include <cerrno>
#include <cstdio>
#include <fcntl.h>
#include <iostream>
#include <string>
#include <unistd.h>

namespace bt {
namespace cli {

// Isolates POSIX fd 1 (`STDOUT_FILENO`) while JSON/JSONL CLI commands execute
// CoreML / E5RT / Metal / LibRaw calls.
//
// Apple CoreML/E5RT C++ internals occasionally print diagnostic text directly
// to fd 1 (e.g. `E5RT encountered an STL exception...`). Redirecting fd 1 to
// fd 2 (`STDERR_FILENO`) during execution and writing structured JSON payloads
// directly to the saved original stdout fd guarantees strictly valid JSON on
// stdout under all conditions.
class StdoutJsonGuard {
 public:
  explicit StdoutJsonGuard(bool active) : active_(active) {
    if (!active_) return;
    std::fflush(stdout);
    std::cout.flush();
    saved_fd_ = ::fcntl(STDOUT_FILENO, F_DUPFD_CLOEXEC, 3);
    if (saved_fd_ >= 0) {
      ::dup2(STDERR_FILENO, STDOUT_FILENO);
    }
  }

  ~StdoutJsonGuard() {
    restore();
  }

  void write_json(const std::string& payload) const {
    if (saved_fd_ >= 0) {
      const char* p = payload.data();
      size_t rem = payload.size();
      while (rem > 0) {
        const ssize_t n = ::write(saved_fd_, p, rem);
        if (n > 0) {
          p += n;
          rem -= size_t(n);
        } else if (n < 0 && errno == EINTR) {
          continue;
        } else {
          break;
        }
      }
    } else {
      std::cout << payload;
      std::cout.flush();
    }
  }

  void restore() {
    if (saved_fd_ >= 0) {
      std::fflush(stdout);
      std::cout.flush();
      ::dup2(saved_fd_, STDOUT_FILENO);
      ::close(saved_fd_);
      saved_fd_ = -1;
    }
  }

  StdoutJsonGuard(const StdoutJsonGuard&) = delete;
  StdoutJsonGuard& operator=(const StdoutJsonGuard&) = delete;

 private:
  bool active_ = false;
  int saved_fd_ = -1;
};

}  // namespace cli
}  // namespace bt
