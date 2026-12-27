#pragma once

#include "core/types.h"

#include <atomic>
#include <functional>
#include <mutex>
#include <string>
#include <thread>

namespace bt {

class MetalEngine;

/// Canonical per-user Unix domain socket path:
///   /tmp/blazingtable_<uid>_<sanitized_session>.sock
std::string session_socket_path(const std::string& session_name);

/// Sends one JSON-RPC line to the named warm session and reads one JSON response
/// line. When `auto_spawn` is true and nothing answers on the socket, this binary
/// is re-executed as `blazingtable render --serve-session <name>`.
bool session_request(const std::string& session_name,
                     const std::string& request_json_line,
                     std::string& response_json_line,
                     std::string& err,
                     bool auto_spawn = true);

/// Lifecycle state of a host, tracked independently of std::thread ownership so a
/// remote `shutdown` can never make stop() skip joining the worker.
enum class SessionState { Stopped, Starting, Running, Stopping };

/// Persistent Unix-socket Metal 4 server.
/// Runs either standalone (`blazingtable render --serve-session <name>`) OR embedded
/// inside `Blazingtable.app`, sharing the live MetalEngine + PipeState for 120 Hz
/// CLI <-> Desktop co-editing.
///
/// Ownership: start() creates the flock-protected socket, the self-pipe and the
/// worker thread, then hands every descriptor to the worker. Only the worker closes
/// the listener, unlinks the socket it owns and releases the per-session lock;
/// stop() merely signals the self-pipe and joins the worker thread.
class SessionHost {
 public:
  SessionHost(MetalEngine* engine,
              PipeState* shared_state,
              std::string* shared_raw_path,
              std::mutex* shared_mutex,
              std::function<void()> on_state_updated = nullptr);
  ~SessionHost();

  bool start(const std::string& session_name, std::string& err);
  void stop();
  void run_blocking();
  bool is_running() const;
  SessionState state() const;
  std::string socket_path() const;

 private:
  struct Listener {
    int listen_fd = -1;
    int wake_read_fd = -1;
    int lock_fd = -1;
    bool owns_socket = false;
    std::string sock_path;
  };
  void worker_loop(Listener listener);
  std::string handle_request(const std::string& line, bool& out_should_shutdown);

  MetalEngine* engine_ = nullptr;
  PipeState* state_ = nullptr;
  std::string* raw_path_ = nullptr;
  std::mutex* mu_ = nullptr;
  std::function<void()> on_updated_;

  std::string sock_path_;
  int wake_write_fd_ = -1;
  std::atomic<SessionState> phase_{SessionState::Stopped};
  mutable std::mutex lifecycle_mu_;
  std::thread thread_;
};

}  // namespace bt
