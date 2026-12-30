#pragma once

#include "core/types.h"

#include <atomic>
#include <functional>
#include <mutex>
#include <string>
#include <thread>

namespace bt {

#if defined(__APPLE__)
class MetalEngine;
#else
/// WHY: the headless Linux session host drives the portable compute-engine contract, so the
/// WHY: header names the backend-neutral type and never pulls a Metal header or ObjC++ in.
class ComputeEngine;
#endif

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

/// Warm decisional helper configuration owned by a live session. The helper stays
/// resident while the session runs; idle_evict_sec >= 0 overrides the engine default
/// (0 keeps the weights resident until an explicit evict RPC or stop()).
struct SessionDecisionalConfig {
  bool enabled = true;
  int idle_evict_sec = -1;
  int bits = 8;
  std::string model_dir;
  std::string helper_python;
  std::string helper_script;
};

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
#if defined(__APPLE__)
  SessionHost(MetalEngine* engine,
              PipeState* shared_state,
              std::string* shared_raw_path,
              std::mutex* shared_mutex,
              std::function<void()> on_state_updated = nullptr);
#else
  SessionHost(ComputeEngine* engine,
              PipeState* shared_state,
              std::string* shared_raw_path,
              std::mutex* shared_mutex,
              std::function<void()> on_state_updated = nullptr);
#endif
  ~SessionHost();

  bool start(const std::string& session_name, std::string& err);
  void stop();
  void run_blocking();
  bool is_running() const;
  SessionState state() const;
  std::string socket_path() const;

  /// Warm decisional residency (P22-A): keeps the single hs-decide-1-flash helper resident
  /// for the session lifetime and reaps it cleanly from stop().
  void set_decisional_config(const SessionDecisionalConfig& cfg);
  bool warm_decisional(std::string& err);
  bool evict_decisional(std::string& err);
  std::string decisional_status_json() const;
  void set_interactive_scrubbing(bool active);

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

#if defined(__APPLE__)
  MetalEngine* engine_ = nullptr;
#else
  ComputeEngine* engine_ = nullptr;
#endif
  PipeState* state_ = nullptr;
  std::string* raw_path_ = nullptr;
  std::mutex* mu_ = nullptr;
  std::function<void()> on_updated_;

  std::string sock_path_;
  int wake_write_fd_ = -1;
  std::atomic<SessionState> phase_{SessionState::Stopped};
  mutable std::mutex lifecycle_mu_;
  std::thread thread_;

  SessionDecisionalConfig decisional_cfg_;
  mutable std::mutex decisional_mu_;
  std::atomic<bool> decisional_owned_{false};
  std::atomic<bool> session_scrub_owned_{false};
};

}  // namespace bt
