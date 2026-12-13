#pragma once

#include "core/types.h"
#include <atomic>
#include <functional>
#include <mutex>
#include <string>
#include <thread>

namespace bt {

class MetalEngine;

// Computes canonical per-user Unix domain socket path:
//   /tmp/blazingtable_<uid>_<sanitized_session>.sock
std::string daemon_socket_path(const std::string& session_name);

// Sends a single JSON-RPC line to the named warm session and reads one JSON response line.
// If auto_spawn is true and the session is not running, re-executes this binary as
// `blazingtable agent --serve --session <name>` transparently.
bool daemon_request(const std::string& session_name,
                    const std::string& request_json_line,
                    std::string& response_json_line,
                    std::string& err,
                    bool auto_spawn = true);

// Persistent Unix-socket Metal 4 server.
// Runs either standalone (`blazingtable agent --serve`) OR embedded inside `Blazingtable.app`
// sharing the live MetalEngine + PipeState for 120 Hz CLI <-> Desktop co-editing.
class DaemonServer {
 public:
  DaemonServer(MetalEngine* engine,
               PipeState* shared_state,
               std::string* shared_raw_path,
               std::mutex* shared_mutex,
               std::function<void()> on_state_updated = nullptr);
  ~DaemonServer();

  bool start(const std::string& session_name, std::string& err);
  void stop();
  void run_blocking();  // For the standalone warm-session server
  bool is_running() const { return running_.load(); }
  std::string socket_path() const { return sock_path_; }

 private:
  void accept_loop();
  std::string handle_request(const std::string& line, bool& out_should_shutdown);

  MetalEngine* engine_ = nullptr;
  PipeState* state_ = nullptr;
  std::string* raw_path_ = nullptr;
  std::mutex* mu_ = nullptr;
  std::function<void()> on_updated_;

  std::string sock_path_;
  int listen_fd_ = -1;
  std::atomic<bool> running_{false};
  std::thread thread_;
};

}  // namespace bt
