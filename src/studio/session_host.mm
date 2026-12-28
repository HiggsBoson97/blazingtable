#import "studio/session_host.h"

#import "core/btgrade_codec.h"
#import "core/module_catalog.h"
#import "core/scene_intel.h"
#import "core/time_util.h"
#import "core/version.h"
#import "metal/metal_engine.h"
#import "silicon/ai_residency.h"
#import "silicon/decisional_engine.h"
#import "silicon/media_export.h"

#import <Foundation/Foundation.h>
#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <exception>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <mach-o/dyld.h>
#include <poll.h>
#include <sstream>
#include <sys/file.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <sys/wait.h>
#include <unistd.h>

namespace fs = std::filesystem;

namespace bt {

namespace {

/// Bytes a single NDJSON frame (request or response) may carry before the link
/// rejects it with a structured error instead of buffering unbounded memory.
constexpr size_t kMaxFrameBytes = 16 * 1024 * 1024;
constexpr int kRequestReadTimeoutMs = 15000;
constexpr int kResponseReadTimeoutMs = 60000;
constexpr int kSpawnWaitPolls = 400;
constexpr useconds_t kSpawnWaitStepUs = 10000;

enum class LineStatus { Ok, TooLarge, Closed };

std::string sanitize_session(const std::string& s) {
  std::string out;
  for (char c : s) {
    if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
        (c >= '0' && c <= '9') || c == '_' || c == '-') {
      out.push_back(c);
    }
  }
  if (out.empty()) out = "default";
  if (out.size() > 32) out.resize(32);
  return out;
}

bool write_all(int fd, const char* data, size_t len) {
  size_t off = 0;
  while (off < len) {
    ssize_t n = ::send(fd, data + off, len - off, 0);
    if (n <= 0) {
      if (errno == EINTR) continue;
      return false;
    }
    off += size_t(n);
  }
  return true;
}

/// Reads one NDJSON line. With `partial_is_ok` a peer that closes or stalls
/// mid-frame still hands back the bytes it sent, so the listener can answer with
/// a structured parse error instead of dropping the connection silently.
LineStatus read_line(int fd, std::string& out, int timeout_ms, bool partial_is_ok) {
  out.clear();
  char buf[4096];
  while (true) {
    struct pollfd pfd { fd, POLLIN, 0 };
    const int pr = ::poll(&pfd, 1, timeout_ms);
    if (pr <= 0) {
      if (pr < 0 && errno == EINTR) continue;
      return (partial_is_ok && !out.empty()) ? LineStatus::Ok : LineStatus::Closed;
    }
    const ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
    if (n < 0) {
      if (errno == EINTR) continue;
      return (partial_is_ok && !out.empty()) ? LineStatus::Ok : LineStatus::Closed;
    }
    if (n == 0) {
      return (partial_is_ok && !out.empty()) ? LineStatus::Ok : LineStatus::Closed;
    }
    for (ssize_t i = 0; i < n; ++i) {
      if (buf[i] == '\n') return LineStatus::Ok;
      out.push_back(buf[i]);
    }
    if (out.size() > kMaxFrameBytes) return LineStatus::TooLarge;
  }
}

int connect_unix(const std::string& path) {
  int fd = ::socket(AF_UNIX, SOCK_STREAM, 0);
  if (fd < 0) return -1;
  int one = 1;
  ::setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof(one));
  struct sockaddr_un addr {};
  addr.sun_family = AF_UNIX;
  if (path.size() >= sizeof(addr.sun_path)) {
    ::close(fd);
    return -1;
  }
  std::strncpy(addr.sun_path, path.c_str(), sizeof(addr.sun_path) - 1);
  if (::connect(fd, reinterpret_cast<struct sockaddr*>(&addr), sizeof(addr)) != 0) {
    ::close(fd);
    return -1;
  }
  return fd;
}

/// WHY: a warm session is this binary re-executed as
/// `blazingtable render --serve-session` — there is no second executable
/// (`blazingtabled`) to install, ship or keep in sync.
std::string locate_runtime_binary() {
  uint32_t sz = 0;
  _NSGetExecutablePath(nullptr, &sz);
  std::string exe(sz, '\0');
  if (_NSGetExecutablePath(exe.data(), &sz) == 0 && !exe.empty()) return exe;
  return "blazingtable";
}

/// Typed field readers for the NDJSON request payload.
std::string ns_str(NSDictionary* d, NSString* k, const std::string& def = "") {
  id v = d[k];
  if ([v isKindOfClass:[NSString class]]) return std::string([(NSString*)v UTF8String]);
  return def;
}
int32_t ns_int(NSDictionary* d, NSString* k, int32_t def = 0) {
  id v = d[k];
  if ([v isKindOfClass:[NSNumber class]]) return [(NSNumber*)v intValue];
  return def;
}
float ns_float(NSDictionary* d, NSString* k, float def = 0.0f) {
  id v = d[k];
  if ([v isKindOfClass:[NSNumber class]]) return [(NSNumber*)v floatValue];
  return def;
}
bool ns_bool(NSDictionary* d, NSString* k, bool def = false) {
  id v = d[k];
  if ([v isKindOfClass:[NSNumber class]]) return [(NSNumber*)v boolValue];
  return def;
}

}  // namespace

std::string session_socket_path(const std::string& session_name) {
  return "/tmp/blazingtable_" + std::to_string(unsigned(getuid())) + "_" +
         sanitize_session(session_name) + ".sock";
}

bool session_request(const std::string& session_name,
                     const std::string& request_json_line,
                     std::string& response_json_line,
                     std::string& err,
                     bool auto_spawn) {
  const std::string spath = session_socket_path(session_name);
  int fd = connect_unix(spath);
  if (fd < 0 && auto_spawn) {
    const std::string dbin = locate_runtime_binary();
    const pid_t pid = ::fork();
    if (pid == 0) {
      ::setsid();
      const int devnull = ::open("/dev/null", O_RDWR);
      if (devnull >= 0) {
        ::dup2(devnull, STDIN_FILENO);
        ::dup2(devnull, STDOUT_FILENO);
        ::dup2(devnull, STDERR_FILENO);
        if (devnull > 2) ::close(devnull);
      }
      ::execlp(dbin.c_str(), dbin.c_str(), "render", "--serve-session",
               session_name.c_str(), nullptr);
      _exit(127);
    }
    // SAFETY: reap the spawned listener when it dies before binding, so the
    // SAFETY: caller reports the real failure instead of a silent 4 s wait.
    int child_status = 0;
    bool child_exited = false;
    for (int i = 0; i < kSpawnWaitPolls; ++i) {
      usleep(kSpawnWaitStepUs);
      fd = connect_unix(spath);
      if (fd >= 0) break;
      if (pid > 0 && ::waitpid(pid, &child_status, WNOHANG) == pid) {
        child_exited = true;
        break;
      }
    }
    if (fd < 0) {
      err = child_exited
                ? "Warm session '" + session_name + "' exited before binding " + spath
                : "Failed to connect to warm session '" + session_name + "' (" + spath + ")";
      return false;
    }
  }
  if (fd < 0) {
    err = "Failed to connect to warm session '" + session_name + "' (" + spath + ")";
    return false;
  }

  std::string payload = request_json_line;
  while (!payload.empty() && (payload.back() == '\n' || payload.back() == '\r')) payload.pop_back();
  payload.push_back('\n');

  if (!write_all(fd, payload.data(), payload.size())) {
    ::close(fd);
    err = "Failed to write request to the warm session";
    return false;
  }
  const LineStatus ls = read_line(fd, response_json_line, kResponseReadTimeoutMs, false);
  ::close(fd);
  if (ls == LineStatus::TooLarge) {
    err = "Response from the warm session exceeds the 16 MiB frame limit";
    return false;
  }
  if (ls != LineStatus::Ok) {
    err = "Timeout or EOF reading response from the warm session";
    return false;
  }
  return true;
}

SessionHost::SessionHost(MetalEngine* engine,
                         PipeState* shared_state,
                         std::string* shared_raw_path,
                         std::mutex* shared_mutex,
                         std::function<void()> on_state_updated)
    : engine_(engine),
      state_(shared_state),
      raw_path_(shared_raw_path),
      mu_(shared_mutex),
      on_updated_(std::move(on_state_updated)) {}

SessionHost::~SessionHost() { stop(); }

bool SessionHost::start(const std::string& session_name, std::string& err) {
  std::lock_guard<std::mutex> lk(lifecycle_mu_);
  if (phase_.load() == SessionState::Running) return true;
  if (phase_.load() != SessionState::Stopped) {
    err = "Session host is already starting or stopping";
    return false;
  }
  phase_.store(SessionState::Starting);
  sock_path_ = session_socket_path(session_name);

  Listener listener;
  listener.sock_path = sock_path_;

  auto fail = [&](const std::string& msg) {
    if (listener.listen_fd >= 0) {
      ::close(listener.listen_fd);
      listener.listen_fd = -1;
    }
    // SAFETY: only the flock owner ever unlinks the socket, and only inside this
    // SAFETY: failure path, so a live listener's socket can never be disturbed.
    if (listener.owns_socket && !listener.sock_path.empty()) {
      ::unlink(listener.sock_path.c_str());
    }
    if (listener.lock_fd >= 0) {
      ::close(listener.lock_fd);
      listener.lock_fd = -1;
    }
    phase_.store(SessionState::Stopped);
    err = msg;
    return false;
  };

  const std::string lock_path = sock_path_ + ".lock";
  listener.lock_fd = ::open(lock_path.c_str(), O_RDWR | O_CREAT | O_CLOEXEC, 0600);
  if (listener.lock_fd < 0) {
    const int e = errno;
    listener.lock_fd = -1;
    phase_.store(SessionState::Stopped);
    err = "open(" + lock_path + ") failed: " + std::strerror(e);
    return false;
  }
  // SAFETY: exactly one flock-protected host per session name; a live host keeps
  // SAFETY: its lock, so a second host fails loudly instead of stealing the socket.
  if (::flock(listener.lock_fd, LOCK_EX | LOCK_NB) != 0) {
    const int e = errno;
    ::close(listener.lock_fd);
    listener.lock_fd = -1;
    phase_.store(SessionState::Stopped);
    err = (e == EWOULDBLOCK || e == EAGAIN)
              ? "Session '" + session_name + "' is already served on " + sock_path_
              : "flock(" + lock_path + ") failed: " + std::strerror(e);
    return false;
  }

  struct stat st {};
  if (::stat(sock_path_.c_str(), &st) == 0) {
    // SAFETY: a socket that still accepts a connection belongs to a live listener
    // SAFETY: (possibly a pre-lock binary); refuse to unlink it and fail loudly.
    const int probe = connect_unix(sock_path_);
    if (probe >= 0) {
      ::close(probe);
      return fail("A live listener is already serving " + sock_path_);
    }
    if (::unlink(sock_path_.c_str()) != 0 && errno != ENOENT) {
      return fail("unlink(" + sock_path_ + ") failed: " + std::strerror(errno));
    }
  }

  listener.listen_fd = ::socket(AF_UNIX, SOCK_STREAM, 0);
  if (listener.listen_fd < 0) return fail("socket(AF_UNIX) failed");
  struct sockaddr_un addr {};
  addr.sun_family = AF_UNIX;
  if (sock_path_.size() >= sizeof(addr.sun_path)) {
    return fail("Session socket path is too long: " + sock_path_);
  }
  std::strncpy(addr.sun_path, sock_path_.c_str(), sizeof(addr.sun_path) - 1);
  if (::bind(listener.listen_fd, reinterpret_cast<struct sockaddr*>(&addr), sizeof(addr)) != 0) {
    return fail("bind(" + sock_path_ + ") failed: " + std::strerror(errno));
  }
  listener.owns_socket = true;
  if (::chmod(sock_path_.c_str(), 0600) != 0) {
    return fail("chmod(" + sock_path_ + ") failed: " + std::strerror(errno));
  }
  if (::listen(listener.listen_fd, 32) != 0) {
    return fail(std::string("listen failed: ") + std::strerror(errno));
  }

  int wake[2] = {-1, -1};
  if (::pipe(wake) != 0) return fail(std::string("pipe failed: ") + std::strerror(errno));
  ::fcntl(wake[0], F_SETFD, FD_CLOEXEC);
  ::fcntl(wake[1], F_SETFD, FD_CLOEXEC);
  ::fcntl(wake[1], F_SETFL, O_NONBLOCK);
  listener.wake_read_fd = wake[0];
  wake_write_fd_ = wake[1];

  phase_.store(SessionState::Running);
  try {
    thread_ = std::thread([this, listener]() mutable { worker_loop(listener); });
  } catch (const std::exception& e) {
    wake_write_fd_ = -1;
    ::close(wake[1]);
    ::close(wake[0]);
    listener.wake_read_fd = -1;
    return fail(std::string("failed to start session worker: ") + e.what());
  }
  return true;
}

void SessionHost::run_blocking() {
  std::lock_guard<std::mutex> lk(lifecycle_mu_);
  if (thread_.joinable() && std::this_thread::get_id() != thread_.get_id()) {
    thread_.join();
  }
}

void SessionHost::stop() {
  std::lock_guard<std::mutex> lk(lifecycle_mu_);
  const SessionState cur = phase_.load();
  if (cur == SessionState::Running || cur == SessionState::Starting) {
    phase_.store(SessionState::Stopping);
  }
  // SAFETY: wake the worker through the self-pipe; the listener fd is owned by the
  // SAFETY: worker thread and is never closed or reset from this side.
  if (wake_write_fd_ >= 0) {
    const char b = 1;
    const ssize_t n = ::write(wake_write_fd_, &b, 1);
    (void)n;
  }
  // SAFETY: the worker is joined unconditionally — a remote shutdown may already
  // SAFETY: have ended its loop, and a joinable std::thread left unjoined would
  // SAFETY: call std::terminate from its destructor.
  if (thread_.joinable()) {
    if (std::this_thread::get_id() == thread_.get_id()) {
      // impossible/ stop() is never invoked by the worker thread; detaching is the
      // impossible/ only non-self-joining fallback if that ever changes.
      thread_.detach();
    } else {
      thread_.join();
    }
  }
  if (wake_write_fd_ >= 0) {
    ::close(wake_write_fd_);
    wake_write_fd_ = -1;
  }
  // SAFETY: the helper owned by this session is stopped and reaped only after the worker
    // SAFETY: thread joined, so no in-flight request can reach a destroyed helper.
  if (decisional_owned_.exchange(false)) {
    DecisionalEngine::shared().stop();
  }
  if (session_scrub_owned_.exchange(false)) {
    DecisionalEngine::set_interactive_scrubbing(false);
  }
  phase_.store(SessionState::Stopped);
}

bool SessionHost::is_running() const {
  return phase_.load() == SessionState::Running;
}

SessionState SessionHost::state() const {
  return phase_.load();
}

std::string SessionHost::socket_path() const {
  std::lock_guard<std::mutex> lk(lifecycle_mu_);
  return sock_path_;
}

void SessionHost::set_decisional_config(const SessionDecisionalConfig& cfg) {
  std::lock_guard<std::mutex> lk(decisional_mu_);
  decisional_cfg_ = cfg;
}

bool SessionHost::warm_decisional(std::string& err) {
  SessionDecisionalConfig sc;
  {
    std::lock_guard<std::mutex> lk(decisional_mu_);
    sc = decisional_cfg_;
  }
  if (!sc.enabled) {
    err = "decisional warm residency is disabled for this session";
    return false;
  }
  DecisionalEngine& engine = DecisionalEngine::shared();
  if (engine.running() && engine.resident()) return true;
  // WHY: an evicted helper still runs but holds no MX weights; restarting it is the only
  // WHY: helper-protocol path that reloads the bundle, so an explicit warm restores residency.
  if (engine.running()) engine.stop();
  DecisionalEngine::Config cfg = DecisionalEngine::config_from_env();
  if (!sc.model_dir.empty()) cfg.model_dir = sc.model_dir;
  if (!sc.helper_python.empty()) cfg.helper_python = sc.helper_python;
  if (!sc.helper_script.empty()) cfg.helper_script = sc.helper_script;
  if (sc.bits == 4 || sc.bits == 8) cfg.bits = sc.bits;
  if (sc.idle_evict_sec >= 0) cfg.idle_evict_sec = sc.idle_evict_sec;
  std::string start_err;
  if (!engine.start(cfg, start_err)) {
    err = start_err.empty() ? std::string("[MODEL_NOT_INSTALLED] hs-decide-1-flash runtime unavailable")
                            : start_err;
    if (err.find("[MODEL_NOT_INSTALLED]") == std::string::npos) {
      err = "[MODEL_NOT_INSTALLED] " + err;
    }
    return false;
  }
  decisional_owned_.store(true);
  return true;
}

bool SessionHost::evict_decisional(std::string& err) {
  return DecisionalEngine::shared().evict(&err);
}

std::string SessionHost::decisional_status_json() const {
  return DecisionalEngine::shared().status_light_json();
}

void SessionHost::set_interactive_scrubbing(bool active) {
  DecisionalEngine::set_interactive_scrubbing(active);
  if (active) session_scrub_owned_.store(true);
}

std::string SessionHost::handle_request(const std::string& line, bool& out_should_shutdown) {
  @autoreleasepool {
    const double t0 = now_ms();
    NSData* data = [NSData dataWithBytes:line.data() length:line.size()];
    NSError* jerr = nil;
    id parsed = [NSJSONSerialization JSONObjectWithData:data options:0 error:&jerr];
    if (![parsed isKindOfClass:[NSDictionary class]]) {
      return "{\"ok\":false,\"code\":\"BAD_JSON\",\"error\":\"Invalid JSON-RPC request\"}";
    }
    NSDictionary* req = (NSDictionary*)parsed;
    const std::string cmd = ns_str(req, @"cmd");

    /// P22-A — warm decisional residency commands run before the render mutex so a cold
    /// helper start never pins `mu_` while it loads weights.
    if (cmd == "decisional_status") {
      const std::string light = decisional_status_json();
      return "{\"ok\":true," + light.substr(1, light.size() - 2) +
             ",\"detail\":" + DecisionalEngine::shared().status_json() + "}";
    }
    if (cmd == "decisional_warm") {
      std::string derr;
      if (!warm_decisional(derr)) {
        const std::string code = derr.find("[MODEL_NOT_INSTALLED]") != std::string::npos
                                     ? "MODEL_NOT_INSTALLED"
                                     : "DECISION_WARM_FAILED";
        const std::string light = decisional_status_json();
        return "{\"ok\":false,\"code\":\"" + code + "\",\"error\":\"" + json_escape(derr) +
               "\"," + light.substr(1, light.size() - 2) + "}";
      }
      const std::string light = decisional_status_json();
      return "{\"ok\":true," + light.substr(1, light.size() - 2) +
             ",\"detail\":" + DecisionalEngine::shared().status_json() + "}";
    }
    if (cmd == "decisional_evict") {
      std::string derr;
      if (!evict_decisional(derr)) {
        const std::string light = decisional_status_json();
        return "{\"ok\":false,\"code\":\"DECISION_EVICT_FAILED\",\"error\":\"" +
               json_escape(derr) + "\"," + light.substr(1, light.size() - 2) + "}";
      }
      const std::string light = decisional_status_json();
      return "{\"ok\":true," + light.substr(1, light.size() - 2) +
             ",\"detail\":" + DecisionalEngine::shared().status_json() + "}";
    }
    if (cmd == "decisional_scrub") {
      id active_v = req[@"active"];
      if (![active_v isKindOfClass:[NSNumber class]]) {
        return "{\"ok\":false,\"code\":\"BAD_REQUEST\","
               "\"error\":\"decisional_scrub needs a boolean 'active'\"}";
      }
      set_interactive_scrubbing([(NSNumber*)active_v boolValue]);
      const std::string light = decisional_status_json();
      return "{\"ok\":true," + light.substr(1, light.size() - 2) +
             ",\"detail\":" + DecisionalEngine::shared().status_json() + "}";
    }

    std::unique_lock<std::mutex> lk(*mu_);

    if (cmd == "ping") {
      std::ostringstream os;
      os << "{\"ok\":true,\"version\":\"" << BLAZINGTABLE_VERSION
         << "\",\"pid\":" << int(getpid())
         << ",\"raw_loaded\":" << (engine_->has_raw() ? "true" : "false")
         << ",\"raw_path\":\"" << json_escape(*raw_path_) << "\"}";
      return os.str();
    }

    if (cmd == "shutdown") {
      out_should_shutdown = true;
      return "{\"ok\":true,\"shutdown\":true}";
    }

    if (cmd == "get_state") {
      std::string st_json = serialize_pipestate_to_json(*state_);
      // WHY: strip newlines so the state stays one NDJSON frame
      for (char& c : st_json) if (c == '\n' || c == '\r') c = ' ';
      std::ostringstream os;
      os << "{\"ok\":true,\"raw_path\":\"" << json_escape(*raw_path_)
         << "\",\"state\":" << st_json << "}";
      return os.str();
    }

    if (cmd == "apply_patch") {
      const std::string input = ns_str(req, @"input");
      if (!input.empty() && input != *raw_path_) {
        std::string err;
        if (!engine_->load_raw(input, err)) {
          return "{\"ok\":false,\"code\":\"RAW_LOAD_FAILED\",\"error\":\"" + json_escape(err) + "\"}";
        }
        *raw_path_ = input;
      }
      const std::string edit_json_text = ns_str(req, @"edit_json_text");
      if (!edit_json_text.empty()) {
        PipeState next;
        std::string err;
        if (!lower_edit_spec(edit_json_text,
                             engine_->has_raw() ? &engine_->raw_info() : nullptr,
                             next, err)) {
          return "{\"ok\":false,\"code\":\"EDIT_JSON_FAILED\",\"error\":\"" + json_escape(err) + "\"}";
        }
        *state_ = std::move(next);
      }
      // SAFETY: the state-update callback runs with eng->mu released so a
      // SAFETY: callback that reads engine state cannot deadlock this request.
      if (on_updated_) {
        lk.unlock();
        on_updated_();
      }
      const double wall_ms = now_ms() - t0;
      std::ostringstream os;
      os << "{\"ok\":true,\"version\":\"" << BLAZINGTABLE_VERSION
         << "\",\"live_pushed\":true,\"timing_ms\":{\"total\":" << wall_ms << "}}";
      return os.str();
    }

    if (cmd == "render") {
      const std::string input = ns_str(req, @"input");
      const std::string output = ns_str(req, @"output");
      const std::string edit_json_text = ns_str(req, @"edit_json_text");
      const std::string grade_path = ns_str(req, @"grade_path");
      const uint32_t vp_w = uint32_t(std::max(0, ns_int(req, @"width", 0)));
      const uint32_t vp_h = uint32_t(std::max(0, ns_int(req, @"height", 0)));
      const int quality = std::clamp(ns_int(req, @"quality", 95), 1, 100);
      const bool pack_16bit = ns_bool(req, @"pack_16bit", false);
      const bool no_disk_write = ns_bool(req, @"no_disk_write", false);
      const bool live_sync = ns_bool(req, @"live_sync", false);
      const bool use_session_state = ns_bool(req, @"use_session_state", false);

      double t_load = 0.0;
      bool raw_cache_hit = false;
      if (!input.empty()) {
        if (input == *raw_path_ && engine_->has_raw()) {
          raw_cache_hit = true;
        } else {
          const double tl0 = now_ms();
          std::string err;
          if (!engine_->load_raw(input, err)) {
            return "{\"ok\":false,\"code\":\"RAW_LOAD_FAILED\",\"error\":\"" + json_escape(err) + "\"}";
          }
          *raw_path_ = input;
          t_load = now_ms() - tl0;
        }
      }
      if (!engine_->has_raw()) {
        return "{\"ok\":false,\"code\":\"NO_RAW\",\"error\":\"No RAW image loaded in session\"}";
      }

      PipeState st;
      if (!edit_json_text.empty()) {
        std::string err;
        if (!lower_edit_spec(edit_json_text, &engine_->raw_info(), st, err)) {
          return "{\"ok\":false,\"code\":\"EDIT_JSON_FAILED\",\"error\":\"" + json_escape(err) + "\"}";
        }
      } else if (!grade_path.empty()) {
        std::string err;
        BtGradeMeta gmeta;
        if (!load_btgrade_file(grade_path, &engine_->raw_info(), st, gmeta, err)) {
          return "{\"ok\":false,\"code\":\"GRADE_PARSE_FAILED\",\"error\":\"" + json_escape(err) + "\"}";
        }
      } else if (use_session_state) {
        st = *state_;
      } else {
        st = PipeState{};
      }

      // WHY: render requests are self-contained; per-request flags never leak
      // WHY: into the next photo or request.
      st.upscale = ns_bool(req, @"upscale", false);
      st.enable_fusion = !ns_bool(req, @"no_fusion", false);

      const std::string match_refs_text = ns_str(req, @"match_refs");
      if (!match_refs_text.empty()) {
        std::vector<std::string> refs;
        std::stringstream rss(match_refs_text);
        std::string line_item;
        while (std::getline(rss, line_item)) if (!line_item.empty()) refs.push_back(line_item);
        if (!refs.empty()) {
          MatchLookOptions ml_opts;
          ml_opts.impact = ns_float(req, @"look_impact", 1.0f);
          ml_opts.force_match = ns_bool(req, @"force_match", false);
          std::string mg = ns_str(req, @"match_groups");
          std::transform(mg.begin(), mg.end(), mg.begin(), ::tolower);
          ml_opts.group_normalize = (mg.find("normalize") != std::string::npos || mg == "all");
          ml_opts.group_tone = (mg.find("tone") != std::string::npos || mg == "all");
          ml_opts.group_color = (mg.find("color") != std::string::npos || mg == "all");
          MatchLookReport ml_rep;
          if (!solve_match_look(refs, input, ml_opts, st, ml_rep, engine_)) {
            return "{\"ok\":false,\"code\":\"MATCH_LOOK_FAILED\",\"error\":\"" + json_escape(ml_rep.error) + "\"}";
          }
        }
      } else if (ns_bool(req, @"auto_grade", false)) {
        MatchLookReport ml_rep;
        if (!solve_auto_grade(input, ns_float(req, @"look_impact", 1.0f), st, ml_rep)) {
          return "{\"ok\":false,\"code\":\"AUTO_GRADE_FAILED\",\"error\":\"" + json_escape(ml_rep.error) + "\"}";
        }
      }
      if (ns_bool(req, @"display_p3", false)) {
        st.colorout.color_space = OutputColorSpace::DisplayP3;
        st.colorout.display_p3 = true;
      }
      const std::string icc_type = ns_str(req, @"icc_type");
      if (!icc_type.empty()) {
        std::string up = icc_type;
        std::transform(up.begin(), up.end(), up.begin(), ::toupper);
        if (up == "DISPLAYP3" || up == "DISPLAY_P3" || up == "P3") {
          st.colorout.color_space = OutputColorSpace::DisplayP3; st.colorout.display_p3 = true;
        } else if (up == "ADOBERGB" || up == "ADOBE_RGB") {
          st.colorout.color_space = OutputColorSpace::AdobeRGB; st.colorout.display_p3 = false;
        } else if (up == "REC2020" || up == "LIN_REC2020") {
          st.colorout.color_space = OutputColorSpace::Rec2020; st.colorout.display_p3 = false;
        } else if (up == "SRGB") {
          st.colorout.color_space = OutputColorSpace::SRGB; st.colorout.display_p3 = false;
        }
      }
      const std::string icc_file = ns_str(req, @"icc_file");
      if (!icc_file.empty()) st.colorout.icc_file = icc_file;
      const std::string icc_intent = ns_str(req, @"icc_intent");
      if (!icc_intent.empty()) {
        std::string il = icc_intent;
        std::transform(il.begin(), il.end(), il.begin(), ::tolower);
        if (il == "relative" || il == "relative_colorimetric") st.colorout.intent = 1;
        else if (il == "saturation") st.colorout.intent = 2;
        else if (il == "absolute" || il == "absolute_colorimetric") st.colorout.intent = 3;
        else st.colorout.intent = 0;
      }
      if (ns_bool(req, @"hdr_gainmap", false)) {
        st.colorout.hdr_gainmap = true;
        st.colorout.hdr_headroom_ev = ns_float(req, @"hdr_headroom", 2.0f);
      }
      if (ns_bool(req, @"hdr_pq", false)) {
        st.colorout.hdr_pq = true;
        st.colorout.hdr_headroom_ev = ns_float(req, @"hdr_headroom", 2.0f);
      }
      if (ns_bool(req, @"auto_lens", false)) st.lens.auto_lens = true;
      if (ns_bool(req, @"export_masks", false)) {
        st.export_masks = true;
        fs::path op(output);
        st.export_masks_prefix = (op.parent_path() / op.stem()).string();
      }
      if (ns_bool(req, @"ai_raw_denoise", false)) {
        st.ane.enabled = true; st.ane.raw_denoise.enabled = true;
        st.ane.raw_denoise.strength = ns_float(req, @"ai_raw_denoise_strength", 0.30f);
        st.ane.raw_denoise.blend = ns_float(req, @"ai_raw_denoise_blend", 0.70f);
      }
      if (ns_bool(req, @"ai_rgb_denoise", false)) {
        st.ane.enabled = true; st.ane.rgb_denoise.enabled = true;
        st.ane.rgb_denoise.strength = ns_float(req, @"ai_rgb_denoise_strength", 0.65f);
        st.ane.rgb_denoise.detail_recovery = ns_float(req, @"ai_detail", 0.35f);
        st.ane.rgb_denoise.chroma_strength = ns_float(req, @"ai_chroma", 0.85f);
      }
      const uint32_t ai_upscale = uint32_t(ns_int(req, @"ai_upscale", 0));
      if (ai_upscale == 2u || ai_upscale == 4u) {
        st.ane.enabled = true; st.ane.upscale.enabled = true; st.ane.upscale.scale = ai_upscale;
        st.ane.upscale.sharpness = ns_float(req, @"ai_upscale_sharpness", 0.0f);
      }
      const std::string ai_mask_arg = ns_str(req, @"ai_mask_arg");
      const std::string ai_mask_out = ns_str(req, @"ai_mask_out");
      const std::string ai_mask_overlay = ns_str(req, @"ai_mask_overlay");
      if (!ai_mask_arg.empty() || !ai_mask_out.empty() || !ai_mask_overlay.empty()) {
        st.ane.enabled = true; st.ane.mask.enabled = true;
        st.ane.mask.export_png_path = ai_mask_out;
        st.ane.mask.export_overlay_path = ai_mask_overlay;
        st.ane.mask.export_match_output_size = (vp_w > 0 || vp_h > 0);
        if (!ai_mask_arg.empty()) {
          AiMaskSpec parsed{};
          std::string ai_code, ai_err;
          if (!parse_cli_ai_mask_arg(ai_mask_arg, parsed, ai_code, ai_err)) {
            return "{\"ok\":false,\"code\":\"" + json_escape(ai_code) + "\",\"error\":\"" +
                   json_escape("[" + ai_code + "] " + ai_err) + "\"}";
          }
          st.ane.mask.mode = parsed.mode;
          st.ane.mask.prompt = parsed.prompt;
          st.ane.mask.points = parsed.points;
          st.ane.mask.has_box = parsed.has_box;
          for (int i = 0; i < 4; ++i) st.ane.mask.box[i] = parsed.box[i];
        } else {
          st.ane.mask.mode = "subject";
        }
      }

      if (live_sync) {
        *state_ = st;
      }

      // WHY: geometry and packing are derived exactly like the cold CLI path
      // WHY: (src/cli/render_cli.mm). The requested viewport is handed straight
      // WHY: to the engine, which applies rawprepare crop + EXIF flip and only
      // WHY: clamps the scale to 1:1 when `state.upscale` is false. Re-deriving
      // WHY: an aspect-preserving bounding box here unconditionally clamped the
      // WHY: scale to <= 1.0, so a requested 1280x960 upscale of a 640x480 frame
      // WHY: came out 640x480 and diverged from cold CLI output.
      const std::string fmt_probe_path = output.empty() ? std::string("out.png") : output;
      const ExportFormat fmt = detect_export_format(fmt_probe_path, pack_16bit ? 16 : 8);
      // WHY: HDR-PQ HEIC reads its source pixels as native uint16 PQ samples, so
      // WHY: the pack stage must emit 16-bit even when the requested container is
      // WHY: HEIC and `pack_16bit` came from png/tiff bpp alone. Packing 8-bit
      // WHY: here fed byte-garbage into the PQ writer and the decoded HDR output
      // WHY: diverged from cold CLI output, which ORs in `state.colorout.hdr_pq`.
      const bool pack16 = st.colorout.hdr_pq || pack_16bit ||
                          fmt == ExportFormat::PNG16 || fmt == ExportFormat::TIFF16;

      PipeStats stats;
      std::string err;
      if (!engine_->process(st, vp_w, vp_h, pack16, stats, err)) {
        const char* code_str = (err.find("[MODEL_NOT_INSTALLED]") != std::string::npos)
            ? "MODEL_NOT_INSTALLED" : "GPU_FAILED";
        return std::string("{\"ok\":false,\"code\":\"") + code_str + "\",\"error\":\"" + json_escape(err) + "\"}";
      }

      const std::string cli_write_grade = ns_str(req, @"write_grade");
      if (!cli_write_grade.empty()) {
        BtGradeMeta gmeta = make_btgrade_meta(engine_->raw_info(), output, quality, pack16 ? 16 : 8);
        std::string werr;
        if (!write_btgrade_file(cli_write_grade, st, gmeta, werr)) {
          return "{\"ok\":false,\"code\":\"WRITE_GRADE_FAILED\",\"error\":\"" + json_escape(werr) + "\"}";
        }
      }

      double export_ms = 0.0;
      if (!no_disk_write && !output.empty()) {
        const OutputColorSpace effective_ocs =
            (st.colorout.display_p3 && st.colorout.color_space == OutputColorSpace::SRGB)
                ? OutputColorSpace::DisplayP3
                : st.colorout.color_space;
        bool export_ok = false;
        if (st.colorout.hdr_gainmap) {
          export_ok = export_hdr_gainmap_media_engine(
              output, fmt, static_cast<const uint8_t*>(engine_->output_pixels()),
              engine_->linear_hdr_pixels(), engine_->output_width(), engine_->output_height(),
              effective_ocs, st.colorout.hdr_headroom_ev, float(quality) / 100.0f,
              export_ms, err, engine_->hdr_gainmap_pixels());
        } else if (st.colorout.hdr_pq) {
          export_ok = export_hdr_pq10_media_engine(
              output, static_cast<const uint16_t*>(engine_->output_pixels()),
              engine_->output_width(), engine_->output_height(), float(quality) / 100.0f,
              export_ms, err);
        } else {
          bt::ExportMetadata meta;
          if (engine_->has_raw()) {
            const bt::RawImageInfo& ri = engine_->raw_info();
            meta.make = ri.make;
            meta.model = ri.model;
            meta.lens = ri.lens_name;
            meta.iso = ri.iso;
            meta.aperture = ri.aperture;
            meta.shutter = ri.shutter;
            meta.orientation = 1;
            meta.timestamp = ri.capture_datetime;
            meta.software = std::string("Blazingtable ") + BLAZINGTABLE_VERSION;
          }
          export_ok = export_image_media_engine(
              output, fmt, engine_->output_pixels(), engine_->output_width(), engine_->output_height(),
              effective_ocs, float(quality) / 100.0f, export_ms, err,
              st.colorout.icc_file, st.colorout.intent, &meta);
        }
        if (!export_ok) {
          return "{\"ok\":false,\"code\":\"EXPORT_FAILED\",\"error\":\"" + json_escape(err) + "\"}";
        }
      }

      // SAFETY: capture engine geometry before releasing eng->mu so the state
      // SAFETY: update callback runs lock-free and the reply stays coherent.
      const uint32_t final_out_w = engine_->output_width();
      const uint32_t final_out_h = engine_->output_height();
      const std::string final_raw_path = *raw_path_;
      if (on_updated_ && live_sync) {
        lk.unlock();
        on_updated_();
      }

      const double wall_ms = now_ms() - t0;
      std::ostringstream os;
      os << "{\"ok\":true,\"version\":\"" << BLAZINGTABLE_VERSION << "\""
         << ",\"session_warm\":true,\"raw_cache_hit\":" << (raw_cache_hit ? "true" : "false")
         << ",\"input\":\"" << json_escape(final_raw_path) << "\""
         << ",\"output\":\"" << json_escape(output) << "\""
         << ",\"fp32_pipeline\":true"
         << ",\"pack_16bit\":" << (pack16 ? "true" : "false")
         << ",\"geometry\":{\"out_width\":" << final_out_w
         << ",\"out_height\":" << final_out_h << "}"
         << ",\"audit\":{\"nan_count\":" << stats.nan_count
         << ",\"inf_count\":" << stats.inf_count << "}"
         << ",\"timing_ms\":{\"load\":" << t_load
         << ",\"gpu\":" << stats.gpu_ms
         << ",\"export\":" << export_ms
         << ",\"total\":" << wall_ms << "}"
         << ",\"dispatches\":" << stats.dispatch_count
         << ",\"fused_ops\":" << stats.fused_ops_count
         << ",\"mask_passes\":" << stats.mask_passes
           // WHY: the warm session shares the ONE process-wide Warm-AI residency
           // WHY: cache, so the caller sees model hits/loads/evictions per frame.
         << ",\"ai\":{\"mask_ms\":" << stats.ai_mask_ms
         << ",\"mask_image_encoder_ms\":" << stats.ai_mask_image_encoder_ms
         << ",\"mask_prompt_ms\":" << stats.ai_mask_prompt_ms
         << ",\"mask_birefnet_ms\":" << stats.ai_mask_birefnet_ms
         << ",\"mask_disk_cache_hit\":" << (stats.ai_mask_disk_cache_hit ? "true" : "false")
         << ",\"mask_birefnet_disk_cache_hit\":" << (stats.ai_mask_birefnet_disk_cache_hit ? "true" : "false")
         << ",\"mask_disk_load_ms\":" << stats.ai_mask_disk_load_ms
         << ",\"raw_denoise_ms\":" << stats.ai_raw_denoise_ms
         << ",\"rgb_denoise_ms\":" << stats.ai_rgb_denoise_ms
         << ",\"upscale_ms\":" << stats.ai_upscale_ms << "}"
         << ",\"ai_cache\":" << ai_cache_stats_json(true) << "}";
      return os.str();
    }

    return "{\"ok\":false,\"code\":\"UNKNOWN_CMD\",\"error\":\"Unknown daemon cmd: " + json_escape(cmd) + "\"}";
  }
}
void SessionHost::worker_loop(Listener listener) {
  // SAFETY: every descriptor in `listener` (listener, self-pipe read end and the
  // SAFETY: per-session lock) plus the socket file are owned by this thread only
  // SAFETY: from here on: they are closed and the socket unlinked here, never in stop().
  while (phase_.load() != SessionState::Stopping &&
         phase_.load() != SessionState::Stopped) {
    struct pollfd pfds[2] = {};
    pfds[0].fd = listener.wake_read_fd;
    pfds[0].events = POLLIN;
    pfds[1].fd = listener.listen_fd;
    pfds[1].events = POLLIN;
    const int pr = ::poll(pfds, 2, 250);
    if (pr < 0) {
      if (errno == EINTR) continue;
      break;
    }
    if (pr == 0) continue;
    // WHY: any readable/hangup event on the self-pipe is an orderly stop request.
    if (pfds[0].revents != 0) break;
    if ((pfds[1].revents & POLLIN) == 0) continue;
    const int cfd = ::accept(listener.listen_fd, nullptr, nullptr);
    if (cfd < 0) continue;
    int one = 1;
    // WHY: a client that vanishes mid-reply must fail the send, not raise SIGPIPE
    // WHY: in an embedded listener that never installs SIG_IGN for it.
    ::setsockopt(cfd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof(one));

    std::string req_line;
    const LineStatus ls = read_line(cfd, req_line, kRequestReadTimeoutMs, true);
    bool should_shutdown = false;
    std::string resp;
    if (ls == LineStatus::Ok) {
      resp = handle_request(req_line, should_shutdown);
    } else if (ls == LineStatus::TooLarge) {
      resp = "{\"ok\":false,\"code\":\"BAD_FRAME\","
             "\"error\":\"Request line exceeds the 16 MiB session frame limit\"}";
    }
    if (!resp.empty()) {
      resp.push_back('\n');
      write_all(cfd, resp.data(), resp.size());
    }
    ::close(cfd);
    if (should_shutdown) break;
  }

  phase_.store(SessionState::Stopping);
  if (listener.listen_fd >= 0) ::close(listener.listen_fd);
  if (listener.wake_read_fd >= 0) ::close(listener.wake_read_fd);
  // SAFETY: the socket file is unlinked here only, while this host still holds the
  // SAFETY: per-session flock, so no other host can own the path yet.
  if (listener.owns_socket && !listener.sock_path.empty()) {
    ::unlink(listener.sock_path.c_str());
  }
  if (listener.lock_fd >= 0) ::close(listener.lock_fd);
  phase_.store(SessionState::Stopped);
}

}  // namespace bt
