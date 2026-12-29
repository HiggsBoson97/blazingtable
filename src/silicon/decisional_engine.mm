#include "silicon/decisional_engine.h"

#include "core/json.h"
#include "silicon/model_manager.h"

#include <fcntl.h>
#include <mach-o/dyld.h>
#include <signal.h>
#include <spawn.h>
#include <sys/wait.h>
#include <unistd.h>

#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <filesystem>
#include <thread>

extern char** environ;

namespace bt {

namespace {

namespace fs = std::filesystem;

int64_t now_ms() {
  return std::chrono::duration_cast<std::chrono::milliseconds>(
             std::chrono::steady_clock::now().time_since_epoch())
      .count();
}

std::string json_quote(const std::string& s) {
  std::string out;
  out.reserve(s.size() + 8);
  out.push_back('"');
  for (unsigned char c : s) {
    switch (c) {
      case '"': out += "\\\""; break;
      case '\\': out += "\\\\"; break;
      case '\b': out += "\\b"; break;
      case '\f': out += "\\f"; break;
      case '\n': out += "\\n"; break;
      case '\r': out += "\\r"; break;
      case '\t': out += "\\t"; break;
      default:
        if (c < 0x20) {
          char buf[8];
          std::snprintf(buf, sizeof(buf), "\\u%04x", unsigned(c));
          out += buf;
        } else {
          out.push_back(char(c));
        }
        break;
    }
  }
  out.push_back('"');
  return out;
}

std::string json_number(double value) {
  // SAFETY: JSON carries no nan/inf literals, so a non-finite caller value would emit text
  // SAFETY: every downstream JSON parser rejects; clamp it to zero instead.
  if (!std::isfinite(value)) return "0";
  char buf[64];
  std::snprintf(buf, sizeof(buf), "%.6g", value);
  return std::string(buf);
}

const char* kind_name(DecisionKind kind) {
  switch (kind) {
    case DecisionKind::Noul: return "noul";
    case DecisionKind::Score: return "score";
    case DecisionKind::Choice: return "choice";
  }
  return "noul";
}

/// WHY: option keys and descriptions are rendered into the prompt layout; control characters,
/// raw newlines, ':' in a key or the reserved marker word would corrupt or be refused there.
bool clean_field(const std::string& text, bool allow_colon) {
  for (unsigned char c : text) {
    if (c == '\n' || c == '\r' || c == '\t') return false;
    if (c < 0x20) return false;
    if (!allow_colon && c == ':') return false;
  }
  if (text.find("IMGMARKERZQ") != std::string::npos) return false;
  return true;
}

bool clean_key(const std::string& key) {
  if (key.empty()) return false;
  for (unsigned char c : key) {
    if (c <= 0x20) return false;
    if (c == ':') return false;
    if (c == '"' || c == '\\') return false;
  }
  if (key.find("IMGMARKERZQ") != std::string::npos) return false;
  return true;
}

std::string models_root_of(const std::string& models_dir) {
  return models_dir.empty() ? ModelManager::default_models_dir() : models_dir;
}

std::string find_decide_worker_script() {
  std::error_code ec;
  if (const char* env_p = std::getenv("BLAZINGTABLE_DECIDE_WORKER"); env_p && env_p[0]) {
    if (fs::is_regular_file(env_p, ec)) return fs::weakly_canonical(fs::path(env_p), ec).string();
  }
  std::vector<fs::path> candidates;
  uint32_t size = 0;
  _NSGetExecutablePath(nullptr, &size);
  if (size > 0) {
    std::string exe_buf(size, '\0');
    if (_NSGetExecutablePath(exe_buf.data(), &size) == 0) {
      const fs::path exe_dir = fs::weakly_canonical(fs::path(exe_buf.c_str()), ec).parent_path();
      if (!exe_dir.empty()) {
        candidates.push_back(exe_dir / "tools" / "decide_worker.py");
        candidates.push_back(exe_dir.parent_path() / "tools" / "decide_worker.py");
        candidates.push_back(exe_dir.parent_path().parent_path() / "tools" / "decide_worker.py");
        candidates.push_back(exe_dir.parent_path() / "share" / "blazingtable" / "decide_worker.py");
      }
    }
  }
  // WHY: the packaged app launches with cwd "/" and no tools/ beside its bundle, so the helper
  // WHY: must also resolve from the HOME install tree the models and mlx-venv already come from.
  if (const char* home = std::getenv("HOME"); home && home[0]) {
    candidates.push_back(fs::path(home) / ".local" / "share" / "blazingtable" / "decide_worker.py");
  }
  const fs::path cwd = fs::current_path(ec);
  if (!cwd.empty()) {
    candidates.push_back(cwd / "tools" / "decide_worker.py");
    candidates.push_back(cwd.parent_path() / "tools" / "decide_worker.py");
  }
  for (const auto& candidate : candidates) {
    if (fs::is_regular_file(candidate, ec)) return fs::weakly_canonical(candidate, ec).string();
  }
  return {};
}

std::atomic<bool>& scrub_flag() {
  static std::atomic<bool> flag{false};
  return flag;
}

std::mutex& scrub_mutex() {
  static std::mutex mutex;
  return mutex;
}

std::condition_variable& scrub_cv() {
  static std::condition_variable cv;
  return cv;
}

}  // namespace

void route_decision_answer(DecisionKind kind, const std::vector<double>& probabilities,
                           double confidence, const DecisionCalibration& calibration,
                           DecisionRoute& out) {
  out = DecisionRoute{};
  if (kind == DecisionKind::Noul) {
    const double probability_yes = probabilities.size() == 2 ? probabilities[1] : confidence;
    const bool unresolved =
        probability_yes >= calibration.noul_low && probability_yes <= calibration.noul_high;
    out.low = calibration.noul_low;
    out.high = calibration.noul_high;
    out.confidence = probability_yes;
    out.unresolved = unresolved;
    out.route = unresolved ? "review" : "accept";
    out.reason = unresolved ? "noul_review_band" : "noul_confident";
    return;
  }
  const double minimum = kind == DecisionKind::Score ? calibration.score_min_confidence
                                                     : calibration.choice_min_confidence;
  const bool review = confidence < minimum;
  out.min_confidence = minimum;
  out.confidence = confidence;
  out.unresolved = review;
  out.route = review ? "review" : "accept";
  out.reason = std::string(kind == DecisionKind::Score ? "score" : "choice") +
               (review ? "_below_min_confidence" : "_confident");
}

std::string DecisionLog::to_json() const {
  std::string out = "{\"model\":" + json_quote(model_id) +
                    ",\"checkpoint_commit\":" + json_quote(checkpoint_commit) +
                    ",\"route\":" + json_quote(route) +
                    ",\"input_tokens\":" + std::to_string(input_tokens) +
                    ",\"output_tokens\":" + std::to_string(output_tokens) +
                    ",\"image_tokens\":" + std::to_string(image_tokens) +
                    ",\"long_side\":" + std::to_string(long_side) +
                    ",\"latency_ms\":" + json_number(latency_ms) +
                    ",\"weights_mb\":" + json_number(weights_mb) +
                    ",\"peak_metal_mb\":" + json_number(peak_metal_mb) + ",\"answers\":[";
  for (size_t index = 0; index < answers.size(); ++index) {
    const DecisionAnswer& answer = answers[index];
    if (index) out += ",";
    out += "{\"id\":" + json_quote(answer.question_id) + ",\"kind\":" + json_quote(kind_name(answer.kind)) +
           ",\"route\":" + json_quote(answer.route.route) +
           ",\"reason\":" + json_quote(answer.route.reason) +
           ",\"unresolved\":" + (answer.route.unresolved ? "true" : "false") +
           ",\"confidence\":" + json_number(answer.confidence) +
           ",\"threshold\":{\"low\":" + json_number(answer.route.low) +
           ",\"high\":" + json_number(answer.route.high) +
           ",\"min_confidence\":" + json_number(answer.route.min_confidence) + "}";
    if (answer.kind == DecisionKind::Noul) {
      out += ",\"noul\":" + json_number(answer.noul);
    } else if (answer.kind == DecisionKind::Score) {
      out += ",\"score\":" + json_number(answer.score);
    } else {
      out += ",\"choice\":" + json_quote(answer.choice);
    }
    out += ",\"probabilities\":{";
    for (size_t opt = 0; opt < answer.option_keys.size(); ++opt) {
      if (opt) out += ",";
      const double probability = opt < answer.probabilities.size() ? answer.probabilities[opt] : 0.0;
      out += json_quote(answer.option_keys[opt]) + ":" + json_number(probability);
    }
    out += "}}";
  }
  out += "]}";
  return out;
}

DecisionRequestBuilder::DecisionRequestBuilder(std::string state_json)
    : state_json_(std::move(state_json)) {}

void DecisionRequestBuilder::fail(const std::string& message) {
  if (error_.empty()) error_ = message;
}

bool DecisionRequestBuilder::question_id_taken(const std::string& id) const {
  for (const auto& question : questions_) {
    if (question.id == id) return true;
  }
  return false;
}

void DecisionRequestBuilder::add_image_base64(const std::string& name, const std::string& base64) {
  if (!clean_key(name)) {
    fail("asset name '" + name + "' is not a plain identifier");
    return;
  }
  if (asset_paths_.count(name) != 0) {
    fail("asset '" + name + "' was added both as base64 and as a path");
    return;
  }
  if (base64.empty()) {
    fail("asset '" + name + "' has empty base64");
    return;
  }
  asset_base64_[name] = base64;
}

void DecisionRequestBuilder::add_image_path(const std::string& name,
                                            const std::string& relative_path) {
  if (!clean_key(name)) {
    fail("asset name '" + name + "' is not a plain identifier");
    return;
  }
  if (asset_base64_.count(name) != 0) {
    fail("asset '" + name + "' was added both as base64 and as a path");
    return;
  }
  if (relative_path.empty() || relative_path.front() == '/' ||
      relative_path.find("..") != std::string::npos) {
    fail("asset '" + name + "' needs a relative path without '..'");
    return;
  }
  asset_paths_[name] = relative_path;
}

void DecisionRequestBuilder::set_long_side(int long_side) { long_side_ = long_side; }
void DecisionRequestBuilder::set_fast(bool fast) { fast_ = fast; }

bool DecisionRequestBuilder::add_noul(const std::string& id, const std::string& instructions,
                                      const std::string& criteria_false,
                                      const std::string& criteria_true) {
  if (!clean_key(id)) {
    fail("question id '" + id + "' is not a plain identifier");
    return false;
  }
  if (question_id_taken(id)) {
    fail("question id '" + id + "' is already asked");
    return false;
  }
  if (instructions.empty() || !clean_field(instructions, true)) {
    fail("question '" + id + "' needs one-line instructions");
    return false;
  }
  if (!clean_field(criteria_false, true) || !clean_field(criteria_true, true)) {
    fail("question '" + id + "' has a criteria description with control characters");
    return false;
  }
  DecisionQuestion question;
  question.id = id;
  question.kind = DecisionKind::Noul;
  question.instructions = instructions;
  question.options = {"false", "true"};
  question.descriptions = {criteria_false, criteria_true};
  questions_.push_back(std::move(question));
  return true;
}

bool DecisionRequestBuilder::add_score(const std::string& id, const std::string& instructions,
                                       const std::vector<std::string>& levels) {
  if (!clean_key(id)) {
    fail("question id '" + id + "' is not a plain identifier");
    return false;
  }
  if (question_id_taken(id)) {
    fail("question id '" + id + "' is already asked");
    return false;
  }
  if (instructions.empty() || !clean_field(instructions, true)) {
    fail("question '" + id + "' needs one-line instructions");
    return false;
  }
  if (levels.size() < 2 || levels.size() > 10) {
    fail("question '" + id + "' needs 2 to 10 score levels");
    return false;
  }
  DecisionQuestion question;
  question.id = id;
  question.kind = DecisionKind::Score;
  question.instructions = instructions;
  for (size_t level = 0; level < levels.size(); ++level) {
    if (levels[level].empty() || !clean_field(levels[level], true)) {
      fail("question '" + id + "' has an empty or malformed score level");
      return false;
    }
    question.options.push_back(std::to_string(level));
    question.descriptions.push_back(levels[level]);
  }
  questions_.push_back(std::move(question));
  return true;
}

bool DecisionRequestBuilder::add_choice(const std::string& id, const std::string& instructions,
                                        const std::vector<std::pair<std::string, std::string>>& options,
                                        const std::string& escape_key,
                                        const std::string& escape_description) {
  if (!clean_key(id)) {
    fail("question id '" + id + "' is not a plain identifier");
    return false;
  }
  if (question_id_taken(id)) {
    fail("question id '" + id + "' is already asked");
    return false;
  }
  if (instructions.empty() || !clean_field(instructions, true)) {
    fail("question '" + id + "' needs one-line instructions");
    return false;
  }
  if (options.empty()) {
    fail("question '" + id + "' needs at least one option");
    return false;
  }
  if (options.size() + 2 > 255) {
    fail("question '" + id + "' has too many options");
    return false;
  }
  DecisionQuestion question;
  question.id = id;
  question.kind = DecisionKind::Choice;
  question.instructions = instructions;
  bool has_escape = false;
  for (const auto& [key, description] : options) {
    if (!clean_key(key)) {
      fail("question '" + id + "' has option key '" + key + "' that is not a plain identifier");
      return false;
    }
    if (!clean_field(description, true)) {
      fail("question '" + id + "' option '" + key + "' has control characters");
      return false;
    }
    for (const auto& existing : question.options) {
      if (existing == key) {
        fail("question '" + id + "' repeats option key '" + key + "'");
        return false;
      }
    }
    if (key == escape_key || key == "none_reject_all") has_escape = true;
    question.options.push_back(key);
    question.descriptions.push_back(description);
  }
  if (!has_escape && !escape_key.empty()) {
    if (!clean_key(escape_key)) {
      fail("question '" + id + "' has an escape key that is not a plain identifier");
      return false;
    }
    question.options.push_back(escape_key);
    question.descriptions.push_back(escape_description.empty() ? "none of these are usable"
                                                               : escape_description);
  }
  if (question.options.size() < 2) {
    fail("question '" + id + "' needs at least two options after the escape option");
    return false;
  }
  questions_.push_back(std::move(question));
  return true;
}

bool DecisionRequestBuilder::build(DecisionRequest& out, std::string& err) const {
  out = DecisionRequest{};
  if (!error_.empty()) {
    err = error_;
    return false;
  }
  if (state_json_.empty()) {
    err = "state_json is empty";
    return false;
  }
  JsonVal parsed;
  std::string parse_err;
  JsonParser parser(state_json_);
  if (!parser.parse(parsed, parse_err) ||
      !(parsed.is_obj() || parsed.is_arr() || parsed.is_str())) {
    err = "state_json is not a JSON object, array or string" +
          (parse_err.empty() ? std::string() : ": " + parse_err);
    return false;
  }
  if (questions_.empty()) {
    err = "a decisional request needs at least one question";
    return false;
  }
  if (asset_base64_.empty() && asset_paths_.empty()) {
    err = "a decisional request needs at least one image asset";
    return false;
  }
  std::string all_text = state_json_;
  for (const auto& question : questions_) {
    all_text += question.instructions;
    for (const auto& description : question.descriptions) all_text += description;
  }
  for (const auto& entry : asset_base64_) {
    if (all_text.find(entry.first) == std::string::npos) {
      err = "asset '" + entry.first + "' is named by no text";
      return false;
    }
  }
  for (const auto& entry : asset_paths_) {
    if (all_text.find(entry.first) == std::string::npos) {
      err = "asset '" + entry.first + "' is named by no text";
      return false;
    }
  }
  if (long_side_ < 64 || long_side_ > 2048) {
    err = "long_side must be between 64 and 2048";
    return false;
  }
  out.state_json = state_json_;
  out.questions = questions_;
  out.asset_base64 = asset_base64_;
  out.asset_paths = asset_paths_;
  out.long_side = long_side_;
  out.fast = fast_;
  return true;
}

struct DecisionalEngine::Helper {
  pid_t pid = -1;
  int to_child = -1;
  std::thread out_reader;
  std::thread err_reader;
  mutable std::mutex mutex;
  std::condition_variable cv;
  std::deque<std::string> lines;
  std::string stderr_tail;
  bool eof = false;
  int exit_code = -1;

  bool next_line(int timeout_ms, std::string& out, bool& at_eof) {
    std::unique_lock<std::mutex> lock(mutex);
    cv.wait_for(lock, std::chrono::milliseconds(timeout_ms),
                [this] { return !lines.empty() || eof; });
    if (!lines.empty()) {
      out = std::move(lines.front());
      lines.pop_front();
      at_eof = false;
      return true;
    }
    at_eof = eof;
    return false;
  }

  int exit_status() const {
    std::lock_guard<std::mutex> lock(mutex);
    return exit_code;
  }

  std::string detail() const {
    std::lock_guard<std::mutex> lock(mutex);
    if (stderr_tail.empty()) return {};
    std::string trimmed = stderr_tail;
    while (!trimmed.empty() && (trimmed.back() == '\n' || trimmed.back() == '\r')) trimmed.pop_back();
    if (trimmed.size() > 400) trimmed = trimmed.substr(trimmed.size() - 400);
    return trimmed;
  }

  void read_lines(int fd, bool is_stdout, pid_t child);
};

void DecisionalEngine::Helper::read_lines(int fd, bool is_stdout, pid_t child) {
  std::string buffer;
  char chunk[4096];
  for (;;) {
    const ssize_t n = ::read(fd, chunk, sizeof(chunk));
    if (n < 0) {
      if (errno == EINTR) continue;
      break;
    }
    if (n == 0) break;
    buffer.append(chunk, size_t(n));
    size_t pos = 0;
    while ((pos = buffer.find('\n')) != std::string::npos) {
      std::string line = buffer.substr(0, pos);
      buffer.erase(0, pos + 1);
      if (!line.empty() && line.back() == '\r') line.pop_back();
      std::lock_guard<std::mutex> lock(mutex);
      if (is_stdout) {
        lines.push_back(std::move(line));
        cv.notify_all();
      } else {
        stderr_tail += line;
        stderr_tail.push_back('\n');
        if (stderr_tail.size() > 8192) {
          stderr_tail.erase(0, stderr_tail.size() - 8192);
        }
      }
    }
  }
  if (!buffer.empty() && is_stdout) {
    std::lock_guard<std::mutex> lock(mutex);
    lines.push_back(std::move(buffer));
  }
  if (is_stdout) {
    if (child > 0) {
      int status = 0;
      if (::waitpid(child, &status, 0) == child) {
        std::lock_guard<std::mutex> lock(mutex);
        exit_code = WIFEXITED(status) ? WEXITSTATUS(status) : -1;
      }
    }
    std::lock_guard<std::mutex> lock(mutex);
    eof = true;
    cv.notify_all();
  }
}

DecisionalEngine::DecisionalEngine() = default;

DecisionalEngine::~DecisionalEngine() { stop(); }

DecisionalEngine& DecisionalEngine::shared() {
  static DecisionalEngine engine;
  return engine;
}

void DecisionalEngine::set_interactive_scrubbing(bool active) {
  {
    std::lock_guard<std::mutex> lock(scrub_mutex());
    scrub_flag().store(active, std::memory_order_release);
  }
  scrub_cv().notify_all();
}

bool DecisionalEngine::interactive_scrubbing() {
  return scrub_flag().load(std::memory_order_acquire);
}

bool DecisionalEngine::running() const { return running_.load(); }
bool DecisionalEngine::resident() const { return resident_.load(); }

std::string DecisionalEngine::last_log() const {
  std::lock_guard<std::mutex> lock(log_mutex_);
  return last_log_json_;
}

DecisionCalibration DecisionalEngine::calibration() const {
  std::lock_guard<std::mutex> lock(calibration_mutex_);
  return calibration_;
}

void DecisionalEngine::set_calibration(const DecisionCalibration& calibration) {
  std::lock_guard<std::mutex> lock(calibration_mutex_);
  calibration_ = calibration;
}

bool DecisionalEngine::wait_for_scrub_gate(std::string& err) {
  if (!interactive_scrubbing()) return true;
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(kMaxScrubWaitMs);
  std::unique_lock<std::mutex> lock(scrub_mutex());
  const bool cleared = scrub_cv().wait_until(lock, deadline, [] { return !scrub_flag().load(); });
  if (!cleared) {
    err = "interactive scrubbing is active; decisional inference waited " +
          std::to_string(kMaxScrubWaitMs) + " ms and stays paused";
    return false;
  }
  return true;
}

bool DecisionalEngine::spawn_helper(std::string& err) {
  int in_pipe[2] = {-1, -1};
  int out_pipe[2] = {-1, -1};
  int err_pipe[2] = {-1, -1};
  if (::pipe(in_pipe) != 0 || ::pipe(out_pipe) != 0 || ::pipe(err_pipe) != 0) {
    err = std::string("cannot create helper pipes: ") + std::strerror(errno);
    for (int fd : {in_pipe[0], in_pipe[1], out_pipe[0], out_pipe[1], err_pipe[0], err_pipe[1]}) {
      if (fd >= 0) ::close(fd);
    }
    return false;
  }
#ifdef F_SETNOSIGPIPE
  // SAFETY: setsockopt(SO_NOSIGPIPE) fails with ENOTSOCK on a POSIX pipe; F_SETNOSIGPIPE is
  // SAFETY: the macOS mechanism that turns a write to a dead helper into EPIPE instead of SIGPIPE.
  if (::fcntl(in_pipe[1], F_SETNOSIGPIPE, 1) == -1) {
    err = std::string("cannot set F_SETNOSIGPIPE on the helper stdin pipe: ") + std::strerror(errno);
    for (int fd : {in_pipe[0], in_pipe[1], out_pipe[0], out_pipe[1], err_pipe[0], err_pipe[1]}) {
      if (fd >= 0) ::close(fd);
    }
    return false;
  }
#else
  err = "F_SETNOSIGPIPE is unavailable: refusing to spawn a helper whose dead pipe would deliver SIGPIPE";
  for (int fd : {in_pipe[0], in_pipe[1], out_pipe[0], out_pipe[1], err_pipe[0], err_pipe[1]}) {
    if (fd >= 0) ::close(fd);
  }
  return false;
#endif

  std::vector<std::string> arguments;
  arguments.push_back(helper_python_);
  arguments.push_back("-u");
  arguments.push_back(helper_script_);
  arguments.push_back("--model-dir");
  arguments.push_back(model_dir_);
  arguments.push_back("--bits");
  arguments.push_back(std::to_string(bits_));
  if (!cfg_.asset_root.empty()) {
    arguments.push_back("--asset-root");
    arguments.push_back(cfg_.asset_root);
  }
  std::vector<char*> argv;
  argv.reserve(arguments.size() + 1);
  for (auto& argument : arguments) argv.push_back(const_cast<char*>(argument.c_str()));
  argv.push_back(nullptr);

  posix_spawn_file_actions_t actions;
  posix_spawn_file_actions_init(&actions);
  posix_spawn_file_actions_adddup2(&actions, in_pipe[0], STDIN_FILENO);
  posix_spawn_file_actions_adddup2(&actions, out_pipe[1], STDOUT_FILENO);
  posix_spawn_file_actions_adddup2(&actions, err_pipe[1], STDERR_FILENO);
  for (int fd : {in_pipe[0], in_pipe[1], out_pipe[0], out_pipe[1], err_pipe[0], err_pipe[1]}) {
    posix_spawn_file_actions_addclose(&actions, fd);
  }

  pid_t pid = -1;
  const int rc = ::posix_spawnp(&pid, helper_python_.c_str(), &actions, nullptr, argv.data(), environ);
  posix_spawn_file_actions_destroy(&actions);
  ::close(in_pipe[0]);
  ::close(out_pipe[1]);
  ::close(err_pipe[1]);
  if (rc != 0) {
    ::close(in_pipe[1]);
    ::close(out_pipe[0]);
    ::close(err_pipe[0]);
    err = "cannot spawn " + helper_python_ + ": " + std::strerror(rc);
    return false;
  }
  Helper* helper = new Helper();
  helper->pid = pid;
  helper->to_child = in_pipe[1];
  helper->out_reader = std::thread([helper, fd = out_pipe[0], pid] {
    helper->read_lines(fd, true, pid);
    ::close(fd);
  });
  helper->err_reader = std::thread([helper, fd = err_pipe[0]] {
    helper->read_lines(fd, false, 0);
    ::close(fd);
  });
  helper_ = helper;
  return true;
}

bool DecisionalEngine::send_and_receive(const std::string& command_json,
                                        std::string& response_json, int timeout_ms,
                                        std::string& err, bool* timed_out) {
  if (timed_out) *timed_out = false;
  if (!helper_ || helper_->to_child < 0) {
    err = "decisional helper is not running";
    return false;
  }
  const std::string payload = command_json + "\n";
  size_t offset = 0;
  while (offset < payload.size()) {
    const ssize_t written = ::write(helper_->to_child, payload.data() + offset, payload.size() - offset);
    if (written < 0) {
      if (errno == EINTR) continue;
      err = std::string("helper stdin write failed: ") + std::strerror(errno);
      return false;
    }
    offset += size_t(written);
  }
  std::string line;
  bool at_eof = false;
  if (!helper_->next_line(timeout_ms, line, at_eof)) {
    if (at_eof) {
      err = "helper exited (code " + std::to_string(helper_->exit_status()) + ")";
      const std::string detail = helper_->detail();
      if (!detail.empty()) err += ": " + detail;
    } else {
      if (timed_out) *timed_out = true;
      err = "helper did not answer within " + std::to_string(timeout_ms) + " ms";
    }
    return false;
  }
  response_json = line;
  return true;
}

bool DecisionalEngine::start(const Config& cfg, std::string& err) {
  std::lock_guard<std::mutex> lifecycle(lifecycle_mutex_);
  err.clear();
  const auto cold_t0 = std::chrono::steady_clock::now();
  cold_start_ms_.store(0.0);
  bool restart = false;
  {
    std::lock_guard<std::mutex> lock(io_mutex_);
    restart = running_.load() || helper_ != nullptr;
  }
  if (restart || idle_thread_.joinable()) stop_locked();

  const Config local_cfg = cfg;
  if (local_cfg.bits != 8 && local_cfg.bits != 4) {
    err = "decisional bits must be 8 or 4";
    return false;
  }
  const std::string models_root = models_root_of(local_cfg.models_dir);
  std::string model_dir;
  if (local_cfg.model_dir.empty()) {
    ModelBundlePaths bundle;
    if (!ModelManager::resolve_model_bundle(kModelId, kTask, bundle, err, local_cfg.models_dir)) return false;
    model_dir = bundle.bundle_dir;
  } else {
    model_dir = local_cfg.model_dir;
  }
  const std::string helper_script =
      local_cfg.helper_script.empty() ? find_decide_worker_script() : local_cfg.helper_script;
  if (helper_script.empty()) {
    err = ModelManager::format_model_not_installed_error(kModelId, kTask, models_root) +
          " (tools/decide_worker.py not found; set BLAZINGTABLE_DECIDE_WORKER)";
    return false;
  }
  std::string helper_python =
      local_cfg.helper_python.empty() ? ModelManager::default_mlx_python() : local_cfg.helper_python;
  if (helper_python.empty()) helper_python = "python3";

  std::unique_lock<std::mutex> io(io_mutex_);
  cfg_ = local_cfg;
  bits_ = local_cfg.bits;
  model_dir_ = model_dir;
  helper_script_ = helper_script;
  helper_python_ = helper_python;
  if (!spawn_helper(err)) return false;

  bool ready = false;
  {
    std::string line;
    bool at_eof = false;
    if (!helper_->next_line(kStartTimeoutMs, line, at_eof)) {
      const std::string detail = helper_->detail();
      const std::string why = at_eof
                                  ? "helper exited with code " + std::to_string(helper_->exit_status()) +
                                        " before its ready line"
                                  : "helper did not become ready within " +
                                        std::to_string(kStartTimeoutMs) + " ms";
      err = ModelManager::format_model_not_installed_error(kModelId, kTask, models_root) + " (" + why +
            (detail.empty() ? std::string() : ": " + detail) + ")";
    } else {
      JsonVal root;
      std::string parse_err;
      JsonParser parser(line);
      if (!parser.parse(root, parse_err) || !root.is_obj()) {
        err = ModelManager::format_model_not_installed_error(kModelId, kTask, models_root) +
              " (malformed helper handshake" +
              (parse_err.empty() ? std::string() : ": " + parse_err) + ")";
      } else if (!root.get_b("ready", false)) {
        const std::string herr = root.get_s("error");
        err = ModelManager::format_model_not_installed_error(kModelId, kTask, models_root) + " (" +
              (herr.empty() ? root.get_s("code", "helper refused to start") : herr) + ")";
      } else {
        last_weights_mb_ = root.get_num("weights_mb", 0.0);
        ready = true;
      }
    }
  }
  if (!ready) {
    io.unlock();
    stop_locked();
    return false;
  }
  running_.store(true);
  resident_.store(true);
  warm_infer_count_.store(0);
  cold_start_ms_.store(std::chrono::duration<double, std::milli>(
                           std::chrono::steady_clock::now() - cold_t0)
                           .count());
  last_used_ms_.store(now_ms());
  stop_idle_.store(false);
  io.unlock();
  idle_thread_ = std::thread(&DecisionalEngine::idle_loop, this);
  return true;
}

void DecisionalEngine::terminate_helper_locked(int grace_ms) {
  Helper* helper = helper_;
  helper_ = nullptr;
  running_.store(false);
  resident_.store(false);
  if (helper == nullptr) return;
  if (helper->to_child >= 0) {
    ::close(helper->to_child);
    helper->to_child = -1;
  }
  {
    std::unique_lock<std::mutex> wait_lock(helper->mutex);
    const bool exited = helper->eof ||
                        helper->cv.wait_for(wait_lock, std::chrono::milliseconds(grace_ms),
                                            [helper] { return helper->eof; });
    if (!exited) {
      // SAFETY: a timed-out helper still holds ~1.15 GB of MLX weights; signal and reap it here so
      // SAFETY: a later start() cannot leave an orphaned resident process behind.
      ::kill(helper->pid, SIGTERM);
      if (!helper->cv.wait_for(wait_lock, std::chrono::milliseconds(1000),
                               [helper] { return helper->eof; })) {
        ::kill(helper->pid, SIGKILL);
      }
    }
  }
  if (helper->out_reader.joinable()) helper->out_reader.join();
  if (helper->err_reader.joinable()) helper->err_reader.join();
  delete helper;
}

void DecisionalEngine::stop() {
  std::lock_guard<std::mutex> lifecycle(lifecycle_mutex_);
  stop_locked();
}

void DecisionalEngine::stop_locked() {
  stop_idle_.store(true);
  idle_cv_.notify_all();
  if (idle_thread_.joinable()) idle_thread_.join();

  std::lock_guard<std::mutex> lock(io_mutex_);
  Helper* helper = helper_;
  if (helper == nullptr) {
    running_.store(false);
    resident_.store(false);
    return;
  }
  if (helper->to_child >= 0) {
    const std::string command = "{\"cmd\":\"shutdown\"}\n";
    size_t offset = 0;
    while (offset < command.size()) {
      const ssize_t written =
          ::write(helper->to_child, command.data() + offset, command.size() - offset);
      if (written < 0 && errno == EINTR) continue;
      if (written <= 0) break;
      offset += size_t(written);
    }
  }
  terminate_helper_locked(3000);
}

void DecisionalEngine::idle_loop() {
  for (;;) {
    {
      std::unique_lock<std::mutex> lock(idle_mutex_);
      if (idle_cv_.wait_for(lock, std::chrono::milliseconds(250),
                            [this] { return stop_idle_.load(); })) {
        return;
      }
    }
    if (!running_.load() || !resident_.load()) continue;
    // WHY: cfg_ is mutated under io_mutex_ by start(); take the same lock before reading the
    // WHY: idle policy so the timer thread and the lifecycle path never touch it concurrently.
    std::unique_lock<std::mutex> io(io_mutex_, std::try_to_lock);
    if (!io.owns_lock()) continue;
    if (!running_.load() || !resident_.load()) continue;
    if (cfg_.idle_evict_sec <= 0) continue;
    const int64_t idle_ms = now_ms() - last_used_ms_.load();
    if (idle_ms < int64_t(cfg_.idle_evict_sec) * 1000) continue;
    std::string response;
    std::string evict_err;
    if (send_and_receive("{\"cmd\":\"evict\"}", response, 5000, evict_err)) {
      resident_.store(false);
      ++evictions_;
      last_weights_mb_ = 0.0;
    } else {
      // WHY: a dead or wedged helper never answers again; reaping it here clears running_ and
      // WHY: resident_ so the idle timer cannot spin on a 5 s failing evict forever.
      ++errors_;
      terminate_helper_locked(0);
    }
  }
}

namespace {

std::string request_json(const DecisionRequest& req) {
  std::string out = "{\"state\":" + req.state_json + ",\"questions\":{";
  for (size_t index = 0; index < req.questions.size(); ++index) {
    const DecisionQuestion& question = req.questions[index];
    if (index) out += ",";
    out += json_quote(question.id) + ":{\"type\":" + json_quote(kind_name(question.kind)) +
           ",\"instructions\":" + json_quote(question.instructions) + ",\"criteria\":";
    if (question.kind == DecisionKind::Noul) {
      const std::string criteria_false = question.descriptions.size() > 0 ? question.descriptions[0] : "";
      const std::string criteria_true = question.descriptions.size() > 1 ? question.descriptions[1] : "";
      if (criteria_false.empty() && criteria_true.empty()) {
        out += "null";
      } else {
        out += "{\"false\":" + json_quote(criteria_false) + ",\"true\":" + json_quote(criteria_true) + "}";
      }
    } else if (question.kind == DecisionKind::Score) {
      out += "[";
      for (size_t level = 0; level < question.descriptions.size(); ++level) {
        if (level) out += ",";
        out += json_quote(question.descriptions[level]);
      }
      out += "]";
    } else {
      out += "{";
      for (size_t option = 0; option < question.options.size(); ++option) {
        if (option) out += ",";
        const std::string description =
            option < question.descriptions.size() ? question.descriptions[option] : question.options[option];
        out += json_quote(question.options[option]) + ":" + json_quote(description);
      }
      out += "}";
    }
    out += "}";
  }
  out += "},\"assets\":{";
  bool first = true;
  for (const auto& entry : req.asset_base64) {
    if (!first) out += ",";
    first = false;
    out += json_quote(entry.first) + ":{\"type\":\"image\",\"data_base64\":" + json_quote(entry.second) + "}";
  }
  for (const auto& entry : req.asset_paths) {
    if (!first) out += ",";
    first = false;
    out += json_quote(entry.first) + ":{\"type\":\"image\",\"path\":" + json_quote(entry.second) + "}";
  }
  out += "}}";
  return out;
}

std::string policy_json(const DecisionCalibration& calibration) {
  std::string out = "{\"noul\":{\"low\":" + json_number(calibration.noul_low) +
                    ",\"high\":" + json_number(calibration.noul_high) + "}";
  out += ",\"score\":{\"min_confidence\":" + json_number(calibration.score_min_confidence) + "}";
  out += ",\"choice\":{\"min_confidence\":" + json_number(calibration.choice_min_confidence) + "}}";
  return out;
}

DecisionOutcome decode_infer_payload(const JsonVal& root, const DecisionRequest& req,
                                     const DecisionCalibration& calibration, int long_side,
                                     const std::string& models_dir) {
  DecisionOutcome out;
  auto fail = [&out](const std::string& code, const std::string& message) {
    out.ok = false;
    out.code = code;
    out.err = message;
    out.log = DecisionLog{};
    out.log.checkpoint_commit = DecisionalEngine::kCheckpointCommit;
    return out;
  };
  if (!root.get_b("ok", false)) {
    const std::string helper_code = root.get_s("code", "DECISION_FAILED");
    const std::string helper_err = root.get_s("error");
    if (helper_code == "MODEL_NOT_INSTALLED") {
      return fail("MODEL_NOT_INSTALLED",
                  ModelManager::format_model_not_installed_error(DecisionalEngine::kModelId,
                                                                 DecisionalEngine::kTask,
                                                                 models_root_of(models_dir)) +
                      " (" + helper_err + ")");
    }
    return fail(helper_code, helper_err.empty() ? "helper refused the request" : helper_err);
  }

  DecisionLog log;
  log.model_id = root.get_s("model", DecisionalEngine::kModelId);
  log.checkpoint_commit = root.get_s("checkpoint_commit", DecisionalEngine::kCheckpointCommit);
  log.long_side = int(root.get_i("long_side", long_side));
  log.latency_ms = root.get_num("latency_ms", 0.0);
  log.weights_mb = root.get_num("weights_mb", 0.0);
  log.peak_metal_mb = root.get_num("peak_metal_mb", 0.0);
  if (const JsonVal* usage = root.get("usage"); usage && usage->is_obj()) {
    log.input_tokens = usage->get_i("input_tokens", 0);
    log.output_tokens = usage->get_i("output_tokens", -1);
    log.image_tokens = usage->get_i("image_tokens", 0);
  } else {
    log.output_tokens = -1;
  }
  if (log.output_tokens != 0) {
    return fail("DECISION_FAILED",
                "helper reported " + std::to_string(log.output_tokens) +
                    " output tokens; the single-pass contract allows only 0");
  }

  const JsonVal* answers = root.get("answers");
  if (answers == nullptr || !answers->is_obj()) {
    return fail("DECISION_FAILED", "helper response has no answers object");
  }
  const JsonVal* routes = root.get("routes");
  bool any_review = false;
  for (const DecisionQuestion& question : req.questions) {
    const JsonVal* answer = answers->get(question.id);
    if (answer == nullptr || !answer->is_obj()) {
      return fail("DECISION_FAILED", "helper response has no answer for '" + question.id + "'");
    }
    DecisionAnswer entry;
    entry.question_id = question.id;
    entry.kind = question.kind;
    entry.option_keys = question.options;
    entry.probabilities.assign(question.options.size(), 0.0);
    if (question.kind == DecisionKind::Noul) {
      entry.noul = answer->get_num("noul", 0.0);
      entry.confidence = entry.noul;
      if (entry.probabilities.size() == 2) {
        entry.probabilities[1] = entry.noul;
        entry.probabilities[0] = 1.0 - entry.noul;
      }
    } else if (question.kind == DecisionKind::Score) {
      entry.score = answer->get_num("score", 0.0);
      entry.confidence = answer->get_num("confidence", 0.0);
      if (const JsonVal* probabilities = answer->get("probabilities"); probabilities && probabilities->is_obj()) {
        for (size_t level = 0; level < entry.probabilities.size(); ++level) {
          entry.probabilities[level] = probabilities->get_num(std::to_string(level), 0.0);
        }
      }
    } else {
      entry.choice = answer->get_s("choice");
      entry.confidence = answer->get_num("confidence", 0.0);
      if (const JsonVal* probabilities = answer->get("probabilities"); probabilities && probabilities->is_obj()) {
        for (size_t option = 0; option < entry.option_keys.size(); ++option) {
          entry.probabilities[option] = probabilities->get_num(entry.option_keys[option], 0.0);
        }
      }
    }
    entry.route = DecisionRoute{};
    const JsonVal* route = routes && routes->is_obj() ? routes->get(question.id) : nullptr;
    if (route && route->is_obj() && route->get("route")) {
      entry.route.route = route->get_s("route", "accept");
      entry.route.unresolved = route->get_b("unresolved", false);
      entry.route.reason = route->get_s("reason");
      entry.route.confidence = route->get_num("confidence", entry.confidence);
      if (const JsonVal* threshold = route->get("threshold"); threshold && threshold->is_obj()) {
        entry.route.low = threshold->get_num("low", 0.0);
        entry.route.high = threshold->get_num("high", 0.0);
        entry.route.min_confidence = threshold->get_num("min_confidence", 0.0);
      }
    } else {
      route_decision_answer(question.kind, entry.probabilities, entry.confidence, calibration, entry.route);
    }
    if (entry.route.route == "review") any_review = true;
    log.answers.push_back(std::move(entry));
  }
  log.route = root.get_s("route", any_review ? "review" : "accept");
  if (any_review) log.route = "review";
  out.ok = true;
  out.log = std::move(log);
  return out;
}

}  // namespace

bool DecisionalEngine::infer(const DecisionRequest& req, DecisionOutcome& out) {
  out = DecisionOutcome{};
  auto fail = [&out](const char* code, const std::string& message) {
    out.code = code;
    out.err = message;
    out.log = DecisionLog{};
    out.log.checkpoint_commit = kCheckpointCommit;
    return false;
  };

  std::string gate_err;
  if (!wait_for_scrub_gate(gate_err)) return fail("DECISION_PAUSED", gate_err);

  const DecisionCalibration calibration = this->calibration();
  const int long_side = req.fast ? kFastLongSide : req.long_side;
  if (long_side < 64 || long_side > 2048) {
    ++errors_;
    return fail("BAD_REQUEST", "long_side must be between 64 and 2048");
  }
  const std::string command = "{\"cmd\":\"infer\",\"long_side\":" + std::to_string(long_side) +
                              ",\"fast\":" + (req.fast ? "true" : "false") +
                              ",\"policy\":" + policy_json(calibration) +
                              ",\"request\":" + request_json(req) + "}";

  std::lock_guard<std::mutex> lock(io_mutex_);
  if (!running_.load() || helper_ == nullptr) {
    ++errors_;
    return fail("DECISION_FAILED", "decisional engine is not started");
  }
  std::string line;
  std::string io_err;
  bool timed_out = false;
  if (!send_and_receive(command, line, kInferTimeoutMs, io_err, &timed_out)) {
    if (timed_out) {
      // WHY: the helper still holds ~1.15 GB of MLX weights after an RPC timeout; kill and reap
      // WHY: it now and mark the engine dead instead of leaving an orphaned resident process.
      terminate_helper_locked(0);
    } else {
      running_.store(false);
      resident_.store(false);
    }
    ++errors_;
    out.code = "DECISION_FAILED";
    out.err = io_err;
    return false;
  }

  JsonVal root;
  std::string parse_err;
  JsonParser parser(line);
  if (!parser.parse(root, parse_err) || !root.is_obj()) {
    ++errors_;
    return fail("DECISION_FAILED", "malformed helper response" +
                                       (parse_err.empty() ? std::string() : ": " + parse_err));
  }
  out = decode_infer_payload(root, req, calibration, long_side, cfg_.models_dir);
  if (!out.ok) {
    ++errors_;
    return false;
  }
  ++requests_;
  ++warm_infer_count_;
  last_latency_ms_ = out.log.latency_ms;
  last_weights_mb_ = out.log.weights_mb;
  last_peak_metal_mb_ = out.log.peak_metal_mb;
  last_used_ms_.store(now_ms());
  {
    std::lock_guard<std::mutex> log_lock(log_mutex_);
    last_log_json_ = out.log.to_json();
  }
  return true;
}

bool DecisionalEngine::batch_infer(const std::vector<DecisionRequest>& requests,
                                   std::vector<DecisionOutcome>& outcomes) {
  outcomes.assign(requests.size(), DecisionOutcome{});
  if (requests.empty()) return true;
  std::vector<char> finalized(requests.size(), 0);
  auto fill_failure = [&](size_t idx, const std::string& code, const std::string& message) {
    if (finalized[idx]) return;
    DecisionOutcome failed;
    failed.ok = false;
    failed.code = code;
    failed.err = message;
    failed.log = DecisionLog{};
    failed.log.checkpoint_commit = kCheckpointCommit;
    outcomes[idx] = std::move(failed);
    finalized[idx] = 1;
  };

  const DecisionCalibration calibration = this->calibration();
  bool all_ok = true;
  size_t fallback_from = requests.size();
  for (size_t base = 0; base < requests.size(); base += kMaxBatchItems) {
    const size_t remaining = requests.size() - base;
    const size_t count = remaining < kMaxBatchItems ? remaining : kMaxBatchItems;
    std::string gate_err;
    if (!wait_for_scrub_gate(gate_err)) {
      for (size_t i = base; i < requests.size(); ++i) {
        fill_failure(i, "DECISION_PAUSED", gate_err);
      }
      all_ok = false;
      break;
    }

    std::vector<size_t> pending;
    std::string items_json;
    for (size_t i = base; i < base + count; ++i) {
      const DecisionRequest& req = requests[i];
      const int long_side = req.fast ? kFastLongSide : req.long_side;
      if (long_side < 64 || long_side > 2048) {
        ++errors_;
        fill_failure(i, "BAD_REQUEST", "long_side must be between 64 and 2048");
        all_ok = false;
        continue;
      }
      if (!pending.empty()) items_json += ",";
      items_json += "{\"id\":" + json_quote("bt-" + std::to_string(i)) +
                    ",\"long_side\":" + std::to_string(long_side) +
                    ",\"fast\":" + (req.fast ? "true" : "false") +
                    ",\"request\":" + request_json(req) + "}";
      pending.push_back(i);
    }
    if (pending.empty()) continue;

    const std::string command = "{\"cmd\":\"batch_infer\",\"policy\":" + policy_json(calibration) +
                                ",\"items\":[" + items_json + "]}";
    std::string line;
    std::string io_err;
    std::string models_dir;
    bool timed_out = false;
    {
      std::lock_guard<std::mutex> lock(io_mutex_);
      models_dir = cfg_.models_dir;
      if (!running_.load() || helper_ == nullptr) {
        ++errors_;
        for (size_t i = base; i < requests.size(); ++i) {
          fill_failure(i, "DECISION_FAILED", "decisional engine is not started");
        }
        all_ok = false;
        break;
      }
      if (!send_and_receive(command, line, kInferTimeoutMs, io_err, &timed_out)) {
        if (timed_out) {
          // WHY: a timed-out helper still holds the MLX weights; reap it before a later start
          // WHY: could leave an orphaned resident process behind.
          terminate_helper_locked(0);
        } else {
          running_.store(false);
          resident_.store(false);
        }
        ++errors_;
        for (size_t i = base; i < requests.size(); ++i) {
          fill_failure(i, "DECISION_FAILED", io_err);
        }
        all_ok = false;
        break;
      }
    }

    JsonVal root;
    std::string parse_err;
    JsonParser parser(line);
    if (!parser.parse(root, parse_err) || !root.is_obj()) {
      ++errors_;
      const std::string message = "malformed helper response" +
                                  (parse_err.empty() ? std::string() : ": " + parse_err);
      for (size_t i = base; i < requests.size(); ++i) {
        fill_failure(i, "DECISION_FAILED", message);
      }
      all_ok = false;
      break;
    }
    if (!root.get_b("ok", false)) {
      const std::string helper_code = root.get_s("code", "DECISION_FAILED");
      const std::string helper_err = root.get_s("error");
      if (helper_code == "BAD_REQUEST" && helper_err.find("unknown command") != std::string::npos &&
          helper_err.find("batch_infer") != std::string::npos) {
        // WHY: an older helper has no batch_infer command; the same resident helper still answers
        // WHY: single-photo infer, so the protocol downgrades per item instead of failing the shoot.
        fallback_from = base;
        break;
      }
      ++errors_;
      const std::string message =
          helper_code == "MODEL_NOT_INSTALLED"
              ? ModelManager::format_model_not_installed_error(kModelId, kTask, models_root_of(models_dir)) +
                    " (" + helper_err + ")"
              : (helper_err.empty() ? std::string("helper refused the request") : helper_err);
      for (size_t i = base; i < requests.size(); ++i) {
        fill_failure(i, helper_code, message);
      }
      all_ok = false;
      break;
    }

    const JsonVal* items = root.get("items");
    if (items == nullptr || !items->is_arr()) {
      ++errors_;
      for (size_t i = base; i < requests.size(); ++i) {
        fill_failure(i, "DECISION_FAILED", "helper response has no items array");
      }
      all_ok = false;
      break;
    }
    std::vector<char> chunk_done(pending.size(), 0);
    for (const JsonVal& item : items->arr) {
      if (!item.is_obj()) continue;
      // WHY: an item is attached to its own request only by the echoed index; a missing,
      // WHY: duplicate or out-of-range index leaves that slot to the missing-result sweep so a
      // WHY: malformed response fails loudly instead of scoring another frame's photo.
      int32_t echoed_raw = 0;
      // WHY: only an exact integer echo may claim a request slot; a fractional float would have
      // WHY: rounded into a neighbouring frame's slot and scored another photo's answers.
      if (!item.try_get_exact_i32("index", echoed_raw)) continue;
      const int32_t echoed = echoed_raw;
      if (echoed < 0 || size_t(echoed) >= pending.size() || chunk_done[size_t(echoed)]) continue;
      const size_t pos = size_t(echoed);
      chunk_done[pos] = 1;
      const size_t idx = pending[pos];
      const int item_long_side = requests[idx].fast ? kFastLongSide : requests[idx].long_side;
      DecisionOutcome decoded =
          decode_infer_payload(item, requests[idx], calibration, item_long_side, models_dir);
      if (!decoded.ok) {
        ++errors_;
        all_ok = false;
      } else {
        ++requests_;
        ++warm_infer_count_;
        last_used_ms_.store(now_ms());
        // WHY: status_json() reads these plain doubles under io_mutex_, so the batch success
        // WHY: path publishes them under the same lock as infer() instead of racing readers.
        std::lock_guard<std::mutex> io_lock(io_mutex_);
        last_latency_ms_ = decoded.log.latency_ms;
        last_weights_mb_ = decoded.log.weights_mb;
          last_peak_metal_mb_ = decoded.log.peak_metal_mb;
        std::lock_guard<std::mutex> log_lock(log_mutex_);
        last_log_json_ = decoded.log.to_json();
      }
      outcomes[idx] = std::move(decoded);
      finalized[idx] = 1;
    }
    for (size_t i = base; i < base + count; ++i) {
      if (!finalized[i]) {
        ++errors_;
        fill_failure(i, "DECISION_FAILED", "helper response is missing a batch item result");
        all_ok = false;
      }
    }
  }

  if (fallback_from < requests.size()) {
    for (size_t i = fallback_from; i < requests.size(); ++i) {
      if (finalized[i]) continue;
      DecisionOutcome single;
      if (!infer(requests[i], single)) all_ok = false;
      outcomes[i] = std::move(single);
      finalized[i] = 1;
    }
  }
  for (size_t i = 0; i < requests.size(); ++i) {
    if (!finalized[i]) {
      fill_failure(i, "DECISION_FAILED", "batch inference left this item unanswered");
      all_ok = false;
    }
    if (!outcomes[i].ok) all_ok = false;
  }
  return all_ok;
}

bool DecisionalEngine::evict(std::string* err_out) {
  std::string local_err;
  std::string& err = err_out ? *err_out : local_err;
  std::lock_guard<std::mutex> lock(io_mutex_);
  if (!running_.load() || helper_ == nullptr || !resident_.load()) return true;
  std::string response;
  if (!send_and_receive("{\"cmd\":\"evict\"}", response, 5000, err)) {
    ++errors_;
    return false;
  }
  JsonVal root;
  std::string parse_err;
  JsonParser parser(response);
  if (!parser.parse(root, parse_err) || !root.is_obj() || !root.get_b("ok", false)) {
    err = "helper refused the eviction" + (parse_err.empty() ? std::string() : ": " + parse_err);
    ++errors_;
    return false;
  }
  resident_.store(false);
  last_weights_mb_ = 0.0;
  ++evictions_;
  return true;
}

bool DecisionalEngine::ping(std::string& out_json, std::string& err) {
  std::lock_guard<std::mutex> lock(io_mutex_);
  if (!running_.load() || helper_ == nullptr) {
    err = "decisional engine is not started";
    return false;
  }
  return send_and_receive("{\"cmd\":\"ping\"}", out_json, 5000, err);
}

DecisionalStatus DecisionalEngine::status() const {
  DecisionalStatus s;
  s.model_id = kModelId;
  s.running = running_.load();
  s.resident = resident_.load();
  s.paused_for_scrub = interactive_scrubbing();
  s.cold_start_ms = cold_start_ms_.load();
  s.warm_infer_count = warm_infer_count_.load();
  return s;
}

std::string DecisionalEngine::status_light_json() const {
  const DecisionalStatus s = status();
  return "{\"model_id\":" + json_quote(s.model_id) +
         ",\"running\":" + (s.running ? "true" : "false") +
         ",\"resident\":" + (s.resident ? "true" : "false") +
         ",\"paused_for_scrub\":" + (s.paused_for_scrub ? "true" : "false") +
         ",\"cold_start_ms\":" + json_number(s.cold_start_ms) +
         ",\"warm_infer_count\":" + std::to_string(s.warm_infer_count) + "}";
}

DecisionalEngine::Config DecisionalEngine::config_from_env() {
  Config cfg;
  if (const char* md = std::getenv("BLAZINGTABLE_DECIDE_MODEL_DIR"); md && md[0]) cfg.model_dir = md;
  if (const char* py = std::getenv("BLAZINGTABLE_DECIDE_PYTHON"); py && py[0]) cfg.helper_python = py;
  if (const char* wk = std::getenv("BLAZINGTABLE_DECIDE_WORKER"); wk && wk[0]) cfg.helper_script = wk;
  if (const char* idle = std::getenv("BLAZINGTABLE_DECIDE_IDLE_EVICT_SEC"); idle && idle[0]) {
    char* end = nullptr;
    errno = 0;
    const long parsed = std::strtol(idle, &end, 10);
    if (errno == 0 && end && *end == '\0' && parsed >= 0 && parsed <= 86400) {
      cfg.idle_evict_sec = int(parsed);
    }
  }
  return cfg;
}

std::string DecisionalEngine::status_json() const {
  std::lock_guard<std::mutex> lock(io_mutex_);
  const DecisionCalibration calibration = this->calibration();
  std::string out = "{\"model\":" + json_quote(kModelId) + ",\"task\":" + json_quote(kTask) +
                    ",\"model_id\":" + json_quote(kModelId) +
                    ",\"backend\":" + json_quote(kBackend) +
                    ",\"checkpoint_commit\":" + json_quote(kCheckpointCommit) +
                    ",\"prompt_version\":" + std::to_string(kPromptVersion) +
                    ",\"bits\":" + std::to_string(bits_) +
                    ",\"running\":" + (running_.load() ? "true" : "false") +
                    ",\"resident\":" + (resident_.load() ? "true" : "false") +
                    ",\"paused_for_scrub\":" + (interactive_scrubbing() ? "true" : "false") +
                    ",\"interactive_scrubbing\":" + (interactive_scrubbing() ? "true" : "false") +
                    ",\"cold_start_ms\":" + json_number(cold_start_ms_.load()) +
                    ",\"idle_evict_sec\":" + std::to_string(cfg_.idle_evict_sec) +
                    ",\"long_side_default\":" + std::to_string(kDefaultLongSide) +
                    ",\"fast_long_side\":" + std::to_string(kFastLongSide) +
                    ",\"requests\":" + std::to_string(requests_) +
                    ",\"evictions\":" + std::to_string(evictions_) +
                    ",\"errors\":" + std::to_string(errors_) +
                    ",\"last_latency_ms\":" + json_number(last_latency_ms_) +
                    ",\"weights_mb\":" + json_number(last_weights_mb_) +
                    ",\"peak_metal_mb\":" + json_number(last_peak_metal_mb_) +
                    ",\"model_dir\":" + json_quote(model_dir_) +
                    ",\"helper_script\":" + json_quote(helper_script_) +
                    ",\"helper_python\":" + json_quote(helper_python_) +
                    ",\"calibration\":{\"noul\":{\"low\":" + json_number(calibration.noul_low) +
                    ",\"high\":" + json_number(calibration.noul_high) +
                    "},\"score\":{\"min_confidence\":" + json_number(calibration.score_min_confidence) +
                    "},\"choice\":{\"min_confidence\":" + json_number(calibration.choice_min_confidence) +
                    "}}}";
  return out;
}

}  // namespace bt
