#include "core/decision_backend.h"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <utility>

#include "core/json.h"

namespace bt {
namespace {

std::string json_quote(const std::string& value) {
  std::string out = "\"";
  for (char c : value) {
    switch (c) {
      case '"': out += "\\\""; break;
      case '\\': out += "\\\\"; break;
      case '\n': out += "\\n"; break;
      case '\r': out += "\\r"; break;
      case '\t': out += "\\t"; break;
      default:
        if (static_cast<unsigned char>(c) < 0x20) {
          char buf[8];
          std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(static_cast<unsigned char>(c)));
          out += buf;
        } else {
          out.push_back(c);
        }
    }
  }
  out.push_back('"');
  return out;
}

std::string json_number(double value) {
  if (!std::isfinite(value)) return "0";
  char buf[40];
  std::snprintf(buf, sizeof(buf), "%.17g", value);
  return buf;
}

const char* kind_name(DecisionKind kind) {
  switch (kind) {
    case DecisionKind::Noul: return "noul";
    case DecisionKind::Score: return "score";
    case DecisionKind::Choice: return "choice";
  }
  return "noul";
}

std::string lowered(std::string text) {
  for (char& c : text) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  return text;
}

std::string trimmed(const std::string& text) {
  size_t begin = 0;
  size_t end = text.size();
  while (begin < end && std::isspace(static_cast<unsigned char>(text[begin]))) ++begin;
  while (end > begin && std::isspace(static_cast<unsigned char>(text[end - 1]))) --end;
  return text.substr(begin, end - begin);
}

bool control_free(const std::string& text) {
  for (char c : text) {
    const unsigned char u = static_cast<unsigned char>(c);
    if (u < 0x20 || u == 0x7f) return false;
  }
  return true;
}

bool probability_in_unit_range(double value) {
  return std::isfinite(value) && value >= 0.0 && value <= 1.0;
}

bool finite_field(const JsonVal* value, double& out) {
  if (value == nullptr || !value->is_num()) return false;
  if (!std::isfinite(value->num)) return false;
  out = value->num;
  return true;
}

std::string body_excerpt(const std::string& body, std::size_t limit = 160) {
  std::string out;
  for (char c : body) {
    if (out.size() >= limit) {
      out += "...";
      break;
    }
    const unsigned char u = static_cast<unsigned char>(c);
    out.push_back((u >= 0x20 && u < 0x7f) ? c : ' ');
  }
  return trimmed(out);
}

const char* env_or_null(const char* name) {
  const char* value = std::getenv(name);
  return (value != nullptr && value[0] != '\0') ? value : nullptr;
}

/// Accepts http:// and https:// with a non-empty host; refuses every other scheme, embedded
/// credentials, whitespace and CR/LF so a token never travels in an unintended place.
bool valid_http_url(const std::string& url, std::string& err) {
  if (url.empty()) {
    err = "BLAZINGTABLE_DECIDE_ENDPOINT is empty";
    return false;
  }
  if (!control_free(url)) {
    err = "BLAZINGTABLE_DECIDE_ENDPOINT contains a control character or CR/LF";
    return false;
  }
  for (char c : url) {
    if (std::isspace(static_cast<unsigned char>(c))) {
      err = "BLAZINGTABLE_DECIDE_ENDPOINT contains whitespace";
      return false;
    }
  }
  const size_t scheme_end = url.find("://");
  if (scheme_end == std::string::npos || scheme_end == 0) {
    err = "BLAZINGTABLE_DECIDE_ENDPOINT must start with http:// or https://";
    return false;
  }
  const std::string scheme = lowered(url.substr(0, scheme_end));
  if (scheme != "http" && scheme != "https") {
    err = "BLAZINGTABLE_DECIDE_ENDPOINT scheme '" + scheme + "' is not http or https";
    return false;
  }
  std::string authority = url.substr(scheme_end + 3);
  const size_t authority_end = authority.find_first_of("/?#");
  if (authority_end != std::string::npos) authority = authority.substr(0, authority_end);
  if (authority.find('@') != std::string::npos) {
    err = "BLAZINGTABLE_DECIDE_ENDPOINT must not embed credentials; use BLAZINGTABLE_DECIDE_API_KEY";
    return false;
  }
  if (authority.empty() || authority[0] == ':') {
    err = "BLAZINGTABLE_DECIDE_ENDPOINT has no host";
    return false;
  }
  return true;
}

DecisionBackendConfig normalized_config(const DecisionBackendConfig& cfg) {
  DecisionBackendConfig out = cfg;
  out.backend = lowered(trimmed(out.backend));
  if (out.backend.empty()) out.backend = kDecisionBackendLocal;
  if (out.backend == "jev") out.backend = kDecisionBackendJevHttp;
  out.endpoint = trimmed(out.endpoint);
  out.model = trimmed(out.model);
  return out;
}

std::string jev_request_json(const DecisionBackendConfig& cfg, const DecisionRequest& req,
                            std::string& err) {
  err.clear();
  const std::string model = cfg.model.empty() ? std::string(kDefaultJevModel) : cfg.model;
  std::string banned;
  if (decision_model_banned(model, banned)) {
    err = "model '" + model + "' is excluded: " + banned;
    return {};
  }
  if (req.questions.empty()) {
    err = "a decisional request needs at least one question";
    return {};
  }
  std::string out = "{\"model\":" + json_quote(model) + ",\"state\":";
  JsonVal state;
  std::string state_err;
  JsonParser state_parser(req.state_json);
  if (!req.state_json.empty() && state_parser.parse(state, state_err)) {
    out += json_serialize(state);
  } else {
    // WHY: an unparsable state must stay a JSON string, never raw text spliced into the body.
    out += json_quote(req.state_json);
  }
  out += ",\"questions\":{";
  for (size_t index = 0; index < req.questions.size(); ++index) {
    const DecisionQuestion& question = req.questions[index];
    if (question.id.empty()) {
      err = "question at index " + std::to_string(index) + " has an empty id";
      return {};
    }
    for (size_t prior = 0; prior < index; ++prior) {
      if (req.questions[prior].id == question.id) {
        err = "question id '" + question.id + "' is repeated";
        return {};
      }
    }
    if (index) out += ",";
    out += json_quote(question.id) + ":{\"type\":" + json_quote(kind_name(question.kind)) +
           ",\"instructions\":" + json_quote(question.instructions);
    if (question.kind == DecisionKind::Noul) {
      if (question.options.size() != 2) {
        err = "noul question '" + question.id + "' must carry the false/true option pair";
        return {};
      }
      const std::string criteria_false = question.descriptions.size() > 0 ? question.descriptions[0] : "";
      const std::string criteria_true = question.descriptions.size() > 1 ? question.descriptions[1] : "";
      if (!criteria_false.empty() || !criteria_true.empty()) {
        out += ",\"criteria\":{\"false\":" + json_quote(criteria_false) +
               ",\"true\":" + json_quote(criteria_true) + "}";
      }
    } else if (question.kind == DecisionKind::Score) {
      if (question.descriptions.empty() || question.descriptions.size() != question.options.size()) {
        err = "score question '" + question.id + "' needs one legend text per option";
        return {};
      }
      out += ",\"criteria\":[";
      for (size_t level = 0; level < question.descriptions.size(); ++level) {
        if (level) out += ",";
        out += json_quote(question.descriptions[level]);
      }
      out += "]";
    } else {
      if (question.options.empty()) {
        err = "choice question '" + question.id + "' needs at least one option";
        return {};
      }
      out += ",\"criteria\":{";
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
  out += "}";
  if (!req.asset_base64.empty()) {
    // WHY: the whole Jev ecosystem (decisional_engine.mm, tools/decide_worker.py and the
    // WHY: decide-engine oracle) reads named images from the typed "assets" map; a bare
    // WHY: "images" map is silently ignored, so the model answers blind with HTTP 200.
    out += ",\"assets\":{";
    bool first = true;
    for (const auto& entry : req.asset_base64) {
      if (entry.first.empty()) {
        err = "image asset name must not be empty";
        return {};
      }
      if (!first) out += ",";
      first = false;
      out += json_quote(entry.first) + ":{\"type\":\"image\",\"data_base64\":" +
             json_quote(entry.second) + "}";
    }
    out += "}";
  }
  out += "}";
  return out;
}

/// Decodes a Jev answers payload into a DecisionOutcome, failing loudly on every malformed
/// shape instead of defaulting a missing probability to zero.
bool decode_jev_payload(const JsonVal& root, const DecisionRequest& req,
                        const DecisionCalibration& calibration, const DecisionBackendConfig& cfg,
                        double measured_latency_ms, DecisionOutcome& out, std::string& err) {
  err.clear();
  out = DecisionOutcome{};
  if (!root.is_obj()) {
    err = "jev response root is not a JSON object";
    return false;
  }
  const JsonVal* answers = root.get("answers");
  if (answers == nullptr || !answers->is_obj()) {
    err = "jev response has no answers object";
    return false;
  }
  // WHY: decide-engine answers HTTP 200 with engine_metrics.multimodal=false whenever it
  // WHY: could not read the attached image, so a blind answer would otherwise decode as a
  // WHY: confident verdict; a response without engine_metrics stays compatible.
  if (!req.asset_base64.empty()) {
    const JsonVal* metrics = root.get("engine_metrics");
    const JsonVal* multimodal = metrics != nullptr && metrics->is_obj()
                                    ? metrics->get("multimodal")
                                    : nullptr;
    if (multimodal != nullptr && multimodal->is_bool() && !multimodal->b) {
      err = "jev response reports engine_metrics.multimodal=false for a request carrying " +
            std::to_string(req.asset_base64.size()) +
            " image asset(s): the model answered blind, so the answer is rejected";
      return false;
    }
  }

  DecisionLog log;
  log.model_id = root.get_s("model", cfg.model.empty() ? std::string(kDefaultJevModel) : cfg.model);
  log.checkpoint_commit = root.get_s("checkpoint_commit", "");
  log.long_side = req.fast ? DecisionalEngine::kFastLongSide : req.long_side;
  log.latency_ms = measured_latency_ms;

  if (const JsonVal* usage = root.get("usage"); usage != nullptr) {
    if (!usage->is_obj()) {
      err = "jev response usage is not an object";
      return false;
    }
    int32_t prompt_tokens = 0;
    int32_t completion_tokens = 0;
    const char* in_key = usage->get("prompt_tokens") != nullptr || usage->get("input_tokens") == nullptr
                             ? "prompt_tokens"
                             : "input_tokens";
    const char* out_key = usage->get("completion_tokens") != nullptr || usage->get("output_tokens") == nullptr
                              ? "completion_tokens"
                              : "output_tokens";
    if (!usage->try_get_exact_i32(in_key, prompt_tokens)) {
      err = std::string("jev response usage.") + in_key + " is not a finite integer";
      return false;
    }
    if (!usage->try_get_exact_i32(out_key, completion_tokens)) {
      err = std::string("jev response usage.") + out_key + " is not a finite integer";
      return false;
    }
    if (prompt_tokens < 0 || completion_tokens < 0) {
      err = "jev response usage tokens must not be negative";
      return false;
    }
    log.input_tokens = prompt_tokens;
    log.output_tokens = completion_tokens;
  }

  if (const JsonVal* latency = root.get("latency_ms"); latency != nullptr) {
    double reported = 0.0;
    if (!finite_field(latency, reported) || reported < 0.0) {
      err = "jev response latency_ms is not a finite non-negative number";
      return false;
    }
    log.latency_ms = reported;
  }

  bool any_review = false;
  for (const DecisionQuestion& question : req.questions) {
    const JsonVal* answer = answers->get(question.id);
    if (answer == nullptr || !answer->is_obj()) {
      err = "jev response has no answer for '" + question.id + "'";
      return false;
    }
    DecisionAnswer entry;
    entry.question_id = question.id;
    entry.kind = question.kind;
    entry.option_keys = question.options;
    entry.probabilities.assign(question.options.size(), 0.0);
    const std::string label = question.id + "' (" + kind_name(question.kind) + ")";
    if (question.kind == DecisionKind::Noul) {
      double noul = 0.0;
      if (!finite_field(answer->get("noul"), noul)) {
        err = "answer '" + label + " has no finite numeric 'noul'";
        return false;
      }
      if (!probability_in_unit_range(noul)) {
        err = "answer '" + label + " noul " + json_number(noul) + " is outside [0, 1]";
        return false;
      }
      entry.noul = noul;
      entry.confidence = noul;
      if (entry.probabilities.size() == 2) {
        entry.probabilities[0] = 1.0 - noul;
        entry.probabilities[1] = noul;
      }
    } else if (question.kind == DecisionKind::Score) {
      double score = 0.0;
      if (!finite_field(answer->get("score"), score)) {
        err = "answer '" + label + " has no finite numeric 'score'";
        return false;
      }
      double confidence = 0.0;
      if (!finite_field(answer->get("confidence"), confidence)) {
        err = "answer '" + label + " has no finite numeric 'confidence'";
        return false;
      }
      if (!probability_in_unit_range(confidence)) {
        err = "answer '" + label + " confidence " + json_number(confidence) + " is outside [0, 1]";
        return false;
      }
      const JsonVal* probabilities = answer->get("probabilities");
      if (probabilities == nullptr) {
        err = "answer '" + label + " has no probabilities array or object";
        return false;
      }
      if (probabilities->is_arr()) {
        if (probabilities->arr.size() != question.options.size()) {
          err = "answer '" + label + " carries " + std::to_string(probabilities->arr.size()) +
                " probabilities for " + std::to_string(question.options.size()) + " options";
          return false;
        }
        for (size_t level = 0; level < probabilities->arr.size(); ++level) {
          const JsonVal& item = probabilities->arr[level];
          if (!item.is_num() || !probability_in_unit_range(item.num)) {
            err = "answer '" + label + " probability at level " + std::to_string(level) +
                  " is not a finite number in [0, 1]";
            return false;
          }
          entry.probabilities[level] = item.num;
        }
      } else if (probabilities->is_obj()) {
        // WHY: the live Jev oracle and tools/decide_worker.py key score probabilities by the
        // WHY: option index as "0".."N-1", so the exact key set is required and no level
        // WHY: is ever defaulted to zero.
        if (probabilities->obj.size() != question.options.size()) {
          err = "answer '" + label + " carries " + std::to_string(probabilities->obj.size()) +
                " probabilities for " + std::to_string(question.options.size()) + " options";
          return false;
        }
        for (size_t level = 0; level < question.options.size(); ++level) {
          const std::string key = std::to_string(level);
          const auto found = probabilities->obj.find(key);
          if (found == probabilities->obj.end()) {
            err = "answer '" + label + " has no probability keyed '" + key + "'";
            return false;
          }
          if (!found->second.is_num() || !probability_in_unit_range(found->second.num)) {
            err = "answer '" + label + " probability keyed '" + key +
                  "' is not a finite number in [0, 1]";
            return false;
          }
          entry.probabilities[level] = found->second.num;
        }
      } else {
        err = "answer '" + label + " has no probabilities array or object";
        return false;
      }
      // WHY: decide-engine reports a coarse integer 'score' beside the full level
      // WHY: distribution, while local hs-decide-1-flash reports the expected level
      // WHY: sum(level * p[level]); taking the expected value keeps the two backends on the
      // WHY: same keeper scale, and a distribution that does not sum near 1 falls back.
      double expected_level = 0.0;
      double mass = 0.0;
      for (size_t level = 0; level < entry.probabilities.size(); ++level) {
        expected_level += double(level) * entry.probabilities[level];
        mass += entry.probabilities[level];
      }
      entry.score = (mass >= 0.98 && mass <= 1.02) ? expected_level : score;
      entry.confidence = confidence;
    } else {
      const JsonVal* choice = answer->get("choice");
      if (choice == nullptr || !choice->is_str() || choice->str.empty()) {
        err = "answer '" + label + " has no string 'choice'";
        return false;
      }
      double confidence = 0.0;
      if (!finite_field(answer->get("confidence"), confidence)) {
        err = "answer '" + label + " has no finite numeric 'confidence'";
        return false;
      }
      if (!probability_in_unit_range(confidence)) {
        err = "answer '" + label + " confidence " + json_number(confidence) + " is outside [0, 1]";
        return false;
      }
      const JsonVal* probabilities = answer->get("probabilities");
      if (probabilities == nullptr || !probabilities->is_obj()) {
        err = "answer '" + label + " has no probabilities object";
        return false;
      }
      for (size_t option = 0; option < question.options.size(); ++option) {
        const JsonVal* probability = probabilities->get(question.options[option]);
        if (probability == nullptr || !probability->is_num() ||
            !probability_in_unit_range(probability->num)) {
          err = "answer '" + label + " has no finite probability in [0, 1] for option '" +
                question.options[option] + "'";
          return false;
        }
        entry.probabilities[option] = probability->num;
      }
      entry.choice = choice->str;
      entry.confidence = confidence;
    }
    entry.route = DecisionRoute{};
    route_decision_answer(question.kind, entry.probabilities, entry.confidence, calibration,
                          entry.route);
    if (entry.route.route == "review") any_review = true;
    log.answers.push_back(std::move(entry));
  }
  if (const JsonVal* route = root.get("route"); route != nullptr && route->is_str()) {
    log.route = route->str;
  }
  if (any_review) log.route = "review";
  if (log.route.empty()) log.route = "accept";
  out.ok = true;
  out.code.clear();
  out.err.clear();
  out.log = std::move(log);
  return true;
}

}  // namespace

std::string redact_secret(const std::string& text, const std::string& secret) {
  if (secret.empty()) return text;
  std::string out = text;
  const std::string mask = "<redacted>";
  size_t pos = 0;
  while ((pos = out.find(secret, pos)) != std::string::npos) {
    out.replace(pos, secret.size(), mask);
    pos += mask.size();
  }
  return out;
}

std::string strip_url_query(const std::string& url) {
  const size_t cut = url.find_first_of("?#");
  return cut == std::string::npos ? url : url.substr(0, cut);
}

bool decision_model_banned(const std::string& model, std::string& reason) {
  reason.clear();
  std::string flat;
  for (char c : lowered(model)) {
    if (std::isalnum(static_cast<unsigned char>(c))) flat.push_back(c);
  }
  if (flat.find("depthanything") != std::string::npos) {
    reason = "Depth Anything V2 is excluded from the decisional catalog";
    return true;
  }
  if (flat.find("clip") != std::string::npos) {
    reason = "CLIP is excluded from the decisional catalog";
    return true;
  }
  if (flat.find("lfm3") != std::string::npos) {
    reason = "LFM3-1.7B is excluded from the decisional catalog";
    return true;
  }
  return false;
}

bool validate_decision_backend_config(const DecisionBackendConfig& raw, std::string& err) {
  err.clear();
  const DecisionBackendConfig cfg = normalized_config(raw);
  if (!cfg.error.empty()) {
    err = cfg.error;
    return false;
  }
  if (cfg.backend != kDecisionBackendLocal && cfg.backend != kDecisionBackendJevHttp) {
    err = "BLAZINGTABLE_DECIDE_BACKEND '" + cfg.backend + "' must be 'local' or 'jev_http'";
    return false;
  }
  if (cfg.timeout_ms < kMinDecisionTimeoutMs || cfg.timeout_ms > kMaxDecisionTimeoutMs) {
    err = "BLAZINGTABLE_DECIDE_TIMEOUT_MS must be between " + std::to_string(kMinDecisionTimeoutMs) +
          " and " + std::to_string(kMaxDecisionTimeoutMs);
    return false;
  }
  if (!control_free(cfg.api_key)) {
    err = "BLAZINGTABLE_DECIDE_API_KEY contains a control character or CR/LF";
    return false;
  }
  if (!control_free(cfg.model)) {
    err = "BLAZINGTABLE_DECIDE_MODEL contains a control character or CR/LF";
    return false;
  }
  std::string banned;
  if (cfg.backend == kDecisionBackendJevHttp) {
    if (!valid_http_url(cfg.endpoint, err)) return false;
    if (cfg.model.empty()) {
      err = "BLAZINGTABLE_DECIDE_MODEL must not be empty for the jev_http backend";
      return false;
    }
    if (decision_model_banned(cfg.model, banned)) {
      err = "BLAZINGTABLE_DECIDE_MODEL '" + cfg.model + "' is excluded: " + banned;
      return false;
    }
  }
  return true;
}

DecisionBackendConfig decision_backend_config_from_env() {
  DecisionBackendConfig cfg;
  cfg.model = kDefaultJevModel;
  if (const char* backend = env_or_null("BLAZINGTABLE_DECIDE_BACKEND")) cfg.backend = backend;
  if (const char* endpoint = env_or_null("BLAZINGTABLE_DECIDE_ENDPOINT")) cfg.endpoint = endpoint;
  if (const char* model = env_or_null("BLAZINGTABLE_DECIDE_MODEL")) cfg.model = model;
  if (const char* key = env_or_null("BLAZINGTABLE_DECIDE_API_KEY")) cfg.api_key = key;
  if (const char* timeout = env_or_null("BLAZINGTABLE_DECIDE_TIMEOUT_MS")) {
    const std::string digits = trimmed(timeout);
    bool numeric = !digits.empty();
    for (char c : digits) {
      if (c < '0' || c > '9') numeric = false;
    }
    if (!numeric) {
      cfg.error = "BLAZINGTABLE_DECIDE_TIMEOUT_MS must be a positive integer";
      return cfg;
    }
    errno = 0;
    const long parsed = std::strtol(digits.c_str(), nullptr, 10);
    long clamped = parsed;
    if (errno != 0 || clamped > kMaxDecisionTimeoutMs) clamped = kMaxDecisionTimeoutMs;
    if (clamped < kMinDecisionTimeoutMs) clamped = kMinDecisionTimeoutMs;
    cfg.timeout_ms = static_cast<int>(clamped);
  }
  std::string err;
  if (!validate_decision_backend_config(cfg, err)) cfg.error = err;
  return cfg;
}

bool DecisionBackend::batch_infer(const std::vector<DecisionRequest>& requests,
                                  std::vector<DecisionOutcome>& outcomes) {
  outcomes.assign(requests.size(), DecisionOutcome{});
  bool all_ok = true;
  for (size_t index = 0; index < requests.size(); ++index) {
    if (DecisionalEngine::interactive_scrubbing()) {
      for (size_t rest = index; rest < requests.size(); ++rest) {
        outcomes[rest] = DecisionOutcome{};
        outcomes[rest].code = "DECISION_PAUSED";
        outcomes[rest].err = "interactive scrubbing is active; decisional inference stays paused";
      }
      return false;
    }
    DecisionOutcome out;
    const bool ok = infer(requests[index], out);
    outcomes[index] = std::move(out);
    if (!ok) all_ok = false;
  }
  return all_ok;
}

LocalHelperDecisionBackend::LocalHelperDecisionBackend(DecisionalEngine& engine, bool auto_start)
    : engine_(engine), auto_start_(auto_start) {}

bool LocalHelperDecisionBackend::ensure_started(DecisionOutcome& out) {
  if (engine_.running()) return true;
  std::lock_guard<std::mutex> lock(start_mutex_);
  if (engine_.running()) return true;
  if (!auto_start_) return true;
  std::string err;
  if (engine_.start(DecisionalEngine::config_from_env(), err)) return true;
  out = DecisionOutcome{};
  out.log.checkpoint_commit = DecisionalEngine::kCheckpointCommit;
  out.log.model_id = DecisionalEngine::kModelId;
  out.code = err.find("[MODEL_NOT_INSTALLED]") != std::string::npos ? "MODEL_NOT_INSTALLED"
                                                                    : "DECISION_FAILED";
  out.err = err.empty() ? "decisional helper did not start" : err;
  return false;
}

bool LocalHelperDecisionBackend::infer(const DecisionRequest& req, DecisionOutcome& out) {
  out = DecisionOutcome{};
  if (!ensure_started(out)) return false;
  return engine_.infer(req, out);
}

bool LocalHelperDecisionBackend::batch_infer(const std::vector<DecisionRequest>& requests,
                                            std::vector<DecisionOutcome>& outcomes) {
  DecisionOutcome start_failure;
  if (!requests.empty() && !ensure_started(start_failure)) {
    outcomes.assign(requests.size(), start_failure);
    return false;
  }
  return engine_.batch_infer(requests, outcomes);
}

HttpJevDecisionBackend::HttpJevDecisionBackend(DecisionBackendConfig cfg,
                                               std::unique_ptr<DecisionHttpTransport> transport)
    : cfg_(normalized_config(std::move(cfg))), transport_(std::move(transport)) {
  if (cfg_.model.empty()) cfg_.model = kDefaultJevModel;
}

std::string HttpJevDecisionBackend::model_id() const {
  return cfg_.model.empty() ? std::string(kDefaultJevModel) : cfg_.model;
}

std::string HttpJevDecisionBackend::request_json(const DecisionRequest& req, std::string& err) const {
  return jev_request_json(cfg_, req, err);
}

bool HttpJevDecisionBackend::infer(const DecisionRequest& req, DecisionOutcome& out) {
  out = DecisionOutcome{};
  auto fail = [this, &out](const std::string& code, const std::string& message) {
    out.ok = false;
    out.code = code;
    out.err = redact_secret(message, cfg_.api_key);
    out.log = DecisionLog{};
    out.log.model_id = model_id();
    return false;
  };
  if (DecisionalEngine::interactive_scrubbing()) {
    return fail("DECISION_PAUSED",
                "interactive scrubbing is active; the jev_http backend issued no request");
  }
  if (transport_ == nullptr) {
    return fail("DECISION_FAILED", "the jev_http backend has no HTTP transport");
  }
  std::string build_err;
  const std::string body = jev_request_json(cfg_, req, build_err);
  if (!build_err.empty()) return fail("BAD_REQUEST", build_err);

  HttpTransportRequest request;
  request.url = cfg_.endpoint;
  request.bearer_token = cfg_.api_key;
  request.body = body;
  request.timeout_ms = cfg_.timeout_ms;
  request.max_response_bytes = kMaxJevResponseBytes;

  HttpTransportResponse response;
  const auto started = std::chrono::steady_clock::now();
  const bool posted = transport_->post(request, response);
  const double measured_ms =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started).count();
  const std::string endpoint = strip_url_query(cfg_.endpoint);
  if (!posted || !response.ok) {
    const std::string detail = response.error.empty() ? response.error_code : response.error;
    if (response.error_code == "TIMEOUT") {
      return fail("DECISION_TIMEOUT", "jev endpoint " + endpoint + " timed out after " +
                                          std::to_string(cfg_.timeout_ms) + " ms" +
                                          (detail.empty() ? std::string() : " (" + detail + ")"));
    }
    return fail("DECISION_FAILED", "jev request to " + endpoint + " failed" +
                                       (response.error_code.empty() ? std::string()
                                                                    : " [" + response.error_code + "]") +
                                       (detail.empty() ? std::string() : ": " + detail));
  }
  if (response.status < 200 || response.status > 299) {
    const std::string excerpt = body_excerpt(response.body);
    return fail("DECISION_FAILED", "jev endpoint " + endpoint + " returned HTTP " +
                                       std::to_string(response.status) +
                                       (excerpt.empty() ? std::string() : ": " + excerpt));
  }
  JsonVal root;
  std::string parse_err;
  JsonParser parser(response.body);
  if (!parser.parse(root, parse_err)) {
    return fail("DECISION_FAILED",
                "jev endpoint " + endpoint + " returned malformed JSON" +
                    (parse_err.empty() ? std::string() : ": " + parse_err));
  }
  DecisionOutcome decoded;
  std::string decode_err;
  if (!decode_jev_payload(root, req, calibration(), cfg_, measured_ms, decoded, decode_err)) {
    return fail("DECISION_FAILED", "jev response rejected: " + redact_secret(decode_err, cfg_.api_key));
  }
  {
    std::lock_guard<std::mutex> lock(mutex_);
    last_log_json_ = redact_secret(decoded.log.to_json(), cfg_.api_key);
    ++warm_infer_count_;
  }
  out = std::move(decoded);
  out.err = redact_secret(out.err, cfg_.api_key);
  return true;
}

DecisionalStatus HttpJevDecisionBackend::status() const {
  std::lock_guard<std::mutex> lock(mutex_);
  DecisionalStatus s;
  s.model_id = model_id();
  // WHY: the remote endpoint owns the weights, so the backend is always "running" (ready to
  // WHY: POST) while "resident" stays false — no local MLX allocation is held.
  s.running = true;
  s.resident = false;
  s.paused_for_scrub = DecisionalEngine::interactive_scrubbing();
  s.cold_start_ms = 0.0;
  s.warm_infer_count = warm_infer_count_;
  return s;
}

std::string HttpJevDecisionBackend::status_light_json() const {
  const DecisionalStatus s = status();
  const std::string out = "{\"model_id\":" + json_quote(s.model_id) +
                          ",\"running\":" + (s.running ? "true" : "false") +
                          ",\"resident\":" + (s.resident ? "true" : "false") +
                          ",\"paused_for_scrub\":" + (s.paused_for_scrub ? "true" : "false") +
                          ",\"cold_start_ms\":" + json_number(s.cold_start_ms) +
                          ",\"warm_infer_count\":" + std::to_string(s.warm_infer_count) + "}";
  return redact_secret(out, cfg_.api_key);
}

std::string HttpJevDecisionBackend::last_log() const {
  std::lock_guard<std::mutex> lock(mutex_);
  return redact_secret(last_log_json_, cfg_.api_key);
}

DecisionCalibration HttpJevDecisionBackend::calibration() const {
  std::lock_guard<std::mutex> lock(mutex_);
  return calibration_;
}

void HttpJevDecisionBackend::set_calibration(const DecisionCalibration& calibration) {
  std::lock_guard<std::mutex> lock(mutex_);
  calibration_ = calibration;
}

std::unique_ptr<DecisionBackend> make_decision_backend(const DecisionBackendConfig& raw,
                                                       std::string& err) {
  err.clear();
  const DecisionBackendConfig cfg = normalized_config(raw);
  std::string config_err;
  if (!validate_decision_backend_config(cfg, config_err)) {
    err = "BAD_REQUEST: " + redact_secret(config_err, cfg.api_key);
    return nullptr;
  }
  if (cfg.backend == kDecisionBackendLocal) {
    return std::make_unique<LocalHelperDecisionBackend>(DecisionalEngine::shared());
  }
  std::unique_ptr<DecisionHttpTransport> transport = make_default_decision_http_transport();
  if (transport == nullptr) {
    err = "BAD_REQUEST: the jev_http backend has no HTTP transport on this platform";
    return nullptr;
  }
  return std::make_unique<HttpJevDecisionBackend>(cfg, std::move(transport));
}

}  // namespace bt
