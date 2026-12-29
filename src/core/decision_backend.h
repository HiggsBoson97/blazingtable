#pragma once

/// Pluggable decisional backend — one interface, two transports for the same typed
/// Jev question contract (noul / score / choice):
///
///   * "local"    — LocalHelperDecisionBackend wrapping the resident hs-decide-1-flash
///                  MLX Q8 helper through DecisionalEngine (zero behaviour regression);
///   * "jev_http" — HttpJevDecisionBackend speaking the TypeSafe Jev standard
///                  POST /v1/decisions wire format to any user-configured endpoint
///                  (TypeSafe Cloud or a self-hosted Tailscale server, BYOK bearer token).
///
/// The excluded models (Depth Anything V2, CLIP, LFM3-1.7B) are rejected at config
/// validation time, so neither backend can ever route a decision through them.
///
/// The header is plain C++20 (no Apple framework types, no Foundation, no Metal), so the
/// same TU compiles for a Linux/AMD CLI: the macOS NSURLSession transport lives behind
/// the DecisionHttpTransport seam in src/silicon/jev_http_backend.mm.

#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include "silicon/decisional_engine.h"

namespace bt {

/// Backend kind strings returned by DecisionBackend::backend_kind().
inline constexpr const char* kDecisionBackendLocal = "local";
inline constexpr const char* kDecisionBackendJevHttp = "jev_http";
/// Default remote model when BLAZINGTABLE_DECIDE_MODEL is unset.
inline constexpr const char* kDefaultJevModel = "jev-latest";
inline constexpr int kDefaultDecisionTimeoutMs = 30000;
inline constexpr int kMinDecisionTimeoutMs = 50;
inline constexpr int kMaxDecisionTimeoutMs = 600000;
/// Hard cap on one Jev HTTP response body.
inline constexpr std::size_t kMaxJevResponseBytes = 4u * 1024u * 1024u;

/// Environment-derived backend configuration. error is non-empty when the environment
/// was rejected, so a caller can never fall through to a silent default.
struct DecisionBackendConfig {
  std::string backend = kDecisionBackendLocal;
  std::string endpoint;
  std::string model;
  std::string api_key;
  int timeout_ms = kDefaultDecisionTimeoutMs;
  std::string error;

  bool ok() const { return error.empty(); }
};

/// Reads BLAZINGTABLE_DECIDE_BACKEND | _ENDPOINT | _MODEL | _API_KEY | _TIMEOUT_MS.
/// Unset backend keeps "local" so existing users need no flag at all; "jev" is an alias
/// of "jev_http". Anything else is recorded in error (BAD_REQUEST at the factory).
DecisionBackendConfig decision_backend_config_from_env();

/// Rejects unknown backend names, non-http(s) endpoints, CR/LF in any text field and the
/// banned models. Does not echo the API key into err.
bool validate_decision_backend_config(const DecisionBackendConfig& cfg, std::string& err);

/// True when model names an excluded model (Depth Anything V2, CLIP, LFM3-1.7B).
bool decision_model_banned(const std::string& model, std::string& reason);

/// Replaces every occurrence of secret in text with "<redacted>". Empty secret is a no-op.
std::string redact_secret(const std::string& text, const std::string& secret);

/// Drops the query string of a URL so a ?token=... never reaches an error or status string.
std::string strip_url_query(const std::string& url);

/// Transport-level request/response of one HTTPS POST.
struct HttpTransportRequest {
  std::string url;
  std::string bearer_token;
  std::string body;
  int timeout_ms = kDefaultDecisionTimeoutMs;
  std::size_t max_response_bytes = kMaxJevResponseBytes;
};

struct HttpTransportResponse {
  /// True when an HTTP response of any status arrived; false for transport-level failures.
  bool ok = false;
  long status = 0;
  std::string body;
  /// "TIMEOUT" | "TOO_LARGE" | "URL" | "TRANSPORT" when ok is false.
  std::string error_code;
  std::string error;
};

/// Seam between the pure-C++ Jev codec and the platform HTTP stack.
class DecisionHttpTransport {
 public:
  virtual ~DecisionHttpTransport() = default;
  virtual bool post(const HttpTransportRequest& req, HttpTransportResponse& res) = 0;
};

class DecisionBackend {
 public:
  virtual ~DecisionBackend() = default;
  /// "local" | "jev_http".
  virtual std::string backend_kind() const = 0;
  virtual std::string model_id() const = 0;
  virtual bool infer(const DecisionRequest& req, DecisionOutcome& out) = 0;
  /// Bounded per-item loop over infer: one failure never poisons the other items and the
  /// cooperative scrub pause gate short-circuits the rest with DECISION_PAUSED.
  /// Returns true only when every request answered ok.
  virtual bool batch_infer(const std::vector<DecisionRequest>& requests,
                           std::vector<DecisionOutcome>& outcomes);
  virtual DecisionalStatus status() const = 0;
  /// Six lightweight residency fields; never carries the API key or the endpoint.
  virtual std::string status_light_json() const = 0;
  /// Last audit record as JSON (empty until the first answer), secret-redacted.
  virtual std::string last_log() const = 0;
  virtual DecisionCalibration calibration() const = 0;
  virtual void set_calibration(const DecisionCalibration& calibration) = 0;
};

/// Thin adapter over one DecisionalEngine: identical answers, identical kMaxBatchItems
/// chunking, identical [MODEL_NOT_INSTALLED] loud failure when the MLX weights are absent.
class LocalHelperDecisionBackend final : public DecisionBackend {
 public:
  /// auto_start lazily starts the resident helper from BLAZINGTABLE_DECIDE_* on the first
  /// inference, so a missing bundle reports MODEL_NOT_INSTALLED instead of "not started".
  explicit LocalHelperDecisionBackend(DecisionalEngine& engine, bool auto_start = true);

  std::string backend_kind() const override { return kDecisionBackendLocal; }
  std::string model_id() const override { return DecisionalEngine::kModelId; }
  bool infer(const DecisionRequest& req, DecisionOutcome& out) override;
  bool batch_infer(const std::vector<DecisionRequest>& requests,
                   std::vector<DecisionOutcome>& outcomes) override;
  DecisionalStatus status() const override { return engine_.status(); }
  std::string status_light_json() const override { return engine_.status_light_json(); }
  std::string last_log() const override { return engine_.last_log(); }
  DecisionCalibration calibration() const override { return engine_.calibration(); }
  void set_calibration(const DecisionCalibration& calibration) override {
    engine_.set_calibration(calibration);
  }
  DecisionalEngine& engine() { return engine_; }

 private:
  bool ensure_started(DecisionOutcome& out);

  DecisionalEngine& engine_;
  bool auto_start_ = true;
  std::mutex start_mutex_;
};

/// TypeSafe Jev POST /v1/decisions backend. Owns the exhaustive wire codec (request
/// build, response validation, calibration routing) and delegates only the HTTP hop.
class HttpJevDecisionBackend final : public DecisionBackend {
 public:
  HttpJevDecisionBackend(DecisionBackendConfig cfg,
                         std::unique_ptr<DecisionHttpTransport> transport);

  std::string backend_kind() const override { return kDecisionBackendJevHttp; }
  std::string model_id() const override;
  bool infer(const DecisionRequest& req, DecisionOutcome& out) override;
  DecisionalStatus status() const override;
  std::string status_light_json() const override;
  std::string last_log() const override;
  DecisionCalibration calibration() const override;
  void set_calibration(const DecisionCalibration& calibration) override;

  /// Exact request payload for one DecisionRequest (sets err on a malformed question).
  /// Exposed so the wire contract is testable without a socket.
  std::string request_json(const DecisionRequest& req, std::string& err) const;

 private:
  DecisionBackendConfig cfg_;
  std::unique_ptr<DecisionHttpTransport> transport_;
  mutable std::mutex mutex_;
  std::string last_log_json_;
  uint64_t warm_infer_count_ = 0;
  DecisionCalibration calibration_;
};

/// macOS NSURLSession ephemeral transport (src/silicon/jev_http_backend.mm).
std::unique_ptr<DecisionHttpTransport> make_default_decision_http_transport();

/// Selects the backend from cfg. Returns null and a "BAD_REQUEST: ..." detail when the
/// configuration is rejected; the detail never contains the API key.
std::unique_ptr<DecisionBackend> make_decision_backend(const DecisionBackendConfig& cfg,
                                                       std::string& err);

}  // namespace bt
