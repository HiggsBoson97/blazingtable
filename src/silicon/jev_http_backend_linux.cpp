/// Linux libcurl transport for the TypeSafe Jev POST /v1/decisions backend (P28-B5b).
///
/// One fresh CURL* easy handle per request: no shared connection cache, no cookie jar,
/// no netrc, no automatic redirect following, a strict per-request timeout and a hard
/// response-body cap. The observable contract mirrors src/silicon/jev_http_backend.mm
/// field for field — the same "TIMEOUT" | "TOO_LARGE" | "URL" | "TRANSPORT" error codes,
/// ok=true carrying the exact HTTP status and body for any received response (4xx/5xx
/// included), and every failure text passed through redact_secret() so the bearer token
/// never reaches a log or an error string.
///
/// Zero Apple headers: this TU compiles for a headless Linux CLI with libcurl only.

#include <curl/curl.h>

#include <algorithm>
#include <cctype>
#include <cstddef>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>

#include "core/decision_backend.h"

namespace bt {
namespace {

/// WHY: a same-host, same-scheme redirect chain is honoured like the macOS transport does,
/// WHY: but a loop must terminate: hop N+1 is refused as a transport failure.
constexpr int kMaxSameOriginRedirects = 3;

/// WHY: libcurl's global init is process-wide state, so it runs exactly once before the
/// WHY: first easy handle is created; the easy handles themselves stay per-request/thread-local.
void ensure_curl_global_init() {
  static std::once_flag once;
  std::call_once(once, [] { curl_global_init(CURL_GLOBAL_DEFAULT); });
}

std::string lowered(std::string text) {
  std::transform(text.begin(), text.end(), text.begin(),
                 [](unsigned char c) { return char(std::tolower(c)); });
  return text;
}

/// Splits an absolute URL through libcurl's own RFC 3986 parser.
bool url_parts(const std::string& url, std::string& scheme, std::string& host) {
  if (url.empty()) return false;
  CURLU* handle = curl_url();
  if (handle == nullptr) return false;
  bool ok = false;
  if (curl_url_set(handle, CURLUPART_URL, url.c_str(), 0) == CURLUE_OK) {
    char* parsed_scheme = nullptr;
    char* parsed_host = nullptr;
    const bool have_scheme = curl_url_get(handle, CURLUPART_SCHEME, &parsed_scheme, 0) == CURLUE_OK;
    const bool have_host = curl_url_get(handle, CURLUPART_HOST, &parsed_host, 0) == CURLUE_OK;
    if (have_scheme && have_host && parsed_host != nullptr && parsed_host[0] != '\0') {
      scheme = lowered(parsed_scheme != nullptr ? parsed_scheme : "");
      host = lowered(parsed_host);
      ok = true;
    }
    if (parsed_scheme != nullptr) curl_free(parsed_scheme);
    if (parsed_host != nullptr) curl_free(parsed_host);
  }
  curl_url_cleanup(handle);
  return ok;
}

/// Resolves a Location header against the request URL; false when it is unusable.
bool resolve_redirect(const std::string& base_url, const std::string& location,
                      std::string& out_url) {
  if (location.empty()) return false;
  CURLU* handle = curl_url();
  if (handle == nullptr) return false;
  bool ok = false;
  if (curl_url_set(handle, CURLUPART_URL, base_url.c_str(), 0) == CURLUE_OK &&
      curl_url_set(handle, CURLUPART_URL, location.c_str(), 0) == CURLUE_OK) {
    char* resolved = nullptr;
    if (curl_url_get(handle, CURLUPART_URL, &resolved, 0) == CURLUE_OK && resolved != nullptr) {
      out_url = resolved;
      ok = !out_url.empty();
      curl_free(resolved);
    }
  }
  curl_url_cleanup(handle);
  return ok;
}

struct TransferState {
  std::string* body = nullptr;
  std::size_t cap = 0;
  bool too_large = false;
  long status = 0;
  bool has_content_length = false;
  unsigned long long content_length = 0;
  std::string location;
};

size_t on_body(char* data, size_t size, size_t count, void* userdata) {
  TransferState* state = static_cast<TransferState*>(userdata);
  if (state == nullptr || state->body == nullptr || size == 0 || count == 0) return 0;
  const std::size_t bytes = size * count;
  if (state->too_large) return 0;
  // SAFETY: the cap is enforced while the body streams in, so an unbounded or chunked
  // SAFETY: response can never grow the buffer past max_response_bytes before it aborts.
  if (state->body->size() + bytes > state->cap) {
    state->too_large = true;
    return 0;
  }
  state->body->append(data, bytes);
  return bytes;
}

size_t on_header(char* data, size_t size, size_t count, void* userdata) {
  TransferState* state = static_cast<TransferState*>(userdata);
  if (state == nullptr || size == 0 || count == 0) return 0;
  const std::size_t bytes = size * count;
  const std::string line(data, bytes);
  if (line.compare(0, 5, "HTTP/") == 0) {
    const std::size_t space = line.find(' ');
    if (space != std::string::npos) {
      state->status = std::strtol(line.c_str() + space + 1, nullptr, 10);
    }
    // WHY: a proxy or an interim 100-continue block restarts the header block, so the
    // WHY: Content-Length and Location read earlier belong to a stale response.
    state->has_content_length = false;
    state->content_length = 0;
    state->location.clear();
    return bytes;
  }
  const std::string lower = lowered(line);
  if (lower.compare(0, 15, "content-length:") == 0) {
    unsigned long long announced = 0;
    bool digits = false;
    for (const char c : line.substr(15)) {
      if (c >= '0' && c <= '9') {
        announced = announced * 10ull + static_cast<unsigned long long>(c - '0');
        digits = true;
      } else if (c == ' ' || c == '\t') {
        continue;
      } else {
        break;
      }
    }
    if (digits) {
      state->has_content_length = true;
      state->content_length = announced;
      // SAFETY: an announced body over the cap aborts before any of it is buffered, the
      // SAFETY: same early refusal the macOS delegate applies in didReceiveResponse.
      if (announced > state->cap) {
        state->too_large = true;
        return 0;
      }
    }
  } else if (lower.compare(0, 9, "location:") == 0) {
    std::size_t start = 9;
    while (start < line.size() && (line[start] == ' ' || line[start] == '\t')) ++start;
    std::size_t end = line.size();
    while (end > start && (line[end - 1] == '\r' || line[end - 1] == '\n' || line[end - 1] == ' ')) {
      --end;
    }
    state->location = line.substr(start, end - start);
  }
  return bytes;
}

/// Owns one easy handle plus its header list for the lifetime of one hop.
struct CurlHandles {
  CURL* curl = nullptr;
  curl_slist* headers = nullptr;
  ~CurlHandles() {
    if (headers != nullptr) curl_slist_free_all(headers);
    if (curl != nullptr) curl_easy_cleanup(curl);
  }
};

class CurlJevTransport final : public DecisionHttpTransport {
 public:
  bool post(const HttpTransportRequest& req, HttpTransportResponse& res) override;
};

bool CurlJevTransport::post(const HttpTransportRequest& req, HttpTransportResponse& res) {
  res = HttpTransportResponse{};
  const int timeout_ms = req.timeout_ms > 0 ? req.timeout_ms : kDefaultDecisionTimeoutMs;
  const std::size_t max_bytes =
      req.max_response_bytes > 0 ? req.max_response_bytes : kMaxJevResponseBytes;
  const auto fail = [&res, &req](const char* code, const std::string& message) {
    res.ok = false;
    res.status = 0;
    // WHY: a failed post carries no body, so a partial timeout or over-cap prefix can never be
    // WHY: mistaken for a complete answer by a caller that only looks at res.body.
    res.body.clear();
    res.error_code = code;
    // SAFETY: every failure text is redacted, so an error can never echo the bearer token.
    res.error = redact_secret(message, req.bearer_token);
    return false;
  };

  std::string scheme;
  std::string host;
  if (!url_parts(req.url, scheme, host)) {
    return fail("URL", "request URL is not a valid http(s) URL");
  }
  if (scheme != "http" && scheme != "https") {
    return fail("URL", "request URL scheme must be http or https");
  }
  ensure_curl_global_init();

  std::string current_url = req.url;
  for (int hop = 0; hop <= kMaxSameOriginRedirects; ++hop) {
    CurlHandles handles;
    handles.curl = curl_easy_init();
    if (handles.curl == nullptr) {
      return fail("TRANSPORT", "cannot allocate a libcurl easy handle");
    }
    handles.headers = curl_slist_append(handles.headers, "Content-Type: application/json");
    handles.headers = curl_slist_append(handles.headers, "Accept: application/json");
    // WHY: an empty Expect header stops libcurl sending Expect: 100-continue, which some
    // WHY: servers answer by abandoning the body; the macOS transport never sends it either.
    handles.headers = curl_slist_append(handles.headers, "Expect:");
    if (!req.bearer_token.empty()) {
      const std::string authorization = "Authorization: Bearer " + req.bearer_token;
      handles.headers = curl_slist_append(handles.headers, authorization.c_str());
    }

    res.body.clear();
    TransferState state;
    state.body = &res.body;
    state.cap = max_bytes;

    CURL* curl = handles.curl;
    curl_easy_setopt(curl, CURLOPT_URL, current_url.c_str());
    curl_easy_setopt(curl, CURLOPT_POST, 1L);
    curl_easy_setopt(curl, CURLOPT_POSTFIELDS, req.body.data());
    curl_easy_setopt(curl, CURLOPT_POSTFIELDSIZE_LARGE, static_cast<curl_off_t>(req.body.size()));
    curl_easy_setopt(curl, CURLOPT_HTTPHEADER, handles.headers);
    curl_easy_setopt(curl, CURLOPT_TIMEOUT_MS, static_cast<long>(timeout_ms));
    curl_easy_setopt(curl, CURLOPT_CONNECTTIMEOUT_MS, static_cast<long>(timeout_ms));
    curl_easy_setopt(curl, CURLOPT_NOSIGNAL, 1L);
    // SAFETY: redirects are never followed by libcurl, so the Authorization header is only
    // SAFETY: ever written to the origin URL; a redirect is inspected and refused in code.
    curl_easy_setopt(curl, CURLOPT_FOLLOWLOCATION, 0L);
    curl_easy_setopt(curl, CURLOPT_PROTOCOLS_STR, "http,https");
    curl_easy_setopt(curl, CURLOPT_NETRC, static_cast<long>(CURL_NETRC_IGNORED));
    curl_easy_setopt(curl, CURLOPT_NOPROGRESS, 1L);
    curl_easy_setopt(curl, CURLOPT_WRITEFUNCTION, on_body);
    curl_easy_setopt(curl, CURLOPT_WRITEDATA, &state);
    curl_easy_setopt(curl, CURLOPT_HEADERFUNCTION, on_header);
    curl_easy_setopt(curl, CURLOPT_HEADERDATA, &state);

    const CURLcode rc = curl_easy_perform(curl);
    long status = 0;
    curl_easy_getinfo(curl, CURLINFO_RESPONSE_CODE, &status);
    if (state.too_large) {
      return fail("TOO_LARGE",
                  "response body exceeded " + std::to_string(max_bytes) + " bytes");
    }
    if (rc == CURLE_OPERATION_TIMEDOUT) {
      return fail("TIMEOUT", "no response within " + std::to_string(timeout_ms) + " ms");
    }
    if (rc == CURLE_URL_MALFORMAT || rc == CURLE_UNSUPPORTED_PROTOCOL) {
      return fail("URL", "request URL is not a valid http(s) URL");
    }
    if (rc != CURLE_OK) {
      return fail("TRANSPORT", curl_easy_strerror(rc));
    }
    if (status >= 300 && status <= 399 && !state.location.empty()) {
      std::string target;
      if (!resolve_redirect(current_url, state.location, target)) {
        return fail("TRANSPORT", "redirect refused: the Location header is not a valid URL");
      }
      std::string target_scheme;
      std::string target_host;
      const bool resolvable = url_parts(target, target_scheme, target_host);
      if (!resolvable || target_host != host || target_scheme != scheme) {
        // SAFETY: a cross-host or scheme-downgraded redirect would forward the bearer token,
        // SAFETY: so it is refused and reported as a transport failure.
        return fail("TRANSPORT",
                    "redirect refused: host or scheme changed, the bearer token is never forwarded");
      }
      if (hop == kMaxSameOriginRedirects) {
        return fail("TRANSPORT", "redirect refused: too many same-origin redirects");
      }
      current_url = target;
      continue;
    }
    if (status == 0) {
      return fail("TRANSPORT", "session finished without an HTTP response");
    }
    res.ok = true;
    res.error_code.clear();
    res.error.clear();
    res.status = status;
    return true;
  }
  return fail("TRANSPORT", "redirect refused: too many same-origin redirects");
}

}  // namespace

std::unique_ptr<DecisionHttpTransport> make_default_decision_http_transport() {
  return std::make_unique<CurlJevTransport>();
}

}  // namespace bt
