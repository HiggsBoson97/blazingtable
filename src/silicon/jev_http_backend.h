#pragma once

/// macOS NSURLSession transport for the TypeSafe Jev POST /v1/decisions backend.
///
/// One ephemeral session per request: no cookie jar, no disk cache, no credential store,
/// strict per-request timeout, a 4 MiB response cap, and redirects refused unless the target
/// keeps both host and scheme so an Authorization header can never travel to another host.

#include <cstddef>
#include <string>

#include "core/decision_backend.h"

namespace bt {

class JevHttpSessionTransport final : public DecisionHttpTransport {
 public:
  JevHttpSessionTransport() = default;
  ~JevHttpSessionTransport() override = default;
  /// Synchronous POST. res.ok is true only when an HTTP response of any status arrived;
  /// transport failures fill res.error_code ("TIMEOUT" | "TOO_LARGE" | "URL" | "TRANSPORT").
  bool post(const HttpTransportRequest& req, HttpTransportResponse& res) override;
};

}  // namespace bt
