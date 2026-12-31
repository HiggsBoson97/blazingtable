#!/usr/bin/env python3
"""P28-B5b — Linux libcurl Jev transport, fail-loud CoreML stubs and portable model/residency.

Compiles ONE portable C++20 probe straight against the Linux silicon translation units
(jev_http_backend_linux.cpp, stub_coreml_linux.cpp, model_manager_linux.cpp,
ai_residency_linux.cpp) plus core/decision_backend.cpp and platform/platform_compat.cpp,
with zero Apple framework and zero core archive, and drives it live on the host:

  * a loopback mock Jev server answers POST /v1/decisions for a noul/score/choice request
    and the real HttpJevDecisionBackend decodes it through the libcurl transport;
  * the transport honours bearer auth, propagates HTTP 500 verbatim, maps timeout to TIMEOUT,
    enforces max_response_bytes on both the announced Content-Length and the streamed body
    (TOO_LARGE), refuses a cross-host redirect without a second request and redacts the
    bearer token out of every failure text;
  * every CoreML/AI entry point (Ansel, SCUNet, RealPLKSR, SAM 3.1, BiRefNet, residency,
    MLX decisional helper) fails loud with [MODEL_NOT_INSTALLED] and leaves its output buffer
    untouched — zero fake pixels, zero zero-filled masks, zero banned fallback models;
  * ModelManager keeps the canonical catalog, the pinned hs-decide-1-flash digests, the
    manifest verification and the --dry-run install plan, while a CoreML .mlmodelc bundle is
    reported unavailable on Linux and a real install refuses with a typed code;
  * AiResidency reports a real RSS through bt::platform and refuses acquire loudly.

The offline path runs the whole probe on the host (macOS regression + portable C++20 proof).
--live-linux syncs a minimal snapshot to a Linux host, compiles and runs the same probe there,
checks ldd for forbidden libraries, and probes the live Jev health endpoint honestly.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = Path(tempfile.gettempdir()) / "bt_p28b_b5b_linux_silicon"
PASS, FAIL = 0, 0

LOCAL_PATHS = ("/" + "Users/", "/" + "Volumes/")
BANNED_MODELS = ("depth anything", "depth_anything", "lfm3-1.7b", "clip-vit", "openai/clip",
                 "vit-base", "vit-large")
APPLE_HEADERS = ("Foundation", "Metal", "CoreGraphics", "CoreImage", "ImageIO", "Vision",
                 "Accelerate", "UniformTypeIdentifiers", "CoreML", "CoreVideo", "CommonCrypto",
                 "simd/", "mach-o/dyld", "mach/mach", "compression.h")
FORBIDDEN_LINUX = ("libgtk", "libgdk", "libcairo", "libpango", "libglib", "libX11", "libGL",
                   "libOpenGL", "libOpenCL", "libonnx", "liblensfun", "libgphoto",
                   "libflickcurl", "libcolord", "libraw.so", "liblcms", "libpng",
                   "libMetalFX", "libCoreML", "libFoundation")
FORBIDDEN_MAC = ("libgtk", "libgdk", "libcairo", "libpango", "libglib", "libX11", "libGL",
                 "libOpenGL", "libOpenCL", "libonnx", "liblensfun", "libgphoto",
                 "libflickcurl", "libcolord", "libraw", "liblcms", "libpng")

LINUX_TUS = ("src/silicon/jev_http_backend_linux.cpp",
             "src/silicon/stub_coreml_linux.cpp",
             "src/silicon/model_manager_linux.cpp",
             "src/silicon/ai_residency_linux.cpp")
PROBE_DEPS = ("src/core/decision_backend.cpp",
              "src/platform/platform_compat.cpp")

TEST_TOKEN = "bt-b5b-test-token"
ECHO_SECRET = "bt-b5b-echo-secret"

SIMD_STUB = '''#pragma once
/// EXT: stand-in for the Apple SDK header <simd/simd.h>. src/core/types.h still routes
/// EXT: through src/metal/gpu_uniforms.h, which includes it unconditionally; that header is
/// EXT: outside P28-B5b ownership, and gpu_uniforms_portable.h already carries its own
/// EXT: portable vector types. Nothing from this file is used by the Linux silicon probe.
'''


def check(name: str, ok: bool, detail: str = "") -> None:
    global PASS, FAIL
    if ok:
        PASS += 1
        print(f"[PASS] {name}", flush=True)
    else:
        FAIL += 1
        print(f"[FAIL] {name}" + (f": {detail}" if detail else ""), flush=True)


def read(rel: str) -> str:
    return (ROOT / rel).read_text(encoding="utf-8")


PROBE_SRC = r'''
#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include <atomic>
#include <cerrno>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "core/decision_backend.h"
#include "platform/platform_compat.h"
#include "silicon/ai_residency.h"
#include "silicon/ane_engine.h"
#include "silicon/decisional_engine.h"
#include "silicon/model_manager.h"
#include "silicon/neural_denoise_sr.h"
#include "silicon/sam31_mask_engine.h"

namespace {

const char* kTestToken = "bt-b5b-test-token";
const char* kEchoSecret = "bt-b5b-echo-secret";

std::string lower(std::string s) {
  for (char& c : s) {
    if (c >= 'A' && c <= 'Z') c = char(c - 'A' + 'a');
  }
  return s;
}

std::string trim(const std::string& s) {
  size_t a = 0;
  size_t b = s.size();
  while (a < b && (s[a] == ' ' || s[a] == '\t' || s[a] == '\r' || s[a] == '\n')) ++a;
  while (b > a && (s[b - 1] == ' ' || s[b - 1] == '\t' || s[b - 1] == '\r' || s[b - 1] == '\n')) --b;
  return s.substr(a, b - a);
}

std::string jstr(const std::string& s) {
  std::string out = "\"";
  for (unsigned char c : s) {
    switch (c) {
      case '"': out += "\\\""; break;
      case '\\': out += "\\\\"; break;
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
    }
  }
  out.push_back('"');
  return out;
}

/// Flat JSON writer: the probe prints ONE object and Python asserts on its fields.
class Fields {
 public:
  void add(const std::string& key, const std::string& value) { rows_.emplace_back(key, value); }
  void add_bool(const std::string& key, bool value) { add(key, value ? "true" : "false"); }
  void add_num(const std::string& key, double value) {
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.6f", value);
    add(key, buf);
  }
  void add_int(const std::string& key, long long value) { add(key, std::to_string(value)); }
  void add_str(const std::string& key, const std::string& value) { add(key, jstr(value)); }
  void add_raw(const std::string& key, const std::string& value) { add(key, value); }
  std::string json() const {
    std::string out = "{";
    for (size_t i = 0; i < rows_.size(); ++i) {
      if (i) out += ",";
      out += jstr(rows_[i].first) + ":" + rows_[i].second;
    }
    out += "}";
    return out;
  }

 private:
  std::vector<std::pair<std::string, std::string>> rows_;
};

std::string answers_body() {
  return "{\"model\":\"jev-latest\",\"checkpoint_commit\":\"209dd164\","
         "\"usage\":{\"prompt_tokens\":11,\"completion_tokens\":3},\"latency_ms\":12.5,"
         "\"answers\":{"
         "\"keep\":{\"noul\":0.91},"
         "\"quality\":{\"score\":8.5,\"confidence\":0.8,\"probabilities\":[0.05,0.95]},"
         "\"crop\":{\"choice\":\"16x9\",\"confidence\":0.7,"
         "\"probabilities\":{\"16x9\":0.7,\"none\":0.3}}}}";
}

struct MockState {
  std::mutex mu;
  std::vector<std::string> paths;
  std::string last_auth;
  std::string last_content_type;
  std::string last_body;
  int steal_hits = 0;
  int decisions_hits = 0;
};

void send_all(int fd, const std::string& data) {
  size_t sent = 0;
  while (sent < data.size()) {
    const ssize_t n = ::send(fd, data.data() + sent, data.size() - sent, 0);
    if (n <= 0) return;
    sent += size_t(n);
  }
}

void respond(int fd, int status, const std::string& reason, const std::string& body,
             const std::string& extra_headers = "") {
  const std::string head = "HTTP/1.1 " + std::to_string(status) + " " + reason + "\r\n" +
                           "Content-Type: application/json\r\n" + extra_headers +
                           "Content-Length: " + std::to_string(body.size()) +
                           "\r\nConnection: close\r\n\r\n";
  send_all(fd, head + body);
}

/// Minimal loopback HTTP server, one detached thread per connection.
class MockServer {
 public:
  MockServer() : state_(std::make_shared<MockState>()) {}
  ~MockServer() { stop(); }

  bool start() {
    listen_fd_ = ::socket(AF_INET, SOCK_STREAM, 0);
    if (listen_fd_ < 0) return false;
    int yes = 1;
    ::setsockopt(listen_fd_, SOL_SOCKET, SO_REUSEADDR, &yes, sizeof(yes));
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    addr.sin_port = 0;
    if (::bind(listen_fd_, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) return false;
    socklen_t len = sizeof(addr);
    if (::getsockname(listen_fd_, reinterpret_cast<sockaddr*>(&addr), &len) != 0) return false;
    port_ = ntohs(addr.sin_port);
    if (::listen(listen_fd_, 32) != 0) return false;
    thread_ = std::thread([this] { accept_loop(); });
    return true;
  }

  void stop() {
    if (listen_fd_ >= 0) {
      ::shutdown(listen_fd_, SHUT_RDWR);
      ::close(listen_fd_);
      listen_fd_ = -1;
    }
    if (thread_.joinable()) thread_.join();
  }

  uint16_t port() const { return port_; }
  std::shared_ptr<MockState> state() const { return state_; }

 private:
  void accept_loop() {
    for (;;) {
      sockaddr_in peer{};
      socklen_t plen = sizeof(peer);
      const int fd = ::accept(listen_fd_, reinterpret_cast<sockaddr*>(&peer), &plen);
      if (fd < 0) {
        if (errno == EINTR) continue;
        return;
      }
      std::thread([this, fd] { handle(fd); }).detach();
    }
  }

  void handle(int fd) {
    std::string raw;
    char buf[4096];
    size_t header_end = std::string::npos;
    while (header_end == std::string::npos) {
      const ssize_t got = ::recv(fd, buf, sizeof(buf), 0);
      if (got <= 0) {
        ::close(fd);
        return;
      }
      raw.append(buf, size_t(got));
      header_end = raw.find("\r\n\r\n");
      if (raw.size() > (1u << 20)) break;
    }
    if (header_end == std::string::npos) {
      ::close(fd);
      return;
    }
    const std::string head = raw.substr(0, header_end);
    std::string body = raw.substr(header_end + 4);
    std::istringstream hs(head);
    std::string request_line;
    std::getline(hs, request_line);
    std::string method;
    std::string path;
    {
      std::istringstream ls(request_line);
      ls >> method >> path;
    }
    const size_t query = path.find('?');
    if (query != std::string::npos) path = path.substr(0, query);
    std::map<std::string, std::string> headers;
    std::string line;
    while (std::getline(hs, line)) {
      if (!line.empty() && line.back() == '\r') line.pop_back();
      const size_t colon = line.find(':');
      if (colon == std::string::npos) continue;
      headers[lower(trim(line.substr(0, colon)))] = trim(line.substr(colon + 1));
    }
    size_t content_length = 0;
    if (headers.count("content-length") != 0) {
      content_length = size_t(std::strtoul(headers["content-length"].c_str(), nullptr, 10));
    }
    while (body.size() < content_length) {
      const ssize_t got = ::recv(fd, buf, sizeof(buf), 0);
      if (got <= 0) break;
      body.append(buf, size_t(got));
    }
    {
      std::lock_guard<std::mutex> lock(state_->mu);
      state_->paths.push_back(path);
      state_->last_auth = headers["authorization"];
      state_->last_content_type = headers["content-type"];
      state_->last_body = body;
      if (path == "/v1/decisions") ++state_->decisions_hits;
      if (path == "/steal") ++state_->steal_hits;
    }
    const std::string auth = headers["authorization"];

    if (path == "/v1/decisions") {
      respond(fd, 200, "OK", answers_body());
    } else if (path == "/v1/bad") {
      respond(fd, 500, "Internal Server Error", "{\"error\":\"upstream exploded\"}");
    } else if (path == "/v1/echo500") {
      respond(fd, 500, "Internal Server Error", "{\"error\":\"rejected credential " + auth + "\"}");
    } else if (path == "/v1/slow") {
      std::this_thread::sleep_for(std::chrono::milliseconds(2000));
      respond(fd, 200, "OK", answers_body());
    } else if (path == "/v1/bigannounced") {
      send_all(fd, "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: 5000000\r\n"
                   "Connection: close\r\n\r\n{\"pad\":\"");
    } else if (path == "/v1/bigstream") {
      // WHY: no Content-Length at all, so only the incremental write-callback cap can stop it.
      send_all(fd, "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nConnection: close\r\n\r\n"
                   "{\"pad\":\"");
      const std::string block(64 * 1024, 'x');
      for (int i = 0; i < 48; ++i) {
        if (::send(fd, block.data(), block.size(), 0) <= 0) break;
      }
      send_all(fd, "\"}");
    } else if (path == "/v1/redirect_cross") {
      respond(fd, 302, "Found", "{}",
              "Location: http://localhost:" + std::to_string(port_) + "/steal\r\n");
    } else if (path == "/v1/redirect_same") {
      respond(fd, 302, "Found", "{}", "Location: /v1/decisions\r\n");
    } else if (path == "/steal") {
      respond(fd, 200, "OK", "{\"stolen\":true}");
    } else {
      respond(fd, 404, "Not Found", "{\"error\":\"no such path\"}");
    }
    ::close(fd);
  }

  int listen_fd_ = -1;
  uint16_t port_ = 0;
  std::thread thread_;
  std::shared_ptr<MockState> state_;
};

bt::DecisionRequest decision_request() {
  bt::DecisionRequest req;
  req.state_json = "{\"photo\":\"a.dng\",\"iso\":400}";
  bt::DecisionQuestion keep;
  keep.id = "keep";
  keep.kind = bt::DecisionKind::Noul;
  keep.instructions = "Should this frame be kept?";
  keep.options = {"false", "true"};
  keep.descriptions = {"blurred", "sharp"};
  bt::DecisionQuestion quality;
  quality.id = "quality";
  quality.kind = bt::DecisionKind::Score;
  quality.instructions = "Rate the frame";
  quality.options = {"0", "1"};
  quality.descriptions = {"reject", "portfolio"};
  bt::DecisionQuestion crop;
  crop.id = "crop";
  crop.kind = bt::DecisionKind::Choice;
  crop.instructions = "Pick a crop";
  crop.options = {"16x9", "none"};
  crop.descriptions = {"widescreen", "keep the frame"};
  req.questions = {keep, quality, crop};
  return req;
}

bt::DecisionBackendConfig jev_config(const std::string& endpoint, const std::string& token) {
  bt::DecisionBackendConfig cfg;
  cfg.backend = bt::kDecisionBackendJevHttp;
  cfg.endpoint = endpoint;
  cfg.model = bt::kDefaultJevModel;
  cfg.api_key = token;
  cfg.timeout_ms = 5000;
  return cfg;
}

/// Live probe: one real POST /v1/decisions against a configured endpoint, reported honestly.
/// WHY: the distant endpoint may not implement the Jev wire schema at all, so the raw HTTP
/// WHY: status and the decode outcome are reported side by side and never invented.
int live_probe(const std::string& url) {
  Fields f;
  bt::DecisionRequest req = decision_request();
  bt::DecisionBackendConfig cfg = jev_config(url, "");
  cfg.timeout_ms = 8000;
  std::string cfg_err;
  auto backend = bt::make_decision_backend(cfg, cfg_err);
  f.add_str("backend_kind", backend ? backend->backend_kind() : std::string("null"));
  f.add_str("make_err", cfg_err);
  std::string wire_err;
  std::string wire;
  if (auto* http = dynamic_cast<bt::HttpJevDecisionBackend*>(backend.get())) {
    wire = http->request_json(req, wire_err);
  }
  f.add_str("wire_err", wire_err);
  f.add_bool("wire_built", !wire.empty());
  auto transport = bt::make_default_decision_http_transport();
  bt::HttpTransportRequest treq;
  treq.url = url;
  treq.body = wire;
  treq.timeout_ms = 8000;
  treq.max_response_bytes = bt::kMaxJevResponseBytes;
  bt::HttpTransportResponse tres;
  f.add_bool("posted", transport->post(treq, tres));
  f.add_int("status", tres.status);
  f.add_str("error_code", tres.error_code);
  f.add_str("error", tres.error);
  f.add_str("body_excerpt", tres.body.substr(0, 400));
  bt::DecisionOutcome out;
  f.add_bool("infer_ok", backend ? backend->infer(req, out) : false);
  f.add_str("infer_code", out.code);
  f.add_str("infer_err", out.err);
  std::printf("%s\n", f.json().c_str());
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  // WHY: the mock server keeps writing after the transport aborts an over-cap response, and a
  // WHY: default SIGPIPE would kill the probe instead of letting it report TOO_LARGE.
  std::signal(SIGPIPE, SIG_IGN);
  if (argc > 2 && std::string(argv[1]) == "--live") return live_probe(argv[2]);
  namespace fs = std::filesystem;
  const std::string python_hint = argc > 1 ? argv[1] : "";
  Fields f;

  MockServer server;
  const bool server_ok = server.start();
  f.add_bool("mock_server_started", server_ok);
  if (!server_ok) {
    std::printf("%s\n", f.json().c_str());
    return 1;
  }
  const std::string base = "http://127.0.0.1:" + std::to_string(server.port());
  const std::string tmp_root =
      (fs::temp_directory_path() / ("bt_b5b_" + std::to_string(long(::getpid())))).string();
  fs::create_directories(tmp_root);

  // ---- A: the real Jev backend over the libcurl transport -------------------------------
  bt::DecisionBackendConfig good = jev_config(base + "/v1/decisions", kTestToken);
  std::string cfg_err;
  f.add_bool("cfg_valid", bt::validate_decision_backend_config(good, cfg_err));
  f.add_str("cfg_err", cfg_err);

  auto backend = bt::make_decision_backend(good, cfg_err);
  f.add_bool("backend_created", backend != nullptr);
  f.add_str("backend_kind", backend ? backend->backend_kind() : std::string());
  bt::DecisionRequest req = decision_request();
  bt::DecisionOutcome out;
  const bool infer_ok = backend ? backend->infer(req, out) : false;
  f.add_bool("infer_ok", infer_ok);
  f.add_str("infer_code", out.code);
  f.add_str("infer_err", out.err);
  f.add_str("infer_route", out.log.route);
  f.add_int("infer_answer_count", (long long)out.log.answers.size());
  f.add_int("infer_input_tokens", (long long)out.log.input_tokens);
  if (out.log.answers.size() == 3) {
    f.add_num("infer_noul", out.log.answers[0].noul);
    f.add_str("infer_noul_route", out.log.answers[0].route.route);
    f.add_num("infer_score", out.log.answers[1].score);
    f.add_str("infer_choice", out.log.answers[2].choice);
  }
  {
    std::lock_guard<std::mutex> lock(server.state()->mu);
    f.add_bool("server_saw_bearer",
               server.state()->last_auth == std::string("Bearer ") + kTestToken);
    f.add_str("server_saw_content_type", server.state()->last_content_type);
    const std::string& body = server.state()->last_body;
    f.add_bool("server_saw_body_model", body.find("\"model\":\"jev-latest\"") != std::string::npos);
    f.add_bool("server_saw_body_questions",
               body.find("\"keep\":{\"type\":\"noul\"") != std::string::npos &&
                   body.find("\"quality\":{\"type\":\"score\"") != std::string::npos &&
                   body.find("\"crop\":{\"type\":\"choice\"") != std::string::npos);
  }

  // ---- B: transport invariants ----------------------------------------------------------
  auto transport = bt::make_default_decision_http_transport();
  f.add_bool("default_transport_nonnull", transport != nullptr);
  bt::HttpTransportRequest treq;
  bt::HttpTransportResponse tres;
  treq.url = base + "/v1/decisions";
  treq.bearer_token = kTestToken;
  treq.body = "{\"probe\":true}";
  treq.timeout_ms = 5000;
  treq.max_response_bytes = bt::kMaxJevResponseBytes;
  f.add_bool("raw_post_ok", transport->post(treq, tres));
  f.add_int("raw_status", tres.status);
  f.add_bool("raw_body_has_answers", tres.body.find("\"answers\"") != std::string::npos);
  f.add_str("raw_error_code", tres.error_code);

  tres = bt::HttpTransportResponse{};
  treq.url = base + "/v1/bad";
  transport->post(treq, tres);
  f.add_bool("raw_500_ok", tres.ok);
  f.add_int("raw_500_status", tres.status);
  f.add_str("raw_500_body", tres.body);
  {
    auto bad = bt::make_decision_backend(jev_config(base + "/v1/bad", kTestToken), cfg_err);
    bt::DecisionOutcome o;
    f.add_bool("backend_500_ok", bad ? bad->infer(req, o) : false);
    f.add_str("backend_500_code", o.code);
    f.add_str("backend_500_err", o.err);
  }

  tres = bt::HttpTransportResponse{};
  treq.url = base + "/v1/slow";
  treq.timeout_ms = 300;
  transport->post(treq, tres);
  f.add_bool("raw_timeout_ok", tres.ok);
  f.add_str("raw_timeout_code", tres.error_code);
  f.add_str("raw_timeout_err", tres.error);
  f.add_bool("raw_timeout_body_empty", tres.body.empty());
  {
    bt::DecisionBackendConfig tcfg = jev_config(base + "/v1/slow", kTestToken);
    tcfg.timeout_ms = 300;
    auto slow = bt::make_decision_backend(tcfg, cfg_err);
    bt::DecisionOutcome o;
    f.add_bool("backend_timeout_ok", slow ? slow->infer(req, o) : false);
    f.add_str("backend_timeout_code", o.code);
    f.add_str("backend_timeout_err", o.err);
  }

  treq.timeout_ms = 5000;
  treq.max_response_bytes = 65536;
  tres = bt::HttpTransportResponse{};
  treq.url = base + "/v1/bigannounced";
  transport->post(treq, tres);
  f.add_str("raw_too_large_announced_code", tres.error_code);
  f.add_bool("raw_too_large_announced_body_empty", tres.body.empty());
  f.add_str("raw_too_large_announced_err", tres.error);
  tres = bt::HttpTransportResponse{};
  treq.url = base + "/v1/bigstream";
  transport->post(treq, tres);
  f.add_str("raw_too_large_streamed_code", tres.error_code);
  f.add_int("raw_too_large_streamed_body_len", (long long)tres.body.size());

  treq.max_response_bytes = bt::kMaxJevResponseBytes;
  tres = bt::HttpTransportResponse{};
  treq.url = base + "/v1/redirect_cross";
  transport->post(treq, tres);
  f.add_bool("raw_redirect_cross_ok", tres.ok);
  f.add_str("raw_redirect_cross_code", tres.error_code);
  f.add_str("raw_redirect_cross_err", tres.error);
  {
    std::lock_guard<std::mutex> lock(server.state()->mu);
    f.add_int("steal_hits_after_cross_redirect", server.state()->steal_hits);
  }

  tres = bt::HttpTransportResponse{};
  treq.url = base + "/v1/redirect_same";
  f.add_bool("raw_redirect_same_ok", transport->post(treq, tres));
  f.add_int("raw_redirect_same_status", tres.status);
  f.add_bool("raw_redirect_same_body_has_answers",
             tres.body.find("\"answers\"") != std::string::npos);

  tres = bt::HttpTransportResponse{};
  treq.url = "ftp://example.invalid/v1/decisions";
  transport->post(treq, tres);
  f.add_str("raw_bad_scheme_code", tres.error_code);
  tres = bt::HttpTransportResponse{};
  treq.url = "not a url";
  transport->post(treq, tres);
  f.add_str("raw_garbage_url_code", tres.error_code);

  // WHY: the token "connect" is a substring of libcurl's own connect-failure text, so a
  // WHY: redaction that actually runs must replace it with the <redacted> placeholder.
  tres = bt::HttpTransportResponse{};
  treq.url = "http://127.0.0.1:1/v1/decisions";
  treq.bearer_token = "connect";
  treq.timeout_ms = 2000;
  transport->post(treq, tres);
  f.add_str("raw_redact_code", tres.error_code);
  f.add_str("raw_redact_err", tres.error);
  f.add_bool("raw_redact_placeholder", tres.error.find("<redacted>") != std::string::npos);
  f.add_bool("raw_redact_leaks", tres.error.find("connect") != std::string::npos);

  {
    auto echo = bt::make_decision_backend(jev_config(base + "/v1/echo500", kEchoSecret), cfg_err);
    bt::DecisionOutcome o;
    f.add_bool("echo_500_ok", echo ? echo->infer(req, o) : false);
    f.add_str("echo_500_code", o.code);
    f.add_str("echo_500_err", o.err);
    f.add_bool("echo_500_placeholder", o.err.find("<redacted>") != std::string::npos);
    f.add_bool("echo_500_leaks", o.err.find(kEchoSecret) != std::string::npos);
  }

  // ---- C: environment-driven factory, banned model, scrub pause gate --------------------
  ::setenv("BLAZINGTABLE_DECIDE_BACKEND", "jev_http", 1);
  ::setenv("BLAZINGTABLE_DECIDE_ENDPOINT", (base + "/v1/decisions").c_str(), 1);
  ::setenv("BLAZINGTABLE_DECIDE_MODEL", "jev-latest", 1);
  ::setenv("BLAZINGTABLE_DECIDE_API_KEY", kTestToken, 1);
  ::setenv("BLAZINGTABLE_DECIDE_TIMEOUT_MS", "5000", 1);
  const bt::DecisionBackendConfig env_cfg = bt::decision_backend_config_from_env();
  f.add_bool("env_cfg_ok", env_cfg.ok());
  f.add_str("env_cfg_error", env_cfg.error);
  std::string env_err;
  auto env_backend = bt::make_decision_backend(env_cfg, env_err);
  f.add_str("env_backend_kind", env_backend ? env_backend->backend_kind() : std::string("null"));
  bt::DecisionOutcome env_out;
  f.add_bool("env_backend_infer_ok", env_backend ? env_backend->infer(req, env_out) : false);
  f.add_str("env_backend_err", env_out.err);

  bt::DecisionalEngine::set_interactive_scrubbing(true);
  bt::DecisionOutcome paused_out;
  f.add_bool("paused_infer_ok", env_backend ? env_backend->infer(req, paused_out) : false);
  f.add_str("paused_code", paused_out.code);
  bt::DecisionalEngine::set_interactive_scrubbing(false);

  ::setenv("BLAZINGTABLE_DECIDE_MODEL", "depth-anything-v2", 1);
  const bt::DecisionBackendConfig banned_cfg = bt::decision_backend_config_from_env();
  f.add_bool("banned_cfg_ok", banned_cfg.ok());
  f.add_str("banned_cfg_error", banned_cfg.error);
  std::string banned_err;
  auto banned_backend = bt::make_decision_backend(banned_cfg, banned_err);
  f.add_bool("banned_backend_null", banned_backend == nullptr);
  f.add_str("banned_make_err", banned_err);
  ::unsetenv("BLAZINGTABLE_DECIDE_BACKEND");
  ::unsetenv("BLAZINGTABLE_DECIDE_ENDPOINT");
  ::unsetenv("BLAZINGTABLE_DECIDE_MODEL");
  ::unsetenv("BLAZINGTABLE_DECIDE_API_KEY");
  ::unsetenv("BLAZINGTABLE_DECIDE_TIMEOUT_MS");

  // ---- D: CoreML stubs fail loud --------------------------------------------------------
  bt::NeuralDenoiseSrEngine engine;
  {
    std::vector<uint16_t> raw_in(16, 1234);
    std::vector<uint16_t> raw_out(16, 4321);
    bt::RawImageInfo raw_info;
    bt::AiRawDenoiseParams dparams;
    dparams.enabled = true;
    std::string backend_name = "stale_backend";
    double ms = -1.0;
    std::string err;
    f.add_bool("ansel_ok", engine.run_ansel_raw_denoise_u16(raw_in.data(), raw_out.data(), 4, 4,
                                                           raw_info, dparams, backend_name, ms,
                                                           err));
    f.add_str("ansel_err", err);
    f.add_str("ansel_backend", backend_name);
    f.add_num("ansel_ms", ms);
    bool untouched = true;
    for (const uint16_t v : raw_out) {
      if (v != 4321) untouched = false;
    }
    f.add_bool("ansel_buffer_untouched", untouched);
  }
  {
    std::vector<float> rgba_in(4 * 4 * 4, 0.25f);
    std::vector<float> rgba_out(4 * 4 * 4, 0.75f);
    bt::AiRgbDenoiseParams p;
    p.enabled = true;
    std::string backend_name = "stale_backend";
    double ms = -1.0;
    std::string err;
    f.add_bool("scunet_ok", engine.run_scunet_rgb_denoise_f4(rgba_in.data(), rgba_out.data(), 4, 4,
                                                           p, backend_name, ms, err));
    f.add_str("scunet_err", err);
    f.add_str("scunet_backend", backend_name);
    f.add_num("scunet_ms", ms);
    bool untouched = true;
    for (const float v : rgba_out) {
      if (v != 0.75f) untouched = false;
    }
    f.add_bool("scunet_buffer_untouched", untouched);
  }
  {
    std::vector<float> rgba_in(4 * 4 * 4, 0.25f);
    std::vector<float> rgba_out(8 * 8 * 4, 0.75f);
    bt::AiUpscaleParams p;
    p.enabled = true;
    p.scale = 2;
    std::string backend_name = "stale_backend";
    double ms = -1.0;
    std::string err;
    f.add_bool("realplksr_ok", engine.run_realplksr_upscale_f4(rgba_in.data(), rgba_out.data(), 4, 4,
                                                             p, backend_name, ms, err));
    f.add_str("realplksr_err", err);
    f.add_str("realplksr_backend", backend_name);
    bool untouched = true;
    for (const float v : rgba_out) {
      if (v != 0.75f) untouched = false;
    }
    f.add_bool("realplksr_buffer_untouched", untouched);
  }
  {
    std::string err;
    f.add_bool("prewarm_model_ok",
               bt::NeuralDenoiseSrEngine::prewarm_model("scunet_rgb_denoise", "ai_denoise", "", &err));
    f.add_str("prewarm_model_err", err);
  }
  const bt::Sam31ModelPaths sam_paths = bt::Sam31ModelPaths::from_models_root("/models/root");
  f.add_raw("sam_paths", "{" + jstr("models_root") + ":" + jstr(sam_paths.models_root) + "," +
                             jstr("image_encoder") + ":" + jstr(sam_paths.image_encoder_mlmodelc) +
                             "," + jstr("text_encoder") + ":" + jstr(sam_paths.text_encoder_mlmodelc) +
                             "," + jstr("detector") + ":" + jstr(sam_paths.detector_mlmodelc) + "," +
                             jstr("geometry_encoder") + ":" +
                             jstr(sam_paths.geometry_encoder_mlmodelc) + "," + jstr("bpe_vocab") +
                             ":" + jstr(sam_paths.bpe_vocab_gz) + "," + jstr("birefnet") + ":" +
                             jstr(sam_paths.birefnet_v2_mlmodelc) + "}");
  {
    bt::Sam31MaskEngine sampler(sam_paths);
    std::string err;
    f.add_bool("sam_validate_ok", sampler.validate_installed(err));
    f.add_str("sam_validate_err", err);
    err.clear();
    f.add_bool("sam_ensure_ok", sampler.ensure_loaded(err));
    f.add_str("sam_ensure_err", err);
    std::vector<uint8_t> pixels(4 * 4 * 4, 120);
    bt::AiMaskSpec spec;
    bt::Sam31MaskResult mres;
    err.clear();
    f.add_bool("sam_mask_ok", sampler.compute_mask_upright_u8(pixels.data(), 4, 4, 4, false, 1, 4, 4,
                                                             spec, mres, err));
    f.add_str("sam_mask_err", err);
    f.add_int("sam_mask_sensor_size", (long long)mres.sensor_mask.size());
    f.add_str("sam_mask_backend", mres.backend);
    f.add_str("sam_mask_sensor_w_field", std::to_string(mres.sensor_w));
    err.clear();
    bt::Sam31FeaturePrecomputeResult pc;
    f.add_bool("sam_precompute_ok",
               sampler.precompute_frame_features(pixels.data(), 4, 4, 4, false, 1, {spec}, pc, err));
    f.add_str("sam_precompute_err", err);
    std::string perr;
    f.add_bool("sam_prewarm_ok", bt::Sam31MaskEngine::prewarm_for_specs(sam_paths, {spec}, &perr));
    f.add_str("sam_prewarm_err", perr);
  }
  {
    const std::string png_path = tmp_root + "/mask16.png";
    const std::string overlay_path = tmp_root + "/overlay.png";
    std::vector<float> mask(16, 0.5f);
    std::vector<uint8_t> bgra(4 * 4 * 4, 255);
    std::string err;
    f.add_bool("export_png_ok", bt::export_mask_png16(png_path, mask.data(), 4, 4, err));
    f.add_str("export_png_err", err);
    f.add_bool("export_png_written", fs::exists(png_path));
    err.clear();
    f.add_bool("export_png_invalid_ok", bt::export_mask_png16(png_path, nullptr, 4, 4, err));
    f.add_str("export_png_invalid_err", err);
    err.clear();
    f.add_bool("export_overlay_ok",
               bt::export_mask_overlay_image(overlay_path, bgra.data(), 4, 4, mask.data(), 4, 4, err));
    f.add_str("export_overlay_err", err);
    f.add_bool("export_overlay_written", fs::exists(overlay_path));
  }
  // ---- E: decisional engine surface on Linux --------------------------------------------
  {
    bt::DecisionalEngine& de = bt::DecisionalEngine::shared();
    std::string err;
    f.add_bool("engine_start_ok", de.start(bt::DecisionalEngine::config_from_env(), err));
    f.add_str("engine_start_err", err);
    bt::DecisionOutcome dout;
    f.add_bool("engine_infer_ok", de.infer(req, dout));
    f.add_str("engine_infer_code", dout.code);
    f.add_str("engine_infer_err", dout.err);
    f.add_bool("engine_running", de.running());
    f.add_str("engine_status_json", de.status_json());
    f.add_str("engine_status_light", de.status_light_json());
  }

  // ---- F: model manager ---------------------------------------------------------------
  {
    std::vector<std::string> ids;
    for (const auto& m : bt::ModelManager::canonical_models()) ids.push_back(m.id);
    std::string ids_json = "[";
    for (size_t i = 0; i < ids.size(); ++i) {
      if (i) ids_json += ",";
      ids_json += jstr(ids[i]);
    }
    ids_json += "]";
    f.add_raw("canonical_ids", ids_json);
    f.add_int("canonical_count", (long long)ids.size());
    f.add_str("canonical_task_sam31",
              bt::ModelManager::find_canonical_model("sam31") != nullptr
                  ? bt::ModelManager::find_canonical_model("sam31")->task
                  : std::string());
    f.add_bool("canonical_unknown_null",
               bt::ModelManager::find_canonical_model("not-a-model") == nullptr);
  }
  {
    const char* home_before = std::getenv("HOME");
    const std::string saved_home = home_before != nullptr ? home_before : "";
    ::setenv("BLAZINGTABLE_MODELS", (tmp_root + "/models").c_str(), 1);
    f.add_str("models_dir_env", bt::ModelManager::default_models_dir());
    ::unsetenv("BLAZINGTABLE_MODELS");
    ::setenv("HOME", tmp_root.c_str(), 1);
    f.add_str("models_dir_home", bt::ModelManager::default_models_dir());
    ::setenv("HOME", saved_home.c_str(), 1);
    f.add_str("mlx_python_explicit", bt::ModelManager::resolve_mlx_python(python_hint, ""));
    f.add_str("mlx_venv_dir_env", bt::ModelManager::mlx_venv_dir(""));
    f.add_int("mlx_runtime_module_count", (long long)bt::ModelManager::mlx_runtime_modules().size());
  }
  {
    const std::string abc = tmp_root + "/abc.txt";
    {
      std::ofstream ofs(abc, std::ios::binary | std::ios::trunc);
      ofs << "abc";
    }
    std::string hex;
    std::string err;
    f.add_bool("sha256_ok", bt::ModelManager::sha256_file(abc, hex, err));
    f.add_str("sha256_abc", hex);
    f.add_str("sha256_err", err);
    std::string missing_hex;
    std::string missing_err;
    f.add_bool("sha256_missing_ok",
               bt::ModelManager::sha256_file(tmp_root + "/nope.bin", missing_hex, missing_err));
    f.add_str("sha256_missing_err", missing_err);
  }
  const std::string mroot = tmp_root + "/models";
  {
    const std::string decide_dir = mroot + "/hs-decide-1-flash";
    fs::create_directories(decide_dir);
    {
      std::ofstream ofs(decide_dir + "/model.safetensors", std::ios::binary | std::ios::trunc);
      ofs << "not the pinned checkpoint";
    }
    const bt::ModelVerifyReport vrep =
        bt::ModelManager::verify_models("hs-decide-1-flash", mroot);
    f.add_bool("decide_verify_ok", vrep.ok);
    f.add_str("decide_verify_err", vrep.error);
    bool mismatch = false;
    bool documented_issue = false;
    std::vector<std::string> missing_files;
    for (const auto& m : vrep.models) {
      for (const auto& issue : m.issues) {
        if (issue.find("SHA256 mismatch on model.safetensors") != std::string::npos) mismatch = true;
        if (issue.find("SHA256 mismatch") != std::string::npos) documented_issue = true;
      }
      missing_files = m.missing_files;
    }
    f.add_bool("decide_verify_mismatch", mismatch);
    f.add_bool("decide_verify_has_issue", documented_issue);
    f.add_int("decide_verify_missing_count", (long long)missing_files.size());
    const bt::ModelVerifyReport unknown = bt::ModelManager::verify_models("nope", mroot);
    f.add_bool("verify_unknown_ok", unknown.ok);
    f.add_str("verify_unknown_err", unknown.error);
  }
  {
    // WHY: a complete-looking CoreML bundle proves the Linux build reports it unavailable with
    // WHY: the exact reason instead of pretending the model could execute.
    const std::string sam = mroot + "/sam31";
    for (const char* name : {"SAM3.1_ImageEncoder_FP16.mlmodelc", "SAM3.1_TextEncoder_FP16.mlmodelc",
                             "SAM3.1_Detector_FP16.mlmodelc"}) {
      const std::string dir = sam + "/" + name;
      fs::create_directories(dir + "/weights");
      for (const std::string rel : {std::string("coremldata.bin"), std::string("metadata.json"),
                                    std::string("weights/weight.bin")}) {
        std::ofstream ofs(dir + "/" + rel, std::ios::binary | std::ios::trunc);
        ofs << "bundle-bytes";
      }
    }
    {
      std::ofstream ofs(sam + "/LICENSE", std::ios::binary | std::ios::trunc);
      ofs << "SAM License";
    }
    {
      std::ofstream ofs(sam + "/bpe_simple_vocab_16e6.txt.gz", std::ios::binary | std::ios::trunc);
      ofs << "not the real vocab";
    }
    const bt::ModelListReport lrep = bt::ModelManager::list_models(mroot);
    bool sam_installed = true;
    bool linux_issue = false;
    std::string sam_bundle_issues;
    for (const auto& m : lrep.models) {
      if (m.id != "sam31") continue;
      sam_installed = m.installed;
      for (const auto& issue : m.issues) {
        if (issue.find("cannot execute on this Linux build") != std::string::npos) linux_issue = true;
        if (sam_bundle_issues.empty()) sam_bundle_issues = issue;
      }
    }
    f.add_bool("sam31_list_installed", sam_installed);
    f.add_bool("sam31_list_linux_issue", linux_issue);
    f.add_str("sam31_list_first_issue", sam_bundle_issues);
    std::string berr;
    bt::ModelBundlePaths bundle;
    f.add_bool("bundle_sam31_ok",
               bt::ModelManager::resolve_model_bundle("sam31", "ai_mask", bundle, berr, mroot));
    f.add_str("bundle_sam31_err", berr);
    std::string path_err;
    std::string out_path;
    f.add_bool("compiled_unknown_ok",
               bt::ModelManager::resolve_compiled_model("nope", out_path, path_err, mroot));
    f.add_str("compiled_unknown_err", path_err);
    f.add_str("list_json", bt::format_models_list_json(mroot, ""));
    ::setenv("BLAZINGTABLE_MODELS", mroot.c_str(), 1);
    f.add_str("models_json", bt::list_ai_models_json());
    ::unsetenv("BLAZINGTABLE_MODELS");
  }
  {
    bt::ModelInstallOptions opts;
    opts.dir_override = mroot;
    opts.dry_run = true;
    bt::ModelInstallReport irep;
    f.add_bool("install_dry_run_ok", bt::ModelManager::install_models("all", opts, irep));
    f.add_int("install_dry_run_planned", (long long)irep.planned.size());
    bool has_download = false;
    bool has_manifest = false;
    for (const auto& line : irep.planned) {
      if (line.find("would download") != std::string::npos) has_download = true;
      if (line.find("would write manifest") != std::string::npos) has_manifest = true;
    }
    f.add_bool("install_dry_run_has_download", has_download);
    f.add_bool("install_dry_run_has_manifest", has_manifest);
    f.add_bool("install_dry_run_no_network",
               irep.log.find("dry-run: no network, no disk writes") != std::string::npos);
    opts.dry_run = false;
    bt::ModelInstallReport rrep;
    f.add_bool("install_real_ok", bt::ModelManager::install_models("all", opts, rrep));
    f.add_str("install_real_err", rrep.error);
  }
  {
    std::vector<std::string> missing;
    std::string err;
    f.add_bool("mlx_probe_empty_ok", bt::ModelManager::probe_mlx_runtime("", missing, err));
    f.add_str("mlx_probe_empty_err", err);
    missing.clear();
    err.clear();
    f.add_bool("mlx_probe_absent_ok",
               bt::ModelManager::probe_mlx_runtime(tmp_root + "/no-such-python", missing, err));
    f.add_str("mlx_probe_absent_err", err);
    if (!python_hint.empty()) {
      missing.clear();
      err.clear();
      f.add_bool("mlx_probe_python_ok",
                 bt::ModelManager::probe_mlx_runtime(python_hint, missing, err));
      f.add_str("mlx_probe_python_err", err);
      f.add_int("mlx_probe_python_missing", (long long)missing.size());
    }
  }

  // ---- G: AI residency ----------------------------------------------------------------
  {
    f.add_num("rss_mb", bt::AiResidency::rss_mb());
    f.add_num("peak_rss_mb", bt::AiResidency::peak_rss_mb());
    bt::AiModelSpec spec;
    spec.model_id = "sam31_image_encoder";
    spec.task = "ai_mask";
    spec.path = mroot + "/sam31/SAM3.1_ImageEncoder_FP16.mlmodelc";
    bt::AiModelLease lease;
    std::string err;
    f.add_bool("residency_acquire_ok", bt::AiResidency::acquire(spec, lease, err));
    f.add_str("residency_acquire_err", err);
    f.add_bool("residency_lease_empty", !lease && lease.model() == nullptr);
    bt::AiResidency::set_limits(1024, 30);
    const bt::AiResidency::Limits lim = bt::AiResidency::limits();
    f.add_int("residency_limit_budget_mb", (long long)lim.budget_mb);
    f.add_int("residency_limit_idle_sec", (long long)lim.idle_sec);
    const bt::AiResidency::Stats st = bt::AiResidency::stats();
    f.add_num("residency_stats_rss_mb", st.rss_mb);
    f.add_num("residency_stats_peak_rss_mb", st.peak_rss_mb);
    f.add_int("residency_stats_resident_models", (long long)st.resident_models);
    f.add_int("residency_stats_budget_bytes", (long long)st.budget_bytes);
    f.add_int("residency_stats_misses", (long long)st.misses);
    f.add_bool("residency_stats_over_budget", st.over_budget);
    f.add_int("residency_evict", (long long)bt::AiResidency::evict(""));
    f.add_int("residency_reap", (long long)bt::AiResidency::reap_idle());
    f.add_str("residency_stats_json", bt::ai_cache_stats_json(true));
  }

  std::error_code ec;
  fs::remove_all(tmp_root, ec);
  std::printf("%s\n", f.json().c_str());
  return 0;
}

'''


CANONICAL_IDS = ["sam31", "birefnet_v2", "ansel_raw_denoise", "scunet_rgb_denoise",
                 "realplksr_2x", "realplksr_4x", "hs-decide-1-flash"]
SHA256_ABC = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"


def compile_local_probe(work: Path) -> tuple[Path | None, str]:
    cxx = shutil.which("clang++") or shutil.which("g++")
    if cxx is None:
        return (None, "no C++ compiler on PATH")
    probe_src = work / "p28b5b_probe.cpp"
    probe_src.write_text(PROBE_SRC, encoding="utf-8")
    binary = work / "p28b5b_probe"
    cmd = [cxx, "-std=c++20", "-O2", "-fno-fast-math", "-Wall", "-Wextra",
           "-Wno-unused-parameter", "-I", str(ROOT / "src"),
           str(probe_src),
           *[str(ROOT / rel) for rel in (*LINUX_TUS, *PROBE_DEPS)],
           "-lcurl", "-lz", "-o", str(binary)]
    if sys.platform == "darwin":
        cmd += ["-lcompression"]
    else:
        support = work / "support" / "simd"
        support.mkdir(parents=True, exist_ok=True)
        (support / "simd.h").write_text(SIMD_STUB, encoding="utf-8")
        cmd += ["-I", str(work / "support"), "-lcrypto", "-llz4", "-pthread"]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=1800)
    if proc.returncode != 0:
        return (None, (proc.stderr or proc.stdout)[-2000:])
    warnings = [line for line in (proc.stderr or "").splitlines() if "warning:" in line]
    return (binary, "; ".join(warnings[:3]))


def forbidden_link_hits(binary: Path, mac: bool) -> list[str]:
    if mac and sys.platform == "darwin":
        proc = subprocess.run(["otool", "-L", str(binary)], capture_output=True, text=True)
        pool = FORBIDDEN_MAC
    else:
        proc = subprocess.run(["ldd", str(binary)], capture_output=True, text=True)
        pool = FORBIDDEN_LINUX
    text = (proc.stdout or "") + (proc.stderr or "")
    return [lib for lib in pool if lib in text]


def evaluate_probe(doc: dict, label: str, raw_stdout: str = "") -> None:
    p = f"{label}_"
    check(p + "mock_server_started", doc.get("mock_server_started") is True)

    check(p + "config_valid", doc.get("cfg_valid") is True, str(doc.get("cfg_err")))
    check(p + "backend_kind_jev_http", doc.get("backend_kind") == "jev_http",
          str(doc.get("backend_kind")))
    check(p + "decisions_infer_ok", doc.get("infer_ok") is True, str(doc.get("infer_err")))
    check(p + "decisions_route_accept", doc.get("infer_route") == "accept",
          str(doc.get("infer_route")))
    check(p + "decisions_three_answers", doc.get("infer_answer_count") == 3,
          str(doc.get("infer_answer_count")))
    check(p + "decisions_noul_value",
          abs(float(doc.get("infer_noul", 0)) - 0.91) < 1e-6
          and doc.get("infer_noul_route") == "accept",
          f"{doc.get('infer_noul')} / {doc.get('infer_noul_route')}")
    # WHY: the score is the expected level of the wire distribution [0.05, 0.95], the same
    # WHY: expected_level() the local hs-decide-1-flash helper reports, not the integer 8.5.
    check(p + "decisions_score_value", abs(float(doc.get("infer_score", 0)) - 0.95) < 1e-6,
          str(doc.get("infer_score")))
    check(p + "decisions_choice_value", doc.get("infer_choice") == "16x9",
          str(doc.get("infer_choice")))
    check(p + "decisions_usage_tokens", doc.get("infer_input_tokens") == 11,
          str(doc.get("infer_input_tokens")))
    check(p + "server_saw_bearer_token", doc.get("server_saw_bearer") is True)
    check(p + "server_saw_content_type",
          doc.get("server_saw_content_type") == "application/json",
          str(doc.get("server_saw_content_type")))
    check(p + "server_saw_wire_model", doc.get("server_saw_body_model") is True)
    check(p + "server_saw_wire_questions", doc.get("server_saw_body_questions") is True)

    check(p + "default_transport_present", doc.get("default_transport_nonnull") is True)
    check(p + "raw_post_returns_status_and_body",
          doc.get("raw_post_ok") is True and doc.get("raw_status") == 200
          and doc.get("raw_body_has_answers") is True,
          f"{doc.get('raw_status')} {doc.get('raw_error_code')}")
    check(p + "http_500_propagates_verbatim",
          doc.get("raw_500_ok") is True and doc.get("raw_500_status") == 500
          and "upstream exploded" in str(doc.get("raw_500_body")),
          f"{doc.get('raw_500_status')} {str(doc.get('raw_500_body'))[:80]}")
    check(p + "backend_reports_http_500",
          doc.get("backend_500_ok") is False and doc.get("backend_500_code") == "DECISION_FAILED"
          and "HTTP 500" in str(doc.get("backend_500_err")),
          str(doc.get("backend_500_err")))
    check(p + "timeout_maps_to_TIMEOUT",
          doc.get("raw_timeout_ok") is False and doc.get("raw_timeout_code") == "TIMEOUT"
          and "300 ms" in str(doc.get("raw_timeout_err"))
          and doc.get("raw_timeout_body_empty") is True,
          f"{doc.get('raw_timeout_code')} {doc.get('raw_timeout_err')}")
    check(p + "backend_timeout_code",
          doc.get("backend_timeout_ok") is False
          and doc.get("backend_timeout_code") == "DECISION_TIMEOUT",
          str(doc.get("backend_timeout_code")))
    check(p + "too_large_announced_content_length",
          doc.get("raw_too_large_announced_code") == "TOO_LARGE"
          and doc.get("raw_too_large_announced_body_empty") is True
          and "65536" in str(doc.get("raw_too_large_announced_err")),
          f"{doc.get('raw_too_large_announced_code')} {doc.get('raw_too_large_announced_err')}")
    check(p + "too_large_streamed_incrementally",
          doc.get("raw_too_large_streamed_code") == "TOO_LARGE"
          and doc.get("raw_too_large_streamed_body_len") == 0,
          f"{doc.get('raw_too_large_streamed_code')} "
          f"{doc.get('raw_too_large_streamed_body_len')}")
    check(p + "cross_host_redirect_refused",
          doc.get("raw_redirect_cross_ok") is False
          and doc.get("raw_redirect_cross_code") == "TRANSPORT"
          and "redirect refused" in str(doc.get("raw_redirect_cross_err"))
          and doc.get("steal_hits_after_cross_redirect") == 0,
          f"{doc.get('raw_redirect_cross_code')} {doc.get('raw_redirect_cross_err')} "
          f"steal={doc.get('steal_hits_after_cross_redirect')}")
    check(p + "same_origin_redirect_followed",
          doc.get("raw_redirect_same_ok") is True and doc.get("raw_redirect_same_status") == 200
          and doc.get("raw_redirect_same_body_has_answers") is True,
          f"{doc.get('raw_redirect_same_status')}")
    check(p + "bad_scheme_is_URL_error", doc.get("raw_bad_scheme_code") == "URL",
          str(doc.get("raw_bad_scheme_code")))
    check(p + "garbage_url_is_URL_error", doc.get("raw_garbage_url_code") == "URL",
          str(doc.get("raw_garbage_url_code")))
    check(p + "transport_redacts_bearer_token",
          doc.get("raw_redact_code") == "TRANSPORT" and doc.get("raw_redact_placeholder") is True
          and doc.get("raw_redact_leaks") is False,
          f"{doc.get('raw_redact_code')} {doc.get('raw_redact_err')}")
    check(p + "backend_redacts_echoed_credential",
          doc.get("echo_500_placeholder") is True and doc.get("echo_500_leaks") is False
          and "<redacted>" in str(doc.get("echo_500_err")),
          str(doc.get("echo_500_err")))

    check(p + "env_factory_selects_jev_http",
          doc.get("env_cfg_ok") is True and doc.get("env_backend_kind") == "jev_http"
          and doc.get("env_backend_infer_ok") is True,
          f"{doc.get('env_backend_kind')} {doc.get('env_backend_err')}")
    check(p + "scrub_pause_gate_blocks_request",
          doc.get("paused_infer_ok") is False and doc.get("paused_code") == "DECISION_PAUSED",
          str(doc.get("paused_code")))
    check(p + "banned_model_rejected_at_config",
          doc.get("banned_cfg_ok") is False and doc.get("banned_backend_null") is True
          and "excluded" in str(doc.get("banned_cfg_error")),
          str(doc.get("banned_cfg_error")))
    for engine_key, err_key, backend_key in (("ansel", "ansel_err", "ansel_backend"),
                                            ("scunet", "scunet_err", "scunet_backend"),
                                            ("realplksr", "realplksr_err", "realplksr_backend")):
        check(p + f"{engine_key}_fails_loud",
              doc.get(f"{engine_key}_ok") is False
              and "[MODEL_NOT_INSTALLED]" in str(doc.get(err_key))
              and doc.get(backend_key) == "",
              f"{doc.get(err_key)} / backend={doc.get(backend_key)!r}")
        check(p + f"{engine_key}_output_untouched",
              doc.get(f"{engine_key}_buffer_untouched") is True)
    check(p + "prewarm_model_fails_loud",
          doc.get("prewarm_model_ok") is False
          and "[MODEL_NOT_INSTALLED]" in str(doc.get("prewarm_model_err")),
          str(doc.get("prewarm_model_err")))
    paths = doc.get("sam_paths") or {}
    check(p + "sam31_canonical_paths",
          paths.get("models_root") == "/models/root"
          and paths.get("image_encoder") == "/models/root/sam31/SAM3.1_ImageEncoder_FP16.mlmodelc"
          and paths.get("text_encoder") == "/models/root/sam31/SAM3.1_TextEncoder_FP16.mlmodelc"
          and paths.get("detector") == "/models/root/sam31/SAM3.1_Detector_FP16.mlmodelc"
          and paths.get("geometry_encoder")
          == "/models/root/sam31/SAM3.1_GeometryEncoder_FP16.mlmodelc"
          and paths.get("bpe_vocab") == "/models/root/sam31/bpe_simple_vocab_16e6.txt.gz"
          and paths.get("birefnet")
          == "/models/root/birefnet_v2/birefnet_v2_lite_1024_fp16.mlmodelc",
          str(paths))
    check(p + "sam31_validate_fails_loud",
          doc.get("sam_validate_ok") is False
          and "[MODEL_NOT_INSTALLED]" in str(doc.get("sam_validate_err")),
          str(doc.get("sam_validate_err")))
    check(p + "sam31_ensure_loaded_fails_loud",
          doc.get("sam_ensure_ok") is False
          and "[MODEL_NOT_INSTALLED]" in str(doc.get("sam_ensure_err")))
    check(p + "sam31_mask_fails_loud_without_fake_mask",
          doc.get("sam_mask_ok") is False
          and "[MODEL_NOT_INSTALLED]" in str(doc.get("sam_mask_err"))
          and doc.get("sam_mask_sensor_size") == 0 and doc.get("sam_mask_backend") == "",
          f"{doc.get('sam_mask_sensor_size')} {doc.get('sam_mask_backend')!r}")
    check(p + "sam31_precompute_fails_loud",
          doc.get("sam_precompute_ok") is False
          and "[MODEL_NOT_INSTALLED]" in str(doc.get("sam_precompute_err")))
    check(p + "sam31_prewarm_fails_loud",
          doc.get("sam_prewarm_ok") is False
          and "[MODEL_NOT_INSTALLED]" in str(doc.get("sam_prewarm_err")))
    check(p + "mask_export_fails_loud",
          doc.get("export_png_ok") is False and doc.get("export_png_written") is False
          and "MASK_EXPORT_UNSUPPORTED_ON_LINUX" in str(doc.get("export_png_err"))
          and doc.get("export_overlay_ok") is False
          and doc.get("export_overlay_written") is False
          and "MASK_EXPORT_UNSUPPORTED_ON_LINUX" in str(doc.get("export_overlay_err")),
          f"{doc.get('export_png_err')} / {doc.get('export_overlay_err')}")
    check(p + "mask_export_argument_validation_kept",
          doc.get("export_png_invalid_ok") is False
          and doc.get("export_png_invalid_err") == "Invalid mask buffer for PNG export",
          str(doc.get("export_png_invalid_err")))
    try:
        models_doc = json.loads(str(doc.get("models_json", "")))
        check(p + "ai_models_json_catalog",
              [m["id"] for m in models_doc.get("models", [])] == CANONICAL_IDS
              and all(m["installed"] is False for m in models_doc.get("models", []))
              and len(models_doc.get("tasks", [])) == 4
              and str(models_doc.get("models_dir", "")).endswith("/models"),
              str(models_doc.get("models_dir")))
    except json.JSONDecodeError as exc:
        check(p + "ai_models_json_catalog", False, f"{exc}: {str(doc.get('models_json'))[:200]}")

    check(p + "decisional_start_fails_loud",
          doc.get("engine_start_ok") is False
          and "[MODEL_NOT_INSTALLED]" in str(doc.get("engine_start_err")),
          str(doc.get("engine_start_err")))
    check(p + "decisional_infer_model_not_installed",
          doc.get("engine_infer_ok") is False
          and doc.get("engine_infer_code") == "MODEL_NOT_INSTALLED"
          and doc.get("engine_running") is False,
          str(doc.get("engine_infer_code")))
    try:
        status_doc = json.loads(str(doc.get("engine_status_json", "")))
        check(p + "decisional_status_json_honest",
              status_doc.get("model_id") == "hs-decide-1-flash"
              and status_doc.get("running") is False and status_doc.get("resident") is False
              and status_doc.get("requests") == 0,
              str(status_doc)[:200])
    except json.JSONDecodeError as exc:
        check(p + "decisional_status_json_honest", False, f"{exc}")
    try:
        light = json.loads(str(doc.get("engine_status_light", "")))
        check(p + "decisional_status_light_six_fields",
              set(light) == {"model_id", "running", "resident", "paused_for_scrub",
                             "cold_start_ms", "warm_infer_count"}
              and light["running"] is False and light["paused_for_scrub"] is False,
              str(light))
    except json.JSONDecodeError as exc:
        check(p + "decisional_status_light_six_fields", False, f"{exc}")

    check(p + "canonical_catalog_matches_macos",
          doc.get("canonical_ids") == CANONICAL_IDS and doc.get("canonical_count") == 7
          and doc.get("canonical_task_sam31") == "ai_mask"
          and doc.get("canonical_unknown_null") is True,
          str(doc.get("canonical_ids")))
    check(p + "models_dir_env_override",
          str(doc.get("models_dir_env", "")).endswith("/models")
          and "bt_b5b_" in str(doc.get("models_dir_env", "")),
          str(doc.get("models_dir_env")))
    check(p + "models_dir_home_default",
          str(doc.get("models_dir_home", "")).endswith(".local/share/blazingtable/models"),
          str(doc.get("models_dir_home")))
    check(p + "mlx_venv_dir_default",
          str(doc.get("mlx_venv_dir_env", "")).endswith("mlx-venv"),
          str(doc.get("mlx_venv_dir_env")))
    check(p + "mlx_runtime_module_list",
          doc.get("mlx_runtime_module_count") == 7, str(doc.get("mlx_runtime_module_count")))
    check(p + "sha256_matches_known_digest",
          doc.get("sha256_ok") is True and doc.get("sha256_abc") == SHA256_ABC,
          f"{doc.get('sha256_abc')} {doc.get('sha256_err')}")
    check(p + "sha256_missing_file_fails_loud",
          doc.get("sha256_missing_ok") is False and str(doc.get("sha256_missing_err")) != "",
          str(doc.get("sha256_missing_err")))
    check(p + "decide_checkpoint_digests_enforced",
          doc.get("decide_verify_ok") is False
          and "[MODEL_NOT_INSTALLED]" in str(doc.get("decide_verify_err"))
          and doc.get("decide_verify_mismatch") is True
          and doc.get("decide_verify_missing_count") == 6,
          f"{doc.get('decide_verify_err')} missing={doc.get('decide_verify_missing_count')}")
    check(p + "verify_unknown_model_typed",
          doc.get("verify_unknown_ok") is False
          and "Unknown model id" in str(doc.get("verify_unknown_err")),
          str(doc.get("verify_unknown_err")))
    check(p + "sam31_bundle_unavailable_on_linux",
          doc.get("sam31_list_installed") is False and doc.get("sam31_list_linux_issue") is True,
          str(doc.get("sam31_list_first_issue")))
    check(p + "sam31_resolve_bundle_fails_loud",
          doc.get("bundle_sam31_ok") is False
          and "[MODEL_NOT_INSTALLED]" in str(doc.get("bundle_sam31_err"))
          and "cannot execute on this Linux build" in str(doc.get("bundle_sam31_err")),
          str(doc.get("bundle_sam31_err")))
    check(p + "unknown_model_resolution_typed",
          doc.get("compiled_unknown_ok") is False
          and "Unknown canonical model" in str(doc.get("compiled_unknown_err")),
          str(doc.get("compiled_unknown_err")))
    try:
        list_doc = json.loads(str(doc.get("list_json", "")))
        check(p + "models_list_json_shape",
              [m["id"] for m in list_doc.get("models", [])] == CANONICAL_IDS
              and all(m["installed"] is False and m["verified"] is False
                      for m in list_doc.get("models", []))
              and list_doc.get("onnx_runtime") is False,
              str(list_doc)[:200])
    except json.JSONDecodeError as exc:
        check(p + "models_list_json_shape", False, f"{exc}")
    check(p + "install_dry_run_plan",
          doc.get("install_dry_run_ok") is True and int(doc.get("install_dry_run_planned", 0)) >= 8
          and doc.get("install_dry_run_has_download") is True
          and doc.get("install_dry_run_has_manifest") is True
          and doc.get("install_dry_run_no_network") is True,
          str(doc.get("install_dry_run_planned")))
    check(p + "install_real_refused_typed",
          doc.get("install_real_ok") is False
          and "MODEL_INSTALL_UNSUPPORTED_ON_LINUX" in str(doc.get("install_real_err")),
          str(doc.get("install_real_err")))
    check(p + "mlx_probe_no_interpreter",
          doc.get("mlx_probe_empty_ok") is False
          and "[MLX_RUNTIME_MISSING]" in str(doc.get("mlx_probe_empty_err")),
          str(doc.get("mlx_probe_empty_err")))
    check(p + "mlx_probe_absent_interpreter",
          doc.get("mlx_probe_absent_ok") is False
          and "[MLX_RUNTIME_MISSING]" in str(doc.get("mlx_probe_absent_err")),
          str(doc.get("mlx_probe_absent_err")))
    if "mlx_probe_python_ok" in doc:
        complete = doc.get("mlx_probe_python_ok") is True and doc.get("mlx_probe_python_missing") == 0
        incomplete = (doc.get("mlx_probe_python_ok") is False
                      and "[MLX_RUNTIME_INCOMPLETE]" in str(doc.get("mlx_probe_python_err"))
                      and int(doc.get("mlx_probe_python_missing", 0)) >= 1)
        check(p + "mlx_probe_runs_a_real_python",
              complete or incomplete,
              f"{doc.get('mlx_probe_python_err')} missing={doc.get('mlx_probe_python_missing')}")

    check(p + "residency_rss_measured",
          float(doc.get("rss_mb", 0)) > 0.0 and float(doc.get("peak_rss_mb", 0)) > 0.0,
          f"{doc.get('rss_mb')} / {doc.get('peak_rss_mb')}")
    check(p + "residency_acquire_fails_loud",
          doc.get("residency_acquire_ok") is False
          and "[MODEL_NOT_INSTALLED]" in str(doc.get("residency_acquire_err"))
          and doc.get("residency_lease_empty") is True,
          str(doc.get("residency_acquire_err")))
    check(p + "residency_limits_round_trip",
          doc.get("residency_limit_budget_mb") == 1024
          and doc.get("residency_limit_idle_sec") == 30
          and doc.get("residency_stats_budget_bytes") == 1024 * 1024 * 1024,
          f"{doc.get('residency_limit_budget_mb')} {doc.get('residency_limit_idle_sec')}")
    check(p + "residency_stats_honest",
          float(doc.get("residency_stats_rss_mb", 0)) > 0.0
          and doc.get("residency_stats_resident_models") == 0
          and doc.get("residency_stats_over_budget") is False
          and int(doc.get("residency_stats_misses", 0)) >= 1
          and doc.get("residency_evict") == 0 and doc.get("residency_reap") == 0,
          str(doc.get("residency_stats_resident_models")))
    try:
        cache_doc = json.loads(str(doc.get("residency_stats_json", "")))
        check(p + "residency_stats_json_shape",
              cache_doc.get("resident_models") == 0 and cache_doc.get("models") == []
              and cache_doc.get("over_budget") is False
              and float(cache_doc.get("rss_mb", 0)) > 0.0
              and cache_doc.get("budget_mb") == 1024,
              str(cache_doc)[:200])
    except json.JSONDecodeError as exc:
        check(p + "residency_stats_json_shape", False, f"{exc}")

    check(p + "probe_output_has_no_secret",
          raw_stdout != "" and TEST_TOKEN not in raw_stdout and ECHO_SECRET not in raw_stdout,
          "a bearer token or echo secret appeared in the probe output")


def run_probe(probe: Path, label: str) -> None:
    proc = subprocess.run([str(probe), sys.executable], capture_output=True, text=True, timeout=600)
    check(f"{label}_probe_exit0", proc.returncode == 0, (proc.stderr or proc.stdout)[-600:])
    if proc.returncode != 0:
        return
    try:
        doc = json.loads(proc.stdout.strip().splitlines()[-1])
    except (json.JSONDecodeError, IndexError) as exc:
        check(f"{label}_probe_json", False, f"{exc}: {proc.stdout[:300]}")
        return
    check(f"{label}_probe_json", True)
    evaluate_probe(doc, label, proc.stdout)


def normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def slice_between(text: str, start: str, end: str) -> str:
    at = text.find(start)
    if at < 0:
        return ""
    stop = text.find(end, at + len(start))
    if stop < 0:
        return ""
    return text[at:stop]


def comment_gate_violations(rel: str, text: str) -> list[str]:
    sys.path.insert(0, str(ROOT / "scripts"))
    try:
        import check_comment_gate  # noqa: PLC0415
    finally:
        sys.path.pop(0)
    added = set(range(1, len(text.splitlines()) + 1))
    return [f"{rel}:{lineno}: {body}" for lineno, body in
            check_comment_gate.evaluate_file(rel, text, added)]


def test_source_contract() -> None:
    for rel in (*LINUX_TUS, *PROBE_DEPS, "src/silicon/model_manager.mm",
                "src/silicon/ai_residency.mm", "src/silicon/jev_http_backend.mm",
                "src/silicon/decisional_engine.mm", "src/silicon/sam31_models.mm",
                "tests/test_p28b_b5b_linux_silicon.py"):
        check(f"file_present_{Path(rel).name}", (ROOT / rel).is_file(), rel)

    for rel in LINUX_TUS:
        text = read(rel)
        suffix = Path(rel).name
        includes = "\n".join(line for line in text.splitlines()
                             if line.strip().startswith(("#include", "#import")))
        check(f"no_apple_headers_{suffix}",
              "#import" not in text and not any(h in includes for h in APPLE_HEADERS),
              includes[:200])
        code_only = "\n".join(line for line in text.splitlines()
                               if not line.strip().startswith("//"))
        leaked = [tok for tok in ("CommonCrypto", "CC_SHA256", "_NSGetExecutablePath",
                                  "mach_task_basic_info", "NSTask", "NSURL", "NSURLSession",
                                  "CoreMlProcessLock", "mach/mach", "dispatch_semaphore",
                                  "libdispatch", "@autoreleasepool")
                  if tok in code_only]
        check(f"no_apple_api_tokens_{suffix}", not leaked, f"leaked: {leaked}")
        check(f"no_banned_models_{suffix}",
              all(tok not in text.lower() for tok in BANNED_MODELS),
              "a banned model name leaked into a Linux TU")
        check(f"no_forbidden_deps_{suffix}",
              all(tok not in includes.lower() for tok in ("onnx", "lcms", "colord", "gtk",
                                                          "libpng", "png.h", "libraw")),
              includes[:200])
        check(f"no_local_paths_{suffix}", all(n not in text for n in LOCAL_PATHS), rel)

    jev = read("src/silicon/jev_http_backend_linux.cpp")
    check("jev_linux_uses_libcurl", "<curl/curl.h>" in jev and "curl_easy_init" in jev
          and "curl_easy_perform" in jev and "libcurl" in jev)
    check("jev_linux_post_json_headers",
          '"Content-Type: application/json"' in jev and '"Authorization: Bearer "' in jev
          and 'handles.headers = curl_slist_append(handles.headers, "Expect:")' in jev)
    check("jev_linux_timeout_and_nosignal",
          "CURLOPT_TIMEOUT_MS" in jev and "CURLOPT_CONNECTTIMEOUT_MS" in jev
          and "CURLOPT_NOSIGNAL, 1L" in jev
          and "static_cast<long>(timeout_ms)" in jev)
    check("jev_linux_redirect_safety",
          "CURLOPT_FOLLOWLOCATION, 0L" in jev and "CURLOPT_PROTOCOLS_STR" in jev
          and "redirect refused" in jev and "kMaxSameOriginRedirects" in jev
          and "target_host != host || target_scheme != scheme" in jev)
    check("jev_linux_body_cap_both_paths",
          "content-length:" in jev.lower() and "announced > state->cap" in jev
          and "state->body->size() + bytes > state->cap" in jev
          and '"TOO_LARGE"' in jev)
    check("jev_linux_error_taxonomy",
          all(code in jev for code in ('"TIMEOUT"', '"TOO_LARGE"', '"URL"', '"TRANSPORT"'))
          and "curl_easy_strerror" in jev)
    check("jev_linux_redacts_every_failure",
          jev.count("res.error =") == 1
          and "res.error = redact_secret(message, req.bearer_token)" in jev,
          "a failure path can bypass redact_secret()")
    check("jev_linux_per_request_handle",
          "curl_easy_init()" in jev and "~CurlHandles()" in jev
          and "curl_global_init" in jev and "std::once_flag" in jev)

    stub = read("src/silicon/stub_coreml_linux.cpp")
    check("stub_coreml_fails_loud",
          stub.count('"[MODEL_NOT_INSTALLED]') >= 4
          and "coreml_unavailable" in stub
          and "is ever substituted" in stub)
    check("stub_coreml_surface_complete",
          all(sym in stub for sym in ("list_ai_models_json", "export_mask_png16",
                                      "export_mask_overlay_image",
                                      "run_ansel_raw_denoise_u16", "run_scunet_rgb_denoise_f4",
                                      "run_realplksr_upscale_f4", "prewarm_model",
                                      "Sam31ModelPaths::from_models_root",
                                      "compute_mask_upright_u8", "precompute_frame_features",
                                      "prewarm_for_specs")))
    check("stub_coreml_zero_fake_pixels",
          "rgba_out" in stub and "rgba_out[" not in stub and "raw_out[" not in stub
          and "out.sensor_mask" not in stub,
          "the stub writes into a caller output buffer")
    check("stub_coreml_typed_mask_export_refusal",
          "MASK_EXPORT_UNSUPPORTED_ON_LINUX" in stub
          and 'err = "Invalid mask buffer for PNG export"' in stub)
    check("stub_coreml_decisional_surface",
          all(sym in stub for sym in ("DecisionalEngine::start", "DecisionalEngine::infer",
                                      "DecisionalEngine::status_json",
                                      "DecisionalEngine::config_from_env",
                                      "route_decision_answer", "DecisionLog::to_json")))
    check("stub_coreml_no_vision_or_onnx",
          all(tok not in stub for tok in ("VNDetect", "onnxruntime", "ONNX Runtime",
                                          "MTLDevice", "MTLBuffer", "MetalKit", "MetalFX")))

    mm = read("src/silicon/model_manager_linux.cpp")
    check("model_manager_linux_platform_shims",
          "platform/platform_compat.h" in mm and "platform::sha256_file" in mm
          and "posix_spawnp" in mm and "extern char** environ" in mm)
    check("model_manager_linux_catalog_portable",
          "ModelManager::canonical_models" in mm and "ModelManager::resolve_model_bundle" in mm
          and "ModelManager::verify_models" in mm and "format_models_list_json" in mm)
    check("model_manager_linux_mlx_digests_pinned",
          mm.count("209dd164ddc8a203674cd15394a6aadb5896f960") == 1
          and mm.count("\"ce12180edeec1a17b97f874f95d58e49cc04e7a113bc38e573f8802a467dee56\"") == 1
          and mm.count("chat_template.jinja") >= 2)
    check("model_manager_linux_coreml_honest",
          "CoreML .mlmodelc bundles cannot execute on this Linux build" in mm
          and "all_valid = false;" in mm)
    check("model_manager_linux_install_typed",
          "MODEL_INSTALL_UNSUPPORTED_ON_LINUX" in mm and "xcrun coremlcompiler" in mm
          and "would download" in mm)

    res = read("src/silicon/ai_residency_linux.cpp")
    check("ai_residency_linux_platform_rss",
          "platform::current_rss_mb()" in res and "getrusage" in res
          and "RUSAGE_SELF" in res)
    check("ai_residency_linux_acquire_fails_loud",
          "AiResidency::acquire" in res and '"[MODEL_NOT_INSTALLED]' in res
          and "++reg.misses" in res)
    check("ai_residency_linux_telemetry_parity",
          "ai_cache_stats_json" in res and "resident_models" in res
          and "over_budget" in res and "AiModelLease::attach" in res)

    check("macos_model_manager_untouched",
          "#import <CommonCrypto/CommonDigest.h>" in read("src/silicon/model_manager.mm")
          and "#import <Foundation/Foundation.h>" in read("src/silicon/model_manager.mm"))
    check("macos_ai_residency_untouched",
          "mach_task_basic_info" in read("src/silicon/ai_residency.mm")
          and "#import <CoreML/CoreML.h>" in read("src/silicon/ai_residency.mm"))
    check("macos_jev_transport_untouched",
          "NSURLSessionDataDelegate" in read("src/silicon/jev_http_backend.mm"))

    mac_mm = read("src/silicon/model_manager.mm")
    for name, start, end in (
            ("canonical_models_table",
             "const std::vector<CanonicalModelSpec>& ModelManager::canonical_models() {",
             "const CanonicalModelSpec* ModelManager::find_canonical_model"),
            ("install_recipes",
             "static const std::vector<ModelInstallRecipe>& install_recipes() {",
             "static const ModelInstallRecipe* find_recipe"),
            ("decide_model_blobs",
             "static std::vector<DownloadBlob> decide_model_blobs() {",
             "static const std::vector<ModelInstallRecipe>& install_recipes()"),
            ("models_list_json",
             "std::string format_models_list_json(const std::string& dir_override,",
             "}  // namespace bt")):
        left = normalize(slice_between(mm, start, end))
        right = normalize(slice_between(mac_mm, start, end))
        check(f"parity_{name}", left != "" and left == right,
              f"the Linux and macOS ModelManager '{name}' banks diverged")

    engine_mm = normalize(read("src/silicon/decisional_engine.mm"))
    stub_norm = normalize(stub)
    for name, start, end in (
            ("route_decision_answer", "void route_decision_answer(DecisionKind kind,",
             "std::string DecisionLog::to_json() const {"),
            ("decision_log_to_json", "std::string DecisionLog::to_json() const {",
             "DecisionalEngine::DecisionalEngine() = default;"),
            ("set_interactive_scrubbing",
             "void DecisionalEngine::set_interactive_scrubbing(bool active) {",
             "bool DecisionalEngine::interactive_scrubbing() {"),
            ("interactive_scrubbing", "bool DecisionalEngine::interactive_scrubbing() {",
             "bool DecisionalEngine::start("),
            ("last_log", "std::string DecisionalEngine::last_log() const {",
             "DecisionCalibration DecisionalEngine::calibration() const {"),
            ("calibration", "DecisionCalibration DecisionalEngine::calibration() const {",
             "void DecisionalEngine::set_calibration(const DecisionCalibration& calibration) {"),
            ("set_calibration",
             "void DecisionalEngine::set_calibration(const DecisionCalibration& calibration) {",
             "DecisionalStatus DecisionalEngine::status() const {"),
            ("status", "DecisionalStatus DecisionalEngine::status() const {",
             "std::string DecisionalEngine::status_light_json() const {"),
            ("status_light_json", "std::string DecisionalEngine::status_light_json() const {",
             "DecisionalEngine::Config DecisionalEngine::config_from_env() {"),
            ("config_from_env", "DecisionalEngine::Config DecisionalEngine::config_from_env() {",
             "std::string DecisionalEngine::status_json() const {"),
            ("status_json", "std::string DecisionalEngine::status_json() const {",
             "}  // namespace bt")):
        chunk = normalize(slice_between(stub, start, end))
        check(f"parity_decisional_{name}", chunk != "" and chunk in engine_mm,
              f"the Linux '{name}' copy drifted from src/silicon/decisional_engine.mm")

    sam_mm = normalize(read("src/silicon/sam31_models.mm"))
    sam_chunk = normalize(slice_between(stub, "Sam31ModelPaths Sam31ModelPaths::from_models_root",
                                        "struct Sam31MaskEngine::Impl {"))
    check("parity_sam31_model_paths",
          sam_chunk != "" and sam_chunk in sam_mm,
          "Sam31ModelPaths::from_models_root drifted from src/silicon/sam31_models.mm")

    for rel in (*LINUX_TUS, "tests/test_p28b_b5b_linux_silicon.py"):
        text = read(rel)
        violations = comment_gate_violations(rel, text)
        check(f"comment_gate_{Path(rel).name}", not violations, "; ".join(violations[:3]))
        check(f"privacy_{Path(rel).name}", all(n not in text for n in LOCAL_PATHS), rel)


def ssh(host: str, cmd: str, stdin: bytes | None = None, timeout: int = 2400):
    return subprocess.run(["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=15", host, cmd],
                          input=stdin, capture_output=True, timeout=timeout)


REMOTE_DIR = "~/builds/blazingtable/b5b-linux"
HEALTH_URL = "http://100.115.32.3:18081/health"
DECISIONS_URL = "http://100.115.32.3:18081/v1/decisions"


def build_remote_script() -> str:
    tus = " ".join((*LINUX_TUS, *PROBE_DEPS))
    return ("#!/bin/sh\n"
            "set -e\n"
            'cd "$(dirname "$0")/.."\n'
            "if [ -z \"$CXX\" ]; then CXX=g++; fi\n"
            "mkdir -p probe\n"
            "$CXX -std=c++20 -O2 -fno-fast-math -Wall -Wextra -Wno-unused-parameter "
            "-Werror=uninitialized -I src -I support probe/p28b5b_probe.cpp "
            f"{tus} -lcurl -lcrypto -lz -llz4 -lpthread -o probe/p28b5b_probe\n")


def test_live_linux(host: str) -> None:
    staging = Path(tempfile.mkdtemp(prefix="bt_p28b_b5b_sync_"))
    try:
        probe_dir = staging / "probe"
        probe_dir.mkdir(parents=True)
        (probe_dir / "p28b5b_probe.cpp").write_text(PROBE_SRC, encoding="utf-8")
        (probe_dir / "build.sh").write_text(build_remote_script(), encoding="utf-8")
        support = staging / "support" / "simd"
        support.mkdir(parents=True)
        (support / "simd.h").write_text(SIMD_STUB, encoding="utf-8")

        proc = ssh(host, f"mkdir -p {REMOTE_DIR}/probe {REMOTE_DIR}/support/simd")
        check("linux_ssh_reachable", proc.returncode == 0, (proc.stderr or b"").decode()[-300:])
        if proc.returncode != 0:
            return

        def push(paths: list[str], cwd: Path) -> None:
            env = dict(os.environ, COPYFILE_DISABLE="1")
            tar = subprocess.run(["tar", "-czf", "-", "--no-xattrs", "-C", str(cwd), *paths],
                                 capture_output=True, timeout=600, env=env)
            assert tar.returncode == 0, tar.stderr[-400:]
            res = ssh(host, f"tar -xzf - -C {REMOTE_DIR} 2>/dev/null", stdin=tar.stdout)
            assert res.returncode == 0, (res.stderr or b"")[-400:]

        push(["src"], ROOT)
        push(["probe", "support"], staging)

        proc = ssh(host, f"sh {REMOTE_DIR}/probe/build.sh", timeout=2400)
        body = ((proc.stdout or b"") + (proc.stderr or b"")).decode(errors="replace")
        check("linux_probe_compiles", proc.returncode == 0, body[-1500:])
        if proc.returncode != 0:
            return

        proc = ssh(host, f"ldd {REMOTE_DIR}/probe/p28b5b_probe 2>&1 || true", timeout=300)
        ldd_text = (proc.stdout or b"").decode(errors="replace")
        hits = [lib for lib in FORBIDDEN_LINUX if lib in ldd_text]
        check("linux_probe_zero_forbidden_libs", not hits, f"{hits} :: {ldd_text[-300:]}")
        check("linux_probe_links_libcurl", "libcurl" in ldd_text, ldd_text[-300:])

        proc = ssh(host, f"{REMOTE_DIR}/probe/p28b5b_probe python3", timeout=900)
        stdout = (proc.stdout or b"").decode(errors="replace")
        stderr = (proc.stderr or b"").decode(errors="replace")
        check("linux_probe_runs", proc.returncode == 0, (stderr or stdout)[-600:])
        if proc.returncode != 0:
            return
        try:
            doc = json.loads(stdout.strip().splitlines()[-1])
        except (json.JSONDecodeError, IndexError) as exc:
            check("linux_probe_json", False, f"{exc}: {stdout[:300]}")
            return
        check("linux_probe_json", True)
        evaluate_probe(doc, "linux", stdout)

        proc = ssh(host, f"curl -s -m 8 {HEALTH_URL}", timeout=120)
        health_text = (proc.stdout or b"").decode(errors="replace").strip()
        try:
            health = json.loads(health_text)
        except json.JSONDecodeError:
            health = {}
        check("live_decide_health_ok",
              health.get("status") == "ok" and health.get("model") == "hs-decide-1-flash",
              health_text[:200])
        check("live_decide_health_reports_requests",
              isinstance(health.get("requests_total"), int) and health.get("engine") != "",
              health_text[:200])

        proc = ssh(host, f"{REMOTE_DIR}/probe/p28b5b_probe --live {DECISIONS_URL}", timeout=300)
        live_text = (proc.stdout or b"").decode(errors="replace")
        live: dict = {}
        for line in live_text.strip().splitlines():
            try:
                live = json.loads(line)
            except json.JSONDecodeError:
                live = {}
        check("live_decisions_transport_completed",
              live.get("posted") is True and int(live.get("status", 0)) > 0,
              f"status={live.get('status')} error={live.get('error')} "
              f"code={live.get('error_code')}")
        if live.get("infer_ok") is True:
            check("live_decisions_schema_accepted", live.get("status") == 200,
                  f"status={live.get('status')}")
        else:
            check("live_decisions_remote_error_surfaced",
                  str(live.get("body_excerpt", "")) != "" and live.get("error_code") == ""
                  and int(live.get("status", 0)) >= 400,
                  f"status={live.get('status')} code={live.get('error_code')} "
                  f"body={str(live.get('body_excerpt'))[:120]}")
            print(f"[info] live POST /v1/decisions answered HTTP {live.get('status')}; the remote "
                  f"decide engine reported: {str(live.get('body_excerpt'))[:180]}",
                  flush=True)
    finally:
        shutil.rmtree(staging, ignore_errors=True)


def main() -> int:
    parser = argparse.ArgumentParser(description="P28-B5b Linux silicon contract probe")
    parser.add_argument("--live-linux", action="store_true",
                        help="also sync, compile and run the probe on a Linux host over ssh")
    parser.add_argument("--host", default="catherine", help="ssh host for --live-linux")
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    test_source_contract()
    work = OUT_DIR / "host"
    work.mkdir(parents=True, exist_ok=True)
    probe, detail = compile_local_probe(work)
    check("host_probe_compiles", probe is not None, detail)
    if probe is not None:
        hits = forbidden_link_hits(probe, mac=True)
        check("host_probe_zero_forbidden_libs", not hits, ", ".join(hits))
        run_probe(probe, "host")
    if args.live_linux:
        test_live_linux(args.host)
    print(f"\nP28-B5b Linux silicon: {PASS} passed, {FAIL} failed", flush=True)
    return 0 if FAIL == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
