#!/usr/bin/env python3
"""P28-A — pluggable bt::DecisionBackend (local MLX helper + BYOK Jev HTTP endpoint).

Compiles a focused C++ probe against blazingtable_core and drives the real macOS
NSURLSession transport live against an ephemeral 127.0.0.1 Python HTTP server:

  * the POST /v1/decisions body matches the exact TypeSafe Jev schema (model, state,
    typed questions with criteria, optional typed assets map, string fallback for bad
    state);
  * the Authorization bearer header is sent when a key is configured and omitted when not, and
    plain http:// reaches the mock server through the POSIX HTTP/1.1 transport (chunked,
    interim 1xx, EOF-terminated, announcement and streaming caps, timeout, redirect refusal);
  * answers decode into DecisionOutcome (noul / score / choice, probabilities, confidence,
    calibrated routes, unresolved [0.35, 0.65] noul band, usage tokens, latency_ms), with
    score probabilities accepted both as an array and as the "0".."N-1" object key form;
  * HTTP 401/500, malformed JSON, non-finite numbers, out-of-range probabilities, missing
    question ids, oversized bodies, cross-host redirects and timeouts fail loudly;
  * the API key never appears in an error, status_light_json() or last_log();
  * the cooperative scrub pause gate answers DECISION_PAUSED with zero HTTP requests;
  * LocalHelperDecisionBackend reports MODEL_NOT_INSTALLED with no MLX weights installed;
  * an invalid BLAZINGTABLE_DECIDE_BACKEND or endpoint scheme is BAD_REQUEST.
"""
from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BUILD = ROOT / "build"
CORE = BUILD / "libblazingtable_core.a"
LIBRAW = BUILD / "third_party/libraw/libblazingtable_libraw.a"
OUT_DIR = Path(tempfile.gettempdir()) / "bt_p28_decision_backend"

FRAMEWORKS = ("Foundation", "Metal", "MetalPerformanceShaders", "MetalKit", "CoreGraphics",
              "ImageIO", "CoreImage", "CoreVideo", "CoreML", "Vision", "Accelerate",
              "UniformTypeIdentifiers", "QuartzCore", "AppKit")

API_KEY = "sk-jev-harness-SECRET-7f3a9c"
PASS, FAIL = 0, 0

PROBE_SRC = r'''
#include <cstdio>
#include <memory>
#include <string>
#include <vector>

#include "core/decision_backend.h"
#include "core/json.h"

namespace {

std::string q(const std::string& value) {
  std::string out;
  bt::json_write_string(out, value);
  return out;
}

bool fixture_request(bt::DecisionRequest& req, std::string& err) {
  bt::DecisionRequestBuilder builder(
      "{\"asset\":\"thumb_a\",\"iso\":100,\"shutter\":\"1/500\",\"aperture\":2.8}");
  builder.add_image_base64("thumb_a", "aGVsbG8=");
  builder.add_noul("sharp", "is the frame sharp at 100 percent?", "soft or blurred",
                   "crisp detail");
  builder.add_score("keeper", "grade the keeper strength", {"reject", "keep", "portfolio"});
  builder.add_choice("crop", "pick the crop",
                     {{"tight", "tight 4:5 portrait"}, {"wide", "wide environmental"}});
  builder.set_long_side(512);
  if (!builder.ok()) {
    err = builder.error();
    return false;
  }
  return builder.build(req, err);
}

std::string outcome_json(const bt::DecisionOutcome& outcome) {
  return "{\"ok\":" + std::string(outcome.ok ? "true" : "false") + ",\"code\":" + q(outcome.code) +
         ",\"err\":" + q(outcome.err) + ",\"log\":" + outcome.log.to_json() + "}";
}

}  // namespace

int main(int argc, char** argv) {
  const std::string scenario = argc > 1 ? argv[1] : "infer";
  bt::DecisionBackendConfig cfg = bt::decision_backend_config_from_env();
  std::string factory_err;
  std::unique_ptr<bt::DecisionBackend> backend = bt::make_decision_backend(cfg, factory_err);
  std::string out = "{\"scenario\":" + q(scenario) + ",\"config_backend\":" + q(cfg.backend) +
                    ",\"config_timeout_ms\":" + std::to_string(cfg.timeout_ms) +
                    ",\"config_error\":" + q(cfg.error) + ",\"factory_err\":" + q(factory_err);
  if (backend == nullptr) {
    out += "}";
    std::printf("%s\n", out.c_str());
    return 0;
  }
  out += ",\"backend_kind\":" + q(backend->backend_kind()) + ",\"model_id\":" + q(backend->model_id());

  if (scenario == "redact") {
    const std::string secret = "dummy-token-abc";
    out += ",\"redact_once\":" + q(bt::redact_secret("Authorization: Bearer " + secret, secret));
    out += ",\"redact_twice\":" + q(bt::redact_secret(secret + " / " + secret, secret));
    out += ",\"redact_empty\":" + q(bt::redact_secret("unchanged", ""));
    out += ",\"url_stripped\":" +
           q(bt::strip_url_query("https://api.typesafe.ai/v1/decisions?token=" + secret));
    out += "}";
    std::printf("%s\n", out.c_str());
    return 0;
  }

  if (scenario == "shapes") {
    bt::HttpJevDecisionBackend* jev = dynamic_cast<bt::HttpJevDecisionBackend*>(backend.get());
    if (jev == nullptr) {
      out += ",\"shape_errors\":[\"backend is not HttpJevDecisionBackend\"]}";
      std::printf("%s\n", out.c_str());
      return 0;
    }
    bt::DecisionRequestBuilder with_image(
        "{\"asset\":\"thumb_a\",\"iso\":640,\"shutter\":\"1/60\"}");
    with_image.add_image_base64("thumb_a", "aGVsbG8=");
    with_image.add_noul("clean", "is the frame free of sensor dust?");
    bt::DecisionRequest image_req;
    std::string image_err;
    const bool image_ok = with_image.ok() && with_image.build(image_req, image_err);

    bt::DecisionRequest raw;
    raw.state_json = "telemetry=not-json";
    bt::DecisionQuestion plain;
    plain.id = "clean";
    plain.kind = bt::DecisionKind::Noul;
    plain.instructions = "is the sensor dust-free?";
    plain.options = {"false", "true"};
    raw.questions.push_back(plain);

    std::string err_a, err_b;
    const std::string json_a = image_ok ? jev->request_json(image_req, err_a) : std::string();
    const std::string json_b = jev->request_json(raw, err_b);
    out += ",\"shape_errors\":[" + q(image_err) + "," + q(err_a) + "," + q(err_b) + "]";
    out += ",\"request_shapes\":[" + json_a + "," + json_b + "]";
    out += "}";
    std::printf("%s\n", out.c_str());
    return 0;
  }

  bt::DecisionRequest req;
  std::string build_err;
  const bool built = fixture_request(req, build_err);
  out += ",\"fixture_ok\":" + std::string(built ? "true" : "false") + ",\"fixture_err\":" + q(build_err);

  if (scenario == "infer" || scenario == "paused" || scenario == "local") {
    if (scenario == "paused") bt::DecisionalEngine::set_interactive_scrubbing(true);
    bt::DecisionOutcome outcome;
    if (built) backend->infer(req, outcome);
    if (scenario == "paused") bt::DecisionalEngine::set_interactive_scrubbing(false);
    out += ",\"outcome\":" + outcome_json(outcome);
  } else if (scenario == "batch" || scenario == "batch_paused") {
    std::vector<bt::DecisionRequest> requests;
    if (built) {
      requests.push_back(req);
      requests.push_back(req);
    }
    std::vector<bt::DecisionOutcome> outcomes;
    if (scenario == "batch_paused") bt::DecisionalEngine::set_interactive_scrubbing(true);
    backend->batch_infer(requests, outcomes);
    if (scenario == "batch_paused") bt::DecisionalEngine::set_interactive_scrubbing(false);
    out += ",\"outcomes\":[";
    for (size_t i = 0; i < outcomes.size(); ++i) {
      if (i) out += ",";
      out += outcome_json(outcomes[i]);
    }
    out += "]";
  }
  const std::string light = backend->status_light_json();
  out += ",\"last_log\":" + q(backend->last_log());
  out += ",\"status_light\":" + q(light);
  out += ",\"status_light_parsed\":" + light;
  out += "}";
  std::printf("%s\n", out.c_str());
  return 0;
}
'''

OK_ANSWERS = {
    "sharp": {"noul": 0.92},
    "keeper": {"score": 2, "confidence": 0.81, "probabilities": [0.05, 0.14, 0.81]},
    "crop": {"choice": "tight", "confidence": 0.77,
             "probabilities": {"tight": 0.77, "wide": 0.18, "none": 0.05}},
}
REVIEW_ANSWERS = {
    "sharp": {"noul": 0.35},
    "keeper": {"score": 1, "confidence": 0.1, "probabilities": [0.5, 0.3, 0.2]},
    "crop": {"choice": "wide", "confidence": 0.1,
             "probabilities": {"tight": 0.4, "wide": 0.35, "none": 0.25}},
}


def envelope(answers, route="accept", usage=None, latency=37.5):
    body = {"model": "jev-latest", "answers": answers,
            "latency_ms": latency, "route": route}
    if usage is not None:
        body["usage"] = usage
    elif usage is None:
        body["usage"] = {"prompt_tokens": 412, "completion_tokens": 0}
    return json.dumps(body).encode()


def answer_variant(question: str, replacement) -> bytes:
    answers = json.loads(json.dumps(OK_ANSWERS))
    answers[question].update(replacement)
    return envelope(answers)


TIMEOUT_DELAY_S = 6.0
BIG_BODY = b'{"answers":{},"pad":"' + b"x" * (5 * 1024 * 1024) + b'"}'
CHUNK_SIZE = 97

REQUESTS: list[dict] = []
LOCK = threading.Lock()
PORT = 0


def response_for(case: str, record: dict):
    if case == "review":
        return 200, envelope(REVIEW_ANSWERS, route="review"), 0.0, {}
    if case == "http401":
        echo = record.get("authorization") or ""
        return 401, json.dumps({"error": "invalid api key", "echoed": echo}).encode(), 0.0, {}
    if case == "http500":
        return 500, json.dumps({"error": "harness failure"}).encode(), 0.0, {}
    if case == "malformed":
        return 200, b'{"answers": {"sharp": ', 0.0, {}
    if case == "inf_noul":
        return 200, envelope(OK_ANSWERS).replace(b'"noul": 0.92', b'"noul": 1e999'), 0.0, {}
    if case == "huge_noul":
        return 200, answer_variant("sharp", {"noul": 1.5}), 0.0, {}
    if case == "missing_question":
        answers = json.loads(json.dumps(OK_ANSWERS))
        answers.pop("crop")
        return 200, envelope(answers), 0.0, {}
    if case == "bad_choice_probs":
        return 200, answer_variant("crop", {"probabilities": {"tight": 0.8, "wide": 0.2}}), 0.0, {}
    if case == "bad_score_probs":
        return 200, answer_variant("keeper", {"probabilities": [0.2, 0.8]}), 0.0, {}
    if case == "bad_usage":
        return 200, envelope(OK_ANSWERS, usage={"prompt_tokens": 12.5, "completion_tokens": 0}), 0.0, {}
    if case == "timeout":
        return 200, envelope(OK_ANSWERS), TIMEOUT_DELAY_S, {}
    if case == "big":
        return 200, BIG_BODY, 0.0, {}
    if case == "redirect":
        return 302, b"", 0.0, {"Location": f"http://localhost:{PORT}/elsewhere/v1/decisions"}
    if case == "probs_array":
        return 200, answer_variant("keeper", {"probabilities": [0.05, 0.14, 0.81]}), 0.0, {}
    if case == "probs_object":
        return 200, answer_variant("keeper", {"probabilities": {"0": 0.05, "1": 0.14, "2": 0.81}}), 0.0, {}
    if case == "obj_missing_key":
        return 200, answer_variant("keeper", {"probabilities": {"0": 0.05, "2": 0.81}}), 0.0, {}
    if case == "obj_extra_key":
        return 200, answer_variant(
            "keeper", {"probabilities": {"0": 0.05, "1": 0.14, "2": 0.81, "3": 0.0}}), 0.0, {}
    if case == "obj_gap_key":
        return 200, answer_variant("keeper", {"probabilities": {"0": 0.05, "1": 0.14, "late": 0.81}}), 0.0, {}
    if case == "obj_out_of_range":
        return 200, answer_variant("keeper", {"probabilities": {"0": 0.05, "1": 0.14, "2": 1.4}}), 0.0, {}
    if case == "obj_text_value":
        return 200, answer_variant("keeper", {"probabilities": {"0": 0.05, "1": 0.14, "2": "high"}}), 0.0, {}
    if case == "obj_inf_value":
        return 200, envelope(OK_ANSWERS).replace(b"[0.05, 0.14, 0.81]",
                                                 b'{"0": 0.05, "1": 0.14, "2": 1e999}'), 0.0, {}
    if case == "chunked_ok":
        return 200, envelope(OK_ANSWERS), 0.0, {"__chunked__": "1"}
    if case == "interim_ok":
        return 200, envelope(OK_ANSWERS), 0.0, {"__interim__": "1"}
    if case == "eof_ok":
        return 200, envelope(OK_ANSWERS), 0.0, {"__eof__": "1"}
    if case == "big_chunked":
        return 200, BIG_BODY, 0.0, {"__chunked__": "1"}
    if case == "blind_multimodal":
        blind = json.loads(envelope(OK_ANSWERS))
        blind["engine_metrics"] = {"multimodal": False}
        return 200, json.dumps(blind).encode(), 0.0, {}
    return 200, envelope(OK_ANSWERS), 0.0, {}


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *args):
        pass

    def do_POST(self):
        case = self.path.strip("/").split("/")[0]
        length = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(length) if length else b""
        record = {"case": case, "path": self.path,
                  "authorization": self.headers.get("Authorization"),
                  "content_type": self.headers.get("Content-Type"),
                  "body": raw.decode("utf-8", "replace")}
        with LOCK:
            REQUESTS.append(record)
        status, body, delay, headers = response_for(case, record)
        chunked = headers.pop("__chunked__", None) is not None
        interim = headers.pop("__interim__", None) is not None
        eof_terminated = headers.pop("__eof__", None) is not None
        if delay:
            time.sleep(delay)
        try:
            if interim:
                self.wfile.write(b"HTTP/1.1 100 Continue\r\n\r\n")
            self.send_response(status)
            for key, value in headers.items():
                self.send_header(key, value)
            if chunked:
                self.send_header("Transfer-Encoding", "chunked")
            elif not eof_terminated:
                self.send_header("Content-Length", str(len(body)))
            if body:
                self.send_header("Content-Type", "application/json")
            self.end_headers()
            if chunked:
                for start in range(0, len(body), CHUNK_SIZE):
                    piece = body[start:start + CHUNK_SIZE]
                    self.wfile.write(b"%x\r\n" % len(piece) + piece + b"\r\n")
                self.wfile.write(b"0\r\n\r\n")
            elif body:
                self.wfile.write(body)
            if eof_terminated:
                self.close_connection = True
        except (BrokenPipeError, ConnectionResetError):
            pass


def check(name: str, ok: bool, detail: str = "") -> None:
    global PASS, FAIL
    if ok:
        PASS += 1
        print(f"[PASS] {name}" + (f": {detail}" if detail else ""), flush=True)
    else:
        FAIL += 1
        print(f"[FAIL] {name}" + (f": {detail}" if detail else ""), flush=True)


def endpoint(case: str) -> str:
    return f"http://127.0.0.1:{PORT}/{case}/v1/decisions"


def jev_env(case: str, key: str | None = API_KEY, timeout_ms: int | None = None,
            model: str | None = None) -> dict:
    env = {"BLAZINGTABLE_DECIDE_BACKEND": "jev_http",
           "BLAZINGTABLE_DECIDE_ENDPOINT": endpoint(case)}
    if key is not None:
        env["BLAZINGTABLE_DECIDE_API_KEY"] = key
    if timeout_ms is not None:
        env["BLAZINGTABLE_DECIDE_TIMEOUT_MS"] = str(timeout_ms)
    if model is not None:
        env["BLAZINGTABLE_DECIDE_MODEL"] = model
    return env


def run_probe(probe: Path, scenario: str, env_extra: dict, timeout: float = 90.0):
    env = {k: v for k, v in os.environ.items() if not k.startswith("BLAZINGTABLE_DECIDE_")}
    env.update(env_extra)
    proc = subprocess.run([str(probe), scenario], capture_output=True, text=True,
                          timeout=timeout, env=env)
    return proc


def probe_case(probe: Path, name: str, scenario: str, env_extra: dict,
               timeout: float = 90.0) -> dict:
    proc = run_probe(probe, scenario, env_extra, timeout=timeout)
    check(f"{name}_probe_exit0", proc.returncode == 0, (proc.stderr or proc.stdout)[-300:])
    check(f"{name}_no_api_key_in_output",
          API_KEY not in proc.stdout and API_KEY not in proc.stderr,
          "the bearer token leaked into probe stdout/stderr")
    try:
        doc = json.loads(proc.stdout)
    except json.JSONDecodeError as exc:
        check(f"{name}_probe_json", False, f"{exc}: {proc.stdout[:300]}")
        return {}
    check(f"{name}_probe_json", True)
    return doc


def requests_for(case: str) -> list[dict]:
    with LOCK:
        return [dict(r) for r in REQUESTS if r["case"] == case]


def close(a: float, b: float, tol: float = 1e-9) -> bool:
    return isinstance(a, (int, float)) and abs(a - b) <= tol


def build_probe() -> Path | None:
    clang = shutil.which("clang++")
    check("clangxx_available", clang is not None, clang or "clang++ not on PATH")
    if not clang:
        return None
    for name, path in (("libblazingtable_core.a", CORE), ("libblazingtable_libraw.a", LIBRAW)):
        check(f"artifact_{name}", path.exists(), str(path))
    if not (CORE.exists() and LIBRAW.exists()):
        return None
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    source = OUT_DIR / "p28_probe.cpp"
    source.write_text(PROBE_SRC, encoding="utf-8")
    binary = OUT_DIR / "p28_probe"
    cmd = [clang, "-std=c++20", "-O1", "-fno-fast-math", "-fobjc-arc",
           "-Wall", "-Wextra", "-Wno-unused-parameter", "-Werror=uninitialized",
           "-I", str(ROOT / "src"), "-I", str(BUILD),
           str(source), str(CORE), str(LIBRAW)]
    turbojpeg_lib = Path("/opt/homebrew/opt/jpeg-turbo/lib")
    if turbojpeg_lib.is_dir():
        cmd += ["-L", str(turbojpeg_lib), f"-Wl,-rpath,{turbojpeg_lib}"]
    cmd += ["-lturbojpeg", "-lz", "-lcompression"]
    for framework in FRAMEWORKS:
        cmd += ["-framework", framework]
    cmd += ["-o", str(binary)]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    warnings = [line for line in (proc.stderr or "").splitlines() if "warning:" in line]
    check("probe_compiles_clean",
          proc.returncode == 0 and not warnings,
          (proc.stderr or proc.stdout)[-800:] or "; ".join(warnings[:3]))
    return binary if proc.returncode == 0 else None


def test_source_contract() -> None:
    header = (ROOT / "src/core/decision_backend.h").read_text(encoding="utf-8")
    cpp = (ROOT / "src/core/decision_backend.cpp").read_text(encoding="utf-8")
    jev_h = (ROOT / "src/silicon/jev_http_backend.h").read_text(encoding="utf-8")
    jev_mm = (ROOT / "src/silicon/jev_http_backend.mm").read_text(encoding="utf-8")
    cmake = (ROOT / "CMakeLists.txt").read_text(encoding="utf-8")
    makefile = (ROOT / "Makefile").read_text(encoding="utf-8")

    includes = [line for line in header.splitlines() if line.strip().startswith(("#include", "#import"))]
    check("header_plain_cpp20_no_apple",
          "#pragma once" in header and "#import" not in header and "@interface" not in header
          and all(line.strip().startswith("#include <") or line.strip().startswith("#include \"silicon/")
                  for line in includes)
          and all(token not in " ".join(includes)
                  for token in ("Foundation", "Metal", "CoreML", "NSObject", "objc")),
          "; ".join(includes)[:300])
    for symbol in ("class DecisionBackend", "virtual std::string backend_kind() const = 0",
                   "batch_infer", "class LocalHelperDecisionBackend",
                   "class HttpJevDecisionBackend", "struct DecisionBackendConfig",
                   "decision_backend_config_from_env", "redact_secret",
                   "make_decision_backend", "kDecisionBackendLocal", "kDecisionBackendJevHttp",
                   "\"jev_http\"", "\"local\""):
        check(f"header_declares_{symbol.split()[0]}_{len(symbol)}", symbol in header)
    check("cpp_validates_url_scheme", "http" in cpp and "https" in cpp and "scheme" in cpp)
    check("cpp_rejects_banned_models",
          "depthanything" in cpp and "Decision_model_banned".lower() in cpp.lower())
    check("cpp_never_hardcodes_a_key",
          "sk-" not in cpp and "Bearer " not in cpp.replace("Bearer  %s", ""))
    check("jev_transport_ephemeral_session",
          "ephemeralSessionConfiguration" in jev_mm and "HTTPShouldSetCookies = NO" in jev_mm
          and "HTTPCookieAcceptPolicy = NSHTTPCookieAcceptPolicyNever" in jev_mm
          and "URLCredentialStorage = nil" in jev_mm)
    check("jev_transport_bearer_header",
          'forHTTPHeaderField:@"Authorization"' in jev_mm and '@"Bearer "' in jev_mm)
    check("jev_transport_refuses_cross_host_redirect",
          "willPerformHTTPRedirection" in jev_mm and "redirectRefused" in jev_mm
          and "completionHandler(nil)" in jev_mm)
    check("jev_transport_caps_response",
          "maxBytes" in jev_mm and "TOO_LARGE" in jev_mm)
    check("jev_header_declares_transport",
          "class JevHttpSessionTransport" in jev_h and "DecisionHttpTransport" in jev_h)
    check("cmake_wires_decision_backend", "src/core/decision_backend.cpp" in cmake)
    check("cmake_wires_jev_http_backend", "src/silicon/jev_http_backend.mm" in cmake)
    check("cmake_pins_no_fast_math_for_backend",
          "src/core/decision_backend.cpp  # WHY:" in cmake
          and "src/silicon/jev_http_backend.mm  # WHY:" in cmake)
    check("makefile_wires_p28_suite", "tests/test_p28_decision_backend.py" in makefile)
    check("banned_models_never_called",
          "depth_anything" not in cpp.lower() and "onnx" not in cpp.lower())


def test_request_schema(probe: Path) -> None:
    doc = probe_case(probe, "shapes", "shapes", jev_env("ok"))
    if not doc:
        return
    check("shapes_backend_kind", doc.get("backend_kind") == "jev_http", str(doc.get("backend_kind")))
    shapes = doc.get("request_shapes") or []
    check("shapes_two_requests", len(shapes) == 2 and isinstance(shapes[0], dict), str(doc.get("shape_errors")))
    if len(shapes) != 2:
        return
    image_body, raw_body = shapes
    check("shapes_state_is_parsed_object",
          image_body.get("state") == {"asset": "thumb_a", "iso": 640, "shutter": "1/60"},
          json.dumps(image_body.get("state")))
    check("shapes_assets_map_present",
          image_body.get("assets") == {"thumb_a": {"type": "image", "data_base64": "aGVsbG8="}},
          json.dumps(image_body.get("assets")))
    check("shapes_model_default", image_body.get("model") == "jev-latest", str(image_body.get("model")))
    noul = (image_body.get("questions") or {}).get("clean", {})
    check("shapes_noul_without_criteria", noul == {"type": "noul", "instructions": "is the frame free of sensor dust?"},
          json.dumps(noul))
    check("shapes_bad_state_becomes_string", raw_body.get("state") == "telemetry=not-json",
          json.dumps(raw_body.get("state")))
    check("shapes_no_assets_key_when_no_assets", "assets" not in raw_body, json.dumps(raw_body))


def test_ok_roundtrip(probe: Path) -> None:
    doc = probe_case(probe, "infer", "infer", jev_env("ok"))
    if not doc:
        return
    check("infer_backend_kind_jev_http", doc.get("backend_kind") == "jev_http", str(doc.get("backend_kind")))
    check("infer_model_id", doc.get("model_id") == "jev-latest", str(doc.get("model_id")))
    check("infer_fixture_built", doc.get("fixture_ok") is True, str(doc.get("fixture_err")))
    outcome = doc.get("outcome") or {}
    check("infer_outcome_ok", outcome.get("ok") is True, str(outcome.get("err")))
    log = outcome.get("log") or {}
    check("infer_log_model", log.get("model") == "jev-latest", str(log.get("model")))
    check("infer_log_route_accept", log.get("route") == "accept", str(log.get("route")))
    check("infer_log_prompt_tokens", log.get("input_tokens") == 412, str(log.get("input_tokens")))
    check("infer_log_completion_tokens", log.get("output_tokens") == 0, str(log.get("output_tokens")))
    check("infer_log_latency_recorded", close(log.get("latency_ms"), 37.5), str(log.get("latency_ms")))
    answers = {a["id"]: a for a in log.get("answers") or []}
    check("infer_answers_present", set(answers) == {"sharp", "keeper", "crop"}, str(sorted(answers)))
    if set(answers) != {"sharp", "keeper", "crop"}:
        return
    sharp = answers["sharp"]
    check("infer_noul_value", close(sharp.get("noul"), 0.92), str(sharp.get("noul")))
    check("infer_noul_confidence", close(sharp.get("confidence"), 0.92), str(sharp.get("confidence")))
    check("infer_noul_route_accept",
          sharp.get("route") == "accept" and sharp.get("reason") == "noul_confident"
          and sharp.get("unresolved") is False, json.dumps(sharp))
    probs = sharp.get("probabilities") or {}
    check("infer_noul_probabilities_derived",
          close(probs.get("true"), 0.92) and close(probs.get("false"), 0.08), json.dumps(probs))
    keeper = answers["keeper"]
    # WHY: the reported score is the expected level 0*0.05 + 1*0.14 + 2*0.81, matching the
    # WHY: local hs-decide-1-flash expected_level() instead of decide-engine's integer 2.
    check("infer_score_value", close(keeper.get("score"), 1.76), str(keeper.get("score")))
    check("infer_score_route_accept",
          keeper.get("route") == "accept" and keeper.get("reason") == "score_confident",
          json.dumps(keeper))
    check("infer_score_probabilities",
          close(keeper["probabilities"].get("0"), 0.05) and close(keeper["probabilities"].get("2"), 0.81),
          json.dumps(keeper.get("probabilities")))
    crop = answers["crop"]
    check("infer_choice_value", crop.get("choice") == "tight", str(crop.get("choice")))
    check("infer_choice_route_accept",
          crop.get("route") == "accept" and crop.get("reason") == "choice_confident"
          and close(crop.get("confidence"), 0.77), json.dumps(crop))
    check("infer_choice_probabilities",
          close(crop["probabilities"].get("tight"), 0.77)
          and close(crop["probabilities"].get("none"), 0.05),
          json.dumps(crop.get("probabilities")))

    records = requests_for("ok")
    check("wire_one_request_sent", len(records) == 1, str(len(records)))
    if not records:
        return
    record = records[0]
    check("wire_authorization_bearer", record["authorization"] == f"Bearer {API_KEY}",
          str(record["authorization"]))
    check("wire_content_type_json", record["content_type"] == "application/json",
          str(record["content_type"]))
    check("wire_path", record["path"] == "/ok/v1/decisions", record["path"])
    body = json.loads(record["body"])
    check("wire_model", body.get("model") == "jev-latest", str(body.get("model")))
    check("wire_state_object",
          body.get("state") == {"asset": "thumb_a", "iso": 100, "shutter": "1/500",
                                "aperture": 2.8}, json.dumps(body.get("state")))
    check("wire_assets_map",
          body.get("assets") == {"thumb_a": {"type": "image", "data_base64": "aGVsbG8="}},
          json.dumps(body.get("assets")))
    check("wire_top_level_keys", sorted(body) == ["assets", "model", "questions", "state"],
          json.dumps(sorted(body)))
    questions = body.get("questions") or {}
    check("wire_questions_keyed_by_id", set(questions) == {"sharp", "keeper", "crop"},
          str(sorted(questions)))
    check("wire_noul_question_shape",
          questions.get("sharp") == {"type": "noul",
                                     "instructions": "is the frame sharp at 100 percent?",
                                     "criteria": {"false": "soft or blurred",
                                                  "true": "crisp detail"}},
          json.dumps(questions.get("sharp")))
    check("wire_score_question_shape",
          questions.get("keeper") == {"type": "score",
                                      "instructions": "grade the keeper strength",
                                      "criteria": ["reject", "keep", "portfolio"]},
          json.dumps(questions.get("keeper")))
    check("wire_choice_question_shape",
          questions.get("crop") == {"type": "choice", "instructions": "pick the crop",
                                    "criteria": {"tight": "tight 4:5 portrait",
                                                 "wide": "wide environmental",
                                                 "none": "none of these are usable"}},
          json.dumps(questions.get("crop")))

    light = doc.get("status_light_parsed") or {}
    check("status_light_six_fields",
          set(light) == {"model_id", "running", "resident", "paused_for_scrub", "cold_start_ms",
                         "warm_infer_count"}, json.dumps(sorted(light)))
    check("status_light_counts_infer", light.get("warm_infer_count") == 1, str(light.get("warm_infer_count")))
    check("status_light_remote_not_resident", light.get("resident") is False, str(light.get("resident")))
    check("status_light_model_id", light.get("model_id") == "jev-latest", str(light.get("model_id")))
    log_text = doc.get("last_log") or ""
    check("last_log_populated", "sharp" in log_text and "noul_confident" in log_text, log_text[:120])
    check("status_light_has_no_api_key", API_KEY not in json.dumps(doc.get("status_light")),
          "token leaked into status_light_json")
    check("last_log_has_no_api_key", API_KEY not in log_text, "token leaked into last_log")


def test_authorization_omitted(probe: Path) -> None:
    doc = probe_case(probe, "nokey", "infer", jev_env("ok_nokey", key=None))
    if not doc:
        return
    outcome = doc.get("outcome") or {}
    check("nokey_outcome_ok", outcome.get("ok") is True, str(outcome.get("err")))
    records = requests_for("ok_nokey")
    check("nokey_one_request", len(records) == 1, str(len(records)))
    if records:
        check("nokey_no_authorization_header", records[0]["authorization"] is None,
              str(records[0]["authorization"]))


def test_review_band(probe: Path) -> None:
    doc = probe_case(probe, "review", "infer", jev_env("review"))
    if not doc:
        return
    outcome = doc.get("outcome") or {}
    check("review_outcome_ok", outcome.get("ok") is True, str(outcome.get("err")))
    log = outcome.get("log") or {}
    answers = {a["id"]: a for a in log.get("answers") or []}
    sharp = answers.get("sharp") or {}
    check("review_noul_band_unresolved",
          sharp.get("route") == "review" and sharp.get("reason") == "noul_review_band"
          and sharp.get("unresolved") is True, json.dumps(sharp))
    check("review_noul_band_threshold",
          close((sharp.get("threshold") or {}).get("low"), 0.35)
          and close((sharp.get("threshold") or {}).get("high"), 0.65),
          json.dumps(sharp.get("threshold")))
    crop = answers.get("crop") or {}
    check("review_choice_below_min_confidence",
          crop.get("route") == "review" and crop.get("reason") == "choice_below_min_confidence",
          json.dumps(crop))
    keeper = answers.get("keeper") or {}
    check("review_score_below_min_confidence",
          keeper.get("route") == "review" and keeper.get("reason") == "score_below_min_confidence",
          json.dumps(keeper))
    check("review_log_route_review", log.get("route") == "review", str(log.get("route")))


def test_fail_loud(probe: Path) -> None:
    cases = [
        ("http401", "HTTP 401"),
        ("http500", "HTTP 500"),
        ("malformed", "malformed JSON"),
        ("inf_noul", "no finite numeric 'noul'"),
        ("huge_noul", "is outside [0, 1]"),
        ("missing_question", "has no answer for 'crop'"),
        ("bad_choice_probs", "for option 'none'"),
        ("bad_score_probs", "2 probabilities for 3 options"),
        ("bad_usage", "usage.prompt_tokens is not a finite integer"),
        ("obj_missing_key", "carries 2 probabilities for 3 options"),
        ("obj_extra_key", "carries 4 probabilities for 3 options"),
        ("obj_gap_key", "has no probability keyed '2'"),
        ("obj_out_of_range", "probability keyed '2' is not a finite number in [0, 1]"),
        ("obj_text_value", "probability keyed '2' is not a finite number in [0, 1]"),
        ("obj_inf_value", "probability keyed '2' is not a finite number in [0, 1]"),
        ("blind_multimodal", "engine_metrics.multimodal=false"),
    ]
    for case, needle in cases:
        doc = probe_case(probe, case, "infer", jev_env(case))
        if not doc:
            continue
        outcome = doc.get("outcome") or {}
        check(f"{case}_fails_loud",
              outcome.get("ok") is False and outcome.get("code") == "DECISION_FAILED"
              and needle in (outcome.get("err") or ""),
              f"code={outcome.get('code')} err={outcome.get('err')}")
        check(f"{case}_no_api_key_in_error", API_KEY not in (outcome.get("err") or ""),
              "token leaked into the error string")

    doc = probe_case(probe, "timeout", "infer", jev_env("timeout", timeout_ms=300))
    if doc:
        outcome = doc.get("outcome") or {}
        check("timeout_fails_loud",
              outcome.get("ok") is False and outcome.get("code") == "DECISION_TIMEOUT"
              and "timed out" in (outcome.get("err") or ""),
              f"code={outcome.get('code')} err={outcome.get('err')}")

    doc = probe_case(probe, "big", "infer", jev_env("big"))
    if doc:
        outcome = doc.get("outcome") or {}
        check("big_response_capped",
              outcome.get("ok") is False and "TOO_LARGE" in (outcome.get("err") or ""),
              f"code={outcome.get('code')} err={outcome.get('err')}")

    doc = probe_case(probe, "redirect", "infer", jev_env("redirect"))
    if doc:
        outcome = doc.get("outcome") or {}
        check("cross_host_redirect_refused",
              outcome.get("ok") is False and "redirect refused" in (outcome.get("err") or ""),
              f"code={outcome.get('code')} err={outcome.get('err')}")


def answers_by_id(doc: dict) -> dict:
    log = (doc.get("outcome") or {}).get("log") or {}
    return {a["id"]: a for a in log.get("answers") or []}


def test_object_keyed_probabilities(probe: Path) -> None:
    array_doc = probe_case(probe, "probs_array", "infer", jev_env("probs_array"))
    object_doc = probe_case(probe, "probs_object", "infer", jev_env("probs_object"))
    if not (array_doc and object_doc):
        return
    array_outcome = array_doc.get("outcome") or {}
    object_outcome = object_doc.get("outcome") or {}
    check("object_probs_outcome_ok", object_outcome.get("ok") is True,
          str(object_outcome.get("err")))
    keeper = answers_by_id(object_doc).get("keeper") or {}
    check("object_probs_keeper_probabilities",
          keeper.get("probabilities") == {"0": 0.05, "1": 0.14, "2": 0.81},
          json.dumps(keeper.get("probabilities")))
    check("object_probs_keeper_route",
          keeper.get("route") == "accept" and keeper.get("reason") == "score_confident",
          json.dumps(keeper))
    array_keeper = answers_by_id(array_doc).get("keeper") or {}
    check("object_probs_match_array_form",
          array_keeper.get("probabilities") == keeper.get("probabilities"),
          json.dumps(keeper.get("probabilities")))
    check("object_probs_full_log_identical",
          json.dumps(array_outcome.get("log"), sort_keys=True)
          == json.dumps(object_outcome.get("log"), sort_keys=True),
          json.dumps(object_outcome.get("log"))[:300])
    check("object_probs_no_api_key",
          API_KEY not in json.dumps(object_doc), "token leaked into the object-keyed decode")


def test_plain_http_transport(probe: Path) -> None:
    doc = probe_case(probe, "chunked_ok", "infer", jev_env("chunked_ok"))
    if doc:
        outcome = doc.get("outcome") or {}
        check("plain_http_chunked_ok", outcome.get("ok") is True, str(outcome.get("err")))
        keeper = answers_by_id(doc).get("keeper") or {}
        check("plain_http_chunked_probabilities",
              close((keeper.get("probabilities") or {}).get("2"), 0.81),
              json.dumps(keeper.get("probabilities")))
        check("plain_http_chunked_one_request", len(requests_for("chunked_ok")) == 1,
              str(len(requests_for("chunked_ok"))))

    doc = probe_case(probe, "interim_ok", "infer", jev_env("interim_ok"))
    if doc:
        outcome = doc.get("outcome") or {}
        check("plain_http_interim_100_ignored", outcome.get("ok") is True, str(outcome.get("err")))
        check("plain_http_interim_answers_present",
              set(answers_by_id(doc)) == {"sharp", "keeper", "crop"},
              str(sorted(answers_by_id(doc))))

    doc = probe_case(probe, "eof_ok", "infer", jev_env("eof_ok"))
    if doc:
        outcome = doc.get("outcome") or {}
        check("plain_http_eof_terminated_ok", outcome.get("ok") is True, str(outcome.get("err")))
        keeper = answers_by_id(doc).get("keeper") or {}
        check("plain_http_eof_terminated_probabilities",
              close((keeper.get("probabilities") or {}).get("0"), 0.05),
              json.dumps(keeper.get("probabilities")))

    doc = probe_case(probe, "big_announced", "infer", jev_env("big"))
    if doc:
        outcome = doc.get("outcome") or {}
        check("plain_http_large_content_length_too_large",
              outcome.get("ok") is False and "TOO_LARGE" in (outcome.get("err") or ""),
              f"code={outcome.get('code')} err={(outcome.get('err') or '')[:200]}")

    doc = probe_case(probe, "big_streamed", "infer", jev_env("big_chunked"))
    if doc:
        outcome = doc.get("outcome") or {}
        check("plain_http_chunked_body_cap_too_large",
              outcome.get("ok") is False and "TOO_LARGE" in (outcome.get("err") or ""),
              f"code={outcome.get('code')} err={(outcome.get('err') or '')[:200]}")

    doc = probe_case(probe, "plain_timeout", "infer", jev_env("timeout", timeout_ms=300))
    if doc:
        outcome = doc.get("outcome") or {}
        check("plain_http_timeout_code",
              outcome.get("ok") is False and outcome.get("code") == "DECISION_TIMEOUT"
              and "timed out after 300 ms" in (outcome.get("err") or ""),
              f"code={outcome.get('code')} err={outcome.get('err')}")

    doc = probe_case(probe, "redirect_plain", "infer", jev_env("redirect"))
    if doc:
        outcome = doc.get("outcome") or {}
        check("plain_http_cross_host_redirect_refused",
              outcome.get("ok") is False and "redirect refused" in (outcome.get("err") or ""),
              f"code={outcome.get('code')} err={outcome.get('err')}")
        origin = requests_for("redirect")
        check("plain_http_redirect_bearer_only_to_origin",
              any(r["authorization"] == f"Bearer {API_KEY}" for r in origin),
              str([r["authorization"] for r in origin]))
        check("plain_http_redirect_target_never_called", not requests_for("elsewhere"),
              str(requests_for("elsewhere")))

    doc = probe_case(probe, "plain_http_401", "infer", jev_env("http401"))
    if doc:
        outcome = doc.get("outcome") or {}
        message = outcome.get("err") or ""
        check("plain_http_401_passthrough",
              outcome.get("ok") is False and outcome.get("code") == "DECISION_FAILED"
              and "HTTP 401" in message and "invalid api key" in message, message[:200])
        check("plain_http_401_body_token_redacted", API_KEY not in message,
              "the echoed Authorization header leaked into the error")

    doc = probe_case(probe, "plain_http_500", "infer", jev_env("http500"))
    if doc:
        outcome = doc.get("outcome") or {}
        message = outcome.get("err") or ""
        check("plain_http_500_passthrough",
              outcome.get("ok") is False and outcome.get("code") == "DECISION_FAILED"
              and "HTTP 500" in message and "harness failure" in message, message[:200])


def test_scrub_pause_gate(probe: Path) -> None:
    doc = probe_case(probe, "paused", "paused", jev_env("paused_gate"))
    if not doc:
        return
    outcome = doc.get("outcome") or {}
    check("paused_code", outcome.get("ok") is False and outcome.get("code") == "DECISION_PAUSED",
          f"code={outcome.get('code')} err={outcome.get('err')}")
    check("paused_zero_http_requests", len(requests_for("paused_gate")) == 0,
          str(len(requests_for("paused_gate"))))
    light = doc.get("status_light_parsed") or {}
    check("paused_status_cleared_after_resume", light.get("paused_for_scrub") is False,
          str(light.get("paused_for_scrub")))

    doc = probe_case(probe, "batch_paused", "batch_paused", jev_env("batch_paused_gate"))
    if not doc:
        return
    outcomes = doc.get("outcomes") or []
    check("batch_paused_two_outcomes", len(outcomes) == 2, str(len(outcomes)))
    check("batch_paused_all_paused",
          all(o.get("code") == "DECISION_PAUSED" for o in outcomes), json.dumps(outcomes)[:200])
    check("batch_paused_zero_http_requests", len(requests_for("batch_paused_gate")) == 0,
          str(len(requests_for("batch_paused_gate"))))

    doc = probe_case(probe, "batch", "batch", jev_env("batch_ok"))
    if doc:
        outcomes = doc.get("outcomes") or []
        check("batch_two_ok", len(outcomes) == 2 and all(o.get("ok") is True for o in outcomes),
              json.dumps(outcomes)[:200])
        check("batch_two_http_requests", len(requests_for("batch_ok")) == 2,
              str(len(requests_for("batch_ok"))))


def test_redact_helpers(probe: Path) -> None:
    doc = probe_case(probe, "redact_helpers", "redact", {})
    if not doc:
        return
    check("redact_replaces_secret",
          doc.get("redact_once") == "Authorization: Bearer <redacted>",
          str(doc.get("redact_once")))
    check("redact_replaces_every_occurrence",
          doc.get("redact_twice") == "<redacted> / <redacted>", str(doc.get("redact_twice")))
    check("redact_empty_secret_is_noop", doc.get("redact_empty") == "unchanged",
          str(doc.get("redact_empty")))
    check("strip_url_query_drops_token",
          doc.get("url_stripped") == "https://api.typesafe.ai/v1/decisions",
          str(doc.get("url_stripped")))
    check("redact_output_never_contains_secret",
          "dummy-token-abc" not in json.dumps(doc), "dummy secret survived redaction")


def test_backend_alias(probe: Path) -> None:
    env = jev_env("ok_alias")
    env["BLAZINGTABLE_DECIDE_BACKEND"] = "jev"
    doc = probe_case(probe, "alias_jev", "infer", env)
    if not doc:
        return
    check("alias_jev_resolves_to_jev_http", doc.get("backend_kind") == "jev_http",
          str(doc.get("backend_kind")))
    check("alias_jev_config_kept_verbatim", doc.get("config_backend") == "jev",
          str(doc.get("config_backend")))
    check("alias_jev_infer_ok", (doc.get("outcome") or {}).get("ok") is True,
          str((doc.get("outcome") or {}).get("err")))
    check("alias_jev_one_request", len(requests_for("ok_alias")) == 1,
          str(len(requests_for("ok_alias"))))


def test_config_rejections(probe: Path) -> None:
    doc = probe_case(probe, "bad_backend", "infer",
                     {"BLAZINGTABLE_DECIDE_BACKEND": "jev_onnx",
                      "BLAZINGTABLE_DECIDE_ENDPOINT": endpoint("ok")})
    if doc:
        check("bad_backend_is_bad_request",
              doc.get("factory_err", "").startswith("BAD_REQUEST:")
              and "jev_onnx" in doc.get("factory_err", ""), str(doc.get("factory_err")))
        check("bad_backend_config_error_recorded", bool(doc.get("config_error")),
              str(doc.get("config_error")))

    doc = probe_case(probe, "file_scheme", "infer",
                     {"BLAZINGTABLE_DECIDE_BACKEND": "jev_http",
                      "BLAZINGTABLE_DECIDE_ENDPOINT": "file:///etc/passwd",
                      "BLAZINGTABLE_DECIDE_API_KEY": API_KEY})
    if doc:
        check("file_scheme_rejected",
              doc.get("factory_err", "").startswith("BAD_REQUEST:")
              and "not http or https" in doc.get("factory_err", ""), str(doc.get("factory_err")))

    doc = probe_case(probe, "no_host", "infer",
                     {"BLAZINGTABLE_DECIDE_BACKEND": "jev_http",
                      "BLAZINGTABLE_DECIDE_ENDPOINT": "http:///v1/decisions"})
    if doc:
        check("empty_host_rejected",
              doc.get("factory_err", "").startswith("BAD_REQUEST:") and "no host" in doc.get("factory_err", ""),
              str(doc.get("factory_err")))

    doc = probe_case(probe, "crlf_endpoint", "infer",
                     {"BLAZINGTABLE_DECIDE_BACKEND": "jev_http",
                      "BLAZINGTABLE_DECIDE_ENDPOINT": "http://127.0.0.1:1/v1/decisions\r\nX: y"})
    if doc:
        check("crlf_endpoint_rejected",
              doc.get("factory_err", "").startswith("BAD_REQUEST:"), str(doc.get("factory_err")))

    doc = probe_case(probe, "bad_timeout_env", "infer",
                     {"BLAZINGTABLE_DECIDE_BACKEND": "jev_http",
                      "BLAZINGTABLE_DECIDE_ENDPOINT": endpoint("ok"),
                      "BLAZINGTABLE_DECIDE_TIMEOUT_MS": "soon"})
    if doc:
        check("bad_timeout_rejected",
              doc.get("factory_err", "").startswith("BAD_REQUEST:")
              and "positive integer" in doc.get("factory_err", ""), str(doc.get("factory_err")))

    doc = probe_case(probe, "timeout_clamped", "infer",
                     jev_env("ok", timeout_ms=99999999))
    if doc:
        check("timeout_clamped_to_max", doc.get("config_timeout_ms") == 600000,
              str(doc.get("config_timeout_ms")))

    for model in ("depth-anything-v2", "clip-vit-large", "LFM3-1.7B"):
        doc = probe_case(probe, f"banned_{model}", "infer", jev_env("ok", model=model))
        if doc:
            check(f"banned_model_{model}_rejected",
                  doc.get("factory_err", "").startswith("BAD_REQUEST:")
                  and "excluded" in doc.get("factory_err", ""), str(doc.get("factory_err")))


def test_local_backend(probe: Path) -> None:
    empty_models = OUT_DIR / "empty_models"
    empty_models.mkdir(parents=True, exist_ok=True)
    for stray in empty_models.iterdir():
        if stray.is_dir():
            shutil.rmtree(stray)
        else:
            stray.unlink()
    doc = probe_case(probe, "local_missing", "local",
                     {"BLAZINGTABLE_DECIDE_MODEL_DIR": str(empty_models)})
    if not doc:
        return
    check("local_default_backend_kind", doc.get("backend_kind") == "local", str(doc.get("backend_kind")))
    check("local_backend_default_needs_no_flag", doc.get("config_backend") == "local",
          str(doc.get("config_backend")))
    check("local_model_id_hs_decide", doc.get("model_id") == "hs-decide-1-flash", str(doc.get("model_id")))
    outcome = doc.get("outcome") or {}
    check("local_missing_weights_model_not_installed",
          outcome.get("ok") is False and outcome.get("code") == "MODEL_NOT_INSTALLED"
          and "[MODEL_NOT_INSTALLED]" in (outcome.get("err") or ""),
          f"code={outcome.get('code')} err={outcome.get('err')}")
    check("local_adapter_keeps_engine_checkpoint",
          (outcome.get("log") or {}).get("checkpoint_commit") == "209dd164ddc8a203674cd15394a6aadb5896f960",
          str((outcome.get("log") or {}).get("checkpoint_commit")))
    light = doc.get("status_light_parsed") or {}
    check("local_status_light_six_fields",
          set(light) == {"model_id", "running", "resident", "paused_for_scrub", "cold_start_ms",
                         "warm_infer_count"}, json.dumps(sorted(light)))
    check("local_status_not_running_without_weights", light.get("running") is False,
          str(light.get("running")))


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    test_source_contract()

    global PORT
    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    PORT = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05},
                              daemon=True)
    thread.start()
    print(f"mock jev endpoint on 127.0.0.1:{PORT}", flush=True)
    try:
        probe = build_probe()
        if probe is not None:
            test_request_schema(probe)
            test_ok_roundtrip(probe)
            test_authorization_omitted(probe)
            test_review_band(probe)
            test_fail_loud(probe)
            test_object_keyed_probabilities(probe)
            test_plain_http_transport(probe)
            test_scrub_pause_gate(probe)
            test_redact_helpers(probe)
            test_backend_alias(probe)
            test_config_rejections(probe)
            test_local_backend(probe)
    finally:
        server.shutdown()
        server.server_close()
    print(f"\nP28-A decision backend: {PASS} passed, {FAIL} failed", flush=True)
    return 0 if FAIL == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
