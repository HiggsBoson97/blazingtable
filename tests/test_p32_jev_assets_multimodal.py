#!/usr/bin/env python3
"""P32-1 — jev_http canonical "assets" wire format, blind-answer guard and keeper EV parity.

Compiles a focused C++ probe against blazingtable_core and drives the real backend against an
ephemeral 127.0.0.1 mock of the decide-engine oracle:

  * the POST /v1/decisions body carries named images in the typed "assets" map
    ({"frame-0": {"type": "image", "data_base64": ...}}), never the legacy "images" map that
    decide-engine ignored with HTTP 200 and engine_metrics.multimodal=false;
  * a response whose engine_metrics.multimodal is explicitly false fails loud with
    DECISION_FAILED instead of decoding as a confident blind verdict, while a response that
    omits engine_metrics (minimal mocks, other Jev servers) keeps decoding;
  * a score answer reports the expected level sum(level * p[level]) of its distribution, the
    same expected_level() the local hs-decide-1-flash helper reports, so keeper EV is
    comparable across backends; a distribution that does not sum near 1 falls back to the
    reported score;
  * an optional live pass (BLAZINGTABLE_P32_LIVE_JEV_URL) proves the oracle really sees the
    frame: BLACK vs WHITE vs a real .ARW through the shipped CLI, plus a direct canonical POST
    that reports engine_metrics.multimodal=true.
"""
from __future__ import annotations

import base64
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "bench"))
import btio  # noqa: E402  (shared PNG fixture writer)

BUILD = ROOT / "build"
CLI = BUILD / "blazingtable"
CORE = BUILD / "libblazingtable_core.a"
LIBRAW = BUILD / "third_party/libraw/libblazingtable_libraw.a"
OUT_DIR = Path(tempfile.gettempdir()) / "bt_p32_jev_assets"

FRAMEWORKS = ("Foundation", "Metal", "MetalPerformanceShaders", "MetalKit", "CoreGraphics",
              "ImageIO", "CoreImage", "CoreVideo", "CoreML", "Vision", "Accelerate",
              "UniformTypeIdentifiers", "QuartzCore", "AppKit")

API_KEY = "sk-jev-p32-harness-SECRET-91c4de"

# WHY: P32-2 withholds these four uncalibrated telemetry proxies from the decisional state
# WHY: packet: the policy already blends 0.20 * telemetry on its own, and sending them
# WHY: anchored d1-2B against its own pixels (keeper 4.33 -> 5.26, blur 0.76 -> 0.37 on 100
# WHY: real ARW frames once dropped).
POISON_STATE_KEYS = ("raw_sharpness", "focus_sharpness", "mean_luma", "iso")
KEPT_STATE_KEYS = ("frame", "thumb_w", "thumb_h", "face_count", "eyes_open",
                   "eye_closed_confidence", "highlight_clip_pct", "shadow_clip_pct")

# WHY: the ten-level cull ladder distribution measured on the template path; its expected
# WHY: level is exactly 6.0 while decide-engine reports the integer 8 beside it.
KEEPER_EV_PROBS = [0.02, 0.03, 0.04, 0.06, 0.08, 0.11, 0.16, 0.22, 0.18, 0.10]
KEEPER_EV_EXPECTED = 6.0
KEEPER_WIRE_SCORE = 8
ODD_SUM_PROBS = [0.05] * 10
ODD_SUM_WIRE_SCORE = 7

PASS = 0
FAIL = 0
SKIP = 0
REQUESTS: list[dict] = []
LOCK = threading.Lock()
PORT = 0

PROBE_SRC = r'''
#include <cstdio>
#include <memory>
#include <string>

#include "core/decision_backend.h"
#include "core/json.h"

namespace {

std::string q(const std::string& value) {
  std::string out;
  bt::json_write_string(out, value);
  return out;
}

bool build_request(bt::DecisionRequest& req, std::string& err) {
  bt::DecisionRequestBuilder builder(
      "{\"frame\":\"frame-0\",\"iso\":400,\"thumb_w\":384,\"thumb_h\":256}");
  builder.add_image_base64("frame-0", "aGVsbG8=");
  builder.add_noul("underexposed", "is the frame underexposed by at least one stop?");
  builder.add_score("keeper", "rate the frame as a keeper",
                    {"1 = reject", "2 = poor", "3 = below average", "4 = average",
                     "5 = decent", "6 = good", "7 = strong", "8 = very good",
                     "9 = excellent", "10 = portfolio-grade keeper"});
  builder.set_long_side(384);
  if (!builder.ok()) {
    err = builder.error();
    return false;
  }
  return builder.build(req, err);
}

bt::DecisionRequest plain_request() {
  bt::DecisionRequest req;
  req.state_json = "{\"frame\":\"frame-0\"}";
  bt::DecisionQuestion keep;
  keep.id = "underexposed";
  keep.kind = bt::DecisionKind::Noul;
  keep.instructions = "is the frame underexposed by at least one stop?";
  keep.options = {"false", "true"};
  req.questions.push_back(keep);
  return req;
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
  std::string out = "{\"scenario\":" + q(scenario) + ",\"factory_err\":" + q(factory_err);
  if (backend == nullptr) {
    out += "}";
    std::printf("%s\n", out.c_str());
    return 0;
  }
  out += ",\"backend_kind\":" + q(backend->backend_kind());

  bt::DecisionRequest with_image;
  const bt::DecisionRequest no_image = plain_request();
  std::string image_err;
  const bool image_ok = build_request(with_image, image_err);
  const bool plain_ok = true;
  out += ",\"fixture_ok\":" + std::string(image_ok ? "true" : "false");
  out += ",\"fixture_err\":" + q(image_err);

  if (scenario == "shapes") {
    bt::HttpJevDecisionBackend* jev = dynamic_cast<bt::HttpJevDecisionBackend*>(backend.get());
    if (jev == nullptr) {
      out += ",\"shape_errors\":[\"backend is not HttpJevDecisionBackend\"]}";
      std::printf("%s\n", out.c_str());
      return 0;
    }
    std::string err_a;
    std::string err_b;
    const std::string json_a = image_ok ? jev->request_json(with_image, err_a) : std::string();
    const std::string json_b = plain_ok ? jev->request_json(no_image, err_b) : std::string();
    out += ",\"shape_errors\":[" + q(err_a) + "," + q(err_b) + "]";
    out += ",\"request_shapes\":[" + json_a + "," + json_b + "]";
    out += "}";
    std::printf("%s\n", out.c_str());
    return 0;
  }

  const bt::DecisionRequest& req = scenario == "noasset" ? no_image : with_image;
  const bool built = scenario == "noasset" ? plain_ok : image_ok;
  (void)plain_ok;
  bt::DecisionOutcome outcome;
  if (built) backend->infer(req, outcome);
  out += ",\"outcome\":" + outcome_json(outcome);
  out += "}";
  std::printf("%s\n", out.c_str());
  return 0;
}
'''


def check(name: str, ok: bool, detail: str = "") -> bool:
    global PASS, FAIL
    if ok:
        PASS += 1
        print(f"[PASS] {name}" + (f": {detail}" if detail else ""), flush=True)
    else:
        FAIL += 1
        print(f"[FAIL] {name}" + (f": {detail}" if detail else ""), flush=True)
    return bool(ok)


def skip(name: str, why: str) -> None:
    global SKIP
    SKIP += 1
    print(f"[SKIP] {name}: {why}", flush=True)


def close(a, b, tol: float = 1e-9) -> bool:
    return isinstance(a, (int, float)) and abs(float(a) - float(b)) <= tol


def expected_level(probabilities) -> float:
    """The expected level sum(level * p[level]) of a score distribution."""
    return sum(level * probability for level, probability in enumerate(probabilities))


def keeper_base_answers() -> dict:
    return {
        "underexposed": {"noul": 0.12},
        "keeper": {"score": KEEPER_WIRE_SCORE, "confidence": 0.81,
                   "probabilities": {str(level): value
                                     for level, value in enumerate(KEEPER_EV_PROBS)}},
    }


def envelope(answers: dict, metrics: dict | None = None) -> bytes:
    body = {"model": "d1-2B", "answers": answers, "latency_ms": 12.5,
            "usage": {"prompt_tokens": 96, "completion_tokens": 0}}
    if metrics is not None:
        body["engine_metrics"] = metrics
    return json.dumps(body).encode()


def response_for(case: str) -> bytes:
    if case == "poison":
        answers = {"blur": {"noul": 0.06},
                   "keeper": {"score": KEEPER_WIRE_SCORE, "confidence": 0.87,
                              "probabilities": {str(level): value
                                                for level, value in enumerate(KEEPER_EV_PROBS)}},
                   "underexposed": {"noul": 0.12},
                   "highlights_clipped": {"noul": 0.04},
                   "noisy": {"noul": 0.09}}
        return envelope(answers, {"multimodal": True, "total_ms": 42.5})
    if case == "vision":
        return envelope(keeper_base_answers(), {"multimodal": True, "total_ms": 42.5})
    if case == "blind":
        return envelope(keeper_base_answers(), {"multimodal": False, "total_ms": 40.0})
    if case == "nometrics":
        return envelope(keeper_base_answers())
    if case == "ev_array":
        answers = keeper_base_answers()
        answers["keeper"]["probabilities"] = list(KEEPER_EV_PROBS)
        return envelope(answers)
    if case == "odd_sum":
        answers = keeper_base_answers()
        answers["keeper"] = {"score": ODD_SUM_WIRE_SCORE, "confidence": 0.9,
                             "probabilities": list(ODD_SUM_PROBS)}
        return envelope(answers)
    return envelope(keeper_base_answers(), {"multimodal": True, "total_ms": 42.5})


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
        body = response_for(case)
        try:
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass


def requests_for(case: str) -> list[dict]:
    with LOCK:
        return [dict(r) for r in REQUESTS if r["case"] == case]


def endpoint(case: str) -> str:
    return f"http://127.0.0.1:{PORT}/{case}/v1/decisions"


def jev_env(case: str) -> dict:
    return {"BLAZINGTABLE_DECIDE_BACKEND": "jev_http",
            "BLAZINGTABLE_DECIDE_ENDPOINT": endpoint(case),
            "BLAZINGTABLE_DECIDE_API_KEY": API_KEY,
            "BLAZINGTABLE_DECIDE_MODEL": "d1-2B"}


def base_env() -> dict:
    return {key: value for key, value in os.environ.items()
            if not key.startswith("BLAZINGTABLE_DECIDE_")}


def probe_case(probe: Path, name: str, scenario: str, env_extra: dict) -> dict:
    env = base_env()
    env.update(env_extra)
    proc = subprocess.run([str(probe), scenario], capture_output=True, text=True,
                          timeout=120, env=env)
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
    source = OUT_DIR / "p32_probe.cpp"
    source.write_text(PROBE_SRC, encoding="utf-8")
    binary = OUT_DIR / "p32_probe"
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
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=900)
    warnings = [line for line in (proc.stderr or "").splitlines() if "warning:" in line]
    check("probe_compiles_clean",
          proc.returncode == 0 and not warnings,
          (proc.stderr or proc.stdout)[-800:] or "; ".join(warnings[:3]))
    return binary if proc.returncode == 0 else None


def test_source_contract() -> None:
    cpp = (ROOT / "src/core/decision_backend.cpp").read_text(encoding="utf-8")
    engine = (ROOT / "src/silicon/decisional_engine.mm").read_text(encoding="utf-8")
    worker = (ROOT / "tools/decide_worker.py").read_text(encoding="utf-8")
    makefile = (ROOT / "Makefile").read_text(encoding="utf-8")

    check("cpp_emits_canonical_assets_key", '"assets"' in cpp)
    check("cpp_emits_typed_image_asset",
          r'type\":\"image' in cpp and r'data_base64\":' in cpp)
    check("cpp_drops_legacy_images_key", '\\"images\\"' not in cpp)
    check("cpp_matches_decisional_engine_asset_shape",
          r'\"type\":\"image\",\"data_base64\"' in engine)
    check("cpp_guard_names_multimodal_false", "multimodal=false" in cpp
          and 'get("multimodal")' in cpp)
    check("cpp_score_uses_expected_level",
          "expected_level" in cpp and "0.98" in cpp and "1.02" in cpp)
    check("worker_reports_expected_level", "def expected_level(" in worker)
    check("makefile_wires_p32_suite", "tests/test_p32_jev_assets_multimodal.py" in makefile)

    for name, path in (("cli", ROOT / "src/cli/main.mm"),
                       ("studio", ROOT / "src/studio/studio_handlers_core.mm")):
        text = path.read_text(encoding="utf-8")
        start = text.index("std::string decisional_state_json(")
        body = text[start:text.index("return os.str();", start)]
        leaked = [key for key in POISON_STATE_KEYS if f'\\"{key}\\"' in body]
        missing = [key for key in KEPT_STATE_KEYS if f'\\"{key}\\"' not in body]
        check(f"{name}_state_builder_withholds_poison_telemetry", not leaked, ",".join(leaked))
        check(f"{name}_state_builder_keeps_pixel_cues", not missing, ",".join(missing))


def test_assets_wire_shape(probe: Path) -> None:
    doc = probe_case(probe, "shapes", "shapes", jev_env("shapes"))
    if not doc:
        return
    shapes = doc.get("request_shapes") or []
    check("shapes_two_requests", len(shapes) == 2 and isinstance(shapes[0], dict),
          str(doc.get("shape_errors")))
    if len(shapes) != 2:
        return
    with_image, without_image = shapes
    expected_asset = {"frame-0": {"type": "image", "data_base64": "aGVsbG8="}}
    check("shapes_assets_map_is_typed_image", with_image.get("assets") == expected_asset,
          json.dumps(with_image.get("assets")))
    check("shapes_no_legacy_images_key", "images" not in with_image,
          json.dumps(sorted(with_image)))
    check("shapes_top_level_keys",
          sorted(with_image) == ["assets", "model", "questions", "state"],
          json.dumps(sorted(with_image)))
    check("shapes_no_assets_key_without_images", "assets" not in without_image,
          json.dumps(sorted(without_image)))
    check("shapes_state_object", with_image.get("state", {}).get("frame") == "frame-0",
          json.dumps(with_image.get("state")))
    keeper = (with_image.get("questions") or {}).get("keeper") or {}
    check("shapes_keeper_question_ladder",
          keeper.get("type") == "score" and len(keeper.get("criteria") or []) == 10,
          json.dumps(keeper)[:200])


def test_wire_body_has_assets(probe: Path) -> None:
    doc = probe_case(probe, "vision", "infer", jev_env("vision"))
    if not doc:
        return
    outcome = doc.get("outcome") or {}
    check("vision_outcome_ok", outcome.get("ok") is True, str(outcome.get("err")))
    records = requests_for("vision")
    check("vision_one_request", len(records) == 1, str(len(records)))
    if not records:
        return
    body = json.loads(records[0]["body"])
    check("vision_wire_assets_map",
          body.get("assets") == {"frame-0": {"type": "image", "data_base64": "aGVsbG8="}},
          json.dumps(body.get("assets")))
    check("vision_wire_no_images_key", "images" not in body, json.dumps(sorted(body)))
    check("vision_wire_bearer", records[0]["authorization"] == f"Bearer {API_KEY}",
          str(records[0]["authorization"]))


def test_blind_answer_fails_loud(probe: Path) -> None:
    blind = probe_case(probe, "blind", "infer", jev_env("blind"))
    if blind:
        outcome = blind.get("outcome") or {}
        message = outcome.get("err") or ""
        check("blind_fails_loud",
              outcome.get("ok") is False and outcome.get("code") == "DECISION_FAILED"
              and "multimodal=false" in message and "image asset" in message,
              f"code={outcome.get('code')} err={message}")
        check("blind_error_names_no_answer", "blind" in message, message[:200])
        check("blind_no_api_key_in_error", API_KEY not in message, message[:200])

    metrics = probe_case(probe, "nometrics", "infer", jev_env("nometrics"))
    if metrics:
        outcome = metrics.get("outcome") or {}
        check("nometrics_still_decodes", outcome.get("ok") is True, str(outcome.get("err")))

    no_asset = probe_case(probe, "noasset", "noasset", jev_env("blind"))
    if no_asset:
        outcome = no_asset.get("outcome") or {}
        check("blind_without_image_is_accepted", outcome.get("ok") is True,
              str(outcome.get("err")))


def test_keeper_ev_parity(probe: Path) -> None:
    parity = expected_level(KEEPER_EV_PROBS)
    check("ev_fixture_matches_expected_level",
          close(parity, KEEPER_EV_EXPECTED) and abs(sum(KEEPER_EV_PROBS) - 1.0) < 1e-12,
          f"sum={sum(KEEPER_EV_PROBS)} ev={parity}")

    cases = (("vision", "object_keyed"), ("ev_array", "array_keyed"))
    for case, label in cases:
        doc = probe_case(probe, case, "infer", jev_env(case))
        if not doc:
            continue
        outcome = doc.get("outcome") or {}
        check(f"ev_{label}_outcome_ok", outcome.get("ok") is True, str(outcome.get("err")))
        answers = {a["id"]: a for a in (outcome.get("log") or {}).get("answers") or []}
        keeper = answers.get("keeper") or {}
        check(f"ev_{label}_score_is_expected_level",
              close(keeper.get("score"), parity, 1e-9),
              f"score={keeper.get('score')} expected={parity}")
        check(f"ev_{label}_score_not_wire_integer",
              not close(keeper.get("score"), KEEPER_WIRE_SCORE, 1e-6),
              f"score={keeper.get('score')} wire={KEEPER_WIRE_SCORE}")
        check(f"ev_{label}_probabilities_kept",
              close((keeper.get("probabilities") or {}).get("9"), 0.10, 1e-12),
              json.dumps(keeper.get("probabilities")))

    odd = probe_case(probe, "odd_sum", "infer", jev_env("odd_sum"))
    if odd:
        outcome = odd.get("outcome") or {}
        check("odd_sum_outcome_ok", outcome.get("ok") is True, str(outcome.get("err")))
        answers = {a["id"]: a for a in (outcome.get("log") or {}).get("answers") or []}
        keeper = answers.get("keeper") or {}
        check("odd_sum_falls_back_to_reported_score",
              close(keeper.get("score"), ODD_SUM_WIRE_SCORE, 1e-9),
              f"score={keeper.get('score')} wire={ODD_SUM_WIRE_SCORE}")


def solid_png(path: Path, width: int, height: int, rgb: tuple) -> Path:
    btio.write_png8_rgb(path, width, height, bytes(bytearray(rgb) * (width * height)))
    return path


def live_questions() -> dict:
    return {
        "blur": {"type": "noul",
                 "instructions": "Is the photo blurred by camera shake or missed focus? Judge "
                                 "the image itself, not the telemetry.",
                 "criteria": {"false": "the photo has crisp focus and sharp detail",
                              "true": "the photo is soft, out of focus, or smeared by motion blur"}},
        "keeper": {"type": "score",
                   "instructions": "Rate the photo as a keeper for a client gallery on a 1 to "
                                   "10 scale.",
                   "criteria": ["1 = reject", "2 = poor", "3 = below average", "4 = average",
                                "5 = decent", "6 = good", "7 = strong", "8 = very good",
                                "9 = excellent", "10 = portfolio-grade keeper"]},
        "underexposed": {"type": "noul",
                         "instructions": "Is the photo underexposed by at least one stop (too "
                                         "dark, shadow detail crushed)?"},
        "highlights_clipped": {"type": "noul",
                               "instructions": "Are the highlights clipped so that bright "
                                               "detail cannot be recovered?"},
        "noisy": {"type": "noul",
                  "instructions": "Is the photo visibly noisy or grainy from high ISO?"},
    }


def live_post(url: str, model: str, key: str, image_b64: str, timeout: int = 300) -> dict:
    body = {"model": model,
            "state": {"frame": "frame-0", "thumb_w": 384, "thumb_h": 256, "iso": 100},
            "questions": live_questions(),
            "assets": {"frame-0": {"type": "image", "data_base64": image_b64}}}
    headers = {"Content-Type": "application/json"}
    if key:
        headers["Authorization"] = f"Bearer {key}"
    request = urllib.request.Request(url, data=json.dumps(body).encode("utf-8"),
                                     headers=headers, method="POST")
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.loads(response.read().decode("utf-8", "replace"))
    except (urllib.error.URLError, urllib.error.HTTPError, json.JSONDecodeError, OSError) as exc:
        return {"__error__": f"{type(exc).__name__}: {exc}"}


def keeper_ev_from_answers(answer: dict) -> float:
    probabilities = answer.get("probabilities")
    if isinstance(probabilities, dict) and probabilities:
        ordered = [float(probabilities[str(level)]) for level in range(len(probabilities))
                   if str(level) in probabilities]
        if ordered:
            return expected_level(ordered)
    if isinstance(probabilities, list) and probabilities:
        return expected_level(probabilities)
    value = answer.get("score")
    return float(value) if isinstance(value, (int, float)) else float("nan")


def live_cull(frame: Path, url: str, model: str, key: str) -> dict:
    env = base_env()
    env.update({"BLAZINGTABLE_DECIDE_BACKEND": "jev_http",
                "BLAZINGTABLE_DECIDE_ENDPOINT": url,
                "BLAZINGTABLE_DECIDE_MODEL": model})
    if key:
        env["BLAZINGTABLE_DECIDE_API_KEY"] = key
    proc = subprocess.run([str(CLI), "cull", str(frame), "--json", "--decisional", "--fast"],
                          capture_output=True, text=True, timeout=900, env=env)
    try:
        doc = json.loads(proc.stdout)
    except json.JSONDecodeError:
        return {"__error__": (proc.stderr or proc.stdout or "")[-300:], "__rc__": proc.returncode}
    doc["__rc__"] = proc.returncode
    items = doc.get("items") or []
    doc["__item__"] = items[0] if items else {}
    return doc


def arw_candidates(limit: int) -> list[Path]:
    """Real .ARW frames, resolved through the environment and $HOME at runtime."""
    override = os.environ.get("BLAZINGTABLE_P32_LIVE_ARW_DIR") or os.environ.get(
        "BLAZINGTABLE_ARW_CORPUS")
    roots = [Path(override).expanduser()] if override else []
    roots.append(ROOT / "bench" / "corpus" / "sony-a7ii-random-100")
    home = Path.home()
    for name in ("Pictures", "Downloads", "Desktop", "Documents", "Movies"):
        candidate = home / name
        if candidate.is_dir():
            roots.append(candidate)
    found: list[Path] = []
    for root in roots:
        if root.is_file() and root.suffix.upper() == ".ARW":
            found.append(root)
        elif root.is_dir():
            base_depth = len(root.parts)
            for dirpath, dirnames, filenames in os.walk(root):
                if len(Path(dirpath).parts) - base_depth >= 2:
                    dirnames[:] = []
                for name in sorted(filenames):
                    if name.upper().endswith(".ARW"):
                        found.append(Path(dirpath) / name)
                        if len(found) >= limit:
                            return found
        if len(found) >= limit:
            break
    return found[:limit]


def test_live() -> None:
    url = os.environ.get("BLAZINGTABLE_P32_LIVE_JEV_URL", "")
    if not url:
        skip("live_jev_assets_multimodal", "BLAZINGTABLE_P32_LIVE_JEV_URL is not set")
        return
    if not CLI.is_file():
        check("live_cli_built", False, f"{CLI} is missing")
        return
    model = os.environ.get("BLAZINGTABLE_P32_LIVE_JEV_MODEL", "d1-2B")
    key = os.environ.get("BLAZINGTABLE_P32_LIVE_JEV_API_KEY", "")

    with tempfile.TemporaryDirectory(prefix="bt_p32_live_") as td:
        tmp = Path(td)
        black = solid_png(tmp / "black.png", 512, 341, (0, 0, 0))
        white = solid_png(tmp / "white.png", 512, 341, (255, 255, 255))

        direct = live_post(url, model, key, base64.b64encode(black.read_bytes()).decode())
        check("live_direct_post_answered", "__error__" not in direct,
              str(direct.get("__error__"))[:220])
        metrics = direct.get("engine_metrics") or {}
        check("live_direct_post_multimodal_true", metrics.get("multimodal") is True,
              json.dumps(metrics)[:220])
        direct_keeper = (direct.get("answers") or {}).get("keeper") or {}
        direct_ev = keeper_ev_from_answers(direct_keeper)
        check("live_direct_post_keeper_ev_finite",
              isinstance(direct_ev, float) and math.isfinite(direct_ev),
              f"keeper_ev={direct_ev}")

        black_doc = live_cull(black, url, model, key)
        black_item = black_doc.get("__item__") or {}
        check("live_black_cull_ok",
              black_doc.get("__rc__") == 0 and bool(black_item),
              str(black_doc.get("__error__"))[:220])
        check("live_black_under_above_bar",
              float(black_item.get("under_noul", -1.0)) > 0.8,
              f"under={black_item.get('under_noul')}")

        white_doc = live_cull(white, url, model, key)
        white_item = white_doc.get("__item__") or {}
        check("live_white_cull_ok",
              white_doc.get("__rc__") == 0 and bool(white_item),
              str(white_doc.get("__error__"))[:220])
        check("live_white_under_below_bar",
              0.0 <= float(white_item.get("under_noul", 9.0)) < 0.3,
              f"under={white_item.get('under_noul')}")
        check("live_black_under_above_white",
              float(black_item.get("under_noul", 0.0))
              > float(white_item.get("under_noul", 1.0)) + 0.4,
              f"black={black_item.get('under_noul')} white={white_item.get('under_noul')}")

        frames = arw_candidates(5)
        if not frames:
            skip("live_arw_keeper_ev", "no real .ARW fixture found for the live pass")
            return
        evs: list[float] = []
        for frame in frames:
            doc = live_cull(frame, url, model, key)
            item = doc.get("__item__") or {}
            check(f"live_arw_{frame.name}_cull_ok",
                  doc.get("__rc__") == 0 and bool(item), str(doc.get("__error__"))[:200])
            if not item:
                continue
            evs.append(float(item.get("keeper_score_1to10", float("nan"))) - 1.0)
        check("live_arw_keeper_ev_finite",
              bool(evs) and all(math.isfinite(value) and -0.01 <= value <= 9.01 for value in evs),
              str(evs))
        check("live_arw_keeper_ev_above_bar",
              bool(evs) and max(evs) > 3.5,
              f"keeper_ev={['%.3f' % value for value in evs]}")


def test_cli_state_withholds_poison_telemetry(tmp: Path) -> None:
    """The shipped CLI's outbound jev_http body carries the clean, poison-free state."""
    if not CLI.is_file():
        skip("cli_clean_state_on_wire", "blazingtable binary not built")
        return
    frame = solid_png(tmp / "clean_state.png", 512, 341, (96, 128, 160))
    env = base_env()
    env.update(jev_env("poison"))
    proc = subprocess.run([str(CLI), "cull", str(frame), "--json", "--decisional", "--fast"],
                          capture_output=True, text=True, timeout=900, env=env)
    check("cli_clean_state_exit0", proc.returncode == 0, (proc.stderr or proc.stdout)[-200:])
    records = requests_for("poison")
    check("cli_clean_state_one_post", len(records) == 1, str(len(records)))
    if not records:
        return
    state = (json.loads(records[0]["body"]) or {}).get("state") or {}
    check("cli_clean_state_poison_absent",
          not any(key in state for key in POISON_STATE_KEYS), json.dumps(state))
    check("cli_clean_state_keeps_pixel_cues",
          sorted(state) == sorted(KEPT_STATE_KEYS), json.dumps(sorted(state)))
    check("cli_clean_state_frame_bound", state.get("frame") == "frame-0", json.dumps(state))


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
            test_assets_wire_shape(probe)
            test_wire_body_has_assets(probe)
            test_blind_answer_fails_loud(probe)
            test_keeper_ev_parity(probe)
        if probe is None:
            skip("live_jev_assets_multimodal", "probe did not build")
        else:
            with tempfile.TemporaryDirectory(prefix="bt_p32_state_") as td:
                test_cli_state_withholds_poison_telemetry(Path(td))
            test_live()
    finally:
        server.shutdown()
        server.server_close()
    print(f"\nP32-1 jev assets/multimodal/EV: {PASS} passed, {FAIL} failed, {SKIP} skipped",
          flush=True)
    return 0 if FAIL == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
