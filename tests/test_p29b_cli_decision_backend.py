#!/usr/bin/env python3
"""P29-B — `blazingtable cull --decisional` through bt::make_decision_backend().

Every assertion drives the shipped `build/blazingtable` binary against an ephemeral
127.0.0.1 TypeSafe Jev mock (no C++ probe, no mocked engine):

  * BLAZINGTABLE_DECIDE_BACKEND=jev_http sends one POST /v1/decisions per frame with the
    bearer token, the typed five-question contract, the "frame-0" state packet and the
    base64 JPEG in the canonical "assets" map, and never needs local hs-decide-1-flash
    weights;
  * the report keeps every legacy cull --json key and adds the honest decision_backend
    block (backend, model_id, model_start_ms, decision_mode);
  * keeper/blur answers on the wire decide keeper_score_1to10 / blur_noul;
  * HTTP 401/500, a bogus backend name, a file:// endpoint and a banned model fail loud
    with pure JSON on stdout, non-zero exit and zero API-key echo;
  * BLAZINGTABLE_DECIDE_BACKEND=local (and the unset default) keeps exit 4 +
    [MODEL_NOT_INSTALLED] with an empty model dir and an empty stdout;
  * an optional live endpoint runs only when BLAZINGTABLE_P29B_LIVE_JEV_URL is set.
"""
from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "bench"))
import btio  # noqa: E402  (shared PNG fixture writer)
BUILD = ROOT / "build"
CLI = BUILD / "blazingtable"

API_KEY = "sk-jev-p29b-harness-SECRET-4b1e77"
QUESTION_IDS = ["blur", "keeper", "underexposed", "highlights_clipped", "noisy"]
QUESTION_TYPES = ["noul", "score", "noul", "noul", "noul"]
# WHY: P32-2 withholds the four uncalibrated telemetry proxies from the state packet, so the
# WHY: wire body carries the frame box, faces, eyes and clipping only.
WITHHELD_STATE_KEYS = ("raw_sharpness", "focus_sharpness", "mean_luma", "iso")
LEGACY_ITEM_KEYS = ("path", "ok", "backend", "cull_score", "pick_flag", "eyes_open",
                    "focus_sharpness", "raw_sharpness", "face_count", "burst_id",
                    "cpu_ms", "wall_ms")
POLICY_ITEM_KEYS = ("composite_score", "is_burst_winner", "decision_mode", "flag",
                    "star_rating", "color_label", "unresolved_review", "reasons",
                    "review_notes", "burst_policy_id")
REPORT_KEYS = ("ok", "policy", "strictness", "decision_mode", "count", "total_ms",
               "ms_per_image", "cpu_ms_total", "cull_to_target", "summary",
               "policy_summary", "pipeline", "items")

KEEPER_PROBS_EIGHT = [0.01, 0.02, 0.02, 0.03, 0.05, 0.07, 0.12, 0.30, 0.28, 0.10]
KEEPER_PROBS_TWO = [0.02, 0.03, 0.70, 0.10, 0.05, 0.04, 0.03, 0.01, 0.01, 0.01]

OK_ANSWERS = {
    "blur": {"noul": 0.06},
    "keeper": {"score": 8, "confidence": 0.87, "probabilities": KEEPER_PROBS_EIGHT},
    "underexposed": {"noul": 0.12},
    "highlights_clipped": {"noul": 0.04},
    "noisy": {"noul": 0.09},
}
ALT_ANSWERS = {
    "blur": {"noul": 0.71},
    "keeper": {"score": 2, "confidence": 0.91, "probabilities": KEEPER_PROBS_TWO},
    "underexposed": {"noul": 0.80},
    "highlights_clipped": {"noul": 0.66},
    "noisy": {"noul": 0.55},
}

PASS = 0
FAIL = 0
SKIP = 0
REQUESTS: list[dict] = []
LOCK = threading.Lock()
PORT = 0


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


def expected_level(probabilities) -> float:
    """The expected level sum(level * p[level]) the wire distribution implies."""
    return sum(level * probability for level, probability in enumerate(probabilities))


def envelope(answers, model: str = "jev-latest") -> bytes:
    return json.dumps({
        "model": model,
        "answers": answers,
        "latency_ms": 18.5,
        "route": "accept",
        "usage": {"prompt_tokens": 148, "completion_tokens": 0},
    }).encode()


def response_for(case: str, record: dict):
    if case == "alt":
        return 200, envelope(ALT_ANSWERS)
    if case == "http401":
        echo = record.get("authorization") or ""
        return 401, json.dumps({"error": "invalid api key", "echoed": echo}).encode()
    if case == "http500":
        return 500, json.dumps({"error": "upstream exploded"}).encode()
    return 200, envelope(OK_ANSWERS)


def summarise(raw: bytes) -> dict:
    """Wire-shape summary of one request body (never keeps the base64 payload)."""
    try:
        payload = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return {"parsed": False}
    if not isinstance(payload, dict):
        return {"parsed": False}
    assets = payload.get("assets") if isinstance(payload.get("assets"), dict) else {}
    questions = payload.get("questions") if isinstance(payload.get("questions"), dict) else {}
    images = {name: entry.get("data_base64") for name, entry in assets.items()
              if isinstance(entry, dict) and isinstance(entry.get("data_base64"), str)}
    return {
        "parsed": True,
        "top_keys": sorted(payload.keys()),
        "asset_types": {name: entry.get("type") for name, entry in assets.items()
                        if isinstance(entry, dict)},
        "model": payload.get("model"),
        "state": payload.get("state"),
        "question_ids": list(questions.keys()),
        "question_types": [q.get("type") for q in questions.values()
                           if isinstance(q, dict)],
        "question_criteria_width": {
            key: (len(value.get("criteria") or []) if isinstance(value, dict) else 0)
            for key, value in questions.items()
        },
        "image_names": sorted(images.keys()),
        "image_sizes": {key: len(value) for key, value in images.items()
                        if isinstance(value, str)},
        "image_heads": {key: value[:8] for key, value in images.items()
                        if isinstance(value, str)},
    }


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *args):
        pass

    def do_POST(self):
        case = self.path.strip("/").split("/")[0]
        length = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(length) if length else b""
        record = {
            "case": case,
            "path": self.path,
            "authorization": self.headers.get("Authorization"),
            "content_type": self.headers.get("Content-Type"),
            "bytes": len(raw),
            "body": summarise(raw),
        }
        with LOCK:
            REQUESTS.append(record)
        status, body = response_for(case, record)
        try:
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass


def requests_for(case: str) -> list[dict]:
    with LOCK:
        return [dict(r) for r in REQUESTS if r["case"] == case]


def clear_requests() -> None:
    with LOCK:
        REQUESTS.clear()


def start_server() -> ThreadingHTTPServer:
    global PORT
    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    PORT = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server


def endpoint(case: str) -> str:
    return f"http://127.0.0.1:{PORT}/{case}/v1/decisions"


def base_env() -> dict:
    """Parent env with every BLAZINGTABLE_DECIDE_* override removed, so no ambient value leaks."""
    return {key: value for key, value in os.environ.items()
            if not key.startswith("BLAZINGTABLE_DECIDE_")}


def run_cli(args, env_extra: dict | None = None, timeout: int = 900):
    env = base_env()
    if env_extra:
        env.update(env_extra)
    try:
        proc = subprocess.run([str(a) for a in args], capture_output=True, text=True,
                              timeout=timeout, env=env)
    except subprocess.TimeoutExpired as exc:
        return 124, "", f"timeout: {exc}"
    return proc.returncode, proc.stdout, proc.stderr


def cull(args, env_extra: dict | None = None):
    rc, out, err = run_cli([CLI, "cull", *args], env_extra=env_extra)
    try:
        doc = json.loads(out)
    except json.JSONDecodeError:
        doc = None
    return rc, out, doc, err


def jev_env(case: str, *, backend: str = "jev_http", key: str | None = API_KEY,
            model: str | None = None, extra: dict | None = None) -> dict:
    env = {"BLAZINGTABLE_DECIDE_BACKEND": backend,
           "BLAZINGTABLE_DECIDE_ENDPOINT": endpoint(case)}
    if key is not None:
        env["BLAZINGTABLE_DECIDE_API_KEY"] = key
    if model is not None:
        env["BLAZINGTABLE_DECIDE_MODEL"] = model
    if extra:
        env.update(extra)
    return env


def no_local_weights(tmp: Path) -> dict:
    """Points every local-weights knob at a directory that does not exist."""
    missing = tmp / "no-local-weights"
    return {"BLAZINGTABLE_MODELS": str(missing),
            "BLAZINGTABLE_DECIDE_MODEL_DIR": str(missing)}


def make_shoot(tmp: Path, count: int) -> Path:
    """Synthetic RGB frames cull really decodes, so every frame reaches the backend."""
    shoot = tmp / "shoot"
    shoot.mkdir(parents=True, exist_ok=True)
    width, height = 192, 128
    for i in range(count):
        rows = bytearray(width * height * 3)
        for y in range(height):
            for x in range(width):
                base = (x * 7 + y * 5 + i * 23) % 256
                at = (y * width + x) * 3
                rows[at] = base
                rows[at + 1] = min(255, (base * 3) // 4 + 24)
                rows[at + 2] = min(255, 255 - base // 2)
        btio.write_png8_rgb(shoot / f"frame{i:02d}.png", width, height, bytes(rows))
    return shoot


def dialled(record: dict, needle: int) -> str:
    """Formats one recorded request in short form."""
    return (f"model={record['body'].get('model')} "
            f"bytes={record['bytes']} q={record['body'].get('question_ids')} "
            f"img={record['body'].get('image_sizes')}")


def test_jev_http_round_trip(shoot: Path, tmp: Path, frames: int) -> dict:
    """The jev_http transport answers every frame with no local hs-decide-1-flash weights."""
    clear_requests()
    env = jev_env("ok", extra=no_local_weights(tmp))
    rc, out, doc, err = cull([str(shoot), "--json", "--decisional", "--fast"], env)
    check("jev_http_exit_zero", rc == 0, f"rc={rc} err={err[-300:]}")
    check("jev_http_no_api_key_in_stdout", API_KEY not in out)
    check("jev_http_no_api_key_in_stderr", API_KEY not in err)
    check("jev_http_no_local_weights_needed",
          "[MODEL_NOT_INSTALLED]" not in err and "[MODEL_NOT_INSTALLED]" not in out,
          err[-200:])
    if not check("jev_http_stdout_is_pure_json", isinstance(doc, dict),
                 f"{(out or '')[:200]}"):
        return {}

    check("jev_http_decision_mode_hybrid", doc.get("decision_mode") == "hybrid_decisional",
          str(doc.get("decision_mode")))
    check("jev_http_legacy_report_keys_kept",
          all(key in doc for key in REPORT_KEYS) and doc.get("policy") == "p21-decisional-cull",
          str([key for key in REPORT_KEYS if key not in doc]))
    block = doc.get("decision_backend")
    check("jev_http_decision_backend_block_present", isinstance(block, dict), str(block))
    if isinstance(block, dict):
        check("jev_http_backend_kind_reported", block.get("backend") == "jev_http", str(block))
        check("jev_http_model_id_reported", block.get("model_id") == "jev-latest", str(block))
        check("jev_http_model_start_ms_zero",
              isinstance(block.get("model_start_ms"), (int, float))
              and float(block["model_start_ms"]) == 0.0, str(block))
        check("jev_http_block_decision_mode",
              block.get("decision_mode") == "hybrid_decisional", str(block))
    pipeline = doc.get("pipeline") or {}
    check("jev_http_pipeline_model_start_zero",
          isinstance(pipeline, dict) and float(pipeline.get("model_start_ms", -1.0)) == 0.0
          and float(pipeline.get("infer_total_ms", 0.0)) > 0.0, str(pipeline))

    items = doc.get("items") or []
    check("jev_http_item_count", len(items) == frames, f"items={len(items)}")
    check("jev_http_legacy_item_keys_kept",
          all(all(key in it for key in LEGACY_ITEM_KEYS + POLICY_ITEM_KEYS) for it in items))
    check("jev_http_items_hybrid_mode",
          all(it.get("decision_mode") == "hybrid_decisional" for it in items),
          str([it.get("decision_mode") for it in items]))
    # WHY: the wire score is the expected level sum(level * p[level]) of the distribution,
    # WHY: exactly what the local hs-decide-1-flash helper reports, plus one for the 1..10 report.
    keeper_expected = expected_level(KEEPER_PROBS_EIGHT) + 1.0
    check("jev_http_keeper_parsed_from_wire",
          all(1.0 <= float(it["keeper_score_1to10"]) <= 10.0 for it in items)
          and all(abs(float(it["keeper_score_1to10"]) - keeper_expected) <= 0.051
                  for it in items),
          f"{[it.get('keeper_score_1to10') for it in items]} expected {keeper_expected:.3f}")
    check("jev_http_blur_noul_parsed_from_wire",
          all(abs(float(it["blur_noul"]) - 0.06) <= 1e-6 for it in items),
          str([it.get("blur_noul") for it in items]))
    check("jev_http_scores_finite",
          all(math.isfinite(float(it["composite_score"]))
              and math.isfinite(float(it["cull_score"])) for it in items))

    recorded = requests_for("ok")
    check("jev_http_one_post_per_frame", len(recorded) == len(items),
          f"posts={len(recorded)} items={len(items)}")
    check("jev_http_endpoint_path", all(r["path"] == "/ok/v1/decisions" for r in recorded),
          str([r["path"] for r in recorded][:3]))
    check("jev_http_bearer_auth",
          all(r["authorization"] == f"Bearer {API_KEY}" for r in recorded),
          str([r["authorization"] for r in recorded][:2]))
    check("jev_http_content_type_json",
          all((r["content_type"] or "").startswith("application/json") for r in recorded),
          str([r["content_type"] for r in recorded][:2]))
    bodies = [r["body"] for r in recorded]
    check("jev_http_requests_parsed_json", all(b.get("parsed") for b in bodies))
    check("jev_http_request_model_default", all(b.get("model") == "jev-latest" for b in bodies),
          str([b.get("model") for b in bodies]))
    check("jev_http_request_top_keys",
          all(b.get("top_keys") == ["assets", "model", "questions", "state"] for b in bodies),
          str([b.get("top_keys") for b in bodies][:2]))
    check("jev_http_assets_are_typed_images",
          all(b.get("asset_types") == {"frame-0": "image"} for b in bodies),
          str([b.get("asset_types") for b in bodies][:2]))
    check("jev_http_request_question_ids", all(b.get("question_ids") == QUESTION_IDS
                                               for b in bodies),
          str([b.get("question_ids") for b in bodies][:1]))
    check("jev_http_request_question_types", all(b.get("question_types") == QUESTION_TYPES
                                                 for b in bodies),
          str([b.get("question_types") for b in bodies][:1]))
    check("jev_http_keeper_score_ladder_is_ten",
          all(b.get("question_criteria_width", {}).get("keeper") == 10 for b in bodies),
          str([b.get("question_criteria_width") for b in bodies][:1]))
    check("jev_http_state_packet_is_json_object",
          all(isinstance(b.get("state"), dict) and b["state"].get("frame") == "frame-0"
              and "face_count" in b["state"] and "highlight_clip_pct" in b["state"]
              and "thumb_w" in b["state"] and "thumb_h" in b["state"] for b in bodies),
          str(bodies[0].get("state") if bodies else ""))
    check("jev_http_state_withholds_poisoning_telemetry",
          all(not any(key in b["state"] for key in WITHHELD_STATE_KEYS) for b in bodies),
          str(bodies[0].get("state") if bodies else ""))
    check("jev_http_image_slot_named_frame_zero",
          all(b.get("image_names") == ["frame-0"] for b in bodies),
          str([b.get("image_names") for b in bodies][:2]))
    check("jev_http_image_slot_is_base64_jpeg",
          all(b.get("image_heads", {}).get("frame-0", "").startswith("/9j/") for b in bodies)
          and all(b.get("image_sizes", {}).get("frame-0", 0) > 512 for b in bodies),
          str([b.get("image_heads") for b in bodies][:1]))
    return doc


def test_jev_http_alt_answers(shoot: Path, tmp: Path) -> None:
    """A different wire answer moves keeper_score_1to10 and blur_noul, so nothing is hardcoded."""
    clear_requests()
    env = jev_env("alt", extra=no_local_weights(tmp))
    rc, out, doc, err = cull([str(shoot), "--json", "--decisional", "--fast"], env)
    check("jev_alt_exit_zero", rc == 0 and isinstance(doc, dict), f"rc={rc} err={err[-200:]}")
    if not isinstance(doc, dict):
        return
    items = doc.get("items") or []
    # WHY: same expected-level rule on the second distribution, so nothing is hardcoded.
    alt_expected = expected_level(KEEPER_PROBS_TWO) + 1.0
    check("jev_alt_keeper_moved",
          all(abs(float(it["keeper_score_1to10"]) - alt_expected) <= 0.051 for it in items),
          f"{[it.get('keeper_score_1to10') for it in items]} expected {alt_expected:.3f}")
    check("jev_alt_blur_moved",
          all(abs(float(it["blur_noul"]) - 0.71) <= 1e-6 for it in items),
          str([it.get("blur_noul") for it in items]))
    check("jev_alt_mode_still_hybrid", doc.get("decision_mode") == "hybrid_decisional")
    check("jev_alt_backend_block_honest",
          (doc.get("decision_backend") or {}).get("backend") == "jev_http",
          str(doc.get("decision_backend")))


def test_jev_alias_and_model(shoot: Path, tmp: Path) -> None:
    """The `jev` alias selects the same backend and the env model reaches the wire."""
    clear_requests()
    env = jev_env("ok", backend="jev", model="jev-typesafe-2b", extra=no_local_weights(tmp))
    frame = sorted(shoot.glob("*.png"))[0]
    rc, out, doc, err = cull([str(frame), "--json", "--decisional", "--fast"], env)
    check("jev_alias_exit_zero", rc == 0 and isinstance(doc, dict), f"rc={rc} err={err[-200:]}")
    if not isinstance(doc, dict):
        return
    block = doc.get("decision_backend") or {}
    check("jev_alias_backend_canonical_name", block.get("backend") == "jev_http", str(block))
    check("jev_alias_model_id_from_env", block.get("model_id") == "jev-typesafe-2b", str(block))
    recorded = requests_for("ok")
    check("jev_alias_model_on_wire",
          len(recorded) == 1 and recorded[0]["body"].get("model") == "jev-typesafe-2b",
          str([r["body"].get("model") for r in recorded]))


def test_jev_http_failures(shoot: Path, tmp: Path) -> None:
    """401 and 500 fail loud with pure JSON on stdout and never echo the API key."""
    frame = sorted(shoot.glob("*.png"))[0]
    for case, needle in (("http401", "HTTP 401"), ("http500", "HTTP 500")):
        clear_requests()
        env = jev_env(case, extra=no_local_weights(tmp))
        rc, out, doc, err = cull([str(frame), "--json", "--decisional", "--fast"], env)
        check(f"jev_{case}_exit_nonzero", rc != 0, f"rc={rc}")
        check(f"jev_{case}_stdout_pure_json_error",
              isinstance(doc, dict) and doc.get("ok") is False
              and doc.get("code") == "DECISION_FAILED" and needle in str(doc.get("error")),
              f"{(out or '')[:240]}")
        check(f"jev_{case}_no_report_items", isinstance(doc, dict) and "items" not in doc,
              f"{(out or '')[:200]}")
        check(f"jev_{case}_stderr_typed",
              f"error[DECISION_FAILED]" in err and needle in err, err[-260:])
        check(f"jev_{case}_api_key_redacted",
              API_KEY not in out and API_KEY not in err,
              "the bearer token leaked into stdout/stderr")
        check(f"jev_{case}_endpoint_query_free", f"127.0.0.1:{PORT}" in str(doc.get("error")))


def test_jev_bad_config(shoot: Path, tmp: Path) -> None:
    """A bogus backend name, a file:// endpoint and a banned model are BAD_REQUEST."""
    frame = sorted(shoot.glob("*.png"))[0]
    cases = {
        "bogus_backend": ({"BLAZINGTABLE_DECIDE_BACKEND": "bogus"}, "must be 'local' or 'jev_http'"),
        "file_scheme": ({"BLAZINGTABLE_DECIDE_BACKEND": "jev_http",
                         "BLAZINGTABLE_DECIDE_ENDPOINT": "file:///etc/passwd"},
                        "not http or https"),
        "banned_model": ({"BLAZINGTABLE_DECIDE_BACKEND": "jev_http",
                          "BLAZINGTABLE_DECIDE_ENDPOINT": endpoint("ok"),
                          "BLAZINGTABLE_DECIDE_MODEL": "clip-vit-large"},
                         "excluded"),
    }
    for name, (env_extra, needle) in cases.items():
        env = dict(no_local_weights(tmp))
        env.update(env_extra)
        rc, out, doc, err = cull([str(frame), "--json", "--decisional", "--fast"], env)
        check(f"bad_config_{name}_exit_nonzero", rc == 2, f"rc={rc} err={err[-200:]}")
        check(f"bad_config_{name}_pure_json_error",
              isinstance(doc, dict) and doc.get("ok") is False
              and doc.get("code") == "BAD_REQUEST" and needle in str(doc.get("error")),
              f"{(out or '')[:240]}")
        check(f"bad_config_{name}_no_items", isinstance(doc, dict) and "items" not in doc)
        check(f"bad_config_{name}_no_file_leak", "root:x" not in out and "root:x" not in err)


def test_local_backend_keeps_fail_loud(shoot: Path, tmp: Path) -> None:
    """The local backend (explicit and unset) still exits 4 + [MODEL_NOT_INSTALLED] with no stdout."""
    missing = tmp / "no-local-weights"
    env_local = dict(no_local_weights(tmp), BLAZINGTABLE_DECIDE_BACKEND="local")
    for name, env_extra in (("explicit_local", env_local),
                            ("default_unset", no_local_weights(tmp))):
        rc, out, err = run_cli([CLI, "cull", str(shoot), "--json", "--decisional", "--fast"],
                               env_extra=env_extra)
        check(f"local_{name}_exit_4", rc == 4, f"rc={rc} err={err[-200:]}")
        check(f"local_{name}_model_not_installed", "[MODEL_NOT_INSTALLED]" in err, err[-260:])
        check(f"local_{name}_stdout_empty", out.strip() == "", out[-200:])
        check(f"local_{name}_no_jev_request", "127.0.0.1" not in err)
    check("local_missing_dir_still_missing", not missing.exists())


def test_help_mentions_backend_env() -> None:
    rc, out, err = run_cli([CLI, "cull", "--help"])
    text = out + err
    check("cull_help_exit_0", rc == 0, f"rc={rc}")
    check("cull_help_documents_decide_backend",
          "BLAZINGTABLE_DECIDE_BACKEND" in text and "jev_http" in text
          and "BLAZINGTABLE_DECIDE_ENDPOINT" in text, text[-400:])


def test_optional_live_jev(shoot: Path) -> None:
    """A real endpoint round-trip runs only when BLAZINGTABLE_P29B_LIVE_JEV_URL is set."""
    live = os.environ.get("BLAZINGTABLE_P29B_LIVE_JEV_URL")
    if not live:
        skip("live_jev_round_trip", "BLAZINGTABLE_P29B_LIVE_JEV_URL is not set")
        return
    env_extra = {"BLAZINGTABLE_DECIDE_BACKEND": "jev_http",
                 "BLAZINGTABLE_DECIDE_ENDPOINT": live}
    key = os.environ.get("BLAZINGTABLE_P29B_LIVE_JEV_API_KEY")
    if key:
        env_extra["BLAZINGTABLE_DECIDE_API_KEY"] = key
    model = os.environ.get("BLAZINGTABLE_P29B_LIVE_JEV_MODEL")
    if model:
        env_extra["BLAZINGTABLE_DECIDE_MODEL"] = model
    frame = sorted(shoot.glob("*.png"))[0]
    rc, out, doc, err = cull([str(frame), "--json", "--decisional", "--fast"], env_extra)
    check("live_jev_exit_zero", rc == 0 and isinstance(doc, dict), f"rc={rc} err={err[-300:]}")
    if not isinstance(doc, dict):
        return
    check("live_jev_backend_reported",
          (doc.get("decision_backend") or {}).get("backend") == "jev_http",
          str(doc.get("decision_backend")))
    check("live_jev_hybrid_mode", doc.get("decision_mode") == "hybrid_decisional")
    items = doc.get("items") or []
    check("live_jev_item_answered",
          len(items) == 1 and 1.0 <= float(items[0]["keeper_score_1to10"]) <= 10.0)
    if key:
        check("live_jev_api_key_not_echoed", key not in out and key not in err)


def main() -> int:
    if not CLI.is_file():
        print(f"[FAIL] P29-B: binary not built ({CLI})", flush=True)
        return 1
    server = start_server()
    try:
        with tempfile.TemporaryDirectory(prefix="bt_p29b_") as td:
            tmp = Path(td)
            test_help_mentions_backend_env()
            shoot = make_shoot(tmp, 3)
            test_jev_http_round_trip(shoot, tmp, 3)
            test_jev_http_alt_answers(shoot, tmp)
            test_jev_alias_and_model(shoot, tmp)
            test_jev_http_failures(shoot, tmp)
            test_jev_bad_config(shoot, tmp)
            test_local_backend_keeps_fail_loud(shoot, tmp)
            test_optional_live_jev(shoot)
    finally:
        server.shutdown()
        server.server_close()
    print(f"\nP29-B CLI decision backend: {PASS} passed, {FAIL} failed, {SKIP} skipped",
          flush=True)
    return 1 if FAIL else 0


if __name__ == "__main__":
    sys.exit(main())
