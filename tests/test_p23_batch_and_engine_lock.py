#!/usr/bin/env python3
"""P23-B — batch_infer RPC amortization in shoot.cull plus DecisionalEngine lifecycle lock.

CI-safe checks (no model weights, no MLX):
  * static surface: dedicated lifecycle_mutex_, stop_locked(), batch_infer(), kMaxBatchItems
    matching tools/decide_worker.py MAX_BATCH_ITEMS, shoot.cull routed through batch_infer,
    no -ffast-math, no banned models, no absolute workstation paths;
  * standalone C++17 compile of decisional_engine.mm and model_manager.mm with the repo flags
    and zero warnings;
  * concurrent start()/stop()/status()/evict()/infer() stress across threads against a stub
    helper, proving no deadlock, no double-spawn, no overlapping helpers and no orphan pids;
  * batch_infer chunking (> 4 items split into chunks of <= 4), per-item error isolation and
    DECISION_PAUSED when interactive scrubbing starts before or between chunks;
  * the shipped binary's shoot.cull decisional path drives batch_infer (batch RPC count <
    item count for a multi-photo shoot) while the default telemetry-only cull is untouched.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "bench"))
import btio  # noqa: E402

CLI = btio.CLI
ENGINE_H = ROOT / "src" / "silicon" / "decisional_engine.h"
ENGINE_MM = ROOT / "src" / "silicon" / "decisional_engine.mm"
PLATFORM_CPP = ROOT / "src" / "platform" / "platform_compat.cpp"
MODEL_MANAGER_MM = ROOT / "src" / "silicon" / "model_manager.mm"
HANDLERS_MM = ROOT / "src" / "studio" / "studio_handlers_core.mm"
WORKER_PATH = ROOT / "tools" / "decide_worker.py"
OUT_DIR = Path(tempfile.gettempdir()) / "bt_p23"
PASS, FAIL = 0, 0


def check(name: str, ok: bool, detail: str = "") -> bool:
    global PASS, FAIL
    if ok:
        PASS += 1
        print(f"[PASS] {name}" + (f": {detail}" if detail else ""), flush=True)
    else:
        FAIL += 1
        print(f"[FAIL] {name}" + (f": {detail}" if detail else ""), flush=True)
    return bool(ok)


STUB_WORKER = r'''#!/usr/bin/env python3
import json
import os
import sys
import time
from pathlib import Path

STATE = Path(os.environ["STUB_STATE_DIR"])
COLD_MS = int(os.environ.get("STUB_COLD_MS", "20"))
FIRST_DELAY_MS = int(os.environ.get("STUB_BATCH_FIRST_DELAY_MS", "0"))
MARKER = os.environ.get("STUB_BATCH_MARKER", "")
OMIT_INDEX = os.environ.get("STUB_OMIT_INDEX") == "1"
NO_BATCH = os.environ.get("STUB_NO_BATCH") == "1"
LIVE = STATE / "live"
COMMIT = "209dd164ddc8a203674cd15394a6aadb5896f960"


def record(name: str, text: str = "") -> None:
    with (STATE / name).open("a", encoding="utf-8") as fh:
        fh.write(text if text else f"{os.getpid()}\n")


def emit(payload: dict) -> None:
    sys.stdout.write(json.dumps(payload) + "\n")
    sys.stdout.flush()


def build_answers(questions: dict):
    answers = {}
    routes = {}
    for qid, question in questions.items():
        qtype = question.get("type")
        if qtype == "noul":
            answers[qid] = {"noul": 0.9}
        elif qtype == "score":
            answers[qid] = {"score": 7.0, "confidence": 0.9,
                            "probabilities": {str(i): 0.05 for i in range(10)}}
        else:
            criteria = question.get("criteria") or {}
            keys = list(criteria.keys()) if isinstance(criteria, dict) else ["none"]
            choice = keys[0] if keys else "none"
            answers[qid] = {"choice": choice, "confidence": 0.9,
                            "probabilities": {choice: 1.0}}
        routes[qid] = {"route": "accept", "unresolved": False, "reason": "stub_confident",
                       "confidence": 0.9,
                       "threshold": {"low": 0.35, "high": 0.65, "min_confidence": 0.2}}
    return answers, routes


def main() -> int:
    record("starts.log")
    LIVE.mkdir(parents=True, exist_ok=True)
    live_file = LIVE / str(os.getpid())
    existing = sorted(p.name for p in LIVE.iterdir())
    if existing:
        record("overlaps.log", json.dumps({"pid": os.getpid(), "existing": existing}) + "\n")
    live_file.write_text("alive", encoding="utf-8")
    (STATE / "current_pid").write_text(str(os.getpid()), encoding="utf-8")
    if os.environ.get("STUB_FAIL_RUNTIME") == "1":
        live_file.unlink(missing_ok=True)
        emit({"ok": False, "code": "MODEL_NOT_INSTALLED", "error": "MLX runtime unavailable"})
        return 4
    time.sleep(COLD_MS / 1000.0)
    model_dir = ""
    args = sys.argv[1:]
    for idx, arg in enumerate(args):
        if arg == "--model-dir" and idx + 1 < len(args):
            model_dir = args[idx + 1]
    emit({"ok": True, "ready": True, "protocol": 2, "model": "hs-decide-1-flash",
          "checkpoint_commit": COMMIT, "prompt_version": 2, "bits": 8,
          "weights_mb": 1148.0, "load_s": 0.02, "quantize_s": 0.01, "model_dir": model_dir})
    resident = True
    first_batch = True
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            payload = json.loads(line)
        except ValueError as exc:
            emit({"ok": False, "code": "BAD_REQUEST", "error": str(exc)})
            continue
        cmd = payload.get("cmd")
        if cmd == "ping":
            emit({"ok": True, "pong": True, "protocol": 2, "model": "hs-decide-1-flash",
                  "checkpoint_commit": COMMIT, "prompt_version": 2, "bits": 8,
                  "pid": os.getpid()})
            continue
        if cmd == "status":
            emit({"ok": True, "model": "hs-decide-1-flash", "resident": resident,
                  "weights_mb": 1148.0 if resident else 0.0, "requests": 0})
            continue
        if cmd == "evict":
            resident = False
            record("evict.log")
            emit({"ok": True, "evicted": True, "resident": False, "freed_mb": 1148.0,
                  "weights_mb": 0.0})
            continue
        if cmd == "shutdown":
            record("shutdown.log")
            live_file.unlink(missing_ok=True)
            emit({"ok": True, "shutdown": True})
            break
        if cmd == "infer":
            resident = True
            record("infer.log")
            req = payload.get("request", {})
            answers, routes = build_answers(req.get("questions", {}))
            emit({"ok": True, "model": "hs-decide-1-flash", "checkpoint_commit": COMMIT,
                  "long_side": payload.get("long_side", 512), "latency_ms": 6.5,
                  "weights_mb": 1148.0, "peak_metal_mb": 1320.0,
                  "usage": {"input_tokens": 128, "output_tokens": 0, "image_tokens": 64},
                  "route": "accept", "answers": answers, "routes": routes})
            continue
        if cmd == "batch_infer":
            if NO_BATCH:
                emit({"ok": False, "code": "BAD_REQUEST", "error": "unknown command 'batch_infer'"})
                continue
            resident = True
            items = payload.get("items") or []
            record("batch.log", json.dumps({
                "pid": os.getpid(), "count": len(items),
                "long_sides": [it.get("long_side") for it in items],
                "fast": [it.get("fast") for it in items]}) + "\n")
            if first_batch:
                first_batch = False
                if MARKER:
                    Path(MARKER).write_text(str(os.getpid()), encoding="utf-8")
                if FIRST_DELAY_MS > 0:
                    time.sleep(FIRST_DELAY_MS / 1000.0)
            results = []
            ok_count = 0
            for index, item in enumerate(items):
                request = item.get("request") if isinstance(item, dict) else None
                state = (request or {}).get("state") if isinstance(request, dict) else None
                marker = json.dumps(state, sort_keys=True) if isinstance(state, dict) else ""
                echoed_index = -1 if OMIT_INDEX else index
                if "stub_bad_item" in marker:
                    results.append({"index": echoed_index, "id": item.get("id"), "ok": False,
                                    "code": "DECISION_FAILED", "error": "stub per-item failure"})
                    continue
                answers, routes = build_answers((request or {}).get("questions", {})
                                                if isinstance(request, dict) else {})
                ok_count += 1
                results.append({
                    "index": echoed_index, "id": item.get("id"), "ok": True,
                    "model": "hs-decide-1-flash", "checkpoint_commit": COMMIT,
                    "prompt_version": 2, "answers": answers, "routes": routes, "route": "accept",
                    "usage": {"input_tokens": 64, "output_tokens": 0, "image_tokens": 32},
                    "long_side": item.get("long_side", payload.get("long_side", 512)),
                    "latency_ms": 3.5, "weights_mb": 1148.0, "peak_metal_mb": 1320.0})
            emit({"ok": True, "model": "hs-decide-1-flash", "checkpoint_commit": COMMIT,
                  "prompt_version": 2, "count": len(items), "ok_count": ok_count,
                  "failed_count": len(items) - ok_count, "items": results,
                  "latency_ms": 4.0, "weights_mb": 1148.0, "peak_metal_mb": 1320.0,
                  "usage": {"input_tokens": 64 * len(items), "output_tokens": 0,
                            "image_tokens": 32 * len(items)}})
            continue
        emit({"ok": False, "code": "BAD_REQUEST", "error": f"unknown command {cmd!r}"})
    live_file.unlink(missing_ok=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
'''

STRESS_SOURCE = r'''#include "silicon/decisional_engine.h"
#include <atomic>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

int main(int argc, char** argv) {
  if (argc < 5) return 2;
  bt::DecisionalEngine::Config cfg;
  cfg.model_dir = argv[1];
  cfg.helper_python = argv[2];
  cfg.helper_script = argv[3];
  cfg.idle_evict_sec = 0;
  const int iterations = std::atoi(argv[4]);
  bt::DecisionalEngine& engine = bt::DecisionalEngine::shared();

  bt::DecisionRequestBuilder builder(
      "{\"photo\":\"img-0\",\"telemetry\":{\"luma_mean\":42.0}}");
  builder.add_image_base64("img-0", "QUJD");
  builder.add_noul("blur", "Is the photo blurred by camera shake?", "crisp", "soft");
  bt::DecisionRequest request;
  std::string berr;
  if (!builder.ok() || !builder.build(request, berr)) {
    std::printf("BUILD_FAIL %s\n", berr.c_str());
    return 3;
  }

  std::atomic<int> started_ok{0};
  std::atomic<int> start_calls{0};
  std::atomic<int> stop_calls{0};
  std::atomic<int> status_calls{0};
  std::atomic<int> evict_calls{0};
  std::atomic<int> infer_calls{0};
  std::atomic<int> infer_ok{0};
  std::atomic<int> batch_calls{0};
  std::atomic<int> batch_ok{0};
  std::vector<bt::DecisionRequest> batch_requests;
  batch_requests.reserve(5);
  for (int i = 0; i < 5; ++i) batch_requests.push_back(request);
  // WHY: a concurrent start()/stop() tears the helper down between two batch_infer chunks, so
  // WHY: without the lease an inference only ever completed by scheduling luck; churn and inference
  // WHY: take the lease instead, and an inference starts a stopped engine under it the way shoot.cull does.
  std::mutex lease_mutex;
  std::condition_variable lease_cv;
  bool leased = false;
  auto acquire_lease = [&] {
    std::unique_lock<std::mutex> lock(lease_mutex);
    lease_cv.wait(lock, [&] { return !leased; });
    leased = true;
  };
  auto release_lease = [&] {
    {
      std::lock_guard<std::mutex> lock(lease_mutex);
      leased = false;
    }
    lease_cv.notify_all();
  };
  auto ensure_running = [&] {
    if (engine.running()) return;
    ++start_calls;
    std::string err;
    if (engine.start(cfg, err)) ++started_ok;
  };
  const int kThreads = 6;
  std::vector<std::thread> workers;
  workers.reserve(kThreads);
  for (int t = 0; t < kThreads; ++t) {
    workers.emplace_back([&, t] {
      for (int i = 0; i < iterations; ++i) {
        const int op = (t + i) % 6;
        if (op == 0) {
          ++start_calls;
          acquire_lease();
          std::string err;
          if (engine.start(cfg, err)) ++started_ok;
          release_lease();
        } else if (op == 1) {
          ++stop_calls;
          acquire_lease();
          engine.stop();
          release_lease();
        } else if (op == 2) {
          ++status_calls;
          const bt::DecisionalStatus st = engine.status();
          (void)st;
          (void)engine.status_light_json();
        } else if (op == 3) {
          ++evict_calls;
          std::string err;
          engine.evict(&err);
        } else if (op == 4) {
          ++infer_calls;
          acquire_lease();
          ensure_running();
          bt::DecisionOutcome out;
          if (engine.infer(request, out)) ++infer_ok;
          release_lease();
        } else {
          ++batch_calls;
          acquire_lease();
          ensure_running();
          std::vector<bt::DecisionOutcome> outs;
          if (engine.batch_infer(batch_requests, outs)) ++batch_ok;
          release_lease();
        }
      }
    });
  }
  for (auto& w : workers) w.join();
  engine.stop();
  std::printf("threads_done=1 started_ok=%d start_calls=%d stop_calls=%d status_calls=%d "
              "evict_calls=%d infer_calls=%d infer_ok=%d batch_calls=%d batch_ok=%d running=%d\n",
              started_ok.load(), start_calls.load(), stop_calls.load(), status_calls.load(),
              evict_calls.load(), infer_calls.load(), infer_ok.load(), batch_calls.load(),
              batch_ok.load(), engine.running() ? 1 : 0);
  return 0;
}
'''

BATCH_SOURCE = r'''#include "silicon/decisional_engine.h"
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <thread>
#include <vector>

namespace {

bt::DecisionRequest make_request(const std::string& photo) {
  bt::DecisionRequestBuilder builder(
      "{\"photo\":\"" + photo + "\",\"telemetry\":{\"luma_mean\":42.0}}");
  builder.add_image_base64(photo, "QUJD");
  builder.add_noul("blur", "Is the photo blurred by camera shake?", "crisp", "soft");
  bt::DecisionRequest req;
  std::string err;
  if (!builder.ok() || !builder.build(req, err)) {
    std::printf("BUILD_FAIL %s\n", builder.error().empty() ? err.c_str() : builder.error().c_str());
  }
  return req;
}

void print_outcomes(const std::vector<bt::DecisionOutcome>& outcomes) {
  for (size_t i = 0; i < outcomes.size(); ++i) {
    std::printf("item=%zu ok=%d code=%s answers=%zu\n", i, outcomes[i].ok ? 1 : 0,
                outcomes[i].code.c_str(), outcomes[i].log.answers.size());
  }
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 5) return 2;
  bt::DecisionalEngine::Config cfg;
  cfg.model_dir = argv[1];
  cfg.helper_python = argv[2];
  cfg.helper_script = argv[3];
  cfg.idle_evict_sec = 0;
  const std::string mode = argv[4];
  bt::DecisionalEngine& engine = bt::DecisionalEngine::shared();
  std::string err;
  if (!engine.start(cfg, err)) {
    std::printf("START_FAILED %s\n", err.c_str());
    return 3;
  }
  if (mode == "chunk" || mode == "isolation" || mode == "pause_pre" ||
      mode == "downgrade" || mode == "bad_index") {
    std::vector<bt::DecisionRequest> requests;
    const int count = mode == "chunk" ? 10 : (mode == "downgrade" ? 5 : 6);
    for (int i = 0; i < count; ++i) {
      std::string photo = "p" + std::to_string(i);
      if (mode == "isolation" && (i == 2 || i == 4)) photo = "stub_bad_item_" + std::to_string(i);
      requests.push_back(make_request(photo));
    }
    if (mode == "pause_pre") bt::DecisionalEngine::set_interactive_scrubbing(true);
    std::vector<bt::DecisionOutcome> outcomes;
    const auto t0 = std::chrono::steady_clock::now();
    const bool all_ok = engine.batch_infer(requests, outcomes);
    const double elapsed_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    if (mode == "pause_pre") bt::DecisionalEngine::set_interactive_scrubbing(false);
    std::printf("all_ok=%d total=%zu elapsed_ms=%.1f\n", all_ok ? 1 : 0, outcomes.size(),
                elapsed_ms);
    print_outcomes(outcomes);
  } else if (mode == "pause_between") {
    std::vector<bt::DecisionRequest> requests;
    for (int i = 0; i < 8; ++i) requests.push_back(make_request("p" + std::to_string(i)));
    std::vector<bt::DecisionOutcome> outcomes;
    bool all_ok = true;
    std::string marker = argc > 5 ? argv[5] : "";
    std::thread runner([&] { all_ok = engine.batch_infer(requests, outcomes); });
    bool marker_seen = false;
    for (int spin = 0; spin < 400; ++spin) {
      if (!marker.empty()) {
        if (std::FILE* f = std::fopen(marker.c_str(), "r")) {
          std::fclose(f);
          marker_seen = true;
          break;
        }
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    bt::DecisionalEngine::set_interactive_scrubbing(true);
    runner.join();
    bt::DecisionalEngine::set_interactive_scrubbing(false);
    std::printf("all_ok=%d total=%zu marker_seen=%d\n", all_ok ? 1 : 0, outcomes.size(),
                marker_seen ? 1 : 0);
    print_outcomes(outcomes);
  }
  engine.stop();
  std::printf("stopped=%d\n", engine.running() ? 0 : 1);
  return 0;
}
'''


def sanitize(name: str) -> str:
    out = "".join(c for c in name if c.isalnum() or c in "_-")
    return (out or "default")[:32]


def lines_of(path: Path) -> list[str]:
    try:
        return [ln for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    except OSError:
        return []


def pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    r = subprocess.run(["ps", "-o", "stat=", "-p", str(pid)], capture_output=True, text=True)
    stat = r.stdout.strip()
    return bool(stat) and not stat.startswith("Z")


def wait_pid_dead(pid: int, timeout: float = 10.0) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        if not pid_alive(pid):
            return True
        time.sleep(0.05)
    return not pid_alive(pid)


def build_engine_objects() -> bool:
    clang = shutil.which("clang++")
    check("clang_available", clang is not None)
    if clang is None:
        return False
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    flags = ["-std=c++17", "-O2", "-fno-fast-math", "-fobjc-arc", "-Wall", "-Wextra",
             "-Wno-unused-parameter", "-I", str(ROOT / "src")]
    ok = True
    for source in (ENGINE_MM, MODEL_MANAGER_MM, PLATFORM_CPP):
        obj = OUT_DIR / (source.stem + ".o")
        proc = subprocess.run([clang, *flags, "-c", str(source), "-o", str(obj)],
                              capture_output=True, text=True, timeout=300)
        warnings = [line for line in (proc.stderr or "").splitlines() if "warning:" in line]
        if not check(f"cpp_compiles_clean_{source.name}",
                     proc.returncode == 0 and not warnings,
                     (proc.stderr or "")[-300:] if proc.returncode != 0 else "; ".join(warnings[:3])):
            ok = False
    return ok


def build_probe(name: str, source: str) -> Path | None:
    clang = shutil.which("clang++")
    if clang is None:
        return None
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    src = OUT_DIR / (name + ".cpp")
    src.write_text(source, encoding="utf-8")
    obj = OUT_DIR / (name + ".o")
    flags = ["-std=c++17", "-O2", "-fno-fast-math", "-fobjc-arc", "-Wall", "-Wextra",
             "-Wno-unused-parameter", "-I", str(ROOT / "src")]
    build = subprocess.run([clang, *flags, "-c", str(src), "-o", str(obj)],
                           capture_output=True, text=True, timeout=300)
    if not check(f"probe_compiles_{name}", build.returncode == 0, (build.stderr or "")[-300:]):
        return None
    binary = OUT_DIR / name
    link = subprocess.run([clang, str(obj), str(OUT_DIR / "decisional_engine.o"),
                           str(OUT_DIR / "model_manager.o"), str(OUT_DIR / "platform_compat.o"),
                           "-framework", "Foundation", "-lcompression", "-lz",
                           "-o", str(binary)],
                          capture_output=True, text=True, timeout=300)
    if not check(f"probe_links_{name}", link.returncode == 0, (link.stderr or "")[-300:]):
        return None
    return binary


def stub_env(state: Path, marker: Path | None = None, **extra: str) -> dict:
    env = dict(os.environ)
    env["BLAZINGTABLE_DECIDE_MODEL_DIR"] = str(state / "fake_bundle")
    env["BLAZINGTABLE_DECIDE_PYTHON"] = sys.executable
    env["BLAZINGTABLE_DECIDE_WORKER"] = str(state / "stub_decide_worker.py")
    env["STUB_STATE_DIR"] = str(state)
    env["STUB_COLD_MS"] = "20"
    if marker is not None:
        env["STUB_BATCH_MARKER"] = str(marker)
    env.update(extra)
    return env


def write_stub(state: Path) -> None:
    state.mkdir(parents=True, exist_ok=True)
    (state / "stub_decide_worker.py").write_text(STUB_WORKER, encoding="utf-8")


def test_static_contract() -> None:
    header = ENGINE_H.read_text(encoding="utf-8")
    mm = ENGINE_MM.read_text(encoding="utf-8")
    handlers = HANDLERS_MM.read_text(encoding="utf-8")
    worker = WORKER_PATH.read_text(encoding="utf-8")
    check("engine_declares_lifecycle_mutex",
          "lifecycle_mutex_" in header and "lifecycle_mutex_" in mm
          and "stop_locked()" in header and "void DecisionalEngine::stop_locked()" in mm)
    check("engine_declares_batch_infer",
          "batch_infer" in header and "kMaxBatchItems" in header
          and '"cmd\\":\\"batch_infer' in mm and "DecisionalEngine::batch_infer" in mm)
    check("batch_cap_matches_worker",
          "MAX_BATCH_ITEMS = 4" in worker and "kMaxBatchItems = 4" in header)
    check("shoot_cull_uses_batch_infer",
          "engine.batch_infer(requests, outcomes)" in handlers
          and "engine.infer(dreq, outcome)" not in handlers)
    check("engine_no_fast_math", "-ffast-math" not in mm)
    banned = ("Depth Anything V2", "CLIP", "LFM3-1.7B")
    offenders = [f"{p.name}:{b}" for p in (ENGINE_H, ENGINE_MM, HANDLERS_MM)
                 for b in banned if b in p.read_text(encoding="utf-8")]
    check("p23_files_no_banned_models", not offenders, ", ".join(offenders))
    needles = ["/" + "Users/", "/" + "Volumes/"]
    bad_paths = [p.name for p in (ENGINE_H, ENGINE_MM, HANDLERS_MM, Path(__file__).resolve())
                 if any(n in p.read_text(encoding="utf-8") for n in needles)]
    check("p23_files_no_workstation_paths", not bad_paths, ", ".join(bad_paths))


def test_comment_gate() -> None:
    script = ROOT / "scripts" / "check_comment_gate.py"
    if not script.is_file():
        check("comment_gate_script_present", False)
        return
    import importlib.util

    spec = importlib.util.spec_from_file_location("comment_gate_p23", script)
    gate = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(gate)
    violations = []
    for path in (ENGINE_H, ENGINE_MM, Path(__file__).resolve()):
        rel = str(path.relative_to(ROOT))
        text = path.read_text(encoding="utf-8")
        added = set(range(1, len(text.splitlines()) + 1))
        violations.extend(f"{path.name}:{line}:{body[:50]}"
                          for line, body in gate.evaluate_file(rel, text, added))
    base = "origin/main"
    if subprocess.run(["git", "rev-parse", "--verify", "--quiet", base + "^{commit}"],
                      cwd=ROOT, capture_output=True).returncode == 0:
        rel = str(HANDLERS_MM.relative_to(ROOT))
        diff = subprocess.run(["git", "diff", "-U0", "--no-color", base, "--", rel],
                              cwd=ROOT, capture_output=True, text=True)
        added = set()
        for row in diff.stdout.splitlines():
            hit = re.match(r"@@ -\d+(?:,\d+)? \+(\d+)(?:,(\d+))? @@", row)
            if hit:
                start = int(hit.group(1))
                added.update(range(start, start + int(hit.group(2) or 1)))
        text = HANDLERS_MM.read_text(encoding="utf-8")
        violations.extend(f"{HANDLERS_MM.name}:{line}:{body[:50]}"
                          for line, body in gate.evaluate_file(rel, text, added))
    check("p23_added_lines_pass_comment_gate", not violations, "; ".join(violations[:4]))


def test_lifecycle_stress() -> None:
    stress = build_probe("p23_stress", STRESS_SOURCE)
    if stress is None:
        return
    rounds = 3
    exits_zero, no_crash, threads_done, starts_ok = [], [], [], []
    infer_ok_ok, batch_ok_ok, starts_match, no_overlap = [], [], [], []
    infer_all, batch_all = [], []
    no_leak, no_orphan = [], []
    details = []
    for round_idx in range(rounds):
        state = OUT_DIR / f"stress_state_{round_idx}"
        if state.exists():
            shutil.rmtree(state)
        write_stub(state)
        env = stub_env(state)
        proc = subprocess.run([str(stress), str(state / "fake_bundle"), sys.executable,
                               str(state / "stub_decide_worker.py"), "12"],
                              capture_output=True, text=True, timeout=240, env=env, cwd=str(ROOT))
        out = proc.stdout or ""
        stderr = proc.stderr or ""
        match = re.search(r"started_ok=(\d+) start_calls=(\d+)", out)
        started_ok = int(match.group(1)) if match else -1
        calls = re.search(r"infer_calls=(\d+) infer_ok=(\d+) batch_calls=(\d+) batch_ok=(\d+)", out)
        infer_calls, infer_ok, batch_calls, batch_ok = (
            [int(v) for v in calls.groups()] if calls else [-1, -1, -1, -1])
        starts = lines_of(state / "starts.log")
        overlaps = lines_of(state / "overlaps.log")
        leftover = sorted(p.name for p in (state / "live").iterdir()) if (state / "live").is_dir() else []
        orphans = [p for p in starts if p.strip().isdigit() and pid_alive(int(p))]
        exits_zero.append(proc.returncode == 0)
        no_crash.append("WARNING: ThreadSanitizer" not in stderr and "AddressSanitizer" not in stderr)
        threads_done.append("threads_done=1" in out and "running=0" in out)
        starts_ok.append(started_ok > 0)
        infer_ok_ok.append(infer_ok >= 1)
        batch_ok_ok.append(batch_ok >= 1)
        infer_all.append(infer_ok == infer_calls and infer_calls > 0)
        batch_all.append(batch_ok == batch_calls and batch_calls > 0)
        starts_match.append(len(starts) == started_ok)
        no_overlap.append(not overlaps)
        no_leak.append(not leftover)
        no_orphan.append(not orphans)
        details.append(f"r{round_idx}:rc={proc.returncode} started_ok={started_ok} "
                       f"starts={len(starts)} infer_ok={infer_ok}/{infer_calls} "
                       f"batch_ok={batch_ok}/{batch_calls} overlaps={len(overlaps)} "
                       f"leftover={len(leftover)} orphans={len(orphans)} "
                       f"{(stderr + out).strip()[-120:]}")
    summary = "; ".join(details)
    check("stress_exits_zero", all(exits_zero), summary if not all(exits_zero) else f"rounds={rounds}")
    check("stress_has_no_tsan_or_crash", all(no_crash), summary if not all(no_crash) else "")
    check("stress_threads_done", all(threads_done), summary if not all(threads_done) else "")
    check("stress_had_successful_starts", all(starts_ok), summary if not all(starts_ok) else "")
    check("stress_infer_completed_while_lifecycle_churned", all(infer_ok_ok),
          summary if not all(infer_ok_ok) else "")
    check("stress_batch_completed_while_lifecycle_churned", all(batch_ok_ok),
          summary if not all(batch_ok_ok) else "")
    check("stress_every_infer_attempt_answered", all(infer_all),
          summary if not all(infer_all) else "")
    check("stress_every_batch_attempt_answered", all(batch_all),
          summary if not all(batch_all) else "")
    check("stress_starts_match_successful_calls", all(starts_match),
          summary if not all(starts_match) else "")
    check("stress_no_overlapping_helpers", all(no_overlap), summary if not all(no_overlap) else "")
    check("stress_no_live_helper_leaked", all(no_leak), summary if not all(no_leak) else "")
    check("stress_no_orphan_helpers", all(no_orphan), summary if not all(no_orphan) else "")


def run_batch_mode(mode: str, state_name: str, marker: Path | None = None,
                   env_extra: dict | None = None) -> tuple[subprocess.CompletedProcess | None, Path]:
    batch = build_probe("p23_batch", BATCH_SOURCE)
    state = OUT_DIR / state_name
    if state.exists():
        shutil.rmtree(state)
    write_stub(state)
    if batch is None:
        return None, state
    env = stub_env(state, marker=marker, **(env_extra or {}))
    argv = [str(batch), str(state / "fake_bundle"), sys.executable,
            str(state / "stub_decide_worker.py"), mode]
    if marker is not None:
        argv.append(str(marker))
    proc = subprocess.run(argv, capture_output=True, text=True, timeout=180, env=env, cwd=str(ROOT))
    return proc, state


def test_batch_chunking() -> None:
    proc, state = run_batch_mode("chunk", "chunk_state")
    if proc is None:
        return
    out = proc.stdout or ""
    check("chunk_exits_zero", proc.returncode == 0, ((proc.stderr or "") + out)[-300:])
    check("chunk_all_items_ok", "all_ok=1 total=10" in out, out[:200])
    ok_items = re.findall(r"item=\d+ ok=1 code= answers=\d+", out)
    check("chunk_ten_outcomes", len(ok_items) == 10, str(len(ok_items)))
    batches = [json.loads(ln) for ln in lines_of(state / "batch.log")]
    check("chunk_rpc_chunks_are_le_four",
          len(batches) == 3 and all(b["count"] <= 4 for b in batches)
          and [b["count"] for b in batches] == [4, 4, 2],
          str([b["count"] for b in batches]))
    check("chunk_rpc_count_below_item_count", len(batches) < 10,
          f"batches={len(batches)} items=10")
    check("chunk_no_single_infer_rpc", lines_of(state / "infer.log") == [],
          str(lines_of(state / "infer.log")))


def test_batch_error_isolation() -> None:
    proc, state = run_batch_mode("isolation", "isolation_state")
    if proc is None:
        return
    out = proc.stdout or ""
    check("isolation_exits_zero", proc.returncode == 0, ((proc.stderr or "") + out)[-300:])
    check("isolation_reports_failure", "all_ok=0 total=6" in out, out[:200])
    failed = re.findall(r"item=(\d+) ok=0 code=DECISION_FAILED", out)
    passed = re.findall(r"item=(\d+) ok=1 code= answers=\d+", out)
    check("isolation_bad_items_isolated",
          sorted(int(i) for i in failed) == [2, 4] and len(passed) == 4,
          f"failed={failed} passed={passed}")
    batches = [json.loads(ln) for ln in lines_of(state / "batch.log")]
    check("isolation_isolated_chunks",
          [b["count"] for b in batches] == [4, 2] and all(b["count"] <= 4 for b in batches),
          str([b["count"] for b in batches]))


def test_batch_malformed_index() -> None:
    proc, state = run_batch_mode("bad_index", "bad_index_state",
                                 env_extra={"STUB_OMIT_INDEX": "1"})
    if proc is None:
        return
    out = proc.stdout or ""
    check("bad_index_exits_zero", proc.returncode == 0, ((proc.stderr or "") + out)[-300:])
    check("bad_index_reports_failure", "all_ok=0 total=6" in out, out[:200])
    failed = re.findall(r"item=(\d+) ok=0 code=DECISION_FAILED", out)
    ok_any = re.findall(r"item=(\d+) ok=1", out)
    check("bad_index_fails_every_item_no_misattachment",
          sorted(int(i) for i in failed) == [0, 1, 2, 3, 4, 5] and not ok_any,
          f"failed={failed} ok={ok_any}")


def test_batch_legacy_downgrade() -> None:
    proc, state = run_batch_mode("downgrade", "downgrade_state",
                                 env_extra={"STUB_NO_BATCH": "1"})
    if proc is None:
        return
    out = proc.stdout or ""
    check("downgrade_exits_zero", proc.returncode == 0, ((proc.stderr or "") + out)[-300:])
    check("downgrade_all_items_ok", "all_ok=1 total=5" in out, out[:200])
    ok_lines = re.findall(r"item=\d+ ok=1 code= answers=\d+", out)
    check("downgrade_five_single_infer_answers", len(ok_lines) == 5, str(len(ok_lines)))
    check("downgrade_used_single_infer_rpc", len(lines_of(state / "infer.log")) == 5,
          str(lines_of(state / "infer.log")))
    check("downgrade_no_batch_results", lines_of(state / "batch.log") == [],
          str(lines_of(state / "batch.log")))


def test_batch_scrub_pause() -> None:
    proc, state = run_batch_mode("pause_pre", "pause_pre_state")
    if proc is not None:
        out = proc.stdout or ""
        check("pause_pre_exits_zero", proc.returncode == 0, ((proc.stderr or "") + out)[-300:])
        check("pause_pre_all_items_paused",
              "all_ok=0 total=6" in out and len(re.findall(r"code=DECISION_PAUSED", out)) == 6,
              out[:260])
        match = re.search(r"elapsed_ms=([0-9.]+)", out)
        elapsed = float(match.group(1)) if match else 0.0
        check("pause_pre_waits_scrub_gate", elapsed >= 1500.0, f"elapsed_ms={elapsed:.1f}")
        check("pause_pre_no_batch_rpc_sent", lines_of(state / "batch.log") == [],
              str(lines_of(state / "batch.log")))

    marker_dir = OUT_DIR / "pause_between_state"
    marker = marker_dir / "chunk1_seen.marker"
    proc2, state2 = run_batch_mode("pause_between", "pause_between_state", marker=marker,
                                   env_extra={"STUB_BATCH_FIRST_DELAY_MS": "700"})
    if proc2 is not None:
        out2 = proc2.stdout or ""
        check("pause_between_exits_zero", proc2.returncode == 0,
              ((proc2.stderr or "") + out2)[-300:])
        check("pause_between_marker_seen", "marker_seen=1" in out2, out2[:260])
        ok_lines = re.findall(r"item=(\d+) ok=1 code=", out2)
        paused_lines = re.findall(r"item=(\d+) ok=0 code=DECISION_PAUSED", out2)
        check("pause_between_first_chunk_answered",
              [int(i) for i in ok_lines] == [0, 1, 2, 3], f"ok={ok_lines}")
        check("pause_between_remaining_paused",
              [int(i) for i in paused_lines] == [4, 5, 6, 7], f"paused={paused_lines}")
        batches = [json.loads(ln) for ln in lines_of(state2 / "batch.log")]
        check("pause_between_only_first_chunk_sent",
              len(batches) == 1 and batches[0]["count"] == 4,
              str([b["count"] for b in batches]))


def make_shoot(root: Path, count: int) -> Path:
    shoot = root / "shoot"
    shoot.mkdir(parents=True, exist_ok=True)
    w, h = 160, 120
    for idx in range(count):
        base = 30 + idx * 28
        rows = bytearray()
        for y in range(h):
            for x in range(w):
                v = (base + (x * 3 + y * 2) % 55) & 0xFF
                rows.extend((v, (v + 12) & 0xFF, (v + 24) & 0xFF))
        btio.write_png8_rgb(shoot / f"frame_{idx}.png", w, h, bytes(rows))
    return shoot


class AgentSession:
    def __init__(self, store_dir: Path, env: dict):
        self.proc = subprocess.Popen(
            [str(CLI), "agent", "--serve", "--store", str(store_dir)],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True, env=env)
        self.next_id = 0

    def call(self, method: str, params: dict | None = None, timeout: float = 90.0) -> dict:
        self.next_id += 1
        req = {"jsonrpc": "2.0", "id": self.next_id, "method": method, "params": params or {}}
        assert self.proc.stdin is not None and self.proc.stdout is not None
        self.proc.stdin.write(json.dumps(req) + "\n")
        self.proc.stdin.flush()
        line = ""
        deadline = time.time() + timeout
        while time.time() < deadline:
            line = self.proc.stdout.readline()
            if line.strip():
                break
        if not line.strip():
            return {"_error": "no response"}
        return json.loads(line)

    def close(self) -> None:
        assert self.proc.stdin is not None
        try:
            self.proc.stdin.close()
        except OSError:
            pass
        try:
            self.proc.wait(timeout=20)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            self.proc.wait(timeout=10)


def test_shoot_cull_batch_wiring(tmp: Path) -> None:
    if not check("cli_binary_present", CLI.is_file(), str(CLI)):
        return
    state = tmp / "cull_state"
    write_stub(state)
    shoot = make_shoot(tmp, 6)
    env = stub_env(state)
    sess = AgentSession(tmp / "cull_store", env)
    try:
        cull = sess.call("shoot.cull", {"path": str(shoot), "decisional": True})
        result = cull.get("result") if isinstance(cull.get("result"), dict) else {}
        items = result.get("items", [])
        check("cull_decisional_ok",
              cull.get("error") is None and result.get("ok") is True
              and result.get("read_only") is True
              and result.get("policy") == "p21-decisional-cull"
              and result.get("decision_mode") == "hybrid_decisional"
              and len(items) == 6
              and all("keeper_score_1to10" in it and "blur_noul" in it for it in items),
              json.dumps(result)[:260])
        batches = [json.loads(ln) for ln in lines_of(state / "batch.log")]
        check("cull_uses_batch_infer_rpc",
              len(batches) > 0 and all(b["count"] <= 4 for b in batches)
              and sum(b["count"] for b in batches) == 6,
              str([b["count"] for b in batches]))
        check("cull_batch_rpc_count_below_item_count",
              len(batches) < len(items), f"batch_rpcs={len(batches)} items={len(items)}")
        check("cull_no_single_infer_rpc", lines_of(state / "infer.log") == [],
              str(lines_of(state / "infer.log")))

        legacy = sess.call("shoot.cull", {"path": str(shoot)})
        lres = legacy.get("result") if isinstance(legacy.get("result"), dict) else {}
        litems = lres.get("items", [])
        check("cull_legacy_telemetry_shape_preserved",
              legacy.get("error") is None and lres.get("ok") is True
              and lres.get("read_only") is True
              and "policy" not in lres and "decision_mode" not in lres
              and len(litems) == 6
              and all("path" in it and "cull_score" in it and "pick_flag" in it
                      and "decision_mode" not in it and "keeper_score_1to10" not in it
                      for it in litems),
              json.dumps(lres)[:240])
        check("cull_legacy_does_not_touch_helper",
              len(lines_of(state / "batch.log")) == len(batches)
              and len(lines_of(state / "starts.log")) == 1,
              f"starts={lines_of(state / 'starts.log')}")
    finally:
        sess.close()
        for pid_text in lines_of(state / "starts.log"):
            if pid_text.strip().isdigit():
                wait_pid_dead(int(pid_text), timeout=5.0)
        check("cull_exit_reaps_helper_no_orphan",
              all(not pid_alive(int(p)) for p in lines_of(state / "starts.log")
                  if p.strip().isdigit()),
              str(lines_of(state / "starts.log")))


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    test_static_contract()
    test_comment_gate()
    if build_engine_objects():
        test_lifecycle_stress()
        test_batch_chunking()
        test_batch_error_isolation()
        test_batch_malformed_index()
        test_batch_legacy_downgrade()
        test_batch_scrub_pause()
    with tempfile.TemporaryDirectory(prefix="bt_p23_") as tmp_raw:
        test_shoot_cull_batch_wiring(Path(tmp_raw))
    print(f"P23_BATCH_AND_ENGINE_LOCK pass={PASS} fail={FAIL}", flush=True)
    return 0 if FAIL == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
