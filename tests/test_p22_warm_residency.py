#!/usr/bin/env python3
"""P22-A — hs-decide-1-flash warm residency in session_host and Studio Kernel.

Drives the shipped binary with a deterministic stub helper (no MLX weights needed):
  * session_host lifecycle RPCs (decisional_status / warm / evict / scrub) keep the
    helper resident across repeated warm calls (one cold start per session);
  * the Studio Kernel keeps the same warm helper across repeated shoot.cull RPCs so a
    second cull pays no cold start (pipeline.model_start_ms == 0, warm_infer_count grows)
    and the helper process is never spawned twice;
  * interactive scrub pause blocks inference with DECISION_PAUSED and resumes cleanly;
  * explicit evict releases the MX weights while keeping the helper process alive;
  * shutdown reaps the helper child process with zero orphans and removes the socket;
  * missing weights and a missing MLX runtime fail loudly with MODEL_NOT_INSTALLED and
    [MODEL_NOT_INSTALLED], never a telemetry-only fake fallback;
  * shoot.cull without the decisional flag keeps the legacy read-only telemetry-only
    JSON shape and never touches the model.
"""
from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "bench"))
import btio  # noqa: E402

CLI = btio.CLI
PASS, FAIL = 0, 0


def check(name: str, ok: bool, detail: str = "") -> None:
    global PASS, FAIL
    if ok:
        PASS += 1
        print(f"[PASS] {name}" + (f": {detail}" if detail else ""), flush=True)
    else:
        FAIL += 1
        print(f"[FAIL] {name}" + (f": {detail}" if detail else ""), flush=True)


def sanitize(name: str) -> str:
    out = "".join(c for c in name if c.isalnum() or c in "_-")
    return (out or "default")[:32]


def sock_path(session: str) -> Path:
    return Path(f"/tmp/blazingtable_{os.getuid()}_{sanitize(session)}.sock")


def lock_path(session: str) -> Path:
    return Path(str(sock_path(session)) + ".lock")


def rpc_line(path: Path, obj, timeout: float = 30.0) -> dict:
    payload = (json.dumps(obj) + "\n").encode()
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
        s.settimeout(timeout)
        s.connect(str(path))
        s.sendall(payload)
        buf = b""
        while b"\n" not in buf:
            try:
                chunk = s.recv(65536)
            except (socket.timeout, OSError):
                break
            if not chunk:
                break
            buf += chunk
        text = buf.decode("utf-8", "replace").strip()
    try:
        return json.loads(text)
    except ValueError:
        return {"_raw": text}


def wait_for_socket(path: Path, proc: subprocess.Popen, timeout: float = 45.0) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        if proc.poll() is not None:
            return False
        if path.exists():
            try:
                pong = rpc_line(path, {"cmd": "ping"}, timeout=5.0)
                if pong.get("ok") is True:
                    return True
            except OSError:
                pass
        time.sleep(0.05)
    return False


def pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    r = subprocess.run(["ps", "-o", "stat=", "-p", str(pid)], capture_output=True, text=True)
    stat = r.stdout.strip()
    return bool(stat) and not stat.startswith("Z")


def wait_pid_dead(pid: int, timeout: float = 15.0) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        if not pid_alive(pid):
            return True
        time.sleep(0.05)
    return not pid_alive(pid)


STUB_WORKER = r'''#!/usr/bin/env python3
import json
import os
import sys
import time
from pathlib import Path

STATE = Path(os.environ["STUB_STATE_DIR"])
COLD_MS = int(os.environ.get("STUB_COLD_MS", "350"))


def record(name: str) -> None:
    with (STATE / name).open("a", encoding="utf-8") as fh:
        fh.write(f"{os.getpid()}\n")


def emit(payload: dict) -> None:
    sys.stdout.write(json.dumps(payload) + "\n")
    sys.stdout.flush()


def main() -> int:
    record("starts.log")
    (STATE / "current_pid").write_text(str(os.getpid()), encoding="utf-8")
    if os.environ.get("STUB_FAIL_RUNTIME") == "1":
        emit({"ok": False, "code": "MODEL_NOT_INSTALLED", "error": "MLX runtime unavailable"})
        return 4
    time.sleep(COLD_MS / 1000.0)
    model_dir = ""
    args = sys.argv[1:]
    for idx, arg in enumerate(args):
        if arg == "--model-dir" and idx + 1 < len(args):
            model_dir = args[idx + 1]
    if os.environ.get("STUB_ARTIFACT"):
        return 3
    emit({
        "ok": True,
        "ready": True,
        "protocol": 2,
        "model": "hs-decide-1-flash",
        "checkpoint_commit": "209dd164ddc8a203674cd15394a6aadb5896f960",
        "prompt_version": 2,
        "bits": 8,
        "weights_mb": 1148.0,
        "load_s": 0.2,
        "quantize_s": 0.1,
        "model_dir": model_dir,
    })
    resident = True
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
                  "checkpoint_commit": "209dd164ddc8a203674cd15394a6aadb5896f960",
                  "prompt_version": 2, "bits": 8, "pid": os.getpid()})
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
            emit({"ok": True, "shutdown": True})
            break
        if cmd == "infer":
            resident = True
            record("infer.log")
            req = payload.get("request", {})
            questions = req.get("questions", {})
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
                routes[qid] = {"route": "accept", "unresolved": False,
                               "reason": "stub_confident", "confidence": 0.9,
                               "threshold": {"low": 0.35, "high": 0.65, "min_confidence": 0.2}}
            emit({
                "ok": True,
                "model": "hs-decide-1-flash",
                "checkpoint_commit": "209dd164ddc8a203674cd15394a6aadb5896f960",
                "long_side": payload.get("long_side", 512),
                "latency_ms": 6.5,
                "weights_mb": 1148.0,
                "peak_metal_mb": 1320.0,
                "usage": {"input_tokens": 128, "output_tokens": 0, "image_tokens": 64},
                "route": "accept",
                "answers": answers,
                "routes": routes,
            })
            continue
        emit({"ok": False, "code": "BAD_REQUEST", "error": f"unknown command {cmd!r}"})
    return 0


if __name__ == "__main__":
    sys.exit(main())
'''


def write_stub(tmp: Path) -> Path:
    path = tmp / "stub_decide_worker.py"
    path.write_text(STUB_WORKER, encoding="utf-8")
    return path


def stub_env(tmp: Path, state: Path, **extra: str) -> dict:
    env = dict(os.environ)
    env["BLAZINGTABLE_DECIDE_MODEL_DIR"] = str(tmp / "fake_bundle")
    env["BLAZINGTABLE_DECIDE_PYTHON"] = sys.executable
    env["BLAZINGTABLE_DECIDE_WORKER"] = str(write_stub(tmp))
    env["STUB_STATE_DIR"] = str(state)
    env["STUB_COLD_MS"] = "350"
    env.update(extra)
    return env


def lines_of(path: Path) -> list[str]:
    try:
        return [ln for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    except OSError:
        return []


def make_shoot(root: Path) -> Path:
    shoot = root / "shoot"
    shoot.mkdir(parents=True, exist_ok=True)
    w, h = 160, 120
    for idx, base in enumerate((45, 205)):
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

    def call(self, method: str, params: dict | None = None, timeout: float = 60.0) -> dict:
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
            return {"_error": "no response", "stderr": self.proc.stderr.read()[-400:]}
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


def result_of(resp: dict) -> dict:
    return resp.get("result") if isinstance(resp.get("result"), dict) else {}


def error_of(resp: dict) -> dict:
    return resp.get("error") if isinstance(resp.get("error"), dict) else {}


def test_session_host_warm_lifecycle(tmp: Path) -> None:
    session = f"p22warm-{os.getpid()}"
    spath, lpath = sock_path(session), lock_path(session)
    state = tmp / "host_state"
    state.mkdir(parents=True, exist_ok=True)
    log = tmp / "host.log"
    env = stub_env(tmp, state)
    proc = subprocess.Popen(
        [str(CLI), "render", "--serve-session", session],
        stdout=subprocess.DEVNULL, stderr=log.open("wb"), env=env, text=False)
    helper_pid = 0
    try:
        up = wait_for_socket(spath, proc)
        check("session_listener_up", up, log.read_text()[-200:] if log.exists() else "")
        if not up:
            return

        st0 = rpc_line(spath, {"cmd": "decisional_status"})
        check("session_decisional_status_initial",
              st0.get("ok") is True and st0.get("running") is False
              and st0.get("resident") is False and st0.get("paused_for_scrub") is False
              and st0.get("model_id") == "hs-decide-1-flash"
              and "cold_start_ms" in st0 and st0.get("warm_infer_count") == 0,
              json.dumps(st0)[:260])

        w1 = rpc_line(spath, {"cmd": "decisional_warm"})
        starts1 = lines_of(state / "starts.log")
        pid_text = (state / "current_pid").read_text().strip() if (state / "current_pid").exists() else ""
        helper_pid = int(pid_text) if pid_text else 0
        check("session_decisional_warm_starts_resident",
              w1.get("ok") is True and w1.get("running") is True and w1.get("resident") is True
              and w1.get("paused_for_scrub") is False
              and w1.get("model_id") == "hs-decide-1-flash"
              and float(w1.get("cold_start_ms", 0.0)) >= 250.0
              and w1.get("warm_infer_count") == 0 and len(starts1) == 1 and helper_pid > 0,
              json.dumps(w1)[:260] + f" starts={starts1} pid={helper_pid}")
        check("session_decisional_helper_alive", pid_alive(helper_pid), f"pid={helper_pid}")

        w2 = rpc_line(spath, {"cmd": "decisional_warm"})
        starts2 = lines_of(state / "starts.log")
        check("session_second_warm_skips_cold_start",
              w2.get("ok") is True and w2.get("resident") is True
              and int(round(float(w2.get("cold_start_ms", 0.0)))) == int(round(float(w1.get("cold_start_ms", 0.0))))
              and len(starts2) == 1,
              json.dumps(w2)[:200] + f" starts={starts2}")

        sc1 = rpc_line(spath, {"cmd": "decisional_scrub", "active": True})
        check("session_scrub_pause_toggles_on",
              sc1.get("ok") is True and sc1.get("paused_for_scrub") is True, json.dumps(sc1)[:180])
        sc_bad = rpc_line(spath, {"cmd": "decisional_scrub", "active": "yes"})
        check("session_scrub_rejects_non_bool",
              sc_bad.get("ok") is False and sc_bad.get("code") == "BAD_REQUEST", json.dumps(sc_bad)[:180])
        sc0 = rpc_line(spath, {"cmd": "decisional_scrub", "active": False})
        check("session_scrub_pause_toggles_off",
              sc0.get("ok") is True and sc0.get("paused_for_scrub") is False, json.dumps(sc0)[:180])

        ev = rpc_line(spath, {"cmd": "decisional_evict"})
        check("session_decisional_evict_releases_residency",
              ev.get("ok") is True and ev.get("running") is True and ev.get("resident") is False
              and len(lines_of(state / "evict.log")) == 1 and pid_alive(helper_pid),
              json.dumps(ev)[:220] + f" helper_alive={pid_alive(helper_pid)}")

        w3 = rpc_line(spath, {"cmd": "decisional_warm"})
        check("session_warm_after_evict_restores_residency",
              w3.get("ok") is True and w3.get("resident") is True
              and len(lines_of(state / "starts.log")) == 2,
              json.dumps(w3)[:200] + f" starts={lines_of(state / 'starts.log')}")
        new_pid_text = (state / "current_pid").read_text().strip()
        helper_pid = int(new_pid_text)

        sd = rpc_line(spath, {"cmd": "shutdown"})
        code = proc.wait(timeout=30)
        check("session_remote_shutdown_ok",
              sd.get("ok") is True and code == 0 and not spath.exists(),
              f"resp={json.dumps(sd)[:120]} exit={code} sock_exists={spath.exists()}")
        check("session_shutdown_reaps_helper_no_orphan", wait_pid_dead(helper_pid),
              f"pid={helper_pid}")
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=10)
        for p in (spath, lpath):
            if p.exists():
                p.unlink()


def test_studio_kernel_warm_cull_and_scrub(tmp: Path) -> None:
    state = tmp / "kernel_state"
    state.mkdir(parents=True, exist_ok=True)
    shoot = make_shoot(tmp)
    env = stub_env(tmp, state)
    sess = AgentSession(tmp / "kernel_store", env)
    try:
        st0 = result_of(sess.call("decisional.status"))
        check("kernel_decisional_status_initial",
              st0.get("model_id") == "hs-decide-1-flash" and st0.get("running") is False
              and st0.get("resident") is False and st0.get("paused_for_scrub") is False
              and st0.get("warm_infer_count") == 0,
              json.dumps(st0)[:220])

        warm = result_of(sess.call("decisional.warm"))
        starts = lines_of(state / "starts.log")
        check("kernel_decisional_warm_cold_start_measured",
              warm.get("running") is True and warm.get("resident") is True
              and float(warm.get("cold_start_ms", 0.0)) >= 250.0
              and warm.get("warm_infer_count") == 0 and len(starts) == 1,
              json.dumps(warm)[:240] + f" starts={starts}")
        helper_pid = int((state / "current_pid").read_text().strip())

        cull1 = result_of(sess.call("shoot.cull", {"path": str(shoot), "decisional": True}))
        items1 = cull1.get("items", [])
        check("kernel_cull_decisional_report",
              cull1.get("ok") is True and cull1.get("read_only") is True
              and cull1.get("policy") == "p21-decisional-cull"
              and cull1.get("decision_mode") == "hybrid_decisional"
              and len(items1) == 2
              and all(it.get("decision_mode") == "hybrid_decisional"
                      and "keeper_score_1to10" in it and "blur_noul" in it for it in items1),
              json.dumps(cull1)[:300])
        st1 = result_of(sess.call("decisional.status"))
        check("kernel_cull_increments_warm_infer_count",
              st1.get("warm_infer_count") == 2 and len(lines_of(state / "infer.log")) == 2
              and len(lines_of(state / "starts.log")) == 1,
              json.dumps(st1)[:200] + f" infer={len(lines_of(state / 'infer.log'))}")

        cull2 = result_of(sess.call("shoot.cull", {"path": str(shoot), "decisional": True}))
        pipe2 = cull2.get("pipeline", {})
        st2 = result_of(sess.call("decisional.status"))
        check("kernel_second_cull_skips_cold_start",
              cull2.get("ok") is True and pipe2.get("model_start_ms") == 0.0
              and st2.get("warm_infer_count") == 4
              and len(lines_of(state / "starts.log")) == 1,
              f"model_start_ms={pipe2.get('model_start_ms')} "
              f"warm_infer_count={st2.get('warm_infer_count')} starts={lines_of(state / 'starts.log')}")

        scrub_on = result_of(sess.call("decisional.scrub", {"active": True}))
        check("kernel_scrub_pause_on", scrub_on.get("paused_for_scrub") is True,
              json.dumps(scrub_on)[:180])
        t0 = time.time()
        paused = sess.call("shoot.cull", {"path": str(shoot), "decisional": True})
        elapsed = time.time() - t0
        perr = error_of(paused)
        check("kernel_scrub_gates_inference",
              paused.get("result") is None and perr.get("data", {}).get("type") == "RENDER_FAILED"
              and "DECISION_PAUSED" in str(perr.get("message", "")) and elapsed >= 1.5,
              f"elapsed={elapsed:.2f}s err={json.dumps(perr)[:220]}")
        scrub_off = result_of(sess.call("decisional.scrub", {"active": False}))
        check("kernel_scrub_pause_off", scrub_off.get("paused_for_scrub") is False,
              json.dumps(scrub_off)[:180])
        cull3 = result_of(sess.call("shoot.cull", {"path": str(shoot), "decisional": True}))
        st3 = result_of(sess.call("decisional.status"))
        check("kernel_inference_resumes_after_scrub",
              cull3.get("ok") is True and cull3.get("pipeline", {}).get("model_start_ms") == 0.0
              and st3.get("warm_infer_count") == 6,
              f"model_start_ms={cull3.get('pipeline', {}).get('model_start_ms')} "
              f"warm={st3.get('warm_infer_count')}")

        legacy = result_of(sess.call("shoot.cull", {"path": str(shoot)}))
        litems = legacy.get("items", [])
        check("shoot_cull_legacy_default_shape_preserved",
              legacy.get("ok") is True and legacy.get("read_only") is True
              and "policy" not in legacy and "decision_mode" not in legacy
              and len(litems) == 2
              and all("path" in it and "cull_score" in it and "pick_flag" in it
                      and "focus_sharpness" in it and "eyes_open" in it
                      and "decision_mode" not in it and "keeper_score_1to10" not in it
                      for it in litems)
              and isinstance(legacy.get("summary"), dict),
              json.dumps(legacy)[:260])

        ev = result_of(sess.call("decisional.evict"))
        check("kernel_evict_releases_residency",
              ev.get("running") is True and ev.get("resident") is False
              and len(lines_of(state / "evict.log")) == 1 and pid_alive(helper_pid),
              json.dumps(ev)[:220] + f" helper_alive={pid_alive(helper_pid)}")

        bad = sess.call("shoot.cull", {"path": str(shoot), "decisional": "yes"})
        check("shoot_cull_rejects_non_bool_decisional",
              bad.get("result") is None
              and error_of(bad).get("data", {}).get("type") == "INVALID_PARAM",
              json.dumps(error_of(bad))[:200])
        bad2 = sess.call("decisional.scrub", {"active": "on"})
        check("kernel_scrub_rejects_non_bool_active",
              bad2.get("result") is None
              and error_of(bad2).get("data", {}).get("type") == "INVALID_PARAM",
              json.dumps(error_of(bad2))[:200])
    finally:
        sess.close()
        for pid_text in lines_of(state / "starts.log"):
            try:
                pid = int(pid_text)
            except ValueError:
                continue
            wait_pid_dead(pid, timeout=5.0)
        check("kernel_exited_helper_no_orphan",
              all(not pid_alive(int(p)) for p in lines_of(state / "starts.log") if p.strip().isdigit()),
              str(lines_of(state / "starts.log")))


def base_env_without_models(tmp: Path) -> dict:
    env = dict(os.environ)
    for key in ("BLAZINGTABLE_DECIDE_MODEL_DIR", "BLAZINGTABLE_DECIDE_PYTHON",
                "BLAZINGTABLE_DECIDE_WORKER", "STUB_STATE_DIR"):
        env.pop(key, None)
    empty = tmp / "empty_models"
    empty.mkdir(parents=True, exist_ok=True)
    env["BLAZINGTABLE_MODELS"] = str(empty)
    return env


def rpc_once(env: dict, store: Path, method: str, params: dict | None = None) -> dict:
    req = json.dumps({"jsonrpc": "2.0", "id": 1, "method": method, "params": params or {}})
    r = subprocess.run([str(CLI), "agent", "--rpc", req, "--store", str(store)],
                       capture_output=True, text=True, timeout=180, env=env)
    out = r.stdout.strip().splitlines()
    for line in reversed(out):
        try:
            return json.loads(line)
        except ValueError:
            continue
    return {"_raw": (r.stdout + r.stderr)[-400:]}


def test_missing_model_fail_loud(tmp: Path) -> None:
    shoot = make_shoot(tmp)
    env = base_env_without_models(tmp)
    store = tmp / "fail_store"

    warm = rpc_once(env, store, "decisional.warm")
    werr = error_of(warm)
    check("missing_model_warm_fails_loud",
          warm.get("result") is None
          and werr.get("data", {}).get("type") == "MODEL_NOT_INSTALLED"
          and "[MODEL_NOT_INSTALLED]" in str(werr.get("message", "")),
          json.dumps(werr)[:260])

    cull_fail = rpc_once(env, store, "shoot.cull", {"path": str(shoot), "decisional": True})
    cerr = error_of(cull_fail)
    check("missing_model_cull_fails_loud_no_fallback",
          cull_fail.get("result") is None
          and cerr.get("data", {}).get("type") == "MODEL_NOT_INSTALLED"
          and "[MODEL_NOT_INSTALLED]" in str(cerr.get("message", "")),
          json.dumps(cerr)[:260])

    legacy = rpc_once(env, store, "shoot.cull", {"path": str(shoot)})
    lres = result_of(legacy)
    check("missing_model_telemetry_only_cull_still_works",
          legacy.get("error") is None and lres.get("ok") is True
          and lres.get("read_only") is True and len(lres.get("items", [])) == 2
          and "policy" not in lres,
          json.dumps(lres)[:220])

    session = f"p22miss-{os.getpid()}"
    spath, lpath = sock_path(session), lock_path(session)
    proc = subprocess.Popen(
        [str(CLI), "render", "--serve-session", session],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=env, text=False)
    try:
        up = wait_for_socket(spath, proc)
        check("missing_model_session_up", up)
        if up:
            resp = rpc_line(spath, {"cmd": "decisional_warm"})
            check("session_missing_model_warm_fails_loud",
                  resp.get("ok") is False and resp.get("code") == "MODEL_NOT_INSTALLED"
                  and "[MODEL_NOT_INSTALLED]" in str(resp.get("error", ""))
                  and resp.get("running") is False and resp.get("resident") is False,
                  json.dumps(resp)[:260])
            ping = rpc_line(spath, {"cmd": "ping"})
            check("session_survives_missing_model_warm", ping.get("ok") is True,
                  json.dumps(ping)[:140])
            rpc_line(spath, {"cmd": "shutdown"})
            proc.wait(timeout=30)
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=10)
        for p in (spath, lpath):
            if p.exists():
                p.unlink()

    runtime_env = dict(env)
    runtime_env["BLAZINGTABLE_DECIDE_MODEL_DIR"] = str(tmp / "fake_bundle")
    runtime_env["BLAZINGTABLE_DECIDE_PYTHON"] = sys.executable
    runtime_env["BLAZINGTABLE_DECIDE_WORKER"] = str(write_stub(tmp))
    runtime_env["STUB_FAIL_RUNTIME"] = "1"
    runtime_env["STUB_STATE_DIR"] = str(tmp / "runtime_state")
    (tmp / "runtime_state").mkdir(parents=True, exist_ok=True)
    rt = rpc_once(runtime_env, store, "decisional.warm")
    rterr = error_of(rt)
    rt_starts = lines_of(tmp / "runtime_state" / "starts.log")
    check("missing_runtime_helper_fails_loud",
          rt.get("result") is None
          and rterr.get("data", {}).get("type") == "MODEL_NOT_INSTALLED"
          and "[MODEL_NOT_INSTALLED]" in str(rterr.get("message", ""))
          and "MLX runtime unavailable" in str(rterr.get("message", ""))
          and len(rt_starts) == 1,
          json.dumps(rterr)[:300] + f" starts={rt_starts}")
    rt_cull = rpc_once(runtime_env, store, "shoot.cull",
                       {"path": str(shoot), "decisional": True})
    rterr2 = error_of(rt_cull)
    check("missing_runtime_cull_fails_loud",
          rt_cull.get("result") is None
          and rterr2.get("data", {}).get("type") == "MODEL_NOT_INSTALLED"
          and "[MODEL_NOT_INSTALLED]" in str(rterr2.get("message", "")),
          json.dumps(rterr2)[:260])


def test_static_surface_contract() -> None:
    capi_h = (ROOT / "src" / "studio" / "studio_capi.h").read_text(encoding="utf-8")
    capi_mm = (ROOT / "src" / "studio" / "studio_capi.mm").read_text(encoding="utf-8")
    handlers = (ROOT / "src" / "studio" / "studio_handlers_media.mm").read_text(encoding="utf-8")
    core = (ROOT / "src" / "studio" / "studio_handlers_core.mm").read_text(encoding="utf-8")
    host = (ROOT / "src" / "studio" / "session_host.mm").read_text(encoding="utf-8")
    engine_h = (ROOT / "src" / "silicon" / "decisional_engine.h").read_text(encoding="utf-8")
    engine_mm = (ROOT / "src" / "silicon" / "decisional_engine.mm").read_text(encoding="utf-8")
    check("capi_exports_decisional_surface",
          "bt_studio_decisional_status" in capi_h
          and "bt_studio_decisional_warm" in capi_h
          and "bt_studio_decisional_evict" in capi_h
          and "bt_studio_decisional_set_scrubbing" in capi_h
          and all(f in capi_h for f in ("running", "resident", "paused_for_scrub",
                                        "model_id", "cold_start_ms", "warm_infer_count"))
          and "bt::DecisionalEngine::shared().status()" in capi_mm)
    check("catalog_lists_decisional_methods",
          all(m in handlers for m in ('"decisional.status"', '"decisional.warm"',
                                      '"decisional.evict"', '"decisional.scrub"'))
          and '"decisional", "fast", "strictness", "cull_to_target"' in handlers
          and 'c.canon != "decisional.status"' in handlers)
    check("handlers_wire_decisional_controls",
          all(s in core for s in ('canon == "decisional.status"', 'canon == "decisional.warm"',
                                  'canon == "decisional.evict"', 'canon == "decisional.scrub"',
                                  'canon == "shoot.cull"', 'bt::DecisionalEngine::shared()'))
          and 'RpcError::ModelNotInstalled' in core)
    check("session_host_owns_warm_lifecycle",
          'warm_decisional' in host and 'evict_decisional' in host
          and 'decisional_warm' in host and 'decisional_evict' in host
          and 'decisional_scrub' in host and 'DecisionalEngine::shared().stop()' in host)
    check("engine_tracks_residency_fields",
          all(f in engine_h for f in ("cold_start_ms", "warm_infer_count", "paused_for_scrub",
                                      "status_light_json", "config_from_env"))
          and all(f in engine_mm for f in ("cold_start_ms_", "warm_infer_count_",
                                           "paused_for_scrub", "cold_start_ms", "warm_infer_count"))
          and "F_SETNOSIGPIPE" in engine_mm and "-ffast-math" not in engine_mm)
    banned = ("Depth Anything V2", "CLIP", "LFM3-1.7B")
    touched = (ROOT / "src" / "studio" / "session_host.h",
               ROOT / "src" / "studio" / "session_host.mm",
               ROOT / "src" / "studio" / "studio_handlers_core.mm",
               ROOT / "src" / "studio" / "studio_handlers_media.mm",
               ROOT / "src" / "studio" / "studio_capi.h",
               ROOT / "src" / "studio" / "studio_capi.mm",
               ROOT / "src" / "silicon" / "decisional_engine.h",
               ROOT / "src" / "silicon" / "decisional_engine.mm")
    found = []
    for path in touched:
        text = path.read_text(encoding="utf-8")
        found.extend(f"{path.name}:{needle}" for needle in banned if needle in text)
    check("touched_files_no_banned_models", not found, ", ".join(found))


def main() -> int:
    if not CLI.is_file():
        print(f"[FAIL] missing built binary: {CLI}")
        return 1
    with tempfile.TemporaryDirectory(prefix="bt_p22_warm_") as tmp_raw:
        tmp = Path(tmp_raw)
        test_static_surface_contract()
        test_session_host_warm_lifecycle(tmp)
        test_studio_kernel_warm_cull_and_scrub(tmp)
        test_missing_model_fail_loud(tmp)
    print(f"P22_WARM_RESIDENCY pass={PASS} fail={FAIL}")
    return 0 if FAIL == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
