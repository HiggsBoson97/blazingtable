#!/usr/bin/env python3
"""P20 Wave 2 — SessionHost lifecycle, socket ownership and strict render CLI.

Drives the shipped binary and asserts observable contracts (CI-safe, no CoreML
weights, synthetic DNG fixture only):
  * the warm session serves ping / get_state / apply_patch (--live-push) /
    render (--session) and shuts down cleanly through --daemon-stop;
  * a remote shutdown leaves no leftover .sock and exits 0;
  * SIGTERM / SIGINT shut the listener down from the main thread (no terminate,
    no hang, socket removed);
  * a second --serve-session for the same name fails loudly and never steals or
    unlinks the first live listener's socket;
  * malformed, unknown, truncated and oversized NDJSON frames get a structured
    error and leave the server serving;
  * a stale socket file is reaped under the per-session lock, while a live one
    is refused;
  * render numeric flags reject nan/inf/trailing-garbage/out-of-range values with
    exit 2 and create no output;
  * warm-session render geometry.out_width/out_height match the encoded image
    pixel dimensions on CLI and raw-socket renders.
"""
from __future__ import annotations

import json
import os
import select
import signal
import socket
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "bench"))
import btio  # noqa: E402

PASS, FAIL = 0, 0


def check(name: str, ok: bool, detail: str = "") -> None:
    global PASS, FAIL
    if ok:
        PASS += 1
        print(f"[PASS] {name}" + (f": {detail}" if detail else ""), flush=True)
    else:
        FAIL += 1
        print(f"[FAIL] {name}" + (f": {detail}" if detail else ""), flush=True)


def png_dims(path: Path) -> tuple[int, int]:
    try:
        head = path.read_bytes()[:24]
    except OSError:
        return 0, 0
    if len(head) < 24 or head[:8] != b"\x89PNG\r\n\x1a\n":
        return 0, 0
    w, h = struct.unpack(">II", head[16:24])
    return w, h


def jpeg_dims(path: Path) -> tuple[int, int]:
    r = subprocess.run(
        ["sips", "-g", "pixelWidth", "-g", "pixelHeight", str(path)],
        capture_output=True, text=True)
    w = h = 0
    for line in r.stdout.splitlines():
        if "pixelWidth:" in line:
            w = int(line.split(":", 1)[1].strip())
        elif "pixelHeight:" in line:
            h = int(line.split(":", 1)[1].strip())
    return w, h


def geometry_matches(wj: dict, w: int, h: int) -> bool:
    g = wj.get("geometry", {})
    gw, gh = g.get("out_width"), g.get("out_height")
    return (isinstance(gw, int) and isinstance(gh, int)
            and gw > 0 and gh > 0 and gw == w and gh == h)


def sanitize(name: str) -> str:
    out = "".join(c for c in name if c.isalnum() or c in "_-")
    return (out or "default")[:32]


def sock_path(session: str) -> Path:
    return Path(f"/tmp/blazingtable_{os.getuid()}_{sanitize(session)}.sock")


def lock_path(session: str) -> Path:
    return Path(str(sock_path(session)) + ".lock")


def wait_for_socket(path: Path, proc: subprocess.Popen, timeout: float = 40.0) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        if path.exists():
            return True
        if proc.poll() is not None:
            return False
        time.sleep(0.05)
    return False


def spawn_listener(session: str, log: Path) -> subprocess.Popen:
    return subprocess.Popen(
        [str(btio.CLI), "render", "--serve-session", session],
        stdout=subprocess.DEVNULL, stderr=log.open("wb"), text=False)


def wait_ping(path: Path, proc: subprocess.Popen, timeout: float = 40.0) -> dict:
    deadline = time.time() + timeout
    while time.time() < deadline:
        if proc.poll() is not None:
            return {}
        if path.exists():
            try:
                pong = rpc_line(path, {"cmd": "ping"}, timeout=5.0)
                if pong.get("ok") is True:
                    return pong
            except OSError:
                pass
        time.sleep(0.1)
    return {}


def stop_listener(proc: subprocess.Popen, timeout: float = 30.0) -> int | None:
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=timeout)
    return proc.returncode


def rpc_line(path: Path, obj, timeout: float = 20.0) -> dict:
    return rpc_raw(path, (json.dumps(obj) + "\n").encode(), timeout=timeout)


def rpc_raw(path: Path, payload: bytes, timeout: float = 20.0, half_close: bool = False) -> dict:
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
        s.settimeout(timeout)
        s.connect(str(path))
        try:
            s.sendall(payload)
        except OSError:
            pass
        if half_close:
            try:
                s.shutdown(socket.SHUT_WR)
            except OSError:
                pass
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


def oversize_probe(path: Path, limit: int = 16 * 1024 * 1024, timeout: float = 30.0) -> tuple[int, str]:
    s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    s.settimeout(timeout)
    s.connect(str(path))
    block = b"a" * 65536
    sent = 0
    resp = b""
    try:
        while sent < limit + (4 * 1024 * 1024):
            sent += len(block)
            try:
                s.sendall(block)
            except OSError:
                break
            ready, _, _ = select.select([s], [], [], 0.0)
            if ready:
                try:
                    resp = s.recv(65536)
                except OSError:
                    resp = b""
                break
        if not resp:
            try:
                resp = s.recv(65536)
            except (socket.timeout, OSError):
                resp = b""
    finally:
        s.close()
    return sent, resp.decode("utf-8", "replace").strip()


def write_spec(path: Path, exposure: float) -> Path:
    path.write_text(json.dumps({"ops": [
        {"op": "exposure", "instance": 0, "params": {"exposure": exposure}},
        {"op": "agx", "params": {"curve_contrast_around_pivot": 2.6}},
    ]}))
    return path


def test_warm_session_round_trip(tmp: Path, dng: Path) -> None:
    session = f"p20w2-rt-{os.getpid()}"
    spath, lpath = sock_path(session), lock_path(session)
    log = tmp / "rt.log"
    spec = write_spec(tmp / "rt_spec.json", 0.4)
    proc = spawn_listener(session, log)
    try:
        ok = wait_for_socket(spath, proc)
        check("session_listener_binds_socket", ok, f"{spath} {log.read_text()[-200:]}")
        if not ok:
            return
        check("session_lockfile_held", lpath.exists(), str(lpath))

        pong = rpc_line(spath, {"cmd": "ping"})
        check("session_ping", pong.get("ok") is True and pong.get("pid") == proc.pid
              and isinstance(pong.get("version"), str) and pong.get("raw_loaded") is False
              and "raw_path" in pong, json.dumps(pong)[:160])

        st0 = rpc_line(spath, {"cmd": "get_state"})
        check("session_get_state", st0.get("ok") is True and isinstance(st0.get("state"), dict)
              and "raw_path" in st0, json.dumps(st0)[:120])

        rc, out, err, _ = btio.run(
            [btio.CLI, "--live-push", "--session", session, "--edit-json", str(spec)], timeout=60)
        lp = json.loads(out) if out.strip().startswith("{") else {}
        check("session_live_push", rc == 0 and lp.get("live_pushed") is True,
              f"rc={rc} out={out[:120]} err={err[-160:]}")

        st1 = rpc_line(spath, {"cmd": "get_state"})
        check("session_live_push_updates_state",
              st1.get("ok") is True and json.dumps(st0.get("state")) != json.dumps(st1.get("state")),
              f"before={len(json.dumps(st0.get('state')))} after={len(json.dumps(st1.get('state')))}")

        warm = tmp / "warm.png"
        rc, out, err, _ = btio.run(
            [btio.CLI, "render", str(dng), str(warm), "--session", session,
             "--edit-json", str(spec), "--width", "128", "--overwrite", "--log-json"], timeout=180)
        wj = json.loads(out) if out.strip().startswith("{") else {}
        check("session_render", rc == 0 and warm.is_file() and wj.get("ok") is True
              and wj.get("session_warm") is True and "raw_cache_hit" in wj,
              f"rc={rc} {out[:160]} {err[-160:]}")
        check("session_render_zero_nan", wj.get("audit", {}).get("nan_count") == 0
              and wj.get("audit", {}).get("inf_count") == 0, json.dumps(wj.get("audit")))
        ww, wh = png_dims(warm)
        check("session_render_geometry_matches_png",
              ww > 0 and wh > 0 and geometry_matches(wj, ww, wh),
              f"geometry={json.dumps(wj.get('geometry'))} png={ww}x{wh}")

        cold = tmp / "cold.png"
        rc_c, _, err_c, _ = btio.run(
            [btio.CLI, "render", str(dng), str(cold), "--edit-json", str(spec),
             "--width", "128", "--overwrite", "--log-json"], timeout=180)
        check("session_warm_cold_parity", rc_c == 0 and warm.is_file() and cold.is_file()
              and warm.read_bytes() == cold.read_bytes(), err_c[-160:])

        warm2 = tmp / "warm2.jpg"
        rc2, out2, err2, _ = btio.run(
            [btio.CLI, "render", str(dng), str(warm2), "--session", session,
             "--edit-json", str(spec), "--width", "128", "--overwrite", "--log-json"], timeout=180)
        wj2 = json.loads(out2) if out2.strip().startswith("{") else {}
        check("session_reuses_loaded_raw", rc2 == 0 and wj2.get("raw_cache_hit") is True,
              f"rc={rc2} {out2[:140]} {err2[-120:]}")
        jw, jh = jpeg_dims(warm2)
        check("session_reuse_geometry_matches_jpeg",
              jw > 0 and jh > 0 and geometry_matches(wj2, jw, jh),
              f"geometry={json.dumps(wj2.get('geometry'))} jpeg={jw}x{jh}")

        rc_s, out_s, err_s, _ = btio.run(
            [btio.CLI, "render", "--daemon-stop", "--session", session, "--log-json"], timeout=60)
        check("session_daemon_stop", rc_s == 0 and "shutdown" in out_s,
              f"rc={rc_s} out={out_s[:120]} err={err_s[-120:]}")
        code = proc.wait(timeout=30)
        check("session_remote_shutdown_exits_zero", code == 0, f"exit={code}")
        check("session_remote_shutdown_unlinks_socket", not spath.exists(), str(spath))
    finally:
        stop_listener(proc)
        for p in (spath, lpath):
            if p.exists():
                p.unlink()


def test_remote_shutdown_raw_socket(tmp: Path) -> None:
    session = f"p20w2-sd-{os.getpid()}"
    spath = sock_path(session)
    proc = spawn_listener(session, tmp / "sd.log")
    try:
        if not wait_for_socket(spath, proc):
            check("raw_shutdown_listener_up", False, "socket never bound")
            return
        resp = rpc_line(spath, {"cmd": "shutdown"})
        code = proc.wait(timeout=30)
        check("raw_remote_shutdown_clean",
              resp.get("ok") is True and resp.get("shutdown") is True and code == 0
              and not spath.exists(),
              f"resp={json.dumps(resp)[:100]} exit={code} sock={spath.exists()}")
    finally:
        stop_listener(proc)
        if spath.exists():
            spath.unlink()


def test_signal_shutdown(tmp: Path, sig: int, label: str) -> None:
    session = f"p20w2-{label}-{os.getpid()}"
    spath = sock_path(session)
    proc = spawn_listener(session, tmp / f"{label}.log")
    try:
        if not wait_for_socket(spath, proc):
            check(f"signal_{label}_listener_up", False, "socket never bound")
            return
        proc.send_signal(sig)
        try:
            code = proc.wait(timeout=25)
        except subprocess.TimeoutExpired:
            code = None
        check(f"signal_{label}_clean_exit",
              code == 0 and not spath.exists(),
              f"exit={code} sock={spath.exists()}")
    finally:
        stop_listener(proc)
        if spath.exists():
            spath.unlink()


def test_concurrent_listener_rejected(tmp: Path) -> None:
    session = f"p20w2-dup-{os.getpid()}"
    spath = sock_path(session)
    proc = spawn_listener(session, tmp / "dup_first.log")
    try:
        if not wait_for_socket(spath, proc):
            check("concurrent_first_listener_up", False, "socket never bound")
            return
        rc, out, err, _ = btio.run(
            [btio.CLI, "render", "--serve-session", session], timeout=90)
        joined = out + err
        check("concurrent_second_listener_fails_loudly",
              rc != 0 and ("already served" in joined or "SESSION_BIND_FAILED" in joined)
              and str(spath) in joined,
              f"rc={rc} msg={joined.strip()[-220:]}")
        check("concurrent_first_listener_still_serves",
              proc.poll() is None and spath.exists()
              and rpc_line(spath, {"cmd": "ping"}).get("ok") is True,
              f"alive={proc.poll() is None} sock={spath.exists()}")
        rc_s, out_s, _, _ = btio.run(
            [btio.CLI, "render", "--daemon-stop", "--session", session, "--log-json"], timeout=60)
        code = proc.wait(timeout=30)
        check("concurrent_first_listener_stops_cleanly",
              rc_s == 0 and "shutdown" in out_s and code == 0 and not spath.exists(),
              f"rc={rc_s} exit={code} sock={spath.exists()}")
    finally:
        stop_listener(proc)
        if spath.exists():
            spath.unlink()


def test_stale_socket_reaped(tmp: Path) -> None:
    session = f"p20w2-stale-{os.getpid()}"
    spath = sock_path(session)
    spath.write_bytes(b"stale")
    proc = spawn_listener(session, tmp / "stale.log")
    try:
        pong = wait_ping(spath, proc)
        check("stale_socket_reaped_under_lock",
              pong.get("ok") is True and pong.get("pid") == proc.pid,
              f"ping={json.dumps(pong)[:100]}")
        rc_s, out_s, _, _ = btio.run(
            [btio.CLI, "render", "--daemon-stop", "--session", session, "--log-json"], timeout=60)
        code = proc.wait(timeout=30)
        check("stale_listener_stops_cleanly",
              rc_s == 0 and "shutdown" in out_s and code == 0 and not spath.exists(),
              f"rc={rc_s} exit={code} sock={spath.exists()}")
    finally:
        stop_listener(proc)
        if spath.exists():
            spath.unlink()


def test_malformed_frames(tmp: Path) -> None:
    session = f"p20w2-bad-{os.getpid()}"
    spath = sock_path(session)
    proc = spawn_listener(session, tmp / "bad.log")
    try:
        if not wait_for_socket(spath, proc):
            check("malformed_listener_up", False, "socket never bound")
            return
        bad_json = rpc_raw(spath, b"not json at all\n")
        check("malformed_json_is_structured_error",
              bad_json.get("ok") is False and bad_json.get("code") == "BAD_JSON",
              json.dumps(bad_json)[:140])

        arr = rpc_raw(spath, b"[1,2,3]\n")
        check("non_object_json_is_structured_error",
              arr.get("ok") is False and arr.get("code") == "BAD_JSON",
              json.dumps(arr)[:140])

        unknown = rpc_line(spath, {"cmd": "definitely_not_a_cmd"})
        check("unknown_cmd_is_structured_error",
              unknown.get("ok") is False and unknown.get("code") == "UNKNOWN_CMD",
              json.dumps(unknown)[:140])

        truncated = rpc_raw(spath, b'{"cmd":"pi', half_close=True)
        check("truncated_line_is_structured_error",
              truncated.get("ok") is False and truncated.get("code") == "BAD_JSON",
              json.dumps(truncated)[:140])

        sent, text = oversize_probe(spath)
        parsed = {}
        try:
            parsed = json.loads(text) if text else {}
        except ValueError:
            parsed = {}
        check("oversized_line_rejected",
              (parsed.get("ok") is False and parsed.get("code") == "BAD_FRAME")
              or (not text and sent >= 16 * 1024 * 1024),
              f"sent={sent} resp={text[:120]!r}")

        pong = rpc_line(spath, {"cmd": "ping"})
        check("server_survives_malformed_frames",
              proc.poll() is None and pong.get("ok") is True,
              f"alive={proc.poll() is None} ping={json.dumps(pong)[:100]}")

        rc_s, out_s, _, _ = btio.run(
            [btio.CLI, "render", "--daemon-stop", "--session", session, "--log-json"], timeout=60)
        code = proc.wait(timeout=30)
        check("malformed_listener_stops_cleanly",
              rc_s == 0 and "shutdown" in out_s and code == 0 and not spath.exists(),
              f"rc={rc_s} exit={code} sock={spath.exists()}")
    finally:
        stop_listener(proc)
        if spath.exists():
            spath.unlink()


BAD_RENDER_FLAGS = [
    ["--width", "nan"], ["--width", "inf"], ["--width", "-3"], ["--width", "10abc"],
    ["--width", "1e9abc"], ["--height", "nan"], ["--height", "-1"], ["--height", "12x"],
    ["--vp", "10x"], ["--vp", "x20"], ["--vp", "10x20abc"], ["--vp", "axb"],
    ["--bpp", "12"], ["--bpp", "16abc"], ["--bpp", "nan"],
    ["--quality", "nan"], ["--quality", "inf"], ["--quality", "150"], ["--quality", "abc"],
    ["--quality", "-0.5"], ["--quality", "0"],
    ["--hdr-headroom", "nan"], ["--hdr-headroom", "inf"], ["--hdr-headroom", "9"],
    ["--hdr-headroom", "0.1"], ["--impact", "nan"], ["--impact", "5"],
    ["--ai-detail", "nan"], ["--ai-detail", "2"], ["--ai-detail", "0.5abc"],
    ["--ai-raw-blend", "-1"], ["--ai-raw-blend", "nan"], ["--ai-raw-blend", "inf"],
    ["--ai-upscale-sharpness", "100abc"], ["--ai-upscale-sharpness", "2"],
    ["--ai-upscale", "3"], ["--ai-upscale", "2x"], ["--ai-upscale", "nan"],
    ["--ai-raw-denoise", "nan"], ["--ai-denoise", "inf"],
    ["--ai-cache-mb", "-1"], ["--ai-cache-mb", "abc"], ["--ai-cache-mb", "1.5"],
    ["--ai-idle-sec", "-5"], ["--ai-idle-sec", "10x"],
]
MISSING_VALUE_FLAGS = ["--width", "--height", "--vp", "--bpp", "--quality",
                       "--hdr-headroom", "--impact", "--ai-detail", "--ai-upscale"]


def test_strict_numeric_flags(tmp: Path, dng: Path) -> None:
    out = tmp / "rejected.png"
    leaked = []
    for flags in BAD_RENDER_FLAGS:
        if out.exists():
            out.unlink()
        rc, o, e, _ = btio.run(
            [btio.CLI, "render", str(dng), str(out), "--overwrite", *flags], timeout=120)
        msg = o + e
        if rc != 2 or flags[0] not in msg or out.exists():
            leaked.append(f"{' '.join(flags)}: rc={rc} out_exists={out.exists()} msg={msg.strip()[-90:]!r}")
    check("render_rejects_malformed_numeric_flags", not leaked, "; ".join(leaked[:3]))

    missing = []
    for flag in MISSING_VALUE_FLAGS:
        rc, o, e, _ = btio.run(
            [btio.CLI, "render", str(dng), str(out), "--overwrite", flag], timeout=120)
        msg = o + e
        if rc != 2 or flag not in msg or out.exists():
            missing.append(f"{flag}: rc={rc} msg={msg.strip()[-90:]!r}")
    check("render_rejects_missing_numeric_values", not missing, "; ".join(missing[:3]))

    good = tmp / "accepted.png"
    rc, _, err, _ = btio.run(
        [btio.CLI, "render", str(dng), str(good), "--overwrite", "--width", "64",
         "--height", "48", "--quality", "92", "--bpp", "16", "--hdr-headroom", "2.5",
         "--ai-detail", "0.0", "--ai-upscale-sharpness", "0.0"], timeout=180)
    check("render_accepts_valid_numeric_bounds", rc == 0 and good.is_file(), err[-180:])

    frac = tmp / "fraction.png"
    rc2, _, err2, _ = btio.run(
        [btio.CLI, "render", str(dng), str(frac), "--overwrite", "--quality", "0.92"], timeout=180)
    check("render_accepts_fractional_quality", rc2 == 0 and frac.is_file(), err2[-180:])


def test_warm_render_geometry_sockets(tmp: Path, dng: Path) -> None:
    session = f"p20w2-geo-{os.getpid()}"
    spath = sock_path(session)
    proc = spawn_listener(session, tmp / "geo.log")
    try:
        if not wait_for_socket(spath, proc):
            check("socket_geometry_listener_up", False, "socket never bound")
            return
        spec_text = json.dumps({"ops": [
            {"op": "exposure", "instance": 0, "params": {"exposure": 0.4}},
            {"op": "agx", "params": {"curve_contrast_around_pivot": 2.6}},
        ]})
        for w, h, up in ((320, 240, True), (160, 120, False)):
            out = tmp / f"geo_{w}x{h}.png"
            resp = rpc_line(spath, {
                "cmd": "render", "input": str(dng), "output": str(out),
                "edit_json_text": spec_text, "width": w, "height": h,
                "quality": 95, "pack_16bit": False, "upscale": up,
            }, timeout=120.0)
            pw, ph = png_dims(out)
            check(f"socket_render_geometry_matches_png_{w}x{h}",
                  resp.get("ok") is True and out.is_file() and pw == w and ph == h
                  and geometry_matches(resp, pw, ph),
                  f"geometry={json.dumps(resp.get('geometry'))} png={pw}x{ph} "
                  f"resp={json.dumps(resp)[:120]}")
    finally:
        stop_listener(proc)
        for p in (spath, lock_path(session)):
            if p.exists():
                p.unlink()


def main() -> int:
    assert btio.CLI.exists() and btio.GEN.exists(), "Build blazingtable first"
    with tempfile.TemporaryDirectory(prefix="bt_p20_sh_") as td:
        tmp = Path(td)
        dng = tmp / "session.dng"
        r = btio.run_plain([btio.GEN, dng, "160", "120"])
        check("fixture_generated", r.returncode == 0 and dng.is_file(), r.stderr[-160:])
        test_strict_numeric_flags(tmp, dng)
        test_warm_session_round_trip(tmp, dng)
        test_warm_render_geometry_sockets(tmp, dng)
        test_remote_shutdown_raw_socket(tmp)
        test_signal_shutdown(tmp, signal.SIGTERM, "sigterm")
        test_signal_shutdown(tmp, signal.SIGINT, "sigint")
        test_concurrent_listener_rejected(tmp)
        test_stale_socket_reaped(tmp)
        test_malformed_frames(tmp)
    print(f"P20_SESSION_HOST pass={PASS} fail={FAIL}")
    return 1 if FAIL else 0


if __name__ == "__main__":
    sys.exit(main())
