#!/usr/bin/env python3
"""Blazingtable v0.5.0 Verification Suite (Axis 1: One Brain, Zero Cold Start).
Proves:
  1. Radical subtraction: 0 occurrences of bt_params_c in src/
  2. Warm daemon (--session) latency leap on 24 MP RAW across 20 iterative edits
  3. Bit-identical parity (0 max pixel diff) between stateless cold CLI & warm --session CLI
  4. Live patch push (--live-push) + clean --daemon-stop
  5. Desktop C ABI unified JSON & XMP save round-trip (via blazingtabled/CLI --validate)
"""
import json
import os
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BUILD = ROOT / "build"
CLI = BUILD / "blazingtable-cli"
DAEMON = BUILD / "blazingtabled"
GEN = BUILD / "gen_torture_dng"

failures = []


def check(name: str, ok: bool, detail: str):
    tag = "PASS" if ok else "FAIL"
    print(f"[{tag}] {name}: {detail}")
    if not ok:
        failures.append((name, detail))


def run(cmd, timeout=60):
    t0 = time.perf_counter()
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    ms = (time.perf_counter() - t0) * 1000.0
    return p.returncode, p.stdout, p.stderr, ms


def main():
    assert CLI.exists() and DAEMON.exists() and GEN.exists(), "Build blazingtable first"

    # 1. Radical subtraction: bt_params_c completely deleted from src/
    hits = []
    for p in (ROOT / "src").rglob("*"):
        if p.is_file() and p.suffix in {".h", ".hpp", ".c", ".cpp", ".mm", ".swift"}:
            if "bt_params_c" in p.read_text(errors="ignore"):
                hits.append(str(p.relative_to(ROOT)))
    check("V050_1_bt_params_c_deleted", len(hits) == 0, f"remaining_refs={hits}")

    with tempfile.TemporaryDirectory(prefix="bt_v050_") as td:
        tmp = Path(td)
        dng = tmp / "torture_24mp.dng"
        rc, _, err, _ = run([str(GEN), str(dng), "6000", "4000"])
        assert rc == 0, f"gen_torture_dng failed: {err}"

        session = f"v050test_{os.getpid()}"
        try:
            # 2. Cold baseline (stateless CLI on 24MP RAW -> 1200px viewport JPEG)
            spec0 = tmp / "spec0.json"
            spec0.write_text(json.dumps({
                "ops": [
                    {"op": "exposure", "instance": 0, "params": {"exposure": 0.45}},
                    {"op": "colorbalancergb", "instance": 0, "params": {"contrast": 0.12, "vibrance": 0.15}},
                    {"op": "agx", "params": {"curve_contrast_around_pivot": 2.75}},
                ]
            }))
            cold_out = tmp / "cold.png"
            rc_c, out_c, err_c, cold_ms = run([
                str(CLI), str(dng), str(cold_out),
                "--edit-json", str(spec0), "--width", "1200", "--overwrite", "--log-json"
            ])
            check("V050_2a_cold_baseline", rc_c == 0 and cold_out.exists(),
                  f"rc={rc_c}, cold_wall={cold_ms:.1f}ms")

            # 3. Warm session first call (spawns blazingtabled + decodes 24MP RAW once)
            warm_png = tmp / "warm.png"
            rc_w0, out_w0, err_w0, _ = run([
                str(CLI), str(dng), str(warm_png),
                "--session", session, "--edit-json", str(spec0),
                "--width", "1200", "--overwrite", "--log-json"
            ])
            check("V050_2b_warm_spawn_and_bit_parity",
                  rc_w0 == 0 and warm_png.exists() and cold_out.read_bytes() == warm_png.read_bytes(),
                  f"rc={rc_w0}, bit_identical={cold_out.read_bytes() == warm_png.read_bytes()}")

            # 4. 20 iterative warm edits (no-disk-write GPU+IPC loop AND with JPEG disk export)
            nodisk_wall = []
            nodisk_server = []
            nodisk_gpu = []
            for i in range(20):
                sp = tmp / f"iter_{i}.json"
                sp.write_text(json.dumps({
                    "ops": [
                        {"op": "exposure", "instance": 0, "params": {"exposure": -0.5 + 0.08 * i}},
                        {"op": "colorbalancergb", "instance": 0, "params": {"contrast": 0.1 + 0.01 * i, "vibrance": 0.15}},
                        {"op": "agx", "params": {"curve_contrast_around_pivot": 2.75}},
                    ]
                }))
                rc_i, out_i, err_i, w_ms = run([
                    str(CLI), str(dng), str(tmp / "unused.jpg"),
                    "--session", session, "--no-disk-write",
                    "--edit-json", str(sp), "--width", "1200", "--log-json"
                ])
                assert rc_i == 0, f"iter {i} failed: {out_i} {err_i}"
                j = json.loads(out_i)
                assert j["raw_cache_hit"] is True and j["audit"]["nan_count"] == 0
                nodisk_wall.append(w_ms)
                nodisk_server.append(j["timing_ms"]["total"])
                nodisk_gpu.append(j["timing_ms"]["gpu"])

            med_srv = statistics.median(nodisk_server)
            med_gpu = statistics.median(nodisk_gpu)
            med_cli = statistics.median(nodisk_wall)
            speedup = cold_ms / max(0.01, med_srv)
            check("V050_3_warm_iterative_speedup",
                  med_srv <= 10.0 and speedup >= 25.0,
                  f"cold={cold_ms:.1f}ms | warm_server_med={med_srv:.2f}ms (gpu={med_gpu:.2f}ms, cli_proc_med={med_cli:.2f}ms) | speedup={speedup:.1f}x")

            # Warm with JPEG disk export
            jpg_wall = []
            for i in range(5):
                rc_j, out_j, _, _ = run([
                    str(CLI), str(dng), str(tmp / f"warm_{i}.jpg"),
                    "--session", session, "--edit-json", str(spec0),
                    "--width", "1200", "--overwrite", "--log-json"
                ])
                assert rc_j == 0
                jpg_wall.append(json.loads(out_j)["timing_ms"]["total"])
            check("V050_4_warm_jpeg_export",
                  statistics.median(jpg_wall) <= 25.0,
                  f"warm_server_jpeg_med={statistics.median(jpg_wall):.2f}ms (vs cold={cold_ms:.1f}ms)")

            # 5. Live push + XMP write-back + --validate round-trip
            xmp_out = tmp / "daemon_written.xmp"
            spec_live = tmp / "spec_live.json"
            spec_live.write_text(json.dumps({
                "write_xmp": str(xmp_out),
                "ops": [
                    {"op": "exposure", "instance": 0, "params": {"exposure": 0.9}},
                    {"op": "agx", "params": {"curve_contrast_around_pivot": 3.0}},
                ]
            }))
            rc_lp, out_lp, err_lp, lp_ms = run([
                str(CLI), "--live-push", "--session", session,
                "--edit-json", str(spec_live)
            ])
            jlp = json.loads(out_lp) if rc_lp == 0 else {}
            check("V050_5_live_push",
                  rc_lp == 0 and jlp.get("live_pushed") is True and jlp.get("timing_ms", {}).get("total", 99) <= 5.0,
                  f"rc={rc_lp}, server_ms={jlp.get('timing_ms', {}).get('total')}, proc_ms={lp_ms:.1f}ms")

            # Render with write_xmp and validate
            rc_rx, _, _, _ = run([
                str(CLI), str(dng), str(tmp / "xmp_check.jpg"),
                "--session", session, "--edit-json", str(spec_live), "--width", "600", "--log-json"
            ])
            rc_val, out_val, _, _ = run([str(CLI), "--validate", str(xmp_out)])
            check("V050_6_xmp_roundtrip_validate",
                  rc_rx == 0 and rc_val == 0 and xmp_out.exists() and json.loads(out_val).get("ok") is True,
                  f"rx={rc_rx}, val={rc_val}")

        finally:
            rc_stop, out_stop, _, _ = run([str(CLI), "--daemon-stop", "--session", session, "--log-json"])
            check("V050_7_daemon_stop", rc_stop == 0 and "shutdown" in out_stop, f"rc={rc_stop}")

    if failures:
        print(f"\nFAILED ({len(failures)} checks)")
        sys.exit(1)
    print("\nALL v0.5.0 AXIS-1 CHECKS PASSED!")


if __name__ == "__main__":
    main()
