#!/usr/bin/env python3
"""P22 gate — async drawable safety (R2 #8/#10) and bench-smoke render parity.

Covers two contracts with the shipped binaries:

* R2 #8 — `bt_wait_for_drawable_completion()` with no frame in flight returns true and leaves the
  caller's `nan_count`/`inf_count`/`gpu_ms` telemetry untouched (it must never fabricate an
  honest-looking zero count for a frame that does not exist), while a real pending frame folds
  its drained telemetry in. Proved behaviourally through `build/test_studio_drawable` and by
  source invariants on `bt_capi.mm` / `bt_capi.h`.
* R2 #10 — `MetalEngine::load_raw()` and `MetalEngine::set_preloaded_raw()` drain an in-flight
  async drawable slot before swapping RAW state; the slot is consumed and the post-swap drawable
  is clean and pixel-identical to the pre-swap one. Proved through `build/test_studio_drawable`
  and by source invariants on `metal_engine_lifecycle.mm` / `metal_engine.mm`.
* bench-smoke — the exact `make bench-smoke` commands (render from the torture edit-json stack,
  replay from the written `.btgrade`, interactive `bench --frames 8`) report finite timings,
  `nan_count == 0` / `inf_count == 0` audits and a byte-identical (0 LSB) replay image.
"""
from __future__ import annotations

import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BUILD = ROOT / "build"
CLI = BUILD / "blazingtable"
GEN = BUILD / "gen_torture_dng"
DRAWABLE = BUILD / "test_studio_drawable"
STACK = ROOT / "bench" / "stacks" / "torture_multi_tier.json"

PASS = 0
FAIL = 0

DRAWABLE_PASS_NAMES = (
    "DRAW_1_create",
    "DRAW_2_open",
    "DRAW_3_apply",
    "DRAW_4_render_hash",
    "DRAW_5_drawable_plain",
    "DRAW_6_drawable_with_view",
    "DRAW_6b_drawable_view_off",
    "DRAW_7_null_view_equals_all_false_view",
    "DRAW_7b_view_opts_reach_drawable",
    "DRAW_8_stats_geometry",
    "DRAW_9_no_nan_inf",
    "DRAW_10_fusion_used",
    "DRAW_11_view_never_touches_commit_pixels",
    "DRAW_12_still_one_decode",
    "DRAW_13_bt_create",
    "DRAW_13a_bt_load_raw",
    "DRAW_13b_sync_reference_render",
    "DRAW_13c_no_frame_wait_leaves_stats_untouched",
    "DRAW_14_async_submit",
    "DRAW_14b_pending_frame_wait_folds_honest_telemetry",
    "DRAW_15_load_raw_drains_in_flight_drawable",
    "DRAW_15b_swap_left_no_frame_in_flight",
    "DRAW_15c_render_after_swap_is_clean_and_pixel_exact",
    "DRAW_16_engine_init",
    "DRAW_16a_engine_load_raw",
    "DRAW_16b_async_drawable_submit",
    "DRAW_16c_second_raw_decode",
    "DRAW_16d_set_preloaded_raw_drained_slot",
    "DRAW_16e_render_after_preload_swap_is_clean",
)


def check(name: str, ok: bool, detail: str = "") -> None:
    global PASS, FAIL
    if ok:
        PASS += 1
        print(f"[PASS] {name}" + (f": {detail}" if detail else ""), flush=True)
    else:
        FAIL += 1
        print(f"[FAIL] {name}" + (f": {detail}" if detail else ""), flush=True)


def run(args, timeout: int = 300):
    try:
        p = subprocess.run([str(a) for a in args], capture_output=True, text=True, timeout=timeout)
        return p.returncode, p.stdout, p.stderr
    except subprocess.TimeoutExpired as exc:
        return 124, "", f"timeout: {exc}"


def test_drawable_contract(tmp: Path) -> None:
    check("drawable_binary_built", DRAWABLE.is_file() and GEN.is_file(),
          f"{DRAWABLE} / {GEN}")
    if not (DRAWABLE.is_file() and GEN.is_file()):
        return
    dng = tmp / "probe.dng"
    rc, _, err = run([GEN, dng, "320", "240"], timeout=180)
    check("drawable_probe_dng_generated", rc == 0 and dng.is_file(), err[-200:])
    if rc != 0:
        return
    store = tmp / "draw_store"
    rc, out, err = run([DRAWABLE, store, dng], timeout=300)
    check("drawable_probe_exit_0", rc == 0, (err + out)[-300:])
    check("drawable_probe_all_checks_passed",
          "ALL STUDIO DRAWABLE CHECKS PASSED" in out, out.strip().splitlines()[-1] if out.strip() else "")
    check("drawable_probe_no_fail_lines",
          not any(line.startswith("FAIL") for line in out.splitlines()),
          [line for line in out.splitlines() if line.startswith("FAIL")][:3])
    for name in DRAWABLE_PASS_NAMES:
        found = any(line.startswith(f"PASS {name} ") or line == f"PASS {name}" for line in out.splitlines())
        check(f"drawable_check_present_{name}", found)


def test_source_invariants() -> None:
    capi_h = (ROOT / "src" / "bridge" / "bt_capi.h").read_text()
    capi_mm = (ROOT / "src" / "bridge" / "bt_capi.mm").read_text()
    lifecycle = (ROOT / "src" / "metal" / "metal_engine_lifecycle.mm").read_text()
    engine_mm = (ROOT / "src" / "metal" / "metal_engine.mm").read_text()
    engine_h = (ROOT / "src" / "metal" / "metal_engine.h").read_text()

    check("r2_8_header_documents_untouched_contract",
          "leaves every field of *out_stats untouched" in capi_h)
    check("r2_8_capi_asks_engine_whether_a_frame_existed",
          "bool had_frame = false;" in capi_mm
          and "wait_for_drawable_completion(&drained, err, &had_frame)" in capi_mm
          and "if (out_stats && had_frame) {" in capi_mm)
    check("r2_8_engine_reports_had_frame",
          "bool* out_had_frame = nullptr" in engine_h
          and "if (out_had_frame) *out_had_frame = false;" in engine_mm
          and "if (out_had_frame) *out_had_frame = true;" in engine_mm)

    # WHY: both RAW swap entry points must drain the in-flight drawable slot first.
    for fn, tag in (("bool MetalEngine::load_raw(", "load_raw"),
                     ("void MetalEngine::set_preloaded_raw(", "set_preloaded_raw")):
        start = lifecycle.find(fn)
        check(f"r2_10_lifecycle_has_{tag}", start >= 0)
        if start < 0:
            continue
        body_end = lifecycle.find("\n}", start)
        body = lifecycle[start:body_end]
        check(f"r2_10_drains_before_swap_{tag}",
              "drain_async_drawable_slot();" in body,
              body[:120].replace("\n", " | "))
    check("r2_10_drain_waits_for_completion",
          "void MetalEngine::drain_async_drawable_slot()" in engine_mm
          and "wait_for_drawable_completion(nullptr, drain_err)" in engine_mm)


def assert_finite_nonneg(name: str, value, ceiling: float = 1e6) -> None:
    ok = isinstance(value, (int, float)) and math.isfinite(value) and 0.0 <= value <= ceiling
    check(name, ok, repr(value))


def test_bench_smoke(tmp: Path) -> None:
    check("bench_binary_built", CLI.is_file() and GEN.is_file(), f"{CLI} / {GEN}")
    if not (CLI.is_file() and GEN.is_file()):
        return
    check("torture_stack_present", STACK.is_file(), str(STACK))
    dng = tmp / "smoke.dng"
    rc, _, err = run([GEN, dng, "1600", "1200"], timeout=180)
    check("smoke_dng_generated", rc == 0 and dng.is_file(), err[-200:])
    if rc != 0:
        return
    png_render = tmp / "smoke.png"
    grade = tmp / "smoke.btgrade"
    png_replay = tmp / "replay.png"
    rc, out, err = run([CLI, "render", dng, png_render, "--edit-json", STACK, "--overwrite",
                        "--write-grade", grade, "--log-json"], timeout=300)
    check("smoke_render_exit_0", rc == 0, (err + out)[-300:])
    if rc != 0:
        return
    rdoc = json.loads(out)
    check("smoke_render_ok", rdoc.get("ok") is True)
    check("smoke_btgrade_written", grade.is_file() and grade.stat().st_size > 0)
    check("smoke_png_written", png_render.is_file() and png_render.stat().st_size > 0)

    rc, out, err = run([CLI, "render", dng, grade, png_replay, "--overwrite", "--log-json"], timeout=300)
    check("smoke_replay_exit_0", rc == 0, (err + out)[-300:])
    if rc != 0:
        return
    pdoc = json.loads(out)
    check("smoke_replay_ok", pdoc.get("ok") is True)

    check("smoke_render_nan_inf_zero",
          rdoc["audit"]["nan_count"] == 0 and rdoc["audit"]["inf_count"] == 0,
          json.dumps(rdoc["audit"]))
    check("smoke_replay_nan_inf_zero",
          pdoc["audit"]["nan_count"] == 0 and pdoc["audit"]["inf_count"] == 0,
          json.dumps(pdoc["audit"]))
    check("smoke_replay_pixel_identical_0lsb",
          png_render.read_bytes() == png_replay.read_bytes(),
          f"{png_render.stat().st_size} vs {png_replay.stat().st_size} bytes")
    check("smoke_geometry_parity", rdoc["geometry"] == pdoc["geometry"], json.dumps(rdoc["geometry"]))
    check("smoke_dispatch_parity",
          rdoc["dispatches"] == pdoc["dispatches"] and rdoc["fused_ops"] == pdoc["fused_ops"],
          f"{rdoc['dispatches']}/{pdoc['dispatches']} fused {rdoc['fused_ops']}/{pdoc['fused_ops']}")
    check("smoke_out_dimensions",
          rdoc["geometry"]["out_width"] == 1600 and rdoc["geometry"]["out_height"] == 1200)

    for label, doc in (("render", rdoc), ("replay", pdoc)):
        tm = doc["timing_ms"]
        for key in ("load", "gpu", "export", "total"):
            assert_finite_nonneg(f"smoke_{label}_timing_{key}", tm[key], 5000.0)
        check(f"smoke_{label}_total_covers_gpu", tm["total"] >= tm["gpu"], json.dumps(tm))

    rc, out, err = run([CLI, "bench", dng, grade, "--frames", "8", "--out-dir", tmp, "--json"],
                       timeout=600)
    check("smoke_bench_exit_0", rc == 0, (err + out)[-300:])
    if rc != 0:
        return
    bdoc = json.loads(out)
    retina = bdoc["retina_2560_fused"]
    retina4k = bdoc["retina_4k_fused"]
    full = bdoc["full_res_fused"]
    assert_finite_nonneg("smoke_scrub_p50_ms", retina["p50_ms"], 50.0)
    check("smoke_scrub_p50_positive", retina["p50_ms"] > 0.0, repr(retina["p50_ms"]))
    assert_finite_nonneg("smoke_scrub_4k_p50_ms", retina4k["p50_ms"], 100.0)
    assert_finite_nonneg("smoke_fullres_gpu_ms", full["gpu_ms"], 5000.0)
    check("smoke_fullres_gpu_positive", full["gpu_ms"] > 0.0, repr(full["gpu_ms"]))
    assert_finite_nonneg("smoke_fullres_wall_ms", full["wall_ms"], 5000.0)
    assert_finite_nonneg("smoke_cold_init_ms", bdoc["cold_init_ms"], 5000.0)
    check("smoke_fullres_dimensions",
          full["width"] == 1600 and full["height"] == 1200,
          f"{full['width']}x{full['height']}")
    check("smoke_bench_nan_free_dispatches", full["dispatches"] > 0,
          f"dispatches={full['dispatches']}")

    print("bench-smoke: render %.1f ms (load %.1f / gpu %.1f / export %.1f), replay %.1f ms, "
          "scrub p50 %.2f ms, export gpu %.1f ms, cold init %.1f ms" % (
              rdoc["timing_ms"]["total"], rdoc["timing_ms"]["load"], rdoc["timing_ms"]["gpu"],
              rdoc["timing_ms"]["export"], pdoc["timing_ms"]["total"], retina["p50_ms"],
              full["gpu_ms"], bdoc["cold_init_ms"]), flush=True)


def main() -> int:
    with tempfile.TemporaryDirectory(prefix="bt_p22_") as td:
        tmp = Path(td)
        test_source_invariants()
        test_drawable_contract(tmp)
        test_bench_smoke(tmp)
    print(f"\nP22 summary: {PASS} passed, {FAIL} failed")
    return 1 if FAIL else 0


if __name__ == "__main__":
    sys.exit(main())
