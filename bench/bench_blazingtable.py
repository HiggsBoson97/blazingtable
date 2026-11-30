#!/usr/bin/env python3
"""
Milestone 0 — Automated Apple M4 A/B Benchmark, Pixel-Parity & Symbol-Audit Harness.
Measures stock darktable 5.7.0 (CPU vs OpenCL 1.2) on identical RAW + XMP stacks,
captures per-module timings, wall time, startup time, peak RSS, CIEDE2000/PSNR parity,
M4 Metal hardware roofline, and binary dependency audits.
"""

import argparse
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
WORKSPACE = ROOT.parent
DT_CLI = WORKSPACE / "fasttable/install-arm64/bin/darktable-cli"
BUILD = ROOT / "build"
CORPUS = ROOT / "bench/corpus"
STACKS = ROOT / "bench/stacks"
RESULTS = ROOT / "bench/results"

MOD_RE = re.compile(
    r"^\s*([0-9.]+)\s+\[dev_pixelpipe\]\s+took\s+([0-9.]+)\s+secs\s+\(([0-9.]+)\s+CPU\)\s+"
    r"\[([^\]]+)\]\s+processed\s+[`']([^`']+)'\s+on\s+(.+?)\s*$"
)
PIPE_TOTAL_RE = re.compile(r"\[dev_process_export\]\s+pixel pipeline processing took\s+([0-9.]+)\s+secs")
RAW_LOAD_RE = re.compile(r"\[dt_dev_load_raw\]\s+loading the image\.\s+took\s+([0-9.]+)\s+secs")
FIRST_RAW_TS_RE = re.compile(r"^\s*([0-9.]+)\s+\[dt_dev_load_raw\]")
RSS_RE = re.compile(r"(\d+)\s+maximum resident set size")

FORBIDDEN_LIBS = ("OpenCL", "libomp", "onnxruntime", "libgtk", "libcairo", "libgdk")


def run_cmd(cmd, env=None):
    t0 = time.perf_counter()
    p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env)
    wall_ms = (time.perf_counter() - t0) * 1000.0
    return p.returncode, p.stdout, p.stderr, wall_ms


def audit_binary(path: Path):
    rc, out, err, _ = run_cmd(["otool", "-L", str(path)])
    linked = [line.strip().split(" ")[0] for line in out.splitlines()[1:] if line.strip()]
    violations = [lib for lib in linked if any(bad.lower() in lib.lower() for bad in FORBIDDEN_LIBS)]
    return {
        "binary": str(path.name),
        "linked_count": len(linked),
        "forbidden_hits": violations,
        "clean": len(violations) == 0,
    }


def run_darktable_case(raw_path: Path, xmp_path: Path, mode: str, out_png: Path):
    if out_png.exists():
        out_png.unlink()
    with tempfile.TemporaryDirectory(prefix="dtm0_") as tmp:
        cfg = os.path.join(tmp, "cfg")
        cache = os.path.join(tmp, "cache")
        os.makedirs(cfg, exist_ok=True)
        os.makedirs(cache, exist_ok=True)
        cmd = [
            "/usr/bin/time", "-l",
            str(DT_CLI),
            str(raw_path),
            str(xmp_path),
            str(out_png),
            "--out-ext", "png",
            "--core",
            "--configdir", cfg,
            "--cachedir", cache,
            "--library", ":memory:",
            "-d", "perf",
        ]
        if mode == "cpu":
            cmd.append("--disable-opencl")
        elif mode == "opencl":
            cmd.extend(["--conf", "opencl=TRUE"])

        rc, out, err, wall_ms = run_cmd(cmd)
        combined = out + "\n" + err

        modules = []
        pipe_ms = None
        raw_load_ms = None
        startup_ms = None
        peak_rss_mb = None

        for line in combined.splitlines():
            m = MOD_RE.match(line)
            if m:
                modules.append({
                    "module": m.group(5),
                    "wall_ms": round(float(m.group(2)) * 1000.0, 2),
                    "cpu_ms": round(float(m.group(3)) * 1000.0, 2),
                    "device": m.group(6).strip(),
                })
            m = PIPE_TOTAL_RE.search(line)
            if m:
                pipe_ms = round(float(m.group(1)) * 1000.0, 2)
            m = RAW_LOAD_RE.search(line)
            if m:
                raw_load_ms = round(float(m.group(1)) * 1000.0, 2)
            m = FIRST_RAW_TS_RE.match(line)
            if m and startup_ms is None:
                startup_ms = round(float(m.group(1)) * 1000.0 - (raw_load_ms or 0.0), 1)
            m = RSS_RE.search(line)
            if m:
                peak_rss_mb = round(int(m.group(1)) / (1024.0 * 1024.0), 1)

        cpu_islands = [x["module"] for x in modules if mode == "opencl" and x["device"].upper() == "CPU"]
        modules_sorted = sorted(modules, key=lambda x: x["wall_ms"], reverse=True)

        return {
            "mode": mode,
            "rc": rc,
            "wall_ms": round(wall_ms, 1),
            "startup_ms": startup_ms,
            "raw_load_ms": raw_load_ms,
            "pipe_ms": pipe_ms,
            "peak_rss_mb": peak_rss_mb,
            "module_count": len(modules),
            "cpu_island_count": len(cpu_islands),
            "cpu_islands": cpu_islands,
            "top_modules": modules_sorted[:10],
            "all_modules": modules,
            "output_exists": out_png.exists(),
        }


def run_parity(ref_png: Path, test_png: Path):
    rc, out, err, _ = run_cmd([str(BUILD / "parity_check"), str(ref_png), str(test_png)])
    if rc != 0:
        return {"error": err.strip() or f"rc={rc}"}
    return json.loads(out.strip())


def main():
    RESULTS.mkdir(parents=True, exist_ok=True)
    # 1. Hardware Roofline
    rc, out, err, _ = run_cmd([str(BUILD / "m4_roofline")])
    roofline = json.loads(out.strip()) if rc == 0 else {"error": err}

    # 2. Symbol audit on blazingtable native tools vs stock darktable
    audits = [
        audit_binary(BUILD / "m4_roofline"),
        audit_binary(BUILD / "gen_torture_dng"),
        audit_binary(BUILD / "parity_check"),
        audit_binary(DT_CLI),
    ]

    # 3. Benchmark matrix on real 24 MP + 60 MP RAWs
    cases = [
        ("24mp_clean_base", CORPUS / "torture_24mp.dng", STACKS / "clean_base.xmp"),
        ("24mp_torture_multi_tier", CORPUS / "torture_24mp.dng", STACKS / "torture_multi_tier.xmp"),
        ("24mp_official_67mod", CORPUS / "torture_24mp.dng", STACKS / "darktable_official_42.xmp"),
        ("60mp_torture_multi_tier", CORPUS / "torture_60mp.dng", STACKS / "torture_multi_tier.xmp"),
    ]

    runs = {}
    for name, raw_p, xmp_p in cases:
        print(f"[bench-m4] Running {name} (CPU & OpenCL 1.2)...", flush=True)
        cpu_png = RESULTS / f"{name}_cpu.png"
        ocl_png = RESULTS / f"{name}_opencl.png"
        cpu_res = run_darktable_case(raw_p, xmp_p, "cpu", cpu_png)
        ocl_res = run_darktable_case(raw_p, xmp_p, "opencl", ocl_png)
        parity = None
        if cpu_res["output_exists"] and ocl_res["output_exists"]:
            parity = run_parity(cpu_png, ocl_png)
        runs[name] = {
            "raw": raw_p.name,
            "xmp": xmp_p.name,
            "cpu": cpu_res,
            "opencl": ocl_res,
            "opencl_vs_cpu_parity": parity,
        }
        print(
            f"  CPU: pipe={cpu_res['pipe_ms']}ms wall={cpu_res['wall_ms']}ms rss={cpu_res['peak_rss_mb']}MB | "
            f"OpenCL: pipe={ocl_res['pipe_ms']}ms wall={ocl_res['wall_ms']}ms islands={ocl_res['cpu_island_count']}",
            flush=True,
        )

    report = {
        "milestone": "M0",
        "baseline_binary": str(DT_CLI),
        "roofline": roofline,
        "symbol_audits": audits,
        "benchmarks": runs,
    }
    json_out = RESULTS / "m0_baseline.json"
    json_out.write_text(json.dumps(report, indent=2))
    print(f"\n[bench-m4] Wrote {json_out}")


if __name__ == "__main__":
    main()
