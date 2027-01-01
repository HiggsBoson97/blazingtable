#!/usr/bin/env python3
"""Parallel longest-processing-time-first suite runner for the Blazingtable gates.

Pure Python stdlib. Replaces the serial `for s in $(PY_SUITES_FAST)` loop with
a bounded worker pool that schedules the slowest suites first, isolates every
suite in its own TMPDIR, buffers each suite's output so logs never interleave,
gives wall-clock-gated suites the machine to themselves on bare metal (CI relaxes
those budgets, so there the pool stays full), and can bin-pack the same suite
list deterministically across CI shards.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import os
import pathlib
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time

ROOT = pathlib.Path(__file__).resolve().parent.parent

# WHY: weights are the measured per-suite durations of CI run 52956463922 (71 suites,
# WHY: 1160.6 s serial on macos-15). Only the measured stragglers are listed; every
# WHY: other or new suite gets the remaining-load average so the planner stays correct.
MEASURED_SECONDS: dict[str, float] = {
    "tests/test_p19_track_b_layer_dag.py": 108.6,
    "tests/test_p20_multi_instance_fusion.py": 95.6,
    "tests/test_v094_mask_validation_and_perf.py": 75.7,
    "bench/test_p2_studio_kernel.py": 63.2,
    "tests/test_p29_bilat_perf_parity.py": 57.4,
    "tests/test_p18_track_b_color.py": 40.5,
    "tests/test_p21_cli_e2e.py": 36.7,
    "tests/test_p21_120hz_and_ui_wiring.py": 35.8,
    "tests/test_p19_track_c_diff_grading.py": 31.0,
    "tests/test_p21_survey_ui.py": 30.1,
    "tests/test_p18_track_a_retouch.py": 29.2,
    "tests/test_p23_batch_and_engine_lock.py": 27.7,
    "tests/test_p22_survey_live_wiring.py": 26.2,
    "tests/test_p24_residency_and_scrub_sync.py": 26.0,
    "tests/test_p24_survey_decisional_wiring.py": 24.4,
    "tests/test_p26_survey_control_bar.py": 23.9,
    "tests/test_p25_survey_reliability.py": 23.8,
    "tests/test_p18_integrated.py": 23.6,
    "tests/test_p23_theme_scrub_and_scopes.py": 23.4,
    "tests/test_p25_survey_scrub_gate.py": 23.3,
}

DEFAULT_SECONDS = 7.0
SUITE_RE = re.compile(r"(?:tests|bench)/[A-Za-z0-9_]+\.py")

# WHY: these suites assert bare-metal wall-clock budgets that relax or skip when
# WHY: GITHUB_ACTIONS=true (<= 8.33 ms 120 Hz scrub, <= 9.5 ms 4K scrub, bilat sigma_s
# WHY: tap-growth ratios, <= 19 ms warm 24 MP ARW decode) or GPU micro-benchmark ratios
# WHY: (async vs sync p50 pipelining), so on a developer machine they must never share
# WHY: the GPU with another suite; every other suite still fills all the worker slots.
MACHINE_SOLO_SUITES: frozenset[str] = frozenset({
    "tests/test_p18_integrated.py",
    "tests/test_p18_track_b_color.py",
    "tests/test_p18_track_c_scopes_softproof.py",
    "tests/test_p19_track_b_layer_dag.py",
    "tests/test_p19_track_c_diff_grading.py",
    "tests/test_p20_multi_instance_fusion.py",
    "tests/test_p21_120hz_and_ui_wiring.py",
    "tests/test_p29_bilat_perf_parity.py",
    "tests/test_p29_zerocopy_libraw.py",
    "tests/test_p29c_bilat_15ms.py",
})


def suite_weight(path: str) -> float:
    """Return the LPT scheduling weight in seconds for one suite path."""
    return MEASURED_SECONDS.get(path, DEFAULT_SECONDS)


def read_makefile_variable(name: str, makefile: str = "Makefile") -> list[str]:
    """Return the suite paths wired into one Makefile variable, e.g. PY_SUITES_FAST."""
    text = (ROOT / makefile).read_text(encoding="utf-8")
    match = re.search(rf"^{re.escape(name)}\s*:=(.*?)(?=^\S)", text, re.M | re.S)
    if match is None:
        raise SystemExit(f"FAIL makefile variable {name} not found in {makefile}")
    seen: list[str] = []
    for path in SUITE_RE.findall(match.group(1)):
        if path not in seen:
            seen.append(path)
    if not seen:
        raise SystemExit(f"FAIL makefile variable {name} lists no suites")
    return seen


def lpt_order(suites: list[str]) -> list[str]:
    """Order suites longest first; ties break on path so the plan is deterministic."""
    return sorted(suites, key=lambda path: (-suite_weight(path), path))


def plan_shards(suites: list[str], shards: int) -> tuple[list[list[str]], list[float]]:
    """Bin-pack the LPT order across shards, always into the currently lightest bin."""
    bins: list[list[str]] = [[] for _ in range(shards)]
    loads = [0.0] * shards
    for path in lpt_order(suites):
        target = min(range(shards), key=lambda i: (loads[i], i))
        bins[target].append(path)
        loads[target] += suite_weight(path)
    return bins, loads


def solo_gate_active() -> bool:
    """Return True when wall-clock-gated suites must own the machine.

    WHY: the ms budgets of MACHINE_SOLO_SUITES only relax under GITHUB_ACTIONS=true, so
    WHY: the solo gate is a bare-metal rule; on CI it would only idle half of a shard's
    WHY: worker slots and stretch the very wall-clock it is meant to protect.
    """
    return os.environ.get("GITHUB_ACTIONS") != "true"


def next_to_start(queue: list[str], inflight: list[str], jobs: int,
                  solo: bool = True) -> str | None:
    """Return the next suite to submit, holding a solo suite until the machine is idle."""
    if not queue or len(inflight) >= jobs:
        return None
    if not solo:
        return queue[0]
    if any(suite in MACHINE_SOLO_SUITES for suite in inflight):
        return None
    if queue[0] not in MACHINE_SOLO_SUITES:
        return queue[0]
    if not inflight:
        return queue[0]
    # WHY: a held solo suite must not idle the free slots; start the next suite that may
    # WHY: legally share the machine and leave the solo suite at its LPT place.
    for suite in queue[1:]:
        if suite not in MACHINE_SOLO_SUITES:
            return suite
    return None


def isolated_env(tmp_root: pathlib.Path, suite: str) -> dict[str, str]:
    """Return a child environment whose TMPDIR/TMP/TEMP belong to this suite alone."""
    safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", suite)
    work = tmp_root / safe
    work.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    for key in ("TMPDIR", "TMP", "TEMP"):
        env[key] = str(work)
    return env


def kill_group(proc: subprocess.Popen) -> None:
    """Kill the suite and every engine it spawned, not just the Python parent."""
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
    except OSError:
        try:
            proc.kill()
        except OSError:
            pass


def run_suite(suite: str, tmp_root: pathlib.Path, timeout: float | None) -> tuple[str, int, float, str]:
    """Run one suite in its own TMPDIR with captured output; never raises on failure."""
    started = time.monotonic()
    out = ""
    err = ""
    try:
        env = isolated_env(tmp_root, suite)
        # WHY: start_new_session puts the suite in its own process group so a timeout can
        # WHY: reap the studio kernel / bench probes it spawned instead of leaking them.
        proc = subprocess.Popen([sys.executable, suite], cwd=str(ROOT), env=env,
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                                errors="replace", start_new_session=True)
        try:
            out, err = proc.communicate(timeout=timeout)
            rc = proc.returncode
        except subprocess.TimeoutExpired:
            kill_group(proc)
            out, err = proc.communicate()
            rc = 124
            err = (err or "") + f"\ntimeout after {timeout}s"
    except OSError as exc:
        rc, out, err = 127, "", f"could not start {suite}: {exc}"
    return suite, rc, time.monotonic() - started, (out or "") + (err or "")


def report(suite: str, rc: int, elapsed: float, output: str) -> bool:
    """Print one summary line per suite and dump buffered output only when it failed."""
    ok = rc == 0
    print(f"{'PASS' if ok else 'FAIL'} {elapsed:6.1f}s {suite}", flush=True)
    if not ok:
        print(f"--- output of {suite} (rc={rc}) ---", flush=True)
        print(output.rstrip(), flush=True)
        print(f"--- end {suite} ---", flush=True)
    return ok


def summarise(scope: str, planned: int, executed: int, passed: int, failures: int,
              elapsed: float, jobs: int, solo: bool = True) -> int:
    """Print the run subtotal and return the process exit code."""
    if executed == 0:
        print(f"FAIL 0 suites executed{scope}", flush=True)
        return 1
    skipped = planned - executed
    ok = failures == 0 and skipped == 0
    detail = f" ({failures} failed, {skipped} skipped)" if not ok else ""
    print(f"{'PASS' if ok else 'FAIL'} {passed}/{planned} suites{scope} in {elapsed:.1f}s"
          f" (jobs={jobs}, solo-gate={'on' if solo else 'off'}){detail}", flush=True)
    return 0 if ok else 1


def default_jobs() -> int:
    """Return the worker count from CI_SUITE_JOBS, tolerating an empty or bogus value."""
    raw = os.environ.get("CI_SUITE_JOBS", "").strip()
    try:
        jobs = int(raw) if raw else 4
    except ValueError:
        jobs = 4
    return jobs if jobs > 0 else 4


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Parallel LPT runner for the Blazingtable suite lists")
    parser.add_argument("--jobs", type=int, default=default_jobs(),
                        help="worker count (default: CI_SUITE_JOBS or 4)")
    parser.add_argument("--shard", metavar="I/N", default="",
                        help="run only shard I of N deterministic LPT bins")
    parser.add_argument("--fail-fast", action="store_true", help="stop scheduling after the first failure")
    parser.add_argument("--dry-run", action="store_true", help="print the plan without running a suite")
    parser.add_argument("--suites-from-makefile", metavar="VAR", action="append", default=[],
                        help="append the suite list of a Makefile variable, e.g. PY_SUITES_FAST")
    parser.add_argument("--makefile", default="Makefile", help="Makefile holding the suite lists")
    parser.add_argument("--timeout", type=float, default=0.0, help="per-suite timeout in seconds (0 = none)")
    parser.add_argument("suites", nargs="*", help="suite paths, normally after --")
    return parser.parse_args(argv)


def collect_suites(args: argparse.Namespace) -> list[str]:
    """Merge positional suites with any Makefile variables, de-duplicated in order."""
    raw: list[str] = []
    for name in args.suites_from_makefile:
        raw.extend(read_makefile_variable(name, args.makefile))
    raw.extend(args.suites)
    ordered: list[str] = []
    for suite in raw:
        if suite not in ordered:
            ordered.append(suite)
    return ordered


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.jobs < 1:
        raise SystemExit("FAIL --jobs must be >= 1")
    suites = collect_suites(args)
    if not suites:
        raise SystemExit("FAIL no suites given (pass paths after -- or --suites-from-makefile)")

    shards = 1
    shard_index = 0
    scope = ""
    if args.shard:
        match = re.fullmatch(r"(\d+)/(\d+)", args.shard.strip())
        if match is None:
            raise SystemExit(f"FAIL --shard wants I/N, got {args.shard!r}")
        shard_index, shards = int(match.group(1)), int(match.group(2))
        if shards < 1 or shard_index >= shards:
            raise SystemExit(f"FAIL --shard {args.shard} is out of range")
        bins, loads = plan_shards(suites, shards)
        suites = bins[shard_index]
        scope = f" (shard {shard_index}/{shards}, planned load {loads[shard_index]:.1f}s)"
        if not suites:
            print(f"FAIL shard {shard_index}/{shards} has no suites", flush=True)
            return 1

    planned = lpt_order(suites)
    solo = solo_gate_active()
    if args.dry_run:
        for suite in planned:
            print(f"PLAN {suite_weight(suite):6.1f}s {suite}", flush=True)
        total = sum(suite_weight(s) for s in planned)
        print(f"DRY-RUN {len(planned)} suites{scope} planned {total:.1f}s"
              f" (jobs={args.jobs}, solo-gate={'on' if solo else 'off'})", flush=True)
        return 0

    timeout = args.timeout if args.timeout > 0 else None
    started = time.monotonic()
    passed = 0
    executed = 0
    failures = 0
    tmp_root = pathlib.Path(tempfile.mkdtemp(prefix="bt_suites_"))
    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.jobs) as pool:
            queue = list(planned)
            holding = False
            inflight: dict[concurrent.futures.Future, str] = {}

            def refill() -> None:
                # WHY: submitting only jobs-many futures keeps a failure from starting new
                # WHY: suites, so --fail-fast really stops the run instead of racing the pool.
                while True:
                    nxt = next_to_start(queue, list(inflight.values()), args.jobs, solo)
                    if nxt is None:
                        return
                    queue.remove(nxt)
                    inflight[pool.submit(run_suite, nxt, tmp_root, timeout)] = nxt

            refill()
            while inflight:
                done, _ = concurrent.futures.wait(
                    set(inflight), return_when=concurrent.futures.FIRST_COMPLETED)
                for future in done:
                    suite, rc, elapsed, output = future.result()
                    inflight.pop(future, None)
                    executed += 1
                    if report(suite, rc, elapsed, output):
                        passed += 1
                    else:
                        failures += 1
                if failures and args.fail_fast:
                    queue.clear()
                    if inflight and not holding:
                        holding = True
                        print(f"FAIL --fail-fast: draining {len(inflight)} in-flight suite(s)",
                              flush=True)
                refill()
    finally:
        shutil.rmtree(str(tmp_root), ignore_errors=True)

    if failures and args.fail_fast and executed < len(planned):
        print(f"FAIL --fail-fast: skipped {len(planned) - executed} suite(s)", flush=True)
    return summarise(scope, len(planned), executed, passed, failures,
                     time.monotonic() - started, args.jobs, solo)


if __name__ == "__main__":
    sys.exit(main())
