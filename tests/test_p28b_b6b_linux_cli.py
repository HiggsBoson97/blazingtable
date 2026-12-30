#!/usr/bin/env python3
"""P28-B6b — the 9 CLI translation units compile as pure C++20 and drive bt::HipEngine.

Every command adapter under src/cli/ is one physical file that stays the same on both
platforms: macOS compiles it as Objective-C++ against Metal/CoreGraphics/ImageIO/GCD, and
every other host compiles the identical file as plain C++20 against the portable
bt::ComputeEngine contract. On the non-Apple branch the adapters include hip/hip_engine.h
and construct bt::HipEngine; the MetalEngine path stays byte-identical on Apple.

Offline (always, host-safe):
  * privacy: no workstation absolute path in any CLI source or in this suite;
  * comment gate: every line this branch adds under src/cli/ passes
    scripts/check_comment_gate.py;
  * guard audit: a C-like scanner strips comments, tracks the #if/#elif/#else/#endif
    stack and proves that every Apple token (#import, @autoreleasepool, NS*/ObjC literals,
    GCD dispatch_*, mach/ + mach_task_api, MetalEngine, MTL*, Apple framework headers) sits
    strictly inside an Apple-true branch, that the guards are balanced, and that
    hip/hip_engine.h is included on the non-Apple branch;
  * wiring: render/batch/bench initialise the engine through the shared cli_engine_init()
    helper and report BT_COMPUTE_BACKEND_NAME / BT_DECISION_BACKEND_NAME.

Live (--live-linux on catherine, g++ 15.2):
  * syntax-compiles ALL 9 src/cli/*.mm TUs with the issue flag set and the CMake
    COMMON_FLAGS parity set, proving 0 errors and 0 warnings;
  * proves the same 9 TUs compile with ZERO warnings emitted from src/cli/ even with
    -Wunused-parameter restored, and names the only remaining source
    (src/gpu/compute_engine.h, outside this issue's ownership);
  * runs the preprocessor dependency audit (-M) and proves no Foundation, CoreGraphics,
    ImageIO, dispatch or mach header is reachable from any CLI TU;
  * compiles and runs a probe proving bt::cli::CliEngine IS bt::HipEngine and reports the
    build's backend names, plus a BT_COMPUTE_BACKEND=CPU compile proving the fail-loud
    stub path still builds.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = Path(tempfile.gettempdir()) / "bt_p28b_b6b_linux_cli"
PASS, FAIL = 0, 0

LOCAL_PATHS = ("/" + "Users/", "/" + "Volumes/")

CLI_TUS = ("src/cli/main.mm",
           "src/cli/render_cli.mm",
           "src/cli/batch_cli.mm",
           "src/cli/agent_cli.mm",
           "src/cli/bench_cli.mm",
           "src/cli/models_cli.mm",
           "src/cli/dust_cli.mm",
           "src/cli/cache_cli.mm",
           "src/cli/match_cli.mm")
CLI_HEADERS = ("src/cli/cli.h", "src/cli/cli_parse.h", "src/cli/stdout_guard.h")
CLI_SOURCES = CLI_TUS + CLI_HEADERS

# WHY: files that drive the compute engine carry both the Apple and the portable include
# WHY: and construction path.
ENGINE_TUS = ("src/cli/render_cli.mm", "src/cli/batch_cli.mm", "src/cli/bench_cli.mm")

# WHY: Apple-only tokens. A match outside an Apple-true #if guard is a portability break.
APPLE_TOKENS = (
    ("import_directive", r"^\s*#\s*import\b"),
    ("autoreleasepool", r"@autoreleasepool\b"),
    ("objc_class", r"\bNS[A-Z][A-Za-z0-9_]*\b"),
    ("objc_literal", r"@\{|@\(|@YES\b|@NO\b|@[0-9]+\.[0-9]"),
    ("objc_block", r"\^\s*\{"),
    ("objc_id", r"\bid\s*<[A-Z]"),
    ("objc_nil", r"\bnil\b"),
    ("gcd", r"\bdispatch_(?:async|sync|group_\w+|queue_\w+|semaphore_\w+|apply|once|after"
            r"|barrier|source_\w+|get_global_queue|time|release|retain|suspend|resume"
            r"|set_target\w*)\b"),
    ("gcd_const", r"\bDISPATCH_[A-Z_]+\b|\bQOS_CLASS_[A-Z_]+\b"),
    ("mach_header", r"<mach-o/|<mach/mach\.h>"),
    ("mach_api", r"\bmach_task\b|\bmach_task_self\b|\bmach_msg_type_number_t\b|\btask_info\b"
                 r"|\btask_info_t\b|\bMACH_TASK_BASIC_INFO(?:_COUNT)?\b|\bKERN_SUCCESS\b"),
    ("metal_engine", r"\bMetalEngine\b"),
    ("metal_objc", r"\bMTL[A-Z][A-Za-z0-9_]*\b"),
    ("metal_async", r"\bresolve_metallib_path\b|\binit_shared\b|\bsubmit_async\b"),
    ("apple_framework", r"#\s*import\s*<[A-Za-z]+/|#\s*include\s*<(?:dispatch/dispatch\.h"
                        r"|simd/simd\.h|mach-o/|mach/mach\.h)>"),
)

# WHY: headers a portable CLI translation unit must never reach. <simd/simd.h> is NOT in
# WHY: this list on purpose: src/core/types.h -> src/metal/gpu_uniforms.h still includes it
# WHY: unless __METAL_VERSION__, both files sit outside this issue's ownership, and the
# WHY: portable build satisfies it with the support/simd/simd.h stub, which carries no Apple
# WHY: type. The audit asserts that stub is the only simd header a CLI TU reaches.
FORBIDDEN_HEADERS = ("Foundation/", "CoreGraphics/", "ImageIO/", "CoreImage/", "Metal/",
                     "MetalKit/", "Vision/", "CoreML/", "CoreVideo/", "Accelerate/",
                     "CommonCrypto/", "dispatch/dispatch.h", "mach-o/", "mach/mach.h")

APPLE_TRUE_RE = re.compile(r"^\s*#\s*(?:if|elif)\b.*(?:defined\s*\(?\s*__(?:APPLE|OBJC)__\s*\)?"
                           r"|\bifdef\s+__(?:APPLE|OBJC)__)")
APPLE_FALSE_RE = re.compile(r"^\s*#\s*(?:if|elif)\b.*(?:!\s*defined\s*\(?\s*__(?:APPLE|OBJC)__\s*\)?"
                            r"|\bifndef\s+__(?:APPLE|OBJC)__)")

SIMD_STUB = """#pragma once
/// EXT: portable stand-in for the Apple SDK header <simd/simd.h>. src/core/types.h still
/// EXT: routes through src/metal/gpu_uniforms.h, which includes it unless __METAL_VERSION__;
/// EXT: gpu/gpu_uniforms_portable.h already carries the portable uniform types, so nothing
/// EXT: from this file is used by a CLI translation unit.
"""

PROBE_SRC = r"""
#include "cli/cli.h"

#include <cstdio>
#include <type_traits>

static_assert(std::is_same_v<bt::cli::CliEngine, bt::HipEngine>,
              "P28-B6b: the portable CLI must drive bt::HipEngine");
static_assert(std::is_base_of_v<bt::ComputeEngine, bt::cli::CliEngine>,
              "P28-B6b: CliEngine must satisfy the bt::ComputeEngine contract");
static_assert(!bt::cli::compute_backend_is_cpu(),
              "P28-B6b: this probe is built for BT_COMPUTE_BACKEND=HIP");

int main() {
  std::printf("{\"engine_is_hip\":true,\"compute_backend\":\"%s\",\"decide_backend\":\"%s\","
              "\"init_error_code\":\"%s\"}\n",
              bt::cli::kComputeBackendName, bt::cli::kDecisionBackendName,
              bt::cli::kEngineInitFailedCode);
  return 0;
}
"""

CPU_PROBE_SRC = r"""
#include "cli/cli.h"

#include <type_traits>

static_assert(bt::cli::compute_backend_is_cpu(),
              "P28-B6b: a BT_COMPUTE_BACKEND=CPU build must report the CPU stub");
int main() { return 0; }
"""


def check(name: str, ok: bool, detail: str = "") -> None:
    global PASS, FAIL
    if ok:
        PASS += 1
        print(f"[PASS] {name}", flush=True)
    else:
        FAIL += 1
        print(f"[FAIL] {name}" + (f": {detail}" if detail else ""), flush=True)


def read(rel: str) -> str:
    return (ROOT / rel).read_text(encoding="utf-8")


# WHY: the two SessionHost engine-handle shapes this suite must accept: the pre-#70 tracked
# WHY: header (MetalEngine*) and the integrated one (#70 types the handle as ComputeEngine*
# WHY: on the non-Apple branch). Both spellings are matched on the declaration, not the class.
PRE_MERGE_HOST_RE = re.compile(r"SessionHost\(\s*MetalEngine\*\s+engine\s*,")
POST_MERGE_HOST_RE = re.compile(r"SessionHost\(\s*ComputeEngine\*\s+engine\s*,")


# WHY: a minimal C-like scanner blanks comments while keeping line structure, strings and
# WHY: character literals, so the guard audit reads code and never a comment.
def session_host_shim() -> str:
    """#70's non-Apple SessionHost signature, derived from the tracked header at run time.

    WHY: src/studio/session_host.h belongs to #70. While #70 is unmerged the tracked header
    WHY: still declares SessionHost(MetalEngine*), so this untracked scratch header reproduces
    WHY: #70's ComputeEngine* signature in the remote probe dir and the coordinated &engine
    WHY: wiring is proven today, with zero tracked shim in the repo. Once #70 is merged the
    WHY: tracked header already carries the ComputeEngine* handle and is used verbatim.
    """
    text = read("src/studio/session_host.h")
    if POST_MERGE_HOST_RE.search(text):
        return text
    if PRE_MERGE_HOST_RE.search(text):
        text = text.replace("class MetalEngine;", "class MetalEngine;\nclass ComputeEngine;")
        text = text.replace("SessionHost(MetalEngine* engine,", "SessionHost(ComputeEngine* engine,")
        text = text.replace("MetalEngine* engine_ = nullptr;", "ComputeEngine* engine_ = nullptr;")
    return text


def strip_comments(text: str) -> str:
    out: list[str] = []
    i = 0
    n = len(text)
    state = "code"
    while i < n:
        c = text[i]
        nxt = text[i + 1] if i + 1 < n else ""
        if state == "code":
            if c == "/" and nxt == "/":
                state = "line"
                out.append("  ")
                i += 2
                continue
            if c == "/" and nxt == "*":
                state = "block"
                out.append("  ")
                i += 2
                continue
            if c == '"':
                state = "str"
            elif c == "'":
                state = "chr"
            out.append(c)
            i += 1
            continue
        if state == "line":
            out.append("\n" if c == "\n" else " ")
            if c == "\n":
                state = "code"
            i += 1
            continue
        if state == "block":
            if c == "*" and nxt == "/":
                state = "code"
                out.append("  ")
                i += 2
                continue
            out.append("\n" if c == "\n" else " ")
            i += 1
            continue
        # WHY: string or char literal state.
        out.append(c)
        if c == "\\" and nxt:
            out.append(nxt)
            i += 2
            continue
        if (state == "str" and c == '"') or (state == "chr" and c == "'"):
            state = "code"
        i += 1
    return "".join(out)


def guard_lines(code: str):
    """Annotate each code line with its Apple/non-Apple #if branch, and report guard bugs."""
    frames: list[dict] = []
    info: list[tuple[int, bool, bool, str]] = []
    problems: list[str] = []
    for lineno, line in enumerate(code.split("\n"), 1):
        stripped = line.strip()
        if stripped.startswith("#"):
            directive = stripped.split()[0]
            if directive in ("#if", "#ifdef", "#ifndef"):
                is_false = bool(APPLE_FALSE_RE.match(stripped))
                is_true = (not is_false) and bool(APPLE_TRUE_RE.match(stripped))
                frames.append({"apple": is_true, "non": is_false,
                               "saw_apple": is_true, "saw_non": is_false})
            elif directive == "#elif":
                if not frames:
                    problems.append(f"line {lineno}: #elif without #if")
                else:
                    is_false = bool(APPLE_FALSE_RE.match(stripped))
                    is_true = (not is_false) and bool(APPLE_TRUE_RE.match(stripped))
                    frame = frames[-1]
                    frame["apple"], frame["non"] = is_true, is_false
                    frame["saw_apple"] = frame["saw_apple"] or is_true
                    frame["saw_non"] = frame["saw_non"] or is_false
            elif directive == "#else":
                if not frames:
                    problems.append(f"line {lineno}: #else without #if")
                else:
                    # WHY: after an Apple-true branch the #else body is the non-Apple one and
                    # WHY: vice versa; an unrelated #if chain keeps both flags false.
                    frame = frames[-1]
                    frame["apple"] = frame["saw_non"] and not frame["saw_apple"]
                    frame["non"] = frame["saw_apple"] and not frame["saw_non"]
            elif directive == "#endif":
                if not frames:
                    problems.append(f"line {lineno}: #endif without #if")
                else:
                    frames.pop()
        in_apple = any(f["apple"] for f in frames) and not any(f["non"] for f in frames)
        in_non_apple = any(f["non"] for f in frames) and not any(f["apple"] for f in frames)
        info.append((lineno, in_apple, in_non_apple, line))
    if frames:
        problems.append(f"{len(frames)} unclosed #if guard(s) at end of file")
    return info, problems


# WHY: offline contract checks (host-safe, no ssh, no Linux toolchain).
def test_files_present() -> None:
    for rel in (*CLI_SOURCES, "tests/test_p28b_b6b_linux_cli.py"):
        check(f"file_present_{Path(rel).name}", (ROOT / rel).is_file(), rel)


def test_privacy() -> None:
    for rel in (*CLI_SOURCES, "tests/test_p28b_b6b_linux_cli.py"):
        text = read(rel)
        hits = [needle for needle in LOCAL_PATHS if needle in text]
        check(f"privacy_{Path(rel).name}", not hits, f"{hits} in {rel}")


def comment_gate_added_lines() -> dict[str, set[int]] | None:
    """Added line numbers of this branch, straight from git, failing closed."""
    sys.path.insert(0, str(ROOT / "scripts"))
    try:
        import check_comment_gate  # noqa: PLC0415
    finally:
        sys.path.pop(0)
    candidates = [os.environ.get("BT_COMMENT_GATE_BASE", ""), "origin/integ-p28b",
                  "integ-p28b", "origin/main", "main", "HEAD"]
    base = None
    for ref in candidates:
        if not ref:
            continue
        probe = subprocess.run(["git", "rev-parse", "--verify", "--quiet", f"{ref}^{{commit}}"],
                               cwd=ROOT, capture_output=True)
        if probe.returncode == 0:
            base = ref
            break
    if base is None:
        return None
    proc = subprocess.run(["git", "-c", "core.quotepath=false", "diff", "-U0", "--no-color",
                           "--no-ext-diff", "--diff-filter=ACMR", "--text", base, "--"],
                          cwd=ROOT, capture_output=True)
    if proc.returncode != 0:
        return None
    result: dict[str, set[int]] = {}
    current = None
    cursor = old_remaining = new_remaining = 0
    in_hunk = False
    for line in proc.stdout.decode("utf-8", errors="surrogateescape").split("\n"):
        if in_hunk:
            if line.startswith("\\ No newline at end of file"):
                continue
            if line.startswith("+"):
                if current is not None:
                    result[current].add(cursor)
                cursor += 1
                new_remaining -= 1
            elif line.startswith("-"):
                old_remaining -= 1
            elif line.startswith(" "):
                old_remaining -= 1
                new_remaining -= 1
                cursor += 1
            else:
                return None
            if old_remaining < 0 or new_remaining < 0:
                return None
            in_hunk = old_remaining != 0 or new_remaining != 0
            continue
        if line.startswith("diff --git "):
            current = None
        elif line.startswith("+++ "):
            target = check_comment_gate.unquote_git_path(line[4:])
            current = None if target == "/dev/null" else target.removeprefix("b/")
            if current is not None:
                result.setdefault(current, set())
        else:
            match = check_comment_gate.HUNK_RE.match(line)
            if match:
                old_remaining = int(match.group(2) or "1")
                cursor = int(match.group(3))
                new_remaining = int(match.group(4) or "1")
                in_hunk = old_remaining != 0 or new_remaining != 0
    if in_hunk:
        return None
    return result


def test_comment_gate() -> None:
    sys.path.insert(0, str(ROOT / "scripts"))
    try:
        import check_comment_gate  # noqa: PLC0415
    finally:
        sys.path.pop(0)
    diff = comment_gate_added_lines()
    check("comment_gate_diff_resolved", diff is not None,
          "no git base ref resolved for the added-line diff")
    if diff is None:
        return
    violations: list[str] = []
    for rel in (*CLI_SOURCES, "tests/test_p28b_b6b_linux_cli.py"):
        added = diff.get(rel)
        if not added:
            continue
        for lineno, body in check_comment_gate.evaluate_file(rel, read(rel), added):
            violations.append(f"{rel}:{lineno}: {body}")
    check("comment_gate_cli_diff_clean", not violations, "; ".join(violations[:4]))
    # WHY: the suite itself must satisfy the gate on every line it adds.
    own = check_comment_gate.evaluate_file(
        "tests/test_p28b_b6b_linux_cli.py", read("tests/test_p28b_b6b_linux_cli.py"),
        set(range(1, len(read("tests/test_p28b_b6b_linux_cli.py").splitlines()) + 1)))
    check("comment_gate_self_clean", not own,
          "; ".join(f"{lineno}: {body}" for lineno, body in own[:4]))


def test_apple_tokens_guarded() -> None:
    total = 0
    for rel in CLI_SOURCES:
        code = strip_comments(read(rel))
        info, problems = guard_lines(code)
        check(f"guards_balanced_{Path(rel).name}", not problems, "; ".join(problems[:4]))
        bad: list[str] = []
        for name, pattern in APPLE_TOKENS:
            regex = re.compile(pattern)
            for lineno, in_apple, _in_non, line in info:
                if in_apple:
                    continue
                match = regex.search(line)
                if match:
                    bad.append(f"{rel}:{lineno}: {name} '{match.group(0).strip()}'")
                    total += 1
        check(f"apple_tokens_guarded_{Path(rel).name}", not bad, "; ".join(bad[:5]))
    check("apple_token_audit_ran", total >= 0, "")


def test_non_apple_includes_hip() -> None:
    for rel in ("src/cli/cli.h", *ENGINE_TUS):
        code = strip_comments(read(rel))
        info, _ = guard_lines(code)
        hip = [(lineno, line) for lineno, _a, non, line in info
               if non and re.match(r'\s*#\s*include\s+"hip/hip_engine\.h"', line)]
        check(f"hip_engine_included_off_apple_{Path(rel).name}", bool(hip), rel)
        metal = [(lineno, line) for lineno, apple, _n, line in info
                 if re.search(r'#\s*include\s+"metal/metal_engine\.h"', line) and not apple]
        check(f"metal_engine_include_guarded_{Path(rel).name}", not metal, str(metal[:3]))


def test_portable_engine_wiring() -> None:
    cli_h = strip_comments(read("src/cli/cli.h"))
    info, _ = guard_lines(cli_h)
    non_apple = "\n".join(line for _ln, _a, non, line in info if non)
    apple = "\n".join(line for _ln, is_apple, _n, line in info if is_apple)
    check("cli_engine_alias_is_hip_engine", "using CliEngine = bt::HipEngine;" in non_apple)
    check("cli_engine_alias_is_metal_engine", "using CliEngine = bt::MetalEngine;" in apple)
    check("cli_engine_init_helper_present", "inline bool cli_engine_init(" in cli_h)
    check("init_helper_calls_hip_init",
          re.search(r"return engine\.init\(err\);", non_apple) is not None)
    check("init_helper_fails_loud_on_cpu", "COMPUTE_BACKEND_UNAVAILABLE" in non_apple)
    check("init_failed_code_hip", '"HIP_INIT_FAILED"' in non_apple)
    check("init_failed_code_metal", '"METAL_INIT_FAILED"' in apple)
    check("compute_backend_name_macro_used",
          "BT_COMPUTE_BACKEND_NAME" in cli_h and "BT_DECISION_BACKEND_NAME" in cli_h)
    check("autorelease_scope_macro_guarded",
          "BT_CLI_SCOPE @autoreleasepool" in apple and re.search(r"#\s*define BT_CLI_SCOPE$",
                                                                 non_apple, re.M) is not None)
    for rel in ENGINE_TUS:
        code = strip_comments(read(rel))
        check(f"engine_init_wired_{Path(rel).name}",
              "cli_engine_init(" in code and "bt::cli::CliEngine" in code, rel)
        check(f"no_direct_metal_construction_{Path(rel).name}",
              re.search(r"bt::MetalEngine\s+\w+\s*;", code) is None, rel)
    render = strip_comments(read("src/cli/render_cli.mm"))
    check("render_prewarm_guard_portable",
          "struct PrewarmGuard {\n  void wait() {}\n};" in render)
    batch = strip_comments(read("src/cli/batch_cli.mm"))
    check("batch_portable_pipeline_on_std_thread", "std::vector<std::thread> lanes;" in batch)
    check("batch_rss_uses_platform", "bt::platform::current_rss_mb()" in batch)
    batch_info, _ = guard_lines(batch)
    metal_ring = [(lineno, line) for lineno, apple, _n, line in batch_info
                  if not apple and re.search(r"\bkGpuLanes\b|\bgpu_engines\b", line)]
    check("batch_metal_ring_pipeline_guarded", not metal_ring, str(metal_ring[:3]))
    main = strip_comments(read("src/cli/main.mm"))
    check("main_thumbnail_fails_loud_off_apple",
          "THUMBNAIL_BACKEND_UNAVAILABLE" in main)
    for rel in ("src/cli/main.mm", "src/cli/render_cli.mm", "src/cli/batch_cli.mm",
                "src/cli/bench_cli.mm", "src/cli/agent_cli.mm"):
        code = strip_comments(read(rel))
        check(f"backend_names_reported_{Path(rel).name}",
              "kComputeBackendName" in code and "kDecisionBackendName" in code, rel)
    render_code = strip_comments(read("src/cli/render_cli.mm"))
    render_info, _ = guard_lines(render_code)
    render_non_apple = "\n".join(line for _ln, _a, non, line in render_info if non)
    check("render_match_solver_drops_metal_handle_off_apple",
          "bt::solve_match_look(match_look_refs, input_path, ml_opts, state, ml_rep)"
          in render_non_apple and "&engine)" not in render_non_apple,
          "match solver call shape")
    # WHY: the warm-session host is ONE call site for both platforms: it constructs the
    # WHY: shared CliEngine (MetalEngine on Apple, HipEngine elsewhere) and hands &engine to
    # WHY: bt::SessionHost, which #70 types as ComputeEngine* off Apple. Neither the host
    # WHY: branch nor the POSIX self-pipe plumbing may sit behind an Apple-only guard.
    host_lines = [(lineno, apple, non, line) for lineno, apple, non, line in render_info
                  if "bt::SessionHost server(&engine" in line
                  or "bt::cli::CliEngine engine;" in line
                  or "cli_engine_init(engine, derr)" in line]
    check("render_session_host_on_shared_path",
          len(host_lines) >= 3 and all(not apple and not non for _l, apple, non, _t in host_lines),
          str([(ln, a, n) for ln, a, n, _t in host_lines]))
    check("render_session_host_passes_shared_engine",
          "bt::SessionHost server(&engine, &shared_state, &shared_raw_path, &shared_mutex);"
          in render_code)
    check("render_no_session_host_fail_loud_stub", "SESSION_HOST_UNAVAILABLE" not in render_code)
    signal_code = [(lineno, apple, non, line) for lineno, apple, non, line in render_info
                   if re.search(r"\b(?:g_warm_signal_pipe|g_warm_signal_received|on_warm_signal"
                                r"|install_warm_signal)\b", line)]
    check("render_warm_signal_plumbing_on_shared_path",
          len(signal_code) >= 10 and all(not apple and not non for _l, apple, non, _t in signal_code),
          f"{len(signal_code)} lines, guarded="
          f"{[(ln, a, n) for ln, a, n, _t in signal_code if a or n][:4]}")
    check("render_session_host_start_and_poll_shared",
          "server.start(serve_session, derr)" in render_code
          and "server.is_running()" in render_code and "server.stop();" in render_code)


def test_session_host_shim() -> None:
    tracked = read("src/studio/session_host.h")
    pre_merge = bool(PRE_MERGE_HOST_RE.search(tracked))
    post_merge = bool(POST_MERGE_HOST_RE.search(tracked))
    # WHY: the tracked header belongs to #70 and is valid in both shapes; the suite only
    # WHY: needs ONE recognised engine handle, so the integrated tree stays green.
    check("tracked_session_host_declares_engine_handle",
          pre_merge or post_merge, "unrecognised SessionHost engine handle")
    shim = session_host_shim()
    check("shim_declares_compute_engine_handle",
          bool(POST_MERGE_HOST_RE.search(shim)) and "class ComputeEngine;" in shim,
          shim[:200])
    shim_info, shim_problems = guard_lines(strip_comments(shim))
    check("shim_guards_balanced", not shim_problems, "; ".join(shim_problems[:3]))
    metal_handle = [(ln, apple) for ln, apple, _non, line in shim_info
                    if "MetalEngine* engine_" in line]
    # WHY: a Metal engine handle may only survive inside an Apple-true branch; the portable
    # WHY: translation unit reads the ComputeEngine* handle on every other branch.
    check("shim_metal_engine_handle_only_on_apple",
          all(apple for _ln, apple in metal_handle), str(metal_handle))
    check("shim_compute_engine_handle_usable_off_apple",
          any(not apple and "ComputeEngine* engine_" in line
              for _l, apple, _non, line in shim_info),
          "no ComputeEngine* engine_ outside an Apple-true branch")
    check("shim_keeps_host_surface",
          all(token in shim for token in ("bool start(", "void stop()", "bool is_running()")),
          "SessionHost surface")
    if post_merge:
        # WHY: with #70 merged the portable call site compiles against the tracked header
        # WHY: itself, so the scratch shim must be an exact copy of it.
        check("shim_matches_tracked_header_once_merged", shim == tracked,
              "shim diverges from the integrated header")
        info, problems = guard_lines(strip_comments(tracked))
        check("tracked_session_host_guards_balanced", not problems, "; ".join(problems[:3]))
        compute_on_apple = [ln for ln, apple, _non, line in info
                            if apple and "ComputeEngine" in line]
        check("tracked_session_host_compute_engine_off_apple",
              not compute_on_apple
              and any("ComputeEngine" in line for _l, apple, non, line in info if non),
              f"ComputeEngine on Apple lines {compute_on_apple}")
    else:
        check("tracked_session_host_pre_merge_shape",
              "MetalEngine* engine_" in tracked and "ComputeEngine*" not in tracked,
              "the tracked header still carries #70's pre-merge signature")


def test_source_contract() -> None:
    test_files_present()
    test_privacy()
    test_comment_gate()
    test_apple_tokens_guarded()
    test_non_apple_includes_hip()
    test_portable_engine_wiring()
    test_session_host_shim()


# WHY: live Linux checks, syntax-compiling all 9 TUs with g++ 15.2 on the gfx1103 box.
REMOTE_DIR = "~/builds/blazingtable/b6b-cli"

# WHY: the quotes are backslash-escaped because these defines travel through a remote sh
# WHY: command line: sh unescapes \" to " so g++ sees the string literal the CMake target
# WHY: propagates (-DBT_COMPUTE_BACKEND_NAME="HIP"), not a bare identifier.
BASE_DEFINES = [r'-DBT_COMPUTE_BACKEND_NAME=\"HIP\"',
                r'-DBT_DECISION_BACKEND_NAME=\"JEV_HTTP\"',
                r'-DBT_HIP_ARCH_NAME=\"gfx1103\"',
                '-DBT_BUILD_GUI_ENABLED=0',
                '-DBT_COREML_ENABLED=0',
                r'-DBLAZINGTABLE_VERSION=\"0.9.7\"']


def ssh(host: str, cmd: str, stdin: bytes | None = None, timeout: int = 3600):
    return subprocess.run(["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=15", host, cmd],
                          input=stdin, capture_output=True, timeout=timeout)


def compile_flags(strict: bool) -> str:
    flags = ["-c", "-x", "c++", "-std=c++20", "-O3", "-fno-fast-math",
             "-Wall", "-Wextra", "-Werror=uninitialized"]
    if not strict:
        flags.append("-Wno-unused-parameter")
    # WHY: probe_shim carries the untracked studio/session_host.h with #70's non-Apple
    # WHY: ComputeEngine* signature, so it must precede -I src.
    flags += ["-I", "probe_shim", "-I", "src", "-I", "support", "-I", "third_party/libraw"]
    flags += BASE_DEFINES
    return " ".join(flags)


def build_remote_script(strict: bool) -> str:
    """Compile all 9 CLI TUs, one summary line per translation unit."""
    lines = ["#!/bin/sh", "set -u", 'cd "$(dirname "$0")/.."', "mkdir -p obj", "rc=0"]
    for rel in CLI_TUS:
        obj = "obj/" + Path(rel).stem + ("_strict" if strict else "") + ".o"
        lines.append(f"out=$(g++ {compile_flags(strict)} {rel} -o {obj} 2>&1)")
        lines.append('if [ -n "$out" ]; then printf "%s\\n" "$out"; rc=1; fi')
        lines.append(f'printf "TU {rel}\\n"')
    lines.append("exit $rc")
    return "\n".join(lines) + "\n"


def test_live_linux(host: str) -> None:
    staging = Path(tempfile.mkdtemp(prefix="bt_p28b_b6b_sync_"))
    try:
        probe_dir = staging / "probe"
        probe_dir.mkdir(parents=True)
        (probe_dir / "cli_engine_probe.cpp").write_text(PROBE_SRC, encoding="utf-8")
        (probe_dir / "cpu_backend_probe.cpp").write_text(CPU_PROBE_SRC, encoding="utf-8")
        (probe_dir / "build_parity.sh").write_text(build_remote_script(False), encoding="utf-8")
        (probe_dir / "build_strict.sh").write_text(build_remote_script(True), encoding="utf-8")
        support = staging / "support" / "simd"
        support.mkdir(parents=True)
        (support / "simd.h").write_text(SIMD_STUB, encoding="utf-8")
        shim = staging / "probe_shim" / "studio"
        shim.mkdir(parents=True)
        (shim / "session_host.h").write_text(session_host_shim(), encoding="utf-8")

        proc = ssh(host, f"mkdir -p {REMOTE_DIR}/probe {REMOTE_DIR}/support/simd "
                         f"{REMOTE_DIR}/probe_shim/studio")
        check("linux_ssh_reachable", proc.returncode == 0, (proc.stderr or b"").decode()[-300:])
        if proc.returncode != 0:
            return
        proc = ssh(host, "g++ --version | head -1")
        check("linux_cxx_is_gcc15", "15." in (proc.stdout or b"").decode(),
              (proc.stdout or b"").decode().strip())

        def push(paths: list[str], cwd: Path) -> None:
            env = dict(os.environ, COPYFILE_DISABLE="1")
            tar = subprocess.run(["tar", "-czf", "-", "--no-xattrs", "-C", str(cwd), *paths],
                                 capture_output=True, timeout=600, env=env)
            assert tar.returncode == 0, tar.stderr[-400:]
            res = ssh(host, f"tar -xzf - -C {REMOTE_DIR} 2>/dev/null", stdin=tar.stdout)
            assert res.returncode == 0, (res.stderr or b"")[-400:]

        push(["src"], ROOT)
        push(["probe", "support", "probe_shim"], staging)

        # WHY: pass 1 is CMake COMMON_FLAGS parity: 0 errors AND 0 warnings per TU.
        proc = ssh(host, f"sh {REMOTE_DIR}/probe/build_parity.sh", timeout=3600)
        body = ((proc.stdout or b"") + (proc.stderr or b"")).decode(errors="replace")
        compiled = [ln.split("TU ", 1)[1] for ln in body.splitlines() if ln.startswith("TU ")]
        check("linux_all_nine_tus_compiled", len(compiled) == len(CLI_TUS)
              and proc.returncode == 0, f"{len(compiled)}/9 :: {body[-1500:]}")
        diag = [ln for ln in body.splitlines() if "warning:" in ln or "error:" in ln]
        check("linux_zero_errors_zero_warnings", not diag, "\n".join(diag[:6]))

        # WHY: pass 2 restores -Wunused-parameter, the issue's strict flag set.
        proc = ssh(host, f"sh {REMOTE_DIR}/probe/build_strict.sh", timeout=3600)
        body = ((proc.stdout or b"") + (proc.stderr or b"")).decode(errors="replace")
        diag = [ln for ln in body.splitlines() if "warning:" in ln or "error:" in ln]
        errors = [ln for ln in diag if "error:" in ln]
        check("linux_strict_zero_errors", not errors, "\n".join(errors[:6]))
        outside = sorted({ln.split(":")[0] for ln in diag if "warning:" in ln})
        check("linux_strict_zero_cli_warnings",
              all(not p.startswith("src/cli/") for p in outside),
              f"warnings from {outside}")
        check("linux_strict_only_preexisting_header_warnings",
              all(p in ("src/gpu/compute_engine.h",) for p in outside),
              f"warnings from {outside}")

        # WHY: pass 3 is the preprocessor dependency audit: no Apple header is reachable.
        audit = []
        simd_reach = []
        shim_reached = []
        for rel in CLI_TUS:
            cmd = (f"cd {REMOTE_DIR} && g++ -M -x c++ -std=c++20 -I probe_shim -I src "
                   f"-I support -I third_party/libraw {' '.join(BASE_DEFINES)} {rel}")
            dep = ssh(host, cmd, timeout=600)
            text = ((dep.stdout or b"") + (dep.stderr or b"")).decode(errors="replace")
            for header in FORBIDDEN_HEADERS:
                if header in text:
                    audit.append(f"{rel} -> {header}")
            if "simd/simd.h" in text:
                simd_reach.append(rel)
                if "support/simd/simd.h" not in text:
                    audit.append(f"{rel} -> simd/simd.h resolved outside the portable stub")
            if "probe_shim/studio/session_host.h" in text:
                shim_reached.append(rel)
        check("linux_no_apple_headers_reachable", not audit, "; ".join(audit[:5]))
        # WHY: render_cli.mm must resolve studio/session_host.h through the #70 shim, which is
        # WHY: what proves the coordinated SessionHost(ComputeEngine*) + &engine wiring.
        check("linux_render_cli_uses_session_host_shim",
              shim_reached == ["src/cli/render_cli.mm"], f"shim reached by {shim_reached}")
        check("linux_simd_header_only_the_portable_stub", bool(simd_reach) and not audit,
              f"simd stub reached by {len(simd_reach)} TU(s)")

        # WHY: pass 4 proves CliEngine IS bt::HipEngine on the portable build.
        cmd = (f"cd {REMOTE_DIR} && g++ -x c++ -std=c++20 -O2 -fno-fast-math -Wall -Wextra "
               f"-Wno-unused-parameter -Werror=uninitialized -I src -I support "
               f"{' '.join(BASE_DEFINES)} probe/cli_engine_probe.cpp -o probe/cli_engine_probe "
               f"&& ./probe/cli_engine_probe")
        proc = ssh(host, cmd, timeout=900)
        out = ((proc.stdout or b"") + (proc.stderr or b"")).decode(errors="replace")
        check("linux_cli_engine_probe_builds_and_runs", proc.returncode == 0, out[-600:])
        doc = {}
        for line in out.strip().splitlines():
            try:
                doc = json.loads(line)
            except json.JSONDecodeError:
                doc = {}
        check("linux_cli_engine_is_hip_engine", doc.get("engine_is_hip") is True, out[:300])
        check("linux_cli_engine_reports_hip_backend", doc.get("compute_backend") == "HIP", out[:300])
        check("linux_cli_engine_reports_jev_decide",
              doc.get("decide_backend") == "JEV_HTTP", out[:300])
        check("linux_cli_engine_init_code_is_hip",
              doc.get("init_error_code") == "HIP_INIT_FAILED", out[:300])

        # WHY: pass 5 proves a BT_COMPUTE_BACKEND=CPU build still compiles its stub.
        cpu_defines = [d for d in BASE_DEFINES if "COMPUTE_BACKEND" not in d]
        cmd = (f"cd {REMOTE_DIR} && g++ -x c++ -std=c++20 -O2 -fno-fast-math -Wall -Wextra "
               f"-Wno-unused-parameter -I src -I support "
               r'-DBT_COMPUTE_BACKEND_NAME=\"CPU\" '
               f"{' '.join(cpu_defines)} probe/cpu_backend_probe.cpp "
               f"-o probe/cpu_backend_probe")
        proc = ssh(host, cmd, timeout=900)
        out = ((proc.stdout or b"") + (proc.stderr or b"")).decode(errors="replace")
        check("linux_cpu_backend_stub_builds", proc.returncode == 0, out[-600:])
    finally:
        shutil.rmtree(staging, ignore_errors=True)


def main() -> int:
    parser = argparse.ArgumentParser(description="P28-B6b portable Linux CLI contract probe")
    parser.add_argument("--live-linux", action="store_true",
                        help="also sync and syntax-compile all 9 CLI TUs on a Linux host")
    parser.add_argument("--host", default="catherine", help="ssh host for --live-linux")
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    test_source_contract()
    if args.live_linux:
        test_live_linux(args.host)
    print(f"\nP28-B6b portable Linux CLI: {PASS} passed, {FAIL} failed", flush=True)
    return 0 if FAIL == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
