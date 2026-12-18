#!/usr/bin/env python3
"""Structural parity gate for the Blazingtable repository (wired into `make audit`).

Every claim the repo makes about itself is checked against the real artifacts:
the AGENTS.md contract stays lean and indexes every tracked top-level folder,
no tracked Markdown link dangles, the build cannot regress to `-ffast-math`,
the shipped binary carries no workstation path, versions agree everywhere,
and no test file sits outside the Makefile gate.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BUILD = ROOT / "build"
CLI = BUILD / "blazingtable"
APP = BUILD / "Blazingtable.app" / "Contents" / "MacOS" / "Blazingtable"

# Absolute workstation prefixes must never appear in tracked text or binaries.
LOCAL_PATH_NEEDLES = ("/" + "Users/", "/" + "Volumes/")

# TUs whose NaN/Inf guards and FP reassociation must stay IEEE-754 exact.
FP_GUARDED_TUS = {
    "src/core/dng_color.cpp",
    "src/core/camera_profiles.cpp",
    "src/core/lut_loader.cpp",
    "src/silicon/neural_denoise_sr.mm",
}

# Removed/forbidden dependencies that must not come back through the formula.
BANNED_FORMULA_TOKENS = ("libpng", "libraw", "pugixml", "BLAZINGTABLE_BUILD_BENCH")


def git_tracked(pattern: str = "") -> list[str]:
    cmd = ["git", "ls-files", *([pattern] if pattern else [])]
    return subprocess.check_output(cmd, cwd=ROOT).decode().splitlines()


def check(cond: bool, name: str, detail: str = "") -> bool:
    print(f"{'PASS' if cond else 'FAIL'} {name}" + (f":: {detail}" if detail and not cond else ""), flush=True)
    return cond


def fail_collect(failures: list, cond: bool, name: str, detail: str = ""):
    if not check(cond, name, detail):
        failures.append(name)


def project_version() -> str:
    m = re.search(r"project\s*\(\s*blazingtable\s+VERSION\s+([0-9][0-9A-Za-z.\-]*)",
                  (ROOT / "CMakeLists.txt").read_text())
    return m.group(1) if m else ""


def cmake_source() -> str:
    """CMakeLists.txt with comment lines removed, so prose about -ffast-math is not code."""
    return "\n".join(line.split("#", 1)[0] for line in (ROOT / "CMakeLists.txt").read_text().splitlines())


def check_agents_md(failures: list):
    text = (ROOT / "AGENTS.md").read_text()
    lines = text.splitlines()
    fail_collect(failures, len(lines) <= 80, "agents_md_line_limit", f"{len(lines)} lines (limit 80)")

    top_dirs = sorted({p.split("/")[0] + "/" for p in git_tracked() if "/" in p})
    missing = [d for d in top_dirs if d not in text]
    fail_collect(failures, not missing, "agents_md_indexes_top_level_dirs",
                 "not indexed: " + ", ".join(missing))


def check_session_recap(failures: list):
    p = ROOT / "session-recap.md"
    fail_collect(failures, p.is_file() and len(p.read_text().strip()) > 0, "session_recap_present",
                 "session-recap.md missing or empty")


def check_markdown_links(failures: list):
    broken = []
    for rel in git_tracked("*.md"):
        text = (ROOT / rel).read_text(encoding="utf-8", errors="replace")
        for m in re.finditer(r"\[[^\]]*\]\(([^)]+)\)", text):
            target = m.group(1).strip()
            if target.startswith(("http://", "https://", "mailto:", "#")):
                continue
            path = target.split("#", 1)[0]
            if not path:
                continue
            resolved = (ROOT / rel).parent / path
            if not resolved.exists():
                broken.append(f"{rel}:{text[:m.start()].count(chr(10)) + 1} -> {target}")
    fail_collect(failures, not broken, "markdown_links_resolve", "; ".join(broken))


def check_gitignore(failures: list):
    entries = {line.strip().rstrip("/") for line in (ROOT / ".gitignore").read_text().splitlines()}
    missing = [e for e in (".empryo", ".codegraph", "studio-store") if e not in entries]
    fail_collect(failures, not missing, "gitignore_local_state", "missing: " + ", ".join(missing))


def check_binary_privacy(failures: list):
    for label, bin_path in (("cli", CLI), ("app", APP)):
        if not bin_path.is_file():
            fail_collect(failures, False, f"binary_privacy_{label}", f"{bin_path} not built (run make build)")
            continue
        raw = subprocess.check_output(["strings", "-a", str(bin_path)])
        hits = [line for line in raw.decode(errors="replace").splitlines()
                if any(n in line for n in LOCAL_PATH_NEEDLES)]
        fail_collect(failures, not hits, f"binary_privacy_{label}",
                     f"{len(hits)} path-leaking strings, e.g. {hits[:2]}")


def check_no_fast_math(failures: list):
    cmake = cmake_source()
    flags = re.findall(r'''(?:^|[\s"'(-])(-ffast-math|-Ofast)(?=[\s"';)]|$)''', cmake, re.M)
    fail_collect(failures, not flags, "cmake_no_global_fast_math", f"found {flags}")
    fail_collect(failures, "-fno-fast-math" in cmake, "cmake_pins_no_fast_math",
                 "COMMON_FLAGS no longer pins -fno-fast-math")

    guarded = set()
    for block in re.finditer(r"set_source_files_properties\s*\((.*?)\)", cmake, re.S):
        body = block.group(1)
        if '"-fno-fast-math"' not in body:
            continue
        head = body.split("PROPERTIES", 1)[0]
        for token in head.split():
            if token.endswith((".cpp", ".mm")):
                guarded.add(token.strip('"'))
    missing = sorted(FP_GUARDED_TUS - guarded)
    fail_collect(failures, not missing, "cmake_fp_guarded_tus", "missing -fno-fast-math: " + ", ".join(missing))


def check_version_parity(failures: list):
    version = project_version()
    fail_collect(failures, bool(version), "project_version_readable", "CMakeLists.txt has no VERSION")
    if not version:
        return
    vh = (ROOT / "src/core/version.h").read_text()
    fail_collect(failures, f'"{version}"' in vh, "version_h_matches_cmake", f"version.h != {version}")
    readme = (ROOT / "README.md").read_text()
    fail_collect(failures, f"`{version}`" in readme, "readme_matches_cmake", f"README.md != {version}")
    skill = (ROOT / "skills/blazingtable/SKILL.md").read_text()
    fail_collect(failures, re.search(rf"^version:\s*{re.escape(version)}\s*$", skill, re.M) is not None,
                 "skill_matches_cmake", f"SKILL.md != {version}")
    formula = (ROOT / "Formula/blazingtable.rb").read_text()
    fail_collect(failures, f"v{version}.tar.gz" in formula, "formula_matches_cmake",
                 f"Formula url != v{version}.tar.gz")


def check_formula_and_ci(failures: list):
    formula = (ROOT / "Formula/blazingtable.rb").read_text()
    for token in BANNED_FORMULA_TOKENS:
        fail_collect(failures, token not in formula, f"formula_no_{token.lower()}", f"formula mentions {token}")
    fail_collect(failures, "blazingtable-cli" not in formula, "formula_uses_one_binary",
                 "formula still calls blazingtable-cli")
    fail_collect(failures, 'shell_output("#{bin}/blazingtable"' in formula,
                 "formula_tests_binary", "formula test does not invoke the blazingtable binary")

    ci = ROOT / ".github/workflows/ci.yml"
    fail_collect(failures, ci.is_file(), "ci_workflow_present", "missing .github/workflows/ci.yml")
    release = (ROOT / ".github/workflows/release.yml").read_text()
    banned = [t for t in ("libraw", "pugixml", "libpng") if re.search(rf"brew install[^\n]*\b{t}\b", release)]
    fail_collect(failures, not banned, "release_workflow_no_banned_deps", f"brew installs {banned}")


def check_license(failures: list):
    text = (ROOT / "LICENSE").read_text()
    fail_collect(failures, "GNU GENERAL PUBLIC LICENSE" in text and "Version 3, 29 June 2007" in text
                 and len(text.splitlines()) >= 500, "license_is_full_gpl3",
                 f"{len(text.splitlines())} lines")


def check_test_wiring(failures: list):
    wired = set(re.findall(r"(?:tests|bench)/[A-Za-z0-9_]+\.py", (ROOT / "Makefile").read_text()))
    on_disk = {p for p in git_tracked() if re.fullmatch(r"(tests|bench)/test_[A-Za-z0-9_]+\.py", p)}
    on_disk.add("bench/edit_contract.py")
    orphans = sorted(on_disk - wired)
    fail_collect(failures, not orphans, "tests_wired_in_makefile", "unwired: " + ", ".join(orphans))


def check_schema_backends(failures: list):
    if not CLI.is_file():
        fail_collect(failures, False, "schema_backend_enum", f"{CLI} not built (run make build)")
        return
    expected = {"libraw", "ciraw", "imageio-rgb"}
    for name, args in (("grade", ["schema", "grade"]), ("edit_spec", ["schema", "edit-spec"])):
        p = subprocess.run([str(CLI), *args], capture_output=True, text=True, timeout=60)
        if p.returncode != 0:
            fail_collect(failures, False, f"schema_{name}_backend_enum", p.stderr.strip())
            continue
        doc = json.loads(p.stdout)
        src = doc.get("properties", {}).get("source", {})
        props = src.get("properties") if "properties" in src else src
        enum = set(props.get("backend", {}).get("enum", []))
        fail_collect(failures, enum == expected, f"schema_{name}_backend_enum", f"enum={sorted(enum)}")


def main() -> int:
    failures: list[str] = []
    check_agents_md(failures)
    check_session_recap(failures)
    check_markdown_links(failures)
    check_gitignore(failures)
    check_no_fast_math(failures)
    check_version_parity(failures)
    check_formula_and_ci(failures)
    check_license(failures)
    check_test_wiring(failures)
    check_binary_privacy(failures)
    check_schema_backends(failures)
    print(f"REPO_PARITY failures={len(failures)}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
