#!/usr/bin/env python3
"""Fail-closed change-tier classifier for the Smart Adaptive Hybrid CI gate.

Tier 0 — docs/metadata only: Markdown, LICENSE, .gitignore, design_system/**.
Tier 1 — build-independent Python allowlist and tooling text files.
Tier 2 — fail-closed default: everything else (src/**, third_party/**,
         bench/**, Formula/**, install.sh, Makefile, CMakeLists.txt,
         .github/workflows/**, unknown or ambiguous paths, an empty diff,
         an unresolvable base ref, or any non pull_request event such as
         workflow_dispatch).

Usage:
    python3 scripts/check_ci_tier.py --base origin/main --event pull_request

Emits `tier=<0|1|2>` to $GITHUB_OUTPUT when that variable is set and prints a
per-path report.
"""
from __future__ import annotations

import argparse
import os
import posixpath
import subprocess
import sys

TIER0_NAMES = {"LICENSE", ".gitignore"}
TIER0_PREFIXES = ("design_system/",)
TIER1_PREFIXES = ("scripts/", "tests/", "tools/")
TIER1_PY_ALLOWLIST = {"scripts/check_ci_tier.py", "scripts/check_comment_gate.py",
                      "tests/test_ci_and_comment_gate.py"}

TIER0, TIER1, TIER2 = 0, 1, 2


def classify_path(path: str) -> int:
    """Return the tier (0, 1 or 2) implied by a single repo-relative path."""
    p = path.replace("\\", "/")
    while p.startswith("./"):
        p = p[2:]
    if (not p or "\0" in p or p.startswith("/") or ".." in p.split("/")
            or posixpath.normpath(p) == ".." or posixpath.normpath(p).startswith("../")):
        return TIER2
    if p.endswith(".md") or p in TIER0_NAMES or p.startswith(TIER0_PREFIXES):
        return TIER0
    if p in TIER1_PY_ALLOWLIST or (p.startswith(TIER1_PREFIXES) and p.endswith(".txt")):
        return TIER1
    return TIER2


def classify_paths(paths: list[str]) -> tuple[int, dict[str, int]]:
    """Classify a whole change set; the worst tier wins and an empty diff is Tier 2."""
    if not paths:
        return TIER2, {"(empty diff)": TIER2}
    report: dict[str, int] = {}
    tier = TIER0
    for raw in paths:
        t = classify_path(raw)
        report[raw] = t
        tier = max(tier, t)
    return tier, report


def changed_paths(base: str, head: str) -> list[str] | None:
    """Paths changed between the merge-base of base and head, or None when unresolvable."""
    if not base:
        return None
    probe = subprocess.run(
        ["git", "rev-parse", "--verify", "--quiet", f"{base}^{{commit}}"],
        capture_output=True, text=True)
    if probe.returncode != 0:
        return None
    diff = subprocess.run(
        ["git", "diff", "--name-only", "-z", "--no-renames", "--no-ext-diff", f"{base}...{head}", "--"],
        capture_output=True)
    if diff.returncode != 0:
        return None
    return [os.fsdecode(path) for path in diff.stdout.split(b"\0") if path]


def classify_change(base: str, head: str, event: str,
                    paths: list[str] | None = None) -> tuple[int, dict[str, int]]:
    """Resolve the change tier from an explicit path list, a git diff or fail closed."""
    if paths is not None:
        return classify_paths(paths)
    if event != "pull_request":
        return TIER2, {f"(event {event or 'unknown'})": TIER2}
    changed = changed_paths(base, head)
    if changed is None:
        return TIER2, {"(unresolved base ref)": TIER2}
    return classify_paths(changed)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Fail-closed CI change-tier classifier")
    parser.add_argument("--base", default="", help="base ref, e.g. origin/main")
    parser.add_argument("--head", default="HEAD", help="head ref")
    parser.add_argument("--event", default="pull_request", help="github.event_name")
    parser.add_argument("--files", nargs="*", default=None,
                        help="explicit path list instead of a git diff")
    args = parser.parse_args(argv)

    tier, report = classify_change(args.base, args.head, args.event, args.files)
    print(f"CI_TIER={tier}")
    for path in sorted(report):
        print(f"  tier{report[path]} {path}")
    out = os.environ.get("GITHUB_OUTPUT")
    if out:
        with open(out, "a", encoding="utf-8") as fh:
            fh.write(f"tier={tier}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
