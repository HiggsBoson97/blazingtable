#!/usr/bin/env python3
"""Diff-level anti-slop comment gate for Blazingtable (pure Python stdlib).

Scans only ADDED lines of `git diff -U0 <base>...HEAD` for source files
(.c .cc .cpp .h .hpp .m .mm .metal .swift .py .sh) and rejects untagged
narrating comments such as `// increment counter` or `# loop through items`.

Allowed comment forms:
  * directives and pragmas — `#!`, `#pragma`, `# noqa`, `# type: ignore`,
    `// swiftlint:…`, `// NOLINT…`, `// clang-format…`
  * documentation comments — `///…`, `/** … */`, `//!…`, Python docstrings
  * tagged external constraints — `HW:`, `WHY:`, `SAFETY:`, `ABI:`, `EXT:`,
    `impossible/` (case-insensitive prefix after the comment marker)
  * reference comments carrying an `http://` or `https://` URL

Only lines whose first non-whitespace token is a comment marker are inspected,
so string literals, regexes, inline trailing comments and URLs inside code can
never trigger a false positive. The rule is uniform across every matched file,
tests included.
"""
from __future__ import annotations

import argparse
import ast
import io
import tokenize
import re
import subprocess
import sys
from pathlib import Path

CODE_SUFFIXES = (".c", ".cc", ".cpp", ".h", ".hpp", ".m", ".mm",
                 ".metal", ".swift", ".py", ".sh")
C_LIKE = {".c", ".cc", ".cpp", ".h", ".hpp", ".m", ".mm", ".metal", ".swift"}

DIRECTIVE_RE = re.compile(
    r"^(?:pragma\b|noqa\b|type:\s*(?:ignore|noqa)|swiftlint:|NOLINT|clang-format)", re.I)
TAG_RE = re.compile(r"^(?:HW|WHY|SAFETY|ABI|EXT)\s*:", re.I)
HUNK_RE = re.compile(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,\d+)? @@")

FIX_HINT = ("tag the constraint with WHY:/HW:/SAFETY:/ABI:/EXT: or impossible/, "
            "turn it into a doc comment (///, /** */, //!, docstring), or delete it")


def is_allowed(kind: str, body: str) -> bool:
    """Return True when a comment body is a doc comment, directive or tagged constraint."""
    text = body.strip()
    if not text or kind == "doc":
        return True
    if "http://" in text or "https://" in text:
        return True
    if DIRECTIVE_RE.match(text) or TAG_RE.match(text):
        return True
    return text.lower().startswith("impossible/")


def scan_c_like(lines: list[str]):
    """Yield (line_no, kind, body) for every pure comment line in a C-like file."""
    block = None
    for lineno, line in enumerate(lines, 1):
        stripped = line.strip()
        if block is not None:
            end = stripped.find("*/")
            body = stripped if end < 0 else stripped[:end]
            if end < 0 or not stripped[end + 2:].strip():
                yield lineno, block, body
            if end >= 0:
                block = None
            continue
        if not stripped:
            continue
        if stripped.startswith("//"):
            doc = stripped.startswith("///") or stripped.startswith("//!")
            yield lineno, ("doc" if doc else "comment"), stripped[(3 if doc else 2):]
            continue
        if stripped.startswith("/*"):
            doc = stripped.startswith("/**") or stripped.startswith("/*!")
            rest = stripped[(3 if doc else 2):]
            end = rest.find("*/")
            body = rest if end < 0 else rest[:end]
            tail = "" if end < 0 else rest[end + 2:].strip()
            if end < 0 or not tail:
                yield lineno, ("doc" if doc else "comment"), body
            if end < 0:
                block = "doc" if doc else "comment"
            continue


def scan_py(lines: list[str]):
    """Yield (line_no, kind, body) for `#` comments and docstring lines in Python."""
    text = "\n".join(lines) + "\n"
    tree = ast.parse(text)
    doc_spans = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)) and node.body:
            first = node.body[0]
            if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant) and isinstance(first.value.value, str):
                doc_spans.append((first.lineno, first.end_lineno))
    for token in tokenize.generate_tokens(io.StringIO(text).readline):
        if token.type != tokenize.COMMENT:
            continue
        lineno, col = token.start
        if lines[lineno - 1][:col].strip():
            continue
        if token.string.startswith("#!") or any(start <= lineno <= end for start, end in doc_spans):
            yield lineno, "doc", ""
        else:
            yield lineno, "comment", token.string.lstrip("#")


def scan_sh(lines: list[str]):
    """Yield (line_no, kind, body) for pure `#` comment lines in a shell script."""
    for lineno, line in enumerate(lines, 1):
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.startswith("#!"):
            yield lineno, "doc", ""
            continue
        if stripped.startswith("#"):
            yield lineno, "comment", stripped.lstrip("#")


def comment_lines(path: str, text: str):
    """Yield comment entries for a source file based on its suffix."""
    suffix = Path(path).suffix
    lines = text.splitlines()
    if suffix in C_LIKE:
        return scan_c_like(lines)
    if suffix == ".py":
        return scan_py(lines)
    if suffix == ".sh":
        return scan_sh(lines)
    return ()


def evaluate_file(path: str, text: str, added: set[int]) -> list[tuple[int, str]]:
    """Return [(line_no, body)] for untagged narrating comments on added lines."""
    violations = []
    for lineno, kind, body in comment_lines(path, text):
        if lineno in added and not is_allowed(kind, body):
            violations.append((lineno, body.strip()))
    return violations


def added_lines(base: str, head: str) -> dict[str, set[int]] | None:
    """Map repo-relative path -> added line numbers, or None when the diff fails."""
    proc = subprocess.run(
        ["git", "diff", "-U0", "--no-color", "--no-ext-diff", "--diff-filter=ACMR",
         f"{base}...{head}", "--"],
        capture_output=True, text=True)
    if proc.returncode != 0:
        return None
    result: dict[str, set[int]] = {}
    current = None
    cursor = 0
    for line in proc.stdout.splitlines():
        if line.startswith("+++ "):
            target = line[4:].strip()
            if target == "/dev/null":
                current = None
            else:
                current = target[2:] if target.startswith("b/") else target
                result.setdefault(current, set())
            continue
        match = HUNK_RE.match(line)
        if match:
            cursor = int(match.group(1))
            continue
        if current is not None and line.startswith("+") and not line.startswith("+++"):
            result[current].add(cursor)
            cursor += 1
    return result


def collect(diff: dict[str, set[int]]):
    """Scan the added lines of every code file in the diff."""
    scanned = 0
    files = 0
    violations: list[tuple[str, int, str]] = []
    for path in sorted(diff):
        if not path.endswith(CODE_SUFFIXES):
            continue
        target = Path(path)
        if not target.is_file():
            continue
        files += 1
        added = diff[path]
        scanned += len(added)
        text = target.read_text(encoding="utf-8", errors="replace")
        for lineno, body in evaluate_file(path, text, added):
            violations.append((path, lineno, body))
    return files, scanned, violations


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Diff-level anti-slop comment gate")
    parser.add_argument("--base", default="origin/main", help="base ref for three-dot diff")
    parser.add_argument("--head", default="HEAD", help="head ref")
    args = parser.parse_args(argv)

    diff = added_lines(args.base, args.head)
    if diff is None:
        print(f"COMMENT_GATE FAIL unresolvable base ref or diff: {args.base!r}")
        return 1

    try:
        files, scanned, violations = collect(diff)
    except (SyntaxError, tokenize.TokenError, IndentationError) as exc:
        print(f"COMMENT_GATE FAIL Python parsing error: {exc}")
        return 1
    for path, lineno, body in violations:
        print(f"{path}:{lineno}: untagged narrating comment: {body}")
    if violations:
        print(f"COMMENT_GATE FAIL files={files} added_lines={scanned} violations={len(violations)}")
        print(f"hint: {FIX_HINT}")
        return 1
    print(f"COMMENT_GATE PASS files={files} added_lines={scanned} violations=0")
    return 0


if __name__ == "__main__":
    sys.exit(main())
