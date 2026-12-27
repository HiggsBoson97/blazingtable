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
    r"^(?:pragma\s+(?:once|clang|GCC|region|endregion|mark|warning|pack|comment|omp)\b|noqa\b|type:\s*(?:ignore|noqa)|swiftlint:|NOLINT|clang-format)", re.I)
TAG_RE = re.compile(r"^(?:HW|WHY|SAFETY|ABI|EXT)\s*:", re.I)
HUNK_RE = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")
COOKIE_RE = re.compile(r"^#.*coding[:=]\s*[-\w.]+(?:\s*-\*-)?\s*$")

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
        if (token.string.startswith("#!") or (lineno <= 2 and COOKIE_RE.match(token.string))
                or any(start <= lineno <= end for start, end in doc_spans)):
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
    suffix = Path(path.rstrip()).suffix.lower()
    lines = re.split(r"\r\n|\r|\n", text)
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


def unquote_git_path(path: str) -> str:
    """Decode git's C-quoted path representation, including UTF-8 octets."""
    path = path.removesuffix("\t")
    if not path.startswith('"'):
        return path
    if not path.endswith('"'):
        raise ValueError("malformed quoted git path")
    data = bytearray()
    i = 1
    escapes = {"a": 7, "b": 8, "t": 9, "n": 10, "v": 11, "f": 12, "r": 13,
               '"': 34, "\\": 92}
    while i < len(path) - 1:
        c = path[i]
        if c != "\\":
            data.extend(c.encode("utf-8", errors="surrogateescape"))
            i += 1
        elif i + 1 < len(path) - 1 and path[i + 1] in escapes:
            data.append(escapes[path[i + 1]])
            i += 2
        elif i + 3 < len(path) and re.fullmatch(r"[0-7]{3}", path[i + 1:i + 4]):
            data.append(int(path[i + 1:i + 4], 8))
            i += 4
        else:
            raise ValueError("malformed git path escape")
    return data.decode("utf-8", errors="surrogateescape")


def added_lines(base: str, head: str) -> dict[str, set[int]] | None:
    """Map repo-relative paths to added line numbers, failing closed on errors."""
    if not base.strip() or not head.strip():
        return None
    for ref in (base, head):
        probe = subprocess.run(["git", "rev-parse", "--verify", "--quiet", f"{ref}^{{commit}}"],
                               capture_output=True)
        if probe.returncode:
            return None
    proc = subprocess.run(
        ["git", "-c", "core.quotepath=false", "diff", "-U0", "--no-color", "--no-ext-diff",
         "--diff-filter=ACMR", "--text", f"{base}...{head}", "--"], capture_output=True)
    if proc.returncode:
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
                raise ValueError("malformed diff hunk")
            if old_remaining < 0 or new_remaining < 0:
                raise ValueError("invalid diff hunk counts")
            in_hunk = old_remaining != 0 or new_remaining != 0
            continue
        if line.startswith("diff --git "):
            current = None
        elif line.startswith("+++ "):
            target = unquote_git_path(line[4:])
            current = None if target == "/dev/null" else target.removeprefix("b/")
            if current is not None:
                result.setdefault(current, set())
        else:
            match = HUNK_RE.match(line)
            if match:
                old_remaining = int(match.group(2) or "1")
                cursor = int(match.group(3))
                new_remaining = int(match.group(4) or "1")
                in_hunk = old_remaining != 0 or new_remaining != 0
    if in_hunk:
        raise ValueError("truncated diff hunk")
    return result


def collect(diff: dict[str, set[int]], head: str = "HEAD"):
    """Scan committed added lines of every code file in the diff."""
    scanned = 0
    files = 0
    violations: list[tuple[str, int, str]] = []
    for path in sorted(diff):
        if not path.rstrip().lower().endswith(CODE_SUFFIXES):
            continue
        proc = subprocess.run(["git", "show", f"{head}:{path}"], capture_output=True)
        if proc.returncode:
            raise ValueError(f"cannot read {head}:{path} from git")
        files += 1
        added = diff[path]
        scanned += len(added)
        # WHY: Any bare CR can shift subsequent source lines relative to git hunks.
        if re.search(rb"\r(?!\n)", proc.stdout):
            raise ValueError(f"bare CR in {head}:{path} cannot be mapped to git diff lines")
        text = proc.stdout.decode("utf-8")
        for lineno, body in evaluate_file(path, text, added):
            violations.append((path, lineno, body))
    return files, scanned, violations


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Diff-level anti-slop comment gate")
    parser.add_argument("--base", default="origin/main", help="base ref for three-dot diff")
    parser.add_argument("--head", default="HEAD", help="head ref")
    args = parser.parse_args(argv)

    try:
        diff = added_lines(args.base, args.head)
    except (UnicodeDecodeError, ValueError) as exc:
        print(f"COMMENT_GATE FAIL invalid diff: {exc}")
        return 1
    if diff is None:
        print(f"COMMENT_GATE FAIL unresolvable base ref or diff: {args.base!r}")
        return 1

    try:
        files, scanned, violations = collect(diff, args.head)
    except (SyntaxError, tokenize.TokenError, IndentationError, UnicodeDecodeError, ValueError) as exc:
        print(f"COMMENT_GATE FAIL source read or parsing error: {exc}")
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
