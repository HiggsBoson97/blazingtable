#!/usr/bin/env python3
"""Unit tests for the fail-closed CI tier classifier and the diff-level comment gate."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import check_ci_tier  # noqa: E402
import check_comment_gate  # noqa: E402

GIT_ENV = {
    "GIT_AUTHOR_NAME": "CI Test",
    "GIT_AUTHOR_EMAIL": "ci-test@example.invalid",
    "GIT_COMMITTER_NAME": "CI Test",
    "GIT_COMMITTER_EMAIL": "ci-test@example.invalid",
}


def run_git(repo: Path, *args: str) -> str:
    env = dict(os.environ, **GIT_ENV)
    proc = subprocess.run(["git", *args], cwd=repo, capture_output=True, text=True, env=env)
    if proc.returncode != 0:
        raise AssertionError(f"git {' '.join(args)} failed: {proc.stderr}")
    return proc.stdout


def make_repo(root: Path) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    run_git(root, "init", "-q", "-b", "main")
    run_git(root, "config", "commit.gpgsign", "false")
    return root


def commit(repo: Path, files: dict[str, str], message: str) -> None:
    for rel, content in files.items():
        target = repo / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
    run_git(repo, "add", "-A")
    run_git(repo, "commit", "-q", "-m", message)


def run_cli(repo: Path, script: str, *args: str, env: dict[str, str] | None = None):
    full_env = dict(os.environ, **GIT_ENV)
    if env:
        full_env.update(env)
    return subprocess.run([sys.executable, str(ROOT / script), *args],
                          cwd=repo, capture_output=True, text=True, env=full_env)


class TierClassifierTests(unittest.TestCase):
    """Tier classification rules: Tier 0 docs, Tier 1 tooling, Tier 2 fail-closed."""

    def tier_of(self, paths: list[str]) -> int:
        return check_ci_tier.classify_paths(paths)[0]

    def test_tier0_docs_and_metadata_only(self):
        self.assertEqual(self.tier_of(["README.md", "design_system/DESIGN_SYSTEM.md", "LICENSE", ".gitignore"]), 0)
        self.assertEqual(self.tier_of(["AGENTS.md"]), 0)
        self.assertEqual(self.tier_of(["skills/blazingtable/SKILL.md"]), 0)

    def test_tier1_python_tooling_only(self):
        self.assertEqual(self.tier_of(["scripts/check_comment_gate.py"]), 1)
        self.assertEqual(self.tier_of(["tests/test_ci_and_comment_gate.py"]), 1)
        self.assertEqual(self.tier_of(["tools/convert_v090_models.py"]), 2)
        self.assertEqual(self.tier_of(["tests/test_p18_integrated.py"]), 2)
        self.assertEqual(self.tier_of(["scripts/check_repo_parity.py"]), 2)
        self.assertEqual(self.tier_of(["README.md", "scripts/check_ci_tier.py"]), 1)

    def test_tier2_native_build_workflow_and_unknown_paths(self):
        for path in (
            "src/core/types.h",
            "src/app/main.swift",
            "src/metal/p0_fp32_kernels.metal",
            "Makefile",
            "CMakeLists.txt",
            "third_party/libraw/CMakeLists.txt",
            "Formula/blazingtable.rb",
            "install.sh",
            "bench/edit_contract.py",
            ".github/workflows/ci.yml",
            ".github/workflows/release.yml",
            "some/unknown/asset.xyz",
            "",
            "../escape.py",
            "/abs/path.py",
        ):
            self.assertEqual(self.tier_of([path]), 2, path)

    def test_worst_tier_wins_over_the_whole_change_set(self):
        self.assertEqual(self.tier_of(["README.md", "src/core/types.h"]), 2)
        self.assertEqual(self.tier_of(["scripts/check_ci_tier.py", "bench/btio.py"]), 2)

    def test_empty_diff_and_unresolved_base_fail_closed(self):
        self.assertEqual(self.tier_of([]), 2)
        tier, _ = check_ci_tier.classify_change("", "HEAD", "pull_request", None)
        self.assertEqual(tier, 2)

    def test_non_pull_request_event_fails_closed(self):
        tier, _ = check_ci_tier.classify_change("origin/main", "HEAD", "workflow_dispatch", None)
        self.assertEqual(tier, 2)

    def test_explicit_file_list_overrides_git_diff(self):
        tier, report = check_ci_tier.classify_change("", "HEAD", "workflow_dispatch", ["README.md"])
        self.assertEqual(tier, 0)
        self.assertEqual(report, {"README.md": 0})


class CommentGateRuleTests(unittest.TestCase):
    """Comment gate rules: tagged constraints and docs pass, narration is rejected."""

    def test_tagged_and_doc_comments_are_allowed(self):
        allowed = [
            "// HW: calibrated on Apple M-series at 1 ms",
            "// WHY: clamp before blur so edges do not ring",
            "// SAFETY: never NaN on zero-length input",
            "// ABI: C symbol exported to Swift 6",
            "// EXT: matches the documented DNG opcode order",
            "// impossible/ empty range here",
            "/// Public documentation for the op",
            "//! Module-level doc comment",
            "// clang-format off",
            "// NOLINTNEXTLINE(readability-magic-numbers)",
            "// swiftlint:disable force_unwrapping",
            "// see https://example.com/docs for the constraint",
            "//",
        ]
        for line in allowed:
            self.assertEqual(check_comment_gate.evaluate_file("src/x.cpp", line + "\n", {1}), [], line)

    def test_untagged_narrating_c_comments_are_flagged(self):
        for line in ("// increment counter", "// loop through items", "/* iterate over list */"):
            violations = check_comment_gate.evaluate_file("src/x.cpp", line + "\n", {1})
            self.assertEqual(len(violations), 1, line)
            self.assertEqual(violations[0][0], 1)

    def test_doc_block_continuation_is_allowed_and_plain_block_is_not(self):
        doc_block = "/**\n * WHY: clamp keeps FP32 exact\n */\nint x;\n"
        self.assertEqual(check_comment_gate.evaluate_file("src/x.mm", doc_block, {1, 2, 3, 4}), [])
        plain_block = "/*\n * increment counter\n */\n"
        violations = check_comment_gate.evaluate_file("src/x.mm", plain_block, {1, 2, 3})
        self.assertEqual([lineno for lineno, _ in violations], [2])

    def test_python_comments_pragmas_and_docstrings(self):
        clean = (
            '#!/usr/bin/env python3\n'
            '"""Module docstring."""\n'
            "# noqa: E501\n"
            "# type: ignore[attr-defined]\n"
            "# WHY: mirrors the C ABI layout\n"
            "value = 1\n"
        )
        self.assertEqual(check_comment_gate.evaluate_file("scripts/x.py", clean, {1, 2, 3, 4, 5, 6}), [])
        nested = 'def f():\n    """Doc.\n    # not a comment, inside the docstring\n    """\n'
        self.assertEqual(check_comment_gate.evaluate_file("scripts/x.py", nested, {1, 2, 3, 4}), [])
        for line in ("# loop through items", "# increment the counter"):
            violations = check_comment_gate.evaluate_file("scripts/x.py", line + "\n", {1})
            self.assertEqual(len(violations), 1, line)

    def test_python_triple_quotes_inside_strings_do_not_hide_comments(self):
        for text in ("x = \"a'''b\"\n# increment counter\n", "pat = '\"\"\"'\n# increment counter\n"):
            self.assertEqual(check_comment_gate.evaluate_file("scripts/x.py", text, {2}), [(2, "increment counter")])

    def test_shell_comment_rules(self):
        clean = "#!/bin/bash\n# SAFETY: rm only the temp dir\n"
        self.assertEqual(check_comment_gate.evaluate_file("scripts/x.sh", clean, {1, 2}), [])
        violations = check_comment_gate.evaluate_file("scripts/x.sh", "# loop through items\n", {1})
        self.assertEqual(len(violations), 1)

    def test_code_lines_with_urls_regexes_and_strings_are_not_judged(self):
        text = (
            'const char* url = "https://example.com/#frag";\n'
            'auto pat = std::regex("# [a-z]+");\n'
            "counter += 1; // increment counter\n"
        )
        self.assertEqual(check_comment_gate.evaluate_file("src/x.cpp", text, {1, 2, 3}), [])

    def test_only_added_lines_are_reported(self):
        text = "// WHY: legacy tagged comment\n// increment counter\n"
        self.assertEqual(check_comment_gate.evaluate_file("src/x.cpp", text, {1}), [])
        violations = check_comment_gate.evaluate_file("src/x.cpp", text, {2})
        self.assertEqual([lineno for lineno, _ in violations], [2])


@unittest.skipUnless(shutil.which("git"), "git is required for the end-to-end checks")
class EndToEndCliTests(unittest.TestCase):
    """Commit history in a real temporary git repository drives both CLIs."""

    def test_tier_cli_emits_tier_and_github_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = make_repo(Path(tmp) / "repo")
            commit(repo, {"README.md": "# base\n"}, "base")
            run_git(repo, "checkout", "-q", "-b", "feature")
            commit(repo, {"README.md": "# docs\n"}, "docs only")

            out_file = Path(tmp) / "github_output.txt"
            proc = run_cli(repo, "scripts/check_ci_tier.py", "--base", "main",
                           "--event", "pull_request", env={"GITHUB_OUTPUT": str(out_file)})
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertIn("CI_TIER=0", proc.stdout)
            self.assertIn("tier=0", out_file.read_text())

            commit(repo, {"scripts/check_ci_tier.py": "print('ok')\n"}, "tooling only")
            proc = run_cli(repo, "scripts/check_ci_tier.py", "--base", "main", "--event", "pull_request")
            self.assertIn("CI_TIER=1", proc.stdout)

            commit(repo, {"src/core/x.h": "int x;\n"}, "native source")
            proc = run_cli(repo, "scripts/check_ci_tier.py", "--base", "main", "--event", "pull_request")
            self.assertIn("CI_TIER=2", proc.stdout)

            proc = run_cli(repo, "scripts/check_ci_tier.py", "--base", "main", "--event", "workflow_dispatch")
            self.assertIn("CI_TIER=2", proc.stdout)

            proc = run_cli(repo, "scripts/check_ci_tier.py", "--base", "no-such-ref", "--event", "pull_request")
            self.assertIn("CI_TIER=2", proc.stdout)

    def test_comment_gate_unresolvable_base_fails_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = make_repo(Path(tmp))
            commit(repo, {"x.py": "x = 1\n"}, "initial")
            proc = run_cli(repo, "scripts/check_comment_gate.py", "--base", "nonexistent-ref-xyz")
            self.assertEqual(proc.returncode, 1, proc.stdout + proc.stderr)
            self.assertIn("COMMENT_GATE FAIL", proc.stdout)

    def test_comment_gate_cli_passes_tagged_diff_and_fails_narrating_diff(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = make_repo(Path(tmp))
            commit(repo, {"src/x.cpp": "int x = 0;\n"}, "base")
            run_git(repo, "checkout", "-q", "-b", "feature")
            commit(repo, {"src/x.cpp": "// HW: range guard before use\nint x = 0;\n"}, "tagged")

            proc = run_cli(repo, "scripts/check_comment_gate.py", "--base", "main", "--head", "HEAD")
            self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
            self.assertIn("COMMENT_GATE PASS", proc.stdout)

            commit(repo, {"src/x.cpp": "// increment counter\n// HW: range guard before use\nint x = 0;\n"},
                   "narration")
            proc = run_cli(repo, "scripts/check_comment_gate.py", "--base", "main", "--head", "HEAD")
            self.assertEqual(proc.returncode, 1, proc.stdout + proc.stderr)
            self.assertIn("src/x.cpp:1: untagged narrating comment: increment counter", proc.stdout)
            self.assertIn("COMMENT_GATE FAIL", proc.stdout)



class ColdReviewRegressionTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.repo = make_repo(Path(self.tmp.name))
        commit(self.repo, {"src/a.cpp": "void f() {\n}\n", "src/core/x.h": "int x;\n"}, "base")
        run_git(self.repo, "checkout", "-qb", "feature")

    def gate(self, *args):
        return run_cli(self.repo, "scripts/check_comment_gate.py", *args)

    def test_bad_refs(self):
        for base in ("", "nonexistent"):
            with self.subTest(base=base):
                self.assertEqual(self.gate("--base", base).returncode, 1)

    def test_hunk_content(self):
        cases = [("src/a.cpp", "void f() {\n++x;\n// increment counter\n}\n", 3),
                 ("src/new.cpp", "int a;\n++a;\n// increment counter\n", 3),
                 ("src/raw.cpp", 'const char* s = R"(\n++ fake\n)";\n// increment counter\n', 4)]
        commit(self.repo, {p: text for p, text, _ in cases}, "hunks")
        result = self.gate("--base", "main")
        self.assertEqual(result.returncode, 1, result.stdout)
        for path, _, line in cases:
            self.assertIn(f"{path}:{line}:", result.stdout)

    def test_special_paths(self):
        paths = ['src/café.cpp', 'src/a"b.cpp', 'src/q".cpp ', 'src/t.cpp ']
        commit(self.repo, {p: "// increment counter\n" for p in paths}, "paths")
        result = self.gate("--base", "main")
        self.assertEqual(result.returncode, 1, result.stdout)
        for path in paths:
            self.assertIn(f"{path}:1:", result.stdout)

    def test_rename_keeps_source_tier(self):
        (self.repo / "docs").mkdir()
        run_git(self.repo, "mv", "src/core/x.h", "docs/x.md")
        run_git(self.repo, "commit", "-qm", "rename")
        result = run_cli(self.repo, "scripts/check_ci_tier.py", "--base", "main", "--event", "pull_request")
        self.assertIn("CI_TIER=2", result.stdout)

    def test_unsafe_paths(self):
        for p in ("design_system/../src/core/types.h", "scripts/../src/core/foo.txt",
                  "design_system/../../.github/workflows/ci.yml", r"design_system\..\src\x.cpp"):
            with self.subTest(path=p):
                self.assertEqual(check_ci_tier.classify_path(p), 2)

    def test_python_lexer_lines(self):
        for n, char in enumerate(("\u2028", "\f")):
            with self.subTest(char=char):
                path = f"scripts/u{n}.py"
                commit(self.repo, {path: f'x = """a{char}b"""\n# increment counter\n'}, "python")
                result = self.gate("--base", "main")
                self.assertEqual(result.returncode, 1, result.stdout)
                self.assertIn(f"{path}:2:", result.stdout)

    def test_committed_content_not_worktree(self):
        commit(self.repo, {"src/a.cpp": "// increment counter\n"}, "violation")
        (self.repo / "src/a.cpp").write_text("// WHY: clean\n")
        result = self.gate("--base", "main", "--head", "HEAD")
        self.assertEqual(result.returncode, 1, result.stdout)
        self.assertIn("src/a.cpp:1:", result.stdout)

    def test_bare_cr_fails_closed(self):
        commit(self.repo, {"scripts/cr.py": "x=1\r# increment counter\n"}, "bare cr")
        result = self.gate("--base", "main")
        self.assertEqual(result.returncode, 1, result.stdout)
        self.assertIn("bare CR", result.stdout)

    def test_non_utf8_non_code_diff(self):
        (self.repo / "README.md").write_bytes(b"caf\xe9\n")
        run_git(self.repo, "add", "README.md")
        run_git(self.repo, "commit", "-qm", "non utf8")
        run_git(self.repo, "branch", "newbase")
        (self.repo / "README.md").write_text("replacement\n")
        run_git(self.repo, "add", "README.md")
        run_git(self.repo, "commit", "-qm", "replace")
        result = self.gate("--base", "newbase")
        self.assertEqual(result.returncode, 0, result.stdout)

    def test_coding_cookie(self):
        commit(self.repo, {"scripts/cookie.py": "# -*- coding: utf-8 -*-\nx = 1\n"}, "cookie")
        result = self.gate("--base", "main")
        self.assertEqual(result.returncode, 0, result.stdout)

if __name__ == "__main__":
    unittest.main()
