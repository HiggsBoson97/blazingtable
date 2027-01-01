#!/usr/bin/env python3
"""Unit tests for the fail-closed CI tier classifier and the diff-level comment gate."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import check_ci_tier  # noqa: E402
import check_comment_gate  # noqa: E402
import run_suites_parallel  # noqa: E402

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


def write_suite(directory: Path, name: str, body: str) -> str:
    """Create a throwaway suite file and return its absolute path."""
    target = directory / name
    target.write_text("import os, sys, time\n" + body, encoding="utf-8")
    return str(target)


def pid_is_alive(pid: int) -> bool:
    """Return True while pid is still running; a zombie already counts as gone."""
    stat = subprocess.run(["ps", "-o", "stat=", "-p", str(pid)], capture_output=True, text=True)
    state = stat.stdout.strip()
    return stat.returncode == 0 and bool(state) and not state.startswith("Z")


class ParallelSuiteRunnerTests(unittest.TestCase):
    """run_suites_parallel.py: LPT order, shard packing, TMPDIR isolation, buffering."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name)

    def planned(self, proc) -> list[str]:
        return [line.split()[-1] for line in proc.stdout.splitlines() if line.startswith("PLAN ")]

    def test_lpt_orders_longest_suite_first(self):
        suites = ["tests/test_p33_m4_pack_scopes.py", "tests/test_p19_track_b_layer_dag.py",
                  "tests/test_new_unknown.py", "bench/test_p2_studio_kernel.py"]
        proc = run_cli(ROOT, "scripts/run_suites_parallel.py", "--dry-run", "--", *suites)
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assertEqual(self.planned(proc),
                         ["tests/test_p19_track_b_layer_dag.py", "bench/test_p2_studio_kernel.py",
                          "tests/test_new_unknown.py", "tests/test_p33_m4_pack_scopes.py"])
        self.assertIn("DRY-RUN 4 suites", proc.stdout)
        self.assertIn("planned 185.8s", proc.stdout)

    def test_unknown_suite_keeps_default_weight(self):
        proc = run_cli(ROOT, "scripts/run_suites_parallel.py", "--dry-run", "--",
                       "tests/test_some_future_suite.py")
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assertEqual(self.planned(proc), ["tests/test_some_future_suite.py"])
        self.assertIn(f"{run_suites_parallel.DEFAULT_SECONDS:.1f}s", proc.stdout)

    def test_four_shards_are_disjoint_complete_deterministic_and_balanced(self):
        suites = run_suites_parallel.read_makefile_variable("PY_SUITES_FAST")
        self.assertGreaterEqual(len(suites), 60)
        seen: list[str] = []
        loads: list[float] = []
        for shard in range(4):
            args = ["--dry-run", "--jobs", "2", "--shard", f"{shard}/4",
                    "--suites-from-makefile", "PY_SUITES_FAST"]
            first = run_cli(ROOT, "scripts/run_suites_parallel.py", *args)
            second = run_cli(ROOT, "scripts/run_suites_parallel.py", *args)
            self.assertEqual(first.returncode, 0, first.stdout + first.stderr)
            plan = self.planned(first)
            self.assertEqual(plan, self.planned(second))
            seen.extend(plan)
            loads.append(sum(run_suites_parallel.suite_weight(path) for path in plan))
        self.assertEqual(len(seen), len(suites))
        self.assertEqual(len(set(seen)), len(suites))
        self.assertEqual(set(seen), set(suites))
        self.assertLess(max(loads) - min(loads), 30.0, loads)

    def test_out_of_range_shard_and_empty_shard_fail(self):
        bad = run_cli(ROOT, "scripts/run_suites_parallel.py", "--dry-run", "--shard", "4/4", "--",
                      "tests/test_ci_and_comment_gate.py")
        self.assertNotEqual(bad.returncode, 0)
        empty = run_cli(ROOT, "scripts/run_suites_parallel.py", "--dry-run", "--shard", "3/4", "--",
                        "tests/test_ci_and_comment_gate.py")
        self.assertNotEqual(empty.returncode, 0)
        self.assertIn("has no suites", empty.stdout + empty.stderr)

    def test_no_suites_is_an_error(self):
        proc = run_cli(ROOT, "scripts/run_suites_parallel.py", "--jobs", "2")
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("no suites", proc.stdout + proc.stderr)

    def test_suites_get_isolated_tmpdirs_cleaned_on_exit(self):
        sink = self.dir / "tmpdirs.txt"
        body = ("sink = os.environ['BT_PROBE_SINK']\n"
                "import tempfile\n"
                "with open(sink, 'a') as fh:\n"
                "    fh.write(os.environ['TMPDIR'] + '|' + tempfile.gettempdir() + '\\n')\n"
                "time.sleep(0.3)\n"
                "open(os.path.join(os.environ['TMPDIR'], 'probe'), 'w').write('x')\n")
        first = write_suite(self.dir, "a_probe_suite.py", body)
        second = write_suite(self.dir, "b_probe_suite.py", body)
        proc = run_cli(ROOT, "scripts/run_suites_parallel.py", "--jobs", "2", "--", first, second,
                       env={"BT_PROBE_SINK": str(sink)})
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        rows = [line.split("|") for line in sink.read_text().splitlines() if line]
        self.assertEqual(len(rows), 2)
        self.assertEqual([row[0] for row in rows], [row[1] for row in rows])
        self.assertNotEqual(rows[0][0], rows[1][0])
        for row in rows:
            self.assertFalse(Path(row[0]).exists(), row[0])

    def test_passing_suite_output_is_buffered_into_one_summary_line(self):
        noisy = write_suite(self.dir, "noisy_suite.py",
                            "for i in range(50): print('noise-%d' % i)\n")
        proc = run_cli(ROOT, "scripts/run_suites_parallel.py", "--jobs", "1", "--", noisy)
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assertNotIn("noise-", proc.stdout)
        self.assertIn("PASS 1/1 suites", proc.stdout)

    def test_failed_suite_output_is_dumped_between_markers(self):
        bad = write_suite(self.dir, "bad_dump_suite.py",
                          "for i in range(5): print('err-line-%d' % i)\n"
                          "print('STDERR-MARKER', file=sys.stderr)\nsys.exit(2)\n")
        proc = run_cli(ROOT, "scripts/run_suites_parallel.py", "--jobs", "1", "--", bad)
        self.assertEqual(proc.returncode, 1, proc.stdout + proc.stderr)
        out = proc.stdout
        block = out[out.index("--- output of " + bad):out.index("--- end " + bad)]
        for i in range(5):
            self.assertIn(f"err-line-{i}", block)
        self.assertIn("STDERR-MARKER", block)
        self.assertIn("FAIL 0/1 suites", out)


    def test_machine_solo_suites_never_share_the_pool(self):
        solo = "tests/test_p29_bilat_perf_parity.py"
        other = "tests/test_ci_and_comment_gate.py"
        self.assertIn(solo, run_suites_parallel.MACHINE_SOLO_SUITES)
        self.assertNotIn(other, run_suites_parallel.MACHINE_SOLO_SUITES)
        self.assertEqual(run_suites_parallel.next_to_start([solo, other], [], 4), solo)
        self.assertIsNone(run_suites_parallel.next_to_start([other], [solo], 4))
        self.assertIsNone(run_suites_parallel.next_to_start([solo], [other], 4))
        self.assertIsNone(run_suites_parallel.next_to_start([other], [other, other, other, other], 4))
        self.assertEqual(run_suites_parallel.next_to_start([other, solo], [other], 4), other)

    def test_solo_gate_is_bare_metal_only_and_keeps_the_free_slots_busy(self):
        solo = "tests/test_p29_bilat_perf_parity.py"
        solo2 = "tests/test_p29c_bilat_15ms.py"
        other = "tests/test_ci_and_comment_gate.py"
        held = "tests/test_p25_survey_reliability.py"
        saved = os.environ.pop("GITHUB_ACTIONS", None)
        try:
            self.assertTrue(run_suites_parallel.solo_gate_active())
            # WHY: a held solo suite must not idle the machine; the next legal suite runs.
            self.assertEqual(run_suites_parallel.next_to_start([solo, other, held], [held], 4), other)
            # WHY: two solo suites still never share the machine.
            self.assertIsNone(run_suites_parallel.next_to_start([solo, solo2], [held], 4))
            os.environ["GITHUB_ACTIONS"] = "true"
            self.assertFalse(run_suites_parallel.solo_gate_active())
            # WHY: GITHUB_ACTIONS relaxes the ms budgets, so CI keeps the pool full and FIFO.
            self.assertEqual(run_suites_parallel.next_to_start([solo, other], [held], 4, solo=False),
                             solo)
        finally:
            os.environ.pop("GITHUB_ACTIONS", None)
            if saved is not None:
                os.environ["GITHUB_ACTIONS"] = saved

    def test_dry_run_reports_the_scheduler_mode_and_keeps_the_shard_plan(self):
        args = ["--dry-run", "--shard", "0/4", "--suites-from-makefile", "PY_SUITES_FAST"]
        bare = run_cli(ROOT, "scripts/run_suites_parallel.py", *args, env={"GITHUB_ACTIONS": ""})
        ci = run_cli(ROOT, "scripts/run_suites_parallel.py", *args, env={"GITHUB_ACTIONS": "true"})
        for proc in (bare, ci):
            self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assertIn("solo-gate=on", bare.stdout)
        self.assertIn("solo-gate=off", ci.stdout)
        self.assertEqual(self.planned(bare), self.planned(ci))

    def test_bogus_ci_suite_jobs_falls_back_to_four_workers(self):
        for value in ("", "  ", "many", "0", "-2"):
            proc = run_cli(ROOT, "scripts/run_suites_parallel.py", "--dry-run", "--",
                           "tests/test_ci_and_comment_gate.py", env={"CI_SUITE_JOBS": value})
            self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
            self.assertIn("(jobs=4", proc.stdout)

    def test_timeout_kills_the_children_the_suite_spawned(self):
        pidfile = self.dir / "child.pid"
        body = ("import subprocess\n"
                "child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(120)'])\n"
                f"open({str(pidfile)!r}, 'w').write(str(child.pid))\n"
                "time.sleep(120)\n")
        slow = write_suite(self.dir, "slow_suite.py", body)
        proc = run_cli(ROOT, "scripts/run_suites_parallel.py", "--jobs", "1", "--timeout", "3",
                       "--", slow)
        self.assertEqual(proc.returncode, 1, proc.stdout + proc.stderr)
        self.assertIn("timeout after 3", proc.stdout)
        pid = int(pidfile.read_text())
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline and pid_is_alive(pid):
            time.sleep(0.1)
        self.assertFalse(pid_is_alive(pid), f"child {pid} survived the suite timeout")

    def test_wall_clock_suites_stay_in_the_solo_set(self):
        # WHY: absolute ms budgets (120 Hz scrub, warm ARW decode) and GPU micro-benchmark
        # WHY: ratios only relax on GITHUB_ACTIONS=true; sharing a bare-metal GPU made
        # WHY: test_p29_zerocopy_libraw and test_p21_120hz_and_ui_wiring flake at --jobs 4.
        for suite in ("tests/test_p18_track_b_color.py",
                      "tests/test_p21_120hz_and_ui_wiring.py",
                      "tests/test_p29_bilat_perf_parity.py",
                      "tests/test_p29_zerocopy_libraw.py"):
            self.assertIn(suite, run_suites_parallel.MACHINE_SOLO_SUITES)

    def test_every_solo_suite_is_wired_into_the_fast_list(self):
        wired = set(run_suites_parallel.read_makefile_variable("PY_SUITES_FAST"))
        missing = sorted(run_suites_parallel.MACHINE_SOLO_SUITES - wired)
        self.assertEqual(missing, [], "MACHINE_SOLO_SUITES names suites outside PY_SUITES_FAST")

    def test_fail_fast_stops_scheduling_and_exits_nonzero(self):
        failing = write_suite(self.dir, "a_fail_suite.py", "print('BOOM-MARKER')\nsys.exit(3)\n")
        passing = write_suite(self.dir, "b_pass_suite.py", "print('never reached')\n")
        proc = run_cli(ROOT, "scripts/run_suites_parallel.py", "--jobs", "1", "--fail-fast", "--",
                       failing, passing)
        self.assertEqual(proc.returncode, 1, proc.stdout + proc.stderr)
        self.assertIn("FAIL", proc.stdout)
        self.assertIn("BOOM-MARKER", proc.stdout)
        self.assertNotIn("never reached", proc.stdout)
        self.assertIn("skipped 1 suite", proc.stdout)


class CIGateWiringTests(unittest.TestCase):
    """The workflows and Makefile must wire the runner and the reused build together."""

    def test_ci_runs_four_shards_over_the_makefile_suite_list(self):
        ci = (ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8")
        self.assertIn("shard: [0, 1, 2, 3, 4]", ci)
        self.assertIn("--shard ${{ matrix.shard }}/5", ci)
        self.assertIn("--fail-fast --suites-from-makefile PY_SUITES_FAST", ci)
        self.assertIn("make check-fast-no-build", (ROOT / ".github/workflows/release.yml").read_text(encoding="utf-8"))
        self.assertIn("make package REUSE_BUILD=1",
                      (ROOT / ".github/workflows/release.yml").read_text(encoding="utf-8"))
        makefile = (ROOT / "Makefile").read_text(encoding="utf-8")
        self.assertIn("for s in $(PY_SUITES_FAST)", makefile)
        self.assertIn("check-fast-no-build: audit native-smoke", makefile)
        self.assertIn("check-fast: build check-fast-no-build", makefile)
        self.assertIn("PACKAGE_BUILD := $(if $(filter 1,$(REUSE_BUILD)),$(BUILD),$(BUILD)-release)", makefile)

if __name__ == "__main__":
    unittest.main()
