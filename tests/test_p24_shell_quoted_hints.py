#!/usr/bin/env python3
"""P24-3 — POSIX shell quoting of the display-only install hints in model_manager.mm.

CI-safe (no network, no MLX venv, no weights). Covers:
  * clean paths stay crisp: install_cmd and venv_bootstrap_cmd carry no quotes;
  * hostile tokens (spaces, $HOME, $(...), single quotes, backticks, semicolons) are POSIX
    single-quoted, round-trip through shlex.split, and never expand or execute when echoed
    by a real /bin/sh;
  * the bootstrap hint executed under /bin/sh reaches each stub with literal argv and no
    injected side effect;
  * subprocess execution stays argv-only and banned models or workstation paths stay absent.
"""
from __future__ import annotations

import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODEL_MANAGER_MM = ROOT / "src" / "silicon" / "model_manager.mm"
MODELS_CLI_MM = ROOT / "src" / "cli" / "models_cli.mm"
SAFE_RE = re.compile(r"^[A-Za-z0-9_./:=+-]+$")
PACKAGES = ["mlx", "mlx-vlm", "transformers", "pillow", "numpy", "torch", "torchvision"]
HOSTILE = [
    "mo dels",
    "$HOME/models",
    "$(touch BT_PWNED_SUBST)",
    "it's a dir",
    "back`touch BT_PWNED_TICK`tick",
    "semi; touch BT_PWNED_SEMI; echo hi",
    "amp & touch BT_PWNED_AMP | cat",
    "newline\nBT_PWNED_NL",
]

PASS, FAIL = 0, 0


def check(name: str, ok: bool, detail: str = "") -> None:
    global PASS, FAIL
    if ok:
        PASS += 1
        print(f"[PASS] {name}" + (f": {detail}" if detail else ""), flush=True)
    else:
        FAIL += 1
        print(f"[FAIL] {name}" + (f": {detail}" if detail else ""), flush=True)


def py_shell_quote(token: str) -> str:
    if not token:
        return "''"
    if SAFE_RE.fullmatch(token):
        return token
    return "'" + token.replace("'", "'\\''") + "'"


def clean_env(home: Path, **extra: str) -> dict[str, str]:
    env = {
        "PATH": "/usr/bin:/bin:/usr/sbin:/sbin",
        "HOME": str(home),
        "TMPDIR": str(home),
    }
    env.update(extra)
    return env


class Harness:
    def __init__(self, binary: Path):
        self.binary = binary

    def dry_run(self, args: list[str], env: dict[str, str]):
        proc = subprocess.run([str(self.binary), *args], capture_output=True, text=True,
                              env=env, timeout=120)
        try:
            payload = json.loads(proc.stdout)
        except Exception:
            payload = None
        return proc.returncode, payload, proc.stdout, proc.stderr


def build_harness(tmp: Path) -> Path | None:
    clang = shutil.which("clang++")
    check("clangxx_available", clang is not None)
    if clang is None:
        return None
    main_src = tmp / "harness_main.mm"
    main_src.write_text(
        "#include \"cli/cli.h\"\n"
        "\n"
        "int main(int argc, char** argv) { return bt::cli::run_models_cli(argc - 1, argv + 1); }\n",
        encoding="utf-8")
    binary = tmp / "bt_hints_harness"
    cmd = [clang, "-std=c++17", "-O2", "-fno-fast-math", "-fobjc-arc", "-Wall", "-Wextra",
           "-Wno-unused-parameter", "-I", str(ROOT / "src"), str(main_src),
           str(MODEL_MANAGER_MM), str(MODELS_CLI_MM), "-o", str(binary), "-framework", "Foundation"]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    warnings = [line for line in (proc.stderr or "").splitlines() if "warning:" in line]
    check("hints_harness_compiles", proc.returncode == 0 and not warnings,
          (proc.stderr or "")[-400:] if proc.returncode != 0 else "; ".join(warnings[:3]))
    return binary if proc.returncode == 0 else None


def sh_printf(quoted: str, env: dict[str, str], cwd: Path) -> str:
    proc = subprocess.run(["/bin/sh", "-c", "printf %s " + quoted], capture_output=True,
                          text=True, env=env, cwd=str(cwd), timeout=30)
    return proc.stdout


def pwned_files(root: Path) -> list[str]:
    hits = []
    for path in root.rglob("BT_PWNED*"):
        hits.append(str(path))
    return hits


def test_static_contract() -> None:
    manager = MODEL_MANAGER_MM.read_text(encoding="utf-8")
    check("helper_declared", "static std::string shell_quote(const std::string& s)" in manager)
    check("helper_empty_quotes", "return \"''\";" in manager)
    check("helper_single_quote_escape", 'out += "' + "'\\\\''" + '";' in manager)
    check("helper_keeps_safe_tokens", "c == '=' || c == '+' || c == '-'" in manager
          and "c == '_' || c == '.' || c == '/' || c == ':'" in manager)
    check("install_cmd_quotes_model_filter", "shell_quote(model_filter)" in manager)
    check("install_cmd_quotes_dir_override", "shell_quote(options.dir_override)" in manager)
    check("bootstrap_cmd_quotes_venv_dir", "shell_quote(report.mlx_venv_dir)" in manager)
    check("bootstrap_cmd_quotes_venv_python", "shell_quote(venv_python)" in manager)
    check("bootstrap_cmd_quotes_packages", "shell_quote(pkg)" in manager)
    check("probe_hint_quotes_interpreter", "shell_quote(python) + \" -m pip install" in manager)
    check("not_installed_hint_quotes_model", "shell_quote(model_id)" in manager)
    check("nstask_arguments_stay_array", "task.arguments = ns_args;" in manager
          and "executableURL" in manager)
    needles = ["system(", "popen(", "/bin/sh", "sh -c", "bash -c", "os.system", "launchPath"]
    hits = [needle for needle in needles if needle in manager]
    check("no_shell_string_invocation", not hits, ", ".join(hits))
    digests = re.findall(r'"([0-9a-f]{64})"', manager)
    check("pinned_digests_intact", len(set(digests)) >= 7, str(len(set(digests))))
    banned = ["Depth " + "Anything", "CL" + "IP", "LFM" + "3-1.7B"]
    check("no_banned_models", not [n for n in banned if n in manager])
    path_needles = ["/" + "Users/", "/" + "Volumes/"]
    check("no_absolute_workstation_paths",
          not [n for n in path_needles if n in manager or n in MODELS_CLI_MM.read_text(encoding="utf-8")])
    check("no_fast_math_in_manager", "-ffast-math" not in manager)


def test_clean_path(harness: Harness, tmp: Path) -> None:
    home = tmp / "clean-home"
    home.mkdir(parents=True, exist_ok=True)
    env = clean_env(home)
    models_dir = tmp / "clean" / "models"
    rc, payload, out, err = harness.dry_run(
        ["models", "install", "--model", "hs-decide-1-flash", "--dir", str(models_dir),
         "--dry-run", "--json"], env)
    check("clean_dry_run_ok", rc == 0 and payload is not None, (out + err)[:200])
    if payload is None:
        return
    install_cmd = payload.get("install_cmd", "")
    bootstrap_cmd = payload.get("venv_bootstrap_cmd", "")
    venv_dir = payload.get("mlx_venv_dir", "")
    check("clean_install_cmd",
          install_cmd == "blazingtable models install --model hs-decide-1-flash --dir " +
          str(models_dir) + " --dry-run", install_cmd)
    check("clean_install_cmd_unquoted", "'" not in install_cmd and '"' not in install_cmd)
    expected_boot = ("python3 -m venv " + venv_dir + " && " + venv_dir +
                     "/bin/python -m pip install " + " ".join(PACKAGES))
    check("clean_bootstrap_cmd", bootstrap_cmd == expected_boot, bootstrap_cmd)
    check("clean_bootstrap_cmd_unquoted", "'" not in bootstrap_cmd and '"' not in bootstrap_cmd)
    check("clean_bootstrap_shlex_round_trip",
          shlex.split(bootstrap_cmd) ==
          ["python3", "-m", "venv", venv_dir, "&&", venv_dir + "/bin/python",
           "-m", "pip", "install", *PACKAGES], bootstrap_cmd)


def test_hostile_tokens(harness: Harness, tmp: Path) -> None:
    home = tmp / "hostile-home"
    home.mkdir(parents=True, exist_ok=True)
    work = tmp / "hostile"
    work.mkdir(parents=True, exist_ok=True)
    base_env = clean_env(home)
    for idx, token in enumerate(HOSTILE):
        tag = f"tok{idx}"
        dir_token = str(work / tag / token)
        models_dir = str(work / tag / "models")

        rc, payload, out, err = harness.dry_run(
            ["models", "install", "--model", "hs-decide-1-flash", "--dir", dir_token,
             "--dry-run", "--json"], base_env)
        check(f"{tag}_dir_dry_run_ok", rc == 0 and payload is not None, (out + err)[:200])
        if payload is None:
            continue
        install_cmd = payload.get("install_cmd", "")
        quoted_dir = py_shell_quote(dir_token)
        check(f"{tag}_install_cmd_quoted",
              install_cmd == "blazingtable models install --model hs-decide-1-flash --dir " +
              quoted_dir + " --dry-run", install_cmd)
        check(f"{tag}_install_cmd_shlex_round_trip",
              shlex.split(install_cmd) ==
              ["blazingtable", "models", "install", "--model", "hs-decide-1-flash",
               "--dir", dir_token, "--dry-run"], install_cmd)
        check(f"{tag}_dir_echo_literal", sh_printf(quoted_dir, base_env, work) == dir_token)

        env_venv = clean_env(home, BLAZINGTABLE_MLX_VENV=dir_token)
        rc2, payload2, out2, err2 = harness.dry_run(
            ["models", "install", "--model", "hs-decide-1-flash", "--dir", models_dir,
             "--dry-run", "--json"], env_venv)
        check(f"{tag}_venv_dry_run_ok", rc2 == 0 and payload2 is not None, (out2 + err2)[:200])
        if payload2 is None:
            continue
        bootstrap_cmd = payload2.get("venv_bootstrap_cmd", "")
        venv_py = dir_token + "/bin/python"
        expected_boot = ("python3 -m venv " + py_shell_quote(dir_token) + " && " +
                         py_shell_quote(venv_py) + " -m pip install " + " ".join(PACKAGES))
        check(f"{tag}_bootstrap_cmd_quoted", bootstrap_cmd == expected_boot, bootstrap_cmd)
        check(f"{tag}_bootstrap_shlex_round_trip",
              shlex.split(bootstrap_cmd) ==
              ["python3", "-m", "venv", dir_token, "&&", venv_py, "-m", "pip", "install",
               *PACKAGES], bootstrap_cmd)
        check(f"{tag}_venv_echo_literal",
              sh_printf(py_shell_quote(venv_py), base_env, work) == venv_py)
        check(f"{tag}_no_substitution_side_effect", not pwned_files(tmp), str(pwned_files(tmp)))


def test_bootstrap_hint_executes_literally(harness: Harness, tmp: Path) -> None:
    home = tmp / "exec-home"
    home.mkdir(parents=True, exist_ok=True)
    stub_bin = tmp / "stub-bin"
    stub_bin.mkdir(parents=True, exist_ok=True)
    stub_log = tmp / "stub-argv.jsonl"
    stub_py = (
        "#!" + sys.executable + "\n"
        "import json, pathlib, sys\n"
        "p = pathlib.Path(" + repr(str(stub_log)) + ")\n"
        "rows = p.read_text() if p.exists() else ''\n"
        "p.write_text(rows + json.dumps(sys.argv[1:]) + chr(10))\n")
    runner = stub_bin / "python3"
    runner.write_text(stub_py, encoding="utf-8")
    runner.chmod(0o755)

    for idx, token in enumerate(HOSTILE):
        tag = f"exec{idx}"
        dir_token = str(tmp / "exec" / tag / token)
        venv_py = Path(dir_token) / "bin" / "python"
        venv_py.parent.mkdir(parents=True, exist_ok=True)
        venv_py.write_text(stub_py, encoding="utf-8")
        venv_py.chmod(0o755)
        if stub_log.exists():
            stub_log.unlink()

        env = clean_env(home, BLAZINGTABLE_MLX_VENV=dir_token, BLAZINGTABLE_MODELS=str(tmp / "execmodels"))
        env["PATH"] = str(stub_bin) + ":/usr/bin:/bin"
        rc, payload, out, err = harness.dry_run(
            ["models", "install", "--model", "hs-decide-1-flash",
             "--dir", str(tmp / "exec" / tag / "models"), "--dry-run", "--json"], env)
        check(f"{tag}_hint_available", rc == 0 and payload is not None, (out + err)[:200])
        if payload is None:
            continue
        bootstrap_cmd = payload.get("venv_bootstrap_cmd", "")
        proc = subprocess.run(["/bin/sh", "-c", bootstrap_cmd], capture_output=True, text=True,
                              env=env, cwd=str(tmp), timeout=60)
        check(f"{tag}_hint_shell_exit_zero", proc.returncode == 0, proc.stderr[-200:])
        rows = [json.loads(line) for line in
                (stub_log.read_text(encoding="utf-8").splitlines() if stub_log.exists() else []) if line]
        check(f"{tag}_venv_argv_literal",
              rows[:1] == [["-m", "venv", dir_token]], json.dumps(rows)[:200])
        check(f"{tag}_pip_argv_literal",
              len(rows) == 2 and rows[1] == ["-m", "pip", "install", *PACKAGES],
              json.dumps(rows)[:200])
        check(f"{tag}_no_injected_command", not pwned_files(tmp), str(pwned_files(tmp)))


def main() -> int:
    tmp = Path(tempfile.mkdtemp(prefix="bt_p24_hints_"))
    try:
        test_static_contract()
        binary = build_harness(tmp)
        if binary is None:
            check("behavioral_checks_ran", False, "harness build failed")
        else:
            harness = Harness(binary)
            test_clean_path(harness, tmp)
            test_hostile_tokens(harness, tmp)
            test_bootstrap_hint_executes_literally(harness, tmp)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print(f"\nP24 shell-quoted hints suite: {PASS} passed, {FAIL} failed", flush=True)
    return 1 if FAIL else 0


if __name__ == "__main__":
    sys.exit(main())
