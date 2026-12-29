#!/usr/bin/env python3
"""P23-A — one-command blazingtable models install for hs-decide-1-flash contract suite.

CI-safe (no network, no MLX venv, no model weights). Covers:
  * --help and --dry-run --json plans for hs-decide-1-flash with zero disk or network effects;
  * a fake MLX interpreter that lacks mlx / mlx_vlm fails loudly with the exact module names;
  * --skip-venv skips the venv bootstrap while the target-dir flow still reports cleanly;
  * a CoreML-only install is never blocked by an absent MLX runtime;
  * interpreter precedence: --python > BLAZINGTABLE_DECIDE_PYTHON > <models_dir>/../mlx-venv,
    identical for install, list and verify;
  * zero shell-injection vectors: every subprocess gets an argument array, and paths carrying
    spaces and shell metacharacters stay literal;
  * the seven pinned hs-decide-1-flash digests stay intact, banned models and absolute
    workstation paths stay absent.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODELS_CLI_MM = ROOT / "src" / "cli" / "models_cli.mm"
MODEL_MANAGER_H = ROOT / "src" / "silicon" / "model_manager.h"
MODEL_MANAGER_MM = ROOT / "src" / "silicon" / "model_manager.mm"
OWNED = [MODELS_CLI_MM, MODEL_MANAGER_H, MODEL_MANAGER_MM, Path(__file__).resolve()]

DECIDE_DIGESTS = (
    "ce12180edeec1a17b97f874f95d58e49cc04e7a113bc38e573f8802a467dee56",
    "1a4e3fcb2b64768373f03406bb1e352ce40a278e6e510db7d897bf0c519be17e",
    "4e5dff18564f80faec47129afb868b0a72d431488f0f59a79c2acb7cb1d2868e",
    "5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42",
    "c246f655ba11a993cdff6b9dc6619716babf95c40b0095d49b062ba0fe968e8c",
    "27225450ac9c6529872ee1924fcb0962ff5634834f817040f444118116f4e516",
    "273d8e0e683b885071fb17e08d71e5f2a5ddfb5309756181681de4f5a1822d80",
)

PASS, FAIL = 0, 0


def check(name: str, ok: bool, detail: str = "") -> None:
    global PASS, FAIL
    if ok:
        PASS += 1
        print(f"[PASS] {name}" + (f": {detail}" if detail else ""), flush=True)
    else:
        FAIL += 1
        print(f"[FAIL] {name}" + (f": {detail}" if detail else ""), flush=True)


def clean_env(home: Path, **extra: str) -> dict[str, str]:
    env = {
        "PATH": "/usr/bin:/bin:/usr/sbin:/sbin",
        "HOME": str(home),
        "TMPDIR": str(home),
    }
    env.update(extra)
    return env


def fake_interpreter(path: Path, output: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("#!/bin/sh\nprintf '%s\\n' " + json.dumps(output) + "\n", encoding="utf-8")
    path.chmod(0o755)
    return path


class Harness:
    def __init__(self, binary: Path):
        self.binary = binary

    def run(self, args: list[str], env: dict[str, str], timeout: int = 120):
        proc = subprocess.run([str(self.binary), *args], capture_output=True, text=True,
                              env=env, timeout=timeout)
        return proc.returncode, proc.stdout, proc.stderr

    def run_json(self, args: list[str], env: dict[str, str], timeout: int = 120):
        rc, out, err = self.run(args, env, timeout)
        try:
            payload = json.loads(out)
        except Exception:
            payload = None
        return rc, payload, out, err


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
    binary = tmp / "bt_models_harness"
    cmd = [clang, "-std=c++17", "-O2", "-fno-fast-math", "-fobjc-arc", "-Wall", "-Wextra",
           "-Wno-unused-parameter", "-I", str(ROOT / "src"), str(main_src),
           str(MODEL_MANAGER_MM), str(MODELS_CLI_MM), "-o", str(binary), "-framework", "Foundation"]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    warnings = [line for line in (proc.stderr or "").splitlines() if "warning:" in line]
    check("models_harness_compiles", proc.returncode == 0 and not warnings,
          (proc.stderr or "")[-400:] if proc.returncode != 0 else "; ".join(warnings[:3]))
    return binary if proc.returncode == 0 else None


def test_static_contract() -> None:
    manager = MODEL_MANAGER_MM.read_text(encoding="utf-8")
    manager_h = MODEL_MANAGER_H.read_text(encoding="utf-8")
    cli = MODELS_CLI_MM.read_text(encoding="utf-8")

    for name, text in (("manager", manager), ("manager_h", manager_h)):
        check(f"{name}_declares_resolve_mlx_python", "resolve_mlx_python" in text)
        check(f"{name}_declares_probe_mlx_runtime", "probe_mlx_runtime" in text)
        check(f"{name}_declares_mlx_venv_dir", "mlx_venv_dir" in text)
    check("manager_declares_install_options", "struct ModelInstallOptions" in manager_h
          and "struct ModelInstallReport" in manager_h)
    check("manager_report_fields", all(token in manager_h for token in
          ("venv_bootstrapped", "mlx_python", "install_cmd", "planned", "mlx_venv_dir")))
    check("manager_probes_imports", "mlx_vlm" in manager and "importlib.util.find_spec" in manager
          and "MLX_RUNTIME_INCOMPLETE" in manager)
    check("manager_bootstraps_venv", '"-m", "venv"' in manager)
    check("manager_installs_runtime_packages",
          all(pkg in manager for pkg in ("mlx-vlm", "transformers", "pillow", "numpy")))
    check("manager_keeps_default_mlx_python", "default_mlx_python()" in manager)
    check("manager_supports_skip_venv_and_dry_run", "skip_venv" in manager and "dry_run" in manager)
    check("cli_documents_flags", all(token in cli for token in
          ("--dry-run", "--skip-venv", "mlx-venv", "--python", "BLAZINGTABLE_DECIDE_PYTHON")))
    check("cli_json_reports_install_fields", all(token in cli for token in
          ("mlx_python", "venv_bootstrapped", "install_cmd")))
    check("cli_wires_python_into_all_subcommands",
          "format_models_list_json(dir_override, py_path)" in cli
          and "list_models(dir_override, py_path)" in cli
          and "verify_models(model_id, dir_override, py_path)" in cli)
    missing_digests = [d for d in DECIDE_DIGESTS if d not in manager]
    check("seven_pinned_digests_intact", not missing_digests, ", ".join(missing_digests))
    check("manifest_write_stays_atomic", "write_text_file_atomic(manifest_path" in manager)

    shell_needles = ["system(", "popen(", "/bin/sh", "sh -c", "bash -c", "os.system", "launchPath"]
    hits = [f"{path.name}:{needle}" for path in (MODEL_MANAGER_MM, MODELS_CLI_MM)
            for needle in shell_needles if needle in path.read_text(encoding="utf-8")]
    check("no_shell_string_invocation", not hits, ", ".join(hits))
    check("nstask_arguments_are_arrays", "task.arguments = ns_args;" in manager
          and "executableURL" in manager)

    banned = ["Depth " + "Anything", "CL" + "IP", "LFM" + "3-1.7B"]
    banned_hits = [f"{path.name}:{needle}" for path in OWNED
                   for needle in banned if needle in path.read_text(encoding="utf-8")]
    check("no_banned_models", not banned_hits, ", ".join(banned_hits))
    path_needles = ["/" + "Users/", "/" + "Volumes/"]
    path_hits = [f"{path.name}:{needle}" for path in OWNED
                 for needle in path_needles if needle in path.read_text(encoding="utf-8")]
    check("no_absolute_workstation_paths", not path_hits, ", ".join(path_hits))
    check("no_fast_math_in_owned_sources", "-ffast-math" not in manager
          and "-ffast-math" not in manager_h and "-ffast-math" not in cli)


def test_help(harness: Harness, tmp: Path) -> None:
    env = clean_env(tmp / "home")
    rc, out, err = harness.run(["models", "--help"], env)
    text = out + err
    check("help_exits_zero", rc == 0)
    check("help_documents_dry_run", "--dry-run" in text)
    check("help_documents_skip_venv", "--skip-venv" in text)
    check("help_documents_venv_bootstrap", "mlx-venv" in text and "bootstraps" in text)
    check("help_documents_precedence", "BLAZINGTABLE_DECIDE_PYTHON" in text and "--python" in text)
    lowered = text.lower()
    check("help_excludes_banned_models",
          "depth anything" not in lowered and "lfm3" not in lowered and "clip" not in lowered)


def test_dry_run(harness: Harness, tmp: Path) -> None:
    env = clean_env(tmp / "home")
    models_dir = tmp / "dry" / "models"
    rc, payload, out, err = harness.run_json(
        ["models", "install", "--model", "hs-decide-1-flash", "--dir", str(models_dir),
         "--dry-run", "--json"], env)
    check("dry_run_exits_zero", rc == 0, err[:200])
    check("dry_run_json_parses", payload is not None, out[:200])
    if payload is None:
        return
    check("dry_run_reports_ok", payload.get("ok") is True)
    check("dry_run_reports_dry_run", payload.get("dry_run") is True)
    check("dry_run_reports_no_bootstrap", payload.get("venv_bootstrapped") is False)
    check("dry_run_reports_empty_mlx_python", payload.get("mlx_python") == "")
    check("dry_run_reports_venv_dir", payload.get("mlx_venv_dir") == str(tmp / "dry" / "mlx-venv"),
          str(payload.get("mlx_venv_dir")))
    check("dry_run_reports_bootstrap_cmd",
          "python3 -m venv" in payload.get("venv_bootstrap_cmd", "")
          and "mlx-vlm" in payload.get("venv_bootstrap_cmd", ""))
    check("dry_run_reports_install_cmd",
          payload.get("install_cmd", "").startswith("blazingtable models install --model hs-decide-1-flash")
          and "--dry-run" in payload.get("install_cmd", ""))
    planned = payload.get("planned", [])
    check("dry_run_plans_venv_creation", any("would run python3 -m venv" in row for row in planned))
    check("dry_run_plans_all_seven_downloads",
          sum("would download https://huggingface.co/hindsight-ai/hs-decide-1-flash" in row
              for row in planned) == 7, str(len(planned)))
    check("dry_run_plans_manifest", any("manifest.json" in row for row in planned))
    check("dry_run_creates_no_models_dir", not models_dir.exists())
    check("dry_run_creates_no_venv_dir", not (tmp / "dry" / "mlx-venv").exists())

    rc2, payload2, _, _ = harness.run_json(
        ["models", "install", "--model", "hs-decide-1-flash", "--dir", str(models_dir),
         "--dry-run", "--skip-venv", "--json"], env)
    check("dry_run_skip_venv_exits_zero", rc2 == 0)
    if payload2:
        check("dry_run_skip_venv_flag_reported", payload2.get("skip_venv") is True)
        check("dry_run_skip_venv_plan_skips_bootstrap",
              any("--skip-venv" in row for row in payload2.get("planned", []))
              and not any("would run python3 -m venv" in row for row in payload2.get("planned", [])))
    check("dry_run_skip_venv_creates_no_dirs",
          not models_dir.exists() and not (tmp / "dry" / "mlx-venv").exists())


def test_probe_failure(harness: Harness, tmp: Path) -> None:
    env = clean_env(tmp / "home")
    fake = fake_interpreter(tmp / "fakepy" / "python", "MLX_PROBE_MISSING=mlx_vlm,mlx")
    models_dir = tmp / "probe" / "models"
    rc, payload, out, err = harness.run_json(
        ["models", "install", "--model", "hs-decide-1-flash", "--dir", str(models_dir),
         "--python", str(fake), "--json"], env)
    check("incomplete_interpreter_fails_loud", rc != 0, f"rc={rc}")
    if payload is None:
        check("incomplete_interpreter_json_parses", False, (out + err)[:200])
        return
    check("incomplete_interpreter_ok_false", payload.get("ok") is False)
    message = payload.get("error", "")
    check("incomplete_interpreter_code", "[MLX_RUNTIME_INCOMPLETE]" in message, message[:160])
    check("incomplete_interpreter_names_mlx_vlm", "mlx_vlm" in message and "mlx-vlm" in message)
    check("incomplete_interpreter_names_mlx", "mlx" in message)
    check("incomplete_interpreter_hint_installs_packages", "-m pip install" in message)
    check("incomplete_interpreter_reports_interpreter", str(fake) in payload.get("mlx_python", ""))
    check("incomplete_interpreter_touches_no_disk", not models_dir.exists())
    check("incomplete_interpreter_no_venv_bootstrap",
          payload.get("venv_bootstrapped") is False and not (tmp / "probe" / "mlx-venv").exists())

    missing_py = tmp / "fakepy" / "ghost-python"
    rc2, payload2, _, _ = harness.run_json(
        ["models", "install", "--model", "hs-decide-1-flash", "--dir", str(tmp / "ghost" / "models"),
         "--python", str(missing_py), "--json"], env)
    check("absent_interpreter_fails_loud", rc2 != 0 and payload2 is not None
          and "[MLX_RUNTIME_MISSING]" in payload2.get("error", ""),
          (payload2 or {}).get("error", "")[:160])
    check("absent_interpreter_no_disk", not (tmp / "ghost" / "models").exists())


def test_skip_venv_and_coreml_only(harness: Harness, tmp: Path) -> None:
    env = clean_env(tmp / "home")
    blocker = tmp / "blocked"
    blocker.write_text("not a directory\n", encoding="utf-8")

    rc, payload, out, err = harness.run_json(
        ["models", "install", "--model", "hs-decide-1-flash", "--skip-venv",
         "--dir", str(blocker / "models"), "--json"], env)
    check("skip_venv_exits_with_failure", rc != 0)
    message = (payload or {}).get("error", "")
    check("skip_venv_validates_target_dir_first", "Cannot create models directory" in message,
          message[:160])
    check("skip_venv_never_mentions_mlx_runtime", "MLX_" not in message and "mlx-venv" not in message,
          message[:160])
    check("skip_venv_reports_flag", (payload or {}).get("skip_venv") is True)
    check("skip_venv_creates_no_venv", not (tmp / "mlx-venv").exists())

    rc2, payload2, _, _ = harness.run_json(
        ["models", "install", "--model", "sam31", "--dir", str(blocker / "models"), "--json"], env)
    check("coreml_only_install_attempts_target_dir", rc2 != 0
          and "Cannot create models directory" in (payload2 or {}).get("error", ""),
          (payload2 or {}).get("error", "")[:160])
    check("coreml_only_install_has_no_mlx_error", "mlx" not in (payload2 or {}).get("error", "").lower())

    rc3, payload3, _, _ = harness.run_json(
        ["models", "install", "--model", "sam31", "--dir", str(tmp / "coreml" / "models"),
         "--dry-run", "--json"], env)
    check("coreml_only_dry_run_ok", rc3 == 0 and (payload3 or {}).get("ok") is True)
    check("coreml_only_dry_run_skips_mlx",
          any("mlx: not needed" in row for row in (payload3 or {}).get("planned", [])))


def test_precedence(harness: Harness, tmp: Path) -> None:
    home = tmp / "home"
    env = clean_env(home)
    models_dir = tmp / "prec" / "models"
    venv_py = fake_interpreter(tmp / "prec" / "mlx-venv" / "bin" / "python", "MLX_PROBE_MISSING=")
    env_py = fake_interpreter(tmp / "prec" / "env-python", "MLX_PROBE_MISSING=")
    flag_py = fake_interpreter(tmp / "prec" / "flag-python", "MLX_PROBE_MISSING=")

    rc, payload, _, _ = harness.run_json(
        ["models", "install", "--model", "hs-decide-1-flash", "--dir", str(models_dir),
         "--dry-run", "--json"], env)
    check("precedence_default_uses_sibling_venv", rc == 0
          and os.path.realpath((payload or {}).get("mlx_python", "")) == os.path.realpath(venv_py),
          str((payload or {}).get("mlx_python")))

    env_with_py = clean_env(home, BLAZINGTABLE_DECIDE_PYTHON=str(env_py))
    rc, payload_env, _, _ = harness.run_json(
        ["models", "install", "--model", "hs-decide-1-flash", "--dir", str(models_dir),
         "--dry-run", "--json"], env_with_py)
    check("precedence_env_beats_venv", rc == 0
          and os.path.realpath((payload_env or {}).get("mlx_python", "")) == os.path.realpath(env_py),
          str((payload_env or {}).get("mlx_python")))

    rc, payload_flag, _, _ = harness.run_json(
        ["models", "install", "--model", "hs-decide-1-flash", "--dir", str(models_dir),
         "--dry-run", "--json", "--python", str(flag_py)], env_with_py)
    check("precedence_flag_beats_env", rc == 0
          and os.path.realpath((payload_flag or {}).get("mlx_python", "")) == os.path.realpath(flag_py),
          str((payload_flag or {}).get("mlx_python")))

    rc, list_payload, out, _ = harness.run_json(
        ["models", "list", "--dir", str(models_dir), "--json", "--python", str(flag_py)], env_with_py)
    check("precedence_list_matches_install", rc == 0 and list_payload is not None
          and os.path.realpath(list_payload.get("mlx_python", "")) == os.path.realpath(flag_py),
          out[:160])
    rc, list_env, _, _ = harness.run_json(
        ["models", "list", "--dir", str(models_dir), "--json"], env_with_py)
    check("precedence_list_honours_env", rc == 0 and list_env is not None
          and os.path.realpath(list_env.get("mlx_python", "")) == os.path.realpath(env_py),
          str((list_env or {}).get("mlx_python")))

    rc, verify_payload, out, _ = harness.run_json(
        ["models", "verify", "--model", "hs-decide-1-flash", "--dir", str(models_dir),
         "--json", "--python", str(flag_py)], env_with_py)
    check("precedence_verify_matches_install", verify_payload is not None
          and os.path.realpath(verify_payload.get("mlx_python", "")) == os.path.realpath(flag_py),
          out[:160])
    rc, verify_env, _, _ = harness.run_json(
        ["models", "verify", "--model", "hs-decide-1-flash", "--dir", str(models_dir), "--json"],
        env_with_py)
    check("precedence_verify_honours_env", verify_env is not None
          and os.path.realpath(verify_env.get("mlx_python", "")) == os.path.realpath(env_py),
          str((verify_env or {}).get("mlx_python")))

    custom_venv = tmp / "custom-venv"
    rc, payload_v, _, _ = harness.run_json(
        ["models", "install", "--model", "sam31", "--dir", str(tmp / "custom" / "models"),
         "--dry-run", "--json"],
        clean_env(home, BLAZINGTABLE_MLX_VENV=str(custom_venv)))
    check("venv_dir_env_override", rc == 0
          and (payload_v or {}).get("mlx_venv_dir") == str(custom_venv),
          str((payload_v or {}).get("mlx_venv_dir")))

    explicit_venv = tmp / "explicit-venv"
    rc, payload_x, _, _ = harness.run_json(
        ["models", "install", "--model", "hs-decide-1-flash",
         "--dir", str(tmp / "explicit" / "models"), "--dry-run", "--json"],
        clean_env(home, BLAZINGTABLE_MLX_VENV=str(explicit_venv)))
    check("venv_dir_env_drives_default_interpreter",
          rc == 0 and (payload_x or {}).get("mlx_venv_dir") == str(explicit_venv)
          and (payload_x or {}).get("mlx_python") == "",
          str((payload_x or {}).get("mlx_python")))


def test_bootstrap_and_probe_pass(harness: Harness, tmp: Path) -> None:
    home = tmp / "home"
    env = clean_env(home)

    complete_py = fake_interpreter(tmp / "boot" / "complete-python", "MLX_PROBE_MISSING=")
    blocker = tmp / "boot-blocked"
    blocker.write_text("not a directory\n", encoding="utf-8")
    rc, payload, _, _ = harness.run_json(
        ["models", "install", "--model", "hs-decide-1-flash", "--dir", str(blocker / "models"),
         "--python", str(complete_py), "--json"], env)
    check("complete_interpreter_passes_probe", rc != 0
          and "Cannot create models directory" in (payload or {}).get("error", ""),
          (payload or {}).get("error", "")[:160])
    check("complete_interpreter_logs_runtime_ok",
          "[mlx] Runtime OK: " in (payload or {}).get("log", ""),
          (payload or {}).get("log", "")[:160])
    check("complete_interpreter_no_bootstrap", (payload or {}).get("venv_bootstrapped") is False)

    bootstrap_marker = tmp / "boot" / "bootstrap-argv.json"
    venv_calls = tmp / "boot" / "venv-python-argv.jsonl"
    bootstrap = tmp / "boot" / "fake-bootstrap"
    bootstrap.parent.mkdir(parents=True, exist_ok=True)
    fake_venv_python = (
        "#!" + sys.executable + "\n"
        "import json, pathlib, sys\n"
        "p = pathlib.Path(" + repr(str(venv_calls)) + ")\n"
        "rows = p.read_text() if p.exists() else ''\n"
        "p.write_text(rows + json.dumps(sys.argv[1:]) + chr(10))\n"
        "if sys.argv[1:2] == ['-c']:\n"
        "    sys.stdout.write('MLX_PROBE_MISSING=' + chr(10))\n")
    bootstrap.write_text(
        "#!" + sys.executable + "\n"
        "import json, pathlib, sys\n"
        "pathlib.Path(" + repr(str(bootstrap_marker)) + ").write_text(json.dumps(sys.argv[1:]))\n"
        "venv_dir = pathlib.Path(sys.argv[3])\n"
        "bin_dir = venv_dir / 'bin'\n"
        "bin_dir.mkdir(parents=True, exist_ok=True)\n"
        "venv_py = bin_dir / 'python'\n"
        "venv_py.write_text(" + repr(fake_venv_python) + ")\n"
        "venv_py.chmod(0o755)\n",
        encoding="utf-8")
    bootstrap.chmod(0o755)

    # WHY: the download proxy is a closed local port, so the pinned weights are never fetched
    # WHY: from the network while the bootstrap step is still exercised end to end.
    dead_proxy = "http://127.0.0.1:9"
    env_boot = clean_env(home, BLAZINGTABLE_BOOTSTRAP_PYTHON=str(bootstrap),
                         HTTPS_PROXY=dead_proxy, HTTP_PROXY=dead_proxy, ALL_PROXY=dead_proxy,
                         https_proxy=dead_proxy, http_proxy=dead_proxy, all_proxy=dead_proxy)
    models_dir = tmp / "bootwork" / "models"
    rc2, payload2, out2, err2 = harness.run_json(
        ["models", "install", "--model", "hs-decide-1-flash", "--dir", str(models_dir), "--json"],
        env_boot, timeout=300)
    check("bootstrap_runs_and_reports", payload2 is not None, (out2 + err2)[:200])
    if payload2 is None:
        return
    check("bootstrap_flag_true", payload2.get("venv_bootstrapped") is True)
    venv_dir = payload2.get("mlx_venv_dir", "")
    expected_python = Path(venv_dir) / "bin" / "python"
    check("bootstrap_reports_new_interpreter",
          os.path.realpath(payload2.get("mlx_python", "")) == os.path.realpath(expected_python),
          payload2.get("mlx_python", ""))
    log_text = payload2.get("log", "")
    check("bootstrap_logs_venv_creation", "[mlx] Creating venv: " in log_text, log_text[:160])
    check("bootstrap_logs_package_install", "mlx-vlm" in log_text)
    check("bootstrap_logs_runtime_ok", "[mlx] Runtime OK: " in log_text)
    check("bootstrap_then_attempts_download",
          "curl failed" in payload2.get("error", ""), payload2.get("error", "")[:160])
    check("bootstrap_argv_is_an_argument_array",
          json.loads(bootstrap_marker.read_text(encoding="utf-8")) == ["-m", "venv", venv_dir],
          bootstrap_marker.read_text(encoding="utf-8"))
    calls = [json.loads(line) for line in venv_calls.read_text(encoding="utf-8").splitlines() if line]
    pip_calls = [call for call in calls if call[:2] == ["-m", "pip"]]
    check("bootstrap_pip_installs_pinned_runtime",
          len(pip_calls) == 1 and pip_calls[0][2:5] == ["install", "--disable-pip-version-check", "--no-input"]
          and pip_calls[0][5:] == ["mlx", "mlx-vlm", "transformers", "pillow", "numpy",
                                  "torch", "torchvision"],
          json.dumps(pip_calls)[:200])
    probe_calls = [call for call in calls if call[:1] == ["-c"]]
    check("bootstrap_probes_fresh_interpreter",
          len(probe_calls) == 1
          and probe_calls[0][2:] == ["mlx", "mlx_vlm", "transformers", "PIL", "numpy",
                                    "torch", "torchvision"],
          json.dumps(probe_calls)[:200])
    check("bootstrap_weights_not_installed", not (models_dir / "manifest.json").exists())


def test_no_shell_injection(harness: Harness, tmp: Path) -> None:
    home = tmp / "home"
    env = clean_env(home)
    evil_dir = tmp / "inj" / "mo dels; touch PWNED; $(id) & echo hi"
    rc, payload, out, err = harness.run_json(
        ["models", "install", "--model", "hs-decide-1-flash", "--dir", str(evil_dir),
         "--dry-run", "--json"], env)
    check("metachar_dir_json_parses", rc == 0 and payload is not None, (out + err)[:200])
    if payload:
        check("metachar_dir_stays_literal", payload.get("models_dir", "") == str(evil_dir),
              payload.get("models_dir", ""))
        check("metachar_dir_in_plan_literally",
              any(str(evil_dir) in row for row in payload.get("planned", [])))
    check("metachar_dir_created_nothing",
          not (tmp / "inj").exists() and not (home / "PWNED").exists()
          and not (Path.cwd() / "PWNED").exists())

    evil_py = tmp / "inj2" / "fake py; touch PWNED2"
    fake_interpreter(evil_py, "MLX_PROBE_MISSING=mlx,mlx_vlm")
    rc2, payload2, out2, err2 = harness.run_json(
        ["models", "install", "--model", "hs-decide-1-flash", "--dir", str(tmp / "inj2" / "models"),
         "--python", str(evil_py), "--json"], env)
    check("metachar_python_is_probed_without_a_shell", rc2 != 0 and payload2 is not None,
          (out2 + err2)[:200])
    if payload2:
        check("metachar_python_message_literal", str(evil_py) in payload2.get("error", ""),
              payload2.get("error", "")[:200])
        check("metachar_python_probe_ran", "[MLX_RUNTIME_INCOMPLETE]" in payload2.get("error", ""))
    check("metachar_python_no_side_effect_pwned",
          not (tmp / "inj2" / "PWNED2").exists() and not (home / "PWNED2").exists()
          and not (Path.cwd() / "PWNED2").exists())

    spaced_dir = tmp / "inj3" / "models with spaces"
    rc3, payload3, _, _ = harness.run_json(
        ["models", "install", "--model", "sam31", "--dir", str(spaced_dir), "--dry-run", "--json"], env)
    check("spaced_path_dry_run_ok", rc3 == 0 and (payload3 or {}).get("models_dir") == str(spaced_dir),
          str((payload3 or {}).get("models_dir")))


def main() -> int:
    tmp = Path(tempfile.mkdtemp(prefix="bt_p23_models_"))
    try:
        test_static_contract()
        binary = build_harness(tmp)
        if binary is None:
            check("behavioral_checks_ran", False, "harness build failed")
        else:
            harness = Harness(binary)
            test_help(harness, tmp)
            test_dry_run(harness, tmp)
            test_probe_failure(harness, tmp)
            test_skip_venv_and_coreml_only(harness, tmp)
            test_precedence(harness, tmp)
            test_bootstrap_and_probe_pass(harness, tmp)
            test_no_shell_injection(harness, tmp)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print(f"\nP23 models install suite: {PASS} passed, {FAIL} failed", flush=True)
    return 1 if FAIL else 0


if __name__ == "__main__":
    sys.exit(main())
