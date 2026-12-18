#!/usr/bin/env python3
"""P0/P1 hardening regression suite (CI-safe: no CoreML weights required).

Every check drives the shipped binary and asserts an observable contract:
  * .cube LUT NaN/Inf entries and malformed DOMAIN bounds are rejected, valid LUTs
    still render (the finiteness guard really executes — it is compiled out under
    -ffast-math);
  * the published `source.backend` enum matches what the engine really emits;
  * `cull` and `models list --json` keep stdout strict JSON under StdoutJsonGuard;
  * the warm session (`--session`) renders byte-identically to a cold render, including a
    fractional `--hdr-headroom` value that an int parse would truncate.
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "bench"))
import btio  # noqa: E402

PASS, FAIL = 0, 0


def check(name: str, ok: bool, detail: str = "") -> None:
    global PASS, FAIL
    if ok:
        PASS += 1
        print(f"[PASS] {name}" + (f": {detail}" if detail else ""), flush=True)
    else:
        FAIL += 1
        print(f"[FAIL] {name}" + (f": {detail}" if detail else ""), flush=True)


def write_cube(path: Path, size: int, body: list[str]) -> Path:
    path.write_text("\n".join([f"LUT_3D_SIZE {size}", *body]) + "\n")
    return path


def cube_identity(size: int = 2) -> list[str]:
    lines = []
    div = float(size - 1)
    for b in range(size):
        for g in range(size):
            for r in range(size):
                lines.append(f"{r / div:.4f} {g / div:.4f} {b / div:.4f}")
    return lines


def sha256_of(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_cube_lut_finiteness(tmp: Path) -> None:
    dng = tmp / "lut.dng"
    r = btio.run_plain([btio.GEN, dng, "128", "96"])
    check("lut_fixture_generated", r.returncode == 0 and dng.is_file(), r.stderr[-200:])

    good = write_cube(tmp / "good.cube", 2, cube_identity(2))
    ok_out = tmp / "good.png"
    rc, _, err, _ = btio.render_with_ops(dng, ok_out, [
        {"op": "lut3d", "params": {"filepath": str(good)}}])
    check("cube_valid_lut_renders", rc == 0 and ok_out.is_file(), err[-200:])

    identity = cube_identity(2)
    nan_entry = list(identity)
    nan_entry[3] = "nan 0.5 0.5"
    inf_entry = list(identity)
    inf_entry[4] = "0.5 inf 0.5"
    overflow_entry = list(identity)
    overflow_entry[2] = "1e400 0.5 0.5"
    for label, body in (
        ("nan_entry", nan_entry),
        ("inf_entry", inf_entry),
        ("overflow_entry", overflow_entry),
        ("malformed_domain_min", ["DOMAIN_MIN nan 0 0", *identity]),
        ("malformed_domain_max", ["DOMAIN_MAX 0 0 1e400", *identity]),
    ):
        cube = write_cube(tmp / f"{label}.cube", 2, body)
        out = tmp / f"{label}.png"
        rc, _, err, _ = btio.render_with_ops(dng, out, [
            {"op": "lut3d", "params": {"filepath": str(cube)}}])
        check(f"cube_rejects_{label}", rc != 0 and ".cube" in err and not out.exists(),
              f"rc={rc} {err[-200:]}")


def schema_backend_enum() -> set[str]:
    enums = []
    for args in (["schema", "grade"], ["schema", "edit-spec"]):
        rc, out, err, _ = btio.run([btio.CLI, *args], timeout=60)
        check("schema_" + args[1] + "_exit0", rc == 0, err[-200:])
        doc = json.loads(out) if rc == 0 else {}
        src = doc.get("properties", {}).get("source", {})
        props = src.get("properties", src)
        enums.append(set(props.get("backend", {}).get("enum", [])))
    check("schema_grade_and_edit_spec_enums_agree", enums[0] == enums[1] and bool(enums[0]),
          f"{sorted(enums[0])} vs {sorted(enums[1])}")
    return enums[0]


def test_schema_backends(tmp: Path) -> None:
    enum = schema_backend_enum()
    check("schema_enum_is_canonical", enum == {"libraw", "ciraw", "imageio-rgb"}, f"{sorted(enum)}")

    dng = tmp / "backend.dng"
    btio.run_plain([btio.GEN, dng, "128", "96"])
    grade = tmp / "dng.btgrade"
    rc, _, err, _ = btio.run([btio.CLI, "render", str(dng), str(tmp / "dng_out.png"),
                              "--write-grade", str(grade), "--overwrite"], timeout=180)
    emitted = json.loads(grade.read_text()).get("source", {}).get("backend") if rc == 0 else None
    check("emitted_raw_backend_in_schema", rc == 0 and emitted in enum, f"{emitted} {err[-160:]}")

    rgb = tmp / "rgb.png"
    btio.write_png8_rgb(rgb, 32, 24, bytes([200, 120, 60] * (32 * 24)))
    rgb_grade = tmp / "rgb.btgrade"
    rc, _, err, _ = btio.run([btio.CLI, "render", str(rgb), str(tmp / "rgb_out.png"),
                              "--write-grade", str(rgb_grade), "--overwrite"], timeout=180)
    emitted_rgb = json.loads(rgb_grade.read_text()).get("source", {}).get("backend") if rc == 0 else None
    check("emitted_rgb_backend_in_schema", rc == 0 and emitted_rgb in enum, f"{emitted_rgb} {err[-160:]}")


def test_strict_json_stdout(tmp: Path) -> None:
    rgb = tmp / "cull.png"
    btio.write_png8_rgb(rgb, 64, 48, bytes([180, 150, 120] * (64 * 48)))
    rc, out, err, _ = btio.run([btio.CLI, "cull", str(rgb), "--json"], timeout=180)
    try:
        doc = json.loads(out)
    except ValueError:
        doc = None
    check("cull_json_stdout_is_strict_json", rc == 0 and isinstance(doc, dict), f"rc={rc} {err[-160:]}")

    rc, out, err, _ = btio.run([btio.CLI, "models", "list", "--json"], timeout=60)
    try:
        doc = json.loads(out)
    except ValueError:
        doc = None
    check("models_list_json_stdout_is_strict_json", rc == 0 and isinstance(doc, dict),
          f"rc={rc} {err[-160:]}")


def test_isfinite_guards_survive_codegen(tmp: Path) -> None:
    flags_make = ROOT / "build/CMakeFiles/blazingtable_core.dir/flags.make"
    flags_text = flags_make.read_text() if flags_make.is_file() else ""
    check("build_flags_pin_no_fast_math",
          "-fno-fast-math" in flags_text and "-ffast-math" not in flags_text.replace("-fno-fast-math", ""))

    def emit_ir(tag: str, math_flag: str) -> tuple[int, str]:
        ir = tmp / f"studio_kernel_{tag}.ll"
        cmd = ["xcrun", "clang++", "-std=c++20", "-O3", math_flag, "-arch", "arm64",
               "-I", str(ROOT / "src"), "-I", str(ROOT / "third_party/libraw")]
        brew_inc = Path("/opt/homebrew/include")
        if brew_inc.is_dir():
            cmd += ["-I", str(brew_inc)]
        cmd += ["-x", "objective-c++", "-S", "-emit-llvm",
                str(ROOT / "src/studio/studio_kernel.mm"), "-o", str(ir)]
        p = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=300)
        return (ir.read_text().count("llvm.is.fpclass") if p.returncode == 0 else -1), p.stderr[-200:]

    guarded, err = emit_ir("guarded", "-fno-fast-math")
    check("isfinite_guards_are_real_instructions", guarded >= 5, f"fpclass={guarded} {err}")
    fast, _ = emit_ir("fastmath", "-ffast-math")
    check("fast_math_deletes_isfinite_guards", fast == 0, f"fpclass={fast}")


def test_warm_session_headroom_parity(tmp: Path) -> None:
    dng = tmp / "warm.dng"
    btio.run_plain([btio.GEN, dng, "160", "120"])
    flags = ["--hdr-gainmap", "--hdr-pq"]

    cold = tmp / "cold_25.ultra"
    rc, _, err, _ = btio.run([btio.CLI, "render", str(dng), str(cold), *flags,
                              "--hdr-headroom", "2.5", "--overwrite"], timeout=180)
    check("warm_fixture_cold_render", rc == 0 and cold.is_file(), err[-200:])

    baseline = tmp / "cold_20.ultra"
    rc2, _, err2, _ = btio.run([btio.CLI, "render", str(dng), str(baseline), *flags,
                                "--hdr-headroom", "2", "--overwrite"], timeout=180)
    check("headroom_fraction_changes_output",
          rc2 == 0 and baseline.is_file() and cold.is_file()
          and sha256_of(baseline) != sha256_of(cold), err2[-200:])

    session = f"p15-{os.getpid()}"
    warm = tmp / "warm_25.ultra"
    rc, _, err, _ = btio.run([btio.CLI, "render", str(dng), str(warm), *flags,
                              "--hdr-headroom", "2.5", "--session", session, "--overwrite"],
                             timeout=240)
    try:
        check("warm_session_render", rc == 0 and warm.is_file(), err[-200:])
        if rc == 0 and warm.is_file() and cold.is_file():
            check("warm_session_matches_cold_fractional_headroom", sha256_of(warm) == sha256_of(cold))
            check("warm_session_differs_from_truncated_headroom",
                  warm.is_file() and baseline.is_file() and sha256_of(warm) != sha256_of(baseline))
    finally:
        btio.run([btio.CLI, "render", "--daemon-stop", "--session", session], timeout=30)


def main() -> int:
    with tempfile.TemporaryDirectory(prefix="bt_p15_") as td:
        tmp = Path(td)
        test_cube_lut_finiteness(tmp)
        test_schema_backends(tmp)
        test_strict_json_stdout(tmp)
        test_isfinite_guards_survive_codegen(tmp)
        test_warm_session_headroom_parity(tmp)
    print(f"P15_HARDENING pass={PASS} fail={FAIL}")
    return 1 if FAIL else 0


if __name__ == "__main__":
    sys.exit(main())
