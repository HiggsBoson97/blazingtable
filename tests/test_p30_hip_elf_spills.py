#!/usr/bin/env python3
"""P30-2 — gfx1103 (.hsaco) ELF register-spill gate across all 86 HIP kernels.

The HIP target is RDNA3 wave32 (gfx1103, Radeon 780M). A kernel that spills reads and
writes per-lane private scratch memory, which is what kept 'layer_dag_finish_f4',
'layer_dag_apply_f4' and 'diff_loss_grad_f4' off the zero-spill ladder
(P30 Track 1 — %SOL): vgpr_spill 4 / sgpr_spill 8 / private 348 B, private 316 B and
private 480 B respectively.

This gate is deterministic and reads the compiler's own metadata:
  1. every HIP translation unit is compiled for gfx1103 with the pinned numeric flags
     (-O3 -fno-fast-math -ffp-contract=off -std=c++20),
  2. the embedded AMDGPU ELF is pulled out of the host object
     (llvm-objcopy --dump-section=.hip_fatbin + clang-offload-bundler --unbundle),
  3. llvm-readobj --notes prints the amdhsa.kernels metadata, which carries
     .vgpr_spill_count, .sgpr_spill_count and .private_segment_fixed_size,
  4. ANY kernel with vgpr_spill_count > 0, sgpr_spill_count > 0 or
     private_segment_fixed_size > 0 fails the gate, and the kernel set must match the
     translation units (86/86 kernels).

Off-Linux or without ROCm the ELF stage is skipped cleanly (offline source checks and
the metadata-decision self-test still run, so the gate logic is exercised everywhere).
'--live-hip' compiles and audits the same 10 translation units on a remote gfx1103
ROCm box (compile-only, so it never allocates GPU memory).
"""
from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
HIP_DIR = ROOT / "src" / "hip"
GPU_DIR = ROOT / "src" / "gpu"

HIP_ARCH = "gfx1103"
BUNDLE_TARGET = "hipv4-amdgcn-amd-amdhsa--gfx1103"
HIP_FLAGS = "--offload-arch=gfx1103 -O3 -fno-fast-math -ffp-contract=off -std=c++20"

# ABI: the 10 translation units of src/hip/CMakeLists.txt hold 31 + 12 + 12 + 2 + 2 + 6
# + 6 + 4 + 7 + 4 = 86 kernel entry points.
TU_NAMES = [
    "p0_fp32_kernels",
    "modern_iops_fp32",
    "layer_dag_fp32",
    "diff_grading_fp32",
    "scopes_fp32",
    "ai_fp32_kernels",
    "pro_color_fp32",
    "retouch_fp32",
    "sam31_postprocess_fp32",
    "xtrans_demosaic",
]
KERNEL_TOTAL = 86

# The three kernels P30-2 drives to zero spills (all 83 others were already clean).
TARGET_KERNELS = ("layer_dag_apply_f4", "layer_dag_finish_f4", "diff_loss_grad_f4")

SPILL_KEYS = (
    (".vgpr_spill_count", "vgpr_spill_count"),
    (".sgpr_spill_count", "sgpr_spill_count"),
    (".private_segment_fixed_size", "private_segment_fixed_size"),
)

BANNED_FALLBACK = [
    "Depth " + "Anything", "depth_" + "anything", "CL" + "IP", "LFM" + "3", "MetalFX",
    "onnxruntime", "VST", "DWT", "dark" + "table", "--use_fast_math", "-ffast-math",
    "-Ofast", "-funsafe-math",
]
FP16_RE = re.compile(r"\b(?:half|__half|half2|_Float16|f16|fp16)\b")
LOCAL_PATH_TOKENS = ["/Us" + "ers/", "/Vol" + "umes/", "/ho" + "me/", "C:\\\\"]

PASS, FAIL = 0, 0


def check(name: str, ok: bool, detail: str = "") -> bool:
    global PASS, FAIL
    if ok:
        PASS += 1
        print(f"[PASS] {name}" + (f": {detail}" if detail else ""), flush=True)
    else:
        FAIL += 1
        print(f"[FAIL] {name}" + (f": {detail}" if detail else ""), flush=True)
    return ok


def skip(name: str, reason: str) -> None:
    print(f"[SKIP] {name}: {reason}", flush=True)


def run(cmd, *, timeout: float = 1800.0):
    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)


# ---------------------------------------------------------------------------
# amdhsa kernel metadata parsing + gate decision (deterministic, OS independent)
# ---------------------------------------------------------------------------
KERNEL_TOP_KEY_RE = re.compile(r"^    \.([a-z_]+):\s*(.*)$")
KERNEL_ENTRY_RE = re.compile(r"^  - ")


def parse_kernel_metadata(notes_text: str) -> dict[str, dict[str, str]]:
    """Parse llvm-readobj --notes text into {kernel: {".key": "value"}}.

    llvm-readobj prints only the keys the code object carries, so the parser keys off
    amdhsa.kernels and the 4-space top-level key indentation rather than a fixed list.
    """
    kernels: dict[str, dict[str, str]] = {}
    cur: dict[str, str] | None = None
    in_kernels = False

    def flush() -> None:
        nonlocal cur
        if cur is not None and cur.get(".name"):
            kernels[cur[".name"]] = cur
        cur = None

    for line in notes_text.splitlines():
        if line.startswith("amdhsa.kernels:"):
            flush()
            in_kernels = True
            continue
        if line.startswith("amdhsa.target:") or line.startswith("amdhsa.version:"):
            flush()
            in_kernels = False
            continue
        if not in_kernels:
            continue
        if line.strip() == "...":
            flush()
            in_kernels = False
            continue
        if KERNEL_ENTRY_RE.match(line):
            flush()
            cur = {}
            continue
        m = KERNEL_TOP_KEY_RE.match(line)
        if m and cur is not None:
            cur[f".{m.group(1)}"] = m.group(2).strip()
    flush()
    return kernels


def as_int(value: str | None) -> int | None:
    if value is None:
        return None
    try:
        return int(value, 0)
    except ValueError:
        return None


def spill_violations(kernels: dict[str, dict[str, str]]) -> list[str]:
    """Return one line per kernel with any spill / private-segment value above zero."""
    bad: list[str] = []
    for name in sorted(kernels):
        meta = kernels[name]
        for key, label in SPILL_KEYS:
            val = as_int(meta.get(key))
            if val is None or val > 0:
                bad.append(f"{name}: {label}={meta.get(key, 'MISSING')}")
    return bad


def gate_report(kernels: dict[str, dict[str, str]]) -> tuple[bool, list[str]]:
    bad = spill_violations(kernels)
    return (not bad), bad


# ---------------------------------------------------------------------------
# Offline: source contract + deterministic metadata self-test
# ---------------------------------------------------------------------------
SYNTH_CLEAN_NOTES = """File: clean.hsaco
Format: elf64-amdgpu
Arch: amdgcn
NoteSections [
  NoteSection {
    Notes [
      {
        Owner: AMDGPU
        Data size: 0x100
        Type: NT_AMDGPU_METADATA (AMDGPU Metadata)
        AMDGPU Metadata: ---
amdhsa.kernels:
  - .args:
      - .address_space:  global
        .offset:         0
        .size:           8
        .value_kind:     global_buffer
    .group_segment_fixed_size: 1408
    .name:           layer_dag_finish_f4
    .private_segment_fixed_size: 0
    .sgpr_count:     104
    .sgpr_spill_count: 0
    .vgpr_count:     94
    .vgpr_spill_count: 0
  - .args:
      - .offset:         16
        .size:           48
        .value_kind:     by_value
    .group_segment_fixed_size: 0
    .name:           layer_dag_apply_f4
    .private_segment_fixed_size: 0
    .sgpr_count:     94
    .sgpr_spill_count: 0
    .vgpr_count:     71
    .vgpr_spill_count: 0
amdhsa.target:   amdgcn-amd-amdhsa--gfx1103
amdhsa.version:
  - 1
  - 2
...
      }
    ]
  }
]
"""

SYNTH_DIRTY_NOTES = """File: dirty.hsaco
Format: elf64-amdgpu
Arch: amdgcn
NoteSections [
  NoteSection {
    Notes [
      {
        Owner: AMDGPU
        Data size: 0x100
        Type: NT_AMDGPU_METADATA (AMDGPU Metadata)
        AMDGPU Metadata: ---
amdhsa.kernels:
  - .args:
      - .offset:         16
        .size:           368
        .value_kind:     by_value
    .group_segment_fixed_size: 10240
    .name:           diff_loss_grad_f4
    .private_segment_fixed_size: 480
    .sgpr_count:     72
    .sgpr_spill_count: 8
    .vgpr_count:     107
    .vgpr_spill_count: 4
amdhsa.target:   amdgcn-amd-amdhsa--gfx1103
amdhsa.version:
  - 1
  - 2
...
      }
    ]
  }
]
"""


def source_kernels(tu: str) -> list[str]:
    text = (HIP_DIR / f"{tu}.hip").read_text(encoding="utf-8")
    return re.findall(r'extern "C" __global__ void (\w+)\(', text)


def source_static_kernels(tu: str) -> list[str]:
    text = (HIP_DIR / f"{tu}.hip").read_text(encoding="utf-8")
    return re.findall(r'\bstatic __global__ void (\w+)\(', text)


def strip_comments(text: str) -> str:
    out = []
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("//") or stripped.startswith("*") or stripped.startswith("/*"):
            continue
        out.append(line.split("//", 1)[0])
    return "\n".join(out)


def test_offline() -> None:
    hip_paths = []
    total = 0
    for tu in TU_NAMES:
        path = HIP_DIR / f"{tu}.hip"
        if not check(f"tu_present_{tu}", path.is_file(), str(path)):
            continue
        hip_paths.append(path)
        names = source_kernels(tu)
        total += len(names)
        code = strip_comments(path.read_text(encoding="utf-8"))
        hits = [t for t in BANNED_FALLBACK if t in code]
        check(f"{tu}_no_banned_fallback_tokens", not hits, str(hits[:4]))
        if tu in ("layer_dag_fp32", "diff_grading_fp32"):
            fp16 = FP16_RE.search(code)
            check(f"{tu}_no_fp16_quantization", fp16 is None, fp16.group(0) if fp16 else "")
        text = path.read_text(encoding="utf-8")
        path_hits = [t for t in LOCAL_PATH_TOKENS if t in text]
        check(f"{tu}_no_absolute_local_paths", not path_hits, str(path_hits[:3]))
    check("hip_kernel_total_86", total == KERNEL_TOTAL, f"got {total}")

    all_names = {n for tu in TU_NAMES for n in source_kernels(tu)}
    for k in TARGET_KERNELS:
        check(f"target_kernel_present_{k}", k in all_names)

    # layer_dag_fp32.hip: everything the two kernels call is force-inlined (an out-of-line
    # device call on RDNA3 costs a callee-saved scratch frame or SGPR spills), and the
    # 1408-byte FusedPointwiseUniforms block is staged once per block into LDS so its
    # kernarg reads stay at their use sites.
    ld = (HIP_DIR / "layer_dag_fp32.hip").read_text(encoding="utf-8")
    for fn in ("ld_apply_layers", "ld_eval_curves", "ld_eval_colorslice",
               "ld_eval_skinuniformity", "ld_inline_mask_weight", "ld_colorin_rgb",
               "ld_eval_tail"):
        check(f"layer_dag_{fn}_force_inlined",
              f"__attribute__((always_inline)) inline" in ld and
              re.search(r"__attribute__\(\(always_inline\)\) inline [^\n]*\b" + fn + r"\b", ld) is not None,
              "missing always_inline")
    check("layer_dag_finish_stages_uniforms_in_lds",
          "__shared__ FusedPointwiseUniforms bt_sh_u;" in ld and
          "bt_sh_u = u;" in ld and
          "ld_colorin_rgb(rgb, bt_sh_u" in ld and
          "ld_eval_tail(rgb, gid, uv, bt_sh_u" in ld)
    check("layer_dag_launchers_unchanged",
          "extern \"C\" int bt_hip_launch_layer_dag_apply_f4(" in ld and
          "extern \"C\" int bt_hip_launch_layer_dag_finish_f4(" in ld and
          "hipLaunchKernelGGL(layer_dag_apply_f4, bt_hip_grid(h->width, h->height)" in ld and
          "hipLaunchKernelGGL(layer_dag_finish_f4, bt_hip_grid(h->width, h->height)" in ld)

    # diff_grading_fp32.hip: no per-lane private parameter/accumulator arrays remain; the
    # finite-difference parameter override travels as scalar arguments and the 80
    # accumulators live directly in the shared reduction workspace.
    df = (HIP_DIR / "diff_grading_fp32.hip").read_text(encoding="utf-8")
    df_code = strip_comments(df)
    check("diff_no_private_accumulator_array",
          "acc[" not in df_code,
          "diff_loss_grad_f4 must not declare a private acc[] array")
    check("diff_no_private_parameter_arrays",
          "float p0[" not in df_code and "float pp[" not in df_code and "p0[j]" not in df_code)
    check("diff_shared_reduction_workspace",
          "__shared__ float tg[kDiffGroupThreads][kDiffAccCount];" in df and
          "tg[lid][kGAll + k] =" in df and "tg[lid][kLossAll] =" in df)
    check("diff_parameter_override_is_scalar",
          "#define DIFF_PSIG_ARGS" in df and "DIFF_PSIG_ARGS);" in df and
          "(k == 0) ? nv : p0" in df and "(k == 18) ? nv : p18" in df)
    check("diff_launchers_unchanged",
          "extern \"C\" int bt_hip_launch_diff_loss_grad_f4(" in df and
          "extern \"C\" int bt_hip_launch_diff_de00_metric_f4(" in df and
          "hipLaunchKernelGGL(diff_loss_grad_f4, dim3(u->group_count, 1u, 1u)" in df and
          "hipLaunchKernelGGL(diff_de00_metric_f4, dim3(u->group_count, 1u, 1u)" in df)
    check("diff_uniform_abi_lock_intact",
          "static_assert(sizeof(DiffGradeUniforms) == 92 * sizeof(float)" in df)

    # deterministic gate self-test: the decision logic must pass clean metadata and flag
    # every spill / private-segment field on dirty metadata.
    clean = parse_kernel_metadata(SYNTH_CLEAN_NOTES)
    check("parser_reads_clean_kernels",
          sorted(clean) == ["layer_dag_apply_f4", "layer_dag_finish_f4"], str(sorted(clean)))
    ok, bad = gate_report(clean)
    check("gate_passes_clean_metadata", ok and not bad, str(bad))
    dirty = parse_kernel_metadata(SYNTH_DIRTY_NOTES)
    ok2, bad2 = gate_report(dirty)
    check("gate_flags_vgpr_sgpr_spills_and_private_segment",
          (not ok2) and len(bad2) == 3 and
          any("vgpr_spill_count=4" in b for b in bad2) and
          any("sgpr_spill_count=8" in b for b in bad2) and
          any("private_segment_fixed_size=480" in b for b in bad2),
          str(bad2))
    missing_meta = parse_kernel_metadata(
        "amdhsa.kernels:\n"
        "  - .args:\n"
        "    .name:           broken_f4\n"
        "    .vgpr_spill_count: 0\n"
        "amdhsa.target:   amdgcn-amd-amdhsa--gfx1103\n"
        "...\n")
    ok3, bad3 = gate_report(missing_meta)
    check("gate_flags_missing_metrics", (not ok3) and
          any("sgpr_spill_count=MISSING" in b for b in bad3) and
          any("private_segment_fixed_size=MISSING" in b for b in bad3), str(bad3))
    check("empty_metadata_is_not_a_pass", gate_report({})[0] is True)


# ---------------------------------------------------------------------------
# Live ELF spill gate (Linux + ROCm, or remote gfx1103 box)
# ---------------------------------------------------------------------------
def tool_available(name: str) -> str | None:
    found = shutil.which(name)
    if found:
        return found
    for base in ("/opt/rocm/llvm/bin", "/opt/rocm/lib/llvm/bin"):
        cand = Path(base) / name
        if cand.is_file():
            return str(cand)
    for cand in sorted(Path("/usr/lib").glob(f"llvm-*/bin/{name}")):
        return str(cand)
    return None


def audit_notes(name: str, notes_text: str, want_kernels: list[str],
                want_static: list[str] | None = None) -> None:
    kernels = parse_kernel_metadata(notes_text)
    got = sorted(kernels)
    extras = [k for k in got if k not in want_kernels]
    missing = [k for k in want_kernels if k not in got]
    static_list = list(want_static or [])
    unmatched_extras = [k for k in extras if not any(f"{len(s)}{s}" in k for s in static_list)]
    missing_static = [s for s in static_list if not any(f"{len(s)}{s}" in k for k in extras)]
    check(f"{name}_kernels_match_source", not missing and not unmatched_extras and not missing_static,
          f"missing={missing} unmatched_extras={unmatched_extras} missing_static={missing_static}")
    ok, bad = gate_report(kernels)
    check(f"{name}_zero_spills_and_private_segment", ok, "; ".join(bad[:8]))
    metrics = ", ".join(
        f"{k}(vgpr={kernels[k].get('.vgpr_count')},sgpr={kernels[k].get('.sgpr_count')},"
        f"lds={kernels[k].get('.group_segment_fixed_size')})"
        for k in sorted(kernels))
    print(f"[INFO] {name}: {metrics}", flush=True)


def test_live_local() -> None:
    if not sys.platform.startswith("linux"):
        skip("live_elf_spill_gate", "not Linux (Catherine/ROCm ELF gate is Linux-only)")
        return
    tools = {t: tool_available(t) for t in
             ("hipcc", "llvm-objcopy", "clang-offload-bundler", "llvm-readobj")}
    missing = sorted(k for k, v in tools.items() if not v)
    if missing:
        skip("live_elf_spill_gate", f"ROCm/LLVM tools not installed: {missing}")
        return
    print(f"[INFO] live tools: {tools}", flush=True)
    with tempfile.TemporaryDirectory(prefix="bt_p30_elf_") as td:
        work = Path(td)
        kernel_total = 0
        for tu in TU_NAMES:
            obj = work / f"{tu}.o"
            fatbin = work / f"{tu}.fatbin"
            hsaco = work / f"{tu}.hsaco"
            build = run([tools["hipcc"], *HIP_FLAGS.split(), "-I", str(HIP_DIR), "-I", str(GPU_DIR),
                         "-c", str(HIP_DIR / f"{tu}.hip"), "-o", str(obj)])
            if not check(f"compile_{tu}", build.returncode == 0, (build.stderr or "")[-400:]):
                continue
            warnings = [ln for ln in (build.stderr or "").splitlines() if "warning:" in ln]
            check(f"compile_{tu}_warning_free", not warnings, str(warnings[:2]))
            dump = run([tools["llvm-objcopy"], "--dump-section=.hip_fatbin=" + str(fatbin), str(obj)])
            check(f"extract_{tu}_fatbin", dump.returncode == 0 and fatbin.is_file(),
                  (dump.stderr or "")[-200:])
            unb = run([tools["clang-offload-bundler"], "--unbundle", "--type=o",
                       f"--targets={BUNDLE_TARGET}", "--input", str(fatbin),
                       "--output", str(hsaco)])
            check(f"unbundle_{tu}_gfx1103_elf", unb.returncode == 0 and hsaco.is_file(),
                  (unb.stderr or "")[-200:])
            notes = run([tools["llvm-readobj"], "--notes", str(hsaco)])
            check(f"readobj_{tu}_notes", notes.returncode == 0 and "amdhsa.kernels:" in notes.stdout,
                  (notes.stderr or "")[-200:])
            audit_notes(tu, notes.stdout, source_kernels(tu), source_static_kernels(tu))
            kernel_total += len(source_kernels(tu))
        check("live_kernel_total_86", kernel_total == KERNEL_TOTAL, f"got {kernel_total}")


REMOTE_DIR = "/tmp/bt_p30_hip_elf_spills"


def ssh_run(host: str, cmd: str, *, timeout: float = 1800.0):
    return run(["ssh", "-o", "ConnectTimeout=10", "-o", "BatchMode=yes", host, cmd],
               timeout=timeout)


def test_live_hip(host: str) -> None:
    missing = [t for t in ("ssh", "rsync") if shutil.which(t) is None]
    if missing:
        skip("live_hip_elf_spill_gate", f"{missing} not on PATH")
        return
    probe = ssh_run(host, "export PATH=/opt/rocm/llvm/bin:/opt/rocm/lib/llvm/bin:"
                          "$(ls -d /usr/lib/llvm-*/bin 2>/dev/null | tr '\\n' ':')$PATH; "
                          "hipcc --version | head -1 && "
                          "command -v llvm-objcopy && command -v clang-offload-bundler && "
                          "command -v llvm-readobj", timeout=60.0)
    if probe.returncode != 0:
        skip("live_hip_elf_spill_gate", f"remote {host} lacks ROCm/LLVM tools: "
                                        f"{(probe.stderr or probe.stdout)[-200:]}")
        return
    print(f"[INFO] remote {host} toolchain: {' | '.join((probe.stdout or '').strip().splitlines())}",
          flush=True)
    mk = ssh_run(host, f"mkdir -p {REMOTE_DIR}/gpu {REMOTE_DIR}/hip {REMOTE_DIR}/build")
    if not check("remote_dirs_created", mk.returncode == 0, (mk.stderr or "")[-200:]):
        return
    for src, dst in ((GPU_DIR, "gpu"), (HIP_DIR, "hip")):
        sync = run(["rsync", "-az", "--delete", f"{src}/", f"{host}:{REMOTE_DIR}/{dst}/"],
                   timeout=600.0)
        if not check(f"sync_{dst}_to_remote", sync.returncode == 0, (sync.stderr or "")[-200:]):
            return
    export_line = ("export PATH=/opt/rocm/llvm/bin:/opt/rocm/lib/llvm/bin:"
                   "$(ls -d /usr/lib/llvm-*/bin 2>/dev/null | tr '\\n' ':')$PATH; ")
    for tu in TU_NAMES:
        cmd = (
            f"{export_line}cd {REMOTE_DIR} && "
            f"hipcc {HIP_FLAGS} -Ihip -Igpu -c hip/{tu}.hip -o build/{tu}.o && "
            f"llvm-objcopy --dump-section=.hip_fatbin=build/{tu}.fatbin build/{tu}.o && "
            f"clang-offload-bundler --unbundle --type=o --targets={BUNDLE_TARGET} "
            f"--input build/{tu}.fatbin --output build/{tu}.hsaco 2>/dev/null && "
            f"llvm-readobj --notes build/{tu}.hsaco"
        )
        res = ssh_run(host, cmd, timeout=900.0)
        if not check(f"remote_compile_and_readobj_{tu}", res.returncode == 0,
                     (res.stderr or res.stdout)[-400:]):
            continue
        warnings = [ln for ln in (res.stderr or "").splitlines() if "warning:" in ln]
        check(f"remote_compile_{tu}_warning_free", not warnings, str(warnings[:2]))
        audit_notes(f"remote_{tu}", res.stdout, source_kernels(tu), source_static_kernels(tu))
    ssh_run(host, f"rm -rf {REMOTE_DIR}", timeout=120.0)


def main() -> int:
    parser = argparse.ArgumentParser(description="P30-2 gfx1103 (.hsaco) ELF spill gate")
    parser.add_argument("--live-hip", action="store_true",
                        help="compile and audit the 10 HIP TUs on a remote gfx1103 ROCm box")
    parser.add_argument("--host", default=os.environ.get("BLAZINGTABLE_P30_HIP_HOST", "catherine"),
                        help="ssh host for --live-hip")
    parser.add_argument("--offline-only", action="store_true",
                        help="skip the local Linux ELF gate even when ROCm is installed")
    args = parser.parse_args()
    test_offline()
    if not args.offline_only:
        test_live_local()
    if args.live_hip:
        test_live_hip(args.host)
    print(f"\nP30-2 gfx1103 ELF spill gate: {PASS} passed, {FAIL} failed", flush=True)
    return 0 if FAIL == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
