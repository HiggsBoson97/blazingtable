#!/usr/bin/env python3
"""P28-B5a — bt::HipEngine: the HIP (ROCm) runtime behind bt::ComputeEngine.

Offline (default, macOS / CI safe) proves the engine surface is real:
  * src/hip/hip_kernels.h declares all 86 'extern "C" int bt_hip_launch_*' launchers
    with parameter lists identical to the definitions in src/hip/*.hip (31 P0 + 22
    core + 33 aux), and a host ABI probe type-checks every one of those declarations
    against src/gpu/gpu_uniforms_portable.h;
  * src/hip/hip_engine.h is pure C++20 (no Apple/Metal/Objective-C/ROCm include) and
    compiles alone from a plain .cpp;
  * the engine drives hipGetDeviceCount / hipGetDeviceProperties / hipStreamCreate,
    loads RAW through bt::load_raw_host and releases the host unpack buffer, audits
    NaN/Inf on the GPU, computes the scope histogram, guards the 14 GiB UMA headroom
    floor at 1536 MiB and refuses an op it cannot run with [HIP_OP_UNSUPPORTED];
  * src/hip/CMakeLists.txt keeps the three kernel OBJECT libraries and adds
    bt_hip_engine linked against bt_hip_kernels + hip::host, with zero fast-math;
  * zero Apple headers, zero banned model tokens, zero absolute workstation paths and
    a clean scripts/check_comment_gate.py run over the new files.

'--live-hip' (or --live) adds the real thing on the headless Ubuntu gfx1103 box
('catherine'): it syncs src/ + the probe, compiles the 86 HIP kernels with hipcc and
the engine + portable core TUs with clang++ (-fno-fast-math -ffp-contract=off), links
the probe against the vendored static LibRaw, then renders a 1600x1200 synthetic Bayer
DNG through the real engine and checks every value the probe reports.
"""
from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
HIP_DIR = ROOT / "src" / "hip"
GPU_DIR = ROOT / "src" / "gpu"
SCRIPTS_DIR = ROOT / "scripts"

KERNELS_H = HIP_DIR / "hip_kernels.h"
ENGINE_H = HIP_DIR / "hip_engine.h"
ENGINE_CPP = HIP_DIR / "hip_engine.cpp"
HELPERS_CPP = HIP_DIR / "hip_engine_helpers.cpp"
SPATIAL_CPP = HIP_DIR / "hip_engine_spatial.cpp"
CMAKE = HIP_DIR / "CMakeLists.txt"
PORTABLE_H = GPU_DIR / "gpu_uniforms_portable.h"
ENGINE_CPP_SOURCES = (ENGINE_CPP, HELPERS_CPP, SPATIAL_CPP)
ENGINE_ALL = (KERNELS_H, ENGINE_H, *ENGINE_CPP_SOURCES)

HIP_KERNEL_TUS = (
    "p0_fp32_kernels.hip",
    "modern_iops_fp32.hip",
    "layer_dag_fp32.hip",
    "diff_grading_fp32.hip",
    "scopes_fp32.hip",
    "ai_fp32_kernels.hip",
    "pro_color_fp32.hip",
    "retouch_fp32.hip",
    "sam31_postprocess_fp32.hip",
    "xtrans_demosaic.hip",
)
EXPECTED_PER_TU = {
    "p0_fp32_kernels.hip": 31,
    "modern_iops_fp32.hip": 12,
    "layer_dag_fp32.hip": 2,
    "diff_grading_fp32.hip": 2,
    "scopes_fp32.hip": 6,
    "ai_fp32_kernels.hip": 4,
    "pro_color_fp32.hip": 4,
    "retouch_fp32.hip": 6,
    "sam31_postprocess_fp32.hip": 18,
    "xtrans_demosaic.hip": 1,
}

# WHY: the launchers HipEngine must really dispatch (the stage list of the issue).
# HW: P30-3 — colorin, toneequal apply, channelmixer, colorequal, sigmoid, agx, filmicrgb and
# HW: grain run inside the fused pointwise segment (one dispatch per stage run, Metal parity),
# HW: so the engine dispatches the fused_pointwise_* launchers for them now.
REQUIRED_LAUNCHES = (
    "rawprepare_rcd_singlepass_sram_f4",
    "xtrans_demosaic_f4",
    "hotpixels_bayer_u16",
    "flip_transpose_tiled_f4",
    "flip_crop_scale_f4",
    "ashift_lens_warp_f4",
    "lens_radial_blur_h_f4",
    "lens_radial_sharpen_v_f4",
    "denoise_dual_sram_f4",
    "cacorrect_rgb_f4",
    "hazeremoval_f4",
    "local_contrast_f4",
    "bilat_l1_1x2_f4",
    "blurs_censor_f4",
    "exposure_inst_f4",
    "toneequal_q4_extract_f4",
    "toneequal_filter_q4_h",
    "toneequal_filter_q4_v",
    "lut3d_apply_f4",
    "colorbalancergb_inst_f4",
    "layer_dag_apply_f4",
    "layer_dag_finish_f4",
    "fused_pointwise_f4",
    "fused_pointwise_pack16",
    "fused_pointwise_pack8",
    "borders_enlarge_f4",
    "colorout_pack16_f4",
    "colorout_pack8_f4",
    "compute_scopes_f4",
)

BANNED_MODELS = ("Depth Anything V2", "CLIP", "LFM3-1.7B")
APPLE_TOKENS = ("#import", "@interface", "@implementation", "@autoreleasepool", "metal_stdlib",
                "MTLDevice", "MTLCommandQueue", "MTLBuffer", "simd_float", "simd_uint",
                "xpc_", "__OBJC__", "dispatch_semaphore", "using namespace metal",
                "texture2d", "[[buffer(", "function_constant")
# WHY: assembled from pieces so this test never contains the literal absolute-path
# WHY: prefixes the privacy gate greps for (make privacy: home dirs + volume mounts).
WORKSTATION_MARKERS = ("/" + "Us" + "ers/", "/" + "Volu" + "mes/", "/" + "ho" + "me/",
                       "/" + "tm" + "p/")
FORBIDDEN_LINUX_LIBS = ("libgtk", "libgdk", "libcairo", "libpango", "libglib", "libX11", "libGL",
                        "libOpenCL", "libonnx", "liblensfun", "libgphoto", "libflickcurl",
                        "libcolord", "libraw", "MetalFX")

REMOTE_HOST = "catherine"
REMOTE_DIR = "~/builds/blazingtable/b5a-hip"
FIXTURE_DNG = "torture.dng"
FIXTURE_W, FIXTURE_H = 1600, 1200

PASS, FAIL = 0, 0


def check(name: str, ok: bool, detail: str = "") -> None:
    global PASS, FAIL
    if ok:
        PASS += 1
        print(f"[PASS] {name}" + (f": {detail}" if detail else ""), flush=True)
    else:
        FAIL += 1
        print(f"[FAIL] {name}" + (f": {detail}" if detail else ""), flush=True)


def run(cmd, *, timeout=3600.0, stdin=None):
    return subprocess.run(cmd, capture_output=True, timeout=timeout, stdin=stdin)


def strip_comments(text: str) -> str:
    out = []
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("//") or stripped.startswith("*") or stripped.startswith("/*"):
            continue
        out.append(line.split("//", 1)[0])
    return "\n".join(out)


def balanced(text: str) -> tuple[bool, str]:
    depth = 0
    for ch in text:
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth < 0:
                return False, "extra closing brace"
    return depth == 0, f"depth={depth}"


def norm_params(raw: str) -> str:
    """Whitespace- and qualification-insensitive parameter list fingerprint."""
    text = re.sub(r"\s+", " ", raw).strip()
    text = text.replace("bt::", "")
    text = re.sub(r"\s*,\s*", ",", text)
    text = re.sub(r"\s*\*\s*", "*", text)
    return text


def hip_launchers() -> dict[str, str]:
    found: dict[str, str] = {}
    for tu in HIP_KERNEL_TUS:
        text = (HIP_DIR / tu).read_text(encoding="utf-8")
        for m in re.finditer(r'extern\s+"C"\s+int\s+(bt_hip_launch_\w+)\s*\(([\s\S]*?)\)\s*\{', text):
            found[m.group(1)] = norm_params(m.group(2))
    return found


def header_launchers() -> dict[str, str]:
    text = KERNELS_H.read_text(encoding="utf-8")
    found: dict[str, str] = {}
    for m in re.finditer(r'extern\s+"C"\s+int\s+(bt_hip_launch_\w+)\s*\(([\s\S]*?)\)\s*;', text):
        found[m.group(1)] = norm_params(m.group(2))
    return found


# EXT: offline (macOS / CI safe) checks below; everything live needs ssh + ROCm.


def test_files_present() -> None:
    for path in ENGINE_ALL + (CMAKE, PORTABLE_H):
        check(f"file_present_{path.name}", path.is_file(), str(path))


def test_launcher_surface() -> None:
    tu = hip_launchers()
    hdr = header_launchers()
    check("kernels_h_declares_86_launchers", len(hdr) == 86, f"got {len(hdr)}")
    check("hip_tus_define_86_launchers", len(tu) == 86, f"got {len(tu)}")
    check("kernels_h_launcher_names_match", set(hdr) == set(tu),
          f"diff={sorted(set(hdr) ^ set(tu))}")
    mismatched = [n for n in sorted(set(hdr) & set(tu)) if hdr[n] != tu[n]]
    check("kernels_h_parameter_lists_match_definitions", not mismatched,
          "; ".join(mismatched[:4]))
    counts = {}
    for t in HIP_KERNEL_TUS:
        text = (HIP_DIR / t).read_text(encoding="utf-8")
        counts[t] = len(re.findall(r'extern\s+"C"\s+int\s+bt_hip_launch_\w+\s*\(', text))
    check("hip_launcher_split_31_22_33", counts == EXPECTED_PER_TU, str(counts))
    text = KERNELS_H.read_text(encoding="utf-8")
    decl_lines = [ln for ln in text.splitlines()
                  if ln.startswith('extern "C" int bt_hip_launch_')]
    check("kernels_h_declarations_are_extern_c", len(decl_lines) == 86, str(len(decl_lines)))
    check("kernels_h_balanced", balanced(strip_comments(text))[0], balanced(strip_comments(text))[1])


def test_kernels_h_is_hip_only() -> None:
    text = KERNELS_H.read_text(encoding="utf-8")
    banned = [tok for tok in APPLE_TOKENS if tok in text]
    check("kernels_h_no_apple_or_metal_tokens", not banned, str(banned))
    check("kernels_h_includes_portable_abi", '"../gpu/gpu_uniforms_portable.h"' in text)
    check("kernels_h_defines_amd_platform_selector", "#define __HIP_PLATFORM_AMD__ 1" in text)
    check("kernels_h_has_host_stub_hook", "BT_HIP_KERNELS_HOST_STUB_TYPES" in text)


def test_engine_header_is_portable() -> None:
    text = ENGINE_H.read_text(encoding="utf-8")
    includes = {line.strip() for line in text.splitlines()
                if line.strip().startswith("#include")}
    allowed = {'#include "gpu/compute_engine.h"', '#include "gpu/gpu_uniforms_portable.h"',
               "#include <cstddef>", "#include <cstdint>", "#include <memory>",
               "#include <string>"}
    check("engine_h_includes_are_portable", includes <= allowed, str(sorted(includes - allowed)))
    banned = [tok for tok in APPLE_TOKENS if tok in text]
    check("engine_h_no_apple_or_metal_tokens", not banned, str(banned))
    check("engine_h_no_hip_include", "<hip/" not in text and '"hip_kernels.h"' not in text)
    check("engine_h_inherits_compute_engine", "class HipEngine : public ComputeEngine" in text)
    check("engine_h_backend_name_is_hip", 'return "hip";' in text)
    for hook in ("bool init(std::string& err)", "bool load_raw(const std::string& path",
                 "void set_preloaded_raw(LoadedRaw&& raw)", "const RawImageInfo& raw_info() const",
                 "const DecodeDiagnostic& raw_diagnostic() const", "bool has_raw() const",
                 "bool process(const PipeState& state", "const void* output_pixels() const",
                 "uint32_t output_width() const", "uint32_t output_height() const",
                 "const float* linear_hdr_pixels() const",
                 "bool copy_scopes_histogram(uint32_t out_hist1024[1024]) const",
                 "std::string device_summary() const"):
        check("engine_h_declares_" + hook.split("(")[0].split()[-1].replace("&", ""),
              hook in text)
    check("engine_h_ram_floor_default_1536", "kDefaultRamFloorMb = 1536.0" in text)
    check("engine_h_capability_flags_honest",
          "supports_drawable_present() const noexcept override { return false; }" in text
          and "supports_ai_masks() const noexcept override { return false; }" in text
          and "supports_drawn_masks() const noexcept override { return false; }" in text
          and "supports_retouch() const noexcept override { return false; }" in text
          and "supports_gpu_scopes() const noexcept override { return true; }" in text
          and "supports_lut3d() const noexcept override { return true; }" in text)
    check("engine_h_balanced", balanced(strip_comments(text))[0])


def test_engine_sources() -> None:
    text = "\n".join(p.read_text(encoding="utf-8") for p in ENGINE_CPP_SOURCES)
    stripped = strip_comments(text)
    banned = [tok for tok in APPLE_TOKENS if tok in stripped]
    check("engine_sources_no_apple_or_metal_tokens", not banned, str(banned))
    check("engine_sources_include_kernels_h", '"hip/hip_kernels.h"' in text)
    check("engine_queries_hip_device_count", "hipGetDeviceCount" in text)
    check("engine_queries_device_properties", "hipGetDeviceProperties" in text)
    check("engine_reports_gcn_arch", "gcnArchName" in text)
    check("engine_creates_stream", "hipStreamCreateWithFlags" in text)
    check("engine_uses_load_raw_host", "bt::load_raw_host" in text)
    check("engine_frees_host_unpack_buffer", "bt::free_loaded_raw_host" in text)
    check("engine_pins_zero_copy_readback", "hipHostMalloc" in text)
    check("engine_audits_nan_inf",
          "nan_count" in text and "inf_count" in text and "audit_dev" in text)
    check("engine_ram_guard_uses_platform_available_ram",
          "ram_headroom_ok" in text and "available_ram_mb" in text)
    check("engine_fails_loud_on_unsupported_op", "HIP_OP_UNSUPPORTED" in text)
    check("engine_fails_loud_on_low_memory", "HIP_LOW_MEMORY" in text)
    check("engine_has_scratch_cap", "HIP_SCRATCH_CAP" in text)
    launch_names = set(re.findall(r"bt_hip_launch_(\w+)\s*\(", text))
    missing = [n for n in REQUIRED_LAUNCHES if n not in launch_names]
    check("engine_dispatches_required_kernels", not missing, str(missing))
    declared = {n[len("bt_hip_launch_"):] for n in hip_launchers()}
    unknown = sorted(launch_names - declared)
    check("engine_only_calls_declared_launchers", not unknown, str(unknown))
    for p in ENGINE_CPP_SOURCES:
        body = strip_comments(p.read_text(encoding="utf-8"))
        ok, why = balanced(body)
        check(f"balanced_{p.name}", ok, why)
    check("engine_sources_report_dispatch_count", "stats.dispatch_count" in text)
    check("engine_sources_report_spatial_passes", "stats.spatial_passes" in text)
    check("engine_no_fast_math_flags", "fast_math" not in text and "-Ofast" not in text)
    check("engine_extracts_lut3d_layers_into_lut3d_pass",
          "LAYER_OP_LUT3D" in text and text.count("bt_hip_launch_lut3d_apply_f4") >= 2,
          str(text.count("bt_hip_launch_lut3d_apply_f4")))
    check("engine_dispatches_layer_dag_finish",
          "bt_hip_launch_layer_dag_finish_f4" in text)
    check("engine_rejects_layer_mask_buffer_slots", "LAYER_FLAG_MASK_BUFFER" in text)
    check("engine_reserve_allocates_before_release",
          text.index("const hipError_t e = host_pinned ? hipHostMalloc")
          < text.index("free_buf(b);\n    b.ptr = p;"))
    check("engine_never_stores_device_pointer_in_loaded_raw",
          "in.raw_buffer = raw_dev.ptr" not in text)
    check("engine_frees_host_buffer_on_every_adopt_path",
          text.count("bt::free_loaded_raw_host(in)") >= 4,
          str(text.count("bt::free_loaded_raw_host(in)")))
    check("engine_has_raw_reads_device_plane",
          "impl_->raw_dev.ptr != nullptr" in text)


def test_cmake() -> None:
    text = CMAKE.read_text(encoding="utf-8")
    code = "\n".join(line.split("#", 1)[0] for line in text.splitlines())
    check("cmake_keeps_p0_object_library",
          "add_library(bt_hip_p0 OBJECT p0_fp32_kernels.hip)" in text
          and "PROPERTIES LANGUAGE HIP" in text)
    check("cmake_keeps_core_and_aux_object_libraries",
          "add_library(bt_hip_core OBJECT" in text and "add_library(bt_hip_aux OBJECT" in text)
    check("cmake_keeps_aggregate_interface_target",
          "add_library(bt_hip_kernels INTERFACE)" in text
          and "target_link_libraries(bt_hip_kernels INTERFACE bt_hip_p0 bt_hip_core bt_hip_aux)"
          in text)
    check("cmake_declares_bt_hip_engine",
          "add_library(bt_hip_engine STATIC" in text and "hip_engine.cpp" in text
          and "hip_engine_helpers.cpp" in text and "hip_engine_spatial.cpp" in text)
    check("cmake_engine_links_kernels_and_hip_runtime",
          "target_link_libraries(bt_hip_engine PUBLIC bt_hip_kernels hip::host)" in text)
    check("cmake_never_adds_fast_math",
          all(tok not in code for tok in ("-ffast-math", "--use_fast_math", "-Ofast")))
    check("cmake_pins_ieee_fp32_flags", "-fno-fast-math -ffp-contract=off" in code)
    check("cmake_documents_cmake_4_2_hipcc_wrapper_deprecation",
          "-DCMAKE_HIP_COMPILER=hipcc" in text and "Do **NOT**" in text)
    check("cmake_default_arch_gfx1103", 'set(BT_HIP_ARCH "gfx1103"' in text)


def test_privacy_and_comment_gate() -> None:
    for p in ENGINE_ALL:
        text = p.read_text(encoding="utf-8")
        hits = [m for m in WORKSTATION_MARKERS if m in text]
        check(f"no_workstation_paths_{p.name}", not hits, str(hits))
        banned = [tok for tok in BANNED_MODELS if tok in text]
        check(f"no_banned_models_{p.name}", not banned, str(banned))
    if not (SCRIPTS_DIR / "check_comment_gate.py").is_file():
        check("comment_gate_script_present", False, "scripts/check_comment_gate.py missing")
        return
    sys.path.insert(0, str(SCRIPTS_DIR))
    try:
        import check_comment_gate as gate  # type: ignore
    except Exception as exc:  # pragma: no cover
        check("comment_gate_importable", False, str(exc))
        return
    for p in (*ENGINE_ALL, CMAKE):
        text = p.read_text(encoding="utf-8")
        added = set(range(1, len(text.splitlines()) + 1))
        findings = gate.evaluate_file(str(p), text, added)
        check(f"comment_gate_clean_{p.name}", not findings, str(findings[:3]))


def test_test_file_is_privacy_clean() -> None:
    # WHY: make privacy greps EVERY tracked file, this suite and its embedded probe
    # WHY: included, so no absolute path prefix may appear even as a search pattern.
    text = Path(__file__).read_text(encoding="utf-8")
    literals = ("/" + "Us" + "ers/", "/" + "Volu" + "mes/")
    hits = [m for m in literals if m in text]
    check("test_source_has_no_literal_workstation_prefix", not hits, str(hits))
    embedded = PROBE_SRC + FIXTURE_SRC + BUILD_SH + SIMD_STUB
    hits2 = [m for m in WORKSTATION_MARKERS if m in embedded]
    check("embedded_sources_have_no_absolute_paths", not hits2, str(hits2))
    check("build_script_uses_relative_remote_dir",
          'cd "$(dirname "$0")"' in BUILD_SH
          and not any(m in BUILD_SH for m in WORKSTATION_MARKERS))


HOST_ABI_PROBE = r"""// P28-B5a host ABI probe — type-checks all 86 bt_hip_launch_* declarations against
// the portable uniform ABI without a ROCm install (no device code is linked).
#include "gpu/gpu_uniforms_portable.h"

#define BT_HIP_KERNELS_HOST_STUB_TYPES 1
typedef bt_float4 float4;
typedef bt_float2 float2;
typedef struct { unsigned short x, y, z, w; } ushort4;
typedef struct { unsigned char x, y, z, w; } uchar4;
typedef unsigned short ushort;
typedef unsigned char uchar;
typedef unsigned int uint;
typedef unsigned long ulong;
struct __half { unsigned short bits; };
typedef void* hipStream_t;

#include "hip/hip_kernels.h"

static_assert(sizeof(bt::RawPrepFP32Uniforms) == 80, "RawPrepFP32Uniforms drift");
static_assert(sizeof(bt::ColorInUniforms) == 112, "ColorInUniforms drift");
static_assert(sizeof(bt::ColorOutUniforms) == 160, "ColorOutUniforms drift");
static_assert(sizeof(bt::AgXUniforms) == 176, "AgXUniforms drift");
static_assert(sizeof(bt::ExposureInstUniforms) == 32, "ExposureInstUniforms drift");
static_assert(sizeof(bt::LocalContrastUniforms) == 32, "LocalContrastUniforms drift");
static_assert(sizeof(bt::BordersUniforms) == 48, "BordersUniforms drift");
static_assert(sizeof(bt::LayerDagUniforms) == 48, "LayerDagUniforms drift");
static_assert(sizeof(bt::GrainDitherUniforms) == 32, "GrainDitherUniforms drift");

int main() {
  // Taking the address of every declaration proves each one is a distinct, complete
  // function type carrying the exact parameter list the .hip definitions have.
  const void* fns[] = {
"""


def test_host_abi_probe() -> None:
    cxx = shutil.which("clang++") or shutil.which("g++")
    check("host_cxx_available", cxx is not None, cxx or "no clang++/g++ on PATH")
    if not cxx:
        return
    names = sorted(header_launchers())
    body = HOST_ABI_PROBE + ",\n".join(f"      (const void*)&{n}" for n in names) + (
        "\n  };\n  return fns[0] == nullptr ? 1 : 0;\n}\n")
    with tempfile.TemporaryDirectory(prefix="bt_p28b_b5a_abi_") as tmp:
        src = Path(tmp) / "abi_probe.cpp"
        src.write_text(body, encoding="utf-8")
        obj = Path(tmp) / "abi_probe.o"
        proc = run([cxx, "-std=c++20", "-fno-fast-math", "-I", str(ROOT / "src"),
                    "-c", str(src), "-o", str(obj)], timeout=900.0)
        check("host_abi_probe_compiles", proc.returncode == 0,
              (proc.stderr or b"").decode()[-400:])


def test_engine_header_standalone_compile() -> None:
    cxx = shutil.which("clang++") or shutil.which("g++")
    if not cxx:
        check("engine_header_standalone_skipped", True, "no host compiler")
        return
    src_text = (
        '// A plain .cpp must be able to include the HIP engine header: no Apple, Metal,\n'
        '// Objective-C or ROCm header may leak out of it.\n'
        '#include "hip/hip_engine.h"\n'
        "int main() {\n"
        "  bt::HipEngine* engine = nullptr;\n"
        "  (void)engine;\n"
        "  return bt::HipEngine::kDefaultRamFloorMb == 1536.0 ? 0 : 1;\n"
        "}\n"
    )
    with tempfile.TemporaryDirectory(prefix="bt_p28b_b5a_hdr_") as tmp:
        src = Path(tmp) / "plain.cpp"
        src.write_text(src_text, encoding="utf-8")
        obj = Path(tmp) / "plain.o"
        proc = run([cxx, "-std=c++20", "-fno-fast-math", "-I", str(ROOT / "src"), "-c",
                    str(src), "-o", str(obj)], timeout=900.0)
        check("engine_h_includable_from_plain_cpp", proc.returncode == 0,
              (proc.stderr or b"").decode()[-400:])


def test_no_apple_headers_anywhere() -> None:
    for p in (KERNELS_H, ENGINE_H, HELPERS_CPP, SPATIAL_CPP):
        text = p.read_text(encoding="utf-8")
        includes = {line.strip() for line in text.splitlines()
                    if line.strip().startswith("#include")}
        bad = sorted(i for i in includes if "metal/" in i or "silicon/" in i)
        check(f"no_apple_includes_{p.name}", not bad, str(bad))


# EXT: live checks — these need ssh to the gfx1103 host and a ROCm 7.1 install.


PROBE_SRC = r'''// P28-B5a live probe — drives bt::HipEngine on the real gfx1103 device.
#include "hip/hip_engine.h"

#include "core/raw_loader.h"
#include "core/time_util.h"
#include "core/types.h"
#include "platform/platform_compat.h"
#include "silicon/media_export.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace {

void kv(const char* k, const std::string& v) {
  std::printf("%s=%s\n", k, v.c_str());
  std::fflush(stdout);
}
void kvd(const char* k, double v) { kv(k, std::to_string(v)); }
void kvi(const char* k, long long v) { kv(k, std::to_string(v)); }
void kvb(const char* k, bool v) { kv(k, v ? "1" : "0"); }

uint64_t fnv1a(const void* data, size_t n) {
  const uint8_t* p = static_cast<const uint8_t*>(data);
  uint64_t h = 14695981039346656037ULL;
  for (size_t i = 0; i < n; ++i) { h ^= p[i]; h *= 1099511628211ULL; }
  return h;
}

/// Mean of the packed output in 0..1 (a black frame or a fully clipped frame is a bug).
bool luma_stats(const void* packed, uint32_t w, uint32_t h, bool pack16, double& mean,
                uint32_t& distinct) {
  if (!packed || w == 0 || h == 0) return false;
  const size_t n = size_t(w) * h;
  double acc = 0.0;
  uint64_t seen[64] = {0};
  uint32_t buckets = 0;
  const double inv = pack16 ? (1.0 / 65535.0) : (1.0 / 255.0);
  for (size_t i = 0; i < n; ++i) {
    double r, g, b;
    if (pack16) {
      const uint16_t* p = static_cast<const uint16_t*>(packed) + i * 4;
      r = p[0] * inv; g = p[1] * inv; b = p[2] * inv;
    } else {
      const uint8_t* p = static_cast<const uint8_t*>(packed) + i * 4;
      r = p[0] * inv; g = p[1] * inv; b = p[2] * inv;
    }
    const double y = 0.2126 * r + 0.7152 * g + 0.0722 * b;
    acc += y;
    const uint32_t bin = uint32_t(std::min(63.0, std::max(0.0, y * 64.0)));
    if ((seen[bin / 64] & (1ULL << (bin % 64))) == 0) {
      seen[bin / 64] |= (1ULL << (bin % 64));
      ++buckets;
    }
  }
  mean = acc / double(n);
  distinct = buckets;
  return true;
}

bool write_png16_rgb(const std::string& path, const void* packed, uint32_t w, uint32_t h,
                     std::string& err) {
  // media_export_linux.cpp reads the engine's packed RGBA16 (ushort4) rows directly and
  // writes RGB16 PNG rows from them, so the engine buffer goes in untouched.
  double ms = 0.0;
  return bt::export_image_media_engine(path, bt::ExportFormat::PNG16, packed, w, h,
                                       bt::OutputColorSpace::SRGB, 100.0f, ms, err);
}

void write_cube_look(const std::string& path, int n) {
  std::FILE* f = std::fopen(path.c_str(), "w");
  if (!f) return;
  std::fprintf(f, "TITLE \"p28b5a probe lut\"\nLUT_3D_SIZE %d\n", n);
  for (int b = 0; b < n; ++b)
    for (int g = 0; g < n; ++g)
      for (int r = 0; r < n; ++r) {
        const float fr = float(r) / float(n - 1);
        const float fg = float(g) / float(n - 1);
        const float fb = float(b) / float(n - 1);
        auto curve = [](float v) { return std::pow(v, 0.94f) * 0.98f + 0.01f * v * v; };
        std::fprintf(f, "%.6f %.6f %.6f\n", curve(fr), curve(fg), curve(fb) * 0.985f);
      }
  std::fclose(f);
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 3) {
    std::printf("usage: b5a_probe <fixture.dng> <out_dir>\n");
    return 2;
  }
  const std::string dng = argv[1];
  const std::string outdir = argv[2];
  const std::string lut_path = outdir + "/probe_look.cube";
  write_cube_look(lut_path, 9);

  bt::HipEngine eng;
  std::string err;
  const bool init_ok = eng.init(err);
  kvb("init_ok", init_ok);
  kv("init_err", err);
  kv("backend_name", eng.backend_name());
  kv("device_summary", eng.device_summary());
  kvb("cap_drawable_present", eng.supports_drawable_present());
  kvb("cap_gpu_scopes", eng.supports_gpu_scopes());
  kvb("cap_lut3d", eng.supports_lut3d());
  kvb("cap_drawn_masks", eng.supports_drawn_masks());
  kvb("cap_ai_masks", eng.supports_ai_masks());
  kvb("cap_retouch", eng.supports_retouch());
  kvb("cap_zero_copy_unified", eng.supports_zero_copy_unified_memory());
  kvd("ram_available_mb", bt::platform::available_ram_mb());
  kvd("ram_floor_default_mb", eng.ram_floor_mb());
  if (!init_ok) return 3;

  const bool load_ok = eng.load_raw(dng, err);
  kvb("load_ok", load_ok);
  kv("load_err", err);
  kv("decode_backend", eng.raw_diagnostic().backend == bt::RawBackend::LibRaw ? "libraw" : "other");
  if (!load_ok) return 4;
  kvi("raw_w", eng.raw_info().raw_width);
  kvi("raw_h", eng.raw_info().raw_height);
  kvi("active_w", eng.raw_info().width);
  kvi("active_h", eng.raw_info().height);
  kvb("has_raw", eng.has_raw());

  // ---- 2. low-memory guard fails loud (first heavy allocation of this engine) --
  {
    bt::PipeState big;
    eng.set_ram_floor_mb(1.0e9);  // 1 PB: above any real headroom
    kvd("ram_floor_override_mb", eng.ram_floor_mb());
    bt::PipeStats s3{};
    err.clear();
    const bool gok = eng.process(big, 0, 0, true, s3, err);
    kvb("lowmem_render_ok", gok);
    kv("lowmem_err", err);
    kvb("lowmem_err_tagged", err.find("HIP_LOW_MEMORY") != std::string::npos);
    eng.set_ram_floor_mb(bt::HipEngine::kDefaultRamFloorMb);
    kvd("ram_floor_restored_mb", eng.ram_floor_mb());
  }


  // ---- 1. neutral default render ------------------------------------------------
  bt::PipeState neutral;
  bt::PipeStats st{};
  err.clear();
  const bool neutral_ok = eng.process(neutral, 0, 0, true, st, err);
  kvb("neutral_ok", neutral_ok);
  kv("neutral_err", err);
  if (!neutral_ok) return 5;
  kvi("neutral_w", eng.output_width());
  kvi("neutral_h", eng.output_height());
  kvi("neutral_dispatch", st.dispatch_count);
  kvi("neutral_spatial", st.spatial_passes);
  kvi("neutral_nan", st.nan_count);
  kvi("neutral_inf", st.inf_count);
  kvb("neutral_fp32", st.fp32_pipeline);
  kvb("neutral_used_fusion", st.used_fusion);
  kvd("neutral_gpu_ms", st.gpu_ms);
  kvd("neutral_wall_ms", st.wall_ms);
  kvd("neutral_peak_rss_mb", st.peak_rss_mb);
  double nm = 0.0;
  uint32_t nd = 0;
  luma_stats(eng.output_pixels(), eng.output_width(), eng.output_height(), true, nm, nd);
  kvd("neutral_mean_luma", nm);
  kvi("neutral_luma_buckets", nd);
  const uint64_t neutral_hash =
      fnv1a(eng.output_pixels(), size_t(eng.output_width()) * eng.output_height() * 8u);
  kvi("neutral_hash", static_cast<long long>(neutral_hash));
  {
    std::string werr;
    const bool wok = write_png16_rgb(outdir + "/b5a_neutral.png", eng.output_pixels(),
                                     eng.output_width(), eng.output_height(), werr);
    kvb("neutral_png_ok", wok);
    kv("neutral_png_err", werr);
  }
  {
    uint32_t hist[1024];
    const bool hok = eng.copy_scopes_histogram(hist);
    kvb("hist_ok", hok);
    uint64_t total = 0;
    uint32_t nonzero = 0;
    for (int i = 0; i < 1024; ++i) {
      total += hist[i];
      if (hist[i] != 0) ++nonzero;
    }
    const uint64_t sampled = uint64_t((eng.output_width() + 1) / 2) *
                             uint64_t((eng.output_height() + 1) / 2);
    kvi("hist_total", static_cast<long long>(total));
    kvi("hist_expected_total", static_cast<long long>(sampled * 4u));
    kvi("hist_nonzero_bins", nonzero);
  }

  // ---- 3. multi-op stack -------------------------------------------------------
  bt::PipeState stack = neutral;
  stack.temperature.override_wb = true;
  stack.temperature.mul[0] = 1.06f;
  stack.temperature.mul[1] = 1.00f;
  stack.temperature.mul[2] = 0.94f;
  stack.exposure.enabled = true;
  stack.exposure.ev = 0.65f;
  stack.exposure.black = 0.002f;
  stack.toneequal.enabled = true;
  stack.toneequal.ev[0] = -0.35f;
  stack.toneequal.ev[2] = 0.10f;
  stack.toneequal.ev[4] = 0.22f;
  stack.toneequal.ev[6] = -0.08f;
  stack.colorbalancergb.enabled = true;
  stack.colorbalancergb.shadows_Y = 0.06f;
  stack.colorbalancergb.midtones_C = 0.05f;
  stack.colorbalancergb.highlights_Y = 0.08f;
  stack.colorbalancergb.global_C = 0.10f;
  stack.colorbalancergb.vibrance = 0.15f;
  stack.agx.enabled = true;
  stack.sigmoid.enabled = true;
  stack.sigmoid.middle_grey_contrast = 1.35f;
  stack.filmicrgb.enabled = true;
  stack.filmicrgb.contrast = 1.15f;
  stack.contrastntexture.enabled = true;
  stack.contrastntexture.gain_coarse = 1.12f;
  stack.contrastntexture.gain_medium = 1.05f;
  stack.contrastntexture.gain_fine = 1.0f;
  stack.grain.enabled = true;
  stack.grain.strength = 18.0f;
  stack.dither.enabled = true;
  stack.lut3d.enabled = true;
  stack.lut3d.filepath = lut_path;
  stack.lut3d.colorspace = 2;  // Rec2020: the LUT runs linear in the working space
  stack.borders.enabled = true;
  stack.borders.size = 0.02f;
  stack.borders.color[0] = 0.9f;
  stack.borders.color[1] = 0.9f;
  stack.borders.color[2] = 0.85f;

  bt::PipeStats s1{};
  err.clear();
  const bool stack_ok = eng.process(stack, 0, 0, true, s1, err);
  kvb("stack_ok", stack_ok);
  kv("stack_err", err);
  if (!stack_ok) return 6;
  kvi("stack_w", eng.output_width());
  kvi("stack_h", eng.output_height());
  kvi("stack_dispatch", s1.dispatch_count);
  kvi("stack_nan", s1.nan_count);
  kvi("stack_inf", s1.inf_count);
  kvd("stack_gpu_ms", s1.gpu_ms);
  kvd("stack_wall_ms", s1.wall_ms);
  kvd("stack_peak_rss_mb", s1.peak_rss_mb);
  const uint64_t stack_hash =
      fnv1a(eng.output_pixels(), size_t(eng.output_width()) * eng.output_height() * 8u);
  kvi("stack_hash", static_cast<long long>(stack_hash));
  double sm = 0.0;
  uint32_t sd = 0;
  luma_stats(eng.output_pixels(), eng.output_width(), eng.output_height(), true, sm, sd);
  kvd("stack_mean_luma", sm);
  kvi("stack_luma_buckets", sd);
  kvb("stack_differs_from_neutral", stack_hash != neutral_hash);
  {
    std::string werr;
    const bool wok = write_png16_rgb(outdir + "/b5a_stack.png", eng.output_pixels(),
                                     eng.output_width(), eng.output_height(), werr);
    kvb("stack_png_ok", wok);
    kv("stack_png_err", werr);
  }
  {
    bt::PipeStats s2{};
    err.clear();
    const bool again = eng.process(stack, 0, 0, true, s2, err);
    kvb("stack_repeat_ok", again);
    const uint64_t h2 =
        fnv1a(eng.output_pixels(), size_t(eng.output_width()) * eng.output_height() * 8u);
    kvi("stack_repeat_hash", static_cast<long long>(h2));
    kvb("stack_repeat_bit_identical", h2 == stack_hash);
  }

  // ---- 4. multi-layer DAG render ----------------------------------------------
  {
    bt::PipeState dag = neutral;
    bt::ExposureParams e1;
    e1.enabled = true;
    e1.ev = 0.5f;
    e1.multi_name = "base";
    bt::ColorBalanceRGBParams cb1;
    cb1.enabled = true;
    cb1.global_C = 0.12f;
    cb1.shadows_Y = 0.05f;
    cb1.multi_name = "grade";
    bt::ToneEqualParams te1;
    te1.enabled = true;
    te1.ev[3] = 0.18f;
    te1.multi_name = "tone";
    dag.layers.push_back(bt::layer_instance_from_exposure(e1));
    dag.layers.push_back(bt::layer_instance_from_colorbalancergb(cb1));
    dag.layers.push_back(bt::layer_instance_from_toneequal(te1));
    bt::PipeStats sd2{};
    err.clear();
    const bool dag_ok = eng.process(dag, 0, 0, true, sd2, err);
    kvb("dag_ok", dag_ok);
    kv("dag_err", err);
    if (dag_ok) {
      kvi("dag_w", eng.output_width());
      kvi("dag_h", eng.output_height());
      kvi("dag_dispatch", sd2.dispatch_count);
      kvi("dag_nan", sd2.nan_count);
      kvi("dag_inf", sd2.inf_count);
      const uint64_t dh = fnv1a(eng.output_pixels(),
                                size_t(eng.output_width()) * eng.output_height() * 8u);
      kvi("dag_hash", static_cast<long long>(dh));
      double dm = 0.0;
      uint32_t dd = 0;
      luma_stats(eng.output_pixels(), eng.output_width(), eng.output_height(), true, dm, dd);
      kvd("dag_mean_luma", dm);
      kvi("dag_luma_buckets", dd);
      kvb("dag_differs_from_neutral", dh != neutral_hash);
    }
  }

  // ---- 5. a LUT3D layer inside the stack must be applied, never dropped ------
  {
    bt::PipeState with_lut = neutral;
    bt::ExposureParams e2;
    e2.enabled = true;
    e2.ev = 0.4f;
    e2.multi_name = "base";
    bt::Lut3DParams lut_layer;
    lut_layer.enabled = true;
    lut_layer.filepath = lut_path;
    lut_layer.colorspace = 2;
    bt::ColorBalanceRGBParams cb2;
    cb2.enabled = true;
    cb2.global_C = 0.10f;
    cb2.multi_name = "grade";
    with_lut.layers.push_back(bt::layer_instance_from_exposure(e2));
    with_lut.layers.push_back(bt::layer_instance_from_lut3d(lut_layer));
    with_lut.layers.push_back(bt::layer_instance_from_colorbalancergb(cb2));
    bt::PipeStats s5{};
    err.clear();
    const bool lut_ok = eng.process(with_lut, 0, 0, true, s5, err);
    kvb("dag_lut_ok", lut_ok);
    kv("dag_lut_err", err);
    if (lut_ok) {
      const uint64_t lh = fnv1a(eng.output_pixels(),
                                size_t(eng.output_width()) * eng.output_height() * 8u);
      kvi("dag_lut_hash", static_cast<long long>(lh));
      kvi("dag_lut_nan", s5.nan_count);
      kvi("dag_lut_inf", s5.inf_count);
      kvi("dag_lut_dispatch", s5.dispatch_count);
      // same stack with the LUT3D layer disabled must differ
      bt::PipeState no_lut = neutral;
      no_lut.layers.push_back(bt::layer_instance_from_exposure(e2));
      lut_layer.enabled = false;
      no_lut.layers.push_back(bt::layer_instance_from_lut3d(lut_layer));
      no_lut.layers.push_back(bt::layer_instance_from_colorbalancergb(cb2));
      bt::PipeStats s6{};
      err.clear();
      const bool nolut_ok = eng.process(no_lut, 0, 0, true, s6, err);
      kvb("dag_nolut_ok", nolut_ok);
      const uint64_t nh = fnv1a(eng.output_pixels(),
                                size_t(eng.output_width()) * eng.output_height() * 8u);
      kvi("dag_nolut_hash", static_cast<long long>(nh));
      kvb("dag_lut_layer_applied", lh != nh && lh != 0ULL);
    }
  }

  // ---- 6. an op the backend cannot run fails loud ----------------------------
  {
    bt::PipeState hdr = neutral;
    hdr.soft_proof.enabled = true;
    bt::PipeStats s4{};
    err.clear();
    const bool sok = eng.process(hdr, 0, 0, true, s4, err);
    kvb("unsupported_render_ok", sok);
    kv("unsupported_err", err);
    kvb("unsupported_err_tagged", err.find("HIP_OP_UNSUPPORTED") != std::string::npos);
  }

  // ---- 7. tight budget report -------------------------------------------------
  kvd("final_ram_available_mb", bt::platform::available_ram_mb());
  kvd("final_peak_rss_mb", bt::platform::current_rss_mb());
  kvb("probe_done", true);
  return 0;
}
'''

FIXTURE_SRC = r'''#!/usr/bin/env python3
"""Synthetic 14-bit RGGB Bayer DNG fixture for the P28-B5a live probe."""
from __future__ import annotations
import struct, sys
from pathlib import Path


def write_synthetic_dng(path: Path, w: int, h: int) -> None:
    black, white = 512.0, 16383.0
    span = white - black
    pixels = bytearray()
    for y in range(h):
        v = (y + 0.5) / h
        for x in range(w):
            u = (x + 0.5) / w
            r = 0.20 + 0.70 * u
            g = 0.30 + 0.50 * v
            b = 0.10 + 0.45 * (0.5 * (u + v))
            if (y % 2 == 0) and (x % 2 == 0):
                sig = r * 0.50
            elif (y % 2 == 1) and (x % 2 == 1):
                sig = b * 0.625
            else:
                sig = g
            dn = int(round(black + sig * span))
            pixels.extend(struct.pack("<H", max(0, min(16383, dn))))

    entries: list[tuple[int, int, bytes]] = [
        (254, 4, struct.pack("<I", 0)),
        (256, 4, struct.pack("<I", w)),
        (257, 4, struct.pack("<I", h)),
        (258, 3, struct.pack("<H", 16)),
        (259, 3, struct.pack("<H", 1)),
        (262, 3, struct.pack("<H", 32803)),
        (271, 2, b"BTProbeTest\x00"),
        (272, 2, b"SyntheticBayer\x00"),
        (273, 4, struct.pack("<I", 0)),
        (274, 3, struct.pack("<H", 1)),
        (277, 3, struct.pack("<H", 1)),
        (278, 4, struct.pack("<I", h)),
        (279, 4, struct.pack("<I", len(pixels))),
        (284, 3, struct.pack("<H", 1)),
        (305, 2, b"blazingtable p28b b5a probe\x00"),
        (33421, 3, struct.pack("<HH", 2, 2)),
        (33422, 1, bytes([0, 1, 1, 2])),
        (34855, 3, struct.pack("<H", 400)),
        (50706, 1, bytes([1, 4, 0, 0])),
        (50707, 1, bytes([1, 1, 0, 0])),
        (50708, 2, b"BTProbeTest SyntheticBayer\x00"),
        (50713, 3, struct.pack("<HH", 2, 2)),
        (50714, 4, struct.pack("<4I", 512, 512, 512, 512)),
        (50717, 4, struct.pack("<I", 16383)),
        (50718, 5, struct.pack("<4I", 1, 1, 1, 1)),
        (50719, 5, struct.pack("<4I", 0, 1, 0, 1)),
        (50720, 5, struct.pack("<4I", w, 1, h, 1)),
        (50721, 10, b"".join(struct.pack("<ii", n, d) for n, d in (
            (16203, 10000), (-7686, 10000), (-2493, 10000),
            (-9689, 10000), (18758, 10000), (415, 10000),
            (348, 10000), (-1275, 10000), (6606, 10000)))),
        (50728, 5, struct.pack("<6I", 500, 1000, 1000, 1000, 625, 1000)),
        (50730, 10, struct.pack("<ii", 0, 1)),
        (50778, 3, struct.pack("<H", 21)),
        (50829, 4, struct.pack("<4I", 0, 0, h, w)),
    ]
    entries.sort(key=lambda e: e[0])
    types = {1: 1, 2: 1, 3: 2, 4: 4, 5: 8, 10: 8}
    ifd_offset = 8
    ifd_size = 2 + len(entries) * 12 + 4
    cursor = ifd_offset + ifd_size
    offsets = {}
    blobs = bytearray(ifd_offset + ifd_size)
    for tag, typ, data in entries:
        if len(data) > 4:
            cursor = (cursor + 3) & ~3
            pad = cursor - len(blobs)
            blobs.extend(b"\x00" * pad)
            offsets[tag] = cursor
            blobs.extend(data)
            cursor += len(data)
    strip = (cursor + 4095) & ~4095
    blobs.extend(b"\x00" * (strip - len(blobs)))
    blobs.extend(pixels)
    out = bytearray(blobs)
    out[0:8] = b"II\x2a\x00" + struct.pack("<I", ifd_offset)
    pos = ifd_offset
    out[pos:pos + 2] = struct.pack("<H", len(entries))
    pos += 2
    for tag, typ, data in entries:
        if tag == 273:
            data = struct.pack("<I", strip)
            if len(data) > 4:
                offsets[tag] = strip
        count = len(data) // types[typ] if typ != 2 else len(data)
        out[pos:pos + 2] = struct.pack("<H", tag)
        out[pos + 2:pos + 4] = struct.pack("<H", typ)
        out[pos + 4:pos + 8] = struct.pack("<I", count)
        if len(data) <= 4:
            out[pos + 8:pos + 12] = data + b"\x00" * (4 - len(data))
        else:
            out[pos + 8:pos + 12] = struct.pack("<I", offsets[tag])
        pos += 12
    out[pos:pos + 4] = struct.pack("<I", 0)
    path.write_bytes(bytes(out))


if __name__ == "__main__":
    out = Path(sys.argv[1])
    w = int(sys.argv[2]) if len(sys.argv) > 2 else 1600
    h = int(sys.argv[3]) if len(sys.argv) > 3 else 1200
    out.parent.mkdir(parents=True, exist_ok=True)
    write_synthetic_dng(out, w, h)
    print(f"wrote {out} {w}x{h} {out.stat().st_size} bytes")
'''

BUILD_SH = r'''#!/bin/sh
# P28-B5a live build: 86 HIP kernels (hipcc), the bt::HipEngine host TUs and the
# portable core TUs (clang++, IEEE FP32 lock), linked against the vendored LibRaw.
set -e
cd "$(dirname "$0")"
CXX="${CXX:-/usr/lib/llvm-21/bin/clang++}"
[ -x "$CXX" ] || CXX="clang++"
CFLAGS="-std=c++20 -O2 -fno-fast-math -ffp-contract=off -w -I src -I support -I third_party/libraw"
HIPCFLAGS="--offload-arch=gfx1103 -O3 -fno-fast-math -ffp-contract=off -std=c++20 -I src/hip -I src/gpu"

mkdir -p build
newest() { for f in "$@"; do [ -f "$f" ] && echo "$f"; done | xargs ls -t 2>/dev/null | head -1; }

for k in p0_fp32_kernels modern_iops_fp32 layer_dag_fp32 diff_grading_fp32 scopes_fp32 \
         ai_fp32_kernels pro_color_fp32 retouch_fp32 sam31_postprocess_fp32 xtrans_demosaic; do
  obj="build/$k.o"
  dep=$(newest "src/hip/$k.hip" src/hip/pointwise_math.hip.h src/gpu/gpu_uniforms_portable.h)
  if [ ! -f "$obj" ] || [ "$dep" -nt "$obj" ]; then
    hipcc $HIPCFLAGS -c "src/hip/$k.hip" -o "$obj"
  fi
done

for f in src/hip/hip_engine.cpp src/hip/hip_engine_helpers.cpp src/hip/hip_engine_spatial.cpp \
         src/core/raw_loader_linux.cpp src/core/dng_color.cpp src/core/lut_loader.cpp \
         src/core/layer_dag.cpp src/core/spline_lut.cpp src/core/camera_profiles.cpp \
         src/core/cull_policy.cpp src/platform/platform_compat.cpp \
         src/silicon/media_export_linux.cpp src/silicon/icc_softproof_linux.cpp \
         src/core/raster_mask_loader_linux.cpp src/core/scene_intel_linux.cpp \
         probe/b5a_probe.cpp; do
  obj="build/$(basename "$f" .cpp).o"
  dep=$(newest "$f" src/hip/hip_engine.h src/hip/hip_kernels.h src/gpu/gpu_uniforms_portable.h \
       src/core/types.h)
  if [ ! -f "$obj" ] || [ "$dep" -nt "$obj" ]; then
    $CXX $CFLAGS -c "$f" -o "$obj"
  fi
done

if [ ! -f libraw.a ]; then
  if [ -f "$HOME/builds/blazingtable/b2-io/libraw.a" ]; then
    cp "$HOME/builds/blazingtable/b2-io/libraw.a" libraw.a
  else
    echo "missing libraw.a (run the P28-B2 probe once or drop libraw.a here)" >&2
    exit 1
  fi
fi

hipcc --offload-arch=gfx1103 -o build/b5a_probe \
  build/b5a_probe.o build/hip_engine.o build/hip_engine_helpers.o build/hip_engine_spatial.o \
  build/p0_fp32_kernels.o build/modern_iops_fp32.o build/layer_dag_fp32.o \
  build/diff_grading_fp32.o build/scopes_fp32.o build/ai_fp32_kernels.o \
  build/pro_color_fp32.o build/retouch_fp32.o build/sam31_postprocess_fp32.o \
  build/xtrans_demosaic.o build/raw_loader_linux.o build/dng_color.o build/lut_loader.o \
  build/layer_dag.o build/spline_lut.o build/camera_profiles.o build/cull_policy.o \
  build/platform_compat.o build/media_export_linux.o build/icc_softproof_linux.o \
  build/raster_mask_loader_linux.o build/scene_intel_linux.o \
  libraw.a -lz -lturbojpeg -lcrypto -llz4 -pthread
echo BUILD_OK
'''

SIMD_STUB = r'''#pragma once
/// EXT: stand-in for the Apple SDK header <simd/simd.h>. src/core/types.h routes through
/// EXT: src/metal/gpu_uniforms.h which includes it unconditionally; on the portable host the
/// EXT: vector types come from gpu_uniforms_portable.h, and Metal's simd_float4 /
/// EXT: simd_uint4 are by construction the very types that header typedefs as bt_float4 /
/// EXT: bt_uint4, so this stub only aliases the names.
#include "gpu/gpu_uniforms_portable.h"

typedef bt_float4 simd_float4;
typedef bt_uint4 simd_uint4;
typedef bt_float2 simd_float2;
'''

PNG_HEADER_CHECK = (
    "import struct;"
    "d=open('fixtures/b5a_neutral.png','rb').read(33);"
    "assert d[:8]==b'\\x89PNG\\r\\n\\x1a\\n';"
    "w,h,bd,ct=struct.unpack('>IIBB',d[16:26]);"
    "print(w,h,bd,ct)"
)


def ssh(host: str, cmd: str, *, timeout: float = 3600.0):
    return subprocess.run(["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=15", host, cmd],
                          capture_output=True, timeout=timeout)


def parse_kv(text: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for line in text.splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            if re.fullmatch(r"[a-z0-9_]+", k.strip()):
                out[k.strip()] = v.strip()
    return out


def num(doc: dict[str, str], key: str, default: float = float("nan")) -> float:
    try:
        return float(doc[key])
    except (KeyError, ValueError):
        return default


def test_live_hip(host: str) -> None:
    ssh_bin = shutil.which("ssh")
    rsync_bin = shutil.which("rsync")
    check("ssh_available", ssh_bin is not None, ssh_bin or "ssh not on PATH")
    check("rsync_available", rsync_bin is not None, rsync_bin or "rsync not on PATH")
    if not ssh_bin or not rsync_bin:
        return
    probe = ssh(host, "hipcc --version | head -1")
    check("remote_hipcc_available", probe.returncode == 0 and b"HIP version" in probe.stdout,
          (probe.stdout or probe.stderr or b"").decode()[-200:])

    staging = Path(tempfile.mkdtemp(prefix="bt_p28b_b5a_sync_"))
    try:
        (staging / "probe").mkdir(parents=True)
        (staging / "support" / "simd").mkdir(parents=True)
        (staging / "probe" / "b5a_probe.cpp").write_text(PROBE_SRC, encoding="utf-8")
        (staging / "probe" / "gen_fixture.py").write_text(FIXTURE_SRC, encoding="utf-8")
        (staging / "build.sh").write_text(BUILD_SH, encoding="utf-8")
        (staging / "support" / "simd" / "simd.h").write_text(SIMD_STUB, encoding="utf-8")

        prep = ssh(host, f"mkdir -p {REMOTE_DIR}/src {REMOTE_DIR}/probe {REMOTE_DIR}/support "
                         f"{REMOTE_DIR}/third_party {REMOTE_DIR}/build {REMOTE_DIR}/fixtures")
        check("remote_dirs_ready", prep.returncode == 0, (prep.stderr or b"").decode()[-200:])
        # WHY: --delete on src/ and probe/ keeps the remote tree honest; the shared
        # WHY: build.sh, support stub and LibRaw headers are pushed additively so a
        # WHY: stale remote file can never be removed by accident.
        for local, sub, wipe in ((ROOT / "src", "src/", True),
                                 (staging / "probe", "probe/", True),
                                 (staging / "support", "support/", True),
                                 (staging / "build.sh", "build.sh", False)):
            args = ["rsync", "-az"]
            if wipe:
                args.append("--delete")
                src_arg = f"{local}/"
                dst_arg = f"{host}:{REMOTE_DIR}/{sub}"
            else:
                src_arg = str(local)
                dst_arg = f"{host}:{REMOTE_DIR}/build.sh"
            proc = run(args + [src_arg, dst_arg], timeout=1800.0)
            check(f"sync_{local.name}", proc.returncode == 0,
                  (proc.stderr or b"").decode()[-200:])
        proc = run(["rsync", "-az", f"{ROOT / 'third_party' / 'libraw'}/",
                    f"{host}:{REMOTE_DIR}/third_party/libraw/"], timeout=1800.0)
        check("sync_libraw_headers", proc.returncode == 0, (proc.stderr or b"").decode()[-200:])

        build = ssh(host, f"cd {REMOTE_DIR} && sh build.sh", timeout=3600.0)
        build_out = (build.stdout or b"").decode()
        build_err = (build.stderr or b"").decode()
        check("live_build_ok", build.returncode == 0 and "BUILD_OK" in build_out,
              (build_err or build_out)[-600:])
        if build.returncode != 0:
            print(build_err[-2000:], flush=True)
            return

        gen = ssh(host, f"cd {REMOTE_DIR} && python3 probe/gen_fixture.py fixtures/{FIXTURE_DNG} "
                        f"{FIXTURE_W} {FIXTURE_H}", timeout=900.0)
        check("fixture_dng_generated", gen.returncode == 0,
              (gen.stdout or gen.stderr or b"").decode()[-200:])

        proc = ssh(host, f"cd {REMOTE_DIR} && ./build/b5a_probe fixtures/{FIXTURE_DNG} fixtures",
                   timeout=1800.0)
        text = (proc.stdout or b"").decode()
        err_text = (proc.stderr or b"").decode()
        check("live_probe_ran", proc.returncode == 0, (err_text or text)[-400:])
        doc = parse_kv(text)
        if proc.returncode != 0:
            print(text[-2000:], flush=True)
            return

        # WHY: the capability flags and the device summary must describe what really runs.
        check("init_ok", doc.get("init_ok") == "1", doc.get("init_err", ""))
        check("backend_name_is_hip", doc.get("backend_name") == "hip", doc.get("backend_name", ""))
        summary = doc.get("device_summary", "")
        check("device_summary_reports_gcn_arch", "gfx1103" in summary, summary)
        check("device_summary_reports_cu_count", "CUs=" in summary and "CUs=0" not in summary,
              summary)
        check("device_summary_reports_real_device", "Radeon" in summary or "AMD" in summary,
              summary)
        check("cap_drawable_present_false", doc.get("cap_drawable_present") == "0")
        check("cap_gpu_scopes_true", doc.get("cap_gpu_scopes") == "1")
        check("cap_lut3d_true", doc.get("cap_lut3d") == "1")
        check("cap_drawn_masks_false", doc.get("cap_drawn_masks") == "0")
        check("cap_ai_masks_false", doc.get("cap_ai_masks") == "0")
        check("cap_retouch_false", doc.get("cap_retouch") == "0")
        check("cap_zero_copy_unified_true", doc.get("cap_zero_copy_unified") == "1")
        check("ram_floor_default_is_1536", abs(num(doc, "ram_floor_default_mb") - 1536.0) < 1e-6,
              doc.get("ram_floor_default_mb", ""))
        avail = num(doc, "ram_available_mb")
        check("ram_headroom_above_floor", avail > 1536.0, f"{avail} MiB available")

        # WHY: the sensor plane must round-trip through LibRaw with its geometry intact.
        check("load_ok", doc.get("load_ok") == "1", doc.get("load_err", ""))
        check("decode_backend_is_libraw", doc.get("decode_backend") == "libraw",
              doc.get("decode_backend", ""))
        check("fixture_dimensions_preserved",
              num(doc, "raw_w") == FIXTURE_W and num(doc, "raw_h") == FIXTURE_H
              and num(doc, "active_w") == FIXTURE_W and num(doc, "active_h") == FIXTURE_H,
              f"raw={doc.get('raw_w')}x{doc.get('raw_h')} "
              f"active={doc.get('active_w')}x{doc.get('active_h')}")
        check("has_raw_true", doc.get("has_raw") == "1")

        # WHY: a neutral render proves the sensor-to-display chain end to end.
        check("neutral_render_ok", doc.get("neutral_ok") == "1", doc.get("neutral_err", ""))
        check("neutral_output_dims",
              num(doc, "neutral_w") == FIXTURE_W and num(doc, "neutral_h") == FIXTURE_H,
              f"{doc.get('neutral_w')}x{doc.get('neutral_h')}")
        # HW: P31-1 — a neutral render is demosaic plus ONE fused dispatch: the identity
        # HW: geometry borrows the demosaic plane instead of copying it, and the colorout pack
        # HW: carries the 1024-bin scope histogram, so neither the flip nor a standalone
        # HW: compute_scopes_f4 dispatch exists any more. Two is the floor, never one.
        check("neutral_dispatch_count", num(doc, "neutral_dispatch") >= 2,
              doc.get("neutral_dispatch", ""))
        check("neutral_nan_zero", num(doc, "neutral_nan") == 0, doc.get("neutral_nan", ""))
        check("neutral_inf_zero", num(doc, "neutral_inf") == 0, doc.get("neutral_inf", ""))
        check("neutral_fp32_pipeline", doc.get("neutral_fp32") == "1")
        # HW: P30-3 — the engine now runs the fused pointwise segment, so it must report it.
        check("neutral_reports_fusion", doc.get("neutral_used_fusion") == "1",
              doc.get("neutral_used_fusion", ""))
        mean_luma = num(doc, "neutral_mean_luma")
        check("neutral_not_black_not_clipped", 0.05 < mean_luma < 0.98, f"mean luma {mean_luma}")
        check("neutral_has_tonal_range", num(doc, "neutral_luma_buckets") >= 8,
              doc.get("neutral_luma_buckets", ""))
        check("neutral_png16_exported", doc.get("neutral_png_ok") == "1",
              doc.get("neutral_png_err", ""))

        # WHY: the GPU histogram must account for every sampled pixel.
        check("histogram_available", doc.get("hist_ok") == "1")
        check("histogram_sums_to_pixel_count",
              num(doc, "hist_total") == num(doc, "hist_expected_total") > 0,
              f"{doc.get('hist_total')} vs {doc.get('hist_expected_total')}")
        check("histogram_is_populated", num(doc, "hist_nonzero_bins") > 50,
              doc.get("hist_nonzero_bins", ""))

        # WHY: the multi-op stack must be finite, distinct and bit-reproducible.
        check("stack_render_ok", doc.get("stack_ok") == "1", doc.get("stack_err", ""))
        check("stack_nan_zero", num(doc, "stack_nan") == 0, doc.get("stack_nan", ""))
        check("stack_inf_zero", num(doc, "stack_inf") == 0, doc.get("stack_inf", ""))
        check("stack_dispatch_gt_neutral",
              num(doc, "stack_dispatch") > num(doc, "neutral_dispatch"),
              f"{doc.get('stack_dispatch')} vs {doc.get('neutral_dispatch')}")
        check("stack_differs_from_neutral", doc.get("stack_differs_from_neutral") == "1")
        check("stack_borders_scaled_output",
              num(doc, "stack_w") > FIXTURE_W and num(doc, "stack_h") > FIXTURE_H,
              f"{doc.get('stack_w')}x{doc.get('stack_h')}")
        check("stack_png16_exported", doc.get("stack_png_ok") == "1",
              doc.get("stack_png_err", ""))
        check("stack_repeat_render_ok", doc.get("stack_repeat_ok") == "1")
        check("stack_reproducible_bit_for_bit", doc.get("stack_repeat_bit_identical") == "1",
              f"{doc.get('stack_hash')} vs {doc.get('stack_repeat_hash')}")
        stack_luma = num(doc, "stack_mean_luma")
        check("stack_not_black_not_clipped", 0.05 < stack_luma < 0.99, f"mean luma {stack_luma}")
        check("stack_has_tonal_range", num(doc, "stack_luma_buckets") >= 6,
              doc.get("stack_luma_buckets", ""))

        # WHY: an explicit layer stack must go through the compiled layer DAG kernel.
        check("dag_render_ok", doc.get("dag_ok") == "1", doc.get("dag_err", ""))
        check("dag_nan_zero", num(doc, "dag_nan") == 0, doc.get("dag_nan", ""))
        check("dag_inf_zero", num(doc, "dag_inf") == 0, doc.get("dag_inf", ""))
        check("dag_differs_from_neutral", doc.get("dag_differs_from_neutral") == "1")
        dag_luma = num(doc, "dag_mean_luma")
        check("dag_not_black_not_clipped", 0.05 < dag_luma < 0.99, f"mean luma {dag_luma}")

        # WHY: a LUT3D layer inside a stack must be applied through lut3d_apply_f4.
        check("dag_lut_render_ok", doc.get("dag_lut_ok") == "1", doc.get("dag_lut_err", ""))
        check("dag_lut_nan_zero", num(doc, "dag_lut_nan") == 0, doc.get("dag_lut_nan", ""))
        check("dag_lut_inf_zero", num(doc, "dag_lut_inf") == 0, doc.get("dag_lut_inf", ""))
        check("dag_lut_layer_applied", doc.get("dag_lut_layer_applied") == "1",
              f"{doc.get('dag_lut_hash')} vs {doc.get('dag_nolut_hash')}")

        # WHY: the 14 GiB UMA headroom floor must fail loud, never over-commit.
        check("lowmem_guard_fails_loud", doc.get("lowmem_render_ok") == "0"
              and doc.get("lowmem_err_tagged") == "1", doc.get("lowmem_err", "")[:160])
        check("lowmem_guard_blocks_the_working_plane", "working plane" in doc.get("lowmem_err", ""),
              doc.get("lowmem_err", "")[:160])
        check("lowmem_floor_restored",
              abs(num(doc, "ram_floor_restored_mb") - 1536.0) < 1e-6,
              doc.get("ram_floor_restored_mb", ""))

        # WHY: an op the backend cannot execute must refuse, not silently drop.
        check("unsupported_op_fails_loud", doc.get("unsupported_render_ok") == "0"
              and doc.get("unsupported_err_tagged") == "1",
              doc.get("unsupported_err", "")[:160])

        # WHY: peak RSS has to stay far below the shared 14 GiB UMA budget.
        peak_rss = num(doc, "final_peak_rss_mb")
        check("peak_rss_far_below_14gib", 0.0 < peak_rss < 4096.0, f"{peak_rss} MiB RSS")
        check("probe_completed_cleanly", doc.get("probe_done") == "1")

        # WHY: the exported PNG must really be 16-bit RGB at the render size.
        proc = ssh(host, f'cd {REMOTE_DIR} && python3 -c "{PNG_HEADER_CHECK}"', timeout=300.0)
        png_doc = (proc.stdout or b"").decode().split()
        check("png16_header_matches_render",
              proc.returncode == 0 and len(png_doc) == 4
              and png_doc[0] == str(FIXTURE_W) and png_doc[1] == str(FIXTURE_H)
              and png_doc[2] == "16" and png_doc[3] == "2",
              " ".join(png_doc) or (proc.stderr or b"").decode()[-200:])
        sizes = ssh(host, f"cd {REMOTE_DIR} && stat -c '%s' fixtures/b5a_neutral.png "
                          f"fixtures/b5a_stack.png", timeout=300.0)
        nums = [int(x) for x in (sizes.stdout or b"").decode().split() if x.isdigit()]
        check("png_files_are_real_payloads", len(nums) == 2 and min(nums) > 100000, str(nums))

        # WHY: the linked binary must carry zero forbidden dynamic libraries.
        proc = ssh(host, f"cd {REMOTE_DIR} && ldd build/b5a_probe", timeout=300.0)
        ldd_text = (proc.stdout or b"").decode()
        hits = [lib for lib in FORBIDDEN_LINUX_LIBS if lib.lower() in ldd_text.lower()]
        check("live_zero_forbidden_libs", proc.returncode == 0 and not hits, str(hits))
        check("live_links_hip_runtime", "libamdhip64" in ldd_text)
    finally:
        shutil.rmtree(staging, ignore_errors=True)


def main() -> int:
    parser = argparse.ArgumentParser(description="P28-B5a HIP engine contract + live GPU suite")
    parser.add_argument("--live-hip", "--live", dest="live", action="store_true",
                        help="also sync, compile and run the engine on the gfx1103 box")
    parser.add_argument("--host", default=REMOTE_HOST, help="ssh host for --live-hip")
    args = parser.parse_args()

    test_files_present()
    test_launcher_surface()
    test_kernels_h_is_hip_only()
    test_engine_header_is_portable()
    test_engine_sources()
    test_cmake()
    test_privacy_and_comment_gate()
    test_test_file_is_privacy_clean()
    test_host_abi_probe()
    test_engine_header_standalone_compile()
    test_no_apple_headers_anywhere()
    if args.live:
        test_live_hip(args.host)

    print(f"\n{PASS} passed, {FAIL} failed", flush=True)
    return 1 if FAIL else 0


if __name__ == "__main__":
    sys.exit(main())
