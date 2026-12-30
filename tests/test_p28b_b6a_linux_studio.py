#!/usr/bin/env python3
"""P28-B6a — portable Linux studio/core shims and the HipEngine multi-LUT/reinit fix.

Offline (always) this suite proves the contract of the four new pure C++20 translation units
and of the two HipEngine fixes:

  * zero absolute workstation paths, zero untagged narrating comments (the repo gate), zero
    Apple/Foundation/Metal/Objective-C headers or tokens in code;
  * header/API parity with the Apple counterparts: every SessionHost method declared in
    studio/session_host.h, every StudioKernel public method of studio/studio_kernel.h, every
    extern "C" entry of studio/studio_capi.h, every dust_radar.h / diff_grader.h function, the
    byte-identical dust JSON emitters, and a method registry that matches
    studio_handlers_media.mm entry for entry;
  * the hip_engine.cpp fixes: ensure_lut3d drains d.stream before it replaces or uploads the
    shared device LUT (hipMemcpyAsync ordered on d.stream), and release_all() resets the LUT
    cache identity so shutdown() -> init() can never trust a stale lut_path/lut_dim pair;
  * a strict host syntax check of the three platform-neutral units with -Wall -Wextra.

--live-linux syncs a minimal snapshot to a Linux host, compiles all four new units plus
hip_engine.cpp with g++ (-std=c++20 -O3 -fno-fast-math -Wall -Wextra -Werror=uninitialized)
and requires zero diagnostics, links one probe plus bench/test_studio_capi.cpp against the
real HIP backend, checks ldd for forbidden dynamic libraries, and runs both binaries:

  * SessionHost over a real Unix socket: ping/get_state/apply_patch render, the honest
    [MODEL_NOT_INSTALLED] decisional refusal, and an orderly remote shutdown that unlinks
    the socket;
  * the Studio Kernel C ABI lifecycle: create -> describe -> doc.open -> grade.apply ->
    render -> typed UNKNOWN_METHOD -> render_to_texture refusal -> destroy;
  * dust_radar / diff_grader fail loud with typed errors and zero fabricated spots or ops;
  * HipEngine renders two DIFFERENT .cube LUTs in one process, then two different LUT3D
    layers inside ONE stack (the re-upload path), then shutdown() -> init() -> the same LUT
    again and proves the pixels are bit-identical to the pre-shutdown render.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = Path(tempfile.gettempdir()) / "bt_p28b_b6a_linux_studio"
PASS, FAIL = 0, 0

LOCAL_PATHS = ("/" + "Users/", "/" + "Volumes/")
LINUX_TUS = (
    "src/studio/session_host_linux.cpp",
    "src/studio/studio_kernel_linux.cpp",
    "src/core/dust_radar_linux.cpp",
    "src/core/diff_grader_linux.cpp",
)
HIP_TU = "src/hip/hip_engine.cpp"
TOUCHED = (*LINUX_TUS, "src/studio/session_host.h", HIP_TU, "tests/test_p28b_b6a_linux_studio.py")

APPLE_HEADERS = ("Foundation", "Metal", "CoreGraphics", "CoreImage", "ImageIO", "Vision",
                 "Accelerate", "UniformTypeIdentifiers", "CoreML", "CoreVideo", "CommonCrypto",
                 "IOSurface", "simd/", "mach-o/dyld", "mach/mach", "compression.h", "dispatch/")
APPLE_INCLUDE_RE = re.compile(r"^\s*#\s*(?:include|import)\s*[<\"]([^\">]+)[\">]")
OBJC_TOKEN_RE = re.compile(
    r"@autoreleasepool|@interface|@implementation|@property|@end\b|"
    r"\bNS(?:String|Dictionary|Array|Number|Data|URL|JSONSerialization|FileManager|Object|Set)\b|"
    r"\bid\s*<[A-Za-z]+>|__bridge")
FORBIDDEN_LINUX = ("libgtk", "libgdk", "libcairo", "libpango", "libglib", "libX11", "libGL",
                   "libOpenGL", "libOpenCL", "libonnx", "liblensfun", "libgphoto",
                   "libflickcurl", "libcolord", "libraw.so", "liblcms", "libpng",
                   "libMetalFX", "libCoreML", "libFoundation")

PROBE_DEPS = (
    "src/hip/hip_engine.cpp",
    "src/hip/hip_engine_helpers.cpp",
    "src/hip/hip_engine_spatial.cpp",
    "src/core/raw_loader_linux.cpp",
    "src/core/dng_color.cpp",
    "src/core/lut_loader.cpp",
    "src/core/layer_dag.cpp",
    "src/core/spline_lut.cpp",
    "src/core/camera_profiles.cpp",
    "src/core/cull_policy.cpp",
    "src/core/scene_intel_linux.cpp",
    "src/core/raster_mask_loader_linux.cpp",
    "src/core/module_catalog.cpp",
    "src/core/module_catalog_codec.cpp",
    "src/core/module_catalog_lower.cpp",
    "src/core/module_catalog_ops.cpp",
    "src/core/module_catalog_schema.cpp",
    "src/core/module_catalog_validate.cpp",
    "src/core/btgrade_codec.cpp",
    "src/core/dust_radar_linux.cpp",
    "src/core/diff_grader_linux.cpp",
    "src/platform/platform_compat.cpp",
    "src/silicon/media_export_linux.cpp",
    "src/silicon/icc_softproof_linux.cpp",
    "src/silicon/ai_residency_linux.cpp",
    "src/silicon/stub_coreml_linux.cpp",
    "src/silicon/model_manager_linux.cpp",
    "src/studio/studio_store.cpp",
    "src/studio/edit_ledger.cpp",
    "src/studio/grade_graph.cpp",
    "src/studio/btgrade_boundary.cpp",
    "src/studio/session_host_linux.cpp",
    "src/studio/studio_kernel_linux.cpp",
)
STRICT_TUS = (*LINUX_TUS, HIP_TU)
HIP_KERNEL_OBJS = ("p0_fp32_kernels", "modern_iops_fp32", "layer_dag_fp32", "diff_grading_fp32",
                   "scopes_fp32", "ai_fp32_kernels", "pro_color_fp32", "retouch_fp32",
                   "sam31_postprocess_fp32", "xtrans_demosaic")

SIMD_STUB = '''#pragma once
/// EXT: stand-in for the Apple SDK header <simd/simd.h>. src/core/types.h routes through
/// EXT: src/metal/gpu_uniforms.h which includes it unconditionally; on the portable host the
/// EXT: vector types come from gpu/gpu_uniforms_portable.h, so this stub only aliases names.
#include "gpu/gpu_uniforms_portable.h"
typedef bt_float4 simd_float4;
typedef bt_uint4 simd_uint4;
typedef bt_float2 simd_float2;
'''


def check(name: str, ok: bool, detail: str = "") -> None:
    global PASS, FAIL
    if ok:
        PASS += 1
        print(f"[PASS] {name}", flush=True)
    else:
        FAIL += 1
        print(f"[FAIL] {name}" + (f": {detail}" if detail else ""), flush=True)


def read(rel: str) -> str:
    return (ROOT / rel).read_text(encoding="utf-8")


def normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def slice_between(text: str, start: str, end: str) -> str:
    i = text.find(start)
    if i < 0:
        return ""
    j = text.find(end, i + len(start))
    if j < 0:
        return ""
    return text[i:j + len(end)]


def code_lines(text: str) -> list[str]:
    """Lines that are code, i.e. not a pure comment line (doc comments are prose)."""
    out = []
    for line in text.splitlines():
        s = line.strip()
        if s.startswith("//") or s.startswith("/*") or s.startswith("*"):
            continue
        out.append(line)
    return out


def comment_gate_violations(rel: str, text: str, added: set[int] | None = None) -> list[str]:
    sys.path.insert(0, str(ROOT / "scripts"))
    import check_comment_gate as gate
    lines = re.split(r"\r\n|\r|\n", text)
    if added is None:
        added = set(range(1, len(lines) + 1))
    return [f"{lineno}: {body}" for lineno, body in gate.evaluate_file(rel, text, added)]


def test_source_contract() -> None:
    """Offline contract: privacy, comment gate, Apple-freedom and header/API parity."""
    for rel in TOUCHED:
        text = read(rel)
        check(f"privacy_{Path(rel).name}", all(n not in text for n in LOCAL_PATHS), rel)
        check(f"comment_gate_{Path(rel).name}", not comment_gate_violations(rel, text),
              "; ".join(comment_gate_violations(rel, text)[:3]))

    for rel in (*LINUX_TUS, HIP_TU):
        text = read(rel)
        includes = []
        for line in code_lines(text):
            m = APPLE_INCLUDE_RE.match(line)
            if m:
                includes.append(m.group(1))
        bad = [h for h in includes
               if any(h == a or h.startswith(a) for a in APPLE_HEADERS)]
        check(f"no_apple_headers_{Path(rel).name}", not bad, ", ".join(bad))
        objc = [line.strip() for line in code_lines(text) if OBJC_TOKEN_RE.search(line)]
        check(f"no_objc_tokens_{Path(rel).name}", not objc, "; ".join(objc[:3]))

    for rel in LINUX_TUS:
        text = read(rel)
        check(f"no_fast_math_{Path(rel).name}", "-ffast-math" not in text, rel)
        check(f"links_compute_engine_{Path(rel).name}" if False else
              f"no_metal_engine_include_{Path(rel).name}",
              "#include \"metal/metal_engine.h\"" not in text, rel)

    """""" ""
    host_h = read("src/studio/session_host.h")
    check("session_host_header_apple_branch",
          "#if defined(__APPLE__)\n  SessionHost(MetalEngine* engine," in host_h,
          "the Apple constructor must stay byte-identical inside the __APPLE__ branch")
    check("session_host_header_linux_branch",
          "  SessionHost(ComputeEngine* engine," in host_h, "missing the Linux constructor")
    check("session_host_header_forward_declares_compute_engine",
          "class ComputeEngine;" in host_h, "core/gpu compute engine not forward declared")

    host_linux = read("src/studio/session_host_linux.cpp")
    declared = re.findall(r"^\s*(?:bool|void|std::string|SessionState)\s+([a-z_]+)\(", host_h, re.M)
    for name in sorted(set(declared) - {"session_socket_path", "session_request"}):
        check(f"session_host_impl_{name}",
              f"SessionHost::{name}(" in host_linux, f"no definition for SessionHost::{name}")
    for fn in ("session_socket_path", "session_request"):
        check(f"session_host_free_fn_{fn}", f"{fn}(" in host_linux and
              re.search(rf"^\s*(?:bool|std::string)\s+{fn}\(", host_linux, re.M) is not None,
              f"missing definition of {fn}")
    check("session_socket_path_shape",
          'return "/tmp/blazingtable_" + std::to_string(unsigned(getuid())) + "_" +' in host_linux,
          "socket path must stay the canonical /tmp/blazingtable_<uid>_<session>.sock")
    check("session_host_uses_shared_json_parser",
          '#include "core/json.h"' in host_linux and "JsonParser" in host_linux,
          "the Linux host must read requests through core/json.h")
    check("session_host_no_so_nosigpipe",
          "SO_NOSIGPIPE" not in "\n".join(code_lines(host_linux)),
          "Linux has no SO_NOSIGPIPE; send must carry MSG_NOSIGNAL")
    check("session_host_msg_nosignal", "MSG_NOSIGNAL" in host_linux, "MSG_NOSIGNAL missing")
    check("session_host_platform_exe", "platform::executable_path()" in host_linux,
          "the warm-session re-exec must resolve the binary through platform_compat")
    check("session_host_wake_pipe_sigpipe_safe",
          "sigaddset(&block, SIGPIPE)" in host_linux and "pthread_sigmask(SIG_BLOCK" in host_linux
          and "wake_pipe(wake_write_fd_);" in host_linux,
          "stop() must wake the worker without raising a fatal SIGPIPE on a closed self-pipe")

    kernel_h = read("src/studio/studio_kernel.h")
    kernel_linux = read("src/studio/studio_kernel_linux.cpp")
    public = re.findall(r"^\s{2}(?:bool|void|void\*|uint64_t|uint32_t|std::string|const std::string&|"
                        r"RpcResponse|std::string)\s+([a-z_]+)\(", kernel_h, re.M)
    for name in sorted(set(public)):
        check(f"studio_kernel_impl_{name}", f"StudioKernel::{name}(" in kernel_linux,
              f"no definition for StudioKernel::{name}")
    caps = re.findall(r"^\s*(?:bt_studio_t\*|void|char\*|bool|void\*|uint64_t)\s+(bt_studio_[a-z_]+)\(",
                      read("src/studio/studio_capi.h"), re.M)
    for name in sorted(set(caps)):
        check(f"studio_capi_impl_{name}", f"{name}(" in kernel_linux,
              f"no definition for {name}")
    for sym in ("rpc_error_name", "rpc_error_json_code", "rpc_error_hint", "studio_methods_json"):
        check(f"studio_kernel_symbol_{sym}", f"{sym}(" in kernel_linux, f"missing {sym}")
    check("studio_kernel_reuses_pure_cpp_store",
          all(h in kernel_linux for h in ("studio/studio_store.h", "studio/edit_ledger.h",
                                          "studio/btgrade_boundary.h")),
          "the Linux kernel must build on the shared pure C++ studio store/ledger/graph")
    check("studio_kernel_uses_compute_engine",
          '#include "gpu/compute_engine.h"' in kernel_linux and "ComputeEngine" in kernel_linux,
          "the Linux kernel must drive renders through bt::ComputeEngine")
    check("studio_kernel_fails_loud_for_ai",
          "MODEL_NOT_INSTALLED" in kernel_linux and "ai.cache_precompute" in kernel_linux,
          "Metal/CoreML-only verbs must return typed errors")
    check("studio_kernel_no_mtl_device",
          "void* StudioKernel::mtl_device() const { return nullptr; }" in kernel_linux,
          "there is no MTLDevice on Linux; mtl_device() must be null, never a fake handle")

    media_mm = read("src/studio/studio_handlers_media.mm")
    mm_registry = slice_between(media_mm, "const std::vector<MethodSpecEntry>& method_registry() {",
                               "  return kRegistry;")
    lin_registry = slice_between(kernel_linux,
                                 "const std::vector<MethodSpecEntry>& method_registry() {",
                                 "  return kRegistry;")
    mm_entries = re.findall(r"\{\"([a-z._]+)\", \{[^}]*\}", mm_registry)
    lin_entries = re.findall(r"\{\"([a-z._]+)\", \{[^}]*\}", lin_registry)
    check("method_registry_names_match", mm_entries == lin_entries,
          f"{mm_entries[:4]} vs {lin_entries[:4]}")
    mm_by_name = {}
    for line in mm_registry.splitlines():
        m = re.match(r"\s*\{\"([a-z._]+)\"", line)
        if m:
            mm_by_name[m.group(1)] = normalize(line)
    mismatched = []
    for line in lin_registry.splitlines():
        m = re.match(r"\s*\{\"([a-z._]+)\"", line)
        if m and mm_by_name.get(m.group(1)) != normalize(line):
            mismatched.append(m.group(1))
    check("method_registry_entries_identical", not mismatched, ", ".join(mismatched))

    dust_mm = read("src/core/dust_radar.mm")
    dust_linux = read("src/core/dust_radar_linux.cpp")
    for fn in ("dust_spots_json", "format_dust_detect_json", "detect_sensor_dust", "write_dust_grade"):
        check(f"dust_radar_impl_{fn}",
              re.search(rf"^\s*(?:std::string|DustDetectResult|bool)\s+{fn}\(", dust_linux, re.M)
              is not None, f"missing {fn}")
    for fn in ("dust_spots_json", "format_dust_detect_json"):
        body_mm = normalize(slice_between(dust_mm, f"std::string {fn}(", "\n}\n"))
        body_lin = normalize(slice_between(dust_linux, f"std::string {fn}(", "\n}\n"))
        check(f"dust_formatter_parity_{fn}",
              body_mm != "" and body_mm.split("{", 1)[1] == body_lin.split("{", 1)[1],
              "the Linux JSON emitter drifted from src/core/dust_radar.mm")
    check("dust_detect_fails_loud",
          "DUST_DETECT_UNSUPPORTED_ON_LINUX" in dust_linux and "res.ok = false" in dust_linux,
          "detect_sensor_dust must report ok=false, never spots")
    check("dust_detect_never_invents_spots",
          "res.spots" not in dust_linux.split("DustDetectResult detect_sensor_dust", 1)[1],
          "no spot may be pushed by the Linux detector")

    grader_linux = read("src/core/diff_grader_linux.cpp")
    check("diff_grader_impl",
          "bool solve_inverse_grade(" in grader_linux, "missing solve_inverse_grade")
    check("diff_grader_fails_loud",
          "INVERSE_GRADE_UNSUPPORTED_ON_LINUX" in grader_linux and "return false;" in grader_linux,
          "solve_inverse_grade must fail loud on Linux")
    check("diff_grader_emits_no_ops", "out.ops_json.clear();" in grader_linux,
          "no solved ops may survive a failed solve")

    hip = read(HIP_TU)
    ensure = slice_between(hip, "auto ensure_lut3d = [&](const Lut3DParams& lp) -> bool {",
                           "auto lut3d_uniforms =")
    check("hip_ensure_lut3d_present", ensure != "", "ensure_lut3d not found in hip_engine.cpp")
    # HW: P30-3 — the shared device LUT is drained through an event on the compute stream
    # HW: (not a device barrier), then uploaded through pinned staging on the SDMA copy
    # HW: stream, and the compute stream is ordered after that copy by the staging event.
    upload = slice_between(hip, "auto async_upload = [&](Impl::Buf& dst", "auto ensure_lut3d =")
    check("hip_ensure_lut3d_syncs_stream_before_upload",
          "hipEventRecord(d.ev_upload, d.stream)" in ensure and
          "hipEventSynchronize(d.ev_upload)" in ensure and
          ensure.find("hipEventSynchronize(d.ev_upload)") < ensure.find("async_upload(d.lut"),
          "the shared device LUT must be drained before it is replaced/uploaded")
    check("hip_ensure_lut3d_upload_on_stream",
          'async_upload(d.lut, cube.rgba.data(), bytes, "3D LUT")' in normalize(ensure) and
          "hipMemcpyAsync(dst.ptr, d.stage_tbl.ptr, bytes, hipMemcpyHostToDevice, d.copy_stream)"
          in normalize(upload),
          "the LUT upload must ride the SDMA copy stream through pinned staging")
    check("hip_ensure_lut3d_no_blocking_memcpy",
          re.search(r"hipMemcpy\s*\(", ensure) is None,
          "a default-stream hipMemcpy would race the kernels already queued on d.stream")
    check("hip_ensure_lut3d_syncs_before_return",
          "std::memcpy(d.stage_tbl.ptr, src, bytes);" in normalize(upload) and
          "hipStreamWaitEvent(d.stream, d.ev_stage_tbl, 0)" in normalize(upload),
          "the cube data must land in pinned staging and be ordered ahead of the reader")
    check("hip_ensure_lut3d_cache_requires_buffer",
          "d.lut_path == lp.filepath && d.lut_dim != 0u && d.lut.ptr != nullptr" in ensure,
          "the LUT cache hit must also require a live device buffer")
    release = slice_between(hip, "void release_all() {", "pinned_ok = false;")
    check("hip_release_all_resets_lut_dim", "lut_dim = 0u;" in release, "lut_dim not reset")
    check("hip_release_all_resets_lut_path", "lut_path.clear();" in release, "lut_path not reset")
    check("hip_release_all_resets_lut_domain",
          "lut_dom_min[i] = 0.0f;" in release and "lut_dom_max[i] = 1.0f;" in release,
          "the LUT domain must not survive a release_all()")


def host_syntax_check() -> None:
    """Strict host compile of the platform-neutral units (no Linux backend required)."""
    cxx = shutil.which("clang++") or shutil.which("g++")
    check("host_compiler_present", cxx is not None, "no clang++/g++ on PATH")
    if not cxx:
        return
    for rel in ("src/core/dust_radar_linux.cpp", "src/core/diff_grader_linux.cpp",
                "src/studio/studio_kernel_linux.cpp"):
        proc = subprocess.run(
            [cxx, "-std=c++20", "-fsyntax-only", "-Wall", "-Wextra", "-Wno-unused-parameter",
             "-I", str(ROOT / "src"), str(ROOT / rel)],
            capture_output=True, text=True, timeout=600)
        check(f"host_syntax_{Path(rel).name}", proc.returncode == 0,
              ((proc.stderr or "") + (proc.stdout or ""))[-600:])


PROBE_SRC = r'''
/// P28-B6a live probe: SessionHost over a Unix socket, the Studio Kernel C ABI lifecycle,
/// the dust-radar / inverse-grade fail-loud contract, and the HipEngine multi-LUT + reinit
/// behaviour of the two #69 review fixes.

#include <unistd.h>

#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <string>
#include <sys/stat.h>
#include <vector>

#include "core/diff_grader.h"
#include "core/dust_radar.h"
#include "core/types.h"
#include "gpu/compute_engine.h"
#include "hip/hip_engine.h"
#include "platform/platform_compat.h"
#include "studio/session_host.h"
#include "studio/studio_capi.h"

namespace {

std::string sanitize(std::string v) {
  for (char& c : v) {
    if (c == '\n' || c == '\r') c = ' ';
  }
  return v;
}

void kv(const char* k, const std::string& v) {
  std::printf("%s=%s\n", k, sanitize(v).c_str());
}

void kvb(const char* k, bool v) { std::printf("%s=%s\n", k, v ? "1" : "0"); }

void kvi(const char* k, long long v) { std::printf("%s=%lld\n", k, v); }

uint64_t fnv1a(const void* data, size_t n) {
  const uint8_t* p = static_cast<const uint8_t*>(data);
  uint64_t h = 1469598103934665603ULL;
  for (size_t i = 0; i < n; ++i) {
    h ^= p[i];
    h *= 1099511628211ULL;
  }
  return h;
}

bool file_contains(const std::string& path, const std::string& needle) {
  std::ifstream ifs(path);
  if (!ifs) return false;
  std::string text((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
  return text.find(needle) != std::string::npos;
}

bool file_exists(const std::string& path) {
  struct stat st {};
  return ::stat(path.c_str(), &st) == 0;
}

/// Deterministic .cube: the exponent/gain differ per LUT so the two tables are genuinely
/// different colour transforms (and their rendered pixels must differ).
void write_cube_look(const std::string& path, int n, float exponent, float gain) {
  std::FILE* f = std::fopen(path.c_str(), "w");
  if (!f) return;
  std::fprintf(f, "TITLE \"p28b6a probe lut\"\nLUT_3D_SIZE %d\n", n);
  for (int b = 0; b < n; ++b)
    for (int g = 0; g < n; ++g)
      for (int r = 0; r < n; ++r) {
        const float fr = float(r) / float(n - 1);
        const float fg = float(g) / float(n - 1);
        const float fb = float(b) / float(n - 1);
        auto curve = [&](float v) { return std::pow(v, exponent) * gain; };
        std::fprintf(f, "%.6f %.6f %.6f\n", curve(fr), curve(fg), curve(fb));
      }
  std::fclose(f);
}

bt::PipeState lut_stack(const std::string& cube) {
  bt::PipeState st;
  st.exposure.enabled = true;
  st.exposure.ev = 0.15f;
  st.lut3d.enabled = true;
  st.lut3d.filepath = cube;
  st.lut3d.colorspace = 2;
  st.agx.enabled = true;
  return st;
}

bt::PipeState two_lut_layer_stack(const std::string& cube_a, const std::string& cube_b) {
  bt::PipeState st;
  bt::ExposureParams e;
  e.enabled = true;
  e.ev = 0.15f;
  e.multi_name = "base";
  bt::Lut3DParams la;
  la.enabled = true;
  la.filepath = cube_a;
  la.colorspace = 2;
  bt::Lut3DParams lb;
  lb.enabled = true;
  lb.filepath = cube_b;
  lb.colorspace = 2;
  bt::ColorBalanceRGBParams cb;
  cb.enabled = true;
  cb.global_C = 0.1f;
  cb.multi_name = "grade";
  st.layers.push_back(bt::layer_instance_from_exposure(e));
  st.layers.push_back(bt::layer_instance_from_lut3d(la));
  st.layers.push_back(bt::layer_instance_from_colorbalancergb(cb));
  st.layers.push_back(bt::layer_instance_from_lut3d(lb));
  return st;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 3) {
    std::printf("usage: b6a_probe <fixture.dng> <out_dir>\n");
    return 2;
  }
  const std::string dng = argv[1];
  const std::string outdir = argv[2];
  const std::string lut_a = outdir + "/probe_lut_a.cube";
  const std::string lut_b = outdir + "/probe_lut_b.cube";
  write_cube_look(lut_a, 9, 0.94f, 0.98f);
  write_cube_look(lut_b, 9, 1.08f, 1.02f);
  kvb("luts_written", file_exists(lut_a) && file_exists(lut_b));

  // ---- 1. HipEngine: two different LUTs, two LUT layers in one stack, shutdown -> init
  {
    bt::HipEngine eng;
    std::string err;
    const bool init_ok = eng.init(err);
    kvb("hip_init_ok", init_ok);
    kv("hip_init_err", err);
    if (init_ok) {
      const bool load_ok = eng.load_raw(dng, err);
      kvb("hip_load_ok", load_ok);
      kv("hip_load_err", err);
      if (load_ok) {
        bt::PipeStats s{};
        auto render = [&](const bt::PipeState& st, uint64_t& hash) -> bool {
          bt::PipeStats ps{};
          err.clear();
          if (!eng.process(st, 0, 0, true, ps, err)) {
            kv("hip_render_err", err);
            return false;
          }
          hash = fnv1a(eng.output_pixels(),
                       size_t(eng.output_width()) * size_t(eng.output_height()) * 8u);
          kvi("hip_frames_nan", ps.nan_count);
          kvi("hip_frames_inf", ps.inf_count);
          return ps.nan_count == 0 && ps.inf_count == 0;
        };

        uint64_t hash_a = 0;
        const bt::PipeState stack_a = lut_stack(lut_a);
        const bool a_ok = render(stack_a, hash_a);
        kvb("hip_lut_a_ok", a_ok);
        kvi("hip_lut_a_hash", static_cast<long long>(hash_a));

        uint64_t hash_b = 0;
        const bt::PipeState stack_b = lut_stack(lut_b);
        const bool b_ok = render(stack_b, hash_b);
        kvb("hip_lut_b_ok", b_ok);
        kvi("hip_lut_b_hash", static_cast<long long>(hash_b));
        kvb("hip_lut_distinct", a_ok && b_ok && hash_a != 0 && hash_b != 0 && hash_a != hash_b);

        uint64_t hash_two = 0;
        const bt::PipeState stack_two = two_lut_layer_stack(lut_a, lut_b);
        const bool two_ok = render(stack_two, hash_two);
        kvb("hip_two_lut_ok", two_ok);
        kvi("hip_two_lut_hash", static_cast<long long>(hash_two));
        kvb("hip_two_lut_distinct",
            two_ok && hash_two != 0 && hash_two != hash_a && hash_two != hash_b);

        uint64_t hash_again = 0;
        const bool again_ok = render(stack_a, hash_again);
        kvb("hip_lut_repeat_ok", again_ok);
        kvb("hip_lut_repeat_bit_identical", again_ok && hash_again == hash_a);

        // shutdown() -> init(): the LUT cache identity must be gone, so the same .cube is
        // re-uploaded and the pixels are bit-identical to the pre-shutdown render.
        eng.shutdown();
        kvb("hip_shutdown_clears_raw", !eng.has_raw());
        std::string err2;
        const bool reinit_ok = eng.init(err2);
        kvb("hip_reinit_ok", reinit_ok);
        kv("hip_reinit_err", err2);
        if (reinit_ok) {
          bool rload = eng.load_raw(dng, err2);
          kvb("hip_reinit_load_ok", rload);
          kv("hip_reinit_load_err", err2);
          if (rload) {
            uint64_t hash_re = 0;
            const bool re_ok = render(stack_a, hash_re);
            kvb("hip_reinit_lut_ok", re_ok);
            kvi("hip_reinit_lut_hash", static_cast<long long>(hash_re));
            kvb("hip_reinit_bit_identical", re_ok && hash_re == hash_a);
          }
        }
      }
    }
  }

  // ---- 2. SessionHost over a real Unix domain socket ---------------------------
  {
    bt::HipEngine seng;
    std::string err;
    const bool seng_ok = seng.init(err);
    kvb("session_engine_ok", seng_ok);
    if (seng_ok) {
      bt::PipeState shared_state;
      std::string shared_raw;
      std::mutex shared_mu;
      std::atomic<int> updates{0};
      bt::SessionHost host(&seng, &shared_state, &shared_raw, &shared_mu,
                           [&]() { updates.fetch_add(1); });
      const std::string session = "b6aprobe";
      std::string serr;
      const bool started = host.start(session, serr);
      kvb("session_start_ok", started);
      kv("session_start_err", serr);
      if (started) {
        kvb("session_state_running", host.is_running());
        kv("session_socket_path", host.socket_path());
        kvb("session_socket_exists", file_exists(host.socket_path()));

        std::string resp, rerr;
        bool pok = bt::session_request(session, "{\"cmd\":\"ping\"}", resp, rerr, false);
        kvb("session_ping_ok", pok && resp.find("\"ok\":true") != std::string::npos);
        kv("session_ping_resp", resp.substr(0, 160));
        kv("session_ping_err", rerr);

        std::string gs, gserr;
        const bool gsok = bt::session_request(session, "{\"cmd\":\"get_state\"}", gs, gserr, false);
        kvb("session_get_state_ok", gsok && gs.find("\"state\"") != std::string::npos);

        std::string ap, aperr;
        const std::string patch =
            "{\"cmd\":\"apply_patch\",\"edit_json_text\":\"{\\\"ops\\\":[{\\\"op\\\":\\\"exposure\\\","
            "\\\"params\\\":{\\\"exposure\\\":0.25}}]}\"}";
        const bool apok = bt::session_request(session, patch, ap, aperr, false);
        kvb("session_apply_patch_ok", apok && ap.find("\"ok\":true") != std::string::npos);
        kv("session_apply_patch_resp", ap.substr(0, 160));
        kvb("session_state_updated_callback", updates.load() == 1);

        std::string dw, dwerr;
        const bool dwok = bt::session_request(session, "{\"cmd\":\"decisional_warm\"}", dw, dwerr, false);
        kvb("session_decisional_warm_refused",
            dwok && dw.find("MODEL_NOT_INSTALLED") != std::string::npos);
        kv("session_decisional_resp", dw.substr(0, 200));

        std::string rr, rrerr;
        const std::string rreq = "{\"cmd\":\"render\",\"input\":\"" + dng + "\",\"output\":\"" +
                                 outdir + "/session_render.png\",\"use_session_state\":true,"
                                 "\"live_sync\":true}";
        const bool rrok = bt::session_request(session, rreq, rr, rrerr, false);
        kvb("session_render_ok", rrok && rr.find("\"ok\":true") != std::string::npos);
        kv("session_render_resp", rr.substr(0, 260));
        kvb("session_render_wrote_file", file_exists(outdir + "/session_render.png"));
        kvb("session_render_nan_zero", rr.find("\"nan_count\":0") != std::string::npos &&
                                          rr.find("\"inf_count\":0") != std::string::npos);

        std::string sd, sderr;
        const bool sdok = bt::session_request(session, "{\"cmd\":\"shutdown\"}", sd, sderr, false);
        kvb("session_shutdown_ok", sdok && sd.find("\"shutdown\":true") != std::string::npos);
        host.stop();
        kvb("session_stopped", !host.is_running());
        kvb("session_socket_unlinked", !file_exists(host.socket_path()));
      }
    }
  }

  // ---- 3. Studio Kernel C ABI lifecycle ---------------------------------------
  {
    const std::string store = outdir + "/studio-store";
    bt_studio_t* s = bt_studio_create(nullptr, store.c_str());
    kvb("capi_create_ok", s != nullptr);
    if (s) {
      char* desc = bt_studio_describe(s);
      const std::string dtext = desc ? std::string(desc) : std::string();
      kvb("capi_describe_ok", desc != nullptr &&
                                  dtext.find("blazingtable-agent") != std::string::npos &&
                                  dtext.find("\"op_count\"") != std::string::npos &&
                                  dtext.find("\"methods\"") != std::string::npos);
      kv("capi_describe_len", std::to_string(dtext.size()));
      if (desc) bt_studio_free_string(desc);

      const std::string open_req =
          "{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"doc.open\",\"params\":{\"doc\":\"d1\","
          "\"path\":\"" + dng + "\"}}";
      char* r1 = bt_studio_rpc(s, open_req.c_str());
      const std::string open_resp = r1 ? r1 : "";
      if (r1) bt_studio_free_string(r1);
      kvb("capi_doc_open_ok", open_resp.find("\"result\"") != std::string::npos);
      kv("capi_doc_open_resp", open_resp.substr(0, 220));
      kvb("capi_decode_count_one", bt_studio_decode_count(s) == 1);

      const char* apply =
          "{\"jsonrpc\":\"2.0\",\"id\":2,\"method\":\"grade.apply\",\"params\":{\"doc\":\"d1\","
          "\"expect_head\":\"*\",\"ops\":[{\"op\":\"exposure\",\"params\":{\"exposure\":0.5}}],"
          "\"actor\":{\"kind\":\"human\",\"id\":\"b6a\"}}}";
      char* r2 = bt_studio_rpc(s, apply);
      const std::string apply_resp = r2 ? r2 : "";
      if (r2) bt_studio_free_string(r2);
      kvb("capi_grade_apply_ok", apply_resp.find("\"commit\"") != std::string::npos);
      kv("capi_grade_apply_resp", apply_resp.substr(0, 220));

      const char* render =
          "{\"jsonrpc\":\"2.0\",\"id\":3,\"method\":\"render\",\"params\":{\"doc\":\"d1\","
          "\"branch\":\"main\",\"cache_only\":true}}";
      char* r3 = bt_studio_rpc(s, render);
      const std::string render_resp = r3 ? r3 : "";
      if (r3) bt_studio_free_string(r3);
      kvb("capi_render_ok", render_resp.find("\"pixels_sha256\"") != std::string::npos);
      kv("capi_render_resp", render_resp.substr(0, 300));

      const char* inspect =
          "{\"jsonrpc\":\"2.0\",\"id\":4,\"method\":\"doc.inspect\",\"params\":{\"doc\":\"d1\"}}";
      char* r4 = bt_studio_rpc(s, inspect);
      const std::string inspect_resp = r4 ? r4 : "";
      if (r4) bt_studio_free_string(r4);
      kvb("capi_doc_inspect_metrics", inspect_resp.find("\"metrics\"") != std::string::npos);

      const char* ledger =
          "{\"jsonrpc\":\"2.0\",\"id\":5,\"method\":\"ledger.verify\",\"params\":{\"doc\":\"d1\"}}";
      char* r5 = bt_studio_rpc(s, ledger);
      const std::string ledger_resp = r5 ? r5 : "";
      if (r5) bt_studio_free_string(r5);
      kvb("capi_ledger_verified", ledger_resp.find("\"verified\":true") != std::string::npos);

      const std::string solve =
          std::string("{\"jsonrpc\":\"2.0\",\"id\":6,\"method\":\"grade.solve_match\","
                      "\"params\":{\"source\":\"") +
          dng + "\",\"reference\":\"" + dng + "\"}}";
      char* r6 = bt_studio_rpc(s, solve.c_str());
      const std::string solve_resp = r6 ? r6 : "";
      if (r6) bt_studio_free_string(r6);
      kvb("capi_solve_match_fails_loud",
          solve_resp.find("INVERSE_GRADE_FAILED") != std::string::npos);

      const std::string dust =
          std::string("{\"jsonrpc\":\"2.0\",\"id\":7,\"method\":\"dust.detect\","
                      "\"params\":{\"paths\":[\"") +
          dng + "\"]}}";
      char* r7 = bt_studio_rpc(s, dust.c_str());
      const std::string dust_resp = r7 ? r7 : "";
      if (r7) bt_studio_free_string(r7);
      kvb("capi_dust_detect_fails_loud", dust_resp.find("DUST_DETECT_FAILED") != std::string::npos);

      const char* prewarm =
          "{\"jsonrpc\":\"2.0\",\"id\":8,\"method\":\"ai.prewarm\",\"params\":{"
          "\"models\":[\"ansel_raw_denoise\"]}}";
      char* r8 = bt_studio_rpc(s, prewarm);
      const std::string prewarm_resp = r8 ? r8 : "";
      if (r8) bt_studio_free_string(r8);
      kvb("capi_ai_prewarm_fails_loud",
          prewarm_resp.find("MODEL_NOT_INSTALLED") != std::string::npos);

      char* r9 = bt_studio_rpc(s, "{\"jsonrpc\":\"2.0\",\"id\":9,\"method\":\"nope\"}");
      const std::string err_resp = r9 ? r9 : "";
      if (r9) bt_studio_free_string(r9);
      kvb("capi_typed_unknown_method", err_resp.find("UNKNOWN_METHOD") != std::string::npos);
      kv("capi_unknown_resp", err_resp.substr(0, 200));

      bt_studio_stats_c stats{};
      char errbuf[256] = {0};
      const bool drew = bt_studio_render_to_texture(s, "d1", "main", nullptr, nullptr, &stats,
                                                    errbuf, sizeof(errbuf));
      kvb("capi_null_texture_rejected", !drew && std::strlen(errbuf) > 0);
      kv("capi_null_texture_err", errbuf);
      kvb("capi_null_kernel_safe", bt_studio_rpc(nullptr, "{}") == nullptr &&
                                       bt_studio_decode_count(nullptr) == 0 &&
                                       bt_studio_describe(nullptr) == nullptr);
      kvb("capi_mtl_device_null", bt_studio_get_mtl_device(s) == nullptr);

      char* r10 = bt_studio_rpc(s, "{\"jsonrpc\":\"2.0\",\"id\":10,\"method\":\"doc.close\","
                                  "\"params\":{\"doc\":\"d1\"}}");
      const std::string close_resp = r10 ? r10 : "";
      if (r10) bt_studio_free_string(r10);
      kvb("capi_doc_close_ok", close_resp.find("\"closed\":true") != std::string::npos);
      bt_studio_destroy(s);
      kvb("capi_destroyed", true);
    }
  }

  // ---- 4. dust_radar / diff_grader fail loud, zero fabricated results ---------
  {
    bt::DustDetectOptions dopts;
    const bt::DustDetectResult dres = bt::detect_sensor_dust({dng, dng, dng}, dopts);
    kvb("dust_detect_ok_flag", dres.ok);
    kv("dust_detect_error", dres.error.substr(0, 200));
    kvb("dust_detect_error_tagged",
        dres.error.find("DUST_DETECT_UNSUPPORTED_ON_LINUX") != std::string::npos);
    kvi("dust_detect_spots", static_cast<long long>(dres.spots.size()));
    kvi("dust_detect_frames_considered", dres.frames_considered);
    kvi("dust_detect_frames_used", dres.frames_used);
    bool none_used = !dres.frames.empty();
    for (const auto& f : dres.frames) {
      if (f.used) none_used = false;
    }
    kvb("dust_detect_no_frame_used", none_used);
    const std::string dj = bt::format_dust_detect_json(dres);
    kvb("dust_json_ok_false", dj.find("\"ok\":false") != std::string::npos &&
                                 dj.find("\"read_only\":true") != std::string::npos);
    kvb("dust_spots_json_empty", bt::dust_spots_json({}) == "[]");

    bt::DustSourceFrame frame;
    frame.path = dng;
    frame.used = true;
    bt::DustSpotHit spot;
    spot.x = 0.30;
    spot.y = 0.40;
    spot.src_x = 0.31;
    spot.src_y = 0.41;
    spot.radius = 0.02;
    spot.confidence = 0.9;
    std::string grade_path, grade_err;
    const bool grade_ok = bt::write_dust_grade(frame, outdir + "/dust-grade", {spot}, grade_path,
                                               grade_err);
    kvb("dust_grade_written", grade_ok);
    kv("dust_grade_err", grade_err);
    kvb("dust_grade_has_retouch", grade_ok && file_contains(grade_path, "\"retouch\""));
    kvb("dust_grade_has_sensor_spot", grade_ok && file_contains(grade_path, "\"space\":\"sensor\""));

    bt::InverseGradeOptions iopts;
    iopts.source_path = dng;
    iopts.reference_paths.push_back(dng);
    bt::InverseGradeResult ires;
    std::string ierr;
    const bool iok = bt::solve_inverse_grade(iopts, ires, ierr);
    kvb("grader_ok_flag", iok);
    kv("grader_error", ierr.substr(0, 200));
    kvb("grader_error_tagged", ierr.find("INVERSE_GRADE_UNSUPPORTED_ON_LINUX") != std::string::npos);
    kvb("grader_ops_empty", ires.ops_json.empty());
    kvb("grader_note_matches", ires.note == ierr);
    kvi("grader_iters", ires.iters);
  }

  kvb("probe_done", true);
  return 0;
}
'''

FIXTURE_SRC = r'''#!/usr/bin/env python3
"""Synthetic 14-bit RGGB Bayer DNG fixture for the P28-B6a live probe."""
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
        (305, 2, b"blazingtable p28b b6a probe\x00"),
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
    w = int(sys.argv[2]) if len(sys.argv) > 2 else 320
    h = int(sys.argv[3]) if len(sys.argv) > 3 else 240
    out.parent.mkdir(parents=True, exist_ok=True)
    write_synthetic_dng(out, w, h)
    print(f"wrote {out} {w}x{h} {out.stat().st_size} bytes")
'''


def build_remote_script() -> str:
    """The remote build: strict host compile of the five TUs, then the probe link."""
    lines = [
        "#!/bin/sh",
        "set -e",
        'cd "$(dirname "$0")/.."',
        'if [ -z "$CXX" ]; then CXX=g++; fi',
        'INC="-I src -I support -I third_party/libraw"',
        'STRICT="$CXX -std=c++20 -O3 -fno-fast-math -ffp-contract=off -Wall -Wextra '
        '-Wno-unused-parameter -Werror=uninitialized $INC"',
        'LOOSE="$CXX -std=c++20 -O3 -fno-fast-math -ffp-contract=off -w $INC"',
        "mkdir -p build probe/out",
        'echo "--- strict"',
        'for f in ' + " ".join(STRICT_TUS) + "; do",
        '  b="$(basename "$f" .cpp)"',
        '  if ! $STRICT -c "$f" -o "build/$b.strict.o" 2> "probe/$b.warn"; then '
        'cat "probe/$b.warn"; echo STRICT_FAILED; exit 1; fi',
        '  if [ -s "probe/$b.warn" ]; then cat "probe/$b.warn"; echo STRICT_WARNED; '
        "exit 1; fi",
        "done",
        "echo STRICT_OK",
        'echo "--- loose"',
        "cat > probe/tus.txt <<'EOFLIST'",
        *[t for t in ("src/hip/hip_engine_helpers.cpp", "src/hip/hip_engine_spatial.cpp",
                      "src/core/raw_loader_linux.cpp", "src/core/dng_color.cpp",
                      "src/core/lut_loader.cpp", "src/core/layer_dag.cpp",
                      "src/core/spline_lut.cpp", "src/core/camera_profiles.cpp",
                      "src/core/cull_policy.cpp", "src/core/scene_intel_linux.cpp",
                      "src/core/raster_mask_loader_linux.cpp", "src/core/module_catalog.cpp",
                      "src/core/module_catalog_codec.cpp", "src/core/module_catalog_lower.cpp",
                      "src/core/module_catalog_ops.cpp", "src/core/module_catalog_schema.cpp",
                      "src/core/module_catalog_validate.cpp", "src/core/btgrade_codec.cpp",
                      "src/platform/platform_compat.cpp", "src/silicon/media_export_linux.cpp",
                      "src/silicon/icc_softproof_linux.cpp", "src/silicon/ai_residency_linux.cpp",
                      "src/silicon/stub_coreml_linux.cpp", "src/silicon/model_manager_linux.cpp",
                      "src/studio/studio_store.cpp",
                      "src/studio/edit_ledger.cpp", "src/studio/grade_graph.cpp",
                      "src/studio/btgrade_boundary.cpp", "probe/b6a_probe.cpp",
                      "probe/studio_capi_probe.cpp")],
        "EOFLIST",
        'cat probe/tus.txt | xargs -P 8 -I{} sh -c \'$0 -c "$1" -o '
        '"build/$(basename "$1" .cpp).o"\' "$LOOSE" {}',
        "echo LOOSE_OK",
        'echo "--- link"',
        "CACHED=../b5a-hip/build",
        'if [ ! -f "$CACHED/p0_fp32_kernels.o" ]; then echo MISSING_KERNEL_OBJECTS; exit 1; fi',
        "KOBJS=''",
        "for k in " + " ".join(HIP_KERNEL_OBJS) + '; do KOBJS="$KOBJS $CACHED/$k.o"; done',
        "FROMCACHE=''",
        "for c in raw_loader_linux dng_color lut_loader layer_dag spline_lut camera_profiles "
        "cull_policy platform_compat media_export_linux icc_softproof_linux "
        'raster_mask_loader_linux scene_intel_linux hip_engine_helpers hip_engine_spatial; do',
        '  FROMCACHE="$FROMCACHE $CACHED/$c.o"',
        "done",
        "LIBRAW=../b2-io/libraw.a",
        'if [ ! -f "$LIBRAW" ]; then LIBRAW=libraw.a; fi',
        "COMMON='build/dust_radar_linux.strict.o build/diff_grader_linux.strict.o "
        "build/hip_engine.strict.o build/module_catalog.o build/module_catalog_codec.o "
        "build/module_catalog_lower.o build/module_catalog_ops.o build/module_catalog_schema.o "
        "build/module_catalog_validate.o build/btgrade_codec.o build/studio_store.o "
        "build/edit_ledger.o build/grade_graph.o build/btgrade_boundary.o "
        "build/ai_residency_linux.o build/stub_coreml_linux.o build/model_manager_linux.o'",
        "hipcc --offload-arch=gfx1103 -o build/b6a_probe build/b6a_probe.o "
        "build/session_host_linux.strict.o build/studio_kernel_linux.strict.o "
        '$COMMON $FROMCACHE $KOBJS "$LIBRAW" -lz -lturbojpeg -lcrypto -llz4 -pthread',
        "hipcc --offload-arch=gfx1103 -o build/studio_capi_probe build/studio_capi_probe.o "
        "build/studio_kernel_linux.strict.o "
        '$COMMON $FROMCACHE $KOBJS "$LIBRAW" -lz -lturbojpeg -lcrypto -llz4 -pthread',
        "echo BUILD_OK",
    ]
    return "\n".join(lines) + "\n"


def ssh(host: str, cmd: str, stdin: bytes | None = None, timeout: int = 2400):
    return subprocess.run(["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=15", host, cmd],
                          input=stdin, capture_output=True, timeout=timeout)


REMOTE_DIR = "~/builds/blazingtable/b6a-studio"


def parse_kv(text: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for line in text.splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            if re.fullmatch(r"[a-z0-9_]+", k.strip()):
                out[k.strip()] = v.strip()
    return out


def flag(doc: dict[str, str], key: str) -> bool:
    return doc.get(key) == "1"


def test_live_linux(host: str) -> None:
    """Sync a minimal snapshot, compile strict, link and run both probes on Linux."""
    staging = Path(tempfile.mkdtemp(prefix="bt_p28b_b6a_sync_"))
    try:
        probe_dir = staging / "probe"
        probe_dir.mkdir(parents=True)
        (probe_dir / "b6a_probe.cpp").write_text(PROBE_SRC, encoding="utf-8")
        (probe_dir / "make_dng.py").write_text(FIXTURE_SRC, encoding="utf-8")
        (probe_dir / "studio_capi_probe.cpp").write_text(
            read("bench/test_studio_capi.cpp"), encoding="utf-8")
        (probe_dir / "build.sh").write_text(build_remote_script(), encoding="utf-8")
        support = staging / "support" / "simd"
        support.mkdir(parents=True)
        (support / "simd.h").write_text(SIMD_STUB, encoding="utf-8")

        proc = ssh(host, f"mkdir -p {REMOTE_DIR}/probe/out {REMOTE_DIR}/support/simd")
        check("linux_ssh_reachable", proc.returncode == 0, (proc.stderr or b"").decode()[-300:])
        if proc.returncode != 0:
            return

        def push(paths: list[str], cwd: Path) -> None:
            env = dict(os.environ, COPYFILE_DISABLE="1")
            tar = subprocess.run(["tar", "-czf", "-", "--no-xattrs", "-C", str(cwd), *paths],
                                 capture_output=True, timeout=900, env=env)
            assert tar.returncode == 0, tar.stderr[-400:]
            res = ssh(host, f"tar -xzf - -C {REMOTE_DIR} 2>/dev/null", stdin=tar.stdout)
            assert res.returncode == 0, (res.stderr or b"")[-400:]

        push(["src", "third_party"], ROOT)
        push(["probe", "support"], staging)

        proc = ssh(host, f"sh {REMOTE_DIR}/probe/build.sh", timeout=3600)
        body = ((proc.stdout or b"") + (proc.stderr or b"")).decode(errors="replace")
        check("linux_strict_compile_clean", "STRICT_OK" in body,
              body[-1500:] if "STRICT_OK" not in body else "")
        check("linux_probe_links", proc.returncode == 0 and "BUILD_OK" in body, body[-2500:])
        if proc.returncode != 0 or "BUILD_OK" not in body:
            return

        proc = ssh(host, f"ldd {REMOTE_DIR}/build/b6a_probe 2>&1 || true", timeout=300)
        ldd_text = (proc.stdout or b"").decode(errors="replace")
        hits = [lib for lib in FORBIDDEN_LINUX if lib in ldd_text]
        check("linux_probe_zero_forbidden_libs", not hits, f"{hits} :: {ldd_text[-300:]}")
        check("linux_probe_links_hip", "libamdhip64" in ldd_text, ldd_text[-300:])

        proc = ssh(host, f"python3 {REMOTE_DIR}/probe/make_dng.py "
                         f"{REMOTE_DIR}/probe/out/fixture.dng 320 240", timeout=600)
        check("linux_fixture_written", proc.returncode == 0,
              ((proc.stderr or b"") + (proc.stdout or b"")).decode(errors="replace")[-400:])
        if proc.returncode != 0:
            return

        proc = ssh(host, f"{REMOTE_DIR}/build/b6a_probe {REMOTE_DIR}/probe/out/fixture.dng "
                         f"{REMOTE_DIR}/probe/out", timeout=1800)
        stdout = (proc.stdout or b"").decode(errors="replace")
        stderr = (proc.stderr or b"").decode(errors="replace")
        check("linux_probe_runs", proc.returncode == 0, (stderr or stdout)[-800:])
        if proc.returncode != 0:
            return
        doc = parse_kv(stdout)
        check("linux_probe_completed", flag(doc, "probe_done"), stdout[-400:])
        evaluate_probe(doc, "linux")

        proc = ssh(host, f"{REMOTE_DIR}/build/studio_capi_probe "
                         f"{REMOTE_DIR}/probe/out/capi-store {REMOTE_DIR}/probe/out/fixture.dng",
                   timeout=1800)
        capi_out = ((proc.stdout or b"") + (proc.stderr or b"")).decode(errors="replace")
        check("linux_bench_studio_capi_passes",
              proc.returncode == 0 and "ALL STUDIO C ABI CHECKS PASSED" in capi_out,
              capi_out[-1200:])
    finally:
        shutil.rmtree(staging, ignore_errors=True)


def evaluate_probe(doc: dict[str, str], where: str) -> None:
    """Assertions over one probe run (the same keys on every host)."""
    check(f"{where}_luts_written", flag(doc, "luts_written"), doc.get("luts_written", ""))
    check(f"{where}_hip_init_ok", flag(doc, "hip_init_ok"), doc.get("hip_init_err", ""))
    check(f"{where}_hip_load_ok", flag(doc, "hip_load_ok"), doc.get("hip_load_err", ""))
    check(f"{where}_hip_lut_a_ok", flag(doc, "hip_lut_a_ok"), doc.get("hip_render_err", ""))
    check(f"{where}_hip_lut_b_ok", flag(doc, "hip_lut_b_ok"), doc.get("hip_render_err", ""))
    check(f"{where}_hip_lut_distinct", flag(doc, "hip_lut_distinct"),
          f"{doc.get('hip_lut_a_hash')} vs {doc.get('hip_lut_b_hash')}")
    check(f"{where}_hip_two_lut_layers_ok", flag(doc, "hip_two_lut_ok"),
          doc.get("hip_render_err", ""))
    check(f"{where}_hip_two_lut_layers_distinct", flag(doc, "hip_two_lut_distinct"),
          f"{doc.get('hip_two_lut_hash')} vs {doc.get('hip_lut_a_hash')}/"
          f"{doc.get('hip_lut_b_hash')}")
    check(f"{where}_hip_lut_repeat_bit_identical", flag(doc, "hip_lut_repeat_bit_identical"),
          doc.get("hip_lut_repeat_ok", ""))
    check(f"{where}_hip_shutdown_clears_raw", flag(doc, "hip_shutdown_clears_raw"))
    check(f"{where}_hip_reinit_ok", flag(doc, "hip_reinit_ok"), doc.get("hip_reinit_err", ""))
    check(f"{where}_hip_reinit_lut_ok", flag(doc, "hip_reinit_lut_ok"),
          doc.get("hip_render_err", ""))
    check(f"{where}_hip_reinit_bit_identical", flag(doc, "hip_reinit_bit_identical"),
          f"{doc.get('hip_reinit_lut_hash')} vs {doc.get('hip_lut_a_hash')}")

    check(f"{where}_session_start_ok", flag(doc, "session_start_ok"),
          doc.get("session_start_err", ""))
    check(f"{where}_session_state_running", flag(doc, "session_state_running"))
    check(f"{where}_session_socket_path_canonical",
          doc.get("session_socket_path", "").startswith("/tmp/blazingtable_") and
          doc.get("session_socket_path", "").endswith("_b6aprobe.sock"),
          doc.get("session_socket_path", ""))
    check(f"{where}_session_socket_exists", flag(doc, "session_socket_exists"))
    check(f"{where}_session_ping_ok", flag(doc, "session_ping_ok"),
          doc.get("session_ping_resp", "")[:200])
    check(f"{where}_session_get_state_ok", flag(doc, "session_get_state_ok"))
    check(f"{where}_session_apply_patch_ok", flag(doc, "session_apply_patch_ok"),
          doc.get("session_apply_patch_resp", "")[:200])
    check(f"{where}_session_state_updated_callback", flag(doc, "session_state_updated_callback"))
    check(f"{where}_session_decisional_warm_refused", flag(doc, "session_decisional_warm_refused"),
          doc.get("session_decisional_resp", "")[:200])
    check(f"{where}_session_render_ok", flag(doc, "session_render_ok"),
          doc.get("session_render_resp", "")[:300])
    check(f"{where}_session_render_wrote_file", flag(doc, "session_render_wrote_file"))
    check(f"{where}_session_render_nan_zero", flag(doc, "session_render_nan_zero"),
          doc.get("session_render_resp", "")[:300])
    check(f"{where}_session_shutdown_ok", flag(doc, "session_shutdown_ok"))
    check(f"{where}_session_stopped", flag(doc, "session_stopped"))
    check(f"{where}_session_socket_unlinked", flag(doc, "session_socket_unlinked"))

    check(f"{where}_capi_create_ok", flag(doc, "capi_create_ok"))
    check(f"{where}_capi_describe_ok", flag(doc, "capi_describe_ok"))
    check(f"{where}_capi_doc_open_ok", flag(doc, "capi_doc_open_ok"),
          doc.get("capi_doc_open_resp", "")[:220])
    check(f"{where}_capi_decode_count_one", flag(doc, "capi_decode_count_one"))
    check(f"{where}_capi_grade_apply_ok", flag(doc, "capi_grade_apply_ok"),
          doc.get("capi_grade_apply_resp", "")[:220])
    check(f"{where}_capi_render_ok", flag(doc, "capi_render_ok"),
          doc.get("capi_render_resp", "")[:300])
    check(f"{where}_capi_doc_inspect_metrics", flag(doc, "capi_doc_inspect_metrics"))
    check(f"{where}_capi_ledger_verified", flag(doc, "capi_ledger_verified"))
    check(f"{where}_capi_solve_match_fails_loud", flag(doc, "capi_solve_match_fails_loud"))
    check(f"{where}_capi_dust_detect_fails_loud", flag(doc, "capi_dust_detect_fails_loud"))
    check(f"{where}_capi_ai_prewarm_fails_loud", flag(doc, "capi_ai_prewarm_fails_loud"))
    check(f"{where}_capi_typed_unknown_method", flag(doc, "capi_typed_unknown_method"),
          doc.get("capi_unknown_resp", "")[:200])
    check(f"{where}_capi_null_texture_rejected", flag(doc, "capi_null_texture_rejected"),
          doc.get("capi_null_texture_err", ""))
    check(f"{where}_capi_null_kernel_safe", flag(doc, "capi_null_kernel_safe"))
    check(f"{where}_capi_mtl_device_null", flag(doc, "capi_mtl_device_null"))
    check(f"{where}_capi_doc_close_ok", flag(doc, "capi_doc_close_ok"))
    check(f"{where}_capi_destroyed", flag(doc, "capi_destroyed"))

    check(f"{where}_dust_detect_not_ok", not flag(doc, "dust_detect_ok_flag"))
    check(f"{where}_dust_detect_error_tagged", flag(doc, "dust_detect_error_tagged"),
          doc.get("dust_detect_error", "")[:200])
    check(f"{where}_dust_detect_zero_spots", doc.get("dust_detect_spots") == "0",
          doc.get("dust_detect_spots", ""))
    check(f"{where}_dust_detect_zero_frames_used", doc.get("dust_detect_frames_used") == "0",
          doc.get("dust_detect_frames_used", ""))
    check(f"{where}_dust_detect_frames_considered",
          doc.get("dust_detect_frames_considered") == "3",
          doc.get("dust_detect_frames_considered", ""))
    check(f"{where}_dust_detect_no_frame_used", flag(doc, "dust_detect_no_frame_used"))
    check(f"{where}_dust_json_ok_false", flag(doc, "dust_json_ok_false"))
    check(f"{where}_dust_spots_json_empty", flag(doc, "dust_spots_json_empty"))
    check(f"{where}_dust_grade_written", flag(doc, "dust_grade_written"),
          doc.get("dust_grade_err", ""))
    check(f"{where}_dust_grade_has_retouch", flag(doc, "dust_grade_has_retouch"))
    check(f"{where}_dust_grade_has_sensor_spot", flag(doc, "dust_grade_has_sensor_spot"))
    check(f"{where}_grader_not_ok", not flag(doc, "grader_ok_flag"))
    check(f"{where}_grader_error_tagged", flag(doc, "grader_error_tagged"),
          doc.get("grader_error", "")[:200])
    check(f"{where}_grader_ops_empty", flag(doc, "grader_ops_empty"))
    check(f"{where}_grader_note_matches", flag(doc, "grader_note_matches"))
    check(f"{where}_grader_iters_zero", doc.get("grader_iters") == "0",
          doc.get("grader_iters", ""))


def main() -> int:
    parser = argparse.ArgumentParser(description="P28-B6a Linux studio/core contract probe")
    parser.add_argument("--live-linux", action="store_true",
                        help="also sync, compile and run the probes on a Linux host over ssh")
    parser.add_argument("--host", default="catherine", help="ssh host for --live-linux")
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    test_source_contract()
    host_syntax_check()
    if args.live_linux:
        test_live_linux(args.host)
    print(f"\nP28-B6a Linux studio/core: {PASS} passed, {FAIL} failed", flush=True)
    return 0 if FAIL == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
