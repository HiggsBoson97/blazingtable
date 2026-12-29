#!/usr/bin/env python3
"""P28-B1 — portable platform shims + the 4-variant CMake matrix.

Compiles a focused C++20 probe straight against src/platform/platform_compat.cpp (no
Apple framework, no core archive) and drives the real shims live:

  * sha256_bytes matches the NIST vectors and sha256_file matches hashlib on a multi-chunk
    file, failing loudly on a missing path without touching the output digest;
  * executable_path() resolves to the running probe, current_rss_mb() and
    available_ram_mb() report the live process and host headroom;
  * lz4_compress / lz4_decompress round-trip both a compressible and an incompressible
    buffer byte for byte, and refuse a destination that cannot hold the block;
  * parallel_for visits every index exactly once and reduces bit-identically to the
    sequential loop for 1, 3 and default worker counts, and rethrows a worker exception.

Then it configures the real CMake project per variant — the default Apple GUI+CLI build,
the Apple CLI build (-DBT_BUILD_GUI=OFF) and the AMD CLI matrix — and checks the backend
options and defaults, the absence of every SwiftUI / app-bundle target in the CLI
variants, and loud rejection of an invalid BT_COMPUTE_BACKEND / BT_DECISION_BACKEND.

Source-contract checks pin the shims to one portable surface: no Apple header in the
public header, both platform implementations in the .cpp, the three call sites migrated
off direct Apple APIs, the CMake gates, and the Makefile wiring plus the Linux ldd gate.
"""
from __future__ import annotations

import hashlib
import json
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
OUT_DIR = Path(tempfile.gettempdir()) / "bt_p28b_b1_platform"
PASS, FAIL = 0, 0

LOCAL_PATHS = ("/" + "Users/", "/" + "Volumes/")
BANNED_MODELS = ("depth anything", "depth_anything", "lfm3-1.7b", "clip-vit", "openai/clip")
DOLLAR = "$"

NIST_ABC = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
NIST_EMPTY = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
NIST_TWO_BLOCK = "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"

PROBE_SRC = r'''
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <vector>

#include "platform/platform_compat.h"

namespace {

std::string q(const std::string& s) {
  std::string out = "\"";
  for (unsigned char c : s) {
    if (c == '"' || c == '\\') {
      out.push_back('\\');
      out.push_back(char(c));
    } else if (c < 0x20) {
      char buf[8];
      std::snprintf(buf, sizeof(buf), "\\u%04x", unsigned(c));
      out += buf;
    } else {
      out.push_back(char(c));
    }
  }
  out.push_back('"');
  return out;
}

std::string read_all(const std::string& path) {
  std::ifstream in(path, std::ios::binary);
  return std::string((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
}

const char* flag(bool v) { return v ? "true" : "false"; }

}  // namespace

int main(int argc, char** argv) {
  using bt::platform::available_ram_mb;
  using bt::platform::current_rss_mb;
  using bt::platform::executable_path;
  using bt::platform::lz4_compress;
  using bt::platform::lz4_compress_bound;
  using bt::platform::lz4_decompress;
  using bt::platform::parallel_for;
  using bt::platform::sha256_bytes;
  using bt::platform::sha256_file;

  const std::string file_path = argc > 1 ? argv[1] : "";

  std::string out = "{";
  out += "\"sha256_abc\":" + q(sha256_bytes(std::string("abc")));
  out += ",\"sha256_empty\":" + q(sha256_bytes(std::string()));
  const char* two_block = "abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq";
  out += ",\"sha256_two_block\":" + q(sha256_bytes(two_block, std::strlen(two_block)));

  std::string file_hex;
  std::string file_err;
  const bool file_ok = sha256_file(file_path, file_hex, file_err);
  out += ",\"file_ok\":" + std::string(flag(file_ok));
  out += ",\"file_hex\":" + q(file_hex);
  out += ",\"file_err\":" + q(file_err);
  const std::string content = read_all(file_path);
  out += ",\"file_bytes\":" + std::to_string(content.size());
  out += ",\"file_mem_hex\":" + q(sha256_bytes(content));

  std::string missing_hex = "untouched";
  std::string missing_err;
  const bool missing_ok = sha256_file(file_path + ".absent", missing_hex, missing_err);
  out += ",\"missing_ok\":" + std::string(flag(missing_ok));
  out += ",\"missing_hex\":" + q(missing_hex);
  out += ",\"missing_err\":" + q(missing_err);

  const std::string exe = executable_path();
  out += ",\"executable_path\":" + q(exe);
  char num[64];
  std::snprintf(num, sizeof(num), "%.3f", current_rss_mb());
  out += ",\"rss_mb\":" + std::string(num);
  std::snprintf(num, sizeof(num), "%.3f", available_ram_mb());
  out += ",\"available_ram_mb\":" + std::string(num);

  std::vector<uint8_t> compressible(1u << 20);
  for (size_t i = 0; i < compressible.size(); ++i) compressible[i] = uint8_t((i / 97) & 0x3F);
  std::vector<uint8_t> packed(lz4_compress_bound(compressible.size()));
  const size_t enc = lz4_compress(compressible.data(), compressible.size(), packed.data(),
                                  packed.size());
  std::vector<uint8_t> unpacked(compressible.size());
  const size_t dec =
      enc > 0 ? lz4_decompress(packed.data(), enc, unpacked.data(), unpacked.size()) : 0;
  out += ",\"lz4_enc\":" + std::to_string(enc);
  out += ",\"lz4_dec\":" + std::to_string(dec);
  out += ",\"lz4_raw_len\":" + std::to_string(compressible.size());
  out += ",\"lz4_roundtrip\":" +
         std::string(flag(enc > 0 && dec == compressible.size() && unpacked == compressible));
  out += ",\"lz4_shrinks\":" + std::string(flag(enc > 0 && enc < compressible.size()));

  std::vector<uint8_t> noisy(64u << 10);
  uint32_t state = 0x1234567u;
  for (size_t i = 0; i < noisy.size(); ++i) {
    state = state * 1664525u + 1013904223u;
    noisy[i] = uint8_t(state >> 24);
  }
  std::vector<uint8_t> npacked(lz4_compress_bound(noisy.size()));
  const size_t nenc = lz4_compress(noisy.data(), noisy.size(), npacked.data(), npacked.size());
  std::vector<uint8_t> nunpacked(noisy.size());
  const size_t ndec =
      nenc > 0 ? lz4_decompress(npacked.data(), nenc, nunpacked.data(), nunpacked.size()) : 0;
  out += ",\"lz4_noisy_enc\":" + std::to_string(nenc);
  out += ",\"lz4_noisy_roundtrip\":" +
         std::string(flag(nenc > 0 && ndec == noisy.size() && nunpacked == noisy));

  std::vector<uint8_t> tiny(8);
  out += ",\"lz4_tiny_dst\":" +
         std::to_string(lz4_compress(compressible.data(), compressible.size(), tiny.data(),
                                     tiny.size()));
  out += ",\"lz4_bound_ok\":" +
         std::string(flag(lz4_compress_bound(compressible.size()) > compressible.size()));

  const size_t n = 100000;
  long long sequential = 0;
  for (size_t i = 0; i < n; ++i) sequential += (long long)i * 7 - 3;
  const auto exact = [&](size_t threads) {
    std::vector<long long> partial(n, 0);
    std::vector<uint8_t> visits(n, 0);
    parallel_for(
        n,
        [&](size_t i) {
          partial[i] = (long long)i * 7 - 3;
          visits[i] = uint8_t(visits[i] + 1);
        },
        threads);
    long long total = 0;
    bool once = true;
    for (size_t i = 0; i < n; ++i) {
      total += partial[i];
      once = once && visits[i] == 1;
    }
    return total == sequential && once;
  };
  out += ",\"parallel_exact_1t\":" + std::string(flag(exact(1)));
  out += ",\"parallel_exact_3t\":" + std::string(flag(exact(3)));
  out += ",\"parallel_exact_default\":" + std::string(flag(exact(0)));

  size_t zero_calls = 0;
  parallel_for(0, [&](size_t) { ++zero_calls; });
  out += ",\"parallel_zero_count\":" + std::to_string(zero_calls);
  bool threw = false;
  try {
    parallel_for(64, [](size_t i) { if (i == 17) throw std::runtime_error("boom"); }, 4);
  } catch (const std::runtime_error&) {
    threw = true;
  }
  out += ",\"parallel_throws\":" + std::string(flag(threw));
  out += ",\"max_threads_cap\":" + std::to_string(bt::platform::kMaxParallelThreads);
  out += "}";
  std::printf("%s\n", out.c_str());
  return 0;
}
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


def build_probe() -> Path | None:
    clang = shutil.which("clang++")
    check("clangxx_available", clang is not None, clang or "clang++ not on PATH")
    if clang is None:
        return None
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    source = OUT_DIR / "p28b_probe.cpp"
    source.write_text(PROBE_SRC, encoding="utf-8")
    binary = OUT_DIR / "p28b_probe"
    cmd = [clang, "-std=c++20", "-O2", "-fno-fast-math", "-Wall", "-Wextra",
           "-Wno-unused-parameter", "-Werror=uninitialized", "-I", str(SRC),
           str(source), str(SRC / "platform/platform_compat.cpp")]
    if sys.platform == "darwin":
        cmd += ["-lcompression"]
    cmd += ["-o", str(binary)]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    warnings = [line for line in (proc.stderr or "").splitlines() if "warning:" in line]
    check("probe_compiles_clean",
          proc.returncode == 0 and not warnings,
          (proc.stderr or proc.stdout)[-800:] or "; ".join(warnings[:3]))
    return binary if proc.returncode == 0 else None


def test_source_contract() -> None:
    header = read("src/platform/platform_compat.h")
    cpp = read("src/platform/platform_compat.cpp")
    grade = read("src/studio/grade_graph.cpp")
    engine = read("src/silicon/decisional_engine.mm")
    engine_h = read("src/silicon/decisional_engine.h")
    cache = read("src/silicon/feature_cache.mm")
    cmake = read("CMakeLists.txt")
    makefile = read("Makefile")

    includes = [line.strip() for line in header.splitlines() if line.strip().startswith("#include")]
    check("header_pure_cpp20_no_apple",
          "#pragma once" in header and "#import" not in header and "@interface" not in header
          and bool(includes) and all(line.startswith("#include <") for line in includes)
          and all(token not in " ".join(includes)
                  for token in ("Foundation", "Metal", "CoreML", "CommonCrypto", "compression.h")),
          "; ".join(includes)[:300])
    for symbol in ("std::string sha256_bytes(", "bool sha256_file(", "std::string executable_path(",
                   "double current_rss_mb(", "double available_ram_mb(",
                   "size_t lz4_compress(", "size_t lz4_decompress(", "void parallel_for(",
                   "void run_parallel(", "kMaxParallelThreads"):
        check(f"header_declares_{symbol.split()[0].replace(':', '_')}", symbol in header, symbol)

    for token in ("CommonCrypto/CommonDigest.h", "compression.h", "mach-o/dyld.h",
                  "MACH_TASK_BASIC_INFO", "mach_task_self"):
        check(f"cpp_macos_branch_{token.split('/')[-1].replace('.', '_')}", token in cpp, token)
    for token in ("openssl/evp.h", "lz4.h", "/proc/self/exe", "/proc/self/status",
                  "/proc/meminfo", "readlink", "LZ4_compress_default", "LZ4_decompress_safe"):
        check(f"cpp_linux_branch_{token.replace('/', '_').replace('.', '_')}", token in cpp, token)
    check("cpp_sha256_uses_evp_not_deprecated_api",
          "EVP_DigestInit_ex" in cpp and "EVP_sha256()" in cpp and "EVP_MD_CTX_new" in cpp
          and "openssl/sha.h" not in cpp)
    check("cpp_skips_macos_unavailable_api",
          "API_UNAVAILABLE(macos)" in cpp and "os_proc_available_memory()" not in cpp
          and "os/proc.h" not in cpp)
    check("cpp_parallel_uses_bounded_std_threads",
          "std::thread" in cpp and "std::rethrow_exception" in cpp and ".join()" in cpp
          and "kMaxParallelThreads" in cpp)

    for rel, text in (("src/platform/platform_compat.h", header),
                      ("src/platform/platform_compat.cpp", cpp)):
        suffix = Path(rel).suffix[1:]
        low = text.lower()
        check(f"no_banned_models_{suffix}", all(tok not in low for tok in BANNED_MODELS))
        check(f"no_local_paths_{suffix}", all(needle not in text for needle in LOCAL_PATHS))

    check("grade_graph_uses_platform_sha256",
          "platform/platform_compat.h" in grade and "CommonCrypto" not in grade
          and "platform::sha256_bytes(data, size)" in grade and "CC_SHA256" not in grade)
    check("decisional_engine_uses_platform_executable_path",
          "platform/platform_compat.h" in engine and "platform::executable_path()" in engine
          and "_NSGetExecutablePath" not in engine and "mach-o/dyld.h" not in engine)
    check("decisional_engine_header_keeps_plain_cpp",
          "platform_compat.h" in engine_h and "@interface" not in engine_h
          and "Foundation" not in engine_h)
    check("feature_cache_uses_platform_lz4",
          "platform/platform_compat.h" in cache and "platform::lz4_compress(" in cache
          and "platform::lz4_decompress(" in cache and "<compression.h>" not in cache
          and "compression_encode_buffer" not in cache
          and "compression_decode_buffer" not in cache)

    check("cmake_wires_platform_compat", "src/platform/platform_compat.cpp" in cmake)
    for option in ("BT_COMPUTE_BACKEND", "BT_BUILD_GUI", "BT_DECISION_BACKEND",
                   "BT_ENABLE_COREML", "BT_HIP_ARCH"):
        check(f"cmake_option_{option}",
              f"set({option} " in cmake or f"option({option} " in cmake, option)
    check("cmake_defaults_match_shipping_variant",
          'set(BT_COMPUTE_BACKEND "METAL"' in cmake and "option(BT_BUILD_GUI" in cmake
          and 'set(BT_DECISION_BACKEND "MLX"' in cmake and '"gfx1103"' in cmake
          and "option(BT_ENABLE_COREML" in cmake)
    check("cmake_rejects_invalid_backend",
          f"BT_COMPUTE_BACKEND='{DOLLAR}{{BT_COMPUTE_BACKEND}}' is invalid" in cmake
          and f"BT_DECISION_BACKEND='{DOLLAR}{{BT_DECISION_BACKEND}}' is invalid" in cmake
          and "FATAL_ERROR" in cmake)
    check("cmake_gates_objcxx_behind_apple",
          "project(blazingtable VERSION" in cmake and "LANGUAGES C CXX)" in cmake
          and "if(APPLE)\n  enable_language(OBJCXX)" in cmake)
    check("cmake_gates_apple_flags",
          re.search(r"if\(APPLE\).*?-mcpu=apple-m1", cmake, re.S) is not None
          and re.search(r"if\(APPLE\).*?-fobjc-arc", cmake, re.S) is not None
          and re.search(r"if\(APPLE\).*?brew --prefix", cmake, re.S) is not None)
    check("cmake_tags_linux_x86_64_v3",
          "-march=x86-64-v3" in cmake and "-march=native" in cmake
          and "CMAKE_SYSTEM_PROCESSOR" in cmake)
    check("cmake_gates_metallib_behind_metal_backend",
          'if(APPLE AND BT_COMPUTE_BACKEND STREQUAL "METAL")' in cmake
          and "add_custom_target(metal_shaders" in cmake)
    check("cmake_gates_swift_app_behind_gui",
          "if(BT_BUILD_GUI AND APPLE" in cmake
          and "add_custom_target(blazingtable-app-target" in cmake
          and "swiftc -O -swift-version" in cmake)
    check("cmake_linux_finds_deps",
          all(tok in cmake for tok in ("find_package(OpenSSL", "find_package(ZLIB",
                                       "find_package(CURL", "pkg_check_modules(LZ4",
                                       "pkg_check_modules(TURBOJPEG")))
    stripped = "\n".join(line.split("#", 1)[0] for line in cmake.splitlines())
    check("cmake_keeps_no_fast_math", "-fno-fast-math" in stripped and "-ffast-math" not in stripped)
    check("makefile_wires_p28b_suite",
          "tests/test_p28b_b1_platform_cmake.py" in makefile
          and "PY_SUITES_FAST" in makefile.split("tests/test_p28b_b1_platform_cmake.py")[0])
    check("makefile_has_linux_forbidden_lib_gate",
          "FORBIDDEN_LINUX :=" in makefile and "ldd" in makefile and "uname -s" in makefile
          and "libamdhip64.so" in makefile and "libhsa-runtime64.so" in makefile
          and "libblazingtable_libraw.a" in makefile)
    for token in ("libgtk", "libgdk", "libcairo", "libpango", "libglib", "libX11", "libGL",
                  "libOpenGL", "libOpenCL", "libonnx", "liblensfun", "libgphoto",
                  "libflickcurl", "libcolord", "libraw\\.so"):
        check(f"makefile_linux_rejects_{token.split(chr(92))[0]}", token in makefile, token)


def test_probe(probe: Path) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    payload = (b"blazingtable P28-B1 platform shim\n" * 8192) + bytes(range(256)) * 4
    data_file = OUT_DIR / "payload.bin"
    data_file.write_bytes(payload)
    proc = subprocess.run([str(probe), str(data_file)], capture_output=True, text=True,
                          timeout=120)
    check("probe_exit0", proc.returncode == 0, (proc.stderr or proc.stdout)[-300:])
    try:
        doc = json.loads(proc.stdout)
    except json.JSONDecodeError as exc:
        check("probe_json", False, f"{exc}: {proc.stdout[:300]}")
        return
    check("probe_json", True)

    check("sha256_nist_abc", doc.get("sha256_abc") == NIST_ABC, str(doc.get("sha256_abc")))
    check("sha256_nist_empty", doc.get("sha256_empty") == NIST_EMPTY, str(doc.get("sha256_empty")))
    check("sha256_nist_two_block", doc.get("sha256_two_block") == NIST_TWO_BLOCK,
          str(doc.get("sha256_two_block")))

    expected_hex = hashlib.sha256(payload).hexdigest()
    check("sha256_file_matches_hashlib",
          doc.get("file_ok") is True and doc.get("file_hex") == expected_hex,
          f"ok={doc.get('file_ok')} err={doc.get('file_err')} hex={str(doc.get('file_hex'))[:16]}")
    check("sha256_file_multi_chunk_parity",
          doc.get("file_bytes") == len(payload) and doc.get("file_mem_hex") == expected_hex,
          f"bytes={doc.get('file_bytes')} mem={str(doc.get('file_mem_hex'))[:16]}")
    check("sha256_file_missing_fails_loud",
          doc.get("missing_ok") is False and doc.get("missing_hex") == "untouched"
          and doc.get("missing_err") == "open_failed",
          f"ok={doc.get('missing_ok')} hex={doc.get('missing_hex')} err={doc.get('missing_err')}")

    exe = doc.get("executable_path") or ""
    check("executable_path_is_the_probe",
          exe != "" and Path(exe).name == probe.name and Path(exe).is_file(), f"{exe} vs {probe}")
    check("executable_path_is_absolute", exe.startswith("/"), exe)
    check("current_rss_mb_positive",
          isinstance(doc.get("rss_mb"), (int, float)) and doc["rss_mb"] > 0,
          str(doc.get("rss_mb")))
    check("available_ram_mb_positive",
          isinstance(doc.get("available_ram_mb"), (int, float)) and doc["available_ram_mb"] > 0,
          str(doc.get("available_ram_mb")))
    check("available_ram_mb_plausible",
          isinstance(doc.get("available_ram_mb"), (int, float))
          and doc["available_ram_mb"] <= (1 << 20),
          str(doc.get("available_ram_mb")))

    check("lz4_compressible_encodes",
          isinstance(doc.get("lz4_enc"), int) and doc["lz4_enc"] > 0, str(doc.get("lz4_enc")))
    check("lz4_compressible_shrinks", doc.get("lz4_shrinks") is True, str(doc.get("lz4_shrinks")))
    check("lz4_compressible_roundtrip",
          doc.get("lz4_roundtrip") is True and doc.get("lz4_dec") == doc.get("lz4_raw_len"),
          f"dec={doc.get('lz4_dec')} raw={doc.get('lz4_raw_len')}")
    check("lz4_incompressible_roundtrip", doc.get("lz4_noisy_roundtrip") is True,
          str(doc.get("lz4_noisy_enc")))
    check("lz4_tiny_dst_rejected", doc.get("lz4_tiny_dst") == 0, str(doc.get("lz4_tiny_dst")))
    check("lz4_compress_bound_above_payload", doc.get("lz4_bound_ok") is True,
          str(doc.get("lz4_bound_ok")))

    for key in ("parallel_exact_1t", "parallel_exact_3t", "parallel_exact_default"):
        check(key, doc.get(key) is True, str(doc.get(key)))
    check("parallel_zero_count_no_calls", doc.get("parallel_zero_count") == 0,
          str(doc.get("parallel_zero_count")))
    check("parallel_worker_exception_propagates", doc.get("parallel_throws") is True,
          str(doc.get("parallel_throws")))
    cap = doc.get("max_threads_cap")
    check("parallel_thread_cap_bounded", isinstance(cap, int) and 1 <= cap <= 16, str(cap))


def cmake_generator() -> list[str]:
    return ["-G", "Ninja"] if shutil.which("ninja") else []


def configure(build_dir: Path, *args: str):
    cmd = ["cmake", "-S", str(ROOT), "-B", str(build_dir), *cmake_generator(), *args]
    return subprocess.run(cmd, capture_output=True, text=True, timeout=900)


def cache_value(build_dir: Path, key: str) -> str | None:
    cache = build_dir / "CMakeCache.txt"
    if not cache.is_file():
        return None
    for line in cache.read_text().splitlines():
        if line.startswith(f"{key}:"):
            return line.split("=", 1)[1] if "=" in line else ""
    return None


def build_plan(build_dir: Path) -> str:
    for name in ("build.ninja", "Makefile"):
        path = build_dir / name
        if path.is_file():
            return path.read_text(errors="replace")
    return ""


def plans_cli_binary(plan: str) -> bool:
    return re.search(r"^(?:build )?blazingtable:", plan, re.M) is not None


def test_cmake_matrix() -> None:
    cmake_bin = shutil.which("cmake")
    check("cmake_available", cmake_bin is not None, cmake_bin or "cmake not on PATH")
    if cmake_bin is None:
        return
    root = Path(tempfile.mkdtemp(prefix="bt_p28b_cmake_"))
    try:
        default_dir = root / "apple_gui_cli"
        proc = configure(default_dir)
        check("cmake_default_configures", proc.returncode == 0,
              (proc.stderr or proc.stdout)[-600:])
        if proc.returncode == 0:
            check("cache_default_compute_backend",
                  cache_value(default_dir, "BT_COMPUTE_BACKEND") == "METAL",
                  str(cache_value(default_dir, "BT_COMPUTE_BACKEND")))
            check("cache_default_build_gui", cache_value(default_dir, "BT_BUILD_GUI") == "ON",
                  str(cache_value(default_dir, "BT_BUILD_GUI")))
            check("cache_default_decision_backend",
                  cache_value(default_dir, "BT_DECISION_BACKEND") == "MLX",
                  str(cache_value(default_dir, "BT_DECISION_BACKEND")))
            check("cache_default_enable_coreml",
                  cache_value(default_dir, "BT_ENABLE_COREML") == "ON",
                  str(cache_value(default_dir, "BT_ENABLE_COREML")))
            check("cache_default_hip_arch", cache_value(default_dir, "BT_HIP_ARCH") == "gfx1103",
                  str(cache_value(default_dir, "BT_HIP_ARCH")))
            plan = build_plan(default_dir)
            check("gui_variant_plans_app_bundle", "Blazingtable.app" in plan,
                  "no app bundle output")
            check("gui_variant_plans_app_target", "blazingtable-app-target" in plan,
                  "no blazingtable-app-target")
            check("gui_variant_plans_swiftc", "swiftc" in plan, "no swiftc invocation")
            check("gui_variant_plans_cli_binary", plans_cli_binary(plan),
                  "the blazingtable CLI target is missing")
            check("gui_variant_plans_metallib", "spatial_kernels.metallib" in plan,
                  "no metallib output")
            check("gui_variant_plans_platform_compat", "platform_compat" in plan,
                  "platform_compat.cpp not in the core library")

        cli_dir = root / "apple_cli"
        proc = configure(cli_dir, "-DBT_BUILD_GUI=OFF")
        check("cmake_apple_cli_configures", proc.returncode == 0,
              (proc.stderr or proc.stdout)[-600:])
        if proc.returncode == 0:
            check("cache_cli_build_gui_off", cache_value(cli_dir, "BT_BUILD_GUI") == "OFF",
                  str(cache_value(cli_dir, "BT_BUILD_GUI")))
            check("cache_cli_keeps_default_backends",
                  cache_value(cli_dir, "BT_COMPUTE_BACKEND") == "METAL"
                  and cache_value(cli_dir, "BT_DECISION_BACKEND") == "MLX",
                  str(cache_value(cli_dir, "BT_COMPUTE_BACKEND")))
            cli_plan = build_plan(cli_dir)
            check("cli_variant_has_no_app_bundle", "Blazingtable.app" not in cli_plan,
                  "the GUI bundle leaked into the CLI variant")
            check("cli_variant_has_no_app_target", "blazingtable-app-target" not in cli_plan,
                  "blazingtable-app-target leaked into the CLI variant")
            check("cli_variant_has_no_swiftc", "swiftc" not in cli_plan,
                  "swiftc leaked into the CLI variant")
            check("cli_variant_still_plans_cli_binary", plans_cli_binary(cli_plan),
                  "the blazingtable CLI target is missing")
            check("cli_variant_still_plans_metallib", "spatial_kernels.metallib" in cli_plan,
                  "the metallib is missing from the CLI variant")
            check("cli_variant_still_plans_platform_compat", "platform_compat" in cli_plan,
                  "platform_compat.cpp not in the CLI core library")

        bad_dir = root / "bad_compute_backend"
        proc = configure(bad_dir, "-DBT_COMPUTE_BACKEND=VULKAN")
        body = (proc.stderr or "") + (proc.stdout or "")
        check("cmake_rejects_invalid_compute_backend",
              proc.returncode != 0 and "BT_COMPUTE_BACKEND" in body and "VULKAN" in body,
              f"rc={proc.returncode} {body[-300:]}")
        check("cmake_rejected_variant_wrote_no_build_plan",
              not (bad_dir / "build.ninja").exists() and not (bad_dir / "Makefile").exists(),
              "a build plan exists for a rejected backend")

        bad_decision_dir = root / "bad_decision_backend"
        proc = configure(bad_decision_dir, "-DBT_DECISION_BACKEND=VISION")
        body = (proc.stderr or "") + (proc.stdout or "")
        check("cmake_rejects_invalid_decision_backend",
              proc.returncode != 0 and "BT_DECISION_BACKEND" in body and "VISION" in body,
              f"rc={proc.returncode} {body[-300:]}")

        hip_dir = root / "amd_cli"
        proc = configure(hip_dir, "-DBT_COMPUTE_BACKEND=HIP", "-DBT_DECISION_BACKEND=LOCAL_HIP",
                         "-DBT_BUILD_GUI=OFF")
        check("cmake_amd_cli_matrix_configures", proc.returncode == 0,
              (proc.stderr or proc.stdout)[-600:])
        if proc.returncode == 0:
            hip_plan = build_plan(hip_dir)
            check("cache_amd_cli_compute_backend",
                  cache_value(hip_dir, "BT_COMPUTE_BACKEND") == "HIP"
                  and cache_value(hip_dir, "BT_DECISION_BACKEND") == "LOCAL_HIP",
                  str(cache_value(hip_dir, "BT_COMPUTE_BACKEND")))
            check("cache_hip_arch_kept", cache_value(hip_dir, "BT_HIP_ARCH") == "gfx1103",
                  str(cache_value(hip_dir, "BT_HIP_ARCH")))
            check("amd_cli_variant_has_no_metallib", "spatial_kernels.metallib" not in hip_plan,
                  "the metallib leaked into the HIP backend")
            check("amd_cli_variant_has_no_app_bundle", "Blazingtable.app" not in hip_plan,
                  "the app bundle leaked into the AMD CLI variant")
            check("amd_cli_variant_still_plans_cli_binary", plans_cli_binary(hip_plan),
                  "the blazingtable CLI target is missing")
    finally:
        shutil.rmtree(root, ignore_errors=True)


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    test_source_contract()
    probe = build_probe()
    if probe is not None:
        test_probe(probe)
    test_cmake_matrix()
    print(f"\nP28-B1 platform shims + CMake matrix: {PASS} passed, {FAIL} failed", flush=True)
    return 0 if FAIL == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
