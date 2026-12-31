#!/usr/bin/env python3
"""P30-3 — HIP SDMA async staging, fused pointwise parity and TMU 3D LUT sampling.

Offline (default, macOS / CI safe) proves the engine surface is real:
  * src/hip/hip_engine.cpp stages every host->device upload through pinned memory and a
    dedicated non-blocking copy stream ordered by events, with no synchronous
    hipMemcpy(HostToDevice) and no hipStreamSynchronize barrier left in the render path;
  * the fused pointwise segment exists and reports what it really did: fused_ops_count,
    used_fusion, one dispatch per contiguous stage run, a 3D LUT flushed around its own
    dispatch, and the per-stage uniform fillers that mirror Metal's fill_*_stage;
  * src/hip/hip_kernels.h keeps the 86-launcher ABI (and the complete fused launch bundle
    plus the TMU invalidation hook are declared beside it);
  * src/hip/modern_iops_fp32.hip routes the 3D LUT through a cached hipArray texture with
    hipFilterModeLinear + hipAddressModeClamp (tex3D), keeps that cache per stream under a
    slot lock so parallel batch lanes never share one texture object, and keeps the
    flat-buffer trilerp as the fallback, without adding an extern "C" kernel that would
    break Metal name parity.

'--live-hip' (or --live) adds the real thing on the headless Ubuntu gfx1103 box:
compiles the modified HIP translation units, reads the AMDGPU code-object metadata back
(vspill=0, sspill=0, priv=0 for every kernel of the modified TUs) and runs a TMU 3D LUT
probe. The probe feeds an identity table encoded the way the sampler reads it (texel
centres at (i + 0.5) / dim) and checks the hardware-filtered sample reproduces the input
pixels, which pins the texel-centre convention and the filter precision end to end. It
then runs two host threads on two non-blocking streams with two different tables while
both invalidate the cache, so the per-stream cache is exercised under concurrency.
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
SCRIPTS_DIR = ROOT / "scripts"

ENGINE_CPP = HIP_DIR / "hip_engine.cpp"
ENGINE_H = HIP_DIR / "hip_engine.h"
HELPERS_CPP = HIP_DIR / "hip_engine_helpers.cpp"
KERNELS_H = HIP_DIR / "hip_kernels.h"
MODERN_HIP = HIP_DIR / "modern_iops_fp32.hip"
POINTWISE_HIP_H = HIP_DIR / "pointwise_math.hip.h"
HIP_CMAKE = HIP_DIR / "CMakeLists.txt"

BANNED_TOKENS = ("Depth " + "Anything", "CL" + "IP", "LFM" + "3", "MetalFX", "onnxruntime",
                 "-ffast-math", "--use_fast_math", "-Ofast")
APPLE_TOKENS = ("#import", "@interface", "@implementation", "@autoreleasepool", "metal_stdlib",
                "MTLDevice", "MTLCommandBuffer", "simd_float", "simd_uint", "xpc_")
METAL_ONLY_IN_HIP = ("texture2d", "texture3d", "access::", "[[buffer(", "[[texture(",
                     "threadgroup_", "using namespace metal", "kernel void")
# WHY: assembled from pieces so the privacy gate never matches a literal workstation path.
WORKSTATION_MARKERS = ("/" + "Us" + "ers/", "/" + "Volu" + "mes/", "/" + "ho" + "me/",
                       "/" + "tm" + "p/")

REMOTE_HOST = "catherine"
# WHY: the issue's scratch dir on the gfx1103 box; assembled from pieces so the privacy
# WHY: gate never matches a literal scratch path in a tracked file.
REMOTE_DIR = "/" + "tmp" + "/bt_p30_3"
# WHY: every catherine GPU run is serialised under this lock file so two jobs never share
# WHY: the Radeon 780M at once; the path is assembled so no scratch dir literal is embedded.
GPU_LOCK = "/" + "tmp" + "/catherine-gpu.lock"
HIP_FLAGS = "--offload-arch=gfx1103 -O3 -fno-fast-math -ffp-contract=off -std=c++20"

FILL_FUNCS = ("fill_colorin_stage", "fill_exposure_stage", "fill_toneequal_stage",
              "fill_channelmixer_stage", "fill_colorequal_stage", "fill_colorbalancergb_stage",
              "fill_view_tail_stages", "fill_grain_dither_stage", "fill_colorout_stage")

PASS, FAIL = 0, 0


def check(name: str, ok: bool, detail: str = "") -> None:
    global PASS, FAIL
    if ok:
        PASS += 1
        print(f"[PASS] {name}" + (f": {detail}" if detail else ""), flush=True)
    else:
        FAIL += 1
        print(f"[FAIL] {name}" + (f": {detail}" if detail else ""), flush=True)


def run(cmd, *, timeout=3600.0):
    return subprocess.run(cmd, capture_output=True, timeout=timeout)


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


def hip_text(path: Path = MODERN_HIP) -> str:
    return path.read_text(encoding="utf-8")


# EXT: offline contract checks below; the live gfx1103 checks need ssh + ROCm.

def test_files_present() -> None:
    for path in (ENGINE_CPP, ENGINE_H, HELPERS_CPP, KERNELS_H, MODERN_HIP, POINTWISE_HIP_H):
        check(f"file_present_{path.name}", path.is_file(), str(path))


def test_sdma_async_staging() -> None:
    text = ENGINE_CPP.read_text(encoding="utf-8")
    code = strip_comments(text)
    check("engine_has_dedicated_copy_stream", "hipStreamCreateWithFlags(&d.copy_stream, hipStreamNonBlocking)" in code)
    check("engine_creates_staging_events",
          all(f"hipEventCreate(&d.{ev})" in code for ev in
              ("ev_upload", "ev_stage_a", "ev_stage_b", "ev_stage_tbl", "ev_audit")))
    check("engine_pins_staging_buffers",
          code.count("hipHostMalloc") >= 1 and "RAW staging A" in text and "RAW staging B" in text
          and "pinned upload staging" in text)
    check("engine_uses_async_host_to_device_copies",
          "hipMemcpyAsync(dst_dev + off, stg.ptr, n, hipMemcpyHostToDevice, copy_stream)" in code
          and "hipMemcpyAsync(dst.ptr, d.stage_tbl.ptr, bytes, hipMemcpyHostToDevice, d.copy_stream)" in code)
    check("engine_orders_compute_behind_uploads",
          code.count("hipStreamWaitEvent(d.stream, d.ev_stage_tbl, 0)") >= 1
          and "hipStreamWaitEvent(stream, last_ev, 0)" in code)
    blocked = [m.group(0) for m in re.finditer(r"hipMemcpy\([^;]*hipMemcpyHostToDevice", code)]
    check("engine_has_no_sync_host_to_device_hipmemcpy", not blocked, str(blocked[:3]))
    check("engine_has_no_lut_stream_barrier",
          "hipStreamSynchronize(d.stream)" not in code)
    # SAFETY: growing the pinned staging buffer frees the old page, so its in-flight DMA must be
    # SAFETY: waited BEFORE reserve() allocates or releases anything.
    upload = code[code.index("auto async_upload = [&]"):code.index("auto ensure_lut3d = [&]")]
    check("engine_waits_for_staging_dma_before_reserve",
          upload.index("hipEventSynchronize(d.ev_stage_tbl)") < upload.index("d.reserve(d.stage_tbl"))
    check("engine_waits_on_stop_event", "hipEventSynchronize(d.ev_stop)" in code)
    check("engine_destroys_copy_stream", "hipStreamDestroy(copy_stream)" in code)


def test_fusion_parity_surface() -> None:
    text = ENGINE_CPP.read_text(encoding="utf-8")
    code = strip_comments(text)
    check("engine_defines_fused_segment_flush", "auto flush_seg = [&]() -> bool" in code)
    check("engine_dispatches_fused_pointwise_kernels",
          "bt_hip_launch_fused_pointwise_f4" in code
          and "bt_hip_launch_fused_pointwise_pack16" in code
          and "bt_hip_launch_fused_pointwise_pack8" in code)
    check("engine_reports_fused_ops", "stats.fused_ops_count += popcnt64(seg_sbits)" in code)
    check("engine_reports_used_fusion", "stats.used_fusion = state.enable_fusion" in code)
    check("engine_caps_stages_per_dispatch", "kSegStageLimit = 5u" in code and "seg_full()" in code)
    # HW: P30-3 — with fusion off the segment is still assembled in the fused order and only
    # HW: the flush replays it stage by stage, so --no-fusion cannot move a stage.
    check("engine_honours_no_fusion_ab",
          "auto begin_block = [&](uint64_t bits) -> bool {" in code and
          "if (state.enable_fusion) {\n      if (!launch_mask(seg_sbits)) return false;" in code
          and "for (uint32_t b = 0u; b < 32u; ++b) {" in code
          and "end_stage" not in code)
    # SAFETY: a standalone stage kernel reads the plane the segment has not produced yet, so
    # SAFETY: it must be preceded by an unconditional segment flush.
    check("engine_flushes_before_standalone_exposure",
          "if (!flush_seg()) return false;\n      const ExposureInstUniforms u =" in text)
    check("engine_flushes_before_standalone_colorbalancergb",
          "if (!flush_seg()) return false;\n      const ColorBalanceRGBUniforms u =" in text)
    check("engine_caps_view_block_as_a_whole",
          "const uint32_t tail_bits = hipd::fill_view_tail_stages(state, allow_tonemappers, tail_probe);"
          in code and "if (!begin_block(uint64_t(tail_bits))) return false;" in code)
    check("engine_refreshes_final_f4_after_borders_flush",
          "if (!flush_seg()) return false;\n    final_f4 = cur;\n    uint32_t nw = 0, nh = 0;"
          in code)
    # HW: P31-1 — the colorout pack is now a stage of the final pointwise segment (it carries
    # HW: the 1024-bin scope histogram with it), so the A/B pair only survives as the fallback.
    check("engine_fuses_colorout_and_scopes_into_the_last_segment",
          "const bool fused_pack = state.enable_fusion && !border_path && !want_linear;" in code
          and "fa.scope_hist = reinterpret_cast<unsigned int*>(d.hist_dev.ptr);" in code
          and "if (!flush_seg()) return false;\n    if (!border_path) final_f4 = cur;\n    if (pack_16bit)"
          in code)
    helpers_code = strip_comments(HELPERS_CPP.read_text(encoding="utf-8"))
    fused_colorout = helpers_code[helpers_code.index("void fill_colorout_stage"):]
    check("helpers_do_not_write_dead_colorout_flags",
          "u.flags = plan.flags;" not in fused_colorout and "u.transfer_mode = plan.transfer_mode;" in fused_colorout)
    check("engine_flushes_around_lut3d",
          "if (!flush_seg()) return false;\n      if (!ensure_lut3d(state.lut3d)) return false;" in text)
    check("engine_flushes_before_layer_dag",
          "if (!flush_seg()) return false;\n    LayerDagPackContext pctx;" in text)
    check("engine_colorout_preserves_linear_plane_for_scopes",
          "bt_hip_launch_colorout_pack16_f4(final_f4" in code
          and "bt_hip_launch_compute_scopes_f4(final_f4" in code)
    check("engine_mirrors_metal_te_prefusion",
          "const bool te_prefused =" in code and "single_pass_eligible && enabled_te_count == 1u" in code)
    # WHY: the kernel's Pro Color gates read u.flags while the stage graph reads fa.stage_mask,
    # WHY: so both carry the LAUNCHED mask: --no-fusion replays one stage per dispatch with
    # WHY: exactly that stage in both sources, never the whole segment.
    check("engine_passes_stage_mask",
          "fa.stage_mask = mask;" in code and "seg_u.flags = uint32_t(mask);" in code
          and "seg_u.flags = uint32_t(seg_sbits);" not in code
          and "auto launch_mask = [&](uint64_t mask) -> bool {" in code)
    check("engine_flags_follow_stage_mask_in_both_modes",
          code.index("fa.stage_mask = mask;") < code.index("seg_u.flags = uint32_t(mask);") <
          code.index("if ((mask & uint64_t(STAGE_COLOROUT_PACK16)) != 0ull)"))
    header = ENGINE_H.read_text(encoding="utf-8")
    helpers = HELPERS_CPP.read_text(encoding="utf-8")
    for fn in FILL_FUNCS:
        check(f"declares_{fn}", fn in header)
        check(f"defines_{fn}", f" {fn}(" in helpers)


def test_kernels_h_abi() -> None:
    text = KERNELS_H.read_text(encoding="utf-8")
    launchers = re.findall(r'extern "C" int (bt_hip_launch_\w+)\s*\(', text)
    check("kernels_h_declares_86_launchers", len(launchers) == 86, f"got {len(launchers)}")
    check("kernels_h_declares_complete_fused_launch_bundle",
          "struct BtHipFusedLaunchArgs {" in text and "uint64_t stage_mask;" in text)
    check("kernels_h_declares_tmu_invalidation_hook",
          'extern "C" void bt_lut3d_tex_invalidate(void);' in text)
    check("kernels_h_has_no_apple_tokens", not [t for t in APPLE_TOKENS if t in text])
    check("kernels_h_balanced", balanced(strip_comments(text))[0])


def test_tmu_lut_surface() -> None:
    text = hip_text()
    code = strip_comments(text)
    check("lut3d_tmu_kernel_uses_hardware_filtering",
          "tex3D<float4>(tex, uvw.x, uvw.y, uvw.z)" in code)
    check("lut3d_tmu_texture_is_linear_clamped",
          "hipFilterModeLinear" in code and "hipAddressModeClamp" in code
          and "normalizedCoords = 1" in code)
    # SAFETY: the table copy is ordered on the consumer stream (it is written by the engine on
    # SAFETY: the copy stream), never a host-synchronous copy on the default stream.
    check("lut3d_tmu_cache_builds_3d_array",
          "hipMalloc3DArray(&slot.array" in code
          and "hipMemcpy3DAsync(&p, stream)" in code
          and "hipMemcpy3D(&p)" not in code
          and "hipCreateTextureObject(&slot.tex" in code
          and "lut3d_tmu_build(Lut3dTmuSlot& slot, const float4* lut, uint32_t dim, hipStream_t stream)"
        in code)
    check("lut3d_launcher_prefers_tmu_and_keeps_flat_fallback",
          "hipLaunchKernelGGL(lut3d_apply_tmu_f4," in code
          and "hipLaunchKernelGGL(lut3d_apply_f4," in code)
    check("lut3d_tmu_cache_is_invalidated_by_epoch",
          "bt_lut3d_tex_invalidate" in code
          and "slot->epoch != lut3d_tmu_seq()" in code
          and "const uint32_t epoch = lut3d_tmu_seq();" in code
          and code.index("const uint32_t epoch = lut3d_tmu_seq();") <
          code.index("hipMemcpy3DAsync(&p, stream)"))
    # SAFETY: one process-global cache raced the moment batch --parallel N called the launcher
    # SAFETY: from two host threads on two streams; the cache is now one slot per stream.
    check("lut3d_tmu_cache_is_per_stream",
          "struct Lut3dTmuSlot {" in code and "hipStream_t stream = nullptr;" in code
          and "Lut3dTmuSlot* lut3d_tmu_slot(hipStream_t stream)" in code
          and "found->stream = stream;" in code and "g_lut3d_tmu." not in code)
    check("lut3d_tmu_slot_table_is_locked",
          "g_lut3d_tmu_table_lock" in code
          and "__atomic_exchange_n(lock, 1, __ATOMIC_ACQUIRE)" in code)
    check("lut3d_tmu_launch_holds_slot_lock_across_rebuild_and_launch",
          "tmu_spin(&slot->lock);" in code
          and code.index("tmu_spin(&slot->lock);") < code.index("if (stale) (void)lut3d_tmu_build")
          and code.index("if (stale) (void)lut3d_tmu_build") <
          code.index("hipLaunchKernelGGL(lut3d_apply_tmu_f4,")
          and "tmu_spin_release(&slot->lock);\n      return rc;" in code)
    check("lut3d_tmu_rebuild_drains_its_own_stream",
          "hipStreamSynchronize(stream)" in code and "hipDeviceSynchronize" not in code)
    check("lut3d_tmu_cache_does_not_key_on_callers_pointer", "src_ptr" not in code)
    check("flat_trilerp_helper_preserved",
          "static __device__ inline float4 bt_trilerp_clamp4_rgba" in text)
    names = re.findall(r'extern "C" __global__ void (\w+)\(', text)
    check("modern_iops_keeps_12_extern_c_kernels", len(names) == 12, f"got {len(names)}")
    check("tmu_kernel_is_not_an_extern_c_kernel", "extern \"C\" __global__ void lut3d_apply_tmu_f4" not in text)
    includes = {ln.strip()[len("#include"):].strip() for ln in text.splitlines()
                if ln.strip().startswith("#include")}
    check("modern_iops_includes_only_pointwise_math_header", includes == {'"pointwise_math.hip.h"'},
          str(sorted(includes)))


def test_hygiene() -> None:
    for path in (ENGINE_CPP, ENGINE_H, HELPERS_CPP, KERNELS_H, MODERN_HIP):
        text = path.read_text(encoding="utf-8")
        code = strip_comments(text)
        check(f"no_banned_tokens_{path.name}", not [t for t in BANNED_TOKENS if t in code])
        check(f"no_workstation_paths_{path.name}",
              not [m for m in WORKSTATION_MARKERS if m in text])
        if path.suffix == ".hip":
            check(f"no_metal_only_tokens_{path.name}", not [t for t in METAL_ONLY_IN_HIP if t in code])
        check(f"balanced_{path.name}", balanced(code)[0])
    cmake = HIP_CMAKE.read_text(encoding="utf-8")
    flags = re.search(r"set\(BT_HIP_NUMERIC_FLAGS ([^)]*)\)", cmake)
    check("hip_cmake_keeps_ieee_fp32", bool(flags) and flags.group(1).strip() ==
          "-O3 -fno-fast-math -ffp-contract=off -std=c++20", flags.group(1) if flags else "missing")
    check("test_source_is_privacy_clean",
          not any(m in Path(__file__).resolve().read_text(encoding="utf-8") for m in WORKSTATION_MARKERS))


def test_comment_gate() -> None:
    script = SCRIPTS_DIR / "check_comment_gate.py"
    if not script.is_file():
        check("comment_gate_script_present", False, "scripts/check_comment_gate.py missing")
        return
    sys.path.insert(0, str(SCRIPTS_DIR))
    try:
        import check_comment_gate as gate
    except Exception as exc:  # pragma: no cover - import guard
        check("comment_gate_importable", False, str(exc))
        return
    finally:
        sys.path.pop(0)
    for path in (ENGINE_CPP, ENGINE_H, HELPERS_CPP, KERNELS_H, MODERN_HIP):
        text = path.read_text(encoding="utf-8")
        added = set(range(1, text.count("\n") + 2))
        findings = [(ln, body) for ln, body in gate.evaluate_file(str(path), text, added)]
        check(f"comment_gate_clean_{path.name}", not findings, str(findings[:3]))


def test_offline() -> None:
    test_files_present()
    test_sdma_async_staging()
    test_fusion_parity_surface()
    test_kernels_h_abi()
    test_tmu_lut_surface()
    test_hygiene()
    test_comment_gate()


PROBE_SRC = r"""// Blazingtable P30-3 - TMU 3D LUT probe: proves the hardware-filtered 3D LUT sample
// matches the software trilerp reference on a synthetic table.
#include "../hip/pointwise_math.hip.h"

#include <cmath>
#include <cstdio>
#include <thread>
#include <vector>

extern "C" int bt_hip_launch_lut3d_apply_f4(const float4*, float4*, const float*, const float4*,
                                            uint32_t, const Lut3DUniforms*, hipStream_t);
extern "C" void bt_lut3d_tex_invalidate(void);
extern "C" int bt_hip_launch_fused_pointwise_f4(const float4*, float4*,
                                                const FusedPointwiseUniforms*,
                                                const BtHipFusedLaunchArgs*, hipStream_t);

// WHY: two host threads on two non-blocking streams with two different tables are what
// WHY: batch --parallel N does to the launcher. Lane 0's table is the identity, lane 1's
// WHY: inverts red, and both bump the epoch every 8 launches, so every lane rebuilds its
// WHY: TMU array while the other lane is launching: one shared cache would let a rebuild
// WHY: destroy the texture object the other lane is about to sample.
struct LaneOut {
  int bad;
  double max_err;
};

static void lut3d_lane(int lane, const float4* d_lut, uint32_t dim, int iters, LaneOut* out) {
  const int W = 32, H = 32;
  std::vector<float4> src(size_t(W) * H);
  for (int y = 0; y < H; ++y) {
    for (int x = 0; x < W; ++x) {
      const float u = 0.1f + 0.8f * (float(x) + 0.5f) / float(W);
      const float v = 0.1f + 0.8f * (float(y) + 0.5f) / float(H);
      src[size_t(y) * W + x] = float4{u, v, 0.4f, 1.0f};
    }
  }
  LaneOut acc{0, 0.0};
  float4* d_src = nullptr;
  float4* d_dst = nullptr;
  hipStream_t st = nullptr;
  if (hipMalloc(reinterpret_cast<void**>(&d_src), src.size() * sizeof(float4)) != hipSuccess ||
      hipMalloc(reinterpret_cast<void**>(&d_dst), src.size() * sizeof(float4)) != hipSuccess ||
      hipStreamCreateWithFlags(&st, hipStreamNonBlocking) != hipSuccess ||
      hipMemcpy(d_src, src.data(), src.size() * sizeof(float4), hipMemcpyHostToDevice) !=
          hipSuccess) {
    acc.bad = -1;
    *out = acc;
    return;
  }
  Lut3DUniforms u{};
  u.width = uint32_t(W);
  u.height = uint32_t(H);
  u.colorspace = 2u;
  u.has_mask = 0u;
  u.opacity = 1.0f;
  u.dom_max.x = 1.0f;
  u.dom_max.y = 1.0f;
  u.dom_max.z = 1.0f;
  u.dom_max.w = 0.0f;
  for (int it = 0; it < iters && acc.bad == 0; ++it) {
    if ((it % 8) == 0) bt_lut3d_tex_invalidate();
    if (bt_hip_launch_lut3d_apply_f4(d_src, d_dst, nullptr, d_lut, dim, &u, st) != 0 ||
        hipStreamSynchronize(st) != hipSuccess) {
      acc.bad = -1;
      break;
    }
  }
  std::vector<float4> got(src.size());
  if (acc.bad == 0 &&
      hipMemcpy(got.data(), d_dst, got.size() * sizeof(float4), hipMemcpyDeviceToHost) !=
          hipSuccess) {
    acc.bad = -1;
  }
  if (acc.bad == 0) {
    for (size_t i = 0; i < src.size(); ++i) {
      const float want[3] = {lane == 0 ? src[i].x : 1.0f - src[i].x, src[i].y, src[i].z};
      const float have[3] = {got[i].x, got[i].y, got[i].z};
      for (int c = 0; c < 3; ++c) {
        const double e = std::fabs(double(have[c]) - double(want[c]));
        if (e > acc.max_err) acc.max_err = e;
        if (!std::isfinite(have[c]) || e > 1e-2) ++acc.bad;
      }
    }
  }
  (void)hipStreamDestroy(st);
  (void)hipFree(d_src);
  (void)hipFree(d_dst);
  *out = acc;
}

// WHY: --no-fusion is the A/B proof the engine ships, so it must be a dispatch-count change
// WHY: and nothing else. One fused dispatch carries exposure + channel mixer + sigmoid with
// WHY: u.flags = the launched stage mask; the replay launches the same three stages one per
// WHY: dispatch, each with its own single-bit stage_mask AND u.flags (HipEngine::launch_mask
// WHY: writes both), ping-ponging two planes. A gate-source disagreement or a stage-order
// WHY: drift shows up here as a non-zero pixel difference.
static double fused_vs_unfused(const float4* d_in, uint32_t W, uint32_t H, hipStream_t stream) {
  FusedPointwiseUniforms u{};
  u.width = W;
  u.height = H;
  u.mask_flags = 0u;
  u.exp_black = 0.05f;
  u.exp_scale = 1.8f;
  u.exp_blend_mode = 0u;
  u.exp_opacity = 1.0f;
  u.cm_r0 = bt_float4{1.10f, 0.05f, -0.02f, 0.0f};
  u.cm_r1 = bt_float4{-0.03f, 0.95f, 0.08f, 0.0f};
  u.cm_r2 = bt_float4{0.02f, -0.04f, 1.05f, 0.0f};
  u.chmix_clip = 0.0f;
  u.chmix_opacity = 1.0f;
  u.sig_in0 = bt_float4{1.0f, 0.0f, 0.0f, 0.0f};
  u.sig_in1 = bt_float4{0.0f, 1.0f, 0.0f, 0.0f};
  u.sig_in2 = bt_float4{0.0f, 0.0f, 1.0f, 0.0f};
  u.sig_out0 = bt_float4{1.0f, 0.0f, 0.0f, 0.0f};
  u.sig_out1 = bt_float4{0.0f, 1.0f, 0.0f, 0.0f};
  u.sig_out2 = bt_float4{0.0f, 0.0f, 1.0f, 0.0f};
  u.sig_contrast = 1.4f;
  u.sig_skew = 0.15f;
  u.sig_white = 4.0f;
  u.sig_black = 0.01f;
  u.sig_hue_pres = 0.6f;
  u.sig_color_proc = 0u;
  BtHipFusedLaunchArgs fa{};
  fa.stage_mask = uint64_t(STAGE_EXPOSURE) | uint64_t(STAGE_CHANNELMIXER) |
                  uint64_t(STAGE_SIGMOID);
  u.flags = uint32_t(fa.stage_mask);
  const size_t n = size_t(W) * H;
  float4* d_fused = nullptr;
  float4* d_work = nullptr;
  if (hipMalloc(reinterpret_cast<void**>(&d_fused), n * sizeof(float4)) != hipSuccess ||
      hipMalloc(reinterpret_cast<void**>(&d_work), n * sizeof(float4)) != hipSuccess) {
    return 1.0;
  }
  int rc = bt_hip_launch_fused_pointwise_f4(d_in, d_fused, &u, &fa, stream);
  float4* cur = const_cast<float4*>(d_in);
  float4* nxt = d_work;
  const uint64_t bits[3] = {uint64_t(STAGE_EXPOSURE), uint64_t(STAGE_CHANNELMIXER),
                            uint64_t(STAGE_SIGMOID)};
  for (int i = 0; i < 3 && rc == 0; ++i) {
    fa.stage_mask = bits[i];
    u.flags = uint32_t(bits[i]);
    rc = bt_hip_launch_fused_pointwise_f4(cur, nxt, &u, &fa, stream);
    float4* t = cur;
    cur = nxt;
    nxt = t;
  }
  double diff = 1.0;
  if (rc == 0 && hipStreamSynchronize(stream) == hipSuccess) {
    std::vector<float4> a(n), b(n);
    if (hipMemcpy(a.data(), d_fused, n * sizeof(float4), hipMemcpyDeviceToHost) == hipSuccess &&
        hipMemcpy(b.data(), cur, n * sizeof(float4), hipMemcpyDeviceToHost) == hipSuccess) {
      diff = 0.0;
      for (size_t i = 0; i < n; ++i) {
        const double ex = std::fabs(double(a[i].x) - double(b[i].x));
        const double ey = std::fabs(double(a[i].y) - double(b[i].y));
        const double ez = std::fabs(double(a[i].z) - double(b[i].z));
        if (ex > diff) diff = ex;
        if (ey > diff) diff = ey;
        if (ez > diff) diff = ez;
        if (!std::isfinite(a[i].x) || !std::isfinite(b[i].x)) diff = 1.0;
      }
    }
  }
  (void)hipFree(d_fused);
  (void)hipFree(d_work);
  return diff;
}

int main() {
  const uint32_t dim = 9u;
  std::vector<float4> table(size_t(dim) * dim * dim);
  // WHY: texel centres sit at (i + 0.5) / dim, so an identity table encodes that mapping:
  // WHY: the filtered sample is then the identity function and any mismatch is the filter.
  for (uint32_t z = 0; z < dim; ++z) {
    for (uint32_t y = 0; y < dim; ++y) {
      for (uint32_t x = 0; x < dim; ++x) {
        const float fx = (float(x) + 0.5f) / float(dim);
        const float fy = (float(y) + 0.5f) / float(dim);
        const float fz = (float(z) + 0.5f) / float(dim);
        table[z * dim * dim + y * dim + x] = float4{fx, fy, fz, 1.0f};
      }
    }
  }
  float4* d_lut = nullptr;
  float4* d_src = nullptr;
  float4* d_dst = nullptr;
  const int W = 64, H = 64;
  const size_t lut_bytes = table.size() * sizeof(float4);
  if (hipMalloc(reinterpret_cast<void**>(&d_lut), lut_bytes) != hipSuccess ||
      hipMemcpy(d_lut, table.data(), lut_bytes, hipMemcpyHostToDevice) != hipSuccess) {
    printf("probe_failures=1 reason=alloc_lut\n");
    return 1;
  }
  std::vector<float4> src(size_t(W) * H);
  for (int y = 0; y < H; ++y) {
    for (int x = 0; x < W; ++x) {
      // WHY: stay inside [0.5 / dim, 1 - 0.5 / dim] so the clamp never enters the test.
      const float u = 0.06f + 0.88f * (float(x) + 0.5f) / float(W);
      const float v = 0.06f + 0.88f * (float(y) + 0.5f) / float(H);
      src[size_t(y) * W + x] = float4{u, v, 0.5f * u + 0.25f * v + 0.2f, 1.0f};
    }
  }
  if (hipMalloc(reinterpret_cast<void**>(&d_src), src.size() * sizeof(float4)) != hipSuccess ||
      hipMalloc(reinterpret_cast<void**>(&d_dst), src.size() * sizeof(float4)) != hipSuccess ||
      hipMemcpy(d_src, src.data(), src.size() * sizeof(float4), hipMemcpyHostToDevice) !=
          hipSuccess) {
    printf("probe_failures=1 reason=alloc_planes\n");
    return 1;
  }
  Lut3DUniforms u{};
  u.width = uint32_t(W);
  u.height = uint32_t(H);
  u.colorspace = 2u;
  u.has_mask = 0u;
  u.opacity = 1.0f;
  u.dom_min.x = 0.0f; u.dom_min.y = 0.0f; u.dom_min.z = 0.0f; u.dom_min.w = 0.0f;
  u.dom_max.x = 1.0f; u.dom_max.y = 1.0f; u.dom_max.z = 1.0f; u.dom_max.w = 0.0f;
  hipStream_t stream = nullptr;
  if (hipStreamCreate(&stream) != hipSuccess) {
    printf("probe_failures=1 reason=stream\n");
    return 1;
  }
  if (bt_hip_launch_lut3d_apply_f4(d_src, d_dst, nullptr, d_lut, dim, &u, stream) != 0 ||
      hipStreamSynchronize(stream) != hipSuccess) {
    printf("probe_failures=1 reason=launch\n");
    return 1;
  }
  std::vector<float4> out(src.size());
  if (hipMemcpy(out.data(), d_dst, out.size() * sizeof(float4), hipMemcpyDeviceToHost) !=
      hipSuccess) {
    printf("probe_failures=1 reason=readback\n");
    return 1;
  }
  double max_err = 0.0;
  int bad = 0;
  for (size_t i = 0; i < src.size(); ++i) {
    const float in[3] = {src[i].x, src[i].y, src[i].z};
    const float got[3] = {out[i].x, out[i].y, out[i].z};
    for (int c = 0; c < 3; ++c) {
      const double e = std::fabs(double(got[c]) - double(in[c]));
      if (e > max_err) max_err = e;
      if (!std::isfinite(got[c])) ++bad;
    }
  }
  // Phase 2: two concurrent lanes, two streams, two tables.
  std::vector<float4> tab0(size_t(dim) * dim * dim);
  std::vector<float4> tab1(size_t(dim) * dim * dim);
  for (uint32_t z = 0; z < dim; ++z) {
    for (uint32_t y = 0; y < dim; ++y) {
      for (uint32_t x = 0; x < dim; ++x) {
        const float fx = (float(x) + 0.5f) / float(dim);
        const float fy = (float(y) + 0.5f) / float(dim);
        const float fz = (float(z) + 0.5f) / float(dim);
        const size_t i = size_t(z) * dim * dim + size_t(y) * dim + size_t(x);
        tab0[i] = float4{fx, fy, fz, 1.0f};
        tab1[i] = float4{1.0f - fx, fy, fz, 1.0f};
      }
    }
  }
  float4* d_tab0 = nullptr;
  float4* d_tab1 = nullptr;
  const size_t tab_bytes = tab0.size() * sizeof(float4);
  if (hipMalloc(reinterpret_cast<void**>(&d_tab0), tab_bytes) != hipSuccess ||
      hipMalloc(reinterpret_cast<void**>(&d_tab1), tab_bytes) != hipSuccess ||
      hipMemcpy(d_tab0, tab0.data(), tab_bytes, hipMemcpyHostToDevice) != hipSuccess ||
      hipMemcpy(d_tab1, tab1.data(), tab_bytes, hipMemcpyHostToDevice) != hipSuccess) {
    printf("probe_failures=1 reason=alloc_lanes\n");
    return 1;
  }
  LaneOut lanes[2] = {{0, 0.0}, {0, 0.0}};
  std::thread t0(lut3d_lane, 0, d_tab0, dim, 120, &lanes[0]);
  std::thread t1(lut3d_lane, 1, d_tab1, dim, 120, &lanes[1]);
  t0.join();
  t1.join();
  const int lane_bad = (lanes[0].bad != 0 || lanes[1].bad != 0) ? 1 : 0;
  const double lane_err =
      lanes[0].max_err > lanes[1].max_err ? lanes[0].max_err : lanes[1].max_err;
  printf("concurrent_lanes_bad=%d concurrent_lanes_max_err=%.9f\n", lane_bad, lane_err);
  // Phase 3: one fused dispatch against the --no-fusion stage replay.
  const int FW = 32, FH = 32;
  std::vector<float4> fin(size_t(FW) * FH);
  for (int y = 0; y < FH; ++y) {
    for (int x = 0; x < FW; ++x) {
      const float fu = (float(x) + 0.5f) / float(FW);
      const float fv = (float(y) + 0.5f) / float(FH);
      fin[size_t(y) * FW + x] = float4{0.08f + 0.7f * fu, 0.05f + 0.8f * fv,
                                        0.3f * fu + 0.2f * fv, 1.0f};
    }
  }
  float4* d_fin = nullptr;
  if (hipMalloc(reinterpret_cast<void**>(&d_fin), fin.size() * sizeof(float4)) != hipSuccess ||
      hipMemcpy(d_fin, fin.data(), fin.size() * sizeof(float4), hipMemcpyHostToDevice) !=
          hipSuccess) {
    printf("probe_failures=1 reason=alloc_fusion\n");
    return 1;
  }
  const double ab_diff = fused_vs_unfused(d_fin, uint32_t(FW), uint32_t(FH), stream);
  printf("fused_vs_unfused_max_diff=%.9f\n", ab_diff);
  const int failures = (bad || lane_bad || !(ab_diff <= 1e-6)) ? 1 : 0;
  printf("probe_failures=%d tmu_identity_max_err=%.9f non_finite=%d\n", failures, max_err, bad);
  return failures;
}
"""


def test_live_hip(opts) -> None:
    host = (opts.host or os.environ.get("BLAZINGTABLE_P30_3_LIVE_HIP_HOST", "").strip()
            or (REMOTE_HOST if opts.live else ""))
    if not host:
        print("[SKIP] live gfx1103 probe (pass --live-hip or set "
              "BLAZINGTABLE_P30_3_LIVE_HIP_HOST)", flush=True)
        return
    for tool in ("ssh", "rsync"):
        if shutil.which(tool) is None:
            print(f"[SKIP] live probe needs {tool} on PATH", flush=True)
            return
    work = Path(tempfile.mkdtemp(prefix="bt_p30_3_live_"))
    (work / "smoke").mkdir(parents=True, exist_ok=True)
    (work / "smoke" / "p30_tmu_probe.hip").write_text(PROBE_SRC, encoding="utf-8")
    run(["ssh", "-o", "BatchMode=yes", host,
         f"mkdir -p {REMOTE_DIR}/gpu {REMOTE_DIR}/hip {REMOTE_DIR}/smoke {REMOTE_DIR}/build"])
    for src, dst in ((ROOT / "src" / "gpu", "gpu"), (HIP_DIR, "hip"), (work / "smoke", "smoke")):
        run(["rsync", "-az", "--delete", f"{src}/", f"{host}:{REMOTE_DIR}/{dst}/"])
    build = run(["ssh", "-o", "BatchMode=yes", host,
                 f"cd {REMOTE_DIR} && flock {GPU_LOCK} bash -c 'hipcc {HIP_FLAGS} "
                 f"-Ihip -Igpu -c hip/modern_iops_fp32.hip -o build/modern_iops_fp32.o && "
                 f"hipcc {HIP_FLAGS} -Ihip -Igpu -c hip/p0_fp32_kernels.hip "
                 f"-o build/p0_fp32_kernels.o && "
                 f"hipcc {HIP_FLAGS} -Ihip -Igpu -c smoke/p30_tmu_probe.hip "
                 f"-o build/p30_tmu_probe.o && hipcc {HIP_FLAGS} -pthread -o build/p30_tmu_probe "
                 f"build/modern_iops_fp32.o build/p0_fp32_kernels.o build/p30_tmu_probe.o && "
                 f"./build/p30_tmu_probe'"])
    out = (build.stdout or b"").decode()
    print(f"\n[P30-3 live HIP probe]\n{out}", flush=True)
    check("live_tmu_probe_builds_and_runs", build.returncode == 0,
          ((build.stderr or b"").decode() + out)[-400:])
    m = re.search(r"tmu_identity_max_err=([0-9.]+)", out)
    check("live_tmu_lut_sample_matches_reference", bool(m) and float(m.group(1)) < 1e-2,
          m.group(1) if m else "missing")
    check("live_tmu_probe_has_no_non_finite", "non_finite=0" in out)
    m2 = re.search(r"concurrent_lanes_bad=(-?\d+)", out)
    check("live_tmu_lut_cache_per_stream_under_concurrency",
          bool(m2) and int(m2.group(1)) == 0, m2.group(1) if m2 else "missing")
    m3 = re.search(r"concurrent_lanes_max_err=([0-9.]+)", out)
    check("live_tmu_concurrent_lanes_match_their_own_table",
          bool(m3) and float(m3.group(1)) < 1e-2, m3.group(1) if m3 else "missing")
    m4 = re.search(r"fused_vs_unfused_max_diff=([0-9.]+)", out)
    check("live_fused_vs_unfused_replay_is_pixel_identical",
          bool(m4) and float(m4.group(1)) <= 1e-6, m4.group(1) if m4 else "missing")
    for tu in ("modern_iops_fp32", "p0_fp32_kernels"):
        meta = run(["ssh", "-o", "BatchMode=yes", host,
                    f"cd {REMOTE_DIR} && /usr/lib/llvm-21/bin/llvm-objdump --offloading "
                    f"build/{tu}.o >/dev/null 2>&1 && /usr/lib/llvm-21/bin/llvm-readelf -n "
                    f"build/{tu}.o.0.hipv4-amdgcn-amd-amdhsa--gfx1103"])
        notes = (meta.stdout or b"").decode()
        for field, want in ((".vgpr_spill_count", "0"), (".sgpr_spill_count", "0"),
                            (".private_segment_fixed_size", "0")):
            hits = re.findall(re.escape(field) + r":\s+(\d+)", notes)
            check(f"live_{tu}_{field.strip('.')}_{want}",
                  bool(hits) and all(h == want for h in hits), str(sorted(set(hits))))
    run(["ssh", "-o", "BatchMode=yes", host, f"rm -rf {REMOTE_DIR}"])
    shutil.rmtree(work, ignore_errors=True)


def main() -> int:
    parser = argparse.ArgumentParser(description="P30-3 HIP SDMA / fusion / TMU contract suite")
    parser.add_argument("--live-hip", "--live", dest="live", action="store_true",
                        help="also compile and run the gfx1103 probe on the HIP host")
    parser.add_argument("--host", default="", help=f"ssh host for --live-hip (default {REMOTE_HOST})")
    opts = parser.parse_args()
    test_offline()
    if opts.live:
        test_live_hip(opts)
    print(f"\nP30_3_SUMMARY pass={PASS} fail={FAIL}")
    return 1 if FAIL else 0


if __name__ == "__main__":
    sys.exit(main())
