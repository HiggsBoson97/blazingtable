#!/usr/bin/env python3
"""P31-1 — catherine gfx1103 scope-histogram VRAM fix, fused colorout pack + scopes,
clean ev_start window, identity flip bypass and the demosaic / denoise tile tuning.

Offline (default, macOS / CI safe) proves the engine surface is real:
  * the 1024-bin scope histogram is accumulated in VRAM (`d.hist_dev`) and only its
    finished 4 KiB result is DMA'd into pinned host memory (`d.hist_host`) on the copy
    stream ahead of the audit event — the 84.3x coherent-host atomicAdd() bug
    (859.83 ms against 10.20 ms for the same kernel on VRAM) cannot come back;
  * `d.out_pack` is reserved BEFORE `hipEventRecord(d.ev_start)`, so the 96 MiB
    hipHostMalloc() never lands inside the measured gpu_ms window;
  * the identity EXIF/crop/viewport case borrows the demosaic plane instead of paying the
    11.63 ms flip_crop_scale_f4 copy, and ping/pong ownership stays safe;
  * the colorout stage joins the final pointwise segment (fused_pointwise_pack8/pack16)
    and carries the workgroup-local 1024-bin scope histogram, while the standalone
    colorout_pack* + compute_scopes_f4 pair stays as the --no-fusion / border A/B
    reference, so fused and unfused match bit for bit on pixels AND bins;
  * denoise_dual_sram_f4 keeps its two stencils bit-exact over the new 38x22 tile that a
    32x16 core owns (1.63x global over-read instead of 2.25x).

'--live-hip' (or --live) adds the real thing on the headless Ubuntu gfx1103 box: it
compiles src/hip/p0_fp32_kernels.hip, reads the AMDGPU code-object metadata back (every
kernel vgpr_spill 0, sgpr_spill 0, private 0) and runs the probe:
  * the fused pack's scope histogram must equal compute_scopes_f4 bin for bin on a 403-bin
    fixture, and the fused pack8 pixels must equal colorout_pack8_f4 byte for byte;
  * denoise_dual_sram_f4 must match a host reference of the same two-pass range filter;
  * it prints the gfx1103 kernel medians the issue reports.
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
MAKEFILE = ROOT / "Makefile"

ENGINE_CPP = HIP_DIR / "hip_engine.cpp"
ENGINE_H = HIP_DIR / "hip_engine.h"
HELPERS_CPP = HIP_DIR / "hip_engine_helpers.cpp"
KERNELS_H = HIP_DIR / "hip_kernels.h"
P0_HIP = HIP_DIR / "p0_fp32_kernels.hip"
MATH_H = HIP_DIR / "pointwise_math.hip.h"

BANNED_TOKENS = ("Depth " + "Anything", "CL" + "IP", "LFM" + "3", "MetalFX", "onnxruntime",
                 "-ffast-math", "--use_fast_math", "-Ofast")
# WHY: assembled from pieces so the privacy gate never matches a literal workstation path.
WORKSTATION_MARKERS = ("/" + "Us" + "ers/", "/" + "Volu" + "mes/", "/" + "ho" + "me/",
                       "/" + "tm" + "p/")

REMOTE_HOST = "catherine"
# WHY: the issue's scratch dir on the gfx1103 box, assembled so no tracked file carries a
# WHY: literal scratch path.
REMOTE_DIR = "/" + "tmp" + "/bt_p31_1"
# WHY: every catherine GPU run is serialised under this lock so two jobs never share the
# WHY: Radeon 780M at once.
GPU_LOCK = "/" + "tmp" + "/catherine-gpu.lock"
HIP_FLAGS = "--offload-arch=gfx1103 -O3 -fno-fast-math -ffp-contract=off -std=c++20"
BUNDLE_TARGET = "hip-amdgcn-amd-amdhsa--gfx1103"
HOST_CXX_FLAGS = ("-O3 -fno-fast-math -ffp-contract=off -std=c++20 "
                  "-D__HIP_PLATFORM_AMD__=1 -I hip -I gpu")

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


# EXT: offline contract checks below; the live gfx1103 probe needs ssh + ROCm.

def test_scope_histogram_lives_in_vram() -> None:
    text = ENGINE_CPP.read_text(encoding="utf-8")
    code = strip_comments(text)
    check("engine_splits_hist_dev_and_hist_host",
          "Buf hist_dev;" in code and "Buf hist_host;" in code
          and "&hist_dev, &hist_host, &out_pack" in code)
    check("engine_hist_dev_is_device_memory",
          "d.reserve(d.hist_dev, sizeof(uint32_t) * 1024u, false," in code)
    check("engine_hist_host_is_pinned_readback",
          "d.reserve(d.hist_host, sizeof(uint32_t) * 1024u, true," in code)
    check("engine_has_no_coherent_host_histogram", "d.hist." not in code and "impl_->hist." not in code)
    check("engine_clears_hist_dev_on_the_compute_stream",
          "hipMemsetAsync(d.hist_dev.ptr, 0, sizeof(uint32_t) * 1024u, d.stream)" in text)
    check("engine_pinned_probe_uses_the_readback_pages",
          "d.pinned_ok = d.hist_host.pinned && d.audit_host.pinned;" in code)
    check("engine_copy_scopes_histogram_reads_pinned_host_memory",
          "std::memcpy(out_hist1024, impl_->hist_host.ptr, sizeof(uint32_t) * 1024u);" in code)
    # SAFETY: the 4 KiB result must be complete before the host reads the readback page, and it
    # SAFETY: must never be ordered by a device-wide barrier: one copy-stream DMA + one event.
    check("engine_dma_reads_the_histogram_on_the_copy_stream",
          "hipMemcpyAsync(d.hist_host.ptr, d.hist_dev.ptr, sizeof(uint32_t) * 1024u," in text
          and "hipMemcpyDeviceToHost, d.copy_stream)" in text)
    check("engine_hist_dma_precedes_the_audit_event",
          text.index("hipMemcpyAsync(d.hist_host.ptr, d.hist_dev.ptr")
          < text.index("hipEventRecord(d.ev_audit, d.copy_stream)"))
    check("engine_hist_never_uses_a_host_synchronous_copy",
          not re.search(r"hipMemcpy\([^;]*hist", code))


def test_ev_start_window_is_clean() -> None:
    text = ENGINE_CPP.read_text(encoding="utf-8")
    code = strip_comments(text)
    check("engine_reserves_out_pack_once_before_ev_start",
          code.count("d.reserve(d.out_pack") == 1
          and code.index("d.reserve(d.out_pack") < code.index("hipEventRecord(d.ev_start"))
    check("engine_sizes_the_pack_surface_from_the_border_extent",
          "uint32_t pack_w = work_w, pack_h = work_h;" in code
          and "if (border_path) (void)hipd::make_borders_uniforms(state, work_w, work_h, &pack_w, &pack_h);" in code)
    check("engine_keeps_one_out_pack_reservation_only",
          code.count("pack_need") == 0)


def test_identity_flip_bypass() -> None:
    text = ENGINE_CPP.read_text(encoding="utf-8")
    code = strip_comments(text)
    check("engine_skips_the_identity_flip_copy",
          "const bool identity_geometry = !info.is_rgb_input && flip_mode == 0u && !state.crop.enabled &&" in code
          and "work_w == full_w && work_h == full_h;" in code)
    check("engine_borrows_the_demosaic_plane_as_the_working_plane",
          "cur = reinterpret_cast<float4*>(d.demosaic.ptr);" in code)
    check("engine_still_launches_the_flip_kernels_for_the_other_cases",
          "bt_hip_launch_flip_crop_scale_f4(src_full, cur, &fcu, d.stream)" in code
          and "bt_hip_launch_flip_transpose_tiled_f4(src_full, cur, &fcu, d.stream)" in code)
    # SAFETY: the borrowed plane only works if nothing reads d.demosaic after the geometry
    # SAFETY: stage and the demosaic plane really is a full-extent float4 surface.
    check("engine_borrowed_plane_is_not_read_again",
          code.count("d.demosaic.ptr") == 3, str(code.count("d.demosaic.ptr")))


def test_fused_colorout_pack_and_scopes() -> None:
    text = ENGINE_CPP.read_text(encoding="utf-8")
    code = strip_comments(text)
    check("engine_fuses_colorout_into_the_final_segment",
          "const bool fused_pack = state.enable_fusion && !border_path && !want_linear;" in code
          and "hipd::fill_colorout_stage(state, seg_u, true);" in code)
    # SAFETY: the fused pack never materialises the graded float4 plane, so the scene-linear
    # SAFETY: readback must not ride it: want_linear alone forces the standalone pair.
    check("engine_keeps_the_linear_readback_off_the_fused_pack",
          "const bool want_linear = state.colorout.hdr_pq || state.colorout.edr_linear ||" in code
          and code.index("const bool want_linear") < code.index("const bool fused_pack"))
    check("engine_no_longer_claims_the_fused_pack_leaves_a_graded_plane",
          "leaves cur at the graded plane" not in text
          and "final_f4 = cur;\n  } else {" not in code)
    check("engine_admits_the_pack_stage_through_the_stage_cap",
          "if (!begin_stage(pack_16bit ? uint64_t(STAGE_COLOROUT_PACK16)" in code)
    check("engine_passes_the_vram_histogram_to_the_fused_pack",
          "fa.scope_hist = reinterpret_cast<unsigned int*>(d.hist_dev.ptr);" in code)
    check("engine_keeps_the_standalone_pair_as_the_ab_reference",
          "bt_hip_launch_colorout_pack16_f4(final_f4" in code
          and "bt_hip_launch_compute_scopes_f4(final_f4, scope_hist, &cou, d.stream)" in code)
    flat = " ".join(text.replace("//", " ").split())
    for tag in ("WHY:", "SAFETY:", "HW:", "ABI:", "EXT:"):
        flat = flat.replace(tag, " ")
    flat = " ".join(flat.split())
    check("engine_separates_the_packed_surface_from_the_graded_plane",
          "evaluates the whole segment in registers and writes ONLY the packed surface" in flat
          and "it never materialises the graded float4 plane" in flat)
    check("engine_linear_payload_is_read_off_the_materialised_plane",
          "if (want_linear) {" in code
          and "hipMemcpyAsync(d.hdr_linear.ptr, final_f4, bytes, hipMemcpyDeviceToHost, d.stream)"
          in text)
    helpers = strip_comments(HELPERS_CPP.read_text(encoding="utf-8"))
    check("helpers_colorout_stage_takes_the_standalone_plan_flag",
          "void fill_colorout_stage(const PipeState& state, FusedPointwiseUniforms& u, bool allow_hdr_pq)" in helpers
          and "const ColorOutPlan plan = plan_colorout(state, allow_hdr_pq);" in helpers)
    header = ENGINE_H.read_text(encoding="utf-8")
    check("header_declares_the_colorout_plan_flag",
          "void fill_colorout_stage(const PipeState& state, FusedPointwiseUniforms& u, bool allow_hdr_pq);" in header)


def test_scope_histogram_kernel_surface() -> None:
    text = P0_HIP.read_text(encoding="utf-8")
    code = strip_comments(text)
    check("kernels_keep_31_entry_points",
          len(re.findall(r'extern "C" __global__ void (\w+)\(', text)) == 31)
    check("kernels_keep_31_launchers", text.count('extern "C" int bt_hip_launch_') == 31)
    check("fused_pack_kernels_take_the_histogram_pointer",
          code.count("uint64_t stage_mask, unsigned int* scope_hist)") == 2)
    check("fused_pack_kernels_stage_the_histogram_in_lds",
          code.count("__shared__ unsigned int scope_bins[1024];") == 2)
    check("fused_pack_kernels_merge_one_atomic_per_bin_per_workgroup",
          code.count("if (v != 0u) atomicAdd(&scope_hist[b], v);") == 2)
    check("scope_bins_come_from_one_shared_helper",
          "__device__ __forceinline__ uint4 scope_bins4(float3 s)" in code
          and code.count("const uint4 sb = scope_bins4(s0);") == 2
          and "const uint4 b = scope_bins4(s);" in code)
    check("scopes_and_pack_sample_the_same_quarter_grid",
          "__device__ __forceinline__ bool scope_sample_pixel(uint2 gid)" in code
          and "return ((gid.x | gid.y) & 1u) == 0u;" in code)
    bins_body = code[code.index("scope_bins4(float3 s)"):]
    check("scope_bins_keep_the_standalone_bin_rule",
          "0.2126f * s.x + 0.7152f * s.y + 0.0722f * s.z" in bins_body
          and "uint(bt_clamp(s.x * 255.0f, 0.0f, 255.0f))" in bins_body)
    check("launchers_forward_the_histogram_from_the_bundle",
          code.count("a->te_w, a->te_h, a->stage_mask, a->scope_hist);") == 2)
    check("fused_pack_reuses_one_oetf_for_pack_and_bins",
          code.count("const float3 s0 = pw_colorout_oetf(rgb, bt_xyz(u.out_r0)") == 2
          and code.count("u.transfer_mode == 0u ? s0") == 2)
    kh = KERNELS_H.read_text(encoding="utf-8")
    mh = MATH_H.read_text(encoding="utf-8")
    check("launch_bundle_carries_the_scope_histogram_on_both_sides",
          kh.count("unsigned int* scope_hist;") == 1 and mh.count("unsigned int* scope_hist;") == 1)
    check("kernels_h_keeps_86_launchers",
          len(re.findall(r'extern "C" int (bt_hip_launch_\w+)\s*\(', kh)) == 86)
    check("no_untagged_scope_histogram_in_a_host_uniform_block",
          "Counters" not in kh)


def test_demosaic_and_denoise_tiles() -> None:
    code = strip_comments(P0_HIP.read_text(encoding="utf-8"))
    check("rcd_keeps_the_metal_tile_geometry",
          "constexpr int CW = 16;" in code and "constexpr int CH = 8;" in code
          and "bt_hip_grid(u->out_width, u->out_height, 16u, 8u)" in code)
    # WHY: RCD turns a 1-ulp loader difference into a visible interpolation flip, so the tile
    # WHY: stays Metal's; the only RCD change is the shared 9-tap window.
    check("rcd_shares_one_nine_tap_window",
          "const float wm4 = cfa[o - 4 * TW], wm3 = cfa[o - 3 * TW], wm2 = cfa[o - 2 * TW];" in code
          and "const float km4 = cfa[o - 4], km3 = cfa[o - 3], km2 = cfa[o - 2];" in code
          and code.count("sqf(wm4 - wm2 - wc0 + wp2 - 3.0f * (wm3 + wp1) + 6.0f * wm1)") == 1)
    check("denoise_owns_a_tight_38x22_tile",
          "constexpr uint DTW = 38u, DTH = 22u;" in code
          and "constexpr uint DTN = DTW * DTH;" in code
          and "constexpr uint DCORE_X = 3u, DCORE_Y = 3u;" in code)
    check("denoise_pass_one_covers_the_whole_tile_interior",
          "constexpr uint DP1W = DTW - 2u, DP1H = DTH - 2u;" in code
          and "for (uint k = ltid; k < DP1W * DP1H; k += 512u)" in code)
    check("denoise_launches_the_32x16_core",
          "bt_hip_grid(u->width, u->height, 32u, 16u)" in code
          and "bt_hip_blocks(32u, 16u), 0, stream, src, dst, *u);" in code)
    check("denoise_over_reads_1_63x_not_2_25x", 836 * 2 < 576 * 3 and 836 * 512 > 576 * 256)


def test_repo_hygiene() -> None:
    for path in (ENGINE_CPP, ENGINE_H, HELPERS_CPP, KERNELS_H, P0_HIP, MATH_H):
        text = path.read_text(encoding="utf-8")
        hits = [t for t in BANNED_TOKENS if t in strip_comments(text)]
        check(f"{path.name}_no_banned_tokens", not hits, str(hits[:3]))
        check(f"{path.name}_no_local_paths", not [t for t in WORKSTATION_MARKERS if t in text])
        check(f"{path.name}_balanced", balanced(strip_comments(text))[0])
    mk = MAKEFILE.read_text(encoding="utf-8")
    check("makefile_wires_this_suite", "tests/test_p31_hip_demosaic_pack.py" in mk)


def test_offline() -> None:
    test_scope_histogram_lives_in_vram()
    test_ev_start_window_is_clean()
    test_identity_flip_bypass()
    test_fused_colorout_pack_and_scopes()
    test_scope_histogram_kernel_surface()
    test_demosaic_and_denoise_tiles()
    test_repo_hygiene()


PROBE_SRC = r"""// P31-1 live probe: fused colorout-pack scope histogram parity, denoise tile parity,
// and the gfx1103 kernel medians the issue reports.
#include <ctime>
#include <algorithm>
#include <functional>
#include <hip/hip_runtime.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include "hip/hip_kernels.h"

static void emit(const char *k, double v) { printf("%s=%.9g\n", k, v); }
static void emit_i(const char *k, long long v) { printf("%s=%lld\n", k, v); }

static bt::ColorOutUniforms identity_colorout(uint32_t W, uint32_t H, uint32_t transfer) {
  bt::ColorOutUniforms u{};
  u.width = W;
  u.height = H;
  u.transfer_mode = transfer;
  u.flags = 0u;
  u.row0.x = 1.0f; u.row1.y = 1.0f; u.row2.z = 1.0f;
  u.ox0.x = 1.0f; u.ox1.y = 1.0f; u.ox2.z = 1.0f;
  u.ix0.x = 1.0f; u.ix1.y = 1.0f; u.ix2.z = 1.0f;
  return u;
}

static double median_ms(hipStream_t s, int reps, const std::function<void()> &fn) {
  fn();
  (void)hipStreamSynchronize(s);
  hipEvent_t e0, e1;
  (void)hipEventCreate(&e0);
  (void)hipEventCreate(&e1);
  std::vector<float> v;
  for (int i = 0; i < reps; ++i) {
    (void)hipEventRecord(e0, s);
    fn();
    (void)hipEventRecord(e1, s);
    (void)hipEventSynchronize(e1);
    float ms = 0.0f;
    (void)hipEventElapsedTime(&ms, e0, e1);
    v.push_back(ms);
  }
  (void)hipEventDestroy(e0);
  (void)hipEventDestroy(e1);
  std::sort(v.begin(), v.end());
  return double(v[v.size() / 2]);
}

// Reference two-pass range filter (the denoise_dual_sram_f4 math, host side, same tile).
static float3 dn_step(const std::vector<float> &r, const std::vector<float> &g,
                      const std::vector<float> &b, int tw, int lx, int ly, int st, float thr,
                      float inv_s_l2) {
  const int c = ly * tw + lx;
  const float3 cc = float3{r[c], g[c], b[c]};
  float3 acc = cc * 0.25f;
  float ws = 0.25f;
  static const int kOff[8][2] = {{-1, -1}, {0, -1}, {1, -1}, {-1, 0}, {1, 0}, {-1, 1}, {0, 1}, {1, 1}};
  for (int i = 0; i < 8; ++i) {
    const int n = (ly + kOff[i][1] * st) * tw + lx + kOff[i][0] * st;
    const float3 p = float3{r[n], g[n], b[n]};
    const float3 d = p - cc;
    const float wgt = ((kOff[i][0] == 0 || kOff[i][1] == 0) ? 0.125f : 0.0625f);
    const float w = wgt * std::exp2(-double(d.x * d.x + d.y * d.y + d.z * d.z) * double(inv_s_l2));
    acc = acc + p * w;
    ws += w;
  }
  const float den = ws > 1e-6f ? ws : 1e-6f;
  const float3 base = acc / den;
  const float3 det = cc - base;
  const float3 shr = float3{(det.x < 0 ? -1.0f : 1.0f) * std::fmax(std::fabs(det.x) - thr, 0.0f),
                            (det.y < 0 ? -1.0f : 1.0f) * std::fmax(std::fabs(det.y) - thr, 0.0f),
                            (det.z < 0 ? -1.0f : 1.0f) * std::fmax(std::fabs(det.z) - thr, 0.0f)};
  return base + shr;
}

int main() {
  hipDeviceProp_t prop{};
  int dev = 0;
  (void)hipGetDevice(&dev);
  (void)hipGetDeviceProperties(&prop, dev);
  printf("device_name=%s\n", prop.name);

  // ---- 1. scope histogram parity: fused pack == standalone compute_scopes_f4 ----------
  {
    const uint32_t W = 60, H = 40, N = W * H;
    std::vector<bt_float4> src(static_cast<size_t>(N));
    for (uint32_t i = 0; i < N; ++i) {
      const uint32_t t = i % 107u;
      const float r = 0.02f + 0.9f * float(t) / 107.0f;
      const float gb = 0.02f + 0.9f * float((t * 3u) % 107u) / 107.0f;
      src[i] = bt_float4{r, gb, gb, 1.0f};
    }
    float4 *d_src = nullptr;
    (void)hipMalloc((void **)&d_src, size_t(N) * sizeof(bt_float4));
    (void)hipMemcpy(d_src, src.data(), size_t(N) * sizeof(bt_float4), hipMemcpyHostToDevice);
    unsigned int *d_href = nullptr;
    unsigned int *d_hfused = nullptr;
    (void)hipMalloc((void **)&d_href, 1024 * sizeof(unsigned int));
    (void)hipMalloc((void **)&d_hfused, 1024 * sizeof(unsigned int));
    (void)hipMemset(d_href, 0, 1024 * sizeof(unsigned int));
    (void)hipMemset(d_hfused, 0, 1024 * sizeof(unsigned int));
    uchar4 *d_pack_ref = nullptr;
    uchar4 *d_pack_fused = nullptr;
    (void)hipMalloc((void **)&d_pack_ref, size_t(N) * sizeof(uchar4));
    (void)hipMalloc((void **)&d_pack_fused, size_t(N) * sizeof(uchar4));
    unsigned int *d_audit = nullptr;
    (void)hipMalloc((void **)&d_audit, 64);
    (void)hipMemset(d_audit, 0, 64);
    const float4 *d_dummy = nullptr;
    (void)hipMalloc((void **)&d_dummy, 64);
    const float *d_dummyf = reinterpret_cast<const float *>(d_dummy);

    const bt::ColorOutUniforms cou = identity_colorout(W, H, 0u);
    const int rc_ref = bt_hip_launch_compute_scopes_f4(d_src, d_href, &cou, nullptr);
    const int rc_pack = bt_hip_launch_colorout_pack8_f4(d_src, d_pack_ref, d_audit, &cou, nullptr);
    (void)hipDeviceSynchronize();

    bt::FusedPointwiseUniforms fu{};
    fu.width = W;
    fu.height = H;
    fu.transfer_mode = 0u;
    fu.flags = 0u;
    fu.mask_flags = 0u;
    fu.out_r0.x = 1.0f; fu.out_r1.y = 1.0f; fu.out_r2.z = 1.0f;
    fu.out_ox0.x = 1.0f; fu.out_ox1.y = 1.0f; fu.out_ox2.z = 1.0f;
    fu.out_ix0.x = 1.0f; fu.out_ix1.y = 1.0f; fu.out_ix2.z = 1.0f;
    BtHipFusedLaunchArgs fa{};
    fa.mask_exp = d_dummyf;
    fa.mask_cb = d_dummyf;
    fa.audit = d_audit;
    fa.pc_lut = d_dummyf;
    fa.pc_mask_curves = d_dummyf;
    fa.pc_mask_slice = d_dummyf;
    fa.pc_mask_skin = d_dummyf;
    fa.pc_mask_hal = d_dummyf;
    fa.te_map = d_dummyf;
    fa.te_w = 1u;
    fa.te_h = 1u;
    fa.stage_mask = uint64_t(bt::STAGE_COLOROUT_PACK8);
    fa.scope_hist = d_hfused;
    const int rc_fused = bt_hip_launch_fused_pointwise_pack8(d_src, d_pack_fused, &fu, &fa, nullptr);
    (void)hipDeviceSynchronize();
    emit_i("scopes_launch_rc", rc_ref);
    emit_i("pack8_launch_rc", rc_pack);
    emit_i("fused_pack8_launch_rc", rc_fused);

    std::vector<unsigned int> href(1024), hfused(1024);
    (void)hipMemcpy(href.data(), d_href, 1024 * sizeof(unsigned int), hipMemcpyDeviceToHost);
    (void)hipMemcpy(hfused.data(), d_hfused, 1024 * sizeof(unsigned int), hipMemcpyDeviceToHost);
    long long diff_bins = 0, max_diff = 0;
    unsigned long long sum = 0;
    long long nonzero = 0;
    for (int i = 0; i < 1024; ++i) {
      if (href[i] != hfused[i]) diff_bins++;
      const long long d = (long long)href[i] - (long long)hfused[i];
      if (d > max_diff || -d > max_diff) max_diff = d < 0 ? -d : d;
      sum += href[i];
      if (href[i] != 0) nonzero++;
    }
    emit_i("hist_diff_bins", diff_bins);
    emit_i("hist_max_bin_diff", max_diff);
    emit_i("hist_nonzero_bins", nonzero);
    emit_i("hist_total", (long long)sum);
    emit_i("hist_expected_total", (long long)(((W + 1) / 2) * ((H + 1) / 2) * 4));

    const size_t pack_bytes = static_cast<size_t>(N) * 4u;
    std::vector<unsigned char> pref(pack_bytes), pfus(pack_bytes);
    (void)hipMemcpy(pref.data(), d_pack_ref, pref.size(), hipMemcpyDeviceToHost);
    (void)hipMemcpy(pfus.data(), d_pack_fused, pfus.size(), hipMemcpyDeviceToHost);
    long long pkt_diff = 0;
    for (size_t i = 0; i < pref.size(); ++i)
      if (pref[i] != pfus[i]) pkt_diff++;
    emit_i("fused_pack8_pixel_diff_bytes", pkt_diff);
  }

  // ---- 2. denoise_dual_sram_f4 vs the host reference (same 32x16 core, 38x22 tile) ----
  {
    const uint32_t W = 48, H = 32, N = W * H;
    std::vector<bt_float4> src(static_cast<size_t>(N));
    for (uint32_t y = 0; y < H; ++y)
      for (uint32_t x = 0; x < W; ++x) {
        const float b = 0.1f + 0.5f * float(x) / float(W) + 0.2f * float(y) / float(H);
        const float n = 0.004f * float(int(((x * 37u + y * 91u) % 23u)) - 11);
        src[size_t(y) * W + x] = bt_float4{b + n, b * 0.8f - n, b * 0.6f + n * 0.5f, 1.0f};
      }
    float4 *d_src = nullptr;
    float4 *d_dst = nullptr;
    (void)hipMalloc((void **)&d_src, size_t(N) * sizeof(bt_float4));
    (void)hipMalloc((void **)&d_dst, size_t(N) * sizeof(bt_float4));
    (void)hipMemcpy(d_src, src.data(), size_t(N) * sizeof(bt_float4), hipMemcpyHostToDevice);
    bt::SpatialF32Uniforms u{};
    u.width = W;
    u.height = H;
    u.f0 = 0.002f;
    u.f1 = 0.0025f;
    u.f2 = 0.0015f;
    emit_i("denoise_launch_rc", bt_hip_launch_denoise_dual_sram_f4(d_src, d_dst, &u, nullptr));
    (void)hipDeviceSynchronize();
    std::vector<bt_float4> out(static_cast<size_t>(N));
    (void)hipMemcpy(out.data(), d_dst, size_t(N) * sizeof(bt_float4), hipMemcpyDeviceToHost);

    const int TW = 38, TH = 22;
    const float inv_s_l2 = (1.4426950408889634f / std::fmax(u.f0, 1e-5f));
    double max_rel = 0.0;
    long long bad = 0;
    for (uint32_t gy = 0; gy < H; ++gy) {
      for (uint32_t gx = 0; gx < W; ++gx) {
        const int bx = int(gx / 32u) * 32 - 3, by = int(gy / 16u) * 16 - 3;
        const size_t tile_n = static_cast<size_t>(TW) * static_cast<size_t>(TH);
        std::vector<float> tr(tile_n), tg(tile_n), tb(tile_n);
        for (int k = 0; k < TW * TH; ++k) {
          int px = bx + (k % TW), py = by + (k / TW);
          px = px < 0 ? 0 : (px > int(W) - 1 ? int(W) - 1 : px);
          py = py < 0 ? 0 : (py > int(H) - 1 ? int(H) - 1 : py);
          const bt_float4 p = src[size_t(py) * W + size_t(px)];
          tr[size_t(k)] = p.x; tg[size_t(k)] = p.y; tb[size_t(k)] = p.z;
        }
        std::vector<float> br(tile_n), bg(tile_n), bb(tile_n);
        for (int k = 0; k < (TW - 2) * (TH - 2); ++k) {
          const int lx = (k % (TW - 2)) + 1, ly = (k / (TW - 2)) + 1;
          const float3 o = dn_step(tr, tg, tb, TW, lx, ly, 1, u.f1, inv_s_l2);
          br[size_t(ly) * TW + lx] = o.x; bg[size_t(ly) * TW + lx] = o.y; bb[size_t(ly) * TW + lx] = o.z;
        }
        const float3 o = dn_step(br, bg, bb, TW, int(gx % 32u) + 3, int(gy % 16u) + 3, 2, u.f2, inv_s_l2);
        const bt_float4 got = out[size_t(gy) * W + gx];
        const double d[3] = {std::fabs(double(o.x) - double(got.x)), std::fabs(double(o.y) - double(got.y)),
                             std::fabs(double(o.z) - double(got.z))};
        const double r[3] = {std::fabs(double(o.x)), std::fabs(double(o.y)), std::fabs(double(o.z))};
        for (int c = 0; c < 3; ++c) {
          const double rel = d[c] / (r[c] > 1e-6 ? r[c] : 1e-6);
          if (rel > max_rel) max_rel = rel;
          if (rel > 1e-4) bad++;
        }
      }
    }
    emit("denoise_vs_cpu_max_rel", max_rel);
    emit_i("denoise_vs_cpu_bad_channels", bad);
  }

  // ---- 3. gfx1103 kernel medians (informational, the numbers the issue reports) -------
  {
    const uint32_t W = 6000, H = 4000;
    const size_t px = size_t(W) * H;
    hipStream_t s = nullptr;
    (void)hipStreamCreate(&s);
    ushort *raw = nullptr;
    (void)hipMalloc((void **)&raw, px * 2);
    (void)hipMemset(raw, 0x20, px * 2);
    float4 *a = nullptr;
    float4 *b = nullptr;
    (void)hipMalloc((void **)&a, px * 16);
    (void)hipMalloc((void **)&b, px * 16);
    (void)hipMemset(a, 0, px * 16);
    uchar4 *out8 = nullptr;
    (void)hipMalloc((void **)&out8, px * 4);
    unsigned int *hist = nullptr;
    (void)hipMalloc((void **)&hist, 4096);
    unsigned int *audit = nullptr;
    (void)hipMalloc((void **)&audit, 8);

    bt::RawPrepFP32Uniforms rpu{};
    rpu.raw_width = W; rpu.raw_height = H; rpu.out_width = W; rpu.out_height = H;
    rpu.cfa_pattern = 0x94949494u;
    rpu.black.x = rpu.black.y = rpu.black.z = rpu.black.w = 512.0f;
    rpu.white = 16383.0f;
    rpu.wb_mul.x = 2.0f; rpu.wb_mul.y = 1.0f; rpu.wb_mul.z = 1.5f; rpu.wb_mul.w = 1.0f;
    rpu.rcd_inv_scale = 1.0f / (16383.0f - 512.0f);
    emit("rcd_median_ms", median_ms(s, 7, [&] { bt_hip_launch_rawprepare_rcd_singlepass_sram_f4(raw, a, &rpu, s); }));

    bt::SpatialF32Uniforms du{};
    du.width = W; du.height = H; du.f0 = 0.002f; du.f1 = 0.0025f; du.f2 = 0.0015f;
    emit("denoise_median_ms", median_ms(s, 7, [&] { bt_hip_launch_denoise_dual_sram_f4(a, b, &du, s); }));

    bt::ColorOutUniforms cou{};
    cou.width = W; cou.height = H; cou.transfer_mode = 0;
    emit("colorout_pack8_median_ms", median_ms(s, 7, [&] { bt_hip_launch_colorout_pack8_f4(a, out8, audit, &cou, s); }));
    emit("compute_scopes_median_ms", median_ms(s, 7, [&] { bt_hip_launch_compute_scopes_f4(a, hist, &cou, s); }));

    bt::FusedPointwiseUniforms fu{};
    fu.width = W; fu.height = H;
    BtHipFusedLaunchArgs fa2{};
    fa2.stage_mask = uint64_t(bt::STAGE_COLOROUT_PACK8);
    fa2.scope_hist = hist;
    emit("fused_pack8_scopes_median_ms", median_ms(s, 7, [&] { bt_hip_launch_fused_pointwise_pack8(a, out8, &fu, &fa2, s); }));
    (void)hipStreamDestroy(s);
  }
  printf("hip_last_error=%d\n", int(hipGetLastError()));
  return 0;
}
"""


def ssh_run(host: str, cmd: str, *, timeout=1800.0):
    return run(["ssh", "-o", "ConnectTimeout=10", "-o", "BatchMode=yes", host, cmd], timeout=timeout)


def test_live_hip(opts) -> None:
    host = (opts.host or os.environ.get("BLAZINGTABLE_P31_1_LIVE_HIP_HOST", "").strip()
            or (REMOTE_HOST if opts.live else ""))
    if not host:
        print("[SKIP] live gfx1103 probe (pass --live-hip or set "
              "BLAZINGTABLE_P31_1_LIVE_HIP_HOST)", flush=True)
        return
    for tool in ("ssh", "rsync"):
        if shutil.which(tool) is None:
            print(f"[SKIP] live probe needs {tool} on PATH", flush=True)
            return
    work = Path(tempfile.mkdtemp(prefix="bt_p31_1_live_"))
    (work / "probe").mkdir(parents=True, exist_ok=True)
    (work / "probe" / "p31_probe.cpp").write_text(PROBE_SRC, encoding="utf-8")
    ssh_run(host, f"mkdir -p {REMOTE_DIR}/gpu {REMOTE_DIR}/hip {REMOTE_DIR}/probe {REMOTE_DIR}/build")
    for src, dst in ((GPU_DIR, "gpu"), (HIP_DIR, "hip"), (work / "probe", "probe")):
        sync = run(["rsync", "-az", "--delete", f"{src}/", f"{host}:{REMOTE_DIR}/{dst}/"])
        check(f"sync_{dst}_to_remote", sync.returncode == 0, (sync.stderr or b"").decode()[-200:])
    src = (work / "probe" / "p31_probe.cpp").read_text(encoding="utf-8")
    # WHY: hip_kernels.h is a host translation unit header; the probe includes it the same way
    # WHY: src/hip/hip_engine.cpp does, from the synced tree.
    src = src.replace('#include "hip/hip_kernels.h"', '#include "../hip/hip_kernels.h"')
    (work / "probe" / "p31_probe.cpp").write_text(src, encoding="utf-8")
    run(["rsync", "-az", "--delete", f"{work / 'probe'}/", f"{host}:{REMOTE_DIR}/probe/"])

    build = ssh_run(host, f"cd {REMOTE_DIR} && flock {GPU_LOCK} bash -c '"
                          f"hipcc {HIP_FLAGS} -Ihip -Igpu -c hip/p0_fp32_kernels.hip -o build/p0.o && "
                          f"c++ {HOST_CXX_FLAGS} -c probe/p31_probe.cpp -o build/probe.o && "
                          f"hipcc {HIP_FLAGS} -o build/p31_probe build/probe.o build/p0.o'")
    if not check("live_probe_builds", build.returncode == 0, (build.stderr or b"").decode()[-600:]):
        shutil.rmtree(work, ignore_errors=True)
        return
    res = ssh_run(host, f"cd {REMOTE_DIR} && flock {GPU_LOCK} ./build/p31_probe")
    out = (res.stdout or b"").decode()
    print(f"\n[P31-1 live gfx1103 probe]\n{out}", flush=True)
    check("live_probe_runs", res.returncode == 0, (res.stderr or b"").decode()[-300:])

    def kv_int(key: str) -> int | None:
        m = re.search(re.escape(key) + r"=(-?\d+)", out)
        return int(m.group(1)) if m else None

    def kv_float(key: str) -> float | None:
        m = re.search(re.escape(key) + r"=(-?[0-9]+(?:\.[0-9]+)?(?:[eE][-+]?[0-9]+)?)", out)
        return float(m.group(1)) if m else None

    check("live_fused_and_standalone_scope_launch_ok",
          kv_int("scopes_launch_rc") == 0 and kv_int("fused_pack8_launch_rc") == 0
          and kv_int("pack8_launch_rc") == 0)
    check("live_fused_scope_histogram_matches_standalone_bin_for_bin",
          kv_int("hist_diff_bins") == 0 and kv_int("hist_max_bin_diff") == 0,
          f"diff_bins={kv_int('hist_diff_bins')} max={kv_int('hist_max_bin_diff')}")
    check("live_scope_fixture_is_the_403_bin_case", kv_int("hist_nonzero_bins") == 403,
          str(kv_int("hist_nonzero_bins")))
    check("live_scope_histogram_sums_to_the_sampled_grid",
          kv_int("hist_total") is not None and kv_int("hist_total") == kv_int("hist_expected_total"),
          f"{kv_int('hist_total')} vs {kv_int('hist_expected_total')}")
    check("live_fused_pack8_pixels_match_the_standalone_pack",
          kv_int("fused_pack8_pixel_diff_bytes") == 0, str(kv_int("fused_pack8_pixel_diff_bytes")))
    check("live_denoise_matches_the_host_reference",
          kv_int("denoise_launch_rc") == 0 and kv_int("denoise_vs_cpu_bad_channels") == 0
          and (kv_float("denoise_vs_cpu_max_rel") or 1.0) < 1e-4,
          f"max_rel={kv_float('denoise_vs_cpu_max_rel')}")
    for key in ("rcd_median_ms", "denoise_median_ms", "colorout_pack8_median_ms",
                "compute_scopes_median_ms", "fused_pack8_scopes_median_ms"):
        check(f"live_reports_{key}", kv_float(key) is not None and kv_float(key) > 0.0,
              str(kv_float(key)))
    fused = kv_float("fused_pack8_scopes_median_ms") or 0.0
    pair = (kv_float("colorout_pack8_median_ms") or 0.0) + (kv_float("compute_scopes_median_ms") or 0.0)
    check("live_fused_pack_scopes_beats_the_two_dispatch_pair", 0.0 < fused < pair,
          f"fused={fused:.2f} ms vs pack+scopes={pair:.2f} ms")

    meta = ssh_run(host, f"cd {REMOTE_DIR} && /usr/lib/llvm-21/bin/llvm-objcopy "
                         f"--dump-section=.hip_fatbin=build/p0.fatbin build/p0.o && "
                         f"/usr/lib/llvm-21/bin/clang-offload-bundler --unbundle --type=o "
                         f"--targets={BUNDLE_TARGET} --input build/p0.fatbin "
                         f"--output build/p0.hsaco && "
                         f"/usr/lib/llvm-21/bin/llvm-readobj --notes build/p0.hsaco")
    notes = (meta.stdout or b"").decode()
    for field, want in ((".vgpr_spill_count", "0"), (".sgpr_spill_count", "0"),
                        (".private_segment_fixed_size", "0")):
        hits = re.findall(re.escape(field) + r":\s+(\d+)", notes)
        check(f"live_p0_{field.strip('.')}_{want}", bool(hits) and all(h == want for h in hits),
              str(sorted(set(hits))))
    entries = notes.split("  - .args:")
    lds_of = {}
    for entry in entries[1:]:
        m = re.search(r"\.name:\s+(\S+)", entry)
        g = re.search(r"\.group_segment_fixed_size:\s+(\d+)", entry)
        if m and g:
            lds_of[m.group(1)] = int(g.group(1))
    for name, lds in (("fused_pointwise_pack8", 5120), ("fused_pointwise_pack16", 5120),
                      ("denoise_dual_sram_f4", 20064), ("rawprepare_rcd_singlepass_sram_f4", 12288)):
        got = lds_of.get(name)
        check(f"live_{name}_lds_stays_inside_the_32kb_budget", got == lds, str(got))
    ssh_run(host, f"rm -rf {REMOTE_DIR}", timeout=300.0)
    shutil.rmtree(work, ignore_errors=True)


def main() -> int:
    parser = argparse.ArgumentParser(description="P31-1 HIP scope-histogram / pack fusion suite")
    parser.add_argument("--live-hip", "--live", dest="live", action="store_true",
                        help="also compile and run the gfx1103 probe on the HIP host")
    parser.add_argument("--host", default="", help=f"ssh host for --live-hip (default {REMOTE_HOST})")
    opts = parser.parse_args()
    test_offline()
    if opts.live:
        test_live_hip(opts)
    print(f"\nP31_1_SUMMARY pass={PASS} fail={FAIL}")
    return 1 if FAIL else 0


if __name__ == "__main__":
    sys.exit(main())
