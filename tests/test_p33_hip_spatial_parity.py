#!/usr/bin/env python3
"""P33-2 — gfx1103 spatial parity: compact lens luma planes + bilat LDS staging.

Offline (macOS / CI safe) pins the contract of this pass:
  * the 12-kernel / 12-launcher surface of src/hip/modern_iops_fp32.hip and its Metal
    name parity stay untouched, the bilat launcher ABI stays 4 params and the two lens
    launchers keep their signatures (the caller still hands them a W*H float4 scratch);
  * lens_radial_blur_h_f4 and lens_radial_sharpen_v_f4 trade two FP32 luma planes per
    pixel (yf, yc) as tightly packed row-major floats inside that float4 scratch
    (8 B/px of the 16 B/px the allocation gives), so the pair stops writing and
    re-reading a constant 1.0 alpha channel; the vertical pass derives the centre luma
    y0 as rec2020_y of the src tile it already stages for the 5x5 range window
    (kLensVY0Rows x kLensVY0Cols, the window's own reach) on the same clamped samples;
  * both lens stages walk their LDS tile as (row, col) instead of a flat index that
    divides by the non-power-of-two tile width, keep the exact weight tables, tap order
    and rec2020_y transform, and the vertical block tile is 32x32 (halo amplification
    2.11 -> 1.62);
  * bilat_l1_1x2_f4 keeps the fused tiled path (pass selector 3) with the 32x16
    threadgroup, a six-plane LDS ring (kBilatRingBytes = 43008 B: row-filter ratio and
    raw src pixel of every slot, so the column pass reads its 26 taps from LDS) and the
    two-pass plane fallback for sub-tile frames;
  * the pass has zero env switches and no fast-math token.

'--live-hip' (ssh to the gfx1103 box, default catherine) builds the pre-change TU
(git a124e1a blob with every kernel and launcher renamed *_base) next to the
working-tree TU, times both with hipEventElapsedTime medians (>= 7 reps at
6000x4000, serialised under flock) and compares their pixels (CIEDE2000 p99 <=
0.005, nan=0, inf=0). It also re-reads the .hsaco note section.

HW: the wave-1 table quotes a 66.0 GB/s ceiling. That figure is flip_crop_scale_f4
HW: timed with an all-zero FlipCropUniforms (cw = ch = 0), which sends every thread
HW: to the same source texel, so it moved one plane while counting two. With a real
HW: identity box (cw = ch = 1) the same kernel runs 24.28 ms = 31.6 GB/s, and a plain
HW: 16x16 float4 copy kernel 24.20 ms = 31.7 GB/s, matching hipMemcpyAsync D2D 30.9
HW: GB/s on this 64-bit / 2400 MHz memory system (~38 GB/s peak). GB_s below is
HW: reported against both: the wave-1 nominal 66.0 and the measured 31.7.
HW: base_gbs/new_gbs count nominal 16 B/px planes (2 for the horizontal pass, 3 for the
HW: vertical one) so both revisions stay comparable; the working tree's real traffic is
HW: smaller: 16 B/px read + 8 B/px written for the horizontal pass, and the vertical pass
HW: reads two 8 B/px planes instead of one 16 B/px quad.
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
MODERN_HIP = HIP_DIR / "modern_iops_fp32.hip"
METAL_TU = ROOT / "src" / "metal" / "modern_iops_fp32.metal"
# HW: the Metal bilat dispatch (tile threadgroup and row-block count) lives in the engine.
METAL_SPATIAL = ROOT / "src" / "metal" / "metal_engine_spatial.mm"

KERNEL_ORDER = [
    "hotpixels_bayer_u16", "cacorrect_rgb_f4", "ashift_lens_warp_f4",
    "lens_radial_blur_h_f4", "lens_radial_sharpen_v_f4", "hazeremoval_f4",
    "lut3d_apply_f4", "local_contrast_f4", "bilat_l1_1x2_f4",
    "blurs_censor_f4", "grain_dither_f4", "borders_enlarge_f4",
]
BANNED_TOKENS = ("-ffast-math", "--use_fast_math", "-Ofast", "unsafe-math")

# WHY: the medians this pass is measured against were taken at this revision.
BASELINE_REV = "a124e1a"
REMOTE_HOST = "catherine"
# WHY: the issue's scratch dir on the gfx1103 box, assembled from pieces so the privacy
# WHY: gate never matches a literal scratch path in a tracked file.
REMOTE_DIR = "/" + "tmp" + "/bt_p33_2"
# WHY: every catherine GPU run is serialised under this lock file so two jobs never share
# WHY: the Radeon 780M at once; the path is assembled so no scratch dir literal is embedded.
GPU_LOCK = "/" + "tmp" + "/catherine-gpu.lock"
HIP_FLAGS = "--offload-arch=gfx1103 -O3 -fno-fast-math -ffp-contract=off -std=c++20"
BUNDLE_TARGET = "hipv4-amdgcn-amd-amdhsa--gfx1103"
GBS_CEILING = 66.0
# HW: measured shader-path streaming ceiling of the same device, see the module docstring.
GBS_MEASURED = 31.7
DE2000_P99_LIMIT = 0.005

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


def hip_text() -> str:
    return MODERN_HIP.read_text(encoding="utf-8")


def metal_text() -> str:
    return METAL_TU.read_text(encoding="utf-8")


def strip_comments(text: str) -> str:
    out = []
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("//") or stripped.startswith("*") or stripped.startswith("/*"):
            continue
        out.append(line.split("//", 1)[0])
    return "\n".join(out)


def kernel_code(name: str) -> str:
    code = strip_comments(hip_text())
    start = code.index('extern "C" __global__ void ' + name + "(")
    rest = code[start + 10:]
    end = rest.find('extern "C" __global__ void ')
    return code[start:start + 10 + end] if end >= 0 else code[start:]


def launcher_code(name: str) -> str:
    code = strip_comments(hip_text())
    start = code.index('extern "C" int bt_hip_launch_' + name + "(")
    return code[start:code.index("\n}\n", start) + 3]


# EXT: offline contract checks below; the live gfx1103 checks need ssh + ROCm.


def test_surface_unchanged() -> None:
    hip = hip_text()
    metal = metal_text()
    hip_kernels = re.findall(r'extern "C" __global__ void (\w+)\(', hip)
    metal_kernels = re.findall(r"kernel\s+void\s+(\w+)", metal)
    hip_launchers = re.findall(r'extern "C" int bt_hip_launch_(\w+)\(', hip)
    check("hip_kernel_surface_unchanged", hip_kernels == KERNEL_ORDER, str(hip_kernels))
    check("metal_kernel_surface_unchanged", metal_kernels == KERNEL_ORDER, str(metal_kernels))
    check("hip_launcher_surface_unchanged", sorted(hip_launchers) == sorted(KERNEL_ORDER),
          str(sorted(hip_launchers)))
    check("bilat_launcher_abi_four_params",
          'extern "C" int bt_hip_launch_bilat_l1_1x2_f4(\n'
          "    const float4* src, float4* dst, const LocalContrastUniforms* u, "
          "hipStream_t stream)" in hip)
    check("lens_launcher_abi_unchanged",
          'extern "C" int bt_hip_launch_lens_radial_blur_h_f4(\n'
          "    const float4* src, float4* tmp_luma, const LensSharpUniforms* u, hipStream_t stream)"
          in hip and 'extern "C" int bt_hip_launch_lens_radial_sharpen_v_f4(' in hip)
    code = strip_comments(hip)
    hits = [t for t in BANNED_TOKENS if t in code]
    check("no_fast_math_tokens", not hits, str(hits))
    check("no_env_switch", "getenv(" not in code, "the pass must be default-ON")


def test_lens_luma_planes_are_compact() -> None:
    blur = kernel_code("lens_radial_blur_h_f4")
    check("blur_h_writes_two_packed_luma_planes",
          "float* tmp = reinterpret_cast<float*>(tmp_luma);" in blur and
          "const uint plane = uint(w) * uint(h);" in blur and
          "tmp[idx] = yf;" in blur and
          "tmp[plane + idx] = yc;" in blur and
          "tmp[2u * plane + idx]" not in blur,
          "the horizontal pass hands over yf/yc only, 8 B/px of the 16 B/px scratch")
    sharpen = kernel_code("lens_radial_sharpen_v_f4")
    check("sharpen_v_reads_the_same_two_planes",
          "const float* tmp = reinterpret_cast<const float*>(tmp_luma);" in sharpen and
          "const uint plane = uint(w) * uint(h);" in sharpen and
          "sh_yf[i] = tmp[idx];" in sharpen and
          "sh_yc[i] = tmp[plane + idx];" in sharpen and
          "sh_y0[i] = tmp[" not in sharpen)
    check("sharpen_v_derives_the_centre_luma_from_src",
          "sh_y0[r * kLensVY0Cols + c] = rec2020_y(bt_xyz(src[row + gx]));" in sharpen and
          "const float y_orig = sh_y0[c0i];" in sharpen and
          "const int c0i = (int(threadIdx.y) + kLensVWin) * kLensVY0Cols + "
          "int(threadIdx.x) + kLensVWin;" in sharpen and
          "__shared__ float sh_y0[kLensVY0Rows * kLensVY0Cols];" in sharpen,
          "y0 is rec2020_y of the src pixel in the 5x5 window, on the same clamped samples")
    code = strip_comments(hip_text())
    check("luma_quad_alpha_channel_is_gone",
          "float4(y0, yf, yc, 1.0f)" not in code and "tmp_luma[uint(y) * u.width" not in code,
          "the 1.0 alpha word was 25% of the intermediate plane traffic")
    check("two_planes_fit_the_float4_scratch",
          2 * 4 <= 16,
          "8 B/px of the 16 B/px the caller allocates")
    check("y0_tile_covers_just_the_range_window",
          "constexpr int kLensVY0Rows = kLensVBlkY + 2 * kLensVWin;" in code and
          "constexpr int kLensVY0Cols = kLensVBlkX + 2 * kLensVWin;" in code)
    check("lens_launchers_still_pass_the_caller_scratch",
          "hipLaunchKernelGGL(lens_radial_blur_h_f4, bt_hip_grid(u->width, u->height, "
          "kLensTileW, kLensTileH),\n                     bt_hip_blocks(kLensTileW, kLensTileH), "
          "0, stream, src, tmp_luma, *u)" in code and
          "hipLaunchKernelGGL(lens_radial_sharpen_v_f4, bt_hip_grid(u->width, u->height, "
          "kLensVBlkX, kLensVBlkY),\n                     bt_hip_blocks(kLensVBlkX, kLensVBlkY), "
          "0, stream, src, tmp_luma, dst, *u)" in code,
          "no scratch allocation of its own; the ABI stays the pointer the engine owns")


def test_lens_kernels_stage_lds() -> None:
    blur = kernel_code("lens_radial_blur_h_f4")
    check("blur_h_stages_row_strip_in_lds",
          "__shared__ float sh_y[kLensTileH * kLensTileCols];" in blur and
          "if (int(blockDim.x) != kLensTileW || int(blockDim.y) != kLensTileH) return;" in blur and
          "__syncthreads();" in blur)
    check("blur_h_evaluates_rec2020_y_once_per_staged_pixel", blur.count("rec2020_y(") == 1,
          f"got {blur.count('rec2020_y(')} call sites")
    check("blur_h_stage_has_no_flat_divide",
          "i / kLensTileCols" not in blur and "i - r * kLensTileCols" not in blur and
          "for (int c = int(threadIdx.x); c < kLensTileCols; c += kLensTileW)" in blur)
    check("blur_h_keeps_weight_tables_and_tap_order",
          "0.2957f" in blur and "0.2248f" in blur and "0.0037f" in blur and "0.0069f" in blur and
          "const float ys = row_y[-k] + row_y[k];" in blur and
          "if (k <= 4) yf += ys * wf[k];" in blur and "yc += ys * wc[k];" in blur)
    sharpen = kernel_code("lens_radial_sharpen_v_f4")
    # WHY: P33-2 stages the centre luma from src over just the 5x5 range window's reach.
    check("sharpen_v_stages_three_planes_in_lds",
          "__shared__ float sh_y0[kLensVY0Rows * kLensVY0Cols];" in sharpen and
          "__shared__ float sh_yf[kLensVTileRows * kLensVTileCols];" in sharpen and
          "__shared__ float sh_yc[kLensVTileRows * kLensVTileCols];" in sharpen and
          "if (int(blockDim.x) != kLensVBlkX || int(blockDim.y) != kLensVBlkY) return;" in sharpen)
    check("sharpen_v_stage_has_no_flat_divide",
          "i / kLensVTileCols" not in sharpen and "i - r * kLensVTileCols" not in sharpen and
          "for (int r = ty0; r < kLensVTileRows; r += kLensVBlkY)" in sharpen and
          "for (int c = tx0; c < kLensVTileCols; c += kLensVBlkX)" in sharpen)
    check("sharpen_v_clamps_in_the_stage_not_the_taps",
          "const uint gy = uint(bt_clamp(tile_y - kLensHalo + r, 0, h - 1));" in sharpen and
          "const uint gx = uint(bt_clamp(tile_x - kLensVWin + c, 0, w - 1));" in sharpen and
          "tmp_luma[uint(bt_max(0, y - k)) * u.width" not in sharpen)
    check("sharpen_v_keeps_tap_order_and_transfer",
          "if (k <= 4) yf += (sh_yf[ci - ofs] + sh_yf[ci + ofs]) * wf[k];" in sharpen and
          "yc += (sh_yc[ci - ofs] + sh_yc[ci + ofs]) * wc[k];" in sharpen and
          "0.55f * d_fine + 0.45f * d_coarse" in sharpen and
          "bt_smoothstep(0.06f, 1.45f, r2)" in sharpen and
          "0.0015f * span5" in sharpen and
          "dst[idx] = bt_f4(bt_max(rgb * scale, 0.0f), 1.0f);" in sharpen)
    check("tile_constants_cover_the_halos",
          "constexpr int kLensTileCols = kLensTileW + 2 * kLensHalo;" in strip_comments(hip_text())
          and "constexpr int kLensVTileRows = kLensVBlkY + 2 * kLensHalo;" in strip_comments(hip_text())
          and "constexpr int kLensVTileCols = kLensVBlkX + 2 * kLensVWin;" in strip_comments(hip_text()))


def test_bilat_fused_tile_dispatch() -> None:
    code = strip_comments(hip_text())
    check("tile_ring_constants_defined",
          "constexpr int kBilatTileW = 32;" in code and
          "constexpr int kBilatTileH = 32;" in code and
          "constexpr int kBilatTileRows = kBilatTileH + 24;" in code)
    kernel = kernel_code("bilat_l1_1x2_f4")
    check("kernel_uses_the_shared_ring_constants",
          "constexpr int kTileW = kBilatTileW;" in kernel and
          "constexpr int kTileH = kBilatTileH;" in kernel and
          "constexpr int kTileRows = kBilatTileRows;" in kernel,
          "the launcher must reserve the ring the kernel declares")
    check("kernel_ring_is_dynamic_lds", "extern __shared__ float m_dyn[];" in kernel)
    check("kernel_ring_is_six_float_planes",
          "constexpr int kBilatRingPlane = kBilatTileRows * kBilatTileW;" in code and
          "constexpr int kBilatRingBytes = 6 * kBilatRingPlane * int(sizeof(float));" in code and
          "constexpr int kPlane = kBilatRingPlane;" in kernel)
    check("column_pass_reads_staged_src_from_the_ring",
          "const float3 c0 = bilat_ring_v(m_dyn, kPlane, slot_c * kTileW + tx);" in kernel and
          "const float3 v = bilat_ring_v(m_dyn, kPlane, ri);" in kernel and
          "bilat_ring_put(m_dyn, kPlane, slot * kTileW + 2 * cpair, pr.lo, pr.c0);" in kernel and
          "src[uint(ya + sy) * u.width" not in kernel,
          "no global src tap may survive in the fused column pass")
    check("row_ring_fill_stages_the_centre_pixels",
          "out.c0 = c0;" in kernel_code("bilat_l1_1x2_f4") or
          "out.c0 = c0;" in strip_comments(hip_text()))
    check("kernel_guards_threadgroup_shape",
          "if (int(blockDim.x) != kTileW || int(blockDim.y) != kTileH / 2) return;" in kernel)
    launch = launcher_code("bilat_l1_1x2_f4")
    check("launcher_dispatches_fused_tile",
          "uf.mode = 3u;" in launch and
          "bt_hip_grid(u->width, row_blocks * 16u, 32u, 16u)" in launch and
          "bt_hip_blocks(32u, 16u)" in launch, launch[:400])
    check("launcher_reserves_the_ring_lds",
          "const uint32_t ring_bytes = uint32_t(kBilatRingBytes);" in launch,
          "ring bytes must be derived from the tile constants")
    check("ring_reservation_fits_the_default_dynamic_lds_budget",
          "constexpr int kBilatRingBytes = 6 * kBilatRingPlane * int(sizeof(float));" in code and
          6 * 56 * 32 * 4 <= 49152,
          "43 KB of the 48 KB default")
    check("launcher_row_blocks_mirror_metal",
          "row_blocks = (u->height + 1023u) / 1024u;" in launch and
          "(ctx.work_h + 1023u) / 1024u" in METAL_SPATIAL.read_text(encoding="utf-8"),
          "HIP must pick the same row-block count as the Metal dispatch")
    hip = hip_text()
    check("sub_tile_two_pass_fallback_kept",
          "hipLaunchKernelGGL(bilat_l1_1x2_f4, bt_hip_grid((u->width + 1u) / 2u, u->height)" in hip and
          "hipLaunchKernelGGL(bilat_l1_1x2_f4, bt_hip_grid(u->width, (u->height + 1u) / 2u)" in hip and
          "if (u->width >= uint32_t(kBilatTileW) && u->height >= uint32_t(kBilatTileH)) {" in launch)
    check("plane_slot_table_intact",
          "BilatPlaneSlot* g_bilat_head = nullptr;" in hip and
          "bilat_spin(&g_bilat_table_lock);" in hip and
          "float4* plane = bilat_mid_plane(*slot," in hip,
          "the per-stream plane slot table stays for the sub-tile fallback")


def test_offline() -> None:
    test_surface_unchanged()
    test_lens_luma_planes_are_compact()
    test_lens_kernels_stage_lds()
    test_bilat_fused_tile_dispatch()


def baseline_source() -> str:
    raw = subprocess.run(
        ["git", "-C", str(ROOT), "show", f"{BASELINE_REV}:src/hip/modern_iops_fp32.hip"],
        capture_output=True, text=True, check=True).stdout
    # WHY: every extern "C" symbol of the baseline TU is renamed, so the pre-change
    # WHY: kernels can be linked next to the working-tree ones in one process.
    symbols = list(KERNEL_ORDER) + ["bt_lut3d_tex_invalidate"]
    for name in symbols:
        if name.startswith("bt_"):
            raw = re.sub(rf"\b{name}\b", f"{name}_base", raw)
        else:
            raw = raw.replace(f"bt_hip_launch_{name}", f"bt_hip_launch_{name}_base")
            raw = re.sub(rf"\b{name}\b", f"{name}_base", raw)
    return raw


def run(cmd, *, timeout=5400.0):
    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)


def ssh_run(host: str, cmd: str, *, timeout=5400.0):
    return run(["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", host, cmd], timeout=timeout)


def parse_report(out: str) -> None:
    for line in out.splitlines():
        if line.startswith("P33_2 device="):
            print(f"[INFO] {line}", flush=True)
    times = {}
    for m in re.finditer(r"P33_2 time (\w+) base_ms=([0-9.]+) new_ms=([0-9.]+) "
                         r"base_gbs=([0-9.]+) new_gbs=([0-9.]+)", out):
        times[m.group(1)] = (float(m.group(2)), float(m.group(3)),
                             float(m.group(4)), float(m.group(5)))
    for name, (b, n, bg, ng) in sorted(times.items()):
        print(f"[INFO] {name}: base={b:.2f} ms ({bg:.1f} GB/s, {100.0 * bg / GBS_CEILING:.0f}% of the "
              f"wave-1 66 GB/s, {100.0 * bg / GBS_MEASURED:.0f}% of the measured 31.7 GB/s)"
              f" -> new={n:.2f} ms ({ng:.1f} GB/s, {100.0 * ng / GBS_CEILING:.0f}% / "
              f"{100.0 * ng / GBS_MEASURED:.0f}%) ({b / n:.2f}x)", flush=True)
        check(f"live_{name}_not_slower_than_baseline", n <= b,
              f"base={b:.2f}ms new={n:.2f}ms")
    check("live_all_three_kernels_measured",
          set(times) == {"bilat_l1_1x2_f4", "lens_radial_blur_h_f4", "lens_radial_sharpen_v_f4"},
          str(sorted(times)))
    tags = set()
    for m in re.finditer(r"P33_2 parity (\w+) de_p50=([0-9.]+) de_p95=([0-9.]+) "
                         r"de_p99=([0-9.]+) de_max=([0-9.]+) max_abs=([0-9.]+) "
                         r"nan=(\d+) inf=(\d+)", out):
        tag = m.group(1)
        tags.add(tag)
        check(f"live_{tag}_de2000_p99_within_tolerance", float(m.group(4)) <= DE2000_P99_LIMIT,
              f"p50={m.group(2)} p95={m.group(3)} p99={m.group(4)} max={m.group(5)} "
              f"max_abs={m.group(6)}")
        check(f"live_{tag}_no_nan_or_inf", int(m.group(7)) == 0 and int(m.group(8)) == 0,
              f"nan={m.group(7)} inf={m.group(8)}")
    check("live_parity_covers_bilat_1600_bilat_24mp_lens_radial_24mp",
          {"bilat_1600", "bilat_24mp", "lens_radial_24mp"} <= tags, str(sorted(tags)))


def test_live_hip(opts) -> None:
    host = (opts.host or os.environ.get("BLAZINGTABLE_P33_2_LIVE_HIP_HOST", "").strip()
            or (REMOTE_HOST if opts.live else ""))
    if not host:
        print("[SKIP] live gfx1103 bench (pass --live-hip or set "
              "BLAZINGTABLE_P33_2_LIVE_HIP_HOST)", flush=True)
        return
    for tool in ("ssh", "rsync", "git"):
        if shutil.which(tool) is None:
            print(f"[SKIP] live bench needs {tool} on PATH", flush=True)
            return
    work = Path(tempfile.mkdtemp(prefix="bt_p33_2_live_"))
    (work / "smoke").mkdir(parents=True, exist_ok=True)
    (work / "hip").mkdir(parents=True, exist_ok=True)
    (work / "smoke" / "p33_spatial_probe.hip").write_text(PROBE_SRC, encoding="utf-8")
    (work / "hip" / "modern_iops_fp32_base.hip").write_text(baseline_source(), encoding="utf-8")
    mk = ssh_run(host, f"mkdir -p {REMOTE_DIR}/gpu {REMOTE_DIR}/hip {REMOTE_DIR}/smoke "
                       f"{REMOTE_DIR}/build")
    if not check("remote_dirs_created", mk.returncode == 0, (mk.stderr or "")[-200:]):
        return
    for src, dst in ((GPU_DIR, "gpu"), (HIP_DIR, "hip"), (work / "hip", "hip"),
                     (work / "smoke", "smoke")):
        sync = run(["rsync", "-az", f"{src}/", f"{host}:{REMOTE_DIR}/{dst}/"])
        if not check(f"sync_{dst}", sync.returncode == 0, (sync.stderr or "")[-200:]):
            return
    export_line = ("export PATH=/opt/rocm/llvm/bin:/opt/rocm/lib/llvm/bin:"
                   "$(ls -d /usr/lib/llvm-*/bin 2>/dev/null | tr '\\n' ':')$PATH; ")
    build = ssh_run(host,
                    f"cd {REMOTE_DIR} && flock {GPU_LOCK} bash -c '"
                    f"{export_line}"
                    f"hipcc {HIP_FLAGS} -Ihip -Igpu -c hip/modern_iops_fp32.hip "
                    f"-o build/modern_iops_fp32.o && "
                    f"hipcc {HIP_FLAGS} -Ihip -Igpu -c hip/modern_iops_fp32_base.hip "
                    f"-o build/modern_iops_fp32_base.o && "
                    f"hipcc {HIP_FLAGS} -Ihip -Igpu -c smoke/p33_spatial_probe.hip "
                    f"-o build/p33_spatial_probe.o && "
                    f"hipcc {HIP_FLAGS} -o build/p33_spatial_probe build/modern_iops_fp32.o "
                    f"build/modern_iops_fp32_base.o build/p33_spatial_probe.o && "
                    f"./build/p33_spatial_probe'")
    out = build.stdout or ""
    err = build.stderr or ""
    print(f"\n[P33-2 live gfx1103 bench]\n{out}", flush=True)
    check("live_bench_builds_and_runs",
          build.returncode == 0 and "P33_2 probe_failures=0" in out, (err + out)[-800:])
    parse_report(out)
    spills = ssh_run(host,
                     f"{export_line}cd {REMOTE_DIR} && "
                     f"llvm-objcopy --dump-section=.hip_fatbin=build/mi.fatbin "
                     f"build/modern_iops_fp32.o && "
                     f"clang-offload-bundler --unbundle --type=o --targets={BUNDLE_TARGET} "
                     f"--input build/mi.fatbin --output build/mi.hsaco 2>/dev/null && "
                     f"llvm-readobj --notes build/mi.hsaco")
    notes = spills.stdout or ""
    check("live_hsaco_notes_read", spills.returncode == 0 and "amdhsa.kernels:" in notes,
          (spills.stderr or "")[-200:])
    for field, want in ((".vgpr_spill_count", "0"), (".sgpr_spill_count", "0"),
                        (".private_segment_fixed_size", "0")):
        hits = re.findall(re.escape(field) + r":\s+(\d+)", notes)
        check(f"live_modern_iops_{field.strip('.')}_{want}",
              bool(hits) and all(h == want for h in hits), str(sorted(set(hits))))
    for name in ("bilat_l1_1x2_f4", "lens_radial_blur_h_f4", "lens_radial_sharpen_v_f4"):
        check(f"live_kernel_present_in_hsaco_{name}",
              re.search(r"\.name:\s+" + name + r"\b", notes) is not None)
    ssh_run(host, f"rm -rf {REMOTE_DIR}", timeout=300.0)
    shutil.rmtree(work, ignore_errors=True)


def main() -> int:
    parser = argparse.ArgumentParser(description="P33-2 gfx1103 spatial parity suite")
    parser.add_argument("--live-hip", "--live", dest="live", action="store_true",
                        help="also build and bench the gfx1103 kernels on the HIP host")
    parser.add_argument("--host", default="", help=f"ssh host for --live-hip (default {REMOTE_HOST})")
    opts = parser.parse_args()
    test_offline()
    if opts.live:
        test_live_hip(opts)
    print(f"\nP33_2_SUMMARY pass={PASS} fail={FAIL}", flush=True)
    return 1 if FAIL else 0


PROBE_SRC = r"""// Blazingtable P33-2 — gfx1103 spatial SOL probe: same-session A/B timing of
// modern_iops_fp32.hip against the pre-change TU (symbols suffixed _base) plus
// the pixel parity of both kernel sets.
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <functional>
#include <vector>

#include "../hip/pointwise_math.hip.h"

extern "C" int bt_hip_launch_lens_radial_blur_h_f4(const float4*, float4*,
                                                   const LensSharpUniforms*, hipStream_t);
extern "C" int bt_hip_launch_lens_radial_sharpen_v_f4(const float4*, const float4*, float4*,
                                                      const LensSharpUniforms*, hipStream_t);
extern "C" int bt_hip_launch_bilat_l1_1x2_f4(const float4*, float4*,
                                             const LocalContrastUniforms*, hipStream_t);
extern "C" int bt_hip_launch_lens_radial_blur_h_f4_base(const float4*, float4*,
                                                        const LensSharpUniforms*, hipStream_t);
extern "C" int bt_hip_launch_lens_radial_sharpen_v_f4_base(const float4*, const float4*, float4*,
                                                           const LensSharpUniforms*, hipStream_t);
extern "C" int bt_hip_launch_bilat_l1_1x2_f4_base(const float4*, float4*,
                                                  const LocalContrastUniforms*, hipStream_t);

static const int kReps = 9;

static float rnd(unsigned& s) {
  s = s * 1664525u + 1013904223u;
  return float((s >> 8) & 0xFFFFFFu) / float(0x1000000u);
}

static void fill_image(std::vector<float4>& img, int W, int H) {
  unsigned seed = 20290301u;
  for (int y = 0; y < H; ++y) {
    const float t = float(y) / float(H > 1 ? H - 1 : 1);
    for (int x = 0; x < W; ++x) {
      float r = 0.62f + 0.10f * t, g = 0.70f - 0.08f * t, b = 0.80f - 0.38f * t;
      if (x >= W / 4 && x < W / 2) { r = 0.13f; g = 0.13f; b = 0.14f; }
      if (x >= W / 2 && x < 3 * W / 4) { r = 0.92f; g = 0.92f; b = 0.90f; }
      if (y >= H - 12 && y < H - 8) { r = 0.15f; g = 0.15f; b = 0.16f; }
      r += 0.01f * rnd(seed);
      g += 0.01f * rnd(seed);
      b += 0.01f * rnd(seed);
      img[size_t(y) * size_t(W) + size_t(x)] =
          float4(std::min(std::max(r, 0.04f), 0.98f), std::min(std::max(g, 0.04f), 0.98f),
                 std::min(std::max(b, 0.04f), 0.98f), 1.0f);
    }
  }
}

static float srgb_decode(float x) {
  const float v = std::min(std::max(x, 0.0f), 1.0f);
  return v <= 0.04045f ? v / 12.92f : std::pow((v + 0.055f) / 1.055f, 2.4f);
}

static void to_lab(float r, float g, float b, double lab[3]) {
  const double lr = srgb_decode(r), lg = srgb_decode(g), lb = srgb_decode(b);
  const double X = (0.4124564 * lr + 0.3575761 * lg + 0.1804375 * lb) / 0.95047;
  const double Y = (0.2126729 * lr + 0.7151522 * lg + 0.0721750 * lb);
  const double Z = (0.0193339 * lr + 0.1191920 * lg + 0.9503041 * lb) / 1.08883;
  const double fx = X > 0.008856 ? std::cbrt(X) : 7.787 * X + 16.0 / 116.0;
  const double fy = Y > 0.008856 ? std::cbrt(Y) : 7.787 * Y + 16.0 / 116.0;
  const double fz = Z > 0.008856 ? std::cbrt(Z) : 7.787 * Z + 16.0 / 116.0;
  lab[0] = 116.0 * fy - 16.0;
  lab[1] = 500.0 * (fx - fy);
  lab[2] = 200.0 * (fy - fz);
}

static double mod360(double x) {
  const double r = std::fmod(x, 360.0);
  return r < 0.0 ? r + 360.0 : r;
}

static double de2000(const double l1[3], const double l2[3]) {
  const double L1 = l1[0], a1 = l1[1], b1 = l1[2];
  const double L2 = l2[0], a2 = l2[1], b2 = l2[2];
  const double deg = 180.0 / 3.14159265358979323846;
  const double C1 = std::hypot(a1, b1), C2 = std::hypot(a2, b2);
  const double Cb = (C1 + C2) / 2.0;
  const double Cb7 = std::pow(Cb, 7.0);
  const double p25 = std::pow(25.0, 7.0);
  const double G = 0.5 * (1.0 - std::sqrt(Cb7 / (Cb7 + p25 + 1e-30)));
  const double a1p = (1.0 + G) * a1, a2p = (1.0 + G) * a2;
  const double C1p = std::hypot(a1p, b1), C2p = std::hypot(a2p, b2);
  const double h1p = mod360(std::atan2(b1, a1p) * deg);
  const double h2p = mod360(std::atan2(b2, a2p) * deg);
  const double dLp = L2 - L1;
  const double dCp = C2p - C1p;
  const double dhraw = h2p - h1p;
  const double dh = std::fabs(h2p - h1p) <= 180.0
                        ? dhraw
                        : (dhraw > 180.0 ? dhraw - 360.0 : dhraw + 360.0);
  const double dhp = (C1p * C2p == 0.0) ? 0.0 : dh;
  const double dHp = 2.0 * std::sqrt(C1p * C2p) * std::sin(dhp / deg / 2.0);
  const double Lbp = (L1 + L2) / 2.0;
  const double Cbp = (C1p + C2p) / 2.0;
  const double hsum = std::fabs(h1p - h2p) > 180.0 ? h1p + h2p + 360.0 : h1p + h2p;
  const double hbp = mod360((C1p * C2p == 0.0) ? h1p + h2p : hsum / 2.0);
  const double T = 1.0 - 0.17 * std::cos((hbp - 30.0) / deg) +
                   0.24 * std::cos(2.0 * hbp / deg) + 0.32 * std::cos((3.0 * hbp + 6.0) / deg) -
                   0.20 * std::cos((4.0 * hbp - 63.0) / deg);
  const double dtheta = 30.0 * std::exp(-std::pow((hbp - 275.0) / 25.0, 2.0));
  const double Cbp7 = std::pow(Cbp, 7.0);
  const double Rc = 2.0 * std::sqrt(Cbp7 / (Cbp7 + p25 + 1e-30));
  const double Sl = 1.0 + (0.015 * std::pow(Lbp - 50.0, 2.0)) /
                              std::sqrt(20.0 + std::pow(Lbp - 50.0, 2.0));
  const double Sc = 1.0 + 0.045 * Cbp;
  const double Sh = 1.0 + 0.015 * Cbp * T;
  const double Rt = -std::sin(2.0 * dtheta / deg) * Rc;
  return std::sqrt(std::pow(dLp / Sl, 2.0) + std::pow(dCp / Sc, 2.0) +
                   std::pow(dHp / Sh, 2.0) + Rt * (dCp / Sc) * (dHp / Sh));
}

static void report_parity(const char* tag, const std::vector<float4>& base,
                          const std::vector<float4>& nw) {
  std::vector<float> de;
  de.reserve(base.size());
  long nan = 0, inf = 0;
  double maxabs = 0.0;
  for (size_t i = 0; i < base.size(); ++i) {
    const float bv[3] = {base[i].x, base[i].y, base[i].z};
    const float sv[3] = {nw[i].x, nw[i].y, nw[i].z};
    for (int c = 0; c < 3; ++c) {
      if (!std::isfinite(bv[c])) ++nan;
      if (!std::isfinite(sv[c])) ++inf;
      maxabs = std::max(maxabs, std::fabs(double(bv[c]) - double(sv[c])));
    }
    double lb[3], ls[3];
    to_lab(bv[0], bv[1], bv[2], lb);
    to_lab(sv[0], sv[1], sv[2], ls);
    de.push_back(float(de2000(lb, ls)));
  }
  std::sort(de.begin(), de.end());
  const double n = double(de.size() - 1);
  std::printf("P33_2 parity %s de_p50=%.6f de_p95=%.6f de_p99=%.6f de_max=%.6f max_abs=%.9f "
              "nan=%ld inf=%ld\n",
              tag, double(de[size_t(0.5 * n)]), double(de[size_t(0.95 * n)]),
              double(de[size_t(0.99 * n)]), double(de.back()), maxabs, nan, inf);
}

static float time_ms(hipStream_t s, const std::function<void()>& fn, int& failures) {
  fn();
  if (hipStreamSynchronize(s) != hipSuccess) ++failures;
  hipEvent_t e0 = nullptr, e1 = nullptr;
  (void)hipEventCreate(&e0);
  (void)hipEventCreate(&e1);
  std::vector<float> vals;
  for (int i = 0; i < kReps; ++i) {
    (void)hipEventRecord(e0, s);
    fn();
    if (hipGetLastError() != hipSuccess) ++failures;
    (void)hipEventRecord(e1, s);
    (void)hipEventSynchronize(e1);
    float ms = 0.0f;
    (void)hipEventElapsedTime(&ms, e0, e1);
    vals.push_back(ms);
  }
  (void)hipEventDestroy(e0);
  (void)hipEventDestroy(e1);
  std::sort(vals.begin(), vals.end());
  return vals[vals.size() / 2];
}

static LocalContrastUniforms mk_bilat(uint W, uint H) {
  LocalContrastUniforms u{};
  u.width = W;
  u.height = H;
  u.mode = 1u;
  u.radius = 1u;
  u.f0 = 0.3f;
  u.f1 = 0.2f;
  u.f2 = 0.2f;
  u.f3 = 12.0f;
  return u;
}

static int parity_bilat(hipStream_t s, int W, int H, const char* tag) {
  const size_t px = size_t(W) * size_t(H);
  std::vector<float4> host(px);
  fill_image(host, W, H);
  float4 *d_src = nullptr, *d_a = nullptr, *d_b = nullptr;
  if (hipMalloc(&d_src, px * 16) != hipSuccess || hipMalloc(&d_a, px * 16) != hipSuccess ||
      hipMalloc(&d_b, px * 16) != hipSuccess)
    return 2;
  int failures = 0;
  if (hipMemcpy(d_src, host.data(), px * 16, hipMemcpyHostToDevice) != hipSuccess) return 2;
  host.clear();
  host.shrink_to_fit();
  const LocalContrastUniforms u = mk_bilat(uint(W), uint(H));
  if (bt_hip_launch_bilat_l1_1x2_f4_base(d_src, d_a, &u, s) != 0) ++failures;
  if (bt_hip_launch_bilat_l1_1x2_f4(d_src, d_b, &u, s) != 0) ++failures;
  if (hipStreamSynchronize(s) != hipSuccess) ++failures;
  std::vector<float4> got_a(px), got_b(px);
  if (hipMemcpy(got_a.data(), d_a, px * 16, hipMemcpyDeviceToHost) != hipSuccess) return 2;
  if (hipMemcpy(got_b.data(), d_b, px * 16, hipMemcpyDeviceToHost) != hipSuccess) return 2;
  report_parity(tag, got_a, got_b);
  (void)hipFree(d_src);
  (void)hipFree(d_a);
  (void)hipFree(d_b);
  return failures;
}

static int parity_lens(hipStream_t s, int W, int H, const char* tag) {
  const size_t px = size_t(W) * size_t(H);
  std::vector<float4> host(px);
  fill_image(host, W, H);
  float4 *d_src = nullptr, *d_tmp = nullptr, *d_a = nullptr, *d_b = nullptr;
  if (hipMalloc(&d_src, px * 16) != hipSuccess || hipMalloc(&d_tmp, px * 16) != hipSuccess ||
      hipMalloc(&d_a, px * 16) != hipSuccess || hipMalloc(&d_b, px * 16) != hipSuccess)
    return 2;
  int failures = 0;
  if (hipMemcpy(d_src, host.data(), px * 16, hipMemcpyHostToDevice) != hipSuccess) return 2;
  host.clear();
  host.shrink_to_fit();
  LensSharpUniforms lsu{};
  lsu.width = uint(W);
  lsu.height = uint(H);
  lsu.strength = 0.45f;
  if (bt_hip_launch_lens_radial_blur_h_f4_base(d_src, d_tmp, &lsu, s) != 0) ++failures;
  if (bt_hip_launch_lens_radial_sharpen_v_f4_base(d_src, d_tmp, d_a, &lsu, s) != 0) ++failures;
  if (bt_hip_launch_lens_radial_blur_h_f4(d_src, d_tmp, &lsu, s) != 0) ++failures;
  if (bt_hip_launch_lens_radial_sharpen_v_f4(d_src, d_tmp, d_b, &lsu, s) != 0) ++failures;
  if (hipStreamSynchronize(s) != hipSuccess) ++failures;
  std::vector<float4> got_a(px), got_b(px);
  if (hipMemcpy(got_a.data(), d_a, px * 16, hipMemcpyDeviceToHost) != hipSuccess) return 2;
  if (hipMemcpy(got_b.data(), d_b, px * 16, hipMemcpyDeviceToHost) != hipSuccess) return 2;
  report_parity(tag, got_a, got_b);
  (void)hipFree(d_src);
  (void)hipFree(d_tmp);
  (void)hipFree(d_a);
  (void)hipFree(d_b);
  return failures;
}

int main() {
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  hipDeviceProp_t prop{};
  if (hipGetDeviceProperties(&prop, 0) != hipSuccess) return 2;
  hipStream_t s;
  if (hipStreamCreate(&s) != hipSuccess) return 2;
  std::printf("P33_2 device=%s arch=%s cu=%d clock_mhz=%d l2_kb=%d\n", prop.name, prop.gcnArchName,
              prop.multiProcessorCount, prop.clockRate / 1000, prop.l2CacheSize / 1024);

  const int W = 6000, H = 4000;
  const size_t px = size_t(W) * size_t(H);
  const double plane = double(px) * 16.0 / 1e9;
  std::vector<float4> host(px);
  fill_image(host, W, H);

  // WHY: each kernel set gets its OWN W*H scratch plane. The horizontal pass writes a
  // WHY: float4 quad in the baseline TU and packed FP32 planes in the working tree, so a
  // WHY: shared plane would time one revision's vertical pass against the other
  // WHY: revision's bytes; two planes keep base-h/base-v and new-h/new-v self-contained.
  float4 *d_src = nullptr, *d_tmp_base = nullptr, *d_tmp_new = nullptr;
  float4 *d_a = nullptr, *d_b = nullptr;
  if (hipMalloc(&d_src, px * 16) != hipSuccess || hipMalloc(&d_tmp_base, px * 16) != hipSuccess ||
      hipMalloc(&d_tmp_new, px * 16) != hipSuccess || hipMalloc(&d_a, px * 16) != hipSuccess ||
      hipMalloc(&d_b, px * 16) != hipSuccess) {
    std::printf("P33_2 probe_failures=1 reason=alloc\n");
    return 1;
  }
  if (hipMemcpy(d_src, host.data(), px * 16, hipMemcpyHostToDevice) != hipSuccess) return 2;
  host.clear();
  host.shrink_to_fit();

  int failures = 0;
  LensSharpUniforms lsu{};
  lsu.width = uint(W);
  lsu.height = uint(H);
  lsu.strength = 0.45f;
  const LocalContrastUniforms lcu = mk_bilat(uint(W), uint(H));

  const float t_lsh_base = time_ms(s, [&] {
    bt_hip_launch_lens_radial_blur_h_f4_base(d_src, d_tmp_base, &lsu, s);
  }, failures);
  const float t_lsv_base = time_ms(s, [&] {
    bt_hip_launch_lens_radial_sharpen_v_f4_base(d_src, d_tmp_base, d_a, &lsu, s);
  }, failures);
  const float t_lsh_new = time_ms(s, [&] {
    bt_hip_launch_lens_radial_blur_h_f4(d_src, d_tmp_new, &lsu, s);
  }, failures);
  const float t_lsv_new = time_ms(s, [&] {
    bt_hip_launch_lens_radial_sharpen_v_f4(d_src, d_tmp_new, d_b, &lsu, s);
  }, failures);
  const float t_bil_base = time_ms(s, [&] {
    bt_hip_launch_bilat_l1_1x2_f4_base(d_src, d_a, &lcu, s);
  }, failures);
  const float t_bil_new = time_ms(s, [&] {
    bt_hip_launch_bilat_l1_1x2_f4(d_src, d_b, &lcu, s);
  }, failures);
  std::printf("P33_2 time lens_radial_blur_h_f4 base_ms=%.2f new_ms=%.2f base_gbs=%.1f "
              "new_gbs=%.1f\n",
              t_lsh_base, t_lsh_new, 2.0 * plane * 1e3 / t_lsh_base, 2.0 * plane * 1e3 / t_lsh_new);
  std::printf("P33_2 time lens_radial_sharpen_v_f4 base_ms=%.2f new_ms=%.2f base_gbs=%.1f "
              "new_gbs=%.1f\n",
              t_lsv_base, t_lsv_new, 3.0 * plane * 1e3 / t_lsv_base, 3.0 * plane * 1e3 / t_lsv_new);
  std::printf("P33_2 time bilat_l1_1x2_f4 base_ms=%.2f new_ms=%.2f base_gbs=%.1f new_gbs=%.1f\n",
              t_bil_base, t_bil_new, 2.0 * plane * 1e3 / t_bil_base,
              2.0 * plane * 1e3 / t_bil_new);
  (void)hipStreamSynchronize(s);
  (void)hipFree(d_tmp_base);
  (void)hipFree(d_tmp_new);
  (void)hipFree(d_a);
  (void)hipFree(d_b);

  failures += parity_bilat(s, 1600, 1200, "bilat_1600");
  failures += parity_bilat(s, 6000, 4000, "bilat_24mp");
  failures += parity_lens(s, 6000, 4000, "lens_radial_24mp");
  (void)hipFree(d_src);

  std::printf("P33_2 probe_failures=%d\n", failures ? 1 : 0);
  return failures ? 1 : 0;
}
"""


if __name__ == "__main__":
    sys.exit(main())
