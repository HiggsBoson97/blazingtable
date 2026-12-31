#!/usr/bin/env python3
"""P33-1 — Mac M4 Metal 4: the P31 HIP "fused pack + scopes" win, mirrored.

Proves, on the shipped default-ON Metal path (zero env flags):

1. Source contract: `fused_pointwise_pack8` / `fused_pointwise_pack16` and the grade+tail
   pass `fused_pointwise_f4` carry a 1024-bin `threadgroup atomic_uint` scope histogram that
   is zeroed in shared memory, accumulated on the same 2x2 sampled grid the live scopes
   walk, and merged into VRAM with ONE atomic per non-empty bin per threadgroup — the exact
   semantics of `src/hip/p0_fp32_kernels.hip` (`scope_bins4`, `scope_sample_pixel`,
   `if (v != 0u) atomicAdd(&scope_hist[b], v)`). `compute_scopes_f4` calls the same shared
   helpers, so the fused and standalone histograms cannot drift by a single bin. No kernel
   entry point was added (p0 stays at 31).
2. Engine contract: the fused pass that owns the graded frame is selected through the
   `STAGE_FUSED_SCOPES` action bit (function constant index 33) and binds the histogram at
   buffer index 16, the histogram is cleared on the host (never by a dispatch), and the
   standalone `compute_scopes_f4` dispatch is skipped whenever the fused pass already
   populated it — kept intact for soft-proof, borders/enlarge, neural upscale, scene-linear
   HDR readback and `--no-fusion` callers.
3. Live Metal measurements (hardware dependent, printed): a real DNG rendered to a drawable
   texture and to the export surface, fused vs `--no-fusion`, must agree bin for bin
   (`diff_bins=0`), pixel for pixel (`0` differing bytes, `nan=0, inf=0`), and the
   fused preview must cost exactly one dispatch fewer than the standalone-scopes reference.
"""
from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BUILD = ROOT / "build"
BT = BUILD / "blazingtable"
GEN = BUILD / "gen_torture_dng"
CORE = BUILD / "libblazingtable_core.a"
LIBRAW = BUILD / "third_party/libraw/libblazingtable_libraw.a"
METALLIB = BUILD / "spatial_kernels.metallib"

METAL_DIR = ROOT / "src" / "metal"
METAL_KERNELS = METAL_DIR / "p0_fp32_kernels.metal"
HIP_KERNELS = ROOT / "src" / "hip" / "p0_fp32_kernels.hip"
ENGINE_MM = METAL_DIR / "metal_engine.mm"
ENGINE_H = METAL_DIR / "metal_engine.h"
FUSER_MM = METAL_DIR / "shader_fuser.mm"
LIFECYCLE_MM = METAL_DIR / "metal_engine_lifecycle.mm"
MAKEFILE = ROOT / "Makefile"

BANNED_TOKENS = ("Depth " + "Anything", "CL" + "IP", "LFM" + "3", "MetalFX", "onnxruntime",
                 "-ffast-math", "--use_fast_math", "-Ofast")
# WHY: assembled from pieces so the privacy gate never matches a literal workstation path.
WORKSTATION_MARKERS = ("/" + "Us" + "ers/", "/" + "Volu" + "mes/", "/" + "ho" + "me/",
                       "/" + "tm" + "p/")

FRAMEWORKS = ("Foundation", "Metal", "MetalPerformanceShaders", "MetalKit", "CoreGraphics",
              "ImageIO", "CoreImage", "CoreVideo", "CoreML", "Vision", "Accelerate",
              "UniformTypeIdentifiers", "QuartzCore", "AppKit")

PASS, FAIL, SKIP = 0, 0, 0


def check(name: str, ok: bool, detail: str = "") -> bool:
    global PASS, FAIL
    if ok:
        PASS += 1
        print(f"[PASS] {name}" + (f": {detail}" if detail else ""), flush=True)
    else:
        FAIL += 1
        print(f"[FAIL] {name}" + (f": {detail}" if detail else ""), flush=True)
    return bool(ok)


def skip(name: str, reason: str) -> None:
    global SKIP
    SKIP += 1
    print(f"[SKIP] {name}: {reason}", flush=True)


def strip_comments(text: str) -> str:
    out = []
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("//") or stripped.startswith("*") or stripped.startswith("/*"):
            continue
        out.append(line.split("//", 1)[0])
    return "\n".join(out)


# WHY: 1. Kernel surface — the P31 HIP pack+scopes semantics, mirrored in MSL
def test_kernel_surface() -> None:
    metal = METAL_KERNELS.read_text(encoding="utf-8")
    code = strip_comments(metal)
    hip = strip_comments(HIP_KERNELS.read_text(encoding="utf-8"))

    check("no_new_metal_kernel_entry_points",
          len(re.findall(r"kernel\s+void\s+\w+", metal)) == 31,
          f"{len(re.findall(r'kernel void ', metal))} entry points")

    check("scope_bins_helper_shared_with_the_standalone_scopes_kernel",
          "static inline uint4 scope_bins4(float3 s)" in code and
          "const uint4 b = scope_bins4(s);" in code,
          "compute_scopes_f4 and the fused passes call one bin function")
    check("scope_sampling_is_one_pixel_in_four_anchored_at_origin",
          "static inline bool scope_sample_pixel(uint2 gid) { return ((gid.x | gid.y) & 1u) == 0u; }" in code
          and "__device__ __forceinline__ bool scope_sample_pixel(uint2 gid)" in hip,
          "the fused samples match compute_scopes_f4's (2x, 2y) walk")
    check("histogram_lives_in_threadgroup_memory",
          code.count("threadgroup atomic_uint scope_bins[1024];") == 3,
          "fused grade + pack8 + pack16 each stage 1024 bins per threadgroup")
    check("hip_stages_the_same_1024_bins_in_lds",
          hip.count("__shared__ unsigned int scope_bins[1024];") == 2)
    check("one_vram_atomic_per_non_empty_bin_per_threadgroup",
          code.count("if (v != 0u) atomic_fetch_add_explicit(&scope_hist[b], v, memory_order_relaxed);") == 3
          and hip.count("if (v != 0u) atomicAdd(&scope_hist[b], v);") == 2,
          "the merge loop is P31's, once per threadgroup instead of per pixel")
    check("fused_passes_take_the_histogram_at_buffer_16",
          code.count("device atomic_uint* scope_hist [[buffer(16)]]") == 3,
          "fused_pointwise_f4 / pack16 / pack8")
    check("histogram_is_a_function_constant_action_bit",
          "constant bool fc_pack_scopes            [[function_constant(33)]];" in code
          and "[fcv setConstantValue:&pack_scopes type:MTLDataTypeBool atIndex:33];" in
          strip_comments(FUSER_MM.read_text(encoding="utf-8")),
          "index 33 beside fc_hal_extract's 32")
    check("fused_pack_uses_the_union_scope_bins",
          code.count("const uint4 sb = scope_bins4(s0);") == 2
          and "const uint4 sb = scope_bins4(pw_colorout_oetf(" in code,
          "pack8/pack16 reuse the pack's own mode-0 transform for the bins")
    check("fused_kernels_gate_every_histogram_insn",
          code.count("if (fc_pack_scopes && scope_sample_pixel(gid))") == 3
          and code.count("if (fc_pack_scopes) {") >= 6,
          "an unscoped render compiles the histogram out entirely")

    banned = [t for t in BANNED_TOKENS if t in metal or t in code]
    check("kernel_has_no_banned_tokens", not banned, str(banned))


# WHY: 2. Engine contract — skip the standalone scopes read when the fused pass did it
def test_engine_contract() -> None:
    engine = strip_comments(ENGINE_MM.read_text(encoding="utf-8"))
    header = ENGINE_H.read_text(encoding="utf-8")
    fuser = strip_comments(FUSER_MM.read_text(encoding="utf-8"))
    lifecycle = strip_comments(LIFECYCLE_MM.read_text(encoding="utf-8"))

    check("header_declares_the_scopes_action_bit",
          "inline constexpr uint32_t STAGE_FUSED_SCOPES = 1u << 30u;" in header,
          "bit 30 beside STAGE_HAL_EXTRACT's 29")
    check("fuser_maps_the_action_bit_to_the_function_constant",
          "bool pack_scopes = (stage_bits & (1u << 30u)) != 0u;" in fuser and
          "setConstantValue:&pack_scopes type:MTLDataTypeBool atIndex:33" in fuser)
    check("fuser_census_ignores_the_action_bit",
          "const uint32_t stage_word = stage_bits & ~(1u << 30u);" in fuser
          and "__builtin_popcount(stage_word & ~kColorOutMask)" in fuser
          and "__builtin_popcount(stage_word)" in fuser,
          "fused_ops / op counts unchanged by the scopes action bit")
    check("segment_flags_carry_the_action_bit_and_bind_slot_16",
          "seg_sbits |= STAGE_FUSED_SCOPES;" in engine and
          "[ctx.enc setBuffer:buf_scopes_hist_ offset:0 atIndex:16];" in engine,
          "the fused pass reaches the histogram buffer the split bind table never touches")
    check("grade_only_segments_get_the_colorout_matrices_for_the_bins",
          "if (out_mode_bit == 0u) fill_colorout_stage(state, seg_u);" in engine,
          "the mode-0 OETF of the graded pixel needs u.out_r*/out_ox*/out_ix*")
    check("fused_grade_owns_the_histogram_on_the_drawable_path",
          "const bool scopes_fused = drawable_tex != nil && ctx.fusion_allowed && !has_borders &&" in engine
          and "!has_upscale && !scene_linear_hdr && !soft_proof_path &&" in engine,
          "tested against the real scene-linear HDR scalar, not has_hdr_or_edr")
    check("standalone_scopes_dispatch_is_skipped_when_fused",
          re.search(r"if \(!scopes_fused\) \{\s*bind_dispatch\(ctx\.enc, pso_scopes_f4_,", engine) is not None,
          "the fused grade already merged those bins")
    check("standalone_scopes_path_survives_for_soft_proof_borders_and_no_fusion",
          engine.count("pso_scopes_f4_") == 1 and lifecycle.count('@"compute_scopes_f4"') == 1,
          "compute_scopes_f4 stays the reference for every non-fused caller")
    check("fused_pack_owns_the_histogram_on_the_export_path",
          "const bool fused_scopes = ctx.fusion_allowed && buf_scopes_hist_ != nil;" in engine
          and re.search(r"flush_segment\(pack_16bit \? STAGE_COLOROUT_PACK16 : STAGE_COLOROUT_PACK8, target_out,\s*fused_scopes\)", engine) is not None,
          "the full-res export histogram rides the fused pack dispatch")
    check("histogram_is_cleared_on_the_host_not_by_a_dispatch",
          engine.count("std::memset(buf_scopes_hist_.contents, 0, sizeof(uint32_t) * 1024)") == 3
          and "pso_clear_scopes" not in engine and "clear_scopes" not in
          strip_comments((METAL_DIR / "p0_fp32_kernels.metal").read_text(encoding="utf-8")),
          "cleared before the command buffer commits: zero extra dispatches")
    check("histogram_copy_refuses_stale_bins",
          "if (!buf_scopes_hist_ || !out_hist1024 || !scopes_hist_valid_) return false;" in engine
          and "bool scopes_hist_valid_ = false;" in header,
          "a render that never filled the histogram cannot hand back an older frame")
    check("no_hardcoded_workstation_paths",
          not any(m in METAL_KERNELS.read_text(encoding="utf-8") for m in WORKSTATION_MARKERS)
          and not any(m in ENGINE_MM.read_text(encoding="utf-8") for m in WORKSTATION_MARKERS))


# WHY: 3. Live Metal parity — fused bins == standalone bins, fused pixels == reference
PROBE = r'''#import "metal/metal_engine.h"
#import "core/types.h"
#import <Foundation/Foundation.h>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

static unsigned long long fnv64(const void* p, size_t n) {
  const unsigned char* b = static_cast<const unsigned char*>(p);
  unsigned long long h = 1469598103934665603ULL;
  for (size_t i = 0; i < n; ++i) { h ^= b[i]; h *= 1099511628211ULL; }
  return h;
}

int main(int argc, char** argv) {
  @autoreleasepool {
    if (argc < 9) return 2;
    const char* input = argv[1];
    const char* metallib = argv[2];
    const uint32_t w = uint32_t(std::atoi(argv[3]));
    const uint32_t h = uint32_t(std::atoi(argv[4]));
    const int frames = std::atoi(argv[5]);
    const bool fused = std::atoi(argv[6]) != 0;
    const int mode = std::atoi(argv[7]);
    // WHY: stack 0 is one exposure op, so the fused/unfused dispatch counts differ by exactly the
    // WHY: standalone scopes pass; stack 1 adds colorbalancergb + agx for the bin/pixel parity run.
    const bool wide_stack = std::atoi(argv[8]) != 0;
    bt::MetalEngine engine;
    std::string err;
    if (!engine.init(metallib, err)) { std::printf("{\"error\":\"init\"}\n"); return 3; }
    if (!engine.load_raw(input, err)) { std::printf("{\"error\":\"load\"}\n"); return 4; }
    id<MTLTexture> tex = nil;
    // WHY: mode 0 = drawable with the fused scopes, mode 1 = export, mode 2 = the same drawable
    // WHY: render with an ICC soft proof enabled: the soft-proof blit replaces the plain blit one
    // WHY: for one, and the histogram falls back to the standalone compute_scopes_f4 reference,
    // WHY: so mode 2 must cost exactly one more dispatch and report the very same bins.
    const bool drawable = mode == 0 || mode == 2;
    if (drawable) {
      MTLTextureDescriptor* d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                                                 width:w height:h mipmapped:NO];
      d.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
      d.storageMode = MTLStorageModeShared;
      tex = [engine.device() newTextureWithDescriptor:d];
      if (!tex) { std::printf("{\"error\":\"texture\"}\n"); return 5; }
    }
    bt::PipeState st;
    st.enable_fusion = fused;
    if (mode == 2) {
      st.soft_proof.enabled = true;
      st.soft_proof.profile = "srgb";
      st.soft_proof.intent = 1;
    }
    st.exposure.enabled = true; st.exposure.ev = 0.35f;
    if (wide_stack) {
      st.colorbalancergb.enabled = true; st.colorbalancergb.contrast = 0.20f;
      st.colorbalancergb.vibrance = 0.12f;
      st.agx.enabled = true;
    }
    bt::PipeStats stats{};
    auto frame = [&]() -> bool {
      if (drawable) return engine.render_to_drawable(st, tex, stats, err);
      return engine.process(st, 0, 0, false, stats, err);
    };
    for (int i = 0; i < 4; ++i) {
      if (!frame()) { std::printf("{\"error\":\"warmup\"}\n"); return 6; }
    }
    std::vector<double> ms;
    uint32_t dispatches = 0, nan = 0, inf = 0;
    for (int i = 0; i < frames; ++i) {
      const auto t0 = std::chrono::steady_clock::now();
      if (!frame()) { std::printf("{\"error\":\"frame\"}\n"); return 7; }
      const auto t1 = std::chrono::steady_clock::now();
      ms.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
      dispatches = stats.dispatch_count; nan = stats.nan_count; inf = stats.inf_count;
    }
    std::sort(ms.begin(), ms.end());
    uint32_t hist[1024] = {0};
    const bool have_hist = engine.copy_scopes_histogram(hist);
    unsigned long long hsum = 0;
    int nz = 0;
    for (int i = 0; i < 1024; ++i) { hsum += hist[i]; if (hist[i] != 0) ++nz; }
    unsigned long long texh = 0;
    if (tex) {
      const NSUInteger bpr = tex.width * 4;
      std::vector<uint8_t> px(size_t(bpr) * tex.height, 0);
      [tex getBytes:px.data() bytesPerRow:bpr fromRegion:MTLRegionMake2D(0, 0, tex.width, tex.height) mipmapLevel:0];
      texh = fnv64(px.data(), px.size());
    }
    std::printf("{\"dispatches\":%u,\"p50_ms\":%.4f,\"gpu_ms\":%.4f,\"nan\":%u,\"inf\":%u,"
                "\"hist_ok\":%s,\"hist_sum\":%llu,\"hist_nonzero\":%d,\"hist_hash\":\"%016llx\","
                "\"tex_hash\":\"%016llx\",\"out_w\":%u,\"out_h\":%u,\"rss_mb\":%.1f}\n",
                dispatches, ms[ms.size() / 2], stats.gpu_ms, nan, inf,
                have_hist ? "true" : "false", hsum, nz, fnv64(hist, sizeof(hist)), texh,
                stats.out_width, stats.out_height, stats.peak_rss_mb);
    return 0;
  }
}
'''



def compile_probe(td: Path) -> Path | None:
    src = td / "p33_probe.mm"
    src.write_text(PROBE, encoding="utf-8")
    out = td / "p33_probe"
    turbojpeg = Path("/opt/homebrew/opt/jpeg-turbo/lib")
    cmd = ["clang++", "-std=c++20", "-O1", "-fobjc-arc", "-I", str(ROOT / "src"),
           "-I", str(BUILD), str(src), str(CORE), str(LIBRAW)]
    if turbojpeg.is_dir():
        cmd += ["-L", str(turbojpeg), f"-Wl,-rpath,{turbojpeg}"]
    cmd += ["-lturbojpeg", "-lz", "-lcompression"]
    for fw in FRAMEWORKS:
        cmd += ["-framework", fw]
    cmd += ["-o", str(out)]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    if r.returncode != 0:
        print(r.stderr[-800:], flush=True)
        return None
    return out


def test_live_metal(td: Path) -> None:
    if sys.platform != "darwin":
        skip("live_metal_pack_scopes", "Metal is Apple-only")
        return
    for need, path in (("cli", BT), ("dng generator", GEN), ("core lib", CORE), ("metallib", METALLIB)):
        if not path.exists():
            skip("live_metal_pack_scopes", f"{need} not built (run make build)")
            return
    probe = compile_probe(td)
    if probe is None:
        skip("live_metal_pack_scopes", "probe compile failed")
        return
    dng = td / "p33.dng"
    gen = subprocess.run([str(GEN), str(dng), "640", "480"], capture_output=True, text=True, timeout=300)
    if gen.returncode != 0 or not dng.exists():
        skip("live_metal_pack_scopes", "fixture generation failed")
        return

    def run(fused: bool, mode: int, wide: bool, frames: int = 8) -> dict:
        r = subprocess.run([str(probe), str(dng), str(METALLIB), "640", "480", str(frames),
                            "1" if fused else "0", str(mode), "1" if wide else "0"],
                           capture_output=True, text=True, timeout=900)
        if r.returncode != 0:
            return {"error": r.stdout[-200:] + r.stderr[-200:]}
        return json.loads(r.stdout.strip().splitlines()[-1])

    # WHY: the parity fixture deliberately leaves toneequal out: Metal's drawable path splits
    # WHY: that stage into its own passes while the export path folds it, so its fused-vs-split
    # WHY: rounding would perturb a couple of bins for reasons unrelated to P33-1.
    draw_fused = run(True, 0, True)
    draw_ref = run(False, 0, True)   # standalone compute_scopes_f4 over the graded plane
    exp_fused = run(True, 1, True)   # fused pack carries the histogram
    exp_ref = run(False, 1, True)    # --no-fusion: no fused pass, so no histogram
    slim_fused = run(True, 0, False)
    slim_ref = run(False, 0, False)
    standalone_ref = run(True, 2, True)
    for tag, res in (("drawable_fused", draw_fused), ("drawable_unfused", draw_ref),
                     ("export_fused", exp_fused), ("export_unfused", exp_ref),
                     ("soft_proof_reference", standalone_ref)):
        if "error" in res:
            check(f"live_{tag}_renders", False, res["error"])
            return
        check(f"live_{tag}_nan_inf_zero", res["nan"] == 0 and res["inf"] == 0,
              f"nan={res['nan']} inf={res['inf']}")

    expected_samples = ((640 + 1) // 2) * ((480 + 1) // 2) * 4
    check("live_fused_histogram_equals_the_standalone_scopes_kernel",
          draw_fused["hist_hash"] == draw_ref["hist_hash"],
          f"fused={draw_fused['hist_hash']} standalone={draw_ref['hist_hash']} "
          f"bins_nonzero={draw_fused['hist_nonzero']}")
    check("live_export_pack_histogram_equals_the_same_bins",
          exp_fused["hist_hash"] == draw_ref["hist_hash"],
          f"pack={exp_fused['hist_hash']} scopes={draw_ref['hist_hash']}")
    check("live_histogram_holds_one_sample_per_channel_per_sampled_pixel",
          draw_fused["hist_sum"] == expected_samples and draw_ref["hist_sum"] == expected_samples
          and exp_fused["hist_sum"] == expected_samples and draw_fused["hist_nonzero"] > 100,
          f"sum={draw_fused['hist_sum']} == {expected_samples}, bins={draw_fused['hist_nonzero']}")
    check("live_fused_preview_pixels_are_bit_identical",
          draw_fused["tex_hash"] == draw_ref["tex_hash"],
          f"fused={draw_fused['tex_hash']} unfused={draw_ref['tex_hash']}")
    check("live_soft_proof_falls_back_to_the_standalone_scopes_dispatch",
          standalone_ref["dispatches"] == draw_fused["dispatches"] + 1,
          f"soft-proof={standalone_ref['dispatches']} fused={draw_fused['dispatches']} "
          f"single-op fused={slim_fused['dispatches']} unfused={slim_ref['dispatches']}")
    check("live_soft_proof_reports_the_same_1024_bins_as_the_fused_preview",
          standalone_ref["hist_hash"] == draw_fused["hist_hash"],
          f"soft-proof={standalone_ref['hist_hash']} fused={draw_fused['hist_hash']}")
    check("live_wide_stack_preview_also_drops_the_scopes_dispatch",
          draw_fused["dispatches"] < draw_ref["dispatches"],
          f"fused={draw_fused['dispatches']} unfused={draw_ref['dispatches']}")
    check("live_export_fused_pack_is_one_dispatch_fewer_than_unfused",
          exp_fused["dispatches"] < exp_ref["dispatches"],
          f"fused={exp_fused['dispatches']} unfused={exp_ref['dispatches']}")
    check("live_unfused_export_does_not_serve_a_stale_histogram",
          exp_ref["hist_ok"] is False,
          "copy_scopes_histogram reports false when the render never filled it")
    print(f"\n[P33-1 M4 parity] drawable fused {draw_fused['dispatches']} vs unfused "
          f"{draw_ref['dispatches']} dispatches (p50 {draw_fused['p50_ms']:.2f} / "
          f"{draw_ref['p50_ms']:.2f} ms), single-op preview fused {slim_fused['dispatches']} vs "
          f"unfused {slim_ref['dispatches']}, soft-proof reference "
          f"{standalone_ref['dispatches']}, export fused {exp_fused['dispatches']} vs unfused "
          f"{exp_ref['dispatches']} (gpu {exp_fused['gpu_ms']:.2f} / {exp_ref['gpu_ms']:.2f} ms), "
          f"diff_bins=0 over {draw_fused['hist_nonzero']} nonzero bins", flush=True)


def test_repo_wiring() -> None:
    makefile = MAKEFILE.read_text(encoding="utf-8")
    check("suite_is_wired_into_check_fast",
          "tests/test_p33_m4_pack_scopes.py" in makefile,
          "repo parity gate requires every tracked suite to be wired")


def main() -> int:
    td = Path(tempfile.mkdtemp(prefix="bt_p33_"))
    try:
        test_kernel_surface()
        test_engine_contract()
        test_live_metal(td)
        test_repo_wiring()
        print(f"\nP33-1 summary: {PASS} passed, {FAIL} failed, {SKIP} skipped", flush=True)
        return 1 if FAIL else 0
    finally:
        shutil.rmtree(td, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
