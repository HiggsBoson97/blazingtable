// blazingtable bench — interactive scrub + whole-SoC roofline benchmark.
//
//   blazingtable bench <input> [<grade.btgrade>] [--frames N] [--out-dir DIR] [--json]
//
// Measures the real interactive path (slider scrubbing at 2560x1600 and 4K
// Retina, fused vs unfused), the full-resolution export path, the ANE subject
// mask stage and the Media Engine exporters. Every number is measured on the
// same workload and the same machine, so a regression is visible immediately.

#include "cli/cli.h"
#include "cli/stdout_guard.h"

#include "core/btgrade_codec.h"
#include "core/raw_loader.h"
#include "silicon/media_export.h"

// WHY: macOS benchmarks the Apple Silicon Metal 4 path. Every other host measures the same
// WHY: stages through bt::HipEngine behind the identical bt::ComputeEngine contract, so the
// WHY: report shape and the honest per-stage numbers are the same on both.
#if defined(__APPLE__)
#include "metal/metal_engine.h"
#import <Foundation/Foundation.h>
#else
#include "hip/hip_engine.h"
#include "platform/platform_compat.h"
#endif

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <string>
#include <vector>

struct ScrubResult {
  double first_frame_ms = 0;
  double p50_ms = 0;
  double p95_ms = 0;
  double p99_ms = 0;
  double fps_p50 = 0;
  double fps_p99 = 0;
  uint32_t dispatches = 0;
  uint32_t fused_ops = 0;
  uint32_t mask_passes = 0;
  uint32_t cpu_islands = 0;
  double peak_rss_mb = 0;
};

static ScrubResult run_scrub(bt::cli::CliEngine& eng,
                             bt::PipeState state,
                             uint32_t vp_w,
                             uint32_t vp_h,
                             int frames,
                             bool fused) {
  state.enable_fusion = fused;
  eng.invalidate_demosaic_cache();
  std::string err;
  bt::PipeStats st;

  // Frame 0: cold demosaic + first full pipe compile
  eng.process(state, vp_w, vp_h, false, st, err);
  ScrubResult r;
  r.first_frame_ms = st.wall_ms;

  // Warmup 3 frames
  for (int i = 0; i < 3; ++i) {
    state.exposure.ev += 0.05f;
    eng.process(state, vp_w, vp_h, false, st, err);
  }

  // Continuous slider scrubbing (mutates exposure, colorbalancergb, filmic, mask opacity every frame!)
  std::vector<double> times;
  times.reserve(frames);
  for (int i = 0; i < frames; ++i) {
    float t = float(i) / float(std::max(frames - 1, 1));
    state.exposure.ev = -0.5f + 1.5f * t;
    state.colorbalancergb.contrast = -0.1f + 0.35f * t;
    state.colorbalancergb.vibrance = 0.2f * t;
    state.filmicrgb.contrast = 1.1f + 0.4f * t;
    if (state.colorbalancergb.mask.enabled) state.colorbalancergb.mask.opacity = 0.3f + 0.7f * t;
    eng.process(state, vp_w, vp_h, false, st, err);
    times.push_back(st.wall_ms);
    r.dispatches = st.dispatch_count;
    r.fused_ops = st.fused_ops_count;
    r.mask_passes = st.mask_passes;
    r.cpu_islands = st.cpu_islands;
    r.peak_rss_mb = std::max(r.peak_rss_mb, st.peak_rss_mb);
  }
  std::sort(times.begin(), times.end());
  r.p50_ms = times[times.size() / 2];
  r.p95_ms = times[size_t(double(times.size() - 1) * 0.95)];
  r.p99_ms = times[size_t(double(times.size() - 1) * 0.99)];
  r.fps_p50 = 1000.0 / std::max(r.p50_ms, 0.001);
  r.fps_p99 = 1000.0 / std::max(r.p99_ms, 0.001);
  return r;
}

namespace bt {
namespace cli {

namespace {

void bench_usage(FILE* out) {
  std::fprintf(
      out,
      "blazingtable bench %s — interactive scrub + roofline benchmark\n"
      "\n"
      "Usage: blazingtable bench <input> [<grade.btgrade>] [flags]\n"
      "\n"
      "Flags:\n"
      "  --frames N      Scrub frames per viewport (default 60)\n"
      "  --out-dir DIR   Where the benchmark exports land (default: the temp dir)\n"
      "  --json          Emit only the JSON report (default: JSON + a summary line)\n"
      "  --version, --help\n"
      "\n"
      "Reports: cold init, decode, 2560x1600 and 4K Retina scrub p50/p95/p99 FPS,\n"
      "fused vs unfused dispatch counts, full-res GPU/wall time, ANE mask time,\n"
      "Media Engine HEIC/JPEG export time and peak RSS.\n",
      BLAZINGTABLE_VERSION);
}

}  // namespace

int run_bench(int argc, char** argv) {
  BT_CLI_SCOPE {
    std::string raw_path;
    std::string grade_path;
    std::string out_dir = std::filesystem::temp_directory_path().string();
    int frames = 60;
    bool json_only = false;

    for (int i = 1; i < argc; ++i) {
      const std::string a = argv[i];
      auto next = [&](const char* what) -> const char* {
        if (i + 1 >= argc) {
          std::fprintf(stderr, "blazingtable bench: %s requires a value\n", what);
          std::exit(kExitUsage);
        }
        return argv[++i];
      };
      if (a == "--help" || a == "-h") { bench_usage(stdout); return kExitOk; }
      if (a == "--version" || a == "-V") {
#if defined(__APPLE__)
        std::printf("%s %s (bench)\n", kBinaryName, BLAZINGTABLE_VERSION);
#else
        std::printf("%s %s (bench, %s compute, %s decide)\n", kBinaryName, BLAZINGTABLE_VERSION,
                    kComputeBackendName, kDecisionBackendName);
#endif
        return kExitOk;
      }
      if (a == "--frames") { frames = std::max(1, std::atoi(next("--frames"))); continue; }
      if (a == "--out-dir") { out_dir = next("--out-dir"); continue; }
      if (a == "--json") { json_only = true; continue; }
      if (!a.empty() && a[0] == '-') {
        std::fprintf(stderr, "blazingtable bench: unknown flag '%s'\n", a.c_str());
        return kExitUsage;
      }
      if (raw_path.empty()) raw_path = a;
      else if (grade_path.empty()) grade_path = a;
      else {
        std::fprintf(stderr, "blazingtable bench: unexpected extra argument '%s'\n", a.c_str());
        return kExitUsage;
      }
    }
    if (raw_path.empty()) {
      bench_usage(stderr);
      return kExitUsage;
    }
    if (grade_path.empty()) {
      const std::string cand = raw_path + kBtGradeExtension;
      if (std::filesystem::exists(cand)) grade_path = cand;
    }

    const double t_boot = now_ms();
    StdoutJsonGuard json_guard(json_only);

    bt::cli::CliEngine eng;
    std::string err;
    if (!cli_engine_init(eng, err)) {
      std::fprintf(stderr, "error[%s]: %s\n", kEngineInitFailedCode, err.c_str());
      return kExitBackendUnavailable;
    }
    const double cold_init_ms = now_ms() - t_boot;

    if (!eng.load_raw(raw_path, err)) {
      std::fprintf(stderr, "error[IMAGE_LOAD_FAILED] %s: %s\n", raw_path.c_str(), err.c_str());
      return kExitFailure;
    }

    bt::PipeState state;
    if (!grade_path.empty()) {
      bt::BtGradeMeta gmeta;
      if (!bt::load_btgrade_file(grade_path, nullptr, state, gmeta, err)) {
        std::fprintf(stderr, "error[GRADE_REJECTED] %s: %s\n", grade_path.c_str(), err.c_str());
        return kExitGradeRejected;
      }
    }

    // 1. Interactive 4K Retina (3840x2160) Fused vs Unfused
    auto vp4k_fused = run_scrub(eng, state, 3840, 2160, frames, true);
    auto vp4k_unfused = run_scrub(eng, state, 3840, 2160, 20, false);

    // 2. Native MacBook Retina (2560x1600) Fused
    auto vp_mbp_fused = run_scrub(eng, state, 2560, 1600, frames, true);

    // 3. Full-Res (100% sensor) Fused vs Unfused + ANE + Media Engine Export
    eng.invalidate_demosaic_cache();
    state.enable_fusion = true;
    bt::PipeStats full_st;
    eng.process(state, 0, 0, false, full_st, err);

    double heic_ms = 0.0, jpg_ms = 0.0;
    bt::export_image_media_engine(out_dir + "/m4_out.heic", bt::ExportFormat::HEIF_HW,
                                    eng.output_pixels(), eng.output_width(), eng.output_height(),
                                    true, 0.90f, heic_ms, err);
    bt::export_image_media_engine(out_dir + "/m4_out.jpg", bt::ExportFormat::JPEG_HW,
                                    eng.output_pixels(), eng.output_width(), eng.output_height(),
                                    false, 0.92f, jpg_ms, err);

    // 4. ANE CoreML Subject Mask (Zero-copy IOSurface -> Metal Texture)
    bt::PipeState ane_state = state;
    ane_state.ane.enabled = true;
    ane_state.ane.ai_subject_mask = true;
    bt::PipeStats ane_st;
    eng.process(ane_state, 2560, 1600, false, ane_st, err);

    // 5. Media Engine Lighttable Culling Preview speed
    bt::PreviewThumb thumb;
    double cull_ms = 0.0;
    if (bt::extract_embedded_preview(raw_path, 512, thumb)) cull_ms = thumb.ms;

    json_guard.restore();
    std::printf(
        "{\n"
#if !defined(__APPLE__)
        "  \"compute_backend\": \"%s\", \"decide_backend\": \"%s\",\n"
#endif
        "  \"cold_init_ms\": %.2f,\n"
        "  \"raw_load_ms\": %.2f,\n"
        "  \"cold_to_first_frame_ms\": %.2f,\n"
        "  \"retina_2560_fused\": {\"first_ms\": %.2f, \"p50_ms\": %.2f, \"p95_ms\": %.2f, \"p99_ms\": %.2f, \"fps_p50\": %.1f, \"fps_p99\": %.1f, \"dispatches\": %u, \"fused_ops\": %u, \"mask_passes\": %u, \"cpu_islands\": %u},\n"
        "  \"retina_4k_fused\": {\"first_ms\": %.2f, \"p50_ms\": %.2f, \"p95_ms\": %.2f, \"p99_ms\": %.2f, \"fps_p50\": %.1f, \"fps_p99\": %.1f, \"dispatches\": %u, \"fused_ops\": %u, \"mask_passes\": %u, \"cpu_islands\": %u},\n"
        "  \"retina_4k_unfused\": {\"p50_ms\": %.2f, \"p99_ms\": %.2f, \"dispatches\": %u},\n"
        "  \"full_res_fused\": {\"width\": %u, \"height\": %u, \"gpu_ms\": %.2f, \"wall_ms\": %.2f, \"dispatches\": %u, \"fused_ops\": %u, \"cpu_islands\": %u, \"host_device_copies\": %u},\n"
        "  \"media_engine\": {\"heif_export_ms\": %.2f, \"jpeg_export_ms\": %.2f, \"cull_preview_ms\": %.2f},\n"
        "  \"ane_coreml\": {\"used_ane\": %s, \"ane_ms\": %.2f, \"frame_with_ane_ms\": %.2f},\n"
        "  \"peak_rss_mb\": %.1f\n"
        "}\n",
#if !defined(__APPLE__)
        kComputeBackendName, kDecisionBackendName,
#endif
        cold_init_ms, eng.raw_info().load_ms,
        cold_init_ms + eng.raw_info().load_ms + vp_mbp_fused.first_frame_ms,
        vp_mbp_fused.first_frame_ms, vp_mbp_fused.p50_ms, vp_mbp_fused.p95_ms, vp_mbp_fused.p99_ms,
        vp_mbp_fused.fps_p50, vp_mbp_fused.fps_p99, vp_mbp_fused.dispatches, vp_mbp_fused.fused_ops,
        vp_mbp_fused.mask_passes, vp_mbp_fused.cpu_islands,
        vp4k_fused.first_frame_ms, vp4k_fused.p50_ms, vp4k_fused.p95_ms, vp4k_fused.p99_ms,
        vp4k_fused.fps_p50, vp4k_fused.fps_p99, vp4k_fused.dispatches, vp4k_fused.fused_ops,
        vp4k_fused.mask_passes, vp4k_fused.cpu_islands,
        vp4k_unfused.p50_ms, vp4k_unfused.p99_ms, vp4k_unfused.dispatches,
        full_st.out_width, full_st.out_height, full_st.gpu_ms, full_st.wall_ms,
        full_st.dispatch_count, full_st.fused_ops_count, full_st.cpu_islands, full_st.host_device_copies,
        heic_ms, jpg_ms, cull_ms,
        ane_st.used_ane ? "true" : "false", ane_st.ane_ms, ane_st.wall_ms,
        std::max(vp4k_fused.peak_rss_mb, full_st.peak_rss_mb));
    if (!json_only) {
      std::fprintf(stderr,
                   "4K Retina scrub: %.1f fps p50 / %.1f fps p99; full-res export: %.1f ms; peak RSS %.0f MB\n",
                   vp4k_fused.fps_p50, vp4k_fused.fps_p99, full_st.wall_ms,
                   std::max(vp4k_fused.peak_rss_mb, full_st.peak_rss_mb));
    }
    return kExitOk;
  }
}

}  // namespace cli
}  // namespace bt

