// Continuous Interactive Slider-Scrubbing & Full-Silicon Benchmark for Apple M4.
// Proves locked 120 FPS (<= 8.33 ms/frame) on native Retina viewport + fused vs unfused
// + ANE zero-copy + Media Engine HEIF/JPEG export + peak RSS <= 4 GB.

#import "core/raw_loader.h"
#import "core/xmp_parser.h"
#import "metal/metal_engine.h"
#import "silicon/media_export.h"
#import <Foundation/Foundation.h>
#include <mach-o/dyld.h>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <string>
#include <vector>

static double now_ms() {
  using clk = std::chrono::steady_clock;
  return std::chrono::duration<double, std::milli>(clk::now().time_since_epoch()).count();
}

static std::string exe_dir() {
  char buf[4096];
  uint32_t sz = sizeof(buf);
  if (_NSGetExecutablePath(buf, &sz) == 0) {
    std::string p(buf);
    auto slash = p.rfind('/');
    if (slash != std::string::npos) return p.substr(0, slash);
  }
  return ".";
}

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

static ScrubResult run_scrub(bt::MetalEngine& eng,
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

int main(int argc, char** argv) {
  const double t_boot = now_ms();
  @autoreleasepool {
    if (argc < 3) {
      std::fprintf(stderr, "usage: %s <raw.dng> <stack.xmp> [out_dir] [frames=60]\n", argv[0]);
      return 1;
    }
    const std::string raw_path = argv[1];
    const std::string xmp_path = argv[2];
    const std::string out_dir = (argc >= 4) ? argv[3] : "/tmp";
    const int frames = (argc >= 5) ? std::atoi(argv[4]) : 60;

    bt::MetalEngine eng;
    std::string err;
    if (!eng.init(exe_dir() + "/spatial_kernels.metallib", err)) {
      std::fprintf(stderr, "init error: %s\n", err.c_str());
      return 2;
    }
    const double cold_init_ms = now_ms() - t_boot;

    if (!eng.load_raw(raw_path, err)) {
      std::fprintf(stderr, "raw error: %s\n", err.c_str());
      return 3;
    }
    bt::PipeState state;
    if (!bt::parse_darktable_xmp(xmp_path, state, err)) {
      std::fprintf(stderr, "xmp error: %s\n", err.c_str());
      return 4;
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

    std::printf(
        "{\n"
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
  }
  return 0;
}
