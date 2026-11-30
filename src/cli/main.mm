#import "core/raw_loader.h"
#import "core/xmp_parser.h"
#import "metal/metal_engine.h"
#import "silicon/media_export.h"
#import <Foundation/Foundation.h>
#include <mach-o/dyld.h>
#include <chrono>
#include <cstdio>
#include <string>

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

#ifndef BLAZINGTABLE_VERSION
#define BLAZINGTABLE_VERSION "0.1.1"
#endif

static void print_usage(const char* prog) {
  std::fprintf(stderr,
               "blazingtable %s — Native Apple Silicon Metal 4 + ANE RAW processor\n"
               "usage: %s <raw> [sidecar.xmp] <out.(png|tif|heic|jpg)> "
               "[--fused=1|0] [--ane] [--p3] [--vp WxH]\n"
               "       %s --version | --help\n",
               BLAZINGTABLE_VERSION, prog, prog);
}

int main(int argc, char** argv) {
  const double t_boot = now_ms();
  @autoreleasepool {
    for (int i = 1; i < argc; ++i) {
      std::string a = argv[i];
      if (a == "--version" || a == "-v") {
        std::printf("blazingtable %s\n", BLAZINGTABLE_VERSION);
        return 0;
      }
      if (a == "--help" || a == "-h") {
        print_usage(argv[0]);
        return 0;
      }
    }
    if (argc < 3) {
      print_usage(argv[0]);
      return 1;
    }

    std::string raw_path, xmp_path, out_path;
    bool fused = true, ane = false, p3 = false;
    uint32_t vp_w = 0, vp_h = 0;

    std::vector<std::string> pos;
    for (int i = 1; i < argc; ++i) {
      std::string a = argv[i];
      if (a == "--fused=0") fused = false;
      else if (a == "--fused=1") fused = true;
      else if (a == "--ane") ane = true;
      else if (a == "--p3") p3 = true;
      else if (a == "--vp" && i + 1 < argc) {
        std::sscanf(argv[++i], "%ux%u", &vp_w, &vp_h);
      } else {
        pos.push_back(a);
      }
    }
    if (pos.size() == 2) {
      raw_path = pos[0];
      out_path = pos[1];
    } else if (pos.size() >= 3) {
      raw_path = pos[0];
      xmp_path = pos[1];
      out_path = pos[2];
    } else {
      std::fprintf(stderr, "missing raw/output paths\n");
      return 1;
    }

    bt::MetalEngine engine;
    std::string err;
    std::string lib_path = bt::resolve_metallib_path();
    if (!engine.init(lib_path, err)) {
      std::fprintf(stderr, "Metal init failed (%s): %s\n", lib_path.c_str(), err.c_str());
      return 2;
    }
    const double init_ms = now_ms() - t_boot;

    if (!engine.load_raw(raw_path, err)) {
      std::fprintf(stderr, "RAW load failed: %s\n", err.c_str());
      return 3;
    }

    bt::PipeState state;
    if (!xmp_path.empty()) {
      if (!bt::parse_darktable_xmp(xmp_path, state, err)) {
        std::fprintf(stderr, "XMP parse failed: %s\n", err.c_str());
        return 4;
      }
    }
    state.enable_fusion = fused;
    state.colorout.display_p3 = p3;
    if (ane) {
      state.ane.enabled = true;
      state.ane.ai_subject_mask = true;
    }

    const bt::ExportFormat fmt = bt::detect_export_format(out_path);
    const bool is16 = (fmt == bt::ExportFormat::PNG16 || fmt == bt::ExportFormat::TIFF16);

    bt::PipeStats stats;
    if (!engine.process(state, vp_w, vp_h, is16, stats, err)) {
      std::fprintf(stderr, "Metal process failed: %s\n", err.c_str());
      return 5;
    }

    double exp_ms = 0.0;
    if (!bt::export_image_media_engine(out_path, fmt, engine.output_pixels(),
                                         engine.output_width(), engine.output_height(),
                                         p3, 0.92f, exp_ms, err)) {
      std::fprintf(stderr, "Export failed: %s\n", err.c_str());
      return 6;
    }
    const double total_ms = now_ms() - t_boot;

    std::printf(
        "{\"init_ms\":%.2f,\"raw_load_ms\":%.2f,\"gpu_ms\":%.2f,\"pipe_wall_ms\":%.2f,"
        "\"ane_ms\":%.2f,\"export_ms\":%.2f,\"total_ms\":%.2f,"
        "\"width\":%u,\"height\":%u,\"dispatches\":%u,\"fused_ops\":%u,"
        "\"spatial_passes\":%u,\"mask_passes\":%u,\"cpu_islands\":%u,"
        "\"host_device_copies\":%u,\"used_fusion\":%s,\"used_ane\":%s,"
        "\"used_media_engine\":%s,\"peak_rss_mb\":%.1f}\n",
        init_ms, engine.raw_info().load_ms, stats.gpu_ms, stats.wall_ms,
        stats.ane_ms, exp_ms, total_ms,
        stats.out_width, stats.out_height, stats.dispatch_count, stats.fused_ops_count,
        stats.spatial_passes, stats.mask_passes, stats.cpu_islands,
        stats.host_device_copies, stats.used_fusion ? "true" : "false",
        stats.used_ane ? "true" : "false",
        (fmt == bt::ExportFormat::HEIF_HW || fmt == bt::ExportFormat::JPEG_HW) ? "true" : "false",
        stats.peak_rss_mb);
  }
  return 0;
}
