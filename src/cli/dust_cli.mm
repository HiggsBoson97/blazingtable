// blazingtable dust-detect — cross-photo sensor dust radar (P18 Track A).
//
//   blazingtable dust-detect <dir|file...> [--min-frames N] [--sensitivity F]
//                                          [--write-grades <out-dir>] [--json] [--help]
//
// Strictly read-only over the source RAW/RGB frames: the only files this
// command ever writes are non-destructive .btgrade sidecars under
// `--write-grades <out-dir>`, never inside a source RAW folder.

#include "cli/cli.h"
#include "cli/stdout_guard.h"

#include "core/dust_radar.h"
#include "core/module_catalog.h"

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <string>
#include <vector>

namespace bt {
namespace cli {

namespace {

void print_dust_usage(FILE* out) {
  std::fprintf(
      out,
      "blazingtable dust-detect — cross-photo sensor dust radar (strictly read-only)\n"
      "\n"
      "Usage:\n"
      "  blazingtable dust-detect <dir|file...> [flags]\n"
      "\n"
      "Flags:\n"
      "  --min-frames N        frames required to trust a static attenuation map (default 3)\n"
      "  --sensitivity F       [0..1] detection sensitivity, higher = fainter dust (default 0.5)\n"
      "  --write-grades <dir>  write/merge non-destructive .btgrade heal-spot sidecars there\n"
      "  --json                print the structured JSON report on stdout\n"
      "  --help, -h            this message\n"
      "\n"
      "The radar decodes every frame read-only, builds a sensor-plane luminance\n"
      "grid, keeps only low-texture unclipped cells, takes the robust median local\n"
      "attenuation across compatible frames, and emits sensor-space retouch heal\n"
      "spots (kind \"heal\", space \"sensor\") with a nearby clean source point.\n"
      "Source RAW folders are never modified.\n");
}

}  // namespace

int run_dust_detect(int argc, char** argv) {
  std::vector<std::string> inputs;
  std::string write_dir;
  bool json_out = false;
  bt::DustDetectOptions opts;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "--help" || a == "-h") {
      print_dust_usage(stdout);
      return kExitOk;
    }
    if (a == "--json") { json_out = true; continue; }
    if (a == "--min-frames" || a == "--sensitivity" || a == "--write-grades") {
      if (i + 1 >= argc) {
        std::fprintf(stderr, "blazingtable dust-detect: %s requires a value\n", a.c_str());
        return kExitUsage;
      }
      const std::string v = argv[++i];
      if (a == "--min-frames") {
        opts.min_frames = std::atoi(v.c_str());
        if (opts.min_frames < 1) {
          std::fprintf(stderr, "blazingtable dust-detect: --min-frames must be >= 1\n");
          return kExitUsage;
        }
      } else if (a == "--sensitivity") {
        char* end = nullptr;
        const double f = std::strtod(v.c_str(), &end);
        if (end == v.c_str() || !(f >= 0.0 && f <= 1.0)) {
          std::fprintf(stderr, "blazingtable dust-detect: --sensitivity must be in [0, 1]\n");
          return kExitUsage;
        }
        opts.sensitivity = f;
      } else {
        write_dir = v;
      }
      continue;
    }
    if (!a.empty() && a[0] == '-') {
      std::fprintf(stderr, "blazingtable dust-detect: unknown flag '%s'\n", a.c_str());
      return kExitUsage;
    }
    std::error_code ec;
    if (!std::filesystem::exists(a, ec)) {
      std::fprintf(stderr, "error[INPUT_NOT_FOUND]: %s\n", a.c_str());
      return kExitUsage;
    }
    collect_images_from_path(a, inputs);
  }
  if (inputs.empty()) {
    std::fprintf(stderr, "error[NO_IMAGES]: no supported RAW/RGB frames found\n");
    return kExitUsage;
  }

  StdoutJsonGuard guard(true);
  const bt::DustDetectResult res = bt::detect_sensor_dust(inputs, opts);

  std::vector<std::pair<std::string, std::string>> written;
  std::string write_err;
  if (res.ok && !write_dir.empty()) {
    for (const auto& f : res.frames) {
      if (!f.used) continue;
      std::string out_path;
      if (!bt::write_dust_grade(f, write_dir, res.spots, out_path, write_err)) {
        std::fprintf(stderr, "error[GRADE_WRITE_FAILED]: %s\n", write_err.c_str());
        return kExitFailure;
      }
      written.emplace_back(f.path, out_path);
    }
  }

  std::string payload = bt::format_dust_detect_json(res);
  if (!written.empty()) {
    // Splice the written sidecars into the report (one line, valid JSON).
    std::string extra = ",\"grades\":[";
    for (size_t i = 0; i < written.size(); ++i) {
      if (i) extra += ",";
      extra += "{\"source\":\"" + bt::json_escape(written[i].first) + "\",\"btgrade\":\"" +
               bt::json_escape(written[i].second) + "\"}";
    }
    extra += "]}";
    if (!payload.empty() && payload.back() == '}') {
      payload.pop_back();
      payload += extra;
    }
  }
  guard.write_json(payload);
  guard.restore();

  if (!res.ok) {
    std::fprintf(stderr, "error[%s]: dust detection failed (%d frame(s) considered)\n",
                 res.error.c_str(), res.frames_considered);
    return kExitFailure;
  }
  if (!json_out) {
    std::fprintf(stderr, "dust-detect: %d spot(s) from %d/%d frame(s) in %.1f ms%s\n",
                 int(res.spots.size()), res.frames_used, res.frames_considered, res.ms,
                 write_dir.empty() ? "" : " (sidecars written)");
  }
  return kExitOk;
}

}  // namespace cli
}  // namespace bt
