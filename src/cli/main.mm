#import "core/daemon.h"
#import "core/lut_style_loader.h"
#import "core/scene_intel.h"
#import "core/raw_loader.h"
#import "core/xmp_codec.h"
#import "core/xmp_parser.h"
#import "metal/metal_engine.h"
#import "silicon/ane_engine.h"
#import "silicon/media_export.h"
#import <Foundation/Foundation.h>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <set>
#include <sstream>
#include <string>
#include <vector>

#ifndef BLAZINGTABLE_VERSION
#define BLAZINGTABLE_VERSION "0.7.1"
#endif

namespace {

static double now_ms() {
  using clk = std::chrono::steady_clock;
  return std::chrono::duration<double, std::milli>(clk::now().time_since_epoch()).count();
}

static bool parse_bool_str(const std::string& s, bool def = true) {
  std::string l = s;
  std::transform(l.begin(), l.end(), l.begin(), ::tolower);
  if (l == "1" || l == "true" || l == "yes" || l == "on") return true;
  if (l == "0" || l == "false" || l == "no" || l == "off") return false;
  return def;
}

static bool read_file_all(const std::string& path, std::string& out, std::string& err) {
  std::ifstream ifs(path);
  if (!ifs) { err = "Cannot open file: " + path; return false; }
  std::ostringstream ss;
  ss << ifs.rdbuf();
  out = ss.str();
  return true;
}

static bool is_supported_image_ext(const std::filesystem::path& p) {
  std::string e = p.extension().string();
  std::transform(e.begin(), e.end(), e.begin(), ::tolower);
  static const std::set<std::string> kExts = {
      ".arw", ".dng", ".cr2", ".cr3", ".nef", ".raf", ".orf", ".rw2", ".pef", ".srw",
      ".jpg", ".jpeg", ".png", ".tif", ".tiff", ".heic", ".heif", ".webp"
  };
  return kExts.count(e) > 0;
}

static void collect_images_from_path(const std::string& p_str, std::vector<std::string>& out) {
  namespace fs = std::filesystem;
  fs::path p(p_str);
  std::error_code ec;
  if (fs::is_directory(p, ec)) {
    std::vector<std::string> dir_imgs;
    for (const auto& entry : fs::directory_iterator(p, ec)) {
      if (entry.is_regular_file(ec) && is_supported_image_ext(entry.path())) {
        dir_imgs.push_back(entry.path().string());
      }
    }
    std::sort(dir_imgs.begin(), dir_imgs.end());
    out.insert(out.end(), dir_imgs.begin(), dir_imgs.end());
  } else {
    out.push_back(p_str);
  }
}

static void print_help_subtopic(const std::string& topic) {
  if (topic == "icc-type") {
    std::printf(
        "Supported --icc-type values (darktable-cli compatible):\n"
        "  NONE        Use image/XMP colorout profile (default: SRGB)\n"
        "  SRGB        sRGB (IEC 61966-2-1)\n"
        "  DISPLAYP3   Apple Display P3\n"
        "  ADOBERGB    Adobe RGB (1998)\n"
        "  LIN_REC2020 Linear / Rec.2020\n"
        "  REC2020     ITU-R BT.2020\n");
  } else if (topic == "icc-intent") {
    std::printf(
        "Supported --icc-intent values (darktable-cli compatible):\n"
        "  PERCEPTUAL\n"
        "  RELATIVE_COLORIMETRIC\n"
        "  SATURATION\n"
        "  ABSOLUTE_COLORIMETRIC\n"
        "  LAST\n");
  } else {
    std::printf("Unknown help topic '%s'. Try --help icc-type or --help icc-intent.\n", topic.c_str());
  }
}

static void print_usage() {
  std::fprintf(stderr,
               "blazingtable-cli %s — Drop-In Apple Silicon Metal 4 FP32 darktable-cli Replacement\n\n"
               "Usage:\n"
               "  blazingtable-cli [IMAGE_FILE | IMAGE_FOLDER] [XMP_FILE] OUTPUT_FILE|OUTPUT_DIR [options] [--core <core-opts>]\n"
               "  blazingtable-cli --import <file|dir> [--import ...] <output_dir> [--out-ext jpg|png|tif|heic]\n"
               "  blazingtable-cli --dump-xmp-json <sidecar.xmp> | --validate <file> | --print-schema | --list-ai-models\n\n"
               "Standard darktable-cli Compatible Flags (100%% Drop-In):\n"
               "  --width <px>, --height <px>    Max output bounding box (0 = full res)\n"
               "  --hq <0|1|false|true>          High-quality FP32 pipeline (default: true)\n"
               "  --upscale <0|1|false|true>     Allow upscaling above source size (default: false)\n"
               "  --apply-custom-presets <bool>  Disable/enable custom presets\n"
               "  --export_masks <0|1|bool>      Export every active module mask as 16-bit PNG\n"
               "  --style <name|path.dtstyle>    Apply darktable XML .dtstyle\n"
               "  --style-overwrite              Replace history instead of appending style\n"
               "  --import <file|dir>            Add input image or directory (repeatable)\n"
               "  --out-ext <ext>                Output extension when exporting to a directory\n"
               "  --icc-type <type>              SRGB | DISPLAYP3 | ADOBERGB | REC2020 | NONE\n"
               "  --icc-file <path.icc>          Custom ICC profile via native Apple ColorSync\n"
               "  --icc-intent <intent>          PERCEPTUAL | RELATIVE_COLORIMETRIC | SATURATION | ABSOLUTE_COLORIMETRIC\n"
               "  --bpp <bpp>                    Accepted for compatibility (use --conf png/bpp=16)\n"
               "  --library <path>               Accepted (isolated; never touches darktable DB)\n"
               "  --core --conf <key=value>      Configure jpeg/quality, png/bpp, tiff/bpp, rasterfile/root\n"
               "  --verbose, --version, --help [icc-type|icc-intent]\n\n"
               "Native Blazingtable Agent, Compiler, Warm Session & Apple Silicon AI Flags:\n"
               "  --edit-json <spec.json>, --dump-xmp-json <xmp>, --validate <file>, --print-schema\n"
               "  --session <name>               Route render through warm blazingtabled (<=5ms loop)\n"
               "  --live-push                    Push edit live into Desktop/daemon session at 120Hz\n"
               "  --no-disk-write                Skip disk export in --session mode (warm GPU probe)\n"
               "  --daemon-stop                  Shut down the named --session daemon cleanly\n"
               "  --cull <dir|file>              Offline ANE+Metal culling (eye/focus/EV/WB JSON)\n"
               "  --match-look <ref_img>         Solve editable IOPs matching reference look (repeatable)\n"
               "  --match-groups <list>          Comma-separated subset of normalize,tone,color (default: all)\n"
               "  --force-match                  Bypass low-scene-similarity guardrail attenuation\n"
               "  --auto-grade                   1-click editable auto-grade into standard IOPs\n"
               "  --impact <0..1.25>             Strength scale for --match-look / --auto-grade\n"
               "  --write-xmp <out.xmp>          Persist computed PipeState as darktable .xmp sidecar\n"
               "  --hdr-gainmap                  Export ISO 21496-1 Adaptive HDR Gain Map (JPEG/HEIC)\n"
               "  --hdr-pq                       Export 10-bit ITU-R BT.2100 PQ Rec.2020 HEIC\n"
               "  --hdr-headroom <0.5..4.0>      HDR headroom stops above SDR white (default: 2.5)\n"
               "  --auto-lens                    Zero-config embedded RAW optical correction + corner sharpness\n"
               "  --log-json, --compat-report, --on-unsupported=<error|warn|ignore>, --overwrite\n"
               "  --list-ai-models, --ai-mask <subject|background|sky|skin|hair|eyes|teeth|clothes|point:x,y|box:...>\n"
               "  --ai-mask-out <mask.png>, --ai-mask-overlay <overlay.jpg>\n"
               "  --ai-raw-denoise [0..1], --ai-raw-blend <0..1>, --ai-denoise [0..1], --ai-detail <0..1>\n"
               "  --ai-upscale <2|4>, --ai-upscale-sharpness <0..1> (default 0 = off)\n",
               BLAZINGTABLE_VERSION);
}

static int exit_code_for(int code, bool compat_exit) {
  if (code == 0) return 0;
  return compat_exit ? 1 : code;
}

static int32_t parse_icc_intent(const std::string& s) {
  std::string u = s;
  std::transform(u.begin(), u.end(), u.begin(), ::toupper);
  if (u == "RELATIVE_COLORIMETRIC" || u == "RELATIVE") return 1;
  if (u == "SATURATION") return 2;
  if (u == "ABSOLUTE_COLORIMETRIC" || u == "ABSOLUTE") return 3;
  return 0;  // PERCEPTUAL
}

}  // namespace

int main(int argc, char** argv) {
  const double t_boot = now_ms();
  @autoreleasepool {
    if (argc < 2) { print_usage(); return 1; }

    std::vector<std::string> pos;
    std::vector<std::string> import_paths;
    std::string dump_xmp_path;
    std::string validate_path;
    std::string edit_json_path;
    std::string icc_type_str;
    std::string icc_file_path;
    std::string icc_intent_str;
    std::string style_arg;
    std::string out_ext;
    std::string dt_target = "5.6";
    std::string raster_root_conf;

    uint32_t vp_w = 0, vp_h = 0;
    bool upscale = false;
    bool display_p3 = false;
    bool enable_fusion = true;
    bool use_ane = false;
    bool export_masks = false;
    bool style_overwrite = false;
    bool log_json = false;
    bool compat_report = false;
    bool verbose = false;
    bool no_sidecar_autoload = false;
    bool compat_exit_codes = false;
    bool print_schema = false;
    bool list_ai_models = false;
    bool cli_ai_raw_denoise = false;
    float cli_ai_raw_denoise_str = 0.30f;
    float cli_ai_raw_denoise_blend = 0.70f;
    bool cli_ai_rgb_denoise = false;
    float cli_ai_rgb_denoise_str = 0.65f;
    float cli_ai_detail = 0.35f;
    uint32_t cli_ai_upscale = 0;
    float cli_ai_upscale_sharpness = 0.0f;
    std::string cli_ai_mask_arg;
    std::string cli_ai_mask_out;
    std::string cli_ai_mask_overlay;
    std::string session_name;
    bool live_push = false;
    bool daemon_stop = false;
    bool no_disk_write = false;
    std::vector<std::string> cull_paths;
    std::vector<std::string> match_look_refs;
    std::string match_groups_str = "normalize,tone,color";
    bool force_match = false;
    bool auto_grade = false;
    float look_impact = 1.0f;
    std::string cli_write_xmp;
    bool cli_hdr_gainmap = false;
    bool cli_hdr_pq = false;
    float cli_hdr_headroom = 2.5f;
    bool cli_auto_lens = false;
    float jpeg_quality = 0.95f;
    int png_bpp = 16;
    int tiff_bpp = 16;
    bt::UnsupportedPolicy unsup_policy = bt::UnsupportedPolicy::Error;
    std::vector<bt::DiagnosticIssue> cli_diags;

    auto fail_fast = [&](int code, const std::string& err_code, const std::string& msg) -> int {
      bt::DiagnosticIssue d{"error", err_code, "", 0, "", 0, "", msg};
      cli_diags.push_back(d);
      if (log_json || compat_report) std::cout << bt::format_diagnostics_json(cli_diags, false);
      else std::fprintf(stderr, "error[%s]: %s\n", err_code.c_str(), msg.c_str());
      return exit_code_for(code, compat_exit_codes);
    };

    for (int i = 1; i < argc; ++i) {
      std::string a = argv[i];
      if (a == "--log-json") log_json = true;
      else if (a == "--compat-report") compat_report = true;
      else if (a == "--compat-exit-codes") compat_exit_codes = true;
    }

    bool in_core = false;
    for (int i = 1; i < argc; ++i) {
      std::string a = argv[i];
      auto next_val = [&](std::string& dst) -> bool {
        if (i + 1 >= argc) return false;
        dst = argv[++i];
        return true;
      };

      if (a == "--version" || a == "-v") {
        std::printf("blazingtable-cli %s (Apple Silicon Metal 4 FP32)\n", BLAZINGTABLE_VERSION);
        return 0;
      } else if (a == "--help" || a == "-h") {
        if (i + 1 < argc && argv[i + 1][0] != '-') {
          print_help_subtopic(argv[i + 1]);
          return 0;
        }
        print_usage();
        return 0;
      } else if (a == "--print-schema") {
        print_schema = true;
      } else if (a == "--list-ai-models") {
        list_ai_models = true;
      } else if (a == "--dump-xmp-json") {
        if (!next_val(dump_xmp_path)) return fail_fast(2, "MISSING_ARG", "--dump-xmp-json requires a file path");
      } else if (a == "--validate") {
        if (!next_val(validate_path)) return fail_fast(2, "MISSING_ARG", "--validate requires a file path");
      } else if (a == "--edit-json") {
        if (!next_val(edit_json_path)) return fail_fast(2, "MISSING_ARG", "--edit-json requires a file path");
      } else if (a == "--core") {
        in_core = true;
      } else if (a == "--import") {
        std::string p;
        if (!next_val(p)) return fail_fast(2, "MISSING_ARG", "--import requires a file or directory");
        import_paths.push_back(p);
      } else if (a == "--width") {
        std::string v;
        if (!next_val(v)) return fail_fast(2, "MISSING_ARG", "--width requires an integer");
        vp_w = uint32_t(std::max(0, std::atoi(v.c_str())));
      } else if (a == "--height") {
        std::string v;
        if (!next_val(v)) return fail_fast(2, "MISSING_ARG", "--height requires an integer");
        vp_h = uint32_t(std::max(0, std::atoi(v.c_str())));
      } else if (a == "--vp") {
        std::string v;
        if (next_val(v)) std::sscanf(v.c_str(), "%ux%u", &vp_w, &vp_h);
      } else if (a == "--hq" || a == "--apply-custom-presets") {
        std::string v; next_val(v);
      } else if (a == "--bpp") {
        std::string v;
        if (next_val(v)) {
          int b = std::atoi(v.c_str());
          if (b == 8 || b == 16) { png_bpp = b; tiff_bpp = b; }
          cli_diags.push_back({"warning", "DEPRECATED_FLAG", "", 0, "", 0, "",
                               "--bpp is deprecated in darktable-cli; mapped to png/tiff bpp=" + v});
        }
      } else if (a == "--upscale") {
        std::string v; if (next_val(v)) upscale = parse_bool_str(v, false);
      } else if (a == "--export_masks") {
        std::string v; if (next_val(v)) export_masks = parse_bool_str(v, true);
      } else if (a == "--style") {
        if (!next_val(style_arg)) return fail_fast(2, "MISSING_ARG", "--style requires a style name or .dtstyle path");
      } else if (a == "--style-overwrite") {
        style_overwrite = true;
      } else if (a == "--icc-type") {
        next_val(icc_type_str);
      } else if (a == "--icc-file") {
        if (!next_val(icc_file_path)) return fail_fast(2, "MISSING_ARG", "--icc-file requires a path");
      } else if (a == "--icc-intent") {
        next_val(icc_intent_str);
      } else if (a == "--configdir" || a == "--cachedir" || a == "--tmpdir" || a == "--library") {
        std::string v; next_val(v);
      } else if (a == "--out-ext") {
        next_val(out_ext);
        if (!out_ext.empty() && out_ext[0] == '.') out_ext.erase(out_ext.begin());
      } else if (a == "--luacmd") {
        return fail_fast(2, "UNSUPPORTED_FLAG", "--luacmd is unsupported in blazingtable-cli (refusing darktable-cli's silent ignore)");
      } else if (a == "--conf") {
        std::string kv;
        if (!next_val(kv)) return fail_fast(2, "MISSING_ARG", "--conf requires key=value");
        auto eq = kv.find('=');
        if (eq == std::string::npos) {
          cli_diags.push_back({"warning", "INVALID_CONF", "", 0, "", 0, "", "Malformed --conf: " + kv});
        } else {
          std::string k = kv.substr(0, eq), val = kv.substr(eq + 1);
          if (k == "plugins/imageio/format/jpeg/quality") jpeg_quality = std::clamp(float(std::atof(val.c_str())) / 100.0f, 0.01f, 1.0f);
          else if (k == "plugins/imageio/format/png/bpp") png_bpp = std::atoi(val.c_str());
          else if (k == "plugins/imageio/format/tiff/bpp") tiff_bpp = std::atoi(val.c_str());
          else if (k == "plugins/darkroom/rasterfile/root") raster_root_conf = val;
          else if (k == "opencl" || k == "opencl_device_priority" || k == "worker_threads") {}
          else cli_diags.push_back({"warning", "UNKNOWN_CONF_KEY", "", 0, "", 0, "", "Unknown --conf key '" + k + "' ignored"});
        }
      } else if (a == "-d") {
        std::string v; next_val(v); verbose = true;
      } else if (a == "--verbose") { verbose = true;
      } else if (a == "--log-json") { log_json = true;
      } else if (a == "--compat-report") { compat_report = true;
      } else if (a == "--overwrite") {
      } else if (a == "--no-sidecar-autoload") { no_sidecar_autoload = true;
      } else if (a == "--compat-exit-codes") { compat_exit_codes = true;
      } else if (a == "--dt-target") { next_val(dt_target);
      } else if (a.rfind("--on-unsupported=", 0) == 0) {
        std::string p = a.substr(17);
        if (p == "warn") unsup_policy = bt::UnsupportedPolicy::Warn;
        else if (p == "ignore") unsup_policy = bt::UnsupportedPolicy::Ignore;
        else unsup_policy = bt::UnsupportedPolicy::Error;
      } else if (a == "--p3") { display_p3 = true;
      } else if (a == "--ane") { use_ane = true;
      } else if (a == "--ai-mask") {
        if (!next_val(cli_ai_mask_arg)) return fail_fast(2, "MISSING_ARG", "--ai-mask requires subject|point:x,y|box:x0,y0,x1,y1");
      } else if (a == "--ai-mask-out") {
        if (!next_val(cli_ai_mask_out)) return fail_fast(2, "MISSING_ARG", "--ai-mask-out requires output PNG path");
      } else if (a == "--ai-mask-overlay") {
        if (!next_val(cli_ai_mask_overlay)) return fail_fast(2, "MISSING_ARG", "--ai-mask-overlay requires output JPG/PNG path");
      } else if (a == "--ai-raw-denoise") {
        cli_ai_raw_denoise = true;
        if (i + 1 < argc && (std::isdigit(uint8_t(argv[i + 1][0])) || argv[i + 1][0] == '.'))
          cli_ai_raw_denoise_str = std::clamp(float(std::atof(argv[++i])), 0.05f, 1.0f);
      } else if (a == "--ai-raw-blend") {
        std::string v; if (next_val(v)) cli_ai_raw_denoise_blend = std::clamp(float(std::atof(v.c_str())), 0.0f, 1.0f);
      } else if (a == "--ai-denoise") {
        cli_ai_rgb_denoise = true;
        if (i + 1 < argc && (std::isdigit(uint8_t(argv[i + 1][0])) || argv[i + 1][0] == '.'))
          cli_ai_rgb_denoise_str = std::clamp(float(std::atof(argv[++i])), 0.05f, 1.0f);
      } else if (a == "--ai-detail") {
        std::string v; if (next_val(v)) cli_ai_detail = std::clamp(float(std::atof(v.c_str())), 0.0f, 1.0f);
      } else if (a == "--ai-upscale") {
        std::string v;
        if (!next_val(v)) return fail_fast(2, "MISSING_ARG", "--ai-upscale requires 2 or 4");
        int sc = std::atoi(v.c_str());
        if (sc != 2 && sc != 4) return fail_fast(2, "INVALID_ARG", "--ai-upscale scale must be 2 or 4");
        cli_ai_upscale = uint32_t(sc);
      } else if (a == "--ai-upscale-sharpness") {
        std::string v; if (next_val(v)) cli_ai_upscale_sharpness = std::clamp(float(std::atof(v.c_str())), 0.0f, 1.0f);
      } else if (a == "--session") {
        if (!next_val(session_name)) return fail_fast(2, "MISSING_ARG", "--session requires a session name");
      } else if (a == "--live-push") {
        live_push = true;
        if (session_name.empty()) session_name = "desktop";
      } else if (a == "--daemon-stop") {
        daemon_stop = true;
      } else if (a == "--no-disk-write") {
        no_disk_write = true;
      } else if (a == "--cull") {
        std::string v; if (!next_val(v)) return fail_fast(2, "MISSING_ARG", "--cull requires a file or directory");
        cull_paths.push_back(v);
      } else if (a == "--match-look") {
        std::string v; if (!next_val(v)) return fail_fast(2, "MISSING_ARG", "--match-look requires a reference image");
        match_look_refs.push_back(v);
      } else if (a == "--match-groups") {
        if (!next_val(match_groups_str)) return fail_fast(2, "MISSING_ARG", "--match-groups requires comma-separated subset of normalize,tone,color");
      } else if (a == "--force-match") {
        force_match = true;
      } else if (a == "--auto-grade") {
        auto_grade = true;
      } else if (a == "--impact") {
        std::string v; if (next_val(v)) look_impact = std::clamp(float(std::atof(v.c_str())), 0.0f, 1.25f);
      } else if (a == "--write-xmp") {
        if (!next_val(cli_write_xmp)) return fail_fast(2, "MISSING_ARG", "--write-xmp requires an output .xmp path");
      } else if (a == "--hdr-gainmap") {
        cli_hdr_gainmap = true;
      } else if (a == "--hdr-pq") {
        cli_hdr_pq = true;
      } else if (a == "--hdr-headroom") {
        std::string v; if (next_val(v)) cli_hdr_headroom = std::clamp(float(std::atof(v.c_str())), 0.5f, 4.0f);
      } else if (a == "--auto-lens") {
        cli_auto_lens = true;
      } else if (a == "--no-fusion") { enable_fusion = false;
      } else if (a == "--quality") {
        std::string v; if (next_val(v)) jpeg_quality = std::clamp(float(std::atof(v.c_str())), 0.01f, 1.0f);
      } else if (!in_core && !a.empty() && a[0] != '-') {
        pos.push_back(a);
      } else if (!a.empty() && a[0] == '-') {
        return fail_fast(2, "UNKNOWN_FLAG", "Unknown flag: " + a);
      }
    }

    // Pre-init instant subcommands (< 5 ms)
    if (list_ai_models) { std::cout << bt::list_ai_models_json(); return 0; }
    if (print_schema) { std::cout << bt::get_edit_json_schema(); return 0; }

    // Offline parallel ANE+Metal Shoot Culling (`--cull <dir|files...>`)
    if (!cull_paths.empty()) {
      std::vector<std::string> targets;
      for (const auto& cp : cull_paths) {
        if (!std::filesystem::exists(cp)) return fail_fast(2, "INPUT_NOT_FOUND", "--cull path not found: " + cp);
        collect_images_from_path(cp, targets);
      }
      for (const auto& p : pos) {
        if (std::filesystem::exists(p)) collect_images_from_path(p, targets);
      }
      if (targets.empty()) return fail_fast(2, "NO_IMAGES", "No supported images found for --cull");
      double cull_ms = 0.0;
      auto res = bt::cull_images(targets, cull_ms);
      std::cout << bt::format_cull_json(res, cull_ms);
      return 0;
    }

    // Daemon shutdown command
    if (daemon_stop) {
      std::string sname = session_name.empty() ? "default" : session_name;
      std::string resp, derr;
      if (!bt::daemon_request(sname, "{\"cmd\":\"shutdown\"}", resp, derr, false)) {
        return fail_fast(2, "DAEMON_NOT_RUNNING", derr);
      }
      if (log_json || compat_report) std::cout << resp << "\n";
      return 0;
    }

    // Live push to open Desktop app or warm daemon (120 Hz co-editing)
    if (live_push) {
      std::string edit_txt, derr;
      if (!edit_json_path.empty()) {
        if (!read_file_all(edit_json_path, edit_txt, derr)) return fail_fast(2, "READ_FAILED", derr);
      }
      std::string abs_in;
      if (!pos.empty() && std::filesystem::exists(pos[0])) {
        abs_in = std::filesystem::weakly_canonical(pos[0]).string();
      }
      std::string base_dir = edit_json_path.empty()
          ? std::filesystem::current_path().string()
          : std::filesystem::weakly_canonical(edit_json_path).parent_path().string();
      std::ostringstream req;
      req << "{\"cmd\":\"apply_patch\""
          << ",\"input\":\"" << bt::json_escape(abs_in) << "\""
          << ",\"base_dir\":\"" << bt::json_escape(base_dir) << "\""
          << ",\"edit_json_text\":\"" << bt::json_escape(edit_txt) << "\"}";
      std::string resp;
      if (!bt::daemon_request(session_name, req.str(), resp, derr, false)) {
        return fail_fast(2, "LIVE_PUSH_FAILED", derr);
      }
      std::cout << resp << "\n";
      return (resp.find("\"ok\":true") != std::string::npos) ? 0 : exit_code_for(3, compat_exit_codes);
    }

    bt::XmpParseOptions parse_opts;
    parse_opts.unsupported_policy = unsup_policy;
    parse_opts.raster_root_override = raster_root_conf;

    if (!dump_xmp_path.empty()) {
      if (!std::filesystem::exists(dump_xmp_path)) return fail_fast(2, "FILE_NOT_FOUND", "XMP file not found: " + dump_xmp_path);
      std::string out_json, err;
      if (!bt::dump_xmp_to_json(dump_xmp_path, out_json, err, parse_opts)) return fail_fast(2, "XMP_DUMP_FAILED", err);
      std::cout << out_json;
      return 0;
    }
    if (!validate_path.empty()) {
      if (!std::filesystem::exists(validate_path)) return fail_fast(2, "FILE_NOT_FOUND", "File not found: " + validate_path);
      bt::PipeState st; std::string err; bool ok = false;
      std::string ext = std::filesystem::path(validate_path).extension().string();
      std::transform(ext.begin(), ext.end(), ext.begin(), ::tolower);
      if (ext == ".json") {
        std::string txt, xmp_xml, wxmp;
        if (!read_file_all(validate_path, txt, err)) return fail_fast(2, "READ_FAILED", err);
        ok = bt::compile_edit_json(txt, std::filesystem::path(validate_path).parent_path().string(),
                                   nullptr, st, xmp_xml, wxmp, err, parse_opts);
      } else {
        ok = bt::parse_darktable_xmp(validate_path, st, err, parse_opts);
      }
      std::cout << bt::format_diagnostics_json(st.diagnostics, ok, validate_path);
      return exit_code_for(ok ? 0 : 2, compat_exit_codes);
    }

    // Resolve batch/single inputs & output destination (supports --import, folder input, DIR output!)
    namespace fs = std::filesystem;
    std::vector<std::string> inputs;
    std::string explicit_xmp;
    std::string output_dest;

    if (!import_paths.empty()) {
      for (const auto& ip : import_paths) {
        if (!fs::exists(ip)) return fail_fast(2, "INPUT_NOT_FOUND", "--import path not found: " + ip);
        collect_images_from_path(ip, inputs);
      }
      if (pos.size() >= 2) { explicit_xmp = pos[0]; output_dest = pos[1]; }
      else if (pos.size() == 1) { output_dest = pos[0]; }
      else return fail_fast(2, "MISSING_POSITIONAL", "Expected output file or directory");
    } else {
      if (pos.size() < 2) return fail_fast(2, "MISSING_POSITIONAL", "Expected <input> [<sidecar.xmp>] <output>");
      if (!fs::exists(pos[0])) return fail_fast(2, "INPUT_NOT_FOUND", "Input image or folder not found: " + pos[0]);
      collect_images_from_path(pos[0], inputs);
      if (pos.size() >= 3) { explicit_xmp = pos[1]; output_dest = pos[2]; }
      else { output_dest = pos[1]; }
    }

    if (inputs.empty()) return fail_fast(2, "NO_IMAGES", "No supported image files found in input");
    if (!explicit_xmp.empty() && !fs::exists(explicit_xmp)) return fail_fast(2, "XMP_NOT_FOUND", "XMP sidecar not found: " + explicit_xmp);
    if (!edit_json_path.empty() && !fs::exists(edit_json_path)) return fail_fast(2, "EDIT_JSON_NOT_FOUND", "Edit JSON not found: " + edit_json_path);
    if (!icc_file_path.empty() && !fs::exists(icc_file_path)) return fail_fast(2, "ICC_NOT_FOUND", "ICC profile file not found: " + icc_file_path);

    // Pre-init validate explicit XMP BEFORE Metal init!
    if (!explicit_xmp.empty() && edit_json_path.empty()) {
      bt::PipeState check_st; std::string perr;
      if (!bt::parse_darktable_xmp(explicit_xmp, check_st, perr, parse_opts)) {
        for (const auto& d : check_st.diagnostics) cli_diags.push_back(d);
        if (log_json || compat_report) std::cout << bt::format_diagnostics_json(cli_diags, false, explicit_xmp);
        else std::fprintf(stderr, "XMP validation error (%s): %s\n", explicit_xmp.c_str(), perr.c_str());
        return exit_code_for(3, compat_exit_codes);
      }
    }

    const bool dest_is_dir = fs::is_directory(output_dest) || inputs.size() > 1 ||
                             (!output_dest.empty() && output_dest.back() == '/');
    if (dest_is_dir) {
      std::error_code ec;
      fs::create_directories(output_dest, ec);
    }

    // Warm persistent Metal 4 daemon fast-path (`--session <name>`, <= 5 ms warm loop!)
    if (!session_name.empty() && inputs.size() == 1) {
      std::string output_path = output_dest;
      if (dest_is_dir) {
        std::string ext_use = out_ext.empty() ? "jpg" : out_ext;
        output_path = (fs::path(output_dest) / (fs::path(inputs[0]).stem().string() + "." + ext_use)).string();
      }
      std::string abs_in = fs::weakly_canonical(inputs[0]).string();
      std::string abs_out = output_path.empty() ? "" : fs::absolute(output_path).string();
      std::string abs_xmp = explicit_xmp.empty() ? "" : fs::weakly_canonical(explicit_xmp).string();
      std::string edit_txt, derr;
      std::string base_dir = fs::current_path().string();
      if (!edit_json_path.empty()) {
        if (!read_file_all(edit_json_path, edit_txt, derr)) return fail_fast(2, "READ_FAILED", derr);
        base_dir = fs::weakly_canonical(edit_json_path).parent_path().string();
      }
      const bt::ExportFormat fmt = bt::detect_export_format(abs_out.empty() ? "out.jpg" : abs_out, png_bpp);
      const bool pack16 = (fmt == bt::ExportFormat::PNG16 || fmt == bt::ExportFormat::TIFF16);
      std::ostringstream mlrefs;
      for (size_t mi = 0; mi < match_look_refs.size(); ++mi) {
        if (mi) mlrefs << "\n";
        mlrefs << fs::absolute(match_look_refs[mi]).string();
      }
      std::ostringstream req;
      req << "{\"cmd\":\"render\""
          << ",\"input\":\"" << bt::json_escape(abs_in) << "\""
          << ",\"output\":\"" << bt::json_escape(abs_out) << "\""
          << ",\"xmp_path\":\"" << bt::json_escape(abs_xmp) << "\""
          << ",\"base_dir\":\"" << bt::json_escape(base_dir) << "\""
          << ",\"edit_json_text\":\"" << bt::json_escape(edit_txt) << "\""
          << ",\"width\":" << vp_w
          << ",\"height\":" << vp_h
          << ",\"quality\":" << int(std::round(jpeg_quality * 100.0f))
          << ",\"pack_16bit\":" << (pack16 ? "true" : "false")
          << ",\"no_disk_write\":" << (no_disk_write ? "true" : "false")
          << ",\"live_sync\":false"
          << ",\"use_session_state\":false"
          << ",\"display_p3\":" << (display_p3 ? "true" : "false")
          << ",\"icc_type\":\"" << bt::json_escape(icc_type_str) << "\""
          << ",\"icc_file\":\"" << bt::json_escape(icc_file_path) << "\""
          << ",\"icc_intent\":\"" << bt::json_escape(icc_intent_str) << "\""
          << ",\"upscale\":" << (upscale ? "true" : "false")
          << ",\"no_fusion\":" << (!enable_fusion ? "true" : "false")
          << ",\"hdr_gainmap\":" << (cli_hdr_gainmap ? "true" : "false")
          << ",\"hdr_pq\":" << (cli_hdr_pq ? "true" : "false")
          << ",\"hdr_headroom\":" << cli_hdr_headroom
          << ",\"auto_lens\":" << (cli_auto_lens ? "true" : "false")
          << ",\"export_masks\":" << (export_masks ? "true" : "false")
          << ",\"write_xmp\":\"" << bt::json_escape(cli_write_xmp) << "\""
          << ",\"style\":\"" << bt::json_escape(style_arg) << "\""
          << ",\"style_overwrite\":" << (style_overwrite ? "true" : "false")
          << ",\"match_refs\":\"" << bt::json_escape(mlrefs.str()) << "\""
          << ",\"look_impact\":" << look_impact
          << ",\"force_match\":" << (force_match ? "true" : "false")
          << ",\"match_groups\":\"" << bt::json_escape(match_groups_str) << "\""
          << ",\"auto_grade\":" << (auto_grade ? "true" : "false")
          << ",\"ai_raw_denoise\":" << (cli_ai_raw_denoise ? "true" : "false")
          << ",\"ai_raw_denoise_strength\":" << cli_ai_raw_denoise_str
          << ",\"ai_raw_denoise_blend\":" << cli_ai_raw_denoise_blend
          << ",\"ai_rgb_denoise\":" << (cli_ai_rgb_denoise ? "true" : "false")
          << ",\"ai_rgb_denoise_strength\":" << cli_ai_rgb_denoise_str
          << ",\"ai_detail\":" << cli_ai_detail
          << ",\"ai_upscale\":" << cli_ai_upscale
          << ",\"ai_upscale_sharpness\":" << cli_ai_upscale_sharpness
          << ",\"ai_mask_arg\":\"" << bt::json_escape(cli_ai_mask_arg) << "\""
          << ",\"ai_mask_out\":\"" << bt::json_escape(cli_ai_mask_out) << "\""
          << ",\"ai_mask_overlay\":\"" << bt::json_escape(cli_ai_mask_overlay) << "\""
          << "}";
      std::string resp;
      if (!bt::daemon_request(session_name, req.str(), resp, derr, true)) {
        return fail_fast(4, "DAEMON_ERROR", derr);
      }
      if (log_json || compat_report) {
        std::cout << resp << "\n";
      } else if (resp.find("\"ok\":true") == std::string::npos) {
        std::fprintf(stderr, "%s\n", resp.c_str());
      }
      return (resp.find("\"ok\":true") != std::string::npos) ? 0 : exit_code_for(3, compat_exit_codes);
    }

    // Initialize Metal 4 FP32 Engine ONCE across the entire batch!
    bt::MetalEngine engine;
    std::string err;
    if (!engine.init(bt::resolve_metallib_path(), err)) return fail_fast(4, "METAL_INIT_FAILED", err);
    if (!raster_root_conf.empty()) engine.set_raster_root_override(raster_root_conf);

    std::vector<std::string> batch_jsons;
    for (const auto& input_path : inputs) {
      const double t_item0 = now_ms();
      std::string output_path = output_dest;
      if (dest_is_dir) {
        std::string ext_use = out_ext.empty() ? "jpg" : out_ext;
        output_path = (fs::path(output_dest) / (fs::path(input_path).stem().string() + "." + ext_use)).string();
      } else if (!out_ext.empty()) {
        fs::path op(output_path);
        op.replace_extension("." + out_ext);
        output_path = op.string();
      }

      std::string xmp_path = explicit_xmp;
      if (xmp_path.empty() && !no_sidecar_autoload && edit_json_path.empty()) {
        std::string cand = input_path + ".xmp";
        if (fs::exists(cand)) xmp_path = cand;
      }

      if (!engine.load_raw(input_path, err)) return fail_fast(4, "IMAGE_LOAD_FAILED", err);
      const auto& info = engine.raw_info();

      bt::PipeState state;
      state.enable_fusion = enable_fusion;
      state.upscale = upscale;
      state.ane.enabled = use_ane;
      state.ane.ai_subject_mask = use_ane;
      state.export_masks = export_masks;
      if (export_masks) {
        fs::path op(output_path);
        state.export_masks_prefix = (op.parent_path() / op.stem()).string();
      }

      bt::XmpParseOptions item_opts = parse_opts;
      item_opts.expected_sensor_w = info.rawprepare_width;
      item_opts.expected_sensor_h = info.rawprepare_height;

      std::string compiled_xmp_xml, write_xmp_path;
      if (!edit_json_path.empty()) {
        std::string jtxt;
        if (!read_file_all(edit_json_path, jtxt, err)) return fail_fast(2, "READ_FAILED", err);
        if (!bt::compile_edit_json(jtxt, fs::path(edit_json_path).parent_path().string(),
                                   &info, state, compiled_xmp_xml, write_xmp_path, err, item_opts)) {
          for (const auto& d : state.diagnostics) cli_diags.push_back(d);
          if (log_json || compat_report) std::cout << bt::format_diagnostics_json(cli_diags, false, edit_json_path);
          else std::fprintf(stderr, "Edit JSON error: %s\n", err.c_str());
          return exit_code_for(3, compat_exit_codes);
        }
        if (!write_xmp_path.empty()) {
          std::ofstream ofs(write_xmp_path);
          if (!ofs) return fail_fast(4, "WRITE_XMP_FAILED", "Cannot write sidecar: " + write_xmp_path);
          ofs << compiled_xmp_xml;
        }
      } else if (!xmp_path.empty()) {
        if (!bt::parse_darktable_xmp(xmp_path, state, err, item_opts)) {
          for (const auto& d : state.diagnostics) cli_diags.push_back(d);
          if (log_json || compat_report) std::cout << bt::format_diagnostics_json(cli_diags, false, xmp_path);
          else std::fprintf(stderr, "XMP error: %s\n", err.c_str());
          return exit_code_for(3, compat_exit_codes);
        }
      }

      // Apply --match-look or --auto-grade (zero-drift Metal 4 FP32 solver into strict single-home IOPs!)
      bt::MatchLookReport ml_rep;
      if (!match_look_refs.empty()) {
        bt::MatchLookOptions ml_opts;
        ml_opts.impact = look_impact;
        ml_opts.force_match = force_match;
        std::string mg = match_groups_str;
        std::transform(mg.begin(), mg.end(), mg.begin(), ::tolower);
        ml_opts.group_normalize = (mg.find("normalize") != std::string::npos || mg == "all");
        ml_opts.group_tone = (mg.find("tone") != std::string::npos || mg == "all");
        ml_opts.group_color = (mg.find("color") != std::string::npos || mg == "all");
        if (!ml_opts.group_normalize && !ml_opts.group_tone && !ml_opts.group_color) {
          return fail_fast(2, "INVALID_ARG", "--match-groups must include at least one of normalize,tone,color");
        }
        if (!bt::solve_match_look(match_look_refs, input_path, ml_opts, state, ml_rep, &engine)) {
          return fail_fast(3, "MATCH_LOOK_FAILED", ml_rep.error);
        }
      } else if (auto_grade) {
        if (!bt::solve_auto_grade(input_path, look_impact, state, ml_rep)) {
          return fail_fast(3, "AUTO_GRADE_FAILED", ml_rep.error);
        }
      }

      // Apply --style (.dtstyle XML)
      if (!style_arg.empty()) {
        if (!bt::apply_dtstyle_file(style_arg, style_overwrite, state, err, item_opts)) {
          return fail_fast(3, "STYLE_ERROR", err);
        }
      }

      // ColorOut overrides (--p3 / --icc-type / --icc-file / --icc-intent)
      if (display_p3) { state.colorout.color_space = bt::OutputColorSpace::DisplayP3; state.colorout.display_p3 = true; }
      if (!icc_type_str.empty()) {
        std::string up = icc_type_str;
        std::transform(up.begin(), up.end(), up.begin(), ::toupper);
        if (up == "DISPLAYP3" || up == "DISPLAY_P3" || up == "P3") { state.colorout.color_space = bt::OutputColorSpace::DisplayP3; state.colorout.display_p3 = true; }
        else if (up == "ADOBERGB" || up == "ADOBE_RGB") { state.colorout.color_space = bt::OutputColorSpace::AdobeRGB; state.colorout.display_p3 = false; }
        else if (up == "REC2020" || up == "LIN_REC2020") { state.colorout.color_space = bt::OutputColorSpace::Rec2020; state.colorout.display_p3 = false; }
        else if (up == "SRGB") { state.colorout.color_space = bt::OutputColorSpace::SRGB; state.colorout.display_p3 = false; }
      }
      if (!icc_file_path.empty()) state.colorout.icc_file = icc_file_path;
      if (!icc_intent_str.empty()) state.colorout.intent = parse_icc_intent(icc_intent_str);
      if (cli_hdr_gainmap) {
        state.colorout.hdr_gainmap = true;
        state.colorout.hdr_headroom_ev = cli_hdr_headroom;
      }
      if (cli_hdr_pq) {
        state.colorout.hdr_pq = true;
        state.colorout.hdr_headroom_ev = cli_hdr_headroom;
      }
      if (cli_auto_lens) {
        state.lens.auto_lens = true;
      }
      state.upscale = upscale;

      // CLI AI overrides
      if (cli_ai_raw_denoise) { state.ane.enabled = true; state.ane.raw_denoise.enabled = true; state.ane.raw_denoise.strength = cli_ai_raw_denoise_str; state.ane.raw_denoise.blend = cli_ai_raw_denoise_blend; }
      if (cli_ai_rgb_denoise) { state.ane.enabled = true; state.ane.rgb_denoise.enabled = true; state.ane.rgb_denoise.strength = cli_ai_rgb_denoise_str; state.ane.rgb_denoise.detail_recovery = cli_ai_detail; }
      if (cli_ai_upscale == 2u || cli_ai_upscale == 4u) { state.ane.enabled = true; state.ane.upscale.enabled = true; state.ane.upscale.scale = cli_ai_upscale; state.ane.upscale.sharpness = cli_ai_upscale_sharpness; }
      if (!cli_ai_mask_arg.empty() || !cli_ai_mask_out.empty() || !cli_ai_mask_overlay.empty()) {
        state.ane.enabled = true; state.ane.mask.enabled = true;
        state.ane.mask.export_png_path = cli_ai_mask_out;
        state.ane.mask.export_overlay_path = cli_ai_mask_overlay;
        if (cli_ai_mask_arg.rfind("point:", 0) == 0) {
          state.ane.mask.mode = "point"; float px = 0.5f, py = 0.5f;
          std::sscanf(cli_ai_mask_arg.c_str() + 6, "%f,%f", &px, &py);
          state.ane.mask.points.push_back({px, py, 1});
        } else if (cli_ai_mask_arg.rfind("box:", 0) == 0) {
          state.ane.mask.mode = "box"; float x0 = 0.2f, y0 = 0.2f, x1 = 0.8f, y1 = 0.8f;
          std::sscanf(cli_ai_mask_arg.c_str() + 4, "%f,%f,%f,%f", &x0, &y0, &x1, &y1);
          state.ane.mask.has_box = true; state.ane.mask.box[0] = x0; state.ane.mask.box[1] = y0; state.ane.mask.box[2] = x1; state.ane.mask.box[3] = y1;
        } else if (cli_ai_mask_arg == "background" || cli_ai_mask_arg == "sky" ||
                   cli_ai_mask_arg == "skin" || cli_ai_mask_arg == "hair" ||
                   cli_ai_mask_arg == "eyes" || cli_ai_mask_arg == "teeth" ||
                   cli_ai_mask_arg == "clothes") {
          state.ane.mask.mode = cli_ai_mask_arg;
        } else {
          state.ane.mask.mode = "subject";
        }
      }

      if (!cli_write_xmp.empty()) {
        std::string xml = bt::emit_darktable_xmp(state, dt_target, info.is_rgb_input);
        std::ofstream ofs(cli_write_xmp);
        if (!ofs) return fail_fast(4, "WRITE_XMP_FAILED", "Cannot write XMP: " + cli_write_xmp);
        ofs << xml;
      }

      int bpp_hint = png_bpp;
      {
        std::string e = fs::path(output_path).extension().string();
        std::transform(e.begin(), e.end(), e.begin(), ::tolower);
        if (e == ".tif" || e == ".tiff") bpp_hint = tiff_bpp;
      }
      const bt::ExportFormat fmt = bt::detect_export_format(output_path, bpp_hint);
      const bool pack16 = state.colorout.hdr_pq || (fmt == bt::ExportFormat::PNG16 || fmt == bt::ExportFormat::TIFF16);

      bt::PipeStats stats{};
      if (!engine.process(state, vp_w, vp_h, pack16, stats, err)) return fail_fast(4, "GPU_PROCESS_FAILED", err);

      const bt::OutputColorSpace effective_ocs =
          (state.colorout.display_p3 && state.colorout.color_space == bt::OutputColorSpace::SRGB)
              ? bt::OutputColorSpace::DisplayP3
              : state.colorout.color_space;
      double exp_ms = 0.0;
      if (state.colorout.hdr_gainmap) {
        if (!bt::export_hdr_gainmap_media_engine(output_path, fmt,
                                                 static_cast<const uint8_t*>(engine.output_pixels()),
                                                 engine.linear_hdr_pixels(),
                                                 engine.output_width(), engine.output_height(),
                                                 effective_ocs, state.colorout.hdr_headroom_ev,
                                                 jpeg_quality, exp_ms, err,
                                                 engine.hdr_gainmap_pixels())) {
          return fail_fast(4, "HDR_EXPORT_FAILED", err);
        }
      } else if (state.colorout.hdr_pq) {
        if (!bt::export_hdr_pq10_media_engine(output_path,
                                              static_cast<const uint16_t*>(engine.output_pixels()),
                                              engine.output_width(), engine.output_height(),
                                              jpeg_quality, exp_ms, err)) {
          return fail_fast(4, "HDR_PQ_EXPORT_FAILED", err);
        }
      } else {
        // B10: carry real DateTimeOriginal (plus the source identity fields) into
        // the exported file instead of writing PixExif-less output.
        bt::ExportMetadata meta;
        meta.make = info.make;
        meta.model = info.model;
        meta.lens = info.lens_name;
        meta.iso = info.iso;
        meta.aperture = info.aperture;
        meta.shutter = info.shutter;
        meta.orientation = 1;  // rotation is already baked into the pixels
        meta.timestamp = info.capture_datetime;
        meta.software = std::string("Blazingtable ") + BLAZINGTABLE_VERSION;
        if (!bt::export_image_media_engine(output_path, fmt, engine.output_pixels(),
                                           engine.output_width(), engine.output_height(),
                                           effective_ocs, jpeg_quality, exp_ms, err,
                                           state.colorout.icc_file, state.colorout.intent,
                                           &meta)) {
          return fail_fast(4, "EXPORT_FAILED", err);
        }
      }
      stats.export_ms = exp_ms;
      const double total_ms = (inputs.size() == 1) ? (now_ms() - t_boot) : (now_ms() - t_item0);

      for (const auto& d : state.diagnostics) cli_diags.push_back(d);

      if (log_json || compat_report) {
        std::ostringstream os;
        os << "{\"ok\":true,\"version\":\"" << BLAZINGTABLE_VERSION << "\""
           << ",\"input\":\"" << bt::json_escape(input_path) << "\""
           << ",\"output\":\"" << bt::json_escape(output_path) << "\""
           << ",\"is_rgb_input\":" << (info.is_rgb_input ? "true" : "false")
           << ",\"fp32_pipeline\":true"
           << ",\"geometry\":{\"raw_width\":" << info.raw_width << ",\"raw_height\":" << info.raw_height
           << ",\"raw_crop_left\":" << info.crop_left << ",\"raw_crop_top\":" << info.crop_top
           << ",\"rawprepare_width\":" << info.rawprepare_width << ",\"rawprepare_height\":" << info.rawprepare_height
           << ",\"exif_width\":" << info.exif_width << ",\"exif_height\":" << info.exif_height
           << ",\"exif_orientation\":" << info.exif_orientation
           << ",\"out_width\":" << stats.out_width << ",\"out_height\":" << stats.out_height << "}"
           << ",\"audit\":{\"nan_count\":" << stats.nan_count << ",\"inf_count\":" << stats.inf_count << "}"
           << ",\"timing_ms\":{\"load\":" << info.load_ms << ",\"gpu\":" << stats.gpu_ms
           << ",\"export\":" << stats.export_ms << ",\"total\":" << total_ms << "}"
           << ",\"dispatches\":" << stats.dispatch_count
           << ",\"fused_ops\":" << stats.fused_ops_count
           << ",\"mask_passes\":" << stats.mask_passes
           << ",\"ai\":{\"used\":" << (stats.used_ane ? "true" : "false")
           << ",\"mask_backend\":\"" << bt::json_escape(stats.ai_mask_backend) << "\""
           << ",\"mask_ms\":" << stats.ai_mask_ms
           << ",\"raw_denoise_backend\":\"" << bt::json_escape(stats.ai_raw_denoise_backend) << "\""
           << ",\"raw_denoise_sigma_q\":" << stats.ai_raw_denoise_sigma_q
           << ",\"iso\":" << info.iso
           << ",\"raw_denoise_iso\":" << stats.ai_raw_denoise_iso
           << ",\"rgb_denoise_backend\":\"" << bt::json_escape(stats.ai_rgb_denoise_backend) << "\""
           << ",\"rgb_denoise_iso\":" << stats.ai_rgb_denoise_iso
           << ",\"upscale_backend\":\"" << bt::json_escape(stats.ai_upscale_backend) << "\"}"
           << ",\"match_look\":{\"used\":" << (ml_rep.ok ? "true" : "false")
           << ",\"impact\":" << ml_rep.impact
           << ",\"groups\":\"" << bt::json_escape(ml_rep.groups) << "\""
           << ",\"scene_similarity\":" << ml_rep.scene_similarity
           << ",\"low_similarity_attenuated\":" << (ml_rep.low_similarity_attenuated ? "true" : "false")
           << ",\"effective_color_scale\":" << ml_rep.effective_color_scale
           << ",\"solver_renderer_drift_de\":" << ml_rep.solver_renderer_drift_de
           << ",\"pre_de2000\":" << ml_rep.pre_de2000
           << ",\"post_de2000\":" << ml_rep.post_de2000
           << ",\"reduction_pct\":" << ml_rep.reduction_pct
           << ",\"solve_ms\":" << ml_rep.solve_ms << "}"
           << ",\"optics\":{\"auto_lens\":" << (state.lens.auto_lens ? "true" : "false")
           << ",\"verified_profile\":" << (info.has_verified_optical_profile ? "true" : "false")
           << ",\"source\":\"" << bt::json_escape(info.auto_lens_source) << "\""
           << ",\"k1\":" << info.auto_lens_k1
           << ",\"k2\":" << info.auto_lens_k2
           << ",\"vig_corr\":" << info.auto_lens_vig
           << ",\"lens_sharpness\":" << info.auto_lens_sharpness
           << ",\"focal_mm\":" << info.focal_mm
           << ",\"aperture\":" << info.aperture
           << ",\"lens_name\":\"" << bt::json_escape(info.lens_name) << "\"}"
           << ",\"exposure_instances\":" << std::max<size_t>(state.exposure_instances.size(), state.exposure.enabled ? 1 : 0)
           << ",\"colorbalancergb_instances\":" << std::max<size_t>(state.colorbalancergb_instances.size(), state.colorbalancergb.enabled ? 1 : 0)
           << ",\"rasterfiles\":" << state.rasterfiles.size()
           << ",\"opaque_entries\":" << state.opaque_entries.size()
           << ",\"warnings\":[";
        for (size_t wi = 0; wi < cli_diags.size(); ++wi) {
          if (wi) os << ",";
          os << "{\"severity\":\"" << bt::json_escape(cli_diags[wi].severity)
             << "\",\"code\":\"" << bt::json_escape(cli_diags[wi].code)
             << "\",\"message\":\"" << bt::json_escape(cli_diags[wi].message) << "\"}";
        }
        os << "]}";
        batch_jsons.push_back(os.str());
      } else if (verbose) {
        std::printf("[blazingtable %s] %s -> %s (%ux%u FP32, dispatches=%u, fused=%u, gpu=%.2f ms, total=%.1f ms, nan=%u)\n",
                    BLAZINGTABLE_VERSION, input_path.c_str(), output_path.c_str(),
                    stats.out_width, stats.out_height, stats.dispatch_count, stats.fused_ops_count,
                    stats.gpu_ms, total_ms, stats.nan_count);
      } else {
        std::printf("[blazingtable %s] %s -> %s (%ux%u, gpu=%.2f ms, total=%.1f ms, nan=%u, inf=%u)\n",
                    BLAZINGTABLE_VERSION, input_path.c_str(), output_path.c_str(),
                    stats.out_width, stats.out_height, stats.gpu_ms, total_ms, stats.nan_count, stats.inf_count);
      }
    }

    if (log_json || compat_report) {
      if (batch_jsons.size() == 1) {
        std::cout << batch_jsons[0] << "\n";
      } else {
        std::cout << "{\"ok\":true,\"version\":\"" << BLAZINGTABLE_VERSION << "\",\"count\":" << batch_jsons.size() << ",\"items\":[";
        for (size_t i = 0; i < batch_jsons.size(); ++i) {
          if (i) std::cout << ",";
          std::cout << batch_jsons[i];
        }
        std::cout << "]}\n";
      }
    }
    return 0;
  }
}
