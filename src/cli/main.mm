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
#include <sstream>
#include <string>
#include <vector>

#ifndef BLAZINGTABLE_VERSION
#define BLAZINGTABLE_VERSION "0.3.0"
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
  if (!ifs) {
    err = "Cannot open file: " + path;
    return false;
  }
  std::ostringstream ss;
  ss << ifs.rdbuf();
  out = ss.str();
  return true;
}

static void print_usage() {
  std::fprintf(stderr,
               "blazingtable-cli %s — Native Apple Silicon Metal 4 FP32 RAW & darktable-cli Processor\n\n"
               "Usage:\n"
               "  blazingtable-cli <input> [<sidecar.xmp>] <output> [options] [--core <core-options>]\n"
               "  blazingtable-cli --dump-xmp-json <sidecar.xmp>\n"
               "  blazingtable-cli --validate <sidecar.xmp|spec.json>\n"
               "  blazingtable-cli --print-schema\n\n"
               "darktable-cli Compatible Flags:\n"
               "  --width <px>                   Max output width bounding box\n"
               "  --height <px>                  Max output height bounding box\n"
               "  --hq <true|false>              High-quality full-precision pipeline (always FP32)\n"
               "  --upscale <true|false>         Allow upscaling above source size (default: false)\n"
               "  --apply-custom-presets <bool>  Accepted for drop-in compatibility\n"
               "  --icc-type <SRGB|DISPLAYP3|ADOBERGB|REC2020>\n"
               "  --icc-intent <PERCEPTUAL|RELATIVE_COLORIMETRIC>\n"
               "  --out-ext <ext>                Override output format extension\n"
               "  --core --conf <key=value>      Configure jpeg/quality, png/bpp, tiff/bpp, rasterfile/root\n"
               "  --verbose, --version, --help\n\n"
               "Native Blazingtable Agent & Compiler Flags:\n"
               "  --edit-json <spec.json>        Compile declarative JSON edit spec -> PipeState (+ optional .xmp)\n"
               "  --dump-xmp-json <file.xmp>     Decompile binary .xmp sidecar to structured JSON\n"
               "  --validate <file>              Validate .xmp or edit-spec JSON without GPU init (< 5 ms)\n"
               "  --print-schema                 Print authoritative JSON Schema for --edit-json\n"
               "  --log-json                     Emit machine-readable JSON telemetry to stdout\n"
               "  --compat-report                Emit structured compatibility & ops report JSON\n"
               "  --on-unsupported=<error|warn|ignore>  Policy for enabled unknown ops (default: error)\n"
               "  --dt-target <5.6|5.7>          Target darktable XMP struct version when writing .xmp\n"
               "  --overwrite                    Overwrite existing output file cleanly\n"
               "  --no-sidecar-autoload          Do not auto-load <input>.xmp when no sidecar arg given\n"
               "  --compat-exit-codes            Map non-zero exit codes to 1\n"
               "  --p3, --vp <WxH>, --quality <0..1>, --no-fusion\n\n"
               "Native Apple Silicon AI Flags (v0.3.0 — CoreML ANE + Vision + MetalFX + Metal 4):\n"
               "  --list-ai-models               List all 4 native AI tasks & active Apple Silicon backends\n"
               "  --ai-mask <subject|point:x,y|box:x0,y0,x1,y1>\n"
               "  --ai-mask-out <mask.png>       Save generated AI mask as 16-bit grayscale PNG\n"
               "  --ai-raw-denoise [0..1]        Pre-demosaic Bayer RAW denoise (default 0.65)\n"
               "  --ai-denoise [0..1]            Scene-linear RGB denoise (default 0.65)\n"
               "  --ai-detail <0..1>             Wavelet DWT luminance detail recovery (default 0.35)\n"
               "  --ai-upscale <2|4>             Native Apple MetalFX / CoreML 2x or 4x super-resolution\n",
               BLAZINGTABLE_VERSION);
}

static int exit_code_for(int code, bool compat_exit) {
  if (code == 0) return 0;
  return compat_exit ? 1 : code;
}

}  // namespace

int main(int argc, char** argv) {
  const double t_boot = now_ms();
  @autoreleasepool {
    if (argc < 2) {
      print_usage();
      return 1;
    }

    // Parse ALL CLI options BEFORE initializing Metal (fast pre-init failure < 5 ms!)
    std::vector<std::string> pos;
    std::string dump_xmp_path;
    std::string validate_path;
    std::string edit_json_path;
    std::string icc_type_str;
    std::string out_ext;
    std::string dt_target = "5.6";
    std::string raster_root_conf;

    uint32_t vp_w = 0, vp_h = 0;
    bool upscale = false;
    bool display_p3 = false;
    bool enable_fusion = true;
    bool use_ane = false;
    bool log_json = false;
    bool compat_report = false;
    bool verbose = false;
    bool no_sidecar_autoload = false;
    bool compat_exit_codes = false;
    bool print_schema = false;
    bool list_ai_models = false;
    bool cli_ai_raw_denoise = false;
    float cli_ai_raw_denoise_str = 0.65f;
    bool cli_ai_rgb_denoise = false;
    float cli_ai_rgb_denoise_str = 0.65f;
    float cli_ai_detail = 0.35f;
    uint32_t cli_ai_upscale = 0;
    std::string cli_ai_mask_arg;
    std::string cli_ai_mask_out;
    float jpeg_quality = 0.95f;
    int png_bpp = 16;
    int tiff_bpp = 16;
    bt::UnsupportedPolicy unsup_policy = bt::UnsupportedPolicy::Error;
    std::vector<bt::DiagnosticIssue> cli_diags;

    auto fail_fast = [&](int code, const std::string& err_code, const std::string& msg) -> int {
      bt::DiagnosticIssue d{"error", err_code, "", 0, "", 0, "", msg};
      cli_diags.push_back(d);
      if (log_json || compat_report) {
        std::cout << bt::format_diagnostics_json(cli_diags, false);
      } else {
        std::fprintf(stderr, "error[%s]: %s\n", err_code.c_str(), msg.c_str());
      }
      return exit_code_for(code, compat_exit_codes);
    };

    // Pre-scan output/exit mode flags so ANY error emits JSON regardless of flag order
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
        print_usage();
        return 0;
      } else if (a == "--print-schema") {
        print_schema = true;
      } else if (a == "--dump-xmp-json") {
        if (!next_val(dump_xmp_path)) return fail_fast(2, "MISSING_ARG", "--dump-xmp-json requires a file path");
      } else if (a == "--validate") {
        if (!next_val(validate_path)) return fail_fast(2, "MISSING_ARG", "--validate requires a file path");
      } else if (a == "--edit-json") {
        if (!next_val(edit_json_path)) return fail_fast(2, "MISSING_ARG", "--edit-json requires a file path");
      } else if (a == "--core") {
        in_core = true;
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
        std::string v;
        next_val(v);  // always FP32 HQ
      } else if (a == "--upscale") {
        std::string v;
        if (next_val(v)) upscale = parse_bool_str(v, false);
      } else if (a == "--icc-type") {
        next_val(icc_type_str);
      } else if (a == "--icc-file" || a == "--icc-intent" || a == "--style" ||
                 a == "--configdir" || a == "--cachedir" || a == "--tmpdir" || a == "--library") {
        std::string v;
        next_val(v);
      } else if (a == "--out-ext") {
        next_val(out_ext);
      } else if (a == "--luacmd") {
        return fail_fast(2, "UNSUPPORTED_FLAG",
                         "--luacmd is unsupported in blazingtable-cli (refusing darktable-cli's silent ignore)");
      } else if (a == "--conf") {
        std::string kv;
        if (!next_val(kv)) return fail_fast(2, "MISSING_ARG", "--conf requires key=value");
        auto eq = kv.find('=');
        if (eq == std::string::npos) {
          cli_diags.push_back({"warning", "INVALID_CONF", "", 0, "", 0, "", "Malformed --conf: " + kv});
        } else {
          std::string k = kv.substr(0, eq);
          std::string val = kv.substr(eq + 1);
          if (k == "plugins/imageio/format/jpeg/quality") {
            jpeg_quality = std::clamp(float(std::atof(val.c_str())) / 100.0f, 0.01f, 1.0f);
          } else if (k == "plugins/imageio/format/png/bpp") {
            png_bpp = std::atoi(val.c_str());
          } else if (k == "plugins/imageio/format/tiff/bpp") {
            tiff_bpp = std::atoi(val.c_str());
          } else if (k == "plugins/darkroom/rasterfile/root") {
            raster_root_conf = val;
          } else if (k == "opencl" || k == "opencl_device_priority" || k == "worker_threads") {
            // Accepted compat keys
          } else {
            cli_diags.push_back({"warning", "UNKNOWN_CONF_KEY", "", 0, "", 0, "",
                                 "Unknown --conf key '" + k + "' ignored"});
          }
        }
      } else if (a == "-d") {
        std::string v;
        next_val(v);
        verbose = true;
      } else if (a == "--verbose") {
        verbose = true;
      } else if (a == "--log-json") {
        log_json = true;
      } else if (a == "--compat-report") {
        compat_report = true;
      } else if (a == "--overwrite") {
        // Explicit overwrite confirmation (native default)
      } else if (a == "--no-sidecar-autoload") {
        no_sidecar_autoload = true;
      } else if (a == "--compat-exit-codes") {
        compat_exit_codes = true;
      } else if (a == "--dt-target") {
        next_val(dt_target);
      } else if (a.rfind("--on-unsupported=", 0) == 0) {
        std::string p = a.substr(17);
        if (p == "warn") unsup_policy = bt::UnsupportedPolicy::Warn;
        else if (p == "ignore") unsup_policy = bt::UnsupportedPolicy::Ignore;
        else unsup_policy = bt::UnsupportedPolicy::Error;
      } else if (a == "--p3") {
        display_p3 = true;
      } else if (a == "--ane") {
        use_ane = true;
      } else if (a == "--list-ai-models") {
        list_ai_models = true;
      } else if (a == "--ai-mask") {
        if (!next_val(cli_ai_mask_arg)) return fail_fast(2, "MISSING_ARG", "--ai-mask requires subject|point:x,y|box:x0,y0,x1,y1");
      } else if (a == "--ai-mask-out") {
        if (!next_val(cli_ai_mask_out)) return fail_fast(2, "MISSING_ARG", "--ai-mask-out requires output PNG path");
      } else if (a == "--ai-raw-denoise") {
        cli_ai_raw_denoise = true;
        if (i + 1 < argc && (std::isdigit(uint8_t(argv[i + 1][0])) || argv[i + 1][0] == '.')) {
          cli_ai_raw_denoise_str = std::clamp(float(std::atof(argv[++i])), 0.05f, 1.0f);
        }
      } else if (a == "--ai-denoise") {
        cli_ai_rgb_denoise = true;
        if (i + 1 < argc && (std::isdigit(uint8_t(argv[i + 1][0])) || argv[i + 1][0] == '.')) {
          cli_ai_rgb_denoise_str = std::clamp(float(std::atof(argv[++i])), 0.05f, 1.0f);
        }
      } else if (a == "--ai-detail") {
        std::string v;
        if (next_val(v)) cli_ai_detail = std::clamp(float(std::atof(v.c_str())), 0.0f, 1.0f);
      } else if (a == "--ai-upscale") {
        std::string v;
        if (!next_val(v)) return fail_fast(2, "MISSING_ARG", "--ai-upscale requires 2 or 4");
        int sc = std::atoi(v.c_str());
        if (sc != 2 && sc != 4) return fail_fast(2, "INVALID_ARG", "--ai-upscale scale must be 2 or 4");
        cli_ai_upscale = uint32_t(sc);
      } else if (a == "--no-fusion") {
        enable_fusion = false;
      } else if (a == "--quality") {
        std::string v;
        if (next_val(v)) jpeg_quality = std::clamp(float(std::atof(v.c_str())), 0.01f, 1.0f);
      } else if (!in_core && !a.empty() && a[0] != '-') {
        pos.push_back(a);
      } else if (!a.empty() && a[0] == '-') {
        return fail_fast(2, "UNKNOWN_FLAG", "Unknown flag: " + a);
      }
    }

    // -------------------------------------------------------------------------
    // Pre-Init Instant Subcommands (< 5 ms, zero Metal init!)
    // -------------------------------------------------------------------------
    if (list_ai_models) {
      std::cout << bt::list_ai_models_json();
      return 0;
    }
    if (print_schema) {
      std::cout << bt::get_edit_json_schema();
      return 0;
    }

    bt::XmpParseOptions parse_opts;
    parse_opts.unsupported_policy = unsup_policy;
    parse_opts.raster_root_override = raster_root_conf;

    if (!dump_xmp_path.empty()) {
      if (!std::filesystem::exists(dump_xmp_path)) {
        return fail_fast(2, "FILE_NOT_FOUND", "XMP file not found: " + dump_xmp_path);
      }
      std::string out_json, err;
      if (!bt::dump_xmp_to_json(dump_xmp_path, out_json, err, parse_opts)) {
        return fail_fast(2, "XMP_DUMP_FAILED", err);
      }
      std::cout << out_json;
      return 0;
    }

    if (!validate_path.empty()) {
      if (!std::filesystem::exists(validate_path)) {
        return fail_fast(2, "FILE_NOT_FOUND", "File not found: " + validate_path);
      }
      bt::PipeState st;
      std::string err;
      bool ok = false;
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

    // -------------------------------------------------------------------------
    // Resolve positional arguments: <input> [<xmp>] <output>
    // -------------------------------------------------------------------------
    if (pos.size() < 2) {
      return fail_fast(2, "MISSING_POSITIONAL",
                       "Expected <input> [<sidecar.xmp>] <output>");
    }
    const std::string input_path = pos[0];
    std::string xmp_path;
    std::string output_path;
    if (pos.size() >= 3) {
      xmp_path = pos[1];
      output_path = pos[2];
    } else {
      output_path = pos[1];
      if (!no_sidecar_autoload && edit_json_path.empty()) {
        std::string candidate = input_path + ".xmp";
        if (std::filesystem::exists(candidate)) xmp_path = candidate;
      }
    }

    // Pre-init file existence checks (< 1 ms vs darktable's 2.33 s!)
    if (!std::filesystem::exists(input_path)) {
      return fail_fast(2, "INPUT_NOT_FOUND", "Input image not found: " + input_path);
    }
    if (!xmp_path.empty() && !std::filesystem::exists(xmp_path)) {
      return fail_fast(2, "XMP_NOT_FOUND", "XMP sidecar not found: " + xmp_path);
    }
    if (!edit_json_path.empty() && !std::filesystem::exists(edit_json_path)) {
      return fail_fast(2, "EDIT_JSON_NOT_FOUND", "Edit JSON not found: " + edit_json_path);
    }

    // Pre-init XMP / JSON parse check BEFORE waking Metal!
    bt::PipeState state;
    state.enable_fusion = enable_fusion;
    state.upscale = upscale;
    state.ane.enabled = use_ane;
    state.ane.ai_subject_mask = use_ane;

    std::string err;
    std::string compiled_xmp_xml;
    std::string write_xmp_path;

    if (!xmp_path.empty() && edit_json_path.empty()) {
      if (!bt::parse_darktable_xmp(xmp_path, state, err, parse_opts)) {
        for (const auto& d : state.diagnostics) cli_diags.push_back(d);
        if (log_json || compat_report) {
          std::cout << bt::format_diagnostics_json(cli_diags, false, xmp_path);
        } else {
          std::fprintf(stderr, "XMP validation error (%s): %s\n", xmp_path.c_str(), err.c_str());
        }
        return exit_code_for(3, compat_exit_codes);
      }
    }

    // -------------------------------------------------------------------------
    // Initialize Apple Silicon Metal 4 FP32 Engine & Load Image
    // -------------------------------------------------------------------------
    bt::MetalEngine engine;
    if (!engine.init(bt::resolve_metallib_path(), err)) {
      return fail_fast(4, "METAL_INIT_FAILED", err);
    }
    if (!raster_root_conf.empty()) engine.set_raster_root_override(raster_root_conf);

    if (!engine.load_raw(input_path, err)) {
      return fail_fast(4, "IMAGE_LOAD_FAILED", err);
    }
    const auto& info = engine.raw_info();

    // Now that we know exact EXIF orientation & rawprepare sensor dimensions,
    // compile --edit-json (with automatic upright->sensor transform!) OR re-validate raster dims!
    parse_opts.expected_sensor_w = info.rawprepare_width;
    parse_opts.expected_sensor_h = info.rawprepare_height;

    if (!edit_json_path.empty()) {
      std::string jtxt;
      if (!read_file_all(edit_json_path, jtxt, err)) return fail_fast(2, "READ_FAILED", err);
      if (!bt::compile_edit_json(jtxt, std::filesystem::path(edit_json_path).parent_path().string(),
                                 &info, state, compiled_xmp_xml, write_xmp_path, err, parse_opts)) {
        for (const auto& d : state.diagnostics) cli_diags.push_back(d);
        if (log_json || compat_report) {
          std::cout << bt::format_diagnostics_json(cli_diags, false, edit_json_path);
        } else {
          std::fprintf(stderr, "Edit JSON error (%s): %s\n", edit_json_path.c_str(), err.c_str());
        }
        return exit_code_for(3, compat_exit_codes);
      }
      if (!write_xmp_path.empty()) {
        std::ofstream ofs(write_xmp_path);
        if (!ofs) return fail_fast(4, "WRITE_XMP_FAILED", "Cannot write sidecar: " + write_xmp_path);
        ofs << compiled_xmp_xml;
      }
    } else if (!xmp_path.empty() && !state.rasterfiles.empty()) {
      // Re-validate rasterfile exact sensor dimensions now that rawprepare dims are known
      bt::PipeState check_st;
      if (!bt::parse_darktable_xmp(xmp_path, check_st, err, parse_opts)) {
        for (const auto& d : check_st.diagnostics) cli_diags.push_back(d);
        if (log_json || compat_report) {
          std::cout << bt::format_diagnostics_json(cli_diags, false, xmp_path);
        } else {
          std::fprintf(stderr, "Raster validation error: %s\n", err.c_str());
        }
        return exit_code_for(3, compat_exit_codes);
      }
    }

    // Apply CLI color space overrides
    if (display_p3) {
      state.colorout.color_space = bt::OutputColorSpace::DisplayP3;
      state.colorout.display_p3 = true;
    }
    if (!icc_type_str.empty()) {
      std::string up = icc_type_str;
      std::transform(up.begin(), up.end(), up.begin(), ::toupper);
      if (up == "DISPLAYP3" || up == "DISPLAY_P3" || up == "P3") {
        state.colorout.color_space = bt::OutputColorSpace::DisplayP3;
        state.colorout.display_p3 = true;
      } else if (up == "ADOBERGB" || up == "ADOBE_RGB") {
        state.colorout.color_space = bt::OutputColorSpace::AdobeRGB;
        state.colorout.display_p3 = false;
      } else if (up == "REC2020" || up == "LIN_REC2020") {
        state.colorout.color_space = bt::OutputColorSpace::Rec2020;
        state.colorout.display_p3 = false;
      } else if (up == "SRGB") {
        state.colorout.color_space = bt::OutputColorSpace::SRGB;
        state.colorout.display_p3 = false;
      }
    }
    state.upscale = upscale;

    // Apply CLI v0.3.0 native AI overrides
    if (cli_ai_raw_denoise) {
      state.ane.enabled = true;
      state.ane.raw_denoise.enabled = true;
      state.ane.raw_denoise.strength = cli_ai_raw_denoise_str;
    }
    if (cli_ai_rgb_denoise) {
      state.ane.enabled = true;
      state.ane.rgb_denoise.enabled = true;
      state.ane.rgb_denoise.strength = cli_ai_rgb_denoise_str;
      state.ane.rgb_denoise.detail_recovery = cli_ai_detail;
    }
    if (cli_ai_upscale == 2u || cli_ai_upscale == 4u) {
      state.ane.enabled = true;
      state.ane.upscale.enabled = true;
      state.ane.upscale.scale = cli_ai_upscale;
    }
    if (!cli_ai_mask_arg.empty() || !cli_ai_mask_out.empty()) {
      state.ane.enabled = true;
      state.ane.mask.enabled = true;
      state.ane.mask.export_png_path = cli_ai_mask_out;
      if (cli_ai_mask_arg.rfind("point:", 0) == 0) {
        state.ane.mask.mode = "point";
        float px = 0.5f, py = 0.5f;
        std::sscanf(cli_ai_mask_arg.c_str() + 6, "%f,%f", &px, &py);
        state.ane.mask.points.push_back({px, py, 1});
      } else if (cli_ai_mask_arg.rfind("box:", 0) == 0) {
        state.ane.mask.mode = "box";
        float x0 = 0.2f, y0 = 0.2f, x1 = 0.8f, y1 = 0.8f;
        std::sscanf(cli_ai_mask_arg.c_str() + 4, "%f,%f,%f,%f", &x0, &y0, &x1, &y1);
        state.ane.mask.has_box = true;
        state.ane.mask.box[0] = x0; state.ane.mask.box[1] = y0;
        state.ane.mask.box[2] = x1; state.ane.mask.box[3] = y1;
      } else {
        state.ane.mask.mode = "subject";
      }
    }

    // Detect output format & bit depth
    std::string fmt_probe = out_ext.empty() ? output_path : ("file." + out_ext);
    int bpp_hint = png_bpp;
    {
      auto dot = fmt_probe.rfind('.');
      if (dot != std::string::npos) {
        std::string e = fmt_probe.substr(dot + 1);
        std::transform(e.begin(), e.end(), e.begin(), ::tolower);
        if (e == "tif" || e == "tiff") bpp_hint = tiff_bpp;
      }
    }
    const bt::ExportFormat fmt = bt::detect_export_format(fmt_probe, bpp_hint);
    const bool pack16 = (fmt == bt::ExportFormat::PNG16 || fmt == bt::ExportFormat::TIFF16);

    // Process on Apple Silicon Metal 4 FP32 GPU!
    bt::PipeStats stats{};
    if (!engine.process(state, vp_w, vp_h, pack16, stats, err)) {
      return fail_fast(4, "GPU_PROCESS_FAILED", err);
    }

    // Export via zero-copy Shared buffer
    double exp_ms = 0.0;
    if (!bt::export_image_media_engine(output_path, fmt, engine.output_pixels(),
                                       engine.output_width(), engine.output_height(),
                                       state.colorout.color_space, jpeg_quality, exp_ms, err)) {
      return fail_fast(4, "EXPORT_FAILED", err);
    }
    stats.export_ms = exp_ms;
    const double total_ms = now_ms() - t_boot;

    // Collect warnings
    for (const auto& d : state.diagnostics) cli_diags.push_back(d);

    if (log_json || compat_report) {
      std::ostringstream os;
      os << "{"
         << "\"ok\":true"
         << ",\"version\":\"" << BLAZINGTABLE_VERSION << "\""
         << ",\"input\":\"" << bt::json_escape(input_path) << "\""
         << ",\"output\":\"" << bt::json_escape(output_path) << "\""
         << ",\"is_rgb_input\":" << (info.is_rgb_input ? "true" : "false")
         << ",\"fp32_pipeline\":" << (stats.fp32_pipeline ? "true" : "false")
         << ",\"geometry\":{"
         << "\"raw_width\":" << info.raw_width << ",\"raw_height\":" << info.raw_height
         << ",\"rawprepare_width\":" << info.rawprepare_width << ",\"rawprepare_height\":" << info.rawprepare_height
         << ",\"exif_width\":" << info.exif_width << ",\"exif_height\":" << info.exif_height
         << ",\"exif_orientation\":" << info.exif_orientation
         << ",\"out_width\":" << stats.out_width << ",\"out_height\":" << stats.out_height << "}"
         << ",\"audit\":{\"nan_count\":" << stats.nan_count << ",\"inf_count\":" << stats.inf_count << "}"
         << ",\"timing_ms\":{\"load\":" << info.load_ms
         << ",\"gpu\":" << stats.gpu_ms
         << ",\"export\":" << stats.export_ms
         << ",\"total\":" << total_ms << "}"
         << ",\"dispatches\":" << stats.dispatch_count
         << ",\"mask_passes\":" << stats.mask_passes
         << ",\"ai\":{"
         << "\"used\":" << (stats.used_ane ? "true" : "false")
         << ",\"mask_backend\":\"" << bt::json_escape(stats.ai_mask_backend) << "\""
         << ",\"mask_ms\":" << stats.ai_mask_ms
         << ",\"raw_denoise_backend\":\"" << bt::json_escape(stats.ai_raw_denoise_backend) << "\""
         << ",\"rgb_denoise_backend\":\"" << bt::json_escape(stats.ai_rgb_denoise_backend) << "\""
         << ",\"upscale_backend\":\"" << bt::json_escape(stats.ai_upscale_backend) << "\"}"
         << ",\"exposure_instances\":" << std::max<size_t>(state.exposure_instances.size(), state.exposure.enabled ? 1 : 0)
         << ",\"colorbalancergb_instances\":" << std::max<size_t>(state.colorbalancergb_instances.size(), state.colorbalancergb.enabled ? 1 : 0)
         << ",\"rasterfiles\":" << state.rasterfiles.size()
         << ",\"opaque_entries\":" << state.opaque_entries.size()
         << ",\"warnings\":[";
      bool first_w = true;
      for (const auto& d : cli_diags) {
        if (!first_w) os << ",";
        first_w = false;
        os << "{\"severity\":\"" << bt::json_escape(d.severity)
           << "\",\"code\":\"" << bt::json_escape(d.code)
           << "\",\"message\":\"" << bt::json_escape(d.message) << "\"}";
      }
      os << "]}\n";
      std::cout << os.str();
    } else if (verbose || !cli_diags.empty()) {
      for (const auto& d : cli_diags) {
        std::fprintf(stderr, "warning[%s]: %s\n", d.code.c_str(), d.message.c_str());
      }
      std::printf(
          "[blazingtable %s] %s (%ux%u -> %ux%u FP32)\n"
          "  load=%.1f ms | gpu=%.2f ms (%u dispatches, %u masks) | export=%.1f ms | total=%.1f ms\n"
          "  audit: nan=%u inf=%u | rss=%.1f MB -> %s\n",
          BLAZINGTABLE_VERSION, input_path.c_str(), info.width, info.height,
          stats.out_width, stats.out_height, info.load_ms, stats.gpu_ms,
          stats.dispatch_count, stats.mask_passes, stats.export_ms, total_ms,
          stats.nan_count, stats.inf_count, stats.peak_rss_mb, output_path.c_str());
    } else {
      std::printf(
          "[blazingtable %s] %s -> %s (%ux%u, gpu=%.2f ms, total=%.1f ms, nan=%u, inf=%u)\n",
          BLAZINGTABLE_VERSION, input_path.c_str(), output_path.c_str(),
          stats.out_width, stats.out_height, stats.gpu_ms, total_ms,
          stats.nan_count, stats.inf_count);
    }

    return 0;
  }
}
