// blazingtable render — the native RAW -> image renderer.
//
//   blazingtable render <input> [<grade.btgrade>] <output> [flags]
//   blazingtable render --import <path> [--import ...] <output_dir> [flags]
//   blazingtable render --edit-json <spec.json> <input> <output>
//   blazingtable render --dump-grade-json <grade.btgrade>
//   blazingtable render --validate <spec.json|grade.btgrade>
//
// The grade is Blazingtable's own `.btgrade` sidecar: there is no legacy XML
// sidecar path, no vendor style file and no vendor target matrix. The `ops`
// array in `.btgrade` is byte-for-byte the declarative `--edit-json` contract,
// so there is exactly one op schema and one lowering (`core/module_catalog.h`).

#include "cli/cli.h"
#include "cli/cli_parse.h"
#include "cli/stdout_guard.h"

#include "core/btgrade_codec.h"
#include "core/module_catalog.h"
#include "core/raw_loader.h"
#include "core/scene_intel.h"
#include "core/sidecar_mode.h"
#include "core/xmp_sidecar.h"
#include "silicon/ai_residency.h"
#include "silicon/ane_engine.h"
#include "silicon/media_export.h"
#include "silicon/model_manager.h"
#include "silicon/icc_softproof.h"  // P18 Track C — ColorSync ICC soft-proof LUT
#include "silicon/neural_denoise_sr.h"
#include "studio/grade_graph.h"
#include "studio/session_host.h"

// WHY: macOS runs the compute stage through MetalEngine and overlaps CoreML prewarm on a
// WHY: GCD queue. Every other host (portable C++20 + HIP) drives bt::HipEngine through the
// WHY: same bt::ComputeEngine contract and has no CoreML residency to overlap.
#if defined(__APPLE__)
#include "metal/metal_engine.h"
#import <Foundation/Foundation.h>
#include <dispatch/dispatch.h>
#else
#include "hip/hip_engine.h"
#include "platform/platform_compat.h"
#endif

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <csignal>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <poll.h>
#include <set>
#include <sstream>
#include <string>
#include <unistd.h>
#include <vector>

namespace {
static int32_t parse_icc_intent(const std::string& s) {
  std::string u = s;
  std::transform(u.begin(), u.end(), u.begin(), ::toupper);
  if (u == "RELATIVE_COLORIMETRIC" || u == "RELATIVE") return 1;
  if (u == "SATURATION") return 2;
  if (u == "ABSOLUTE_COLORIMETRIC" || u == "ABSOLUTE") return 3;
  return 0;  // PERCEPTUAL
}

#if defined(__APPLE__)
struct PrewarmGuard {
  dispatch_group_t grp = nil;
  bool active = false;

  void wait() {
    if (active && grp) {
      dispatch_group_wait(grp, DISPATCH_TIME_FOREVER);
      active = false;
    }
  }

  ~PrewarmGuard() { wait(); }
};
#else
// WHY: CoreML residency does not exist on the portable backend (BT_COREML_ENABLED=0), so
// WHY: there is no asynchronous model load to wait for and no group to join.
struct PrewarmGuard {
  void wait() {}
};
#endif

}  // namespace

#if defined(__APPLE__)
namespace {

// SAFETY: the warm-session listener is the only resident process and must exit
// SAFETY: cleanly on SIGTERM/SIGINT, so the socket is unlinked and a stale socket
// SAFETY: never blocks a respawn. The handler only flips a sig_atomic_t flag and
// SAFETY: writes one byte to a non-blocking self-pipe: no stop(), no join, no lock
// SAFETY: runs in signal context. The main thread does the shutdown work.
volatile sig_atomic_t g_warm_signal_received = 0;
int g_warm_signal_pipe[2] = {-1, -1};

void on_warm_signal(int) {
  g_warm_signal_received = 1;
  const int wfd = g_warm_signal_pipe[1];
  if (wfd >= 0) {
    const char b = 1;
    const ssize_t n = ::write(wfd, &b, 1);
    (void)n;
  }
}

/// Installs `handler` without SA_RESTART so a blocking poll() returns EINTR
/// instead of being transparently restarted.
bool install_warm_signal(int sig, void (*handler)(int)) {
  struct sigaction sa {};
  sa.sa_handler = handler;
  sigemptyset(&sa.sa_mask);
  sa.sa_flags = 0;
  return ::sigaction(sig, &sa, nullptr) == 0;
}

}  // namespace
#endif  // __APPLE__ — warm-session self-pipe signal plumbing

namespace bt {
namespace cli {

int run_render(int argc, char** argv) {
  const double t_boot = now_ms();
  BT_CLI_SCOPE {
    if (argc < 2) { print_usage(); return 1; }

    std::vector<std::string> pos;
    std::vector<std::string> import_paths;
    std::string dump_grade_path;
    std::string validate_path;
    bool validate_flag = false;
    std::string edit_json_path;
    std::string icc_type_str;
    std::string icc_file_path;
    std::string icc_intent_str;
    // P18 Track C — ICC soft-proofing + out-of-gamut overlay verification
    std::string cli_soft_proof;
    bool cli_gamut_warning = false;
    std::string out_ext;

    uint32_t vp_w = 0, vp_h = 0;
    long long cli_ai_cache_mb = -1;   // < 0 = keep the Warm-AI default budget
    long long cli_ai_idle_sec = -1;   // < 0 = keep the Warm-AI default idle TTL
    bool upscale = false;
    bool display_p3 = false;
    bool enable_fusion = true;
    bool use_ane = false;
    bool export_masks = false;
    bool log_json = false;
    bool verbose = false;
    bool no_grade_autoload = false;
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
    bool cli_ai_mask_set = false;
    bt::AiMaskSpec cli_ai_mask_spec{};
    std::string cli_ai_mask_out;
    std::string cli_ai_mask_overlay;
    std::string session_name;
    std::string serve_session;
    bool live_push = false;
    bool daemon_stop = false;
    bool no_disk_write = false;
    std::vector<std::string> match_look_refs;
    std::string match_groups_str = "normalize,tone,color";
    bool force_match = false;
    bool auto_grade = false;
    float look_impact = 1.0f;
    std::string cli_write_grade;
    bt::SidecarMode sidecar_mode = bt::SidecarMode::BtGrade;
    std::string written_btgrade_path;
    std::string written_xmp_path;
    bool cli_hdr_gainmap = false;
    bool cli_hdr_pq = false;
    float cli_hdr_headroom = 2.5f;
    bool cli_auto_lens = false;
    float jpeg_quality = 0.95f;
    int png_bpp = 16;
    int tiff_bpp = 16;
    std::vector<bt::DiagnosticIssue> cli_diags;

    for (int i = 1; i < argc; ++i) {
      std::string a = argv[i];
      if (a == "--log-json" || a == "--json") log_json = true;
    }

    // Isolate POSIX fd 1 (stdout) while executing in JSON mode so Apple CoreML /
    // E5RT / Metal / LibRaw C++ internals writing directly to fd 1 route to
    // stderr and can never corrupt structured JSON output.
    StdoutJsonGuard json_guard(log_json);
    auto emit_json = [&](const std::string& payload) {
      json_guard.write_json(payload);
    };

    auto fail_fast = [&](int code, const std::string& err_code, const std::string& msg) -> int {
      bt::DiagnosticIssue d{"error", err_code, "", 0, "", 0, "", msg};
      cli_diags.push_back(d);
      if (log_json) emit_json(bt::format_diagnostics_json(cli_diags, false));
      else std::fprintf(stderr, "error[%s]: %s\n", err_code.c_str(), msg.c_str());
      return code;
    };

    for (int i = 1; i < argc; ++i) {
      std::string a = argv[i];
      auto next_val = [&](std::string& dst) -> bool {
        if (i + 1 >= argc) return false;
        dst = argv[++i];
        return true;
      };

      if (a == "--version" || a == "-v") {
#if defined(__APPLE__)
        std::printf("%s %s (Apple Silicon Metal 4 FP32)\n", kBinaryName, BLAZINGTABLE_VERSION);
#else
        std::printf("%s %s (portable C++20, %s compute, %s decide)\n", kBinaryName,
                    BLAZINGTABLE_VERSION, kComputeBackendName, kDecisionBackendName);
#endif
        return kExitOk;
      } else if (a == "--help" || a == "-h") {
        if (i + 1 < argc && argv[i + 1][0] != '-') {
          print_help_subtopic(argv[i + 1]);
          return kExitOk;
        }
        print_render_usage(stdout);
        return kExitOk;
      } else if (a == "--print-schema") {
        print_schema = true;
      } else if (a == "--list-ai-models") {
        list_ai_models = true;
      } else if (a == "--dump-grade-json") {
        if (!next_val(dump_grade_path)) return fail_fast(kExitUsage, "MISSING_ARG", "--dump-grade-json requires a .btgrade path");
      } else if (a == "--validate") {
        // A following flag-like token is never a file argument, so
        // "--validate --log-json" combines both flags instead of trying to
        // validate a file named "--log-json".
        if (i + 1 < argc && argv[i + 1][0] != '-') {
          validate_path = argv[++i];
        } else {
          validate_flag = true;
        }
      } else if (a == "--edit-json") {
        if (!next_val(edit_json_path)) return fail_fast(kExitUsage, "MISSING_ARG", "--edit-json requires a file path");
      } else if (a == "--import") {
        std::string p;
        if (!next_val(p)) return fail_fast(kExitUsage, "MISSING_ARG", "--import requires a file or directory");
        import_paths.push_back(p);
      } else if (a == "--width") {
        std::string v;
        if (!next_val(v)) return fail_fast(kExitUsage, "MISSING_ARG", "--width requires an integer");
        if (!parse_strict_u32(v.c_str(), vp_w)) {
          return fail_fast(kExitUsage, "INVALID_ARG", "--width needs a non-negative integer");
        }
      } else if (a == "--height") {
        std::string v;
        if (!next_val(v)) return fail_fast(kExitUsage, "MISSING_ARG", "--height requires an integer");
        if (!parse_strict_u32(v.c_str(), vp_h)) {
          return fail_fast(kExitUsage, "INVALID_ARG", "--height needs a non-negative integer");
        }
      } else if (a == "--vp") {
        std::string v;
        if (!next_val(v)) return fail_fast(kExitUsage, "MISSING_ARG", "--vp requires WxH");
        if (!parse_strict_viewport(v.c_str(), vp_w, vp_h)) {
          return fail_fast(kExitUsage, "INVALID_ARG", "--vp needs WxH (two non-negative integers)");
        }
      } else if (a == "--hq" || a == "--apply-custom-presets") {
        std::string v; next_val(v);
      } else if (a == "--bpp") {
        std::string v;
        if (!next_val(v)) return fail_fast(kExitUsage, "MISSING_ARG", "--bpp requires 8 or 16");
        int64_t b = 0;
        if (!parse_strict_i64(v.c_str(), b) || (b != 8 && b != 16)) {
          return fail_fast(kExitUsage, "INVALID_ARG", "--bpp must be 8 or 16");
        }
        png_bpp = int(b);
        tiff_bpp = int(b);
      } else if (a == "--upscale") {
        std::string v; if (next_val(v)) upscale = parse_bool_str(v, false);
      } else if (a == "--export_masks") {
        std::string v; if (next_val(v)) export_masks = parse_bool_str(v, true);
      } else if (a == "--icc-type") {
        next_val(icc_type_str);
      } else if (a == "--icc-file") {
        if (!next_val(icc_file_path)) return fail_fast(kExitUsage, "MISSING_ARG", "--icc-file requires a path");
      } else if (a == "--icc-intent") {
        next_val(icc_intent_str);
      } else if (a == "--soft-proof") {
        if (!next_val(cli_soft_proof)) return fail_fast(kExitUsage, "MISSING_ARG", "--soft-proof requires srgb|display-p3|adobe-rgb|rec2020|/path/to.icc");
      } else if (a == "--gamut-warning") { cli_gamut_warning = true;
      } else if (a == "--out-ext") {
        next_val(out_ext);
        if (!out_ext.empty() && out_ext[0] == '.') out_ext.erase(out_ext.begin());
      } else if (a == "-d") {
        std::string v; next_val(v); verbose = true;
      } else if (a == "--verbose") { verbose = true;
      } else if (a == "--log-json" || a == "--json") { log_json = true;
      } else if (a == "--overwrite") {
      } else if (a == "--no-grade-autoload") { no_grade_autoload = true;
      } else if (a == "--p3") { display_p3 = true;
      } else if (a == "--ane") { use_ane = true;
      } else if (a == "--ai-mask") {
        if (!next_val(cli_ai_mask_arg)) return fail_fast(kExitUsage, "MISSING_ARG", "--ai-mask requires subject|background|sky|skin|hair|eyes|teeth|clothes|point:x,y|box:x0,y0,x1,y1|text:<prompt>|exemplar:x0,y0,x1,y1");
        cli_ai_mask_set = true;
      } else if (a == "--ai-mask-out") {
        if (!next_val(cli_ai_mask_out)) return fail_fast(kExitUsage, "MISSING_ARG", "--ai-mask-out requires output PNG path");
      } else if (a == "--ai-mask-overlay") {
        if (!next_val(cli_ai_mask_overlay)) return fail_fast(kExitUsage, "MISSING_ARG", "--ai-mask-overlay requires output JPG/PNG path");
      } else if (a == "--ai-raw-denoise") {
        cli_ai_raw_denoise = true;
        // WHY: the strength token is optional; a following flag never consumes it.
        if (i + 1 < argc && argv[i + 1][0] != '-') {
          double strength = 0.0;
          if (!parse_strict_double_range(argv[++i], 0.05, 1.0, strength)) {
            return fail_fast(kExitUsage, "INVALID_ARG",
                             "--ai-raw-denoise strength needs a finite number in [0.05, 1.0]");
          }
          cli_ai_raw_denoise_str = float(strength);
        }
      } else if (a == "--ai-raw-blend") {
        std::string v;
        if (!next_val(v)) return fail_fast(kExitUsage, "MISSING_ARG", "--ai-raw-blend requires a number in [0.0, 1.0]");
        double blend = 0.0;
        if (!parse_strict_double_range(v.c_str(), 0.0, 1.0, blend)) {
          return fail_fast(kExitUsage, "INVALID_ARG", "--ai-raw-blend needs a finite number in [0.0, 1.0]");
        }
        cli_ai_raw_denoise_blend = float(blend);
      } else if (a == "--ai-denoise") {
        cli_ai_rgb_denoise = true;
        // WHY: the strength token is optional; a following flag never consumes it.
        if (i + 1 < argc && argv[i + 1][0] != '-') {
          double strength = 0.0;
          if (!parse_strict_double_range(argv[++i], 0.05, 1.0, strength)) {
            return fail_fast(kExitUsage, "INVALID_ARG",
                             "--ai-denoise strength needs a finite number in [0.05, 1.0]");
          }
          cli_ai_rgb_denoise_str = float(strength);
        }
      } else if (a == "--ai-detail") {
        std::string v;
        if (!next_val(v)) return fail_fast(kExitUsage, "MISSING_ARG", "--ai-detail requires a number in [0.0, 1.0]");
        double detail = 0.0;
        if (!parse_strict_double_range(v.c_str(), 0.0, 1.0, detail)) {
          return fail_fast(kExitUsage, "INVALID_ARG", "--ai-detail needs a finite number in [0.0, 1.0]");
        }
        cli_ai_detail = float(detail);
      } else if (a == "--ai-upscale") {
        std::string v;
        if (!next_val(v)) return fail_fast(kExitUsage, "MISSING_ARG", "--ai-upscale requires 2 or 4");
        int64_t sc = 0;
        if (!parse_strict_i64(v.c_str(), sc) || (sc != 2 && sc != 4)) {
          return fail_fast(kExitUsage, "INVALID_ARG", "--ai-upscale scale must be 2 or 4");
        }
        cli_ai_upscale = uint32_t(sc);
      } else if (a == "--ai-upscale-sharpness") {
        std::string v;
        if (!next_val(v)) {
          return fail_fast(kExitUsage, "MISSING_ARG", "--ai-upscale-sharpness requires a number in [0.0, 1.0]");
        }
        double sharp = 0.0;
        if (!parse_strict_double_range(v.c_str(), 0.0, 1.0, sharp)) {
          return fail_fast(kExitUsage, "INVALID_ARG", "--ai-upscale-sharpness needs a finite number in [0.0, 1.0]");
        }
        cli_ai_upscale_sharpness = float(sharp);
      } else if (a == "--ai-cache-mb" || a == "--ai-idle-sec") {
        std::string v;
        if (!next_val(v)) {
          return fail_fast(kExitUsage, "MISSING_ARG", a + " requires a non-negative integer");
        }
        int64_t n = 0;
        if (!parse_strict_i64_range(v.c_str(), 0, INT64_MAX, n)) {
          return fail_fast(kExitUsage, "INVALID_ARG", a + " needs a non-negative integer");
        }
        if (a == "--ai-cache-mb") cli_ai_cache_mb = n;
        else cli_ai_idle_sec = n;
      } else if (a == "--session") {
        if (!next_val(session_name)) return fail_fast(kExitUsage, "MISSING_ARG", "--session requires a session name");
      } else if (a == "--serve-session") {
        // WHY: this process becomes the resident Metal engine that
        // WHY: `render --session <name>` talks to. Spawned by session_request().
        if (!next_val(serve_session)) return fail_fast(kExitUsage, "MISSING_ARG", "--serve-session requires a session name");
      } else if (a == "--live-push") {
        live_push = true;
        if (session_name.empty()) session_name = "desktop";
      } else if (a == "--daemon-stop") {
        daemon_stop = true;
      } else if (a == "--no-disk-write") {
        no_disk_write = true;
      } else if (a == "--match-look") {
        std::string v; if (!next_val(v)) return fail_fast(kExitUsage, "MISSING_ARG", "--match-look requires a reference image");
        match_look_refs.push_back(v);
      } else if (a == "--match-groups") {
        if (!next_val(match_groups_str)) return fail_fast(kExitUsage, "MISSING_ARG", "--match-groups requires comma-separated subset of normalize,tone,color");
      } else if (a == "--force-match") {
        force_match = true;
      } else if (a == "--auto-grade") {
        auto_grade = true;
      } else if (a == "--impact") {
        std::string v;
        if (!next_val(v)) return fail_fast(kExitUsage, "MISSING_ARG", "--impact requires a number in [0.0, 1.25]");
        double impact = 0.0;
        if (!parse_strict_double_range(v.c_str(), 0.0, 1.25, impact)) {
          return fail_fast(kExitUsage, "INVALID_ARG", "--impact needs a finite number in [0.0, 1.25]");
        }
        look_impact = float(impact);
      } else if (a == "--write-grade") {
        if (!next_val(cli_write_grade)) return fail_fast(kExitUsage, "MISSING_ARG", "--write-grade requires an output .btgrade path");
    } else if (a == "--sidecar") {
        std::string v;
        if (!next_val(v)) return fail_fast(kExitUsage, "MISSING_ARG", "--sidecar requires btgrade|xmp|both");
        if (!bt::parse_sidecar_mode(v, sidecar_mode))
          return fail_fast(kExitUsage, "INVALID_ARG", "--sidecar accepts only btgrade|xmp|both");
      } else if (a == "--hdr-gainmap") {
        cli_hdr_gainmap = true;
      } else if (a == "--hdr-pq") {
        cli_hdr_pq = true;
      } else if (a == "--hdr-headroom") {
        std::string v;
        if (!next_val(v)) return fail_fast(kExitUsage, "MISSING_ARG", "--hdr-headroom requires a number in [0.5, 4.0]");
        double headroom = 0.0;
        if (!parse_strict_double_range(v.c_str(), 0.5, 4.0, headroom)) {
          return fail_fast(kExitUsage, "INVALID_ARG", "--hdr-headroom needs a finite number in [0.5, 4.0]");
        }
        cli_hdr_headroom = float(headroom);
      } else if (a == "--auto-lens") {
        cli_auto_lens = true;
      } else if (a == "--no-fusion") { enable_fusion = false;
      } else if (a == "--quality") {
        std::string v;
        if (!next_val(v)) {
          return fail_fast(kExitUsage, "MISSING_ARG", "--quality requires a number in [0.01, 1.0] or [1, 100]");
        }
        double q = 0.0;
        if (!parse_strict_double_range(v.c_str(), 0.01, 100.0, q)) {
          return fail_fast(kExitUsage, "INVALID_ARG", "--quality needs a finite number in [0.01, 1.0] or [1, 100]");
        }
        // WHY: the flag has always accepted both a JPEG fraction (0.98) and a
        // WHY: percentage (92); any value above 1 is a percentage.
        jpeg_quality = float(q > 1.0 ? q / 100.0 : q);
      } else if (!a.empty() && a[0] != '-') {
        pos.push_back(a);
      } else if (!a.empty() && a[0] == '-') {
        return fail_fast(kExitUsage, "UNKNOWN_FLAG", "Unknown flag: " + a);
      }
    }

    // Validate --ai-mask strictly before any RAW decode, Metal init, or file write.
    if (cli_ai_mask_set) {
      std::string ai_code, ai_err;
      if (!bt::parse_cli_ai_mask_arg(cli_ai_mask_arg, cli_ai_mask_spec, ai_code, ai_err)) {
        return fail_fast(kExitGradeRejected, ai_code.c_str(), "[" + ai_code + "] " + ai_err);
      }
    }

    // Warm-AI residency limits apply to every render this process performs (and to
    // the warm-session listener below), so the CoreML budget is one decision.
    if (cli_ai_cache_mb >= 0 || cli_ai_idle_sec >= 0) {
      const bt::AiResidency::Limits cur = bt::AiResidency::limits();
      bt::AiResidency::set_limits(
          cli_ai_cache_mb >= 0 ? uint64_t(cli_ai_cache_mb) : cur.budget_mb,
          cli_ai_idle_sec >= 0 ? uint64_t(cli_ai_idle_sec) : cur.idle_sec);
    }

    // WHY: the warm-session listener is the ONLY resident process Blazingtable
    // WHY: has; there is no separate daemon binary.
    if (!serve_session.empty()) {
#if defined(__APPLE__)
      bt::cli::CliEngine eng;
      std::string derr;
      if (!cli_engine_init(eng, derr)) {
        return fail_fast(kExitBackendUnavailable, kEngineInitFailedCode, derr);
      }
      bt::PipeState shared_state;
      shared_state.enable_fusion = true;
      std::string shared_raw_path;
      std::mutex shared_mutex;
      bt::SessionHost server(&eng, &shared_state, &shared_raw_path, &shared_mutex);
      if (::pipe(g_warm_signal_pipe) != 0) {
        return fail_fast(kExitFailure, "SIGNAL_PIPE_FAILED", std::strerror(errno));
      }
      ::fcntl(g_warm_signal_pipe[0], F_SETFD, FD_CLOEXEC);
      ::fcntl(g_warm_signal_pipe[1], F_SETFD, FD_CLOEXEC);
      ::fcntl(g_warm_signal_pipe[1], F_SETFL, O_NONBLOCK);
      install_warm_signal(SIGINT, on_warm_signal);
      install_warm_signal(SIGTERM, on_warm_signal);
      std::signal(SIGPIPE, SIG_IGN);
      if (!server.start(serve_session, derr)) {
        return fail_fast(kExitFailure, "SESSION_BIND_FAILED", derr);
      }
      // SAFETY: the main thread owns the shutdown: it sleeps in poll() on the
      // SAFETY: self-pipe the handler writes to, then runs stop() here where
      // SAFETY: joining the worker thread is safe. The handler itself only sets a
      // SAFETY: sig_atomic_t flag, so it never touches the listener or its locks.
      while (!g_warm_signal_received && server.is_running()) {
        struct pollfd pfd { g_warm_signal_pipe[0], POLLIN, 0 };
        const int pr = ::poll(&pfd, 1, 250);
        if (pr > 0 && (pfd.revents & POLLIN) != 0) {
          char drained[64];
          while (::read(g_warm_signal_pipe[0], drained, sizeof(drained)) > 0) {}
          break;
        }
        if (pr < 0 && errno != EINTR) break;
      }
      server.stop();
      ::close(g_warm_signal_pipe[0]);
      ::close(g_warm_signal_pipe[1]);
      g_warm_signal_pipe[0] = -1;
      g_warm_signal_pipe[1] = -1;
      return kExitOk;
#else
      // WHY: The resident warm-session host is the Metal engine server (studio/session_host.mm)
      // WHY: that owns the MTLDevice, the socket, the per-session lock and the worker thread; no
      // WHY: portable build compiles one. Fail loud here instead of binding a socket that could
      // WHY: never answer, and keep --session <name> itself working: that side is the plain Unix
      // WHY: socket client, which every build speaks.
      return fail_fast(kExitBackendUnavailable, "SESSION_HOST_UNAVAILABLE",
                       "serving a warm session needs the Apple Metal engine; this build can "
                       "attach to a warm session with --session but cannot host one");
#endif
    }

    // Pre-init instant subcommands (< 5 ms)
    if (list_ai_models) { emit_json(bt::format_models_list_json()); return kExitOk; }
    if (print_schema) { emit_json(bt::get_edit_spec_schema()); return kExitOk; }

    // Warm-session shutdown command
    if (daemon_stop) {
      std::string sname = session_name.empty() ? "default" : session_name;
      std::string resp, derr;
      if (!bt::session_request(sname, "{\"cmd\":\"shutdown\"}", resp, derr, false)) {
        return fail_fast(kExitUsage, "SESSION_NOT_RUNNING", derr);
      }
      if (log_json) emit_json(resp + "\n");
      return kExitOk;
    }

    // Live push to open Desktop app or warm daemon (120 Hz co-editing)
    if (live_push) {
      std::string edit_txt, derr;
      if (!edit_json_path.empty()) {
        if (!read_file_all(edit_json_path, edit_txt, derr)) return fail_fast(kExitUsage, "READ_FAILED", derr);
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
      if (!bt::session_request(session_name, req.str(), resp, derr, false)) {
        return fail_fast(kExitUsage, "LIVE_PUSH_FAILED", derr);
      }
      std::cout << resp << "\n";
      return (resp.find("\"ok\":true") != std::string::npos) ? kExitOk : kExitGradeRejected;
    }

    if (!dump_grade_path.empty()) {
      if (!std::filesystem::exists(dump_grade_path))
        return fail_fast(kExitUsage, "GRADE_NOT_FOUND", "Grade not found: " + dump_grade_path);
      bt::PipeState st; bt::BtGradeMeta meta; std::string err;
      if (!bt::load_btgrade_file(dump_grade_path, nullptr, st, meta, err))
        return fail_fast(kExitGradeRejected, "GRADE_DUMP_FAILED", err);
      emit_json(bt::emit_btgrade_document(st, meta));
      return kExitOk;
    }
    // Bare "--validate" (no file token follows it): validate the single
    // positional .btgrade/.json sidecar, or the positional grade of a full
    // render command pre-Metal; with neither, it is a usage error.
    if (validate_flag && validate_path.empty()) {
      if (pos.size() == 1) {
        validate_path = pos[0];
      } else if (pos.empty()) {
        return fail_fast(kExitUsage, "MISSING_ARG", "--validate requires a file path");
      }
      // pos.size() >= 2: render command; the explicit grade is validated
      // pre-Metal below and the render proceeds when it passes.
    }
    if (!validate_path.empty()) {
      if (!std::filesystem::exists(validate_path))
        return fail_fast(kExitUsage, "FILE_NOT_FOUND", "File not found: " + validate_path);
      bt::PipeState st; bt::BtGradeMeta meta; std::string err; bool ok = false;
      std::string ext = std::filesystem::path(validate_path).extension().string();
      std::transform(ext.begin(), ext.end(), ext.begin(), ::tolower);
      if (ext == ".json") {
        std::string txt;
        if (!read_file_all(validate_path, txt, err)) return fail_fast(kExitUsage, "READ_FAILED", err);
        ok = bt::lower_edit_spec(txt, nullptr, st, err);
      } else if (ext == bt::kBtGradeExtension) {
        ok = bt::load_btgrade_file(validate_path, nullptr, st, meta, err);
      } else {
        return fail_fast(kExitUsage, "UNSUPPORTED_SIDECAR",
                         "--validate expects a .btgrade sidecar or a declarative .json edit spec: " + validate_path);
      }
      // A rejected grade must say WHY. The loader already prefixes its reason with
      // a GRADE_* code; surface it as a structured diagnostic instead of an empty
      // array, so `--validate` is actionable without re-running the render.
      if (!ok && !err.empty() && st.diagnostics.empty()) {
        st.diagnostics.push_back({"error", bt::extract_grade_error_code(err, "GRADE_REJECTED"),
                                  "", 0, "", 0, "", err});
      }
      emit_json(bt::format_diagnostics_json(st.diagnostics, ok, validate_path));
      return ok ? kExitOk : kExitGradeRejected;
    }

    // Resolve batch/single inputs & output destination (supports --import, folder input, DIR output!)
    namespace fs = std::filesystem;
    std::vector<std::string> inputs;
    std::string explicit_grade;
    std::string output_dest;

    if (!import_paths.empty()) {
      for (const auto& ip : import_paths) {
        if (!fs::exists(ip)) return fail_fast(kExitUsage, "INPUT_NOT_FOUND", "--import path not found: " + ip);
        collect_images_from_path(ip, inputs);
      }
      if (pos.size() >= 2) { explicit_grade = pos[0]; output_dest = pos[1]; }
      else if (pos.size() == 1) { output_dest = pos[0]; }
      else return fail_fast(kExitUsage, "MISSING_POSITIONAL", "Expected output file or directory");
    } else {
      if (pos.size() < 2) return fail_fast(kExitUsage, "MISSING_POSITIONAL", "Expected <input> [<grade.btgrade>] <output>");
      if (!fs::exists(pos[0])) return fail_fast(kExitUsage, "INPUT_NOT_FOUND", "Input image or folder not found: " + pos[0]);
      collect_images_from_path(pos[0], inputs);
      if (pos.size() >= 3) { explicit_grade = pos[1]; output_dest = pos[2]; }
      else if (pos.size() == 2) { output_dest = pos[1]; }
      else return fail_fast(kExitUsage, "MISSING_POSITIONAL", "Expected <input> [<grade.btgrade>] <output>");
    }

    if (inputs.empty()) return fail_fast(kExitUsage, "NO_IMAGES", "No supported image files found in input");
    if (!explicit_grade.empty() && !fs::exists(explicit_grade))
      return fail_fast(kExitUsage, "GRADE_NOT_FOUND", "Grade sidecar not found: " + explicit_grade);
    if (!edit_json_path.empty() && !fs::exists(edit_json_path)) return fail_fast(kExitUsage, "EDIT_JSON_NOT_FOUND", "Edit JSON not found: " + edit_json_path);
    if (!icc_file_path.empty() && !fs::exists(icc_file_path)) return fail_fast(kExitUsage, "ICC_NOT_FOUND", "ICC profile file not found: " + icc_file_path);
    // P18 Track C — resolve/validate the soft-proof target before Metal init so an
    // unreadable or unknown ICC profile fails loudly with zero work done.
    if (!cli_soft_proof.empty()) {
      std::string slabel, sicc, serr;
      if (!bt::softproof_resolve_target(cli_soft_proof, std::string(), slabel, sicc, serr)) {
        return fail_fast(kExitUsage, "SOFT_PROOF_PROFILE_INVALID", serr);
      }
    }

    // Pre-init: validate an explicit grade or --edit-json BEFORE Metal init
    // and BEFORE creating output directories, so rejected grades fail in
    // microseconds with exit 3 and zero outputs created.
    auto emit_grade_rejection = [&](const std::string& src_path,
                                    const bt::PipeState& bad_st,
                                    const std::string& perr) {
      for (const auto& d : bad_st.diagnostics) cli_diags.push_back(d);
      if (cli_diags.empty() && !perr.empty()) {
        cli_diags.push_back({"error", bt::extract_grade_error_code(perr), "", 0, "", 0, "", perr});
      }
      if (log_json) emit_json(bt::format_diagnostics_json(cli_diags, false, src_path));
      else std::fprintf(stderr, "Grade validation error (%s): %s\n", src_path.c_str(), perr.c_str());
      return kExitGradeRejected;
    };
    bt::PipeState prewarm_seed_state;
    bool has_prewarm_seed = false;
    if (!explicit_grade.empty() && edit_json_path.empty()) {
      bt::BtGradeMeta check_meta;
      std::string perr;
      if (!bt::load_btgrade_file(explicit_grade, nullptr, prewarm_seed_state, check_meta, perr)) {
        return emit_grade_rejection(explicit_grade, prewarm_seed_state, perr);
      }
      has_prewarm_seed = true;
    }
    if (!edit_json_path.empty()) {
      prewarm_seed_state = bt::PipeState{};
      std::string jtxt, jerr;
      if (!read_file_all(edit_json_path, jtxt, jerr)) return fail_fast(kExitUsage, "READ_FAILED", jerr);
      if (!bt::lower_edit_spec(jtxt, nullptr, prewarm_seed_state, jerr)) {
        return emit_grade_rejection(edit_json_path, prewarm_seed_state, jerr);
      }
      has_prewarm_seed = true;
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
      std::string abs_grade = explicit_grade.empty() ? "" : fs::weakly_canonical(explicit_grade).string();
      std::string edit_txt, derr;
      std::string base_dir = fs::current_path().string();
      if (!edit_json_path.empty()) {
        if (!read_file_all(edit_json_path, edit_txt, derr)) return fail_fast(kExitUsage, "READ_FAILED", derr);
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
          << ",\"grade_path\":\"" << bt::json_escape(abs_grade) << "\""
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
          << ",\"write_grade\":\"" << bt::json_escape(cli_write_grade) << "\""
          << ",\"sidecar_mode\":\"" << bt::sidecar_mode_name(sidecar_mode) << "\""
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
      if (!bt::session_request(session_name, req.str(), resp, derr, true)) {
        return fail_fast(kExitFailure, "DAEMON_ERROR", derr);
      }
      if (log_json) {
        emit_json(resp + "\n");
      } else if (resp.find("\"ok\":true") == std::string::npos) {
        std::fprintf(stderr, "%s\n", resp.c_str());
      }
      return (resp.find("\"ok\":true") != std::string::npos) ? kExitOk : kExitGradeRejected;
    }

    // Overlap CoreML model loading/compilation with Metal init and CPU RAW decode
    // whenever an active AI op is present in CLI flags or pre-inspected grade.
    PrewarmGuard prewarm_guard;
    if (!inputs.empty() && fs::exists(inputs[0])) {
      bt::PipeState seed = prewarm_seed_state;
      if (!has_prewarm_seed && !no_grade_autoload) {
        const std::string cand = inputs[0] + bt::kBtGradeExtension;
        if (fs::exists(cand)) {
          bt::BtGradeMeta ignored_meta;
          std::string ignored_err;
          (void)bt::load_btgrade_file(cand, nullptr, seed, ignored_meta, ignored_err);
        }
      }
      // The ONE prewarm plan (shared with `batch`): the grade's AI ops plus any
      // AI op the CLI flags add on top.
      bt::cli::AiPrewarmPlan plan = bt::cli::plan_ai_prewarm(seed);
      if (cli_ai_raw_denoise) plan.ansel = true;
      if (cli_ai_rgb_denoise) plan.scunet = true;
      if (cli_ai_upscale == 2u) plan.sr_2x = true;
      else if (cli_ai_upscale == 4u) plan.sr_4x = true;
      if (cli_ai_mask_set) {
        plan.masks.push_back(cli_ai_mask_spec);
      } else if (use_ane || !cli_ai_mask_out.empty() || !cli_ai_mask_overlay.empty()) {
        bt::AiMaskSpec sub;
        sub.enabled = true;
        sub.mode = "subject";
        plan.masks.push_back(std::move(sub));
      }

#if defined(__APPLE__)
      if (!plan.empty()) {
        prewarm_guard.grp = dispatch_group_create();
        prewarm_guard.active = true;
        bt::cli::AiPrewarmPlan plan_copy = plan;
        dispatch_queue_t pq = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
        dispatch_group_async(prewarm_guard.grp, pq, ^{
          @autoreleasepool {
            bt::cli::run_ai_prewarm(plan_copy);
          }
        });
      }
#else
      // WHY: The portable backend has no CoreML residency (BT_COREML_ENABLED=0), so an AI op
      // WHY: is refused by the engine itself instead of being pre-warmed behind the render.
      (void)plan;
#endif
    }

    // WHY: Initialize the compute engine ONCE across the entire batch: Metal 4 FP32 on Apple,
    // WHY: bt::HipEngine on every other host, both behind the same bt::ComputeEngine contract.
    bt::cli::CliEngine engine;
    std::string err;
    if (!cli_engine_init(engine, err))
      return fail_fast(kExitBackendUnavailable, kEngineInitFailedCode, err);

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

      std::string grade_path = explicit_grade;
      if (grade_path.empty() && !no_grade_autoload && edit_json_path.empty()) {
        std::string cand = input_path + bt::kBtGradeExtension;
        if (fs::exists(cand)) grade_path = cand;
      }

      if (!engine.load_raw(input_path, err)) {
        if (!log_json) return fail_fast(kExitFailure, "IMAGE_LOAD_FAILED", err);
        // Structured decode failure: the winning backend slot is "failed", and
        // the typed diagnostic (code, compression, camera, per-backend attempts)
        // is reported verbatim instead of a generic message.
        const bt::DecodeDiagnostic& diag = engine.raw_diagnostic();
        std::ostringstream os;
        os << "{\"ok\":false"
           << ",\"input\":\"" << bt::json_escape(input_path) << "\""
           << ",\"code\":\"" << bt::json_escape(diag.code) << "\""
           << ",\"backend\":\"" << bt::raw_backend_json_name(diag.backend) << "\""
           << ",\"compression\":" << diag.compression
           << ",\"make\":\"" << bt::json_escape(diag.make) << "\""
           << ",\"model\":\"" << bt::json_escape(diag.model) << "\""
           << ",\"detail\":\"" << bt::json_escape(diag.detail) << "\""
           << ",\"attempts\":[";
        for (size_t ai = 0; ai < diag.backend_attempts.size(); ++ai) {
          if (ai) os << ",";
          os << "\"" << bt::json_escape(diag.backend_attempts[ai]) << "\"";
        }
        os << "],\"diagnostics\":[{\"severity\":\"error\",\"code\":\"" << bt::json_escape(diag.code)
           << "\",\"message\":\"" << bt::json_escape(diag.message()) << "\"}]}\n";
        emit_json(os.str());
        return kExitFailure;
      }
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

      if (!edit_json_path.empty()) {
        std::string jtxt;
        if (!read_file_all(edit_json_path, jtxt, err)) return fail_fast(kExitUsage, "READ_FAILED", err);
        if (!bt::lower_edit_spec(jtxt, &info, state, err)) {
          for (const auto& d : state.diagnostics) cli_diags.push_back(d);
          if (log_json) emit_json(bt::format_diagnostics_json(cli_diags, false, edit_json_path));
          else std::fprintf(stderr, "Edit JSON error: %s\n", err.c_str());
          return kExitGradeRejected;
        }
      } else if (!grade_path.empty()) {
        bt::BtGradeMeta grade_meta;
        if (!bt::load_btgrade_file(grade_path, &info, state, grade_meta, err)) {
          for (const auto& d : state.diagnostics) cli_diags.push_back(d);
          if (log_json) emit_json(bt::format_diagnostics_json(cli_diags, false, grade_path));
          else std::fprintf(stderr, "Grade error: %s\n", err.c_str());
          return kExitGradeRejected;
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
          return fail_fast(kExitUsage, "INVALID_ARG", "--match-groups must include at least one of normalize,tone,color");
        }
#if defined(__APPLE__)
        if (!bt::solve_match_look(match_look_refs, input_path, ml_opts, state, ml_rep, &engine)) {
#else
        // WHY: core/scene_intel.h declares the solver against the Metal engine handle: only the
        // WHY: Apple solver renders candidate looks on a real engine, while the portable entry
        // WHY: point refuses loud with MATCH_SOLVER_UNSUPPORTED_ON_LINUX, so the CLI never hands
        // WHY: it an engine handle it does not take.
        if (!bt::solve_match_look(match_look_refs, input_path, ml_opts, state, ml_rep)) {
#endif
          return fail_fast(kExitGradeRejected, "MATCH_LOOK_FAILED", ml_rep.error);
        }
      } else if (auto_grade) {
        if (!bt::solve_auto_grade(input_path, look_impact, state, ml_rep)) {
          return fail_fast(kExitGradeRejected, "AUTO_GRADE_FAILED", ml_rep.error);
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
      // P18 Track C — CLI soft-proof verification render + optional gamut warning.
      if (!cli_soft_proof.empty() || cli_gamut_warning) {
        state.soft_proof.enabled = !cli_soft_proof.empty();
        state.soft_proof.gamut_warning = cli_gamut_warning;
        std::string slabel, sicc, serr;
        if (!cli_soft_proof.empty() &&
            bt::softproof_resolve_target(cli_soft_proof, std::string(), slabel, sicc, serr)) {
          state.soft_proof.profile = slabel;
          state.soft_proof.icc_path = sicc;
          state.soft_proof.intent = icc_intent_str.empty() ? 1 : parse_icc_intent(icc_intent_str);
          if (slabel == "srgb") { state.colorout.color_space = bt::OutputColorSpace::SRGB; state.colorout.display_p3 = false; }
          else if (slabel == "display-p3") { state.colorout.color_space = bt::OutputColorSpace::DisplayP3; state.colorout.display_p3 = true; }
          else if (slabel == "adobe-rgb") { state.colorout.color_space = bt::OutputColorSpace::AdobeRGB; state.colorout.display_p3 = false; }
          else if (slabel == "rec2020") { state.colorout.color_space = bt::OutputColorSpace::Rec2020; state.colorout.display_p3 = false; }
          else {
            state.colorout.icc_file = sicc;
            state.colorout.color_space = bt::OutputColorSpace::CustomICC;
            state.colorout.display_p3 = false;
          }
        }
      }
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
      if (cli_ai_mask_set || !cli_ai_mask_out.empty() || !cli_ai_mask_overlay.empty()) {
        state.ane.enabled = true; state.ane.mask.enabled = true;
        if (cli_ai_mask_set) {
          state.ane.mask.mode = cli_ai_mask_spec.mode;
          state.ane.mask.prompt = cli_ai_mask_spec.prompt;
          state.ane.mask.points = cli_ai_mask_spec.points;
          state.ane.mask.has_box = cli_ai_mask_spec.has_box;
          for (int i = 0; i < 4; ++i) state.ane.mask.box[i] = cli_ai_mask_spec.box[i];
        } else {
          state.ane.mask.mode = "subject";
        }
        state.ane.mask.export_png_path = cli_ai_mask_out;
        state.ane.mask.export_overlay_path = cli_ai_mask_overlay;
        state.ane.mask.export_match_output_size = (vp_w > 0 || vp_h > 0);
      }

      if (!cli_write_grade.empty()) {
        if (sidecar_mode != bt::SidecarMode::Xmp) {
          const bt::BtGradeMeta out_meta =
              bt::make_btgrade_meta(info, output_path, int(std::round(jpeg_quality * 100.0f)), (output_path.find(".png") != std::string::npos ? png_bpp : tiff_bpp));
          if (!bt::write_btgrade_file(cli_write_grade, state, out_meta, err))
            return fail_fast(kExitFailure, "WRITE_GRADE_FAILED", err);
          written_btgrade_path = cli_write_grade;
        }
        if (sidecar_mode != bt::SidecarMode::BtGrade) {
          const std::string xmp_path = xmp_path_for_grade_path(cli_write_grade);
          const bt::XmpSidecarData xmp = bt::xmp_from_pipe_state(state, nullptr);
          std::string xerr;
          if (!bt::write_xmp_file(xmp_path, xmp, xerr))
            return fail_fast(kExitFailure, "WRITE_SIDECAR_FAILED", xerr);
          written_xmp_path = xmp_path;
        }
      }

      int bpp_hint = png_bpp;
      {
        std::string e = fs::path(output_path).extension().string();
        std::transform(e.begin(), e.end(), e.begin(), ::tolower);
        if (e == ".tif" || e == ".tiff") bpp_hint = tiff_bpp;
      }
      const bt::ExportFormat fmt = bt::detect_export_format(output_path, bpp_hint);
      const bool pack16 = state.colorout.hdr_pq || (fmt == bt::ExportFormat::PNG16 || fmt == bt::ExportFormat::TIFF16);

      prewarm_guard.wait();
      bt::PipeStats stats{};
      if (!engine.process(state, vp_w, vp_h, pack16, stats, err)) {
        if (err.find("[MODEL_NOT_INSTALLED]") != std::string::npos) {
          std::string model_id;
          const std::string tag = "Required model '";
          size_t p = err.find(tag);
          if (p != std::string::npos) {
            size_t s = p + tag.size();
            size_t e = err.find('\'', s);
            if (e != std::string::npos) model_id = err.substr(s, e - s);
          }
          const std::string install_cmd = model_id.empty()
              ? std::string("blazingtable models install")
              : ("blazingtable models install --model " + model_id);
          if (log_json) {
            std::ostringstream merr;
            merr << "{\"ok\":false,\"code\":\"MODEL_NOT_INSTALLED\""
                 << ",\"model_id\":\"" << bt::json_escape(model_id) << "\""
                 << ",\"install_cmd\":\"" << bt::json_escape(install_cmd) << "\""
                 << ",\"error\":\"" << bt::json_escape(err) << "\"}\n";
            emit_json(merr.str());
          } else {
            std::fprintf(stderr, "error[MODEL_NOT_INSTALLED]: %s\n", err.c_str());
          }
          return kExitBackendUnavailable;
        }
        return fail_fast(kExitFailure, "GPU_PROCESS_FAILED", err);
      }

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
          return fail_fast(kExitFailure, "HDR_EXPORT_FAILED", err);
        }
      } else if (state.colorout.hdr_pq) {
        if (!bt::export_hdr_pq10_media_engine(output_path,
                                              static_cast<const uint16_t*>(engine.output_pixels()),
                                              engine.output_width(), engine.output_height(),
                                              jpeg_quality, exp_ms, err)) {
          return fail_fast(kExitFailure, "HDR_PQ_EXPORT_FAILED", err);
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
          return fail_fast(kExitFailure, "EXPORT_FAILED", err);
        }
      }
      stats.export_ms = exp_ms;
      const double total_ms = (inputs.size() == 1) ? (now_ms() - t_boot) : (now_ms() - t_item0);

      for (const auto& d : state.diagnostics) cli_diags.push_back(d);
      if (state.lens.auto_lens && !info.is_rgb_input && !info.has_verified_optical_profile) {
        bt::DiagnosticIssue w;
        w.severity = "warning";
        w.code = "OPTICS_PROFILE_UNAVAILABLE";
        w.operation = "lens";
        w.message = "No embedded optical correction opcodes (DNG OpcodeList3 / Sony SubIFD / MakerNote) found for '" +
                    info.lens_name + "'; distortion/vignetting k1=k2=vig=0 (sharpness-only).";
        std::fprintf(stderr, "warning[OPTICS_PROFILE_UNAVAILABLE]: %s\n", w.message.c_str());
        cli_diags.push_back(std::move(w));
      }
      if (state.ane.upscale.enabled && state.ane.upscale.scale == 4u &&
          !info.is_rgb_input && info.iso >= 1600.0f) {
        const bool has_denoise =
            (state.ane.raw_denoise.enabled && state.ane.raw_denoise.strength > 1e-6f && state.ane.raw_denoise.blend > 1e-6f) ||
            (state.ane.rgb_denoise.enabled && state.ane.rgb_denoise.strength > 1e-6f) ||
            (state.denoiseprofile.enabled && state.denoiseprofile.strength > 1e-6f) ||
            state.rawdenoise.enabled || state.nlmeans.enabled;
        if (!has_denoise) {
          bt::DiagnosticIssue w;
          w.severity = "warning";
          w.code = "UPSCALE_HIGH_ISO_NO_DENOISE";
          w.operation = "ai_upscale";
          w.message = "Running ai_upscale 4x on high-ISO RAW (ISO " +
                      std::to_string(int(std::lround(info.iso))) +
                      ") without active denoise can amplify sensor noise into wormy artifacts and warp small text. "
                      "Recommended: pair with --ai-raw-denoise 0.8 (Ansel ANE) or --ai-denoise 0.8 (SCUNet).";
          std::fprintf(stderr, "warning[UPSCALE_HIGH_ISO_NO_DENOISE]: %s\n", w.message.c_str());
          cli_diags.push_back(std::move(w));
        }
      }

      if (log_json) {
        std::ostringstream os;
        os << "{\"ok\":true,\"version\":\"" << BLAZINGTABLE_VERSION << "\""
           << ",\"input\":\"" << bt::json_escape(input_path) << "\""
           << ",\"output\":\"" << bt::json_escape(output_path) << "\""
           << ",\"is_rgb_input\":" << (info.is_rgb_input ? "true" : "false")
           << ",\"backend\":\"" << bt::raw_backend_json_name(engine.raw_diagnostic().backend) << "\""
           << ",\"compression\":" << engine.raw_diagnostic().compression
           << ",\"fp32_pipeline\":true"
#if !defined(__APPLE__)
           // WHY: Diagnostics name the backend this binary was built into (METAL/HIP/CPU).
           << ",\"compute_backend\":\"" << kComputeBackendName << "\""
#endif
           << ",\"geometry\":{\"raw_width\":" << info.raw_width << ",\"raw_height\":" << info.raw_height
           << ",\"raw_crop_left\":" << info.crop_left << ",\"raw_crop_top\":" << info.crop_top
           << ",\"rawprepare_width\":" << info.rawprepare_width << ",\"rawprepare_height\":" << info.rawprepare_height
           << ",\"exif_width\":" << info.exif_width << ",\"exif_height\":" << info.exif_height
           << ",\"exif_orientation\":" << info.exif_orientation
           << ",\"out_width\":" << stats.out_width << ",\"out_height\":" << stats.out_height << "}"
           << ",\"audit\":{\"nan_count\":" << stats.nan_count << ",\"inf_count\":" << stats.inf_count << "}"
           << ",\"soft_proof\":{\"enabled\":" << (stats.soft_proof_enabled ? "true" : "false")
           << ",\"profile\":\"" << bt::json_escape(cli_soft_proof) << "\""
           << ",\"gamut_warning\":" << (cli_gamut_warning ? "true" : "false")
           << ",\"out_of_gamut_pixels\":" << stats.soft_proof_out_of_gamut_pixels
           << ",\"total_pixels\":" << stats.soft_proof_total_pixels
           << ",\"out_of_gamut_pct\":"
           << (stats.soft_proof_total_pixels
                   ? (100.0 * double(stats.soft_proof_out_of_gamut_pixels) / double(stats.soft_proof_total_pixels))
                   : 0.0)
           << "}"
           << ",\"timing_ms\":{\"load\":" << info.load_ms << ",\"gpu\":" << stats.gpu_ms
           << ",\"export\":" << stats.export_ms << ",\"total\":" << total_ms << "}"
           << ",\"peak_rss_mb\":" << stats.peak_rss_mb
           << ",\"dispatches\":" << stats.dispatch_count
           << ",\"fused_ops\":" << stats.fused_ops_count
           << ",\"mask_passes\":" << stats.mask_passes
           << ",\"ai\":{\"used\":" << (stats.used_ane ? "true" : "false")
           << ",\"mask_backend\":\"" << bt::json_escape(stats.ai_mask_backend) << "\""
           << ",\"mask_ms\":" << stats.ai_mask_ms
           << ",\"mask_image_encoder_ms\":" << stats.ai_mask_image_encoder_ms
           << ",\"mask_prompt_ms\":" << stats.ai_mask_prompt_ms
           << ",\"mask_birefnet_ms\":" << stats.ai_mask_birefnet_ms
           << ",\"mask_disk_cache_hit\":" << (stats.ai_mask_disk_cache_hit ? "true" : "false")
           << ",\"mask_birefnet_disk_cache_hit\":" << (stats.ai_mask_birefnet_disk_cache_hit ? "true" : "false")
           << ",\"mask_disk_load_ms\":" << stats.ai_mask_disk_load_ms
           << ",\"preview_exposure\":" << stats.ai_preview_exposure
           << ",\"raw_denoise_backend\":\"" << bt::json_escape(stats.ai_raw_denoise_backend) << "\""
           << ",\"raw_denoise_ms\":" << stats.ai_raw_denoise_ms
           << ",\"raw_denoise_sigma_q\":" << stats.ai_raw_denoise_sigma_q
           << ",\"iso\":" << info.iso
           << ",\"raw_denoise_iso\":" << stats.ai_raw_denoise_iso
           << ",\"rgb_denoise_backend\":\"" << bt::json_escape(stats.ai_rgb_denoise_backend) << "\""
           << ",\"rgb_denoise_ms\":" << stats.ai_rgb_denoise_ms
           << ",\"rgb_denoise_iso\":" << stats.ai_rgb_denoise_iso
           << ",\"upscale_backend\":\"" << bt::json_escape(stats.ai_upscale_backend) << "\""
           << ",\"upscale_ms\":" << stats.ai_upscale_ms << "}"
           << ",\"ai_cache\":" << bt::ai_cache_stats_json(true)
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
           << ",\"opcodes_available\":" << (info.has_verified_optical_profile ? "true" : "false")
           << ",\"source\":\"" << bt::json_escape(info.auto_lens_source) << "\""
           << ",\"k1\":" << info.auto_lens_k1
           << ",\"k2\":" << info.auto_lens_k2
           << ",\"tca_r\":" << info.auto_lens_tca_r
           << ",\"tca_b\":" << info.auto_lens_tca_b
           << ",\"vig_corr\":" << info.auto_lens_vig
           << ",\"lens_sharpness\":" << info.auto_lens_sharpness
           << ",\"focal_mm\":" << info.focal_mm
           << ",\"aperture\":" << info.aperture
           << ",\"lens_name\":\"" << bt::json_escape(info.lens_name) << "\"}"
           << ",\"exposure_instances\":" << std::max<size_t>(state.exposure_instances.size(), state.exposure.enabled ? 1 : 0)
           << ",\"colorbalancergb_instances\":" << std::max<size_t>(state.colorbalancergb_instances.size(), state.colorbalancergb.enabled ? 1 : 0)
           << ",\"rasterfiles\":" << state.rasterfiles.size()
           << ",\"sidecar\":{\"mode\":\"" << bt::sidecar_mode_name(sidecar_mode)
           << "\",\"btgrade\":\"" << bt::json_escape(written_btgrade_path)
           << "\",\"xmp\":\"" << bt::json_escape(written_xmp_path) << "\"}"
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

    if (log_json) {
      if (batch_jsons.size() == 1) {
        emit_json(batch_jsons[0] + "\n");
      } else {
        std::ostringstream all;
        all << "{\"ok\":true,\"version\":\"" << BLAZINGTABLE_VERSION << "\",\"count\":" << batch_jsons.size() << ",\"items\":[";
        for (size_t i = 0; i < batch_jsons.size(); ++i) {
          if (i) all << ",";
          all << batch_jsons[i];
        }
        all << "]}\n";
        emit_json(all.str());
      }
    }
    return kExitOk;
  }
}

}  // namespace cli
}  // namespace bt
