#pragma once

//! Blazingtable — the ONE command surface.
//!
//! `blazingtable` is a single binary with a single dispatcher
//! (`src/cli/main.mm`). Every subcommand is an adapter in this directory:
//!
//!   blazingtable render  ...   src/cli/render_cli.mm
//!   blazingtable batch   ...   src/cli/batch_cli.mm
//!   blazingtable agent   ...   src/cli/agent_cli.mm
//!   blazingtable cull    ...   src/cli/main.mm
//!   blazingtable bench   ...   src/cli/bench_cli.mm
//!   blazingtable match   ...   src/cli/match_cli.mm
//!   blazingtable schema|docs|list-ai-models|version|help   src/cli/main.mm
//!
//! Every adapter shares the same exit-code contract, the same sidecar extension
//! and the same JSON diagnostics, so no invocation can drift from the others.
//! --sidecar btgrade|xmp|both selects the sidecar family in render, batch, cull
//! and match: .btgrade stays the authoritative grade sidecar, .xmp is the optional
//! portable interoperability subset and never carries the op array.

#include "core/time_util.h"
#include "core/types.h"
#include "core/version.h"

// WHY: P28-B6b — macOS keeps driving bt::MetalEngine exactly as it always has, while every
// WHY: other host (the portable C++20 Linux build) drives bt::HipEngine behind the same
// WHY: bt::ComputeEngine contract, so a command adapter cannot tell the two apart and
// WHY: cannot drift from the shared exit-code and JSON diagnostic surface.
#if defined(__APPLE__)
#include "metal/metal_engine.h"
#else
#include "hip/hip_engine.h"
#endif

#include <string>
#include <string_view>
#include <vector>

// WHY: Autorelease-pool scope of a whole command body: a real @autoreleasepool on macOS and
// WHY: a plain block scope everywhere else, where there is no Objective-C runtime to drain.
#if defined(__APPLE__)
#define BT_CLI_SCOPE @autoreleasepool
#else
#define BT_CLI_SCOPE
#endif

namespace bt {
namespace cli {

// The single source of truth for the binary name.
constexpr const char* kBinaryName = "blazingtable";

/// P28-B6b — the backend this binary was built with.
///
/// CMake propagates BT_COMPUTE_BACKEND_NAME / BT_DECISION_BACKEND_NAME publicly, so a
/// translation unit reports the variant it was built into instead of guessing from the
/// host it happens to run on.
#if defined(BT_COMPUTE_BACKEND_NAME)
inline constexpr const char* kComputeBackendName = BT_COMPUTE_BACKEND_NAME;
#elif defined(__APPLE__)
inline constexpr const char* kComputeBackendName = "METAL";
#else
inline constexpr const char* kComputeBackendName = "HIP";
#endif

#if defined(BT_DECISION_BACKEND_NAME)
inline constexpr const char* kDecisionBackendName = BT_DECISION_BACKEND_NAME;
#elif defined(__APPLE__)
inline constexpr const char* kDecisionBackendName = "MLX";
#else
inline constexpr const char* kDecisionBackendName = "JEV_HTTP";
#endif

/// The one compute engine this build links: MetalEngine on Apple, HipEngine elsewhere.
#if defined(__APPLE__)
using CliEngine = bt::MetalEngine;
#else
using CliEngine = bt::HipEngine;
#endif

/// Typed init-failure code of that engine. The macOS value is byte-identical to the one
/// the Metal build always printed, so every script grepping error[METAL_INIT_FAILED]
/// keeps matching.
#if defined(__APPLE__)
inline constexpr const char* kEngineInitFailedCode = "METAL_INIT_FAILED";
#else
inline constexpr const char* kEngineInitFailedCode = "HIP_INIT_FAILED";
#endif

/// BT_COMPUTE_BACKEND=CPU has no GPU engine behind it; the CLI refuses loud rather than
/// rendering on a host loop that is not this product.
inline constexpr bool compute_backend_is_cpu() {
  return std::string_view(kComputeBackendName) == "CPU";
}

/// Initialises the engine for a command: macOS resolves the metallib and calls
/// MetalEngine::init(), every other host opens the HIP device. False plus err on
/// failure, and the caller maps it to kExitBackendUnavailable.
inline bool cli_engine_init(CliEngine& engine, std::string& err) {
#if defined(__APPLE__)
  return engine.init(bt::resolve_metallib_path(), err);
#else
  if (compute_backend_is_cpu()) {
    err = "[COMPUTE_BACKEND_UNAVAILABLE] this binary was built with BT_COMPUTE_BACKEND=CPU; "
          "the CLI drives bt::HipEngine only";
    return false;
  }
  return engine.init(err);
#endif
}

// `.btgrade` sidecar suffix (never a legacy XML sidecar).
constexpr const char* kGradeExtension = ".btgrade";

/// P21: the portable .xmp subset companion (core/xmp_sidecar.h). Never replaces
/// .btgrade and never encodes the declarative op array.
constexpr const char* kXmpSidecarExtension = ".xmp";

/// Sidecar path for a `--write-grade <path>` output when an .xmp companion is
/// written: `<stem>.btgrade` becomes `<stem>.xmp`; any other name gets `.xmp`
/// appended, so one grade output can never collide with its own companion.
std::string xmp_path_for_grade_path(const std::string& grade_path);

/// Blazingtable cull usage text (engine-free, shared by `cull --help` and
/// `blazingtable help cull`).
void print_cull_usage(FILE* out = stderr);

// Exit codes shared by every subcommand.
enum ExitCode {
  kExitOk = 0,
  kExitFailure = 1,        // IO / parse / render / export failure
  kExitUsage = 2,          // malformed command line or unknown flag
  kExitGradeRejected = 3,  // grade or edit spec rejected by validation
  kExitBackendUnavailable = 4,  // Metal / AI backend could not initialise
};

int run_render(int argc, char** argv);
int run_batch(int argc, char** argv);
int run_agent(int argc, char** argv);
int run_bench(int argc, char** argv);
int run_cull(int argc, char** argv);
// P18 Track A — cross-photo sensor dust radar
int run_dust_detect(int argc, char** argv);
/// P19 Track C — differentiable Metal FP32 inverse-grading solver
int run_match(int argc, char** argv);
int run_schema(int argc, char** argv);
int run_docs(int argc, char** argv);
int run_list_ai_models(int argc, char** argv);
int run_models_cli(int argc, char** argv);
int run_cache_cli(int argc, char** argv);

// Shared, engine-free usage/help printing (no Metal init).
void print_usage(FILE* out = stderr);
void print_render_usage(FILE* out = stderr);
void print_help_subtopic(const std::string& topic);

// Shared helpers (defined in main.mm).
bool read_file_all(const std::string& path, std::string& out, std::string& err);
bool parse_bool_str(const std::string& s, bool def = true);
bool is_supported_image_ext(const std::string& path);
void collect_images_from_path(const std::string& p, std::vector<std::string>& out);

// ---------------------------------------------------------------------------
// Warm-AI prewarm plan — the ONE answer to "which CoreML models does this grade
// need?" that `render`, `batch` and `blazingtable agent` all share.
// ---------------------------------------------------------------------------

// Appends every enabled AI mask carried by a lowered PipeState.
void append_state_ai_mask_specs(const bt::PipeState& st, std::vector<bt::AiMaskSpec>& out);

struct AiPrewarmPlan {
  bool ansel = false;     // ai_raw_denoise (Ansel)
  bool scunet = false;    // ai_denoise (SCUNet)
  bool sr_2x = false;    // ai_upscale (RealPLKSR 2x)
  bool sr_4x = false;    // ai_upscale (RealPLKSR 4x)
  std::vector<bt::AiMaskSpec> masks;  // SAM 3.1 + BiRefNet v2
  bool empty() const { return !ansel && !scunet && !sr_2x && !sr_4x && masks.empty(); }
  void merge(const AiPrewarmPlan& other) {
    ansel = ansel || other.ansel;
    scunet = scunet || other.scunet;
    sr_2x = sr_2x || other.sr_2x;
    sr_4x = sr_4x || other.sr_4x;
    masks.insert(masks.end(), other.masks.begin(), other.masks.end());
  }
};

AiPrewarmPlan plan_ai_prewarm(const bt::PipeState& st);

// Loads every model in the plan into the bounded Warm-AI residency cache and
// drops the lease again, so the first photo is a warm hit.
void run_ai_prewarm(const AiPrewarmPlan& plan);

}  // namespace cli
}  // namespace bt
