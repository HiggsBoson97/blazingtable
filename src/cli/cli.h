#pragma once

// Blazingtable — the ONE command surface.
//
// `blazingtable` is a single binary with a single dispatcher
// (`src/cli/main.mm`). Every subcommand is an adapter in this directory:
//
//   blazingtable render  ...   src/cli/render_cli.mm
//   blazingtable batch   ...   src/cli/batch_cli.mm
//   blazingtable agent   ...   src/cli/agent_cli.mm
//   blazingtable cull    ...   src/cli/main.mm
//   blazingtable bench   ...   src/cli/bench_cli.mm
//   blazingtable schema|docs|list-ai-models|version|help   src/cli/main.mm
//
// Every adapter shares the same exit-code contract, the same sidecar extension
// and the same JSON diagnostics, so no invocation can drift from the others.

#include "core/version.h"

#include <string>
#include <vector>

namespace bt {
namespace cli {

// The single source of truth for the binary name.
constexpr const char* kBinaryName = "blazingtable";

// `.btgrade` sidecar suffix (never a legacy XML sidecar).
constexpr const char* kGradeExtension = ".btgrade";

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
int run_schema(int argc, char** argv);
int run_docs(int argc, char** argv);
int run_list_ai_models(int argc, char** argv);
int run_models_cli(int argc, char** argv);

// Shared, engine-free usage/help printing (no Metal init).
void print_usage(FILE* out = stderr);
void print_render_usage(FILE* out = stderr);
void print_help_subtopic(const std::string& topic);

// Shared helpers (defined in main.mm).
double now_ms();
bool read_file_all(const std::string& path, std::string& out, std::string& err);
bool parse_bool_str(const std::string& s, bool def = true);
bool is_supported_image_ext(const std::string& path);
void collect_images_from_path(const std::string& p, std::vector<std::string>& out);

}  // namespace cli
}  // namespace bt
