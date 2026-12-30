// blazingtable agent — the Studio Kernel JSON-RPC surface.
//
// One binary surface, one kernel, no side protocol:
//
//   blazingtable agent --rpc '<json>'        single JSON-RPC 2.0 request
//   blazingtable agent --rpc-file <path>     requests from a file ('-' = stdin)
//   blazingtable agent --serve              streaming stdin session (no argv[-1])
//   blazingtable agent --describe            kernel descriptor + method catalogue
//
// Requests are answered by the same StudioKernel the SwiftUI app links, so an
// agent and the GUI cannot diverge. There is no second tool protocol on top of
// this: the RPC surface IS the agent surface.

#include "cli/cli.h"
#include "cli/stdout_guard.h"

#include "silicon/ai_residency.h"
#include "studio/studio_kernel.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <unistd.h>

// WHY: The Studio Kernel is a PIMPL C++ surface, so this adapter needs no Apple framework:
// WHY: macOS keeps the Foundation umbrella it has always pulled in, every other host compiles
// WHY: the identical file as plain C++20.
#if defined(__APPLE__)
#include <Foundation/Foundation.h>
#endif

namespace {

void usage(FILE* out = stderr) {
  std::fprintf(out,
               "blazingtable agent %s — Studio Kernel JSON-RPC surface\n"
               "\n"
               "Usage:\n"
               "  blazingtable agent --describe\n"
               "  blazingtable agent [--store DIR] [--metallib PATH] --rpc '<json>'\n"
               "  blazingtable agent [--store DIR] [--metallib PATH] --rpc-file <path>\n"
               "  blazingtable agent [--store DIR] [--metallib PATH] --serve\n"
               "\n"
               "Options:\n"
               "  --store DIR        content-addressed store root (default ./studio-store)\n"
               "  --metallib PATH    override the Metal library path (auto-resolved by default)\n"
               "  --max-cached-sources N  bound the decoded-source LRU (default 12, 0 = unlimited)\n"
               "  --cache-mb N       additional decoded-source byte budget in MiB (default 0 = off)\n"
               "  --ai-cache-mb N    Warm-AI CoreML residency budget in MiB (default 2048, 0 = no budget)\n"
               "  --ai-idle-sec N    evict a resident CoreML model idle for N seconds (default 600, 0 = never)\n"
               "  --session NAME     bind a warm-session socket (used by render --session)\n"
               "  --rpc JSON         execute one JSON-RPC 2.0 request and print the response\n"
               "                     (newline-delimited requests run in one kernel session)\n"
               "  --rpc-file PATH    read requests from PATH ('-' = stdin, consumed line by\n"
               "                     line so one request/one reply works without closing stdin)\n"
               "  --serve            consume newline-delimited requests from stdin forever\n"
               "  --describe         print the kernel descriptor + method catalogue\n"
               "  --version          print the version and exit\n"
               "  -h, --help         print this help and exit\n"
               "\n"
               "Exit codes:\n"
               "  0   request(s) executed (per-call failures are reported in the JSON\n"
               "      envelope as {\"error\":{\"data\":{\"type\":<CODE>}}})\n"
               "  1   kernel init / store / Metal library failure\n"
               "  2   malformed command line, unknown flag, or no request given\n"
               "\n"
               "Error codes (error.data.type):\n"
               "  UNKNOWN_METHOD    method not in agent.describe\n"
               "  UNKNOWN_FIELD     request params carry a field the method does not take\n"
               "  INVALID_PARAM     bad type/range, illegal doc id or branch name, bad grade\n"
               "  REVISION_CONFLICT expect_head did not match the branch head\n"
               "  DOC_NOT_FOUND / BRANCH_NOT_FOUND / COMMIT_NOT_FOUND\n"
               "  GRADE_UNSUPPORTED_CONSTRUCT  export refused: graph has Studio-only constructs\n"
               "  DECODE_FAILED / EXPORT_FAILED / RENDER_FAILED\n"
               "  STORE_FAILURE     content-addressed store or ledger write failed\n"
               "  INTERNAL          unexpected kernel failure\n"
               "\n"
               "Document ids and branch names are single store-relative tokens\n"
               "([A-Za-z0-9._:-]{1,128}, no '/', no '..', no control characters); they can\n"
               "never address a path outside --store.\n",
               BLAZINGTABLE_VERSION);
}

// Executes newline-delimited JSON-RPC requests in ONE kernel session, printing
// one response line each and flushing it immediately.
//
// The stream is consumed incrementally (never slurped) so `--rpc-file -` and
// `--serve` work interactively: a client can write one request line and read one
// reply line before sending the next, without closing stdin.
int run_requests(bt::studio::StudioKernel& kernel, std::istream& in, const bt::cli::StdoutJsonGuard& json_guard) {
  std::string line;
  int printed = 0;
  while (std::getline(in, line)) {
    const size_t b = line.find_first_not_of(" \t\r\n");
    if (b == std::string::npos) continue;
    const size_t e = line.find_last_not_of(" \t\r\n");
    const std::string req = line.substr(b, e - b + 1);
    const std::string resp = kernel.dispatch_rpc(req);
    if (!resp.empty()) {
      json_guard.write_json(resp + "\n");
      ++printed;
    }
  }
  if (printed == 0) {
    std::fprintf(stderr, "blazingtable agent: no JSON-RPC request found\n");
    return 2;
  }
  return 0;
}

}  // namespace

namespace bt {
namespace cli {

int run_agent(int argc, char** argv) {
  BT_CLI_SCOPE {
    std::string store = "./studio-store";
    std::string metallib;
    std::string session;
    uint32_t max_cached_sources = 12;  // 0 == unlimited
    uint64_t cache_mb = 0;             // 0 == no extra byte budget
    long long ai_cache_mb = -1;        // < 0 = keep the Warm-AI default budget
    long long ai_idle_sec = -1;        // < 0 = keep the Warm-AI default idle TTL
    std::string rpc;
    std::string rpc_file;
    bool have_rpc = false;
    bool serve = false;
    bool describe = false;

    for (int i = 1; i < argc; ++i) {
      const std::string a = argv[i];
      auto next = [&](const char* what) -> std::string {
        if (i + 1 >= argc) {
          std::fprintf(stderr, "blazingtable agent: %s requires a value\n", what);
          std::exit(kExitUsage);
        }
        return std::string(argv[++i]);
      };
      if (a == "--version" || a == "-V") {
#if defined(__APPLE__)
        std::printf("%s %s (Studio Kernel)\n", kBinaryName, BLAZINGTABLE_VERSION);
#else
        std::printf("%s %s (Studio Kernel, %s compute, %s decide)\n", kBinaryName,
                    BLAZINGTABLE_VERSION, kComputeBackendName, kDecisionBackendName);
#endif
        return kExitOk;
      }
      if (a == "--help" || a == "-h") { usage(stdout); return kExitOk; }
      if (a == "--store") { store = next("--store"); continue; }
      if (a == "--metallib") { metallib = next("--metallib"); continue; }
      if (a == "--session") { session = next("--session"); continue; }
      if (a == "--max-cached-sources") {
        const std::string v = next("--max-cached-sources");
        char* endp = nullptr;
        const long n = std::strtol(v.c_str(), &endp, 10);
        if (v.empty() || (endp && *endp) || n < 0) {
          std::fprintf(stderr, "blazingtable agent: --max-cached-sources needs a non-negative integer\n");
          return kExitUsage;
        }
        max_cached_sources = static_cast<uint32_t>(n);
        continue;
      }
      if (a == "--cache-mb") {
        const std::string v = next("--cache-mb");
        char* endp = nullptr;
        const long long n = std::strtoll(v.c_str(), &endp, 10);
        if (v.empty() || (endp && *endp) || n < 0) {
          std::fprintf(stderr, "blazingtable agent: --cache-mb needs a non-negative integer\n");
          return kExitUsage;
        }
        cache_mb = static_cast<uint64_t>(n);
        continue;
      }
      if (a == "--ai-cache-mb" || a == "--ai-idle-sec") {
        const std::string v = next(a.c_str());
        char* endp = nullptr;
        const long long n = std::strtoll(v.c_str(), &endp, 10);
        if (v.empty() || (endp && *endp) || n < 0) {
          std::fprintf(stderr, "blazingtable agent: %s needs a non-negative integer\n", a.c_str());
          return kExitUsage;
        }
        if (a == "--ai-cache-mb") ai_cache_mb = n;
        else ai_idle_sec = n;
        continue;
      }
      if (a == "--rpc") { rpc = next("--rpc"); have_rpc = true; continue; }
      if (a == "--rpc-file") { rpc_file = next("--rpc-file"); continue; }
      if (a == "--serve") { serve = true; continue; }
      if (a == "--describe") { describe = true; continue; }
      std::fprintf(stderr, "blazingtable agent: unknown argument '%s'\n", a.c_str());
      usage();
      return kExitUsage;
    }

    if (!have_rpc && rpc_file.empty() && !serve && !describe) {
      usage();
      return kExitUsage;
    }

    // Isolate fd 1 (stdout) so CoreML / E5RT / Metal diagnostics never corrupt
    // JSON-RPC / JSONL stdout streams.
    StdoutJsonGuard json_guard(true);

    bt::studio::StudioKernel kernel;
    std::string err;
    if (!kernel.init(metallib, store, err)) {
      std::fprintf(stderr, "blazingtable agent: %s\n", err.c_str());
      return kExitFailure;
    }
    // The bounded LRU defaults are sane for an interactive GUI; a batch agent can
    // widen them (0 = unlimited) or add a byte budget to survive huge shoots.
    kernel.set_cache_limits(max_cached_sources, cache_mb);
    // Warm-AI residency limits for every CoreML model this session keeps warm.
    if (ai_cache_mb >= 0 || ai_idle_sec >= 0) {
      const bt::AiResidency::Limits cur = bt::AiResidency::limits();
      bt::AiResidency::set_limits(
          ai_cache_mb >= 0 ? uint64_t(ai_cache_mb) : cur.budget_mb,
          ai_idle_sec >= 0 ? uint64_t(ai_idle_sec) : cur.idle_sec);
    }

    if (describe) {
      json_guard.write_json(kernel.describe_json() + "\n");
      return kExitOk;
    }

    // A warm session (spawned by `render --session`) is just this process
    // streaming requests, so `--serve` and `--rpc-file -` share one code path.
    if (serve || rpc_file == "-") return run_requests(kernel, std::cin, json_guard);

    if (have_rpc) {
      // `--rpc agent.describe` (a bare method name) is sugar for a parameterless
      // JSON-RPC 2.0 request, so probes and scripts stay terse without a second
      // calling convention.
      std::string body = rpc;
      const size_t b = body.find_first_not_of(" \t\r\n");
      if (b != std::string::npos && body[b] != '{') {
        std::ostringstream os;
        os << "{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"" << body.substr(b)
           << "\",\"params\":{}}";
        body = os.str();
      }
      std::istringstream in(body);
      return run_requests(kernel, in, json_guard);
    }

    std::string body;
    if (!read_file_all(rpc_file, body, err)) {
      std::fprintf(stderr, "blazingtable agent: cannot read '%s' (%s)\n", rpc_file.c_str(), err.c_str());
      return kExitFailure;
    }
    std::istringstream in(body);
    return run_requests(kernel, in, json_guard);
  }
}

}  // namespace cli
}  // namespace bt
