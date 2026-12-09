// blazingtable-studio — the Stage 2 Studio Kernel CLI + in-process MCP server.
//
// One binary, three surfaces, one kernel:
//
//   blazingtable-studio --rpc '<json>'          single JSON-RPC 2.0 request
//   blazingtable-studio --rpc-file <path>       request read from a file
//   blazingtable-studio --mcp                   MCP server on stdio (JSON-RPC 2.0)
//
// The MCP server is fully in-process: no subprocesses, no shell, no Node. It
// answers initialize / notifications/initialized / tools/list / tools/call by
// dispatching straight into the same StudioKernel the SwiftUI app links.

#include "studio/studio_kernel.h"

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <unistd.h>
#include <cstdint>

#include <Foundation/Foundation.h>

namespace {

constexpr const char* kServerName = "blazingtable-studio";

void usage(FILE* out = stderr) {
  std::fprintf(out,
               "blazingtable-studio %s — unified Studio Kernel (CLI + MCP)\n"
               "\n"
               "Usage:\n"
               "  blazingtable-studio --version\n"
               "  blazingtable-studio --help\n"
               "  blazingtable-studio [--store DIR] [--metallib PATH] --rpc '<json>'\n"
               "  blazingtable-studio [--store DIR] [--metallib PATH] --rpc-file <path>\n"
               "  blazingtable-studio [--store DIR] [--metallib PATH] --mcp\n"
               "  blazingtable-studio [--store DIR] --describe\n"
               "\n"
               "Options:\n"
               "  --store DIR        content-addressed store root (default ./studio-store)\n"
               "  --metallib PATH    override the Metal library path (auto-resolved by default)\n"
               "  --max-cached-sources N  bound the decoded-source LRU (default 12, 0 = unlimited)\n"
               "  --cache-mb N       additional decoded-source byte budget in MiB (default 0 = off)\n"
               "  --rpc JSON         execute one JSON-RPC 2.0 request and print the response\n"
               "                     (newline-delimited requests are run in one kernel session)\n"
               "  --rpc-file PATH    read the JSON-RPC request from PATH ('-' for stdin; stdin\n"
               "                     is consumed line by line and each reply is flushed at once,\n"
               "                     so one request/one reply works without closing stdin)\n"
               "  --mcp              run the Model Context Protocol server over stdio\n"
               "  --describe         print the kernel descriptor + MCP tool catalogue\n"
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
               "  UNKNOWN_METHOD    method not in studio.describe\n"
               "  UNKNOWN_FIELD     request params carry a field the method does not take\n"
               "  INVALID_PARAM     bad type/range, illegal doc id or branch name, bad .xmp\n"
               "  REVISION_CONFLICT expect_head did not match the branch head (retry after re-reading)\n"
               "  DOC_NOT_FOUND / BRANCH_NOT_FOUND / COMMIT_NOT_FOUND\n"
               "  XMP_LOSSY_EXPORT  export refused: graph has constructs .xmp cannot express\n"
               "  DECODE_FAILED / EXPORT_FAILED / RENDER_FAILED\n"
               "  STORE_FAILURE     content-addressed store or ledger write failed\n"
               "  INTERNAL          unexpected kernel failure\n"
               "\n"
               "Document ids and branch names are single store-relative tokens\n"
               "([A-Za-z0-9._:-]{1,128}, no '/', no '..', no control characters); they can\n"
               "never address a path outside --store.\n",
               BLAZINGTABLE_VERSION);
}

// Executes newline-delimited JSON-RPC requests in ONE kernel session (the same
// way the MCP server consumes a stream), printing one response line each and
// flushing it immediately. A single request behaves exactly like a one-shot
// --rpc call.
//
// The stream is consumed incrementally (never slurped): with `--rpc-file -` this
// makes the CLI usable interactively — a client can write one request line and
// read one reply line before sending the next, without closing stdin. Slurping
// stdin until EOF would deadlock exactly that handshake (the kernel would block
// on a pipe nobody closes while the client blocks on a reply nobody writes).
int run_requests(bt::studio::StudioKernel& kernel, std::istream& in) {
  std::string line;
  int printed = 0;
  while (std::getline(in, line)) {
    // Trim ASCII whitespace.
    const size_t b = line.find_first_not_of(" \t\r\n");
    if (b == std::string::npos) continue;
    const size_t e = line.find_last_not_of(" \t\r\n");
    const std::string req = line.substr(b, e - b + 1);
    const std::string resp = kernel.dispatch_rpc(req);
    if (!resp.empty()) {
      std::printf("%s\n", resp.c_str());
      std::fflush(stdout);
      ++printed;
    }
  }
  std::fflush(stdout);
  if (printed == 0) {
    std::fprintf(stderr, "blazingtable-studio: no JSON-RPC request found\n");
    return 2;
  }
  return 0;
}

bool read_file(const std::string& path, std::string& out) {
  std::ifstream f(path, std::ios::binary);
  if (!f) return false;
  std::ostringstream ss;
  ss << f.rdbuf();
  out = ss.str();
  return true;
}

std::string rpc_ok(const std::string& id, const std::string& result) {
  return "{\"jsonrpc\":\"2.0\",\"id\":" + id + ",\"result\":" + result + "}";
}

std::string rpc_err(const std::string& id, int code, const std::string& message) {
  std::string esc;
  for (char c : message) {
    if (c == '"' || c == '\\') { esc += '\\'; esc += c; }
    else if (c == '\n') esc += "\\n";
    else esc += c;
  }
  return "{\"jsonrpc\":\"2.0\",\"id\":" + id + ",\"error\":{\"code\":" + std::to_string(code) +
         ",\"message\":\"" + esc + "\"}}";
}

// Extracts the raw JSON text of a top-level field (keeps nested objects intact
// without re-serializing, so ids and params survive verbatim).
std::string json_id_text(const std::string& raw) {
  NSString* s = [NSString stringWithUTF8String:raw.c_str()];
  NSData* d = [s dataUsingEncoding:NSUTF8StringEncoding];
  NSError* err = nil;
  id obj = [NSJSONSerialization JSONObjectWithData:d options:0 error:&err];
  if (!obj || ![obj isKindOfClass:[NSDictionary class]]) return "null";
  id ident = ((NSDictionary*)obj)[@"id"];
  if (!ident) return "null";
  NSData* idData = [NSJSONSerialization dataWithJSONObject:@[ ident ] options:0 error:&err];
  if (!idData) return "null";
  NSString* enc = [[NSString alloc] initWithData:idData encoding:NSUTF8StringEncoding];
  // Strip the surrounding array brackets and the single trailing comma-free item.
  if ([enc length] >= 2) {
    return std::string([[enc substringWithRange:NSMakeRange(1, [enc length] - 2)] UTF8String]);
  }
  return "null";
}

int run_mcp(bt::studio::StudioKernel& kernel) {
  // Line-delimited JSON-RPC 2.0 on stdio, exactly what MCP clients speak.
  std::string line;
  while (std::getline(std::cin, line)) {
    if (line.empty()) continue;
    NSString* s = [NSString stringWithUTF8String:line.c_str()];
    NSData* d = [s dataUsingEncoding:NSUTF8StringEncoding];
    NSError* jerr = nil;
    id obj = [NSJSONSerialization JSONObjectWithData:d options:0 error:&jerr];
    if (!obj || ![obj isKindOfClass:[NSDictionary class]]) {
      std::printf("%s\n", rpc_err("null", -32700, "Parse error").c_str());
      std::fflush(stdout);
      continue;
    }
    NSDictionary* req = (NSDictionary*)obj;
    id idv = req[@"id"];
    const std::string id_text = idv ? json_id_text(line) : std::string();
    NSString* method = [req[@"method"] isKindOfClass:[NSString class]] ? (NSString*)req[@"method"] : nil;
    const std::string m = method ? [method UTF8String] : std::string();

    // Notifications: no reply at all.
    if (!idv) {
      if (m == "notifications/initialized" || m == "notifications/cancelled") continue;
      continue;
    }

    if (m == "initialize") {
      std::ostringstream os;
      os << "{\"protocolVersion\":\"2025-06-18\",\"capabilities\":{\"tools\":{\"listChanged\":false}},"
            "\"serverInfo\":{\"name\":\""
         << kServerName << "\",\"version\":\"" << BLAZINGTABLE_VERSION << "\"}}";
      std::printf("%s\n", rpc_ok(id_text, os.str()).c_str());
      std::fflush(stdout);
      continue;
    }
    if (m == "ping") {
      std::printf("%s\n", rpc_ok(id_text, "{}").c_str());
      std::fflush(stdout);
      continue;
    }
    if (m == "tools/list") {
      std::printf("%s\n", rpc_ok(id_text, "{\"tools\":" + kernel.tools_json() + "}").c_str());
      std::fflush(stdout);
      continue;
    }
    if (m == "tools/call") {
      NSDictionary* params = [req[@"params"] isKindOfClass:[NSDictionary class]] ? (NSDictionary*)req[@"params"]
                                                                            : nil;
      NSString* name = params && [params[@"name"] isKindOfClass:[NSString class]]
                           ? (NSString*)params[@"name"]
                           : nil;
      if (!name) {
        std::printf("%s\n", rpc_err(id_text, -32602, "tools/call requires params.name").c_str());
        std::fflush(stdout);
        continue;
      }
      NSDictionary* args = params[@"arguments"] && [params[@"arguments"] isKindOfClass:[NSDictionary class]]
                               ? (NSDictionary*)params[@"arguments"]
                               : @{};
      NSData* argData = [NSJSONSerialization dataWithJSONObject:args options:0 error:&jerr];
      std::string argJson = "{}";
      if (argData) {
        NSString* enc = [[NSString alloc] initWithData:argData encoding:NSUTF8StringEncoding];
        if (enc) argJson = [enc UTF8String];
      }
      // The kernel answers with a JSON-RPC envelope; unwrap its result/error so
      // the reply is a proper MCP CallToolResult.
      const std::string inner = kernel.dispatch_method([name UTF8String], argJson, id_text);
      NSData* innerData = [NSData dataWithBytes:inner.data() length:inner.size()];
      id innerObj = [NSJSONSerialization JSONObjectWithData:innerData options:0 error:&jerr];
      std::string text = inner;
      bool isError = false;
      if (innerObj && [innerObj isKindOfClass:[NSDictionary class]]) {
        NSDictionary* iobj = (NSDictionary*)innerObj;
        if (iobj[@"error"]) {
          isError = true;
          text = inner;
        } else if (iobj[@"result"]) {
          NSData* rd = [NSJSONSerialization dataWithJSONObject:iobj[@"result"] options:0 error:&jerr];
          if (rd) {
            NSString* enc = [[NSString alloc] initWithData:rd encoding:NSUTF8StringEncoding];
            if (enc) text = [enc UTF8String];
          }
        }
      }
      std::string esc;
      for (char c : text) {
        if (c == '"' || c == '\\') { esc += '\\'; esc += c; }
        else if (c == '\n') esc += "\\n";
        else if (c == '\t') esc += "\\t";
        else esc += c;
      }
      std::ostringstream os;
      os << "{\"content\":[{\"type\":\"text\",\"text\":\"" << esc << "\"}],\"isError\":"
         << (isError ? "true" : "false") << "}";
      std::printf("%s\n", rpc_ok(id_text, os.str()).c_str());
      std::fflush(stdout);
      continue;
    }

    // Anything else: let the kernel answer (it owns the typed error surface).
    NSDictionary* raw_params = [req[@"params"] isKindOfClass:[NSDictionary class]]
                                   ? (NSDictionary*)req[@"params"]
                                   : @{};
    NSData* pd = [NSJSONSerialization dataWithJSONObject:raw_params options:0 error:&jerr];
    std::string params_json = "{}";
    if (pd) {
      NSString* enc = [[NSString alloc] initWithData:pd encoding:NSUTF8StringEncoding];
      if (enc) params_json = [enc UTF8String];
    }
    const std::string resp = kernel.dispatch_method(m, params_json, id_text);
    std::printf("%s\n", resp.c_str());
    std::fflush(stdout);
  }
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  @autoreleasepool {
    std::string store = "./studio-store";
    std::string metallib;
    uint32_t max_cached_sources = 12;  // 0 == unlimited
    uint64_t cache_mb = 0;             // 0 == no extra byte budget
    std::string rpc;
    std::string rpc_file;
    bool have_rpc = false;
    bool mcp = false;
    bool describe = false;

    for (int i = 1; i < argc; ++i) {
      const std::string a = argv[i];
      auto next = [&](const char* what) -> std::string {
        if (i + 1 >= argc) {
          std::fprintf(stderr, "blazingtable-studio: %s requires a value\n", what);
          std::exit(2);
        }
        return std::string(argv[++i]);
      };
      if (a == "--version" || a == "-V") {
        std::printf("blazingtable-studio %s\n", BLAZINGTABLE_VERSION);
        return 0;
      }
      if (a == "--help" || a == "-h") { usage(stdout); return 0; }
      if (a == "--store") { store = next("--store"); continue; }
      if (a == "--metallib") { metallib = next("--metallib"); continue; }
      if (a == "--max-cached-sources") {
        const std::string v = next("--max-cached-sources");
        char* endp = nullptr;
        const long n = std::strtol(v.c_str(), &endp, 10);
        if (v.empty() || (endp && *endp) || n < 0) {
          std::fprintf(stderr, "blazingtable-studio: --max-cached-sources needs a non-negative integer\n");
          return 2;
        }
        max_cached_sources = static_cast<uint32_t>(n);
        continue;
      }
      if (a == "--cache-mb") {
        const std::string v = next("--cache-mb");
        char* endp = nullptr;
        const long long n = std::strtoll(v.c_str(), &endp, 10);
        if (v.empty() || (endp && *endp) || n < 0) {
          std::fprintf(stderr, "blazingtable-studio: --cache-mb needs a non-negative integer\n");
          return 2;
        }
        cache_mb = static_cast<uint64_t>(n);
        continue;
      }
      if (a == "--rpc") { rpc = next("--rpc"); have_rpc = true; continue; }
      if (a == "--rpc-file") { rpc_file = next("--rpc-file"); continue; }
      if (a == "--mcp") { mcp = true; continue; }
      if (a == "--describe") { describe = true; continue; }
      std::fprintf(stderr, "blazingtable-studio: unknown argument '%s'\n", a.c_str());
      usage();
      return 2;
    }

    if (!have_rpc && rpc_file.empty() && !mcp && !describe) {
      usage();
      return 2;
    }

    bt::studio::StudioKernel kernel;
    std::string err;
    if (!kernel.init(metallib, store, err)) {
      std::fprintf(stderr, "blazingtable-studio: %s\n", err.c_str());
      return 1;
    }
    // The bounded LRU defaults are sane for an interactive GUI; a batch agent can
    // widen them (0 = unlimited) or add a byte budget to survive huge shoots.
    kernel.set_cache_limits(max_cached_sources, cache_mb);

    if (describe) {
      std::printf("%s\n", kernel.describe_json().c_str());
      return 0;
    }
    if (mcp) return run_mcp(kernel);

    if (have_rpc) {
      std::istringstream in(rpc);
      return run_requests(kernel, in);
    }

    if (rpc_file == "-") {
      // Streaming stdin: answer each request line as it arrives.
      return run_requests(kernel, std::cin);
    }
    std::string body;
    if (!read_file(rpc_file, body)) {
      std::fprintf(stderr, "blazingtable-studio: cannot read '%s'\n", rpc_file.c_str());
      return 1;
    }
    std::istringstream in(body);
    return run_requests(kernel, in);
  }
}
