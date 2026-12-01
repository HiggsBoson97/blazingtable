// blazingtabled — Persistent Apple Silicon Metal 4 Daemon (v0.5.0)
// Keeps MetalEngine, compiled PSOs, decoded RAW, and post-demosaic GPU buffers warm
// across CLI / agent invocations over a user-only 0600 Unix domain socket.

#import "core/daemon.h"
#import "metal/metal_engine.h"

#include <csignal>
#include <cstdio>
#include <mutex>
#include <string>

static bt::DaemonServer* g_server = nullptr;
static void on_sig(int) {
  if (g_server) g_server->stop();
}

int main(int argc, char** argv) {
  @autoreleasepool {
    std::string session = "default";
    for (int i = 1; i < argc; ++i) {
      std::string a = argv[i];
      if (a == "--session" && i + 1 < argc) {
        session = argv[++i];
      } else if (a == "--version" || a == "-v") {
        std::printf("blazingtabled %s (Apple Silicon Metal 4 Persistent Engine)\n", BLAZINGTABLE_VERSION);
        return 0;
      }
    }

    bt::MetalEngine engine;
    std::string err;
    if (!engine.init(bt::resolve_metallib_path(), err)) {
      std::fprintf(stderr, "[blazingtabled] Metal init failed: %s\n", err.c_str());
      return 4;
    }

    bt::PipeState state;
    std::string raw_path;
    std::mutex mu;
    bt::DaemonServer server(&engine, &state, &raw_path, &mu);
    g_server = &server;
    std::signal(SIGINT, on_sig);
    std::signal(SIGTERM, on_sig);
    std::signal(SIGPIPE, SIG_IGN);

    if (!server.start(session, err)) {
      std::fprintf(stderr, "[blazingtabled] failed to start on session '%s': %s\n",
                   session.c_str(), err.c_str());
      return 2;
    }
    server.run_blocking();
    g_server = nullptr;
    return 0;
  }
}
