// Studio Kernel C ABI — thin Objective-C++ wrapper over StudioKernel.
//
// Nothing lives here except argument marshalling: no pixel math, no state, no
// duplicated document model. The SwiftUI app therefore drives exactly the same
// kernel the CLI and the MCP server use.

#include "studio/studio_capi.h"

#include "core/types.h"
#include "metal/metal_engine.h"
#include "studio/studio_kernel.h"

#import <Metal/Metal.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>

struct bt_studio_t {
  bt::studio::StudioKernel kernel;
  bool ready = false;
};

static void set_err(char* buf, int len, const std::string& msg) {
  if (buf && len > 0) std::snprintf(buf, size_t(len), "%s", msg.c_str());
}

static char* dup_str(const std::string& s) {
  char* p = static_cast<char*>(std::malloc(s.size() + 1));
  if (p) std::memcpy(p, s.c_str(), s.size() + 1);
  return p;
}

static bt::studio::ViewOptions to_view(const bt_studio_view_opts_c* o) {
  bt::studio::ViewOptions v;
  if (!o) return v;
  v.edr = o->edr;
  v.zebras = o->zebras;
  v.soft_proof = o->soft_proof;
  switch (o->soft_proof_color_space) {
    case 0: v.soft_proof_profile = "srgb"; break;
    case 2: v.soft_proof_profile = "adobe-rgb"; break;
    case 3: v.soft_proof_profile = "rec2020"; break;
    case 1:
    default: v.soft_proof_profile = "display-p3"; break;
  }
  v.zoom = o->zoom > 0.0f ? o->zoom : 1.0f;
  return v;
}

static void fill_stats(bt_studio_stats_c* out_stats, const bt::PipeStats& stats) {
  if (!out_stats) return;
  out_stats->gpu_ms = stats.gpu_ms;
  out_stats->wall_ms = stats.wall_ms;
  out_stats->ane_ms = stats.ane_ms;
  out_stats->dispatches = stats.dispatch_count;
  out_stats->fused_ops = stats.fused_ops_count;
  out_stats->out_width = stats.out_width;
  out_stats->out_height = stats.out_height;
  out_stats->nan_count = stats.nan_count;
  out_stats->inf_count = stats.inf_count;
  out_stats->used_ane = stats.used_ane;
  out_stats->used_fusion = stats.used_fusion;
}

extern "C" {

bt_studio_t* bt_studio_create(const char* metallib_path, const char* store_dir) {
  auto* s = new bt_studio_t();
  std::string err;
  if (!s->kernel.init(metallib_path ? std::string(metallib_path) : std::string(),
                      store_dir ? std::string(store_dir) : std::string("./studio-store"), err)) {
    std::fprintf(stderr, "[blazingtable-studio] init error: %s\n", err.c_str());
    delete s;
    return nullptr;
  }
  s->ready = true;
  return s;
}

void bt_studio_destroy(bt_studio_t* studio) { delete studio; }

char* bt_studio_rpc(bt_studio_t* studio, const char* req_json) {
  if (!studio || !studio->ready || !req_json) return nullptr;
  return dup_str(studio->kernel.dispatch_rpc(req_json));
}

bool bt_studio_render_to_texture(bt_studio_t* studio,
                                const char* doc_id,
                                const char* ref_or_commit,
                                void* mtl_texture,
                                const bt_studio_view_opts_c* view_opts,
                                bt_studio_stats_c* out_stats,
                                char* err_buf,
                                int err_len) {
  if (!studio || !studio->ready) {
    set_err(err_buf, err_len, "studio kernel not initialized");
    return false;
  }
  if (!doc_id || !mtl_texture) {
    set_err(err_buf, err_len, "doc_id and mtl_texture are required");
    return false;
  }
  bt::PipeStats stats{};
  const bt::studio::ViewOptions view = to_view(view_opts);
  std::string err;
  if (!studio->kernel.render_to_texture(doc_id, ref_or_commit ? std::string(ref_or_commit) : std::string(),
                                        mtl_texture, view, stats, err)) {
    set_err(err_buf, err_len, err);
    return false;
  }
  fill_stats(out_stats, stats);
  return true;
}

bool bt_studio_render_original_to_texture(bt_studio_t* studio,
                                         const char* doc_id,
                                         void* mtl_texture,
                                         const bt_studio_view_opts_c* view_opts,
                                         bt_studio_stats_c* out_stats,
                                         char* err_buf,
                                         int err_len) {
  if (!studio || !studio->ready) {
    set_err(err_buf, err_len, "studio kernel not initialized");
    return false;
  }
  if (!doc_id || !mtl_texture) {
    set_err(err_buf, err_len, "doc_id and mtl_texture are required");
    return false;
  }
  bt::PipeStats stats{};
  const bt::studio::ViewOptions view = to_view(view_opts);
  std::string err;
  if (!studio->kernel.render_original_to_texture(doc_id, mtl_texture, view, stats, err)) {
    set_err(err_buf, err_len, err);
    return false;
  }
  fill_stats(out_stats, stats);
  return true;
}

bool bt_studio_get_scopes_histogram(bt_studio_t* studio, uint32_t out_hist1024[1024]) {
  if (!studio || !studio->ready || !out_hist1024) return false;
  return studio->kernel.copy_scopes_histogram(out_hist1024);
}

void* bt_studio_get_mtl_device(bt_studio_t* studio) {
  if (!studio || !studio->ready) return nullptr;
  return studio->kernel.mtl_device();
}

uint64_t bt_studio_decode_count(bt_studio_t* studio) {
  return studio ? studio->kernel.decode_count() : 0;
}

char* bt_studio_describe(bt_studio_t* studio) {
  if (!studio || !studio->ready) return nullptr;
  return dup_str(studio->kernel.describe_json());
}

void bt_studio_free_string(char* s) { std::free(s); }

}  // extern "C"
