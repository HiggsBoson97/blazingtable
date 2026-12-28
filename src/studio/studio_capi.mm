// Studio Kernel C ABI — thin Objective-C++ wrapper over StudioKernel.
//
// Nothing lives here except argument marshalling: no pixel math, no state, no
// duplicated document model. The SwiftUI app therefore drives exactly the same
// kernel `blazingtable agent` uses.

#include "studio/studio_capi.h"

#include "core/types.h"
#include "metal/metal_engine.h"
#include "silicon/decisional_engine.h"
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
  // P18 Track C — custom ICC soft-proof profile + out-of-gamut warning overlay.
  v.gamut_warning = o->gamut_warning;
  if (o->soft_proof_icc_path && o->soft_proof_icc_path[0] != '\0') {
    v.soft_proof_icc_path = o->soft_proof_icc_path;
    v.soft_proof_profile = o->soft_proof_icc_path;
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
    std::fprintf(stderr, "[blazingtable-agent] init error: %s\n", err.c_str());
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

// P18 Track C — borrowed GPU scope texture (zero copy on the kernel's MTLDevice).
void* bt_studio_get_scope_texture(bt_studio_t* studio, int32_t kind) {
  if (!studio || !studio->ready) return nullptr;
  return studio->kernel.scope_texture(kind);
}

bool bt_studio_get_scope_metrics(bt_studio_t* studio, bt_studio_scope_metrics_c* out) {
  if (!studio || !studio->ready || !out) return false;
  bt::ScopeMetrics m;
  if (!studio->kernel.scope_metrics(m) || !m.valid) return false;
  out->vectorscope_skin_line_pct = m.vectorscope_skin_line_pct;
  out->vectorscope_mean_hue_deg = m.vectorscope_mean_hue_deg;
  out->vectorscope_mean_chroma = m.vectorscope_mean_chroma;
  out->gamut_out_of_gamut_pixels = m.gamut_out_of_gamut_pixels;
  out->gamut_total_pixels = m.gamut_total_pixels;
  out->gamut_out_of_gamut_pct = m.gamut_out_of_gamut_pct;
  out->luma_min = m.luma_min;
  out->luma_p50 = m.luma_p50;
  out->luma_max = m.luma_max;
  out->valid = true;
  return true;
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

bool bt_studio_decisional_status(bt_studio_t* studio, bt_studio_decisional_status_c* out) {
  if (!out) return false;
  std::memset(out, 0, sizeof(*out));
  if (!studio || !studio->ready) return false;
  const bt::DecisionalStatus st = bt::DecisionalEngine::shared().status();
  out->running = st.running;
  out->resident = st.resident;
  out->paused_for_scrub = st.paused_for_scrub;
  std::snprintf(out->model_id, sizeof(out->model_id), "%s", st.model_id.c_str());
  out->cold_start_ms = st.cold_start_ms;
  out->warm_infer_count = st.warm_infer_count;
  out->valid = true;
  return true;
}

bool bt_studio_decisional_warm(bt_studio_t* studio, char* err_buf, int err_len) {
  if (!studio || !studio->ready) {
    set_err(err_buf, err_len, "studio kernel not initialized");
    return false;
  }
  bt::DecisionalEngine& engine = bt::DecisionalEngine::shared();
  if (engine.running() && engine.resident()) return true;
  if (engine.running()) engine.stop();
  std::string err;
  if (!engine.start(bt::DecisionalEngine::config_from_env(), err)) {
    set_err(err_buf, err_len, err.empty()
                                 ? std::string("[MODEL_NOT_INSTALLED] hs-decide-1-flash runtime unavailable")
                                 : err);
    return false;
  }
  return true;
}

bool bt_studio_decisional_evict(bt_studio_t* studio, char* err_buf, int err_len) {
  if (!studio || !studio->ready) {
    set_err(err_buf, err_len, "studio kernel not initialized");
    return false;
  }
  std::string err;
  if (!bt::DecisionalEngine::shared().evict(&err)) {
    set_err(err_buf, err_len, err);
    return false;
  }
  return true;
}

bool bt_studio_decisional_set_scrubbing(bt_studio_t* studio, bool active) {
  if (!studio || !studio->ready) return false;
  bt::DecisionalEngine::set_interactive_scrubbing(active);
  return true;
}

void bt_studio_free_string(char* s) { std::free(s); }

}  // extern "C"
