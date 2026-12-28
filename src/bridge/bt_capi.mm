#import "bridge/bt_capi.h"
#import "studio/session_host.h"
#import "core/raw_loader.h"
#import "core/scene_intel.h"
#include "core/btgrade_codec.h"
#include "core/module_catalog.h"
#import "metal/metal_engine.h"
#import "silicon/media_export.h"
#include "silicon/decisional_engine.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <mutex>
#include <string>

struct bt_engine_t {
  bt::MetalEngine engine;
  bt::PipeState state;
  std::string raw_path;
  std::mutex mu;
  // SAFETY: guards live_server creation, replacement and teardown only, so a
  // SAFETY: listener stop/join never runs while eng->mu is held.
  std::mutex live_mu;
  std::unique_ptr<bt::SessionHost> live_server;
};

static void set_err(char* buf, int len, const std::string& msg) {
  if (buf && len > 0) std::snprintf(buf, size_t(len), "%s", msg.c_str());
}

static char* dup_str(const std::string& s) {
  char* p = static_cast<char*>(std::malloc(s.size() + 1));
  if (p) std::memcpy(p, s.c_str(), s.size() + 1);
  return p;
}

// Display options (EDR, HDR headroom, zebras, soft-proof colour space, auto
// optics) are VIEWPORT state: every code path that rebuilds a PipeState from a
// file or a JSON spec must carry them over explicitly, otherwise toggling a
// slider would silently drop the on-screen EDR/soft-proof setup.
static void preserve_display_options(const bt::PipeState& prev,
                                    bt::PipeState& next,
                                    bool preserve_auto_lens = true) {
  next.colorout.edr_linear = prev.colorout.edr_linear;
  next.colorout.hdr_headroom_ev = prev.colorout.hdr_headroom_ev;
  next.colorout.clipping_zebras = prev.colorout.clipping_zebras;
  next.colorout.color_space = prev.colorout.color_space;
  next.colorout.display_p3 = prev.colorout.display_p3;
  // P18 Track C — soft-proof + gamut warning are display-only viewport state.
  next.soft_proof = prev.soft_proof;
  if (preserve_auto_lens) {
    next.lens.auto_lens = prev.lens.auto_lens;
  }
}

static void fill_stats(bt_stats_c* out_stats, const bt::PipeStats& stats) {
  if (!out_stats) return;
  out_stats->gpu_ms = stats.gpu_ms;
  out_stats->wall_ms = stats.wall_ms;
  out_stats->ane_ms = stats.ane_ms;
  out_stats->dispatches = stats.dispatch_count;
  out_stats->fused_ops = stats.fused_ops_count;
  out_stats->spatial_passes = stats.spatial_passes;
  out_stats->mask_passes = stats.mask_passes;
  out_stats->cpu_islands = stats.cpu_islands;
  out_stats->out_width = stats.out_width;
  out_stats->out_height = stats.out_height;
  out_stats->nan_count = stats.nan_count;
  out_stats->inf_count = stats.inf_count;
  out_stats->used_ane = stats.used_ane;
  out_stats->used_fusion = stats.used_fusion;
  out_stats->peak_rss_mb = stats.peak_rss_mb;
}

static void init_default_state(bt::PipeState& state) {
  state = bt::PipeState{};
  state.colorout.display_p3 = true;
  state.colorout.color_space = bt::OutputColorSpace::DisplayP3;
  state.agx.enabled = true;
  state.exposure.enabled = true;
  state.colorbalancergb.enabled = true;
}

static void commit_state(bt_engine_t* eng, bt::PipeState&& next) {
  next.colorout.display_p3 = true;
  next.colorout.color_space = bt::OutputColorSpace::DisplayP3;
  eng->state = std::move(next);
}

static bool render_state_to_texture(bt_engine_t* eng,
                                    const bt::PipeState& state,
                                    void* mtl_texture,
                                    bt_stats_c* out_stats,
                                    bool wait_for_completion = true) {
  id<MTLTexture> tex = (__bridge id<MTLTexture>)mtl_texture;
  bt::PipeStats stats;
  std::string err;
  // WHY: P21 Wave 3 — every synchronous caller (app draw + pixel readback tests) keeps the
  // WHY: host wait; only bt_render_to_texture_async() opts into the interactive commit.
  if (!eng->engine.render_to_drawable(state, tex, wait_for_completion, stats, err)) return false;
  fill_stats(out_stats, stats);
  return true;
}

extern "C" {

bt_engine_t* bt_create(const char* metallib_path) {
  auto* e = new bt_engine_t();
  std::string err;
  const std::string resolved = bt::resolve_metallib_path(metallib_path ? metallib_path : "");
  if (!e->engine.init(resolved, err)) {
    std::fprintf(stderr, "[blazingtable] init error: %s\n", err.c_str());
    delete e;
    return nullptr;
  }
  init_default_state(e->state);
  return e;
}

void bt_destroy(bt_engine_t* eng) {
  if (!eng) return;
  std::unique_ptr<bt::SessionHost> server;
  {
    std::lock_guard<std::mutex> lk(eng->live_mu);
    server = std::move(eng->live_server);
  }
  // SAFETY: stop/join the listener without eng->mu held, and destroy it before
  // SAFETY: the engine it borrows is freed.
  if (server) {
    server->stop();
    server.reset();
  }
  delete eng;
}

void* bt_get_mtl_device(bt_engine_t* eng) {
  return eng ? (__bridge void*)eng->engine.device() : nullptr;
}

bool bt_load_raw(bt_engine_t* eng, const char* raw_path, char* err_buf, int err_len) {
  if (!eng || !raw_path) return false;
  std::lock_guard<std::mutex> lk(eng->mu);
  std::string err;
  bool ok = eng->engine.load_raw(raw_path, err);
  if (ok) {
    eng->raw_path = raw_path;
  } else {
    set_err(err_buf, err_len, err);
  }
  return ok;
}

bool bt_get_raw_info(bt_engine_t* eng,
                     uint32_t* out_w,
                     uint32_t* out_h,
                     int32_t* out_orient,
                     bool* out_is_rgb) {
  if (!eng) return false;
  std::lock_guard<std::mutex> lk(eng->mu);
  if (!eng->engine.has_raw()) return false;
  const auto& ri = eng->engine.raw_info();
  if (out_w) *out_w = ri.width;
  if (out_h) *out_h = ri.height;
  if (out_orient) *out_orient = ri.flip;
  if (out_is_rgb) *out_is_rgb = ri.is_rgb_input;
  return true;
}

bool bt_load_btgrade(bt_engine_t* eng, const char* grade_path, char* err_buf, int err_len) {
  if (!eng || !grade_path) return false;
  std::lock_guard<std::mutex> lk(eng->mu);
  bt::PipeState next;
  bt::BtGradeMeta meta;
  std::string err;
  const bt::RawImageInfo* ri = eng->engine.has_raw() ? &eng->engine.raw_info() : nullptr;
  if (!bt::load_btgrade_file(grade_path, ri, next, meta, err)) {
    set_err(err_buf, err_len, err);
    return false;
  }
  commit_state(eng, std::move(next));
  return true;
}

bool bt_apply_json(bt_engine_t* eng,
                   const char* json_spec,
                   const char* /*base_dir*/,
                   char* err_buf,
                   int err_len) {
  if (!eng || !json_spec) return false;
  std::lock_guard<std::mutex> lk(eng->mu);
  bt::PipeState next;
  std::string err;
  const bt::RawImageInfo* ri = eng->engine.has_raw() ? &eng->engine.raw_info() : nullptr;
  if (!bt::lower_edit_spec(json_spec, ri, next, err)) {
    set_err(err_buf, err_len, err);
    return false;
  }
  commit_state(eng, std::move(next));
  return true;
}

void bt_reset_state(bt_engine_t* eng) {
  if (!eng) return;
  std::lock_guard<std::mutex> lk(eng->mu);
  init_default_state(eng->state);
}

char* bt_get_state_json(bt_engine_t* eng) {
  if (!eng) return nullptr;
  std::lock_guard<std::mutex> lk(eng->mu);
  return dup_str(bt::serialize_pipestate_to_json(eng->state));
}

char* bt_get_schema_json(void) {
  return dup_str(bt::get_edit_spec_schema());
}

char* bt_get_op_catalog_json(void) {
  return dup_str(bt::engine_op_catalog_json());
}

bool bt_save_btgrade(bt_engine_t* eng,
                     const char* out_path,
                     char* err_buf,
                     int err_len) {
  if (!eng || !out_path) return false;
  std::lock_guard<std::mutex> lk(eng->mu);
  bt::BtGradeMeta meta;
  if (eng->engine.has_raw()) {
    meta = bt::make_btgrade_meta(eng->engine.raw_info(), out_path, 90, 16);
  } else {
    meta.source_path_hint = std::filesystem::path(out_path).filename().string();
  }
  std::string err;
  if (!bt::write_btgrade_file(out_path, eng->state, meta, err)) {
    set_err(err_buf, err_len, err);
    return false;
  }
  return true;
}

bool bt_render_to_texture(bt_engine_t* eng,
                          void* mtl_texture,
                          bt_stats_c* out_stats) {
  if (!eng || !mtl_texture) return false;
  std::lock_guard<std::mutex> lk(eng->mu);
  if (!eng->engine.has_raw()) return false;
  return render_state_to_texture(eng, eng->state, mtl_texture, out_stats);
}

bool bt_render_original_to_texture(bt_engine_t* eng,
                                   void* mtl_texture,
                                   bt_stats_c* out_stats) {
  if (!eng || !mtl_texture) return false;
  std::lock_guard<std::mutex> lk(eng->mu);
  if (!eng->engine.has_raw()) return false;
  // Camera-normal baseline: identical geometry + identical display options,
  // zero grade. Built on the stack so the graded PipeState is never touched.
  bt::PipeState orig;
  orig.flip.enabled = eng->state.flip.enabled;
  orig.flip.orientation = eng->state.flip.orientation;
  orig.agx.enabled = true;
  orig.exposure.enabled = true;
  orig.exposure.ev = 0.0f;
  orig.exposure.black = 0.0f;
  orig.colorout.color_space = bt::OutputColorSpace::DisplayP3;
  orig.colorout.display_p3 = true;
  preserve_display_options(eng->state, orig, true);
  return render_state_to_texture(eng, orig, mtl_texture, out_stats);
}

bool bt_render_to_texture_async(bt_engine_t* eng,
                                void* mtl_texture,
                                bt_stats_c* out_stats) {
  if (!eng || !mtl_texture) return false;
  std::lock_guard<std::mutex> lk(eng->mu);
  if (!eng->engine.has_raw()) return false;
  // WHY: P21 Wave 3 — the interactive commit returns with commit-time telemetry only; the GPU
  // WHY: counters land in the async slot and stay unread until bt_wait_for_drawable_completion.
  return render_state_to_texture(eng, eng->state, mtl_texture, out_stats, false);
}

bool bt_wait_for_drawable_completion(bt_engine_t* eng,
                                     bt_stats_c* out_stats,
                                     char* err_buf,
                                     int err_len) {
  if (!eng) return false;
  std::lock_guard<std::mutex> lk(eng->mu);
  bt::PipeStats drained{};
  std::string err;
  bool had_frame = false;
  const bool ok = eng->engine.wait_for_drawable_completion(&drained, err, &had_frame);
  if (out_stats && had_frame) {
    // WHY: P22 R2 #8 — only the slot-owned fields of a frame that actually existed are folded
    // WHY: in, so the geometry/dispatch counts reported at commit time stay intact and a call
    // WHY: with nothing in flight leaves the caller's nan/inf/gpu_ms telemetry untouched.
    out_stats->nan_count = drained.nan_count;
    out_stats->inf_count = drained.inf_count;
    if (drained.gpu_ms > 0.0) out_stats->gpu_ms = drained.gpu_ms;
  }
  if (!ok) {
    set_err(err_buf, err_len, err.empty() ? std::string("Metal drawable command buffer failed") : err);
    return false;
  }
  return true;
}

void bt_set_interactive_scrubbing(bool active) {
  bt::DecisionalEngine::set_interactive_scrubbing(active);
}

bool bt_export_full(bt_engine_t* eng,
                    const char* out_path,
                    int jpeg_quality,
                    int bpp,
                    double* out_export_ms,
                    char* err_buf,
                    int err_len) {
  if (!eng || !out_path) return false;
  std::lock_guard<std::mutex> lk(eng->mu);
  if (!eng->engine.has_raw()) {
    set_err(err_buf, err_len, "No RAW image loaded");
    return false;
  }
  const bt::ExportFormat fmt = bt::detect_export_format(out_path, bpp > 0 ? bpp : 16);
  const bool pack16 = (fmt == bt::ExportFormat::PNG16 || fmt == bt::ExportFormat::TIFF16);
  bt::PipeState export_state = eng->state;
  export_state.colorout.edr_linear = false;
  export_state.colorout.hdr_gainmap = false;
  export_state.colorout.hdr_pq = false;
  export_state.colorout.clipping_zebras = false;
  bt::PipeStats stats;
  std::string err;
  if (!eng->engine.process(export_state, 0, 0, pack16, stats, err)) {
    set_err(err_buf, err_len, err);
    return false;
  }
  double exp_ms = 0.0;
  const float q = std::clamp(float(jpeg_quality > 0 ? jpeg_quality : 95) / 100.0f, 0.1f, 1.0f);
  if (!bt::export_image_media_engine(out_path, fmt, eng->engine.output_pixels(),
                                     eng->engine.output_width(), eng->engine.output_height(),
                                     export_state.colorout.color_space, q, exp_ms, err,
                                     export_state.colorout.icc_file, export_state.colorout.intent)) {
    set_err(err_buf, err_len, err);
    return false;
  }
  if (out_export_ms) *out_export_ms = exp_ms;
  return true;
}

bool bt_extract_preview_rgba(const char* raw_path,
                             uint32_t max_dim,
                             uint8_t** out_rgba,
                             uint32_t* out_w,
                             uint32_t* out_h) {
  if (!raw_path || !out_rgba || !out_w || !out_h) return false;
  bt::PreviewThumb thumb;
  if (!bt::extract_embedded_preview(raw_path, max_dim > 0 ? max_dim : 320, thumb)) return false;
  if (thumb.rgba.empty() || thumb.width == 0 || thumb.height == 0) return false;
  uint8_t* buf = static_cast<uint8_t*>(std::malloc(thumb.rgba.size()));
  if (!buf) return false;
  std::memcpy(buf, thumb.rgba.data(), thumb.rgba.size());
  *out_rgba = buf;
  *out_w = thumb.width;
  *out_h = thumb.height;
  return true;
}

// ABI: signature and error-buffer contract are frozen for the Swift app.
bool bt_start_live_server(bt_engine_t* eng,
                          const char* session_name,
                          void (*on_remote_update)(void* ctx),
                          void* ctx,
                          char* err_buf,
                          int err_len) {
  if (!eng || !session_name || !session_name[0]) return false;
  std::unique_ptr<bt::SessionHost> previous;
  {
    std::lock_guard<std::mutex> lk(eng->live_mu);
    previous = std::move(eng->live_server);
  }
  // SAFETY: the previous listener is stopped and joined outside eng->mu and
  // SAFETY: outside live_mu, so a state-update callback can never deadlock it.
  if (previous) {
    previous->stop();
    previous.reset();
  }
  auto server = std::make_unique<bt::SessionHost>(
      &eng->engine, &eng->state, &eng->raw_path, &eng->mu,
      [on_remote_update, ctx]() {
        if (on_remote_update) on_remote_update(ctx);
      });
  std::string err;
  if (!server->start(session_name, err)) {
    set_err(err_buf, err_len, err);
    server->stop();
    return false;
  }
  std::unique_ptr<bt::SessionHost> stale;
  {
    std::lock_guard<std::mutex> lk(eng->live_mu);
    stale = std::move(eng->live_server);
    eng->live_server = std::move(server);
  }
  if (stale) {
    stale->stop();
    stale.reset();
  }
  return true;
}

void bt_stop_live_server(bt_engine_t* eng) {
  if (!eng) return;
  std::unique_ptr<bt::SessionHost> server;
  {
    std::lock_guard<std::mutex> lk(eng->live_mu);
    server = std::move(eng->live_server);
  }
  // SAFETY: stop/join outside every lock so the worker can finish its current
  // SAFETY: request while holding eng->mu without deadlocking this caller.
  if (server) {
    server->stop();
    server.reset();
  }
}

char* bt_cull_image_json(const char* image_path) {
  if (!image_path || !image_path[0]) return nullptr;
  double total_ms = 0.0;
  auto res = bt::cull_images({std::string(image_path)}, total_ms);
  return dup_str(bt::format_cull_json(res, total_ms));
}

bool bt_match_look(bt_engine_t* eng,
                   const char* ref_image_path,
                   float impact,
                   float* out_pre_de,
                   float* out_post_de,
                   char* err_buf,
                   int err_len) {
  if (!eng || !ref_image_path || eng->raw_path.empty()) return false;
  std::lock_guard<std::mutex> lk(eng->mu);
  bt::PipeState next = eng->state;
  bt::MatchLookReport rep;
  if (!bt::solve_match_look({std::string(ref_image_path)}, eng->raw_path, impact, next, rep)) {
    set_err(err_buf, err_len, rep.error);
    return false;
  }
  commit_state(eng, std::move(next));
  if (out_pre_de) *out_pre_de = rep.pre_de2000;
  if (out_post_de) *out_post_de = rep.post_de2000;
  return true;
}

bool bt_auto_grade(bt_engine_t* eng,
                   float impact,
                   char* err_buf,
                   int err_len) {
  if (!eng || eng->raw_path.empty()) return false;
  std::lock_guard<std::mutex> lk(eng->mu);
  bt::PipeState next = eng->state;
  bt::MatchLookReport rep;
  if (!bt::solve_auto_grade(eng->raw_path, impact, next, rep)) {
    set_err(err_buf, err_len, rep.error);
    return false;
  }
  commit_state(eng, std::move(next));
  return true;
}

void bt_set_display_options(bt_engine_t* eng,
                            bool edr_linear,
                            float hdr_headroom_ev,
                            bool clipping_zebras,
                            int32_t soft_proof_cs,
                            bool auto_lens) {
  if (!eng) return;
  std::lock_guard<std::mutex> lk(eng->mu);
  eng->state.colorout.edr_linear = edr_linear;
  eng->state.colorout.hdr_headroom_ev = std::clamp(hdr_headroom_ev, 0.5f, 4.0f);
  eng->state.colorout.clipping_zebras = clipping_zebras;
  switch (soft_proof_cs) {
    case 0: eng->state.colorout.color_space = bt::OutputColorSpace::SRGB; eng->state.colorout.display_p3 = false; break;
    case 2: eng->state.colorout.color_space = bt::OutputColorSpace::AdobeRGB; eng->state.colorout.display_p3 = false; break;
    case 3: eng->state.colorout.color_space = bt::OutputColorSpace::Rec2020; eng->state.colorout.display_p3 = false; break;
    case 1:
    default: eng->state.colorout.color_space = bt::OutputColorSpace::DisplayP3; eng->state.colorout.display_p3 = true; break;
  }
  eng->state.lens.auto_lens = auto_lens;
}

bool bt_get_scopes_histogram(bt_engine_t* eng, uint32_t out_hist1024[1024]) {
  if (!eng || !out_hist1024) return false;
  std::lock_guard<std::mutex> lk(eng->mu);
  return eng->engine.copy_scopes_histogram(out_hist1024);
}

// P18 Track C — zero-copy borrowed live scope textures + GPU scope metrics.
void* bt_get_scope_texture(bt_engine_t* eng, int32_t kind) {
  if (!eng) return nullptr;
  std::lock_guard<std::mutex> lk(eng->mu);
  return eng->engine.scope_texture(kind);
}

bool bt_get_scope_metrics(bt_engine_t* eng, bt_scope_metrics_c* out) {
  if (!eng || !out) return false;
  std::lock_guard<std::mutex> lk(eng->mu);
  bt::ScopeMetrics m;
  if (!eng->engine.scope_metrics(m) || !m.valid) return false;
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

void bt_set_soft_proof(bt_engine_t* eng, bool enabled, const char* profile_or_icc_path,
                       bool gamut_warning, int32_t intent) {
  if (!eng) return;
  std::lock_guard<std::mutex> lk(eng->mu);
  const std::string target = profile_or_icc_path ? profile_or_icc_path : "";
  eng->state.soft_proof.enabled = enabled;
  eng->state.soft_proof.gamut_warning = gamut_warning;
  eng->state.soft_proof.intent = intent;
  const bool is_path = !target.empty() &&
                       (target.find('/') != std::string::npos ||
                        (target.size() > 4 &&
                         (target.compare(target.size() - 4, 4, ".icc") == 0 ||
                          target.compare(target.size() - 4, 4, ".icm") == 0)));
  eng->state.soft_proof.profile = target;
  eng->state.soft_proof.icc_path = is_path ? target : std::string();
}

bool bt_export_hdr_gainmap(bt_engine_t* eng,
                           const char* out_path,
                           float hdr_headroom_ev,
                           int jpeg_quality,
                           double* out_export_ms,
                           char* err_buf,
                           int err_len) {
  if (!eng || !out_path) return false;
  std::lock_guard<std::mutex> lk(eng->mu);
  if (!eng->engine.has_raw()) { set_err(err_buf, err_len, "No RAW image loaded"); return false; }
  bt::PipeState st = eng->state;
  st.colorout.hdr_gainmap = true;
  st.colorout.edr_linear = false;
  st.colorout.hdr_headroom_ev = std::clamp(hdr_headroom_ev, 0.5f, 4.0f);
  bt::PipeStats stats{};
  std::string err;
  if (!eng->engine.process(st, 0, 0, false, stats, err)) { set_err(err_buf, err_len, err); return false; }
  double exp_ms = 0.0;
  const bt::ExportFormat fmt = bt::detect_export_format(out_path, 8);
  const float q = std::clamp(float(jpeg_quality > 0 ? jpeg_quality : 95) / 100.0f, 0.1f, 1.0f);
  if (!bt::export_hdr_gainmap_media_engine(out_path, fmt,
                                           static_cast<const uint8_t*>(eng->engine.output_pixels()),
                                           eng->engine.linear_hdr_pixels(),
                                           eng->engine.output_width(), eng->engine.output_height(),
                                           st.colorout.color_space, st.colorout.hdr_headroom_ev,
                                           q, exp_ms, err)) {
    set_err(err_buf, err_len, err);
    return false;
  }
  if (out_export_ms) *out_export_ms = exp_ms;
  return true;
}

void bt_free_string(char* s) { std::free(s); }
void bt_free_bytes(uint8_t* p) { std::free(p); }

}  // extern "C"
