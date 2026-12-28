#pragma once

// Studio Kernel C ABI — the thin surface Step 3's SwiftUI Desktop app links to.
//
//   bt_studio_create()             one kernel = one MTLDevice/queue + one store
//   bt_studio_rpc()                full JSON-RPC 2.0 dispatcher (same methods as
//                                  `blazingtable agent`)
//   bt_studio_render_to_texture()  zero-copy live viewport render into an
//                                  MTKView/CAMetalLayer MTLTexture. ViewOptions
//                                  are display-only and never touch the grade.
//   bt_studio_destroy()            tears the kernel down
//   bt_studio_free_string()        frees any char* returned by this ABI
//
// The SwiftUI side owns zero duplicated state: every document, branch, commit,
// ledger entry and render lives in the kernel.

#include <stdbool.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct bt_studio_t bt_studio_t;

// Display-only viewport options. Never persisted, never hashed into a grade.
typedef struct bt_studio_view_opts_c {
  bool edr;                 // 16-bit EDR/linear extended-range display
  bool zebras;              // highlight/shadow clipping zebras
  bool soft_proof;          // soft-proof against soft_proof_color_space
  int32_t soft_proof_color_space;  // 0=sRGB 1=DisplayP3 2=AdobeRGB 3=Rec2020
  float zoom;               // viewport-only zoom (1.0 = fit)
  // P18 Track C — appended at the end so a zero-initialized caller stays 100%
  // compatible (both fields default to off / built-in soft_proof_color_space).
  bool gamut_warning;             // out-of-gamut magenta/cyan hatched warning overlay
  const char* soft_proof_icc_path;  // custom .icc/.icm profile (NULL/"" = built-in)
} bt_studio_view_opts_c;

typedef struct bt_studio_stats_c {
  double gpu_ms;
  double wall_ms;
  double ane_ms;
  uint32_t dispatches;
  uint32_t fused_ops;
  uint32_t out_width;
  uint32_t out_height;
  uint32_t nan_count;
  uint32_t inf_count;
  bool used_ane;
  bool used_fusion;
} bt_studio_stats_c;

// Creates a kernel. `metallib_path` may be NULL (auto-resolved);
// `store_dir` may be NULL ("./studio-store"). Returns NULL on failure.
bt_studio_t* bt_studio_create(const char* metallib_path, const char* store_dir);

void bt_studio_destroy(bt_studio_t* studio);

// Executes one JSON-RPC 2.0 request and returns the response JSON.
// The caller must free the result with bt_studio_free_string().
char* bt_studio_rpc(bt_studio_t* studio, const char* req_json);

// Live viewport render straight into a drawable MTLTexture (zero-copy).
// `ref_or_commit` is a branch name, "HEAD" or a commit hash.
// Returns false and fills err_buf on failure.
bool bt_studio_render_to_texture(bt_studio_t* studio,
                                const char* doc_id,
                                const char* ref_or_commit,
                                void* mtl_texture,
                                const bt_studio_view_opts_c* view_opts,
                                bt_studio_stats_c* out_stats,
                                char* err_buf,
                                int err_len);

// Same zero-copy drawable render, but of the unedited camera-normal baseline:
// identical source, geometry and display options, neutral 0 EV + AgX instead of
// the graded stack. This is what hold-to-compare and the split wipe draw, and
// it can never mutate the grade, the ledger, a .btgrade or an export.
bool bt_studio_render_original_to_texture(bt_studio_t* studio,
                                         const char* doc_id,
                                         void* mtl_texture,
                                         const bt_studio_view_opts_c* view_opts,
                                         bt_studio_stats_c* out_stats,
                                         char* err_buf,
                                         int err_len);

// 1024-bin RGB/luma histogram of the most recent drawable render (live scopes).
bool bt_studio_get_scopes_histogram(bt_studio_t* studio, uint32_t out_hist1024[1024]);

// P18 Track C — live GPU pro scopes: borrowed MTLTexture (same MTLDevice as the
// MTKView, zero copy). kind: 0=vectorscope 256x256, 1=waveform 256x128, 2=parade 384x128.
// Valid until the next drawable render on this kernel.
void* bt_studio_get_scope_texture(bt_studio_t* studio, int32_t kind);

// P18 Track C — lightweight GPU-accumulated scope metrics of the most recent
// drawable render (zero full-frame pixel readback in the UI).
typedef struct bt_studio_scope_metrics_c {
  float vectorscope_skin_line_pct;
  float vectorscope_mean_hue_deg;
  float vectorscope_mean_chroma;
  uint32_t gamut_out_of_gamut_pixels;
  uint32_t gamut_total_pixels;
  float gamut_out_of_gamut_pct;
  float luma_min;
  float luma_p50;
  float luma_max;
  bool valid;
} bt_studio_scope_metrics_c;
bool bt_studio_get_scope_metrics(bt_studio_t* studio, bt_studio_scope_metrics_c* out);

// The kernel's single shared MTLDevice (bridged void*), so the SwiftUI MTKView is
// created on the exact same device the kernel renders with (no cross-device copy).
void* bt_studio_get_mtl_device(bt_studio_t* studio);

// Shared decoded-RAW cache probe: 1 per unique source across all branches.
uint64_t bt_studio_decode_count(bt_studio_t* studio);

// Kernel descriptor JSON (version, GPU, methods). Free with bt_studio_free_string.
char* bt_studio_describe(bt_studio_t* studio);

/// P22-A — warm hs-decide-1-flash residency control. The kernel owns the single
/// process-wide helper; callers poll the lightweight status and only pay the cold
/// start once per session.
typedef struct bt_studio_decisional_status_c {
  bool running;
  bool resident;
  bool paused_for_scrub;
  char model_id[64];
  double cold_start_ms;
  uint64_t warm_infer_count;
  bool valid;
} bt_studio_decisional_status_c;

bool bt_studio_decisional_status(bt_studio_t* studio, bt_studio_decisional_status_c* out);
/// Starts the resident helper and loads the weights; fails loudly with
/// [MODEL_NOT_INSTALLED] in err_buf when the bundle or MLX runtime is absent.
bool bt_studio_decisional_warm(bt_studio_t* studio, char* err_buf, int err_len);
/// Releases the MX weights while keeping the helper process alive (next infer reloads).
bool bt_studio_decisional_evict(bt_studio_t* studio, char* err_buf, int err_len);
/// Cooperative render-pause gate: inference waits/stays paused while scrubbing is active.
bool bt_studio_decisional_set_scrubbing(bt_studio_t* studio, bool active);

void bt_studio_free_string(char* s);

#ifdef __cplusplus
}
#endif
