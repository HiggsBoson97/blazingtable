#pragma once

#include <stdbool.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Unified JSON-driven C ABI for Blazingtable Desktop.
// Zero duplicated parameter structs: the Desktop app and `blazingtable` share
// 100% of PipeState through module_catalog's declarative JSON protocol, the ONE
// native `.btgrade` sidecar codec and live Unix-socket co-editing.

typedef struct bt_engine_t bt_engine_t;

typedef struct bt_stats_c {
  double gpu_ms;
  double wall_ms;
  double ane_ms;
  uint32_t dispatches;
  uint32_t fused_ops;
  uint32_t spatial_passes;
  uint32_t mask_passes;
  uint32_t cpu_islands;
  uint32_t out_width;
  uint32_t out_height;
  uint32_t nan_count;
  uint32_t inf_count;
  bool used_ane;
  bool used_fusion;
  double peak_rss_mb;
} bt_stats_c;

bt_engine_t* bt_create(const char* metallib_path);
void bt_destroy(bt_engine_t* eng);
void* bt_get_mtl_device(bt_engine_t* eng);

bool bt_load_raw(bt_engine_t* eng, const char* raw_path, char* err_buf, int err_len);
bool bt_get_raw_info(bt_engine_t* eng,
                     uint32_t* out_w,
                     uint32_t* out_h,
                     int32_t* out_orient,
                     bool* out_is_rgb);

// Unified JSON PipeState API (covers every catalogued op, multi-instance stacks,
// masks and AI ops)
bool bt_load_btgrade(bt_engine_t* eng, const char* grade_path, char* err_buf, int err_len);
bool bt_apply_json(bt_engine_t* eng,
                   const char* json_spec,
                   const char* base_dir,
                   char* err_buf,
                   int err_len);
void bt_reset_state(bt_engine_t* eng);
char* bt_get_state_json(bt_engine_t* eng);   // free with bt_free_string
char* bt_get_schema_json(void);              // free with bt_free_string
char* bt_get_op_catalog_json(void);          // free with bt_free_string
// Writes the ONE native `.btgrade` sidecar (atomic temp + rename).
bool bt_save_btgrade(bt_engine_t* eng,
                     const char* out_path,
                     char* err_buf,
                     int err_len);

// Zero-copy render straight into a CAMetalLayer/MTKView MTLTexture (120Hz)
bool bt_render_to_texture(bt_engine_t* eng,
                          void* mtl_texture,
                          bt_stats_c* out_stats);

// Zero-copy render of the unedited camera-normal baseline, for Before/After
// split-wipe and hold-to-compare. Same RAW, EXIF orientation and display
// options as bt_render_to_texture(), but a neutral 0 EV exposure + AgX tone map
// instead of the graded stack. Display-only: it never mutates the PipeState and
// therefore never leaks into a commit, a .btgrade or an export.
bool bt_render_original_to_texture(bt_engine_t* eng,
                                   void* mtl_texture,
                                   bt_stats_c* out_stats);

// WHY: P21 Wave 3 — interactive scrub render: same zero-copy drawable path but the commit
// WHY: returns without the host stall and publishes GPU telemetry into the engine's async
// WHY: slot; callers must not read pixels or the final nan/inf/gpu_ms until
// WHY: bt_wait_for_drawable_completion() drains the frame.
bool bt_render_to_texture_async(bt_engine_t* eng,
                                void* mtl_texture,
                                bt_stats_c* out_stats);

// WHY: waits for the last async drawable frame and folds its telemetry into out_stats. Returns
// WHY: false with err_buf set when that frame's command buffer failed, in which case out_stats
// WHY: carries the UINT32_MAX nan/inf sentinel. Safe when nothing is in flight: returns true and
// WHY: leaves every field of *out_stats untouched (a frame that does not exist can never
// WHY: fabricate an honest looking nan_count == 0 / inf_count == 0).
bool bt_wait_for_drawable_completion(bt_engine_t* eng,
                                     bt_stats_c* out_stats,
                                     char* err_buf,
                                     int err_len);

// WHY: P21 Wave 3 — cooperative render-pause gate for decisional inference: keeps MLX off the
// WHY: GPU while the darkroom scrubs 120 Hz RAW frames.
void bt_set_interactive_scrubbing(bool active);

// Full-res export via Apple Media Engine (HEIF/JPEG) or 8/16-bit PNG/TIFF
bool bt_export_full(bt_engine_t* eng,
                    const char* out_path,
                    int jpeg_quality,
                    int bpp,
                    double* out_export_ms,
                    char* err_buf,
                    int err_len);

// Instant embedded preview extraction for 100+ RAW/s filmstrip browsing
bool bt_extract_preview_rgba(const char* raw_path,
                             uint32_t max_dim,
                             uint8_t** out_rgba,
                             uint32_t* out_w,
                             uint32_t* out_h);

// Embedded Unix-socket live server for 120 Hz CLI <-> Desktop co-editing
bool bt_start_live_server(bt_engine_t* eng,
                          const char* session_name,
                          void (*on_remote_update)(void* ctx),
                          void* ctx,
                          char* err_buf,
                          int err_len);
void bt_stop_live_server(bt_engine_t* eng);

// v0.6.0 Offline Apple Silicon Scene Intelligence (Culling + Editable Match Look / Auto-Grade)
char* bt_cull_image_json(const char* image_path);  // free with bt_free_string
bool bt_match_look(bt_engine_t* eng,
                   const char* ref_image_path,
                   float impact,
                   float* out_pre_de,
                   float* out_post_de,
                   char* err_buf,
                   int err_len);
bool bt_auto_grade(bt_engine_t* eng,
                   float impact,
                   char* err_buf,
                   int err_len);

// v0.7.0 True 16-bit EDR Display, Live GPU Scopes, Soft-Proofing, Auto-Optics & HDR Export
void bt_set_display_options(bt_engine_t* eng,
                            bool edr_linear,
                            float hdr_headroom_ev,
                            bool clipping_zebras,
                            int32_t soft_proof_cs,  // 0=sRGB, 1=DisplayP3, 2=AdobeRGB, 3=Rec2020
                            bool auto_lens);
bool bt_get_scopes_histogram(bt_engine_t* eng, uint32_t out_hist1024[1024]);

// P18 Track C — live GPU pro scopes: borrowed MTLTexture on the engine's device
// (0=vectorscope 256x256, 1=waveform 256x128, 2=parade 384x128), zero copy.
void* bt_get_scope_texture(bt_engine_t* eng, int32_t kind);
typedef struct bt_scope_metrics_c {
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
} bt_scope_metrics_c;
bool bt_get_scope_metrics(bt_engine_t* eng, bt_scope_metrics_c* out);
// Display-only ICC soft-proofing + out-of-gamut warning. profile_or_icc_path is
// "srgb" | "display-p3" | "adobe-rgb" | "rec2020" | "/path/to.icc".
void bt_set_soft_proof(bt_engine_t* eng, bool enabled, const char* profile_or_icc_path,
                       bool gamut_warning, int32_t intent);
bool bt_export_hdr_gainmap(bt_engine_t* eng,
                           const char* out_path,
                           float hdr_headroom_ev,
                           int jpeg_quality,
                           double* out_export_ms,
                           char* err_buf,
                           int err_len);

void bt_free_string(char* s);
void bt_free_bytes(uint8_t* p);

#ifdef __cplusplus
}
#endif

