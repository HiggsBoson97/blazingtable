#pragma once

#include <stdbool.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct bt_engine_t bt_engine_t;

typedef struct bt_params_c {
  float exposure_ev;
  float exposure_black;
  float wb_temp_scale;   // red multiplier scale
  float wb_tint_scale;   // blue multiplier scale
  bool toneequal_enabled;
  float te_shadows;      // -2..+2 EV
  float te_midtones;     // -2..+2 EV
  float te_highlights;   // -2..+2 EV
  bool denoise_enabled;
  float denoise_strength;
  bool diffuse_enabled;
  int32_t diffuse_iterations;
  float diffuse_sharpness;
  bool atrous_enabled;
  float atrous_detail;
  bool cb_enabled;
  float cb_contrast;
  float cb_vibrance;
  float cb_saturation;
  bool filmic_enabled;
  float filmic_contrast;
  bool agx_enabled;
  bool drawn_mask_enabled;
  float mask_cx;
  float mask_cy;
  float mask_radius;
  float mask_feather;
  float mask_opacity;
  bool ane_mask_enabled;
  float ane_boost;
  bool enable_fusion;
  bool display_p3;
} bt_params_c;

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
  bool used_ane;
  bool used_fusion;
  double peak_rss_mb;
} bt_stats_c;

bt_engine_t* bt_create(const char* metallib_path);
void bt_destroy(bt_engine_t* eng);
void* bt_get_mtl_device(bt_engine_t* eng);

bool bt_load_raw(bt_engine_t* eng, const char* raw_path, char* err_buf, int err_len);
bool bt_load_xmp(bt_engine_t* eng, const char* xmp_path, bt_params_c* out_params);
void bt_default_params(bt_params_c* p);

// Zero-copy render straight into a CAMetalLayer/MTKView MTLTexture (120Hz EDR)
bool bt_render_to_texture(bt_engine_t* eng,
                            const bt_params_c* params,
                            void* mtl_texture,
                            bt_stats_c* out_stats);

// Full-res export via Apple Media Engine (HEIF/JPEG) or 16-bit PNG/TIFF
bool bt_export_full(bt_engine_t* eng,
                      const bt_params_c* params,
                      const char* out_path,
                      double* out_export_ms);

#ifdef __cplusplus
}
#endif
