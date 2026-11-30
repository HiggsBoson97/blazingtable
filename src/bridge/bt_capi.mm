#import "bridge/bt_capi.h"
#import "core/xmp_parser.h"
#import "metal/metal_engine.h"
#import "silicon/media_export.h"
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <string>

struct bt_engine_t {
  bt::MetalEngine engine;
  bt::PipeState base_state;
};

static void apply_c_params(const bt::PipeState& base,
                           const bt_params_c& c,
                           bt::PipeState& s) {
  s = base;
  s.exposure.enabled = true;
  s.exposure.ev = c.exposure_ev;
  s.exposure.black = c.exposure_black;

  if (std::fabs(c.wb_temp_scale - 1.0f) > 1e-4f || std::fabs(c.wb_tint_scale - 1.0f) > 1e-4f) {
    s.temperature.enabled = true;
    s.temperature.override_wb = true;
    s.temperature.mul[0] = base.temperature.override_wb ? base.temperature.mul[0] * c.wb_temp_scale : 2.0f * c.wb_temp_scale;
    s.temperature.mul[1] = 1.0f;
    s.temperature.mul[2] = base.temperature.override_wb ? base.temperature.mul[2] * c.wb_tint_scale : 1.6f * c.wb_tint_scale;
    s.temperature.mul[3] = 1.0f;
  }

  s.toneequal.enabled = c.toneequal_enabled;
  s.toneequal.ev[0] = c.te_shadows * 0.8f;
  s.toneequal.ev[1] = c.te_shadows;
  s.toneequal.ev[2] = c.te_shadows * 0.75f;
  s.toneequal.ev[3] = c.te_midtones * 0.5f;
  s.toneequal.ev[4] = c.te_midtones;
  s.toneequal.ev[5] = c.te_midtones * 0.5f;
  s.toneequal.ev[6] = c.te_highlights * 0.75f;
  s.toneequal.ev[7] = c.te_highlights;
  s.toneequal.ev[8] = c.te_highlights * 0.8f;

  s.denoiseprofile.enabled = c.denoise_enabled;
  s.denoiseprofile.strength = c.denoise_strength;

  s.diffuse.enabled = c.diffuse_enabled;
  s.diffuse.iterations = std::clamp(c.diffuse_iterations, 1, 16);
  s.diffuse.sharpness = c.diffuse_sharpness;

  s.atrous.enabled = c.atrous_enabled;
  s.atrous.luma_gain[0] = 1.0f + c.atrous_detail;
  s.atrous.luma_gain[1] = 1.0f + c.atrous_detail * 0.6f;
  s.atrous.luma_gain[2] = 1.0f + c.atrous_detail * 0.3f;

  s.colorbalancergb.enabled = c.cb_enabled;
  s.colorbalancergb.contrast = c.cb_contrast;
  s.colorbalancergb.vibrance = c.cb_vibrance;
  s.colorbalancergb.saturation_global = c.cb_saturation;

  s.filmicrgb.enabled = c.filmic_enabled;
  s.filmicrgb.contrast = c.filmic_contrast;
  s.agx.enabled = c.agx_enabled && !c.filmic_enabled;

  if (c.drawn_mask_enabled) {
    s.colorbalancergb.mask.enabled = true;
    s.colorbalancergb.mask.opacity = c.mask_opacity;
    s.colorbalancergb.mask.shapes.clear();
    bt::MaskShape sh;
    sh.kind = bt::MaskShapeKind::Circle;
    sh.cx = c.mask_cx;
    sh.cy = c.mask_cy;
    sh.rx = c.mask_radius;
    sh.ry = c.mask_radius;
    sh.feather = c.mask_feather;
    sh.opacity = 1.0f;
    s.colorbalancergb.mask.shapes.push_back(sh);
  } else {
    s.colorbalancergb.mask.enabled = false;
  }

  s.ane.enabled = c.ane_mask_enabled;
  s.ane.ai_subject_mask = c.ane_mask_enabled;
  s.ane.ai_mask_exposure_boost = c.ane_boost;

  s.enable_fusion = c.enable_fusion;
  s.colorout.display_p3 = c.display_p3;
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
  return e;
}

void bt_destroy(bt_engine_t* eng) { delete eng; }

void* bt_get_mtl_device(bt_engine_t* eng) {
  return eng ? (__bridge void*)eng->engine.device() : nullptr;
}

bool bt_load_raw(bt_engine_t* eng, const char* raw_path, char* err_buf, int err_len) {
  if (!eng || !raw_path) return false;
  std::string err;
  bool ok = eng->engine.load_raw(raw_path, err);
  if (!ok && err_buf && err_len > 0) {
    std::snprintf(err_buf, size_t(err_len), "%s", err.c_str());
  }
  return ok;
}

void bt_default_params(bt_params_c* p) {
  if (!p) return;
  std::memset(p, 0, sizeof(*p));
  p->exposure_ev = 0.0f;
  p->wb_temp_scale = 1.0f;
  p->wb_tint_scale = 1.0f;
  p->toneequal_enabled = true;
  p->denoise_enabled = true;
  p->denoise_strength = 0.8f;
  p->diffuse_enabled = true;
  p->diffuse_iterations = 6;
  p->diffuse_sharpness = 0.25f;
  p->atrous_enabled = false;
  p->cb_enabled = true;
  p->cb_contrast = 0.08f;
  p->cb_vibrance = 0.15f;
  p->filmic_enabled = true;
  p->filmic_contrast = 1.25f;
  p->drawn_mask_enabled = false;
  p->mask_cx = 0.5f;
  p->mask_cy = 0.5f;
  p->mask_radius = 0.28f;
  p->mask_feather = 0.08f;
  p->mask_opacity = 0.85f;
  p->ane_mask_enabled = false;
  p->ane_boost = 0.5f;
  p->enable_fusion = true;
  p->display_p3 = true;
}

bool bt_load_xmp(bt_engine_t* eng, const char* xmp_path, bt_params_c* out_params) {
  if (!eng || !xmp_path) return false;
  std::string err;
  if (!bt::parse_darktable_xmp(xmp_path, eng->base_state, err)) return false;
  if (out_params) {
    bt_default_params(out_params);
    out_params->exposure_ev = eng->base_state.exposure.ev;
    out_params->exposure_black = eng->base_state.exposure.black;
    out_params->toneequal_enabled = eng->base_state.toneequal.enabled;
    out_params->denoise_enabled = eng->base_state.denoiseprofile.enabled;
    out_params->denoise_strength = eng->base_state.denoiseprofile.strength;
    out_params->diffuse_enabled = eng->base_state.diffuse.enabled;
    out_params->diffuse_iterations = eng->base_state.diffuse.iterations;
    out_params->diffuse_sharpness = eng->base_state.diffuse.sharpness;
    out_params->atrous_enabled = eng->base_state.atrous.enabled;
    out_params->cb_enabled = eng->base_state.colorbalancergb.enabled;
    out_params->cb_contrast = eng->base_state.colorbalancergb.contrast;
    out_params->cb_vibrance = eng->base_state.colorbalancergb.vibrance;
    out_params->cb_saturation = eng->base_state.colorbalancergb.saturation_global;
    out_params->filmic_enabled = eng->base_state.filmicrgb.enabled;
    out_params->filmic_contrast = eng->base_state.filmicrgb.contrast;
    out_params->drawn_mask_enabled = eng->base_state.colorbalancergb.mask.enabled;
  }
  return true;
}

bool bt_render_to_texture(bt_engine_t* eng,
                            const bt_params_c* params,
                            void* mtl_texture,
                            bt_stats_c* out_stats) {
  if (!eng || !params || !mtl_texture) return false;
  bt::PipeState st;
  apply_c_params(eng->base_state, *params, st);
  id<MTLTexture> tex = (__bridge id<MTLTexture>)mtl_texture;
  bt::PipeStats ps;
  std::string err;
  bool ok = eng->engine.render_to_drawable(st, tex, ps, err);
  if (out_stats) {
    out_stats->gpu_ms = ps.gpu_ms;
    out_stats->wall_ms = ps.wall_ms;
    out_stats->ane_ms = ps.ane_ms;
    out_stats->dispatches = ps.dispatch_count;
    out_stats->fused_ops = ps.fused_ops_count;
    out_stats->spatial_passes = ps.spatial_passes;
    out_stats->mask_passes = ps.mask_passes;
    out_stats->cpu_islands = ps.cpu_islands;
    out_stats->out_width = ps.out_width;
    out_stats->out_height = ps.out_height;
    out_stats->used_ane = ps.used_ane;
    out_stats->used_fusion = ps.used_fusion;
    out_stats->peak_rss_mb = ps.peak_rss_mb;
  }
  return ok;
}

bool bt_export_full(bt_engine_t* eng,
                      const bt_params_c* params,
                      const char* out_path,
                      double* out_export_ms) {
  if (!eng || !params || !out_path) return false;
  bt::PipeState st;
  apply_c_params(eng->base_state, *params, st);
  const auto fmt = bt::detect_export_format(out_path);
  const bool is16 = (fmt == bt::ExportFormat::PNG16 || fmt == bt::ExportFormat::TIFF16);
  bt::PipeStats ps;
  std::string err;
  if (!eng->engine.process(st, 0, 0, is16, ps, err)) return false;
  double ems = 0.0;
  bool ok = bt::export_image_media_engine(out_path, fmt, eng->engine.output_pixels(),
                                            eng->engine.output_width(), eng->engine.output_height(),
                                            st.colorout.display_p3, 0.92f, ems, err);
  if (out_export_ms) *out_export_ms = ems;
  return ok;
}

}  // extern "C"
