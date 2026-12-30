/// Blazingtable P28-B5a — spatial / geometry uniform builders for the HIP engine.
///
/// Pure host code (no device calls), lifted from \`src/metal/metal_engine_spatial.mm\` and
/// \`src/metal/metal_engine.mm\` so the HIP kernels receive byte-identical blocks.

#include "hip/hip_engine.h"

#include "core/types.h"

#include <algorithm>
#include <cmath>

namespace bt {
namespace hipd {

FlipCropUniforms make_flipcrop_uniforms(uint32_t src_w, uint32_t src_h, uint32_t dst_w,
                                        uint32_t dst_h, uint32_t flip_mode, uint32_t aa_mode,
                                        const CropParams& crop) {
  FlipCropUniforms u{};
  u.src_w = src_w;
  u.src_h = src_h;
  u.dst_w = dst_w;
  u.dst_h = dst_h;
  u.flip_mode = flip_mode;
  u.aa_mode = aa_mode;
  u.cx = crop.enabled ? crop.cx : 0.0f;
  u.cy = crop.enabled ? crop.cy : 0.0f;
  u.cw = crop.enabled ? crop.cw : 1.0f;
  u.ch = crop.enabled ? crop.ch : 1.0f;
  return u;
}

LocalContrastUniforms make_local_contrast_uniforms(uint32_t w, uint32_t h, uint32_t mode,
                                                   uint32_t radius, float f0, float f1, float f2,
                                                   float f3) {
  LocalContrastUniforms u{};
  u.width = w;
  u.height = h;
  u.mode = mode;
  u.radius = radius;
  u.f0 = f0;
  u.f1 = f1;
  u.f2 = f2;
  u.f3 = f3;
  return u;
}

GrainDitherUniforms make_grain_dither_uniforms(const PipeState& state, uint32_t w, uint32_t h,
                                               bool pack_16bit) {
  GrainDitherUniforms u{};
  u.width = w;
  u.height = h;
  u.grain_en = state.grain.enabled ? 1u : 0u;
  u.dither_en = state.dither.enabled ? 1u : 0u;
  u.grain_strength = state.grain.strength * 0.01f;
  u.grain_scale = state.grain.scale;
  u.midtones_bias = state.grain.midtones_bias;
  u.dither_amp = pack_16bit ? (1.0f / 65535.0f) : (1.0f / 255.0f);
  return u;
}

BordersUniforms make_borders_uniforms(const PipeState& state, uint32_t w, uint32_t h,
                                      uint32_t* out_w, uint32_t* out_h) {
  uint32_t pl = 0, pr = 0, pt = 0, pb = 0;
  float fc[3] = {1.0f, 1.0f, 1.0f};
  if (state.borders.enabled) {
    const uint32_t pad = std::max(
        1u, uint32_t(std::lround(std::min(w, h) * std::clamp(state.borders.size, 0.005f, 0.4f))));
    pl = pr = pt = pb = pad;
    fc[0] = state.borders.color[0];
    fc[1] = state.borders.color[1];
    fc[2] = state.borders.color[2];
  } else {
    pl = uint32_t(std::lround(w * std::max(0.0f, state.enlargecanvas.percent_left * 0.01f)));
    pr = uint32_t(std::lround(w * std::max(0.0f, state.enlargecanvas.percent_right * 0.01f)));
    pt = uint32_t(std::lround(h * std::max(0.0f, state.enlargecanvas.percent_top * 0.01f)));
    pb = uint32_t(std::lround(h * std::max(0.0f, state.enlargecanvas.percent_bottom * 0.01f)));
    fc[0] = state.enlargecanvas.color[0];
    fc[1] = state.enlargecanvas.color[1];
    fc[2] = state.enlargecanvas.color[2];
  }
  const uint32_t nw = w + pl + pr;
  const uint32_t nh = h + pt + pb;
  BordersUniforms u{};
  u.src_w = w;
  u.src_h = h;
  u.dst_w = nw;
  u.dst_h = nh;
  u.off_x = pl;
  u.off_y = pt;
  u.fill_color.x = fc[0];
  u.fill_color.y = fc[1];
  u.fill_color.z = fc[2];
  u.fill_color.w = 1.0f;
  if (out_w) *out_w = nw;
  if (out_h) *out_h = nh;
  return u;
}

}  // namespace hipd
}  // namespace bt
