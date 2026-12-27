/// P19 Track B — Unlimited Multi-Instance Compiled Layer DAG (core implementation).

#include "core/types.h"
#include "core/layer_dag.h"
#include "core/spline_lut.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <iomanip>
#include <limits>
#include <map>
#include <set>
#include <sstream>

namespace bt {

namespace {

constexpr float kLayerDegToRad = 3.14159265358979323846f / 180.0f;

inline float fold_neg_zero(float v) {
  uint32_t bits = 0;
  std::memcpy(&bits, &v, sizeof(bits));
  if ((bits & 0x7FFFFFFFu) == 0u) return 0.0f;
  return v;
}

inline bool f32_finite(float v) {
  uint32_t bits = 0;
  std::memcpy(&bits, &v, sizeof(bits));
  return ((bits >> 23) & 0xFFu) != 0xFFu;
}

std::string json_quote(const std::string& s) {
  std::string out;
  out.reserve(s.size() + 2);
  out.push_back('"');
  for (unsigned char c : s) {
    switch (c) {
      case '"': out += "\\\""; break;
      case '\\': out += "\\\\"; break;
      case '\n': out += "\\n"; break;
      case '\r': out += "\\r"; break;
      case '\t': out += "\\t"; break;
      case '\b': out += "\\b"; break;
      case '\f': out += "\\f"; break;
      default:
        if (c < 0x20) {
          char buf[8];
          std::snprintf(buf, sizeof(buf), "\\u%04x", unsigned(c));
          out += buf;
        } else {
          out.push_back(char(c));
        }
        break;
    }
  }
  out.push_back('"');
  return out;
}

std::string fmt_float(float v) {
  v = fold_neg_zero(v);
  if (!f32_finite(v)) return "0";
  std::ostringstream os;
  os << std::setprecision(std::numeric_limits<float>::max_digits10) << v;
  return os.str();
}

std::string fmt_bool(bool b) { return b ? "true" : "false"; }

void cat_field(std::ostringstream& os, bool& first, const char* key, const std::string& raw_value) {
  if (!first) os << ",";
  first = false;
  os << "\"" << key << "\":" << raw_value;
}

void cat_float(std::ostringstream& os, bool& first, const char* key, float v) {
  cat_field(os, first, key, fmt_float(v));
}

void cat_float_array(std::ostringstream& os, bool& first, const char* key, const float* v, int n) {
  std::ostringstream arr;
  arr << "[";
  for (int i = 0; i < n; ++i) {
    if (i) arr << ",";
    arr << fmt_float(v[i]);
  }
  arr << "]";
  cat_field(os, first, key, arr.str());
}

void cat_int(std::ostringstream& os, bool& first, const char* key, int32_t v) {
  cat_field(os, first, key, std::to_string(v));
}

void cat_bool(std::ostringstream& os, bool& first, const char* key, bool v) {
  cat_field(os, first, key, fmt_bool(v));
}

void cat_string(std::ostringstream& os, bool& first, const char* key, const std::string& v) {
  cat_field(os, first, key, json_quote(v));
}

void compute_channelmixer_matrix(const ChannelMixerRGBParams& p, float out_m[9]) {
  static constexpr float kRec2020ToXYZ[9] = {
      0.6369580f, 0.1446169f, 0.1688810f,
      0.2627002f, 0.6779981f, 0.0593017f,
      0.0000000f, 0.0280727f, 1.0609851f};
  static constexpr float kXYZToRec2020[9] = {
      1.7166512f, -0.3556708f, -0.2533663f,
      -0.6666844f, 1.6164812f, 0.0157685f,
      0.0176399f, -0.0427706f, 0.9421031f};
  static constexpr float kCAT16[9] = {
      0.401288f, 0.650173f, -0.051461f,
      -0.250268f, 1.204414f, 0.045854f,
      -0.002079f, 0.048952f, 0.953127f};
  static constexpr float kCAT16Inv[9] = {
      1.8620679f, -1.0112546f, 0.1491868f,
      0.3875265f, 0.6214474f, -0.0089740f,
      -0.0158415f, -0.0341229f, 1.0499644f};
  auto mul = [](const float A[9], const float B[9], float C[9]) {
    for (int r = 0; r < 3; ++r)
      for (int c = 0; c < 3; ++c)
        C[r * 3 + c] = A[r * 3 + 0] * B[0 * 3 + c] + A[r * 3 + 1] * B[1 * 3 + c] + A[r * 3 + 2] * B[2 * 3 + c];
  };
  auto vec = [](const float M[9], const float v[3], float o[3]) {
    o[0] = M[0] * v[0] + M[1] * v[1] + M[2] * v[2];
    o[1] = M[3] * v[0] + M[4] * v[1] + M[5] * v[2];
    o[2] = M[6] * v[0] + M[7] * v[1] + M[8] * v[2];
  };
  float user_m[9];
  std::memcpy(user_m, p.matrix, sizeof(user_m));
  if (p.adaptation != 4 && p.y > 0.05f && p.x > 0.05f) {
    float src_xyz[3] = {p.x / p.y, 1.0f, (1.0f - p.x - p.y) / p.y};
    float d65_xyz[3] = {0.95047f, 1.00000f, 1.08883f};
    float src_lms[3], dst_lms[3];
    vec(kCAT16, src_xyz, src_lms);
    vec(kCAT16, d65_xyz, dst_lms);
    float diag[9] = {
        dst_lms[0] / std::max(src_lms[0], 1e-5f), 0, 0,
        0, dst_lms[1] / std::max(src_lms[1], 1e-5f), 0,
        0, 0, dst_lms[2] / std::max(src_lms[2], 1e-5f)};
    float t1[9], cat_xyz[9], t2[9], cat_rec2020[9];
    mul(diag, kCAT16, t1);
    mul(kCAT16Inv, t1, cat_xyz);
    mul(cat_xyz, kRec2020ToXYZ, t2);
    mul(kXYZToRec2020, t2, cat_rec2020);
    mul(user_m, cat_rec2020, out_m);
  } else {
    std::memcpy(out_m, user_m, sizeof(user_m));
  }
}

bool is_blank(const std::string& s) {
  for (unsigned char c : s) {
    if (!std::isspace(c)) return false;
  }
  return true;
}

bool supported_mask_space(const std::string& s) { return s.empty() || s == "upright" || s == "sensor"; }

std::string mask_canonical_json(const ModuleMask& m) {
  std::ostringstream os;
  os << "{";
  bool f = true;
  cat_bool(os, f, "enabled", m.enabled);
  cat_string(os, f, "space", m.space.empty() ? "upright" : m.space);
  cat_float(os, f, "opacity", m.opacity);
  cat_bool(os, f, "invert", m.invert);
  cat_bool(os, f, "has_blend", m.has_blend);
  {
    std::ostringstream bi;
    bi << "{";
    bool bf = true;
    cat_int(bi, bf, "mask_mode", int32_t(m.blend.mask_mode));
    cat_int(bi, bf, "blend_cst", m.blend.blend_cst);
    cat_int(bi, bf, "blend_mode", int32_t(m.blend.blend_mode));
    cat_float(bi, bf, "blend_parameter", m.blend.blend_parameter);
    cat_float(bi, bf, "opacity", m.blend.opacity);
    cat_int(bi, bf, "mask_combine", int32_t(m.blend.mask_combine));
    cat_int(bi, bf, "mask_id", m.blend.mask_id);
    cat_int(bi, bf, "blendif", int32_t(m.blend.blendif));
    cat_float(bi, bf, "feathering_radius", m.blend.feathering_radius);
    cat_int(bi, bf, "feathering_guide", int32_t(m.blend.feathering_guide));
    cat_float(bi, bf, "blur_radius", m.blend.blur_radius);
    cat_float(bi, bf, "contrast", m.blend.contrast);
    cat_float(bi, bf, "brightness", m.blend.brightness);
    cat_float(bi, bf, "details", m.blend.details);
    cat_int(bi, bf, "feather_version", int32_t(m.blend.feather_version));
    cat_int(bi, bf, "mask_lock", int32_t(m.blend.mask_lock));
    cat_int(bi, bf, "blend_mask_id", m.blend.blend_mask_id);
    cat_float_array(bi, bf, "blendif_parameters", m.blend.blendif_parameters.data(), 64);
    cat_float_array(bi, bf, "blendif_boost_factors", m.blend.blendif_boost_factors.data(), 16);
    cat_string(bi, bf, "raster_mask_source", m.blend.raster_mask_source);
    cat_int(bi, bf, "raster_mask_instance", m.blend.raster_mask_instance);
    cat_int(bi, bf, "raster_mask_id", m.blend.raster_mask_id);
    cat_bool(bi, bf, "raster_mask_invert", m.blend.raster_mask_invert);
    bi << "}";
    cat_field(os, f, "blend", bi.str());
  }
  {
    std::ostringstream sh;
    sh << "[";
    for (size_t i = 0; i < m.shapes.size(); ++i) {
      if (i) sh << ",";
      const MaskShape& s = m.shapes[i];
      std::ostringstream one;
      one << "{";
      bool sf = true;
      cat_int(one, sf, "kind", int32_t(s.kind));
      cat_int(one, sf, "form_id", s.form_id);
      cat_float(one, sf, "cx", s.cx);
      cat_float(one, sf, "cy", s.cy);
      cat_float(one, sf, "rx", s.rx);
      cat_float(one, sf, "ry", s.ry);
      cat_float(one, sf, "rotation", s.rotation);
      cat_float(one, sf, "feather", s.feather);
      cat_float(one, sf, "opacity", s.opacity);
      cat_int(one, sf, "state", int32_t(s.state));
      cat_bool(one, sf, "invert", s.invert);
      cat_float_array(one, sf, "points", s.points.data(), int(s.points.size()));
      one << "}";
      sh << one.str();
    }
    sh << "]";
    cat_field(os, f, "shapes", sh.str());
  }
  {
    std::ostringstream pm;
    pm << "{";
    bool pf = true;
    cat_bool(pm, pf, "enabled", m.parametric.enabled);
    cat_float(pm, pf, "l_min", m.parametric.l_min);
    cat_float(pm, pf, "l_low", m.parametric.l_low);
    cat_float(pm, pf, "l_high", m.parametric.l_high);
    cat_float(pm, pf, "l_max", m.parametric.l_max);
    cat_float(pm, pf, "feather", m.parametric.feather);
    cat_bool(pm, pf, "invert", m.parametric.invert);
    pm << "}";
    cat_field(os, f, "parametric", pm.str());
  }
  {
    std::ostringstream ai;
    ai << "{";
    bool af = true;
    cat_bool(ai, af, "enabled", m.ai.enabled);
    cat_string(ai, af, "mode", m.ai.mode);
    cat_string(ai, af, "prompt", m.ai.prompt);
    cat_bool(ai, af, "has_box", m.ai.has_box);
    cat_float_array(ai, af, "box", m.ai.box, 4);
    cat_float(ai, af, "refine_radius", m.ai.refine_radius);
    cat_float(ai, af, "feather", m.ai.feather);
    cat_bool(ai, af, "invert", m.ai.invert);
    cat_string(ai, af, "export_png_path", m.ai.export_png_path);
    cat_string(ai, af, "export_overlay_path", m.ai.export_overlay_path);
    cat_bool(ai, af, "export_match_output_size", m.ai.export_match_output_size);
    ai << ",\"points\":[";
    for (size_t i = 0; i < m.ai.points.size(); ++i) {
      if (i) ai << ",";
      ai << "{\"x\":" << fmt_float(m.ai.points[i].x) << ",\"y\":" << fmt_float(m.ai.points[i].y)
         << ",\"label\":" << m.ai.points[i].label << "}";
    }
    ai << "]}";
    cat_field(os, f, "ai", ai.str());
  }
  os << "}";
  return os.str();
}

}  // namespace

const std::vector<std::string>& layer_dag_supported_ops() {
  static const std::vector<std::string> kOps = {
      "exposure", "colorbalancergb", "toneequal", "curves", "colorslice",
      "skinuniformity", "channelmixerrgb", "colorequal", "lut3d"};
  return kOps;
}

LayerOpKind layer_dag_op_kind(const std::string& op) {
  if (op == "exposure") return LayerOpKind::Exposure;
  if (op == "colorbalancergb") return LayerOpKind::ColorBalanceRGB;
  if (op == "toneequal") return LayerOpKind::ToneEqual;
  if (op == "curves") return LayerOpKind::Curves;
  if (op == "colorslice") return LayerOpKind::ColorSlice;
  if (op == "skinuniformity") return LayerOpKind::SkinUniformity;
  if (op == "channelmixerrgb") return LayerOpKind::ChannelMixer;
  if (op == "colorequal") return LayerOpKind::ColorEqual;
  if (op == "lut3d") return LayerOpKind::Lut3D;
  return LayerOpKind::Unknown;
}

bool layer_dag_op_supported(const std::string& op) {
  return layer_dag_op_kind(op) != LayerOpKind::Unknown;
}

const char* layer_dag_op_name(LayerOpKind kind) {
  switch (kind) {
    case LayerOpKind::Exposure: return "exposure";
    case LayerOpKind::ColorBalanceRGB: return "colorbalancergb";
    case LayerOpKind::ToneEqual: return "toneequal";
    case LayerOpKind::Curves: return "curves";
    case LayerOpKind::ColorSlice: return "colorslice";
    case LayerOpKind::SkinUniformity: return "skinuniformity";
    case LayerOpKind::ChannelMixer: return "channelmixerrgb";
    case LayerOpKind::ColorEqual: return "colorequal";
    case LayerOpKind::Lut3D: return "lut3d";
    case LayerOpKind::Unknown: break;
  }
  return "unknown";
}

LayerInstance layer_instance_from_exposure(const ExposureParams& p) {
  LayerInstance li;
  li.exposure = p;
  li.op = "exposure";
  li.kind = LayerOpKind::Exposure;
  li.enabled = p.enabled;
  li.priority = p.multi_priority;
  li.multi_name = p.multi_name;
  li.mask = p.mask;
  return li;
}
LayerInstance layer_instance_from_colorbalancergb(const ColorBalanceRGBParams& p) {
  LayerInstance li;
  li.colorbalancergb = p;
  li.op = "colorbalancergb";
  li.kind = LayerOpKind::ColorBalanceRGB;
  li.enabled = p.enabled;
  li.priority = p.multi_priority;
  li.multi_name = p.multi_name;
  li.mask = p.mask;
  return li;
}
LayerInstance layer_instance_from_toneequal(const ToneEqualParams& p) {
  LayerInstance li;
  li.toneequal = p;
  li.op = "toneequal";
  li.kind = LayerOpKind::ToneEqual;
  li.enabled = p.enabled;
  li.priority = p.multi_priority;
  li.multi_name = p.multi_name;
  li.mask = p.mask;
  return li;
}
LayerInstance layer_instance_from_curves(const CurvesParams& p) {
  LayerInstance li;
  li.curves = p;
  li.op = "curves";
  li.kind = LayerOpKind::Curves;
  li.enabled = p.enabled;
  li.priority = 0;
  li.mask = p.mask;
  return li;
}
LayerInstance layer_instance_from_colorslice(const ColorSliceParams& p) {
  LayerInstance li;
  li.colorslice = p;
  li.op = "colorslice";
  li.kind = LayerOpKind::ColorSlice;
  li.enabled = p.enabled;
  li.mask = p.mask;
  return li;
}
LayerInstance layer_instance_from_skinuniformity(const SkinUniformityParams& p) {
  LayerInstance li;
  li.skinuniformity = p;
  li.op = "skinuniformity";
  li.kind = LayerOpKind::SkinUniformity;
  li.enabled = p.enabled;
  li.mask = p.mask;
  return li;
}
LayerInstance layer_instance_from_channelmixer(const ChannelMixerRGBParams& p) {
  LayerInstance li;
  li.channelmixer = p;
  li.op = "channelmixerrgb";
  li.kind = LayerOpKind::ChannelMixer;
  li.enabled = p.enabled;
  li.priority = p.multi_priority;
  li.multi_name = p.multi_name;
  li.mask = p.mask;
  return li;
}
LayerInstance layer_instance_from_colorequal(const ColorEqualParams& p) {
  LayerInstance li;
  li.colorequal = p;
  li.op = "colorequal";
  li.kind = LayerOpKind::ColorEqual;
  li.enabled = p.enabled;
  li.priority = p.multi_priority;
  li.multi_name = p.multi_name;
  li.mask = p.mask;
  return li;
}
LayerInstance layer_instance_from_lut3d(const Lut3DParams& p) {
  LayerInstance li;
  li.lut3d = p;
  li.op = "lut3d";
  li.kind = LayerOpKind::Lut3D;
  li.enabled = p.enabled;
  li.mask = p.mask;
  return li;
}

const ModuleMask& layer_module_mask(const LayerInstance& layer) { return layer.mask; }
ModuleMask& layer_module_mask(LayerInstance& layer) { return layer.mask; }

bool layer_dag_mask_active(const ModuleMask& m) {
  return m.ai.enabled ||
         (m.enabled && ((m.has_blend && (m.blend.mask_mode & 0x0Eu)) || !m.shapes.empty() || m.parametric.enabled));
}

bool layer_dag_mask_needs_pixels(const ModuleMask& m) {
  return m.ai.enabled ||
         (m.has_blend && (m.blend.mask_mode & 4u) && (m.blend.blendif & 0x7FFFu)) ||
         m.parametric.enabled || (m.blend.feathering_radius > 0.0f);
}

std::vector<LayerParamScalar> layer_canonical_params(const LayerInstance& layer) {
  std::vector<LayerParamScalar> out;
  auto put_f = [&](const char* key, float v) {
    LayerParamScalar s;
    s.key = key;
    s.kind = LayerParamScalar::Kind::Float;
    s.floats = {fold_neg_zero(v)};
    out.push_back(std::move(s));
  };
  auto put_fa = [&](const char* key, const float* v, int n) {
    LayerParamScalar s;
    s.key = key;
    s.kind = LayerParamScalar::Kind::Float;
    s.floats.reserve(size_t(n));
    for (int i = 0; i < n; ++i) s.floats.push_back(fold_neg_zero(v[i]));
    out.push_back(std::move(s));
  };
  auto put_i = [&](const char* key, int32_t v) {
    LayerParamScalar s;
    s.key = key;
    s.kind = LayerParamScalar::Kind::Int;
    s.ints = {v};
    out.push_back(std::move(s));
  };
  auto put_b = [&](const char* key, bool v) {
    LayerParamScalar s;
    s.key = key;
    s.kind = LayerParamScalar::Kind::Bool;
    s.boolean = v;
    out.push_back(std::move(s));
  };
  auto put_s = [&](const char* key, const std::string& v) {
    LayerParamScalar s;
    s.key = key;
    s.kind = LayerParamScalar::Kind::String;
    s.str = v;
    out.push_back(std::move(s));
  };

  switch (layer.kind) {
    case LayerOpKind::Exposure: {
      const ExposureParams& p = layer.exposure;
      put_f("black", p.black);
      put_f("exposure", p.ev);
      put_i("mode", p.mode);
      put_f("deflicker_percentile", p.deflicker_percentile);
      put_f("deflicker_target_level", p.deflicker_target_level);
      put_b("compensate_exposure_bias", p.compensate_exposure_bias);
      put_b("compensate_hilite_pres", p.compensate_hilite_pres);
      break;
    }
    case LayerOpKind::ColorBalanceRGB: {
      const ColorBalanceRGBParams& p = layer.colorbalancergb;
      put_f("shadows_Y", p.shadows_Y); put_f("shadows_C", p.shadows_C); put_f("shadows_H", p.shadows_H);
      put_f("midtones_Y", p.midtones_Y); put_f("midtones_C", p.midtones_C); put_f("midtones_H", p.midtones_H);
      put_f("highlights_Y", p.highlights_Y); put_f("highlights_C", p.highlights_C); put_f("highlights_H", p.highlights_H);
      put_f("global_Y", p.global_Y); put_f("global_C", p.global_C); put_f("global_H", p.global_H);
      put_f("shadows_weight", p.shadows_weight);
      put_f("white_fulcrum", p.white_fulcrum);
      put_f("highlights_weight", p.highlights_weight);
      put_f("chroma_shadows", p.chroma_shadows);
      put_f("chroma_highlights", p.chroma_highlights);
      put_f("chroma_global", p.chroma_global);
      put_f("chroma_midtones", p.chroma_midtones);
      put_f("saturation_global", p.saturation_global);
      put_f("saturation_highlights", p.saturation_highlights);
      put_f("saturation_midtones", p.saturation_midtones);
      put_f("saturation_shadows", p.saturation_shadows);
      put_f("hue_angle", p.hue_angle);
      put_f("brilliance_global", p.brilliance_global);
      put_f("brilliance_highlights", p.brilliance_highlights);
      put_f("brilliance_midtones", p.brilliance_midtones);
      put_f("brilliance_shadows", p.brilliance_shadows);
      put_f("mask_grey_fulcrum", p.mask_grey_fulcrum);
      put_f("vibrance", p.vibrance);
      put_f("grey_fulcrum", p.grey_fulcrum);
      put_f("contrast", p.contrast);
      put_i("saturation_formula", p.saturation_formula);
      break;
    }
    case LayerOpKind::ToneEqual: {
      const ToneEqualParams& p = layer.toneequal;
      put_fa("ev", p.ev, 9);
      put_f("smoothing", p.smoothing);
      put_f("feathering", p.feathering);
      put_f("exposure_boost", p.exposure_boost);
      put_f("contrast_boost", p.contrast_boost);
      break;
    }
    case LayerOpKind::Curves: {
      const CurvesParams& p = layer.curves;
      put_fa("luma", p.luma, 9);
      put_fa("red", p.red, 9);
      put_fa("green", p.green, 9);
      put_fa("blue", p.blue, 9);
      put_fa("hue_vs_hue", p.hue_vs_hue, 8);
      put_fa("hue_vs_sat", p.hue_vs_sat, 8);
      put_fa("hue_vs_luma", p.hue_vs_luma, 8);
      break;
    }
    case LayerOpKind::ColorSlice: {
      const ColorSliceParams& p = layer.colorslice;
      put_f("hue_center", p.hue_center);
      put_f("hue_range", p.hue_range);
      put_f("chroma_min", p.chroma_min);
      put_f("luma_min", p.luma_min);
      put_f("luma_max", p.luma_max);
      put_f("falloff", p.falloff);
      put_f("hue_shift", p.hue_shift);
      put_f("sat_shift", p.sat_shift);
      put_f("luma_shift", p.luma_shift);
      put_f("density", p.density);
      break;
    }
    case LayerOpKind::SkinUniformity: {
      const SkinUniformityParams& p = layer.skinuniformity;
      put_f("anchor_hue", p.anchor_hue);
      put_f("anchor_chroma", p.anchor_chroma);
      put_f("anchor_luma", p.anchor_luma);
      put_f("hue_range", p.hue_range);
      put_f("hue_uniformity", p.hue_uniformity);
      put_f("chroma_uniformity", p.chroma_uniformity);
      put_f("luma_uniformity", p.luma_uniformity);
      put_f("smoothness", p.smoothness);
      break;
    }
    case LayerOpKind::ChannelMixer: {
      const ChannelMixerRGBParams& p = layer.channelmixer;
      put_fa("matrix", p.matrix, 9);
      put_fa("red", p.red, 4);
      put_fa("green", p.green, 4);
      put_fa("blue", p.blue, 4);
      put_fa("saturation_ch", p.saturation_ch, 4);
      put_fa("lightness_ch", p.lightness_ch, 4);
      put_fa("grey_ch", p.grey_ch, 4);
      put_i("illuminant", p.illuminant);
      put_i("adaptation", p.adaptation);
      put_f("x", p.x);
      put_f("y", p.y);
      put_f("temperature", p.temperature);
      put_f("saturation", p.saturation);
      put_f("gamut", p.gamut);
      put_b("clip", p.clip);
      put_i("version", p.version);
      break;
    }
    case LayerOpKind::ColorEqual: {
      const ColorEqualParams& p = layer.colorequal;
      put_f("threshold", p.threshold);
      put_f("smoothing_hue", p.smoothing_hue);
      put_f("contrast", p.contrast);
      put_f("white_level", p.white_level);
      put_f("chroma_size", p.chroma_size);
      put_f("param_size", p.param_size);
      put_b("use_filter", p.use_filter);
      put_fa("sat", p.sat, 8);
      put_fa("hue", p.hue, 8);
      put_fa("bright", p.bright, 8);
      put_f("hue_shift", p.hue_shift);
      break;
    }
    case LayerOpKind::Lut3D: {
      const Lut3DParams& p = layer.lut3d;
      put_s("filepath", p.filepath);
      put_i("colorspace", p.colorspace);
      put_i("interpolation", p.interpolation);
      break;
    }
    case LayerOpKind::Unknown: break;
  }
  std::stable_sort(out.begin(), out.end(),
                   [](const LayerParamScalar& a, const LayerParamScalar& b) { return a.key < b.key; });
  return out;
}

namespace {

std::string canonical_scalar_json(const LayerParamScalar& s) {
  std::ostringstream os;
  switch (s.kind) {
    case LayerParamScalar::Kind::Float:
      if (s.floats.size() == 1) {
        os << fmt_float(s.floats[0]);
      } else {
        os << "[";
        for (size_t i = 0; i < s.floats.size(); ++i) {
          if (i) os << ",";
          os << fmt_float(s.floats[i]);
        }
        os << "]";
      }
      break;
    case LayerParamScalar::Kind::Int:
      if (s.ints.size() == 1) {
        os << s.ints[0];
      } else {
        os << "[";
        for (size_t i = 0; i < s.ints.size(); ++i) {
          if (i) os << ",";
          os << s.ints[i];
        }
        os << "]";
      }
      break;
    case LayerParamScalar::Kind::Bool: os << (s.boolean ? "true" : "false"); break;
    case LayerParamScalar::Kind::String: os << json_quote(s.str); break;
  }
  return os.str();
}

}  // namespace

std::string layer_instance_canonical_json(const LayerInstance& layer) {
  std::ostringstream os;
  os << "{";
  bool f = true;
  cat_string(os, f, "op", layer.op);
  cat_bool(os, f, "enabled", layer.enabled);
  cat_int(os, f, "instance", layer.priority);
  cat_string(os, f, "multi_name", layer.multi_name);
  {
    std::ostringstream ps;
    ps << "{";
    bool pf = true;
    for (const auto& s : layer_canonical_params(layer)) {
      if (!pf) ps << ",";
      pf = false;
      ps << "\"" << s.key << "\":" << canonical_scalar_json(s);
    }
    ps << "}";
    cat_field(os, f, "params", ps.str());
  }
  cat_field(os, f, "mask", mask_canonical_json(layer.mask));
  os << "}";
  return os.str();
}

std::string layer_dag_canonical_json(const std::vector<LayerInstance>& layers) {
  std::ostringstream os;
  os << "{\"layers\":[";
  for (size_t i = 0; i < layers.size(); ++i) {
    if (i) os << ",";
    os << layer_instance_canonical_json(layers[i]);
  }
  os << "]}";
  return os.str();
}

std::string layer_dag_content_hash(const std::vector<LayerInstance>& layers) {
  const std::string text = layer_dag_canonical_json(layers);
  uint64_t h = 14695981039346656037ULL;
  for (unsigned char c : text) {
    h ^= uint64_t(c);
    h *= 1099511628211ULL;
  }
  char buf[17];
  std::snprintf(buf, sizeof(buf), "%016llx", static_cast<unsigned long long>(h));
  return std::string(buf);
}

namespace {

void add_layer_diag(std::vector<DiagnosticIssue>& diags, const std::string& code, const std::string& op,
                    int32_t inst, const std::string& ptr, const std::string& message) {
  DiagnosticIssue d;
  d.severity = "error";
  d.code = code;
  d.operation = op;
  d.instance = inst;
  d.json_pointer = ptr;
  d.message = message;
  diags.push_back(std::move(d));
}

bool validate_mask_typed(const ModuleMask& m, const std::string& op, int32_t inst,
                         const std::string& where, std::vector<DiagnosticIssue>& diags) {
  auto finite = [](float v) { return f32_finite(v); };
  if (!supported_mask_space(m.space)) {
    add_layer_diag(diags, "LAYER_DAG_INVALID_MASK", op, inst, where + "/mask/space",
                   "Invalid mask.space '" + m.space + "' (expected 'upright' or 'sensor')");
    return false;
  }
  if (!finite(m.opacity) || !finite(m.blend.opacity) || !finite(m.blend.blend_parameter) ||
      !finite(m.blend.feathering_radius) || !finite(m.blend.blur_radius)) {
    add_layer_diag(diags, "LAYER_DAG_INVALID_MASK", op, inst, where + "/mask",
                   "Mask contains a non-finite float (NaN/Inf is rejected, never coerced)");
    return false;
  }
  for (float v : m.blend.blendif_parameters) {
    if (!finite(v)) {
      add_layer_diag(diags, "LAYER_DAG_INVALID_MASK", op, inst, where + "/mask/blendif",
                     "blendif parameter contains a non-finite float");
      return false;
    }
  }
  for (float v : m.blend.blendif_boost_factors) {
    if (!finite(v)) {
      add_layer_diag(diags, "LAYER_DAG_INVALID_MASK", op, inst, where + "/mask/blendif",
                     "blendif boost contains a non-finite float");
      return false;
    }
  }
  for (const auto& s : m.shapes) {
    for (float v : {s.cx, s.cy, s.rx, s.ry, s.rotation, s.feather, s.opacity}) {
      if (!finite(v)) {
        add_layer_diag(diags, "LAYER_DAG_INVALID_MASK", op, inst, where + "/mask/shapes",
                       "Mask shape contains a non-finite float");
        return false;
      }
    }
    for (float v : s.points) {
      if (!finite(v)) {
        add_layer_diag(diags, "LAYER_DAG_INVALID_MASK", op, inst, where + "/mask/shapes/points",
                       "Mask path/brush vertex contains a non-finite float");
        return false;
      }
    }
  }
  if (!finite(m.parametric.l_min) || !finite(m.parametric.l_low) ||
      !finite(m.parametric.l_high) || !finite(m.parametric.l_max) ||
      !finite(m.parametric.feather)) {
    add_layer_diag(diags, "LAYER_DAG_INVALID_MASK", op, inst, where + "/mask/parametric",
                   "Parametric mask contains a non-finite float");
    return false;
  }
  for (const auto& pt : m.ai.points) {
    if (!finite(pt.x) || !finite(pt.y)) {
      add_layer_diag(diags, "LAYER_DAG_INVALID_MASK", op, inst, where + "/mask/ai/points",
                     "AI mask point contains a non-finite float");
      return false;
    }
  }
  for (float v : m.ai.box) {
    if (!finite(v)) {
      add_layer_diag(diags, "LAYER_DAG_INVALID_MASK", op, inst, where + "/mask/ai/box",
                     "AI mask box contains a non-finite float");
      return false;
    }
  }
  if (!finite(m.ai.feather) || !finite(m.ai.refine_radius)) {
    add_layer_diag(diags, "LAYER_DAG_INVALID_MASK", op, inst, where + "/mask/ai",
                   "AI mask contains a non-finite float");
    return false;
  }
  if (m.ai.enabled) {
    if (!is_supported_ai_mode(m.ai.mode)) {
      add_layer_diag(diags, "LAYER_DAG_INVALID_MASK", op, inst, where + "/mask/ai/mode",
                     "Unsupported ai.mode '" + m.ai.mode + "'");
      return false;
    }
    if (m.ai.mode == "text" && is_blank(m.ai.prompt)) {
      add_layer_diag(diags, "MISSING_AI_PROMPT", op, inst, where + "/mask/ai/prompt",
                     "ai.mode 'text' requires a non-empty prompt");
      return false;
    }
    if (m.ai.mode == "exemplar") {
      const bool box_ok = m.ai.has_box && m.ai.box[0] >= 0.0f && m.ai.box[1] >= 0.0f &&
                          m.ai.box[2] <= 1.0f && m.ai.box[3] <= 1.0f &&
                          m.ai.box[2] > m.ai.box[0] && m.ai.box[3] > m.ai.box[1];
      if (!box_ok) {
        add_layer_diag(diags, "MISSING_EXEMPLAR_BOX", op, inst, where + "/mask/ai/box",
                       "ai.mode 'exemplar' requires a normalized box [x0,y0,x1,y1] with x1 > x0 and y1 > y0");
        return false;
      }
    }
  }
  return true;
}

}  // namespace

bool layer_dag_validate(const std::vector<LayerInstance>& layers,
                        std::vector<DiagnosticIssue>& diags) {
  const size_t before = diags.size();
  std::set<std::string> seen_nodes;
  for (size_t i = 0; i < layers.size(); ++i) {
    const LayerInstance& l = layers[i];
    const std::string where = "layers[" + std::to_string(i) + "]";
    const LayerOpKind kind = layer_dag_op_kind(l.op);
    if (kind == LayerOpKind::Unknown) {
      add_layer_diag(diags, "LAYER_DAG_UNKNOWN_OP", l.op, l.priority, "/layers/" + std::to_string(i),
                     "Unknown or non-layer operation '" + l.op + "' in the layer DAG");
      continue;
    }
    const std::string id = l.op + "#" + std::to_string(l.priority);
    if (!seen_nodes.insert(id).second) {
      add_layer_diag(diags, "LAYER_DAG_DUPLICATE_PRIORITY", l.op, l.priority, "/layers/" + std::to_string(i),
                     "Duplicate layer '" + id + "' (op/priority pairs must be unique)");
      continue;
    }
    bool nonfinite = false;
    for (const auto& s : layer_canonical_params(l)) {
      for (float v : s.floats) {
        if (!f32_finite(v)) {
          add_layer_diag(diags, "LAYER_DAG_NONFINITE_FLOAT", l.op, l.priority,
                         "/layers/" + std::to_string(i) + "/params/" + s.key,
                         "Non-finite float32 in " + where + "." + s.key + " (NaN/Inf is rejected, never coerced)");
          nonfinite = true;
          break;
        }
      }
      if (nonfinite) break;
    }
    if (nonfinite) continue;
    if (!validate_mask_typed(l.mask, l.op, l.priority, where, diags)) continue;
  }
  return diags.size() == before;
}

bool layer_dag_validate_err(const std::vector<LayerInstance>& layers, std::string& err) {
  std::vector<DiagnosticIssue> diags;
  err.clear();
  layer_dag_validate(layers, diags);
  for (const auto& d : diags) {
    if (d.severity != "error") continue;
    err = "[" + d.code + "] " + d.message;
    return false;
  }
  return true;
}

bool layer_dag_pack_gpu(const std::vector<LayerInstance>& layers,
                        const LayerDagPackContext& ctx,
                        LayerDagPacked& out,
                        std::string& err) {
  err.clear();
  out = LayerDagPacked{};
  for (size_t layer_index = 0; layer_index < layers.size(); ++layer_index) {
    const LayerInstance& layer = layers[layer_index];
    if (!layer.enabled) continue;
    const LayerOpKind kind = layer_dag_op_kind(layer.op);
    if (kind == LayerOpKind::Unknown) {
      err = "unsupported layer op '" + layer.op + "'";
      return false;
    }
    LayerGpuLayer g{};
    MaskEvalUniforms mu{};
    g.op = uint32_t(kind);

    const ModuleMask& m = layer.mask;
    if (layer_dag_mask_active(m)) {
      g.flags |= LAYER_FLAG_MASKED;
      const bool inline_ok = !m.ai.enabled && (m.blend.mask_mode & 8u) == 0u &&
                             !(m.blend.feathering_radius > 0.0f) && !(m.blend.blur_radius > 0.0f);
      if (inline_ok) {
        mu.width = ctx.width;
        mu.height = ctx.height;
        mu.mask_mode = (m.has_blend ? m.blend.mask_mode : (m.shapes.empty() ? 0u : 3u));
        if (m.parametric.enabled) mu.mask_mode |= 5u;
        mu.mask_combine = m.has_blend ? m.blend.mask_combine : (m.invert ? 1u : 0u);
        mu.shape_count = uint32_t(m.shapes.size());
        mu.blendif = m.blend.blendif;
        mu.opacity = m.has_blend ? std::clamp(m.blend.opacity / 100.0f, 0.0f, 1.0f) : m.opacity;
        mu.flip_mode = ctx.flip_mode;
        mu.crop_cx = ctx.crop_cx;
        mu.crop_cy = ctx.crop_cy;
        mu.crop_cw = ctx.crop_cw;
        mu.crop_ch = ctx.crop_ch;
        std::memcpy(mu.blendif_params, m.blend.blendif_parameters.data(), sizeof(mu.blendif_params));
        std::memcpy(mu.blendif_boost, m.blend.blendif_boost_factors.data(), sizeof(mu.blendif_boost));
        mu.feather_radius = m.blend.feathering_radius;
        mu.blur_radius = m.blend.blur_radius;
        g.shape_offset = uint32_t(out.shapes.size());
        const float aspect = (ctx.flip_mode == 5u || ctx.flip_mode == 6u)
                                 ? (float(ctx.height) / std::max(float(ctx.width), 1.0f))
                                 : (float(ctx.width) / std::max(float(ctx.height), 1.0f));
        const bool ell_kind = !m.shapes.empty() &&
                              (uint32_t(m.shapes[0].kind) == 0u || uint32_t(m.shapes[0].kind) == 1u);
        const bool fast_ellipse = m.shapes.size() == 1u && ell_kind && !m.parametric.enabled &&
                                  (mu.mask_mode & 4u) == 0u && m.blend.blendif == 0u;
        if (fast_ellipse) {
          const MaskShape& s = m.shapes[0];
          const float feather = std::max(s.feather, 0.002f);
          const float rx = std::max(s.rx * aspect, 0.002f);
          const float ry = std::max(s.ry, 0.002f);
          const float ca = std::cos(-s.rotation);
          const float sa = std::sin(-s.rotation);
          const float fnorm = std::max(feather / std::max(std::min(s.rx, s.ry), 0.01f), 0.02f);
          const float mop = mu.opacity;
          const float os = s.opacity;
          const bool inv_s = ((s.state & 4u) != 0u) || s.invert;
          const bool inv_m = (mu.mask_combine & 1u) != 0u;
          float aa = 0.0f, ab = 0.0f;
          if (!inv_m) {
            if (!inv_s) { aa = 0.0f; ab = os * mop; }
            else { aa = os * mop; ab = -os * mop; }
          } else {
            if (!inv_s) { aa = mop; ab = -os * mop; }
            else { aa = (1.0f - os) * mop; ab = os * mop; }
          }
          g.flags |= LAYER_FLAG_MASK_ELLIPSE;
          g.mf_cx = s.cx;
          g.mf_cy = s.cy;
          g.mf_a = aspect * ca / rx;
          g.mf_b = sa / rx;
          g.mf_c = aspect * sa / ry;
          g.mf_d = ca / ry;
          g.mf_fn = fnorm;
          g.mf_fn2 = (1.0f + fnorm) * (1.0f + fnorm);
          g.mf_affine_a = aa;
          g.mf_affine_b = ab;
        } else {
          for (const auto& s : m.shapes) {
            MaskShapeF32 gs{};
            gs.kind = uint32_t(s.kind);
            gs.pt_offset = uint32_t(out.vertices.size() / 2);
            gs.pt_count = uint32_t(s.points.size() / 2);
            gs.state = s.state | (s.invert ? MASK_STATE_INVERSE : 0u);
            gs.cx = s.cx; gs.cy = s.cy; gs.rx = s.rx; gs.ry = s.ry;
            gs.rotation = s.rotation; gs.feather = s.feather; gs.opacity = s.opacity; gs._pad = 0.0f;
            out.shapes.push_back(gs);
            out.vertices.insert(out.vertices.end(), s.points.begin(), s.points.end());
            float ax = 0.0f, ay = 0.0f, az = 0.0f, aw = 0.0f, fnorm = 0.0f;
            const uint32_t skind = uint32_t(s.kind);
            if (skind == 0u || skind == 1u) {
              const float feather = std::max(s.feather, 0.002f);
              const float rx = std::max(s.rx * aspect, 0.002f);
              const float ry = std::max(s.ry, 0.002f);
              const float ca = std::cos(-s.rotation);
              const float sa = std::sin(-s.rotation);
              ax = aspect * ca / rx;
              ay = sa / rx;
              az = aspect * sa / ry;
              aw = ca / ry;
              fnorm = std::max(feather / std::max(std::min(s.rx, s.ry), 0.01f), 0.02f);
            }
            out.shape_aux.insert(out.shape_aux.end(), {ax, ay, az, aw, fnorm, 0.0f, 0.0f, 0.0f});
          }
        }
      } else {
        g.flags |= LAYER_FLAG_MASK_BUFFER;
        g.mask_slot = 0xFFFFFFFFu;
      }
    }

    switch (kind) {
      case LayerOpKind::Exposure: {
        const ExposureParams& p = layer.exposure;
        g.exp_black = p.black;
        g.exp_scale = std::exp2(p.ev);
        g.exp_blend = m.has_blend ? float(m.blend.blend_mode) : 24.0f;
        g.exp_opacity = m.has_blend ? std::clamp(m.blend.opacity / 100.0f, 0.0f, 1.0f) : 1.0f;
        break;
      }
      case LayerOpKind::ToneEqual: {
        const ToneEqualParams& p = layer.toneequal;
        std::memcpy(g.te_ev, p.ev, sizeof(g.te_ev));
        g.te_exposure_boost = p.exposure_boost;
        break;
      }
      case LayerOpKind::ChannelMixer: {
        const ChannelMixerRGBParams& p = layer.channelmixer;
        float mtx[9];
        compute_channelmixer_matrix(p, mtx);
        g.cm_r0 = simd_float4{mtx[0], mtx[1], mtx[2], 0.0f};
        g.cm_r1 = simd_float4{mtx[3], mtx[4], mtx[5], 0.0f};
        g.cm_r2 = simd_float4{mtx[6], mtx[7], mtx[8], 0.0f};
        g.chmix_clip = p.clip ? 1.0f : 0.0f;
        g.chmix_opacity = m.has_blend ? std::clamp(m.blend.opacity / 100.0f, 0.0f, 1.0f) : 1.0f;
        break;
      }
      case LayerOpKind::ColorEqual: {
        const ColorEqualParams& p = layer.colorequal;
        g.ce_threshold = p.threshold;
        g.ce_smoothing = p.smoothing_hue;
        g.ce_hue_shift = p.hue_shift * kLayerDegToRad;
        g.ce_opacity = m.has_blend ? std::clamp(m.blend.opacity / 100.0f, 0.0f, 1.0f) : 1.0f;
        for (int i = 0; i < 8; ++i) {
          g.ce_sat[i] = p.sat[i];
          g.ce_hue[i] = p.hue[i] * kLayerDegToRad;
          g.ce_bright[i] = p.bright[i];
        }
        break;
      }
      case LayerOpKind::ColorBalanceRGB: {
        const ColorBalanceRGBParams& p = layer.colorbalancergb;
        g.cb_shadows_Y = p.shadows_Y; g.cb_shadows_C = p.shadows_C; g.cb_shadows_H = p.shadows_H;
        g.cb_shadows_weight = p.shadows_weight;
        g.cb_midtones_Y = p.midtones_Y; g.cb_midtones_C = p.midtones_C; g.cb_midtones_H = p.midtones_H;
        g.cb_mask_grey = p.mask_grey_fulcrum;
        g.cb_highlights_Y = p.highlights_Y; g.cb_highlights_C = p.highlights_C; g.cb_highlights_H = p.highlights_H;
        g.cb_highlights_weight = p.highlights_weight;
        g.cb_global_Y = p.global_Y; g.cb_global_C = p.global_C; g.cb_global_H = p.global_H;
        g.cb_opacity = m.has_blend ? std::clamp(m.blend.opacity / 100.0f, 0.0f, 1.0f) : 1.0f;
        g.cb_chroma_sh = p.chroma_shadows; g.cb_chroma_mi = p.chroma_midtones;
        g.cb_chroma_hi = p.chroma_highlights; g.cb_chroma_gl = p.chroma_global;
        g.cb_sat_sh = p.saturation_shadows; g.cb_sat_mi = p.saturation_midtones;
        g.cb_sat_hi = p.saturation_highlights; g.cb_sat_gl = p.saturation_global;
        g.cb_brill_sh = p.brilliance_shadows; g.cb_brill_mi = p.brilliance_midtones;
        g.cb_brill_hi = p.brilliance_highlights; g.cb_brill_gl = p.brilliance_global;
        g.cb_vibrance = p.vibrance; g.cb_grey_fulcrum = p.grey_fulcrum; g.cb_contrast = p.contrast;
        g.cb_hue_rad = p.hue_angle * kLayerDegToRad;
        g.cb_sat_formula = (p.saturation_formula != 0) ? 1u : 0u;
        break;
      }
      case LayerOpKind::Curves: {
        const CurvesParams& p = layer.curves;
        if (!curves_luma_identity(p)) g.flags |= LAYER_FLAG_CURVES_LUMA;
        if (!curves_rgb_identity(p)) g.flags |= LAYER_FLAG_CURVES_RGB;
        if (!curves_hue_default(p)) g.flags |= LAYER_FLAG_CURVES_HUE;
        g.pc_curve_slope_luma = monotone_cubic_end_slope(p.luma);
        g.pc_curve_slope_red = monotone_cubic_end_slope(p.red);
        g.pc_curve_slope_green = monotone_cubic_end_slope(p.green);
        g.pc_curve_slope_blue = monotone_cubic_end_slope(p.blue);
        if ((g.flags & (LAYER_FLAG_CURVES_LUMA | LAYER_FLAG_CURVES_RGB | LAYER_FLAG_CURVES_HUE)) != 0u) {
          SplineLutTable table;
          bake_pro_color_lut(p, table);
          g.curve_lut_offset = uint32_t(out.curve_luts.size());
          out.curve_luts.insert(out.curve_luts.end(), table.data, table.data + kSplineLutChannels * kSplineLutSize);
        }
        break;
      }
      case LayerOpKind::ColorSlice: {
        const ColorSliceParams& p = layer.colorslice;
        g.pc_cs_hue_center_rad = p.hue_center * kLayerDegToRad;
        g.pc_cs_hue_range_rad = std::clamp(p.hue_range, 5.0f, 180.0f) * kLayerDegToRad;
        g.pc_cs_chroma_min = std::clamp(p.chroma_min, 0.0f, 4.0f);
        g.pc_cs_luma_min = std::clamp(p.luma_min, 0.0f, 1.0f);
        g.pc_cs_luma_max = std::max(std::clamp(p.luma_max, 0.0f, 1.0f), g.pc_cs_luma_min + 0.02f);
        g.pc_cs_falloff = std::clamp(p.falloff, 0.05f, 1.0f);
        g.pc_cs_hue_shift_rad = p.hue_shift * kLayerDegToRad;
        g.pc_cs_sat_shift = p.sat_shift;
        g.pc_cs_luma_shift = p.luma_shift;
        g.pc_cs_density = p.density;
        break;
      }
      case LayerOpKind::SkinUniformity: {
        const SkinUniformityParams& p = layer.skinuniformity;
        g.pc_sk_anchor_hue_rad = p.anchor_hue * kLayerDegToRad;
        g.pc_sk_anchor_chroma = std::max(p.anchor_chroma, 0.0f);
        g.pc_sk_anchor_luma = std::max(p.anchor_luma, 0.0f);
        g.pc_sk_hue_range_rad = std::clamp(p.hue_range, 5.0f, 90.0f) * kLayerDegToRad;
        g.pc_sk_hue_unif = std::clamp(p.hue_uniformity, 0.0f, 1.0f);
        g.pc_sk_chroma_unif = std::clamp(p.chroma_uniformity, 0.0f, 1.0f);
        g.pc_sk_luma_unif = std::clamp(p.luma_uniformity, 0.0f, 1.0f);
        g.pc_sk_smoothness = std::clamp(p.smoothness, 0.05f, 1.0f);
        break;
      }
      case LayerOpKind::Lut3D:
        break;
      case LayerOpKind::Unknown:
        err = "unsupported layer op '" + layer.op + "'";
        return false;
    }
    out.layers.push_back(g);
    out.masks.push_back(mu);
    out.source_index.push_back(int32_t(layer_index));
  }
  return true;
}

}  // namespace bt
