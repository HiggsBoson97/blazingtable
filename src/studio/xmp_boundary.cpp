// Studio Kernel — .xmp import/export boundary adapter (the only .xmp-aware file).
// grade_graph / edit_ledger / studio_store never include xmp_parser.h/xmp_codec.h.

#include "studio/xmp_boundary.h"

#include "core/xmp_codec.h"
#include "core/xmp_parser.h"

#include <algorithm>
#include <cstring>
#include <filesystem>
#include <iomanip>
#include <limits>
#include <sstream>

namespace bt {
namespace studio {

const char* boundary_error_name(BoundaryError e) {
  switch (e) {
    case BoundaryError::Ok: return "OK";
    case BoundaryError::IoError: return "XMP_IO_ERROR";
    case BoundaryError::ParseFailed: return "XMP_PARSE_FAILED";
    case BoundaryError::CompileFailed: return "XMP_COMPILE_FAILED";
    case BoundaryError::LossyExport: return "XMP_LOSSY_EXPORT";
    case BoundaryError::UnsupportedOp: return "XMP_UNSUPPORTED_OP";
    case BoundaryError::InvalidGraph: return "INVALID_GRAPH";
  }
  return "XMP_UNKNOWN";
}

namespace {

const char* const kOpaqueFlag = "opaque";
const char* const kParamsBlob = "params_blob";
const char* const kBlendopBlob = "blendop_params_blob";
const char* const kModVersion = "modversion";

// .xmp stores drawn-shape angles in DEGREES (float32) while the grade graph keeps
// radians. The codec converts with `deg * PI / 180` resp. `rad * 180 / PI`, and
// this build uses -ffast-math, which happily reassociates such a chain straight
// back to its input. The `volatile` hop forces a real, rounded float conversion
// in both directions so the direct lowering and the JSON route agree bit for bit.
__attribute__((noinline)) float xmp_deg_to_rad(float deg) {
  volatile float d = deg;
  volatile float r = d * 3.14159265f / 180.0f;
  return r;
}

__attribute__((noinline)) float xmp_rad_to_deg(float rad) {
  return static_cast<float>(static_cast<double>(rad) * 180.0 / 3.14159265);
}

std::string q(const std::string& s) { return "\"" + json_escape(s) + "\""; }

std::string fnum(float v) {
  uint32_t bits = 0;
  float t = v;
  std::memcpy(&bits, &t, sizeof(bits));
  if (((bits >> 23) & 0xFFu) == 0xFFu) return "0";  // never emit non-finite
  std::ostringstream os;
  os << std::setprecision(std::numeric_limits<float>::max_digits10) << v;
  return os.str();
}

// ---------------------------------------------------------------------------
// Op lowering table: one declaration drives both directions
// (GradeGraph <-> PipeState), so import and export can never drift apart.
// ---------------------------------------------------------------------------
#define BT_AT(expr) [](PipeState& s) -> void* { return &(s.expr); }
#define BT_STR(expr) [](PipeState& s) -> std::string* { return &(s.expr); }
#define BT_EN(expr) [](PipeState& s) -> bool* { return &(s.expr); }
#define BT_MASK(expr) [](PipeState& s) -> ModuleMask* { return &(s.expr); }

struct LowerField {
  const char* key;
  bool is_int = false;
  bool is_bool = false;
  int count = 1;
  void* (*at)(PipeState&) = nullptr;
  std::string* (*at_str)(PipeState&) = nullptr;
};

struct OpLowerSpec {
  const char* op;
  bool* (*enabled)(PipeState&) = nullptr;
  ModuleMask* (*mask)(PipeState&) = nullptr;
  std::vector<LowerField> fields;
};

const std::vector<OpLowerSpec>& op_lower_specs() {
  static const std::vector<OpLowerSpec> specs = {
      {"flip", BT_EN(flip.enabled), nullptr, {{"orientation", true, false, 1, BT_AT(flip.orientation)}}},
      {"crop", BT_EN(crop.enabled), nullptr,
       {{"cx", false, false, 1, BT_AT(crop.cx)},
        {"cy", false, false, 1, BT_AT(crop.cy)},
        {"cw", false, false, 1, BT_AT(crop.cw)},
        {"ch", false, false, 1, BT_AT(crop.ch)}}},
      {"temperature", BT_EN(temperature.enabled), nullptr, {}},
      {"channelmixerrgb", BT_EN(channelmixerrgb.enabled), BT_MASK(channelmixerrgb.mask),
       {{"illuminant", true, false, 1, BT_AT(channelmixerrgb.illuminant)},
        {"adaptation", true, false, 1, BT_AT(channelmixerrgb.adaptation)},
        {"x", false, false, 1, BT_AT(channelmixerrgb.x)},
        {"y", false, false, 1, BT_AT(channelmixerrgb.y)},
        {"clip", false, true, 1, BT_AT(channelmixerrgb.clip)}}},
      {"colorequal", BT_EN(colorequal.enabled), BT_MASK(colorequal.mask),
       {{"threshold", false, false, 1, BT_AT(colorequal.threshold)},
        {"smoothing_hue", false, false, 1, BT_AT(colorequal.smoothing_hue)},
        {"hue_shift", false, false, 1, BT_AT(colorequal.hue_shift)},
        {"sat", false, false, 8, BT_AT(colorequal.sat)},
        {"hue", false, false, 8, BT_AT(colorequal.hue)},
        {"bright", false, false, 8, BT_AT(colorequal.bright)}}},
      {"toneequal", BT_EN(toneequal.enabled), BT_MASK(toneequal.mask),
       {{"ev", false, false, 9, BT_AT(toneequal.ev)},
        {"smoothing", false, false, 1, BT_AT(toneequal.smoothing)},
        {"exposure_boost", false, false, 1, BT_AT(toneequal.exposure_boost)}}},
      {"agx", BT_EN(agx.enabled), nullptr,
       {{"look_lift", false, false, 1, BT_AT(agx.look_lift)},
        {"look_slope", false, false, 1, BT_AT(agx.look_slope)},
        {"look_brightness", false, false, 1, BT_AT(agx.look_brightness)},
        {"look_saturation", false, false, 1, BT_AT(agx.look_saturation)},
        {"range_black_relative_ev", false, false, 1, BT_AT(agx.range_black_relative_ev)},
        {"range_white_relative_ev", false, false, 1, BT_AT(agx.range_white_relative_ev)},
        {"curve_pivot_x", false, false, 1, BT_AT(agx.curve_pivot_x)},
        {"curve_pivot_y_linear_output", false, false, 1, BT_AT(agx.curve_pivot_y_linear_output)},
        {"curve_contrast_around_pivot", false, false, 1, BT_AT(agx.curve_contrast_around_pivot)},
        {"curve_toe_power", false, false, 1, BT_AT(agx.curve_toe_power)},
        {"curve_shoulder_power", false, false, 1, BT_AT(agx.curve_shoulder_power)},
        {"curve_gamma", false, false, 1, BT_AT(agx.curve_gamma)},
        {"curve_target_display_black_ratio", false, false, 1, BT_AT(agx.curve_target_display_black_ratio)},
        {"curve_target_display_white_ratio", false, false, 1, BT_AT(agx.curve_target_display_white_ratio)},
        {"red_inset", false, false, 1, BT_AT(agx.red_inset)},
        {"green_inset", false, false, 1, BT_AT(agx.green_inset)},
        {"blue_inset", false, false, 1, BT_AT(agx.blue_inset)},
        {"disable_primaries_adjustments", false, true, 1, BT_AT(agx.disable_primaries_adjustments)}}},
      {"sigmoid", BT_EN(sigmoid.enabled), nullptr,
       {{"middle_grey_contrast", false, false, 1, BT_AT(sigmoid.middle_grey_contrast)},
        {"contrast_skewness", false, false, 1, BT_AT(sigmoid.contrast_skewness)},
        {"display_white_target", false, false, 1, BT_AT(sigmoid.display_white_target)},
        {"display_black_target", false, false, 1, BT_AT(sigmoid.display_black_target)},
        {"color_processing", true, false, 1, BT_AT(sigmoid.color_processing)},
        {"hue_preservation", false, false, 1, BT_AT(sigmoid.hue_preservation)},
        {"red_inset", false, false, 1, BT_AT(sigmoid.red_inset)},
        {"green_inset", false, false, 1, BT_AT(sigmoid.green_inset)},
        {"blue_inset", false, false, 1, BT_AT(sigmoid.blue_inset)}}},
      {"filmicrgb", BT_EN(filmicrgb.enabled), nullptr,
       {{"grey_source", false, false, 1, BT_AT(filmicrgb.grey_source)},
        {"black_ev", false, false, 1, BT_AT(filmicrgb.black_ev)},
        {"white_ev", false, false, 1, BT_AT(filmicrgb.white_ev)},
        {"contrast", false, false, 1, BT_AT(filmicrgb.contrast)},
        {"saturation", false, false, 1, BT_AT(filmicrgb.saturation)}}},
      {"sharpen", BT_EN(sharpen.enabled), BT_MASK(sharpen.mask),
       {{"amount", false, false, 1, BT_AT(sharpen.amount)},
        {"threshold", false, false, 1, BT_AT(sharpen.threshold)}}},
      {"diffuse", BT_EN(diffuse.enabled), BT_MASK(diffuse.mask),
       {{"iterations", true, false, 1, BT_AT(diffuse.iterations)},
        {"sharpness", false, false, 1, BT_AT(diffuse.sharpness)}}},
      {"vignette", BT_EN(vignette.enabled), BT_MASK(vignette.mask),
       {{"scale", false, false, 1, BT_AT(vignette.scale)},
        {"falloff_scale", false, false, 1, BT_AT(vignette.falloff_scale)},
        {"brightness", false, false, 1, BT_AT(vignette.brightness)},
        {"cx", false, false, 1, BT_AT(vignette.cx)},
        {"cy", false, false, 1, BT_AT(vignette.cy)},
        {"ratio", false, false, 1, BT_AT(vignette.ratio)}}},
      {"hazeremoval", BT_EN(hazeremoval.enabled), nullptr,
       {{"strength", false, false, 1, BT_AT(hazeremoval.strength)},
        {"distance", false, false, 1, BT_AT(hazeremoval.distance)}}},
      {"lut3d", BT_EN(lut3d.enabled), BT_MASK(lut3d.mask),
       {{"colorspace", true, false, 1, BT_AT(lut3d.colorspace)},
        {"filepath", false, false, 1, nullptr, BT_STR(lut3d.filepath)}}},
  };
  return specs;
}

const OpLowerSpec* find_lower_spec(const std::string& op) {
  for (const auto& s : op_lower_specs()) {
    if (op == s.op) return &s;
  }
  return nullptr;
}

const GradeParamValue* find_param(const GradeNode& n, const std::string& key) {
  for (const auto& p : n.params) {
    if (p.key == key) return &p;
  }
  return nullptr;
}

// colorbalancergb is hand wired (30 params + instances) in both directions.
struct CbField {
  const char* key;
  float ColorBalanceRGBParams::*member;
};

const std::vector<CbField>& cb_fields() {
  static const std::vector<CbField> fields = {
      {"shadows_Y", &ColorBalanceRGBParams::shadows_Y},
      {"shadows_C", &ColorBalanceRGBParams::shadows_C},
      {"shadows_H", &ColorBalanceRGBParams::shadows_H},
      {"midtones_Y", &ColorBalanceRGBParams::midtones_Y},
      {"midtones_C", &ColorBalanceRGBParams::midtones_C},
      {"midtones_H", &ColorBalanceRGBParams::midtones_H},
      {"highlights_Y", &ColorBalanceRGBParams::highlights_Y},
      {"highlights_C", &ColorBalanceRGBParams::highlights_C},
      {"highlights_H", &ColorBalanceRGBParams::highlights_H},
      {"global_Y", &ColorBalanceRGBParams::global_Y},
      {"global_C", &ColorBalanceRGBParams::global_C},
      {"global_H", &ColorBalanceRGBParams::global_H},
      {"shadows_weight", &ColorBalanceRGBParams::shadows_weight},
      {"highlights_weight", &ColorBalanceRGBParams::highlights_weight},
      {"chroma_shadows", &ColorBalanceRGBParams::chroma_shadows},
      {"chroma_midtones", &ColorBalanceRGBParams::chroma_midtones},
      {"chroma_highlights", &ColorBalanceRGBParams::chroma_highlights},
      {"chroma_global", &ColorBalanceRGBParams::chroma_global},
      {"saturation_shadows", &ColorBalanceRGBParams::saturation_shadows},
      {"saturation_midtones", &ColorBalanceRGBParams::saturation_midtones},
      {"saturation_highlights", &ColorBalanceRGBParams::saturation_highlights},
      {"saturation_global", &ColorBalanceRGBParams::saturation_global},
      {"brilliance_shadows", &ColorBalanceRGBParams::brilliance_shadows},
      {"brilliance_midtones", &ColorBalanceRGBParams::brilliance_midtones},
      {"brilliance_highlights", &ColorBalanceRGBParams::brilliance_highlights},
      {"brilliance_global", &ColorBalanceRGBParams::brilliance_global},
      {"mask_grey_fulcrum", &ColorBalanceRGBParams::mask_grey_fulcrum},
      {"vibrance", &ColorBalanceRGBParams::vibrance},
      {"contrast", &ColorBalanceRGBParams::contrast},
      {"grey_fulcrum", &ColorBalanceRGBParams::grey_fulcrum},
  };
  return fields;
}

// exposure is instance aware: params are {black, exposure}.
const char* const kExposureBlack = "black";
const char* const kExposureEv = "exposure";

float node_f(const GradeNode& n, const char* key, float def) {
  const GradeParamValue* p = find_param(n, key);
  if (!p || p->kind != ParamKind::Float32 || p->floats.empty()) return def;
  return p->floats[0];
}

int32_t node_i(const GradeNode& n, const char* key, int32_t def) {
  const GradeParamValue* p = find_param(n, key);
  if (!p || p->kind != ParamKind::Int32 || p->ints.empty()) return def;
  return p->ints[0];
}

bool node_b(const GradeNode& n, const char* key, bool def) {
  const GradeParamValue* p = find_param(n, key);
  if (!p || p->kind != ParamKind::Bool) return def;
  return p->boolean;
}

std::string node_s(const GradeNode& n, const char* key, const std::string& def) {
  const GradeParamValue* p = find_param(n, key);
  if (!p || p->kind != ParamKind::String) return def;
  return p->str;
}

bool node_is_opaque(const GradeNode& n) { return node_b(n, kOpaqueFlag, false); }

// ---------------------------------------------------------------------------
// Mask lowering (GradeMask <-> ModuleMask). Shapes are sensor space in both.
// ---------------------------------------------------------------------------
// The two enums are ordered differently on purpose (the studio one is part of
// the hashed schema), so kind conversion must be explicit, never a static_cast.
bt::MaskShapeKind to_pipe_kind(MaskShapeKind k) {
  switch (k) {
    case MaskShapeKind::Circle: return bt::MaskShapeKind::Circle;
    case MaskShapeKind::Ellipse: return bt::MaskShapeKind::Ellipse;
    case MaskShapeKind::Gradient: return bt::MaskShapeKind::Gradient;
    case MaskShapeKind::Brush: return bt::MaskShapeKind::Brush;
    case MaskShapeKind::Path: return bt::MaskShapeKind::Path;
  }
  return bt::MaskShapeKind::Ellipse;
}

MaskShapeKind to_studio_kind(bt::MaskShapeKind k) {
  switch (k) {
    case bt::MaskShapeKind::Circle: return MaskShapeKind::Circle;
    case bt::MaskShapeKind::Ellipse: return MaskShapeKind::Ellipse;
    case bt::MaskShapeKind::Gradient: return MaskShapeKind::Gradient;
    case bt::MaskShapeKind::Brush: return MaskShapeKind::Brush;
    case bt::MaskShapeKind::Path: return MaskShapeKind::Path;
  }
  return MaskShapeKind::Ellipse;
}

void lower_mask(const GradeMask& src, ModuleMask& dst) {
  dst.enabled = src.enabled;
  dst.invert = src.invert;
  dst.has_blend = true;
  BlendOpParams& bp = dst.blend;
  bp.opacity = src.opacity;
  dst.opacity = std::clamp(src.opacity / 100.0f, 0.0f, 1.0f);
  bp.mask_combine = src.invert ? 1u : 0u;
  if (src.combine == "inclusive") bp.mask_combine |= 2u;
  if (src.blend_mode == "multiply") bp.blend_mode = 9;
  else if (src.blend_mode == "luminance" || src.blend_mode == "lightness") bp.blend_mode = 19;
  else if (src.blend_mode == "chroma") bp.blend_mode = 20;
  else bp.blend_mode = 24;

  // Canonicalise exactly like parse_json_mask(): the .xmp blob stores angles in
  // degrees, radii are floored and feather/opacity are clamped. Doing the same
  // here keeps lower_graph_to_pipestate() byte-identical to compile_edit_json().
  for (const auto& s : src.shapes) {
    MaskShape sh;
    sh.kind = to_pipe_kind(s.kind);
    sh.form_id = s.form_id;
    sh.cx = s.cx;
    sh.cy = s.cy;
    sh.rx = std::max(0.002f, s.rx);
    sh.ry = std::max(0.002f, s.ry);
    // Round-trip through the on-disk degree representation so the render path
    // and the exported .xmp agree bit for bit.
    sh.rotation = xmp_deg_to_rad(xmp_rad_to_deg(s.rotation));
    sh.feather = std::clamp(s.feather, 0.0f, 1.0f);
    sh.opacity = std::clamp(s.opacity, 0.0f, 1.0f);
    sh.state = s.state | MASK_STATE_USE | MASK_STATE_SHOW;
    if ((sh.state & (MASK_STATE_UNION | MASK_STATE_INTERSECTION | MASK_STATE_DIFFERENCE)) == 0u) {
      sh.state |= MASK_STATE_UNION;  // darktable always carries exactly one combine bit
    }
    sh.invert = s.invert;
    sh.points = s.points;
    dst.shapes.push_back(std::move(sh));
  }
  if (!dst.shapes.empty()) bp.mask_mode |= 3u;

  if (src.parametric.enabled) {
    bp.mask_mode |= 5u;
    dst.parametric.enabled = true;
    bp.blendif = src.parametric.blendif;
    for (size_t c = 0; c < src.parametric.channels.size(); ++c) bp.blendif_parameters[c] = src.parametric.channels[c];
    for (size_t c = 0; c < src.parametric.boost.size(); ++c) bp.blendif_boost_factors[c] = src.parametric.boost[c];
  }
  if (src.raster.enabled) {
    bp.mask_mode |= 8u;
    bp.raster_mask_source = src.raster.source;
    bp.raster_mask_instance = src.raster.instance;
    bp.raster_mask_id = src.raster.id;
    bp.raster_mask_invert = src.raster.invert;
  }
  if (src.ai.enabled) {
    dst.ai.enabled = true;
    dst.ai.mode = src.ai.mode;
    dst.ai.feather = std::clamp(src.ai.feather, 0.002f, 0.5f);
    dst.ai.invert = src.ai.invert;
    for (size_t i = 0; i < src.ai.points.size(); ++i) {
      AiMaskPoint p;
      p.x = src.ai.points[i][0];
      p.y = src.ai.points[i][1];
      p.label = i < src.ai.point_labels.size() ? src.ai.point_labels[i] : 1;
      dst.ai.points.push_back(p);
    }
    dst.ai.has_box = src.ai.has_box;
    for (int i = 0; i < 4; ++i) dst.ai.box[i] = src.ai.box[i];
  }
  if (bp.mask_mode == 0 && bp.opacity < 99.99f) bp.mask_mode = 1u;
}

bool mask_is_meaningful(const ModuleMask& m) {
  return m.enabled || !m.shapes.empty() || m.parametric.enabled || (m.blend.mask_mode & 8u) || m.ai.enabled;
}

GradeMask capture_mask(const ModuleMask& m) {
  GradeMask out;
  out.enabled = m.enabled;
  out.opacity = m.blend.opacity > 0.0f ? m.blend.opacity : 100.0f;
  out.invert = m.invert;
  out.combine = (m.blend.mask_combine & 2u) ? "inclusive" : "exclusive";
  if (m.blend.blend_mode == 9) out.blend_mode = "multiply";
  else if (m.blend.blend_mode == 19) out.blend_mode = "luminance";
  else if (m.blend.blend_mode == 20) out.blend_mode = "chroma";
  else out.blend_mode = "normal";
  for (const auto& s : m.shapes) {
    GradeMaskShape sh;
    sh.kind = to_studio_kind(s.kind);
    sh.form_id = s.form_id;
    sh.cx = s.cx;
    sh.cy = s.cy;
    sh.rx = s.rx;
    sh.ry = s.ry;
    sh.rotation = s.rotation;
    sh.feather = s.feather;
    sh.opacity = s.opacity > 0.0f ? s.opacity : 1.0f;
    sh.state = s.state;
    sh.invert = s.invert;
    sh.points = s.points;
    out.shapes.push_back(std::move(sh));
  }
  if (m.blend.mask_mode & 4u) {
    out.parametric.enabled = true;
    out.parametric.blendif = m.blend.blendif;
    for (size_t c = 0; c < out.parametric.channels.size(); ++c) {
      out.parametric.channels[c] = m.blend.blendif_parameters[c];
    }
    for (size_t c = 0; c < out.parametric.boost.size(); ++c) out.parametric.boost[c] = m.blend.blendif_boost_factors[c];
  }
  if (m.blend.mask_mode & 8u) {
    out.raster.enabled = true;
    out.raster.source = m.blend.raster_mask_source;
    out.raster.instance = m.blend.raster_mask_instance;
    out.raster.id = m.blend.raster_mask_id;
    out.raster.invert = m.blend.raster_mask_invert;
  }
  if (m.ai.enabled) {
    out.ai.enabled = true;
    out.ai.mode = m.ai.mode;
    out.ai.feather = m.ai.feather;
    out.ai.invert = m.ai.invert;
    for (const auto& p : m.ai.points) out.ai.points.push_back({{p.x, p.y}});
    for (const auto& p : m.ai.points) out.ai.point_labels.push_back(p.label);
    out.ai.has_box = m.ai.has_box;
    for (int i = 0; i < 4; ++i) out.ai.box[i] = m.ai.box[i];
  }
  return out;
}

}  // namespace
}  // namespace studio
}  // namespace bt
namespace bt {
namespace studio {
namespace {

// ---------------------------------------------------------------------------
// GradeGraph -> declarative edit JSON (the exact spec compile_edit_json eats).
// ---------------------------------------------------------------------------
bool is_representable_op(const std::string& op) {
  if (op == "exposure" || op == "colorbalancergb" || op == "temperature" || op == "rasterfile") return true;
  return find_lower_spec(op) != nullptr;
}

// Ops darktable can hold several instances of; everything else is single
// instance, so instance != 0 cannot be represented in .xmp.
bool is_multi_instance_op(const std::string& op) {
  return op == "exposure" || op == "colorbalancergb" || op == "rasterfile";
}

const LowerField* find_field(const std::string& op, const std::string& key) {
  const OpLowerSpec* spec = find_lower_spec(op);
  if (!spec) return nullptr;
  for (const auto& f : spec->fields) {
    if (key == f.key) return &f;
  }
  return nullptr;
}

bool is_known_param_key(const std::string& op, const std::string& key) {
  if (op == "exposure") return key == kExposureBlack || key == kExposureEv;
  if (op == "temperature") return key == "red" || key == "green" || key == "blue";
  if (op == "rasterfile") return key == "mode" || key == "path" || key == "file";
  if (op == "colorbalancergb") {
    for (const auto& f : cb_fields()) {
      if (key == f.key) return true;
    }
    return false;
  }
  return find_field(op, key) != nullptr;
}

std::string param_value_json(const GradeParamValue& p) {
  std::ostringstream os;
  switch (p.kind) {
    case ParamKind::Float32:
      if (p.floats.size() == 1) {
        os << fnum(p.floats[0]);
      } else {
        os << "[";
        for (size_t i = 0; i < p.floats.size(); ++i) {
          if (i) os << ",";
          os << fnum(p.floats[i]);
        }
        os << "]";
      }
      break;
    case ParamKind::Int32:
      if (p.ints.size() == 1) {
        os << p.ints[0];
      } else {
        os << "[";
        for (size_t i = 0; i < p.ints.size(); ++i) {
          if (i) os << ",";
          os << p.ints[i];
        }
        os << "]";
      }
      break;
    case ParamKind::Bool:
      os << (p.boolean ? "true" : "false");
      break;
    case ParamKind::String:
      os << q(p.str);
      break;
  }
  return os.str();
}

std::string mask_to_json(const GradeMask& m) {
  std::ostringstream os;
  os << "{\"enabled\":" << (m.enabled ? "true" : "false");
  os << ",\"space\":\"sensor\"";
  os << ",\"opacity\":" << fnum(m.opacity);
  os << ",\"invert\":" << (m.invert ? "true" : "false");
  os << ",\"combine\":" << q(m.combine);
  os << ",\"blend_mode\":" << q(m.blend_mode);
  if (!m.shapes.empty()) {
    os << ",\"shapes\":[";
    for (size_t i = 0; i < m.shapes.size(); ++i) {
      const GradeMaskShape& s = m.shapes[i];
      if (i) os << ",";
      const char* kind = "ellipse";
      if (s.kind == MaskShapeKind::Circle) kind = "circle";
      else if (s.kind == MaskShapeKind::Gradient) kind = "gradient";
      else if (s.kind == MaskShapeKind::Path) kind = "path";
      else if (s.kind == MaskShapeKind::Brush) kind = "brush";
      const char* opn = "union";
      if (s.state & MASK_STATE_INTERSECTION) opn = "intersect";
      else if (s.state & MASK_STATE_DIFFERENCE) opn = "diff";
      os << "{\"type\":" << q(kind) << ",\"cx\":" << fnum(s.cx) << ",\"cy\":" << fnum(s.cy)
         << ",\"rx\":" << fnum(s.rx) << ",\"ry\":" << fnum(s.ry)
         << ",\"rotation_deg\":" << fnum(xmp_rad_to_deg(s.rotation))
         << ",\"feather\":" << fnum(s.feather) << ",\"opacity\":" << fnum(s.opacity)
         << ",\"invert\":" << (s.invert ? "true" : "false") << ",\"op\":" << q(opn);
      if (s.points.size() >= 4) {
        os << ",\"points\":[";
        for (size_t p = 0; p + 1 < s.points.size(); p += 2) {
          if (p) os << ",";
          os << "[" << fnum(s.points[p]) << "," << fnum(s.points[p + 1]) << "]";
        }
        os << "]";
      }
      os << "}";
    }
    os << "]";
  }
  if (m.parametric.enabled) {
    static const char* const kChan[15] = {"gray", "red", "green", "blue", "gray", "red", "green",
                                         "blue", "Jz", "Cz", "hz", "Jz", "Cz", "hz", nullptr};
    os << ",\"parametric\":{";
    bool first = true;
    std::vector<std::string> emitted;
    for (int c = 0; c < 15; ++c) {
      if (!(m.parametric.blendif & (1u << c)) || kChan[c] == nullptr) continue;
      if (std::find(emitted.begin(), emitted.end(), kChan[c]) != emitted.end()) continue;
      emitted.push_back(kChan[c]);
      if (!first) os << ",";
      first = false;
      os << q(kChan[c]) << ":{\"min\":" << fnum(m.parametric.channels[c * 4 + 0])
         << ",\"low\":" << fnum(m.parametric.channels[c * 4 + 1])
         << ",\"high\":" << fnum(m.parametric.channels[c * 4 + 2])
         << ",\"max\":" << fnum(m.parametric.channels[c * 4 + 3])
         << ",\"boost\":" << fnum(m.parametric.boost[c]) << "}";
    }
    os << "}";
  }
  if (m.raster.enabled) {
    os << ",\"raster\":{\"source\":" << q(m.raster.source) << ",\"instance\":" << m.raster.instance
       << ",\"id\":" << m.raster.id << ",\"invert\":" << (m.raster.invert ? "true" : "false") << "}";
  }
  if (m.ai.enabled) {
    os << ",\"ai\":{\"mode\":" << q(m.ai.mode) << ",\"feather\":" << fnum(m.ai.feather)
       << ",\"invert\":" << (m.ai.invert ? "true" : "false");
    if (!m.ai.points.empty()) {
      os << ",\"points\":[";
      for (size_t i = 0; i < m.ai.points.size(); ++i) {
        if (i) os << ",";
        const int32_t label = i < m.ai.point_labels.size() ? m.ai.point_labels[i] : 1;
        os << "{\"x\":" << fnum(m.ai.points[i][0]) << ",\"y\":" << fnum(m.ai.points[i][1])
           << ",\"label\":" << label << "}";
      }
      os << "]";
    }
    if (m.ai.has_box) {
      os << ",\"box\":[";
      for (int i = 0; i < 4; ++i) {
        if (i) os << ",";
        os << fnum(m.ai.box[i]);
      }
      os << "]";
    }
    os << "}";
  }
  os << "}";
  return os.str();
}

}  // namespace

std::vector<std::string> lossy_constructs(const GradeGraph& graph) {
  std::vector<std::string> lossy;
  for (const auto& n : graph.nodes) {
    const std::string id = n.op + "#" + std::to_string(n.instance);
    if (n.is_studio_only()) {
      lossy.push_back("studio_only_op:" + id);
      continue;
    }
    if (!node_is_opaque(n) && !is_representable_op(n.op)) {
      lossy.push_back("unsupported_op:" + id);
      continue;
    }
    if (!is_multi_instance_op(n.op) && n.instance != 0) {
      lossy.push_back("multi_instance:" + id);
      continue;
    }
    for (const auto& p : n.params) {
      if (p.key == kOpaqueFlag || p.key == kParamsBlob || p.key == kBlendopBlob || p.key == kModVersion) continue;
      if (!is_known_param_key(n.op, p.key)) lossy.push_back("param:" + id + "/" + p.key);
    }
  }
  return lossy;
}

bool graph_to_edit_json(const GradeGraph& graph, std::string& out_json, std::string& err) {
  if (!validate_graph(graph, err)) {
    err = std::string(boundary_error_name(BoundaryError::InvalidGraph)) + ": " + err;
    return false;
  }
  std::ostringstream os;
  os << "{\"dt_target\":\"5.6\"";
  os << ",\"exif_orientation\":" << graph.source.exif_orientation;
  os << ",\"ops\":[";
  bool first = true;
  for (const auto& n : graph.nodes) {
    if (n.is_studio_only() || !is_representable_op(n.op)) continue;
    if (!first) os << ",";
    first = false;
    os << "{\"op\":" << q(n.op) << ",\"enabled\":" << (n.enabled ? "true" : "false");
    os << ",\"instance\":" << n.instance << ",\"multi_name\":" << q(n.multi_name);
    if (node_is_opaque(n)) {
      os << ",\"modversion\":" << node_i(n, kModVersion, 1) << ",\"opaque\":true";
      os << ",\"params_blob\":" << q(node_s(n, kParamsBlob, ""));
      os << ",\"blendop_params_blob\":" << q(node_s(n, kBlendopBlob, ""));
      os << "}";
      continue;
    }
    os << ",\"params\":{";
    bool pfirst = true;
    for (const auto& p : n.params) {
      if (p.key == kOpaqueFlag || p.key == kParamsBlob || p.key == kBlendopBlob || p.key == kModVersion) continue;
      if (!pfirst) os << ",";
      pfirst = false;
      os << q(p.key) << ":" << param_value_json(p);
    }
    os << "}";
    if (n.mask) os << ",\"mask\":" << mask_to_json(*n.mask);
    os << "}";
  }
  os << "]}";
  out_json = os.str();
  return true;
}

}  // namespace studio
}  // namespace bt
namespace bt {
namespace studio {
namespace {

// ---------------------------------------------------------------------------
// Lowering: GradeGraph -> PipeState (one author, shared by render + export)
// ---------------------------------------------------------------------------
bool copy_field_into_state(const GradeNode& n, const LowerField& f, PipeState& st, std::string& err) {
  const std::string id = n.op + "#" + std::to_string(n.instance);
  if (f.at_str != nullptr) {
    const GradeParamValue* p = find_param(n, f.key);
    std::string* dst = f.at_str(st);
    *dst = (p && p->kind == ParamKind::String) ? p->str : std::string();
    return true;
  }
  if (f.is_bool) {
    const GradeParamValue* p = find_param(n, f.key);
    bool* dst = static_cast<bool*>(f.at(st));
    if (!p) return true;  // leave the PipeState default
    if (p->kind != ParamKind::Bool) {
      err = "INVALID_PARAM: " + id + "." + f.key + " must be a boolean";
      return false;
    }
    *dst = p->boolean;
    return true;
  }
  if (f.is_int) {
    const GradeParamValue* p = find_param(n, f.key);
    if (!p) return true;
    if (p->kind != ParamKind::Int32 || static_cast<int>(p->ints.size()) != f.count) {
      err = "INVALID_PARAM: " + id + "." + f.key + " must be int32[" + std::to_string(f.count) + "]";
      return false;
    }
    int32_t* dst = static_cast<int32_t*>(f.at(st));
    for (int i = 0; i < f.count; ++i) dst[i] = p->ints[i];
    return true;
  }
  const GradeParamValue* p = find_param(n, f.key);
  if (!p) return true;
  if (p->kind != ParamKind::Float32 || static_cast<int>(p->floats.size()) != f.count) {
    err = "INVALID_PARAM: " + id + "." + f.key + " must be float32[" + std::to_string(f.count) + "]";
    return false;
  }
  float* dst = static_cast<float*>(f.at(st));
  for (int i = 0; i < f.count; ++i) dst[i] = p->floats[i];
  return true;
}

bool lower_exposure(const GradeNode& n, PipeState& st, std::string& err) {
  ExposureParams ep;
  ep.enabled = n.enabled;
  ep.multi_priority = n.instance;
  ep.multi_name = n.multi_name;
  const GradeParamValue* ev = find_param(n, kExposureEv);
  if (ev) {
    if (ev->kind != ParamKind::Float32 || ev->floats.empty()) {
      err = "INVALID_PARAM: exposure#" + std::to_string(n.instance) + ".exposure must be a number";
      return false;
    }
    ep.ev = ev->floats[0];
  }
  ep.black = node_f(n, kExposureBlack, 0.0f);
  if (n.mask) lower_mask(*n.mask, ep.mask);
  bool replaced = false;
  for (auto& existing : st.exposure_instances) {
    if (existing.multi_priority == ep.multi_priority) {
      existing = ep;
      replaced = true;
      break;
    }
  }
  if (!replaced) st.exposure_instances.push_back(ep);
  if (ep.multi_priority == 0) st.exposure = ep;
  return true;
}

bool lower_temperature(const GradeNode& n, PipeState& st, std::string& err) {
  st.temperature.enabled = n.enabled;
  st.temperature.override_wb = n.enabled;
  const bool has_rgb = find_param(n, "red") || find_param(n, "green") || find_param(n, "blue");
  if (!has_rgb) return true;
  const float green = node_f(n, "green", 1.0f);
  const float red = node_f(n, "red", green);
  const float blue = node_f(n, "blue", green);
  if (green > 1e-4f) {
    st.temperature.mul[0] = red / green;
    st.temperature.mul[1] = 1.0f;
    st.temperature.mul[2] = blue / green;
    st.temperature.mul[3] = 1.0f;
  }
  (void)err;
  return true;
}

bool lower_colorbalancergb(const GradeNode& n, PipeState& st, std::string& err) {
  ColorBalanceRGBParams cb;
  cb.enabled = n.enabled;
  cb.multi_priority = n.instance;
  cb.multi_name = n.multi_name;
  for (const auto& p : n.params) {
    if (p.kind != ParamKind::Float32 || p.floats.empty()) continue;
    for (const auto& f : cb_fields()) {
      if (p.key == f.key) cb.*(f.member) = p.floats[0];
    }
  }
  (void)err;
  if (n.mask) lower_mask(*n.mask, cb.mask);
  bool replaced = false;
  for (auto& existing : st.colorbalancergb_instances) {
    if (existing.multi_priority == cb.multi_priority) {
      existing = cb;
      replaced = true;
      break;
    }
  }
  if (!replaced) st.colorbalancergb_instances.push_back(cb);
  if (cb.multi_priority == 0) st.colorbalancergb = cb;
  return true;
}

bool lower_rasterfile(const GradeNode& n, PipeState& st, std::string& err) {
  RasterFileInstance rf;
  rf.enabled = n.enabled;
  rf.multi_priority = n.instance;
  rf.multi_name = n.multi_name;
  rf.mode = node_i(n, "mode", 0);
  rf.path = node_s(n, "path", "");
  rf.file = node_s(n, "file", "");
  (void)err;
  st.rasterfiles.push_back(std::move(rf));
  return true;
}

}  // namespace

bool lower_graph_to_pipestate(const GradeGraph& graph, const std::string& base_dir,
                              const std::optional<RawImageInfo>& raw_info_opt, PipeState& out_state,
                              std::string& err) {
  (void)base_dir;
  (void)raw_info_opt;
  err.clear();
  if (!validate_graph(graph, err)) {
    err = std::string(boundary_error_name(BoundaryError::InvalidGraph)) + ": " + err;
    return false;
  }
  PipeState st;
  for (const auto& n : graph.nodes) {
    const std::string id = n.op + "#" + std::to_string(n.instance);
    if (n.op.rfind("studio_", 0) == 0) {
      err = std::string(boundary_error_name(BoundaryError::UnsupportedOp)) + ": '" + id +
            "' is a Studio-only construct with no darktable pipe equivalent";
      return false;
    }
    if (n.op == "exposure") {
      if (!lower_exposure(n, st, err)) return false;
      continue;
    }
    if (n.op == "temperature") {
      if (!lower_temperature(n, st, err)) return false;
      continue;
    }
    if (n.op == "colorbalancergb") {
      if (!lower_colorbalancergb(n, st, err)) return false;
      continue;
    }
    if (n.op == "rasterfile") {
      if (!lower_rasterfile(n, st, err)) return false;
      continue;
    }
    const OpLowerSpec* spec = find_lower_spec(n.op);
    if (spec == nullptr) {
      err = std::string(boundary_error_name(BoundaryError::UnsupportedOp)) + ": operation '" + id +
            "' has no Studio pipe lowering";
      return false;
    }
    *spec->enabled(st) = n.enabled;
    // Clear declared fields first so an explicit nil never inherits defaults.
    for (const auto& f : spec->fields) {
      if (find_param(n, f.key) == nullptr) continue;
      if (!copy_field_into_state(n, f, st, err)) return false;
    }
    if (n.mask && spec->mask) lower_mask(*n.mask, *spec->mask(st));
  }
  out_state = std::move(st);
  return true;
}

}  // namespace studio
}  // namespace bt
namespace bt {
namespace studio {
namespace {

// ---------------------------------------------------------------------------
// Import: declarative edit spec (from .xmp) -> immutable GradeGraph
// ---------------------------------------------------------------------------
GradeNode node_from_param_spec(const std::string& op, bool enabled, int32_t inst, const std::string& multi_name) {
  GradeNode n;
  n.op = op;
  n.enabled = enabled;
  n.instance = inst;
  n.multi_name = multi_name;
  return n;
}

}  // namespace

bool import_xmp_to_graph(const std::string& xmp_path, GradeGraph& out_graph,
                         std::vector<BoundaryWarning>& out_warnings, std::string& err) {
  out_warnings.clear();
  err.clear();
  std::error_code ec;
  if (!std::filesystem::exists(xmp_path, ec)) {
    err = std::string(boundary_error_name(BoundaryError::IoError)) + ": no such file: " + xmp_path;
    return false;
  }
  PipeState st;
  XmpParseOptions opts;
  opts.unsupported_policy = UnsupportedPolicy::Warn;  // unknown ops are preserved opaquely
  opts.base_dir = std::filesystem::path(xmp_path).parent_path().string();
  std::string perr;
  if (!parse_darktable_xmp(xmp_path, st, perr, opts)) {
    err = std::string(boundary_error_name(BoundaryError::ParseFailed)) + ": " + perr;
    return false;
  }

  GradeGraph graph;
  graph.source.kind = "raw";
  graph.source.exif_orientation = 1;
  for (const auto& d : st.diagnostics) {
    if (d.severity == "warning" || d.severity == "info") {
      BoundaryWarning w;
      w.code = d.code == "UNSUPPORTED_OP" ? "XMP_OPAQUE_PASSTHROUGH" : "XMP_COERCED";
      w.operation = d.operation;
      w.message = d.message;
      out_warnings.push_back(std::move(w));
    }
  }

  auto push = [&](GradeNode n) { graph.nodes.push_back(std::move(n)); };

  // Opaque history entries first: they preserve exact darktable blobs.
  for (const auto& oe : st.opaque_entries) {
    GradeNode n = node_from_param_spec(oe.operation, oe.enabled, oe.multi_priority, oe.multi_name);
    n.params.push_back(GradeParamValue::boolean_of(kOpaqueFlag, true));
    n.params.push_back(GradeParamValue::i32(kModVersion, oe.modversion));
    n.params.push_back(GradeParamValue::string_of(kParamsBlob, oe.params_blob));
    n.params.push_back(GradeParamValue::string_of(kBlendopBlob, oe.blendop_params_blob));
    push(std::move(n));
  }

  if (st.temperature.enabled && st.temperature.override_wb) {
    GradeNode n = node_from_param_spec("temperature", true, 0, "");
    const float green = st.temperature.mul[1];
    n.params.push_back(GradeParamValue::f32("red", st.temperature.mul[0] * green));
    n.params.push_back(GradeParamValue::f32("green", green));
    n.params.push_back(GradeParamValue::f32("blue", st.temperature.mul[2] * green));
    push(std::move(n));
  }

  // Typed ops, in the same order the codec emits them.
  const char* const kSpecOrder[] = {"flip", "crop", "toneequal", "diffuse", "hazeremoval", "channelmixerrgb",
                                    "colorequal", "agx", "sigmoid", "filmicrgb", "sharpen", "vignette",
                                    "lut3d"};

  auto emit_spec_op = [&](const char* op) {
    const OpLowerSpec* spec = find_lower_spec(op);
    if (spec == nullptr) return;
    PipeState& ps = st;
    if (!*spec->enabled(ps)) return;
    GradeNode n = node_from_param_spec(op, true, 0, "");
    for (const auto& f : spec->fields) {
      if (f.at_str != nullptr) {
        n.params.push_back(GradeParamValue::string_of(f.key, *f.at_str(ps)));
        continue;
      }
      if (f.is_bool) {
        n.params.push_back(GradeParamValue::boolean_of(f.key, *static_cast<bool*>(f.at(ps))));
        continue;
      }
      if (f.is_int) {
        const int32_t* src = static_cast<const int32_t*>(f.at(ps));
        if (f.count == 1) {
          n.params.push_back(GradeParamValue::i32(f.key, src[0]));
        } else {
          std::vector<int32_t> v(src, src + f.count);
          n.params.push_back(GradeParamValue::i32(f.key, std::move(v)));
        }
        continue;
      }
      const float* src = static_cast<const float*>(f.at(ps));
      if (f.count == 1) {
        n.params.push_back(GradeParamValue::f32(f.key, src[0]));
      } else {
        std::vector<float> v(src, src + f.count);
        n.params.push_back(GradeParamValue::f32(f.key, std::move(v)));
      }
    }
    if (spec->mask) {
      ModuleMask& m = *spec->mask(ps);
      if (mask_is_meaningful(m)) n.mask = capture_mask(m);
    }
    push(std::move(n));
  };

  for (const char* op : kSpecOrder) emit_spec_op(op);

  // Instanced ops.
  if (!st.exposure_instances.empty()) {
    for (const auto& ep : st.exposure_instances) {
      GradeNode n = node_from_param_spec("exposure", ep.enabled, ep.multi_priority, ep.multi_name);
      n.params.push_back(GradeParamValue::f32(kExposureEv, ep.ev));
      n.params.push_back(GradeParamValue::f32(kExposureBlack, ep.black));
      if (mask_is_meaningful(ep.mask)) n.mask = capture_mask(ep.mask);
      push(std::move(n));
    }
  } else if (st.exposure.enabled) {
    GradeNode n = node_from_param_spec("exposure", true, 0, "");
    n.params.push_back(GradeParamValue::f32(kExposureEv, st.exposure.ev));
    n.params.push_back(GradeParamValue::f32(kExposureBlack, st.exposure.black));
    if (mask_is_meaningful(st.exposure.mask)) n.mask = capture_mask(st.exposure.mask);
    push(std::move(n));
  }
  if (!st.colorbalancergb_instances.empty()) {
    for (const auto& cb : st.colorbalancergb_instances) {
      GradeNode n = node_from_param_spec("colorbalancergb", cb.enabled, cb.multi_priority, cb.multi_name);
      for (const auto& f : cb_fields()) n.params.push_back(GradeParamValue::f32(f.key, cb.*(f.member)));
      if (mask_is_meaningful(cb.mask)) n.mask = capture_mask(cb.mask);
      push(std::move(n));
    }
  } else if (st.colorbalancergb.enabled) {
    GradeNode n = node_from_param_spec("colorbalancergb", true, 0, "");
    for (const auto& f : cb_fields()) n.params.push_back(GradeParamValue::f32(f.key, st.colorbalancergb.*(f.member)));
    if (mask_is_meaningful(st.colorbalancergb.mask)) n.mask = capture_mask(st.colorbalancergb.mask);
    push(std::move(n));
  }
  for (const auto& rf : st.rasterfiles) {
    GradeNode n = node_from_param_spec("rasterfile", rf.enabled, rf.multi_priority, rf.multi_name);
    n.params.push_back(GradeParamValue::i32("mode", rf.mode));
    n.params.push_back(GradeParamValue::string_of("path", rf.path));
    n.params.push_back(GradeParamValue::string_of("file", rf.file));
    push(std::move(n));
  }

  out_graph = normalize_graph(std::move(graph));
  std::string verr;
  if (!validate_graph(out_graph, verr)) {
    err = std::string(boundary_error_name(BoundaryError::InvalidGraph)) + ": " + verr;
    return false;
  }
  return true;
}

}  // namespace studio
}  // namespace bt
namespace bt {
namespace studio {

bool export_graph_to_xmp_code(const GradeGraph& graph, const std::string& dt_target, bool is_rgb_input,
                              bool allow_lossy, std::string& out_xmp_xml,
                              std::vector<BoundaryWarning>& out_warnings, BoundaryError& out_code,
                              std::string& err) {
  out_code = BoundaryError::Ok;
  out_warnings.clear();
  out_xmp_xml.clear();
  err.clear();

  std::string verr;
  if (!validate_graph(graph, verr)) {
    out_code = BoundaryError::InvalidGraph;
    err = std::string(boundary_error_name(out_code)) + ": " + verr;
    return false;
  }

  const std::vector<std::string> lossy = lossy_constructs(graph);
  if (!lossy.empty() && !allow_lossy) {
    out_code = BoundaryError::LossyExport;
    std::string detail;
    for (size_t i = 0; i < lossy.size(); ++i) {
      if (i) detail += ", ";
      detail += lossy[i];
    }
    err = std::string(boundary_error_name(out_code)) +
          ": the grade graph contains constructs darktable .xmp cannot represent: " + detail +
          " (pass allow_lossy to drop them)";
    for (const auto& item : lossy) {
      BoundaryWarning w;
      w.code = boundary_error_name(BoundaryError::LossyExport);
      w.operation = item;
      w.message = "dropped from export: " + item;
      out_warnings.push_back(std::move(w));
    }
    return false;
  }
  for (const auto& item : lossy) {
    BoundaryWarning w;
    w.code = boundary_error_name(BoundaryError::LossyExport);
    w.operation = item;
    w.message = "dropped from export (allow_lossy): " + item;
    out_warnings.push_back(std::move(w));
  }

  // Build the declarative spec from the exportable subset, then let the codec
  // do the single authoritative .xmp emission (never duplicate that logic).
  GradeGraph exportable = graph;
  exportable.nodes.clear();
  for (const auto& n : graph.nodes) {
    if (n.is_studio_only() || !is_representable_op(n.op)) continue;
    if (!is_multi_instance_op(n.op) && n.instance != 0) continue;
    exportable.nodes.push_back(n);
  }

  std::string spec_json;
  if (!graph_to_edit_json(exportable, spec_json, verr)) {
    out_code = BoundaryError::CompileFailed;
    err = std::string(boundary_error_name(out_code)) + ": " + verr;
    return false;
  }

  PipeState state;
  std::string xmp_xml;
  std::string write_path;
  std::string cerr;
  XmpParseOptions opts;
  opts.unsupported_policy = UnsupportedPolicy::Error;
  if (!compile_edit_json(spec_json, std::string(), nullptr, state, xmp_xml, write_path, cerr, opts)) {
    out_code = BoundaryError::CompileFailed;
    err = std::string(boundary_error_name(out_code)) + ": " + cerr;
    return false;
  }
  // Re-emit with the requested target/document flags so is_rgb_input is honoured.
  out_xmp_xml = emit_darktable_xmp(state, dt_target.empty() ? "5.6" : dt_target, is_rgb_input);
  if (out_xmp_xml.empty()) {
    out_code = BoundaryError::CompileFailed;
    err = std::string(boundary_error_name(out_code)) + ": empty .xmp emitted";
    return false;
  }
  return true;
}

bool export_graph_to_xmp(const GradeGraph& graph, const std::string& dt_target, bool is_rgb_input,
                         bool allow_lossy, std::string& out_xmp_xml,
                         std::vector<BoundaryWarning>& out_warnings, std::string& err) {
  BoundaryError code = BoundaryError::Ok;
  return export_graph_to_xmp_code(graph, dt_target, is_rgb_input, allow_lossy, out_xmp_xml, out_warnings, code,
                                  err);
}

}  // namespace studio
}  // namespace bt
