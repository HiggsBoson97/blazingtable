#include "core/module_catalog_internal.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <iomanip>
#include <limits>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <vector>

namespace bt {
namespace mc_detail {

/// IEEE-754 finiteness predicates.
///
/// This translation unit is compiled with -ffast-math, which enables
/// -ffinite-math-only: the compiler may then assume that no NaN/Inf can ever reach
/// any operation and folds std::isfinite()/std::isnan() to constants. It is even
/// aggressive enough to constant-fold a plain integer bit test, because the value it
/// reads is assumed finite. Both effects silently disabled every non-finite guard in
/// this codec: a `1e100` JSON literal became +Inf inside PipeState and was then
/// printed verbatim as the non-JSON token `inf`, so `--dump-grade-json` emitted
/// documents that no JSON parser accepts. Forcing the value through a volatile
/// round-trip makes the read opaque to the optimizer, so the bit pattern that is
/// actually stored is the one tested. This is the only reliable finiteness test
/// available in a -ffast-math translation unit.

uint32_t fp_bits(float v) {
  volatile float opaque = v;  // defeat -ffinite-math-only value propagation
  const uint32_t b = [](float f) { uint32_t t = 0; std::memcpy(&t, &f, sizeof(t)); return t; }(opaque);
  return b;
}

uint64_t fp_bits(double v) {
  volatile double opaque = v;  // defeat -ffinite-math-only value propagation
  const uint64_t b = [](double d) { uint64_t t = 0; std::memcpy(&t, &d, sizeof(t)); return t; }(opaque);
  return b;
}
/// Exponent all ones => Inf or NaN.

bool fp_bits_finite(float v) { return ((fp_bits(v) >> 23) & 0xFFu) != 0xFFu; }

bool fp_bits_finite(double v) { return ((fp_bits(v) >> 52) & 0x7FFull) != 0x7FFull; }

bool fp_bits_nan(double v) {
  const uint64_t b = fp_bits(v);
  return ((b >> 52) & 0x7FFull) == 0x7FFull && (b & 0x000FFFFFFFFFFFFFull) != 0;
}
/// Canonical JSON number emission.
///
/// JSON (RFC 8259) has no representation for Inf or NaN, so a non-finite float in
/// PipeState would produce a canonical dump that no JSON parser accepts. Every
/// scalar emitted by the codec goes through finite_or(), and a non-finite value is
/// reported loudly instead of being smuggled into the output.

bool g_emit_nonfinite_seen = false;
std::string g_emit_nonfinite_detail;

void note_nonfinite_emit(const char* what, double v) {
  g_emit_nonfinite_seen = true;
  if (g_emit_nonfinite_detail.empty()) {
    g_emit_nonfinite_detail = std::string(what) + "=" + (fp_bits_nan(v) ? "NaN" : "Infinity");
  }
}

float finite_or(float v, const char* what) {
  if (fp_bits_finite(v)) return v;
  note_nonfinite_emit(what, double(v));
  return 0.0f;
}

void emit_json_number(std::ostringstream& os, float v, const char* what) {
  os << finite_or(v, what);
}

void emit_json_number(std::ostringstream& os, int64_t v) { os << v; }

const char* blend_mode_name(uint32_t bm) {
  switch (bm) {
    case 9: return "multiply";
    case 19: return "luminance";
    case 20: return "chroma";
    default: return "normal";
  }
}

const char* mask_shape_op_name(uint32_t state) {
  if (state & MASK_STATE_INTERSECTION) return "intersect";
  if (state & MASK_STATE_DIFFERENCE) return "difference";
  return "union";
}
/// Single shared mask contract: every mask-capable operation emits (dump) and
/// parses (compile) exactly this structure, so a mask can never be silently lost
/// between a direct render, a canonical dump and a recompile from that dump.

void emit_mask_json(std::ostringstream& os, const ModuleMask& m) {
  os << "{";
  os << "\"enabled\":" << (m.enabled ? "true" : "false");
  os << ",\"opacity\":";
  emit_json_number(os, m.blend.opacity, "mask.opacity");
  os << ",\"invert\":" << (m.invert ? "true" : "false");
  os << ",\"space\":\"" << json_escape(m.space.empty() ? "upright" : m.space) << "\"";
  os << ",\"combine\":\"" << (((m.blend.mask_combine & 2u) != 0u) ? "inclusive" : "exclusive") << "\"";
  os << ",\"blend_mode\":\"" << blend_mode_name(m.blend.blend_mode) << "\"";

  if (!m.shapes.empty()) {
    os << ",\"shapes\":[";
    for (size_t i = 0; i < m.shapes.size(); ++i) {
      if (i) os << ",";
      const auto& s = m.shapes[i];
      const char* kind = "ellipse";
      if (s.kind == MaskShapeKind::Circle) kind = "circle";
      else if (s.kind == MaskShapeKind::Gradient) kind = "gradient";
      else if (s.kind == MaskShapeKind::Path) kind = "path";
      else if (s.kind == MaskShapeKind::Brush) kind = "brush";
      os << "{\"type\":\"" << kind << "\""
         << ",\"cx\":";
      emit_json_number(os, s.cx, "mask.shape.cx");
      os << ",\"cy\":";
      emit_json_number(os, s.cy, "mask.shape.cy");
      os << ",\"rx\":";
      emit_json_number(os, s.rx, "mask.shape.rx");
      os << ",\"ry\":";
      emit_json_number(os, s.ry, "mask.shape.ry");
      if (s.kind == MaskShapeKind::Brush) {
        os << ",\"width\":";
        emit_json_number(os, s.rx * 2.0f, "mask.shape.width");
      }
      os << ",\"rotation_deg\":";
      emit_json_number(os, rad_to_deg(s.rotation), "mask.shape.rotation_deg");
      os << ",\"feather\":";
      emit_json_number(os, s.feather, "mask.shape.feather");
      os << ",\"opacity\":";
      emit_json_number(os, (s.opacity > 0.0f) ? s.opacity : 1.0f, "mask.shape.opacity");
      os << ",\"invert\":" << (s.invert ? "true" : "false")
         << ",\"op\":\"" << mask_shape_op_name(s.state) << "\"";
      if (s.points.size() >= 2) {
        os << ",\"points\":[";
        for (size_t p = 0; p + 1 < s.points.size(); p += 2) {
          if (p) os << ",";
          os << "[";
          emit_json_number(os, s.points[p], "mask.shape.points");
          os << ",";
          emit_json_number(os, s.points[p + 1], "mask.shape.points");
          os << "]";
        }
        os << "]";
      }
      os << "}";
    }
    os << "]";
  }
  if (m.blend.mask_mode & 4u) {
    /// Full parametric state (per-channel min/low/high/max + boost) round-trips;
    /// the compile side accepts either these channel objects or the raw bitfield.
    os << ",\"parametric\":{\"blendif\":" << m.blend.blendif
       << ",\"feather\":";
    emit_json_number(os, m.blend.feathering_radius, "mask.parametric.feather");
    os << ",\"blur\":";
    emit_json_number(os, m.blend.blur_radius, "mask.parametric.blur");
    static const char* const kChanNames[15] = {"gray", "red", "green", "blue", "gray", "red", "green",
                                              "blue", "Jz", "Cz", "hz", "Jz", "Cz", "hz", nullptr};
    std::set<std::string> emitted;
    for (int c = 0; c < 15; ++c) {
      if (!(m.blend.blendif & (1u << c)) || kChanNames[c] == nullptr) continue;
      if (!emitted.insert(kChanNames[c]).second) continue;
      os << ",\"" << kChanNames[c] << "\":{\"min\":";
      emit_json_number(os, m.blend.blendif_parameters[c * 4 + 0], "mask.parametric.min");
      os << ",\"low\":";
      emit_json_number(os, m.blend.blendif_parameters[c * 4 + 1], "mask.parametric.low");
      os << ",\"high\":";
      emit_json_number(os, m.blend.blendif_parameters[c * 4 + 2], "mask.parametric.high");
      os << ",\"max\":";
      emit_json_number(os, m.blend.blendif_parameters[c * 4 + 3], "mask.parametric.max");
      os << ",\"boost\":";
      emit_json_number(os, m.blend.blendif_boost_factors[c], "mask.parametric.boost");
      os << "}";
    }
    os << "}";
  }
  if (m.blend.mask_mode & 8u) {
    os << ",\"raster\":{\"source\":\"" << json_escape(m.blend.raster_mask_source)
       << "\",\"instance\":" << m.blend.raster_mask_instance
       << ",\"id\":" << m.blend.raster_mask_id
       << ",\"invert\":" << (m.blend.raster_mask_invert ? "true" : "false") << "}";
  }
  if (m.ai.enabled) {
    os << ",\"ai\":{\"mode\":\"" << json_escape(m.ai.mode) << "\"";
    if (!m.ai.prompt.empty()) {
      os << ",\"prompt\":\"" << json_escape(m.ai.prompt) << "\"";
    }
    os << ",\"feather\":";
    emit_json_number(os, m.ai.feather, "mask.ai.feather");
    os << ",\"invert\":" << (m.ai.invert ? "true" : "false");
    if (!m.ai.points.empty()) {
      os << ",\"points\":[";
      for (size_t i = 0; i < m.ai.points.size(); ++i) {
        if (i) os << ",";
        os << "{\"x\":";
        emit_json_number(os, m.ai.points[i].x, "mask.ai.points.x");
        os << ",\"y\":";
        emit_json_number(os, m.ai.points[i].y, "mask.ai.points.y");
        os << ",\"label\":" << m.ai.points[i].label << "}";
      }
      os << "]";
    }
    if (m.ai.has_box) {
      os << ",\"box\":[";
      for (int i = 0; i < 4; ++i) {
        if (i) os << ",";
        emit_json_number(os, m.ai.box[i], "mask.ai.box");
      }
      os << "]";
    }
    os << "}";
  }
  os << "}";
}
/// True when the operation carries mask or non-identity blend state worth serializing.

bool mask_is_meaningful(const ModuleMask& m) {
  const bool non_identity_blend =
      m.has_blend && (m.blend.opacity < 99.99f || m.blend.blend_mode != 24u || (m.blend.mask_mode & 0x0Fu) != 0u);
  return m.enabled || non_identity_blend || !m.shapes.empty() || m.parametric.enabled ||
         m.ai.enabled || (m.blend.mask_mode & 0x0Eu) != 0u;
}

/// Canonical mask JSON -> ModuleMask coercion; validation runs first so an invalid
/// mask is reported once and never half-applied.
void parse_json_mask(const JsonVal& jmask,
                     int32_t exif_orient,
                     ModuleMask& out,
                     std::vector<DiagnosticIssue>& diags,
                     const std::string& ptr,
                     bool transform_to_sensor,
                     const std::string& op,
                     int32_t inst) {
  if (!validate_mask_json_impl(jmask, diags, ptr, op, inst)) return;
  if (!jmask.get_b("enabled", true)) {
    out.enabled = false;
    return;
  }
  out.has_blend = true;
  out.enabled = true;
  auto& bp = out.blend;
  bp.opacity = jmask.get_f("opacity", 100.0f);
  out.opacity = std::clamp(bp.opacity / 100.0f, 0.0f, 1.0f);
  bool inv_out = jmask.get_b("invert", false);
  out.invert = inv_out;
  bp.mask_combine = inv_out ? 1u : 0u;
  if (jmask.get_s("combine", "exclusive") == "inclusive") bp.mask_combine |= 2u;

  std::string bm = jmask.get_s("blend_mode", "normal");
  if (bm == "multiply") bp.blend_mode = 9;
  else if (bm == "luminance" || bm == "lightness") bp.blend_mode = 19;
  else if (bm == "chroma") bp.blend_mode = 20;
  else bp.blend_mode = 24;  // DEVELOP_BLEND_NORMAL2

  const std::string space = jmask.get_s("space", "upright");
  const bool upright = (space != "sensor");
  const bool do_rotate = transform_to_sensor && upright;
  out.space = transform_to_sensor ? std::string("sensor") : space;

  /// Drawn shapes
  if (const auto* shapes = jmask.get("shapes"); shapes && shapes->is_arr() && !shapes->arr.empty()) {
    bp.mask_mode |= 3u;  // DEVELOP_MASK_ENABLED | DEVELOP_MASK_MASK
    for (size_t i = 0; i < shapes->arr.size(); ++i) {
      const auto& js = shapes->arr[i];
      if (!js.is_obj()) continue;
      MaskShape s;
      std::string kind = js.get_s("type", "ellipse");
      if (kind == "circle") s.kind = MaskShapeKind::Circle;
      else if (kind == "gradient") s.kind = MaskShapeKind::Gradient;
      else if (kind == "path") s.kind = MaskShapeKind::Path;
      else if (kind == "brush") s.kind = MaskShapeKind::Brush;
      else s.kind = MaskShapeKind::Ellipse;

      float x = js.get_f("cx", 0.5f);
      float y = js.get_f("cy", 0.5f);
      float rx = 0.25f;
      float ry = 0.25f;
      if (s.kind == MaskShapeKind::Brush) {
        float half_w = kDefaultBrushHalfWidth;
        if (js.get("width") != nullptr) {
          half_w = js.get_f("width", kDefaultBrushHalfWidth * 2.0f) * 0.5f;
        } else if (js.get("rx") != nullptr) {
          half_w = js.get_f("rx", kDefaultBrushHalfWidth);
        } else if (js.get("radius") != nullptr) {
          half_w = js.get_f("radius", kDefaultBrushHalfWidth);
        }
        rx = std::max(0.002f, half_w);
        ry = rx;
      } else {
        rx = js.get_f("rx", js.get_f("radius", 0.25f));
        ry = js.get_f("ry", rx);
      }
      float deg = js.get_f("rotation_deg", 0.0f);
      if (do_rotate && exif_orient != 1) {
        upright_to_sensor_point(x, y, exif_orient, s.cx, s.cy);
        if (exif_orient == 6 || exif_orient == 8) std::swap(rx, ry);
        deg = upright_to_sensor_angle_deg(deg, exif_orient);
      } else {
        s.cx = x;
        s.cy = y;
      }
      s.rx = std::max(0.002f, rx);
      s.ry = std::max(0.002f, ry);
      s.rotation = deg_to_rad(deg);
      /// Defaults match what a legacy sidecar reconstructs, but
      /// an authored value is preserved exactly: the .btgrade writer stores the
      /// full shape in `blazingtable:shape_params` next to the standard mask blob.
      const float feather_default = (s.kind == MaskShapeKind::Path || s.kind == MaskShapeKind::Brush)
                                        ? 0.04f : 0.08f;
      s.feather = std::clamp(js.get_f("feather", feather_default), 0.0f, 1.0f);
      s.opacity = std::clamp(js.get_f("opacity", 1.0f), 0.0f, 1.0f);
      s.invert = js.get_b("invert", false);
      std::string op_mode = js.get_s("op", "union");
      s.state = MASK_STATE_USE | MASK_STATE_SHOW;
      if (op_mode == "intersect" || op_mode == "intersection") s.state |= MASK_STATE_INTERSECTION;
      else if (op_mode == "diff" || op_mode == "difference") s.state |= MASK_STATE_DIFFERENCE;
      else s.state |= MASK_STATE_UNION;
      if (s.invert) s.state |= MASK_STATE_INVERSE;

      if (const auto* pts = js.get("points"); pts && pts->is_arr()) {
        for (const auto& pt : pts->arr) {
          float px = 0.0f, py = 0.0f;
          bool has_pt = false;
          if (pt.is_arr() && pt.arr.size() >= 2 && pt.arr[0].is_num() && pt.arr[1].is_num()) {
            px = float(pt.arr[0].num);
            py = float(pt.arr[1].num);
            has_pt = true;
          } else if (pt.is_obj() && pt.get("x") && pt.get("x")->is_num() &&
                     pt.get("y") && pt.get("y")->is_num()) {
            px = float(pt.get("x")->num);
            py = float(pt.get("y")->num);
            has_pt = true;
          }
          if (has_pt) {
            float sx = px, sy = py;
            if (do_rotate && exif_orient != 1) upright_to_sensor_point(px, py, exif_orient, sx, sy);
            s.points.push_back(sx);
            s.points.push_back(sy);
          }
        }
      }
      out.shapes.push_back(std::move(s));
    }
  }

  /// Parametric mask (Jz / Cz / hz / gray / R / G / B)
  if (const auto* param = jmask.get("parametric"); param && param->is_obj()) {
    bp.mask_mode |= 5u;  // DEVELOP_MASK_ENABLED | DEVELOP_MASK_CONDITIONAL
    out.parametric.enabled = true;
    const JsonVal* raw_bf = param->get("blendif");
    if (raw_bf && raw_bf->is_num()) bp.blendif |= uint32_t(static_cast<uint32_t>(int64_t(raw_bf->num)));
    bp.feathering_radius = std::clamp(param->get_f("feathering_radius",
                                                   param->get_f("feather", bp.feathering_radius)),
                                      0.0f, 1000.0f);
    bp.blur_radius = std::clamp(param->get_f("blur_radius", param->get_f("blur", bp.blur_radius)),
                                0.0f, 1000.0f);
    auto load_chan = [&](const char* key, int ch_idx) {
      const auto* jc = param->get(key);
      if (!jc || !jc->is_obj()) return;
      bp.blendif |= (1u << 31) | (1u << ch_idx);
      bp.blendif_parameters[ch_idx * 4 + 0] = jc->get_f("min", 0.0f);
      bp.blendif_parameters[ch_idx * 4 + 1] = jc->get_f("low", 0.0f);
      bp.blendif_parameters[ch_idx * 4 + 2] = jc->get_f("high", 1.0f);
      bp.blendif_parameters[ch_idx * 4 + 3] = jc->get_f("max", 1.0f);
      bp.blendif_boost_factors[ch_idx] = jc->get_f("boost", 0.0f);
    };
    load_chan("gray", 0);
    load_chan("red", 1);
    load_chan("green", 2);
    load_chan("blue", 3);
    load_chan("Jz", 8);
    load_chan("Cz", 9);
    load_chan("hz", 10);
  }

  /// Raster mask reference
  if (const auto* rast = jmask.get("raster"); rast && rast->is_obj()) {
    bp.mask_mode |= 9u;  // DEVELOP_MASK_ENABLED | DEVELOP_MASK_RASTER
    bp.raster_mask_source = rast->get_s("source", "rasterfile");
    bp.raster_mask_instance = rast->get_i("instance", 0);
    bp.raster_mask_id = rast->get_i("id", 0);
    bp.raster_mask_invert = rast->get_b("invert", false);
  }

  /// v0.9.0 Native CoreML SAM 3.1 + BiRefNet v2 AI mask
  if (const auto* ai = jmask.get("ai"); ai && ai->is_obj()) {
    out.ai.enabled = true;
    out.ai.mode = ai->get_s("mode", "subject");
    out.ai.prompt = ai->get_s("prompt", "");
    out.ai.feather = std::clamp(ai->get_f("feather", 0.02f), 0.002f, 0.5f);
    out.ai.invert = ai->get_b("invert", false);
    out.ai.export_png_path = ai->get_s("export_png", "");
    out.ai.export_overlay_path = ai->get_s("export_overlay", "");
    if (const auto* pts = ai->get("points"); pts && pts->is_arr()) {
      for (const auto& pt : pts->arr) {
        if (!pt.is_obj()) continue;
        out.ai.points.push_back({pt.get_f("x", 0.5f), pt.get_f("y", 0.5f), pt.get_i("label", 1)});
      }
    }
    if (const auto* bx = ai->get("box"); bx && bx->is_arr() && bx->arr.size() == 4) {
      out.ai.has_box = true;
      for (int i = 0; i < 4; ++i) out.ai.box[i] = float(bx->arr[i].num);
    }
  }

  if (bp.mask_mode == 0 && bp.opacity < 99.99f) {
    bp.mask_mode = 1u;  // uniform opacity blend
  }
}

void emit_retouch_spots_json(std::ostringstream& os, const std::vector<RetouchSpot>& spots) {
  os << "[";
  for (size_t i = 0; i < spots.size(); ++i) {
    const RetouchSpot& s = spots[i];
    if (i) os << ",";
    os << "{\"kind\":\"" << json_escape(s.kind) << "\",\"x\":";
    emit_json_number(os, s.x, "retouch.spots.x");
    os << ",\"y\":";
    emit_json_number(os, s.y, "retouch.spots.y");
    os << ",\"src_x\":";
    emit_json_number(os, s.src_x, "retouch.spots.src_x");
    os << ",\"src_y\":";
    emit_json_number(os, s.src_y, "retouch.spots.src_y");
    os << ",\"radius\":";
    emit_json_number(os, s.radius, "retouch.spots.radius");
    os << ",\"feather\":";
    emit_json_number(os, s.feather, "retouch.spots.feather");
    os << ",\"opacity\":";
    emit_json_number(os, s.opacity, "retouch.spots.opacity");
    os << ",\"space\":\"" << json_escape(s.space) << "\"}";
  }
  os << "]";
}

int64_t canonical_enum(const ParamSpec& p, int64_t v) {
  if (p.values.empty() || std::find(p.values.begin(), p.values.end(), int(v)) != p.values.end()) return v;
  return int64_t(p.def);
}

void emit_param_value(std::ostringstream& os, const ParamSpec& p, const void* src, int idx) {
  switch (p.kind) {
    case ParamKind::Float: emit_json_number(os, static_cast<const float*>(src)[idx], p.key); break;
    case ParamKind::Int: emit_json_number(os, canonical_enum(p, static_cast<const int32_t*>(src)[idx])); break;
    case ParamKind::UInt: emit_json_number(os, canonical_enum(p, static_cast<const uint32_t*>(src)[idx])); break;
    case ParamKind::Bool: os << (static_cast<const bool*>(src)[idx] ? "true" : "false"); break;
    case ParamKind::String: os << "\"" << json_escape(*static_cast<const std::string*>(src)) << "\""; break;
    case ParamKind::Points: break;
    case ParamKind::RetouchSpots: break;
  }
}

void emit_mask_for(std::ostringstream& os, const OpSpec& spec, PipeState& st) {
  if (!spec.mask) return;
  const ModuleMask& m = *spec.mask(st);
  if (!mask_is_meaningful(m)) return;
  os << ",\"mask\":";
  emit_mask_json(os, m);
}
/// Emits the `"params":{...}` fragment of an OpSpec exactly once, so every
/// hand-written multi-instance emitter (exposure, colorbalancergb, toneequal) is
/// guaranteed to publish the same contract as the generic single-instance path.
/// `include_native_only` is false for every *rendered* surface (agent params), and
/// true for the `.btgrade`/canonical dump writer so carried struct fields reach the
/// document (and the GradeGraph) and can be re-packaged byte-for-byte. The op
/// catalog publishes carried keys too, but always with `"effect":"carried"` so no
/// reader mistakes them for a pixel-changing knob.

void emit_spec_params(std::ostringstream& os, const OpSpec& spec, PipeState& st,
                      bool include_native_only) {
  os << "\"params\":{";
  bool first = true;
  for (const auto& p : spec.params) {
    if (!p.at) continue;
    if (p.native_only && !include_native_only) continue;
    os << (first ? "" : ",") << "\"" << p.key << "\":";
    first = false;
    const void* src = p.at(st);
    /// P18 Track A — structured retouch spot array.
    if (p.kind == ParamKind::RetouchSpots) {
      emit_retouch_spots_json(os, *static_cast<const std::vector<RetouchSpot>*>(src));
      continue;
    }
    if (p.count > 1) {
      os << "[";
      for (int k = 0; k < p.count; ++k) {
        if (k) os << ",";
        emit_param_value(os, p, src, k);
      }
      os << "]";
    } else {
      emit_param_value(os, p, src, 0);
    }
  }
  os << "}";
}

void emit_op_spec_json(std::ostringstream& os, const OpSpec& spec, PipeState& st,
                       bool include_native_only) {
  os << "    {\"op\":\"" << spec.op << "\",\"enabled\":true,";
  emit_spec_params(os, spec, st, include_native_only);
  emit_mask_for(os, spec, st);
  os << "}";
}

}  // namespace mc_detail

using namespace mc_detail;

std::string emit_mask_json_text(const ModuleMask& mask) {
  std::ostringstream os;
  os << std::setprecision(std::numeric_limits<float>::max_digits10);
  emit_mask_json(os, mask);
  return os.str();
}

std::string json_escape(const std::string& s) {
  std::string out;
  out.reserve(s.size() + 4);
  for (unsigned char c : s) {
    switch (c) {
      case '"': out += "\\\""; break;
      case '\\': out += "\\\\"; break;
      case '\b': out += "\\b"; break;
      case '\f': out += "\\f"; break;
      case '\n': out += "\\n"; break;
      case '\r': out += "\\r"; break;
      case '\t': out += "\\t"; break;
      default:
        if (c < 0x20) {
          char buf[8];
          std::snprintf(buf, sizeof(buf), "\\u%04x", c);
          out += buf;
        } else {
          out.push_back(char(c));
        }
    }
  }
  return out;
}

}  // namespace bt
