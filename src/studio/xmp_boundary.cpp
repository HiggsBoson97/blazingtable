// Studio Kernel — .xmp import/export boundary adapter (the only .xmp-aware file).
// grade_graph / edit_ledger / studio_store never include xmp_parser.h/xmp_codec.h.
//
// SINGLE IR (Stage 1): this file owns no op table, no parameter table and no
// lowering table. Everything about "which operations exist", "which parameters
// they take", "which of them accept masks" and "which of them are multi-instance"
// comes from the engine catalog in core/xmp_codec.{h,cpp} (`engine_op_catalog()`),
// i.e. from the exact same table that powers `blazingtable-cli --print-schema`
// and compile_edit_json(). Import goes .xmp -> canonical declarative ops ->
// GradeGraph, export goes GradeGraph -> canonical edit JSON -> compile_edit_json
// -> emit_darktable_xmp, and render lowering goes GradeGraph -> canonical edit
// JSON -> compile_edit_json -> PipeState. There is exactly one author for every
// one of those transformations: the codec.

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
// radians. Both conversions come from the codec (xmp_deg_to_rad /
// xmp_rad_to_deg) so the graph, mask JSON and .xmp blobs share one rounding
// rule and a graph -> .xmp -> graph cycle is an exact fixed point.
float xmp_rad_to_deg(float rad) { return bt::xmp_rad_to_deg(rad); }
float xmp_deg_to_rad(float deg) { return bt::xmp_deg_to_rad(deg); }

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

const GradeParamValue* find_param(const GradeNode& n, const std::string& key) {
  for (const auto& p : n.params) {
    if (p.key == key) return &p;
  }
  return nullptr;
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

bool is_opaque_param_key(const std::string& key) {
  return key == kOpaqueFlag || key == kParamsBlob || key == kBlendopBlob || key == kModVersion;
}

// ---------------------------------------------------------------------------
// Mask lowering (GradeMask <-> ModuleMask). Shapes are sensor space in both.
// ---------------------------------------------------------------------------
// The two enums are ordered differently on purpose (the studio one is part of
// the hashed schema), so kind conversion must be explicit, never a static_cast.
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
    // Re-project the angle onto the .xmp-representable lattice (deg -> rad) so a
    // graph built from mask JSON and a graph imported from .xmp hash identically.
    sh.rotation = xmp_deg_to_rad(xmp_rad_to_deg(s.rotation));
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
    out.parametric.feather = m.blend.feathering_radius;
    out.parametric.blur = m.blend.blur_radius;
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

// ---------------------------------------------------------------------------
// Catalog-driven op classification (no per-op whitelists anywhere in Studio).
// ---------------------------------------------------------------------------
bool is_representable_op(const std::string& op) { return find_engine_op(op) != nullptr; }

bool is_multi_instance_op(const std::string& op) {
  const EngineOpMeta* meta = find_engine_op(op);
  return meta != nullptr && meta->multi_instance;
}

bool is_known_param_key(const std::string& op, const std::string& key) {
  const EngineOpMeta* meta = find_engine_op(op);
  return meta != nullptr && find_engine_op_param(*meta, key) != nullptr;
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

// "points" parameters (AI promptable masks) are stored as flattened x,y,label
// float32 triples in the canonical graph; the codec's contract is a list of
// {x, y, label} objects, so this is the one place that re-nests them.
std::string points_value_json(const std::vector<float>& flat) {
  std::ostringstream os;
  os << "[";
  bool first = true;
  for (size_t i = 0; i + 2 < flat.size() || (i + 2 == flat.size()); i += 3) {
    if (!first) os << ",";
    first = false;
    const float label = (i + 2 < flat.size()) ? flat[i + 2] : 1.0f;
    os << "{\"x\":" << fnum(flat[i]) << ",\"y\":" << fnum(flat[i + 1])
       << ",\"label\":" << static_cast<int32_t>(std::lround(label)) << "}";
    if (i + 3 > flat.size()) break;
  }
  os << "]";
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
    // Always publish darktable's raw channel bitfield: a condition-less
    // parametric mask (blendif == 0) is fully open and gated only by the blend
    // opacity, so the compiler must be able to tell it apart from "no parametric
    // block at all" instead of rejecting the exported mask.
    os << "\"blendif\":" << m.parametric.blendif;
    os << ",\"feather\":" << fnum(m.parametric.feather)
       << ",\"blur\":" << fnum(m.parametric.blur);
    bool first = false;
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

std::string mask_to_json_object(const GradeMask& mask) { return mask_to_json(mask); }

bool mask_from_json_object(const std::string& mask_json, int32_t exif_orientation, GradeMask& out_mask,
                           std::string& err) {
  ModuleMask pm;
  std::vector<DiagnosticIssue> diags;
  if (!parse_mask_json_text(mask_json, exif_orientation, pm, diags)) {
    err = std::string(boundary_error_name(BoundaryError::InvalidGraph)) + ": mask must be a JSON object";
    return false;
  }
  for (const auto& d : diags) {
    if (d.severity == "error") {
      err = std::string(boundary_error_name(BoundaryError::InvalidGraph)) + ": [" + d.code + "] " + d.message;
      return false;
    }
  }
  out_mask = capture_mask(pm);
  return true;
}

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
      if (is_opaque_param_key(p.key)) continue;
      if (!node_is_opaque(n) && !is_known_param_key(n.op, p.key)) lossy.push_back("param:" + id + "/" + p.key);
    }
    // A per-operation AI mask has no darktable blendop field (blendop_params v14
    // only carries drawn shapes / parametric / raster mask references), so it
    // cannot survive a .xmp round-trip. Flag it rather than lose it silently.
    if (n.mask && n.mask->ai.enabled) lossy.push_back("mask_ai:" + id);
  }
  return lossy;
}

// Ops Blazingtable serialises exclusively through its own `blazingtable:*`
// attribute namespace (xmp_codec.cpp `emit_spec` for the ai_* ops). Stock
// darktable has no IOP for them: it will read the file, ignore the attributes
// and render as if the op had never been applied.
bool is_blazingtable_only_op(const std::string& op) {
  return op == "ai_raw_denoise" || op == "ai_denoise" || op == "ai_upscale" || op == "ai_mask";
}

std::vector<std::string> darktable_ignored_constructs(const GradeGraph& graph) {
  std::vector<std::string> out;
  for (const auto& n : graph.nodes) {
    if (!n.enabled) continue;
    if (is_blazingtable_only_op(n.op)) out.push_back("blazingtable_only_op:" + n.op + "#" +
                                                     std::to_string(n.instance));
  }
  return out;
}

std::vector<std::string> opaque_nodes(const GradeGraph& graph) {
  std::vector<std::string> out;
  for (const auto& n : graph.nodes) {
    if (node_is_opaque(n)) out.push_back(n.op + "#" + std::to_string(n.instance));
  }
  return out;
}

std::vector<std::string> opaque_not_executed_nodes(const GradeGraph& graph) {
  std::vector<std::string> out;
  for (const auto& n : graph.nodes) {
    if (!node_is_opaque(n)) continue;
    if (bt::engine_applies_op(n.op)) continue;  // baseline or replayed natively
    out.push_back(n.op + "#" + std::to_string(n.instance));
  }
  return out;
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
    if (n.is_studio_only()) continue;
    // Opaque pass-through rows (darktable modules the op catalog does not
    // parameterize, e.g. `spots`, plus the baseline modules such as `demosaic`)
    // keep travelling verbatim: filtering them on catalog membership would
    // silently drop them from the lowered pipe and from the re-emitted .xmp.
    if (!node_is_opaque(n) && !is_representable_op(n.op)) continue;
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
    const EngineOpMeta* meta = find_engine_op(n.op);
    os << ",\"params\":{";
    bool pfirst = true;
    for (const auto& p : n.params) {
      if (is_opaque_param_key(p.key)) continue;
      if (!pfirst) os << ",";
      pfirst = false;
      os << q(p.key) << ":";
      const EngineParamMeta* pm = meta ? find_engine_op_param(*meta, p.key) : nullptr;
      if (pm != nullptr && pm->type == "points" && p.kind == ParamKind::Float32) {
        os << points_value_json(p.floats);
      } else {
        os << param_value_json(p);
      }
    }
    os << "}";
    if (n.mask) os << ",\"mask\":" << mask_to_json(*n.mask);
    os << "}";
  }
  os << "]}";
  out_json = os.str();
  return true;
}

bool lower_graph_to_pipestate(const GradeGraph& graph, const std::string& base_dir,
                              const std::optional<RawImageInfo>& raw_info_opt, PipeState& out_state,
                              std::string& err) {
  err.clear();
  // Studio-only constructs have no darktable pipe equivalent (never silently
  // dropped on the render path; xmp.export reports them as XMP_LOSSY_EXPORT).
  for (const auto& n : graph.nodes) {
    if (n.op.rfind("studio_", 0) == 0) {
      err = std::string(boundary_error_name(BoundaryError::UnsupportedOp)) + ": '" + n.op + "#" +
            std::to_string(n.instance) + "' is a Studio-only construct with no darktable pipe equivalent";
      return false;
    }
    if (!node_is_opaque(n) && !is_representable_op(n.op)) {
      err = std::string(boundary_error_name(BoundaryError::UnsupportedOp)) + ": operation '" + n.op + "#" +
            std::to_string(n.instance) + "' has no engine lowering";
      return false;
    }
  }
  std::string spec_json;
  if (!graph_to_edit_json(graph, spec_json, err)) return false;

  // The engine compiler is the only author of "canonical ops -> PipeState".
  XmpParseOptions opts;
  opts.unsupported_policy = UnsupportedPolicy::Error;
  opts.base_dir = base_dir;
  PipeState state;
  std::string xmp_xml;
  std::string write_path;
  std::string cerr;
  if (!compile_edit_json(spec_json, base_dir, raw_info_opt ? &*raw_info_opt : nullptr, state, xmp_xml,
                         write_path, cerr, opts)) {
    err = std::string(boundary_error_name(BoundaryError::CompileFailed)) + ": " + cerr;
    return false;
  }
  out_state = std::move(state);
  return true;
}

bool import_xmp_to_graph(const std::string& xmp_path, GradeGraph& out_graph,
                         std::vector<BoundaryWarning>& out_warnings, std::string& err) {
  out_warnings.clear();
  err.clear();
  std::error_code ec;
  if (!std::filesystem::exists(xmp_path, ec)) {
    err = std::string(boundary_error_name(BoundaryError::IoError)) + ": no such file: " + xmp_path;
    return false;
  }

  // The codec owns the whole .xmp -> typed-ops decode (including opaque
  // pass-through entries and coercion warnings); Studio only re-bases the
  // resulting ops onto its immutable GradeNode representation.
  std::vector<DeclarativeOp> ops;
  std::vector<DiagnosticIssue> diags;
  XmpParseOptions opts;
  opts.base_dir = std::filesystem::path(xmp_path).parent_path().string();
  std::string perr;
  if (!dump_xmp_to_edit_ops(xmp_path, ops, diags, perr, opts)) {
    err = std::string(boundary_error_name(BoundaryError::ParseFailed)) + ": " + perr;
    return false;
  }

  GradeGraph graph;
  graph.source.kind = "raw";
  graph.source.exif_orientation = 1;
  for (const auto& d : diags) {
    if (d.severity != "warning" && d.severity != "info") continue;
    BoundaryWarning w;
    if (d.code == "UNSUPPORTED_OP") w.code = "XMP_OPAQUE_PASSTHROUGH";
    // Keep the codec's own diagnostic codes (XMP_PARAMS_UNDECODABLE,
    // XMP_BASELINE_PASSTHROUGH, ...) so callers can act on the exact downgrade
    // instead of seeing every warning collapsed into a generic "coerced".
    else if (!d.code.empty() && d.code.rfind("XMP_", 0) == 0) w.code = d.code;
    else w.code = "XMP_COERCED";
    w.operation = d.operation;
    w.message = d.message;
    out_warnings.push_back(std::move(w));
  }

  for (const auto& dop : ops) {
    GradeNode n;
    n.op = dop.op;
    n.enabled = dop.enabled;
    n.instance = dop.instance;
    n.multi_name = dop.multi_name;
    if (dop.opaque) {
      n.params.push_back(GradeParamValue::boolean_of(kOpaqueFlag, true));
      n.params.push_back(GradeParamValue::i32(kModVersion, dop.modversion));
      n.params.push_back(GradeParamValue::string_of(kParamsBlob, dop.params_blob));
      n.params.push_back(GradeParamValue::string_of(kBlendopBlob, dop.blendop_params_blob));
      graph.nodes.push_back(std::move(n));
      continue;
    }
    for (const auto& [key, p] : dop.params) {
      switch (p.kind) {
        case DeclarativeParam::Kind::Number:
          if (p.nums.size() == 1) {
            n.params.push_back(GradeParamValue::f32(key, p.nums[0]));
          } else if (!p.nums.empty()) {
            n.params.push_back(GradeParamValue::f32(key, p.nums));
          }
          break;
        case DeclarativeParam::Kind::Integer:
          if (p.ints.size() == 1) {
            n.params.push_back(GradeParamValue::i32(key, p.ints[0]));
          } else if (!p.ints.empty()) {
            n.params.push_back(GradeParamValue::i32(key, p.ints));
          }
          break;
        case DeclarativeParam::Kind::Boolean:
          n.params.push_back(GradeParamValue::boolean_of(key, p.boolean));
          break;
        case DeclarativeParam::Kind::String:
          n.params.push_back(GradeParamValue::string_of(key, p.str));
          break;
      }
    }
    if (dop.has_mask) n.mask = capture_mask(dop.mask);
    graph.nodes.push_back(std::move(n));
  }

  out_graph = normalize_graph(std::move(graph));
  std::string verr;
  if (!validate_graph(out_graph, verr)) {
    err = std::string(boundary_error_name(BoundaryError::InvalidGraph)) + ": " + verr;
    return false;
  }
  return true;
}

bool export_graph_to_xmp_code(const GradeGraph& graph, const std::string& dt_target, bool is_rgb_input,
                              bool allow_lossy, std::string& out_xmp_xml,
                              std::vector<BoundaryWarning>& out_warnings, BoundaryError& out_code,
                              std::string& err, bool* out_darktable_lossless,
                              std::vector<std::string>* out_disabled_nodes) {
  out_code = BoundaryError::Ok;
  out_warnings.clear();
  out_xmp_xml.clear();
  err.clear();
  if (out_darktable_lossless) *out_darktable_lossless = true;
  if (out_disabled_nodes) out_disabled_nodes->clear();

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
    // AI-only masks are not just dropped: the consumer row is disabled below so
    // darktable cannot apply it whole-frame. That gets its own, more precise
    // warning instead of a second "dropped" line.
    if (item.rfind("mask_ai:", 0) == 0) continue;
    BoundaryWarning w;
    w.code = boundary_error_name(BoundaryError::LossyExport);
    w.operation = item;
    w.message = "dropped from export (allow_lossy): " + item;
    out_warnings.push_back(std::move(w));
  }

  // Honest reporting: the ai_* ops and their prompts are exported through
  // `blazingtable:*` attributes. Nothing is dropped, so this is NOT an
  // XMP_LOSSY_EXPORT refusal, but stock darktable will silently ignore them.
  const std::vector<std::string> dt_ignored = darktable_ignored_constructs(graph);
  for (const auto& item : dt_ignored) {
    BoundaryWarning w;
    w.code = "DT_IGNORED_BLAZINGTABLE_ONLY";
    w.operation = item;
    w.message = item +
                " is emitted only as a blazingtable:* extension attribute; stock darktable "
                "ignores it (darktable_lossless=false)";
    out_warnings.push_back(std::move(w));
  }
  if (out_darktable_lossless) *out_darktable_lossless = dt_ignored.empty();

  // Build the declarative spec from the exportable subset, then let the codec
  // do the single authoritative .xmp emission (never duplicate that logic).
  GradeGraph exportable = graph;
  exportable.nodes.clear();
  for (const auto& n : graph.nodes) {
    if (n.is_studio_only()) continue;
    if (!node_is_opaque(n) && !is_representable_op(n.op)) continue;
    if (!is_multi_instance_op(n.op) && n.instance != 0) continue;
    GradeNode node = n;
    // An AI-only mask has no darktable blendop representation, and dropping just
    // the mask would leave the module ENABLED and whole-frame in darktable —
    // silently applying the effect everywhere instead of inside the subject.
    // Safe policy: disable the consumer row and say so. (Only reachable with
    // allow_lossy, which the caller must opt into explicitly.)
    if (node.mask && node.mask->ai.enabled) {
      const std::string id = node.op + "#" + std::to_string(node.instance);
      node.mask->ai = GradeAiMask{};
      if (!(node.mask->enabled || !node.mask->shapes.empty() || node.mask->parametric.enabled ||
            node.mask->raster.enabled)) {
        node.mask = std::nullopt;
      }
      node.enabled = false;
      if (out_disabled_nodes) out_disabled_nodes->push_back(id);
      BoundaryWarning w;
      w.code = boundary_error_name(BoundaryError::LossyExport);
      w.operation = "mask_ai:" + id;
      w.message = id +
                  " disabled in the exported .xmp: its AI mask cannot be represented by "
                  "darktable's blendop, and leaving the row enabled would apply the module "
                  "to the whole frame";
      out_warnings.push_back(std::move(w));
    }
    exportable.nodes.push_back(std::move(node));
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
                                  err, nullptr, nullptr);
}

}  // namespace studio
}  // namespace bt
