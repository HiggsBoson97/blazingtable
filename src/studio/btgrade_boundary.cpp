// Studio Kernel — native `.btgrade` sidecar boundary.
//
// This is the ONLY file in src/studio/ allowed to know the `.btgrade` document
// layout. grade_graph / edit_ledger / studio_store never include the codec, so
// document-format quirks cannot leak into the Studio core.
//
//   import_btgrade_to_graph()   .btgrade -> GradeGraph
//   export_graph_to_btgrade()   GradeGraph -> .btgrade (a loss-free document,
//                               because every node is a catalog operation)
//   lower_graph_to_pipestate()  GradeGraph -> PipeState, byte-identical to
//                               `lower_edit_spec()` for every supported op.
//
// SINGLE IR: this file owns no op table, no parameter table and no lowering
// table. Everything about "which operations exist", "which parameters they
// take", "which of them accept masks" and "which of them are multi-instance"
// comes from the engine catalog in core/module_catalog.{h,cpp}.

#include "studio/btgrade_boundary.h"

#include "core/btgrade_codec.h"
#include "core/json.h"
#include "core/module_catalog.h"

#include <algorithm>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <sstream>

namespace bt {
namespace studio {

const char* boundary_error_name(BoundaryError e) {
  switch (e) {
    case BoundaryError::Ok: return "OK";
    case BoundaryError::IoError: return "GRADE_IO_ERROR";
    case BoundaryError::ParseFailed: return "GRADE_PARSE_FAILED";
    case BoundaryError::CompileFailed: return "GRADE_COMPILE_FAILED";
    case BoundaryError::UnsupportedConstruct: return "GRADE_UNSUPPORTED_CONSTRUCT";
    case BoundaryError::UnsupportedOp: return "GRADE_UNSUPPORTED_OP";
    case BoundaryError::InvalidGraph: return "INVALID_GRAPH";
  }
  return "GRADE_UNKNOWN";
}

namespace {

// The mask contract authors drawn-shape angles in DEGREES (float32) while the
// grade graph keeps radians. Both conversions come from the catalog so the
// graph, the mask JSON and the .btgrade sidecar share one rounding rule and a
// graph -> .btgrade -> graph cycle is an exact fixed point.
float rad_to_deg(float rad) { return bt::rad_to_deg(rad); }
float deg_to_rad(float deg) { return bt::deg_to_rad(deg); }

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
  out.space = m.space.empty() ? "upright" : m.space;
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
    // Re-project the angle onto the representable lattice (deg -> rad) so a graph
    // built from mask JSON and a graph loaded from .btgrade hash identically.
    sh.rotation = deg_to_rad(rad_to_deg(s.rotation));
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
    out.ai.prompt = m.ai.prompt;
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
  os << ",\"space\":" << q(m.space.empty() ? "upright" : m.space);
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
         << ",\"rotation_deg\":" << fnum(rad_to_deg(s.rotation))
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
    // Always publish the raw channel bitfield: a condition-less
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
    os << ",\"ai\":{\"mode\":" << q(m.ai.mode);
    if (!m.ai.prompt.empty()) {
      os << ",\"prompt\":" << q(m.ai.prompt);
    }
    os << ",\"feather\":" << fnum(m.ai.feather)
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

bool graph_to_edit_json(const GradeGraph& graph, std::string& out_json, std::string& err) {
  if (!validate_graph(graph, err)) {
    err = std::string(boundary_error_name(BoundaryError::InvalidGraph)) + ": " + err;
    return false;
  }
  std::ostringstream os;
  os << "{\"exif_orientation\":" << graph.source.exif_orientation;
  os << ",\"ops\":[";
  bool first = true;
  for (const auto& n : graph.nodes) {
    if (n.is_studio_only()) continue;
    if (!is_representable_op(n.op)) continue;
    if (!first) os << ",";
    first = false;
    os << "{\"op\":" << q(n.op) << ",\"enabled\":" << (n.enabled ? "true" : "false");
    os << ",\"instance\":" << n.instance << ",\"multi_name\":" << q(n.multi_name);
    const EngineOpMeta* meta = find_engine_op(n.op);
    os << ",\"params\":{";
    bool pfirst = true;
    // Canonical order: the same order the hash encoder writes, so a document
    // re-imported from a sorted param map re-exports byte-identically.
    for (const GradeParamValue* pp : canonical_params(n)) {
      const GradeParamValue& p = *pp;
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
  // Studio-only constructs have no engine pipe equivalent (never silently
  // dropped on the render path; grade.export reports them as
  // GRADE_UNSUPPORTED_CONSTRUCT).
  for (const auto& n : graph.nodes) {
    if (n.op.rfind("studio_", 0) == 0) {
      err = std::string(boundary_error_name(BoundaryError::UnsupportedConstruct)) + ": '" + n.op + "#" +
            std::to_string(n.instance) + "' is a Studio-only construct with no engine pipe equivalent";
      return false;
    }
    if (!is_representable_op(n.op)) {
      err = std::string(boundary_error_name(BoundaryError::UnsupportedOp)) + ": operation '" + n.op + "#" +
            std::to_string(n.instance) + "' has no engine lowering";
      return false;
    }
  }
  std::string spec_json;
  if (!graph_to_edit_json(graph, spec_json, err)) return false;

  // The module catalog is the only author of "canonical ops -> PipeState".
  (void)base_dir;
  PipeState state;
  std::string cerr;
  if (!lower_edit_spec(spec_json, raw_info_opt ? &*raw_info_opt : nullptr, state, cerr)) {
    err = std::string(boundary_error_name(BoundaryError::CompileFailed)) + ": " + cerr;
    return false;
  }
  out_state = std::move(state);
  return true;
}


// ---------------------------------------------------------------------------
// Graph <-> `.btgrade` document.
// ---------------------------------------------------------------------------
namespace {

std::string ops_array_text(const std::string& edit_json) {
  const size_t at = edit_json.find("\"ops\":[");
  if (at == std::string::npos) return "[]";
  const size_t begin = at + 7;
  const size_t end = edit_json.rfind(']');
  if (end == std::string::npos || end < begin) return "[]";
  return edit_json.substr(begin, end - begin);
}

}  // namespace

bool import_btgrade_text(const std::string& json_text, GradeGraph& out_graph,
                         std::vector<BoundaryWarning>& out_warnings, std::string& err,
                         BtGradeMeta* out_meta) {
  out_warnings.clear();
  err.clear();
  JsonVal root;
  JsonParser parser(json_text);
  std::string perr;
  if (!parser.parse(root, perr) || !root.is_obj()) {
    err = std::string(boundary_error_name(BoundaryError::ParseFailed)) + ": " +
          (perr.empty() ? "document root must be an object" : perr);
    return false;
  }
  const std::string format = root.get_s("format", "");
  if (format != kBtGradeFormat) {
    err = std::string(boundary_error_name(BoundaryError::ParseFailed)) + ": expected format '" +
          kBtGradeFormat + "', got '" + format + "'";
    return false;
  }
  const int32_t version = root.get_i("version", 0);
  if (version != kBtGradeVersion) {
    err = std::string(boundary_error_name(BoundaryError::ParseFailed)) +
          ": unsupported .btgrade version " + std::to_string(version);
    return false;
  }
  const int32_t orient = root.get_i("exif_orientation", 1);
  const JsonVal* ops = root.get("ops");
  if (ops == nullptr || !ops->is_arr()) {
    err = std::string(boundary_error_name(BoundaryError::ParseFailed)) + ": document has no 'ops' array";
    return false;
  }

  std::vector<DeclarativeOp> decl_ops;
  std::vector<DiagnosticIssue> diags;
  std::string derr;
  if (!parse_ops_to_declarative(*ops, orient, decl_ops, diags, derr)) {
    err = std::string(boundary_error_name(BoundaryError::ParseFailed)) + ": " + derr;
    return false;
  }
  for (const auto& d : diags) {
    if (d.severity != "warning" && d.severity != "info") continue;
    BoundaryWarning w;
    w.code = d.code.empty() ? "GRADE_COERCED" : d.code;
    w.operation = d.operation;
    w.message = d.message;
    out_warnings.push_back(std::move(w));
  }

  GradeGraph graph;
  graph.source.kind = "raw";
  graph.source.exif_orientation = orient;
  if (const JsonVal* src = root.get("source"); src && src->is_obj()) {
    const std::string kind = src->get_s("kind", "");
    if (kind == "raw" || kind == "rgb") graph.source.kind = kind;
    graph.source.identity = src->get_s("sha256", "");
    graph.source.width = uint32_t(src->get_i("width", 0));
    graph.source.height = uint32_t(src->get_i("height", 0));
    graph.source.camera_make = src->get_s("camera_make", "");
    graph.source.camera_model = src->get_s("camera_model", "");
    if (const JsonVal* mat = src->get("cam_to_rec2020"); mat && mat->is_arr() && mat->arr.size() >= 9) {
      for (size_t i = 0; i < 9; ++i) {
        graph.source.cam_to_rec2020[i] = mat->arr[i].is_num() ? float(mat->arr[i].num) : 0.0f;
      }
    }
  }
  for (const auto& dop : decl_ops) {
    GradeNode n;
    n.op = dop.op;
    n.enabled = dop.enabled;
    n.instance = dop.instance;
    n.multi_name = dop.multi_name;
    for (const auto& [key, p] : dop.params) {
      switch (p.kind) {
        case DeclarativeParam::Kind::Number:
          if (p.nums.size() == 1) n.params.push_back(GradeParamValue::f32(key, p.nums[0]));
          else if (!p.nums.empty()) n.params.push_back(GradeParamValue::f32(key, p.nums));
          break;
        case DeclarativeParam::Kind::Integer:
          if (p.ints.size() == 1) n.params.push_back(GradeParamValue::i32(key, p.ints[0]));
          else if (!p.ints.empty()) n.params.push_back(GradeParamValue::i32(key, p.ints));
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
  if (out_meta != nullptr) {
    BtGradeMeta m;
    m.version = version;
    m.exif_orientation = orient;
    if (const JsonVal* src = root.get("source"); src && src->is_obj()) {
      m.source_kind = src->get_s("kind", m.source_kind);
      m.source_sha256 = src->get_s("sha256", "");
      m.source_path_hint = src->get_s("path_hint", "");
      m.source_backend = src->get_s("backend", "");
      m.source_width = uint32_t(src->get_i("width", 0));
      m.source_height = uint32_t(src->get_i("height", 0));
      m.source_camera_make = src->get_s("camera_make", "");
      m.source_camera_model = src->get_s("camera_model", "");
      if (const JsonVal* mat = src->get("cam_to_rec2020"); mat && mat->is_arr() && mat->arr.size() >= 9) {
        for (size_t i = 0; i < 9; ++i) {
          m.source_cam_to_rec2020[i] = mat->arr[i].is_num() ? float(mat->arr[i].num) : 0.0f;
        }
      }
    }
    m.graph_hash = root.get_s("graph_hash", "");
    m.parent = root.get_s("parent", "");
    m.ledger_head = root.get_s("ledger_head", "");
    if (const JsonVal* out = root.get("output"); out && out->is_obj()) {
      m.out_width = uint32_t(out->get_i("width", 0));
      m.out_height = uint32_t(out->get_i("height", 0));
      m.out_format = out->get_s("format", "");
      m.out_icc = out->get_s("icc", "");
      m.out_quality = out->get_i("quality", 95);
      m.out_bit_depth = out->get_i("bit_depth", 16);
    }
    *out_meta = std::move(m);
  }
  return true;
}

bool import_btgrade_to_graph(const std::string& path, GradeGraph& out_graph,
                             std::vector<BoundaryWarning>& out_warnings, std::string& err,
                             BtGradeMeta* out_meta) {
  out_warnings.clear();
  err.clear();
  std::error_code ec;
  if (!std::filesystem::exists(path, ec)) {
    err = std::string(boundary_error_name(BoundaryError::IoError)) + ": no such file: " + path;
    return false;
  }
  std::ifstream in(path, std::ios::binary);
  if (!in) {
    err = std::string(boundary_error_name(BoundaryError::IoError)) + ": cannot open: " + path;
    return false;
  }
  std::ostringstream ss;
  ss << in.rdbuf();
  std::string ierr;
  if (!import_btgrade_text(ss.str(), out_graph, out_warnings, ierr, out_meta)) {
    err = ierr;
    return false;
  }
  return true;
}

bool export_graph_to_btgrade_code(const GradeGraph& graph, const BtGradeMeta& meta_in,
                                  bool allow_lossy, std::string& out_doc,
                                  std::vector<BoundaryWarning>& out_warnings,
                                  BoundaryError& out_code, std::string& err) {
  out_warnings.clear();
  out_code = BoundaryError::Ok;
  err.clear();
  std::string verr;
  if (!validate_graph(graph, verr)) {
    out_code = BoundaryError::InvalidGraph;
    err = std::string(boundary_error_name(out_code)) + ": " + verr;
    return false;
  }

  // Studio-only nodes have no `.btgrade` representation at all.
  std::vector<std::string> unrepresentable;
  for (const auto& n : graph.nodes) {
    if (n.is_studio_only()) unrepresentable.push_back("studio_only_op:" + n.op + "#" + std::to_string(n.instance));
  }
  if (!unrepresentable.empty() && !allow_lossy) {
    out_code = BoundaryError::UnsupportedConstruct;
    std::string list;
    for (size_t i = 0; i < unrepresentable.size(); ++i) {
      if (i) list += ", ";
      list += unrepresentable[i];
    }
    err = std::string(boundary_error_name(out_code)) + ": " + list;
    return false;
  }
  for (const auto& u : unrepresentable) {
    BoundaryWarning w;
    w.code = "GRADE_UNSUPPORTED_CONSTRUCT";
    w.operation = u;
    w.message = "Studio-only construct dropped from the exported grade";
    out_warnings.push_back(std::move(w));
  }

  // Ops the catalog does not know are never silently dropped: a strict export
  // refuses them (GRADE_UNSUPPORTED_OP) and a lossy export has to say so.
  std::vector<std::string> unknown_ops;
  for (const auto& n : graph.nodes) {
    if (n.is_studio_only() || is_representable_op(n.op)) continue;
    unknown_ops.push_back("op:" + n.op + "#" + std::to_string(n.instance));
  }
  if (!unknown_ops.empty() && !allow_lossy) {
    out_code = BoundaryError::UnsupportedOp;
    std::string list;
    for (size_t i = 0; i < unknown_ops.size(); ++i) {
      if (i) list += ", ";
      list += unknown_ops[i];
    }
    err = std::string(boundary_error_name(out_code)) + ": " + list;
    return false;
  }
  for (const auto& u : unknown_ops) {
    BoundaryWarning w;
    w.code = "GRADE_DROPPED";
    w.operation = u;
    w.message = "operation has no engine lowering and was dropped from the exported grade";
    out_warnings.push_back(std::move(w));
  }

  std::string edit_json;
  if (!graph_to_edit_json(graph, edit_json, err)) {
    out_code = BoundaryError::InvalidGraph;
    return false;
  }

  BtGradeMeta meta = meta_in;
  meta.version = kBtGradeVersion;
  meta.exif_orientation = graph.source.exif_orientation;
  if (meta.source_sha256.empty()) meta.source_sha256 = graph.source.identity;
  // The document persists the WHOLE hashed source tuple (kind, geometry, camera,
  // camera->Rec2020 matrix), so importing it restores a graph whose hash is
  // exactly the one the document was exported from.
  meta.source_kind = graph.source.kind;
  meta.source_width = graph.source.width;
  meta.source_height = graph.source.height;
  meta.source_camera_make = graph.source.camera_make;
  meta.source_camera_model = graph.source.camera_model;
  meta.source_cam_to_rec2020 = graph.source.cam_to_rec2020;
  std::string ghash;
  std::string herr;
  if (graph_hash(graph, ghash, herr)) meta.graph_hash = ghash;
  if (meta.source_backend.empty()) meta.source_backend = "libraw";

  std::ostringstream os;
  os << "{\n";
  os << "  \"format\": \"" << kBtGradeFormat << "\",\n";
  os << "  \"version\": " << kBtGradeVersion << ",\n";
  os << "  \"source\": " << emit_btgrade_source_json(meta) << ",\n";
  os << "  \"graph_hash\": \"" << json_escape(meta.graph_hash) << "\",\n";
  os << "  \"parent\": \"" << json_escape(meta.parent) << "\",\n";
  os << "  \"ledger_head\": \"" << json_escape(meta.ledger_head) << "\",\n";
  os << "  \"exif_orientation\": " << meta.exif_orientation << ",\n";
  os << "  \"ops\": [" << ops_array_text(edit_json) << "],\n";
  os << "  \"output\": {\"width\": " << meta.out_width << ", \"height\": " << meta.out_height
     << ", \"format\": \"" << json_escape(meta.out_format) << "\", \"icc\": \""
     << json_escape(meta.out_icc) << "\", \"quality\": " << meta.out_quality
     << ", \"bit_depth\": " << meta.out_bit_depth << "},\n";
  os << "  \"view\": {\"zoom\": " << meta.view_zoom << ", \"pan\": [" << meta.view_pan_x << ", "
     << meta.view_pan_y << "]},\n";
  os << "  \"metadata\": {\"exif\": " << (meta.metadata_exif ? "true" : "false") << ", \"iptc\": "
     << (meta.metadata_iptc ? "true" : "false") << ", \"icc\": "
     << (meta.metadata_icc ? "true" : "false") << "}\n";
  os << "}\n";
  out_doc = os.str();
  return true;
}

bool export_graph_to_btgrade(const GradeGraph& graph, const BtGradeMeta& meta_in, bool allow_lossy,
                             std::string& out_doc, std::vector<BoundaryWarning>& out_warnings,
                             std::string& err) {
  BoundaryError code = BoundaryError::Ok;
  return export_graph_to_btgrade_code(graph, meta_in, allow_lossy, out_doc, out_warnings, code, err);
}

std::vector<std::string> unrepresentable_constructs(const GradeGraph& graph) {
  std::vector<std::string> out;
  for (const auto& n : graph.nodes) {
    if (n.is_studio_only()) out.push_back("studio_only_op:" + n.op + "#" + std::to_string(n.instance));
  }
  return out;
}

}  // namespace studio
}  // namespace bt
