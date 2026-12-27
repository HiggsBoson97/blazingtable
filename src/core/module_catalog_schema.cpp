#include "core/module_catalog_internal.h"

#include <cstdint>
#include <iomanip>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

namespace bt {
namespace mc_detail {

std::string json_string_array(const char* const* items, std::size_t count) {
  std::string out = "[";
  for (std::size_t i = 0; i < count; ++i) {
    if (i) out += ",";
    out += "\"" + json_escape(items[i]) + "\"";
  }
  out += "]";
  return out;
}

}  // namespace mc_detail

using namespace mc_detail;

std::string engine_op_catalog_json() {
  std::ostringstream os;
  os << std::setprecision(std::numeric_limits<float>::max_digits10);
  os << "{";
  bool first_op = true;
  for (const auto& m : engine_op_catalog()) {
    os << (first_op ? "" : ",") << "\n      \"" << m.op << "\": {";
    first_op = false;
    os << "\"mask\":" << (m.mask ? "true" : "false");
    if (!m.normalized.empty()) os << ",\"normalized\":\"" << json_escape(m.normalized) << "\"";
    if (m.multi_instance) os << ",\"multi_instance\":true";
    os << ",\"params\":{";
    /// One entry per accepted key, emitted once: a canonical parameter first,
    /// then its aliases with `alias_of` pointing back at it. Carried struct
    /// fields are published with `"effect":"carried"` — accepted, validated and
    /// re-emitted verbatim, but never advertised as a rendered knob.
    bool first_param = true;
    for (const auto& p : m.params) {
      os << (first_param ? "" : ",") << "\"" << p.key << "\":{\"type\":\"" << p.type << "\"";
      first_param = false;
      if (p.count > 1) os << ",\"count\":" << p.count;
      if (!p.values.empty()) {
        os << ",\"enum\":[";
        for (size_t k = 0; k < p.values.size(); ++k) os << (k ? "," : "") << p.values[k];
        os << "]";
      }
      if (!p.allowed.empty()) {
        os << ",\"allowed\":[";
        for (size_t k = 0; k < p.allowed.size(); ++k)
          os << (k ? "," : "") << "\"" << json_escape(p.allowed[k]) << "\"";
        os << "]";
      }
      if (!p.alias_of.empty()) os << ",\"alias_of\":\"" << json_escape(p.alias_of) << "\"";
      if (p.optional) os << ",\"optional\":true";
      if (p.effect != "pixels") os << ",\"effect\":\"" << json_escape(p.effect) << "\"";
      if (p.has_default) {
        os << ",\"default\":";
        if (p.type == "boolean") {
          os << (p.default_value != 0.0 ? "true" : "false");
        } else if (p.type == "integer") {
          os << int64_t(std::llround(p.default_value));
        } else {
          os << (std::isfinite(p.default_value) ? p.default_value : 0.0);
        }
      }
      os << "}";
    }
    os << "}}";
  }
  os << "\n    }";
  return os.str();
}

std::string engine_mask_schema_json() {
  std::ostringstream os;
  os << std::setprecision(std::numeric_limits<float>::max_digits10);
  /// Every enum list (space, shapes, shape_ops, blend_modes, combine, ai.modes)
  /// is generated from the canonical tables in module_catalog.h so schema,
  /// validate_mask_json(), and runtime execution cannot drift.
  os << "{\"space\":" << json_string_array(kSupportedMaskSpaces, kSupportedMaskSpaceCount)
     << ",\"default_space\":\"upright\""
     << ",\"shapes\":" << json_string_array(kSupportedMaskShapeTypes, kSupportedMaskShapeTypeCount)
     << ",\"shape_ops\":" << json_string_array(kSupportedMaskShapeOps, kSupportedMaskShapeOpCount)
     << ",\"shape_fields\":[\"type\",\"cx\",\"cy\",\"rx\",\"ry\",\"radius\",\"width\",\"rotation_deg\",\"feather\","
     << "\"opacity\",\"invert\",\"op\",\"points\"]"
     << ",\"shape_notes\":{\"brush\":\"stroke half-width uses width*0.5, rx, or radius (default half-width "
     << kDefaultBrushHalfWidth
     << " when omitted); points must be [x,y] or {x,y} pairs (3-tuple [x,y,r] is rejected with INVALID_MASK_BRUSH_POINT)\","
     << "\"box_or_rect\":\"rectangular shapes are unsupported as type='box'|'rect'; use a 4-point 'path' [[x0,y0],[x1,y0],[x1,y1],[x0,y1]]\"}"
     << ",\"brush_defaults\":{\"default_half_width\":" << kDefaultBrushHalfWidth
     << ",\"width_fields\":[\"width\",\"rx\",\"radius\"],\"points_format\":\"[x,y] or {x,y}\"}"
     << ",\"parametric_channels\":[\"Jz\",\"Cz\",\"hz\",\"gray\",\"red\",\"green\",\"blue\"]"
     << ",\"parametric_fields\":[\"min\",\"low\",\"high\",\"max\",\"boost\",\"feather\",\"blur\"]"
     << ",\"parametric_notes\":{\"hz\":\"normalized [0.0, 1.0] = degrees / 360.0 (values outside [0, 1] fail with INVALID_PARAMETRIC_HZ_RANGE)\"},"
     << "\"raster\":{\"fields\":[\"source\",\"instance\",\"id\",\"invert\"],"
     << "\"sources\":[\"rasterfile\"],\"spaces\":"
     << json_string_array(kSupportedMaskSpaces, kSupportedMaskSpaceCount)
     << ",\"default_space\":\"sensor\"},"
     << "\"ai\":{\"modes\":" << json_string_array(kSupportedAiModes, kSupportedAiModeCount) << ","
     << "\"fields\":[\"mode\",\"prompt\",\"feather\",\"invert\",\"points\",\"box\"],"
     << "\"requirements\":{\"text\":\"requires non-empty string prompt\",\"exemplar\":\"requires normalized box [x0,y0,x1,y1] with x1>x0, y1>y0\"}},"
     << "\"blend_modes\":" << json_string_array(kSupportedMaskBlendModes, kSupportedMaskBlendModeCount)
     << ",\"combine\":" << json_string_array(kSupportedMaskCombines, kSupportedMaskCombineCount)
     << ",\"combine_notes\":{\"exclusive\":\"intersect ai with drawn/parametric/raster masks\","
     << "\"inclusive\":\"union ai with drawn/parametric/raster masks (distinct from shapes[].op)\"}}";
  return os.str();
}

std::string format_diagnostics_json(const std::vector<DiagnosticIssue>& diags,
                                    bool ok,
                                    const std::string& source_path) {
  std::ostringstream os;
  os << "{\"ok\":" << (ok ? "true" : "false");
  if (!source_path.empty()) os << ",\"source\":\"" << json_escape(source_path) << "\"";
  os << ",\"diagnostics\":[";
  for (size_t i = 0; i < diags.size(); ++i) {
    if (i) os << ",";
    const auto& d = diags[i];
    os << "{\"severity\":\"" << json_escape(d.severity) << "\""
       << ",\"code\":\"" << json_escape(d.code) << "\""
       << ",\"operation\":\"" << json_escape(d.operation) << "\""
       << ",\"instance\":" << d.instance
       << ",\"multi_name\":\"" << json_escape(d.multi_name) << "\""
       << ",\"modversion\":" << d.modversion
       << ",\"json_pointer\":\"" << json_escape(d.json_pointer) << "\""
       << ",\"message\":\"" << json_escape(d.message) << "\"}";
  }
  os << "]}\n";
  return os.str();
}

std::string get_edit_spec_schema() {
  std::string schema = R"JSON({
  "$schema": "https://json-schema.org/draft/2020-12/schema",
  "title": "Blazingtable Declarative Edit Spec v1.0.0",
  "type": "object",
  "properties": {
    "source": {
      "type": "object",
      "description": "Optional content identity of the image the edit was authored on",
      "properties": {
        "sha256": { "type": "string" },
        "path_hint": { "type": "string", "description": "File name only, never an absolute path" },
        "backend": { "type": "string", "enum": ["libraw", "ciraw", "imageio-rgb"] }
      }
    },
    "exif_orientation": { "type": "integer", "enum": [1, 3, 6, 8], "default": 1 },
    "ops": {
      "type": "array",
      "items": {
        "type": "object",
        "required": ["op"],
        "properties": {
          "op": { "type": "string", "enum": @OPS@ },
          "enabled": { "type": "boolean", "default": true },
          "instance": { "type": "integer", "default": 0 },
          "multi_name": { "type": "string" },
          "params": {
            "type": "object",
            "description": "Canonical parameter keys from x-blazingtable-ops. Units: exposure/black=EV, rotation_deg/hue/hue_shift=degrees, opacity/display_white_target=percent, cx/cy/cw/ch/rx/ry/feather=normalized_0_1"
          },
          "mask": {
            "type": "object",
            "properties": {
              "space": { "type": "string", "enum": @MASK_SPACES@, "default": "upright" },
              "opacity": { "type": "number", "minimum": 0, "maximum": 100, "default": 100 },
              "invert": { "type": "boolean", "default": false },
              "combine": { "type": "string", "enum": @MASK_COMBINE@, "default": "exclusive" },
              "blend_mode": { "type": "string", "enum": @MASK_BLEND_MODES@, "default": "normal" },
              "shapes": { "type": "array" },
              "parametric": { "type": "object", "description": "Channels: Jz, Cz, hz ([0.0, 1.0] = degrees / 360.0), gray, red, green, blue with {min, low, high, max, boost}" },
              "raster": { "type": "object", "description": "{source, instance, id, invert}; rasterfile supports single full path + space ('sensor' default or 'upright')" },
              "ai": { "type": "object", "description": "{mode, prompt (required for mode='text'), feather, invert, points, box (required for mode='exemplar')}" }
            }
          }
        }
      }
    },
    "patches": { "type": "array", "description": "Incremental edits: {action: set|add_instance|enable|disable|remove, op, instance, params, mask}" }
  },
  "x-blazingtable-ops": @CONTRACT@,
  "x-blazingtable-mask": @MASK@
}
)JSON";
  std::string ops = "[";
  for (const auto& m : engine_op_catalog()) ops += std::string(ops.size() > 1 ? "," : "") + "\"" + m.op + "\"";
  ops += "]";
  auto replace_tok = [&](const char* tok, const std::string& val) {
    const size_t pos = schema.find(tok);
    if (pos != std::string::npos) schema.replace(pos, std::strlen(tok), val);
  };
  replace_tok("@OPS@", ops);
  replace_tok("@MASK_SPACES@", json_string_array(kSupportedMaskSpaces, kSupportedMaskSpaceCount));
  replace_tok("@MASK_COMBINE@", json_string_array(kSupportedMaskCombines, kSupportedMaskCombineCount));
  replace_tok("@MASK_BLEND_MODES@", json_string_array(kSupportedMaskBlendModes, kSupportedMaskBlendModeCount));
  replace_tok("@CONTRACT@", engine_op_catalog_json());
  replace_tok("@MASK@", engine_mask_schema_json());
  return schema;
}

}  // namespace bt
