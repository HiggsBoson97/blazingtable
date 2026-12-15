#pragma once

// Blazingtable — the ONE native module catalog.
//
// This is the single authoritative table of every operation the engine can
// render, validate and serialize, together with its defaults, parameter types,
// enum constraints, aliases, mask capability and multi-instance capability.
// `blazingtable schema --json`, `blazingtable docs`, the agent RPC
// `agent.describe` and the `.btgrade` codec are all generated from it, so those
// surfaces can never drift apart and no second whitelist may be introduced.
//
// It also owns the ONE lowering from declarative ops (JSON) to `PipeState`.

#include "core/types.h"

#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace bt {

struct JsonVal;

struct EngineParamMeta {
  std::string key;                        // canonical introspection key
  std::string type;                       // number | integer | boolean | string | points
  int32_t count = 1;                      // explicit parameter order, never elided
  std::vector<int32_t> values;            // enum constraints (empty == unconstrained)
  std::string alias_of;                   // canonical key this alias writes to
  bool optional = false;
  // pixels       -> changing the value changes the rendered pixels
  // writes_file  -> the value is a path the renderer writes to
  // carried      -> accepted, validated, stored and re-emitted verbatim by the
  //                 `.btgrade` dump, but no Metal uniform consumes it yet, so
  //                 the schema publishes it as carried, never as a rendered knob
  std::string effect = "pixels";
  // Closed string enum published as `"allowed":[...]`; empty == unconstrained.
  std::vector<std::string> allowed = {};
  // Internal alias for `effect == "carried"`: keeps the published contract
  // (which omits carried fields when asked to) and the verbatim `.btgrade`
  // writer sharing one catalog.
  bool native_only = false;
  double default_value = 0.0;
  bool has_default = false;
};

struct EngineOpMeta {
  std::string op;
  bool mask = false;                      // accepts the shared mask contract
  bool multi_instance = false;            // PipeState can hold several instances
  std::string normalized;                 // optional human note published in the schema
  std::vector<EngineParamMeta> params;
};

// The complete catalog, in schema emission order.
const std::vector<EngineOpMeta>& engine_op_catalog();

// Alias-resolving lookup ('cacorrect' -> 'cacorrectrgb', exact match otherwise).
const EngineOpMeta* find_engine_op(const std::string& op);
bool engine_op_known(const std::string& op);

// Resolves a parameter key (canonical or alias) to its metadata. `index` is set
// to >= 0 when the alias addresses one slot of a fixed-size array parameter
// (e.g. "sat_red" -> sat[0]).
const EngineParamMeta* find_engine_op_param(const EngineOpMeta& op, const std::string& key,
                                            int32_t* index = nullptr);

// `x-blazingtable-ops` contract body (the exact JSON embedded in the schema).
std::string engine_op_catalog_json();
// Mask contract published to agents: drawn shapes, parametric, raster and AI.
std::string engine_mask_schema_json();
// Names of the operations PipeState can instantiate more than once.
std::vector<std::string> engine_multi_instance_ops();

// True when the engine has native behaviour for `op`.
bool engine_applies_op(const std::string& op);

// Escapes a string for JSON emission.
std::string json_escape(const std::string& s);

// =============================================================================
// Canonical mask schema constants & validation (ONE source of truth).
//
// Shared by:
//   * `engine_mask_schema_json()`    (`blazingtable schema masks` / `all`)
//   * `get_edit_spec_schema()`       (`blazingtable schema edit-spec`)
//   * `validate_mask_json()`         (called BEFORE coercion by parse_json_mask,
//                                     lower_edit_spec, btgrade_codec, and
//                                     StudioKernel via mask_from_json_object)
//   * `bt::studio::validate_graph()` (`src/studio/grade_graph.cpp`)
// =============================================================================
inline constexpr const char* kSupportedMaskSpaces[] = {"upright", "sensor"};
inline constexpr std::size_t kSupportedMaskSpaceCount =
    sizeof(kSupportedMaskSpaces) / sizeof(kSupportedMaskSpaces[0]);

inline constexpr const char* kSupportedMaskShapeTypes[] = {
    "ellipse", "circle", "gradient", "brush", "path"};
inline constexpr std::size_t kSupportedMaskShapeTypeCount =
    sizeof(kSupportedMaskShapeTypes) / sizeof(kSupportedMaskShapeTypes[0]);

inline constexpr const char* kSupportedMaskShapeOps[] = {
    "union", "intersect", "intersection", "diff", "difference"};
inline constexpr std::size_t kSupportedMaskShapeOpCount =
    sizeof(kSupportedMaskShapeOps) / sizeof(kSupportedMaskShapeOps[0]);

inline constexpr const char* kSupportedMaskCombines[] = {"exclusive", "inclusive"};
inline constexpr std::size_t kSupportedMaskCombineCount =
    sizeof(kSupportedMaskCombines) / sizeof(kSupportedMaskCombines[0]);

inline constexpr const char* kSupportedMaskBlendModes[] = {
    "normal", "multiply", "luminance", "lightness", "chroma"};
inline constexpr std::size_t kSupportedMaskBlendModeCount =
    sizeof(kSupportedMaskBlendModes) / sizeof(kSupportedMaskBlendModes[0]);

inline constexpr float kDefaultBrushHalfWidth = 0.01f;

inline bool is_in_string_table(const std::string& value, const char* const* table, std::size_t count) {
  for (std::size_t i = 0; i < count; ++i) {
    if (value == table[i]) return true;
  }
  return false;
}

inline bool is_supported_mask_space(const std::string& space) {
  return is_in_string_table(space, kSupportedMaskSpaces, kSupportedMaskSpaceCount);
}
inline bool is_supported_mask_shape_type(const std::string& type) {
  return is_in_string_table(type, kSupportedMaskShapeTypes, kSupportedMaskShapeTypeCount);
}
inline bool is_supported_mask_shape_op(const std::string& op) {
  return is_in_string_table(op, kSupportedMaskShapeOps, kSupportedMaskShapeOpCount);
}
inline bool is_supported_mask_combine(const std::string& combine) {
  return is_in_string_table(combine, kSupportedMaskCombines, kSupportedMaskCombineCount);
}
inline bool is_supported_mask_blend_mode(const std::string& mode) {
  return is_in_string_table(mode, kSupportedMaskBlendModes, kSupportedMaskBlendModeCount);
}

// Strict pre-coercion mask JSON validator. Fails loudly with typed boundary
// codes (`INVALID_MASK_SHAPE_TYPE`, `INVALID_MASK_SHAPE_OP`,
// `INVALID_MASK_COMBINE`, `INVALID_MASK_BLEND_MODE`, `INVALID_MASK_NUMERIC`,
// `INVALID_MASK_BRUSH_POINT`, `INVALID_PARAMETRIC_HZ_RANGE`,
// `EMPTY_PARAMETRIC_MASK`, `INVALID_RASTER_MASK_REF`, `UNKNOWN_AI_MODE`,
// `MISSING_AI_PROMPT`, `MISSING_EXEMPLAR_BOX`, `INVALID_PARAM_VALUE`).
bool validate_mask_json(const JsonVal& jmask,
                        std::vector<DiagnosticIssue>& diags,
                        const std::string& ptr = "/mask",
                        const std::string& op = "",
                        int32_t inst = 0);

// Canonical mask JSON object serializer shared by `serialize_pipestate_to_json`
// and `src/studio/btgrade_boundary.cpp`.
std::string emit_mask_json_text(const ModuleMask& mask);

// Transform upright [0..1] normalized coordinates + angle (deg) to sensor space
// for standard EXIF orientations (1=normal, 3=180, 6=90CW, 8=90CCW).
void upright_to_sensor_point(float ux, float uy, int32_t exif_orient, float& sx, float& sy);
void sensor_to_upright_point(float sx, float sy, int32_t exif_orient, float& ux, float& uy);
float upright_to_sensor_angle_deg(float deg, int32_t exif_orient);

// Drawn-shape rotation is authored in DEGREES while the pipeline keeps RADIANS.
// Both directions are implemented with the same double-precision hop so every
// surface rounds identically and `rad -> deg -> rad` is an exact fixed point.
float deg_to_rad(float deg);
float rad_to_deg(float rad);

// Parses one canonical mask JSON object into the core ModuleMask. Used by the
// `.btgrade` codec and the Studio kernel so mask semantics have one author.
bool parse_mask_json_text(const std::string& mask_json,
                          int32_t exif_orientation,
                          ModuleMask& out_mask,
                          std::vector<DiagnosticIssue>& diags);

// Canonical strict parser for CLI `--ai-mask <spec>` arguments. Rejects unknown
// modes, malformed coordinates, out-of-range/non-finite numbers, inverted boxes,
// trailing junk, bare parameterized modes, and blank `text:` prompts with a
// typed boundary code (`UNKNOWN_AI_MODE`, `INVALID_AI_MASK_ARG`, `MISSING_AI_PROMPT`).
bool parse_cli_ai_mask_arg(const std::string& arg,
                           AiMaskSpec& out_spec,
                           std::string& out_code,
                           std::string& out_err);

// Canonical typed representation of one declarative op (the `.btgrade` op
// object). The typing comes from engine_op_catalog(), so a loaded sidecar is
// described by exactly the same metadata as a CLI edit spec.
struct DeclarativeParam {
  enum class Kind { Number, Integer, Boolean, String };
  Kind kind = Kind::Number;
  std::vector<float> nums;      // Number (1..n), or flattened x,y,label triples for "points"
  std::vector<int32_t> ints;    // Integer (1..n)
  bool boolean = false;         // Boolean
  std::string str;              // String
};

struct DeclarativeOp {
  std::string op;
  bool enabled = true;
  int32_t instance = 0;
  std::string multi_name;
  std::vector<std::pair<std::string, DeclarativeParam>> params;  // explicit order
  bool has_mask = false;
  ModuleMask mask;              // core mask description (preserves authored space)
};

// Parses one document `ops` array into typed declarative ops. Fails loudly on an
// unknown operation or unknown parameter.
bool parse_ops_to_declarative(const JsonVal& ops_array,
                              int32_t exif_orientation,
                              std::vector<DeclarativeOp>& out_ops,
                              std::vector<DiagnosticIssue>& out_diags,
                              std::string& err);

// Lowers a declarative edit spec (full spec: {"ops":[...], "patches":[...]}) into
// a ready-to-render PipeState. Fails loudly on unknown ops, unknown parameters,
// type mismatches, non-finite values and alias conflicts.
bool lower_edit_spec(const std::string& json_text,
                     const RawImageInfo* raw_info_opt,
                     PipeState& out_state,
                     std::string& err);

// Serializes a live PipeState to the canonical declarative ops document.
// `include_native_only` adds the struct fields that the published rendered
// contract deliberately omits (see EngineParamMeta::native_only).
std::string serialize_pipestate_to_json(const PipeState& state, bool include_native_only = false);

// Formats PipeState diagnostics as structured JSON.
std::string format_diagnostics_json(const std::vector<DiagnosticIssue>& diags,
                                    bool ok,
                                    const std::string& source_path = "");

// The authoritative JSON Schema for declarative edit specs and `.btgrade`.
std::string get_edit_spec_schema();

}  // namespace bt
