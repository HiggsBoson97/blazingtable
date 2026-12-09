#pragma once

#include "core/types.h"
#include "core/xmp_parser.h"
#include <map>
#include <string>
#include <utility>
#include <vector>

namespace bt {

// ---------------------------------------------------------------------------
// Canonical engine op/param catalog — ONE table, no duplicates.
//
// This is the authoritative metadata for every operation the engine can render,
// validate and serialize. It is derived from the exact same table that powers
// `blazingtable-cli --print-schema` (`x-blazingtable-ops`) and
// compile_edit_json(), so the CLI, the MCP surface, the Studio Kernel and the
// desktop GUI can never drift apart again.
// ---------------------------------------------------------------------------
struct EngineParamMeta {
  std::string key;                        // canonical introspection key
  std::string type;                       // number | integer | boolean | string | points
  int32_t count = 1;                      // explicit parameter order, never elided
  std::vector<int32_t> values;            // enum constraints (empty == unconstrained)
  std::string alias_of;                   // canonical key this alias writes to
  bool optional = false;
  std::string effect = "pixels";          // pixels | writes_file
  // Accepted, type-checked, preserved across .xmp import/export, but not part
  // of the published rendered contract (no Metal uniform consumes it yet), so
  // it is omitted from --print-schema / --describe / --dump-xmp-json.
  bool xmp_only = false;
};

struct EngineOpMeta {
  std::string op;
  bool mask = false;                      // accepts the shared mask contract
  bool multi_instance = false;            // PipeState can hold several instances
  std::string normalized;                 // optional human note published in the schema
  std::vector<EngineParamMeta> params;
};

// The complete catalog, in schema emission order (OpSpec table, then the
// hand-wired operations in alphabetical order).
const std::vector<EngineOpMeta>& engine_op_catalog();

// Alias-resolving lookup: 'cacorrect' -> 'cacorrectrgb', exact match otherwise.
const EngineOpMeta* find_engine_op(const std::string& op);
bool engine_op_known(const std::string& op);

// Resolves a parameter key (canonical or alias) to its metadata. `index` is set
// to >= 0 when the alias addresses one slot of a fixed-size array parameter
// (e.g. "sat_red" -> sat[0]).
const EngineParamMeta* find_engine_op_param(const EngineOpMeta& op, const std::string& key,
                                            int32_t* index = nullptr);

// `x-blazingtable-ops` contract body (the exact JSON embedded in --print-schema).
std::string engine_op_catalog_json();
// Mask contract published to agents: drawn shapes, parametric, raster and AI.
std::string engine_mask_schema_json();
// Names of the operations PipeState can instantiate more than once.
std::vector<std::string> engine_multi_instance_ops();

// ---------------------------------------------------------------------------
// Canonical declarative op dump: .xmp -> typed ops (Studio import path).
//
// The typing (number/integer/boolean/string/points, arrays, enums) comes from
// engine_op_catalog(), so an imported sidecar is described by exactly the same
// metadata as a CLI edit spec. Opaque pass-through entries keep their blobs.
// ---------------------------------------------------------------------------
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
  bool opaque = false;
  int32_t modversion = 1;
  std::string params_blob;
  std::string blendop_params_blob;
  std::vector<std::pair<std::string, DeclarativeParam>> params;  // explicit order
  bool has_mask = false;
  ModuleMask mask;              // core mask description (sensor space)
};

bool dump_xmp_to_edit_ops(const std::string& xmp_path,
                          std::vector<DeclarativeOp>& out_ops,
                          std::vector<DiagnosticIssue>& out_diags,
                          std::string& err,
                          const XmpParseOptions& opts = {});

// Parses one canonical mask JSON object (as emitted by the compiler) into the
// core ModuleMask. Used by the Studio Kernel so mask semantics have one author.
bool parse_mask_json_text(const std::string& mask_json,
                          int32_t exif_orientation,
                          ModuleMask& out_mask,
                          std::vector<DiagnosticIssue>& diags);

// Transform upright [0..1] normalized coordinates + angle (deg) to sensor space
// for standard EXIF orientations (1=normal, 3=180, 6=90CW, 8=90CCW).
void upright_to_sensor_point(float ux, float uy, int32_t exif_orient, float& sx, float& sy);
void sensor_to_upright_point(float sx, float sy, int32_t exif_orient, float& ux, float& uy);
float upright_to_sensor_angle_deg(float deg, int32_t exif_orient);

// darktable stores mask-shape rotation in DEGREES inside .xmp blobs while the
// pipeline keeps RADIANS. Both directions live here, implemented with the same
// double-precision hop, so every surface (CLI, .xmp reader/writer, Studio
// graph, mask JSON) rounds identically and the projection
// `rad -> deg -> rad` is an exact fixed point. Without this, `-ffast-math`
// float32 reassociation made a grade drift by ~1 ulp per .xmp round-trip and
// changed a handful of pixels.
float xmp_deg_to_rad(float deg);
float xmp_rad_to_deg(float rad);

// Serializes a live PipeState directly to canonical declarative edit JSON.
// `include_xmp_only` adds the struct fields that the published rendered contract
// deliberately omits (see ParamSpec::xmp_only); it is only requested by the
// Studio import path, which must carry them through to the .xmp writer.
std::string serialize_pipestate_to_json(const PipeState& state,
                                        const std::string& source_xmp = "",
                                        bool include_xmp_only = false);

// Decompiles a darktable .xmp sidecar into structured declarative JSON
// (exact darktable introspection names + opaque preservation for unknown ops).
bool dump_xmp_to_json(const std::string& xmp_path,
                      std::string& out_json,
                      std::string& err,
                      const XmpParseOptions& opts = {});

// Compiles a declarative JSON edit spec (full spec or base_xmp + patches) into
// BOTH a ready-to-render PipeState AND a valid darktable 5.6/5.7 binary .xmp XML string.
bool compile_edit_json(const std::string& json_text,
                       const std::string& base_dir,
                       const RawImageInfo* raw_info_opt,
                       PipeState& out_state,
                       std::string& out_xmp_xml,
                       std::string& out_write_xmp_path,
                       std::string& err,
                       const XmpParseOptions& opts = {});

// Emits a darktable 5.6/5.7 compliant .xmp XML document directly from PipeState.
// `emitted_params`, when given, receives the exact `darktable:params` blob written
// for every history row, keyed by "op#multi_priority". Import uses it to prove the
// declarative encoder reproduces a module byte-for-byte before trusting it.
std::string emit_darktable_xmp(const PipeState& state,
                               const std::string& dt_target = "5.6",
                               bool is_rgb_input = false,
                               std::map<std::string, std::string>* emitted_params = nullptr);

// True when the engine has native behaviour for `op` (an IOP in the op catalog or
// one of the baseline raw/geometry/colour modules). Opaque history rows for these
// operations are preserved verbatim in the .xmp *and* applied natively; rows for
// anything else are preserved but genuinely not executed.
bool engine_applies_op(const std::string& op);

// Formats PipeState diagnostics as structured JSON.
std::string format_diagnostics_json(const std::vector<DiagnosticIssue>& diags,
                                    bool ok,
                                    const std::string& source_path = "");

// Escapes a string for JSON emission.
std::string json_escape(const std::string& s);

// Returns the authoritative JSON Schema for Blazingtable v0.2.0 edit specs.
std::string get_edit_json_schema();

}  // namespace bt
