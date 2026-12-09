#pragma once

// Studio Kernel — STRICT .xmp import/export boundary.
//
// This is the ONLY file in src/studio/ allowed to know about darktable's .xmp
// format. grade_graph / edit_ledger / studio_store never include xmp_parser.h or
// xmp_codec.h, so darktable quirks cannot leak into the Studio core.
//
//   import_xmp_to_graph()   .xmp  -> GradeGraph (via dump_xmp_to_json)
//   export_graph_to_xmp()   GradeGraph -> darktable .xmp (via compile_edit_json),
//                           refusing (XMP_LOSSY_EXPORT) when Studio-only
//                           constructs cannot be represented and !allow_lossy
//   lower_graph_to_pipestate() GradeGraph -> PipeState, byte-identical to
//                           compile_edit_json() for every supported op.

#include "core/types.h"
#include "studio/grade_graph.h"

#include <optional>
#include <string>
#include <vector>

namespace bt {
namespace studio {

enum class BoundaryError {
  Ok = 0,
  IoError,
  ParseFailed,
  CompileFailed,
  LossyExport,
  UnsupportedOp,
  InvalidGraph,
};

const char* boundary_error_name(BoundaryError e);

struct BoundaryWarning {
  std::string code;     // XMP_LOSSY_EXPORT | XMP_OPAQUE_PASSTHROUGH | XMP_COERCED
  std::string operation;
  std::string message;
};

struct ImportResult {
  bool ok = false;
  std::string err;
  std::vector<BoundaryWarning> warnings;
  std::vector<std::string> coords_space;  // shapes were imported as "sensor" or "upright"
};

// .xmp -> GradeGraph. `out_warnings` reports opaque/unsupported operations that
// were preserved verbatim rather than silently dropped.
bool import_xmp_to_graph(const std::string& xmp_path, GradeGraph& out_graph,
                         std::vector<BoundaryWarning>& out_warnings, std::string& err);

// Canonical mask JSON (the compiler's mask contract) -> GradeMask and back.
// Both directions delegate to the codec, so drawn / parametric / raster / AI
// mask semantics have exactly one author across CLI, MCP and the desktop GUI.
bool mask_from_json_object(const std::string& mask_json, int32_t exif_orientation, GradeMask& out_mask,
                           std::string& err);
std::string mask_to_json_object(const GradeMask& mask);

// GradeGraph -> darktable .xmp XML (returned as a string; the caller writes it).
// Returns BoundaryError::LossyExport (err prefixed "XMP_LOSSY_EXPORT") describing
// every unrepresentable construct when allow_lossy == false.
bool export_graph_to_xmp(const GradeGraph& graph, const std::string& dt_target, bool is_rgb_input,
                         bool allow_lossy, std::string& out_xmp_xml,
                         std::vector<BoundaryWarning>& out_warnings, std::string& err);

// Same, with the typed error code exposed.
bool export_graph_to_xmp_code(const GradeGraph& graph, const std::string& dt_target, bool is_rgb_input,
                              bool allow_lossy, std::string& out_xmp_xml,
                              std::vector<BoundaryWarning>& out_warnings, BoundaryError& out_code,
                              std::string& err);

// GradeGraph -> PipeState with exact parity to compile_edit_json().
bool lower_graph_to_pipestate(const GradeGraph& graph, const std::string& base_dir,
                              const std::optional<RawImageInfo>& raw_info_opt, PipeState& out_state,
                              std::string& err);

// Lists Studio-only constructs that .xmp cannot represent (empty == lossless).
std::vector<std::string> lossy_constructs(const GradeGraph& graph);

// `op#instance` ids of the opaque pass-through nodes of a graph. They are
// preserved verbatim in the .xmp but no engine IOP executes them, so `render`
// reports them instead of pretending they were applied.
std::vector<std::string> opaque_nodes(const GradeGraph& graph);

// Exposes the declarative JSON edit spec generated from a graph (debug / parity).
bool graph_to_edit_json(const GradeGraph& graph, std::string& out_json, std::string& err);

}  // namespace studio
}  // namespace bt
