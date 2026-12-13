#pragma once

// Studio Kernel — native `.btgrade` import/export boundary.
//
// This is the ONLY file in src/studio/ allowed to know the `.btgrade` document
// layout. grade_graph / edit_ledger / studio_store never include the codec, so
// document-format quirks cannot leak into the Studio core.
//
//   import_btgrade_to_graph()   .btgrade  -> GradeGraph
//   export_graph_to_btgrade()   GradeGraph -> .btgrade (loss-free: every node is
//                               a catalog operation)
//   lower_graph_to_pipestate()  GradeGraph -> PipeState, byte-identical to
//                               lower_edit_spec() for every supported op.

#include "core/btgrade_codec.h"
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
  UnsupportedConstruct,
  UnsupportedOp,
  InvalidGraph,
};

const char* boundary_error_name(BoundaryError e);

struct BoundaryWarning {
  // GRADE_DROPPED | GRADE_COERCED | GRADE_UNSUPPORTED_CONSTRUCT
  std::string code;
  std::string operation;
  std::string message;
};

// `.btgrade` -> GradeGraph. `out_meta` (optional) receives the document
// metadata (source identity, graph hash, render hints). Unknown operations and
// unknown parameters fail loudly.
bool import_btgrade_to_graph(const std::string& path, GradeGraph& out_graph,
                             std::vector<BoundaryWarning>& out_warnings, std::string& err,
                             BtGradeMeta* out_meta = nullptr);

// Same, from an already-read document text (no filesystem access).
bool import_btgrade_text(const std::string& json_text, GradeGraph& out_graph,
                         std::vector<BoundaryWarning>& out_warnings, std::string& err,
                         BtGradeMeta* out_meta = nullptr);

// Canonical mask JSON (the catalog's mask contract) -> GradeMask and back.
bool mask_from_json_object(const std::string& mask_json, int32_t exif_orientation, GradeMask& out_mask,
                           std::string& err);
std::string mask_to_json_object(const GradeMask& mask);

// GradeGraph -> `.btgrade` document text (the caller writes it).
// Returns BoundaryError::UnsupportedConstruct when Studio-only constructs are
// present and `allow_lossy == false`.
bool export_graph_to_btgrade(const GradeGraph& graph, const BtGradeMeta& meta, bool allow_lossy,
                             std::string& out_doc, std::vector<BoundaryWarning>& out_warnings,
                             std::string& err);

// Same, with the typed error code exposed to the RPC layer.
bool export_graph_to_btgrade_code(const GradeGraph& graph, const BtGradeMeta& meta, bool allow_lossy,
                                  std::string& out_doc, std::vector<BoundaryWarning>& out_warnings,
                                  BoundaryError& out_code, std::string& err);

// GradeGraph -> PipeState with exact parity to lower_edit_spec().
bool lower_graph_to_pipestate(const GradeGraph& graph, const std::string& base_dir,
                              const std::optional<RawImageInfo>& raw_info_opt, PipeState& out_state,
                              std::string& err);

// Lists constructs that `.btgrade` cannot represent (empty == lossless).
std::vector<std::string> unrepresentable_constructs(const GradeGraph& graph);

// Exposes the declarative edit spec generated from a graph (debug / parity).
bool graph_to_edit_json(const GradeGraph& graph, std::string& out_json, std::string& err);

}  // namespace studio
}  // namespace bt
