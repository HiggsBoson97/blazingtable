#pragma once

#include "core/types.h"
#include "core/xmp_parser.h"
#include <string>
#include <vector>

namespace bt {

// Transform upright [0..1] normalized coordinates + angle (deg) to sensor space
// for standard EXIF orientations (1=normal, 3=180, 6=90CW, 8=90CCW).
void upright_to_sensor_point(float ux, float uy, int32_t exif_orient, float& sx, float& sy);
void sensor_to_upright_point(float sx, float sy, int32_t exif_orient, float& ux, float& uy);
float upright_to_sensor_angle_deg(float deg, int32_t exif_orient);

// Serializes a live PipeState directly to canonical declarative edit JSON.
std::string serialize_pipestate_to_json(const PipeState& state,
                                        const std::string& source_xmp = "");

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
std::string emit_darktable_xmp(const PipeState& state,
                               const std::string& dt_target = "5.6",
                               bool is_rgb_input = false);

// Formats PipeState diagnostics as structured JSON.
std::string format_diagnostics_json(const std::vector<DiagnosticIssue>& diags,
                                    bool ok,
                                    const std::string& source_path = "");

// Escapes a string for JSON emission.
std::string json_escape(const std::string& s);

// Returns the authoritative JSON Schema for Blazingtable v0.2.0 edit specs.
std::string get_edit_json_schema();

}  // namespace bt
