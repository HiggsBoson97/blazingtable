#pragma once

// Blazingtable — native `.btgrade` sidecar codec.
//
// `.btgrade` is Blazingtable's own versioned, human-readable, diffable sidecar:
//
//   {
//     "format": "blazingtable-grade",
//     "version": 1,
//     "source": {"sha256": "...", "path_hint": "DSC00950.ARW", "backend": "libraw"},
//     "graph_hash": "...", "parent": "...", "ledger_head": "...",
//     "exif_orientation": 1,
//     "ops": [ {"op": "bilat", "enabled": true, "instance": 0,
//               "params": {...}, "mask": {...}}, ... ],
//     "output": {"width": 0, "height": 0, "format": "jpg", "icc": "display-p3"},
//     "view": {"zoom": 1.0, "pan": [0.0, 0.0]},
//     "metadata": {"exif": true, "iptc": true, "icc": true}
//   }
//
// The `ops` array is byte-for-byte the same canonical declarative contract that
// `--edit-json` accepts, so there is exactly one op schema, one parameter table
// and one lowering (`core/module_catalog.h`). `output` / `view` / `metadata` are
// render hints and never part of the grade identity.
//
// This header and its impl MUST NOT depend on any legacy sidecar format.

#include "core/types.h"

#include <array>
#include <cstdint>
#include <string>

namespace bt {

constexpr const char* kBtGradeFormat = "blazingtable-grade";
constexpr int32_t kBtGradeVersion = 1;
constexpr const char* kBtGradeExtension = ".btgrade";

// Everything in a `.btgrade` document except the op list.
struct BtGradeMeta {
  int32_t version = kBtGradeVersion;
  // Source identity. This is the SAME tuple the grade graph hashes, so a
  // document round-trip can never change the graph identity: kind, content
  // fingerprint, geometry, camera and the camera->Rec2020 matrix.
  std::string source_kind = "raw";  // raw | rgb
  std::string source_sha256;
  std::string source_path_hint;   // file name only, never an absolute path
  std::string source_backend;     // libraw | ciraw | imageio-rgb
  uint32_t source_width = 0;
  uint32_t source_height = 0;
  std::string source_camera_make;
  std::string source_camera_model;
  std::array<float, 9> source_cam_to_rec2020{{1, 0, 0, 0, 1, 0, 0, 0, 1}};
  std::string graph_hash;
  std::string parent;
  std::string ledger_head;
  int32_t exif_orientation = 1;
  // Render hints (not part of the grade hash).
  uint32_t out_width = 0;
  uint32_t out_height = 0;
  std::string out_format;         // jpg | png | tiff | heic
  std::string out_icc;            // srgb | display-p3 | <path>
  int32_t out_quality = 95;
  int32_t out_bit_depth = 16;
  float view_zoom = 1.0f;
  float view_pan_x = 0.0f;
  float view_pan_y = 0.0f;
  bool metadata_exif = true;
  bool metadata_iptc = true;
  bool metadata_icc = true;
};

// Parses a `.btgrade` document (already-read text) into a PipeState.
// Fails loudly with GRADE_PARSE_FAILED / GRADE_FORMAT / GRADE_VERSION /
// GRADE_VALIDATION_FAILED prefixes; never silently degrades.
bool parse_btgrade_json(const std::string& json_text,
                        const RawImageInfo* raw_info_opt,
                        PipeState& out_state,
                        BtGradeMeta& out_meta,
                        std::string& err);

// Reads and lowers a `.btgrade` file.
bool load_btgrade_file(const std::string& path,
                       const RawImageInfo* raw_info_opt,
                       PipeState& out_state,
                       BtGradeMeta& out_meta,
                       std::string& err);

// Shared GRADE_* boundary formatting & file reading helpers used across
// btgrade_codec, btgrade_boundary, and CLI adapters.
std::string format_grade_error(const char* code, const std::string& detail);
std::string extract_grade_error_code(const std::string& err,
                                     const char* fallback_code = "GRADE_VALIDATION_FAILED");
bool read_text_file(const std::string& path,
                    std::string& out,
                    std::string& err,
                    const char* missing_code = "GRADE_NOT_FOUND",
                    const char* io_code = "GRADE_IO_ERROR");

// Parses top-level `.btgrade` metadata fields (`source`, `graph_hash`, `parent`,
// `ledger_head`, `exif_orientation`, `output`, `view`, `metadata`) from an
// already-parsed JSON root object.
struct JsonVal;
BtGradeMeta parse_btgrade_meta(const JsonVal& root, int32_t default_version = kBtGradeVersion);

// Emits a complete `.btgrade` envelope given the already-serialized inner op
// list (text inside `[...]`) and metadata.
std::string emit_btgrade_from_ops_json(const std::string& ops_inner_json, const BtGradeMeta& meta);

// Convenience metadata builder for a freshly computed grade being written back
// to disk (CLI / studio kernel / daemon). Fills source identity from the loaded
// RAW info and the render hints from the requested output.
BtGradeMeta make_btgrade_meta(const RawImageInfo& info,
                              const std::string& output_path,
                              int quality,
                              int bit_depth);

// Emits the shared `"source": { ... }` object (no trailing comma): one writer
// for the codec and the studio boundary, so the hashed source tuple is written
// identically by both.
std::string emit_btgrade_source_json(const BtGradeMeta& meta);

// Emits a complete `.btgrade` document from a live PipeState + metadata.
std::string emit_btgrade_document(const PipeState& state, const BtGradeMeta& meta);

// Atomically writes a `.btgrade` file (temp file + rename).
bool write_btgrade_file(const std::string& path,
                        const PipeState& state,
                        const BtGradeMeta& meta,
                        std::string& err);

// JSON Schema of the `.btgrade` document (published by `blazingtable schema`).
std::string get_btgrade_schema();

}  // namespace bt
