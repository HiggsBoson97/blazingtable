#pragma once

#include "core/types.h"
#include <string>
#include <vector>

namespace bt {

struct XmpParseOptions {
  UnsupportedPolicy unsupported_policy = UnsupportedPolicy::Error;
  // Optional sensor dimensions (post-rawprepare) to validate rasterfile dimensions early
  uint32_t expected_sensor_w = 0;
  uint32_t expected_sensor_h = 0;
  // Optional raster root folder override (--conf plugins/darkroom/rasterfile/root=...)
  std::string raster_root_override;
  // Optional directory containing the XMP file (for relative path resolution)
  std::string base_dir;
};

// Low-level darktable binary blob helpers shared with xmp_codec
std::vector<uint8_t> decode_dt_blob(const std::string& input);
std::string encode_dt_blob_gz(const std::vector<uint8_t>& raw);
std::string encode_dt_blob_hex(const std::vector<uint8_t>& raw);

// Parses a darktable 5.6 / 5.7 .xmp sidecar (including gzXX zlib+base64 binary
// iop_params, blendop_params v14, masks_history, and iop_order_list) into PipeState.
// Respects strict fail-loud policy and records structured diagnostics in state.diagnostics.
bool parse_darktable_xmp(const std::string& xmp_path,
                         PipeState& state,
                         std::string& err,
                         const XmpParseOptions& opts = {});

// Parse from an in-memory XML string (used by JSON->XMP compiler and validation).
bool parse_darktable_xmp_string(const std::string& xml_content,
                                PipeState& state,
                                std::string& err,
                                const XmpParseOptions& opts = {});

// Checks whether an operation name and modversion are supported by Blazingtable v0.2.0.
bool is_supported_operation(const std::string& op, int32_t modversion);

}  // namespace bt
