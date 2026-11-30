#pragma once

#include "core/types.h"
#include <string>

namespace bt {

// Parses a real darktable 5.7 .xmp sidecar (including gzXX zlib+base64 binary
// iop_params, blendop_params, and masks_history) into PipeState.
bool parse_darktable_xmp(const std::string& xmp_path,
                         PipeState& state,
                         std::string& err);

}  // namespace bt
