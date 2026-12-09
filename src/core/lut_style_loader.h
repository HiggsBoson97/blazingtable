#pragma once

#include "core/types.h"
#include "core/xmp_parser.h"
#include <cstdint>
#include <string>
#include <vector>

namespace bt {

struct CubeLut3D {
  uint32_t size = 0;  // N (N x N x N)
  float domain_min[3] = {0.f, 0.f, 0.f};
  float domain_max[3] = {1.f, 1.f, 1.f};
  // RGBA32F packed (size^3 * 4 floats) ready for Metal texture3d upload
  std::vector<float> rgba;
};

// Parses a standard Adobe / Iridas .cube 3D LUT file.
bool load_cube_lut3d(const std::string& path, CubeLut3D& out, std::string& err);

// Resolves & applies a darktable .dtstyle XML file (--style <name|path.dtstyle>).
// Searches explicit path, $BLAZINGTABLE_STYLES, and ~/.local/share/blazingtable/styles/.
bool apply_dtstyle_file(const std::string& style_name_or_path,
                        bool overwrite,
                        PipeState& state,
                        std::string& err,
                        const XmpParseOptions& opts = {});

// Converts a darktable .dtstyle file into a canonical darktable XMP history
// document WITHOUT touching a PipeState. The Studio Kernel reuses this so
// `style.apply` and `blazingtable-cli --style` replay the exact same ops.
bool dtstyle_to_xmp_string(const std::string& style_name_or_path,
                           std::string& out_xmp_xml,
                           std::string& err);

}  // namespace bt
