#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace bt {

// A parsed `.cube` 3D LUT, packed RGBA32F and ready for a Metal 3D texture.
//
// This is the ONLY external creative-look format Blazingtable reads. There is no
// proprietary style format: a look is a `.cube` referenced by the `lut3d` op in a
// `.btgrade` sidecar, so it round-trips through `--edit-json`, the grade codec and
// the agent RPC without a second parser.
struct CubeLut3D {
  uint32_t size = 0;  // N (N x N x N)
  float domain_min[3] = {0.f, 0.f, 0.f};
  float domain_max[3] = {1.f, 1.f, 1.f};
  // RGBA32F packed (size^3 * 4 floats) ready for Metal texture3d upload
  std::vector<float> rgba;
};

// Parses a standard Adobe / Iridas .cube 3D LUT file.
bool load_cube_lut3d(const std::string& path, CubeLut3D& out, std::string& err);

}  // namespace bt
