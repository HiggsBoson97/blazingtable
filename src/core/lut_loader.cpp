#include "core/lut_loader.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <sstream>

namespace bt {

bool load_cube_lut3d(const std::string& path, CubeLut3D& out, std::string& err) {
  out = CubeLut3D{};
  std::ifstream ifs(path);
  if (!ifs) {
    err = "Cannot open .cube 3D LUT file: " + path;
    return false;
  }
  std::string line;
  std::vector<float> triplets;
  while (std::getline(ifs, line)) {
    auto hash = line.find('#');
    if (hash != std::string::npos) line = line.substr(0, hash);
    size_t a = line.find_first_not_of(" \t\r\n");
    if (a == std::string::npos) continue;
    line = line.substr(a);
    std::istringstream ss(line);
    std::string tok;
    ss >> tok;
    if (tok == "TITLE") continue;
    if (tok == "LUT_3D_SIZE") {
      ss >> out.size;
      if (out.size < 2 || out.size > 129) {
        err = "Invalid LUT_3D_SIZE (" + std::to_string(out.size) + ") in " + path;
        return false;
      }
      triplets.reserve(size_t(out.size) * out.size * out.size * 3);
    } else if (tok == "DOMAIN_MIN" || tok == "DOMAIN_MAX") {
      float domain[3] = {0.f, 0.f, 0.f};
      if (!(ss >> domain[0] >> domain[1] >> domain[2]) ||
          !std::isfinite(domain[0]) || !std::isfinite(domain[1]) || !std::isfinite(domain[2])) {
        err = "Invalid or non-finite " + tok + " in .cube 3D LUT: " + path;
        return false;
      }
      for (int i = 0; i < 3; ++i) {
        (tok == "DOMAIN_MIN" ? out.domain_min : out.domain_max)[i] = domain[i];
      }
    } else if (tok == "LUT_1D_SIZE") {
      err = "1D .cube LUTs are not supported in lut3d: " + path;
      return false;
    } else {
      // Numeric RGB triplet. `std::stof` accepts "nan" and "inf", so a non-finite
      // entry is rejected here instead of poisoning every pixel the LUT touches.
      float r = 0.f, g = 0.f, b = 0.f;
      bool is_triplet = false;
      try {
        r = std::stof(tok);
        is_triplet = bool(ss >> g >> b);
      } catch (...) {
        // Ignore unknown metadata keywords
      }
      if (is_triplet) {
        if (!std::isfinite(r) || !std::isfinite(g) || !std::isfinite(b)) {
          err = "Non-finite entry in .cube 3D LUT: " + path;
          return false;
        }
        triplets.push_back(r);
        triplets.push_back(g);
        triplets.push_back(b);
      }
    }
  }
  const size_t expected = size_t(out.size) * out.size * out.size;
  if (out.size == 0 || triplets.size() < expected * 3) {
    err = "Truncated or invalid .cube 3D LUT (" + std::to_string(triplets.size() / 3) +
          " entries, expected " + std::to_string(expected) + "): " + path;
    return false;
  }
  out.rgba.resize(expected * 4);
  for (size_t i = 0; i < expected; ++i) {
    out.rgba[i * 4 + 0] = triplets[i * 3 + 0];
    out.rgba[i * 4 + 1] = triplets[i * 3 + 1];
    out.rgba[i * 4 + 2] = triplets[i * 3 + 2];
    out.rgba[i * 4 + 3] = 1.0f;
  }
  return true;
}

}  // namespace bt
