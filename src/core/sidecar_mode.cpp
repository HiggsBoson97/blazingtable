#include "core/sidecar_mode.h"

#include <cctype>

namespace bt {

bool parse_sidecar_mode(const std::string& s, SidecarMode& out) {
  std::string k;
  k.reserve(s.size());
  for (const unsigned char c : s) {
    if (c > 0x7f) return false;  // no locale-folded non-ASCII aliases
    k.push_back(static_cast<char>(std::tolower(c)));
  }
  if (k == "btgrade") {
    out = SidecarMode::BtGrade;
    return true;
  }
  if (k == "xmp") {
    out = SidecarMode::Xmp;
    return true;
  }
  if (k == "both") {
    out = SidecarMode::Both;
    return true;
  }
  return false;
}

const char* sidecar_mode_name(SidecarMode m) {
  switch (m) {
    case SidecarMode::BtGrade: return "btgrade";
    case SidecarMode::Xmp: return "xmp";
    case SidecarMode::Both: return "both";
  }
  return "btgrade";
}

std::string sidecar_path_for(const std::string& source_path, const std::string& ext) {
  size_t first = 0;
  while (first < ext.size() && ext[first] == '.') ++first;
  if (first == ext.size()) return source_path;
  return source_path + "." + ext.substr(first);
}

}  // namespace bt
