/// P28-B2 — portable C++20 ICC soft-proof surface for headless Linux (zero Apple frameworks).
///
/// WHAT THIS IS: the canonical profile-target resolution and the identity 33^3 LUT, byte
/// identical to the Apple implementation so a caller parses the same labels and gets the
/// same identity grid.
///
/// WHAT THIS IS NOT: an ICC transform. Building a soft-proof LUT needs a colour engine, and
/// Linux has none here — lcms2 and colord are banned dependencies (AGENTS.md invariant 1/2)
/// and Apple ColorSync only exists on macOS. `softproof_build_lut` therefore fails loud with
/// SOFT_PROOF_UNSUPPORTED_ON_LINUX instead of returning an identity LUT that would tell a
/// user their out-of-gamut warning is clean.

#include "silicon/icc_softproof.h"

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <mutex>
#include <unordered_map>

namespace bt {

namespace {

constexpr int kN = SoftProofLut::kSize;

std::string lower_trim(const std::string& s) {
  std::string out;
  out.reserve(s.size());
  for (char c : s) {
    if (c == ' ' || c == '\t' || c == '\n' || c == '\r') continue;
    out.push_back(char(std::tolower(static_cast<unsigned char>(c))));
  }
  return out;
}

bool looks_like_path(const std::string& s) {
  if (s.find('/') != std::string::npos) return true;
  if (s.find('.') != std::string::npos) {
    std::string ext = s.substr(s.find_last_of('.'));
    for (char& c : ext) c = char(std::tolower(static_cast<unsigned char>(c)));
    return ext == ".icc" || ext == ".icm";
  }
  return false;
}

std::mutex& cache_mutex() {
  static std::mutex m;
  return m;
}

std::unordered_map<std::string, SoftProofLut>& lut_cache() {
  static std::unordered_map<std::string, SoftProofLut> c;
  return c;
}

}  // namespace

SoftProofLut softproof_identity_lut() {
  SoftProofLut lut;
  lut.rgba.assign(SoftProofLut::kTexels * 4, 0.0f);
  lut.profile_label = "identity";
  lut.gamut_valid = false;
  const float inv = 1.0f / float(kN - 1);
  for (int b = 0; b < kN; ++b) {
    for (int g = 0; g < kN; ++g) {
      for (int r = 0; r < kN; ++r) {
        float* t = &lut.rgba[size_t((b * kN + g) * kN + r) * 4];
        t[0] = float(r) * inv;
        t[1] = float(g) * inv;
        t[2] = float(b) * inv;
        t[3] = 0.0f;
      }
    }
  }
  return lut;
}

bool softproof_resolve_target(const std::string& target, const std::string& icc_path,
                              std::string& label, std::string& icc_file, std::string& err) {
  label.clear();
  icc_file.clear();
  auto file_exists = [](const std::string& p) {
    FILE* fp = std::fopen(p.c_str(), "rb");
    if (!fp) return false;
    std::fclose(fp);
    return true;
  };
  if (!icc_path.empty()) {
    if (!looks_like_path(icc_path) || !file_exists(icc_path)) {
      err = "SOFT_PROOF_PROFILE_UNREADABLE: ICC profile not found '" + icc_path + "'";
      return false;
    }
    icc_file = icc_path;
    label = icc_path;
    return true;
  }
  const std::string raw = target;
  if (raw.empty()) {
    err = "SOFT_PROOF_PROFILE_UNKNOWN: no soft-proof profile given (expected srgb|display-p3|adobe-rgb|rec2020|/path.icc)";
    return false;
  }
  if (looks_like_path(raw)) {
    if (!file_exists(raw)) {
      err = "SOFT_PROOF_PROFILE_UNREADABLE: ICC profile not found '" + raw + "'";
      return false;
    }
    icc_file = raw;
    label = raw;
    return true;
  }
  const std::string key = lower_trim(raw);
  if (key == "srgb") { label = "srgb"; return true; }
  if (key == "display-p3" || key == "displayp3" || key == "display_p3" || key == "p3") {
    label = "display-p3"; return true;
  }
  if (key == "adobe-rgb" || key == "adobergb" || key == "adobe_rgb" || key == "adobe") {
    label = "adobe-rgb"; return true;
  }
  if (key == "rec2020" || key == "rec.2020" || key == "rec_2020" || key == "bt2020" ||
      key == "lin_rec2020" || key == "linear-rec2020") {
    label = "rec2020"; return true;
  }
  err = "SOFT_PROOF_PROFILE_UNKNOWN: unsupported soft-proof target '" + raw +
        "' (expected srgb|display-p3|adobe-rgb|rec2020|/path/to.icc)";
  return false;
}

bool softproof_build_lut(const std::string& target, const std::string& icc_path, int32_t intent,
                         SoftProofLut& out, std::string& err) {
  std::string label, icc_file;
  if (!softproof_resolve_target(target, icc_path, label, icc_file, err)) return false;
  if (intent < 0 || intent > 3) intent = 0;
  const std::string cache_key = label + "|" + icc_file + "|" + std::to_string(intent);
  {
    std::lock_guard<std::mutex> lk(cache_mutex());
    auto it = lut_cache().find(cache_key);
    if (it != lut_cache().end()) {
      out = it->second;
      return true;
    }
  }
  err = "SOFT_PROOF_UNSUPPORTED_ON_LINUX: no ICC colour transform engine on this platform "
        "(Apple ColorSync is macOS only and lcms2/colord are banned), so the 33^3 "
        "soft-proof LUT for '" + label + "' cannot be built honestly";
  return false;
}

void softproof_clear_cache() {
  std::lock_guard<std::mutex> lk(cache_mutex());
  lut_cache().clear();
}

}  // namespace bt
