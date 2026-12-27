#pragma once

// =============================================================================
// Blazingtable P18 Track C — Apple ColorSync ICC Soft-Proofing 3D LUT
//
// Builds a cached 33 x 33 x 33 FP32 3D LUT (RGBA32Float) with pure Apple
// ColorSync / CoreGraphics / Accelerate:
//
//   * .rgb = working linear Rec.2020 RGB converted through the target ICC
//            profile (sRGB, Display P3, AdobeRGB, Rec.2020 or any .icc/.icm)
//            and encoded with that profile's own transfer curve.
//   * .a   = round-trip gamut clip distance in linear Rec.2020 (forward into
//            the target profile and back). ~0 for in-gamut colour, large when
//            the target profile clips the colour -> the Metal out-of-gamut
//            warning overlay threshold.
//
// Zero third-party colour libraries: no lcms2, no littleCMS, no colord.
// =============================================================================

#include <cstdint>
#include <string>
#include <vector>

namespace bt {

struct SoftProofLut {
  static constexpr int kSize = 33;
  static constexpr size_t kTexels = size_t(kSize) * kSize * kSize;
  // RGBA32Float, index ((b * 33 + g) * 33 + r) * 4. Texture3D: x=r, y=g, z=b.
  std::vector<float> rgba;
  std::string profile_label;   // "srgb" | "display-p3" | "adobe-rgb" | "rec2020" | "<icc path>"
  std::string icc_file;        // resolved custom profile path ("" for built-ins)
  int32_t intent = 0;          // 0=perceptual 1=relative_colorimetric 2=saturation 3=absolute
  bool gamut_valid = false;    // false -> identity fallback (out-of-gamut metric unavailable)
};

// Canonicalizes --soft-proof / soft_proof_icc_path input:
//   "srgb" | "display-p3" | "adobe-rgb" | "rec2020" | "/path/to.icc" | "/path/to.icm"
// Aliases (p3, display_p3, adobergb, rec.2020, bt2020, ...) are accepted.
// Fails loudly on a missing/unreadable profile path.
bool softproof_resolve_target(const std::string& target, const std::string& icc_path,
                              std::string& label, std::string& icc_file, std::string& err);

// Builds (or returns the cached) 33^3 FP32 soft-proof 3D LUT for the target.
bool softproof_build_lut(const std::string& target, const std::string& icc_path, int32_t intent,
                         SoftProofLut& out, std::string& err);

// Identity fallback (linear Rec.2020 passthrough, .a = 0) when no profile is available.
SoftProofLut softproof_identity_lut();

void softproof_clear_cache();

}  // namespace bt
