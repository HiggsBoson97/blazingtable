// =============================================================================
// Blazingtable P18 Track C — Apple ColorSync ICC Soft-Proofing 3D LUT
//
// Pure ColorSync / CoreGraphics / Accelerate. No lcms2, no third-party colour
// library, no subprocess. Pinned -fno-fast-math so the gamut-distance guards
// run on real IEEE-754 values.
// =============================================================================

#include "silicon/icc_softproof.h"

#import <Foundation/Foundation.h>
#include <Accelerate/Accelerate.h>
#include <CoreGraphics/CoreGraphics.h>

#include <algorithm>
#include <cmath>
#include <cstring>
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

CGColorSpaceRef create_working_linear_space() {
  return CGColorSpaceCreateWithName(kCGColorSpaceExtendedLinearITUR_2020);
}

CGColorSpaceRef create_target_space(const std::string& label, const std::string& icc_file, std::string& err) {
  if (!icc_file.empty()) {
    NSData* data = [NSData dataWithContentsOfFile:[NSString stringWithUTF8String:icc_file.c_str()]];
    if (!data || data.length == 0) {
      err = "SOFT_PROOF_PROFILE_UNREADABLE: cannot read ICC profile '" + icc_file + "'";
      return nullptr;
    }
    CGColorSpaceRef cs = CGColorSpaceCreateWithICCData((__bridge CFDataRef)data);
    if (!cs) {
      err = "SOFT_PROOF_PROFILE_INVALID: not a usable ICC profile '" + icc_file + "'";
      return nullptr;
    }
    return cs;
  }
  if (label == "display-p3") {
    CGColorSpaceRef cs = CGColorSpaceCreateWithName(kCGColorSpaceDisplayP3);
    if (cs) return cs;
  } else if (label == "adobe-rgb") {
    CGColorSpaceRef cs = CGColorSpaceCreateWithName(kCGColorSpaceAdobeRGB1998);
    if (cs) return cs;
  } else if (label == "rec2020") {
    CGColorSpaceRef cs = CGColorSpaceCreateWithName(kCGColorSpaceITUR_2020);
    if (cs) return cs;
  } else if (label == "srgb") {
    CGColorSpaceRef cs = CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
    if (cs) return cs;
  }
  err = "SOFT_PROOF_PROFILE_UNKNOWN: unsupported built-in target '" + label + "'";
  return nullptr;
}

CGColorRenderingIntent to_cg_intent(int32_t intent) {
  switch (intent) {
    case 1: return kCGRenderingIntentRelativeColorimetric;
    case 2: return kCGRenderingIntentSaturation;
    case 3: return kCGRenderingIntentAbsoluteColorimetric;
    default: return kCGRenderingIntentPerceptual;
  }
}

vImage_CGImageFormat float_rgba_format(CGColorSpaceRef cs) {
  vImage_CGImageFormat fmt = {};
  fmt.bitsPerComponent = 32;
  fmt.bitsPerPixel = 128;
  fmt.colorSpace = cs;
  fmt.bitmapInfo = CGBitmapInfo(uint32_t(kCGImageAlphaNoneSkipLast) | uint32_t(kCGBitmapFloatComponents) |
                                 uint32_t(kCGBitmapByteOrder32Little));
  fmt.version = 0;
  fmt.decode = nullptr;
  fmt.renderingIntent = kCGRenderingIntentDefault;
  return fmt;
}

bool convert_buffer(CGColorSpaceRef from_space, CGColorSpaceRef to_space, CGColorRenderingIntent intent,
                    const float* src, float* dst, size_t pixels, std::string& err) {
  CGColorConversionInfoRef info = CGColorConversionInfoCreateFromList(
      nullptr, from_space, kCGColorConversionTransformFromSpace, intent,
      to_space, kCGColorConversionTransformToSpace, intent, nullptr);
  if (!info) {
    err = "SOFT_PROOF_CONVERSION_FAILED: ColorSync could not build a conversion path";
    return false;
  }
  vImage_CGImageFormat in_fmt = float_rgba_format(from_space);
  vImage_CGImageFormat out_fmt = float_rgba_format(to_space);
  vImage_Error verr = kvImageNoError;
  vImageConverterRef conv = vImageConverter_CreateWithCGColorConversionInfo(
      info, &in_fmt, &out_fmt, nullptr, kvImageNoFlags, &verr);
  CFRelease(info);
  if (!conv || verr != kvImageNoError) {
    err = "SOFT_PROOF_CONVERSION_FAILED: vImage could not create an ICC converter (vImage error " +
          std::to_string(int(verr)) + ")";
    if (conv) vImageConverter_Release(conv);
    return false;
  }
  // Lay the 33^3 grid out as width = N*N (g*N + r) and height = N (b).
  const size_t width = size_t(kN) * size_t(kN);
  const size_t height = size_t(kN);
  vImage_Buffer src_buf{};
  src_buf.data = const_cast<float*>(src);
  src_buf.width = width;
  src_buf.height = height;
  src_buf.rowBytes = width * sizeof(float) * 4;
  vImage_Buffer dst_buf{};
  dst_buf.data = dst;
  dst_buf.width = width;
  dst_buf.height = height;
  dst_buf.rowBytes = width * sizeof(float) * 4;
  verr = vImageConvert_AnyToAny(conv, &src_buf, &dst_buf, nullptr, kvImageNoFlags);
  vImageConverter_Release(conv);
  if (verr != kvImageNoError) {
    err = "SOFT_PROOF_CONVERSION_FAILED: ColorSync conversion failed (vImage error " +
          std::to_string(int(verr)) + ")";
    return false;
  }
  (void)pixels;
  return true;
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
  if (!icc_path.empty()) {
    if (!looks_like_path(icc_path) || ![[NSFileManager defaultManager]
            fileExistsAtPath:[NSString stringWithUTF8String:icc_path.c_str()]]) {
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
    if (![[NSFileManager defaultManager] fileExistsAtPath:[NSString stringWithUTF8String:raw.c_str()]]) {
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

  @autoreleasepool {
    CGColorSpaceRef src_space = create_working_linear_space();
    if (!src_space) {
      err = "SOFT_PROOF_CONVERSION_FAILED: linear Rec.2020 working space unavailable";
      return false;
    }
    CGColorSpaceRef dst_space = create_target_space(label, icc_file, err);
    if (!dst_space) {
      CGColorSpaceRelease(src_space);
      return false;
    }

    const size_t texels = SoftProofLut::kTexels;
    std::vector<float> grid(texels * 4, 0.0f);
    std::vector<float> proof(texels * 4, 0.0f);
    std::vector<float> back(texels * 4, 0.0f);
    const float inv = 1.0f / float(kN - 1);
    for (int b = 0; b < kN; ++b) {
      for (int g = 0; g < kN; ++g) {
        for (int r = 0; r < kN; ++r) {
          float* t = &grid[size_t((b * kN + g) * kN + r) * 4];
          t[0] = float(r) * inv;
          t[1] = float(g) * inv;
          t[2] = float(b) * inv;
          t[3] = 1.0f;
        }
      }
    }

    const CGColorRenderingIntent cg_intent = to_cg_intent(intent);
    bool ok = convert_buffer(src_space, dst_space, cg_intent, grid.data(), proof.data(), texels, err);
    if (ok) {
      ok = convert_buffer(dst_space, src_space, cg_intent, proof.data(), back.data(), texels, err);
    }
    CGColorSpaceRelease(src_space);
    CGColorSpaceRelease(dst_space);
    if (!ok) return false;

    SoftProofLut lut;
    lut.rgba.assign(texels * 4, 0.0f);
    lut.profile_label = label;
    lut.icc_file = icc_file;
    lut.intent = intent;
    lut.gamut_valid = true;
    for (size_t i = 0; i < texels; ++i) {
      const float* p = &proof[i * 4];
      const float* k = &back[i * 4];
      const float* s = &grid[i * 4];
      float* t = &lut.rgba[i * 4];
      float rgb[3] = {p[0], p[1], p[2]};
      for (int c = 0; c < 3; ++c) {
        if (!std::isfinite(rgb[c])) rgb[c] = s[c];
        rgb[c] = std::min(1.0f, std::max(0.0f, rgb[c]));
      }
      float dist = 0.0f;
      for (int c = 0; c < 3; ++c) {
        const float bv = std::isfinite(k[c]) ? k[c] : s[c];
        dist = std::max(dist, std::fabs(s[c] - bv));
      }
      if (!std::isfinite(dist)) dist = 0.0f;
      t[0] = rgb[0]; t[1] = rgb[1]; t[2] = rgb[2];
      t[3] = std::min(1.0f, std::max(0.0f, dist));
    }

    std::lock_guard<std::mutex> lk(cache_mutex());
    lut_cache()[cache_key] = lut;
    out = std::move(lut);
    return true;
  }
}

void softproof_clear_cache() {
  std::lock_guard<std::mutex> lk(cache_mutex());
  lut_cache().clear();
}

}  // namespace bt
