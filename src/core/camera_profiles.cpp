#include "core/camera_profiles.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstring>

namespace bt {
namespace {

inline bool f32_bits_finite(uint32_t bits) {
  return ((bits >> 23) & 0xFFu) != 0xFFu;
}

inline bool f32_is_finite(float v) {
  uint32_t bits = 0;
  std::memcpy(&bits, &v, sizeof(bits));
  return f32_bits_finite(bits) && std::isfinite(v);
}

std::string normalize_token(const std::string& s) {
  size_t begin = 0;
  while (begin < s.size() && std::isspace(static_cast<unsigned char>(s[begin]))) ++begin;
  size_t end = s.size();
  while (end > begin && std::isspace(static_cast<unsigned char>(s[end - 1]))) --end;
  std::string out;
  out.reserve(end - begin);
  for (size_t i = begin; i < end; ++i) {
    out.push_back(static_cast<char>(std::toupper(static_cast<unsigned char>(s[i]))));
  }
  return out;
}

bool make_matches(const std::string& norm_make, const char* target_make) {
  if (!target_make) return false;
  const std::string norm_target = normalize_token(target_make);
  if (norm_make == norm_target) return true;
  // Some EXIF writers use "SONY CORPORATION" instead of "SONY".
  if (norm_target == "SONY" && norm_make.rfind("SONY", 0) == 0) return true;
  return false;
}

// Adobe DNG 1.4 dual-illuminant camera profiles (public calibration tags).
constexpr BuiltinCameraProfile kBuiltinCameraProfiles[] = {
    // Sony A7 V (ILCE-7M5) — verified against Adobe DNG Converter 1.4 tags
    {
        "SONY",
        "ILCE-7M5",
        17,  // Standard Light A (2856 K)
        21,  // D65 (6504 K)
        {0.8784f, -0.4791f, 0.1177f, -0.3468f, 1.0693f, 0.3213f, 0.0009f, 0.0507f, 0.7395f},
        {0.7460f, -0.2365f, -0.0588f, -0.5687f, 1.3442f, 0.2474f, -0.0624f, 0.1156f, 0.6584f},
        {0.6187f, 0.3611f, -0.0155f, 0.1834f, 0.9657f, -0.1491f, -0.0252f, -0.2037f, 1.0540f},
        {0.6721f, 0.3384f, -0.0462f, 0.2828f, 0.9601f, -0.2428f, 0.0075f, -0.0866f, 0.9042f},
        {0.9991f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 0.9912f},
        {0.9991f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 0.9912f},
        {1.0f, 1.0f, 1.0f},
        0.35f,   // BaselineExposure (+0.35 EV)
        0.0f,    // BaselineExposureOffset
        0,       // DefaultBlackRender (0 = Auto viewing-flare toe)
        32800.0f // ARW 6.0 LLVC3 peak 39002 -> Adobe DNG WhiteLevel 32800 parity
    },
};

bool all_finite_9(const float m[9]) {
  for (int i = 0; i < 9; ++i) {
    if (!f32_is_finite(m[i])) return false;
  }
  return true;
}

}  // namespace

const BuiltinCameraProfile* find_builtin_camera_profile(const std::string& make,
                                                        const std::string& model) {
  const std::string norm_make = normalize_token(make);
  const std::string norm_model = normalize_token(model);
  if (norm_make.empty() || norm_model.empty()) return nullptr;

  for (const auto& entry : kBuiltinCameraProfiles) {
    if (make_matches(norm_make, entry.make) &&
        norm_model == normalize_token(entry.model)) {
      return &entry;
    }
  }
  return nullptr;
}

bool apply_builtin_camera_profile(const std::string& make,
                                  const std::string& model,
                                  RawImageInfo& info) {
  // Never overwrite embedded DNG tags.
  if (info.dng.valid) return false;

  const BuiltinCameraProfile* entry = find_builtin_camera_profile(make, model);
  if (!entry) return false;

  if (!all_finite_9(entry->color_matrix1) || !all_finite_9(entry->color_matrix2) ||
      !all_finite_9(entry->forward_matrix1) || !all_finite_9(entry->forward_matrix2) ||
      !all_finite_9(entry->calibration1) || !all_finite_9(entry->calibration2)) {
    return false;
  }

  DngColorProfile prof;
  prof.valid = true;
  prof.has_dual = true;
  prof.has_forward = true;
  prof.has_forward_dual = true;
  prof.has_calibration = true;
  prof.from_tiff = false;

  prof.illuminant1 = entry->illuminant1;
  prof.illuminant2 = entry->illuminant2;
  prof.cct1 = dng_illuminant_cct(prof.illuminant1);
  prof.cct2 = dng_illuminant_cct(prof.illuminant2);

  std::memcpy(prof.color_matrix1, entry->color_matrix1, sizeof(prof.color_matrix1));
  std::memcpy(prof.color_matrix2, entry->color_matrix2, sizeof(prof.color_matrix2));
  std::memcpy(prof.forward_matrix1, entry->forward_matrix1, sizeof(prof.forward_matrix1));
  std::memcpy(prof.forward_matrix2, entry->forward_matrix2, sizeof(prof.forward_matrix2));
  std::memcpy(prof.calibration1, entry->calibration1, sizeof(prof.calibration1));
  std::memcpy(prof.calibration2, entry->calibration2, sizeof(prof.calibration2));

  for (int i = 0; i < 3; ++i) {
    const float ab = entry->analog_balance[i];
    prof.analog_balance[i] = (f32_is_finite(ab) && ab > 0.0f) ? ab : 1.0f;
  }

  if (f32_is_finite(entry->baseline_exposure)) {
    prof.baseline_exposure = entry->baseline_exposure;
    prof.has_baseline_exposure = true;
  }
  if (f32_is_finite(entry->baseline_exposure_offset)) {
    prof.baseline_exposure_offset = entry->baseline_exposure_offset;
    prof.has_baseline_exposure_offset = (entry->baseline_exposure_offset != 0.0f);
  }
  prof.default_black_render = entry->default_black_render;
  prof.has_default_black_render = true;

  // Derive AsShotNeutral = 1 / wb_mul (with IEEE-754 finiteness + positive guard).
  // `info.wb_mul` is normalized to G = 1.0, matching Adobe DNG AsShotNeutral.
  float neutral[3] = {1.0f, 1.0f, 1.0f};
  bool wb_valid = true;
  for (int i = 0; i < 3; ++i) {
    const float w = info.wb_mul[i];
    if (!f32_is_finite(w) || !(w > 1e-6f)) {
      wb_valid = false;
      break;
    }
    neutral[i] = 1.0f / w;
  }
  if (wb_valid) {
    // Normalize so G == 1.0 when positive (identical convention to Adobe DNG).
    const float g = (f32_is_finite(neutral[1]) && neutral[1] > 1e-6f) ? neutral[1] : 1.0f;
    for (int i = 0; i < 3; ++i) {
      const float nv = neutral[i] / g;
      if (!f32_is_finite(nv) || !(nv > 1e-6f)) {
        wb_valid = false;
        break;
      }
      neutral[i] = nv;
    }
  }
  if (!wb_valid) {
    neutral[0] = 1.0f;
    neutral[1] = 1.0f;
    neutral[2] = 1.0f;
  }
  for (int i = 0; i < 3; ++i) prof.as_shot_neutral[i] = neutral[i];
  prof.has_as_shot_neutral = wb_valid;

  // Override white level for ARW 6.0 (raw_maximum > 32800 on ILCE-7M5) so
  // highlight scaling matches Adobe DNG Converter's WhiteLevel = 32800.
  if (f32_is_finite(entry->white_level_override) && entry->white_level_override > 0.0f &&
      f32_is_finite(info.white) && info.white > entry->white_level_override) {
    info.white = entry->white_level_override;
  }

  float cct = 0.0f, tint = 0.0f, weight1 = 0.0f;
  if (dng_frame_solve(prof, neutral, cct, tint, weight1)) {
    prof.frame_cct = cct;
    prof.frame_tint = tint;
    prof.frame_weight1 = weight1;
  }

  float dng_matrix[9];
  if (!dng_camera_to_rec2020(prof, neutral, dng_matrix)) {
    return false;
  }
  for (int i = 0; i < 9; ++i) {
    if (!f32_is_finite(dng_matrix[i])) return false;
  }

  info.dng = std::move(prof);
  std::memcpy(info.cam_to_rec2020, dng_matrix, sizeof(dng_matrix));
  return true;
}

}  // namespace bt
