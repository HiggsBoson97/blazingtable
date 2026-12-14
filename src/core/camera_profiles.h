#pragma once

#include "core/types.h"
#include <cstdint>
#include <string>

namespace bt {

// Built-in DNG 1.4 dual-illuminant calibration profile for native camera RAWs
// (e.g. Sony ARW) whose container does not embed DNG ColorMatrix/ForwardMatrix/
// BaselineExposure tags directly.
struct BuiltinCameraProfile {
  const char* make = nullptr;
  const char* model = nullptr;

  int32_t illuminant1 = 17;  // EXIF LightSource (17 = Standard Light A, 2856 K)
  int32_t illuminant2 = 21;  // EXIF LightSource (21 = D65, 6504 K)

  float color_matrix1[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
  float color_matrix2[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
  float forward_matrix1[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};
  float forward_matrix2[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};
  float calibration1[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
  float calibration2[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};

  float analog_balance[3] = {1.0f, 1.0f, 1.0f};
  float baseline_exposure = 0.0f;
  float baseline_exposure_offset = 0.0f;
  int32_t default_black_render = 0;  // 0 = Auto (DNG 1.4 viewing-flare toe)

  // Optional white-level override when the decoder's LUT peak exceeds the
  // reference DNG WhiteLevel (e.g. Sony ARW 6.0 LLVC3 peak 39002 vs 32800 on
  // ILCE-7M5). Applied only when info.white > white_level_override.
  float white_level_override = 0.0f;
};

// Returns the built-in profile matching (make, model) case-insensitively after
// ASCII whitespace trimming, or nullptr when no built-in profile is registered.
const BuiltinCameraProfile* find_builtin_camera_profile(const std::string& make,
                                                        const std::string& model);

// Populates `info.dng` with dual-illuminant calibration matrices, calibration
// diagonals, baseline exposure, default_black_render, and `as_shot_neutral`
// derived from `info.wb_mul`, and clamps `info.white` to `white_level_override`
// when `info.white > white_level_override`. Also updates `info.cam_to_rec2020`.
//
// No-op (returns false) if `info.dng.valid` is already true (so embedded DNG
// tags are never overwritten) or if no profile matches (make, model).
bool apply_builtin_camera_profile(const std::string& make,
                                  const std::string& model,
                                  RawImageInfo& info);

}  // namespace bt
