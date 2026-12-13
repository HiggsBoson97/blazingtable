#pragma once

#include <cstdint>
#include <string>

namespace bt {

// ---------------------------------------------------------------------------
// DNG 1.4 colour calibration.
//
// A DNG may carry TWO colorimetric calibrations taken under two different
// illuminants.  The reference renderer interpolates between them in
// temperature/slope space for the light that actually exposed the frame, then
// builds one camera->XYZ(D50) matrix from either the *forward matrices* (exact
// PCS mapping, preferred) or the *color matrices* (XYZ->camera, inverted).
//
// Baking a single D65 matrix (what a static per-camera conversion table does)
// is only correct under D65 light: on a warm floodlight frame it collapses the
// red/green response and drags skin a* towards yellow-green.  This module keeps
// the raw dual-illuminant data on `RawImageInfo` so the engine can rebuild the
// matrix for the illuminant *of the frame* — and for a user WB override.
//
// Tags handled (all optional, all bounds-checked):
//   0xC621 ColorMatrix1            0xC622 ColorMatrix2
//   0xC623 CameraCalibration1      0xC624 CameraCalibration2
//   0xC627 AnalogBalance           0xC628 AsShotNeutral
//   0xC629 AsShotWhiteXY           0xC62A BaselineExposure
//   0xC65A CalibrationIlluminant1  0xC65B CalibrationIlluminant2
//   0xC714 ForwardMatrix1          0xC715 ForwardMatrix2
// ---------------------------------------------------------------------------
struct DngColorProfile {
  bool valid = false;             // ColorMatrix1 present
  bool has_dual = false;          // ColorMatrix1 + ColorMatrix2 (two illuminants)
  bool has_forward = false;       // ForwardMatrix1 present
  bool has_forward_dual = false;  // both forward matrices present
  bool has_calibration = false;   // CameraCalibration1/2 present
  bool has_as_shot_neutral = false;
  bool has_baseline_exposure = false;
  bool from_tiff = false;         // tags came from the direct TIFF walker

  int32_t illuminant1 = 0;  // EXIF LightSource code (0 = unspecified)
  int32_t illuminant2 = 0;
  float cct1 = 0.0f;        // K resolved from illuminant1 (0 = unknown)
  float cct2 = 0.0f;        // K resolved from illuminant2 (0 = unknown)

  // Row-major 3x3. ColorMatrixN maps XYZ (reference) -> camera channels.
  float color_matrix1[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
  float color_matrix2[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
  // Row-major 3x3. ForwardMatrixN maps white-balanced camera -> XYZ (D50).
  float forward_matrix1[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};
  float forward_matrix2[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};
  // Row-major 3x3 per-illuminant sensor calibration (usually near identity).
  float calibration1[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
  float calibration2[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};

  float analog_balance[3] = {1.0f, 1.0f, 1.0f};
  float as_shot_neutral[3] = {1.0f, 1.0f, 1.0f};
  float baseline_exposure = 0.0f;  // EV (TIFF 0xC62A)

  // Diagnostics for the as-shot solve (0 when not solved).
  float frame_cct = 0.0f;
  float frame_tint = 0.0f;
  float frame_weight1 = 0.0f;  // 1 = pure illuminant 1, 0 = pure illuminant 2
};

// EXIF LightSource code -> calibration CCT in kelvin (0 when unrecognised).
float dng_illuminant_cct(int32_t light_source);

// Minimal bounds-checked TIFF/IFD0 reader for the DNG colour tags above.
// Returns true when a usable ColorMatrix1 was found. Never throws.
bool dng_read_tiff_color(const std::string& path, DngColorProfile& out);

// Camera RGB -> linear Rec2020 (D65) for the frame white given by `neutral`
// (camera-space as-shot neutral, any positive scale). `neutral` is the value
// the pipeline will *drive to white* after the white-balance gains are applied,
// so an overridden WB adapts the matrix to the illuminant it implies instead of
// staying pinned at the shot illuminant.
//
// Rows are normalised so a neutral sensor value maps to Rec2020 white
// (R = G = B) exactly, then scaled by 2^BaselineExposure so the DNG reference
// exposure is honoured in scene-linear FP32. Returns false when the profile
// cannot produce a finite, invertible mapping.
bool dng_camera_to_rec2020(const DngColorProfile& profile, const float neutral[3],
                           float out_rec2020[9]);

// 2^BaselineExposure, clamped to a sane range. 1.0 when the tag is absent.
float dng_baseline_scale(const DngColorProfile& profile);

// Solves the illuminant the given camera neutral implies: correlated colour
// temperature (K), tint, and the interpolation weight towards illuminant 1
// (1 = pure illuminant 1, 0 = pure illuminant 2). Diagnostics only.
bool dng_frame_solve(const DngColorProfile& profile, const float neutral[3],
                     float& out_cct, float& out_tint, float& out_weight1);

}  // namespace bt
