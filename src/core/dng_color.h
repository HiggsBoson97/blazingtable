#pragma once

#include <cstdint>
#include <string>
#include <vector>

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
//   0xC6F9 ProfileHueSatMapDims    0xC6FA ProfileHueSatMapData1
//   0xC6FB ProfileHueSatMapData2   0xC6FC ProfileToneCurve
//   0xC714 ForwardMatrix1          0xC715 ForwardMatrix2
//   0xC725 ProfileLookTableDims    0xC726 ProfileLookTableData
//   0xC7A3 ProfileHueSatMapEncoding 0xC7A4 ProfileLookTableEncoding
//   0xC7A5 BaselineExposureOffset  0xC7A6 DefaultBlackRender
// ---------------------------------------------------------------------------
struct DngColorProfile {
  bool valid = false;             // ColorMatrix1 present
  bool has_dual = false;          // ColorMatrix1 + ColorMatrix2 (two illuminants)
  bool has_forward = false;       // ForwardMatrix1 present
  bool has_forward_dual = false;  // both forward matrices present
  bool has_calibration = false;   // CameraCalibration1/2 present
  bool has_as_shot_neutral = false;
  bool has_baseline_exposure = false;
  bool has_baseline_exposure_offset = false;
  bool has_default_black_render = false;
  bool has_hue_sat_map = false;
  bool has_hue_sat_map_dual = false;
  bool has_look_table = false;
  bool has_tone_curve = false;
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
  float baseline_exposure = 0.0f;         // EV (TIFF 0xC62A)
  float baseline_exposure_offset = 0.0f;  // EV (TIFF 0xC7A5)
  int32_t default_black_render = 0;       // 0 = Auto (DNG 1.4 default), 1 = None (TIFF 0xC7A6)

  // DNG 1.4 3D HSV tables (ProPhoto RGB HSV space, layout [v][h][s], 3 floats/entry:
  // deltaHueDeg, satScale, valScale).
  uint32_t hsm_dims[3] = {0, 0, 0};       // hueDivs, satDivs, valDivs
  uint32_t hsm_encoding = 0;              // 0 = Linear, 1 = sRGB
  std::vector<float> hsm_data1;
  std::vector<float> hsm_data2;

  uint32_t look_dims[3] = {0, 0, 0};      // hueDivs, satDivs, valDivs
  uint32_t look_encoding = 0;             // 0 = Linear, 1 = sRGB
  std::vector<float> look_data;

  // DNG 1.4 ProfileToneCurve: pairs (x0, y0, x1, y1, ...) in [0, 1] sRGB-encoded space.
  std::vector<float> tone_curve_xy;

  // Diagnostics for the as-shot solve (0 when not solved).
  float frame_cct = 0.0f;
  float frame_tint = 0.0f;
  float frame_weight1 = 0.0f;  // 1 = pure illuminant 1, 0 = pure illuminant 2
};

// Interpolates DNG 1.4 ProfileHueSatMapData1/2 for the frame illuminant weight
// (`weight1 = 1` -> illuminant 1, `0` -> illuminant 2) and packs into GPU float4
// entries (dHueDeg, satScale, valScale, 0). Returns false if no valid HSM exists.
bool dng_bake_hue_sat_map_f4(const DngColorProfile& profile, float weight1,
                             std::vector<float>& out_rgba);

// Packs DNG 1.4 ProfileLookTableData into GPU float4 entries (dHueDeg, satScale,
// valScale, 0). Returns false if no valid look table exists.
bool dng_bake_look_table_f4(const DngColorProfile& profile,
                            std::vector<float>& out_rgba);

// Evaluates DNG 1.4 ProfileToneCurve via monotonic cubic Hermite interpolation
// (Fritsch-Carlson) onto 257 uniform sRGB-encoded knots in [0, 1]. Returns false
// when no valid curve is present.
bool dng_bake_tone_curve_lut(const DngColorProfile& profile, float out_lut[257]);

// EXIF LightSource code -> calibration CCT in kelvin (0 when unrecognised).
float dng_illuminant_cct(int32_t light_source);

// Minimal bounds-checked TIFF/IFD0 reader for the DNG colour tags above.
// Returns true when a usable ColorMatrix1 was found. Never throws.
bool dng_read_tiff_color(const std::string& path, DngColorProfile& out);

// Embedded lens optical correction profile parsed from DNG OpcodeLists (1/2/3),
// Adobe DNGPrivateData ("SR2 " / "MakN"), Sony ARW SubIFD (0x7032/0x7035/0x7037),
// or Exif MakerNote (0x927C).
struct TiffOpticsData {
  bool has_dist = false;
  bool has_vig = false;
  bool has_tca = false;
  float k1 = 0.0f;
  float k2 = 0.0f;
  float tca_r = 1.0f;
  float tca_b = 1.0f;
  float vig = 0.0f;
  std::string source;
};

// Single-pass TIFF/IFD header scan result: extracts camera identity, EXIF
// metadata, diagnostic compression tag (from the largest sensor IFD), DNG 1.4
// colour calibration, and embedded Sony/DNG optical correction profiles in
// one open() + buffered header read (<1 ms).
struct TiffHeaderScan {
  bool is_tiff = false;
  bool little_endian = true;
  uint16_t magic = 0;

  std::string make;
  std::string model;
  std::string unique_model;
  int64_t compression = -1;
  uint64_t compression_pixels = 0;
  bool any_diag = false;

  int32_t orientation = 0;
  std::string datetime;
  std::string lens_model;
  float iso = 0.0f;
  float exposure_time = 0.0f;
  float f_number = 0.0f;
  float focal_length = 0.0f;

  DngColorProfile dng_color;
  TiffOpticsData optics;
};

bool tiff_scan_header(const std::string& path,
                      TiffHeaderScan& out,
                      bool want_dng_color = true,
                      bool want_optics = true);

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
