#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace bt {

enum class CfaPattern : uint32_t {
  RGGB = 0,
  BGGR = 1,
  GRBG = 2,
  GBRG = 3,
};

enum class MaskShapeKind : uint32_t {
  Circle = 0,
  Ellipse = 1,
  Gradient = 2,
  Brush = 3,
  Path = 4,
};

struct MaskShape {
  MaskShapeKind kind = MaskShapeKind::Circle;
  float cx = 0.5f;
  float cy = 0.5f;
  float rx = 0.25f;       // radius X (or gradient end X)
  float ry = 0.25f;       // radius Y (or gradient end Y)
  float rotation = 0.0f;  // radians
  float feather = 0.08f;  // normalized feather width
  float opacity = 1.0f;
  bool invert = false;
  std::vector<float> points;  // packed (x, y) normalized vertices for Path/Brush
};

struct ParametricMask {
  bool enabled = false;
  float l_min = 0.0f;
  float l_low = 0.0f;
  float l_high = 1.0f;
  float l_max = 1.0f;
  float feather = 0.05f;
  bool invert = false;
};

struct ModuleMask {
  bool enabled = false;
  float opacity = 1.0f;
  bool invert = false;
  std::vector<MaskShape> shapes;
  ParametricMask parametric;
};

struct RawPrepareParams {
  bool enabled = true;
  int32_t crop_left = 0;
  int32_t crop_top = 0;
  int32_t crop_right = 0;
  int32_t crop_bottom = 0;
  float black[4] = {0.f, 0.f, 0.f, 0.f};
  float white = 16383.f;
  bool override_levels = false;
};

struct TemperatureParams {
  bool enabled = true;
  float mul[4] = {1.f, 1.f, 1.f, 1.f};
  bool override_wb = false;
};

struct HighlightsParams {
  bool enabled = true;
  float clip = 1.0f;
  float strength = 1.0f;
};

struct DemosaicParams {
  bool enabled = true;
  // 0 = RCD (default), 1 = PPG/VNG fast
  uint32_t method = 0;
};

struct DenoiseProfileParams {
  bool enabled = false;
  float strength = 1.0f;
  float shadows = 1.0f;
  float a[3] = {1.5e-4f, 1.5e-4f, 1.5e-4f};
  float b[3] = {2.0e-5f, 2.0e-5f, 2.0e-5f};
  int32_t scales = 4;
};

struct ToneEqualParams {
  bool enabled = false;
  // 9 EV bands from -8 EV to 0 EV matching darktable toneequalizer
  float ev[9] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  float smoothing = 1.41421356f;
  float feathering = 1.0f;
  float exposure_boost = 0.0f;
  float contrast_boost = 0.0f;
};

struct ExposureParams {
  bool enabled = true;
  float black = 0.0f;
  float ev = 0.0f;
  ModuleMask mask;
};

struct ChannelMixerRGBParams {
  bool enabled = false;
  float matrix[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
  float saturation = 0.0f;
  float gamut = 1.0f;
  bool clip = true;
};

struct DiffuseParams {
  bool enabled = false;
  int32_t iterations = 8;
  float sharpness = 0.25f;
  int32_t radius = 4;
  float regularization = 0.5f;
  float anisotropy = 0.5f;
  float speed = 0.25f;
  ModuleMask mask;
};

struct AtrousParams {
  bool enabled = false;
  float luma_gain[5] = {1.0f, 1.0f, 1.0f, 1.0f, 1.0f};
  float chroma_gain[5] = {1.0f, 1.0f, 1.0f, 1.0f, 1.0f};
  float mix = 1.0f;
  ModuleMask mask;
};

struct ColorBalanceRGBParams {
  bool enabled = false;
  float shadows_Y = 0.0f;
  float midtones_Y = 0.0f;
  float highlights_Y = 0.0f;
  float global_Y = 0.0f;
  float contrast = 0.0f;
  float vibrance = 0.0f;
  float chroma_global = 0.0f;
  float saturation_global = 0.0f;
  float hue_angle = 0.0f;
  float grey_fulcrum = 0.1845f;
  ModuleMask mask;
};

struct FilmicRGBParams {
  bool enabled = false;
  float grey_source = 0.1845f;
  float black_ev = -8.0f;
  float white_ev = 4.0f;
  float contrast = 1.25f;
  float latitude = 0.01f;
  float saturation = 0.0f;
  float white_target = 1.0f;
  float black_target = 0.000152f;
  float output_power = 4.0f;
};

struct AgXParams {
  bool enabled = false;
  float exposure = 0.0f;
  float contrast = 1.0f;
  float saturation = 1.0f;
};

struct AneAiParams {
  bool enabled = false;
  bool ai_subject_mask = false;
  float ai_mask_exposure_boost = 0.35f;
  float ai_mask_strength = 0.85f;
  bool ai_denoise = false;
  float ai_denoise_strength = 0.5f;
};

struct ColorOutParams {
  bool display_p3 = false;
  bool edr_linear = false;
};

struct PipeState {
  RawPrepareParams rawprepare;
  TemperatureParams temperature;
  HighlightsParams highlights;
  DemosaicParams demosaic;
  DenoiseProfileParams denoiseprofile;
  ToneEqualParams toneequal;
  ExposureParams exposure;
  ChannelMixerRGBParams channelmixerrgb;
  DiffuseParams diffuse;
  AtrousParams atrous;
  ColorBalanceRGBParams colorbalancergb;
  FilmicRGBParams filmicrgb;
  AgXParams agx;
  AneAiParams ane;
  ColorOutParams colorout;

  bool enable_fusion = true;
};

struct RawImageInfo {
  uint32_t raw_width = 0;
  uint32_t raw_height = 0;
  uint32_t crop_left = 0;
  uint32_t crop_top = 0;
  uint32_t width = 0;
  uint32_t height = 0;
  int32_t flip = 0;  // LibRaw orientation: 0=none, 3=180, 5=90CCW, 6=90CW
  CfaPattern cfa = CfaPattern::RGGB;
  float black[4] = {0.f, 0.f, 0.f, 0.f};
  float white = 16383.f;
  float wb_mul[4] = {1.f, 1.f, 1.f, 1.f};
  // 3x3 row-major camera RGB -> linear Rec2020 working space
  float cam_to_rec2020[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
  // 3x3 row-major camera RGB -> linear sRGB
  float cam_to_srgb[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
  std::string make;
  std::string model;
  float iso = 100.0f;
  float shutter = 0.0f;
  float aperture = 0.0f;
  double load_ms = 0.0;
};

struct PipeStats {
  double gpu_ms = 0.0;
  double wall_ms = 0.0;
  double ane_ms = 0.0;
  double export_ms = 0.0;
  uint32_t dispatch_count = 0;
  uint32_t fused_ops_count = 0;
  uint32_t spatial_passes = 0;
  uint32_t mask_passes = 0;
  uint32_t cpu_islands = 0;
  uint32_t host_device_copies = 0;
  bool used_fusion = true;
  bool used_ane = false;
  bool used_media_engine = false;
  uint32_t out_width = 0;
  uint32_t out_height = 0;
  double peak_rss_mb = 0.0;
};

}  // namespace bt
