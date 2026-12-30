#pragma once

#include "core/dng_color.h"
#if defined(__APPLE__)
#include "metal/gpu_uniforms.h"
#else
#include "gpu/gpu_uniforms_portable.h"
#endif

#include <array>
#include <cstddef>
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

enum class UnsupportedPolicy : uint32_t {
  Error = 0,   // Default: fail loudly on enabled unknown ops / versions / silent traps
  Warn = 1,    // Log structured warning and continue
  Ignore = 2,  // Silent best-effort skip
};

enum class MaskShapeKind : uint32_t {
  Circle = 0,
  Ellipse = 1,
  Gradient = 2,
  Brush = 3,
  Path = 4,
};

// Mask-state bitflags (5.7 parameter ABI layout)
enum MaskStateFlags : uint32_t {
  MASK_STATE_NONE = 0,
  MASK_STATE_USE = 1u << 0,
  MASK_STATE_SHOW = 1u << 1,
  MASK_STATE_INVERSE = 1u << 2,
  MASK_STATE_UNION = 1u << 3,
  MASK_STATE_INTERSECTION = 1u << 4,
  MASK_STATE_DIFFERENCE = 1u << 5,
  MASK_STATE_EXCLUSION = 1u << 6,
};

struct MaskShape {
  MaskShapeKind kind = MaskShapeKind::Circle;
  int32_t form_id = 0;
  float cx = 0.5f;
  float cy = 0.5f;
  float rx = 0.25f;
  float ry = 0.25f;
  float rotation = 0.0f;  // radians
  float feather = 0.08f;
  float opacity = 1.0f;
  uint32_t state = MASK_STATE_USE | MASK_STATE_UNION;
  bool invert = false;
  std::vector<float> points;  // packed (x, y) normalized vertices for Path/Brush
};

// Blend vector v14 parameter block (420 bytes, 5.7 ABI)
struct BlendOpParams {
  // v14 defaults, byte-verified against the reference blend implementation
  // `_default_blendop_params` (upstream 5.7). Getting these wrong is not cosmetic:
  // blend_mode 3 is DEVELOP_BLEND_DARKEN upstream, so a wrong default makes every
  // re-imported module composite with the wrong operator.
  uint32_t mask_mode = 0;          // 0=off, 1=uniform, 2=drawn, 4=parametric, 8=raster
  int32_t blend_cst = 4;           // 4 = DEVELOP_BLEND_CS_RGB_SCENE
  uint32_t blend_mode = 0x18;      // 0x18 = DEVELOP_BLEND_NORMAL2
  float blend_parameter = 0.0f;
  float opacity = 100.0f;          // 0..100 (percent scale)
  uint32_t mask_combine = 4;       // DEVELOP_COMBINE_NORM_EXCL (0x00 | 0x04)
  int32_t mask_id = 0;
  uint32_t blendif = 0;            // bitmask of active channels (bit31 = active)
  float feathering_radius = 0.0f;
  uint32_t feathering_guide = 5;   // DEVELOP_MASK_GUIDE_IN_AFTER_BLUR
  float blur_radius = 0.0f;
  float contrast = 0.0f;
  float brightness = 0.0f;
  float details = 0.0f;
  uint32_t feather_version = 1;
  uint32_t mask_lock = 0;
  int32_t blend_mask_id = 0;
  std::array<float, 64> blendif_parameters{};      // 4 * 16 channels
  std::array<float, 16> blendif_boost_factors{};   // 16 channels (true default = 0.0f for Jz/Cz/hz log2 boost; non-zero check on active channel params!)
  std::string raster_mask_source;                  // e.g. "rasterfile"
  int32_t raster_mask_instance = 0;
  int32_t raster_mask_id = 0;
  bool raster_mask_invert = false;

  BlendOpParams() {
    // True neutral blendif defaults: [0, 0, 1, 1] per channel
    for (size_t c = 0; c < 16; ++c) {
      blendif_parameters[c * 4 + 0] = 0.0f;
      blendif_parameters[c * 4 + 1] = 0.0f;
      blendif_parameters[c * 4 + 2] = 1.0f;
      blendif_parameters[c * 4 + 3] = 1.0f;
      blendif_boost_factors[c] = 0.0f;
    }
  }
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

// =============================================================================
// THE ONE canonical `ai.mode` list.
//
// Every surface that advertises or accepts an AI mask mode resolves membership
// through this table and nothing else:
//   * `engine_mask_schema_json()`      (`schema masks` / `schema all`)
//   * `engine_op_catalog_json()`       (`schema ops`, the `ai_mask` op entry)
//   * `parse_json_mask()`              (an `ai` mask object on any op)
//   * `validate_custom_params()`       (the standalone `ai_mask` op)
//   * `bt::studio::check_mask()`       (`grade.validate` on a `.btgrade` graph)
//   * the CoreML SAM 3.1 + BiRefNet v2 mask engine (`src/silicon/sam31_mask_engine.mm`)
// The eight semantic presets (`subject`..`clothes`), open-vocabulary `text`,
// and visual `exemplar`/`point`/`box` prompts all run natively via SAM 3.1 +
// BiRefNet v2 CoreML. Anything else is a typed error (`UNKNOWN_AI_MODE`)
// instead of a silent fall-through to `subject`.
// =============================================================================
inline constexpr const char* kSupportedAiModes[] = {
    "subject", "background", "sky",      "skin",     "hair",
    "eyes",    "teeth",      "clothes",  "point",    "box",
    "text",    "exemplar"};
inline constexpr std::size_t kSupportedAiModeCount =
    sizeof(kSupportedAiModes) / sizeof(kSupportedAiModes[0]);
// Comma-separated form for human-facing diagnostics ("subject, background, ...").
inline const char* const kSupportedAiModesList =
    "subject, background, sky, skin, hair, eyes, teeth, clothes, point, box, text, exemplar";

inline bool is_supported_ai_mode(const std::string& mode) {
  for (std::size_t i = 0; i < kSupportedAiModeCount; ++i) {
    if (mode == kSupportedAiModes[i]) return true;
  }
  return false;
}

struct AiMaskPoint {
  float x = 0.5f;   // normalized [0..1]
  float y = 0.5f;
  int32_t label = 1;  // 1=foreground, 0=background
};

struct AiMaskSpec {
  bool enabled = false;
  std::string mode = "subject";  // one of kSupportedAiModes
  std::string prompt;            // required for mode == "text"; optional hint otherwise
  std::vector<AiMaskPoint> points;
  bool has_box = false;
  float box[4] = {0.0f, 0.0f, 1.0f, 1.0f};  // x0, y0, x1, y1
  float refine_radius = 4.0f;
  float feather = 0.02f;
  bool invert = false;
  std::string export_png_path;      // optional 16-bit PNG mask export
  std::string export_overlay_path;  // optional ruby visual QA overlay export
  bool export_match_output_size = false;  // true when CLI --width/--height passed for --ai-mask-out/--ai-mask-overlay
};

struct ModuleMask {
  bool enabled = false;
  std::string space = "upright";  // authored coordinate space ("upright" or "sensor")
  float opacity = 1.0f;
  bool invert = false;
  std::vector<MaskShape> shapes;
  ParametricMask parametric;
  BlendOpParams blend;
  bool has_blend = false;
  AiMaskSpec ai;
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
  int32_t preset = 0;
  bool override_wb = false;
};

struct RasterFileInstance {
  bool enabled = false;
  int32_t multi_priority = 0;
  std::string multi_name;
  int32_t mode = 0;  // 0 = ALL
  std::string path;  // full file path (when file is empty) or root folder (split compat)
  std::string file;  // optional filename joined with path
  std::string space = "sensor";  // "sensor" (default) or "upright" (rotated on EXIF 1/3/6/8)
  std::string entry; // .dtdata entry (v2)
  int32_t entry_width = 0;
  int32_t entry_height = 0;
};

struct HighlightsParams {
  bool enabled = true;
  int32_t mode = 0;
  float blendL = 1.0f;
  float blendC = 0.0f;
  float strength = 0.0f;
  float clip = 1.0f;
};

struct DemosaicParams {
  bool enabled = true;
  // 0 = RCD (default), 1 = PPG/VNG fast
  uint32_t method = 0;
};

struct FlipParams {
  bool enabled = true;
  // -1 = ORIENTATION_AUTO (use EXIF), 0 = NONE, 1..7 = 5.7 image orientation enum
  int32_t orientation = -1;
};

struct CropParams {
  bool enabled = false;
  float cx = 0.0f;  // left [0..1]
  float cy = 0.0f;  // top [0..1]
  float cw = 1.0f;  // right [0..1]
  float ch = 1.0f;  // bottom [0..1]
  int32_t ratio_n = -1;
  int32_t ratio_d = -1;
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
  // 9 EV bands from -8 EV to 0 EV (tone equalizer layout)
  float ev[9] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  float smoothing = 1.41421356f;
  float feathering = 1.0f;
  float exposure_boost = 0.0f;
  float contrast_boost = 0.0f;
  int32_t multi_priority = 0;
  std::string multi_name;
  ModuleMask mask;
};

struct ExposureParams {
  bool enabled = true;
  int32_t multi_priority = 0;
  std::string multi_name;
  int32_t mode = 0;  // 0 = MANUAL
  float black = 0.0f;
  float ev = 0.0f;
  float deflicker_percentile = 50.0f;
  float deflicker_target_level = -4.0f;
  bool compensate_exposure_bias = false;
  bool compensate_hilite_pres = true;
  ModuleMask mask;
};

struct ChannelMixerRGBParams {
  bool enabled = false;
  int32_t multi_priority = 0;
  std::string multi_name;
  float matrix[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
  float red[4] = {1, 0, 0, 0};
  float green[4] = {0, 1, 0, 0};
  float blue[4] = {0, 0, 1, 0};
  float saturation_ch[4] = {0, 0, 0, 0};
  float lightness_ch[4] = {0, 0, 0, 0};
  float grey_ch[4] = {0, 0, 0, 0};
  int32_t illuminant = 5;   // 5=D, 7=CUSTOM (x,y), 6=AS_SHOT
  int32_t adaptation = 3;   // 0=LINEAR_BRADFORD, 1=CAT16, 2=NONLINEAR_BRADFORD, 3=XYZ, 4=NONE
  float x = 0.3127f;        // CIE xy chromaticity
  float y = 0.3290f;
  float temperature = 5003.0f;
  float saturation = 0.0f;
  float gamut = 1.0f;
  bool clip = true;
  int32_t version = 2;      // CHANNELMIXERRGB_V_3
  ModuleMask mask;
};

struct DiffuseParams {
  bool enabled = false;
  int32_t multi_priority = 0;
  std::string multi_name;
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

// Color equalizer parameter layout (v4)
struct ColorEqualParams {
  bool enabled = false;
  int32_t multi_priority = 0;
  std::string multi_name;
  float threshold = 0.1f;
  float smoothing_hue = 1.0f;
  float contrast = 0.0f;
  float white_level = 1.0f;
  float chroma_size = 1.5f;
  float param_size = 1.0f;
  bool use_filter = true;
  // 8 nodes: red, orange, yellow, green, cyan, blue, lavender, magenta
  float sat[8] = {1, 1, 1, 1, 1, 1, 1, 1};
  float hue[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  float bright[8] = {1, 1, 1, 1, 1, 1, 1, 1};
  float hue_shift = 0.0f;
  ModuleMask mask;
};

// Color balance RGB parameter layout (v5)
struct ColorBalanceRGBParams {
  bool enabled = false;
  int32_t multi_priority = 0;
  std::string multi_name;
  float shadows_Y = 0.0f, shadows_C = 0.0f, shadows_H = 0.0f;
  float midtones_Y = 0.0f, midtones_C = 0.0f, midtones_H = 0.0f;
  float highlights_Y = 0.0f, highlights_C = 0.0f, highlights_H = 0.0f;
  float global_Y = 0.0f, global_C = 0.0f, global_H = 0.0f;
  float shadows_weight = 1.0f;
  float white_fulcrum = 0.0f;
  float highlights_weight = 1.0f;
  float chroma_shadows = 0.0f;
  float chroma_highlights = 0.0f;
  float chroma_global = 0.0f;
  float chroma_midtones = 0.0f;
  float saturation_global = 0.0f;
  float saturation_highlights = 0.0f;
  float saturation_midtones = 0.0f;
  float saturation_shadows = 0.0f;
  float hue_angle = 0.0f;
  float brilliance_global = 0.0f;
  float brilliance_highlights = 0.0f;
  float brilliance_midtones = 0.0f;
  float brilliance_shadows = 0.0f;
  float mask_grey_fulcrum = 0.1845f;
  float vibrance = 0.0f;
  float grey_fulcrum = 0.1845f;
  float contrast = 0.0f;
  int32_t saturation_formula = 1;  // 1 = JzAzBz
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

// Sigmoid parameter layout (v3 & v4)
struct SigmoidParams {
  bool enabled = false;
  float middle_grey_contrast = 1.5f;
  float contrast_skewness = 0.0f;
  float display_white_target = 100.0f;   // percent (100 = 1.0)
  float display_black_target = 0.0152f;  // percent
  int32_t color_processing = 0;          // 0=PER_CHANNEL, 1=RGB_RATIO
  float hue_preservation = 100.0f;       // 0..100 percent
  float red_inset = 0.0f, red_rotation = 0.0f;
  float green_inset = 0.0f, green_rotation = 0.0f;
  float blue_inset = 0.0f, blue_rotation = 0.0f;
  float purity = 0.0f;
  int32_t base_primaries = 0;            // 0=WORK_PROFILE, 1=REC2020, 2=SRGB
  bool white_target_from_output = false;
};

// AgX parameter layout (v7 & v8)
struct AgXParams {
  bool enabled = false;
  float look_lift = 0.0f;
  float look_slope = 1.0f;
  float look_brightness = 1.0f;
  float look_saturation = 1.0f;
  float look_original_hue_mix_ratio = 0.70f;

  float range_black_relative_ev = -10.0f;
  float range_white_relative_ev = 6.5f;
  float dynamic_range_scaling = 0.1f;

  float curve_pivot_x = 0.606060606061f;
  float curve_pivot_y_linear_output = 0.18f;
  float curve_contrast_around_pivot = 2.65f;
  float curve_linear_ratio_below_pivot = 0.0f;
  float curve_linear_ratio_above_pivot = 0.0f;
  float curve_toe_power = 1.15f;
  float curve_shoulder_power = 3.3f;
  float curve_gamma = 2.2f;
  bool auto_gamma = false;
  float curve_target_display_black_ratio = 0.0f;
  float curve_target_display_white_ratio = 1.0f;

  int32_t base_primaries = 1;  // DT_AGX_REC2020
  bool disable_primaries_adjustments = false;
  // Physically grounded inset: these fractions/rotations reproduce the reference
  // AgX "Base Inset" matrix (Rec2020 -> inset) to ~2e-16, i.e. the chroma
  // compression Troy Sobotka's AgX actually applies before the sigmoid. The
  // previous defaults (all zero = identity) shipped no inset at all, which is
  // what let the daylight midtones drift +34..46% in a* on DSC01081/1134/1322/
  // 1340: an uninjured sigmoid stretches the red primary's chroma instead of
  // compressing it. Every fraction keeps the white-point row sums at 1, so
  // neutral grey stays exactly neutral.
  float red_inset = 0.7054f, red_rotation = -2.256f;
  float green_inset = 0.4212f, green_rotation = 1.110f;
  float blue_inset = 0.2346f, blue_rotation = 3.186f;
  float master_outset_ratio = 1.0f;
  float master_unrotation_ratio = 1.0f;
  // `*_outset` adds to the corresponding inset depth of the inverse transform and
  // `*_unrotation` adds to its rotation, so 0/0 keeps the outset the exact
  // inverse of the inset (the shipped behaviour, and the only setting that fully
  // cancels the chroma shear). master_unrotation_ratio scales the unrotation
  // angles, so on its own (all unrotations 0) it moves no pixel.
  float red_outset = 0.0f, red_unrotation = 0.0f;
  float green_outset = 0.0f, green_unrotation = 0.0f;
  float blue_outset = 0.0f, blue_unrotation = 0.0f;
  bool completely_reverse_primaries = false;
  bool target_white_from_output = false;
  float hdr_purity = 0.5f;
  // Perceptual ceiling on the chroma the tonal curve may *add* over the pre-curve
  // (post-inset) signal, expressed as a fraction of that signal's Oklab chroma
  // and applied with a smooth exponential knee. The generalized sigmoid alone
  // boosts midtone chroma ~30% (dark skin a*) and then desaturates highlights
  // ~50%, so every render rolled the daylight midtones red; 0.25 keeps the
  // midtone imbalance inside +-15% of a* while leaving the highlight rolloff
  // intact. 0 pins chroma exactly to the pre-curve signal, 1+ effectively
  // disables the ceiling.
  float look_chroma_gain_limit = 0.25f;

  // Legacy convenience aliases (for GUI/C-API compatibility)
  float exposure = 0.0f;
  float contrast = 1.0f;
  float saturation = 1.0f;
};

struct AiRawDenoiseParams {
  bool enabled = false;
  float strength = 0.30f;  // 0..1 (ISO-adaptive: low-ISO stays near identity)
  float blend = 0.70f;     // 0..1 (1 = full denoised)
};

struct AiRgbDenoiseParams {
  bool enabled = false;
  float strength = 0.65f;         // 0..1
  float detail_recovery = 0.35f;  // 0..1 DWT luminance detail recovery
  float chroma_strength = 0.85f;  // 0..1 chroma noise rejection (higher = smoother chroma)
};

struct AiUpscaleParams {
  bool enabled = false;
  uint32_t scale = 2;      // 2 or 4
  float sharpness = 0.0f;  // 0..1 optional mild luminance-only unsharp (0 = off)
};

struct AneAiParams {
  bool enabled = false;
  bool ai_subject_mask = false;
  float ai_mask_exposure_boost = 0.35f;
  float ai_mask_strength = 0.85f;
  // v0.3.0 Full Native Apple Silicon AI Suite (all 4 features)
  AiMaskSpec mask;
  AiRawDenoiseParams raw_denoise;
  AiRgbDenoiseParams rgb_denoise;
  AiUpscaleParams upscale;
};

enum class OutputColorSpace : uint32_t {
  SRGB = 0,
  DisplayP3 = 1,
  AdobeRGB = 2,
  Rec2020 = 3,
  CustomICC = 4,
};

struct ColorOutParams {
  OutputColorSpace color_space = OutputColorSpace::SRGB;
  int32_t intent = 0;  // 0=perceptual, 1=relative_colorimetric, 2=saturation, 3=absolute_colorimetric
  std::string icc_file;
  bool display_p3 = false;
  bool edr_linear = false;
  bool hdr_gainmap = false;     // v0.7.0 ISO 21496-1 Adaptive HDR Gain Map (JPEG/HEIC)
  bool hdr_pq = false;          // v0.7.0 10-bit ITU-R BT.2100 PQ Rec.2020 HEIC
  float hdr_headroom_ev = 2.5f; // +EV above SDR white (1.0..4.0 EV)
  bool clipping_zebras = false; // Live Desktop highlight/shadow clipping zebras
};

// P18 Track C — ICC soft-proofing + out-of-gamut warning. Display-only: it is
// never part of a grade graph, a commit hash, a .btgrade or an exported master.
struct SoftProofParams {
  bool enabled = false;
  bool gamut_warning = false;
  std::string profile;      // "srgb"|"display-p3"|"adobe-rgb"|"rec2020"|"<icc path>"
  std::string icc_path;     // explicit custom .icc/.icm path (optional)
  int32_t intent = 1;       // 0=perceptual 1=relative 2=saturation 3=absolute
  float gamut_threshold = 0.02f;  // round-trip linear distance that counts as out of gamut
};

// =============================================================================
// v0.4.0 Complete Modern IOP Suite Structs (5.7 parameter ABI, native Metal 4 FP32)
// =============================================================================

struct HotPixelsParams {
  bool enabled = false;
  float strength = 0.25f;
  float threshold = 0.05f;
  bool permissive = false;
};

struct RawDenoiseParams {
  bool enabled = false;
  float threshold = 0.01f;
};

struct CaCorrectParams {
  bool enabled = false;
  bool avoidshift = false;
  int32_t iterations = 1;
};

struct CaCorrectRgbParams {
  bool enabled = false;
  int32_t guide_channel = 1;  // 1=G
  float radius = 8.0f;
  float strength = 1.0f;
  int32_t mode = 0;
};

struct AShiftParams {
  bool enabled = false;
  float rotation = 0.0f;      // degrees
  float lensshift_v = 0.0f;   // vertical keystone [-1..1]
  float lensshift_h = 0.0f;   // horizontal keystone [-1..1]
  float shear = 0.0f;
};

struct LensParams {
  bool enabled = false;
  bool auto_lens = false;       // v0.7.0 zero-config embedded mirrorless RAW opcode lookup
  float k1 = 0.0f;              // native Brown-Conrady radial distortion (no lensfun!)
  float k2 = 0.0f;
  float tca_r = 1.0f;
  float tca_b = 1.0f;
  float vignette_corr = 0.0f;   // positive brightens corners
  float lens_sharpness = 0.0f;  // v0.7.0 spatially-varying corner-to-center lens sharpness opt
};

struct ScalePixelsParams {
  bool enabled = false;
  float pixel_aspect_ratio = 1.0f;
};

struct HazeRemovalParams {
  bool enabled = false;
  float strength = 0.5f;
  float distance = 0.2f;
};

struct PrimariesParams {
  bool enabled = false;
  float achromatic_tint_hue = 0.0f;
  float achromatic_tint_purity = 0.0f;
  float red_hue = 0.0f, red_purity = 0.0f;
  float green_hue = 0.0f, green_purity = 0.0f;
  float blue_hue = 0.0f, blue_purity = 0.0f;
  ModuleMask mask;
};

struct RgbLevelsParams {
  bool enabled = false;
  int32_t autoscale = 1;       // 1=linked, 0=independent
  float levels[3][3] = {       // [channel][black, gray, white]
      {0.0f, 0.5f, 1.0f},
      {0.0f, 0.5f, 1.0f},
      {0.0f, 0.5f, 1.0f},
  };
  ModuleMask mask;
};

struct RgbCurveParams {
  bool enabled = false;
  int32_t autoscale = 1;
  std::vector<std::pair<float, float>> nodes[3];  // R/linked, G, B
  ModuleMask mask;
};

struct SatCurveRgbParams {
  bool enabled = false;
  std::vector<std::pair<float, float>> nodes;
  ModuleMask mask;
};

struct ColorHarmonizerParams {
  bool enabled = false;
  int32_t rule = 0;
  float anchor_hue = 0.0f;     // degrees
  float pull_strength = 0.25f;
  float neutral_protection = 0.1f;
  ModuleMask mask;
};

struct ContrastNTextureParams {
  bool enabled = false;
  float gain_coarse = 1.0f;
  float gain_medium = 1.0f;
  float gain_fine = 1.0f;
  float halo_control = 0.5f;
  ModuleMask mask;
};

struct Lut3DParams {
  bool enabled = false;
  std::string filepath;
  int32_t colorspace = 0;      // 0=sRGB, 1=AdobeRGB, 2=Rec2020
  int32_t interpolation = 0;
  ModuleMask mask;
};

struct NegadoctorParams {
  bool enabled = false;
  int32_t film_stock = 0;      // 0=color, 1=B&W
  float dmin[4] = {1.0f, 1.0f, 1.0f, 1.0f};
  float wb_high[4] = {1.0f, 1.0f, 1.0f, 1.0f};
  float offset[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  float dmax = 1.0f;
  float black = -0.05f;
  float gamma = 4.0f;
  float soft_clip = 0.75f;
  float exposure = 1.0f;
};

struct SpektraFilmParams {
  bool enabled = false;
  float contrast = 1.15f;
  float saturation = 1.05f;
  float warmth = 0.0f;
};

struct MonochromeParams {
  bool enabled = false;
  float a = 0.0f;
  float b = 0.0f;
  float size = 2.0f;
  float highlights = 0.0f;
  ModuleMask mask;
};

struct ColorContrastParams {
  bool enabled = false;
  float a_steepness = 1.0f;
  float a_offset = 0.0f;
  float b_steepness = 1.0f;
  float b_offset = 0.0f;
  ModuleMask mask;
};

struct ColorCorrectionParams {
  bool enabled = false;
  float hia = 0.0f, hib = 0.0f, loa = 0.0f, lob = 0.0f;
  float saturation = 1.0f;
  ModuleMask mask;
};

struct SplitToningParams {
  bool enabled = false;
  float shadow_hue = 0.0f, shadow_saturation = 0.0f;
  float highlight_hue = 0.2f, highlight_saturation = 0.0f;
  float balance = 0.5f;
  float compress = 33.0f;
  ModuleMask mask;
};

struct GraduatedNDParams {
  bool enabled = false;
  float density = 1.0f;        // EV stops
  float hardness = 0.0f;       // 0..100
  float rotation = 0.0f;       // degrees
  float offset = 50.0f;        // percent 0..100
  float hue = 0.0f;
  float saturation = 0.0f;
  ModuleMask mask;
};

struct VignetteParams {
  bool enabled = false;
  float scale = 80.0f;         // percent
  float falloff_scale = 50.0f; // percent
  float brightness = -1.0f;    // EV
  float saturation = 0.0f;
  float cx = 0.0f, cy = 0.0f;  // offset from center [-1..1]
  float ratio = 1.0f;
  ModuleMask mask;
};

struct BlursParams {
  bool enabled = false;
  int32_t type = 2;            // 0=lens, 1=motion, 2=gaussian
  int32_t radius = 4;
  float angle = 0.0f;
  ModuleMask mask;
};

struct GrainParams {
  bool enabled = false;
  float scale = 1600.0f;       // ISO coarseness
  float strength = 25.0f;      // 0..100
  float midtones_bias = 1.0f;
  ModuleMask mask;
};

struct BilatParams {
  bool enabled = false;
  int32_t mode = 1;            // 1=fulcrum-weighted bilateral detail, 2=plain bilateral detail
  float sigma_r = 0.5f;
  float sigma_s = 0.5f;
  float detail = 0.25f;
  float midtone = 0.2f;
  ModuleMask mask;
};

struct NlMeansParams {
  bool enabled = false;
  float radius = 2.0f;
  float strength = 50.0f;
  float luma = 0.5f;
  float chroma = 1.0f;
  ModuleMask mask;
};

struct SharpenParams {
  bool enabled = false;
  float radius = 2.0f;
  float amount = 0.5f;
  float threshold = 0.5f;
  ModuleMask mask;
};

struct HighpassParams {
  bool enabled = false;
  float sharpness = 50.0f;
  float contrast = 50.0f;
  ModuleMask mask;
};

struct LowpassParams {
  bool enabled = false;
  float radius = 10.0f;
  float contrast = 1.0f;
  float brightness = 0.0f;
  float saturation = 1.0f;
  ModuleMask mask;
};

struct SoftenParams {
  bool enabled = false;
  float size = 50.0f;
  float saturation = 100.0f;
  float brightness = 0.33f;
  float amount = 50.0f;
  ModuleMask mask;
};

struct CensorizeParams {
  bool enabled = false;
  float radius_1 = 5.0f;
  float pixelate = 12.0f;
  float radius_2 = 0.0f;
  float noise = 0.0f;
  ModuleMask mask;
};

struct BordersParams {
  bool enabled = false;
  float color[3] = {1.0f, 1.0f, 1.0f};
  float size = 0.05f;          // normalized border width [0..0.5]
};

struct EnlargeCanvasParams {
  bool enabled = false;
  float percent_left = 0.0f;
  float percent_right = 0.0f;
  float percent_top = 0.0f;
  float percent_bottom = 0.0f;
  float color[3] = {0.0f, 0.0f, 0.0f};
};

struct DitherParams {
  bool enabled = false;
  int32_t dither_type = 0;
  float damping = -200.0f;
};

struct ToneCurveParams {
  bool enabled = false;
  std::vector<std::pair<float, float>> nodes;
  ModuleMask mask;
};

struct ColorZonesParams {
  bool enabled = false;
  float sat_boost[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  ModuleMask mask;
};

// P18 Track A — non-destructive pro retouch spot (heal / clone / remove).
// `space` is the authored coordinate space: "upright" (viewer pixels) or
// "sensor" (pre-flip sensor plane, so a dust spot stays glued to the sensor
// across EXIF orientations 1/3/6/8 and cropped views).
struct RetouchSpot {
  std::string kind = "heal";       // "heal" | "clone" | "remove"
  float x = 0.5f, y = 0.5f;        // spot centre, normalised [0..1]
  float src_x = 0.5f, src_y = 0.5f;  // source centre for clone/heal, normalised [0..1]
  float radius = 0.015f;           // spot radius, normalised to the frame min side
  float feather = 0.35f;           // cosine feather width fraction [0..1]
  float opacity = 1.0f;            // blend strength [0..1]
  std::string space = "upright";   // "upright" | "sensor"
};

struct RetouchParams {
  bool enabled = false;
  int32_t patchmatch_iters = 4;    // deterministic on-device PatchMatch iterations [1..16]
  std::vector<RetouchSpot> spots;
  ModuleMask mask;
};

struct LiquifyParams {
  bool enabled = false;
};

struct OverlayParams {
  bool enabled = false;
  float opacity = 100.0f;
};

struct WatermarkParams {
  bool enabled = false;
  float opacity = 100.0f;
};

// ---- P18 Track B: Programmable Pro Color Engine (scene-referred Metal FP32) ----
// Monotone cubic (Fritsch-Carlson) tone curves (+ periodic cubic hue curves),
// Point Color / Color Slice with Subtractive Dye Density, 3D skin tone uniformity
// and physical halation/bloom. Every op is a no-op at its default values.
struct CurvesParams {
  bool enabled = false;
  // 9-knot monotone cubic spline over the perceptual tone domain [0..1].
  float luma[9] = {0.0f, 0.125f, 0.25f, 0.375f, 0.5f, 0.625f, 0.75f, 0.875f, 1.0f};
  float red[9] = {0.0f, 0.125f, 0.25f, 0.375f, 0.5f, 0.625f, 0.75f, 0.875f, 1.0f};
  float green[9] = {0.0f, 0.125f, 0.25f, 0.375f, 0.5f, 0.625f, 0.75f, 0.875f, 1.0f};
  float blue[9] = {0.0f, 0.125f, 0.25f, 0.375f, 0.5f, 0.625f, 0.75f, 0.875f, 1.0f};
  // 8-knot periodic cubic spline over Oklab hue [0..360) at 45 deg knot spacing.
  float hue_vs_hue[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};   // deg [-60..60]
  float hue_vs_sat[8] = {1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f};   // chroma multiplier [0..2]
  float hue_vs_luma[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};  // EV [-1..1]
  ModuleMask mask;
};

struct ColorSliceParams {
  bool enabled = false;
  float hue_center = 30.0f;   // Oklab hue deg [0..360]
  float hue_range = 60.0f;    // deg [5..180]
  float chroma_min = 0.02f;   // [0..0.5]
  float luma_min = 0.0f;      // [0..1]
  float luma_max = 1.0f;      // [0..1]
  float falloff = 0.35f;      // window edge softness [0.05..1.0]
  float hue_shift = 0.0f;     // deg [-90..90]
  float sat_shift = 0.0f;     // [-1..1]
  float luma_shift = 0.0f;    // [-1..1] EV in Oklab L
  float density = 0.0f;       // Subtractive dye density [-1..1]
  ModuleMask mask;
};

struct SkinUniformityParams {
  bool enabled = false;
  float anchor_hue = 42.0f;    // Oklab skin hue deg
  float anchor_chroma = 0.085f;
  float anchor_luma = 0.62f;
  float hue_range = 32.0f;     // deg [5..90]
  float hue_uniformity = 0.0f;    // [0..1]
  float chroma_uniformity = 0.0f; // [0..1]
  float luma_uniformity = 0.0f;   // [0..1]
  float smoothness = 0.35f;    // [0.05..1.0]
  ModuleMask mask;
};

struct HalationParams {
  bool enabled = false;
  float threshold = 0.85f;          // linear scene highlight threshold [0.1..4]
  float halation_strength = 0.0f;   // [0..2]
  float halation_radius = 12.0f;    // px at a 2400px long edge, resolution-scaled
  float halation_hue = 12.0f;       // deg [-30..45] red-orange scatter tint
  float bloom_strength = 0.0f;      // [0..2]
  float bloom_radius = 24.0f;       // px at a 2400px long edge, resolution-scaled
  ModuleMask mask;
};

struct DiagnosticIssue {
  std::string severity;      // "error" | "warning" | "info"
  std::string code;          // e.g. "UNSUPPORTED_OP", "MISSING_MASK_ID", "RASTER_DIM_MISMATCH"
  std::string operation;
  int32_t instance = 0;
  std::string multi_name;
  int32_t modversion = 0;
  std::string json_pointer;
  std::string message;
};

/// P19 Track B: typed layer-DAG instance list lives in core/layer_dag.h.
#include "core/layer_dag.h"

struct PipeState {
  RawPrepareParams rawprepare;
  TemperatureParams temperature;
  HighlightsParams highlights;
  DemosaicParams demosaic;
  FlipParams flip;
  CropParams crop;
  DenoiseProfileParams denoiseprofile;
  ToneEqualParams toneequal;
  ExposureParams exposure;
  ChannelMixerRGBParams channelmixerrgb;
  DiffuseParams diffuse;
  AtrousParams atrous;
  ColorEqualParams colorequal;
  ColorBalanceRGBParams colorbalancergb;
  FilmicRGBParams filmicrgb;
  SigmoidParams sigmoid;
  AgXParams agx;
  AneAiParams ane;
  ColorOutParams colorout;
  SoftProofParams soft_proof;  // P18 Track C — display/export soft-proof (never hashed)

  // v0.4.0 Complete Modern IOP Suite (5.7 parameter ABI)
  HotPixelsParams hotpixels;
  RawDenoiseParams rawdenoise;
  CaCorrectParams cacorrect;
  CaCorrectRgbParams cacorrectrgb;
  AShiftParams ashift;
  LensParams lens;
  ScalePixelsParams scalepixels;
  HazeRemovalParams hazeremoval;
  PrimariesParams primaries;
  RgbLevelsParams rgblevels;
  RgbCurveParams rgbcurve;
  SatCurveRgbParams satcurvergb;
  ColorHarmonizerParams colorharmonizer;
  ContrastNTextureParams contrastntexture;
  Lut3DParams lut3d;
  NegadoctorParams negadoctor;
  SpektraFilmParams spektrafilm;
  MonochromeParams monochrome;
  ColorContrastParams colorcontrast;
  ColorCorrectionParams colorcorrection;
  SplitToningParams splittoning;
  GraduatedNDParams graduatednd;
  VignetteParams vignette;
  BlursParams blurs;
  GrainParams grain;
  BilatParams bilat;
  NlMeansParams nlmeans;
  SharpenParams sharpen;
  HighpassParams highpass;
  LowpassParams lowpass;
  SoftenParams soften;
  CensorizeParams censorize;
  BordersParams borders;
  EnlargeCanvasParams enlargecanvas;
  DitherParams dither;
  ToneCurveParams tonecurve;
  ColorZonesParams colorzones;
  RetouchParams retouch;
  LiquifyParams liquify;
  OverlayParams overlay;
  WatermarkParams watermark;
  // P18 Track B: Programmable Pro Color Engine
  CurvesParams curves;
  ColorSliceParams colorslice;
  SkinUniformityParams skinuniformity;
  HalationParams halation;

  // `render --export-masks` support
  bool export_masks = false;
  std::string export_masks_prefix;

  // Multi-instance stacks (executed in order; if non-empty, supersedes singletons!)
  std::vector<RasterFileInstance> rasterfiles;
  std::vector<ExposureParams> exposure_instances;
  std::vector<ColorBalanceRGBParams> colorbalancergb_instances;
  std::vector<ToneEqualParams> toneequal_instances;
  /// P19 Track B — unlimited ordered masked layer stack over the 9 grading ops.
  /// When non-empty it supersedes the per-op singleton / instance-vector stages
  /// for those ops and executes in authored order before the view transform.
  std::vector<LayerInstance> layers;

  // Op order is the declarative array order (see module_catalog.h); there is no
  // separate order table and no verbatim pass-through rows, so nothing here can
  // carry a construct the native encoder cannot reproduce.
  std::vector<DiagnosticIssue> diagnostics;

  bool enable_fusion = true;
  bool upscale = false;
};

struct RawImageInfo {
  uint32_t raw_width = 0;
  uint32_t raw_height = 0;
  uint32_t crop_left = 0;
  uint32_t crop_top = 0;
  uint32_t width = 0;             // active sensor width (post-rawprepare)
  uint32_t height = 0;            // active sensor height (post-rawprepare)
  uint32_t rawprepare_width = 0;  // explicit sensor width for raster mask validation
  uint32_t rawprepare_height = 0;
  uint32_t exif_width = 0;
  uint32_t exif_height = 0;
  int32_t flip = 0;               // LibRaw orientation: 0=none, 3=180, 5=90CCW(EXIF 8), 6=90CW(EXIF 6)
  int32_t exif_orientation = 1;   // Standard EXIF 1..8
  bool is_rgb_input = false;      // true for HEIC/JPG/PNG/TIFF (non-Bayer, uses v50_jpg_order)
  // Fujifilm X-Trans: 6x6 CFA tags (0=R, 1=G, 2=B) tiled over the raw plane.
  // The Metal X-Trans demosaic indexes (y + crop_top) % 6, (x + crop_left) % 6,
  // exactly like LibRaw's fcol(), so the GPU reconstructs the same mosaic the
  // sensor recorded while orientation is applied once, later, in Metal.
  bool is_xtrans = false;
  uint8_t xtrans[6][6] = {{0}};
  CfaPattern cfa = CfaPattern::RGGB;
  float black[4] = {0.f, 0.f, 0.f, 0.f};
  float white = 16383.f;
  float wb_mul[4] = {1.f, 1.f, 1.f, 1.f};
  // 3x3 row-major camera RGB -> linear Rec2020 working space
  float cam_to_rec2020[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
  // 3x3 row-major camera RGB -> linear sRGB
  float cam_to_srgb[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
  // DNG 1.4 dual-illuminant calibration kept verbatim so the engine can rebuild
  // `cam_to_rec2020` for the frame's own illuminant (and for a WB override)
  // instead of baking a single D65 matrix for every frame of a camera.
  // `cam_to_rec2020` above already includes 2^BaselineExposure on the LibRaw
  // path; `dng.has_baseline_exposure` records the raw tag either way.
  DngColorProfile dng;
  std::string make;
  std::string model;
  std::string lens_name;
  // EXIF DateTimeOriginal ("YYYY:MM:DD HH:MM:SS"), forwarded to exports and
  // doc.inspect. Populated from ImageIO for both RAW and RGB inputs.
  std::string capture_datetime;
  float focal_mm = 0.0f;
  float iso = 100.0f;
  float shutter = 0.0f;
  float aperture = 0.0f;
  // v0.7.1 Embedded optical metadata parsed directly from RAW / DNG / MakerNotes (zero guessing!)
  bool has_auto_lens = false;
  bool has_verified_optical_profile = false;
  std::string auto_lens_source = "none";
  float auto_lens_k1 = 0.0f;
  float auto_lens_k2 = 0.0f;
  float auto_lens_tca_r = 1.0f;
  float auto_lens_tca_b = 1.0f;
  float auto_lens_vig = 0.0f;
  float auto_lens_sharpness = 0.0f;
  // Which decoder produced this buffer: "libraw" | "ciraw" | "imageio-rgb".
  std::string decoder_backend = "libraw";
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
  uint32_t nan_count = 0;
  uint32_t inf_count = 0;
  bool used_fusion = true;
  bool used_ane = false;
  bool used_media_engine = false;
  bool fp32_pipeline = true;
  double ai_raw_denoise_ms = 0.0;
  double ai_mask_ms = 0.0;
  // Warm-AI stage split of the last mask inference: SAM 3.1 image encoder,
  // text/exemplar prompt + detector, BiRefNet v2 refiner (0 when unused).
  double ai_mask_image_encoder_ms = 0.0;
  double ai_mask_prompt_ms = 0.0;
  double ai_mask_birefnet_ms = 0.0;
  double ai_mask_disk_load_ms = 0.0;
  bool ai_mask_disk_cache_hit = false;
  bool ai_mask_birefnet_disk_cache_hit = false;
  double ai_rgb_denoise_ms = 0.0;
  double ai_upscale_ms = 0.0;
  float ai_preview_exposure = 1.0f;  // scene-linear lift applied to the shared ANE/Vision preview (1.0 == untouched)
  std::string ai_mask_backend;
  std::string ai_raw_denoise_backend;
  float ai_raw_denoise_sigma_q = 0.0f;  // effective normalized-domain noise sigma used by the Bayer VST denoiser
  float ai_raw_denoise_iso = 0.0f;      // EXIF ISO that actually conditioned the ANE/Metal Bayer denoiser
  float ai_rgb_denoise_iso = 0.0f;      // EXIF ISO that conditioned the RGB denoiser (0 for processed RGB inputs)
  std::string ai_rgb_denoise_backend;
  std::string ai_upscale_backend;
  uint32_t out_width = 0;
  uint32_t out_height = 0;
  double peak_rss_mb = 0.0;
// P18 Track C — ICC soft-proof telemetry of the last render.
bool soft_proof_enabled = false;
std::string soft_proof_profile;
uint32_t soft_proof_out_of_gamut_pixels = 0;
uint32_t soft_proof_total_pixels = 0;
};

// P18 Track C — Live GPU pro scope metrics (atomic GPU accumulation, no pixel readback).
struct ScopeMetrics {
  float vectorscope_skin_line_pct = 0.0f;
  float vectorscope_mean_hue_deg = 0.0f;
  float vectorscope_mean_chroma = 0.0f;
  uint32_t gamut_out_of_gamut_pixels = 0;
  uint32_t gamut_total_pixels = 0;
  float gamut_out_of_gamut_pct = 0.0f;
  float luma_min = 0.0f;
  float luma_p50 = 0.0f;
  float luma_max = 0.0f;
  bool valid = false;
};

}  // namespace bt
