#pragma once

/// Blazingtable P28 Track B — portable host/device GPU uniform ABI header.
///
/// Every uniform block the engine uploads to a GPU is declared once, here, and
/// shared by Apple Metal (`src/metal/` shaders compiled with `xcrun metal`), a
/// HIP backend (`src/hip/`) and plain C++20 host translation units. No Apple,
/// Metal or `<simd/simd.h>` header is reachable from this file, so the same
/// `sizeof` / `offsetof` locks below execute on any C++20 compiler.
///
/// ABI: vector fields are `float4` / `uint4` inside a Metal shader, HIP vector
/// types under `__HIPCC__`, and clang `ext_vector_type` (structurally the same
/// type as Apple `simd_float4` / `simd_uint4`, so existing Objective-C++ TUs keep
/// assigning `simd_float4` literals) or 16-byte aligned POD structs on every other
/// host compiler. Every path is 16-byte aligned, so host/device drift fails the
/// build instead of corrupting pixels.

#ifdef __METAL_VERSION__

#include <metal_stdlib>
using namespace metal;

#define BT_UINT   uint
#define BT_INT    int
#define BT_UCHAR  uchar
#define BT_FLOAT4 float4
#define BT_UINT4  uint4

typedef float2   bt_float2;
typedef float3   bt_float3;
typedef float4   bt_float4;
typedef uint4    bt_uint4;
typedef float4x4 bt_float4x4;

#else  // host C++20 or HIP

#include <cstddef>
#include <cstdint>

#define BT_UINT   uint32_t
#define BT_INT    int32_t
#define BT_UCHAR  uint8_t

// ABI: BT_GPU_PORTABLE_POD_VECTORS forces the plain-struct vector path on a clang
// ABI: host so the ABI probe can prove both vector paths share one layout.
#if defined(BT_GPU_PORTABLE_POD_VECTORS)
#define BT_GPU_POD_VECTORS 1
#elif defined(__HIPCC__)
#if defined(__has_include)
#if __has_include(<hip/hip_vector_types.h>)
#include <hip/hip_vector_types.h>
#define BT_GPU_HIP_VECTORS 1
#endif
#endif
#if !defined(BT_GPU_HIP_VECTORS) && defined(__clang__)
#define BT_GPU_CLANG_VECTORS 1
#endif
#elif defined(__clang__)
#define BT_GPU_CLANG_VECTORS 1
#endif

#if defined(BT_GPU_HIP_VECTORS)

// ABI: HIP vector types from hip_vector_types.h: 16-byte aligned, same as metal float4.
typedef float2 bt_float2;
typedef float3 bt_float3;
typedef float4 bt_float4;
typedef uint4  bt_uint4;

#elif defined(BT_GPU_CLANG_VECTORS)

// ABI: clang ext_vector_type is the exact type Apple simd_float4 / simd_uint4 are
// ABI: typedef'd to, and the exact type HIP float4 / uint4 are typedef'd to, so no
// ABI: simd header is needed here and host assignments stay type-identical.
typedef float    bt_float2 __attribute__((ext_vector_type(2)));
typedef float    bt_float3 __attribute__((ext_vector_type(3)));
typedef float    bt_float4 __attribute__((ext_vector_type(4)));
typedef uint32_t bt_uint4  __attribute__((ext_vector_type(4)));

#else

/// Standard C++20 host fallback: explicitly aligned POD vectors (16-byte ABI).
struct alignas(8)  bt_float2 { float x, y; };
struct alignas(16) bt_float3 { float x, y, z; };
struct alignas(16) bt_float4 { float x, y, z, w; };
struct alignas(16) bt_uint4  { uint32_t x, y, z, w; };

#endif

/// Column-major 4x4 matrix helper: four 16-byte columns = 64 bytes, 16-byte aligned.
struct alignas(16) bt_float4x4 { bt_float4 columns[4]; };

#define BT_FLOAT4 bt_float4
#define BT_UINT4  bt_uint4

namespace bt {
#endif

/// Stage bitmask for fused pointwise execution (canonical pipeline order)
enum FusedStageBits : BT_UINT {
  STAGE_COLORIN          = 1u << 0,
  STAGE_EXPOSURE         = 1u << 1,
  STAGE_TONEEQUAL        = 1u << 2,
  STAGE_CHANNELMIXER     = 1u << 3,
  STAGE_PRIMARIES        = 1u << 4,
  STAGE_RGBLEVELS        = 1u << 5,
  STAGE_COLOREQUAL       = 1u << 6,
  STAGE_COLORBALANCERGB  = 1u << 7,
  STAGE_COLORHARMONIZER  = 1u << 8,
  STAGE_NEGADOCTOR       = 1u << 9,
  STAGE_MONOCHROME       = 1u << 10,
  STAGE_COLORCONTRAST    = 1u << 11,
  STAGE_SPLITTONING      = 1u << 12,
  STAGE_GRADUATEDND      = 1u << 13,
  STAGE_VIGNETTE         = 1u << 14,
  STAGE_SIGMOID          = 1u << 15,
  STAGE_AGX              = 1u << 16,
  STAGE_FILMICRGB        = 1u << 17,
  STAGE_SPEKTRAFILM      = 1u << 18,
  STAGE_GRAIN_DITHER     = 1u << 19,
  STAGE_COLOROUT_PACK16  = 1u << 20,
  STAGE_COLOROUT_PACK8   = 1u << 21,
  STAGE_COLOROUT_BLIT    = 1u << 22,
  /// P18 Track B — Programmable Pro Color Engine: scene-referred stages fused
  /// into the single pointwise pass right before the view transform. One bit
  /// per sub-curve so an untouched curve family costs zero instructions.
  STAGE_CURVES_LUMA      = 1u << 23,
  STAGE_CURVES_RGB       = 1u << 24,
  STAGE_CURVES_HUE       = 1u << 25,
  STAGE_COLORSLICE       = 1u << 26,
  STAGE_SKINUNIFORMITY   = 1u << 27,
  STAGE_HALATION         = 1u << 28,
  /// Action bit (not a stage): makes the fused pass that runs just before the
  /// halation blur write the quarter-res highlight extraction as a side output,
  /// so the halation pyramid costs no extra full-resolution read.
  STAGE_HAL_EXTRACT      = 1u << 29,
};

/// P18 Track B — fused pointwise mask-slot bits (shader_fuser / FusedPointwiseUniforms.mask_flags)
enum ProColorMaskBits : BT_UINT {
  PC_MASK_CURVES = 1u << 2,
  PC_MASK_SLICE  = 1u << 3,
  PC_MASK_SKIN   = 1u << 4,
  PC_MASK_HAL    = 1u << 5,
};

/// Demosaic, Geometry, Masking & Spatial Uniforms
struct RawPrepFP32Uniforms {
  BT_UINT raw_width;
  BT_UINT raw_height;
  BT_UINT crop_left;
  BT_UINT crop_top;
  BT_UINT out_width;
  BT_UINT out_height;
  BT_UINT cfa_pattern;
  BT_UINT hl_enabled;
  BT_FLOAT4 black;
  BT_FLOAT4 wb_mul;
  float white;
  float hl_clip;
  float rcd_inv_scale;
  float _pad;
};

struct XTransPrepUniforms {
  BT_UINT raw_width;
  BT_UINT raw_height;
  BT_UINT crop_left;
  BT_UINT crop_top;
  BT_UINT out_width;
  BT_UINT out_height;
  BT_UINT hl_enabled;
  BT_UINT _pad0;
  BT_FLOAT4 black;       // per channel: x=R, y=G, z=B
  BT_FLOAT4 wb_mul;      // per channel: x=R, y=G, z=B
  float white;
  float hl_clip;
  float rcd_inv_scale;   // unused here, kept for shared uniform parity
  float _pad1;
  BT_UCHAR xtrans[36];   // 6x6 CFA tags: 0=R, 1=G, 2=B
  BT_UCHAR _pad2[12];
};

struct FlipCropUniforms {
  BT_UINT src_w;
  BT_UINT src_h;
  BT_UINT dst_w;
  BT_UINT dst_h;
  BT_UINT flip_mode;     // 0=none, 3=180, 5=90CCW(EXIF 8), 6=90CW(EXIF 6)
  BT_UINT aa_mode;       // 0=bilinear, 1=Lanczos-2 anti-aliased prefilter
  float cx;              // normalized crop [0..1] in upright space
  float cy;
  float cw;
  float ch;
};

struct MaskShapeF32 {
  BT_UINT kind;          // 0=Circle, 1=Ellipse, 2=Gradient, 3=Brush, 4=Path
  BT_UINT pt_offset;
  BT_UINT pt_count;
  BT_UINT state;         // bit2=INVERSE, bit3=UNION, bit4=INTERSECT, bit5=DIFF
  float cx;
  float cy;
  float rx;
  float ry;
  float rotation;
  float feather;
  float opacity;
  float _pad;
};

struct MaskEvalUniforms {
  BT_UINT width;
  BT_UINT height;
  BT_UINT mask_mode;     // bit1=drawn, bit2=parametric, bit3=raster
  BT_UINT mask_combine;  // bit0=invert_output, bit1=inclusive(OR)
  BT_UINT shape_count;
  BT_UINT blendif;       // bitmask of active parametric channels
  BT_UINT raster_w;
  BT_UINT raster_h;
  BT_UINT raster_invert;
  BT_UINT flip_mode;
  float opacity;         // 0..1
  float crop_cx;
  float crop_cy;
  float crop_cw;
  float crop_ch;
  float feather_radius;  // blendop v14 feathering_radius (px, guided)
  float blur_radius;     // blendop v14 blur_radius (px, plain)
  float _align_pad[3];   // explicit 12B pad so blendif_params sits at byte 80
  BT_FLOAT4 blendif_params[16];  // [min, low, high, max] per channel
  float blendif_boost[16];
};

struct MaskBlurUniforms {
  BT_UINT width;
  BT_UINT height;
  BT_INT radius;         // px, clamped by host
  BT_UINT dir;           // 0=horizontal, 1=vertical
  BT_UINT guided;        // 1=guided by guide image (feathering_radius)
  float inv_sigma_s;
  float inv_sigma_r;
  float _pad;
};

struct CombineAiDrawnMaskUniforms {
  BT_UINT width;
  BT_UINT height;
  BT_UINT combine_op;    // 0=union, 1=intersection, 2=difference, 3=exclusion
  BT_UINT invert_out;    // 1=invert result before opacity
  float opacity;
  float _pad0;
  float _pad1;
  float _pad2;
};

struct SpatialF32Uniforms {
  BT_UINT width;
  BT_UINT height;
  BT_UINT param0;
  BT_UINT param1;
  float f0;
  float f1;
  float f2;
  float f3;
};

struct ToneEqUniforms {
  BT_UINT full_w;
  BT_UINT full_h;
  BT_UINT map_w;
  BT_UINT map_h;
  float exposure_boost;
  float sigma_range;
  float _pad0;
  float _pad1;
};

/// Standalone Pointwise & ColorOut Uniforms
struct ExposureInstUniforms {
  BT_UINT width;
  BT_UINT height;
  BT_UINT has_mask;
  BT_UINT blend_mode;    // 3=normal, 9=multiply, 19=luminance
  float black;
  float scale;           // exp2(ev)
  float opacity;
  float _pad;
};

struct ColorInUniforms {
  BT_UINT width;
  BT_UINT height;
  BT_UINT has_tc;
  BT_UINT _pad0;
  BT_FLOAT4 row0;
  BT_FLOAT4 row1;
  BT_FLOAT4 row2;
  BT_UINT4 hsm_dims;
  BT_UINT4 look_dims;
  float flare_k;
  float flare_s;
  float flare_a;
  float _pad2;
};

struct Mat3Uniforms {
  BT_UINT width;
  BT_UINT height;
  BT_UINT has_mask;
  BT_UINT clip_neg;
  BT_FLOAT4 row0;
  BT_FLOAT4 row1;
  BT_FLOAT4 row2;
  float gamut;
  float opacity;
  float _pad0;
  float _pad1;
};

struct ColorEqualUniforms {
  BT_UINT width;
  BT_UINT height;
  BT_UINT has_mask;
  float opacity;
  float threshold;
  float smoothing_hue;
  float hue_shift_rad;
  float _pad0;
  float sat[8];
  float hue[8];          // radians
  float bright[8];
};

struct ColorBalanceRGBUniforms {
  BT_UINT width;
  BT_UINT height;
  BT_UINT has_mask;
  BT_UINT blend_mode;
  float opacity;
  float shadows_Y, shadows_C, shadows_H;
  float midtones_Y, midtones_C, midtones_H;
  float highlights_Y, highlights_C, highlights_H;
  float global_Y, global_C, global_H;
  float shadows_weight;
  float white_fulcrum;
  float highlights_weight;
  float chroma_shadows, chroma_midtones, chroma_highlights, chroma_global;
  float sat_shadows, sat_midtones, sat_highlights, sat_global;
  float brill_shadows, brill_midtones, brill_highlights, brill_global;
  float mask_grey_fulcrum;
  float vibrance;
  float grey_fulcrum;
  float contrast;
  float hue_angle_rad;
  BT_UINT sat_formula;   // 0=linear Rec2020, 1=Oklab (default)
  BT_UINT _pad0;
  BT_UINT _pad1;
};

// WHY: P20 Track B1 — multi-instance pointwise batch. N stacked instances run in ONE
// WHY: Metal dispatch on a register-resident pixel: the per-instance fused uniform
// WHY: blocks live in a device array so the kernel calls the same pw_exposure /
// WHY: pw_colorbalancergb math per instance in stack order (bit-identical to N
// WHY: sequential single-instance passes).
struct PointwiseBatchUniforms {
  BT_UINT width;
  BT_UINT height;
  BT_UINT count;         // instances in this batch (>= 2)
  BT_UINT flags;         // bit0 = the batch kernel runs the pending colorin stage first
};

// WHY: Drawn-shape mask subset of one batched instance: the batch kernel evaluates
// WHY: this instance's mask inline with the exact mask_eval_f4 shape math.
struct BatchMaskRef {
  BT_UINT shape_base;    // offset of this instance's MaskShapeF32 run
  BT_UINT shape_count;
  BT_UINT mask_mode;
  BT_UINT mask_combine;
  BT_UINT flip_mode;
  float opacity;
  float crop_cx;
  float crop_cy;
  float crop_cw;
  float crop_ch;
  BT_UINT _pad0;
  BT_UINT _pad1;
};

struct AgXUniforms {
  BT_UINT width;
  BT_UINT height;
  float look_lift;
  float look_slope;
  float look_brightness;
  float look_saturation;
  float look_hue_mix;
  float black_ev;
  float white_ev;
  float pivot_x;
  float pivot_y;
  float contrast;
  float toe_power;
  float shoulder_power;
  float gamma;
  float target_black;
  float target_white;
  float chroma_gain;
  float _pad1;
  float _pad2;
  BT_FLOAT4 inset_row0;
  BT_FLOAT4 inset_row1;
  BT_FLOAT4 inset_row2;
  BT_FLOAT4 outset_row0;
  BT_FLOAT4 outset_row1;
  BT_FLOAT4 outset_row2;
};

struct SigmoidUniforms {
  BT_UINT width;
  BT_UINT height;
  BT_UINT color_processing;  // 0=per_channel, 1=rgb_ratio
  float contrast;
  float skew;
  float white_target;
  float black_target;
  float hue_preservation;
  BT_FLOAT4 inset_row0;
  BT_FLOAT4 inset_row1;
  BT_FLOAT4 inset_row2;
  BT_FLOAT4 outset_row0;
  BT_FLOAT4 outset_row1;
  BT_FLOAT4 outset_row2;
};

struct FilmicUniforms {
  BT_UINT width;
  BT_UINT height;
  float grey_source;
  float black_ev;
  float white_ev;
  float contrast;
  float saturation;
  float output_power;
};

struct ToneEqApplyF32Uniforms {
  BT_UINT width;
  BT_UINT height;
  float ev[9];
  float exposure_boost;
  BT_UINT has_mask;
  float opacity;
  float _pad0;
  float _pad1;
};

struct ColorOutUniforms {
  BT_UINT width;
  BT_UINT height;
  BT_UINT transfer_mode; // 0=sRGB/P3, 1=AdobeRGB, 2=Rec2020, 3=linear, 4=EDR, 5=PQ
  BT_UINT flags;         // bit0=clipping_zebras, bits8..15=edr_headroom_q4
  BT_FLOAT4 row0;
  BT_FLOAT4 row1;
  BT_FLOAT4 row2;
  BT_FLOAT4 ox0;
  BT_FLOAT4 ox1;
  BT_FLOAT4 ox2;
  BT_FLOAT4 ix0;
  BT_FLOAT4 ix1;
  BT_FLOAT4 ix2;
};

struct HdrGainMapUniforms {
  BT_UINT out_w;
  BT_UINT out_h;
  BT_UINT hdr_w;
  BT_UINT hdr_h;
  BT_UINT transfer_mode;
  float max_ev;
  float offset_k;
  float knee;
  BT_FLOAT4 row0;
  BT_FLOAT4 row1;
  BT_FLOAT4 row2;
  BT_FLOAT4 lum_w;
};

/// AI Mask Bridge Uniforms
struct AiPreviewUniforms {
  BT_UINT src_w;
  BT_UINT src_h;
  BT_UINT dst_w;
  BT_UINT dst_h;
  float exposure;
  float _pad0;
  float _pad1;
  float _pad2;
};

struct AiMaskPreviewSampleUniforms {
  BT_UINT dst_w;
  BT_UINT dst_h;
  BT_UINT src_w;
  BT_UINT src_h;
  BT_UINT flip_mode;
  BT_UINT _pad0;
  BT_UINT _pad1;
  BT_UINT _pad2;
  BT_FLOAT4 crop;
  BT_FLOAT4 row0;
  BT_FLOAT4 row1;
  BT_FLOAT4 row2;
  float exposure;
  float _pad3;
  float _pad4;
  float _pad5;
  BT_UINT has_geo_warp;
  BT_UINT _pad6;
  BT_UINT _pad7;
  BT_UINT _pad8;
  BT_FLOAT4 geo_row0;
  BT_FLOAT4 geo_row1;
  BT_FLOAT4 geo_row2;
  float par;
  float k1;
  float k2;
  float _pad9;
};

struct AiMaskRefineUniforms {
  BT_UINT width;
  BT_UINT height;
  BT_UINT raw_mask_w;
  BT_UINT raw_mask_h;
  BT_UINT invert;
  BT_UINT has_box;
  BT_UINT has_fg_seed;
  BT_UINT _pad0;
  float feather;
  float opacity;
  float _align_pad[2];   // explicit 8B pad so box sits at byte 48
  BT_FLOAT4 box;
  BT_FLOAT4 fg_color;
  BT_FLOAT4 bg_color;
};

struct AiMaskSensorRefineUniforms {
  BT_UINT width;
  BT_UINT height;
  BT_UINT src_w;
  BT_UINT src_h;
  BT_UINT raw_mask_w;
  BT_UINT raw_mask_h;
  BT_UINT flip_mode;
  BT_UINT invert;
  BT_UINT has_box;
  BT_UINT has_fg_seed;
  float feather;
  float _pad0;
  BT_FLOAT4 crop;
  BT_FLOAT4 box;
  BT_FLOAT4 fg_color;
  BT_FLOAT4 bg_color;
  BT_UINT has_geo_warp;
  BT_UINT _pad1;
  BT_UINT _pad1a;
  BT_UINT _pad1b;
  BT_FLOAT4 geo_row0;
  BT_FLOAT4 geo_row1;
  BT_FLOAT4 geo_row2;
  float par;
  float k1;
  float k2;
  float _pad2;
};

/// Modern Spatial/Geo/LUT IOP Uniforms
struct HotPixelsUniforms {
  BT_UINT raw_width;
  BT_UINT raw_height;
  float threshold;
  float strength;
};

struct CaCorrectRgbUniforms {
  BT_UINT width;
  BT_UINT height;
  float radius;
  float strength;
};

struct AShiftLensUniforms {
  BT_UINT src_w;
  BT_UINT src_h;
  BT_UINT dst_w;
  BT_UINT dst_h;
  BT_FLOAT4 h_row0;
  BT_FLOAT4 h_row1;
  BT_FLOAT4 h_row2;
  float k1;
  float k2;
  float tca_r;
  float tca_b;
  float vig_corr;
  float par;
  float lens_sharpness;
  float _pad1;
};

struct LensSharpUniforms {
  BT_UINT width;
  BT_UINT height;
  float strength;
  float _pad0;
};

struct HazeUniforms {
  BT_UINT width;
  BT_UINT height;
  float strength;
  float distance;
  BT_FLOAT4 airlight;
};

struct Lut3DUniforms {
  BT_UINT width;
  BT_UINT height;
  BT_UINT colorspace;    // 0=sRGB, 1=AdobeRGB, 2=Rec2020
  BT_UINT has_mask;
  float opacity;
  float _pad0;
  float _pad1;
  float _pad2;
  BT_FLOAT4 dom_min;
  BT_FLOAT4 dom_max;
};

struct LocalContrastUniforms {
  BT_UINT width;
  BT_UINT height;
  BT_UINT mode;          // 0=contrastntexture, 1=bilat, 2=sharpen, 3=highpass, 4=lowpass, 5=soften
  BT_UINT radius;
  float f0;
  float f1;
  float f2;
  float f3;
};

struct BlurCensorUniforms {
  BT_UINT width;
  BT_UINT height;
  BT_UINT mode;          // 0=gaussian/lens, 1=motion, 2=censorize
  BT_UINT radius;
  float angle_rad;
  float pixelate;
  BT_UINT has_mask;
  float opacity;
};

struct GrainDitherUniforms {
  BT_UINT width;
  BT_UINT height;
  BT_UINT grain_en;
  BT_UINT dither_en;
  float grain_strength;
  float grain_scale;
  float midtones_bias;
  float dither_amp;
};

struct BordersUniforms {
  BT_UINT src_w;
  BT_UINT src_h;
  BT_UINT dst_w;
  BT_UINT dst_h;
  BT_UINT off_x;
  BT_UINT off_y;
  BT_UINT _pad0;
  BT_UINT _pad1;
  BT_FLOAT4 fill_color;
};

/// P18 Track A — Non-Destructive Pro Retouch (heal / clone / PatchMatch remove)
/// One retouch spot after the host has mapped it into upright working pixels
/// (sensor-space spots are transformed through flip_mode + crop on the host, so
/// the GPU never has to know about EXIF orientation or crop).
struct RetouchSpotGPU {
  BT_UINT kind;        // 0 = heal, 1 = clone, 2 = remove
  BT_UINT _pad0;
  float cx;            // working-space pixel centre x
  float cy;            // working-space pixel centre y
  float sx;            // working-space pixel source x (clone / heal sample)
  float sy;            // working-space pixel source y
  float radius_px;     // spot radius in working pixels
  float feather;       // cosine feather width fraction [0..1]
  float opacity;       // blend strength [0..1]
  float _pad1;
};

struct RetouchUniforms {
  BT_UINT width;       // working image width
  BT_UINT height;      // working image height
  BT_UINT kind;        // 0 = heal, 1 = clone, 2 = remove
  BT_UINT flags;       // bit0 = mask buffer bound
  BT_UINT spot_index;  // index into the RetouchSpotGPU array
  BT_UINT iters;       // PatchMatch iteration index (remove)
  BT_UINT patch_w;     // patch grid width (heal / remove scratch)
  BT_UINT patch_h;     // patch grid height
  BT_UINT hx;          // patch origin x in working pixels
  BT_UINT hy;          // patch origin y in working pixels
  BT_UINT patch_half;  // PatchMatch patch half-size (taps radius)
  BT_UINT seed;        // deterministic PatchMatch seed (spot geometry hash)
  float omega;         // Jacobi relaxation weight (heal)
  float _pad0;
};

/// Fused Pointwise Graph Uniforms (Precompiled Function-Constant Pipeline)
struct FusedPointwiseUniforms {
  BT_UINT width;
  BT_UINT height;
  BT_UINT flags;
  BT_UINT mask_flags;

  BT_UINT transfer_mode;
  BT_UINT sig_color_proc;
  BT_UINT exp_blend_mode;
  BT_UINT cb_blend_mode;

  float te_ev[9];
  float te_exposure_boost;
  float _pad_te[2];

  float exp_black;
  float exp_scale;
  float exp_opacity;
  float _pad_exp;

  BT_FLOAT4 cam_r0;
  BT_FLOAT4 cam_r1;
  BT_FLOAT4 cam_r2;

  BT_FLOAT4 cm_r0;
  BT_FLOAT4 cm_r1;
  BT_FLOAT4 cm_r2;
  float chmix_clip;
  float chmix_opacity;
  float _pad_cm[2];

  BT_FLOAT4 pr_r0;
  BT_FLOAT4 pr_r1;
  BT_FLOAT4 pr_r2;
  BT_FLOAT4 primaries_tint;

  BT_FLOAT4 lv_black;
  BT_FLOAT4 lv_gamma;
  BT_FLOAT4 lv_white;

  float ce_threshold;
  float ce_smoothing;
  float ce_hue_shift;
  float ce_opacity;
  float ce_sat[8];
  float ce_hue[8];
  float ce_bright[8];

  float cb_shadows_Y, cb_shadows_C, cb_shadows_H, cb_shadows_weight;
  float cb_midtones_Y, cb_midtones_C, cb_midtones_H, cb_mask_grey;
  float cb_highlights_Y, cb_highlights_C, cb_highlights_H, cb_highlights_weight;
  float cb_global_Y, cb_global_C, cb_global_H, cb_opacity;
  float cb_chroma_sh, cb_chroma_mi, cb_chroma_hi, cb_chroma_gl;
  float cb_sat_sh, cb_sat_mi, cb_sat_hi, cb_sat_gl;
  float cb_brill_sh, cb_brill_mi, cb_brill_hi, cb_brill_gl;
  float cb_vibrance, cb_grey_fulcrum, cb_contrast, cb_hue_rad;

  float harm_anchor_rad, harm_pull, harm_neutral_prot, mono_highlights;
  float mono_a, mono_b, cc_a_steep, cc_b_steep;
  float split_sh_h, split_sh_s, split_hi_h, split_hi_s;
  float split_balance, neg_dmax, neg_black, neg_gamma;
  BT_FLOAT4 neg_dmin;
  BT_FLOAT4 neg_wb;

  float gnd_density, gnd_hardness, gnd_rot_rad, gnd_offset;
  float vig_scale, vig_falloff, vig_brightness, vig_sat;
  float vig_cx, vig_cy, vig_ratio, _pad_v;

  float agx_lift, agx_slope, agx_brightness, agx_sat;
  float agx_black_ev, agx_white_ev, agx_pivot_x, agx_pivot_y;
  float agx_contrast, agx_toe_p, agx_sh_p, agx_gamma;
  float agx_target_black, agx_target_white, agx_hue_mix, agx_chroma_gain;
  BT_FLOAT4 agx_in0, agx_in1, agx_in2;
  BT_FLOAT4 agx_out0, agx_out1, agx_out2;

  float sig_contrast, sig_skew, sig_white, sig_black;
  float sig_hue_pres, _pad_sig0, _pad_sig1, _pad_sig2;
  BT_FLOAT4 sig_in0, sig_in1, sig_in2;
  BT_FLOAT4 sig_out0, sig_out1, sig_out2;

  float filmic_grey, filmic_black_ev, filmic_white_ev, filmic_contrast;
  float filmic_sat, filmic_out_pow, spektra_contrast, spektra_sat;

  BT_FLOAT4 out_r0, out_r1, out_r2;
  BT_FLOAT4 out_ox0, out_ox1, out_ox2;
  BT_FLOAT4 out_ix0, out_ix1, out_ix2;

  BT_UINT cb_sat_formula, _pad_cb0, _pad_cb1, _pad_cb2;
  BT_UINT4 dng_hsm_dims;
  BT_UINT4 dng_look_dims;
  BT_UINT dng_has_tc;
  float dng_flare_k;
  float dng_flare_s;
  float dng_flare_a;

  BT_UINT grain_en, dither_en;
  float grain_strength, grain_scale, midtones_bias, dither_amp;
  float _pad_gd0, _pad_gd1;

  /// P18 Track B — Programmable Pro Color Engine (curves / colorslice /
  /// skinuniformity / halation) evaluated inline in the fused pointwise kernel.
  float pc_curve_slope_luma, pc_curve_slope_red, pc_curve_slope_green, pc_curve_slope_blue;
  float pc_cs_hue_center_rad, pc_cs_hue_range_rad, pc_cs_chroma_min, pc_cs_luma_min;
  float pc_cs_luma_max, pc_cs_falloff, pc_cs_hue_shift_rad, pc_cs_sat_shift;
  float pc_cs_luma_shift, pc_cs_density, pc_cs_pad0, pc_cs_pad1;
  float pc_sk_anchor_hue_rad, pc_sk_anchor_chroma, pc_sk_anchor_luma, pc_sk_hue_range_rad;
  float pc_sk_hue_unif, pc_sk_chroma_unif, pc_sk_luma_unif, pc_sk_smoothness;
  BT_FLOAT4 pc_hal_tint;
  float pc_hal_strength, pc_bloom_strength, pc_hal_threshold, pc_hal_pad1;
  BT_UINT pc_hal_q_w, pc_hal_q_h, pc_hal_has_mask, pc_hal_pad2;
};

/// P18 Track B — Programmable Pro Color Engine Uniforms (scene-referred FP32)
enum ProColorFlags : BT_UINT {
  PC_FLAG_CURVES_TONAL   = 1u << 0,
  PC_FLAG_CURVES_RGB     = 1u << 1,
  PC_FLAG_CURVES_HUE     = 1u << 2,
  PC_FLAG_COLORSLICE     = 1u << 3,
  PC_FLAG_SKINUNIFORMITY = 1u << 4,
  PC_FLAG_MASK_CURVES    = 1u << 5,
  PC_FLAG_MASK_SLICE     = 1u << 6,
  PC_FLAG_MASK_SKIN      = 1u << 7,
};

struct ProColorUniforms {
  BT_UINT width;
  BT_UINT height;
  BT_UINT flags;
  BT_UINT lut_rev;            // monotone bake revision (diagnostic only)

  float curve_slope_luma;     // d(monotone curve)/d(perceptual x) at x = 1 (HDR shoulder)
  float curve_slope_red;
  float curve_slope_green;
  float curve_slope_blue;

  float cs_hue_center_rad;
  float cs_hue_range_rad;
  float cs_chroma_min;
  float cs_luma_min;

  float cs_luma_max;
  float cs_falloff;
  float cs_hue_shift_rad;
  float cs_sat_shift;

  float cs_luma_shift;
  float cs_density;
  float cs_pad0;
  float cs_pad1;

  float sk_anchor_hue_rad;
  float sk_anchor_chroma;
  float sk_anchor_luma;
  float sk_hue_range_rad;

  float sk_hue_unif;
  float sk_chroma_unif;
  float sk_luma_unif;
  float sk_smoothness;
};

struct HalationUniforms {
  BT_UINT width;              // full working resolution
  BT_UINT height;
  BT_UINT q_w;                // quarter-resolution halation grid
  BT_UINT q_h;

  float threshold;
  float hal_strength;
  float hal_sigma;            // quarter-res texel sigma of the halation pyramid
  float hal_tint_r;           // luma-normalized red-orange scatter tint (R > G > B)
  float hal_tint_g;
  float hal_tint_b;
  float bloom_strength;
  float bloom_sigma;          // quarter-res texel sigma of the bloom pyramid
  BT_UINT has_mask;
  BT_UINT _pad0;
};

struct HalationBlurUniforms {
  BT_UINT q_w;
  BT_UINT q_h;
  float sigma;
  BT_UINT _pad0;
};


/// P18 Track C — Live Pro Scopes & ICC Soft-Proofing Uniforms

/// Per-pixel scatter + metric accumulation uniforms (compute_pro_scopes_f4).
struct ProScopesUniforms {
  BT_UINT width;
  BT_UINT height;
  BT_UINT flags;          // bit0 soft-proof active, bit1 gamut warning, bit2 gamut LUT valid
  BT_UINT sample_mask;    // (x + y*3) & sample_mask == 0 select metric samples
  float gamut_threshold;
  float scope_gain;       // vectorscope / waveform / parade density gain
  float lut_scale;        // (N-1)/N 3D LUT coordinate scale
  float lut_offset;       // 0.5/N    3D LUT texel-centre offset
};

/// Scope texture renderer uniforms (render_pro_scopes_tex_f4).
struct ProScopeRenderUniforms {
  BT_UINT kind;           // 0=vectorscope 1=luma waveform 2=RGB parade
  BT_UINT out_w;
  BT_UINT out_h;
  float gain;
};

/// Density buffer clear uniforms (clear_pro_scopes_f4).
struct ProScopeClearUniforms {
  BT_UINT vs_n;
  BT_UINT wf_n;
  BT_UINT pd_n;
  BT_UINT pad;
};

/// ICC soft-proof colorout uniforms (softproof_colorout_*_f4).
struct SoftProofUniforms {
  BT_UINT width;
  BT_UINT height;
  BT_UINT flags;          // bit0 gamut warning overlay, bit1 count out-of-gamut pixels
  float gamut_threshold;
  float lut_scale;        // (N-1)/N
  float lut_offset;       // 0.5/N
  float warn_strength;
  float _pad0;
};

/// -----------------------------------------------------------------------------
/// P19 Track B — Unlimited Multi-Instance Compiled Layer DAG
/// -----------------------------------------------------------------------------
enum LayerGpuOp : BT_UINT {
  LAYER_OP_EXPOSURE        = 0,
  LAYER_OP_COLORBALANCERGB = 1,
  LAYER_OP_TONEEQUAL       = 2,
  LAYER_OP_CURVES          = 3,
  LAYER_OP_COLORSLICE      = 4,
  LAYER_OP_SKINUNIFORMITY  = 5,
  LAYER_OP_CHANNELMIXER    = 6,
  LAYER_OP_COLOREQUAL      = 7,
  LAYER_OP_LUT3D           = 8,
};

enum LayerGpuFlags : BT_UINT {
  LAYER_FLAG_MASKED        = 1u << 0,
  LAYER_FLAG_MASK_BUFFER   = 1u << 1,
  LAYER_FLAG_CURVES_LUMA   = 1u << 2,
  LAYER_FLAG_CURVES_RGB    = 1u << 3,
  LAYER_FLAG_CURVES_HUE    = 1u << 4,
  LAYER_FLAG_MASK_ELLIPSE  = 1u << 5,
};

enum LayerDagFinishFlags : BT_UINT {
  LAYER_DAG_FLAG_COLORIN    = 1u << 0,
  LAYER_DAG_FINISH_PACK16   = 1u << 1,
  LAYER_DAG_FINISH_PACK8    = 1u << 2,
  LAYER_DAG_FINISH_BLIT     = 1u << 3,
};

struct LayerDagUniforms {
  BT_UINT width;
  BT_UINT height;
  BT_UINT layer_count;
  BT_UINT flip_mode;
  float crop_cx;
  float crop_cy;
  float crop_cw;
  float crop_ch;
  BT_UINT flags;
  BT_UINT tail_sbits;
  BT_UINT reserved0;
  BT_UINT reserved1;
};

struct LayerGpuLayer {
  BT_UINT op;
  BT_UINT flags;
  BT_UINT mask_slot;
  BT_UINT shape_offset;
  BT_UINT curve_lut_offset;
  BT_UINT reserved0;
  BT_UINT reserved1;
  BT_UINT reserved2;

  float exp_black;
  float exp_scale;
  float exp_blend;
  float exp_opacity;

  float te_ev[9];
  float te_exposure_boost;
  float te_reserved0;
  float te_reserved1;

  BT_FLOAT4 cm_r0;
  BT_FLOAT4 cm_r1;
  BT_FLOAT4 cm_r2;
  float chmix_clip;
  float chmix_opacity;
  float chmix_reserved0;
  float chmix_reserved1;

  float ce_threshold;
  float ce_smoothing;
  float ce_hue_shift;
  float ce_opacity;
  float ce_sat[8];
  float ce_hue[8];
  float ce_bright[8];

  float cb_shadows_Y, cb_shadows_C, cb_shadows_H, cb_shadows_weight;
  float cb_midtones_Y, cb_midtones_C, cb_midtones_H, cb_mask_grey;
  float cb_highlights_Y, cb_highlights_C, cb_highlights_H, cb_highlights_weight;
  float cb_global_Y, cb_global_C, cb_global_H, cb_opacity;
  float cb_chroma_sh, cb_chroma_mi, cb_chroma_hi, cb_chroma_gl;
  float cb_sat_sh, cb_sat_mi, cb_sat_hi, cb_sat_gl;
  float cb_brill_sh, cb_brill_mi, cb_brill_hi, cb_brill_gl;
  float cb_vibrance, cb_grey_fulcrum, cb_contrast, cb_hue_rad;
  BT_UINT cb_sat_formula;
  BT_UINT cb_reserved0;
  BT_UINT cb_reserved1;
  BT_UINT cb_reserved2;

  float pc_curve_slope_luma;
  float pc_curve_slope_red;
  float pc_curve_slope_green;
  float pc_curve_slope_blue;
  float pc_cs_hue_center_rad;
  float pc_cs_hue_range_rad;
  float pc_cs_chroma_min;
  float pc_cs_luma_min;
  float pc_cs_luma_max;
  float pc_cs_falloff;
  float pc_cs_hue_shift_rad;
  float pc_cs_sat_shift;
  float pc_cs_luma_shift;
  float pc_cs_density;
  float pc_cs_reserved0;
  float pc_cs_reserved1;
  float pc_sk_anchor_hue_rad;
  float pc_sk_anchor_chroma;
  float pc_sk_anchor_luma;
  float pc_sk_hue_range_rad;
  float pc_sk_hue_unif;
  float pc_sk_chroma_unif;
  float pc_sk_luma_unif;
  float pc_sk_smoothness;

  float mf_cx;
  float mf_cy;
  float mf_a;
  float mf_b;
  float mf_c;
  float mf_d;
  float mf_fn;
  float mf_fn2;
  float mf_affine_a;
  float mf_affine_b;
};

#ifndef __METAL_VERSION__

// ABI: portable vector helper layout locks (16-byte alignment on every backend).
static_assert(sizeof(bt_float2) == 8 && alignof(bt_float2) == 8, "bt_float2 ABI mismatch");
static_assert(sizeof(bt_float3) == 16 && alignof(bt_float3) == 16, "bt_float3 ABI mismatch");
static_assert(sizeof(bt_float4) == 16 && alignof(bt_float4) == 16, "bt_float4 ABI mismatch");
static_assert(sizeof(bt_uint4) == 16 && alignof(bt_uint4) == 16, "bt_uint4 ABI mismatch");
static_assert(sizeof(bt_float4x4) == 64 && alignof(bt_float4x4) == 16, "bt_float4x4 ABI mismatch");

/// Compile-Time Host/Device Layout Locks (Zero Implicit Alignment Drift)
static_assert(offsetof(RawPrepFP32Uniforms, black) == 32 &&
              offsetof(RawPrepFP32Uniforms, wb_mul) == 48 &&
              sizeof(RawPrepFP32Uniforms) == 80,
              "RawPrepFP32Uniforms layout mismatch");

static_assert(offsetof(XTransPrepUniforms, black) == 32 &&
              offsetof(XTransPrepUniforms, wb_mul) == 48 &&
              offsetof(XTransPrepUniforms, xtrans) == 80 &&
              sizeof(XTransPrepUniforms) == 128,
              "XTransPrepUniforms layout mismatch");

static_assert(sizeof(FlipCropUniforms) == 40, "FlipCropUniforms size mismatch");
static_assert(sizeof(MaskShapeF32) == 48, "MaskShapeF32 size mismatch");

static_assert(offsetof(MaskEvalUniforms, blendif_params) == 80 &&
              offsetof(MaskEvalUniforms, blendif_boost) == 336 &&
              sizeof(MaskEvalUniforms) == 400,
              "MaskEvalUniforms layout mismatch");

static_assert(sizeof(MaskBlurUniforms) == 32, "MaskBlurUniforms size mismatch");
static_assert(sizeof(CombineAiDrawnMaskUniforms) == 32, "CombineAiDrawnMaskUniforms size mismatch");
static_assert(sizeof(SpatialF32Uniforms) == 32, "SpatialF32Uniforms size mismatch");
static_assert(sizeof(ToneEqUniforms) == 32, "ToneEqUniforms size mismatch");
static_assert(sizeof(ExposureInstUniforms) == 32, "ExposureInstUniforms size mismatch");

static_assert(offsetof(ColorInUniforms, row0) == 16 &&
              offsetof(ColorInUniforms, hsm_dims) == 64 &&
              offsetof(ColorInUniforms, look_dims) == 80 &&
              sizeof(ColorInUniforms) == 112,
              "ColorInUniforms layout mismatch");

static_assert(offsetof(Mat3Uniforms, row0) == 16 &&
              sizeof(Mat3Uniforms) == 80,
              "Mat3Uniforms layout mismatch");

static_assert(offsetof(ColorEqualUniforms, sat) == 32 &&
              sizeof(ColorEqualUniforms) == 128,
              "ColorEqualUniforms layout mismatch");

static_assert(sizeof(ColorBalanceRGBUniforms) == 160, "ColorBalanceRGBUniforms size mismatch");

static_assert(offsetof(AgXUniforms, inset_row0) == 80 &&
              offsetof(AgXUniforms, outset_row0) == 128 &&
              sizeof(AgXUniforms) == 176,
              "AgXUniforms layout mismatch");

static_assert(offsetof(SigmoidUniforms, inset_row0) == 32 &&
              offsetof(SigmoidUniforms, outset_row0) == 80 &&
              sizeof(SigmoidUniforms) == 128,
              "SigmoidUniforms layout mismatch");

static_assert(sizeof(FilmicUniforms) == 32, "FilmicUniforms size mismatch");
static_assert(sizeof(ToneEqApplyF32Uniforms) == 64, "ToneEqApplyF32Uniforms size mismatch");

static_assert(offsetof(ColorOutUniforms, row0) == 16 &&
              offsetof(ColorOutUniforms, ox0) == 64 &&
              offsetof(ColorOutUniforms, ix0) == 112 &&
              sizeof(ColorOutUniforms) == 160,
              "ColorOutUniforms layout mismatch");

static_assert(offsetof(HdrGainMapUniforms, row0) == 32 &&
              sizeof(HdrGainMapUniforms) == 96,
              "HdrGainMapUniforms layout mismatch");

static_assert(sizeof(AiPreviewUniforms) == 32, "AiPreviewUniforms size mismatch");

static_assert(offsetof(AiMaskPreviewSampleUniforms, crop) == 32 &&
              offsetof(AiMaskPreviewSampleUniforms, row0) == 48 &&
              offsetof(AiMaskPreviewSampleUniforms, row1) == 64 &&
              offsetof(AiMaskPreviewSampleUniforms, row2) == 80 &&
              offsetof(AiMaskPreviewSampleUniforms, geo_row0) == 128 &&
              offsetof(AiMaskPreviewSampleUniforms, par) == 176 &&
              sizeof(AiMaskPreviewSampleUniforms) == 192,
              "AiMaskPreviewSampleUniforms layout mismatch");

static_assert(offsetof(AiMaskRefineUniforms, box) == 48 &&
              offsetof(AiMaskRefineUniforms, fg_color) == 64 &&
              offsetof(AiMaskRefineUniforms, bg_color) == 80 &&
              sizeof(AiMaskRefineUniforms) == 96,
              "AiMaskRefineUniforms layout mismatch");

static_assert(offsetof(AiMaskSensorRefineUniforms, crop) == 48 &&
              offsetof(AiMaskSensorRefineUniforms, box) == 64 &&
              offsetof(AiMaskSensorRefineUniforms, fg_color) == 80 &&
              offsetof(AiMaskSensorRefineUniforms, bg_color) == 96 &&
              offsetof(AiMaskSensorRefineUniforms, geo_row0) == 128 &&
              offsetof(AiMaskSensorRefineUniforms, geo_row1) == 144 &&
              offsetof(AiMaskSensorRefineUniforms, geo_row2) == 160 &&
              offsetof(AiMaskSensorRefineUniforms, par) == 176 &&
              sizeof(AiMaskSensorRefineUniforms) == 192,
              "AiMaskSensorRefineUniforms layout mismatch");

static_assert(sizeof(HotPixelsUniforms) == 16, "HotPixelsUniforms size mismatch");
static_assert(sizeof(CaCorrectRgbUniforms) == 16, "CaCorrectRgbUniforms size mismatch");

static_assert(offsetof(AShiftLensUniforms, h_row0) == 16 &&
              sizeof(AShiftLensUniforms) == 96,
              "AShiftLensUniforms layout mismatch");

static_assert(sizeof(LensSharpUniforms) == 16, "LensSharpUniforms size mismatch");
static_assert(offsetof(HazeUniforms, airlight) == 16 && sizeof(HazeUniforms) == 32, "HazeUniforms layout mismatch");
static_assert(offsetof(Lut3DUniforms, dom_min) == 32 && sizeof(Lut3DUniforms) == 64, "Lut3DUniforms layout mismatch");
static_assert(sizeof(LocalContrastUniforms) == 32, "LocalContrastUniforms size mismatch");
static_assert(sizeof(BlurCensorUniforms) == 32, "BlurCensorUniforms size mismatch");
static_assert(sizeof(GrainDitherUniforms) == 32, "GrainDitherUniforms size mismatch");
static_assert(offsetof(BordersUniforms, fill_color) == 32 && sizeof(BordersUniforms) == 48, "BordersUniforms layout mismatch");

/// P18 Track A — retouch uniform layout locks (host array <-> device struct).
static_assert(offsetof(RetouchSpotGPU, cx) == 8 &&
              offsetof(RetouchSpotGPU, radius_px) == 24 &&
              sizeof(RetouchSpotGPU) == 40,
              "RetouchSpotGPU layout mismatch");
static_assert(offsetof(RetouchUniforms, patch_w) == 24 &&
              offsetof(RetouchUniforms, omega) == 48 &&
              sizeof(RetouchUniforms) == 56,
              "RetouchUniforms layout mismatch");

static_assert(offsetof(FusedPointwiseUniforms, cam_r0) == 96 &&
              offsetof(FusedPointwiseUniforms, cm_r0) == 144 &&
              offsetof(FusedPointwiseUniforms, pr_r0) == 208 &&
              offsetof(FusedPointwiseUniforms, lv_black) == 272 &&
              offsetof(FusedPointwiseUniforms, ce_threshold) == 320 &&
              offsetof(FusedPointwiseUniforms, cb_shadows_Y) == 432 &&
              offsetof(FusedPointwiseUniforms, neg_dmin) == 624 &&
              offsetof(FusedPointwiseUniforms, gnd_density) == 656 &&
              offsetof(FusedPointwiseUniforms, agx_lift) == 704 &&
              offsetof(FusedPointwiseUniforms, agx_in0) == 768 &&
              offsetof(FusedPointwiseUniforms, sig_contrast) == 864 &&
              offsetof(FusedPointwiseUniforms, sig_in0) == 896 &&
              offsetof(FusedPointwiseUniforms, filmic_grey) == 992 &&
              offsetof(FusedPointwiseUniforms, out_r0) == 1024 &&
              offsetof(FusedPointwiseUniforms, cb_sat_formula) == 1168 &&
              offsetof(FusedPointwiseUniforms, dng_hsm_dims) == 1184 &&
              offsetof(FusedPointwiseUniforms, dng_has_tc) == 1216 &&
              offsetof(FusedPointwiseUniforms, grain_en) == 1232 &&
              offsetof(FusedPointwiseUniforms, pc_curve_slope_luma) == 1264 &&
              offsetof(FusedPointwiseUniforms, pc_hal_tint) == 1360 &&
              offsetof(FusedPointwiseUniforms, pc_hal_strength) == 1376 &&
              offsetof(FusedPointwiseUniforms, pc_hal_q_w) == 1392 &&
              sizeof(FusedPointwiseUniforms) == 1408,
              "FusedPointwiseUniforms layout mismatch");

// WHY: P20 Track B1 — multi-instance batch uniform layout locks (host array <-> device).
static_assert(offsetof(PointwiseBatchUniforms, count) == 8 &&
              sizeof(PointwiseBatchUniforms) == 16,
              "PointwiseBatchUniforms layout mismatch");
static_assert(offsetof(BatchMaskRef, opacity) == 20 &&
              offsetof(BatchMaskRef, crop_cx) == 24 &&
              sizeof(BatchMaskRef) == 48,
              "BatchMaskRef layout mismatch");

/// P18 Track B — Pro Color Engine layout locks (host/device drift = compile error)
static_assert(offsetof(ProColorUniforms, curve_slope_luma) == 16 &&
              offsetof(ProColorUniforms, cs_hue_center_rad) == 32 &&
              offsetof(ProColorUniforms, sk_anchor_hue_rad) == 80 &&
              sizeof(ProColorUniforms) == 112,
              "ProColorUniforms layout mismatch");

static_assert(offsetof(HalationUniforms, threshold) == 16 &&
              offsetof(HalationUniforms, hal_tint_r) == 28 &&
              offsetof(HalationUniforms, bloom_strength) == 40 &&
              offsetof(HalationUniforms, has_mask) == 48 &&
              sizeof(HalationUniforms) == 56,
              "HalationUniforms layout mismatch");

static_assert(offsetof(HalationBlurUniforms, sigma) == 8 && sizeof(HalationBlurUniforms) == 16,
              "HalationBlurUniforms layout mismatch");

/// P18 Track C — live pro scopes & ICC soft-proof uniform layout locks
static_assert(sizeof(ProScopesUniforms) == 32, "ProScopesUniforms size mismatch");
static_assert(sizeof(ProScopeRenderUniforms) == 16, "ProScopeRenderUniforms size mismatch");
static_assert(sizeof(ProScopeClearUniforms) == 16, "ProScopeClearUniforms size mismatch");
static_assert(sizeof(SoftProofUniforms) == 32, "SoftProofUniforms size mismatch");

/// P19 Track B — compiled layer DAG uniform layout locks
static_assert(offsetof(LayerDagUniforms, flags) == 32 && sizeof(LayerDagUniforms) == 48,
              "LayerDagUniforms size mismatch");
static_assert(offsetof(LayerGpuLayer, cm_r0) == 96 &&
              offsetof(LayerGpuLayer, cb_shadows_Y) == 272 &&
              offsetof(LayerGpuLayer, cb_sat_formula) == 400 &&
              offsetof(LayerGpuLayer, pc_curve_slope_luma) == 416 &&
              offsetof(LayerGpuLayer, mf_cx) == 512 &&
              sizeof(LayerGpuLayer) == 560,
              "LayerGpuLayer layout mismatch");

}  // namespace bt
#endif

#undef BT_UINT
#undef BT_INT
#undef BT_UCHAR
#undef BT_FLOAT4
#undef BT_UINT4
#undef BT_GPU_POD_VECTORS
#undef BT_GPU_HIP_VECTORS
#undef BT_GPU_CLANG_VECTORS
