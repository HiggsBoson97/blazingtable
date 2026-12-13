#pragma once

#include "core/types.h"
#include <cstdint>
#include <unordered_map>

#ifdef __OBJC__
#import <Metal/Metal.h>
#endif

namespace bt {

// =============================================================================
// Blazingtable v0.4.0 — Pure FP32 Runtime MSL Shader-Graph Fuser Uniforms
// Collapses ALL contiguous pointwise FP32 stages (colorin, toneequal apply,
// exposure, channelmixerrgb, primaries, rgblevels, colorequal, colorbalancergb,
// colorharmonizer, negadoctor, monochrome, colorcontrast, splittoning,
// graduatednd, vignette, agx/sigmoid/filmicrgb/spektrafilm, colorout + OETF +
// atomic NaN/Inf audit + 8/16-bit pack or drawable blit) into ONE single
// runtime-compiled Metal 4 kernel!
// =============================================================================
struct FusedPointwiseUniforms {
  uint32_t width;
  uint32_t height;
  uint32_t flags;          // bitmask of enabled pointwise stages
  uint32_t mask_flags;     // bit0=exp_mask, bit1=cb_mask

  uint32_t transfer_mode;  // 0=sRGB, 1=AdobeRGB, 2=Rec2020, 3=linear
  uint32_t sig_color_proc; // 0=per_channel, 1=rgb_ratio
  uint32_t exp_blend_mode;
  uint32_t cb_blend_mode;

  // Tone Equalizer (fused apply from 1/4-res guided lum texture!)
  float te_ev[9];
  float te_exposure_boost;
  float _pad_te[2];

  // Exposure
  float exp_black;
  float exp_scale;
  float exp_opacity;
  float _pad_exp;

  // ColorIn (cam -> Rec2020) as 3 float4 rows
  float cam_to_rec2020[12];

  // ChannelMixerRGB (3x3 CAT16 + mixer)
  float chmix[12];
  float chmix_clip;
  float chmix_opacity;
  float _pad_cm[2];

  // Primaries (3x3 inset/rotation matrix + tint)
  float primaries_mat[12];
  float primaries_tint[4];

  // RGBLevels ([r,g,b] black, gamma, white)
  float lv_black[4];
  float lv_gamma[4];
  float lv_white[4];

  // ColorEqual v4 (8-node polar UCS)
  float ce_threshold;
  float ce_smoothing;
  float ce_hue_shift;
  float ce_opacity;
  float ce_sat[8];
  float ce_hue[8];
  float ce_bright[8];

  // ColorBalanceRGB v5 (full 4-ways + brilliance + vibrance + contrast)
  float cb_shadows_Y, cb_shadows_C, cb_shadows_H, cb_shadows_weight;
  float cb_midtones_Y, cb_midtones_C, cb_midtones_H, cb_mask_grey;
  float cb_highlights_Y, cb_highlights_C, cb_highlights_H, cb_highlights_weight;
  float cb_global_Y, cb_global_C, cb_global_H, cb_opacity;
  float cb_chroma_sh, cb_chroma_mi, cb_chroma_hi, cb_chroma_gl;
  float cb_sat_sh, cb_sat_mi, cb_sat_hi, cb_sat_gl;
  float cb_brill_sh, cb_brill_mi, cb_brill_hi, cb_brill_gl;
  float cb_vibrance, cb_grey_fulcrum, cb_contrast, cb_hue_rad;

  // ColorHarmonizer / Monochrome / ColorContrast / SplitToning / Negadoctor
  float harm_anchor_rad, harm_pull, harm_neutral_prot, mono_highlights;
  float mono_a, mono_b, cc_a_steep, cc_b_steep;
  float split_sh_h, split_sh_s, split_hi_h, split_hi_s;
  float split_balance, neg_dmax, neg_black, neg_gamma;
  float neg_dmin[4];
  float neg_wb[4];

  // GraduatedND & Vignette
  float gnd_density, gnd_hardness, gnd_rot_rad, gnd_offset;
  float vig_scale, vig_falloff, vig_brightness, vig_sat;
  float vig_cx, vig_cy, vig_ratio, _pad_v;

  // AgX v7/v8
  float agx_lift, agx_slope, agx_brightness, agx_sat;
  float agx_black_ev, agx_white_ev, agx_pivot_x, agx_pivot_y;
  float agx_contrast, agx_toe_p, agx_sh_p, agx_gamma;
  float agx_target_black, agx_target_white, agx_hue_mix, agx_chroma_gain;
  float agx_inset[12];
  float agx_outset[12];

  // Sigmoid v3/v4
  float sig_contrast, sig_skew, sig_white, sig_black;
  float sig_hue_pres, _pad_sig0, _pad_sig1, _pad_sig2;
  float sig_inset[12];
  float sig_outset[12];

  // FilmicRGB / SpektraFilm
  float filmic_grey, filmic_black_ev, filmic_white_ev, filmic_contrast;
  float filmic_sat, filmic_out_pow, spektra_contrast, spektra_sat;

  // ColorOut (Rec2020 -> Output Space) as 3 float4 rows
  float work_to_out[12];
  // ColorOut primaries <-> XYZ (D65) for the constant-hue gamut roll-off
  float out_oxyz[12];
  float out_ixyz[12];
  // colorbalancergb chroma engine: 0 = linear Rec2020, 1 = Oklab
  uint32_t cb_sat_formula;
  uint32_t _pad_cb[3];
  // DNG 1.4 color profile tables + DefaultBlackRender optical viewing-flare toe
  uint32_t dng_hsm_dims[4];   // hueDivs, satDivs, valDivs, encoding (0=lin, 1=sRGB)
  uint32_t dng_look_dims[4];  // hueDivs, satDivs, valDivs, encoding (0=lin, 1=sRGB)
  uint32_t dng_has_tc;        // 1 = apply 257-knot ProfileToneCurve LUT
  float dng_flare_k;          // >0 = apply smooth optical flare toe s*x*(x+a)/(x+k)
  float dng_flare_s;          // (0.18 + k) / (0.18 + a)
  float dng_flare_a;          // positive shadow slope floor (prevents deep-shadow crush)
};

enum FusedStageBits : uint32_t {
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
  STAGE_COLOROUT_PACK16  = 1u << 19,
  STAGE_COLOROUT_PACK8   = 1u << 20,
  STAGE_COLOROUT_BLIT    = 1u << 21,
};

#ifdef __OBJC__
class ShaderGraphFuser {
 public:
  explicit ShaderGraphFuser(id<MTLDevice> device);

  id<MTLComputePipelineState> get_fused_pipeline(uint32_t stage_bits,
                                                 uint32_t mask_bits,
                                                 uint32_t& out_ops_fused);

  size_t cache_size() const { return cache_.size(); }

 private:
  id<MTLComputePipelineState> compile_variant(uint32_t stage_bits, uint32_t mask_bits);

  id<MTLDevice> device_;
  std::unordered_map<uint64_t, id<MTLComputePipelineState>> cache_;
};
#endif

}  // namespace bt
