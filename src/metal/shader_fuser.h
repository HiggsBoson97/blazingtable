#pragma once

#include "core/types.h"
#include <cstdint>
#include <unordered_map>

#ifdef __OBJC__
#import <Metal/Metal.h>
#endif

namespace bt {

// Uniform block passed to the runtime-compiled fused pointwise Metal kernel (half4 I/O!).
// Includes FUSED Tone Equalizer 9-band exposure compensation AND FUSED 8-bit/16-bit packing!
struct FusedPointwiseUniforms {
  uint32_t width;
  uint32_t height;
  uint32_t flags;        // bitmask of enabled pointwise stages
  uint32_t mask_flags;   // bit0=has_exp_mask, bit1=has_cb_mask, bit2=has_ane_mask

  // Tone Equalizer (fused apply from 1/4-res guided lum map!)
  float te_ev[9];
  float te_sigma_spatial;
  float _pad_te0;
  float _pad_te1;

  // Exposure
  float exp_black;
  float exp_scale;
  float exp_mask_opacity;
  float _pad0;

  // ColorIn (cam -> Rec2020) as 3 float4 rows
  float cam_to_rec2020[12];

  // ChannelMixerRGB (3x3) + saturation
  float chmix[12];
  float chmix_sat;
  float chmix_clip;
  float _pad1;
  float _pad2;

  // ColorBalanceRGB
  float cb_shadows_Y;
  float cb_midtones_Y;
  float cb_highlights_Y;
  float cb_global_Y;
  float cb_contrast;
  float cb_vibrance;
  float cb_chroma;
  float cb_saturation;
  float cb_grey_fulcrum;
  float cb_mask_opacity;
  float _pad3;
  float _pad4;

  // FilmicRGB
  float filmic_grey;
  float filmic_black_ev;
  float filmic_white_ev;
  float filmic_contrast;
  float filmic_saturation;
  float filmic_white_target;
  float filmic_black_target;
  float filmic_output_power;

  // AgX
  float agx_exposure;
  float agx_contrast;
  float agx_saturation;
  float _pad5;

  // ANE AI Subject Mask boost
  float ane_exp_boost;
  float ane_strength;
  float _pad6;
  float _pad7;

  // ColorOut (Rec2020 -> sRGB or Display P3) as 3 float4 rows
  float work_to_out[12];
};

enum FusedStageBits : uint32_t {
  STAGE_TONEEQUAL = 1u << 0,
  STAGE_EXPOSURE = 1u << 1,
  STAGE_COLORIN = 1u << 2,
  STAGE_CHANNELMIXER = 1u << 3,
  STAGE_COLORBALANCERGB = 1u << 4,
  STAGE_FILMICRGB = 1u << 5,
  STAGE_AGX = 1u << 6,
  STAGE_ANE_MASK = 1u << 7,
  STAGE_COLOROUT_SRGB = 1u << 8,
  STAGE_COLOROUT_EDR = 1u << 9,
  // Output pack modes fused straight into the same kernel (eliminates extra pack pass!)
  STAGE_OUT_PACK8 = 1u << 10,
  STAGE_OUT_PACK16 = 1u << 11,
};

#ifdef __OBJC__
class ShaderGraphFuser {
 public:
  explicit ShaderGraphFuser(id<MTLDevice> device);

  id<MTLComputePipelineState> get_fused_pipeline(uint32_t stage_bits,
                                                 uint32_t mask_bits,
                                                 uint32_t& out_ops_fused);

  id<MTLComputePipelineState> get_single_stage_pipeline(uint32_t single_bit,
                                                        uint32_t mask_bits);

  size_t cache_size() const { return cache_.size(); }

 private:
  id<MTLComputePipelineState> compile_variant(uint32_t stage_bits, uint32_t mask_bits);

  id<MTLDevice> device_;
  std::unordered_map<uint64_t, id<MTLComputePipelineState>> cache_;
};
#endif

}  // namespace bt
