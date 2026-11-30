#import "metal/shader_fuser.h"
#import <Foundation/Foundation.h>
#include <cstdio>
#include <sstream>
#include <string>

namespace bt {

ShaderGraphFuser::ShaderGraphFuser(id<MTLDevice> device) : device_(device) {}

static uint32_t popcount32(uint32_t x) {
  return uint32_t(__builtin_popcount(x));
}

id<MTLComputePipelineState> ShaderGraphFuser::get_fused_pipeline(uint32_t stage_bits,
                                                                 uint32_t mask_bits,
                                                                 uint32_t& out_ops_fused) {
  out_ops_fused = popcount32(stage_bits & ~(STAGE_OUT_PACK8 | STAGE_OUT_PACK16));
  const uint64_t key = (uint64_t(stage_bits) << 32) | uint64_t(mask_bits);
  auto it = cache_.find(key);
  if (it != cache_.end()) return it->second;
  id<MTLComputePipelineState> pso = compile_variant(stage_bits, mask_bits);
  if (pso) cache_[key] = pso;
  return pso;
}

id<MTLComputePipelineState> ShaderGraphFuser::get_single_stage_pipeline(uint32_t single_bit,
                                                                        uint32_t mask_bits) {
  uint32_t dummy = 0;
  return get_fused_pipeline(single_bit, mask_bits, dummy);
}

id<MTLComputePipelineState> ShaderGraphFuser::compile_variant(uint32_t stage_bits,
                                                              uint32_t mask_bits) {
  const bool pack8 = (stage_bits & STAGE_OUT_PACK8) != 0;
  const bool pack16 = (stage_bits & STAGE_OUT_PACK16) != 0;

  std::ostringstream ss;
  ss << R"MSL(
#include <metal_stdlib>
using namespace metal;

struct FusedPointwiseUniforms {
  uint width;
  uint height;
  uint flags;
  uint mask_flags;

  float te_ev[9];
  float te_sigma_spatial;
  float _pad_te0;
  float _pad_te1;

  float exp_black;
  float exp_scale;
  float exp_mask_opacity;
  float _pad0;

  float4 cam_to_rec2020[3];
  float4 chmix[3];
  float chmix_sat;
  float chmix_clip;
  float _pad1;
  float _pad2;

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

  float filmic_grey;
  float filmic_black_ev;
  float filmic_white_ev;
  float filmic_contrast;
  float filmic_saturation;
  float filmic_white_target;
  float filmic_black_target;
  float filmic_output_power;

  float agx_exposure;
  float agx_contrast;
  float agx_saturation;
  float _pad5;

  float ane_exp_boost;
  float ane_strength;
  float _pad6;
  float _pad7;

  float4 work_to_out[3];
};

static inline float3 mat3_apply(constant float4 m[3], float3 v) {
  return float3(dot(m[0].xyz, v), dot(m[1].xyz, v), dot(m[2].xyz, v));
}

static inline float srgb_trc(float x) {
  x = clamp(x, 0.0f, 1.0f);
  return (x <= 0.0031308f) ? (12.92f * x) : (1.055f * pow(x, 1.0f / 2.4f) - 0.055f);
}

static inline float filmic_spline(float x, float grey, float black_ev, float white_ev,
                                  float contrast, float white_t, float black_t, float out_pow) {
  float dr = max(white_ev - black_ev, 0.5f);
  float log_x = (log2(max(x, 1e-6f) / max(grey, 1e-4f)) - black_ev) / dr;
  float t = clamp(log_x, 0.0f, 1.0f);
  float pivot = clamp(-black_ev / dr, 0.05f, 0.95f);
  float c = max(contrast, 0.25f);
  float y = (t <= pivot) ? (pivot * pow(t / pivot, c))
                         : (1.0f - (1.0f - pivot) * pow((1.0f - t) / (1.0f - pivot), c));
  float mapped = mix(black_t, white_t, clamp(y, 0.0f, 1.0f));
  return pow(max(mapped, 0.0f), 1.0f / max(out_pow * 0.45f, 0.5f));
}

static inline float3 agx_tonemap(float3 rgb, float exp_ev, float contrast, float sat) {
  rgb = max(rgb * exp2(exp_ev), float3(1e-6f));
  const float3x3 inset = float3x3(
      float3(0.84247906f, 0.04232824f, 0.04237565f),
      float3(0.07843360f, 0.87846864f, 0.07843360f),
      float3(0.07922375f, 0.07916613f, 0.87914297f));
  const float3x3 outset = float3x3(
      float3(1.19687900f, -0.05289685f, -0.05297163f),
      float3(-0.09802088f, 1.15190313f, -0.09804345f),
      float3(-0.09902974f, -0.09896118f, 1.15107367f));
  float3 v = inset * rgb;
  v = clamp((log2(max(v, 1e-6f)) + 12.47393f) / 16.5f, 0.0f, 1.0f);
  float3 v2 = v * v, v4 = v2 * v2;
  v = 15.5f * v4 * v2 - 40.14f * v4 * v + 31.96f * v4 - 6.868f * v2 * v + 0.4298f * v2 + 0.1191f * v - 0.00232f;
  v = pow(clamp(v, 0.0f, 1.0f), float3(contrast));
  float luma = dot(v, float3(0.2126f, 0.7152f, 0.0722f));
  v = mix(float3(luma), v, sat);
  return clamp(outset * v, 0.0f, 1.0f);
}

kernel void fused_pointwise_dag(device const half4* inBuf [[buffer(0)]],
)MSL";

  if (pack8) {
    ss << "                                device uchar4* outBuf [[buffer(1)]],\n";
  } else if (pack16) {
    ss << "                                device ushort4* outBuf [[buffer(1)]],\n";
  } else {
    ss << "                                device half4* outBuf [[buffer(1)]],\n";
  }

  ss << R"MSL(                                constant FusedPointwiseUniforms& u [[buffer(2)]],
                                device const half* expMask [[buffer(3)]],
                                device const half* cbMask [[buffer(4)]],
                                texture2d<float, access::sample> aneMaskTex [[texture(0)]],
                                texture2d<float, access::sample> teLumTex [[texture(1)]],
                                uint2 gid [[thread_position_in_grid]]) {
  if (gid.x >= u.width || gid.y >= u.height) return;
  const uint idx = gid.y * u.width + gid.x;
  float4 px = float4(inBuf[idx]);
  float3 rgb = px.rgb;
  constexpr sampler lin_s(coord::normalized, address::clamp_to_edge, filter::linear);
  const float2 uv = (float2(gid) + 0.5f) / float2(float(u.width), float(u.height));
)MSL";

  // FUSED Tone Equalizer apply (zero extra full-res memory pass!)
  if (stage_bits & STAGE_TONEEQUAL) {
    ss << R"MSL(
  {
    float lum_ev = teLumTex.sample(lin_s, uv).r;
    float inv_2s2 = 1.0f / max(2.0f * u.te_sigma_spatial * u.te_sigma_spatial, 0.5f);
    float ev_corr = 0.0f, bsum = 0.0f;
    for (int k = 0; k < 9; ++k) {
      float diff = lum_ev - (-8.0f + float(k));
      float bw = exp(-diff * diff * inv_2s2);
      ev_corr += u.te_ev[k] * bw;
      bsum += bw;
    }
    rgb *= exp2(ev_corr / max(bsum, 1e-6f));
  }
)MSL";
  }

  if (stage_bits & STAGE_EXPOSURE) {
    ss << R"MSL(
  {
    float3 exp_rgb = (rgb - u.exp_black) * u.exp_scale;
)MSL";
    if (mask_bits & 1u) {
      ss << "    float m = clamp(float(expMask[idx]) * u.exp_mask_opacity, 0.0f, 1.0f);\n"
            "    rgb = mix(rgb, exp_rgb, m);\n";
    } else {
      ss << "    rgb = exp_rgb;\n";
    }
    ss << "  }\n";
  }

  if (stage_bits & STAGE_COLORIN) {
    ss << "  rgb = mat3_apply(u.cam_to_rec2020, rgb);\n";
  }

  if (stage_bits & STAGE_CHANNELMIXER) {
    ss << R"MSL(
  {
    rgb = mat3_apply(u.chmix, rgb);
    if (u.chmix_clip > 0.5f) rgb = max(rgb, float3(0.0f));
    float y = dot(rgb, float3(0.2627f, 0.6780f, 0.0593f));
    rgb = mix(float3(y), rgb, 1.0f + u.chmix_sat);
  }
)MSL";
  }

  if (stage_bits & STAGE_COLORBALANCERGB) {
    ss << R"MSL(
  {
    float3 orig = rgb;
    float y = max(dot(rgb, float3(0.2627f, 0.6780f, 0.0593f)), 1e-6f);
    float w_s = clamp(1.0f - smoothstep(0.0f, 0.35f, y), 0.0f, 1.0f);
    float w_h = smoothstep(0.35f, 1.2f, y);
    float w_m = max(0.0f, 1.0f - w_s - w_h);
    float gain = (1.0f + u.cb_global_Y) * (1.0f + w_s * u.cb_shadows_Y + w_m * u.cb_midtones_Y + w_h * u.cb_highlights_Y);
    float3 c = max(rgb * max(gain, 0.05f), float3(0.0f));
    float p = max(1.0f + u.cb_contrast, 0.1f);
    c = u.cb_grey_fulcrum * pow(max(c / max(u.cb_grey_fulcrum, 1e-4f), float3(1e-6f)), float3(p));
    float yc = dot(c, float3(0.2627f, 0.6780f, 0.0593f));
    float sat_now = length(c - float3(yc)) / max(yc, 0.05f);
    float vib = u.cb_vibrance * (1.0f - clamp(sat_now, 0.0f, 1.0f));
    float sat_mul = max(0.0f, 1.0f + u.cb_chroma + u.cb_saturation + vib);
    c = max(mix(float3(yc), c, sat_mul), float3(0.0f));
)MSL";
    if (mask_bits & 2u) {
      ss << "    float m = clamp(float(cbMask[idx]) * u.cb_mask_opacity, 0.0f, 1.0f);\n"
            "    rgb = mix(orig, c, m);\n";
    } else {
      ss << "    rgb = c;\n";
    }
    ss << "  }\n";
  }

  if (stage_bits & STAGE_ANE_MASK) {
    ss << R"MSL(
  {
    float m = aneMaskTex.sample(lin_s, uv).r * u.ane_strength;
    rgb *= exp2(u.ane_exp_boost * m);
  }
)MSL";
  }

  if (stage_bits & STAGE_FILMICRGB) {
    ss << R"MSL(
  {
    float norm = max(max(rgb.r, max(rgb.g, rgb.b)), 1e-6f);
    float mapped_norm = filmic_spline(norm, u.filmic_grey, u.filmic_black_ev, u.filmic_white_ev,
                                      u.filmic_contrast, u.filmic_white_target, u.filmic_black_target,
                                      u.filmic_output_power);
    rgb = max(rgb * (mapped_norm / norm), float3(0.0f));
    float y = dot(rgb, float3(0.2627f, 0.6780f, 0.0593f));
    rgb = mix(float3(y), rgb, clamp(1.0f + u.filmic_saturation, 0.0f, 2.0f));
  }
)MSL";
  } else if (stage_bits & STAGE_AGX) {
    ss << "  rgb = agx_tonemap(rgb, u.agx_exposure, u.agx_contrast, u.agx_saturation);\n";
  }

  if (stage_bits & STAGE_COLOROUT_SRGB) {
    ss << R"MSL(
  {
    rgb = mat3_apply(u.work_to_out, rgb);
    rgb = float3(srgb_trc(rgb.r), srgb_trc(rgb.g), srgb_trc(rgb.b));
  }
)MSL";
  } else if (stage_bits & STAGE_COLOROUT_EDR) {
    ss << "  rgb = max(mat3_apply(u.work_to_out, rgb), float3(0.0f));\n";
  }

  // FUSED Output Pack straight to Shared memory (eliminates an entire extra 24MP RAM pass!!)
  if (pack8) {
    ss << "  float3 cl = clamp(rgb, 0.0f, 1.0f);\n"
          "  outBuf[idx] = uchar4(uchar(cl.r * 255.0f + 0.5f), uchar(cl.g * 255.0f + 0.5f), uchar(cl.b * 255.0f + 0.5f), 255);\n}\n";
  } else if (pack16) {
    ss << "  float3 cl = clamp(rgb, 0.0f, 1.0f);\n"
          "  outBuf[idx] = ushort4(ushort(cl.r * 65535.0f + 0.5f), ushort(cl.g * 65535.0f + 0.5f), ushort(cl.b * 65535.0f + 0.5f), 65535);\n}\n";
  } else {
    ss << "  outBuf[idx] = half4(half3(rgb), half(px.a));\n}\n";
  }

  NSError* err = nil;
  NSString* src = [NSString stringWithUTF8String:ss.str().c_str()];
  MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
  opts.mathMode = MTLMathModeSafe;
  id<MTLLibrary> lib = [device_ newLibraryWithSource:src options:opts error:&err];
  if (!lib) {
    std::fprintf(stderr, "[ShaderGraphFuser] MSL compile error: %s\n",
                 err.localizedDescription.UTF8String);
    return nil;
  }
  id<MTLFunction> fn = [lib newFunctionWithName:@"fused_pointwise_dag"];
  return [device_ newComputePipelineStateWithFunction:fn error:&err];
}

}  // namespace bt
