#pragma once

#include "core/types.h"

#include <cstdint>
#include <memory>
#include <string>

namespace bt {

// Native Apple Silicon CoreML neural runners for v0.9.0:
//   1. ai_raw_denoise : Ansel unified Bayer + Fuji X-Trans U-Net (ANE: MLComputeUnitsAll)
//   2. ai_denoise     : SCUNet-color-real-psnr 256x256 tiled RGB (CPU_AND_GPU)
//   3. ai_upscale     : RealPLKSR 2x / 4x 512x512 tiled SR (CPU_AND_GPU)
//
// Zero ONNX Runtime, zero game-scaler or non-neural VST/DWT fallbacks.
// Every runner fails loudly with [MODEL_NOT_INSTALLED] when weights are absent.
class NeuralDenoiseSrEngine {
 public:
  NeuralDenoiseSrEngine();
  ~NeuralDenoiseSrEngine();

  NeuralDenoiseSrEngine(const NeuralDenoiseSrEngine&) = delete;
  NeuralDenoiseSrEngine& operator=(const NeuralDenoiseSrEngine&) = delete;

  // Pre-demosaic CFA neural denoiser (supports both 2x2 Bayer & 6x6 Fuji X-Trans).
  bool run_ansel_raw_denoise_u16(const uint16_t* raw_in,
                                 uint16_t* raw_out,
                                 uint32_t raw_w,
                                 uint32_t raw_h,
                                 const RawImageInfo& raw_info,
                                 const AiRawDenoiseParams& params,
                                 std::string& out_backend,
                                 double& out_ms,
                                 std::string& err,
                                 const std::string& models_dir_override = "");

  // Post-demosaic scene-linear Rec.2020 RGBA float4 neural denoiser (SCUNet).
  // Preserves HDR > 1.0 and alpha channel cleanly. `iso == 0` disables EXIF ISO gating
  // (processed RGB inputs); `iso > 0` gently gates base-ISO RAWs (`smoothstep(100, 400, iso)`).
  bool run_scunet_rgb_denoise_f4(const float* rgba_in,
                                 float* rgba_out,
                                 uint32_t width,
                                 uint32_t height,
                                 const AiRgbDenoiseParams& params,
                                 std::string& out_backend,
                                 double& out_ms,
                                 std::string& err,
                                 const std::string& models_dir_override = "",
                                 float iso = 0.0f);

  // Print-safe scene-linear Rec.2020 RGBA float4 neural upscaler (RealPLKSR 2x / 4x).
  // `rgba_out` must hold `out_w * out_h * 4` floats, where `(out_w, out_h)` defaults
  // to `(width * scale, height * scale)` unless `out_w_override`/`out_h_override` are set.
  bool run_realplksr_upscale_f4(const float* rgba_in,
                                float* rgba_out,
                                uint32_t width,
                                uint32_t height,
                                const AiUpscaleParams& params,
                                std::string& out_backend,
                                double& out_ms,
                                std::string& err,
                                const std::string& models_dir_override = "",
                                uint32_t out_w_override = 0u,
                                uint32_t out_h_override = 0u);

  // Release cached CoreML model handles (optional memory reclaim).
  void clear_cache();

  // Prewarms a CoreML model into the process-wide thread-safe cache (safe to
  // call from a background prewarm queue concurrently with RAW decode / Metal init).
  static bool prewarm_model(const std::string& model_id,
                            const std::string& task,
                            const std::string& models_dir_override = "",
                            std::string* err = nullptr);

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace bt
