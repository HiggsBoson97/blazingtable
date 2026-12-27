#pragma once

#include "core/types.h"
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#ifdef __OBJC__
#import <Metal/Metal.h>
#endif

namespace bt {

class Sam31MaskEngine;

// Returns canonical v0.9.0 JSON describing all CoreML models and installation state.
std::string list_ai_models_json();

// Saves a float [0..1] mask buffer as a 16-bit grayscale PNG (exact sensor/work dimensions).
bool export_mask_png16(const std::string& out_path,
                       const float* mask_f32,
                       uint32_t width,
                       uint32_t height,
                       std::string& err);

// Saves a crisp semi-transparent ruby mask overlay over BGRA8 preview/RGB image for visual QA.
bool export_mask_overlay_image(const std::string& out_path,
                               const uint8_t* bgra8_preview,
                               uint32_t preview_w,
                               uint32_t preview_h,
                               const float* mask_f32,
                               uint32_t mask_w,
                               uint32_t mask_h,
                               std::string& err,
                               uint32_t out_w = 0,
                               uint32_t out_h = 0);

#ifdef __OBJC__
// Native Apple Silicon AI Mask Engine (CoreML SAM 3.1 + BiRefNet v2).
// Zero Apple Vision masking, zero game-scaler upscaling, zero ONNX Runtime, zero silent fallbacks.
class AneEngine {
 public:
  explicit AneEngine(id<MTLDevice> device);
  ~AneEngine();

  // Promptable & Semantic AI Mask (CoreML SAM 3.1 + BiRefNet v2, MLComputeUnitsCPUAndGPU).
  // Takes upright GPU-rendered BGRA8 preview -> returns float [0..1] mask in Shared MTLBuffer.
  // Fails loudly with `[MODEL_NOT_INSTALLED]` when required models are missing.
  bool compute_ai_mask_f32(const uint8_t* bgra8,
                           uint32_t width,
                           uint32_t height,
                           uint32_t exif_orientation,
                           const AiMaskSpec& spec,
                           id<MTLBuffer> __strong& out_mask_buf,
                           uint32_t& out_w,
                           uint32_t& out_h,
                           std::string& out_backend,
                           double& out_ms,
                           std::string& err,
                           uint64_t frame_key = 0,
                           double* out_image_encoder_ms = nullptr,
                           double* out_prompt_ms = nullptr,
                           double* out_birefnet_ms = nullptr,
                           bool* out_disk_cache_hit = nullptr,
                           bool* out_birefnet_disk_cache_hit = nullptr,
                           double* out_disk_load_ms = nullptr);

  void clear_mask_cache();

  static bool prewarm_for_specs(const std::vector<AiMaskSpec>& specs, std::string* err = nullptr);

 private:
  id<MTLDevice> device_;
  std::unique_ptr<Sam31MaskEngine> sam31_;
  std::string sam31_models_root_;
};
#endif

}  // namespace bt
