#pragma once

#include "core/types.h"
#include <cstdint>
#include <string>
#include <vector>

#ifdef __OBJC__
#import <Metal/Metal.h>
#endif

namespace bt {

// Returns JSON describing all 4 native Apple Silicon AI tasks, active backends,
// and discovered CoreML (.mlmodelc/.mlpackage) model directories.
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
                               std::string& err);

#ifdef __OBJC__
// Native Apple Silicon AI Engine (CoreML ANE + Apple Vision + MetalFX Hardware Scaler).
// Zero ONNX Runtime dependency.
class AneEngine {
 public:
  explicit AneEngine(id<MTLDevice> device);
  ~AneEngine();

  // Feature 1: Promptable AI Subject / Instance Mask (Apple Vision ANE / CoreML SAM 2.1).
  // Takes GPU-rendered BGRA8 preview -> returns coarse float [0..1] mask in Shared MTLBuffer.
  bool compute_ai_mask_f32(const uint8_t* bgra8,
                           uint32_t width,
                           uint32_t height,
                           const AiMaskSpec& spec,
                           id<MTLBuffer> __strong& out_mask_buf,
                           uint32_t& out_w,
                           uint32_t& out_h,
                           std::string& out_backend,
                           double& out_ms);

  // Legacy v0.1 helper kept for backward compatibility with bench_slider
  id<MTLTexture> compute_subject_mask_zero_copy(const uint8_t* rgba8,
                                                uint32_t width,
                                                uint32_t height,
                                                double& out_ane_ms);

  // Feature 4: Native Apple MetalFX Hardware Spatial Upscaler (2x per stage, chainable to 4x).
  // Encodes directly into the caller's MTLCommandBuffer (zero CPU sync, zero copy!).
  bool encode_metalfx_upscale(id<MTLCommandBuffer> cb,
                              id<MTLTexture> src_tex,
                              id<MTLTexture> dst_tex,
                              std::string& out_backend,
                              std::string& err);

  // Feature 5 (v0.7.0): Tiled CoreML ANE Joint Bayer Raw Denoise (auto-activates when rawnind_bayer.mlmodelc/.mlpackage is installed).
  // Tiles carry a 32-quad halo of real context and overlap-add with a normalized
  // feather window, so CoreML mode has no tile seams and honors `blend`.
  bool run_coreml_raw_denoise_u16(const uint16_t* raw_in,
                                  uint16_t* raw_out,
                                  uint32_t raw_w,
                                  uint32_t raw_h,
                                  const float black[4],
                                  float white,
                                  float strength,
                                  float blend,
                                  std::string& out_backend,
                                  double& out_ms);

  id<MTLTexture> dummy_mask_texture() const { return dummy_tex_; }

 private:
  id<MTLDevice> device_;
  id<MTLTexture> dummy_tex_ = nil;
  id<MTLTexture> cached_mask_tex_ = nil;
  id<MTLBuffer> cached_ai_mask_buf_ = nil;
};
#endif

}  // namespace bt
