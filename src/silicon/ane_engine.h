#pragma once

#include <cstdint>
#include <string>

#ifdef __OBJC__
#import <Metal/Metal.h>
#endif

namespace bt {

#ifdef __OBJC__
// Native Apple Neural Engine (ANE) accelerator via CoreML/Vision over zero-copy IOSurface.
// Zero ONNX Runtime dependency.
class AneEngine {
 public:
  explicit AneEngine(id<MTLDevice> device);
  ~AneEngine();

  // Generates a foreground/saliency AI mask on the M4 Neural Engine from an RGBA8
  // preview buffer and wraps the resulting IOSurface directly as a zero-copy MTLTexture.
  id<MTLTexture> compute_subject_mask_zero_copy(const uint8_t* rgba8,
                                                uint32_t width,
                                                uint32_t height,
                                                double& out_ane_ms);

  // Returns a tiny 1x1 dummy texture when ANE mask is disabled.
  id<MTLTexture> dummy_mask_texture() const { return dummy_tex_; }

 private:
  id<MTLDevice> device_;
  id<MTLTexture> dummy_tex_ = nil;
  id<MTLTexture> cached_mask_tex_ = nil;
};
#endif

}  // namespace bt
