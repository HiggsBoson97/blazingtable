#pragma once

#include "core/types.h"
#include "metal/gpu_uniforms.h"
#include <cstdint>
#include <unordered_map>

#ifdef __OBJC__
#import <Metal/Metal.h>
#endif

namespace bt {

#ifdef __OBJC__
// =============================================================================
// Blazingtable v0.9.4 — Precompiled Function-Constant Shader-Graph Fuser
//
// Replaces cold runtime MSL text compilation (`newLibraryWithSource:`) with
// precompiled AIR specialization (`MTLFunctionConstantValues`) over the shared
// `pointwise_math.h` kernels in `spatial_kernels.metallib`.
// =============================================================================
class ShaderGraphFuser {
 public:
  explicit ShaderGraphFuser(id<MTLDevice> device, id<MTLLibrary> library = nil);

  void set_library(id<MTLLibrary> library) { library_ = library; }

  id<MTLComputePipelineState> get_fused_pipeline(uint32_t stage_bits,
                                                 uint32_t mask_bits,
                                                 uint32_t& out_ops_fused);

  size_t cache_size() const { return cache_.size(); }

 private:
  id<MTLComputePipelineState> compile_variant(uint32_t stage_bits, uint32_t mask_bits);

  id<MTLDevice> device_;
  id<MTLLibrary> library_;
  std::unordered_map<uint64_t, id<MTLComputePipelineState>> cache_;
};
#endif

}  // namespace bt
