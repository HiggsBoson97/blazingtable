#import "metal/shader_fuser.h"
#import <Foundation/Foundation.h>
#include <cstdio>

namespace bt {

ShaderGraphFuser::ShaderGraphFuser(id<MTLDevice> device, id<MTLLibrary> library)
    : device_(device), library_(library) {}

id<MTLComputePipelineState> ShaderGraphFuser::compile_variant(uint32_t stage_bits,
                                                              uint32_t mask_bits) {
  if (!device_ || !library_) {
    std::fprintf(stderr, "[blazingtable] FP32 ShaderGraphFuser error: missing Metal device or library\n");
    return nil;
  }
  @autoreleasepool {
    NSString* kernel_name = @"fused_pointwise_f4";
    if (stage_bits & STAGE_COLOROUT_PACK16) kernel_name = @"fused_pointwise_pack16";
    else if (stage_bits & STAGE_COLOROUT_PACK8) kernel_name = @"fused_pointwise_pack8";
    else if (stage_bits & STAGE_COLOROUT_BLIT) kernel_name = @"fused_pointwise_blit";

    MTLFunctionConstantValues* fcv = [[MTLFunctionConstantValues alloc] init];
    for (NSUInteger i = 0; i < 20; ++i) {
      bool enabled = (stage_bits & (1u << i)) != 0u;
      [fcv setConstantValue:&enabled type:MTLDataTypeBool atIndex:i];
    }
    bool mask_exp = (mask_bits & 1u) != 0u;
    bool mask_cb = (mask_bits & 2u) != 0u;
    [fcv setConstantValue:&mask_exp type:MTLDataTypeBool atIndex:20];
    [fcv setConstantValue:&mask_cb type:MTLDataTypeBool atIndex:21];
    // P18 Track B — Programmable Pro Color Engine stages (bits 23..28) and their
    // per-op ModuleMask slots (mask bits 2..5). Each bit is its own function
    // constant so an untouched stage compiles out completely.
    for (NSUInteger i = 0; i < 6; ++i) {
      bool enabled = (stage_bits & (1u << (23u + i))) != 0u;
      [fcv setConstantValue:&enabled type:MTLDataTypeBool atIndex:(22 + i)];
    }
    for (NSUInteger i = 0; i < 4; ++i) {
      bool enabled = (mask_bits & (1u << (2u + i))) != 0u;
      [fcv setConstantValue:&enabled type:MTLDataTypeBool atIndex:(28 + i)];
    }
    // Action bit (not a stage): the pass that precedes the halation blur also
    // writes the quarter-res highlight extraction as a side output.
    bool hal_extract = (stage_bits & (1u << 29u)) != 0u;
    [fcv setConstantValue:&hal_extract type:MTLDataTypeBool atIndex:32];
    // WHY: P33-1 — action bit 30 (not a stage, the twin of STAGE_HAL_EXTRACT's bit 29 at index
    // WHY: 32): the pass that owns the graded frame also merges the threadgroup 1024-bin scope
    // WHY: histogram, so the live scopes never read the plane twice.
    bool pack_scopes = (stage_bits & (1u << 30u)) != 0u;
    [fcv setConstantValue:&pack_scopes type:MTLDataTypeBool atIndex:33];

    NSError* err = nil;
    id<MTLFunction> fn = [library_ newFunctionWithName:kernel_name constantValues:fcv error:&err];
    if (!fn) {
      std::fprintf(stderr, "[blazingtable] FP32 ShaderGraphFuser specialize error (%s): %s\n",
                   kernel_name.UTF8String,
                   err ? err.localizedDescription.UTF8String : "unknown");
      return nil;
    }
    id<MTLComputePipelineState> pso = [device_ newComputePipelineStateWithFunction:fn error:&err];
    if (!pso) {
      std::fprintf(stderr, "[blazingtable] FP32 ShaderGraphFuser PSO error (%s): %s\n",
                   kernel_name.UTF8String,
                   err ? err.localizedDescription.UTF8String : "unknown");
    }
    return pso;
  }
}

id<MTLComputePipelineState> ShaderGraphFuser::get_fused_pipeline(uint32_t stage_bits,
                                                                 uint32_t mask_bits,
                                                                 uint32_t& out_ops_fused) {
  constexpr uint32_t kColorOutMask =
      STAGE_COLOROUT_PACK16 | STAGE_COLOROUT_PACK8 | STAGE_COLOROUT_BLIT;
  // WHY: P33-1 — the scope-histogram action bit rides the stage word (like STAGE_HAL_EXTRACT)
  // WHY: but is not an op: neither the fused-op census nor the op count may see it.
  const uint32_t stage_word = stage_bits & ~(1u << 30u);
  const uint32_t total_stages = uint32_t(__builtin_popcount(stage_word));
  const uint32_t op_count = uint32_t(__builtin_popcount(stage_word & ~kColorOutMask));
  out_ops_fused = (total_stages >= 2u) ? op_count : 0u;

  const uint64_t key = (uint64_t(stage_bits) << 8) | uint64_t(mask_bits & 0xFFu);
  auto it = cache_.find(key);
  if (it != cache_.end()) return it->second;
  id<MTLComputePipelineState> pso = compile_variant(stage_bits, mask_bits);
  if (pso) cache_[key] = pso;
  return pso;
}

}  // namespace bt
