#pragma once

#include "core/raw_loader.h"
#include "core/types.h"
#include "metal/shader_fuser.h"
#include "silicon/ane_engine.h"
#include <memory>
#include <string>

#ifdef __OBJC__
#import <Metal/Metal.h>
#endif

namespace bt {

// Locate spatial_kernels.metallib across dev builds, Homebrew Cellar (../share/blazingtable),
// Blazingtable.app/Contents/Resources, and $BLAZINGTABLE_METALLIB.
std::string resolve_metallib_path(const std::string& explicit_hint = "");

#ifdef __OBJC__
class MetalEngine {
 public:
  MetalEngine();
  ~MetalEngine();

  bool init(const std::string& metallib_path, std::string& err);
  bool init_shared(id<MTLDevice> dev, id<MTLCommandQueue> shared_q,
                   const std::string& metallib_path, std::string& err);

  id<MTLDevice> device() const { return device_; }
  id<MTLCommandQueue> queue() const { return queue_; }

  bool load_raw(const std::string& path, std::string& err);
  // Zero-copy handoff of a RAW decoded concurrently on a CPU GCD thread
  void set_preloaded_raw(LoadedRaw&& raw);
  const RawImageInfo& raw_info() const { return raw_.info; }
  bool has_raw() const { return raw_.raw_buffer != nil; }

  // Async non-blocking GPU submission directly into a caller-owned Shared output ring buffer.
  // Calls on_done(PipeStats) from Metal completion thread when GPU finishes!
  bool submit_async(const PipeState& state,
                    uint32_t viewport_w,
                    uint32_t viewport_h,
                    bool pack_16bit,
                    id<MTLBuffer> custom_out_buf,
                    void (^on_done)(const PipeStats&),
                    std::string& err);

  bool process(const PipeState& state,
               uint32_t viewport_w,
               uint32_t viewport_h,
               bool pack_16bit,
               PipeStats& stats,
               std::string& err);

  bool render_to_drawable(const PipeState& state,
                          id<MTLTexture> drawable_tex,
                          PipeStats& stats,
                          std::string& err);

  const void* output_pixels() const;
  uint32_t output_width() const { return cur_w_; }
  uint32_t output_height() const { return cur_h_; }

  void invalidate_demosaic_cache() {
    demosaic_cache_valid_ = false;
    spatial_cache_valid_ = false;
  }

 private:
  bool execute(const PipeState& state,
               uint32_t viewport_w,
               uint32_t viewport_h,
               bool pack_16bit,
               id<MTLTexture> drawable_tex,
               id<MTLBuffer> custom_out_buf,
               void (^on_done)(const PipeStats&),
               PipeStats& stats,
               std::string& err);
  bool ensure_buffers(uint32_t full_w, uint32_t full_h, uint32_t work_w, uint32_t work_h);
  void encode_mask(id<MTLComputeCommandEncoder> enc,
                   const ModuleMask& mask,
                   id<MTLBuffer> dst_mask,
                   uint32_t w,
                   uint32_t h,
                   uint32_t& dispatch_count,
                   uint32_t& mask_passes);
  void fill_fused_uniforms(const PipeState& state,
                           uint32_t w,
                           uint32_t h,
                           bool has_drawable,
                           bool pack_16bit,
                           uint32_t& out_stage_bits,
                           uint32_t& out_mask_bits,
                           FusedPointwiseUniforms& u) const;

  id<MTLDevice> device_ = nil;
  id<MTLCommandQueue> queue_ = nil;
  id<MTLLibrary> spatial_lib_ = nil;
  std::unique_ptr<ShaderGraphFuser> fuser_;
  std::unique_ptr<AneEngine> ane_;

  // Precompiled SOTA Metal 4 spatial PSOs (v4 single-pass SRAM RCD + half4 + SRAM temporal blocking)
  id<MTLComputePipelineState> pso_rcd_singlepass_ = nil;
  id<MTLComputePipelineState> pso_rawprep_rcd_ = nil;
  id<MTLComputePipelineState> pso_rcd_s12_ = nil;
  id<MTLComputePipelineState> pso_rcd_s3_ = nil;
  id<MTLComputePipelineState> pso_rcd_s4pq_ = nil;
  id<MTLComputePipelineState> pso_rcd_s4pqd_ = nil;
  id<MTLComputePipelineState> pso_rcd_s4rb_ = nil;
  id<MTLComputePipelineState> pso_rcd_pack_h4_ = nil;
  id<MTLComputePipelineState> pso_downsample_h4_ = nil;
  id<MTLComputePipelineState> pso_mask_drawn_h_ = nil;
  id<MTLComputePipelineState> pso_te_q4_ext_ = nil;
  id<MTLComputePipelineState> pso_te_q4_h_ = nil;
  id<MTLComputePipelineState> pso_te_q4_v_ = nil;
  id<MTLComputePipelineState> pso_denoise_dual_ = nil;
  id<MTLComputePipelineState> pso_denoise_coarse_ = nil;
  id<MTLComputePipelineState> pso_diffuse_sram4_ = nil;
  id<MTLComputePipelineState> pso_atrous_dual_ = nil;
  id<MTLComputePipelineState> pso_pack16_h4_ = nil;
  id<MTLComputePipelineState> pso_pack8_h4_ = nil;
  id<MTLComputePipelineState> pso_blit_h4_ = nil;

  LoadedRaw raw_;

  // Persistent zero-alloc GPU buffers (full-res RCD scratch + half4 working pool)
  uint32_t alloc_full_w_ = 0, alloc_full_h_ = 0;
  uint32_t alloc_work_w_ = 0, alloc_work_h_ = 0;
  uint32_t cur_w_ = 0, cur_h_ = 0;

  // Persistent RCD scratch buffers (0 per-frame allocations!)
  id<MTLBuffer> rcd_cfa_ = nil;
  id<MTLBuffer> rcd_r_ = nil;
  id<MTLBuffer> rcd_g_ = nil;
  id<MTLBuffer> rcd_b_ = nil;
  id<MTLBuffer> rcd_vh_ = nil;      // half (2 B/px)
  id<MTLBuffer> rcd_t1_ = nil;      // float (lpf / p_diff)
  id<MTLBuffer> rcd_t2_ = nil;      // float (q_diff)
  id<MTLBuffer> rcd_pq_ = nil;      // half (half-width)

  // Full-res & work-res RGBA16F (half4 = 8 B/px — 2x bandwidth vs float4!)
  id<MTLBuffer> buf_demosaic_ = nil;
  id<MTLBuffer> buf_vp_base_ = nil;
  id<MTLBuffer> buf_spatial_cache_ = nil;
  id<MTLBuffer> buf_ping_ = nil;
  id<MTLBuffer> buf_pong_ = nil;

  // 1/4-res Tone Equalizer guided map (16x smaller!)
  uint32_t te_map_w_ = 0, te_map_h_ = 0;
  id<MTLBuffer> buf_te_q4_a_ = nil;
  id<MTLBuffer> buf_te_q4_b_ = nil;
  id<MTLTexture> tex_te_q4_ = nil;

  // R16F (half) GPU drawn masks
  id<MTLBuffer> buf_mask_exp_ = nil;
  id<MTLBuffer> buf_mask_cb_ = nil;
  id<MTLBuffer> buf_out_pack_ = nil;  // MTLStorageModeShared (zero-copy export!)

  // DAG node-level dirty tracking caches
  bool demosaic_cache_valid_ = false;
  bool spatial_cache_valid_ = false;
  uint64_t cached_spatial_hash_ = 0;
  uint64_t cached_te_hash_ = 0;
  uint64_t cached_mask_exp_hash_ = 0;
  uint64_t cached_mask_cb_hash_ = 0;
  uint32_t cached_vp_w_ = 0, cached_vp_h_ = 0;
  float cached_wb_[3] = {0, 0, 0};
  int32_t cached_crop_[4] = {0, 0, 0, 0};
  bool cached_hl_ = true;

  id<MTLTexture> ane_mask_tex_ = nil;
  bool ane_cache_valid_ = false;
};
#endif

}  // namespace bt
