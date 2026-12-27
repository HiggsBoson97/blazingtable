#ifndef ACCELERATE_NEW_LAPACK
#define ACCELERATE_NEW_LAPACK
#endif
#import <Accelerate/Accelerate.h>
#import <CoreML/CoreML.h>
#import <CoreVideo/CoreVideo.h>
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <dispatch/dispatch.h>

#include "core/raster_mask_loader.h"
#include "core/time_util.h"
#include "metal/metal_engine.h"
#include "silicon/ai_residency.h"
#include "silicon/clip_bpe_tokenizer.h"
#include "silicon/feature_cache.h"
#include "silicon/sam31_mask_engine.h"
#include "silicon/sam31_internal.h"
#include <arm_neon.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <mach/mach.h>
#include <mutex>
#include <numeric>
#include <unistd.h>
#include <unordered_map>
#include <utility>
#include <vector>
#include <zlib.h>

namespace bt {

using namespace sam31_detail;

namespace {

/// GPU-side JBF tap layout shared with `sam31_postprocess_fp32.metal`.
struct Sam31JbfTapF32 {
  int32_t dx;
  int32_t dy;
  float sw;
};
static_assert(sizeof(Sam31JbfTapF32) == 12, "Sam31JbfTapF32 layout must match sam31_postprocess_fp32.metal");

/// JBF/edge LUT + tap cache: the filter parameters are fixed per mode, so the
/// 4097-entry Gaussian LUTs and tap weights are built once and reused.
struct Sam31JbfParamCache {
  bool cw_valid = false;
  float cw_gamma = -1.0f;
  std::array<float, 4097> cw_lut{};
  bool col_valid = false;
  float col_sig_c = -1.0f;
  float d2_max = 0.0f;
  float inv_d2_step = 0.0f;
  std::array<float, 4097> col_lut{};
  bool taps_valid = false;
  int taps_rad = -1;
  int taps_step = -1;
  float taps_sig_s = -1.0f;
  std::vector<Sam31JbfTapF32> taps;
};

/// Precompiled Metal 4 FP32 postprocess pipelines + reusable Unified Memory
/// buffers for one MTLDevice. Shared storage == zero extra full-frame copies.
struct Sam31MetalPost {
  id<MTLDevice> dev = nil;
  id<MTLCommandQueue> queue = nil;
  id<MTLComputePipelineState> pso_decode_f16 = nil;
  id<MTLComputePipelineState> pso_decode_f32 = nil;
  id<MTLComputePipelineState> pso_edge_row = nil;
  id<MTLComputePipelineState> pso_edge_band = nil;
  id<MTLComputePipelineState> pso_active_up = nil;
  id<MTLComputePipelineState> pso_blur_h = nil;
  id<MTLComputePipelineState> pso_blur_v = nil;
  id<MTLComputePipelineState> pso_mul_blur_h = nil;
  id<MTLComputePipelineState> pso_solve = nil;
  id<MTLComputePipelineState> pso_apply = nil;
  id<MTLComputePipelineState> pso_jbf_cw = nil;
  id<MTLComputePipelineState> pso_jbf_band = nil;
  id<MTLComputePipelineState> pso_gate = nil;
  id<MTLComputePipelineState> pso_clamp_affine = nil;
  id<MTLComputePipelineState> pso_invert = nil;
  id<MTLComputePipelineState> pso_resample = nil;
  id<MTLComputePipelineState> pso_resize_rotate = nil;
  id<MTLComputePipelineState> pso_biref_union = nil;

  id<MTLBuffer> buf_decode_rows = nil;
  id<MTLBuffer> buf_union = nil;
  id<MTLBuffer> buf_work = nil;
  id<MTLBuffer> buf_a = nil;
  id<MTLBuffer> buf_b = nil;
  id<MTLBuffer> buf_tmp = nil;
  id<MTLBuffer> buf_support = nil;
  id<MTLBuffer> buf_edge = nil;
  id<MTLBuffer> buf_rmin = nil;
  id<MTLBuffer> buf_rmax = nil;
  id<MTLBuffer> buf_active = nil;
  id<MTLBuffer> buf_cw = nil;
  id<MTLBuffer> buf_taps = nil;
  id<MTLBuffer> buf_cw_lut = nil;
  id<MTLBuffer> buf_col_lut = nil;
  id<MTLBuffer> buf_taps2 = nil;
  id<MTLBuffer> buf_cw_lut2 = nil;
  id<MTLBuffer> buf_col_lut2 = nil;
  id<MTLBuffer> buf_mr = nil;
  id<MTLBuffer> buf_mg = nil;
  id<MTLBuffer> buf_mb = nil;
  id<MTLBuffer> buf_mp = nil;
  id<MTLBuffer> buf_crr = nil;
  id<MTLBuffer> buf_crg = nil;
  id<MTLBuffer> buf_crb = nil;
  id<MTLBuffer> buf_cgg = nil;
  id<MTLBuffer> buf_cgb = nil;
  id<MTLBuffer> buf_cbb = nil;
  id<MTLBuffer> buf_crp = nil;
  id<MTLBuffer> buf_cgp = nil;
  id<MTLBuffer> buf_cbp = nil;
  id<MTLBuffer> buf_ar = nil;
  id<MTLBuffer> buf_ag = nil;
  id<MTLBuffer> buf_ab = nil;
  id<MTLBuffer> buf_bval = nil;
  id<MTLBuffer> buf_gr = nil;
  id<MTLBuffer> buf_gg = nil;
  id<MTLBuffer> buf_gb = nil;
  id<MTLBuffer> buf_biref = nil;
  id<MTLBuffer> buf_sam_in = nil;
  id<MTLBuffer> buf_sam_up = nil;
  id<MTLBuffer> buf_out = nil;
  id<MTLBuffer> buf_upright = nil;
};

bool s31_ensure_buffer(id<MTLBuffer> __strong& slot, id<MTLDevice> dev, size_t bytes) {
  if (slot == nil || slot.length < bytes) {
    slot = [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
  }
  return slot != nil;
}

/// Runtime/system memory snapshot for the structured telemetry line.
double s31_resident_mb() {
  mach_task_basic_info_data_t info{};
  mach_msg_type_number_t cnt = MACH_TASK_BASIC_INFO_COUNT;
  if (task_info(mach_task_self(), MACH_TASK_BASIC_INFO, reinterpret_cast<task_info_t>(&info), &cnt) == KERN_SUCCESS) {
    return double(info.resident_size) / (1024.0 * 1024.0);
  }
  return 0.0;
}

double s31_phys_footprint_mb() {
  task_vm_info_data_t info{};
  mach_msg_type_number_t cnt = TASK_VM_INFO_COUNT;
  if (task_info(mach_task_self(), TASK_VM_INFO, reinterpret_cast<task_info_t>(&info), &cnt) == KERN_SUCCESS) {
    return double(info.phys_footprint) / (1024.0 * 1024.0);
  }
  return 0.0;
}

/// Structured per-stage telemetry line (stderr, path-free) consumed by the P20 gate.
void s31_log_timings(const char* phase, const char* mode, const Sam31Timings& tm,
                     double image_encoder_ms, double birefnet_ms, double disk_load_ms,
                     double prompt_ms, double total_ms, int32_t detection_count,
                     float max_score, double rss_mb, double phys_mb) {
  const double text_enc_ms = tm.text_disk_cache_ms + tm.text_live_ms;
  std::fprintf(stderr,
               "[sam31_timing] {\"phase\":\"%s\",\"mode\":\"%s\","
               "\"disk_reconstruct_ms\":%.3f,\"disk_mapped\":%s,"
               "\"text_disk_cache_hit\":%s,\"text_mem_cache_hit\":%s,"
               "\"text_disk_cache_ms\":%.3f,\"text_live_ms\":%.3f,\"text_enc_ms\":%.3f,"
               "\"detector_ms\":%.3f,\"decode_union_ms\":%.3f,\"work_mask_ms\":%.3f,"
               "\"work_mask_gpu\":%s,\"edge_band_ms\":%.3f,\"refine_ms\":%.3f,"
               "\"guide_build_ms\":%.3f,\"coarse_blur_ms\":%.3f,\"jbf_ms\":%.3f,"
               "\"guided_ms\":%.3f,\"feather_ms\":%.3f,\"resize_rotate_ms\":%.3f,"
               "\"gpu_upload_ms\":%.3f,\"postprocess_ms\":%.3f,\"refine_resize_ms\":%.3f,"
               "\"metal_prepare_ms\":%.3f,\"metal_postprocess\":%s,"
               "\"image_encoder_ms\":%.3f,\"birefnet_ms\":%.3f,\"disk_load_ms\":%.3f,"
               "\"prompt_ms\":%.3f,\"total_ms\":%.3f,\"detection_count\":%d,\"max_score\":%.4f,"
               "\"rss_mb\":%.1f,\"phys_footprint_mb\":%.1f}\n",
               phase, mode ? mode : "", tm.disk_reconstruct_ms,
               tm.fpn_disk_mapped ? "true" : "false",
               tm.text_disk_cache_hit ? "true" : "false", tm.text_mem_cache_hit ? "true" : "false",
               tm.text_disk_cache_ms, tm.text_live_ms, text_enc_ms,
               tm.detector_ms, tm.decode_union_ms, tm.work_mask_ms,
               tm.work_mask_gpu ? "true" : "false", tm.edge_band_ms, tm.refine_ms,
               tm.guide_build_ms, tm.coarse_blur_ms, tm.jbf_ms,
               tm.guided_ms, tm.feather_ms, tm.resize_rotate_ms,
               tm.gpu_upload_ms, tm.postprocess_ms, tm.postprocess_ms, tm.metal_prepare_ms,
               tm.metal_postprocess ? "true" : "false",
               image_encoder_ms, birefnet_ms, disk_load_ms,
               prompt_ms, total_ms, int(detection_count), double(max_score),
               rss_mb, phys_mb);
  std::fflush(stderr);
}

NSUInteger s31_tg(id<MTLComputePipelineState> pso) {
  const NSUInteger mx = pso.maxTotalThreadsPerThreadgroup;
  return mx < 256 ? mx : NSUInteger(256);
}

/// Loads every SAM 3.1 postprocess pipeline from `spatial_kernels.metallib`.
/// Fails loudly (no host CPU fallback) when the metallib or a kernel is missing.
bool s31_metal_prepare(Sam31MetalPost& post, id<MTLDevice> dev, std::string& err) {
  if (post.dev == dev && post.queue != nil) return true;
  post.dev = dev;
  post.queue = [dev newCommandQueue];
  post.pso_decode_f16 = nil; post.pso_decode_f32 = nil;
  post.pso_edge_row = nil; post.pso_edge_band = nil; post.pso_active_up = nil;
  post.pso_blur_h = nil; post.pso_blur_v = nil; post.pso_mul_blur_h = nil;
  post.pso_solve = nil; post.pso_apply = nil;
  post.pso_jbf_cw = nil; post.pso_jbf_band = nil;
  post.pso_gate = nil; post.pso_clamp_affine = nil; post.pso_invert = nil;
  post.pso_resample = nil; post.pso_resize_rotate = nil; post.pso_biref_union = nil;
  post.buf_decode_rows = nil; post.buf_union = nil; post.buf_work = nil;
  post.buf_a = nil; post.buf_b = nil; post.buf_tmp = nil; post.buf_support = nil;
  post.buf_edge = nil; post.buf_rmin = nil; post.buf_rmax = nil; post.buf_active = nil;
  post.buf_cw = nil; post.buf_taps = nil; post.buf_cw_lut = nil; post.buf_col_lut = nil;
  post.buf_taps2 = nil; post.buf_cw_lut2 = nil; post.buf_col_lut2 = nil;
  post.buf_mr = nil; post.buf_mg = nil; post.buf_mb = nil; post.buf_mp = nil;
  post.buf_crr = nil; post.buf_crg = nil; post.buf_crb = nil; post.buf_cgg = nil;
  post.buf_cgb = nil; post.buf_cbb = nil; post.buf_crp = nil; post.buf_cgp = nil;
  post.buf_cbp = nil; post.buf_ar = nil; post.buf_ag = nil; post.buf_ab = nil;
  post.buf_bval = nil; post.buf_gr = nil; post.buf_gg = nil; post.buf_gb = nil;
  post.buf_biref = nil; post.buf_sam_in = nil; post.buf_sam_up = nil;
  post.buf_out = nil; post.buf_upright = nil;
  if (!post.queue) {
    err = "SAM31_METAL_FAILED: cannot create Metal command queue for postprocess";
    return false;
  }
  const std::string mlib = bt::resolve_metallib_path();
  std::error_code ec;
  if (mlib.empty() || !std::filesystem::exists(std::filesystem::path(mlib), ec)) {
    err = "SAM31_METAL_MISSING: spatial_kernels.metallib not found ('" + mlib + "')";
    return false;
  }
  NSError* nserr = nil;
  NSURL* url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:mlib.c_str()]];
  id<MTLLibrary> lib = [dev newLibraryWithURL:url error:&nserr];
  if (!lib) {
    err = "SAM31_METAL_LOAD_FAILED: Failed to load spatial_kernels.metallib at '" + mlib + "': " +
          std::string(nserr ? nserr.localizedDescription.UTF8String : "unknown");
    return false;
  }
  struct PsoSlot {
    id<MTLComputePipelineState> __strong* slot;
    const char* name;
  };
  const PsoSlot kTable[] = {
      {&post.pso_decode_f16, "sam31_decode_union_f16"},
      {&post.pso_decode_f32, "sam31_decode_union_f32"},
      {&post.pso_edge_row, "sam31_edge_row_minmax_f32"},
      {&post.pso_edge_band, "sam31_edge_band_f32"},
      {&post.pso_active_up, "sam31_active_upsample_u8"},
      {&post.pso_blur_h, "sam31_box_blur_h_f32"},
      {&post.pso_blur_v, "sam31_box_blur_v_f32"},
      {&post.pso_mul_blur_h, "sam31_mul_blur_h_f32"},
      {&post.pso_solve, "sam31_guided_solve_f32"},
      {&post.pso_apply, "sam31_guided_apply_f32"},
      {&post.pso_jbf_cw, "sam31_jbf_cw_fill_f32"},
      {&post.pso_jbf_band, "sam31_jbf_band_f32"},
      {&post.pso_gate, "sam31_gate_blend_f32"},
      {&post.pso_clamp_affine, "sam31_clamp_affine_f32"},
      {&post.pso_invert, "sam31_invert_clamp_f32"},
      {&post.pso_resample, "sam31_resample_bilinear_f32"},
      {&post.pso_resize_rotate, "sam31_resize_rotate_f32"},
      {&post.pso_biref_union, "sam31_biref_union_f32"},
  };
  for (const auto& s : kTable) {
    NSString* name = [NSString stringWithUTF8String:s.name];
    id<MTLFunction> fn = [lib newFunctionWithName:name];
    if (!fn) {
      err = std::string("SAM31_METAL_KERNEL_MISSING: spatial_kernels.metallib lacks '") + s.name + "'";
      return false;
    }
    nserr = nil;
    id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&nserr];
    if (!pso) {
      err = std::string("SAM31_METAL_PIPELINE_FAILED: '") + s.name + "': " +
            std::string(nserr ? nserr.localizedDescription.UTF8String : "unknown");
      return false;
    }
    *s.slot = pso;
  }
  return true;
}

bool s31_commit_wait(id<MTLComputeCommandEncoder> enc, id<MTLCommandBuffer> cb,
                       std::string& err, const char* stage) {
  if (enc) [enc endEncoding];
  if (!cb) {
    err = std::string("SAM31_METAL_FAILED: no command buffer for ") + stage;
    return false;
  }
  [cb commit];
  [cb waitUntilCompleted];
  if (cb.status != MTLCommandBufferStatusCompleted) {
    NSError* cberr = cb.error;
    err = std::string("SAM31_METAL_FAILED: ") + stage + " failed (status " +
          std::to_string(int(cb.status)) + "): " +
          std::string(cberr ? cberr.localizedDescription.UTF8String : "unknown");
    return false;
  }
  return true;
}

}  // namespace

/// Per-frame feature/text caches, the BPE tokenizer and the lease-backed model
/// handles live here; model validation/acquisition delegates to
/// `sam31_models.mm`, tensor math to `sam31_tensor_utils.mm` and cache codecs to
/// `sam31_cache_codec.mm` so this TU stays orchestration-only.
struct Sam31MaskEngine::Impl {
  Sam31ModelPaths paths;
  std::mutex mu;

  ClipBpeTokenizer tokenizer;

  std::unordered_map<std::string, CachedText> text_cache;
  CachedFrame frame_cache;
  PostProcScratch scratch;
  FeatureCache feature_cache;
  Sam31Timings tm;
  Sam31TextSigCache text_sig;
  std::unordered_map<std::string, std::string> encoder_versions;
  Sam31JbfParamCache jbf_params;
  Sam31MetalPost metal_post;

  /// WHY: frame resets drop feature buffers; keep their capacity so a new frame
  /// never re-mmaps ~115 MB of scratch, while clear_frame_cache() frees for real.
  static void reset_frame_cache_keep_capacity(CachedFrame& fc) {
    fc.valid = false;
    fc.frame_key = 0;
    fc.upright_w = 0;
    fc.upright_h = 0;
    fc.fpn0 = nil;
    fc.fpn1 = nil;
    fc.fpn2 = nil;
    fc.vis_pos = nil;
    fc.has_birefnet = false;
    fc.birefnet_1024.clear();
    fc.has_fpn_norm = false;
    fc.fpn0_norm_hwc.clear();
    fc.fpn1_norm_hwc.clear();
    fc.fpn2_norm_hwc.clear();
    fc.prompt_cache.clear();
  }

  /// Memory-pressure eviction: genuinely releases the cached tensors' storage.
  static void release_frame_cache(CachedFrame& fc) {
    reset_frame_cache_keep_capacity(fc);
    std::vector<float>().swap(fc.birefnet_1024);
    std::vector<float>().swap(fc.fpn0_norm_hwc);
    std::vector<float>().swap(fc.fpn1_norm_hwc);
    std::vector<float>().swap(fc.fpn2_norm_hwc);
    std::unordered_map<std::string, CachedPromptResult>().swap(fc.prompt_cache);
  }

  std::string encoder_version_for(const std::string& mlmodelc_path, const char* tag) {
    std::string key(tag ? tag : "");
    key.push_back('\n');
    key += mlmodelc_path;
    auto it = encoder_versions.find(key);
    if (it != encoder_versions.end()) return it->second;
    std::string v = compute_feature_encoder_version(mlmodelc_path, tag);
    encoder_versions.emplace(std::move(key), v);
    return v;
  }

  /// Memory-pressure eviction: release Metal scratch buffers + CPU scratch capacity.
  void release_scratch_for_eviction() {
    Sam31MetalPost& p = metal_post;
    p.buf_decode_rows = nil; p.buf_union = nil; p.buf_work = nil;
    p.buf_a = nil; p.buf_b = nil; p.buf_tmp = nil; p.buf_support = nil;
    p.buf_edge = nil; p.buf_rmin = nil; p.buf_rmax = nil; p.buf_active = nil;
    p.buf_cw = nil; p.buf_taps = nil; p.buf_cw_lut = nil; p.buf_col_lut = nil;
    p.buf_taps2 = nil; p.buf_cw_lut2 = nil; p.buf_col_lut2 = nil;
    p.buf_mr = nil; p.buf_mg = nil; p.buf_mb = nil; p.buf_mp = nil;
    p.buf_crr = nil; p.buf_crg = nil; p.buf_crb = nil; p.buf_cgg = nil;
    p.buf_cgb = nil; p.buf_cbb = nil; p.buf_crp = nil; p.buf_cgp = nil;
    p.buf_cbp = nil; p.buf_ar = nil; p.buf_ag = nil; p.buf_ab = nil;
    p.buf_bval = nil; p.buf_gr = nil; p.buf_gg = nil; p.buf_gb = nil;
    p.buf_biref = nil; p.buf_sam_in = nil; p.buf_sam_up = nil;
    p.buf_out = nil; p.buf_upright = nil;
    PostProcScratch& sc = scratch;
    std::vector<float>().swap(sc.tmp);
    std::vector<float>().swap(sc.ar);
    std::vector<float>().swap(sc.ag);
    std::vector<float>().swap(sc.gr);
    std::vector<float>().swap(sc.gg);
    std::vector<float>().swap(sc.gb);
    std::vector<float>().swap(sc.sig_neg);
    std::vector<float>().swap(sc.sig_exp);
    std::vector<uint8_t>().swap(sc.vis);
    std::vector<size_t>().swap(sc.comp);
    std::vector<float>().swap(sc.grads);
  }

  bool ensure_metal(id<MTLDevice> mtl_device, std::string& err) {
    id<MTLDevice> dev = mtl_device != nil ? mtl_device : MTLCreateSystemDefaultDevice();
    if (!dev) {
      err = "SAM31_METAL_FAILED: no Apple Silicon Metal device available";
      return false;
    }
    const bool was_ready = (metal_post.dev == dev && metal_post.queue != nil);
    const double t0 = now_ms();
    const bool ok = s31_metal_prepare(metal_post, dev, err);
    if (!was_ready) tm.metal_prepare_ms += now_ms() - t0;
    return ok;
  }

  /// Metal logit decode + sigmoid + max-union of packed FP16 rows -> 288x288 FP32.
  bool gpu_union_rows_f16(const std::vector<const std::vector<__fp16>*>& rows,
                          std::vector<float>& out_union,
                          std::string& err) {
    constexpr size_t N = size_t(kSamMaskSize) * kSamMaskSize;
    out_union.resize(N);
    Sam31MetalPost& post = metal_post;
    const size_t row_bytes = N * sizeof(__fp16);
    const size_t total = row_bytes * std::max<size_t>(rows.size(), 1u);
    if (!s31_ensure_buffer(post.buf_decode_rows, post.dev, total) ||
        !s31_ensure_buffer(post.buf_union, post.dev, N * sizeof(float))) {
      err = "SAM31_METAL_FAILED: cannot allocate FP16 decode/union buffers";
      return false;
    }
    const double t0 = now_ms();
    __fp16* dst = static_cast<__fp16*>(post.buf_decode_rows.contents);
    for (size_t r = 0; r < rows.size(); ++r) {
      if (!rows[r] || rows[r]->size() != N) {
        err = "SAM31_DECODE_FAILED: cached FP16 logits row size mismatch";
        return false;
      }
      std::memcpy(dst + r * N, rows[r]->data(), row_bytes);
    }
    id<MTLCommandBuffer> cb = [post.queue commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    [enc setComputePipelineState:post.pso_decode_f16];
    [enc setBuffer:post.buf_decode_rows offset:0 atIndex:0];
    [enc setBuffer:post.buf_union offset:0 atIndex:1];
    uint32_t row_count = uint32_t(rows.size());
    uint32_t elem_count = uint32_t(N);
    uint32_t reset = 1u;
    [enc setBytes:&row_count length:sizeof(row_count) atIndex:2];
    [enc setBytes:&elem_count length:sizeof(elem_count) atIndex:3];
    [enc setBytes:&reset length:sizeof(reset) atIndex:4];
    [enc dispatchThreads:MTLSizeMake(N, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(s31_tg(post.pso_decode_f16), 1, 1)];
    if (!s31_commit_wait(enc, cb, err, "sam31_decode_union_f16")) return false;
    std::memcpy(out_union.data(), post.buf_union.contents, N * sizeof(float));
    tm.decode_union_ms += now_ms() - t0;
    return true;
  }

  /// Metal logit decode + sigmoid + max-union of packed FP32 rows -> 288x288 FP32.
  bool gpu_union_rows_f32(const std::vector<const std::vector<float>*>& rows,
                          std::vector<float>& out_union,
                          std::string& err) {
    constexpr size_t N = size_t(kSamMaskSize) * kSamMaskSize;
    out_union.resize(N);
    Sam31MetalPost& post = metal_post;
    const size_t total = N * sizeof(float) * std::max<size_t>(rows.size(), 1u);
    if (!s31_ensure_buffer(post.buf_decode_rows, post.dev, total) ||
        !s31_ensure_buffer(post.buf_union, post.dev, N * sizeof(float))) {
      err = "SAM31_METAL_FAILED: cannot allocate FP32 decode/union buffers";
      return false;
    }
    const double t0 = now_ms();
    float* dst = static_cast<float*>(post.buf_decode_rows.contents);
    for (size_t r = 0; r < rows.size(); ++r) {
      if (!rows[r] || rows[r]->size() != N) {
        err = "SAM31_DECODE_FAILED: cached FP32 logits row size mismatch";
        return false;
      }
      std::memcpy(dst + r * N, rows[r]->data(), N * sizeof(float));
    }
    id<MTLCommandBuffer> cb = [post.queue commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    [enc setComputePipelineState:post.pso_decode_f32];
    [enc setBuffer:post.buf_decode_rows offset:0 atIndex:0];
    [enc setBuffer:post.buf_union offset:0 atIndex:1];
    uint32_t row_count = uint32_t(rows.size());
    uint32_t elem_count = uint32_t(N);
    uint32_t reset = 1u;
    [enc setBytes:&row_count length:sizeof(row_count) atIndex:2];
    [enc setBytes:&elem_count length:sizeof(elem_count) atIndex:3];
    [enc setBytes:&reset length:sizeof(reset) atIndex:4];
    [enc dispatchThreads:MTLSizeMake(N, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(s31_tg(post.pso_decode_f32), 1, 1)];
    if (!s31_commit_wait(enc, cb, err, "sam31_decode_union_f32")) return false;
    std::memcpy(out_union.data(), post.buf_union.contents, N * sizeof(float));
    tm.decode_union_ms += now_ms() - t0;
    return true;
  }

  /// subject/background work matte: resample SAM person (288->1024) + BiRefNet union on Metal.
  bool gpu_subject_work_mask(const std::vector<float>& sam_person, bool invert_bg, std::string& err) {
    constexpr size_t N288 = size_t(kSamMaskSize) * kSamMaskSize;
    constexpr size_t N1024 = size_t(kBiRefSize) * kBiRefSize;
    if (sam_person.size() != N288 || frame_cache.birefnet_1024.size() != N1024) {
      err = "SAM31_WORKMASK_FAILED: unexpected SAM person / BiRefNet mask sizes";
      return false;
    }
    Sam31MetalPost& post = metal_post;
    if (!s31_ensure_buffer(post.buf_work, post.dev, N1024 * sizeof(float)) ||
        !s31_ensure_buffer(post.buf_biref, post.dev, N1024 * sizeof(float)) ||
        !s31_ensure_buffer(post.buf_sam_in, post.dev, N288 * sizeof(float)) ||
        !s31_ensure_buffer(post.buf_sam_up, post.dev, N1024 * sizeof(float))) {
      err = "SAM31_METAL_FAILED: cannot allocate subject work-mask buffers";
      return false;
    }
    const double t0 = now_ms();
    std::memcpy(post.buf_biref.contents, frame_cache.birefnet_1024.data(), N1024 * sizeof(float));
    std::memcpy(post.buf_sam_in.contents, sam_person.data(), N288 * sizeof(float));
    id<MTLCommandBuffer> cb = [post.queue commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    [enc setComputePipelineState:post.pso_resample];
    [enc setBuffer:post.buf_sam_in offset:0 atIndex:0];
    [enc setBuffer:post.buf_sam_up offset:0 atIndex:1];
    uint32_t sw = kSamMaskSize, sh = kSamMaskSize, dw = kBiRefSize, dh = kBiRefSize;
    [enc setBytes:&sw length:sizeof(sw) atIndex:2];
    [enc setBytes:&sh length:sizeof(sh) atIndex:3];
    [enc setBytes:&dw length:sizeof(dw) atIndex:4];
    [enc setBytes:&dh length:sizeof(dh) atIndex:5];
    [enc dispatchThreads:MTLSizeMake(N1024, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(s31_tg(post.pso_resample), 1, 1)];
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
    [enc setComputePipelineState:post.pso_biref_union];
    [enc setBuffer:post.buf_biref offset:0 atIndex:0];
    [enc setBuffer:post.buf_sam_up offset:0 atIndex:1];
    [enc setBuffer:post.buf_work offset:0 atIndex:2];
    uint32_t n = uint32_t(N1024);
    uint32_t invert = invert_bg ? 1u : 0u;
    [enc setBytes:&n length:sizeof(n) atIndex:3];
    [enc setBytes:&invert length:sizeof(invert) atIndex:4];
    [enc dispatchThreads:MTLSizeMake(N1024, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(s31_tg(post.pso_biref_union), 1, 1)];
    if (!s31_commit_wait(enc, cb, err, "sam31_biref_union_f32")) return false;
    tm.work_mask_ms += now_ms() - t0;
    tm.work_mask_gpu = true;
    return true;
  }


  void ensure_jbf_params(int rad, int step, float sig_c, float sig_s, float conf_gamma) {
    Sam31JbfParamCache& c = jbf_params;
    constexpr int kCwBins = 4096;
    if (!c.cw_valid || c.cw_gamma != conf_gamma) {
      for (int k = 0; k <= kCwBins; ++k) {
        const float m = float(k) / float(kCwBins);
        c.cw_lut[k] = 0.08f + 0.92f * std::pow(std::fabs(2.0f * m - 1.0f), conf_gamma);
      }
      c.cw_gamma = conf_gamma;
      c.cw_valid = true;
    }
    const float ic2 = -0.5f / std::max(sig_c * sig_c, 1e-6f);
    const float is2 = -0.5f / std::max(sig_s * sig_s, 1e-6f);
    if (!c.col_valid || c.col_sig_c != sig_c) {
      const float d2_max = std::min(3.0f, 20.0f / std::max(-ic2, 1e-6f));
      constexpr int kColBins = 4096;
      const float d2_step = d2_max / float(kColBins);
      for (int k = 0; k < kColBins; ++k) {
        c.col_lut[k] = std::exp((float(k) * d2_step) * ic2);
      }
      c.col_lut[kColBins] = 0.0f;
      c.d2_max = d2_max;
      c.inv_d2_step = float(kColBins) / d2_max;
      c.col_sig_c = sig_c;
      c.col_valid = true;
    }
    if (!c.taps_valid || c.taps_rad != rad || c.taps_step != step || c.taps_sig_s != sig_s) {
      c.taps.clear();
      const int span = (2 * rad) / std::max(step, 1) + 1;
      c.taps.reserve(size_t(span) * span);
      for (int dy = -rad; dy <= rad; dy += step) {
        const float dy2 = float(dy * dy);
        for (int dx = -rad; dx <= rad; dx += step) {
          Sam31JbfTapF32 tp;
          tp.dx = dx;
          tp.dy = dy;
          tp.sw = std::exp((float(dx * dx) + dy2) * is2);
          c.taps.push_back(tp);
        }
      }
      c.taps_rad = rad;
      c.taps_step = step;
      c.taps_sig_s = sig_s;
      c.taps_valid = true;
    }
  }

  /// HW: entire SAM 3.1 mask postprocess on Metal 4 FP32 kernels:
  /// edge band, resample, coarse blur, JBF band, guided filter, feather,
  /// invert/clamp, fused bilinear resize + EXIF orientation rotate.
  bool postprocess_metal(const AiMaskSpec& spec,
                         const uint8_t* upright_pixels,
                         uint32_t upright_w,
                         uint32_t upright_h,
                         uint32_t channels,
                         bool is_bgra,
                         uint32_t work_w,
                         uint32_t work_h,
                         const std::vector<float>& work_mask_cpu,
                         bool work_mask_on_gpu,
                         uint32_t exif_orientation,
                         uint32_t sw,
                         uint32_t sh,
                         uint32_t target_uw,
                         uint32_t target_uh,
                         id<MTLBuffer> __strong* out_mask_buf,
                         Sam31MaskResult& out,
                         bool keep_upright_mask,
                         std::string& err) {
    const double t_post0 = now_ms();
    Sam31MetalPost& post = metal_post;
    tm.metal_postprocess = true;
    const size_t work_n = size_t(work_w) * work_h;

    uint32_t refine_w = work_w, refine_h = work_h;
    if (spec.refine_radius >= 1.0f && work_w < 1024u && std::max(upright_w, upright_h) >= 512u) {
      const float target_long = std::min(1024.0f, float(std::max(upright_w, upright_h)));
      const float sc = target_long / float(std::max(upright_w, upright_h));
      refine_w = std::max(64u, uint32_t(std::lround(float(upright_w) * sc)));
      refine_h = std::max(64u, uint32_t(std::lround(float(upright_h) * sc)));
    }
    const size_t refine_n = size_t(refine_w) * refine_h;

    if (!s31_ensure_buffer(post.buf_work, post.dev, work_n * sizeof(float))) {
      err = "SAM31_METAL_FAILED: cannot allocate work mask buffer";
      return false;
    }
    const double t_up0 = now_ms();
    if (!work_mask_on_gpu) {
      if (work_mask_cpu.size() != work_n) {
        err = "SAM31_POSTPROCESS_FAILED: work mask size mismatch";
        return false;
      }
      std::memcpy(post.buf_work.contents, work_mask_cpu.data(), work_n * sizeof(float));
    }
    tm.gpu_upload_ms += now_ms() - t_up0;

    // HW: 288x288 separable min/max edge band + active map on Metal.
    if (spec.refine_radius >= 1.0f && work_w == kSamMaskSize) {
      constexpr size_t N288 = size_t(kSamMaskSize) * kSamMaskSize;
      if (!s31_ensure_buffer(post.buf_edge, post.dev, N288 * sizeof(uint8_t)) ||
          !s31_ensure_buffer(post.buf_rmin, post.dev, N288 * sizeof(float)) ||
          !s31_ensure_buffer(post.buf_rmax, post.dev, N288 * sizeof(float)) ||
          !s31_ensure_buffer(post.buf_active, post.dev, refine_n * sizeof(uint8_t))) {
        err = "SAM31_METAL_FAILED: cannot allocate edge-band buffers";
        return false;
      }
      const double t_edge0 = now_ms();
      id<MTLCommandBuffer> cb = [post.queue commandBuffer];
      id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
      uint32_t w288 = kSamMaskSize, h288 = kSamMaskSize, rad6 = 6u;
      [enc setComputePipelineState:post.pso_edge_row];
      [enc setBuffer:post.buf_work offset:0 atIndex:0];
      [enc setBuffer:post.buf_rmin offset:0 atIndex:1];
      [enc setBuffer:post.buf_rmax offset:0 atIndex:2];
      [enc setBytes:&w288 length:sizeof(w288) atIndex:3];
      [enc setBytes:&h288 length:sizeof(h288) atIndex:4];
      [enc setBytes:&rad6 length:sizeof(rad6) atIndex:5];
      [enc dispatchThreads:MTLSizeMake(N288, 1, 1)
          threadsPerThreadgroup:MTLSizeMake(s31_tg(post.pso_edge_row), 1, 1)];
      [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
      float edge_thresh = 0.02f;
      [enc setComputePipelineState:post.pso_edge_band];
      [enc setBuffer:post.buf_rmin offset:0 atIndex:0];
      [enc setBuffer:post.buf_rmax offset:0 atIndex:1];
      [enc setBuffer:post.buf_edge offset:0 atIndex:2];
      [enc setBytes:&w288 length:sizeof(w288) atIndex:3];
      [enc setBytes:&h288 length:sizeof(h288) atIndex:4];
      [enc setBytes:&rad6 length:sizeof(rad6) atIndex:5];
      [enc setBytes:&edge_thresh length:sizeof(edge_thresh) atIndex:6];
      [enc dispatchThreads:MTLSizeMake(N288, 1, 1)
          threadsPerThreadgroup:MTLSizeMake(s31_tg(post.pso_edge_band), 1, 1)];
      [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
      uint32_t up_size = kSamMaskSize, up_dw = refine_w, up_dh = refine_h;
      [enc setComputePipelineState:post.pso_active_up];
      [enc setBuffer:post.buf_edge offset:0 atIndex:0];
      [enc setBuffer:post.buf_active offset:0 atIndex:1];
      [enc setBytes:&up_size length:sizeof(up_size) atIndex:2];
      [enc setBytes:&up_dw length:sizeof(up_dw) atIndex:3];
      [enc setBytes:&up_dh length:sizeof(up_dh) atIndex:4];
      [enc dispatchThreads:MTLSizeMake(refine_n, 1, 1)
          threadsPerThreadgroup:MTLSizeMake(s31_tg(post.pso_active_up), 1, 1)];
      if (!s31_commit_wait(enc, cb, err, "sam31_edge_band")) return false;
      tm.edge_band_ms += now_ms() - t_edge0;
    }

    if (!s31_ensure_buffer(post.buf_a, post.dev, refine_n * sizeof(float)) ||
        !s31_ensure_buffer(post.buf_b, post.dev, refine_n * sizeof(float))) {
      err = "SAM31_METAL_FAILED: cannot allocate refine buffers";
      return false;
    }
    id<MTLBuffer> cur = post.buf_work;
    const bool refine_matches_work = (refine_w == work_w && refine_h == work_h);

    auto dispatch_blur2 = [&](id<MTLComputeCommandEncoder> enc, id<MTLBuffer> src, id<MTLBuffer> dst, uint32_t r) {
      uint32_t w = refine_w, h = refine_h, rr = r;
      [enc setComputePipelineState:post.pso_blur_h];
      [enc setBuffer:src offset:0 atIndex:0];
      [enc setBuffer:post.buf_tmp offset:0 atIndex:1];
      [enc setBytes:&w length:sizeof(w) atIndex:2];
      [enc setBytes:&h length:sizeof(h) atIndex:3];
      [enc setBytes:&rr length:sizeof(rr) atIndex:4];
      [enc dispatchThreads:MTLSizeMake(refine_n, 1, 1)
          threadsPerThreadgroup:MTLSizeMake(s31_tg(post.pso_blur_h), 1, 1)];
      [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
      [enc setComputePipelineState:post.pso_blur_v];
      [enc setBuffer:post.buf_tmp offset:0 atIndex:0];
      [enc setBuffer:dst offset:0 atIndex:1];
      [enc setBytes:&w length:sizeof(w) atIndex:2];
      [enc setBytes:&h length:sizeof(h) atIndex:3];
      [enc setBytes:&rr length:sizeof(rr) atIndex:4];
      [enc dispatchThreads:MTLSizeMake(refine_n, 1, 1)
          threadsPerThreadgroup:MTLSizeMake(s31_tg(post.pso_blur_v), 1, 1)];
      [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
    };

    const double t_refine0 = now_ms();
    if (spec.refine_radius >= 1.0f) {
      // WHY: RGB guide at refine dims is shared by the JBF band path and the guided filter.
      const bool skip_guide = (spec.mode == "hair" && refine_w == kBiRefSize && refine_h == kBiRefSize);
      if (!skip_guide) {
        const double tg0 = now_ms();
        build_rgb_guide_f32(upright_pixels, upright_w, upright_h, channels, is_bgra, refine_w, refine_h,
                            scratch.gr, scratch.gg, scratch.gb);
        tm.guide_build_ms += now_ms() - tg0;
      }
      if (!s31_ensure_buffer(post.buf_gr, post.dev, refine_n * sizeof(float)) ||
          !s31_ensure_buffer(post.buf_gg, post.dev, refine_n * sizeof(float)) ||
          !s31_ensure_buffer(post.buf_gb, post.dev, refine_n * sizeof(float))) {
        err = "SAM31_METAL_FAILED: cannot allocate RGB guide buffers";
        return false;
      }
      if (scratch.gr.size() != refine_n || scratch.gg.size() != refine_n || scratch.gb.size() != refine_n) {
        err = "SAM31_GUIDED_FAILED: RGB guide size mismatch";
        return false;
      }
      const double t_gup0 = now_ms();
      std::memcpy(post.buf_gr.contents, scratch.gr.data(), refine_n * sizeof(float));
      std::memcpy(post.buf_gg.contents, scratch.gg.data(), refine_n * sizeof(float));
      std::memcpy(post.buf_gb.contents, scratch.gb.data(), refine_n * sizeof(float));
      tm.gpu_upload_ms += now_ms() - t_gup0;
    }
    if (spec.refine_radius >= 1.0f && work_w == kSamMaskSize) {
      if (!s31_ensure_buffer(post.buf_support, post.dev, refine_n * sizeof(float)) ||
          !s31_ensure_buffer(post.buf_tmp, post.dev, refine_n * sizeof(float)) ||
          !s31_ensure_buffer(post.buf_cw, post.dev, refine_n * sizeof(float)) ||
          !s31_ensure_buffer(post.buf_cw_lut, post.dev, 4097 * sizeof(float)) ||
          !s31_ensure_buffer(post.buf_col_lut, post.dev, 4097 * sizeof(float))) {
        err = "SAM31_METAL_FAILED: cannot allocate refine scratch buffers";
        return false;
      }
      // HW: resample work (288) -> refine dims on Metal, then coarse support blur.
      {
        const double t_cb0 = now_ms();
        id<MTLCommandBuffer> cb = [post.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (!refine_matches_work) {
          uint32_t sw_src = work_w, sh_src = work_h, dw = refine_w, dh = refine_h;
          [enc setComputePipelineState:post.pso_resample];
          [enc setBuffer:post.buf_work offset:0 atIndex:0];
          [enc setBuffer:post.buf_a offset:0 atIndex:1];
          [enc setBytes:&sw_src length:sizeof(sw_src) atIndex:2];
          [enc setBytes:&sh_src length:sizeof(sh_src) atIndex:3];
          [enc setBytes:&dw length:sizeof(dw) atIndex:4];
          [enc setBytes:&dh length:sizeof(dh) atIndex:5];
          [enc dispatchThreads:MTLSizeMake(refine_n, 1, 1)
              threadsPerThreadgroup:MTLSizeMake(s31_tg(post.pso_resample), 1, 1)];
          [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
          cur = post.buf_a;
        }
        dispatch_blur2(enc, cur, post.buf_support, 2u);
        if (!s31_commit_wait(enc, cb, err, "sam31_refine_coarse")) return false;
        tm.coarse_blur_ms += now_ms() - t_cb0;
      }
      // HW: joint bilateral band passes + gate (both passes + gate in one command buffer).
      {
        const double t_jbf0 = now_ms();
        const int rads[2] = {18, 5};
        const int steps[2] = {3, 1};
        const float sig_cs[2] = {0.036f, 0.036f};
        const float sig_ss[2] = {12.0f, 3.5f};
        const float gammas[2] = {2.5f, 2.0f};
        id<MTLBuffer> alt = (cur == post.buf_a) ? post.buf_b : post.buf_a;
        id<MTLBuffer> in_bufs[2] = {cur, alt};
        id<MTLBuffer> dst_bufs[2] = {alt, cur};
        id<MTLBuffer> taps_bufs[2] = {post.buf_taps, post.buf_taps2};
        id<MTLBuffer> cwlut_bufs[2] = {post.buf_cw_lut, post.buf_cw_lut2};
        id<MTLBuffer> collut_bufs[2] = {post.buf_col_lut, post.buf_col_lut2};
        float pass_d2_max[2]{}, pass_inv_d2_step[2]{};
        uint32_t pass_n_taps[2]{};
        for (int pass = 0; pass < 2; ++pass) {
          ensure_jbf_params(rads[pass], steps[pass], sig_cs[pass], sig_ss[pass], gammas[pass]);
          Sam31JbfParamCache& jc = jbf_params;
          if (!s31_ensure_buffer(taps_bufs[pass], post.dev, jc.taps.size() * sizeof(Sam31JbfTapF32)) ||
              !s31_ensure_buffer(cwlut_bufs[pass], post.dev, 4097 * sizeof(float)) ||
              !s31_ensure_buffer(collut_bufs[pass], post.dev, 4097 * sizeof(float))) {
            err = "SAM31_METAL_FAILED: cannot allocate JBF parameter buffers";
            return false;
          }
          const double t_upload0 = now_ms();
          std::memcpy(cwlut_bufs[pass].contents, jc.cw_lut.data(), 4097 * sizeof(float));
          std::memcpy(collut_bufs[pass].contents, jc.col_lut.data(), 4097 * sizeof(float));
          std::memcpy(taps_bufs[pass].contents, jc.taps.data(), jc.taps.size() * sizeof(Sam31JbfTapF32));
          tm.gpu_upload_ms += now_ms() - t_upload0;
          pass_d2_max[pass] = jc.d2_max;
          pass_inv_d2_step[pass] = jc.inv_d2_step;
          pass_n_taps[pass] = uint32_t(jc.taps.size());
        }
        id<MTLCommandBuffer> cb = [post.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        for (int pass = 0; pass < 2; ++pass) {
          uint32_t n = uint32_t(refine_n), bins = 4096u, col_bins = 4096u;
          [enc setComputePipelineState:post.pso_jbf_cw];
          [enc setBuffer:in_bufs[pass] offset:0 atIndex:0];
          [enc setBuffer:post.buf_cw offset:0 atIndex:1];
          [enc setBuffer:cwlut_bufs[pass] offset:0 atIndex:2];
          [enc setBytes:&n length:sizeof(n) atIndex:3];
          [enc setBytes:&bins length:sizeof(bins) atIndex:4];
          [enc dispatchThreads:MTLSizeMake(refine_n, 1, 1)
              threadsPerThreadgroup:MTLSizeMake(s31_tg(post.pso_jbf_cw), 1, 1)];
          [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
          uint32_t w = refine_w, h = refine_h, n_taps = pass_n_taps[pass];
          float d2_max = pass_d2_max[pass], inv_d2_step = pass_inv_d2_step[pass];
          [enc setComputePipelineState:post.pso_jbf_band];
          [enc setBuffer:post.buf_gr offset:0 atIndex:0];
          [enc setBuffer:post.buf_gg offset:0 atIndex:1];
          [enc setBuffer:post.buf_gb offset:0 atIndex:2];
          [enc setBuffer:in_bufs[pass] offset:0 atIndex:3];
          [enc setBuffer:post.buf_cw offset:0 atIndex:4];
          [enc setBuffer:post.buf_active offset:0 atIndex:5];
          [enc setBuffer:taps_bufs[pass] offset:0 atIndex:6];
          [enc setBuffer:collut_bufs[pass] offset:0 atIndex:7];
          [enc setBuffer:dst_bufs[pass] offset:0 atIndex:8];
          [enc setBytes:&w length:sizeof(w) atIndex:9];
          [enc setBytes:&h length:sizeof(h) atIndex:10];
          [enc setBytes:&n_taps length:sizeof(n_taps) atIndex:11];
          [enc setBytes:&col_bins length:sizeof(col_bins) atIndex:12];
          [enc setBytes:&d2_max length:sizeof(d2_max) atIndex:13];
          [enc setBytes:&inv_d2_step length:sizeof(inv_d2_step) atIndex:14];
          [enc dispatchThreads:MTLSizeMake(refine_n, 1, 1)
              threadsPerThreadgroup:MTLSizeMake(s31_tg(post.pso_jbf_band), 1, 1)];
          [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        }
        uint32_t gate_n = uint32_t(refine_n);
        [enc setComputePipelineState:post.pso_gate];
        [enc setBuffer:cur offset:0 atIndex:0];
        [enc setBuffer:post.buf_support offset:0 atIndex:1];
        [enc setBuffer:cur offset:0 atIndex:2];
        [enc setBytes:&gate_n length:sizeof(gate_n) atIndex:3];
        [enc dispatchThreads:MTLSizeMake(refine_n, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(s31_tg(post.pso_gate), 1, 1)];
        if (!s31_commit_wait(enc, cb, err, "sam31_jbf_gate")) return false;
        tm.jbf_ms += now_ms() - t_jbf0;
      }
    } else if (spec.refine_radius >= 1.0f) {
      // HW: RGB color guided filter at refine dims (1024x1024 for BiRefNet modes).
      if (!s31_ensure_buffer(post.buf_tmp, post.dev, refine_n * sizeof(float)) ||
          !s31_ensure_buffer(post.buf_mr, post.dev, refine_n * sizeof(float)) ||
          !s31_ensure_buffer(post.buf_mg, post.dev, refine_n * sizeof(float)) ||
          !s31_ensure_buffer(post.buf_mb, post.dev, refine_n * sizeof(float)) ||
          !s31_ensure_buffer(post.buf_mp, post.dev, refine_n * sizeof(float)) ||
          !s31_ensure_buffer(post.buf_crr, post.dev, refine_n * sizeof(float)) ||
          !s31_ensure_buffer(post.buf_crg, post.dev, refine_n * sizeof(float)) ||
          !s31_ensure_buffer(post.buf_crb, post.dev, refine_n * sizeof(float)) ||
          !s31_ensure_buffer(post.buf_cgg, post.dev, refine_n * sizeof(float)) ||
          !s31_ensure_buffer(post.buf_cgb, post.dev, refine_n * sizeof(float)) ||
          !s31_ensure_buffer(post.buf_cbb, post.dev, refine_n * sizeof(float)) ||
          !s31_ensure_buffer(post.buf_crp, post.dev, refine_n * sizeof(float)) ||
          !s31_ensure_buffer(post.buf_cgp, post.dev, refine_n * sizeof(float)) ||
          !s31_ensure_buffer(post.buf_cbp, post.dev, refine_n * sizeof(float)) ||
          !s31_ensure_buffer(post.buf_ar, post.dev, refine_n * sizeof(float)) ||
          !s31_ensure_buffer(post.buf_ag, post.dev, refine_n * sizeof(float)) ||
          !s31_ensure_buffer(post.buf_ab, post.dev, refine_n * sizeof(float)) ||
          !s31_ensure_buffer(post.buf_bval, post.dev, refine_n * sizeof(float))) {
        err = "SAM31_METAL_FAILED: cannot allocate guided-filter buffers";
        return false;
      }
      const int rad = (spec.mode == "hair") ? 3 : std::clamp(int(std::lround(spec.refine_radius * 0.75f)), 2, 10);
      const float eps = (spec.mode == "hair") ? 1.5e-4f : 2.0e-4f;
      if (!s31_ensure_buffer(post.buf_work, post.dev, work_n * sizeof(float))) {
        err = "SAM31_METAL_FAILED: cannot allocate mask work buffer";
        return false;
      }
      // WHY: refine dims == work dims for every 1024-working-resolution mode.
      if (!refine_matches_work) {
        err = "SAM31_GUIDED_FAILED: guided filter requires refine dims == work dims";
        return false;
      }
      const double t_guided0 = now_ms();
      id<MTLCommandBuffer> cb = [post.queue commandBuffer];
      id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
      dispatch_blur2(enc, post.buf_gr, post.buf_mr, uint32_t(rad));
      dispatch_blur2(enc, post.buf_gg, post.buf_mg, uint32_t(rad));
      dispatch_blur2(enc, post.buf_gb, post.buf_mb, uint32_t(rad));
      dispatch_blur2(enc, cur, post.buf_mp, uint32_t(rad));
      struct MulPair { id<MTLBuffer> a; id<MTLBuffer> b; id<MTLBuffer> dst; };
      const MulPair mul_pairs[] = {
          {post.buf_gr, post.buf_gr, post.buf_crr}, {post.buf_gr, post.buf_gg, post.buf_crg},
          {post.buf_gr, post.buf_gb, post.buf_crb}, {post.buf_gg, post.buf_gg, post.buf_cgg},
          {post.buf_gg, post.buf_gb, post.buf_cgb}, {post.buf_gb, post.buf_gb, post.buf_cbb},
          {post.buf_gr, cur, post.buf_crp}, {post.buf_gg, cur, post.buf_cgp},
          {post.buf_gb, cur, post.buf_cbp},
      };
      uint32_t n = uint32_t(refine_n);
      const uint32_t rad_u = uint32_t(rad);
      for (const auto& mp : mul_pairs) {
        // HW: fused elementwise product + horizontal mean -> tmp, then vertical mean -> dst.
        [enc setComputePipelineState:post.pso_mul_blur_h];
        [enc setBuffer:mp.a offset:0 atIndex:0];
        [enc setBuffer:mp.b offset:0 atIndex:1];
        [enc setBuffer:post.buf_tmp offset:0 atIndex:2];
        [enc setBytes:&refine_w length:sizeof(refine_w) atIndex:3];
        [enc setBytes:&refine_h length:sizeof(refine_h) atIndex:4];
        [enc setBytes:&rad_u length:sizeof(rad_u) atIndex:5];
        [enc dispatchThreads:MTLSizeMake(refine_n, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(s31_tg(post.pso_mul_blur_h), 1, 1)];
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        [enc setComputePipelineState:post.pso_blur_v];
        [enc setBuffer:post.buf_tmp offset:0 atIndex:0];
        [enc setBuffer:mp.dst offset:0 atIndex:1];
        [enc setBytes:&refine_w length:sizeof(refine_w) atIndex:2];
        [enc setBytes:&refine_h length:sizeof(refine_h) atIndex:3];
        [enc setBytes:&rad_u length:sizeof(rad_u) atIndex:4];
        [enc dispatchThreads:MTLSizeMake(refine_n, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(s31_tg(post.pso_blur_v), 1, 1)];
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
      }
      float eps_f = eps;
      [enc setComputePipelineState:post.pso_solve];
      [enc setBuffer:post.buf_mr offset:0 atIndex:0];
      [enc setBuffer:post.buf_mg offset:0 atIndex:1];
      [enc setBuffer:post.buf_mb offset:0 atIndex:2];
      [enc setBuffer:post.buf_mp offset:0 atIndex:3];
      [enc setBuffer:post.buf_crr offset:0 atIndex:4];
      [enc setBuffer:post.buf_crg offset:0 atIndex:5];
      [enc setBuffer:post.buf_crb offset:0 atIndex:6];
      [enc setBuffer:post.buf_cgg offset:0 atIndex:7];
      [enc setBuffer:post.buf_cgb offset:0 atIndex:8];
      [enc setBuffer:post.buf_cbb offset:0 atIndex:9];
      [enc setBuffer:post.buf_crp offset:0 atIndex:10];
      [enc setBuffer:post.buf_cgp offset:0 atIndex:11];
      [enc setBuffer:post.buf_cbp offset:0 atIndex:12];
      [enc setBuffer:post.buf_ar offset:0 atIndex:13];
      [enc setBuffer:post.buf_ag offset:0 atIndex:14];
      [enc setBuffer:post.buf_ab offset:0 atIndex:15];
      [enc setBuffer:post.buf_bval offset:0 atIndex:16];
      [enc setBytes:&eps_f length:sizeof(eps_f) atIndex:17];
      [enc setBytes:&n length:sizeof(n) atIndex:18];
      [enc dispatchThreads:MTLSizeMake(refine_n, 1, 1)
          threadsPerThreadgroup:MTLSizeMake(s31_tg(post.pso_solve), 1, 1)];
      [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
      dispatch_blur2(enc, post.buf_ar, post.buf_mr, uint32_t(rad));
      dispatch_blur2(enc, post.buf_ag, post.buf_mg, uint32_t(rad));
      dispatch_blur2(enc, post.buf_ab, post.buf_mb, uint32_t(rad));
      dispatch_blur2(enc, post.buf_bval, post.buf_mp, uint32_t(rad));
      [enc setComputePipelineState:post.pso_apply];
      [enc setBuffer:post.buf_mr offset:0 atIndex:0];
      [enc setBuffer:post.buf_mg offset:0 atIndex:1];
      [enc setBuffer:post.buf_mb offset:0 atIndex:2];
      [enc setBuffer:post.buf_mp offset:0 atIndex:3];
      [enc setBuffer:post.buf_gr offset:0 atIndex:4];
      [enc setBuffer:post.buf_gg offset:0 atIndex:5];
      [enc setBuffer:post.buf_gb offset:0 atIndex:6];
      [enc setBuffer:post.buf_a offset:0 atIndex:7];
      [enc setBytes:&n length:sizeof(n) atIndex:8];
      [enc dispatchThreads:MTLSizeMake(refine_n, 1, 1)
          threadsPerThreadgroup:MTLSizeMake(s31_tg(post.pso_apply), 1, 1)];
      [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
      if (spec.mode == "hair") {
        float offset = 0.12f, scale = 0.85f;
        [enc setComputePipelineState:post.pso_clamp_affine];
        [enc setBuffer:post.buf_a offset:0 atIndex:0];
        [enc setBytes:&offset length:sizeof(offset) atIndex:1];
        [enc setBytes:&scale length:sizeof(scale) atIndex:2];
        [enc setBytes:&n length:sizeof(n) atIndex:3];
        [enc dispatchThreads:MTLSizeMake(refine_n, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(s31_tg(post.pso_clamp_affine), 1, 1)];
      }
      if (!s31_commit_wait(enc, cb, err, "sam31_guided_filter")) return false;
      tm.guided_ms += now_ms() - t_guided0;
      cur = post.buf_a;
    } else if (!refine_matches_work) {
      const double t_r0 = now_ms();
      id<MTLCommandBuffer> cb = [post.queue commandBuffer];
      id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
      uint32_t sw_src = work_w, sh_src = work_h, dw = refine_w, dh = refine_h;
      [enc setComputePipelineState:post.pso_resample];
      [enc setBuffer:post.buf_work offset:0 atIndex:0];
      [enc setBuffer:post.buf_a offset:0 atIndex:1];
      [enc setBytes:&sw_src length:sizeof(sw_src) atIndex:2];
      [enc setBytes:&sh_src length:sizeof(sh_src) atIndex:3];
      [enc setBytes:&dw length:sizeof(dw) atIndex:4];
      [enc setBytes:&dh length:sizeof(dh) atIndex:5];
      [enc dispatchThreads:MTLSizeMake(refine_n, 1, 1)
          threadsPerThreadgroup:MTLSizeMake(s31_tg(post.pso_resample), 1, 1)];
      if (!s31_commit_wait(enc, cb, err, "sam31_resample_mask")) return false;
      cur = post.buf_a;
      tm.coarse_blur_ms += now_ms() - t_r0;
    }
    tm.refine_ms += now_ms() - t_refine0;

    // HW: box feather on Metal.
    if (spec.feather > 0.025f) {
      const int f_rad = std::clamp(int(std::lround((spec.feather - 0.02f) * 0.18f * float(std::min(refine_w, refine_h)))), 1, 24);
      if (!s31_ensure_buffer(post.buf_tmp, post.dev, refine_n * sizeof(float))) {
        err = "SAM31_METAL_FAILED: cannot allocate feather buffer";
        return false;
      }
      const double t_f0 = now_ms();
      id<MTLCommandBuffer> cb = [post.queue commandBuffer];
      id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
      dispatch_blur2(enc, cur, cur, uint32_t(f_rad));
      if (!s31_commit_wait(enc, cb, err, "sam31_feather")) return false;
      tm.feather_ms += now_ms() - t_f0;
    }

    // HW: invert/clamp + fused bilinear resize + EXIF orientation rotate.
    const double t_out0 = now_ms();
    const size_t sensor_n = size_t(sw) * sh;
    id<MTLBuffer> out_buf = nil;
    bool cpu_copy_sensor = false;
    if (out_mask_buf != nullptr) {
      const size_t bytes = sensor_n * sizeof(float);
      *out_mask_buf = [post.dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
      if (!(*out_mask_buf)) {
        err = "Failed to allocate Metal shared buffer for Sam31MaskEngine output";
        return false;
      }
      out_buf = *out_mask_buf;
    } else {
      out.sensor_mask.resize(sensor_n);
      if (!s31_ensure_buffer(post.buf_out, post.dev, sensor_n * sizeof(float))) {
        err = "SAM31_METAL_FAILED: cannot allocate sensor output buffer";
        return false;
      }
      out_buf = post.buf_out;
      cpu_copy_sensor = true;
    }
    if (keep_upright_mask &&
        !s31_ensure_buffer(post.buf_upright, post.dev, size_t(target_uw) * target_uh * sizeof(float))) {
      err = "SAM31_METAL_FAILED: cannot allocate upright mask buffer";
      return false;
    }
    {
      id<MTLCommandBuffer> cb = [post.queue commandBuffer];
      id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
      uint32_t n = uint32_t(refine_n);
      uint32_t inv = spec.invert ? 1u : 0u;
      [enc setComputePipelineState:post.pso_invert];
      [enc setBuffer:cur offset:0 atIndex:0];
      [enc setBytes:&inv length:sizeof(inv) atIndex:1];
      [enc setBytes:&n length:sizeof(n) atIndex:2];
      [enc dispatchThreads:MTLSizeMake(refine_n, 1, 1)
          threadsPerThreadgroup:MTLSizeMake(s31_tg(post.pso_invert), 1, 1)];
      [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
      uint32_t sw_src = refine_w, sh_src = refine_h, uw = target_uw, uh = target_uh;
      uint32_t sens_w = sw, sens_h = sh, exif = exif_orientation;
      [enc setComputePipelineState:post.pso_resize_rotate];
      [enc setBuffer:cur offset:0 atIndex:0];
      [enc setBuffer:out_buf offset:0 atIndex:1];
      [enc setBytes:&sw_src length:sizeof(sw_src) atIndex:2];
      [enc setBytes:&sh_src length:sizeof(sh_src) atIndex:3];
      [enc setBytes:&uw length:sizeof(uw) atIndex:4];
      [enc setBytes:&uh length:sizeof(uh) atIndex:5];
      [enc setBytes:&sens_w length:sizeof(sens_w) atIndex:6];
      [enc setBytes:&sens_h length:sizeof(sens_h) atIndex:7];
      [enc setBytes:&exif length:sizeof(exif) atIndex:8];
      [enc dispatchThreads:MTLSizeMake(sensor_n, 1, 1)
          threadsPerThreadgroup:MTLSizeMake(s31_tg(post.pso_resize_rotate), 1, 1)];
      if (keep_upright_mask) {
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        uint32_t dw = target_uw, dh = target_uh;
        [enc setComputePipelineState:post.pso_resample];
        [enc setBuffer:cur offset:0 atIndex:0];
        [enc setBuffer:post.buf_upright offset:0 atIndex:1];
        [enc setBytes:&sw_src length:sizeof(sw_src) atIndex:2];
        [enc setBytes:&sh_src length:sizeof(sh_src) atIndex:3];
        [enc setBytes:&dw length:sizeof(dw) atIndex:4];
        [enc setBytes:&dh length:sizeof(dh) atIndex:5];
        [enc dispatchThreads:MTLSizeMake(size_t(target_uw) * target_uh, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(s31_tg(post.pso_resample), 1, 1)];
      }
      if (!s31_commit_wait(enc, cb, err, "sam31_resize_rotate")) return false;
    }
    if (cpu_copy_sensor) {
      std::memcpy(out.sensor_mask.data(), out_buf.contents, sensor_n * sizeof(float));
    }
    if (keep_upright_mask) {
      const size_t up_n = size_t(target_uw) * target_uh;
      out.upright_mask.resize(up_n);
      std::memcpy(out.upright_mask.data(), post.buf_upright.contents, up_n * sizeof(float));
    }
    tm.resize_rotate_ms += now_ms() - t_out0;
    tm.postprocess_ms = now_ms() - t_post0;
    return true;
  }

  bool validate_sam31_installed(std::string& err) const {
    return sam31_detail::validate_sam31_installed(paths, err);
  }

  bool validate_birefnet_installed(std::string& err) const {
    return sam31_detail::validate_birefnet_installed(paths, err);
  }

  bool validate_installed(std::string& err) const {
    return sam31_detail::validate_installed(paths, err);
  }

  bool image_encoder_path_ok(std::string& err) const {
    return sam31_detail::image_encoder_path_ok(paths, err);
  }

  bool validate_text_detector_paths_locked(std::string& err) const {
    return sam31_detail::validate_text_detector_paths(paths, err);
  }

  bool acquire_image_encoder(std::string& err, Sam31ModelLease& lease) {
    return sam31_detail::acquire_image_encoder(paths, err, lease);
  }

  bool acquire_detector(std::string& err, Sam31ModelLease& lease) {
    return sam31_detail::acquire_detector(paths, err, lease);
  }

  bool acquire_text_encoder(std::string& err, Sam31ModelLease& lease) {
    return sam31_detail::acquire_text_encoder(paths, tokenizer, err, lease);
  }

  bool acquire_birefnet(std::string& err, Sam31ModelLease& lease) {
    return sam31_detail::acquire_birefnet(paths, err, lease);
  }

  bool ensure_loaded_locked(std::string& err) {
    return sam31_detail::prewarm_models(paths, tokenizer, err);
  }

  bool ensure_frame_encoded_locked(const uint8_t* upright_px,
                                   uint32_t uw,
                                   uint32_t uh,
                                   uint32_t channels,
                                   bool is_bgra,
                                   uint32_t exif_orientation,
                                   uint64_t fkey,
                                   double& out_img_ms,
                                   bool& out_cache_hit,
                                   bool& out_disk_hit,
                                   double& out_disk_ms,
                                   std::string& err) {
    if (frame_cache.valid && frame_cache.frame_key == fkey &&
        frame_cache.upright_w == uw && frame_cache.upright_h == uh &&
        frame_cache.fpn0 != nil) {
      out_img_ms = 0.0;
      out_cache_hit = true;
      return true;
    }

    out_cache_hit = false;
    const std::string encoder_version =
        encoder_version_for(paths.image_encoder_mlmodelc, "sam31_image_encoder");
    const std::string frame_key_str = FeatureCache::make_key(
        upright_px, size_t(uw) * uh * channels, uw, uh, channels, is_bgra, exif_orientation,
        "sam31_image_encoder", encoder_version);
    const std::string const_key_str = FeatureCache::make_key(
        nullptr, 0, 0, 0, 0, false, 0, "sam31_image_encoder_const_762", encoder_version);

    if (feature_cache.enabled()) {
      // WHY: get_mapped() + non-owning record views serve the 55.7 MB FPN container as a
      // WHY: page-aligned read-only mmap with its MLMultiArrays pointing straight at it,
      // WHY: so a warm read costs mmap + CRC32 and never copies or reallocates 55 MB.
      auto frame_entry = std::make_shared<bt::MappedEntry>();
      double frame_load_ms = 0.0;
      if (feature_cache.get_mapped(frame_key_str, *frame_entry, &frame_load_ms)) {
        const double t_rec0 = now_ms();
        std::vector<CachedTensorRecordView> recs;
        auto const_entry = std::make_shared<bt::MappedEntry>();
        std::vector<CachedTensorRecordView> crecs;
        double const_load_ms = 0.0;
        auto find_rec = [](const std::vector<CachedTensorRecordView>& rs,
                           const char* name) -> const CachedTensorRecordView* {
          for (const auto& r : rs) {
            if (r.name == name) return &r;
          }
          return nullptr;
        };
        if (parse_tensor_record_views(frame_entry->data(), frame_entry->size(), recs)) {
          const CachedTensorRecordView* r0 = find_rec(recs, "x_495");
          const CachedTensorRecordView* r1 = find_rec(recs, "x_497");
          const CachedTensorRecordView* r2 = find_rec(recs, "x_499");
          const bool const_hit =
              feature_cache.get_mapped(const_key_str, *const_entry, &const_load_ms) &&
              parse_tensor_record_views(const_entry->data(), const_entry->size(), crecs);
          const CachedTensorRecordView* rv = const_hit ? find_rec(crecs, "const_762") : nullptr;
          if (!const_hit && const_entry->valid()) feature_cache.erase(const_key_str);
          if (r0 && r1 && r2 && rv) {
            MLMultiArray* f0 = multiarray_from_record_view(*r0, frame_entry);
            MLMultiArray* f1 = multiarray_from_record_view(*r1, frame_entry);
            MLMultiArray* f2 = multiarray_from_record_view(*r2, frame_entry);
            MLMultiArray* vp = multiarray_from_record_view(*rv, const_entry);
            if (f0 && f1 && f2 && vp) {
              reset_frame_cache_keep_capacity(frame_cache);
              frame_cache.valid = true;
              frame_cache.frame_key = fkey;
              frame_cache.upright_w = uw;
              frame_cache.upright_h = uh;
              frame_cache.fpn0 = f0;
              frame_cache.fpn1 = f1;
              frame_cache.fpn2 = f2;
              frame_cache.vis_pos = vp;
              tm.fpn_disk_mapped = frame_entry->is_mapped();
              tm.disk_reconstruct_ms += now_ms() - t_rec0;
              out_img_ms = 0.0;
              out_cache_hit = true;
              out_disk_hit = true;
              out_disk_ms = frame_load_ms + const_load_ms;
              return true;
            }
          }
        }
        feature_cache.erase(frame_key_str);
      }
    }

    const double t0 = now_ms();
    Sam31ModelLease image_encoder_lease;
    if (!acquire_image_encoder(err, image_encoder_lease)) return false;
    MLModel* image_encoder = image_encoder_lease.model;
    @autoreleasepool {
      MLMultiArray* img_arr = make_sam31_image_array(upright_px, uw, uh, channels, is_bgra, err);
      if (!img_arr) return false;

      NSError* nserr = nil;
      MLDictionaryFeatureProvider* inp = [[MLDictionaryFeatureProvider alloc]
          initWithDictionary:@{@"image" : [MLFeatureValue featureValueWithMultiArray:img_arr]}
                       error:&nserr];
      if (!inp || nserr) {
        err = "Failed to build SAM3.1 ImageEncoder input provider";
        return false;
      }
      id<MLFeatureProvider> out = [image_encoder predictionFromFeatures:inp error:&nserr];
      if (!out || nserr) {
        err = "SAM3.1 ImageEncoder inference failed: " +
              std::string(nserr ? nserr.localizedDescription.UTF8String : "unknown");
        return false;
      }

      reset_frame_cache_keep_capacity(frame_cache);
      frame_cache.valid = true;
      frame_cache.frame_key = fkey;
      frame_cache.upright_w = uw;
      frame_cache.upright_h = uh;
      frame_cache.fpn0 = [out featureValueForName:@"x_495"].multiArrayValue;
      frame_cache.fpn1 = [out featureValueForName:@"x_497"].multiArrayValue;
      frame_cache.fpn2 = [out featureValueForName:@"x_499"].multiArrayValue;
      frame_cache.vis_pos = [out featureValueForName:@"const_762"].multiArrayValue;
      if (!frame_cache.fpn0 || !frame_cache.fpn1 || !frame_cache.fpn2 || !frame_cache.vis_pos) {
        reset_frame_cache_keep_capacity(frame_cache);
        err = "SAM3.1 ImageEncoder returned missing FPN feature tensors";
        return false;
      }
      if (feature_cache.enabled()) {
        std::vector<std::pair<std::string, MLMultiArray*>> tensors;
        tensors.emplace_back("x_495", frame_cache.fpn0);
        tensors.emplace_back("x_497", frame_cache.fpn1);
        tensors.emplace_back("x_499", frame_cache.fpn2);
        std::vector<uint8_t> payload;
        if (serialize_tensor_records(tensors, payload)) {
          // WHY: CacheCodec::Auto keeps the 55.7 MB incompressible FPN container
          // WHY: page-aligned (zero-copy mmap) while const_762 stays 0.025x LZ4 on disk.
          feature_cache.put_with_codec(frame_key_str, payload.data(), payload.size(),
                                       CacheCodec::Auto);
        }
        std::vector<std::pair<std::string, MLMultiArray*>> const_tensor;
        const_tensor.emplace_back("const_762", frame_cache.vis_pos);
        std::vector<uint8_t> const_payload;
        if (serialize_tensor_records(const_tensor, const_payload)) {
          feature_cache.put_with_codec(const_key_str, const_payload.data(), const_payload.size(),
                                       CacheCodec::Auto);
        }
      }
    }
    out_img_ms = now_ms() - t0;
    return true;
  }

  bool ensure_birefnet_locked(const uint8_t* upright_px,
                              uint32_t uw,
                              uint32_t uh,
                              uint32_t channels,
                              bool is_bgra,
                              uint32_t exif_orientation,
                              double& out_biref_ms,
                              bool& out_disk_hit,
                              double& out_disk_ms,
                              std::string& err) {
    if (frame_cache.has_birefnet && frame_cache.birefnet_1024.size() == size_t(kBiRefSize) * kBiRefSize) {
      out_biref_ms = 0.0;
      return true;
    }

    const std::string encoder_version =
        encoder_version_for(paths.birefnet_v2_mlmodelc, "birefnet_v2");
    const std::string key_str = FeatureCache::make_key(
        upright_px, size_t(uw) * uh * channels, uw, uh, channels, is_bgra, exif_orientation,
        "birefnet_v2", encoder_version);

    if (feature_cache.enabled()) {
      auto mask_entry = std::make_shared<bt::MappedEntry>();
      double load_ms = 0.0;
      if (feature_cache.get_mapped(key_str, *mask_entry, &load_ms)) {
        const double t_rec0 = now_ms();
        std::vector<CachedTensorRecordView> recs;
        const CachedTensorRecordView* rm = nullptr;
        if (parse_tensor_record_views(mask_entry->data(), mask_entry->size(), recs)) {
          for (const auto& r : recs) {
            if (r.name == "mask") { rm = &r; break; }
          }
        }
        MLMultiArray* mask_arr = rm ? multiarray_from_record_view(*rm, mask_entry) : nil;
        std::string cache_err;
        if (mask_arr && apply_birefnet_mask_array(mask_arr, frame_cache.birefnet_1024, scratch, cache_err)) {
          tm.disk_reconstruct_ms += now_ms() - t_rec0;
          frame_cache.has_birefnet = true;
          out_biref_ms = 0.0;
          out_disk_hit = true;
          out_disk_ms = load_ms;
          return true;
        }
        frame_cache.birefnet_1024.clear();
        frame_cache.has_birefnet = false;
        feature_cache.erase(key_str);
      }
    }

    const double t0 = now_ms();
    Sam31ModelLease birefnet_lease;
    if (!acquire_birefnet(err, birefnet_lease)) return false;
    MLModel* birefnet_v2 = birefnet_lease.model;
    @autoreleasepool {
      CVPixelBufferRef pb = make_birefnet_pixelbuffer(upright_px, uw, uh, channels, is_bgra, err);
      if (!pb) return false;

      NSError* nserr = nil;
      MLDictionaryFeatureProvider* inp = [[MLDictionaryFeatureProvider alloc]
          initWithDictionary:@{@"image" : [MLFeatureValue featureValueWithPixelBuffer:pb]}
                       error:&nserr];
      CVPixelBufferRelease(pb);
      if (!inp || nserr) {
        err = "Failed to build BiRefNet v2 input provider";
        return false;
      }

      id<MLFeatureProvider> out = [birefnet_v2 predictionFromFeatures:inp error:&nserr];
      if (!out || nserr) {
        err = "BiRefNet v2 inference failed: " +
              std::string(nserr ? nserr.localizedDescription.UTF8String : "unknown");
        return false;
      }

      MLMultiArray* mask_arr = [out featureValueForName:@"mask"].multiArrayValue;
      if (!apply_birefnet_mask_array(mask_arr, frame_cache.birefnet_1024, scratch, err)) return false;
      frame_cache.has_birefnet = true;
      if (feature_cache.enabled()) {
        std::vector<std::pair<std::string, MLMultiArray*>> tensors;
        tensors.emplace_back("mask", mask_arr);
        std::vector<uint8_t> payload;
        if (serialize_tensor_records(tensors, payload)) {
          // WHY: the matte compresses to ~0.51x, so Auto keeps it LZ4 (1.07 MB vs 2.11 MB).
            feature_cache.put_with_codec(key_str, payload.data(), payload.size(), CacheCodec::Auto);
          }
      }
    }
    out_biref_ms = now_ms() - t0;
    return true;
  }

  bool ensure_fpn_norm_locked(std::string& err) {
    if (frame_cache.has_fpn_norm) return true;
    if (!unpack_fpn_l2norm_hwc(frame_cache.fpn0, kSamMaskSize, kSamMaskSize, frame_cache.fpn0_norm_hwc, err)) return false;
    if (!unpack_fpn_l2norm_hwc(frame_cache.fpn1, kSamFpn1Size, kSamFpn1Size, frame_cache.fpn1_norm_hwc, err)) return false;
    if (!unpack_fpn_l2norm_hwc(frame_cache.fpn2, kSamFpn2Size, kSamFpn2Size, frame_cache.fpn2_norm_hwc, err)) return false;
    frame_cache.has_fpn_norm = true;
    return true;
  }

  bool encode_text_locked(const std::string& prompt, CachedText& out_txt, std::string& err) {
    auto it = text_cache.find(prompt);
    if (it != text_cache.end()) {
      out_txt = it->second;
      tm.text_mem_cache_hit = true;
      return true;
    }

    if (!validate_text_detector_paths_locked(err)) return false;

    @autoreleasepool {
      CachedText disk_ct;
      const double t_disk0 = now_ms();
      if (try_load_cached_text_from_disk(paths, prompt, disk_ct, &text_sig)) {
        tm.text_disk_cache_ms += now_ms() - t_disk0;
        tm.text_disk_cache_hit = true;
        text_cache[prompt] = disk_ct;
        out_txt = disk_ct;
        return true;
      }
      tm.text_disk_cache_ms += now_ms() - t_disk0;

      const double t_live0 = now_ms();
      Sam31ModelLease text_encoder_lease;
      if (!acquire_text_encoder(err, text_encoder_lease)) return false;
      MLModel* text_encoder = text_encoder_lease.model;

      const auto ids = tokenizer.encode_32(prompt);
      NSError* nserr = nil;
      MLMultiArray* tok_arr = [[MLMultiArray alloc] initWithShape:@[@1, @32]
                                                         dataType:MLMultiArrayDataTypeInt32
                                                            error:&nserr];
      if (!tok_arr || nserr) {
        err = "Failed to allocate token_ids MLMultiArray";
        return false;
      }
      const NSInteger ts = tok_arr.strides[1].integerValue;
      int32_t* tptr = static_cast<int32_t*>(tok_arr.dataPointer);
      for (size_t i = 0; i < 32; ++i) tptr[NSInteger(i) * ts] = ids[i];

      MLDictionaryFeatureProvider* inp = [[MLDictionaryFeatureProvider alloc]
          initWithDictionary:@{@"token_ids" : [MLFeatureValue featureValueWithMultiArray:tok_arr]}
                       error:&nserr];
      if (!inp || nserr) {
        err = "Failed to build SAM3.1 TextEncoder input provider";
        return false;
      }
      id<MLFeatureProvider> out = [text_encoder predictionFromFeatures:inp error:&nserr];
      if (!out || nserr) {
        err = "SAM3.1 TextEncoder inference failed: " +
              std::string(nserr ? nserr.localizedDescription.UTF8String : "unknown");
        return false;
      }

      MLMultiArray* tf = [out featureValueForName:@"var_2489"].multiArrayValue;
      MLMultiArray* tm_raw = [out featureValueForName:@"var_5"].multiArrayValue;
      if (!tf || !tm_raw) {
        err = "SAM3.1 TextEncoder returned missing outputs";
        return false;
      }
      MLMultiArray* tm_fp16 = cast_text_mask_to_fp16(tm_raw, err);
      if (!tm_fp16) return false;

      save_cached_text_to_disk(paths, prompt, tf, tm_fp16, &text_sig);
      tm.text_live_ms += now_ms() - t_live0;

      CachedText ct;
      ct.features = tf;
      ct.mask = tm_fp16;
      text_cache[prompt] = ct;
      out_txt = ct;
    }
    return true;
  }

  bool decode_and_cache_detector_output_locked(const std::string& prompt,
                                               float score_thresh,
                                               id<MLFeatureProvider> out,
                                               std::vector<float>* opt_out_mask_288,
                                               int32_t* opt_hits,
                                               float* opt_max_score,
                                               std::string& err) {
    constexpr size_t N = size_t(kSamMaskSize) * kSamMaskSize;
    MLMultiArray* logits_arr = [out featureValueForName:@"var_4806"].multiArrayValue;  // [1, 200]
    MLMultiArray* masks_arr = [out featureValueForName:@"var_5020"].multiArrayValue;   // [1, 200, 288, 288]
    if (!logits_arr || !masks_arr ||
        logits_arr.shape.count < 2 || logits_arr.strides.count < 2 ||
        logits_arr.shape[1].integerValue < NSInteger(kSamNumQueries) ||
        masks_arr.shape.count < 4 || masks_arr.strides.count < 4 ||
        masks_arr.shape[1].integerValue < NSInteger(kSamNumQueries) ||
        masks_arr.shape[2].integerValue < NSInteger(kSamMaskSize) ||
        masks_arr.shape[3].integerValue < NSInteger(kSamMaskSize)) {
      err = "SAM3.1 Detector returned missing or malformed score/mask tensors";
      return false;
    }

    // WHY: read scores [200] and filter kept queries before evaluating sigmoid on [288, 288]
    std::array<float, kSamNumQueries> scores{};
    const NSInteger ls = logits_arr.strides[1].integerValue;
    float min_l = 1e9f, max_l = -1e9f;
    if (logits_arr.dataType == MLMultiArrayDataTypeFloat16) {
      const __fp16* lp = static_cast<const __fp16*>(logits_arr.dataPointer);
      for (uint32_t q = 0; q < kSamNumQueries; ++q) {
        const float v = float(lp[NSInteger(q) * ls]);
        scores[q] = v;
        if (v < min_l) min_l = v;
        if (v > max_l) max_l = v;
      }
    } else {
      const float* lp = static_cast<const float*>(logits_arr.dataPointer);
      for (uint32_t q = 0; q < kSamNumQueries; ++q) {
        const float v = lp[NSInteger(q) * ls];
        scores[q] = v;
        if (v < min_l) min_l = v;
        if (v > max_l) max_l = v;
      }
    }
    const bool scores_are_logits = (min_l < -0.01f || max_l > 1.01f);
    float prompt_max_score = 0.0f;
    for (uint32_t q = 0; q < kSamNumQueries; ++q) {
      scores[q] = scores_are_logits ? fast_sigmoid(scores[q]) : clamp01(scores[q]);
      if (scores[q] > prompt_max_score) prompt_max_score = scores[q];
    }

    const float cache_thresh = std::min(0.20f, score_thresh);
    CachedPromptResult cached;
    cached.min_cached_thresh = cache_thresh;
    cached.max_score = prompt_max_score;

    const NSInteger mq = masks_arr.strides[1].integerValue;
    const NSInteger my = masks_arr.strides[2].integerValue;
    const NSInteger mx = masks_arr.strides[3].integerValue;
    const bool is_f16 = (masks_arr.dataType == MLMultiArrayDataTypeFloat16);
    const bool row_contig = (mx == 1 && my == NSInteger(kSamMaskSize));

    const double t_dec0 = now_ms();
    int32_t hits = 0;
    for (uint32_t q = 0; q < kSamNumQueries; ++q) {
      if (scores[q] < cache_thresh) continue;
      CachedPromptQuery cq;
      cq.q = q;
      cq.score = scores[q];
      if (is_f16) {
        const __fp16* qptr = static_cast<const __fp16*>(masks_arr.dataPointer) + NSInteger(q) * mq;
        cq.raw_f16.resize(N);
        if (row_contig) {
          std::memcpy(cq.raw_f16.data(), qptr, N * sizeof(__fp16));
        } else {
          for (uint32_t y = 0; y < kSamMaskSize; ++y) {
            const __fp16* yptr = qptr + NSInteger(y) * my;
            __fp16* dst = cq.raw_f16.data() + size_t(y) * kSamMaskSize;
            for (uint32_t x = 0; x < kSamMaskSize; ++x) dst[x] = yptr[NSInteger(x) * mx];
          }
        }
      } else {
        const float* qptr = static_cast<const float*>(masks_arr.dataPointer) + NSInteger(q) * mq;
        cq.raw_f32.resize(N);
        if (row_contig) {
          std::memcpy(cq.raw_f32.data(), qptr, N * sizeof(float));
        } else {
          for (uint32_t y = 0; y < kSamMaskSize; ++y) {
            const float* yptr = qptr + NSInteger(y) * my;
            float* dst = cq.raw_f32.data() + size_t(y) * kSamMaskSize;
            for (uint32_t x = 0; x < kSamMaskSize; ++x) dst[x] = yptr[NSInteger(x) * mx];
          }
        }
      }
      if (scores[q] >= score_thresh) ++hits;
      cached.queries.push_back(std::move(cq));
    }

    // HW: single-pass FP16 -> sigmoid -> max-union reduction on Metal.
    if (opt_out_mask_288) {
      opt_out_mask_288->assign(N, 0.0f);
      std::vector<const std::vector<__fp16>*> rows16;
      std::vector<const std::vector<float>*> rows32;
      for (const auto& cq : cached.queries) {
        if (cq.score < score_thresh) continue;
        if (!cq.raw_f16.empty()) rows16.push_back(&cq.raw_f16);
        else rows32.push_back(&cq.raw_f32);
      }
      if (!rows16.empty() && !rows32.empty()) {
        err = "SAM3.1 Detector returned mixed FP16/FP32 mask logits";
        return false;
      }
      if (!rows16.empty()) {
        if (!gpu_union_rows_f16(rows16, *opt_out_mask_288, err)) return false;
      } else if (!rows32.empty()) {
        if (!gpu_union_rows_f32(rows32, *opt_out_mask_288, err)) return false;
      }
    }
    tm.decode_union_ms += now_ms() - t_dec0;
    if (opt_hits) *opt_hits = hits;
    if (opt_max_score) *opt_max_score = prompt_max_score;
    frame_cache.prompt_cache[prompt] = std::move(cached);
    return true;
  }

  // Runs SAM3.1_Detector for a text prompt and unions detections above `score_thresh` into mask_288.
  // Caches per-(frame_key, prompt) detections inside `frame_cache.prompt_cache` so repeated
  // prompts across multi-mask renders (e.g. skin + hair + clothes) skip CoreML Detector runs.
  bool run_sam_text_prompt_locked(const std::string& prompt,
                                  float score_thresh,
                                  std::vector<float>& out_mask_288,
                                  int32_t& out_hits,
                                  float& out_max_score,
                                  std::string& err) {
    constexpr size_t N = size_t(kSamMaskSize) * kSamMaskSize;
    out_mask_288.assign(N, 0.0f);
    out_hits = 0;
    out_max_score = 0.0f;

    if (auto it = frame_cache.prompt_cache.find(prompt);
        it != frame_cache.prompt_cache.end() && it->second.min_cached_thresh <= score_thresh) {
      CachedPromptResult& cached = it->second;
      out_max_score = cached.max_score;
      std::vector<const std::vector<__fp16>*> rows16;
      std::vector<const std::vector<float>*> rows32;
      for (const auto& cq : cached.queries) {
        if (cq.score < score_thresh) continue;
        ++out_hits;
        if (!cq.raw_f16.empty()) rows16.push_back(&cq.raw_f16);
        else if (!cq.raw_f32.empty()) rows32.push_back(&cq.raw_f32);
      }
      if (!rows16.empty() && !rows32.empty()) {
        err = "SAM3.1 Detector returned mixed FP16/FP32 mask logits";
        return false;
      }
      if (!rows16.empty()) {
        if (!gpu_union_rows_f16(rows16, out_mask_288, err)) return false;
      } else if (!rows32.empty()) {
        if (!gpu_union_rows_f32(rows32, out_mask_288, err)) return false;
      }
      return true;
    }

    CachedText txt;
    if (!encode_text_locked(prompt, txt, err)) return false;

    Sam31ModelLease detector_lease;
    if (!acquire_detector(err, detector_lease)) return false;
    MLModel* detector = detector_lease.model;

    @autoreleasepool {
      NSError* nserr = nil;
      NSDictionary* dict = @{
        @"fpn_feat0" : [MLFeatureValue featureValueWithMultiArray:frame_cache.fpn0],
        @"fpn_feat1" : [MLFeatureValue featureValueWithMultiArray:frame_cache.fpn1],
        @"fpn_feat2" : [MLFeatureValue featureValueWithMultiArray:frame_cache.fpn2],
        @"vis_pos" : [MLFeatureValue featureValueWithMultiArray:frame_cache.vis_pos],
        @"text_features" : [MLFeatureValue featureValueWithMultiArray:txt.features],
        @"text_mask" : [MLFeatureValue featureValueWithMultiArray:txt.mask],
      };
      MLDictionaryFeatureProvider* inp = [[MLDictionaryFeatureProvider alloc] initWithDictionary:dict error:&nserr];
      if (!inp || nserr) {
        err = "Failed to build SAM3.1 Detector input provider";
        return false;
      }
      const double t_det0 = now_ms();
      id<MLFeatureProvider> out = [detector predictionFromFeatures:inp error:&nserr];
      tm.detector_ms += now_ms() - t_det0;
      if (!out || nserr) {
        err = "SAM3.1 Detector inference failed for prompt '" + prompt + "': " +
              std::string(nserr ? nserr.localizedDescription.UTF8String : "unknown");
        return false;
      }
      return decode_and_cache_detector_output_locked(prompt, score_thresh, out,
                                                     &out_mask_288, &out_hits, &out_max_score, err);
    }
  }

  // Multi-scale mean-centered discriminative FPN visual exemplar matcher.
  // Combines high-level semantic FPN2 (72x72) with spatial FPN1/FPN0 prototypes,
  // multi-scale local-ring negative contrast, and q95 background calibration so
  // matching semantic instances are isolated cleanly without leaking onto shoes,
  // floor boxes, bricks, doors, or pavement shadows.
  bool run_fpn_exemplar_locked(const float box[4],
                               std::vector<float>& out_mask_288,
                               int32_t& out_hits,
                               float& out_max_score,
                               std::string& err) {
    if (!ensure_fpn_norm_locked(err)) return false;
    float proto0[kSamFpnC], proto1[kSamFpnC], proto2[kSamFpnC];
    pool_box_prototype(frame_cache.fpn0_norm_hwc, kSamMaskSize, kSamMaskSize, box, proto0);
    pool_box_prototype(frame_cache.fpn1_norm_hwc, kSamFpn1Size, kSamFpn1Size, box, proto1);
    pool_box_prototype(frame_cache.fpn2_norm_hwc, kSamFpn2Size, kSamFpn2Size, box, proto2);

    const int ix0 = std::clamp(int(std::floor(box[0] * float(kSamMaskSize))), 0, int(kSamMaskSize) - 1);
    const int iy0 = std::clamp(int(std::floor(box[1] * float(kSamMaskSize))), 0, int(kSamMaskSize) - 1);
    const int ix1 = std::clamp(int(std::ceil(box[2] * float(kSamMaskSize))) - 1, ix0, int(kSamMaskSize) - 1);
    const int iy1 = std::clamp(int(std::ceil(box[3] * float(kSamMaskSize))) - 1, iy0, int(kSamMaskSize) - 1);

    // Local ring background around the exemplar box at both FPN0 and semantic FPN2.
    float bg0[kSamFpnC] = {}, bg2[kSamFpnC] = {};
    const int pad = std::max(6, std::min(24, (ix1 - ix0 + iy1 - iy0) / 2 + 4));
    const int rx0 = std::max(0, ix0 - pad), ry0 = std::max(0, iy0 - pad);
    const int rx1 = std::min(int(kSamMaskSize) - 1, ix1 + pad), ry1 = std::min(int(kSamMaskSize) - 1, iy1 + pad);
    int bg_cnt = 0;
    for (int y = ry0; y <= ry1; ++y) {
      for (int x = rx0; x <= rx1; ++x) {
        if (x >= ix0 && x <= ix1 && y >= iy0 && y <= iy1) continue;
        const float* v = frame_cache.fpn0_norm_hwc.data() + (size_t(y) * kSamMaskSize + size_t(x)) * kSamFpnC;
        for (uint32_t c = 0; c < kSamFpnC; ++c) bg0[c] += v[c];
        ++bg_cnt;
      }
    }
    if (bg_cnt > 0) l2_normalize_256(bg0);

    const int ix2_0 = std::clamp(int(std::floor(box[0] * float(kSamFpn2Size))), 0, int(kSamFpn2Size) - 1);
    const int iy2_0 = std::clamp(int(std::floor(box[1] * float(kSamFpn2Size))), 0, int(kSamFpn2Size) - 1);
    const int ix2_1 = std::clamp(int(std::ceil(box[2] * float(kSamFpn2Size))) - 1, ix2_0, int(kSamFpn2Size) - 1);
    const int iy2_1 = std::clamp(int(std::ceil(box[3] * float(kSamFpn2Size))) - 1, iy2_0, int(kSamFpn2Size) - 1);
    const int pad2 = std::max(2, std::min(8, (ix2_1 - ix2_0 + iy2_1 - iy2_0) / 2 + 2));
    int bg2_cnt = 0;
    for (int y = std::max(0, iy2_0 - pad2); y <= std::min(int(kSamFpn2Size) - 1, iy2_1 + pad2); ++y) {
      for (int x = std::max(0, ix2_0 - pad2); x <= std::min(int(kSamFpn2Size) - 1, ix2_1 + pad2); ++x) {
        if (x >= ix2_0 && x <= ix2_1 && y >= iy2_0 && y <= iy2_1) continue;
        const float* v = frame_cache.fpn2_norm_hwc.data() + (size_t(y) * kSamFpn2Size + size_t(x)) * kSamFpnC;
        for (uint32_t c = 0; c < kSamFpnC; ++c) bg2[c] += v[c];
        ++bg2_cnt;
      }
    }
    if (bg2_cnt > 0) l2_normalize_256(bg2);

    const size_t N = size_t(kSamMaskSize) * kSamMaskSize;
    std::vector<float> sim0, sim1, sim2, sim_bg0, sim_bg2;
    std::vector<float> sim1_up(N), sim2_up(N), sim_bg2_up(N, 0.0f);
    compute_cosine_map(frame_cache.fpn0_norm_hwc, kSamMaskSize, kSamMaskSize, proto0, sim0);
    compute_cosine_map(frame_cache.fpn1_norm_hwc, kSamFpn1Size, kSamFpn1Size, proto1, sim1);
    compute_cosine_map(frame_cache.fpn2_norm_hwc, kSamFpn2Size, kSamFpn2Size, proto2, sim2);
    resample_mask_bilinear_f32(sim1.data(), kSamFpn1Size, kSamFpn1Size, sim1_up.data(), kSamMaskSize, kSamMaskSize);
    resample_mask_bilinear_f32(sim2.data(), kSamFpn2Size, kSamFpn2Size, sim2_up.data(), kSamMaskSize, kSamMaskSize);
    if (bg_cnt > 0) compute_cosine_map(frame_cache.fpn0_norm_hwc, kSamMaskSize, kSamMaskSize, bg0, sim_bg0);
    if (bg2_cnt > 0) {
      compute_cosine_map(frame_cache.fpn2_norm_hwc, kSamFpn2Size, kSamFpn2Size, bg2, sim_bg2);
      resample_mask_bilinear_f32(sim_bg2.data(), kSamFpn2Size, kSamFpn2Size, sim_bg2_up.data(), kSamMaskSize, kSamMaskSize);
    }

    std::vector<float> sim(N);
    for (size_t i = 0; i < N; ++i) {
      const float fg = 0.25f * sim0[i] + 0.30f * sim1_up[i] + 0.45f * sim2_up[i];
      const float bp0 = (bg_cnt > 0) ? std::max(0.0f, sim_bg0[i]) : 0.0f;
      const float bp2 = (bg2_cnt > 0) ? std::max(0.0f, sim_bg2_up[i]) : 0.0f;
      sim[i] = fg - 0.35f * (0.45f * bp0 + 0.55f * bp2);
    }

    // Measure self-similarity inside exemplar box core vs upper-tail global background (q95)
    std::vector<float> box_sims;
    box_sims.reserve(size_t((ix1 - ix0 + 1) * (iy1 - iy0 + 1)));
    for (int y = iy0; y <= iy1; ++y) {
      for (int x = ix0; x <= ix1; ++x) {
        box_sims.push_back(sim[size_t(y) * kSamMaskSize + size_t(x)]);
      }
    }
    std::sort(box_sims.begin(), box_sims.end());
    const float self_q75 = box_sims.empty() ? 0.75f : box_sims[(box_sims.size() * 3) / 4];
    const float self_q50 = box_sims.empty() ? 0.60f : box_sims[box_sims.size() / 2];

    std::vector<float> global_samp;
    global_samp.reserve(N / 16u + 1u);
    for (size_t i = 0; i < N; i += 16u) global_samp.push_back(sim[i]);
    std::sort(global_samp.begin(), global_samp.end());
    const float bg_q95 = global_samp.empty() ? 0.25f : global_samp[(global_samp.size() * 95) / 100];

    const float gap = std::max(self_q75 - bg_q95, 0.08f);
    const float lo = std::max(bg_q95 + 0.30f * gap, std::min(self_q50 * 0.72f, 0.48f));
    const float hi = std::max(lo + 0.08f, std::min(self_q75 - 0.02f, lo + 0.20f));

    out_mask_288.resize(N);
    out_max_score = 0.0f;
    for (size_t i = 0; i < N; ++i) {
      out_mask_288[i] = smoothstep_f(lo, hi, sim[i]);
      if (sim[i] > out_max_score) out_max_score = sim[i];
    }

    // Count distinct connected components >= 0.5 for diagnostics
    std::vector<uint8_t> visited(N, 0);
    int32_t comps = 0;
    for (uint32_t y = 0; y < kSamMaskSize; ++y) {
      for (uint32_t x = 0; x < kSamMaskSize; ++x) {
        const size_t idx = size_t(y) * kSamMaskSize + x;
        if (visited[idx] || out_mask_288[idx] < 0.5f) continue;
        std::queue<uint32_t> q;
        q.push(uint32_t(idx));
        visited[idx] = 1;
        int area = 0;
        while (!q.empty()) {
          const uint32_t cur = q.front();
          q.pop();
          ++area;
          const uint32_t cx = cur % kSamMaskSize;
          const uint32_t cy = cur / kSamMaskSize;
          const int dx[4] = {-1, 1, 0, 0};
          const int dy[4] = {0, 0, -1, 1};
          for (int k = 0; k < 4; ++k) {
            const int nx = int(cx) + dx[k];
            const int ny = int(cy) + dy[k];
            if (nx < 0 || ny < 0 || nx >= int(kSamMaskSize) || ny >= int(kSamMaskSize)) continue;
            const size_t nidx = size_t(ny) * kSamMaskSize + size_t(nx);
            if (!visited[nidx] && out_mask_288[nidx] >= 0.5f) {
              visited[nidx] = 1;
              q.push(uint32_t(nidx));
            }
          }
        }
        if (area >= 4) ++comps;
      }
    }
    out_hits = comps;
    return true;
  }

  // Multi-scale FPN visual matcher for single target `box` (discriminative fg vs ring-bg inside box).
  bool run_fpn_box_locked(const float box[4],
                          std::vector<float>& out_mask_288,
                          int32_t& out_hits,
                          float& out_max_score,
                          std::string& err) {
    if (!ensure_fpn_norm_locked(err)) return false;
    float proto0[kSamFpnC], proto1[kSamFpnC];
    pool_box_prototype(frame_cache.fpn0_norm_hwc, kSamMaskSize, kSamMaskSize, box, proto0);
    pool_box_prototype(frame_cache.fpn1_norm_hwc, kSamFpn1Size, kSamFpn1Size, box, proto1);

    // Sample local ring background outside box
    float bg0[kSamFpnC] = {};
    const int ix0 = std::clamp(int(std::floor(box[0] * float(kSamMaskSize))), 0, int(kSamMaskSize) - 1);
    const int iy0 = std::clamp(int(std::floor(box[1] * float(kSamMaskSize))), 0, int(kSamMaskSize) - 1);
    const int ix1 = std::clamp(int(std::ceil(box[2] * float(kSamMaskSize))) - 1, ix0, int(kSamMaskSize) - 1);
    const int iy1 = std::clamp(int(std::ceil(box[3] * float(kSamMaskSize))) - 1, iy0, int(kSamMaskSize) - 1);
    const int pad = std::max(4, std::min(20, (ix1 - ix0 + iy1 - iy0) / 8));
    const int rx0 = std::max(0, ix0 - pad), ry0 = std::max(0, iy0 - pad);
    const int rx1 = std::min(int(kSamMaskSize) - 1, ix1 + pad), ry1 = std::min(int(kSamMaskSize) - 1, iy1 + pad);
    int bg_cnt = 0;
    for (int y = ry0; y <= ry1; ++y) {
      for (int x = rx0; x <= rx1; ++x) {
        if (x >= ix0 && x <= ix1 && y >= iy0 && y <= iy1) continue;
        const float* v = frame_cache.fpn0_norm_hwc.data() + (size_t(y) * kSamMaskSize + size_t(x)) * kSamFpnC;
        for (uint32_t c = 0; c < kSamFpnC; ++c) bg0[c] += v[c];
        ++bg_cnt;
      }
    }
    if (bg_cnt > 0) l2_normalize_256(bg0);

    std::vector<float> sim0, sim1, sim_bg0, sim1_up(size_t(kSamMaskSize) * kSamMaskSize);
    compute_cosine_map(frame_cache.fpn0_norm_hwc, kSamMaskSize, kSamMaskSize, proto0, sim0);
    compute_cosine_map(frame_cache.fpn1_norm_hwc, kSamFpn1Size, kSamFpn1Size, proto1, sim1);
    resample_mask_bilinear_f32(sim1.data(), kSamFpn1Size, kSamFpn1Size, sim1_up.data(), kSamMaskSize, kSamMaskSize);
    if (bg_cnt > 0) compute_cosine_map(frame_cache.fpn0_norm_hwc, kSamMaskSize, kSamMaskSize, bg0, sim_bg0);

    const size_t N = size_t(kSamMaskSize) * kSamMaskSize;
    std::vector<float> score(N);
    out_max_score = -1e9f;
    for (size_t i = 0; i < N; ++i) {
      const float fg = 0.65f * sim0[i] + 0.35f * sim1_up[i];
      const float bg = (bg_cnt > 0) ? sim_bg0[i] : 0.0f;
      score[i] = fg - 0.45f * bg;
      if (score[i] > out_max_score) out_max_score = score[i];
    }

    // Center score inside box
    std::vector<float> box_sc;
    for (int y = iy0; y <= iy1; ++y) {
      for (int x = ix0; x <= ix1; ++x) box_sc.push_back(score[size_t(y) * kSamMaskSize + size_t(x)]);
    }
    std::sort(box_sc.begin(), box_sc.end());
    const float sc_med = box_sc.empty() ? 0.3f : box_sc[box_sc.size() / 2];
    const float sc_q25 = box_sc.empty() ? 0.15f : box_sc[box_sc.size() / 4];
    const float lo = std::min(sc_q25, sc_med - 0.18f);
    const float hi = std::max(lo + 0.08f, sc_med - 0.02f);

    out_mask_288.assign(N, 0.0f);
    const int mx0 = std::max(0, ix0 - 4), my0 = std::max(0, iy0 - 4);
    const int mx1 = std::min(int(kSamMaskSize) - 1, ix1 + 4), my1 = std::min(int(kSamMaskSize) - 1, iy1 + 4);
    int pos_cnt = 0;
    for (int y = my0; y <= my1; ++y) {
      for (int x = mx0; x <= mx1; ++x) {
        const size_t idx = size_t(y) * kSamMaskSize + size_t(x);
        // Gentle spatial window outside exact box boundary
        const float dx_out = float(std::max({0, ix0 - x, x - ix1})) / 4.0f;
        const float dy_out = float(std::max({0, iy0 - y, y - iy1})) / 4.0f;
        const float win = 1.0f - clamp01(std::sqrt(dx_out * dx_out + dy_out * dy_out));
        const float v = smoothstep_f(lo, hi, score[idx]) * win;
        out_mask_288[idx] = v;
        if (v >= 0.5f) ++pos_cnt;
      }
    }
    out_hits = pos_cnt > 0 ? 1 : 0;
    return true;
  }

  // Multi-scale FPN interactive `point` matcher supporting fg (label=1) and bg (label=0) exclusion points.
  bool run_fpn_points_locked(const std::vector<AiMaskPoint>& pts,
                             std::vector<float>& out_mask_288,
                             int32_t& out_hits,
                             float& out_max_score,
                             std::string& err) {
    if (!ensure_fpn_norm_locked(err)) return false;
    const size_t N = size_t(kSamMaskSize) * kSamMaskSize;
    out_mask_288.assign(N, 0.0f);
    out_hits = 0;
    out_max_score = 0.0f;

    std::vector<AiMaskPoint> fg_pts, bg_pts;
    for (const auto& pt : pts) {
      if (pt.label == 0) bg_pts.push_back(pt);
      else fg_pts.push_back(pt);
    }
    if (fg_pts.empty()) return true;

    std::vector<float> fg_sim(N, -1e9f);
    std::vector<float> s0, s1, s1_up(N);
    for (const auto& pt : fg_pts) {
      float p0[kSamFpnC], p1[kSamFpnC];
      pool_point_prototype(frame_cache.fpn0_norm_hwc, kSamMaskSize, kSamMaskSize, pt.x, pt.y, 1, p0);
      pool_point_prototype(frame_cache.fpn1_norm_hwc, kSamFpn1Size, kSamFpn1Size, pt.x, pt.y, 1, p1);
      compute_cosine_map(frame_cache.fpn0_norm_hwc, kSamMaskSize, kSamMaskSize, p0, s0);
      compute_cosine_map(frame_cache.fpn1_norm_hwc, kSamFpn1Size, kSamFpn1Size, p1, s1);
      resample_mask_bilinear_f32(s1.data(), kSamFpn1Size, kSamFpn1Size, s1_up.data(), kSamMaskSize, kSamMaskSize);
      for (size_t i = 0; i < N; ++i) {
        const float comb = 0.65f * s0[i] + 0.35f * s1_up[i];
        if (comb > fg_sim[i]) fg_sim[i] = comb;
      }
    }

    std::vector<float> bg_sim(N, -1e9f);
    const bool has_bg = !bg_pts.empty();
    if (has_bg) {
      for (const auto& pt : bg_pts) {
        float p0[kSamFpnC], p1[kSamFpnC];
        pool_point_prototype(frame_cache.fpn0_norm_hwc, kSamMaskSize, kSamMaskSize, pt.x, pt.y, 1, p0);
        pool_point_prototype(frame_cache.fpn1_norm_hwc, kSamFpn1Size, kSamFpn1Size, pt.x, pt.y, 1, p1);
        compute_cosine_map(frame_cache.fpn0_norm_hwc, kSamMaskSize, kSamMaskSize, p0, s0);
        compute_cosine_map(frame_cache.fpn1_norm_hwc, kSamFpn1Size, kSamFpn1Size, p1, s1);
        resample_mask_bilinear_f32(s1.data(), kSamFpn1Size, kSamFpn1Size, s1_up.data(), kSamMaskSize, kSamMaskSize);
        for (size_t i = 0; i < N; ++i) {
          const float comb = 0.65f * s0[i] + 0.35f * s1_up[i];
          if (comb > bg_sim[i]) bg_sim[i] = comb;
        }
      }
    }

    // Calibrate fg/bg discrimination relative to the seed's own margin so ViT FPN
    // anisotropy on uniform regions never collapses the clicked object to 1 pixel.
    std::vector<float> samp;
    samp.reserve(N / 16u + 1u);
    for (size_t i = 0; i < N; i += 16u) samp.push_back(fg_sim[i]);
    std::sort(samp.begin(), samp.end());
    const float bg_med = samp.empty() ? 0.25f : samp[samp.size() / 2];

    std::vector<float> margin(N, 0.0f);
    for (size_t i = 0; i < N; ++i) {
      margin[i] = has_bg ? (fg_sim[i] - bg_sim[i]) : (fg_sim[i] - bg_med);
    }

    float seed_margin = 0.0f;
    for (const auto& pt : fg_pts) {
      const int sx = std::clamp(int(std::lround(pt.x * float(kSamMaskSize - 1u))), 0, int(kSamMaskSize) - 1);
      const int sy = std::clamp(int(std::lround(pt.y * float(kSamMaskSize - 1u))), 0, int(kSamMaskSize) - 1);
      const size_t sidx = size_t(sy) * kSamMaskSize + size_t(sx);
      if (fg_sim[sidx] > out_max_score) out_max_score = fg_sim[sidx];
      if (margin[sidx] > seed_margin) seed_margin = margin[sidx];
    }
    const float inv_seed_margin = 1.0f / std::max(seed_margin, 0.025f);
    const float rel_connect = 0.28f;

    // Flood-fill connected component(s) starting from foreground points, respecting background exclusions
    std::vector<uint8_t> reached(N, 0);
    std::queue<uint32_t> q;
    for (const auto& pt : fg_pts) {
      const int sx = std::clamp(int(std::lround(pt.x * float(kSamMaskSize - 1u))), 0, int(kSamMaskSize) - 1);
      const int sy = std::clamp(int(std::lround(pt.y * float(kSamMaskSize - 1u))), 0, int(kSamMaskSize) - 1);
      const size_t idx = size_t(sy) * kSamMaskSize + size_t(sx);
      if (!reached[idx]) {
        reached[idx] = 1;
        q.push(uint32_t(idx));
      }
    }
    while (!q.empty()) {
      const uint32_t cur = q.front();
      q.pop();
      const uint32_t cx = cur % kSamMaskSize;
      const uint32_t cy = cur / kSamMaskSize;
      const int dx[4] = {-1, 1, 0, 0};
      const int dy[4] = {0, 0, -1, 1};
      for (int k = 0; k < 4; ++k) {
        const int nx = int(cx) + dx[k];
        const int ny = int(cy) + dy[k];
        if (nx < 0 || ny < 0 || nx >= int(kSamMaskSize) || ny >= int(kSamMaskSize)) continue;
        const size_t nidx = size_t(ny) * kSamMaskSize + size_t(nx);
        if (reached[nidx]) continue;
        const float rel = margin[nidx] * inv_seed_margin;
        if (rel < rel_connect) continue;
        if (has_bg && margin[nidx] <= 0.0f) continue;
        reached[nidx] = 1;
        q.push(uint32_t(nidx));
      }
    }

    int pos = 0;
    for (size_t i = 0; i < N; ++i) {
      if (!reached[i]) continue;
      const float rel = margin[i] * inv_seed_margin;
      const float v = smoothstep_f(0.20f, 0.55f, rel);
      out_mask_288[i] = v;
      if (v >= 0.5f) ++pos;
    }
    out_hits = pos > 0 ? int32_t(fg_pts.size()) : 0;
    return true;
  }
};

Sam31MaskEngine::Sam31MaskEngine(Sam31ModelPaths paths) : impl_(std::make_unique<Impl>()) {
  impl_->paths = std::move(paths);
}

Sam31MaskEngine::~Sam31MaskEngine() = default;

bool Sam31MaskEngine::validate_installed(std::string& err) const {
  return impl_->validate_installed(err);
}

bool Sam31MaskEngine::ensure_loaded(std::string& err) {
  std::lock_guard<std::mutex> lk(impl_->mu);
  return impl_->ensure_loaded_locked(err);
}

void Sam31MaskEngine::clear_frame_cache() {
  std::lock_guard<std::mutex> lk(impl_->mu);
  Impl::release_frame_cache(impl_->frame_cache);
  impl_->release_scratch_for_eviction();
}

bool Sam31MaskEngine::precompute_frame_features(const uint8_t* upright_pixels,
                                                uint32_t upright_w,
                                                uint32_t upright_h,
                                                uint32_t channels,
                                                bool is_bgra,
                                                uint32_t exif_orientation,
                                                const std::vector<AiMaskSpec>& specs,
                                                Sam31FeaturePrecomputeResult& out,
                                                std::string& err) {
  out = Sam31FeaturePrecomputeResult{};
  err.clear();
  const double t_total0 = now_ms();
  if (!upright_pixels || upright_w == 0 || upright_h == 0 || (channels != 3 && channels != 4)) {
    err = "Invalid upright input image passed to Sam31MaskEngine";
    return false;
  }
  bool need_biref = false;
  for (const auto& s : specs) {
    if (!is_supported_ai_mode(s.mode)) {
      err = "[UNKNOWN_AI_MODE] Unsupported AI mask mode '" + s.mode + "'; supported modes: " + kSupportedAiModesList;
      return false;
    }
    if (mode_needs_birefnet(s.mode)) need_biref = true;
  }

  std::lock_guard<std::mutex> lk(impl_->mu);
  impl_->tm = Sam31Timings{};
  if (!impl_->image_encoder_path_ok(err)) return false;
  if (need_biref && !impl_->validate_birefnet_installed(err)) return false;

  const uint64_t fkey = hash_frame_u8(upright_pixels, upright_w, upright_h, channels, is_bgra);
  bool mem_hit = false;
  if (!impl_->ensure_frame_encoded_locked(upright_pixels, upright_w, upright_h, channels, is_bgra,
                                          exif_orientation, fkey, out.image_encoder_ms, mem_hit,
                                          out.fpn_disk_cache_hit, out.disk_load_ms, err)) {
    return false;
  }
  if (need_biref) {
    bool br_disk_hit = false;
    double br_disk_ms = 0.0;
    if (!impl_->ensure_birefnet_locked(upright_pixels, upright_w, upright_h, channels, is_bgra,
                                       exif_orientation, out.birefnet_ms, br_disk_hit,
                                       br_disk_ms, err)) {
      return false;
    }
    out.birefnet_disk_cache_hit = br_disk_hit;
    out.has_birefnet = true;
    if (br_disk_hit) out.disk_load_ms += br_disk_ms;
  }
  out.total_ms = now_ms() - t_total0;
  out.disk_reconstruct_ms = impl_->tm.disk_reconstruct_ms;
  s31_log_timings("precompute", "features", impl_->tm, out.image_encoder_ms, out.birefnet_ms,
                  out.disk_load_ms, 0.0, out.total_ms, 0, 0.0f,
                  s31_resident_mb(), s31_phys_footprint_mb());
  return true;
}

bool Sam31MaskEngine::prewarm_for_specs(const Sam31ModelPaths& paths, const std::vector<AiMaskSpec>& specs,
                                        std::string* err) {
  if (specs.empty()) return true;
  namespace fs = std::filesystem;
  std::error_code ec;
  auto require_model = [&](const std::string& path, const char* name) {
    ec.clear();
    if (!path.empty() && fs::exists(path, ec)) return true;
    if (err) *err = std::string("[MODEL_NOT_INSTALLED] Missing model: ") + name;
    return false;
  };
  if (!require_model(paths.image_encoder_mlmodelc, "SAM3.1_ImageEncoder_FP16")) return false;

  bool need_det = false;
  bool need_biref = false;
  bool need_text_enc = false;
  CachedText dummy_ct;
  Sam31TextSigCache prewarm_sig;

  for (const auto& s : specs) {
    if (!is_supported_ai_mode(s.mode)) continue;
    if (mode_needs_birefnet(s.mode)) need_biref = true;
    if (mode_needs_text_detector(s.mode)) {
      need_det = true;
      if (s.mode == "text") {
        bool blank = true;
        for (unsigned char c : s.prompt) {
          if (!std::isspace(c)) { blank = false; break; }
        }
        if (!blank && !try_load_cached_text_from_disk(paths, s.prompt, dummy_ct, &prewarm_sig)) {
          need_text_enc = true;
        }
      } else {
        for (const auto& p : fixed_prompts_for_mode(s.mode)) {
          if (!try_load_cached_text_from_disk(paths, p.first, dummy_ct, &prewarm_sig)) {
            need_text_enc = true;
            break;
          }
        }
      }
    }
  }

  if (need_det && !require_model(paths.detector_mlmodelc, "SAM3.1_Detector_FP16")) return false;
  if (need_biref && !require_model(paths.birefnet_v2_mlmodelc, "birefnet_v2_lite_1024_fp16")) return false;
  if (need_text_enc && !require_model(paths.text_encoder_mlmodelc, "SAM3.1_TextEncoder_FP16")) return false;
  std::mutex err_mu;
  std::string first_err;
  bool ok = true;
  auto* mu_ptr = &err_mu;
  auto* err_ptr = &first_err;
  auto* ok_ptr = &ok;

  // No CoreMlProcessLock on this thread: every worker's AiResidency::acquire()
  // takes it itself (it is a per-thread recursive mutex + one flock), so holding
  // it here while dispatch_group_wait() joins the workers would deadlock.
  @autoreleasepool {
    dispatch_group_t grp = dispatch_group_create();
    dispatch_queue_t q = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
    // Every prewarm load goes through the same residency controller the
    // inference path uses, so the model id, compute units and cache key match
    // exactly: a prewarmed model is a warm hit for the first photo.
    auto spawn_load = [&](const std::string& p, const char* model_id, const char* lbl) {
      std::string p_copy = p;
      dispatch_group_async(grp, q, ^{
        @autoreleasepool {
          std::string local_err;
          Sam31ModelLease lease;
          if (!acquire_sam31_model(p_copy, model_id, lbl, lease, local_err)) {
            std::lock_guard<std::mutex> lock(*mu_ptr);
            if (*ok_ptr) { *ok_ptr = false; *err_ptr = local_err; }
          }
        }
      });
    };
    spawn_load(paths.image_encoder_mlmodelc, "sam31_image_encoder", "SAM3.1_ImageEncoder_FP16");
    if (need_det) {
      spawn_load(paths.detector_mlmodelc, "sam31_detector", "SAM3.1_Detector_FP16");
    }
    if (need_biref) {
      spawn_load(paths.birefnet_v2_mlmodelc, "birefnet_v2", "birefnet_v2_lite_1024_fp16");
    }
    if (need_text_enc) {
      spawn_load(paths.text_encoder_mlmodelc, "sam31_text_encoder", "SAM3.1_TextEncoder_FP16");
    }
    dispatch_group_wait(grp, DISPATCH_TIME_FOREVER);
  }
  if (!ok && err) *err = first_err;
  return ok;
}

bool Sam31MaskEngine::compute_mask_upright_u8(const uint8_t* upright_pixels,
                                              uint32_t upright_w,
                                              uint32_t upright_h,
                                              uint32_t channels,
                                              bool is_bgra,
                                              uint32_t exif_orientation,
                                              uint32_t out_sensor_w,
                                              uint32_t out_sensor_h,
                                              const AiMaskSpec& spec,
                                              Sam31MaskResult& out,
                                              std::string& err,
                                              uint64_t frame_key,
                                              bool keep_upright_mask) {
  return compute_mask_internal(nil, upright_pixels, upright_w, upright_h, channels, is_bgra,
                               exif_orientation, out_sensor_w, out_sensor_h, spec,
                               nullptr, out, err, frame_key, keep_upright_mask);
}

bool Sam31MaskEngine::compute_mask_internal(id<MTLDevice> mtl_device,
                                            const uint8_t* upright_pixels,
                                            uint32_t upright_w,
                                            uint32_t upright_h,
                                            uint32_t channels,
                                            bool is_bgra,
                                            uint32_t exif_orientation,
                                            uint32_t out_sensor_w,
                                            uint32_t out_sensor_h,
                                            const AiMaskSpec& spec,
                                            id<MTLBuffer> __strong* out_mask_buf,
                                            Sam31MaskResult& out,
                                            std::string& err,
                                            uint64_t frame_key,
                                            bool keep_upright_mask) {
  out = Sam31MaskResult{};
  err.clear();
  const double t_total0 = now_ms();

  if (!upright_pixels || upright_w == 0 || upright_h == 0 || (channels != 3 && channels != 4)) {
    err = "Invalid upright input image passed to Sam31MaskEngine";
    return false;
  }
  if (!is_supported_ai_mode(spec.mode)) {
    err = "[UNKNOWN_AI_MODE] Unsupported AI mask mode '" + spec.mode +
          "'; supported modes: " + kSupportedAiModesList;
    return false;
  }
  if (spec.mode == "text") {
    bool blank = true;
    for (unsigned char c : spec.prompt) {
      if (!std::isspace(c)) { blank = false; break; }
    }
    if (blank) {
      err = "[MISSING_AI_PROMPT] AI mask mode 'text' requires a non-empty string 'prompt'";
      return false;
    }
  }
  if (spec.mode == "exemplar") {
    const bool box_ok = spec.has_box &&
                        spec.box[0] >= 0.0f && spec.box[1] >= 0.0f &&
                        spec.box[2] <= 1.0f && spec.box[3] <= 1.0f &&
                        spec.box[2] > spec.box[0] && spec.box[3] > spec.box[1];
    if (!box_ok) {
      err = "[MISSING_EXEMPLAR_BOX] AI mask mode 'exemplar' requires normalized box [x0,y0,x1,y1] with x1>x0, y1>y0";
      return false;
    }
  }

  std::lock_guard<std::mutex> lk(impl_->mu);
  impl_->tm = Sam31Timings{};
  // Fail loud on a missing bundle before any inference work. The resident
  // handles themselves are borrowed per inference call from AiResidency.
  if (!impl_->image_encoder_path_ok(err)) return false;
  if (mode_needs_text_detector(spec.mode) && !impl_->validate_text_detector_paths_locked(err)) return false;
  if (mode_needs_birefnet(spec.mode) && !impl_->validate_birefnet_installed(err)) return false;
  if (!impl_->ensure_metal(mtl_device, err)) return false;

  const uint64_t fkey = (frame_key != 0) ? frame_key
                                         : hash_frame_u8(upright_pixels, upright_w, upright_h, channels, is_bgra);

  bool fpn_disk_hit = false;
  double fpn_disk_ms = 0.0;
  if (!impl_->ensure_frame_encoded_locked(upright_pixels, upright_w, upright_h, channels, is_bgra,
                                          exif_orientation, fkey, out.image_encoder_ms,
                                          out.image_cache_hit, fpn_disk_hit, fpn_disk_ms, err)) {
    return false;
  }
  if (fpn_disk_hit) {
    out.disk_cache_hit = true;
    out.disk_load_ms += fpn_disk_ms;
  }

  // Determine working matte resolution (1024x1024 when BiRefNet is involved, 288x288 otherwise)
  uint32_t work_w = kSamMaskSize, work_h = kSamMaskSize;
  std::vector<float> work_mask;
  bool work_mask_on_gpu = false;

  double t_prompt0 = now_ms();
  bool biref_disk_hit = false;
  double biref_disk_ms = 0.0;
  auto ensure_biref = [&]() -> bool {
    biref_disk_hit = false;
    biref_disk_ms = 0.0;
    if (!impl_->ensure_birefnet_locked(upright_pixels, upright_w, upright_h, channels, is_bgra,
                                       exif_orientation, out.birefnet_ms, biref_disk_hit,
                                       biref_disk_ms, err)) {
      return false;
    }
    if (biref_disk_hit) {
      out.disk_cache_hit = true;
      out.birefnet_disk_cache_hit = true;
      out.disk_load_ms += biref_disk_ms;
    }
    return true;
  };
  auto union_prompts = [&](const std::vector<std::pair<std::string, float>>& prompts,
                           std::vector<float>& dst_288) -> bool {
    dst_288.assign(size_t(kSamMaskSize) * kSamMaskSize, 0.0f);
    for (const auto& [p, thr] : prompts) {
      std::vector<float> m;
      int32_t hits = 0;
      float msc = 0.0f;
      if (!impl_->run_sam_text_prompt_locked(p, thr, m, hits, msc, err)) return false;
      out.detection_count += hits;
      if (msc > out.max_score) out.max_score = msc;
      vDSP_vmax(dst_288.data(), 1, m.data(), 1, dst_288.data(), 1, dst_288.size());
    }
    return true;
  };

  if (spec.mode == "text") {
    if (!impl_->run_sam_text_prompt_locked(spec.prompt, 0.35f, work_mask, out.detection_count, out.max_score, err)) {
      return false;
    }
    // Check if primary threshold yielded 0 detections or very sparse (<0.5%) coverage
    // when secondary queries sit in [0.24..0.35) (e.g. glowing sheet music / subtle scarves).
    size_t pos_px = 0;
    for (float v : work_mask) if (v >= 0.5f) ++pos_px;
    const float cov_frac = float(pos_px) / float(std::max<size_t>(work_mask.size(), 1u));
    if ((out.detection_count == 0 || cov_frac < 0.005f) && out.max_score >= 0.24f) {
      if (!impl_->run_sam_text_prompt_locked(spec.prompt, 0.24f, work_mask, out.detection_count, out.max_score, err)) {
        return false;
      }
    }
  } else if (spec.mode == "subject" || spec.mode == "background") {
    if (!ensure_biref()) return false;
    t_prompt0 = now_ms();
    std::vector<float> sam_person;
    if (!union_prompts({{"person", 0.35f}}, sam_person)) return false;
    work_w = kBiRefSize;
    work_h = kBiRefSize;
    // HW: BiRefNet alpha + SAM person core union (smoothstep 0.55..0.85) on Metal.
    if (!impl_->gpu_subject_work_mask(sam_person, spec.mode == "background", err)) return false;
    work_mask_on_gpu = true;
  } else if (spec.mode == "sky") {
    if (!impl_->run_sam_text_prompt_locked("sky", 0.35f, work_mask, out.detection_count, out.max_score, err)) {
      return false;
    }
    if (out.detection_count == 0) {
      int32_t fb_hits = 0;
      float fb_score = 0.0f;
      std::vector<float> fb_mask;
      if (!impl_->run_sam_text_prompt_locked("clear sky", 0.26f, fb_mask, fb_hits, fb_score, err)) {
        return false;
      }
      if (fb_score > out.max_score) out.max_score = fb_score;
      if (fb_hits > 0) {
        work_mask = std::move(fb_mask);
        out.detection_count = fb_hits;
      }
    }
  } else if (spec.mode == "skin") {
    // Multi-prompt union catches faces, hands, and raised fingertips while avoiding
    // dark garment collars ("neck" previously bled onto jacket collars behind beards)
    // and winter gloves (which SAM detects under "hand" unless explicitly subtracted).
    std::vector<float> sam_skin, sam_garment, sam_glove;
    if (!union_prompts({{"face", 0.35f}, {"hand", 0.30f}, {"fingers", 0.32f}, {"skin", 0.42f}}, sam_skin)) {
      return false;
    }
    if (!union_prompts({{"coat", 0.42f}, {"jacket", 0.42f}, {"collar", 0.40f}}, sam_garment)) {
      return false;
    }
    if (!union_prompts({{"glove", 0.30f}}, sam_glove)) {
      return false;
    }
    work_mask.resize(sam_skin.size());
    for (size_t i = 0; i < work_mask.size(); ++i) {
      // Exclude garment collars (except strong skin) and gloved hands cleanly.
      const float g_excl = smoothstep_f(0.45f, 0.78f, sam_garment[i]) * (1.0f - smoothstep_f(0.70f, 0.90f, sam_skin[i]));
      const float glove_excl = smoothstep_f(0.28f, 0.58f, sam_glove[i]);
      work_mask[i] = sam_skin[i] * (1.0f - g_excl) * (1.0f - glove_excl);
    }
  } else if (spec.mode == "hair") {
    if (!ensure_biref()) return false;
    t_prompt0 = now_ms();
    std::vector<float> sam_hair, sam_headwear, sam_fg_excl;
    if (!union_prompts({{"hair", 0.34f}}, sam_hair)) return false;
    if (!union_prompts({{"beanie", 0.30f}, {"knit cap", 0.32f}, {"hat", 0.32f}, {"cap", 0.36f}, {"hood", 0.32f}}, sam_headwear)) return false;
    if (!union_prompts({{"face", 0.35f}, {"neck", 0.35f}, {"collar", 0.35f}, {"scarf", 0.35f}, {"coat", 0.35f}, {"jacket", 0.35f}}, sam_fg_excl)) return false;
    for (size_t i = 0; i < sam_hair.size(); ++i) {
      const float hw_excl = 1.0f - smoothstep_f(0.24f, 0.55f, sam_headwear[i]);
      const float fg_excl = smoothstep_f(0.35f, 0.68f, sam_fg_excl[i]) * (1.0f - smoothstep_f(0.62f, 0.88f, sam_hair[i]));
      sam_hair[i] = smoothstep_f(0.32f, 0.64f, sam_hair[i]) * hw_excl * (1.0f - fg_excl);
    }
    work_w = kBiRefSize;
    work_h = kBiRefSize;
    std::vector<float> sam_up(size_t(kBiRefSize) * kBiRefSize);
    resample_mask_bilinear_f32(sam_hair.data(), kSamMaskSize, kSamMaskSize, sam_up.data(), kBiRefSize, kBiRefSize);
    work_mask.resize(size_t(kBiRefSize) * kBiRefSize);
    for (size_t i = 0; i < work_mask.size(); ++i) {
      const float sh = sam_up[i];
      const float br = impl_->frame_cache.birefnet_1024[i];
      // Refine outer hair silhouette with BiRefNet v2 alpha while retaining dense crowd hair interiors.
      const float sil_gate = std::max(clamp01(br * 1.15f), smoothstep_f(0.65f, 0.90f, sh));
      work_mask[i] = sh * sil_gate;
    }
    build_rgb_guide_f32(upright_pixels, upright_w, upright_h, channels, is_bgra,
                        kBiRefSize, kBiRefSize,
                        impl_->scratch.gr, impl_->scratch.gg, impl_->scratch.gb);
    suppress_oof_non_biref_hair_silhouettes(
        impl_->scratch.gr, impl_->scratch.gg, impl_->scratch.gb,
        impl_->frame_cache.birefnet_1024, work_mask, impl_->scratch);
  } else if (spec.mode == "eyes") {
    if (!union_prompts({{"eye", 0.28f}}, work_mask)) return false;
  } else if (spec.mode == "teeth") {
    if (!union_prompts({{"teeth", 0.28f}}, work_mask)) return false;
  } else if (spec.mode == "clothes") {
    if (!ensure_biref()) return false;
    t_prompt0 = now_ms();
    std::vector<float> sam_clothes, sam_headwear, sam_person;
    if (!union_prompts({{"jacket", 0.35f}, {"coat", 0.35f}, {"shirt", 0.35f},
                        {"sweater", 0.35f}, {"dress", 0.35f}, {"pants", 0.35f}, {"scarf", 0.35f}}, sam_clothes)) {
      return false;
    }
    if (!union_prompts({{"beanie", 0.30f}, {"knit cap", 0.32f}, {"hat", 0.38f}, {"cap", 0.38f}}, sam_headwear)) return false;
    if (!union_prompts({{"person", 0.32f}}, sam_person)) return false;
    for (size_t i = 0; i < sam_clothes.size(); ++i) {
      const float hw_excl = 1.0f - smoothstep_f(0.32f, 0.65f, sam_headwear[i]);
      const float person_gate = smoothstep_f(0.20f, 0.55f, sam_person[i]);
      // Suppress sub-threshold logit tails (~0.15-0.25) so face/hair/hands stay 0.0.
      sam_clothes[i] = smoothstep_f(0.20f, 0.50f, sam_clothes[i]) * hw_excl * person_gate;
    }
    work_w = kBiRefSize;
    work_h = kBiRefSize;
    std::vector<float> sam_up(size_t(kBiRefSize) * kBiRefSize);
    resample_mask_bilinear_f32(sam_clothes.data(), kSamMaskSize, kSamMaskSize, sam_up.data(), kBiRefSize, kBiRefSize);
    work_mask.resize(size_t(kBiRefSize) * kBiRefSize);
    for (size_t i = 0; i < work_mask.size(); ++i) {
      const float sc = sam_up[i];
      const float br = impl_->frame_cache.birefnet_1024[i];
      const float sil_gate = std::max(clamp01(br * 1.15f), smoothstep_f(0.60f, 0.88f, sc));
      work_mask[i] = sc * sil_gate;
    }
  } else if (spec.mode == "exemplar") {
    if (!impl_->run_fpn_exemplar_locked(spec.box, work_mask, out.detection_count, out.max_score, err)) return false;
  } else if (spec.mode == "box") {
    float box[4] = {0.25f, 0.25f, 0.75f, 0.75f};
    if (spec.has_box) {
      for (int i = 0; i < 4; ++i) box[i] = clamp01(spec.box[i]);
    }
    if (!impl_->run_fpn_box_locked(box, work_mask, out.detection_count, out.max_score, err)) return false;
  } else if (spec.mode == "point") {
    if (!impl_->run_fpn_points_locked(spec.points, work_mask, out.detection_count, out.max_score, err)) return false;
  }
  out.prompt_ms = now_ms() - t_prompt0;
  // Broad architectural/surface continuity lift for text prompts covering >=12% of frame
  // so shadowed pilasters/seams inside detected walls stay solid while non-surface cutouts stay 0.0.
  if (work_w == kSamMaskSize && spec.mode == "text") {
    size_t pos35 = 0;
    for (float v : work_mask) if (v >= 0.35f) ++pos35;
    if (float(pos35) >= 0.12f * float(work_mask.size())) {
      for (float& v : work_mask) v = smoothstep_f(0.24f, 0.44f, v);
    }
  }

  // Determine exact target sensor dimensions & corresponding upright dimensions
  uint32_t sw = out_sensor_w;
  uint32_t sh = out_sensor_h;
  if (sw == 0 || sh == 0) {
    if (exif_orientation == 6u || exif_orientation == 8u) {
      sw = upright_h;
      sh = upright_w;
    } else {
      sw = upright_w;
      sh = upright_h;
    }
  }
  uint32_t target_uw = 0, target_uh = 0;
  sensor_dims_to_upright_dims(sw, sh, exif_orientation, target_uw, target_uh);
  if (sw == 0 || sh == 0 || target_uw == 0 || target_uh == 0) {
    err = "Invalid sensor/upright mask dimensions in Sam31MaskEngine";
    return false;
  }
  out.sensor_w = sw;
  out.sensor_h = sh;
  out.upright_w = target_uw;
  out.upright_h = target_uh;

  if (!impl_->ensure_metal(mtl_device, err)) return false;
  if (!impl_->postprocess_metal(spec, upright_pixels, upright_w, upright_h, channels, is_bgra,
                                work_w, work_h, work_mask, work_mask_on_gpu, exif_orientation,
                                sw, sh, target_uw, target_uh, out_mask_buf, out,
                                keep_upright_mask, err)) {
    return false;
  }

  out.backend = "coreml_sam31_birefnet_gpu";
  const Sam31Timings& tm = impl_->tm;
  out.disk_reconstruct_ms = tm.disk_reconstruct_ms;
  out.text_enc_ms = tm.text_disk_cache_ms + tm.text_live_ms;
  out.text_disk_cache_ms = tm.text_disk_cache_ms;
  out.text_live_ms = tm.text_live_ms;
  out.text_disk_cache_hit = tm.text_disk_cache_hit;
  out.text_mem_cache_hit = tm.text_mem_cache_hit;
  out.detector_ms = tm.detector_ms;
  out.decode_union_ms = tm.decode_union_ms;
  out.work_mask_ms = tm.work_mask_ms;
  out.work_mask_gpu = tm.work_mask_gpu;
  out.refine_resize_ms = tm.postprocess_ms;
  out.edge_band_ms = tm.edge_band_ms;
  out.refine_ms = tm.refine_ms;
  out.guide_build_ms = tm.guide_build_ms;
  out.coarse_blur_ms = tm.coarse_blur_ms;
  out.jbf_ms = tm.jbf_ms;
  out.guided_ms = tm.guided_ms;
  out.feather_ms = tm.feather_ms;
  out.resize_rotate_ms = tm.resize_rotate_ms;
  out.gpu_upload_ms = tm.gpu_upload_ms;
  out.metal_postprocess = tm.metal_postprocess;
  out.total_ms = now_ms() - t_total0;
  s31_log_timings("mask", spec.mode.c_str(), tm, out.image_encoder_ms, out.birefnet_ms,
                  out.disk_load_ms, out.prompt_ms, out.total_ms, out.detection_count,
                  out.max_score, s31_resident_mb(), s31_phys_footprint_mb());
  return true;
}

bool Sam31MaskEngine::compute_mask_metal_zero_copy(id<MTLDevice> device,
                                                   const uint8_t* upright_pixels,
                                                   uint32_t upright_w,
                                                   uint32_t upright_h,
                                                   uint32_t channels,
                                                   bool is_bgra,
                                                   uint32_t exif_orientation,
                                                   uint32_t out_sensor_w,
                                                   uint32_t out_sensor_h,
                                                   const AiMaskSpec& spec,
                                                   id<MTLBuffer> __strong& out_mask_buf,
                                                   Sam31MaskResult& out_meta,
                                                   std::string& err,
                                                   uint64_t frame_key) {
  out_mask_buf = nil;
  return compute_mask_internal(device, upright_pixels, upright_w, upright_h, channels, is_bgra,
                               exif_orientation, out_sensor_w, out_sensor_h, spec,
                               &out_mask_buf, out_meta, err, frame_key, false);
}

}  // namespace bt
