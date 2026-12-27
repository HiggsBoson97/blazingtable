#pragma once

/// Private shared surface of the SAM 3.1 + BiRefNet v2 mask engine split:
///   sam31_tensor_utils.mm  — image/tensor preprocessing, guides, resize/normalization
///   sam31_cache_codec.mm   — text / FPN / BiRefNet cache (de)serialization
///   sam31_models.mm        — model paths, validation and lease acquisition
///   sam31_mask_engine.mm   — Impl inference orchestration + Metal postprocess facade
///   src/metal/sam31_postprocess_fp32.metal — precompiled Metal 4 FP32 postprocess kernels
/// Dependencies point one way: orchestration -> leaves. Nothing here changes the
/// CoreML contract (strictly MLComputeUnitsCPUAndGPU, SAM3.1 + BiRefNet v2 only).

#include "silicon/ai_residency.h"
#include "silicon/clip_bpe_tokenizer.h"
#include "silicon/feature_cache.h"
#include "silicon/sam31_mask_engine.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#import <CoreML/CoreML.h>
#import <CoreVideo/CoreVideo.h>

namespace bt {
namespace sam31_detail {

constexpr uint32_t kSamImgSize = 1008u;
constexpr uint32_t kSamMaskSize = 288u;
constexpr uint32_t kSamFpn1Size = 144u;
constexpr uint32_t kSamFpn2Size = 72u;
constexpr uint32_t kSamFpnC = 256u;
constexpr uint32_t kSamNumQueries = 200u;
constexpr uint32_t kBiRefSize = 1024u;

inline float clamp01(float v) {
  if (!(v == v)) return 0.0f;  // NaN guard
  return v < 0.0f ? 0.0f : (v > 1.0f ? 1.0f : v);
}

inline float smoothstep_f(float e0, float e1, float x) {
  const float denom = e1 - e0;
  if (denom <= 1e-7f) return x >= e1 ? 1.0f : 0.0f;
  const float t = clamp01((x - e0) / denom);
  return t * t * (3.0f - 2.0f * t);
}

inline float fast_sigmoid(float x) {
  const float c = std::clamp(x, -20.0f, 20.0f);
  return 1.0f / (1.0f + std::exp(-c));
}

/// Sub-stage timings of one mask computation (ms), filled under the engine lock.
struct Sam31Timings {
  double disk_reconstruct_ms = 0.0;
  /// True when the frame's FPN container came back from the disk cache as a zero-copy
  /// `mmap` view instead of an owned decode.
  bool fpn_disk_mapped = false;
  double text_disk_cache_ms = 0.0;
  double text_live_ms = 0.0;
  bool text_disk_cache_hit = false;
  bool text_mem_cache_hit = false;
  double detector_ms = 0.0;
  double decode_union_ms = 0.0;
  double work_mask_ms = 0.0;
  bool work_mask_gpu = false;
  double edge_band_ms = 0.0;
  double refine_ms = 0.0;
  double guide_build_ms = 0.0;
  double coarse_blur_ms = 0.0;
  double jbf_ms = 0.0;
  double guided_ms = 0.0;
  double gate_ms = 0.0;
  double feather_ms = 0.0;
  double resize_rotate_ms = 0.0;
  double gpu_upload_ms = 0.0;
  double postprocess_ms = 0.0;
  double metal_prepare_ms = 0.0;
  bool metal_postprocess = false;
};

/// Cached digest of the TextEncoder bundle + BPE vocab; invalidated by path change.
struct Sam31TextSigCache {
  std::string text_encoder_path;
  std::string bpe_vocab_path;
  uint64_t hi = 0;
  uint64_t lo = 0;
  bool valid = false;
};

struct PostProcScratch {
  std::vector<float> tmp;
  std::vector<float> ar, ag;
  std::vector<float> gr, gg, gb;
  std::vector<float> sig_neg;
  std::vector<float> sig_exp;
  std::vector<uint8_t> vis;
  std::vector<size_t> comp;
  std::vector<float> grads;
};

struct CachedText {
  MLMultiArray* features = nil;  // [32, 1, 256] fp16
  MLMultiArray* mask = nil;      // [1, 32] fp16
};

struct CachedPromptQuery {
  uint32_t q = 0;
  float score = 0.0f;
  std::vector<__fp16> raw_f16;
  std::vector<float> raw_f32;
};

struct CachedPromptResult {
  float min_cached_thresh = 0.20f;
  float max_score = 0.0f;
  std::vector<CachedPromptQuery> queries;
};

struct CachedFrame {
  bool valid = false;
  uint64_t frame_key = 0;
  uint32_t upright_w = 0;
  uint32_t upright_h = 0;
  MLMultiArray* fpn0 = nil;
  MLMultiArray* fpn1 = nil;
  MLMultiArray* fpn2 = nil;
  MLMultiArray* vis_pos = nil;

  bool has_birefnet = false;
  std::vector<float> birefnet_1024;

  bool has_fpn_norm = false;
  std::vector<float> fpn0_norm_hwc;  // [288*288, 256]
  std::vector<float> fpn1_norm_hwc;  // [144*144, 256]
  std::vector<float> fpn2_norm_hwc;  // [72*72, 256] semantic level

  std::unordered_map<std::string, CachedPromptResult> prompt_cache;
};

/// SAM 3.1 + BiRefNet model handles are owned by the ONE Warm-AI Residency
/// Controller (`silicon/ai_residency.h`): strictly MLComputeUnitsCPUAndGPU,
/// bounded by the Unified-Memory budget, paged out by LRU/idle policy. Every
/// inference call borrows a lease so an in-flight model is never evicted.
/// NEVER MLComputeUnitsAll (macOS 26.5 E5RT ANE compiler stalls >90s on ViT/BiRefNet).
struct Sam31ModelLease {
  AiModelLease residency;
  MLModel* __strong model = nil;
  explicit operator bool() const { return model != nil; }
  void release() {
    residency.reset();
    model = nil;
  }
};

/// Non-owning view of one validated record inside a `BTFTNS1` payload. `data` points
/// straight at the payload bytes (16 KiB page-aligned for a mapped entry), so the
/// owning `FeatureCache::MappedEntry` must outlive every use of the view.
struct CachedTensorRecordView {
  std::string name;
  uint32_t rank = 0;
  uint32_t dims[8]{};
  int32_t dtype = 0;
  const uint8_t* data = nullptr;
  size_t byte_len = 0;
};

/// --- sam31_tensor_utils.mm ---
void vectorized_fast_sigmoid_inplace(float* data, size_t n, std::vector<float>& scratch_neg, std::vector<float>& scratch_exp);
uint64_t hash_frame_u8(const uint8_t* px, uint32_t w, uint32_t h, uint32_t channels, bool is_bgra);
void box_blur_f32(const float* src, float* dst, uint32_t w, uint32_t h, int radius, std::vector<float>& tmp);
void build_rgb_guide_f32(const uint8_t* px, uint32_t src_w, uint32_t src_h, uint32_t channels, bool is_bgra,
                         uint32_t dst_w, uint32_t dst_h, std::vector<float>& out_r, std::vector<float>& out_g,
                         std::vector<float>& out_b);
void suppress_oof_non_biref_hair_silhouettes(const std::vector<float>& gr, const std::vector<float>& gg,
                                             const std::vector<float>& gb, const std::vector<float>& biref_1024,
                                             std::vector<float>& mask_1024, PostProcScratch& sc);
MLMultiArray* make_sam31_image_array(const uint8_t* px, uint32_t src_w, uint32_t src_h, uint32_t channels,
                                     bool is_bgra, std::string& err);
CVPixelBufferRef make_birefnet_pixelbuffer(const uint8_t* px, uint32_t src_w, uint32_t src_h, uint32_t channels,
                            bool is_bgra, std::string& err);
MLMultiArray* cast_text_mask_to_fp16(MLMultiArray* src, std::string& err);
bool unpack_fpn_l2norm_hwc(MLMultiArray* arr, uint32_t H, uint32_t W, std::vector<float>& out_hwc, std::string& err);
void l2_normalize_256(float proto[kSamFpnC]);
void pool_box_prototype(const std::vector<float>& hwc, uint32_t H, uint32_t W, const float box[4],
                        float out_proto[kSamFpnC]);
void pool_point_prototype(const std::vector<float>& hwc, uint32_t H, uint32_t W, float px, float py, int radius,
                          float out_proto[kSamFpnC]);
void compute_cosine_map(const std::vector<float>& hwc, uint32_t H, uint32_t W, const float proto[kSamFpnC],
                        std::vector<float>& out_sim);

/// --- sam31_cache_codec.mm ---
void compute_text_encoder_sig_digest(const Sam31ModelPaths& paths, uint64_t& out_hi, uint64_t& out_lo);
void ensure_text_encoder_sig(const Sam31ModelPaths& paths, Sam31TextSigCache& cache,
                             uint64_t& out_hi, uint64_t& out_lo);
std::string compute_feature_encoder_version(const std::string& mlmodelc_path, const char* tag);
bool serialize_tensor_records(const std::vector<std::pair<std::string, MLMultiArray*>>& tensors,
                              std::vector<uint8_t>& out);
/// Parses one `BTFTNS1` payload into checked record views without copying a byte of
/// tensor data; a bad magic, unknown dtype, shape/byte_len mismatch or record data that
/// is not aligned to its element size fails closed.
bool parse_tensor_record_views(const uint8_t* payload, size_t payload_len,
                               std::vector<CachedTensorRecordView>& recs);
/// Wraps one record view in a non-owning `MLMultiArray`: `owner` backs the pointer and
/// is released by the array's deallocator, so the mapped or owned payload outlives
/// every read of the array and is unmapped the moment the array is deallocated.
MLMultiArray* multiarray_from_record_view(const CachedTensorRecordView& rec,
                                          std::shared_ptr<MappedEntry> owner);
bool apply_birefnet_mask_array(MLMultiArray* mask_arr, std::vector<float>& out_1024, PostProcScratch& scratch,
                               std::string& err);
bool try_load_cached_text_from_disk(const Sam31ModelPaths& paths, const std::string& prompt, CachedText& out_ct,
                                    Sam31TextSigCache* sig_cache = nullptr);
void save_cached_text_to_disk(const Sam31ModelPaths& paths, const std::string& prompt, MLMultiArray* tf,
                              MLMultiArray* tm_fp16, Sam31TextSigCache* sig_cache = nullptr);
const std::vector<std::pair<std::string, float>>& fixed_prompts_for_mode(const std::string& mode);

/// --- sam31_models.mm ---
std::string model_not_installed_error(const std::string& model_id, const std::string& task,
                                      const std::string& models_dir);
bool mode_needs_birefnet(const std::string& mode);
bool mode_needs_text_detector(const std::string& mode);
bool acquire_sam31_model(const std::string& path, const std::string& model_id, const char* label,
                         Sam31ModelLease& lease, std::string& err);
bool validate_sam31_installed(const Sam31ModelPaths& paths, std::string& err);
bool validate_birefnet_installed(const Sam31ModelPaths& paths, std::string& err);
bool validate_installed(const Sam31ModelPaths& paths, std::string& err);
bool image_encoder_path_ok(const Sam31ModelPaths& paths, std::string& err);
bool validate_text_detector_paths(const Sam31ModelPaths& paths, std::string& err);
bool acquire_image_encoder(const Sam31ModelPaths& paths, std::string& err, Sam31ModelLease& lease);
bool acquire_detector(const Sam31ModelPaths& paths, std::string& err, Sam31ModelLease& lease);
bool acquire_text_encoder(const Sam31ModelPaths& paths, ClipBpeTokenizer& tokenizer, std::string& err,
                          Sam31ModelLease& lease);
bool acquire_birefnet(const Sam31ModelPaths& paths, std::string& err, Sam31ModelLease& lease);
bool prewarm_models(const Sam31ModelPaths& paths, ClipBpeTokenizer& tokenizer, std::string& err);

}  // namespace sam31_detail
}  // namespace bt
