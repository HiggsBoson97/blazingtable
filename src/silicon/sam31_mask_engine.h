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

// Explicit model paths for the native CoreML SAM 3.1 + BiRefNet v2 mask engine.
// Phase 3 passes paths resolved by ModelManager; Island B stays standalone with
// zero dependency on `silicon/model_manager.h`.
struct Sam31ModelPaths {
  std::string models_root;                // root directory for [MODEL_NOT_INSTALLED] diagnostics
  std::string image_encoder_mlmodelc;     // SAM3.1_ImageEncoder_FP16.mlmodelc
  std::string text_encoder_mlmodelc;      // SAM3.1_TextEncoder_FP16.mlmodelc
  std::string detector_mlmodelc;          // SAM3.1_Detector_FP16.mlmodelc
  std::string geometry_encoder_mlmodelc;  // optional SAM3.1_GeometryEncoder_FP16.mlmodelc
  std::string bpe_vocab_gz;               // bpe_simple_vocab_16e6.txt.gz
  std::string birefnet_v2_mlmodelc;       // birefnet_v2_lite_1024_fp16.mlmodelc

  // Populates paths following the canonical v0.9.0 layout under `models_root`:
  //   <root>/sam31/{SAM3.1_ImageEncoder_FP16,SAM3.1_TextEncoder_FP16,SAM3.1_Detector_FP16}.mlmodelc
  //   <root>/sam31/bpe_simple_vocab_16e6.txt.gz
  //   <root>/birefnet_v2/birefnet_v2_lite_1024_fp16.mlmodelc
  static Sam31ModelPaths from_models_root(const std::string& models_root);
};

struct Sam31MaskResult {
  std::vector<float> sensor_mask;   // row-major [0..1], size = sensor_w * sensor_h
  std::vector<float> upright_mask;  // optional upright [0..1], size = upright_w * upright_h (populated if requested)
  uint32_t sensor_w = 0;
  uint32_t sensor_h = 0;
  uint32_t upright_w = 0;
  uint32_t upright_h = 0;
  std::string backend;              // e.g. "coreml_sam31_birefnet_gpu"
  double image_encoder_ms = 0.0;    // 0.0 on per-frame cache hit
  double birefnet_ms = 0.0;         // 0.0 on cache hit or unused
  double prompt_ms = 0.0;           // TextEncoder + Detector / FPN exemplar matching
  double total_ms = 0.0;
  bool image_cache_hit = false;
  bool disk_cache_hit = false;          // any feature (FPN or BiRefNet) served from .btcache
  bool birefnet_disk_cache_hit = false; // BiRefNet 1024x1024 matte served from .btcache
  double disk_load_ms = 0.0;            // total warm .btcache read + verify + unpack time
  int32_t detection_count = 0;
  float max_score = 0.0f;
  // ABI: additive sub-stage telemetry (appended, existing offsets unchanged).
  double disk_reconstruct_ms = 0.0;     // MLMultiArray rebuild after .btcache bytes load
  double text_enc_ms = 0.0;             // TextEncoder disk-cache lookup or live encode
  double text_disk_cache_ms = 0.0;      // disk text-cache lookup + unpack time
  double text_live_ms = 0.0;            // live TextEncoder acquire + inference + save
  bool text_disk_cache_hit = false;
  bool text_mem_cache_hit = false;
  double detector_ms = 0.0;             // CoreML Detector predictionFromFeatures time
  double decode_union_ms = 0.0;         // [1,200,288,288] FP16 logit sigmoid + union
  double work_mask_ms = 0.0;            // prompt-stage work matte construction (BiRefNet union)
  bool work_mask_gpu = false;
  double refine_resize_ms = 0.0;        // total postprocess (refine + feather + resize/rotate)
  double edge_band_ms = 0.0;            // 288^2 separable min/max edge band + active map
  double refine_ms = 0.0;               // refine block (coarse blur + JBF / guided filter)
  double guide_build_ms = 0.0;          // RGB guide downsample
  double coarse_blur_ms = 0.0;          // resample + coarse support blur
  double jbf_ms = 0.0;                  // joint bilateral band passes + gate
  double guided_ms = 0.0;               // RGB guided filter
  double feather_ms = 0.0;              // box feather
  double resize_rotate_ms = 0.0;        // invert/clamp + bilinear resize + EXIF rotate
  double gpu_upload_ms = 0.0;           // CPU->Unified-Memory buffer copies
  bool metal_postprocess = false;       // postprocess ran on Metal 4 FP32 kernels
};

struct Sam31FeaturePrecomputeResult {
  bool fpn_disk_cache_hit = false;
  bool birefnet_disk_cache_hit = false;
  bool has_birefnet = false;
  double image_encoder_ms = 0.0;
  double birefnet_ms = 0.0;
  double disk_load_ms = 0.0;
  double total_ms = 0.0;
  double disk_reconstruct_ms = 0.0;  // ABI: additive
};

// 100% native Apple Silicon CoreML (MLComputeUnitsCPUAndGPU) SAM 3.1 + BiRefNet v2
// semantic, open-vocabulary text, and visual exemplar/box/point mask engine.
// Zero Apple Vision, zero ONNX Runtime, zero Python runtime dependency.
class Sam31MaskEngine {
 public:
  explicit Sam31MaskEngine(Sam31ModelPaths paths);
  ~Sam31MaskEngine();

  Sam31MaskEngine(const Sam31MaskEngine&) = delete;
  Sam31MaskEngine& operator=(const Sam31MaskEngine&) = delete;

  // Validates required `.mlmodelc` bundles and CLIP BPE vocab on disk.
  // Fails loudly with exact `[MODEL_NOT_INSTALLED]` diagnostic if anything is missing.
  bool validate_installed(std::string& err) const;

  // Lazily loads CoreML models (`MLComputeUnitsCPUAndGPU`) and CLIP BPE vocab.
  // Fails loudly with `[MODEL_NOT_INSTALLED]` if any required artifact is missing.
  bool ensure_loaded(std::string& err);

  // Clears cached per-frame ImageEncoder / BiRefNet features.
  void clear_frame_cache();

  // Prewarm process-wide CoreML models needed for `specs` (strictly MLComputeUnitsCPUAndGPU).
  // Skips loading TextEncoder + BPE vocab when all prompts for `specs` hit the verified disk cache.
  static bool prewarm_for_specs(const Sam31ModelPaths& paths, const std::vector<AiMaskSpec>& specs,
                                std::string* err = nullptr);

  /// Pre-ingest feature cache warm-up: encodes (or loads from `.btcache/`) the SAM 3.1
  /// FPN tensors for an upright frame, plus the BiRefNet v2 matte when a spec needs it.
  bool precompute_frame_features(const uint8_t* upright_pixels,
                                 uint32_t upright_w,
                                 uint32_t upright_h,
                                 uint32_t channels,
                                 bool is_bgra,
                                 uint32_t exif_orientation,
                                 const std::vector<AiMaskSpec>& specs,
                                 Sam31FeaturePrecomputeResult& out,
                                 std::string& err);

  // Computes a float [0..1] matte from an upright 8-bit RGB/RGBA/BGRA image and outputs
  // the mask in exact sensor orientation (`out_sensor_w x out_sensor_h`) for EXIF 1/3/6/8.
  //   - `channels`: 3 (RGB) or 4 (RGBA if !is_bgra, BGRA if is_bgra).
  //   - `frame_key`: optional caller cache key (0 => auto content-hash of input image).
  //   - `out_sensor_w/h`: desired sensor-space output dimensions (0 => derived from upright dims + EXIF).
  //   - `keep_upright_mask`: if true, also populates `out.upright_mask`.
  bool compute_mask_upright_u8(const uint8_t* upright_pixels,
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
                               uint64_t frame_key = 0,
                               bool keep_upright_mask = false);

#ifdef __OBJC__
  // Zero-copy Metal overload: writes exact sensor-space float [0..1] matte into a
  // `MTLResourceStorageModeShared` buffer ready for Metal GPU mask composition.
  bool compute_mask_metal_zero_copy(id<MTLDevice> device,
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
                                    uint64_t frame_key = 0);
#endif

 private:
#ifdef __OBJC__
  bool compute_mask_internal(id<MTLDevice> mtl_device,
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
                             bool keep_upright_mask);
#endif
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace bt
