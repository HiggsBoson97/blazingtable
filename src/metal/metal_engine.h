#pragma once

#include "core/lut_loader.h"
#include "core/raw_loader.h"
#include "core/types.h"
#include "gpu/compute_engine.h"
#include "metal/gpu_uniforms.h"
#include "metal/shader_fuser.h"
#include "silicon/ane_engine.h"
#include "silicon/neural_denoise_sr.h"
#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#ifdef __OBJC__
#import <Metal/Metal.h>
#import <dispatch/dispatch.h>
#endif

namespace bt {

// WHY: P20 W2 audit High #8 — cache validity is a typed state machine, never a mutable bool
// WHY: beside a loose payload field. A slot is readable only while it holds the key and the
// WHY: upstream generation it was stored for.
enum class CacheState : uint8_t { Empty = 0, Valid = 1 };

template <typename Key>
struct CacheTag {
  CacheState state = CacheState::Empty;
  Key key{};
  uint64_t generation = 0;

  bool valid() const { return state == CacheState::Valid; }
  bool matches(const Key& k, uint64_t min_generation = 0) const {
    return state == CacheState::Valid && key == k && generation >= min_generation;
  }
  void invalidate() {
    state = CacheState::Empty;
    key = Key{};
    generation = 0;
  }
  void store(const Key& k, uint64_t gen) {
    key = k;
    generation = gen;
    state = CacheState::Valid;
  }
};

// WHY: the demosaic/RAW cache answers exactly one decode request, so the key is that request:
// WHY: an overridden WB, highlight mode or raw-denoise setting must replay the sensor stage.
struct DemosaicKey {
  float wb[3] = {0.0f, 0.0f, 0.0f};
  bool hl = false;
  bool raw_denoise = false;
  float raw_denoise_str = 0.0f;
  float raw_denoise_blend = 0.0f;
  bool operator==(const DemosaicKey& o) const {
    return wb[0] == o.wb[0] && wb[1] == o.wb[1] && wb[2] == o.wb[2] && hl == o.hl &&
           raw_denoise == o.raw_denoise && raw_denoise_str == o.raw_denoise_str &&
           raw_denoise_blend == o.raw_denoise_blend;
  }
};

// WHY: pending cache transaction — execute() records what it would commit while encoding and
// WHY: applies it only once the command buffer reports success (no false-valid caches).
struct CacheCommit {
  CacheTag<DemosaicKey> demosaic;
  CacheTag<uint64_t> spatial;
  CacheTag<uint64_t> te;
  CacheTag<uint64_t> mask_exp;
  CacheTag<uint64_t> mask_cb;
};

// WHY: P20 W2 audit Medium #11 — command-buffer lifecycle is an explicit phase FSM.
enum class CmdBufPhase : uint8_t { Empty = 0, Encoding = 1, Submitted = 2, Completed = 3, Failed = 4 };

// WHY: P33-1 — action bit (not a catalogue stage) carried in the fuser stage word for a pass
// WHY: that also fills the 1024-bin scope histogram; shader_fuser.mm compiles it into the
// WHY: fc_pack_scopes function constant (index 33). Sits beside STAGE_HAL_EXTRACT's bit 29 so
// WHY: the shared portable stage enum and its ABI stay untouched.
inline constexpr uint32_t STAGE_FUSED_SCOPES = 1u << 30u;

// Locate spatial_kernels.metallib across dev builds, Homebrew Cellar (../share/blazingtable),
// Blazingtable.app/Contents/Resources, and $BLAZINGTABLE_METALLIB.
std::string resolve_metallib_path(const std::string& explicit_hint = "");

#ifdef __OBJC__

// WHY: P20 W2 audit Medium #11 — the render context owns an explicit command-buffer FSM whose
// WHY: transitions are the only way to record work, submit, complete or fail a command buffer,
// WHY: so "has work to submit" and "sync failed" can never drift apart.
struct RenderCtx {
  id<MTLCommandBuffer> __strong cb = nil;
  id<MTLComputeCommandEncoder> __strong enc = nil;
  CmdBufPhase phase = CmdBufPhase::Empty;
  std::string sync_err;
  uint32_t full_w = 0, full_h = 0, work_w = 0, work_h = 0;
  uint32_t rp_l = 0, rp_t = 0, flip_mode = 0, fcu_aa_mode = 0;
  uint64_t sh = 0;
  // WHY: immutable render policy (state.enable_fusion); never a lifecycle flag.
  bool fusion_allowed = true;
  CacheCommit commit;
  PipeStats& stats;
  std::string& err;
  RenderCtx(PipeStats& s, std::string& e) : stats(s), err(e) {}

  // WHY: a fresh encoder on a fresh command buffer; a failed render stays failed.
  void begin_encoding() { if (phase != CmdBufPhase::Failed) phase = CmdBufPhase::Empty; }
  void mark_work_encoded() { if (phase != CmdBufPhase::Failed) phase = CmdBufPhase::Encoding; }
  void mark_submitted() { if (phase != CmdBufPhase::Failed) phase = CmdBufPhase::Submitted; }
  void mark_completed() { if (phase != CmdBufPhase::Failed) phase = CmdBufPhase::Completed; }
  void mark_failed(const std::string& msg) {
    if (phase == CmdBufPhase::Failed) return;
    phase = CmdBufPhase::Failed;
    sync_err = msg;
  }
  bool has_work() const { return phase == CmdBufPhase::Encoding; }
  bool failed() const { return phase == CmdBufPhase::Failed; }
};

class MetalEngine : public ComputeEngine {
 public:
  MetalEngine();
  ~MetalEngine();

  bool init(const std::string& metallib_path, std::string& err);
  bool init_shared(id<MTLDevice> dev, id<MTLCommandQueue> shared_q,
                   const std::string& metallib_path, std::string& err);

  id<MTLDevice> device() const { return device_; }
  id<MTLCommandQueue> queue() const { return queue_; }

  /// P28 Track B — portable `bt::ComputeEngine` surface. Each hook below is the
  /// exact Metal path the C API and Studio kernel already call, so existing
  /// callers keep working; the capability flags state what this backend really runs.
  const char* backend_name() const noexcept override { return "metal"; }
  bool supports_zero_copy_unified_memory() const noexcept override { return true; }
  bool supports_drawable_present() const noexcept override { return true; }
  bool supports_gpu_scopes() const noexcept override { return true; }
  bool supports_lut3d() const noexcept override { return true; }
  bool supports_drawn_masks() const noexcept override { return true; }
  bool supports_ai_masks() const noexcept override { return true; }
  bool supports_retouch() const noexcept override { return true; }
  std::string device_summary() const override;
  /// WHY: bridges the backend-neutral handle to the native MTLTexture drawable path.
  bool present_drawable(const PipeState& state, void* native_drawable, bool wait_for_completion,
                        PipeStats& stats, std::string& err) override {
    return render_to_drawable(state, (__bridge id<MTLTexture>)native_drawable, wait_for_completion,
                              stats, err);
  }

  bool load_raw(const std::string& path, std::string& err) override;
  void set_preloaded_raw(LoadedRaw&& raw) override;
  const RawImageInfo& raw_info() const override { return raw_.info; }
  // Typed decode telemetry (winning backend, compression tag, attempts) for the
  // last load_raw() call, valid on success AND on failure.
  const DecodeDiagnostic& raw_diagnostic() const override { return raw_.diag; }
  bool has_raw() const override { return raw_.raw_buffer != nil; }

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
               std::string& err) override;

  bool render_to_drawable(const PipeState& state,
                          id<MTLTexture> drawable_tex,
                          PipeStats& stats,
                          std::string& err);
  /// WHY: P21 Wave 2 — `wait_for_completion=false` commits an interactive drawable frame and
  /// WHY: returns without the host stall; CPU-readback callers (export, pixel tests) keep the
  /// WHY: synchronous 4-argument form above.
  bool render_to_drawable(const PipeState& state,
                          id<MTLTexture> drawable_tex,
                          bool wait_for_completion,
                          PipeStats& stats,
                          std::string& err);
  /// WHY: P21 Wave 2 — waits for the last non-waiting drawable frame, applies its cache commit
  /// WHY: and reports its GPU telemetry; safe to call when no frame is in flight. With nothing in
  /// WHY: flight it returns true, leaves out_stats untouched and reports *out_had_frame = false,
  /// WHY: so a caller can never mistake "no frame" for an honest zero NaN/Inf count.
  bool wait_for_drawable_completion(PipeStats* out_stats, std::string& err,
                                    bool* out_had_frame = nullptr);

  const void* output_pixels() const override;
  const float* linear_hdr_pixels() const override;
  const uint8_t* hdr_gainmap_pixels() const override;
  bool copy_scopes_histogram(uint32_t out_hist1024[1024]) const override;
  // P18 Track C — zero-copy borrowed live scope textures on this engine's MTLDevice.
  // kind: 0 = vectorscope (256x256), 1 = luma waveform (256x128), 2 = RGB parade (384x128).
  void* scope_texture(int32_t kind) const override;
  // Lightweight GPU-accumulated scope metrics of the most recent drawable render.
  bool scope_metrics(ScopeMetrics& out) const override;
  uint32_t output_width() const override { return cur_w_; }
  uint32_t output_height() const override { return cur_h_; }

  // Forces a full replay of the sensor/demosaic + spatial stages on the next render.
  void invalidate_demosaic_cache() override {
    if (async_drawable_slot_) {
      std::string drain_err;
      wait_for_drawable_completion(nullptr, drain_err);
    }
    invalidate_cache_state();
  }

  void set_raster_root_override(const std::string& root) { raster_root_override_ = root; }

 private:
  struct LoadedRaster {
    id<MTLBuffer> buf = nil;
    uint32_t w = 0;
    uint32_t h = 0;
    std::string path;
    std::string space;
    int32_t exif_orientation = 1;
    uint64_t file_size = 0;
  };

  struct LoadedLut3D {
    id<MTLTexture> tex = nil;
    float dom_min[3] = {0, 0, 0};
    float dom_max[3] = {1, 1, 1};
    std::string path;
  };

  bool execute(const PipeState& state,
               uint32_t viewport_w,
               uint32_t viewport_h,
               bool pack_16bit,
               id<MTLTexture> drawable_tex,
               id<MTLBuffer> custom_out_buf,
               void (^on_done)(const PipeStats&),
               PipeStats& stats,
               std::string& err,
               bool wait_for_completion = true);
  /// WHY: P21 Wave 2 — interactive drawable frames publish telemetry through this shared slot
  /// WHY: so the completion handler never touches `this`.
  struct AsyncDrawableSlot {
    CacheCommit pending{};
    uint64_t raw_generation = 0;
    uint32_t nan_count = 0;
    uint32_t inf_count = 0;
    uint32_t oog_pixels = 0;
    uint32_t total_pixels = 0;
    bool soft_proof_counters = false;
    double gpu_ms = 0.0;
    bool failed = false;
    std::string error;
  };
  bool apply_async_drawable_slot(PipeStats* out_stats, std::string& err);
  /// WHY: P22 R2 #10 — an in-flight interactive drawable frame was encoded against the current
  /// WHY: RAW buffers, so every RAW/cache swap drains it before the state is replaced.
  void drain_async_drawable_slot();
  dispatch_semaphore_t drawable_gate_ = nullptr;
  std::shared_ptr<AsyncDrawableSlot> async_drawable_slot_;
  bool ensure_buffers(uint32_t full_w, uint32_t full_h, uint32_t work_w, uint32_t work_h);
  void commit_cache_state(const CacheCommit& c);
  void invalidate_cache_state();
  bool ensure_rasters(const PipeState& state, std::string& err);
  bool ensure_lut3d(const Lut3DParams& p, std::string& err);
  // P18 Track C — live pro scopes (density buffers + scope textures) and ICC soft-proof LUT.
  bool ensure_scope_resources();
  bool ensure_softproof_lut(const SoftProofParams& sp, const ColorOutParams& co, bool soft_proof_active,
                            std::string& err);
  void encode_mask_f4(RenderCtx& ctx,
                      id<MTLBuffer> img_buf,
                      id<MTLBuffer> dst_mask_buf,
                      const ModuleMask& mask,
                      const CropParams& crop);
  // The pre-flip sensor frame (post-demosaic / RGB input) every AI mask shares:
  // ANE preview source + canonical `export_png` matte guide.
  id<MTLBuffer> ai_preview_sensor_frame() const {
    return raw_.info.is_rgb_input ? raw_.raw_buffer : buf_demosaic_f4_;
  }
  /// WHY: P30-1 — the ANE preview (1280 px snapshot + BGRA hand-off) depends only on the
  /// WHY: pre-flip sensor frame, so execute() builds it before the base spatial chain and the
  /// WHY: CoreML call then overlaps that chain on the GPU instead of waiting behind it.
  bool prepare_ai_mask_preview(RenderCtx& ctx,
                               id<MTLBuffer> img_buf,
                               const CropParams& crop,
                               const AShiftLensUniforms* geo_alu,
                               bool geo_has_warp,
                               uint32_t& out_pw,
                               uint32_t& out_ph,
                               id<MTLBuffer> __strong& out_bgra,
                               uint64_t& out_frame_key);
  bool compute_ai_mask_into_buf(RenderCtx& ctx,
                                id<MTLBuffer> img_buf,
                                const AiMaskSpec& spec,
                                float opacity,
                                bool invert_override,
                                const CropParams& crop,
                                const AShiftLensUniforms* geo_alu = nullptr,
                                bool geo_has_warp = false);
  bool encode_module_mask(RenderCtx& ctx,
                          const PipeState& state,
                          id<MTLBuffer> img_buf,
                          const ModuleMask& m,
                          const std::string& op_name,
                          int32_t inst,
                          id<MTLBuffer> dst_mask_buf,
                          bool& out_needs_mask);
  bool encode_cached_mask(RenderCtx& ctx,
                          const PipeState& state,
                          id<MTLBuffer> img_buf,
                          const ModuleMask& m,
                          const char* op_name,
                          int32_t priority,
                          uint64_t content_hash,
                          bool cache_slot,
                          id<MTLBuffer> cache_buf,
                          const CacheTag<uint64_t>& cache,
                          CacheTag<uint64_t>& commit,
                          id<MTLBuffer> __strong& out_mask_buf,
                          bool& out_needs_mask);
  void encode_toneequal_map(RenderCtx& ctx,
                            id<MTLBuffer> src,
                            float boost,
                            float black,
                            float smoothing);
  bool encode_pointwise_segment(RenderCtx& ctx,
                                uint32_t sbits,
                                uint32_t mbits,
                                const FusedPointwiseUniforms& fu,
                                id<MTLBuffer> __strong& cur,
                                id<MTLBuffer> __strong& nxt,
                                id<MTLBuffer> custom_dst,
                                id<MTLTexture> drawable_tex,
                                id<MTLBuffer> exp_mask,
                                id<MTLBuffer> cb_mask,
                                bool advance_after);
  bool encode_spatial_stages(RenderCtx& ctx, const PipeState& state, uint32_t span = 0u);
  // P18 Track A — retouch stage (runs inside encode_spatial_stages before the
  // spatial cache swap, so color scrubs never pay for it).
  bool encode_retouch_stage(RenderCtx& ctx, const PipeState& state,
                            id<MTLBuffer> __strong& cur, id<MTLBuffer> __strong& nxt);
  void resolve_colorout_mats(const PipeState& state,
                             bool allow_hdr_pq,
                             OutputColorSpace& ocs,
                             const float*& omat,
                             uint32_t& transfer_mode) const;
  // Rebuilds the camera -> Rec2020 matrix for the WB the render will actually
  // apply. On a DNG with two calibrations an overridden white balance must move
  // the matrix to the illuminant that override implies, not stay pinned at the
  // shot illuminant (a fixed matrix turns a tungsten frame into yellow-green
  // skin the moment the user nudges temperature).
  void update_active_color_matrix(const PipeState& state);
  void fill_colorin_stage(FusedPointwiseUniforms& u) const;
  void fill_exposure_stage(const ExposureParams& ep, bool has_mask, FusedPointwiseUniforms& u) const;
  void fill_toneequal_stage(const ToneEqualParams& te, FusedPointwiseUniforms& u) const;
  void fill_channelmixer_stage(const ChannelMixerRGBParams& cm, FusedPointwiseUniforms& u) const;
  void fill_colorequal_stage(const ColorEqualParams& ce, FusedPointwiseUniforms& u) const;
  void fill_colorbalancergb_stage(const ColorBalanceRGBParams& cb, bool has_mask, FusedPointwiseUniforms& u) const;

  // WHY: P20 Track B1 — register-resident multi-instance batch: N stacked exposure /
  // WHY: colorbalancergb instances execute in ONE full-frame dispatch on registers
  // WHY: (bit-identical to N sequential single-instance passes).
  bool encode_exposure_batch(RenderCtx& ctx,
                             const PipeState& state,
                             const std::vector<const ExposureParams*>& run,
                             const FusedPointwiseUniforms* colorin_u,
                             id<MTLBuffer> __strong& cur,
                             id<MTLBuffer> __strong& nxt);
  bool encode_colorbalancergb_batch(RenderCtx& ctx,
                                    const PipeState& state,
                                    const std::vector<const ColorBalanceRGBParams*>& run,
                                    id<MTLBuffer> __strong& cur,
                                    id<MTLBuffer> __strong& nxt);
  bool encode_pointwise_batch(RenderCtx& ctx,
                              id<MTLComputePipelineState> pso,
                              const std::vector<FusedPointwiseUniforms>& insts,
                              const std::vector<const ModuleMask*>& masks,
                              const CropParams& crop,
                              const FusedPointwiseUniforms* colorin_u,
                              id<MTLBuffer> __strong& cur,
                              id<MTLBuffer> __strong& nxt);
  uint32_t fill_creative_tail_stages(const PipeState& state, bool allow_tonemappers, FusedPointwiseUniforms& u) const;
  void fill_grain_dither_stage(const PipeState& state, bool pack_16bit, FusedPointwiseUniforms& u) const;
  void fill_colorout_stage(const PipeState& state, FusedPointwiseUniforms& u) const;

  // P18 Track B — Programmable Pro Color Engine: curves / colorslice /
  // skinuniformity join the fused pointwise pass as function-constant stages
  // (scene-referred, right before the view transform); the halation / bloom
  // quarter-resolution Gaussian pyramids run between the two fused segments.
  bool upload_pro_color_lut(const PipeState& state);
  bool prep_pro_color_stages(RenderCtx& ctx,
                             const PipeState& state,
                             id<MTLBuffer> img_buf,
                             FusedPointwiseUniforms& u,
                             uint32_t& sbits);
  void fill_halation_stage(const PipeState& state, bool has_mask, FusedPointwiseUniforms& u) const;
  bool encode_halation_pyramids(RenderCtx& ctx, const PipeState& state, id<MTLBuffer> img_buf);

  /// P19 Track B — Unlimited Multi-Instance Compiled Layer DAG execution: runs the
  /// ordered `state.layers` stack (including lut3d layers) and advances cur/nxt.
  bool encode_layer_dag(RenderCtx& ctx,
                        const PipeState& state,
                        id<MTLBuffer> __strong& cur,
                        id<MTLBuffer> __strong& nxt,
                        uint64_t content_hash);
  /// P19 Track B — single-dispatch finish: colorin + layer stack + creative tail +
  /// colorout pack16/pack8 in one full-resolution Metal FP32 pass.
  bool encode_layer_dag_finish(RenderCtx& ctx,
                               const PipeState& state,
                               const FusedPointwiseUniforms& fu,
                               uint32_t sbits,
                               bool pack_16bit,
                               id<MTLBuffer> target_out,
                               id<MTLBuffer> src_img);

  id<MTLDevice> device_ = nil;
  id<MTLCommandQueue> queue_ = nil;
  id<MTLLibrary> spatial_lib_ = nil;
  std::unique_ptr<ShaderGraphFuser> fuser_;
  std::unique_ptr<AneEngine> ane_;
  std::unique_ptr<NeuralDenoiseSrEngine> neural_;

  // Pure FP32 P0 Metal 4 Compute Pipelines
  id<MTLComputePipelineState> pso_rcd_f4_ = nil;
  id<MTLComputePipelineState> pso_xtrans_f4_ = nil;
  id<MTLComputePipelineState> pso_flip_crop_f4_ = nil;
  id<MTLComputePipelineState> pso_flip_transpose_f4_ = nil;
  id<MTLComputePipelineState> pso_mask_eval_f4_ = nil;
  id<MTLComputePipelineState> pso_mask_blur_sep_f4_ = nil;
  id<MTLComputePipelineState> pso_combine_ai_drawn_mask_ = nil;
  id<MTLComputePipelineState> pso_exposure_f4_ = nil;
  // WHY: P20 Track B1 — register-resident multi-instance batch pipelines
  id<MTLComputePipelineState> pso_exposure_multi_f4_ = nil;
  id<MTLComputePipelineState> pso_colorbalancergb_multi_f4_ = nil;
  id<MTLComputePipelineState> pso_te_ext_f4_ = nil;
  id<MTLComputePipelineState> pso_te_q4_h_ = nil;
  id<MTLComputePipelineState> pso_te_q4_v_ = nil;
  id<MTLComputePipelineState> pso_te_apply_f4_ = nil;
  id<MTLComputePipelineState> pso_denoise_f4_ = nil;
  id<MTLComputePipelineState> pso_diffuse_f4_ = nil;
  id<MTLComputePipelineState> pso_chmix_f4_ = nil;
  id<MTLComputePipelineState> pso_colorequal_f4_ = nil;
  id<MTLComputePipelineState> pso_pack16_f4_ = nil;
  id<MTLComputePipelineState> pso_pack8_f4_ = nil;
  id<MTLComputePipelineState> pso_blit_f4_ = nil;
  id<MTLComputePipelineState> pso_scopes_f4_ = nil;
  id<MTLComputePipelineState> pso_hdr_gainmap_f4_ = nil;

  // v0.9.0 Native Apple Silicon AI Mask Bridge Pipelines (SAM 3.1 + BiRefNet v2)
  id<MTLComputePipelineState> pso_ai_preview_bgra_ = nil;
  id<MTLComputePipelineState> pso_ai_mask_preview_sample_ = nil;
  // Photo-domain AI preview snapshot (pre-grade sensor frame, one per render).
  id<MTLBuffer> buf_ai_preview_f4_ = nil;
  id<MTLBuffer> buf_ai_preview_bgra_ = nil;
  uint32_t ai_preview_w_ = 0, ai_preview_h_ = 0;
  uint32_t ai_preview_bgra_w_ = 0, ai_preview_bgra_h_ = 0;
  float ai_preview_exposure_ = 1.0f;
  id<MTLComputePipelineState> pso_ai_mask_refine_ = nil;
  id<MTLComputePipelineState> pso_ai_mask_sensor_refine_ = nil;

  // v0.4.0 Complete Modern FP32 Spatial/Geo/LUT Compute Pipelines (5.7 parameter ABI)
  id<MTLComputePipelineState> pso_hotpixels_u16_ = nil;
  id<MTLComputePipelineState> pso_cacorrect_rgb_f4_ = nil;
  id<MTLComputePipelineState> pso_ashift_lens_f4_ = nil;
  id<MTLComputePipelineState> pso_lens_blur_h_f4_ = nil;
  id<MTLComputePipelineState> pso_lens_sharp_v_f4_ = nil;
  id<MTLComputePipelineState> pso_hazeremoval_f4_ = nil;
  id<MTLComputePipelineState> pso_lut3d_f4_ = nil;
  id<MTLComputePipelineState> pso_local_contrast_f4_ = nil;
  id<MTLComputePipelineState> pso_bilat_f4_ = nil;
  id<MTLComputePipelineState> pso_blurs_censor_f4_ = nil;
  id<MTLComputePipelineState> pso_borders_f4_ = nil;
  // P18 Track A — non-destructive retouch (heal / clone / PatchMatch remove)
  id<MTLComputePipelineState> pso_retouch_clone_f4_ = nil;
  id<MTLComputePipelineState> pso_retouch_heal_seed_f4_ = nil;
  id<MTLComputePipelineState> pso_retouch_heal_relax_f4_ = nil;
  id<MTLComputePipelineState> pso_retouch_heal_apply_f4_ = nil;
  id<MTLComputePipelineState> pso_retouch_pm_search_f4_ = nil;
  id<MTLComputePipelineState> pso_retouch_pm_apply_f4_ = nil;

  // P18 Track B — Programmable Pro Color Engine pipelines + unified-memory state
  id<MTLComputePipelineState> pso_hal_extract_q4_f4_ = nil;
  id<MTLComputePipelineState> pso_hal_blur_h_f4_ = nil;
  id<MTLComputePipelineState> pso_hal_blur_v_f4_ = nil;
  id<MTLComputePipelineState> pso_hal_composite_f4_ = nil;
  id<MTLBuffer> buf_pro_color_lut_f32_ = nil;   // 7 x 256 FP32 spline LUT (shared unified memory)
  id<MTLBuffer> buf_hal_q4_a_ = nil;            // halation pyramid (extract -> blur h -> blur v)
  id<MTLBuffer> buf_hal_q4_b_ = nil;            // bloom pyramid
  id<MTLBuffer> buf_hal_q4_c_ = nil;            // halation blur scratch
  id<MTLBuffer> buf_hal_q4_d_ = nil;            // bloom blur scratch
  uint32_t hal_q_w_ = 0, hal_q_h_ = 0;
  id<MTLBuffer> buf_mask_curves_f32_ = nil;     // lazy per-op mask slots (allocated only when used)
  id<MTLBuffer> buf_mask_slice_f32_ = nil;
  id<MTLBuffer> buf_mask_skin_f32_ = nil;
  // Bindings the fused pointwise kernel reads on buffers 9..15 (nil = dummy).
  id<MTLBuffer> pc_bind_lut_ = nil;
  id<MTLBuffer> pc_bind_mask_curves_ = nil;
  id<MTLBuffer> pc_bind_mask_slice_ = nil;
  id<MTLBuffer> pc_bind_mask_skin_ = nil;
  id<MTLBuffer> pc_bind_hal_q4_ = nil;
  id<MTLBuffer> pc_bind_bloom_q4_ = nil;
  id<MTLBuffer> pc_bind_mask_hal_ = nil;

  // P18 Track C — live GPU pro scopes + ICC soft-proof pipelines
  id<MTLComputePipelineState> pso_clear_pro_scopes_ = nil;
  id<MTLComputePipelineState> pso_compute_pro_scopes_ = nil;
  id<MTLComputePipelineState> pso_render_pro_scopes_ = nil;
  id<MTLComputePipelineState> pso_softproof_blit_ = nil;
  id<MTLComputePipelineState> pso_softproof_pack16_ = nil;
  id<MTLComputePipelineState> pso_softproof_pack8_ = nil;

  /// P19 Track B — compiled layer DAG pipeline + per-dispatch uniform buffers.
  id<MTLComputePipelineState> pso_layer_dag_f4_ = nil;
  id<MTLComputePipelineState> pso_layer_dag_finish_f4_ = nil;
  id<MTLBuffer> buf_layer_dag_layers_ = nil;
  id<MTLBuffer> buf_layer_dag_masks_ = nil;
  id<MTLBuffer> buf_layer_dag_shapes_ = nil;
  id<MTLBuffer> buf_layer_dag_verts_ = nil;
  id<MTLBuffer> buf_layer_dag_lut_ = nil;
  id<MTLBuffer> buf_layer_dag_shape_aux_ = nil;
  id<MTLTexture> tex_layer_dummy_ = nil;
  id<MTLBuffer> __strong buf_layer_dag_mask_slots_[8] = {nil, nil, nil, nil, nil, nil, nil, nil};

  LoadedRaw raw_;
  std::string raster_root_override_;
  std::unordered_map<int32_t, LoadedRaster> raster_cache_;
  LoadedLut3D lut3d_cache_;

  // Persistent zero-alloc FP32 GPU buffers
  uint32_t alloc_full_w_ = 0, alloc_full_h_ = 0;
  uint32_t alloc_work_w_ = 0, alloc_work_h_ = 0;
  uint32_t cur_w_ = 0, cur_h_ = 0;

  id<MTLBuffer> buf_raw_denoised_ = nil;
  id<MTLBuffer> buf_demosaic_f4_ = nil;
  id<MTLBuffer> buf_spatial_cache_f4_ = nil;  // DAG post-spatial FP32 cache (120 Hz 4K scrub!)
  id<MTLBuffer> buf_ping_f4_ = nil;
  id<MTLBuffer> buf_pong_f4_ = nil;
  id<MTLBuffer> buf_orig_f4_ = nil;
  id<MTLBuffer> buf_mask_f32_ = nil;          // Shared work-res float
  id<MTLBuffer> buf_mask_drawn_f32_ = nil;    // Scratch work-res float for AI + drawn/parametric/raster combination
  // Scratch buffer for the parametric-mask separable refinement
  // (blendop v14 feathering_radius / blur_radius). Lazily sized to work_w*work_h.
  id<MTLBuffer> buf_mask_scratch_a_f32_ = nil;
  id<MTLBuffer> buf_mask_exp_f32_ = nil;      // Cached exposure mask for fused path
  id<MTLBuffer> buf_mask_cb_f32_ = nil;       // Cached colorbalancergb mask for fused path
  id<MTLBuffer> buf_dummy_f32_ = nil;
  // P18 Track A — retouch spot array (working-space pixels) + patch scratch
  id<MTLBuffer> buf_retouch_spots_ = nil;
  id<MTLBuffer> buf_retouch_a_f4_ = nil;
  id<MTLBuffer> buf_retouch_b_f4_ = nil;
  // DNG 1.4 color profile GPU tables (ProPhoto 3D HSV LUTs + 257-knot ProfileToneCurve)
  id<MTLBuffer> buf_dng_hsm_f4_ = nil;
  id<MTLBuffer> buf_dng_look_f4_ = nil;
  id<MTLBuffer> buf_dng_tc_f32_ = nil;
  uint64_t dng_lut_generation_ = 0;
  float cached_dng_hsm_weight_ = -1.0f;
  bool dng_has_hsm_ = false;
  bool dng_has_look_ = false;
  bool dng_has_tc_ = false;
  id<MTLBuffer> buf_audit_ = nil;
  id<MTLBuffer> buf_scopes_hist_ = nil;

  // P18 Track C — live pro scope GPU density buffers, metrics and borrowed textures.
  id<MTLBuffer> buf_vs_density_ = nil;    // 256x256 uint
  id<MTLBuffer> buf_wf_density_ = nil;    // 256x128 uint
  id<MTLBuffer> buf_pd_density_ = nil;    // 384x128 uint
  id<MTLBuffer> buf_scope_metrics_ = nil; // 16 uints, unified memory (no pixel readback)
  id<MTLTexture> tex_scope_vs_ = nil;     // 256x256 RGBA8Unorm
  id<MTLTexture> tex_scope_wf_ = nil;     // 256x128 RGBA8Unorm
  id<MTLTexture> tex_scope_pd_ = nil;     // 384x128 RGBA8Unorm
  id<MTLTexture> tex_softproof_lut_ = nil;  // 33x33x33 RGBA32Float ColorSync 3D LUT
  std::string softproof_lut_key_;
  std::string softproof_profile_label_;
  bool softproof_lut_gamut_valid_ = false;
  bool scopes_rendered_ = false;
  // WHY: P33-1 — true only when the last render filled buf_scopes_hist_ (fused grade/pack or
  // WHY: the standalone compute_scopes_f4 reference), so a stale frame's bins are never served.
  bool scopes_hist_valid_ = false;
  id<MTLBuffer> buf_hdr_linear_f4_ = nil;
  id<MTLBuffer> buf_hdr_gainmap_u8_ = nil;
  id<MTLBuffer> buf_out_pack_ = nil;
  id<MTLBuffer> buf_sr_out_ = nil;
  id<MTLBuffer> buf_borders_f4_ = nil;

  // 1/4-res Tone Equalizer guided map
  uint32_t te_map_w_ = 0, te_map_h_ = 0;
  id<MTLBuffer> buf_te_q4_a_ = nil;
  id<MTLBuffer> buf_te_q4_b_ = nil;
  id<MTLTexture> tex_te_q4_ = nil;

  // Pooled mask shape/vertex MTLBuffers + scratch host vectors (zero alloc across scrub!)
  struct MaskBufferPool {
    std::vector<id<MTLBuffer>> shape_bufs;
    std::vector<id<MTLBuffer>> vert_bufs;
    std::vector<MaskShapeF32> scratch_shapes;
    std::vector<float> scratch_verts;
    size_t cursor = 0;
  };
  MaskBufferPool mask_pool_;

  // WHY: P20 Track B1 — pooled device buffers for the multi-instance batch kernels:
  // WHY: one slot per emitted batch per render, so dispatches still in flight in the
  // WHY: same command buffer never alias a uniform buffer.
  struct BatchSlot {
    id<MTLBuffer> inst_u = nil;    // count * sizeof(FusedPointwiseUniforms)
    id<MTLBuffer> masks = nil;     // count * sizeof(BatchMaskRef)
    id<MTLBuffer> shapes = nil;    // concatenated MaskShapeF32 runs
    id<MTLBuffer> vertices = nil;  // concatenated float2 vertices
    id<MTLBuffer> cin_u = nil;     // 1 x FusedPointwiseUniforms (pending colorin block)
    size_t inst_u_bytes = 0, masks_bytes = 0, shapes_bytes = 0, vertices_bytes = 0;
  };
  std::vector<BatchSlot> batch_pool_;
  size_t batch_pool_cursor_ = 0;
  BatchSlot* next_batch_slot();

  // Memoized CAT16 / AgX / Sigmoid / ColorOut uniform matrices across scrub frames
  struct MatrixMemo {
    bool agx_valid = false;
    bool agx_disable_primaries = false;
    int32_t agx_base_primaries = 0;
    float agx_key[14] = {};
    float agx_inset[9] = {};
    float agx_outset[9] = {};

    bool sig_valid = false;
    float sig_key[3] = {};
    float sig_inset[9] = {};
    float sig_outset[9] = {};

    bool chmix_valid = false;
    int32_t chmix_adapt = 0;
    float chmix_xy[2] = {};
    float chmix_in[9] = {};
    float chmix_out[9] = {};

    bool colorout_valid = false;
    int32_t colorout_key = -1;
    float colorout_ox[9] = {};
    float colorout_ix[9] = {};
  };
  mutable MatrixMemo matrix_memo_;

  // WHY: P20 W2 audit High #8 — each render cache is a CacheTag state machine keyed by what
  // WHY: it answered and gated on raw_generation_, so stale pixels can never read as valid.
  CacheTag<DemosaicKey> demosaic_cache_;
  CacheTag<uint64_t> spatial_cache_;
  CacheTag<uint64_t> te_cache_;
  CacheTag<uint64_t> mask_exp_cache_;
  CacheTag<uint64_t> mask_cb_cache_;
  CacheTag<uint64_t> ai_preview_cache_;
  CacheTag<uint64_t> ai_preview_bgra_cache_;
  CacheTag<uint64_t> pro_color_lut_cache_;
  uint64_t raw_generation_ = 0;
  // camera -> Rec2020 actually bound for this render (see update_active_color_matrix).
  float cam_to_rec2020_active_[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
};
#endif

}  // namespace bt
