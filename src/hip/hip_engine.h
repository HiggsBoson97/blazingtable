#pragma once

/// Blazingtable P28-B5a — HIP (ROCm) backend for the portable `bt::ComputeEngine`.
///
/// Pure C++20: zero Apple, Metal, Foundation, Objective-C or ROCm headers leak out
/// of this file, so a plain `.cpp` (CLI adapter, Studio kernel, test probe) can
/// include it and hold a `bt::HipEngine` behind the platform-neutral contract.
/// Every device buffer, stream and kernel launch lives behind an opaque Impl in
/// `src/hip/hip_engine.cpp`; the split translation units `hip_engine_*` only build
/// the uniform blocks the kernels consume, so uniform packing is shared and cannot
/// drift between stages.
///
/// Targets AMD `gfx1103` (Radeon 780M, RDNA3, wave32, 14 GiB UMA) on headless
/// Ubuntu. The engine runs the real ROCm/HIP kernels of `src/hip/*.hip` — it never
/// substitutes a host loop or a different algorithm for a missing kernel: an op it
/// cannot execute fails loud with `[HIP_OP_UNSUPPORTED]` instead of silently
/// producing a different picture.

#include "gpu/compute_engine.h"
#include "gpu/gpu_uniforms_portable.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>

namespace bt {

struct PipeState;
struct PipeStats;
struct RawImageInfo;
struct DecodeDiagnostic;
struct LoadedRaw;
struct ExposureParams;
struct ColorBalanceRGBParams;
struct ChannelMixerRGBParams;
struct ColorEqualParams;
struct ToneEqualParams;
struct AgXParams;
struct SigmoidParams;
struct FilmicRGBParams;
struct CropParams;
struct FlipParams;
struct DngColorProfile;

/// Engine-internal uniform builders. Declared here (rather than in a second header)
/// only because the P28-B5a ownership surface is exactly this header plus the
/// `hip_engine_*.cpp` splits; they are pure functions with no device state and are
/// not part of the public engine contract.
namespace hipd {

struct ColorOutPlan {
  float out_rgb_to_display[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
  float gamut_out[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
  float gamut_in[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
  uint32_t transfer_mode = 0;
  uint32_t flags = 0;
};

double available_ram_mb();
/// True when the headroom floor allows a heavy allocation. `floor_mb <= 0` disables
/// the guard (test-only); production always passes kDefaultRamFloorMb.
bool ram_headroom_ok(double floor_mb, double* out_available_mb = nullptr);

std::string format_device_summary(const char* device_name, const char* gcn_arch,
                                  uint32_t cu_count, uint64_t vram_mb, bool uma);

uint32_t resolve_effective_flip(const FlipParams& fp, const RawImageInfo& info);

ColorOutPlan plan_colorout(const PipeState& state, bool allow_hdr_pq);
ColorOutUniforms make_colorout_uniforms(const PipeState& state, uint32_t w, uint32_t h,
                                        bool allow_hdr_pq);

ExposureInstUniforms make_exposure_uniforms(uint32_t w, uint32_t h, const ExposureParams& ep,
                                           bool has_mask);
ColorBalanceRGBUniforms make_colorbalancergb_uniforms(uint32_t w, uint32_t h,
                                                      const ColorBalanceRGBParams& cb, bool has_mask);
Mat3Uniforms make_channelmixer_uniforms(uint32_t w, uint32_t h, const ChannelMixerRGBParams& cm,
                                        bool has_mask);
ColorEqualUniforms make_colorequal_uniforms(uint32_t w, uint32_t h, const ColorEqualParams& ce,
                                            bool has_mask);
ToneEqApplyF32Uniforms make_toneequal_apply_uniforms(uint32_t w, uint32_t h,
                                                     const ToneEqualParams& te, bool has_mask,
                                                     float opacity);
AgXUniforms make_agx_uniforms(uint32_t w, uint32_t h, const AgXParams& p);
SigmoidUniforms make_sigmoid_uniforms(uint32_t w, uint32_t h, const SigmoidParams& p);
FilmicUniforms make_filmicrgb_uniforms(uint32_t w, uint32_t h, const FilmicRGBParams& p);

// ABI: P30-3 — the fused pointwise segment's per-stage uniform fillers. They mirror
// ABI: MetalEngine::fill_*_stage field for field, so the HIP fused pass packs the same
// ABI: FusedPointwiseUniforms and FusedStageBits as the Metal shader fuser and the two
// ABI: SoCs stay inside dE2000 p99 <= 0.05.
void fill_colorin_stage(const float cam_to_rec2020[9], const DngColorProfile& prof,
                        bool has_hsm, bool has_look, bool has_tc, bool is_rgb_input,
                        FusedPointwiseUniforms& u);
void fill_exposure_stage(const ExposureParams& ep, bool has_mask, FusedPointwiseUniforms& u);
void fill_toneequal_stage(const ToneEqualParams& te, FusedPointwiseUniforms& u);
void fill_channelmixer_stage(const ChannelMixerRGBParams& cm, FusedPointwiseUniforms& u);
void fill_colorequal_stage(const ColorEqualParams& ce, FusedPointwiseUniforms& u);
void fill_colorbalancergb_stage(const ColorBalanceRGBParams& cb, bool has_mask,
                                FusedPointwiseUniforms& u);
uint32_t fill_view_tail_stages(const PipeState& state, bool allow_tonemappers,
                               FusedPointwiseUniforms& u);
void fill_grain_dither_stage(const PipeState& state, bool pack_16bit,
                             FusedPointwiseUniforms& u);
// WHY: allow_hdr_pq must match the plan make_colorout_uniforms() builds for the STANDALONE
// WHY: pack kernel, so a fused colorout stage produces the same pixels and the same scope
// WHY: bins as the unfused pair on every output mode, HDR included.
void fill_colorout_stage(const PipeState& state, FusedPointwiseUniforms& u, bool allow_hdr_pq);

FlipCropUniforms make_flipcrop_uniforms(uint32_t src_w, uint32_t src_h, uint32_t dst_w,
                                        uint32_t dst_h, uint32_t flip_mode, uint32_t aa_mode,
                                        const CropParams& crop);
LocalContrastUniforms make_local_contrast_uniforms(uint32_t w, uint32_t h, uint32_t mode,
                                                   uint32_t radius, float f0, float f1, float f2,
                                                   float f3);
GrainDitherUniforms make_grain_dither_uniforms(const PipeState& state, uint32_t w, uint32_t h,
                                               bool pack_16bit);
BordersUniforms make_borders_uniforms(const PipeState& state, uint32_t w, uint32_t h,
                                      uint32_t* out_w, uint32_t* out_h);
bool build_ashift_lens_uniforms(const PipeState& state, const RawImageInfo& info, uint32_t work_w,
                                uint32_t work_h, AShiftLensUniforms& alu, bool& need_geo,
                                bool& identity_geo);

}  // namespace hipd

class HipEngine : public ComputeEngine {
 public:
  /// Production low-memory floor on the 14 GiB UMA host, where decide-engine.service
  /// (~3.2 GiB RSS) runs concurrently: heavy buffer allocation refuses to start below
  /// this much still-available RAM instead of letting the box swap or OOM.
  static constexpr double kDefaultRamFloorMb = 1536.0;

  HipEngine();
  ~HipEngine() override;
  HipEngine(const HipEngine&) = delete;
  HipEngine& operator=(const HipEngine&) = delete;

  /// Opens the default HIP device, queries its properties (name, gcnArchName, CU
  /// count, VRAM), creates the compute stream and the pinned readback surface.
  bool init(std::string& err);
  /// Same, selecting an explicit HIP device ordinal.
  bool init_device(int device_index, std::string& err);
  /// Releases every device buffer, the pinned readback surface and the stream.
  void shutdown();
  bool initialized() const;

  /// Testable low-memory guard override (MiB of RAM that must stay available before a
  /// heavy allocation). `<= 0` disables; the production default stays
  /// kDefaultRamFloorMb and is never weakened by any caller in the shipped CLI.
  void set_ram_floor_mb(double mb);
  double ram_floor_mb() const;

  /// --- bt::ComputeEngine ----------------------------------------------------
  const char* backend_name() const noexcept override { return "hip"; }

  bool load_raw(const std::string& path, std::string& err) override;
  void set_preloaded_raw(LoadedRaw&& raw) override;
  const RawImageInfo& raw_info() const override;
  const DecodeDiagnostic& raw_diagnostic() const override;
  bool has_raw() const override;

  bool process(const PipeState& state, uint32_t viewport_w, uint32_t viewport_h, bool pack_16bit,
               PipeStats& stats, std::string& err) override;
  void invalidate_demosaic_cache() override;

  const void* output_pixels() const override;
  uint32_t output_width() const override;
  uint32_t output_height() const override;
  const float* linear_hdr_pixels() const override;
  const uint8_t* hdr_gainmap_pixels() const override { return nullptr; }

  /// No native drawable on the headless ROCm host: the CLI reads pixels back instead
  /// of pretending to present.
  bool supports_drawable_present() const noexcept override { return false; }
  /// HW: the GPU scope surface this backend really runs is the 1024-bin R/G/B/luma
  /// HW: histogram the final colorout pack accumulates (the fused pointwise pack by
  /// HW: default, `compute_scopes_f4` on the --no-fusion and border paths), landed in
  /// HW: pinned host memory and read through copy_scopes_histogram.
  /// HW: The borrowed vectorscope/waveform/parade textures do not exist on a headless
  /// HW: host, so scope_texture() returns nullptr and scope_metrics() returns false.
  bool supports_gpu_scopes() const noexcept override { return true; }
  bool copy_scopes_histogram(uint32_t out_hist1024[1024]) const override;
  void* scope_texture(int32_t kind) const override;
  bool scope_metrics(ScopeMetrics& out) const override;

  bool supports_lut3d() const noexcept override { return true; }
  /// Drawn/parametric/raster/AI masks need the mask runtime that lands with the Linux
  /// mask engine; until it exists this backend reports the honest `false` and refuses a
  /// masked op loud instead of ignoring the mask.
  bool supports_drawn_masks() const noexcept override { return false; }
  bool supports_ai_masks() const noexcept override { return false; }
  bool supports_retouch() const noexcept override { return false; }
  /// True only when the readback surface really is pinned host-visible memory that the
  /// GPU writes in place (`hipHostMalloc`), not a staging copy pretended to be one.
  bool supports_zero_copy_unified_memory() const noexcept override;

  std::string device_summary() const override;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace bt
