#pragma once

/// Blazingtable P28 Track B — portable compute-engine contract.
///
/// Pure C++20: no Apple, Metal, Foundation or Objective-C headers and no
/// `-ffast-math` assumptions, so one abstract surface serves the Apple Metal
/// engine (`src/metal/metal_engine.h`), a HIP backend (`src/hip/`) and every
/// CLI/Studio caller. Uniform ABI blocks stay in `src/gpu/gpu_uniforms_portable.h`.
///
/// ABI: engine inputs are forward-declared and passed by reference, so this header
/// compiles on its own (a probe that includes it alone proves the portability claim).

#include <cstdint>
#include <string>

namespace bt {

struct PipeState;
struct PipeStats;
struct RawImageInfo;
struct DecodeDiagnostic;
struct LoadedRaw;
struct ScopeMetrics;

/// The minimal engine surface every GPU backend must provide. Methods with a
/// default body are optional capability hooks: a backend that cannot provide the
/// feature reports it honestly through the capability flags instead of pretending.
class ComputeEngine {
 public:
  virtual ~ComputeEngine() = default;

  /// HW: backend identity for telemetry and honest diagnostics ("metal", "hip").
  virtual const char* backend_name() const noexcept { return "unknown"; }

  /// --- raw source loading (read-only) --------------------------------------
  virtual bool load_raw(const std::string& path, std::string& err) = 0;
  virtual void set_preloaded_raw(LoadedRaw&& raw) {}
  virtual const RawImageInfo& raw_info() const = 0;
  /// Typed decode telemetry of the last load_raw() call, valid on success and failure.
  virtual const DecodeDiagnostic& raw_diagnostic() const = 0;
  virtual bool has_raw() const = 0;

  /// --- render --------------------------------------------------------------
  /// Renders one frame; the backend never returns non-finite pixels silently.
  virtual bool process(const PipeState& state,
                       uint32_t viewport_w,
                       uint32_t viewport_h,
                       bool pack_16bit,
                       PipeStats& stats,
                       std::string& err) = 0;
  /// Replays the next render from the sensor/RAW stage.
  virtual void invalidate_demosaic_cache() {}

  /// --- export / readback ---------------------------------------------------
  virtual const void* output_pixels() const = 0;
  virtual uint32_t output_width() const = 0;
  virtual uint32_t output_height() const = 0;
  /// Linear HDR scene buffer of the last render (nullptr when the backend has none).
  virtual const float* linear_hdr_pixels() const { return nullptr; }
  /// HDR gain-map payload of the last render (nullptr when the backend has none).
  virtual const uint8_t* hdr_gainmap_pixels() const { return nullptr; }

  /// --- interactive present -------------------------------------------------
  virtual bool supports_drawable_present() const noexcept { return false; }
  /// Presents the rendered frame into a backend-native drawable handle (void* so
  /// no platform type leaks into the contract).
  virtual bool present_drawable(const PipeState& state,
                                void* native_drawable,
                                bool wait_for_completion,
                                PipeStats& stats,
                                std::string& err) {
    return false;
  }

  /// --- live scopes ---------------------------------------------------------
  virtual bool supports_gpu_scopes() const noexcept { return false; }
  virtual bool scope_metrics(ScopeMetrics& out) const { return false; }
  /// Zero-copy borrowed scope texture; kind 0=vectorscope 1=waveform 2=parade.
  virtual void* scope_texture(int32_t kind) const { return nullptr; }
  virtual bool copy_scopes_histogram(uint32_t out_hist1024[1024]) const { return false; }

  /// --- op families the backend can execute ---------------------------------
  virtual bool supports_lut3d() const noexcept { return false; }
  virtual bool supports_drawn_masks() const noexcept { return false; }
  virtual bool supports_ai_masks() const noexcept { return false; }
  virtual bool supports_retouch() const noexcept { return false; }

  /// --- hardware capability / telemetry -------------------------------------
  /// HW: zero-copy Unified Memory, i.e. host-visible pixels and uniform buffers
  /// need no staging copy. A backend without it must report false, never fake it.
  virtual bool supports_zero_copy_unified_memory() const noexcept { return false; }
  /// Telemetry: device identity string for honest workload/hardware reporting.
  virtual std::string device_summary() const { return {}; }
};

}  // namespace bt
