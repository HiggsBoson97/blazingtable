/// Blazingtable P28-B5a — HIP (ROCm) runtime for the portable `bt::ComputeEngine`.
///
/// Drives the 86 compiled ROCm/HIP kernels of `src/hip/*.hip` (`bt_hip_p0`,
/// `bt_hip_core`, `bt_hip_aux`) on AMD `gfx1103` (Radeon 780M, RDNA3, wave32,
/// 14 GiB UMA) in the same logical stage order and with the same uniform packing as
/// `MetalEngine` (`src/metal/metal_engine*.mm`), so the two SoCs stay inside
/// dE2000 p99 <= 0.05.
///
/// Scope, honestly stated: this engine runs the fused pointwise segment (one dispatch
/// per contiguous run of pointwise / colour / tone / exposure / view / pack stages) and
/// the per-stage kernels around it; the mask runtime, retouch and every CoreML/ANE
/// stage are absent, and an op that needs one of them fails loud with
/// `[HIP_OP_UNSUPPORTED]` instead of silently producing a different picture.
/// The capability flags of `bt::ComputeEngine` report exactly what runs.
///
/// Numerics: every host TU is compiled `-fno-fast-math -ffp-contract=off` and every
/// kernel TU `-O3 -fno-fast-math -ffp-contract=off`, so `std::isfinite` guards and
/// the GPU NaN/Inf audit really execute.

#include "hip/hip_engine.h"

#include "hip/hip_kernels.h"

#include "core/types.h"

#include "core/dng_color.h"
#include "core/lut_loader.h"
#include "core/raw_loader.h"
#include "core/time_util.h"
#include "platform/platform_compat.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

namespace bt {
namespace {

/// Engine-internal hard caps. The spatial kernels tile their neighbourhood inside
/// on-chip SRAM (16x16 / 16x8 thread groups) instead of asking for full-frame scratch,
/// so the engine allocates exactly this fixed set of buffers per render: two working
/// float4 planes, the full-resolution demosaic plane, one geometry scratch and the
/// quarter-resolution ToneEqualizer chain.
constexpr size_t kMiB = 1024u * 1024u;
constexpr size_t kMaxScratchBytes = size_t(3) * 1024u * kMiB;

bool mask_any_active(const ModuleMask& m) {
  if (m.ai.enabled) return true;
  if (!m.enabled) return false;
  if (!m.shapes.empty() || m.parametric.enabled) return true;
  if (m.has_blend && ((m.blend.mask_mode & 0x0Eu) != 0u)) return true;
  if (m.blend.feathering_radius > 0.0f || m.blend.blur_radius > 0.0f) return true;
  if (m.has_blend && m.blend.opacity < 99.99f) return true;
  return false;
}

// WHY: an op the HIP backend cannot execute must never be dropped on the floor: the
// WHY: render refuses with the op name and the reason instead of returning a picture
// WHY: that silently differs from the Metal reference.
bool unsupported_op(const PipeState& state, std::string& reason) {
  auto no = [&reason](const char* what, const char* why) {
    reason = std::string("[HIP_OP_UNSUPPORTED] ") + what + ": " + why;
    return false;
  };
  if (state.export_masks) return no("mask export", "the HIP backend has no mask runtime");
  if (state.ane.enabled || state.ane.mask.enabled || state.ane.ai_subject_mask ||
      state.ane.raw_denoise.enabled || state.ane.rgb_denoise.enabled || state.ane.upscale.enabled) {
    return no("AI stages (SAM 3.1 / BiRefNet v2 / Ansel / SCUNet / RealPLKSR)",
              "the Linux CoreML/mask runtime is out of P28-B5a scope");
  }
  if (state.soft_proof.enabled) return no("soft_proof", "ICC soft proof is macOS-only in P28");
  if (state.colorout.hdr_gainmap)
    return no("colorout.hdr_gainmap", "the ISO 21496-1 gain-map payload is not wired");
  if (state.colorout.clipping_zebras)
    return no("colorout.clipping_zebras", "zebras need the blit colorout path");
  if (state.retouch.enabled && !state.retouch.spots.empty())
    return no("retouch", "spot heal/clone/PatchMatch is not wired on the HIP backend");
  if (state.rawdenoise.enabled)
    return no("rawdenoise", "pre-demosaic denoise is not wired on the HIP backend");
  if (state.curves.enabled)
    return no("curves", "pro-color curves run only in the fused pointwise segment");
  if (state.colorslice.enabled)
    return no("colorslice", "pro-color slice runs only in the fused pointwise segment");
  if (state.skinuniformity.enabled)
    return no("skinuniformity", "skin uniformity runs only in the fused pointwise segment");
  if (state.halation.enabled)
    return no("halation", "the halation pyramid is not wired on the HIP backend");
  if (state.censorize.enabled) return no("censorize", "pixelation needs the mask runtime");
  if (state.diffuse.enabled)
    return no("diffuse", "the masked diffuse solver is not wired on the HIP backend");
  if (state.negadoctor.enabled) return no("negadoctor", "runs only in the fused pointwise segment");
  if (state.primaries.enabled) return no("primaries", "runs only in the fused pointwise segment");
  if (state.rgblevels.enabled) return no("rgblevels", "runs only in the fused pointwise segment");
  if (state.colorharmonizer.enabled)
    return no("colorharmonizer", "runs only in the fused pointwise segment");
  if (state.monochrome.enabled) return no("monochrome", "runs only in the fused pointwise segment");
  if (state.colorcontrast.enabled)
    return no("colorcontrast", "runs only in the fused pointwise segment");
  if (state.splittoning.enabled) return no("splittoning", "runs only in the fused pointwise segment");
  if (state.graduatednd.enabled) return no("graduatednd", "runs only in the fused pointwise segment");
  if (state.vignette.enabled) return no("vignette", "runs only in the fused pointwise segment");
  if (state.spektrafilm.enabled) return no("spektrafilm", "runs only in the fused pointwise segment");
  if (mask_any_active(state.exposure.mask)) return no("exposure mask", "the HIP backend has no mask runtime");
  if (mask_any_active(state.channelmixerrgb.mask))
    return no("channelmixerrgb mask", "the HIP backend has no mask runtime");
  if (mask_any_active(state.colorequal.mask))
    return no("colorequal mask", "the HIP backend has no mask runtime");
  if (mask_any_active(state.colorbalancergb.mask))
    return no("colorbalancergb mask", "the HIP backend has no mask runtime");
  if (mask_any_active(state.toneequal.mask))
    return no("toneequal mask", "the HIP backend has no mask runtime");
  if (mask_any_active(state.lut3d.mask)) return no("lut3d mask", "the HIP backend has no mask runtime");
  for (const auto& ep : state.exposure_instances)
    if (mask_any_active(ep.mask)) return no("exposure mask", "the HIP backend has no mask runtime");
  for (const auto& cb : state.colorbalancergb_instances)
    if (mask_any_active(cb.mask))
      return no("colorbalancergb mask", "the HIP backend has no mask runtime");
  for (const auto& te : state.toneequal_instances)
    if (mask_any_active(te.mask)) return no("toneequal mask", "the HIP backend has no mask runtime");
  for (const auto& l : state.layers) {
    if (!l.enabled) continue;
    if (layer_dag_mask_active(l.mask)) {
      reason = "[HIP_OP_UNSUPPORTED] layer '" + l.op + "' mask: the HIP backend has no mask runtime";
      return false;
    }
  }
  return true;
}

}  // namespace

struct HipEngine::Impl {
  /// One engine-owned allocation. `pinned` marks the host-visible (`hipHostMalloc`)
  /// zero-copy readback surface the GPU writes in place.
  struct Buf {
    void* ptr = nullptr;
    size_t bytes = 0;
    bool pinned = false;
  };

  bool ready = false;
  int device_index = 0;
  hipStream_t stream = nullptr;
  hipEvent_t ev_start = nullptr;
  hipEvent_t ev_stop = nullptr;

  /// P30-3 — SDMA async staging. `copy_stream` is a dedicated non-blocking stream that
  /// carries every host-to-device upload and the audit readback, so a transfer never
  /// serializes against the compute stream: an upload is ordered ahead of the kernels that
  /// read it by an event, and the compute stream keeps its pending work.
  hipStream_t copy_stream = nullptr;
  hipEvent_t ev_upload = nullptr;      // compute-stream drain point for a shared-table swap
  hipEvent_t ev_stage_a = nullptr;     // DMA done: staging buffer A is free again
  hipEvent_t ev_stage_b = nullptr;     // DMA done: staging buffer B is free again
  hipEvent_t ev_stage_tbl = nullptr;   // DMA done: table staging buffer is free again
  hipEvent_t ev_audit = nullptr;       // audit readback landed in pinned host memory
  bool stg_a_busy = false;
  bool stg_b_busy = false;
  bool stg_tbl_busy = false;
  Buf stage_a;    // pinned host staging half of the SDMA RAW double buffer
  Buf stage_b;    // pinned host staging half of the SDMA RAW double buffer
  Buf stage_tbl;  // pinned host staging for table / uniform-block uploads
  std::string device_name;
  std::string gcn_arch;
  uint32_t cu_count = 0;
  uint64_t vram_mb = 0;
  bool uma = false;
  bool pinned_ok = false;
  double ram_floor_mb = HipEngine::kDefaultRamFloorMb;

  LoadedRaw raw;
  uint64_t raw_generation = 0;

  Buf raw_dev;     // device copy of the sensor plane (u16 Bayer/X-Trans or float4 RGB)
  Buf demosaic;    // full_w x full_h float4
  Buf ping;        // work_w x work_h float4
  Buf pong;        // work_w x work_h float4
  Buf orig;        // work_w x work_h float4 (lens sharpness scratch)
  Buf borders;     // bordered/enlarged output float4 plane
  Buf raw_hot;     // raw_width x raw_height u16 (hot-pixel scratch)
  Buf te_a;        // quarter-res float map
  Buf te_b;        // quarter-res float map
  Buf te_v;        // quarter-res float4 map (toneequal_filter_q4_v output)
  Buf te_map;      // quarter-res float map fed to toneequal_apply_f4
  Buf dng_hsm;     // baked DNG HueSatMap (float4 per entry)
  Buf dng_look;    // baked DNG LookTable
  Buf dng_tc;      // baked DNG tone curve (257 floats)
  Buf lut;         // .cube 3D LUT (float4 per entry)
  Buf dag_layers;  // LayerGpuLayer[]
  Buf dag_masks;   // MaskEvalUniforms[]
  Buf dag_shapes;  // MaskShapeF32[]
  Buf dag_verts;   // float2 vertices
  Buf dag_curves;  // curve LUT floats
  Buf dag_aux;     // shape aux floats
  Buf dummy;       // never-null placeholder for absent optional kernel inputs
  Buf audit_dev;   // 2 x uint32 NaN/Inf counters (device atomics)
  Buf audit_host;  // 2 x uint32 pinned readback
  Buf hist_dev;    // 1024 x uint32 scope histogram (device atomics)
  Buf hist_host;   // 1024 x uint32 pinned readback
  Buf out_pack;    // packed output (ushort4 / uchar4), pinned zero-copy
  Buf hdr_linear;  // scene-linear float4 of the last render, pinned zero-copy

  uint32_t lut_dim = 0;
  float lut_dom_min[3] = {0.0f, 0.0f, 0.0f};
  float lut_dom_max[3] = {1.0f, 1.0f, 1.0f};
  std::string lut_path;
  int32_t lut_colorspace = 0;

  bool dng_has_hsm = false;
  bool dng_has_look = false;
  bool dng_has_tc = false;
  uint64_t dng_bake_generation = ~uint64_t(0);
  float dng_hsm_weight = -1.0f;

  float cam_to_rec2020[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
  uint32_t out_w = 0;
  uint32_t out_h = 0;
  size_t scratch_bytes = 0;
  size_t scratch_high_water = 0;
  bool linear_hdr_valid = false;

  ~Impl() { release_all(); }

  void free_buf(Buf& b) {
    if (!b.ptr) return;
    if (b.pinned) (void)hipHostFree(b.ptr);
    else (void)hipFree(b.ptr);
    scratch_bytes = (scratch_bytes >= b.bytes) ? scratch_bytes - b.bytes : 0u;
    b = Buf{};
  }

  void release_all() {
    Buf* all[] = {&raw_dev, &demosaic, &ping, &pong, &orig, &borders, &raw_hot, &te_a, &te_b,
                  &te_v, &te_map, &dng_hsm, &dng_look, &dng_tc, &lut, &dag_layers, &dag_masks,
                  &dag_shapes, &dag_verts, &dag_curves, &dag_aux, &dummy, &audit_dev, &audit_host,
                  &hist_dev, &hist_host, &out_pack, &hdr_linear, &stage_a, &stage_b,
                  &stage_tbl};
    for (Buf* b : all) free_buf(*b);
    /// WHY: the LUT cache identity lives beside the device buffer, so releasing the buffer
    /// WHY: must clear it too — otherwise a shutdown()/init() cycle keeps a stale
    /// WHY: lut_path/lut_dim entry that ensure_lut3d() would trust while d.lut.ptr is null.
    lut_dim = 0u;
    lut_path.clear();
    lut_colorspace = 0;
    for (int i = 0; i < 3; ++i) {
      lut_dom_min[i] = 0.0f;
      lut_dom_max[i] = 1.0f;
    }
    if (ev_start) { (void)hipEventDestroy(ev_start); ev_start = nullptr; }
    if (ev_stop) { (void)hipEventDestroy(ev_stop); ev_stop = nullptr; }
    if (ev_upload) { (void)hipEventDestroy(ev_upload); ev_upload = nullptr; }
    if (ev_stage_a) { (void)hipEventDestroy(ev_stage_a); ev_stage_a = nullptr; }
    if (ev_stage_b) { (void)hipEventDestroy(ev_stage_b); ev_stage_b = nullptr; }
    if (ev_stage_tbl) { (void)hipEventDestroy(ev_stage_tbl); ev_stage_tbl = nullptr; }
    if (ev_audit) { (void)hipEventDestroy(ev_audit); ev_audit = nullptr; }
    stg_a_busy = stg_b_busy = stg_tbl_busy = false;
    if (copy_stream) { (void)hipStreamDestroy(copy_stream); copy_stream = nullptr; }
    if (stream) { (void)hipStreamDestroy(stream); stream = nullptr; }
    pinned_ok = false;
    ready = false;
  }

  /// Ensures `b` holds at least `need` bytes. Applies the 14 GiB UMA headroom floor
  /// before growing, so a 60 MP frame can never silently push the box into swap while
  /// decide-engine.service (~3.2 GiB RSS) is resident.
  bool reserve(Buf& b, size_t need, bool host_pinned, double floor_mb, const char* what,
               std::string& err) {
    if (b.ptr && b.bytes >= need && b.pinned == host_pinned) return true;
    const size_t want = std::max(need, size_t(256));
    double avail = 0.0;
    if (!hipd::ram_headroom_ok(floor_mb, &avail)) {
      err = std::string("[HIP_LOW_MEMORY] refusing to allocate ") + std::to_string(want / kMiB) +
            " MiB for " + what + ": available RAM " +
            std::to_string(uint64_t(std::max(0.0, avail))) + " MiB is below the " +
            std::to_string(uint64_t(std::max(0.0, floor_mb))) +
            " MiB headroom floor (decide-engine.service runs concurrently on this 14 GiB host)";
      return false;
    }
    const size_t projected = scratch_bytes - b.bytes + want;
    if (projected > kMaxScratchBytes) {
      err = std::string("[HIP_SCRATCH_CAP] ") + what + " would push engine scratch to " +
            std::to_string(projected / kMiB) + " MiB, above the " +
            std::to_string(kMaxScratchBytes / kMiB) + " MiB cap";
      return false;
    }
    // SAFETY: the new plane is allocated before the old one is released, so a failed
    // SAFETY: hipMalloc/hipHostMalloc leaves the engine's previous buffer (and the frame
    // SAFETY: it holds) completely intact — there is no window where `b` dangles.
    void* p = nullptr;
    const hipError_t e = host_pinned ? hipHostMalloc(&p, want, hipHostMallocDefault)
                                     : hipMalloc(&p, want);
    if (e != hipSuccess || !p) {
      err = std::string("[HIP_ALLOC_FAILED] ") + what + ": " + hipGetErrorString(e);
      return false;
    }
    free_buf(b);
    b.ptr = p;
    b.bytes = want;
    b.pinned = host_pinned;
    scratch_bytes += want;
    if (scratch_bytes > scratch_high_water) scratch_high_water = scratch_bytes;
    return true;
  }

  /// Adopts a decoded RAW: uploads the host sensor plane once and frees the unpack
  /// buffer immediately (a 60 MP Bayer frame is 120 MiB; the 14 GiB UMA host must never
  /// hold it twice).
  bool adopt(LoadedRaw&& in, std::string* out_err) {
    std::string local_err;
    std::string& err = out_err ? *out_err : local_err;
    // WHY: the host unpack buffer belongs to the caller (core/raw_loader.h), so every exit
    // WHY: path — success and failure alike — releases it here exactly once.
    auto reject = [&](const std::string& msg) {
      err = msg;
      bt::free_loaded_raw_host(in);
      return false;
    };
    if (!in.info.raw_width || !in.raw_buffer) {
      return reject("[HIP_RAW_EMPTY] the decoder returned no sensor plane");
    }
    size_t bytes = in.info.is_rgb_input
                       ? size_t(in.info.width) * in.info.height * sizeof(float) * 4u
                       : size_t(in.info.raw_width) * in.info.raw_height * sizeof(uint16_t);
    if (bytes == 0u) bytes = bt::loaded_raw_host_bytes(in);
    if (bytes == 0u) return reject("[HIP_RAW_EMPTY] the decoder returned an empty sensor plane");
    // WHY: reserve() allocates before it releases, so a refusal here (headroom floor, scratch
    // WHY: cap, hipMalloc failure) leaves the previously adopted plane — and raw_generation,
    // WHY: has_raw() and the DNG bake state — exactly as they were.
    if (!reserve(raw_dev, bytes, false, ram_floor_mb, "RAW sensor plane", err)) {
      bt::free_loaded_raw_host(in);
      return false;
    }
    // HW: P30-3 — SDMA async RAW staging: the sensor plane moves through two pinned staging
    // HW: buffers in 8 MiB chunks, chunk n is DMA'd on the copy stream while the host fills
    // HW: chunk n+1, and the compute stream is ordered after the last copy by an event
    // HW: instead of the old full-plane hipMemcpy + hipStreamSynchronize barrier.
    auto adopt_fail = [&](const std::string& msg) {
      bt::free_loaded_raw_host(in);
      // WHY: the freshly sized plane never received the frame, so it must not be reported:
      // WHY: has_raw() has to be false rather than naming a plane with unknown contents.
      free_buf(raw_dev);
      raw = LoadedRaw{};
      linear_hdr_valid = false;
      err = msg;
      return false;
    };
    const size_t kChunk = size_t(8) * kMiB;
    const size_t chunk0 = std::min(bytes, kChunk);
    if (!reserve(stage_a, chunk0, true, ram_floor_mb, "RAW staging A", err) ||
        !reserve(stage_b, chunk0, true, ram_floor_mb, "RAW staging B", err)) {
      return adopt_fail(err);
    }
    const uint8_t* src = static_cast<const uint8_t*>(in.raw_buffer);
    uint8_t* dst_dev = static_cast<uint8_t*>(raw_dev.ptr);
    hipEvent_t last_ev = nullptr;
    size_t off = 0;
    bool use_b = false;
    while (off < bytes) {
      const size_t n = std::min(kChunk, bytes - off);
      Buf& stg = use_b ? stage_b : stage_a;
      hipEvent_t& ev = use_b ? ev_stage_b : ev_stage_a;
      bool& busy = use_b ? stg_b_busy : stg_a_busy;
      if (busy) {
        // SAFETY: this staging buffer still feeds an in-flight DMA; the host copy below
        // SAFETY: must not overwrite it until that DMA has drained.
        if (hipEventSynchronize(ev) != hipSuccess) {
          return adopt_fail("[HIP_UPLOAD_FAILED] RAW sensor plane: staging DMA wait failed");
        }
        busy = false;
      }
      std::memcpy(stg.ptr, src + off, n);
      if (hipMemcpyAsync(dst_dev + off, stg.ptr, n, hipMemcpyHostToDevice, copy_stream) !=
          hipSuccess) {
        return adopt_fail(std::string("[HIP_UPLOAD_FAILED] RAW sensor plane: ") +
                          hipGetErrorString(hipGetLastError()));
      }
      if (hipEventRecord(ev, copy_stream) != hipSuccess) {
        return adopt_fail("[HIP_UPLOAD_FAILED] RAW sensor plane: staging event record failed");
      }
      busy = true;
      last_ev = ev;
      off += n;
      use_b = !use_b;
    }
    // SAFETY: the caller-owned unpack buffer is released right below, so the last chunk's
    // SAFETY: DMA must have landed; only that event is waited, never the whole device, so
    // SAFETY: pending compute on the compute stream keeps running during the upload.
    if (last_ev && hipEventSynchronize(last_ev) != hipSuccess) {
      return adopt_fail("[HIP_UPLOAD_FAILED] RAW sensor plane: staging DMA did not complete");
    }
    if (last_ev && hipStreamWaitEvent(stream, last_ev, 0) != hipSuccess) {
      return adopt_fail("[HIP_UPLOAD_FAILED] RAW sensor plane: compute ordering failed");
    }
    // WHY: free_loaded_raw_host() nulls the caller-owned handle; the engine keeps only its
    // WHY: own device copy (raw_dev) plus the typed telemetry, so nothing can free or read
    // WHY: the unpack memory a second time.
    bt::free_loaded_raw_host(in);
    raw = std::move(in);
    ++raw_generation;
    dng_bake_generation = ~uint64_t(0);
    dng_has_hsm = dng_has_look = dng_has_tc = false;
    dng_hsm_weight = -1.0f;
    linear_hdr_valid = false;
    return true;
  }
};

namespace {
inline bool hip_ok(int rc, const char* what, std::string& err) {
  if (rc == int(hipSuccess)) return true;
  err = std::string("[HIP_LAUNCH_FAILED] ") + what + ": " +
        hipGetErrorString(static_cast<hipError_t>(rc));
  return false;
}
}  // namespace

HipEngine::HipEngine() = default;

HipEngine::~HipEngine() {
  if (impl_) impl_->release_all();
}

bool HipEngine::init(std::string& err) { return init_device(0, err); }

bool HipEngine::init_device(int device_index, std::string& err) {
  if (!impl_) impl_ = std::make_unique<Impl>();
  Impl& d = *impl_;
  if (d.ready) return true;

  int count = 0;
  hipError_t e = hipGetDeviceCount(&count);
  if (e != hipSuccess) {
    err = std::string("[HIP_UNAVAILABLE] hipGetDeviceCount failed: ") + hipGetErrorString(e);
    return false;
  }
  if (count <= 0) {
    err = "[HIP_NO_DEVICE] no ROCm/HIP device is visible (hipGetDeviceCount == 0); install ROCm "
          "7.1 for gfx1103 (Radeon 780M) and check the amdgpu kernel driver";
    return false;
  }
  if (device_index < 0 || device_index >= count) {
    err = "[HIP_BAD_DEVICE] device index " + std::to_string(device_index) + " is out of range (" +
          std::to_string(count) + " visible)";
    return false;
  }
  e = hipSetDevice(device_index);
  if (e != hipSuccess) {
    err = std::string("[HIP_UNAVAILABLE] hipSetDevice failed: ") + hipGetErrorString(e);
    return false;
  }
  hipDeviceProp_t prop{};
  e = hipGetDeviceProperties(&prop, device_index);
  if (e != hipSuccess) {
    err = std::string("[HIP_UNAVAILABLE] hipGetDeviceProperties failed: ") + hipGetErrorString(e);
    return false;
  }
  d.device_index = device_index;
  d.device_name = prop.name;
  d.gcn_arch = prop.gcnArchName;
  d.cu_count = uint32_t(prop.multiProcessorCount);
  d.vram_mb = uint64_t(prop.totalGlobalMem / kMiB);
  d.uma = prop.integrated != 0 || prop.unifiedAddressing != 0;

  e = hipStreamCreateWithFlags(&d.stream, hipStreamNonBlocking);
  if (e != hipSuccess || !d.stream) {
    err = std::string("[HIP_UNAVAILABLE] hipStreamCreateWithFlags failed: ") + hipGetErrorString(e);
    return false;
  }
  if (hipEventCreate(&d.ev_start) != hipSuccess || hipEventCreate(&d.ev_stop) != hipSuccess) {
    err = "[HIP_UNAVAILABLE] hipEventCreate failed";
    d.release_all();
    return false;
  }
  // SAFETY: P30-3 — the dedicated SDMA copy stream and the events that order uploads
  // SAFETY: against the compute stream. Both streams are non-blocking, so the only
  // SAFETY: ordering between them is the one these events state explicitly.
  e = hipStreamCreateWithFlags(&d.copy_stream, hipStreamNonBlocking);
  if (e != hipSuccess || !d.copy_stream) {
    err = std::string("[HIP_UNAVAILABLE] copy stream creation failed: ") + hipGetErrorString(e);
    d.release_all();
    return false;
  }
  if (hipEventCreate(&d.ev_upload) != hipSuccess ||
      hipEventCreate(&d.ev_stage_a) != hipSuccess ||
      hipEventCreate(&d.ev_stage_b) != hipSuccess ||
      hipEventCreate(&d.ev_stage_tbl) != hipSuccess ||
      hipEventCreate(&d.ev_audit) != hipSuccess) {
    err = "[HIP_UNAVAILABLE] SDMA staging event creation failed";
    d.release_all();
    return false;
  }
  // WHY: P31-1 — the scope histogram is accumulated where the atomics are cheap: the 4 KiB
  // WHY: bin array lives in VRAM (hipMalloc) and only its finished 4 KiB result is DMA'd into
  // WHY: pinned host memory. Accumulating it with atomicAdd() straight into a hipHostMalloc
  // WHY: page put every increment on the host memory bus: 859.83 ms against 10.20 ms for the
  // WHY: same kernel on VRAM (84.3x), measured on the gfx1103 24 MP t24.dng frame.
  if (!d.reserve(d.hist_dev, sizeof(uint32_t) * 1024u, false, 0.0, "scope histogram", err))
    return false;
  if (!d.reserve(d.hist_host, sizeof(uint32_t) * 1024u, true, 0.0, "scope histogram readback",
                 err))
    return false;
  if (!d.reserve(d.audit_host, sizeof(uint32_t) * 2u, true, 0.0, "NaN/Inf audit readback", err))
    return false;
  if (!d.reserve(d.audit_dev, sizeof(uint32_t) * 2u, false, 0.0, "NaN/Inf audit counters", err))
    return false;
  if (!d.reserve(d.dummy, 256u, false, 0.0, "placeholder inputs", err)) return false;
  (void)hipMemset(d.dummy.ptr, 0, d.dummy.bytes);
  // WHY: the pinned probe rides the scope-histogram readback landing page and the audit
  // WHY: readback page, the two smallest host-visible surfaces the engine keeps anyway.
  d.pinned_ok = d.hist_host.pinned && d.audit_host.pinned;
  d.ready = true;
  return true;
}

void HipEngine::shutdown() {
  if (impl_) impl_->release_all();
}

bool HipEngine::initialized() const { return impl_ && impl_->ready; }

void HipEngine::set_ram_floor_mb(double mb) {
  if (!impl_) impl_ = std::make_unique<Impl>();
  impl_->ram_floor_mb = mb;
}

double HipEngine::ram_floor_mb() const {
  return impl_ ? impl_->ram_floor_mb : kDefaultRamFloorMb;
}

bool HipEngine::load_raw(const std::string& path, std::string& err) {
  if (!impl_ || !impl_->ready) {
    err = "[HIP_NOT_INITIALIZED] HipEngine::init() must succeed before load_raw()";
    return false;
  }
  Impl& d = *impl_;
  LoadedRaw decoded;
  std::string decode_err;
  if (!bt::load_raw_host(path, decoded, decode_err)) {
    // WHY: keep the typed decode telemetry (winning backend, compression tag, attempts) so
    // WHY: callers can surface it verbatim; the sensor plane is gone, so has_raw() is false.
    const DecodeDiagnostic diag = decoded.diag;
    bt::free_loaded_raw_host(decoded);
    decoded = LoadedRaw{};
    decoded.diag = diag;
    d.raw = std::move(decoded);
    // WHY: a failed decode leaves nothing renderable, so the previous device plane is
    // WHY: released too instead of sitting in 14 GiB UMA memory behind an empty info block.
    d.free_buf(d.raw_dev);
    d.linear_hdr_valid = false;
    err = decode_err.empty() ? d.raw.diag.message() : decode_err;
    return false;
  }
  return d.adopt(std::move(decoded), &err);
}

void HipEngine::set_preloaded_raw(LoadedRaw&& raw) {
  if (!impl_ || !impl_->ready) return;
  impl_->adopt(std::move(raw), nullptr);
}

const RawImageInfo& HipEngine::raw_info() const {
  static const RawImageInfo kEmpty{};
  return impl_ ? impl_->raw.info : kEmpty;
}

const DecodeDiagnostic& HipEngine::raw_diagnostic() const {
  static const DecodeDiagnostic kEmpty{};
  return impl_ ? impl_->raw.diag : kEmpty;
}

bool HipEngine::has_raw() const {
  return impl_ && impl_->raw_dev.ptr != nullptr && impl_->raw.info.raw_width != 0u;
}

bool HipEngine::supports_zero_copy_unified_memory() const noexcept {
  return impl_ && impl_->pinned_ok;
}

std::string HipEngine::device_summary() const {
  if (!impl_ || impl_->device_name.empty()) return std::string();
  return hipd::format_device_summary(impl_->device_name.c_str(), impl_->gcn_arch.c_str(),
                                     impl_->cu_count, impl_->vram_mb, impl_->uma);
}

const void* HipEngine::output_pixels() const {
  return (impl_ && impl_->out_pack.ptr) ? impl_->out_pack.ptr : nullptr;
}

uint32_t HipEngine::output_width() const { return impl_ ? impl_->out_w : 0u; }

uint32_t HipEngine::output_height() const { return impl_ ? impl_->out_h : 0u; }

const float* HipEngine::linear_hdr_pixels() const {
  if (!impl_ || !impl_->linear_hdr_valid || !impl_->hdr_linear.ptr) return nullptr;
  return static_cast<const float*>(impl_->hdr_linear.ptr);
}

void* HipEngine::scope_texture(int32_t kind) const {
  (void)kind;
  // WHY: no scope density textures — the backend computes the 1024-bin GPU histogram, not
  // WHY: the vectorscope/waveform/parade textures, so it borrows nothing rather than lying.
  return nullptr;
}

bool HipEngine::scope_metrics(ScopeMetrics& out) const {
  out = ScopeMetrics{};
  return false;
}

bool HipEngine::copy_scopes_histogram(uint32_t out_hist1024[1024]) const {
  if (!impl_ || !impl_->hist_host.ptr || !out_hist1024) return false;
  std::memcpy(out_hist1024, impl_->hist_host.ptr, sizeof(uint32_t) * 1024u);
  return true;
}

void HipEngine::invalidate_demosaic_cache() {
  // WHY: the HIP backend keeps no cross-frame caches — every render replays the sensor
  // WHY: stage from the device-resident sensor plane, so nothing can go stale.
}

bool HipEngine::process(const PipeState& state, uint32_t viewport_w, uint32_t viewport_h,
                        bool pack_16bit, PipeStats& stats, std::string& err) {
  const double t_wall0 = now_ms();
  stats = PipeStats{};
  stats.fp32_pipeline = true;
  // HW: P30-3 — the fused pointwise segment is real, so used_fusion reports what ran.
  stats.used_fusion = state.enable_fusion;
  if (!impl_ || !impl_->ready) {
    err = "[HIP_NOT_INITIALIZED] HipEngine::init() must succeed before process()";
    return false;
  }
  Impl& d = *impl_;
  d.out_w = 0;
  d.out_h = 0;
  d.linear_hdr_valid = false;
  if (!has_raw()) {
    err = "No image loaded";
    return false;
  }

  std::string why;
  if (!unsupported_op(state, why)) {
    err = why;
    return false;
  }

  const RawImageInfo& info = d.raw.info;

  // HW: geometry — the same full/cropped/work extent math MetalEngine::execute uses.
  const uint32_t rp_l = (!info.is_rgb_input && state.rawprepare.enabled)
                            ? uint32_t(std::max(0, state.rawprepare.crop_left))
                            : 0u;
  const uint32_t rp_t = (!info.is_rgb_input && state.rawprepare.enabled)
                            ? uint32_t(std::max(0, state.rawprepare.crop_top))
                            : 0u;
  const uint32_t rp_r = (!info.is_rgb_input && state.rawprepare.enabled)
                            ? uint32_t(std::max(0, state.rawprepare.crop_right))
                            : 0u;
  const uint32_t rp_b = (!info.is_rgb_input && state.rawprepare.enabled)
                            ? uint32_t(std::max(0, state.rawprepare.crop_bottom))
                            : 0u;
  const uint32_t full_w = (info.width > rp_l + rp_r) ? (info.width - rp_l - rp_r) : info.width;
  const uint32_t full_h = (info.height > rp_t + rp_b) ? (info.height - rp_t - rp_b) : info.height;
  if (full_w == 0u || full_h == 0u) {
    err = "[HIP_BAD_GEOMETRY] the RAW carries a zero-sized active area";
    return false;
  }
  const uint32_t flip_mode = hipd::resolve_effective_flip(state.flip, info);
  const bool swapped_axes = (flip_mode == 5u || flip_mode == 6u);
  const uint32_t up_w = swapped_axes ? full_h : full_w;
  const uint32_t up_h = swapped_axes ? full_w : full_h;
  const float crop_w_frac =
      state.crop.enabled ? std::clamp(state.crop.cw - state.crop.cx, 0.01f, 1.0f) : 1.0f;
  const float crop_h_frac =
      state.crop.enabled ? std::clamp(state.crop.ch - state.crop.cy, 0.01f, 1.0f) : 1.0f;
  const uint32_t cropped_w = std::max(1u, uint32_t(std::lround(double(up_w) * crop_w_frac)));
  const uint32_t cropped_h = std::max(1u, uint32_t(std::lround(double(up_h) * crop_h_frac)));
  uint32_t work_w = cropped_w, work_h = cropped_h;
  if (viewport_w > 0u || viewport_h > 0u) {
    const double sx = (viewport_w > 0u) ? (double(viewport_w) / double(cropped_w)) : 1e9;
    const double sy = (viewport_h > 0u) ? (double(viewport_h) / double(cropped_h)) : 1e9;
    double s = std::min(sx, sy);
    if (!state.upscale) s = std::min(s, 1.0);
    work_w = std::max(1u, uint32_t(std::lround(double(cropped_w) * s)));
    work_h = std::max(1u, uint32_t(std::lround(double(cropped_h) * s)));
  }

  // HW: buffers — fixed per-render scratch set, guarded by the UMA headroom floor.
  const size_t work_px = size_t(work_w) * work_h;
  const size_t full_px = size_t(full_w) * full_h;
  if (!d.reserve(d.ping, work_px * sizeof(float) * 4u, false, d.ram_floor_mb,
                 "working plane A", err))
    return false;
  if (!d.reserve(d.pong, work_px * sizeof(float) * 4u, false, d.ram_floor_mb,
                 "working plane B", err))
    return false;
  if (!info.is_rgb_input &&
      !d.reserve(d.demosaic, full_px * sizeof(float) * 4u, false, d.ram_floor_mb,
                 "demosaic plane", err))
    return false;
  {
    // WHY: both clears run on the engine stream (no host stack buffer handed to an
    // WHY: asynchronous copy) so they are ordered ahead of the pack/scope kernels that
    // WHY: accumulate into them.
    if (hipMemsetAsync(d.audit_dev.ptr, 0, sizeof(uint32_t) * 2u, d.stream) != hipSuccess) {
      err = "[HIP_MEMSET_FAILED] NaN/Inf audit reset";
      return false;
    }
    if (hipMemsetAsync(d.hist_dev.ptr, 0, sizeof(uint32_t) * 1024u, d.stream) != hipSuccess) {
      err = "[HIP_MEMSET_FAILED] scope histogram clear";
      return false;
    }
  }

  // WHY: P31-1 — the packed output surface is the largest pinned buffer in the render (8 B/px,
  // WHY: 96 MiB on a 24 MP frame) and a cold hipHostMalloc costs tens of milliseconds, so it is
  // WHY: reserved HERE, outside the ev_start..ev_stop window: gpu_ms then measures the kernel
  // WHY: graph and never the allocator. The border/enlarge extent is a pure function of the
  // WHY: state, so the final output geometry is already known at this point.
  uint32_t pack_w = work_w, pack_h = work_h;
  const bool border_path = state.borders.enabled || state.enlargecanvas.enabled;
  if (border_path) (void)hipd::make_borders_uniforms(state, work_w, work_h, &pack_w, &pack_h);
  if (!d.reserve(d.out_pack, size_t(pack_w) * pack_h * (pack_16bit ? 8u : 4u), true,
                 d.ram_floor_mb, "packed output", err))
    return false;

  auto advance = [](float4*& a, float4*& b) { std::swap(a, b); };
  float4* cur = reinterpret_cast<float4*>(d.ping.ptr);
  float4* nxt = reinterpret_cast<float4*>(d.pong.ptr);
  const float* dummy_f = reinterpret_cast<const float*>(d.dummy.ptr);
  auto K = [&](int rc, const char* what) -> bool {
    if (!hip_ok(rc, what, err)) return false;
    stats.dispatch_count += 1u;
    return true;
  };

  // HW: P30-3 — fused pointwise segment, the HIP twin of MetalEngine::encode_pointwise_segment.
  // HW: adjacent pointwise / colour / tone / exposure / view / pack stages stay register
  // HW: resident inside ONE dispatch instead of round-tripping the frame through VRAM
  // HW: between every op. Each stage fills its own FusedPointwiseUniforms slice and sets
  // HW: its FusedStageBits; the fused kernel evaluates them in the order Metal's shader
  // HW: fuser uses, so the pixels match the per-stage kernels bit for bit. With
  // HW: state.enable_fusion == false the SAME segment is replayed one stage per dispatch in
  // HW: that same order, so the A/B run changes the dispatch count and nothing else.
  uint64_t seg_sbits = 0ull;
  FusedPointwiseUniforms seg_u{};
  seg_u.width = work_w;
  seg_u.height = work_h;
  const float* seg_te_map = dummy_f;
  uint32_t seg_te_w = 0u, seg_te_h = 0u;
  auto popcnt64 = [](uint64_t v) {
    uint32_t n = 0u;
    while (v != 0ull) {
      v &= (v - 1ull);
      ++n;
    }
    return n;
  };
  auto flush_seg = [&]() -> bool {
    if (seg_sbits == 0ull) return true;
    BtHipFusedLaunchArgs fa{};
    fa.mask_exp = dummy_f;
    fa.mask_cb = dummy_f;
    fa.audit = reinterpret_cast<unsigned int*>(d.audit_dev.ptr);
    fa.dng_hsm = d.dng_has_hsm ? reinterpret_cast<const bt_float4*>(d.dng_hsm.ptr) : nullptr;
    fa.dng_look = d.dng_has_look ? reinterpret_cast<const bt_float4*>(d.dng_look.ptr) : nullptr;
    fa.dng_tc = d.dng_has_tc ? reinterpret_cast<const float*>(d.dng_tc.ptr) : nullptr;
    fa.pc_lut = dummy_f;
    fa.pc_mask_curves = dummy_f;
    fa.pc_mask_slice = dummy_f;
    fa.pc_mask_skin = dummy_f;
    fa.pc_hal_q4 = reinterpret_cast<bt_float4*>(d.dummy.ptr);
    fa.pc_bloom_q4 = reinterpret_cast<bt_float4*>(d.dummy.ptr);
    fa.pc_mask_hal = dummy_f;
    fa.te_map = seg_te_map;
    fa.te_w = seg_te_w;
    fa.te_h = seg_te_h;
    // HW: P31-1 — the fused colorout pack accumulates the 1024-bin scope histogram out of the
    // HW: graded pixels it already holds, so the last dispatch needs no second frame pass. The
    // HW: bin array lives in VRAM; only its finished 4 KiB result is copied to pinned memory.
    fa.scope_hist = reinterpret_cast<unsigned int*>(d.hist_dev.ptr);
    seg_u.mask_flags = 0u;
    auto launch_mask = [&](uint64_t mask) -> bool {
      // WHY: the kernel's Pro Color gates read u.flags while the stage graph reads
      // WHY: fa.stage_mask, so both carry the launched mask: with fusion off every replay
      // WHY: dispatch sees exactly one stage in both sources, as in the fused dispatch.
      fa.stage_mask = mask;
      seg_u.flags = uint32_t(mask);
      if ((mask & uint64_t(STAGE_COLOROUT_PACK16)) != 0ull) {
        return K(bt_hip_launch_fused_pointwise_pack16(
                     cur, reinterpret_cast<ushort4*>(d.out_pack.ptr), &seg_u, &fa, d.stream),
                 "fused_pointwise_pack16");
      }
      if ((mask & uint64_t(STAGE_COLOROUT_PACK8)) != 0ull) {
        return K(bt_hip_launch_fused_pointwise_pack8(
                     cur, reinterpret_cast<uchar4*>(d.out_pack.ptr), &seg_u, &fa, d.stream),
                 "fused_pointwise_pack8");
      }
      if (!K(bt_hip_launch_fused_pointwise_f4(cur, nxt, &seg_u, &fa, d.stream),
             "fused_pointwise_f4"))
        return false;
      advance(cur, nxt);
      return true;
    };
    if (state.enable_fusion) {
      if (!launch_mask(seg_sbits)) return false;
      stats.fused_ops_count += popcnt64(seg_sbits);
    } else {
      // HW: P30-3 — with fusion off the SAME run is dispatched stage by stage in the order
      // HW: the fused kernel evaluates its stages, so --no-fusion changes the dispatch count
      // HW: and nothing else: the ordering, the ToneEqualizer prefusion and the pixels stay
      // HW: identical (this is the per-stage loop Metal's encode_pointwise_segment runs).
      // WHY: ascending FusedStageBits is the fused evaluator's order for every stage the HIP
      // WHY: engine can set: negadoctor, rgblevels, primaries and the Pro Color stages are
      // WHY: refused by unsupported_op(), so their out-of-order bit numbers never appear.
      for (uint32_t b = 0u; b < 32u; ++b) {
        const uint64_t bit = uint64_t(1) << b;
        if ((seg_sbits & bit) == 0ull) continue;
        if (!launch_mask(bit)) return false;
      }
    }
    seg_sbits = 0ull;
    seg_u = FusedPointwiseUniforms{};
    seg_u.width = work_w;
    seg_u.height = work_h;
    seg_te_map = dummy_f;
    seg_te_w = 0u;
    seg_te_h = 0u;
    return true;
  };
  // WHY: the fused kernel evaluates its stage graph under a runtime mask, so every extra
  // WHY: stage in the same dispatch costs VGPRs on the whole wave: the 8-stage chain needs
  // WHY: 90 VGPRs (vs 42 for the biggest single-stage kernel), which drops occupancy. On
  // WHY: the 24 MP t24.dng chain the measured optimum is 5 stages per dispatch: 588 ms
  // WHY: against 698 ms for the old one-dispatch-per-op engine and 735 ms when all 8
  // WHY: stages share a single dispatch (tests/test_p30_hip_sdma_tmu.py records the
  // WHY: numbers).
  constexpr uint32_t kSegStageLimit = 5u;
  auto seg_full = [&]() { return popcnt64(seg_sbits) >= kSegStageLimit; };
  // WHY: one stage enters the segment through here: a stage bit that is already set (two
  // WHY: exposures, two colour balances) and a full segment both flush first, so the
  // WHY: segment never carries two instances of one stage and never exceeds the cap.
  // WHY: Flushes happen only at stage boundaries, never per stage, so --no-fusion keeps the
  // WHY: fused ordering (Metal's function-constant presets only decide fusion, not order).
  auto begin_stage = [&](uint64_t bit) -> bool {
    if ((seg_sbits & bit) != 0ull || seg_full()) {
      if (!flush_seg()) return false;
    }
    seg_sbits |= bit;
    return true;
  };
  // WHY: a multi-bit block (the view transforms, or the tail plus the pack) is admitted only
  // WHY: when the WHOLE block fits under the cap, so one dispatch never exceeds it.
  auto begin_block = [&](uint64_t bits) -> bool {
    if (bits == 0ull) return true;
    if (seg_sbits != 0ull &&
        (seg_full() || popcnt64(seg_sbits) + popcnt64(bits) > kSegStageLimit ||
         (seg_sbits & bits) != 0ull)) {
      if (!flush_seg()) return false;
    }
    seg_sbits |= bits;
    return true;
  };

  if (hipEventRecord(d.ev_start, d.stream) != hipSuccess) {
    err = "[HIP_UNAVAILABLE] hipEventRecord(start) failed";
    return false;
  }

  // HW: P30-3 — SDMA table upload: the host copy lands in pinned staging memory, the DMA
  // HW: runs on the copy stream, and the compute stream is ordered after it by an event.
  // HW: No host wait and no stream barrier, so the compute stream keeps its pending work.
  auto async_upload = [&](Impl::Buf& dst, const void* src, size_t bytes, const char* what) -> bool {
    if (bytes == 0u) return true;
    // SAFETY: the staging buffer still feeds an in-flight DMA from the previous upload, so the
    // SAFETY: event is waited BEFORE reserve(): growing the buffer would hipHostFree the very
    // SAFETY: page that DMA is reading, and the host memcpy below would overwrite it.
    if (d.stg_tbl_busy) {
      if (hipEventSynchronize(d.ev_stage_tbl) != hipSuccess) {
        err = std::string("[HIP_UPLOAD_FAILED] ") + what + ": staging DMA wait failed";
        return false;
      }
      d.stg_tbl_busy = false;
    }
    if (!d.reserve(d.stage_tbl, bytes, true, d.ram_floor_mb, "pinned upload staging", err))
      return false;
    std::memcpy(d.stage_tbl.ptr, src, bytes);
    if (hipMemcpyAsync(dst.ptr, d.stage_tbl.ptr, bytes, hipMemcpyHostToDevice, d.copy_stream) !=
        hipSuccess) {
      err = std::string("[HIP_UPLOAD_FAILED] ") + what;
      return false;
    }
    if (hipEventRecord(d.ev_stage_tbl, d.copy_stream) != hipSuccess) {
      err = std::string("[HIP_UPLOAD_FAILED] ") + what + ": staging event record failed";
      return false;
    }
    d.stg_tbl_busy = true;
    if (hipStreamWaitEvent(d.stream, d.ev_stage_tbl, 0) != hipSuccess) {
      err = std::string("[HIP_UPLOAD_FAILED] ") + what + ": compute ordering failed";
      return false;
    }
    return true;
  };

  // WHY: one LUT3D upload path for the standalone op and for LUT3D layers inside a layer
  // WHY: stack: the .cube is parsed by core/lut_loader and cached by path, so a repeated
  // WHY: render never re-reads or re-uploads the file.
  auto ensure_lut3d = [&](const Lut3DParams& lp) -> bool {
    if (lp.filepath.empty()) {
      err = "[HIP_LUT3D_MISSING] lut3d is enabled but no .cube file path is set";
      return false;
    }
    if (d.lut_path == lp.filepath && d.lut_dim != 0u && d.lut.ptr != nullptr) return true;
    CubeLut3D cube;
    std::string lerr;
    if (!load_cube_lut3d(lp.filepath, cube, lerr)) {
      err = "[HIP_LUT3D_INVALID] " + lerr;
      return false;
    }
    if (cube.size < 2u || cube.rgba.empty()) {
      err = "[HIP_LUT3D_INVALID] " + lp.filepath + ": LUT size must be >= 2";
      return false;
    }
    const size_t bytes = cube.rgba.size() * sizeof(float);
    /// SAFETY: a second, different .cube in the SAME stack replaces the shared device LUT, so
    /// SAFETY: the compute stream is drained up to this point (an event on its own timeline,
      /// SAFETY: never a device barrier): every already-enqueued lut3d pass that read the
      /// SAFETY: previous table has completed before hipMalloc/hipFree or the new upload touch
    /// SAFETY: d.lut.
    if (hipEventRecord(d.ev_upload, d.stream) != hipSuccess ||
          hipEventSynchronize(d.ev_upload) != hipSuccess) {
        err = std::string("[HIP_LUT3D_SYNC_FAILED] ") + lp.filepath + ": compute drain failed";
      return false;
    }
    if (!d.reserve(d.lut, bytes, false, d.ram_floor_mb, "3D LUT", err)) return false;
    // HW: P30-3 — the upload rides the SDMA copy stream through pinned staging and the
      // HW: compute stream is ordered after it by the staging event, so the cube data the
      // HW: caller holds on the host is released once the host copy lands in pinned memory.
      if (!async_upload(d.lut, cube.rgba.data(), bytes, "3D LUT")) return false;
    // WHY: the TMU 3D LUT texture caches its own array copy of the table, so a replaced
    // WHY: table must invalidate it — otherwise a second .cube of the same dimension would
    // WHY: keep sampling the first one.
    bt_lut3d_tex_invalidate();
    d.lut_dim = cube.size;
    std::memcpy(d.lut_dom_min, cube.domain_min, sizeof(d.lut_dom_min));
    std::memcpy(d.lut_dom_max, cube.domain_max, sizeof(d.lut_dom_max));
    d.lut_path = lp.filepath;
    return true;
  };
  auto lut3d_uniforms = [&](uint32_t colorspace, float opacity) {
    Lut3DUniforms lu{};
    lu.width = work_w;
    lu.height = work_h;
    lu.colorspace = colorspace;
    lu.has_mask = 0u;
    lu.opacity = opacity;
    lu.dom_min.x = d.lut_dom_min[0];
    lu.dom_min.y = d.lut_dom_min[1];
    lu.dom_min.z = d.lut_dom_min[2];
    lu.dom_max.x = d.lut_dom_max[0];
    lu.dom_max.y = d.lut_dom_max[1];
    lu.dom_max.z = d.lut_dom_max[2];
    return lu;
  };

  // HW: Stage 0 — pre-demosaic hot-pixel repair + Stage 1 — pure FP32 RCD / X-Trans.
  if (!info.is_rgb_input) {
    const float wb[3] = {
        state.temperature.override_wb ? state.temperature.mul[0] : info.wb_mul[0],
        state.temperature.override_wb ? state.temperature.mul[1] : info.wb_mul[1],
        state.temperature.override_wb ? state.temperature.mul[2] : info.wb_mul[2],
    };
    const float* blk = state.rawprepare.override_levels ? state.rawprepare.black : info.black;
    const float white_lv = state.rawprepare.override_levels ? state.rawprepare.white : info.white;
    const float rcd_inv = 1.0f / std::max(1.0f, std::max({wb[0], wb[1], wb[2]}));
    const ushort* cfa_src = reinterpret_cast<const ushort*>(d.raw_dev.ptr);
    if (state.hotpixels.enabled) {
      const size_t raw_bytes = size_t(info.raw_width) * info.raw_height * sizeof(uint16_t);
      if (!d.reserve(d.raw_hot, raw_bytes, false, d.ram_floor_mb, "hot-pixel scratch", err))
        return false;
      HotPixelsUniforms hpu{};
      hpu.raw_width = info.raw_width;
      hpu.raw_height = info.raw_height;
      hpu.threshold = state.hotpixels.threshold;
      hpu.strength = state.hotpixels.strength;
      if (!K(bt_hip_launch_hotpixels_bayer_u16(cfa_src, reinterpret_cast<ushort*>(d.raw_hot.ptr),
                                               &hpu, d.stream),
             "hotpixels_bayer_u16"))
        return false;
      cfa_src = reinterpret_cast<const ushort*>(d.raw_hot.ptr);
    }
    float4* demosaic = reinterpret_cast<float4*>(d.demosaic.ptr);
    if (info.is_xtrans) {
      XTransPrepUniforms xtu{};
      xtu.raw_width = info.raw_width;
      xtu.raw_height = info.raw_height;
      xtu.crop_left = info.crop_left + rp_l;
      xtu.crop_top = info.crop_top + rp_t;
      xtu.out_width = full_w;
      xtu.out_height = full_h;
      xtu.hl_enabled = state.highlights.enabled ? 1u : 0u;
      xtu.black.x = blk[0]; xtu.black.y = blk[1]; xtu.black.z = blk[2]; xtu.black.w = blk[3];
      xtu.wb_mul.x = wb[0]; xtu.wb_mul.y = wb[1]; xtu.wb_mul.z = wb[2]; xtu.wb_mul.w = 1.0f;
      xtu.white = white_lv;
      xtu.hl_clip = state.highlights.clip;
      xtu.rcd_inv_scale = rcd_inv;
      for (int y = 0; y < 6; ++y)
        for (int x = 0; x < 6; ++x) xtu.xtrans[y * 6 + x] = info.xtrans[y][x];
      if (!K(bt_hip_launch_xtrans_demosaic_f4(cfa_src, demosaic, &xtu, d.stream),
             "xtrans_demosaic_f4"))
        return false;
    } else {
      RawPrepFP32Uniforms rpu{};
      rpu.raw_width = info.raw_width;
      rpu.raw_height = info.raw_height;
      rpu.crop_left = info.crop_left + rp_l;
      rpu.crop_top = info.crop_top + rp_t;
      rpu.out_width = full_w;
      rpu.out_height = full_h;
      rpu.cfa_pattern = uint32_t(info.cfa);
      rpu.hl_enabled = state.highlights.enabled ? 1u : 0u;
      rpu.black.x = blk[0]; rpu.black.y = blk[1]; rpu.black.z = blk[2]; rpu.black.w = blk[3];
      rpu.wb_mul.x = wb[0]; rpu.wb_mul.y = wb[1]; rpu.wb_mul.z = wb[2]; rpu.wb_mul.w = 1.0f;
      rpu.white = white_lv;
      rpu.hl_clip = state.highlights.clip;
      rpu.rcd_inv_scale = rcd_inv;
      if (!K(bt_hip_launch_rawprepare_rcd_singlepass_sram_f4(cfa_src, demosaic, &rpu, d.stream),
             "rawprepare_rcd_singlepass_sram_f4"))
        return false;
    }
    stats.spatial_passes += 1u;
  }

  // HW: Stage 2 — EXIF flip + crop + scale into the working plane.
  // WHY: P31-1 — identity geometry (no EXIF flip, no crop, no viewport resample, sensor input)
  // WHY: would be a pure copy of the demosaic plane into the working plane: 383 MiB of
  // WHY: read+write that measured 11.63 ms on the gfx1103 24 MP t24.dng frame at the 66 GB/s
  // WHY: roof. The demosaic plane already IS the full-extent float4 surface, so the working
  // WHY: pointer simply borrows it: the later stages read that plane and write ping/pong, and
  // WHY: nothing reads d.demosaic again after this stage.
  const bool identity_geometry = !info.is_rgb_input && flip_mode == 0u && !state.crop.enabled &&
                                 work_w == full_w && work_h == full_h;
  if (identity_geometry) {
    cur = reinterpret_cast<float4*>(d.demosaic.ptr);
  } else {
    const FlipCropUniforms fcu = hipd::make_flipcrop_uniforms(full_w, full_h, work_w, work_h,
                                                             flip_mode, 0u, state.crop);
    const float4* src_full = info.is_rgb_input
                                 ? reinterpret_cast<const float4*>(d.raw_dev.ptr)
                                 : reinterpret_cast<const float4*>(d.demosaic.ptr);
    const bool fast_transpose = (flip_mode == 5u || flip_mode == 6u) && !state.crop.enabled &&
                                (work_w == full_h && work_h == full_w);
    if (!K(fast_transpose ? bt_hip_launch_flip_transpose_tiled_f4(src_full, cur, &fcu, d.stream)
                          : bt_hip_launch_flip_crop_scale_f4(src_full, cur, &fcu, d.stream),
           fast_transpose ? "flip_transpose_tiled_f4" : "flip_crop_scale_f4"))
      return false;
  }

  // HW: Stage 2.5 — geometry & lens (ashift homography, Brown-Conrady, TCA, vignette).
  if (state.ashift.enabled || state.lens.enabled || state.lens.auto_lens ||
      state.scalepixels.enabled) {
    AShiftLensUniforms alu{};
    bool need_geo = false, identity_geo = false;
    hipd::build_ashift_lens_uniforms(state, info, work_w, work_h, alu, need_geo, identity_geo);
    if (need_geo) {
      if (!K(bt_hip_launch_ashift_lens_warp_f4(cur, nxt, &alu, d.stream), "ashift_lens_warp_f4"))
        return false;
      advance(cur, nxt);
      stats.spatial_passes += 1u;
    }
    if (alu.lens_sharpness > 1e-4f) {
      if (!d.reserve(d.orig, work_px * sizeof(float) * 4u, false, d.ram_floor_mb,
                     "lens sharpness scratch", err))
        return false;
      LensSharpUniforms lsu{};
      lsu.width = work_w;
      lsu.height = work_h;
      lsu.strength = std::clamp(alu.lens_sharpness, 0.0f, 1.5f);
      float4* orig = reinterpret_cast<float4*>(d.orig.ptr);
      if (!K(bt_hip_launch_lens_radial_blur_h_f4(cur, orig, &lsu, d.stream),
             "lens_radial_blur_h_f4"))
        return false;
      if (!K(bt_hip_launch_lens_radial_sharpen_v_f4(cur, orig, nxt, &lsu, d.stream),
             "lens_radial_sharpen_v_f4"))
        return false;
      advance(cur, nxt);
      stats.spatial_passes += 2u;
    }
  }

  // HW: spatial correction chain (scene-linear, pre-colorin — the Metal spatial cache
  // HW: holds exactly this state, so the cache key and the stage order both survive).
  if (state.denoiseprofile.enabled || state.nlmeans.enabled) {
    const float str = state.denoiseprofile.enabled ? state.denoiseprofile.strength
                                                   : (state.nlmeans.strength * 0.02f);
    SpatialF32Uniforms du{};
    du.width = work_w;
    du.height = work_h;
    du.f0 = 0.002f * std::max(str, 0.1f);
    du.f1 = 0.0025f * str;
    du.f2 = 0.0015f * str;
    if (!K(bt_hip_launch_denoise_dual_sram_f4(cur, nxt, &du, d.stream), "denoise_dual_sram_f4"))
      return false;
    advance(cur, nxt);
    stats.spatial_passes += 1u;
  }
  if (state.cacorrectrgb.enabled || state.cacorrect.enabled) {
    CaCorrectRgbUniforms cau{};
    cau.width = work_w;
    cau.height = work_h;
    cau.radius = state.cacorrectrgb.enabled ? state.cacorrectrgb.radius : 4.0f;
    cau.strength = state.cacorrectrgb.enabled ? state.cacorrectrgb.strength : 0.75f;
    if (!K(bt_hip_launch_cacorrect_rgb_f4(cur, nxt, &cau, d.stream), "cacorrect_rgb_f4"))
      return false;
    advance(cur, nxt);
    stats.spatial_passes += 1u;
  }
  if (state.hazeremoval.enabled) {
    HazeUniforms hu{};
    hu.width = work_w;
    hu.height = work_h;
    hu.strength = state.hazeremoval.strength;
    hu.distance = state.hazeremoval.distance;
    hu.airlight.x = 0.95f; hu.airlight.y = 0.95f; hu.airlight.z = 0.98f; hu.airlight.w = 1.0f;
    if (!K(bt_hip_launch_hazeremoval_f4(cur, nxt, &hu, d.stream), "hazeremoval_f4")) return false;
    advance(cur, nxt);
    stats.spatial_passes += 1u;
  }
  auto run_local_contrast = [&](uint32_t mode, uint32_t radius, float f0, float f1, float f2,
                                float f3) -> bool {
    const LocalContrastUniforms lcu =
        hipd::make_local_contrast_uniforms(work_w, work_h, mode, radius, f0, f1, f2, f3);
    if (!K(bt_hip_launch_local_contrast_f4(cur, nxt, &lcu, d.stream), "local_contrast_f4"))
      return false;
    advance(cur, nxt);
    stats.spatial_passes += 1u;
    return true;
  };
  if (state.contrastntexture.enabled) {
    if (!run_local_contrast(0u, 4u, state.contrastntexture.gain_coarse,
                            state.contrastntexture.gain_medium,
                            state.contrastntexture.gain_fine, 0.04f))
      return false;
  }
  if (state.bilat.enabled) {
    const LocalContrastUniforms lcu =
        hipd::make_local_contrast_uniforms(work_w, work_h, 1u,
                                           uint32_t(std::clamp(state.bilat.mode, 1, 2)),
                                           state.bilat.detail, state.bilat.midtone,
                                           state.bilat.sigma_r, state.bilat.sigma_s);
    if (!K(bt_hip_launch_bilat_l1_1x2_f4(cur, nxt, &lcu, d.stream), "bilat_l1_1x2_f4"))
      return false;
    advance(cur, nxt);
    // WHY: Metal reports the separable bilateral as its two logical passes
    // WHY: (row then column), so the HIP engine counts the pair identically.
    stats.spatial_passes += 2u;
  }
  if (state.sharpen.enabled) {
    if (!run_local_contrast(2u, uint32_t(std::max(1.0f, state.sharpen.radius)),
                            state.sharpen.amount, state.sharpen.threshold, 0.0f, 0.08f))
      return false;
  }
  if (state.highpass.enabled) {
    if (!run_local_contrast(3u, 3u, state.highpass.contrast * 0.02f, 0.0f, 0.0f, 0.08f))
      return false;
  }
  if (state.lowpass.enabled) {
    if (!run_local_contrast(4u, uint32_t(std::clamp(state.lowpass.radius * 0.4f, 1.0f, 6.0f)),
                            state.lowpass.contrast, state.lowpass.brightness, 0.0f, 0.25f))
      return false;
  }
  if (state.soften.enabled) {
    if (!run_local_contrast(5u, 4u, state.soften.amount * 0.01f, 0.0f, 0.0f, 0.2f)) return false;
  }
  if (state.blurs.enabled) {
    BlurCensorUniforms bcu{};
    bcu.width = work_w;
    bcu.height = work_h;
    bcu.opacity = 1.0f;
    bcu.mode = (state.blurs.type == 1) ? 1u : 0u;
    bcu.radius = uint32_t(std::clamp(state.blurs.radius, 1, 12));
    bcu.angle_rad = state.blurs.angle * 3.14159265f / 180.0f;
    if (!K(bt_hip_launch_blurs_censor_f4(cur, nxt, dummy_f, &bcu, d.stream), "blurs_censor_f4"))
      return false;
    advance(cur, nxt);
    stats.spatial_passes += 1u;
  }

  // HW: Stage 1b ColorIn — camera RGB to scene-linear Rec2020 plus the DNG profile.
  auto prepare_colorin = [&]() -> bool {
    std::memcpy(d.cam_to_rec2020, info.cam_to_rec2020, sizeof(d.cam_to_rec2020));
    const DngColorProfile& prof = info.dng;
    float active_w1 = prof.frame_weight1;
    if (!info.is_rgb_input && prof.valid && prof.has_dual && state.temperature.override_wb) {
      float neutral[3];
      bool ok = true;
      for (int i = 0; i < 3; ++i) {
        const float gain = state.temperature.mul[i];
        if (!(gain > 1e-6f) || !std::isfinite(gain)) {
          ok = false;
          break;
        }
        neutral[i] = 1.0f / gain;
      }
      if (ok) {
        float m[9];
        if (dng_camera_to_rec2020(prof, neutral, m)) std::memcpy(d.cam_to_rec2020, m, sizeof(m));
        float cct = 0.0f, tint = 0.0f, w1 = 0.0f;
        if (dng_frame_solve(prof, neutral, cct, tint, w1)) active_w1 = w1;
      }
    }
    if (d.dng_bake_generation != d.raw_generation) {
      d.dng_has_hsm = d.dng_has_look = d.dng_has_tc = false;
      d.dng_hsm_weight = -1.0f;
      if (!info.is_rgb_input && prof.valid) {
        if (prof.has_look_table) {
          std::vector<float> look_rgba;
          if (dng_bake_look_table_f4(prof, look_rgba) && !look_rgba.empty()) {
            const size_t bytes = look_rgba.size() * sizeof(float);
            if (!d.reserve(d.dng_look, bytes, false, d.ram_floor_mb, "DNG look table", err))
              return false;
            if (!async_upload(d.dng_look, look_rgba.data(), bytes, "DNG look table"))
                return false;
            d.dng_has_look = true;
          }
        }
        if (prof.has_tone_curve) {
          float tc_lut[257];
          if (dng_bake_tone_curve_lut(prof, tc_lut)) {
            if (!d.reserve(d.dng_tc, sizeof(tc_lut), false, d.ram_floor_mb, "DNG tone curve", err))
              return false;
            if (!async_upload(d.dng_tc, tc_lut, sizeof(tc_lut), "DNG tone curve")) return false;
            d.dng_has_tc = true;
          }
        }
      }
      d.dng_bake_generation = d.raw_generation;
    }
    if (!info.is_rgb_input && prof.valid && prof.has_hue_sat_map &&
        (!d.dng_has_hsm || std::fabs(d.dng_hsm_weight - active_w1) > 1e-5f)) {
      std::vector<float> hsm_rgba;
      if (dng_bake_hue_sat_map_f4(prof, active_w1, hsm_rgba) && !hsm_rgba.empty()) {
        const size_t bytes = hsm_rgba.size() * sizeof(float);
        if (!d.reserve(d.dng_hsm, bytes, false, d.ram_floor_mb, "DNG hue/sat map", err))
          return false;
        if (!async_upload(d.dng_hsm, hsm_rgba.data(), bytes, "DNG hue/sat map")) return false;
        d.dng_has_hsm = true;
        d.dng_hsm_weight = active_w1;
      } else {
        d.dng_has_hsm = false;
        d.dng_hsm_weight = -1.0f;
      }
    }
    return true;
  };

  if (!info.is_rgb_input) {
    if (!prepare_colorin()) return false;
    // HW: ColorIn joins the fused pointwise segment as STAGE_COLORIN — the DNG profile
    // HW: lookup runs in registers ahead of every grading stage, exactly like Metal.
    if (!begin_stage(uint64_t(STAGE_COLORIN))) return false;
    hipd::fill_colorin_stage(d.cam_to_rec2020, info.dng, d.dng_has_hsm, d.dng_has_look,
                             d.dng_has_tc, false, seg_u);
  }

  // HW: grading — layer DAG when an explicit layer stack is present, else the op chain.
  // WHY: the layer DAG replaces the single-op grading stack exactly as in Metal: when
  // WHY: an explicit layer list is present, the standalone exposure / toneequal /
  // WHY: channelmixer / colorequal / colorbalancergb / lut3d ops below are not applied.
  const bool has_layers = !state.layers.empty();
  if (has_layers) {
    // WHY: the layer DAG reads the plane the spatial stages left, and its finish pass owns
    // WHY: the tail stages, so a pending colorin segment must land first — the same order
    // WHY: MetalEngine::execute uses before encode_layer_dag.
    if (!flush_seg()) return false;
    LayerDagPackContext pctx;
    pctx.width = work_w;
    pctx.height = work_h;
    pctx.flip_mode = flip_mode;
    pctx.crop_cx = state.crop.enabled ? state.crop.cx : 0.0f;
    pctx.crop_cy = state.crop.enabled ? state.crop.cy : 0.0f;
    pctx.crop_cw = state.crop.enabled ? state.crop.cw : 1.0f;
    pctx.crop_ch = state.crop.enabled ? state.crop.ch : 1.0f;
    LayerDagPacked packed;
    std::string perr;
    if (!layer_dag_pack_gpu(state.layers, pctx, packed, perr)) {
      err = "Layer DAG packing failed: " + perr;
      return false;
    }
    if (!packed.layers.empty()) {
      auto upload = [&](Impl::Buf& buf, const void* src, size_t bytes, const char* what) -> bool {
        if (bytes == 0u) return true;
        if (!d.reserve(buf, bytes, false, d.ram_floor_mb, what, err)) return false;
        // HW: P30-3 — the layer block rides the SDMA copy stream through pinned staging,
          // HW: so no synchronous hipMemcpy per buffer serialises the render.
          return async_upload(buf, src, bytes, what);
        };
      if (!upload(d.dag_layers, packed.layers.data(),
                  packed.layers.size() * sizeof(LayerGpuLayer), "layer DAG uniforms"))
        return false;
      if (!upload(d.dag_masks, packed.masks.data(),
                  packed.masks.size() * sizeof(MaskEvalUniforms), "layer DAG masks"))
        return false;
      if (!upload(d.dag_shapes, packed.shapes.data(),
                  packed.shapes.size() * sizeof(MaskShapeF32), "layer DAG mask shapes"))
        return false;
      if (!upload(d.dag_verts, packed.vertices.data(), packed.vertices.size() * sizeof(float),
                  "layer DAG mask vertices"))
        return false;
      if (!upload(d.dag_curves, packed.curve_luts.data(),
                  packed.curve_luts.size() * sizeof(float), "layer DAG curve LUT"))
        return false;
      if (!upload(d.dag_aux, packed.shape_aux.data(), packed.shape_aux.size() * sizeof(float),
                  "layer DAG mask shape aux"))
        return false;
      for (const auto& gl : packed.layers) {
        // WHY: a mask slot in the packed layer block means the mask runtime is required; the
        // WHY: earlier scan rejects active masks, so hitting this is a packing surprise and
        // WHY: must fail loud rather than render the layer unmasked.
        if ((gl.flags & LAYER_FLAG_MASK_BUFFER) != 0u) {
          err = "[HIP_OP_UNSUPPORTED] layer mask: the HIP backend has no mask runtime";
          return false;
        }
      }
      constexpr size_t kMaxGroup = 16u;
      const MaskEvalUniforms* masks_base =
          packed.masks.empty() ? reinterpret_cast<const MaskEvalUniforms*>(d.dummy.ptr)
                               : reinterpret_cast<const MaskEvalUniforms*>(d.dag_masks.ptr);
      const MaskShapeF32* shapes =
          packed.shapes.empty() ? reinterpret_cast<const MaskShapeF32*>(d.dummy.ptr)
                                : reinterpret_cast<const MaskShapeF32*>(d.dag_shapes.ptr);
      const float2* verts = packed.vertices.empty()
                                ? reinterpret_cast<const float2*>(d.dummy.ptr)
                                : reinterpret_cast<const float2*>(d.dag_verts.ptr);
      const float* curves =
          d.dag_curves.ptr ? reinterpret_cast<const float*>(d.dag_curves.ptr) : dummy_f;
      const float* aux = d.dag_aux.ptr ? reinterpret_cast<const float*>(d.dag_aux.ptr) : dummy_f;
      unsigned int* audit_ptr = reinterpret_cast<unsigned int*>(d.audit_dev.ptr);
      // WHY: the HIP layer_dag kernel has no LAYER_OP_LUT3D case (Metal splits it out for
      // WHY: the same reason), so a LUT3D layer is extracted into its own lut3d_apply_f4
      // WHY: pass exactly like MetalEngine::encode_layer_dag — never silently dropped.
      // WHY: The final layer group runs through layer_dag_finish_f4 with flags = 0 and
      // WHY: tail_sbits = 0: its colorin/tail/pack branches stay off, so it applies the same
      // WHY: layer stack and writes the linear float4 plane, leaving the unfused tonemapper,
      // WHY: grain, borders and colorout stages after it unchanged.
      size_t li_index = 0;
      while (li_index < packed.layers.size()) {
        if (packed.layers[li_index].op == uint32_t(LAYER_OP_LUT3D)) {
          const LayerInstance& li = state.layers[size_t(packed.source_index[li_index])];
          if (!ensure_lut3d(li.lut3d)) return false;
          const float opacity = li.mask.has_blend
                                    ? std::clamp(li.mask.blend.opacity / 100.0f, 0.0f, 1.0f)
                                    : 1.0f;
          const Lut3DUniforms lu = lut3d_uniforms(uint32_t(li.lut3d.colorspace), opacity);
          if (!K(bt_hip_launch_lut3d_apply_f4(cur, nxt, dummy_f,
                                              reinterpret_cast<const float4*>(d.lut.ptr),
                                              d.lut_dim, &lu, d.stream),
                 "lut3d_apply_f4"))
            return false;
          advance(cur, nxt);
          ++li_index;
          continue;
        }
        size_t run_end = li_index;
        while (run_end < packed.layers.size() && (run_end - li_index) < kMaxGroup &&
               packed.layers[run_end].op != uint32_t(LAYER_OP_LUT3D)) {
          ++run_end;
        }
        const size_t count = run_end - li_index;
        const bool last_group = (run_end >= packed.layers.size());
        LayerDagUniforms h{};
        h.width = work_w;
        h.height = work_h;
        h.layer_count = uint32_t(count);
        h.flip_mode = flip_mode;
        h.crop_cx = pctx.crop_cx;
        h.crop_cy = pctx.crop_cy;
        h.crop_cw = pctx.crop_cw;
        h.crop_ch = pctx.crop_ch;
        h.flags = 0u;
        h.tail_sbits = 0u;
        const LayerGpuLayer* layers =
            reinterpret_cast<const LayerGpuLayer*>(d.dag_layers.ptr) + li_index;
        const MaskEvalUniforms* masks =
            packed.masks.empty() ? masks_base : masks_base + li_index;
        if (last_group) {
          FusedPointwiseUniforms tail{};
          tail.width = work_w;
          tail.height = work_h;
          const float4* dng_hsm =
              d.dng_has_hsm ? reinterpret_cast<const float4*>(d.dng_hsm.ptr) : nullptr;
          const float4* dng_look =
              d.dng_has_look ? reinterpret_cast<const float4*>(d.dng_look.ptr) : nullptr;
          const float* dng_tc =
              d.dng_has_tc ? reinterpret_cast<const float*>(d.dng_tc.ptr) : nullptr;
          if (!K(bt_hip_launch_layer_dag_finish_f4(
                     cur, nxt, &h, layers, masks, shapes, verts, curves, dummy_f, dummy_f,
                     dummy_f, dummy_f, dummy_f, dummy_f, dummy_f, dummy_f, &tail, dng_hsm,
                     dng_look, dng_tc, audit_ptr, aux,
                     reinterpret_cast<float4*>(d.dummy.ptr), 0u, 0u, d.stream),
                 "layer_dag_finish_f4"))
            return false;
        } else {
          if (!K(bt_hip_launch_layer_dag_apply_f4(cur, nxt, &h, layers, masks, shapes, verts,
                                                  curves, dummy_f, dummy_f, dummy_f, dummy_f,
                                                  dummy_f, dummy_f, dummy_f, dummy_f, aux,
                                                  d.stream),
                 "layer_dag_apply_f4"))
            return false;
        }
        advance(cur, nxt);
        li_index = run_end;
      }
    }
  } else {
    // HW: multi-instance exposure (every enabled instance in authored order). A lone
    // HW: enabled instance joins the fused pointwise segment as STAGE_EXPOSURE; a real
    // HW: stack keeps one dispatch per instance.
    std::vector<ExposureParams> exp_list = state.exposure_instances;
    if (exp_list.empty() && state.exposure.enabled) exp_list.push_back(state.exposure);
    size_t exp_enabled_count = 0;
    for (const auto& ep : exp_list)
      if (ep.enabled) ++exp_enabled_count;
    // WHY: mirrors metal_engine.mm — the ToneEqualizer prefusion folds the first exposure
    // WHY: instance into the quarter-res luminance map only while the whole grading stack
    // WHY: still fits one fused pass, so both engines build the same map.
    const ExposureParams& exp0 =
        state.exposure_instances.empty() ? state.exposure : state.exposure_instances.front();
    const bool hdr_or_edr = state.colorout.hdr_pq || state.colorout.edr_linear ||
                            state.colorout.hdr_gainmap || state.colorout.clipping_zebras;
    const bool single_pass_eligible =
        (exp_enabled_count <= 1u) && (state.colorbalancergb_instances.size() <= 1u) &&
        (state.toneequal_instances.size() <= 1u) && !hdr_or_edr &&
        !(state.borders.enabled || state.enlargecanvas.enabled || state.lut3d.enabled ||
          state.export_masks);
    const bool exp0_partial =
        exp0.enabled && exp0.mask.has_blend && exp0.mask.blend.opacity < 99.99f;
    for (const auto& ep : exp_list) {
      if (!ep.enabled) continue;
      if (exp_enabled_count == 1u) {
        if (!begin_stage(uint64_t(STAGE_EXPOSURE))) return false;
        hipd::fill_exposure_stage(ep, /*has_mask=*/false, seg_u);
        continue;
      }
      // SAFETY: the standalone exposure kernel reads the camera-space plane, so every
      // SAFETY: pending stage (colorin above all) must land first — Metal folds STAGE_COLORIN
      // SAFETY: into its exposure batch for the same reason.
      if (!flush_seg()) return false;
      const ExposureInstUniforms u =
          hipd::make_exposure_uniforms(work_w, work_h, ep, /*has_mask=*/false);
      if (!K(bt_hip_launch_exposure_inst_f4(cur, nxt, nullptr, &u, d.stream), "exposure_inst_f4"))
        return false;
      advance(cur, nxt);
    }

    // HW: ToneEqualizer — quarter-res luminance map (extract -> filter H -> filter V ->
    // HW: bilinear apply), the exact Metal chain.
    std::vector<ToneEqualParams> te_list = state.toneequal_instances;
    if (te_list.empty() && state.toneequal.enabled) te_list.push_back(state.toneequal);
    size_t enabled_te_count = 0;
    const ToneEqualParams* te_first_enabled = nullptr;
    for (const auto& te : te_list) {
      if (!te.enabled) continue;
      ++enabled_te_count;
      if (te_first_enabled == nullptr) te_first_enabled = &te;
    }
    const bool te_prefusible =
        enabled_te_count == 1u && te_first_enabled != nullptr &&
        !(te_first_enabled->mask.has_blend && te_first_enabled->mask.blend.opacity < 99.99f);
    const uint32_t te_w = std::max(1u, (work_w + 3u) / 4u);
    const uint32_t te_h = std::max(1u, (work_h + 3u) / 4u);
    for (const auto& te : te_list) {
      if (!te.enabled) continue;
      // WHY: Metal extracts the prefused map straight off the plane the spatial stages left
      // WHY: (ahead of colorin/exposure) and folds the first exposure's EV and black into
      // WHY: it; the non-prefused path drains the segment first. Both engines must build the
      // WHY: same map to stay inside dE2000 p99 <= 0.05, so the condition mirrors
      // WHY: metal_engine.mm exactly.
      const bool te_prefused =
          single_pass_eligible && enabled_te_count == 1u && te_prefusible && !exp0_partial;
      if (!te_prefused && !flush_seg()) return false;
      const float eff_boost = te.exposure_boost + (te_prefused && exp0.enabled ? exp0.ev : 0.0f);
      const float eff_black = (te_prefused && exp0.enabled) ? exp0.black : 0.0f;
      const size_t map_bytes = size_t(te_w) * te_h * sizeof(float);
      if (!d.reserve(d.te_a, map_bytes, false, d.ram_floor_mb, "ToneEqualizer map", err))
        return false;
      if (!d.reserve(d.te_b, map_bytes, false, d.ram_floor_mb, "ToneEqualizer map", err))
        return false;
      if (!d.reserve(d.te_v, size_t(te_w) * te_h * sizeof(float) * 4u, false, d.ram_floor_mb,
                     "ToneEqualizer map", err))
        return false;
      if (!d.reserve(d.te_map, map_bytes, false, d.ram_floor_mb, "ToneEqualizer map", err))
        return false;
      SpatialF32Uniforms tu{};
      tu.width = work_w;
      tu.height = work_h;
      tu.param0 = te_w;
      tu.param1 = te_h;
      tu.f0 = eff_boost;
      tu.f1 = eff_black;
      if (!K(bt_hip_launch_toneequal_q4_extract_f4(cur, reinterpret_cast<float*>(d.te_a.ptr), &tu,
                                                  d.stream),
             "toneequal_q4_extract_f4"))
        return false;
      ToneEqUniforms tbu{};
      tbu.full_w = work_w;
      tbu.full_h = work_h;
      tbu.map_w = te_w;
      tbu.map_h = te_h;
      tbu.exposure_boost = te.exposure_boost;
      tbu.sigma_range = std::max(0.25f, te.smoothing);
      if (!K(bt_hip_launch_toneequal_filter_q4_h(reinterpret_cast<const float*>(d.te_a.ptr),
                                                 reinterpret_cast<float*>(d.te_b.ptr), &tbu,
                                                 d.stream),
             "toneequal_filter_q4_h"))
        return false;
      if (!K(bt_hip_launch_toneequal_filter_q4_v(reinterpret_cast<const float*>(d.te_b.ptr),
                                                 reinterpret_cast<float4*>(d.te_v.ptr), &tbu,
                                                 d.stream),
             "toneequal_filter_q4_v"))
        return false;
      // WHY: toneequal_filter_q4_v writes the R32Float map the Metal path samples as a
      // WHY: texture (lum_ev in .x, 4 floats per texel); toneequal_apply_f4 samples a flat
      // WHY: one-float-per-texel map, so the red channel is packed with one pitched copy.
      if (hipMemcpy2DAsync(d.te_map.ptr, size_t(te_w) * sizeof(float), d.te_v.ptr,
                           size_t(te_w) * sizeof(float) * 4u, size_t(te_w) * sizeof(float), te_h,
                           hipMemcpyDeviceToDevice, d.stream) != hipSuccess) {
        err = "[HIP_COPY_FAILED] ToneEqualizer map pack";
        return false;
      }
      // HW: the bilinear apply is STAGE_TONEEQUAL inside the fused segment, which samples
      // HW: the packed quarter-res map exactly the way toneequal_apply_f4 did.
      if (!begin_stage(uint64_t(STAGE_TONEEQUAL))) return false;
      hipd::fill_toneequal_stage(te, seg_u);
      seg_te_map = reinterpret_cast<const float*>(d.te_map.ptr);
      seg_te_w = te_w;
      seg_te_h = te_h;
      stats.spatial_passes += 1u;
    }

    if (state.channelmixerrgb.enabled) {
      if (!begin_stage(uint64_t(STAGE_CHANNELMIXER))) return false;
      hipd::fill_channelmixer_stage(state.channelmixerrgb, seg_u);
    }

    if (state.lut3d.enabled) {
      // WHY: the fused kernel has no LUT3D stage, so a 3D LUT stays its own dispatch and
      // WHY: the pending segment must land first — Metal's fused segment flushes for the
      // WHY: same reason.
      if (!flush_seg()) return false;
      if (!ensure_lut3d(state.lut3d)) return false;
      d.lut_colorspace = state.lut3d.colorspace;
      const Lut3DUniforms lu = lut3d_uniforms(uint32_t(state.lut3d.colorspace), 1.0f);
      if (!K(bt_hip_launch_lut3d_apply_f4(cur, nxt, dummy_f,
                                          reinterpret_cast<const float4*>(d.lut.ptr), d.lut_dim,
                                          &lu, d.stream),
             "lut3d_apply_f4"))
        return false;
      advance(cur, nxt);
    }

    if (state.colorequal.enabled) {
      if (!begin_stage(uint64_t(STAGE_COLOREQUAL))) return false;
      hipd::fill_colorequal_stage(state.colorequal, seg_u);
    }

    // HW: multi-instance ColorBalanceRGB. A lone enabled instance joins the fused segment
    // HW: as STAGE_COLORBALANCERGB; a real stack keeps one dispatch per instance.
    std::vector<ColorBalanceRGBParams> cb_list = state.colorbalancergb_instances;
    if (cb_list.empty() && state.colorbalancergb.enabled) cb_list.push_back(state.colorbalancergb);
    size_t cb_enabled_count = 0;
    for (const auto& cb : cb_list)
      if (cb.enabled) ++cb_enabled_count;
    for (const auto& cb : cb_list) {
      if (!cb.enabled) continue;
      if (cb_enabled_count == 1u) {
        if (!begin_stage(uint64_t(STAGE_COLORBALANCERGB))) return false;
        hipd::fill_colorbalancergb_stage(cb, false, seg_u);
        continue;
      }
      // SAFETY: the standalone colour-balance kernel reads the graded plane, so every pending
      // SAFETY: stage (colorin, exposure, toneequal, channelmixer, colorequal) must land first.
      if (!flush_seg()) return false;
      const ColorBalanceRGBUniforms u =
          hipd::make_colorbalancergb_uniforms(work_w, work_h, cb, false);
      if (!K(bt_hip_launch_colorbalancergb_inst_f4(cur, nxt, nullptr, &u, d.stream),
             "colorbalancergb_inst_f4"))
        return false;
      advance(cur, nxt);
    }
  }

  // HW: view transform in Metal stage order — sigmoid, then AgX, then filmicrgb — as
  // HW: STAGE_SIGMOID / STAGE_AGX / STAGE_FILMICRGB inside the fused pointwise segment.
  const bool allow_tonemappers = !(state.colorout.hdr_pq || state.colorout.edr_linear);
  // WHY: the view transforms are one block for the segment (Metal folds them into the same
  // WHY: fused pipeline), so the block is probed first and only admitted when it fits under
  // WHY: the stage cap; a full segment flushes before the block is filled.
  FusedPointwiseUniforms tail_probe{};
  const uint32_t tail_bits = hipd::fill_view_tail_stages(state, allow_tonemappers, tail_probe);
  if (!begin_block(uint64_t(tail_bits))) return false;
  if (tail_bits != 0u) (void)hipd::fill_view_tail_stages(state, allow_tonemappers, seg_u);
  if (state.grain.enabled || state.dither.enabled) {
    if (!begin_stage(uint64_t(STAGE_GRAIN_DITHER))) return false;
    hipd::fill_grain_dither_stage(state, pack_16bit, seg_u);
  }

  // HW: borders / enlarge canvas — scene-linear, ahead of the output transform.
  uint32_t out_w = work_w, out_h = work_h;
  float4* final_f4 = cur;
  if (border_path) {
    // SAFETY: flush_seg() advances cur to the newly written plane, so final_f4 must be
    // SAFETY: refreshed afterwards or borders_enlarge_f4 resamples pre-segment pixels.
    if (!flush_seg()) return false;
    final_f4 = cur;
    uint32_t nw = 0, nh = 0;
    const BordersUniforms bu = hipd::make_borders_uniforms(state, work_w, work_h, &nw, &nh);
    if (!d.reserve(d.borders, size_t(nw) * nh * sizeof(float) * 4u, false, d.ram_floor_mb,
                   "border plane", err))
      return false;
    float4* bbuf = reinterpret_cast<float4*>(d.borders.ptr);
    if (!K(bt_hip_launch_borders_enlarge_f4(final_f4, bbuf, &bu, d.stream),
           "borders_enlarge_f4"))
      return false;
    final_f4 = bbuf;
    out_w = nw;
    out_h = nh;
  }

  // HW: ColorOut pack16 / pack8 into pinned zero-copy memory, the GPU NaN/Inf audit and the
  // HW: 1024-bin live scopes histogram.
  // HW: P31-1 — with fusion on (the default) the colorout stage joins the final pointwise
  // HW: segment, so the graded plane is read ONCE: the pack writes the pinned output surface
  // HW: and the scope bins come out of the same dispatch instead of a second full-frame pass
  // HW: plus 24 M global atomicAdd()s. With fusion off, when a border/enlarge plane sits
  // HW: between the grade and the output, or when the caller also wants the scene-linear
  // HW: plane, the standalone colorout_pack* + compute_scopes_f4 pair runs instead and is the
  // HW: A/B reference: same pixels (bit for bit) and the same 1024-bin histogram, one dispatch
  // HW: more.
  // WHY: P31-1 — the fused pack evaluates the whole segment in registers and writes ONLY the
  // WHY: packed surface: it never materialises the graded float4 plane. A caller that also
  // WHY: asks for the scene-linear payload (hdr_pq / edr_linear / hdr_gainmap) therefore has to
  // WHY: take the standalone path, where flush_seg() lands the grade in cur and the pack, the
  // WHY: scopes and the readback all read that one plane.
  const bool want_linear = state.colorout.hdr_pq || state.colorout.edr_linear ||
                           state.colorout.hdr_gainmap;
  const ColorOutUniforms cou = hipd::make_colorout_uniforms(state, out_w, out_h, true);
  unsigned int* audit = reinterpret_cast<unsigned int*>(d.audit_dev.ptr);
  unsigned int* scope_hist = reinterpret_cast<unsigned int*>(d.hist_dev.ptr);
  const bool fused_pack = state.enable_fusion && !border_path && !want_linear;
  if (fused_pack) {
    // WHY: the pack stage is admitted through begin_stage(), so a segment already at the
    // WHY: stage cap flushes first and the colorout stage never rides a dispatch that does
    // WHY: not own the graded frame's producer stage.
    if (!begin_stage(pack_16bit ? uint64_t(STAGE_COLOROUT_PACK16)
                                : uint64_t(STAGE_COLOROUT_PACK8)))
      return false;
    hipd::fill_colorout_stage(state, seg_u, true);
    seg_u.width = out_w;
    seg_u.height = out_h;
    if (!flush_seg()) return false;
    // SAFETY: with !want_linear no scene-linear readback runs below, so nothing consumes
    // SAFETY: final_f4 on this path; cur still points at whatever plane the segment read (the
    // SAFETY: pre-segment plane when other stages rode the same dispatch) and the packed
    // SAFETY: surface — the only output of a fused pack — is the kernel's own result.
  } else {
    if (!flush_seg()) return false;
    if (!border_path) final_f4 = cur;
    if (pack_16bit) {
      if (!K(bt_hip_launch_colorout_pack16_f4(final_f4,
                                              reinterpret_cast<ushort4*>(d.out_pack.ptr), audit,
                                              &cou, d.stream),
             "colorout_pack16_f4"))
        return false;
    } else {
      if (!K(bt_hip_launch_colorout_pack8_f4(final_f4, reinterpret_cast<uchar4*>(d.out_pack.ptr),
                                             audit, &cou, d.stream),
             "colorout_pack8_f4"))
        return false;
    }
    // HW: live GPU scopes — 1024-bin R/G/B/luma histogram over the final frame.
    if (!K(bt_hip_launch_compute_scopes_f4(final_f4, scope_hist, &cou, d.stream),
           "compute_scopes_f4"))
      return false;
  }

  // HW: scene-linear HDR payload, read back only when the caller asked for one.
  if (want_linear) {
    const size_t bytes = size_t(out_w) * out_h * sizeof(float) * 4u;
    if (!d.reserve(d.hdr_linear, bytes, true, d.ram_floor_mb, "linear HDR plane", err))
      return false;
    if (hipMemcpyAsync(d.hdr_linear.ptr, final_f4, bytes, hipMemcpyDeviceToHost, d.stream) !=
        hipSuccess) {
      err = "[HIP_COPY_FAILED] linear HDR readback";
      return false;
    }
  }

  if (hipEventRecord(d.ev_stop, d.stream) != hipSuccess) {
    err = "[HIP_UNAVAILABLE] hipEventRecord(stop) failed";
    return false;
  }
  // SAFETY: P30-3 — the stop event is exactly the barrier the readback needs: the pinned
  // SAFETY: output surface is valid the moment ev_stop retires, with no device-wide sync.
  if (hipEventSynchronize(d.ev_stop) != hipSuccess) {
    err = std::string("[HIP_SYNC_FAILED] ") + hipGetErrorString(hipGetLastError());
    return false;
  }
  float gpu_ms = 0.0f;
  if (hipEventElapsedTime(&gpu_ms, d.ev_start, d.ev_stop) == hipSuccess && gpu_ms > 0.0f) {
    stats.gpu_ms = double(gpu_ms);
  }
  // HW: P30-3 — the 8-byte audit readback is a DMA on the copy stream into pinned host
  // HW: memory, waited on its own event instead of a second device-wide barrier. P31-1 — the
  // HW: finished 4 KiB scope histogram rides the same copy stream ahead of that one event, so
  // HW: copy_scopes_histogram() reads host memory that is already valid: no atomicAdd() ever
  // HW: runs against a host page, and the readback costs one 4 KiB DMA instead of 24 M of them.
  if (hipMemcpyAsync(d.audit_host.ptr, d.audit_dev.ptr, sizeof(uint32_t) * 2u,
                     hipMemcpyDeviceToHost, d.copy_stream) != hipSuccess) {
    err = "[HIP_COPY_FAILED] NaN/Inf audit readback";
    return false;
  }
  if (hipMemcpyAsync(d.hist_host.ptr, d.hist_dev.ptr, sizeof(uint32_t) * 1024u,
                     hipMemcpyDeviceToHost, d.copy_stream) != hipSuccess) {
    err = "[HIP_COPY_FAILED] scope histogram readback";
    return false;
  }
  if (hipEventRecord(d.ev_audit, d.copy_stream) != hipSuccess ||
      hipEventSynchronize(d.ev_audit) != hipSuccess) {
    err = "[HIP_COPY_FAILED] NaN/Inf audit readback event";
    return false;
  }
  const uint32_t* ap = static_cast<const uint32_t*>(d.audit_host.ptr);
  // WHY: the audit counters are the engine's non-finite report, never a silent pass:
  // WHY: a caller that reads nan_count/inf_count > 0 knows the frame carried them.
  stats.nan_count = ap[0];
  stats.inf_count = ap[1];

  d.out_w = out_w;
  d.out_h = out_h;
  d.linear_hdr_valid = want_linear;
  stats.out_width = out_w;
  stats.out_height = out_h;
  stats.peak_rss_mb = bt::platform::current_rss_mb();
  stats.wall_ms = now_ms() - t_wall0;
  return true;
}

}  // namespace bt

