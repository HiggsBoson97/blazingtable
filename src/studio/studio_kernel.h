#pragma once

// Studio Kernel — ONE headless owner of the GPU pipeline that drives the Desktop
// app (via the C ABI) and `blazingtable agent` equally.
//
// Ownership rules:
//   * The kernel owns exactly one MTLDevice + one MTLCommandQueue. Every
//     per-document MetalEngine is created with init_shared() on that device and
//     gets the SAME decoded RAW buffer via set_preloaded_raw(), so one
//     load_raw_zero_copy() per unique source is shared by every branch, engine
//     and render (decode_count == 1, identical CFA buffer address).
//   * Grades are immutable, content-addressed objects (grade_graph.h). Every
//     render re-lowers the commit's graph into a PipeState with
//     lower_graph_to_pipestate() — exactly the code path the .btgrade exporter
//     uses — then executes it through MetalEngine. No render state is retained
//     between renders, so a render can never observe another branch's grade.
//   * ViewOptions (EDR, zebras, soft-proof, zoom) are display-only. They are
//     applied to the *lowered PipeState copy* used for a live drawable render
//     and are NEVER written into the store, the ledger or an export.
//   * render_key = SHA-256(grade graph root + source content hash + OutputSpec),
//     pixels_sha256 = SHA-256 of the pre-encode output pixel buffer,
//     file_sha256 = SHA-256 of the encoded file on disk.
//
// This header is deliberately PIMPL so it leaks no Objective-C type and can be
// included from plain C++ translation units.

#include "core/types.h"
#include "studio/grade_graph.h"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace bt {
namespace studio {

// ---------------------------------------------------------------------------
// Typed, self-correcting error surface
// ---------------------------------------------------------------------------
enum class RpcError {
  Ok = 0,
  UnknownMethod,
  UnknownField,
  InvalidParam,
  RevisionConflict,
  DocNotFound,
  BranchNotFound,
  CommitNotFound,
  GradeUnsupportedConstruct,
  DecodeFailed,
  ExportFailed,
  RenderFailed,
  ModelNotInstalled,
  StoreFailure,
  Internal,
};

const char* rpc_error_name(RpcError e);
int rpc_error_json_code(RpcError e);  // JSON-RPC 2.0 numeric code
const char* rpc_error_hint(RpcError e);

struct RpcResponse {
  bool ok = false;
  std::string id_json = "null";  // echoed request id (JSON text)
  std::string result_json = "null";
  RpcError error = RpcError::Ok;
  std::string error_message;
  std::vector<std::string> hints;  // self-correcting next steps
  bool is_notification = false;    // request had no id -> no reply expected
};

// ---------------------------------------------------------------------------
// Render products
// ---------------------------------------------------------------------------
// Quantitative optical telemetry of one rendered output buffer (doc.inspect and
// `render` with include_metrics). Everything is measured on the same pixels the
// caller can hash/export, so an agent can reason about clipping, focus and
// noise without downloading an image.
struct RenderMetrics {
  float p01 = 0.0f;              // luma percentiles, normalized [0..1]
  float p05 = 0.0f;
  float p50 = 0.0f;
  float p95 = 0.0f;
  float p99 = 0.0f;
  float highlight_clip_pct = 0.0f;  // % of sampled pixels at/above 0.995 luma
  float shadow_clip_pct = 0.0f;     // % of sampled pixels at/below 0.005 luma
  float sharpness = 0.0f;           // normalized Laplacian focus score [0..1]
  float noise_estimate = 0.0f;      // robust white-noise sigma estimate [0..1]
  uint32_t nan_count = 0;
  uint32_t inf_count = 0;
  uint32_t samples = 0;  // pixels actually sampled (bounded-memory readback)
};

struct RenderResult {
  bool ok = false;
  std::string doc_id;
  std::string branch;
  std::string commit;
  std::string graph_hash;
  std::string render_key;
  std::string pixels_sha256;
  std::string file_sha256;
  std::string source_hash;
  std::string output_path;
  uint32_t width = 0;
  uint32_t height = 0;
  uint32_t bit_depth = 0;
  bool pack16 = false;
  bool view_display_only = false;  // a view was supplied but is display-only
  bool has_roi = false;            // output.roi cropped this render
  std::array<float, 4> roi{{0.0f, 0.0f, 1.0f, 1.0f}};
  bool has_metrics = false;        // `metrics` below was computed
  RenderMetrics metrics;
  double timing_ms = 0.0;
  double gpu_ms = 0.0;
  double export_ms = 0.0;
  // Warm-AI stage timings of this render: SAM 3.1 image encoder / prompt /
  // BiRefNet v2, plus the Ansel, SCUNet and RealPLKSR runner times.
  double ai_mask_ms = 0.0;
  double ai_mask_image_encoder_ms = 0.0;
  double ai_mask_prompt_ms = 0.0;
  double ai_mask_birefnet_ms = 0.0;
  double ai_mask_disk_load_ms = 0.0;
  bool ai_mask_disk_cache_hit = false;
  bool ai_mask_birefnet_disk_cache_hit = false;
  double ai_raw_denoise_ms = 0.0;
  double ai_rgb_denoise_ms = 0.0;
  double ai_upscale_ms = 0.0;
  uint32_t dispatches = 0;
  uint32_t fused_ops = 0;
  uint32_t nan_count = 0;
  uint32_t inf_count = 0;
  bool icc_embedded = false;  // a real ICC profile is present in the written file
  uint64_t decode_count = 0;
  std::string cfa_ptr;
  std::string source_identity;  // path-free content hash of the source
};

// ---------------------------------------------------------------------------
// StudioKernel
// ---------------------------------------------------------------------------
class StudioKernel {
 public:
  StudioKernel();
  ~StudioKernel();

  // `metallib_path` may be empty -> resolve_metallib_path() default.
  // `store_dir` is the content-addressed store root (docs live in <store>/docs).
  bool init(const std::string& metallib_path, const std::string& store_dir, std::string& err);
  bool initialized() const;

  const std::string& store_dir() const;
  std::string metallib_path() const;

  // Total load_raw_zero_copy() calls performed by this kernel. Proves the
  // decoded-RAW cache is shared (1 per unique source).
  uint64_t decode_count() const;

  // Bounded LRU decoded-source cache (Stage 2b). `max_cached_sources` is a hard
  // cap on resident decoded sources (0 = unlimited); `cache_mb` adds an optional
  // byte budget on top of it (0 = no extra byte cap). Eviction is
  // least-recently-used and always keeps the currently active source resident,
  // so Unified-Memory allocations (MTLBuffer/MTLTexture) stay bounded while a
  // re-opened/re-rendered doc transparently re-decodes and re-attaches.
  void set_cache_limits(uint32_t max_cached_sources, uint64_t cache_mb);
  uint32_t max_cached_sources() const;
  uint64_t cache_mb() const;
  uint64_t cache_evictions() const;

  // Typed dispatch: parses `req_json` (JSON-RPC 2.0 single request) and returns
  // the structured response. Fully self-correcting: every failure carries a
  // typed code plus hints.
  RpcResponse handle(const std::string& req_json);

  // Wire dispatch: full JSON-RPC 2.0 response text ("" for notifications).
  std::string dispatch_rpc(const std::string& req_json);

  // Invokes a method with already-parsed JSON arguments (used by `blazingtable
  // agent --rpc` and the C ABI, both of which already hold a params object).
  std::string dispatch_method(const std::string& method, const std::string& params_json,
                              const std::string& id_json);

  // Live drawable rendering. ViewOptions never touch the store/ledger/export.
  bool render_to_texture(const std::string& doc_id, const std::string& ref_or_commit,
                         void* mtl_texture, const ViewOptions& view, PipeStats& out_stats,
                         std::string& err);

  // Live drawable rendering of the unedited camera-normal baseline, used by
  // hold-to-compare and the split wipe. Geometry (EXIF/flip) is taken from the
  // checked-out branch head so the two halves of a wipe always align; the grade
  // is replaced by a neutral 0 EV exposure + AgX base curve. Display-only: it
  // mutates neither the store, the ledger, a .btgrade nor an export.
  bool render_original_to_texture(const std::string& doc_id, void* mtl_texture,
                                  const ViewOptions& view, PipeStats& out_stats, std::string& err);

  // 1024-bin RGB/luma histogram of the most recent drawable render.
  bool copy_scopes_histogram(uint32_t out_hist1024[1024]);

  // P18 Track C — borrowed live GPU scope texture (0=vectorscope 256x256,
  // 1=waveform 256x128, 2=parade 384x128) on the kernel's MTLLDevice, zero copy.
  void* scope_texture(int32_t kind);
  // P18 Track C — GPU-accumulated scope metrics of the most recent drawable render.
  bool scope_metrics(ScopeMetrics& out);

  // Raw MTLDevice handle (bridged void*) for the SwiftUI MTKView integration.
  void* mtl_device() const;
  void* mtl_queue() const;

  // JSON catalogue used by `studio.describe` and `blazingtable agent --describe`.
  std::string describe_json() const;
  std::string methods_json() const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

// Exposed so the agent CLI, the C ABI and the tests agree on one method list.
std::string studio_methods_json();

}  // namespace studio
}  // namespace bt
