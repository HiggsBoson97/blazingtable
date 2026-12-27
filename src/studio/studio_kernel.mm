/// Studio Kernel (Stage 2) — public façade.
//
// One MTLDevice + one MTLCommandQueue + one decoded-RAW source cache for the
// whole process. Every document gets its own MetalEngine (init_shared) and its
// own content-addressed StudioStore + EditLedger, but the sensor buffer is
// shared, so one load_raw_zero_copy() feeds every branch and every render.
//
/// The implementation lives in the split studio_kernel_* translation units:
///   studio_json.mm             RPC error tables, strict JSON + file helpers
///   studio_source.mm           source metrics, metadata and the decoded-RAW cache
///   studio_graph.mm            graph parsing, commits, output validation
///   studio_handlers_core.mm    doc/branch, grade/ledger, analysis, batch
///   studio_handlers_media.mm   AI/cache, render/export, registry, dispatch

#include "studio/studio_kernel_internal.h"

namespace bt {
namespace studio {

// ---------------------------------------------------------------------------
// Public StudioKernel API
// ---------------------------------------------------------------------------
StudioKernel::StudioKernel() : impl_(std::make_unique<Impl>()) {}
StudioKernel::~StudioKernel() = default;

bool StudioKernel::init(const std::string& metallib_path, const std::string& store_dir, std::string& err) {
  err.clear();
  if (!impl_) return false;
  impl_->device = MTLCreateSystemDefaultDevice();
  if (!impl_->device) {
    err = "METAL_INIT_FAILED: no Metal device available";
    return false;
  }
  impl_->queue = [impl_->device newCommandQueue];
  if (!impl_->queue) {
    err = "METAL_INIT_FAILED: cannot create a command queue";
    return false;
  }
  impl_->metallib = bt::resolve_metallib_path(metallib_path);
  impl_->store_dir = store_dir.empty() ? std::string("./studio-store") : store_dir;
  std::error_code ec;
  fs::create_directories(impl_->store_dir, ec);
  if (ec) {
    err = "STORE_FAILURE: cannot create store dir: " + ec.message();
    return false;
  }
  return true;
}

bool StudioKernel::initialized() const { return impl_ && impl_->device && impl_->queue; }
const std::string& StudioKernel::store_dir() const {
  static const std::string empty;
  return impl_ ? impl_->store_dir : empty;
}
std::string StudioKernel::metallib_path() const { return impl_ ? impl_->metallib : std::string(); }
uint64_t StudioKernel::decode_count() const { return impl_ ? impl_->decode_count : 0; }

void StudioKernel::set_cache_limits(uint32_t max_cached_sources, uint64_t cache_mb) {
  if (!impl_) return;
  std::lock_guard<std::mutex> lk(impl_->mu);
  impl_->max_cached_sources = max_cached_sources;
  impl_->cache_mb = cache_mb;
  impl_->enforce_cache_limits(std::string());
}

uint32_t StudioKernel::max_cached_sources() const { return impl_ ? impl_->max_cached_sources : 0; }
uint64_t StudioKernel::cache_mb() const { return impl_ ? impl_->cache_mb : 0; }
uint64_t StudioKernel::cache_evictions() const { return impl_ ? impl_->evictions : 0; }
void* StudioKernel::mtl_device() const {
  return (impl_ && impl_->device) ? (__bridge void*)impl_->device : nullptr;
}
void* StudioKernel::mtl_queue() const {
  return (impl_ && impl_->queue) ? (__bridge void*)impl_->queue : nullptr;
}

RpcResponse StudioKernel::handle(const std::string& req_json) {
  RpcResponse r;
  if (!impl_ || !impl_->device) {
    r.ok = false;
    r.error = RpcError::Internal;
    r.error_message = "INTERNAL: kernel not initialized";
    r.result_json = impl_ ? impl_->error_json(r.error, r.error_message, "null", {}) : "null";
    return r;
  }
  std::lock_guard<std::mutex> lk(impl_->mu);
  NSError* jerr = nil;
  id parsed = [NSJSONSerialization JSONObjectWithData:
                                     [NSData dataWithBytes:req_json.data() length:req_json.size()]
                                                 options:0
                                                   error:&jerr];
  if (!parsed || ![parsed isKindOfClass:[NSDictionary class]]) {
    r.ok = false;
    r.error = RpcError::InvalidParam;
    r.error_message = "INVALID_PARAM: request is not a JSON object";
    r.result_json = impl_->error_json(r.error, r.error_message, "null",
                                     {"send a JSON-RPC 2.0 object {\"method\":..., \"params\":{...}}"});
    return r;
  }
  return impl_->handle_impl((NSDictionary*)parsed);
}

std::string StudioKernel::dispatch_rpc(const std::string& req_json) {
  const RpcResponse r = handle(req_json);
  if (r.is_notification) return std::string();
  return r.result_json;
}

std::string StudioKernel::dispatch_method(const std::string& method, const std::string& params_json,
                                         const std::string& id_json) {
  if (!impl_ || !impl_->device) {
    return impl_ ? impl_->error_json(RpcError::Internal, "INTERNAL: kernel not initialized", id_json, {})
                 : std::string("null");
  }
  std::lock_guard<std::mutex> lk(impl_->mu);
  NSDictionary* params = nil;
  if (!params_json.empty() && params_json != "null") {
    NSError* jerr = nil;
    id parsed = [NSJSONSerialization JSONObjectWithData:
                                       [NSData dataWithBytes:params_json.data() length:params_json.size()]
                                                   options:0
                                                     error:&jerr];
    if (parsed && [parsed isKindOfClass:[NSDictionary class]]) params = (NSDictionary*)parsed;
  }
  return impl_->call_method(method, params, id_json);
}

bool StudioKernel::render_to_texture(const std::string& doc_id, const std::string& ref_or_commit,
                                    void* mtl_texture, const ViewOptions& view, PipeStats& out_stats,
                                    std::string& err) {
  return impl_ && impl_->render_texture(doc_id, ref_or_commit, mtl_texture, view, false, out_stats, err);
}

bool StudioKernel::render_original_to_texture(const std::string& doc_id, void* mtl_texture,
                                             const ViewOptions& view, PipeStats& out_stats,
                                             std::string& err) {
  return impl_ && impl_->render_texture(doc_id, std::string(), mtl_texture, view, true, out_stats, err);
}

bool StudioKernel::copy_scopes_histogram(uint32_t out_hist1024[1024]) {
  if (!impl_ || !out_hist1024) return false;
  std::lock_guard<std::mutex> lk(impl_->mu);
  auto it = impl_->docs.find(impl_->last_rendered_doc);
  if (it == impl_->docs.end() || !it->second->engine) return false;
  return it->second->engine->copy_scopes_histogram(out_hist1024);
}

// P18 Track C — borrowed live scope textures + GPU scope metrics.
void* StudioKernel::scope_texture(int32_t kind) {
  if (!impl_) return nullptr;
  std::lock_guard<std::mutex> lk(impl_->mu);
  auto it = impl_->docs.find(impl_->last_rendered_doc);
  if (it == impl_->docs.end() || !it->second->engine) return nullptr;
  return it->second->engine->scope_texture(kind);
}

bool StudioKernel::scope_metrics(ScopeMetrics& out) {
  if (!impl_) return false;
  std::lock_guard<std::mutex> lk(impl_->mu);
  auto it = impl_->docs.find(impl_->last_rendered_doc);
  if (it == impl_->docs.end() || !it->second->engine) return false;
  if (!it->second->engine->scope_metrics(out)) return false;
  // WHY: these GPU metric floats cross the Swift/JSON boundary (Scopes inspector); a
  /// non-finite or negative value would serialise as invalid JSON or draw a NaN path in
  /// SwiftUI, so the façade reports the metrics as unavailable under the no-NaN/Inf
  /// contract instead of handing garbage to the UI.
  const float metrics[7] = {out.vectorscope_skin_line_pct, out.vectorscope_mean_hue_deg,
                           out.vectorscope_mean_chroma, out.gamut_out_of_gamut_pct,
                           out.luma_min, out.luma_p50, out.luma_max};
  for (int i = 0; i < 7; ++i) {
    const float v = metrics[i];
    if (!std::isfinite(v) || v < 0.0f || v > 1.0e6f) return false;
  }
  return true;
}

std::string StudioKernel::describe_json() const {
  if (!impl_ || !impl_->device) return "{}";
  std::lock_guard<std::mutex> lk(impl_->mu);
  std::ostringstream os;
  os << "{\"kernel\":\"blazingtable-agent\",\"version\":" << q(kKernelVersion)
     << ",\"store\":" << q(impl_->store_dir)
     << ",\"gpu\":" << q(impl_->device ? [[impl_->device name] UTF8String] : "none")
     // The op/param catalog is the engine catalog itself (see
     // core/module_catalog.h): identical bytes to `blazingtable schema ops`'s
     // x-blazingtable-ops, so Studio and the CLI can never disagree again.
     << ",\"op_count\":" << engine_op_catalog().size()
     << ",\"ops\":" << engine_op_catalog_json()
     << ",\"mask\":" << engine_mask_schema_json()
     << ",\"multi_instance_ops\":[";
  bool first_inst = true;
  for (const auto& op : engine_multi_instance_ops()) {
    os << (first_inst ? "" : ",") << q(op);
    first_inst = false;
  }
  os << "],\"studio_ops\":[\"studio_note\"]"
     << ",\"schema_source\":\"blazingtable schema ops\""
     << ",\"methods\":" << studio_methods_json() << "}";
  return os.str();
}

std::string StudioKernel::methods_json() const { return studio_methods_json(); }

}  // namespace studio
}  // namespace bt
