#pragma once

/// Studio Kernel — private split contract for the studio_kernel_* translation units.
//
/// Ownership: this header owns the private StudioKernel::Impl state machine and
/// the detail helper declarations every split TU compiles against. Dependencies
/// point from the dispatchers (studio_handlers_core.mm / studio_handlers_media.mm)
/// toward the leaf services (studio_json.mm, studio_source.mm, studio_graph.mm);
/// no leaf includes a dispatcher.

#include "studio/studio_kernel.h"

#include "core/btgrade_codec.h"
#include "core/diff_grader.h"
#include "core/dust_radar.h"
#include "core/lut_loader.h"
#include "core/module_catalog.h"
#include "core/scene_intel.h"
#include "core/time_util.h"
#include "core/version.h"
#include "metal/metal_engine.h"
#include "silicon/ai_residency.h"
#include "silicon/ane_engine.h"
#include "silicon/feature_cache.h"
#include "silicon/media_export.h"
#include "silicon/neural_denoise_sr.h"
#include "studio/btgrade_boundary.h"
#include "studio/edit_ledger.h"
#include "studio/studio_store.h"

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace bt {
namespace studio {

namespace detail {

inline constexpr const char* kKernelVersion = BLAZINGTABLE_VERSION;
/// A note is documentation, not an engine operation: it is accepted by lowering
/// and excluded from the not_executed_ops audit.
inline constexpr const char* kStudioNoteOp = "studio_note";

/// Strict JSON value access (studio_json.mm)
// WHY: Foundation bridges JSON true/false to NSNumber and a stringified number
/// arrives as NSString, so "is this field a number?" needs three distinct
/// answers instead of one bool that collapses missing and malformed.
enum class JvNum { Missing, Invalid, Value };

/// A serialization attempt that reports its own failure cause instead of an
/// empty string.
struct JsonTextResult {
  bool ok = false;
  std::string text;
  RpcError code = RpcError::Ok;
  std::string cause;
};

id jv(NSDictionary* d, const char* key);
std::string jstr(id v);
bool jv_str(NSDictionary* d, const char* key, std::string& out);
bool jv_is_number(id v);
JvNum jv_num_strict(NSDictionary* d, const char* key, double& out);
bool jv_num(NSDictionary* d, const char* key, double& out);
bool jv_bool(NSDictionary* d, const char* key, bool& out);
NSDictionary* jv_dict(NSDictionary* d, const char* key);
NSArray* jv_array(NSDictionary* d, const char* key);
std::string q(const std::string& s);
std::string fnum(float v);
bool reject_unknown(NSDictionary* params, const std::vector<const char*>& allowed, std::string& bad);
std::string join_list(const std::vector<const char*>& v);
std::string join_q(const std::vector<std::string>& v);
JsonTextResult json_text_of(id obj);
bool json_parse_exact(const std::string& text, Class expected, id* out);
bool has_nonfinite_nsnumber(id obj);
RpcError rpc_error_from_prefix(const std::string& err);
std::string compact_json_ws(const std::string& json);
void append_extracted_hints(const std::string& msg, std::vector<std::string>& out);

/// File / format helpers (studio_json.mm)
struct FileStamp {
  uint64_t dev = 0;
  uint64_t ino = 0;
  uint64_t size = 0;
  int64_t mtime_ns = 0;
};
bool sha256_file_streaming(const std::string& path, std::string& out_hash, uint64_t& out_size,
                           std::string& err);
bool stat_file(const std::string& path, FileStamp& out);
bool same_stamp(const FileStamp& a, const FileStamp& b);
std::string hex_ptr(const void* p);
bool parse_format(const std::string& s, OutputFormat& out);
bool parse_color_space(const std::string& s, OutputColorSpace& out, bool& display_p3);
std::string default_ext(OutputFormat f);
bool supported_image_ext(const fs::path& p);
bool path_within(const fs::path& child, const fs::path& parent);

/// Source metrics / metadata / lifecycle (studio_source.mm)
std::vector<std::string> collect_target_images(const std::string& path);
float output_luma_at(const void* pixels, bool pack16, size_t index);
float median_of(std::vector<float> v);
void compute_render_metrics(const void* pixels, uint32_t w, uint32_t h, bool pack16,
                            RenderMetrics& out);
std::string metrics_json(const RenderMetrics& m);
struct SourceExif {
  std::string make, model, lens, timestamp;
  float iso = 0.0f, aperture = 0.0f, shutter = 0.0f;
  int32_t orientation = 1;
  bool ok = false;
};
SourceExif probe_source_exif(const std::string& path);

/// Grade graph / boundary helpers (studio_graph.mm)
std::string catalog_op_list();
bool parse_actor_info(NSDictionary* p, const ActorInfo& defaults, ActorInfo& out, std::string& err);
std::string warnings_json(const std::vector<BoundaryWarning>& warnings);

/// Render display options (studio_handlers_media.mm)
void apply_view_options(const ViewOptions& view, bt::PipeState& state);

/// Method surface (studio_handlers_media.mm)
struct MethodSpecEntry {
  const char* name;
  std::vector<const char*> fields;
  const char* desc;
  const char* required;
};
const std::vector<MethodSpecEntry>& method_registry();
std::vector<const char*> method_fields(const std::string& m);
bool kernel_field_known(const std::string& method, const std::string& field);
std::string arg_type_name(const std::string& method, const char* field);
std::string field_json_type(const std::string& accepts);

}  // namespace detail

using namespace detail;

/// Impl
struct StudioKernel::Impl {
  struct CachedSource {
    bool valid = false;
    LoadedRaw raw;
    std::string content_hash;  // SHA-256 of the source file bytes (path free)
    std::string cfa_ptr;       // zero-copy MTLBuffer address (identity proof)
    std::string source_identity;  // sensor fingerprint actually rendered
    FileStamp stamp;              // (dev, ino, size, mtime_ns) of the cached bytes
    uint64_t last_used_tick = 0;  // monotonic LRU stamp (0 == never touched)
    uint64_t hashed_bytes = 0;    // bytes streamed through CC_SHA256_Update
  };

  struct DocState {
    std::string doc_id;
    std::string raw_path;
    std::string source_hash;
    std::string cfa_ptr;
    std::string source_identity;
    std::string attached_hash;
    std::unique_ptr<MetalEngine> engine;
    std::unique_ptr<StudioStore> store;
    std::unique_ptr<EditLedger> ledger;
    RawImageInfo info;
  };

  std::string store_dir;
  std::string metallib;
  id<MTLDevice> device = nil;
  id<MTLCommandQueue> queue = nil;
  std::map<std::string, CachedSource> sources;  // keyed by normalized absolute path
  std::map<std::string, std::shared_ptr<DocState>> docs;
  /// Doc whose engine produced the most recent drawable render; the live scopes
  /// histogram is read back from it (the GPU writes the bins during the render).
  std::string last_rendered_doc;
  uint64_t decode_count = 0;
  /// Bounded LRU cache configuration + telemetry (Stage 2b).
  uint32_t max_cached_sources = 12;  // 0 == unlimited
  uint64_t cache_mb = 0;             // 0 == no extra byte cap
  uint64_t eviction_tick = 0;        // monotonic LRU clock
  uint64_t evictions = 0;            // decoded sources released by the LRU
  std::mutex mu;

  DocState* doc(const std::string& id, RpcError& code, std::string& err);
  CachedSource* ensure_source(const std::string& path, RpcError& code, std::string& err);
  bool make_engine(DocState& d, std::string& err);
  bool attach_source(DocState& d, RpcError& code, std::string& err);
  /// Bounded LRU decoded-source cache.
  uint64_t cache_bytes() const;
  void release_source(const std::string& key, bool count_eviction = true);
  void enforce_cache_limits(const std::string& active_key);
  /// Opens (or attaches) a document without going through the RPC surface; used
  /// by batch.apply for transient targets and by doc.open.
  std::shared_ptr<DocState> open_doc(const std::string& doc_id, const std::string& path, RpcError& code,
                                     std::string& err);
  struct CloseTelemetry {
    bool released_source = false;
    uint64_t cached_sources = 0;
    uint64_t cache_bytes = 0;
    uint64_t metal_allocated_bytes = 0;
  };
  CloseTelemetry close_doc(const std::string& doc_id);
  /// Completes graph.source from the decoded sensor info. Used by every commit
  /// creator and renderer, so the stored graph hash and the rendered graph hash
  /// are the same value (commit graph_hash == render.graph_hash).
  void fill_source(DocState& d, GradeGraph& g) const;

  int lower_op(NSString* op_name, NSDictionary* spec, int32_t exif_orientation, GradeNode& out,
               std::string& err);
  bool graph_from_ops(NSArray* ops, const GradeGraph& base, GradeGraph& out, std::string& err);
  /// Applies an ordered patch list (grade.patch / batch.apply) to `graph` in
  /// place. Returns 0 on success, otherwise the RpcError cast to int.
  int apply_patches(NSArray* patches, GradeGraph& graph, std::string& err, uint32_t& out_applied);

  struct CommitOutcome {
    std::string branch;
    std::string commit;
    std::string graph_hash;
    std::string prev_commit;
    ActorInfo actor;
    std::vector<std::string> changed;
    uint64_t ledger_seq = 0;
    std::string ledger_entry_hash;
    size_t op_count = 0;
  };
  /// Commits `next` on `branch` with expect_head CAS + a mandatory AI Edit Ledger
  /// entry. ONE author for grade.apply / grade.patch / grade.import / batch.apply.
  bool commit_graph(DocState& d, const std::string& branch, const std::string& expect_head,
                    const GradeGraph& base, GradeGraph next, NSDictionary* p,
                    const ActorInfo& default_actor, const std::string& default_message,
                    CommitOutcome& out, RpcError& code, std::string& err);
  std::string commit_outcome_json(DocState& d, const CommitOutcome& co) const;

  bool resolve_ref(DocState& d, const std::string& ref, const std::string& branch_fallback,
                   std::string& out_commit, std::string& out_graph_hash, RpcError& code, std::string& err);
  bool parse_output_spec(NSDictionary* spec_json, OutputSpec& out, std::string& err);
  bool render_texture(const std::string& doc_id, const std::string& ref_or_commit, void* mtl_texture,
                      const ViewOptions& view, bool original, PipeStats& out_stats, std::string& err);
  bool render_commit(DocState& d, const std::string& commit, const GradeGraph& graph,
                     const OutputSpec& spec, const std::string& out_path, const ViewOptions* view,
                     RenderResult& out, RpcError& code, std::string& err,
                     bool want_metrics = false);
  /// Camera-normal baseline: the shot geometry (explicit `flip` rows only) plus a
  /// neutral 0 EV exposure and the AgX tone mapper. Shared by the hold-to-compare
  /// display path and `doc.inspect` on an unborn branch, so an inspect of an empty
  /// branch describes exactly the pixels a display-only baseline would show.
  GradeGraph neutral_base_graph(DocState& d, const GradeGraph& head);
  std::string graph_json(DocState& d, const GradeGraph& g, const std::string& graph_hash);
  std::string doc_json(DocState& d);

  std::string error_json(RpcError code, const std::string& message, const std::string& id_json,
                         const std::vector<std::string>& hints);
  std::vector<std::string> methods() const;
  RpcResponse handle_impl(NSDictionary* req);
  std::string call_method(const std::string& method, NSDictionary* params,
                          const std::string& id_json);
  /// One RPC call in flight: the validated request context plus the fail/ok
  /// helpers every handler branch replies through.
  struct RpcCall {
    Impl* k = nullptr;
    NSDictionary* p = nil;
    std::string id = "null";
    std::string method;
    std::string canon;
    std::string doc_id;
    DocState* d = nullptr;
    RpcError code = RpcError::Ok;
    std::string err;

    std::string fail(RpcError code_, const std::string& message,
                     std::vector<std::string> hints = {});
    std::string ok_json(const std::string& payload);
    bool need_branch_arg(DocState& dd, std::string& branch, std::string& out_err);
    bool parse_branch_name(const std::string& verb, std::string& name, std::string& err_resp);
    bool has_branch(DocState& dd, const std::string& name, RpcError& code_, std::string& out_err);
    bool load_ref_graph(DocState& dd, const std::string& ref, std::string& commit, std::string& ghash,
                        GradeGraph& g, RpcError& code_, std::string& out_err);
    std::string ref_param();
  };
  /// Dispatcher split: document/branch/grade/ledger/analysis/batch vs
  /// AI/cache/render/describe. Each returns "" when it does not own the method.
  std::string handle_core(RpcCall& c);
  std::string handle_media(RpcCall& c);
};

}  // namespace studio
}  // namespace bt
