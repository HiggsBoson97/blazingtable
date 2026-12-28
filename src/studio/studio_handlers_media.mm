/// Studio Kernel split — AI/cache and render/export RPC handlers, the RpcCall
/// context, the method surface table and the JSON-RPC dispatcher.

#include "studio/studio_kernel_internal.h"

#include <algorithm>
#include <cmath>
#include <map>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace bt {
namespace studio {

namespace detail {

/// Method surface (the single authority for the dispatcher and agent.describe)


const std::vector<MethodSpecEntry>& method_registry() {
  static const std::vector<MethodSpecEntry> kRegistry = {
      {"studio.describe", {"doc"}, "Lists every Studio Kernel method, its accepted fields and the GPU/store identity.", ""},
      {"studio.status", {"doc"}, "Reports version, GPU, store, decode_count and every open document.", ""},
      {"scopes.inspect", {"doc"}, "Returns the live GPU pro scope metrics of the most recent drawable render (vectorscope skin-line %, mean hue/chroma, gamut out-of-gamut %, luma min/p50/max) with zero pixel readback.", ""},
    {"ai.cache_status", {"doc"}, "Reports the Warm-AI CoreML residency cache: resident models and bytes, hits, misses, load ms, LRU/idle/explicit evictions and process RSS.", ""},
    {"ai.prewarm", {"doc", "models", "masks"}, "Loads the CoreML models a shoot needs into the bounded Warm-AI residency cache so the first photo is a warm hit.", ""},
    {"ai.evict", {"doc", "model"}, "Evicts idle resident CoreML models (every one when 'model' is omitted); never evicts a model running inference.", ""},
      {"ai.cache_precompute", {"doc", "branch", "commit", "masks", "width", "height"}, "Pre-ingests a frame's SAM 3.1 FPN tensors and (when a mask needs it) BiRefNet v2 matte into the .btcache feature store for the open document, returning feature-cache telemetry.", ""},
      {"ai.cache_evict", {"doc", "budget_mb", "all"}, "Evicts .btcache neural feature entries: all of them with 'all', or the least-recently-used ones down to 'budget_mb' (configured budget when omitted).", ""},
      {"doc.open", {"doc", "path", "branch"}, "Attaches a RAW/RGB source to a document and decodes it once into the shared zero-copy cache.", "\"path\""},
      {"doc.close", {"doc"}, "Releases the document and its unreferenced decoded source.", ""},
      {"doc.get", {"doc", "branch", "commit"}, "Returns the graph, actor and provenance of a branch head or commit.", ""},
      {"doc.log", {"doc", "branch", "limit"}, "Lists the undo/redo/branch reflog entries for a branch, newest first.", ""},
      {"doc.diff", {"doc", "from", "to"}, "Reports the changed operations and graph hashes between two commits.", "\"from\",\"to\""},
      {"doc.inspect", {"doc", "branch", "commit", "output"}, "Returns source EXIF, the committed graph and quantitative render telemetry (p01-p99 luma, clip %, sharpness, noise, NaN/Inf audit) without writing a file.", ""},
      {"branch.create", {"doc", "name", "from"}, "Creates a named branch pointer from a commit (no pixel work, no re-decode).", "\"name\""},
      {"branch.list", {"doc"}, "Lists every branch with its head commit and which one is checked out.", ""},
      {"branch.checkout", {"doc", "name"}, "Moves HEAD to an existing branch.", "\"name\""},
      {"branch.delete", {"doc", "name"}, "Removes a branch ref (refuses to delete the checked out branch).", "\"name\""},
      {"grade.apply", {"doc", "branch", "expect_head", "ops", "actor", "message", "timestamp", "prompt", "request_id"}, "Commits a declarative ops list with expect_head compare-and-swap and AI Edit Ledger provenance.", "\"ops\",\"expect_head\""},
      {"grade.patch", {"doc", "branch", "expect_head", "patches", "actor", "message", "timestamp", "prompt", "request_id"}, "Applies an ordered add_instance/remove/enable/disable/set patch list in one expect_head compare-and-swap commit with AI Edit Ledger provenance.", "\"patches\",\"expect_head\""},
      {"grade.validate", {"doc", "branch", "commit", "ops"}, "Checks a graph lowers to the Metal pipeline and whether .btgrade represents it losslessly.", ""},
      {"grade.undo", {"doc", "branch"}, "Steps the branch head back one reflog entry.", ""},
      {"grade.redo", {"doc", "branch"}, "Steps the branch head forward one reflog entry.", ""},
      {"grade.import", {"doc", "path", "branch", "actor", "message", "timestamp"}, "Imports a .btgrade sidecar or declarative JSON edit spec as a commit on the branch.", "\"path\""},
      {"grade.export", {"doc", "branch", "commit", "path", "allow_lossy"}, "Exports a commit to a native .btgrade document, refusing Studio-only constructs unless allow_lossy is set.", ""},
      {"batch.apply", {"path", "paths", "out_dir", "ops", "output", "actor", "message", "timestamp", "prompt", "request_id"}, "Applies one ops list to many sources, rendering each to out_dir with transient documents; never writes into the source RAW directory.", "\"paths\",\"ops\""},
      {"shoot.cull", {"path", "limit", "decisional", "fast", "strictness", "cull_to_target"}, "Read-only parallel Apple Vision + Metal culling of a directory: focus, faces, eyes-open, exposure and a ranked JSON. Optional 'decisional' asks hs-decide-1-flash (MLX Q8) through the resident helper and fails loudly with MODEL_NOT_INSTALLED when the bundle is absent.", "\"path\""},
      /// P22-A — warm hs-decide-1-flash residency control (no document required)
      {"decisional.status", {"doc"}, "Reports the lightweight warm residency status of hs-decide-1-flash: running, resident, paused_for_scrub, model_id, cold_start_ms and warm_infer_count.", ""},
      {"decisional.warm", {"doc"}, "Starts the resident hs-decide-1-flash helper (MLX Q8) and loads its weights; subsequent culls skip the cold start. Fails loudly with MODEL_NOT_INSTALLED when the bundle or MLX runtime is absent.", ""},
      {"decisional.evict", {"doc"}, "Releases the MX weights held by the resident helper while keeping the helper process alive; the next inference reloads them.", ""},
      {"decisional.scrub", {"doc", "active"}, "Toggles the cooperative render-pause gate: decisional inference stays paused while the darkroom scrubs and resumes when scrub ends.", "\"active\""},
      /// P18 Track A — cross-photo sensor dust radar (read-only over the sources)
      {"dust.detect", {"paths", "path", "sensitivity", "min_frames"}, "Cross-photo sensor dust radar: read-only attenuation-median across compatible frames, returns sensor-space retouch heal spots with confidence and a clean source point.", "\"paths\""},
      {"grade.solve_match", {"source", "reference", "anchor", "references", "skin_weight", "max_dim", "iters", "solve_temperature", "solve_curves", "solve_colorslice", "solve_skinuniformity"}, "Differentiable Metal FP32 inverse grading: fits editable .btgrade ops (no black-box LUTs) against a reference or shoot anchor frame.", "\"source\",\"reference\""},
      {"render", {"doc", "branch", "commit", "output", "out_path", "view", "cache_only", "include_metrics"}, "Renders a commit and returns render_key, pixels_sha256, file_sha256 and the audit counters.", ""},
      {"render.compare", {"doc", "a", "b", "output"}, "Renders two commits with identical output specs and reports whether pixels are bit-identical.", "\"a\",\"b\""},
      {"ledger.list", {"doc", "limit"}, "Returns the hash-chained ledger entries for the document.", ""},
      {"ledger.verify", {"doc"}, "Recomputes the ledger hash chain and reports tampering.", ""},
  };
  return kRegistry;
}

std::vector<const char*> method_fields(const std::string& m) {
  for (const auto& entry : method_registry()) {
    if (m == entry.name) return entry.fields;
  }
  return {};
}

bool kernel_field_known(const std::string& method, const std::string& field) {
  for (const char* f : method_fields(method)) {
    if (field == f) return true;
  }
  return false;
}

std::string arg_type_name(const std::string& method, const char* field) {
  const std::string f = field;
  if (f == "ops") return "array of {op, enabled?, instance?, multi_name?, params?}";
  if (f == "actor") return "object {kind, id, model}";
  if (f == "output")
    return "object {color_space, bit_depth, width, height, format, quality, roi?, icc_path?}";
  if (f == "patches") return "array of {action, op?, instance?, params?, ops?}";
  if (f == "paths") return "array of file paths";
  if (f == "models")
    return "array of model ids (ansel_raw_denoise, scunet_rgb_denoise, realplksr_2x, realplksr_4x)";
  if (f == "masks") return "array of {mode, prompt?} ai_mask specs (SAM 3.1 + BiRefNet v2)";
  if (f == "model") return "string (resident model id; omit to evict every idle model)";
  if (f == "out_dir") return "string (output directory, never a source RAW dir)";
  if (f == "sensitivity") return "number [0..1] (dust.detect detection sensitivity)";
  if (f == "min_frames") return "integer (dust.detect: frames required, default 3)";
  if (f == "source") return "string (read-only source RAW/RGB path)";
  if (f == "reference" || f == "anchor") return "string (reference / shoot anchor frame path)";
  if (f == "references") return "array of file paths (multiple anchor frames, averaged)";
  if (f == "skin_weight") return "number [0..1] (grade.solve_match skin-tone loss weight, default 0.5)";
  if (f == "max_dim") return "integer [128..512] (grade.solve_match analysis pyramid long edge, default 256)";
  if (f == "iters") return "integer [1..128] (grade.solve_match L-BFGS schedule length, default 48)";
  if (f == "view") return "object {edr, zebras, soft_proof, soft_proof_profile, zoom, gamut_warning, soft_proof_icc_path}";
  if (f == "expect_head") return "string (head commit hash or \"*\")";
  if (f == "limit") return "integer";
  if (f == "decisional") return "boolean (default false: telemetry-only culling without the model)";
  if (f == "fast") return "boolean (default false: 384 px decisional long side instead of 512)";
  if (f == "strictness") return "string (lenient|moderate|strict|extreme cull policy preset)";
  if (f == "cull_to_target") return "integer [10..60] (non-destructive pick percentage)";
  if (f == "active") return "boolean (decisional.scrub: pause inference while interactive scrubbing runs)";
  if (f == "allow_lossy") return "boolean (default false: refuse Studio-only constructs)";
  if (f == "cache_only") return "boolean";
  if (f == "include_metrics") return "boolean";
  if (f == "a" || f == "b") return "string (branch, HEAD, or commit hash)";
  (void)method;
  return "string";
}

/// JSON Schema type for a field, derived from the same human `accepts` string so
/// there is exactly one type table.
std::string field_json_type(const std::string& accepts) {
  if (accepts.rfind("array", 0) == 0) return "array";
  if (accepts.rfind("object", 0) == 0) return "object";
  if (accepts.rfind("boolean", 0) == 0) return "boolean";
  if (accepts.rfind("integer", 0) == 0) return "integer";
  return "string";
}

void apply_view_options(const ViewOptions& view, bt::PipeState& state) {
  state.enable_fusion = true;
  state.colorout.edr_linear = view.edr;
  state.colorout.clipping_zebras = view.zebras;
  /// P18 Track C — out-of-gamut warning overlay + ICC soft-proof are display-only.
  state.soft_proof.gamut_warning = view.gamut_warning;
  if (view.soft_proof) {
    OutputColorSpace cs = OutputColorSpace::SRGB;
    bool p3 = false;
    if (!view.soft_proof_profile.empty()) parse_color_space(view.soft_proof_profile, cs, p3);
    state.colorout.color_space = cs;
    state.colorout.display_p3 = p3;
    state.soft_proof.enabled = true;
    state.soft_proof.profile = view.soft_proof_profile;
    state.soft_proof.icc_path = view.soft_proof_icc_path;
  }
}

}  // namespace detail

/// Render one commit through the shared engine (stateless per render)
GradeGraph StudioKernel::Impl::neutral_base_graph(DocState& d, const GradeGraph& head) {
  GradeGraph neutral;
  neutral.source = head.source;
  fill_source(d, neutral);
  for (const auto& n : head.nodes) {
    if (n.op == "flip") neutral.nodes.push_back(n);
  }
  GradeNode ev;
  ev.op = "exposure";
  ev.params.push_back(GradeParamValue::f32("exposure", 0.0f));
  ev.params.push_back(GradeParamValue::f32("black", 0.0f));
  neutral.nodes.push_back(std::move(ev));
  GradeNode tone;
  tone.op = "agx";
  neutral.nodes.push_back(std::move(tone));
  return normalize_graph(std::move(neutral));
}

bool StudioKernel::Impl::render_commit(DocState& d, const std::string& commit, const GradeGraph& graph,
                                       const OutputSpec& spec, const std::string& out_path,
                                       const ViewOptions* view, RenderResult& out, RpcError& code,
                                       std::string& err, bool want_metrics) {
  code = RpcError::Ok;
  out = RenderResult();
  out.doc_id = d.doc_id;
  out.commit = commit;
  out.width = spec.width;
  out.height = spec.height;

  if (!attach_source(d, code, err)) return false;

  /// The commit graph is authoritative for the grade; the source block is
  /// completed here from the decoded sensor info so a render is byte-for-byte
  /// reproducible from (graph, source content hash, OutputSpec) alone.
  GradeGraph graded = graph;
  fill_source(d, graded);

  std::string ghash;
  if (!graph_hash(graded, ghash, err)) {
    code = RpcError::RenderFailed;
    return false;
  }
  out.graph_hash = ghash;
  out.source_hash = d.source_hash;
  out.source_identity = d.source_identity;
  out.decode_count = decode_count;
  out.cfa_ptr = d.cfa_ptr;

  std::string spec_hash;
  if (!output_spec_hash(spec, spec_hash, err)) {
    code = RpcError::RenderFailed;
    return false;
  }
  out.render_key = sha256_hex("bt-render-v1|" + ghash + "|" + d.source_hash + "|" + spec_hash);

  bt::PipeState state;
  const std::string base_dir = fs::path(d.raw_path).parent_path().string();
  std::string lerr;
  if (!lower_graph_to_pipestate(graded, base_dir, d.info, state, lerr)) {
    code = RpcError::RenderFailed;
    err = lerr;
    return false;
  }
  state.enable_fusion = true;
  state.upscale = 0;
  OutputColorSpace spec_cs = OutputColorSpace::SRGB;
  bool spec_p3 = false;
  parse_color_space(spec.color_space, spec_cs, spec_p3);
  state.colorout.color_space = spec_cs;
  state.colorout.display_p3 = spec_p3;
  state.colorout.icc_file = spec.icc_path;
  /// ViewOptions are DISPLAY-ONLY by construction: an exported/rendered file must
  /// be a pure function of (grade graph, source, OutputSpec). EDR, zebras and
  /// soft-proof are applied exclusively to the live drawable path in
  /// render_to_texture(); accepting them here keeps the RPC surface uniform but
  /// they cannot influence pixels, hashes or the encoded file.
  out.view_display_only = (view != nullptr);

  std::string path = out_path;
  OutputFormat declared = spec.format;
  if (path.empty()) {
    std::error_code ec;
    const std::string dir = store_dir + "/renders";
    fs::create_directories(dir, ec);
    path = dir + "/" + out.render_key.substr(0, 32) + "." + default_ext(declared);
  }
  /// The on-disk extension is authoritative: it must match what exists on disk.
  const bt::ExportFormat efmt = bt::detect_export_format(path, spec.bit_depth);
  switch (efmt) {
    case bt::ExportFormat::PNG8:
    case bt::ExportFormat::PNG16: declared = OutputFormat::Png; break;
    case bt::ExportFormat::TIFF8:
    case bt::ExportFormat::TIFF16: declared = OutputFormat::Tiff; break;
    case bt::ExportFormat::JPEG_HW: declared = OutputFormat::Jpeg; break;
    case bt::ExportFormat::HEIF_HW: declared = OutputFormat::Heic; break;
  }
  const bool write_file = (spec.format != OutputFormat::None);

  const double t0 = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
  const bool pack16 = (efmt == bt::ExportFormat::PNG16 || efmt == bt::ExportFormat::TIFF16);
  bt::PipeStats stats{};
  if (!d.engine->process(state, spec.width, spec.height, pack16, stats, err)) {
    code = (err.find("[MODEL_NOT_INSTALLED]") != std::string::npos)
               ? RpcError::ModelNotInstalled
               : RpcError::RenderFailed;
    return false;
  }
  const void* pixels = d.engine->output_pixels();
  const uint32_t ow = d.engine->output_width();
  const uint32_t oh = d.engine->output_height();
  if (!pixels || ow == 0 || oh == 0) {
    code = RpcError::RenderFailed;
    err = "RENDER_FAILED: engine produced no output buffer";
    return false;
  }
  const uint32_t bpp = pack16 ? 8u : 4u;

  /// output.roi (B5): a requested ROI is honoured, never silently ignored.
  /// Values <= 1.0 are normalized; larger values are pixel coordinates in the
  /// rendered output. The crop is applied to the pre-encode buffer, so the
  /// exported file, width/height and pixels_sha256 all describe the ROI.
  std::vector<uint8_t> crop_buf;
  const void* out_pixels = pixels;
  uint32_t cw = ow, ch = oh;
  if (spec.has_roi) {
    bool normalized = true;
    for (float v : spec.roi) {
      if (!std::isfinite(v) || v < 0.0f || v > 1.0f) normalized = false;
    }
    auto to_px = [&](float v, uint32_t dim) -> uint32_t {
      const double dv = normalized ? double(v) * double(dim) : double(v);
      return uint32_t(std::clamp(dv, 0.0, double(dim)));
    };
    const uint32_t x0 = to_px(spec.roi[0], ow);
    const uint32_t y0 = to_px(spec.roi[1], oh);
    const uint32_t x1 = to_px(spec.roi[2], ow);
    const uint32_t y1 = to_px(spec.roi[3], oh);
    if (x1 <= x0 || y1 <= y0) {
      code = RpcError::InvalidParam;
      err = "INVALID_PARAM: output.roi selects an empty region (";
      err += normalized ? "normalized" : "pixel";
      err += " coordinates collapse to zero width or height)";
      return false;
    }
    cw = x1 - x0;
    ch = y1 - y0;
    if (cw != ow || ch != oh) {
      crop_buf.resize(size_t(cw) * size_t(ch) * size_t(bpp));
      const size_t row_bytes = size_t(cw) * size_t(bpp);
      const uint8_t* src = static_cast<const uint8_t*>(pixels);
      for (uint32_t row = 0; row < ch; ++row) {
        std::memcpy(crop_buf.data() + size_t(row) * row_bytes,
                    src + (size_t(y0 + row) * size_t(ow) + size_t(x0)) * size_t(bpp), row_bytes);
      }
      out_pixels = crop_buf.data();
    }
    out.has_roi = true;
    out.roi = spec.roi;
  }

  const size_t nbytes = size_t(cw) * size_t(ch) * size_t(bpp);
  out.pixels_sha256 = sha256_hex(out_pixels, nbytes);
  out.width = cw;
  out.height = ch;
  out.bit_depth = pack16 ? 16 : 8;
  out.pack16 = pack16;
  out.output_path = path;

  if (want_metrics) {
    compute_render_metrics(out_pixels, cw, ch, pack16, out.metrics);
    out.metrics.nan_count = stats.nan_count;
    out.metrics.inf_count = stats.inf_count;
    out.has_metrics = true;
  }

  if (write_file) {
    double exp_ms = 0.0;
    const float quality = float(std::clamp(spec.quality, 1, 100)) / 100.0f;
    /// Source EXIF + the target ICC profile are embedded through the same Media
    /// Engine exporter `blazingtable render` uses. Orientation is 1 because the
    /// pipeline bakes the EXIF rotation into the pixels before export.
    bt::ExportMetadata meta;
    meta.make = d.info.make;
    meta.model = d.info.model;
    meta.lens = d.info.lens_name;
    meta.iso = d.info.iso;
    meta.aperture = d.info.aperture;
    meta.shutter = d.info.shutter;
    meta.orientation = 1;
    meta.timestamp = d.info.capture_datetime;
    meta.software = std::string("Blazingtable ") + kKernelVersion;
    if (!bt::export_image_media_engine(path, efmt, out_pixels, cw, ch, spec_cs, quality, exp_ms, err,
                                       spec.icc_path, 0, &meta, &out.icc_embedded)) {
      code = RpcError::ExportFailed;
      return false;
    }
    out.export_ms = exp_ms;
    uint64_t file_bytes = 0;
    std::string fherr;
    if (!sha256_file_streaming(path, out.file_sha256, file_bytes, fherr)) {
      code = RpcError::ExportFailed;
      err = "EXPORT_FAILED: cannot hash back " + path + ": " + fherr;
      return false;
    }
  } else {
    out.output_path.clear();
  }
  (void)declared;

  const double t1 = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
  out.timing_ms = t1 - t0;
  out.gpu_ms = stats.gpu_ms;
  out.ai_mask_ms = stats.ai_mask_ms;
  out.ai_mask_image_encoder_ms = stats.ai_mask_image_encoder_ms;
  out.ai_mask_prompt_ms = stats.ai_mask_prompt_ms;
  out.ai_mask_birefnet_ms = stats.ai_mask_birefnet_ms;
  out.ai_mask_disk_load_ms = stats.ai_mask_disk_load_ms;
  out.ai_mask_disk_cache_hit = stats.ai_mask_disk_cache_hit;
  out.ai_mask_birefnet_disk_cache_hit = stats.ai_mask_birefnet_disk_cache_hit;
  out.ai_raw_denoise_ms = stats.ai_raw_denoise_ms;
  out.ai_rgb_denoise_ms = stats.ai_rgb_denoise_ms;
  out.ai_upscale_ms = stats.ai_upscale_ms;
  out.dispatches = stats.dispatch_count;
  out.fused_ops = stats.fused_ops_count;
  out.nan_count = stats.nan_count;
  out.inf_count = stats.inf_count;
  out.ok = true;
  return true;
}

std::vector<std::string> StudioKernel::Impl::methods() const {
  std::vector<std::string> out;
  out.reserve(method_registry().size());
  for (const auto& entry : method_registry()) out.emplace_back(entry.name);
  return out;
}

/// RpcCall — the validated request context every handler replies through
std::string StudioKernel::Impl::RpcCall::fail(RpcError code_, const std::string& message,
                                              std::vector<std::string> hints) {
  return k->error_json(code_, message, id, hints);
}

std::string StudioKernel::Impl::RpcCall::ok_json(const std::string& payload) {
  return std::string("{\"jsonrpc\":\"2.0\",\"id\":") + id + ",\"result\":" + payload + "}";
}

bool StudioKernel::Impl::RpcCall::need_branch_arg(DocState& dd, std::string& branch,
                                                  std::string& out_err) {
  if (!jv_str(p, "branch", branch) || branch.empty()) return dd.store->head_branch(branch, out_err);
  return true;
}

bool StudioKernel::Impl::RpcCall::parse_branch_name(const std::string& verb, std::string& name,
                                                    std::string& err_resp) {
  if (!jv_str(p, "name", name) || name.empty()) {
    err_resp = fail(RpcError::InvalidParam, "INVALID_PARAM: " + verb + " needs a 'name'",
                    verb == "branch.create"
                        ? std::vector<std::string>{"branch names are [A-Za-z0-9._:-]{1,128} and may not contain '/', '..', or control characters"}
                        : std::vector<std::string>{});
    return false;
  }
  if (!valid_branch_name(name)) {
    err_resp = fail(RpcError::InvalidParam,
                    "INVALID_PARAM: illegal branch name '" + name +
                        "' (expected [A-Za-z0-9._:-]{1,128}, no '..')");
    return false;
  }
  return true;
}

bool StudioKernel::Impl::RpcCall::has_branch(DocState& dd, const std::string& name, RpcError& code_,
                                             std::string& out_err) {
  std::vector<std::string> branches;
  if (!dd.store->list_branches(branches, out_err)) { code_ = RpcError::StoreFailure; return false; }
  return std::find(branches.begin(), branches.end(), name) != branches.end();
}

bool StudioKernel::Impl::RpcCall::load_ref_graph(DocState& dd, const std::string& ref,
                                                 std::string& commit, std::string& ghash,
                                                 GradeGraph& g, RpcError& code_,
                                                 std::string& out_err) {
  if (!k->resolve_ref(dd, ref, std::string(), commit, ghash, code_, out_err)) return false;
  if (!dd.store->graph_of_commit(commit, g, ghash, out_err)) {
    code_ = RpcError::CommitNotFound;
    return false;
  }
  return true;
}

std::string StudioKernel::Impl::RpcCall::ref_param() {
  std::string ref;
  if (!jv_str(p, "commit", ref)) jv_str(p, "branch", ref);
  return ref;
}

/// Dispatch (JSON-RPC 2.0 single request, batch handled by the caller)
RpcResponse StudioKernel::Impl::handle_impl(NSDictionary* req) {
  RpcResponse r;
  if (!req) {
    r.ok = false;
    r.error = RpcError::InvalidParam;
    r.error_message = "INVALID_PARAM: request body must be a JSON object";
    return r;
  }
  id idv = jv(req, "id");
  if (idv) {
    if ([idv isKindOfClass:[NSString class]]) r.id_json = q(jstr(idv));
    else if ([idv isKindOfClass:[NSNumber class]]) {
      std::ostringstream os;
      os << [(NSNumber*)idv doubleValue];
      r.id_json = os.str();
    } else {
      r.id_json = "null";
    }
  } else {
    r.is_notification = true;
  }
  std::string method;
  if (!jv_str(req, "method", method) || method.empty()) {
    r.ok = false;
    r.error = RpcError::InvalidParam;
    r.error_message = "INVALID_PARAM: request must carry a string 'method'";
    return r;
  }
  const std::string resp = call_method(method, jv_dict(req, "params"), r.id_json);
  r.result_json = resp;
  /// `ok` is a top-level JSON-RPC property, not a substring: a successful result
  /// may legally carry the word "error" (ledger.verify answers
  /// {"verified":false,...,"error":"..."}), so parse the envelope instead of
  /// scanning the payload text.
  NSError* perr = nil;
  id envelope = [NSJSONSerialization JSONObjectWithData:
                                        [NSData dataWithBytes:resp.data() length:resp.size()]
                                                    options:0
                                                      error:&perr];
  if ([envelope isKindOfClass:[NSDictionary class]]) {
    id errv = ((NSDictionary*)envelope)[@"error"];
    r.ok = (errv == nil);
    if (!r.ok) {
      r.error = RpcError::Internal;
      if ([errv isKindOfClass:[NSDictionary class]]) {
        NSDictionary* e = (NSDictionary*)errv;
        NSString* msg = [e[@"message"] isKindOfClass:[NSString class]] ? (NSString*)e[@"message"] : nil;
        r.error_message = msg ? [msg UTF8String] : resp;
        NSDictionary* data = [e[@"data"] isKindOfClass:[NSDictionary class]] ? (NSDictionary*)e[@"data"] : nil;
        NSString* type = data && [data[@"type"] isKindOfClass:[NSString class]]
                             ? (NSString*)data[@"type"]
                             : nil;
        if (type) {
          const std::string tn = [type UTF8String];
          for (int i = 0; i <= static_cast<int>(RpcError::Internal); ++i) {
            const RpcError ce = static_cast<RpcError>(i);
            if (tn == rpc_error_name(ce)) { r.error = ce; break; }
          }
        }
      } else {
        r.error_message = resp;
      }
    }
  } else {
    r.ok = false;
    r.error = RpcError::Internal;
    r.error_message = resp;
  }
  return r;
}

/// Dispatch (JSON-RPC 2.0 single request, batch handled by the caller)
std::string StudioKernel::Impl::call_method(const std::string& method, NSDictionary* p,
                                            const std::string& id_json) {
  RpcCall c;
  c.k = this;
  c.p = p;
  c.id = id_json.empty() ? "null" : id_json;
  c.method = method;

  /// One alias, documented: `agent.describe` is the agent-facing spelling of the
  /// kernel descriptor; `studio.describe` stays the canonical name.
  c.canon = (method == "agent.describe") ? std::string("studio.describe") : method;
  bool known = false;
  for (const auto& m : methods()) {
    if (m == c.canon) { known = true; break; }
  }
  if (!known) {
    return c.fail(RpcError::UnknownMethod, "UNKNOWN_METHOD: '" + method + "' is not a Studio Kernel method",
                  {"call agent.describe to list every supported method"});
  }
  if (p) {
    for (NSString* key_obj in p) {
      const std::string ks = jstr(key_obj);
      if (!kernel_field_known(c.canon, ks)) {
        std::string msg = "UNKNOWN_FIELD: " + c.canon + " has no field '" + ks + "'";
        /// Strict top-level schema stays strict, but callers who pass a
        /// top-level output field on render.compare get an actionable hint
        /// pointing at the documented output.<field> sub-object shape.
        if (c.canon == "render.compare" &&
            (ks == "width" || ks == "height" || ks == "format" || ks == "quality" ||
             ks == "roi" || ks == "color_space" || ks == "bit_depth" || ks == "icc_path")) {
          msg += "; '" + ks + "' is an output field - pass it inside 'output' (e.g. {\"output\": {\"" + ks +
                 "\": ...}})";
        }
        return c.fail(RpcError::UnknownField, msg,
                      {"accepted fields: " + join_list(method_fields(c.canon))});
      }
    }
  }

  c.doc_id = "default";
  if (jv(p, "doc") != nil && !jv_str(p, "doc", c.doc_id)) {
    return c.fail(RpcError::InvalidParam, "INVALID_PARAM: 'doc' must be a string");
  }
  /// Security boundary: the document id becomes a path component under the store
  /// root. Reject anything that is not a plain [A-Za-z0-9._:-] token, so no RPC
  /// or agent caller can ever reach /tmp, .., or a sibling of the store.
  if (!valid_doc_id(c.doc_id)) {
    return c.fail(RpcError::InvalidParam,
                  "INVALID_PARAM: illegal document id '" + c.doc_id + "' (expected " + doc_id_rule_text() + ")",
                  {"document ids are single store-relative tokens, never paths"});
  }

  const bool needs_open_doc = (c.canon != "studio.describe" && c.canon != "studio.status" &&
                               c.canon != "doc.open" && c.canon != "doc.close" &&
                               c.canon != "shoot.cull" && c.canon != "batch.apply" &&
                               c.canon != "dust.detect" && c.canon != "grade.solve_match" &&
                               c.canon != "ai.cache_status" && c.canon != "ai.evict" &&
                               c.canon != "ai.cache_evict" && c.canon != "ai.prewarm" &&
                               c.canon != "decisional.status" && c.canon != "decisional.warm" &&
                               c.canon != "decisional.evict" && c.canon != "decisional.scrub");
  if (needs_open_doc) {
    c.d = doc(c.doc_id, c.code, c.err);
    if (!c.d) return c.fail(c.code, c.err);
  }

  std::string out = handle_media(c);
  if (!out.empty()) return out;
  out = handle_core(c);
  if (!out.empty()) return out;
  return c.fail(RpcError::Internal, "INTERNAL: method not wired");
}

std::string StudioKernel::Impl::handle_media(RpcCall& c) {
  NSDictionary* p = c.p;
  const std::string& canon = c.canon;
  const std::string& doc_id = c.doc_id;
  DocState* d = c.d;
  RpcError& code = c.code;
  std::string& err = c.err;
  auto fail = [&](RpcError code_, const std::string& msg, std::vector<std::string> hints = {}) {
    return c.fail(code_, msg, std::move(hints));
  };
  auto ok_json = [&](const std::string& payload) { return c.ok_json(payload); };
  auto ref_param = [&]() { return c.ref_param(); };
  auto load_ref_graph = [&](DocState& dd, const std::string& ref, std::string& commit,
                            std::string& ghash, GradeGraph& g, RpcError& code_,
                            std::string& out_err) {
    return c.load_ref_graph(dd, ref, commit, ghash, g, code_, out_err);
  };

  if (canon == "studio.describe") {
    std::ostringstream os;
    os << "{\"kernel\":\"blazingtable\",\"version\":" << q(kKernelVersion)
       << ",\"store\":" << q(store_dir) << ",\"metallib\":" << q(metallib)
       << ",\"gpu\":" << q(device ? [[device name] UTF8String] : "none")
       << ",\"methods\":" << studio_methods_json() << "}";
    return ok_json(os.str());
  }

  if (canon == "studio.status") {
    std::ostringstream os;
    const uint64_t cache_bytes = this->cache_bytes();
    os << "{\"version\":" << q(kKernelVersion)
       << ",\"initialized\":true"
       << ",\"store\":" << q(store_dir)
       << ",\"metallib\":" << q(metallib)
       << ",\"gpu\":" << q(device ? [[device name] UTF8String] : "none")
       << ",\"decode_count\":" << decode_count
       << ",\"cached_sources\":" << sources.size()
       << ",\"cache_bytes\":" << cache_bytes
       << ",\"max_cached_sources\":" << max_cached_sources
       << ",\"cache_mb\":" << cache_mb
       << ",\"cache_evictions\":" << evictions
       << ",\"metal_allocated_bytes\":" << (device ? [device currentAllocatedSize] : 0)
       << ",\"open_docs\":" << docs.size()
       << ",\"methods\":" << methods().size()
       << ",\"docs\":[";
    bool first = true;
    for (const auto& kv : docs) {
      if (!first) os << ",";
      first = false;
      os << doc_json(*kv.second);
    }
    os << "]}";
    return ok_json(os.str());
  }

  /// ---- ai.cache_status / ai.prewarm / ai.evict ---------------------------
  /// Warm-AI residency control. These are kernel-level (no document needed): the
  /// cache is one process-wide owner of every resident CoreML `MLModel*`.
  if (canon == "ai.cache_status") {
    std::ostringstream os;
    os << "{\"ai_cache\":" << bt::ai_cache_stats_json(true)
       << ",\"feature_cache\":" << bt::FeatureCache().stats_json(false) << "}";
    return ok_json(os.str());
  }

  if (canon == "ai.evict") {
    std::string model;
    if (jv(p, "model") != nil && !jv_str(p, "model", model)) {
      return fail(RpcError::InvalidParam, "INVALID_PARAM: 'model' must be a string");
    }
    const uint64_t evicted = bt::AiResidency::evict(model);
    std::ostringstream os;
    os << "{\"evicted\":" << evicted << ",\"model\":" << q(model)
       << ",\"ai_cache\":" << bt::ai_cache_stats_json(true) << "}";
    return ok_json(os.str());
  }

  if (canon == "ai.prewarm") {

    static const char* kNeutralModels[] = {"ansel_raw_denoise", "scunet_rgb_denoise",
                                           "realplksr_2x", "realplksr_4x"};
    std::vector<std::string> models;
    NSArray* models_arr = jv(p, "models");
    if (models_arr != nil) {
      if (![models_arr isKindOfClass:[NSArray class]]) {
        return fail(RpcError::InvalidParam, "INVALID_PARAM: 'models' must be an array of model ids");
      }
      for (NSString* item in models_arr) {
        if (![item isKindOfClass:[NSString class]]) {
          return fail(RpcError::InvalidParam, "INVALID_PARAM: 'models' entries must be strings");
        }
        const std::string mid = [item UTF8String];
        bool known_id = false;
        for (const char* k : kNeutralModels) {
          if (mid == k) { known_id = true; break; }
        }
        if (!known_id) {
          return fail(RpcError::InvalidParam,
                      "INVALID_PARAM: unknown model id '" + mid + "'",
                      {"ai.prewarm accepts ansel_raw_denoise, scunet_rgb_denoise, realplksr_2x, "
                       "realplksr_4x; SAM 3.1 / BiRefNet v2 are prewarmed through 'masks' specs"});
        }
        models.push_back(mid);
      }
    }
    std::vector<bt::AiMaskSpec> masks;
    NSArray* masks_arr = jv(p, "masks");
    if (masks_arr != nil) {
      if (![masks_arr isKindOfClass:[NSArray class]]) {
        return fail(RpcError::InvalidParam, "INVALID_PARAM: 'masks' must be an array of {mode} specs");
      }
      for (NSObject* item in masks_arr) {
        if (![item isKindOfClass:[NSDictionary class]]) {
          return fail(RpcError::InvalidParam, "INVALID_PARAM: 'masks' entries must be objects");
        }
        NSDictionary* md = (NSDictionary*)item;
        bt::AiMaskSpec spec;
        spec.enabled = true;
        std::string mode;
        if (!jv_str(md, "mode", mode) || mode.empty()) {
          return fail(RpcError::InvalidParam, "INVALID_PARAM: each 'masks' entry needs a 'mode'",
                      {"modes: subject, background, sky, skin, text, exemplar, points"});
        }
        if (!bt::is_supported_ai_mode(mode)) {
          return fail(RpcError::InvalidParam, "INVALID_PARAM: unknown mask mode '" + mode + "'");
        }
        spec.mode = mode;
        if (jv(md, "prompt") != nil && !jv_str(md, "prompt", spec.prompt)) {
          return fail(RpcError::InvalidParam, "INVALID_PARAM: 'prompt' must be a string");
        }
        masks.push_back(std::move(spec));
      }
    }
    if (jv(p, "doc") != nil) {
      DocState* pd = doc(doc_id, code, err);
      if (!pd) return fail(code, err);
      std::string commit, ghash, lerr;
      GradeGraph g;
      bt::PipeState st;
      if (!load_ref_graph(*pd, "", commit, ghash, g, code, err)) return fail(code, err);
      if (!lower_graph_to_pipestate(g, fs::path(pd->raw_path).parent_path().string(), pd->info, st, lerr))
        return fail(rpc_error_from_prefix(lerr), lerr);
      auto add_model = [&](const char* id) {
        if (std::find(models.begin(), models.end(), id) == models.end()) models.emplace_back(id);
      };
      const auto& ane = st.ane;
      if (ane.raw_denoise.enabled && ane.raw_denoise.strength > 1e-6f && ane.raw_denoise.blend > 1e-6f) add_model("ansel_raw_denoise");
      if (ane.rgb_denoise.enabled && ane.rgb_denoise.strength > 1e-6f) add_model("scunet_rgb_denoise");
      if (ane.upscale.enabled && (ane.upscale.scale == 2u || ane.upscale.scale == 4u))
        add_model(ane.upscale.scale == 2u ? "realplksr_2x" : "realplksr_4x");
      auto push_if = [&](const bt::AiMaskSpec& m) {
        if (m.enabled) masks.push_back(m);
      };
      if (st.ane.mask.enabled) {
        masks.push_back(st.ane.mask);
      } else if (st.ane.enabled && st.ane.ai_subject_mask) {
        bt::AiMaskSpec sub;
        sub.enabled = true;
        sub.mode = "subject";
        masks.push_back(std::move(sub));
      }
      if (st.exposure_instances.empty()) {
        push_if(st.exposure.mask.ai);
      } else {
        for (const auto& ep : st.exposure_instances) push_if(ep.mask.ai);
      }
      if (st.colorbalancergb_instances.empty()) {
        push_if(st.colorbalancergb.mask.ai);
      } else {
        for (const auto& cb : st.colorbalancergb_instances) push_if(cb.mask.ai);
      }
      if (st.toneequal_instances.empty()) {
        push_if(st.toneequal.mask.ai);
      } else {
        for (const auto& te : st.toneequal_instances) push_if(te.mask.ai);
      }
      push_if(st.diffuse.mask.ai);
      push_if(st.channelmixerrgb.mask.ai);
      push_if(st.colorequal.mask.ai);
      push_if(st.lut3d.mask.ai);
    }
    const double t0 = bt::now_ms();
    for (const auto& mid : models) {
      const std::string task = (mid == "ansel_raw_denoise")
                                   ? "ai_raw_denoise"
                                   : ((mid == "scunet_rgb_denoise") ? "ai_denoise" : "ai_upscale");
      std::string pw_err;
      if (!bt::NeuralDenoiseSrEngine::prewarm_model(mid, task, "", &pw_err))
        return fail(pw_err.find("[MODEL_NOT_INSTALLED]") != std::string::npos ? RpcError::ModelNotInstalled : RpcError::RenderFailed, pw_err);
    }
    std::string pw_err;
    if (!bt::AneEngine::prewarm_for_specs(masks, &pw_err))
      return fail(pw_err.find("[MODEL_NOT_INSTALLED]") != std::string::npos ? RpcError::ModelNotInstalled : RpcError::RenderFailed, pw_err);
    std::ostringstream os;
    os << "{\"prewarm_ms\":" << (bt::now_ms() - t0)
       << ",\"models_requested\":" << models.size()
       << ",\"masks_requested\":" << masks.size()
       << ",\"ai_cache\":" << bt::ai_cache_stats_json(true) << "}";
    return ok_json(os.str());
  }

  if (canon == "ai.cache_evict") {
    bool evict_all = false;
    if (jv(p, "all") != nil && !jv_bool(p, "all", evict_all)) {
      return fail(RpcError::InvalidParam, "INVALID_PARAM: ai.cache_evict 'all' must be a boolean");
    }
    bt::FeatureCache fc;
    uint64_t target_bytes = 0;
    double budget_mb = 0.0;
    // SAFETY: a malformed budget must never fall back to the default eviction.
    /// A boolean, a stringified number, NaN/Inf, zero or a negative budget is a
    /// typed INVALID_PARAM; only an omitted budget means "use the configured one".
    const JvNum budget = jv_num_strict(p, "budget_mb", budget_mb);
    if (budget == JvNum::Invalid) {
      return fail(RpcError::InvalidParam,
                  "INVALID_PARAM: ai.cache_evict 'budget_mb' must be a finite number > 0");
    }
    if (budget == JvNum::Value) {
      if (!(budget_mb > 0.0)) {
        return fail(RpcError::InvalidParam,
                    "INVALID_PARAM: ai.cache_evict 'budget_mb' must be > 0 (omit it to use the configured budget)");
      }
      const double bytes = budget_mb * 1024.0 * 1024.0;
      const double kMaxBudgetBytes = double(1ull << 50);  // 1 PiB ceiling keeps the cast in range
      target_bytes = (!std::isfinite(bytes) || bytes >= kMaxBudgetBytes) ? uint64_t(1ull << 50)
                                                                         : uint64_t(bytes);
    }
    const uint64_t removed = evict_all ? fc.evict_all() : fc.evict_to_budget(target_bytes);
    std::ostringstream os;
    os << "{\"evicted\":" << removed
       << ",\"feature_cache\":" << fc.stats_json(false) << "}";
    return ok_json(os.str());
  }

  if (canon == "ai.cache_precompute") {
    std::vector<bt::AiMaskSpec> masks;
    NSArray* masks_arr = jv(p, "masks");
    if (masks_arr != nil) {
      if (![masks_arr isKindOfClass:[NSArray class]]) {
        return fail(RpcError::InvalidParam, "INVALID_PARAM: 'masks' must be an array of {mode} specs");
      }
      for (NSObject* item in masks_arr) {
        if (![item isKindOfClass:[NSDictionary class]]) {
          return fail(RpcError::InvalidParam, "INVALID_PARAM: 'masks' entries must be objects");
        }
        NSDictionary* md = (NSDictionary*)item;
        bt::AiMaskSpec spec;
        spec.enabled = true;
        std::string mode;
        if (!jv_str(md, "mode", mode) || mode.empty()) {
          return fail(RpcError::InvalidParam, "INVALID_PARAM: each 'masks' entry needs a 'mode'");
        }
        if (!bt::is_supported_ai_mode(mode)) {
          return fail(RpcError::InvalidParam, "INVALID_PARAM: unknown mask mode '" + mode + "'");
        }
        spec.mode = mode;
        if (jv(md, "prompt") != nil && !jv_str(md, "prompt", spec.prompt)) {
          return fail(RpcError::InvalidParam, "INVALID_PARAM: 'prompt' must be a string");
        }
        masks.push_back(std::move(spec));
      }
    }
    double width_arg = 0, height_arg = 0;
    for (const auto& arg : {std::make_pair("width", &width_arg), std::make_pair("height", &height_arg)}) {
      const JvNum r = jv_num_strict(p, arg.first, *arg.second);
      if (r == JvNum::Invalid || (r == JvNum::Value && *arg.second < 0.0)) {
        return fail(RpcError::InvalidParam,
                    std::string("INVALID_PARAM: ai.cache_precompute '") + arg.first +
                        "' must be a finite non-negative number");
      }
    }
    const uint32_t vp_w = width_arg > 0 ? uint32_t(width_arg) : 0u;
    const uint32_t vp_h = height_arg > 0 ? uint32_t(height_arg) : 0u;

    if (!attach_source(*d, code, err)) return fail(code, err);
    std::string commit, ghash;
    GradeGraph g;
    const std::string ref = ref_param();
    if (!load_ref_graph(*d, ref, commit, ghash, g, code, err)) {
      std::string head_branch, head_commit_hash, herr;
      const bool unborn_head =
          d->store->head_branch(head_branch, herr) &&
          d->store->head_commit(head_commit_hash, herr) && head_commit_hash.empty() &&
          (ref.empty() || ref == head_branch);
      if (!unborn_head) return fail(code, err);
      code = RpcError::Ok;
      err.clear();
      commit.clear();
      g = GradeGraph{};
    }
    GradeGraph graded = g;
    fill_source(*d, graded);
    bt::PipeState state;
    if (!lower_graph_to_pipestate(graded, fs::path(d->raw_path).parent_path().string(),
                                  d->info, state, err)) {
      return fail(RpcError::RenderFailed, err);
    }
    state.enable_fusion = true;
    state.upscale = 0;
    auto needs_biref = [](const std::string& m) {
      return m == "subject" || m == "background" || m == "hair" || m == "clothes";
    };
    const bt::AiMaskSpec* chosen = nullptr;
    for (const auto& s : masks) {
      if (needs_biref(s.mode)) { chosen = &s; break; }
    }
    if (chosen == nullptr && !masks.empty()) chosen = &masks.front();
    if (chosen != nullptr) {
      state.ane.enabled = true;
      state.ane.mask = *chosen;
      state.ane.mask.enabled = true;
    } else if (!state.ane.mask.enabled && !(state.ane.enabled && state.ane.ai_subject_mask)) {
      state.ane.enabled = true;
      state.ane.mask.enabled = true;
      state.ane.mask.mode = "box";
      state.ane.mask.has_box = false;
    }

    bt::PipeStats stats{};
    if (!d->engine->process(state, vp_w, vp_h, false, stats, err)) {
      code = (err.find("[MODEL_NOT_INSTALLED]") != std::string::npos)
                 ? RpcError::ModelNotInstalled
                 : RpcError::RenderFailed;
      return fail(code, err);
    }
    bt::FeatureCache fc;
    std::ostringstream os;
    os << "{\"doc\":" << q(d->doc_id)
       << ",\"source_identity\":" << q(d->source_identity)
       << ",\"mask_ms\":" << stats.ai_mask_ms
       << ",\"mask_image_encoder_ms\":" << stats.ai_mask_image_encoder_ms
       << ",\"mask_prompt_ms\":" << stats.ai_mask_prompt_ms
       << ",\"mask_birefnet_ms\":" << stats.ai_mask_birefnet_ms
       << ",\"mask_disk_cache_hit\":" << (stats.ai_mask_disk_cache_hit ? "true" : "false")
       << ",\"mask_birefnet_disk_cache_hit\":" << (stats.ai_mask_birefnet_disk_cache_hit ? "true" : "false")
       << ",\"mask_disk_load_ms\":" << stats.ai_mask_disk_load_ms
       << ",\"feature_cache\":" << fc.stats_json(false) << "}";
    return ok_json(os.str());
  }

  /// ---- doc.open ----------------------------------------------------------
  if (canon == "doc.open") {
    std::string path;
    if (!jv_str(p, "path", path) || path.empty()) {
      return fail(RpcError::InvalidParam, "INVALID_PARAM: doc.open needs a 'path' string",
                  {"pass the RAW/RGB file to attach to the document"});
    }
    RpcError code = RpcError::Ok;
    std::string err;
    std::shared_ptr<DocState> d = open_doc(doc_id, path, code, err);
    if (!d) return fail(code, err);
    return ok_json(doc_json(*d));
  }

  if (canon == "doc.close") {
    if (docs.find(doc_id) == docs.end()) return fail(RpcError::DocNotFound, "DOC_NOT_FOUND: " + doc_id);
    const CloseTelemetry tel = close_doc(doc_id);
    std::ostringstream os;
    os << "{\"doc\":" << q(doc_id) << ",\"closed\":true"
       << ",\"released_source\":" << (tel.released_source ? "true" : "false")
       << ",\"cached_sources\":" << tel.cached_sources
       << ",\"cache_bytes\":" << tel.cache_bytes
       << ",\"metal_allocated_bytes\":" << tel.metal_allocated_bytes << "}";
    return ok_json(os.str());
  }

  /// ---- doc.get -----------------------------------------------------------
  if (canon == "doc.get") {
    std::string commit, ghash;
    GradeGraph g;
    if (!load_ref_graph(*d, ref_param(), commit, ghash, g, code, err)) return fail(code, err);
    GradeCommit meta;
    if (!d->store->get_commit(commit, meta, err)) return fail(RpcError::CommitNotFound, err);
    std::ostringstream os;
    os << "{\"doc\":" << q(d->doc_id) << ",\"commit\":" << q(commit)
       << ",\"graph\":" << graph_json(*d, g, ghash)
       << ",\"actor\":{\"kind\":" << q(meta.actor.kind) << ",\"id\":" << q(meta.actor.id)
       << ",\"model\":" << q(meta.actor.model) << "}"
       << ",\"message\":" << q(meta.message)
       << ",\"timestamp\":" << q(meta.timestamp_utc)
       << ",\"parents\":[" << join_q(meta.parents)
       << "],\"source_hash\":" << q(d->source_hash)
       << ",\"cfa_ptr\":" << q(d->cfa_ptr)
       << ",\"decode_count\":" << decode_count << "}";
    return ok_json(os.str());
  }

  if (canon == "doc.inspect") {
    std::string ref;
    /// `ref_requested` distinguishes "inspect the document's own active branch"
    /// from "inspect this exact ref". Only the former may legitimately be unborn:
    /// an explicitly named branch/commit that does not exist is a real error.
    const bool ref_requested = jv_str(p, "commit", ref) || jv_str(p, "branch", ref);
    std::string commit, ghash;
    /// An unborn branch (doc.open creates one before the first commit) has no
    /// graph to read, but inspection must still work: read-only verbs report the
    /// neutral baseline instead of failing and forcing a junk commit. An explicitly
    /// named branch that does not exist stays CommitNotFound.
    bool unborn = false;
    if (!resolve_ref(*d, ref, std::string(), commit, ghash, code, err)) {
      /// Only a ref that EXISTS but has no commits can be inspected: the store
      /// reports that case as CommitNotFound with the "(unborn branch)" marker, so
      /// match on the marker instead of on the error code alone. A branch that was
      /// never created and a bogus commit hash are hard errors.
      const bool unborn_ref = err.find("unborn branch") != std::string::npos;
      bool inspectable_unborn = !ref_requested;
      if (ref_requested && unborn_ref) {
        /// HEAD/@ always name the document's own branch; any other named branch
        /// must actually exist in the store to count as an inspectable unborn.
        inspectable_unborn = ref == "HEAD" || ref == "@";
        if (!inspectable_unborn) {
          std::vector<std::string> branches;
          std::string lerr;
          if (d->store->list_branches(branches, lerr)) {
            inspectable_unborn = std::find(branches.begin(), branches.end(), ref) != branches.end();
          }
        }
        if (!inspectable_unborn) err = "no commit for '" + ref + "' (branch does not exist)";
      }
      if (code != RpcError::CommitNotFound || !unborn_ref || !inspectable_unborn) return fail(code, err);
      unborn = true;
      code = RpcError::Ok;
      err.clear();
      commit.clear();
    }
    GradeGraph g;
    if (unborn) {
      g = neutral_base_graph(*d, GradeGraph());
    } else if (!d->store->graph_of_commit(commit, g, ghash, err)) {
      return fail(RpcError::CommitNotFound, err);
    }

    OutputSpec spec;
    std::string spec_err;
    if (!parse_output_spec(jv_dict(p, "output"), spec, spec_err)) {
      return fail(RpcError::InvalidParam, spec_err);
    }
    spec.format = OutputFormat::None;  // inspect never writes a file

    /// The metrics come from a real render of this commit, so they describe the
    /// exact pixels an export would contain (no proxy, no thumbnail).
    RenderResult rr;
    if (!render_commit(*d, commit, g, spec, std::string(), nullptr, rr, code, err,
                        /*want_metrics=*/true)) {
      return fail(code, err);
    }
    /// `branch` echoes the branch NAME (never an empty string when the caller
    /// omitted it and the head branch was used).
    rr.branch = ref;
    if (rr.branch.size() == 64 && rr.branch.find_first_not_of("0123456789abcdef") == std::string::npos) {
      rr.branch.clear();  // a raw commit hash is not a branch name
    }
    if (rr.branch.empty()) d->store->head_branch(rr.branch, err);
    if (rr.branch.empty()) rr.branch = "HEAD";
    const SourceExif probe = probe_source_exif(d->raw_path);
    std::ostringstream os;
    os << "{\"doc\":" << q(d->doc_id) << ",\"branch\":" << q(rr.branch)
       << ",\"commit\":" << q(commit)
       << ",\"graph_hash\":" << q(rr.graph_hash)
       << ",\"render_key\":" << q(rr.render_key)
       << ",\"pixels_sha256\":" << q(rr.pixels_sha256)
       << ",\"source_hash\":" << q(d->source_hash)
       << ",\"path\":" << q(d->raw_path)
       << ",\"width\":" << rr.width << ",\"height\":" << rr.height
       << ",\"bit_depth\":" << rr.bit_depth
       << ",\"op_count\":" << g.nodes.size()
       << ",\"exif\":{\"make\":" << q(probe.ok ? probe.make : d->info.make)
       << ",\"model\":" << q(probe.ok && !probe.model.empty() ? probe.model : d->info.model)
       << ",\"lens\":" << q(probe.ok && !probe.lens.empty() ? probe.lens : d->info.lens_name)
       << ",\"focal_mm\":" << fnum(d->info.focal_mm)
       << ",\"iso\":" << fnum(probe.iso > 0.0f ? probe.iso : d->info.iso)
       << ",\"aperture\":" << fnum(probe.aperture > 0.0f ? probe.aperture : d->info.aperture)
       << ",\"shutter\":" << fnum(probe.shutter > 0.0f ? probe.shutter : d->info.shutter)
       << ",\"orientation\":" << d->info.exif_orientation
       << ",\"timestamp\":" << q(probe.timestamp)
       << ",\"capture_datetime\":"
       << q(!probe.timestamp.empty() ? probe.timestamp : d->info.capture_datetime)
       << ",\"date_time_original\":"
       << q(!probe.timestamp.empty() ? probe.timestamp : d->info.capture_datetime)
       << ",\"is_rgb_input\":" << (d->info.is_rgb_input ? "true" : "false")
       << ",\"sensor\":[" << d->info.raw_width << "," << d->info.raw_height << "]"
       /// `rawprepare` is the frame every raster mask must match and the size
       /// `ai_mask export_png` writes; `active` is the post-rawprepare sensor
       /// window (sensor minus the masked border), exposed so an agent never has
       /// to guess which of the two numbers a given tool wants.
       << ",\"rawprepare\":[" << d->info.rawprepare_width << "," << d->info.rawprepare_height << "]"
       << ",\"rawprepare_offset\":[" << d->info.crop_left << "," << d->info.crop_top << "]"
       << ",\"active\":[" << d->info.width << "," << d->info.height << "]}"
       << ",\"unborn\":" << (unborn ? "true" : "false")
       << ",\"metrics\":" << metrics_json(rr.metrics)
       << ",\"audit\":{\"nan_count\":" << rr.nan_count << ",\"inf_count\":" << rr.inf_count << "}"
       << ",\"timing_ms\":" << rr.timing_ms
       << ",\"gpu_ms\":" << rr.gpu_ms
       << ",\"decode_count\":" << rr.decode_count
       << ",\"cfa_ptr\":" << q(rr.cfa_ptr)
       << ",\"ai_cache\":" << bt::ai_cache_stats_json(true);
    if (unborn) {
      os << ",\"hint\":" << q("branch '" + rr.branch +
                               "' has no commit yet: this inspection describes the neutral "
                               "baseline (0 EV exposure + AgX); call grade.apply to land the "
                               "first commit");
    }
    os << "}";
    return ok_json(os.str());
  }

  /// ---- render ------------------------------------------------------------
  if (canon == "render") {
    const std::string ref = ref_param();
    std::string commit, ghash;
    GradeGraph g;
    if (!load_ref_graph(*d, ref, commit, ghash, g, code, err)) return fail(code, err);

    OutputSpec spec;
    std::string spec_err;
    if (!parse_output_spec(jv_dict(p, "output"), spec, spec_err)) {
      return fail(RpcError::InvalidParam, spec_err);
    }
    std::string out_path;
    jv_str(p, "out_path", out_path);
    bool cache_only = false;
    jv_bool(p, "cache_only", cache_only);
    if (cache_only) spec.format = OutputFormat::None;

    /// `not_executed_ops` (+ one `OP_UNSUPPORTED` warning) names every graph node
    /// the engine has no native behaviour for, so a commit can never silently
    /// render without part of its grade. `studio_note` is documentation, not an
    /// operation, and is excluded.
    std::vector<std::string> not_executed;
    for (const auto& n : g.nodes) {
      if (n.op == kStudioNoteOp) continue;
      if (!bt::engine_applies_op(n.op)) not_executed.push_back(n.op);
    }
    std::sort(not_executed.begin(), not_executed.end());
    not_executed.erase(std::unique(not_executed.begin(), not_executed.end()), not_executed.end());

    ViewOptions view;
    NSDictionary* vj = jv_dict(p, "view");
    bool has_view = false;
    if (vj) {
      has_view = true;
      jv_bool(vj, "edr", view.edr);
      jv_bool(vj, "zebras", view.zebras);
      jv_bool(vj, "soft_proof", view.soft_proof);
      jv_str(vj, "soft_proof_profile", view.soft_proof_profile);
      /// P18 Track C — display-only out-of-gamut warning + custom ICC soft-proof.
      jv_bool(vj, "gamut_warning", view.gamut_warning);
      jv_str(vj, "soft_proof_icc_path", view.soft_proof_icc_path);
    }

    bool include_metrics = false;
    jv_bool(p, "include_metrics", include_metrics);

    RenderResult rr;
    if (!render_commit(*d, commit, g, spec, out_path, has_view ? &view : nullptr, rr, code, err,
                        include_metrics)) {
      return fail(code, err);
    }
    rr.branch = ref;
    std::ostringstream os;
    os << "{\"doc\":" << q(rr.doc_id) << ",\"branch\":" << q(rr.branch)
       << ",\"commit\":" << q(rr.commit)
       << ",\"graph_hash\":" << q(rr.graph_hash)
       << ",\"render_key\":" << q(rr.render_key)
       << ",\"pixels_sha256\":" << q(rr.pixels_sha256)
       << ",\"file_sha256\":" << q(rr.file_sha256)
       << ",\"source_hash\":" << q(rr.source_hash)
       << ",\"output_path\":" << q(rr.output_path)
       << ",\"width\":" << rr.width << ",\"height\":" << rr.height
       << ",\"bit_depth\":" << rr.bit_depth
       << ",\"timing_ms\":" << rr.timing_ms
       << ",\"gpu_ms\":" << rr.gpu_ms
       << ",\"export_ms\":" << rr.export_ms
       << ",\"dispatches\":" << rr.dispatches
       << ",\"fused_ops\":" << rr.fused_ops
       << ",\"decode_count\":" << rr.decode_count
       << ",\"cfa_ptr\":" << q(rr.cfa_ptr)
       << ",\"view_display_only\":" << (rr.view_display_only ? "true" : "false")
       << ",\"roi\":{\"applied\":" << (rr.has_roi ? "true" : "false")
       << ",\"x0\":" << fnum(rr.roi[0]) << ",\"y0\":" << fnum(rr.roi[1])
       << ",\"x1\":" << fnum(rr.roi[2]) << ",\"y1\":" << fnum(rr.roi[3]) << "}"
       << ",\"icc\":{\"embedded\":" << (rr.icc_embedded ? "true" : "false")
       << ",\"path\":" << q(spec.icc_path) << ",\"color_space\":" << q(spec.color_space) << "}"
       << ",\"ai\":{\"mask_ms\":" << rr.ai_mask_ms
         << ",\"mask_image_encoder_ms\":" << rr.ai_mask_image_encoder_ms
         << ",\"mask_prompt_ms\":" << rr.ai_mask_prompt_ms
         << ",\"mask_birefnet_ms\":" << rr.ai_mask_birefnet_ms
         << ",\"mask_disk_cache_hit\":" << (rr.ai_mask_disk_cache_hit ? "true" : "false")
         << ",\"mask_birefnet_disk_cache_hit\":" << (rr.ai_mask_birefnet_disk_cache_hit ? "true" : "false")
         << ",\"mask_disk_load_ms\":" << rr.ai_mask_disk_load_ms
         << ",\"raw_denoise_ms\":" << rr.ai_raw_denoise_ms
         << ",\"rgb_denoise_ms\":" << rr.ai_rgb_denoise_ms
         << ",\"upscale_ms\":" << rr.ai_upscale_ms << "}"
         << ",\"ai_cache\":" << bt::ai_cache_stats_json(true);
    if (rr.has_metrics) os << ",\"metrics\":" << metrics_json(rr.metrics);
    if (!not_executed.empty()) {
      os << ",\"warnings\":[{\"code\":\"OP_UNSUPPORTED\",\"message\":"
         << q("these grade nodes have no native engine operation and render as "
              "pass-through")
         << ",\"ops\":[" << join_q(not_executed) << "]}]";
    }
    os << ",\"not_executed_ops\":[" << join_q(not_executed)
       << "],\"audit\":{\"nan_count\":" << rr.nan_count << ",\"inf_count\":" << rr.inf_count << "}}";
    return ok_json(os.str());
  }

  /// ---- render.compare ----------------------------------------------------
  if (canon == "render.compare") {
    std::string a, b;
    if (!jv_str(p, "a", a) || a.empty()) {
      return fail(RpcError::InvalidParam, "INVALID_PARAM: render.compare needs 'a'");
    }
    if (!jv_str(p, "b", b) || b.empty()) {
      return fail(RpcError::InvalidParam, "INVALID_PARAM: render.compare needs 'b'");
    }
    OutputSpec spec;
    std::string spec_err;
    if (!parse_output_spec(jv_dict(p, "output"), spec, spec_err)) {
      return fail(RpcError::InvalidParam, spec_err);
    }
    spec.format = OutputFormat::None;  // compare never writes files

    auto render_ref = [&](const std::string& ref, RenderResult& rr, std::string& e) -> bool {
      std::string c, gh;
      GradeGraph g;
      if (!load_ref_graph(*d, ref, c, gh, g, code, e)) return false;
      return render_commit(*d, c, g, spec, std::string(), nullptr, rr, code, e);
    };
    RenderResult ra, rb;
    std::string e1;
    if (!render_ref(a, ra, e1)) return fail(code, e1);
    std::string e2;
    if (!render_ref(b, rb, e2)) return fail(code, e2);
    std::ostringstream os;
    os << "{\"a\":{\"ref\":" << q(a) << ",\"commit\":" << q(ra.commit)
       << ",\"render_key\":" << q(ra.render_key)
       << ",\"pixels_sha256\":" << q(ra.pixels_sha256) << "}"
       << ",\"b\":{\"ref\":" << q(b) << ",\"commit\":" << q(rb.commit)
       << ",\"render_key\":" << q(rb.render_key)
       << ",\"pixels_sha256\":" << q(rb.pixels_sha256) << "}"
       << ",\"identical\":" << (ra.pixels_sha256 == rb.pixels_sha256 ? "true" : "false")
       << ",\"same_render_key\":" << (ra.render_key == rb.render_key ? "true" : "false")
       << ",\"decode_count\":" << decode_count << "}";
    return ok_json(os.str());
  }

  return std::string();
}

bool StudioKernel::Impl::render_texture(const std::string& doc_id, const std::string& ref_or_commit,
                                          void* mtl_texture, const ViewOptions& view, bool original,
                                          PipeStats& out_stats, std::string& err) {
  if (!device || !mtl_texture) {
    err = "RENDER_FAILED: kernel not initialized or no drawable texture";
    return false;
  }
  std::lock_guard<std::mutex> lk(mu);
  RpcError code = RpcError::Ok;
  DocState* d = doc(doc_id, code, err);
  if (!d) return false;
  std::string commit, ghash;
  if (!resolve_ref(*d, original ? std::string() : ref_or_commit, std::string(), commit, ghash, code, err)) {
    return false;
  }
  GradeGraph g;
  if (!d->store->graph_of_commit(commit, g, ghash, err)) return false;
  if (!attach_source(*d, code, err)) return false;

  GradeGraph graded = original ? neutral_base_graph(*d, g) : std::move(g);
  if (!original) fill_source(*d, graded);

  bt::PipeState state;
  std::string lerr;
  if (!lower_graph_to_pipestate(graded, fs::path(d->raw_path).parent_path().string(), d->info, state, lerr)) {
    err = lerr;
    return false;
  }
  apply_view_options(view, state);
  id<MTLTexture> tex = (__bridge id<MTLTexture>)mtl_texture;
  last_rendered_doc = d->doc_id;
  // WHY: P21 Wave 3 — every caller of this path (bt_studio_render_to_texture from
  // WHY: StudioKernelClient.renderToTexture, bench/test_studio_drawable.mm and the p18 pixel-hash
  // WHY: probes) reads the drawable pixels and out_stats immediately after return, so the
  // WHY: synchronous wait stays the default here; the interactive opt-in lives in bt_capi.
  return d->engine->render_to_drawable(state, tex, out_stats, err);
}

/// Agent-facing method catalogue: ONE entry per Studio Kernel method, with the
/// input fields generated from the same `method_fields()` table the dispatcher
/// validates against, so the agent contract can never drift from the
/// implementation. This is the ONLY agent surface; there is no second protocol,
/// no tool namespace and no hand-maintained schema.
std::string studio_methods_json() {
  std::ostringstream os;
  os << "[";
  bool first = true;
  for (const auto& m : method_registry()) {
    if (!first) os << ",";
    first = false;
    os << "{\"method\":" << q(m.name) << ",\"description\":" << q(m.desc)
       << ",\"fields\":{";
    for (size_t i = 0; i < m.fields.size(); ++i) {
      if (i) os << ",";
      os << q(m.fields[i]) << ":{\"type\":" << q(field_json_type(arg_type_name(m.name, m.fields[i])))
         << ",\"accepts\":" << q(arg_type_name(m.name, m.fields[i])) << "}";
    }
    os << "},\"required\":[" << m.required << "]}";
  }
  os << "]";
  return os.str();
}

}  // namespace studio
}  // namespace bt
