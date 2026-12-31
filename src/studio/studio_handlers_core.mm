/// Studio Kernel split — document/branch, grade/ledger, analysis and batch RPC
/// handlers. Every branch replies through the shared RpcCall context.

#include "studio/studio_kernel_internal.h"

#include "silicon/decisional_engine.h"

#include <algorithm>
#include <cmath>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace bt {
namespace studio {

namespace {

bt::CullTelemetryInput decisional_telemetry_input_from(const bt::CullResult& r) {
  bt::CullTelemetryInput in;
  in.path = r.path;
  in.timestamp_sec = r.timestamp_sec;
  in.dhash_64 = r.dhash_64;
  in.has_dhash = r.has_dhash;
  in.raw_sharpness = r.raw_sharpness;
  in.focus_sharpness = r.focus_sharpness;
  in.face_count = r.face_count;
  in.eyes_open = r.eyes_open;
  in.eye_closed_confidence = r.eye_closed_confidence;
  in.mean_luma = r.mean_luma;
  in.clip_hi_pct = r.clip_hi_pct;
  in.clip_lo_pct = r.clip_lo_pct;
  in.iso = r.iso;
  in.has_subject_box = r.has_subject_box;
  for (int k = 0; k < 4; ++k) in.subject_box[k] = r.subject_box[k];
  return in;
}

/// P29: the compact deterministic telemetry packet the decisional helper reads (no guessed
/// values). The packet drops the provenance prose and the third decimal and keeps the
/// thumbnail box, which the model ties to its noise cue (dropping it drifts noisy by +0.03
/// in a 32-frame A/B), plus the frame id "frame-0": the helper rejects an image asset no
/// text names.
///
/// P32-2: raw_sharpness, focus_sharpness, mean_luma and iso are withheld on purpose. They
/// are uncalibrated proxies on a scale the VLM cannot verify against the pixels, and the
/// policy already blends 0.20 * telemetry on its own, so sending them anchors the model
/// against its own vision (d1-2B keeper 4.33 / blur 0.76 with them, 5.26 / 0.37 without).
std::string decisional_state_json(const bt::CullResult& r, const std::string& frame_id) {
  std::ostringstream os;
  os << std::fixed << std::setprecision(2);
  os << "{\"frame\":\"" << json_escape(frame_id) << "\""
     << ",\"thumb_w\":" << r.thumb_w
     << ",\"thumb_h\":" << r.thumb_h
     << ",\"face_count\":" << r.face_count
     << ",\"eyes_open\":" << (r.eyes_open ? "true" : "false")
     << ",\"eye_closed_confidence\":" << r.eye_closed_confidence
     << ",\"highlight_clip_pct\":" << r.clip_hi_pct
     << ",\"shadow_clip_pct\":" << r.clip_lo_pct
     << "}";
  return os.str();
}

float decisional_clamp01_f(float v) { return std::isfinite(v) ? std::clamp(v, 0.0f, 1.0f) : 0.0f; }

bt::DecisionalCullScores decisional_scores_from_log(const bt::DecisionLog& log) {
  bt::DecisionalCullScores s;
  s.present = true;
  s.has_decision_meta = true;
  s.model_commit = log.checkpoint_commit;
  s.latency_ms = log.latency_ms;
  for (const auto& a : log.answers) {
    if (a.question_id == "blur") s.blur_noul = decisional_clamp01_f(float(a.noul));
    else if (a.question_id == "underexposed") s.under_noul = decisional_clamp01_f(float(a.noul));
    else if (a.question_id == "highlights_clipped") s.hiclip_noul = decisional_clamp01_f(float(a.noul));
    else if (a.question_id == "noisy") s.denoise_noul = decisional_clamp01_f(float(a.noul));
    else if (a.question_id == "keeper") {
      const double level = std::isfinite(a.score) ? std::clamp(a.score, 0.0, 9.0) : 0.0;
      s.keeper_score_1_10 = float(level + 1.0);
      s.choice_confidence = decisional_clamp01_f(float(a.confidence));
    }
  }
  return s;
}

/// The one decisional request for a frame (identical question set to blazingtable cull).
bool decisional_request_for(const bt::CullResult& r, const std::string& thumb_b64,
                            uint32_t thumb_edge, bool fast_long_side,
                            bt::DecisionRequest& req, std::string& err) {
  const uint32_t edge = thumb_edge > 0 ? thumb_edge : std::max(r.thumb_w, r.thumb_h);
  const uint32_t long_side = std::clamp<uint32_t>(edge, 64u, 2048u);
  // WHY: the helper rejects an image asset no text names, so the state packet
  // WHY: carries the same "frame-0" id the asset slot is registered under.
  bt::DecisionRequestBuilder builder(decisional_state_json(r, "frame-0"));
  builder.add_image_base64("frame-0", thumb_b64);
  builder.set_fast(fast_long_side);
  builder.set_long_side(int(long_side));
  builder.add_noul("blur",
                   "Blurred by camera shake or missed focus? Judge the image itself, not the telemetry.",
                   "crisp focus, sharp detail",
                   "soft, out of focus, or motion blur");
  builder.add_score("keeper", "Rate the photo as a keeper for a client gallery on a 1-10 scale.",
                    {"1 reject", "2 poor", "3 below average", "4 average", "5 decent", "6 good",
                     "7 strong", "8 very good", "9 excellent", "10 keeper"});
  builder.add_noul("underexposed",
                   "Is the photo underexposed by a stop or more (too dark, shadow detail crushed)?");
  builder.add_noul("highlights_clipped", "Highlights clipped beyond recovery?");
  builder.add_noul("noisy", "Visibly noisy or grainy from high ISO?");
  if (!builder.ok() || !builder.build(req, err)) {
    if (!builder.error().empty()) err = builder.error();
    return false;
  }
  return true;
}

}  // namespace

std::string StudioKernel::Impl::handle_core(RpcCall& c) {
  NSDictionary* p = c.p;
  const std::string& reply_id = c.id;
  const std::string& canon = c.canon;
  const std::string& method = c.method;
  const std::string& doc_id = c.doc_id;
  DocState* d = c.d;
  RpcError& code = c.code;
  std::string& err = c.err;
  auto fail = [&](RpcError code_, const std::string& msg, std::vector<std::string> hints = {}) {
    return c.fail(code_, msg, std::move(hints));
  };
  auto ok_json = [&](const std::string& payload) { return c.ok_json(payload); };
  auto need_branch_arg = [&](DocState& dd, std::string& branch, std::string& out_err) {
    return c.need_branch_arg(dd, branch, out_err);
  };
  auto parse_branch_name = [&](const std::string& verb, std::string& name, std::string& err_resp) {
    return c.parse_branch_name(verb, name, err_resp);
  };
  auto has_branch = [&](DocState& dd, const std::string& name, RpcError& code_, std::string& out_err) {
    return c.has_branch(dd, name, code_, out_err);
  };
  auto load_ref_graph = [&](DocState& dd, const std::string& ref, std::string& commit,
                            std::string& ghash, GradeGraph& g, RpcError& code_,
                            std::string& out_err) {
    return c.load_ref_graph(dd, ref, commit, ghash, g, code_, out_err);
  };
  auto ref_param = [&]() { return c.ref_param(); };
  auto decisional_payload = [&]() {
      const bt::DecisionalEngine& engine = bt::DecisionalEngine::shared();
    const std::string light = engine.status_light_json();
    return light.substr(1, light.size() - 2) + ",\"detail\":" + engine.status_json();
  };
  auto not_installed_message = [](const std::string& raw) {
    if (raw.find("[MODEL_NOT_INSTALLED]") != std::string::npos) return raw;
    return std::string("[MODEL_NOT_INSTALLED] ") +
           (raw.empty() ? std::string("hs-decide-1-flash runtime unavailable") : raw);
  };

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

  /// ---- doc.log -----------------------------------------------------------
  if (canon == "doc.log") {
    std::string branch;
    if (!need_branch_arg(*d, branch, err)) return fail(RpcError::StoreFailure, err);
    double limit = 100;
    jv_num(p, "limit", limit);
    std::vector<ReflogEntry> log;
    if (!d->store->reflog(branch, log, err)) return fail(RpcError::BranchNotFound, err);
    std::ostringstream os;
    os << "{\"doc\":" << q(d->doc_id) << ",\"branch\":" << q(branch) << ",\"entries\":[";
    size_t emitted = 0;
    const size_t cap = size_t(std::max(0.0, limit));
    for (auto it = log.rbegin(); it != log.rend() && emitted < cap; ++it, ++emitted) {
      if (emitted) os << ",";
      os << "{\"seq\":" << it->seq << ",\"action\":" << q(reflog_action_name(it->action))
         << ",\"from\":" << q(it->from_commit) << ",\"to\":" << q(it->to_commit)
         << ",\"message\":" << q(it->message)
         << ",\"timestamp\":" << q(it->timestamp_utc) << "}";
    }
    os << "]}";
    return ok_json(os.str());
  }

  /// ---- doc.diff ----------------------------------------------------------
  if (canon == "doc.diff") {
    std::string from, to;
    if (!jv_str(p, "from", from) || from.empty()) {
      return fail(RpcError::InvalidParam, "INVALID_PARAM: doc.diff needs 'from'",
                  {"use a commit hash or a branch name"});
    }
    if (!jv_str(p, "to", to) || to.empty()) {
      return fail(RpcError::InvalidParam, "INVALID_PARAM: doc.diff needs 'to'",
                  {"use a commit hash or a branch name"});
    }
    std::string ca, cb, gha, ghb;
    GradeGraph ga, gb;
    if (!load_ref_graph(*d, from, ca, gha, ga, code, err)) return fail(code, err);
    if (!load_ref_graph(*d, to, cb, ghb, gb, code, err)) return fail(code, err);
    const auto changed = changed_ops(ga, gb);
    std::ostringstream os;
    os << "{\"from\":" << q(ca) << ",\"to\":" << q(cb)
       << ",\"from_graph\":" << q(gha) << ",\"to_graph\":" << q(ghb)
       << ",\"identical\":" << (gha == ghb ? "true" : "false")
       << ",\"changed_ops\":[" << join_q(changed) << "]}";
    return ok_json(os.str());
  }

  /// ---- branch.create / list / checkout / delete --------------------------
  if (canon == "branch.list") {
    std::vector<std::string> branches;
    if (!d->store->list_branches(branches, err)) return fail(RpcError::StoreFailure, err);
    std::string head;
    d->store->head_branch(head, err);
    std::ostringstream os;
    os << "{\"doc\":" << q(d->doc_id) << ",\"head\":" << q(head) << ",\"branches\":[";
    for (size_t i = 0; i < branches.size(); ++i) {
      if (i) os << ",";
      std::string bh;
      std::string berr;
      d->store->branch_head(branches[i], bh, berr);
      os << "{\"name\":" << q(branches[i]) << ",\"head\":" << q(bh)
         << ",\"current\":" << (branches[i] == head ? "true" : "false") << "}";
    }
    os << "]}";
    return ok_json(os.str());
  }

  if (canon == "branch.create") {
    std::string name, err_resp;
    if (!parse_branch_name("branch.create", name, err_resp)) return err_resp;
    std::string from;
    jv_str(p, "from", from);
    std::string commit, ghash;
    if (!resolve_ref(*d, from, std::string(), commit, ghash, code, err)) return fail(code, err);
    if (!d->store->create_branch(name, commit, err)) {
      return fail(RpcError::BranchNotFound, err);
    }
    std::ostringstream os;
    os << "{\"branch\":" << q(name) << ",\"head\":" << q(commit) << "}";
    return ok_json(os.str());
  }

  if (canon == "branch.checkout") {
    std::string name, err_resp;
    if (!parse_branch_name("branch.checkout", name, err_resp)) return err_resp;
    /// branch_head() reports an empty head for a name that simply does not exist,
    /// so existence must be checked explicitly before checkout.
    const bool exists = has_branch(*d, name, code, err);
    if (code != RpcError::Ok) return fail(code, err);
    if (!exists) {
      return fail(RpcError::BranchNotFound, "BRANCH_NOT_FOUND: no branch '" + name + "'",
                  {"call branch.list to see the existing branches"});
    }
    std::string head;
    if (!d->store->branch_head(name, head, err)) return fail(RpcError::BranchNotFound, err);
    if (!d->store->checkout(name, err)) return fail(RpcError::StoreFailure, err);
    std::ostringstream os;
    os << "{\"doc\":" << q(d->doc_id) << ",\"branch\":" << q(name) << ",\"head\":" << q(head) << "}";
    return ok_json(os.str());
  }

  if (canon == "branch.delete") {
    std::string name, err_resp;
    if (!parse_branch_name("branch.delete", name, err_resp)) return err_resp;
    std::string head;
    if (!d->store->branch_head(name, head, err)) {
      return fail(RpcError::BranchNotFound, "BRANCH_NOT_FOUND: no branch '" + name + "'");
    }
    if (!d->store->delete_branch(name, err)) {
      const bool invalid = err.rfind("INVALID_ARGUMENT", 0) == 0;
      return fail(invalid ? RpcError::InvalidParam : RpcError::StoreFailure, err,
                  invalid ? std::vector<std::string>{"check out another branch first"} : std::vector<std::string>{});
    }
    std::ostringstream os;
    os << "{\"branch\":" << q(name) << ",\"deleted\":true}";
    return ok_json(os.str());
  }

  /// ---- grade.apply / grade.patch (CAS + AI Edit Ledger provenance) -------
  if (canon == "grade.apply" || canon == "grade.patch") {
    std::string branch;
    if (!need_branch_arg(*d, branch, err)) return fail(RpcError::StoreFailure, err);
    std::string expect_head;
    if (!jv_str(p, "expect_head", expect_head)) {
      return fail(RpcError::InvalidParam, "INVALID_PARAM: " + method + " requires 'expect_head'",
                  {"pass the current head commit, or \"*\" to force (dangerous)"});
    }
    const bool is_patch = (canon == "grade.patch");
    NSArray* ops = jv_array(p, "ops");
    NSArray* patches = jv_array(p, "patches");
    if (is_patch) {
      if (!patches) {
        return fail(RpcError::InvalidParam, "INVALID_PARAM: grade.patch requires a 'patches' array",
                    {"[{action:\"add_instance\",op:\"diffuse\",params:{...}}, {action:\"disable\",op:\"exposure\"}]"});
      }
    } else if (!ops) {
      return fail(RpcError::InvalidParam, "INVALID_PARAM: grade.apply requires an 'ops' array");
    }

    /// Base graph: the branch head (empty graph for an unborn branch).
    GradeGraph base;
    std::string head_commit;
    std::string herr;
    d->store->branch_head(branch, head_commit, herr);
    std::string base_graph_hash;
    if (!head_commit.empty()) {
      if (!d->store->graph_of_commit(head_commit, base, base_graph_hash, err)) {
        return fail(RpcError::CommitNotFound, err);
      }
    }
    fill_source(*d, base);

    GradeGraph next;
    uint32_t applied = 0;
    if (is_patch) {
      next = base;
      const int rc = apply_patches(patches, next, err, applied);
      if (rc != 0) return fail(static_cast<RpcError>(rc), err);
    } else if (!graph_from_ops(ops, base, next, err)) {
      return fail(rpc_error_from_prefix(err), err);
    }

    ActorInfo default_actor;
    default_actor.kind = "human";
    Impl::CommitOutcome co;
    if (!commit_graph(*d, branch, expect_head, base, std::move(next), p, default_actor, method, co, code,
                      err)) {
      return fail(code, err, code == RpcError::RevisionConflict
                                  ? std::vector<std::string>{"re-read the branch head and retry with the new expect_head"}
                                  : std::vector<std::string>{});
    }
    std::string payload = commit_outcome_json(*d, co);
    if (is_patch) {
      payload.erase(payload.size() - 1);  // drop closing brace, append patch telemetry
      payload += ",\"patches_applied\":" + std::to_string(applied) + "}";
    }
    return ok_json(payload);
  }

  /// ---- doc.inspect (EXIF + graph + optical telemetry) ---------------------
  /// ---- P18 Track C: scopes.inspect ---------------------------------------
  /// Live GPU pro scope metrics (vectorscope, waveform, parade, gamut) of the
  /// most recent drawable render. The GPU accumulates them atomically; the UI
  /// never reads a frame of pixels back.
  if (canon == "scopes.inspect") {
    ScopeMetrics m;
    bool have = false;
    auto it = docs.find(last_rendered_doc);
    if (it != docs.end() && it->second->engine) have = it->second->engine->scope_metrics(m);
    const bool vt = have && it->second->engine->scope_texture(0) != nullptr;
    const bool wt = have && it->second->engine->scope_texture(1) != nullptr;
    const bool pt = have && it->second->engine->scope_texture(2) != nullptr;
    std::ostringstream os;
    os << "{\"doc\":" << q(last_rendered_doc.empty() ? d->doc_id : last_rendered_doc)
       << ",\"valid\":" << (have && m.valid ? "true" : "false")
       << ",\"vectorscope_skin_line_pct\":" << fnum(m.vectorscope_skin_line_pct)
       << ",\"vectorscope_mean_hue_deg\":" << fnum(m.vectorscope_mean_hue_deg)
       << ",\"vectorscope_mean_chroma\":" << fnum(m.vectorscope_mean_chroma)
       << ",\"gamut_out_of_gamut_pixels\":" << m.gamut_out_of_gamut_pixels
       << ",\"gamut_total_pixels\":" << m.gamut_total_pixels
       << ",\"gamut_out_of_gamut_pct\":" << fnum(m.gamut_out_of_gamut_pct)
       << ",\"luma_min\":" << fnum(m.luma_min)
       << ",\"luma_p50\":" << fnum(m.luma_p50)
       << ",\"luma_max\":" << fnum(m.luma_max)
       << ",\"scope_textures\":{\"vectorscope\":" << (vt ? "true" : "false")
       << ",\"waveform\":" << (wt ? "true" : "false")
       << ",\"parade\":" << (pt ? "true" : "false") << "}}";
    return ok_json(os.str());
  }

  /// ---- decisional.status / warm / evict / scrub (P22-A warm residency) ----
  if (canon == "decisional.status") {
    return ok_json("{" + decisional_payload() + "}");
  }

  if (canon == "decisional.warm") {
    bt::DecisionalEngine& engine = bt::DecisionalEngine::shared();
    if (!(engine.running() && engine.resident())) {
      // WHY: an evicted helper holds no MX weights; restarting is the only helper-protocol
      // WHY: path that reloads the bundle, so an explicit warm restores residency.
      if (engine.running()) engine.stop();
      std::string serr;
      if (!engine.start(bt::DecisionalEngine::config_from_env(), serr)) {
        return fail(RpcError::ModelNotInstalled, not_installed_message(serr),
                    {"install the hs-decide-1-flash bundle with: blazingtable models install --model hs-decide-1-flash"});
      }
    }
    return ok_json("{" + decisional_payload() + "}");
  }

  if (canon == "decisional.evict") {
    std::string eerr;
    if (!bt::DecisionalEngine::shared().evict(&eerr)) {
      return fail(RpcError::RenderFailed, "DECISION_EVICT_FAILED: " + eerr);
    }
    return ok_json("{" + decisional_payload() + "}");
  }

  if (canon == "decisional.scrub") {
    bool active = false;
    if (jv(p, "active") == nil || !jv_bool(p, "active", active)) {
      return fail(RpcError::InvalidParam, "INVALID_PARAM: decisional.scrub needs a boolean 'active'");
    }
    bt::DecisionalEngine::set_interactive_scrubbing(active);
    return ok_json("{" + decisional_payload() + "}");
  }

  /// ---- shoot.cull (READ-ONLY directory scan + parallel ANE culling) ------
  if (canon == "shoot.cull") {
    std::string path;
    if (!jv_str(p, "path", path) || path.empty()) {
      return fail(RpcError::InvalidParam, "INVALID_PARAM: shoot.cull needs a 'path' (dir or file)");
    }
    std::error_code ec;
    if (!fs::exists(path, ec)) {
      return fail(RpcError::InvalidParam, "INVALID_PARAM: no such path: " + path);
    }
    double limit = 0;
    jv_num(p, "limit", limit);
    const size_t cap = size_t(std::max(0.0, limit));
    std::vector<std::string> targets = collect_target_images(path);
    if (targets.empty()) {
      return fail(RpcError::InvalidParam, "INVALID_PARAM: no supported images under " + path,
                  {"shoot.cull accepts .dng/.arw/.cr2/.cr3/.nef/.raf/.orf/.rw2 and RGB files"});
    }
    if (cap > 0 && targets.size() > cap) targets.resize(cap);
    bool decisional = false;
    if (jv(p, "decisional") != nil && !jv_bool(p, "decisional", decisional)) {
      return fail(RpcError::InvalidParam, "INVALID_PARAM: shoot.cull 'decisional' must be a boolean");
    }
    bool fast = false;
    if (jv(p, "fast") != nil && !jv_bool(p, "fast", fast)) {
      return fail(RpcError::InvalidParam, "INVALID_PARAM: shoot.cull 'fast' must be a boolean");
    }
    bt::CullPolicyOptions policy_opts;
    if (jv(p, "strictness") != nil) {
      std::string sname;
      if (!jv_str(p, "strictness", sname) ||
          !bt::parse_cull_strictness(sname, policy_opts.strictness)) {
        return fail(RpcError::InvalidParam,
                    "INVALID_PARAM: shoot.cull 'strictness' accepts only lenient|moderate|strict|extreme");
      }
    }
    if (jv(p, "cull_to_target") != nil) {
      double tp = 0.0;
      if (!jv_num(p, "cull_to_target", tp) || tp != std::floor(tp) || tp < 10.0 || tp > 60.0) {
        return fail(RpcError::InvalidParam,
                    "INVALID_PARAM: shoot.cull 'cull_to_target' must be an integer in [10, 60]");
      }
      policy_opts.cull_to_target_pct = int(tp);
    }
    std::string payload;
    double cull_ms = 0.0;
    if (!decisional) {
      const auto results = bt::cull_images(targets, cull_ms);
      /// format_cull_json is the human-facing pretty printer used by
      /// blazingtable cull; the RPC reply must stay on one line.
      payload = compact_json_ws(bt::format_cull_json(results, cull_ms));
    } else {
      bt::DecisionalEngine& engine = bt::DecisionalEngine::shared();
      bt::CullPipelineStats pipeline;
      pipeline.mode = "serial";
      const double t_work0 = now_ms();
      double model_start_ms = 0.0;
      if (!(engine.running() && engine.resident())) {
        if (engine.running()) engine.stop();
        const double t_start = now_ms();
        std::string serr;
        if (!engine.start(bt::DecisionalEngine::config_from_env(), serr)) {
          return fail(RpcError::ModelNotInstalled, not_installed_message(serr),
                      {"install the hs-decide-1-flash bundle with: blazingtable models install --model hs-decide-1-flash"});
        }
        model_start_ms = now_ms() - t_start;
      }
      pipeline.model_start_ms = model_start_ms;
      const uint32_t long_side = fast ? uint32_t(bt::DecisionalEngine::kFastLongSide)
                                      : uint32_t(bt::DecisionalEngine::kDefaultLongSide);
      std::map<std::string, std::pair<std::string, uint32_t>> thumbs;
      std::mutex thumb_mu;
      bt::CullStreamOptions copts;
      copts.thumb_long_side = long_side;
      copts.on_ready = [&](size_t, const bt::CullResult& rr, std::string b64, uint32_t edge) {
        if (!rr.ok || b64.empty()) return;
        std::lock_guard<std::mutex> tlk(thumb_mu);
        thumbs[rr.path] = std::make_pair(std::move(b64), edge);
      };
      const std::vector<bt::CullResult> results = bt::cull_images_streaming(targets, copts, cull_ms);
      pipeline.telemetry_ms = cull_ms;
      std::map<std::string, bt::DecisionalCullScores> scores_by_path;
      std::vector<std::string> request_paths;
        std::vector<bt::DecisionRequest> requests;
        for (const auto& rr : results) {
        if (!rr.ok) continue;
        auto it = thumbs.find(rr.path);
        if (it == thumbs.end() || it->second.first.empty()) continue;
        bt::DecisionRequest dreq;
          std::string berr;
        if (!decisional_request_for(rr, it->second.first, it->second.second, fast, dreq, berr)) {
            return fail(RpcError::Internal, "DECISION_FAILED: " + berr);
        }
        request_paths.push_back(rr.path);
        requests.push_back(std::move(dreq));
        }
        std::vector<bt::DecisionOutcome> outcomes;
        const double t_infer = now_ms();
        (void)engine.batch_infer(requests, outcomes);
        pipeline.infer_total_ms += now_ms() - t_infer;
        for (size_t i = 0; i < request_paths.size(); ++i) {
          const bt::DecisionOutcome& outcome = outcomes[i];
          if (!outcome.ok) {
          if (outcome.code == "MODEL_NOT_INSTALLED") {
              return fail(RpcError::ModelNotInstalled, not_installed_message(outcome.err));
            }
            const std::string code = outcome.code.empty() ? std::string("DECISION_FAILED") : outcome.code;
            if (code == "DECISION_PAUSED") {
              return fail(RpcError::RenderFailed, "DECISION_PAUSED: " + outcome.err,
                          {"finish interactive scrubbing, then retry; inference resumes when scrub ends"});
            }
            const std::string msg =
              outcome.err.find("[" + code + "]") != std::string::npos
                  ? outcome.err
                  : "[" + code + "] " + outcome.err;
          return fail(RpcError::RenderFailed, msg);
        }
        scores_by_path[request_paths[i]] = decisional_scores_from_log(outcome.log);
      }
      std::vector<bt::DecisionalCullScores> scores(results.size());
      for (size_t i = 0; i < results.size(); ++i) {
        auto it = scores_by_path.find(results[i].path);
        if (it != scores_by_path.end()) scores[i] = it->second;
      }
      std::vector<bt::CullTelemetryInput> frames;
      frames.reserve(results.size());
      for (const auto& rr : results) frames.push_back(decisional_telemetry_input_from(rr));
      const std::vector<bt::CullDecisionOutput> decisions =
          bt::evaluate_cull_policy(frames, scores, policy_opts);
      std::map<std::string, bt::CullFrameExtras> extras;
      for (size_t i = 0; i < results.size(); ++i) {
        const bt::DecisionalCullScores& dd = scores[i];
        if (!dd.present) continue;
        bt::CullFrameExtras ex;
        ex.has_decisional = dd.present;
        ex.keeper_score_1_10 = dd.keeper_score_1_10;
        ex.blur_noul = dd.blur_noul;
        ex.under_noul = dd.under_noul;
        ex.hiclip_noul = dd.hiclip_noul;
        ex.denoise_noul = dd.denoise_noul;
        extras.emplace(results[i].path, std::move(ex));
      }
      pipeline.wall_ms = now_ms() - t_work0;
      payload = compact_json_ws(
          bt::format_cull_report_json(results, cull_ms, decisions, policy_opts, extras, &pipeline));
    }
    /// Read-only by construction: culling never writes a sidecar, a rating or a
    /// pixel file next to the source, and the reply says so explicitly.
    while (!payload.empty() && (payload.back() == '\n' || payload.back() == ' ' || payload.back() == '\t')) {
      payload.pop_back();
    }
    if (!payload.empty() && payload.back() == '}') {
      payload.pop_back();
      payload += ",\"read_only\":true}";
    }
    return std::string("{\"jsonrpc\":\"2.0\",\"id\":") + reply_id + ",\"result\":" + payload + "}";
  }

  /// ---- dust.detect (P18 Track A — read-only cross-photo sensor dust radar) --
  if (canon == "dust.detect") {
    NSArray* paths_arr = jv_array(p, "paths");
    std::string single;
    jv_str(p, "path", single);
    std::vector<std::string> targets;
    if (paths_arr) {
      for (NSObject* e in paths_arr) {
        if (![e isKindOfClass:[NSString class]]) {
          return fail(RpcError::InvalidParam, "INVALID_PARAM: dust.detect 'paths' must be an array of strings");
        }
        targets.emplace_back([(NSString*)e UTF8String]);
      }
    } else if (!single.empty()) {
      std::error_code ec;
      if (!fs::exists(single, ec)) {
        return fail(RpcError::InvalidParam, "INVALID_PARAM: no such path: " + single);
      }
      std::vector<std::string> found = collect_target_images(single);
      targets.insert(targets.end(), found.begin(), found.end());
    }
    if (targets.empty()) {
      return fail(RpcError::InvalidParam, "INVALID_PARAM: dust.detect needs 'paths' or 'path'",
                  {"pass a shoot directory or a list of RAW/RGB frames (>= min_frames compatible frames)"});
    }
    bt::DustDetectOptions dopts;
    double sens = dopts.sensitivity, minf = double(dopts.min_frames);
    jv_num(p, "sensitivity", sens);
    jv_num(p, "min_frames", minf);
    if (!(sens >= 0.0 && sens <= 1.0)) {
      return fail(RpcError::InvalidParam, "INVALID_PARAM: dust.detect 'sensitivity' must be in [0, 1]");
    }
    if (minf < 1.0) {
      return fail(RpcError::InvalidParam, "INVALID_PARAM: dust.detect 'min_frames' must be >= 1");
    }
    dopts.sensitivity = sens;
    dopts.min_frames = int32_t(std::lround(minf));
    const bt::DustDetectResult dres = bt::detect_sensor_dust(targets, dopts);
    if (!dres.ok) {
      return fail(RpcError::RenderFailed, "DUST_DETECT_FAILED: " + dres.error,
                  {"frames must decode and share one sensor geometry (>= min_frames)"});
    }
    return ok_json(compact_json_ws(bt::format_dust_detect_json(dres)));
  }

  if (canon == "grade.solve_match") {
    bt::InverseGradeOptions opts;
    if (!jv_str(p, "source", opts.source_path) || opts.source_path.empty()) {
      return fail(RpcError::InvalidParam, "INVALID_PARAM: grade.solve_match needs 'source'",
                  {"pass a read-only source RAW/RGB path and 'reference' (or 'anchor')"});
    }
    std::string ref_single;
    if (jv_str(p, "reference", ref_single) && !ref_single.empty()) {
      opts.reference_paths.push_back(ref_single);
    }
    std::string anchor_single;
    if (jv_str(p, "anchor", anchor_single) && !anchor_single.empty()) {
      opts.reference_paths.push_back(anchor_single);
    }
    NSArray* refs_arr = jv_array(p, "references");
    if (refs_arr) {
      for (NSObject* e in refs_arr) {
        if (![e isKindOfClass:[NSString class]]) {
          return fail(RpcError::InvalidParam,
                      "INVALID_PARAM: grade.solve_match 'references' must be an array of strings");
        }
        std::string rp = [(NSString*)e UTF8String];
        if (!rp.empty()) opts.reference_paths.push_back(rp);
      }
    }
    if (opts.reference_paths.empty()) {
      return fail(RpcError::InvalidParam,
                  "INVALID_PARAM: grade.solve_match needs 'reference', 'anchor', or 'references'");
    }
    double skin_w = opts.skin_weight, max_dim = double(opts.analysis_long_edge), iters = double(opts.max_iters);
    for (const auto& arg : {std::make_pair("skin_weight", &skin_w), std::make_pair("max_dim", &max_dim),
                            std::make_pair("iters", &iters)}) {
      const JvNum r = jv_num_strict(p, arg.first, *arg.second);
      if (r == JvNum::Invalid) {
        return fail(RpcError::InvalidParam,
                    std::string("INVALID_PARAM: grade.solve_match '") + arg.first +
                        "' must be a finite JSON number");
      }
    }
    if (!(skin_w >= 0.0 && skin_w <= 1.0)) {
      return fail(RpcError::InvalidParam, "INVALID_PARAM: grade.solve_match 'skin_weight' must be in [0, 1]");
    }
    if (!(max_dim >= 128.0 && max_dim <= 512.0)) {
      return fail(RpcError::InvalidParam, "INVALID_PARAM: grade.solve_match 'max_dim' must be in [128, 512]");
    }
    if (!(iters >= 1.0 && iters <= 128.0)) {
      return fail(RpcError::InvalidParam, "INVALID_PARAM: grade.solve_match 'iters' must be in [1, 128]");
    }
    opts.skin_weight = float(skin_w);
    opts.analysis_long_edge = uint32_t(std::lround(max_dim));
    opts.max_iters = int32_t(std::lround(iters));
    jv_bool(p, "solve_temperature", opts.solve_temperature);
    jv_bool(p, "solve_curves", opts.solve_curves);
    jv_bool(p, "solve_colorslice", opts.solve_colorslice);
    jv_bool(p, "solve_skinuniformity", opts.solve_skinuniformity);
    bt::InverseGradeResult res;
    std::string gerr;
    if (!bt::solve_inverse_grade(opts, res, gerr)) {
      return fail(RpcError::RenderFailed, "INVERSE_GRADE_FAILED: " + gerr);
    }
    // SAFETY: the solver wraps its ops as {"ops":[...]}. A missing or malformed
    /// wrapper is a typed INTERNAL error, never an empty op list that would tell
    /// an agent "the solve produced no grade" when it actually produced garbage.
    const std::string& ops_wrapped = res.ops_json;
    const bool wrapper_ok = ops_wrapped.size() >= 10 && ops_wrapped.rfind("{\"ops\":[", 0) == 0 &&
                            ops_wrapped.back() == '}' && ops_wrapped[ops_wrapped.size() - 2] == ']';
    if (!wrapper_ok) {
      return fail(RpcError::Internal,
                  "INTERNAL: inverse grade produced a malformed ops wrapper (expected {\"ops\":[...]})");
    }
    const std::string ops_array = ops_wrapped.substr(7, ops_wrapped.size() - 8);
    /// Strict parse: the payload must be exactly one JSON array. Trailing garbage
    /// or a non-array payload is rejected instead of being echoed verbatim.
    id parsed_ops = nil;
    if (!json_parse_exact(ops_array, [NSArray class], &parsed_ops)) {
      return fail(RpcError::Internal,
                  "INTERNAL: inverse grade ops payload is not a single valid JSON array");
    }
    const float before = std::isfinite(res.before_de00) ? res.before_de00 : 0.0f;
    const float after = std::isfinite(res.after_de00) ? res.after_de00 : 0.0f;
    const float reduction = (before > 1e-4f) ? (before - after) / before * 100.0f : 0.0f;
    std::ostringstream os;
    os << "{\"ok\":true"
       << ",\"analysis\":{\"width\":" << res.analysis_w << ",\"height\":" << res.analysis_h << "}"
       << ",\"ops\":" << ops_array
       << ",\"before_de00\":" << before
       << ",\"after_de00\":" << after
       << ",\"before_skin_de00\":" << (std::isfinite(res.before_skin_de00) ? res.before_skin_de00 : 0.0f)
       << ",\"skin_de00\":" << (std::isfinite(res.skin_de00) ? res.skin_de00 : 0.0f)
       << ",\"skin_pixels\":" << res.skin_pixels
       << ",\"de00_reduction_pct\":" << reduction
       << ",\"solve_ms\":" << (std::isfinite(res.solve_ms) ? res.solve_ms : 0.0)
       << ",\"iters\":" << res.iters
       << ",\"temperature_solved\":" << (res.temperature_solved ? "true" : "false");
    if (!res.note.empty()) os << ",\"note\":" << q(res.note);
    os << "}";
    return ok_json(os.str());
  }

  /// ---- batch.apply (one ops list over many sources) -----------------------
  if (canon == "batch.apply") {
    std::string out_dir, path;
    NSArray* ops = jv_array(p, "ops");
    NSArray* paths = jv_array(p, "paths");
    jv_str(p, "path", path);
    jv_str(p, "out_dir", out_dir);
    if (!ops) {
      return fail(RpcError::InvalidParam, "INVALID_PARAM: batch.apply needs 'ops'",
                  {"pass the declarative op array accepted by grade.apply / --edit-json"});
    }
    /// Collect the targets: explicit 'paths', or a single 'path' directory.
    std::vector<std::string> targets;
    if (paths) {
      for (NSObject* e in paths) {
        if ([e isKindOfClass:[NSString class]]) targets.push_back(jstr((NSString*)e));
      }
    } else if (!path.empty()) {
      std::error_code ec;
      if (!fs::exists(path, ec)) {
        return fail(RpcError::InvalidParam, "INVALID_PARAM: no such path: " + path);
      }
      targets = collect_target_images(path);
    }
    if (targets.empty()) {
      return fail(RpcError::InvalidParam, "INVALID_PARAM: batch.apply found no supported images");
    }

    /// The op list is lowered ONCE and replayed into every target, so a 100-image
    /// batch pays one catalog validation pass, not one hundred.
    GradeGraph styled;
    {
      std::string gerr;
      if (!graph_from_ops(ops, GradeGraph(), styled, gerr)) {
        return fail(rpc_error_from_prefix(gerr), gerr);
      }
    }
    std::vector<BoundaryWarning> warnings;

    ActorInfo actor_defaults;
    actor_defaults.kind = "system";
    actor_defaults.id = "batch.apply";
    ActorInfo merged_actor;
    {
      std::string aerr;
      if (!parse_actor_info(p, actor_defaults, merged_actor, aerr)) {
        return fail(RpcError::InvalidParam, aerr);
      }
    }

    OutputSpec spec;
    std::string spec_err;
    NSDictionary* oj = jv_dict(p, "output");
    if (oj && !parse_output_spec(oj, spec, spec_err)) return fail(RpcError::InvalidParam, spec_err);
    if (spec.format == OutputFormat::None) spec.format = OutputFormat::Png;

    /// Destination guard: a batch may NEVER write into the directory that holds
    /// its own source RAWs (that is the photographer's originals directory).
    std::vector<std::string> items;
    size_t ok_count = 0, fail_count = 0;
    for (size_t i = 0; i < targets.size(); ++i) {
      const std::string& target = targets[i];
      std::ostringstream item;
      item << "{\"path\":" << q(target);
      auto emit_fail = [&](const std::string& msg) {
        ++fail_count;
        item << ",\"ok\":false,\"error\":" << q(msg) << "}";
        items.push_back(item.str());
      };

      std::string out_path;
      if (!out_dir.empty()) {
        std::error_code cec;
        fs::create_directories(out_dir, cec);
        const fs::path dst_dir(out_dir);
        const fs::path src_dir = fs::path(target).parent_path();
        std::error_code cec2;
        const bool same_dir = fs::weakly_canonical(fs::absolute(dst_dir, cec2), cec2) ==
                              fs::weakly_canonical(fs::absolute(src_dir, cec2), cec2);
        /// Never write next to (or above) the photographer's originals: an
        /// agent batch must not pollute a source RAW directory.
        if (!cec2 && same_dir) {
          emit_fail("INVALID_PARAM: out_dir must not be the directory holding the source RAW(s)");
          continue;
        }
        if (!cec2 && path_within(src_dir, dst_dir)) {
          emit_fail("INVALID_PARAM: out_dir must not contain the source RAW directory");
          continue;
        }
        std::string base = fs::path(target).stem().string();
        out_path = (dst_dir / (base + "." + default_ext(spec.format))).string();
      }

      /// Transient document id per target: store-relative, unique, and closed at
      /// the end of the iteration so the LRU can evict its decoded source unless
      /// another (real) document still references it.
      std::string safe;
      for (char c : fs::path(target).stem().string()) {
        safe += (std::isalnum(static_cast<unsigned char>(c)) || c == '-' || c == '_') ? c : '_';
      }
      const std::string transient = "batch-" + std::to_string(i) + "-" + safe;
      RpcError code = RpcError::Ok;
      std::string err;
      auto td = open_doc(transient, target, code, err);
      if (!td) {
        emit_fail(err);
        continue;
      }

      GradeGraph next = styled;
      Impl::CommitOutcome co;
      if (!commit_graph(*td, "main", "*", GradeGraph(), std::move(next), p, merged_actor,
                        "batch.apply", co, code, err)) {
        close_doc(transient);
        emit_fail(err);
        continue;
      }
      GradeGraph committed_graph;
      std::string cgh, cerr2;
      if (!td->store->graph_of_commit(co.commit, committed_graph, cgh, cerr2)) {
        close_doc(transient);
        emit_fail(cerr2);
        continue;
      }
      RenderResult rr;
      RpcError rcode = RpcError::Ok;
      std::string rerr;
      if (!render_commit(*td, co.commit, committed_graph, spec, out_path, nullptr, rr, rcode, rerr)) {
        close_doc(transient);
        emit_fail(rerr);
        continue;
      }
      ++ok_count;
      item << ",\"ok\":true,\"commit\":" << q(co.commit)
           << ",\"graph_hash\":" << q(co.graph_hash)
           << ",\"render_key\":" << q(rr.render_key)
           << ",\"pixels_sha256\":" << q(rr.pixels_sha256)
           << ",\"file_sha256\":" << q(rr.file_sha256)
           << ",\"output_path\":" << q(rr.output_path) << "}";
      items.push_back(item.str());
      close_doc(transient);
    }

    std::ostringstream os;
    os << "{\"count\":" << targets.size()
       << ",\"read_only_sources\":true"
       << ",\"ok_count\":" << ok_count << ",\"fail_count\":" << fail_count
       << ",\"decode_count\":" << decode_count
       << ",\"cache_evictions\":" << evictions
       << ",\"results\":[";
    for (size_t i = 0; i < items.size(); ++i) {
      if (i) os << ",";
      os << items[i];
    }
    os << "],\"warnings\":" << warnings_json(warnings) << "}";
    return ok_json(os.str());
  }

  /// ---- grade.validate ----------------------------------------------------
  if (canon == "grade.validate") {
    GradeGraph g;
    std::string commit, ghash;
    if (!load_ref_graph(*d, ref_param(), commit, ghash, g, code, err)) return fail(code, err);
    if (NSArray* ops = jv_array(p, "ops")) {
      GradeGraph next;
      if (!graph_from_ops(ops, g, next, err)) {
        return fail(rpc_error_from_prefix(err), err);
      }
      g = next;
    }

    /// `valid` means the graph is a well-formed grade with zero validation
    /// errors (validate_graph() passes, every hash is computable, no non-finite
    /// parameter). Two independent axes stay separate:
    ///   * lowers_to_pipeline — has a native Metal pipe equivalent (a Studio-only
    ///     op like studio_note is valid but not operable);
    ///   * grade_lossless — every construct round-trips through .btgrade.
    bt::PipeState ps;
    std::string lower_err;
    const bool lowers = lower_graph_to_pipestate(
        g, fs::path(d->raw_path).parent_path().string(), d->info, ps, lower_err);
    std::string verr;
    const bool graph_ok = validate_graph(g, verr);
    std::vector<std::string> errors;
    if (!graph_ok) errors.push_back(verr);
    std::string hash_err;
    std::string checked_hash;
    if (!graph_hash(g, checked_hash, hash_err)) errors.push_back(hash_err);
    /// Report the hash of the graph that was actually validated (base graph +
    /// `ops`), never the base commit's hash: an agent feeds this value back as
    /// expect_head, so it has to name the result, not the starting point.
    else ghash = checked_hash;
    const bool valid = errors.empty();
    const auto lossy = unrepresentable_constructs(g);
    /// A graph that cannot be lowered cannot be exported either, so
    /// `grade_lossless` must never be true for it: report the compile failure as
    /// the unrepresentable construct instead of claiming a lossless round-trip.
    std::vector<std::string> constructs = lossy;
    if (!lowers && constructs.empty()) constructs.push_back(lower_err);
    std::ostringstream os;
    os << "{\"valid\":" << (valid ? "true" : "false")
       << ",\"operable\":" << (lowers ? "true" : "false")
       << ",\"lowers_to_pipeline\":" << (lowers ? "true" : "false")
       << ",\"lowering_error\":" << q(lowers ? std::string() : lower_err)
       << ",\"errors\":[" << join_q(errors)
       << "],\"grade_lossless\":" << (constructs.empty() ? "true" : "false")
       << ",\"unrepresentable_constructs\":[" << join_q(constructs)
       << "],\"op_count\":" << g.nodes.size()
       << ",\"graph_hash\":" << q(ghash) << "}";
    return ok_json(os.str());
  }

  /// ---- grade.undo / grade.redo ------------------------------------------
  if (canon == "grade.undo" || canon == "grade.redo") {
    std::string branch;
    if (!need_branch_arg(*d, branch, err)) return fail(RpcError::StoreFailure, err);
    std::string out_commit;
    const bool undo = (canon == "grade.undo");
    if (!(undo ? d->store->undo(branch, out_commit, err) : d->store->redo(branch, out_commit, err))) {
      return fail(RpcError::InvalidParam, err,
                  {undo ? "nothing to undo on this branch" : "nothing to redo on this branch"});
    }
    std::ostringstream os;
    os << "{\"doc\":" << q(d->doc_id) << ",\"branch\":" << q(branch)
       << ",\"commit\":" << q(out_commit) << ",\"action\":" << q(undo ? "undo" : "redo") << "}";
    return ok_json(os.str());
  }

  /// ---- ledger.list / ledger.verify ---------------------------------------
  if (canon == "ledger.list") {
    double limit = 200;
    jv_num(p, "limit", limit);
    std::vector<LedgerEntry> entries;
    if (!d->ledger->load_all(entries, err)) return fail(RpcError::StoreFailure, err);
    const size_t cap = size_t(std::max(0.0, limit));
    std::ostringstream os;
    os << "{\"doc\":" << q(d->doc_id) << ",\"count\":" << entries.size() << ",\"entries\":[";
    size_t emitted = 0;
    for (auto it = entries.rbegin(); it != entries.rend() && emitted < cap; ++it, ++emitted) {
      if (emitted) os << ",";
      os << "{\"seq\":" << it->seq << ",\"entry_hash\":" << q(it->entry_hash)
         << ",\"prev_entry_hash\":" << q(it->prev_entry_hash)
         << ",\"commit\":" << q(it->commit_hash)
         << ",\"parent_commit\":" << q(it->parent_commit_hash)
         << ",\"branch\":" << q(it->branch)
         << ",\"actor\":{\"kind\":" << q(it->actor_kind) << ",\"id\":" << q(it->actor_id)
         << ",\"model\":" << q(it->actor_model) << "}"
         << ",\"message\":" << q(it->message)
         << ",\"changed_ops\":[" << join_q(it->changed_ops)
         << "],\"render_key\":" << q(it->render_key)
         << ",\"timestamp\":" << q(it->timestamp_utc)
         << ",\"prompt\":" << (it->has_prompt ? q(it->prompt) : std::string("null")) << "}";
    }
    os << "]}";
    return ok_json(os.str());
  }

  if (canon == "ledger.verify") {
    std::vector<LedgerEntry> entries;
    size_t bad_seq = 0;
    const bool verified = d->ledger->verify_chain(entries, bad_seq, err);
    /// F3: the verdict is published BOTH as the JSON-RPC envelope (no top-level
    /// "error" member: a tampered ledger is a successful call reporting bad
    /// news) AND as an explicit `ok` field inside the result, so agent clients
    /// that unwrap `result` can tell tampering from a transport failure without
    /// re-inspecting the envelope. `error` stays a result field (the forensic
    /// reason), never a JSON-RPC error object.
    std::ostringstream os;
    os << "{\"doc\":" << q(d->doc_id)
       << ",\"ok\":" << (verified ? "true" : "false")
       << ",\"verified\":" << (verified ? "true" : "false")
       << ",\"entries\":" << entries.size()
       << ",\"tampered\":" << (verified ? "false" : "true")
       << ",\"first_bad_seq\":" << (verified ? -1 : (long long)bad_seq)
       << ",\"error\":" << q(verified ? std::string() : err) << "}";
    return ok_json(os.str());
  }

  /// ---- grade.import (.btgrade or declarative JSON -> one CAS commit) ------
  if (canon == "grade.import") {
    std::string path;
    if (!jv_str(p, "path", path) || path.empty()) {
      return fail(RpcError::InvalidParam, "INVALID_PARAM: grade.import needs a 'path'",
                  {"pass a .btgrade sidecar or a declarative JSON edit spec"});
    }
    std::error_code ec;
    if (!fs::exists(path, ec)) {
      return fail(RpcError::InvalidParam, "INVALID_PARAM: no such grade file: " + path);
    }
    GradeGraph imported;
    std::vector<BoundaryWarning> warnings;
    std::string ierr;
    if (!import_btgrade_to_graph(path, imported, warnings, ierr)) {
      return fail(RpcError::InvalidParam, "INVALID_PARAM: grade import failed: " + ierr);
    }
    std::string branch;
    if (!need_branch_arg(*d, branch, err)) return fail(RpcError::StoreFailure, err);
    /// Importing onto a new branch name creates it from the current HEAD, so an
    /// agent can land an external grade beside the existing one.
    const bool exists = has_branch(*d, branch, code, err);
    if (code != RpcError::Ok) return fail(code, err);
    if (!exists) {
      std::string head_commit, herr0;
      d->store->head_commit(head_commit, herr0);
      if (!head_commit.empty() && !d->store->create_branch(branch, head_commit, herr0)) {
        return fail(RpcError::StoreFailure, herr0);
      }
    }
    ActorInfo default_actor;
    default_actor.kind = "system";
    default_actor.id = "grade.import";
    Impl::CommitOutcome co;
    if (!commit_graph(*d, branch, std::string(), GradeGraph(), std::move(imported), p, default_actor,
                      "grade.import", co, code, err)) {
      return fail(code, err,
                  err.find("ledger append failed") != std::string::npos
                      ? std::vector<std::string>{"the commit is present in the store; re-run ledger.verify and re-append the audit entry"}
                      : std::vector<std::string>{});
    }
    std::ostringstream os;
    os << "{\"doc\":" << q(d->doc_id) << ",\"branch\":" << q(branch)
       << ",\"commit\":" << q(co.commit) << ",\"graph_hash\":" << q(co.graph_hash)
       << ",\"op_count\":" << co.op_count << ",\"warnings\":" << warnings_json(warnings) << "}";
    return ok_json(os.str());
  }

  /// ---- grade.export (commit -> native .btgrade document) -----------------
  if (canon == "grade.export") {
    std::string commit, ghash;
    GradeGraph g;
    if (!load_ref_graph(*d, ref_param(), commit, ghash, g, code, err)) return fail(code, err);

    bool allow_lossy = false;
    jv_bool(p, "allow_lossy", allow_lossy);
    bt::BtGradeMeta meta = bt::make_btgrade_meta(d->info, std::string(), 95, 16);
    std::string doc_text;
    std::vector<BoundaryWarning> warnings;
    BoundaryError bcode = BoundaryError::Ok;
    std::string xerr;
    if (!export_graph_to_btgrade_code(g, meta, allow_lossy, doc_text, warnings, bcode, xerr)) {
      if (bcode == BoundaryError::UnsupportedConstruct) {
        /// Refuse instead of silently dropping constructs `.btgrade` cannot
        /// express; the caller either narrows the grade or opts into allow_lossy.
        std::vector<std::string> ops;
        ops.reserve(warnings.size());
        for (const auto& w : warnings) ops.push_back(w.operation);
        std::ostringstream os;
        os << "{\"jsonrpc\":\"2.0\",\"id\":" << reply_id
           << ",\"error\":{\"code\":" << rpc_error_json_code(RpcError::GradeUnsupportedConstruct)
           << ",\"message\":" << q(xerr)
           << ",\"data\":{\"type\":" << q(rpc_error_name(RpcError::GradeUnsupportedConstruct))
           << ",\"lossy_constructs\":[" << join_q(ops)
           << "],\"hints\":[" << q(rpc_error_hint(RpcError::GradeUnsupportedConstruct)
                                   + std::string(" or pass allow_lossy:true to drop them"))
           << "]}}}";
        return os.str();
      }
      return fail(RpcError::InvalidParam, xerr);
    }

    std::string out_path;
    if (jv_str(p, "path", out_path) && !out_path.empty()) {
      std::ofstream ofs(out_path);
      if (!ofs) return fail(RpcError::ExportFailed, "EXPORT_FAILED: cannot write " + out_path);
      ofs << doc_text;
      if (!ofs.good()) return fail(RpcError::ExportFailed, "EXPORT_FAILED: write failed " + out_path);
    }
    std::ostringstream os;
    os << "{\"doc\":" << q(d->doc_id) << ",\"commit\":" << q(commit)
       << ",\"graph_hash\":" << q(ghash)
       << ",\"path\":" << q(out_path)
       << ",\"grade_sha256\":" << q(sha256_hex(doc_text))
       << ",\"lossless\":" << (warnings.empty() ? "true" : "false")
       << ",\"document\":" << q(doc_text)
       << ",\"warnings\":" << warnings_json(warnings) << "}";
    return ok_json(os.str());
  }

  return std::string();
}

}  // namespace studio
}  // namespace bt
