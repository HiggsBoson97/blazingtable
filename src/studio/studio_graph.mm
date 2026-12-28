/// Studio Kernel split — grade-graph parsing, the single commit author, output
/// validation and document serialization.

#include "studio/studio_kernel_internal.h"

#include <algorithm>
#include <cmath>
#include <sstream>
#include <string>
#include <vector>

namespace bt {
namespace studio {

namespace detail {

std::string catalog_op_list() {
  std::string list;
  for (const auto& m : engine_op_catalog()) {
    list += (list.empty() ? "" : ", ");
    list += m.op;
  }
  list += ", ";
  list += kStudioNoteOp;
  return list;
}

bool parse_actor_info(NSDictionary* p, const ActorInfo& defaults, ActorInfo& out, std::string& err) {
  out = defaults;
  id raw_actor = jv(p, "actor");
  if (!raw_actor) return true;
  if (![raw_actor isKindOfClass:[NSDictionary class]]) {
    err = "INVALID_PARAM: actor must be an object {kind,id,model}";
    return false;
  }
  NSDictionary* aj = (NSDictionary*)raw_actor;
  std::string s;
  if (jv_str(aj, "kind", s)) out.kind = s;
  if (jv_str(aj, "id", s)) out.id = s;
  if (jv_str(aj, "model", s)) out.model = s;
  if (out.kind != "human" && out.kind != "agent" && out.kind != "system") {
    err = "INVALID_PARAM: actor.kind must be human|agent|system";
    return false;
  }
  if (out.kind == "agent" && out.model.empty()) {
    err = "INVALID_PARAM: actor.model is required when actor.kind is 'agent'";
    return false;
  }
  return true;
}

std::string warnings_json(const std::vector<BoundaryWarning>& warnings) {
  std::ostringstream os;
  os << "[";
  for (size_t i = 0; i < warnings.size(); ++i) {
    if (i) os << ",";
    os << "{\"code\":" << q(warnings[i].code) << ",\"operation\":" << q(warnings[i].operation)
       << ",\"message\":" << q(warnings[i].message) << "}";
  }
  os << "]";
  return os.str();
}

}  // namespace detail

bool StudioKernel::Impl::resolve_ref(DocState& d, const std::string& ref_in, const std::string& branch_fallback,
                                     std::string& out_commit, std::string& out_graph_hash,
                                     RpcError& code, std::string& err) {
  code = RpcError::Ok;
  std::string ref = ref_in;
  if (ref.empty()) ref = branch_fallback;
  if (ref.empty()) {
    std::string head;
    if (!d.store->head_branch(head, err)) { code = RpcError::StoreFailure; return false; }
    ref = head;
  }
  std::string commit;
  const bool is_hex = ref.size() == 64 && ref.find_first_not_of("0123456789abcdef") == std::string::npos;
  if (ref == "HEAD" || ref == "@") {
    if (!d.store->head_commit(commit, err)) { code = RpcError::StoreFailure; return false; }
  } else if (is_hex) {
    commit = ref;
  } else {
    std::string cerr;
    if (!d.store->branch_head(ref, commit, cerr)) {
      code = RpcError::BranchNotFound;
      err = "no branch '" + ref + "'";
      return false;
    }
  }
  if (commit.empty()) {
    code = RpcError::CommitNotFound;
    err = "ref '" + ref + "' has no commit yet (unborn branch)";
    return false;
  }
  if (!d.store->has_object(commit)) {
    code = RpcError::CommitNotFound;
    err = "commit '" + commit + "' not in store";
    return false;
  }
  GradeGraph g;
  std::string gh, gerr;
  if (!d.store->graph_of_commit(commit, g, gh, gerr)) {
    code = RpcError::CommitNotFound;
    err = gerr;
    return false;
  }
  out_commit = commit;
  out_graph_hash = gh;
  return true;
}

/// Grade ops JSON -> GradeGraph.
//
/// The accepted op/param surface is NOT hardcoded here: it is the engine catalog
/// from core/module_catalog.h (`engine_op_catalog()` / `find_engine_op()`), i.e. the
/// exact same table that powers `blazingtable schema ops`, lower_edit_spec() and
/// the .btgrade boundary. Adding a new IOP to the engine makes it immediately
/// usable from the agent surface — there is nothing to keep in sync by hand.

int StudioKernel::Impl::lower_op(NSString* op_name, NSDictionary* spec, int32_t exif_orientation,
                                 GradeNode& out, std::string& err) {
  const std::string op = jstr(op_name);
  out = GradeNode();
  out.op = op;
  if (!jv_bool(spec, "enabled", out.enabled)) out.enabled = true;
  double inst = 0;
  if (jv_num(spec, "instance", inst)) out.instance = static_cast<int32_t>(inst);
  jv_str(spec, "multi_name", out.multi_name);

  if (op == kStudioNoteOp) {
    GradeNode n;
    n.op = kStudioNoteOp;
    jv_str(spec, "text", n.multi_name);
    double ts = 0;
    if (jv_num(spec, "timestamp", ts)) n.instance = 0;  // notes never carry instances
    out = std::move(n);
    return 0;
  }

  const EngineOpMeta* meta = find_engine_op(op);
  if (meta == nullptr) {
    err = "UNKNOWN_METHOD: unknown operation '" + op + "' (accepted: " + catalog_op_list() + ")";
    return static_cast<int>(RpcError::UnknownMethod);
  }

  NSDictionary* params = jv_dict(spec, "params");
  if (!params) params = spec;  // top-level parameters stay accepted for compatibility

  /// Reject unknown parameters before touching the graph. Every accepted key
  /// comes from the engine catalog (canonical keys plus their published aliases).
  {
    std::vector<const char*> allowed = {"op", "enabled", "instance", "multi_name", "params", "mask"};
    std::vector<std::string> alias_keys;
    for (const auto& pm : meta->params) {
      if (pm.alias_of.empty() || pm.alias_of.find('[') != std::string::npos) continue;
      for (const auto& other : meta->params) {
        if (other.key == pm.alias_of) alias_keys.push_back(pm.alias_of);
      }
    }
    for (const auto& pm : meta->params) allowed.push_back(pm.key.c_str());
    for (const auto& k : alias_keys) allowed.push_back(k.c_str());
    std::string bad;
    if (!reject_unknown(params, allowed, bad)) {
      err = "UNKNOWN_FIELD: " + op + " has no parameter '" + bad + "'";
      return static_cast<int>(RpcError::UnknownField);
    }
  }

  /// The catalog publishes every alias as its own entry (`ev`, alias_of
  /// "exposure"). Only the canonical entry may be stored: resolving the alias
  /// entry's fallback would write the same value twice (`exposure` AND `ev`),
  /// which breaks exact param equality and doubles the canonical wire bytes.
  std::vector<std::pair<std::string, std::string>> canonical_aliases;  // canonical -> alias
  for (const auto& pm : meta->params) {
    if (pm.alias_of.empty() || pm.alias_of.find('[') != std::string::npos) continue;
    const bool has_canonical =
        std::any_of(meta->params.begin(), meta->params.end(), [&](const EngineParamMeta& c) {
          return c.key == pm.alias_of && c.alias_of.empty();
        });
    /// A lone entry that merely declares alias_of is the only key for that value:
    /// keep it (the `sat_hue_red` -> `sat[0]` slot aliases are handled this way).
    if (!has_canonical) continue;
    canonical_aliases.emplace_back(pm.alias_of, pm.key);
  }
  auto is_alias_entry = [&](const std::string& key) {
    return std::any_of(canonical_aliases.begin(), canonical_aliases.end(),
                       [&](const std::pair<std::string, std::string>& ca) { return ca.second == key; });
  };

  /// Store parameters in catalog order, under their canonical key, so the graph
  /// (and therefore its content hash) is identical no matter which alias an
  /// agent used.
  for (const auto& pm : meta->params) {
    if (is_alias_entry(pm.key)) continue;
    id v = jv(params, pm.key.c_str());
    if (v == nil) {
      for (const auto& ca : canonical_aliases) {
        if (ca.first != pm.key) continue;
        v = jv(params, ca.second.c_str());
        if (v != nil) break;
      }
    }
    if (v == nil) continue;
    const std::string where = op + "." + pm.key;
    if (pm.type == "string") {
      if (![v isKindOfClass:[NSString class]]) {
        err = "INVALID_PARAM: " + where + " must be a string";
        return static_cast<int>(RpcError::InvalidParam);
      }
      out.params.push_back(GradeParamValue::string_of(pm.key, jstr((NSString*)v)));
      continue;
    }
    if (pm.type == "boolean") {
      // WHY: NSJSONSerialization yields NSNumber for both numbers and booleans, so the
      // WHY: class test alone would accept a JSON integer 0/1 as a boolean; the Core
      // WHY: Foundation type id is the only way to tell a real boolean from a number.
      if (![v isKindOfClass:[NSNumber class]] ||
          CFGetTypeID((__bridge CFTypeRef)v) != CFBooleanGetTypeID()) {
        err = "INVALID_PARAM: " + where + " must be a boolean";
        return static_cast<int>(RpcError::InvalidParam);
      }
      out.params.push_back(GradeParamValue::boolean_of(pm.key, [(NSNumber*)v boolValue]));
      continue;
    }
    if (pm.type == "points") {
      if (![v isKindOfClass:[NSArray class]]) {
        err = "INVALID_PARAM: " + where + " must be an array of {x, y, label} objects";
        return static_cast<int>(RpcError::InvalidParam);
      }
      std::vector<float> flat;  // flattened x, y, label triples
      for (id e in (NSArray*)v) {
        if ([e isKindOfClass:[NSDictionary class]]) {
          NSDictionary* d = (NSDictionary*)e;
          double x = 0.5, y = 0.5, label = 1;
          if (!jv_num(d, "x", x) || !jv_num(d, "y", y)) {
            err = "INVALID_PARAM: " + where + " entries need numeric x and y";
            return static_cast<int>(RpcError::InvalidParam);
          }
          jv_num(d, "label", label);
          flat.push_back((float)x);
          flat.push_back((float)y);
          flat.push_back((float)label);
          continue;
        }
        if ([e isKindOfClass:[NSArray class]] && [(NSArray*)e count] >= 2) {
          NSArray* a = (NSArray*)e;
          const size_t n = a.count >= 3 ? 3 : 2;
          for (size_t i = 0; i < n; ++i) {
            if (!jv_is_number(a[i])) {
              err = "INVALID_PARAM: " + where +
                    " array entries must contain only finite JSON numbers";
              return static_cast<int>(RpcError::InvalidParam);
            }
          }
          flat.push_back((float)[(NSNumber*)a[0] doubleValue]);
          flat.push_back((float)[(NSNumber*)a[1] doubleValue]);
          flat.push_back(n >= 3 ? (float)[(NSNumber*)a[2] doubleValue] : 1.0f);
          continue;
        }
        err = "INVALID_PARAM: " + where + " entries need numeric x and y";
        return static_cast<int>(RpcError::InvalidParam);
      }
      out.params.push_back(GradeParamValue::f32(pm.key, std::move(flat)));
      continue;
    }
    if (pm.type == "spots") {
      if (![v isKindOfClass:[NSArray class]]) {
        err = "INVALID_PARAM: " + where +
              " must be an array of {kind, x, y, src_x, src_y, radius, feather, opacity, space} objects";
        return static_cast<int>(RpcError::InvalidParam);
      }
      /// P18 Track A — the canonical graph stores each spot as the same 9-float
      /// record the catalog's flatten_retouch_spots() writes into a .btgrade, so a
      /// Studio commit and a CLI grade hash the spots identically.
      std::vector<float> flat;
      for (id e in (NSArray*)v) {
        if (![e isKindOfClass:[NSDictionary class]]) {
          err = "INVALID_PARAM: " + where + " entries must be spot objects";
          return static_cast<int>(RpcError::InvalidParam);
        }
        NSDictionary* d = (NSDictionary*)e;
        /// Strict schema: reject unknown keys and wrong-typed fields here instead of
        /// letting jv_str/jv_num silently coerce them to defaults and commit a
        /// malformed spot into the hash-chained ledger.
        for (id key in d) {
          const std::string k = jstr(key);
          if (k == "kind" || k == "space") {
            if (![jv(d, k.c_str()) isKindOfClass:[NSString class]]) {
              err = "INVALID_PARAM: " + where + "." + k + " must be a string";
              return static_cast<int>(RpcError::InvalidParam);
            }
            continue;
          }
          if (k == "x" || k == "y" || k == "src_x" || k == "src_y" ||
              k == "radius" || k == "feather" || k == "opacity") {
            if (!jv_is_number(jv(d, k.c_str()))) {
              err = "INVALID_PARAM: " + where + "." + k + " must be a finite JSON number";
              return static_cast<int>(RpcError::InvalidParam);
            }
            continue;
          }
          err = "INVALID_PARAM: " + where + " has unknown key '" + k +
                "' (allowed: kind, space, x, y, src_x, src_y, radius, feather, opacity)";
          return static_cast<int>(RpcError::InvalidParam);
        }
        std::string kind = "heal", space = "upright";
        jv_str(d, "kind", kind);
        jv_str(d, "space", space);
        double x = 0.5, y = 0.5, sx = 0.5, sy = 0.5;
        double radius = 0.015, feather = 0.35, opacity = 1.0;
        jv_num(d, "x", x);
        jv_num(d, "y", y);
        jv_num(d, "src_x", sx);
        jv_num(d, "src_y", sy);
        jv_num(d, "radius", radius);
        jv_num(d, "feather", feather);
        jv_num(d, "opacity", opacity);
        if (kind != "heal" && kind != "clone" && kind != "remove") {
          err = "INVALID_PARAM: " + where + ".kind must be 'heal', 'clone' or 'remove'";
          return static_cast<int>(RpcError::InvalidParam);
        }
        if (space != "upright" && space != "sensor") {
          err = "INVALID_PARAM: " + where + ".space must be 'upright' or 'sensor'";
          return static_cast<int>(RpcError::InvalidParam);
        }
        if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(sx) || !std::isfinite(sy) ||
            x < 0.0 || x > 1.0 || y < 0.0 || y > 1.0 || sx < 0.0 || sx > 1.0 || sy < 0.0 || sy > 1.0) {
          err = "INVALID_PARAM: " + where + ".x/y/src_x/src_y must be finite in [0, 1]";
          return static_cast<int>(RpcError::InvalidParam);
        }
        if (!std::isfinite(radius) || radius <= 0.0 || radius > 0.5) {
          err = "INVALID_PARAM: " + where + ".radius must be in (0, 0.5]";
          return static_cast<int>(RpcError::InvalidParam);
        }
        if (!std::isfinite(feather) || feather < 0.0 || feather > 1.0 ||
            !std::isfinite(opacity) || opacity < 0.0 || opacity > 1.0) {
          err = "INVALID_PARAM: " + where + ".feather and .opacity must be in [0, 1]";
          return static_cast<int>(RpcError::InvalidParam);
        }
        flat.push_back(kind == "clone" ? 1.0f : (kind == "remove" ? 2.0f : 0.0f));
        flat.push_back(space == "sensor" ? 1.0f : 0.0f);
        flat.push_back(static_cast<float>(x));
        flat.push_back(static_cast<float>(y));
        flat.push_back(static_cast<float>(sx));
        flat.push_back(static_cast<float>(sy));
        flat.push_back(static_cast<float>(radius));
        flat.push_back(static_cast<float>(feather));
        flat.push_back(static_cast<float>(opacity));
      }
      out.params.push_back(GradeParamValue::f32(pm.key, std::move(flat)));
      continue;
    }
    const bool wants_int = (pm.type == "integer");
    if (pm.count > 1) {
      if (![v isKindOfClass:[NSArray class]] || (int32_t)[(NSArray*)v count] != pm.count) {
        err = "INVALID_PARAM: " + where + " must be an array of exactly " + std::to_string(pm.count) + " numbers";
        return static_cast<int>(RpcError::InvalidParam);
      }
      std::vector<float> fvals;
      std::vector<int32_t> ivals;
      for (id e in (NSArray*)v) {
        if (!jv_is_number(e)) {
          err = "INVALID_PARAM: " + where + " must contain only finite JSON numbers";
          return static_cast<int>(RpcError::InvalidParam);
        }
        if (wants_int) ivals.push_back((int32_t)[(NSNumber*)e intValue]);
        else fvals.push_back((float)[(NSNumber*)e doubleValue]);
      }
      if (wants_int) out.params.push_back(GradeParamValue::i32(pm.key, std::move(ivals)));
      else out.params.push_back(GradeParamValue::f32(pm.key, std::move(fvals)));
      continue;
    }
    // SAFETY: only a real finite JSON number may become an op parameter. JSON
    /// true/false bridges to NSNumber and a NaN/Inf would poison the graph hash and
    /// the render, so jv_is_number() (strict, finite) gates the conversion.
    if (!jv_is_number(v)) {
      err = "INVALID_PARAM: " + where +
            (wants_int ? " must be a finite JSON integer" : " must be a finite JSON number");
      return static_cast<int>(RpcError::InvalidParam);
    }
    if (wants_int) out.params.push_back(GradeParamValue::i32(pm.key, (int32_t)[(NSNumber*)v intValue]));
    else out.params.push_back(GradeParamValue::f32(pm.key, (float)[(NSNumber*)v doubleValue]));
  }

  /// Mask contract (drawn shapes / parametric / raster / AI), parsed by the same
  /// codec routine the CLI uses, so mask semantics cannot drift.
  id mask_obj = jv(spec, "mask");
  if (mask_obj != nil && mask_obj != [NSNull null]) {
    if (![mask_obj isKindOfClass:[NSDictionary class]]) {
      err = "INVALID_PARAM: " + op + ".mask must be an object";
      return static_cast<int>(RpcError::InvalidParam);
    }
    if (!meta->mask) {
      err = "INVALID_PARAM: operation '" + op + "' does not accept a mask";
      return static_cast<int>(RpcError::InvalidParam);
    }
    if (has_nonfinite_nsnumber(mask_obj)) {
      err = "INVALID_PARAM: " + op +
            ".mask: INVALID_GRAPH: [INVALID_MASK_NUMERIC] mask numeric parameter must be a finite float32 number (Hint: replace NaN/Infinity or out-of-range values)";
      return static_cast<int>(RpcError::InvalidParam);
    }
    const JsonTextResult mask_json = json_text_of(mask_obj);
    if (!mask_json.ok) {
      if (mask_json.code == RpcError::Internal) {
        err = "INTERNAL: " + op + ".mask could not be serialized: " + mask_json.cause;
        return static_cast<int>(RpcError::Internal);
      }
      err = "INVALID_PARAM: " + op + ".mask must be a JSON object (" + mask_json.cause + ")";
      return static_cast<int>(RpcError::InvalidParam);
    }
    GradeMask gm;
    std::string merr;
    if (!mask_from_json_object(mask_json.text, exif_orientation, gm, merr)) {
      err = "INVALID_PARAM: " + op + ".mask: " + merr;
      return static_cast<int>(RpcError::InvalidParam);
    }
    if (gm.enabled || !gm.shapes.empty() || gm.parametric.enabled || gm.raster.enabled || gm.ai.enabled) {
      out.mask = gm;
    }
  }
  return 0;
}

/// `ops` is the COMPLETE declarative op list for the resulting graph (pipeline
/// order preserved); the source block is inherited from `base`. This keeps
/// grade.apply deterministic and lets doc.diff report exact op-level changes.
bool StudioKernel::Impl::graph_from_ops(NSArray* ops, const GradeGraph& base, GradeGraph& out,
                                        std::string& err) {
  err.clear();
  out = GradeGraph();
  out.source = base.source;
  if (!ops) {
    out = normalize_graph(std::move(out));
    return true;
  }
  std::vector<GradeNode> nodes;
  for (id item in ops) {
    if (![item isKindOfClass:[NSDictionary class]]) {
      err = "INVALID_PARAM: every element of 'ops' must be an object";
      return false;
    }
    NSDictionary* spec = (NSDictionary*)item;
    id name = jv(spec, "op");
    if (![name isKindOfClass:[NSString class]]) {
      err = "INVALID_PARAM: every op needs a string 'op' name";
      return false;
    }
    GradeNode n;
    const int rc = lower_op((NSString*)name, spec, out.source.exif_orientation, n, err);
    if (rc != 0) return false;
    nodes.push_back(std::move(n));
  }
  out.nodes = std::move(nodes);
  out = normalize_graph(std::move(out));
  std::string verr;
  if (!validate_graph(out, verr)) {
    err = "INVALID_PARAM: " + verr;
    return false;
  }
  return true;
}

/// ONE commit author (grade.apply / grade.patch / style.apply / batch.apply)
/// Fills the source block, normalizes, validates, publishes the graph object,
/// then lands exactly one commit with a `expect_head` compare-and-swap and one
/// hash-chained AI Edit Ledger entry. Every grade-writing verb goes through this
/// function so provenance can never be forgotten on a new code path.
bool StudioKernel::Impl::commit_graph(DocState& d, const std::string& branch,
                                      const std::string& expect_head, const GradeGraph& base,
                                      GradeGraph next, NSDictionary* p,
                                      const ActorInfo& default_actor,
                                      const std::string& default_message, CommitOutcome& out,
                                      RpcError& code, std::string& err) {
  code = RpcError::Ok;
  out = CommitOutcome();
  out.branch = branch;
  fill_source(d, next);
  next = normalize_graph(std::move(next));
  std::string verr;
  if (!validate_graph(next, verr)) {
    code = RpcError::InvalidParam;
    err = "INVALID_PARAM: " + verr;
    return false;
  }
  std::string ghash, gerr;
  if (!graph_hash(next, ghash, gerr)) {
    code = RpcError::InvalidParam;
    err = gerr;
    return false;
  }
  out.graph_hash = ghash;
  out.op_count = next.nodes.size();
  if (!d.store->put_graph(next, ghash, err)) {
    code = RpcError::StoreFailure;
    return false;
  }

  ActorInfo actor;
  if (!parse_actor_info(p, default_actor, actor, err)) {
    code = RpcError::InvalidParam;
    return false;
  }

  std::string head_commit;
  std::string herr;
  d.store->branch_head(branch, head_commit, herr);
  out.prev_commit = head_commit;

  GradeCommit commit;
  commit.graph_hash = ghash;
  if (!head_commit.empty()) commit.parents = {head_commit};
  commit.actor = actor;
  jv_str(p, "message", commit.message);
  if (commit.message.empty()) commit.message = default_message;
  if (!jv_str(p, "timestamp", commit.timestamp_utc) || commit.timestamp_utc.empty()) {
    commit.timestamp_utc = utc_now_iso8601();
  }
  const auto changed = changed_ops(base, next);
  std::string summary;
  for (size_t i = 0; i < changed.size(); ++i) {
    if (i) summary += ", ";
    summary += changed[i];
  }
  commit.change_summary = summary;

  std::string new_commit;
  StoreError scode = StoreError::Ok;
  /// An empty expect_head means "the head I just read" — an in-process CAS, so a
  /// concurrent writer still loses cleanly instead of clobbering a branch.
  const std::string cas = expect_head.empty() ? head_commit : expect_head;
  if (!d.store->commit_branch_code(branch, cas, commit, new_commit, scode, err)) {
    RpcError c = RpcError::StoreFailure;
    if (scode == StoreError::RevisionConflict) c = RpcError::RevisionConflict;
    else if (scode == StoreError::BranchNotFound) c = RpcError::BranchNotFound;
    else if (scode == StoreError::CommitNotFound) c = RpcError::CommitNotFound;
    else if (scode == StoreError::InvalidArgument) c = RpcError::InvalidParam;
    code = c;
    return false;
  }

  LedgerEntry entry;
  entry.commit_hash = new_commit;
  entry.parent_commit_hash = head_commit;
  entry.branch = branch;
  entry.actor_kind = actor.kind;
  entry.actor_id = actor.id;
  entry.actor_model = actor.model;
  entry.message = commit.message;
  entry.changed_ops = changed;
  entry.timestamp_utc = commit.timestamp_utc;
  std::string prompt;
  if (jv_str(p, "prompt", prompt)) {
    entry.prompt = prompt;
    entry.has_prompt = true;
  }
  std::string request_id;
  if (jv_str(p, "request_id", request_id) && !request_id.empty()) {
    if (!entry.has_prompt) {
      entry.prompt = "request_id: " + request_id;
      entry.has_prompt = true;
    } else {
      entry.prompt = "request_id: " + request_id + "\n" + entry.prompt;
    }
  }
  LedgerEntry written;
  std::string lerr;
  if (!d.ledger->append(entry, written, lerr)) {
    /// The commit already landed; surface the audit failure loudly (never drop it).
    code = RpcError::StoreFailure;
    err = "STORE_FAILURE: committed " + new_commit + " on branch " + branch +
          " but the ledger append failed: " + lerr;
    return false;
  }

  out.commit = new_commit;
  out.actor = actor;
  out.changed = changed;
  out.ledger_seq = written.seq;
  out.ledger_entry_hash = written.entry_hash;
  return true;
}

std::string StudioKernel::Impl::commit_outcome_json(DocState& d, const CommitOutcome& co) const {
  std::ostringstream os;
  os << "{\"doc\":" << q(d.doc_id) << ",\"branch\":" << q(co.branch)
     << ",\"commit\":" << q(co.commit)
     << ",\"graph_hash\":" << q(co.graph_hash)
     << ",\"prev_commit\":" << q(co.prev_commit)
     << ",\"actor\":{\"kind\":" << q(co.actor.kind) << ",\"id\":" << q(co.actor.id)
     << ",\"model\":" << q(co.actor.model) << "}"
     << ",\"changed_ops\":[" << join_q(co.changed)
     << "],\"ledger_seq\":" << co.ledger_seq
     << ",\"ledger_entry_hash\":" << q(co.ledger_entry_hash)
     << ",\"op_count\":" << co.op_count << "}";
  return os.str();
}

/// A `grade.patch` entry is an ENVELOPE around an op spec:
///   {"action":"set","op":"diffuse","instance":1,"mask":{...}}
/// lower_op() validates every key it is handed against the engine catalog, so
/// handing it the raw envelope would raise `UNKNOWN_FIELD: diffuse has no
/// parameter 'action'`. Strip the envelope keys (they are patch-routing, not op
/// parameters) and keep everything else as implicit params, so a mask-only `set`
/// needs no `params` object at all while genuine typos still fail loudly.
static NSDictionary* normalize_op_spec(NSDictionary* spec) {
  /// Patch-routing keys that are NOT op parameters and must never reach lower_op.
  static NSSet* routing = [NSSet setWithObjects:@"action", @"ops", nil];
  NSMutableDictionary* out = [NSMutableDictionary dictionaryWithCapacity:spec.count];
  NSDictionary* explicit_params = jv_dict(spec, "params");
  for (id k in spec) {
    if (![k isKindOfClass:[NSString class]]) continue;
    NSString* key = (NSString*)k;
    if ([routing containsObject:key]) continue;  // strip, do not copy
    if ([key isEqualToString:@"params"]) {
      if (explicit_params) out[key] = explicit_params;
      continue;
    }
    /// Not a routing key: an op parameter. An explicit `params` object wins over
    /// a flattened top-level parameter (the flattening only exists for back-compat).
    if (!explicit_params) out[key] = spec[key];
  }
  return out;
}

/// Ordered patch list (grade.patch / batch.apply)
/// Each patch is one of
///   {"action":"set",         "ops":[{op,...},...]}   replace the whole op list
///   {"action":"add_instance","op":..., "params":{...}, "multi_name":..., "enabled":...}
///   {"action":"remove",      "op":..., "instance"?}
///   {"action":"enable"|"disable", "op":..., "instance"?}
/// Patches apply in array order, so an agent can express "add diffuse, disable
/// exposure, drop denoiseprofile" in one CAS commit.
int StudioKernel::Impl::apply_patches(NSArray* patches, GradeGraph& graph, std::string& err,
                                      uint32_t& out_applied) {
  out_applied = 0;
  if (!patches) return 0;
  for (id item in patches) {
    if (![item isKindOfClass:[NSDictionary class]]) {
      err = "INVALID_PARAM: every element of 'patches' must be an object";
      return static_cast<int>(RpcError::InvalidParam);
    }
    NSDictionary* pj = (NSDictionary*)item;
    std::string action;
    if (!jv_str(pj, "action", action) || action.empty()) {
      err = "INVALID_PARAM: every patch needs an 'action' "
            "(set|add_instance|remove|enable|disable)";
      return static_cast<int>(RpcError::InvalidParam);
    }
    if (action == "set") {
      NSArray* ops = jv_array(pj, "ops");
      if (ops) {
        GradeGraph replaced;
        if (!graph_from_ops(ops, graph, replaced, err)) {
          return static_cast<int>(rpc_error_from_prefix(err));
        }
        graph = std::move(replaced);
        ++out_applied;
        continue;
      }
      /// Incremental upsert/merge on a single op#instance: {"action":"set","op":"...","params":{...}}
      std::string set_op;
      if (!jv_str(pj, "op", set_op) || set_op.empty()) {
        err = "INVALID_PARAM: patch action 'set' needs either an 'ops' array or an 'op' name";
        return static_cast<int>(RpcError::InvalidParam);
      }
      double set_inst = 0;
      const bool set_has_inst = jv_num(pj, "instance", set_inst);
      const int32_t set_want_inst = set_has_inst ? static_cast<int32_t>(set_inst) : 0;
      GradeNode incoming;
      /// Mask-only / enabled-only `set` (no `params`) is a first-class patch shape:
      /// the envelope is normalized away so the op keeps its existing parameters
      /// and only the touched field changes.
      NSDictionary* shim = normalize_op_spec(pj);
      const int rc = lower_op([NSString stringWithUTF8String:set_op.c_str()], shim,
                              graph.source.exif_orientation, incoming, err);
      if (rc != 0) return rc;
      incoming.instance = set_want_inst;
      bool merged = false;
      for (auto& existing : graph.nodes) {
        if (existing.op == incoming.op && existing.instance == incoming.instance) {
          for (const auto& pv : incoming.params) {
            bool updated = false;
            for (auto& ep : existing.params) {
              if (ep.key == pv.key) {
                ep = pv;
                updated = true;
                break;
              }
            }
            if (!updated) existing.params.push_back(pv);
          }
          if ([pj objectForKey:@"enabled"]) existing.enabled = incoming.enabled;
          if ([pj objectForKey:@"multi_name"]) existing.multi_name = incoming.multi_name;
          if ([pj objectForKey:@"mask"]) existing.mask = incoming.mask;
          merged = true;
          break;
        }
      }
      if (!merged) graph.nodes.push_back(std::move(incoming));
      graph = normalize_graph(std::move(graph));
      ++out_applied;
      continue;
    }
    std::string op;
    if (!jv_str(pj, "op", op) || op.empty()) {
      err = "INVALID_PARAM: patch action '" + action + "' needs an 'op' name";
      return static_cast<int>(RpcError::InvalidParam);
    }
    double inst = 0;
    const bool has_instance = jv_num(pj, "instance", inst);
    const int32_t want_instance = static_cast<int32_t>(inst);

    if (action == "add_instance") {
      GradeNode n;
      /// lower_op reads the op name from the same dict shape the RPC surface uses.
      NSDictionary* shim = normalize_op_spec(pj);
      const int rc = lower_op([NSString stringWithUTF8String:op.c_str()], shim,
                               graph.source.exif_orientation, n, err);
      if (rc != 0) return rc;
      if (has_instance) {
        n.instance = want_instance;
      } else {
        int32_t next_instance = 0;
        for (const auto& e : graph.nodes) {
          if (e.op == n.op) next_instance = std::max(next_instance, e.instance + 1);
        }
        n.instance = next_instance;
      }
      graph.nodes.push_back(std::move(n));
      graph = normalize_graph(std::move(graph));
      ++out_applied;
      continue;
    }
    if (action != "remove" && action != "enable" && action != "disable") {
      err = "INVALID_PARAM: unknown patch action '" + action +
            "' (accepted: set, add_instance, remove, enable, disable)";
      return static_cast<int>(RpcError::InvalidParam);
    }

    std::vector<GradeNode> kept;
    bool touched = false;
    for (auto& n : graph.nodes) {
      const bool match = (n.op == op) && (!has_instance || n.instance == want_instance);
      if (!match) {
        kept.push_back(std::move(n));
        continue;
      }
      touched = true;
      if (action == "remove") continue;
      n.enabled = (action == "enable");
      kept.push_back(std::move(n));
    }
    if (!touched) {
      err = "INVALID_PARAM: patch targets '" + op +
            (has_instance ? "#" + std::to_string(want_instance) : std::string()) +
            "' but the graph has no such operation";
      return static_cast<int>(RpcError::InvalidParam);
    }
    graph.nodes = std::move(kept);
    graph = normalize_graph(std::move(graph));
    ++out_applied;
  }
  std::string verr;
  if (!validate_graph(graph, verr)) {
    err = "INVALID_PARAM: " + verr;
    return static_cast<int>(RpcError::InvalidParam);
  }
  return 0;
}

/// OutputSpec (render target) — NEVER part of a grade or commit hash
namespace {

/// A documented dimension ceiling keeps the uint32 cast in range; no RAW/RGB
/// source or viewport can legitimately exceed it.
constexpr double kMaxOutputDim = 65536.0;

/// 0 == field absent, 1 == parsed into \`out\`, -1 == malformed (err filled).
int opt_output_number(NSDictionary* j, const char* key, double& out, std::string& err,
                      const char* what) {
  const JvNum r = jv_num_strict(j, key, out);
  if (r == JvNum::Missing) return 0;
  if (r == JvNum::Invalid) {
    err = std::string("INVALID_PARAM: ") + what + " must be a finite JSON number";
    return -1;
  }
  return 1;
}

}  // namespace

// SAFETY: every field is validated before it is converted. A boolean, a
/// stringified number, a NaN/Inf, a negative/fractional/oversized dimension or a
/// non-numeric ROI element is a typed INVALID_PARAM — never a silent default
/// that would render a different frame than the caller asked for.
bool StudioKernel::Impl::parse_output_spec(NSDictionary* j, OutputSpec& out, std::string& err) {
  out = OutputSpec();
  if (!j) return true;
  std::string s;
  if (jv(j, "color_space") != nil) {
    if (!jv_str(j, "color_space", s)) {
      err = "INVALID_PARAM: output.color_space must be a string";
      return false;
    }
    OutputColorSpace cs = OutputColorSpace::SRGB;
    bool p3 = false;
    if (!parse_color_space(s, cs, p3)) {
      err = "INVALID_PARAM: unknown output.color_space '" + s + "'";
      return false;
    }
    out.color_space = s;  // validated above; canonical, hash-encoded as-is
    (void)p3;
  }
  double n = 0;
  {
    const int st = opt_output_number(j, "bit_depth", n, err, "output.bit_depth");
    if (st < 0) return false;
    if (st > 0) {
      if (n != 8.0 && n != 16.0) {
        err = "INVALID_PARAM: output.bit_depth must be 8 or 16";
        return false;
      }
      out.bit_depth = static_cast<int32_t>(n);
    }
  }
  if (out.bit_depth != 8 && out.bit_depth != 16) {
    err = "INVALID_PARAM: output.bit_depth must be 8 or 16";
    return false;
  }
  for (const char* key : {"width", "height"}) {
    const int st = opt_output_number(j, key, n, err,
                                     key[0] == 'w' ? "output.width" : "output.height");
    if (st < 0) return false;
    if (st > 0) {
      if (n < 0.0 || n != std::floor(n) || n > kMaxOutputDim) {
        err = std::string("INVALID_PARAM: output.") + key +
              " must be an integer in [0, " + std::to_string(static_cast<int>(kMaxOutputDim)) + "]";
        return false;
      }
      if (key[0] == 'w') out.width = static_cast<uint32_t>(n);
      else out.height = static_cast<uint32_t>(n);
    }
  }
  id roi_obj = jv(j, "roi");
  if (roi_obj != nil && roi_obj != [NSNull null]) {
    if (![roi_obj isKindOfClass:[NSArray class]]) {
      err = "INVALID_PARAM: output.roi must be [x0,y0,x1,y1]";
      return false;
    }
    NSArray* roi = (NSArray*)roi_obj;
    if (roi.count != 4) {
      err = "INVALID_PARAM: output.roi must be [x0,y0,x1,y1]";
      return false;
    }
    for (NSUInteger i = 0; i < 4; ++i) {
      id e = roi[i];
      if (!jv_is_number(e)) {
        err = "INVALID_PARAM: output.roi[" + std::to_string(i) + "] must be a finite JSON number";
        return false;
      }
      const double d = [(NSNumber*)e doubleValue];
      if (!std::isfinite(d)) {
        err = "INVALID_PARAM: output.roi[" + std::to_string(i) + "] must be a finite JSON number";
        return false;
      }
      out.roi[i] = static_cast<float>(d);
    }
    out.has_roi = true;
  }
  if (jv(j, "format") != nil) {
    if (!jv_str(j, "format", s)) {
      err = "INVALID_PARAM: output.format must be a string";
      return false;
    }
    if (!parse_format(s, out.format)) {
      err = "INVALID_PARAM: unknown output.format '" + s + "'";
      return false;
    }
  }
  {
    const int st = opt_output_number(j, "quality", n, err, "output.quality");
    if (st < 0) return false;
    if (st > 0) {
      if (n != std::floor(n) || n < 1.0 || n > 100.0) {
        err = "INVALID_PARAM: output.quality must be an integer in [1, 100]";
        return false;
      }
      out.quality = static_cast<int32_t>(n);
    }
  }
  if (jv(j, "icc_path") != nil && !jv_str(j, "icc_path", out.icc_path)) {
    err = "INVALID_PARAM: output.icc_path must be a string";
    return false;
  }
  return true;
}

std::string StudioKernel::Impl::graph_json(DocState& d, const GradeGraph& g, const std::string& ghash) {
  (void)d;
  std::string spec_json;
  std::string err;
  if (!graph_to_edit_json(g, spec_json, err)) spec_json = "null";
  std::ostringstream os;
  os << "{\"graph_hash\":" << q(ghash)
     << ",\"source\":{\"kind\":" << q(g.source.kind)
     << ",\"identity\":" << q(g.source.identity)
     << ",\"width\":" << g.source.width << ",\"height\":" << g.source.height
     << ",\"exif_orientation\":" << g.source.exif_orientation
     << ",\"camera_make\":" << q(g.source.camera_make)
     << ",\"camera_model\":" << q(g.source.camera_model) << "}"
     << ",\"op_count\":" << g.nodes.size()
     << ",\"ops\":" << spec_json << "}";
  return os.str();
}

std::string StudioKernel::Impl::doc_json(DocState& d) {
  std::string head_branch, head_commit;
  std::string ignored;
  d.store->head_branch(head_branch, ignored);
  d.store->head_commit(head_commit, ignored);
  std::vector<std::string> branches;
  d.store->list_branches(branches, ignored);
  std::ostringstream os;
  os << "{\"doc\":" << q(d.doc_id) << ",\"source_hash\":" << q(d.source_hash)
     << ",\"source_identity\":" << q(d.source_identity)
     << ",\"cfa_ptr\":" << q(d.cfa_ptr)
     << ",\"decode_count\":" << decode_count
     << ",\"width\":" << d.info.width << ",\"height\":" << d.info.height
     << ",\"is_rgb_input\":" << (d.info.is_rgb_input ? "true" : "false")
     << ",\"head_branch\":" << q(head_branch)
     << ",\"head_commit\":" << q(head_commit)
     << ",\"branches\":[" << join_q(branches) << "]}";
  return os.str();
}

}  // namespace studio
}  // namespace bt
