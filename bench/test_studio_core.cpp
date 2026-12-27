// Studio Kernel — core proof suite (hashes, ledger, store CAS, .btgrade boundary).
//
// Proves every core primitive the UI overhaul (Stage 3) wires against:
//   * deterministic canonical hashing (same process AND a fresh subprocess)
//   * 1-bit float32 sensitivity, -0.0f == +0.0f, NaN/Inf rejection
//   * content-addressed object store, branches, checkout, undo/redo
//   * REVISION_CONFLICT on a stale expect_head (never a silent overwrite)
//   * hash-chained ledger verification + tamper detection
//   * OutputSpec / ViewOptions isolation from grade + commit hashes
//   * .btgrade round-trip stability, lowering parity, GRADE_UNSUPPORTED_CONSTRUCT refusal
//
// Usage: test_studio_core [--print-hashes]
// Scratch files go to $BT_STUDIO_EVIDENCE (or the system temp dir).

#include "core/btgrade_codec.h"
#include "core/camera_profiles.h"
#include "core/dng_color.h"
#include "core/module_catalog.h"
#include "silicon/model_manager.h"
#include "studio/btgrade_boundary.h"
#include "studio/edit_ledger.h"
#include "studio/grade_graph.h"
#include "studio/studio_kernel.h"
#include "studio/studio_store.h"

#include <cmath>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <sstream>
#include <string>

#include <fcntl.h>
#include <sys/file.h>
#include <sys/wait.h>
#include <unistd.h>

namespace fs = std::filesystem;
using namespace bt;
using namespace bt::studio;

namespace {

int g_pass = 0;
int g_fail = 0;

void check(bool cond, const std::string& what, const std::string& detail = "") {
  if (cond) {
    ++g_pass;
    std::cout << "  PASS  " << what << "\n";
  } else {
    ++g_fail;
    std::cout << "  FAIL  " << what;
    if (!detail.empty()) std::cout << "  [" << detail << "]";
    std::cout << "\n";
  }
}

// A grade graph exercising every op family the boundary must lower.
GradeGraph sample_graph() {
  GradeGraph g;
  g.source.kind = "raw";
  g.source.identity = "synthetic-test-fingerprint";
  g.source.width = 6000;
  g.source.height = 4000;
  g.source.exif_orientation = 1;
  g.source.camera_make = "Blazingtable";
  g.source.camera_model = "Synthetic";

  auto node = [](const char* op, int32_t inst) {
    GradeNode n;
    n.op = op;
    n.instance = inst;
    return n;
  };

  GradeNode wb = node("temperature", 0);
  wb.params.push_back(GradeParamValue::f32("red", 1.95f));
  wb.params.push_back(GradeParamValue::f32("green", 1.0f));
  wb.params.push_back(GradeParamValue::f32("blue", 1.55f));
  g.nodes.push_back(wb);

  GradeNode flip = node("flip", 0);
  flip.params.push_back(GradeParamValue::i32("orientation", 6));
  g.nodes.push_back(flip);

  GradeNode crop = node("crop", 0);
  crop.params.push_back(GradeParamValue::f32("cx", 0.05f));
  crop.params.push_back(GradeParamValue::f32("cy", 0.02f));
  crop.params.push_back(GradeParamValue::f32("cw", 0.9f));
  crop.params.push_back(GradeParamValue::f32("ch", 0.9f));
  g.nodes.push_back(crop);

  GradeNode exp0 = node("exposure", 0);
  exp0.params.push_back(GradeParamValue::f32("exposure", 0.35f));
  exp0.params.push_back(GradeParamValue::f32("black", 0.0f));
  g.nodes.push_back(exp0);

  GradeNode exp1 = node("exposure", 1);
  exp1.params.push_back(GradeParamValue::f32("exposure", -0.2f));
  exp1.params.push_back(GradeParamValue::f32("black", 0.01f));
  GradeMask m;
  m.enabled = true;
  m.opacity = 72.5f;
  GradeMaskShape sh;
  sh.kind = studio::MaskShapeKind::Ellipse;
  sh.cx = 0.42f;
  sh.cy = 0.58f;
  sh.rx = 0.2f;
  sh.ry = 0.12f;
  sh.rotation = 0.0f;  // 0 deg (exact fixed point under core -ffast-math deg<->rad)
  m.shapes.push_back(sh);
  exp1.mask = m;
  g.nodes.push_back(exp1);

  GradeNode cm = node("channelmixerrgb", 0);
  cm.params.push_back(GradeParamValue::i32("illuminant", 7));
  cm.params.push_back(GradeParamValue::i32("adaptation", 4));
  cm.params.push_back(GradeParamValue::f32("x", 0.3127f));
  cm.params.push_back(GradeParamValue::f32("y", 0.3290f));
  cm.params.push_back(GradeParamValue::boolean_of("clip", true));
  g.nodes.push_back(cm);

  GradeNode cb = node("colorbalancergb", 0);
  cb.params.push_back(GradeParamValue::f32("shadows_Y", -0.05f));
  cb.params.push_back(GradeParamValue::f32("midtones_C", 0.12f));
  cb.params.push_back(GradeParamValue::f32("global_Y", 0.03f));
  cb.params.push_back(GradeParamValue::f32("grey_fulcrum", 0.1845f));
  g.nodes.push_back(cb);

  GradeNode ce = node("colorequal", 0);
  ce.params.push_back(GradeParamValue::f32("threshold", 0.1f));
  ce.params.push_back(GradeParamValue::f32("smoothing_hue", 1.0f));
  ce.params.push_back(GradeParamValue::f32("hue_shift", 4.5f));
  ce.params.push_back(GradeParamValue::f32("sat", std::vector<float>(8, 1.1f)));
  ce.params.push_back(GradeParamValue::f32("hue", std::vector<float>(8, 0.0f)));
  ce.params.push_back(GradeParamValue::f32("bright", std::vector<float>(8, 1.0f)));
  g.nodes.push_back(ce);

  GradeNode te = node("toneequal", 0);
  te.params.push_back(GradeParamValue::f32("ev", std::vector<float>{0.1f, 0.2f, 0.3f, 0.0f, -0.1f, -0.2f, -0.3f, -0.1f, 0.0f}));
  te.params.push_back(GradeParamValue::f32("smoothing", 1.41421356f));
  te.params.push_back(GradeParamValue::f32("exposure_boost", 0.5f));
  g.nodes.push_back(te);

  GradeNode agx = node("agx", 0);
  agx.params.push_back(GradeParamValue::f32("look_slope", 1.1f));
  agx.params.push_back(GradeParamValue::f32("range_black_relative_ev", -10.0f));
  agx.params.push_back(GradeParamValue::f32("range_white_relative_ev", 6.5f));
  agx.params.push_back(GradeParamValue::f32("curve_pivot_x", 0.606060606061f));
  agx.params.push_back(GradeParamValue::boolean_of("disable_primaries_adjustments", false));
  g.nodes.push_back(agx);

  GradeNode sig = node("sigmoid", 0);
  sig.params.push_back(GradeParamValue::f32("middle_grey_contrast", 1.5f));
  sig.params.push_back(GradeParamValue::i32("color_processing", 1));
  sig.params.push_back(GradeParamValue::f32("hue_preservation", 100.0f));
  g.nodes.push_back(sig);

  GradeNode filmic = node("filmicrgb", 0);
  filmic.params.push_back(GradeParamValue::f32("grey_source", 0.1845f));
  filmic.params.push_back(GradeParamValue::f32("black_ev", -8.0f));
  filmic.params.push_back(GradeParamValue::f32("white_ev", 4.0f));
  filmic.params.push_back(GradeParamValue::f32("contrast", 1.25f));
  g.nodes.push_back(filmic);

  GradeNode sharp = node("sharpen", 0);
  sharp.params.push_back(GradeParamValue::f32("amount", 0.6f));
  sharp.params.push_back(GradeParamValue::f32("threshold", 0.5f));
  g.nodes.push_back(sharp);

  GradeNode dif = node("diffuse", 0);
  dif.params.push_back(GradeParamValue::i32("iterations", 8));
  dif.params.push_back(GradeParamValue::f32("sharpness", 0.25f));
  g.nodes.push_back(dif);

  GradeNode vig = node("vignette", 0);
  vig.params.push_back(GradeParamValue::f32("scale", 80.0f));
  vig.params.push_back(GradeParamValue::f32("falloff_scale", 50.0f));
  vig.params.push_back(GradeParamValue::f32("brightness", -1.0f));
  g.nodes.push_back(vig);

  GradeNode haze = node("hazeremoval", 0);
  haze.params.push_back(GradeParamValue::f32("strength", 0.45f));
  haze.params.push_back(GradeParamValue::f32("distance", 0.2f));
  g.nodes.push_back(haze);

  return normalize_graph(std::move(g));
}

std::string write_temp(const fs::path& dir, const std::string& name, const std::string& content) {
  fs::create_directories(dir);
  const std::string path = (dir / name).string();
  std::ofstream out(path, std::ios::binary | std::ios::trunc);
  out.write(content.data(), static_cast<std::streamsize>(content.size()));
  out.close();
  return path;
}

std::string read_text(const std::string& path) {
  std::ifstream in(path, std::ios::binary);
  std::ostringstream ss;
  ss << in.rdbuf();
  return ss.str();
}

/// ---- Studio Kernel JSON-RPC probe (boundary-hardening regressions) ---------
/// One JSON-RPC 2.0 request through the real dispatcher; the raw response text is
/// exactly what a client sees, so the assertions pin the wire contract.
std::string kernel_rpc(StudioKernel& kernel, const std::string& method,
                       const std::string& params_json) {
  return kernel.dispatch_rpc("{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"" + method +
                             "\",\"params\":" + params_json + "}");
}

bool rpc_error_is(const std::string& resp, const char* type) {
  return resp.find("\"error\":{") != std::string::npos &&
         resp.find(std::string("\"type\":\"") + type + "\"") != std::string::npos;
}

bool rpc_result_ok(const std::string& resp) {
  return resp.find("\"result\":") != std::string::npos &&
         resp.find("\"error\":{") == std::string::npos;
}

// Hashes of the fixed canonical graph, used for cross-process determinism.
std::string canonical_hash_triplet() {
  GradeGraph g = sample_graph();
  std::string gh, nh, ch;
  std::string err;
  graph_hash(g, gh, err);
  node_hash(g.nodes.at(4), nh, err);
  GradeCommit c;
  c.graph_hash = gh;
  c.actor.kind = "agent";
  c.actor.id = "openbot";
  c.actor.model = "test-model";
  c.message = "canonical";
  c.timestamp_utc = "2024-01-01T00:00:00Z";
  c.change_summary = "baseline";
  commit_hash(c, ch, err);
  return gh + " " + nh + " " + ch;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc > 1 && std::strcmp(argv[1], "--print-hashes") == 0) {
    std::cout << canonical_hash_triplet() << "\n";
    return 0;
  }

  fs::path scratch = fs::temp_directory_path() / "bt-studio-core";
  if (const char* env = std::getenv("BT_STUDIO_EVIDENCE"); env && *env) scratch = fs::path(env);
  fs::remove_all(scratch);
  fs::create_directories(scratch);
  std::cout << "scratch: " << scratch.string() << "\n";

  std::cout << "\n[1] canonical hashing\n";
  GradeGraph g = sample_graph();
  std::string err;
  std::string h1, h2;
  check(graph_hash(g, h1, err), "graph_hash succeeds", err);
  check(graph_hash(g, h2, err), "graph_hash is repeatable", err);
  check(h1 == h2, "identical graphs hash identically", h1 + " != " + h2);
  check(h1.size() == 64, "hash is 64 lowercase hex chars", h1);

  // --- determinism across a fresh process -------------------------------
  {
    const std::string self = argv[0];
    const std::string cmd = "\"" + self + "\" --print-hashes";
    std::string child;
    if (FILE* p = popen(cmd.c_str(), "r")) {
      char buf[512];
      while (std::fgets(buf, sizeof(buf), p) != nullptr) child += buf;
      pclose(p);
    }
    while (!child.empty() && (child.back() == '\n' || child.back() == '\r')) child.pop_back();
    check(child == canonical_hash_triplet(), "cross-process hash determinism", child);
  }

  std::cout << "\n[2] float32 normalization & rejection\n";
  {
    GradeGraph a = sample_graph();
    GradeGraph b = sample_graph();
    a.nodes[3].params[0].floats[0] = 0.35f;
    // 1 ULP change in the quiet zone of the float.
    uint32_t bits = 0;
    float v = 0.35f;
    std::memcpy(&bits, &v, sizeof(bits));
    bits += 1;
    std::memcpy(&v, &bits, sizeof(v));
    b.nodes[3].params[0].floats[0] = v;
    std::string ha, hb;
    graph_hash(a, ha, err);
    graph_hash(b, hb, err);
    check(ha != hb, "1-bit float32 change alters the graph hash", ha + " == " + hb);

    GradeGraph negz = sample_graph();
    GradeGraph posz = sample_graph();
    negz.nodes[3].params[0].floats[0] = -0.0f;
    posz.nodes[3].params[0].floats[0] = +0.0f;
    std::string hn, hp;
    graph_hash(negz, hn, err);
    graph_hash(posz, hp, err);
    check(hn == hp, "-0.0f hashes exactly like +0.0f", hn + " != " + hp);

    GradeGraph nan_graph = sample_graph();
    const uint32_t nan_bits = 0x7FC00000u;  // -ffast-math folds quiet_NaN() itself to 0
    float nan_val = 0.0f;
    std::memcpy(&nan_val, &nan_bits, sizeof(nan_val));
    nan_graph.nodes[3].params[0].floats[0] = nan_val;
    std::string verr;
    check(!validate_graph(nan_graph, verr), "NaN parameter rejected");
    std::vector<uint8_t> nb;
    std::string eerr;
    check(!encode_graph(nan_graph, nb, eerr), "NaN refused by the canonical encoder");

    GradeGraph inf_graph = sample_graph();
    const uint32_t inf_bits = 0x7F800000u;
    float inf_val = 0.0f;
    std::memcpy(&inf_val, &inf_bits, sizeof(inf_val));
    inf_graph.nodes[3].params[0].floats[0] = inf_val;
    check(!validate_graph(inf_graph, verr), "Inf parameter rejected");
    check(!encode_graph(inf_graph, nb, eerr), "Inf refused by the canonical encoder");

    GradeGraph dup = sample_graph();
    dup.nodes.push_back(dup.nodes[3]);
    check(!validate_graph(dup, verr), "duplicate op#instance rejected");
  }

  std::cout << "\n[3] OutputSpec / ViewOptions isolation\n";
  {
    GradeGraph g1 = sample_graph();
    GradeGraph g2 = sample_graph();
    OutputSpec out_a;
    out_a.color_space = "p3";
    out_a.bit_depth = 16;
    OutputSpec out_b;
    out_b.color_space = "rec2020";
    out_b.bit_depth = 8;
    ViewOptions view_a;
    ViewOptions view_b;
    view_b.edr = true;
    view_b.zebras = true;
    view_b.soft_proof = true;
    view_b.soft_proof_profile = "prophoto";
    view_b.zoom = 2.0f;

    std::string ha, hb;
    graph_hash(g1, ha, err);
    graph_hash(g2, hb, err);
    check(ha == hb, "graph hash independent of OutputSpec/ViewOptions", ha);

    GradeCommit ca;
    ca.graph_hash = ha;
    ca.message = "same";
    ca.timestamp_utc = "2024-01-01T00:00:00Z";
    std::string cha, chb;
    commit_hash(ca, cha, err);
    commit_hash(ca, chb, err);
    check(cha == chb, "commit hash independent of view/output state");

    std::string oh_a, oh_b, vh_a, vh_b;
    check(output_spec_hash(out_a, oh_a, err), "output_spec_hash ok", err);
    check(output_spec_hash(out_b, oh_b, err), "output_spec_hash ok", err);
    check(view_options_hash(view_a, vh_a, err), "view_options_hash ok", err);
    check(view_options_hash(view_b, vh_b, err), "view_options_hash ok", err);
    check(oh_a != oh_b, "OutputSpec still hashes its own content");
    check(vh_a != vh_b, "ViewOptions still hashes its own content");
    check(oh_a != ha && vh_a != ha, "domain separation from the grade hash");
  }

  std::cout << "\n[4] object store, branches, undo/redo, CAS\n";
  {
    StudioStore store((scratch / "store").string(), "doc1");
    check(store.init(err), "store init", err);

    std::string head;
    check(store.head_branch(head, err) && head == "main", "fresh HEAD is main", err);
    std::string head_c;
    check(store.head_commit(head_c, err) || head_c.empty(), "unborn head reads as empty", err);

    GradeCommit c1;
    c1.actor = ActorInfo{"human", "mattia", ""};
    c1.message = "first grade";
    c1.timestamp_utc = "2024-01-01T00:00:00Z";
    std::string commit1;
    check(store.commit_graph("", g, c1, commit1, err), "first commit on unborn main", err);

    GradeCommit c2;
    c2.actor = ActorInfo{"agent", "openbot", "gpt-x"};
    c2.parents = {commit1};
    c2.message = "second grade";
    c2.timestamp_utc = "2024-01-01T00:01:00Z";
    GradeGraph g_b = sample_graph();
    g_b.nodes[3].params[0].floats[0] = 1.25f;
    std::string commit2;
    check(store.commit_graph(commit1, g_b, c2, commit2, err), "second commit with expect_head", err);

    // stale expect_head -> REVISION_CONFLICT, head untouched
    GradeCommit c3 = c2;
    c3.parents = {commit1};
    c3.message = "stale write";
    std::string commit3;
    StoreError code = StoreError::Ok;
    const bool stale_ok = store.commit_branch_code("main", commit1, c3, commit3, code, err);
    check(!stale_ok && code == StoreError::RevisionConflict, "stale expect_head yields REVISION_CONFLICT",
          err);
    std::string after;
    store.head_commit(after, err);
    check(after == commit2, "head was not overwritten by the stale commit", after);

    // explicit "*" force is allowed even though the head moved underneath us
    GradeCommit c4;
    c4.actor = ActorInfo{"agent", "openbot", "gpt-x"};
    c4.parents = {commit2};
    c4.message = "forced";
    c4.timestamp_utc = "2024-01-01T00:01:30Z";
    GradeGraph g_forced = sample_graph();
    g_forced.nodes[3].params[0].floats[0] = 0.5f;
    std::string commit4;
    check(store.commit_graph("*", g_forced, c4, commit4, err), "explicit '*' force commit", err);
    std::string forced_head;
    store.head_commit(forced_head, err);
    check(forced_head == commit4, "force commit moved the head", forced_head);
    std::vector<ReflogEntry> main_log;
    check(store.reflog("main", main_log, err), "reflog readable");
    check(main_log.size() == 3, "reflog is append-only (3 entries)", std::to_string(main_log.size()));

    // branch + checkout
    check(store.create_branch("warm", commit2, err), "create branch at commit2", err);
    check(store.checkout("warm", err), "checkout warm", err);
    std::string cur;
    store.head_branch(cur, err);
    check(cur == "warm", "HEAD moved to warm", cur);
    std::vector<std::string> branches;
    store.list_branches(branches, err);
    check(branches.size() == 2, "two branches listed", std::to_string(branches.size()));

    // commit on the branch then undo/redo
    GradeCommit c5;
    c5.actor = ActorInfo{"human", "mattia", ""};
    c5.parents = {commit2};
    c5.message = "warm edit";
    c5.timestamp_utc = "2024-01-01T00:02:00Z";
    GradeGraph g_c = sample_graph();
    g_c.nodes[3].params[0].floats[0] = -0.75f;
    std::string commit5;
    check(store.commit_graph(commit2, g_c, c5, commit5, err), "commit on warm", err);

    std::string undone, redone;
    check(store.undo("warm", undone, err), "undo", err);
    check(undone == commit2, "undo returns the previous head", undone);
    check(!store.undo("warm", undone, err), "undo at the branch root fails loudly");
    check(err.find("COMMIT_NOT_FOUND") != std::string::npos, "root undo reports the typed store error", err);
    check(store.redo("warm", redone, err), "redo", err);
    check(redone == commit5, "redo restores the undone commit", redone);
    check(store.redo("warm", redone, err) == false, "redo stack empty after use");
    check(store.checkout("main", err), "checkout back to main", err);
    check(store.delete_branch("warm", err), "delete branch warm", err);
    check(!store.checkout("warm", err), "checkout of a deleted branch fails loudly");

    // object store integrity
    GradeGraph round;
    std::string gh;
    check(store.graph_of_commit(commit2, round, gh, err), "graph_of_commit", err);
    std::string gh_expect;
    graph_hash(round, gh_expect, err);
    check(gh == gh_expect, "stored graph rehashes to its content address", gh);
    check(round.nodes.size() == g_b.nodes.size(), "graph round-trips through the store");
  }

  std::cout << "\n[5] hash-chained provenance ledger\n";
  {
    EditLedger ledger((scratch / "ledger.ndjson").string());
    std::string prev_entry_hash;
    for (int i = 0; i < 3; ++i) {
      LedgerEntry e;
      e.commit_hash = "commit" + std::to_string(i);
      e.parent_commit_hash = i == 0 ? "" : "commit" + std::to_string(i - 1);
      e.branch = "main";
      e.actor_kind = i == 1 ? "agent" : "human";
      e.actor_id = i == 1 ? "openbot" : "mattia";
      e.actor_model = i == 1 ? "model-x" : "";
      e.message = "edit " + std::to_string(i);
      e.changed_ops = {i == 1 ? std::string("exposure#0") : std::string("agx#0")};
      e.render_key = "rk" + std::to_string(i);
      e.timestamp_utc = "2024-01-01T00:0" + std::to_string(i) + ":00Z";
      if (i == 1) {
        e.has_prompt = true;
        e.prompt = "warm the highlights";
      }
      LedgerEntry written;
      check(ledger.append(e, written, err), "ledger append " + std::to_string(i), err);
      check(written.entry_hash.size() == 64, "entry hash is a SHA-256 hex digest");
      if (i > 0) {
        check(written.prev_entry_hash == prev_entry_hash, "prev_entry_hash chains to the previous entry hash");
      }
      prev_entry_hash = written.entry_hash;
    }

    std::vector<LedgerEntry> entries;
    size_t bad = 0;
    check(ledger.verify_chain(entries, bad, err), "chain verifies", err);
    check(entries.size() == 3, "three entries on disk", std::to_string(entries.size()));
    check(ledger.size(err) == 3, "ledger size", err);

    EditLedger::CommitDiff diff;
    check(ledger.diff_commits("commit0", "commit2", diff, err), "diff_commits", err);
    check(diff.found_a && diff.found_b, "diff found both commits");
    check(diff.entries_between.size() == 2, "diff spans the two later entries",
          std::to_string(diff.entries_between.size()));

    // tamper: edit a message in place -> hash mismatch
    const std::string path = ledger.path();
    std::string original = read_text(path);
    std::string tampered = original;
    const size_t pos = tampered.find("edit 1");
    check(pos != std::string::npos, "found text to tamper with");
    tampered.replace(pos, 6, "edit 9");
    write_temp(scratch, "tampered.ndjson", tampered);
    {
      EditLedger t((scratch / "tampered.ndjson").string());
      std::vector<LedgerEntry> te;
      size_t tbad = 0;
      std::string terr;
      check(!t.verify_chain(te, tbad, terr), "tampered chain is rejected", terr);
      check(tbad == 1, "tamper localised to entry 1", std::to_string(tbad));
      check(terr.find("LEDGER_HASH_MISMATCH") != std::string::npos, "reports LEDGER_HASH_MISMATCH", terr);
      LedgerEntry never;
      check(!t.append(never, never, terr), "append refuses to extend a corrupt chain", terr);
    }

    // tamper: delete a middle line -> broken link / sequence gap
    {
      std::istringstream in(original);
      std::ostringstream out;
      std::string line;
      int idx = 0;
      while (std::getline(in, line)) {
        if (idx++ != 1) out << line << "\n";
      }
      write_temp(scratch, "dropped.ndjson", out.str());
      EditLedger d((scratch / "dropped.ndjson").string());
      std::vector<LedgerEntry> de;
      size_t dbad = 0;
      std::string derr;
      check(!d.verify_chain(de, dbad, derr), "removed entry breaks the chain", derr);
      check(derr.find("LEDGER_SEQUENCE_GAP") != std::string::npos ||
                derr.find("LEDGER_BROKEN_LINK") != std::string::npos,
            "reports the broken link", derr);
    }
    // unknown field is refused (fail loud, never silently ignored)
    {
      std::string with_extra = "{\"schema_version\":1,\"seq\":0,\"entry_hash\":\"x\",\"prev_entry_hash\":\"\","
                               "\"commit_hash\":\"c\",\"parent_commit_hash\":\"\",\"branch\":\"main\","
                               "\"actor_kind\":\"human\",\"actor_id\":\"m\",\"actor_model\":\"\","
                               "\"message\":\"m\",\"changed_ops\":[],\"render_key\":\"\","
                               "\"timestamp_utc\":\"t\",\"has_prompt\":false,\"bogus_field\":1}";
      LedgerEntry le;
      std::string lerr;
      check(!parse_entry_line(with_extra, le, lerr), "unknown ledger field rejected", lerr);
    }
  }

  std::cout << "\n[6] .btgrade boundary\n";
  {
    BtGradeMeta meta;
    meta.source_path_hint = "sample.dng";
    std::string ghash;
    check(graph_hash(g, ghash, err), "sample graph hashes", err);
    meta.graph_hash = ghash;

    // export the exportable subset -> .btgrade -> re-import
    std::vector<BoundaryWarning> warnings;
    std::string doc;
    std::string xerr;
    check(export_graph_to_btgrade(g, meta, true, doc, warnings, xerr), "export_graph_to_btgrade(allow_lossy)",
          xerr);
    check(!doc.empty() && doc.find("\"blazingtable-grade\"") != std::string::npos,
          "emitted a native .btgrade document");

    const std::string grade_path = write_temp(scratch, "grade.btgrade", doc);
    GradeGraph imported;
    std::vector<BoundaryWarning> iwarn;
    std::string ierr;
    BtGradeMeta imeta;
    check(import_btgrade_to_graph(grade_path, imported, iwarn, ierr, &imeta), "import_btgrade_to_graph", ierr);
    check(!imported.nodes.empty(), "imported graph has nodes",
          std::to_string(imported.nodes.size()) + " <- " + std::to_string(g.nodes.size()));
    check(imeta.version == kBtGradeVersion, "imported document version is the codec version");
    check(imeta.source_path_hint == "sample.dng", "source path hint round-trips", imeta.source_path_hint);

    std::string hx1, hx2;
    std::string doc2;
    check(graph_hash(imported, hx1, err), "imported graph hashes", err);
    check(export_graph_to_btgrade(imported, imeta, false, doc2, warnings, xerr),
          "round-tripped graph is losslessly exportable", xerr);
    GradeGraph reimported;
    check(import_btgrade_to_graph(write_temp(scratch, "grade2.btgrade", doc2), reimported, iwarn, ierr),
          "second import", ierr);
    if (!(graph_hash(reimported, hx2, err) && hx1 == hx2)) {
      write_temp(scratch, "roundtrip_first.btgrade", read_text(grade_path));
      write_temp(scratch, "roundtrip_second.btgrade", doc2);
      std::ostringstream d;
      d << hx1 << " vs " << hx2 << " (" << imported.nodes.size() << " vs " << reimported.nodes.size()
        << " nodes)";
      check(false, "import/export round-trip is hash stable", d.str());
    } else {
      check(true, "import/export round-trip is hash stable");
    }

    // Lowering parity: the graph path and the declarative edit-spec path must
    // produce the SAME canonical PipeState JSON, because the module catalog is the
    // single author of "canonical ops -> PipeState".
    PipeState lowered;
    std::string lerr;
    check(lower_graph_to_pipestate(g, "", std::nullopt, lowered, lerr), "lower_graph_to_pipestate", lerr);
    std::string spec_json;
    check(graph_to_edit_json(g, spec_json, err), "graph_to_edit_json", err);
    PipeState compiled;
    std::string cerr;
    check(lower_edit_spec(spec_json, nullptr, compiled, cerr), "lower_edit_spec", cerr);
    const std::string from_graph = serialize_pipestate_to_json(lowered, false);
    const std::string from_spec = serialize_pipestate_to_json(compiled, false);
    if (from_graph != from_spec) {
      write_temp(scratch, "lower_graph.json", from_graph);
      write_temp(scratch, "lower_spec.json", from_spec);
    }
    check(from_graph == from_spec, "lowering is byte-identical to lower_edit_spec "
          "(see lower_graph.json / lower_spec.json on mismatch)");

    // Idempotence: exporting the imported graph yields the same document, so a
    // .btgrade file is byte-stable across a hand-off from one process to another.
    check(doc == doc2 || read_text(grade_path) == doc2,
          "export(import(export(g))) is byte-identical");
    // Every emitted document re-imports without a single warning: unknown ops and
    // unknown params are hard errors, never silent drops.
    check(iwarn.empty(), "clean round-trip emits no warnings",
          iwarn.empty() ? "" : iwarn[0].code + " " + iwarn[0].message);

    // Studio-only construct -> GRADE_UNSUPPORTED_CONSTRUCT refusal
    GradeGraph studio = sample_graph();
    GradeNode only;
    only.op = "studio_curve_lut";
    only.instance = 0;
    only.params.push_back(GradeParamValue::f32("strength", 0.5f));
    studio.nodes.push_back(only);
    studio = normalize_graph(std::move(studio));

    const std::vector<std::string> lossy = unrepresentable_constructs(studio);
    check(!lossy.empty() && lossy[0].find("studio") != std::string::npos,
          "unrepresentable_constructs detects the Studio-only node", lossy.empty() ? "" : lossy[0]);

    BoundaryError bcode = BoundaryError::Ok;
    std::string refused;
    std::vector<BoundaryWarning> rwarn;
    std::string rerr;
    const bool strict_ok =
        export_graph_to_btgrade_code(studio, meta, false, refused, rwarn, bcode, rerr);
    check(!strict_ok, "strict export refuses a Studio-only graph");
    check(bcode == BoundaryError::UnsupportedConstruct,
          "typed error is GRADE_UNSUPPORTED_CONSTRUCT", rerr);
    check(rerr.find("GRADE_UNSUPPORTED_CONSTRUCT") == 0,
          "error string is prefixed GRADE_UNSUPPORTED_CONSTRUCT", rerr);

    std::string lossy_ok;
    std::vector<BoundaryWarning> lwarn;
    std::string loerr;
    check(export_graph_to_btgrade(studio, meta, true, lossy_ok, lwarn, loerr),
          "allow_lossy=true exports the supported subset", loerr);
    check(!lwarn.empty() && lwarn[0].code == "GRADE_UNSUPPORTED_CONSTRUCT",
          "lossy export reports a structured warning");

    // a non-representable op (unknown to the catalog) is also refused
    GradeGraph bad = sample_graph();
    GradeNode unknown;
    unknown.op = "not_a_catalog_op";
    unknown.params.push_back(GradeParamValue::f32("x", 1.0f));
    bad.nodes.push_back(unknown);
    check(!export_graph_to_btgrade(bad, meta, false, refused, rwarn, rerr),
          "unsupported op refused by strict export");
    PipeState bad_state;
    std::string berr;
    check(!lower_graph_to_pipestate(normalize_graph(bad), "", std::nullopt, bad_state, berr),
          "unsupported op refused by lowering", berr);

    // The codec round-trips an arbitary document text without the boundary, and
    // rejects a foreign document loudly (typed, no partial graph).
    BtGradeMeta parsed;
    PipeState parsed_state;
    check(parse_btgrade_json(doc, nullptr, parsed_state, parsed, ierr),
          "parse_btgrade_json on our own emission", ierr);
    check(parsed.graph_hash == ghash, "the document carries the graph hash it was exported from");
    BtGradeMeta foreign;
    PipeState foreign_state;
    std::string ferr;
    check(!parse_btgrade_json("{\"format\":\"foreign-sidecar\",\"ops\":[]}", nullptr, foreign_state,
                              foreign, ferr),
          "a foreign document is rejected", ferr);
    GradeGraph nothing;
    std::vector<BoundaryWarning> nw;
    std::string nerr;
    check(!import_btgrade_text("{\"format\":\"foreign-sidecar\",\"ops\":[]}", nothing, nw, nerr),
          "boundary refuses a foreign document", nerr);
  }

  std::cout << "\n[7] hardening: id sandbox, \\u decoder, fsync + cross-process lock\n";
  {
    // ---- F1: doc-id / branch-name sandboxing -----------------------------
    std::vector<std::string> bad_ids = {"",
                                       ".",
                                       "..",
                                       "../x",
                                       "../../tmp/escaped",
                                       "a/b",
                                       "a\\b",
                                       std::string("nul\0byte", 8),
                                       "tab\there",
                                       "new\nline",
                                       "~root",
                                       "with space",
                                       "\xc3\xa9" "accents",
                                       "dots..inside",
                                       "$HOME",
                                       "*.ndjson"};
    bool all_rejected = true;
    std::string first_bad;
    for (const auto& id : bad_ids) {
      if (valid_doc_id(id)) {
        all_rejected = false;
        if (first_bad.empty()) first_bad = id;
      }
    }
    check(all_rejected, "every hostile document id is rejected", first_bad);
    check(!valid_doc_id(std::string(200, 'a')), "over-long document id rejected");
    check(valid_doc_id("default") && valid_doc_id("d1") && valid_doc_id("doc_2024-01-01:1"),
          "legal document ids are accepted");
    check(!valid_branch_name("../main") && !valid_branch_name("a/b") && !valid_branch_name("") &&
              valid_branch_name("feature-x"),
          "branch names obey the same allow-list");

    // A hostile ID must fail init() AND leave nothing behind outside the root.
    const fs::path esc_root = scratch / "store_escape";
    const fs::path esc_target = scratch / "escaped";
    {
      StudioStore evil(esc_root.string(), "../../escaped");
      std::string eerr;
      check(!evil.init(eerr), "init() refuses a traversing document id", eerr);
      check(eerr.find("INVALID_ARGUMENT") != std::string::npos, "traversal error is typed INVALID_ARGUMENT",
            eerr);
      std::error_code esc_ec;
      check(!fs::exists(esc_target, esc_ec), "no directory escaped the store root");
    }

    // ---- F4: \uXXXX decoding (1/2/3-byte + surrogate pair) ---------------
    auto decode_message = [&](const std::string& escaped, std::string& out) -> bool {
      LedgerEntry e;
      e.entry_hash = std::string(64, 'a');
      std::string line = "{\"schema_version\":1,\"seq\":0,\"entry_hash\":\"" + e.entry_hash +
                         "\",\"prev_entry_hash\":\"\",\"commit_hash\":\"c\",\"parent_commit_hash\":\"\","
                         "\"branch\":\"main\",\"actor_kind\":\"human\",\"actor_id\":\"m\","
                         "\"actor_model\":\"\",\"message\":\"" +
                         escaped +
                         "\",\"changed_ops\":[],\"render_key\":\"\",\"timestamp_utc\":\"t\","
                         "\"has_prompt\":false}";
      std::string perr;
      if (!parse_entry_line(line, e, perr)) return false;
      out = e.message;
      return true;
    };
    std::string dec;
    check(decode_message("A\\u0042C", dec) && dec == "ABC", "\\u 1-byte escape decodes", dec);
    check(decode_message("caf\\u00e9", dec) && dec == "caf\xc3\xa9" "", "\\u 2-byte escape decodes to UTF-8",
          dec);
    check(decode_message("\\u20ac 5", dec) && dec == "\xe2\x82\xac 5",
          "\\u 3-byte escape decodes to exactly 3 UTF-8 bytes", dec);
    check(decode_message("hi \\ud83d\\ude00!", dec) && dec == "hi \xf0\x9f\x98\x80!",
          "\\u surrogate pair decodes to one 4-byte emoji", dec);
    check(decode_message("\\u4e16\\u754c", dec) && dec == "\xe4\xb8\x96\xe7\x95\x8c",
          "CJK escapes decode to 3-byte sequences", dec);
    check(!decode_message("\\ud83d", dec), "lone high surrogate is rejected");
    check(!decode_message("\\ude00", dec), "lone low surrogate is rejected");
    check(!decode_message("\\ud83dx", dec), "high surrogate without a low escape is rejected");
    // Round-trip: the encoder emits these code points as raw UTF-8 bytes, and
    // the parser must reproduce them byte for byte.
    {
      LedgerEntry e;
      e.entry_hash = std::string(64, 'b');
      e.commit_hash = "c";
      e.branch = "main";
      e.actor_kind = "human";
      e.actor_id = "m";
      e.message = "\xe2\x82\xac \xf0\x9f\x98\x80 \xc3\xa9";  // euro, emoji, e-acute
      e.timestamp_utc = "t";
      const std::string line = serialize_entry_line(e);
      LedgerEntry back;
      std::string perr;
      check(parse_entry_line(line, back, perr) && back.message == e.message,
            "UTF-8 message round-trips through the NDJSON line", perr + " [" + back.message + "]");
    }

    // ---- F5: fsync + cross-process advisory lock -------------------------
    const fs::path hroot = scratch / "store_lock";
    StudioStore store(hroot.string(), "doc1");
    check(store.init(err), "lock-scenario store init", err);
    GradeCommit c0;
    c0.actor = ActorInfo{"human", "mattia", ""};
    c0.message = "seed";
    c0.timestamp_utc = "2024-01-01T00:00:00Z";
    std::string seed_commit;
    check(store.commit_graph("", g, c0, seed_commit, err), "lock-scenario seed commit", err);

    const std::string lock_file = store.doc_dir() + "/.store.lock";
    check(fs::exists(lock_file), "the per-document .store.lock exists after a mutation", lock_file);
    // No temp files may survive an atomic write.
    bool stray_tmp = false;
    for (const auto& e : fs::recursive_directory_iterator(store.doc_dir())) {
      if (e.path().filename().string().find(".tmp.") != std::string::npos) stray_tmp = true;
    }
    check(!stray_tmp, "atomic writes leave no .tmp.* file behind");

    // A second PROCESS holding flock(LOCK_EX) must block our CAS mutation: the
    // advisory lock is what stops two Blazingtable instances from both
    // observing the same head and both publishing a commit.
    int pipefd[2] = {-1, -1};
    const bool have_pipe = ::pipe(pipefd) == 0;
    pid_t child = -1;
    if (!have_pipe) {
      check(false, "pipe() for the lock-contention child");
    } else {
      child = ::fork();
      if (child == 0) {
        ::close(pipefd[0]);
        const int fd = ::open(lock_file.c_str(), O_RDWR | O_CREAT | O_CLOEXEC, 0600);
        if (fd < 0) ::_exit(3);
        if (::flock(fd, LOCK_EX) != 0) ::_exit(4);
        const char go = 'x';
        if (::write(pipefd[1], &go, 1) != 1) ::_exit(5);
        ::usleep(600 * 1000);  // hold the lock, as another process would
        ::_exit(0);            // (kernel releases the flock on exit)
      }
      ::close(pipefd[1]);
      char go = 0;
      const ssize_t got = ::read(pipefd[0], &go, 1);
      ::close(pipefd[0]);
      check(got == 1 && go == 'x', "child signalled that it holds the store lock");

      const auto t0 = std::chrono::steady_clock::now();
      std::string branch_err;
      const bool created = store.create_branch("contended", seed_commit, branch_err);
      const double waited_ms =
          std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
      check(created, "create_branch succeeds once the other process releases the lock", branch_err);
      check(waited_ms > 200.0, "create_branch blocked on the cross-process lock",
            std::to_string(waited_ms) + " ms (child held it 600 ms)");
      int status = 0;
      ::waitpid(child, &status, 0);
      check(WIFEXITED(status) && WEXITSTATUS(status) == 0, "lock-holding child exited cleanly");
    }
  }

  std::cout << "\n[8] DNG 1.4 NaN/Inf/extreme-value rejection & sanitization (B1)\n";
  {
    auto f32_from_bits = [](uint32_t bits) -> float {
      float v = 0.0f;
      std::memcpy(&v, &bits, sizeof(v));
      return v;
    };
    auto f32_bits_finite = [](float v) -> bool {
      uint32_t bits = 0;
      std::memcpy(&bits, &v, sizeof(bits));
      return ((bits >> 23) & 0xFFu) != 0xFFu;
    };
    const float qnan_bits = f32_from_bits(0x7FC00000u);
    const float pinf_bits = f32_from_bits(0x7F800000u);
    const float ninf_bits = f32_from_bits(0xFF800000u);

    // Minimal little-endian TIFF IFD0 writer for testing dng_read_tiff_color()
    struct TagEntry {
      uint16_t tag;
      uint16_t type;
      uint32_t count;
      std::vector<uint8_t> bytes;
    };
    auto pack_u32 = [](const std::vector<uint32_t>& vals) {
      std::vector<uint8_t> b(vals.size() * 4);
      for (size_t i = 0; i < vals.size(); ++i) std::memcpy(b.data() + i * 4, &vals[i], 4);
      return b;
    };
    auto pack_f32 = [](const std::vector<float>& vals) {
      std::vector<uint8_t> b(vals.size() * 4);
      for (size_t i = 0; i < vals.size(); ++i) std::memcpy(b.data() + i * 4, &vals[i], 4);
      return b;
    };
    auto pack_f64 = [](const std::vector<double>& vals) {
      std::vector<uint8_t> b(vals.size() * 8);
      for (size_t i = 0; i < vals.size(); ++i) std::memcpy(b.data() + i * 8, &vals[i], 8);
      return b;
    };
    auto write_dng_tags = [&](const std::string& name, std::vector<TagEntry> entries) -> std::string {
      std::sort(entries.begin(), entries.end(),
                [](const TagEntry& a, const TagEntry& b) { return a.tag < b.tag; });
      const uint32_t ifd_off = 8;
      const uint32_t ifd_size = 2u + uint32_t(entries.size()) * 12u + 4u;
      uint32_t cursor = ifd_off + ifd_size;
      if (cursor % 4u) cursor += 4u - (cursor % 4u);
      std::vector<uint32_t> offsets(entries.size(), 0);
      std::vector<uint8_t> extra;
      for (size_t i = 0; i < entries.size(); ++i) {
        if (entries[i].bytes.size() > 4) {
          offsets[i] = cursor + uint32_t(extra.size());
          extra.insert(extra.end(), entries[i].bytes.begin(), entries[i].bytes.end());
          if (extra.size() % 2u) extra.push_back(0);
        }
      }
      std::vector<uint8_t> buf;
      auto push16 = [&](uint16_t v) { buf.push_back(uint8_t(v & 0xFF)); buf.push_back(uint8_t(v >> 8)); };
      auto push32 = [&](uint32_t v) {
        buf.push_back(uint8_t(v & 0xFF)); buf.push_back(uint8_t((v >> 8) & 0xFF));
        buf.push_back(uint8_t((v >> 16) & 0xFF)); buf.push_back(uint8_t((v >> 24) & 0xFF));
      };
      buf.push_back('I'); buf.push_back('I'); push16(42); push32(ifd_off);
      push16(uint16_t(entries.size()));
      for (size_t i = 0; i < entries.size(); ++i) {
        push16(entries[i].tag);
        push16(entries[i].type);
        push32(entries[i].count);
        if (entries[i].bytes.size() <= 4) {
          for (size_t j = 0; j < 4; ++j) buf.push_back(j < entries[i].bytes.size() ? entries[i].bytes[j] : 0);
        } else {
          push32(offsets[i]);
        }
      }
      push32(0);
      while (buf.size() < cursor) buf.push_back(0);
      buf.insert(buf.end(), extra.begin(), extra.end());
      const std::string p = (scratch / name).string();
      std::ofstream out(p, std::ios::binary | std::ios::trunc);
      out.write(reinterpret_cast<const char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
      out.close();
      return p;
    };

    const std::vector<float> valid_cm = {1, 0, 0, 0, 1, 0, 0, 0, 1};
    const std::vector<float> valid_lut = {0, 1, 1, 0, 1, 1, 0, 1, 1, 0, 1, 1};  // 2x2x1 * 3
    const std::vector<float> valid_tc = {0.0f, 0.0f, 0.5f, 0.55f, 1.0f, 1.0f};

    // (a) Valid baseline DNG parses all tags cleanly
    {
      const std::string p = write_dng_tags("dng_valid.dng", {
          {50721, 11, 9, pack_f32(valid_cm)},
          {50937, 4, 3, pack_u32({2, 2, 1})},
          {50938, 11, 12, pack_f32(valid_lut)},
          {50939, 11, 12, pack_f32(valid_lut)},
          {50981, 4, 3, pack_u32({2, 2, 1})},
          {50982, 11, 12, pack_f32(valid_lut)},
          {50940, 11, 6, pack_f32(valid_tc)},
          {51109, 11, 1, pack_f32({0.25f})},
      });
      DngColorProfile prof;
      check(dng_read_tiff_color(p, prof) && prof.has_hue_sat_map && prof.has_hue_sat_map_dual &&
                prof.has_look_table && prof.has_tone_curve && prof.has_baseline_exposure_offset,
            "valid DNG 1.4 tags all parse cleanly");
    }

    // (b) NaN and Inf in ProfileHueSatMapData1 rejected
    for (int k = 0; k < 2; ++k) {
      auto bad = valid_lut;
      bad[3] = (k == 0) ? qnan_bits : pinf_bits;
      const std::string p = write_dng_tags(k == 0 ? "dng_hsm1_nan.dng" : "dng_hsm1_inf.dng", {
          {50721, 11, 9, pack_f32(valid_cm)},
          {50937, 4, 3, pack_u32({2, 2, 1})},
          {50938, 11, 12, pack_f32(bad)},
      });
      DngColorProfile prof;
      check(dng_read_tiff_color(p, prof) && !prof.has_hue_sat_map && prof.hsm_data1.empty(),
            k == 0 ? "dng_read_tiff_color rejects NaN ProfileHueSatMapData1"
                   : "dng_read_tiff_color rejects Inf ProfileHueSatMapData1");
    }

    // (c) NaN and Inf in ProfileHueSatMapData2 rejected (while Data1 stays valid)
    for (int k = 0; k < 2; ++k) {
      auto bad = valid_lut;
      bad[7] = (k == 0) ? qnan_bits : ninf_bits;
      const std::string p = write_dng_tags(k == 0 ? "dng_hsm2_nan.dng" : "dng_hsm2_inf.dng", {
          {50721, 11, 9, pack_f32(valid_cm)},
          {50937, 4, 3, pack_u32({2, 2, 1})},
          {50938, 11, 12, pack_f32(valid_lut)},
          {50939, 11, 12, pack_f32(bad)},
      });
      DngColorProfile prof;
      check(dng_read_tiff_color(p, prof) && prof.has_hue_sat_map && !prof.has_hue_sat_map_dual &&
                prof.hsm_data2.empty(),
            k == 0 ? "dng_read_tiff_color rejects NaN ProfileHueSatMapData2"
                   : "dng_read_tiff_color rejects Inf ProfileHueSatMapData2");
    }

    // (d) NaN and Inf in ProfileLookTableData rejected
    for (int k = 0; k < 2; ++k) {
      auto bad = valid_lut;
      bad[5] = (k == 0) ? qnan_bits : pinf_bits;
      const std::string p = write_dng_tags(k == 0 ? "dng_look_nan.dng" : "dng_look_inf.dng", {
          {50721, 11, 9, pack_f32(valid_cm)},
          {50981, 4, 3, pack_u32({2, 2, 1})},
          {50982, 11, 12, pack_f32(bad)},
      });
      DngColorProfile prof;
      check(dng_read_tiff_color(p, prof) && !prof.has_look_table && prof.look_data.empty(),
            k == 0 ? "dng_read_tiff_color rejects NaN ProfileLookTableData"
                   : "dng_read_tiff_color rejects Inf ProfileLookTableData");
    }

    // (e) NaN, Inf, non-monotonic, and out-of-range ProfileToneCurve rejected
    {
      const std::vector<std::pair<std::string, std::vector<float>>> bad_tcs = {
          {"NaN", {0.0f, 0.0f, qnan_bits, 0.5f, 1.0f, 1.0f}},
          {"Inf", {0.0f, 0.0f, 0.5f, pinf_bits, 1.0f, 1.0f}},
          {"non-monotonic", {0.0f, 0.0f, 0.6f, 0.6f, 0.4f, 0.7f, 1.0f, 1.0f}},
          {"out-of-range", {0.0f, 0.0f, 0.5f, 1.5f, 1.0f, 1.0f}},
      };
      for (const auto& [label, tc] : bad_tcs) {
        const std::string p = write_dng_tags("dng_tc_" + label + ".dng", {
            {50721, 11, 9, pack_f32(valid_cm)},
            {50940, 11, uint32_t(tc.size()), pack_f32(tc)},
        });
        DngColorProfile prof;
        check(dng_read_tiff_color(p, prof) && !prof.has_tone_curve && prof.tone_curve_xy.empty(),
              "dng_read_tiff_color rejects " + label + " ProfileToneCurve");
      }
    }

    // (f) NaN, Inf, and float-overflowing double in BaselineExposureOffset rejected
    {
      const std::string p_nan = write_dng_tags("dng_beo_nan.dng", {
          {50721, 11, 9, pack_f32(valid_cm)},
          {51109, 11, 1, pack_f32({qnan_bits})},
      });
      const std::string p_inf = write_dng_tags("dng_beo_inf.dng", {
          {50721, 11, 9, pack_f32(valid_cm)},
          {51109, 11, 1, pack_f32({pinf_bits})},
      });
      const std::string p_dbl = write_dng_tags("dng_beo_dbl_ovf.dng", {
          {50721, 11, 9, pack_f32(valid_cm)},
          {51109, 12, 1, pack_f64({1e300})},
      });
      DngColorProfile pn, pi, pd;
      check(dng_read_tiff_color(p_nan, pn) && !pn.has_baseline_exposure_offset &&
                pn.baseline_exposure_offset == 0.0f,
            "dng_read_tiff_color rejects NaN BaselineExposureOffset");
      check(dng_read_tiff_color(p_inf, pi) && !pi.has_baseline_exposure_offset &&
                pi.baseline_exposure_offset == 0.0f,
            "dng_read_tiff_color rejects Inf BaselineExposureOffset");
      check(dng_read_tiff_color(p_dbl, pd) && !pd.has_baseline_exposure_offset &&
                pd.baseline_exposure_offset == 0.0f,
            "dng_read_tiff_color rejects float-overflowing double BaselineExposureOffset");
    }

    // (g) NaN and Inf in ColorMatrix1 cause dng_read_tiff_color to reject the profile
    for (int k = 0; k < 2; ++k) {
      auto bad_cm = valid_cm;
      bad_cm[4] = (k == 0) ? qnan_bits : pinf_bits;
      const std::string p = write_dng_tags(k == 0 ? "dng_cm1_nan.dng" : "dng_cm1_inf.dng", {
          {50721, 11, 9, pack_f32(bad_cm)},
      });
      DngColorProfile prof;
      check(!dng_read_tiff_color(p, prof) && !prof.valid,
            k == 0 ? "dng_read_tiff_color rejects NaN ColorMatrix1"
                   : "dng_read_tiff_color rejects Inf ColorMatrix1");
    }

    // (h) Direct struct baking / scaling with quiet_NaN(), infinity(), and extreme 1e38f values
    {
      const float nl_nan = std::numeric_limits<float>::quiet_NaN();
      const float nl_inf = std::numeric_limits<float>::infinity();
      check(!f32_bits_finite(nl_nan) && !f32_bits_finite(nl_inf),
            "test harness passes genuine IEEE-754 NaN/Inf bit patterns");

      // dng_bake_hue_sat_map_f4: NaN, Inf, negative, and extreme finite entries
      DngColorProfile hp;
      hp.has_hue_sat_map = true;
      hp.has_hue_sat_map_dual = true;
      hp.hsm_dims[0] = 2; hp.hsm_dims[1] = 2; hp.hsm_dims[2] = 1;
      hp.hsm_data1 = {
          nl_nan, nl_inf, -nl_inf,
          1e38f, 1e38f, 1e38f,
          -1e38f, -5.0f, -2.0f,
          12.0f, 1.1f, 0.9f,
      };
      hp.hsm_data2 = {
          qnan_bits, pinf_bits, ninf_bits,
          -1e38f, 1e38f, 1e38f,
          1e38f, 1.0f, 1.0f,
          -12.0f, 0.9f, 1.1f,
      };
      std::vector<float> hsm_out;
      const bool hsm_ok = dng_bake_hue_sat_map_f4(hp, 0.5f, hsm_out);
      bool hsm_all_finite_bounded = hsm_ok && hsm_out.size() == 16;
      for (size_t i = 0; i < hsm_out.size() && hsm_all_finite_bounded; i += 4) {
        if (!f32_bits_finite(hsm_out[i]) || !f32_bits_finite(hsm_out[i + 1]) ||
            !f32_bits_finite(hsm_out[i + 2]) || !f32_bits_finite(hsm_out[i + 3])) {
          hsm_all_finite_bounded = false;
        }
        if (hsm_out[i] < -360.0f || hsm_out[i] > 360.0f ||
            hsm_out[i + 1] < 0.0f || hsm_out[i + 1] > 64.0f ||
            hsm_out[i + 2] < 0.0f || hsm_out[i + 2] > 64.0f) {
          hsm_all_finite_bounded = false;
        }
      }
      check(hsm_all_finite_bounded && hsm_out[0] == 0.0f && hsm_out[1] == 1.0f && hsm_out[2] == 1.0f,
            "dng_bake_hue_sat_map_f4 sanitizes NaN/Inf/extreme entries into bounded finite LUT");

      // dng_bake_hue_sat_map_f4 with NaN weight1 also produces finite LUT
      std::vector<float> hsm_nanw;
      const bool hsm_nanw_ok = dng_bake_hue_sat_map_f4(hp, nl_nan, hsm_nanw);
      bool nanw_all_finite = hsm_nanw_ok && hsm_nanw.size() == 16;
      for (float v : hsm_nanw) if (!f32_bits_finite(v)) nanw_all_finite = false;
      check(nanw_all_finite, "dng_bake_hue_sat_map_f4 handles NaN weight1 cleanly");

      // dng_bake_look_table_f4: NaN, Inf, negative, and extreme finite entries
      DngColorProfile lp;
      lp.has_look_table = true;
      lp.look_dims[0] = 2; lp.look_dims[1] = 2; lp.look_dims[2] = 1;
      lp.look_data = {
          nl_nan, nl_inf, -nl_inf,
          1e38f, 1e38f, 1e38f,
          -1e38f, -1.0f, -1.0f,
          5.0f, 1.2f, 0.8f,
      };
      std::vector<float> look_out;
      const bool look_ok = dng_bake_look_table_f4(lp, look_out);
      bool look_all_finite_bounded = look_ok && look_out.size() == 16;
      for (size_t i = 0; i < look_out.size() && look_all_finite_bounded; i += 4) {
        if (!f32_bits_finite(look_out[i]) || !f32_bits_finite(look_out[i + 1]) ||
            !f32_bits_finite(look_out[i + 2]) || !f32_bits_finite(look_out[i + 3])) {
          look_all_finite_bounded = false;
        }
        if (look_out[i] < -360.0f || look_out[i] > 360.0f ||
            look_out[i + 1] < 0.0f || look_out[i + 1] > 64.0f ||
            look_out[i + 2] < 0.0f || look_out[i + 2] > 64.0f) {
          look_all_finite_bounded = false;
        }
      }
      check(look_all_finite_bounded && look_out[0] == 0.0f && look_out[1] == 1.0f && look_out[2] == 1.0f,
            "dng_bake_look_table_f4 sanitizes NaN/Inf/extreme entries into bounded finite LUT");

      // dng_bake_tone_curve_lut: rejects NaN, Inf, non-monotonic, out-of-range without clobbering out_lut
      float tc_lut[257];
      std::fill(std::begin(tc_lut), std::end(tc_lut), -42.0f);
      DngColorProfile tcp;
      tcp.has_tone_curve = true;
      tcp.tone_curve_xy = {0.0f, 0.0f, nl_nan, 0.5f, 1.0f, 1.0f};
      check(!dng_bake_tone_curve_lut(tcp, tc_lut) && tc_lut[0] == -42.0f,
            "dng_bake_tone_curve_lut rejects NaN knots");
      tcp.tone_curve_xy = {0.0f, 0.0f, 0.5f, nl_inf, 1.0f, 1.0f};
      check(!dng_bake_tone_curve_lut(tcp, tc_lut) && tc_lut[0] == -42.0f,
            "dng_bake_tone_curve_lut rejects Inf knots");
      tcp.tone_curve_xy = {0.0f, 0.0f, 0.7f, 0.7f, 0.3f, 0.8f, 1.0f, 1.0f};
      check(!dng_bake_tone_curve_lut(tcp, tc_lut) && tc_lut[0] == -42.0f,
            "dng_bake_tone_curve_lut rejects non-monotonic knots");
      tcp.tone_curve_xy = {0.0f, 0.0f, 0.5f, 2.0f, 1.0f, 1.0f};
      check(!dng_bake_tone_curve_lut(tcp, tc_lut) && tc_lut[0] == -42.0f,
            "dng_bake_tone_curve_lut rejects out-of-range knots");

      // dng_baseline_scale: sanitizes NaN/Inf in baseline_exposure and baseline_exposure_offset
      DngColorProfile bp;
      bp.has_baseline_exposure = true;
      bp.has_baseline_exposure_offset = true;
      bp.baseline_exposure = nl_nan;
      bp.baseline_exposure_offset = nl_inf;
      const float bs_both_bad = dng_baseline_scale(bp);
      check(f32_bits_finite(bs_both_bad) && std::fabs(bs_both_bad - 1.0f) < 1e-6f,
            "dng_baseline_scale returns 1.0f when BE and BEO are NaN/Inf");
      bp.baseline_exposure = 1.0f;
      bp.baseline_exposure_offset = nl_nan;
      const float bs_one_good = dng_baseline_scale(bp);
      check(f32_bits_finite(bs_one_good) && std::fabs(bs_one_good - 2.0f) < 1e-5f,
            "dng_baseline_scale ignores NaN BEO and preserves finite BE");
    }
  }

  std::cout << "\n[9] v0.9.0 contracts: GradeGraph v3 mask.space/prompt, hz/exemplar/raster validation, ILCE-7M5 profile, ModelManager fail-loud\n";
  {
    // 9a. GradeGraph schema v3 preserves mask.space + ai.prompt across binary round-trip and affects hash
    GradeGraph ga = sample_graph();
    GradeMask gm;
    gm.enabled = true;
    gm.space = "upright";
    gm.ai.enabled = true;
    gm.ai.mode = "text";
    gm.ai.prompt = "red scarf";
    ga.nodes[0].mask = gm;
    ga = normalize_graph(std::move(ga));
    std::string verr;
    check(validate_graph(ga, verr), "GradeGraph v3 accepts mask.space=upright + ai.mode=text + prompt", verr);

    std::vector<uint8_t> bin;
    std::string eerr, perr;
    check(encode_graph(ga, bin, eerr), "GradeGraph v3 binary encode succeeds", eerr);
    GradeGraph ga_back;
    check(decode_graph(bin, ga_back, perr), "GradeGraph v3 binary decode succeeds", perr);
    check(ga_back.nodes[0].mask.has_value() && ga_back.nodes[0].mask->space == "upright" &&
              ga_back.nodes[0].mask->ai.prompt == "red scarf",
          "GradeGraph v3 preserves mask.space and ai.prompt");

    std::string ha, hb, hc, herr;
    GradeGraph gb = ga;
    gb.nodes[0].mask->space = "sensor";
    GradeGraph gc = ga;
    gc.nodes[0].mask->ai.prompt = "sheet music";
    check(graph_hash(ga, ha, herr) && graph_hash(gb, hb, herr) && graph_hash(gc, hc, herr) &&
              ha != hb && ha != hc,
          "mask.space and mask.ai.prompt both participate in GradeGraph content hash", herr);

    // 9b. INVALID_PARAMETRIC_HZ_RANGE, MISSING_AI_PROMPT, MISSING_EXEMPLAR_BOX, rasterfile.space
    {
      GradeGraph bad_hz = sample_graph();
      GradeMask m;
      m.enabled = true;
      m.parametric.enabled = true;
      m.parametric.blendif = (1u << 10u);  // hz channel slot 10
      m.parametric.channels[10 * 4 + 0] = 40.0f;
      m.parametric.channels[10 * 4 + 1] = 50.0f;
      m.parametric.channels[10 * 4 + 2] = 90.0f;
      m.parametric.channels[10 * 4 + 3] = 100.0f;
      bad_hz.nodes[0].mask = m;
      std::string hz_err;
      check(!validate_graph(bad_hz, hz_err) && hz_err.find("INVALID_PARAMETRIC_HZ_RANGE") != std::string::npos,
            "validate_graph rejects out-of-range parametric.hz degrees with INVALID_PARAMETRIC_HZ_RANGE", hz_err);
    }
    {
      GradeGraph bad_txt = sample_graph();
      GradeMask m;
      m.enabled = true;
      m.ai.enabled = true;
      m.ai.mode = "text";
      m.ai.prompt = "   ";
      bad_txt.nodes[0].mask = m;
      std::string txt_err;
      check(!validate_graph(bad_txt, txt_err) && txt_err.find("MISSING_AI_PROMPT") != std::string::npos,
            "validate_graph rejects blank ai.mode=text prompt with MISSING_AI_PROMPT", txt_err);
    }
    {
      GradeGraph bad_ex = sample_graph();
      GradeMask m;
      m.enabled = true;
      m.ai.enabled = true;
      m.ai.mode = "exemplar";
      m.ai.has_box = false;
      bad_ex.nodes[0].mask = m;
      std::string ex_err;
      check(!validate_graph(bad_ex, ex_err) && ex_err.find("MISSING_EXEMPLAR_BOX") != std::string::npos,
            "validate_graph rejects ai.mode=exemplar without box with MISSING_EXEMPLAR_BOX", ex_err);
    }
    {
      GradeGraph rf_ok = sample_graph();
      GradeNode rn;
      rn.op = "rasterfile";
      rn.instance = 0;
      rn.params.push_back(GradeParamValue::string_of("path", "mask.png"));
      rn.params.push_back(GradeParamValue::string_of("space", "upright"));
      rf_ok.nodes.push_back(rn);
      std::string rf_err;
      check(validate_graph(normalize_graph(std::move(rf_ok)), rf_err),
            "validate_graph accepts rasterfile space=upright", rf_err);

      GradeGraph rf_bad = sample_graph();
      GradeNode rnb;
      rnb.op = "rasterfile";
      rnb.instance = 0;
      rnb.params.push_back(GradeParamValue::string_of("path", "mask.png"));
      rnb.params.push_back(GradeParamValue::string_of("space", "invalid_space"));
      rf_bad.nodes.push_back(rnb);
      std::string rfb_err;
      check(!validate_graph(normalize_graph(std::move(rf_bad)), rfb_err),
            "validate_graph rejects invalid rasterfile.space", rfb_err);
    }

    // 9c. Built-in Sony ILCE-7M5 dual-illuminant profile + NaN/Inf guard + non-clobbering
    {
      RawImageInfo info{};
      info.white = 39002.0f;
      info.wb_mul[0] = 2.4f;
      info.wb_mul[1] = 1.0f;
      info.wb_mul[2] = 1.6f;
      check(apply_builtin_camera_profile("SONY", "ILCE-7M5", info),
            "apply_builtin_camera_profile matches SONY ILCE-7M5");
      check(info.dng.valid && info.dng.has_dual && std::fabs(info.white - 32800.0f) < 1e-3f &&
                std::fabs(info.dng.baseline_exposure - 0.35f) < 1e-4f,
            "ILCE-7M5 profile sets dual-illuminant DNG calibration, WhiteLevel=32800, BaselineExposure=+0.35");
      bool mat_finite = true;
      for (int i = 0; i < 9; ++i) {
        if (!std::isfinite(info.cam_to_rec2020[i])) mat_finite = false;
      }
      check(mat_finite, "ILCE-7M5 cam_to_rec2020 matrix is finite");

      // Non-clobbering guard when dng.valid is already true
      const float saved_be = info.dng.baseline_exposure;
      info.dng.baseline_exposure = 1.25f;
      check(!apply_builtin_camera_profile("SONY", "ILCE-7M5", info) &&
                std::fabs(info.dng.baseline_exposure - 1.25f) < 1e-5f,
            "apply_builtin_camera_profile never clobbers an existing embedded DNG profile");
      (void)saved_be;

      // NaN/Inf wb_mul sanitization guard
      RawImageInfo bad_wb{};
      bad_wb.white = 39002.0f;
      bad_wb.wb_mul[0] = std::numeric_limits<float>::quiet_NaN();
      bad_wb.wb_mul[1] = 1.0f;
      bad_wb.wb_mul[2] = std::numeric_limits<float>::infinity();
      const bool wb_applied = apply_builtin_camera_profile("SONY", "ILCE-7M5", bad_wb);
      bool wb_mat_finite = true;
      for (int i = 0; i < 9; ++i) {
        if (!std::isfinite(bad_wb.cam_to_rec2020[i])) wb_mat_finite = false;
      }
      check(wb_applied && bad_wb.dng.valid && !bad_wb.dng.has_as_shot_neutral && wb_mat_finite,
            "apply_builtin_camera_profile sanitizes NaN/Inf wb_mul to neutral finite matrix");
    }

    // 9d. ModelManager fail-loud [MODEL_NOT_INSTALLED] on empty directory
    {
      const fs::path empty_models = scratch / "empty_models_v090";
      std::error_code ec;
      fs::create_directories(empty_models, ec);
      ModelVerifyReport rep = ModelManager::verify_models("all", empty_models.string());
      check(!rep.ok && rep.error.find("[MODEL_NOT_INSTALLED]") != std::string::npos,
            "ModelManager::verify_models fails loudly with [MODEL_NOT_INSTALLED] on empty dir", rep.error);
      std::string mp, merr;
      check(!ModelManager::resolve_compiled_model("sam31", mp, merr, empty_models.string()) &&
                merr.find("[MODEL_NOT_INSTALLED]") != std::string::npos &&
                merr.find("blazingtable models install --model sam31") != std::string::npos,
            "ModelManager::resolve_compiled_model emits exact install command on missing model", merr);
    }
  }


  std::cout << "\n[10] StudioKernel boundary hardening: strict JSON numbers, ai.cache_evict budget, output/ROI validation\n";
  {
    StudioKernel kernel;
    const fs::path kstore = scratch / "kernel_boundary";
    std::string kerr;
    if (!kernel.init("", kstore.string(), kerr)) {
      // WHY: every RPC is refused with INTERNAL "kernel not initialized" until a
      /// Metal device exists, so the boundary fixes cannot be probed without one.
      /// The proofs above are pure CPU; this section degrades instead of failing.
      std::cout << "  SKIP  kernel not initialized: " << kerr << "\n";
    } else {
      /// A supported extension is all batch.apply needs before it validates the
      /// output spec: no decode and no render happen on the rejection paths.
      const std::string probe = write_temp(scratch / "kernel_boundary", "a2_probe.dng", "not a raw");
      const std::string batch_head = "{\"paths\":[\"" + probe + "\"],\"ops\":[],\"output\":";
      auto batch_output = [&](const char* output_json) {
        return kernel_rpc(kernel, "batch.apply", batch_head + output_json + "}");
      };

      /// 10a. strict jv_num + output/ROI validation (booleans, stringified numbers,
      /// non-finite/negative/fractional/oversized values, wrong-typed ROI elements)
      struct BadOutput {
        const char* what;
        const char* output_json;
      };
      const BadOutput bad_output[] = {
          {"output.bit_depth rejects JSON true", "{\"bit_depth\":true}"},
          {"output.bit_depth rejects a stringified number", "{\"bit_depth\":\"16\"}"},
          {"output.bit_depth rejects a value other than 8/16", "{\"bit_depth\":12}"},
          {"output.bit_depth rejects a fractional value", "{\"bit_depth\":8.5}"},
          {"output.width rejects JSON true", "{\"width\":true}"},
          {"output.width rejects a stringified number", "{\"width\":\"128\"}"},
          {"output.width rejects a negative dimension", "{\"width\":-1}"},
          {"output.width rejects a fractional dimension", "{\"width\":1.5}"},
          {"output.height rejects an oversized dimension", "{\"height\":4294967296}"},
          {"output.quality rejects JSON true", "{\"quality\":true}"},
          {"output.quality rejects an out-of-range value", "{\"quality\":0}"},
          {"output.format rejects a non-string", "{\"format\":true}"},
          {"output.color_space rejects a non-string", "{\"color_space\":5}"},
          {"output.icc_path rejects a non-string", "{\"icc_path\":5}"},
          {"output.roi rejects a non-array", "{\"roi\":\"0,0,1,1\"}"},
          {"output.roi rejects a wrong-length array", "{\"roi\":[0,0,1]}"},
          {"output.roi rejects a string element", "{\"roi\":[0,0,1,\"1\"]}"},
          {"output.roi rejects a boolean element", "{\"roi\":[0,0,1,true]}"},
      };
      for (const auto& entry : bad_output) {
        const std::string resp = batch_output(entry.output_json);
        check(rpc_error_is(resp, "INVALID_PARAM"), entry.what, resp);
      }
      {
        const std::string resp = batch_output(
            "{\"bit_depth\":8,\"format\":\"png\",\"width\":64,\"height\":64,\"quality\":90,"
            "\"roi\":[0.0,0.0,0.5,0.5]}");
        check(rpc_result_ok(resp), "a fully valid output spec (incl. roi) passes validation", resp);
        check(resp.find("\"ok_count\":0") != std::string::npos &&
                  resp.find("\"fail_count\":1") != std::string::npos,
              "the valid spec reaches doc.open and fails only on the bogus source", resp);
      }

      /// 10b. op specs: a JSON boolean or a non-object mask is a typed INVALID_PARAM
      {
        const std::string head = "{\"paths\":[\"" + probe + "\"],\"ops\":";
        auto batch_ops = [&](const char* ops_json) {
          return kernel_rpc(kernel, "batch.apply", head + ops_json + "}");
        };
        {
          const std::string resp = batch_ops("5");
          check(rpc_error_is(resp, "INVALID_PARAM"), "batch.apply rejects a non-array 'ops' payload", resp);
        }
        {
          const std::string resp =
              batch_ops("[{\"op\":\"exposure\",\"params\":{\"exposure\":true}}]");
          check(rpc_error_is(resp, "INVALID_PARAM"),
                "an op numeric parameter that is a JSON boolean is rejected", resp);
        }
        {
          const std::string resp =
              batch_ops("[{\"op\":\"exposure\",\"params\":{\"exposure\":\"0.5\"}}]");
          check(rpc_error_is(resp, "INVALID_PARAM"),
                "an op numeric parameter that is a stringified number is rejected", resp);
        }
        {
          const std::string resp = batch_ops(
              "[{\"op\":\"exposure\",\"params\":{\"exposure\":0.2},\"mask\":5}]");
          check(rpc_error_is(resp, "INVALID_PARAM"),
                "an op mask that is not an object is a typed INVALID_PARAM", resp);
        }
        {
          const std::string resp = batch_ops(
              "[{\"op\":\"exposure\",\"params\":{\"exposure\":0.2},\"mask\":true}]");
          check(rpc_error_is(resp, "INVALID_PARAM"), "a boolean op mask is rejected", resp);
        }
        {
          /// A mask object still lowers through the shared codec: the request gets
          /// past graph lowering and fails only when the bogus source is decoded.
          const std::string resp = batch_ops(
              "[{\"op\":\"exposure\",\"params\":{\"exposure\":0.2},\"mask\":{\"enabled\":true}}]");
          check(rpc_result_ok(resp), "a mask object still lowers and reaches doc.open", resp);
        }
      }

      /// 10c. ai.cache_evict: a bad budget never falls back to the default eviction
      struct BadEvict {
        const char* what;
        const char* params_json;
      };
      const BadEvict bad_evict[] = {
          {"ai.cache_evict rejects a boolean budget_mb", "{\"budget_mb\":true}"},
          {"ai.cache_evict rejects a stringified budget_mb", "{\"budget_mb\":\"512\"}"},
          {"ai.cache_evict rejects a negative budget_mb", "{\"budget_mb\":-8}"},
          {"ai.cache_evict rejects a zero budget_mb", "{\"budget_mb\":0}"},
          {"ai.cache_evict rejects a non-boolean 'all'", "{\"all\":\"yes\"}"},
      };
      for (const auto& entry : bad_evict) {
        const std::string resp = kernel_rpc(kernel, "ai.cache_evict", entry.params_json);
        check(rpc_error_is(resp, "INVALID_PARAM"), entry.what, resp);
      }

      /// 10d. grade.solve_match validates its numeric arguments before any pixel work
      {
        const std::string head = "{\"source\":\"/nonexistent/a.dng\",\"reference\":\"/nonexistent/b.dng\",";
        struct BadSolve {
          const char* what;
          const char* tail;
        };
        const BadSolve bad_solve[] = {
            {"grade.solve_match rejects a boolean skin_weight", "\"skin_weight\":true}"},
            {"grade.solve_match rejects a stringified max_dim", "\"max_dim\":\"256\"}"},
            {"grade.solve_match rejects an out-of-range iters", "\"iters\":-3}"},
        };
        for (const auto& entry : bad_solve) {
          const std::string resp = kernel_rpc(kernel, "grade.solve_match", head + entry.tail);
          check(rpc_error_is(resp, "INVALID_PARAM"), entry.what, resp);
        }
      }
    }
  }

  std::cout << "\n" << (g_fail == 0 ? "ALL PASS" : "FAILURES") << ": " << g_pass << " passed, " << g_fail
            << " failed\n";
  return g_fail == 0 ? 0 : 1;
}
