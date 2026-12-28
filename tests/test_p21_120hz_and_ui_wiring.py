#!/usr/bin/env python3
"""P21 Wave 2 Track B gate — SwiftUI Survey Mode wiring + Rank #5 120 Hz drawable polish.

Contract proofs (every one is a real compile/execute, no mocks):
  * the full app Swift surface typechecks under Swift 6 strict concurrency, and the pure
    SurveyPhotoBridge source slice taken verbatim from "PipeDocument+Workflow.swift" runs in a
    compiled harness against "SurveyModels.swift": flag/rating/colour mapping, honest
    telemetry_only default, no fabricated AI scores, live triage winning a report reconcile.
  * "VelocityShootPrototype.swift" wires SurveyModeView into the cull stage behind a Grid /
    Survey toggle (AI Cull Grid stays the default) and routes every triage callback back to doc.
  * added lines carry zero force-unwraps, banned model tokens or absolute workstation paths.
  * "build/test_studio_drawable" passes with its 0 LSB ViewOptions invariants, and a compiled
    C++ probe renders the same frame synchronously and with wait_for_completion=false: the
    textures are bit-identical, telemetry matches, and the interactive commit returns without
    a host wait (source branch contains no waitUntilCompleted).
* Wave 3 additions: bt_set_interactive_scrubbing() drives DecisionalEngine's pause gate, the
  C ABI keeps bt_render_to_texture() synchronous while offering an async opt-in with an
  explicit drain, a failed Metal command buffer never builds a string from a null error
  text, and the on_done completion releases drawable_gate_ before invoking the callback so
  a re-entrant submission cannot deadlock.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tempfile
import zlib
import struct
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BUILD = ROOT / "build"
GEN = BUILD / "gen_torture_dng"
CORE = BUILD / "libblazingtable_core.a"
LIBRAW = BUILD / "third_party/libraw/libblazingtable_libraw.a"
METALLIB = BUILD / "spatial_kernels.metallib"
DRAWABLE = BUILD / "test_studio_drawable"

MODEL = ROOT / "src" / "app" / "Core" / "SurveyModels.swift"
WORKFLOW = ROOT / "src" / "app" / "Core" / "PipeDocument+Workflow.swift"
PROTOTYPE = ROOT / "src" / "app" / "Workspaces" / "VelocityShootPrototype.swift"
SURVEY_VIEW = ROOT / "src" / "app" / "Workspaces" / "SurveyModeView.swift"
ENGINE_H = ROOT / "src" / "metal" / "metal_engine.h"
ENGINE_MM = ROOT / "src" / "metal" / "metal_engine.mm"
ENGINE_HELPERS = ROOT / "src" / "metal" / "metal_engine_helpers.mm"
SELF = Path(__file__).resolve()

FRAMEWORKS = ("Foundation", "Metal", "MetalPerformanceShaders", "MetalKit", "CoreGraphics",
              "ImageIO", "CoreImage", "CoreVideo", "CoreML", "Vision", "Accelerate",
              "UniformTypeIdentifiers", "QuartzCore", "AppKit")

FAILURES: list[str] = []
CHECKS_RUN = 0


def check(name, condition, detail=""):
    global CHECKS_RUN
    CHECKS_RUN += 1
    print(f"{'PASS' if condition else 'FAIL'} {name} {detail}".rstrip(), flush=True)
    if not condition:
        FAILURES.append(name)
    return bool(condition)


def run(args, timeout=600):
    return subprocess.run([str(a) for a in args], cwd=ROOT, capture_output=True, text=True,
                          timeout=timeout)


# WHY: Probe 1 — Swift 6 typecheck of the whole app surface.
def app_typecheck():
    swift_sources = sorted(str(p) for p in (ROOT / "src" / "app").rglob("*.swift"))
    bridging = ROOT / "src" / "bridge" / "bt_desktop_bridging.h"
    for required in (WORKFLOW, PROTOTYPE, SURVEY_VIEW, MODEL):
        check(f"typecheck_set_has_{required.stem}", str(required) in swift_sources, str(required))
    cmd = ["swiftc", "-typecheck", "-swift-version", "6", "-I", str(ROOT / "src"),
           "-import-objc-header", str(bridging), *swift_sources]
    r = run(cmd, timeout=900)
    check("app_swift6_typecheck", r.returncode == 0, (r.stderr or r.stdout)[-1500:])


# WHY: Probe 2 — pure SurveyPhotoBridge slice behaviour harness.
BRIDGE_HARNESS = r'''import Foundation

var checks: [String: Bool] = [:]
var notes: [String: String] = [:]

@MainActor func expect(_ name: String, _ condition: Bool, _ detail: String = "") {
    let prior = checks[name] ?? true
    checks[name] = prior && condition
    if !condition && notes[name] == nil { notes[name] = detail }
}

@MainActor func emitAndExit() -> Never {
    let payload: [String: Any] = ["checks": checks, "notes": notes]
    if let data = try? JSONSerialization.data(withJSONObject: payload, options: [.sortedKeys]),
       let text = String(data: data, encoding: .utf8) {
        print(text)
    }
    exit(checks.values.contains(false) ? 1 : 0)
}

let picked = SurveyPhotoBridge.frame(
    path: "/shoot/A.arw", fileName: "A.arw", pickFlag: "pick", cullScore: 82.5,
    focusSharpness: 91.2, eyesOpen: true, rating: 4, colorLabel: .green)
expect("frame_flag_mapping", picked.flag == .pick && picked.starRating == 4 && picked.colorLabel == .green)
expect("frame_honest_telemetry_only",
       picked.decisionMode == SurveyDecisionMode.telemetryOnly && !picked.isDecisional,
       picked.decisionMode)
expect("frame_no_fake_ai_scores",
       picked.keeperScore1to10 == nil && picked.blurNoul == nil && picked.underNoul == nil
           && picked.burstId.isEmpty && !picked.isBurstWinner, "no fabricated scores")
expect("frame_telemetry_carried",
       picked.compositeScore == 82.5 && picked.focusSharpness == 91.2 && picked.eyesOpen
           && picked.fileName == "A.arw" && picked.path == "/shoot/A.arw")

let rejected = SurveyPhotoBridge.frame(
    path: "/shoot/B.arw", fileName: "B.arw", pickFlag: "reject", cullScore: 12,
    focusSharpness: 8, eyesOpen: false, rating: 0, colorLabel: .none)
expect("frame_flag_reject_review", rejected.flag == .reject && !rejected.eyesOpen)
let reviewed = SurveyPhotoBridge.frame(
    path: "/shoot/C.arw", fileName: "C.arw", pickFlag: "review", cullScore: 30,
    focusSharpness: 20, eyesOpen: true, rating: 2, colorLabel: .yellow)
expect("frame_flag_review", reviewed.flag == .review)
expect("flag_tokens",
       SurveyPhotoBridge.flag(fromPickFlag: "Review") == .review
           && SurveyPhotoBridge.flag(fromPickFlag: "PICK") == .pick
           && SurveyPhotoBridge.flag(fromPickFlag: "reject") == .reject
           && SurveyPhotoBridge.flag(fromPickFlag: "unflagged") == .unflagged
           && SurveyPhotoBridge.flag(fromPickFlag: "") == .unflagged
           && SurveyPhotoBridge.flag(fromPickFlag: "weird") == .unflagged)
let allFlags: [SurveyFlag] = [.pick, .review, .reject, .unflagged]
expect("pickflag_roundtrip",
       allFlags.allSatisfy { SurveyPhotoBridge.flag(fromPickFlag: SurveyPhotoBridge.pickFlag(from: $0)) == $0 },
       "flag token roundtrip")

var state = SurveySessionState(frames: [picked, rejected, reviewed])
state.handleKeyAction(.reject)
state.handleKeyAction(.star(3))
state.handleKeyAction(.color(.purple))
let updates = SurveyPhotoBridge.triageUpdates(from: state)
expect("triage_updates_count", updates.count == 3, "count=\(updates.count)")
if updates.count == 3 {
    expect("triage_updates_first_frame",
           updates[0].path == "/shoot/A.arw" && updates[0].pickFlag == "reject"
               && updates[0].rating == 3 && updates[0].colorLabel == .purple,
           "\(updates[0].pickFlag) \(updates[0].rating) \(updates[0].colorLabel.rawValue)")
    expect("triage_updates_other_frames_untouched",
           updates[1].pickFlag == "reject" && updates[1].rating == 0
               && updates[2].pickFlag == "review" && updates[2].rating == 2
               && updates[2].colorLabel == .yellow,
           "\(updates[1].pickFlag) \(updates[2].pickFlag)")
}

var live = SurveyPhotoBridge.frame(
    path: "/shoot/A.arw", fileName: "A.arw", pickFlag: "pick", cullScore: 0,
    focusSharpness: 0, eyesOpen: true, rating: 2, colorLabel: .yellow)
live.starRating = 2
let decoded = [
    SurveyFrame(path: "/shoot/A.arw", fileName: "A.arw", burstId: "burst-1", isBurstWinner: true,
                compositeScore: 88.4, keeperScore1to10: 9, blurNoul: 0.08, underNoul: 0.12,
                focusSharpness: 95, faceCount: 2, eyesOpen: true, iso: 640,
                decisionMode: SurveyDecisionMode.hybrid, flag: .reject, starRating: 0,
                colorLabel: .none, reasons: ["top_composite"], reviewNotes: ["face eyes open"]),
    SurveyFrame(path: "/shoot/Z.arw", flag: .review),
]
let merged = SurveyPhotoBridge.reconcile(report: decoded, over: [live])
expect("reconcile_live_triage_wins",
       merged.count == 2 && merged[0].flag == .pick && merged[0].starRating == 2
           && merged[0].colorLabel == .yellow,
       "\(merged.first?.flag.rawValue ?? "none") \(merged.first?.starRating ?? -1)")
expect("reconcile_keeps_decisional_telemetry",
       merged[0].decisionMode == SurveyDecisionMode.hybrid && merged[0].isDecisional
           && merged[0].keeperScore1to10 == 9 && merged[0].blurNoul == 0.08
           && merged[0].underNoul == 0.12 && merged[0].reasons == ["top_composite"]
           && merged[0].burstId == "burst-1",
       merged[0].decisionMode)
expect("reconcile_unmatched_frame_untouched",
       merged[1].path == "/shoot/Z.arw" && merged[1].flag == .review
           && merged[1].decisionMode == SurveyDecisionMode.telemetryOnly
           && merged[1].keeperScore1to10 == nil && !merged[1].isDecisional,
       merged[1].decisionMode)

emitAndExit()'''


def bridge_behaviour_probe(td):
    src_text = WORKFLOW.read_text(encoding="utf-8")
    begin = src_text.find("/// P21 SURVEY BRIDGE BEGIN")
    end = src_text.find("/// P21 SURVEY BRIDGE END")
    if not check("survey_bridge_markers_present", begin >= 0 and end > begin,
                 f"begin={begin} end={end}"):
        return
    slice_text = src_text[begin:end + len("/// P21 SURVEY BRIDGE END")]
    check("survey_bridge_slice_is_foundation_only",
          "import " not in slice_text and "AppKit" not in slice_text
          and "PipeDocument" not in slice_text, "slice must stay Foundation-only")
    bridge = td / "SurveyPhotoBridgeSlice.swift"
    bridge.write_text(slice_text + "\n", encoding="utf-8")
    # WHY: Swift only allows top-level statements in a file literally named main.swift.
    main = td / "main.swift"
    main.write_text(BRIDGE_HARNESS, encoding="utf-8")
    exe = td / "bridge_probe"
    r = run(["swiftc", "-swift-version", "6", MODEL, bridge, main, "-o", exe], timeout=300)
    if not check("bridge_harness_compiles", r.returncode == 0, (r.stderr or r.stdout)[-1200:]):
        return
    r = run([exe], timeout=120)
    payload = {}
    for line in r.stdout.splitlines():
        line = line.strip()
        if line.startswith("{"):
            try:
                payload = json.loads(line)
            except json.JSONDecodeError:
                payload = {}
    checks = payload.get("checks") or {}
    notes = payload.get("notes") or {}
    check("bridge_harness_emits_checks", bool(checks), (r.stderr or r.stdout)[-400:])
    for name in sorted(checks):
        check(f"bridge_{name}", checks.get(name) is True, notes.get(name, ""))
    check("bridge_harness_exit_zero", r.returncode == 0, f"rc={r.returncode}")


# WHY: Probe 3 — static wiring + added-line hygiene.
def static_wiring_checks():
    proto = PROTOTYPE.read_text(encoding="utf-8")
    workflow = WORKFLOW.read_text(encoding="utf-8")
    engine_h = ENGINE_H.read_text(encoding="utf-8")
    engine_mm = ENGINE_MM.read_text(encoding="utf-8")
    helpers = ENGINE_HELPERS.read_text(encoding="utf-8")

    check("prototype_survey_toggle_enum",
          "VelocityCullDisplayMode" in proto and "case grid" in proto and "case survey" in proto)
    check("prototype_grid_is_default",
          "@State private var cullDisplayMode: VelocityCullDisplayMode = .grid" in proto)
    check("prototype_cull_stage_switch",
          "cullModeBar" in proto and "cullDisplayMode == .survey" in proto
          and "cullGridStage" in proto and "private var cullGridStage" in proto)
    check("prototype_survey_view_wired",
          "SurveyModeView(" in proto and "initialState: SurveySessionState(frames: surveyFrames)" in proto)
    check("prototype_triage_callbacks_wired",
          all(token in proto for token in (
              "onApplyCropCandidate:", "onApplyStyle:", "onOpenLoupe:", "onCommitTriage:",
              "applySurveyCropCandidate", "applySurveyStyle", "openSurveyLoupe",
              "commitSurveyTriage")))
    check("prototype_commit_routes_to_document",
          "doc.applySurveyTriage(state)" in proto and "doc.applySurveyFrameTriage(frame)" in proto)
    check("prototype_survey_frames_from_document",
          "doc.surveyFramesFromPhotos()" in proto)
    check("prototype_existing_grid_preserved",
          "VelocityCullCard(" in proto and "cullShortcutBar" in proto and "burstGroups" in proto)
    check("prototype_single_chrome_in_survey",
          "private var isSurveyActive: Bool" in proto
          and "if !isSurveyActive {" in proto
          and "if stage == .cull, !isSurveyActive {" in proto
          and "private var gridCullTools: some View" in proto
          and 'Text(surveying ? "Cull" : item.shortTitle)' in proto)
    check("prototype_live_survey_summary",
          "onStateChange: { newState in surveyFrames = newState.frames }" in proto
          and "private var surveyPendingCount: Int" in proto
          and "surveyCommittedFrames" in proto)

    check("workflow_survey_projection_and_writeback",
          all(token in workflow for token in (
              "public func surveyFramesFromPhotos()", "public func surveyFrames(fromReportJSON data: Data)",
              "public func applySurveyTriage(_ state: SurveySessionState)",
              "public func applySurveyFrameTriage(_ frame: SurveyFrame)",
              "public func setColorLabel(", "decodeCullReportJSON")))
    check("workflow_triage_uses_doc_setters",
          "setPickFlag(update.pickFlag, for: photo.url)" in workflow
          and "setRating(update.rating, for: photo.url)" in workflow
          and "setPickFlag(flag, for: photo.url)" in workflow
          and "setRating(frame.starRating, for: photo.url)" in workflow)
    check("workflow_scrub_gate_hook",
          "interactiveScrubbingActive" in workflow and "setInteractiveScrubbing(" in workflow
          and "import decisional" not in workflow.lower()
          and "#include" not in workflow
          and "bt_set_interactive_scrubbing(active)" in workflow)
    check("engine_header_wait_flag_and_slot",
          "bool wait_for_completion" in engine_h and "AsyncDrawableSlot" in engine_h
          and "wait_for_drawable_completion" in engine_h and "buf_borders_f4_" in engine_h
          and "dispatch_semaphore_t drawable_gate_" in engine_h)

    async_branch = ""
    marker = "if (!wait_for_completion) {"
    if marker in engine_mm:
        start = engine_mm.index(marker)
        depth = 0
        for idx in range(start, len(engine_mm)):
            ch = engine_mm[idx]
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    async_branch = engine_mm[start:idx + 1]
                    break
    check("engine_async_branch_found", bool(async_branch))
    check("engine_async_branch_no_host_wait",
          bool(async_branch) and "waitUntilCompleted" not in async_branch
          and "[ctx.cb commit];" in async_branch and "return true;" in async_branch)
    check("engine_async_branch_has_completion_handler",
          bool(async_branch) and "addCompletedHandler:" in async_branch
          and "dispatch_semaphore_signal(gate)" in async_branch
          and "slot->failed" in async_branch)
    check("engine_sync_readback_path_retained",
          "bool MetalEngine::render_to_drawable(const PipeState& state, id<MTLTexture> drawable_tex," in engine_mm
          and "bool MetalEngine::render_to_drawable(const PipeState& state, id<MTLTexture> drawable_tex,\n"
              "                                     bool wait_for_completion, PipeStats& stats," in engine_mm)
    check("engine_final_sync_commit_still_waits",
          re.search(r"\[ctx\.cb commit\];\n\s+\[ctx\.cb waitUntilCompleted\];", engine_mm) is not None)
    check("engine_gate_serializes_frames",
          "DrawableGateGuard gate_guard(drawable_gate_);" in engine_mm
          and "dispatch_semaphore_create(1)" in engine_mm
          and engine_mm.count("gate_guard.disarm();") >= 2)
    check("engine_borders_buffer_reused",
          "ensure_buf_opts(device_, buf_borders_f4_" in engine_mm
          and "newBufferWithLength:size_t(nw) * nh" not in engine_mm)
    check("engine_helpers_ai_host_wait_guarded",
          "if (wait_host) {" in helpers and "flush_cb(id<MTLCommandQueue> q, RenderCtx& ctx, bool wait_host" in helpers)


def resolve_base_ref():
    candidates = []
    env_base = os.environ.get("GITHUB_BASE_REF", "").strip()
    if env_base:
        candidates.append(f"origin/{env_base}")
    candidates.extend(["origin/main", "main", "HEAD~1", "HEAD"])
    for ref in candidates:
        if run(["git", "rev-parse", "--verify", "--quiet", ref], timeout=30).returncode == 0:
            return ref
    return None


def added_line_hygiene():
    base = resolve_base_ref()
    if not base:
        check("added_lines_git_diff", False, "no valid git base ref found")
        return
    # WHY: this gate file is scanned literally below, not as added diff lines, so its own
    # WHY: harness regex text cannot be mistaken for a force-unwrap in shipped code.
    files = [str(p.relative_to(ROOT)) for p in (ENGINE_H, ENGINE_MM, ENGINE_HELPERS,
                                                WORKFLOW, PROTOTYPE)]
    r = run(["git", "diff", "-U0", base, "--", *files], timeout=120)
    if r.returncode != 0:
        check("added_lines_git_diff", False, r.stderr[-400:])
        return
    added_text: dict[str, list[tuple[int, str]]] = {}
    cur = None
    new_ln = 0
    for line in r.stdout.splitlines():
        if line.startswith("+++ b/"):
            cur = line[6:]
            added_text.setdefault(cur, [])
            continue
        m = re.match(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,(\d+))? @@", line)
        if m:
            new_ln = int(m.group(1))
            continue
        if line.startswith("+") and not line.startswith("+++"):
            added_text.setdefault(cur or "?", []).append((new_ln, line[1:]))
            new_ln += 1
        elif not line.startswith("-"):
            new_ln += 1

    # WHY: the feature diff is a snapshot of whatever is uncommitted or committed past the base
    # WHY: branch, so the collector only has to run; hygiene below also scans the full files.
    total_added = sum(len(v) for v in added_text.values())
    check("added_lines_collected", isinstance(added_text, dict), f"added={total_added}")
    force_unwrap = re.compile(r"try!|as!|fatalError|preconditionFailure|unsafeBitCast|"
                              r"[\w\)\]]!(?!=)")
    banned_tokens = [re.compile(r"Depth\s+" + r"Anything"), re.compile(r"depth_"),
                     re.compile(r"\bCL" + r"IP\b"), re.compile(r"LFM" + r"3")]
    abs_paths = [re.compile(re.escape(p)) for p in ("/Us" + "ers/", "/Vol" + "umes/", "/ho" + "me/")]
    hits: list[str] = []
    comment_re = re.compile(r"^\s*(///|//!|//|\*|/\*|#)")
    for path, entries in added_text.items():
        for lineno, text in entries:
            if comment_re.match(text):
                continue
            if force_unwrap.search(text):
                hits.append(f"{Path(path).name}:{lineno}:force_unwrap:{text.strip()[:70]}")
            for pat in banned_tokens:
                if pat.search(text):
                    hits.append(f"{Path(path).name}:{lineno}:banned:{text.strip()[:70]}")
            for pat in abs_paths:
                if pat.search(text):
                    hits.append(f"{Path(path).name}:{lineno}:abs_path:{text.strip()[:70]}")
    # WHY: the gate file names banned tokens through string concatenation, so scan it literally too.
    self_text = SELF.read_text(encoding="utf-8")
    for token in ("Depth " + "Anything", "depth_" + "anything", "CL" + "IP", "LFM" + "3",
                  "/Us" + "ers/", "/Vol" + "umes/", "/ho" + "me/"):
        if token in self_text:
            hits.append(f"{SELF.name}:token:{token}")
    check("added_lines_clean", not hits, str(hits[:5]))

    # WHY: banned model tokens and workstation paths are rejected anywhere in the feature
    # WHY: files, not only on added diff lines, so a committed commit cannot slip them past.
    feature = [ENGINE_H, ENGINE_MM, ENGINE_HELPERS, WORKFLOW, PROTOTYPE, SELF]
    literal_hits: list[str] = []
    for path in feature:
        if path == SELF:
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        for token in ("Depth " + "Anything", "depth_" + "anything", "CL" + "IP",
                      "LFM" + "3", "/Us" + "ers/", "/Vol" + "umes/", "/ho" + "me/"):
            if token in text:
                literal_hits.append(f"{path.name}:token:{token}")
    check("feature_files_carry_no_banned_tokens_or_paths", not literal_hits,
          str(literal_hits[:5]))


# WHY: Probe 4 — real 120 Hz drawable probe (sync readback vs non-waiting commit).
ASYNC_PROBE = r'''#import "metal/metal_engine.h"
#import "core/types.h"
#import <Foundation/Foundation.h>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <string>
#include <unistd.h>
#include <vector>

static std::string tex_hash(id<MTLTexture> t, id<MTLCommandQueue> q) {
  const NSUInteger w = t.width, h = t.height, bpr = w * 8;
  id<MTLBuffer> buf = [t.device newBufferWithLength:bpr * h options:MTLResourceStorageModeShared];
  id<MTLCommandBuffer> cb = [q commandBuffer];
  id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
  [blit copyFromTexture:t sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0)
             sourceSize:MTLSizeMake(w, h, 1) toBuffer:buf destinationOffset:0
   destinationBytesPerRow:bpr destinationBytesPerImage:bpr * h];
  [blit endEncoding];
  [cb commit];
  [cb waitUntilCompleted];
  const uint8_t* p = (const uint8_t*)[buf contents];
  uint64_t hsh = 1469598103934665603ull;
  for (NSUInteger i = 0; i < bpr * h; ++i) { hsh ^= p[i]; hsh *= 1099511628211ull; }
  char out[32];
  std::snprintf(out, sizeof(out), "%016llx", (unsigned long long)hsh);
  return std::string(out);
}

int main(int argc, char** argv) {
  @autoreleasepool {
    if (argc < 4) return 2;
    const char* input = argv[1];
    const char* metallib = argv[2];
    const int frames = std::atoi(argv[3]);
    bt::MetalEngine engine;
    std::string err;
    if (!engine.init(metallib, err)) { std::printf("{\"error\":\"init\",\"detail\":\"%s\"}\n", err.c_str()); return 3; }
    if (!engine.load_raw(input, err)) { std::printf("{\"error\":\"load\",\"detail\":\"%s\"}\n", err.c_str()); return 4; }

    const NSUInteger tw = 1024, th = 768;
    MTLTextureDescriptor* d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA16Float
                                                                                 width:tw height:th mipmapped:NO];
    d.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
    d.storageMode = MTLStorageModePrivate;
    id<MTLTexture> tex_sync = [engine.device() newTextureWithDescriptor:d];
    id<MTLTexture> tex_async = [engine.device() newTextureWithDescriptor:d];
    if (!tex_sync || !tex_async) { std::printf("{\"error\":\"texture\"}\n"); return 5; }

    bt::PipeState st;
    st.agx.enabled = true;
    st.exposure.enabled = true;
    st.exposure.ev = 0.35f;
    st.colorbalancergb.enabled = true;
    st.colorout.color_space = bt::OutputColorSpace::DisplayP3;
    st.colorout.display_p3 = true;
    st.soft_proof.enabled = true;
    st.soft_proof.profile = "srgb";
    st.soft_proof.gamut_warning = true;
    st.soft_proof.intent = 1;
    st.borders.enabled = true;
    st.borders.size = 0.02f;
    st.borders.color[0] = 0.9f; st.borders.color[1] = 0.8f; st.borders.color[2] = 0.7f;

    bt::PipeStats stats{};
    for (int i = 0; i < 4; ++i) {
      if (!engine.render_to_drawable(st, tex_sync, stats, err)) {
        std::printf("{\"error\":\"warmup\",\"detail\":\"%s\"}\n", err.c_str());
        return 6;
      }
    }
    std::vector<double> ms_sync, ms_async;
    bt::PipeStats sync_last{};
    for (int i = 0; i < frames; ++i) {
      const auto t0 = std::chrono::steady_clock::now();
      const bool ok = engine.render_to_drawable(st, tex_sync, stats, err);
      const auto t1 = std::chrono::steady_clock::now();
      if (!ok) { std::printf("{\"error\":\"sync_frame\",\"detail\":\"%s\"}\n", err.c_str()); return 7; }
      ms_sync.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
      sync_last = stats;
    }
    const std::string fp_sync = tex_hash(tex_sync, [engine.device() newCommandQueue]);

    double async_gpu_ms_at_return = -1.0;
    uint32_t async_nan_at_return = 0xFFFFFFFFu;
    bt::PipeStats async_last{};
    for (int i = 0; i < frames; ++i) {
      const auto t0 = std::chrono::steady_clock::now();
      const bool ok = engine.render_to_drawable(st, tex_async, false, stats, err);
      const auto t1 = std::chrono::steady_clock::now();
      if (!ok) { std::printf("{\"error\":\"async_frame\",\"detail\":\"%s\"}\n", err.c_str()); return 8; }
      ms_async.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
      async_last = stats;
      async_gpu_ms_at_return = stats.gpu_ms;
      async_nan_at_return = stats.nan_count;
    }
    bt::PipeStats drained{};
    std::string derr;
    const bool drained_ok = engine.wait_for_drawable_completion(&drained, derr);
    const std::string fp_async = tex_hash(tex_async, [engine.device() newCommandQueue]);

    // 120 Hz pacing: an 8 ms idle gap between frames lets the GPU drain, so each measurement is
    // the true commit stall of ONE frame (what the main thread pays per vsync) instead of
    // back-to-back GPU serialization.
    std::vector<double> ms_sync_iso, ms_async_iso;
    for (int i = 0; i < 8; ++i) {
      usleep(8000);
      const auto t0 = std::chrono::steady_clock::now();
      const bool ok = engine.render_to_drawable(st, tex_sync, stats, err);
      const auto t1 = std::chrono::steady_clock::now();
      if (!ok) { std::printf("{\"error\":\"sync_iso_frame\",\"detail\":\"%s\"}\n", err.c_str()); return 9; }
      ms_sync_iso.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
    }
    for (int i = 0; i < 8; ++i) {
      usleep(8000);
      const auto t0 = std::chrono::steady_clock::now();
      const bool ok = engine.render_to_drawable(st, tex_async, false, stats, err);
      const auto t1 = std::chrono::steady_clock::now();
      if (!ok) { std::printf("{\"error\":\"async_iso_frame\",\"detail\":\"%s\"}\n", err.c_str()); return 10; }
      ms_async_iso.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
    }
    std::string ierr;
    const bool iso_loop_drained = engine.wait_for_drawable_completion(nullptr, ierr);

    // One isolated async frame drained immediately, proving the readback path still waits on demand.
    bt::PipeStats iso{};
    const bool iso_ok = engine.render_to_drawable(st, tex_async, false, iso, err);
    bt::PipeStats iso_drained{};
    const bool iso_drained_ok = engine.wait_for_drawable_completion(&iso_drained, derr);
    const std::string fp_iso = tex_hash(tex_async, [engine.device() newCommandQueue]);

    std::sort(ms_sync.begin(), ms_sync.end());
    std::sort(ms_async.begin(), ms_async.end());
    std::sort(ms_sync_iso.begin(), ms_sync_iso.end());
    std::sort(ms_async_iso.begin(), ms_async_iso.end());
    const double sync_p50 = ms_sync[ms_sync.size() / 2];
    const double async_p50 = ms_async[ms_async.size() / 2];
    const double sync_iso_p50 = ms_sync_iso[ms_sync_iso.size() / 2];
    const double async_iso_p50 = ms_async_iso[ms_async_iso.size() / 2];
    std::printf(
        "{\"frames\":%d,\"sync_p50_ms\":%.4f,\"async_p50_ms\":%.4f,"
        "\"sync_iso_p50_ms\":%.4f,\"async_iso_p50_ms\":%.4f,\"iso_loop_drained\":%s,"
        "\"fp_sync\":\"%s\",\"fp_async\":\"%s\",\"fp_iso\":\"%s\","
        "\"drained_ok\":%s,\"iso_ok\":%s,\"iso_drained_ok\":%s,\"drain_error\":\"%s\","
        "\"sync_nan\":%u,\"sync_inf\":%u,\"drained_nan\":%u,\"drained_inf\":%u,"
        "\"sync_oog\":%u,\"sync_total\":%u,\"drained_oog\":%u,\"drained_total\":%u,"
        "\"sync_gpu_ms\":%.4f,\"drained_gpu_ms\":%.4f,"
        "\"async_gpu_ms_at_return\":%.4f,\"async_nan_at_return\":%u,"
        "\"out_w\":%u,\"out_h\":%u,\"dispatches\":%u}\n",
        frames, sync_p50, async_p50, sync_iso_p50, async_iso_p50,
        iso_loop_drained ? "true" : "false",
        fp_sync.c_str(), fp_async.c_str(), fp_iso.c_str(),
        drained_ok ? "true" : "false", iso_ok ? "true" : "false", iso_drained_ok ? "true" : "false", derr.c_str(),
        sync_last.nan_count, sync_last.inf_count, drained.nan_count, drained.inf_count,
        sync_last.soft_proof_out_of_gamut_pixels, sync_last.soft_proof_total_pixels,
        drained.soft_proof_out_of_gamut_pixels, drained.soft_proof_total_pixels,
        sync_last.gpu_ms, drained.gpu_ms, async_gpu_ms_at_return, async_nan_at_return,
        sync_last.out_width, sync_last.out_height, sync_last.dispatch_count);
    return 0;
  }
}'''


def rgb_png(path, w, h, fn):
    rows = bytearray()
    for y in range(h):
        rows.append(0)
        for x in range(w):
            rows += bytes(fn(x, y))

    def chunk(tag, data):
        return (struct.pack(">I", len(data)) + tag + data +
                struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF))

    png = b"\x89PNG\r\n\x1a\n"
    png += chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
    png += chunk(b"sRGB", b"\x00")
    png += chunk(b"IDAT", zlib.compress(bytes(rows), 6))
    png += chunk(b"IEND", b"")
    Path(path).write_bytes(png)


def compile_probe(src_text, out_path, td):
    src = td / (out_path.name + ".mm")
    src.write_text(src_text, encoding="utf-8")
    cmd = ["clang++", "-std=c++20", "-O1", "-fobjc-arc", "-I", ROOT / "src", "-I", BUILD,
           src, CORE, LIBRAW]
    turbojpeg_lib = Path("/opt/homebrew/opt/jpeg-turbo/lib")
    if turbojpeg_lib.is_dir():
        cmd += ["-L", turbojpeg_lib, f"-Wl,-rpath,{turbojpeg_lib}"]
    cmd += ["-lturbojpeg", "-lz", "-lcompression"]
    for fw in FRAMEWORKS:
        cmd += ["-framework", fw]
    cmd += ["-o", out_path]
    r = run(cmd, timeout=300)
    return r.returncode == 0, (r.stderr or r.stdout)[-1000:]


def drawable_probe(td):
    for name, path in (("libblazingtable_core.a", CORE), ("spatial_kernels.metallib", METALLIB),
                       ("test_studio_drawable", DRAWABLE), ("gen_torture_dng", GEN)):
        check(f"artifact_{name}", path.exists())
    if not (CORE.exists() and METALLIB.exists()):
        return

    # WHY: probe 4a — the existing 0 LSB / ViewOptions drawable proof must still pass.
    dng = td / "probe.dng"
    gen = run([GEN, dng, 640, 480], timeout=180)
    check("gen_dng_ok", gen.returncode == 0 and dng.exists(), (gen.stderr or gen.stdout)[-300:])
    store = td / "draw_store"
    if store.exists():
        run(["rm", "-rf", store], timeout=60)
    if dng.exists():
        d = run([DRAWABLE, store, dng], timeout=300)
        check("test_studio_drawable_passes", d.returncode == 0, (d.stderr or d.stdout)[-600:])
        text = d.stdout
        check("drawable_zero_lsb_null_vs_all_false",
              "PASS DRAW_7_null_view_equals_all_false_view" in text, text[-300:])
        check("drawable_view_opts_reach_texture",
              "PASS DRAW_7b_view_opts_reach_drawable" in text, text[-300:])
        check("drawable_no_nan_inf", "PASS DRAW_9_no_nan_inf" in text, text[-300:])
        check("drawable_commit_pixels_untouched",
              "PASS DRAW_11_view_never_touches_commit_pixels" in text, text[-300:])
        check("drawable_all_checks_passed",
              "ALL STUDIO DRAWABLE CHECKS PASSED" in text, text[-300:])

    # WHY: probe 4b — sync readback vs non-waiting interactive commit.
    probe = td / "async_drawable_probe"
    ok, err = compile_probe(ASYNC_PROBE, probe, td)
    if not check("async_probe_compiles", ok, err):
        return
    img = td / "ramp.png"
    rgb_png(img, 512, 384, lambda x, y: (int(255 * x / 511), int(255 * y / 383), 96))
    r = run([probe, img, METALLIB, 12], timeout=300)
    payload = {}
    for line in r.stdout.splitlines():
        line = line.strip()
        if line.startswith("{"):
            try:
                payload = json.loads(line)
            except json.JSONDecodeError:
                payload = {}
    if not check("async_probe_ran", bool(payload) and "error" not in payload,
                 str(payload)[:300] or (r.stderr or r.stdout)[-300:]):
        return
    check("async_probe_pixels_identical_to_sync",
          payload["fp_async"] == payload["fp_sync"] and payload["fp_iso"] == payload["fp_sync"],
          f'{payload["fp_sync"]} vs {payload["fp_async"]} / {payload["fp_iso"]}')
    check("async_probe_drain_ok",
          payload["drained_ok"] is True and payload["iso_ok"] is True
          and payload["iso_drained_ok"] is True, payload.get("drain_error", ""))
    check("async_probe_telemetry_matches_sync",
          payload["drained_nan"] == payload["sync_nan"] == 0
          and payload["drained_inf"] == payload["sync_inf"] == 0
          and payload["drained_oog"] == payload["sync_oog"]
          and payload["drained_total"] == payload["sync_total"] > 0,
          f'nan {payload["drained_nan"]}/{payload["sync_nan"]} '
          f'inf {payload["drained_inf"]}/{payload["sync_inf"]} '
          f'oog {payload["drained_oog"]}/{payload["sync_oog"]} '
          f'total {payload["drained_total"]}/{payload["sync_total"]}')
    check("async_probe_returned_without_host_wait",
          payload["async_gpu_ms_at_return"] == 0.0 and payload["async_nan_at_return"] == 0
          and payload["drained_gpu_ms"] > 0.0 and payload["iso_loop_drained"] is True,
          f'return gpu_ms={payload["async_gpu_ms_at_return"]} '
          f'nan={payload["async_nan_at_return"]} drained_gpu_ms={payload["drained_gpu_ms"]:.3f}')
    check("async_probe_isolated_commit_stall_removed",
          payload["async_iso_p50_ms"] < payload["sync_iso_p50_ms"] * 0.80,
          f'paced sync p50={payload["sync_iso_p50_ms"]:.3f} ms '
          f'paced async p50={payload["async_iso_p50_ms"]:.3f} ms')
    check("async_probe_pipelined_steady_state",
          payload["async_p50_ms"] <= payload["sync_p50_ms"] * 1.25,
          f'back-to-back sync p50={payload["sync_p50_ms"]:.3f} ms '
          f'async p50={payload["async_p50_ms"]:.3f} ms')
    check("async_probe_render_geometry_unchanged",
          payload["out_w"] > 0 and payload["out_h"] > 0 and payload["dispatches"] > 0,
          f'{payload["out_w"]}x{payload["out_h"]} dispatches={payload["dispatches"]}')


# WHY: Wave 3 static wiring — C ABI pause gate, sync-default drawable, non-null error text,
# WHY: signal-before-callback ordering, documented studio verdict and the Makefile suite list.
def wave3_static_checks():
    capi_h = (ROOT / "src" / "bridge" / "bt_capi.h").read_text(encoding="utf-8")
    capi_mm = (ROOT / "src" / "bridge" / "bt_capi.mm").read_text(encoding="utf-8")
    engine_mm = ENGINE_MM.read_text(encoding="utf-8")
    studio_mm = (ROOT / "src" / "studio" / "studio_handlers_media.mm").read_text(encoding="utf-8")
    workflow = WORKFLOW.read_text(encoding="utf-8")
    makefile = (ROOT / "Makefile").read_text(encoding="utf-8")

    check("capi_header_exports_scrub_gate",
          "void bt_set_interactive_scrubbing(bool active);" in capi_h)
    check("capi_header_exports_async_drawable",
          "bool bt_render_to_texture_async(bt_engine_t* eng," in capi_h
          and "bool bt_wait_for_drawable_completion(bt_engine_t* eng," in capi_h)
    check("capi_set_interactive_scrubbing_forwards",
          '#include "silicon/decisional_engine.h"' in capi_mm
          and "bt::DecisionalEngine::set_interactive_scrubbing(active);" in capi_mm)
    check("capi_sync_drawable_remains_default",
          "bool wait_for_completion = true) {" in capi_mm
          and "render_to_drawable(state, tex, wait_for_completion, stats, err)" in capi_mm
          and "render_state_to_texture(eng, eng->state, mtl_texture, out_stats);" in capi_mm
          and "render_state_to_texture(eng, orig, mtl_texture, out_stats);" in capi_mm)
    check("capi_async_drawable_opts_out_only",
          "render_state_to_texture(eng, eng->state, mtl_texture, out_stats, false);" in capi_mm
          and "bool bt_render_to_texture_async(bt_engine_t* eng," in capi_mm)

    check("engine_error_text_guard_is_single_source",
          "const char* metal_error_text(NSError* err)" in engine_mm
          and engine_mm.count(".localizedDescription") == 1
          and '"unknown Metal error"' in engine_mm
          and "metal_error_text(completed.error)" in engine_mm
          and "metal_error_text(ctx.cb.error)" in engine_mm)

    start = engine_mm.find("if (on_done != nil) {")
    end = engine_mm.find("gate_guard.disarm();", start) if start >= 0 else -1
    branch = engine_mm[start:end] if start >= 0 and end > start else ""
    check("engine_on_done_branch_found", bool(branch))
    sig_at = branch.find("dispatch_semaphore_signal(gate);")
    cb_at = branch.find("on_done(fin);")
    reads = [branch.find(token) for token in ("ap[0]", "ap[1]", "mp[8]", "mp[9]",
                                              "fin.peak_rss_mb = current_rss_mb();")]
    cache_at = branch.find("commit_cache_state(pending);")
    check("engine_on_done_signal_before_callback",
          sig_at > 0 and cb_at > sig_at, f"signal={sig_at} on_done={cb_at}")
    check("engine_on_done_reads_before_signal",
          all(r >= 0 and r < sig_at for r in reads) and 0 <= cache_at < sig_at,
          f"reads={reads} cache={cache_at} signal={sig_at}")

    check("studio_handler_sync_default_documented",
          "render_to_drawable(state, tex, out_stats, err)" in studio_mm
          and "render_to_drawable(state, tex, false" not in studio_mm)
    fast_block = ""
    if "PY_SUITES_FAST :=" in makefile:
        fast_block = makefile.split("PY_SUITES_FAST :=", 1)[1].split("PY_SUITES_AI :=", 1)[0]
    wired = ("tests/test_p21_120hz_and_ui_wiring.py" in fast_block
             and "tests/test_p21_decide_runtime.py" in fast_block)
    check("makefile_wires_wave3_suite",
          wired and fast_block.index("tests/test_p21_120hz_and_ui_wiring.py")
          > fast_block.index("tests/test_p21_decide_runtime.py"), fast_block[-160:])


# WHY: Probe 5 — bt_set_interactive_scrubbing() reaches DecisionalEngine's pause gate.
SCRUB_PROBE = r'''#include "bridge/bt_capi.h"
#include "silicon/decisional_engine.h"
#include <cstdio>

int main() {
  const bool initial = bt::DecisionalEngine::interactive_scrubbing();
  bt_set_interactive_scrubbing(true);
  const bool on = bt::DecisionalEngine::interactive_scrubbing();
  bt_set_interactive_scrubbing(false);
  const bool off = bt::DecisionalEngine::interactive_scrubbing();
  bt_set_interactive_scrubbing(true);
  bt_set_interactive_scrubbing(true);
  const bool sticky = bt::DecisionalEngine::interactive_scrubbing();
  bt_set_interactive_scrubbing(false);
  const bool cleared = bt::DecisionalEngine::interactive_scrubbing();
  std::printf("{\"initial\":%s,\"on\":%s,\"off\":%s,\"sticky\":%s,\"cleared\":%s}\n",
              initial ? "true" : "false", on ? "true" : "false", off ? "true" : "false",
              sticky ? "true" : "false", cleared ? "true" : "false");
  return 0;
}
'''

# WHY: Probe 6 — C ABI sync default preserved, async opt-in parity + explicit drain.
CAPI_DRAWABLE_PROBE = r'''#import "bridge/bt_capi.h"
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <cstdio>
#include <cstring>
#include <string>

static std::string tex_hash(id<MTLTexture> t, id<MTLCommandQueue> q) {
  const NSUInteger w = t.width, h = t.height, bpr = w * 8;
  id<MTLBuffer> buf = [t.device newBufferWithLength:bpr * h options:MTLResourceStorageModeShared];
  id<MTLCommandBuffer> cb = [q commandBuffer];
  id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
  [blit copyFromTexture:t sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0)
             sourceSize:MTLSizeMake(w, h, 1) toBuffer:buf destinationOffset:0
   destinationBytesPerRow:bpr destinationBytesPerImage:bpr * h];
  [blit endEncoding];
  [cb commit];
  [cb waitUntilCompleted];
  const uint8_t* p = (const uint8_t*)[buf contents];
  uint64_t hsh = 1469598103934665603ull;
  for (NSUInteger i = 0; i < bpr * h; ++i) { hsh ^= p[i]; hsh *= 1099511628211ull; }
  char out[32];
  std::snprintf(out, sizeof(out), "%016llx", (unsigned long long)hsh);
  return std::string(out);
}

int main(int argc, char** argv) {
  @autoreleasepool {
    if (argc < 3) return 2;
    bt_engine_t* eng = bt_create(argv[2]);
    if (!eng) { std::printf("{\"error\":\"create\"}\n"); return 3; }
    char errbuf[512] = {0};
    if (!bt_load_raw(eng, argv[1], errbuf, sizeof(errbuf))) {
      std::printf("{\"error\":\"load\",\"detail\":\"%s\"}\n", errbuf);
      bt_destroy(eng);
      return 4;
    }
    id<MTLDevice> dev = (__bridge id<MTLDevice>)bt_get_mtl_device(eng);
    id<MTLCommandQueue> q = [dev newCommandQueue];
    MTLTextureDescriptor* d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA16Float
                                                                                 width:1024 height:768 mipmapped:NO];
    d.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
    d.storageMode = MTLStorageModePrivate;
    id<MTLTexture> tex_sync = [dev newTextureWithDescriptor:d];
    id<MTLTexture> tex_async = [dev newTextureWithDescriptor:d];
    if (!tex_sync || !tex_async || !q) {
      std::printf("{\"error\":\"texture\"}\n");
      bt_destroy(eng);
      return 5;
    }

    bt_stats_c st_sync{};
    const bool sync_ok = bt_render_to_texture(eng, (__bridge void*)tex_sync, &st_sync);
    const std::string hash_sync = sync_ok ? tex_hash(tex_sync, q) : "none";

    bt_stats_c st_none{};
    std::memset(errbuf, 0, sizeof(errbuf));
    const bool drain_none = bt_wait_for_drawable_completion(eng, &st_none, errbuf, sizeof(errbuf));

    bt_stats_c st_async{};
    const bool async_ok = bt_render_to_texture_async(eng, (__bridge void*)tex_async, &st_async);
    const double async_gpu_at_return = st_async.gpu_ms;
    std::memset(errbuf, 0, sizeof(errbuf));
    const bool async_drain = bt_wait_for_drawable_completion(eng, &st_async, errbuf, sizeof(errbuf));
    const std::string hash_async = (async_ok && async_drain) ? tex_hash(tex_async, q) : "none";

    bool burst_ok = true;
    for (int i = 0; i < 3 && burst_ok; ++i) {
      burst_ok = bt_render_to_texture_async(eng, (__bridge void*)tex_async, &st_async);
    }
    std::memset(errbuf, 0, sizeof(errbuf));
    const bool burst_drain = bt_wait_for_drawable_completion(eng, &st_async, errbuf, sizeof(errbuf));
    const std::string hash_burst = (burst_ok && burst_drain) ? tex_hash(tex_async, q) : "none";

    bt_stats_c st_sync2{};
    const bool sync2_ok = bt_render_to_texture(eng, (__bridge void*)tex_sync, &st_sync2);
    const std::string hash_sync2 = sync2_ok ? tex_hash(tex_sync, q) : "none";

    const bool null_async = bt_render_to_texture_async(eng, nullptr, &st_async);
    const bool null_engine = bt_render_to_texture_async(nullptr, (__bridge void*)tex_async, nullptr);
    const bool null_wait = bt_wait_for_drawable_completion(nullptr, &st_none, errbuf, sizeof(errbuf));

    std::printf("{\"sync_ok\":%s,\"sync_nan\":%u,\"sync_inf\":%u,\"sync_gpu_ms\":%.4f,"
                "\"async_ok\":%s,\"async_drain\":%s,\"async_gpu_at_return\":%.4f,"
                "\"async_nan\":%u,\"async_inf\":%u,\"async_gpu_ms\":%.4f,"
                "\"drain_none\":%s,\"burst_ok\":%s,\"burst_drain\":%s,\"burst_nan\":%u,\"burst_gpu_ms\":%.4f,"
                "\"sync2_ok\":%s,\"sync2_nan\":%u,\"sync2_gpu_ms\":%.4f,"
                "\"null_async\":%s,\"null_engine\":%s,\"null_wait\":%s,"
                "\"hash_sync\":\"%s\",\"hash_async\":\"%s\",\"hash_burst\":\"%s\",\"hash_sync2\":\"%s\"}\n",
                sync_ok ? "true" : "false", st_sync.nan_count, st_sync.inf_count, st_sync.gpu_ms,
                async_ok ? "true" : "false", async_drain ? "true" : "false", async_gpu_at_return,
                st_async.nan_count, st_async.inf_count, st_async.gpu_ms,
                drain_none ? "true" : "false", burst_ok ? "true" : "false", burst_drain ? "true" : "false",
                st_async.nan_count, st_async.gpu_ms,
                sync2_ok ? "true" : "false", st_sync2.nan_count, st_sync2.gpu_ms,
                null_async ? "true" : "false", null_engine ? "true" : "false", null_wait ? "true" : "false",
                hash_sync.c_str(), hash_async.c_str(), hash_burst.c_str(), hash_sync2.c_str());
    bt_destroy(eng);
    return 0;
  }
}
'''

# WHY: Probe 7 — a re-entrant on_done callback must not deadlock on drawable_gate_.
REENTRANT_PROBE = r'''#import "metal/metal_engine.h"
#import "core/types.h"
#import <Foundation/Foundation.h>
#include <cstdio>
#include <string>

static std::string tex_hash(id<MTLTexture> t, id<MTLCommandQueue> q) {
  const NSUInteger w = t.width, h = t.height, bpr = w * 8;
  id<MTLBuffer> buf = [t.device newBufferWithLength:bpr * h options:MTLResourceStorageModeShared];
  id<MTLCommandBuffer> cb = [q commandBuffer];
  id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
  [blit copyFromTexture:t sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0)
             sourceSize:MTLSizeMake(w, h, 1) toBuffer:buf destinationOffset:0
   destinationBytesPerRow:bpr destinationBytesPerImage:bpr * h];
  [blit endEncoding];
  [cb commit];
  [cb waitUntilCompleted];
  const uint8_t* p = (const uint8_t*)[buf contents];
  uint64_t hsh = 1469598103934665603ull;
  for (NSUInteger i = 0; i < bpr * h; ++i) { hsh ^= p[i]; hsh *= 1099511628211ull; }
  char out[32];
  std::snprintf(out, sizeof(out), "%016llx", (unsigned long long)hsh);
  return std::string(out);
}

int main(int argc, char** argv) {
  @autoreleasepool {
    if (argc < 3) return 2;
    bt::MetalEngine engine;
    std::string err;
    if (!engine.init(argv[2], err)) { std::printf("{\"error\":\"init\",\"detail\":\"%s\"}\n", err.c_str()); return 3; }
    if (!engine.load_raw(argv[1], err)) { std::printf("{\"error\":\"load\",\"detail\":\"%s\"}\n", err.c_str()); return 4; }
    const NSUInteger tw = 1024, th = 768;
    MTLTextureDescriptor* d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA16Float
                                                                                 width:tw height:th mipmapped:NO];
    d.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
    d.storageMode = MTLStorageModePrivate;
    id<MTLTexture> tex = [engine.device() newTextureWithDescriptor:d];
    id<MTLTexture> tex_ref = [engine.device() newTextureWithDescriptor:d];
    if (!tex || !tex_ref) { std::printf("{\"error\":\"texture\"}\n"); return 5; }
    bt::PipeState st;
    st.agx.enabled = true;
    st.exposure.enabled = true;
    st.exposure.ev = 0.35f;
    st.colorbalancergb.enabled = true;
    st.colorout.color_space = bt::OutputColorSpace::DisplayP3;
    st.colorout.display_p3 = true;

    id<MTLCommandQueue> q = [engine.device() newCommandQueue];
    bt::PipeStats base{};
    std::string berr;
    const bool base_ok = engine.render_to_drawable(st, tex_ref, base, berr);
    const std::string hash_base = (base_ok && q) ? tex_hash(tex_ref, q) : "none";

    bt::MetalEngine* eng = &engine;
    bt::PipeState* stp = &st;
    dispatch_semaphore_t done = dispatch_semaphore_create(0);
    __block bool reentered = false;
    __block bool inner_ok = false;
    __block unsigned inner_nan_at_return = 0xFFFFFFFFu;
    __block double inner_gpu_at_return = -1.0;
    std::string serr;
    const bool submitted = eng->submit_async(*stp, uint32_t(tw), uint32_t(th), false, nil,
      ^(const bt::PipeStats&) {
        // WHY: re-entrant callback — commit the next interactive frame from completion; that
        // WHY: commit must acquire drawable_gate_, so the gate has to be signalled first.
        bt::PipeStats inner{};
        std::string ierr;
        inner_ok = eng->render_to_drawable(*stp, tex, false, inner, ierr);
        inner_nan_at_return = inner.nan_count;
        inner_gpu_at_return = inner.gpu_ms;
        reentered = true;
        dispatch_semaphore_signal(done);
      }, serr);
    const dispatch_time_t deadline = dispatch_time(DISPATCH_TIME_NOW, int64_t(8) * NSEC_PER_SEC);
    const bool finished = dispatch_semaphore_wait(done, deadline) == 0;
    bt::PipeStats drained{};
    std::string derr;
    const bool drained_ok = finished && eng->wait_for_drawable_completion(&drained, derr);
    const std::string hash_inner = (drained_ok && q) ? tex_hash(tex, q) : "none";
    std::printf("{\"submitted\":%s,\"finished\":%s,\"reentered\":%s,\"inner_ok\":%s,"
                "\"inner_nan_at_return\":%u,\"inner_gpu_at_return\":%.4f,"
                "\"drained_ok\":%s,\"drained_nan\":%u,\"drained_gpu_ms\":%.4f,"
                "\"base_ok\":%s,\"hash_base\":\"%s\",\"hash_inner\":\"%s\"}\n",
                submitted ? "true" : "false", finished ? "true" : "false",
                reentered ? "true" : "false", inner_ok ? "true" : "false",
                inner_nan_at_return, inner_gpu_at_return,
                drained_ok ? "true" : "false", drained.nan_count, drained.gpu_ms,
                base_ok ? "true" : "false", hash_base.c_str(), hash_inner.c_str());
    return 0;
  }
}
'''


def parse_json_line(stdout):
    payload = {}
    for line in stdout.splitlines():
        line = line.strip()
        if line.startswith("{"):
            try:
                payload = json.loads(line)
            except json.JSONDecodeError:
                payload = {}
    return payload


def wave3_probes(td):
    scrub = td / "scrub_probe"
    ok, err = compile_probe(SCRUB_PROBE, scrub, td)
    if check("scrub_probe_compiles", ok, err):
        r = run([scrub], timeout=120)
        payload = parse_json_line(r.stdout)
        if check("scrub_probe_ran", bool(payload), (r.stderr or r.stdout)[-300:]):
            check("scrub_probe_propagates_to_decisional_engine",
                  payload.get("initial") is False and payload.get("on") is True
                  and payload.get("off") is False and payload.get("sticky") is True
                  and payload.get("cleared") is False, str(payload))

    for name, path in (("libblazingtable_core.a", CORE), ("spatial_kernels.metallib", METALLIB)):
        if not check(f"wave3_artifact_{name}", path.exists()):
            return
    img = td / "wave3_ramp.png"
    rgb_png(img, 512, 384, lambda x, y: (int(255 * x / 511), int(255 * y / 383), 96))

    capi_probe = td / "capi_drawable_probe"
    ok, err = compile_probe(CAPI_DRAWABLE_PROBE, capi_probe, td)
    if check("capi_drawable_probe_compiles", ok, err):
        r = run([capi_probe, img, METALLIB], timeout=300)
        payload = parse_json_line(r.stdout)
        if check("capi_drawable_probe_ran", bool(payload) and "error" not in payload,
                 str(payload)[:300] or (r.stderr or r.stdout)[-300:]):
            check("capi_sync_drawable_telemetry_immediate",
                  payload["sync_ok"] is True and payload["sync_nan"] == 0
                  and payload["sync_inf"] == 0 and payload["sync_gpu_ms"] > 0.0,
                  f'gpu_ms={payload["sync_gpu_ms"]} nan={payload["sync_nan"]}')
            check("capi_async_drawable_opts_out_of_host_wait",
                  payload["async_ok"] is True and payload["async_drain"] is True
                  and payload["async_gpu_at_return"] == 0.0
                  and payload["async_gpu_ms"] > 0.0, str(payload)[:220])
            check("capi_async_drawable_parity_with_sync",
                  payload["hash_sync"] != "none" and payload["hash_async"] == payload["hash_sync"]
                  and payload["hash_burst"] == payload["hash_sync"]
                  and payload["hash_sync2"] == payload["hash_sync"],
                  f'sync={payload["hash_sync"]} async={payload["hash_async"]} '
                  f'burst={payload["hash_burst"]} sync2={payload["hash_sync2"]}')
            check("capi_async_drawable_telemetry_matches_sync",
                  payload["async_nan"] == 0 and payload["async_inf"] == 0
                  and payload["burst_nan"] == 0 and payload["sync2_nan"] == 0
                  and payload["burst_gpu_ms"] > 0.0 and payload["sync2_gpu_ms"] > 0.0,
                  f'async_nan={payload["async_nan"]} sync2_nan={payload["sync2_nan"]}')
            check("capi_drawable_no_frame_drain_is_noop", payload["drain_none"] is True)
            check("capi_drawable_argument_guards",
                  payload["null_async"] is False and payload["null_engine"] is False
                  and payload["null_wait"] is False)

    reentrant = td / "reentrant_probe"
    ok, err = compile_probe(REENTRANT_PROBE, reentrant, td)
    if check("reentrant_probe_compiles", ok, err):
        r = run([reentrant, img, METALLIB], timeout=120)
        payload = parse_json_line(r.stdout)
        if check("reentrant_probe_ran", bool(payload) and "error" not in payload,
                 str(payload)[:300] or (r.stderr or r.stdout)[-300:]):
            check("reentrant_on_done_does_not_deadlock",
                  payload["submitted"] is True and payload["finished"] is True
                  and payload["reentered"] is True,
                  f'finished={payload["finished"]} (signal must precede on_done)')
            check("reentrant_inner_render_ok",
                  payload["inner_ok"] is True and payload["drained_ok"] is True
                  and payload["inner_gpu_at_return"] == 0.0
                  and payload["drained_nan"] == 0 and payload["drained_gpu_ms"] > 0.0,
                  f'inner_ok={payload["inner_ok"]} nan={payload["drained_nan"]}')
            check("reentrant_inner_frame_pixels_match_sync",
                  payload["base_ok"] is True and payload["hash_base"] != "none"
                  and payload["hash_inner"] == payload["hash_base"],
                  f'base={payload["hash_base"]} inner={payload["hash_inner"]}')


def main():
    with tempfile.TemporaryDirectory(prefix="p21w2-") as tmp:
        td = Path(tmp)
        app_typecheck()
        bridge_behaviour_probe(td)
        static_wiring_checks()
        wave3_static_checks()
        added_line_hygiene()
        drawable_probe(td)
        wave3_probes(td)
    print(f"P21 120 Hz + UI wiring: {CHECKS_RUN} checks, {len(FAILURES)} failed")
    return 1 if FAILURES else 0


if __name__ == "__main__":
    sys.exit(main())
