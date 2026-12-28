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
"""
from __future__ import annotations

import json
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
          and "#include" not in workflow and "bt_set_interactive" not in workflow)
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


def added_line_hygiene():
    base = "integ-p21"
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

    total_added = sum(len(v) for v in added_text.values())
    check("added_lines_collected", total_added > 200, f"added={total_added}")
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


def main():
    with tempfile.TemporaryDirectory(prefix="p21w2-") as tmp:
        td = Path(tmp)
        app_typecheck()
        bridge_behaviour_probe(td)
        static_wiring_checks()
        added_line_hygiene()
        drawable_probe(td)
    print(f"P21 120 Hz + UI wiring: {CHECKS_RUN} checks, {len(FAILURES)} failed")
    return 1 if FAILURES else 0


if __name__ == "__main__":
    sys.exit(main())
