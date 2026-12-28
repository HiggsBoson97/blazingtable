#!/usr/bin/env python3
"""P22-C gate — live scrub gating, async drawable, 8 curated styles and thumbnail dedup.

Contract proofs:
  * `@SurveyScrubGate`@ (Foundation-only, in `@SurveyModels.swift`@) is compiled and EXERCISED by a
    real harness: idempotent named holders, overlapping gestures, last-release semantics and reset.
    `@PipeDocument.setInteractiveScrubbing(_:)`@ is driven by that gate on start, end and reset, and
    the live callers sit in `@PipeDocument+Controls.swift`@ (every grade slider through
    `@coalesceHandler`@), `@DarkroomMetalCanvas.swift`@ (canvas direct-scrub and speed-edit gestures,
    teardown and window disappear) and `@VelocityShootPrototype.swift`@ (shoot-brain Impact slider,
    disappear).
  * `@DarkroomMetalCanvas.swift`@ renders interactive redraws through `@bt_render_to_texture_async`@
    without publishing commit-time telemetry, folds the engine slot back with
    `@bt_wait_for_drawable_completion`@ (publishing the drained telemetry, surfacing failures) on every
    synchronous path, and drains on teardown and window disappear.
  * the 8 curated style slugs/labels/ops in `@SurveyModels.swift`@ match
    `@src/core/decisional_crop_styles.cpp`@ verbatim (parsed from both sides), the survey picker
    passes the chosen slug through `@PipeDocument.applyCuratedStyle`@, which rolls back when the engine
    rejects the grade, and `@applySurveyStyle`@ no longer calls `@runAutoGrade`@.
  * `@SurveyThumbnailLoader`@ coalesces concurrent decodes for one `@(path, maxPixel)`@ key onto a single
    reference-counted in-flight task and re-checks `@Task.isCancelled`@ after the await before storing
    or returning a thumbnail.
  * `@src/app/`@ typechecks under Swift 6 with zero warnings or errors.
"""
from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODEL = ROOT / "src" / "app" / "Core" / "SurveyModels.swift"
DOC = ROOT / "src" / "app" / "Core" / "PipeDocument.swift"
CONTROLS = ROOT / "src" / "app" / "Core" / "PipeDocument+Controls.swift"
WORKFLOW = ROOT / "src" / "app" / "Core" / "PipeDocument+Workflow.swift"
CANVAS = ROOT / "src" / "app" / "Canvas" / "DarkroomMetalCanvas.swift"
SURVEY_VIEW = ROOT / "src" / "app" / "Workspaces" / "SurveyModeView.swift"
PROTOTYPE = ROOT / "src" / "app" / "Workspaces" / "VelocityShootPrototype.swift"
CPP_STYLES = ROOT / "src" / "core" / "decisional_crop_styles.cpp"
SELF = Path(__file__).resolve()
TD = Path("/tmp/bt_p22c")
FAILURES: list[str] = []
CHECKS_RUN = 0

SWIFT_HARNESS = r'''import Foundation

func paramValue(_ p: SurveyStyleParam) -> Any {
    switch p {
    case .number(let v): return v
    case .numbers(let vs): return vs
    }
}

let styles: [[String: Any]] = SurveyCuratedStyle.all.map { s -> [String: Any] in
    let ops: [[String: Any]] = s.ops.map { op -> [String: Any] in
        var params: [String: Any] = [:]
        for (key, value) in op.params { params[key] = paramValue(value) }
        return ["op": op.op, "params": params]
    }
    return [
        "slug": s.slug,
        "name": s.name,
        "description": s.description,
        "scene_tags": s.sceneTags,
        "skin_weight": s.skinWeight,
        "normalizes_temperature": s.normalizesTemperature,
        "ops": ops
    ]
}

var payload: [String: Any] = [
    "styles": styles,
    "count": SurveyCuratedStyle.all.count,
    "unique_ids": Set(SurveyCuratedStyle.all.map(\.id)).count,
    "default_slug": SurveyCuratedStyle.defaultSlug,
    "escape_slug": SurveyCuratedStyle.escapeSlug,
    "default_lookup_name": SurveyCuratedStyle.style(forSlug: SurveyCuratedStyle.defaultSlug)?.name ?? "",
    "escape_lookup_is_nil": SurveyCuratedStyle.style(forSlug: SurveyCuratedStyle.escapeSlug) == nil,
    "unknown_lookup_is_nil": SurveyCuratedStyle.style(forSlug: "not-a-style") == nil
]
for style in SurveyCuratedStyle.all {
    payload["lookup_" + style.slug] = SurveyCuratedStyle.style(forSlug: style.slug)?.slug ?? ""
}

// Real behavioural proof of the scrub gate the canvas and sliders hold.
var gate = SurveyScrubGate()
payload["gate_initially_inactive"] = !gate.isActive
payload["gate_begin_returns_new"] = gate.begin("panel-slider")
payload["gate_repeated_begin_is_idempotent"] = !gate.begin("panel-slider")
payload["gate_single_holder_active"] = gate.isActive && gate.holders == ["panel-slider"]
payload["gate_overlap_begin"] = gate.begin("canvas#a")
payload["gate_end_one_keeps_active"] = !gate.end("panel-slider") && gate.isActive
payload["gate_end_last_releases"] = gate.end("canvas#a") && !gate.isActive
payload["gate_end_unknown_is_noop"] = !gate.end("canvas#a") && !gate.isActive
_ = gate.begin("panel-slider")
_ = gate.begin("canvas#a")
payload["gate_reset_clears_all"] = gate.reset() && !gate.isActive && gate.holders.isEmpty
payload["gate_reset_when_idle_is_noop"] = !gate.reset()
_ = gate.begin("a")
_ = gate.begin("b")
_ = gate.end("a")
payload["gate_stale_holder_cannot_release_others"] = gate.isActive && gate.holders == ["b"]
payload["gate_drain_after_overlap"] = gate.reset() && !gate.isActive

if let data = try? JSONSerialization.data(withJSONObject: payload, options: [.sortedKeys]),
   let text = String(data: data, encoding: .utf8) {
    print(text)
}
'''


def check(name, condition, detail=""):
    global CHECKS_RUN
    CHECKS_RUN += 1
    print(f"{'PASS' if condition else 'FAIL'} {name} {detail}".rstrip(), flush=True)
    if not condition:
        FAILURES.append(name)
    return bool(condition)


def run(args, timeout=900):
    return subprocess.run([str(a) for a in args], cwd=ROOT, capture_output=True, text=True,
                          timeout=timeout)


def read(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def block_of(text: str, start: str, end: str) -> str:
    """Slice from the first occurrence of start up to the next end marker after it."""
    at = text.index(start)
    tail = text[at:]
    stop = tail.index(end) + len(end)
    return tail[:stop]


# WHY: the C++ library is the single source of truth; Python re-parses its curated_styles() block so
# WHY: the Swift transcription is proven verbatim rather than eyeballed.
def parse_cpp_styles() -> list[dict]:
    text = read(CPP_STYLES)
    start = text.index("const std::vector<CuratedStyle>& curated_styles()")
    end = text.index("const CuratedStyle* find_curated_style")
    block = text[start:end]
    lines = block[block.index("styles = {") + len("styles = {"):].split("\n")
    starts = [i for i, l in enumerate(lines)
              if re.match(r'^\s*\{"[a-z0-9-]+",\s*"[^"]*",\s*$', l)]
    end_marker = next(i for i, l in enumerate(lines) if re.match(r"^\s*\};", l))
    styles: list[dict] = []
    for k, from_line in enumerate(starts):
        to_line = starts[k + 1] if k + 1 < len(starts) else end_marker
        chunk = lines[from_line:to_line]
        head = re.match(r'^\s*\{"([a-z0-9-]+)",\s*"([^"]+)",\s*$', chunk[0])
        desc = re.match(r'^\s*"([^"]*)",\s*$', chunk[1])
        tags = re.match(r'^\s*\{([^}]*)\},\s*([0-9.]+)f,\s*(true|false),\s*$', chunk[2])
        if not (head and desc and tags):
            raise ValueError("curated style parse failed at " + chunk[0])
        ops_text = ""
        for lit in re.finditer(r'"((?:[^"\\]|\\.)*)"', "\n".join(chunk[3:])):
            ops_text += lit.group(1).replace('\\"', '"')
        styles.append({
            "slug": head.group(1),
            "name": head.group(2),
            "description": desc.group(1),
            "scene_tags": re.findall(r'"([^"]+)"', tags.group(1)),
            "skin_weight": float(tags.group(2)),
            "normalizes_temperature": tags.group(3) == "true",
            "ops": json.loads(ops_text),
        })
    return styles


def approx_equal(a, b) -> bool:
    if isinstance(a, bool) or isinstance(b, bool):
        return a is b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return abs(float(a) - float(b)) <= 1e-9
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(approx_equal(x, y) for x, y in zip(a, b))
    if isinstance(a, dict) and isinstance(b, dict):
        return sorted(a) == sorted(b) and all(approx_equal(a[k], b[k]) for k in a)
    return a == b


def swift_harness(td: Path, cpp_styles: list[dict]):
    """Compile SurveyModels.swift + a harness that prints styles and gate behaviour as JSON."""
    td.mkdir(parents=True, exist_ok=True)
    src = td / "main.swift"
    exe = td / "survey_probe"
    src.write_text(SWIFT_HARNESS, encoding="utf-8")
    if exe.exists():
        exe.unlink()
    r = run(["swiftc", "-swift-version", "6", MODEL, src, "-o", exe], timeout=420)
    if not check("survey_models_compile_for_probe", r.returncode == 0,
                 (r.stderr or r.stdout)[-1200:]):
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
    if not check("survey_harness_emits_json", bool(payload), (r.stderr or r.stdout)[-400:]):
        return
    check("survey_harness_exit_zero", r.returncode == 0, f"rc={r.returncode}")
    for name in sorted(k for k in payload if k.startswith("gate_")):
        check("harness_" + name, payload.get(name) is True, str(payload.get(name)))
    check("gate_harness_covered_all_semantics",
          all(payload.get(k) is True for k in (
              "gate_initially_inactive", "gate_begin_returns_new",
              "gate_repeated_begin_is_idempotent", "gate_single_holder_active",
              "gate_overlap_begin", "gate_end_one_keeps_active", "gate_end_last_releases",
              "gate_end_unknown_is_noop", "gate_reset_clears_all",
              "gate_reset_when_idle_is_noop", "gate_stale_holder_cannot_release_others",
              "gate_drain_after_overlap")), "gate semantics")
    check("curated_style_count_eight", payload.get("count") == 8, str(payload.get("count")))
    check("curated_style_ids_unique",
          payload.get("unique_ids") == payload.get("count"), str(payload.get("unique_ids")))
    check("curated_default_style_resolves",
          payload.get("default_lookup_name") == "Clean Natural",
          str(payload.get("default_lookup_name")))
    check("curated_escape_slug_is_not_a_style", payload.get("escape_lookup_is_nil") is True)
    check("curated_unknown_slug_is_nil", payload.get("unknown_lookup_is_nil") is True)
    swift_styles = payload.get("styles") or []
    check("cpp_curated_style_count_eight", len(cpp_styles) == 8, str(len(cpp_styles)))
    check("style_slugs_match_cpp_verbatim",
          [s["slug"] for s in swift_styles] == [s["slug"] for s in cpp_styles],
          f"swift={[s['slug'] for s in swift_styles][:3]}")
    for expected in cpp_styles:
        slug = expected["slug"]
        found = next((s for s in swift_styles if s["slug"] == slug), None)
        if not check(f"style_present_{slug}", found is not None):
            continue
        check(f"style_name_parity_{slug}", found["name"] == expected["name"],
              f"{found['name']} != {expected['name']}")
        check(f"style_description_parity_{slug}",
              found["description"] == expected["description"], found["description"][:60])
        check(f"style_scene_tags_parity_{slug}",
              found["scene_tags"] == expected["scene_tags"], str(found["scene_tags"]))
        check(f"style_skin_weight_parity_{slug}",
              approx_equal(found["skin_weight"], expected["skin_weight"]), str(found["skin_weight"]))
        check(f"style_normalize_parity_{slug}",
              found["normalizes_temperature"] is expected["normalizes_temperature"])
        # WHY: the Swift model carries op + params only; every C++ op is asserted to declare
        # WHY: exactly enabled/op/params with enabled true, so nothing can be dropped silently.
        check(f"style_ops_all_enabled_{slug}",
              all(set(op) == {"op", "enabled", "params"} and op["enabled"] is True
                  for op in expected["ops"]))
        stripped = [{"op": op["op"], "params": op["params"]} for op in expected["ops"]]
        check(f"style_ops_parity_{slug}", approx_equal(found["ops"], stripped),
              f"{[o['op'] for o in found['ops']]} != {[o['op'] for o in expected['ops']]}")
        check(f"style_lookup_{slug}", payload.get("lookup_" + slug) == slug,
              str(payload.get("lookup_" + slug)))


def scrub_gate_checks():
    doc = read(DOC)
    controls = read(CONTROLS)
    canvas = read(CANVAS)
    proto = read(PROTOTYPE)
    workflow = read(WORKFLOW)
    gate = block_of(doc, "    /// MARK: - Interactive Scrub Gate (P22-C)", "    /// MARK: - Computed Helpers")
    check("gate_backed_by_shared_value_type",
          "public private(set) var scrubGate = SurveyScrubGate()" in gate
          and "public var isInteractiveScrubbing: Bool { scrubGate.isActive }" in gate)
    check("gate_begin_calls_set_interactive_scrubbing_true",
          "public func beginInteractiveScrubbing(_ holder: String)" in gate
          and "Self.setInteractiveScrubbing(true)" in gate
          and "Self.activeScrubGateKeys.insert(scrubGateKey(holder))" in gate)
    check("gate_end_releases_only_its_own_key",
          "public func endInteractiveScrubbing(_ holder: String)" in gate
          and "Self.activeScrubGateKeys.remove(scrubGateKey(holder))" in gate
          and "Self.setInteractiveScrubbing(!Self.activeScrubGateKeys.isEmpty)" in gate)
    check("gate_holder_keys_are_per_document",
          "private let scrubGateTag = UUID().uuidString" in gate
          and 'private func scrubGateKey(_ holder: String) -> String { "\\(scrubGateTag)/\\(holder)" }' in gate)
    check("gate_reset_clears_every_holder_of_this_document",
          "public func resetInteractiveScrubbing()" in gate
          and "for holder in scrubGate.holders" in gate
          and "_ = scrubGate.reset()" in gate)
    check("gate_released_on_document_shutdown",
          "resetInteractiveScrubbing()" in block_of(doc, "    public func shutdown() {", "        studio = nil"))
    check("workflow_gate_forwards_c_abi",
          "bt_set_interactive_scrubbing(active)" in workflow
          and "public static func setInteractiveScrubbing(_ active: Bool)" in workflow)

    handler = block_of(controls, "    public var coalesceHandler: (Bool) -> Void {", "    }\n    }\n")
    check("controls_slider_drag_begins_gate",
          "self.beginInteractiveScrubbing(PipeDocument.sliderScrubHolder)" in handler
          and "self.beginCoalescedEdit()" in handler, "slider start")
    check("controls_slider_release_ends_gate",
          "self.endInteractiveScrubbing(PipeDocument.sliderScrubHolder)" in handler
          and "self.endCoalescedEdit()" in handler, "slider end")

    scrub = block_of(canvas, "view.onDirectScrub = { dx, dy, ended in", "        }\n")
    check("canvas_direct_scrub_begins_and_ends_gate",
          "document.beginInteractiveScrubbing(directHolder)" in scrub
          and "document.endInteractiveScrubbing(directHolder)" in scrub
          and "directHolder" in scrub)
    speed = block_of(canvas, "view.onSpeedEditGesture = { began in", "        }\n")
    check("canvas_speed_edit_begins_and_ends_gate",
          "document.beginInteractiveScrubbing(speedHolder)" in speed
          and "document.endInteractiveScrubbing(speedHolder)" in speed
          and "speedHolder" in speed)
    check("canvas_holders_are_per_view",
          'public var directScrubHolder: String { "\\(PipeDocument.canvasScrubHolder)#\\(scrubTag)" }' in canvas
          and 'public var speedEditHolder: String { "\\(PipeDocument.speedEditScrubHolder)#\\(scrubTag)" }' in canvas
          and "private let scrubTag = UUID().uuidString" in canvas
          and "let directHolder = view.directScrubHolder" in canvas
          and "let speedHolder = view.speedEditHolder" in canvas)
    check("canvas_teardown_has_no_reset_all", "resetInteractiveScrubbing" not in canvas)
    check("canvas_teardown_fires_pending_gesture_end",
          "if speedEditGestureActive {" in canvas and "onSpeedEditGesture?(false)" in canvas
          and "if directScrubGestureActive {" in canvas and "onDirectScrub?(0, 0, true)" in canvas)
    check("canvas_speed_edit_begins_once_per_gesture",
          "private func beginSpeedEditGesture()" in canvas
          and "guard !speedEditGestureActive else { return }" in canvas
          and "private func endSpeedEditGesture()" in canvas
          and "guard speedEditGestureActive else { return }" in canvas)
    down = block_of(canvas, "    public override func mouseDown(with event: NSEvent) {", "        switch interactionMode {")
    check("canvas_mouse_down_does_not_end_then_begin_speed_edit",
          "beginSpeedEditGesture()" in down and "onSpeedEditGesture?(false)" not in down,
          "mouseDown fires end-then-start")
    check("canvas_scroll_timer_yields_to_mouse_drag",
          "private func finishScrollSpeedEdit()" in canvas
          and "guard !speedMouseDown else { return }" in canvas)
    speed_key = block_of(canvas, "    public var isSpeedEditing: Bool = false {", "    private var lastSpeedDragY")
    check("canvas_speed_edit_key_release_ends_gesture",
          "didSet {" in speed_key
          and "if !isSpeedEditing, speedEditGestureActive || speedMouseDown {" in speed_key
          and "endSpeedEditGesture()" in speed_key, "mid-drag key release")
    mode = block_of(canvas, "    public var interactionMode: CanvasInteractionMode = .none {", "    public var needsRender")
    check("canvas_interaction_mode_change_ends_direct_scrub",
          "didSet {" in mode
          and "if interactionMode != .directScrub, directScrubGestureActive {" in mode
          and "onDirectScrub?(0, 0, true)" in mode, "mid-drag mode switch")
    up = block_of(canvas, "    public override func mouseUp(with event: NSEvent) {", "    /// Open the speed-edit gesture once")
    check("canvas_mouse_up_ends_any_active_gesture",
          "if speedEditGestureActive {" in up and "if directScrubGestureActive {" in up
          and "endSpeedEditGesture()" in up and "onDirectScrub?(0, 0, true)" in up)

    check("prototype_impact_slider_gates_drag",
          "doc.beginInteractiveScrubbing(PipeDocument.shootImpactScrubHolder)" in proto
          and "doc.endInteractiveScrubbing(PipeDocument.shootImpactScrubHolder)" in proto)
    check("prototype_disappear_resets_gate",
          ".onDisappear {" in proto and "doc.resetInteractiveScrubbing()" in proto)
    view = read(SURVEY_VIEW)
    check("survey_view_has_no_dead_scrub_gate_claim",
          "onScrubbingChanged" not in view and "onScrubbingChanged" not in proto,
          "unused survey scrubbing callback")


def async_drawable_checks():
    canvas = read(CANVAS)
    check("canvas_calls_async_drawable",
          "bt_render_to_texture_async(eng, dstPtr, &stats)" in canvas)
    check("canvas_drains_async_drawable",
          "bt_wait_for_drawable_completion(eng, &drainStats, &errBuf, Int32(errBuf.count))" in canvas)
    draw = block_of(canvas, "    public func draw(in view: MTKView) {", "    /// WHY: bt_wait_for_drawable_completion()")
    check("canvas_drain_precedes_every_synchronous_path",
          "let synchronousPath = !interactiveScrubbing || renderOriginalOnly || isHoldingOriginal" in draw
          and "|| compareMode != .off" in draw
          and "if synchronousPath {" in draw
          and draw.index("drainPendingDrawable(eng: eng)") < draw.index("bt_render_to_texture(eng, dstPtr, &stats)"),
          "drain ordering")
    async_branch = block_of(draw, "        if interactiveScrubbing {", "            return\n        }")
    check("canvas_interactive_branch_is_async_only",
          "bt_render_to_texture_async(eng, dstPtr, &stats)" in async_branch
          and "onStats?(" not in async_branch,
          "commit-time telemetry must not be published")
    check("canvas_marks_pending_async_frame",
          "pendingAsyncDrawable = true" in async_branch
          and "guard pendingAsyncDrawable else { return }" in canvas)
    drain = block_of(canvas, "    private func drainPendingDrawable(eng: OpaquePointer) {", "    public override func viewDidMoveToWindow()")
    check("canvas_drain_publishes_drained_telemetry",
          "onStats?(drainStats)" in drain and "bt_wait_for_drawable_completion" in drain)
    check("canvas_drain_surfaces_failure_to_document",
          "lastDrawableError = message" in drain and "onDrawableError?(message)" in drain
          and "view.onDrawableError = { [weak document] message in" in canvas
          and "document?.lastError = message" in canvas)
    check("canvas_teardown_drains_and_releases",
          "public func teardownCanvas()" in canvas
          and "private func releaseInteractiveState()" in canvas
          and "drainPendingDrawable(eng: eng)" in block_of(canvas, "    private func releaseInteractiveState() {", "    /// Full teardown"))
    check("canvas_disappear_hook_present",
          "public override func viewDidMoveToWindow()" in canvas
          and "if window == nil {" in canvas
          and "releaseInteractiveState()" in canvas)
    check("representable_dismantle_tears_down_canvas",
          "static func dismantleNSView(_ host: CanvasWellHostNSView, coordinator: ())" in canvas
          and "host.canvasView.teardownCanvas()" in canvas)
    check("representable_forces_final_frame_on_gate_change",
          "let wantsAsyncScrub = !renderOriginalOnly && doc.isInteractiveScrubbing" in canvas
          and "if view.interactiveScrubbing != wantsAsyncScrub {" in canvas
          and "triggerRender = true" in canvas)


def survey_style_wiring_checks():
    view = read(SURVEY_VIEW)
    proto = read(PROTOTYPE)
    workflow = read(WORKFLOW)
    model = read(MODEL)
    check("survey_models_expose_style_library",
          "public struct SurveyCuratedStyle" in model
          and "public static let all: [SurveyCuratedStyle]" in model
          and "public static func style(forSlug slug: String)" in model)
    check("survey_models_pure_foundation_with_styles",
          "import Foundation" in model and "import SwiftUI" not in model
          and "import AppKit" not in model)
    check("survey_view_style_picker_over_eight_styles",
          "ForEach(SurveyCuratedStyle.all)" in view
          and "@State private var selectedStyleSlug" in view
          and "onApplyStyle(frame, selectedStyleSlug)" in view
          and "private var curatedStyleControl" in view)
    check("survey_view_style_callback_carries_slug",
          "private let onApplyStyle: (SurveyFrame, String) -> Void" in view)
    check("prototype_passes_chosen_slug",
          "onApplyStyle: { frame, slug in applySurveyStyle(frame, slug: slug) }" in proto
          and "private func applySurveyStyle(_ frame: SurveyFrame, slug: String)" in proto)
    body = block_of(proto, "private func applySurveyStyle(_ frame: SurveyFrame, slug: String)", "    }\n")
    check("apply_survey_style_uses_curated_library", "doc.applyCuratedStyle(slug: slug)" in body,
          body.strip()[:90])
    check("apply_survey_style_has_no_run_auto_grade_stand_in", "runAutoGrade" not in body)

    apply = block_of(workflow, "    public func applyCuratedStyle(slug: String) -> Bool {", "\n    }\n")
    check("workflow_applies_curated_style_live",
          "guard let style = SurveyCuratedStyle.style(forSlug: slug) else {" in apply
          and "installCuratedStyleOp(entry)" in apply
          and "guard pushToEngine() else {" in apply)
    check("workflow_rolls_back_rejected_grade",
          "let before = ops" in apply and "ops = before" in apply
          and "appliedCuratedStyleSlug = beforeSlug" in apply
          and 'showToast("Style failed: \\(message)")' in apply
          and "return false" in apply)
    check("workflow_push_reports_engine_rejection",
          "public func pushToEngine() -> Bool {" in workflow and "return ok" in workflow)
    check("workflow_retires_previous_style_only_when_installed",
          "private func curatedStyleIsInstalled(_ style: SurveyCuratedStyle) -> Bool" in workflow
          and "if let previous, previous.slug != style.slug, curatedStyleIsInstalled(previous) {" in apply)
    check("workflow_retire_drops_retired_style_params",
          "ops[idx].enabled = false" in workflow
          and "for key in entry.params.keys { ops[idx].params.removeValue(forKey: key) }" in workflow
          and "for key in entry.params.keys where nextEntry.params[key] == nil" in workflow)
    install = block_of(workflow, "    private func installCuratedStyleOp(_ entry: SurveyStyleOp) {", "\n    }\n")
    check("workflow_style_install_preserves_undeclared_params",
          "ops[idx].params[key] = value" in install
          and "ops[idx].params = params" not in install, "wholesale param replacement")
    check("workflow_style_install_skips_masked_instance_zero",
          "if let idx = findOpIndex(entry.op, instance: 0), ops[idx].mask == nil {" in install
          and "while used.contains(instance) { instance += 1 }" in install)
    check("workflow_style_slug_cleared_on_load_reset_and_history",
          workflow.count('appliedCuratedStyleSlug = ""') >= 2
          and read(DOC).count('appliedCuratedStyleSlug = ""') >= 2,
          f"workflow={workflow.count(chr(34) + 'appliedCuratedStyleSlug = ' + chr(34) + chr(34) + chr(34))}")
    check("workflow_maps_style_params_to_declarative_json",
          "extension SurveyStyleParam" in workflow
          and "case .number(let value): return .double(value)" in workflow
          and "case .numbers(let values): return .array(values.map { JSONVal.double($0) })" in workflow)


def thumbnail_dedup_checks():
    view = read(SURVEY_VIEW)
    loader = block_of(view, "actor SurveyThumbnailLoader {", "nonisolated static func decodeThumbnail")
    check("thumbnail_loader_has_in_flight_map",
          "private var inFlight: [String: InFlight] = [:]" in loader
          and "private struct InFlight" in loader, "coalescing map")
    check("thumbnail_loader_coalesces_duplicate_requests",
          "if var coalesced = inFlight[key] {" in loader
          and "coalesced.waiters += 1" in loader
          and "inFlight[key] = request" in loader)
    check("thumbnail_loader_reference_counts_waiters",
          "waiters: 1" in loader
          and "if var entry = inFlight[key], entry.id == request.id {" in loader
          and "entry.waiters -= 1" in loader
          and "if entry.waiters <= 0 {" in loader)
    check("thumbnail_loader_shares_one_detached_decode",
          loader.count("Task.detached(priority: .utility)") == 1,
          str(loader.count("Task.detached(priority: .utility)")))
    after_await = loader[loader.index("let data = await request.task.value"):]
    check("thumbnail_loader_post_await_cancellation_check",
          "guard !Task.isCancelled else { return nil }" in after_await
          and after_await.index("Task.isCancelled") < after_await.index("cache[key] = data"),
          "post-await cancel check")
    check("thumbnail_loader_cancelled_hit_returns_immediately",
          "if let hit = cache[key] { return Task.isCancelled ? nil : hit }" in loader
          and "if Task.isCancelled { return nil }" in loader)
    check("thumbnail_loader_does_not_double_append_eviction_order",
          "if cache[key] == nil { insertionOrder.append(key) }" in loader)
    tile = view[view.index("private func loadThumbnail() async {"):]
    check("survey_tile_load_uses_shared_loader",
          "SurveyThumbnailLoader.shared.thumbnail(for: frame.path, maxPixel: 512)" in tile)


def view_typecheck_probe():
    swift_sources = sorted(str(p) for p in (ROOT / "src" / "app").rglob("*.swift"))
    bridging = ROOT / "src" / "bridge" / "bt_desktop_bridging.h"
    check("p22_files_in_typecheck_set",
          all(str(p) in swift_sources for p in
              (DOC, CONTROLS, WORKFLOW, MODEL, CANVAS, SURVEY_VIEW, PROTOTYPE)), "typecheck set")
    cmd = ["swiftc", "-typecheck", "-swift-version", "6", "-I", str(ROOT / "src"),
           "-import-objc-header", str(bridging), *swift_sources]
    r = run(cmd, timeout=900)
    output = (r.stderr or "") + (r.stdout or "")
    check("app_swift6_typecheck_clean", r.returncode == 0, output[-1500:])
    check("app_swift6_typecheck_zero_warnings", "warning:" not in output, output[-600:])


def hygiene_checks():
    banned = ["Depth " + "Anything", "depth_" + "anything", "CL" + "IP", "LFM" + "3"]
    abs_tokens = ["/Us" + "ers/", "/Vol" + "umes/", "/ho" + "me/"]
    hits = []
    for path in (DOC, CONTROLS, WORKFLOW, MODEL, CANVAS, SURVEY_VIEW, PROTOTYPE, SELF):
        text = read(path)
        for token in banned:
            if token in text:
                hits.append(f"{path.name}:banned:{token}")
        for token in abs_tokens:
            if token in text:
                hits.append(f"{path.name}:abs:{token}")
    check("p22_files_carry_no_banned_tokens_or_abs_paths", not hits, str(hits[:4]))


def main():
    cpp_styles = parse_cpp_styles()
    scrub_gate_checks()
    async_drawable_checks()
    survey_style_wiring_checks()
    thumbnail_dedup_checks()
    hygiene_checks()
    swift_harness(TD, cpp_styles)
    view_typecheck_probe()
    print(f"P22-C survey live wiring: {CHECKS_RUN} checks, {len(FAILURES)} failed")
    return 1 if FAILURES else 0


if __name__ == "__main__":
    sys.exit(main())
