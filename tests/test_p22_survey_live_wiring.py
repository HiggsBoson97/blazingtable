#!/usr/bin/env python3
"""P22-C gate — live scrub gating, async drawable, 8 curated styles and thumbnail dedup.

Contract proofs:
  * `PipeDocument.setInteractiveScrubbing(_:)` has live callers on gesture start, gesture end and
    the teardown/cancel escape hatch (`PipeDocument+Controls.swift`, `DarkroomMetalCanvas.swift`,
    `VelocityShootPrototype.swift`), so decisional MLX work pauses during a drag and can never stay
    stuck paused behind a cancelled gesture.
  * `DarkroomMetalCanvas.swift` renders interactive redraws through `bt_render_to_texture_async`
    and folds the engine slot back with `bt_wait_for_drawable_completion` on the final
    non-interactive frame, canvas teardown and window disappear.
  * the 8 curated style slugs/labels/ops in `SurveyModels.swift` match
    `src/core/decisional_crop_styles.cpp` verbatim (parsed from both sides), the survey picker
    passes the chosen slug through `PipeDocument.applyCuratedStyle`, and `applySurveyStyle` no
    longer calls `runAutoGrade`.
  * `SurveyThumbnailLoader` coalesces concurrent decodes for one `(path, maxPixel)` key into a
    single in-flight task and re-checks `Task.isCancelled` after the await before storing/returning.
  * `src/app/` typechecks under Swift 6 with zero warnings or errors.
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


def swift_style_harness(td: Path, cpp_styles: list[dict]):
    """Compile SurveyModels.swift + a harness that prints the Swift style library as JSON."""
    td.mkdir(parents=True, exist_ok=True)
    src = td / "main.swift"
    exe = td / "curated_probe"
    src.write_text(SWIFT_HARNESS, encoding="utf-8")
    if exe.exists():
        exe.unlink()
    r = run(["swiftc", "-swift-version", "6", MODEL, src, "-o", exe], timeout=420)
    if not check("survey_models_compile_for_styles", r.returncode == 0,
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
    if not check("style_harness_emits_json", bool(payload), (r.stderr or r.stdout)[-400:]):
        return
    check("style_harness_exit_zero", r.returncode == 0, f"rc={r.returncode}")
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
        found = next((s for s in swift_styles if s["slug"] == expected["slug"]), None)
        if not check(f"style_present_{expected['slug']}", found is not None):
            continue
        check(f"style_name_parity_{expected['slug']}", found["name"] == expected["name"],
              f"{found['name']} != {expected['name']}")
        check(f"style_description_parity_{expected['slug']}",
              found["description"] == expected["description"], found["description"][:60])
        check(f"style_scene_tags_parity_{expected['slug']}",
              found["scene_tags"] == expected["scene_tags"], str(found["scene_tags"]))
        check(f"style_skin_weight_parity_{expected['slug']}",
              approx_equal(found["skin_weight"], expected["skin_weight"]),
              str(found["skin_weight"]))
        check(f"style_normalize_parity_{expected['slug']}",
              found["normalizes_temperature"] is expected["normalizes_temperature"])
        # WHY: the Swift model carries op + params only; every C++ op is asserted to declare
        # WHY: exactly enabled/op/params with enabled true, so nothing can be dropped silently.
        check(f"style_ops_all_enabled_{expected['slug']}",
              all(set(op) == {"op", "enabled", "params"} and op["enabled"] is True
                  for op in expected["ops"]))
        stripped = [{"op": op["op"], "params": op["params"]} for op in expected["ops"]]
        check(f"style_ops_parity_{expected['slug']}",
              approx_equal(found["ops"], stripped),
              f"{[o['op'] for o in found['ops']]} != {[o['op'] for o in expected['ops']]}")
        check(f"style_lookup_{expected['slug']}",
              payload.get("lookup_" + expected["slug"]) == expected["slug"],
              str(payload.get("lookup_" + expected["slug"])))


def scrub_gate_checks():
    doc = read(DOC)
    controls = read(CONTROLS)
    canvas = read(CANVAS)
    proto = read(PROTOTYPE)
    check("gate_state_is_named_holder_set",
          "public var scrubGateHolders: Set<String> = []" in doc
          and "public var isInteractiveScrubbing: Bool { !scrubGateHolders.isEmpty }" in doc,
          "holder set")
    check("gate_begin_calls_set_interactive_scrubbing_true",
          "func beginInteractiveScrubbing(_ holder: String)" in doc
          and "Self.setInteractiveScrubbing(true)" in doc)
    check("gate_end_calls_set_interactive_scrubbing_on_last_release",
          "func endInteractiveScrubbing(_ holder: String)" in doc
          and "Self.setInteractiveScrubbing(!scrubGateHolders.isEmpty)" in doc)
    check("gate_reset_calls_set_interactive_scrubbing_false",
          "func resetInteractiveScrubbing()" in doc
          and "Self.setInteractiveScrubbing(false)" in doc
          and "scrubGateHolders.removeAll()" in doc)
    check("workflow_gate_forwards_c_abi",
          "bt_set_interactive_scrubbing(active)" in read(WORKFLOW)
          and "public static func setInteractiveScrubbing(_ active: Bool)" in read(WORKFLOW))

    handler = controls[controls.index("public var coalesceHandler"):]
    handler = handler[:handler.index("\n    }\n") + 6]
    check("controls_slider_drag_begins_gate",
          "self.beginCoalescedEdit()" in handler
          and "self.beginInteractiveScrubbing(PipeDocument.sliderScrubHolder)" in handler,
          "slider start")
    check("controls_slider_release_ends_gate",
          "self.endInteractiveScrubbing(PipeDocument.sliderScrubHolder)" in handler
          and "self.endCoalescedEdit()" in handler, "slider end")

    scrub = canvas[canvas.index("view.onDirectScrub = {"):]
    scrub = scrub[:scrub.index("\n        }\n") + 10]
    check("canvas_direct_scrub_begins_gate",
          "document.beginInteractiveScrubbing(PipeDocument.canvasScrubHolder)" in scrub)
    check("canvas_direct_scrub_ends_gate",
          "document.endInteractiveScrubbing(PipeDocument.canvasScrubHolder)" in scrub)
    speed = canvas[canvas.index("view.onSpeedEditGesture = {"):]
    speed = speed[:speed.index("\n        }\n") + 10]
    check("canvas_speed_edit_begins_and_ends_gate",
          "document.beginInteractiveScrubbing(PipeDocument.speedEditScrubHolder)" in speed
          and "document.endInteractiveScrubbing(PipeDocument.speedEditScrubHolder)" in speed)
    check("canvas_teardown_hooks_reset_gate",
          "view.onTeardown = { [weak document] in" in canvas
          and "document?.resetInteractiveScrubbing()" in canvas
          and "onTeardown?()" in canvas)

    check("prototype_impact_slider_gates_drag",
          "doc.beginInteractiveScrubbing(PipeDocument.shootImpactScrubHolder)" in proto
          and "doc.endInteractiveScrubbing(PipeDocument.shootImpactScrubHolder)" in proto)
    check("prototype_survey_scrub_holds_gate",
          "doc.beginInteractiveScrubbing(PipeDocument.surveyScrubHolder)" in proto
          and "doc.endInteractiveScrubbing(PipeDocument.surveyScrubHolder)" in proto)
    check("prototype_disappear_resets_gate",
          ".onDisappear {" in proto and "doc.resetInteractiveScrubbing()" in proto)
    check("survey_view_scrub_callback_wired",
          "onScrubbingChanged: ((Bool) -> Void)?" in read(SURVEY_VIEW)
          and ".onChange(of: state.isScrubbingActive) { _, active in onScrubbingChanged?(active) }"
          in read(SURVEY_VIEW))


def async_drawable_checks():
    canvas = read(CANVAS)
    check("canvas_calls_async_drawable",
          "bt_render_to_texture_async(eng, dstPtr, &stats)" in canvas)
    check("canvas_drains_async_drawable",
          "bt_wait_for_drawable_completion(eng, &drainStats, &errBuf, Int32(errBuf.count))" in canvas)
    draw = canvas[canvas.index("public func draw(in view: MTKView)"):]
    draw = draw[:draw.index("private func drainPendingDrawable")]
    check("canvas_drains_before_non_interactive_frame",
          "if !interactiveScrubbing {" in draw and "drainPendingDrawable(eng: eng)" in draw)
    check("canvas_interactive_branch_is_async",
          "if interactiveScrubbing {" in draw
          and draw.count("bt_render_to_texture_async(eng, dstPtr, &stats)") == 1
          and draw.count("bt_render_to_texture(eng, dstPtr, &stats)") >= 1)
    check("canvas_marks_pending_async_frame",
          "pendingAsyncDrawable = true" in canvas and "guard pendingAsyncDrawable else { return }" in canvas)
    check("canvas_teardown_drains_and_releases",
          "public func teardownCanvas()" in canvas
          and "private func releaseInteractiveState()" in canvas
          and "drainPendingDrawable(eng: eng)" in canvas)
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
    body = proto[proto.index("private func applySurveyStyle(_ frame: SurveyFrame, slug: String)"):]
    body = body[:body.index("\n    }\n") + 6]
    check("apply_survey_style_uses_curated_library", "doc.applyCuratedStyle(slug: slug)" in body,
          body.strip()[:90])
    check("apply_survey_style_has_no_run_auto_grade_stand_in", "runAutoGrade" not in body)
    check("workflow_applies_curated_style_live",
          "public func applyCuratedStyle(slug: String) -> Bool" in workflow
          and "guard let style = SurveyCuratedStyle.style(forSlug: slug) else {" in workflow
          and "ops[idx].params = params" in workflow
          and "pushToEngine()" in workflow)
    check("workflow_retires_previous_style_ops",
          "let retired = SurveyCuratedStyle.style(forSlug: appliedCuratedStyleSlug)?.ops ?? []" in workflow
          and "ops[idx].enabled = false" in workflow)
    check("workflow_maps_style_params_to_declarative_json",
          "extension SurveyStyleParam" in workflow
          and "case .number(let value): return .double(value)" in workflow
          and "case .numbers(let values): return .array(values.map { JSONVal.double($0) })" in workflow)


def thumbnail_dedup_checks():
    view = read(SURVEY_VIEW)
    loader = view[view.index("actor SurveyThumbnailLoader"):]
    loader = loader[:loader.index("nonisolated static func decodeThumbnail")]
    check("thumbnail_loader_has_in_flight_map",
          "private var inFlight: [String: InFlight] = [:]" in loader
          and "private struct InFlight" in loader, "coalescing map")
    check("thumbnail_loader_coalesces_duplicate_requests",
          "if let coalesced = inFlight[key] {" in loader
          and "inFlight[key] = request" in loader
          and "if inFlight[key]?.id == request.id { inFlight[key] = nil }" in loader)
    check("thumbnail_loader_shares_one_detached_decode",
          loader.count("Task.detached(priority: .utility)") == 1,
          str(loader.count("Task.detached(priority: .utility)")))
    await_line = loader.index("let data = await request.task.value")
    after_await = loader[await_line:]
    check("thumbnail_loader_post_await_cancellation_check",
          "guard !Task.isCancelled else { return nil }" in after_await
          and after_await.index("Task.isCancelled")
          < after_await.index("cache[key] = data"), "post-await cancel check")
    check("thumbnail_loader_skips_cache_on_cancelled_hit",
          "if let hit = cache[key], !Task.isCancelled { return hit }" in loader)
    tile = view[view.index("private func loadThumbnail() async {"):]
    check("survey_tile_load_uses_shared_loader",
          "SurveyThumbnailLoader.shared.thumbnail(for: frame.path, maxPixel: 512)" in tile)


def view_typecheck_probe():
    swift_sources = sorted(str(p) for p in (ROOT / "src" / "app").rglob("*.swift"))
    bridging = ROOT / "src" / "bridge" / "bt_desktop_bridging.h"
    check("p22_files_in_typecheck_set",
          all(str(p) in swift_sources for p in
              (DOC, CONTROLS, WORKFLOW, MODEL, CANVAS, SURVEY_VIEW, PROTOTYPE)),
          "typecheck set")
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
    check("set_interactive_scrubbing_callers_present",
          all(token in read(DOC) for token in (
              "Self.setInteractiveScrubbing(true)",
              "Self.setInteractiveScrubbing(!scrubGateHolders.isEmpty)",
              "Self.setInteractiveScrubbing(false)")))


def main():
    cpp_styles = parse_cpp_styles()
    scrub_gate_checks()
    async_drawable_checks()
    survey_style_wiring_checks()
    thumbnail_dedup_checks()
    hygiene_checks()
    swift_style_harness(TD, cpp_styles)
    view_typecheck_probe()
    print(f"P22-C survey live wiring: {CHECKS_RUN} checks, {len(FAILURES)} failed")
    return 1 if FAILURES else 0


if __name__ == "__main__":
    sys.exit(main())
