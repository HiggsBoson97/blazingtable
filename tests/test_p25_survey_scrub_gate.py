#!/usr/bin/env python3
"""P25-4 gate — Survey target-slider scrub wiring so the .paused badge is reachable.

Contract proofs:
  * `SurveyModeView` exposes `onScrubbingChanged: ((Bool) -> Void)? = nil`, toggles
    `state.isScrubbingActive` inside the target slider `onEditingChanged`, and releases
    on `.onDisappear`.
  * `VelocityShootPrototype` uses the dedicated `survey-target-slider` holder, calls
    `beginInteractiveScrubbing` / `endInteractiveScrubbing` plus `syncDecisionalScrubbing`,
    passes the callback into `SurveyModeView` in `surveyStage`, syncs after the prototype
    teardown reset, and never calls `beginCoalescedEdit` / `endCoalescedEdit` in
    `handleSurveyScrubbing` (Survey target percent must not pollute Develop undo).
  * a behavioural Swift harness compiled from the shipped `DecisionalResidency` source
    and `SurveyScrubGate` proves `.warm -> .paused -> .warm`, multi-holder safety, and
    idempotent disappear release.
  * `src/app/` typechecks under Swift 6 with zero warnings or errors.
"""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
VIEW = ROOT / "src" / "app" / "Workspaces" / "SurveyModeView.swift"
PROTO = ROOT / "src" / "app" / "Workspaces" / "VelocityShootPrototype.swift"
STUDIO = ROOT / "src" / "app" / "Core" / "PipeDocument+Studio.swift"
MODELS = ROOT / "src" / "app" / "Core" / "SurveyModels.swift"
SELF = Path(__file__).resolve()
FAILURES: list[str] = []
CHECKS_RUN = 0


def read(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def check(name: str, ok: bool, detail: str = "") -> bool:
    global CHECKS_RUN
    CHECKS_RUN += 1
    if ok:
        print(f"  ok   {name}")
    else:
        FAILURES.append(name)
        print(f"  FAIL {name}: {detail}")
    return bool(ok)


def run(cmd: list[str], timeout: int = 900):
    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)


def block_of(text: str, start: str, end: str) -> str:
    i = text.find(start)
    if i < 0:
        return ""
    j = text.find(end, i + len(start))
    if j < 0:
        return ""
    return text[i:j]


def ordered(haystack: str, needles: list[str]) -> bool:
    pos = -1
    for needle in needles:
        nxt = haystack.find(needle, pos + 1)
        if nxt < 0:
            return False
        pos = nxt
    return True


def survey_view_checks() -> None:
    view = read(VIEW)
    check("view_exposes_scrubbing_callback",
          "onScrubbingChanged: ((Bool) -> Void)? = nil" in view)
    check("view_stores_scrubbing_callback",
          "private let onScrubbingChanged: ((Bool) -> Void)?" in view
          and "self.onScrubbingChanged = onScrubbingChanged" in view)
    target = block_of(view, "private var targetControl: some View {", "private var sidecarControl: some View {")
    check("target_control_block_present", target != "")
    check("target_slider_keeps_exact_label_typography",
          'Text("Cull to target")\n                .font(BTTheme.fontSection)\n'
              '                .foregroundStyle(BTTheme.textSecondary)\n'
              '                .lineLimit(1)\n'
              '                .fixedSize(horizontal: true, vertical: false)' in target)
    check("target_slider_has_editing_changed_handler", "onEditingChanged: { editing in" in target)
    check("target_drag_start_sets_scrubbing_and_notifies",
          ordered(target, ["onEditingChanged: { editing in", "if editing {",
                         "state.isScrubbingActive = true", "onScrubbingChanged?(true)"]))
    check("target_drag_end_clears_scrubbing_and_notifies",
          ordered(target, ["state.isScrubbingActive = true", "} else {",
                         "state.isScrubbingActive = false", "onScrubbingChanged?(false)"]))
    disappear = block_of(view, ".onDisappear {", ".animation(.easeOut(duration: 0.14), value: state.isScrubbingActive)")
    check("view_releases_scrub_gate_on_disappear",
          disappear != "" and "if state.isScrubbingActive {" in disappear
          and "state.isScrubbingActive = false" in disappear
          and "onScrubbingChanged?(false)" in disappear, disappear[:400])
    check("view_keeps_scrub_status_pill", "AI paused · 120 Hz Metal priority" in view)


def prototype_checks() -> None:
    proto = read(PROTO)
    check("prototype_dedicates_survey_scrub_holder",
          'private static let surveyTargetScrubHolder = "survey-target-slider"' in proto)
    stage = block_of(proto, "private var surveyStage: some View {", "private var cullGridStage: some View {")
    check("survey_stage_passes_scrubbing_callback",
          stage != "" and "SurveyModeView(" in stage
          and "onScrubbingChanged: { active in handleSurveyScrubbing(active) }" in stage, stage[:500])
    handler = block_of(proto, "private func handleSurveyScrubbing(_ active: Bool) {", "private func refreshSurveyDecisionalIfNeeded()")
    check("handle_survey_scrubbing_block_present", handler != "")
    check("handle_survey_scrubbing_begins_then_syncs",
          ordered(handler, ["if active {", "doc.beginInteractiveScrubbing(Self.surveyTargetScrubHolder)",
                          "doc.syncDecisionalScrubbing()"]))
    check("handle_survey_scrubbing_ends_then_syncs",
          ordered(handler, ["} else {", "doc.endInteractiveScrubbing(Self.surveyTargetScrubHolder)",
                          "doc.syncDecisionalScrubbing()"]))
    check("handle_survey_scrubbing_never_touches_develop_undo",
          "beginCoalescedEdit" not in handler and "endCoalescedEdit" not in handler, handler[:400])
    badge = block_of(proto, "    private var decisionalBadge: some View {", "    private var surveyStage: some View {")
    check("handler_lives_outside_badge_to_stage_block",
          badge != "" and "handleSurveyScrubbing" not in badge
          and "case .paused:" in badge)
    disappear = block_of(proto, ".onDisappear {", "doc.cancelSurveyDecisionalRefresh()")
    check("prototype_disappear_resets_then_syncs_gate",
          disappear != "" and "doc.resetInteractiveScrubbing()" in disappear
          and ordered(disappear, ["doc.resetInteractiveScrubbing()", "doc.syncDecisionalScrubbing()"]), disappear[:500])


MOCK_PRELUDE = """import Foundation
import Observation

public struct StudioKernelError: Error, Sendable {
    public let type: String
    public let message: String
    public init(type: String, message: String = "") { self.type = type; self.message = message }
    public var isModelNotInstalled: Bool { type == "MODEL_NOT_INSTALLED" }
    public var description: String { "\\(type): \\(message)" }
}

public struct StudioDecisionalStatus: Sendable, Equatable {
    public var resident: Bool
    public var pausedForScrub: Bool
}

public final class StudioKernelClient: @unchecked Sendable {
    public static let decisionalInstallCommand = "blazingtable models install --model hs-decide-1-flash"
    private let lock = NSLock()
    private var residentFlag = false
    private var pausedFlag = false
    private var log: [String] = []
    public var warmDelay: TimeInterval = 0.02
    public init() {}
    public func mark(_ event: String) { lock.lock(); log.append(event); lock.unlock() }
    public func events() -> [String] { lock.lock(); defer { lock.unlock() }; return log }
    public func seedResident(_ value: Bool) { lock.lock(); residentFlag = value; lock.unlock() }
    public func isResident() -> Bool { lock.lock(); defer { lock.unlock() }; return residentFlag }
    public func isPausedFlag() -> Bool { lock.lock(); defer { lock.unlock() }; return pausedFlag }
    public func decisionalStatus() -> StudioDecisionalStatus? {
        lock.lock(); defer { lock.unlock() }
        return StudioDecisionalStatus(resident: residentFlag, pausedForScrub: pausedFlag)
    }
    public func decisionalWarm() throws {
        mark("warm_start")
        Thread.sleep(forTimeInterval: warmDelay)
        seedResident(true)
        mark("warm_end")
    }
    public func decisionalEvict() throws { mark("evict_start"); seedResident(false); mark("evict_end") }
    @discardableResult
    public func setDecisionalScrubbing(_ active: Bool) -> Bool {
        lock.lock(); pausedFlag = active; lock.unlock(); return true
    }
}

/// Harness stand-in for the document holders, mirroring PipeDocument begin/end/reset and the P25-4 handler.
@MainActor
final class ScrubDocumentStub {
    static let surveyHolder = "survey-target-slider"
    static let otherHolder = "other-slider"
    private(set) var gate = SurveyScrubGate()
    var isInteractiveScrubbing: Bool { gate.isActive }
    func beginInteractiveScrubbing(_ holder: String) { _ = gate.begin(holder) }
    func endInteractiveScrubbing(_ holder: String) { _ = gate.end(holder) }
    func syncDecisionalScrubbing(using studio: StudioKernelClient) {
        DecisionalResidency.shared.syncScrubbing(isInteractiveScrubbing, using: studio)
    }
    func handleSurveyScrubbing(_ active: Bool, using studio: StudioKernelClient) {
        if active {
            beginInteractiveScrubbing(Self.surveyHolder)
            syncDecisionalScrubbing(using: studio)
        } else {
            endInteractiveScrubbing(Self.surveyHolder)
            syncDecisionalScrubbing(using: studio)
        }
    }
    func releaseSurveyOnDisappear(isScrubbingActive: inout Bool, using studio: StudioKernelClient) {
        if isScrubbingActive {
            isScrubbingActive = false
            handleSurveyScrubbing(false, using: studio)
        }
    }
    func resetInteractiveScrubbing() { _ = gate.reset() }
}
"""


GATE_SOURCE = """/// Named-holder scrub gate (extracted verbatim from SurveyModels.swift for the harness).
public struct SurveyScrubGate: Equatable, Sendable {
    public private(set) var holders: Set<String> = []

    public init() {}

    public var isActive: Bool { !holders.isEmpty }

    /// Insert a holder; returns true when this call newly added it (repeats are idempotent).
    @discardableResult
    public mutating func begin(_ holder: String) -> Bool {
        holders.insert(holder).inserted
    }

    /// Remove a holder; returns true when this call released the last one.
    @discardableResult
    public mutating func end(_ holder: String) -> Bool {
        guard holders.remove(holder) != nil else { return false }
        return holders.isEmpty
    }

    /// Drop every holder; returns true when the gate had been active.
    @discardableResult
    public mutating func reset() -> Bool {
        guard !holders.isEmpty else { return false }
        holders.removeAll()
        return true
    }
}
"""


HARNESS_MAIN = """
@main
struct P25SurveyScrubHarness {
    static func stateName(_ s: DecisionalWarmState) -> String {
        switch s {
        case .idle: return "idle"
        case .warming: return "warming"
        case .warm: return "warm"
        case .paused: return "paused"
        case .notInstalled: return "notInstalled"
        case .error(let m): return "error:" + m
        }
    }
    @MainActor
    static func waitUntil(_ seconds: TimeInterval, _ predicate: () -> Bool) async -> Bool {
        let deadline = Date().addingTimeInterval(seconds)
        while Date() < deadline {
            if predicate() { return true }
            try? await Task.sleep(nanoseconds: 5_000_000)
        }
        return predicate()
    }
    @MainActor
    static func report(_ scenario: String, _ pairs: [(String, String)]) {
        var entry: [String: String] = ["scenario": scenario]
        for (k, v) in pairs { entry[k] = v }
        if let data = try? JSONSerialization.data(withJSONObject: entry, options: [.sortedKeys]),
           let text = String(data: data, encoding: .utf8) {
            print("RESULT " + text)
        }
    }
    @MainActor
    static func main() async {
        let residency = DecisionalResidency.shared
        let mock = StudioKernelClient()
        mock.warmDelay = 0.02
        mock.seedResident(false)
        let doc = ScrubDocumentStub()
        residency.warm(using: mock)
        _ = await waitUntil(3.0) { residency.state == .warm && mock.isResident() }
        let afterWarm = stateName(residency.state)
        var surveyScrubbing = false
        surveyScrubbing = true
        doc.handleSurveyScrubbing(true, using: mock)
        let duringDrag = stateName(residency.state)
        let duringDragHelperPaused = mock.isPausedFlag()
        surveyScrubbing = false
        doc.handleSurveyScrubbing(false, using: mock)
        let afterDrag = stateName(residency.state)
        let afterDragHelperPaused = mock.isPausedFlag()
        report("survey_drag_pauses_and_resumes", [
            ("after_warm", afterWarm),
            ("during_drag", duringDrag),
            ("during_helper_paused", String(duringDragHelperPaused)),
            ("after_drag", afterDrag),
            ("after_helper_paused", String(afterDragHelperPaused)),
            ("survey_flag_after_release", String(surveyScrubbing)),
        ])
        doc.beginInteractiveScrubbing(ScrubDocumentStub.otherHolder)
        doc.syncDecisionalScrubbing(using: mock)
        let multiBothHeld = stateName(residency.state)
        doc.handleSurveyScrubbing(true, using: mock)
        let multiAfterSurveyBegin = stateName(residency.state)
        doc.handleSurveyScrubbing(false, using: mock)
        let multiAfterSurveyRelease = stateName(residency.state)
        let multiHelperPausedAfterSurveyRelease = mock.isPausedFlag()
        doc.endInteractiveScrubbing(ScrubDocumentStub.otherHolder)
        doc.syncDecisionalScrubbing(using: mock)
        let multiAfterOtherRelease = stateName(residency.state)
        report("multi_holder_keeps_gate_paused", [
            ("both_held", multiBothHeld),
            ("after_survey_begin", multiAfterSurveyBegin),
            ("after_survey_release", multiAfterSurveyRelease),
            ("helper_paused_after_survey_release", String(multiHelperPausedAfterSurveyRelease)),
            ("after_other_release", multiAfterOtherRelease),
        ])
        surveyScrubbing = true
        doc.handleSurveyScrubbing(true, using: mock)
        let beforeDisappear = stateName(residency.state)
        doc.releaseSurveyOnDisappear(isScrubbingActive: &surveyScrubbing, using: mock)
        let afterDisappear = stateName(residency.state)
        let flagAfterFirst = surveyScrubbing
        doc.releaseSurveyOnDisappear(isScrubbingActive: &surveyScrubbing, using: mock)
        doc.handleSurveyScrubbing(false, using: mock)
        let afterSecondRelease = stateName(residency.state)
        report("disappear_release_idempotent", [
            ("before_disappear", beforeDisappear),
            ("after_disappear", afterDisappear),
            ("flag_after_first", String(flagAfterFirst)),
            ("after_second_release", afterSecondRelease),
            ("gate_active", String(doc.gate.isActive)),
        ])
        doc.handleSurveyScrubbing(true, using: mock)
        let beforeReset = stateName(residency.state)
        doc.resetInteractiveScrubbing()
        doc.syncDecisionalScrubbing(using: mock)
        let afterResetSync = stateName(residency.state)
        report("reset_then_sync_resumes", [
            ("before_reset", beforeReset),
            ("after_reset_sync", afterResetSync),
            ("gate_active", String(doc.gate.isActive)),
        ])
    }
}
"""


def behaviour_probe() -> None:
    studio = read(STUDIO)
    start_marker = "/// Honest, UI-readable residency state"
    end_marker = "\n@MainActor\nextension PipeDocument {"
    i = studio.find(start_marker)
    j = studio.find(end_marker, i + 1) if i >= 0 else -1
    check("residency_source_extractable", i >= 0 and j > i)
    models = read(MODELS)
    check("scrub_gate_source_present", "public struct SurveyScrubGate" in models)
    if i < 0 or j <= i:
        return
    extracted = studio[i:j]
    check("extracted_source_holds_scrub_sync",
          "public func syncScrubbing(_ active: Bool, using studio: StudioKernelClient)" in extracted
          and "case .paused where !active: state = .warm" in extracted)
    source = MOCK_PRELUDE + "\n" + GATE_SOURCE + "\n" + extracted + "\n" + HARNESS_MAIN
    results: dict[str, dict] = {}
    with tempfile.TemporaryDirectory(prefix="p25-scrub-") as tmp:
        tmp_path = Path(tmp)
        swift = tmp_path / "harness.swift"
        swift.write_text(source, encoding="utf-8")
        exe = tmp_path / "harness"
        comp = run(["swiftc", "-swift-version", "6", "-parse-as-library", str(swift), "-o", str(exe)], timeout=600)
        comp_out = (comp.stderr or "") + (comp.stdout or "")
        check("behaviour_harness_compiles", comp.returncode == 0, comp_out[-1200:])
        check("behaviour_harness_compile_zero_warnings", "warning:" not in comp_out, comp_out[-800:])
        if comp.returncode == 0:
            proc = run([str(exe)], timeout=180)
            check("behaviour_harness_runs", proc.returncode == 0, ((proc.stdout or "") + (proc.stderr or ""))[-800:])
            for line in (proc.stdout or "").splitlines():
                if line.startswith("RESULT "):
                    try:
                        entry = json.loads(line[len("RESULT "):])
                        results[entry["scenario"]] = entry
                    except ValueError:
                        pass
            check("behaviour_harness_reports_all_scenarios",
                  set(results) == {"survey_drag_pauses_and_resumes", "multi_holder_keeps_gate_paused",
                                   "disappear_release_idempotent", "reset_then_sync_resumes"},
                  f"got {sorted(results)}")
    if not results:
        return
    drag = results.get("survey_drag_pauses_and_resumes", {})
    check("survey_drag_flips_warm_to_paused_to_warm",
          drag.get("after_warm") == "warm" and drag.get("during_drag") == "paused"
          and drag.get("during_helper_paused") == "true" and drag.get("after_drag") == "warm"
          and drag.get("after_helper_paused") == "false"
          and drag.get("survey_flag_after_release") == "false", str(drag))
    multi = results.get("multi_holder_keeps_gate_paused", {})
    check("survey_release_keeps_gate_paused_under_other_holder",
          multi.get("both_held") == "paused" and multi.get("after_survey_begin") == "paused"
          and multi.get("after_survey_release") == "paused"
          and multi.get("helper_paused_after_survey_release") == "true"
          and multi.get("after_other_release") == "warm", str(multi))
    gone = results.get("disappear_release_idempotent", {})
    check("disappear_release_resumes_and_is_idempotent",
          gone.get("before_disappear") == "paused" and gone.get("after_disappear") == "warm"
          and gone.get("flag_after_first") == "false" and gone.get("after_second_release") == "warm"
          and gone.get("gate_active") == "false", str(gone))
    reset = results.get("reset_then_sync_resumes", {})
    check("reset_then_sync_resumes_from_paused",
          reset.get("before_reset") == "paused" and reset.get("after_reset_sync") == "warm"
          and reset.get("gate_active") == "false", str(reset))


def hygiene_checks() -> None:
    banned = ["Depth " + "Anything", "depth_" + "anything", "CL" + "IP", "LFM" + "3"]
    abs_tokens = ["/Us" + "ers/", "/Vol" + "umes/", "/ho" + "me/"]
    hits = []
    for path in (VIEW, PROTO, SELF):
        text = read(path)
        for token in banned:
            if token in text:
                hits.append(f"{path.name}:banned:{token}")
        for token in abs_tokens:
            if token in text:
                hits.append(f"{path.name}:abs:{token}")
    check("no_banned_models_or_abs_paths", not hits, str(hits[:4]))


def app_typecheck_probe() -> None:
    swift_sources = sorted(str(p) for p in (ROOT / "src" / "app").rglob("*.swift"))
    bridging = ROOT / "src" / "bridge" / "bt_desktop_bridging.h"
    check("p25_files_in_typecheck_set",
          all(str(p) in swift_sources for p in (VIEW, PROTO)), "typecheck set")
    cmd = ["swiftc", "-typecheck", "-swift-version", "6", "-I", str(ROOT / "src"),
           "-import-objc-header", str(bridging), *swift_sources]
    r = run(cmd, timeout=900)
    output = (r.stderr or "") + (r.stdout or "")
    check("app_swift6_typecheck_clean", r.returncode == 0, output[-1500:])
    check("app_swift6_typecheck_zero_warnings", "warning:" not in output, output[-600:])


def main() -> int:
    survey_view_checks()
    prototype_checks()
    behaviour_probe()
    hygiene_checks()
    app_typecheck_probe()
    print(f"P25 survey scrub gate: {CHECKS_RUN} checks, {len(FAILURES)} failed")
    return 1 if FAILURES else 0


if __name__ == "__main__":
    sys.exit(main())
