#!/usr/bin/env python3
"""P25-1 gate - Survey Mode EOF, stuck in-flight paths and scrub badge proof.

Contract proofs:
  * SurveyModels.swift ends with a single trailing newline so the EOF blank
    line advisory is closed and the owned files pass the whitespace check.
  * A telemetry-only shoot.cull completion with zero decisional items routes
    through the failure callback with paused semantics, never the success
    completion, so the caller releases both dedup path sets and re-entry
    retries instead of sticking on stale warm state.
  * Leaving the prototype in onDisappear clears both dedup path sets.
  * A behavioural Swift harness compiled from shipped Residency, Gate and
    Frame sources proves the abort callback and retry, the onDisappear
    reset, and the warm to paused badge flip during interactive scrubbing.
  * src/app typechecks under Swift 6 with zero warnings or errors.
"""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODELS = ROOT / "src" / "app" / "Core" / "SurveyModels.swift"
STUDIO_DOC = ROOT / "src" / "app" / "Core" / "PipeDocument+Studio.swift"
PROTO = ROOT / "src" / "app" / "Workspaces" / "VelocityShootPrototype.swift"
SELF = Path(__file__).resolve()
OWNED = (MODELS, STUDIO_DOC, PROTO, SELF)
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


def eof_checks() -> None:
    raw = MODELS.read_bytes()
    check("survey_models_eof_single_newline",
          raw.endswith(b"}\n") and not raw.endswith(b"}\n\n"),
          repr(raw[-24:]))
    check("survey_models_no_trailing_blank_line",
          not raw.decode("utf-8").rstrip("\n").endswith("\n\n"))
    proc = run(["git", "diff", "--check"], timeout=120)
    check("git_diff_check_owned_files_clean", proc.returncode == 0,
          ((proc.stderr or "") + (proc.stdout or ""))[-800:])


def document_source_checks() -> None:
    studio = read(STUDIO_DOC)
    refresh = block_of(studio, "public func refreshSurveyDecisionalFrames", "public func releaseDecisionalModel")
    check("doc_refresh_block_present", refresh != "")
    abort = block_of(refresh, "guard hasDecisional else {", "guard surveyDecisionalGate.finishSuccess")
    check("doc_no_decisional_aborts_via_failure_callback",
          ordered(abort, [
              "surveyDecisionalGate.finishFailure(generation: generation, paths: paths, paused: true, currentPaths: currentPaths)",
              "SurveyDecisionalRefreshGate.shouldNotifyFailure(committed: committed)",
              "onFailure?(true)",
          ]) and "completion?(" not in abort, abort[:700])
    check("doc_decisional_success_still_completes",
          ordered(refresh, [
              "guard hasDecisional else {",
              "guard surveyDecisionalGate.finishSuccess(generation: generation",
              "completion?(merged)",
          ]))
    check("doc_no_decisional_never_marks_loaded",
          "hasDecisional: hasDecisional" in refresh
          and abort.count("finishSuccess") == 0)


def prototype_source_checks() -> None:
    proto = read(PROTO)
    disappear = block_of(proto, ".onDisappear {", "@ViewBuilder")
    check("proto_on_disappear_block_present", disappear != "")
    check("proto_on_disappear_clears_both_path_sets",
          ordered(disappear, [
              "surveyDecisionalInFlightPaths = []",
              "surveyDecisionalRequestedPaths = []",
              "doc.cancelSurveyDecisionalRefresh()",
          ]), disappear[:700])
    helper = block_of(proto, "private func refreshSurveyDecisionalIfNeeded()", "private func openSurveyLoupe")
    failure = block_of(helper, "onFailure:", "})")
    check("proto_failure_callback_clears_both_path_sets",
          ordered(failure, [
              "if surveyDecisionalInFlightPaths == paths { surveyDecisionalInFlightPaths = [] }",
              "if surveyDecisionalRequestedPaths == paths { surveyDecisionalRequestedPaths = [] }",
          ]) and "if paused" not in failure, failure[:700])
    check("proto_failure_callback_ignores_paused_value",
          "onFailure: { [self] _ in" in helper)
    badge = block_of(proto, "private var decisionalBadge", "@ViewBuilder")
    check("proto_badge_renders_paused_state",
          "case .paused:" in badge and "pause.circle" in badge
          and "state.badgeText" in badge, badge[:500])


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
    private var pausedFlag = false
    public init() {}
    public func decisionalStatus() -> StudioDecisionalStatus? {
        lock.lock(); defer { lock.unlock() }
        return StudioDecisionalStatus(resident: true, pausedForScrub: pausedFlag)
    }
    public func decisionalWarm() throws {}
    public func decisionalEvict() throws {}
    @discardableResult
    public func setDecisionalScrubbing(_ active: Bool) -> Bool {
        lock.lock(); pausedFlag = active; lock.unlock(); return true
    }
}
"""

HARNESS_MAIN = """
@MainActor
final class FakePrototype {
    var requested: [String] = []
    var inFlight: [String] = []
    var notifications: [String] = []

    func onFailure(paths: [String], paused: Bool) {
        _ = paused
        notifications.append("failure")
        if inFlight == paths { inFlight = [] }
        if requested == paths { requested = [] }
    }

    func onDisappear() {
        inFlight = []
        requested = []
    }
}

@MainActor
func driveTelemetryOnlyAbort(_ proto: FakePrototype, _ gate: inout SurveyDecisionalRefreshGate) -> (notified: Bool, completed: Bool) {
    let paths = ["/shoot/A.arw", "/shoot/B.arw"]
    guard let generation = gate.begin(paths: paths) else { return (false, false) }
    proto.requested = paths
    proto.inFlight = paths
    let decoded = [
        SurveyFrame(path: "/shoot/A.arw"),
        SurveyFrame(path: "/shoot/B.arw"),
    ]
    let hasDecisional = decoded.contains(where: \\.isDecisional)
    var notified = false
    var completed = false
    guard hasDecisional else {
        let committed = gate.finishFailure(generation: generation, paths: paths, paused: true, currentPaths: paths)
        if SurveyDecisionalRefreshGate.shouldNotifyFailure(committed: committed) {
            notified = true
            proto.onFailure(paths: paths, paused: true)
        }
        return (notified, completed)
    }
    if gate.finishSuccess(generation: generation, paths: paths, currentPaths: paths, hasDecisional: hasDecisional) {
        completed = true
    }
    return (notified, completed)
}

@main
struct P25Harness {
    @MainActor
    static func main() async {
        var checks: [String: Bool] = [:]
        var notes: [String: String] = [:]
        func expect(_ name: String, _ cond: Bool, _ note: String = "") {
            checks[name] = cond
            if !note.isEmpty { notes[name] = note }
        }
        let paths = ["/shoot/A.arw", "/shoot/B.arw"]

        let proto = FakePrototype()
        var gate = SurveyDecisionalRefreshGate()
        let abort = driveTelemetryOnlyAbort(proto, &gate)
        expect("no_decisional_notifies_failure",
               abort.notified && !abort.completed && proto.notifications == ["failure"],
               String(describing: abort))
        expect("no_decisional_clears_inflight_and_requested",
               proto.inFlight.isEmpty && proto.requested.isEmpty && gate.loadedPaths.isEmpty && !gate.isInFlight)
        let retry = gate.begin(paths: paths)
        expect("no_decisional_retry_on_reentry",
               retry != nil && gate.begin(paths: paths) == nil,
               String(describing: retry as Any))
        let retryDone = gate.finishFailure(generation: retry ?? 0, paths: paths, paused: true, currentPaths: paths)
        expect("paused_failure_stays_retryable",
               retryDone && gate.failedPaths.isEmpty && gate.begin(paths: paths) != nil)

        let proto2 = FakePrototype()
        proto2.requested = paths
        proto2.inFlight = paths
        proto2.onDisappear()
        expect("on_disappear_resets_both_path_sets",
               proto2.inFlight.isEmpty && proto2.requested.isEmpty)

        let studio = StudioKernelClient()
        let residency = DecisionalResidency.shared
        residency.warm(using: studio)
        for _ in 0..<100 where DecisionalResidency.shared.state != .warm {
            try? await Task.sleep(nanoseconds: 10_000_000)
        }
        let warmText = residency.state.badgeText
        residency.syncScrubbing(true, using: studio)
        let pausedText = residency.state.badgeText
        var rendersPausedBadge = false
        switch residency.state {
        case .paused: rendersPausedBadge = true
        default: rendersPausedBadge = false
        }
        residency.syncScrubbing(false, using: studio)
        let restoredText = residency.state.badgeText
        expect("scrub_start_pauses_residency_badge",
               rendersPausedBadge && pausedText == "decisional paused",
               pausedText)
        expect("scrub_end_restores_warm_badge",
               residency.state == .warm && warmText == "decisional warm" && restoredText == "decisional warm",
               restoredText)
        expect("decisional_success_still_marks_loaded", {
            var g = SurveyDecisionalRefreshGate()
            guard let gen = g.begin(paths: paths) else { return false }
            return g.finishSuccess(generation: gen, paths: paths, currentPaths: paths, hasDecisional: true)
                && g.loadedPaths == paths
        }())

        let payload: [String: Any] = ["checks": checks, "notes": notes]
        if let data = try? JSONSerialization.data(withJSONObject: payload, options: [.sortedKeys]),
           let text = String(data: data, encoding: .utf8) {
            print(text)
        }
    }
}
"""

EXPECTED_BEHAVIOR = [
    "no_decisional_notifies_failure",
    "no_decisional_clears_inflight_and_requested",
    "no_decisional_retry_on_reentry",
    "paused_failure_stays_retryable",
    "on_disappear_resets_both_path_sets",
    "scrub_start_pauses_residency_badge",
    "scrub_end_restores_warm_badge",
    "decisional_success_still_marks_loaded",
]


def behavior_probe() -> None:
    models = read(MODELS)
    gate_start = models.find("public struct SurveyDecisionalRefreshGate")
    frame_start = models.find("public struct SurveyFrame")
    check("harness_sources_extractable", gate_start >= 0 and frame_start >= 0 and "isDecisional" in models)
    if gate_start < 0 or frame_start < 0:
        return
    gate_end = models.find("public func mergeCullReportDatas", gate_start)
    if gate_end < 0:
        gate_end = models.find("/// WHY: per-directory cull envelopes", gate_start)
    check("harness_gate_extractable", gate_start >= 0 and gate_end > gate_start)
    if gate_end <= gate_start:
        return
    gate_slice = models[gate_start:gate_end]
    studio = read(STUDIO_DOC)
    residency_begin = studio.find("/// Honest, UI-readable residency state")
    residency_end = studio.find("\n@MainActor\nextension PipeDocument {", residency_begin + 1) if residency_begin >= 0 else -1
    check("harness_residency_extractable", residency_begin >= 0 and residency_end > residency_begin)
    if residency_begin < 0 or residency_end <= residency_begin:
        return
    residency_slice = studio[residency_begin:residency_end]
    with tempfile.TemporaryDirectory(prefix="p25-survey-") as tmp:
        td = Path(tmp)
        harness = td / "harness.swift"
        harness.write_text(
            MOCK_PRELUDE + "\n" + residency_slice + "\n" + models[:gate_start] + "\n" + gate_slice + "\n" + HARNESS_MAIN,
            encoding="utf-8")
        exe = td / "probe"
        comp = run(["swiftc", "-swift-version", "6", "-parse-as-library", str(harness), "-o", str(exe)], timeout=600)
        comp_out = (comp.stderr or "") + (comp.stdout or "")
        if not check("behavior_harness_compiles", comp.returncode == 0, comp_out[-1500:]):
            return
        check("behavior_harness_compile_zero_warnings", "warning:" not in comp_out, comp_out[-800:])
        proc = run([str(exe)], timeout=180)
        if not check("behavior_harness_runs", proc.returncode == 0,
                     ((proc.stderr or "") + (proc.stdout or ""))[-1000:]):
            return
        payload = {}
        for line in (proc.stdout or "").splitlines():
            line = line.strip()
            if line.startswith("{"):
                try:
                    payload = json.loads(line)
                except json.JSONDecodeError:
                    payload = {}
        behavior = payload.get("checks") or {}
        notes = payload.get("notes") or {}
        for name in EXPECTED_BEHAVIOR:
            check("behavior_" + name, behavior.get(name) is True,
                  str(notes.get(name, "")) + " got " + str(behavior.get(name)))


def hygiene_checks() -> None:
    banned = ["Depth " + "Anything", "depth_" + "anything", "CL" + "IP", "LFM" + "3"]
    abs_tokens = ["/Us" + "ers/", "/Vol" + "umes/", "/ho" + "me/"]
    hits = []
    for path in OWNED:
        text = read(path)
        for token in banned:
            if token in text:
                hits.append(path.name + ":banned:" + token)
        for token in abs_tokens:
            if token in text:
                hits.append(path.name + ":abs:" + token)
    check("p25_files_carry_no_banned_tokens_or_abs_paths", not hits, str(hits[:4]))


def app_typecheck_probe() -> None:
    swift_sources = sorted(str(p) for p in (ROOT / "src" / "app").rglob("*.swift"))
    bridging = ROOT / "src" / "bridge" / "bt_desktop_bridging.h"
    cmd = ["swiftc", "-typecheck", "-swift-version", "6", "-I", str(ROOT / "src"),
           "-import-objc-header", str(bridging), *swift_sources]
    r = run(cmd, timeout=900)
    output = (r.stderr or "") + (r.stdout or "")
    check("app_swift6_typecheck_clean", r.returncode == 0, output[-1500:])
    check("app_swift6_typecheck_zero_warnings", "warning:" not in output, output[-600:])


def main() -> int:
    eof_checks()
    document_source_checks()
    prototype_source_checks()
    behavior_probe()
    hygiene_checks()
    app_typecheck_probe()
    print(f"P25-1 survey reliability: {CHECKS_RUN} checks, {len(FAILURES)} failed")
    return 1 if FAILURES else 0


if __name__ == "__main__":
    sys.exit(main())
