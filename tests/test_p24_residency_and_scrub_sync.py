#!/usr/bin/env python3
"""P24-2 gate — decisional residency scrub badge sync and warm/evict lifecycle guard.

Contract proofs:
  * `PipeDocument+Controls.swift` calls `syncDecisionalScrubbing()` from the shared
    `coalesceHandler` on both the scrub start and scrub end branches, so every `Theme/` and
    workspace grade slider flips `DecisionalResidency.shared.state` `.warm -> .paused -> .warm`
    while the undo coalescing and `bt_set_interactive_scrubbing` gate stay intact.
  * `DecisionalResidency` in `PipeDocument+Studio.swift` carries a monotonic
    `lifecycleGeneration` token and tracks the in-flight detached lifecycle task, so `warm()`
    serializes behind any in-flight `evict()` and every detached completion re-checks its
    generation before committing `.warm` / `.paused` / `.notInstalled` / `.error`.
  * a behavioural Swift harness compiled from the shipped `DecisionalResidency` source with a
    mocked helper proves rapid `warm -> evict -> warm` never ends in stale `.idle` or unloaded
    weights, and that `evict` during `warm` supersedes the cold start cleanly.
  * `src/app/` typechecks under Swift 6 with zero warnings or errors.
"""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CONTROLS = ROOT / "src" / "app" / "Core" / "PipeDocument+Controls.swift"
STUDIO = ROOT / "src" / "app" / "Core" / "PipeDocument+Studio.swift"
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


def coalesce_handler_checks() -> None:
    controls = read(CONTROLS)
    handler = block_of(controls,
                       "public var coalesceHandler: (Bool) -> Void {",
                       "public func toneEqBinding")
    check("coalesce_handler_block_present", handler != "")
    check("coalesce_handler_captures_weak_self",
          "[weak self]" in handler and "guard let self else { return }" in handler)
    start_branch = block_of(handler, "if editing {", "} else {")
    end_branch = block_of(handler, "} else {", "        }\n")
    check("coalesce_start_branch_orders_edit_scrub_sync",
          ordered(start_branch, [
              "self.beginCoalescedEdit()",
              "self.beginInteractiveScrubbing(PipeDocument.sliderScrubHolder)",
              "self.syncDecisionalScrubbing()",
          ]), start_branch)
    check("coalesce_end_branch_orders_release_sync_edit",
          ordered(end_branch, [
              "self.endInteractiveScrubbing(PipeDocument.sliderScrubHolder)",
              "self.syncDecisionalScrubbing()",
              "self.endCoalescedEdit()",
          ]), end_branch)
    check("coalesce_handler_syncs_badge_on_both_branches",
          start_branch.count("self.syncDecisionalScrubbing()") == 1
          and end_branch.count("self.syncDecisionalScrubbing()") == 1)
    check("coalesce_handler_still_claims_theme_routing",
          "`Theme/DesignTokens.swift`" in controls
          and "`Theme/VisualGradingControls.swift`" in controls
          and "route through this same handler" in controls)


def residency_source_checks() -> None:
    studio = read(STUDIO)
    cls = block_of(studio, "public final class DecisionalResidency {",
                   "@MainActor\nextension PipeDocument {")
    check("residency_block_present", cls != "" and "public static let shared = DecisionalResidency()" in cls)
    check("residency_tracks_generation_and_lifecycle_task",
          "private var lifecycleGeneration: UInt64 = 0" in cls
          and "private var pendingLifecycleTask: Task<Void, Never>?" in cls)
    warm = block_of(cls, "public func warm(using studio: StudioKernelClient) {",
                    "public func syncScrubbing")
    check("warm_bumps_generation_before_warming_state",
          ordered(warm, [
              "guard !coldStartInFlight else { return }",
              "lifecycleGeneration &+= 1",
              "let generation = lifecycleGeneration",
              "state = .warming",
          ]) and "Task.detached(priority: .utility)" in warm)
    check("warm_serializes_behind_pending_lifecycle_task",
          "let previous = pendingLifecycleTask" in warm
          and "if let previous { await previous.value }" in warm
          and ordered(warm, ["if let previous { await previous.value }",
                             "await self.isCurrent(generation)"])
          and "await self.finishWarm(studio, generation)" in warm
          and "await self.finishFailure(error, generation)" in warm)
    check("warm_never_queries_status_on_the_main_actor",
          "if let status = studio.decisionalStatus(), status.resident" in warm
          and "try studio.decisionalWarm()" in warm
          and "let status = studio.decisionalStatus()" in cls)
    ev = block_of(cls, "public func evict(using studio: StudioKernelClient) {",
                  "private func isCurrent")
    check("evict_bumps_generation_and_sets_idle_immediately",
          ordered(ev, [
              "lifecycleGeneration &+= 1",
              "coldStartInFlight = false",
              "state = .idle",
          ]) and "state == .warm || state == .paused || state == .warming" in ev)
    check("evict_tracks_task_and_skips_when_superseded",
          "let previous = pendingLifecycleTask" in ev
          and "previous?.cancel()" in ev
          and "if let previous { await previous.value }" in ev
          and "guard !Task.isCancelled else { return }" in ev
          and "_ = try? studio.decisionalEvict()" in ev
          and "pendingLifecycleTask = task" in ev
          and "Task.detached(priority: .utility)" in ev)
    finish_warm = block_of(cls,
                           "private func finishWarm(_ studio: StudioKernelClient, _ generation: UInt64) {",
                           "private func finishFailure")
    finish_fail = block_of(cls,
                           "private func finishFailure(_ error: Error, _ generation: UInt64) {",
                           "private static func message")
    check("finish_warm_guards_generation_before_commit",
          finish_warm != ""
          and ordered(finish_warm, ["guard isCurrent(generation) else { return }",
                                    "coldStartInFlight = false",
                                    "let status = studio.decisionalStatus()",
                                    "state = status?.pausedForScrub == true ? .paused : .warm"]))
    check("finish_failure_guards_generation_before_commit",
          finish_fail != ""
          and 0 <= finish_fail.find("guard isCurrent(generation) else { return }")
          < finish_fail.find("state = .notInstalled")
          and "state = .notInstalled" in finish_fail
          and "installHint = StudioKernelClient.decisionalInstallCommand" in finish_fail
          and "state = .error(Self.message(of: error))" in finish_fail)
    check("is_current_compares_against_lifecycle_generation",
          "private func isCurrent(_ generation: UInt64) -> Bool { generation == lifecycleGeneration }" in cls)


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
    public var warmDelay: TimeInterval = 0.09
    public var evictDelay: TimeInterval = 0.02
    public var warmFails = false
    public init() {}
    public func mark(_ event: String) {
        lock.lock(); log.append(event); lock.unlock()
    }
    public func events() -> [String] {
        lock.lock(); defer { lock.unlock() }; return log
    }
    public func seedResident(_ value: Bool) {
        lock.lock(); residentFlag = value; lock.unlock()
    }
    public func isResident() -> Bool {
        lock.lock(); defer { lock.unlock() }; return residentFlag
    }
    public func decisionalStatus() -> StudioDecisionalStatus? {
        lock.lock(); defer { lock.unlock() }
        return StudioDecisionalStatus(resident: residentFlag, pausedForScrub: pausedFlag)
    }
    public func decisionalWarm() throws {
        mark("warm_start")
        Thread.sleep(forTimeInterval: warmDelay)
        if warmFails {
            mark("warm_fail")
            throw StudioKernelError(type: "MODEL_NOT_INSTALLED", message: "[MODEL_NOT_INSTALLED] test stub")
        }
        seedResident(true)
        mark("warm_end")
    }
    public func decisionalEvict() throws {
        mark("evict_start")
        Thread.sleep(forTimeInterval: evictDelay)
        seedResident(false)
        mark("evict_end")
    }
    @discardableResult
    public func setDecisionalScrubbing(_ active: Bool) -> Bool {
        lock.lock(); pausedFlag = active; lock.unlock(); return true
    }
}
"""

HARNESS_MAIN = """
@main
struct P24ResidencyHarness {
    static func stateName(_ s: DecisionalWarmState) -> String {
        switch s {
        case .idle: return "idle"
        case .warming: return "warming"
        case .warm: return "warm"
        case .paused: return "paused"
        case .notInstalled: return "notInstalled"
        case .error: return "error"
        }
    }

    @MainActor
    static func waitUntil(_ seconds: TimeInterval, _ mock: StudioKernelClient,
                          _ predicate: (DecisionalResidency, StudioKernelClient) -> Bool) async -> Bool {
        let deadline = Date().addingTimeInterval(seconds)
        while Date() < deadline {
            if predicate(DecisionalResidency.shared, mock) { return true }
            try? await Task.sleep(nanoseconds: 5_000_000)
        }
        return predicate(DecisionalResidency.shared, mock)
    }

    @MainActor
    static func waitUntilEvent(_ seconds: TimeInterval, _ mock: StudioKernelClient, _ name: String) async -> Bool {
        let deadline = Date().addingTimeInterval(seconds)
        while Date() < deadline {
            if mock.events().contains(name) { return true }
            try? await Task.sleep(nanoseconds: 5_000_000)
        }
        return mock.events().contains(name)
    }

    @MainActor
    static func report(_ scenario: String, _ mock: StudioKernelClient, _ extra: [String: Any] = [:]) {
        var entry: [String: Any] = [
            "scenario": scenario,
            "state": stateName(DecisionalResidency.shared.state),
            "resident": mock.isResident(),
            "events": mock.events(),
        ]
        for (key, value) in extra { entry[key] = value }
        if let data = try? JSONSerialization.data(withJSONObject: entry, options: [.sortedKeys]),
           let text = String(data: data, encoding: .utf8) {
            print("RESULT " + text)
        }
    }

    @MainActor
    static func main() async {
        let residency = DecisionalResidency.shared

        // Scenario 1 — rapid warm -> evict -> warm in one main-actor turn.
        let m1 = StudioKernelClient()
        m1.warmDelay = 0.09
        m1.evictDelay = 0.02
        m1.seedResident(false)
        m1.mark("caller_warm_1")
        residency.warm(using: m1)
        m1.mark("caller_evict")
        residency.evict(using: m1)
        m1.mark("caller_warm_2")
        residency.warm(using: m1)
        _ = await waitUntil(3.0, m1) { r, m in stateName(r.state) == "warm" && m.isResident() }
        try? await Task.sleep(nanoseconds: 250_000_000)
        report("rapid_warm_evict_warm", m1)

        // Scenario 2 — evict during an in-flight warm supersedes the cold start cleanly.
        residency.evict(using: m1)
        try? await Task.sleep(nanoseconds: 120_000_000)
        let m2 = StudioKernelClient()
        m2.warmDelay = 0.12
        m2.evictDelay = 0.02
        m2.seedResident(false)
        m2.mark("caller_warm")
        residency.warm(using: m2)
        _ = await waitUntilEvent(3.0, m2, "warm_start")
        let duringWarmState = stateName(residency.state)
        m2.mark("caller_evict")
        residency.evict(using: m2)
        let afterEvictState = stateName(residency.state)
        _ = await waitUntilEvent(4.0, m2, "evict_end")
        try? await Task.sleep(nanoseconds: 200_000_000)
        report("evict_during_warm", m2,
               ["during_warm_state": duringWarmState, "after_evict_state": afterEvictState])
        m2.warmDelay = 0.05
        m2.mark("caller_warm_recover")
        residency.warm(using: m2)
        _ = await waitUntil(3.0, m2) { r, m in stateName(r.state) == "warm" && m.isResident() }
        try? await Task.sleep(nanoseconds: 200_000_000)
        report("evict_during_warm_recovered", m2)

        // Scenario 3 — resident helper: evict -> immediate warm keeps weights loaded and stays warm.
        let m3 = StudioKernelClient()
        m3.warmDelay = 0.05
        m3.evictDelay = 0.02
        m3.seedResident(false)
        m3.mark("caller_warm_1")
        residency.warm(using: m3)
        _ = await waitUntil(3.0, m3) { r, m in stateName(r.state) == "warm" && m.isResident() }
        m3.mark("caller_evict")
        residency.evict(using: m3)
        m3.mark("caller_warm_2")
        residency.warm(using: m3)
        _ = await waitUntil(3.0, m3) { r, m in stateName(r.state) == "warm" && m.isResident() }
        try? await Task.sleep(nanoseconds: 250_000_000)
        report("evict_then_rapid_warm", m3)
    }
}
"""


def swift_residency_behavior_probe() -> None:
    studio = read(STUDIO)
    start_marker = "/// Honest, UI-readable residency state"
    end_marker = "\n@MainActor\nextension PipeDocument {"
    i = studio.find(start_marker)
    j = studio.find(end_marker, i + 1) if i >= 0 else -1
    check("residency_source_extractable", i >= 0 and j > i)
    if i < 0 or j <= i:
        return
    extracted = studio[i:j]
    check("extracted_source_holds_generation_guard", "lifecycleGeneration" in extracted)
    source = MOCK_PRELUDE + "\n" + extracted + "\n" + HARNESS_MAIN
    results: dict[str, dict] = {}
    with tempfile.TemporaryDirectory(prefix="p24-residency-") as tmp:
        tmp_path = Path(tmp)
        swift = tmp_path / "harness.swift"
        swift.write_text(source, encoding="utf-8")
        exe = tmp_path / "harness"
        comp = run(["swiftc", "-swift-version", "6", "-parse-as-library",
                    str(swift), "-o", str(exe)], timeout=600)
        comp_out = (comp.stderr or "") + (comp.stdout or "")
        check("behavior_harness_compiles", comp.returncode == 0, comp_out[-1200:])
        check("behavior_harness_compile_zero_warnings", "warning:" not in comp_out, comp_out[-800:])
        if comp.returncode == 0:
            proc = run([str(exe)], timeout=180)
            check("behavior_harness_runs", proc.returncode == 0,
                  ((proc.stdout or "") + (proc.stderr or ""))[-800:])
            for line in (proc.stdout or "").splitlines():
                if line.startswith("RESULT "):
                    try:
                        entry = json.loads(line[len("RESULT "):])
                        results[entry["scenario"]] = entry
                    except ValueError:
                        pass
            check("behavior_harness_reports_all_scenarios",
                  set(results) == {"rapid_warm_evict_warm", "evict_during_warm",
                                   "evict_during_warm_recovered", "evict_then_rapid_warm"},
                  f"got {sorted(results)}")
    if not results:
        return

    def last_index(events: list[str], name: str) -> int:
        return max((k for k, e in enumerate(events) if e == name), default=-1)

    def last_mutation(events: list[str]) -> str:
        kinds = [e for e in events if e in ("warm_start", "warm_end", "warm_fail",
                                            "evict_start", "evict_end")]
        return kinds[-1] if kinds else ""

    rapid = results.get("rapid_warm_evict_warm", {})
    events = rapid.get("events", [])
    check("rapid_warm_evict_warm_ends_warm_with_resident_weights",
          rapid.get("state") == "warm" and rapid.get("resident") is True, str(rapid))
    check("rapid_warm_evict_warm_supersedes_pending_eviction",
          "evict_start" not in events and "evict_end" not in events, str(events))
    check("rapid_warm_evict_warm_last_mutation_is_warm",
          last_mutation(events) == "warm_end"
          and last_index(events, "warm_end") > last_index(events, "caller_warm_2")
          and events.count("warm_start") == 1, str(events))

    during = results.get("evict_during_warm", {})
    ev = during.get("events", [])
    check("evict_during_warm_flips_to_idle_immediately",
          during.get("during_warm_state") == "warming"
          and during.get("after_evict_state") == "idle"
          and during.get("state") == "idle"
          and during.get("resident") is False, str(during))
    check("evict_during_warm_runs_after_the_stale_cold_start",
          "warm_start" in ev and "evict_end" in ev
          and last_index(ev, "evict_end") > last_index(ev, "warm_end")
          and last_mutation(ev) == "evict_end", str(ev))

    recovered = results.get("evict_during_warm_recovered", {})
    rec_events = recovered.get("events", [])
    check("evict_during_warm_rewarms_cleanly",
          recovered.get("state") == "warm" and recovered.get("resident") is True
          and last_mutation(rec_events) == "warm_end", str(recovered))

    quick = results.get("evict_then_rapid_warm", {})
    q_events = quick.get("events", [])
    check("evict_then_rapid_warm_ends_warm_and_resident",
          quick.get("state") == "warm" and quick.get("resident") is True
          and last_mutation(q_events) == "warm_end", str(quick))
    check("evict_then_rapid_warm_never_unloads_after_newer_warm",
          ("evict_start" not in q_events and "evict_end" not in q_events)
          or (last_index(q_events, "warm_end") > last_index(q_events, "caller_warm_2")
              and last_index(q_events, "warm_end") > last_index(q_events, "evict_end")),
          str(q_events))


def hygiene_checks() -> None:
    banned = ["Depth " + "Anything", "depth_" + "anything", "CL" + "IP", "LFM" + "3",
              "telemetry" + "_only fallback"]
    abs_tokens = ["/Us" + "ers/", "/Vol" + "umes/", "/ho" + "me/"]
    hits = []
    for path in (CONTROLS, STUDIO, SELF):
        text = read(path)
        for token in banned:
            if token in text:
                hits.append(f"{path.name}:banned:{token}")
        for token in abs_tokens:
            if token in text:
                hits.append(f"{path.name}:abs:{token}")
    check("p24_files_carry_no_banned_tokens_or_abs_paths", not hits, str(hits[:4]))


def app_typecheck_probe() -> None:
    swift_sources = sorted(str(p) for p in (ROOT / "src" / "app").rglob("*.swift"))
    bridging = ROOT / "src" / "bridge" / "bt_desktop_bridging.h"
    check("p24_files_in_typecheck_set",
          all(str(p) in swift_sources for p in (CONTROLS, STUDIO)), "typecheck set")
    cmd = ["swiftc", "-typecheck", "-swift-version", "6", "-I", str(ROOT / "src"),
           "-import-objc-header", str(bridging), *swift_sources]
    r = run(cmd, timeout=900)
    output = (r.stderr or "") + (r.stdout or "")
    check("app_swift6_typecheck_clean", r.returncode == 0, output[-1500:])
    check("app_swift6_typecheck_zero_warnings", "warning:" not in output, output[-600:])


def main() -> int:
    coalesce_handler_checks()
    residency_source_checks()
    swift_residency_behavior_probe()
    hygiene_checks()
    app_typecheck_probe()
    print(f"P24-2 residency & scrub sync: {CHECKS_RUN} checks, {len(FAILURES)} failed")
    return 1 if FAILURES else 0


if __name__ == "__main__":
    sys.exit(main())
