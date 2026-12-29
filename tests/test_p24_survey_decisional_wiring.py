#!/usr/bin/env python3
"""P24-4 gate - Survey Mode live decisional triage wiring (issue 39, defect P24-D1).

Contract proofs:
  * surveyFrames(fromReportJSON:) is no longer dead code: the document decisional
    refresh decodes every shoot.cull envelope through it and SurveyPhotoBridge.reconcile
    keeps live-only frames honest while live triage (flag, star, colour) always wins.
  * shoot.cull runs off the main actor through the typed StudioKernelClient.shootCull
    helper with decisional true and a read-only directory path; no shell is involved.
  * VelocityShootPrototype triggers the refresh on warm transitions, Survey entry and
    photo-set changes, dedups per shoot URL set, clears on failure only when paused,
    and overlays in-flight session triage at commit time.
  * A behavioural Swift harness compiled from the shipped SurveyModels source and the
    shipped survey bridge slice proves reconcile triage wins, stale generations and
    stale path sets are ignored, duplicate triggers are blocked, paused failures stay
    retryable, permanent failures block until cleared, and empty or telemetry payloads
    leave honest telemetry-only frames.
  * src/app typechecks under Swift 6 with zero warnings or errors.
"""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CLIENT = ROOT / "src" / "app" / "Core" / "StudioKernelClient.swift"
STUDIO_DOC = ROOT / "src" / "app" / "Core" / "PipeDocument+Studio.swift"
WORKFLOW = ROOT / "src" / "app" / "Core" / "PipeDocument+Workflow.swift"
MODELS = ROOT / "src" / "app" / "Core" / "SurveyModels.swift"
PROTO = ROOT / "src" / "app" / "Workspaces" / "VelocityShootPrototype.swift"
MAKEFILE = ROOT / "Makefile"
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


def client_source_checks() -> None:
    client = read(CLIENT)
    helper = block_of(client, "public func shootCull(path: String", "// MARK: Documents & Branches")
    check("client_shootcull_helper_present", helper != "")
    check("client_shootcull_wire_params",
          "try rpc(" + chr(34) + "shoot.cull" + chr(34) + ", [" + chr(34) + "path" + chr(34) + ": path, " + chr(34) + "decisional" + chr(34) + ": decisional])" in helper,
          helper[:300])
    check("client_decision_paused_predicate",
          "isDecisionPaused" in client and "DECISION_PAUSED" in client
          and "RENDER_FAILED" in client)
    check("client_model_not_installed_predicate",
          "isModelNotInstalled" in client and "[MODEL_NOT_INSTALLED]" in client)


def document_source_checks() -> None:
    studio = read(STUDIO_DOC)
    workflow = read(WORKFLOW)
    refresh = block_of(studio, "public func refreshSurveyDecisionalFrames", "public func releaseDecisionalModel")
    check("doc_refresh_block_present", refresh != "")
    check("doc_refresh_off_main_detached_cull",
          ordered(refresh, [
              "guard decisionalWarmState == .warm else { return }",
              "guard let generation = surveyDecisionalGate.begin(paths: paths) else { return }",
              "Task.detached(priority: .utility)",
              "studio.shootCull(path: directory, decisional: true)",
              "surveyFrames(fromReportJSON: data)",
              "finishSuccess(generation: generation",
              "completion?(merged)",
          ]), refresh[:600])
    check("doc_refresh_failure_path",
          ordered(refresh, [
              "if outcome.failed {",
              "finishFailure(generation: generation, paths: paths, paused: outcome.paused",
              "onFailure?(outcome.paused)",
          ]))
    check("doc_refresh_never_calls_wire_token_directly",
          chr(34) + "shoot.cull" + chr(34) not in refresh
          and "Process(" not in refresh and "/bin/" not in refresh)
    check("doc_refresh_multi_directory",
          "deletingLastPathComponent" in refresh and "Array(Set(" in refresh)
    check("doc_cancel_and_clear_helpers",
          "public func cancelSurveyDecisionalRefresh()" in studio
          and "surveyDecisionalGate.cancel()" in studio
          and "public func clearSurveyDecisionalFailure()" in studio
          and "surveyDecisionalGate.clearFailure()" in studio)
    check("surveyframes_from_report_defined_and_called",
          "public func surveyFrames(fromReportJSON data: Data)" in workflow
          and "surveyFrames(fromReportJSON: data)" in studio)
    reconcile = block_of(workflow, "public static func reconcile(report:", "/// P21 SURVEY BRIDGE END")
    check("reconcile_preserves_live_only_frames",
          "reportPaths.insert(decoded.path)" in reconcile
          and "mergedFrames.append(frame)" in reconcile
          and "merged.flag = current.flag" in reconcile
          and "merged.starRating = current.starRating" in reconcile
          and "merged.colorLabel = current.colorLabel" in reconcile,
          reconcile[:400])


def prototype_source_checks() -> None:
    proto = read(PROTO)
    helper = block_of(proto, "private func refreshSurveyDecisionalIfNeeded()", "private func openSurveyLoupe")
    check("proto_refresh_helper_present", helper != "")
    check("proto_refresh_guards",
          ordered(helper, [
              "guard doc.decisionalWarmState == .warm else { return }",
              "guard surveyFrames.first?.isDecisional != true else { return }",
              "guard surveyDecisionalRequestedPaths != paths else { return }",
              "guard surveyDecisionalInFlightPaths != paths else { return }",
              "doc.refreshSurveyDecisionalFrames(latestFrames: captured",
              "onFailure:",
          ]), helper[:700])
    check("proto_apply_overlays_live_session_triage",
          ordered(block_of(proto, "private func applySurveyDecisionalFrames", "private func openSurveyLoupe"), [
              "for frame in surveyFrames where liveByPath[frame.path] == nil",
              "surveyFrames = merged.map { frame in",
              "overlaid.flag = current.flag",
              "overlaid.starRating = current.starRating",
              "overlaid.colorLabel = current.colorLabel",
              "surveySeed &+= 1",
          ]))
    warm_block = block_of(proto, ".onChange(of: doc.decisionalWarmState)", ".onChange(of: flagFilter)")
    check("proto_warm_transition_triggers_refresh",
          "refreshSurveyDecisionalIfNeeded()" in warm_block
          and "doc.clearSurveyDecisionalFailure()" in warm_block, warm_block[:300])
    mode_block = block_of(proto, ".onChange(of: cullDisplayMode)", ".onChange(of: doc.decisionalWarmState)")
    check("proto_survey_entry_triggers_refresh",
          "doc.warmDecisionalModel()" in mode_block
          and "doc.clearSurveyDecisionalFailure()" in mode_block
          and "refreshSurveyDecisionalIfNeeded()" in mode_block, mode_block[:400])
    photos_block = block_of(proto, ".onChange(of: doc.photos.map", ".onAppear")
    check("proto_photos_change_cancels_stale_and_refreshes",
          "doc.cancelSurveyDecisionalRefresh()" in photos_block
          and "refreshSurveyDecisionalIfNeeded()" in photos_block, photos_block[:400])
    chip = block_of(proto, "private func cullModeChip", "private var surveyPendingCount")
    check("proto_chip_has_no_body_side_effect",
          "refreshSurveyFramesFromDocument" not in chip and "cullDisplayMode = mode" in chip)
    check("proto_disappear_cancels_cull",
          proto.count("doc.cancelSurveyDecisionalRefresh()") >= 2)
    check("proto_dedup_state_present",
          "@State private var surveyDecisionalRequestedPaths: [String] = []" in proto
          and "@State private var surveyDecisionalInFlightPaths: [String] = []" in proto)


def gate_source_checks() -> None:
    models = read(MODELS)
    check("gate_struct_present", "public struct SurveyDecisionalRefreshGate: Equatable, Sendable" in models)
    check("gate_monotonic_generation",
          "public private(set) var generation: UInt64 = 0" in models
          and models.count("generation &+= 1") >= 2)
    for token in ["finishSuccess(generation: UInt64", "finishFailure(generation: UInt64",
                  "hasDecisional: Bool", "paused: Bool", "func cancel()", "func clearFailure()"]:
        check("gate_token_" + token.split("(")[0], token in models)


SWIFT_HARNESS = r'''import Foundation

nonisolated(unsafe) var checks: [String: Bool] = [:]
nonisolated(unsafe) var notes: [String: String] = [:]

func expect(_ name: String, _ cond: Bool, _ note: String = "") {
    checks[name] = cond
    if !note.isEmpty { notes[name] = note }
}

func close(_ value: Double?, _ target: Double) -> Bool {
    guard let value else { return false }
    return abs(value - target) < 0.0001
}

let livePick = SurveyPhotoBridge.frame(
    path: "/shoot/A.arw", fileName: "A.arw", pickFlag: "pick", cullScore: 10,
    focusSharpness: 5, eyesOpen: true, rating: 2, colorLabel: .yellow)
let liveReview = SurveyPhotoBridge.frame(
    path: "/shoot/B.arw", fileName: "B.arw", pickFlag: "review", cullScore: 20,
    focusSharpness: 6, eyesOpen: true, rating: 1, colorLabel: .blue)
let liveFrames = [livePick, liveReview]
let pathsAB = ["/shoot/A.arw", "/shoot/B.arw"]

let hybridAJSON = """
{"items":[{"path":"/shoot/A.arw","file_name":"A.arw","composite_score":88.4,"keeper_score_1to10":9,"blur_noul":0.08,"under_noul":0.12,"focus_sharpness":95,"face_count":2,"eyes_open":true,"iso":640,"decision_mode":"hybrid_decisional","flag":"reject","star_rating":0,"color_label":"none","reasons":["top_composite"]}]}
"""
let hybridBJSON = """
{"items":[{"path":"/shoot/B.arw","file_name":"B.arw","composite_score":61.2,"keeper_score_1to10":4,"blur_noul":0.4,"under_noul":0.3,"focus_sharpness":70,"face_count":0,"eyes_open":true,"iso":200,"decision_mode":"hybrid_decisional","flag":"pick","star_rating":3,"color_label":"red","reasons":["mid_composite"]}]}
"""
let telemetryJSON = """
{"items":[{"path":"/shoot/A.arw","file_name":"A.arw","pick_flag":"pick","cull_score":42,"focus_sharpness":10,"eyes_open":true}]}
"""

let decodedA = (try? decodeCullReportJSON(Data(hybridAJSON.utf8))) ?? []
let decodedB = (try? decodeCullReportJSON(Data(hybridBJSON.utf8))) ?? []
expect("decode_hybrid_scores",
       decodedA.count == 1 && decodedA.first?.isDecisional == true
           && close(decodedA.first?.keeperScore1to10, 9)
           && close(decodedA.first?.blurNoul, 0.08)
           && close(decodedA.first?.underNoul, 0.12),
       String(describing: decodedA.first?.decisionMode))

let decodedTelemetry = (try? decodeCullReportJSON(Data(telemetryJSON.utf8))) ?? []
expect("telemetry_payload_stays_honest",
       decodedTelemetry.count == 1 && decodedTelemetry.first?.isDecisional == false
           && decodedTelemetry.first?.keeperScore1to10 == nil
           && decodedTelemetry.first?.blurNoul == nil
           && decodedTelemetry.first?.underNoul == nil
           && decodedTelemetry.first?.compositeScore == 42)
expect("empty_payload_decode_fails", (try? decodeCullReportJSON(Data())) == nil)
expect("garbage_payload_decode_fails", (try? decodeCullReportJSON(Data("not json".utf8))) == nil)

let merged = SurveyPhotoBridge.reconcile(report: decodedA + decodedB, over: liveFrames)
expect("reconcile_preserves_user_triage",
       merged.count == 2
           && merged.first?.flag == .pick && merged.first?.starRating == 2
           && merged.first?.colorLabel == .yellow
           && merged.last?.flag == .review && merged.last?.starRating == 1
           && merged.last?.colorLabel == .blue,
       String(describing: merged.first?.flag))
expect("reconcile_keeps_decisional_scores",
       merged.first?.isDecisional == true && close(merged.first?.keeperScore1to10, 9)
           && merged.last?.isDecisional == true && close(merged.last?.keeperScore1to10, 4))

let mergedPartial = SurveyPhotoBridge.reconcile(report: decodedA, over: liveFrames)
expect("reconcile_live_only_frame_preserved",
       mergedPartial.count == 2
           && mergedPartial.last?.path == "/shoot/B.arw"
           && mergedPartial.last?.isDecisional == false
           && mergedPartial.last?.keeperScore1to10 == nil
           && mergedPartial.last?.flag == .review)

let currentSet = Set(liveFrames.map(\.path))
let decodedFiltered = (decodedA + decodedB).filter { currentSet.contains($0.path) }
expect("multi_directory_merge_covers_shoot",
       Set(decodedFiltered.map(\.path)) == currentSet && decodedFiltered.count == 2)

var sessionA = livePick
sessionA.flag = .reject
sessionA.starRating = 5
sessionA.colorLabel = .green
var sessionByPath: [String: SurveyFrame] = [:]
for frame in [sessionA, liveReview] where sessionByPath[frame.path] == nil {
    sessionByPath[frame.path] = frame
}
let overlaid = merged.map { frame -> SurveyFrame in
    var copy = frame
    if let current = sessionByPath[frame.path] {
        copy.flag = current.flag
        copy.starRating = current.starRating
        copy.colorLabel = current.colorLabel
    }
    return copy
}
expect("inflight_session_triage_wins_overlay",
       overlaid.first?.flag == .reject && overlaid.first?.starRating == 5
           && overlaid.first?.colorLabel == .green
           && overlaid.first?.isDecisional == true
           && close(overlaid.first?.keeperScore1to10, 9))

var g1 = SurveyDecisionalRefreshGate()
let gen1 = g1.begin(paths: pathsAB)
expect("gate_dedup_inflight",
       gen1 != nil && g1.isInFlight && g1.begin(paths: pathsAB) == nil)
expect("gate_loaded_blocks_retrigger",
       g1.finishSuccess(generation: gen1 ?? 0, paths: pathsAB, currentPaths: pathsAB, hasDecisional: true)
           && g1.loadedPaths == pathsAB && !g1.isInFlight
           && g1.begin(paths: pathsAB) == nil)

var g2 = SurveyDecisionalRefreshGate()
let gs1 = g2.begin(paths: ["/shoot/A.arw"])
let gs2 = g2.begin(paths: ["/shoot/B.arw"])
expect("gate_new_set_supersedes",
       gs1 != nil && gs2 != nil && gs1 != gs2)
expect("gate_stale_generation_ignored",
       !g2.finishSuccess(generation: gs1 ?? 0, paths: ["/shoot/A.arw"], currentPaths: ["/shoot/B.arw"], hasDecisional: true)
           && g2.loadedPaths.isEmpty)
expect("gate_current_generation_commits",
       g2.finishSuccess(generation: gs2 ?? 0, paths: ["/shoot/B.arw"], currentPaths: ["/shoot/B.arw"], hasDecisional: true)
           && g2.loadedPaths == ["/shoot/B.arw"])

var g3 = SurveyDecisionalRefreshGate()
let gx = g3.begin(paths: ["/shoot/A.arw"])
expect("gate_stale_paths_ignored",
       !g3.finishSuccess(generation: gx ?? 0, paths: ["/shoot/A.arw"], currentPaths: ["/shoot/OTHER.arw"], hasDecisional: true)
           && g3.loadedPaths.isEmpty)

var g4 = SurveyDecisionalRefreshGate()
let gp1 = g4.begin(paths: pathsAB)
let pauseRecorded = g4.finishFailure(generation: gp1 ?? 0, paths: pathsAB, paused: true, currentPaths: pathsAB)
let gp2 = g4.begin(paths: pathsAB)
expect("gate_pause_retryable",
       pauseRecorded && gp2 != nil && g4.failedPaths.isEmpty)
let permRecorded = g4.finishFailure(generation: gp2 ?? 0, paths: pathsAB, paused: false, currentPaths: pathsAB)
expect("gate_permanent_failure_blocks",
       permRecorded && g4.failedPaths == pathsAB && g4.begin(paths: pathsAB) == nil)
g4.clearFailure()
expect("gate_clear_failure_rearms", g4.begin(paths: pathsAB) != nil)

var g5 = SurveyDecisionalRefreshGate()
let gc = g5.begin(paths: pathsAB)
g5.cancel()
expect("gate_cancel_invalidates",
       !g5.finishSuccess(generation: gc ?? 0, paths: pathsAB, currentPaths: pathsAB, hasDecisional: true)
           && g5.loadedPaths.isEmpty && !g5.isInFlight)

var g6 = SurveyDecisionalRefreshGate()
expect("gate_empty_set_nil", g6.begin(paths: []) == nil)

var g7 = SurveyDecisionalRefreshGate()
let gt = g7.begin(paths: pathsAB)
let telemetryDone = g7.finishSuccess(generation: gt ?? 0, paths: pathsAB, currentPaths: pathsAB, hasDecisional: false)
expect("gate_telemetry_success_not_loaded",
       !telemetryDone && g7.loadedPaths.isEmpty && g7.begin(paths: pathsAB) != nil)

var g8 = SurveyDecisionalRefreshGate()
let gf1 = g8.begin(paths: ["/shoot/A.arw"])
let gf2 = g8.begin(paths: ["/shoot/B.arw"])
expect("gate_stale_failure_ignored",
       !g8.finishFailure(generation: gf1 ?? 0, paths: ["/shoot/A.arw"], paused: false, currentPaths: ["/shoot/B.arw"])
           && g8.failedPaths.isEmpty)
expect("gate_current_failure_recorded",
       g8.finishFailure(generation: gf2 ?? 0, paths: ["/shoot/B.arw"], paused: false, currentPaths: ["/shoot/B.arw"])
           && g8.failedPaths == ["/shoot/B.arw"])

let payload: [String: Any] = ["checks": checks, "notes": notes]
if let data = try? JSONSerialization.data(withJSONObject: payload, options: [.sortedKeys]),
   let text = String(data: data, encoding: .utf8) {
    print(text)
}
'''

EXPECTED_BEHAVIOR = [
    "decode_hybrid_scores",
    "telemetry_payload_stays_honest",
    "empty_payload_decode_fails",
    "garbage_payload_decode_fails",
    "reconcile_preserves_user_triage",
    "reconcile_keeps_decisional_scores",
    "reconcile_live_only_frame_preserved",
    "multi_directory_merge_covers_shoot",
    "inflight_session_triage_wins_overlay",
    "gate_dedup_inflight",
    "gate_loaded_blocks_retrigger",
    "gate_new_set_supersedes",
    "gate_stale_generation_ignored",
    "gate_current_generation_commits",
    "gate_stale_paths_ignored",
    "gate_pause_retryable",
    "gate_permanent_failure_blocks",
    "gate_clear_failure_rearms",
    "gate_cancel_invalidates",
    "gate_empty_set_nil",
    "gate_telemetry_success_not_loaded",
    "gate_stale_failure_ignored",
    "gate_current_failure_recorded",
]


def behavior_probe() -> None:
    workflow = read(WORKFLOW)
    begin = workflow.find("/// P21 SURVEY BRIDGE BEGIN")
    end = workflow.find("/// P21 SURVEY BRIDGE END")
    if not check("bridge_slice_extractable", begin >= 0 and end > begin):
        return
    slice_text = workflow[begin:end + len("/// P21 SURVEY BRIDGE END")]
    check("bridge_slice_foundation_only",
          "import " not in slice_text and "PipeDocument" not in slice_text)
    with tempfile.TemporaryDirectory(prefix="p24-survey-") as tmp:
        td = Path(tmp)
        bridge = td / "SurveyPhotoBridgeSlice.swift"
        bridge.write_text(slice_text + chr(10), encoding="utf-8")
        main = td / "main.swift"
        main.write_text(SWIFT_HARNESS, encoding="utf-8")
        exe = td / "probe"
        comp = run(["swiftc", "-swift-version", "6", str(MODELS), str(bridge), str(main), "-o", str(exe)], timeout=600)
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
    banned = ["Depth " + "Anything", "depth_" + "anything", "CL" + "IP", "LFM" + "3",
              "telemetry" + "_only fallback"]
    abs_tokens = ["/Us" + "ers/", "/Vol" + "umes/", "/ho" + "me/"]
    hits = []
    for path in (CLIENT, STUDIO_DOC, WORKFLOW, MODELS, PROTO, SELF):
        text = read(path)
        for token in banned:
            if token in text:
                hits.append(path.name + ":banned:" + token)
        for token in abs_tokens:
            if token in text:
                hits.append(path.name + ":abs:" + token)
    check("p24d1_files_carry_no_banned_tokens_or_abs_paths", not hits, str(hits[:4]))
    check("makefile_wires_p24d1_suite",
          "tests/test_p24_survey_decisional_wiring.py" in read(MAKEFILE))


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
    client_source_checks()
    document_source_checks()
    prototype_source_checks()
    gate_source_checks()
    behavior_probe()
    hygiene_checks()
    app_typecheck_probe()
    print(f"P24-D1 survey decisional wiring: {CHECKS_RUN} checks, {len(FAILURES)} failed")
    return 1 if FAILURES else 0


if __name__ == "__main__":
    sys.exit(main())
