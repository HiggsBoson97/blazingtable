#!/usr/bin/env python3
"""P21 Wave 1 Track D gate — Survey Mode model + UI shell contract proofs.

Contract proofs:
  * `src/app/Core/SurveyModels.swift` compiles standalone with Foundation only and a real
    compiled harness in `/tmp/bt_w1_d/` proves keyboard triage (P, X, U, 1-5, 6-9, arrows,
    Z undo), 10..60 target clamping, burst grouping with winner + unresolved detection,
    legacy and P21 decisional JSON decoding, comparison slot bounds and the scrub toggle.
  * `src/app/Workspaces/SurveyModeView.swift` typechecks with the full native Swift app
    surface (bridging header + DesignTokens.swift + SurveyModels.swift + every app view).
  * every new Track D file carries zero banned model tokens and zero absolute workstation
    paths, and the view wires the darkroom design tokens, keyboard handler and callbacks.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODEL = ROOT / "src" / "app" / "Core" / "SurveyModels.swift"
VIEW = ROOT / "src" / "app" / "Workspaces" / "SurveyModeView.swift"
SCOPES = ROOT / "src" / "app" / "Theme" / "ProScopesView.swift"
SELF = Path(__file__).resolve()
TD = Path("/tmp/bt_w1_d")
FAILURES: list[str] = []
CHECKS_RUN = 0

EXPECTED_SWIFT_CHECKS = ["legacy_decodes_three_frames","legacy_flag_mapping","legacy_default_telemetry_mode","legacy_file_name_derived","legacy_scores_and_telemetry","legacy_reasons_merge","legacy_defaults_triage_fields","legacy_iso_default_and_value","p21_decodes_three_frames","p21_decision_mode_hybrid","p21_keeper_score_numeric","p21_noul_scores","p21_unresolved_review_flags","p21_star_and_color_labels","p21_reasons_and_review_notes","p21_explicit_flag_and_burst_winner","p21_title_case_color_labels","burst_groups_preserve_order_and_split","burst_winner_detected","burst_group_unresolved_detection","singleton_not_marked_winner","initial_selection_and_comparison","filter_picks","filter_review","filter_rejects","filter_unresolved","filter_bursts","filter_all","comparison_slots_dedupe_and_cap","triage_frames_decode_unflagged","triage_initial_selection","key_pick","key_reject","key_unflag","key_undo_restores_previous_triage","key_undo_restores_unflagged","undo_empty_noop","key_star_sets_rating","key_star_clamps_high","key_star_clamps_low","key_color_sets_label","key_next_frame","key_next_frame_wraps","key_prev_frame_wraps","key_next_burst","key_prev_burst","compare_initial_active","compare_toggle_collapse","compare_toggle_expand","open_loupe_request","key_map_triage","key_map_stars","key_map_colors","key_map_navigation","target_percent_init_clamped","target_percent_high_clamped","target_percent_low_clamped","target_percent_negative_clamped","target_percent_in_range_kept","target_kept_count_60pct","target_kept_count_10pct_floor","target_kept_count_10frames_12pct","target_kept_count_empty","scrubbing_flag_true","scrubbing_flag_toggles_clean","roundtrip_encode_decode","decode_missing_items_throws","decode_garbage_throws","decode_empty_throws"]

SWIFT_HARNESS = r'''import Foundation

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

let legacyJSON = #"{"ok":true,"count":3,"summary":{"picks":1,"reviews":1,"rejects":1},"items":[{"path":"/shoot/DSC0001.ARW","ok":true,"backend":"imageio-rgb","error":"","burst_id":"B1","cull_score":82.5,"pick_flag":"pick","focus_sharpness":91.2,"face_count":2,"eyes_open":true,"reject_reasons":[],"suspect_reasons":[]},{"path":"/shoot/DSC0002.ARW","burst_id":"B1","cull_score":64.0,"pick_flag":"review","focus_sharpness":55.0,"face_count":1,"eyes_open":false,"reject_reasons":[],"suspect_reasons":["closed_eyes_suspect"]},{"path":"/shoot/DSC0003.DNG","burst_id":"B2","cull_score":31.0,"pick_flag":"reject","focus_sharpness":18.0,"face_count":0,"eyes_open":true,"iso":400,"reject_reasons":["blurry"],"suspect_reasons":[]}]}"#
let legacyFrames = (try? decodeCullReportJSON(Data(legacyJSON.utf8))) ?? []
expect("legacy_decodes_three_frames", legacyFrames.count == 3, "count=\(legacyFrames.count)")
if legacyFrames.count == 3 {
    let a = legacyFrames[0]
    let b = legacyFrames[1]
    let c = legacyFrames[2]
    expect("legacy_flag_mapping",
           a.flag == .pick && b.flag == .review && c.flag == .reject,
           "\(a.flag) \(b.flag) \(c.flag)")
    expect("legacy_default_telemetry_mode",
           a.decisionMode == "telemetry_only" && b.decisionMode == "telemetry_only",
           a.decisionMode)
    expect("legacy_file_name_derived",
           a.fileName == "DSC0001.ARW" && c.fileName == "DSC0003.DNG",
           "\(a.fileName) \(c.fileName)")
    expect("legacy_scores_and_telemetry",
           a.compositeScore == 82.5 && a.focusSharpness == 91.2 && a.faceCount == 2
               && a.eyesOpen && !b.eyesOpen,
           "\(a.compositeScore) \(a.focusSharpness) \(a.faceCount)")
    expect("legacy_reasons_merge",
           a.reasons.isEmpty && b.reasons == ["closed_eyes_suspect"] && c.reasons == ["blurry"],
           "\(b.reasons) \(c.reasons)")
    expect("legacy_defaults_triage_fields",
           a.starRating == 0 && a.colorLabel == .none && !a.unresolvedReview
               && a.keeperScore1to10 == nil && a.blurNoul == nil && a.underNoul == nil,
           "star=\(a.starRating) color=\(a.colorLabel.rawValue)")
    expect("legacy_iso_default_and_value", a.iso == 0 && c.iso == 400, "\(a.iso) \(c.iso)")
}

let p21JSON = #"{"ok":true,"decisional":true,"items":[{"path":"/shoot/A.arw","file_name":"A.arw","burst_id":"burst-1","burst_winner":true,"composite_score":88.4,"keeper_score_1to10":9,"blur_noul":0.08,"under_noul":0.12,"focus_sharpness":95.0,"face_count":2,"eyes_open":true,"iso":640,"unresolved_review":false,"decision_mode":"hybrid_decisional","flag":"pick","star_rating":4,"color_label":"green","reasons":["top_composite"],"review_notes":["face eyes open"]},{"path":"/shoot/B.arw","burst_id":"burst-1","composite_score":71.0,"keeper_score_1to10":6.5,"blur_noul":0.42,"under_noul":0.31,"focus_sharpness":38.0,"face_count":1,"eyes_open":true,"iso":640,"unresolved_review":true,"decision_mode":"hybrid_decisional","flag":"review","star_rating":0,"color_label":"none","reasons":["blur_noul_high","under_noul_high"],"review_notes":["blur+underexposed contested"]},{"path":"/shoot/C.arw","burst_id":"burst-2","composite_score":12.0,"decision_mode":"hybrid_decisional","flag":"reject","unresolved_review":true}]}"#
let p21Frames = (try? decodeCullReportJSON(Data(p21JSON.utf8))) ?? []
expect("p21_decodes_three_frames", p21Frames.count == 3, "count=\(p21Frames.count)")
if p21Frames.count == 3 {
    let a = p21Frames[0]
    let b = p21Frames[1]
    let c = p21Frames[2]
    expect("p21_decision_mode_hybrid",
           a.isDecisional && b.isDecisional && c.isDecisional
               && a.decisionMode == "hybrid_decisional",
           a.decisionMode)
    expect("p21_keeper_score_numeric",
           a.keeperScore1to10 == 9.0 && b.keeperScore1to10 == 6.5 && c.keeperScore1to10 == nil,
           "\(String(describing: a.keeperScore1to10)) \(String(describing: b.keeperScore1to10))")
    expect("p21_noul_scores",
           a.blurNoul == 0.08 && a.underNoul == 0.12
               && b.blurNoul == 0.42 && b.underNoul == 0.31
               && c.blurNoul == nil && c.underNoul == nil,
           "\(String(describing: a.blurNoul)) \(String(describing: b.blurNoul))")
    expect("p21_unresolved_review_flags",
           !a.unresolvedReview && b.unresolvedReview && c.unresolvedReview,
           "\(a.unresolvedReview) \(b.unresolvedReview) \(c.unresolvedReview)")
    expect("p21_star_and_color_labels",
           a.starRating == 4 && a.colorLabel == .green
               && b.starRating == 0 && b.colorLabel == .none,
           "\(a.starRating) \(a.colorLabel.rawValue)")
    expect("p21_reasons_and_review_notes",
           a.reasons == ["top_composite"] && a.reviewNotes == ["face eyes open"]
               && b.reasons == ["blur_noul_high", "under_noul_high"]
               && b.reviewNotes == ["blur+underexposed contested"]
               && c.reasons.isEmpty && c.reviewNotes.isEmpty,
           "\(b.reviewNotes)")
    expect("p21_explicit_flag_and_burst_winner",
           a.flag == .pick && b.flag == .review && c.flag == .reject
               && a.isBurstWinner && !b.isBurstWinner && !c.isBurstWinner,
           "\(a.flag) \(b.flag) \(c.flag)")
}

// EXT: cull --json emits Title-Case color labels; every one must decode, not fall back to .none.
let titleCaseJSON = #"{"items":[{"path":"/shoot/G.arw","color_label":"Green"},{"path":"/shoot/Y.arw","color_label":"Yellow"},{"path":"/shoot/R.arw","color_label":"Red"},{"path":"/shoot/B.arw","color_label":"Blue"},{"path":"/shoot/L.arw","color_label":"green"}]}"#
let titleCaseFrames = (try? decodeCullReportJSON(Data(titleCaseJSON.utf8))) ?? []
expect("p21_title_case_color_labels",
       titleCaseFrames.count == 5
           && titleCaseFrames[0].colorLabel == .green
           && titleCaseFrames[1].colorLabel == .yellow
           && titleCaseFrames[2].colorLabel == .red
           && titleCaseFrames[3].colorLabel == .blue
           && titleCaseFrames[4].colorLabel == .green,
       "labels=\(titleCaseFrames.map { $0.colorLabel.rawValue })")

let tenTargetJSON = #"{"items":[{"path":"/shoot/K01.arw"},{"path":"/shoot/K02.arw"},{"path":"/shoot/K03.arw"},{"path":"/shoot/K04.arw"},{"path":"/shoot/K05.arw"},{"path":"/shoot/K06.arw"},{"path":"/shoot/K07.arw"},{"path":"/shoot/K08.arw"},{"path":"/shoot/K09.arw"},{"path":"/shoot/K10.arw"}]}"#
let tenTargetFrames = (try? decodeCullReportJSON(Data(tenTargetJSON.utf8))) ?? []
let tenTarget = SurveySessionState(frames: tenTargetFrames, targetPercent: 12)
// EXT: 10 * 12% = 1.2 -> C++ std::ceil(raw - 1e-9) == 2, never .rounded() (1).
expect("target_kept_count_10frames_12pct",
       tenTargetFrames.count == 10 && tenTarget.targetPercent == 12
           && tenTarget.keptCount == 2,
       "frames=\(tenTargetFrames.count) pct=\(tenTarget.targetPercent) kept=\(tenTarget.keptCount)")

let burstState = SurveySessionState(frames: p21Frames)
expect("burst_groups_preserve_order_and_split",
       burstState.burstGroups.count == 2
           && burstState.burstGroups[0].burstId == "burst-1"
           && burstState.burstGroups[0].frames.count == 2
           && burstState.burstGroups[1].burstId == "burst-2"
           && burstState.burstGroups[1].frames.count == 1,
       "groups=\(burstState.burstGroups.map { $0.burstId })")
expect("burst_winner_detected",
       burstState.frames[0].isBurstWinner && !burstState.frames[1].isBurstWinner
           && burstState.burstGroups[0].winnerPath == "/shoot/A.arw",
       "flags=\(burstState.frames.map { $0.isBurstWinner })")
expect("burst_group_unresolved_detection",
       burstState.burstGroups[0].hasUnresolved && burstState.burstGroups[1].hasUnresolved
           && !burstState.burstGroups[0].frames[0].unresolvedReview,
       "unresolved=\(burstState.burstGroups.map { $0.hasUnresolved })")
expect("singleton_not_marked_winner",
       !burstState.frames[2].isBurstWinner && !burstState.burstGroups[1].isBurst,
       "singleton")
expect("initial_selection_and_comparison",
       burstState.selectedFrameId == "/shoot/A.arw"
           && burstState.visibleComparisonIds == ["/shoot/A.arw", "/shoot/B.arw"]
           && burstState.visibleComparisonFrames.count == 2,
       "sel=\(String(describing: burstState.selectedFrameId)) cmp=\(burstState.visibleComparisonIds)")

var filterState = SurveySessionState(frames: p21Frames)
filterState.filter = .picks
expect("filter_picks",
       filterState.filteredFrames.count == 1 && filterState.filteredFrames[0].path == "/shoot/A.arw",
       "picks=\(filterState.filteredFrames.count)")
filterState.filter = .review
expect("filter_review",
       filterState.filteredFrames.count == 1 && filterState.filteredFrames[0].path == "/shoot/B.arw",
       "review=\(filterState.filteredFrames.count)")
filterState.filter = .rejects
expect("filter_rejects",
       filterState.filteredFrames.count == 1 && filterState.filteredFrames[0].path == "/shoot/C.arw",
       "rejects=\(filterState.filteredFrames.count)")
filterState.filter = .unresolved
expect("filter_unresolved",
       filterState.filteredFrames.count == 2,
       "unresolved=\(filterState.filteredFrames.count)")
filterState.filter = .bursts
expect("filter_bursts",
       filterState.filteredFrames.count == 2,
       "bursts=\(filterState.filteredFrames.count)")
filterState.filter = .all
expect("filter_all", filterState.filteredFrames.count == 3, "all=\(filterState.filteredFrames.count)")

var bound = SurveySessionState(frames: p21Frames)
bound.visibleComparisonIds = [
    "/shoot/A.arw", "/shoot/A.arw", "/shoot/B.arw", "/shoot/C.arw",
    "/shoot/A.arw", "/shoot/B.arw", "/shoot/C.arw", "/shoot/A.arw",
]
expect("comparison_slots_dedupe_and_cap",
       bound.visibleComparisonIds == ["/shoot/A.arw", "/shoot/B.arw", "/shoot/C.arw"],
       "ids=\(bound.visibleComparisonIds.count)")

let triageJSON = #"{"items":[{"path":"/shoot/T1.ARW","burst_id":"b1","cull_score":70},{"path":"/shoot/T2.ARW","burst_id":"b1","cull_score":50},{"path":"/shoot/T3.ARW","burst_id":"b2","cull_score":40}]}"#
let triageFrames = (try? decodeCullReportJSON(Data(triageJSON.utf8))) ?? []
expect("triage_frames_decode_unflagged",
       triageFrames.count == 3 && triageFrames.allSatisfy { $0.flag == .unflagged && $0.decisionMode == "telemetry_only" },
       "count=\(triageFrames.count)")

var t = SurveySessionState(frames: triageFrames)
expect("triage_initial_selection",
       t.selectedFrameId == "/shoot/T1.ARW"
           && t.visibleComparisonIds == ["/shoot/T1.ARW", "/shoot/T2.ARW"]
           && t.frames[0].isBurstWinner && !t.frames[1].isBurstWinner,
       "sel=\(String(describing: t.selectedFrameId))")
t.handleKeyAction(.pick)
expect("key_pick", t.frames[0].flag == .pick, "flag=\(t.frames[0].flag)")
t.handleKeyAction(.reject)
expect("key_reject", t.frames[0].flag == .reject, "flag=\(t.frames[0].flag)")
t.handleKeyAction(.unflag)
expect("key_unflag", t.frames[0].flag == .unflagged, "flag=\(t.frames[0].flag)")

var undoState = SurveySessionState(frames: triageFrames)
let pristine = undoState
undoState.handleKeyAction(.pick)
undoState.handleKeyAction(.reject)
undoState.handleKeyAction(.undo)
expect("key_undo_restores_previous_triage",
       undoState.frames[0].flag == .pick && undoState.canUndo,
       "flag=\(undoState.frames[0].flag) canUndo=\(undoState.canUndo)")
undoState.handleKeyAction(.undo)
expect("key_undo_restores_unflagged",
       undoState.frames[0].flag == .unflagged && !undoState.canUndo
           && undoState == pristine,
       "flag=\(undoState.frames[0].flag) canUndo=\(undoState.canUndo)")
var emptyUndo = SurveySessionState(frames: triageFrames)
let beforeEmptyUndo = emptyUndo
emptyUndo.handleKeyAction(.undo)
expect("undo_empty_noop", emptyUndo == beforeEmptyUndo, "noop changed state")

var rate = SurveySessionState(frames: triageFrames)
rate.handleKeyAction(.star(3))
expect("key_star_sets_rating", rate.frames[0].starRating == 3, "stars=\(rate.frames[0].starRating)")
rate.handleKeyAction(.star(9))
expect("key_star_clamps_high", rate.frames[0].starRating == 5, "stars=\(rate.frames[0].starRating)")
rate.handleKeyAction(.star(-4))
expect("key_star_clamps_low", rate.frames[0].starRating == 0, "stars=\(rate.frames[0].starRating)")
rate.handleKeyAction(.color(.purple))
expect("key_color_sets_label", rate.frames[0].colorLabel == .purple, "color=\(rate.frames[0].colorLabel.rawValue)")

var nav = SurveySessionState(frames: triageFrames)
nav.handleKeyAction(.nextFrame)
expect("key_next_frame", nav.selectedFrameId == "/shoot/T2.ARW", "sel=\(String(describing: nav.selectedFrameId))")
nav.handleKeyAction(.nextFrame)
nav.handleKeyAction(.nextFrame)
expect("key_next_frame_wraps", nav.selectedFrameId == "/shoot/T1.ARW", "sel=\(String(describing: nav.selectedFrameId))")
nav.handleKeyAction(.prevFrame)
expect("key_prev_frame_wraps", nav.selectedFrameId == "/shoot/T3.ARW", "sel=\(String(describing: nav.selectedFrameId))")

var burstNav = SurveySessionState(frames: triageFrames)
burstNav.handleKeyAction(.nextBurst)
expect("key_next_burst",
       burstNav.selectedFrameId == "/shoot/T3.ARW"
           && burstNav.visibleComparisonIds == ["/shoot/T3.ARW"],
       "sel=\(String(describing: burstNav.selectedFrameId)) cmp=\(burstNav.visibleComparisonIds)")
burstNav.handleKeyAction(.prevBurst)
expect("key_prev_burst",
       burstNav.selectedFrameId == "/shoot/T1.ARW"
           && burstNav.visibleComparisonIds == ["/shoot/T1.ARW", "/shoot/T2.ARW"],
       "sel=\(String(describing: burstNav.selectedFrameId)) cmp=\(burstNav.visibleComparisonIds)")

var cmp = SurveySessionState(frames: triageFrames)
expect("compare_initial_active",
       cmp.isCompareActive && cmp.visibleComparisonIds == ["/shoot/T1.ARW", "/shoot/T2.ARW"],
       "cmp=\(cmp.visibleComparisonIds)")
cmp.handleKeyAction(.toggleCompare)
expect("compare_toggle_collapse",
       !cmp.isCompareActive && cmp.visibleComparisonIds == ["/shoot/T1.ARW"],
       "cmp=\(cmp.visibleComparisonIds)")
cmp.handleKeyAction(.toggleCompare)
expect("compare_toggle_expand",
       cmp.isCompareActive && cmp.visibleComparisonIds == ["/shoot/T1.ARW", "/shoot/T2.ARW"],
       "cmp=\(cmp.visibleComparisonIds)")

var loupe = SurveySessionState(frames: triageFrames)
loupe.handleKeyAction(.openLoupe)
expect("open_loupe_request",
       loupe.loupeRequestCount == 1 && loupe.lastLoupedFrameId == "/shoot/T1.ARW",
       "count=\(loupe.loupeRequestCount)")

expect("key_map_triage",
       SurveyKeyAction.action(forKey: "p") == .pick
           && SurveyKeyAction.action(forKey: "P") == .pick
           && SurveyKeyAction.action(forKey: "x") == .reject
           && SurveyKeyAction.action(forKey: "u") == .unflag
           && SurveyKeyAction.action(forKey: "z") == .undo,
       "triage key map")
expect("key_map_stars",
       (0...5).allSatisfy { SurveyKeyAction.action(forKey: String($0)) == .star($0) },
       "star key map")
expect("key_map_colors",
       SurveyKeyAction.action(forKey: "6") == .color(.red)
           && SurveyKeyAction.action(forKey: "7") == .color(.yellow)
           && SurveyKeyAction.action(forKey: "8") == .color(.green)
           && SurveyKeyAction.action(forKey: "9") == .color(.blue),
       "color key map")
expect("key_map_navigation",
       SurveyKeyAction.action(forKey: "]") == .nextBurst
           && SurveyKeyAction.action(forKey: "[") == .prevBurst
           && SurveyKeyAction.action(forKey: "\t") == .nextBurst
           && SurveyKeyAction.action(forKey: "c") == .toggleCompare
           && SurveyKeyAction.action(forKey: " ") == .openLoupe
           && SurveyKeyAction.action(forKey: "q") == nil,
       "nav key map")

var target = SurveySessionState(frames: triageFrames, targetPercent: 99)
expect("target_percent_init_clamped", target.targetPercent == 60, "pct=\(target.targetPercent)")
target.targetPercent = 90
expect("target_percent_high_clamped", target.targetPercent == 60, "pct=\(target.targetPercent)")
target.targetPercent = 5
expect("target_percent_low_clamped", target.targetPercent == 10, "pct=\(target.targetPercent)")
target.targetPercent = -30
expect("target_percent_negative_clamped", target.targetPercent == 10, "pct=\(target.targetPercent)")
target.targetPercent = 42
expect("target_percent_in_range_kept", target.targetPercent == 42, "pct=\(target.targetPercent)")
target.targetPercent = 60
expect("target_kept_count_60pct",
       target.keptCount == 2 && target.keptCountLabel == "2 of 3 kept",
       "kept=\(target.keptCount) label=\(target.keptCountLabel)")
target.targetPercent = 10
expect("target_kept_count_10pct_floor", target.keptCount == 1, "kept=\(target.keptCount)")
let emptyTarget = SurveySessionState()
expect("target_kept_count_empty",
       emptyTarget.keptCount == 0 && emptyTarget.keptCountLabel == "0 of 0",
       "kept=\(emptyTarget.keptCount)")

var scrub = SurveySessionState(frames: triageFrames, isScrubbingActive: false)
let beforeScrub = scrub
scrub.isScrubbingActive = true
expect("scrubbing_flag_true", scrub.isScrubbingActive && scrub != beforeScrub, "toggle true")
scrub.isScrubbingActive = false
expect("scrubbing_flag_toggles_clean", !scrub.isScrubbingActive && scrub == beforeScrub, "toggle back")

do {
    let encoded = try JSONEncoder().encode(legacyFrames)
    let wrapped = Data("{\"items\":".utf8) + encoded + Data("}".utf8)
    let decoded = try decodeCullReportJSON(wrapped)
    expect("roundtrip_encode_decode", decoded == legacyFrames, "decoded=\(decoded.count)")
} catch {
    expect("roundtrip_encode_decode", false, "threw \(error)")
}

var missingThrew = false
do { _ = try decodeCullReportJSON(Data("{\"ok\":true}".utf8)) } catch { missingThrew = true }
expect("decode_missing_items_throws", missingThrew, "missing items must throw")
var garbageThrew = false
do { _ = try decodeCullReportJSON(Data("{not json".utf8)) } catch { garbageThrew = true }
expect("decode_garbage_throws", garbageThrew, "invalid JSON must throw")
var emptyThrew = false
do { _ = try decodeCullReportJSON(Data()) } catch { emptyThrew = true }
expect("decode_empty_throws", emptyThrew, "empty payload must throw")

emitAndExit()'''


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


def model_behavior_probe(td):
    """Compile SurveyModels.swift + behavior harness with swiftc and assert every flag."""
    td.mkdir(parents=True, exist_ok=True)
    src = td / "main.swift"
    exe = td / "survey_probe"
    src.write_text(SWIFT_HARNESS, encoding="utf-8")
    if exe.exists():
        exe.unlink()
    r = run(["swiftc", "-swift-version", "6", MODEL, src, "-o", exe], timeout=300)
    if not check("survey_models_swift_compiles", r.returncode == 0,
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
    checks = payload.get("checks") or {}
    notes = payload.get("notes") or {}
    if not check("survey_harness_emits_json", bool(checks), (r.stderr or r.stdout)[-400:]):
        return
    missing = [name for name in EXPECTED_SWIFT_CHECKS if name not in checks]
    check("swift_expected_checks_present", not missing, f"missing={missing[:4]}")
    for name in sorted(checks):
        check(f"swift_{name}", checks.get(name) is True, notes.get(name, ""))
    check("survey_harness_exit_zero", r.returncode == 0, f"rc={r.returncode}")


def view_typecheck_probe():
    """Typecheck SurveyModeView.swift together with the full native app Swift surface."""
    swift_sources = sorted(str(p) for p in (ROOT / "src" / "app").rglob("*.swift"))
    bridging = ROOT / "src" / "bridge" / "bt_desktop_bridging.h"
    check("survey_view_in_typecheck_set", str(VIEW) in swift_sources, str(VIEW))
    check("survey_models_in_typecheck_set", str(MODEL) in swift_sources, str(MODEL))
    cmd = ["swiftc", "-typecheck", "-swift-version", "6", "-I", str(ROOT / "src"),
           "-import-objc-header", str(bridging), *swift_sources]
    r = run(cmd, timeout=600)
    check("survey_view_typechecks_with_app", r.returncode == 0,
          (r.stderr or r.stdout)[-1500:])


def static_checks():
    """Ban model tokens and absolute workstation paths in every new Track D file."""
    check("survey_models_exists", MODEL.is_file() and MODEL.stat().st_size > 1000)
    check("survey_view_exists", VIEW.is_file() and VIEW.stat().st_size > 1000)
    model_text = MODEL.read_text(encoding="utf-8")
    view_text = VIEW.read_text(encoding="utf-8")
    check("survey_models_pure_foundation",
          "import Foundation" in model_text and "import SwiftUI" not in model_text
          and "import AppKit" not in model_text)
    check("survey_models_keyboard_actions",
          all(token in model_text for token in (
              "case pick", "case reject", "case unflag", "case star(Int)",
              "case nextFrame", "case prevFrame", "case nextBurst", "case prevBurst",
              "case toggleCompare", "case undo", "case openLoupe")))
    check("survey_models_decoder", "decodeCullReportJSON" in model_text)
    check("survey_view_uses_design_tokens",
          all(token in view_text for token in ("BTTheme.", "BTSpace.", "BTRadius.")))
    check("survey_view_handles_keyboard",
          ".onKeyPress" in view_text and ".focusable()" in view_text)
    check("survey_view_exposes_callbacks",
          all(token in view_text for token in (
              "onApplyCropCandidate", "onApplyStyle", "onOpenLoupe", "onCommitTriage")))
    check("survey_view_scrub_status_pill", "AI paused · 120 Hz Metal priority" in view_text)
    check("survey_view_photo_card_fixed_frame",
          ".frame(maxWidth: .infinity, minHeight: 164, maxHeight: 164)" in view_text
          and ".clipShape(RoundedRectangle(cornerRadius: BTRadius.md))" in view_text
          and "RoundedRectangle(cornerRadius: BTRadius.md).fill(BTTheme.canvasWell)" not in view_text)
    check("survey_view_plain_photographer_labels",
          '"Blur risk"' in view_text and '"Underexp."' in view_text
          and "Blur noul" not in view_text and "Under noul" not in view_text)
    check("survey_view_pending_triage_feedback",
          "onStateChange: ((SurveySessionState) -> Void)? = nil" in view_text
          and ".onChange(of: state)" in view_text and "onStateChange?(newState)" in view_text
          and "private var pendingTriageCount: Int" in view_text
          and "private var triageBaseline" in view_text)
    check("survey_view_typography_polish",
          "private var selectionPosition: String" in view_text
          and "DarkroomBadge(\n                selectionPosition," in view_text
          and 'Text("P\\u{00A0}Pick' in view_text
          and "6–\\u{2060}9\\u{00A0}Color" in view_text
          and 'Text("Cull to target")\n                .font(BTTheme.fontSection)\n'
              '                .foregroundStyle(BTTheme.textSecondary)\n'
              '                .lineLimit(1)\n'
              '                .fixedSize(horizontal: true, vertical: false)' in view_text)
    scopes_text = SCOPES.read_text(encoding="utf-8")
    check("proscopes_gamut_single_line",
          all(token in scopes_text for token in (
              'Label("Gamut", systemImage:',
              ".lineLimit(1)",
              ".fixedSize(horizontal: true, vertical: false)",
              ".frame(minWidth: 72, idealWidth: 112, maxWidth: 148)"))
          and ".frame(width: 148)" not in scopes_text)
    check("survey_view_async_thumbnail_cache",
          "actor SurveyThumbnailLoader" in view_text and "Task.detached" in view_text)
    banned = ["Depth " + "Anything", "depth_" + "anything", "CL" + "IP",
              "LFM" + "3", "LFM" + "3-1.7B"]
    abs_tokens = ["/Us" + "ers/", "/Vol" + "umes/", "/ho" + "me/"]
    hits = []
    for path in (MODEL, VIEW, SELF):
        text = path.read_text(encoding="utf-8")
        for token in banned:
            if token in text:
                hits.append(f"{path.name}:banned:{token}")
        for token in abs_tokens:
            if token in text:
                hits.append(f"{path.name}:abs:{token}")
    check("no_banned_models_or_abs_paths", not hits, str(hits[:4]))


def main():
    static_checks()
    model_behavior_probe(TD)
    view_typecheck_probe()
    print(f"P21 survey UI: {CHECKS_RUN} checks, {len(FAILURES)} failed")
    return 1 if FAILURES else 0


if __name__ == "__main__":
    sys.exit(main())
