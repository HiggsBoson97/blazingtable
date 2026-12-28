#!/usr/bin/env python3
"""P23-C gate — Blazingtable.app drains honest telemetry and warms hs-decide-1-flash live.

Contract proofs:
  * `@DarkroomMetalCanvas.swift@` never initialises a fresh all-zero `@bt_stats_c()@` for the
    drained async slot: `@drainPendingDrawable@` seeds from the last committed frame telemetry, the
    publish stays guarded so a zeroed struct never reaches `@onStats@` / `@document.refreshHistogram()@`,
    and the R2 #8 C ABI contract (`@bt_wait_for_drawable_completion@` folds only nan/inf/gpu_ms) is
    untouched.
  * `@bt_studio_decisional_status|warm|evict|set_scrubbing@` are wrapped in
    `@src/app/Core/StudioKernelClient.swift@` and wired live through `@PipeDocument+Studio.swift@`,
    `@DarkroomMetalCanvas.swift@` (scrub gate sync) and `@VelocityShootPrototype.swift@` (warm on
    entering Survey Mode / shoot culling, evict on leaving) — off the main thread.
  * a missing bundle surfaces an honest `@.notInstalled@` state plus the exact
    `@blazingtable models install --model hs-decide-1-flash@` hint; there is no silent fallback.
  * `@src/app/`@ typechecks under Swift 6 with zero warnings or errors.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CANVAS = ROOT / "src" / "app" / "Canvas" / "DarkroomMetalCanvas.swift"
CLIENT = ROOT / "src" / "app" / "Core" / "StudioKernelClient.swift"
STUDIO = ROOT / "src" / "app" / "Core" / "PipeDocument+Studio.swift"
PROTO = ROOT / "src" / "app" / "Workspaces" / "VelocityShootPrototype.swift"
CAPI = ROOT / "src" / "studio" / "studio_capi.h"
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
    """Slice from `start` up to the next `end` marker; "" when either marker is missing."""
    i = text.find(start)
    if i < 0:
        return ""
    j = text.find(end, i + len(start))
    if j < 0:
        return ""
    return text[i:j]


def drain_telemetry_checks() -> None:
    canvas = read(CANVAS)
    drain = block_of(canvas, "    private func drainPendingDrawable(eng: OpaquePointer) {",
                     "    public override func viewDidMoveToWindow()")
    check("drain_block_present", drain != "" and "bt_wait_for_drawable_completion" in drain)
    check("drain_does_not_zero_initialize_bt_stats_c",
          "var drainStats = bt_stats_c()" not in drain
          and "var drainStats = seed ?? bt_stats_c()" in drain,
          "fresh zeroed bt_stats_c() would publish fake telemetry")
    check("drain_seeds_from_last_committed_stats",
          "private var lastCommittedStats: bt_stats_c?" in canvas
          and "let seed = lastCommittedStats ?? pendingStats" in drain,
          "drain must seed from the last known frame")
    check("drain_publish_is_guarded_by_known_frame_and_folded_fields",
          "guard let seed," in drain
          and "drainStats.nan_count != seed.nan_count" in drain
          and "drainStats.inf_count != seed.inf_count" in drain
          and "drainStats.gpu_ms != seed.gpu_ms" in drain
          and 0 <= drain.find("guard let seed,") < drain.find("onStats?(drainStats)"),
          "zeroed struct must never reach onStats / refreshHistogram()")
    check("drain_publishes_only_the_drained_struct",
          drain.count("onStats?(") == 1 and "onStats?(drainStats)" in drain)
    check("drain_surfaces_failure_honestly",
          "lastDrawableError = message" in drain and "onDrawableError?(message)" in drain)
    check("canvas_tracks_last_committed_stats_on_every_publish",
          canvas.count("lastCommittedStats = stats") >= 5
          and "lastCommittedStats = drainStats" in drain)
    draw = block_of(canvas, "    public func draw(in view: MTKView) {",
                    "    /// WHY: bt_wait_for_drawable_completion()")
    async_branch = block_of(draw, "        if interactiveScrubbing {", "            return\n        }")
    check("async_branch_records_commit_stats_without_publishing",
          "bt_render_to_texture_async(eng, dstPtr, &stats)" in async_branch
          and "pendingAsyncStats = stats" in async_branch
          and "onStats?(" not in async_branch)
    check("canvas_ready_to_drain_has_honest_seed",
          "private var pendingAsyncStats: bt_stats_c?" in canvas
          and "pendingAsyncStats = nil" in canvas)
    # WHY: the R2 #8 C ABI contract is untouched — no bridge edit, the four fold rules stay as shipped.
    capi = read(ROOT / "src" / "bridge" / "bt_capi.h")
    check("capi_r2_fold_contract_untouched",
          "leaves every field of *out_stats untouched" in capi
          and "bt_wait_for_drawable_completion" in capi)


def decisional_client_checks() -> None:
    client = read(CLIENT)
    check("client_wraps_status",
          "bt_studio_decisional_status(handle, &raw)" in client
          and "public func decisionalStatus() -> StudioDecisionalStatus?" in client
          and "public struct StudioDecisionalStatus" in client)
    check("client_wraps_warm",
          "bt_studio_decisional_warm(handle, &err, Int32(err.count))" in client
          and "public func decisionalWarm() throws" in client)
    check("client_wraps_evict",
          "bt_studio_decisional_evict(handle, &err, Int32(err.count))" in client
          and "public func decisionalEvict() throws" in client)
    check("client_wraps_set_scrubbing",
          "bt_studio_decisional_set_scrubbing(handle, active)" in client
          and "public func setDecisionalScrubbing(_ active: Bool) -> Bool" in client)
    check("client_teardown_never_blocks_on_evict",
          "deinit { bt_studio_destroy(handle) }" in client
          and "decisionalEvict()" not in block_of(client, "deinit {", "}"))
    check("client_surfaces_model_not_installed_typed_error",
          'message.contains("[MODEL_NOT_INSTALLED]")' in client
          and 'type: missing ? "MODEL_NOT_INSTALLED" : "DECISIONAL_WARM_FAILED"' in client
          and "hints: missing ? [Self.decisionalInstallCommand] : []" in client
          and "public var isModelNotInstalled: Bool { type == \"MODEL_NOT_INSTALLED\" }" in client)
    check("client_carries_the_exact_install_command",
          'public static let decisionalInstallCommand = "blazingtable models install --model hs-decide-1-flash"'
          in client)
    capi = read(CAPI)
    check("capi_exposes_all_four_decisional_symbols",
          all(sym in capi for sym in ("bt_studio_decisional_status",
                                      "bt_studio_decisional_warm",
                                      "bt_studio_decisional_evict",
                                      "bt_studio_decisional_set_scrubbing")))


def decisional_document_checks() -> None:
    studio = read(STUDIO)
    check("document_state_has_all_six_honest_cases",
          all(case in studio for case in ("case idle", "case warming", "case warm", "case paused",
                                          "case notInstalled", "case error(String)")))
    check("document_projects_state_and_install_hint",
          "public var decisionalWarmModelPlaceholder" not in studio
          and "public var decisionalWarmState: DecisionalWarmState { DecisionalResidency.shared.state }" in studio
          and "public var decisionalInstallHint: String? { DecisionalResidency.shared.installHint }" in studio)
    check("document_warms_off_the_main_thread",
          "public func warmDecisionalModel()" in studio
          and "DecisionalResidency.shared.warm(using: studio)" in studio
          and "Task.detached(priority: .utility)" in studio
          and "try studio.decisionalWarm()" in studio)
    check("document_coordinator_is_observable_and_idempotent",
          "@Observable" in studio and "public final class DecisionalResidency" in studio
          and "guard !coldStartInFlight else { return }" in studio)
    check("document_syncs_the_cooperative_scrub_gate",
          "public func syncDecisionalScrubbing()" in studio
          and "let active = isInteractiveScrubbing || PipeDocument.interactiveScrubbingActive" in studio
          and "DecisionalResidency.shared.syncScrubbing(active, using: studio)" in studio
          and "studio.setDecisionalScrubbing(active)" in studio)
    check("document_releases_weights_without_blocking",
          "public func releaseDecisionalModel()" in studio
          and "DecisionalResidency.shared.evict(using: studio)" in studio
          and "_ = try? studio.decisionalEvict()" in studio)
    check("document_handles_model_not_installed_honestly",
          "kernelError.isModelNotInstalled" in studio
          and "state = .notInstalled" in studio
          and "installHint = StudioKernelClient.decisionalInstallCommand" in studio
          and "state = .error(Self.message(of: error))" in studio)
    check("document_never_claims_warm_before_residency",
          "state = .warming" in studio
          and "let status = studio.decisionalStatus()" in studio
          and "state = status?.pausedForScrub == true ? .paused : .warm" in studio)


def decisional_ui_wiring_checks() -> None:
    proto = read(PROTO)
    canvas = read(CANVAS)
    check("prototype_warms_on_open_and_survey_mode",
          ".onAppear {" in proto
          and proto.count("doc.warmDecisionalModel()") >= 2
          and "if mode == .survey {" in proto)
    check("prototype_releases_on_disappear",
          "doc.releaseDecisionalModel()" in proto
          and "doc.resetInteractiveScrubbing()" in proto)
    check("prototype_syncs_scrubbing_gate_on_impact_drag",
          "doc.beginInteractiveScrubbing(PipeDocument.shootImpactScrubHolder)" in proto
          and "doc.endInteractiveScrubbing(PipeDocument.shootImpactScrubHolder)" in proto
          and proto.count("doc.syncDecisionalScrubbing()") >= 2)
    badge = block_of(proto, "    private var decisionalBadge: some View {", "    private var surveyStage: some View {")
    check("prototype_badge_is_honest_for_every_state",
          badge != ""
          and "case .warming:" in badge and "case .warm:" in badge and "case .paused:" in badge
          and "case .notInstalled:" in badge and "case .error(let message):" in badge
          and "doc.decisionalInstallHint" in badge
          and "decisionalBadge" in proto)
    check("canvas_syncs_scrubbing_gate_on_live_gestures",
          canvas.count("document.syncDecisionalScrubbing()") >= 4
          and "doc.syncDecisionalScrubbing()" in canvas,
          "direct-scrub, speed-edit and crop/straighten gestures must push the gate to the helper")
    check("badge_never_hides_a_missing_model",
          "DarkroomBadge(state.badgeText, tint: BTTheme.rejectRed" in proto
          and ".textSelection(.enabled)" in proto)


def hygiene_checks() -> None:
    banned = ["Depth " + "Anything", "depth_" + "anything", "CL" + "IP", "LFM" + "3",
              "telemetry" + "_only fallback"]
    abs_tokens = ["/Us" + "ers/", "/Vol" + "umes/", "/ho" + "me/"]
    hits = []
    for path in (CANVAS, CLIENT, STUDIO, PROTO, SELF):
        text = read(path)
        for token in banned:
            if token in text:
                hits.append(f"{path.name}:banned:{token}")
        for token in abs_tokens:
            if token in text:
                hits.append(f"{path.name}:abs:{token}")
    check("p23_files_carry_no_banned_tokens_or_abs_paths", not hits, str(hits[:4]))


def app_typecheck_probe() -> None:
    swift_sources = sorted(str(p) for p in (ROOT / "src" / "app").rglob("*.swift"))
    bridging = ROOT / "src" / "bridge" / "bt_desktop_bridging.h"
    check("p23_files_in_typecheck_set",
          all(str(p) in swift_sources for p in (CANVAS, CLIENT, STUDIO, PROTO)), "typecheck set")
    cmd = ["swiftc", "-typecheck", "-swift-version", "6", "-I", str(ROOT / "src"),
           "-import-objc-header", str(bridging), *swift_sources]
    r = run(cmd, timeout=900)
    output = (r.stderr or "") + (r.stdout or "")
    check("app_swift6_typecheck_clean", r.returncode == 0, output[-1500:])
    check("app_swift6_typecheck_zero_warnings", "warning:" not in output, output[-600:])


def main() -> int:
    drain_telemetry_checks()
    decisional_client_checks()
    decisional_document_checks()
    decisional_ui_wiring_checks()
    hygiene_checks()
    app_typecheck_probe()
    print(f"P23-C app warm & drain: {CHECKS_RUN} checks, {len(FAILURES)} failed")
    return 1 if FAILURES else 0


if __name__ == "__main__":
    sys.exit(main())
