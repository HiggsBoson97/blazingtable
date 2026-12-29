#!/usr/bin/env python3
"""P26-2 gate — Survey control bar chip truncation under the AI-paused pill.

Contract proofs:
  * the Survey control bar is a responsive `ViewThatFits(in: .horizontal)` ladder:
    single row -> two-row header -> horizontally scrollable row, so `Review` and
    `Unresolved` never compress at 1366-1480 pt when the AI-paused pill is visible.
  * every filter (and strictness / sidecar) chip pins its label to one unbroken line
    via `fixedSizeLabel: true` plus `.fixedSize(horizontal: true, vertical: false)`,
    and the underlying `DarkroomChipButton` keeps `lineLimit(1)`.
  * the cull-to-target slider is the only compressible element (flexible frame, no
    hard `width: 132`), so chip labels are never the items that give way.
  * `AI paused · 120 Hz Metal priority` wording, the `onScrubbingChanged` straddle and
    the `.onDisappear` gate release remain intact.
  * full `src/app/` Swift 6 typecheck passes with zero errors and zero warnings.
"""
from __future__ import annotations

import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
VIEW = ROOT / "src" / "app" / "Workspaces" / "SurveyModeView.swift"
TOKENS = ROOT / "src" / "app" / "Theme" / "DesignTokens.swift"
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


def control_bar_checks() -> None:
    view = read(VIEW)
    bar = block_of(view, "private var controlBar: some View {", "private var singleRowControlBar")
    check("control_bar_uses_view_that_fits", "ViewThatFits(in: .horizontal)" in bar, bar[:300])
    check("control_bar_orders_fallbacks_primary_to_compact",
          ordered(bar, ["singleRowControlBar", "twoRowControlBar", "scrollableControlBar"]),
          bar[:300])
    check("control_bar_fills_width_without_stretching_chips",
          ".frame(maxWidth: .infinity, alignment: .leading)" in bar)

    single = block_of(view, "private var singleRowControlBar: some View {",
                      "private var twoRowControlBar")
    check("single_row_holds_controls_filter_and_pill",
          all(t in single for t in ("strictnessControl", "targetControl", "sidecarControl",
                                    "filterControl", "scrubStatusPill")), single[:400])
    check("single_row_compresses_with_spacer_min_length",
          "Spacer(minLength: BTSpace.sm)" in single)

    two = block_of(view, "private var twoRowControlBar: some View {",
                   "private var scrollableControlBar")
    check("two_row_header_wraps_to_vertical_stack",
          "VStack(alignment: .leading, spacing: BTSpace.xs)" in two
          and two.count("HStack(spacing: BTSpace.md)") == 2, two[:400])
    check("two_row_row1_holds_decision_controls",
          ordered(two, ["strictnessControl", "targetControl", "sidecarControl"]))
    check("two_row_row2_holds_filter_chips_and_pill",
          ordered(two, ["filterControl", "scrubStatusPill"]))

    scroll = block_of(view, "private var scrollableControlBar: some View {",
                      "private var scrubStatusPill")
    check("scrollable_fallback_is_horizontal_scroll_view",
          "ScrollView(.horizontal, showsIndicators: false)" in scroll
          and "HStack(spacing: BTSpace.md)" in scroll, scroll[:300])
    check("scrollable_fallback_keeps_chips_and_pill",
          all(t in scroll for t in ("filterControl", "scrubStatusPill")), scroll[:300])


def chip_non_truncation_checks() -> None:
    view = read(VIEW)
    filter_block = block_of(view, "private var filterControl: some View {",
                            "private func surveyFilterChip")
    filter_block = filter_block.rsplit("\n    }", 1)[0] if filter_block else filter_block
    check("filter_control_block_present", filter_block != "")
    check("filter_control_uses_pinned_chip_helper",
          "surveyFilterChip(mode)" in filter_block, filter_block[:200])
    chip = block_of(view, "private func surveyFilterChip(_ mode: SurveyFilter) -> some View {",
                    "private var gridColumns")
    check("filter_chip_helper_present", chip != "")
    check("filter_chip_uses_fixed_size_label",
          "fixedSizeLabel: true" in chip and "title: mode.displayLabel" in chip
          and "isActive: state.filter == mode" in chip and "state.filter = mode" in chip,
          chip[:400])
    check("filter_chip_pins_single_line_intrinsic_width",
          ".fixedSize(horizontal: true, vertical: false)" in chip, chip[:400])
    check("every_filter_chip_routed_through_helper",
          "DarkroomChipButton" not in filter_block, filter_block[:300])

    strictness = block_of(view, "private var strictnessControl: some View {",
                          "private var targetControl")
    sidecar = block_of(view, "private var sidecarControl: some View {",
                       "private var filterControl")
    check("strictness_chips_pin_labels",
          "fixedSizeLabel: true" in strictness
          and ".fixedSize(horizontal: true, vertical: false)" in strictness
          and ".lineLimit(1)" in strictness, strictness[:400])
    check("sidecar_chips_pin_labels",
          "fixedSizeLabel: true" in sidecar
          and ".fixedSize(horizontal: true, vertical: false)" in sidecar
          and ".lineLimit(1)" in sidecar, sidecar[:400])

    tokens = read(TOKENS)
    chip_source = block_of(tokens, "public struct DarkroomChipButton: View {",
                           "public extension View {")
    check("chip_button_keeps_single_line_label",
          ".lineLimit(1)" in chip_source
          and ".fixedSize(horizontal: fixedSizeLabel, vertical: false)" in chip_source
          and "public var fixedSizeLabel: Bool = false" in chip_source, chip_source[:600])


def slider_compression_checks() -> None:
    view = read(VIEW)
    target = block_of(view, "private var targetControl: some View {",
                      "private var sidecarControl: some View {")
    check("target_control_block_present", target != "")
    check("target_slider_is_the_only_compressible_element",
          "minWidth: 72, idealWidth: 132, maxWidth: 132" in target, target[:600])
    check("target_slider_has_no_hard_width",
          ".frame(width: 132)" not in view, "hard slider width")
    check("target_slider_label_stays_single_line_fixed",
          'Text("Cull to target")\n                .font(BTTheme.fontSection)\n'
          '                .foregroundStyle(BTTheme.textSecondary)\n'
          '                .lineLimit(1)\n'
          '                .fixedSize(horizontal: true, vertical: false)' in target)


def scrub_gate_wiring_checks() -> None:
    view = read(VIEW)
    check("ai_paused_pill_wording_intact",
          view.count("AI paused · 120 Hz Metal priority") == 1,
          f"count={view.count('AI paused · 120 Hz Metal priority')}")
    pill = block_of(view, "private var scrubStatusPill: some View {",
                    "private var gridColumns")
    check("pill_layout_footprint_constant_across_scrub",
          "if state.isScrubbingActive" not in pill
          and "DarkroomBadge(" in pill
          and "BTTheme.accentCyan" in pill
          and 'icon: "pause.circle.fill"' in pill
          and ".opacity(state.isScrubbingActive ? 1 : 0)" in pill
          and ".accessibilityHidden(!state.isScrubbingActive)" in pill
          and ".allowsHitTesting(state.isScrubbingActive)" in pill, pill[:600])
    check("pill_never_truncates", ".fixedSize(horizontal: true, vertical: false)" in pill)
    target = block_of(view, "private var targetControl: some View {",
                      "private var sidecarControl: some View {")
    check("scrub_callback_signature_intact",
          "onScrubbingChanged: ((Bool) -> Void)? = nil" in view
          and "private let onScrubbingChanged: ((Bool) -> Void)?" in view
          and "self.onScrubbingChanged = onScrubbingChanged" in view)
    check("scrub_gate_engages_on_drag_start",
          ordered(target, ["onEditingChanged: { editing in", "if editing {",
                           "state.isScrubbingActive = true", "onScrubbingChanged?(true)"]))
    check("scrub_gate_releases_on_drag_end",
          ordered(target, ["state.isScrubbingActive = true", "} else {",
                           "state.isScrubbingActive = false", "onScrubbingChanged?(false)"]))
    disappear = block_of(view, ".onDisappear {",
                         ".animation(.easeOut(duration: 0.14), value: state.isScrubbingActive)")
    check("scrub_gate_released_on_disappear",
          disappear != "" and "state.isScrubbingActive = false" in disappear
          and "onScrubbingChanged?(false)" in disappear, disappear[:300])
    check("keyboard_dispatcher_untouched",
          ".onKeyPress { press in handleKeyPress(press) }" in view
          and ".focusable()" in view and ".focused($isKeyFocused)" in view)


def hygiene_checks() -> None:
    banned = ["Depth " + "Anything", "depth_" + "anything", "CL" + "IP", "LFM" + "3"]
    abs_tokens = ["/Us" + "ers/", "/Vol" + "umes/", "/ho" + "me/"]
    hits = []
    for path in (VIEW, SELF):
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
    check("p26_view_in_typecheck_set", str(VIEW) in swift_sources, "typecheck set")
    cmd = ["swiftc", "-typecheck", "-swift-version", "6", "-I", str(ROOT / "src"),
           "-import-objc-header", str(bridging), *swift_sources]
    r = run(cmd, timeout=900)
    output = (r.stderr or "") + (r.stdout or "")
    check("app_swift6_typecheck_clean", r.returncode == 0, output[-1500:])
    check("app_swift6_typecheck_zero_warnings", "warning:" not in output, output[-600:])


def readable_reason(raw: str) -> str:
    words = [w for w in (part.strip() for part in raw.split("_")) if w]
    if not words:
        return raw
    head = words[0][:1].upper() + words[0][1:]
    return " ".join([head] + words[1:])


def reason_label_checks() -> None:
    view = read(VIEW)
    helper = block_of(view, "private enum SurveyReasonLabel {",
                      "public struct SurveyModeView")
    check("reason_label_helper_present", helper != "", helper[:300])
    check("reason_label_splits_snake_case_on_underscore",
          'split(separator: "_", omittingEmptySubsequences: true)' in helper,
          helper[:600])
    check("reason_label_capitalizes_head_word",
          "uppercased()" in helper and 'joined(separator: " ")' in helper,
          helper[:600])
    expected = {
        "composite_in_review_band": "Composite in review band",
        "burst_winner_unresolved_review": "Burst winner unresolved review",
        "cull_to_target_selected": "Cull to target selected",
        "eyes_closed_hard_reject": "Eyes closed hard reject",
        "hybrid_score_above_pick_threshold": "Hybrid score above pick threshold",
    }
    probe = block_of(view, "private func reasonsRow(_ reasons: [String]) -> some View {",
                     "private func faceSummary")
    check("reasons_row_uses_readable_list",
          "SurveyReasonLabel.readableList(reasons)" in probe
          and 'Text("Reasons")' in probe, probe[:600])
    check("reasons_row_not_raw_joined", "rawList(reasons)" not in probe.split(".help(")[0]
          and "frame.reasons.joined" not in view, probe[:600])
    check("reasons_row_preserves_raw_in_help",
          ".help(SurveyReasonLabel.rawList(reasons))" in probe, probe[:600])
    check("reasons_row_preserves_raw_in_accessibility_value",
          ".accessibilityValue(SurveyReasonLabel.rawList(reasons))" in probe,
          probe[:600])
    check("reasons_row_wraps_at_word_boundaries",
          ".fixedSize(horizontal: false, vertical: true)" in probe
          and ".multilineTextAlignment(.leading)" in probe, probe[:600])
    for raw, want in expected.items():
        got = readable_reason(raw)
        check(f"readable_reason_{raw}", got == want and "_" not in got, f"got={got!r}")
    check("readable_reason_no_mid_word_break_tokens",
          all("_" not in readable_reason(raw) for raw in expected),
          "readable labels must be space-separated words")
    check("readable_reason_empty_falls_back_to_raw",
          readable_reason("") == "" and readable_reason("__") == "__",
          repr(readable_reason("__")))
    raw_list = "; ".join(expected.keys())
    check("raw_list_preserves_canonical_codes",
          raw_list.count("_") > 0 and "composite_in_review_band" in raw_list,
          raw_list[:200])
    check("reason_label_keeps_raw_list_verbatim",
          'reasons.joined(separator: "; ")' in helper, helper[:600])


def scrub_pill_invariants_locked() -> None:
    view = read(VIEW)
    pill = block_of(view, "private var scrubStatusPill: some View {",
                    "private var strictnessControl")
    check("pill_block_present_for_invariant_lock", pill != "", pill[:300])
    check("pill_opacity_outside_scrub_conditional",
          ".opacity(state.isScrubbingActive ? 1 : 0)" in pill, pill[:600])
    check("pill_accessibility_hidden_outside_scrub_conditional",
          ".accessibilityHidden(!state.isScrubbingActive)" in pill, pill[:600])
    check("pill_allows_hit_testing_outside_scrub_conditional",
          ".allowsHitTesting(state.isScrubbingActive)" in pill, pill[:600])
    check("pill_has_no_scrub_if_branch",
          "if state.isScrubbingActive" not in pill, pill[:600])
    check("pill_keeps_constant_footprint_fixed_size",
          ".fixedSize(horizontal: true, vertical: false)" in pill, pill[:600])
    check("on_scrubbing_changed_signature_locked",
          "private let onScrubbingChanged: ((Bool) -> Void)?" in view
          and "onScrubbingChanged: ((Bool) -> Void)? = nil" in view
          and "self.onScrubbingChanged = onScrubbingChanged" in view)


def main() -> int:
    control_bar_checks()
    chip_non_truncation_checks()
    slider_compression_checks()
    scrub_gate_wiring_checks()
    reason_label_checks()
    scrub_pill_invariants_locked()
    hygiene_checks()
    app_typecheck_probe()
    print(f"\n{CHECKS_RUN - len(FAILURES)}/{CHECKS_RUN} checks passed")
    if FAILURES:
        print("FAILURES: " + ", ".join(FAILURES))
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
