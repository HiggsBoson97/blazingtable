#!/usr/bin/env python3
"""P23-D gate — Theme scrub-gate routing and narrow Cull > Loupe SCOPE tab labels.

Contract proofs:
  * every grading slider in src/app/Theme/DesignTokens.swift and
    src/app/Theme/VisualGradingControls.swift drags through doc.coalesceHandler
    (SchemaHSL8, FourWayColorWheelsView, VisualHSLEqualizerView) and the drag bars
    (SchemaEVBands, InteractiveToneCurveView) hold the shared P22-C interactive scrub
    gate; the private coalesceHandler closures that bypassed it are gone, and the only
    direct beginCoalescedEdit() / endCoalescedEdit() pairs left in Theme/ are the
    non-slider reset / preset action boundaries.
  * the scope pill switcher can never break a label mid-word (His/t, Vect/or, Wav/e,
    Para/de): the shared ScopePillSwitcher pins lineLimit(1) plus
    fixedSize(horizontal: true, vertical: false), and both ProScopesView (Cull > Loupe)
    and LiveScopeView wrap the switcher in ViewThatFits so a narrow sidebar degrades to a
    scrollable / two-row layout instead of squeezing the labels. Every label and tooltip
    (ProScopeMode, ScopeMode) stays verbatim.
  * src/app/ typechecks under Swift 6 with zero errors and zero new warnings.
"""
from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DESIGN = ROOT / "src" / "app" / "Theme" / "DesignTokens.swift"
GRADING = ROOT / "src" / "app" / "Theme" / "VisualGradingControls.swift"
SCOPES = ROOT / "src" / "app" / "Theme" / "ProScopesView.swift"
SELF = Path(__file__).resolve()
FAILURES: list[str] = []
CHECKS_RUN = 0

# WHY: the only direct coalesced-edit pairs left in Theme/ are one-shot button actions, never
# WHY: interactive drags; a slider drag must hold the shared scrub gate via doc.coalesceHandler.
ACTION_BOUNDARIES = {"resetAll", "resetBand", "writeAll", "applySkinBalance"}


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


FUNC_RE = re.compile(
    r"^[ \t]*(?:@[A-Za-z_][A-Za-z0-9_]*[ \t]+)*"
    r"(?:(?:private|fileprivate|internal|public|static|override|mutating|nonisolated)[ \t]+)*"
    r"(?:func|var)[ \t]+([A-Za-z_][A-Za-z0-9_]*)")


def direct_coalesce_sites(text: str) -> list[tuple[str, str]]:
    """Every direct beginCoalescedEdit()/endCoalescedEdit() call paired with its enclosing member."""
    lines = text.splitlines()
    sites: list[tuple[str, str]] = []
    for index, line in enumerate(lines):
        if "beginCoalescedEdit()" in line or "endCoalescedEdit()" in line:
            owner = "?"
            for back in range(index, -1, -1):
                match = FUNC_RE.match(lines[back])
                if match:
                    owner = match.group(1)
                    break
            sites.append((owner, line.strip()))
    return sites

def scrub_wiring_checks():
    design = read(DESIGN)
    grading = read(GRADING)

    check("theme_private_coalesce_closure_retired",
          "private var coalesceHandler" not in design
          and "private var coalesceHandler" not in grading
          and "if editing { doc.beginCoalescedEdit() } else { doc.endCoalescedEdit() }" not in design
          and "if editing { doc.beginCoalescedEdit() } else { doc.endCoalescedEdit() }" not in grading,
          "private coalesce closures")

    hsl8 = block_of(design, "struct SchemaHSL8: View {", "// MARK: - Minimal Wrapping Row")
    check("schema_hsl8_sliders_use_doc_coalesce_handler",
          hsl8.count("onEditingChanged: doc.coalesceHandler") == 3
          and "coalesceHandler" not in hsl8.replace("doc.coalesceHandler", "")
          and "beginCoalescedEdit" not in hsl8
          and "endCoalescedEdit" not in hsl8,
          f"handlers={hsl8.count('onEditingChanged: doc.coalesceHandler')}")

    wheels = block_of(grading, "public struct FourWayColorWheelsView: View {",
                      "// MARK: - InteractiveToneCurveView")
    wheel_owners = [owner for owner, _ in direct_coalesce_sites(wheels)]
    check("four_way_color_wheels_use_doc_coalesce_handler",
          "onEditingChanged: doc.coalesceHandler" in wheels
          and "coalesceHandler" not in wheels.replace("doc.coalesceHandler", "")
          and wheel_owners == ["resetAll", "resetAll"],
          f"direct_sites={wheel_owners}")

    hsl = block_of(grading, "public struct VisualHSLEqualizerView: View {",
                   "static func luminanceTrack")
    hsl_handlers = hsl.count("onEditingChanged: doc.coalesceHandler")
    hsl_owners = [owner for owner, _ in direct_coalesce_sites(hsl)]
    check("visual_hsl_equalizer_sliders_use_doc_coalesce_handler",
          hsl_handlers == 3
          and "coalesceHandler" not in hsl.replace("doc.coalesceHandler", "")
          and set(hsl_owners) <= ACTION_BOUNDARIES
          and hsl_owners.count("resetAll") == 2
          and hsl_owners.count("resetBand") == 2
          and hsl_owners.count("applySkinBalance") == 2,
          f"handlers={hsl_handlers} direct_sites={hsl_owners}")

    evbands = block_of(design, "struct SchemaEVBands: View {", "// MARK: - 8-Hue HSL Editor")
    check("schema_ev_bands_drag_holds_scrub_gate",
          "doc.coalesceHandler(true)" in evbands
          and "doc.coalesceHandler(false)" in evbands
          and "beginCoalescedEdit" not in evbands
          and "endCoalescedEdit" not in evbands,
          "ev bands drag")

    check("theme_direct_coalesce_sites_are_action_boundaries_only",
          direct_coalesce_sites(design) == []
          and {owner for owner, _ in direct_coalesce_sites(grading)} <= ACTION_BOUNDARIES,
          "design=" + str(direct_coalesce_sites(design))
          + " grading=" + str(sorted({o for o, _ in direct_coalesce_sites(grading)})))

    curve = block_of(grading, "public struct InteractiveToneCurveView: View {",
                     "// MARK: - VisualHSLEqualizerView")
    curve_owners = [owner for owner, _ in direct_coalesce_sites(curve)]
    check("interactive_tone_curve_drag_holds_scrub_gate",
          "doc.coalesceHandler(true)" in curve
          and "doc.coalesceHandler(false)" in curve
          and set(curve_owners) <= ACTION_BOUNDARIES
          and "coalesceHandler" not in curve.replace("doc.coalesceHandler", ""),
          "tone curve drag direct_sites=" + str(curve_owners))

    check("interactive_tone_curve_gate_cancel_path_intact",
          "if gateActive {" in curve
          and "gateActive = false" in curve
          and "} else {" in curve
          and "doc.coalesceHandler(false)" in curve
          and "gateActive = true" in curve
          and "resetBand(band)" in curve,
          "double-click gate release")


def scope_label_checks():
    design = read(DESIGN)
    scopes = read(SCOPES)

    shared = block_of(design, "struct ScopePillSwitcher<Mode: Hashable>: View {",
                      "// MARK: - LiveScopeView")
    check("shared_pill_switcher_single_line_labels",
          "Text(label(mode))" in shared
          and ".lineLimit(1)" in shared
          and ".fixedSize(horizontal: true, vertical: false)" in shared
          and ".help(help(mode))" in shared,
          "single-line pill label")
    check("shared_pill_switcher_narrow_width_fallback",
          "ViewThatFits(in: .horizontal) {" in shared
          and "ScrollView(.horizontal, showsIndicators: false)" in shared,
          "view-that-fits / scroll fallback")

    pro = block_of(scopes, "public struct ProScopesView: View {",
                   "// MARK: - ICC Soft-Proofing controls")
    check("proscopes_pill_switcher_uses_shared_component",
          "ScopePillSwitcher(" in pro
          and "modes: ProScopeMode.allCases" in pro
          and "label: { $0.label }" in pro
          and "help: { $0.helpText }" in pro
          and "Text(m.label)" not in pro
          and "ForEach(ProScopeMode.allCases)" not in pro,
          "pro scopes pills")
    header = block_of(pro, "private var header: some View {", "private var scopeTitle: some View {")
    header = header[:header.rindex("private var scopeTitle")]
    check("proscopes_header_adapts_to_narrow_width",
          "ViewThatFits(in: .horizontal) {" in header
          and header.count("scopeTitle") == 2
          and header.count("pillSwitcher") == 2
          and "VStack(alignment: .leading, spacing: BTSpace.xs) {" in header
          and "Spacer(minLength: 0)" in header,
          "narrow header fallback")
    check("proscopes_pill_font_and_compact_padding",
          "font: { _ in BTTheme.fontBadge }" in pro
          and "horizontalPadding: 6" in pro
          and "verticalPadding: 3" in pro,
          "pill style")
    check("proscope_labels_and_help_verbatim",
          all(token in scopes for token in (
              'case .hist:   return "Hist"',
              'case .vector: return "Vector"',
              'case .wave:   return "Wave"',
              'case .parade: return "Parade"',
              'case .hist:   return "1024-bin R/G/B/luma histogram (GPU atomic)"',
              'case .vector: return "Vectorscope — Rec.709 CbCr scatter with 75% targets and the 123° I-line skin axis"',
              'case .wave:   return "Luma waveform — column vs Rec.709 luma with 0/25/50/75/100 IRE graticules"',
              'case .parade: return "RGB Parade — three R | G | B column waveforms with IRE graticules"')),
          "ProScopeMode text")

    live = block_of(design, "public struct LiveScopeView: View {", "// MARK: - SectionPillHeader")
    check("live_scope_pill_switcher_uses_shared_component",
          "ScopePillSwitcher(" in live
          and "modes: ScopeMode.allCases" in live
          and "label: { $0.shortLabel }" in live
          and "help: { $0.helpText }" in live
          and "ForEach(ScopeMode.allCases)" not in live,
          "live scope pills")
    live_header = block_of(live, "public var body: some View {", "ZStack {")
    check("live_scope_header_adapts_to_narrow_width",
          "ViewThatFits(in: .horizontal) {" in live_header
          and live_header.count("scopeTitle") == 2
          and live_header.count("pillSwitcher") == 2
          and "VStack(alignment: .leading, spacing: BTSpace.xs) {" in live_header,
          "narrow live header fallback")
    live_title = block_of(live, "private var scopeTitle: some View {",
                          "private var pillSwitcher: some View {")
    check("live_scope_title_single_line",
          ".lineLimit(1)" in live_title and ".fixedSize()" in live_title,
          "scope title")
    check("live_scope_labels_and_help_verbatim",
          all(token in design for token in (
              'case .histogram: return "Hist"',
              'case .rgbOverlay: return "RGB"',
              'case .parade:    return "Parade"',
              'case .lumaZones: return "Luma"',
              'case .histogram: return "Luma histogram with R/G/B fills"',
              'case .rgbOverlay: return "RGB overlay, one lane per channel"',
              'case .parade:    return "RGB Parade — side-by-side R | G | B columns"',
              'case .lumaZones: return "Luma zones I..IX (Tone Equalizer bands)"')),
          "ScopeMode text")


def view_typecheck_probe():
    swift_sources = sorted(str(p) for p in (ROOT / "src" / "app").rglob("*.swift"))
    bridging = ROOT / "src" / "bridge" / "bt_desktop_bridging.h"
    check("p23_files_in_typecheck_set",
          all(str(p) in swift_sources for p in (DESIGN, GRADING, SCOPES)), "typecheck set")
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
    for path in (DESIGN, GRADING, SCOPES, SELF):
        text = read(path)
        for token in banned:
            if token in text:
                hits.append(f"{path.name}:banned:{token}")
        for token in abs_tokens:
            if token in text:
                hits.append(f"{path.name}:abs:{token}")
    check("no_banned_models_or_abs_paths", not hits, str(hits[:4]))


def main():
    scrub_wiring_checks()
    scope_label_checks()
    view_typecheck_probe()
    hygiene_checks()
    print(f"P23 theme scrub + scopes: {CHECKS_RUN} checks, {len(FAILURES)} failed")
    return 1 if FAILURES else 0


if __name__ == "__main__":
    sys.exit(main())
