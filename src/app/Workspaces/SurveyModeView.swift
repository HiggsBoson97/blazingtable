import SwiftUI
import AppKit
import ImageIO
import UniformTypeIdentifiers

/// Bounded, actor-isolated thumbnail cache. ImageIO downsamples off the main thread and
/// only Sendable `Data` crosses back to the view.
actor SurveyThumbnailLoader {
    static let shared = SurveyThumbnailLoader()

    /// One in-flight decode, tagged so a coalesced waiter can recognise its own request and
    /// reference-counted so the slot is released only when the last waiter has consumed it.
    private struct InFlight {
        let id: UInt64
        let task: Task<Data?, Never>
        var waiters: Int
    }

    private var cache: [String: Data] = [:]
    private var insertionOrder: [String] = []
    private let capacity = 48
    private var inFlight: [String: InFlight] = [:]
    private var nextRequestId: UInt64 = 1

    /// Decoded thumbnail for `(path, maxPixel)`. Concurrent requests for the same key await ONE
    /// decode task instead of spawning duplicates, and a cancelled caller returns nil without
    /// storing or handing back a thumbnail its view no longer shows.
    func thumbnail(for path: String, maxPixel: Int) async -> Data? {
        let key = "\(maxPixel)|\(path)"
        // WHY: P22-C — a cancelled waiter returns at once instead of awaiting a decode it will discard.
        if let hit = cache[key] { return Task.isCancelled ? nil : hit }
        if Task.isCancelled { return nil }

        let request: InFlight
        if var coalesced = inFlight[key] {
            coalesced.waiters += 1
            inFlight[key] = coalesced
            request = coalesced
        } else {
            request = InFlight(
                id: nextRequestId,
                task: Task.detached(priority: .utility) {
                    SurveyThumbnailLoader.decodeThumbnail(path: path, maxPixel: maxPixel)
                },
                waiters: 1
            )
            nextRequestId &+= 1
            inFlight[key] = request
        }

        let data = await request.task.value
        // WHY: P22-C — the slot is released only once the last coalesced waiter resumes, so a request
        // WHY: arriving while a sibling drains cannot start a second decode for the same key; a
        // WHY: cancelled waiter still decrements it so no completed decode is stranded.
        if var entry = inFlight[key], entry.id == request.id {
            entry.waiters -= 1
            if entry.waiters <= 0 {
                inFlight[key] = nil
            } else {
                inFlight[key] = entry
            }
        }
        // WHY: P22-C — a stale survey tile can be cancelled while its decode is queued or finished;
        // WHY: the post-await check keeps it from storing or returning a thumbnail it no longer needs.
        guard !Task.isCancelled else { return nil }
        guard let data else { return nil }
        // WHY: ImageIO's synchronous thumbnail decode is not cancellable, so the shared task runs to
        // WHY: completion and a cancelled waiter simply drops the result (coalescing prevents repeats).
        if cache[key] == nil { insertionOrder.append(key) }
        cache[key] = data
        while insertionOrder.count > capacity {
            let evicted = insertionOrder.removeFirst()
            cache[evicted] = nil
        }
        return data
    }

    /// Number of decodes currently shared between waiters (diagnostics/test surface).
    func inFlightCount() -> Int { inFlight.count }

    nonisolated static func decodeThumbnail(path: String, maxPixel: Int) -> Data? {
        let url = URL(fileURLWithPath: path)
        guard let source = CGImageSourceCreateWithURL(url as CFURL, nil) else { return nil }
        let options: [CFString: Any] = [
            kCGImageSourceCreateThumbnailFromImageAlways: true,
            kCGImageSourceThumbnailMaxPixelSize: maxPixel,
            kCGImageSourceCreateThumbnailWithTransform: true,
            kCGImageSourceShouldCacheImmediately: true,
        ]
        guard let image = CGImageSourceCreateThumbnailAtIndex(source, 0, options as CFDictionary) else {
            return nil
        }
        let out = NSMutableData()
        guard let dest = CGImageDestinationCreateWithData(
            out, UTType.jpeg.identifier as CFString, 1, nil
        ) else { return nil }
        CGImageDestinationAddImage(dest, image, nil)
        guard CGImageDestinationFinalize(dest) else { return nil }
        return out as Data
    }
}

private enum SurveyColorTint {
    // WHY: BTTheme has no purple token; colour labels are user metadata, never chrome, so the label palette stays local to Survey Mode.
    static let purple = Color(red: 0.62, green: 0.45, blue: 0.94)

    static func color(for label: SurveyColorLabel) -> Color {
        switch label {
        case .none:   return BTTheme.textMuted
        case .red:    return BTTheme.rejectRed
        case .yellow: return BTTheme.accentAmber
        case .green:  return BTTheme.pickGreen
        case .blue:   return BTTheme.accentCyan
        case .purple: return purple
        }
    }
}

/// Readable rendering of canonical snake_case cull reason codes for the Triage drawer.
/// WHY: P27-3 (Cold Review #6) — a raw token such as `composite_in_review_band` has no
/// WHY: spaces, so the narrow drawer value column broke it mid-word (`..._ban` / dangling
/// WHY: `d`); splitting on `_` gives SwiftUI word boundaries to wrap at, while the raw
/// WHY: list stays available verbatim for `help` / accessibility transparency.
private enum SurveyReasonLabel {
    static func readable(_ raw: String) -> String {
        let words = raw
            .split(separator: "_", omittingEmptySubsequences: true)
            .map { String($0).trimmingCharacters(in: .whitespaces) }
            .filter { !$0.isEmpty }
        guard let first = words.first else { return raw }
        let head = String(first.prefix(1)).uppercased() + String(first.dropFirst())
        return ([head] + words.dropFirst()).joined(separator: " ")
    }

    static func readableList(_ reasons: [String]) -> String {
        reasons.map(readable).joined(separator: "; ")
    }

    static func rawList(_ reasons: [String]) -> String {
        reasons.joined(separator: "; ")
    }
}

/// Side-by-side burst survey workspace: adaptive 2/3/4-up comparison grid, compact control
/// bar, keyboard triage dispatcher and telemetry drawer. Embeddable from Wave 2 prototypes
/// through callbacks without touching `PipeDocument`.
public struct SurveyModeView: View {
    @State private var state: SurveySessionState
    /// WHY: uncommitted triage is measured against the frame triage the last commit (or the
    /// WHY: initial report) established, so picking/rejecting/rating shows live pending feedback.
    @State private var triageBaseline: [SurveyFrame]
    @FocusState private var isKeyFocused: Bool
    /// Curated style slug the operator selected; one of the 8 library slugs, never a stand-in.
    @State private var selectedStyleSlug: String = SurveyCuratedStyle.defaultSlug

    private let onApplyCropCandidate: (SurveyFrame) -> Void
    private let onApplyStyle: (SurveyFrame, String) -> Void
    private let onOpenLoupe: (SurveyFrame) -> Void
    private let onCommitTriage: (SurveySessionState) -> Void
    private let onStateChange: ((SurveySessionState) -> Void)?
    private let onScrubbingChanged: ((Bool) -> Void)?

    public init(
        initialState: SurveySessionState = SurveySessionState(),
        onApplyCropCandidate: @escaping (SurveyFrame) -> Void = { _ in },
        onApplyStyle: @escaping (SurveyFrame, String) -> Void = { _, _ in },
        onOpenLoupe: @escaping (SurveyFrame) -> Void = { _ in },
        onCommitTriage: @escaping (SurveySessionState) -> Void = { _ in },
        onStateChange: ((SurveySessionState) -> Void)? = nil,
        onScrubbingChanged: ((Bool) -> Void)? = nil
    ) {
        _state = State(initialValue: initialState)
        _triageBaseline = State(initialValue: initialState.frames)
        self.onApplyCropCandidate = onApplyCropCandidate
        self.onApplyStyle = onApplyStyle
        self.onOpenLoupe = onOpenLoupe
        self.onCommitTriage = onCommitTriage
        self.onStateChange = onStateChange
        self.onScrubbingChanged = onScrubbingChanged
    }

    public var body: some View {
        VStack(spacing: 0) {
            controlBar
            Rectangle().fill(BTTheme.hairline).frame(height: 1)
            if state.frames.isEmpty {
                emptyState
            } else {
                HStack(spacing: 0) {
                    comparisonGrid
                    Rectangle().fill(BTTheme.hairline).frame(width: 1)
                    triageDrawer.frame(width: 276)
                }
            }
        }
        .background(BTTheme.canvasWell)
        .focusable()
        .focused($isKeyFocused)
        .onKeyPress { press in handleKeyPress(press) }
        .task { isKeyFocused = true }
        .onChange(of: state) { _, newState in onStateChange?(newState) }
        .onDisappear {
            // WHY: P25-4 — leaving Survey Mode mid-drag must release the scrub gate so a
            // WHY: mode switch can never strand decisional inference in `.paused`.
            if state.isScrubbingActive {
                state.isScrubbingActive = false
                onScrubbingChanged?(false)
            }
        }
        .animation(.easeOut(duration: 0.14), value: state.isScrubbingActive)
    }

    private var controlBar: some View {
        ViewThatFits(in: .horizontal) {
            singleRowControlBar
            twoRowControlBar
            scrollableControlBar
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .padding(.horizontal, BTSpace.md)
        .padding(.vertical, BTSpace.sm)
        .background(BTTheme.chromeBase)
    }

    /// Single-row header: every chip label is pinned to its intrinsic width so only the
    /// cull slider gives way when the AI-paused pill takes the trailing space.
    private var singleRowControlBar: some View {
        HStack(spacing: BTSpace.md) {
            strictnessControl
            targetControl
            sidecarControl
            Spacer(minLength: BTSpace.sm)
            filterControl
            scrubStatusPill
        }
    }

    /// Two-row header used at 1366-1480 pt once the single row — even with a compressed
    /// slider — cannot hold every chip, so `Review` and `Unresolved` never truncate.
    private var twoRowControlBar: some View {
        VStack(alignment: .leading, spacing: BTSpace.xs) {
            HStack(spacing: BTSpace.md) {
                strictnessControl
                targetControl
                Spacer(minLength: BTSpace.sm)
                sidecarControl
            }
            HStack(spacing: BTSpace.md) {
                filterControl
                Spacer(minLength: BTSpace.sm)
                scrubStatusPill
            }
        }
    }

    /// Last-resort header for narrower windows: the chips scroll horizontally instead of
    /// compressing, so their labels stay on one readable line at every window width.
    private var scrollableControlBar: some View {
        ScrollView(.horizontal, showsIndicators: false) {
            HStack(spacing: BTSpace.md) {
                strictnessControl
                targetControl
                sidecarControl
                filterControl
                scrubStatusPill
            }
        }
    }

    /// The cooperative scrub-gate pill: always laid out, faded out of sight while the target
    /// slider drag is idle.
    /// WHY: P26-2 round 2 — reserving the pill's intrinsic width at rest keeps `ViewThatFits`
    /// on the same tier before and during the drag, so the 1366-1480 pt swap that destroyed the
    /// `Slider`'s view identity mid-gesture (one-step freeze) cannot happen.
    private var scrubStatusPill: some View {
        DarkroomBadge(
            "AI paused · 120 Hz Metal priority",
            tint: BTTheme.accentCyan,
            icon: "pause.circle.fill"
        )
        .fixedSize(horizontal: true, vertical: false)
        .opacity(state.isScrubbingActive ? 1 : 0)
        .accessibilityHidden(!state.isScrubbingActive)
        .allowsHitTesting(state.isScrubbingActive)
    }

    private var strictnessControl: some View {
        HStack(spacing: BTSpace.xs) {
            Text("Strictness")
                .font(BTTheme.fontSection)
                .foregroundStyle(BTTheme.textSecondary)
                .lineLimit(1)
                .fixedSize(horizontal: true, vertical: false)
            ForEach(SurveyStrictness.allCases) { tier in
                DarkroomChipButton(
                    title: tier.displayLabel,
                    isActive: state.strictness == tier,
                    fixedSizeLabel: true
                ) {
                    state.strictness = tier
                }
                .fixedSize(horizontal: true, vertical: false)
            }
        }
    }

    private var targetControl: some View {
        HStack(spacing: BTSpace.sm) {
            Text("Cull to target")
                .font(BTTheme.fontSection)
                .foregroundStyle(BTTheme.textSecondary)
                .lineLimit(1)
                .fixedSize(horizontal: true, vertical: false)
            Slider(
                value: Binding(
                    get: { Double(state.targetPercent) },
                    set: { state.targetPercent = Int($0.rounded()) }
                ),
                in: Double(SurveySessionState.minTargetPercent)...Double(SurveySessionState.maxTargetPercent),
                step: 1,
                onEditingChanged: { editing in
                    // WHY: P25-4 — dragging the target slider is a live 120 Hz gesture, so it
                    // WHY: holds the cooperative scrub gate for the whole drag and releases it
                    // WHY: on drag end, flipping the decisional badge warm -> paused -> warm.
                    if editing {
                        state.isScrubbingActive = true
                        onScrubbingChanged?(true)
                    } else {
                        state.isScrubbingActive = false
                        onScrubbingChanged?(false)
                    }
                }
            )
            .frame(minWidth: 72, idealWidth: 132, maxWidth: 132)
            .controlSize(.mini)
            .tint(BTTheme.accentAmber)
            Text("\(state.targetPercent)% · \(state.keptCountLabel)")
                .font(BTTheme.fontNumeric)
                .foregroundStyle(BTTheme.textPrimary)
                .monospacedDigit()
                .fixedSize(horizontal: true, vertical: false)
        }
    }

    private var sidecarControl: some View {
        HStack(spacing: BTSpace.xs) {
            Text("Sidecar")
                .font(BTTheme.fontSection)
                .foregroundStyle(BTTheme.textSecondary)
                .lineLimit(1)
                .fixedSize(horizontal: true, vertical: false)
            ForEach(SurveySidecarMode.allCases) { mode in
                DarkroomChipButton(
                    title: mode.displayLabel,
                    isActive: state.sidecarMode == mode,
                    fixedSizeLabel: true
                ) {
                    state.sidecarMode = mode
                }
                .fixedSize(horizontal: true, vertical: false)
            }
        }
    }

    private var filterControl: some View {
        HStack(spacing: BTSpace.xs) {
            ForEach(SurveyFilter.allCases) { mode in
                surveyFilterChip(mode)
            }
        }
    }

    /// WHY: P26-2 — `Review` and `Unresolved` collapsed to `Revi...` / `Unre...` under the
    /// AI-paused pill, so each filter chip pins its single-line label to intrinsic width.
    private func surveyFilterChip(_ mode: SurveyFilter) -> some View {
        DarkroomChipButton(
            title: mode.displayLabel,
            isActive: state.filter == mode,
            fixedSizeLabel: true
        ) {
            state.filter = mode
        }
        .fixedSize(horizontal: true, vertical: false)
    }

    private var gridColumns: [GridItem] {
        let count = max(2, min(4, state.visibleComparisonFrames.count))
        return Array(
            repeating: GridItem(.flexible(minimum: 140), spacing: BTSpace.sm, alignment: .top),
            count: count
        )
    }

    private var comparisonGrid: some View {
        ScrollView {
            LazyVGrid(columns: gridColumns, spacing: BTSpace.sm) {
                ForEach(state.visibleComparisonFrames) { frame in
                    SurveyFrameTile(
                        frame: frame,
                        isSelected: state.selectedFrameId == frame.id,
                        isBurstWinner: frame.isBurstWinner,
                        onSelect: { state.selectFrame(frame.id) },
                        onLoupe: { openLoupe(for: frame) }
                    )
                }
            }
            .padding(BTSpace.md)
        }
        .background(BTTheme.canvasWell)
    }

    private var emptyState: some View {
        VStack(spacing: BTSpace.sm) {
            Image(systemName: "square.grid.3x2")
                .font(.system(size: 26, weight: .light))
                .foregroundStyle(BTTheme.textMuted)
            Text("No cull report loaded")
                .font(BTTheme.fontLabel)
                .foregroundStyle(BTTheme.textSecondary)
            Text("Decode a blazingtable cull --json report to begin survey triage.")
                .font(BTTheme.fontCaption)
                .foregroundStyle(BTTheme.textMuted)
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity)
        .background(BTTheme.canvasWell)
    }

    private var triageDrawer: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: BTSpace.md) {
                drawerHeader
                if let frame = state.selectedFrame {
                    telemetry(for: frame)
                } else {
                    Text("No frame selected")
                        .font(BTTheme.fontCaption)
                        .foregroundStyle(BTTheme.textMuted)
                }
                quickActions
                shortcutLegend
            }
            .padding(BTSpace.md)
            .frame(maxWidth: .infinity, alignment: .leading)
        }
        .background(BTTheme.panelSurface)
    }

    private var pendingTriageCount: Int {
        var baseline: [String: SurveyFrame] = [:]
        for frame in triageBaseline { baseline[frame.id] = frame }
        return state.frames.reduce(into: 0) { total, frame in
            guard let committed = baseline[frame.id] else {
                total += 1
                return
            }
            if committed.flag != frame.flag || committed.starRating != frame.starRating
                || committed.colorLabel != frame.colorLabel {
                total += 1
            }
        }
    }

    private var selectionPosition: String {
        let filtered = state.filteredFrames
        guard let index = filtered.firstIndex(where: { $0.id == state.selectedFrameId }) else {
            return "\(filtered.count) in view"
        }
        return "\(index + 1)/\(filtered.count)"
    }

    private func commitTriage() {
        onCommitTriage(state)
        triageBaseline = state.frames
    }

    private var drawerHeader: some View {
        HStack(spacing: BTSpace.sm) {
            Text("Triage")
                .font(BTTheme.fontSection)
                .foregroundStyle(BTTheme.textSecondary)
            DarkroomBadge(
                selectionPosition,
                tint: BTTheme.textSecondary
            )
            if pendingTriageCount > 0 {
                DarkroomBadge(
                    "\(pendingTriageCount) pending",
                    tint: BTTheme.accentAmber,
                    filled: true
                )
            }
            Spacer(minLength: 0)
            DarkroomPillButton(
                "Undo",
                systemImage: "arrow.uturn.backward",
                isActive: state.canUndo,
                accent: BTTheme.accentAmber,
                compact: true
            ) {
                state.handleKeyAction(.undo)
            }
        }
    }

    private func telemetry(for frame: SurveyFrame) -> some View {
        VStack(alignment: .leading, spacing: BTSpace.xs) {
            Text(frame.fileName)
                .font(BTTheme.fontLabel)
                .foregroundStyle(BTTheme.textPrimary)
                .lineLimit(1)
                .truncationMode(.middle)
            Text(frame.path)
                .font(BTTheme.fontCaption)
                .foregroundStyle(BTTheme.textMuted)
                .lineLimit(2)
                .truncationMode(.middle)

            HStack(spacing: BTSpace.xs) {
                DarkroomBadge(
                    frame.isDecisional ? "Hybrid Decisional" : "Telemetry Only",
                    tint: frame.isDecisional ? BTTheme.accentCyan : BTTheme.textSecondary,
                    icon: frame.isDecisional ? "cpu" : "waveform"
                )
                if frame.unresolvedReview {
                    DarkroomBadge("Review needed", tint: BTTheme.accentAmber, icon: "exclamationmark.triangle.fill")
                }
            }
            .padding(.top, BTSpace.xs)

            telemetryRow("Composite", String(format: "%.1f", frame.compositeScore))
            telemetryRow(
                "Keeper",
                frame.keeperScore1to10.map { String(format: "%.1f / 10", $0) } ?? "—"
            )
            telemetryRow("Focus", String(format: "%.1f", frame.focusSharpness))
            telemetryRow("Blur risk", frame.blurNoul.map { String(format: "%.2f", $0) } ?? "—")
            telemetryRow("Underexp.", frame.underNoul.map { String(format: "%.2f", $0) } ?? "—")
            telemetryRow("Faces", faceSummary(frame))
            telemetryRow("ISO", frame.iso > 0 ? "\(frame.iso)" : "—")
            telemetryRow("Burst", frame.isBurstWinner ? "\(frame.burstId) · winner" : frame.burstId)
            if !frame.reasons.isEmpty {
                reasonsRow(frame.reasons)
            }
            if !frame.reviewNotes.isEmpty {
                telemetryRow("Notes", frame.reviewNotes.joined(separator: "; "))
            }
        }
    }

    private func telemetryRow(_ label: String, _ value: String) -> some View {
        HStack(alignment: .top, spacing: BTSpace.sm) {
            Text(label)
                .font(BTTheme.fontSection)
                .foregroundStyle(BTTheme.textMuted)
                .frame(width: 74, alignment: .leading)
            Text(value.isEmpty ? "—" : value)
                .font(BTTheme.fontNumeric)
                .foregroundStyle(BTTheme.textPrimary)
                .fixedSize(horizontal: false, vertical: true)
                .multilineTextAlignment(.leading)
            Spacer(minLength: 0)
        }
    }

    /// WHY: P27-3 — reasons render through `SurveyReasonLabel` so they wrap at word
    /// WHY: boundaries; the exact raw codes ride along in `help` and `accessibilityValue`.
    private func reasonsRow(_ reasons: [String]) -> some View {
        HStack(alignment: .top, spacing: BTSpace.sm) {
            Text("Reasons")
                .font(BTTheme.fontSection)
                .foregroundStyle(BTTheme.textMuted)
                .frame(width: 74, alignment: .leading)
            Text(SurveyReasonLabel.readableList(reasons))
                .font(BTTheme.fontNumeric)
                .foregroundStyle(BTTheme.textPrimary)
                .fixedSize(horizontal: false, vertical: true)
                .multilineTextAlignment(.leading)
                .help(SurveyReasonLabel.rawList(reasons))
                .accessibilityValue(SurveyReasonLabel.rawList(reasons))
            Spacer(minLength: 0)
        }
    }

    private func faceSummary(_ frame: SurveyFrame) -> String {
        if frame.faceCount == 0 { return "0" }
        return "\(frame.faceCount) · \(frame.eyesOpen ? "eyes open" : "eyes closed")"
    }

    private var selectedStyleLabel: String {
        SurveyCuratedStyle.style(forSlug: selectedStyleSlug)?.name ?? selectedStyleSlug
    }

    /// The 8 curated style slugs shared with `curated_styles()` in decisional_crop_styles.cpp.
    private var curatedStyleControl: some View {
        VStack(alignment: .leading, spacing: BTSpace.xs) {
            HStack(spacing: BTSpace.xs) {
                Text("Curated style")
                    .font(BTTheme.fontSection)
                    .foregroundStyle(BTTheme.textSecondary)
                Spacer(minLength: 0)
                DarkroomBadge("\(SurveyCuratedStyle.all.count) looks", tint: BTTheme.textMuted)
            }
            Picker("Curated style", selection: $selectedStyleSlug) {
                ForEach(SurveyCuratedStyle.all) { style in
                    Text(style.name).tag(style.slug)
                }
            }
            .labelsHidden()
            .pickerStyle(.menu)
            .controlSize(.small)
            .tint(BTTheme.accentAmber)
            Text(SurveyCuratedStyle.style(forSlug: selectedStyleSlug)?.description ?? "")
                .font(BTTheme.fontCaption)
                .foregroundStyle(BTTheme.textMuted)
                .fixedSize(horizontal: false, vertical: true)
        }
    }

    private var quickActions: some View {
        VStack(alignment: .leading, spacing: BTSpace.sm) {
            Text("Actions")
                .font(BTTheme.fontSection)
                .foregroundStyle(BTTheme.textSecondary)
            HStack(spacing: BTSpace.xs) {
                DarkroomPillButton(
                    "Pick",
                    systemImage: "checkmark",
                    isActive: state.selectedFrame?.flag == .pick,
                    accent: BTTheme.pickGreen,
                    compact: true
                ) {
                    state.handleKeyAction(.pick)
                }
                DarkroomPillButton(
                    "Reject",
                    systemImage: "xmark",
                    isActive: state.selectedFrame?.flag == .reject,
                    accent: BTTheme.rejectRed,
                    compact: true
                ) {
                    state.handleKeyAction(.reject)
                }
                DarkroomPillButton(
                    "Unflag",
                    systemImage: "minus",
                    isActive: state.selectedFrame?.flag == .unflagged,
                    accent: BTTheme.textSecondary,
                    compact: true
                ) {
                    state.handleKeyAction(.unflag)
                }
            }
            curatedStyleControl
            HStack(spacing: BTSpace.xs) {
                DarkroomPillButton(
                    "Crop",
                    systemImage: "crop",
                    isActive: false,
                    accent: BTTheme.accentAmber,
                    compact: true
                ) {
                    if let frame = state.selectedFrame { onApplyCropCandidate(frame) }
                }
                DarkroomPillButton(
                    "Style",
                    systemImage: "paintpalette",
                    isActive: state.selectedFrame != nil,
                    accent: BTTheme.accentAmber,
                    compact: true
                ) {
                    if let frame = state.selectedFrame {
                        onApplyStyle(frame, selectedStyleSlug)
                    }
                }
                .help("Apply \(selectedStyleLabel)")
                DarkroomPillButton(
                    "Loupe",
                    systemImage: "eye",
                    isActive: false,
                    accent: BTTheme.accentCyan,
                    compact: true
                ) {
                    openLoupe(for: state.selectedFrame)
                }
            }
            DarkroomPillButton(
                "Commit triage",
                systemImage: "checkmark.seal",
                isActive: true,
                accent: BTTheme.accentAmber,
                compact: false
            ) {
                commitTriage()
            }
            .frame(maxWidth: .infinity, alignment: .leading)
        }
    }

    private var shortcutLegend: some View {
        VStack(alignment: .leading, spacing: BTSpace.xs) {
            Text("Keyboard")
                .font(BTTheme.fontSection)
                .foregroundStyle(BTTheme.textSecondary)
            Text("P\u{00A0}Pick · X\u{00A0}Reject · U\u{00A0}Unflag")
                .font(BTTheme.fontCaption)
                .foregroundStyle(BTTheme.textMuted)
                .fixedSize(horizontal: false, vertical: true)
            Text("1–\u{2060}5\u{00A0}Stars · 6–\u{2060}9\u{00A0}Color")
                .font(BTTheme.fontCaption)
                .foregroundStyle(BTTheme.textMuted)
                .fixedSize(horizontal: false, vertical: true)
            Text("Space\u{00A0}Loupe · Z\u{00A0}Undo")
                .font(BTTheme.fontCaption)
                .foregroundStyle(BTTheme.textMuted)
                .fixedSize(horizontal: false, vertical: true)
            Text("←/→\u{00A0}Step · [ ]\u{00A0}Burst · C\u{00A0}Compare · Tab\u{00A0}Next\u{00A0}burst")
                .font(BTTheme.fontCaption)
                .foregroundStyle(BTTheme.textMuted)
                .fixedSize(horizontal: false, vertical: true)
        }
    }

    private func openLoupe(for frame: SurveyFrame?) {
        guard let frame else { return }
        state.selectFrame(frame.id)
        state.handleKeyAction(.openLoupe)
        onOpenLoupe(frame)
    }

    private func handleKeyPress(_ press: KeyPress) -> KeyPress.Result {
        switch press.key {
        case .rightArrow, .downArrow:
            state.handleKeyAction(.nextFrame)
            return .handled
        case .leftArrow, .upArrow:
            state.handleKeyAction(.prevFrame)
            return .handled
        default:
            break
        }
        let characters = press.characters.lowercased()
        guard let action = SurveyKeyAction.action(forKey: characters) else { return .ignored }
        if action == .openLoupe {
            openLoupe(for: state.selectedFrame)
            return .handled
        }
        state.handleKeyAction(action)
        return .handled
    }
}

private struct SurveyFrameTile: View {
    let frame: SurveyFrame
    let isSelected: Bool
    let isBurstWinner: Bool
    let onSelect: () -> Void
    let onLoupe: () -> Void

    @State private var thumbnail: NSImage?

    var body: some View {
        VStack(spacing: BTSpace.xs) {
            preview
            metadata
        }
        .padding(BTSpace.sm)
        .background(
            RoundedRectangle(cornerRadius: BTRadius.lg)
                .fill(isSelected ? BTTheme.panelSurface : BTTheme.chromeBase)
        )
        .overlay(
            RoundedRectangle(cornerRadius: BTRadius.lg)
                .strokeBorder(
                    isSelected ? BTTheme.accentAmber.opacity(0.55) : BTTheme.hairline,
                    lineWidth: 0.75
                )
        )
    }

    private var preview: some View {
        Color.clear
            .frame(maxWidth: .infinity, minHeight: 164, maxHeight: 164)
            .overlay {
                if let thumbnail {
                    Image(nsImage: thumbnail)
                        .resizable()
                        .aspectRatio(contentMode: .fill)
                } else {
                    Image(systemName: "photo")
                        .font(.system(size: 22, weight: .light))
                        .foregroundStyle(BTTheme.textMuted)
                }
            }
            .background(BTTheme.canvasWell)
            .clipShape(RoundedRectangle(cornerRadius: BTRadius.md))
            .overlay(alignment: .topLeading) { flagBadge }
        .overlay(alignment: .topTrailing) { unresolvedBadge }
        .overlay(
            RoundedRectangle(cornerRadius: BTRadius.md)
                .strokeBorder(
                    isSelected ? BTTheme.accentAmber : BTTheme.hairline,
                    lineWidth: isSelected ? 1.5 : 0.75
                )
        )
        .contentShape(Rectangle())
        .onTapGesture(count: 2) { onLoupe() }
        .onTapGesture { onSelect() }
        .task(id: frame.path) { await loadThumbnail() }
    }

    @ViewBuilder private var flagBadge: some View {
        switch frame.flag {
        case .pick:
            flagDot(symbol: "checkmark", tint: BTTheme.pickGreen)
        case .reject:
            flagDot(symbol: "xmark", tint: BTTheme.rejectRed)
        case .review:
            flagDot(symbol: "questionmark", tint: BTTheme.accentAmber)
        case .unflagged:
            EmptyView()
        }
    }

    private func flagDot(symbol: String, tint: Color) -> some View {
        Image(systemName: symbol)
            .font(.system(size: 9, weight: .bold))
            .foregroundStyle(BTTheme.canvasWell)
            .frame(width: 18, height: 18)
            .background(Circle().fill(tint))
            .overlay(Circle().strokeBorder(BTTheme.canvasWell.opacity(0.6), lineWidth: 0.75))
            .padding(BTSpace.xs)
    }

    @ViewBuilder private var unresolvedBadge: some View {
        if frame.unresolvedReview {
            DarkroomBadge(
                "Review",
                tint: BTTheme.accentAmber,
                filled: true,
                icon: "exclamationmark.triangle.fill"
            )
            .padding(BTSpace.xs)
        }
    }

    private var metadata: some View {
        VStack(alignment: .leading, spacing: BTSpace.xs) {
            HStack(spacing: BTSpace.xs) {
                Text(frame.fileName)
                    .font(BTTheme.fontCaption)
                    .foregroundStyle(BTTheme.textPrimary)
                    .lineLimit(1)
                    .truncationMode(.middle)
                Spacer(minLength: 0)
                Circle()
                    .fill(SurveyColorTint.color(for: frame.colorLabel))
                    .frame(width: 7, height: 7)
                    .overlay(Circle().strokeBorder(BTTheme.hairlineStrong, lineWidth: 0.5))
            }
            HStack(spacing: BTSpace.xs) {
                if isBurstWinner {
                    DarkroomBadge("Burst winner", tint: BTTheme.accentAmber, icon: "star.fill")
                }
                if let keeper = frame.keeperScore1to10 {
                    DarkroomBadge(String(format: "K %.1f", keeper), tint: BTTheme.textSecondary)
                }
                Spacer(minLength: 0)
                stars
            }
            HStack(spacing: BTSpace.xs) {
                if let blur = frame.blurNoul {
                    DarkroomBadge(String(format: "Blur %.2f", blur), tint: BTTheme.rejectRed)
                }
                if let under = frame.underNoul {
                    DarkroomBadge(String(format: "Under %.2f", under), tint: BTTheme.rejectRed)
                }
                Spacer(minLength: 0)
                eyePill
            }
        }
    }

    private var stars: some View {
        HStack(spacing: 3) {
            ForEach(0..<5, id: \.self) { index in
                Circle()
                    .fill(index < frame.starRating ? BTTheme.accentAmber : BTTheme.controlSurface)
                    .frame(width: 6, height: 6)
            }
        }
        .fixedSize()
        .padding(.trailing, 2)
    }

    private var eyePill: some View {
        Group {
            if frame.faceCount == 0 {
                DarkroomBadge("No face", tint: BTTheme.textMuted)
            } else if frame.eyesOpen {
                DarkroomBadge("Eyes open", tint: BTTheme.pickGreen, icon: "eye")
            } else {
                DarkroomBadge("Eyes closed", tint: BTTheme.rejectRed, icon: "eye.slash")
            }
        }
    }

    private func loadThumbnail() async {
        guard thumbnail == nil else { return }
        let data = await SurveyThumbnailLoader.shared.thumbnail(for: frame.path, maxPixel: 512)
        if let data, let image = NSImage(data: data) {
            thumbnail = image
        }
    }
}
