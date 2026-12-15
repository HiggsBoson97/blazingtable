import SwiftUI
import AppKit

// MARK: - Inspector Intent Tabs (real tabs, never chip filters)

/// Four short photographer verbs — every label is 5–6 characters, so nothing ever ellipses.
fileprivate enum FocusTab: String, CaseIterable, Identifiable {
    case light, color, masks, all

    var id: String { rawValue }

    var title: String {
        switch self {
        case .light: return "Light"
        case .color: return "Color"
        case .masks: return "Masks"
        case .all:   return "All 46"
        }
    }

    var symbol: String {
        switch self {
        case .light: return "sun.max"
        case .color: return "paintpalette"
        case .masks: return "circle.lefthalf.filled"
        case .all:   return "square.grid.2x2"
        }
    }

    var help: String {
        switch self {
        case .light: return "Exposure, tone curve, presence and optics"
        case .color: return "White balance, color wheels and HSL equalizer"
        case .masks: return "AI subject, sky, skin and background masks"
        case .all:   return "Every one of the 46 native Metal IOPs"
        }
    }
}

// MARK: - Active Stack Ordering

fileprivate enum FocusStackOrder: String, CaseIterable, Identifiable {
    case workflow, pixelpipe

    var id: String { rawValue }

    var title: String {
        switch self {
        case .workflow:  return "Workflow Order"
        case .pixelpipe: return "Pixelpipe Order"
        }
    }

    var symbol: String {
        switch self {
        case .workflow:  return "list.number"
        case .pixelpipe: return "arrow.up.arrow.down.square"
        }
    }

    var hint: String {
        switch self {
        case .workflow:  return "Grouped the way photographers think: light, color, detail, optics"
        case .pixelpipe: return "The exact order the Metal engine actually processes pixel data"
        }
    }
}

// MARK: - Focus (Progressive-Disclosure Intent & ⌘K Command Studio)

public struct FocusIntentPrototype: View {
    @Bindable var doc: PipeDocument

    @State private var studioPanel = 0
    @State private var stackOrder: FocusStackOrder = .workflow
    @State private var expandedOp: String?
    @State private var catalogQuery: String = ""
    @State private var selectedMaskInstance: Int?
    @State private var scopeExpanded: Bool = true
    @State private var scopeMode: ScopeMode = .histogram
    @State private var showOpticsCard: Bool = false
    @State private var showLookCard: Bool = false
    @State private var categoryFilter: IntentCategory?

    public init(doc: PipeDocument) {
        self._doc = Bindable(doc)
    }

    private let inspectorWidth: CGFloat = 348
    private let filmstripHeight: CGFloat = 84

    // MARK: Body

    public var body: some View {
        ZStack {
            BTTheme.canvasWell.ignoresSafeArea()

            HStack(spacing: 0) {
                VStack(spacing: 0) {
                    ZStack(alignment: .bottom) {
                        DarkroomCanvasContainer(doc: doc)

                        // ONE floating darkroom-glass control bar — no stacked sub-toolbar above the canvas.
                        canvasControlBar
                            .padding(.bottom, BTSpace.md)
                            .opacity(doc.cropModeActive ? 0 : 1)
                            .allowsHitTesting(!doc.cropModeActive)
                            .animation(.easeOut(duration: 0.14), value: doc.cropModeActive)
                    }

                    if doc.showFilmstrip {
                        Rectangle().fill(BTTheme.hairline).frame(height: 1)
                        DarkroomFilmstrip(doc: doc)
                            .frame(height: filmstripHeight)
                            .transition(.move(edge: .bottom).combined(with: .opacity))
                    }
                }

                if !doc.isSoloCanvas {
                    Rectangle().fill(BTTheme.hairline).frame(width: 1)
                    inspector
                        .frame(width: inspectorWidth)
                        .transition(.move(edge: .trailing).combined(with: .opacity))
                }
            }
            .animation(.easeOut(duration: 0.18), value: doc.isSoloCanvas)
            .animation(.easeOut(duration: 0.18), value: doc.showFilmstrip)
        }
        .onChange(of: doc.currentPhotoURL) { _, _ in
            selectedMaskInstance = nil
            expandedOp = nil
        }
        .onChange(of: doc.requestedExpandedOp) { _, nextOp in
            guard let nextOp else { return }
            catalogQuery = ""
            categoryFilter = nil
            expandedOp = nextOp
            doc.requestedExpandedOp = nil
        }
    }

    // MARK: Floating Bottom-Center Canvas Control Bar

    private var canvasControlBar: some View {
        HStack(spacing: BTSpace.sm) {
            compareSegmented

            Rectangle().fill(BTTheme.hairline).frame(width: 1, height: 18)

            zoomPills

            Rectangle().fill(BTTheme.hairline).frame(width: 1, height: 18)

            quickTrigger("Crop", symbol: "crop", isActive: doc.cropModeActive) {
                doc.setCropMode(!doc.cropModeActive)
            }

            quickTrigger("AI Mask", symbol: "hand.point.up.left", isActive: doc.aiMaskPickMode, tint: BTTheme.accentCyan) {
                doc.aiMaskPickMode.toggle()
            }

            Rectangle().fill(BTTheme.hairline).frame(width: 1, height: 18)

            soloToggle

            filmstripToggle
        }
        .padding(.horizontal, BTSpace.md)
        .frame(height: 42)
        .background(darkroomGlass)
        .transition(.opacity.combined(with: .move(edge: .bottom)))
    }

    private var darkroomGlass: some View {
        RoundedRectangle(cornerRadius: BTRadius.lg, style: .continuous)
            .fill(BTTheme.chromeBase.opacity(0.80))
            .background(
                RoundedRectangle(cornerRadius: BTRadius.lg, style: .continuous)
                    .fill(.ultraThinMaterial)
            )
            .overlay(
                RoundedRectangle(cornerRadius: BTRadius.lg, style: .continuous)
                    .strokeBorder(BTTheme.hairlineStrong, lineWidth: 0.75)
            )
            .shadow(color: .black.opacity(0.42), radius: 18, y: 6)
    }

    private var soloToggle: some View {
        Button {
            withAnimation(.easeOut(duration: 0.18)) {
                doc.isSoloCanvas.toggle()
            }
        } label: {
            HStack(spacing: 4) {
                Image(systemName: "rectangle.center.inset.filled")
                    .font(.system(size: 11, weight: .medium))
                Text("Solo")
                    .font(.system(size: 11, weight: doc.isSoloCanvas ? .semibold : .medium))
                    .lineLimit(1)
                    .fixedSize()
            }
            .foregroundStyle(doc.isSoloCanvas ? BTTheme.accentAmber : BTTheme.textSecondary)
            .padding(.horizontal, 9)
            .frame(height: 26)
            .background(
                RoundedRectangle(cornerRadius: BTRadius.md)
                    .fill(doc.isSoloCanvas ? BTTheme.accentAmber.opacity(0.16) : Color.clear)
            )
            .overlay(
                RoundedRectangle(cornerRadius: BTRadius.md)
                    .strokeBorder(doc.isSoloCanvas ? BTTheme.accentAmber.opacity(0.45) : Color.clear, lineWidth: 0.75)
            )
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .help("Solo canvas — hide the inspector for a pure full-bleed view (Tab)")
    }

    private var compareSegmented: some View {
        HStack(spacing: 2) {
            compareSegment("Off", mode: .off)
            compareSegment("Split", mode: .splitWipe)
            compareSegment("2-Up", mode: .sideBySide)
        }
        .padding(2)
        .background(
            RoundedRectangle(cornerRadius: BTRadius.md)
                .fill(BTTheme.panelSurface)
        )
        .overlay(
            RoundedRectangle(cornerRadius: BTRadius.md)
                .strokeBorder(BTTheme.hairline, lineWidth: 0.75)
        )
    }

    private func compareSegment(_ title: String, mode: CompareMode) -> some View {
        let active = doc.compareMode == mode
        return Button {
            doc.compareMode = active ? .off : mode
        } label: {
            Text(title)
                .font(.system(size: 11, weight: active ? .semibold : .regular))
                .foregroundStyle(active ? BTTheme.canvasWell : BTTheme.textSecondary)
                .padding(.horizontal, 9)
                .frame(height: 22)
                .background(
                    RoundedRectangle(cornerRadius: BTRadius.sm)
                        .fill(active ? BTTheme.accentAmber : Color.clear)
                )
                .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .help(mode.label)
    }

    private var zoomPills: some View {
        HStack(spacing: 2) {
            zoomPill("Fit", active: doc.zoomScale <= 1.0001) {
                doc.resetZoom()
            }
            zoomPill("100%", active: doc.zoomScale > 1.0001) {
                doc.zoomTo100()
            }
        }
        .padding(2)
        .background(
            RoundedRectangle(cornerRadius: BTRadius.md)
                .fill(BTTheme.panelSurface)
        )
        .overlay(
            RoundedRectangle(cornerRadius: BTRadius.md)
                .strokeBorder(BTTheme.hairline, lineWidth: 0.75)
        )
    }

    private func zoomPill(_ title: String, active: Bool, action: @escaping () -> Void) -> some View {
        Button(action: action) {
            Text(title)
                .font(.system(size: 11, weight: active ? .semibold : .regular))
                .foregroundStyle(active ? BTTheme.textPrimary : BTTheme.textMuted)
                .padding(.horizontal, 9)
                .frame(height: 22)
                .background(
                    RoundedRectangle(cornerRadius: BTRadius.sm)
                        .fill(active ? BTTheme.controlSurface : Color.clear)
                )
                .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
    }

    private func quickTrigger(
        _ title: String,
        symbol: String,
        isActive: Bool,
        tint: Color = BTTheme.accentAmber,
        action: @escaping () -> Void
    ) -> some View {
        Button(action: action) {
            HStack(spacing: 4) {
                Image(systemName: symbol)
                    .font(.system(size: 11, weight: .medium))
                Text(title)
                    .font(.system(size: 11, weight: isActive ? .semibold : .medium))
            }
            .foregroundStyle(isActive ? tint : BTTheme.textSecondary)
            .padding(.horizontal, 9)
            .frame(height: 26)
            .background(
                RoundedRectangle(cornerRadius: BTRadius.md)
                    .fill(isActive ? tint.opacity(0.16) : BTTheme.controlSurface)
            )
            .overlay(
                RoundedRectangle(cornerRadius: BTRadius.md)
                    .strokeBorder(isActive ? tint.opacity(0.45) : BTTheme.hairline, lineWidth: 0.75)
            )
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .help(title)
    }

    private var filmstripToggle: some View {
        Button {
            doc.showFilmstrip.toggle()
        } label: {
            Image(systemName: "rectangle.bottomthird.inset.filled")
                .font(.system(size: 11.5, weight: .medium))
                .foregroundStyle(doc.showFilmstrip ? BTTheme.accentAmber : BTTheme.textSecondary)
                .frame(width: 26, height: 26)
                .background(
                    RoundedRectangle(cornerRadius: BTRadius.md)
                        .fill(doc.showFilmstrip ? BTTheme.accentAmber.opacity(0.16) : Color.clear)
                )
                .overlay(
                    RoundedRectangle(cornerRadius: BTRadius.md)
                        .strokeBorder(doc.showFilmstrip ? BTTheme.accentAmber.opacity(0.45) : Color.clear, lineWidth: 0.75)
                )
                .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .help("Filmstrip (F)")
    }

    // MARK: Right Inspector Shell

    private var activeTab: FocusTab {
        FocusTab(rawValue: doc.activeDevelopTab) ?? .light
    }

    private var inspector: some View {
        VStack(spacing: 0) {
            stickyScopeHeader
            Rectangle().fill(BTTheme.hairline).frame(height: 1)
            Picker("Inspector", selection: $studioPanel) {
                Text("Sliders").tag(0)
                Text("Graph").tag(1)
                Text("Ledger").tag(2)
            }
            .pickerStyle(.segmented)
            .padding(BTSpace.sm)
            if studioPanel == 1 {
                BranchGraphView(doc: doc)
            } else if studioPanel == 2 {
                AIEditLedgerView(doc: doc)
            } else {
            inspectorTabs
            Rectangle().fill(BTTheme.hairline).frame(height: 1)
            ScrollView(.vertical, showsIndicators: false) {
                VStack(alignment: .leading, spacing: BTSpace.md) {
                    switch activeTab {
                    case .light: lightTab
                    case .color: colorTab
                    case .masks: masksTab
                    case .all:   allTab
                    }
                }
                .padding(BTSpace.md)
                .frame(maxWidth: .infinity, alignment: .leading)
            }
            }
        }
        .background(BTTheme.panelSurface)
    }

    // MARK: Sticky Live Scope Header (visible on every tab)

    private var stickyScopeHeader: some View {
        VStack(alignment: .leading, spacing: BTSpace.xs) {
            HStack(spacing: BTSpace.xs) {
                Text("SCOPE")
                    .font(BTTheme.fontSection)
                    .tracking(0.8)
                    .foregroundStyle(BTTheme.textSecondary)
                    .fixedSize()

                HStack(spacing: 2) {
                    ForEach(ScopeMode.allCases) { mode in
                        scopeModePill(mode)
                    }
                }

                Spacer(minLength: BTSpace.sm)

                Text(doc.histogram.count >= 1024 ? "LIVE" : "IDLE")
                    .font(.system(size: 8, weight: .bold, design: .monospaced))
                    .tracking(0.6)
                    .foregroundStyle(doc.histogram.count >= 1024 ? BTTheme.accentCyan.opacity(0.85) : BTTheme.textMuted)
                    .fixedSize()

                Button {
                    withAnimation(.easeOut(duration: 0.14)) {
                        scopeExpanded.toggle()
                    }
                } label: {
                    Image(systemName: scopeExpanded ? "chevron.up" : "chevron.down")
                        .font(.system(size: 9, weight: .bold))
                        .foregroundStyle(BTTheme.textMuted)
                        .frame(width: 22, height: 22)
                        .contentShape(Rectangle())
                }
                .buttonStyle(.plain)
                .help(scopeExpanded ? "Collapse the scope" : "Expand the scope")
            }
            .padding(.horizontal, BTSpace.md)
            .padding(.vertical, BTSpace.sm)

            if scopeExpanded {
                LiveScopeView(
                    histogram: doc.histogram,
                    height: 88,
                    showHeader: false,
                    mode: $scopeMode
                )
                .padding(.horizontal, BTSpace.md)
                .padding(.bottom, BTSpace.sm)
                .transition(.opacity.combined(with: .move(edge: .top)))
            }
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(BTTheme.chromeBase)
        .animation(.easeOut(duration: 0.14), value: scopeExpanded)
    }

    private func scopeModePill(_ mode: ScopeMode) -> some View {
        let active = scopeMode == mode
        return Button {
            scopeMode = mode
        } label: {
            Text(mode.shortLabel)
                .font(.system(size: 9, weight: active ? .semibold : .medium))
                .foregroundStyle(active ? BTTheme.textPrimary : BTTheme.textMuted)
                .lineLimit(1)
                .fixedSize()
                .padding(.horizontal, 5)
                .padding(.vertical, 2)
                .background(
                    RoundedRectangle(cornerRadius: BTRadius.sm)
                        .fill(active ? BTTheme.controlSurface : Color.clear)
                )
                .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .help(mode.helpText)
    }

    private var inspectorTabs: some View {
        HStack(spacing: 0) {
            ForEach(FocusTab.allCases) { tab in
                tabButton(tab)
            }
        }
        .frame(height: 38)
        .background(BTTheme.chromeBase)
    }

    private func tabButton(_ tab: FocusTab) -> some View {
        let active = activeTab == tab
        return Button {
            withAnimation(.easeOut(duration: 0.12)) {
                doc.activeDevelopTab = tab.rawValue
            }
        } label: {
            VStack(spacing: 0) {
                HStack(spacing: 4) {
                    Image(systemName: tab.symbol)
                        .font(.system(size: 9.5, weight: .semibold))
                    Text(tab.title)
                        .font(.system(size: 10.5, weight: active ? .semibold : .regular))
                        .lineLimit(1)
                        .fixedSize()
                }
                .foregroundStyle(active ? BTTheme.textPrimary : BTTheme.textMuted)
                .frame(maxWidth: .infinity)
                .frame(height: 34)

                Rectangle()
                    .fill(active ? BTTheme.accentAmber : Color.clear)
                    .frame(height: 2)
            }
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .help(tab.help)
    }

    // MARK: Tab 1 — Light (Zero-Click Everyday Develop)

    private var lightTab: some View {
        VStack(alignment: .leading, spacing: BTSpace.md) {
            smartStartBar

            sectionLabel("Tone & Exposure")
            toneControls

            InteractiveToneCurveView(doc: doc)

            sectionLabel("Film Tone Mapper")
            ToneMapperSegmentedBar(doc: doc)

            sectionLabel("Presence & Clarity")
            presenceControls

            sectionLabel("AI Noise Reduction")
            noiseControls

            opticsCard
        }
    }

    private var smartStartBar: some View {
        VStack(spacing: BTSpace.sm) {
            HStack(spacing: BTSpace.xs) {
                Button {
                    doc.runAutoGrade(impact: Float(doc.autoGradeImpact))
                } label: {
                    HStack(spacing: 5) {
                        Image(systemName: "wand.and.stars")
                            .font(.system(size: 11, weight: .semibold))
                        Text("Auto-Grade")
                            .font(.system(size: 11.5, weight: .semibold))
                            .lineLimit(1)
                            .fixedSize()
                        Spacer(minLength: 0)
                    }
                    .foregroundStyle(BTTheme.canvasWell)
                    .padding(.horizontal, 10)
                    .frame(height: 28)
                    .background(
                        RoundedRectangle(cornerRadius: BTRadius.md)
                            .fill(BTTheme.accentAmber)
                    )
                    .contentShape(Rectangle())
                }
                .buttonStyle(.plain)
                .help("Solve exposure, tone and color into editable modules")

                Button {
                    doc.presentMatchLookPanel()
                } label: {
                    HStack(spacing: 5) {
                        Image(systemName: "square.on.square.dashed")
                            .font(.system(size: 11, weight: .medium))
                        Text("Match Look…")
                            .font(.system(size: 11, weight: .medium))
                            .lineLimit(1)
                            .fixedSize()
                        Spacer(minLength: 0)
                    }
                    .foregroundStyle(BTTheme.textPrimary)
                    .padding(.horizontal, 10)
                    .frame(height: 28)
                    .background(
                        RoundedRectangle(cornerRadius: BTRadius.md)
                            .fill(BTTheme.controlSurface)
                    )
                    .overlay(
                        RoundedRectangle(cornerRadius: BTRadius.md)
                            .strokeBorder(BTTheme.hairline, lineWidth: 0.75)
                    )
                    .contentShape(Rectangle())
                }
                .buttonStyle(.plain)
                .help("Match the color and tone of a reference photo")
            }

            HStack(spacing: BTSpace.xs) {
                Image(systemName: "camera.metering.center.weighted")
                    .font(.system(size: 10.5, weight: .medium))
                    .foregroundStyle(doc.autoLensEnabled ? BTTheme.accentAmber : BTTheme.textMuted)
                Text("Auto-Optics")
                    .font(.system(size: 11, weight: .medium))
                    .foregroundStyle(doc.autoLensEnabled ? BTTheme.textPrimary : BTTheme.textSecondary)
                    .lineLimit(1)
                    .fixedSize()
                Spacer(minLength: 0)
                Toggle("", isOn: Binding(get: { doc.autoLensEnabled }, set: { _ in doc.toggleAutoOptics() }))
                    .toggleStyle(.switch)
                    .controlSize(.mini)
                    .labelsHidden()
                    .tint(BTTheme.accentAmber)
            }
            .padding(.horizontal, BTSpace.sm)
            .frame(height: 28)
            .background(
                RoundedRectangle(cornerRadius: BTRadius.md)
                    .fill(doc.autoLensEnabled ? BTTheme.accentAmber.opacity(0.10) : Color.clear)
            )
            .overlay(
                RoundedRectangle(cornerRadius: BTRadius.md)
                    .strokeBorder(doc.autoLensEnabled ? BTTheme.accentAmber.opacity(0.34) : BTTheme.hairline, lineWidth: 0.75)
            )
            .help("DxO-style zero-click lens, distortion and vignette correction")
        }
    }

    @ViewBuilder
    private var toneControls: some View {
        DarkroomToneSliders(doc: doc, contrastFallback: 0.0)
    }

    @ViewBuilder
    private var presenceControls: some View {
        OpticalSlider(
            label: "Dehaze",
            value: doc.doubleBinding(op: "hazeremoval", key: "strength", fallback: 0.0),
            range: -0.5...1.0,
            defaultValue: 0.0,
            precision: 2,
            onEditingChanged: doc.coalesceHandler
        )

        OpticalSlider(
            label: "Clarity",
            value: doc.doubleBinding(op: "contrastntexture", key: "gain_coarse", fallback: 1.0),
            range: 0.4...1.8,
            defaultValue: 1.0,
            precision: 2,
            onEditingChanged: doc.coalesceHandler
        )

        Text("CAPTURE SHARPEN")
            .font(BTTheme.fontSection)
            .tracking(0.8)
            .foregroundStyle(BTTheme.textMuted)

        HStack(spacing: BTSpace.xs) {
            sharpenPreset("Deblur", coarse: 1.06, medium: 1.30, fine: 1.00)
            sharpenPreset("Crisp", coarse: 1.18, medium: 1.15, fine: 1.10)
            sharpenPreset("Portrait", coarse: 1.05, medium: 0.88, fine: 0.95)
        }
    }

    private func sharpenPreset(_ title: String, coarse: Double, medium: Double, fine: Double) -> some View {
        let active =
            abs(doc.paramDouble(op: "contrastntexture", key: "gain_coarse", fallback: 1.0) - coarse) < 0.001 &&
            abs(doc.paramDouble(op: "contrastntexture", key: "gain_medium", fallback: 1.0) - medium) < 0.001 &&
            abs(doc.paramDouble(op: "contrastntexture", key: "gain_fine", fallback: 1.0) - fine) < 0.001
        return Button {
            doc.beginCoalescedEdit()
            doc.setParam(op: "contrastntexture", key: "gain_coarse", value: .double(coarse))
            doc.setParam(op: "contrastntexture", key: "gain_medium", value: .double(medium))
            doc.setParam(op: "contrastntexture", key: "gain_fine", value: .double(fine))
            doc.endCoalescedEdit()
            doc.showToast("Sharpen: \(title)")
        } label: {
            Text(title)
                .font(.system(size: 10.5, weight: active ? .semibold : .medium))
                .foregroundStyle(active ? BTTheme.accentAmber : BTTheme.textSecondary)
                .lineLimit(1)
                .fixedSize()
                .frame(maxWidth: .infinity)
                .frame(height: 22)
                .background(
                    RoundedRectangle(cornerRadius: BTRadius.sm)
                        .fill(active ? BTTheme.accentAmber.opacity(0.16) : BTTheme.controlSurface)
                )
                .overlay(
                    RoundedRectangle(cornerRadius: BTRadius.sm)
                        .strokeBorder(active ? BTTheme.accentAmber.opacity(0.45) : BTTheme.hairline, lineWidth: 0.75)
                )
                .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .help("\(title) capture sharpening")
    }

    @ViewBuilder
    private var noiseControls: some View {
        OpticalSlider(
            label: "AI RAW Denoise",
            value: doc.doubleBinding(op: "ai_raw_denoise", key: "strength", fallback: 0.0),
            range: 0.0...1.0,
            defaultValue: 0.0,
            precision: 2,
            onEditingChanged: doc.coalesceHandler
        )

        OpticalSlider(
            label: "AI Detail Denoise",
            value: doc.doubleBinding(op: "ai_denoise", key: "strength", fallback: 0.0),
            range: 0.0...1.0,
            defaultValue: 0.0,
            precision: 2,
            onEditingChanged: doc.coalesceHandler
        )
    }

    private var opticsCard: some View {
        VStack(alignment: .leading, spacing: BTSpace.sm) {
            SectionPillHeader(
                title: "Optics & Geometry",
                icon: "camera.aperture",
                isExpanded: $showOpticsCard
            )

            if showOpticsCard {
                HStack(spacing: BTSpace.xs) {
                    Image(systemName: "camera.metering.center.weighted")
                        .font(.system(size: 10.5, weight: .medium))
                        .foregroundStyle(doc.autoLensEnabled ? BTTheme.accentAmber : BTTheme.textMuted)
                    Text("Auto-Optics")
                        .font(BTTheme.fontLabel)
                        .foregroundStyle(BTTheme.textSecondary)
                        .lineLimit(1)
                    Spacer(minLength: 0)
                    Toggle("", isOn: Binding(get: { doc.autoLensEnabled }, set: { _ in doc.toggleAutoOptics() }))
                        .toggleStyle(.switch)
                        .controlSize(.mini)
                        .labelsHidden()
                        .tint(BTTheme.accentAmber)
                }
                .frame(height: 26)

                DarkroomPillButton(
                    "Interactive Crop",
                    systemImage: "crop",
                    isActive: doc.cropModeActive
                ) {
                    doc.setCropMode(!doc.cropModeActive)
                }

                OpticalSlider(
                    label: "Straighten",
                    value: doc.doubleBinding(op: "ashift", key: "rotation", fallback: 0.0),
                    range: -45.0...45.0,
                    defaultValue: 0.0,
                    unit: "°",
                    precision: 2,
                    onEditingChanged: doc.coalesceHandler
                )

                OpticalSlider(
                    label: "Lens Distortion",
                    value: doc.doubleBinding(op: "lens", key: "k1", fallback: 0.0),
                    range: -0.4...0.4,
                    defaultValue: 0.0,
                    precision: 3,
                    onEditingChanged: doc.coalesceHandler
                )
            }
        }
    }

    // MARK: Tab 2 — Color (DaVinci + Capture One tactile grading)

    private var colorTab: some View {
        VStack(alignment: .leading, spacing: BTSpace.md) {
            sectionLabel("White Balance & Presence")
            DarkroomWhiteBalanceSliders(doc: doc)

            sectionLabel("Color Grading Wheels")
            FourWayColorWheelsView(doc: doc)

            sectionLabel("HSL Color Equalizer")
            VisualHSLEqualizerView(doc: doc)

            lookCard
        }
    }

    private var lookCard: some View {
        VStack(alignment: .leading, spacing: BTSpace.sm) {
            SectionPillHeader(
                title: "Film & Creative Look",
                icon: "wand.and.stars",
                isExpanded: $showLookCard
            )

            if showLookCard {
                OpticalSlider(
                    label: "Film Grain",
                    value: doc.doubleBinding(op: "grain", key: "strength", fallback: 0.0),
                    range: 0.0...100.0,
                    defaultValue: 0.0,
                    unit: "%",
                    precision: 0,
                    onEditingChanged: doc.coalesceHandler
                )

                OpticalSlider(
                    label: "Vignette",
                    value: doc.doubleBinding(op: "vignette", key: "brightness", fallback: 0.0),
                    range: -1.5...1.0,
                    defaultValue: 0.0,
                    precision: 2,
                    onEditingChanged: doc.coalesceHandler
                )

                creativeToggle(
                    "Split Toning",
                    symbol: "circle.lefthalf.filled",
                    op: "splittoning"
                )

                creativeToggle(
                    "B&W Monochrome",
                    symbol: "circle.righthalf.filled",
                    op: "monochrome"
                )
            }
        }
    }

    private func creativeToggle(_ title: String, symbol: String, op: String) -> some View {
        let isOn = doc.isOpEnabled(op)
        return HStack(spacing: BTSpace.sm) {
            Image(systemName: symbol)
                .font(.system(size: 11, weight: .medium))
                .foregroundStyle(isOn ? BTTheme.accentAmber : BTTheme.textMuted)
                .frame(width: 16)
            Text(title)
                .font(BTTheme.fontLabel)
                .foregroundStyle(isOn ? BTTheme.textPrimary : BTTheme.textSecondary)
                .lineLimit(1)
            Spacer(minLength: 0)
            Toggle("", isOn: Binding(get: { isOn }, set: { doc.setOpEnabled(op, $0) }))
                .toggleStyle(.switch)
                .controlSize(.mini)
                .labelsHidden()
                .tint(BTTheme.accentAmber)
        }
        .frame(height: 26)
    }

    // MARK: Tab 3 — Masks (Unified AI + parametric layers)

    private var masksTab: some View {
        VStack(alignment: .leading, spacing: BTSpace.md) {
            DarkroomAiMaskPanel(doc: doc, selectedMaskInstance: $selectedMaskInstance, includeClickPinButton: true)
        }
    }

    // MARK: Tab 4 — All 46 (Full pipeline transparency)

    private var allTab: some View {
        VStack(alignment: .leading, spacing: BTSpace.md) {
            HStack(spacing: BTSpace.xs) {
                Image(systemName: "magnifyingglass")
                    .font(.system(size: 11, weight: .medium))
                    .foregroundStyle(BTTheme.textMuted)
                TextField("sharpen, dehaze, film…", text: $catalogQuery)
                    .textFieldStyle(.plain)
                    .font(BTTheme.fontLabel)
                    .foregroundStyle(BTTheme.textPrimary)
                if !catalogQuery.isEmpty {
                    Button {
                        catalogQuery = ""
                    } label: {
                        Image(systemName: "xmark.circle.fill")
                            .font(.system(size: 10))
                            .foregroundStyle(BTTheme.textMuted)
                    }
                    .buttonStyle(.plain)
                }
            }
            .padding(.horizontal, BTSpace.sm)
            .frame(height: 28)
            .background(
                RoundedRectangle(cornerRadius: BTRadius.md)
                    .fill(BTTheme.chromeBase)
            )
            .overlay(
                RoundedRectangle(cornerRadius: BTRadius.md)
                    .strokeBorder(BTTheme.hairline, lineWidth: 0.75)
            )

            categoryFilterRow

            activeStackStrip

            Divider().overlay(BTTheme.hairline)

            let results = catalogResults
            Text("\(results.count) module\(results.count == 1 ? "" : "s") · ranked by intent")
                .font(BTTheme.fontCaption)
                .foregroundStyle(BTTheme.textMuted)

            if results.isEmpty {
                Text("Nothing matches “\(catalogQuery)”. Try “clarity”, “noise”, “sky” or “grain”.")
                    .font(BTTheme.fontCaption)
                    .foregroundStyle(BTTheme.textMuted)
                    .fixedSize(horizontal: false, vertical: true)
            } else {
                VStack(spacing: 2) {
                    ForEach(results) { spec in
                        catalogRow(spec)
                    }
                }
            }
        }
    }

    private var categoryFilterRow: some View {
        SchemaFlowRow(spacing: BTSpace.xs) {
            categoryChip(nil, title: "All")
            ForEach(IntentCategory.allCases) { cat in
                categoryChip(cat, title: cat.rawValue)
            }
        }
    }

    private func categoryChip(_ cat: IntentCategory?, title: String) -> some View {
        let active = categoryFilter == cat
        return Button {
            categoryFilter = active ? nil : cat
        } label: {
            Text(title)
                .font(.system(size: 10.5, weight: active ? .semibold : .medium))
                .foregroundStyle(active ? BTTheme.accentAmber : BTTheme.textSecondary)
                .lineLimit(1)
                .fixedSize()
                .padding(.horizontal, 8)
                .frame(height: 22)
                .background(
                    Capsule().fill(active ? BTTheme.accentAmber.opacity(0.16) : BTTheme.controlSurface)
                )
                .overlay(
                    Capsule().strokeBorder(active ? BTTheme.accentAmber.opacity(0.45) : BTTheme.hairline, lineWidth: 0.75)
                )
                .contentShape(Capsule())
        }
        .buttonStyle(.plain)
        .help("\(title) modules")
    }

    // MARK: Active Stack Pill Strip (workflow vs pixelpipe)

    private var activeStackStrip: some View {
        VStack(alignment: .leading, spacing: BTSpace.sm) {
            HStack(spacing: BTSpace.xs) {
                Text("ACTIVE STACK")
                    .font(BTTheme.fontSection)
                    .tracking(0.8)
                    .foregroundStyle(BTTheme.textSecondary)
                DarkroomBadge("\(orderedActiveOps.count)", tint: BTTheme.accentAmber)
                Spacer(minLength: 0)
            }

            HStack(spacing: 2) {
                ForEach(FocusStackOrder.allCases) { order in
                    stackOrderChip(order)
                }
            }
            .padding(2)
            .background(
                RoundedRectangle(cornerRadius: BTRadius.md).fill(BTTheme.chromeBase)
            )
            .overlay(
                RoundedRectangle(cornerRadius: BTRadius.md).strokeBorder(BTTheme.hairline, lineWidth: 0.75)
            )

            Text(stackOrder.hint)
                .font(BTTheme.fontCaption)
                .foregroundStyle(BTTheme.textMuted)
                .fixedSize(horizontal: false, vertical: true)

            if orderedActiveOps.isEmpty {
                Text("No active modules yet — move a Core 8 slider or press ⌘K.")
                    .font(BTTheme.fontCaption)
                    .foregroundStyle(BTTheme.textMuted)
            } else {
                VStack(spacing: 2) {
                    ForEach(Array(orderedActiveOps.enumerated()), id: \.element.id) { index, item in
                        stackChip(item, position: index)
                        if expandedOp == item.op && item.instance == 0 {
                            if let spec = ModuleCatalog.spec(for: item.op) {
                                SchemaModuleEditor(doc: doc, spec: spec, instance: 0, showHeader: false)
                                    .padding(.horizontal, BTSpace.sm)
                                    .padding(.vertical, BTSpace.sm)
                                    .background(
                                        RoundedRectangle(cornerRadius: BTRadius.md)
                                            .fill(BTTheme.chromeBase)
                                    )
                                    .padding(.bottom, BTSpace.xs)
                            }
                        }
                    }
                }
            }
        }
    }

    private func stackOrderChip(_ order: FocusStackOrder) -> some View {
        let active = stackOrder == order
        return Button {
            stackOrder = order
        } label: {
            HStack(spacing: 4) {
                Image(systemName: order.symbol)
                    .font(.system(size: 9.5, weight: .semibold))
                Text(order.title)
                    .font(.system(size: 10.5, weight: active ? .semibold : .regular))
            }
            .foregroundStyle(active ? BTTheme.textPrimary : BTTheme.textMuted)
            .frame(maxWidth: .infinity)
            .frame(height: 22)
            .background(
                RoundedRectangle(cornerRadius: BTRadius.sm)
                    .fill(active ? BTTheme.controlSurface : Color.clear)
            )
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .help(order.hint)
    }

    private func stackChip(_ item: PipeOpInstance, position: Int) -> some View {
        let name = doc.displayName(for: item.op)
        let isExpanded = expandedOp == item.op && item.instance == 0
        return HStack(spacing: BTSpace.xs) {
            Text(String(format: "%02d", position + 1))
                .font(.system(size: 9, weight: .semibold, design: .monospaced))
                .foregroundStyle(BTTheme.textMuted)
                .frame(width: 18, alignment: .leading)

            Button {
                withAnimation(.easeOut(duration: 0.12)) {
                    expandedOp = isExpanded ? nil : item.op
                }
            } label: {
                HStack(spacing: 4) {
                    Image(systemName: isExpanded ? "chevron.down" : "chevron.right")
                        .font(.system(size: 8, weight: .bold))
                        .foregroundStyle(BTTheme.textMuted)
                    Text(name)
                        .font(.system(size: 11, weight: .medium))
                        .foregroundStyle(BTTheme.textPrimary)
                        .lineLimit(1)
                    if item.instance > 0 {
                        Text("@\(item.instance)")
                            .font(BTTheme.fontBadge)
                            .foregroundStyle(BTTheme.accentCyan)
                    }
                    Spacer(minLength: 0)
                }
                .contentShape(Rectangle())
            }
            .buttonStyle(.plain)
            .help("Open \(name)")

            Menu {
                Button("Move Earlier in Pipeline") { moveOp(item, by: -1) }
                Button("Move Later in Pipeline") { moveOp(item, by: 1) }
                Divider()
                Button("Open in All 46") {
                    doc.activeDevelopTab = FocusTab.all.rawValue
                    catalogQuery = name
                }
                Button("Disable") {
                    doc.setOpEnabled(item.op, instance: item.instance, false)
                }
            } label: {
                Image(systemName: "ellipsis")
                    .font(.system(size: 9.5, weight: .bold))
                    .foregroundStyle(BTTheme.textMuted)
                    .frame(width: 16, height: 16)
                    .contentShape(Rectangle())
            }
            .menuStyle(.borderlessButton)
            .menuIndicator(.hidden)
            .frame(width: 18)

            Button {
                doc.setOpEnabled(item.op, instance: item.instance, false)
                if expandedOp == item.op { expandedOp = nil }
            } label: {
                Image(systemName: "xmark")
                    .font(.system(size: 8.5, weight: .bold))
                    .foregroundStyle(BTTheme.textMuted)
                    .frame(width: 16, height: 16)
                    .contentShape(Rectangle())
            }
            .buttonStyle(.plain)
            .help("Remove from pipeline")
        }
        .padding(.leading, BTSpace.sm)
        .padding(.trailing, BTSpace.xs)
        .frame(height: 26)
        .background(
            RoundedRectangle(cornerRadius: BTRadius.sm)
                .fill(isExpanded ? BTTheme.controlSurface : BTTheme.chromeBase)
        )
        .overlay(
            RoundedRectangle(cornerRadius: BTRadius.sm)
                .strokeBorder(isExpanded ? BTTheme.accentAmber.opacity(0.4) : BTTheme.hairline, lineWidth: 0.75)
        )
    }

    private var orderedActiveOps: [PipeOpInstance] {
        let enabled = doc.ops.filter { $0.enabled }
        switch stackOrder {
        case .pixelpipe:
            return enabled.enumerated()
                .sorted { lhs, rhs in
                    let l = pipelineRank(lhs.element.op)
                    let r = pipelineRank(rhs.element.op)
                    if l == r { return lhs.offset < rhs.offset }
                    return l < r
                }
                .map(\.element)
        case .workflow:
            return enabled.enumerated()
                .sorted { lhs, rhs in
                    let l = workflowRank(lhs.element.op)
                    let r = workflowRank(rhs.element.op)
                    if l == r { return lhs.offset < rhs.offset }
                    return l < r
                }
                .map(\.element)
        }
    }

    private func pipelineRank(_ op: String) -> Int {
        FocusIntentPrototype.pixelpipeOrder.firstIndex(of: op) ?? 999
    }

    private func workflowRank(_ op: String) -> Int {
        guard let spec = ModuleCatalog.spec(for: op) else { return 900 }
        let categoryRank = FocusIntentPrototype.workflowCategoryOrder.firstIndex(of: spec.category) ?? 9
        return spec.tier * 10 + categoryRank
    }

    private static let workflowCategoryOrder: [IntentCategory] = [
        .light, .tone, .color, .detailAI, .optics, .creative
    ]

    /// Exact order `serialize_pipestate_to_json()` emits, i.e. the real Metal pixelpipe.
    private static let pixelpipeOrder: [String] = [
        "flip", "hotpixels", "rawdenoise", "cacorrect", "cacorrectrgb",
        "ashift", "exposure", "crop", "toneequal", "denoiseprofile",
        "diffuse", "hazeremoval", "lens", "channelmixerrgb", "primaries",
        "rgblevels", "colorequal", "colorharmonizer", "contrastntexture",
        "colorbalancergb", "lut3d", "negadoctor", "spektrafilm", "monochrome",
        "colorcontrast", "splittoning", "graduatednd", "vignette", "blurs",
        "grain", "bilat", "nlmeans", "sharpen", "highpass", "lowpass",
        "soften", "censorize", "borders", "enlargecanvas", "dither",
        "sigmoid", "agx", "filmicrgb", "ai_raw_denoise", "ai_denoise",
        "ai_mask", "ai_upscale"
    ]

    private func moveOp(_ item: PipeOpInstance, by delta: Int) {
        guard let idx = doc.ops.firstIndex(where: { $0.op == item.op && $0.instance == item.instance }) else { return }
        let target = idx + delta
        guard doc.ops.indices.contains(target) else {
            doc.showToast("Already at the \(delta < 0 ? "start" : "end") of the pipeline")
            return
        }
        doc.beginCoalescedEdit()
        doc.ops.swapAt(idx, target)
        doc.endCoalescedEdit()
        doc.pushToEngine()
    }

    private func applyDisplayNow() {
        if let eng = doc.engine {
            bt_set_display_options(
                eng,
                doc.edrEnabled,
                doc.hdrHeadroomEv,
                doc.clippingZebras,
                doc.softProofCS,
                doc.autoLensEnabled
            )
        }
        doc.renderTick &+= 1
    }

    private var catalogResults: [ModuleSpec] {
        let query = catalogQuery.trimmingCharacters(in: .whitespacesAndNewlines)
        let ranked = query.isEmpty ? ModuleCatalog.all : ModuleCatalog.search(query)
        guard let cat = categoryFilter else { return ranked }
        return ranked.filter { $0.category == cat }
    }

    private func catalogRow(_ spec: ModuleSpec) -> some View {
        let isExpanded = expandedOp == spec.op
        let enabled = doc.isOpEnabled(spec.op)
        return VStack(alignment: .leading, spacing: 0) {
            Button {
                withAnimation(.easeOut(duration: 0.12)) {
                    expandedOp = isExpanded ? nil : spec.op
                }
            } label: {
                HStack(alignment: .top, spacing: BTSpace.xs) {
                    Image(systemName: isExpanded ? "chevron.down" : "chevron.right")
                        .font(.system(size: 8, weight: .bold))
                        .foregroundStyle(BTTheme.textMuted)
                        .frame(width: 10)
                        .padding(.top, 3)

                    VStack(alignment: .leading, spacing: 2) {
                        HStack(spacing: BTSpace.xs) {
                            Text(spec.displayName)
                                .font(.system(size: 11.5, weight: enabled ? .semibold : .medium))
                                .foregroundStyle(enabled ? BTTheme.textPrimary : BTTheme.textSecondary)
                                .lineLimit(1)
                            if enabled {
                                Circle()
                                    .fill(BTTheme.accentAmber)
                                    .frame(width: 4, height: 4)
                            }
                            Spacer(minLength: 0)
                            if spec.tier == 1 {
                                DarkroomBadge("CORE", tint: BTTheme.accentAmber)
                            }
                        }

                        Text(spec.technicalName)
                            .font(BTTheme.fontBadge)
                            .foregroundStyle(BTTheme.textMuted)
                            .lineLimit(1)
                            .truncationMode(.middle)

                        Text(spec.summary)
                            .font(BTTheme.fontCaption)
                            .foregroundStyle(BTTheme.textMuted)
                            .lineLimit(2)
                            .fixedSize(horizontal: false, vertical: true)
                    }
                }
                .padding(.horizontal, BTSpace.sm)
                .padding(.vertical, BTSpace.xs)
                .contentShape(Rectangle())
            }
            .buttonStyle(.plain)

            if isExpanded {
                HStack(spacing: BTSpace.xs) {
                    Toggle("", isOn: Binding(
                        get: { doc.isOpEnabled(spec.op) },
                        set: { doc.setOpEnabled(spec.op, $0) }
                    ))
                    .toggleStyle(.switch)
                    .controlSize(.mini)
                    .labelsHidden()
                    .tint(BTTheme.accentAmber)

                    Text(doc.isOpEnabled(spec.op) ? "Active in pipeline" : "Bypassed")
                        .font(BTTheme.fontCaption)
                        .foregroundStyle(doc.isOpEnabled(spec.op) ? BTTheme.accentAmber : BTTheme.textMuted)

                    Spacer(minLength: 0)
                }
                .padding(.horizontal, BTSpace.sm)

                SchemaModuleEditor(doc: doc, spec: spec, instance: 0, showHeader: false)
                    .padding(.horizontal, BTSpace.sm)
                    .padding(.top, BTSpace.xs)
                    .padding(.bottom, BTSpace.sm)
            }
        }
        .background(
            RoundedRectangle(cornerRadius: BTRadius.md)
                .fill(isExpanded ? BTTheme.chromeBase : Color.clear)
        )
        .overlay(
            RoundedRectangle(cornerRadius: BTRadius.md)
                .strokeBorder(isExpanded ? BTTheme.hairline : Color.clear, lineWidth: 0.75)
        )
    }

    private func sectionLabel(_ text: String) -> some View {
        Text(text.uppercased())
            .font(BTTheme.fontSection)
            .tracking(0.8)
            .foregroundStyle(BTTheme.textSecondary)
    }
}

// MARK: - Shared Darkroom Panel Building Blocks (Develop + Canvas)

fileprivate struct DarkroomToneSliders: View {
    @Bindable var doc: PipeDocument
    var contrastFallback: Double = 0.0

    var body: some View {
        OpticalSlider(
            label: "Exposure",
            value: doc.doubleBinding(op: "exposure", key: "exposure", fallback: 0.0),
            range: -5.0...5.0,
            defaultValue: 0.0,
            unit: " EV",
            precision: 2,
            onEditingChanged: doc.coalesceHandler
        )
        OpticalSlider(
            label: "Contrast",
            value: doc.doubleBinding(op: "colorbalancergb", key: "contrast", fallback: contrastFallback),
            range: -0.5...0.6,
            defaultValue: contrastFallback,
            precision: 2,
            onEditingChanged: doc.coalesceHandler
        )
        OpticalSlider(
            label: "Highlights",
            value: doc.toneEqBinding(lowBands: false),
            range: -2.0...2.0,
            defaultValue: 0.0,
            unit: " EV",
            precision: 2,
            onEditingChanged: doc.coalesceHandler
        )
        OpticalSlider(
            label: "Shadows",
            value: doc.toneEqBinding(lowBands: true),
            range: -2.0...2.0,
            defaultValue: 0.0,
            unit: " EV",
            precision: 2,
            onEditingChanged: doc.coalesceHandler
        )
        OpticalSlider(
            label: "Black Point",
            value: doc.doubleBinding(op: "exposure", key: "black", fallback: 0.0),
            range: -0.1...0.1,
            defaultValue: 0.0,
            precision: 4,
            onEditingChanged: doc.coalesceHandler
        )
    }
}

fileprivate struct DarkroomWhiteBalanceSliders: View {
    @Bindable var doc: PipeDocument

    var body: some View {
        OpticalSlider(
            label: "Temperature",
            value: doc.doubleBinding(op: "channelmixerrgb", key: "temperature", fallback: 5003.0),
            range: 2000.0...12000.0,
            defaultValue: 5003.0,
            unit: " K",
            precision: 0,
            gradient: SliderGradient.temp.colors,
            onEditingChanged: doc.coalesceHandler
        )
        OpticalSlider(
            label: "Tint",
            value: doc.doubleBinding(op: "channelmixerrgb", key: "y", fallback: 0.3290),
            range: 0.15...0.65,
            defaultValue: 0.3290,
            precision: 4,
            gradient: SliderGradient.tint.colors,
            onEditingChanged: doc.coalesceHandler
        )
        OpticalSlider(
            label: "Vibrance",
            value: doc.doubleBinding(op: "colorbalancergb", key: "vibrance", fallback: 0.0),
            range: -0.5...0.8,
            defaultValue: 0.0,
            precision: 2,
            onEditingChanged: doc.coalesceHandler
        )
        OpticalSlider(
            label: "Saturation",
            value: doc.doubleBinding(op: "colorbalancergb", key: "saturation_global", fallback: 0.0),
            range: -1.0...1.0,
            defaultValue: 0.0,
            precision: 2,
            gradient: SliderGradient.saturation.colors,
            onEditingChanged: doc.coalesceHandler
        )
    }
}

fileprivate struct DarkroomAiMaskPanel: View {
    @Bindable var doc: PipeDocument
    @Binding var selectedMaskInstance: Int?
    var includeClickPinButton: Bool = false

    private var maskedLayers: [PipeOpInstance] {
        doc.maskedExposureInstances().filter { $0.mask != nil || !includeClickPinButton }
    }

    private var activeMaskInstance: Int? {
        if let sel = selectedMaskInstance, maskedLayers.contains(where: { $0.instance == sel }) {
            return sel
        }
        return maskedLayers.first?.instance
    }

    var body: some View {
        Text("ADD A MASK")
            .font(BTTheme.fontSection)
            .tracking(0.8)
            .foregroundStyle(BTTheme.textSecondary)

        SchemaFlowRow(spacing: BTSpace.xs) {
            maskAddButton("Subject", symbol: "person.fill", mode: "subject")
            maskAddButton("Sky", symbol: "cloud.sun.fill", mode: "sky")
            maskAddButton("Skin", symbol: "face.smiling", mode: "skin")
            maskAddButton("Background", symbol: "mountain.2.fill", mode: "background")
            if includeClickPinButton {
                maskAddButton("Click Pin", symbol: "hand.point.up.left", mode: "point")
            }
        }

        Button {
            doc.aiMaskPickMode.toggle()
        } label: {
            HStack(spacing: 5) {
                Image(systemName: includeClickPinButton ? "scope" : "hand.point.up.left")
                    .font(.system(size: 11, weight: .medium))
                Text(doc.aiMaskPickMode
                     ? (includeClickPinButton ? "Click on Photo\u{2026} (active)" : "Click on Canvas\u{2026} (active)")
                     : (includeClickPinButton ? "Place Pins on Photo" : "Click on Canvas\u{2026}"))
                    .font(.system(size: 11.5, weight: .medium))
                    .lineLimit(1)
                Spacer(minLength: 0)
            }
            .foregroundStyle(doc.aiMaskPickMode ? BTTheme.canvasWell : BTTheme.textPrimary)
            .padding(.horizontal, BTSpace.sm)
            .frame(height: 30)
            .background(RoundedRectangle(cornerRadius: BTRadius.md).fill(doc.aiMaskPickMode ? BTTheme.accentCyan : BTTheme.controlSurface))
            .overlay(RoundedRectangle(cornerRadius: BTRadius.md).strokeBorder(doc.aiMaskPickMode ? Color.clear : BTTheme.hairline, lineWidth: 0.75))
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain)

        if doc.aiMaskPickMode {
            Text("Click anywhere on the photo to place pins. Option-click adds an exclude pin.")
                .font(BTTheme.fontCaption)
                .foregroundStyle(BTTheme.accentCyan)
                .fixedSize(horizontal: false, vertical: true)
        }

        Divider().overlay(BTTheme.hairline)

        HStack(spacing: BTSpace.xs) {
            Text("MASK LAYERS")
                .font(BTTheme.fontSection)
                .tracking(0.8)
                .foregroundStyle(BTTheme.textSecondary)
            DarkroomBadge("\(maskedLayers.count)", tint: BTTheme.accentCyan)
            Spacer(minLength: 0)
        }

        if maskedLayers.isEmpty {
            Text("No local adjustments yet. Pick a subject above — every mask is a real, removable layer.")
                .font(BTTheme.fontCaption)
                .foregroundStyle(BTTheme.textMuted)
                .fixedSize(horizontal: false, vertical: true)
        } else {
            VStack(spacing: BTSpace.xs) {
                ForEach(maskedLayers) { layer in
                    maskLayerRow(layer)
                }
            }
        }

        if let inst = activeMaskInstance {
            Divider().overlay(BTTheme.hairline)
            Text("SELECTED MASK")
                .font(BTTheme.fontSection)
                .tracking(0.8)
                .foregroundStyle(BTTheme.textSecondary)

            OpticalSlider(
                label: "Exposure",
                value: doc.doubleBinding(op: "exposure", instance: inst, key: "exposure", fallback: 0.55),
                range: -4.0...4.0,
                defaultValue: 0.0,
                unit: " EV",
                precision: 2,
                onEditingChanged: doc.coalesceHandler
            )
            OpticalSlider(
                label: "Feather / Edge Diffusion",
                value: doc.maskFeatherBinding(instance: inst),
                range: 0.002...0.5,
                defaultValue: 0.02,
                precision: 3,
                onEditingChanged: doc.coalesceHandler
            )
            OpticalSlider(
                label: "Opacity",
                value: doc.maskOpacityBinding(instance: inst),
                range: 0.0...100.0,
                defaultValue: 100.0,
                unit: "%",
                precision: 0,
                onEditingChanged: doc.coalesceHandler
            )

            HStack(spacing: BTSpace.xs) {
                Button {
                    doc.toggleMaskInvert(instance: inst)
                } label: {
                    HStack(spacing: 4) {
                        Image(systemName: "circle.lefthalf.filled")
                            .font(.system(size: 10.5))
                        Text(doc.isMaskInverted(instance: inst) ? "Invert: On" : "Invert: Off")
                            .font(.system(size: 11, weight: .medium))
                            .lineLimit(1)
                            .fixedSize()
                    }
                    .foregroundStyle(doc.isMaskInverted(instance: inst) ? BTTheme.accentCyan : BTTheme.textSecondary)
                    .padding(.horizontal, 9)
                    .frame(height: 24)
                    .background(RoundedRectangle(cornerRadius: BTRadius.md).fill(doc.isMaskInverted(instance: inst) ? BTTheme.accentCyan.opacity(0.16) : BTTheme.controlSurface))
                    .overlay(RoundedRectangle(cornerRadius: BTRadius.md).strokeBorder(BTTheme.hairline, lineWidth: 0.75))
                    .contentShape(Rectangle())
                }
                .buttonStyle(.plain)

                Spacer(minLength: 0)

                let mode = maskedLayers.first(where: { $0.instance == inst })?.mask?["ai"]?.objectValue?["mode"]?.stringValue ?? "subject"
                Text(mode.uppercased())
                    .font(BTTheme.fontBadge)
                    .foregroundStyle(BTTheme.textMuted)
                    .lineLimit(1)
            }
        }
    }

    private func maskAddButton(_ title: String, symbol: String, mode: String) -> some View {
        Button {
            selectedMaskInstance = doc.addMaskedExposureLayer(
                name: "AI \(mode.capitalized)",
                mode: mode,
                boostEv: 0.55,
                invert: false
            )
        } label: {
            HStack(spacing: 4) {
                Image(systemName: symbol)
                    .font(.system(size: 10.5, weight: .medium))
                Text(title)
                    .font(.system(size: 11, weight: .medium))
                Spacer(minLength: 0)
            }
            .foregroundStyle(BTTheme.textPrimary)
            .padding(.horizontal, BTSpace.sm)
            .frame(height: 28)
            .background(RoundedRectangle(cornerRadius: BTRadius.md).fill(BTTheme.controlSurface))
            .overlay(RoundedRectangle(cornerRadius: BTRadius.md).strokeBorder(BTTheme.hairline, lineWidth: 0.75))
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .help("Add a \(title) mask layer")
    }

    private func maskLayerRow(_ layer: PipeOpInstance) -> some View {
        let isSelected = activeMaskInstance == layer.instance
        let mode = layer.mask?["ai"]?.objectValue?["mode"]?.stringValue ?? "subject"
        let inverted = layer.mask?["ai"]?.objectValue?["invert"]?.boolValue ?? false
        return HStack(spacing: BTSpace.xs) {
            Button {
                doc.setOpEnabled("exposure", instance: layer.instance, !layer.enabled)
            } label: {
                Image(systemName: layer.enabled ? "eye" : "eye.slash")
                    .font(.system(size: 10.5))
                    .foregroundStyle(layer.enabled ? BTTheme.accentCyan : BTTheme.textMuted)
                    .frame(width: 18)
                    .contentShape(Rectangle())
            }
            .buttonStyle(.plain)

            Button {
                selectedMaskInstance = layer.instance
            } label: {
                VStack(alignment: .leading, spacing: 1) {
                    Text(layer.multiName.isEmpty ? mode.capitalized : layer.multiName)
                        .font(.system(size: 11, weight: .medium))
                        .foregroundStyle(isSelected ? BTTheme.textPrimary : BTTheme.textSecondary)
                    HStack(spacing: 3) {
                        Text(mode.uppercased())
                            .font(BTTheme.fontBadge)
                            .foregroundStyle(BTTheme.textMuted)
                        if inverted {
                            Text("INVERTED")
                                .font(BTTheme.fontBadge)
                                .foregroundStyle(BTTheme.accentCyan)
                        }
                    }
                }
                .frame(maxWidth: .infinity, alignment: .leading)
                .contentShape(Rectangle())
            }
            .buttonStyle(.plain)

            Button {
                doc.removeOpInstance("exposure", instance: layer.instance)
                if selectedMaskInstance == layer.instance {
                    selectedMaskInstance = nil
                }
            } label: {
                Image(systemName: "trash")
                    .font(.system(size: 10))
                    .foregroundStyle(BTTheme.textMuted)
                    .frame(width: 18)
                    .contentShape(Rectangle())
            }
            .buttonStyle(.plain)
        }
        .padding(.horizontal, BTSpace.sm)
        .frame(height: 34)
        .background(RoundedRectangle(cornerRadius: BTRadius.md).fill(isSelected ? BTTheme.accentCyan.opacity(0.12) : BTTheme.chromeBase))
        .overlay(RoundedRectangle(cornerRadius: BTRadius.md).strokeBorder(isSelected ? BTTheme.accentCyan.opacity(0.4) : BTTheme.hairline, lineWidth: 0.75))
    }
}

// MARK: - Canvas-First Floating Darkroom Workspace (Consolidated into Shared Shell)

fileprivate enum ApertureIntent: String, CaseIterable, Identifiable {
    case auto, light, color, aiMask, crop, detail, catalog

    var id: String { rawValue }
    var title: String {
        switch self {
        case .auto:    return "Auto"
        case .light:   return "Light"
        case .color:   return "Color"
        case .aiMask:  return "AI Mask"
        case .crop:    return "Crop"
        case .detail:  return "Detail"
        case .catalog: return "All 46"
        }
    }
    var symbol: String {
        switch self {
        case .auto:    return "wand.and.stars"
        case .light:   return "sun.max"
        case .color:   return "paintpalette"
        case .aiMask:  return "circle.lefthalf.filled"
        case .crop:    return "crop"
        case .detail:  return "sparkles"
        case .catalog: return "square.grid.2x2"
        }
    }
    var accent: Color { self == .aiMask ? BTTheme.accentCyan : BTTheme.accentAmber }
}

fileprivate enum ApertureScrubChip: String, CaseIterable, Identifiable {
    case exposure, contrast, shadows, highlights, saturation

    var id: String { rawValue }
    var title: String { rawValue.capitalized }
    var unit: String {
        switch self {
        case .exposure, .shadows, .highlights: return " EV"
        default: return ""
        }
    }
    var sensitivity: Double {
        switch self {
        case .contrast, .shadows, .highlights: return 0.008
        default: return 0.006
        }
    }
}

fileprivate enum ApertureColorDeck: String, CaseIterable, Identifiable {
    case wheels, hsl

    var id: String { rawValue }
    var title: String { self == .wheels ? "Wheels" : "HSL" }
    var symbol: String { self == .wheels ? "circle.grid.cross" : "paintpalette" }
}

public struct ApertureCanvasPrototype: View {
    @Bindable var doc: PipeDocument

    @State private var studioPanel = 0
    @State private var activeIntent: ApertureIntent?
    @State private var showScopePill: Bool = true
    @State private var catalogQuery: String = ""
    @State private var expandedOp: String?
    @State private var showToneCurve: Bool = false
    @State private var colorDeck: ApertureColorDeck = .wheels
    @State private var scrubChip: ApertureScrubChip = .exposure
    @State private var scrubStartValue: Double?
    @State private var scrubLiveValue: Double?
    @State private var isScrubbing: Bool = false
    @State private var selectedMaskInstance: Int?

    public init(doc: PipeDocument) {
        self._doc = Bindable(doc)
    }

    private let cardWidth: CGFloat = 344
    private let filmstripHeight: CGFloat = 96

    private var bottomInset: CGFloat {
        BTSpace.lg + 50 + (doc.showFilmstrip ? filmstripHeight + BTSpace.sm : 0)
    }

    public var body: some View {
        ZStack {
            BTTheme.canvasWell.ignoresSafeArea()
            DarkroomCanvasContainer(doc: doc)

            if doc.directCanvasScrubMode && doc.currentPhotoURL != nil {
                directScrubLayer
            }

            VStack(spacing: 0) {
                HStack(spacing: 0) {
                    Spacer(minLength: 0)
                    scopeAndDisplayPill
                }
                Spacer(minLength: 0)
            }
            .padding(.horizontal, BTSpace.lg + BTSpace.xs)
            .padding(.top, BTSpace.lg)

            VStack(spacing: BTSpace.sm) {
                Spacer(minLength: 0)
                HStack(alignment: .bottom, spacing: BTSpace.md) {
                    Spacer(minLength: 0)
                    if studioPanel == 1 {
                        BranchGraphView(doc: doc).frame(width: cardWidth, height: 430)
                    } else if studioPanel == 2 {
                        AIEditLedgerView(doc: doc).frame(width: cardWidth, height: 430)
                    } else if let intent = activeIntent {
                        inspectorCard(for: intent)
                    }
                }
                .padding(.horizontal, BTSpace.lg)

                if doc.directCanvasScrubMode { scrubChipBar }
                dockBar

                if doc.showFilmstrip {
                    DarkroomFilmstrip(doc: doc, cellWidth: 74, cellHeight: 56, cornerRadius: BTRadius.lg)
                        .frame(height: filmstripHeight)
                        .transition(.move(edge: .bottom).combined(with: .opacity))
                }
            }
            .padding(.horizontal, BTSpace.lg)
            .padding(.bottom, BTSpace.lg)
            .animation(.easeOut(duration: 0.18), value: doc.showFilmstrip)
            .animation(.easeOut(duration: 0.16), value: activeIntent)

            if isScrubbing, let live = scrubLiveValue {
                scrubValuePill(live)
            }
        }
        .onChange(of: doc.currentPhotoURL) { _, _ in selectedMaskInstance = nil }
    }

    private var scopeAndDisplayPill: some View {
        VStack(alignment: .trailing, spacing: BTSpace.sm) {
            HStack(spacing: BTSpace.xs) {
                if showScopePill {
                    LiveScopeView(histogram: doc.histogram, height: 62, showHeader: true)
                        .frame(width: 236)
                        .clipShape(RoundedRectangle(cornerRadius: BTRadius.md))
                }
                glassToggle("waveform.path.ecg", isOn: showScopePill, hint: "Collapse scopes") { showScopePill.toggle() }
            }
            .padding(6)
            .background(glassPillBackground)

            HStack(spacing: BTSpace.xs) {
                glassToggle("sparkles", isOn: doc.edrEnabled, hint: "EDR extended-range display") {
                    doc.edrEnabled.toggle(); doc.applyDisplayOptions()
                }
                glassToggle("exclamationmark.triangle", isOn: doc.clippingZebras, hint: "Clipping zebras (J)") {
                    doc.clippingZebras.toggle(); doc.applyDisplayOptions()
                }
                glassToggle("rectangle.split.2x1", isOn: doc.compareMode == .splitWipe, hint: "Split wipe compare") {
                    doc.compareMode = doc.compareMode == .splitWipe ? .off : .splitWipe
                }
                glassToggle("rectangle.split.2x1", isOn: doc.compareMode == .sideBySide, hint: "Side-by-side original") {
                    doc.compareMode = doc.compareMode == .sideBySide ? .off : .sideBySide
                }
                glassToggle("camera.aperture", isOn: doc.autoLensEnabled, hint: "Auto lens correction") {
                    doc.autoLensEnabled.toggle(); doc.applyDisplayOptions()
                }
                glassToggle("slider.horizontal.3", isOn: studioPanel == 0, hint: "Sliders") { studioPanel = 0 }
                glassToggle("point.topleft.down.curvedto.point.bottomright.up", isOn: studioPanel == 1, hint: "Branch graph") {
                    studioPanel = studioPanel == 1 ? 0 : 1
                }
                glassToggle("list.bullet.rectangle", isOn: studioPanel == 2, hint: "AI edit ledger") {
                    studioPanel = studioPanel == 2 ? 0 : 2
                }
                glassToggle("film", isOn: doc.showFilmstrip, hint: "Filmstrip (F)") { doc.showFilmstrip.toggle() }
            }
            .padding(6)
            .background(glassPillBackground)
        }
    }

    private func glassToggle(_ symbol: String, isOn: Bool, hint: String, action: @escaping () -> Void) -> some View {
        CompactIconToggle(
            systemImage: symbol,
            isOn: isOn,
            tint: isOn ? BTTheme.accentAmber : BTTheme.textPrimary,
            helpText: hint,
            action: action
        )
    }

    private var glassPillBackground: some View {
        RoundedRectangle(cornerRadius: BTRadius.lg)
            .fill(BTTheme.chromeBase.opacity(0.82))
            .background(RoundedRectangle(cornerRadius: BTRadius.lg).fill(.ultraThinMaterial))
            .overlay(RoundedRectangle(cornerRadius: BTRadius.lg).strokeBorder(BTTheme.hairline, lineWidth: 0.75))
            .shadow(color: .black.opacity(0.35), radius: 14, y: 4)
    }

    private var dockBar: some View {
        HStack(spacing: BTSpace.xs) {
            ForEach(ApertureIntent.allCases) { intent in
                dockButton(title: intent.title, symbol: intent.symbol, isActive: activeIntent == intent, accent: intent.accent) {
                    activeIntent = (activeIntent == intent) ? nil : intent
                }
            }
            Rectangle().fill(BTTheme.hairline).frame(width: 1, height: 20).padding(.horizontal, 2)
            dockButton(title: "Direct Scrub", symbol: "hand.draw", isActive: doc.directCanvasScrubMode, accent: BTTheme.accentCyan) {
                doc.directCanvasScrubMode.toggle()
                if !doc.directCanvasScrubMode {
                    isScrubbing = false; scrubLiveValue = nil; scrubStartValue = nil
                }
            }
        }
        .padding(.horizontal, BTSpace.sm)
        .padding(.vertical, 5)
        .background(glassPillBackground)
    }

    private func dockButton(title: String, symbol: String, isActive: Bool, accent: Color, action: @escaping () -> Void) -> some View {
        Button(action: action) {
            HStack(spacing: 5) {
                Image(systemName: symbol).font(.system(size: 12, weight: .medium))
                Text(title).font(.system(size: 11.5, weight: isActive ? .semibold : .medium))
            }
            .foregroundStyle(isActive ? accent : BTTheme.textSecondary)
            .padding(.horizontal, 10)
            .frame(height: 34)
            .background(RoundedRectangle(cornerRadius: BTRadius.md).fill(isActive ? accent.opacity(0.16) : Color.clear))
            .overlay(RoundedRectangle(cornerRadius: BTRadius.md).strokeBorder(isActive ? accent.opacity(0.42) : Color.clear, lineWidth: 0.75))
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .help(title)
    }

    private var scrubChipBar: some View {
        HStack(spacing: BTSpace.xs) {
            Image(systemName: "arrow.up.and.down").font(.system(size: 10, weight: .semibold)).foregroundStyle(BTTheme.textMuted)
            ForEach(ApertureScrubChip.allCases) { chip in
                let active = scrubChip == chip
                Button { scrubChip = chip } label: {
                    Text(chip.title)
                        .font(.system(size: 11, weight: active ? .semibold : .regular))
                        .foregroundStyle(active ? BTTheme.accentCyan : BTTheme.textSecondary)
                        .padding(.horizontal, 8)
                        .frame(height: 24)
                        .background(Capsule().fill(active ? BTTheme.accentCyan.opacity(0.16) : Color.clear))
                        .overlay(Capsule().strokeBorder(active ? BTTheme.accentCyan.opacity(0.42) : BTTheme.hairline, lineWidth: 0.75))
                }
                .buttonStyle(.plain)
            }
        }
        .padding(.horizontal, BTSpace.sm)
        .padding(.vertical, 4)
        .background(glassPillBackground)
    }

    private var directScrubLayer: some View {
        Rectangle()
            .fill(Color.clear)
            .contentShape(Rectangle())
            .gesture(
                DragGesture(minimumDistance: 0)
                    .onChanged { value in
                        if !isScrubbing {
                            isScrubbing = true
                            scrubStartValue = currentScrubValue()
                            doc.beginCoalescedEdit()
                        }
                        let next = clampScrub((scrubStartValue ?? currentScrubValue()) - Double(value.translation.height) * scrubChip.sensitivity)
                        applyScrubValue(next)
                        scrubLiveValue = next
                    }
                    .onEnded { _ in
                        doc.endCoalescedEdit()
                        isScrubbing = false; scrubStartValue = nil; scrubLiveValue = nil
                    }
            )
    }

    private func currentScrubValue() -> Double {
        switch scrubChip {
        case .exposure: return doc.paramDouble(op: "exposure", key: "exposure", fallback: 0.0)
        case .contrast: return doc.paramDouble(op: "colorbalancergb", key: "contrast", fallback: 0.08)
        case .shadows:  return doc.toneEqBinding(lowBands: true).wrappedValue
        case .highlights: return doc.toneEqBinding(lowBands: false).wrappedValue
        case .saturation: return doc.paramDouble(op: "colorbalancergb", key: "saturation_global", fallback: 0.0)
        }
    }

    private func clampScrub(_ value: Double) -> Double {
        switch scrubChip {
        case .exposure: return min(5.0, max(-5.0, value))
        case .contrast: return min(0.6, max(-0.5, value))
        case .shadows, .highlights: return min(2.0, max(-2.0, value))
        case .saturation: return min(1.0, max(-1.0, value))
        }
    }

    private func applyScrubValue(_ value: Double) {
        switch scrubChip {
        case .exposure: doc.setParam(op: "exposure", key: "exposure", value: .double(value))
        case .contrast: doc.setParam(op: "colorbalancergb", key: "contrast", value: .double(value))
        case .shadows:  doc.toneEqBinding(lowBands: true).wrappedValue = value
        case .highlights: doc.toneEqBinding(lowBands: false).wrappedValue = value
        case .saturation: doc.setParam(op: "colorbalancergb", key: "saturation_global", value: .double(value))
        }
    }

    private func scrubValuePill(_ value: Double) -> some View {
        let text = String(format: "%.2f%@", value, scrubChip.unit)
        return VStack(spacing: 2) {
            Text(scrubChip.title).font(BTTheme.fontCaption).foregroundStyle(BTTheme.textSecondary)
            Text(value > 0 && !scrubChip.unit.isEmpty ? "+\(text)" : text)
                .font(BTTheme.fontNumeric).foregroundStyle(BTTheme.textPrimary).monospacedDigit()
        }
        .padding(.horizontal, BTSpace.md).padding(.vertical, BTSpace.sm)
        .background(RoundedRectangle(cornerRadius: BTRadius.md).fill(BTTheme.chromeBase.opacity(0.92))
            .overlay(RoundedRectangle(cornerRadius: BTRadius.md).strokeBorder(BTTheme.accentCyan.opacity(0.45), lineWidth: 0.75)))
        .shadow(color: .black.opacity(0.4), radius: 12, y: 3)
        .allowsHitTesting(false)
    }

    private func inspectorCard(for intent: ApertureIntent) -> some View {
        VStack(spacing: 0) {
            HStack(spacing: BTSpace.sm) {
                Image(systemName: intent.symbol).font(.system(size: 12, weight: .semibold)).foregroundStyle(intent.accent)
                Text(intent.title).font(.system(size: 12, weight: .semibold)).foregroundStyle(BTTheme.textPrimary)
                Spacer(minLength: 0)
                Button { activeIntent = nil } label: {
                    Image(systemName: "xmark").font(.system(size: 9.5, weight: .bold))
                        .foregroundStyle(BTTheme.textSecondary).frame(width: 20, height: 20).contentShape(Rectangle())
                }
                .buttonStyle(.plain)
            }
            .padding(.horizontal, BTSpace.md).padding(.top, BTSpace.md).padding(.bottom, BTSpace.sm)

            Rectangle().fill(BTTheme.hairline).frame(height: 0.75)

            ScrollView(.vertical, showsIndicators: false) {
                VStack(alignment: .leading, spacing: BTSpace.md) {
                    switch intent {
                    case .auto:    autoPanel
                    case .light:   lightPanel
                    case .color:   colorPanel
                    case .aiMask:  DarkroomAiMaskPanel(doc: doc, selectedMaskInstance: $selectedMaskInstance, includeClickPinButton: false)
                    case .crop:    cropPanel
                    case .detail:  detailPanel
                    case .catalog: catalogPanel
                    }
                }
                .padding(BTSpace.md)
            }
            .frame(maxHeight: 430)
        }
        .frame(width: cardWidth)
        .background(RoundedRectangle(cornerRadius: BTRadius.lg).fill(BTTheme.panelSurface.opacity(0.9))
            .background(RoundedRectangle(cornerRadius: BTRadius.lg).fill(.ultraThinMaterial))
            .overlay(RoundedRectangle(cornerRadius: BTRadius.lg).strokeBorder(BTTheme.hairline, lineWidth: 0.75))
            .shadow(color: .black.opacity(0.45), radius: 22, y: 8))
        .padding(.bottom, bottomInset)
    }

    private var autoPanel: some View {
        VStack(alignment: .leading, spacing: BTSpace.md) {
            DarkroomPillButton("Auto-Grade", systemImage: "wand.and.stars", isActive: true) {
                doc.runAutoGrade(impact: Float(doc.autoGradeImpact))
            }
            OpticalSlider(label: "Grade Impact", value: $doc.autoGradeImpact, range: 0.0...1.0, defaultValue: 1.0, unit: "%", precision: 0)
            DarkroomPillButton("Match Look\u{2026}", systemImage: "square.on.square.dashed") {
                doc.presentMatchLookPanel()
            }
            if let spec = ModuleCatalog.spec(for: "agx") {
                cardLabel("Look Presets")
                SchemaFlowRow(spacing: BTSpace.xs) {
                    ForEach(spec.presets) { preset in
                        Button { doc.applyPreset(op: spec.op, instance: 0, preset: preset) } label: {
                            Text(preset.name).font(.system(size: 10.5, weight: .medium)).foregroundStyle(BTTheme.textPrimary)
                                .padding(.horizontal, 8).frame(height: 22)
                                .background(Capsule().fill(BTTheme.controlSurface))
                                .overlay(Capsule().strokeBorder(BTTheme.hairline, lineWidth: 0.75))
                        }.buttonStyle(.plain)
                    }
                }
            }
            cardLabel("Active Pipeline")
            HStack(spacing: BTSpace.xs) {
                ForEach(doc.ops.filter(\.enabled)) { item in
                    DarkroomBadge(doc.displayName(for: item.op), tint: BTTheme.textSecondary)
                }
            }
            DarkroomPillButton("Reset All Edits", systemImage: "arrow.counterclockwise") { doc.resetEdits() }
        }
    }

    private var lightPanel: some View {
        VStack(alignment: .leading, spacing: BTSpace.md) {
            DarkroomToneSliders(doc: doc, contrastFallback: 0.08)
            cardLabel("Tone Mapper")
            ToneMapperSegmentedBar(doc: doc)
            Button { withAnimation(.easeOut(duration: 0.14)) { showToneCurve.toggle() } } label: {
                HStack(spacing: BTSpace.xs) {
                    Image(systemName: showToneCurve ? "chevron.down" : "chevron.right").font(.system(size: 8.5, weight: .bold)).foregroundStyle(BTTheme.textMuted)
                    Text("TONE CURVE").font(BTTheme.fontSection).tracking(0.6).foregroundStyle(BTTheme.textSecondary)
                    Spacer(minLength: 0)
                }
                .contentShape(Rectangle())
            }.buttonStyle(.plain)
            if showToneCurve { InteractiveToneCurveView(doc: doc) }
        }
    }

    private var colorPanel: some View {
        VStack(alignment: .leading, spacing: BTSpace.md) {
            DarkroomWhiteBalanceSliders(doc: doc)
            HStack(spacing: 2) {
                ForEach(ApertureColorDeck.allCases) { deck in
                    let active = colorDeck == deck
                    Button { withAnimation(.easeOut(duration: 0.12)) { colorDeck = deck } } label: {
                        HStack(spacing: 4) {
                            Image(systemName: deck.symbol).font(.system(size: 9.5, weight: .semibold))
                            Text(deck.title).font(.system(size: 11, weight: active ? .semibold : .medium)).lineLimit(1).fixedSize()
                        }
                        .foregroundStyle(active ? BTTheme.canvasWell : BTTheme.textSecondary)
                        .frame(maxWidth: .infinity).frame(height: 24)
                        .background(RoundedRectangle(cornerRadius: BTRadius.sm).fill(active ? BTTheme.accentAmber : Color.clear))
                    }.buttonStyle(.plain)
                }
            }
            .padding(2)
            .background(RoundedRectangle(cornerRadius: BTRadius.md).fill(BTTheme.chromeBase))
            .overlay(RoundedRectangle(cornerRadius: BTRadius.md).strokeBorder(BTTheme.hairline, lineWidth: 0.75))

            switch colorDeck {
            case .wheels: FourWayColorWheelsView(doc: doc)
            case .hsl:    VisualHSLEqualizerView(doc: doc)
            }
        }
    }

    private var cropPanel: some View {
        VStack(alignment: .leading, spacing: BTSpace.md) {
            DarkroomPillButton(doc.cropModeActive ? "Crop Active — Done" : "Interactive Crop",
                               systemImage: "crop", isActive: doc.cropModeActive) {
                doc.setCropMode(!doc.cropModeActive)
            }
            OpticalSlider(label: "Straighten", value: doc.doubleBinding(op: "ashift", key: "rotation", fallback: 0.0),
                          range: -45.0...45.0, defaultValue: 0.0, unit: "°", precision: 2, onEditingChanged: doc.coalesceHandler)
            cardLabel("Aspect Ratio")
            HStack(spacing: BTSpace.xs) {
                aspectChip("Free", ratio: nil); aspectChip("3:2", ratio: 1.5); aspectChip("4:5", ratio: 0.8)
                aspectChip("16:9", ratio: 16.0 / 9.0); aspectChip("1:1", ratio: 1.0)
            }
            DarkroomPillButton("Reset Crop", systemImage: "arrow.counterclockwise") { doc.applyCropAspect(nil) }
            if let spec = ModuleCatalog.spec(for: "ashift") {
                DisclosureGroup { SchemaModuleEditor(doc: doc, spec: spec, instance: 0, showHeader: false) } label: {
                    cardLabel("Perspective & Keystone")
                }
            }
        }
    }

    private func aspectChip(_ title: String, ratio: Double?) -> some View {
        Button { doc.applyCropAspect(ratio) } label: {
            Text(title).font(.system(size: 10.5, weight: .medium)).foregroundStyle(BTTheme.textSecondary)
                .padding(.horizontal, 7).frame(height: 22)
                .background(Capsule().fill(BTTheme.controlSurface))
                .overlay(Capsule().strokeBorder(BTTheme.hairline, lineWidth: 0.75))
        }.buttonStyle(.plain)
    }

    private var detailPanel: some View {
        VStack(alignment: .leading, spacing: BTSpace.md) {
            ForEach(["ai_raw_denoise", "ai_denoise", "diffuse", "hazeremoval"], id: \.self) { op in
                if let spec = ModuleCatalog.spec(for: op) {
                    DisclosureGroup(isExpanded: Binding(
                        get: { expandedOp == spec.op || op != "hazeremoval" },
                        set: { if op != "hazeremoval" { expandedOp = $0 ? spec.op : nil } }
                    )) {
                        SchemaModuleEditor(doc: doc, spec: spec, instance: 0, showHeader: false)
                    } label: {
                        HStack(spacing: BTSpace.xs) {
                            Text(spec.displayName).font(.system(size: 11, weight: .semibold)).foregroundStyle(BTTheme.textPrimary)
                            Spacer(minLength: 0)
                            if doc.isOpEnabled(spec.op) { Circle().fill(BTTheme.accentAmber).frame(width: 4, height: 4) }
                        }
                    }
                }
            }
        }
    }

    private var catalogPanel: some View {
        let results = ModuleCatalog.search(catalogQuery)
        return VStack(alignment: .leading, spacing: BTSpace.sm) {
            HStack(spacing: BTSpace.xs) {
                Image(systemName: "magnifyingglass").font(.system(size: 11)).foregroundStyle(BTTheme.textMuted)
                TextField("Search 46 tools", text: $catalogQuery).textFieldStyle(.plain).font(.system(size: 11.5)).foregroundStyle(BTTheme.textPrimary)
            }
            .padding(.horizontal, BTSpace.sm).frame(height: 28)
            .background(RoundedRectangle(cornerRadius: BTRadius.md).fill(BTTheme.controlSurface))

            VStack(spacing: 2) {
                ForEach(results) { spec in
                    let expanded = expandedOp == spec.op
                    VStack(alignment: .leading, spacing: BTSpace.xs) {
                        Button { expandedOp = expanded ? nil : spec.op } label: {
                            HStack(spacing: BTSpace.xs) {
                                Circle().fill(doc.isOpEnabled(spec.op) ? BTTheme.accentAmber : BTTheme.textMuted.opacity(0.5)).frame(width: 6, height: 6)
                                Text(spec.displayName).font(.system(size: 11.5, weight: .medium)).foregroundStyle(BTTheme.textPrimary).lineLimit(1)
                                Spacer(minLength: 0)
                                DarkroomBadge(spec.technicalName, tint: BTTheme.textMuted)
                            }
                            .contentShape(Rectangle())
                        }.buttonStyle(.plain)
                        if expanded { SchemaModuleEditor(doc: doc, spec: spec, instance: 0, showHeader: false) }
                    }
                    .padding(BTSpace.sm)
                    .background(RoundedRectangle(cornerRadius: BTRadius.md).fill(expanded ? BTTheme.controlSurface.opacity(0.6) : Color.clear))
                }
            }
        }
    }

    private func cardLabel(_ text: String) -> some View {
        Text(text.uppercased()).font(BTTheme.fontSection).tracking(0.6).foregroundStyle(BTTheme.textSecondary)
    }
}



