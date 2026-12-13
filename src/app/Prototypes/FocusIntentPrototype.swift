import SwiftUI
import AppKit

// MARK: - Inspector Intent Tabs (real tabs, never darktable filter chips)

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

// MARK: - Command Palette Item

fileprivate struct FocusPaletteItem: Identifiable {
    let id: String
    let title: String
    let subtitle: String
    let symbol: String
    let badge: String?
    let run: () -> Void
}

// MARK: - Focus (Progressive-Disclosure Intent & ⌘K Command Studio)

public struct FocusIntentPrototype: View {
    @Bindable var doc: PipeDocument
    @Binding var showCommandPalette: Bool

    @State private var studioPanel = 0
    @State private var stackOrder: FocusStackOrder = .workflow
    @State private var expandedOp: String?
    @State private var catalogQuery: String = ""
    @State private var autoImpact: Double = 1.0
    @State private var selectedMaskInstance: Int?
    @State private var paletteQuery: String = ""
    @State private var paletteSelection: Int = 0
    @State private var scopeExpanded: Bool = true
    @State private var scopeMode: ScopeMode = .histogram
    @State private var showOpticsCard: Bool = false
    @State private var showLookCard: Bool = false
    @State private var categoryFilter: IntentCategory?

    /// Command palette list metrics — row height + spacing are whole numbers so the list frame is
    /// an exact multiple of a row, which keeps the last visible row flush instead of half-clipped
    /// against the footer hairline.
    private static let paletteRowHeight: CGFloat = 38
    private static let paletteRowSpacing: CGFloat = 1
    private static let paletteVisibleRows: CGFloat = 8
    private static let paletteListHeight: CGFloat =
        paletteVisibleRows * paletteRowHeight
        + (paletteVisibleRows - 1) * paletteRowSpacing
        + 2 * BTSpace.xs
    @FocusState private var paletteFocused: Bool

    public init(doc: PipeDocument, showCommandPalette: Binding<Bool>) {
        self._doc = Bindable(doc)
        self._showCommandPalette = showCommandPalette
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
                        filmstrip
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

            if showCommandPalette {
                commandPaletteOverlay
                    .transition(.opacity)
                    .zIndex(10)
            }
        }
        .animation(.easeOut(duration: 0.12), value: showCommandPalette)
        .onChange(of: doc.currentPhotoURL) { _, _ in
            selectedMaskInstance = nil
            expandedOp = nil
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

    // MARK: Filmstrip

    private var filmstrip: some View {
        ZStack {
            BTTheme.chromeBase
            let items = doc.filteredPhotos
            if items.isEmpty {
                HStack(spacing: BTSpace.sm) {
                    Image(systemName: "photo.on.rectangle.angled")
                        .font(.system(size: 12))
                        .foregroundStyle(BTTheme.textMuted)
                    Text("No photos in folder")
                        .font(BTTheme.fontCaption)
                        .foregroundStyle(BTTheme.textMuted)
                }
            } else {
                ScrollView(.horizontal, showsIndicators: false) {
                    LazyHStack(spacing: BTSpace.xs) {
                        ForEach(items) { photo in
                            filmstripCell(photo)
                        }
                    }
                    .padding(.horizontal, BTSpace.md)
                    .padding(.vertical, BTSpace.xs)
                }
            }
        }
    }

    private func filmstripCell(_ photo: CullPhotoItem) -> some View {
        let selected = photo.url == doc.currentPhotoURL
        return Button {
            doc.loadPhoto(photo.url)
        } label: {
            ZStack(alignment: .topTrailing) {
                Group {
                    if let thumb = photo.thumbnail {
                        Image(nsImage: thumb)
                            .resizable()
                            .aspectRatio(contentMode: .fill)
                    } else {
                        RoundedRectangle(cornerRadius: BTRadius.sm)
                            .fill(BTTheme.panelSurface)
                            .overlay(
                                Image(systemName: "photo")
                                    .font(.system(size: 12))
                                    .foregroundStyle(BTTheme.textMuted)
                            )
                    }
                }
                .frame(width: 68, height: 52)
                .clipShape(RoundedRectangle(cornerRadius: BTRadius.sm))

                Circle()
                    .fill(pickColor(photo.pickFlag))
                    .frame(width: 6, height: 6)
                    .padding(4)
            }
            .overlay(
                RoundedRectangle(cornerRadius: BTRadius.sm)
                    .strokeBorder(selected ? BTTheme.accentAmber : BTTheme.hairline, lineWidth: selected ? 1.5 : 0.75)
            )
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .help(photo.filename)
    }

    private func pickColor(_ flag: String) -> Color {
        switch flag {
        case "pick":   return BTTheme.pickGreen
        case "review": return BTTheme.accentAmber
        case "reject": return BTTheme.rejectRed
        default:       return BTTheme.textMuted.opacity(0.6)
        }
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
            toneMapperSegmented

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
                    doc.runAutoGrade(impact: Float(autoImpact))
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
                    presentMatchLook()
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
        OpticalSlider(
            label: "Exposure",
            value: binding(op: "exposure", key: "exposure", fallback: 0.0),
            range: -5.0...5.0,
            defaultValue: 0.0,
            unit: " EV",
            precision: 2,
            onEditingChanged: coalesceHandler
        )

        OpticalSlider(
            label: "Contrast",
            value: binding(op: "colorbalancergb", key: "contrast", fallback: 0.0),
            range: -0.5...0.6,
            defaultValue: 0.0,
            precision: 2,
            onEditingChanged: coalesceHandler
        )

        OpticalSlider(
            label: "Highlights",
            value: toneEqBinding(lowBands: false),
            range: -2.0...2.0,
            defaultValue: 0.0,
            unit: " EV",
            precision: 2,
            onEditingChanged: coalesceHandler
        )

        OpticalSlider(
            label: "Shadows",
            value: toneEqBinding(lowBands: true),
            range: -2.0...2.0,
            defaultValue: 0.0,
            unit: " EV",
            precision: 2,
            onEditingChanged: coalesceHandler
        )

        OpticalSlider(
            label: "Black Point",
            value: binding(op: "exposure", key: "black", fallback: 0.0),
            range: -0.1...0.1,
            defaultValue: 0.0,
            precision: 4,
            onEditingChanged: coalesceHandler
        )
    }

    @ViewBuilder
    private var presenceControls: some View {
        OpticalSlider(
            label: "Dehaze",
            value: binding(op: "hazeremoval", key: "strength", fallback: 0.0),
            range: -0.5...1.0,
            defaultValue: 0.0,
            precision: 2,
            onEditingChanged: coalesceHandler
        )

        OpticalSlider(
            label: "Clarity",
            value: binding(op: "contrastntexture", key: "gain_coarse", fallback: 1.0),
            range: 0.4...1.8,
            defaultValue: 1.0,
            precision: 2,
            onEditingChanged: coalesceHandler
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
            value: binding(op: "ai_raw_denoise", key: "strength", fallback: 0.0),
            range: 0.0...1.0,
            defaultValue: 0.0,
            precision: 2,
            onEditingChanged: coalesceHandler
        )

        OpticalSlider(
            label: "AI Detail Denoise",
            value: binding(op: "ai_denoise", key: "strength", fallback: 0.0),
            range: 0.0...1.0,
            defaultValue: 0.0,
            precision: 2,
            onEditingChanged: coalesceHandler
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
                    value: binding(op: "ashift", key: "rotation", fallback: 0.0),
                    range: -45.0...45.0,
                    defaultValue: 0.0,
                    unit: "°",
                    precision: 2,
                    onEditingChanged: coalesceHandler
                )

                OpticalSlider(
                    label: "Lens Distortion",
                    value: binding(op: "lens", key: "k1", fallback: 0.0),
                    range: -0.4...0.4,
                    defaultValue: 0.0,
                    precision: 3,
                    onEditingChanged: coalesceHandler
                )
            }
        }
    }

    // MARK: Tab 2 — Color (DaVinci + Capture One tactile grading)

    private var colorTab: some View {
        VStack(alignment: .leading, spacing: BTSpace.md) {
            sectionLabel("White Balance & Presence")

            OpticalSlider(
                label: "Temperature",
                value: binding(op: "channelmixerrgb", key: "temperature", fallback: 5003.0),
                range: 2000.0...12000.0,
                defaultValue: 5003.0,
                unit: " K",
                precision: 0,
                gradient: SliderGradient.temp.colors,
                onEditingChanged: coalesceHandler
            )

            OpticalSlider(
                label: "Tint",
                value: binding(op: "channelmixerrgb", key: "y", fallback: 0.3290),
                range: 0.15...0.65,
                defaultValue: 0.3290,
                precision: 4,
                gradient: SliderGradient.tint.colors,
                onEditingChanged: coalesceHandler
            )

            OpticalSlider(
                label: "Vibrance",
                value: binding(op: "colorbalancergb", key: "vibrance", fallback: 0.0),
                range: -0.5...0.8,
                defaultValue: 0.0,
                precision: 2,
                onEditingChanged: coalesceHandler
            )

            OpticalSlider(
                label: "Saturation",
                value: binding(op: "colorbalancergb", key: "saturation_global", fallback: 0.0),
                range: -1.0...1.0,
                defaultValue: 0.0,
                precision: 2,
                gradient: SliderGradient.saturation.colors,
                onEditingChanged: coalesceHandler
            )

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
                    value: binding(op: "grain", key: "strength", fallback: 0.0),
                    range: 0.0...100.0,
                    defaultValue: 0.0,
                    unit: "%",
                    precision: 0,
                    onEditingChanged: coalesceHandler
                )

                OpticalSlider(
                    label: "Vignette",
                    value: binding(op: "vignette", key: "brightness", fallback: 0.0),
                    range: -1.5...1.0,
                    defaultValue: 0.0,
                    precision: 2,
                    onEditingChanged: coalesceHandler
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
            sectionLabel("Add a Mask")

            SchemaFlowRow(spacing: BTSpace.xs) {
                maskAddButton("Subject", symbol: "person.fill", mode: "subject")
                maskAddButton("Sky", symbol: "cloud.sun.fill", mode: "sky")
                maskAddButton("Skin", symbol: "face.smiling", mode: "skin")
                maskAddButton("Background", symbol: "mountain.2.fill", mode: "background")
                maskAddButton("Click Pin", symbol: "hand.point.up.left", mode: "point")
            }

            Button {
                doc.aiMaskPickMode = true
            } label: {
                HStack(spacing: 5) {
                    Image(systemName: "scope")
                        .font(.system(size: 11, weight: .medium))
                    Text(doc.aiMaskPickMode ? "Click on Photo… (active)" : "Place Pins on Photo")
                        .font(.system(size: 11.5, weight: .medium))
                        .lineLimit(1)
                    Spacer(minLength: 0)
                }
                .foregroundStyle(doc.aiMaskPickMode ? BTTheme.canvasWell : BTTheme.textPrimary)
                .padding(.horizontal, BTSpace.sm)
                .frame(height: 30)
                .background(
                    RoundedRectangle(cornerRadius: BTRadius.md)
                        .fill(doc.aiMaskPickMode ? BTTheme.accentCyan : BTTheme.controlSurface)
                )
                .overlay(
                    RoundedRectangle(cornerRadius: BTRadius.md)
                        .strokeBorder(doc.aiMaskPickMode ? Color.clear : BTTheme.hairline, lineWidth: 0.75)
                )
                .contentShape(Rectangle())
            }
            .buttonStyle(.plain)
            .help("Place AI mask pins directly on the photo")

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
                sectionLabel("Selected Mask")

                OpticalSlider(
                    label: "Exposure",
                    value: maskParamBinding(instance: inst, key: "exposure", fallback: 0.0),
                    range: -4.0...4.0,
                    defaultValue: 0.0,
                    unit: " EV",
                    precision: 2,
                    onEditingChanged: coalesceHandler
                )

                OpticalSlider(
                    label: "Feather / Edge Diffusion",
                    value: maskFeatherBinding(instance: inst),
                    range: 0.002...0.5,
                    defaultValue: 0.02,
                    precision: 3,
                    onEditingChanged: coalesceHandler
                )

                OpticalSlider(
                    label: "Opacity",
                    value: maskOpacityBinding(instance: inst),
                    range: 0.0...100.0,
                    defaultValue: 100.0,
                    unit: "%",
                    precision: 0,
                    onEditingChanged: coalesceHandler
                )

                HStack(spacing: BTSpace.xs) {
                    Button {
                        toggleMaskInvert(instance: inst)
                    } label: {
                        HStack(spacing: 4) {
                            Image(systemName: "circle.lefthalf.filled")
                                .font(.system(size: 10.5))
                            Text(maskIsInverted(instance: inst) ? "Invert: On" : "Invert: Off")
                                .font(.system(size: 11, weight: .medium))
                                .lineLimit(1)
                                .fixedSize()
                        }
                        .foregroundStyle(maskIsInverted(instance: inst) ? BTTheme.accentCyan : BTTheme.textSecondary)
                        .padding(.horizontal, 9)
                        .frame(height: 24)
                        .background(
                            RoundedRectangle(cornerRadius: BTRadius.md)
                                .fill(maskIsInverted(instance: inst) ? BTTheme.accentCyan.opacity(0.16) : BTTheme.controlSurface)
                        )
                        .overlay(
                            RoundedRectangle(cornerRadius: BTRadius.md)
                                .strokeBorder(BTTheme.hairline, lineWidth: 0.75)
                        )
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

    private var toneMapperSegmented: some View {
        HStack(spacing: 2) {
            toneMapperChip("AgX", op: "agx")
            toneMapperChip("Sigmoid", op: "sigmoid")
            toneMapperChip("Filmic", op: "filmicrgb")
        }
        .padding(2)
        .background(
            RoundedRectangle(cornerRadius: BTRadius.md)
                .fill(BTTheme.chromeBase)
        )
        .overlay(
            RoundedRectangle(cornerRadius: BTRadius.md)
                .strokeBorder(BTTheme.hairline, lineWidth: 0.75)
        )
    }

    private func toneMapperChip(_ title: String, op: String) -> some View {
        let active = doc.activeToneMapper == op
        return Button {
            doc.setToneMapper(op)
        } label: {
            Text(title)
                .font(.system(size: 11, weight: active ? .semibold : .regular))
                .foregroundStyle(active ? BTTheme.canvasWell : BTTheme.textSecondary)
                .frame(maxWidth: .infinity)
                .frame(height: 22)
                .background(
                    RoundedRectangle(cornerRadius: BTRadius.sm)
                        .fill(active ? BTTheme.accentAmber : Color.clear)
                )
                .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .help("\(title) tone mapping")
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
        let name = displayName(for: item.op)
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

    // MARK: Tab 2 — Masking (Layer-Style Local Adjustments)

    private var maskedLayers: [PipeOpInstance] {
        doc.maskedExposureInstances().filter { $0.mask != nil }
    }

    private var activeMaskInstance: Int? {
        if let selected = selectedMaskInstance, maskedLayers.contains(where: { $0.instance == selected }) {
            return selected
        }
        return maskedLayers.first?.instance
    }

    private func maskAddButton(_ title: String, symbol: String, mode: String) -> some View {
        Button {
            addMaskLayer(mode: mode)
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
            .help(layer.enabled ? "Disable mask layer" : "Enable mask layer")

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
            .help("Delete mask layer")
        }
        .padding(.horizontal, BTSpace.sm)
        .frame(height: 34)
        .background(
            RoundedRectangle(cornerRadius: BTRadius.md)
                .fill(isSelected ? BTTheme.accentCyan.opacity(0.12) : BTTheme.chromeBase)
        )
        .overlay(
            RoundedRectangle(cornerRadius: BTRadius.md)
                .strokeBorder(isSelected ? BTTheme.accentCyan.opacity(0.4) : BTTheme.hairline, lineWidth: 0.75)
        )
    }

    private func addMaskLayer(mode: String) {
        let instance = doc.addMaskedExposureLayer(
            name: "AI \(mode.capitalized)",
            mode: mode,
            boostEv: 0.55,
            invert: false
        )
        selectedMaskInstance = instance
    }

    private func maskParamBinding(instance: Int, key: String, fallback: Double) -> Binding<Double> {
        Binding(
            get: { doc.paramDouble(op: "exposure", instance: instance, key: key, fallback: fallback) },
            set: { doc.setParam(op: "exposure", instance: instance, key: key, value: .double($0)) }
        )
    }

    private func maskFeatherBinding(instance: Int) -> Binding<Double> {
        Binding(
            get: {
                doc.ops.first { $0.op == "exposure" && $0.instance == instance }?
                    .mask?["ai"]?.objectValue?["feather"]?.doubleValue ?? 0.02
            },
            set: { newValue in
                guard let idx = doc.ops.firstIndex(where: { $0.op == "exposure" && $0.instance == instance }) else { return }
                var mask = doc.ops[idx].mask ?? [:]
                var ai = mask["ai"]?.objectValue ?? [:]
                ai["feather"] = .double(newValue)
                mask["ai"] = .object(ai)
                doc.ops[idx].mask = mask
                doc.pushToEngine()
            }
        )
    }

    private func maskOpacityBinding(instance: Int) -> Binding<Double> {
        Binding(
            get: {
                doc.ops.first { $0.op == "exposure" && $0.instance == instance }?
                    .mask?["opacity"]?.doubleValue ?? 100.0
            },
            set: { newValue in
                guard let idx = doc.ops.firstIndex(where: { $0.op == "exposure" && $0.instance == instance }) else { return }
                var mask = doc.ops[idx].mask ?? [:]
                mask["opacity"] = .double(newValue)
                doc.ops[idx].mask = mask
                doc.pushToEngine()
            }
        )
    }

    private func maskIsInverted(instance: Int) -> Bool {
        doc.ops.first { $0.op == "exposure" && $0.instance == instance }?
            .mask?["ai"]?.objectValue?["invert"]?.boolValue ?? false
    }

    private func toggleMaskInvert(instance: Int) {
        guard let idx = doc.ops.firstIndex(where: { $0.op == "exposure" && $0.instance == instance }) else { return }
        let next = !maskIsInverted(instance: instance)
        var mask = doc.ops[idx].mask ?? [:]
        var ai = mask["ai"]?.objectValue ?? [:]
        ai["invert"] = .bool(next)
        mask["ai"] = .object(ai)
        mask["invert"] = .bool(next)
        doc.beginCoalescedEdit()
        doc.ops[idx].mask = mask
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

    // MARK: ⌘K Command & Module Palette

    private var paletteActions: [FocusPaletteItem] {
        [
            FocusPaletteItem(
                id: "action.autograde",
                title: "Auto-Grade",
                subtitle: "Solve exposure, tone and color into editable modules",
                symbol: "wand.and.stars",
                badge: "Action"
            ) {
                doc.runAutoGrade(impact: Float(autoImpact))
            },
            FocusPaletteItem(
                id: "action.matchlook",
                title: "Match Look…",
                subtitle: "Copy the look of a reference photo or .btgrade",
                symbol: "square.on.square.dashed",
                badge: "Action"
            ) {
                presentMatchLook()
            },
            FocusPaletteItem(
                id: "action.split",
                title: "Toggle Split Compare",
                subtitle: "Draggable before/after curtain across the canvas",
                symbol: "rectangle.lefthalf.inset.filled",
                badge: doc.compareMode == .splitWipe ? "On" : "Action"
            ) {
                doc.compareMode = doc.compareMode == .splitWipe ? .off : .splitWipe
            },
            FocusPaletteItem(
                id: "action.sidebyside",
                title: "Toggle Side-by-Side",
                subtitle: "Original and edited frames side by side",
                symbol: "rectangle.split.2x1",
                badge: doc.compareMode == .sideBySide ? "On" : "Action"
            ) {
                doc.compareMode = doc.compareMode == .sideBySide ? .off : .sideBySide
            },
            FocusPaletteItem(
                id: "action.crop",
                title: "Toggle Crop",
                subtitle: "On-canvas crop and straighten with aspect pills",
                symbol: "crop",
                badge: doc.cropModeActive ? "On" : "Action"
            ) {
                doc.setCropMode(!doc.cropModeActive)
            },
            FocusPaletteItem(
                id: "action.subjectmask",
                title: "AI Subject Mask",
                subtitle: "One-click Neural Engine subject selection with exposure boost",
                symbol: "person.fill",
                badge: "AI"
            ) {
                addMaskLayer(mode: "subject")
                doc.activeDevelopTab = FocusTab.masks.rawValue
            },
            FocusPaletteItem(
                id: "action.skymask",
                title: "AI Sky Mask",
                subtitle: "Select the sky and grade it independently",
                symbol: "cloud.sun.fill",
                badge: "AI"
            ) {
                addMaskLayer(mode: "sky")
                doc.activeDevelopTab = FocusTab.masks.rawValue
            },
            FocusPaletteItem(
                id: "action.export",
                title: "Export Full-Res",
                subtitle: "Apple Media Engine HEIC/JPEG or 16-bit PNG/TIFF",
                symbol: "arrow.up.right.square",
                badge: "Action"
            ) {
                presentExportFull()
            },
            FocusPaletteItem(
                id: "action.exporthdr",
                title: "Export HDR Gain Map",
                subtitle: "ISO 21496-1 adaptive HDR delivery",
                symbol: "sparkles.rectangle.stack",
                badge: "Action"
            ) {
                presentExportHdr()
            },
            FocusPaletteItem(
                id: "action.savegrade",
                title: "Save .btgrade Grade",
                subtitle: "Darktable 5.6-compatible sidecar for this photo",
                symbol: "square.and.arrow.down",
                badge: "Action"
            ) {
                presentSaveGrade()
            },
            FocusPaletteItem(
                id: "action.sync",
                title: "Sync Edits to All Picks",
                subtitle: "Batch-write the current look to every picked photo",
                symbol: "square.stack.3d.up",
                badge: "Batch"
            ) {
                doc.syncEditsToPicks()
            },
            FocusPaletteItem(
                id: "action.reset",
                title: "Reset All Edits",
                subtitle: "Return the pipeline to its neutral baseline",
                symbol: "arrow.counterclockwise",
                badge: "Action"
            ) {
                doc.resetEdits()
            },
            FocusPaletteItem(
                id: "action.inspector",
                title: "Toggle Solo Canvas",
                subtitle: "Hide the inspector for a pure full-bleed canvas (Tab)",
                symbol: "rectangle.center.inset.filled",
                badge: doc.isSoloCanvas ? "On" : "Action"
            ) {
                withAnimation(.easeOut(duration: 0.18)) { doc.isSoloCanvas.toggle() }
            }
        ]
    }

    private var paletteResults: [FocusPaletteItem] {
        let query = paletteQuery.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        let actions = paletteActions.filter { item in
            query.isEmpty
                || item.title.lowercased().contains(query)
                || item.subtitle.lowercased().contains(query)
        }
        let modules = ModuleCatalog.search(query).prefix(query.isEmpty ? 8 : 24).map { spec in
            FocusPaletteItem(
                id: "module.\(spec.op)",
                title: spec.displayName,
                subtitle: spec.summary,
                symbol: spec.category.symbolName,
                badge: spec.tier == 1 ? "Core" : "Module"
            ) {
                activateModule(spec)
            }
        }
        return actions + modules
    }

    private func activateModule(_ spec: ModuleSpec) {
        doc.setOpEnabled(spec.op, true)
        doc.activeDevelopTab = FocusTab.all.rawValue
        categoryFilter = nil
        catalogQuery = ""
        expandedOp = spec.op
        doc.showToast("\(spec.displayName) active")
    }

    private var commandPaletteOverlay: some View {
        ZStack {
            Color.black.opacity(0.55)
                .ignoresSafeArea()
                .onTapGesture { dismissPalette() }

            VStack(spacing: 0) {
                HStack(spacing: BTSpace.sm) {
                    Image(systemName: "magnifyingglass")
                        .font(.system(size: 12, weight: .medium))
                        .foregroundStyle(BTTheme.textMuted)
                    TextField("Search actions and all 46 modules…", text: $paletteQuery)
                        .textFieldStyle(.plain)
                        .font(.system(size: 13, weight: .regular))
                        .foregroundStyle(BTTheme.textPrimary)
                        .focused($paletteFocused)
                        .onSubmit { runSelectedPaletteItem() }
                        .onChange(of: paletteQuery) { _, _ in paletteSelection = 0 }
                    Text("ESC")
                        .font(BTTheme.fontBadge)
                        .foregroundStyle(BTTheme.textMuted)
                        .padding(.horizontal, 5)
                        .padding(.vertical, 2)
                        .background(
                            RoundedRectangle(cornerRadius: 3).fill(BTTheme.controlSurface)
                        )
                }
                .padding(.horizontal, BTSpace.md)
                .frame(height: 46)

                Rectangle().fill(BTTheme.hairline).frame(height: 1)

                let results = paletteResults
                if results.isEmpty {
                    VStack(spacing: BTSpace.xs) {
                        Image(systemName: "questionmark.circle")
                            .font(.system(size: 16))
                            .foregroundStyle(BTTheme.textMuted)
                        Text("No match for “\(paletteQuery)”")
                            .font(BTTheme.fontLabel)
                            .foregroundStyle(BTTheme.textMuted)
                        Text("Try “dehaze”, “sharpen”, “film”, “noise” or “exposure”.")
                            .font(BTTheme.fontCaption)
                            .foregroundStyle(BTTheme.textMuted)
                    }
                    .frame(maxWidth: .infinity)
                    .padding(.vertical, BTSpace.xl)
                } else {
                    ScrollView(.vertical, showsIndicators: false) {
                        VStack(spacing: Self.paletteRowSpacing) {
                            ForEach(Array(results.prefix(18).enumerated()), id: \.element.id) { index, item in
                                paletteRow(item, index: index)
                            }
                            Color.clear.frame(height: Self.paletteRowHeight - Self.paletteRowSpacing)
                        }
                        .padding(BTSpace.xs)
                    }
                    .frame(height: Self.paletteListHeight)
                }

                Rectangle().fill(BTTheme.hairline).frame(height: 1)

                HStack(spacing: BTSpace.md) {
                    paletteHint("↩", "Run")
                    paletteHint("⌘K", "Toggle")
                    Spacer(minLength: 0)
                    Text("\(results.count) result\(results.count == 1 ? "" : "s")")
                        .font(BTTheme.fontCaption)
                        .foregroundStyle(BTTheme.textMuted)
                }
                .padding(.horizontal, BTSpace.md)
                .frame(height: 30)
            }
            .frame(width: 560)
            .background(
                RoundedRectangle(cornerRadius: BTRadius.lg, style: .continuous)
                    .fill(BTTheme.chromeBase)
            )
            .overlay(
                RoundedRectangle(cornerRadius: BTRadius.lg, style: .continuous)
                    .strokeBorder(BTTheme.hairlineStrong, lineWidth: 1)
            )
            .clipShape(RoundedRectangle(cornerRadius: BTRadius.lg, style: .continuous))
            .shadow(color: .black.opacity(0.55), radius: 34, y: 12)
            .onAppear { paletteFocused = true }
        }
        .onExitCommand { dismissPalette() }
    }

    private func paletteRow(_ item: FocusPaletteItem, index: Int) -> some View {
        let selected = index == paletteSelection
        return Button {
            paletteSelection = index
            item.run()
            dismissPalette()
        } label: {
            HStack(spacing: BTSpace.sm) {
                Image(systemName: item.symbol)
                    .font(.system(size: 11.5, weight: .medium))
                    .foregroundStyle(selected ? BTTheme.accentAmber : BTTheme.textSecondary)
                    .frame(width: 18)

                VStack(alignment: .leading, spacing: 1) {
                    Text(item.title)
                        .font(.system(size: 12, weight: selected ? .semibold : .regular))
                        .foregroundStyle(BTTheme.textPrimary)
                        .lineLimit(1)
                    Text(item.subtitle)
                        .font(BTTheme.fontCaption)
                        .foregroundStyle(BTTheme.textMuted)
                        .lineLimit(1)
                }

                Spacer(minLength: BTSpace.sm)

                if let badge = item.badge {
                    DarkroomBadge(
                        badge,
                        tint: badge == "Action" || badge == "On" ? BTTheme.accentAmber : BTTheme.accentCyan
                    )
                }
            }
            .padding(.horizontal, BTSpace.sm)
            .frame(height: 38)
            .background(
                RoundedRectangle(cornerRadius: BTRadius.md)
                    .fill(selected ? BTTheme.controlSurface : Color.clear)
            )
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
    }

    private func paletteHint(_ key: String, _ label: String) -> some View {
        HStack(spacing: 3) {
            Text(key)
                .font(BTTheme.fontBadge)
                .foregroundStyle(BTTheme.textSecondary)
                .padding(.horizontal, 4)
                .padding(.vertical, 1.5)
                .background(RoundedRectangle(cornerRadius: 3).fill(BTTheme.controlSurface))
            Text(label)
                .font(BTTheme.fontCaption)
                .foregroundStyle(BTTheme.textMuted)
        }
    }

    private func runSelectedPaletteItem() {
        let results = paletteResults
        guard results.indices.contains(paletteSelection) else {
            if let first = results.first {
                first.run()
                dismissPalette()
            }
            return
        }
        results[paletteSelection].run()
        dismissPalette()
    }

    private func dismissPalette() {
        paletteQuery = ""
        paletteSelection = 0
        showCommandPalette = false
    }

    // MARK: Shared Helpers

    private func binding(op: String, instance: Int = 0, key: String, fallback: Double) -> Binding<Double> {
        Binding(
            get: { doc.paramDouble(op: op, instance: instance, key: key, fallback: fallback) },
            set: { doc.setParam(op: op, instance: instance, key: key, value: .double($0)) }
        )
    }

    private var coalesceHandler: (Bool) -> Void {
        { editing in
            if editing { doc.beginCoalescedEdit() } else { doc.endCoalescedEdit() }
        }
    }

    private func toneEqBinding(lowBands: Bool) -> Binding<Double> {
        Binding(
            get: {
                let bands = doc.paramArray(op: "toneequal", key: "ev", count: 9, fallback: 0.0)
                return lowBands
                    ? (bands[0] + bands[1] + bands[2]) / 3.0
                    : (bands[6] + bands[7] + bands[8]) / 3.0
            },
            set: { newValue in
                var bands = doc.paramArray(op: "toneequal", key: "ev", count: 9, fallback: 0.0)
                let targets = lowBands ? [0, 1, 2] : [6, 7, 8]
                for index in targets where bands.indices.contains(index) {
                    bands[index] = min(2.0, max(-2.0, newValue))
                }
                doc.setParam(op: "toneequal", key: "ev", value: .array(bands.map { JSONVal.double($0) }))
            }
        )
    }

    private func displayName(for op: String) -> String {
        ModuleCatalog.spec(for: op)?.displayName ?? op
    }

    private func sectionLabel(_ text: String) -> some View {
        Text(text.uppercased())
            .font(BTTheme.fontSection)
            .tracking(0.8)
            .foregroundStyle(BTTheme.textSecondary)
    }

    private func subSectionLabel(_ text: String) -> some View {
        Text(text)
            .font(BTTheme.fontLabel)
            .foregroundStyle(BTTheme.textSecondary)
    }

    // MARK: Panels

    private func presentMatchLook() {
        let panel = NSOpenPanel()
        panel.canChooseFiles = true
        panel.canChooseDirectories = false
        panel.allowsMultipleSelection = false
        panel.prompt = "Match"
        panel.message = "Choose a reference image to copy its look"
        guard panel.runModal() == .OK, let url = panel.url else { return }
        doc.runMatchLook(refURL: url, impact: Float(autoImpact))
    }

    private func presentSaveGrade() {
        let panel = NSSavePanel()
        panel.canCreateDirectories = true
        panel.nameFieldStringValue = defaultBaseName() + ".btgrade"
        panel.prompt = "Save"
        panel.message = "Save a native Blazingtable .btgrade grade sidecar"
        guard panel.runModal() == .OK, let url = panel.url else { return }
        doc.saveGrade(to: url)
    }

    private func presentExportFull() {
        let panel = NSSavePanel()
        panel.canCreateDirectories = true
        panel.nameFieldStringValue = defaultBaseName() + ".tiff"
        panel.prompt = "Export"
        panel.message = "Export full resolution"
        guard panel.runModal() == .OK, let url = panel.url else { return }
        let bpp = url.pathExtension.lowercased() == "png" || url.pathExtension.lowercased() == "tiff" ? 16 : 8
        doc.exportFull(to: url, quality: 95, bpp: bpp)
    }

    private func presentExportHdr() {
        let panel = NSSavePanel()
        panel.canCreateDirectories = true
        panel.nameFieldStringValue = defaultBaseName() + "_hdr.heic"
        panel.prompt = "Export HDR"
        panel.message = "Export an ISO 21496-1 adaptive HDR gain map"
        guard panel.runModal() == .OK, let url = panel.url else { return }
        doc.exportHdrGainMap(to: url, headroom: doc.hdrHeadroomEv, quality: 95)
    }

    private func defaultBaseName() -> String {
        guard let url = doc.currentPhotoURL else { return "blazingtable_export" }
        return url.deletingPathExtension().lastPathComponent
    }
}



