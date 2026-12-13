import SwiftUI
import AppKit

// MARK: - Dock Intent (7 Canvas-First Verbs)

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

    var accent: Color {
        switch self {
        case .aiMask: return BTTheme.accentCyan
        default:      return BTTheme.accentAmber
        }
    }

    var hint: String {
        switch self {
        case .auto:    return "One-click Auto-Grade and Match Look"
        case .light:   return "Exposure, contrast, shadows and highlights"
        case .color:   return "White balance, vibrance and color grading"
        case .aiMask:  return "Subject, sky, skin and click-on-canvas masks"
        case .crop:    return "On-canvas crop and straighten"
        case .detail:  return "Denoise, sharpen and haze removal"
        case .catalog: return "Every one of the 46 native Metal IOPs"
        }
    }
}

// MARK: - Direct-Scrub Speed Chips

fileprivate enum ApertureScrubChip: String, CaseIterable, Identifiable {
    case exposure, contrast, shadows, highlights, saturation

    var id: String { rawValue }

    var title: String {
        switch self {
        case .exposure:   return "Exposure"
        case .contrast:   return "Contrast"
        case .shadows:    return "Shadows"
        case .highlights: return "Highlights"
        case .saturation: return "Saturation"
        }
    }

    var unit: String {
        switch self {
        case .exposure, .shadows, .highlights: return " EV"
        default: return ""
        }
    }

    var precision: Int {
        switch self {
        case .exposure: return 2
        case .contrast, .saturation: return 2
        case .shadows, .highlights: return 2
        }
    }

    /// Value change per vertical point of drag.
    var sensitivity: Double {
        switch self {
        case .exposure:   return 0.006
        case .contrast:   return 0.008
        case .shadows:    return 0.008
        case .highlights: return 0.008
        case .saturation: return 0.006
        }
    }
}

// MARK: - Aperture (Canvas-First Direct Manipulation Studio)

// MARK: - Canvas Color Deck

fileprivate enum ApertureColorDeck: String, CaseIterable, Identifiable {
    case wheels, hsl

    var id: String { rawValue }

    var title: String {
        switch self {
        case .wheels: return "Wheels"
        case .hsl:    return "HSL"
        }
    }

    var symbol: String {
        switch self {
        case .wheels: return "circle.grid.cross"
        case .hsl:    return "paintpalette"
        }
    }
}

public struct ApertureCanvasPrototype: View {
    @Bindable var doc: PipeDocument

    @State private var studioPanel = 0
    @State private var activeIntent: ApertureIntent?
    @State private var showScopePill: Bool = true
    @State private var catalogQuery: String = ""
    @State private var expandedOp: String?
    @State private var autoImpact: Double = 1.0
    @State private var showToneCurve: Bool = false
    @State private var colorDeck: ApertureColorDeck = .wheels

    // Direct canvas scrubbing
    @State private var scrubChip: ApertureScrubChip = .exposure
    @State private var scrubStartValue: Double?
    @State private var scrubLiveValue: Double?
    @State private var isScrubbing: Bool = false

    // Mask layer selection
    @State private var selectedMaskInstance: Int?

    public init(doc: PipeDocument) {
        self._doc = Bindable(doc)
    }

    // MARK: Layout Constants

    private let cardWidth: CGFloat = 344
    private let dockHeight: CGFloat = 50
    private let filmstripHeight: CGFloat = 96

    private var bottomInset: CGFloat {
        BTSpace.lg + dockHeight + (doc.showFilmstrip ? filmstripHeight + BTSpace.sm : 0)
    }

    // MARK: Body

    public var body: some View {
        ZStack {
            BTTheme.canvasWell.ignoresSafeArea()

            DarkroomCanvasContainer(doc: doc)

            if doc.directCanvasScrubMode && doc.currentPhotoURL != nil {
                directScrubLayer
            }

            // Floating top-right scope & display pill
            VStack(spacing: 0) {
                HStack(spacing: 0) {
                    Spacer(minLength: 0)
                    scopeAndDisplayPill
                }
                Spacer(minLength: 0)
            }
            .padding(.horizontal, BTSpace.lg + BTSpace.xs)
            .padding(.top, BTSpace.lg)

            // Floating inspector card + dock + filmstrip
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

                if doc.directCanvasScrubMode {
                    scrubChipBar
                }

                dockBar

                if doc.showFilmstrip {
                    filmstrip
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
        .onChange(of: doc.currentPhotoURL) { _, _ in
            selectedMaskInstance = nil
        }
    }

    // MARK: Top-Right Scope & Display Pill

    private var scopeAndDisplayPill: some View {
        VStack(alignment: .trailing, spacing: BTSpace.sm) {
            HStack(spacing: BTSpace.xs) {
                if showScopePill {
                    LiveScopeView(histogram: doc.histogram, height: 62, showHeader: true)
                        .frame(width: 236)
                        .clipShape(RoundedRectangle(cornerRadius: BTRadius.md))
                }
                glassToggle("waveform.path.ecg", isOn: showScopePill, tint: BTTheme.accentAmber, hint: "Collapse scopes") {
                    showScopePill.toggle()
                }
            }
            .padding(6)
            .background(glassPillBackground)

            // Every glyph below is a guaranteed macOS 15 SF Symbol with an explicit, high-contrast tint.
            HStack(spacing: BTSpace.xs) {
                glassToggle("sparkles", isOn: doc.edrEnabled, tint: BTTheme.accentAmber, hint: "EDR extended-range display") {
                    doc.edrEnabled.toggle()
                    doc.applyDisplayOptions()
                }
                glassToggle("exclamationmark.triangle", isOn: doc.clippingZebras, tint: BTTheme.accentAmber, hint: "Clipping zebras (J)") {
                    doc.clippingZebras.toggle()
                    doc.applyDisplayOptions()
                }
                glassToggle("rectangle.split.2x1", isOn: doc.compareMode == .splitWipe, tint: BTTheme.accentAmber, hint: "Split wipe compare") {
                    doc.compareMode = (doc.compareMode == .splitWipe) ? .off : .splitWipe
                }
                glassToggle("rectangle.split.2x1", isOn: doc.compareMode == .sideBySide, tint: BTTheme.accentAmber, hint: "Side-by-side original") {
                    doc.compareMode = doc.compareMode == .sideBySide ? .off : .sideBySide
                }
                glassToggle("camera.aperture", isOn: doc.autoLensEnabled, tint: BTTheme.accentAmber, hint: "Auto lens correction") {
                    doc.autoLensEnabled.toggle()
                    doc.applyDisplayOptions()
                }
                glassToggle("slider.horizontal.3", isOn: studioPanel == 0, tint: BTTheme.accentAmber, hint: "Sliders") { studioPanel = 0 }
                glassToggle("point.topleft.down.curvedto.point.bottomright.up", isOn: studioPanel == 1, tint: BTTheme.accentAmber, hint: "Branch graph") { studioPanel = studioPanel == 1 ? 0 : 1 }
                glassToggle("list.bullet.rectangle", isOn: studioPanel == 2, tint: BTTheme.accentAmber, hint: "AI edit ledger") { studioPanel = studioPanel == 2 ? 0 : 2 }
                glassToggle("film", isOn: doc.showFilmstrip, tint: BTTheme.accentAmber, hint: "Filmstrip (F)") {
                    doc.showFilmstrip.toggle()
                }
            }
            .padding(6)
            .background(glassPillBackground)
        }
    }

    private func glassToggle(_ symbol: String, isOn: Bool, tint: Color, hint: String, action: @escaping () -> Void) -> some View {
        CompactIconToggle(
            systemImage: symbol,
            isOn: isOn,
            tint: isOn ? tint : BTTheme.textPrimary,
            helpText: hint,
            action: action
        )
    }

    private var glassPillBackground: some View {
        RoundedRectangle(cornerRadius: BTRadius.lg)
            .fill(BTTheme.chromeBase.opacity(0.82))
            .background(
                RoundedRectangle(cornerRadius: BTRadius.lg)
                    .fill(.ultraThinMaterial)
            )
            .overlay(
                RoundedRectangle(cornerRadius: BTRadius.lg)
                    .strokeBorder(BTTheme.hairline, lineWidth: 0.75)
            )
            .shadow(color: .black.opacity(0.35), radius: 14, y: 4)
    }

    // MARK: Floating Bottom Glass Dock

    private var dockBar: some View {
        HStack(spacing: BTSpace.xs) {
            ForEach(ApertureIntent.allCases) { intent in
                dockButton(intent)
            }

            Rectangle()
                .fill(BTTheme.hairline)
                .frame(width: 1, height: 20)
                .padding(.horizontal, 2)

            dockButton(
                title: "Direct Scrub",
                symbol: "hand.draw",
                isActive: doc.directCanvasScrubMode,
                accent: BTTheme.accentCyan
            ) {
                doc.directCanvasScrubMode.toggle()
                if !doc.directCanvasScrubMode {
                    isScrubbing = false
                    scrubLiveValue = nil
                    scrubStartValue = nil
                }
            }
        }
        .padding(.horizontal, BTSpace.sm)
        .padding(.vertical, 5)
        .background(glassPillBackground)
    }

    private func dockButton(_ intent: ApertureIntent) -> some View {
        dockButton(
            title: intent.title,
            symbol: intent.symbol,
            isActive: activeIntent == intent,
            accent: intent.accent
        ) {
            activeIntent = (activeIntent == intent) ? nil : intent
        }
    }

    private func dockButton(
        title: String,
        symbol: String,
        isActive: Bool,
        accent: Color,
        action: @escaping () -> Void
    ) -> some View {
        Button(action: action) {
            HStack(spacing: 5) {
                Image(systemName: symbol)
                    .font(.system(size: 12, weight: .medium))
                Text(title)
                    .font(.system(size: 11.5, weight: isActive ? .semibold : .medium))
            }
            .foregroundStyle(isActive ? accent : BTTheme.textSecondary)
            .padding(.horizontal, 10)
            .frame(height: 34)
            .background(
                RoundedRectangle(cornerRadius: BTRadius.md)
                    .fill(isActive ? accent.opacity(0.16) : Color.clear)
            )
            .overlay(
                RoundedRectangle(cornerRadius: BTRadius.md)
                    .strokeBorder(isActive ? accent.opacity(0.42) : Color.clear, lineWidth: 0.75)
            )
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .help(title)
    }

    // MARK: Direct Scrub

    private var scrubChipBar: some View {
        HStack(spacing: BTSpace.xs) {
            Image(systemName: "arrow.up.and.down")
                .font(.system(size: 10, weight: .semibold))
                .foregroundStyle(BTTheme.textMuted)

            ForEach(ApertureScrubChip.allCases) { chip in
                let active = scrubChip == chip
                Button {
                    scrubChip = chip
                } label: {
                    Text(chip.title)
                        .font(.system(size: 11, weight: active ? .semibold : .regular))
                        .foregroundStyle(active ? BTTheme.accentCyan : BTTheme.textSecondary)
                        .padding(.horizontal, 8)
                        .frame(height: 24)
                        .background(
                            Capsule().fill(active ? BTTheme.accentCyan.opacity(0.16) : Color.clear)
                        )
                        .overlay(
                            Capsule().strokeBorder(active ? BTTheme.accentCyan.opacity(0.42) : BTTheme.hairline, lineWidth: 0.75)
                        )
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
                        let base = scrubStartValue ?? currentScrubValue()
                        let next = clampScrub(base - Double(value.translation.height) * scrubChip.sensitivity)
                        applyScrubValue(next)
                        scrubLiveValue = next
                    }
                    .onEnded { _ in
                        doc.endCoalescedEdit()
                        isScrubbing = false
                        scrubStartValue = nil
                        scrubLiveValue = nil
                    }
            )
    }

    private func currentScrubValue() -> Double {
        switch scrubChip {
        case .exposure:
            return doc.paramDouble(op: "exposure", key: "exposure", fallback: 0.0)
        case .contrast:
            return doc.paramDouble(op: "colorbalancergb", key: "contrast", fallback: 0.08)
        case .shadows:
            let bands = doc.paramArray(op: "toneequal", key: "ev", count: 9, fallback: 0.0)
            return (bands[0] + bands[1] + bands[2]) / 3.0
        case .highlights:
            let bands = doc.paramArray(op: "toneequal", key: "ev", count: 9, fallback: 0.0)
            return (bands[6] + bands[7] + bands[8]) / 3.0
        case .saturation:
            return doc.paramDouble(op: "colorbalancergb", key: "saturation_global", fallback: 0.0)
        }
    }

    private func clampScrub(_ value: Double) -> Double {
        switch scrubChip {
        case .exposure:            return min(5.0, max(-5.0, value))
        case .contrast:            return min(0.6, max(-0.5, value))
        case .shadows, .highlights: return min(2.0, max(-2.0, value))
        case .saturation:          return min(1.0, max(-1.0, value))
        }
    }

    private func applyScrubValue(_ value: Double) {
        switch scrubChip {
        case .exposure:
            doc.setParam(op: "exposure", key: "exposure", value: .double(value))
        case .contrast:
            doc.setParam(op: "colorbalancergb", key: "contrast", value: .double(value))
        case .shadows:
            var bands = doc.paramArray(op: "toneequal", key: "ev", count: 9, fallback: 0.0)
            bands[0] = value
            bands[1] = value
            bands[2] = value
            doc.setParam(op: "toneequal", key: "ev", value: .array(bands.map { JSONVal.double($0) }))
        case .highlights:
            var bands = doc.paramArray(op: "toneequal", key: "ev", count: 9, fallback: 0.0)
            bands[6] = value
            bands[7] = value
            bands[8] = value
            doc.setParam(op: "toneequal", key: "ev", value: .array(bands.map { JSONVal.double($0) }))
        case .saturation:
            doc.setParam(op: "colorbalancergb", key: "saturation_global", value: .double(value))
        }
    }

    private func scrubValuePill(_ value: Double) -> some View {
        let text = String(format: "%.2f%@", value, scrubChip.unit)
        return VStack(spacing: 2) {
            Text(scrubChip.title)
                .font(BTTheme.fontCaption)
                .foregroundStyle(BTTheme.textSecondary)
            Text(value > 0 && !scrubChip.unit.isEmpty ? "+\(text)" : text)
                .font(BTTheme.fontNumeric)
                .foregroundStyle(BTTheme.textPrimary)
                .monospacedDigit()
        }
        .padding(.horizontal, BTSpace.md)
        .padding(.vertical, BTSpace.sm)
        .background(
            RoundedRectangle(cornerRadius: BTRadius.md)
                .fill(BTTheme.chromeBase.opacity(0.92))
                .overlay(
                    RoundedRectangle(cornerRadius: BTRadius.md)
                        .strokeBorder(BTTheme.accentCyan.opacity(0.45), lineWidth: 0.75)
                )
        )
        .shadow(color: .black.opacity(0.4), radius: 12, y: 3)
        .allowsHitTesting(false)
    }

    // MARK: Collapsible Magnetic Filmstrip

    private var filmstrip: some View {
        let items = doc.filteredPhotos
        return ZStack {
            glassPillBackground

            if items.isEmpty {
                HStack(spacing: BTSpace.sm) {
                    Image(systemName: "photo.on.rectangle.angled")
                        .font(.system(size: 13))
                        .foregroundStyle(BTTheme.textMuted)
                    Text("No photos in folder")
                        .font(BTTheme.fontCaption)
                        .foregroundStyle(BTTheme.textMuted)
                    Button("Open Folder…") {
                        presentOpenFolder()
                    }
                    .buttonStyle(.plain)
                    .font(BTTheme.fontLabel)
                    .foregroundStyle(BTTheme.accentAmber)
                }
            } else {
                ScrollView(.horizontal, showsIndicators: false) {
                    LazyHStack(spacing: BTSpace.sm) {
                        ForEach(items) { photo in
                            filmstripCell(photo)
                        }
                    }
                    .padding(.horizontal, BTSpace.md)
                    .padding(.vertical, BTSpace.sm)
                }
            }
        }
    }

    private func filmstripCell(_ photo: CullPhotoItem) -> some View {
        let selected = photo.url == doc.currentPhotoURL
        return Button {
            doc.openURL(photo.url)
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
                                    .font(.system(size: 14))
                                    .foregroundStyle(BTTheme.textMuted)
                            )
                    }
                }
                .frame(width: 74, height: 56)
                .clipShape(RoundedRectangle(cornerRadius: BTRadius.sm))

                Circle()
                    .fill(pickColor(photo.pickFlag))
                    .frame(width: 7, height: 7)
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

    private func presentOpenFolder() {
        let panel = NSOpenPanel()
        panel.canChooseDirectories = true
        panel.canChooseFiles = true
        panel.allowsMultipleSelection = false
        panel.prompt = "Open"
        panel.message = "Choose a RAW folder or a single image"
        guard panel.runModal() == .OK, let url = panel.url else { return }
        if (try? url.resourceValues(forKeys: [.isDirectoryKey]))?.isDirectory == true {
            doc.loadFolder(url)
            doc.showFilmstrip = true
        } else {
            doc.loadPhoto(url)
        }
    }

    // MARK: Inspector Card Shell

    private func inspectorCard(for intent: ApertureIntent) -> some View {
        VStack(spacing: 0) {
            HStack(spacing: BTSpace.sm) {
                Image(systemName: intent.symbol)
                    .font(.system(size: 12, weight: .semibold))
                    .foregroundStyle(intent.accent)
                Text(intent.title)
                    .font(.system(size: 12, weight: .semibold))
                    .foregroundStyle(BTTheme.textPrimary)
                Spacer(minLength: 0)
                Button {
                    activeIntent = nil
                } label: {
                    Image(systemName: "xmark")
                        .font(.system(size: 9.5, weight: .bold))
                        .foregroundStyle(BTTheme.textSecondary)
                        .frame(width: 20, height: 20)
                        .contentShape(Rectangle())
                }
                .buttonStyle(.plain)
                .help("Dismiss (pure canvas)")
            }
            .padding(.horizontal, BTSpace.md)
            .padding(.top, BTSpace.md)
            .padding(.bottom, BTSpace.sm)

            Rectangle()
                .fill(BTTheme.hairline)
                .frame(height: 0.75)

            ScrollView(.vertical, showsIndicators: false) {
                VStack(alignment: .leading, spacing: BTSpace.md) {
                    switch intent {
                    case .auto:    autoPanel
                    case .light:   lightPanel
                    case .color:   colorPanel
                    case .aiMask:  aiMaskPanel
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
        .background(
            RoundedRectangle(cornerRadius: BTRadius.lg)
                .fill(BTTheme.panelSurface.opacity(0.9))
                .background(
                    RoundedRectangle(cornerRadius: BTRadius.lg)
                        .fill(.ultraThinMaterial)
                )
                .overlay(
                    RoundedRectangle(cornerRadius: BTRadius.lg)
                        .strokeBorder(BTTheme.hairline, lineWidth: 0.75)
                )
                .shadow(color: .black.opacity(0.45), radius: 22, y: 8)
        )
        .padding(.bottom, bottomInset)
    }

    // MARK: Auto Panel

    private var autoPanel: some View {
        VStack(alignment: .leading, spacing: BTSpace.md) {
            primaryButton("Auto-Grade", symbol: "wand.and.stars") {
                doc.runAutoGrade(impact: Float(autoImpact))
            }

            OpticalSlider(
                label: "Grade Impact",
                value: $autoImpact,
                range: 0.0...1.0,
                defaultValue: 1.0,
                unit: "%",
                precision: 0
            )

            secondaryButton("Match Look…", symbol: "square.on.square.dashed") {
                presentMatchLook()
            }

            if let spec = ModuleCatalog.spec(for: "agx") {
                cardSectionLabel("Look Presets")
                presetPills(spec: spec, instance: 0)
            }

            cardSectionLabel("Active Pipeline")
            HStack(spacing: BTSpace.xs) {
                ForEach(doc.ops.filter { $0.enabled }) { item in
                    DarkroomBadge(displayName(for: item.op), tint: BTTheme.textSecondary)
                }
            }
            .frame(maxWidth: .infinity, alignment: .leading)

            secondaryButton("Reset All Edits", symbol: "arrow.counterclockwise") {
                doc.resetEdits()
            }
        }
    }

    private func displayName(for op: String) -> String {
        ModuleCatalog.spec(for: op)?.displayName ?? op
    }

    private func presentMatchLook() {
        let panel = NSOpenPanel()
        panel.canChooseFiles = true
        panel.canChooseDirectories = false
        panel.allowsMultipleSelection = false
        panel.prompt = "Match"
        panel.message = "Choose a reference image or .btgrade sidecar"
        guard panel.runModal() == .OK, let url = panel.url else { return }
        doc.runMatchLook(refURL: url, impact: Float(autoImpact))
    }

    // MARK: Light Panel

    private var lightPanel: some View {
        VStack(alignment: .leading, spacing: BTSpace.md) {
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
                value: binding(op: "colorbalancergb", key: "contrast", fallback: 0.08),
                range: -0.5...0.6,
                defaultValue: 0.08,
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
                label: "Highlights",
                value: toneEqBinding(lowBands: false),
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

            cardSectionLabel("Tone Mapper")
            HStack(spacing: BTSpace.xs) {
                toneMapperChip("AgX", op: "agx")
                toneMapperChip("Sigmoid", op: "sigmoid")
                toneMapperChip("Filmic", op: "filmicrgb")
            }

            Button {
                withAnimation(.easeOut(duration: 0.14)) {
                    showToneCurve.toggle()
                }
            } label: {
                HStack(spacing: BTSpace.xs) {
                    Image(systemName: showToneCurve ? "chevron.down" : "chevron.right")
                        .font(.system(size: 8.5, weight: .bold))
                        .foregroundStyle(BTTheme.textMuted)
                        .frame(width: 10)
                    Image(systemName: "point.topleft.down.to.point.bottomright.curvepath")
                        .font(.system(size: 10.5, weight: .medium))
                        .foregroundStyle(BTTheme.textSecondary)
                    Text("TONE CURVE")
                        .font(BTTheme.fontSection)
                        .tracking(0.6)
                        .foregroundStyle(BTTheme.textSecondary)
                    Spacer(minLength: 0)
                }
                .contentShape(Rectangle())
            }
            .buttonStyle(.plain)
            .help("Draggable 9-band tone curve with histogram backdrop")

            if showToneCurve {
                InteractiveToneCurveView(doc: doc)
            }
        }
    }

    private func toneMapperChip(_ title: String, op: String) -> some View {
        let active = doc.activeToneMapper == op
        return Button {
            doc.setToneMapper(op)
        } label: {
            Text(title)
                .font(.system(size: 11, weight: active ? .semibold : .regular))
                .foregroundStyle(active ? BTTheme.canvasWell : BTTheme.textSecondary)
                .padding(.horizontal, 10)
                .frame(height: 24)
                .background(
                    Capsule().fill(active ? BTTheme.accentAmber : BTTheme.controlSurface)
                )
        }
        .buttonStyle(.plain)
    }

    // MARK: Color Panel

    private var colorPanel: some View {
        VStack(alignment: .leading, spacing: BTSpace.md) {
            OpticalSlider(
                label: "Temperature",
                value: binding(op: "channelmixerrgb", key: "temperature", fallback: 5003),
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

            HStack(spacing: 2) {
                ForEach(ApertureColorDeck.allCases) { deck in
                    let active = colorDeck == deck
                    Button {
                        withAnimation(.easeOut(duration: 0.12)) {
                            colorDeck = deck
                        }
                    } label: {
                        HStack(spacing: 4) {
                            Image(systemName: deck.symbol)
                                .font(.system(size: 9.5, weight: .semibold))
                            Text(deck.title)
                                .font(.system(size: 11, weight: active ? .semibold : .medium))
                                .lineLimit(1)
                                .fixedSize()
                        }
                        .foregroundStyle(active ? BTTheme.canvasWell : BTTheme.textSecondary)
                        .frame(maxWidth: .infinity)
                        .frame(height: 24)
                        .background(
                            RoundedRectangle(cornerRadius: BTRadius.sm)
                                .fill(active ? BTTheme.accentAmber : Color.clear)
                        )
                        .contentShape(Rectangle())
                    }
                    .buttonStyle(.plain)
                    .help(deck == .wheels ? "DaVinci-style 3-way / 4-way grading wheels" : "8-band HSL color equalizer")
                }
            }
            .padding(2)
            .background(RoundedRectangle(cornerRadius: BTRadius.md).fill(BTTheme.chromeBase))
            .overlay(RoundedRectangle(cornerRadius: BTRadius.md).strokeBorder(BTTheme.hairline, lineWidth: 0.75))

            switch colorDeck {
            case .wheels:
                FourWayColorWheelsView(doc: doc)
            case .hsl:
                VisualHSLEqualizerView(doc: doc)
            }
        }
    }

    // MARK: AI Mask Panel

    private var maskedLayers: [PipeOpInstance] {
        doc.ops.filter { $0.op == "exposure" && $0.instance >= 1 }
    }

    private var activeMaskInstance: Int? {
        if let sel = selectedMaskInstance, maskedLayers.contains(where: { $0.instance == sel }) {
            return sel
        }
        return maskedLayers.first?.instance
    }

    private var aiMaskPanel: some View {
        VStack(alignment: .leading, spacing: BTSpace.md) {
            cardSectionLabel("One-Click Mask")
            LazyVGrid(columns: [GridItem(.flexible(), spacing: BTSpace.xs), GridItem(.flexible(), spacing: BTSpace.xs)], spacing: BTSpace.xs) {
                maskButton("Subject", symbol: "person.fill", mode: "subject")
                maskButton("Sky", symbol: "cloud.sun.fill", mode: "sky")
                maskButton("Skin", symbol: "face.smiling", mode: "skin")
                maskButton("Background", symbol: "mountain.2.fill", mode: "background")
            }

            Button {
                doc.aiMaskPickMode.toggle()
            } label: {
                HStack(spacing: 5) {
                    Image(systemName: "hand.point.up.left")
                        .font(.system(size: 11, weight: .medium))
                    Text(doc.aiMaskPickMode ? "Click on Canvas… (active)" : "Click on Canvas…")
                        .font(.system(size: 11.5, weight: .medium))
                    Spacer(minLength: 0)
                }
                .foregroundStyle(doc.aiMaskPickMode ? BTTheme.canvasWell : BTTheme.textPrimary)
                .padding(.horizontal, BTSpace.sm)
                .frame(height: 30)
                .background(
                    RoundedRectangle(cornerRadius: BTRadius.md)
                        .fill(doc.aiMaskPickMode ? BTTheme.accentCyan : BTTheme.controlSurface)
                )
                .contentShape(Rectangle())
            }
            .buttonStyle(.plain)

            if !maskedLayers.isEmpty {
                cardSectionLabel("Mask Layers")
                VStack(spacing: BTSpace.xs) {
                    ForEach(maskedLayers) { layer in
                        maskLayerRow(layer)
                    }
                }
            }

            if let inst = activeMaskInstance {
                Rectangle().fill(BTTheme.hairline).frame(height: 0.75)
                cardSectionLabel("Mask Boost")
                OpticalSlider(
                    label: "Exposure Boost",
                    value: maskBoostBinding(instance: inst),
                    range: -4.0...4.0,
                    defaultValue: 0.0,
                    unit: " EV",
                    precision: 2,
                    onEditingChanged: coalesceHandler
                )

                Toggle(isOn: maskInvertBinding(instance: inst)) {
                    Text("Invert Mask")
                        .font(BTTheme.fontLabel)
                        .foregroundStyle(BTTheme.textSecondary)
                }
                .toggleStyle(.switch)
                .controlSize(.mini)
                .tint(BTTheme.accentCyan)

                if !doc.aiMaskPoints.isEmpty {
                    Text("\(doc.aiMaskPoints.count) pin\(doc.aiMaskPoints.count == 1 ? "" : "s") placed")
                        .font(BTTheme.fontCaption)
                        .foregroundStyle(BTTheme.textMuted)
                }
            }

            if doc.aiMaskPickMode && doc.aiMaskPoints.isEmpty {
                Text("Click anywhere on the photo to place an AI mask pin.")
                    .font(BTTheme.fontCaption)
                    .foregroundStyle(BTTheme.accentCyan)
            }
        }
    }

    private func maskButton(_ title: String, symbol: String, mode: String) -> some View {
        Button {
            doc.upsertAiMaskExposure(
                mode: mode,
                points: nil,
                boostEv: 0.55,
                invert: false
            )
            selectedMaskInstance = maskedLayers.last?.instance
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
                    .overlay(
                        RoundedRectangle(cornerRadius: BTRadius.md)
                            .strokeBorder(BTTheme.hairline, lineWidth: 0.75)
                    )
            )
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
    }

    private func maskLayerRow(_ layer: PipeOpInstance) -> some View {
        let isSelected = activeMaskInstance == layer.instance
        let mode = layer.mask?["ai"]?.objectValue?["mode"]?.stringValue ?? "subject"
        return HStack(spacing: BTSpace.xs) {
            Button {
                doc.setOpEnabled("exposure", instance: layer.instance, !layer.enabled)
            } label: {
                Image(systemName: layer.enabled ? "eye" : "eye.slash")
                    .font(.system(size: 10.5))
                    .foregroundStyle(layer.enabled ? BTTheme.accentCyan : BTTheme.textMuted)
                    .frame(width: 18)
            }
            .buttonStyle(.plain)

            Button {
                selectedMaskInstance = layer.instance
            } label: {
                VStack(alignment: .leading, spacing: 1) {
                    Text(layer.multiName.isEmpty ? mode.capitalized : layer.multiName)
                        .font(.system(size: 11, weight: .medium))
                        .foregroundStyle(isSelected ? BTTheme.textPrimary : BTTheme.textSecondary)
                    Text(mode.uppercased())
                        .font(BTTheme.fontBadge)
                        .foregroundStyle(BTTheme.textMuted)
                }
                .frame(maxWidth: .infinity, alignment: .leading)
                .contentShape(Rectangle())
            }
            .buttonStyle(.plain)

            Button {
                doc.removeInstance(op: "exposure", instance: layer.instance)
                if selectedMaskInstance == layer.instance {
                    selectedMaskInstance = nil
                }
            } label: {
                Image(systemName: "trash")
                    .font(.system(size: 10))
                    .foregroundStyle(BTTheme.textMuted)
                    .frame(width: 18)
            }
            .buttonStyle(.plain)
        }
        .padding(.horizontal, BTSpace.sm)
        .frame(height: 32)
        .background(
            RoundedRectangle(cornerRadius: BTRadius.md)
                .fill(isSelected ? BTTheme.accentCyan.opacity(0.12) : BTTheme.panelSurface)
                .overlay(
                    RoundedRectangle(cornerRadius: BTRadius.md)
                        .strokeBorder(isSelected ? BTTheme.accentCyan.opacity(0.4) : BTTheme.hairline, lineWidth: 0.75)
                )
        )
    }

    private func maskBoostBinding(instance: Int) -> Binding<Double> {
        Binding(
            get: { doc.paramDouble(op: "exposure", instance: instance, key: "exposure", fallback: 0.55) },
            set: { doc.setParam(op: "exposure", instance: instance, key: "exposure", value: .double($0)) }
        )
    }

    private func maskInvertBinding(instance: Int) -> Binding<Bool> {
        Binding(
            get: {
                doc.ops.first { $0.op == "exposure" && $0.instance == instance }?
                    .mask?["invert"]?.boolValue ?? false
            },
            set: { newValue in
                let current = doc.ops.first { $0.op == "exposure" && $0.instance == instance }
                let mode = current?.mask?["ai"]?.objectValue?["mode"]?.stringValue ?? "subject"
                let boost = current?.params["exposure"]?.doubleValue ?? 0.55
                doc.upsertAiMaskExposure(
                    mode: mode,
                    points: doc.aiMaskPoints,
                    boostEv: boost,
                    invert: newValue
                )
            }
        )
    }

    // MARK: Crop Panel

    private var cropPanel: some View {
        VStack(alignment: .leading, spacing: BTSpace.md) {
            Button {
                doc.setCropMode(!doc.cropModeActive)
            } label: {
                HStack(spacing: 6) {
                    Image(systemName: "crop")
                        .font(.system(size: 12, weight: .medium))
                    Text(doc.cropModeActive ? "Crop Active — Done" : "Interactive Crop")
                        .font(.system(size: 11.5, weight: .semibold))
                    Spacer(minLength: 0)
                }
                .foregroundStyle(doc.cropModeActive ? BTTheme.canvasWell : BTTheme.textPrimary)
                .padding(.horizontal, BTSpace.sm)
                .frame(height: 30)
                .background(
                    RoundedRectangle(cornerRadius: BTRadius.md)
                        .fill(doc.cropModeActive ? BTTheme.accentAmber : BTTheme.controlSurface)
                )
                .contentShape(Rectangle())
            }
            .buttonStyle(.plain)

            Text(doc.cropModeActive
                 ? "Drag the corner handles on the photo. The 3:2 / 4:5 / 16:9 / 1:1 pills sit at the bottom of the canvas."
                 : "Turn on to reveal on-canvas crop handles, rule-of-thirds guides and aspect pills.")
                .font(BTTheme.fontCaption)
                .foregroundStyle(BTTheme.textMuted)
                .fixedSize(horizontal: false, vertical: true)

            OpticalSlider(
                label: "Straighten",
                value: binding(op: "ashift", key: "rotation", fallback: 0.0),
                range: -45.0...45.0,
                defaultValue: 0.0,
                unit: "°",
                precision: 2,
                onEditingChanged: coalesceHandler
            )

            cardSectionLabel("Aspect Ratio")
            HStack(spacing: BTSpace.xs) {
                aspectChip("Free", ratio: nil)
                aspectChip("3:2", ratio: 3.0 / 2.0)
                aspectChip("4:5", ratio: 4.0 / 5.0)
                aspectChip("16:9", ratio: 16.0 / 9.0)
                aspectChip("1:1", ratio: 1.0)
            }

            secondaryButton("Reset Crop", symbol: "arrow.counterclockwise") {
                doc.setParam(op: "crop", key: "cx", value: .double(0.0))
                doc.setParam(op: "crop", key: "cy", value: .double(0.0))
                doc.setParam(op: "crop", key: "cw", value: .double(1.0))
                doc.setParam(op: "crop", key: "ch", value: .double(1.0))
            }

            if let spec = ModuleCatalog.spec(for: "ashift") {
                DisclosureGroup {
                    ApertureModuleEditor(doc: doc, spec: spec, instance: 0, showHeader: false)
                } label: {
                    cardSectionLabel("Perspective & Keystone")
                }
            }
        }
    }

    private func aspectChip(_ title: String, ratio: Double?) -> some View {
        Button {
            applyAspect(ratio)
        } label: {
            Text(title)
                .font(.system(size: 10.5, weight: .medium))
                .foregroundStyle(BTTheme.textSecondary)
                .padding(.horizontal, 7)
                .frame(height: 22)
                .background(
                    Capsule().fill(BTTheme.controlSurface)
                )
                .overlay(
                    Capsule().strokeBorder(BTTheme.hairline, lineWidth: 0.75)
                )
        }
        .buttonStyle(.plain)
    }

    private func applyAspect(_ ratio: Double?) {
        doc.beginCoalescedEdit()
        defer { doc.endCoalescedEdit() }
        guard let ratio else {
            doc.setParam(op: "crop", key: "cx", value: .double(0.0))
            doc.setParam(op: "crop", key: "cy", value: .double(0.0))
            doc.setParam(op: "crop", key: "cw", value: .double(1.0))
            doc.setParam(op: "crop", key: "ch", value: .double(1.0))
            return
        }
        let imageAspect = doc.displayAspectRatio
        var cw = 1.0
        var ch = 1.0
        if imageAspect > ratio {
            cw = min(1.0, ratio / max(0.0001, imageAspect))
        } else {
            ch = min(1.0, imageAspect / max(0.0001, ratio))
        }
        doc.setParam(op: "crop", key: "cw", value: .double(cw))
        doc.setParam(op: "crop", key: "ch", value: .double(ch))
        doc.setParam(op: "crop", key: "cx", value: .double((1.0 - cw) * 0.5))
        doc.setParam(op: "crop", key: "cy", value: .double((1.0 - ch) * 0.5))
    }

    // MARK: Detail Panel

    private var detailPanel: some View {
        VStack(alignment: .leading, spacing: BTSpace.md) {
            if let spec = ModuleCatalog.spec(for: "ai_raw_denoise") {
                moduleGroup(title: "AI Raw Denoise", spec: spec, expanded: true)
            }
            if let spec = ModuleCatalog.spec(for: "ai_denoise") {
                moduleGroup(title: "AI RGB Denoise", spec: spec, expanded: true)
            }
            if let spec = ModuleCatalog.spec(for: "diffuse") {
                moduleGroup(title: "Diffuse / Sharpen", spec: spec, expanded: true)
            }
            if let spec = ModuleCatalog.spec(for: "hazeremoval") {
                moduleGroup(title: "Haze Removal", spec: spec, expanded: false)
            }
        }
    }

    private func moduleGroup(title: String, spec: ModuleSpec, expanded: Bool) -> some View {
        DisclosureGroup(
            isExpanded: Binding(
                get: { expandedOp == spec.op || expanded },
                set: { if expanded { expandedOp = $0 ? spec.op : nil } }
            )
        ) {
            ApertureModuleEditor(doc: doc, spec: spec, instance: 0, showHeader: false)
        } label: {
            HStack(spacing: BTSpace.xs) {
                Text(title)
                    .font(.system(size: 11, weight: .semibold))
                    .foregroundStyle(BTTheme.textPrimary)
                Spacer(minLength: 0)
                if doc.isOpEnabled(spec.op) {
                    Circle()
                        .fill(BTTheme.accentAmber)
                        .frame(width: 4, height: 4)
                }
            }
        }
    }

    // MARK: All 46 Catalog Panel

    private var catalogPanel: some View {
        let results = ModuleCatalog.search(catalogQuery)
        return VStack(alignment: .leading, spacing: BTSpace.sm) {
            HStack(spacing: BTSpace.xs) {
                Image(systemName: "magnifyingglass")
                    .font(.system(size: 11))
                    .foregroundStyle(BTTheme.textMuted)
                TextField("Search 46 tools", text: $catalogQuery)
                    .textFieldStyle(.plain)
                    .font(.system(size: 11.5))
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
                    .fill(BTTheme.controlSurface)
            )

            if results.isEmpty {
                Text("No tool matches “\(catalogQuery)”.")
                    .font(BTTheme.fontCaption)
                    .foregroundStyle(BTTheme.textMuted)
            } else {
                VStack(spacing: 2) {
                    ForEach(results) { spec in
                        catalogRow(spec)
                    }
                }
            }
        }
    }

    private func catalogRow(_ spec: ModuleSpec) -> some View {
        let expanded = expandedOp == spec.op
        return VStack(alignment: .leading, spacing: BTSpace.xs) {
            Button {
                expandedOp = expanded ? nil : spec.op
            } label: {
                HStack(spacing: BTSpace.xs) {
                    Button {
                        doc.setOpEnabled(spec.op, !doc.isOpEnabled(spec.op))
                    } label: {
                        Circle()
                            .fill(doc.isOpEnabled(spec.op) ? BTTheme.accentAmber : BTTheme.textMuted.opacity(0.5))
                            .frame(width: 6, height: 6)
                    }
                    .buttonStyle(.plain)

                    Text(spec.displayName)
                        .font(.system(size: 11.5, weight: .medium))
                        .foregroundStyle(BTTheme.textPrimary)
                        .lineLimit(1)

                    Spacer(minLength: 0)

                    DarkroomBadge(spec.technicalName, tint: BTTheme.textMuted)

                    Image(systemName: expanded ? "chevron.down" : "chevron.right")
                        .font(.system(size: 8.5, weight: .semibold))
                        .foregroundStyle(BTTheme.textMuted)
                }
                .contentShape(Rectangle())
            }
            .buttonStyle(.plain)

            if expanded {
                Text(spec.summary)
                    .font(BTTheme.fontCaption)
                    .foregroundStyle(BTTheme.textMuted)
                    .fixedSize(horizontal: false, vertical: true)

                ApertureModuleEditor(doc: doc, spec: spec, instance: 0, showHeader: false)
            }
        }
        .padding(BTSpace.sm)
        .background(
            RoundedRectangle(cornerRadius: BTRadius.md)
                .fill(expanded ? BTTheme.controlSurface.opacity(0.6) : Color.clear)
        )
    }

    // MARK: Shared Card Pieces

    private func cardSectionLabel(_ text: String) -> some View {
        Text(text.uppercased())
            .font(BTTheme.fontSection)
            .tracking(0.6)
            .foregroundStyle(BTTheme.textSecondary)
    }

    private func primaryButton(_ title: String, symbol: String, action: @escaping () -> Void) -> some View {
        Button(action: action) {
            HStack(spacing: 6) {
                Image(systemName: symbol)
                    .font(.system(size: 12, weight: .semibold))
                Text(title)
                    .font(.system(size: 12, weight: .semibold))
                Spacer(minLength: 0)
            }
            .foregroundStyle(BTTheme.canvasWell)
            .padding(.horizontal, BTSpace.md)
            .frame(height: 32)
            .background(
                RoundedRectangle(cornerRadius: BTRadius.md)
                    .fill(BTTheme.accentAmber)
            )
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
    }

    private func secondaryButton(_ title: String, symbol: String, action: @escaping () -> Void) -> some View {
        Button(action: action) {
            HStack(spacing: 6) {
                Image(systemName: symbol)
                    .font(.system(size: 11, weight: .medium))
                Text(title)
                    .font(.system(size: 11.5, weight: .medium))
                Spacer(minLength: 0)
            }
            .foregroundStyle(BTTheme.textPrimary)
            .padding(.horizontal, BTSpace.md)
            .frame(height: 30)
            .background(
                RoundedRectangle(cornerRadius: BTRadius.md)
                    .fill(BTTheme.controlSurface)
                    .overlay(
                        RoundedRectangle(cornerRadius: BTRadius.md)
                            .strokeBorder(BTTheme.hairline, lineWidth: 0.75)
                    )
            )
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
    }

    private func presetPills(spec: ModuleSpec, instance: Int) -> some View {
        FlowRow(spacing: BTSpace.xs) {
            ForEach(spec.presets) { preset in
                Button {
                    doc.applyPreset(op: spec.op, instance: instance, preset: preset)
                } label: {
                    Text(preset.name)
                        .font(.system(size: 10.5, weight: .medium))
                        .foregroundStyle(BTTheme.textPrimary)
                        .padding(.horizontal, 8)
                        .frame(height: 22)
                        .background(Capsule().fill(BTTheme.controlSurface))
                        .overlay(Capsule().strokeBorder(BTTheme.hairline, lineWidth: 0.75))
                }
                .buttonStyle(.plain)
            }
        }
    }

    // MARK: Bindings & Coalescing

    private var coalesceHandler: (Bool) -> Void {
        { editing in
            if editing {
                doc.beginCoalescedEdit()
            } else {
                doc.endCoalescedEdit()
            }
        }
    }

    private func binding(op: String, instance: Int = 0, key: String, fallback: Double) -> Binding<Double> {
        Binding(
            get: { doc.paramDouble(op: op, instance: instance, key: key, fallback: fallback) },
            set: { doc.setParam(op: op, instance: instance, key: key, value: .double($0)) }
        )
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
                let range = lowBands ? 0...2 : 6...8
                for i in range { bands[i] = newValue }
                doc.setParam(op: "toneequal", key: "ev", value: .array(bands.map { JSONVal.double($0) }))
            }
        )
    }
}

// MARK: - Aperture Module Editor (zero raw JSON, any of the 46 IOPs)

fileprivate struct ApertureModuleEditor: View {
    @Bindable var doc: PipeDocument
    let spec: ModuleSpec
    var instance: Int
    var showHeader: Bool

    init(doc: PipeDocument, spec: ModuleSpec, instance: Int = 0, showHeader: Bool = true) {
        self._doc = Bindable(doc)
        self.spec = spec
        self.instance = instance
        self.showHeader = showHeader
    }

    private var enabled: Bool { doc.isOpEnabled(spec.op, instance: instance) }

    private var coalesceHandler: (Bool) -> Void {
        { editing in
            if editing { doc.beginCoalescedEdit() } else { doc.endCoalescedEdit() }
        }
    }

    var body: some View {
        VStack(alignment: .leading, spacing: BTSpace.sm) {
            if showHeader {
                HStack(spacing: BTSpace.xs) {
                    Toggle("", isOn: Binding(
                        get: { enabled },
                        set: { doc.setOpEnabled(spec.op, instance: instance, $0) }
                    ))
                    .toggleStyle(.switch)
                    .controlSize(.mini)
                    .labelsHidden()
                    .tint(BTTheme.accentAmber)

                    VStack(alignment: .leading, spacing: 1) {
                        Text(spec.displayName)
                            .font(.system(size: 11.5, weight: .semibold))
                            .foregroundStyle(enabled ? BTTheme.textPrimary : BTTheme.textMuted)
                        Text(spec.technicalName)
                            .font(BTTheme.fontBadge)
                            .foregroundStyle(BTTheme.textMuted)
                            .lineLimit(1)
                            .truncationMode(.middle)
                    }

                    Spacer(minLength: 0)

                    Button {
                        doc.beginCoalescedEdit()
                        for param in spec.params {
                            let value: JSONVal
                            switch param.kind {
                            case .toggle: value = .bool(param.defaultValue != 0)
                            case .choice, .stringPath: value = .int(Int(param.defaultValue))
                            case .slider: value = .double(param.defaultValue)
                            case .evBands9:
                                value = .array((0..<9).map { _ in JSONVal.double(param.defaultValue) })
                            case .hsl8:
                                value = .array((0..<8).map { _ in JSONVal.double(param.defaultValue) })
                            }
                            doc.setParam(op: spec.op, instance: instance, key: param.id, value: value, autoEnable: false)
                        }
                        doc.endCoalescedEdit()
                    } label: {
                        Image(systemName: "arrow.counterclockwise")
                            .font(.system(size: 9.5, weight: .medium))
                            .foregroundStyle(BTTheme.textMuted)
                            .frame(width: 18, height: 18)
                    }
                    .buttonStyle(.plain)
                    .help("Reset module")
                }
            }

            if !spec.presets.isEmpty {
                FlowRow(spacing: BTSpace.xs) {
                    ForEach(spec.presets) { preset in
                        Button {
                            doc.applyPreset(op: spec.op, instance: instance, preset: preset)
                        } label: {
                            Text(preset.name)
                                .font(.system(size: 10.5, weight: .medium))
                                .foregroundStyle(BTTheme.textPrimary)
                                .padding(.horizontal, 8)
                                .frame(height: 22)
                                .background(Capsule().fill(BTTheme.controlSurface))
                                .overlay(Capsule().strokeBorder(BTTheme.hairline, lineWidth: 0.75))
                        }
                        .buttonStyle(.plain)
                    }
                }
            }

            ForEach(spec.params) { param in
                paramRow(param)
            }
        }
        .opacity(enabled ? 1.0 : 0.62)
        .animation(.easeOut(duration: 0.12), value: enabled)
    }

    @ViewBuilder
    private func paramRow(_ param: ParamSpec) -> some View {
        switch param.kind {
        case .slider:
            OpticalSlider(
                label: param.label,
                value: doubleBinding(param),
                range: param.min < param.max ? param.min...param.max : param.min...(param.min + 1.0),
                defaultValue: param.defaultValue,
                unit: param.unit,
                precision: param.precision,
                onEditingChanged: coalesceHandler
            )

        case .toggle:
            Toggle(isOn: boolBinding(param)) {
                Text(param.label)
                    .font(BTTheme.fontLabel)
                    .foregroundStyle(BTTheme.textSecondary)
            }
            .toggleStyle(.switch)
            .controlSize(.mini)
            .tint(BTTheme.accentAmber)

        case .choice(let options):
            HStack(spacing: BTSpace.xs) {
                Text(param.label)
                    .font(BTTheme.fontLabel)
                    .foregroundStyle(BTTheme.textSecondary)
                    .lineLimit(1)
                Spacer(minLength: 0)
                Picker("", selection: intBinding(param)) {
                    ForEach(options.indices, id: \.self) { idx in
                        Text(options[idx].0).tag(options[idx].1)
                    }
                }
                .labelsHidden()
                .pickerStyle(.menu)
                .controlSize(.mini)
                .frame(maxWidth: 150)
            }

        case .stringPath:
            HStack(spacing: BTSpace.xs) {
                Text(param.label)
                    .font(BTTheme.fontLabel)
                    .foregroundStyle(BTTheme.textSecondary)
                Spacer(minLength: 0)
                Text(doc.paramString(op: spec.op, instance: instance, key: param.id, fallback: "—"))
                    .font(BTTheme.fontNumeric)
                    .foregroundStyle(BTTheme.textPrimary)
                    .lineLimit(1)
            }

        case .evBands9:
            ApertureEVBands(doc: doc, op: spec.op, instance: instance, key: param.id, label: param.label, maxEV: param.max)

        case .hsl8:
            ApertureHSL8(doc: doc, op: spec.op, instance: instance, label: param.label)
        }
    }

    private func doubleBinding(_ param: ParamSpec) -> Binding<Double> {
        Binding(
            get: { doc.paramDouble(op: spec.op, instance: instance, key: param.id, fallback: param.defaultValue) },
            set: { doc.setParam(op: spec.op, instance: instance, key: param.id, value: .double($0)) }
        )
    }

    private func boolBinding(_ param: ParamSpec) -> Binding<Bool> {
        Binding(
            get: { doc.paramBool(op: spec.op, instance: instance, key: param.id, fallback: param.defaultValue != 0) },
            set: { doc.setParam(op: spec.op, instance: instance, key: param.id, value: .bool($0)) }
        )
    }

    private func intBinding(_ param: ParamSpec) -> Binding<Int> {
        Binding(
            get: { doc.paramInt(op: spec.op, instance: instance, key: param.id, fallback: Int(param.defaultValue)) },
            set: { doc.setParam(op: spec.op, instance: instance, key: param.id, value: .int($0)) }
        )
    }
}

// MARK: - 9-Band EV Editor (Tone Equalizer)

fileprivate struct ApertureEVBands: View {
    let doc: PipeDocument
    let op: String
    let instance: Int
    let key: String
    let label: String
    let maxEV: Double

    @State private var isDragging: Bool = false

    private var bands: [Double] {
        doc.paramArray(op: op, instance: instance, key: key, count: 9, fallback: 0.0)
    }

    private func write(_ index: Int, _ value: Double) {
        var next = bands
        guard next.indices.contains(index) else { return }
        next[index] = min(maxEV, max(-maxEV, value))
        doc.setParam(
            op: op,
            instance: instance,
            key: key,
            value: .array(next.map { JSONVal.double($0) })
        )
    }

    var body: some View {
        VStack(alignment: .leading, spacing: BTSpace.xs) {
            HStack {
                Text(label)
                    .font(BTTheme.fontLabel)
                    .foregroundStyle(BTTheme.textSecondary)
                Spacer(minLength: 0)
                Text(String(format: "%.2f EV", bands.reduce(0, +) / 9.0))
                    .font(BTTheme.fontNumeric)
                    .foregroundStyle(BTTheme.textMuted)
                    .monospacedDigit()
            }

            HStack(spacing: 3) {
                ForEach(0..<9, id: \.self) { index in
                    GeometryReader { geo in
                        let value = bands.indices.contains(index) ? bands[index] : 0.0
                        let frac = max(-1.0, min(1.0, value / max(0.0001, maxEV)))
                        let barHeight = abs(frac) * (geo.size.height * 0.5 - 3)

                        ZStack(alignment: .center) {
                            RoundedRectangle(cornerRadius: 2)
                                .fill(BTTheme.canvasWell)

                            Rectangle()
                                .fill(BTTheme.hairline)
                                .frame(height: 0.75)

                            RoundedRectangle(cornerRadius: 2)
                                .fill(frac >= 0 ? BTTheme.accentAmber.opacity(0.8) : BTTheme.accentCyan.opacity(0.8))
                                .frame(width: max(2, geo.size.width - 4), height: max(1, barHeight))
                                .offset(y: frac >= 0 ? -barHeight * 0.5 : barHeight * 0.5)
                        }
                        .contentShape(Rectangle())
                        .gesture(
                            DragGesture(minimumDistance: 0)
                                .onChanged { drag in
                                    if !isDragging {
                                        isDragging = true
                                        doc.beginCoalescedEdit()
                                    }
                                    let dy = Double(drag.location.y) - Double(geo.size.height) * 0.5
                                    let next = -(dy / (Double(geo.size.height) * 0.5)) * maxEV
                                    write(index, next)
                                }
                                .onEnded { _ in
                                    doc.endCoalescedEdit()
                                    isDragging = false
                                }
                        )
                    }
                    .frame(height: 54)
                }
            }
        }
    }
}

// MARK: - 8-Hue HSL Editor (Color Equalizer)

fileprivate struct ApertureHSL8: View {
    let doc: PipeDocument
    let op: String
    let instance: Int
    let label: String

    @State private var selectedBand: Int = 0

    private static let bandNames = ["Red", "Orange", "Yellow", "Green", "Cyan", "Blue", "Violet", "Magenta"]
    private static let bandColors: [Color] = [
        Color(red: 0.92, green: 0.28, blue: 0.28),
        Color(red: 0.95, green: 0.55, blue: 0.20),
        Color(red: 0.93, green: 0.84, blue: 0.25),
        Color(red: 0.35, green: 0.78, blue: 0.35),
        Color(red: 0.28, green: 0.80, blue: 0.78),
        Color(red: 0.30, green: 0.50, blue: 0.92),
        Color(red: 0.58, green: 0.36, blue: 0.86),
        Color(red: 0.88, green: 0.34, blue: 0.72)
    ]

    private func channelValues(_ key: String) -> [Double] {
        doc.paramArray(op: op, instance: instance, key: key, count: 8, fallback: 0.0)
    }

    private func channelBinding(_ key: String) -> Binding<Double> {
        Binding(
            get: {
                let values = channelValues(key)
                return values.indices.contains(selectedBand) ? values[selectedBand] : 0.0
            },
            set: { newValue in
                var values = channelValues(key)
                guard values.indices.contains(selectedBand) else { return }
                values[selectedBand] = newValue
                doc.setParam(
                    op: op,
                    instance: instance,
                    key: key,
                    value: .array(values.map { JSONVal.double($0) })
                )
            }
        )
    }

    private var coalesceHandler: (Bool) -> Void {
        { editing in
            if editing { doc.beginCoalescedEdit() } else { doc.endCoalescedEdit() }
        }
    }

    var body: some View {
        VStack(alignment: .leading, spacing: BTSpace.sm) {
            Text(label)
                .font(BTTheme.fontLabel)
                .foregroundStyle(BTTheme.textSecondary)

            HStack(spacing: 3) {
                ForEach(0..<8, id: \.self) { band in
                    Button {
                        selectedBand = band
                    } label: {
                        RoundedRectangle(cornerRadius: 2)
                            .fill(Self.bandColors[band])
                            .frame(height: 16)
                            .overlay(
                                RoundedRectangle(cornerRadius: 2)
                                    .strokeBorder(
                                        selectedBand == band ? BTTheme.textPrimary : Color.clear,
                                        lineWidth: 1.5
                                    )
                            )
                            .opacity(selectedBand == band ? 1.0 : 0.55)
                    }
                    .buttonStyle(.plain)
                    .help(Self.bandNames[band])
                }
            }

            Text(Self.bandNames[selectedBand])
                .font(BTTheme.fontBadge)
                .foregroundStyle(BTTheme.textMuted)

            OpticalSlider(
                label: "Hue",
                value: channelBinding("hue"),
                range: -1.0...1.0,
                defaultValue: 0.0,
                precision: 2,
                gradient: Self.bandColors,
                onEditingChanged: coalesceHandler
            )
            OpticalSlider(
                label: "Saturation",
                value: channelBinding("sat"),
                range: -1.0...1.0,
                defaultValue: 0.0,
                precision: 2,
                onEditingChanged: coalesceHandler
            )
            OpticalSlider(
                label: "Brightness",
                value: channelBinding("bright"),
                range: -1.0...1.0,
                defaultValue: 0.0,
                precision: 2,
                onEditingChanged: coalesceHandler
            )
        }
    }
}

// MARK: - Minimal Wrapping Row (no external dependencies)

fileprivate struct FlowRow: Layout {
    var spacing: CGFloat = 4

    func sizeThatFits(proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) -> CGSize {
        let maxWidth = proposal.width ?? .infinity
        var x: CGFloat = 0
        var y: CGFloat = 0
        var rowHeight: CGFloat = 0
        var widest: CGFloat = 0

        for subview in subviews {
            let size = subview.sizeThatFits(.unspecified)
            if x > 0 && x + size.width > maxWidth {
                widest = max(widest, x - spacing)
                x = 0
                y += rowHeight + spacing
                rowHeight = 0
            }
            x += size.width + spacing
            rowHeight = max(rowHeight, size.height)
            widest = max(widest, x - spacing)
        }
        return CGSize(width: min(widest, maxWidth == .infinity ? widest : maxWidth), height: y + rowHeight)
    }

    func placeSubviews(in bounds: CGRect, proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) {
        var x = bounds.minX
        var y = bounds.minY
        var rowHeight: CGFloat = 0

        for subview in subviews {
            let size = subview.sizeThatFits(.unspecified)
            if x > bounds.minX && x + size.width > bounds.maxX {
                x = bounds.minX
                y += rowHeight + spacing
                rowHeight = 0
            }
            subview.place(
                at: CGPoint(x: x, y: y),
                anchor: .topLeading,
                proposal: ProposedViewSize(width: size.width, height: size.height)
            )
            x += size.width + spacing
            rowHeight = max(rowHeight, size.height)
        }
    }
}
