import SwiftUI
import AppKit
import Metal
import ImageIO
import UniformTypeIdentifiers

// MARK: - Stage Model

private enum VelocityStage: String, CaseIterable, Identifiable {
    case cull    = "1. AI Cull Grid"
    case develop = "2. Develop Loupe"
    case deliver = "3. Deliver & Proof"

    var id: String { rawValue }

    /// Short, non-truncating label for the compact top-bar segmented pill.
    var shortTitle: String {
        switch self {
        case .cull:    return "Grid"
        case .develop: return "Loupe"
        case .deliver: return "Proof"
        }
    }

    var symbolName: String {
        switch self {
        case .cull:    return "square.grid.3x2"
        case .develop: return "slider.horizontal.3"
        case .deliver: return "square.and.arrow.up"
        }
    }
}

private enum VelocityFlagFilter: String, CaseIterable, Identifiable {
    case all, pick, review, reject

    var id: String { rawValue }

    var title: String {
        switch self {
        case .all:    return "All"
        case .pick:   return "Picks"
        case .review: return "Review"
        case .reject: return "Rejects"
        }
    }

    var tint: Color {
        switch self {
        case .all:    return BTTheme.textSecondary
        case .pick:   return BTTheme.pickGreen
        case .review: return BTTheme.accentAmber
        case .reject: return BTTheme.rejectRed
        }
    }
}

private enum VelocityFlagStyle {
    static func flagTint(_ flag: String) -> Color {
        switch flag {
        case "pick":   return BTTheme.pickGreen
        case "review": return BTTheme.accentAmber
        case "reject": return BTTheme.rejectRed
        default:       return BTTheme.textMuted
        }
    }

    static func flagSymbol(_ flag: String) -> String {
        switch flag {
        case "pick":   return "checkmark"
        case "review": return "questionmark"
        case "reject": return "xmark"
        default:       return "minus"
        }
    }
}

// MARK: - Velocity Shoot Prototype

public struct VelocityShootPrototype: View {
    @Bindable public var doc: PipeDocument

    @State private var stage: VelocityStage = .cull
    @State private var flagFilter: VelocityFlagFilter = .all
    @State private var thumbSize: Double = 208
    @State private var filmstripVisible: Bool = true
    @State private var impactPercent: Double = 100
    @State private var openGroups: Set<String> = ["Tone & Light"]
    @State private var catalogQuery: String = ""
    @State private var comparePhotos: [URL] = []
    @State private var showingFocusCompare = false

    public init(doc: PipeDocument) {
        self.doc = doc
    }

    public var body: some View {
        VStack(spacing: 0) {
            unifiedBar
            content
        }
        .background(BTTheme.canvasWell)
        .onChange(of: doc.photos.map(\.url)) { _, urls in
            if comparePhotos.contains(where: { !urls.contains($0) }) {
                comparePhotos = []
                showingFocusCompare = false
            }
        }
        .onChange(of: flagFilter) { _, newValue in
            doc.cullFilter = newValue == .all ? "all" : newValue.rawValue
        }
        .onChange(of: doc.cullFilter) { _, newValue in
            if let match = VelocityFlagFilter(rawValue: newValue), match != flagFilter {
                flagFilter = match
            }
        }
        .onChange(of: doc.currentPhotoURL) { _, newValue in
            if newValue != nil, stage == .cull, doc.photos.count <= 1 {
                stage = .develop
            }
        }
    }

    @ViewBuilder
    private var content: some View {
        switch stage {
        case .cull:    cullStage
        case .develop: developStage
        case .deliver: deliverStage
        }
    }

    // MARK: - ONE Breathable 46pt Top Bar (grid · loupe · proof + stage tools)

    private var unifiedBar: some View {
        HStack(spacing: BTSpace.md) {
            HStack(spacing: 2) {
                ForEach(VelocityStage.allCases) { item in
                    stageTab(item)
                }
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

            Rectangle().fill(BTTheme.hairline).frame(width: 1, height: 18)

            stageTools

            Spacer(minLength: BTSpace.sm)

            counters

            VelocityPillButton("Open Folder…", systemImage: "folder") {
                presentOpenPanel(allowDirectory: true)
            }

            if stage == .cull {
                VelocityPillButton("Compare \(comparePhotos.count)/2", systemImage: "rectangle.split.2x1", isActive: showingFocusCompare) {
                    if comparePhotos.count == 2 { showingFocusCompare.toggle() }
                }
                .disabled(comparePhotos.count != 2)
                .help("Select two photos using the compare buttons")
            }
        }
        .padding(.horizontal, BTSpace.md)
        .frame(height: 46)
        .background(BTTheme.panelSurface)
        .overlay(alignment: .bottom) {
            Rectangle().fill(BTTheme.hairline).frame(height: 1)
        }
    }

    @ViewBuilder
    private var stageTools: some View {
        switch stage {
        case .cull:
            HStack(spacing: BTSpace.sm) {
                HStack(spacing: 2) {
                    ForEach(VelocityFlagFilter.allCases) { item in
                        let active = flagFilter == item
                        Button {
                            flagFilter = item
                        } label: {
                            Text(item.title)
                                .font(.system(size: 11, weight: active ? .semibold : .medium))
                                .foregroundStyle(active ? BTTheme.textPrimary : BTTheme.textSecondary)
                                .lineLimit(1)
                                .fixedSize()
                                .padding(.horizontal, BTSpace.sm)
                                .frame(height: 24)
                                .background(
                                    RoundedRectangle(cornerRadius: BTRadius.sm)
                                        .fill(active ? BTTheme.controlSurface : Color.clear)
                                )
                                .contentShape(Rectangle())
                        }
                        .buttonStyle(.plain)
                        .help("\(item.title) filter")
                    }
                }
                .padding(2)
                .background(RoundedRectangle(cornerRadius: BTRadius.md).fill(BTTheme.chromeBase))

                HStack(spacing: BTSpace.xs) {
                    Image(systemName: "square.grid.3x2")
                        .font(.system(size: 10, weight: .medium))
                        .foregroundStyle(BTTheme.textSecondary)
                    Slider(value: $thumbSize, in: 132...340)
                        .controlSize(.mini)
                        .frame(width: 96)
                        .tint(BTTheme.accentAmber)
                    Text("\(Int(thumbSize))pt")
                        .font(BTTheme.fontNumeric)
                        .monospacedDigit()
                        .foregroundStyle(BTTheme.textSecondary)
                        .frame(width: 42, alignment: .leading)
                }

                Text("\(doc.filteredPhotos.count) of \(doc.photos.count)")
                    .font(BTTheme.fontCaption)
                    .foregroundStyle(BTTheme.textSecondary)
                    .lineLimit(1)
                    .fixedSize()
            }

        case .develop:
            HStack(spacing: BTSpace.xs) {
                VelocityPillButton("Pick", systemImage: "checkmark", isActive: currentFlag == "pick", accent: BTTheme.pickGreen) {
                    doc.setPickFlag("pick")
                }
                VelocityPillButton("Review", systemImage: "questionmark", isActive: currentFlag == "review") {
                    doc.setPickFlag("review")
                }
                VelocityPillButton("Reject", systemImage: "xmark", isActive: currentFlag == "reject", accent: BTTheme.rejectRed) {
                    doc.setPickFlag("reject")
                }
                Rectangle().fill(BTTheme.hairline).frame(width: 1, height: 16)
                VelocityPillButton("Split", systemImage: "rectangle.lefthalf.inset.filled", isActive: doc.compareMode == .splitWipe) {
                    doc.compareMode = doc.compareMode == .splitWipe ? .off : .splitWipe
                }
                VelocityPillButton("2-Up", systemImage: "rectangle.split.2x1", isActive: doc.compareMode == .sideBySide) {
                    doc.compareMode = doc.compareMode == .sideBySide ? .off : .sideBySide
                }
                VelocityPillButton("Crop", systemImage: "crop", isActive: doc.cropModeActive) {
                    doc.setCropMode(!doc.cropModeActive)
                }
                VelocityPillButton("AI Mask", systemImage: "hand.point.up.left", isActive: doc.aiMaskPickMode, accent: BTTheme.accentCyan) {
                    doc.aiMaskPickMode.toggle()
                }
            }

        case .deliver:
            HStack(spacing: BTSpace.xs) {
                Text("SOFT PROOF")
                    .font(BTTheme.fontSection)
                    .tracking(0.8)
                    .foregroundStyle(BTTheme.textSecondary)
                    .fixedSize()
                Picker("", selection: softProofBinding) {
                    Text("Display P3").tag(1)
                    Text("sRGB").tag(0)
                    Text("Adobe RGB").tag(2)
                    Text("Rec.2020").tag(3)
                }
                .labelsHidden()
                .pickerStyle(.segmented)
                .controlSize(.small)
                .frame(width: 260)

                VelocityPillButton("Zebras", systemImage: "exclamationmark.triangle", isActive: doc.clippingZebras, accent: BTTheme.rejectRed) {
                    doc.clippingZebras.toggle()
                    doc.applyDisplayOptions()
                }

                telemetry
            }
        }
    }

    private func stageTab(_ item: VelocityStage) -> some View {
        let active = stage == item
        return Button {
            withAnimation(.easeOut(duration: 0.14)) {
                stage = item
                if item != .cull {
                    doc.cullFilter = flagFilter == .all ? "all" : flagFilter.rawValue
                }
            }
        } label: {
            HStack(spacing: 5) {
                Image(systemName: item.symbolName)
                    .font(.system(size: 11, weight: .medium))
                Text(item.shortTitle)
                    .font(.system(size: 11.5, weight: active ? .semibold : .medium))
                    .lineLimit(1)
                    .fixedSize()
            }
            .foregroundStyle(active ? BTTheme.canvasWell : BTTheme.textSecondary)
            .padding(.horizontal, BTSpace.md)
            .frame(height: 26)
            .background(
                RoundedRectangle(cornerRadius: BTRadius.sm)
                    .fill(active ? BTTheme.accentAmber : Color.clear)
            )
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .help(item.rawValue)
    }

    private var counters: some View {
        HStack(spacing: BTSpace.sm) {
            counterChip(count: pickCount, label: "Picks", tint: BTTheme.pickGreen)
            counterChip(count: reviewCount, label: "Review", tint: BTTheme.accentAmber)
            counterChip(count: rejectCount, label: "Rejects", tint: BTTheme.rejectRed)
        }
    }

    private func counterChip(count: Int, label: String, tint: Color) -> some View {
        HStack(spacing: 4) {
            Text("\(count)")
                .font(BTTheme.fontNumeric)
                .monospacedDigit()
                .foregroundStyle(count > 0 ? tint : BTTheme.textMuted)
            Text(label)
                .font(BTTheme.fontCaption)
                .foregroundStyle(BTTheme.textMuted)
        }
        .padding(.horizontal, 7)
        .padding(.vertical, 3)
        .background(
            Capsule().fill(tint.opacity(count > 0 ? 0.12 : 0.0))
        )
        .overlay(
            Capsule().strokeBorder(tint.opacity(count > 0 ? 0.28 : 0.0), lineWidth: 0.75)
        )
    }

    private var syncPicksButton: some View {
        Button {
            doc.syncEditsToPicks()
        } label: {
            HStack(spacing: 5) {
                Image(systemName: "arrow.triangle.2.circlepath")
                    .font(.system(size: 11, weight: .semibold))
                Text("Sync Edits to All Picks")
                    .font(.system(size: 11.5, weight: .semibold))
            }
            .foregroundStyle(pickCount > 0 && doc.currentPhotoURL != nil ? BTTheme.canvasWell : BTTheme.textMuted)
            .padding(.horizontal, BTSpace.md)
            .frame(height: 26)
            .background(
                RoundedRectangle(cornerRadius: BTRadius.sm)
                    .fill(pickCount > 0 && doc.currentPhotoURL != nil ? BTTheme.pickGreen : BTTheme.controlSurface)
            )
        }
        .buttonStyle(.plain)
        .help("Write the current edits as .btgrade sidecars for every picked photo")
    }

    private var pickCount: Int { doc.photos.filter { $0.pickFlag == "pick" }.count }
    private var reviewCount: Int { doc.photos.filter { $0.pickFlag == "review" }.count }
    private var rejectCount: Int { doc.photos.filter { $0.pickFlag == "reject" }.count }

    // MARK: - Stage 1: AI Cull Grid

    private var cullStage: some View {
        VStack(spacing: 0) {
            if doc.photos.isEmpty {
                emptyFolderState
            } else {
                if showingFocusCompare, comparePhotos.count == 2 {
                    HStack(spacing: 1) {
                        ForEach(comparePhotos, id: \.self) { url in
                            if let photo = doc.photos.first(where: { $0.url == url }) {
                                VelocityFocusComparePhoto(photo: photo)
                                    .onTapGesture { doc.loadPhoto(url) }
                            }
                        }
                    }
                    .background(BTTheme.hairline)
                } else {
                    ScrollView {
                        LazyVStack(alignment: .leading, spacing: BTSpace.lg) {
                            ForEach(burstGroups, id: \.first!.url) { group in
                                if isBurst(group) {
                                    Text("BURST · \(group.count) PHOTOS")
                                        .font(BTTheme.fontSection)
                                        .foregroundStyle(BTTheme.textSecondary)
                                }
                                LazyVGrid(columns: [GridItem(.adaptive(minimum: CGFloat(thumbSize)), spacing: BTSpace.md)], spacing: BTSpace.md) {
                                    ForEach(group) { photo in
                                        VelocityCullCard(
                                            photo: photo,
                                            isCurrent: photo.url == doc.currentPhotoURL,
                                            isCompared: comparePhotos.contains(photo.url),
                                            onSelect: { doc.loadPhoto(photo.url) },
                                            onCompare: { toggleCompare(photo.url) },
                                            onOpen: { openInLoupe(photo.url) },
                                            onFlag: { flag in doc.setPickFlag(flag, for: photo.url) },
                                            onRate: { rating in doc.setRating(rating, for: photo.url) }
                                        )
                                    }
                                }
                            }
                        }
                        .padding(BTSpace.lg)
                    }
                    .background(BTTheme.canvasWell)
                }

                Rectangle().fill(BTTheme.hairline).frame(height: 1)
                cullShortcutBar
            }
        }
    }

    private var burstGroups: [[CullPhotoItem]] {
        let sorted = doc.filteredPhotos.sorted {
            switch ($0.captureDate, $1.captureDate) {
            case let (a?, b?): return a == b ? $0.filename < $1.filename : a < b
            case (_?, nil): return true
            case (nil, _?): return false
            default: return $0.filename.localizedStandardCompare($1.filename) == .orderedAscending
            }
        }
        var groups: [[CullPhotoItem]] = []
        for photo in sorted {
            if let date = photo.captureDate, let last = groups.last?.last?.captureDate,
               date.timeIntervalSince(last) <= 2 {
                groups[groups.count - 1].append(photo)
            } else {
                groups.append([photo])
            }
        }
        var sections: [[CullPhotoItem]] = []
        var singles: [CullPhotoItem] = []
        for group in groups {
            if group.count == 1 {
                singles.append(contentsOf: group)
            } else {
                if !singles.isEmpty { sections.append(singles); singles = [] }
                sections.append(group)
            }
        }
        if !singles.isEmpty { sections.append(singles) }
        return sections
    }

    private func isBurst(_ group: [CullPhotoItem]) -> Bool {
        guard group.count > 1 else { return false }
        return zip(group, group.dropFirst()).allSatisfy { first, second in
            guard let a = first.captureDate, let b = second.captureDate else { return false }
            return b.timeIntervalSince(a) <= 2
        }
    }

    private func toggleCompare(_ url: URL) {
        if let index = comparePhotos.firstIndex(of: url) {
            comparePhotos.remove(at: index)
            showingFocusCompare = false
        } else {
            if comparePhotos.count == 2 { comparePhotos.removeFirst() }
            comparePhotos.append(url)
        }
    }

    /// 28pt darkroom hint bar — every one-hand culling shortcut visible on sight, no manual needed.
    private var cullShortcutBar: some View {
        HStack(spacing: BTSpace.sm) {
            Text("CULL")
                .font(BTTheme.fontSection)
                .tracking(0.8)
                .foregroundStyle(BTTheme.textMuted)
                .fixedSize()

            Rectangle().fill(BTTheme.hairline).frame(width: 1, height: 12)

            HStack(spacing: BTSpace.md) {
                shortcutHint("P", "Pick")
                shortcutHint("X", "Reject")
                shortcutHint("U", "Unflag")
                shortcutHint("1–5", "Rate")
                HStack(spacing: 4) {
                    Image(systemName: "cursorarrow.click.2")
                        .font(.system(size: 8.5, weight: .semibold))
                        .foregroundStyle(BTTheme.textMuted)
                    Text("Double-Click Develop")
                        .font(.system(size: 10, weight: .regular))
                        .foregroundStyle(BTTheme.textSecondary)
                        .lineLimit(1)
                }
                shortcutHint("←/→", "Navigate")
            }
            .lineLimit(1)

            Spacer(minLength: 0)
        }
        .padding(.horizontal, BTSpace.md)
        .frame(height: 28)
        .background(BTTheme.chromeBase)
    }

    private func shortcutHint(_ key: String, _ label: String) -> some View {
        HStack(spacing: 4) {
            Text(key)
                .font(.system(size: 9.5, weight: .semibold, design: .monospaced))
                .foregroundStyle(BTTheme.textPrimary)
                .padding(.horizontal, 4)
                .padding(.vertical, 1)
                .background(
                    RoundedRectangle(cornerRadius: 3)
                        .fill(BTTheme.controlSurface)
                )
                .overlay(
                    RoundedRectangle(cornerRadius: 3)
                        .strokeBorder(BTTheme.hairline, lineWidth: 0.75)
                )
                .fixedSize()
            Text(label)
                .font(.system(size: 10, weight: .regular))
                .foregroundStyle(BTTheme.textSecondary)
                .lineLimit(1)
                .fixedSize()
        }
    }

    private var emptyFolderState: some View {
        VStack(spacing: BTSpace.lg) {
            Image(systemName: "folder.badge.questionmark")
                .font(.system(size: 34, weight: .ultraLight))
                .foregroundStyle(BTTheme.textMuted)
            VStack(spacing: BTSpace.xs) {
                Text("No shoot loaded")
                    .font(.system(size: 15, weight: .medium))
                    .foregroundStyle(BTTheme.textPrimary)
                Text("Point Velocity at a RAW folder and the grid builds itself — no import.")
                    .font(BTTheme.fontCaption)
                    .foregroundStyle(BTTheme.textMuted)
            }
            VelocityPillButton("Open RAW Folder", systemImage: "folder.badge.plus", isActive: true) {
                presentOpenPanel(allowDirectory: true)
            }
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity)
        .background(BTTheme.canvasWell)
    }

    private func openInLoupe(_ url: URL) {
        if doc.currentPhotoURL != url {
            doc.loadPhoto(url)
        }
        stage = .develop
    }

    // MARK: - Stage 2: Develop Loupe

    private var developStage: some View {
        HStack(spacing: 0) {
            if filmstripVisible {
                filmstrip
                Rectangle().fill(BTTheme.hairline).frame(width: 1)
            }
            VStack(spacing: 0) {
                ZStack {
                    DarkroomCanvasContainer(doc: doc)
                    if doc.directCanvasScrubMode {
                        VelocityScrubChrome(doc: doc)
                    }
                }
                loupeStatusBar
            }
            Rectangle().fill(BTTheme.hairline).frame(width: 1)
            speedGradeColumn
        }
    }

    /// A single quiet 30pt status strip — the tools themselves live in the one top bar.
    private var loupeStatusBar: some View {
        HStack(spacing: BTSpace.sm) {
            if let url = doc.currentPhotoURL {
                Text(url.lastPathComponent)
                    .font(BTTheme.fontCaption)
                    .foregroundStyle(BTTheme.textSecondary)
                    .lineLimit(1)
                    .truncationMode(.middle)
            } else {
                Text("No photo loaded")
                    .font(BTTheme.fontCaption)
                    .foregroundStyle(BTTheme.textMuted)
            }

            Spacer(minLength: BTSpace.sm)

            Text(doc.compareMode.label)
                .font(BTTheme.fontBadge)
                .foregroundStyle(doc.compareMode == .off ? BTTheme.textMuted : BTTheme.accentAmber)

            Text("\(Int(filmstripVisible ? 1 : 0)) · Strip")
                .font(BTTheme.fontBadge)
                .foregroundStyle(BTTheme.textMuted)

            VelocityPillButton(filmstripVisible ? "Hide Strip" : "Show Strip", systemImage: "sidebar.left", isActive: filmstripVisible) {
                filmstripVisible.toggle()
            }
        }
        .padding(.horizontal, BTSpace.md)
        .frame(height: 32)
        .background(BTTheme.panelSurface)
        .overlay(alignment: .top) {
            Rectangle().fill(BTTheme.hairline).frame(height: 1)
        }
    }

    private var filmstrip: some View {
        VStack(spacing: 0) {
            HStack(spacing: 4) {
                Text("STRIP")
                    .font(BTTheme.fontSection)
                    .tracking(0.8)
                    .foregroundStyle(BTTheme.textMuted)
                Spacer(minLength: 0)
                Text("\(doc.filteredPhotos.count)")
                    .font(BTTheme.fontBadge)
                    .foregroundStyle(BTTheme.textMuted)
            }
            .padding(.horizontal, BTSpace.sm)
            .frame(height: 26)

            ScrollView {
                LazyVStack(spacing: BTSpace.sm) {
                    ForEach(doc.filteredPhotos) { photo in
                        filmRow(photo)
                    }
                }
                .padding(.horizontal, BTSpace.sm)
                .padding(.bottom, BTSpace.sm)
            }
        }
        .frame(width: 110)
        .background(BTTheme.panelSurface)
    }

    private func filmRow(_ photo: CullPhotoItem) -> some View {
        let isCurrent = photo.url == doc.currentPhotoURL
        return Button {
            openInLoupe(photo.url)
        } label: {
            VStack(spacing: 3) {
                ZStack(alignment: .topLeading) {
                    RoundedRectangle(cornerRadius: BTRadius.sm)
                        .fill(BTTheme.canvasWell)
                        .frame(height: 62)
                        .overlay {
                            if let thumb = photo.thumbnail {
                                Image(nsImage: thumb)
                                    .resizable()
                                    .aspectRatio(contentMode: .fill)
                                    .clipShape(RoundedRectangle(cornerRadius: BTRadius.sm))
                            }
                        }
                        .clipShape(RoundedRectangle(cornerRadius: BTRadius.sm))
                        .overlay(
                            RoundedRectangle(cornerRadius: BTRadius.sm)
                                .strokeBorder(
                                    isCurrent ? BTTheme.accentAmber : BTTheme.hairline,
                                    lineWidth: isCurrent ? 1.5 : 0.75
                                )
                        )

                    Circle()
                        .fill(VelocityFlagStyle.flagTint(photo.pickFlag))
                        .frame(width: 6, height: 6)
                        .padding(4)
                        .opacity(photo.pickFlag == "unflagged" ? 0.25 : 1.0)
                }

                Text(photo.filename)
                    .font(.system(size: 9.5, weight: isCurrent ? .semibold : .regular))
                    .foregroundStyle(isCurrent ? BTTheme.textPrimary : BTTheme.textMuted)
                    .lineLimit(1)
                    .truncationMode(.middle)
            }
        }
        .buttonStyle(.plain)
        .help(photo.filename)
    }

    private var currentFlag: String {
        guard let url = doc.currentPhotoURL,
              let item = doc.photos.first(where: { $0.url == url }) else { return "unflagged" }
        return item.pickFlag
    }

    private var speedGradeColumn: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: BTSpace.lg) {
                shootBrainCard
                LiveScopeView(histogram: doc.histogram, height: 92)
                    .padding(BTSpace.md)
                    .background(
                        RoundedRectangle(cornerRadius: BTRadius.lg)
                            .fill(BTTheme.panelSurface)
                    )
                accordionGroupsView
            }
            .padding(BTSpace.md)
        }
        .frame(width: 300)
        .background(BTTheme.chromeBase)
    }

    private var shootBrainCard: some View {
        VStack(alignment: .leading, spacing: BTSpace.md) {
            HStack(spacing: 5) {
                Image(systemName: "brain")
                    .font(.system(size: 11, weight: .medium))
                    .foregroundStyle(BTTheme.accentCyan)
                Text("ANE SHOOT BRAIN")
                    .font(BTTheme.fontSection)
                    .tracking(0.8)
                    .foregroundStyle(BTTheme.textSecondary)
                Spacer(minLength: 0)
                if doc.stats.used_ane {
                    VelocityBadge("ANE", tint: BTTheme.accentCyan)
                }
            }

            HStack(spacing: BTSpace.sm) {
                VelocityPillButton("Auto-Grade", systemImage: "wand.and.stars", isActive: true) {
                    doc.runAutoGrade(impact: Float(impactPercent / 100.0))
                }
                VelocityPillButton("Match Look…", systemImage: "eyedropper.halffull") {
                    matchLookDialog()
                }
            }

            OpticalSlider(
                label: "Impact",
                value: $impactPercent,
                range: 0.0...100.0,
                defaultValue: 100.0,
                unit: "%",
                precision: 0,
                gradient: [BTTheme.accentCyan.opacity(0.35), BTTheme.accentAmber]
            )

            VelocityPillButton("Sync to Picks", systemImage: "arrow.triangle.2.circlepath", isActive: pickCount > 0, accent: BTTheme.pickGreen) {
                doc.syncEditsToPicks()
            }
        }
        .padding(BTSpace.md)
        .background(
            RoundedRectangle(cornerRadius: BTRadius.lg)
                .fill(BTTheme.panelSurface)
        )
        .overlay(
            RoundedRectangle(cornerRadius: BTRadius.lg)
                .strokeBorder(BTTheme.hairline, lineWidth: 0.75)
        )
    }

    private var accordionGroups: [VelocityGroup] {
        [
            VelocityGroup(
                id: "Tone & Light",
                title: "Tone & Light",
                symbol: "sun.max",
                specs: ModuleCatalog.modules(in: .light)
            ),
            VelocityGroup(
                id: "Color & Look",
                title: "Color & Look",
                symbol: "paintpalette",
                specs: ModuleCatalog.modules(in: .color) + ModuleCatalog.modules(in: .tone)
            ),
            VelocityGroup(
                id: "AI Masks & Denoise",
                title: "AI Masks & Denoise",
                symbol: "sparkles",
                specs: ["ai_mask", "ai_raw_denoise", "ai_denoise", "ai_upscale", "denoiseprofile", "diffuse"]
                    .compactMap { ModuleCatalog.spec(for: $0) }
            ),
            VelocityGroup(
                id: "Optics & Crop",
                title: "Optics & Crop",
                symbol: "camera.aperture",
                specs: ModuleCatalog.modules(in: .optics) + ModuleCatalog.modules(in: .creative)
            ),
            VelocityGroup(
                id: "All 46 IOPs",
                title: "All 46 IOPs",
                symbol: "list.bullet.rectangle",
                specs: ModuleCatalog.all,
                searchable: true
            )
        ]
    }

    private var accordionGroupsView: some View {
        VStack(spacing: BTSpace.sm) {
            ForEach(accordionGroups) { group in
                VelocityAccordion(
                    group: group,
                    isExpanded: openGroups.contains(group.id),
                    query: $catalogQuery,
                    doc: doc,
                    onToggle: {
                        if openGroups.contains(group.id) {
                            openGroups.remove(group.id)
                        } else {
                            openGroups.insert(group.id)
                        }
                    }
                )
            }
        }
    }

    // MARK: - Stage 3: Deliver & Proof

    private var deliverStage: some View {
        HStack(spacing: 0) {
            DarkroomCanvasContainer(doc: doc)
            Rectangle().fill(BTTheme.hairline).frame(width: 1)
            deliveryPanel
        }
    }

    private var telemetry: some View {
        HStack(spacing: BTSpace.sm) {
            telemetryItem("GPU", text: String(format: "%.1f ms", doc.stats.gpu_ms))
            telemetryItem("FPS", text: String(format: "%.0f", currentFPS))
            telemetryItem("NaN", text: "\(doc.stats.nan_count)", tint: doc.stats.nan_count == 0 ? BTTheme.textSecondary : BTTheme.rejectRed)
            telemetryItem("ANE", text: doc.stats.used_ane ? "on" : "off", tint: doc.stats.used_ane ? BTTheme.accentCyan : BTTheme.textMuted)
        }
        .padding(.horizontal, BTSpace.sm)
        .padding(.vertical, 3)
        .background(
            Capsule().fill(BTTheme.chromeBase)
        )
        .overlay(
            Capsule().strokeBorder(BTTheme.hairline, lineWidth: 0.75)
        )
    }

    private func telemetryItem(_ label: String, text: String, tint: Color = BTTheme.textSecondary) -> some View {
        HStack(spacing: 3) {
            Text(label)
                .font(BTTheme.fontBadge)
                .foregroundStyle(BTTheme.textMuted)
            Text(text)
                .font(BTTheme.fontNumeric)
                .monospacedDigit()
                .foregroundStyle(tint)
        }
    }

    private var currentFPS: Double {
        doc.stats.wall_ms > 0.05 ? min(240.0, 1000.0 / doc.stats.wall_ms) : 120.0
    }

    private var deliveryPanel: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: BTSpace.lg) {
                HStack(spacing: 5) {
                    Image(systemName: "shippingbox")
                        .font(.system(size: 11, weight: .medium))
                        .foregroundStyle(BTTheme.accentAmber)
                    Text("DELIVERY")
                        .font(BTTheme.fontSection)
                        .tracking(0.8)
                        .foregroundStyle(BTTheme.textSecondary)
                    Spacer(minLength: 0)
                    if pickCount > 0 {
                        VelocityBadge("\(pickCount) picks", tint: BTTheme.pickGreen)
                    }
                }

                VStack(spacing: BTSpace.sm) {
                    VelocityExportCard(
                        title: "HEIC · Apple Media Engine",
                        subtitle: "8-bit display P3, hardware encoder",
                        symbol: "photo",
                        action: { exportStill(extension: "heic", quality: 90, bpp: 8) }
                    )
                    VelocityExportCard(
                        title: "JPEG · 8-bit",
                        subtitle: "Universal delivery, quality 95",
                        symbol: "photo.on.rectangle",
                        action: { exportStill(extension: "jpg", quality: 95, bpp: 8) }
                    )
                    VelocityExportCard(
                        title: "PNG · 16-bit",
                        subtitle: "Master file, no quantization",
                        symbol: "square.stack.3d.up",
                        action: { exportStill(extension: "png", quality: 95, bpp: 16) }
                    )
                    VelocityExportCard(
                        title: "HDR Gain Map · ISO 21496-1",
                        subtitle: String(format: "Adaptive, %.2f EV headroom", Double(doc.hdrHeadroomEv)),
                        symbol: "sun.max.trianglebadge.exclamationmark",
                        tint: BTTheme.accentCyan,
                        action: { exportHdr() }
                    )
                }

                VStack(alignment: .leading, spacing: BTSpace.sm) {
                    Text("HEADROOM")
                        .font(BTTheme.fontSection)
                        .tracking(0.8)
                        .foregroundStyle(BTTheme.textMuted)
                    HStack(spacing: BTSpace.xs) {
                        ForEach([1.0, 1.5, 2.0, 2.5, 3.0, 4.0], id: \.self) { ev in
                            let active = abs(Double(doc.hdrHeadroomEv) - ev) < 0.05
                            Button {
                                doc.hdrHeadroomEv = Float(ev)
                                doc.applyDisplayOptions()
                            } label: {
                                Text(String(format: "%.1f", ev))
                                    .font(BTTheme.fontNumeric)
                                    .monospacedDigit()
                                    .foregroundStyle(active ? BTTheme.canvasWell : BTTheme.textSecondary)
                                    .padding(.horizontal, 6)
                                    .frame(height: 22)
                                    .background(
                                        RoundedRectangle(cornerRadius: BTRadius.sm)
                                            .fill(active ? BTTheme.accentCyan : BTTheme.controlSurface)
                                    )
                            }
                            .buttonStyle(.plain)
                        }
                    }
                }
                .padding(BTSpace.md)
                .frame(maxWidth: .infinity, alignment: .leading)
                .background(
                    RoundedRectangle(cornerRadius: BTRadius.lg)
                        .fill(BTTheme.panelSurface)
                )

                VStack(spacing: BTSpace.sm) {
                    VelocityExportCard(
                        title: ".btgrade Grade Sidecar",
                        subtitle: "Round-trips with darktable 5.x",
                        symbol: "doc.text",
                        action: { saveSidecar() }
                    )
                    VelocityPillButton("Batch Sync .btgrade to All Picks", systemImage: "arrow.triangle.2.circlepath", isActive: pickCount > 0, accent: BTTheme.pickGreen) {
                        doc.syncEditsToPicks()
                    }
                    .frame(maxWidth: .infinity, alignment: .leading)
                }

                HStack(spacing: BTSpace.sm) {
                    VelocityPillButton("EDR", systemImage: "sun.max", isActive: doc.edrEnabled) {
                        doc.edrEnabled.toggle()
                        doc.applyDisplayOptions()
                    }
                    VelocityPillButton("Auto Lens", systemImage: "camera.aperture", isActive: doc.autoLensEnabled) {
                        doc.autoLensEnabled.toggle()
                        doc.applyDisplayOptions()
                    }
                    Spacer(minLength: 0)
                }
            }
            .padding(BTSpace.md)
        }
        .frame(width: 320)
        .background(BTTheme.chromeBase)
    }

    private var softProofBinding: Binding<Int> {
        Binding(
            get: { Int(doc.softProofCS) },
            set: { newValue in
                doc.softProofCS = Int32(newValue)
                doc.applyDisplayOptions()
            }
        )
    }

    private var headroomBinding: Binding<Double> {
        Binding(
            get: { Double(doc.hdrHeadroomEv) },
            set: { newValue in
                doc.hdrHeadroomEv = Float(newValue)
                doc.applyDisplayOptions()
            }
        )
    }

    // MARK: - Dialog Actions

    private func presentOpenPanel(allowDirectory: Bool) {
        let panel = NSOpenPanel()
        panel.canChooseFiles = true
        panel.canChooseDirectories = allowDirectory
        panel.allowsMultipleSelection = false
        panel.title = "Open RAW Photo or Shoot Folder"
        if panel.runModal() == .OK, let url = panel.url {
            doc.openURL(url)
        }
    }

    private func matchLookDialog() {
        let panel = NSOpenPanel()
        panel.canChooseFiles = true
        panel.canChooseDirectories = false
        panel.allowsMultipleSelection = false
        panel.title = "Match Look — Choose Reference Photo"
        if panel.runModal() == .OK, let url = panel.url {
            doc.runMatchLook(refURL: url, impact: Float(impactPercent / 100.0))
        }
    }

    private func exportStill(extension ext: String, quality: Int, bpp: Int) {
        guard let url = saveURL(extension: ext, suffix: bpp == 16 ? "-master" : "") else { return }
        _ = doc.exportFull(to: url, quality: quality, bpp: bpp)
    }

    private func exportHdr() {
        guard let url = saveURL(extension: "heic", suffix: "-hdr") else { return }
        _ = doc.exportHdrGainMap(to: url, headroom: doc.hdrHeadroomEv, quality: 95)
    }

    private func saveSidecar() {
        guard let url = saveURL(extension: "btgrade", suffix: "") else { return }
        _ = doc.saveGrade(to: url)
    }

    private func saveURL(extension ext: String, suffix: String) -> URL? {
        let base = doc.currentPhotoURL?.deletingPathExtension().lastPathComponent ?? "bt_delivery"
        let panel = NSSavePanel()
        panel.canCreateDirectories = true
        panel.title = "Deliver"
        panel.nameFieldStringValue = "\(base)\(suffix).\(ext)"
        if let type = UTType(filenameExtension: ext) {
            panel.allowedContentTypes = [type]
        }
        return panel.runModal() == .OK ? panel.url : nil
    }
}

// MARK: - Culling Card

private struct VelocityCullCard: View {
    let photo: CullPhotoItem
    let isCurrent: Bool
    let isCompared: Bool
    let onSelect: () -> Void
    let onCompare: () -> Void
    let onOpen: () -> Void
    let onFlag: (String) -> Void
    let onRate: (Int) -> Void

    @State private var isHovering = false

    /// Neutral near-black darkroom plate behind every thumbnail, so bright skies and white snow
    /// never blend into the chrome and portrait / square / landscape RAWs keep their true proportions.
    private static let thumbnailPlate = Color(red: 0.055, green: 0.055, blue: 0.067) // #0E0E11

    var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            ZStack(alignment: .topLeading) {
                Self.thumbnailPlate
                    .aspectRatio(3.0 / 2.0, contentMode: .fit)
                    .overlay {
                        if let thumb = photo.thumbnail {
                            // `.fit`, never `.fill`: the card must never stretch or crop a RAW.
                            Image(nsImage: thumb)
                                .resizable()
                                .aspectRatio(contentMode: .fit)
                                .padding(3)
                        } else {
                            Image(systemName: "photo")
                                .font(.system(size: 20, weight: .ultraLight))
                                .foregroundStyle(BTTheme.textMuted)
                        }
                    }
                    .clipped()

                if photo.pickFlag != "unflagged" {
                    Image(systemName: VelocityFlagStyle.flagSymbol(photo.pickFlag))
                        .font(.system(size: 9, weight: .bold))
                        .foregroundStyle(BTTheme.canvasWell)
                        .frame(width: 17, height: 17)
                        .background(Circle().fill(VelocityFlagStyle.flagTint(photo.pickFlag)))
                        .padding(6)
                }

                HStack(spacing: 4) {
                    if photo.focusSharpness > 0 {
                        sharpnessBadge
                    }
                    if !photo.eyesOpen {
                        Image(systemName: "eye.slash")
                            .font(.system(size: 9, weight: .semibold))
                            .foregroundStyle(BTTheme.accentAmber)
                            .padding(3)
                            .background(Circle().fill(Color.black.opacity(0.76)))
                            .overlay(Circle().strokeBorder(Color.white.opacity(0.14), lineWidth: 0.75))
                    }
                }
                .padding(6)
                .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .topTrailing)

                if isHovering {
                    HStack(spacing: 4) {
                        Button(action: onCompare) {
                            Image(systemName: isCompared ? "checkmark.circle.fill" : "plus.circle")
                                .foregroundStyle(isCompared ? BTTheme.accentAmber : BTTheme.textPrimary)
                        }
                        .buttonStyle(.plain)
                        .help(isCompared ? "Remove from compare" : "Select for 1:1 compare")
                        flagButton("pick", symbol: "checkmark", tint: BTTheme.pickGreen)
                        flagButton("reject", symbol: "xmark", tint: BTTheme.rejectRed)
                        flagButton("unflagged", symbol: "minus", tint: BTTheme.textSecondary)
                        Spacer(minLength: 0)
                        Button(action: onOpen) {
                            Text("Develop")
                                .font(.system(size: 10, weight: .semibold))
                                .foregroundStyle(BTTheme.canvasWell)
                                .padding(.horizontal, 7)
                                .frame(height: 20)
                                .background(Capsule().fill(BTTheme.accentAmber))
                        }
                        .buttonStyle(.plain)
                    }
                    .padding(6)
                    .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .bottom)
                    .transition(.opacity)
                }
            }
            .overlay(
                RoundedRectangle(cornerRadius: BTRadius.md, style: .continuous)
                    .strokeBorder(
                        isCurrent ? BTTheme.accentAmber : BTTheme.hairline,
                        lineWidth: isCurrent ? 1.5 : 0.75
                    )
            )
            .clipShape(RoundedRectangle(cornerRadius: BTRadius.md, style: .continuous))
            .contentShape(Rectangle())
            .onTapGesture(count: 2) { onOpen() }
            .simultaneousGesture(TapGesture(count: 1).onEnded { onSelect() })

            HStack(spacing: BTSpace.xs) {
                Text(photo.filename)
                    .font(.system(size: 10.5, weight: .medium))
                    .foregroundStyle(isCurrent ? BTTheme.textPrimary : BTTheme.textSecondary)
                    .lineLimit(1)
                    .truncationMode(.middle)
                Spacer(minLength: BTSpace.xs)
                starRow
            }
            .padding(.horizontal, 6)
            .padding(.vertical, 5)
        }
        .background(
            RoundedRectangle(cornerRadius: BTRadius.md, style: .continuous)
                .fill(BTTheme.panelSurface)
        )
        .contentShape(Rectangle())
        .onHover { isHovering = $0 }
        .help("\(photo.filename) · sharpness \(String(format: "%.2f", photo.focusSharpness))")
    }

    /// High-contrast focus pill: readable over bright skies, snow and backlit highlights.
    private var sharpnessBadge: some View {
        let sharp = photo.focusSharpness > 0.62
        let percent = Int((photo.focusSharpness * 100).rounded())
        return HStack(spacing: 4) {
            Circle()
                .fill(sharp ? BTTheme.accentCyan : Color.white.opacity(0.55))
                .frame(width: 5, height: 5)
                .shadow(color: sharp ? BTTheme.accentCyan.opacity(0.8) : .clear, radius: 2.5)
            Text(percent >= 100 ? "AF 100" : "Sharp \(percent)%")
                .font(.system(size: 9.5, weight: .semibold, design: .monospaced))
                .foregroundStyle(Color.white)
                .monospacedDigit()
                .lineLimit(1)
                .fixedSize()
        }
        .padding(.horizontal, 6)
        .padding(.vertical, 2.5)
        .background(
            Capsule().fill(Color.black.opacity(0.76))
        )
        .overlay(
            Capsule().strokeBorder(Color.white.opacity(0.14), lineWidth: 0.75)
        )
        .help("Focus sharpness \(String(format: "%.2f", photo.focusSharpness))")
    }

    private func flagButton(_ flag: String, symbol: String, tint: Color) -> some View {
        let active = photo.pickFlag == flag
        return Button {
            onFlag(flag)
        } label: {
            Image(systemName: symbol)
                .font(.system(size: 9, weight: .bold))
                .foregroundStyle(active ? BTTheme.canvasWell : tint)
                .frame(width: 20, height: 20)
                .background(
                    Circle().fill(active ? tint : BTTheme.chromeBase.opacity(0.9))
                )
        }
        .buttonStyle(.plain)
        .help(flag.uppercased())
    }

    private var starRow: some View {
        HStack(spacing: 1) {
            ForEach(1...5, id: \.self) { index in
                Button {
                    onRate(photo.rating == index ? 0 : index)
                } label: {
                    Image(systemName: index <= photo.rating ? "star.fill" : "star")
                        .font(.system(size: 7.5, weight: .semibold))
                        .foregroundStyle(index <= photo.rating ? BTTheme.accentAmber : BTTheme.textMuted.opacity(0.7))
                }
                .buttonStyle(.plain)
            }
        }
    }
}

// MARK: - Accordion Group

private struct VelocityGroup: Identifiable {
    let id: String
    let title: String
    let symbol: String
    let specs: [ModuleSpec]
    var searchable: Bool = false

    init(id: String, title: String, symbol: String, specs: [ModuleSpec], searchable: Bool = false) {
        self.id = id
        self.title = title
        self.symbol = symbol
        self.specs = specs
        self.searchable = searchable
    }
}

private struct VelocityAccordion: View {
    let group: VelocityGroup
    let isExpanded: Bool
    @Binding var query: String
    let doc: PipeDocument
    let onToggle: () -> Void

    @State private var openOp: String?

    private var trimmedQuery: String {
        group.searchable ? query.trimmingCharacters(in: .whitespacesAndNewlines) : ""
    }

    private var specs: [ModuleSpec] {
        let q = trimmedQuery
        guard !q.isEmpty else { return group.specs }
        let matched = Set(ModuleCatalog.search(q).map(\.op))
        return group.specs.filter { matched.contains($0.op) }
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            Button(action: onToggle) {
                HStack(spacing: 5) {
                    Image(systemName: isExpanded ? "chevron.down" : "chevron.right")
                        .font(.system(size: 8.5, weight: .bold))
                        .foregroundStyle(BTTheme.textMuted)
                        .frame(width: 10)
                    Image(systemName: group.symbol)
                        .font(.system(size: 10.5, weight: .medium))
                        .foregroundStyle(BTTheme.textSecondary)
                    Text(group.title.uppercased())
                        .font(BTTheme.fontSection)
                        .tracking(0.8)
                        .foregroundStyle(BTTheme.textSecondary)
                    Spacer(minLength: 0)
                    Text("\(group.specs.count)")
                        .font(BTTheme.fontBadge)
                        .foregroundStyle(BTTheme.textMuted)
                }
                .padding(.horizontal, BTSpace.sm)
                .frame(height: 28)
                .contentShape(Rectangle())
            }
            .buttonStyle(.plain)

            if isExpanded {
                VStack(alignment: .leading, spacing: BTSpace.sm) {
                    if group.searchable {
                        queryField
                    }
                    ForEach(specs) { spec in
                        specRow(spec)
                    }
                    if specs.isEmpty && !trimmedQuery.isEmpty {
                        Text("No module matches “\(trimmedQuery)”.")
                            .font(BTTheme.fontCaption)
                            .foregroundStyle(BTTheme.textMuted)
                    }
                }
                .padding(.horizontal, BTSpace.sm)
                .padding(.bottom, BTSpace.sm)
            }
        }
        .background(
            RoundedRectangle(cornerRadius: BTRadius.md)
                .fill(BTTheme.panelSurface)
        )
        .overlay(
            RoundedRectangle(cornerRadius: BTRadius.md)
                .strokeBorder(BTTheme.hairline, lineWidth: 0.75)
        )
    }

    private var queryField: some View {
        HStack(spacing: BTSpace.xs) {
            Image(systemName: "magnifyingglass")
                .font(.system(size: 10, weight: .medium))
                .foregroundStyle(BTTheme.textMuted)
            TextField("Search 46 modules — \"dehaze\", \"sharpen\", \"film\"", text: $query)
                .textFieldStyle(.plain)
                .font(BTTheme.fontLabel)
                .foregroundStyle(BTTheme.textPrimary)
            if !trimmedQuery.isEmpty {
                Button {
                    query = ""
                } label: {
                    Image(systemName: "xmark.circle.fill")
                        .font(.system(size: 10))
                        .foregroundStyle(BTTheme.textMuted)
                }
                .buttonStyle(.plain)
            }
        }
        .padding(.horizontal, BTSpace.sm)
        .frame(height: 26)
        .background(
            RoundedRectangle(cornerRadius: BTRadius.sm)
                .fill(BTTheme.chromeBase)
        )
        .overlay(
            RoundedRectangle(cornerRadius: BTRadius.sm)
                .strokeBorder(BTTheme.hairline, lineWidth: 0.75)
        )
    }

    private func specRow(_ spec: ModuleSpec) -> some View {
        VStack(alignment: .leading, spacing: BTSpace.xs) {
            Button {
                openOp = openOp == spec.op ? nil : spec.op
            } label: {
                HStack(spacing: 5) {
                    Circle()
                        .fill(doc.isOpEnabled(spec.op) ? BTTheme.accentAmber : BTTheme.textMuted.opacity(0.4))
                        .frame(width: 5, height: 5)
                    Text(spec.displayName)
                        .font(BTTheme.fontLabel)
                        .foregroundStyle(doc.isOpEnabled(spec.op) ? BTTheme.textPrimary : BTTheme.textSecondary)
                        .lineLimit(1)
                    Spacer(minLength: 0)
                    Image(systemName: openOp == spec.op ? "chevron.up" : "chevron.down")
                        .font(.system(size: 7.5, weight: .bold))
                        .foregroundStyle(BTTheme.textMuted)
                }
                .padding(.vertical, 3)
                .contentShape(Rectangle())
            }
            .buttonStyle(.plain)

            if openOp == spec.op {
                VelocityModuleEditor(doc: doc, spec: spec, instance: 0)
            }
        }
        .onTapGesture(count: 2) {
            openOp = openOp == spec.op ? nil : spec.op
            if doc.currentPhotoURL != nil {
                doc.showToast("\(spec.displayName) · \(spec.technicalName)")
            }
        }
    }
}

// MARK: - Generic Module Editor (zero raw JSON)

private struct VelocityModuleEditor: View {
    let doc: PipeDocument
    let spec: ModuleSpec
    var instance: Int = 0
    var showHeader: Bool = true

    var body: some View {
        VStack(alignment: .leading, spacing: BTSpace.sm) {
            if showHeader {
                header
            }
            if !spec.presets.isEmpty {
                presetRow
            }
            ForEach(spec.params) { param in
                paramControl(param)
            }
            if spec.params.isEmpty {
                Text(spec.summary)
                    .font(BTTheme.fontCaption)
                    .foregroundStyle(BTTheme.textMuted)
            }
        }
        .padding(.vertical, BTSpace.xs)
    }

    private var header: some View {
        VStack(alignment: .leading, spacing: 2) {
            HStack(spacing: 5) {
                Toggle("", isOn: enabledBinding)
                    .labelsHidden()
                    .toggleStyle(.switch)
                    .controlSize(.mini)
                    .tint(BTTheme.accentAmber)
                Text(spec.displayName)
                    .font(BTTheme.fontLabel)
                    .foregroundStyle(BTTheme.textPrimary)
                Spacer(minLength: 0)
                Button {
                    resetToDefaults()
                } label: {
                    Image(systemName: "arrow.counterclockwise")
                        .font(.system(size: 9, weight: .semibold))
                        .foregroundStyle(BTTheme.textMuted)
                }
                .buttonStyle(.plain)
                .help("Reset \(spec.displayName)")
            }
            Text(spec.technicalName)
                .font(BTTheme.fontBadge)
                .foregroundStyle(BTTheme.textMuted)
                .lineLimit(1)
        }
    }

    private var presetRow: some View {
        ScrollView(.horizontal, showsIndicators: false) {
            HStack(spacing: BTSpace.xs) {
                ForEach(spec.presets) { preset in
                    Button {
                        doc.applyPreset(op: spec.op, instance: instance, preset: preset)
                    } label: {
                        Text(preset.name)
                            .font(.system(size: 10, weight: .medium))
                            .foregroundStyle(BTTheme.textSecondary)
                            .padding(.horizontal, 7)
                            .frame(height: 20)
                            .background(Capsule().fill(BTTheme.controlSurface))
                            .overlay(Capsule().strokeBorder(BTTheme.hairline, lineWidth: 0.75))
                    }
                    .buttonStyle(.plain)
                }
            }
        }
    }

    @ViewBuilder
    private func paramControl(_ param: ParamSpec) -> some View {
        if param.kind == .slider {
            sliderControl(param)
        } else if param.kind == .toggle {
            toggleControl(param)
        } else if param.kind == .evBands9 {
            eVBandStack(param)
        } else if param.kind == .hsl8 {
            hslStack(param)
        } else if param.kind == .stringPath {
            pathControl(param)
        } else {
            choiceControl(param)
        }
    }

    private func sliderControl(_ param: ParamSpec) -> some View {
        OpticalSlider(
            label: param.label,
            value: doubleBinding(param),
            range: param.min...param.max,
            defaultValue: param.defaultValue,
            unit: param.unit,
            precision: param.precision,
            gradient: gradientFor(param),
            onEditingChanged: { editing in
                if editing {
                    doc.beginCoalescedEdit()
                } else {
                    doc.endCoalescedEdit()
                }
            }
        )
    }

    private func toggleControl(_ param: ParamSpec) -> some View {
        Toggle(param.label, isOn: boolBinding(param))
            .toggleStyle(.switch)
            .controlSize(.mini)
            .tint(BTTheme.accentAmber)
            .font(BTTheme.fontLabel)
    }

    @ViewBuilder
    private func choiceControl(_ param: ParamSpec) -> some View {
        if case .choice(let options) = param.kind {
            HStack(spacing: BTSpace.xs) {
                Text(param.label)
                    .font(BTTheme.fontLabel)
                    .foregroundStyle(BTTheme.textSecondary)
                Spacer(minLength: BTSpace.sm)
                Picker("", selection: intBinding(param)) {
                    ForEach(options, id: \.1) { option in
                        Text(option.0).tag(option.1)
                    }
                }
                .labelsHidden()
                .pickerStyle(.menu)
                .controlSize(.small)
                .frame(maxWidth: 150)
            }
        }
    }

    private func pathControl(_ param: ParamSpec) -> some View {
        HStack(spacing: BTSpace.xs) {
            Text(currentPath(param))
                .font(BTTheme.fontCaption)
                .foregroundStyle(BTTheme.textSecondary)
                .lineLimit(1)
                .truncationMode(.middle)
            Spacer(minLength: BTSpace.xs)
            Button("Choose…") {
                chooseFile(param)
            }
            .buttonStyle(.plain)
            .font(.system(size: 10, weight: .semibold))
            .foregroundStyle(BTTheme.accentAmber)
        }
    }

    private func currentPath(_ param: ParamSpec) -> String {
        let value = doc.ops
            .first { $0.op == spec.op && $0.instance == instance }?
            .params[param.id]?.stringValue ?? ""
        return value.isEmpty ? "Not set" : value
    }

    private func eVBandStack(_ param: ParamSpec) -> some View {
        VStack(alignment: .leading, spacing: 2) {
            ForEach(0..<9, id: \.self) { index in
                HStack(spacing: BTSpace.sm) {
                    Text(zones[index])
                        .font(BTTheme.fontBadge)
                        .foregroundStyle(BTTheme.textMuted)
                        .frame(width: 34, alignment: .leading)
                    OpticalSlider(
                        label: "",
                        value: arrayElementBinding(param, index: index, count: 9),
                        range: param.min...param.max,
                        defaultValue: param.defaultValue,
                        unit: param.unit,
                        precision: param.precision,
                        onEditingChanged: { editing in
                            if editing {
                                doc.beginCoalescedEdit()
                            } else {
                                doc.endCoalescedEdit()
                            }
                        }
                    )
                }
            }
        }
    }

    private func hslStack(_ param: ParamSpec) -> some View {
        VStack(alignment: .leading, spacing: 2) {
            ForEach(0..<8, id: \.self) { index in
                HStack(spacing: BTSpace.sm) {
                    Circle()
                        .fill(hueColors[index])
                        .frame(width: 5, height: 5)
                    OpticalSlider(
                        label: hueLabels[index],
                        value: arrayElementBinding(param, index: index, count: 8),
                        range: param.min...param.max,
                        defaultValue: param.defaultValue,
                        precision: param.precision,
                        onEditingChanged: { editing in
                            if editing {
                                doc.beginCoalescedEdit()
                            } else {
                                doc.endCoalescedEdit()
                            }
                        }
                    )
                }
            }
        }
    }

    private var zones: [String] { ["-4 EV", "-3", "-2", "-1", " 0", "+1", "+2", "+3", "+4"] }

    private var hueLabels: [String] { ["Red", "Orange", "Yellow", "Green", "Teal", "Blue", "Purple", "Magenta"] }

    private var hueColors: [Color] {
        [
            Color(red: 0.91, green: 0.30, blue: 0.32),
            Color(red: 0.95, green: 0.55, blue: 0.22),
            Color(red: 0.94, green: 0.82, blue: 0.28),
            Color(red: 0.35, green: 0.78, blue: 0.42),
            Color(red: 0.20, green: 0.78, blue: 0.72),
            Color(red: 0.28, green: 0.56, blue: 0.95),
            Color(red: 0.60, green: 0.38, blue: 0.90),
            Color(red: 0.88, green: 0.38, blue: 0.72)
        ]
    }

    private func chooseFile(_ param: ParamSpec) {
        let panel = NSOpenPanel()
        panel.canChooseFiles = true
        panel.canChooseDirectories = false
        panel.allowsMultipleSelection = false
        if panel.runModal() == .OK, let url = panel.url {
            doc.setParam(op: spec.op, instance: instance, key: param.id, value: .string(url.path))
        }
    }

    private func resetToDefaults() {
        doc.beginCoalescedEdit()
        for param in spec.params {
            switch param.kind {
            case .slider:
                doc.setParam(op: spec.op, instance: instance, key: param.id, value: .double(param.defaultValue))
            case .toggle:
                doc.setParam(op: spec.op, instance: instance, key: param.id, value: .bool(param.defaultValue != 0))
            case .choice:
                doc.setParam(op: spec.op, instance: instance, key: param.id, value: .int(Int(param.defaultValue)))
            case .stringPath:
                doc.setParam(op: spec.op, instance: instance, key: param.id, value: .string(""))
            case .evBands9:
                doc.setParam(op: spec.op, instance: instance, key: param.id,
                             value: .array((0..<9).map { _ in .double(param.defaultValue) }))
            case .hsl8:
                doc.setParam(op: spec.op, instance: instance, key: param.id,
                             value: .array((0..<8).map { _ in .double(param.defaultValue) }))
            }
        }
        doc.endCoalescedEdit()
        doc.showToast("\(spec.displayName) reset")
    }

    private func gradientFor(_ param: ParamSpec) -> [Color]? {
        let key = param.id.lowercased()
        if key.contains("temp") {
            return [Color(red: 0.30, green: 0.55, blue: 0.98), Color(red: 0.98, green: 0.74, blue: 0.32)]
        }
        if key.contains("tint") {
            return [Color(red: 0.42, green: 0.85, blue: 0.52), Color(red: 0.90, green: 0.36, blue: 0.72)]
        }
        if key.contains("sat") || key.contains("vibrance") || key.contains("chroma") {
            return [BTTheme.controlSurface, BTTheme.accentCyan]
        }
        return nil
    }

    private var enabledBinding: Binding<Bool> {
        Binding(
            get: { doc.isOpEnabled(spec.op, instance: instance) },
            set: { doc.setOpEnabled(spec.op, instance: instance, $0) }
        )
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

    private func arrayElementBinding(_ param: ParamSpec, index: Int, count: Int) -> Binding<Double> {
        Binding(
            get: {
                let values = doc.paramArray(op: spec.op, instance: instance, key: param.id, count: count, fallback: param.defaultValue)
                return values.indices.contains(index) ? values[index] : param.defaultValue
            },
            set: { newValue in
                var values = doc.paramArray(op: spec.op, instance: instance, key: param.id, count: count, fallback: param.defaultValue)
                guard values.indices.contains(index) else { return }
                values[index] = newValue
                doc.setParam(op: spec.op, instance: instance, key: param.id, value: .array(values.map { JSONVal.double($0) }))
            }
        )
    }
}

// MARK: - Small Components

private struct VelocityPillButton: View {
    let title: String
    let systemImage: String?
    let isActive: Bool
    let accent: Color
    let action: () -> Void

    @State private var isHovering = false

    init(
        _ title: String,
        systemImage: String? = nil,
        isActive: Bool = false,
        accent: Color = BTTheme.accentAmber,
        action: @escaping () -> Void
    ) {
        self.title = title
        self.systemImage = systemImage
        self.isActive = isActive
        self.accent = accent
        self.action = action
    }

    var body: some View {
        Button(action: action) {
            HStack(spacing: 4) {
                if let systemImage {
                    Image(systemName: systemImage)
                        .font(.system(size: 10.5, weight: .medium))
                }
                Text(title)
                    .font(.system(size: 11, weight: isActive ? .semibold : .medium))
            }
            .foregroundStyle(isActive ? accent : (isHovering ? BTTheme.textPrimary : BTTheme.textSecondary))
            .padding(.horizontal, BTSpace.sm)
            .frame(height: 24)
            .background(
                RoundedRectangle(cornerRadius: BTRadius.sm)
                    .fill(isActive ? accent.opacity(0.16) : (isHovering ? BTTheme.controlSurface : BTTheme.panelSurface))
            )
            .overlay(
                RoundedRectangle(cornerRadius: BTRadius.sm)
                    .strokeBorder(isActive ? accent.opacity(0.45) : BTTheme.hairline, lineWidth: 0.75)
            )
        }
        .buttonStyle(.plain)
        .onHover { isHovering = $0 }
    }
}

private struct VelocityBadge: View {
    let text: String
    let tint: Color

    init(_ text: String, tint: Color = BTTheme.accentAmber) {
        self.text = text
        self.tint = tint
    }

    var body: some View {
        Text(text)
            .font(BTTheme.fontBadge)
            .monospacedDigit()
            .foregroundStyle(tint)
            .padding(.horizontal, 5)
            .padding(.vertical, 2)
            .background(Capsule().fill(tint.opacity(0.14)))
            .overlay(Capsule().strokeBorder(tint.opacity(0.32), lineWidth: 0.75))
    }
}

private struct VelocityExportCard: View {
    let title: String
    let subtitle: String
    let symbol: String
    var tint: Color = BTTheme.accentAmber
    let action: () -> Void

    @State private var isHovering = false

    var body: some View {
        Button(action: action) {
            HStack(spacing: BTSpace.sm) {
                Image(systemName: symbol)
                    .font(.system(size: 13, weight: .regular))
                    .foregroundStyle(tint)
                    .frame(width: 20)
                VStack(alignment: .leading, spacing: 1) {
                    Text(title)
                        .font(.system(size: 11.5, weight: .semibold))
                        .foregroundStyle(BTTheme.textPrimary)
                        .lineLimit(1)
                    Text(subtitle)
                        .font(BTTheme.fontCaption)
                        .foregroundStyle(BTTheme.textMuted)
                        .lineLimit(1)
                }
                Spacer(minLength: BTSpace.xs)
                Image(systemName: "arrow.down.to.line")
                    .font(.system(size: 10, weight: .semibold))
                    .foregroundStyle(isHovering ? tint : BTTheme.textMuted)
            }
            .padding(.horizontal, BTSpace.md)
            .padding(.vertical, BTSpace.sm)
            .frame(maxWidth: .infinity, alignment: .leading)
            .background(
                RoundedRectangle(cornerRadius: BTRadius.md)
                    .fill(isHovering ? BTTheme.controlSurface : BTTheme.panelSurface)
            )
            .overlay(
                RoundedRectangle(cornerRadius: BTRadius.md)
                    .strokeBorder(BTTheme.hairline, lineWidth: 0.75)
            )
        }
        .buttonStyle(.plain)
        .onHover { isHovering = $0 }
    }
}

private struct VelocityScrubChrome: View {
    let doc: PipeDocument

    var body: some View {
        VStack {
            Spacer()
            HStack(spacing: BTSpace.xs) {
                Image(systemName: "hand.draw")
                    .font(.system(size: 10, weight: .medium))
                Text("Drag vertically to scrub EV")
                    .font(BTTheme.fontCaption)
                VelocityBadge(String(format: "%+.2f EV", doc.paramDouble(op: "exposure", key: "exposure", fallback: 0)))
            }
            .foregroundStyle(BTTheme.textSecondary)
            .padding(.horizontal, BTSpace.md)
            .padding(.vertical, 6)
            .background(Capsule().fill(BTTheme.chromeBase.opacity(0.92)))
            .overlay(Capsule().strokeBorder(BTTheme.hairlineStrong, lineWidth: 0.75))
            .padding(.bottom, BTSpace.xl)
        }
        .allowsHitTesting(false)
    }
}

private struct VelocityFocusComparePhoto: View {
    let photo: CullPhotoItem
    private var url: URL { photo.url }
    @State private var image: CGImage?
    @State private var failed = false

    var body: some View {
        VStack(spacing: 0) {
            HStack {
                Text(url.lastPathComponent).lineLimit(1).truncationMode(.middle)
                Spacer()
                if photo.analyzed {
                    Text(String(format: "Sharpness %.2f", photo.focusSharpness))
                    Text(photo.eyesOpen ? "Eyes open" : "Eyes closed")
                }
                Text("1:1 · scroll to inspect")
            }
            .font(BTTheme.fontCaption)
            .foregroundStyle(BTTheme.textSecondary)
            .padding(BTSpace.sm)
            ScrollView([.horizontal, .vertical]) {
                if let image {
                    let scale = NSScreen.main?.backingScaleFactor ?? 1
                    Image(decorative: image, scale: scale)
                        .interpolation(.none)
                } else if failed {
                    Text("Full-resolution image unavailable")
                        .foregroundStyle(BTTheme.textSecondary)
                        .padding()
                } else {
                    ProgressView().padding()
                }
            }
            .frame(maxWidth: .infinity, maxHeight: .infinity)
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity)
        .background(BTTheme.canvasWell)
        .task(id: url) {
            image = nil
            failed = false
            let imageURL = url
            let decoded = await Task.detached(priority: .userInitiated) { () -> CGImage? in
                guard let source = CGImageSourceCreateWithURL(imageURL as CFURL, nil) else { return nil }
                return CGImageSourceCreateImageAtIndex(source, 0, nil)
            }.value
            guard !Task.isCancelled else { return }
            image = decoded
            failed = decoded == nil
        }
    }
}
