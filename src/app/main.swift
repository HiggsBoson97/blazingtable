import SwiftUI
import AppKit
import Metal
import MetalKit

// MARK: - Launch Configuration (CLI argument parsing)

struct LaunchConfig {
    var inputPath: String?
    var gradePath: String?
    var liveSession: String = "desktop"
    var prototype: PrototypeStyle = .focus
    var screenshotPath: String?
    /// `"light"` | `"color"` | `"masks"` | `"all"` — inspector tab pre-selected before capture.
    var tab: String?
    /// Opens the ⌘K command palette before capturing.
    var openPalette: Bool = false
    /// Opens the non-modal Export & Proof sheet before capturing.
    var openExportSheet: Bool = false
    /// Activates the Split Wipe compare curtain before capturing.
    var splitCompare: Bool = false

    static func parse(_ args: [String]) -> LaunchConfig {
        var cfg = LaunchConfig()
        var positional: [String] = []
        var i = 1
        while i < args.count {
            let arg = args[i]
            switch arg {
            case "--live-session":
                if i + 1 < args.count { cfg.liveSession = args[i + 1]; i += 1 }
            case "--prototype":
                if i + 1 < args.count {
                    if let p = Self.resolvePrototype(args[i + 1]) { cfg.prototype = p }
                    i += 1
                }
            case "--tab":
                if i + 1 < args.count {
                    let t = args[i + 1].lowercased()
                    if ["light", "color", "masks", "all"].contains(t) { cfg.tab = t }
                    i += 1
                }
            case "--palette", "--command-palette":
                cfg.openPalette = true
            case "--export-sheet", "--export":
                cfg.openExportSheet = true
            case "--split", "--compare-split":
                cfg.splitCompare = true
            case "--screenshot":
                if i + 1 < args.count { cfg.screenshotPath = args[i + 1]; i += 1 }
            default:
                if !arg.hasPrefix("--") { positional.append(arg) }
            }
            i += 1
        }
        if !positional.isEmpty { cfg.inputPath = positional[0] }
        if positional.count > 1 { cfg.gradePath = positional[1] }
        return cfg
    }

    /// Accepts both the flagship workspace names (`develop`/`canvas`/`cull`) and the
    /// legacy prototype names (`focus`/`aperture`/`velocity`).
    static func resolvePrototype(_ raw: String) -> PrototypeStyle? {
        switch raw.lowercased() {
        case "develop", "focus", "intent":                return .focus
        case "canvas", "aperture", "direct":               return .aperture
        case "cull", "velocity", "shoot", "grid":         return .velocity
        default:                                           return nil
        }
    }
}

// MARK: - Unified 42pt Top Titlebar (single crisp bar, zero clutter)

/// Canonical workspace order for the top-bar switcher and the ⌘1/⌘2/⌘3 shortcuts.
private let workspaceOrder: [PrototypeStyle] = [.focus, .aperture, .velocity]

/// `6000×4000 · P3 EDR` — compact sensor + output badge.
@MainActor
private func chromeMetadataBadge(for doc: PipeDocument) -> String {
    guard doc.rawWidth > 0, doc.rawHeight > 0 else { return "No RAW" }
    return "\(doc.rawWidth)×\(doc.rawHeight) · P3 EDR"
}

/// `1.8ms · 120Hz · EDR`, degrading to `Ready · P3 EDR` before the first GPU frame lands.
@MainActor
private func chromeGPUReadout(for doc: PipeDocument) -> String {
    let gpu = doc.stats.gpu_ms
    guard gpu > 0 else { return doc.rawWidth > 0 ? "Ready · P3 EDR" : "Ready" }
    let fps = doc.fps > 0 ? doc.fps : 120
    return String(format: "%.1fms · %.0fHz · EDR", gpu, fps)
}

struct DarkroomTopChrome: View {
    @Bindable var doc: PipeDocument

    private var filename: String {
        doc.currentPhotoURL?.lastPathComponent ?? "Blazingtable Studio"
    }

    var body: some View {
        HStack(spacing: BTSpace.sm) {
            // Left: traffic-light spacer, filename, compact metadata badge
            HStack(spacing: BTSpace.sm) {
                Text(filename)
                    .font(.system(size: 12, weight: .semibold))
                    .foregroundStyle(BTTheme.textPrimary)
                    .lineLimit(1)
                    .truncationMode(.middle)
                    .frame(maxWidth: 220, alignment: .leading)

                DarkroomBadge(chromeMetadataBadge(for: doc), tint: BTTheme.textSecondary, filled: false)

                if doc.livePushCount > 0 {
                    DarkroomBadge(
                        "CLI \(doc.livePushCount)",
                        tint: BTTheme.accentCyan,
                        filled: false,
                        icon: "bolt.horizontal"
                    )
                    .transition(.opacity)
                }
            }
            .padding(.leading, 76)

            Spacer(minLength: BTSpace.sm)

            PrototypeSwitcher(doc: doc)

            Spacer(minLength: BTSpace.sm)

            // Right: ⌘K pill, live GPU readout, undo/redo, export
            HStack(spacing: BTSpace.xs + 2) {
                ChromeSearchPill { doc.showCommandPalette = true }

                Text(chromeGPUReadout(for: doc))
                    .font(BTTheme.fontNumeric)
                    .foregroundStyle(BTTheme.textMuted)
                    .monospacedDigit()
                    .lineLimit(1)
                    .frame(minWidth: 104, alignment: .trailing)

                Rectangle()
                    .fill(BTTheme.hairline)
                    .frame(width: 1, height: 14)

                CompactIconToggle(
                    systemImage: "arrow.uturn.backward",
                    isOn: false,
                    helpText: "Undo (⌘Z)"
                ) { doc.undo() }

                CompactIconToggle(
                    systemImage: "arrow.uturn.forward",
                    isOn: false,
                    helpText: "Redo (⇧⌘Z)"
                ) { doc.redo() }

                Button {
                    doc.showExportDrawer = true
                } label: {
                    HStack(spacing: 5) {
                        Image(systemName: "square.and.arrow.up")
                            .font(.system(size: 10.5, weight: .semibold))
                        Text("Export")
                            .font(.system(size: 11.5, weight: .semibold))
                    }
                    .foregroundStyle(BTTheme.canvasWell)
                    .padding(.horizontal, 13)
                    .frame(height: 25)
                    .background(Capsule().fill(BTTheme.textPrimary))
                }
                .buttonStyle(.plain)
                .help("Export & Proof (⌘E)")
            }
        }
        .padding(.horizontal, BTSpace.md)
        .frame(height: 42)
        .background(BTTheme.chromeBase)
        .overlay(alignment: .bottom) {
            Rectangle().fill(BTTheme.hairline).frame(height: 0.75)
        }
    }
}

/// Compact `⌘K` search affordance in the titlebar.
private struct ChromeSearchPill: View {
    let action: () -> Void
    @State private var isHovering = false

    var body: some View {
        Button(action: action) {
            HStack(spacing: 5) {
                Image(systemName: "magnifyingglass")
                    .font(.system(size: 9.5, weight: .semibold))
                Text("Search")
                    .font(.system(size: 11, weight: .medium))
                Text("⌘K")
                    .font(.system(size: 9.5, weight: .semibold, design: .monospaced))
                    .foregroundStyle(BTTheme.textMuted)
            }
            .foregroundStyle(isHovering ? BTTheme.textPrimary : BTTheme.textSecondary)
            .padding(.horizontal, 8)
            .frame(height: 24)
            .btCard(BTRadius.md, fill: isHovering ? BTTheme.controlSurface : BTTheme.panelSurface)
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .onHover { isHovering = $0 }
        .help("Command Palette (⌘K)")
    }
}

// MARK: - Workspace Switcher (Develop · Canvas · Cull)

struct PrototypeSwitcher: View {
    @Bindable var doc: PipeDocument

    var body: some View {
        HStack(spacing: 2) {
            ForEach(Array(workspaceOrder.enumerated()), id: \.element) { index, style in
                let active = doc.activePrototype == style
                Button {
                    withAnimation(.easeOut(duration: 0.14)) {
                        doc.activePrototype = style
                    }
                } label: {
                    HStack(spacing: 5) {
                        Image(systemName: style.workspaceIcon)
                            .font(.system(size: 10.5, weight: .medium))
                        Text(style.workspaceTitle)
                            .font(.system(size: 11.5, weight: active ? .semibold : .medium))
                            .lineLimit(1)
                    }
                    .foregroundStyle(active ? BTTheme.textPrimary : BTTheme.textMuted)
                    .padding(.horizontal, 11)
                    .frame(height: 26)
                    .background(
                        RoundedRectangle(cornerRadius: BTRadius.sm)
                            .fill(active ? BTTheme.controlSurface : Color.clear)
                    )
                    .contentShape(Rectangle())
                }
                .buttonStyle(.plain)
                .help("\(style.workspaceTitle)  (⌘\(index + 1))")
            }
        }
        .padding(2)
        .btCard(BTRadius.md, fill: BTTheme.panelSurface)
    }
}

// MARK: - Bottom Floating Toast

struct DarkroomToastBanner: View {
    let message: String

    var body: some View {
        HStack(spacing: BTSpace.sm) {
            Image(systemName: "checkmark.circle.fill")
                .font(.system(size: 11, weight: .semibold))
                .foregroundStyle(BTTheme.accentAmber)
            Text(message)
                .font(.system(size: 11.5, weight: .medium))
                .foregroundStyle(BTTheme.textPrimary)
                .lineLimit(2)
        }
        .padding(.horizontal, BTSpace.lg)
        .padding(.vertical, BTSpace.sm)
        .btCapsule(fill: BTTheme.panelSurface.opacity(0.96))
        .shadow(color: Color.black.opacity(0.35), radius: 12, y: 4)
    }
}

/// Surfaces a recoverable launch failure (module catalogue, Studio Kernel) once instead of
/// trapping. The affected feature is unavailable; the rest of the darkroom stays usable.
struct StartupIssueBanner: View {
    let issues: [String]
    let dismiss: () -> Void

    var body: some View {
        HStack(alignment: .top, spacing: BTSpace.sm) {
            Image(systemName: "exclamationmark.triangle.fill")
                .font(.system(size: 11, weight: .semibold))
                .foregroundStyle(BTTheme.accentAmber)
            VStack(alignment: .leading, spacing: 2) {
                Text("Startup issue")
                    .font(.system(size: 11.5, weight: .semibold))
                    .foregroundStyle(BTTheme.textPrimary)
                ForEach(issues, id: \.self) { issue in
                    Text(issue)
                        .font(.system(size: 11, weight: .regular))
                        .foregroundStyle(BTTheme.textSecondary)
                        .lineLimit(3)
                }
            }
            Button(action: dismiss) {
                Image(systemName: "xmark")
                    .font(.system(size: 10, weight: .semibold))
                    .foregroundStyle(BTTheme.textSecondary)
            }
            .buttonStyle(.plain)
        }
        .padding(.horizontal, BTSpace.lg)
        .padding(.vertical, BTSpace.sm)
        .btCapsule(fill: BTTheme.panelSurface.opacity(0.96))
        .shadow(color: Color.black.opacity(0.35), radius: 12, y: 4)
    }
}

// MARK: - Root SwiftUI Darkroom View

struct BlazingtableRootView: View {
    @Bindable var doc: PipeDocument

    var body: some View {
        ZStack {
            VStack(spacing: 0) {
                DarkroomTopChrome(doc: doc)

                ZStack(alignment: .bottom) {
                    prototypeBody
                        .frame(maxWidth: .infinity, maxHeight: .infinity)

                    if let toast = doc.statusToast {
                        DarkroomToastBanner(message: toast)
                            .padding(.bottom, BTSpace.xxl)
                            .transition(.opacity.combined(with: .move(edge: .bottom)))
                            .allowsHitTesting(false)
                    }
                }
                .background(BTTheme.canvasWell)
                .animation(.easeOut(duration: 0.16), value: doc.statusToast)
            }

            // Global ⌘K palette — shared across Develop, Canvas, and Cull.
            if doc.showCommandPalette {
                GlobalCommandPaletteOverlay(doc: doc)
                    .transition(.opacity)
                    .zIndex(40)
            }

            if doc.showExportDrawer {
                ExportProofSheet(doc: doc)
                    .transition(.opacity)
                    .zIndex(50)
            }

            if !doc.startupIssues.isEmpty {
                StartupIssueBanner(issues: doc.startupIssues) { doc.startupIssues.removeAll() }
                    .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .top)
                    .padding(.top, 84)
                    .transition(.opacity)
                    .zIndex(60)
            }
        }
        .animation(.easeOut(duration: 0.14), value: doc.showCommandPalette)
        .animation(.easeOut(duration: 0.16), value: doc.showExportDrawer)
        .background(BTTheme.canvasWell)
        .preferredColorScheme(.dark)
    }

    @ViewBuilder
    private var prototypeBody: some View {
        switch doc.activePrototype {
        case .aperture:
            ApertureCanvasPrototype(doc: doc)
        case .focus:
            FocusIntentPrototype(doc: doc)
        case .velocity:
            VelocityShootPrototype(doc: doc)
        }
    }
}

// MARK: - Global ⌘K Command & Module Palette (Develop + Canvas + Cull)

/// Hosted at the root so ⌘K searches both workspace actions and all 46 native IOPs uniformly.
struct GlobalCommandPaletteOverlay: View {
    @Bindable var doc: PipeDocument

    @State private var query: String = ""
    @State private var selection: Int = 0
    @FocusState private var focused: Bool

    private struct Command: Identifiable {
        let id: String
        let title: String
        let subtitle: String
        let hint: String
        let icon: String
        let badge: String?
        let run: (PipeDocument) -> Void
    }

    private var actionCommands: [Command] {
        [
            Command(id: "action.autograde", title: "Auto-Grade",
                    subtitle: "Solve exposure, tone and color into editable modules",
                    hint: "", icon: "wand.and.stars", badge: "Action") {
                $0.runAutoGrade(impact: Float($0.autoGradeImpact))
            },
            Command(id: "action.matchlook", title: "Match Look…",
                    subtitle: "Copy the look of a reference photo or .btgrade",
                    hint: "", icon: "square.on.square.dashed", badge: "Action") {
                $0.presentMatchLookPanel()
            },
            Command(id: "develop", title: "Go to Develop",
                    subtitle: "Progressive-disclosure darkroom studio",
                    hint: "⌘1", icon: "slider.horizontal.3", badge: nil) { $0.activePrototype = .focus },
            Command(id: "canvas", title: "Go to Canvas",
                    subtitle: "Full-bleed direct-scrub canvas studio",
                    hint: "⌘2", icon: "viewfinder", badge: nil) { $0.activePrototype = .aperture },
            Command(id: "cull", title: "Go to Cull",
                    subtitle: "Contact sheet, bursts, sharpness & eye checks",
                    hint: "⌘3", icon: "square.grid.2x2", badge: nil) { $0.activePrototype = .velocity },
            Command(id: "light", title: "Inspector · Light",
                    subtitle: "Exposure, tone curve, clarity & denoise",
                    hint: "", icon: "sun.max", badge: nil) { $0.activePrototype = .focus; $0.activeDevelopTab = "light" },
            Command(id: "color", title: "Inspector · Color",
                    subtitle: "White balance, 4-way wheels & HSL equalizer",
                    hint: "", icon: "paintpalette", badge: nil) { $0.activePrototype = .focus; $0.activeDevelopTab = "color" },
            Command(id: "masks", title: "Inspector · Masks",
                    subtitle: "AI subject/sky/skin and local exposure layers",
                    hint: "", icon: "circle.lefthalf.filled", badge: nil) { $0.activePrototype = .focus; $0.activeDevelopTab = "masks" },
            Command(id: "all", title: "Inspector · All \(ModuleCatalog.all.count) IOPs",
                    subtitle: "Browse every native Metal operation in pipeline order",
                    hint: "", icon: "square.grid.2x2", badge: nil) { $0.activePrototype = .focus; $0.activeDevelopTab = "all" },
            Command(id: "action.split", title: "Toggle Split Compare",
                    subtitle: "Draggable before/after curtain across the canvas",
                    hint: "\\", icon: "rectangle.lefthalf.inset.filled",
                    badge: doc.compareMode == .splitWipe ? "On" : nil) { d in
                d.compareMode = d.compareMode == .splitWipe ? .off : .splitWipe
            },
            Command(id: "action.sidebyside", title: "Toggle Side-by-Side",
                    subtitle: "Original and edited frames side by side",
                    hint: "", icon: "rectangle.split.2x1",
                    badge: doc.compareMode == .sideBySide ? "On" : nil) { d in
                d.compareMode = d.compareMode == .sideBySide ? .off : .sideBySide
            },
            Command(id: "action.crop", title: "Toggle Crop",
                    subtitle: "On-canvas crop and straighten with aspect pills",
                    hint: "", icon: "crop", badge: doc.cropModeActive ? "On" : nil) {
                $0.setCropMode(!$0.cropModeActive)
            },
            Command(id: "action.subjectmask", title: "AI Subject Mask",
                    subtitle: "One-click Neural Engine subject selection with exposure boost",
                    hint: "", icon: "person.fill", badge: "AI") { d in
                _ = d.addMaskedExposureLayer(name: "AI Subject", mode: "subject", boostEv: 0.55, invert: false)
                d.activePrototype = .focus
                d.activeDevelopTab = "masks"
            },
            Command(id: "action.skymask", title: "AI Sky Mask",
                    subtitle: "Select the sky and grade it independently",
                    hint: "", icon: "cloud.sun.fill", badge: "AI") { d in
                _ = d.addMaskedExposureLayer(name: "AI Sky", mode: "sky", boostEv: 0.55, invert: false)
                d.activePrototype = .focus
                d.activeDevelopTab = "masks"
            },
            Command(id: "export", title: "Export & Proof…",
                    subtitle: "Apple Media Engine HEIC/JPEG or 16-bit PNG/TIFF",
                    hint: "⌘E", icon: "square.and.arrow.up", badge: "Action") { $0.showExportDrawer = true },
            Command(id: "zebras", title: "Toggle Clipping Zebras",
                    subtitle: "Highlight crushed/clipped highlights on canvas",
                    hint: "J", icon: "exclamationmark.triangle", badge: nil) { $0.clippingZebras.toggle(); $0.applyDisplayOptions() },
            Command(id: "optics", title: "Toggle Auto-Optics",
                    subtitle: "Zero-click lens, distortion and vignette correction",
                    hint: "", icon: "camera.aperture", badge: nil) { $0.toggleAutoOptics() },
            Command(id: "filmstrip", title: "Toggle Filmstrip",
                    subtitle: "Show or hide shoot filmstrip along bottom edge",
                    hint: "F", icon: "film", badge: nil) { $0.showFilmstrip.toggle() },
            Command(id: "solo", title: "Toggle Solo Canvas",
                    subtitle: "Hide the inspector for a pure full-bleed canvas",
                    hint: "Tab", icon: "rectangle.center.inset.filled",
                    badge: doc.isSoloCanvas ? "On" : nil) {
                $0.isSoloCanvas.toggle()
            },
            Command(id: "save", title: "Save .btgrade Grade",
                    subtitle: "Native .btgrade sidecar for this photo",
                    hint: "⌘S", icon: "doc.text", badge: "Action") { $0.saveGradeDialog() },
            Command(id: "action.sync", title: "Sync Edits to All Picks",
                    subtitle: "Batch-write the current look to every picked photo",
                    hint: "", icon: "square.stack.3d.up", badge: "Batch") { $0.syncEditsToPicks() },
            Command(id: "action.reset", title: "Reset All Edits",
                    subtitle: "Return the pipeline to its neutral baseline",
                    hint: "", icon: "arrow.counterclockwise", badge: "Action") { $0.resetEdits() },
            Command(id: "undo", title: "Undo", subtitle: "Revert last pipeline edit",
                    hint: "⌘Z", icon: "arrow.uturn.backward", badge: nil) { $0.undo() },
            Command(id: "redo", title: "Redo", subtitle: "Re-apply reverted pipeline edit",
                    hint: "⇧⌘Z", icon: "arrow.uturn.forward", badge: nil) { $0.redo() }
        ]
    }

    private var results: [Command] {
        let q = query.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        let filteredActions = actionCommands.filter { item in
            q.isEmpty || item.title.lowercased().contains(q) || item.subtitle.lowercased().contains(q)
        }
        let moduleCommands = ModuleCatalog.search(q).prefix(q.isEmpty ? 8 : 24).map { spec in
            Command(
                id: "module.\(spec.op)",
                title: spec.displayName,
                subtitle: spec.summary,
                hint: "",
                icon: spec.category.symbolName,
                badge: spec.tier == 1 ? "Core" : "Module"
            ) { d in
                d.setOpEnabled(spec.op, true)
                d.activePrototype = .focus
                d.activeDevelopTab = "all"
                d.requestedExpandedOp = spec.op
                d.showToast("\(spec.displayName) active")
            }
        }
        return filteredActions + moduleCommands
    }

    var body: some View {
        ZStack {
            Color.black.opacity(0.50)
                .ignoresSafeArea()
                .onTapGesture { close() }

            VStack(spacing: 0) {
                HStack(spacing: BTSpace.sm) {
                    Image(systemName: "magnifyingglass")
                        .font(.system(size: 12, weight: .medium))
                        .foregroundStyle(BTTheme.textMuted)
                    TextField("Search commands and all \(ModuleCatalog.all.count) modules…", text: $query)
                        .textFieldStyle(.plain)
                        .font(.system(size: 13, weight: .medium))
                        .foregroundStyle(BTTheme.textPrimary)
                        .focused($focused)
                        .onSubmit { runSelected() }
                    Text("ESC")
                        .font(BTTheme.fontBadge)
                        .foregroundStyle(BTTheme.textMuted)
                        .padding(.horizontal, 5)
                        .padding(.vertical, 2)
                        .background(RoundedRectangle(cornerRadius: 3).fill(BTTheme.controlSurface))
                }
                .padding(.horizontal, BTSpace.lg)
                .frame(height: 46)

                Rectangle().fill(BTTheme.hairline).frame(height: 0.75)

                let list = results
                if list.isEmpty {
                    VStack(spacing: BTSpace.xs) {
                        Image(systemName: "questionmark.circle")
                            .font(.system(size: 16))
                            .foregroundStyle(BTTheme.textMuted)
                        Text("No match for “\(query)”")
                            .font(BTTheme.fontLabel)
                            .foregroundStyle(BTTheme.textMuted)
                        Text("Try “dehaze”, “sharpen”, “film”, “noise” or “exposure”.")
                            .font(BTTheme.fontCaption)
                            .foregroundStyle(BTTheme.textMuted)
                    }
                    .frame(maxWidth: .infinity)
                    .padding(.vertical, BTSpace.xl)
                } else {
                    ScrollView(.vertical) {
                        VStack(spacing: 1) {
                            ForEach(Array(list.prefix(20).enumerated()), id: \.element.id) { index, command in
                                let active = index == selection
                                Button {
                                    command.run(doc)
                                    close()
                                } label: {
                                    HStack(spacing: BTSpace.sm) {
                                        Image(systemName: command.icon)
                                            .font(.system(size: 11, weight: .medium))
                                            .foregroundStyle(active ? BTTheme.accentAmber : BTTheme.textSecondary)
                                            .frame(width: 16)
                                        VStack(alignment: .leading, spacing: 1) {
                                            Text(command.title)
                                                .font(.system(size: 12, weight: active ? .semibold : .regular))
                                                .foregroundStyle(BTTheme.textPrimary)
                                                .lineLimit(1)
                                            Text(command.subtitle)
                                                .font(BTTheme.fontCaption)
                                                .foregroundStyle(BTTheme.textMuted)
                                                .lineLimit(1)
                                        }
                                        Spacer(minLength: BTSpace.sm)
                                        if let badge = command.badge {
                                            DarkroomBadge(
                                                badge,
                                                tint: (badge == "Action" || badge == "On" || badge == "Core") ? BTTheme.accentAmber : BTTheme.accentCyan
                                            )
                                        }
                                        if !command.hint.isEmpty {
                                            Text(command.hint)
                                                .font(BTTheme.fontBadge)
                                                .foregroundStyle(BTTheme.textMuted)
                                        }
                                    }
                                    .padding(.horizontal, BTSpace.md)
                                    .frame(height: 36)
                                    .background(active ? BTTheme.controlSurface : Color.clear)
                                    .contentShape(Rectangle())
                                }
                                .buttonStyle(.plain)
                            }
                        }
                        .padding(.vertical, BTSpace.xs)
                    }
                    .scrollIndicators(.never)
                    .frame(maxHeight: 340)
                }

                Rectangle().fill(BTTheme.hairline).frame(height: 0.75)

                HStack(spacing: BTSpace.md) {
                    Text("↩ Run · ⌘K Toggle · Esc Close")
                        .font(BTTheme.fontCaption)
                        .foregroundStyle(BTTheme.textMuted)
                    Spacer(minLength: 0)
                    Text("\(list.count) result\(list.count == 1 ? "" : "s")")
                        .font(BTTheme.fontCaption)
                        .foregroundStyle(BTTheme.textMuted)
                }
                .padding(.horizontal, BTSpace.md)
                .frame(height: 28)
            }
            .frame(width: 540)
            .btCard(BTRadius.lg, fill: BTTheme.panelSurface, stroke: BTTheme.hairlineStrong)
            .shadow(color: Color.black.opacity(0.5), radius: 26, y: 10)
        }
        .onAppear { focused = true }
        .onExitCommand { close() }
        .onChange(of: query) { _, _ in selection = 0 }
    }

    private func runSelected() {
        let list = results
        let idx = list.indices.contains(selection) ? selection : 0
        guard list.indices.contains(idx) else { return }
        list[idx].run(doc)
        close()
    }

    private func close() {
        query = ""
        selection = 0
        doc.showCommandPalette = false
    }
}

// MARK: - Non-Modal Export & Proof Sheet

/// Clean darkroom sheet over the canvas: soft-proof gamut, zebras, EDR headroom,
/// four one-click export recipes and shoot-wide batch actions. No modal freeze.
struct ExportProofSheet: View {
    @Bindable var doc: PipeDocument

    @State private var recipeHover: String?

    private static let gamutOptions: [(title: String, cs: Int32)] = [
        ("Display P3", 1), ("sRGB", 0), ("Adobe RGB", 2), ("Rec.2020", 3)
    ]

    /// Always derived from the document, so the picker can never disagree with the engine.
    private var gamutIndex: Int {
        Self.gamutOptions.firstIndex { $0.cs == doc.softProofCS } ?? 0
    }

    private var pickCount: Int {
        doc.photos.filter { $0.pickFlag == "pick" }.count
    }

    var body: some View {
        ZStack {
            Color.black.opacity(0.55)
                .ignoresSafeArea()
                .onTapGesture { close() }

            card
                .frame(width: 540)
                .fixedSize(horizontal: false, vertical: true)
                .background(
                    RoundedRectangle(cornerRadius: BTRadius.lg)
                        .fill(BTTheme.chromeBase)
                )
                .clipShape(RoundedRectangle(cornerRadius: BTRadius.lg))
                .overlay(
                    RoundedRectangle(cornerRadius: BTRadius.lg)
                        .strokeBorder(BTTheme.hairlineStrong, lineWidth: 0.75)
                )
                .shadow(color: Color.black.opacity(0.55), radius: 30, y: 12)
        }
    }

    /// Content-hugging column: header, opaque panel body, opaque footer. No scroll view and no
    /// expanding spacer, so the card can never stretch into an empty void.
    private var card: some View {
        VStack(spacing: 0) {
            header
            Rectangle().fill(BTTheme.hairline).frame(height: 0.75)

            VStack(alignment: .leading, spacing: BTSpace.md) {
                softProofSection
                recipesSection
                if pickCount > 0 { batchSection }
            }
            .padding(.horizontal, BTSpace.lg)
            .padding(.vertical, BTSpace.md)
            .frame(maxWidth: .infinity, alignment: .leading)
            .background(BTTheme.panelSurface)

            Rectangle().fill(BTTheme.hairline).frame(height: 0.75)
            integrityFooter
        }
    }

    private var header: some View {
        HStack(spacing: BTSpace.sm) {
            Image(systemName: "square.and.arrow.up.on.square")
                .font(.system(size: 12, weight: .semibold))
                .foregroundStyle(BTTheme.accentAmber)
            Text("Export & Proof")
                .font(.system(size: 13, weight: .semibold))
                .foregroundStyle(BTTheme.textPrimary)
            Spacer(minLength: BTSpace.sm)
            Text(doc.currentPhotoURL?.lastPathComponent ?? "No photo")
                .font(BTTheme.fontCaption)
                .foregroundStyle(BTTheme.textMuted)
                .lineLimit(1)
                .truncationMode(.middle)
                .frame(maxWidth: 180, alignment: .trailing)
            Button { close() } label: {
                Image(systemName: "xmark")
                    .font(.system(size: 10.5, weight: .bold))
                    .foregroundStyle(BTTheme.textSecondary)
                    .frame(width: 24, height: 24)
                    .background(RoundedRectangle(cornerRadius: BTRadius.sm).fill(BTTheme.controlSurface))
                    .contentShape(Rectangle())
            }
            .buttonStyle(.plain)
            .help("Close (Esc)")
        }
        .padding(.horizontal, BTSpace.lg)
        .frame(height: 46)
    }

    private var softProofSection: some View {
        VStack(alignment: .leading, spacing: BTSpace.sm) {
            SectionPillHeader(title: "Soft-Proof & Display", icon: "display")

            HStack(spacing: 2) {
                ForEach(Array(Self.gamutOptions.enumerated()), id: \.offset) { index, option in
                    let active = gamutIndex == index
                    Button {
                        doc.softProofCS = option.cs
                        doc.applyDisplayOptions()
                    } label: {
                        Text(option.title)
                            .font(.system(size: 11, weight: active ? .semibold : .medium))
                            .foregroundStyle(active ? BTTheme.textPrimary : BTTheme.textSecondary)
                            .lineLimit(1)
                            .frame(maxWidth: .infinity)
                            .frame(height: 26)
                            .background(
                                RoundedRectangle(cornerRadius: BTRadius.sm)
                                    .fill(active ? BTTheme.controlSurface : BTTheme.panelSurface)
                            )
                            .overlay(alignment: .bottom) {
                                if active {
                                    Capsule()
                                        .fill(BTTheme.accentAmber)
                                        .frame(height: 2)
                                        .padding(.horizontal, BTSpace.sm)
                                }
                            }
                            .contentShape(Rectangle())
                    }
                    .buttonStyle(.plain)
                }
            }
            .padding(2)
            .btCard(BTRadius.md, fill: BTTheme.panelSurface)

            HStack(spacing: BTSpace.sm) {
                DarkroomPillButton(
                    "Clipping Zebras",
                    systemImage: "exclamationmark.triangle",
                    isActive: doc.clippingZebras
                ) {
                    doc.clippingZebras.toggle()
                    doc.applyDisplayOptions()
                }
                DarkroomPillButton(
                    "16-bit EDR",
                    systemImage: "sun.max",
                    isActive: doc.edrEnabled
                ) {
                    doc.edrEnabled.toggle()
                    doc.applyDisplayOptions()
                }
                Spacer(minLength: 0)
            }

            OpticalSlider(
                label: "HDR Headroom",
                value: Binding(
                    get: { Double(doc.hdrHeadroomEv) },
                    set: { doc.hdrHeadroomEv = Float($0); doc.applyDisplayOptions() }
                ),
                range: 0.5...4.0,
                defaultValue: 2.5,
                unit: " EV",
                precision: 2
            )
            .disabled(!doc.edrEnabled)
            .opacity(doc.edrEnabled ? 1 : 0.45)
        }
    }

    private struct Recipe {
        let id: String
        let title: String
        let detail: String
        let icon: String
        let run: (PipeDocument) -> Void
    }

    private let recipes: [Recipe] = [
        Recipe(
            id: "web",
            title: "Web & Social",
            detail: "JPEG 92% · Display P3 / sRGB",
            icon: "globe"
        ) { doc in doc.exportDialog() },
        Recipe(
            id: "hdr",
            title: "Apple HDR Gain Map",
            detail: "ISO 21496-1 adaptive HDR HEIC",
            icon: "sun.max"
        ) { doc in doc.exportHdrDialog() },
        Recipe(
            id: "print",
            title: "Print & Archive",
            detail: "Lossless 16-bit PNG",
            icon: "printer"
        ) { doc in doc.exportDialog() },
        Recipe(
            id: "grade",
            title: "Grade Sidecar",
            detail: "Native, diffable .btgrade",
            icon: "doc.text"
        ) { doc in doc.saveGradeDialog() }
    ]

    private var recipesSection: some View {
        VStack(alignment: .leading, spacing: BTSpace.sm) {
            SectionPillHeader(title: "Quick Export Recipes", icon: "bolt.horizontal")

            LazyVGrid(columns: [GridItem(.flexible(), spacing: BTSpace.sm),
                                GridItem(.flexible(), spacing: BTSpace.sm)],
                      spacing: BTSpace.sm) {
                ForEach(recipes, id: \.id) { recipe in
                    let hovering = recipeHover == recipe.id
                    Button {
                        recipe.run(doc)
                    } label: {
                        HStack(spacing: BTSpace.sm) {
                            Image(systemName: recipe.icon)
                                .font(.system(size: 13, weight: .medium))
                                .foregroundStyle(hovering ? BTTheme.accentAmber : BTTheme.textSecondary)
                                .frame(width: 18)
                            VStack(alignment: .leading, spacing: 1.5) {
                                Text(recipe.title)
                                    .font(.system(size: 11.5, weight: .semibold))
                                    .foregroundStyle(BTTheme.textPrimary)
                                    .lineLimit(1)
                                Text(recipe.detail)
                                    .font(BTTheme.fontCaption)
                                    .foregroundStyle(BTTheme.textMuted)
                                    .lineLimit(1)
                                    .truncationMode(.tail)
                            }
                            Spacer(minLength: 0)
                        }
                        .padding(.horizontal, BTSpace.sm + 2)
                        .padding(.vertical, BTSpace.sm)
                        .frame(maxWidth: .infinity, alignment: .leading)
                        .btCard(
                            BTRadius.md,
                            fill: hovering ? BTTheme.controlSurface : BTTheme.panelSurface,
                            stroke: hovering ? BTTheme.hairlineStrong : BTTheme.hairline
                        )
                        .contentShape(Rectangle())
                    }
                    .buttonStyle(.plain)
                    .onHover { recipeHover = $0 ? recipe.id : (recipeHover == recipe.id ? nil : recipeHover) }
                }
            }
        }
    }

    private var batchSection: some View {
        VStack(alignment: .leading, spacing: BTSpace.sm) {
            SectionPillHeader(title: "Batch Shoot", icon: "rectangle.stack", count: pickCount)
            DarkroomPillButton(
                "Sync Current Edits to All Picks",
                systemImage: "square.stack.3d.down.right",
                isActive: false
            ) { doc.syncEditsToPicks() }
        }
    }

    private var integrityFooter: some View {
        HStack(spacing: BTSpace.md) {
            footerStat("GPU", doc.stats.gpu_ms > 0 ? String(format: "%.1fms", doc.stats.gpu_ms) : "—")
            footerStat("Dispatches", "\(doc.stats.dispatches)")
            footerStat("NaN", "\(doc.nanCount)")
            footerStat("ANE", doc.usedAne ? "active" : "idle")
            Spacer(minLength: 0)
        }
        .padding(.horizontal, BTSpace.lg)
        .frame(height: 32)
        .background(BTTheme.chromeBase)
    }

    private func footerStat(_ label: String, _ value: String) -> some View {
        HStack(spacing: 3) {
            Text(label)
                .font(BTTheme.fontCaption)
                .foregroundStyle(BTTheme.textMuted)
            Text(value)
                .font(BTTheme.fontBadge)
                .foregroundStyle(BTTheme.textSecondary)
                .monospacedDigit()
        }
        .lineLimit(1)
    }

    private func close() {
        doc.showExportDrawer = false
    }
}

// MARK: - Screenshot Capture (composites live Metal drawable into the PNG)

@MainActor
enum ScreenshotCapture {

    /// Recursively locates the first `EDRCanvasNSView` inside the window's view tree.
    static func findMetalCanvas(in view: NSView) -> EDRCanvasNSView? {
        if let canvas = view as? EDRCanvasNSView { return canvas }
        for sub in view.subviews {
            if let found = findMetalCanvas(in: sub) { return found }
        }
        return nil
    }

    /// Forces one synchronous Metal render and copies the pixels into `rect` of the
    /// composite bitmap. The render texture matches the view's own drawable size so the
    /// aspect ratio is identical to what the live MTKView shows.
    static func stampMetalPixels(
        canvas: EDRCanvasNSView,
        into target: NSBitmapImageRep,
        rect: NSRect,
        scale: CGFloat
    ) {
        guard let device = canvas.device else { return }

        let drawable = canvas.drawableSize
        var w = Int(max(1, drawable.width.rounded()))
        var h = Int(max(1, drawable.height.rounded()))
        if w <= 2 || h <= 2 {
            w = Int(max(1, (rect.width * scale).rounded()))
            h = Int(max(1, (rect.height * scale).rounded()))
        }
        guard w > 1, h > 1 else { return }

        let desc = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .rgba16Float,
            width: w,
            height: h,
            mipmapped: false
        )
        desc.storageMode = .shared
        desc.usage = [.shaderRead, .shaderWrite, .renderTarget]
        guard let tex = device.makeTexture(descriptor: desc),
              let eng = canvas.engine else { return }

        let texPtr = Unmanaged.passUnretained(tex as AnyObject).toOpaque()
        var stats = bt_stats_c()
        let ok: Bool
        if canvas.renderOriginalOnly || canvas.isHoldingOriginal || canvas.compareMode == .holdOriginal {
            ok = bt_render_original_to_texture(eng, texPtr, &stats)
        } else {
            ok = bt_render_to_texture(eng, texPtr, &stats)
        }
        guard ok else { return }

        // The engine renders extended-linear Display P3 into an rgba16Float texture. Unpack
        // the IEEE-754 half floats, apply the sRGB transfer curve and tag the bitmap Display
        // P3 so the PNG matches what the live CAMetalLayer shows on the panel.
        let cs = CGColorSpace(name: CGColorSpace.displayP3)
            ?? CGColorSpace(name: CGColorSpace.sRGB)
            ?? CGColorSpaceCreateDeviceRGB()
        var halfPixels = [UInt16](repeating: 0, count: w * h * 4)
        halfPixels.withUnsafeMutableBytes { buf in
            guard let base = buf.baseAddress else { return }
            tex.getBytes(
                base,
                bytesPerRow: w * 4 * MemoryLayout<UInt16>.size,
                from: MTLRegionMake2D(0, 0, w, h),
                mipmapLevel: 0
            )
        }

        guard let outCtx = CGContext(
            data: nil,
            width: w,
            height: h,
            bitsPerComponent: 8,
            bytesPerRow: w * 4,
            space: cs,
            bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue
        ) else { return }

        // EDR highlights above 1.0 clip gracefully to white, which is what an 8-bit
        // screenshot should show.
        if let outData = outCtx.data {
            let out = outData.bindMemory(to: UInt8.self, capacity: w * h * 4)
            func srgbEncode(_ c: Float) -> UInt8 {
                let v = min(1.0, max(0.0, c))
                let s = v <= 0.0031308 ? v * 12.92 : 1.055 * powf(v, 1.0 / 2.4) - 0.055
                return UInt8(min(255.0, max(0.0, s * 255.0 + 0.5)))
            }
            for i in 0..<(w * h) {
                out[i * 4 + 0] = srgbEncode(Float(Float16(bitPattern: halfPixels[i * 4 + 0])))
                out[i * 4 + 1] = srgbEncode(Float(Float16(bitPattern: halfPixels[i * 4 + 1])))
                out[i * 4 + 2] = srgbEncode(Float(Float16(bitPattern: halfPixels[i * 4 + 2])))
                out[i * 4 + 3] = 255
            }
        }

        guard let cg = outCtx.makeImage() else { return }
        guard let bitmapCtx = NSGraphicsContext(bitmapImageRep: target) else { return }
        NSGraphicsContext.saveGraphicsState()
        defer { NSGraphicsContext.restoreGraphicsState() }
        NSGraphicsContext.current = bitmapCtx
        bitmapCtx.cgContext.draw(
            cg,
            in: CGRect(x: rect.minX, y: rect.minY, width: rect.width, height: rect.height)
        )
    }

    /// Captures the window: the photo is drawn first, then the SwiftUI chrome is layered
    /// on top so the floating dock, scopes and overlays stay visible over the Metal pixels.
    @MainActor
    static func writeWindowScreenshot(window: NSWindow, to path: String) -> Bool {
        guard let content = window.contentView else { return false }
        content.layoutSubtreeIfNeeded()
        let bounds = content.bounds
        guard bounds.width > 1, bounds.height > 1 else { return false }

        let scale = window.backingScaleFactor
        let canvas = findMetalCanvas(in: content)

        var canvasRect: NSRect = .zero
        if let canvas {
            canvasRect = canvas.convert(canvas.bounds, to: content)
            if content.isFlipped {
                canvasRect.origin.y = bounds.height - canvasRect.maxY
            }
        }

        // 1) Composite bitmap: black canvas well, then the live Metal photo stamped on top.
        guard let composite = NSBitmapImageRep(
            bitmapDataPlanes: nil,
            pixelsWide: Int((bounds.width * scale).rounded()),
            pixelsHigh: Int((bounds.height * scale).rounded()),
            bitsPerSample: 8,
            samplesPerPixel: 4,
            hasAlpha: true,
            isPlanar: false,
            colorSpaceName: .deviceRGB,
            bytesPerRow: 0,
            bitsPerPixel: 0
        ) else { return false }
        composite.size = bounds.size
        NSGraphicsContext.saveGraphicsState()
        NSGraphicsContext.current = NSGraphicsContext(bitmapImageRep: composite)
        NSColor.black.setFill()
        bounds.fill()
        NSGraphicsContext.restoreGraphicsState()

        if let canvas {
            stampMetalPixels(canvas: canvas, into: composite, rect: canvasRect, scale: scale)
        }

        // 2) Cache the SwiftUI chrome with the MTKView hidden: cacheDisplay also snapshots a
        //    CAMetalLayer, so leaving it visible would paint the photo a second time.
        if let canvas {
            canvas.isHidden = true
            CATransaction.flush()
        }
        defer { canvas?.isHidden = false }

        guard let chromeRep = content.bitmapImageRepForCachingDisplay(in: bounds) else {
            return writePNG(composite, to: path)
        }
        chromeRep.size = bounds.size
        content.cacheDisplay(in: bounds, to: chromeRep)

        // 3) The chrome layer is authoritative everywhere except inside the canvas frame, where
        //    the opaque canvas well marks the photo's own pixels. Anything there that is darker
        //    than the well is a translucent dim (the export / ⌘K backdrop, glass shadows), so it
        //    multiplies the photo instead of punching a black hole through it — the photo stays
        //    visible underneath every overlay. Opaque chrome (docks, scopes, sheets) always wins.
        if let chromePx = chromeRep.bitmapData,
           let targetPx = composite.bitmapData,
           chromeRep.samplesPerPixel >= 3, composite.samplesPerPixel >= 3 {
            let cbpr = chromeRep.bytesPerRow
            let tbpr = composite.bytesPerRow
            let cpp = chromeRep.samplesPerPixel
            let tpp = composite.samplesPerPixel
            let rows = min(chromeRep.pixelsHigh, composite.pixelsHigh)
            let cols = min(chromeRep.pixelsWide, composite.pixelsWide)

            // Canvas frame in device pixels. `canvasRect` is already in top-left coordinates
            // (the hosting view is flipped and the conversion above accounts for it), and
            // bitmapData row 0 is the hottest row, so rows line up one-to-one.
            let cMinX = Int((canvasRect.minX * scale).rounded())
            let cMaxX = Int(((canvasRect.minX + canvasRect.width) * scale).rounded())
            let cMinY = Int((canvasRect.minY * scale).rounded())
            let cMaxY = Int(((canvasRect.minY + canvasRect.height) * scale).rounded())

            for y in 0..<rows {
                let cRow = y * cbpr
                let tRow = y * tbpr
                let onCanvasRow = y >= cMinY && y < cMaxY
                for x in 0..<cols {
                    let ci = cRow + x * cpp
                    let ti = tRow + x * tpp
                    let r = Int(chromePx[ci]), g = Int(chromePx[ci + 1]), b = Int(chromePx[ci + 2])
                    let a = cpp >= 4 ? Int(chromePx[ci + 3]) : 255

                    guard onCanvasRow, x >= cMinX, x < cMaxX else {
                        targetPx[ti] = UInt8(clamping: r)
                        targetPx[ti + 1] = UInt8(clamping: g)
                        targetPx[ti + 2] = UInt8(clamping: b)
                        targetPx[ti + 3] = 255
                        continue
                    }

                    // The canvas well (#0C0C0E) is the photo's window: keep the render there.
                    let isWell = a <= 8
                        || (abs(r - 12) <= 6 && abs(g - 12) <= 6 && abs(b - 14) <= 6)
                    if isWell { continue }

                    let rr = min(1.0, Double(r) / 12.0)
                    let gr = min(1.0, Double(g) / 12.0)
                    let br = min(1.0, Double(b) / 14.0)
                    if (rr + gr + br) / 3.0 < 0.92 {
                        // Translucent dim over the photo: darken it, never erase it.
                        targetPx[ti] = UInt8(clamping: Int(Double(targetPx[ti]) * rr))
                        targetPx[ti + 1] = UInt8(clamping: Int(Double(targetPx[ti + 1]) * gr))
                        targetPx[ti + 2] = UInt8(clamping: Int(Double(targetPx[ti + 2]) * br))
                        targetPx[ti + 3] = 255
                    } else {
                        targetPx[ti] = UInt8(clamping: r)
                        targetPx[ti + 1] = UInt8(clamping: g)
                        targetPx[ti + 2] = UInt8(clamping: b)
                        targetPx[ti + 3] = 255
                    }
                }
            }
        }

        return writePNG(composite, to: path)
    }

    private static func writePNG(_ rep: NSBitmapImageRep, to path: String) -> Bool {
        guard let pngData = rep.representation(using: .png, properties: [:]) else { return false }
        let url = URL(fileURLWithPath: path)
        try? FileManager.default.createDirectory(
            at: url.deletingLastPathComponent(),
            withIntermediateDirectories: true
        )
        return (try? pngData.write(to: url)) != nil
    }
}

// MARK: - App Delegate

@MainActor
final class BlazingtableAppDelegate: NSObject, NSApplicationDelegate, NSMenuItemValidation {

    private var window: NSWindow?
    private var doc: PipeDocument?
    private let config: LaunchConfig
    private var keyMonitor: GlobalKeyMonitor?

    init(config: LaunchConfig) {
        self.config = config
    }

    func applicationDidFinishLaunching(_ notification: Notification) {
        buildMenus()

        let document = PipeDocument(liveSessionName: config.liveSession)
        document.activePrototype = config.prototype
        if let tab = config.tab { document.activeDevelopTab = tab }
        if config.splitCompare { document.compareMode = .splitWipe }
        self.doc = document
        document.startLiveSocket()

        buildWindow(doc: document)

        if let input = config.inputPath {
            let url = URL(fileURLWithPath: (input as NSString).expandingTildeInPath)
            document.openURL(url, gradePath: config.gradePath.map { ($0 as NSString).expandingTildeInPath })
        }

        keyMonitor = GlobalKeyMonitor(doc: document)
        keyMonitor?.install()

        if config.openPalette { document.showCommandPalette = true }
        if config.openExportSheet { document.showExportDrawer = true }

        if let shot = config.screenshotPath {
            scheduleScreenshot(to: shot)
        }
    }

    private func buildWindow(doc: PipeDocument) {
        let frame = NSRect(x: 0, y: 0, width: 1480, height: 920)
        let win = NSWindow(
            contentRect: frame,
            styleMask: [.titled, .closable, .miniaturizable, .resizable, .fullSizeContentView],
            backing: .buffered,
            defer: false
        )
        let root = BlazingtableRootView(doc: doc)
        win.contentView = NSHostingView(rootView: root)
        win.title = "Blazingtable"
        win.titlebarAppearsTransparent = true
        win.titleVisibility = .hidden
        win.appearance = NSAppearance(named: .darkAqua)
        win.backgroundColor = NSColor(red: 0.082, green: 0.082, blue: 0.090, alpha: 1.0)
        win.isMovableByWindowBackground = false
        win.minSize = NSSize(width: 1080, height: 700)
        win.center()
        win.makeKeyAndOrderFront(nil)
        self.window = win
        NSApp.activate(ignoringOtherApps: true)
    }

    // MARK: Screenshot Path

    private func scheduleScreenshot(to path: String) {
        Task { @MainActor in
            try? await Task.sleep(for: .milliseconds(1500))
            guard let win = self.window else {
                NSApp.terminate(nil)
                return
            }
            _ = ScreenshotCapture.writeWindowScreenshot(window: win, to: path)
            try? await Task.sleep(for: .milliseconds(140))
            self.keyMonitor?.remove()
            self.doc?.shutdown()
            NSApp.terminate(nil)
        }
    }

    func applicationShouldTerminateAfterLastWindowClosed(_ sender: NSApplication) -> Bool { true }

    func applicationWillTerminate(_ notification: Notification) {
        keyMonitor?.remove()
        doc?.shutdown()
    }

    // MARK: - Menu Bar

    private func buildMenus() {
        let mainMenu = NSMenu()

        // App menu
        let appMenuItem = NSMenuItem()
        let appMenu = NSMenu()
        appMenu.addItem(
            withTitle: "About Blazingtable",
            action: #selector(NSApplication.orderFrontStandardAboutPanel(_:)),
            keyEquivalent: ""
        )
        appMenu.addItem(.separator())
        appMenu.addItem(
            withTitle: "Hide Blazingtable",
            action: #selector(NSApplication.hide(_:)),
            keyEquivalent: "h"
        )
        appMenu.addItem(.separator())
        appMenu.addItem(
            withTitle: "Quit Blazingtable",
            action: #selector(NSApplication.terminate(_:)),
            keyEquivalent: "q"
        )
        appMenuItem.submenu = appMenu
        mainMenu.addItem(appMenuItem)

        // File
        let fileItem = NSMenuItem()
        let fileMenu = NSMenu(title: "File")
        fileMenu.addItem(withTitle: "Open RAW or Folder…", action: #selector(openDocument(_:)), keyEquivalent: "o")
        fileMenu.addItem(withTitle: "Open Folder as Contact Sheet…", action: #selector(openFolder(_:)), keyEquivalent: "O")
        fileMenu.addItem(.separator())
        fileMenu.addItem(withTitle: "Save .btgrade Grade", action: #selector(saveGrade(_:)), keyEquivalent: "s")
        fileMenu.addItem(.separator())
        fileMenu.addItem(withTitle: "Export & Proof…", action: #selector(toggleExportSheet(_:)), keyEquivalent: "e")
        let hdrItem = NSMenuItem(
            title: "Export HDR Gain Map…",
            action: #selector(exportHdr(_:)),
            keyEquivalent: "e"
        )
        hdrItem.keyEquivalentModifierMask = [.command, .shift]
        fileMenu.addItem(hdrItem)
        fileMenu.addItem(.separator())
        fileMenu.addItem(withTitle: "Close Window", action: #selector(NSWindow.performClose(_:)), keyEquivalent: "w")
        fileItem.submenu = fileMenu
        mainMenu.addItem(fileItem)

        // Edit
        let editItem = NSMenuItem()
        let editMenu = NSMenu(title: "Edit")
        editMenu.addItem(withTitle: "Undo", action: #selector(undoEdit(_:)), keyEquivalent: "z")
        let redoItem = NSMenuItem(title: "Redo", action: #selector(redoEdit(_:)), keyEquivalent: "z")
        redoItem.keyEquivalentModifierMask = [.command, .shift]
        editMenu.addItem(redoItem)
        editMenu.addItem(.separator())
        editMenu.addItem(withTitle: "Reset All Edits", action: #selector(resetAllEdits(_:)), keyEquivalent: "r")
        editMenu.addItem(.separator())
        editMenu.addItem(withTitle: "Command Palette…", action: #selector(openCommandPalette(_:)), keyEquivalent: "k")
        editMenu.addItem(.separator())
        editMenu.addItem(withTitle: "Copy", action: #selector(NSText.copy(_:)), keyEquivalent: "c")
        editMenu.addItem(withTitle: "Select All", action: #selector(NSText.selectAll(_:)), keyEquivalent: "a")
        editItem.submenu = editMenu
        mainMenu.addItem(editItem)

        // View
        let viewItem = NSMenuItem()
        let viewMenu = NSMenu(title: "View")
        viewMenu.addItem(withTitle: "Fit to Window", action: #selector(fitView(_:)), keyEquivalent: "0")
        let zoomItem = NSMenuItem(title: "Zoom to 100%", action: #selector(zoom100(_:)), keyEquivalent: "0")
        zoomItem.keyEquivalentModifierMask = [.command, .option]
        viewMenu.addItem(zoomItem)
        viewMenu.addItem(.separator())
        viewMenu.addItem(withTitle: "Toggle Compare", action: #selector(toggleCompare(_:)), keyEquivalent: "\\")
        viewMenu.addItem(withTitle: "Toggle Clipping Zebras", action: #selector(toggleZebras(_:)), keyEquivalent: "j")
        viewMenu.addItem(.separator())
        viewMenu.addItem(withTitle: "Toggle Filmstrip", action: #selector(toggleFilmstrip(_:)), keyEquivalent: "")
        viewMenu.addItem(withTitle: "Solo Canvas", action: #selector(toggleSoloCanvas(_:)), keyEquivalent: "")
        viewMenu.addItem(.separator())
        viewMenu.addItem(withTitle: "Previous Photo", action: #selector(prevPhoto(_:)), keyEquivalent: "[")
        viewMenu.addItem(withTitle: "Next Photo", action: #selector(nextPhoto(_:)), keyEquivalent: "]")
        viewItem.submenu = viewMenu
        mainMenu.addItem(viewItem)

        // Workspace (⌘1 Develop · ⌘2 Canvas · ⌘3 Cull — no collisions)
        let protoItem = NSMenuItem()
        let protoMenu = NSMenu(title: "Workspace")
        protoMenu.addItem(withTitle: "Develop", action: #selector(useFocus(_:)), keyEquivalent: "1")
        protoMenu.addItem(withTitle: "Canvas", action: #selector(useAperture(_:)), keyEquivalent: "2")
        protoMenu.addItem(withTitle: "Cull", action: #selector(useVelocity(_:)), keyEquivalent: "3")
        protoItem.submenu = protoMenu
        mainMenu.addItem(protoItem)

        // Window
        let windowItem = NSMenuItem()
        let windowMenu = NSMenu(title: "Window")
        windowMenu.addItem(withTitle: "Minimize", action: #selector(NSWindow.performMiniaturize(_:)), keyEquivalent: "m")
        windowMenu.addItem(withTitle: "Zoom", action: #selector(NSWindow.performZoom(_:)), keyEquivalent: "")
        windowMenu.addItem(.separator())
        windowMenu.addItem(withTitle: "Bring All to Front", action: #selector(NSApplication.arrangeInFront(_:)), keyEquivalent: "")
        windowItem.submenu = windowMenu
        mainMenu.addItem(windowItem)

        NSApp.mainMenu = mainMenu
        NSApp.windowsMenu = windowMenu
    }

    // MARK: - Menu Actions

    @objc private func openDocument(_ sender: Any?) { doc?.openPanelDialog() }
    @objc private func openFolder(_ sender: Any?) { doc?.openPanelDialog() }
    @objc private func saveGrade(_ sender: Any?) { doc?.saveGradeDialog() }
    @objc private func exportImage(_ sender: Any?) { doc?.exportDialog() }
    @objc private func exportHdr(_ sender: Any?) { doc?.exportHdrDialog() }
    @objc private func undoEdit(_ sender: Any?) { doc?.undo() }
    @objc private func redoEdit(_ sender: Any?) { doc?.redo() }
    @objc private func resetAllEdits(_ sender: Any?) { doc?.resetAllEdits() }
    @objc private func fitView(_ sender: Any?) { doc?.resetZoom() }
    @objc private func zoom100(_ sender: Any?) { doc?.zoomTo100() }
    @objc private func prevPhoto(_ sender: Any?) { doc?.stepPhoto(-1) }
    @objc private func nextPhoto(_ sender: Any?) { doc?.stepPhoto(1) }

    @objc private func openCommandPalette(_ sender: Any?) {
        doc?.showCommandPalette.toggle()
    }

    @objc private func toggleExportSheet(_ sender: Any?) {
        doc?.showExportDrawer.toggle()
    }

    @objc private func toggleFilmstrip(_ sender: Any?) {
        doc?.showFilmstrip.toggle()
    }

    @objc private func toggleSoloCanvas(_ sender: Any?) {
        doc?.isSoloCanvas.toggle()
    }

    @objc private func toggleCompare(_ sender: Any?) {
        guard let doc else { return }
        doc.compareMode = doc.compareMode == .off ? .splitWipe : .off
    }

    @objc private func toggleZebras(_ sender: Any?) {
        guard let doc else { return }
        doc.clippingZebras.toggle()
        doc.applyDisplayOptions()
    }

    @objc private func useAperture(_ sender: Any?) { doc?.activePrototype = .aperture }
    @objc private func useFocus(_ sender: Any?) { doc?.activePrototype = .focus }
    @objc private func useVelocity(_ sender: Any?) { doc?.activePrototype = .velocity }

    func validateMenuItem(_ menuItem: NSMenuItem) -> Bool {
        switch menuItem.action {
        case #selector(undoEdit(_:)): return doc?.canUndo ?? false
        case #selector(redoEdit(_:)): return doc?.canRedo ?? false
        case #selector(prevPhoto(_:)), #selector(nextPhoto(_:)): return (doc?.photos.isEmpty == false)
        case #selector(zoom100(_:)), #selector(fitView(_:)): return doc?.currentPhotoURL != nil
        case #selector(toggleExportSheet(_:)): return doc?.currentPhotoURL != nil
        case #selector(toggleCompare(_:)): return doc?.currentPhotoURL != nil
        case #selector(useFocus(_:)): return true
        case #selector(useAperture(_:)): return true
        case #selector(useVelocity(_:)): return true
        default: return true
        }
    }
}

// MARK: - Global Keyboard Monitor (flagship hold-key shortcuts)

/// Listens app-wide so the same gestures work in Develop, Canvas and Cull.
/// Every shortcut is suppressed while a text field owns the responder chain,
/// so typing in the ⌘K search or the All-46 filter never steals keystrokes.
@MainActor
final class GlobalKeyMonitor {

    private static let speedEditKeys: Set<String> = ["q", "w", "a", "s", "1", "2", "z"]

    private weak var doc: PipeDocument?
    private var monitors: [Any] = []
    private var heldKeys: Set<String> = []

    init(doc: PipeDocument) {
        self.doc = doc
    }

    func install() {
        guard monitors.isEmpty else { return }
        let downMonitor = NSEvent.addLocalMonitorForEvents(matching: [.keyDown]) { [weak self] event in
            var forwarded: NSEvent? = event
            MainActor.assumeIsolated {
                forwarded = self?.handle(event) ?? event
            }
            return forwarded
        }
        if let downMonitor { monitors.append(downMonitor) }

        let upMonitor = NSEvent.addLocalMonitorForEvents(matching: [.keyUp]) { [weak self] event in
            MainActor.assumeIsolated {
                self?.handleKeyUp(event)
            }
            return event
        }
        if let upMonitor { monitors.append(upMonitor) }
    }

    func remove() {
        for monitor in monitors { NSEvent.removeMonitor(monitor) }
        monitors.removeAll()
    }

    // MARK: Typing guard

    private static func isEditingText(_ window: NSWindow?) -> Bool {
        guard let responder = window?.firstResponder else { return false }
        if responder is NSTextView { return true }
        if let field = responder as? NSTextField {
            return field.isEditable
        }
        return false
    }

    // MARK: Key down

    private func handle(_ event: NSEvent) -> NSEvent? {
        guard let doc else { return event }
        let flags = event.modifierFlags.intersection(.deviceIndependentFlagsMask)
        let typing = Self.isEditingText(NSApp.keyWindow)

        // Modal overlays always close on Escape, even while searching.
        if event.keyCode == 53 {
            if doc.showExportDrawer { doc.showExportDrawer = false; return nil }
            if doc.showCommandPalette { doc.showCommandPalette = false; return nil }
            return event
        }

        // Every remaining shortcut is command-free and requires a quiet text field.
        guard !typing, flags.isDisjoint(with: [.command, .control, .option]) else { return event }
        let key = (event.charactersIgnoringModifiers ?? "").lowercased()

        if doc.activePrototype == .velocity {
            switch key {
            case "p": doc.setPickFlag("pick"); return nil
            case "x": doc.setPickFlag("reject"); return nil
            case "u": doc.setPickFlag("unflagged"); return nil
            case "0", "1", "2", "3", "4", "5":
                if let rating = Int(key) { doc.setRating(rating) }
                return nil
            default: break
            }
            if event.keyCode == 123 { doc.stepPhoto(-1); return nil }
            if event.keyCode == 124 { doc.stepPhoto(1); return nil }
        }

        // Speed Edit hold-keys
        if doc.activePrototype != .velocity && Self.speedEditKeys.contains(key) {
            if doc.speedEditKey == nil {
                doc.beginSpeedEdit(key: key)
            }
            heldKeys.insert(key)
            return nil
        }

        switch event.keyCode {
        case 49: // Space — reset the held Speed Edit parameter
            if doc.speedEditKey != nil {
                doc.resetSpeedEdit()
                return nil
            }
            return event
        case 48: // Tab — solo canvas
            doc.isSoloCanvas.toggle()
            return nil
        case 3: // F — filmstrip
            doc.showFilmstrip.toggle()
            return nil
        default:
            break
        }

        switch key {
        case "\\":
            doc.isHoldingOriginal = true
            return nil
        case "c":
            doc.setCropMode(!doc.cropModeActive)
            return nil
        case "m":
            doc.aiMaskPickMode.toggle()
            return nil
        case "j":
            doc.clippingZebras.toggle()
            doc.applyDisplayOptions()
            return nil
        default:
            return event
        }
    }

    // MARK: Key up

    private func handleKeyUp(_ event: NSEvent) {
        guard let doc else { return }
        let key = (event.charactersIgnoringModifiers ?? "").lowercased()

        if key == "\\" {
            doc.isHoldingOriginal = false
        }

        if heldKeys.contains(key) {
            heldKeys.remove(key)
            if doc.speedEditKey != nil { doc.endSpeedEdit() }
        }
    }
}

// MARK: - Entry Point

let launchConfig = LaunchConfig.parse(CommandLine.arguments)
let app = NSApplication.shared
let appDelegate = BlazingtableAppDelegate(config: launchConfig)
app.delegate = appDelegate
app.setActivationPolicy(.regular)
app.run()
