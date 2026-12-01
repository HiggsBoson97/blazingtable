// Blazingtable.app (v0.5.0) — Native macOS Swift 6 + AppKit + MTKView Darkroom
// Zero frozen C param structs: 100% unified JSON PipeState shared with blazingtable-cli,
// instant embedded-preview filmstrip, smooth zoom/pan, canvas click AI masking,
// UndoManager, .xmp save/load, and 120 Hz live CLI <-> Desktop co-editing over Unix socket.

import AppKit
import Metal
import MetalKit
import Foundation
import UniformTypeIdentifiers

// MARK: - Interactive Zoom/Pan + Click-to-Mask MTKView

final class DarkroomCanvasView: MTKView, MTKViewDelegate {
    var engine: OpaquePointer?
    var onStats: ((bt_stats_c) -> Void)?
    var onCanvasClickMask: ((Float, Float, Int32) -> Void)?
    var onFilesDropped: (([URL]) -> Void)?
    var needsRender = true
    var aiMaskPickMode = false

    // Smooth canvas zoom & pan via CALayer affine transform (zero GPU re-alloc on zoom!)
    var zoomScale: CGFloat = 1.0 { didSet { applyTransform() } }
    var panOffset: CGPoint = .zero { didSet { applyTransform() } }
    private var dragStart: CGPoint?
    private var panStart: CGPoint = .zero

    override init(frame frameRect: NSRect, device: MTLDevice?) {
        super.init(frame: frameRect, device: device)
        self.framebufferOnly = false
        // v0.7.0 True 16-bit Float EDR Canvas (+4 stops / 1,600 nits on Apple XDR displays!)
        self.colorPixelFormat = .rgba16Float
        self.preferredFramesPerSecond = 120
        self.enableSetNeedsDisplay = false
        self.isPaused = false
        self.delegate = self
        self.wantsLayer = true
        if let layer = self.layer as? CAMetalLayer {
            layer.colorspace = CGColorSpace(name: CGColorSpace.extendedLinearDisplayP3)
            layer.wantsExtendedDynamicRangeContent = true
            layer.framebufferOnly = false
        }
        registerForDraggedTypes([.fileURL])
    }

    required init(coder: NSCoder) { fatalError("init(coder:) not supported") }

    func resetZoom() {
        zoomScale = 1.0
        panOffset = .zero
    }

    private func applyTransform() {
        guard let l = self.layer else { return }
        CATransaction.begin()
        CATransaction.setDisableActions(true)
        let cx = bounds.midX
        let cy = bounds.midY
        var t = CATransform3DIdentity
        t = CATransform3DTranslate(t, cx + panOffset.x, cy + panOffset.y, 0)
        t = CATransform3DScale(t, zoomScale, zoomScale, 1)
        t = CATransform3DTranslate(t, -cx, -cy, 0)
        l.sublayerTransform = t
        CATransaction.commit()
    }

    override func magnify(with event: NSEvent) {
        zoomScale = max(0.5, min(8.0, zoomScale * (1.0 + event.magnification)))
    }

    override func scrollWheel(with event: NSEvent) {
        if event.modifierFlags.contains(.command) || event.modifierFlags.contains(.option) {
            zoomScale = max(0.5, min(8.0, zoomScale * (1.0 + event.scrollingDeltaY * 0.01)))
        } else if zoomScale > 1.01 {
            panOffset.x += event.scrollingDeltaX * 1.5
            panOffset.y -= event.scrollingDeltaY * 1.5
        }
    }

    override func mouseDown(with event: NSEvent) {
        let p = convert(event.locationInWindow, from: nil)
        if aiMaskPickMode {
            let nx = Float(max(0.0, min(1.0, p.x / max(1.0, bounds.width))))
            let ny = Float(max(0.0, min(1.0, 1.0 - (p.y / max(1.0, bounds.height)))))
            let label: Int32 = event.modifierFlags.contains(.option) ? 0 : 1
            onCanvasClickMask?(nx, ny, label)
            return
        }
        dragStart = p
        panStart = panOffset
    }

    override func mouseDragged(with event: NSEvent) {
        guard !aiMaskPickMode, let start = dragStart else { return }
        let p = convert(event.locationInWindow, from: nil)
        panOffset = CGPoint(x: panStart.x + (p.x - start.x), y: panStart.y + (p.y - start.y))
    }

    override func mouseUp(with event: NSEvent) {
        dragStart = nil
    }

    override func draggingEntered(_ sender: NSDraggingInfo) -> NSDragOperation { .copy }

    override func performDragOperation(_ sender: NSDraggingInfo) -> Bool {
        guard let items = sender.draggingPasteboard.readObjects(forClasses: [NSURL.self]) as? [URL],
              !items.isEmpty else { return false }
        onFilesDropped?(items)
        return true
    }

    func mtkView(_ view: MTKView, drawableSizeWillChange size: CGSize) {
        needsRender = true
    }

    func draw(in view: MTKView) {
        guard needsRender, let eng = engine, let drawable = currentDrawable else { return }
        needsRender = false
        var stats = bt_stats_c()
        let texPtr = Unmanaged.passUnretained(drawable.texture as AnyObject).toOpaque()
        if bt_render_to_texture(eng, texPtr, &stats) {
            drawable.present()
            if let cb = onStats {
                DispatchQueue.main.async { cb(stats) }
            }
        }
    }
}

// MARK: - Unified JSON Edit State (drives 100% of PipeState — zero C struct fields)

struct EditModel: Equatable {
    var exposureEv: Float = 0.0
    var exposureBlack: Float = 0.0
    var toneMapper: String = "agx"  // "agx" | "sigmoid" | "filmicrgb"
    var agxContrast: Float = 2.75
    var sigmoidContrast: Float = 1.5
    var cbContrast: Float = 0.08
    var cbVibrance: Float = 0.15
    var cbSaturation: Float = 0.0
    var teEnabled: Bool = false
    var teShadows: Float = 0.0
    var teHighlights: Float = 0.0
    var hazeEnabled: Bool = false
    var hazeStrength: Float = 0.35
    var vignetteEnabled: Bool = false
    var vignetteBrightness: Float = -0.35
    var grainEnabled: Bool = false
    var grainStrength: Float = 20.0
    var aiRawDenoiseEnabled: Bool = false
    var aiRawDenoiseStr: Float = 0.65
    var aiRgbDenoiseEnabled: Bool = false
    var aiRgbDenoiseStr: Float = 0.65
    var aiDetailRecovery: Float = 0.35
    var aiMaskEnabled: Bool = false
    var aiMaskMode: String = "subject"
    var aiMaskPointX: Float = 0.5
    var aiMaskPointY: Float = 0.5
    var aiMaskBoostEv: Float = 0.55

    func toJSON() -> String {
        var ops: [[String: Any]] = []
        if aiRawDenoiseEnabled {
            ops.append(["op": "ai_raw_denoise", "enabled": true,
                        "params": ["strength": aiRawDenoiseStr, "blend": 1.0]])
        }
        ops.append(["op": "exposure", "enabled": true, "instance": 0,
                    "params": ["exposure": exposureEv, "black": exposureBlack]])
        if aiMaskEnabled {
            var aiSpec: [String: Any] = ["mode": aiMaskMode]
            if aiMaskMode == "point" {
                aiSpec["points"] = [["x": aiMaskPointX, "y": aiMaskPointY, "label": 1]]
            }
            ops.append([
                "op": "exposure", "enabled": true, "instance": 1,
                "params": ["exposure": aiMaskBoostEv],
                "mask": ["opacity": 100.0, "ai": aiSpec]
            ])
        }
        if teEnabled {
            let ev: [Float] = [
                teShadows * 0.8, teShadows, teShadows * 0.75,
                0, 0, 0,
                teHighlights * 0.75, teHighlights, teHighlights * 0.8
            ]
            ops.append(["op": "toneequal", "enabled": true,
                        "params": ["ev": ev, "smoothing": 1.4, "feathering": 1.0]])
        }
        if hazeEnabled {
            ops.append(["op": "hazeremoval", "enabled": true,
                        "params": ["strength": hazeStrength, "distance": 0.2]])
        }
        ops.append(["op": "colorbalancergb", "enabled": true, "instance": 0,
                    "params": ["contrast": cbContrast, "vibrance": cbVibrance,
                               "saturation_global": cbSaturation]])
        if vignetteEnabled {
            ops.append(["op": "vignette", "enabled": true,
                        "params": ["scale": 80.0, "falloff_scale": 50.0,
                                   "brightness": vignetteBrightness]])
        }
        if grainEnabled {
            ops.append(["op": "grain", "enabled": true,
                        "params": ["strength": grainStrength, "scale": 1600.0]])
        }
        if aiRgbDenoiseEnabled {
            ops.append(["op": "ai_denoise", "enabled": true,
                        "params": ["strength": aiRgbDenoiseStr, "detail_recovery": aiDetailRecovery]])
        }
        if toneMapper == "agx" {
            ops.append(["op": "agx", "enabled": true,
                        "params": ["curve_contrast_around_pivot": agxContrast]])
        } else if toneMapper == "sigmoid" {
            ops.append(["op": "sigmoid", "enabled": true,
                        "params": ["middle_grey_contrast": sigmoidContrast]])
        } else {
            ops.append(["op": "filmicrgb", "enabled": true,
                        "params": ["contrast": 1.25]])
        }
        let doc: [String: Any] = ["ops": ops]
        guard let data = try? JSONSerialization.data(withJSONObject: doc, options: [.prettyPrinted]),
              let str = String(data: data, encoding: .utf8) else {
            return "{\"ops\":[]}"
        }
        return str
    }
}

// MARK: - Main App Delegate

final class BlazingtableAppDelegate: NSObject, NSApplicationDelegate {
    var window: NSWindow!
    var canvas: DarkroomCanvasView!
    var engine: OpaquePointer?
    var hudLabel: NSTextField!
    var scopeView: ScopeHistogramView!
    var filmstripStack: NSStackView!
    var jsonTextView: NSTextView!
    var model = EditModel()
    var undoMgr = UndoManager()
    var edrEnabled: Bool = true
    var zebrasEnabled: Bool = false
    var autoLensEnabled: Bool = true
    var softProofCS: Int32 = 1  // Display P3

    var currentRawURL: URL?
    var filmstripURLs: [URL] = []
    var liveSessionName: String = "desktop"
    var livePushCount: Int = 0

    func applicationDidFinishLaunching(_ notification: Notification) {
        guard let eng = bt_create(nil) else {
            NSLog("Failed to initialize MetalEngine (spatial_kernels.metallib not found)")
            NSApp.terminate(nil)
            return
        }
        engine = eng
        let mtlDev = Unmanaged<MTLDevice>.fromOpaque(bt_get_mtl_device(eng)).takeUnretainedValue()

        // Parse optional CLI args: [image_or_folder] [xmp] [--live-session <name>]
        var initialInput: String?
        var initialXmp: String?
        var i = 1
        while i < CommandLine.arguments.count {
            let a = CommandLine.arguments[i]
            if a == "--live-session", i + 1 < CommandLine.arguments.count {
                liveSessionName = CommandLine.arguments[i + 1]
                i += 2
                continue
            }
            if initialInput == nil { initialInput = a }
            else if initialXmp == nil { initialXmp = a }
            i += 1
        }

        buildMenus()
        buildWindow(device: mtlDev)
        startLiveSocket()

        if let inp = initialInput {
            openURL(URL(fileURLWithPath: inp), xmpPath: initialXmp)
        }
    }

    private func startLiveSocket() {
        guard let eng = engine else { return }
        var errBuf = [CChar](repeating: 0, count: 256)
        let selfPtr = Unmanaged.passUnretained(self).toOpaque()
        let ok = bt_start_live_server(eng, liveSessionName, { ctx in
            guard let ctx = ctx else { return }
            let app = Unmanaged<BlazingtableAppDelegate>.fromOpaque(ctx).takeUnretainedValue()
            DispatchQueue.main.async {
                app.livePushCount += 1
                app.syncJsonEditorFromEngine()
                app.canvas.needsRender = true
                app.hudLabel.stringValue = " LIVE CLI SYNC [session:\(app.liveSessionName)] patch #\(app.livePushCount) · 120 Hz "
            }
        }, selfPtr, &errBuf, Int32(errBuf.count))
        if ok {
            NSLog("Live CLI co-editing socket ready on session '%s'", liveSessionName)
        }
    }

    private func buildMenus() {
        let mainMenu = NSMenu()
        let appItem = NSMenuItem()
        mainMenu.addItem(appItem)
        let appMenu = NSMenu()
        appMenu.addItem(NSMenuItem(title: "Quit Blazingtable", action: #selector(NSApplication.terminate(_:)), keyEquivalent: "q"))
        appItem.submenu = appMenu

        let fileItem = NSMenuItem()
        mainMenu.addItem(fileItem)
        let fileMenu = NSMenu(title: "File")
        fileMenu.addItem(NSMenuItem(title: "Open RAW or Folder…", action: #selector(openDialog), keyEquivalent: "o"))
        fileMenu.addItem(NSMenuItem(title: "Save Darktable .xmp", action: #selector(saveXmpDialog), keyEquivalent: "s"))
        fileMenu.addItem(NSMenuItem(title: "Export Full-Res Image…", action: #selector(exportDialog), keyEquivalent: "e"))
        fileItem.submenu = fileMenu

        let editItem = NSMenuItem()
        mainMenu.addItem(editItem)
        let editMenu = NSMenu(title: "Edit")
        editMenu.addItem(NSMenuItem(title: "Undo", action: #selector(performUndo), keyEquivalent: "z"))
        let redoItem = NSMenuItem(title: "Redo", action: #selector(performRedo), keyEquivalent: "Z")
        redoItem.keyEquivalentModifierMask = [.command, .shift]
        editMenu.addItem(redoItem)
        editMenu.addItem(NSMenuItem(title: "Reset Edits", action: #selector(resetEdits), keyEquivalent: "r"))
        editItem.submenu = editMenu

        let viewItem = NSMenuItem()
        mainMenu.addItem(viewItem)
        let viewMenu = NSMenu(title: "View")
        viewMenu.addItem(NSMenuItem(title: "Zoom to Fit", action: #selector(zoomFit), keyEquivalent: "0"))
        viewMenu.addItem(NSMenuItem(title: "Zoom 100%", action: #selector(zoom100), keyEquivalent: "1"))
        viewMenu.addItem(NSMenuItem(title: "Next Photo", action: #selector(nextPhoto), keyEquivalent: "]"))
        viewMenu.addItem(NSMenuItem(title: "Previous Photo", action: #selector(prevPhoto), keyEquivalent: "["))
        viewItem.submenu = viewMenu

        NSApp.mainMenu = mainMenu
    }

    private func buildWindow(device: MTLDevice) {
        window = NSWindow(
            contentRect: NSRect(x: 60, y: 60, width: 1520, height: 960),
            styleMask: [.titled, .closable, .miniaturizable, .resizable],
            backing: .buffered,
            defer: false
        )
        window.title = "Blazingtable v0.5.0 — Unified Metal 4 / ANE Darkroom [session:\(liveSessionName)]"
        window.appearance = NSAppearance(named: .darkAqua)

        let root = NSView(frame: window.contentView!.bounds)
        root.autoresizingMask = [.width, .height]

        let sidebarW: CGFloat = 340
        let filmstripH: CGFloat = 96

        canvas = DarkroomCanvasView(
            frame: NSRect(x: 0, y: filmstripH,
                          width: root.bounds.width - sidebarW,
                          height: root.bounds.height - filmstripH),
            device: device
        )
        canvas.autoresizingMask = [.width, .height]
        canvas.engine = engine
        canvas.onFilesDropped = { [weak self] urls in
            if let first = urls.first { self?.openURL(first, xmpPath: nil) }
        }
        canvas.onCanvasClickMask = { [weak self] nx, ny, _ in
            guard let self = self else { return }
            self.mutateModel { m in
                m.aiMaskEnabled = true
                m.aiMaskMode = "point"
                m.aiMaskPointX = nx
                m.aiMaskPointY = ny
            }
        }
        root.addSubview(canvas)

        // Live Telemetry HUD
        hudLabel = NSTextField(labelWithString: " Blazingtable v0.5.0 · Drop RAW/Folder or Cmd+O · Live CLI socket: --session \(liveSessionName) ")
        hudLabel.font = NSFont.monospacedSystemFont(ofSize: 11, weight: .semibold)
        hudLabel.textColor = .systemGreen
        hudLabel.backgroundColor = NSColor.black.withAlphaComponent(0.75)
        hudLabel.drawsBackground = true
        hudLabel.frame = NSRect(x: 14, y: root.bounds.height - 38, width: 880, height: 24)
        hudLabel.autoresizingMask = [.minYMargin]
        root.addSubview(hudLabel)

        canvas.onStats = { [weak self] st in
            guard let self = self else { return }
            let fps = st.wall_ms > 0.01 ? (1000.0 / st.wall_ms) : 120.0
            let ane = st.used_ane ? "ANE:ON" : "ANE:OFF"
            let edrMax = self.window.screen?.maximumExtendedDynamicRangeColorComponentValue ?? 1.0
            let edrTag = self.edrEnabled ? String(format: "EDR:%.1fx", edrMax) : "SDR"
            self.hudLabel.stringValue = String(
                format: " %@ | GPU %.2fms (%.0f FPS) | NaN:%u | %@ | --session %@ ",
                edrTag, st.gpu_ms, min(fps, 999.0), st.nan_count, ane, self.liveSessionName
            )
            if let eng = self.engine {
                var hist = [UInt32](repeating: 0, count: 1024)
                if bt_get_scopes_histogram(eng, &hist) {
                    self.scopeView?.updateHistogram(hist)
                }
            }
        }

        // Bottom Instant Filmstrip (powered by raw_loader.mm extract_embedded_preview)
        let filmScroll = NSScrollView(frame: NSRect(x: 0, y: 0, width: root.bounds.width - sidebarW, height: filmstripH))
        filmScroll.hasHorizontalScroller = true
        filmScroll.drawsBackground = true
        filmScroll.backgroundColor = NSColor(white: 0.08, alpha: 1.0)
        filmScroll.autoresizingMask = [.width, .maxYMargin]
        filmstripStack = NSStackView()
        filmstripStack.orientation = .horizontal
        filmstripStack.spacing = 6
        filmstripStack.edgeInsets = NSEdgeInsets(top: 6, left: 8, bottom: 6, right: 8)
        filmScroll.documentView = filmstripStack
        root.addSubview(filmScroll)

        // Right Inspector Sidebar (Scrollable Sliders + All-64-IOP Live JSON Editor)
        let sideScroll = NSScrollView(frame: NSRect(x: root.bounds.width - sidebarW, y: 0, width: sidebarW, height: root.bounds.height))
        sideScroll.hasVerticalScroller = true
        sideScroll.autoresizingMask = [.minXMargin, .height]

        let sidebar = NSStackView()
        sidebar.orientation = .vertical
        sidebar.alignment = .leading
        sidebar.spacing = 7
        sidebar.edgeInsets = NSEdgeInsets(top: 12, left: 12, bottom: 16, right: 12)
        sidebar.translatesAutoresizingMaskIntoConstraints = false

        func addHeader(_ title: String) {
            let lbl = NSTextField(labelWithString: title)
            lbl.font = NSFont.systemFont(ofSize: 11, weight: .bold)
            lbl.textColor = .secondaryLabelColor
            sidebar.addArrangedSubview(lbl)
        }

        func addSlider(_ label: String, min: Double, max: Double, val: Double,
                       _ onChange: @escaping (Float) -> Void) {
            let row = NSStackView()
            row.orientation = .horizontal
            row.spacing = 6
            let lbl = NSTextField(labelWithString: label)
            lbl.font = NSFont.systemFont(ofSize: 11)
            lbl.widthAnchor.constraint(equalToConstant: 115).isActive = true
            let sl = NSSlider(value: val, minValue: min, maxValue: max, target: nil, action: nil)
            sl.isContinuous = true
            sl.widthAnchor.constraint(equalToConstant: 175).isActive = true
            let box = SliderAction { v in onChange(v) }
            sl.target = box
            sl.action = #selector(SliderAction.changed(_:))
            objc_setAssociatedObject(sl, &SliderAction.key, box, .OBJC_ASSOCIATION_RETAIN)
            row.addArrangedSubview(lbl)
            row.addArrangedSubview(sl)
            sidebar.addArrangedSubview(row)
        }

        func addToggle(_ label: String, on: Bool, _ onChange: @escaping (Bool) -> Void) {
            let btn = NSButton(checkboxWithTitle: label, target: nil, action: nil)
            btn.state = on ? .on : .off
            btn.font = NSFont.systemFont(ofSize: 11, weight: .medium)
            let box = ToggleAction { v in onChange(v) }
            btn.target = box
            btn.action = #selector(ToggleAction.toggled(_:))
            objc_setAssociatedObject(btn, &ToggleAction.key, box, .OBJC_ASSOCIATION_RETAIN)
            sidebar.addArrangedSubview(btn)
        }

        // Top action buttons
        let actRow = NSStackView()
        actRow.orientation = .horizontal
        actRow.spacing = 6
        let openBtn = NSButton(title: "Open", target: self, action: #selector(openDialog))
        let saveBtn = NSButton(title: "Save .xmp", target: self, action: #selector(saveXmpDialog))
        let expBtn = NSButton(title: "Export…", target: self, action: #selector(exportDialog))
        for b in [openBtn, saveBtn, expBtn] { b.bezelStyle = .rounded; actRow.addArrangedSubview(b) }
        sidebar.addArrangedSubview(actRow)

        addHeader("LIVE GPU SCOPES & XDR EDR (v0.7.0)")
        scopeView = ScopeHistogramView(frame: NSRect(x: 0, y: 0, width: 300, height: 74))
        scopeView.widthAnchor.constraint(equalToConstant: 300).isActive = true
        scopeView.heightAnchor.constraint(equalToConstant: 74).isActive = true
        sidebar.addArrangedSubview(scopeView)

        addToggle("16-bit XDR EDR Display (+4 EV)", on: true) { [weak self] v in
            self?.edrEnabled = v; self?.applyDisplayOptions()
        }
        addToggle("Highlight/Shadow Clipping Zebras", on: false) { [weak self] v in
            self?.zebrasEnabled = v; self?.applyDisplayOptions()
        }
        addToggle("Auto-Optics & Corner Sharpness", on: true) { [weak self] v in
            self?.autoLensEnabled = v; self?.applyDisplayOptions()
        }
        let spPop = NSPopUpButton(frame: .zero, pullsDown: false)
        spPop.addItems(withTitles: ["Soft-Proof: Display P3", "Soft-Proof: sRGB", "Soft-Proof: Adobe RGB", "Soft-Proof: Rec.2020"])
        let spBox = PopupAction { [weak self] t in
            guard let self = self else { return }
            if t.contains("sRGB") { self.softProofCS = 0 }
            else if t.contains("Adobe") { self.softProofCS = 2 }
            else if t.contains("Rec.2020") { self.softProofCS = 3 }
            else { self.softProofCS = 1 }
            self.applyDisplayOptions()
        }
        spPop.target = spBox; spPop.action = #selector(PopupAction.picked(_:))
        objc_setAssociatedObject(spPop, &PopupAction.key, spBox, .OBJC_ASSOCIATION_RETAIN)
        sidebar.addArrangedSubview(spPop)

        let hdrExpBtn = NSButton(title: "Export ISO 21496-1 HDR Gain Map…", target: self, action: #selector(exportHdrGainMapDialog))
        hdrExpBtn.bezelStyle = .rounded
        sidebar.addArrangedSubview(hdrExpBtn)

        addHeader("ZERO-CLICK SHOOT BRAIN (v0.6.0 ANE)")
        let brainRow = NSStackView()
        brainRow.orientation = .horizontal
        brainRow.spacing = 6
        let autoBtn = NSButton(title: "Auto-Grade", target: self, action: #selector(runAutoGrade))
        let matchBtn = NSButton(title: "Match Look…", target: self, action: #selector(runMatchLookDialog))
        for b in [autoBtn, matchBtn] { b.bezelStyle = .rounded; brainRow.addArrangedSubview(b) }
        sidebar.addArrangedSubview(brainRow)

        addHeader("EXPOSURE & TONE (UNIFIED JSON)")
        addSlider("Exposure EV", min: -3.0, max: 3.0, val: 0.0) { self.mutateModel { $0.exposureEv = $0.exposureEv == $1 ? $0.exposureEv : $1 }(self.model, $0) }
        addSlider("AgX Contrast", min: 1.2, max: 4.5, val: 2.75) { v in self.mutateModel { $0.agxContrast = v } }
        addSlider("CB Contrast", min: -0.5, max: 0.8, val: 0.08) { v in self.mutateModel { $0.cbContrast = v } }
        addSlider("Vibrance", min: -0.5, max: 1.0, val: 0.15) { v in self.mutateModel { $0.cbVibrance = v } }
        addSlider("Saturation", min: -0.8, max: 0.8, val: 0.0) { v in self.mutateModel { $0.cbSaturation = v } }

        addHeader("SPATIAL, OPTICS & CREATIVE")
        addToggle("Tone Equalizer", on: false) { v in self.mutateModel { $0.teEnabled = v } }
        addSlider("TE Shadows", min: -2.0, max: 2.0, val: 0.0) { v in self.mutateModel { $0.teShadows = v } }
        addSlider("TE Highlights", min: -2.0, max: 2.0, val: 0.0) { v in self.mutateModel { $0.teHighlights = v } }
        addToggle("Haze Removal", on: false) { v in self.mutateModel { $0.hazeEnabled = v } }
        addSlider("Haze Str", min: 0.0, max: 1.0, val: 0.35) { v in self.mutateModel { $0.hazeStrength = v } }
        addToggle("Vignette", on: false) { v in self.mutateModel { $0.vignetteEnabled = v } }
        addToggle("Film Grain", on: false) { v in self.mutateModel { $0.grainEnabled = v } }

        addHeader("APPLE SILICON AI SUITE")
        addToggle("AI Bayer Raw Denoise", on: false) { v in self.mutateModel { $0.aiRawDenoiseEnabled = v } }
        addSlider("Raw Denoise", min: 0.1, max: 1.0, val: 0.65) { v in self.mutateModel { $0.aiRawDenoiseStr = v } }
        addToggle("AI RGB Denoise + DWT", on: false) { v in self.mutateModel { $0.aiRgbDenoiseEnabled = v } }
        addSlider("DWT Detail", min: 0.0, max: 1.0, val: 0.35) { v in self.mutateModel { $0.aiDetailRecovery = v } }
        addToggle("AI Semantic Mask", on: false) { v in self.mutateModel { $0.aiMaskEnabled = v } }
        let maskPop = NSPopUpButton(frame: .zero, pullsDown: false)
        maskPop.addItems(withTitles: ["subject", "background", "sky", "skin", "hair", "eyes", "teeth", "clothes"])
        let popBox = PopupAction { [weak self] cls in
            self?.mutateModel { m in m.aiMaskMode = cls; m.aiMaskEnabled = true }
        }
        maskPop.target = popBox
        maskPop.action = #selector(PopupAction.picked(_:))
        objc_setAssociatedObject(maskPop, &PopupAction.key, popBox, .OBJC_ASSOCIATION_RETAIN)
        sidebar.addArrangedSubview(maskPop)
        addToggle("Canvas Click-to-Mask Mode", on: false) { v in self.canvas.aiMaskPickMode = v }
        addSlider("Mask Boost EV", min: -2.0, max: 2.0, val: 0.55) { v in self.mutateModel { $0.aiMaskBoostEv = v } }

        addHeader("ALL 64 IOPs — LIVE JSON SPEC")
        let jScroll = NSScrollView()
        jScroll.heightAnchor.constraint(equalToConstant: 190).isActive = true
        jScroll.widthAnchor.constraint(equalToConstant: 300).isActive = true
        jScroll.hasVerticalScroller = true
        jsonTextView = NSTextView(frame: NSRect(x: 0, y: 0, width: 300, height: 190))
        jsonTextView.font = NSFont.monospacedSystemFont(ofSize: 10, weight: .regular)
        jsonTextView.isAutomaticQuoteSubstitutionEnabled = false
        jsonTextView.string = model.toJSON()
        jScroll.documentView = jsonTextView
        sidebar.addArrangedSubview(jScroll)

        let applyJsonBtn = NSButton(title: "Apply Raw JSON (All 64 IOPs)", target: self, action: #selector(applyRawJson))
        applyJsonBtn.bezelStyle = .rounded
        sidebar.addArrangedSubview(applyJsonBtn)

        sideScroll.documentView = sidebar
        sidebar.widthAnchor.constraint(equalToConstant: sidebarW - 16).isActive = true
        root.addSubview(sideScroll)

        window.contentView = root
        window.makeKeyAndOrderFront(nil)
        NSApp.activate(ignoringOtherApps: true)
    }

    private func mutateModel(_ change: (inout EditModel) -> Void) {
        let prev = model
        change(&model)
        guard model != prev else { return }
        undoMgr.registerUndo(withTarget: self) { target in
            target.model = prev
            target.pushModelToEngine()
        }
        pushModelToEngine()
    }

    private func mutateModel(_ change: @escaping (inout EditModel, Float) -> Void) -> (EditModel, Float) -> Void {
        return { _, v in self.mutateModel { m in change(&m, v) } }
    }

    private func pushModelToEngine() {
        guard let eng = engine else { return }
        let j = model.toJSON()
        var errBuf = [CChar](repeating: 0, count: 512)
        let dir = currentRawURL?.deletingLastPathComponent().path ?? "."
        if bt_apply_json(eng, j, dir, &errBuf, Int32(errBuf.count)) {
            jsonTextView?.string = j
            canvas.needsRender = true
        }
    }

    private func syncJsonEditorFromEngine() {
        guard let eng = engine, let ptr = bt_get_state_json(eng) else { return }
        defer { bt_free_string(ptr) }
        jsonTextView?.string = String(cString: ptr)
    }

    private func openURL(_ url: URL, xmpPath: String?) {
        var isDir: ObjCBool = false
        guard FileManager.default.fileExists(atPath: url.path, isDirectory: &isDir) else { return }
        if isDir.boolValue {
            loadFolderFilmstrip(url)
            if let first = filmstripURLs.first { loadPhoto(first, xmpPath: xmpPath) }
        } else {
            loadFolderFilmstrip(url.deletingLastPathComponent())
            loadPhoto(url, xmpPath: xmpPath)
        }
    }

    private func loadFolderFilmstrip(_ dir: URL) {
        let exts: Set<String> = ["arw", "dng", "cr2", "cr3", "nef", "raf", "orf", "rw2", "jpg", "jpeg", "png", "heic", "tif", "tiff"]
        guard let items = try? FileManager.default.contentsOfDirectory(at: dir, includingPropertiesForKeys: nil) else { return }
        filmstripURLs = items.filter { exts.contains($0.pathExtension.lowercased()) }.sorted { $0.lastPathComponent < $1.lastPathComponent }
        for v in filmstripStack.arrangedSubviews { filmstripStack.removeArrangedSubview(v); v.removeFromSuperview() }
        for u in filmstripURLs.prefix(120) {
            let btn = NSButton(frame: NSRect(x: 0, y: 0, width: 96, height: 78))
            btn.title = u.lastPathComponent
            btn.imagePosition = .imageOnly
            btn.bezelStyle = .shadowlessSquare
            btn.toolTip = u.lastPathComponent
            btn.widthAnchor.constraint(equalToConstant: 96).isActive = true
            btn.heightAnchor.constraint(equalToConstant: 78).isActive = true
            let box = ToggleAction { [weak self] _ in self?.loadPhoto(u, xmpPath: nil) }
            btn.target = box
            btn.action = #selector(ToggleAction.toggled(_:))
            objc_setAssociatedObject(btn, &ToggleAction.key, box, .OBJC_ASSOCIATION_RETAIN)
            filmstripStack.addArrangedSubview(btn)

            DispatchQueue.global(qos: .userInitiated).async {
                var rgba: UnsafeMutablePointer<UInt8>?
                var w: UInt32 = 0, h: UInt32 = 0
                if bt_extract_preview_rgba(u.path, 192, &rgba, &w, &h), let ptr = rgba {
                    defer { bt_free_bytes(ptr) }
                    let data = Data(bytes: ptr, count: Int(w * h * 4))
                    if let prov = CGDataProvider(data: data as CFData),
                       let cg = CGImage(width: Int(w), height: Int(h), bitsPerComponent: 8, bitsPerPixel: 32,
                                        bytesPerRow: Int(w * 4), space: CGColorSpaceCreateDeviceRGB(),
                                        bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.premultipliedLast.rawValue),
                                        provider: prov, decode: nil, shouldInterpolate: true, intent: .defaultIntent) {
                        let img = NSImage(cgImage: cg, size: NSSize(width: 96, height: 78))
                        DispatchQueue.main.async { btn.image = img }
                    }
                }
                if let cptr = bt_cull_image_json(u.path) {
                    defer { bt_free_string(cptr) }
                    let s = String(cString: cptr)
                    if let d = s.data(using: .utf8),
                       let obj = try? JSONSerialization.jsonObject(with: d) as? [String: Any],
                       let items = obj["items"] as? [[String: Any]],
                       let it = items.first {
                        let flag = (it["pick_flag"] as? String) ?? "review"
                        let score = (it["cull_score"] as? Double) ?? 0.0
                        let sharp = (it["focus_sharpness"] as? Double) ?? 0.0
                        let eyes = (it["eyes_open"] as? Bool) ?? true
                        DispatchQueue.main.async {
                            btn.wantsLayer = true
                            btn.layer?.borderWidth = 2.0
                            btn.layer?.borderColor = (flag == "pick" ? NSColor.systemGreen : (flag == "reject" ? NSColor.systemRed : NSColor.systemOrange)).cgColor
                            btn.toolTip = String(format: "%@ | %@ (%.0f) | Focus %.0f | Eyes %@", u.lastPathComponent, flag.uppercased(), score, sharp, eyes ? "Open" : "Closed")
                        }
                    }
                }
            }
        }
    }

    private func loadPhoto(_ url: URL, xmpPath: String?) {
        guard let eng = engine else { return }
        var errBuf = [CChar](repeating: 0, count: 512)
        if !bt_load_raw(eng, url.path, &errBuf, Int32(errBuf.count)) {
            hudLabel.stringValue = " Load error: \(String(cString: errBuf)) "
            return
        }
        currentRawURL = url
        window.title = "Blazingtable v0.5.0 — \(url.lastPathComponent) [session:\(liveSessionName)]"
        let sidecar = xmpPath ?? (url.path + ".xmp")
        if FileManager.default.fileExists(atPath: sidecar) {
            _ = bt_load_xmp(eng, sidecar, &errBuf, Int32(errBuf.count))
            syncJsonEditorFromEngine()
        } else {
            pushModelToEngine()
        }
        canvas.resetZoom()
        canvas.needsRender = true
    }

    @objc func applyRawJson() {
        guard let eng = engine else { return }
        var errBuf = [CChar](repeating: 0, count: 512)
        let dir = currentRawURL?.deletingLastPathComponent().path ?? "."
        if bt_apply_json(eng, jsonTextView.string, dir, &errBuf, Int32(errBuf.count)) {
            canvas.needsRender = true
        } else {
            hudLabel.stringValue = " JSON error: \(String(cString: errBuf)) "
        }
    }

    @objc func openDialog() {
        let p = NSOpenPanel()
        p.canChooseFiles = true
        p.canChooseDirectories = true
        if p.runModal() == .OK, let u = p.url { openURL(u, xmpPath: nil) }
    }

    @objc func saveXmpDialog() {
        guard let eng = engine else { return }
        let defaultPath = (currentRawURL?.path ?? "/tmp/edit") + ".xmp"
        let p = NSSavePanel()
        p.nameFieldStringValue = URL(fileURLWithPath: defaultPath).lastPathComponent
        if let dir = currentRawURL?.deletingLastPathComponent() { p.directoryURL = dir }
        if p.runModal() == .OK, let u = p.url {
            var errBuf = [CChar](repeating: 0, count: 256)
            if bt_save_xmp(eng, u.path, "5.6", &errBuf, Int32(errBuf.count)) {
                hudLabel.stringValue = " Saved darktable-compatible sidecar: \(u.lastPathComponent) "
            }
        }
    }

    @objc func exportDialog() {
        guard let eng = engine else { return }
        let p = NSSavePanel()
        p.nameFieldStringValue = (currentRawURL?.deletingPathExtension().lastPathComponent ?? "export") + ".heic"
        if p.runModal() == .OK, let u = p.url {
            var ms: Double = 0
            var errBuf = [CChar](repeating: 0, count: 256)
            if bt_export_full(eng, u.path, 95, 16, &ms, &errBuf, Int32(errBuf.count)) {
                hudLabel.stringValue = String(format: " Exported %@ in %.1f ms ", u.lastPathComponent, ms)
            }
        }
    }

    @objc func runAutoGrade() {
        guard let eng = engine else { return }
        var errBuf = [CChar](repeating: 0, count: 256)
        if bt_auto_grade(eng, 1.0, &errBuf, Int32(errBuf.count)) {
            syncJsonEditorFromEngine()
            canvas.needsRender = true
            hudLabel.stringValue = " Auto-Grade solved directly into editable IOPs (0 opaque LUTs) "
        }
    }

    @objc func runMatchLookDialog() {
        guard let eng = engine else { return }
        let p = NSOpenPanel()
        p.title = "Choose Reference Image for Editable Match Look"
        p.canChooseFiles = true
        p.canChooseDirectories = false
        if p.runModal() == .OK, let ref = p.url {
            var preDe: Float = 0, postDe: Float = 0
            var errBuf = [CChar](repeating: 0, count: 256)
            if bt_match_look(eng, ref.path, 1.0, &preDe, &postDe, &errBuf, Int32(errBuf.count)) {
                syncJsonEditorFromEngine()
                canvas.needsRender = true
                hudLabel.stringValue = String(
                    format: " Match Look (%@): dE %.1f -> %.1f (100%% editable IOPs) ",
                    ref.lastPathComponent, preDe, postDe
                )
            }
        }
    }

    private func applyDisplayOptions() {
        guard let eng = engine else { return }
        let maxEdr = Float(window.screen?.maximumExtendedDynamicRangeColorComponentValue ?? 4.0)
        let ev = max(1.0, log2(max(1.0, maxEdr)))
        bt_set_display_options(eng, edrEnabled, ev, zebrasEnabled, softProofCS, autoLensEnabled)
        canvas.needsRender = true
    }

    @objc func exportHdrGainMapDialog() {
        guard let eng = engine else { return }
        let p = NSSavePanel()
        p.nameFieldStringValue = (currentRawURL?.deletingPathExtension().lastPathComponent ?? "hdr_export") + "_hdr.heic"
        if p.runModal() == .OK, let u = p.url {
            var ms: Double = 0
            var errBuf = [CChar](repeating: 0, count: 256)
            if bt_export_hdr_gainmap(eng, u.path, 2.5, 95, &ms, &errBuf, Int32(errBuf.count)) {
                hudLabel.stringValue = String(format: " Exported ISO 21496-1 HDR Gain Map %@ in %.1f ms ", u.lastPathComponent, ms)
            }
        }
    }

    @objc func performUndo() { undoMgr.undo() }
    @objc func performRedo() { undoMgr.redo() }
    @objc func resetEdits() {
        model = EditModel()
        pushModelToEngine()
    }
    @objc func zoomFit() { canvas.resetZoom() }
    @objc func zoom100() { canvas.zoomScale = 2.0 }
    @objc func nextPhoto() { stepFilmstrip(1) }
    @objc func prevPhoto() { stepFilmstrip(-1) }
    private func stepFilmstrip(_ delta: Int) {
        guard let cur = currentRawURL, let idx = filmstripURLs.firstIndex(of: cur) else { return }
        let next = (idx + delta + filmstripURLs.count) % filmstripURLs.count
        loadPhoto(filmstripURLs[next], xmpPath: nil)
    }

    func applicationWillTerminate(_ notification: Notification) {
        if let eng = engine { bt_destroy(eng) }
    }
}

final class SliderAction: NSObject {
    static var key: UInt8 = 0
    let cb: (Float) -> Void
    init(_ cb: @escaping (Float) -> Void) { self.cb = cb }
    @objc func changed(_ sender: NSSlider) { cb(sender.floatValue) }
}

final class ToggleAction: NSObject {
    static var key: UInt8 = 0
    let cb: (Bool) -> Void
    init(_ cb: @escaping (Bool) -> Void) { self.cb = cb }
    @objc func toggled(_ sender: NSButton) { cb(sender.state == .on) }
}

final class PopupAction: NSObject {
    static var key: UInt8 = 0
    let cb: (String) -> Void
    init(_ cb: @escaping (String) -> Void) { self.cb = cb }
    @objc func picked(_ sender: NSPopUpButton) {
        if let t = sender.titleOfSelectedItem { cb(t) }
    }
}

final class ScopeHistogramView: NSView {
    private var hist = [UInt32](repeating: 0, count: 1024)

    func updateHistogram(_ h: [UInt32]) {
        guard h.count == 1024 else { return }
        hist = h
        needsDisplay = true
    }

    override func draw(_ dirtyRect: NSRect) {
        NSColor(white: 0.07, alpha: 1.0).setFill()
        bounds.fill()
        guard let ctx = NSGraphicsContext.current?.cgContext else { return }
        let maxV = max(1, Int(hist[768..<1024].max() ?? 1))
        let colors: [(Int, NSColor)] = [
            (0, NSColor.systemRed.withAlphaComponent(0.55)),
            (256, NSColor.systemGreen.withAlphaComponent(0.55)),
            (512, NSColor.systemBlue.withAlphaComponent(0.55)),
            (768, NSColor.white.withAlphaComponent(0.45)),
        ]
        for (off, col) in colors {
            ctx.beginPath()
            ctx.move(to: CGPoint(x: 0, y: 0))
            for i in 0..<256 {
                let x = CGFloat(i) / 255.0 * bounds.width
                let y = min(1.0, CGFloat(hist[off + i]) / CGFloat(maxV)) * (bounds.height - 4)
                ctx.addLine(to: CGPoint(x: x, y: y))
            }
            ctx.addLine(to: CGPoint(x: bounds.width, y: 0))
            ctx.closePath()
            col.setFill()
            ctx.fillPath()
        }
    }
}

let app = NSApplication.shared
let delegate = BlazingtableAppDelegate()
app.delegate = delegate
app.setActivationPolicy(.regular)
app.run()
