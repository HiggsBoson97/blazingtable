// Native macOS Swift 6 + AppKit + MTKView (CAMetalLayer 120Hz EDR) Darkroom App
// Zero GTK3, zero Cairo, zero OpenCL, zero OpenMP, zero ONNX Runtime.

import AppKit
import Metal
import MetalKit
import Foundation

final class DarkroomCanvasView: MTKView, MTKViewDelegate {
    var engine: OpaquePointer?
    var params = bt_params_c()
    var onStats: ((bt_stats_c) -> Void)?
    var needsRender = true

    override init(frame frameRect: NSRect, device: MTLDevice?) {
        super.init(frame: frameRect, device: device)
        self.framebufferOnly = false
        self.colorPixelFormat = .bgra8Unorm
        self.preferredFramesPerSecond = 120
        self.enableSetNeedsDisplay = false
        self.isPaused = false
        self.delegate = self
        if let layer = self.layer as? CAMetalLayer {
            layer.colorspace = CGColorSpace(name: CGColorSpace.displayP3)
            layer.framebufferOnly = false
        }
    }

    required init(coder: NSCoder) { fatalError("init(coder:) not supported") }

    func mtkView(_ view: MTKView, drawableSizeWillChange size: CGSize) {
        needsRender = true
    }

    func draw(in view: MTKView) {
        guard needsRender, let eng = engine, let drawable = currentDrawable else { return }
        needsRender = false
        var stats = bt_stats_c()
        let texPtr = Unmanaged.passUnretained(drawable.texture as AnyObject).toOpaque()
        var p = params
        if bt_render_to_texture(eng, &p, texPtr, &stats) {
            drawable.present()
            if let cb = onStats {
                DispatchQueue.main.async { cb(stats) }
            }
        }
    }
}

final class BlazingtableAppDelegate: NSObject, NSApplicationDelegate {
    var window: NSWindow!
    var canvas: DarkroomCanvasView!
    var engine: OpaquePointer?
    var hudLabel: NSTextField!
    var params = bt_params_c()

    func applicationDidFinishLaunching(_ notification: Notification) {
        bt_default_params(&params)

        // Locate spatial_kernels.metallib beside executable
        let exeDir = URL(fileURLWithPath: CommandLine.arguments[0]).deletingLastPathComponent()
        let metallib = exeDir.appendingPathComponent("spatial_kernels.metallib").path
        guard let eng = bt_create(metallib) else {
            NSLog("Failed to initialize MetalEngine with %@", metallib)
            NSApp.terminate(nil)
            return
        }
        engine = eng
        let mtlDev = Unmanaged<MTLDevice>.fromOpaque(bt_get_mtl_device(eng)).takeUnretainedValue()

        // Load RAW from CLI arg or default bench 24MP DNG
        var rawPath = exeDir.deletingLastPathComponent()
            .appendingPathComponent("bench/corpus/torture_24mp.dng").path
        if CommandLine.arguments.count >= 2 {
            rawPath = CommandLine.arguments[1]
        }
        var errBuf = [CChar](repeating: 0, count: 512)
        if !bt_load_raw(eng, rawPath, &errBuf, Int32(errBuf.count)) {
            NSLog("RAW load warning: %s", errBuf)
        }
        if CommandLine.arguments.count >= 3 {
            _ = bt_load_xmp(eng, CommandLine.arguments[2], &params)
        }

        // Native AppKit window (zero GTK3/Quartz overhead)
        window = NSWindow(
            contentRect: NSRect(x: 80, y: 80, width: 1440, height: 900),
            styleMask: [.titled, .closable, .miniaturizable, .resizable],
            backing: .buffered,
            defer: false
        )
        window.title = "Blazingtable — Native Metal 4 / ANE / Media Engine"
        window.appearance = NSAppearance(named: .darkAqua)

        let root = NSView(frame: window.contentView!.bounds)
        root.autoresizingMask = [.width, .height]

        let sidebarW: CGFloat = 310
        canvas = DarkroomCanvasView(
            frame: NSRect(x: 0, y: 0, width: root.bounds.width - sidebarW, height: root.bounds.height),
            device: mtlDev
        )
        canvas.autoresizingMask = [.width, .height]
        canvas.engine = eng
        canvas.params = params
        root.addSubview(canvas)

        // Live Metal Telemetry HUD
        hudLabel = NSTextField(labelWithString: "Apple M4 Metal 4 Ready · 0 OpenCL · 0 GTK")
        hudLabel.font = NSFont.monospacedSystemFont(ofSize: 11, weight: .semibold)
        hudLabel.textColor = .systemGreen
        hudLabel.backgroundColor = NSColor.black.withAlphaComponent(0.72)
        hudLabel.drawsBackground = true
        hudLabel.frame = NSRect(x: 14, y: root.bounds.height - 38, width: 760, height: 24)
        hudLabel.autoresizingMask = [.minYMargin]
        root.addSubview(hudLabel)

        canvas.onStats = { [weak self] st in
            let fps = st.wall_ms > 0.01 ? (1000.0 / st.wall_ms) : 120.0
            let ane = st.used_ane ? "ANE:ON" : "ANE:OFF"
            let fus = st.used_fusion ? "FUSED(\(st.fused_ops) ops)" : "UNFUSED"
            self?.hudLabel.stringValue = String(
                format: " GPU %.2fms | Wall %.2fms (%.0f FPS) | %@ | Dispatches:%u | Islands:%u | %@ | RSS:%.0fMB ",
                st.gpu_ms, st.wall_ms, min(fps, 999.0), fus, st.dispatches, st.cpu_islands, ane, st.peak_rss_mb
            )
        }

        // Inspector Sidebar
        let sidebar = NSStackView(frame: NSRect(
            x: root.bounds.width - sidebarW, y: 0, width: sidebarW, height: root.bounds.height))
        sidebar.orientation = .vertical
        sidebar.alignment = .leading
        sidebar.spacing = 8
        sidebar.edgeInsets = NSEdgeInsets(top: 14, left: 14, bottom: 14, right: 14)
        sidebar.autoresizingMask = [.minXMargin, .height]

        func addHeader(_ title: String) {
            let lbl = NSTextField(labelWithString: title)
            lbl.font = NSFont.systemFont(ofSize: 12, weight: .bold)
            lbl.textColor = .secondaryLabelColor
            sidebar.addArrangedSubview(lbl)
        }

        func addSlider(_ label: String, min: Double, max: Double, val: Double,
                       _ onChange: @escaping (Float) -> Void) {
            let row = NSStackView()
            row.orientation = .horizontal
            row.spacing = 8
            let lbl = NSTextField(labelWithString: label)
            lbl.font = NSFont.systemFont(ofSize: 11)
            lbl.setContentHuggingPriority(.defaultHigh, for: .horizontal)
            let sl = NSSlider(value: val, minValue: min, maxValue: max, target: nil, action: nil)
            sl.isContinuous = true
            sl.widthAnchor.constraint(equalToConstant: 165).isActive = true
            let box = SliderAction { [weak self] v in
                onChange(v)
                guard let self = self else { return }
                self.canvas.params = self.params
                self.canvas.needsRender = true
            }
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
            let box = ToggleAction { [weak self] v in
                onChange(v)
                guard let self = self else { return }
                self.canvas.params = self.params
                self.canvas.needsRender = true
            }
            btn.target = box
            btn.action = #selector(ToggleAction.toggled(_:))
            objc_setAssociatedObject(btn, &ToggleAction.key, box, .OBJC_ASSOCIATION_RETAIN)
            sidebar.addArrangedSubview(btn)
        }

        addHeader("EXPOSURE & TONE (FUSED METAL 4)")
        addSlider("Exposure EV", min: -3.0, max: 3.0, val: Double(params.exposure_ev)) { self.params.exposure_ev = $0 }
        addSlider("Filmic Contrast", min: 0.6, max: 2.2, val: Double(params.filmic_contrast)) { self.params.filmic_contrast = $0 }
        addSlider("CB Contrast", min: -0.5, max: 0.8, val: Double(params.cb_contrast)) { self.params.cb_contrast = $0 }
        addSlider("Vibrance", min: -0.5, max: 1.0, val: Double(params.cb_vibrance)) { self.params.cb_vibrance = $0 }

        addHeader("GPU SPATIAL SOLVERS (0 CPU ISLANDS)")
        addToggle("Tone Equalizer (GPU)", on: params.toneequal_enabled) { self.params.toneequal_enabled = $0 }
        addSlider("TE Shadows", min: -2.0, max: 2.0, val: 0.0) { self.params.te_shadows = $0 }
        addSlider("TE Highlights", min: -2.0, max: 2.0, val: 0.0) { self.params.te_highlights = $0 }
        addToggle("Denoise Profiled (GPU Wavelet)", on: params.denoise_enabled) { self.params.denoise_enabled = $0 }
        addSlider("Denoise Str", min: 0.0, max: 3.0, val: Double(params.denoise_strength)) { self.params.denoise_strength = $0 }
        addToggle("Diffuse / Sharpen (GPU PDE)", on: params.diffuse_enabled) { self.params.diffuse_enabled = $0 }
        addSlider("Sharpness", min: -0.5, max: 0.8, val: Double(params.diffuse_sharpness)) { self.params.diffuse_sharpness = $0 }

        addHeader("GPU MASKS & NEURAL ENGINE (ANE)")
        addToggle("Drawn Circle Mask (GPU SDF)", on: params.drawn_mask_enabled) { self.params.drawn_mask_enabled = $0 }
        addSlider("Mask Radius", min: 0.05, max: 0.65, val: Double(params.mask_radius)) { self.params.mask_radius = $0 }
        addToggle("ANE AI Subject Mask (CoreML)", on: params.ane_mask_enabled) { self.params.ane_mask_enabled = $0 }
        addToggle("Shader-Graph Fusion (A/B)", on: params.enable_fusion) { self.params.enable_fusion = $0 }

        addHeader("MEDIA ENGINE EXPORT")
        let expBtn = NSButton(title: "Export Hardware HEIF (.heic)", target: self, action: #selector(exportHeif))
        expBtn.bezelStyle = .rounded
        sidebar.addArrangedSubview(expBtn)

        root.addSubview(sidebar)
        window.contentView = root
        window.makeKeyAndOrderFront(nil)
        NSApp.activate(ignoringOtherApps: true)
    }

    @objc func exportHeif() {
        guard let eng = engine else { return }
        var ms: Double = 0
        var p = params
        let out = "/tmp/blazingtable_export.heic"
        if bt_export_full(eng, &p, out, &ms) {
            hudLabel.stringValue = String(format: " Exported %@ via Apple Media Engine in %.1f ms ", out, ms)
        }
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

let app = NSApplication.shared
let delegate = BlazingtableAppDelegate()
app.delegate = delegate
app.setActivationPolicy(.regular)
app.run()
