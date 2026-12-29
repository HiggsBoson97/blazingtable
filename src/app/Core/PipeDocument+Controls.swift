import SwiftUI
import AppKit
import Metal
import UniformTypeIdentifiers

/// MARK: - PipeDocument · Controls (local layers, speed edit, curves, skin, optics, panels & live updates)

@MainActor
extension PipeDocument {

    /// MARK: - Masked Exposure Layers (Photoshop/Capture One-style local adjustments)

    /// Append a masked exposure adjustment layer and return its instance index.
    @discardableResult
    public func addMaskedExposureLayer(
        name: String,
        mode: String,
        boostEv: Double,
        invert: Bool
    ) -> Int {
        recordUndoSnapshotIfNeeded()
        let inst = nextExposureInstance()
        let label = name.isEmpty ? "AI \(mode.capitalized)" : name
        ops.append(PipeOpInstance(
            op: "exposure", enabled: true, instance: inst, multiName: label,
            params: ["exposure": .double(boostEv), "black": .double(0.0)],
            mask: Self.makeAiMask(mode: mode, points: nil, invert: invert)
        ))
        pushToEngine()
        showToast("Added mask layer \u{201C}\(name.isEmpty ? mode : name)\u{201D}")
        return inst
    }

    /// Every masked (instance >= 1) exposure layer, in stack order.
    public func maskedExposureInstances() -> [PipeOpInstance] {
        ops.filter { $0.op == "exposure" && $0.instance >= 1 }
    }

    /// MARK: - Capture One Speed Edit (Hold key + Drag / Scroll)

    /// Hold-key Speed Edit slots: `q` Exposure, `w` Contrast, `a` Highlights,
    /// `s` Shadows, `1` Temperature, `2` Vibrance, `z` Clarity.
    public static func speedEditSpec(for key: String) -> SpeedEditSpec? {
        switch key.lowercased() {
        case "q":
            return SpeedEditSpec(
                key: "q", label: "Exposure", op: "exposure", paramKey: "exposure",
                range: -5.0...5.0, neutral: 0.0, sensitivity: 3.0, unit: " EV"
            )
        case "w":
            return SpeedEditSpec(
                key: "w", label: "Contrast", op: "colorbalancergb", paramKey: "contrast",
                range: -0.5...0.6, neutral: 0.0, sensitivity: 0.45
            )
        case "a":
            return SpeedEditSpec(
                key: "a", label: "Highlights", op: "toneequal", paramKey: "ev",
                range: -2.0...2.0, neutral: 0.0, sensitivity: 1.4, unit: " EV",
                bandRange: 6...8
            )
        case "s":
            return SpeedEditSpec(
                key: "s", label: "Shadows", op: "toneequal", paramKey: "ev",
                range: -2.0...2.0, neutral: 0.0, sensitivity: 1.4, unit: " EV",
                bandRange: 0...2
            )
        case "1":
            return SpeedEditSpec(
                key: "1", label: "White Balance X", op: "channelmixerrgb", paramKey: "x",
                range: 0.15...0.65, neutral: 0.3127, sensitivity: 0.18, unit: "",
                precision: 4
            )
        case "2":
            return SpeedEditSpec(
                key: "2", label: "Vibrance", op: "colorbalancergb", paramKey: "vibrance",
                range: -0.5...0.8, neutral: 0.0, sensitivity: 0.6
            )
        case "z":
            return SpeedEditSpec(
                key: "z", label: "Clarity", op: "contrastntexture", paramKey: "gain_coarse",
                range: 0.4...1.8, neutral: 1.0, sensitivity: 0.6
            )
        default:
            return nil
        }
    }

    /// The spec currently driving the HUD, if a Speed Edit key is held.
    public var activeSpeedEditSpec: SpeedEditSpec? {
        guard let key = speedEditKey else { return nil }
        return Self.speedEditSpec(for: key)
    }

    /// Bind the canvas to a hold-key Speed Edit slot and open one coalesced undo step.
    public func beginSpeedEdit(key: String) {
        let lowered = key.lowercased()
        guard let spec = Self.speedEditSpec(for: lowered) else { return }
        if speedEditKey == lowered {
            refreshSpeedEditReadout()
            return
        }
        if speedEditKey != nil {
            endSpeedEdit()
        }
        speedEditKey = lowered
        speedEditLabel = spec.label
        refreshSpeedEditReadout()
    }

    /// Nudge the held parameter by a normalized drag/scroll delta (1.0 = one canvas height).
    public func adjustSpeedEdit(delta: Double, fine: Bool = false) {
        guard abs(delta) > 1e-9,
              let spec = activeSpeedEditSpec else { return }
        let gain = spec.sensitivity * (fine ? 0.25 : 1.0)
        let next = speedEditCurrentValue(spec) + delta * gain
        speedEditApply(spec, newValue: next)
        refreshSpeedEditReadout()
    }

    /// Spacebar while the key is held: snap the parameter back to its neutral default.
    public func resetSpeedEdit() {
        guard let spec = activeSpeedEditSpec else { return }
        beginCoalescedEdit()
        speedEditApply(spec, newValue: spec.neutral)
        endCoalescedEdit()
        refreshSpeedEditReadout()
        showToast("\(spec.label) reset")
    }

    /// Key release: close the coalesced undo step and hide the HUD.
    public func endSpeedEdit() {
        guard speedEditKey != nil else { return }
        speedEditKey = nil
        speedEditLabel = ""
        speedEditFormattedValue = ""
        speedEditNormalized = 0.5
        endCoalescedEdit()
    }

    private func speedEditCurrentValue(_ spec: SpeedEditSpec) -> Double {
        if let bands = spec.bandRange {
            let curve = paramArray(op: spec.op, instance: 0, key: spec.paramKey, count: 9, fallback: spec.neutral)
            let values = bands.compactMap { $0 < curve.count ? curve[$0] : nil }
            guard !values.isEmpty else { return spec.neutral }
            return values.reduce(0, +) / Double(values.count)
        }
        return paramDouble(op: spec.op, instance: 0, key: spec.paramKey, fallback: spec.neutral)
    }

    private func speedEditApply(_ spec: SpeedEditSpec, newValue: Double) {
        let clamped = min(spec.range.upperBound, max(spec.range.lowerBound, newValue))
        if let bands = spec.bandRange {
            var curve = paramArray(op: spec.op, instance: 0, key: spec.paramKey, count: 9, fallback: spec.neutral)
            let shift = clamped - speedEditCurrentValue(spec)
            for band in bands where band < curve.count {
                curve[band] = min(spec.range.upperBound, max(spec.range.lowerBound, curve[band] + shift))
            }
            setParam(op: spec.op, instance: 0, key: spec.paramKey, value: .array(curve.map { JSONVal.double($0) }))
        } else {
            setParam(op: spec.op, instance: 0, key: spec.paramKey, value: .double(clamped))
        }
    }

    private func refreshSpeedEditReadout() {
        guard let spec = activeSpeedEditSpec else {
            speedEditLabel = ""
            speedEditFormattedValue = ""
            speedEditNormalized = 0.5
            return
        }
        let value = speedEditCurrentValue(spec)
        speedEditLabel = spec.label
        speedEditFormattedValue = spec.formatted(value)
        speedEditNormalized = spec.normalized(value)
    }

    /// MARK: - Tone Curve Presets (single coalesced undo step)

    /// Named 9-band tone-equalizer shapes: `flat`, `soft_s`, `shadow_lift`, `highlight_rolloff`.
    public func applyToneCurvePreset(_ name: String) {
        let curve: [Double]
        let title: String
        switch name.lowercased() {
        case "flat":
            curve = [0, 0, 0, 0, 0, 0, 0, 0, 0]
            title = "Flat"
        case "soft_s":
            curve = [-0.25, -0.20, -0.10, -0.03, 0.0, 0.04, 0.10, 0.17, 0.22]
            title = "Soft S"
        case "shadow_lift":
            curve = [0.55, 0.62, 0.40, 0.12, 0.0, 0.0, 0.0, 0.0, 0.0]
            title = "Shadow Lift"
        case "highlight_rolloff":
            curve = [0.0, 0.0, 0.0, 0.0, 0.0, -0.18, -0.55, -1.0, -1.25]
            title = "Highlight Roll-off"
        default:
            return
        }

        beginCoalescedEdit()
        setParam(op: "toneequal", instance: 0, key: "ev", value: .array(curve.map { JSONVal.double($0) }))
        endCoalescedEdit()
        showToast("Tone curve: \(title)")
    }

    /// MARK: - Skin Tone Balance

    /// Gentle, natural skin refinement: warms orange slightly, calms red saturation and lifts skin luminance.
    public func applySkinToneBalance() {
        let targets: [(String, Double, Double)] = [
            ("sat_orange", 1.06, 1.00),
            ("bright_orange", 1.05, 1.00),
            ("sat_red", 0.97, 1.00),
            ("bright_red", 1.01, 1.00),
            ("hue_orange", 4.0, 0.0),
            ("hue_red", -3.0, 0.0)
        ]

        beginCoalescedEdit()
        for (paramKey, target, fallback) in targets {
            let current = paramDouble(op: "colorequal", instance: 0, key: paramKey, fallback: fallback)
            let blended = current + (target - current) * 0.65
            let tolerance = 1e-9
            let settled = abs(blended - current) < tolerance ? target : blended
            setParam(op: "colorequal", instance: 0, key: paramKey, value: .double(settled))
        }
        endCoalescedEdit()
        showToast("Skin tone balance applied")
    }

    /// MARK: - Auto Optics

    /// Zero-click optical perfection (DxO-style): flip the lens correction profile and repaint.
    public func toggleAutoOptics() {
        autoLensEnabled.toggle()
        applyDisplayOptions()
        showToast(autoLensEnabled ? "Auto-Optics on" : "Auto-Optics off")
    }

    /// MARK: - Frame Telemetry

    public func recordFrameStats(_ st: bt_stats_c) {
        stats = st
        gpuMs = st.gpu_ms
        wallMs = st.wall_ms
        fps = st.wall_ms > 0.01 ? min(999.0, 1000.0 / st.wall_ms) : 120.0
        nanCount = st.nan_count
        usedAne = st.used_ane
    }

    /// MARK: - Native Panels (thin presentations; results route through the typed actions)

    public static func runOpenPanel(
        title: String,
        allowDirectories: Bool = false,
        prompt: String? = nil
    ) -> URL? {
        let panel = NSOpenPanel()
        panel.canChooseFiles = true
        panel.canChooseDirectories = allowDirectories
        panel.allowsMultipleSelection = false
        panel.title = title
        if let prompt { panel.prompt = prompt }
        return panel.runModal() == .OK ? panel.url : nil
    }

    public static func runSavePanel(
        title: String? = nil,
        defaultName: String,
        directory: URL? = nil,
        allowedExtension: String? = nil
    ) -> URL? {
        let panel = NSSavePanel()
        if let title { panel.title = title }
        panel.canCreateDirectories = true
        panel.nameFieldStringValue = defaultName
        if let directory { panel.directoryURL = directory }
        if let ext = allowedExtension, let type = UTType(filenameExtension: ext) {
            panel.allowedContentTypes = [type]
        }
        return panel.runModal() == .OK ? panel.url : nil
    }

    public func openPanelDialog() {
        if let url = Self.runOpenPanel(title: "Open RAW Photo or Shoot Folder", allowDirectories: true) {
            openURL(url)
        }
    }

    public func saveGradeDialog() {
        let base = currentPhotoURL?.lastPathComponent ?? "edit"
        if let url = Self.runSavePanel(defaultName: base + ".btgrade",
                                       directory: currentPhotoURL?.deletingLastPathComponent()) {
            saveGrade(to: url)
        }
    }

    public func exportDialog() {
        let base = currentPhotoURL?.deletingPathExtension().lastPathComponent ?? "export"
        if let url = Self.runSavePanel(defaultName: base + ".heic") { exportFull(to: url) }
    }

    public func exportHdrDialog() {
        let base = currentPhotoURL?.deletingPathExtension().lastPathComponent ?? "export"
        if let url = Self.runSavePanel(defaultName: base + "_hdr.heic") { exportHdrGainMap(to: url) }
    }

    public func presentMatchLookPanel(impact: Float? = nil) {
        if let ref = Self.runOpenPanel(title: "Choose Reference Image for Editable Match Look", prompt: "Match") {
            runMatchLook(refURL: ref, impact: impact ?? Float(autoGradeImpact))
        }
    }

    public func doubleBinding(op: String, instance: Int = 0, key: String, fallback: Double) -> Binding<Double> {
        Binding(
            get: { self.paramDouble(op: op, instance: instance, key: key, fallback: fallback) },
            set: { self.setParam(op: op, instance: instance, key: key, value: .double($0)) }
        )
    }

    /// WHY: P22-C — the panel-layer grade sliders that bind `doc.coalesceHandler` (the Workspaces and
    /// WHY: `DesignTokens.paramRow`) share this one handler, so binding the scrub gate here pauses
    /// WHY: decisional MLX work for the whole drag and resumes it once on release.
    /// WHY: P23-D — `Theme/DesignTokens.swift` (`SchemaHSL8`, `SchemaEVBands`),
    /// WHY: `Theme/VisualGradingControls.swift` (`FourWayColorWheelsView`, `VisualHSLEqualizerView`)
    /// WHY: and `InteractiveToneCurveView` drags now route through this same handler, so every
    /// WHY: grading control holds the gate for the whole drag.
    /// WHY: P24-2 — the same drag also mirrors the decisional residency badge via
    /// WHY: `syncDecisionalScrubbing()`, so `DecisionalResidency.shared.state` flips
    /// WHY: `.warm -> .paused -> .warm` exactly like the canvas and Survey drag gates.
    public var coalesceHandler: (Bool) -> Void {
        { [weak self] editing in
            guard let self else { return }
            if editing {
                self.beginCoalescedEdit()
                self.beginInteractiveScrubbing(PipeDocument.sliderScrubHolder)
                self.syncDecisionalScrubbing()
            } else {
                self.endInteractiveScrubbing(PipeDocument.sliderScrubHolder)
                self.syncDecisionalScrubbing()
                self.endCoalescedEdit()
            }
        }
    }

    public func toneEqBinding(lowBands: Bool) -> Binding<Double> {
        Binding(
            get: {
                let bands = self.paramArray(op: "toneequal", key: "ev", count: 9, fallback: 0.0)
                return lowBands
                    ? (bands[0] + bands[1] + bands[2]) / 3.0
                    : (bands[6] + bands[7] + bands[8]) / 3.0
            },
            set: { newValue in
                var bands = self.paramArray(op: "toneequal", key: "ev", count: 9, fallback: 0.0)
                let targets = lowBands ? [0, 1, 2] : [6, 7, 8]
                for index in targets where bands.indices.contains(index) {
                    bands[index] = min(2.0, max(-2.0, newValue))
                }
                self.setParam(op: "toneequal", key: "ev", value: .array(bands.map { JSONVal.double($0) }))
            }
        )
    }

    public func displayName(for op: String) -> String {
        ModuleCatalog.spec(for: op)?.displayName ?? op
    }

    public func applyCropAspect(_ ratio: Double?) {
        beginCoalescedEdit()
        defer { endCoalescedEdit() }
        guard let ratio else {
            setParam(op: "crop", key: "cx", value: .double(0.0))
            setParam(op: "crop", key: "cy", value: .double(0.0))
            setParam(op: "crop", key: "cw", value: .double(1.0))
            setParam(op: "crop", key: "ch", value: .double(1.0))
            return
        }
        let imageAspect = displayAspectRatio
        var cw = 1.0
        var ch = 1.0
        if imageAspect > ratio {
            cw = min(1.0, ratio / max(0.0001, imageAspect))
        } else {
            ch = min(1.0, imageAspect / max(0.0001, ratio))
        }
        setParam(op: "crop", key: "cw", value: .double(cw))
        setParam(op: "crop", key: "ch", value: .double(ch))
        setParam(op: "crop", key: "cx", value: .double((1.0 - cw) * 0.5))
        setParam(op: "crop", key: "cy", value: .double((1.0 - ch) * 0.5))
    }

    public func maskFeatherBinding(instance: Int) -> Binding<Double> {
        Binding(
            get: {
                self.ops.first { $0.op == "exposure" && $0.instance == instance }?
                    .mask?["ai"]?.objectValue?["feather"]?.doubleValue ?? 0.02
            },
            set: { newValue in
                guard let idx = self.ops.firstIndex(where: { $0.op == "exposure" && $0.instance == instance }) else { return }
                var mask = self.ops[idx].mask ?? [:]
                var ai = mask["ai"]?.objectValue ?? [:]
                ai["feather"] = .double(newValue)
                mask["ai"] = .object(ai)
                self.ops[idx].mask = mask
                self.pushToEngine()
            }
        )
    }

    public func maskOpacityBinding(instance: Int) -> Binding<Double> {
        Binding(
            get: {
                self.ops.first { $0.op == "exposure" && $0.instance == instance }?
                    .mask?["opacity"]?.doubleValue ?? 100.0
            },
            set: { newValue in
                guard let idx = self.ops.firstIndex(where: { $0.op == "exposure" && $0.instance == instance }) else { return }
                var mask = self.ops[idx].mask ?? [:]
                mask["opacity"] = .double(newValue)
                self.ops[idx].mask = mask
                self.pushToEngine()
            }
        )
    }

    public func isMaskInverted(instance: Int) -> Bool {
        ops.first { $0.op == "exposure" && $0.instance == instance }?
            .mask?["ai"]?.objectValue?["invert"]?.boolValue ?? false
    }

    public func toggleMaskInvert(instance: Int) {
        guard let idx = ops.firstIndex(where: { $0.op == "exposure" && $0.instance == instance }) else { return }
        let next = !isMaskInverted(instance: instance)
        var mask = ops[idx].mask ?? [:]
        var ai = mask["ai"]?.objectValue ?? [:]
        ai["invert"] = .bool(next)
        mask["ai"] = .object(ai)
        mask["invert"] = .bool(next)
        beginCoalescedEdit()
        ops[idx].mask = mask
        endCoalescedEdit()
        pushToEngine()
    }

    public func resetZoom() {
        zoomScale = 1.0
        panOffset = .zero
    }

    public func zoomTo100(viewportWidth: CGFloat? = nil, backingScale: CGFloat? = nil) {
        let uw = uprightWidth
        let scaleFactor = backingScale ?? NSScreen.main?.backingScaleFactor ?? 2.0
        let viewportW = max(1.0, (viewportWidth ?? canvasViewportSize.width) * scaleFactor)
        if uw > 0 {
            let exact = uw / viewportW
            zoomScale = max(1.0, min(16.0, exact))
        } else {
            zoomScale = 2.0
        }
        panOffset = .zero
    }

    public func applyDisplayOptions() {
        guard let eng = engine else { return }
        if let maxEdr = NSScreen.main?.maximumExtendedDynamicRangeColorComponentValue, maxEdr > 1.0 {
            hdrHeadroomEv = max(1.0, min(4.0, Float(log2(maxEdr))))
        }
        bt_set_display_options(eng, edrEnabled, hdrHeadroomEv, clippingZebras, softProofCS, autoLensEnabled)
        pushSoftProofToEngine()  // P18 Track C
        renderTick &+= 1
    }

    public func startLiveSocket() {
        guard let eng = engine, !liveServerStarted else { return }
        var errBuf = [CChar](repeating: 0, count: 256)
        let selfPtr = Unmanaged.passUnretained(self).toOpaque()
        let ok = bt_start_live_server(eng, liveSessionName, { ctx in
            guard let ctx else { return }
            let box = UncheckedSendablePointer(pointer: ctx)
            Task { @MainActor in
                let doc = Unmanaged<PipeDocument>.fromOpaque(box.pointer).takeUnretainedValue()
                doc.handleRemoteLiveUpdate()
            }
        }, selfPtr, &errBuf, Int32(errBuf.count))

        if ok {
            liveServerStarted = true
        } else {
            lastError = Self.decodeCBuffer(errBuf)
        }
    }

    static func decodeCBuffer(_ buf: [CChar]) -> String {
        let end = buf.firstIndex(of: 0) ?? buf.count
        return String(decoding: buf[..<end].map { UInt8(bitPattern: $0) }, as: UTF8.self)
    }

    private func handleRemoteLiveUpdate() {
        livePushCount += 1
        recordUndoSnapshotIfNeeded()
        pullFromEngine()
        commitToKernel(message: "Live CLI sync [\(liveSessionName)]", actor: .system("live-socket"))
        showToast("Live CLI sync #\(livePushCount) [\(liveSessionName)]")
    }

    public func showToast(_ message: String) {
        statusToast = message
        toastDismissTask?.cancel()
        toastDismissTask = Task { @MainActor [weak self] in
            try? await Task.sleep(for: .seconds(3.0))
            guard !Task.isCancelled else { return }
            if self?.statusToast == message {
                self?.statusToast = nil
            }
        }
    }

    /// Contract alias for `shutdown()`.
    public func cleanup() { shutdown() }

    /// Enabled modules only, in pipeline order — the live stack an inspector shows.
    public var activeEnabledOps: [PipeOpInstance] {
        ops.filter { $0.enabled }
    }
}
