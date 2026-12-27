import SwiftUI
import AppKit
import Metal
import Observation
import ImageIO
import UniformTypeIdentifiers

// MARK: - Prototype & Comparison Enums

public enum PrototypeStyle: String, CaseIterable, Identifiable, Sendable {
    case aperture = "aperture"
    case focus    = "focus"
    case velocity = "velocity"

    public var id: String { rawValue }

    public var title: String {
        switch self {
        case .aperture: return "Aperture · Canvas-First"
        case .focus:    return "Focus · Intent & ⌘K"
        case .velocity: return "Velocity · Shoot-to-Deliver"
        }
    }

    public var shortName: String {
        switch self {
        case .aperture: return "Aperture"
        case .focus:    return "Focus"
        case .velocity: return "Velocity"
        }
    }

    public var subtitle: String {
        switch self {
        case .aperture: return "Canvas-First"
        case .focus:    return "Intent & ⌘K"
        case .velocity: return "Shoot-to-Deliver"
        }
    }

    public var symbolName: String {
        switch self {
        case .aperture: return "camera.aperture"
        case .focus:    return "command"
        case .velocity: return "bolt.horizontal"
        }
    }

    /// Clean flagship workspace label shown in the top-bar switcher.
    public var workspaceTitle: String {
        switch self {
        case .focus:    return "Develop"
        case .aperture: return "Canvas"
        case .velocity: return "Cull"
        }
    }

    /// Flagship workspace glyph paired with `workspaceTitle`.
    public var workspaceIcon: String {
        switch self {
        case .focus:    return "slider.horizontal.3"
        case .aperture: return "viewfinder"
        case .velocity: return "square.grid.2x2"
        }
    }
}

public enum CompareMode: String, CaseIterable, Identifiable, Sendable {
    case off          = "off"
    case splitWipe    = "splitWipe"
    case holdOriginal = "holdOriginal"
    case sideBySide   = "sideBySide"

    public var id: String { rawValue }

    public var label: String {
        switch self {
        case .off:          return "Edited"
        case .splitWipe:    return "Split"
        case .holdOriginal: return "Original"
        case .sideBySide:   return "Side by Side"
        }
    }

    public var symbolName: String {
        switch self {
        case .off:          return "photo"
        case .splitWipe:    return "rectangle.lefthalf.inset.filled"
        case .holdOriginal: return "eye"
        case .sideBySide:   return "rectangle.split.2x1"
        }
    }
}

// MARK: - Speed Edit Parameter Descriptor

/// One Capture One-style hold-key Speed Edit slot: which IOP param it drives,
/// the value range, its neutral default and how far a drag of one canvas height travels.
public struct SpeedEditSpec: Sendable, Equatable, Identifiable {
    public let key: String
    public let label: String
    public let op: String
    public let paramKey: String
    public let range: ClosedRange<Double>
    public let neutral: Double
    /// Value change per unit of normalized drag (1.0 = one full canvas height).
    public let sensitivity: Double
    public let unit: String
    public let precision: Int
    /// Contiguous tone-equalizer band indices driven as one control (highlights / shadows).
    public let bandRange: ClosedRange<Int>?

    public var id: String { key }

    public init(
        key: String,
        label: String,
        op: String,
        paramKey: String,
        range: ClosedRange<Double>,
        neutral: Double,
        sensitivity: Double,
        unit: String = "",
        precision: Int = 2,
        bandRange: ClosedRange<Int>? = nil
    ) {
        self.key = key
        self.label = label
        self.op = op
        self.paramKey = paramKey
        self.range = range
        self.neutral = neutral
        self.sensitivity = sensitivity
        self.unit = unit
        self.precision = precision
        self.bandRange = bandRange
    }

    /// `+0.45 EV`, `5003 K`, `+0.08`, `1.00` — always signed for bipolar parameters.
    public func formatted(_ rawValue: Double) -> String {
        let value = abs(rawValue) < 1e-9 ? 0.0 : rawValue
        let prefix = (unit == " K") ? "%." : "%+."
        return String(format: prefix + "\(precision)f" + unit, value)
    }

    /// 0...1 position of `value` inside the slot range, for the floating HUD bar.
    public func normalized(_ value: Double) -> Double {
        let span = max(1e-9, range.upperBound - range.lowerBound)
        return min(1.0, max(0.0, (value - range.lowerBound) / span))
    }
}

// MARK: - Lossless Pipeline Op Instance

public struct PipeOpInstance: Identifiable, Equatable, Sendable {
    public var id: UUID
    public var op: String
    public var enabled: Bool
    public var instance: Int
    public var multiName: String
    public var params: [String: JSONVal]
    public var mask: [String: JSONVal]?
    public var opaque: Bool
    /// Preserved unknown op fields (modversion, params_blob, blendop_params_blob, …).
    public var rawFields: [String: JSONVal]

    /// Contract alias for `rawFields`.
    public var rawExtra: [String: JSONVal] {
        get { rawFields }
        set { rawFields = newValue }
    }

    public init(
        id: UUID = UUID(),
        op: String,
        enabled: Bool = true,
        instance: Int = 0,
        multiName: String = "",
        params: [String: JSONVal] = [:],
        mask: [String: JSONVal]? = nil,
        opaque: Bool = false,
        rawFields: [String: JSONVal] = [:]
    ) {
        self.id = id
        self.op = op
        self.enabled = enabled
        self.instance = instance
        self.multiName = multiName
        self.params = params
        self.mask = mask
        self.opaque = opaque
        self.rawFields = rawFields
    }
}

// MARK: - Filmstrip & Culling Photo Item

public struct CullPhotoItem: Identifiable {
    public var id: URL { url }
    public let url: URL
    public let filename: String
    public var thumbnail: NSImage?
    public var pickFlag: String        // "pick" | "review" | "reject" | "unflagged"
    public var cullScore: Double
    public var focusSharpness: Double
    public var eyesOpen: Bool
    public var rating: Int             // 0..5
    public var isLoaded: Bool
    public var captureDate: Date?

    /// True once the cull probe returned focus and eye metadata.
    public var analyzed: Bool = false

    public init(
        url: URL,
        filename: String? = nil,
        thumbnail: NSImage? = nil,
        pickFlag: String = "unflagged",
        cullScore: Double = 0.0,
        focusSharpness: Double = 0.0,
        eyesOpen: Bool = true,
        rating: Int = 0,
        isLoaded: Bool = false,
        captureDate: Date? = nil
    ) {
        self.url = url
        self.filename = filename ?? url.lastPathComponent
        self.thumbnail = thumbnail
        self.pickFlag = pickFlag
        self.cullScore = cullScore
        self.focusSharpness = focusSharpness
        self.eyesOpen = eyesOpen
        self.rating = rating
        self.isLoaded = isLoaded
        self.captureDate = captureDate
    }
}

// MARK: - Concurrency Helpers

private struct UncheckedSendablePointer: @unchecked Sendable {
    let pointer: UnsafeMutableRawPointer
}

private struct BackgroundPhotoProbe: Sendable {
    let url: URL
    let rgba: Data?
    let width: Int
    let height: Int
    let pickFlag: String?
    let cullScore: Double?
    let focusSharpness: Double?
    let eyesOpen: Bool?
    let captureDate: Date?
}

// MARK: - P18 Track C — Live GPU Pro Scope Metrics Snapshot

/// Lightweight colorimetric telemetry accumulated atomically on the GPU during the
/// last drawable render (vectorscope skin-line %, mean hue/chroma, gamut out-of-gamut
/// %, luma min/p50/max). No pixel is read back to the CPU to build it.
public struct ScopeMetricsSnapshot: Sendable, Equatable {
    public var vectorscopeSkinLinePct: Float = 0
    public var vectorscopeMeanHueDeg: Float = 0
    public var vectorscopeMeanChroma: Float = 0
    public var gamutOutOfGamutPixels: UInt32 = 0
    public var gamutTotalPixels: UInt32 = 0
    public var gamutOutOfGamutPct: Float = 0
    public var lumaMin: Float = 0
    public var lumaP50: Float = 0
    public var lumaMax: Float = 0
    public var valid: Bool = false
}

// MARK: - PipeDocument (Unified Observable Darkroom State)

@MainActor
@Observable
public final class PipeDocument {
    // Engine & Session
    public var engine: OpaquePointer?
    public var metalDevice: MTLDevice?
    public var liveSessionName: String
    public var activePrototype: PrototypeStyle = .focus

    // Lossless Pipeline State
    public var ops: [PipeOpInstance] = []
    public var sourceGrade: String?
    public var renderTick: UInt64 = 0

    // Display Options
    public var edrEnabled: Bool = true
    public var hdrHeadroomEv: Float = 2.5
    public var clippingZebras: Bool = false
    public var softProofCS: Int32 = 1 // 0=sRGB, 1=DisplayP3, 2=AdobeRGB, 3=Rec2020
    public var autoLensEnabled: Bool = true

    // P18 Track C — Display-only ICC soft-proofing, out-of-gamut overlay and live scopes
    public var softProofEnabled: Bool = false
    public var softProofProfile: SoftProofTarget = .sRGB
    public var softProofICCPath: String? = nil
    public var gamutWarningEnabled: Bool = false
    public var scopeMetrics: ScopeMetricsSnapshot = ScopeMetricsSnapshot()
    public var scopeLive: Bool = false

    // Canvas Interaction State
    public var compareMode: CompareMode = .off
    public var splitPosition: CGFloat = 0.5
    public var isHoldingOriginal: Bool = false
    public var cropModeActive: Bool = false
    public var aiMaskPickMode: Bool = false
    public var directCanvasScrubMode: Bool = false
    /// Quick-adjust chip the canvas vertical scrub gesture is currently bound to
    /// ("exposure", "contrast", "shadows", "highlights", "saturation").
    public var activeSpeedKey: String? = nil

    // Global Workspace UI State (shared by Develop / Canvas / Cull)
    public var showCommandPalette: Bool = false
    public var showExportDrawer: Bool = false
    public var canvasSurround: CanvasSurround = .neutralGray
    public var showFilmstrip: Bool = false
    public var isSoloCanvas: Bool = false
    /// `"light"` | `"color"` | `"masks"` | `"all"`
    public var activeDevelopTab: String = "light"
    public var requestedExpandedOp: String? = nil
    public var autoGradeImpact: Double = 1.0

    // Capture One-style Speed Edit HUD (hold key + drag / scroll)
    public var speedEditKey: String? = nil
    public var speedEditLabel: String = ""
    public var speedEditFormattedValue: String = ""
    /// 0...1 position of the live Speed Edit value, drawn by the floating HUD bar.
    public var speedEditNormalized: Double = 0.5

    public var zoomScale: CGFloat = 1.0
    public var panOffset: CGSize = .zero
    public var canvasViewportSize: CGSize = .zero

    // Image Info & Telemetry
    public var currentPhotoURL: URL?
    public var rawWidth: UInt32 = 0
    public var rawHeight: UInt32 = 0
    public var rawOrient: Int32 = 1
    public var isRgbInput: Bool = false
    public var stats: bt_stats_c = bt_stats_c()
    public var gpuMs: Double = 0
    public var wallMs: Double = 0
    public var fps: Double = 120
    public var nanCount: UInt32 = 0
    public var usedAne: Bool = false
    public var histogram: [UInt32] = [UInt32](repeating: 0, count: 1024)
    public var statusToast: String?
    public var livePushCount: Int = 0
    public var lastError: String?

    // Folder / Culling
    public var photos: [CullPhotoItem] = []
    public var cullFilter: String = "all" // "all" | "pick" | "review" | "reject"
    public var selectedPhotoIDs: Set<URL> = []

    // Undo / Redo Stack
    public var undoStack: [[PipeOpInstance]] = []
    public var redoStack: [[PipeOpInstance]] = []

    // Studio Kernel mirror (single source of truth for history, branches and the AI Edit Ledger).
    // The kernel owns the data; these are read-only projections refreshed after every RPC.
    @ObservationIgnored public private(set) var studio: StudioKernelClient?
    public private(set) var activeDocId: String?
    public private(set) var activeBranch: String = ""
    public private(set) var headCommit: String = ""
    public private(set) var branches: [StudioBranch] = []
    public private(set) var ledgerEntries: [StudioLedgerEntry] = []
    public private(set) var ledgerVerified: Bool = false
    public private(set) var ledgerVerification: StudioLedgerVerification?
    /// `op#instance` keys of modules the kernel's declarative vocabulary cannot express
    /// (masked / opaque / extended-catalogue ops). They render and save via the engine and
    /// are carried across branch checkouts, but are not part of kernel commits.
    public private(set) var studioUnsyncedOps: [String] = []
    public private(set) var studioError: String?

    // Internal coordination
    private var isCoalescingEdit: Bool = false
    @ObservationIgnored private var pendingKernelCommit: Bool = false
    /// Parallel to `undoStack` / `redoStack`: did this edit step produce a kernel commit?
    @ObservationIgnored private var undoKernelFlags: [Bool] = []
    @ObservationIgnored private var redoKernelFlags: [Bool] = []
    /// Canonical JSON of the op list last committed to (or adopted from) the kernel.
    @ObservationIgnored private var lastKernelOpsKey: String?
    private var coalescedSnapshot: [PipeOpInstance]?
    private var folderLoadGeneration: UInt64 = 0
    private var toastDismissTask: Task<Void, Never>?
    private var liveServerStarted: Bool = false
    private static let maxUndoDepth = 120
    private static let supportedExtensions: Set<String> = [
        "arw", "dng", "cr2", "cr3", "nef", "nrw", "raf", "orf", "rw2",
        "pef", "srw", "x3f", "3fr", "fff", "iiq", "jpg", "jpeg", "png",
        "heic", "heif", "tif", "tiff"
    ]

    public init(metallibPath: String? = nil, liveSessionName: String = "desktop") {
        self.liveSessionName = liveSessionName
        let eng: OpaquePointer? = metallibPath.map { path in
            path.withCString { bt_create($0) }
        } ?? bt_create(nil)

        self.engine = eng
        if let eng, let rawDev = bt_get_mtl_device(eng) {
            self.metalDevice = Unmanaged<MTLDevice>.fromOpaque(rawDev).takeUnretainedValue()
        } else {
            self.metalDevice = MTLCreateSystemDefaultDevice()
            if eng == nil {
                self.lastError = "Failed to initialize Metal engine (spatial_kernels.metallib not found)"
            }
        }

        self.ops = Self.defaultOps()
        self.studio = StudioKernelClient()
        if studio == nil {
            self.studioError = "Studio Kernel unavailable: history, branches and the AI Edit Ledger are disabled"
        }
        applyDisplayOptions()
    }

    public func shutdown() {
        toastDismissTask?.cancel()
        toastDismissTask = nil
        if let eng = engine {
            if liveServerStarted {
                bt_stop_live_server(eng)
                liveServerStarted = false
            }
            bt_destroy(eng)
            engine = nil
        }
        studio = nil
        activeDocId = nil
    }

    // MARK: - Computed Helpers

    public var canUndo: Bool { !undoStack.isEmpty }
    public var canRedo: Bool { !redoStack.isEmpty }

    public var isShowingOriginal: Bool {
        isHoldingOriginal || compareMode == .holdOriginal
    }

    public var uprightWidth: CGFloat {
        let w = CGFloat(rawWidth)
        let h = CGFloat(rawHeight)
        guard w > 0, h > 0 else { return 0 }
        let swapped = (rawOrient == 5 || rawOrient == 6 || rawOrient == 7 || rawOrient == 8)
        return swapped ? h : w
    }

    public var uprightHeight: CGFloat {
        let w = CGFloat(rawWidth)
        let h = CGFloat(rawHeight)
        guard w > 0, h > 0 else { return 0 }
        let swapped = (rawOrient == 5 || rawOrient == 6 || rawOrient == 7 || rawOrient == 8)
        return swapped ? w : h
    }

    public var displayAspectRatio: CGFloat {
        let uw = uprightWidth
        let uh = uprightHeight
        guard uw > 0, uh > 0 else { return 3.0 / 2.0 }
        if !cropModeActive && isOpEnabled("crop") {
            let cw = max(0.05, min(1.0, paramDouble(op: "crop", key: "cw", fallback: 1.0)))
            let ch = max(0.05, min(1.0, paramDouble(op: "crop", key: "ch", fallback: 1.0)))
            return (uw * CGFloat(cw)) / max(1.0, uh * CGFloat(ch))
        }
        return uw / uh
    }

    public var filteredPhotos: [CullPhotoItem] {
        switch cullFilter {
        case "pick":   return photos.filter { $0.pickFlag == "pick" }
        case "review": return photos.filter { $0.pickFlag == "review" }
        case "reject": return photos.filter { $0.pickFlag == "reject" }
        default:       return photos
        }
    }

    public var activeToneMapper: String {
        if isOpEnabled("agx") { return "agx" }
        if isOpEnabled("sigmoid") { return "sigmoid" }
        if isOpEnabled("filmicrgb") { return "filmicrgb" }
        return "agx"
    }

    public func setToneMapper(_ op: String) {
        recordUndoSnapshotIfNeeded()
        for tm in ["agx", "sigmoid", "filmicrgb"] {
            if let idx = findOpIndex(tm, instance: 0) {
                ops[idx].enabled = (tm == op)
            } else if tm == op {
                ops.append(PipeOpInstance(op: tm, enabled: true, instance: 0))
            }
        }
        pushToEngine()
    }

    /// Contract-compatible view of the AI pins with named components.
    public var aiMaskPoints: [(x: Float, y: Float, label: Int)] {
        if let inst = ops.first(where: { $0.op == "exposure" && $0.instance >= 1 && $0.mask?["ai"] != nil }),
           let ai = inst.mask?["ai"]?.objectValue,
           let pts = ai["points"]?.arrayValue {
            return parsePointsArray(pts)
        }
        if let inst = ops.first(where: { $0.op == "ai_mask" && $0.enabled }),
           let pts = inst.params["points"]?.arrayValue {
            return parsePointsArray(pts)
        }
        return []
    }

    private func parsePointsArray(_ pts: [JSONVal]) -> [(x: Float, y: Float, label: Int)] {
        pts.compactMap { item in
            guard let obj = item.objectValue,
                  let x = obj["x"]?.doubleValue,
                  let y = obj["y"]?.doubleValue else { return nil }
            let label = obj["label"]?.intValue ?? 1
            return (Float(x), Float(y), label)
        }
    }

    // MARK: - Default Pipeline

    private static func defaultOps() -> [PipeOpInstance] {
        [
            PipeOpInstance(
                op: "exposure",
                enabled: true,
                instance: 0,
                params: [
                    "exposure": .double(0.0),
                    "black": .double(0.0)
                ]
            ),
            PipeOpInstance(
                op: "colorbalancergb",
                enabled: true,
                instance: 0,
                params: [
                    "contrast": .double(0.08),
                    "vibrance": .double(0.15),
                    "saturation_global": .double(0.0)
                ]
            ),
            PipeOpInstance(
                op: "agx",
                enabled: true,
                instance: 0,
                params: [
                    "curve_contrast_around_pivot": .double(2.75)
                ]
            )
        ]
    }

    // MARK: - Undo / Redo Coalescing

    public func beginCoalescedEdit() {
        guard !isCoalescingEdit else { return }
        isCoalescingEdit = true
        pendingKernelCommit = true
        coalescedSnapshot = ops
    }

    public func endCoalescedEdit() {
        guard isCoalescingEdit else { return }
        isCoalescingEdit = false
        var changed = false
        if let snap = coalescedSnapshot, snap != ops {
            pushUndoSnapshot(snap)
            changed = true
        }
        coalescedSnapshot = nil
        // One gesture = one Studio Kernel commit.
        if changed {
            commitToKernel(message: "Desktop edit")
        } else {
            pendingKernelCommit = false
        }
    }

    private func recordUndoSnapshotIfNeeded() {
        guard !isCoalescingEdit else { return }
        pendingKernelCommit = true
        pushUndoSnapshot(ops)
    }

    private func pushUndoSnapshot(_ snapshot: [PipeOpInstance]) {
        undoStack.append(snapshot)
        undoKernelFlags.append(false)
        if undoStack.count > Self.maxUndoDepth {
            let drop = undoStack.count - Self.maxUndoDepth
            undoStack.removeFirst(drop)
            undoKernelFlags.removeFirst(min(drop, undoKernelFlags.count))
        }
        redoStack.removeAll(keepingCapacity: true)
        redoKernelFlags.removeAll(keepingCapacity: true)
    }

    public func undo() {
        guard let prev = undoStack.popLast() else { return }
        let hadCommit = undoKernelFlags.popLast() ?? false
        redoStack.append(ops)
        redoKernelFlags.append(hadCommit)
        ops = prev
        pendingKernelCommit = false
        pushToEngine()
        if hadCommit { stepKernel(undo: true) }
    }

    public func redo() {
        guard let next = redoStack.popLast() else { return }
        let hadCommit = redoKernelFlags.popLast() ?? false
        undoStack.append(ops)
        undoKernelFlags.append(hadCommit)
        ops = next
        pendingKernelCommit = false
        pushToEngine()
        if hadCommit { stepKernel(undo: false) }
    }

    // MARK: - Op Lookup & Accessors

    private func findOpIndex(_ op: String, instance: Int) -> Int? {
        ops.firstIndex { $0.op == op && $0.instance == instance }
    }

    private func ensureOpIndex(_ op: String, instance: Int, autoEnable: Bool) -> Int {
        if let idx = findOpIndex(op, instance: instance) {
            if autoEnable && !ops[idx].enabled {
                ops[idx].enabled = true
            }
            return idx
        }
        ops.append(PipeOpInstance(op: op, enabled: autoEnable, instance: instance))
        return ops.count - 1
    }

    public func paramDouble(op: String, instance: Int = 0, key: String, fallback: Double) -> Double {
        guard let idx = findOpIndex(op, instance: instance),
              let val = ops[idx].params[key]?.doubleValue else {
            return fallback
        }
        return val
    }

    public func paramBool(op: String, instance: Int = 0, key: String, fallback: Bool) -> Bool {
        guard let idx = findOpIndex(op, instance: instance),
              let val = ops[idx].params[key]?.boolValue else {
            return fallback
        }
        return val
    }

    public func paramInt(op: String, instance: Int = 0, key: String, fallback: Int) -> Int {
        guard let idx = findOpIndex(op, instance: instance),
              let val = ops[idx].params[key]?.intValue else {
            return fallback
        }
        return val
    }

    public func paramString(op: String, instance: Int = 0, key: String, fallback: String = "") -> String {
        guard let idx = findOpIndex(op, instance: instance),
              let val = ops[idx].params[key]?.stringValue else {
            return fallback
        }
        return val
    }

    public func paramArray(op: String, instance: Int = 0, key: String, count: Int, fallback: Double) -> [Double] {
        var result = [Double](repeating: fallback, count: max(0, count))
        guard let idx = findOpIndex(op, instance: instance),
              let arr = ops[idx].params[key]?.arrayValue else {
            return result
        }
        for i in 0..<min(result.count, arr.count) {
            if let d = arr[i].doubleValue {
                result[i] = d
            }
        }
        return result
    }

    public func isOpEnabled(_ op: String, instance: Int = 0) -> Bool {
        guard let idx = findOpIndex(op, instance: instance) else { return false }
        return ops[idx].enabled
    }

    public func setOpEnabled(_ op: String, instance: Int = 0, _ enabled: Bool) {
        recordUndoSnapshotIfNeeded()
        if let idx = findOpIndex(op, instance: instance) {
            ops[idx].enabled = enabled
        } else if enabled {
            ops.append(PipeOpInstance(op: op, enabled: true, instance: instance))
        }
        pushToEngine()
    }

    public func setParam(
        op: String,
        instance: Int = 0,
        key: String,
        value: JSONVal,
        autoEnable: Bool = true
    ) {
        recordUndoSnapshotIfNeeded()
        let idx = ensureOpIndex(op, instance: instance, autoEnable: autoEnable)
        ops[idx].params[key] = value
        pushToEngine()
    }

    @discardableResult
    public func addInstance(op: String, multiName: String, mask: [String: JSONVal]? = nil) -> Int {
        recordUndoSnapshotIfNeeded()
        let used = Set(ops.filter { $0.op == op }.map(\.instance))
        var nextInst = 0
        while used.contains(nextInst) {
            nextInst += 1
        }
        ops.append(
            PipeOpInstance(
                op: op,
                enabled: true,
                instance: nextInst,
                multiName: multiName,
                params: [:],
                mask: mask
            )
        )
        pushToEngine()
        return nextInst
    }

    public func removeInstance(op: String, instance: Int) {
        guard let idx = findOpIndex(op, instance: instance) else { return }
        recordUndoSnapshotIfNeeded()
        ops.remove(at: idx)
        pushToEngine()
    }

    public func applyPreset(op: String, instance: Int = 0, preset: OpPreset) {
        recordUndoSnapshotIfNeeded()
        let idx = ensureOpIndex(op, instance: instance, autoEnable: true)
        for (k, v) in preset.params {
            ops[idx].params[k] = v
        }
        pushToEngine()
    }

    private static func makeAiMask(
        mode: String,
        points: [(Float, Float, Int)]?,
        invert: Bool
    ) -> [String: JSONVal] {
        var aiSpec: [String: JSONVal] = ["mode": .string(mode), "invert": .bool(invert)]
        if let points, !points.isEmpty {
            aiSpec["points"] = .array(points.map {
                .object(["x": .double(Double($0.0)), "y": .double(Double($0.1)), "label": .int($0.2)])
            })
        }
        return ["opacity": .double(100.0), "invert": .bool(invert), "ai": .object(aiSpec)]
    }

    private func nextExposureInstance() -> Int {
        let used = Set(ops.filter { $0.op == "exposure" }.map(\.instance))
        var inst = 1
        while used.contains(inst) { inst += 1 }
        return inst
    }

    public func upsertAiMaskExposure(
        mode: String,
        points: [(Float, Float, Int)]?,
        boostEv: Double,
        invert: Bool
    ) {
        recordUndoSnapshotIfNeeded()
        let maskObj = Self.makeAiMask(mode: mode, points: points, invert: invert)
        if let idx = ops.firstIndex(where: { $0.op == "exposure" && $0.instance >= 1 && $0.mask?["ai"] != nil }) {
            ops[idx].enabled = true
            ops[idx].multiName = "AI \(mode.capitalized)"
            ops[idx].params["exposure"] = .double(boostEv)
            ops[idx].mask = maskObj
        } else {
            ops.append(PipeOpInstance(
                op: "exposure", enabled: true, instance: nextExposureInstance(),
                multiName: "AI \(mode.capitalized)", params: ["exposure": .double(boostEv)], mask: maskObj
            ))
        }
        pushToEngine()
    }

    public func addAiMaskPoint(nx: Float, ny: Float, label: Int) {
        var pts = aiMaskPoints
        pts.append((nx, ny, label))
        let currentEv: Double
        let currentInvert: Bool
        if let inst = ops.first(where: { $0.op == "exposure" && $0.instance >= 1 && $0.mask?["ai"] != nil }) {
            currentEv = inst.params["exposure"]?.doubleValue ?? 0.55
            currentInvert = inst.mask?["invert"]?.boolValue ?? false
        } else {
            currentEv = 0.55
            currentInvert = false
        }
        upsertAiMaskExposure(mode: "point", points: pts, boostEv: currentEv, invert: currentInvert)
        showToast(label == 1 ? "Added AI subject pin (\(pts.count))" : "Added AI exclude pin (\(pts.count))")
    }

    public func clearAiMaskPoints() {
        guard let idx = ops.firstIndex(where: { $0.op == "exposure" && $0.instance >= 1 && $0.mask?["ai"] != nil }) else { return }
        recordUndoSnapshotIfNeeded()
        ops.remove(at: idx)
        pushToEngine()
        showToast("Cleared AI mask")
    }

    public func setCropMode(_ active: Bool) {
        guard cropModeActive != active else { return }
        cropModeActive = active
        if active {
            // Ensure crop op exists with full-frame defaults when entering crop tool
            if findOpIndex("crop", instance: 0) == nil {
                ops.append(
                    PipeOpInstance(
                        op: "crop",
                        enabled: true,
                        instance: 0,
                        params: [
                            "cx": .double(0.0),
                            "cy": .double(0.0),
                            "cw": .double(1.0),
                            "ch": .double(1.0)
                        ]
                    )
                )
            }
            resetZoom()
        }
        pushToEngine()
    }

    // MARK: - Lossless JSON Serialization & Engine Sync

    public func serializeOpsJSON(suppressCrop: Bool = false) -> String {
        var jsonOps: [[String: Any]] = []
        jsonOps.reserveCapacity(ops.count)

        for item in ops {
            var dict: [String: Any] = [:]
            // Start with preserved rawFields (modversion, params_blob, blendop_params_blob, etc.)
            for (k, v) in item.rawFields {
                dict[k] = v.toFoundationObject()
            }
            dict["op"] = item.op
            dict["enabled"] = (suppressCrop && item.op == "crop") ? false : item.enabled
            dict["instance"] = item.instance
            if !item.multiName.isEmpty {
                dict["multi_name"] = item.multiName
            }
            if item.opaque {
                dict["opaque"] = true
            } else {
                var pDict: [String: Any] = [:]
                for (k, v) in item.params {
                    pDict[k] = v.toFoundationObject()
                }
                dict["params"] = pDict
            }
            if let mask = item.mask {
                var mDict: [String: Any] = [:]
                for (k, v) in mask {
                    mDict[k] = v.toFoundationObject()
                }
                dict["mask"] = mDict
            }
            jsonOps.append(dict)
        }

        // The published declarative contract is exactly `ops` (+ the render hint
        // that seeds a sidecar); op order is the array order.
        var root: [String: Any] = ["ops": jsonOps]
        if let sourceGrade, !sourceGrade.isEmpty {
            root["source_grade"] = sourceGrade
        }

        guard let data = try? JSONSerialization.data(withJSONObject: root, options: [.sortedKeys]),
              let str = String(data: data, encoding: .utf8) else {
            return "{\"ops\":[]}"
        }
        return str
    }

    public func pushToEngine() {
        guard let eng = engine else { return }
        let json = serializeOpsJSON(suppressCrop: cropModeActive)
        var errBuf = [CChar](repeating: 0, count: 512)
        let baseDir = currentPhotoURL?.deletingLastPathComponent().path ?? "."
        let ok = bt_apply_json(eng, json, baseDir, &errBuf, Int32(errBuf.count))
        if ok {
            lastError = nil
            // Re-apply display options because bt_apply_json rebuilds PipeState
            bt_set_display_options(eng, edrEnabled, hdrHeadroomEv, clippingZebras, softProofCS, autoLensEnabled)
            pushSoftProofToEngine()  // P18 Track C — display-only soft proof survives every edit
            renderTick &+= 1
            if pendingKernelCommit && !isCoalescingEdit {
                commitToKernel(message: "Desktop edit")
            }
        } else {
            lastError = Self.decodeCBuffer(errBuf)
        }
    }

    public func pullFromEngine() {
        guard let eng = engine, let cPtr = bt_get_state_json(eng) else { return }
        defer { bt_free_string(cPtr) }
        let jsonText = String(cString: cPtr)
        guard let rootVal = JSONVal.parseJSON(jsonText)?.objectValue else { return }

        if let sx = rootVal["source_grade"]?.stringValue { sourceGrade = sx }

        guard let rawOps = rootVal["ops"]?.arrayValue else { return }
        ops = parseOpInstances(rawOps)
        renderTick &+= 1
    }

    /// Declarative edit-spec ops (engine state JSON or a Studio Kernel graph) → editable instances.
    /// Stable UUIDs are kept per `op#instance` so SwiftUI identity survives a re-sync.
    private func parseOpInstances(_ rawOps: [JSONVal]) -> [PipeOpInstance] {
        let knownKeys: Set<String> = ["op", "enabled", "instance", "multi_name", "params", "mask", "opaque"]

        var existingIDs: [String: UUID] = [:]
        for o in ops {
            existingIDs["\(o.op)#\(o.instance)"] = o.id
        }

        var parsed: [PipeOpInstance] = []
        parsed.reserveCapacity(rawOps.count)

        for entry in rawOps {
            guard let obj = entry.objectValue,
                  let opName = obj["op"]?.stringValue, !opName.isEmpty else { continue }
            let enabled = obj["enabled"]?.boolValue ?? true
            let inst = obj["instance"]?.intValue ?? 0
            let mname = obj["multi_name"]?.stringValue ?? ""
            let opaque = obj["opaque"]?.boolValue ?? false
            let params = obj["params"]?.objectValue ?? [:]
            let mask = obj["mask"]?.objectValue

            var extras: [String: JSONVal] = [:]
            for (k, v) in obj where !knownKeys.contains(k) {
                extras[k] = v
            }

            let key = "\(opName)#\(inst)"
            let stableID = existingIDs[key] ?? UUID()
            parsed.append(
                PipeOpInstance(
                    id: stableID,
                    op: opName,
                    enabled: enabled,
                    instance: inst,
                    multiName: mname,
                    params: params,
                    mask: mask,
                    opaque: opaque,
                    rawFields: extras
                )
            )
        }

        return parsed
    }

    public func refreshHistogram() {
        guard let eng = engine else { return }
        var buf = [UInt32](repeating: 0, count: 1024)
        let ok = buf.withUnsafeMutableBufferPointer { ptr -> Bool in
            guard let base = ptr.baseAddress else { return false }
            return bt_get_scopes_histogram(eng, base)
        }
        if ok {
            histogram = buf
        }
        refreshScopeMetrics()
    }

    // MARK: - P18 Track C — Live GPU Scopes & ICC Soft-Proofing (display-only)

    /// Zero-copy borrowed GPU scope texture (0=vectorscope, 1=waveform, 2=parade) on
    /// the engine's own MTLDevice, ready for a MTKView blit with no CPU pixel readback.
    public func scopeTexture(kind: Int32) -> MTLTexture? {
        guard let eng = engine, let raw = bt_get_scope_texture(eng, kind) else { return nil }
        return Unmanaged<MTLTexture>.fromOpaque(raw).takeUnretainedValue()
    }

    /// Reads the lightweight GPU-accumulated scope metrics of the last drawable render.
    public func refreshScopeMetrics() {
        guard let eng = engine else { return }
        var m = bt_scope_metrics_c()
        guard bt_get_scope_metrics(eng, &m), m.valid else { return }
        scopeMetrics = ScopeMetricsSnapshot(
            vectorscopeSkinLinePct: m.vectorscope_skin_line_pct,
            vectorscopeMeanHueDeg: m.vectorscope_mean_hue_deg,
            vectorscopeMeanChroma: m.vectorscope_mean_chroma,
            gamutOutOfGamutPixels: m.gamut_out_of_gamut_pixels,
            gamutTotalPixels: m.gamut_total_pixels,
            gamutOutOfGamutPct: m.gamut_out_of_gamut_pct,
            lumaMin: m.luma_min,
            lumaP50: m.luma_p50,
            lumaMax: m.luma_max,
            valid: true
        )
        scopeLive = true
    }

    private func pushSoftProofToEngine() {
        guard let eng = engine else { return }
        let target: String
        if softProofProfile == .custom, let p = softProofICCPath, !p.isEmpty {
            target = p
        } else {
            target = softProofProfile.token
        }
        target.withCString { cpath in
            bt_set_soft_proof(eng, softProofEnabled, cpath, gamutWarningEnabled, 1)
        }
    }

    public func setSoftProofEnabled(_ on: Bool) {
        softProofEnabled = on
        pushSoftProofToEngine()
    }

    public func setGamutWarningEnabled(_ on: Bool) {
        gamutWarningEnabled = on
        pushSoftProofToEngine()
    }

    public func selectSoftProofProfile(_ target: SoftProofTarget) {
        if target == .custom {
            chooseCustomSoftProofProfile()
            return
        }
        softProofProfile = target
        softProofICCPath = nil
        softProofEnabled = true
        pushSoftProofToEngine()
    }

    /// NSOpenPanel picker for any ColorSync .icc/.icm profile on disk (display-only).
    public func chooseCustomSoftProofProfile() {
        let panel = NSOpenPanel()
        panel.allowsMultipleSelection = false
        panel.canChooseDirectories = false
        panel.canChooseFiles = true
        panel.title = "Choose an ICC Soft-Proof Profile"
        var types: [UTType] = []
        if let icc = UTType(filenameExtension: "icc") { types.append(icc) }
        if let icm = UTType(filenameExtension: "icm") { types.append(icm) }
        if !types.isEmpty { panel.allowedContentTypes = types }
        guard panel.runModal() == .OK, let url = panel.url else { return }
        softProofICCPath = url.path
        softProofProfile = .custom
        softProofEnabled = true
        pushSoftProofToEngine()
    }

    // MARK: - File, Folder & Culling Actions

    public func openURL(_ url: URL, gradePath: String? = nil) {
        var isDir: ObjCBool = false
        guard FileManager.default.fileExists(atPath: url.path, isDirectory: &isDir) else {
            lastError = "File not found: \(url.path)"
            showToast("File not found")
            return
        }
        if isDir.boolValue {
            loadFolder(url)
            if let first = photos.first {
                loadPhoto(first.url, gradePath: gradePath)
            }
        } else {
            loadFolder(url.deletingLastPathComponent())
            loadPhoto(url, gradePath: gradePath)
        }
    }

    public func loadPhoto(_ url: URL, gradePath: String? = nil) {
        guard let eng = engine else {
            lastError = "Metal engine unavailable"
            return
        }
        var errBuf = [CChar](repeating: 0, count: 512)
        guard bt_load_raw(eng, url.path, &errBuf, Int32(errBuf.count)) else {
            let msg = Self.decodeCBuffer(errBuf)
            lastError = msg
            showToast("Load failed: \(msg)")
            return
        }

        var w: UInt32 = 0
        var h: UInt32 = 0
        var orient: Int32 = 1
        var isRgb: Bool = false
        if bt_get_raw_info(eng, &w, &h, &orient, &isRgb) {
            rawWidth = w
            rawHeight = h
            rawOrient = orient
            isRgbInput = isRgb
        }

        currentPhotoURL = url
        selectedPhotoIDs = [url]
        undoStack.removeAll(keepingCapacity: true)
        redoStack.removeAll(keepingCapacity: true)
        undoKernelFlags.removeAll(keepingCapacity: true)
        redoKernelFlags.removeAll(keepingCapacity: true)
        pendingKernelCommit = false
        cropModeActive = false
        lastError = nil

        let sidecar = gradePath ?? (url.path + ".btgrade")
        var sidecarLoaded = false
        if FileManager.default.fileExists(atPath: sidecar) {
            if bt_load_btgrade(eng, sidecar, &errBuf, Int32(errBuf.count)) {
                sidecarLoaded = true
                sourceGrade = sidecar
                bt_set_display_options(eng, edrEnabled, hdrHeadroomEv, clippingZebras, softProofCS, autoLensEnabled)
                pullFromEngine()
            } else {
                sourceGrade = nil
                ops = Self.defaultOps()
                pushToEngine()
            }
        } else {
            sourceGrade = nil
            bt_reset_state(eng)
            ops = Self.defaultOps()
            pushToEngine()
        }

        openStudioDocument(for: url, sidecar: sidecarLoaded ? sidecar : nil)

        if let idx = photos.firstIndex(where: { $0.url == url }) {
            photos[idx].isLoaded = true
        }
        resetZoom()
        renderTick &+= 1
    }

    public func loadFolder(_ dir: URL) {
        guard let items = try? FileManager.default.contentsOfDirectory(
            at: dir,
            includingPropertiesForKeys: [.isRegularFileKey],
            options: [.skipsHiddenFiles]
        ) else { return }

        let matching = items
            .filter { Self.supportedExtensions.contains($0.pathExtension.lowercased()) }
            .sorted { $0.lastPathComponent.localizedStandardCompare($1.lastPathComponent) == .orderedAscending }

        folderLoadGeneration &+= 1
        let gen = folderLoadGeneration

        let saved = UserDefaults.standard.dictionary(forKey: "BlazingtableCullDecisions") as? [String: [String: Any]] ?? [:]
        photos = matching.map { url in
            let decision = saved[url.absoluteString]
            return CullPhotoItem(url: url, pickFlag: decision?["flag"] as? String ?? "unflagged",
                                 rating: decision?["rating"] as? Int ?? 0, isLoaded: url == currentPhotoURL)
        }

        let urlsToProbe = photos.map(\.url)
        Task.detached(priority: .userInitiated) {
            await withTaskGroup(of: BackgroundPhotoProbe.self) { group in
                let maxConcurrent = 6
                var nextIdx = 0

                func enqueue(_ u: URL) {
                    group.addTask {
                        Self.probePhotoOffMain(url: u)
                    }
                }

                while nextIdx < min(maxConcurrent, urlsToProbe.count) {
                    enqueue(urlsToProbe[nextIdx])
                    nextIdx += 1
                }

                for await result in group {
                    await MainActor.run { [weak self] in
                        guard let self, self.folderLoadGeneration == gen else { return }
                        guard let idx = self.photos.firstIndex(where: { $0.url == result.url }) else { return }
                        if let rgba = result.rgba, result.width > 0, result.height > 0,
                           let img = Self.makeNSImage(rgba: rgba, width: result.width, height: result.height) {
                            self.photos[idx].thumbnail = img
                        }
                        self.photos[idx].captureDate = result.captureDate
                        if let score = result.cullScore {
                            self.photos[idx].cullScore = score
                        }
                        if let sharp = result.focusSharpness {
                            self.photos[idx].focusSharpness = sharp
                        }
                        if let eyes = result.eyesOpen {
                            self.photos[idx].eyesOpen = eyes
                        }
                        self.photos[idx].analyzed = result.focusSharpness != nil && result.eyesOpen != nil
                    }

                    if nextIdx < urlsToProbe.count {
                        enqueue(urlsToProbe[nextIdx])
                        nextIdx += 1
                    }
                }
            }
        }
    }

    private nonisolated static func probePhotoOffMain(url: URL) -> BackgroundPhotoProbe {
        var rgbaData: Data?
        var outW = 0
        var outH = 0

        var rgbaPtr: UnsafeMutablePointer<UInt8>?
        var w: UInt32 = 0
        var h: UInt32 = 0
        if bt_extract_preview_rgba(url.path, 224, &rgbaPtr, &w, &h), let ptr = rgbaPtr {
            defer { bt_free_bytes(ptr) }
            let count = Int(w) * Int(h) * 4
            if count > 0 {
                rgbaData = Data(bytes: ptr, count: count)
                outW = Int(w)
                outH = Int(h)
            }
        }

        var flag: String?
        var score: Double?
        var sharp: Double?
        var eyes: Bool?
        if let cPtr = bt_cull_image_json(url.path) {
            defer { bt_free_string(cPtr) }
            let jsonStr = String(cString: cPtr)
            if let root = JSONVal.parseJSON(jsonStr)?.objectValue,
               let arr = root["items"]?.arrayValue,
               let first = arr.first?.objectValue {
                flag = first["pick_flag"]?.stringValue
                score = first["cull_score"]?.doubleValue
                sharp = first["focus_sharpness"]?.doubleValue
                eyes = first["eyes_open"]?.boolValue
            }
        }

        var captureDate: Date?
        if let source = CGImageSourceCreateWithURL(url as CFURL, nil),
           let properties = CGImageSourceCopyPropertiesAtIndex(source, 0, nil) as? [CFString: Any],
           let exif = properties[kCGImagePropertyExifDictionary] as? [CFString: Any],
           let dateString = exif[kCGImagePropertyExifDateTimeOriginal] as? String {
            let formatter = DateFormatter()
            formatter.locale = Locale(identifier: "en_US_POSIX")
            formatter.dateFormat = "yyyy:MM:dd HH:mm:ss"
            captureDate = formatter.date(from: dateString)
        }
        return BackgroundPhotoProbe(
            url: url,
            rgba: rgbaData,
            width: outW,
            height: outH,
            pickFlag: flag,
            cullScore: score,
            focusSharpness: sharp,
            eyesOpen: eyes,
            captureDate: captureDate
        )
    }

    private static func makeNSImage(rgba: Data, width: Int, height: Int) -> NSImage? {
        guard let provider = CGDataProvider(data: rgba as CFData),
              let cg = CGImage(
                  width: width,
                  height: height,
                  bitsPerComponent: 8,
                  bitsPerPixel: 32,
                  bytesPerRow: width * 4,
                  space: CGColorSpaceCreateDeviceRGB(),
                  bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.premultipliedLast.rawValue),
                  provider: provider,
                  decode: nil,
                  shouldInterpolate: true,
                  intent: .defaultIntent
              ) else { return nil }
        return NSImage(cgImage: cg, size: NSSize(width: width, height: height))
    }

    // MARK: - Scene Intelligence, Export & Sidecar Actions

    public func runAutoGrade(impact: Float = 1.0) {
        guard let eng = engine else { return }
        recordUndoSnapshotIfNeeded()
        var errBuf = [CChar](repeating: 0, count: 512)
        if bt_auto_grade(eng, impact, &errBuf, Int32(errBuf.count)) {
            bt_set_display_options(eng, edrEnabled, hdrHeadroomEv, clippingZebras, softProofCS, autoLensEnabled)
            pullFromEngine()
            commitToKernel(message: "Auto-Grade", actor: .system("scene-intel"))
            showToast("Auto-Grade solved directly into editable IOPs")
        } else {
            let msg = Self.decodeCBuffer(errBuf)
            lastError = msg
            showToast("Auto-Grade failed: \(msg)")
        }
    }

    public func runMatchLook(refURL: URL, impact: Float = 1.0) {
        guard let eng = engine else { return }
        recordUndoSnapshotIfNeeded()
        var preDe: Float = 0
        var postDe: Float = 0
        var errBuf = [CChar](repeating: 0, count: 512)
        if bt_match_look(eng, refURL.path, impact, &preDe, &postDe, &errBuf, Int32(errBuf.count)) {
            bt_set_display_options(eng, edrEnabled, hdrHeadroomEv, clippingZebras, softProofCS, autoLensEnabled)
            pullFromEngine()
            commitToKernel(message: "Match Look: \(refURL.lastPathComponent)", actor: .system("match-look"))
            showToast(String(format: "Matched %@ · ΔE %.1f → %.1f", refURL.lastPathComponent, preDe, postDe))
        } else {
            let msg = Self.decodeCBuffer(errBuf)
            lastError = msg
            showToast("Match Look failed: \(msg)")
        }
    }

    @discardableResult
    public func saveGrade(to url: URL) -> Bool {
        guard let eng = engine else { return false }
        var errBuf = [CChar](repeating: 0, count: 512)
        if bt_save_btgrade(eng, url.path, &errBuf, Int32(errBuf.count)) {
            sourceGrade = url.path
            showToast("Saved \(url.lastPathComponent)")
            return true
        } else {
            let msg = Self.decodeCBuffer(errBuf)
            lastError = msg
            showToast("Save grade failed: \(msg)")
            return false
        }
    }

    @discardableResult
    public func exportFull(to url: URL, quality: Int = 95, bpp: Int = 16) -> Bool {
        guard let eng = engine else { return false }
        var ms: Double = 0
        var errBuf = [CChar](repeating: 0, count: 512)
        if bt_export_full(eng, url.path, Int32(quality), Int32(bpp), &ms, &errBuf, Int32(errBuf.count)) {
            showToast(String(format: "Exported %@ in %.0f ms", url.lastPathComponent, ms))
            return true
        } else {
            let msg = Self.decodeCBuffer(errBuf)
            lastError = msg
            showToast("Export failed: \(msg)")
            return false
        }
    }

    @discardableResult
    public func exportHdrGainMap(to url: URL, headroom: Float? = nil, quality: Int = 95) -> Bool {
        guard let eng = engine else { return false }
        var ms: Double = 0
        var errBuf = [CChar](repeating: 0, count: 512)
        let hr = headroom ?? hdrHeadroomEv
        if bt_export_hdr_gainmap(eng, url.path, hr, Int32(quality), &ms, &errBuf, Int32(errBuf.count)) {
            showToast(String(format: "Exported HDR Gain Map %@ in %.0f ms", url.lastPathComponent, ms))
            return true
        } else {
            let msg = Self.decodeCBuffer(errBuf)
            lastError = msg
            showToast("HDR export failed: \(msg)")
            return false
        }
    }

    public func syncEditsToPicks() {
        guard let eng = engine else { return }
        let targets: [URL]
        if selectedPhotoIDs.count > 1 {
            targets = photos.map(\.url).filter { selectedPhotoIDs.contains($0) }
        } else {
            targets = photos.filter { $0.pickFlag == "pick" }.map(\.url)
        }

        guard !targets.isEmpty else {
            showToast("No picked photos to sync")
            return
        }

        var synced = 0
        var errBuf = [CChar](repeating: 0, count: 256)
        for photoURL in targets {
            let sidecar = photoURL.path + ".btgrade"
            if bt_save_btgrade(eng, sidecar, &errBuf, Int32(errBuf.count)) {
                synced += 1
            }
        }
        showToast("Synced edits to \(synced) picked photo\(synced == 1 ? "" : "s")")
    }

    public func setPickFlag(_ flag: String, for url: URL? = nil) {
        guard let target = url ?? currentPhotoURL,
              let idx = photos.firstIndex(where: { $0.url == target }) else { return }
        photos[idx].pickFlag = flag
        saveCullDecision(photos[idx])
        showToast("\(photos[idx].filename) marked \(flag.uppercased())")
    }

    public func setRating(_ rating: Int, for url: URL? = nil) {
        guard let target = url ?? currentPhotoURL,
              let idx = photos.firstIndex(where: { $0.url == target }) else { return }
        let clamped = max(0, min(5, rating))
        photos[idx].rating = clamped
        saveCullDecision(photos[idx])
        showToast("\(photos[idx].filename) rated \(clamped)★")
    }

    private func saveCullDecision(_ photo: CullPhotoItem) {
        var saved = UserDefaults.standard.dictionary(forKey: "BlazingtableCullDecisions") as? [String: [String: Any]] ?? [:]
        saved[photo.url.absoluteString] = ["flag": photo.pickFlag, "rating": photo.rating]
        UserDefaults.standard.set(saved, forKey: "BlazingtableCullDecisions")
    }

    public func stepPhoto(_ delta: Int) {
        let list = activePrototype == .velocity ? filteredPhotos.sorted {
            switch ($0.captureDate, $1.captureDate) {
            case let (a?, b?): return a == b ? $0.filename < $1.filename : a < b
            case (_?, nil): return true
            case (nil, _?): return false
            default: return $0.filename.localizedStandardCompare($1.filename) == .orderedAscending
            }
        } : filteredPhotos
        guard !list.isEmpty else { return }
        if let cur = currentPhotoURL, let idx = list.firstIndex(where: { $0.url == cur }) {
            let nextIdx = (idx + delta + list.count) % list.count
            loadPhoto(list[nextIdx].url, gradePath: nil)
        } else {
            loadPhoto(list[0].url, gradePath: nil)
        }
    }

    public func resetEdits() {
        guard let eng = engine else { return }
        recordUndoSnapshotIfNeeded()
        bt_reset_state(eng)
        ops = Self.defaultOps()
        cropModeActive = false
        pushToEngine()
        showToast("Reset edits to neutral")
    }

    /// Alias kept for callers written against the public contract name.
    public func resetAllEdits() { resetEdits() }

    /// Reset one module instance back to its catalogue defaults inside a single undo step.
    public func resetOp(op: String, instance: Int = 0) {
        guard let spec = ModuleCatalog.spec(for: op) else {
            removeInstance(op: op, instance: instance)
            return
        }
        beginCoalescedEdit()
        if findOpIndex(op, instance: instance) == nil {
            ops.append(PipeOpInstance(op: op, enabled: true, instance: instance))
        }
        for param in spec.params {
            switch param.kind {
            case .toggle:
                setParam(op: op, instance: instance, key: param.id, value: .bool(param.defaultValue != 0), autoEnable: false)
            case .choice:
                setParam(op: op, instance: instance, key: param.id, value: .int(Int(param.defaultValue)), autoEnable: false)
            case .stringPath:
                let defStr = (op == "ai_mask" && param.id == "mode") ? "subject"
                    : (op == "rasterfile" && param.id == "space") ? "sensor" : ""
                setParam(op: op, instance: instance, key: param.id, value: .string(defStr), autoEnable: false)
            case .slider:
                setParam(op: op, instance: instance, key: param.id, value: .double(param.defaultValue), autoEnable: false)
            case .evBands9:
                let vals = (0..<9).map { _ in JSONVal.double(param.defaultValue) }
                setParam(op: op, instance: instance, key: param.id, value: .array(vals), autoEnable: false)
            case .hsl8:
                let ones = (0..<8).map { _ in JSONVal.double(1.0) }
                let zeros = (0..<8).map { _ in JSONVal.double(0.0) }
                setParam(op: op, instance: instance, key: "sat", value: .array(ones), autoEnable: false)
                setParam(op: op, instance: instance, key: "hue", value: .array(zeros), autoEnable: false)
                setParam(op: op, instance: instance, key: "bright", value: .array(ones), autoEnable: false)
            }
        }
        endCoalescedEdit()
        pushToEngine()
    }

    // MARK: - Masked Exposure Layers (Photoshop/Capture One-style local adjustments)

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

    // MARK: - Capture One Speed Edit (Hold key + Drag / Scroll)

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

    // MARK: - Tone Curve Presets (single coalesced undo step)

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

    // MARK: - Skin Tone Balance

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

    // MARK: - Auto Optics

    /// Zero-click optical perfection (DxO-style): flip the lens correction profile and repaint.
    public func toggleAutoOptics() {
        autoLensEnabled.toggle()
        applyDisplayOptions()
        showToast(autoLensEnabled ? "Auto-Optics on" : "Auto-Optics off")
    }

    // MARK: - Frame Telemetry

    public func recordFrameStats(_ st: bt_stats_c) {
        stats = st
        gpuMs = st.gpu_ms
        wallMs = st.wall_ms
        fps = st.wall_ms > 0.01 ? min(999.0, 1000.0 / st.wall_ms) : 120.0
        nanCount = st.nan_count
        usedAne = st.used_ane
    }

    // MARK: - Native Panels (thin presentations; results route through the typed actions)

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

    public var coalesceHandler: (Bool) -> Void {
        { [weak self] editing in
            guard let self else { return }
            if editing { self.beginCoalescedEdit() } else { self.endCoalescedEdit() }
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

    private static func decodeCBuffer(_ buf: [CChar]) -> String {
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


// MARK: - Studio Kernel Sync (single source of truth for history, branches & the AI Edit Ledger)
//
// Division of labour: the per-image engine (`bt_*`) stays the live 16-bit EDR renderer for the
// full 5.7 module catalogue; the Studio Kernel owns the *history* of every edit the
// kernel's declarative vocabulary can express. Display options (EDR, zebras, soft-proof) are never
// part of `ops`, so they can never reach a commit, a ledger entry or an export.

extension PipeDocument {
    private static func opKey(_ o: PipeOpInstance) -> String { "\(o.op)#\(o.instance)" }

    private static func isKernelRepresentable(_ o: PipeOpInstance) -> Bool {
        !o.opaque && o.mask == nil && (ModuleCatalog.spec(for: o.op) != nil || o.op == "studio_note")
    }

    private static func kernelSpec(_ o: PipeOpInstance) -> JSONVal {
        var d: [String: JSONVal] = [
            "op": .string(o.op),
            "enabled": .bool(o.enabled),
            "instance": .int(o.instance),
            "params": .object(o.params)
        ]
        if !o.multiName.isEmpty { d["multi_name"] = .string(o.multiName) }
        return .object(d)
    }

    private static func canonicalKey(_ specs: [JSONVal]) -> String {
        JSONVal.array(specs).toJSONString() ?? ""
    }

    /// Splits the live stack into kernel-committable specs and engine-only module keys.
    private func kernelPartition() -> (specs: [JSONVal], unsynced: [String]) {
        var specs: [JSONVal] = []
        var unsynced: [String] = []
        for o in ops {
            if Self.isKernelRepresentable(o) {
                specs.append(Self.kernelSpec(o))
            } else {
                unsynced.append(Self.opKey(o))
            }
        }
        return (specs, unsynced)
    }

    // MARK: Open

    /// Opens the RAW in the Studio Kernel (`doc.open`) and aligns the branch history with the local stack:
    /// a `.btgrade` sidecar seeds an unborn branch via `grade.import`; otherwise an unborn branch gets a
    /// root commit; an existing history without a sidecar is adopted back into the editor.
    fileprivate func openStudioDocument(for url: URL, sidecar: String?) {
        guard let studio else { return }
        let docID = StudioKernelClient.docID(for: url.path)
        do {
            let info = try studio.openDocument(doc: docID, path: url.path)
            activeDocId = docID
            activeBranch = info.headBranch
            headCommit = info.headCommit
            branches = info.branches
            studioError = nil
            lastKernelOpsKey = nil

            if info.headCommit.isEmpty {
                var seeded = false
                if let sidecar {
                    do {
                        let imp = try studio.importGrade(doc: docID, path: sidecar)
                        headCommit = imp.commit
                        activeBranch = imp.branch.isEmpty ? activeBranch : imp.branch
                        seeded = true
                        if !imp.warnings.isEmpty {
                            showToast("grade.import: \(imp.warnings.count) note(s)")
                        }
                    } catch {
                        // Sidecar holds modules the kernel can't import; fall through to a root commit.
                    }
                }
                if !seeded {
                    commitToKernel(message: "Open", actor: .system("desktop.open"))
                } else {
                    lastKernelOpsKey = Self.canonicalKey(kernelPartition().specs)
                }
            } else if sidecar == nil {
                let head = try studio.getCommit(doc: docID, ref: "HEAD")
                adoptKernelOps(head.ops)
                pushToEngine()
                lastKernelOpsKey = Self.canonicalKey(kernelPartition().specs)
            }
            refreshStudioState()
        } catch let e as StudioKernelError {
            studioError = e.description
        } catch {
            studioError = error.localizedDescription
        }
    }

    // MARK: Commit (CAS)

    /// Commits the kernel-representable subset of the live stack with `expect_head` CAS.
    /// A gesture that changed nothing the kernel can express writes no commit.
    func commitToKernel(message: String, actor: StudioActor = .desktopUser) {
        pendingKernelCommit = false
        guard let studio, let docID = activeDocId else { return }
        let (specs, unsynced) = kernelPartition()
        studioUnsyncedOps = unsynced
        let key = Self.canonicalKey(specs)
        if key == lastKernelOpsKey { return }

        var toCommit = specs
        var attempt = 0
        while true {
            do {
                let c = try studio.applyGrade(doc: docID, branch: activeBranch.isEmpty ? nil : activeBranch,
                                              expectHead: headCommit, ops: toCommit, actor: actor,
                                              message: message)
                headCommit = c.commit
                lastKernelOpsKey = Self.canonicalKey(toCommit)
                if toCommit.count != specs.count { lastKernelOpsKey = nil }
                if !undoKernelFlags.isEmpty { undoKernelFlags[undoKernelFlags.count - 1] = true }
                studioError = nil
                refreshStudioState()
                return
            } catch let e as StudioKernelError where e.isRevisionConflict && attempt == 0 {
                // Another actor (agent / CLI) moved the head. The history keeps their commit;
                // re-read the head and commit the editor's state on top of it.
                attempt += 1
                refreshStudioState()
                showToast("Studio head moved by another actor, re-based edit")
            } catch let e as StudioKernelError where e.isUnsupportedOp && toCommit.count == specs.count {
                // Keep every module the kernel accepts; the rest stay engine-only.
                toCommit = specs.filter { spec in
                    (try? studio.validate(doc: docID, ops: [spec])) != nil
                }
                let dropped = specs.count - toCommit.count
                if dropped == 0 {
                    studioError = e.description
                    return
                }
                studioUnsyncedOps = unsynced + ops.filter { Self.isKernelRepresentable($0) }.compactMap { o in
                    (try? studio.validate(doc: docID, ops: [Self.kernelSpec(o)])) == nil ? Self.opKey(o) : nil
                }
            } catch let e as StudioKernelError {
                studioError = e.description
                return
            } catch {
                studioError = error.localizedDescription
                return
            }
        }
    }

    // MARK: Undo / Redo

    fileprivate func stepKernel(undo: Bool) {
        guard let studio, let docID = activeDocId else { return }
        do {
            headCommit = undo ? try studio.undo(doc: docID, branch: activeBranch)
                              : try studio.redo(doc: docID, branch: activeBranch)
            lastKernelOpsKey = Self.canonicalKey(kernelPartition().specs)
            studioError = nil
            refreshStudioState()
        } catch let e as StudioKernelError {
            studioError = e.description
        } catch {
            studioError = error.localizedDescription
        }
    }

    // MARK: Branches

    @discardableResult
    public func createStudioBranch(_ name: String, checkout: Bool = true) -> Bool {
        guard let studio, let docID = activeDocId else { return false }
        do {
            try studio.createBranch(doc: docID, name: name)
            if checkout { return checkoutStudioBranch(name) }
            refreshStudioState()
            return true
        } catch {
            studioError = (error as? StudioKernelError)?.description ?? error.localizedDescription
            showToast("Branch failed: \(studioError ?? "")")
            return false
        }
    }

    @discardableResult
    public func checkoutStudioBranch(_ name: String) -> Bool {
        guard let studio, let docID = activeDocId else { return false }
        do {
            let b = try studio.checkoutBranch(doc: docID, name: name)
            activeBranch = b.name
            headCommit = b.head
            try adoptHead(of: docID, studio: studio)
            // Local undo steps belong to the previous branch's reflog.
            undoStack.removeAll(keepingCapacity: true)
            redoStack.removeAll(keepingCapacity: true)
            undoKernelFlags.removeAll(keepingCapacity: true)
            redoKernelFlags.removeAll(keepingCapacity: true)
            refreshStudioState()
            showToast("Branch \(b.name)")
            return true
        } catch {
            studioError = (error as? StudioKernelError)?.description ?? error.localizedDescription
            showToast("Checkout failed: \(studioError ?? "")")
            return false
        }
    }

    /// 1-click revert: re-applies the grade of any prior commit as a NEW commit on the active branch
    /// (history is never rewritten, so the ledger hash chain stays intact).
    @discardableResult
    public func restoreStudioCommit(_ commit: String) -> Bool {
        guard let studio, let docID = activeDocId else { return false }
        do {
            let target = try studio.getCommit(doc: docID, ref: commit)
            recordUndoSnapshotIfNeeded()
            adoptKernelOps(target.ops)
            pushToEngine()   // commits via the pending flag
            if pendingKernelCommit { commitToKernel(message: "Revert to \(commit.prefix(8))") }
            return true
        } catch {
            studioError = (error as? StudioKernelError)?.description ?? error.localizedDescription
            return false
        }
    }

    public func diffStudioCommits(from: String, to: String) -> StudioDiffEntry? {
        guard let studio, let docID = activeDocId else { return nil }
        return try? studio.diff(doc: docID, from: from, to: to)
    }

    private func adoptHead(of docID: String, studio: StudioKernelClient) throws {
        let head = try studio.getCommit(doc: docID, ref: "HEAD")
        adoptKernelOps(head.ops)
        pendingKernelCommit = false
        pushToEngine()
        lastKernelOpsKey = Self.canonicalKey(kernelPartition().specs)
    }

    /// Replaces the kernel-representable modules with a kernel graph, keeping engine-only modules.
    fileprivate func adoptKernelOps(_ kernelOps: [JSONVal]) {
        let keep = Set(studioUnsyncedOps)
        let carried = ops.filter { !Self.isKernelRepresentable($0) || keep.contains(Self.opKey($0)) }
        var merged = parseOpInstances(kernelOps)
        let have = Set(merged.map(Self.opKey))
        merged.append(contentsOf: carried.filter { !have.contains(Self.opKey($0)) })
        ops = merged
    }

    // MARK: Ledger & State

    /// Re-reads branches + the AI Edit Ledger (and its hash-chain verdict) from the kernel.
    public func refreshStudioState() {
        guard let studio, let docID = activeDocId else { return }
        if let list = try? studio.listBranches(doc: docID) {
            activeBranch = list.current.isEmpty ? activeBranch : list.current
            branches = list.branches
            if let cur = list.branches.first(where: { $0.isCurrent }), !cur.head.isEmpty {
                headCommit = cur.head
            }
        }
        if let entries = try? studio.ledger(doc: docID, limit: 200) {
            ledgerEntries = entries
        }
        if let v = try? studio.verifyLedger(doc: docID) {
            ledgerVerification = v
            ledgerVerified = v.verified
        }
    }

    // MARK: .btgrade Boundary

    /// Imports a .btgrade sidecar into the kernel as a new commit and adopts its grade in the editor.
    @discardableResult
    public func importGradeViaStudio(_ url: URL, branch: String? = nil) -> StudioGradeImportResult? {
        guard let studio, let docID = activeDocId else { return nil }
        do {
            let r = try studio.importGrade(doc: docID, path: url.path, branch: branch)
            activeBranch = r.branch.isEmpty ? activeBranch : r.branch
            headCommit = r.commit
            recordUndoSnapshotIfNeeded()
            try adoptHead(of: docID, studio: studio)
            if !undoKernelFlags.isEmpty { undoKernelFlags[undoKernelFlags.count - 1] = true }
            refreshStudioState()
            return r
        } catch {
            studioError = (error as? StudioKernelError)?.description ?? error.localizedDescription
            showToast("grade.import failed: \(studioError ?? "")")
            return nil
        }
    }

    /// Exports the active branch head through the kernel's lossless `.btgrade` codec.
    /// Refuses (nothing written) when the graph cannot be expressed losslessly unless `allowLossy`.
    @discardableResult
    public func exportGradeViaStudio(to url: URL, allowLossy: Bool = false) -> StudioGradeExportResult? {
        guard let studio, let docID = activeDocId else { return nil }
        do {
            return try studio.exportGrade(doc: docID, path: url.path, allowLossy: allowLossy)
        } catch {
            studioError = (error as? StudioKernelError)?.description ?? error.localizedDescription
            showToast("grade.export failed: \(studioError ?? "")")
            return nil
        }
    }

    // MARK: Studio Render Helpers (zero-copy, display-only)

    /// View options for kernel renders, derived from the document's display settings only.
    public var studioViewOptions: StudioViewOptions {
        StudioViewOptions(edr: edrEnabled, zebras: clippingZebras, softProof: false,
                          softProofColorSpace: softProofCS, zoom: Float(zoomScale))
    }
}
