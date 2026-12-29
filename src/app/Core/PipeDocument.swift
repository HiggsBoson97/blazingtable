import SwiftUI
import AppKit
import Metal
import Observation
import ImageIO
import UniformTypeIdentifiers

/// MARK: - PipeDocument (Unified Observable Darkroom State)

@MainActor
@Observable
public final class PipeDocument {
    /// Engine & Session
    public var engine: OpaquePointer?
    public var metalDevice: MTLDevice?
    public var liveSessionName: String
    public var activePrototype: PrototypeStyle = .focus

    /// Lossless Pipeline State
    public var ops: [PipeOpInstance] = []
    public var sourceGrade: String?
    /// P22-C — curated style slug the survey picker applied last ("" when none is applied).
    public var appliedCuratedStyleSlug: String = ""
    public var renderTick: UInt64 = 0

    /// Display Options
    public var edrEnabled: Bool = true
    public var hdrHeadroomEv: Float = 2.5
    public var clippingZebras: Bool = false
    public var softProofCS: Int32 = 1 // 0=sRGB, 1=DisplayP3, 2=AdobeRGB, 3=Rec2020
    public var autoLensEnabled: Bool = true

    /// P18 Track C — Display-only ICC soft-proofing, out-of-gamut overlay and live scopes
    public var softProofEnabled: Bool = false
    public var softProofProfile: SoftProofTarget = .sRGB
    public var softProofICCPath: String? = nil
    public var gamutWarningEnabled: Bool = false
    public var scopeMetrics: ScopeMetricsSnapshot = ScopeMetricsSnapshot()
    public var scopeLive: Bool = false

    /// Canvas Interaction State
    public var compareMode: CompareMode = .off
    public var splitPosition: CGFloat = 0.5
    public var isHoldingOriginal: Bool = false
    /// Single source of truth for the canvas gesture owner (see `CanvasInteractionMode`).
    public var canvasInteraction: CanvasInteractionMode = .none

    /// Boolean facades over `canvasInteraction` keep every existing call site intact while making
    /// the modes mutually exclusive: `true` takes ownership, `false` releases it only when this
    /// mode owns the canvas, so a neighbouring mode is never stomped.
    public var cropModeActive: Bool {
        get { canvasInteraction == .crop }
        set { canvasInteraction = newValue ? .crop : (canvasInteraction == .crop ? .none : canvasInteraction) }
    }
    public var aiMaskPickMode: Bool {
        get { canvasInteraction == .maskPick }
        set { canvasInteraction = newValue ? .maskPick : (canvasInteraction == .maskPick ? .none : canvasInteraction) }
    }
    public var directCanvasScrubMode: Bool {
        get { canvasInteraction == .directScrub }
        set { canvasInteraction = newValue ? .directScrub : (canvasInteraction == .directScrub ? .none : canvasInteraction) }
    }
    /// Quick-adjust chip the canvas vertical scrub gesture is currently bound to
    /// ("exposure", "contrast", "shadows", "highlights", "saturation").
    public var activeSpeedKey: String? = nil

    /// Global Workspace UI State (shared by Develop / Canvas / Cull)
    public var showCommandPalette: Bool = false
    public var showExportDrawer: Bool = false
    public var canvasSurround: CanvasSurround = .neutralGray
    public var showFilmstrip: Bool = false
    public var isSoloCanvas: Bool = false
    /// `"light"` | `"color"` | `"masks"` | `"all"`
    public var activeDevelopTab: String = "light"
    public var requestedExpandedOp: String? = nil
    public var autoGradeImpact: Double = 1.0

    /// Capture One-style Speed Edit HUD (hold key + drag / scroll)
    public var speedEditKey: String? = nil
    public var speedEditLabel: String = ""
    public var speedEditFormattedValue: String = ""
    /// 0...1 position of the live Speed Edit value, drawn by the floating HUD bar.
    public var speedEditNormalized: Double = 0.5

    public var zoomScale: CGFloat = 1.0
    public var panOffset: CGSize = .zero
    public var canvasViewportSize: CGSize = .zero

    /// Image Info & Telemetry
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

    /// Folder / Culling
    public var photos: [CullPhotoItem] = []
    public var cullFilter: String = "all" // "all" | "pick" | "review" | "reject"
    public var selectedPhotoIDs: Set<URL> = []

    /// Undo / Redo Stack
    public var undoStack: [[PipeOpInstance]] = []
    public var redoStack: [[PipeOpInstance]] = []

    /// Studio Kernel mirror (single source of truth for history, branches and the AI Edit Ledger).
    /// The kernel owns the data; these are read-only projections refreshed after every RPC.
    @ObservationIgnored public private(set) var studio: StudioKernelClient?
    /// WHY: P24-D1 — the Survey Mode decisional refresh gate must be stored state, and Swift
    /// WHY: extensions cannot add stored properties, so it lives beside the kernel mirror.
    @ObservationIgnored public internal(set) var surveyDecisionalGate = SurveyDecisionalRefreshGate()
    public internal(set) var activeDocId: String?
    public internal(set) var activeBranch: String = ""
    public internal(set) var headCommit: String = ""
    public internal(set) var branches: [StudioBranch] = []
    public internal(set) var ledgerEntries: [StudioLedgerEntry] = []
    public internal(set) var ledgerVerified: Bool = false
    public internal(set) var ledgerVerification: StudioLedgerVerification?
    /// `op#instance` keys of modules the kernel's declarative vocabulary cannot express
    /// (masked / opaque / extended-catalogue ops). They render and save via the engine and
    /// are carried across branch checkouts, but are not part of kernel commits.
    public internal(set) var studioUnsyncedOps: [String] = []
    public internal(set) var studioError: String?
    /// Recoverable launch-time failures (missing module catalogue, unavailable kernel) shown once
    /// in the app UI; launch continues with only the affected feature disabled.
    public internal(set) var startupIssues: [String] = []
    /// Explicit Studio Kernel commit pipeline phase — set by `commitToKernel`, never guessed.
    public internal(set) var studioCommitPhase: StudioCommitPhase = .idle

    /// Internal coordination
    var isCoalescingEdit: Bool = false
    @ObservationIgnored var pendingKernelCommit: Bool = false
    /// Parallel to `undoStack` / `redoStack`: did this edit step produce a kernel commit?
    @ObservationIgnored var undoKernelFlags: [Bool] = []
    @ObservationIgnored var redoKernelFlags: [Bool] = []
    /// Canonical JSON of the op list last committed to (or adopted from) the kernel.
    @ObservationIgnored var lastKernelOpsKey: String?
    private var coalescedSnapshot: [PipeOpInstance]?
    /// Background folder probe group; cancelled on folder switch so old groups stop enqueueing.
    @ObservationIgnored var folderProbeTask: Task<Void, Never>?
    var folderLoadGeneration: UInt64 = 0
    var toastDismissTask: Task<Void, Never>?
    var liveServerStarted: Bool = false
    private static let maxUndoDepth = 120
    static let supportedExtensions: Set<String> = [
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

        // WHY: launch must not trap — every recoverable failure is collected and shown in the UI.
        var issues: [String] = []
        if let catalogError = ModuleCatalog.startupError {
            issues.append("Module catalogue unavailable: \(catalogError.description)")
        }
        var kernelClient: StudioKernelClient?
        var kernelFailure: String?
        do {
            kernelClient = try StudioKernelClient()
        } catch {
            let detail = (error as? StudioKernelError)?.description ?? error.localizedDescription
            kernelFailure = detail
            issues.append("Studio Kernel unavailable: \(detail)")
        }
        self.studio = kernelClient
        if let kernelFailure {
            self.studioError = "Studio Kernel unavailable (\(kernelFailure)): history, branches and the AI Edit Ledger are disabled"
        }
        self.startupIssues = issues
        applyDisplayOptions()
    }

    public func shutdown() {
        // WHY: a document torn down mid-gesture must release its gate holders, or decisional
        // WHY: inference would stay paused for the rest of the process lifetime.
        resetInteractiveScrubbing()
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

    /// MARK: - Interactive Scrub Gate (P22-C)

    /// Holder tokens for the interactive scrub gate, one per live gesture source. Canvas holders are
    /// qualified per view (see `EDRCanvasNSView`) so dismantling one canvas never releases another's.
    public static let sliderScrubHolder = "panel-slider"
    public static let canvasScrubHolder = "canvas-direct-scrub"
    public static let speedEditScrubHolder = "canvas-speed-edit"
    public static let shootImpactScrubHolder = "shoot-impact-slider"
    /// Per-overlay holder for `CropStraightenOverlay`'s straighten slider and crop drags.
    public static let cropStraightenScrubHolder = "canvas-crop-straighten"

    /// Named-holder gate for this document (see `SurveyScrubGate`), observed by the canvas bridge.
    public private(set) var scrubGate = SurveyScrubGate()
    /// True while any live gesture holds the gate and decisional inference must stay paused.
    public var isInteractiveScrubbing: Bool { scrubGate.isActive }

    private let scrubGateTag = UUID().uuidString
    /// WHY: `bt_set_interactive_scrubbing` is process-global while holders are per document, so the
    /// WHY: gate truth is the union of every document's holders, qualified by a per-document tag:
    /// WHY: one document's release can never resume MLX under another document's live gesture.
    private static var activeScrubGateKeys: Set<String> = []

    private func scrubGateKey(_ holder: String) -> String { "\(scrubGateTag)/\(holder)" }

    /// Pause background decisional inference for one named gesture holder (idempotent).
    public func beginInteractiveScrubbing(_ holder: String) {
        guard scrubGate.begin(holder) else { return }
        Self.activeScrubGateKeys.insert(scrubGateKey(holder))
        Self.setInteractiveScrubbing(true)
    }

    /// Release one named holder; inference resumes only when no document holds a live holder.
    public func endInteractiveScrubbing(_ holder: String) {
        guard scrubGate.holders.contains(holder) else { return }
        _ = scrubGate.end(holder)
        Self.activeScrubGateKeys.remove(scrubGateKey(holder))
        Self.setInteractiveScrubbing(!Self.activeScrubGateKeys.isEmpty)
    }

    /// WHY: teardown, cancellation and view-disappear paths land here, so a cancelled gesture can
    /// WHY: never leave the gate stuck active and decisional MLX work permanently paused.
    public func resetInteractiveScrubbing() {
        guard scrubGate.isActive else { return }
        for holder in scrubGate.holders {
            Self.activeScrubGateKeys.remove(scrubGateKey(holder))
        }
        _ = scrubGate.reset()
        Self.setInteractiveScrubbing(!Self.activeScrubGateKeys.isEmpty)
    }

    /// MARK: - Computed Helpers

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

    /// MARK: - Default Pipeline

    static func defaultOps() -> [PipeOpInstance] {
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

    /// MARK: - Undo / Redo Coalescing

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
        // WHY: one gesture = one Studio Kernel commit.
        if changed {
            commitToKernel(message: "Desktop edit")
        } else {
            pendingKernelCommit = false
        }
    }

    func recordUndoSnapshotIfNeeded() {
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
        // WHY: the restored op list is no longer the curated style's shape, so the applied slug must
        // WHY: not be trusted to describe it any more.
        appliedCuratedStyleSlug = ""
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
        // WHY: a redone op list is not guaranteed to be the curated style's shape either.
        appliedCuratedStyleSlug = ""
        pendingKernelCommit = false
        pushToEngine()
        if hadCommit { stepKernel(undo: false) }
    }

    /// MARK: - Op Lookup & Accessors

    func findOpIndex(_ op: String, instance: Int) -> Int? {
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

    static func makeAiMask(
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

    func nextExposureInstance() -> Int {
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
        canvasInteraction = active ? .crop : .none
        if active {
            // WHY: the crop op must exist with full-frame defaults when entering the crop tool.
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
}
