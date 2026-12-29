import Foundation
import Metal

// MARK: - Studio Kernel Client
//
// Thin, typed Swift 6 wrapper over the Studio Kernel C ABI (`studio/studio_capi.h`).
// The kernel owns documents, branches, commits, the hash-chained AI Edit Ledger,
// the `.btgrade` boundary and the shared decoded-RAW cache; this file owns NO state of
// its own beyond the opaque kernel handle. The Desktop app and `blazingtable
// agent` / `blazingtable render` therefore all observe the same history.

// MARK: Errors

/// A Studio Kernel JSON-RPC error. Branch on `type` (`error.data.type`), never on `message`.
public struct StudioKernelError: Error, Sendable, Equatable, CustomStringConvertible {
    public let code: Int
    public let type: String
    public let message: String
    public let hints: [String]

    public init(code: Int, type: String, message: String, hints: [String] = []) {
        self.code = code
        self.type = type
        self.message = message
        self.hints = hints
    }

    /// `grade.apply` / `grade.import` lost the compare-and-swap: someone else moved the head.
    public var isRevisionConflict: Bool { type == "REVISION_CONFLICT" }
    /// The op or one of its params is not part of the kernel's declarative vocabulary.
    public var isUnsupportedOp: Bool { type == "UNKNOWN_METHOD" || type == "UNKNOWN_FIELD" }
    /// P23-C — the decision model bundle or its MLX runtime is absent (`[MODEL_NOT_INSTALLED]`).
    /// There is no fallback: the caller surfaces the install command instead of pretending to decide.
    public var isModelNotInstalled: Bool { type == "MODEL_NOT_INSTALLED" }
    /// P24-D1 — `shoot.cull` puts the typed DECISION_PAUSED token in the message while the
    /// envelope type stays RENDER_FAILED, so the pause is matched on the token, never on type alone.
    public var isDecisionPaused: Bool {
        type == "DECISION_PAUSED" || message.contains("DECISION_PAUSED") || message.contains("[DECISION_PAUSED]")
    }

    public var description: String { "\(type): \(message)" }

    static func transport(_ message: String) -> StudioKernelError {
        StudioKernelError(code: -32603, type: "INTERNAL", message: message)
    }
}

// MARK: Typed Models

public struct StudioActor: Sendable, Equatable {
    /// `human` | `agent` | `system`
    public var kind: String
    public var id: String
    public var model: String

    public init(kind: String, id: String = "", model: String = "") {
        self.kind = kind
        self.id = id
        self.model = model
    }

    public static let desktopUser = StudioActor(kind: "human", id: "desktop")
    public static func system(_ id: String) -> StudioActor { StudioActor(kind: "system", id: id) }

    public var isAgent: Bool { kind == "agent" }

    var json: [String: Any] { ["kind": kind, "id": id, "model": model] }

    init(json: [String: JSONVal]?) {
        self.kind = json?["kind"]?.stringValue ?? "human"
        self.id = json?["id"]?.stringValue ?? ""
        self.model = json?["model"]?.stringValue ?? ""
    }
}

public struct StudioBranch: Sendable, Equatable, Identifiable {
    public var name: String
    /// Head commit hash; empty for an unborn branch.
    public var head: String
    public var isCurrent: Bool
    public var id: String { name }

    public init(name: String, head: String, isCurrent: Bool) {
        self.name = name
        self.head = head
        self.isCurrent = isCurrent
    }
}

/// An open document as reported by `doc.open`.
public struct StudioDocInfo: Sendable, Equatable {
    public var doc: String
    public var sourceHash: String
    public var width: Int
    public var height: Int
    public var isRgbInput: Bool
    public var decodeCount: Int
    public var headBranch: String
    public var headCommit: String
    public var branches: [StudioBranch]
}

/// A commit: either the result of `grade.apply` / `grade.import`, or the body of `doc.get`.
public struct StudioCommit: Sendable, Equatable, Identifiable {
    public var commit: String
    public var graphHash: String
    public var branch: String
    public var parents: [String]
    public var actor: StudioActor
    public var message: String
    public var timestamp: String
    public var changedOps: [String]
    public var opCount: Int
    /// The declarative edit-spec op list (present for `doc.get`).
    public var ops: [JSONVal]
    public var warnings: [String]
    public var id: String { commit }
}

public struct StudioLedgerEntry: Sendable, Equatable, Identifiable {
    public var seq: Int
    public var entryHash: String
    public var prevEntryHash: String
    public var commit: String
    public var parentCommit: String
    public var branch: String
    public var actor: StudioActor
    public var message: String
    public var changedOps: [String]
    public var renderKey: String
    public var timestamp: String
    public var prompt: String?
    public var id: Int { seq }

    /// `user` for a human, `agent · <model>` for an AI actor, the id for system actors.
    public var actorLabel: String {
        switch actor.kind {
        case "agent": return actor.model.isEmpty ? "agent" : "agent · \(actor.model)"
        case "human": return "user"
        default: return actor.id.isEmpty ? actor.kind : actor.id
        }
    }
}

public struct StudioLedgerVerification: Sendable, Equatable {
    public var verified: Bool
    public var entries: Int
    public var tampered: Bool
    public var firstBadSeq: Int
    public var error: String
}

/// `doc.diff` result: which ops differ between two refs.
public struct StudioDiffEntry: Sendable, Equatable {
    public var from: String
    public var to: String
    public var identical: Bool
    public var changedOps: [String]
}

public struct StudioValidation: Sendable, Equatable {
    public var valid: Bool
    public var loweringError: String
    public var gradeLossless: Bool
    public var unrepresentableConstructs: [String]
    public var opCount: Int
}

public struct StudioGradeImportResult: Sendable, Equatable {
    public var branch: String
    public var commit: String
    public var opCount: Int
    public var warnings: [String]
}

public struct StudioGradeExportResult: Sendable, Equatable {
    public var commit: String
    public var path: String
    public var sha256: String
    public var lossless: Bool
    public var warnings: [String]
}

/// Display-only viewport options (never persisted, never hashed into a grade or an export).
public struct StudioViewOptions: Sendable, Equatable {
    public var edr: Bool
    public var zebras: Bool
    public var softProof: Bool
    /// 0=sRGB 1=DisplayP3 2=AdobeRGB 3=Rec2020
    public var softProofColorSpace: Int32
    public var zoom: Float
    // P18 Track C — out-of-gamut warning overlay + custom ColorSync .icc profile
    public var gamutWarning: Bool
    public var softProofICCProfilePath: String?

    public init(edr: Bool = true, zebras: Bool = false, softProof: Bool = false,
                softProofColorSpace: Int32 = 1, zoom: Float = 1.0,
                gamutWarning: Bool = false, softProofICCProfilePath: String? = nil) {
        self.edr = edr
        self.zebras = zebras
        self.softProof = softProof
        self.softProofColorSpace = softProofColorSpace
        self.zoom = zoom
        self.gamutWarning = gamutWarning
        self.softProofICCProfilePath = softProofICCProfilePath
    }

    /// Builds the C view-options struct, keeping the optional ICC path alive for the
    /// duration of `body` so the pointer is never dangling.
    fileprivate func withCValue<R>(_ body: (inout bt_studio_view_opts_c) -> R) -> R {
        var opts = bt_studio_view_opts_c(edr: edr, zebras: zebras, soft_proof: softProof,
                                         soft_proof_color_space: softProofColorSpace, zoom: zoom,
                                         gamut_warning: gamutWarning, soft_proof_icc_path: nil)
        guard let path = softProofICCProfilePath, !path.isEmpty else { return body(&opts) }
        return path.withCString { cpath in
            opts.soft_proof_icc_path = cpath
            return body(&opts)
        }
    }
}

/// P18 Track C — live GPU pro scope metrics of the most recent drawable render.
public struct StudioScopeMetrics: Sendable, Equatable {
    public var vectorscopeSkinLinePct: Float
    public var vectorscopeMeanHueDeg: Float
    public var vectorscopeMeanChroma: Float
    public var gamutOutOfGamutPixels: UInt32
    public var gamutTotalPixels: UInt32
    public var gamutOutOfGamutPct: Float
    public var lumaMin: Float
    public var lumaP50: Float
    public var lumaMax: Float
}

public struct StudioRenderStats: Sendable, Equatable {
    public var gpuMs: Double
    public var wallMs: Double
    public var aneMs: Double
    public var dispatches: Int
    public var fusedOps: Int
    public var outWidth: Int
    public var outHeight: Int
    public var nanCount: Int
    public var infCount: Int
    public var usedAne: Bool
    public var usedFusion: Bool

    fileprivate init(_ s: bt_studio_stats_c) {
        gpuMs = s.gpu_ms
        wallMs = s.wall_ms
        aneMs = s.ane_ms
        dispatches = Int(s.dispatches)
        fusedOps = Int(s.fused_ops)
        outWidth = Int(s.out_width)
        outHeight = Int(s.out_height)
        nanCount = Int(s.nan_count)
        infCount = Int(s.inf_count)
        usedAne = s.used_ane
        usedFusion = s.used_fusion
    }
}

/// P22-A — residency snapshot of the process-wide `hs-decide-1-flash` resident helper.
/// `bt_studio_decisional_status` is a cheap read: it never starts the helper and never waits on MLX.
public struct StudioDecisionalStatus: Sendable, Equatable {
    public var running: Bool
    public var resident: Bool
    public var pausedForScrub: Bool
    public var modelId: String
    public var coldStartMs: Double
    public var warmInferCount: UInt64

    public init(running: Bool, resident: Bool, pausedForScrub: Bool, modelId: String,
                coldStartMs: Double, warmInferCount: UInt64) {
        self.running = running
        self.resident = resident
        self.pausedForScrub = pausedForScrub
        self.modelId = modelId
        self.coldStartMs = coldStartMs
        self.warmInferCount = warmInferCount
    }
}

// MARK: - Client

public final class StudioKernelClient: @unchecked Sendable {
    // The kernel serialises every entry point behind its own mutex, so the opaque
    // handle may be shared across threads; it is immutable for the client's lifetime.
    private let handle: OpaquePointer
    private let requestLock = NSLock()
    private var nextRequestID: Int = 1

    public let storeDirectory: String

    /// Creates a kernel. `storeDirectory` defaults to the per-user Application Support store.
    /// Throws a typed `StudioKernelError` when the store directory cannot be created or the kernel
    /// cannot start, so a missing store is surfaced instead of silently running without one.
    public init(metallibPath: String? = nil, storeDirectory: String? = nil) throws {
        let store = storeDirectory ?? Self.defaultStoreDirectory()
        do {
            try FileManager.default.createDirectory(atPath: store, withIntermediateDirectories: true)
        } catch {
            throw StudioKernelError(
                code: 42210, type: "STORE_UNAVAILABLE",
                message: "Studio store directory '\(store)' could not be created: \(error.localizedDescription)"
            )
        }
        let created: OpaquePointer? = store.withCString { storeC in
            if let metallibPath {
                return metallibPath.withCString { bt_studio_create($0, storeC) }
            }
            return bt_studio_create(nil, storeC)
        }
        guard let created else {
            throw StudioKernelError(
                code: 42211, type: "KERNEL_UNAVAILABLE",
                message: "Studio Kernel could not be created on store '\(store)'"
            )
        }
        self.handle = created
        self.storeDirectory = store
    }

    deinit { bt_studio_destroy(handle) }

    public static func defaultStoreDirectory() -> String {
        let base = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask).first
            ?? URL(fileURLWithPath: NSTemporaryDirectory())
        return base.appendingPathComponent("Blazingtable", isDirectory: true)
            .appendingPathComponent("studio-store", isDirectory: true).path
    }

    /// Stable, filesystem-safe document id for a source path (the kernel uses it as a store dir name).
    public static func docID(for path: String) -> String {
        var hash: UInt64 = 0xcbf29ce484222325
        for byte in path.utf8 {
            hash ^= UInt64(byte)
            hash = hash &* 0x100000001b3
        }
        return "d-" + String(hash, radix: 16)
    }

    // MARK: Metal

    /// The kernel's own MTLDevice, so the MTKView renders on the exact device the kernel uses.
    public var metalDevice: MTLDevice? {
        guard let raw = bt_studio_get_mtl_device(handle) else { return nil }
        return Unmanaged<AnyObject>.fromOpaque(raw).takeUnretainedValue() as? MTLDevice
    }

    @discardableResult
    public func renderToTexture(doc: String, ref: String = "HEAD", texture: MTLTexture,
                                view: StudioViewOptions = StudioViewOptions()) throws -> StudioRenderStats {
        var stats = bt_studio_stats_c()
        var err = [CChar](repeating: 0, count: 512)
        let tex = Unmanaged.passUnretained(texture as AnyObject).toOpaque()
        let ok = view.withCValue { opts -> Bool in
            bt_studio_render_to_texture(handle, doc, ref, tex, &opts, &stats, &err, Int32(err.count))
        }
        guard ok else { throw StudioKernelError(code: 42204, type: "RENDER_FAILED", message: Self.decode(err)) }
        return StudioRenderStats(stats)
    }

    /// Camera-normal baseline (hold-to-compare / split wipe). Display-only: never touches the grade.
    @discardableResult
    public func renderOriginalToTexture(doc: String, texture: MTLTexture,
                                        view: StudioViewOptions = StudioViewOptions()) throws -> StudioRenderStats {
        var stats = bt_studio_stats_c()
        var err = [CChar](repeating: 0, count: 512)
        let tex = Unmanaged.passUnretained(texture as AnyObject).toOpaque()
        let ok = view.withCValue { opts -> Bool in
            bt_studio_render_original_to_texture(handle, doc, tex, &opts, &stats, &err, Int32(err.count))
        }
        guard ok else { throw StudioKernelError(code: 42204, type: "RENDER_FAILED", message: Self.decode(err)) }
        return StudioRenderStats(stats)
    }

    /// 1024-bin histogram of the most recent drawable render, or `nil` before the first render.
    public func scopesHistogram() -> [UInt32]? {
        var bins = [UInt32](repeating: 0, count: 1024)
        let ok = bins.withUnsafeMutableBufferPointer { buf -> Bool in
            guard let base = buf.baseAddress else { return false }
            return bt_studio_get_scopes_histogram(handle, base)
        }
        return ok ? bins : nil
    }

    /// P18 Track C — zero-copy borrowed live GPU scope texture (0=vectorscope,
    /// 1=waveform, 2=parade) on the kernel's own MTLDevice. Valid until the next render.
    public func scopeTexture(kind: Int32) -> MTLTexture? {
        guard let raw = bt_studio_get_scope_texture(handle, kind) else { return nil }
        return Unmanaged<MTLTexture>.fromOpaque(raw).takeUnretainedValue()
    }

    /// P18 Track C — GPU-accumulated scope metrics of the most recent drawable render.
    public func scopeMetrics() -> StudioScopeMetrics? {
        var m = bt_studio_scope_metrics_c()
        guard bt_studio_get_scope_metrics(handle, &m), m.valid else { return nil }
        return StudioScopeMetrics(
            vectorscopeSkinLinePct: m.vectorscope_skin_line_pct,
            vectorscopeMeanHueDeg: m.vectorscope_mean_hue_deg,
            vectorscopeMeanChroma: m.vectorscope_mean_chroma,
            gamutOutOfGamutPixels: m.gamut_out_of_gamut_pixels,
            gamutTotalPixels: m.gamut_total_pixels,
            gamutOutOfGamutPct: m.gamut_out_of_gamut_pct,
            lumaMin: m.luma_min,
            lumaP50: m.luma_p50,
            lumaMax: m.luma_max
        )
    }

    public var decodeCount: UInt64 { bt_studio_decode_count(handle) }

    /// MARK: - Decisional Residency (P22-A / P23-C)

    /// The ONE honest install command surfaced while the `hs-decide-1-flash` bundle is absent.
    public static let decisionalInstallCommand = "blazingtable models install --model hs-decide-1-flash"

    /// True when a kernel message reports the absent model bundle or MLX runtime.
    static func isModelNotInstalled(_ message: String) -> Bool {
        message.contains("[MODEL_NOT_INSTALLED]")
    }

    /// Cheap residency poll of the process-wide `hs-decide-1-flash` helper: never starts it and never
    /// blocks on MLX, so the 120 Hz UI thread can call it freely. `nil` when the kernel is not ready.
    public func decisionalStatus() -> StudioDecisionalStatus? {
        var raw = bt_studio_decisional_status_c()
        guard bt_studio_decisional_status(handle, &raw), raw.valid else { return nil }
        return StudioDecisionalStatus(
            running: raw.running,
            resident: raw.resident,
            pausedForScrub: raw.paused_for_scrub,
            modelId: Self.decodeFixedBuffer(raw.model_id),
            coldStartMs: raw.cold_start_ms,
            warmInferCount: raw.warm_infer_count
        )
    }

    /// Starts the resident helper and loads the MX weights. Blocking (cold start): call it from a
    /// background task, never from the main thread. Throws a typed `MODEL_NOT_INSTALLED` error when
    /// the bundle or the MLX runtime is absent — there is no text heuristic or banned-model fallback.
    public func decisionalWarm() throws {
        var err = [CChar](repeating: 0, count: 512)
        guard bt_studio_decisional_warm(handle, &err, Int32(err.count)) else {
            let message = Self.decode(err)
            let missing = Self.isModelNotInstalled(message)
            throw StudioKernelError(
                code: 42212,
                type: missing ? "MODEL_NOT_INSTALLED" : "DECISIONAL_WARM_FAILED",
                message: message.isEmpty
                    ? "[MODEL_NOT_INSTALLED] hs-decide-1-flash runtime unavailable"
                    : message,
                hints: missing ? [Self.decisionalInstallCommand] : []
            )
        }
    }

    /// Releases the resident MX weights while keeping the helper process alive (the next infer
    /// reloads). WHY: the request is an IPC round trip with a bounded timeout, so it belongs off the
    /// main thread and is never awaited on an exit path that must stay responsive.
    public func decisionalEvict() throws {
        var err = [CChar](repeating: 0, count: 512)
        guard bt_studio_decisional_evict(handle, &err, Int32(err.count)) else {
            throw StudioKernelError(code: 42213, type: "DECISIONAL_EVICT_FAILED",
                                    message: Self.decode(err))
        }
    }

    /// Cooperative render-pause gate for `hs-decide-1-flash`: inference waits while scrubbing is
    /// active. Returns false only when the kernel is not ready.
    @discardableResult
    public func setDecisionalScrubbing(_ active: Bool) -> Bool {
        bt_studio_decisional_set_scrubbing(handle, active)
    }

    // MARK: Raw RPC

    /// Executes one JSON-RPC call and returns the unwrapped `result` object.
    @discardableResult
    public func rpc(_ method: String, _ params: [String: Any] = [:]) throws -> [String: JSONVal] {
        requestLock.lock()
        let id = nextRequestID
        nextRequestID += 1
        requestLock.unlock()

        let request: [String: Any] = ["jsonrpc": "2.0", "id": id, "method": method, "params": params]
        guard JSONSerialization.isValidJSONObject(request),
              let data = try? JSONSerialization.data(withJSONObject: request),
              let text = String(data: data, encoding: .utf8) else {
            throw StudioKernelError(code: -32602, type: "INVALID_PARAM", message: "request is not valid JSON")
        }
        guard let cResp = bt_studio_rpc(handle, text) else {
            throw StudioKernelError.transport("kernel returned no response for \(method)")
        }
        defer { bt_studio_free_string(cResp) }
        guard let root = JSONVal.parseJSON(String(cString: cResp))?.objectValue else {
            throw StudioKernelError.transport("kernel returned malformed JSON for \(method)")
        }
        if let e = root["error"]?.objectValue {
            let data = e["data"]?.objectValue
            throw StudioKernelError(
                code: e["code"]?.intValue ?? -32603,
                type: data?["type"]?.stringValue ?? "INTERNAL",
                message: e["message"]?.stringValue ?? "unknown kernel error",
                hints: data?["hints"]?.arrayValue?.compactMap(\.stringValue) ?? []
            )
        }
        return root["result"]?.objectValue ?? [:]
    }

    /// P24-D1 — read-only shoot.cull round trip returning the raw cull-report envelope.
    /// WHY: the scan never writes a sidecar or rating next to a source RAW, so Survey Mode may
    /// call it on the live shoot directory without touching the read-only originals.
    @discardableResult
    public func shootCull(path: String, decisional: Bool = true) throws -> [String: JSONVal] {
        try rpc("shoot.cull", ["path": path, "decisional": decisional])
    }

    // MARK: Documents & Branches

    public func openDocument(doc: String, path: String) throws -> StudioDocInfo {
        let r = try rpc("doc.open", ["doc": doc, "path": path])
        return Self.parseDocInfo(r, fallbackDoc: doc)
    }

    public func listBranches(doc: String) throws -> (current: String, branches: [StudioBranch]) {
        let r = try rpc("branch.list", ["doc": doc])
        let current = r["head"]?.stringValue ?? ""
        return (current, Self.parseBranches(r["branches"], current: current))
    }

    @discardableResult
    public func createBranch(doc: String, name: String, from: String? = nil) throws -> StudioBranch {
        var p: [String: Any] = ["doc": doc, "name": name]
        if let from { p["from"] = from }
        let r = try rpc("branch.create", p)
        return StudioBranch(name: r["branch"]?.stringValue ?? name, head: r["head"]?.stringValue ?? "", isCurrent: false)
    }

    @discardableResult
    public func checkoutBranch(doc: String, name: String) throws -> StudioBranch {
        let r = try rpc("branch.checkout", ["doc": doc, "name": name])
        return StudioBranch(name: r["branch"]?.stringValue ?? name, head: r["head"]?.stringValue ?? "", isCurrent: true)
    }

    public func deleteBranch(doc: String, name: String) throws {
        try rpc("branch.delete", ["doc": doc, "name": name])
    }

    // MARK: Grades

    /// Reads a commit (`ref` = branch, 64-hex commit, `HEAD`).
    public func getCommit(doc: String, ref: String? = nil) throws -> StudioCommit {
        var p: [String: Any] = ["doc": doc]
        if let ref { p["commit"] = ref }
        let r = try rpc("doc.get", p)
        let graph = r["graph"]?.objectValue
        return StudioCommit(
            commit: r["commit"]?.stringValue ?? "",
            graphHash: graph?["graph_hash"]?.stringValue ?? "",
            branch: "",
            parents: r["parents"]?.arrayValue?.compactMap(\.stringValue) ?? [],
            actor: StudioActor(json: r["actor"]?.objectValue),
            message: r["message"]?.stringValue ?? "",
            timestamp: r["timestamp"]?.stringValue ?? "",
            changedOps: [],
            opCount: graph?["op_count"]?.intValue ?? 0,
            ops: graph?["ops"]?.arrayValue ?? [],
            warnings: []
        )
    }

    /// Commits the COMPLETE declarative op list with `expect_head` compare-and-swap.
    /// Pass `expectHead: "*"` only to force (dangerous).
    @discardableResult
    public func applyGrade(doc: String, branch: String? = nil, expectHead: String, ops: [JSONVal],
                           actor: StudioActor = .desktopUser, message: String = "grade.apply",
                           prompt: String? = nil) throws -> StudioCommit {
        var p: [String: Any] = [
            "doc": doc,
            "expect_head": expectHead,
            "ops": ops.map { $0.toFoundationObject() },
            "actor": actor.json,
            "message": message
        ]
        if let branch { p["branch"] = branch }
        if let prompt { p["prompt"] = prompt }
        let r = try rpc("grade.apply", p)
        return StudioCommit(
            commit: r["commit"]?.stringValue ?? "",
            graphHash: r["graph_hash"]?.stringValue ?? "",
            branch: r["branch"]?.stringValue ?? (branch ?? ""),
            parents: (r["prev_commit"]?.stringValue).map { $0.isEmpty ? [] : [$0] } ?? [],
            actor: r["actor"]?.objectValue.map { StudioActor(json: $0) } ?? actor,
            message: message,
            timestamp: "",
            changedOps: r["changed_ops"]?.arrayValue?.compactMap(\.stringValue) ?? [],
            opCount: r["op_count"]?.intValue ?? ops.count,
            ops: [],
            warnings: []
        )
    }

    public func validate(doc: String, ops: [JSONVal]? = nil, ref: String? = nil) throws -> StudioValidation {
        var p: [String: Any] = ["doc": doc]
        if let ops { p["ops"] = ops.map { $0.toFoundationObject() } }
        if let ref { p["commit"] = ref }
        let r = try rpc("grade.validate", p)
        return StudioValidation(
            valid: r["valid"]?.boolValue ?? false,
            loweringError: r["lowering_error"]?.stringValue ?? "",
            gradeLossless: r["grade_lossless"]?.boolValue ?? false,
            unrepresentableConstructs: r["unrepresentable_constructs"]?.arrayValue?.compactMap(\.stringValue) ?? [],
            opCount: r["op_count"]?.intValue ?? 0
        )
    }

    /// Steps the branch head back one reflog entry; returns the new head commit.
    @discardableResult
    public func undo(doc: String, branch: String? = nil) throws -> String {
        try step("grade.undo", doc: doc, branch: branch)
    }

    @discardableResult
    public func redo(doc: String, branch: String? = nil) throws -> String {
        try step("grade.redo", doc: doc, branch: branch)
    }

    private func step(_ method: String, doc: String, branch: String?) throws -> String {
        var p: [String: Any] = ["doc": doc]
        if let branch { p["branch"] = branch }
        return try rpc(method, p)["commit"]?.stringValue ?? ""
    }

    public func diff(doc: String, from: String, to: String) throws -> StudioDiffEntry {
        let r = try rpc("doc.diff", ["doc": doc, "from": from, "to": to])
        return StudioDiffEntry(
            from: r["from"]?.stringValue ?? from,
            to: r["to"]?.stringValue ?? to,
            identical: r["identical"]?.boolValue ?? false,
            changedOps: r["changed_ops"]?.arrayValue?.compactMap(\.stringValue) ?? []
        )
    }

    // MARK: AI Edit Ledger

    /// Newest first.
    public func ledger(doc: String, limit: Int = 200) throws -> [StudioLedgerEntry] {
        let r = try rpc("ledger.list", ["doc": doc, "limit": limit])
        return (r["entries"]?.arrayValue ?? []).compactMap { entry in
            guard let e = entry.objectValue else { return nil }
            return StudioLedgerEntry(
                seq: e["seq"]?.intValue ?? 0,
                entryHash: e["entry_hash"]?.stringValue ?? "",
                prevEntryHash: e["prev_entry_hash"]?.stringValue ?? "",
                commit: e["commit"]?.stringValue ?? "",
                parentCommit: e["parent_commit"]?.stringValue ?? "",
                branch: e["branch"]?.stringValue ?? "",
                actor: StudioActor(json: e["actor"]?.objectValue),
                message: e["message"]?.stringValue ?? "",
                changedOps: e["changed_ops"]?.arrayValue?.compactMap(\.stringValue) ?? [],
                renderKey: e["render_key"]?.stringValue ?? "",
                timestamp: e["timestamp"]?.stringValue ?? "",
                prompt: e["prompt"]?.stringValue
            )
        }
    }

    public func verifyLedger(doc: String) throws -> StudioLedgerVerification {
        let r = try rpc("ledger.verify", ["doc": doc])
        return StudioLedgerVerification(
            verified: r["verified"]?.boolValue ?? false,
            entries: r["entries"]?.intValue ?? 0,
            tampered: r["tampered"]?.boolValue ?? false,
            firstBadSeq: r["first_bad_seq"]?.intValue ?? -1,
            error: r["error"]?.stringValue ?? ""
        )
    }

    // MARK: .btgrade Boundary

    @discardableResult
    public func importGrade(doc: String, path: String, branch: String? = nil,
                          actor: StudioActor = .system("grade.import"),
                          message: String = "grade.import") throws -> StudioGradeImportResult {
        var p: [String: Any] = ["doc": doc, "path": path, "actor": actor.json, "message": message]
        if let branch { p["branch"] = branch }
        let r = try rpc("grade.import", p)
        return StudioGradeImportResult(
            branch: r["branch"]?.stringValue ?? "",
            commit: r["commit"]?.stringValue ?? "",
            opCount: r["op_count"]?.intValue ?? 0,
            warnings: Self.parseWarnings(r["warnings"])
        )
    }

    @discardableResult
    public func exportGrade(doc: String, path: String?, ref: String? = nil,
                            allowLossy: Bool = false) throws -> StudioGradeExportResult {
        var p: [String: Any] = ["doc": doc, "allow_lossy": allowLossy]
        if let path { p["path"] = path }
        if let ref { p["commit"] = ref }
        let r = try rpc("grade.export", p)
        return StudioGradeExportResult(
            commit: r["commit"]?.stringValue ?? "",
            path: r["path"]?.stringValue ?? (path ?? ""),
            sha256: r["grade_sha256"]?.stringValue ?? "",
            lossless: r["lossless"]?.boolValue ?? false,
            warnings: Self.parseWarnings(r["warnings"])
        )
    }

    // MARK: Parsing Helpers

    private static func decode(_ buf: [CChar]) -> String {
        let end = buf.firstIndex(of: 0) ?? buf.count
        return String(decoding: buf[..<end].map { UInt8(bitPattern: $0) }, as: UTF8.self)
    }

    /// Decodes a fixed-size C char-array field (e.g. `model_id[64]`) into a Swift string.
    private static func decodeFixedBuffer<T>(_ buffer: T) -> String {
        withUnsafeBytes(of: buffer) { raw -> String in
            guard let base = raw.bindMemory(to: CChar.self).baseAddress else { return "" }
            return String(cString: base)
        }
    }

    private static func parseBranches(_ v: JSONVal?, current: String) -> [StudioBranch] {
        (v?.arrayValue ?? []).compactMap { item in
            if let name = item.stringValue {
                return StudioBranch(name: name, head: "", isCurrent: name == current)
            }
            guard let o = item.objectValue, let name = o["name"]?.stringValue else { return nil }
            return StudioBranch(name: name, head: o["head"]?.stringValue ?? "",
                                isCurrent: o["current"]?.boolValue ?? (name == current))
        }
    }

    private static func parseDocInfo(_ r: [String: JSONVal], fallbackDoc: String) -> StudioDocInfo {
        let head = r["head_branch"]?.stringValue ?? ""
        return StudioDocInfo(
            doc: r["doc"]?.stringValue ?? fallbackDoc,
            sourceHash: r["source_hash"]?.stringValue ?? "",
            width: r["width"]?.intValue ?? 0,
            height: r["height"]?.intValue ?? 0,
            isRgbInput: r["is_rgb_input"]?.boolValue ?? false,
            decodeCount: r["decode_count"]?.intValue ?? 0,
            headBranch: head,
            headCommit: r["head_commit"]?.stringValue ?? "",
            branches: parseBranches(r["branches"], current: head)
        )
    }

    private static func parseWarnings(_ v: JSONVal?) -> [String] {
        (v?.arrayValue ?? []).compactMap { w in
            guard let o = w.objectValue else { return w.stringValue }
            let op = o["operation"]?.stringValue ?? ""
            let msg = o["message"]?.stringValue ?? o["code"]?.stringValue ?? ""
            return op.isEmpty ? msg : "\(op): \(msg)"
        }
    }
}
