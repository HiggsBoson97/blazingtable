import Foundation
import Observation

/// MARK: - Studio Kernel Sync (single source of truth for history, branches & the AI Edit Ledger)
///
/// Division of labour: the per-image engine (`bt_*`) stays the live 16-bit EDR renderer for the
/// full 5.7 module catalogue; the Studio Kernel owns the *history* of every edit the
/// kernel's declarative vocabulary can express. Display options (EDR, zebras, soft-proof) are never
/// part of `ops`, so they can never reach a commit, a ledger entry or an export.

/// MARK: - Studio Kernel State Machine

/// Explicit phase of the Studio Kernel commit pipeline. `commitToKernel` records what actually
/// happened instead of pre-clearing the pending flag and hoping a blind retry is safe.
public enum StudioCommitPhase: Equatable, Sendable {
    /// Nothing in flight: the kernel already holds the live graph, or no document is open.
    case idle
    /// The kernel confirmed a commit at this head.
    case committed(String)
    /// A revision conflict was observed; the next attempt must use the head re-read below.
    case retryPending(String)
    /// The commit, its retry or its post-write refresh failed; `studioError` carries the reason.
    case failed(String)
}

/// Outcome of one `refreshStudioState()` pass. Each read reports its own success, so a failure is
/// surfaced instead of silently keeping a stale branch list or a stale "verified" verdict.
public struct StudioRefreshResult: Equatable, Sendable {
    public var branchesLoaded: Bool = false
    public var ledgerLoaded: Bool = false
    public var verificationLoaded: Bool = false
    /// Joined description of every read that failed; nil when all three reads succeeded.
    public var error: String?

    /// True only when every read in this pass succeeded.
    public var succeeded: Bool { error == nil && branchesLoaded && ledgerLoaded && verificationLoaded }
}

/// MARK: - Decisional Residency (P23-C)

/// Honest, UI-readable residency state of the process-wide `hs-decide-1-flash` resident helper.
/// There is no "pretend" case: a missing bundle is `.notInstalled` with the exact install command,
/// never a text heuristic and never a banned substitute model.
public enum DecisionalWarmState: Equatable, Sendable {
    /// Nothing has asked for the model yet.
    case idle
    /// The kernel is starting the resident helper and loading the MX weights off the main thread.
    case warming
    /// Running, resident and ready to infer.
    case warm
    /// Resident but held by the cooperative render-pause gate while the UI scrubs.
    case paused
    /// `[MODEL_NOT_INSTALLED]`: the model bundle or its MLX runtime is absent.
    case notInstalled
    /// Any other kernel failure; the message is the kernel's own description.
    case error(String)

    /// Short badge text for the shoot / survey chrome.
    public var badgeText: String {
        switch self {
        case .idle: return "decisional idle"
        case .warming: return "decisional warming"
        case .warm: return "decisional warm"
        case .paused: return "decisional paused"
        case .notInstalled: return "decisional not installed"
        case .error: return "decisional error"
        }
    }

    /// True only while the model can actually answer.
    public var isReady: Bool { self == .warm }
}

/// P23-C — process-wide residency coordinator for `hs-decide-1-flash`.
/// WHY: the Studio Kernel owns ONE resident helper per process (`DecisionalEngine::shared()`), so
/// WHY: residency is a process singleton and `PipeDocument` only projects it for the UI; a document
/// WHY: open/close can never start, reload or evict another document's weights.
@MainActor
@Observable
public final class DecisionalResidency {
    public static let shared = DecisionalResidency()

    public private(set) var state: DecisionalWarmState = .idle
    /// Exact install command shown while the model bundle is absent; nil in every other state.
    public private(set) var installHint: String?

    /// WHY: a cold start is one-shot work per session, so a second trigger must reuse it instead of
    /// WHY: racing a second `bt_studio_decisional_warm()` on the same helper.
    private var coldStartInFlight = false

    /// P24-2 — monotonic lifecycle token. Every `warm()` and `evict()` bumps it and every detached
    /// P24-2 — completion commits only while its token still matches, so a superseded cold start or
    /// P24-2 — eviction can never overwrite the state (or unload weights) a newer lifecycle owns.
    private var lifecycleGeneration: UInt64 = 0
    /// P24-2 — the latest detached lifecycle task, so `warm()` serializes behind an in-flight
    /// P24-2 — `evict()` instead of racing two IPC round trips on the one resident helper.
    private var pendingLifecycleTask: Task<Void, Never>?

    private init() {}

    /// Starts the resident helper and loads the weights OFF the main thread.
    /// WHY: the cold start blocks on MLX weight load, so it may never touch the 120 Hz render thread
    /// WHY: or app launch; the state flips to `.warming` first so the badge stays honest meanwhile.
    public func warm(using studio: StudioKernelClient) {
        guard !coldStartInFlight else { return }
        lifecycleGeneration &+= 1
        let generation = lifecycleGeneration
        coldStartInFlight = true
        installHint = nil
        state = .warming
        let previous = pendingLifecycleTask
        // WHY: a queued eviction from an earlier lifecycle must never unload after this warm starts.
        previous?.cancel()
        let task = Task.detached(priority: .utility) { [weak self] in
            // WHY: serialize behind any in-flight eviction/warm so two IPCs never race the helper.
            if let previous { await previous.value }
            guard let self else { return }
            guard await self.isCurrent(generation) else { return }
            do {
                if let status = studio.decisionalStatus(), status.resident {
                    await self.finishWarm(studio, generation)
                    return
                }
                try studio.decisionalWarm()
                await self.finishWarm(studio, generation)
            } catch {
                await self.finishFailure(error, generation)
            }
        }
        pendingLifecycleTask = task
    }

    /// Mirrors the cooperative render-pause gate onto the resident helper, keeping `.paused` honest.
    public func syncScrubbing(_ active: Bool, using studio: StudioKernelClient) {
        guard studio.setDecisionalScrubbing(active) else { return }
        switch state {
        case .warm where active: state = .paused
        case .paused where !active: state = .warm
        default: break
        }
    }

    /// Releases the resident MX weights without blocking the caller (helper process stays alive, so
    /// the next warm reloads instead of respawning). P24-2 — a cold start in flight is superseded
    /// instead of left racing an eviction on the same helper.
    public func evict(using studio: StudioKernelClient) {
        guard state == .warm || state == .paused || state == .warming else { return }
        lifecycleGeneration &+= 1
        coldStartInFlight = false
        state = .idle
        installHint = nil
        let previous = pendingLifecycleTask
        // WHY: a cold start of an earlier generation must not commit after this eviction.
        previous?.cancel()
        let task = Task.detached(priority: .utility) {
            // WHY: keep the two helper IPCs ordered so an eviction can never overtake a warm probe.
            if let previous { await previous.value }
            // WHY: a newer warm() superseded this eviction — keep the resident weights loaded.
            guard !Task.isCancelled else { return }
            _ = try? studio.decisionalEvict()
        }
        pendingLifecycleTask = task
    }

    /// True while `generation` still owns the lifecycle (no newer `warm()` or `evict()` superseded it).
    private func isCurrent(_ generation: UInt64) -> Bool { generation == lifecycleGeneration }

    private func finishWarm(_ studio: StudioKernelClient, _ generation: UInt64) {
        guard isCurrent(generation) else { return }
        coldStartInFlight = false
        installHint = nil
        // WHY: a helper held by the scrub gate is reported as `.paused`, never as ready to infer.
        let status = studio.decisionalStatus()
        state = status?.pausedForScrub == true ? .paused : .warm
    }

    private func finishFailure(_ error: Error, _ generation: UInt64) {
        guard isCurrent(generation) else { return }
        coldStartInFlight = false
        if let kernelError = error as? StudioKernelError, kernelError.isModelNotInstalled {
            // WHY: never fall back to a banned model or a text heuristic — surface the install hint.
            state = .notInstalled
            installHint = StudioKernelClient.decisionalInstallCommand
        } else {
            state = .error(Self.message(of: error))
            installHint = nil
        }
    }

    private static func message(of error: Error) -> String {
        (error as? StudioKernelError)?.description ?? error.localizedDescription
    }
}

@MainActor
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

    /// MARK: Open

    /// Opens the RAW in the Studio Kernel (`doc.open`) and aligns the branch history with the local stack:
    /// a `.btgrade` sidecar seeds an unborn branch via `grade.import`; otherwise an unborn branch gets a
    /// root commit; an existing history without a sidecar is adopted back into the editor.
    func openStudioDocument(for url: URL, sidecar: String?) {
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
                        // WHY: the sidecar holds modules the kernel cannot import; fall through to a root commit.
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

    /// MARK: Commit (CAS)

    /// Commits the kernel-representable subset of the live stack with `expect_head` CAS.
    /// A gesture that changed nothing the kernel can express writes no commit.
    func commitToKernel(message: String, actor: StudioActor = .desktopUser) {
        guard let studio, let docID = activeDocId else { return }
        let (specs, unsynced) = kernelPartition()
        studioUnsyncedOps = unsynced
        let key = Self.canonicalKey(specs)
        if key == lastKernelOpsKey {
            // WHY: confirmed — the kernel already holds exactly this graph, so nothing stays pending.
            pendingKernelCommit = false
            studioCommitPhase = .idle
            return
        }

        var toCommit = specs
        var conflictRetryUsed = false

        while true {
            do {
                let c = try studio.applyGrade(doc: docID, branch: activeBranch.isEmpty ? nil : activeBranch,
                                              expectHead: headCommit, ops: toCommit, actor: actor,
                                              message: message)
                headCommit = c.commit
                lastKernelOpsKey = Self.canonicalKey(toCommit)
                if toCommit.count != specs.count { lastKernelOpsKey = nil }
                if !undoKernelFlags.isEmpty { undoKernelFlags[undoKernelFlags.count - 1] = true }
                pendingKernelCommit = false
                studioCommitPhase = .committed(c.commit)
                // WHY: the refresh owns `studioError`; it clears it only when every read succeeded.
                _ = refreshStudioState()
                return
            } catch let e as StudioKernelError where e.isRevisionConflict && !conflictRetryUsed {
                // SAFETY: another actor moved the head; the history keeps their commit. Retry
                // SAFETY: once, and only on a head the kernel itself just confirmed.
                conflictRetryUsed = true
                let refresh = refreshStudioState()
                guard refresh.branchesLoaded, !headCommit.isEmpty else {
                    let msg = "Studio head moved and could not be re-read: \(refresh.error ?? e.description)"
                    studioError = msg
                    studioCommitPhase = .failed(msg)
                    return
                }
                studioCommitPhase = .retryPending(headCommit)
                showToast("Studio head moved by another actor, re-based edit on \(headCommit.prefix(8))")
            } catch let e as StudioKernelError where e.isUnsupportedOp && toCommit.count == specs.count {
                // WHY: keep every module the kernel accepts. Only an unsupported-op diagnostic
                // WHY: disqualifies a module; any other validation failure is a real error.
                var kept: [JSONVal] = []
                var droppedKeys: [String] = []
                for o in ops where Self.isKernelRepresentable(o) {
                    let spec = Self.kernelSpec(o)
                    do {
                        _ = try studio.validate(doc: docID, ops: [spec])
                        kept.append(spec)
                    } catch let v as StudioKernelError where v.isUnsupportedOp {
                        droppedKeys.append(Self.opKey(o))
                    } catch {
                        // WHY: dropping a module on a mis-read diagnostic would silently discard
                        // WHY: an edit the kernel may well accept; surface the failure instead.
                        let msg = Self.studioMessage(error)
                        studioError = msg
                        studioCommitPhase = .failed(msg)
                        return
                    }
                }
                if droppedKeys.isEmpty {
                    studioError = e.description
                    studioCommitPhase = .failed(e.description)
                    return
                }
                toCommit = kept
                studioUnsyncedOps = unsynced + droppedKeys
            } catch let e as StudioKernelError {
                studioError = e.description
                studioCommitPhase = .failed(e.description)
                return
            } catch {
                let msg = error.localizedDescription
                studioError = msg
                studioCommitPhase = .failed(msg)
                return
            }
        }
    }

    /// MARK: Undo / Redo

    func stepKernel(undo: Bool) {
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

    /// MARK: Branches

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
            // WHY: local undo steps belong to the previous branch's reflog.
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
    func adoptKernelOps(_ kernelOps: [JSONVal]) {
        let keep = Set(studioUnsyncedOps)
        let carried = ops.filter { !Self.isKernelRepresentable($0) || keep.contains(Self.opKey($0)) }
        var merged = parseOpInstances(kernelOps)
        let have = Set(merged.map(Self.opKey))
        merged.append(contentsOf: carried.filter { !have.contains(Self.opKey($0)) })
        ops = merged
    }

    /// MARK: Ledger & State

    /// Re-reads branches + the AI Edit Ledger (and its hash-chain verdict) from the kernel.
    /// Every read reports its own result: a failure sets `studioError` and drops the stale verdict
    /// rather than leaving `ledgerVerified` standing on a proof that can no longer be read.
    @discardableResult
    public func refreshStudioState() -> StudioRefreshResult {
        guard let studio, let docID = activeDocId else { return StudioRefreshResult() }
        var result = StudioRefreshResult()
        var failures: [String] = []

        do {
            let list = try studio.listBranches(doc: docID)
            activeBranch = list.current.isEmpty ? activeBranch : list.current
            branches = list.branches
            if let cur = list.branches.first(where: { $0.isCurrent }), !cur.head.isEmpty {
                headCommit = cur.head
            }
            result.branchesLoaded = true
        } catch {
            failures.append("branch.list: \(Self.studioMessage(error))")
        }

        do {
            ledgerEntries = try studio.ledger(doc: docID, limit: 200)
            result.ledgerLoaded = true
        } catch {
            failures.append("ledger: \(Self.studioMessage(error))")
        }

        do {
            let v = try studio.verifyLedger(doc: docID)
            ledgerVerification = v
            ledgerVerified = v.verified
            result.verificationLoaded = true
        } catch {
            // WHY: a verdict that could not be re-read is not a verdict — invalidate it.
            ledgerVerification = nil
            ledgerVerified = false
            failures.append("ledger.verify: \(Self.studioMessage(error))")
        }

        if failures.isEmpty {
            result.error = nil
            studioError = nil
        } else {
            let message = "Studio refresh failed — " + failures.joined(separator: "; ")
            result.error = message
            studioError = message
        }
        return result
    }

    /// Uniform text for a kernel or transport failure; never hides the kernel's `type: message`.
    static func studioMessage(_ error: Error) -> String {
        (error as? StudioKernelError)?.description ?? error.localizedDescription
    }

    /// MARK: .btgrade Boundary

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

    /// MARK: Studio Render Helpers (zero-copy, display-only)

    /// View options for kernel renders, derived from the document's display settings only.
    public var studioViewOptions: StudioViewOptions {
        StudioViewOptions(edr: edrEnabled, zebras: clippingZebras, softProof: false,
                          softProofColorSpace: softProofCS, zoom: Float(zoomScale))
    }

    /// MARK: Decisional Residency (P23-C)

    /// Honest, UI-readable residency state of `hs-decide-1-flash`
    /// (`idle | warming | warm | paused | notInstalled | error(String)`). Projected from the
    /// process-wide coordinator because the kernel owns exactly one resident helper per process.
    public var decisionalWarmState: DecisionalWarmState { DecisionalResidency.shared.state }

    /// Exact install command to surface while the model bundle is absent; nil in every other state.
    public var decisionalInstallHint: String? { DecisionalResidency.shared.installHint }

    /// Starts `hs-decide-1-flash` residency off the main thread when Survey Mode / shoot culling opens.
    /// WHY: never blocks the 120 Hz UI thread or app launch, and is a no-op while a cold start runs.
    public func warmDecisionalModel() {
        guard let studio else { return }
        DecisionalResidency.shared.warm(using: studio)
    }

    /// Mirrors the cooperative render-pause gate onto the Studio Kernel's decisional helper.
    /// WHY: the gate is process-global while holders are per document, so this pushes the union truth
    /// WHY: (`PipeDocument.interactiveScrubbingActive`): one gesture's release can never resume MLX
    /// WHY: under another document's or another holder's live drag.
    public func syncDecisionalScrubbing() {
        guard let studio else { return }
        let active = isInteractiveScrubbing || PipeDocument.interactiveScrubbingActive
        DecisionalResidency.shared.syncScrubbing(active, using: studio)
    }

    /// P24-D1 — live Survey Mode decisional refresh: one off-main shoot.cull per shoot URL set.
    /// WHY: the RPC blocks on Vision telemetry plus the resident MLX batch, so it must never run on
    /// WHY: the 120 Hz UI thread; on any error the honest telemetry_only frames stay untouched and
    /// WHY: nothing fabricates a keeper/blur/under score the helper never produced.
    @discardableResult
    public func refreshSurveyDecisionalFrames(latestFrames: [SurveyFrame]? = nil, completion: (@MainActor ([SurveyFrame]) -> Void)? = nil, onFailure: (@MainActor (Bool) -> Void)? = nil) -> Bool {
        guard let studio else { return false }
        guard decisionalWarmState == .warm else { return false }
        let paths = photos.map(\.url.path)
        guard !paths.isEmpty else { return false }
        guard let generation = surveyDecisionalGate.begin(paths: paths) else { return false }
        let directories = Array(Set(paths.map { URL(fileURLWithPath: $0).deletingLastPathComponent().path })).sorted()
        Task { @MainActor [weak self] in
            guard let self else { return }
            let outcome = await Task.detached(priority: .utility) { () -> (reports: [Data], paused: Bool, failed: Bool) in
                var datas: [Data] = []
                for directory in directories {
                    do {
                        let result = try studio.shootCull(path: directory, decisional: true)
                        let envelope = JSONVal.object(result).toFoundationObject()
                        do {
                            datas.append(try JSONSerialization.data(withJSONObject: envelope))
                        } catch {
                            return (datas, false, true)
                        }
                    } catch let error as StudioKernelError {
                        return (datas, error.isDecisionPaused, true)
                    } catch {
                        return (datas, false, true)
                    }
                }
                return (datas, false, false)
            }.value
            let currentPaths = photos.map(\.url.path)
            if outcome.failed {
                let committed = surveyDecisionalGate.finishFailure(generation: generation, paths: paths, paused: outcome.paused, currentPaths: currentPaths)
                if SurveyDecisionalRefreshGate.shouldNotifyFailure(committed: committed) {
                    onFailure?(outcome.paused)
                }
                return
            }
            guard let mergedData = mergeCullReportDatas(outcome.reports) else {
                let committed = surveyDecisionalGate.finishFailure(generation: generation, paths: paths, paused: false, currentPaths: currentPaths)
                if SurveyDecisionalRefreshGate.shouldNotifyFailure(committed: committed) {
                    onFailure?(false)
                }
                return
            }
            let currentSet = Set(currentPaths)
            let decoded = surveyFrames(fromReportJSON: mergedData).filter { currentSet.contains($0.path) }
            let hasDecisional = decoded.contains(where: \.isDecisional)
            // WHY: P25-1 — an ok telemetry-only report with zero decisional items must notify the
            // WHY: failure callback so the caller releases in-flight tracking and can retry on
            // WHY: re-entry, instead of silently swallowing the completion behind stale state.
            guard hasDecisional else {
                let committed = surveyDecisionalGate.finishFailure(generation: generation, paths: paths, paused: true, currentPaths: currentPaths)
                if SurveyDecisionalRefreshGate.shouldNotifyFailure(committed: committed) {
                    onFailure?(true)
                }
                return
            }
            guard surveyDecisionalGate.finishSuccess(generation: generation, paths: paths, currentPaths: currentPaths, hasDecisional: hasDecisional) else { return }
            let sessionFrames = latestFrames ?? surveyFramesFromPhotos()
            let triageSource = sessionFrames.map(\.path) == currentPaths ? sessionFrames : surveyFramesFromPhotos()
            let merged = SurveyPhotoBridge.reconcile(report: decoded, over: triageSource)
            completion?(merged)
        }
        return true
    }

    /// P24-D1 — invalidates any in-flight survey decisional cull so a stale response never commits.
    public func cancelSurveyDecisionalRefresh() {
        surveyDecisionalGate.cancel()
    }

    /// P24-D1 — re-arms a permanently failed survey decisional cull set.
    public func clearSurveyDecisionalFailure() {
        surveyDecisionalGate.clearFailure()
    }

    /// Releases the resident MX weights without blocking exit or the UI thread.
    public func releaseDecisionalModel() {
        guard let studio else { return }
        DecisionalResidency.shared.evict(using: studio)
    }
}
