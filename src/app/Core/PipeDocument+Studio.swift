import Foundation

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
}