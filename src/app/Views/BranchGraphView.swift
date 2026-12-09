import SwiftUI

/// The kernel's branch heads and the active grade's ordered operations.
public struct BranchGraphView: View {
    @Bindable private var doc: PipeDocument
    @State private var branchName = ""
    @State private var creatingBranch = false
    @State private var history: [HistoryNode] = []
    @State private var historyError: String?

    private struct HistoryNode: Identifiable {
        let id: Int
        let action: String
        let from: String
        let to: String
        let message: String
    }

    public init(doc: PipeDocument) { self.doc = doc }

    public var body: some View {
        VStack(alignment: .leading, spacing: BTSpace.md) {
            HStack {
                Label("Branches", systemImage: "point.topleft.down.curvedto.point.bottomright.up")
                    .font(BTTheme.fontSection)
                    .foregroundStyle(BTTheme.textPrimary)
                Spacer()
                Button { creatingBranch.toggle() } label: { Image(systemName: "plus") }
                    .buttonStyle(.plain)
                    .help("Create a branch from the current grade")
                    .disabled(doc.activeDocId == nil)
            }
            if creatingBranch {
                HStack {
                    TextField("Branch name", text: $branchName)
                        .textFieldStyle(.roundedBorder)
                        .onSubmit(createBranch)
                    Button("Create", action: createBranch)
                        .disabled(branchName.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
                    Button("Cancel") { creatingBranch = false; branchName = "" }
                }
            }
            if doc.activeDocId == nil {
                Text("Open a photo to see its branches.")
                    .font(BTTheme.fontCaption).foregroundStyle(BTTheme.textSecondary)
            } else {
                ScrollView {
                    VStack(alignment: .leading, spacing: BTSpace.sm) {
                        ForEach(doc.branches) { branch in
                            Button { _ = doc.checkoutStudioBranch(branch.name) } label: {
                                HStack(spacing: BTSpace.sm) {
                                    Image(systemName: branch.isCurrent ? "circle.inset.filled" : "circle")
                                        .foregroundStyle(branch.isCurrent ? BTTheme.accentAmber : BTTheme.textSecondary)
                                    VStack(alignment: .leading, spacing: 2) {
                                        Text(branch.name).font(BTTheme.fontLabel).foregroundStyle(BTTheme.textPrimary)
                                        Text(branch.head.isEmpty ? "No commits" : String(branch.head.prefix(12)))
                                            .font(BTTheme.fontNumeric).foregroundStyle(BTTheme.textSecondary)
                                    }
                                    Spacer()
                                    if branch.isCurrent { Text("CURRENT").font(BTTheme.fontBadge).foregroundStyle(BTTheme.accentAmber) }
                                }
                                .padding(BTSpace.sm)
                                .background(branch.isCurrent ? BTTheme.controlSurface : BTTheme.panelSurface, in: RoundedRectangle(cornerRadius: BTRadius.md))
                            }
                            .buttonStyle(.plain)
                            .disabled(branch.isCurrent)
                            .help(branch.isCurrent ? "Current branch" : "Switch to this branch")
                        }
                        Divider().overlay(BTTheme.hairline)
                        Text("BRANCH HISTORY").font(BTTheme.fontSection).foregroundStyle(BTTheme.textSecondary)
                        if let historyError {
                            Text(historyError).font(BTTheme.fontCaption).foregroundStyle(BTTheme.rejectRed)
                        } else if history.isEmpty {
                            Text("No history for this branch.").font(BTTheme.fontCaption).foregroundStyle(BTTheme.textSecondary)
                        }
                        ForEach(Array(history.enumerated()), id: \.element.id) { index, node in
                            HStack(alignment: .top, spacing: BTSpace.sm) {
                                VStack(spacing: 0) {
                                    Circle().fill(node.to == doc.headCommit ? BTTheme.accentAmber : BTTheme.textSecondary).frame(width: 8, height: 8)
                                    if index < history.count - 1 { Rectangle().fill(BTTheme.hairlineStrong).frame(width: 1, height: 28) }
                                }.frame(width: 12)
                                VStack(alignment: .leading, spacing: 2) {
                                    Text(node.message.isEmpty ? node.action : node.message).font(BTTheme.fontLabel).foregroundStyle(BTTheme.textPrimary)
                                    Text("\(node.action) · \(node.to.isEmpty ? "∅" : String(node.to.prefix(12)))")
                                        .font(BTTheme.fontNumeric).foregroundStyle(BTTheme.textSecondary)
                                    if !node.from.isEmpty {
                                        Text("from \(String(node.from.prefix(12)))").font(BTTheme.fontNumeric).foregroundStyle(BTTheme.textSecondary)
                                    }
                                }
                            }
                        }
                        Divider().overlay(BTTheme.hairline)
                        HStack {
                            Text("CURRENT GRADE").font(BTTheme.fontSection).foregroundStyle(BTTheme.textSecondary)
                            Spacer()
                            Button { doc.undo() } label: { Image(systemName: "arrow.uturn.backward") }
                                .disabled(doc.undoStack.isEmpty).help("Undo")
                            Button { doc.redo() } label: { Image(systemName: "arrow.uturn.forward") }
                                .disabled(doc.redoStack.isEmpty).help("Redo")
                        }.buttonStyle(.plain)
                        if doc.ops.isEmpty {
                            Text("No operations in this grade.").font(BTTheme.fontCaption).foregroundStyle(BTTheme.textSecondary)
                        }
                        ForEach(Array(doc.ops.enumerated()), id: \.element.id) { index, op in
                            HStack(alignment: .top, spacing: BTSpace.sm) {
                                VStack(spacing: 0) {
                                    Circle().fill(op.enabled ? BTTheme.accentAmber : BTTheme.textMuted).frame(width: 8, height: 8)
                                    if index < doc.ops.count - 1 { Rectangle().fill(BTTheme.hairlineStrong).frame(width: 1, height: 22) }
                                }.frame(width: 12)
                                VStack(alignment: .leading, spacing: 2) {
                                    Text(op.multiName.isEmpty ? op.op : op.multiName).font(BTTheme.fontLabel)
                                    Text(op.enabled ? "Enabled" : "Disabled").font(BTTheme.fontCaption).foregroundStyle(BTTheme.textSecondary)
                                }.foregroundStyle(BTTheme.textPrimary)
                                Spacer()
                            }
                        }
                        if !doc.studioUnsyncedOps.isEmpty {
                            Text("Some operations are not stored in branch history: \(doc.studioUnsyncedOps.joined(separator: ", ")).")
                                .font(BTTheme.fontCaption).foregroundStyle(BTTheme.accentAmber)
                        }
                    }
                }
            }
            if let error = doc.studioError {
                Text(error).font(BTTheme.fontCaption).foregroundStyle(BTTheme.rejectRed).textSelection(.enabled)
            }
        }
        .padding(BTSpace.md)
        .background(BTTheme.panelSurface)
        .onAppear { doc.refreshStudioState(); refreshHistory() }
        .onChange(of: doc.headCommit) { _, _ in refreshHistory() }
        .onChange(of: doc.activeBranch) { _, _ in refreshHistory() }
        .onChange(of: doc.activeDocId) { _, _ in refreshHistory() }
    }

    private func refreshHistory() {
        guard let studio = doc.studio, let id = doc.activeDocId, !doc.activeBranch.isEmpty else {
            history = []; historyError = nil; return
        }
        do {
            let result = try studio.rpc("doc.log", ["doc": id, "branch": doc.activeBranch, "limit": 200])
            history = (result["entries"]?.arrayValue ?? []).compactMap { value in
                guard let entry = value.objectValue, let seq = entry["seq"]?.intValue else { return nil }
                return HistoryNode(id: seq, action: entry["action"]?.stringValue ?? "",
                                   from: entry["from"]?.stringValue ?? "", to: entry["to"]?.stringValue ?? "",
                                   message: entry["message"]?.stringValue ?? "")
            }
            historyError = nil
        } catch { history = []; historyError = error.localizedDescription }
    }

    private func createBranch() {
        let name = branchName.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !name.isEmpty else { return }
        if doc.createStudioBranch(name) { branchName = ""; creatingBranch = false }
    }
}
