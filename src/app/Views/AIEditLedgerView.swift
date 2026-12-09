import SwiftUI

/// A readout of the kernel's append-only edit ledger.
public struct AIEditLedgerView: View {
    @Bindable private var doc: PipeDocument
    @State private var selectedCommit: String?
    @State private var diff: StudioDiffEntry?
    @State private var diffUnavailable = false

    public init(doc: PipeDocument) { self.doc = doc }

    public var body: some View {
        VStack(alignment: .leading, spacing: BTSpace.md) {
            HStack {
                Text("EDIT LEDGER").font(BTTheme.fontSection).foregroundStyle(BTTheme.textPrimary)
                Spacer()
                verificationBadge
                Button { doc.refreshStudioState(); updateDiff() } label: { Image(systemName: "arrow.clockwise") }
                    .buttonStyle(.plain).help("Refresh ledger and verify its hash chain")
                    .disabled(doc.activeDocId == nil)
            }
            if doc.activeDocId == nil {
                Text("Open a photo to see its edit history.")
                    .font(BTTheme.fontCaption).foregroundStyle(BTTheme.textSecondary)
            } else if doc.ledgerEntries.isEmpty {
                Text("No ledger entries yet.").font(BTTheme.fontCaption).foregroundStyle(BTTheme.textSecondary)
            } else {
                ScrollView {
                    LazyVStack(alignment: .leading, spacing: BTSpace.sm) {
                        ForEach(doc.ledgerEntries) { entry in
                            entryRow(entry)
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
        .onAppear { doc.refreshStudioState() }
        .onChange(of: doc.headCommit) { _, _ in updateDiff() }
        .onChange(of: doc.activeDocId) { _, _ in selectedCommit = nil; diff = nil; diffUnavailable = false }
    }

    private var verificationBadge: some View {
        let verification = doc.ledgerVerification
        let label = verification == nil ? "Not verified" : (verification!.verified ? "Verified" : "Verification failed")
        let color = verification == nil ? BTTheme.textSecondary : (verification!.verified ? BTTheme.pickGreen : BTTheme.rejectRed)
        return Label(label, systemImage: verification?.verified == true ? "checkmark.shield" : "shield")
            .font(BTTheme.fontCaption).foregroundStyle(color)
            .help(verification.map { $0.verified ? "\($0.entries) entries verified" : ($0.error.isEmpty ? "First invalid entry: \($0.firstBadSeq)" : $0.error) } ?? "Verification is unavailable")
    }

    private func entryRow(_ entry: StudioLedgerEntry) -> some View {
        let selected = selectedCommit == entry.commit
        return VStack(alignment: .leading, spacing: BTSpace.sm) {
            Button {
                selectedCommit = selected ? nil : entry.commit
                updateDiff()
            } label: {
                VStack(alignment: .leading, spacing: BTSpace.xs) {
                    HStack {
                        Label(entry.actorLabel, systemImage: entry.actor.isAgent ? "sparkles" : "person.crop.circle")
                            .font(BTTheme.fontLabel).foregroundStyle(BTTheme.textPrimary)
                        Spacer()
                        Text("#\(entry.seq)").font(BTTheme.fontNumeric).foregroundStyle(BTTheme.textSecondary)
                    }
                    if !entry.message.isEmpty { Text(entry.message).font(BTTheme.fontCaption).foregroundStyle(BTTheme.textPrimary) }
                    Text(entry.timestamp).font(BTTheme.fontCaption).foregroundStyle(BTTheme.textSecondary)
                    Text(entry.changedOps.isEmpty ? "No changed operations" : entry.changedOps.joined(separator: ", "))
                        .font(BTTheme.fontCaption).foregroundStyle(BTTheme.textSecondary)
                    HStack {
                        Text(entry.branch).font(BTTheme.fontCaption)
                        Text(String(entry.commit.prefix(12))).font(BTTheme.fontNumeric)
                        if entry.commit == doc.headCommit { Text("HEAD").font(BTTheme.fontBadge).foregroundStyle(BTTheme.accentAmber) }
                        Spacer()
                        Image(systemName: selected ? "chevron.up" : "chevron.down")
                    }.foregroundStyle(BTTheme.textSecondary)
                }.frame(maxWidth: .infinity, alignment: .leading).contentShape(Rectangle())
            }.buttonStyle(.plain)
            if selected {
                Divider().overlay(BTTheme.hairline)
                if let diff {
                    Text(diff.identical ? "Same grade as current" : "Changes from this commit to current: \(diff.changedOps.joined(separator: ", "))")
                        .font(BTTheme.fontCaption).foregroundStyle(BTTheme.textSecondary)
                } else if diffUnavailable {
                    Text("Comparison unavailable.").font(BTTheme.fontCaption).foregroundStyle(BTTheme.textSecondary)
                }
                if let prompt = entry.prompt, !prompt.isEmpty {
                    Text(prompt).font(BTTheme.fontCaption).foregroundStyle(BTTheme.textSecondary).textSelection(.enabled)
                }
                Button("Restore this grade") { _ = doc.restoreStudioCommit(entry.commit) }
                    .disabled(entry.commit == doc.headCommit)
                    .help("Create a new commit with this grade")
            }
        }
        .padding(BTSpace.sm)
        .background(BTTheme.controlSurface, in: RoundedRectangle(cornerRadius: BTRadius.md))
    }

    private func updateDiff() {
        guard let selectedCommit, !doc.headCommit.isEmpty else { diff = nil; diffUnavailable = false; return }
        diff = doc.diffStudioCommits(from: selectedCommit, to: doc.headCommit)
        diffUnavailable = diff == nil
    }
}
