import Foundation

/// Decision-mode tokens shared between legacy `cull --json` payloads and the P21
/// decisional report fields.
public enum SurveyDecisionMode {
    public static let hybrid = "hybrid_decisional"
    public static let telemetryOnly = "telemetry_only"
}

/// Aggressiveness tier of the cull-to-target decision model.
public enum SurveyStrictness: String, CaseIterable, Identifiable, Codable, Sendable {
    case lenient
    case moderate
    case strict
    case extreme

    public var id: String { rawValue }

    public var displayLabel: String {
        switch self {
        case .lenient:  return "Lenient"
        case .moderate: return "Moderate"
        case .strict:   return "Strict"
        case .extreme:  return "Extreme"
        }
    }

    /// Suggested keep percentage for the tier; the operator can still override the slider.
    public var suggestedTargetPercent: Int {
        switch self {
        case .lenient:  return 50
        case .moderate: return 35
        case .strict:   return 25
        case .extreme:  return 15
        }
    }
}

/// Sidecar artefacts written when a survey triage decision is committed.
public enum SurveySidecarMode: String, CaseIterable, Identifiable, Codable, Sendable {
    case btgrade
    case xmp
    case both

    public var id: String { rawValue }

    public var displayLabel: String {
        switch self {
        case .btgrade: return ".btgrade"
        case .xmp:     return "XMP"
        case .both:    return "Both"
        }
    }
}

/// Triage flag on a surveyed frame.
public enum SurveyFlag: String, CaseIterable, Codable, Sendable {
    case pick
    case review
    case reject
    case unflagged

    public var displayLabel: String {
        switch self {
        case .pick:      return "Pick"
        case .review:    return "Review"
        case .reject:    return "Reject"
        case .unflagged: return "Unflagged"
        }
    }
}

/// Colour label metadata (user triage metadata, never chrome).
public enum SurveyColorLabel: String, CaseIterable, Codable, Sendable {
    case none
    case red
    case yellow
    case green
    case blue
    case purple

    public var displayLabel: String {
        switch self {
        case .none:   return "None"
        case .red:    return "Red"
        case .yellow: return "Yellow"
        case .green:  return "Green"
        case .blue:   return "Blue"
        case .purple: return "Purple"
        }
    }
}

/// Grid filter mode of the survey workspace.
public enum SurveyFilter: String, CaseIterable, Identifiable, Codable, Sendable {
    case all
    case picks
    case review
    case rejects
    case unresolved
    case bursts

    public var id: String { rawValue }

    public var displayLabel: String {
        switch self {
        case .all:        return "All"
        case .picks:      return "Picks"
        case .review:     return "Review"
        case .rejects:    return "Rejects"
        case .unresolved: return "Unresolved"
        case .bursts:     return "Bursts"
        }
    }
}

/// One surveyed frame: legacy `cull --json` telemetry plus the optional P21
/// decisional, burst and unresolved-review fields.
public struct SurveyFrame: Identifiable, Equatable, Codable, Sendable {
    public var path: String
    public var fileName: String
    public var burstId: String
    public var isBurstWinner: Bool
    public var compositeScore: Double
    public var keeperScore1to10: Double?
    public var blurNoul: Double?
    public var underNoul: Double?
    public var focusSharpness: Double
    public var faceCount: Int
    public var eyesOpen: Bool
    public var iso: Int
    public var unresolvedReview: Bool
    public var decisionMode: String
    public var flag: SurveyFlag
    public var starRating: Int
    public var colorLabel: SurveyColorLabel
    public var reasons: [String]
    public var reviewNotes: [String]

    public var id: String { path }

    public init(
        path: String,
        fileName: String? = nil,
        burstId: String = "",
        isBurstWinner: Bool = false,
        compositeScore: Double = 0,
        keeperScore1to10: Double? = nil,
        blurNoul: Double? = nil,
        underNoul: Double? = nil,
        focusSharpness: Double = 0,
        faceCount: Int = 0,
        eyesOpen: Bool = true,
        iso: Int = 0,
        unresolvedReview: Bool = false,
        decisionMode: String = SurveyDecisionMode.telemetryOnly,
        flag: SurveyFlag = .unflagged,
        starRating: Int = 0,
        colorLabel: SurveyColorLabel = .none,
        reasons: [String] = [],
        reviewNotes: [String] = []
    ) {
        self.path = path
        self.fileName = fileName ?? URL(fileURLWithPath: path).lastPathComponent
        self.burstId = burstId
        self.isBurstWinner = isBurstWinner
        self.compositeScore = compositeScore
        self.keeperScore1to10 = keeperScore1to10
        self.blurNoul = blurNoul
        self.underNoul = underNoul
        self.focusSharpness = focusSharpness
        self.faceCount = max(0, faceCount)
        self.eyesOpen = eyesOpen
        self.iso = max(0, iso)
        self.unresolvedReview = unresolvedReview
        self.decisionMode = decisionMode
        self.flag = flag
        self.starRating = min(5, max(0, starRating))
        self.colorLabel = colorLabel
        self.reasons = reasons
        self.reviewNotes = reviewNotes
    }

    /// True when the report came from the P21 decisional model instead of raw telemetry.
    public var isDecisional: Bool { decisionMode == SurveyDecisionMode.hybrid }

    public enum CodingKeys: String, CodingKey {
        case path
        case fileName = "file_name"
        case fileNameCamel = "fileName"
        case burstId = "burst_id"
        case burstIdCamel = "burstId"
        case isBurstWinner = "burst_winner"
        case isBurstWinnerAlt = "is_burst_winner"
        case isBurstWinnerCamel = "isBurstWinner"
        case compositeScore = "composite_score"
        case compositeScoreLegacy = "cull_score"
        case compositeScoreCamel = "compositeScore"
        case keeperScore = "keeper_score_1to10"
        case keeperScoreAlt = "keeper_score"
        case keeperScoreCamel = "keeperScore1to10"
        case blurNoul = "blur_noul"
        case blurNoulCamel = "blurNoul"
        case underNoul = "under_noul"
        case underNoulCamel = "underNoul"
        case focusSharpness = "focus_sharpness"
        case focusSharpnessCamel = "focusSharpness"
        case faceCount = "face_count"
        case faceCountCamel = "faceCount"
        case eyesOpen = "eyes_open"
        case eyesOpenCamel = "eyesOpen"
        case iso
        case unresolvedReview = "unresolved_review"
        case unresolvedReviewCamel = "unresolvedReview"
        case decisionMode = "decision_mode"
        case decisionModeCamel = "decisionMode"
        case flag
        case legacyFlag = "pick_flag"
        case starRating = "star_rating"
        case starRatingCamel = "starRating"
        case colorLabel = "color_label"
        case colorLabelCamel = "colorLabel"
        case reasons
        case legacyRejectReasons = "reject_reasons"
        case legacySuspectReasons = "suspect_reasons"
        case reviewNotes = "review_notes"
        case reviewNotesCamel = "reviewNotes"
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        let pathValue = c.surveyFirstString([.path]) ?? ""
        self.path = pathValue
        self.fileName = c.surveyFirstString([.fileName, .fileNameCamel])
            ?? URL(fileURLWithPath: pathValue).lastPathComponent
        self.burstId = c.surveyFirstString([.burstId, .burstIdCamel]) ?? ""
        self.isBurstWinner = c.surveyFirstBool([.isBurstWinner, .isBurstWinnerAlt, .isBurstWinnerCamel]) ?? false
        self.compositeScore = c.surveyFirstDouble([.compositeScore, .compositeScoreLegacy, .compositeScoreCamel]) ?? 0
        self.keeperScore1to10 = c.surveyFirstDouble([.keeperScore, .keeperScoreAlt, .keeperScoreCamel])
        self.blurNoul = c.surveyFirstDouble([.blurNoul, .blurNoulCamel])
        self.underNoul = c.surveyFirstDouble([.underNoul, .underNoulCamel])
        self.focusSharpness = c.surveyFirstDouble([.focusSharpness, .focusSharpnessCamel]) ?? 0
        self.faceCount = max(0, c.surveyFirstInt([.faceCount, .faceCountCamel]) ?? 0)
        self.eyesOpen = c.surveyFirstBool([.eyesOpen, .eyesOpenCamel]) ?? true
        self.iso = max(0, c.surveyFirstInt([.iso]) ?? 0)
        self.unresolvedReview = c.surveyFirstBool([.unresolvedReview, .unresolvedReviewCamel]) ?? false
        let rawMode = c.surveyFirstString([.decisionMode, .decisionModeCamel]) ?? ""
        self.decisionMode = rawMode == SurveyDecisionMode.hybrid
            ? SurveyDecisionMode.hybrid
            : SurveyDecisionMode.telemetryOnly
        if let rawFlag = c.surveyFirstString([.flag]), let parsed = SurveyFlag(rawValue: rawFlag) {
            self.flag = parsed
        } else if let legacy = c.surveyFirstString([.legacyFlag])?.lowercased() {
            switch legacy {
            case "pick": self.flag = .pick
            case "review": self.flag = .review
            case "reject": self.flag = .reject
            default: self.flag = .unflagged
            }
        } else {
            self.flag = .unflagged
        }
        self.starRating = min(5, max(0, c.surveyFirstInt([.starRating, .starRatingCamel]) ?? 0))
        // EXT: cull --json emits Title-Case labels ("Green"), so decode case-insensitively.
        if let rawColor = c.surveyFirstString([.colorLabel, .colorLabelCamel]),
           let parsedColor = SurveyColorLabel(rawValue: rawColor.lowercased()) {
            self.colorLabel = parsedColor
        } else {
            self.colorLabel = .none
        }
        if let explicit = c.surveyFirstStrings([.reasons]) {
            self.reasons = explicit
        } else {
            let rejects = c.surveyFirstStrings([.legacyRejectReasons]) ?? []
            let suspects = c.surveyFirstStrings([.legacySuspectReasons]) ?? []
            self.reasons = rejects + suspects
        }
        self.reviewNotes = c.surveyFirstStrings([.reviewNotes, .reviewNotesCamel]) ?? []
    }

    public func encode(to encoder: Encoder) throws {
        var c = encoder.container(keyedBy: CodingKeys.self)
        try c.encode(path, forKey: .path)
        try c.encode(fileName, forKey: .fileName)
        try c.encode(burstId, forKey: .burstId)
        try c.encode(isBurstWinner, forKey: .isBurstWinner)
        try c.encode(compositeScore, forKey: .compositeScore)
        try c.encodeIfPresent(keeperScore1to10, forKey: .keeperScore)
        try c.encodeIfPresent(blurNoul, forKey: .blurNoul)
        try c.encodeIfPresent(underNoul, forKey: .underNoul)
        try c.encode(focusSharpness, forKey: .focusSharpness)
        try c.encode(faceCount, forKey: .faceCount)
        try c.encode(eyesOpen, forKey: .eyesOpen)
        try c.encode(iso, forKey: .iso)
        try c.encode(unresolvedReview, forKey: .unresolvedReview)
        try c.encode(decisionMode, forKey: .decisionMode)
        try c.encode(flag, forKey: .flag)
        try c.encode(starRating, forKey: .starRating)
        try c.encode(colorLabel, forKey: .colorLabel)
        try c.encode(reasons, forKey: .reasons)
        try c.encode(reviewNotes, forKey: .reviewNotes)
    }
}

private extension KeyedDecodingContainer where Key == SurveyFrame.CodingKeys {
    /// WHY: legacy reports emit ints/bools where P21 emits floats (and vice versa), so every
    /// scalar decode accepts the full JSON number/string/bool ladder before falling back.
    func surveyFirstDouble(_ keys: [Key]) -> Double? {
        for key in keys {
            if let value = try? decodeIfPresent(Double.self, forKey: key) { return value }
            if let value = try? decodeIfPresent(Int.self, forKey: key) { return Double(value) }
            if let value = try? decodeIfPresent(Bool.self, forKey: key) { return value ? 1 : 0 }
            if let value = try? decodeIfPresent(String.self, forKey: key), let parsed = Double(value) {
                return parsed
            }
        }
        return nil
    }

    func surveyFirstInt(_ keys: [Key]) -> Int? {
        for key in keys {
            if let value = try? decodeIfPresent(Int.self, forKey: key) { return value }
            if let value = try? decodeIfPresent(Bool.self, forKey: key) { return value ? 1 : 0 }
            if let value = try? decodeIfPresent(Double.self, forKey: key), value.isFinite {
                return Int(value.rounded())
            }
            if let value = try? decodeIfPresent(String.self, forKey: key), let parsed = Int(value) {
                return parsed
            }
        }
        return nil
    }

    func surveyFirstBool(_ keys: [Key]) -> Bool? {
        for key in keys {
            if let value = try? decodeIfPresent(Bool.self, forKey: key) { return value }
            if let value = try? decodeIfPresent(Int.self, forKey: key) { return value != 0 }
            if let value = try? decodeIfPresent(Double.self, forKey: key) { return value != 0 }
            if let value = try? decodeIfPresent(String.self, forKey: key)?.lowercased() {
                if value == "true" || value == "1" { return true }
                if value == "false" || value == "0" { return false }
            }
        }
        return nil
    }

    func surveyFirstString(_ keys: [Key]) -> String? {
        for key in keys {
            if let value = try? decodeIfPresent(String.self, forKey: key) { return value }
        }
        return nil
    }

    func surveyFirstStrings(_ keys: [Key]) -> [String]? {
        for key in keys {
            if let value = try? decodeIfPresent([String].self, forKey: key) { return value }
        }
        return nil
    }
}

/// Decode error raised when a payload is not a cull report.
public enum SurveyDecodeError: Error, Equatable, Sendable {
    case emptyPayload
    case missingItems
    case invalidReport
}

private struct SurveyReportEnvelope: Decodable {
    let items: [SurveyFrame]

    private struct AnyKey: CodingKey {
        var stringValue: String
        var intValue: Int?
        init?(stringValue: String) { self.stringValue = stringValue }
        init?(intValue: Int) { self.stringValue = String(intValue); self.intValue = intValue }
    }

    init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: AnyKey.self)
        for name in ["items", "frames", "cull_items"] {
            guard let key = AnyKey(stringValue: name) else { continue }
            if let list = try? c.decodeIfPresent([SurveyFrame].self, forKey: key) {
                self.items = list
                return
            }
        }
        throw SurveyDecodeError.missingItems
    }
}

/// Decode both legacy `blazingtable cull --json` payloads and P21 decisional reports.
public func decodeCullReportJSON(_ data: Data) throws -> [SurveyFrame] {
    guard !data.isEmpty else { throw SurveyDecodeError.emptyPayload }
    let decoder = JSONDecoder()
    if let envelope = try? decoder.decode(SurveyReportEnvelope.self, from: data) {
        return envelope.items
    }
    if let frames = try? decoder.decode([SurveyFrame].self, from: data) {
        return frames
    }
    throw SurveyDecodeError.invalidReport
}

/// A capture burst: frames grouped by `burst_id` preserving first-appearance order.
public struct SurveyBurstGroup: Identifiable, Equatable, Sendable {
    public var burstId: String
    public var frames: [SurveyFrame]
    public var winnerPath: String?
    public var hasUnresolved: Bool

    public init(
        burstId: String,
        frames: [SurveyFrame],
        winnerPath: String? = nil,
        hasUnresolved: Bool? = nil
    ) {
        self.burstId = burstId
        self.frames = frames
        self.winnerPath = winnerPath ?? SurveyBurstGroup.bestFrame(in: frames)?.path
        self.hasUnresolved = hasUnresolved ?? frames.contains(where: { $0.unresolvedReview })
    }

    public var id: String { burstId.isEmpty ? (frames.first?.path ?? "") : burstId }

    public var isBurst: Bool { frames.count >= 2 }

    public static func bestFrame(in frames: [SurveyFrame]) -> SurveyFrame? {
        var best: SurveyFrame?
        for frame in frames {
            if let current = best {
                if frame.compositeScore > current.compositeScore { best = frame }
            } else {
                best = frame
            }
        }
        return best
    }
}

/// Single-step triage mutation snapshot for undo.
public struct SurveyTriageSnapshot: Equatable, Sendable {
    public var frames: [SurveyFrame]
    public var selectedFrameId: String?
    public var visibleComparisonIds: [String]

    public init(frames: [SurveyFrame], selectedFrameId: String?, visibleComparisonIds: [String]) {
        self.frames = frames
        self.selectedFrameId = selectedFrameId
        self.visibleComparisonIds = visibleComparisonIds
    }
}

/// Keyboard triage actions dispatched by the survey workspace.
public enum SurveyKeyAction: Equatable, Sendable {
    case pick
    case reject
    case unflag
    case star(Int)
    case color(SurveyColorLabel)
    case nextFrame
    case prevFrame
    case nextBurst
    case prevBurst
    case toggleCompare
    case undo
    case openLoupe
}

public extension SurveyKeyAction {
    /// Single-character key mapping; arrow keys and Tab are routed by the SwiftUI key handler.
    static func action(forKey key: String) -> SurveyKeyAction? {
        switch key.lowercased() {
        case "p": return .pick
        case "x": return .reject
        case "u": return .unflag
        case "0": return .star(0)
        case "1": return .star(1)
        case "2": return .star(2)
        case "3": return .star(3)
        case "4": return .star(4)
        case "5": return .star(5)
        case "6": return .color(.red)
        case "7": return .color(.yellow)
        case "8": return .color(.green)
        case "9": return .color(.blue)
        case "z": return .undo
        case "c": return .toggleCompare
        case "[": return .prevBurst
        case "]", "\t": return .nextBurst
        case " ", "\r", "\n": return .openLoupe
        default: return nil
        }
    }
}

/// Complete value-type survey session: frames, bursts, selection, compare slots, filters,
/// clamped cull target, scrub indicator and the undo stack for triage mutations.
public struct SurveySessionState: Equatable, Sendable {
    public static let minTargetPercent = 10
    public static let maxTargetPercent = 60
    public static let maxComparisonSlots = 6
    public static let maxUndoDepth = 128

    public private(set) var frames: [SurveyFrame]
    public private(set) var burstGroups: [SurveyBurstGroup]
    public var selectedFrameId: String?
    public var visibleComparisonIds: [String] {
        didSet {
            let bounded = SurveySessionState.sanitizeComparisonIds(visibleComparisonIds)
            if bounded != visibleComparisonIds { visibleComparisonIds = bounded }
        }
    }
    public var strictness: SurveyStrictness
    public var targetPercent: Int {
        didSet {
            let clamped = SurveySessionState.clampPercent(targetPercent)
            if clamped != targetPercent { targetPercent = clamped }
        }
    }
    public var sidecarMode: SurveySidecarMode
    public var isScrubbingActive: Bool
    public var filter: SurveyFilter {
        didSet {
            if let selected = selectedFrameId, !filteredFrames.contains(where: { $0.id == selected }) {
                selectedFrameId = filteredFrames.first?.id
                visibleComparisonIds = defaultComparisonIds(for: selectedFrameId)
            }
        }
    }
    public private(set) var undoStack: [SurveyTriageSnapshot]
    public private(set) var loupeRequestCount: Int
    public private(set) var lastLoupedFrameId: String?

    public init(
        frames: [SurveyFrame] = [],
        selectedFrameId: String? = nil,
        visibleComparisonIds: [String] = [],
        strictness: SurveyStrictness = .moderate,
        targetPercent: Int = 25,
        sidecarMode: SurveySidecarMode = .btgrade,
        isScrubbingActive: Bool = false,
        filter: SurveyFilter = .all
    ) {
        self.frames = frames
        self.burstGroups = []
        self.selectedFrameId = selectedFrameId
        self.visibleComparisonIds = SurveySessionState.sanitizeComparisonIds(visibleComparisonIds)
        self.strictness = strictness
        self.targetPercent = SurveySessionState.clampPercent(targetPercent)
        self.sidecarMode = sidecarMode
        self.isScrubbingActive = isScrubbingActive
        self.undoStack = []
        self.loupeRequestCount = 0
        self.lastLoupedFrameId = nil
        self.filter = filter
        self.refreshDerivedState()
    }

    public var selectedFrame: SurveyFrame? {
        guard let id = selectedFrameId else { return nil }
        return frames.first(where: { $0.id == id })
    }

    public var visibleComparisonFrames: [SurveyFrame] {
        let byId = Dictionary(uniqueKeysWithValues: frames.map { ($0.id, $0) })
        return visibleComparisonIds.compactMap { byId[$0] }
    }

    public var isCompareActive: Bool { visibleComparisonIds.count > 1 }

    public var canUndo: Bool { !undoStack.isEmpty }

    public var filteredFrames: [SurveyFrame] {
        switch filter {
        case .all:
            return frames
        case .picks:
            return frames.filter { $0.flag == .pick }
        case .review:
            return frames.filter { $0.flag == .review }
        case .rejects:
            return frames.filter { $0.flag == .reject }
        case .unresolved:
            return frames.filter { $0.unresolvedReview }
        case .bursts:
            let burstIds = Set(burstGroups.filter { $0.isBurst }.flatMap { $0.frames.map(\.id) })
            return frames.filter { burstIds.contains($0.id) }
        }
    }

    public var targetKeptCount: Int {
        guard !frames.isEmpty else { return 0 }
        // EXT: matches C++ cull_target_count(): std::ceil(raw - 1e-9), never .rounded().
        let raw = Double(frames.count) * Double(targetPercent) / 100.0
        return min(frames.count, max(1, Int(ceil(raw - 1e-9))))
    }

    public var keptCount: Int { targetKeptCount }

    public var keptCountLabel: String {
        frames.isEmpty ? "0 of 0" : "\(targetKeptCount) of \(frames.count) kept"
    }

    public mutating func setFrames(_ newFrames: [SurveyFrame]) {
        frames = newFrames
        refreshDerivedState()
    }

    public mutating func selectFrame(_ id: String) {
        guard frames.contains(where: { $0.id == id }) else { return }
        selectedFrameId = id
        visibleComparisonIds = isCompareActive
            ? burstComparisonIds(for: id)
            : defaultComparisonIds(for: id)
    }

    public mutating func handleKeyAction(_ action: SurveyKeyAction) {
        switch action {
        case .pick:
            mutateFlag(.pick)
        case .reject:
            mutateFlag(.reject)
        case .unflag:
            mutateFlag(.unflagged)
        case .star(let value):
            mutateStarRating(value)
        case .color(let label):
            mutateColorLabel(label)
        case .nextFrame:
            stepFrame(delta: 1)
        case .prevFrame:
            stepFrame(delta: -1)
        case .nextBurst:
            stepBurst(delta: 1)
        case .prevBurst:
            stepBurst(delta: -1)
        case .toggleCompare:
            toggleCompare()
        case .undo:
            undo()
        case .openLoupe:
            loupeRequestCount += 1
            lastLoupedFrameId = selectedFrameId
        }
    }
}

private extension SurveySessionState {
    static func clampPercent(_ value: Int) -> Int {
        min(maxTargetPercent, max(minTargetPercent, value))
    }

    static func sanitizeComparisonIds(_ ids: [String]) -> [String] {
        var seen = Set<String>()
        var out: [String] = []
        for id in ids where seen.insert(id).inserted {
            out.append(id)
            if out.count >= maxComparisonSlots { break }
        }
        return out
    }

    static func groupKey(for frame: SurveyFrame) -> String {
        frame.burstId.isEmpty ? frame.path : frame.burstId
    }

    static func makeGroups(from frames: [SurveyFrame]) -> [SurveyBurstGroup] {
        var order: [String] = []
        var buckets: [String: [SurveyFrame]] = [:]
        for frame in frames {
            let key = groupKey(for: frame)
            if buckets[key] == nil {
                order.append(key)
                buckets[key] = []
            }
            buckets[key]?.append(frame)
        }
        return order.map { key in
            let members = buckets[key] ?? []
            return SurveyBurstGroup(
                burstId: key,
                frames: members,
                winnerPath: SurveyBurstGroup.bestFrame(in: members)?.path,
                hasUnresolved: members.contains(where: { $0.unresolvedReview })
            )
        }
    }

    var selectedFrameIndex: Int? {
        guard let id = selectedFrameId else { return nil }
        return frames.firstIndex(where: { $0.id == id })
    }

    func activeGroup(for id: String?) -> SurveyBurstGroup? {
        guard let id else { return nil }
        return burstGroups.first(where: { $0.frames.contains(where: { $0.id == id }) })
    }

    /// Default compare slots: the selected frame's burst when it is a real burst, else the frame.
    func defaultComparisonIds(for id: String?) -> [String] {
        guard let id else { return [] }
        if let group = activeGroup(for: id), group.frames.count >= 2 {
            return SurveySessionState.sanitizeComparisonIds(group.frames.map(\.id))
        }
        return [id]
    }

    /// Compare expansion: the burst frames, or a cyclic window of neighbours for solo frames.
    func burstComparisonIds(for id: String?) -> [String] {
        guard let id else { return [] }
        if let group = activeGroup(for: id), group.frames.count >= 2 {
            return SurveySessionState.sanitizeComparisonIds(group.frames.map(\.id))
        }
        var ids = [id]
        let pool = filteredFrames.map(\.id)
        if let start = pool.firstIndex(of: id), pool.count > 1 {
            var step = 1
            while ids.count < min(4, pool.count) && step < pool.count {
                let next = pool[(start + step) % pool.count]
                if !ids.contains(next) { ids.append(next) }
                step += 1
            }
        }
        return SurveySessionState.sanitizeComparisonIds(ids)
    }

    mutating func markBurstWinners() {
        let groups = SurveySessionState.makeGroups(from: frames)
        var updated = frames
        for group in groups where group.frames.count >= 2 {
            let winner = group.winnerPath
            for index in updated.indices
            where SurveySessionState.groupKey(for: updated[index]) == group.burstId {
                updated[index].isBurstWinner = (updated[index].path == winner)
            }
        }
        frames = updated
    }

    mutating func refreshDerivedState() {
        markBurstWinners()
        burstGroups = SurveySessionState.makeGroups(from: frames)
        if let selected = selectedFrameId, !frames.contains(where: { $0.id == selected }) {
            selectedFrameId = filteredFrames.first?.id ?? frames.first?.id
        } else if selectedFrameId == nil {
            selectedFrameId = filteredFrames.first?.id ?? frames.first?.id
        }
        let validIds = Set(frames.map(\.id))
        var comparison = visibleComparisonIds.filter { validIds.contains($0) }
        if comparison.isEmpty { comparison = defaultComparisonIds(for: selectedFrameId) }
        if comparison.isEmpty, let selected = selectedFrameId { comparison = [selected] }
        visibleComparisonIds = comparison
    }

    mutating func pushUndoSnapshot() {
        undoStack.append(
            SurveyTriageSnapshot(
                frames: frames,
                selectedFrameId: selectedFrameId,
                visibleComparisonIds: visibleComparisonIds
            )
        )
        if undoStack.count > SurveySessionState.maxUndoDepth {
            undoStack.removeFirst(undoStack.count - SurveySessionState.maxUndoDepth)
        }
    }

    mutating func undo() {
        guard let snapshot = undoStack.popLast() else { return }
        frames = snapshot.frames
        selectedFrameId = snapshot.selectedFrameId
        visibleComparisonIds = snapshot.visibleComparisonIds
        refreshDerivedState()
    }

    mutating func mutateFlag(_ flag: SurveyFlag) {
        guard let index = selectedFrameIndex else { return }
        if frames[index].flag == flag { return }
        pushUndoSnapshot()
        frames[index].flag = flag
        refreshDerivedState()
    }

    mutating func mutateStarRating(_ value: Int) {
        guard let index = selectedFrameIndex else { return }
        let clamped = min(5, max(0, value))
        if frames[index].starRating == clamped { return }
        pushUndoSnapshot()
        frames[index].starRating = clamped
        refreshDerivedState()
    }

    mutating func mutateColorLabel(_ label: SurveyColorLabel) {
        guard let index = selectedFrameIndex else { return }
        if frames[index].colorLabel == label { return }
        pushUndoSnapshot()
        frames[index].colorLabel = label
        refreshDerivedState()
    }

    mutating func stepFrame(delta: Int) {
        let pool = filteredFrames
        guard !pool.isEmpty else { return }
        let currentIndex = selectedFrameId.flatMap { id in pool.firstIndex(where: { $0.id == id }) }
        let base = currentIndex ?? (delta > 0 ? -1 : 0)
        let count = pool.count
        let nextIndex = ((base + delta) % count + count) % count
        let nextId = pool[nextIndex].id
        selectedFrameId = nextId
        visibleComparisonIds = isCompareActive
            ? burstComparisonIds(for: nextId)
            : defaultComparisonIds(for: nextId)
    }

    mutating func stepBurst(delta: Int) {
        let visibleIds = Set(filteredFrames.map(\.id))
        let groups = burstGroups.filter { group in group.frames.contains(where: { visibleIds.contains($0.id) }) }
        guard !groups.isEmpty else { return }
        let currentGroupIndex = groups.firstIndex { group in
            group.frames.contains(where: { $0.id == selectedFrameId })
        }
        let base = currentGroupIndex ?? (delta > 0 ? -1 : 0)
        let count = groups.count
        let nextIndex = ((base + delta) % count + count) % count
        let target = groups[nextIndex]
        let visibleFrames = target.frames.filter { visibleIds.contains($0.id) }
        let targetFrame = visibleFrames.first(where: { $0.path == target.winnerPath })
            ?? visibleFrames.first
            ?? target.frames.first
        guard let nextId = targetFrame?.id else { return }
        selectedFrameId = nextId
        visibleComparisonIds = defaultComparisonIds(for: nextId)
    }

    mutating func toggleCompare() {
        if isCompareActive, let selected = selectedFrameId {
            visibleComparisonIds = [selected]
        } else {
            visibleComparisonIds = burstComparisonIds(for: selectedFrameId)
        }
    }
}

/// MARK: - Curated Style Library (P22-C, verbatim parity with src/core/decisional_crop_styles.cpp)

/// Parametric value of one curated-style op: the exact declarative JSON value the engine accepts.
public enum SurveyStyleParam: Equatable, Sendable {
    case number(Double)
    case numbers([Double])
}

/// One op of a curated style: the catalogue op name plus its declared params.
public struct SurveyStyleOp: Equatable, Sendable {
    public let op: String
    public let params: [String: SurveyStyleParam]

    public init(op: String, params: [String: SurveyStyleParam]) {
        self.op = op
        self.params = params
    }
}

/// One of the 8 curated parametric styles shared with the decisional model and the CLI.
/// WHY: slug, name, description and ops are transcribed verbatim from `curated_styles()` so the
/// WHY: native style picker can never drift from the CLI `--style` vocabulary.
public struct SurveyCuratedStyle: Identifiable, Equatable, Sendable {
    public let slug: String
    public let name: String
    public let description: String
    public let sceneTags: [String]
    public let skinWeight: Double
    public let normalizesTemperature: Bool
    public let ops: [SurveyStyleOp]

    public var id: String { slug }

    public init(
        slug: String,
        name: String,
        description: String,
        sceneTags: [String],
        skinWeight: Double,
        normalizesTemperature: Bool,
        ops: [SurveyStyleOp]
    ) {
        self.slug = slug
        self.name = name
        self.description = description
        self.sceneTags = sceneTags
        self.skinWeight = skinWeight
        self.normalizesTemperature = normalizesTemperature
        self.ops = ops
    }

    /// The library in declaration order (8 styles, real catalogue ops/params only).
    public static let all: [SurveyCuratedStyle] = [
        SurveyCuratedStyle(
            slug: "clean-natural",
            name: "Clean Natural",
            description: "True-to-life colour with a gentle vibrance lift and light capture sharpening.",
            sceneTags: ["portrait", "landscape", "editorial", "golden"],
            skinWeight: 0.5,
            normalizesTemperature: true,
            ops: [
                SurveyStyleOp(
                    op: "exposure",
                    params: [
                        "exposure": .number(0.05)
                    ]
                ),
                SurveyStyleOp(
                    op: "colorbalancergb",
                    params: [
                        "contrast": .number(0.06),
                        "vibrance": .number(0.1)
                    ]
                ),
                SurveyStyleOp(
                    op: "sharpen",
                    params: [
                        "amount": .number(0.22),
                        "threshold": .number(0.45)
                    ]
                )
            ]
        ),
        SurveyCuratedStyle(
            slug: "warm-editorial",
            name: "Warm Editorial",
            description: "Warm highlights, cool shadows and a muted contrast curve for editorial portraits.",
            sceneTags: ["portrait", "editorial", "golden"],
            skinWeight: 0.55,
            normalizesTemperature: true,
            ops: [
                SurveyStyleOp(
                    op: "exposure",
                    params: [
                        "exposure": .number(0.1)
                    ]
                ),
                SurveyStyleOp(
                    op: "colorbalancergb",
                    params: [
                        "highlights_Y": .number(0.03),
                        "highlights_C": .number(0.04),
                        "highlights_H": .number(45.0),
                        "midtones_C": .number(0.03),
                        "midtones_H": .number(38.0),
                        "contrast": .number(0.08),
                        "vibrance": .number(0.1)
                    ]
                ),
                SurveyStyleOp(
                    op: "splittoning",
                    params: [
                        "shadow_hue": .number(0.6),
                        "shadow_saturation": .number(0.08),
                        "highlight_hue": .number(0.12),
                        "highlight_saturation": .number(0.14),
                        "balance": .number(0.55)
                    ]
                ),
                SurveyStyleOp(
                    op: "sharpen",
                    params: [
                        "amount": .number(0.2),
                        "threshold": .number(0.45)
                    ]
                )
            ]
        ),
        SurveyCuratedStyle(
            slug: "crisp-bw",
            name: "Crisp Black & White",
            description: "Neutral monochrome with local contrast, crisp sharpening and fine grain.",
            sceneTags: ["bw", "portrait", "editorial"],
            skinWeight: 0.45,
            normalizesTemperature: true,
            ops: [
                SurveyStyleOp(
                    op: "exposure",
                    params: [
                        "exposure": .number(0.05)
                    ]
                ),
                SurveyStyleOp(
                    op: "monochrome",
                    params: [
                        "a": .number(0.0),
                        "b": .number(0.0)
                    ]
                ),
                SurveyStyleOp(
                    op: "colorbalancergb",
                    params: [
                        "contrast": .number(0.18)
                    ]
                ),
                SurveyStyleOp(
                    op: "contrastntexture",
                    params: [
                        "gain_coarse": .number(1.08),
                        "gain_fine": .number(1.06)
                    ]
                ),
                SurveyStyleOp(
                    op: "sharpen",
                    params: [
                        "amount": .number(0.35),
                        "threshold": .number(0.35)
                    ]
                ),
                SurveyStyleOp(
                    op: "grain",
                    params: [
                        "strength": .number(14.0),
                        "scale": .number(1600.0),
                        "midtones_bias": .number(1.0)
                    ]
                )
            ]
        ),
        SurveyCuratedStyle(
            slug: "moody-cinema",
            name: "Moody Cinema",
            description: "Low-key contrast, cool shadows, warm highlights and a subtle vignette.",
            sceneTags: ["night", "portrait", "editorial"],
            skinWeight: 0.5,
            normalizesTemperature: true,
            ops: [
                SurveyStyleOp(
                    op: "exposure",
                    params: [
                        "exposure": .number(-0.15)
                    ]
                ),
                SurveyStyleOp(
                    op: "colorbalancergb",
                    params: [
                        "contrast": .number(0.22),
                        "brilliance_shadows": .number(-0.06),
                        "brilliance_highlights": .number(0.04),
                        "saturation_global": .number(-0.08),
                        "chroma_shadows": .number(-0.1)
                    ]
                ),
                SurveyStyleOp(
                    op: "splittoning",
                    params: [
                        "shadow_hue": .number(0.6),
                        "shadow_saturation": .number(0.12),
                        "highlight_hue": .number(0.11),
                        "highlight_saturation": .number(0.1),
                        "balance": .number(0.5)
                    ]
                ),
                SurveyStyleOp(
                    op: "vignette",
                    params: [
                        "scale": .number(75.0),
                        "falloff_scale": .number(55.0),
                        "brightness": .number(-1.0)
                    ]
                ),
                SurveyStyleOp(
                    op: "grain",
                    params: [
                        "strength": .number(18.0),
                        "scale": .number(1400.0),
                        "midtones_bias": .number(0.8)
                    ]
                )
            ]
        ),
        SurveyCuratedStyle(
            slug: "bright-airy",
            name: "Bright & Airy",
            description: "Open shadows, lifted exposure and gentle contrast for luminous portraits.",
            sceneTags: ["portrait", "landscape", "editorial"],
            skinWeight: 0.55,
            normalizesTemperature: true,
            ops: [
                SurveyStyleOp(
                    op: "exposure",
                    params: [
                        "exposure": .number(0.35)
                    ]
                ),
                SurveyStyleOp(
                    op: "toneequal",
                    params: [
                        "ev": .numbers([0.12, 0.12, 0.1, 0.08, 0.05, 0.02, 0.0, 0.0, 0.0])
                    ]
                ),
                SurveyStyleOp(
                    op: "colorbalancergb",
                    params: [
                        "contrast": .number(0.06),
                        "brilliance_highlights": .number(0.08),
                        "vibrance": .number(0.1),
                        "saturation_global": .number(0.04)
                    ]
                ),
                SurveyStyleOp(
                    op: "sharpen",
                    params: [
                        "amount": .number(0.18),
                        "threshold": .number(0.5)
                    ]
                )
            ]
        ),
        SurveyCuratedStyle(
            slug: "golden-hour",
            name: "Golden Hour",
            description: "Warm highlight tint, gentle sky density and soft halation bloom.",
            sceneTags: ["golden", "landscape", "portrait"],
            skinWeight: 0.5,
            normalizesTemperature: true,
            ops: [
                SurveyStyleOp(
                    op: "exposure",
                    params: [
                        "exposure": .number(0.1)
                    ]
                ),
                SurveyStyleOp(
                    op: "colorbalancergb",
                    params: [
                        "highlights_Y": .number(0.04),
                        "highlights_C": .number(0.05),
                        "highlights_H": .number(42.0),
                        "midtones_C": .number(0.04),
                        "midtones_H": .number(38.0),
                        "vibrance": .number(0.16),
                        "contrast": .number(0.1)
                    ]
                ),
                SurveyStyleOp(
                    op: "splittoning",
                    params: [
                        "shadow_hue": .number(0.64),
                        "shadow_saturation": .number(0.06),
                        "highlight_hue": .number(0.12),
                        "highlight_saturation": .number(0.18),
                        "balance": .number(0.6)
                    ]
                ),
                SurveyStyleOp(
                    op: "graduatednd",
                    params: [
                        "density": .number(0.6),
                        "hardness": .number(30.0),
                        "rotation": .number(10.0),
                        "offset": .number(35.0)
                    ]
                ),
                SurveyStyleOp(
                    op: "halation",
                    params: [
                        "halation_strength": .number(0.25),
                        "bloom_strength": .number(0.1),
                        "threshold": .number(0.82),
                        "halation_radius": .number(10.0),
                        "halation_hue": .number(14.0),
                        "bloom_radius": .number(20.0)
                    ]
                )
            ]
        ),
        SurveyCuratedStyle(
            slug: "vivid-landscape",
            name: "Vivid Landscape",
            description: "Punchy greens and blues, crisp texture and a subtle corner vignette.",
            sceneTags: ["landscape", "golden"],
            skinWeight: 0.25,
            normalizesTemperature: true,
            ops: [
                SurveyStyleOp(
                    op: "exposure",
                    params: [
                        "exposure": .number(0.05)
                    ]
                ),
                SurveyStyleOp(
                    op: "colorbalancergb",
                    params: [
                        "contrast": .number(0.16),
                        "vibrance": .number(0.25),
                        "saturation_global": .number(0.06),
                        "brilliance_shadows": .number(0.05)
                    ]
                ),
                SurveyStyleOp(
                    op: "colorequal",
                    params: [
                        "sat": .numbers([1.05, 1.04, 1.05, 1.1, 1.06, 1.08, 1.0, 1.0])
                    ]
                ),
                SurveyStyleOp(
                    op: "contrastntexture",
                    params: [
                        "gain_coarse": .number(1.06),
                        "gain_fine": .number(1.04)
                    ]
                ),
                SurveyStyleOp(
                    op: "sharpen",
                    params: [
                        "amount": .number(0.4),
                        "threshold": .number(0.35)
                    ]
                ),
                SurveyStyleOp(
                    op: "vignette",
                    params: [
                        "scale": .number(85.0),
                        "falloff_scale": .number(45.0),
                        "brightness": .number(-1.0)
                    ]
                )
            ]
        ),
        SurveyCuratedStyle(
            slug: "film-matte",
            name: "Film Matte",
            description: "Lifted toe, rolled shoulder, soft halation and tactile grain for a matte print look.",
            sceneTags: ["editorial", "portrait", "golden", "night"],
            skinWeight: 0.5,
            normalizesTemperature: true,
            ops: [
                SurveyStyleOp(
                    op: "exposure",
                    params: [
                        "exposure": .number(0.02)
                    ]
                ),
                SurveyStyleOp(
                    op: "colorbalancergb",
                    params: [
                        "contrast": .number(0.1),
                        "brilliance_shadows": .number(0.1),
                        "saturation_global": .number(-0.1),
                        "chroma_global": .number(0.04)
                    ]
                ),
                SurveyStyleOp(
                    op: "curves",
                    params: [
                        "luma": .numbers([0.03, 0.1, 0.2, 0.33, 0.5, 0.66, 0.78, 0.87, 0.94])
                    ]
                ),
                SurveyStyleOp(
                    op: "halation",
                    params: [
                        "halation_strength": .number(0.18),
                        "bloom_strength": .number(0.12),
                        "threshold": .number(0.8),
                        "halation_radius": .number(14.0),
                        "halation_hue": .number(16.0),
                        "bloom_radius": .number(26.0)
                    ]
                ),
                SurveyStyleOp(
                    op: "grain",
                    params: [
                        "strength": .number(22.0),
                        "scale": .number(1200.0),
                        "midtones_bias": .number(0.9)
                    ]
                ),
                SurveyStyleOp(
                    op: "vignette",
                    params: [
                        "scale": .number(82.0),
                        "falloff_scale": .number(50.0),
                        "brightness": .number(-1.0)
                    ]
                )
            ]
        )
    ]

    /// WHY: the CLI escape option (`none`) keeps the current look, so it is never a stand-in style.
    public static let escapeSlug = "none"
    public static let defaultSlug = "clean-natural"

    /// Look up a curated style by its CLI slug; nil for an unknown slug or the `none` escape.
    public static func style(forSlug slug: String) -> SurveyCuratedStyle? {
        guard slug != escapeSlug else { return nil }
        return all.first { $0.slug == slug }
    }
}

/// MARK: - Curated Style Op Planning (P22-C)

/// Foundation-only snapshot of one live pipeline op the curated-style planner reasons about.
/// WHY: the engine keys layers by `(op, instance)` and rejects any duplicate pair
/// WHY: (`[LAYER_DAG_DUPLICATE_PRIORITY]`), while `pullFromEngine()` round-trips every param
/// WHY: through FP32. Keeping slot selection and retirement pure lets the survey gate prove both
/// WHY: contracts in a compiled harness without AppKit or Metal.
public struct CuratedStyleOpSlot: Equatable, Sendable {
    public var op: String
    public var instance: Int
    public var enabled: Bool
    public var masked: Bool
    /// Live scalar/array values of the params a curated style may declare.
    public var params: [String: SurveyStyleParam]

    public init(
        op: String,
        instance: Int,
        enabled: Bool = true,
        masked: Bool = false,
        params: [String: SurveyStyleParam] = [:]
    ) {
        self.op = op
        self.instance = instance
        self.enabled = enabled
        self.masked = masked
        self.params = params
    }
}

/// Foundation-only plan for one curated-style apply: index-aligned in-place edits for the live op
/// list plus the new global (unmasked) ops to append after it.
public struct CuratedStyleApplyPlan: Equatable, Sendable {
    public struct Edit: Equatable, Sendable {
        public var index: Int
        public var disable: Bool
        public var enable: Bool
        public var removeParams: [String]
        public var setParams: [String: SurveyStyleParam]

        public init(
            index: Int,
            disable: Bool = false,
            enable: Bool = false,
            removeParams: [String] = [],
            setParams: [String: SurveyStyleParam] = [:]
        ) {
            self.index = index
            self.disable = disable
            self.enable = enable
            self.removeParams = removeParams
            self.setParams = setParams
        }
    }

    public var edits: [Edit]
    public var appended: [CuratedStyleOpSlot]

    public init(edits: [Edit] = [], appended: [CuratedStyleOpSlot] = []) {
        self.edits = edits
        self.appended = appended
    }
}

/// Pure op planner behind `PipeDocument.applyCuratedStyle(slug:)`.
public enum CuratedStyleOpPlanner {
    /// FP32 round-trip tolerance: `pullFromEngine()` turns every Double into a Float, so exact
    /// `Double ==` misreads a still-installed style as uninstalled and skips retirement.
    public static let paramTolerance: Double = 1e-4

    /// Float32-safe match of one declared style param against a live value.
    public static func matches(_ declared: SurveyStyleParam, _ actual: SurveyStyleParam?) -> Bool {
        switch (declared, actual) {
        case let (.number(expected), .number(got)?):
            return abs(expected - got) <= paramTolerance
        case let (.numbers(expected), .numbers(got)?):
            guard expected.count == got.count else { return false }
            return zip(expected, got).allSatisfy { abs($0 - $1) <= paramTolerance }
        default:
            return false
        }
    }

    /// Index of the unmasked global slot a style op owns: instance 0 when it is unmasked, else the
    /// lowest unmasked instance of that op. A masked instance belongs to an imported grade and is
    /// never a style target; nil means the style op must be appended on `nextInstance(for:in:)`.
    public static func reuseIndex(for op: String, in slots: [CuratedStyleOpSlot]) -> Int? {
        if let zero = slots.firstIndex(where: { $0.op == op && $0.instance == 0 && !$0.masked }) {
            return zero
        }
        var best: (index: Int, instance: Int)?
        for (index, slot) in slots.enumerated() where slot.op == op && !slot.masked {
            if best == nil || slot.instance < best!.instance {
                best = (index, slot.instance)
            }
        }
        return best?.index
    }

    /// Lowest instance number unused by EVERY op of this name — masked layers included, so a masked
    /// `exposure#0` can never be shadowed by a duplicate `exposure#0`.
    public static func nextInstance(for op: String, in slots: [CuratedStyleOpSlot]) -> Int {
        let used = Set(slots.filter { $0.op == op }.map(\.instance))
        var instance = 0
        while used.contains(instance) { instance += 1 }
        return instance
    }

    /// Index of the live op the retired style owns: first the unmasked instance whose declared
    /// params still match (float32-safe), else the first unmasked op of that name because a user
    /// slider tweak breaks the value match while the style still owns the slot. Masked layers are
    /// never style-owned, so an imported masked grade always survives a style switch.
    public static func ownedIndex(for entry: SurveyStyleOp, in slots: [CuratedStyleOpSlot]) -> Int? {
        if let matched = slots.firstIndex(where: { slot in
            slot.op == entry.op && slot.enabled && !slot.masked
                && entry.params.allSatisfy { key, value in matches(value, slot.params[key]) }
        }) {
            return matched
        }
        return slots.firstIndex { $0.op == entry.op && !$0.masked }
    }

    /// Plan one `applyCuratedStyle(slug:)`: retire the previous look when the slug changes, then
    /// install every declared op on its global unmasked slot.
    public static func applyPlan(
        style: SurveyCuratedStyle,
        previous: SurveyCuratedStyle?,
        slots: [CuratedStyleOpSlot]
    ) -> CuratedStyleApplyPlan {
        var working = slots
        var edits: [CuratedStyleApplyPlan.Edit] = []
        var appended: [CuratedStyleOpSlot] = []

        func editIndex(for slotIndex: Int) -> Int {
            if let existing = edits.firstIndex(where: { $0.index == slotIndex }) { return existing }
            edits.append(CuratedStyleApplyPlan.Edit(index: slotIndex))
            return edits.count - 1
        }

        if let previous, previous.slug != style.slug {
            for entry in previous.ops {
                guard let idx = ownedIndex(for: entry, in: working) else { continue }
                if let nextEntry = style.ops.first(where: { $0.op == entry.op }) {
                    let remove = entry.params.keys.filter { nextEntry.params[$0] == nil }.sorted()
                    guard !remove.isEmpty else { continue }
                    let e = editIndex(for: idx)
                    edits[e].removeParams = Array(Set(edits[e].removeParams).union(remove)).sorted()
                    for key in remove { working[idx].params.removeValue(forKey: key) }
                } else {
                    let e = editIndex(for: idx)
                    edits[e].disable = true
                    let remove = entry.params.keys.sorted()
                    edits[e].removeParams = Array(Set(edits[e].removeParams).union(remove)).sorted()
                    working[idx].enabled = false
                    for key in remove { working[idx].params.removeValue(forKey: key) }
                }
            }
        }

        for entry in style.ops {
            if let idx = reuseIndex(for: entry.op, in: working) {
                let e = editIndex(for: idx)
                edits[e].enable = true
                for (key, value) in entry.params { edits[e].setParams[key] = value }
                working[idx].enabled = true
                for (key, value) in entry.params { working[idx].params[key] = value }
            } else {
                let instance = nextInstance(for: entry.op, in: working)
                let slot = CuratedStyleOpSlot(
                    op: entry.op, instance: instance, enabled: true, masked: false, params: entry.params
                )
                working.append(slot)
                appended.append(slot)
            }
        }
        return CuratedStyleApplyPlan(edits: edits, appended: appended)
    }
}

/// MARK: - Interactive Scrub Gate (P22-C)

/// Named-holder gate that pauses background decisional inference while any live gesture renders
/// RAW frames. Named holders (not a reference count) keep the repeated gesture-start callbacks of
/// the canvas scroll/speed-edit paths idempotent, keep overlapping gestures from resuming
/// inference under a still-live drag, and expose a reset that clears every holder so a cancelled
/// gesture can never leave the gate stuck active.
public struct SurveyScrubGate: Equatable, Sendable {
    public private(set) var holders: Set<String> = []

    public init() {}

    public var isActive: Bool { !holders.isEmpty }

    /// Insert a holder; returns true when this call newly added it (repeats are idempotent).
    @discardableResult
    public mutating func begin(_ holder: String) -> Bool {
        holders.insert(holder).inserted
    }

    /// Remove a holder; returns true when this call released the last one.
    @discardableResult
    public mutating func end(_ holder: String) -> Bool {
        guard holders.remove(holder) != nil else { return false }
        return holders.isEmpty
    }

    /// Drop every holder; returns true when the gate had been active.
    @discardableResult
    public mutating func reset() -> Bool {
        guard !holders.isEmpty else { return false }
        holders.removeAll()
        return true
    }
}

/// MARK: - Survey Decisional Refresh Gate (P24-D1)

/// Dedup and staleness gate for the live Survey Mode shoot.cull refresh.
/// WHY: Survey Mode retriggers on warm-state, photo-set and mode-entry transitions, so a monotonic
/// WHY: generation plus the loaded/failed path sets keep one in-flight cull per shoot URL set, drop a
/// WHY: response that lands after the shoot changed, and stop DECISION_PAUSED/permanent failures
/// WHY: from becoming a retry loop while still allowing a paused cull to retry once .warm returns.
public struct SurveyDecisionalRefreshGate: Equatable, Sendable {
    public private(set) var generation: UInt64 = 0
    public private(set) var inFlightGeneration: UInt64?
    public private(set) var inFlightPaths: [String] = []
    public private(set) var loadedPaths: [String] = []
    public private(set) var failedPaths: [String] = []

    public init() {}

    /// True while a cull for some shoot URL set is running.
    public var isInFlight: Bool { inFlightGeneration != nil }

    /// Begin a refresh for paths; nil when the set is empty, already loaded, already failed, or
    /// WHY: the same set is already in flight. A new shoot set supersedes an older in-flight cull.
    public mutating func begin(paths: [String]) -> UInt64? {
        guard !paths.isEmpty else { return nil }
        guard loadedPaths != paths, failedPaths != paths else { return nil }
        guard !(inFlightGeneration != nil && inFlightPaths == paths) else { return nil }
        generation &+= 1
        inFlightGeneration = generation
        inFlightPaths = paths
        return generation
    }

    /// Commit a successful report only while its generation is current and the shoot set still
    /// WHY: matches; a telemetry-only report never marks the set loaded.
    public mutating func finishSuccess(generation: UInt64, paths: [String], currentPaths: [String], hasDecisional: Bool) -> Bool {
        if inFlightGeneration == generation {
            inFlightGeneration = nil
            inFlightPaths = []
        }
        guard generation == self.generation, currentPaths == paths, hasDecisional else { return false }
        loadedPaths = paths
        failedPaths = []
        return true
    }

    /// Record a failed cull. A paused inference leaves the set unmarked so the
    /// WHY: next .warm transition may retry it; a permanent failure marks the set until re-armed.
    @discardableResult
    public mutating func finishFailure(generation: UInt64, paths: [String], paused: Bool, currentPaths: [String]) -> Bool {
        if inFlightGeneration == generation {
            inFlightGeneration = nil
            inFlightPaths = []
        }
        guard generation == self.generation, currentPaths == paths else { return false }
        if !paused { failedPaths = paths }
        return true
    }

    /// WHY: a stale failure must never reach the caller callback, so notification is gated
    /// WHY: on the exact commit verdict finishFailure returned for this generation.
    public static func shouldNotifyFailure(committed: Bool) -> Bool { committed }

    /// Drop any in-flight completion and forbid it from committing.
    /// WHY: loaded state describes frames the disappearing view no longer holds, so keeping
    /// WHY: it would strand a reopened shoot on telemetry_only with no retrigger path.
    public mutating func cancel() {
        generation &+= 1
        inFlightGeneration = nil
        inFlightPaths = []
        loadedPaths = []
        failedPaths = []
    }

    /// Re-arm a permanently failed set (the operator re-entered Survey Mode / re-warmed the model).
    public mutating func clearFailure() {
        failedPaths = []
    }
}

/// WHY: per-directory cull envelopes must merge into ONE report before a single reconcile,
/// WHY: otherwise reconciling each envelope against the whole shoot appends the other
/// WHY: directories as telemetry copies and duplicates every frame id.
public func mergeCullReportDatas(_ datas: [Data]) -> Data? {
    var items: [Any] = []
    for data in datas {
        guard let object = try? JSONSerialization.jsonObject(with: data),
              let dict = object as? [String: Any],
              let list = dict["items"] as? [Any] else { return nil }
        items.append(contentsOf: list)
    }
    guard let merged = try? JSONSerialization.data(withJSONObject: ["items": items]) else { return nil }
    return merged
}

