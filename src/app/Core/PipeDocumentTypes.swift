import Foundation
import AppKit

/// MARK: - Prototype & Comparison Enums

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


/// Mutually exclusive canvas interaction modes: the canvas has exactly one gesture owner at a
/// time. Display toggles (compare mode, hold-original, zoom, pan) are orthogonal and stay separate.
public enum CanvasInteractionMode: String, CaseIterable, Sendable, Equatable {
    /// No interaction tool: drag pans, double-click fits / 1:1, scroll zooms.
    case none        = "none"
    /// On-canvas crop rectangle; the crop op edits while panning stays live.
    case crop        = "crop"
    /// Click places an AI mask pin (+1 subject / option-click -1).
    case maskPick    = "maskPick"
    /// Vertical / radial scrub drives the armed Speed Edit parameter.
    case directScrub = "directScrub"
}

/// MARK: - Speed Edit Parameter Descriptor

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

/// MARK: - Lossless Pipeline Op Instance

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

/// MARK: - Filmstrip & Culling Photo Item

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

/// MARK: - Concurrency Helpers

struct UncheckedSendablePointer: @unchecked Sendable {
    let pointer: UnsafeMutableRawPointer
}

struct BackgroundPhotoProbe: Sendable {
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

/// MARK: - P18 Track C — Live GPU Pro Scope Metrics Snapshot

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