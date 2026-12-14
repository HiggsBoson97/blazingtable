import Foundation

// MARK: - Sendable JSON Value

public enum JSONVal: Equatable, Sendable {
    case bool(Bool)
    case int(Int)
    case double(Double)
    case string(String)
    case array([JSONVal])
    case object([String: JSONVal])
    case null

    public var boolValue: Bool? {
        switch self {
        case .bool(let b): return b
        case .int(let i): return i != 0
        default: return nil
        }
    }

    public var intValue: Int? {
        switch self {
        case .int(let i): return i
        case .double(let d): return Int(d.rounded())
        case .bool(let b): return b ? 1 : 0
        default: return nil
        }
    }

    public var doubleValue: Double? {
        switch self {
        case .double(let d): return d
        case .int(let i): return Double(i)
        case .bool(let b): return b ? 1.0 : 0.0
        default: return nil
        }
    }

    public var stringValue: String? {
        if case .string(let s) = self { return s }
        return nil
    }

    public var arrayValue: [JSONVal]? {
        if case .array(let a) = self { return a }
        return nil
    }

    public var objectValue: [String: JSONVal]? {
        if case .object(let o) = self { return o }
        return nil
    }

    /// Contract name for the Foundation projection used when writing JSON to the engine.
    public func toAny() -> Any { toFoundationObject() }

    /// Contract name for the recursive JSON projection used when reading engine state.
    public static func fromAny(_ any: Any) -> JSONVal { fromFoundationObject(any) }

    public func toFoundationObject() -> Any {
        switch self {
        case .bool(let b): return NSNumber(value: b)
        case .int(let i): return NSNumber(value: i)
        case .double(let d): return NSNumber(value: d.isFinite ? d : 0.0)
        case .string(let s): return s
        case .array(let arr): return arr.map { $0.toFoundationObject() }
        case .object(let dict):
            var out = [String: Any](minimumCapacity: dict.count)
            for (k, v) in dict {
                out[k] = v.toFoundationObject()
            }
            return out
        case .null: return NSNull()
        }
    }

    public static func fromFoundationObject(_ any: Any) -> JSONVal {
        if any is NSNull { return .null }
        if let s = any as? String { return .string(s) }
        if let num = any as? NSNumber {
            if CFGetTypeID(num) == CFBooleanGetTypeID() {
                return .bool(num.boolValue)
            }
            let objCType = String(cString: num.objCType)
            if objCType == "f" || objCType == "d" {
                return .double(num.doubleValue)
            }
            return .int(num.intValue)
        }
        if let arr = any as? [Any] {
            return .array(arr.map { fromFoundationObject($0) })
        }
        if let dict = any as? [String: Any] {
            var out = [String: JSONVal](minimumCapacity: dict.count)
            for (k, v) in dict {
                out[k] = fromFoundationObject(v)
            }
            return .object(out)
        }
        return .null
    }

    public func toJSONString(pretty: Bool = false) -> String? {
        let obj = toFoundationObject()
        guard JSONSerialization.isValidJSONObject(obj) else { return nil }
        let opts: JSONSerialization.WritingOptions = pretty ? [.prettyPrinted, .sortedKeys] : [.sortedKeys]
        guard let data = try? JSONSerialization.data(withJSONObject: obj, options: opts) else { return nil }
        return String(data: data, encoding: .utf8)
    }

    public static func parseJSON(_ text: String) -> JSONVal? {
        guard let data = text.data(using: .utf8),
              let obj = try? JSONSerialization.jsonObject(with: data, options: [.fragmentsAllowed]) else {
            return nil
        }
        return fromFoundationObject(obj)
    }
}

// MARK: - Intent Category

public enum IntentCategory: String, CaseIterable, Identifiable, Sendable {
    case light    = "Light"
    case color    = "Color"
    case tone     = "Tone"
    case detailAI = "Detail & AI"
    case optics   = "Optics"
    case creative = "Creative"

    public var id: String { rawValue }

    public var displayName: String { rawValue }

    /// Contract name for the SF Symbol shown in intent tabs and palettes.
    public var symbol: String { symbolName }

    public var symbolName: String {
        switch self {
        case .light:    return "sun.max"
        case .color:    return "paintpalette"
        case .tone:     return "slider.horizontal.below.square.filled.and.square"
        case .detailAI: return "sparkles"
        case .optics:   return "camera.aperture"
        case .creative: return "wand.and.stars"
        }
    }
}

// MARK: - Parameter & Module Specifications

public enum ParamKind: Equatable, Sendable {
    case slider
    case toggle
    case choice([(String, Int)])
    case stringPath
    case evBands9
    case hsl8

    public static func == (lhs: ParamKind, rhs: ParamKind) -> Bool {
        switch (lhs, rhs) {
        case (.slider, .slider),
             (.toggle, .toggle),
             (.stringPath, .stringPath),
             (.evBands9, .evBands9),
             (.hsl8, .hsl8):
            return true
        case (.choice(let a), .choice(let b)):
            guard a.count == b.count else { return false }
            return zip(a, b).allSatisfy { $0.0 == $1.0 && $0.1 == $1.1 }
        default:
            return false
        }
    }
}

/// Semantic track gradient for a slider, resolved to concrete `Color`s by the view layer so
/// `ParamSpec` stays a trivially `Sendable` value type with no UI framework dependency.
public enum SliderGradient: String, Sendable {
    case temp
    case tint
    case saturation
    case exposure
}

public struct ParamSpec: Identifiable, Equatable, Sendable {
    public let id: String
    public let label: String
    public let min: Double
    public let max: Double
    public let defaultValue: Double
    public let unit: String
    public let precision: Int
    public let kind: ParamKind
    public let gradient: SliderGradient?

    public init(
        id: String,
        label: String,
        min: Double = 0.0,
        max: Double = 1.0,
        defaultValue: Double = 0.0,
        unit: String = "",
        precision: Int = 2,
        kind: ParamKind = .slider,
        gradient: SliderGradient? = nil
    ) {
        self.id = id
        self.label = label
        self.min = min
        self.max = max
        self.defaultValue = defaultValue
        self.unit = unit
        self.precision = precision
        self.kind = kind
        self.gradient = gradient
    }
}

public struct OpPreset: Identifiable, Equatable, Sendable {
    public let id: String
    public let name: String
    public let params: [String: JSONVal]

    public init(id: String, name: String, params: [String: JSONVal]) {
        self.id = id
        self.name = name
        self.params = params
    }
}

public struct ModuleSpec: Identifiable, Equatable, Sendable {
    public var id: String { op }
    public let op: String
    public let displayName: String
    public let technicalName: String
    public let category: IntentCategory
    public let tier: Int
    public let summary: String
    public let synonyms: [String]
    public let supportsMask: Bool
    public let supportsMultiInstance: Bool
    public let params: [ParamSpec]
    public let presets: [OpPreset]

    public init(
        op: String,
        displayName: String,
        technicalName: String,
        category: IntentCategory,
        tier: Int,
        summary: String,
        synonyms: [String] = [],
        supportsMask: Bool = false,
        supportsMultiInstance: Bool = false,
        params: [ParamSpec] = [],
        presets: [OpPreset] = []
    ) {
        self.op = op
        self.displayName = displayName
        self.technicalName = technicalName
        self.category = category
        self.tier = tier
        self.summary = summary
        self.synonyms = synonyms
        self.supportsMask = supportsMask
        self.supportsMultiInstance = supportsMultiInstance
        self.params = params
        self.presets = presets
    }
}

// MARK: - Complete 46 Native Metal IOP Catalog

public enum ModuleCatalog {
    public static let all: [ModuleSpec] = [
        // ═══════════════════════════════════════════════════════════════
        // TIER 1 — Core 8 Everyday Darkroom Controls
        // ═══════════════════════════════════════════════════════════════
        ModuleSpec(
            op: "exposure",
            displayName: "Exposure",
            technicalName: "exposure",
            category: .light,
            tier: 1,
            summary: "Set overall scene brightness in stops and anchor the black point.",
            synonyms: ["brightness", "stops", "ev", "black level", "dodge", "burn", "light"],
            supportsMask: true,
            supportsMultiInstance: true,
            params: [
                ParamSpec(id: "exposure", label: "Exposure", min: -5.0, max: 5.0, defaultValue: 0.0, unit: " EV", precision: 2),
                ParamSpec(id: "black", label: "Black Level", min: -0.1, max: 0.1, defaultValue: 0.0, unit: "", precision: 4),
                ParamSpec(id: "compensate_exposure_bias", label: "Compensate Camera Bias", defaultValue: 0, kind: .toggle),
                ParamSpec(id: "compensate_hilite_pres", label: "Highlight Protection", defaultValue: 1, kind: .toggle)
            ],
            presets: [
                OpPreset(id: "exp_bright", name: "+0.5 EV Lift", params: ["exposure": .double(0.5), "black": .double(0.0)]),
                OpPreset(id: "exp_moody", name: "-0.7 EV Moody", params: ["exposure": .double(-0.7), "black": .double(0.004)]),
                OpPreset(id: "exp_reset", name: "Neutral", params: ["exposure": .double(0.0), "black": .double(0.0)])
            ]
        ),

        ModuleSpec(
            op: "channelmixerrgb",
            displayName: "White Balance & Color",
            technicalName: "channelmixerrgb (Color Calibration)",
            category: .color,
            tier: 1,
            summary: "Modern CAT16 white balance, temperature, tint, and gamut compression.",
            synonyms: ["white balance", "wb", "temperature", "kelvin", "tint", "color calibration", "cat16", "warmth", "cool"],
            supportsMask: true,
            supportsMultiInstance: false,
            params: [
                ParamSpec(id: "temperature", label: "Temperature", min: 2000.0, max: 12000.0, defaultValue: 5003.0, unit: " K", precision: 0),
                ParamSpec(id: "illuminant", label: "Illuminant", defaultValue: 5, kind: .choice([
                    ("As Shot", 5), ("Daylight (D)", 1), ("Blackbody", 2), ("Custom", 4), ("Invalid/Bypass", 0)
                ])),
                ParamSpec(id: "adaptation", label: "CAT Adaptation", defaultValue: 1, kind: .choice([
                    ("Linear Bradford", 0), ("CAT16", 1), ("XYZ", 2), ("None", 3)
                ])),
                ParamSpec(id: "gamut", label: "Gamut Compression", min: 0.0, max: 5.0, defaultValue: 1.0, precision: 2),
                ParamSpec(id: "x", label: "Chromaticity X", min: 0.15, max: 0.65, defaultValue: 0.3127, precision: 4),
                ParamSpec(id: "y", label: "Chromaticity Y", min: 0.15, max: 0.65, defaultValue: 0.3290, precision: 4),
                ParamSpec(id: "clip", label: "Clip Negatives", defaultValue: 1, kind: .toggle)
            ],
            presets: [
                OpPreset(id: "wb_daylight", name: "Daylight 5500K", params: ["temperature": .double(5500.0), "illuminant": .int(1)]),
                OpPreset(id: "wb_golden", name: "Golden Hour 6500K", params: ["temperature": .double(6500.0), "illuminant": .int(1)]),
                OpPreset(id: "wb_tungsten", name: "Tungsten 3200K", params: ["temperature": .double(3200.0), "illuminant": .int(2)])
            ]
        ),

        ModuleSpec(
            op: "agx",
            displayName: "Filmic Tone (AgX)",
            technicalName: "agx",
            category: .tone,
            tier: 1,
            summary: "Scene-referred AgX tone mapper with smooth highlight rolloff and natural saturation.",
            synonyms: ["tone mapper", "filmic", "contrast", "highlights", "rolloff", "dynamic range", "hdr", "look"],
            supportsMask: false,
            supportsMultiInstance: false,
            params: [
                ParamSpec(id: "curve_contrast_around_pivot", label: "Contrast", min: 1.0, max: 5.0, defaultValue: 2.65, precision: 2),
                ParamSpec(id: "range_white_relative_ev", label: "White Relative EV", min: 2.0, max: 14.0, defaultValue: 6.5, unit: " EV", precision: 2),
                ParamSpec(id: "range_black_relative_ev", label: "Black Relative EV", min: -16.0, max: -2.0, defaultValue: -10.0, unit: " EV", precision: 2),
                ParamSpec(id: "look_brightness", label: "Brightness", min: 0.5, max: 1.6, defaultValue: 1.0, precision: 2),
                ParamSpec(id: "look_saturation", label: "Look Saturation", min: 0.0, max: 1.8, defaultValue: 1.0, precision: 2),
                ParamSpec(id: "look_lift", label: "Lift", min: -0.2, max: 0.2, defaultValue: 0.0, precision: 3),
                ParamSpec(id: "look_slope", label: "Slope", min: 0.5, max: 1.6, defaultValue: 1.0, precision: 2),
                ParamSpec(id: "curve_toe_power", label: "Shadow Toe", min: 0.5, max: 4.0, defaultValue: 1.15, precision: 2),
                ParamSpec(id: "curve_shoulder_power", label: "Highlight Shoulder", min: 1.0, max: 6.0, defaultValue: 3.3, precision: 2),
                ParamSpec(id: "look_original_hue_mix_ratio", label: "Hue Preservation", min: 0.0, max: 1.0, defaultValue: 0.70, precision: 2),
                ParamSpec(id: "look_chroma_gain_limit", label: "Chroma Ceiling", min: 0.0, max: 2.0, defaultValue: 0.25, precision: 2),
                ParamSpec(id: "base_primaries", label: "Base Primaries", min: 0, max: 2, defaultValue: 1, precision: 0, kind: .choice([("Rec2020 (AgX)", 1), ("Rec709 / sRGB", 2)])),
                ParamSpec(id: "curve_gamma", label: "Curve Gamma", min: 1.5, max: 3.0, defaultValue: 2.2, precision: 2)
            ],
            presets: [
                OpPreset(id: "agx_natural", name: "Natural", params: ["curve_contrast_around_pivot": .double(2.6), "look_saturation": .double(1.0)]),
                OpPreset(id: "agx_punchy", name: "Punchy Editorial", params: ["curve_contrast_around_pivot": .double(3.25), "look_saturation": .double(1.12), "curve_toe_power": .double(1.8)]),
                OpPreset(id: "agx_soft", name: "Soft Cinema", params: ["curve_contrast_around_pivot": .double(2.1), "look_lift": .double(0.02), "curve_shoulder_power": .double(2.6)])
            ]
        ),

        ModuleSpec(
            op: "toneequal",
            displayName: "Shadows & Highlights",
            technicalName: "toneequal (Tone Equalizer)",
            category: .light,
            tier: 1,
            summary: "9-zone edge-preserving shadow lift and highlight recovery without halos.",
            synonyms: ["shadows", "highlights", "blacks", "whites", "zones", "hdr", "recovery", "dodge and burn", "dynamic range"],
            supportsMask: true,
            supportsMultiInstance: false,
            params: [
                ParamSpec(id: "ev", label: "9-Zone EV Curve", min: -2.0, max: 2.0, defaultValue: 0.0, unit: " EV", precision: 2, kind: .evBands9),
                ParamSpec(id: "smoothing", label: "Zone Smoothing", min: 0.5, max: 3.0, defaultValue: 1.41, precision: 2),
                ParamSpec(id: "feathering", label: "Edge Feathering", min: 0.1, max: 4.0, defaultValue: 1.0, precision: 2),
                ParamSpec(id: "exposure_boost", label: "Mask Exposure Bias", min: -4.0, max: 4.0, defaultValue: 0.0, unit: " EV", precision: 2)
            ],
            presets: [
                OpPreset(id: "te_compress", name: "Compress Dynamic Range", params: [
                    "ev": .array([.double(0.6), .double(0.8), .double(0.5), .double(0.1), .double(0.0), .double(-0.1), .double(-0.5), .double(-0.8), .double(-0.9)])
                ]),
                OpPreset(id: "te_shadow_lift", name: "Gentle Shadow Lift", params: [
                    "ev": .array([.double(0.45), .double(0.65), .double(0.4), .double(0.1), .double(0.0), .double(0.0), .double(0.0), .double(0.0), .double(0.0)])
                ]),
                OpPreset(id: "te_highlight_save", name: "Highlight Recovery", params: [
                    "ev": .array([.double(0.0), .double(0.0), .double(0.0), .double(0.0), .double(0.0), .double(-0.2), .double(-0.6), .double(-1.0), .double(-1.2)])
                ])
            ]
        ),

        ModuleSpec(
            op: "colorbalancergb",
            displayName: "Color Grading",
            technicalName: "colorbalancergb (Color Balance RGB)",
            category: .color,
            tier: 1,
            summary: "Perceptual vibrance, saturation, contrast, and 4-way shadow/mid/highlight color wheels.",
            synonyms: ["vibrance", "saturation", "contrast", "color wheels", "grading", "lift gamma gain", "chroma", "skin", "look"],
            supportsMask: true,
            supportsMultiInstance: true,
            params: [
                ParamSpec(id: "contrast", label: "Perceptual Contrast", min: -0.5, max: 0.6, defaultValue: 0.0, precision: 2),
                ParamSpec(id: "vibrance", label: "Vibrance", min: -0.5, max: 0.8, defaultValue: 0.0, precision: 2),
                ParamSpec(id: "saturation_global", label: "Saturation", min: -1.0, max: 1.0, defaultValue: 0.0, precision: 2),
                ParamSpec(id: "chroma_global", label: "Chroma", min: -0.5, max: 0.5, defaultValue: 0.0, precision: 2),
                ParamSpec(id: "shadows_Y", label: "Shadows Lift", min: -0.5, max: 0.5, defaultValue: 0.0, precision: 2),
                ParamSpec(id: "midtones_Y", label: "Midtones Power", min: -0.5, max: 0.5, defaultValue: 0.0, precision: 2),
                ParamSpec(id: "highlights_Y", label: "Highlights Gain", min: -0.5, max: 0.5, defaultValue: 0.0, precision: 2),
                ParamSpec(id: "global_Y", label: "Global Offset", min: -0.3, max: 0.3, defaultValue: 0.0, precision: 2),
                ParamSpec(id: "shadows_C", label: "Shadows Tint Chroma", min: 0.0, max: 0.5, defaultValue: 0.0, precision: 2),
                ParamSpec(id: "shadows_H", label: "Shadows Tint Hue", min: 0.0, max: 360.0, defaultValue: 0.0, unit: "°", precision: 0),
                ParamSpec(id: "midtones_C", label: "Midtones Tint Chroma", min: 0.0, max: 0.5, defaultValue: 0.0, precision: 2),
                ParamSpec(id: "midtones_H", label: "Midtones Tint Hue", min: 0.0, max: 360.0, defaultValue: 0.0, unit: "°", precision: 0),
                ParamSpec(id: "highlights_C", label: "Highlights Tint Chroma", min: 0.0, max: 0.5, defaultValue: 0.0, precision: 2),
                ParamSpec(id: "highlights_H", label: "Highlights Tint Hue", min: 0.0, max: 360.0, defaultValue: 0.0, unit: "°", precision: 0),
                ParamSpec(id: "saturation_shadows", label: "Shadows Saturation", min: -0.5, max: 0.5, defaultValue: 0.0, precision: 2),
                ParamSpec(id: "saturation_midtones", label: "Midtones Saturation", min: -0.5, max: 0.5, defaultValue: 0.0, precision: 2),
                ParamSpec(id: "saturation_highlights", label: "Highlights Saturation", min: -0.5, max: 0.5, defaultValue: 0.0, precision: 2),
                ParamSpec(id: "grey_fulcrum", label: "Contrast Pivot", min: 0.05, max: 0.5, defaultValue: 0.1845, precision: 3),
                ParamSpec(id: "hue_angle", label: "Global Hue Shift", min: -180.0, max: 180.0, defaultValue: 0.0, unit: "°", precision: 0)
            ],
            presets: [
                OpPreset(id: "cb_basic", name: "Basic Colorfulness", params: ["contrast": .double(0.08), "vibrance": .double(0.16), "saturation_global": .double(0.06)]),
                OpPreset(id: "cb_teal_orange", name: "Cinema Teal & Warm", params: ["shadows_H": .double(215.0), "shadows_C": .double(0.08), "highlights_H": .double(42.0), "highlights_C": .double(0.07), "contrast": .double(0.12)]),
                OpPreset(id: "cb_muted", name: "Editorial Muted", params: ["vibrance": .double(-0.10), "saturation_global": .double(-0.14), "contrast": .double(0.06)])
            ]
        ),

        ModuleSpec(
            op: "colorequal",
            displayName: "HSL Color Mixer",
            technicalName: "colorequal (Color Equalizer)",
            category: .color,
            tier: 1,
            summary: "Adjust hue, saturation, and luminance across 8 targeted color bands.",
            synonyms: ["hsl", "hue", "saturation", "luminance", "skin tones", "sky blue", "foliage", "greens", "reds", "mixer"],
            supportsMask: true,
            supportsMultiInstance: false,
            params: [
                ParamSpec(id: "hsl", label: "8-Band HSL Matrix", min: -1.0, max: 1.0, defaultValue: 0.0, precision: 2, kind: .hsl8),
                ParamSpec(id: "hue_shift", label: "Global Hue Shift", min: -180.0, max: 180.0, defaultValue: 0.0, unit: "°", precision: 0),
                ParamSpec(id: "smoothing_hue", label: "Band Feathering", min: 0.2, max: 2.5, defaultValue: 1.0, precision: 2),
                ParamSpec(id: "threshold", label: "Neutral Guard", min: 0.0, max: 0.5, defaultValue: 0.1, precision: 2)
            ],
            presets: [
                OpPreset(id: "ce_sky", name: "Deepen Sky Blues", params: [
                    "sat": .array([.double(0), .double(0), .double(0), .double(0), .double(0.18), .double(0.28), .double(0), .double(0)]),
                    "bright": .array([.double(0), .double(0), .double(0), .double(0), .double(-0.12), .double(-0.22), .double(0), .double(0)])
                ]),
                OpPreset(id: "ce_foliage", name: "Moody Autumn Foliage", params: [
                    "hue": .array([.double(0), .double(-0.1), .double(-0.25), .double(-0.35), .double(0), .double(0), .double(0), .double(0)]),
                    "sat": .array([.double(0.1), .double(0.15), .double(-0.1), .double(-0.25), .double(0), .double(0), .double(0), .double(0)])
                ])
            ]
        ),

        ModuleSpec(
            op: "crop",
            displayName: "Crop & Frame",
            technicalName: "crop",
            category: .optics,
            tier: 1,
            summary: "Non-destructive framing and aspect ratio composition.",
            synonyms: ["framing", "aspect ratio", "trim", "composition", "16:9", "4:5", "square"],
            supportsMask: false,
            supportsMultiInstance: false,
            params: [
                ParamSpec(id: "cx", label: "Left Edge", min: 0.0, max: 0.9, defaultValue: 0.0, precision: 3),
                ParamSpec(id: "cy", label: "Top Edge", min: 0.0, max: 0.9, defaultValue: 0.0, precision: 3),
                ParamSpec(id: "cw", label: "Width", min: 0.1, max: 1.0, defaultValue: 1.0, precision: 3),
                ParamSpec(id: "ch", label: "Height", min: 0.1, max: 1.0, defaultValue: 1.0, precision: 3)
            ]
        ),

        ModuleSpec(
            op: "ane.rgb_denoise",
            displayName: "AI Noise Reduction",
            technicalName: "ane.rgb_denoise (ANE RGB Denoise)",
            category: .detailAI,
            tier: 1,
            summary: "Apple Silicon neural noise removal with fine texture preservation.",
            synonyms: ["denoise", "noise", "iso", "clean", "grain removal", "ai", "neural", "ane"],
            supportsMask: false,
            supportsMultiInstance: false,
            params: [
                ParamSpec(id: "strength", label: "Denoise Strength", min: 0.0, max: 1.0, defaultValue: 0.65, precision: 2),
                ParamSpec(id: "detail_recovery", label: "Detail Recovery", min: 0.0, max: 1.0, defaultValue: 0.35, precision: 2),
                ParamSpec(id: "chroma_strength", label: "Color Noise", min: 0.0, max: 1.0, defaultValue: 0.85, precision: 2)
            ],
            presets: [
                OpPreset(id: "aidn_subtle", name: "Subtle ISO 1600", params: ["strength": .double(0.35), "detail_recovery": .double(0.55), "chroma_strength": .double(0.8)]),
                OpPreset(id: "aidn_high", name: "High ISO 12800", params: ["strength": .double(0.80), "detail_recovery": .double(0.30), "chroma_strength": .double(0.95)])
            ]
        ),

        // ═══════════════════════════════════════════════════════════════
        // TIER 2 — Pro Task Modules
        // ═══════════════════════════════════════════════════════════════
        ModuleSpec(
            op: "sigmoid",
            displayName: "Smooth Tone (Sigmoid)",
            technicalName: "sigmoid",
            category: .tone,
            tier: 2,
            summary: "Alternative S-curve tone mapper with clean highlight saturation and zero clipping artifacts.",
            synonyms: ["tone mapper", "curve", "s-curve", "contrast", "smooth", "highlights"],
            supportsMask: false,
            supportsMultiInstance: false,
            params: [
                ParamSpec(id: "middle_grey_contrast", label: "Contrast", min: 0.5, max: 3.5, defaultValue: 1.5, precision: 2),
                ParamSpec(id: "contrast_skewness", label: "Skew (Shadow/Highlight)", min: -1.0, max: 1.0, defaultValue: 0.0, precision: 2),
                ParamSpec(id: "display_white_target", label: "White Target", min: 50.0, max: 200.0, defaultValue: 100.0, unit: "%", precision: 1),
                ParamSpec(id: "display_black_target", label: "Black Target", min: 0.0, max: 2.0, defaultValue: 0.0152, unit: "%", precision: 3),
                ParamSpec(id: "color_processing", label: "Color Mode", defaultValue: 0, kind: .choice([("Per-Channel", 0), ("RGB Ratio", 1)])),
                ParamSpec(id: "hue_preservation", label: "Preserve Hue", min: 0.0, max: 100.0, defaultValue: 100.0, unit: "%", precision: 0),
                ParamSpec(id: "purity", label: "Highlight Purity", min: 0.0, max: 1.0, defaultValue: 0.0, precision: 2)
            ]
        ),

        ModuleSpec(
            op: "filmicrgb",
            displayName: "Classic Filmic Tone",
            technicalName: "filmicrgb",
            category: .tone,
            tier: 2,
            summary: "Classic scene-referred filmic tone curve, kept for legacy grades.",
            synonyms: ["filmic", "tone mapper", "legacy", "dynamic range"],
            supportsMask: false,
            supportsMultiInstance: false,
            params: [
                ParamSpec(id: "contrast", label: "Contrast", min: 0.5, max: 2.5, defaultValue: 1.25, precision: 2),
                ParamSpec(id: "saturation", label: "Midtone Saturation", min: -50.0, max: 50.0, defaultValue: 0.0, unit: "%", precision: 1),
                ParamSpec(id: "black_ev", label: "Black Relative EV", min: -14.0, max: -2.0, defaultValue: -8.0, unit: " EV", precision: 2),
                ParamSpec(id: "white_ev", label: "White Relative EV", min: 1.5, max: 10.0, defaultValue: 4.0, unit: " EV", precision: 2)
            ]
        ),

        ModuleSpec(
            op: "ashift",
            displayName: "Straighten & Perspective",
            technicalName: "ashift (Rotate and Perspective)",
            category: .optics,
            tier: 2,
            summary: "Level horizons and fix converging architectural verticals.",
            synonyms: ["horizon", "level", "rotate", "straighten", "keystone", "tilt", "architecture", "geometry"],
            supportsMask: false,
            supportsMultiInstance: false,
            params: [
                ParamSpec(id: "rotation", label: "Straighten", min: -45.0, max: 45.0, defaultValue: 0.0, unit: "°", precision: 2),
                ParamSpec(id: "lensshift_v", label: "Vertical Keystone", min: -1.0, max: 1.0, defaultValue: 0.0, precision: 3),
                ParamSpec(id: "lensshift_h", label: "Horizontal Keystone", min: -1.0, max: 1.0, defaultValue: 0.0, precision: 3),
                ParamSpec(id: "shear", label: "Shear", min: -0.5, max: 0.5, defaultValue: 0.0, precision: 3)
            ]
        ),

        ModuleSpec(
            op: "flip",
            displayName: "Rotate & Flip",
            technicalName: "flip (Orientation)",
            category: .optics,
            tier: 2,
            summary: "90-degree rotations and horizontal/vertical mirror flips.",
            synonyms: ["orientation", "mirror", "rotate 90", "portrait", "landscape"],
            supportsMask: false,
            supportsMultiInstance: false,
            params: [
                ParamSpec(id: "orientation", label: "Orientation", defaultValue: -1, kind: .choice([
                    ("Auto (EXIF)", -1),
                    ("Normal (0°)", 0),
                    ("Flip Horizontal", 1),
                    ("Flip Vertical", 2),
                    ("Rotate 180°", 3),
                    ("Rotate 90° CCW", 5),
                    ("Rotate 90° CW", 6)
                ]))
            ]
        ),

        ModuleSpec(
            op: "lens",
            displayName: "Lens Corrections",
            technicalName: "lens",
            category: .optics,
            tier: 2,
            summary: "Fix barrel/pincushion distortion, lateral chromatic aberration, and lens vignetting.",
            synonyms: ["distortion", "barrel", "pincushion", "optics", "tca", "fringing", "profile", "auto lens"],
            supportsMask: false,
            supportsMultiInstance: false,
            params: [
                ParamSpec(id: "auto_lens", label: "Auto Lens Profile", defaultValue: 1, kind: .toggle),
                ParamSpec(id: "k1", label: "Distortion (k1)", min: -0.4, max: 0.4, defaultValue: 0.0, precision: 3),
                ParamSpec(id: "k2", label: "Edge Distortion (k2)", min: -0.4, max: 0.4, defaultValue: 0.0, precision: 3),
                ParamSpec(id: "tca_r", label: "Red/Cyan Fringe", min: 0.995, max: 1.005, defaultValue: 1.0, precision: 4),
                ParamSpec(id: "tca_b", label: "Blue/Yellow Fringe", min: 0.995, max: 1.005, defaultValue: 1.0, precision: 4),
                ParamSpec(id: "vignette_corr", label: "Vignette Removal", min: -1.0, max: 1.0, defaultValue: 0.0, precision: 2),
                ParamSpec(id: "lens_sharpness", label: "Optical Micro-Sharp", min: 0.0, max: 1.0, defaultValue: 0.0, precision: 2)
            ]
        ),

        ModuleSpec(
            op: "hazeremoval",
            displayName: "Dehaze",
            technicalName: "hazeremoval",
            category: .light,
            tier: 2,
            summary: "Cut through atmospheric mist, fog, and veiled contrast in landscapes.",
            synonyms: ["haze", "fog", "mist", "atmosphere", "clarity", "punch", "sky"],
            supportsMask: false,
            supportsMultiInstance: false,
            params: [
                ParamSpec(id: "strength", label: "Dehaze Strength", min: -0.5, max: 1.0, defaultValue: 0.35, precision: 2),
                ParamSpec(id: "distance", label: "Depth Reach", min: 0.02, max: 1.0, defaultValue: 0.2, precision: 2)
            ],
            presets: [
                OpPreset(id: "haze_light", name: "Clear Air", params: ["strength": .double(0.25), "distance": .double(0.2)]),
                OpPreset(id: "haze_strong", name: "Cut Heavy Mist", params: ["strength": .double(0.65), "distance": .double(0.35)])
            ]
        ),

        ModuleSpec(
            op: "diffuse",
            displayName: "Deconvolution Sharpen",
            technicalName: "diffuse (Diffuse or Sharpen)",
            category: .detailAI,
            tier: 2,
            summary: "Physics-based PDE deconvolution to undo lens softness and demosaicing blur.",
            synonyms: ["sharpen", "deblur", "microcontrast", "lens sharpness", "crisp", "acutance", "aa filter"],
            supportsMask: false,
            supportsMultiInstance: false,
            params: [
                ParamSpec(id: "sharpness", label: "Sharpness", min: -0.5, max: 1.0, defaultValue: 0.25, precision: 2),
                ParamSpec(id: "iterations", label: "Iterations", min: 1.0, max: 32.0, defaultValue: 8.0, precision: 0),
                ParamSpec(id: "radius", label: "Radius", min: 1.0, max: 16.0, defaultValue: 4.0, unit: " px", precision: 0)
            ],
            presets: [
                OpPreset(id: "diff_demosaic", name: "Sharpen Demosaicing", params: ["sharpness": .double(0.22), "iterations": .int(6), "radius": .int(2)]),
                OpPreset(id: "diff_deblur", name: "Lens Deblur Medium", params: ["sharpness": .double(0.42), "iterations": .int(12), "radius": .int(5)])
            ]
        ),

        ModuleSpec(
            op: "contrastntexture",
            displayName: "Clarity & Texture",
            technicalName: "contrastntexture",
            category: .detailAI,
            tier: 2,
            summary: "Multi-scale coarse clarity, medium structure, and fine surface texture.",
            synonyms: ["clarity", "texture", "structure", "detail", "microcontrast", "punch", "skin soften"],
            supportsMask: false,
            supportsMultiInstance: false,
            params: [
                ParamSpec(id: "gain_coarse", label: "Coarse Clarity", min: 0.4, max: 1.8, defaultValue: 1.0, precision: 2),
                ParamSpec(id: "gain_medium", label: "Medium Structure", min: 0.4, max: 1.8, defaultValue: 1.0, precision: 2),
                ParamSpec(id: "gain_fine", label: "Fine Texture", min: 0.4, max: 1.8, defaultValue: 1.0, precision: 2)
            ],
            presets: [
                OpPreset(id: "cnt_crisp", name: "Crisp Landscape", params: ["gain_coarse": .double(1.18), "gain_medium": .double(1.15), "gain_fine": .double(1.10)]),
                OpPreset(id: "cnt_portrait", name: "Soft Portrait Skin", params: ["gain_coarse": .double(1.05), "gain_medium": .double(0.88), "gain_fine": .double(0.95)])
            ]
        ),

        ModuleSpec(
            op: "denoiseprofile",
            displayName: "Profiled Denoise",
            technicalName: "denoiseprofile",
            category: .detailAI,
            tier: 2,
            summary: "Sensor Poisson-Gaussian wavelet noise reduction.",
            synonyms: ["denoise", "noise", "wavelet", "iso"],
            supportsMask: false,
            supportsMultiInstance: false,
            params: [
                ParamSpec(id: "strength", label: "Strength", min: 0.0, max: 3.0, defaultValue: 1.0, precision: 2)
            ]
        ),

        ModuleSpec(
            op: "ai_raw_denoise",
            displayName: "AI RAW Denoise (ANE)",
            technicalName: "ai_raw_denoise",
            category: .detailAI,
            tier: 2,
            summary: "Pre-demosaic Bayer & Fuji X-Trans RAW neural denoise on the Apple Neural Engine (Ansel CoreML).",
            synonyms: ["raw denoise", "bayer", "xtrans", "pure raw", "deepprime", "ai", "ane", "high iso"],
            supportsMask: false,
            supportsMultiInstance: false,
            params: [
                ParamSpec(id: "strength", label: "Strength", min: 0.0, max: 1.0, defaultValue: 0.30, precision: 2),
                ParamSpec(id: "blend", label: "Mix", min: 0.0, max: 1.0, defaultValue: 0.70, precision: 2)
            ]
        ),

        ModuleSpec(
            op: "ai_upscale",
            displayName: "AI Super Resolution",
            technicalName: "ai_upscale (RealPLKSR)",
            category: .detailAI,
            tier: 2,
            summary: "Print-safe CoreML RealPLKSR 2x or 4x super-resolution upscaling.",
            synonyms: ["upscale", "super resolution", "enlarge", "realplksr", "2x", "4x", "print"],
            supportsMask: false,
            supportsMultiInstance: false,
            params: [
                ParamSpec(id: "scale", label: "Scale Factor", defaultValue: 2, kind: .choice([("2× Super Res", 2), ("4× Super Res", 4)])),
                ParamSpec(id: "sharpness", label: "Post-Upscale Crispness", min: 0.0, max: 1.0, defaultValue: 0.0, precision: 2)
            ]
        ),

        ModuleSpec(
            op: "ai_mask",
            displayName: "AI Smart Mask",
            technicalName: "ai_mask",
            category: .detailAI,
            tier: 2,
            summary: "CoreML SAM 3.1 + BiRefNet v2 segmentation for Subject, Sky, Skin, Text prompts, or Visual Exemplars.",
            synonyms: ["mask", "subject", "sky", "skin", "text", "exemplar", "sam3", "select", "segmentation", "ai", "local"],
            supportsMask: false,
            supportsMultiInstance: false,
            params: [
                ParamSpec(id: "mode", label: "Target Class", defaultValue: 0, kind: .stringPath),
                ParamSpec(id: "feather", label: "Edge Feather", min: 0.0, max: 0.15, defaultValue: 0.02, precision: 3),
                ParamSpec(id: "invert", label: "Invert Mask", defaultValue: 0, kind: .toggle)
            ]
        ),

        ModuleSpec(
            op: "lut3d",
            displayName: "3D LUT Film Look",
            technicalName: "lut3d",
            category: .creative,
            tier: 2,
            summary: "Apply tetrahedral-interpolated .cube 3D color grading LUTs.",
            synonyms: ["lut", "cube", "film", "cinema", "grade", "preset", "color look"],
            supportsMask: true,
            supportsMultiInstance: false,
            params: [
                ParamSpec(id: "filepath", label: ".cube LUT File", kind: .stringPath),
                ParamSpec(id: "colorspace", label: "LUT Color Space", defaultValue: 0, kind: .choice([
                    ("Linear Rec.709", 0), ("sRGB", 1), ("AdobeRGB", 2), ("Rec.2020", 3)
                ]))
            ]
        ),

        ModuleSpec(
            op: "vignette",
            displayName: "Vignette",
            technicalName: "vignette",
            category: .creative,
            tier: 2,
            summary: "Subtle edge darkening or bright framing to draw the eye to the subject.",
            synonyms: ["edges", "corners", "darken", "frame", "focus", "lens falloff"],
            supportsMask: false,
            supportsMultiInstance: false,
            params: [
                ParamSpec(id: "brightness", label: "Strength", min: -1.5, max: 1.0, defaultValue: -0.35, precision: 2),
                ParamSpec(id: "scale", label: "Inner Radius", min: 20.0, max: 120.0, defaultValue: 80.0, unit: "%", precision: 0),
                ParamSpec(id: "falloff_scale", label: "Feather", min: 10.0, max: 100.0, defaultValue: 50.0, unit: "%", precision: 0),
                ParamSpec(id: "ratio", label: "Aspect Ratio", min: 0.5, max: 2.0, defaultValue: 1.0, precision: 2)
            ],
            presets: [
                OpPreset(id: "vig_subtle", name: "Subtle Focus", params: ["brightness": .double(-0.28), "scale": .double(82.0), "falloff_scale": .double(55.0)]),
                OpPreset(id: "vig_drama", name: "Dramatic Spotlight", params: ["brightness": .double(-0.75), "scale": .double(65.0), "falloff_scale": .double(45.0)])
            ]
        ),

        ModuleSpec(
            op: "grain",
            displayName: "Film Grain",
            technicalName: "grain",
            category: .creative,
            tier: 2,
            summary: "Organic silver-halide analog film grain weighted toward midtones.",
            synonyms: ["film", "analog", "noise", "texture", "35mm", "tri-x", "portra"],
            supportsMask: false,
            supportsMultiInstance: false,
            params: [
                ParamSpec(id: "strength", label: "Amount", min: 0.0, max: 100.0, defaultValue: 22.0, unit: "%", precision: 0),
                ParamSpec(id: "scale", label: "ISO Coarseness", min: 400.0, max: 6400.0, defaultValue: 1600.0, precision: 0),
                ParamSpec(id: "midtones_bias", label: "Midtone Bias", min: 0.0, max: 2.0, defaultValue: 1.0, precision: 2)
            ],
            presets: [
                OpPreset(id: "grain_fine", name: "Fine 35mm (ISO 400)", params: ["strength": .double(15.0), "scale": .double(800.0), "midtones_bias": .double(1.0)]),
                OpPreset(id: "grain_pushed", name: "Pushed Tri-X (ISO 3200)", params: ["strength": .double(42.0), "scale": .double(3200.0), "midtones_bias": .double(1.2)])
            ]
        ),

        ModuleSpec(
            op: "sharpen",
            displayName: "Unsharp Mask",
            technicalName: "sharpen",
            category: .detailAI,
            tier: 2,
            summary: "Classic output edge sharpening with radius and noise threshold.",
            synonyms: ["sharpen", "usm", "crisp", "edges", "output"],
            supportsMask: false,
            supportsMultiInstance: false,
            params: [
                ParamSpec(id: "amount", label: "Amount", min: 0.0, max: 2.0, defaultValue: 0.5, precision: 2),
                ParamSpec(id: "radius", label: "Radius", min: 0.5, max: 8.0, defaultValue: 2.0, unit: " px", precision: 1),
                ParamSpec(id: "threshold", label: "Threshold", min: 0.0, max: 5.0, defaultValue: 0.5, precision: 2)
            ]
        ),

        // ═══════════════════════════════════════════════════════════════
        // TIER 3 — Specialist & Complete 46 Native Metal Catalog
        // ═══════════════════════════════════════════════════════════════
        ModuleSpec(
            op: "primaries",
            displayName: "RGB Primaries Calibration",
            technicalName: "primaries",
            category: .color,
            tier: 3,
            summary: "Rotate and purify Red, Green, and Blue primaries like Lightroom Camera Calibration.",
            synonyms: ["calibration", "camera calibration", "primaries", "rgb", "skin", "teal orange", "hue rotation"],
            params: [
                ParamSpec(id: "red_hue", label: "Red Hue", min: -0.5, max: 0.5, defaultValue: 0.0, precision: 3),
                ParamSpec(id: "red_purity", label: "Red Purity", min: -0.5, max: 0.5, defaultValue: 0.0, precision: 3),
                ParamSpec(id: "green_hue", label: "Green Hue", min: -0.5, max: 0.5, defaultValue: 0.0, precision: 3),
                ParamSpec(id: "green_purity", label: "Green Purity", min: -0.5, max: 0.5, defaultValue: 0.0, precision: 3),
                ParamSpec(id: "blue_hue", label: "Blue Hue", min: -0.5, max: 0.5, defaultValue: 0.0, precision: 3),
                ParamSpec(id: "blue_purity", label: "Blue Purity", min: -0.5, max: 0.5, defaultValue: 0.0, precision: 3),
                ParamSpec(id: "achromatic_tint_hue", label: "Tint Hue", min: 0.0, max: 360.0, defaultValue: 0.0, unit: "°", precision: 0),
                ParamSpec(id: "achromatic_tint_purity", label: "Tint Purity", min: 0.0, max: 0.5, defaultValue: 0.0, precision: 3)
            ]
        ),

        ModuleSpec(
            op: "rgblevels",
            displayName: "RGB Levels",
            technicalName: "rgblevels",
            category: .tone,
            tier: 3,
            summary: "Classic 3-point black, middle gray, and white tonal remapping.",
            synonyms: ["levels", "black point", "white point", "gamma", "histogram"],
            params: [
                ParamSpec(id: "black", label: "Black Point", min: 0.0, max: 0.45, defaultValue: 0.0, precision: 3),
                ParamSpec(id: "gray", label: "Midtone Gamma", min: 0.1, max: 0.9, defaultValue: 0.5, precision: 3),
                ParamSpec(id: "white", label: "White Point", min: 0.55, max: 1.0, defaultValue: 1.0, precision: 3)
            ]
        ),

        ModuleSpec(
            op: "colorharmonizer",
            displayName: "Color Harmony",
            technicalName: "colorharmonizer",
            category: .color,
            tier: 3,
            summary: "Pull scattered hues subtly toward a cohesive complementary or analogous palette.",
            synonyms: ["harmony", "palette", "cohesion", "color scheme", "complementary"],
            params: [
                ParamSpec(id: "anchor_hue", label: "Anchor Hue", min: 0.0, max: 360.0, defaultValue: 0.0, unit: "°", precision: 0),
                ParamSpec(id: "pull_strength", label: "Harmony Pull", min: 0.0, max: 1.0, defaultValue: 0.25, precision: 2),
                ParamSpec(id: "neutral_protection", label: "Protect Neutrals", min: 0.0, max: 0.5, defaultValue: 0.1, precision: 2)
            ]
        ),

        ModuleSpec(
            op: "negadoctor",
            displayName: "Film Negative Invert",
            technicalName: "negadoctor",
            category: .creative,
            tier: 3,
            summary: "Invert scanned color or B&W film negatives with Dmax and paper grade controls.",
            synonyms: ["negative", "film scan", "invert", "analog", "dslr scan"],
            params: [
                ParamSpec(id: "dmax", label: "Film Dmax", min: 0.2, max: 3.0, defaultValue: 1.0, precision: 2),
                ParamSpec(id: "black", label: "Paper Black", min: -0.5, max: 0.5, defaultValue: -0.05, precision: 3),
                ParamSpec(id: "gamma", label: "Paper Grade", min: 1.0, max: 8.0, defaultValue: 4.0, precision: 2)
            ]
        ),

        ModuleSpec(
            op: "spektrafilm",
            displayName: "Spektra Film Print",
            technicalName: "spektrafilm",
            category: .creative,
            tier: 3,
            summary: "Spectral print-stock density and color dye saturation.",
            synonyms: ["film", "print", "kodak", "fuji", "emulation", "cinema"],
            params: [
                ParamSpec(id: "contrast", label: "Print Contrast", min: 0.6, max: 1.8, defaultValue: 1.15, precision: 2),
                ParamSpec(id: "saturation", label: "Dye Saturation", min: 0.5, max: 1.6, defaultValue: 1.05, precision: 2)
            ]
        ),

        ModuleSpec(
            op: "monochrome",
            displayName: "Black & White Filter",
            technicalName: "monochrome",
            category: .creative,
            tier: 3,
            summary: "Virtual darkroom color filter for expressive black & white conversions.",
            synonyms: ["bw", "black and white", "grayscale", "mono", "leica", "red filter"],
            params: [
                ParamSpec(id: "a", label: "Green–Red Filter (a*)", min: -128.0, max: 128.0, defaultValue: 0.0, precision: 0),
                ParamSpec(id: "b", label: "Blue–Yellow Filter (b*)", min: -128.0, max: 128.0, defaultValue: 0.0, precision: 0)
            ],
            presets: [
                OpPreset(id: "bw_red", name: "Red Drama Filter", params: ["a": .double(64.0), "b": .double(24.0)]),
                OpPreset(id: "bw_yellow", name: "Classic Yellow Filter", params: ["a": .double(12.0), "b": .double(56.0)]),
                OpPreset(id: "bw_neutral", name: "Neutral Pan", params: ["a": .double(0.0), "b": .double(0.0)])
            ]
        ),

        ModuleSpec(
            op: "colorcontrast",
            displayName: "Color Contrast",
            technicalName: "colorcontrast",
            category: .color,
            tier: 3,
            summary: "Expand or compress Lab green-magenta and blue-yellow opponent axes.",
            synonyms: ["lab", "separation", "color pop", "opponent"],
            params: [
                ParamSpec(id: "a_steepness", label: "Green–Magenta Steepness", min: 0.2, max: 2.5, defaultValue: 1.0, precision: 2),
                ParamSpec(id: "b_steepness", label: "Blue–Yellow Steepness", min: 0.2, max: 2.5, defaultValue: 1.0, precision: 2)
            ]
        ),

        ModuleSpec(
            op: "splittoning",
            displayName: "Split Toning",
            technicalName: "splittoning",
            category: .creative,
            tier: 3,
            summary: "Tint shadows and highlights with independent hues and crossover balance.",
            synonyms: ["split tone", "tint", "duotone", "shadows tint", "highlights tint", "vintage"],
            params: [
                ParamSpec(id: "shadow_hue", label: "Shadow Hue", min: 0.0, max: 1.0, defaultValue: 0.6, precision: 2),
                ParamSpec(id: "shadow_saturation", label: "Shadow Saturation", min: 0.0, max: 1.0, defaultValue: 0.0, precision: 2),
                ParamSpec(id: "highlight_hue", label: "Highlight Hue", min: 0.0, max: 1.0, defaultValue: 0.12, precision: 2),
                ParamSpec(id: "highlight_saturation", label: "Highlight Saturation", min: 0.0, max: 1.0, defaultValue: 0.0, precision: 2),
                ParamSpec(id: "balance", label: "Balance", min: 0.0, max: 1.0, defaultValue: 0.5, precision: 2)
            ]
        ),

        ModuleSpec(
            op: "graduatednd",
            displayName: "Graduated ND Filter",
            technicalName: "graduatednd",
            category: .light,
            tier: 3,
            summary: "Virtual graduated neutral-density filter to darken bright skies.",
            synonyms: ["gnd", "grad filter", "sky", "neutral density", "landscape"],
            params: [
                ParamSpec(id: "density", label: "Density", min: 0.0, max: 4.0, defaultValue: 1.0, unit: " EV", precision: 2),
                ParamSpec(id: "hardness", label: "Hardness", min: 0.0, max: 100.0, defaultValue: 0.0, unit: "%", precision: 0),
                ParamSpec(id: "rotation", label: "Angle", min: -180.0, max: 180.0, defaultValue: 0.0, unit: "°", precision: 0),
                ParamSpec(id: "offset", label: "Vertical Position", min: 0.0, max: 100.0, defaultValue: 50.0, unit: "%", precision: 0)
            ]
        ),

        ModuleSpec(
            op: "blurs",
            displayName: "Lens & Motion Blur",
            technicalName: "blurs",
            category: .creative,
            tier: 3,
            summary: "Optical bokeh lens blur, directional motion blur, or Gaussian blur.",
            synonyms: ["blur", "bokeh", "motion", "gaussian", "depth of field"],
            params: [
                ParamSpec(id: "type", label: "Blur Type", defaultValue: 2, kind: .choice([
                    ("Lens Bokeh", 0), ("Motion", 1), ("Gaussian", 2)
                ])),
                ParamSpec(id: "radius", label: "Radius", min: 1.0, max: 32.0, defaultValue: 4.0, unit: " px", precision: 0),
                ParamSpec(id: "angle", label: "Motion Angle", min: -180.0, max: 180.0, defaultValue: 0.0, unit: "°", precision: 0)
            ]
        ),

        ModuleSpec(
            op: "bilat",
            displayName: "Local Contrast",
            technicalName: "bilat",
            category: .tone,
            tier: 3,
            summary: "Local Laplacian contrast boost for architectural and dramatic textures.",
            synonyms: ["local contrast", "laplacian", "clarity", "punch", "microcontrast"],
            params: [
                ParamSpec(id: "detail", label: "Detail", min: -0.5, max: 1.0, defaultValue: 0.25, precision: 2)
            ]
        ),

        ModuleSpec(
            op: "nlmeans",
            displayName: "Non-Local Means Denoise",
            technicalName: "nlmeans",
            category: .detailAI,
            tier: 3,
            summary: "Patch-matching classical denoising for smooth flat areas.",
            synonyms: ["denoise", "smooth", "noise reduction", "patch"],
            params: [
                ParamSpec(id: "strength", label: "Strength", min: 0.0, max: 100.0, defaultValue: 50.0, unit: "%", precision: 0)
            ]
        ),

        ModuleSpec(
            op: "highpass",
            displayName: "High-Pass Detail",
            technicalName: "highpass",
            category: .detailAI,
            tier: 3,
            summary: "Extract high-frequency edge contrast for crisp micro-detail.",
            synonyms: ["detail", "sharpen", "edges", "high pass"],
            params: [
                ParamSpec(id: "contrast", label: "Contrast", min: 0.0, max: 100.0, defaultValue: 50.0, unit: "%", precision: 0)
            ]
        ),

        ModuleSpec(
            op: "lowpass",
            displayName: "Low-Pass Glow",
            technicalName: "lowpass",
            category: .creative,
            tier: 3,
            summary: "Soft dreamy tonal smoothing and highlight bloom.",
            synonyms: ["glow", "bloom", "soft", "dreamy", "haloing"],
            params: [
                ParamSpec(id: "radius", label: "Radius", min: 1.0, max: 50.0, defaultValue: 10.0, unit: " px", precision: 1),
                ParamSpec(id: "contrast", label: "Contrast", min: 0.0, max: 2.0, defaultValue: 1.0, precision: 2)
            ]
        ),

        ModuleSpec(
            op: "soften",
            displayName: "Orton Glow / Soften",
            technicalName: "soften",
            category: .creative,
            tier: 3,
            summary: "Classic Orton ethereal glow blending sharp detail with luminous haze.",
            synonyms: ["orton", "glow", "dreamy", "mist", "pro-mist", "halation"],
            params: [
                ParamSpec(id: "amount", label: "Glow Mix", min: 0.0, max: 100.0, defaultValue: 50.0, unit: "%", precision: 0)
            ]
        ),

        ModuleSpec(
            op: "hotpixels",
            displayName: "Hot Pixel Removal",
            technicalName: "hotpixels",
            category: .optics,
            tier: 3,
            summary: "Suppress stuck and hot sensor pixels in long-exposure RAW files.",
            synonyms: ["stuck pixels", "astro", "long exposure", "night", "sensor"],
            params: [
                ParamSpec(id: "strength", label: "Strength", min: 0.0, max: 1.0, defaultValue: 0.25, precision: 2),
                ParamSpec(id: "threshold", label: "Threshold", min: 0.005, max: 0.5, defaultValue: 0.05, precision: 3)
            ]
        ),

        ModuleSpec(
            op: "rawdenoise",
            displayName: "RAW Wavelet Denoise",
            technicalName: "rawdenoise",
            category: .detailAI,
            tier: 3,
            summary: "Fast pre-demosaic wavelet thresholding on Bayer sensor data.",
            synonyms: ["bayer", "raw", "wavelet", "noise"],
            params: [
                ParamSpec(id: "threshold", label: "Threshold", min: 0.0, max: 0.1, defaultValue: 0.01, precision: 4)
            ]
        ),

        ModuleSpec(
            op: "cacorrect",
            displayName: "Chromatic Aberration Fix",
            technicalName: "cacorrect (Raw/RGB CA)",
            category: .optics,
            tier: 3,
            summary: "Eliminate purple and green color fringing on high-contrast backlit edges.",
            synonyms: ["purple fringe", "fringing", "ca", "chromatic aberration", "optics"],
            params: [
                ParamSpec(id: "radius", label: "Search Radius", min: 1.0, max: 16.0, defaultValue: 8.0, unit: " px", precision: 1),
                ParamSpec(id: "strength", label: "Strength", min: 0.0, max: 3.0, defaultValue: 1.0, precision: 2)
            ]
        ),

        ModuleSpec(
            op: "censorize",
            displayName: "Privacy Pixelate",
            technicalName: "censorize",
            category: .creative,
            tier: 3,
            summary: "Pixelate license plates, faces, or sensitive regions using a mask.",
            synonyms: ["pixelate", "blur face", "redact", "privacy", "mosaic"],
            supportsMask: true,
            params: [
                ParamSpec(id: "pixelate", label: "Block Size", min: 2.0, max: 64.0, defaultValue: 12.0, unit: " px", precision: 0)
            ]
        ),

        ModuleSpec(
            op: "borders",
            displayName: "Print Frame Border",
            technicalName: "borders",
            category: .creative,
            tier: 3,
            summary: "Add a clean gallery mat or colored frame around the exported photo.",
            synonyms: ["frame", "mat", "gallery", "white border", "instagram"],
            params: [
                ParamSpec(id: "size", label: "Border Width", min: 0.0, max: 0.25, defaultValue: 0.05, precision: 3),
                ParamSpec(id: "r", label: "Red", min: 0.0, max: 1.0, defaultValue: 1.0, precision: 2),
                ParamSpec(id: "g", label: "Green", min: 0.0, max: 1.0, defaultValue: 1.0, precision: 2),
                ParamSpec(id: "b", label: "Blue", min: 0.0, max: 1.0, defaultValue: 1.0, precision: 2)
            ]
        ),

        ModuleSpec(
            op: "enlargecanvas",
            displayName: "Canvas Expand",
            technicalName: "enlargecanvas",
            category: .optics,
            tier: 3,
            summary: "Extend canvas margins asymmetrically by percentage on any edge.",
            synonyms: ["margins", "pad", "expand", "canvas size"],
            params: [
                ParamSpec(id: "percent_left", label: "Left", min: 0.0, max: 50.0, defaultValue: 0.0, unit: "%", precision: 1),
                ParamSpec(id: "percent_right", label: "Right", min: 0.0, max: 50.0, defaultValue: 0.0, unit: "%", precision: 1),
                ParamSpec(id: "percent_top", label: "Top", min: 0.0, max: 50.0, defaultValue: 0.0, unit: "%", precision: 1),
                ParamSpec(id: "percent_bottom", label: "Bottom", min: 0.0, max: 50.0, defaultValue: 0.0, unit: "%", precision: 1)
            ]
        ),

        ModuleSpec(
            op: "dither",
            displayName: "Output Dithering",
            technicalName: "dither",
            category: .optics,
            tier: 3,
            summary: "Prevent 8-bit gradient banding in smooth skies during export.",
            synonyms: ["banding", "8-bit", "sky banding", "export"],
            params: []
        )
    ]

    public static let byOp: [String: ModuleSpec] = {
        Dictionary(uniqueKeysWithValues: all.map { ($0.op, $0) })
    }()

    public static func spec(for op: String) -> ModuleSpec? {
        byOp[op]
    }

    public static func coreModules() -> [ModuleSpec] {
        all.filter { $0.tier == 1 }
    }

    public static func modules(in category: IntentCategory, maxTier: Int = 3) -> [ModuleSpec] {
        all.filter { $0.category == category && $0.tier <= maxTier }
    }

    public static func byCategory(_ cat: IntentCategory) -> [ModuleSpec] {
        all.filter { $0.category == cat }
    }

    public static func search(_ query: String) -> [ModuleSpec] {
        let q = query.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        if q.isEmpty { return all }

        let tokens = q.split(whereSeparator: { $0.isWhitespace }).map(String.init)
        var scored: [(ModuleSpec, Int)] = []
        scored.reserveCapacity(all.count)

        for spec in all {
            let dn = spec.displayName.lowercased()
            let op = spec.op.lowercased()
            let tn = spec.technicalName.lowercased()
            let sum = spec.summary.lowercased()
            let syns = spec.synonyms.map { $0.lowercased() }

            var score = 0
            if op == q || dn == q {
                score += 1000
            } else if dn.hasPrefix(q) || op.hasPrefix(q) {
                score += 700
            } else if syns.contains(where: { $0 == q }) {
                score += 600
            } else if syns.contains(where: { $0.hasPrefix(q) }) {
                score += 450
            } else if dn.contains(q) || op.contains(q) || tn.contains(q) {
                score += 350
            } else if syns.contains(where: { $0.contains(q) }) {
                score += 250
            } else if sum.contains(q) {
                score += 120
            } else if tokens.count > 1 {
                let haystack = "\(dn) \(op) \(tn) \(syns.joined(separator: " ")) \(sum)"
                if tokens.allSatisfy({ haystack.contains($0) }) {
                    score += 180
                }
            }

            if score > 0 {
                // Slight preference for lower tier (everyday controls first) on ties
                score += (4 - spec.tier) * 15
                scored.append((spec, score))
            }
        }

        return scored
            .sorted { a, b in
                if a.1 != b.1 { return a.1 > b.1 }
                return a.0.displayName < b.0.displayName
            }
            .map(\.0)
    }
}
