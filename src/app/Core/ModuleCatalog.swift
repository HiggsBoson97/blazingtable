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

// MARK: - Complete Dynamic Single-Source Native Metal IOP Catalog

private struct ParamUI {
    var label: String
    var min = 0.0, max = 1.0, unit = "", precision = 2
    var kindOverride: ParamKind? = nil
    var choices: [(String, Int)]? = nil
    var gradient: SliderGradient? = nil

    static func s(_ l: String, _ lo: Double = 0.0, _ hi: Double = 1.0, _ u: String = "", _ p: Int = 2, grad: SliderGradient? = nil) -> ParamUI {
        ParamUI(label: l, min: lo, max: hi, unit: u, precision: p, gradient: grad)
    }
    static func c(_ l: String, _ opts: [(String, Int)]) -> ParamUI { ParamUI(label: l, choices: opts) }
    static func k(_ l: String, _ kind: ParamKind, min: Double = 0.0, max: Double = 1.0, unit: String = "", precision: Int = 2) -> ParamUI {
        ParamUI(label: l, min: min, max: max, unit: unit, precision: precision, kindOverride: kind)
    }
    static func t(_ l: String) -> ParamUI { ParamUI(label: l) }
    static func p(_ l: String) -> ParamUI { ParamUI(label: l, kindOverride: .stringPath) }
}

private struct OpOverlay {
    var op: String, displayName: String, technicalName: String? = nil
    var category: IntentCategory, tier: Int
    var summary: String, synonyms: [String]
    var params: [(String, ParamUI)] = []
    var presets: [OpPreset] = []
    var paramOrder: [String] { params.map(\.0) }
    var paramMap: [String: ParamUI] { Dictionary(uniqueKeysWithValues: params) }
}

private struct NativeParamSchema {
    var key: String, type: String, count: Int, enumValues: [Int], aliasOf: String?, effect: String, defaultValue: Double
}

private struct NativeOpSchema {
    var op: String, supportsMask: Bool, supportsMultiInstance: Bool, params: [NativeParamSchema]
}

public enum ModuleCatalog {
    private static func ov(
        _ op: String, _ name: String, tech: String? = nil, _ cat: IntentCategory, _ tier: Int,
        _ summary: String, _ syns: [String], _ params: [(String, ParamUI)] = [], _ presets: [OpPreset] = []
    ) -> OpOverlay {
        OpOverlay(op: op, displayName: name, technicalName: tech, category: cat, tier: tier,
                  summary: summary, synonyms: syns, params: params, presets: presets)
    }

    private static let uiOverlaysList: [OpOverlay] = [
        // TIER 1 — Core Everyday Darkroom Controls
        ov("exposure", "Exposure", .light, 1,
           "Set overall scene brightness in stops and anchor the black point.",
           ["brightness", "stops", "ev", "black level", "dodge", "burn", "light"],
           [("exposure", .s("Exposure", -5, 5, " EV", 2)), ("black", .s("Black Level", -0.1, 0.1, "", 4))],
           [OpPreset(id: "exp_bright", name: "+0.5 EV Lift", params: ["exposure": .double(0.5), "black": .double(0)]),
            OpPreset(id: "exp_moody", name: "-0.7 EV Moody", params: ["exposure": .double(-0.7), "black": .double(0.004)]),
            OpPreset(id: "exp_reset", name: "Neutral", params: ["exposure": .double(0), "black": .double(0)])]),
        ov("channelmixerrgb", "White Balance & Color", tech: "channelmixerrgb (Color Calibration)", .color, 1,
           "Modern CAT16 white balance, chromaticity, tint, and negative clipping.",
           ["white balance", "wb", "temperature", "kelvin", "tint", "color calibration", "cat16", "warmth", "cool"],
           [("x", .s("Chromaticity X (Warm/Cool)", 0.15, 0.65, "", 4, grad: .temp)),
            ("y", .s("Chromaticity Y (Tint)", 0.15, 0.65, "", 4, grad: .tint)),
            ("illuminant", .c("Illuminant", [("Custom (xy)", 7)])),
            ("adaptation", .c("CAT Adaptation", [("CAT16", 1), ("None", 4)])),
            ("clip", .t("Clip Negatives"))],
           [OpPreset(id: "wb_daylight", name: "Daylight 5500K", params: ["x": .double(0.3324), "y": .double(0.3474), "illuminant": .int(7)]),
            OpPreset(id: "wb_golden", name: "Golden Hour", params: ["x": .double(0.365), "y": .double(0.37), "illuminant": .int(7)]),
            OpPreset(id: "wb_tungsten", name: "Tungsten 3200K", params: ["x": .double(0.4234), "y": .double(0.399), "illuminant": .int(7)])]),
        ov("agx", "Filmic Tone (AgX)", .tone, 1,
           "Scene-referred AgX tone mapper with smooth highlight rolloff and natural saturation.",
           ["tone mapper", "filmic", "contrast", "highlights", "rolloff", "dynamic range", "hdr", "look"],
           [("curve_contrast_around_pivot", .s("Contrast", 1, 5)),
            ("range_white_relative_ev", .s("White Relative EV", 2, 14, " EV")),
            ("range_black_relative_ev", .s("Black Relative EV", -16, -2, " EV")),
            ("look_brightness", .s("Brightness", 0.5, 1.6)), ("look_saturation", .s("Look Saturation", 0, 1.8)),
            ("look_lift", .s("Lift", -0.2, 0.2, "", 3)), ("look_slope", .s("Slope", 0.5, 1.6)),
            ("curve_toe_power", .s("Shadow Toe", 0.5, 4)), ("curve_shoulder_power", .s("Highlight Shoulder", 1, 6)),
            ("look_original_hue_mix_ratio", .s("Hue Preservation", 0, 1)), ("look_chroma_gain_limit", .s("Chroma Ceiling", 0, 2)),
            ("base_primaries", .c("Base Primaries", [("Work Profile", 0), ("Rec.2020 (AgX)", 1), ("Rec.709 / sRGB", 2)])),
            ("curve_gamma", .s("Curve Gamma", 1.5, 3)), ("curve_pivot_x", .s("Pivot Input", 0.05, 0.9, "", 3)),
            ("curve_pivot_y_linear_output", .s("Pivot Output", 0.02, 0.6, "", 3)),
            ("curve_target_display_black_ratio", .s("Display Black Ratio", 0, 0.05, "", 4)),
            ("curve_target_display_white_ratio", .s("Display White Ratio", 0.5, 2)),
            ("disable_primaries_adjustments", .t("Disable Primaries Matrix")),
            ("red_inset", .s("Red Inset", 0, 1, "", 3)), ("red_rotation", .s("Red Rotation", -15, 15, "°")),
            ("green_inset", .s("Green Inset", 0, 1, "", 3)), ("green_rotation", .s("Green Rotation", -15, 15, "°")),
            ("blue_inset", .s("Blue Inset", 0, 1, "", 3)), ("blue_rotation", .s("Blue Rotation", -15, 15, "°")),
            ("master_outset_ratio", .s("Master Outset Ratio", 0, 1.5)),
            ("red_outset", .s("Red Outset", 0, 1, "", 3)), ("red_unrotation", .s("Red Unrotation", -15, 15, "°")),
            ("green_outset", .s("Green Outset", 0, 1, "", 3)), ("green_unrotation", .s("Green Unrotation", -15, 15, "°")),
            ("blue_outset", .s("Blue Outset", 0, 1, "", 3)), ("blue_unrotation", .s("Blue Unrotation", -15, 15, "°"))],
           [OpPreset(id: "agx_natural", name: "Natural", params: ["curve_contrast_around_pivot": .double(2.6), "look_saturation": .double(1)]),
            OpPreset(id: "agx_punchy", name: "Punchy Editorial", params: ["curve_contrast_around_pivot": .double(3.25), "look_saturation": .double(1.12), "curve_toe_power": .double(1.8)]),
            OpPreset(id: "agx_soft", name: "Soft Cinema", params: ["curve_contrast_around_pivot": .double(2.1), "look_lift": .double(0.02), "curve_shoulder_power": .double(2.6)])]),
        ov("toneequal", "Shadows & Highlights", tech: "toneequal (Tone Equalizer)", .light, 1,
           "9-zone edge-preserving shadow lift and highlight recovery without halos.",
           ["shadows", "highlights", "blacks", "whites", "zones", "hdr", "recovery", "dodge and burn", "dynamic range"],
           [("ev", .k("9-Zone EV Curve", .evBands9, min: -2, max: 2, unit: " EV")),
            ("smoothing", .s("Zone Smoothing", 0.5, 3)), ("exposure_boost", .s("Mask Exposure Bias", -4, 4, " EV"))],
           [OpPreset(id: "te_compress", name: "Compress Dynamic Range", params: ["ev": .array([0.6, 0.8, 0.5, 0.1, 0, -0.1, -0.5, -0.8, -0.9].map(JSONVal.double))]),
            OpPreset(id: "te_shadow_lift", name: "Gentle Shadow Lift", params: ["ev": .array([0.45, 0.65, 0.4, 0.1, 0, 0, 0, 0, 0].map(JSONVal.double))]),
            OpPreset(id: "te_highlight_save", name: "Highlight Recovery", params: ["ev": .array([0, 0, 0, 0, 0, -0.2, -0.6, -1.0, -1.2].map(JSONVal.double))])]),
        ov("colorbalancergb", "Color Grading", tech: "colorbalancergb (Color Balance RGB)", .color, 1,
           "Perceptual vibrance, saturation, contrast, and 4-way shadow/mid/highlight color wheels.",
           ["vibrance", "saturation", "contrast", "color wheels", "grading", "lift gamma gain", "chroma", "skin", "look"],
           [("contrast", .s("Perceptual Contrast", -0.5, 0.6)), ("vibrance", .s("Vibrance", -0.5, 0.8)),
            ("saturation_global", .s("Saturation", -1, 1)), ("chroma_global", .s("Chroma", -0.5, 0.5)),
            ("shadows_Y", .s("Shadows Lift", -0.5, 0.5)), ("midtones_Y", .s("Midtones Power", -0.5, 0.5)),
            ("highlights_Y", .s("Highlights Gain", -0.5, 0.5)), ("global_Y", .s("Global Offset", -0.3, 0.3)),
            ("shadows_C", .s("Shadows Tint Chroma", 0, 0.5)), ("shadows_H", .s("Shadows Tint Hue", 0, 360, "°", 0)),
            ("midtones_C", .s("Midtones Tint Chroma", 0, 0.5)), ("midtones_H", .s("Midtones Tint Hue", 0, 360, "°", 0)),
            ("highlights_C", .s("Highlights Tint Chroma", 0, 0.5)), ("highlights_H", .s("Highlights Tint Hue", 0, 360, "°", 0)),
            ("global_C", .s("Global Tint Chroma", 0, 0.5)), ("global_H", .s("Global Tint Hue", 0, 360, "°", 0)),
            ("chroma_shadows", .s("Shadows Chroma", -0.5, 0.5)), ("chroma_midtones", .s("Midtones Chroma", -0.5, 0.5)),
            ("chroma_highlights", .s("Highlights Chroma", -0.5, 0.5)), ("saturation_shadows", .s("Shadows Saturation", -0.5, 0.5)),
            ("saturation_midtones", .s("Midtones Saturation", -0.5, 0.5)), ("saturation_highlights", .s("Highlights Saturation", -0.5, 0.5)),
            ("brilliance_shadows", .s("Shadows Brilliance", -0.5, 0.5)), ("brilliance_midtones", .s("Midtones Brilliance", -0.5, 0.5)),
            ("brilliance_highlights", .s("Highlights Brilliance", -0.5, 0.5)), ("brilliance_global", .s("Global Brilliance", -0.5, 0.5)),
            ("shadows_weight", .s("Shadows Falloff", 0.2, 3)), ("highlights_weight", .s("Highlights Falloff", 0.2, 3)),
            ("mask_grey_fulcrum", .s("Mask Grey Fulcrum", 0.05, 0.5, "", 3)), ("grey_fulcrum", .s("Contrast Pivot", 0.05, 0.5, "", 3)),
            ("hue_angle", .s("Global Hue Shift", -180, 180, "°", 0)), ("saturation_formula", .s("Saturation Formula", 0, 2, "", 0))],
           [OpPreset(id: "cb_basic", name: "Basic Colorfulness", params: ["contrast": .double(0.08), "vibrance": .double(0.16), "saturation_global": .double(0.06)]),
            OpPreset(id: "cb_teal_orange", name: "Cinema Teal & Warm", params: ["shadows_H": .double(215), "shadows_C": .double(0.08), "highlights_H": .double(42), "highlights_C": .double(0.07), "contrast": .double(0.12)]),
            OpPreset(id: "cb_muted", name: "Editorial Muted", params: ["vibrance": .double(-0.1), "saturation_global": .double(-0.14), "contrast": .double(0.06)])]),
        ov("colorequal", "HSL Color Mixer", tech: "colorequal (Color Equalizer)", .color, 1,
           "Adjust hue, saturation, and luminance across 8 targeted color bands.",
           ["hsl", "hue", "saturation", "luminance", "skin tones", "sky blue", "foliage", "greens", "reds", "mixer"],
           [("hue_shift", .s("Global Hue Shift", -180, 180, "°", 0)),
            ("smoothing_hue", .s("Band Feathering", 0.2, 2.5)), ("threshold", .s("Neutral Guard", 0, 0.5))],
           [OpPreset(id: "ce_sky", name: "Deepen Sky Blues", params: [
                "sat": .array([0, 0, 0, 0, 0.18, 0.28, 0, 0].map(JSONVal.double)),
                "bright": .array([0, 0, 0, 0, -0.12, -0.22, 0, 0].map(JSONVal.double))]),
            OpPreset(id: "ce_foliage", name: "Moody Autumn Foliage", params: [
                "hue": .array([0, -0.1, -0.25, -0.35, 0, 0, 0, 0].map(JSONVal.double)),
                "sat": .array([0.1, 0.15, -0.1, -0.25, 0, 0, 0, 0].map(JSONVal.double))])]),
        ov("crop", "Crop & Frame", .optics, 1,
           "Non-destructive framing and aspect ratio composition.",
           ["framing", "aspect ratio", "trim", "composition", "16:9", "4:5", "square"],
           [("cx", .s("Left Edge", 0, 0.9, "", 3)), ("cy", .s("Top Edge", 0, 0.9, "", 3)),
            ("cw", .s("Width", 0.1, 1, "", 3)), ("ch", .s("Height", 0.1, 1, "", 3))]),
        ov("ai_denoise", "AI Noise Reduction", tech: "ai_denoise (SCUNet CoreML)", .detailAI, 1,
           "Apple Silicon neural noise removal with fine texture preservation.",
           ["denoise", "noise", "iso", "clean", "grain removal", "ai", "neural", "ane"],
           [("strength", .s("Denoise Strength")), ("detail_recovery", .s("Detail Recovery")), ("chroma_strength", .s("Color Noise"))],
           [OpPreset(id: "aidn_subtle", name: "Subtle ISO 1600", params: ["strength": .double(0.35), "detail_recovery": .double(0.55), "chroma_strength": .double(0.8)]),
            OpPreset(id: "aidn_high", name: "High ISO 12800", params: ["strength": .double(0.8), "detail_recovery": .double(0.3), "chroma_strength": .double(0.95)])]),

        // TIER 2 — Specialized Darkroom & AI Tools
        ov("sigmoid", "Smooth Tone (Sigmoid)", .tone, 2,
           "Alternative S-curve tone mapper with clean highlight saturation and zero clipping artifacts.",
           ["tone mapper", "curve", "s-curve", "contrast", "smooth", "highlights"],
           [("middle_grey_contrast", .s("Contrast", 0.5, 3.5)), ("contrast_skewness", .s("Skew (Shadow/Highlight)", -1, 1)),
            ("display_white_target", .s("White Target", 50, 200, "%", 1)), ("display_black_target", .s("Black Target", 0, 2, "%", 3)),
            ("color_processing", .c("Color Mode", [("Per-Channel", 0), ("RGB Ratio", 1)])),
            ("hue_preservation", .s("Preserve Hue", 0, 100, "%", 0)),
            ("red_inset", .s("Red Inset", 0, 0.5, "", 3)), ("green_inset", .s("Green Inset", 0, 0.5, "", 3)), ("blue_inset", .s("Blue Inset", 0, 0.5, "", 3))]),
        ov("filmicrgb", "Classic Filmic Tone", .tone, 2,
           "Classic scene-referred filmic tone curve, kept for legacy grades.",
           ["filmic", "tone mapper", "legacy", "dynamic range"],
           [("contrast", .s("Contrast", 0.5, 2.5)), ("saturation", .s("Midtone Saturation", -50, 50, "%", 1)),
            ("black_ev", .s("Black Relative EV", -14, -2, " EV")), ("white_ev", .s("White Relative EV", 1.5, 10, " EV")),
            ("grey_source", .s("Mid-Grey Fulcrum", 0.05, 0.5, "", 4))]),
        ov("ashift", "Straighten & Perspective", tech: "ashift (Rotate and Perspective)", .optics, 2,
           "Level horizons and fix converging architectural verticals.",
           ["horizon", "level", "rotate", "straighten", "keystone", "tilt", "architecture", "geometry"],
           [("rotation", .s("Straighten", -45, 45, "°")), ("lensshift_v", .s("Vertical Keystone", -1, 1, "", 3)),
            ("lensshift_h", .s("Horizontal Keystone", -1, 1, "", 3)), ("shear", .s("Shear", -0.5, 0.5, "", 3))]),
        ov("flip", "Rotate & Flip", tech: "flip (Orientation)", .optics, 2,
           "90-degree rotations and horizontal/vertical mirror flips.",
           ["orientation", "mirror", "rotate 90", "portrait", "landscape"],
           [("orientation", .k("Orientation", .choice([
                ("Auto (EXIF)", -1), ("Normal (0°)", 0), ("Flip Horizontal", 1),
                ("Flip Vertical", 2), ("Rotate 180°", 3), ("Rotate 90° CCW", 5), ("Rotate 90° CW", 6)])))]),
        ov("lens", "Lens Corrections", .optics, 2,
           "Fix barrel/pincushion distortion, lateral chromatic aberration, and lens vignetting.",
           ["distortion", "barrel", "pincushion", "optics", "tca", "fringing", "profile", "auto lens"],
           [("auto_lens", .t("Auto Lens Profile")), ("k1", .s("Distortion (k1)", -0.4, 0.4, "", 3)),
            ("k2", .s("Edge Distortion (k2)", -0.4, 0.4, "", 3)), ("tca_r", .s("Red/Cyan Fringe", 0.995, 1.005, "", 4)),
            ("tca_b", .s("Blue/Yellow Fringe", 0.995, 1.005, "", 4)), ("vignette_corr", .s("Vignette Removal", -1, 1)),
            ("lens_sharpness", .s("Optical Micro-Sharp"))]),
        ov("hazeremoval", "Dehaze", .light, 2,
           "Cut through atmospheric mist, fog, and veiled contrast in landscapes.",
           ["haze", "fog", "mist", "atmosphere", "clarity", "punch", "sky"],
           [("strength", .s("Dehaze Strength", -0.5, 1)), ("distance", .s("Depth Reach", 0.02, 1))],
           [OpPreset(id: "haze_light", name: "Clear Air", params: ["strength": .double(0.25), "distance": .double(0.2)]),
            OpPreset(id: "haze_strong", name: "Cut Heavy Mist", params: ["strength": .double(0.65), "distance": .double(0.35)])]),
        ov("diffuse", "Deconvolution Sharpen", tech: "diffuse (Diffuse or Sharpen)", .detailAI, 2,
           "Physics-based PDE deconvolution to undo lens softness and demosaicing blur.",
           ["sharpen", "deblur", "microcontrast", "lens sharpness", "crisp", "acutance", "aa filter"],
           [("sharpness", .s("Sharpness", -0.5, 1)), ("iterations", .s("Iterations", 1, 32, "", 0))],
           [OpPreset(id: "diff_demosaic", name: "Sharpen Demosaicing", params: ["sharpness": .double(0.22), "iterations": .int(6)]),
            OpPreset(id: "diff_deblur", name: "Lens Deblur Medium", params: ["sharpness": .double(0.42), "iterations": .int(12)])]),
        ov("contrastntexture", "Clarity & Texture", .detailAI, 2,
           "Multi-scale coarse clarity and fine surface texture.",
           ["clarity", "texture", "structure", "detail", "microcontrast", "punch", "skin soften"],
           [("gain_coarse", .s("Coarse Clarity", 0.4, 1.8)), ("gain_fine", .s("Fine Texture", 0.4, 1.8))],
           [OpPreset(id: "cnt_crisp", name: "Crisp Landscape", params: ["gain_coarse": .double(1.18), "gain_fine": .double(1.1)]),
            OpPreset(id: "cnt_portrait", name: "Soft Portrait Skin", params: ["gain_coarse": .double(1.05), "gain_fine": .double(0.95)])]),
        ov("denoiseprofile", "Profiled Denoise", .detailAI, 2,
           "Sensor Poisson-Gaussian wavelet noise reduction.",
           ["denoise", "noise", "wavelet", "iso"], [("strength", .s("Strength", 0, 3))]),
        ov("ai_raw_denoise", "AI RAW Denoise (ANE)", .detailAI, 2,
           "Pre-demosaic Bayer & Fuji X-Trans RAW neural denoise on the Apple Neural Engine (Ansel CoreML).",
           ["raw denoise", "bayer", "xtrans", "pure raw", "deepprime", "ai", "ane", "high iso"],
           [("strength", .s("Strength")), ("blend", .s("Mix"))]),
        ov("ai_upscale", "AI Super Resolution", tech: "ai_upscale (RealPLKSR)", .detailAI, 2,
           "Print-safe CoreML RealPLKSR 2x or 4x super-resolution upscaling.",
           ["upscale", "super resolution", "enlarge", "realplksr", "2x", "4x", "print"],
           [("scale", .c("Scale Factor", [("2× Super Res", 2), ("4× Super Res", 4)])), ("sharpness", .s("Post-Upscale Crispness"))]),
        ov("ai_mask", "AI Smart Mask", .detailAI, 2,
           "CoreML SAM 3.1 + BiRefNet v2 segmentation for Subject, Sky, Skin, Text prompts, or Visual Exemplars.",
           ["mask", "subject", "sky", "skin", "text", "exemplar", "sam3", "select", "segmentation", "ai", "local"],
           [("mode", .p("Target Class")), ("prompt", .p("Text Prompt")),
            ("feather", .s("Edge Feather", 0, 0.15, "", 3)), ("invert", .t("Invert Mask"))]),
        ov("lut3d", "3D LUT Film Look", .creative, 2,
           "Apply tetrahedral-interpolated .cube 3D color grading LUTs.",
           ["lut", "cube", "film", "cinema", "grade", "preset", "color look"],
           [("filepath", .p(".cube LUT File")), ("colorspace", .c("LUT Color Space", [("sRGB", 0), ("AdobeRGB", 1), ("Rec.2020", 2)]))]),
        ov("vignette", "Vignette", .creative, 2,
           "Subtle edge darkening or bright framing to draw the eye to the subject.",
           ["edges", "corners", "darken", "frame", "focus", "lens falloff"],
           [("brightness", .s("Strength", -1.5, 1)), ("scale", .s("Inner Radius", 20, 120, "%", 0)),
            ("falloff_scale", .s("Feather", 10, 100, "%", 0)), ("ratio", .s("Aspect Ratio", 0.5, 2)),
            ("cx", .s("Center X", -0.5, 0.5)), ("cy", .s("Center Y", -0.5, 0.5))],
           [OpPreset(id: "vig_subtle", name: "Subtle Focus", params: ["brightness": .double(-0.28), "scale": .double(82), "falloff_scale": .double(55)]),
            OpPreset(id: "vig_drama", name: "Dramatic Spotlight", params: ["brightness": .double(-0.75), "scale": .double(65), "falloff_scale": .double(45)])]),
        ov("grain", "Film Grain", .creative, 2,
           "Organic silver-halide analog film grain weighted toward midtones.",
           ["film", "analog", "noise", "texture", "35mm", "tri-x", "portra"],
           [("strength", .s("Amount", 0, 100, "%", 0)), ("scale", .s("ISO Coarseness", 400, 6400, "", 0)),
            ("midtones_bias", .s("Midtone Bias", 0, 2))],
           [OpPreset(id: "grain_fine", name: "Fine 35mm (ISO 400)", params: ["strength": .double(15), "scale": .double(800), "midtones_bias": .double(1)]),
            OpPreset(id: "grain_pushed", name: "Pushed Tri-X (ISO 3200)", params: ["strength": .double(42), "scale": .double(3200), "midtones_bias": .double(1.2)])]),
        ov("sharpen", "Unsharp Mask", .detailAI, 2,
           "Classic output edge sharpening with amount and noise threshold.",
           ["sharpen", "usm", "crisp", "edges", "output"], [("amount", .s("Amount", 0, 2)), ("threshold", .s("Threshold", 0, 5))]),
        ov("temperature", "Sensor White Balance", tech: "temperature (Channel Gains)", .color, 2,
           "Direct camera RGB white-balance channel multipliers normalized to green.",
           ["white balance", "wb", "temperature", "multipliers", "raw wb"],
           [("red", .s("Red Multiplier", 0.2, 4, "", 3)), ("green", .s("Green Multiplier", 0.2, 4, "", 3)),
            ("blue", .s("Blue Multiplier", 0.2, 4, "", 3))]),

        // TIER 3 — Specialist Native Metal Catalog
        ov("primaries", "RGB Primaries Calibration", .color, 3,
           "Purify Red, Green, and Blue primaries and shift achromatic tint.",
           ["calibration", "camera calibration", "primaries", "rgb", "skin", "teal orange"],
           [("red_purity", .s("Red Purity", -0.5, 0.5, "", 3)), ("green_purity", .s("Green Purity", -0.5, 0.5, "", 3)),
            ("blue_purity", .s("Blue Purity", -0.5, 0.5, "", 3)), ("achromatic_tint_hue", .s("Tint Hue", 0, 360, "°", 0)),
            ("achromatic_tint_purity", .s("Tint Purity", 0, 0.5, "", 3))]),
        ov("rgblevels", "RGB Levels", .tone, 3,
           "Classic 3-point black, middle gray, and white tonal remapping.",
           ["levels", "black point", "white point", "gamma", "histogram"],
           [("black", .s("Black Point", 0, 0.45, "", 3)), ("gray", .s("Midtone Gamma", 0.1, 0.9, "", 3)),
            ("white", .s("White Point", 0.55, 1, "", 3))]),
        ov("colorharmonizer", "Color Harmony", .color, 3,
           "Pull scattered hues subtly toward a cohesive complementary or analogous palette.",
           ["harmony", "palette", "cohesion", "color scheme", "complementary"],
           [("anchor_hue", .s("Anchor Hue", 0, 360, "°", 0)), ("pull_strength", .s("Harmony Pull")),
            ("neutral_protection", .s("Protect Neutrals", 0, 0.5))]),
        ov("negadoctor", "Film Negative Invert", .creative, 3,
           "Invert scanned color or B&W film negatives with Dmax and paper grade controls.",
           ["negative", "film scan", "invert", "analog", "dslr scan"],
           [("dmax", .s("Film Dmax", 0.2, 3)), ("black", .s("Paper Black", -0.5, 0.5, "", 3)), ("gamma", .s("Paper Grade", 1, 8))]),
        ov("spektrafilm", "Spektra Film Print", .creative, 3,
           "Spectral print-stock density and color dye saturation.",
           ["film", "print", "kodak", "fuji", "emulation", "cinema"],
           [("contrast", .s("Print Contrast", 0.6, 1.8)), ("saturation", .s("Dye Saturation", 0.5, 1.6))]),
        ov("monochrome", "Black & White Filter", .creative, 3,
           "Virtual darkroom color filter for expressive black & white conversions.",
           ["bw", "black and white", "grayscale", "mono", "leica", "red filter"],
           [("a", .s("Green–Red Filter (a*)", -128, 128, "", 0)), ("b", .s("Blue–Yellow Filter (b*)", -128, 128, "", 0))],
           [OpPreset(id: "bw_red", name: "Red Drama Filter", params: ["a": .double(64), "b": .double(24)]),
            OpPreset(id: "bw_yellow", name: "Classic Yellow Filter", params: ["a": .double(12), "b": .double(56)]),
            OpPreset(id: "bw_neutral", name: "Neutral Pan", params: ["a": .double(0), "b": .double(0)])]),
        ov("colorcontrast", "Color Contrast", .color, 3,
           "Expand or compress Lab green-magenta and blue-yellow opponent axes.",
           ["lab", "separation", "color pop", "opponent"],
           [("a_steepness", .s("Green–Magenta Steepness", 0.2, 2.5)), ("b_steepness", .s("Blue–Yellow Steepness", 0.2, 2.5))]),
        ov("splittoning", "Split Toning", .creative, 3,
           "Tint shadows and highlights with independent hues and crossover balance.",
           ["split tone", "tint", "duotone", "shadows tint", "highlights tint", "vintage"],
           [("shadow_hue", .s("Shadow Hue")), ("shadow_saturation", .s("Shadow Saturation")),
            ("highlight_hue", .s("Highlight Hue")), ("highlight_saturation", .s("Highlight Saturation")), ("balance", .s("Balance"))]),
        ov("graduatednd", "Graduated ND Filter", .light, 3,
           "Virtual graduated neutral-density filter to darken bright skies.",
           ["gnd", "grad filter", "sky", "neutral density", "landscape"],
           [("density", .s("Density", 0, 4, " EV")), ("hardness", .s("Hardness", 0, 100, "%", 0)),
            ("rotation", .s("Angle", -180, 180, "°", 0)), ("offset", .s("Vertical Position", 0, 100, "%", 0))]),
        ov("blurs", "Lens & Motion Blur", .creative, 3,
           "Directional motion blur or Gaussian optical blur.",
           ["blur", "bokeh", "motion", "gaussian", "depth of field"],
           [("type", .c("Blur Type", [("Motion", 1), ("Gaussian", 2)])),
            ("radius", .s("Radius", 1, 32, " px", 0)), ("angle", .s("Motion Angle", -180, 180, "°", 0))]),
        ov("bilat", "Local Contrast", .tone, 3,
           "Local bilateral contrast boost for architectural and dramatic textures.",
           ["local contrast", "laplacian", "clarity", "punch", "microcontrast"],
           [("mode", .c("Response Mode", [("Fulcrum Bilateral", 1), ("Local Detail", 2)])),
            ("detail", .s("Detail", -0.5, 1)), ("sigma_r", .s("Range Sigma", 0.05, 2)),
            ("sigma_s", .s("Spatial Sigma", 0.05, 2)), ("midtone", .s("Midtone Guard", 0.05, 0.5))]),
        ov("nlmeans", "Non-Local Means Denoise", .detailAI, 3,
           "Patch-matching classical denoising for smooth flat areas.",
           ["denoise", "smooth", "noise reduction", "patch"], [("strength", .s("Strength", 0, 100, "%", 0))]),
        ov("highpass", "High-Pass Detail", .detailAI, 3,
           "Extract high-frequency edge contrast for crisp micro-detail.",
           ["detail", "sharpen", "edges", "high pass"], [("contrast", .s("Contrast", 0, 100, "%", 0))]),
        ov("lowpass", "Low-Pass Glow", .creative, 3,
           "Soft dreamy tonal smoothing and highlight bloom.",
           ["glow", "bloom", "soft", "dreamy", "haloing"],
           [("radius", .s("Radius", 1, 50, " px", 1)), ("contrast", .s("Contrast", 0, 2)), ("brightness", .s("Brightness", -1, 1))]),
        ov("soften", "Orton Glow / Soften", .creative, 3,
           "Classic Orton ethereal glow blending sharp detail with luminous haze.",
           ["orton", "glow", "dreamy", "mist", "pro-mist", "halation"], [("amount", .s("Glow Mix", 0, 100, "%", 0))]),
        ov("hotpixels", "Hot Pixel Removal", .optics, 3,
           "Suppress stuck and hot sensor pixels in long-exposure RAW files.",
           ["stuck pixels", "astro", "long exposure", "night", "sensor"],
           [("strength", .s("Strength")), ("threshold", .s("Threshold", 0.005, 0.5, "", 3))]),
        ov("rawdenoise", "RAW Wavelet Denoise", .detailAI, 3,
           "Fast pre-demosaic wavelet pass on Bayer sensor data.", ["bayer", "raw", "wavelet", "noise"]),
        ov("cacorrectrgb", "Chromatic Aberration Fix", tech: "cacorrectrgb (Raw/RGB CA)", .optics, 3,
           "Eliminate purple and green color fringing on high-contrast backlit edges.",
           ["purple fringe", "fringing", "ca", "chromatic aberration", "optics"],
           [("radius", .s("Search Radius", 1, 16, " px", 1)), ("strength", .s("Strength", 0, 3))]),
        ov("censorize", "Privacy Pixelate", .creative, 3,
           "Pixelate license plates, faces, or sensitive regions using a mask.",
           ["pixelate", "blur face", "redact", "privacy", "mosaic"], [("pixelate", .s("Block Size", 2, 64, " px", 0))]),
        ov("borders", "Print Frame Border", .creative, 3,
           "Add a clean gallery mat or colored frame around the exported photo.",
           ["frame", "mat", "gallery", "white border", "instagram"],
           [("size", .s("Border Width", 0, 0.25, "", 3)), ("r", .s("Red")), ("g", .s("Green")), ("b", .s("Blue"))]),
        ov("enlargecanvas", "Canvas Expand", .optics, 3,
           "Extend canvas margins asymmetrically by percentage on any edge.",
           ["margins", "pad", "expand", "canvas size"],
           [("percent_left", .s("Left", 0, 50, "%", 1)), ("percent_right", .s("Right", 0, 50, "%", 1)),
            ("percent_top", .s("Top", 0, 50, "%", 1)), ("percent_bottom", .s("Bottom", 0, 50, "%", 1))]),
        ov("dither", "Output Dithering", .optics, 3,
           "Prevent 8-bit gradient banding in smooth skies during export.", ["banding", "8-bit", "sky banding", "export"]),
        ov("rasterfile", "Raster Mask Source", .detailAI, 3,
           "Supply an external matte PNG/TIFF image as a mask producer in sensor or upright space.",
           ["raster", "matte", "mask file", "alpha", "png mask"],
           [("mode", .s("Blend Source Mode", 0, 4, "", 0)), ("path", .p("Mask Directory")),
            ("file", .p("Mask Filename")), ("space", .p("Mask Space"))]),
         // P18 Track A — non-destructive pro retouch (heal / clone / PatchMatch remove)
        ov("retouch", "Spot Retouch & Object Remove", .detailAI, 3,
           "Non-destructive spot heal, clone stamps and on-device PatchMatch object removal.",
           ["dust", "heal", "clone stamp", "object removal", "inpaint", "dust radar", "spots"],
           [("patchmatch_iters", .s("PatchMatch Iterations", 1, 16, "", 0))]),
        // P18 Track B — Programmable Pro Color Engine (scene-referred, pre-view-transform)
        ov("curves", "Curves", tech: "curves (Monotone & Periodic Spline LUT)", .tone, 2,
           "Monotone cubic luma / RGB tone curves plus periodic OKLCH hue-vs-hue / sat / luma curves, baked into one 7 x 256 FP32 LUT.",
           ["spline", "tone curve", "hue curve", "oklab", "contrast", "s-curve", "hue shift"],
           [("luma", .s("Luma Curve", 0, 1, "", 3)), ("red", .s("Red Curve", 0, 1, "", 3)),
            ("green", .s("Green Curve", 0, 1, "", 3)), ("blue", .s("Blue Curve", 0, 1, "", 3)),
            ("hue_vs_hue", .s("Hue vs Hue", -60, 60, " deg", 1)),
            ("hue_vs_sat", .s("Hue vs Sat", 0, 2, "x", 2)),
            ("hue_vs_luma", .s("Hue vs Luma", -1, 1, " EV", 2))]),
        ov("colorslice", "Point Color", tech: "colorslice (Color Slice + Subtractive Dye Density)", .color, 2,
           "Slice one hue window and shift or dye it: Subtractive Dye Density deepens saturated color filmically instead of clipping it neon.",
           ["point color", "color slice", "color zones", "dye", "density", "hue selection"],
           [("hue_shift", .s("Hue Shift", -90, 90, " deg", 1)), ("sat_shift", .s("Saturation", -1, 1, "", 2)),
            ("luma_shift", .s("Lightness", -1, 1, " EV", 2)), ("density", .s("Dye Density", -1, 1, "", 2)),
            ("hue_center", .s("Hue Center", 0, 360, " deg", 0)), ("hue_range", .s("Hue Range", 5, 180, " deg", 0)),
            ("chroma_min", .s("Chroma Floor", 0, 0.5, "", 3)), ("luma_min", .s("Luma Min", 0, 1, "", 2)),
            ("luma_max", .s("Luma Max", 0, 1, "", 2)), ("falloff", .s("Falloff", 0.05, 1, "", 2))]),
        ov("skinuniformity", "Skin Uniformity", tech: "skinuniformity (3D Skin Tone Manifold)", .color, 2,
           "Contract a 3D skin window toward one OKLCH anchor: even skin hue, chroma and lightness without plastic flattening.",
           ["skin", "skin tone", "uniformity", "portrait", "manifold", "complexion"],
           [("hue_uniformity", .s("Hue Uniformity", 0, 1, "", 2)),
            ("chroma_uniformity", .s("Chroma Uniformity", 0, 1, "", 2)),
            ("luma_uniformity", .s("Luma Uniformity", 0, 1, "", 2)),
            ("smoothness", .s("Window Softness", 0.05, 1, "", 2)),
            ("anchor_hue", .s("Anchor Hue", 0, 360, " deg", 0)),
            ("anchor_chroma", .s("Anchor Chroma", 0, 0.3, "", 3)),
            ("anchor_luma", .s("Anchor Luma", 0, 1, "", 2)),
            ("hue_range", .s("Hue Range", 5, 90, " deg", 0))]),
        ov("halation", "Halation & Bloom", tech: "halation (Physical Halation & Optical Bloom)", .optics, 2,
           "Red-orange emulsion scatter plus neutral optical bloom from scene-linear highlights, rolled off by the view transform.",
           ["halation", "bloom", "glow", "highlight bleed", "film", "red halo"],
           [("halation_strength", .s("Halation", 0, 2, "", 2)),
            ("bloom_strength", .s("Bloom", 0, 2, "", 2)),
            ("threshold", .s("Threshold", 0.1, 4, " lin", 2)),
            ("halation_radius", .s("Halation Radius", 1, 64, " px", 1)),
            ("halation_hue", .s("Scatter Hue", -30, 45, " deg", 0)),
            ("bloom_radius", .s("Bloom Radius", 1, 96, " px", 1))])
    ]

    private static func decodeNativeCatalog() throws -> [String: NativeOpSchema] {
        guard let ptr = bt_get_op_catalog_json() else {
            throw ModuleCatalogStartupError.catalogUnavailable
        }
        let jsonString: String
        do {
            defer { bt_free_string(ptr) }
            jsonString = String(cString: ptr)
        }
        guard let data = jsonString.data(using: .utf8),
              let raw = try? JSONSerialization.jsonObject(with: data) as? [String: [String: Any]],
              !raw.isEmpty else {
            throw ModuleCatalogStartupError.catalogDecodeFailed
        }
        var result: [String: NativeOpSchema] = [:]
        result.reserveCapacity(raw.count)
        for (op, opDict) in raw {
            guard let supportsMask = opDict["mask"] as? Bool,
                  let paramDict = opDict["params"] as? [String: [String: Any]] else {
                throw ModuleCatalogStartupError.malformedEntry(op: op)
            }
            let supportsMulti = (opDict["multi_instance"] as? Bool) ?? false
            var params: [NativeParamSchema] = []
            params.reserveCapacity(paramDict.count)
            for (key, p) in paramDict {
                guard let type = p["type"] as? String else {
                    throw ModuleCatalogStartupError.missingParamType(op: op, key: key)
                }
                let count = (p["count"] as? Int) ?? 1
                let enumVals = (p["enum"] as? [Int]) ?? []
                let aliasOf = p["alias_of"] as? String
                let effect = (p["effect"] as? String) ?? "pixels"
                let defVal: Double
                if let b = p["default"] as? Bool {
                    defVal = b ? 1.0 : 0.0
                } else if let n = p["default"] as? NSNumber {
                    defVal = n.doubleValue
                } else {
                    defVal = 0.0
                }
                params.append(NativeParamSchema(
                    key: key, type: type, count: count, enumValues: enumVals,
                    aliasOf: aliasOf, effect: effect, defaultValue: defVal
                ))
            }
            result[op] = NativeOpSchema(
                op: op, supportsMask: supportsMask, supportsMultiInstance: supportsMulti, params: params
            )
        }
        return result
    }

    private static func displayLabel(_ key: String) -> String {
        key.split(separator: "_").map { $0.prefix(1).uppercased() + $0.dropFirst() }.joined(separator: " ")
    }

    private static func hydrateParam(op: String, native: NativeParamSchema, ui: ParamUI?) throws -> ParamSpec? {
        if native.aliasOf != nil || native.effect == "carried" || native.effect == "writes_file" { return nil }
        if native.type == "points" { return nil }
        // P18 Track A — the retouch spot list is a structured array, not a slider.
        if native.type == "spots" { return nil }
        if native.count > 1 {
            if op == "toneequal", native.key == "ev", native.count == 9 {
                return ParamSpec(
                    id: "ev", label: ui?.label ?? "9-Zone EV Curve",
                    min: ui?.min ?? -2.0, max: ui?.max ?? 2.0, defaultValue: native.defaultValue,
                    unit: ui?.unit ?? " EV", precision: ui?.precision ?? 2, kind: .evBands9
                )
            }
            return nil
        }

        let label = ui?.label ?? displayLabel(native.key)
        let kind: ParamKind
        if let explicitKind = ui?.kindOverride {
            kind = explicitKind
        } else if native.type == "boolean" {
            kind = .toggle
        } else if native.type == "string" {
            kind = .stringPath
        } else if let choices = ui?.choices {
            let filtered = native.enumValues.isEmpty
                ? choices
                : choices.filter { native.enumValues.contains($0.1) }
            if filtered.isEmpty {
                throw ModuleCatalogStartupError.emptyChoiceOverlap(op: op, key: native.key)
            }
            kind = .choice(filtered)
        } else if !native.enumValues.isEmpty {
            kind = .choice(native.enumValues.map { ("Mode \($0)", $0) })
        } else {
            kind = .slider
        }

        let defMin = min(0.0, native.defaultValue)
        let defMax = max(1.0, native.defaultValue * 2.0)
        return ParamSpec(
            id: native.key,
            label: label,
            min: ui?.min ?? defMin,
            max: ui?.max ?? defMax,
            defaultValue: native.defaultValue,
            unit: ui?.unit ?? "",
            precision: ui?.precision ?? (native.type == "integer" ? 0 : 2),
            kind: kind,
            gradient: ui?.gradient
        )
    }

    /// Recoverable startup failure of the native catalogue. The app surfaces it in the UI and keeps
    /// launching: a catalogue mismatch is a debug assertion and a typed error, never a release crash.
    public enum ModuleCatalogStartupError: Error, Sendable, Equatable, CustomStringConvertible {
        case catalogUnavailable
        case catalogDecodeFailed
        case malformedEntry(op: String)
        case missingParamType(op: String, key: String)
        case emptyChoiceOverlap(op: String, key: String)
        case duplicateOverlay
        case missingOverlay(op: String)
        case unknownOverlay(op: String)
        case missingNativeOp(op: String)
        case unknownOverlayParam(op: String, key: String)
        case unknownPresetParam(op: String, preset: String, key: String)
        case missingColorequalBand(op: String, key: String)

        public var description: String {
            switch self {
            case .catalogUnavailable:
                return "bt_get_op_catalog_json() returned NULL"
            case .catalogDecodeFailed:
                return "Failed to decode native op catalog JSON from bt_get_op_catalog_json()"
            case .malformedEntry(let op):
                return "Malformed native catalog entry for op '\(op)'"
            case .missingParamType(let op, let key):
                return "Missing type for '\(op).\(key)' in native op catalog"
            case .emptyChoiceOverlap(let op, let key):
                return "Choice overlay for '\(op).\(key)' has zero overlap with the native enum"
            case .duplicateOverlay:
                return "Duplicate op key in UI presentation overlays"
            case .missingOverlay(let op):
                return "Native op '\(op)' missing UI presentation overlay in ModuleCatalog"
            case .unknownOverlay(let op):
                return "UI overlay op '\(op)' missing from native C++ catalog"
            case .missingNativeOp(let op):
                return "Missing native op '\(op)'"
            case .unknownOverlayParam(let op, let key):
                return "UI param overlay '\(op).\(key)' does not exist in native C++ catalog"
            case .unknownPresetParam(let op, let preset, let key):
                return "Preset '\(op).\(preset)' references unknown C++ param '\(key)'"
            case .missingColorequalBand(let op, let key):
                return "colorequal missing 8-band canonical array '\(key)' for op '\(op)'"
            }
        }
    }

    /// One-time catalogue build. `.failure` replaces the old `fatalError` launch traps: the UI shows
    /// the diagnostic once and every module lookup simply resolves to `nil`.
    public static let startup: Result<[ModuleSpec], ModuleCatalogStartupError> = {
        do {
            return .success(try buildCatalog())
        } catch let error as ModuleCatalogStartupError {
            assertionFailure("[ModuleCatalog] \(error.description)")
            return .failure(error)
        } catch {
            assertionFailure("[ModuleCatalog] \(error.localizedDescription)")
            return .failure(.catalogDecodeFailed)
        }
    }()

    /// The recoverable startup failure, or `nil` when the catalogue hydrated cleanly.
    public static var startupError: ModuleCatalogStartupError? {
        if case .failure(let error) = startup { return error }
        return nil
    }

    public static let all: [ModuleSpec] = (try? startup.get()) ?? []

    private static func buildCatalog() throws -> [ModuleSpec] {
        let native = try decodeNativeCatalog()
        let overlayMap = Dictionary(uniqueKeysWithValues: uiOverlaysList.map { ($0.op, $0) })
        if overlayMap.count != uiOverlaysList.count {
            throw ModuleCatalogStartupError.duplicateOverlay
        }
        for op in native.keys where overlayMap[op] == nil {
            throw ModuleCatalogStartupError.missingOverlay(op: op)
        }
        for op in overlayMap.keys where native[op] == nil {
            throw ModuleCatalogStartupError.unknownOverlay(op: op)
        }

        return try uiOverlaysList.map { overlay in
            let op = overlay.op
            guard let n = native[op] else {
                throw ModuleCatalogStartupError.missingNativeOp(op: op)
            }
            let byKey = Dictionary(uniqueKeysWithValues: n.params.map { ($0.key, $0) })
            let paramMap = overlay.paramMap
            for overlayKey in paramMap.keys where byKey[overlayKey] == nil {
                throw ModuleCatalogStartupError.unknownOverlayParam(op: op, key: overlayKey)
            }
            for preset in overlay.presets {
                for pKey in preset.params.keys where byKey[pKey] == nil {
                    throw ModuleCatalogStartupError.unknownPresetParam(op: op, preset: preset.id, key: pKey)
                }
            }

            let canonicalActive = n.params.filter {
                $0.aliasOf == nil && $0.effect != "carried" && $0.effect != "writes_file"
            }
            let orderRank = Dictionary(uniqueKeysWithValues: overlay.paramOrder.enumerated().map { ($0.element, $0.offset) })
            let orderedNative = canonicalActive.sorted { a, b in
                let ra = orderRank[a.key] ?? Int.max
                let rb = orderRank[b.key] ?? Int.max
                if ra != rb { return ra < rb }
                return a.key < b.key
            }

            var uiParams: [ParamSpec] = []
            for p in orderedNative {
                if let spec = try hydrateParam(op: op, native: p, ui: paramMap[p.key]) {
                    uiParams.append(spec)
                }
            }

            if op == "colorequal" {
                for bandArr in ["sat", "hue", "bright"] {
                    guard let b = byKey[bandArr], b.type == "number", b.count == 8 else {
                        throw ModuleCatalogStartupError.missingColorequalBand(op: op, key: bandArr)
                    }
                }
                uiParams.insert(
                    ParamSpec(id: "hsl", label: "8-Band HSL Matrix", min: -1.0, max: 1.0, defaultValue: 0.0, precision: 2, kind: .hsl8),
                    at: 0
                )
            }

            return ModuleSpec(
                op: op,
                displayName: overlay.displayName,
                technicalName: overlay.technicalName ?? op,
                category: overlay.category,
                tier: overlay.tier,
                summary: overlay.summary,
                synonyms: overlay.synonyms,
                supportsMask: n.supportsMask,
                supportsMultiInstance: n.supportsMultiInstance,
                params: uiParams,
                presets: overlay.presets
            )
        }
    }

    public static let byOp: [String: ModuleSpec] = {
        Dictionary(uniqueKeysWithValues: all.map { ($0.op, $0) })
    }()

    public static func spec(for op: String) -> ModuleSpec? {
        if let exact = byOp[op] { return exact }
        if op == "cacorrect" { return byOp["cacorrectrgb"] }
        if op == "ane.rgb_denoise" { return byOp["ai_denoise"] }
        return nil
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
