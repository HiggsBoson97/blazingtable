import SwiftUI
import AppKit

public enum CanvasSurround: String, CaseIterable, Identifiable {
    case neutralGray = "Neutral Gray"
    case darkMatte = "Dark Matte"
    case midGray = "Mid Gray"

    public var id: String { rawValue }
    public var level: Double {
        switch self {
        case .neutralGray: return 28.0 / 255.0
        case .darkMatte: return 12.0 / 255.0
        case .midGray: return 96.0 / 255.0
        }
    }
    public var color: Color { Color(red: level, green: level, blue: level) }
    public var nsColor: NSColor { NSColor(srgbRed: level, green: level, blue: level, alpha: 1) }
}

// MARK: - Calibrated Achromatic Darkroom Palette (18% Neutral Inspired)

public enum BTTheme {
    public static let canvasWell     = Color(red: 0.047, green: 0.047, blue: 0.055) // #0C0C0E
    public static let chromeBase     = Color(red: 0.082, green: 0.082, blue: 0.090) // #151517
    public static let panelSurface   = Color(red: 0.110, green: 0.110, blue: 0.122) // #1C1C1F
    public static let controlSurface = Color(red: 0.153, green: 0.153, blue: 0.169) // #27272B
    public static let hairline       = Color.white.opacity(0.09)
    public static let hairlineStrong = Color.white.opacity(0.16)

    public static let textPrimary    = Color(red: 0.945, green: 0.945, blue: 0.960) // >12:1 on panelSurface
    public static let textSecondary  = Color(red: 0.620, green: 0.620, blue: 0.665) // >5:1 on panelSurface
    public static let textMuted      = Color(red: 0.440, green: 0.440, blue: 0.485)

    public static let accentAmber    = Color(red: 0.910, green: 0.604, blue: 0.235) // #E89A3C safelight
    public static let accentCyan     = Color(red: 0.220, green: 0.741, blue: 0.973) // #38BDF8 optical cyan
    public static let pickGreen      = Color(red: 0.235, green: 0.780, blue: 0.480)
    public static let rejectRed      = Color(red: 0.910, green: 0.300, blue: 0.320)

    // P18 Track C — live pro scopes & ICC soft-proof palette
    public static let scopeWell      = Color(red: 0.030, green: 0.034, blue: 0.042)
    public static let scopeGraticule = Color(red: 0.42, green: 0.46, blue: 0.52)
    public static let skinLine       = Color(red: 1.0, green: 0.72, blue: 0.48)
    public static let gamutWarning   = Color(red: 1.0, green: 0.16, blue: 0.82)

    public static let nsCanvasWell   = NSColor(srgbRed: 0.047, green: 0.047, blue: 0.055, alpha: 1.0)
    public static let nsChromeBase   = NSColor(srgbRed: 0.082, green: 0.082, blue: 0.090, alpha: 1.0)
    public static let nsHairline     = NSColor(white: 1.0, alpha: 0.09)

    public static let fontSection: Font = .system(size: 10, weight: .semibold, design: .default)
    public static let fontLabel: Font   = .system(size: 11.5, weight: .medium, design: .default)
    public static let fontNumeric: Font = .system(size: 11, weight: .regular, design: .monospaced)
    public static let fontBadge: Font   = .system(size: 10, weight: .semibold, design: .monospaced)
    public static let fontCaption: Font = .system(size: 10.5, weight: .regular, design: .default)
}

// MARK: - Strict 4pt Spacing & Radii Scale

public enum BTSpace {
    public static let xs: CGFloat  = 4
    public static let sm: CGFloat  = 8
    public static let md: CGFloat  = 12
    public static let lg: CGFloat  = 16
    public static let xl: CGFloat  = 20
    public static let xxl: CGFloat = 24
}

public enum BTRadius {
    public static let sm: CGFloat   = 4
    public static let md: CGFloat   = 6
    public static let lg: CGFloat   = 10
    public static let pill: CGFloat = 999
}

// MARK: - OpticalSlider (Precision Darkroom Scrubber)

public struct OpticalSlider: View {
    public let label: String
    @Binding public var value: Double
    public let range: ClosedRange<Double>
    public let defaultValue: Double
    public var unit: String
    public var precision: Int
    public var gradient: [Color]?
    public var onEditingChanged: ((Bool) -> Void)?

    @State private var isDragging = false
    @State private var isHovering = false
    @State private var lastDragX: CGFloat?
    @State private var dragStartValue: Double = 0
    @State private var didJumpOnPress = false

    public init(
        label: String,
        value: Binding<Double>,
        range: ClosedRange<Double>,
        defaultValue: Double,
        unit: String = "",
        precision: Int = 2,
        gradient: [Color]? = nil,
        onEditingChanged: ((Bool) -> Void)? = nil,
        onDragStateChanged: ((Bool) -> Void)? = nil
    ) {
        self.onEditingChanged = onEditingChanged ?? onDragStateChanged
        self.label = label
        self._value = value
        self.range = range
        self.defaultValue = defaultValue
        self.unit = unit
        self.precision = precision
        self.gradient = gradient
    }

    private var span: Double {
        max(1e-9, range.upperBound - range.lowerBound)
    }

    private var isModified: Bool {
        abs(value - defaultValue) > 1e-4
    }

    private var clampedValue: Double {
        min(range.upperBound, max(range.lowerBound, value))
    }

    private var currentFraction: CGFloat {
        CGFloat((clampedValue - range.lowerBound) / span)
    }

    private var defaultFraction: CGFloat {
        let clampedDef = min(range.upperBound, max(range.lowerBound, defaultValue))
        return CGFloat((clampedDef - range.lowerBound) / span)
    }

    private var formattedValue: String {
        let v = abs(value) < 1e-6 ? 0.0 : value
        let showPlus = range.lowerBound < 0 && range.upperBound > 0 && v > 0
        let num = String(format: "%.*f", max(0, precision), v)
        let prefix = showPlus ? "+" : ""
        return unit.isEmpty ? "\(prefix)\(num)" : "\(prefix)\(num)\(unit)"
    }

    public var body: some View {
        VStack(alignment: .leading, spacing: BTSpace.xs) {
            HStack(spacing: BTSpace.xs) {
                if isModified {
                    Circle()
                        .fill(BTTheme.accentAmber)
                        .frame(width: 4, height: 4)
                }
                Text(label)
                    .font(BTTheme.fontLabel)
                    .foregroundStyle(isModified || isDragging || isHovering ? BTTheme.textPrimary : BTTheme.textSecondary)
                    .lineLimit(1)
                    .truncationMode(.tail)

                Spacer(minLength: BTSpace.sm)

                Text(formattedValue)
                    .font(BTTheme.fontNumeric)
                    .monospacedDigit()
                    .foregroundStyle(isModified || isDragging ? BTTheme.textPrimary : BTTheme.textMuted)
            }

            GeometryReader { geo in
                let trackWidth = max(1, geo.size.width)
                let thumbX = currentFraction * trackWidth
                let defX = defaultFraction * trackWidth
                let fillStart = min(defX, thumbX)
                let fillWidth = max(0, abs(thumbX - defX))

                ZStack(alignment: .leading) {
                    // Base track
                    Capsule()
                        .fill(
                            gradient.map { colors in
                                AnyShapeStyle(
                                    LinearGradient(
                                        colors: colors,
                                        startPoint: .leading,
                                        endPoint: .trailing
                                    )
                                )
                            } ?? AnyShapeStyle(BTTheme.controlSurface)
                        )
                        .frame(height: gradient == nil ? 3.5 : 5)
                        .overlay(
                            Capsule()
                                .strokeBorder(BTTheme.hairline, lineWidth: 0.5)
                        )

                    // Active fill from defaultValue to current value
                    if gradient == nil && fillWidth > 0.5 {
                        Rectangle()
                            .fill(isDragging ? BTTheme.accentAmber : BTTheme.accentAmber.opacity(0.85))
                            .frame(width: fillWidth, height: 3.5)
                            .offset(x: fillStart)
                    }

                    // Default value tick mark
                    Rectangle()
                        .fill(BTTheme.textMuted.opacity(0.75))
                        .frame(width: 1, height: 9)
                        .offset(x: max(0, min(trackWidth - 1, defX - 0.5)))

                    // Precision thumb
                    Circle()
                        .fill(isDragging ? BTTheme.textPrimary : (isModified ? BTTheme.accentAmber : BTTheme.textSecondary))
                        .frame(width: isDragging || isHovering ? 11 : 9, height: isDragging || isHovering ? 11 : 9)
                        .overlay(
                            Circle()
                                .strokeBorder(BTTheme.canvasWell, lineWidth: 1.5)
                        )
                        .shadow(color: Color.black.opacity(0.45), radius: 2, y: 1)
                        .offset(x: max(0, min(trackWidth - (isDragging || isHovering ? 11 : 9), thumbX - (isDragging || isHovering ? 5.5 : 4.5))))
                }
                .frame(height: 18)
                .contentShape(Rectangle())
                .gesture(
                    DragGesture(minimumDistance: 0, coordinateSpace: .local)
                        .onChanged { drag in
                            let fine = NSEvent.modifierFlags.contains(.option)
                            if !isDragging {
                                isDragging = true
                                dragStartValue = clampedValue
                                lastDragX = drag.location.x
                                didJumpOnPress = false
                                onEditingChanged?(true)

                                // Direct click jump when not holding Option
                                if !fine {
                                    let frac = Double(min(1, max(0, drag.location.x / trackWidth)))
                                    let jumped = range.lowerBound + frac * span
                                    value = jumped
                                    dragStartValue = jumped
                                    didJumpOnPress = true
                                }
                                return
                            }

                            let prevX = lastDragX ?? drag.location.x
                            let dx = drag.location.x - prevX
                            lastDragX = drag.location.x

                            if fine {
                                let deltaVal = (Double(dx) / Double(trackWidth)) * span * 0.2
                                let next = min(range.upperBound, max(range.lowerBound, value + deltaVal))
                                value = next
                            } else if didJumpOnPress {
                                let frac = Double(min(1, max(0, drag.location.x / trackWidth)))
                                value = range.lowerBound + frac * span
                            } else {
                                let deltaVal = (Double(dx) / Double(trackWidth)) * span
                                value = min(range.upperBound, max(range.lowerBound, value + deltaVal))
                            }
                        }
                        .onEnded { _ in
                            isDragging = false
                            lastDragX = nil
                            didJumpOnPress = false
                            onEditingChanged?(false)
                        }
                )
            }
            .frame(height: 18)
        }
        .padding(.vertical, 2)
        .contentShape(Rectangle())
        .onHover { hovering in
            isHovering = hovering
        }
        .onTapGesture(count: 2) {
            onEditingChanged?(true)
            value = defaultValue
            onEditingChanged?(false)
        }
        .accessibilityElement(children: .ignore)
        .accessibilityLabel(label)
        .accessibilityValue(formattedValue)
    }
}

/// MARK: - Scope Pill Switcher (single-line, narrow-safe)

/// Pill tab switcher shared by the live and GPU scope headers (`LiveScopeView`,
/// `ProScopesView`). Every pill keeps its intrinsic width (`lineLimit(1)` plus
/// `fixedSize`) so a narrow `Cull > Loupe` sidebar can never break a label mid-word;
/// when the available width is too small for the whole set, `ViewThatFits` falls back to
/// a horizontally scrollable row instead of squeezing the labels.
struct ScopePillSwitcher<Mode: Hashable>: View {
    let modes: [Mode]
    let selection: Mode
    let label: (Mode) -> String
    let help: (Mode) -> String
    let font: (Bool) -> Font
    let horizontalPadding: CGFloat
    let verticalPadding: CGFloat
    let onSelect: (Mode) -> Void

    init(modes: [Mode],
         selection: Mode,
         label: @escaping (Mode) -> String,
         help: @escaping (Mode) -> String,
         font: @escaping (Bool) -> Font,
         horizontalPadding: CGFloat = 6,
         verticalPadding: CGFloat = 2,
         onSelect: @escaping (Mode) -> Void) {
        self.modes = modes
        self.selection = selection
        self.label = label
        self.help = help
        self.font = font
        self.horizontalPadding = horizontalPadding
        self.verticalPadding = verticalPadding
        self.onSelect = onSelect
    }

    private var pillRow: some View {
        HStack(spacing: 2) {
            ForEach(modes, id: \.self) { mode in
                pill(mode)
            }
        }
    }

    private func pill(_ mode: Mode) -> some View {
        let active = mode == selection
        return Button {
            onSelect(mode)
        } label: {
            Text(label(mode))
                .font(font(active))
                .foregroundStyle(active ? BTTheme.textPrimary : BTTheme.textMuted)
                .lineLimit(1)
                .fixedSize(horizontal: true, vertical: false)
                .padding(.horizontal, horizontalPadding)
                .padding(.vertical, verticalPadding)
                .background(
                    RoundedRectangle(cornerRadius: BTRadius.sm, style: .continuous)
                        .fill(active ? BTTheme.controlSurface : Color.clear)
                )
        }
        .buttonStyle(.plain)
        .help(help(mode))
    }

    var body: some View {
        ViewThatFits(in: .horizontal) {
            pillRow
            ScrollView(.horizontal, showsIndicators: false) {
                pillRow
            }
        }
    }
}

// MARK: - LiveScopeView (1024-bin Real GPU Histogram & Luma Zones)

public enum ScopeMode: String, CaseIterable, Identifiable, Sendable {
    case histogram = "Histogram"
    case rgbOverlay = "RGB"
    case parade = "Parade"
    case lumaZones = "Luma"

    public var id: String { rawValue }

    public var shortLabel: String {
        switch self {
        case .histogram: return "Hist"
        case .rgbOverlay: return "RGB"
        case .parade:    return "Parade"
        case .lumaZones: return "Luma"
        }
    }

    public var helpText: String {
        switch self {
        case .histogram: return "Luma histogram with R/G/B fills"
        case .rgbOverlay: return "RGB overlay, one lane per channel"
        case .parade:    return "RGB Parade — side-by-side R | G | B columns"
        case .lumaZones: return "Luma zones I..IX (Tone Equalizer bands)"
        }
    }
}

public struct LiveScopeView: View {
    public let histogram: [UInt32]
    public var height: CGFloat
    public var showHeader: Bool
    @State private var internalMode: ScopeMode
    private let externalMode: Binding<ScopeMode>?

    private var mode: ScopeMode {
        externalMode?.wrappedValue ?? internalMode
    }

    public init(
        histogram: [UInt32],
        height: CGFloat = 92,
        showHeader: Bool = true
    ) {
        self.histogram = histogram
        self.height = height
        self.showHeader = showHeader
        self._internalMode = State(initialValue: .histogram)
        self.externalMode = nil
    }

    /// Single-header variant for callers that render the mode pills themselves (e.g. Focus's
    /// sticky scope header). Pass `showHeader: false` and a bound `mode` so the selection —
    /// and therefore the plot — round-trips through the caller's state.
    public init(
        histogram: [UInt32],
        height: CGFloat = 92,
        showHeader: Bool = false,
        mode: Binding<ScopeMode>
    ) {
        self.histogram = histogram
        self.height = height
        self.showHeader = showHeader
        self._internalMode = State(initialValue: mode.wrappedValue)
        self.externalMode = mode
    }

    private func setMode(_ newMode: ScopeMode) {
        if let externalMode {
            externalMode.wrappedValue = newMode
        } else {
            internalMode = newMode
        }
    }

    private var scopeTitle: some View {
        Text("SCOPE")
            .font(BTTheme.fontSection)
            .tracking(0.8)
            .foregroundStyle(BTTheme.textMuted)
            .lineLimit(1)
            .fixedSize()
    }

    private var pillSwitcher: some View {
        ScopePillSwitcher(
            modes: ScopeMode.allCases,
            selection: mode,
            label: { $0.shortLabel },
            help: { $0.helpText },
            font: { selected in .system(size: 9, weight: selected ? .semibold : .medium) },
            horizontalPadding: 5,
            verticalPadding: 2,
            onSelect: { setMode($0) }
        )
    }

    private var hasValidBins: Bool {
        histogram.count >= 1024
    }

    /// 10 % top headroom: peaks are normalised against `maxPeak * 1.12`, so a blown sky spike
    /// tops out near 89 % of the plot instead of clipping flat against the frame edge.
    private static let peakHeadroom: Double = 1.12

    private var shadowClipped: Bool {
        guard hasValidBins else { return false }
        let total = max(1, histogram[768..<1024].reduce(0, +))
        let darkBins = histogram[768] + histogram[769]
        return Double(darkBins) / Double(total) > 0.008
    }

    private var highlightClipped: Bool {
        guard hasValidBins else { return false }
        let total = max(1, histogram[768..<1024].reduce(0, +))
        let brightBins = histogram[1022] + histogram[1023]
        return Double(brightBins) / Double(total) > 0.008
    }

    public var body: some View {
        VStack(spacing: BTSpace.xs) {
            if showHeader {
                ViewThatFits(in: .horizontal) {
                    HStack(spacing: BTSpace.xs) {
                        scopeTitle
                        Spacer(minLength: BTSpace.xs)
                        pillSwitcher
                    }
                    VStack(alignment: .leading, spacing: BTSpace.xs) {
                        scopeTitle
                        pillSwitcher
                    }
                }
            }

            ZStack {
                Canvas { context, size in
                    drawScope(in: &context, size: size)
                }
                .frame(height: height)
                .background(BTTheme.canvasWell)
                .clipShape(RoundedRectangle(cornerRadius: BTRadius.md))
                .overlay(
                    RoundedRectangle(cornerRadius: BTRadius.md)
                        .strokeBorder(BTTheme.hairline, lineWidth: 1)
                )

                // Corner clipping indicators (crisp, non-scaling hairline ring)
                VStack {
                    HStack {
                        clipIndicator(active: shadowClipped, color: BTTheme.accentCyan, label: "Shadow clipping")
                        Spacer(minLength: 0)
                        clipIndicator(active: highlightClipped, color: BTTheme.rejectRed, label: "Highlight clipping")
                    }
                    .padding(.horizontal, 6)
                    .padding(.top, 5)
                    Spacer(minLength: 0)
                }

                // Bottom lettering: Parade channel names or Luma zone stops
                VStack {
                    Spacer(minLength: 0)
                    if mode == .parade {
                        HStack(spacing: 0) {
                            ForEach(["R", "G", "B"], id: \.self) { ch in
                                Text(ch)
                                    .font(.system(size: 8.5, weight: .bold, design: .monospaced))
                                    .foregroundStyle(BTTheme.textMuted.opacity(0.75))
                                    .frame(maxWidth: .infinity)
                            }
                        }
                        .padding(.horizontal, 2)
                        .padding(.bottom, 2)
                    } else if mode == .lumaZones {
                        HStack {
                            ForEach(["-4", "-2", "0", "+2", "+4"], id: \.self) { stop in
                                Text(stop)
                                    .font(.system(size: 8.5, weight: .medium, design: .monospaced))
                                    .foregroundStyle(BTTheme.textMuted.opacity(0.8))
                                if stop != "+4" { Spacer() }
                            }
                        }
                        .padding(.horizontal, 6)
                        .padding(.bottom, 3)
                    }
                }
                .allowsHitTesting(false)
            }
            .frame(height: height)
        }
    }

    private func clipIndicator(active: Bool, color: Color, label: String) -> some View {
        Circle()
            .fill(active ? color : BTTheme.controlSurface.opacity(0.72))
            .frame(width: active ? 7 : 6, height: active ? 7 : 6)
            .overlay(
                Circle()
                    .strokeBorder(active ? color.opacity(0.65) : BTTheme.hairlineStrong, lineWidth: active ? 1.2 : 0.85)
            )
            .overlay(
                Circle()
                    .strokeBorder(Color.black.opacity(active ? 0.55 : 0.30), lineWidth: 0.6)
                    .padding(-1)
            )
            .shadow(color: active ? color.opacity(0.65) : .clear, radius: active ? 3 : 0)
            .animation(.easeOut(duration: 0.12), value: active)
            .help(active ? "\(label) active" : "No \(label.lowercased())")
    }

    private func drawScope(in context: inout GraphicsContext, size: CGSize) {
        let w = size.width
        let h = size.height
        guard w > 4, h > 4 else { return }

        // Vertical EV zone gridlines (-4..+4 EV => 8 stops)
        for step in 1..<8 {
            let x = w * CGFloat(step) / 8.0
            var line = Path()
            line.move(to: CGPoint(x: x, y: 0))
            line.addLine(to: CGPoint(x: x, y: h))
            let opacity: Double = (step == 4) ? 0.16 : 0.06
            context.stroke(line, with: .color(.white.opacity(opacity)), lineWidth: 0.75)
        }

        // Subtle horizontal mid-reference line
        var hLine = Path()
        hLine.move(to: CGPoint(x: 0, y: h * 0.5))
        hLine.addLine(to: CGPoint(x: w, y: h * 0.5))
        context.stroke(hLine, with: .color(.white.opacity(0.05)), lineWidth: 0.5)

        guard hasValidBins else { return }

        /// 10 % top headroom: every bin is scaled against `peak * 1.12`, so the tallest spike
        /// lands at ~89 % of the plot instead of clipping flat against the frame edge.
        func normalized(_ bin: UInt32, peak: Double) -> Double {
            min(1.0, Double(bin) / max(1.0, peak * Self.peakHeadroom))
        }

        // Ignore extreme 0 and 255 spikes when computing vertical peak scale so midtones stay legible
        func peakForRange(_ start: Int) -> Double {
            var peak: UInt32 = 1
            for i in 2..<254 {
                let v = histogram[start + i]
                if v > peak { peak = v }
            }
            if peak <= 1 {
                for i in 0..<256 {
                    let v = histogram[start + i]
                    if v > peak { peak = v }
                }
            }
            return Double(max(1, peak))
        }

        func curvePath(offset: Int, peak: Double, rect: CGRect, closed: Bool) -> Path {
            var path = Path()
            let yBase = rect.maxY
            let plotHeight = max(2, rect.height)
            if closed {
                path.move(to: CGPoint(x: rect.minX, y: yBase))
            }
            for i in 0..<256 {
                let x = rect.minX + CGFloat(i) / 255.0 * rect.width
                let y = yBase - CGFloat(normalized(histogram[offset + i], peak: peak)) * plotHeight
                if !closed && i == 0 {
                    path.move(to: CGPoint(x: x, y: y))
                } else {
                    path.addLine(to: CGPoint(x: x, y: y))
                }
            }
            if closed {
                path.addLine(to: CGPoint(x: rect.maxX, y: yBase))
                path.closeSubpath()
            }
            return path
        }

        let topPad: CGFloat = 8
        let usableH = max(4, h - topPad)
        let plotRect = CGRect(x: 0, y: topPad, width: w, height: usableH)

        switch mode {
        case .histogram:
            let peak = max(peakForRange(0), max(peakForRange(256), max(peakForRange(512), peakForRange(768))))
            let rPath = curvePath(offset: 0, peak: peak, rect: plotRect, closed: true)
            let gPath = curvePath(offset: 256, peak: peak, rect: plotRect, closed: true)
            let bPath = curvePath(offset: 512, peak: peak, rect: plotRect, closed: true)
            let lStroke = curvePath(offset: 768, peak: peak, rect: plotRect, closed: false)

            context.fill(rPath, with: .color(Color(red: 0.92, green: 0.28, blue: 0.28).opacity(0.38)))
            context.fill(gPath, with: .color(Color(red: 0.26, green: 0.82, blue: 0.44).opacity(0.35)))
            context.fill(bPath, with: .color(Color(red: 0.26, green: 0.54, blue: 0.96).opacity(0.38)))
            context.stroke(lStroke, with: .color(BTTheme.textPrimary.opacity(0.75)), lineWidth: 1.0)

        case .rgbOverlay:
            let laneH = (h - 6) / 3.0
            let lanes: [(Int, Color, CGFloat)] = [
                (0, Color(red: 0.95, green: 0.32, blue: 0.32), laneH),
                (256, Color(red: 0.28, green: 0.85, blue: 0.46), laneH * 2 + 2),
                (512, Color(red: 0.30, green: 0.58, blue: 0.98), laneH * 3 + 4)
            ]
            for (off, col, base) in lanes {
                let p = peakForRange(off)
                let lane = CGRect(x: 0, y: base - (laneH - 4), width: w, height: max(4, laneH - 4))
                let fillP = curvePath(offset: off, peak: p, rect: lane, closed: true)
                let strokeP = curvePath(offset: off, peak: p, rect: lane, closed: false)
                context.fill(fillP, with: .color(col.opacity(0.28)))
                context.stroke(strokeP, with: .color(col.opacity(0.9)), lineWidth: 1.0)
            }

        case .parade:
            let channels: [(offset: Int, color: Color)] = [
                (0, Color(red: 0.95, green: 0.32, blue: 0.32)),
                (256, Color(red: 0.28, green: 0.85, blue: 0.46)),
                (512, Color(red: 0.30, green: 0.58, blue: 0.98))
            ]
            let colW = w / 3.0
            for (index, channel) in channels.enumerated() {
                let colX = CGFloat(index) * colW
                let colRect = CGRect(x: colX + 1.5, y: topPad, width: max(2, colW - 3), height: usableH)

                // Column well + crisp hairline frame (DaVinci Resolve-style parade cell)
                context.fill(
                    Path(roundedRect: colRect, cornerRadius: 3),
                    with: .color(Color(red: 0.086, green: 0.086, blue: 0.094))
                )

                // Subtle 25 / 50 / 75 % graticule inside the column
                for step in 1...3 {
                    let y = colRect.minY + colRect.height * CGFloat(step) / 4.0
                    var line = Path()
                    line.move(to: CGPoint(x: colRect.minX, y: y))
                    line.addLine(to: CGPoint(x: colRect.maxX, y: y))
                    let op: Double = (step == 2) ? 0.13 : 0.07
                    context.stroke(line, with: .color(.white.opacity(op)), lineWidth: step == 2 ? 0.85 : 0.6)
                }

                let p = peakForRange(channel.offset)
                let fillP = curvePath(offset: channel.offset, peak: p, rect: colRect, closed: true)
                let strokeP = curvePath(offset: channel.offset, peak: p, rect: colRect, closed: false)
                context.fill(fillP, with: .color(channel.color.opacity(0.34)))
                context.stroke(strokeP, with: .color(channel.color.opacity(0.95)), lineWidth: 1.1)

                context.stroke(
                    Path(roundedRect: colRect, cornerRadius: 3),
                    with: .color(.white.opacity(0.10)),
                    lineWidth: 1
                )

                // Column separator rule between the three cells
                if index < channels.count - 1 {
                    var sep = Path()
                    let sepX = colX + colW
                    sep.move(to: CGPoint(x: sepX, y: topPad + 2))
                    sep.addLine(to: CGPoint(x: sepX, y: h - 2))
                    context.stroke(sep, with: .color(.white.opacity(0.09)), lineWidth: 1)
                }
            }

        case .lumaZones:
            // 9 tonal zones (Zones I..IX) matching Tone Equalizer 9 EV bands
            var zoneTotals = [Double](repeating: 0, count: 9)
            for z in 0..<9 {
                let lo = Int(Double(z) * 256.0 / 9.0)
                let hi = min(256, Int(Double(z + 1) * 256.0 / 9.0))
                var sum: UInt64 = 0
                for b in lo..<hi { sum += UInt64(histogram[768 + b]) }
                zoneTotals[z] = Double(sum)
            }
            let maxZone = max(1.0, zoneTotals.max() ?? 1.0)
            let barW = w / 9.0
            let zoneUsableH = max(4, h - 18)
            for z in 0..<9 {
                let norm = min(1.0, (zoneTotals[z] / maxZone) / Self.peakHeadroom)
                let bh = CGFloat(norm) * zoneUsableH
                let rect = CGRect(x: CGFloat(z) * barW + 2, y: h - 14 - bh, width: max(2, barW - 4), height: bh)
                let tone = 0.22 + (Double(z) / 8.0) * 0.68
                context.fill(
                    Path(roundedRect: rect, cornerRadius: 2),
                    with: .color(Color(white: tone).opacity(0.55))
                )
            }
            let lPeak = peakForRange(768)
            let lCurve = curvePath(
                offset: 768,
                peak: lPeak,
                rect: CGRect(x: 0, y: h - 14 - zoneUsableH, width: w, height: zoneUsableH),
                closed: false
            )
            context.stroke(lCurve, with: .color(BTTheme.accentAmber.opacity(0.9)), lineWidth: 1.2)
        }
    }
}

// MARK: - SectionPillHeader

public struct SectionPillHeader<Trailing: View>: View {
    public let title: String
    public var icon: String?
    public var count: Int?
    public var isExpanded: Binding<Bool>?
    private let trailing: Trailing

    public init(
        title: String,
        icon: String? = nil,
        count: Int? = nil,
        isExpanded: Binding<Bool>? = nil,
        @ViewBuilder trailing: () -> Trailing
    ) {
        self.title = title
        self.icon = icon
        self.count = count
        self.isExpanded = isExpanded
        self.trailing = trailing()
    }

    public var body: some View {
        HStack(spacing: BTSpace.xs) {
            if let isExpanded {
                Button {
                    withAnimation(.easeOut(duration: 0.14)) {
                        isExpanded.wrappedValue.toggle()
                    }
                } label: {
                    headerLabel
                }
                .buttonStyle(.plain)
            } else {
                headerLabel
            }

            Spacer(minLength: BTSpace.xs)

            trailing
        }
        .padding(.vertical, BTSpace.xs)
    }

    private var headerLabel: some View {
        HStack(spacing: 5) {
            if let isExpanded {
                Image(systemName: isExpanded.wrappedValue ? "chevron.down" : "chevron.right")
                    .font(.system(size: 8.5, weight: .bold))
                    .foregroundStyle(BTTheme.textMuted)
                    .frame(width: 10)
            }
            if let icon {
                Image(systemName: icon)
                    .font(.system(size: 10.5, weight: .medium))
                    .foregroundStyle(BTTheme.textSecondary)
            }
            Text(title.uppercased())
                .font(BTTheme.fontSection)
                .tracking(0.8)
                .foregroundStyle(BTTheme.textSecondary)
            if let count, count > 0 {
                Text("\(count)")
                    .font(.system(size: 9.5, weight: .semibold, design: .monospaced))
                    .foregroundStyle(BTTheme.accentAmber)
                    .padding(.horizontal, 5)
                    .padding(.vertical, 1)
                    .background(
                        Capsule()
                            .fill(BTTheme.accentAmber.opacity(0.14))
                    )
            }
        }
    }
}

public extension SectionPillHeader where Trailing == EmptyView {
    init(
        title: String,
        icon: String? = nil,
        count: Int? = nil,
        isExpanded: Binding<Bool>? = nil
    ) {
        self.init(title: title, icon: icon, count: count, isExpanded: isExpanded) {
            EmptyView()
        }
    }
}

// MARK: - DarkroomBadge

public struct DarkroomBadge: View {
    public let text: String
    public var tint: Color
    public var filled: Bool
    public var icon: String?

    public init(
        _ text: String,
        tint: Color = BTTheme.accentAmber,
        filled: Bool = false,
        icon: String? = nil
    ) {
        self.text = text
        self.tint = tint
        self.filled = filled
        self.icon = icon
    }

    public var body: some View {
        HStack(spacing: 3) {
            if let icon {
                Image(systemName: icon)
                    .font(.system(size: 9, weight: .semibold))
            }
            Text(text)
                .font(BTTheme.fontBadge)
                .monospacedDigit()
        }
        .foregroundStyle(filled ? BTTheme.canvasWell : tint)
        .padding(.horizontal, 6)
        .padding(.vertical, 2.5)
        .btCapsule(fill: filled ? tint : tint.opacity(0.14), stroke: tint.opacity(filled ? 0.0 : 0.35))
    }
}

// MARK: - CompactIconToggle

public struct CompactIconToggle: View {
    public let systemImage: String
    public var label: String?
    public let isOn: Bool
    public var tint: Color
    public var helpText: String
    public let action: () -> Void

    @State private var isHovering = false

    public init(
        systemImage: String,
        label: String? = nil,
        isOn: Bool,
        tint: Color = BTTheme.accentAmber,
        helpText: String = "",
        action: @escaping () -> Void
    ) {
        self.systemImage = systemImage
        self.label = label
        self.isOn = isOn
        self.tint = tint
        self.helpText = helpText
        self.action = action
    }

    public var body: some View {
        Button(action: action) {
            HStack(spacing: 4) {
                Image(systemName: systemImage)
                    .font(.system(size: 11.5, weight: .medium))
                if let label, !label.isEmpty {
                    Text(label)
                        .font(.system(size: 11, weight: isOn ? .semibold : .medium))
                }
            }
            .foregroundStyle(isOn ? tint : (isHovering ? BTTheme.textPrimary : BTTheme.textSecondary))
        .padding(.horizontal, label == nil ? 7 : 8)
        .padding(.vertical, 4)
        .frame(minHeight: 24)
        .btCard(
            BTRadius.md,
            fill: isOn ? tint.opacity(0.16) : (isHovering ? BTTheme.controlSurface : BTTheme.panelSurface),
            stroke: isOn ? tint.opacity(0.45) : BTTheme.hairline
        )
        }
        .buttonStyle(.plain)
        .onHover { isHovering = $0 }
        .help(helpText)
    }
}

// MARK: - Semantic Slider Gradients

public extension SliderGradient {
    var colors: [Color] {
        switch self {
        case .temp:
            return [
                Color(red: 0.28, green: 0.47, blue: 0.95),
                Color(red: 0.62, green: 0.72, blue: 0.92),
                Color(red: 0.85, green: 0.85, blue: 0.86),
                Color(red: 0.95, green: 0.79, blue: 0.45),
                Color(red: 0.93, green: 0.55, blue: 0.22)
            ]
        case .tint:
            return [
                Color(red: 0.24, green: 0.72, blue: 0.42),
                Color(red: 0.55, green: 0.60, blue: 0.58),
                Color(red: 0.88, green: 0.35, blue: 0.72)
            ]
        case .exposure:
            return [
                Color(red: 0.06, green: 0.06, blue: 0.07),
                Color(red: 0.34, green: 0.34, blue: 0.36),
                Color(red: 0.96, green: 0.96, blue: 0.97)
            ]
        case .saturation:
            return [
                Color(red: 0.52, green: 0.53, blue: 0.56),
                BTTheme.accentCyan,
                BTTheme.accentAmber
            ]
        }
    }
}

// MARK: - Compact Live Scope Initializer

public extension LiveScopeView {
    /// `compact` collapses the header and shrinks the plot to 56pt for floating overlays.
    init(histogram: [UInt32], compact: Bool) {
        self.init(histogram: histogram, height: compact ? 56 : 92, showHeader: !compact)
    }
}

// MARK: - DarkroomPillButton

public struct DarkroomPillButton: View {
    public let title: String
    public var systemImage: String?
    public let isActive: Bool
    public let accent: Color
    public var compact: Bool = false
    public let action: () -> Void

    @State private var isHovering = false

    public init(
        _ title: String,
        systemImage: String? = nil,
        isActive: Bool = false,
        accent: Color = BTTheme.accentAmber,
        compact: Bool = false,
        action: @escaping () -> Void
    ) {
        self.title = title
        self.systemImage = systemImage
        self.isActive = isActive
        self.accent = accent
        self.compact = compact
        self.action = action
    }

    public var body: some View {
        let hPad: CGFloat = compact ? BTSpace.sm : 11
        let height: CGFloat = compact ? 24 : 26
        let fg = isActive ? accent : (isHovering ? BTTheme.textPrimary : BTTheme.textSecondary)
        let bg = isActive ? accent.opacity(compact ? 0.16 : 0.15)
            : (isHovering ? BTTheme.controlSurface : (compact ? BTTheme.panelSurface : BTTheme.panelSurface.opacity(0.85)))
        let stroke = isActive ? accent.opacity(compact ? 0.45 : 0.5) : BTTheme.hairline

        return Button(action: action) {
            HStack(spacing: compact ? 4 : 5) {
                if let systemImage {
                    Image(systemName: systemImage)
                        .font(.system(size: compact ? 10.5 : 11, weight: .medium))
                }
                Text(title)
                    .font(.system(size: compact ? 11 : 11.5, weight: isActive ? .semibold : .medium))
                    .lineLimit(1)
            }
            .foregroundStyle(fg)
            .padding(.horizontal, hPad)
            .frame(height: height)
            .background(
                Group {
                    if compact {
                        RoundedRectangle(cornerRadius: BTRadius.sm).fill(bg)
                    } else {
                        Capsule().fill(bg)
                    }
                }
            )
            .overlay(
                Group {
                    if compact {
                        RoundedRectangle(cornerRadius: BTRadius.sm).strokeBorder(stroke, lineWidth: 0.75)
                    } else {
                        Capsule().strokeBorder(stroke, lineWidth: 0.75)
                    }
                }
            )
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .onHover { isHovering = $0 }
    }
}

public struct DarkroomChipButton: View {
    public let title: String
    public var systemImage: String? = nil
    public let isActive: Bool
    public var activeText: Color = BTTheme.canvasWell
    public var inactiveText: Color = BTTheme.textSecondary
    public var activeFill: Color = BTTheme.accentAmber
    public var inactiveFill: Color = Color.clear
    public var activeStroke: Color = Color.clear
    public var inactiveStroke: Color = Color.clear
    public var height: CGFloat = 22
    public var horizontalPadding: CGFloat = 9
    public var cornerRadius: CGFloat = BTRadius.sm
    public var fontSize: CGFloat = 11
    public var weightWhenInactive: Font.Weight = .regular
    public var fixedSizeLabel: Bool = false
    public var expand: Bool = false
    public let action: () -> Void

    public var body: some View {
        Button(action: action) {
            HStack(spacing: 4) {
                if let systemImage {
                    Image(systemName: systemImage)
                        .font(.system(size: fontSize, weight: .medium))
                }
                Text(title)
                    .font(.system(size: fontSize, weight: isActive ? .semibold : weightWhenInactive))
                    .lineLimit(1)
            }
            .fixedSize(horizontal: fixedSizeLabel, vertical: false)
            .foregroundStyle(isActive ? activeText : inactiveText)
            .padding(.horizontal, horizontalPadding)
            .frame(maxWidth: expand ? .infinity : nil)
            .frame(height: height)
            .btCard(
                cornerRadius,
                fill: isActive ? activeFill : inactiveFill,
                stroke: isActive ? activeStroke : inactiveStroke
            )
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
    }
}

public extension View {
    func btCard(
        _ radius: CGFloat = BTRadius.md,
        fill: Color = BTTheme.panelSurface,
        stroke: Color = BTTheme.hairline,
        lineWidth: CGFloat = 0.75
    ) -> some View {
        background(RoundedRectangle(cornerRadius: radius).fill(fill))
            .overlay(RoundedRectangle(cornerRadius: radius).strokeBorder(stroke, lineWidth: lineWidth))
    }

    func btCapsule(
        fill: Color = BTTheme.panelSurface,
        stroke: Color = BTTheme.hairline,
        lineWidth: CGFloat = 0.75
    ) -> some View {
        background(Capsule().fill(fill))
            .overlay(Capsule().strokeBorder(stroke, lineWidth: lineWidth))
    }
}

// MARK: - SchemaModuleEditor (Any ModuleSpec -> Native Controls, Zero Raw JSON)

public struct SchemaModuleEditor: View {
    @Bindable public var doc: PipeDocument
    public let spec: ModuleSpec
    public var instance: Int
    public var showHeader: Bool

    public init(doc: PipeDocument, spec: ModuleSpec, instance: Int = 0, showHeader: Bool = true) {
        self._doc = Bindable(doc)
        self.spec = spec
        self.instance = instance
        self.showHeader = showHeader
    }

    private var enabled: Bool { doc.isOpEnabled(spec.op, instance: instance) }

    public var body: some View {
        VStack(alignment: .leading, spacing: BTSpace.sm) {
            if showHeader {
                headerRow
            }

            if !spec.presets.isEmpty {
                SchemaFlowRow(spacing: BTSpace.xs) {
                    ForEach(spec.presets) { preset in
                        Button {
                            doc.applyPreset(op: spec.op, instance: instance, preset: preset)
                        } label: {
                            Text(preset.name)
                                .font(.system(size: 10.5, weight: .medium))
                                .foregroundStyle(BTTheme.textPrimary)
                                .padding(.horizontal, 8)
                                .frame(height: 22)
                                .btCapsule(fill: BTTheme.controlSurface)
                        }
                        .buttonStyle(.plain)
                    }
                }
            }

            ForEach(spec.params) { param in
                paramRow(param)
            }

            if spec.params.isEmpty {
                Text(spec.summary)
                    .font(BTTheme.fontCaption)
                    .foregroundStyle(BTTheme.textMuted)
                    .fixedSize(horizontal: false, vertical: true)
            }
        }
        .opacity(enabled ? 1.0 : 0.62)
        .animation(.easeOut(duration: 0.12), value: enabled)
    }

    private var headerRow: some View {
        HStack(spacing: BTSpace.xs) {
            Toggle("", isOn: Binding(
                get: { enabled },
                set: { doc.setOpEnabled(spec.op, instance: instance, $0) }
            ))
            .toggleStyle(.switch)
            .controlSize(.mini)
            .labelsHidden()
            .tint(BTTheme.accentAmber)

            VStack(alignment: .leading, spacing: 1) {
                Text(spec.displayName)
                    .font(.system(size: 11.5, weight: .semibold))
                    .foregroundStyle(enabled ? BTTheme.textPrimary : BTTheme.textMuted)
                    .lineLimit(1)
                Text(spec.technicalName)
                    .font(BTTheme.fontBadge)
                    .foregroundStyle(BTTheme.textMuted)
                    .lineLimit(1)
                    .truncationMode(.middle)
            }

            Spacer(minLength: BTSpace.xs)

            Button {
                doc.resetOp(op: spec.op, instance: instance)
            } label: {
                Image(systemName: "arrow.counterclockwise")
                    .font(.system(size: 9.5, weight: .medium))
                    .foregroundStyle(BTTheme.textMuted)
                    .frame(width: 18, height: 18)
            }
            .buttonStyle(.plain)
            .help("Reset \(spec.displayName) to defaults")
        }
    }

    @ViewBuilder
    private func paramRow(_ param: ParamSpec) -> some View {
        switch param.kind {
        case .slider:
            OpticalSlider(
                label: param.label,
                value: doc.doubleBinding(op: spec.op, instance: instance, key: param.id, fallback: param.defaultValue),
                range: param.min < param.max ? param.min...param.max : param.min...(param.min + 1.0),
                defaultValue: param.defaultValue,
                unit: param.unit,
                precision: param.precision,
                gradient: param.gradient?.colors,
                onEditingChanged: doc.coalesceHandler
            )

        case .toggle:
            Toggle(isOn: boolBinding(param)) {
                Text(param.label)
                    .font(BTTheme.fontLabel)
                    .foregroundStyle(BTTheme.textSecondary)
            }
            .toggleStyle(.switch)
            .controlSize(.mini)
            .tint(BTTheme.accentAmber)

        case .choice(let options):
            HStack(spacing: BTSpace.xs) {
                Text(param.label)
                    .font(BTTheme.fontLabel)
                    .foregroundStyle(BTTheme.textSecondary)
                    .lineLimit(1)
                Spacer(minLength: 0)
                Picker("", selection: intBinding(param)) {
                    ForEach(options.indices, id: \.self) { idx in
                        Text(options[idx].0).tag(options[idx].1)
                    }
                }
                .labelsHidden()
                .pickerStyle(.menu)
                .controlSize(.mini)
                .frame(maxWidth: 150)
            }

        case .stringPath:
            HStack(spacing: BTSpace.xs) {
                Text(param.label)
                    .font(BTTheme.fontLabel)
                    .foregroundStyle(BTTheme.textSecondary)
                    .lineLimit(1)
                Spacer(minLength: BTSpace.xs)
                let current = doc.paramString(op: spec.op, instance: instance, key: param.id, fallback: "")
                Text(current.isEmpty ? "None" : URL(fileURLWithPath: current).lastPathComponent)
                    .font(BTTheme.fontNumeric)
                    .foregroundStyle(current.isEmpty ? BTTheme.textMuted : BTTheme.textPrimary)
                    .lineLimit(1)
                    .truncationMode(.middle)
                Button("Choose\u{2026}") {
                    chooseFile(param)
                }
                .buttonStyle(.plain)
                .font(.system(size: 10.5, weight: .medium))
                .foregroundStyle(BTTheme.accentAmber)
                .padding(.horizontal, 8)
                .frame(height: 20)
                .btCard(BTRadius.sm, fill: BTTheme.controlSurface)
            }

        case .evBands9:
            SchemaEVBands(
                doc: doc,
                op: spec.op,
                instance: instance,
                key: param.id,
                label: param.label,
                maxEV: max(0.01, param.max)
            )

        case .hsl8:
            SchemaHSL8(doc: doc, op: spec.op, instance: instance, label: param.label)
        }
    }

    private func chooseFile(_ param: ParamSpec) {
        if let url = PipeDocument.runOpenPanel(title: "Choose File for \(param.label)") {
            doc.setParam(op: spec.op, instance: instance, key: param.id, value: .string(url.path))
        }
    }

    private func boolBinding(_ param: ParamSpec) -> Binding<Bool> {
        Binding(
            get: { doc.paramBool(op: spec.op, instance: instance, key: param.id, fallback: param.defaultValue != 0) },
            set: { doc.setParam(op: spec.op, instance: instance, key: param.id, value: .bool($0)) }
        )
    }

    private func intBinding(_ param: ParamSpec) -> Binding<Int> {
        Binding(
            get: { doc.paramInt(op: spec.op, instance: instance, key: param.id, fallback: Int(param.defaultValue)) },
            set: { doc.setParam(op: spec.op, instance: instance, key: param.id, value: .int($0)) }
        )
    }
}

// MARK: - Shared Darkroom Filmstrip & Tone Mapper Bar

public struct DarkroomFilmstrip: View {
    @Bindable public var doc: PipeDocument
    public var cellWidth: CGFloat = 68
    public var cellHeight: CGFloat = 52
    public var cornerRadius: CGFloat = 0

    public init(doc: PipeDocument, cellWidth: CGFloat = 68, cellHeight: CGFloat = 52, cornerRadius: CGFloat = 0) {
        self._doc = Bindable(doc)
        self.cellWidth = cellWidth
        self.cellHeight = cellHeight
        self.cornerRadius = cornerRadius
    }

    public static func pickColor(for flag: String) -> Color {
        switch flag {
        case "pick":   return BTTheme.pickGreen
        case "review": return BTTheme.accentAmber
        case "reject": return BTTheme.rejectRed
        default:       return BTTheme.textMuted.opacity(0.6)
        }
    }

    public var body: some View {
        ZStack {
            if cornerRadius > 0 {
                RoundedRectangle(cornerRadius: cornerRadius)
                    .fill(BTTheme.chromeBase.opacity(0.86))
                    .overlay(RoundedRectangle(cornerRadius: cornerRadius).strokeBorder(BTTheme.hairline, lineWidth: 0.75))
            } else {
                BTTheme.chromeBase
            }
            let items = doc.filteredPhotos
            if items.isEmpty {
                HStack(spacing: BTSpace.sm) {
                    Image(systemName: "photo.on.rectangle.angled")
                        .font(.system(size: 12))
                        .foregroundStyle(BTTheme.textMuted)
                    Text("No photos in folder")
                        .font(BTTheme.fontCaption)
                        .foregroundStyle(BTTheme.textMuted)
                }
            } else {
                ScrollView(.horizontal, showsIndicators: false) {
                    LazyHStack(spacing: BTSpace.xs) {
                        ForEach(items) { photo in
                            let selected = photo.url == doc.currentPhotoURL
                            Button {
                                doc.loadPhoto(photo.url)
                            } label: {
                                ZStack(alignment: .topTrailing) {
                                    Group {
                                        if let thumb = photo.thumbnail {
                                            Image(nsImage: thumb)
                                                .resizable()
                                                .aspectRatio(contentMode: .fill)
                                        } else {
                                            RoundedRectangle(cornerRadius: BTRadius.sm)
                                                .fill(BTTheme.panelSurface)
                                                .overlay(
                                                    Image(systemName: "photo")
                                                        .font(.system(size: 12))
                                                        .foregroundStyle(BTTheme.textMuted)
                                                )
                                        }
                                    }
                                    .frame(width: cellWidth, height: cellHeight)
                                    .clipShape(RoundedRectangle(cornerRadius: BTRadius.sm))

                                    Circle()
                                        .fill(Self.pickColor(for: photo.pickFlag))
                                        .frame(width: 6, height: 6)
                                        .padding(4)
                                }
                                .overlay(
                                    RoundedRectangle(cornerRadius: BTRadius.sm)
                                        .strokeBorder(selected ? BTTheme.accentAmber : BTTheme.hairline, lineWidth: selected ? 1.5 : 0.75)
                                )
                                .contentShape(Rectangle())
                            }
                            .buttonStyle(.plain)
                            .help(photo.filename)
                        }
                    }
                    .padding(.horizontal, BTSpace.md)
                    .padding(.vertical, BTSpace.xs)
                }
            }
        }
    }
}

public struct ToneMapperSegmentedBar: View {
    @Bindable public var doc: PipeDocument

    public init(doc: PipeDocument) {
        self._doc = Bindable(doc)
    }

    public var body: some View {
        HStack(spacing: 2) {
            chip("AgX", op: "agx")
            chip("Sigmoid", op: "sigmoid")
            chip("Filmic", op: "filmicrgb")
        }
        .padding(2)
        .btCard(BTRadius.md, fill: BTTheme.chromeBase)
    }

    private func chip(_ title: String, op: String) -> some View {
        DarkroomChipButton(title: title, isActive: doc.activeToneMapper == op, expand: true) {
            doc.setToneMapper(op)
        }
        .help("\(title) tone mapping")
    }
}

// MARK: - 9-Band EV Bar (Tone Equalizer)

struct SchemaEVBands: View {
    let doc: PipeDocument
    let op: String
    let instance: Int
    let key: String
    let label: String
    let maxEV: Double

    @State private var isDragging = false

    private var bands: [Double] {
        doc.paramArray(op: op, instance: instance, key: key, count: 9, fallback: 0.0)
    }

    private func write(_ index: Int, _ value: Double) {
        var next = bands
        guard next.indices.contains(index) else { return }
        next[index] = min(maxEV, max(-maxEV, value))
        doc.setParam(
            op: op,
            instance: instance,
            key: key,
            value: .array(next.map { JSONVal.double($0) })
        )
    }

    var body: some View {
        VStack(alignment: .leading, spacing: BTSpace.xs) {
            HStack {
                Text(label)
                    .font(BTTheme.fontLabel)
                    .foregroundStyle(BTTheme.textSecondary)
                Spacer(minLength: 0)
                Text(String(format: "%+.2f EV", bands.reduce(0, +) / 9.0))
                    .font(BTTheme.fontNumeric)
                    .monospacedDigit()
                    .foregroundStyle(BTTheme.textMuted)
            }

            HStack(spacing: 3) {
                ForEach(0..<9, id: \.self) { index in
                    GeometryReader { geo in
                        let value = bands.indices.contains(index) ? bands[index] : 0.0
                        let frac = max(-1.0, min(1.0, value / maxEV))
                        let halfHeight: CGFloat = geo.size.height * 0.5 - 3.0
                        let barHeight: CGFloat = CGFloat(abs(frac)) * halfHeight

                        ZStack {
                            RoundedRectangle(cornerRadius: 2)
                                .fill(BTTheme.canvasWell)

                            Rectangle()
                                .fill(BTTheme.hairline)
                                .frame(height: 0.75)

                            RoundedRectangle(cornerRadius: 2)
                                .fill(frac >= 0 ? BTTheme.accentAmber.opacity(0.8) : BTTheme.accentCyan.opacity(0.8))
                                .frame(width: max(2, geo.size.width - 4), height: max(1, barHeight))
                                .offset(y: frac >= 0 ? -barHeight * 0.5 : barHeight * 0.5)
                        }
                        .contentShape(Rectangle())
                        .gesture(
                            DragGesture(minimumDistance: 0)
                                .onChanged { drag in
                                    if !isDragging {
                                        isDragging = true
                                        doc.coalesceHandler(true)
                                    }
                                    let dy = Double(drag.location.y) - Double(geo.size.height) * 0.5
                                    write(index, -(dy / (Double(geo.size.height) * 0.5)) * maxEV)
                                }
                                .onEnded { _ in
                                    doc.coalesceHandler(false)
                                    isDragging = false
                                }
                        )
                    }
                    .frame(height: 54)
                }
            }
        }
    }
}

// MARK: - 8-Hue HSL Editor (Color Equalizer)

struct SchemaHSL8: View {
    let doc: PipeDocument
    let op: String
    let instance: Int
    let label: String

    @State private var selectedBand = 0

    private static let bandNames = ["Red", "Orange", "Yellow", "Green", "Cyan", "Blue", "Violet", "Magenta"]
    private static let bandKeys = ["red", "orange", "yellow", "green", "cyan", "blue", "lavender", "magenta"]
    private static let bandColors: [Color] = [
        Color(red: 0.92, green: 0.28, blue: 0.28),
        Color(red: 0.95, green: 0.55, blue: 0.20),
        Color(red: 0.93, green: 0.84, blue: 0.25),
        Color(red: 0.35, green: 0.78, blue: 0.35),
        Color(red: 0.28, green: 0.80, blue: 0.78),
        Color(red: 0.30, green: 0.50, blue: 0.92),
        Color(red: 0.58, green: 0.36, blue: 0.86),
        Color(red: 0.88, green: 0.34, blue: 0.72)
    ]

    private func key(_ channel: String) -> String {
        let index = min(max(0, selectedBand), Self.bandKeys.count - 1)
        return "\(channel)_\(Self.bandKeys[index])"
    }

    private func binding(_ channel: String) -> Binding<Double> {
        Binding(
            get: { doc.paramDouble(op: op, instance: instance, key: key(channel), fallback: 0.0) },
            set: { doc.setParam(op: op, instance: instance, key: key(channel), value: .double($0)) }
        )
    }

    var body: some View {
        VStack(alignment: .leading, spacing: BTSpace.sm) {
            Text(label)
                .font(BTTheme.fontLabel)
                .foregroundStyle(BTTheme.textSecondary)

            HStack(spacing: 3) {
                ForEach(0..<8, id: \.self) { band in
                    Button {
                        selectedBand = band
                    } label: {
                        RoundedRectangle(cornerRadius: 2)
                            .fill(Self.bandColors[band])
                            .frame(height: 16)
                            .overlay(
                                RoundedRectangle(cornerRadius: 2)
                                    .strokeBorder(
                                        selectedBand == band ? BTTheme.textPrimary : Color.clear,
                                        lineWidth: 1.5
                                    )
                            )
                            .opacity(selectedBand == band ? 1.0 : 0.55)
                    }
                    .buttonStyle(.plain)
                    .help(Self.bandNames[band])
                }
            }

            Text(Self.bandNames[min(max(0, selectedBand), Self.bandNames.count - 1)])
                .font(BTTheme.fontBadge)
                .foregroundStyle(BTTheme.textMuted)

            OpticalSlider(
                label: "Hue",
                value: binding("hue"),
                range: -1.0...1.0,
                defaultValue: 0.0,
                precision: 2,
                gradient: Self.bandColors,
                onEditingChanged: doc.coalesceHandler
            )
            OpticalSlider(
                label: "Saturation",
                value: binding("sat"),
                range: -1.0...1.0,
                defaultValue: 0.0,
                precision: 2,
                onEditingChanged: doc.coalesceHandler
            )
            OpticalSlider(
                label: "Brightness",
                value: binding("bright"),
                range: -1.0...1.0,
                defaultValue: 0.0,
                precision: 2,
                onEditingChanged: doc.coalesceHandler
            )
        }
    }
}

// MARK: - Minimal Wrapping Row (no external dependencies)

struct SchemaFlowRow: Layout {
    var spacing: CGFloat = 4

    func sizeThatFits(proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) -> CGSize {
        let maxWidth = proposal.width ?? .infinity
        var x: CGFloat = 0
        var y: CGFloat = 0
        var rowHeight: CGFloat = 0
        var widest: CGFloat = 0

        for subview in subviews {
            let size = subview.sizeThatFits(.unspecified)
            if x > 0 && x + size.width > maxWidth {
                widest = max(widest, x - spacing)
                x = 0
                y += rowHeight + spacing
                rowHeight = 0
            }
            x += size.width + spacing
            rowHeight = max(rowHeight, size.height)
            widest = max(widest, x - spacing)
        }
        let height = subviews.isEmpty ? 0 : y + rowHeight
        return CGSize(width: maxWidth == .infinity ? widest : min(widest, maxWidth), height: height)
    }

    func placeSubviews(
        in bounds: CGRect,
        proposal: ProposedViewSize,
        subviews: Subviews,
        cache: inout ()
    ) {
        var x = bounds.minX
        var y = bounds.minY
        var rowHeight: CGFloat = 0

        for subview in subviews {
            let size = subview.sizeThatFits(.unspecified)
            if x > bounds.minX && x + size.width > bounds.maxX {
                x = bounds.minX
                y += rowHeight + spacing
                rowHeight = 0
            }
            subview.place(
                at: CGPoint(x: x, y: y),
                anchor: .topLeading,
                proposal: ProposedViewSize(size)
            )
            x += size.width + spacing
            rowHeight = max(rowHeight, size.height)
        }
    }
}

