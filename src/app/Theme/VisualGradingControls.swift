import SwiftUI
import AppKit

// MARK: - Shared Grading Helpers

/// Modifier-key probing for precision grading gestures.
@inline(__always)
func btOptionHeld() -> Bool {
    NSEvent.modifierFlags.contains(.option)
}

// MARK: - ColorWheelControl (DaVinci Resolve-Style Tactile Chroma Wheel)

public struct ColorWheelControl: View {
    public let title: String
    @Binding public var hueDeg: Double
    @Binding public var chroma: Double
    @Binding public var luminance: Double
    public var size: CGFloat
    public var maxChroma: Double
    public var onEditingChanged: ((Bool) -> Void)?

    @State private var isDraggingWheel = false
    @State private var isHoveringWheel = false
    @State private var grabOffset: CGSize = .zero
    @State private var lastPressTime: Date?
    @State private var lastPressPoint: CGPoint?
    @State private var gateActive = false
    @State private var lastLuminancePress: Date?
    @State private var isDraggingLuminance = false
    @State private var luminanceGate = false

    public init(
        title: String,
        hueDeg: Binding<Double>,
        chroma: Binding<Double>,
        luminance: Binding<Double>,
        size: CGFloat = 112,
        maxChroma: Double = 0.5,
        onEditingChanged: ((Bool) -> Void)? = nil
    ) {
        self.title = title
        self._hueDeg = hueDeg
        self._chroma = chroma
        self._luminance = luminance
        self.size = size
        self.maxChroma = max(0.01, maxChroma)
        self.onEditingChanged = onEditingChanged
    }

    private var isModified: Bool {
        chroma > 0.001 || abs(luminance) > 0.001
    }

    private var clampedChroma: Double {
        min(maxChroma, max(0, chroma))
    }

    /// Puck position inside the wheel, in points from the centre.
    private var puckRadius: CGFloat {
        CGFloat(clampedChroma / maxChroma) * (size * 0.5 - 9)
    }

    private var puckPoint: CGPoint {
        let rad = hueDeg * .pi / 180.0
        let cx = size * 0.5 + CGFloat(cos(rad)) * puckRadius
        let cy = size * 0.5 - CGFloat(sin(rad)) * puckRadius
        return CGPoint(x: cx, y: cy)
    }

    private var tintColor: Color {
        Color(
            hue: (hueDeg.truncatingRemainder(dividingBy: 360) + 360)
                .truncatingRemainder(dividingBy: 360) / 360.0,
            saturation: min(1.0, clampedChroma / maxChroma),
            brightness: 0.98
        )
    }

    private func commit(center: CGPoint, location: CGPoint, fine: Bool) {
        let rawX = location.x - center.x + grabOffset.width
        let rawY = -(location.y - center.y + grabOffset.height)
        let radiusLimit = size * 0.5 - 9

        let radial = min(1.0, Double(sqrt(rawX * rawX + rawY * rawY) / max(1, radiusLimit)))
        var hue = atan2(Double(rawY), Double(rawX)) * 180.0 / .pi
        if hue < 0 { hue += 360 }

        let nextChroma = radial * maxChroma
        if fine {
            chroma = min(maxChroma, max(0, chroma + (nextChroma - clampedChroma) * 0.25))
            hueDeg = hueDeg + ((hue - hueDeg) * 0.25)
        } else {
            chroma = nextChroma
            hueDeg = hue
        }
    }

    public var body: some View {
        VStack(alignment: .leading, spacing: BTSpace.xs + 1) {
            headerRow
            wheel
            luminanceBar
        }
        .frame(width: size)
    }

    private var headerRow: some View {
        HStack(spacing: BTSpace.xs) {
            Circle()
                .fill(isModified ? BTTheme.accentAmber : Color.clear)
                .frame(width: 4, height: 4)

            Text(title)
                .font(.system(size: 10.5, weight: .semibold))
                .foregroundStyle(isModified || isDraggingWheel ? BTTheme.textPrimary : BTTheme.textSecondary)
                .lineLimit(1)
                .fixedSize()

            Spacer(minLength: 0)

            Text(String(format: "%+.2f", clampedChroma))
                .font(.system(size: 9.5, weight: .regular, design: .monospaced))
                .monospacedDigit()
                .foregroundStyle(chroma > 0.001 ? BTTheme.accentAmber : BTTheme.textMuted)
                .lineLimit(1)
                .fixedSize()
        }
        .frame(width: size)
    }

    private var wheel: some View {
        GeometryReader { geo in
            let side = min(geo.size.width, geo.size.height)
            let center = CGPoint(x: side * 0.5, y: side * 0.5)
            let radius = side * 0.5 - 9

            ZStack {
                // Chroma disk: calibrated darkroom saturation, never neon
                Circle()
                    .fill(
                        AngularGradient(
                            colors: Self.tintRing,
                            center: .center,
                            startAngle: .degrees(0),
                            endAngle: .degrees(360)
                        )
                    )
                    .overlay(
                        Circle()
                            .fill(
                                RadialGradient(
                                    colors: [
                                        Color(red: 0.10, green: 0.10, blue: 0.11).opacity(0.98),
                                        Color(red: 0.10, green: 0.10, blue: 0.11).opacity(0.62),
                                        Color(red: 0.10, green: 0.10, blue: 0.11).opacity(0.0),
                                        Color(red: 0.10, green: 0.10, blue: 0.11).opacity(0.0)
                                    ],
                                    center: .center,
                                    startRadius: 0,
                                    endRadius: radius
                                )
                            )
                    )
                    .saturation(0.86)
                    .brightness(-0.06)
                    .padding(9)

                // Neutral hairlines + centre crosshair
                Circle()
                    .strokeBorder(
                        isHoveringWheel ? Color.white.opacity(0.26) : BTTheme.hairlineStrong,
                        lineWidth: 1
                    )
                    .padding(9)

                Circle()
                    .strokeBorder(Color.white.opacity(0.045), lineWidth: 0.75)
                    .padding(9 + radius * 0.34)

                Circle()
                    .strokeBorder(Color.white.opacity(0.045), lineWidth: 0.75)
                    .padding(9 + radius * 0.67)

                Path { p in
                    p.move(to: CGPoint(x: center.x - 5, y: center.y))
                    p.addLine(to: CGPoint(x: center.x + 5, y: center.y))
                    p.move(to: CGPoint(x: center.x, y: center.y - 5))
                    p.addLine(to: CGPoint(x: center.x, y: center.y + 5))
                }
                .stroke(Color.white.opacity(0.34), lineWidth: 0.9)

                // Vector line centre -> puck, showing the exact current tint
                if clampedChroma > 0.002 {
                    Path { p in
                        p.move(to: center)
                        p.addLine(to: puckPoint)
                    }
                    .stroke(
                        LinearGradient(
                            colors: [Color.white.opacity(0.20), tintColor.opacity(0.92)],
                            startPoint: .center,
                            endPoint: UnitPoint(x: puckPoint.x / max(1, side), y: puckPoint.y / max(1, side))
                        ),
                        style: StrokeStyle(lineWidth: 1.4, lineCap: .round)
                    )
                }

                // Draggable glowing puck
                Circle()
                    .fill(tintColor)
                    .frame(width: isDraggingWheel ? 13 : 11, height: isDraggingWheel ? 13 : 11)
                    .overlay(
                        Circle().strokeBorder(Color.white.opacity(0.92), lineWidth: 1.4)
                    )
                    .overlay(
                        Circle().strokeBorder(Color.black.opacity(0.45), lineWidth: 0.6).padding(-1.5)
                    )
                    .shadow(color: tintColor.opacity(clampedChroma > 0.002 ? 0.85 : 0.35), radius: isDraggingWheel ? 6 : 4)
                    .shadow(color: Color.black.opacity(0.5), radius: 2, y: 1)
                    .position(puckPoint)

                // Centre reset handle when neutral
                if clampedChroma <= 0.002 {
                    Circle()
                        .fill(Color.white.opacity(0.75))
                        .frame(width: 3, height: 3)
                        .position(center)
                }
            }
            .contentShape(Rectangle())
            .gesture(
                DragGesture(minimumDistance: 0)
                    .onChanged { drag in
                        let fine = btOptionHeld()
                        if !isDraggingWheel {
                            isDraggingWheel = true
                            // Rapid second press on the same spot = double-click reset.
                            let now = Date()
                            if let t = lastPressTime, now.timeIntervalSince(t) < 0.42,
                               let p = lastPressPoint,
                               hypot(p.x - drag.startLocation.x, p.y - drag.startLocation.y) < 12 {
                                onEditingChanged?(true)
                                hueDeg = 0
                                chroma = 0
                                onEditingChanged?(false)
                                gateActive = true
                                lastPressTime = nil
                                lastPressPoint = nil
                                return
                            }
                            gateActive = false
                            lastPressTime = now
                            lastPressPoint = drag.startLocation
                            onEditingChanged?(true)
                            // Grab offset lets a click on the puck drag it without snapping to centre.
                            if clampedChroma > 0.002 {
                                let dx = puckPoint.x - drag.startLocation.x
                                let dy = puckPoint.y - drag.startLocation.y
                                grabOffset = sqrt(dx * dx + dy * dy) < 12 ? CGSize(width: dx, height: dy) : .zero
                            } else {
                                grabOffset = .zero
                            }
                        }
                        guard !gateActive else { return }
                        commit(center: center, location: drag.location, fine: fine)
                    }
                    .onEnded { _ in
                        isDraggingWheel = false
                        grabOffset = .zero
                        if gateActive {
                            gateActive = false
                        } else {
                            onEditingChanged?(false)
                        }
                    }
            )
            .onHover { isHoveringWheel = $0 }
            .accessibilityElement(children: .ignore)
            .accessibilityLabel("\(title) color wheel")
            .accessibilityValue(String(format: "Hue %.0f°, chroma %.2f", hueDeg, clampedChroma))
            .help("Drag to tint · ⌥ for 0.25× precision · double-click to reset")
        }
        .frame(width: size, height: size)
    }

    private var luminanceBar: some View {
        VStack(spacing: 1) {
            GeometryReader { geo in
                let barW = max(1, geo.size.width)
                let mid = barW * 0.5
                let frac = CGFloat(min(1, max(-1, luminance / 0.5)))
                let thumbX = mid + frac * (barW * 0.5 - 4)

                ZStack(alignment: .leading) {
                    RoundedRectangle(cornerRadius: 2)
                        .fill(BTTheme.canvasWell)
                        .frame(height: 9)
                        .overlay(
                            RoundedRectangle(cornerRadius: 2)
                                .strokeBorder(BTTheme.hairline, lineWidth: 0.5)
                        )

                    LinearGradient(
                        colors: [Color.black.opacity(0.55), Color(red: 0.16, green: 0.16, blue: 0.18), Color.white.opacity(0.32)],
                        startPoint: .leading,
                        endPoint: .trailing
                    )
                    .frame(width: barW, height: 7)
                    .clipShape(RoundedRectangle(cornerRadius: 2))
                    .opacity(0.55)
                    .padding(.leading, 1)

                    if abs(luminance) > 0.001 {
                        Rectangle()
                            .fill(BTTheme.accentAmber.opacity(frac > 0 ? 0.85 : 0.7))
                            .frame(width: max(0.5, abs(thumbX - mid)), height: 9)
                            .offset(x: min(mid, thumbX))
                    }

                    Rectangle()
                        .fill(BTTheme.textMuted.opacity(0.9))
                        .frame(width: 1, height: 13)
                        .offset(x: mid - 0.5)

                    Circle()
                        .fill(abs(luminance) > 0.001 ? BTTheme.accentAmber : BTTheme.textSecondary)
                        .frame(width: 8, height: 8)
                        .overlay(Circle().strokeBorder(BTTheme.canvasWell, lineWidth: 1.2))
                        .shadow(color: Color.black.opacity(0.4), radius: 1, y: 1)
                        .offset(x: thumbX - 4)
                }
                .frame(height: 13)
                .contentShape(Rectangle())
                .gesture(
                    DragGesture(minimumDistance: 0)
                        .onChanged { drag in
                            if !isDraggingLuminance {
                                isDraggingLuminance = true
                                let now = Date()
                                if let t = lastLuminancePress, now.timeIntervalSince(t) < 0.42 {
                                    lastLuminancePress = nil
                                    luminanceGate = true
                                    onEditingChanged?(true)
                                    luminance = 0
                                    onEditingChanged?(false)
                                    return
                                }
                                lastLuminancePress = now
                                luminanceGate = false
                                onEditingChanged?(true)
                            }
                            guard !luminanceGate else { return }
                            let fine = btOptionHeld()
                            let target = Double((drag.location.x - mid) / max(1, barW * 0.5 - 4)) * 0.5
                            let clamped = min(0.5, max(-0.5, target))
                            luminance = fine ? luminance + (clamped - luminance) * 0.25 : clamped
                        }
                        .onEnded { _ in
                            isDraggingLuminance = false
                            if luminanceGate {
                                luminanceGate = false
                            } else {
                                onEditingChanged?(false)
                            }
                        }
                )
                .help("Drag to lift or crush Y · ⌥ for 0.25× precision · double-click to reset")
            }
            .frame(height: 13)

            HStack(spacing: 0) {
                Text("Y")
                    .font(.system(size: 8.5, weight: .semibold, design: .monospaced))
                    .foregroundStyle(BTTheme.textMuted)
                Spacer(minLength: 0)
                Text(String(format: "%+.2f", luminance))
                    .font(.system(size: 9.5, weight: .regular, design: .monospaced))
                    .monospacedDigit()
                    .foregroundStyle(abs(luminance) > 0.001 ? BTTheme.accentAmber : BTTheme.textMuted)
                    .fixedSize()
            }
            .padding(.horizontal, 1)
        }
        .frame(width: size)
    }

    /// Calibrated darkroom tint ring — saturated enough to read the hue, dim enough to grade against.
    static let tintRing: [Color] = (0...12).map { step -> Color in
        let hue = Double(step) / 12.0
        return Color(
            hue: hue >= 1.0 ? 0 : hue,
            saturation: 0.62,
            brightness: 0.86
        )
    }
}

// MARK: - FourWayColorWheelsView (Lift / Gamma / Gain / Offset Grading Deck)

public struct FourWayColorWheelsView: View {
    public enum WheelLayout: String, CaseIterable, Identifiable, Sendable {
        case threeWay = "3-Way"
        case fourWay = "4-Way"
        case focus = "Focus"

        public var id: String { rawValue }
    }

    public enum WheelZone: String, CaseIterable, Identifiable, Sendable {
        case shadows = "Shadows"
        case midtones = "Midtones"
        case highlights = "Highlights"
        case global = "Global"

        public var id: String { rawValue }

        fileprivate var key: String {
            switch self {
            case .shadows:    return "shadows"
            case .midtones:   return "midtones"
            case .highlights: return "highlights"
            case .global:     return "global"
            }
        }
    }

    @Bindable public var doc: PipeDocument
    public var layout: Binding<WheelLayout>?
    public var maxChroma: Double

    @State private var internalLayout: WheelLayout = .threeWay
    @State private var focusZone: WheelZone = .shadows

    public init(doc: PipeDocument, layout: Binding<WheelLayout>? = nil, maxChroma: Double = 0.5) {
        self._doc = Bindable(doc)
        self.layout = layout
        self.maxChroma = maxChroma
    }

    private var activeLayout: WheelLayout {
        get { layout?.wrappedValue ?? internalLayout }
        nonmutating set {
            if let layout {
                layout.wrappedValue = newValue
            } else {
                internalLayout = newValue
            }
        }
    }

    private var coalesceHandler: (Bool) -> Void {
        { editing in
            if editing { doc.beginCoalescedEdit() } else { doc.endCoalescedEdit() }
        }
    }

    private func number(_ zone: WheelZone, _ channel: String, _ fallback: Double) -> Double {
        doc.paramDouble(op: "colorbalancergb", instance: 0, key: "\(zone.key)_\(channel)", fallback: fallback)
    }

    private func binding(_ zone: WheelZone, _ channel: String, _ fallback: Double) -> Binding<Double> {
        Binding(
            get: { number(zone, channel, fallback) },
            set: { doc.setParam(op: "colorbalancergb", instance: 0, key: "\(zone.key)_\(channel)", value: .double($0)) }
        )
    }

    private func isZoneModified(_ zone: WheelZone) -> Bool {
        number(zone, "C", 0) > 0.001 || abs(number(zone, "Y", 0)) > 0.001
    }

    private func resetAll() {
        doc.beginCoalescedEdit()
        for zone in WheelZone.allCases {
            doc.setParam(op: "colorbalancergb", instance: 0, key: "\(zone.key)_H", value: .double(0))
            doc.setParam(op: "colorbalancergb", instance: 0, key: "\(zone.key)_C", value: .double(0))
            doc.setParam(op: "colorbalancergb", instance: 0, key: "\(zone.key)_Y", value: .double(0))
        }
        doc.endCoalescedEdit()
        doc.showToast("Color wheels reset")
    }

    public var body: some View {
        VStack(alignment: .leading, spacing: BTSpace.sm) {
            header
            content
        }
    }

    private var header: some View {
        HStack(spacing: BTSpace.xs) {
            Text("COLOR WHEELS")
                .font(BTTheme.fontSection)
                .tracking(0.8)
                .foregroundStyle(BTTheme.textSecondary)
                .lineLimit(1)
                .fixedSize()

            Spacer(minLength: BTSpace.xs)

            HStack(spacing: 2) {
                ForEach(WheelLayout.allCases) { mode in
                    Button {
                        withAnimation(.easeOut(duration: 0.14)) { activeLayout = mode }
                    } label: {
                        Text(mode.rawValue)
                            .font(.system(size: 9, weight: activeLayout == mode ? .semibold : .medium))
                            .foregroundStyle(activeLayout == mode ? BTTheme.textPrimary : BTTheme.textMuted)
                            .lineLimit(1)
                            .fixedSize()
                            .padding(.horizontal, 5)
                            .padding(.vertical, 2)
                            .background(
                                RoundedRectangle(cornerRadius: BTRadius.sm)
                                    .fill(activeLayout == mode ? BTTheme.controlSurface : Color.clear)
                            )
                    }
                    .buttonStyle(.plain)
                }
            }

            Button {
                resetAll()
            } label: {
                Image(systemName: "arrow.counterclockwise")
                    .font(.system(size: 9.5, weight: .medium))
                    .foregroundStyle(BTTheme.textMuted)
                    .frame(width: 18, height: 18)
                    .background(Circle().fill(BTTheme.controlSurface.opacity(0.9)))
            }
            .buttonStyle(.plain)
            .help("Reset all four color wheels")
        }
    }

    @ViewBuilder
    private var content: some View {
        switch activeLayout {
        case .threeWay:
            VStack(spacing: BTSpace.sm) {
                HStack(alignment: .top, spacing: BTSpace.sm) {
                    wheel(.shadows, size: 92)
                    wheel(.midtones, size: 92)
                    wheel(.highlights, size: 92)
                }
            }
            .frame(maxWidth: .infinity, alignment: .leading)

        case .fourWay:
            VStack(spacing: BTSpace.sm) {
                HStack(alignment: .top, spacing: BTSpace.sm) {
                    wheel(.shadows, size: 104)
                    wheel(.midtones, size: 104)
                }
                HStack(alignment: .top, spacing: BTSpace.sm) {
                    wheel(.highlights, size: 104)
                    wheel(.global, size: 104)
                }
            }
            .frame(maxWidth: .infinity, alignment: .leading)

        case .focus:
            VStack(spacing: BTSpace.sm) {
                HStack(spacing: 2) {
                    ForEach(WheelZone.allCases) { zone in
                        Button {
                            withAnimation(.easeOut(duration: 0.12)) { focusZone = zone }
                        } label: {
                            HStack(spacing: 3) {
                                if isZoneModified(zone) {
                                    Circle()
                                        .fill(BTTheme.accentAmber)
                                        .frame(width: 3, height: 3)
                                }
                                Text(zone.rawValue)
                                    .font(.system(size: 9.5, weight: focusZone == zone ? .semibold : .medium))
                                    .foregroundStyle(focusZone == zone ? BTTheme.textPrimary : BTTheme.textMuted)
                                    .lineLimit(1)
                                    .fixedSize()
                            }
                            .padding(.horizontal, 6)
                            .frame(height: 20)
                            .frame(maxWidth: .infinity)
                            .background(
                                RoundedRectangle(cornerRadius: BTRadius.sm)
                                    .fill(focusZone == zone ? BTTheme.controlSurface : Color.clear)
                            )
                        }
                        .buttonStyle(.plain)
                    }
                }

                wheel(focusZone, size: 164)
                    .frame(maxWidth: .infinity)
            }
        }
    }

    private func wheel(_ zone: WheelZone, size: CGFloat) -> some View {
        ColorWheelControl(
            title: zone.rawValue,
            hueDeg: binding(zone, "H", 0),
            chroma: binding(zone, "C", 0),
            luminance: binding(zone, "Y", 0),
            size: size,
            maxChroma: maxChroma,
            onEditingChanged: coalesceHandler
        )
        .frame(maxWidth: .infinity, alignment: .leading)
    }
}

// MARK: - InteractiveToneCurveView (Draggable 9-Band Darkroom Spline)

public struct InteractiveToneCurveView: View {
    @Bindable public var doc: PipeDocument

    public static let bandCount = 9
    /// EV stops addressed by the nine `toneequal` bands, black to white.
    public static let bandStops: [Double] = [-8, -6, -4, -3, -2, -1, 0, 1, 2]
    public static let bandLabels = ["Blk", "Shd", "Mid", "Hi", "Wht"]

    @State private var draggingBand: Int?
    @State private var hoverBand: Int?
    @State private var isDragging = false
    @State private var lastPressTime: Date?
    @State private var lastPressPoint: CGPoint?
    @State private var gateActive = false

    public init(doc: PipeDocument) {
        self._doc = Bindable(doc)
    }

    private var bands: [Double] {
        doc.paramArray(op: "toneequal", instance: 0, key: "ev", count: Self.bandCount, fallback: 0.0)
    }

    private var isModified: Bool {
        bands.contains { abs($0) > 0.001 }
    }

    private func write(_ index: Int, _ value: Double) {
        var next = bands
        guard next.indices.contains(index) else { return }
        next[index] = min(2.0, max(-2.0, value))
        doc.setParam(
            op: "toneequal",
            instance: 0,
            key: "ev",
            value: .array(next.map { JSONVal.double($0) })
        )
    }

    private func resetBand(_ index: Int) {
        guard (0..<Self.bandCount).contains(index) else { return }
        doc.beginCoalescedEdit()
        write(index, 0.0)
        doc.endCoalescedEdit()
    }

    private func writeAll(_ next: [Double]) {
        doc.beginCoalescedEdit()
        doc.setParam(
            op: "toneequal",
            instance: 0,
            key: "ev",
            value: .array(next.map { JSONVal.double(min(2.0, max(-2.0, $0))) })
        )
        doc.endCoalescedEdit()
    }

    public var body: some View {
        VStack(alignment: .leading, spacing: BTSpace.xs + 1) {
            header
            curveWell
            presetStrip
        }
    }

    private var header: some View {
        HStack(spacing: BTSpace.xs) {
            Text("TONE CURVE")
                .font(BTTheme.fontSection)
                .tracking(0.8)
                .foregroundStyle(BTTheme.textSecondary)
                .lineLimit(1)
                .fixedSize()

            Spacer(minLength: BTSpace.xs)

            Text(String(format: "%+.2f EV", bands.reduce(0, +) / Double(Self.bandCount)))
                .font(.system(size: 9.5, weight: .regular, design: .monospaced))
                .monospacedDigit()
                .foregroundStyle(isModified ? BTTheme.accentAmber : BTTheme.textMuted)
                .lineLimit(1)
                .fixedSize()
        }
    }

    private var curveWell: some View {
        GeometryReader { geo in
            let width = max(1, geo.size.width)
            let height = max(1, geo.size.height)
            let pad: CGFloat = 4

            let nodePoints: [CGPoint] = (0..<Self.bandCount).map { index in
                let x = pad + CGFloat(index) / CGFloat(Self.bandCount - 1) * (width - pad * 2)
                let value = bands.indices.contains(index) ? bands[index] : 0.0
                let y = height * 0.5 - CGFloat(value / 2.0) * (height * 0.5 - pad)
                return CGPoint(x: x, y: y)
            }

            ZStack {
                RoundedRectangle(cornerRadius: BTRadius.md)
                    .fill(BTTheme.canvasWell)

                // 9-zone backdrop — ONE continuous gradient across the whole well with hairline
                // band separators. The previous version painted five discrete cells of different
                // luminance, which left a hard-edged rectangular step in the Blk/Shd zone; a single
                // gradient has no interior edges to see.
                Canvas { context, size in
                    let well = Path(
                        roundedRect: CGRect(origin: .zero, size: size),
                        cornerRadius: BTRadius.md
                    )
                    context.fill(
                        well,
                        with: .linearGradient(
                            Gradient(colors: [
                                Color.white.opacity(0.012),
                                Color.white.opacity(0.030),
                                Color.white.opacity(0.058)
                            ]),
                            startPoint: .zero,
                            endPoint: CGPoint(x: size.width, y: 0)
                        )
                    )
                    context.clip(to: well)
                    for z in 1..<Self.bandCount {
                        let x = size.width * CGFloat(z) / CGFloat(Self.bandCount - 1)
                        var line = Path()
                        line.move(to: CGPoint(x: x, y: 0))
                        line.addLine(to: CGPoint(x: x, y: size.height))
                        context.stroke(
                            line,
                            with: .color(.white.opacity(z == 4 ? 0.085 : 0.038)),
                            lineWidth: 0.75
                        )
                    }
                }
                .allowsHitTesting(false)

                // Luma histogram silhouette — a clean translucent fill that fades out at the
                // baseline and stays clipped to the well's rounded corners.
                Canvas { context, size in
                    guard doc.histogram.count >= 1024 else { return }
                    var peak: UInt32 = 1
                    for i in 2..<254 {
                        let v = doc.histogram[768 + i]
                        if v > peak { peak = v }
                    }
                    let scale = Double(max(1, peak)) * 1.12
                    var path = Path()
                    path.move(to: CGPoint(x: 0, y: size.height))
                    for i in 0..<256 {
                        let x = CGFloat(i) / 255.0 * size.width
                        let norm = min(1.0, Double(doc.histogram[768 + i]) / scale)
                        path.addLine(to: CGPoint(x: x, y: size.height - CGFloat(norm) * size.height * 0.86))
                    }
                    path.addLine(to: CGPoint(x: size.width, y: size.height))
                    path.closeSubpath()
                    context.clip(
                        to: Path(
                            roundedRect: CGRect(origin: .zero, size: size),
                            cornerRadius: BTRadius.md
                        )
                    )
                    context.fill(
                        path,
                        with: .linearGradient(
                            Gradient(colors: [
                                Color.white.opacity(0.02),
                                Color.white.opacity(0.075),
                                BTTheme.accentAmber.opacity(0.045)
                            ]),
                            startPoint: CGPoint(x: 0, y: size.height),
                            endPoint: CGPoint(x: 0, y: 0)
                        )
                    )
                }
                .allowsHitTesting(false)

                // 0 EV neutral midline — a quiet dashed divider the eye finds without hunting.
                Canvas { context, size in
                    var line = Path()
                    line.move(to: CGPoint(x: 0, y: size.height * 0.5))
                    line.addLine(to: CGPoint(x: size.width, y: size.height * 0.5))
                    context.stroke(
                        line,
                        with: .color(.white.opacity(0.16)),
                        style: StrokeStyle(lineWidth: 0.9, dash: [3, 3])
                    )
                }
                .allowsHitTesting(false)

                // Smooth spline passing through every node
                Path { path in
                    Self.catmullRomPath(nodePoints, &path)
                }
                .stroke(
                    LinearGradient(
                        colors: [BTTheme.accentAmber.opacity(0.55), BTTheme.accentAmber],
                        startPoint: .leading,
                        endPoint: .trailing
                    ),
                    style: StrokeStyle(lineWidth: 1.9, lineCap: .round, lineJoin: .round)
                )
                .shadow(color: BTTheme.accentAmber.opacity(0.45), radius: 4)
                .allowsHitTesting(false)

                // Control nodes
                ForEach(0..<Self.bandCount, id: \.self) { index in
                    let point = nodePoints[min(index, nodePoints.count - 1)]
                    Circle()
                        .fill(abs(bands[index]) > 0.001 || draggingBand == index ? BTTheme.accentAmber : BTTheme.textSecondary)
                        .frame(
                            width: draggingBand == index ? 9 : (hoverBand == index ? 8 : 6.5),
                            height: draggingBand == index ? 9 : (hoverBand == index ? 8 : 6.5)
                        )
                        .overlay(Circle().strokeBorder(BTTheme.canvasWell, lineWidth: 1.3))
                        .position(point)
                }

                darkroomFrame

                zoneLettering

                if let band = draggingBand {
                    floatingPill(band: band)
                        .position(
                            x: min(width - 54, max(54, nodePoints[band].x)),
                            y: max(12, nodePoints[band].y - 18)
                        )
                }
            }
            .contentShape(Rectangle())
            .gesture(
                DragGesture(minimumDistance: 0)
                    .onChanged { drag in
                        if !isDragging {
                            isDragging = true
                            let band = nearestBand(drag.location.x, width: width, pad: pad)
                            // Rapid second press on the same node = reset that band to 0 EV.
                            let now = Date()
                            if let t = lastPressTime, now.timeIntervalSince(t) < 0.42,
                               let p = lastPressPoint,
                               hypot(p.x - drag.startLocation.x, p.y - drag.startLocation.y) < 14 {
                                gateActive = true
                                lastPressTime = nil
                                lastPressPoint = nil
                                draggingBand = band
                                resetBand(band)
                                return
                            }
                            gateActive = false
                            lastPressTime = now
                            lastPressPoint = drag.startLocation
                            draggingBand = band
                            doc.beginCoalescedEdit()
                        }
                        guard !gateActive, let band = draggingBand, bands.indices.contains(band) else { return }
                        let fine = btOptionHeld()
                        let usable = max(1, height * 0.5 - pad)
                        let raw = Double((height * 0.5 - drag.location.y) / usable) * 2.0
                        let target = min(2.0, max(-2.0, raw))
                        if fine {
                            write(band, bands[band] + (target - bands[band]) * 0.25)
                        } else {
                            write(band, target)
                        }
                    }
                    .onEnded { _ in
                        draggingBand = nil
                        isDragging = false
                        if gateActive {
                            gateActive = false
                        } else {
                            doc.endCoalescedEdit()
                        }
                    }
            )
            .onContinuousHover { phase in
                switch phase {
                case .active(let point):
                    hoverBand = nearestBand(point.x, width: width, pad: pad)
                case .ended:
                    hoverBand = nil
                }
            }
            .accessibilityElement(children: .ignore)
            .accessibilityLabel("9-band tone curve")
            .accessibilityValue(String(format: "Average %+.2f EV", bands.reduce(0, +) / Double(Self.bandCount)))
            .help("Drag any band to sculpt its EV · ⌥ for 0.25× precision · double-click a node to reset it")
        }
        .frame(height: 148)
    }

    private var darkroomFrame: some View {
        RoundedRectangle(cornerRadius: BTRadius.md)
            .strokeBorder(BTTheme.hairline, lineWidth: 1)
    }

    private var zoneLettering: some View {
        VStack {
            Spacer(minLength: 0)
            HStack(spacing: 0) {
                ForEach(Self.bandLabels, id: \.self) { label in
                    Text(label)
                        .font(.system(size: 8.5, weight: .semibold, design: .monospaced))
                        .foregroundStyle(BTTheme.textMuted.opacity(0.75))
                        .lineLimit(1)
                        .frame(maxWidth: .infinity)
                }
            }
            .padding(.bottom, 3)
        }
        .allowsHitTesting(false)
    }

    private func floatingPill(band: Int) -> some View {
        let value = bands.indices.contains(band) ? bands[band] : 0.0
        return Text(String(format: "Band %+.0f EV: %+.2f EV", Self.bandStops[min(band, Self.bandStops.count - 1)], value))
            .font(.system(size: 9.5, weight: .medium, design: .monospaced))
            .monospacedDigit()
            .foregroundStyle(BTTheme.textPrimary)
            .lineLimit(1)
            .fixedSize()
            .padding(.horizontal, 7)
            .padding(.vertical, 3)
            .background(
                Capsule().fill(Color.black.opacity(0.82))
            )
            .overlay(
                Capsule().strokeBorder(BTTheme.accentAmber.opacity(0.55), lineWidth: 0.75)
            )
            .allowsHitTesting(false)
    }

    private func nearestBand(_ x: CGFloat, width: CGFloat, pad: CGFloat) -> Int {
        let span = max(1, width - pad * 2)
        let frac = Double((x - pad) / span)
        let index = Int((frac * Double(Self.bandCount - 1)).rounded())
        return min(Self.bandCount - 1, max(0, index))
    }

    private var presetStrip: some View {
        HStack(spacing: BTSpace.xs) {
            presetButton("Flat", .flat)
            presetButton("Soft S", .softS)
            presetButton("Shadow +", .shadowLift)
            presetButton("Roll-off", .highlightRolloff)
        }
    }

    private enum TonePreset {
        case flat
        case softS
        case shadowLift
        case highlightRolloff

        var values: [Double] {
            switch self {
            case .flat:
                return [0, 0, 0, 0, 0, 0, 0, 0, 0]
            case .softS:
                return [0.18, 0.20, 0.12, 0.02, 0.0, -0.04, -0.14, -0.26, -0.34]
            case .shadowLift:
                return [0.34, 0.42, 0.28, 0.10, 0.0, 0.0, 0.0, 0.0, 0.0]
            case .highlightRolloff:
                return [0.0, 0.0, 0.0, 0.0, 0.0, -0.08, -0.22, -0.42, -0.58]
            }
        }
    }

    private func presetButton(_ title: String, _ preset: TonePreset) -> some View {
        Button {
            writeAll(preset.values)
            doc.showToast("Tone curve: \(title)")
        } label: {
            Text(title)
                .font(.system(size: 10, weight: .medium))
                .foregroundStyle(BTTheme.textPrimary)
                .lineLimit(1)
                .fixedSize()
                .frame(maxWidth: .infinity)
                .frame(height: 22)
                .background(Capsule().fill(BTTheme.controlSurface))
                .overlay(Capsule().strokeBorder(BTTheme.hairline, lineWidth: 0.75))
        }
        .buttonStyle(.plain)
    }

    /// Catmull-Rom through every control node, converted to cubic Béziers.
    static func catmullRomPath(_ points: [CGPoint], _ path: inout Path) {
        guard let first = points.first else { return }
        path.move(to: first)
        guard points.count > 1 else { return }
        for i in 0..<(points.count - 1) {
            let p0 = i == 0 ? points[i] : points[i - 1]
            let p1 = points[i]
            let p2 = points[i + 1]
            let p3 = i + 2 < points.count ? points[i + 2] : points[i + 1]
            let c1 = CGPoint(
                x: p1.x + (p2.x - p0.x) / 6.0,
                y: p1.y + (p2.y - p0.y) / 6.0
            )
            let c2 = CGPoint(
                x: p2.x - (p3.x - p1.x) / 6.0,
                y: p2.y - (p3.y - p1.y) / 6.0
            )
            path.addCurve(to: p2, control1: c1, control2: c2)
        }
    }
}

// MARK: - VisualHSLEqualizerView (8-Band Color Equalizer)

public struct VisualHSLEqualizerView: View {
    @Bindable public var doc: PipeDocument

    @State private var selectedBand = 0

    public init(doc: PipeDocument) {
        self._doc = Bindable(doc)
    }

    static let bandNames = ["Red", "Orange", "Yellow", "Green", "Cyan", "Blue", "Lavender", "Magenta"]
    static let bandKeys = ["red", "orange", "yellow", "green", "cyan", "blue", "lavender", "magenta"]
    static let bandColors: [Color] = [
        Color(red: 0.92, green: 0.28, blue: 0.28),
        Color(red: 0.95, green: 0.55, blue: 0.20),
        Color(red: 0.93, green: 0.84, blue: 0.25),
        Color(red: 0.35, green: 0.78, blue: 0.35),
        Color(red: 0.28, green: 0.80, blue: 0.78),
        Color(red: 0.30, green: 0.50, blue: 0.92),
        Color(red: 0.58, green: 0.36, blue: 0.86),
        Color(red: 0.88, green: 0.34, blue: 0.72)
    ]

    private var coalesceHandler: (Bool) -> Void {
        { editing in
            if editing { doc.beginCoalescedEdit() } else { doc.endCoalescedEdit() }
        }
    }

    private func key(_ channel: String, band: Int? = nil) -> String {
        let index = min(max(0, band ?? selectedBand), Self.bandKeys.count - 1)
        return "\(channel)_\(Self.bandKeys[index])"
    }

    private func value(_ channel: String, band: Int, _ fallback: Double) -> Double {
        doc.paramDouble(op: "colorequal", instance: 0, key: key(channel, band: band), fallback: fallback)
    }

    private func binding(_ channel: String, _ fallback: Double) -> Binding<Double> {
        Binding(
            get: { doc.paramDouble(op: "colorequal", instance: 0, key: key(channel), fallback: fallback) },
            set: { doc.setParam(op: "colorequal", instance: 0, key: key(channel), value: .double($0)) }
        )
    }

    /// True when this band differs from the neutral defaults (hue 0, sat 1, bright 1).
    private func isBandModified(_ band: Int) -> Bool {
        abs(value("hue", band: band, 0)) > 0.001
            || abs(value("sat", band: band, 1) - 1.0) > 0.001
            || abs(value("bright", band: band, 1) - 1.0) > 0.001
    }

    private var selectedColor: Color {
        Self.bandColors[min(max(0, selectedBand), Self.bandColors.count - 1)]
    }

    public var body: some View {
        VStack(alignment: .leading, spacing: BTSpace.sm) {
            swatchRow
            sliderStack
            actionBar
        }
    }

    private var swatchRow: some View {
        HStack(spacing: BTSpace.xs) {
            ForEach(0..<8, id: \.self) { band in
                Button {
                    withAnimation(.easeOut(duration: 0.12)) { selectedBand = band }
                } label: {
                    ZStack(alignment: .topTrailing) {
                        Circle()
                            .fill(Self.bandColors[band])
                            .frame(width: 20, height: 20)
                            .overlay(
                                Circle()
                                    .strokeBorder(
                                        selectedBand == band ? BTTheme.textPrimary : Color.white.opacity(0.12),
                                        lineWidth: selectedBand == band ? 2 : 1
                                    )
                            )
                            .overlay(
                                Circle()
                                    .strokeBorder(Color.black.opacity(0.4), lineWidth: 0.6)
                                    .padding(-2)
                            )
                            .opacity(selectedBand == band ? 1.0 : 0.62)

                        if isBandModified(band) {
                            Circle()
                                .fill(BTTheme.accentAmber)
                                .frame(width: 5, height: 5)
                                .overlay(Circle().strokeBorder(BTTheme.panelSurface, lineWidth: 0.75))
                                .offset(x: 1, y: -1)
                        }
                    }
                    .frame(width: 22, height: 22)
                    .contentShape(Circle())
                }
                .buttonStyle(.plain)
                .help(Self.bandNames[band])
            }

            Spacer(minLength: 0)
        }
    }

    private var sliderStack: some View {
        VStack(alignment: .leading, spacing: BTSpace.xs) {
            HStack(spacing: BTSpace.xs) {
                Circle()
                    .fill(selectedColor)
                    .frame(width: 6, height: 6)
                Text(Self.bandNames[min(max(0, selectedBand), Self.bandNames.count - 1)])
                    .font(BTTheme.fontBadge)
                    .foregroundStyle(BTTheme.textSecondary)
                    .lineLimit(1)
                    .fixedSize()
                Spacer(minLength: 0)
            }

            OpticalSlider(
                label: "Hue",
                value: binding("hue", 0.0),
                range: -180.0...180.0,
                defaultValue: 0.0,
                unit: "°",
                precision: 0,
                gradient: Self.hueShiftTrack,
                onEditingChanged: coalesceHandler
            )

            OpticalSlider(
                label: "Saturation",
                value: binding("sat", 1.0),
                range: 0.0...2.0,
                defaultValue: 1.0,
                precision: 2,
                gradient: Self.saturationTrack(selectedColor),
                onEditingChanged: coalesceHandler
            )

            OpticalSlider(
                label: "Luminance",
                value: binding("bright", 1.0),
                range: 0.0...2.0,
                defaultValue: 1.0,
                precision: 2,
                gradient: Self.luminanceTrack(selectedColor),
                onEditingChanged: coalesceHandler
            )
        }
    }

    private var actionBar: some View {
        HStack(spacing: BTSpace.xs) {
            Button {
                applySkinBalance()
            } label: {
                HStack(spacing: 4) {
                    Image(systemName: "camera.filters")
                        .font(.system(size: 9.5, weight: .medium))
                    Text("Skin Balance")
                        .font(.system(size: 10, weight: .medium))
                        .lineLimit(1)
                        .fixedSize()
                }
                .foregroundStyle(BTTheme.accentAmber)
                .padding(.horizontal, 8)
                .frame(height: 22)
                .background(Capsule().fill(BTTheme.accentAmber.opacity(0.13)))
                .overlay(Capsule().strokeBorder(BTTheme.accentAmber.opacity(0.42), lineWidth: 0.75))
            }
            .buttonStyle(.plain)
            .help("Gentle warm polish across the Orange and Red bands")

            Spacer(minLength: 0)

            Button {
                resetBand()
            } label: {
                Text("Reset Band")
                    .font(.system(size: 10, weight: .medium))
                    .foregroundStyle(BTTheme.textSecondary)
                    .lineLimit(1)
                    .fixedSize()
                    .padding(.horizontal, 8)
                    .frame(height: 22)
                    .background(Capsule().fill(BTTheme.controlSurface))
                    .overlay(Capsule().strokeBorder(BTTheme.hairline, lineWidth: 0.75))
            }
            .buttonStyle(.plain)
            .help("Reset \(Self.bandNames[min(max(0, selectedBand), Self.bandNames.count - 1)]) to neutral")

            Button {
                resetAll()
            } label: {
                Text("Reset All")
                    .font(.system(size: 10, weight: .medium))
                    .foregroundStyle(BTTheme.textMuted)
                    .lineLimit(1)
                    .fixedSize()
                    .padding(.horizontal, 8)
                    .frame(height: 22)
                    .background(Capsule().fill(BTTheme.controlSurface.opacity(0.7)))
                    .overlay(Capsule().strokeBorder(BTTheme.hairline, lineWidth: 0.75))
            }
            .buttonStyle(.plain)
            .help("Reset all 8 color bands")
        }
    }

    private func writeBand(_ band: Int, hue: Double?, sat: Double?, bright: Double?) {
        if let hue { doc.setParam(op: "colorequal", instance: 0, key: key("hue", band: band), value: .double(hue)) }
        if let sat { doc.setParam(op: "colorequal", instance: 0, key: key("sat", band: band), value: .double(sat)) }
        if let bright { doc.setParam(op: "colorequal", instance: 0, key: key("bright", band: band), value: .double(bright)) }
    }

    private func applySkinBalance() {
        doc.beginCoalescedEdit()
        // Orange (1) and Red (0): pull hue a touch warm, ease saturation, lift brightness.
        writeBand(1, hue: value("hue", band: 1, 0) - 3.0, sat: 1.03, bright: 1.04)
        writeBand(0, hue: value("hue", band: 0, 0) + 2.0, sat: 0.97, bright: 1.015)
        doc.endCoalescedEdit()
        selectedBand = 1
        doc.showToast("Skin balance applied")
    }

    private func resetBand() {
        doc.beginCoalescedEdit()
        writeBand(selectedBand, hue: 0, sat: 1, bright: 1)
        doc.endCoalescedEdit()
    }

    private func resetAll() {
        doc.beginCoalescedEdit()
        for band in 0..<8 {
            writeBand(band, hue: 0, sat: 1, bright: 1)
        }
        doc.endCoalescedEdit()
        doc.showToast("HSL equalizer reset")
    }

    static let hueShiftTrack: [Color] = [
        Color(red: 0.55, green: 0.86, blue: 0.62),
        Color(red: 0.70, green: 0.70, blue: 0.72),
        Color(red: 0.90, green: 0.52, blue: 0.62)
    ]

    static func saturationTrack(_ color: Color) -> [Color] {
        [Color(white: 0.36), color.opacity(0.95)]
    }

    static func luminanceTrack(_ color: Color) -> [Color] {
        [Color.black.opacity(0.9), color.opacity(0.85), Color.white.opacity(0.85)]
    }
}
