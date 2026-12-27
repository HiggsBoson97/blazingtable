import SwiftUI
import AppKit
import Metal
import MetalKit
import CoreImage
import UniformTypeIdentifiers

// MARK: - P18 Track C — Live GPU Pro Scopes (Hist | Vector | Wave | Parade)

/// The four live scope modes. `vector`, `wave` and `parade` are real Metal-computed
/// GPU textures (zero CPU pixel readback) borrowed straight from the kernel on the
/// same MTLDevice the canvas renders with.
public enum ProScopeMode: String, CaseIterable, Identifiable, Sendable {
    case hist
    case vector
    case wave
    case parade

    public var id: String { rawValue }

    public var label: String {
        switch self {
        case .hist:   return "Hist"
        case .vector: return "Vector"
        case .wave:   return "Wave"
        case .parade: return "Parade"
        }
    }

    public var helpText: String {
        switch self {
        case .hist:   return "1024-bin R/G/B/luma histogram (GPU atomic)"
        case .vector: return "Vectorscope — Rec.709 CbCr scatter with 75% targets and the 123° I-line skin axis"
        case .wave:   return "Luma waveform — column vs Rec.709 luma with 0/25/50/75/100 IRE graticules"
        case .parade: return "RGB Parade — three R | G | B column waveforms with IRE graticules"
        }
    }

    /// Kernel texture kind (0 = vectorscope, 1 = waveform, 2 = parade); nil for the histogram.
    public var textureKind: Int32? {
        switch self {
        case .hist:   return nil
        case .vector: return 0
        case .wave:   return 1
        case .parade: return 2
        }
    }

    public var aspectRatio: CGFloat {
        switch self {
        case .hist, .vector: return 1.0
        case .wave:          return 2.0
        case .parade:        return 3.0
        }
    }
}

/// ICC soft-proof targets offered in the Studio UI. `custom` opens NSOpenPanel for
/// any `.icc`/`.icm` profile on disk; every profile is resolved by Apple ColorSync.
public enum SoftProofTarget: String, CaseIterable, Identifiable, Sendable {
    case sRGB
    case displayP3
    case adobeRGB
    case rec2020
    case custom

    public var id: String { rawValue }

    public var label: String {
        switch self {
        case .sRGB:      return "sRGB"
        case .displayP3: return "Display P3"
        case .adobeRGB:  return "AdobeRGB"
        case .rec2020:   return "Rec.2020"
        case .custom:    return "Custom .icc…"
        }
    }

    /// Token the engine resolves (custom profiles pass the file path instead).
    public var token: String {
        switch self {
        case .sRGB:      return "srgb"
        case .displayP3: return "display-p3"
        case .adobeRGB:  return "adobe-rgb"
        case .rec2020:   return "rec2020"
        case .custom:    return "srgb"
        }
    }
}

// MARK: - MTKView blitting the kernel's borrowed scope MTLTexture (zero copy)

/// Draws whichever GPU scope texture the kernel last rendered. The texture lives on
/// the shared MTLDevice, so this is a GPU-to-GPU blit with zero CPU pixel readback.
public final class ProScopeMTKView: MTKView, MTKViewDelegate {
    /// Returns the borrowed scope texture for a scope kind (0/1/2).
    public var textureProvider: ((Int32) -> MTLTexture?)? = nil
    public var scopeKind: Int32 = 0

    private var ciContext: CIContext?
    private var commandQueue: MTLCommandQueue?

    public override init(frame frameRect: NSRect, device: MTLDevice?) {
        super.init(frame: frameRect, device: device)
        framebufferOnly = false
        colorPixelFormat = .bgra8Unorm
        preferredFramesPerSecond = 120
        enableSetNeedsDisplay = false
        isPaused = false
        delegate = self
        clearColor = MTLClearColor(red: 0.030, green: 0.034, blue: 0.042, alpha: 1.0)
        (self.layer as? CAMetalLayer)?.colorspace = CGColorSpace(name: CGColorSpace.sRGB)
        if let dev = device {
            ciContext = CIContext(mtlDevice: dev, options: [.cacheIntermediates: false])
            commandQueue = dev.makeCommandQueue()
        }
    }

    @available(*, unavailable)
    public required init(coder: NSCoder) {
        fatalError("init(coder:) not supported")
    }

    public func mtkView(_ view: MTKView, drawableSizeWillChange size: CGSize) {}

    public func draw(in view: MTKView) {
        guard let drawable = currentDrawable,
              let source = textureProvider?(scopeKind),
              let ctx = ciContext,
              let queue = commandQueue
        else { return }
        let dst = drawable.texture
        let srgb = CGColorSpace(name: CGColorSpace.sRGB) ?? CGColorSpaceCreateDeviceRGB()
        guard let raw = CIImage(mtlTexture: source, options: [CIImageOption.colorSpace: srgb]) else { return }

        // Metal textures address row 0 at the top, Core Image at the bottom: flip
        // through the image extent so the graticule reads upright on screen.
        let srcW = CGFloat(max(1, source.width))
        let srcH = CGFloat(max(1, source.height))
        let flip = CGAffineTransform(scaleX: 1, y: -1).translatedBy(x: 0, y: -srcH)
        let upright = raw.transformed(by: flip)

        // Letterbox the scope texture inside the drawable so its aspect stays honest.
        // render(_:to:bounds:) maps `bounds` of the *image* onto the whole texture, so
        // the fit has to live in the image transform and bounds is the drawable extent;
        // passing the letterbox rect as bounds cropped and stretched the scope instead.
        let dstW = CGFloat(max(1, dst.width))
        let dstH = CGFloat(max(1, dst.height))
        let scale = min(dstW / srcW, dstH / srcH)
        let fitX = ((dstW - srcW * scale) * 0.5).rounded()
        let fitY = ((dstH - srcH * scale) * 0.5).rounded()
        let dstExtent = CGRect(x: 0, y: 0, width: dstW, height: dstH)
        let placed = upright
            .transformed(by: CGAffineTransform(scaleX: scale, y: scale))
            .transformed(by: CGAffineTransform(translationX: fitX, y: fitY))
        let matte = CIImage(color: CIColor(red: 0.030, green: 0.034, blue: 0.042)).cropped(to: dstExtent)
        let framed = placed.composited(over: matte)

        // One explicit command buffer: CIImage draws into the drawable texture and
        // the same buffer presents it, so the blit can never race the presentation.
        guard let cmdBuf = queue.makeCommandBuffer() else { return }
        ctx.render(framed,
                   to: dst,
                   commandBuffer: cmdBuf,
                   bounds: dstExtent,
                   colorSpace: srgb)
        cmdBuf.present(drawable)
        cmdBuf.commit()
    }
}

/// SwiftUI bridge around `ProScopeMTKView`.
public struct ScopeTextureCanvas: NSViewRepresentable {
    public let kind: Int32
    public let device: MTLDevice?
    public let textureProvider: (Int32) -> MTLTexture?

    public init(kind: Int32, device: MTLDevice?, textureProvider: @escaping (Int32) -> MTLTexture?) {
        self.kind = kind
        self.device = device
        self.textureProvider = textureProvider
    }

    public func makeNSView(context: Context) -> ProScopeMTKView {
        let view = ProScopeMTKView(frame: .zero, device: device)
        view.textureProvider = textureProvider
        view.scopeKind = kind
        return view
    }

    public func updateNSView(_ nsView: ProScopeMTKView, context: Context) {
        nsView.textureProvider = textureProvider
        nsView.scopeKind = kind
    }
}

// MARK: - ProScopesView

/// 120 Hz Metal-backed Pro Scopes panel: one pill switcher (Hist | Vector | Wave |
/// Parade) over the live GPU scope texture plus a compact colorimetric readout.
public struct ProScopesView: View {
    @Bindable var doc: PipeDocument
    public var height: CGFloat
    public var showHeader: Bool
    public var onCollapse: (() -> Void)?
    @State private var mode: ProScopeMode = .vector

    public init(doc: PipeDocument,
                height: CGFloat = 92,
                showHeader: Bool = true,
                mode: ProScopeMode = .vector,
                onCollapse: (() -> Void)? = nil) {
        self._doc = Bindable(doc)
        self.height = height
        self.showHeader = showHeader
        self._mode = State(initialValue: mode)
        self.onCollapse = onCollapse
    }

    public var body: some View {
        VStack(alignment: .leading, spacing: BTSpace.xs) {
            if showHeader { header }
            scopeContent
            metricsReadout
        }
    }

    private var header: some View {
        HStack(spacing: BTSpace.sm) {
            Text("SCOPE")
                .font(BTTheme.fontSection)
                .tracking(0.8)
                .foregroundStyle(BTTheme.textSecondary)
                .fixedSize()

            HStack(spacing: 2) {
                ForEach(ProScopeMode.allCases) { m in
                    Button {
                        mode = m
                    } label: {
                        Text(m.label)
                            .font(BTTheme.fontBadge)
                            .foregroundStyle(mode == m ? BTTheme.textPrimary : BTTheme.textMuted)
                            .padding(.horizontal, 8)
                            .padding(.vertical, 3)
                            .background(
                                RoundedRectangle(cornerRadius: BTRadius.sm, style: .continuous)
                                    .fill(mode == m ? BTTheme.controlSurface : Color.clear)
                            )
                    }
                    .buttonStyle(.plain)
                    .help(m.helpText)
                }
            }

            Spacer(minLength: BTSpace.sm)

            Text(doc.scopeLive ? "LIVE" : "IDLE")
                .font(.system(size: 8, weight: .bold, design: .monospaced))
                .tracking(0.6)
                .foregroundStyle(doc.scopeLive ? BTTheme.accentCyan.opacity(0.85) : BTTheme.textMuted)
                .fixedSize()

            if let onCollapse {
                Button(action: onCollapse) {
                    Image(systemName: "chevron.up")
                        .font(.system(size: 9, weight: .bold))
                        .foregroundStyle(BTTheme.textMuted)
                        .frame(width: 22, height: 22)
                        .contentShape(Rectangle())
                }
                .buttonStyle(.plain)
                .help("Collapse the scope")
            }
        }
    }

    @ViewBuilder
    private var scopeContent: some View {
        if let kind = mode.textureKind {
            let provider: (Int32) -> MTLTexture? = { requested in doc.scopeTexture(kind: requested) }
            ScopeTextureCanvas(kind: kind, device: doc.metalDevice, textureProvider: provider)
                .frame(height: height)
                .clipShape(RoundedRectangle(cornerRadius: BTRadius.sm, style: .continuous))
                .overlay(
                    RoundedRectangle(cornerRadius: BTRadius.sm, style: .continuous)
                        .strokeBorder(BTTheme.hairline, lineWidth: 0.75)
                )
        } else {
            LiveScopeView(histogram: doc.histogram, height: height, showHeader: false, mode: .constant(.histogram))
        }
    }

    private var metricsReadout: some View {
        let m = doc.scopeMetrics
        return HStack(spacing: BTSpace.md) {
            readout("SKIN", String(format: "%.0f%%", m.vectorscopeSkinLinePct))
            readout("HUE", String(format: "%.0f°", m.vectorscopeMeanHueDeg))
            readout("CHROMA", String(format: "%.2f", m.vectorscopeMeanChroma))
            readout("OOG", String(format: "%.1f%%", m.gamutOutOfGamutPct))
            readout("LUMA", String(format: "%.2f/%.2f", m.lumaMin, m.lumaMax))
            Spacer(minLength: 0)
        }
        .opacity(m.valid ? 1.0 : 0.45)
    }

    private func readout(_ label: String, _ value: String) -> some View {
        VStack(alignment: .leading, spacing: 1) {
            Text(label)
                .font(.system(size: 8, weight: .semibold, design: .monospaced))
                .tracking(0.5)
                .foregroundStyle(BTTheme.textMuted)
            Text(value)
                .font(BTTheme.fontNumeric)
                .foregroundStyle(BTTheme.textSecondary)
        }
        .fixedSize()
    }
}

// MARK: - ICC Soft-Proofing controls

/// Display-only ICC soft-proofing controls: toggle, profile selector (sRGB / Display P3
/// / AdobeRGB / Rec.2020 / Custom .icc…) and the out-of-gamut warning overlay.
/// Nothing here touches a commit, a .btgrade or an exported master.
public struct SoftProofControlsView: View {
    @Bindable var doc: PipeDocument
    public var compact: Bool = false

    public init(doc: PipeDocument, compact: Bool = false) {
        self._doc = Bindable(doc)
        self.compact = compact
    }

    public var body: some View {
        VStack(alignment: .leading, spacing: BTSpace.xs) {
            HStack(spacing: BTSpace.sm) {
                Button {
                    doc.setSoftProofEnabled(!doc.softProofEnabled)
                } label: {
                    Label("Soft Proof", systemImage: doc.softProofEnabled ? "checkmark.seal.fill" : "checkmark.seal")
                        .font(BTTheme.fontLabel)
                        .foregroundStyle(doc.softProofEnabled ? BTTheme.accentCyan : BTTheme.textSecondary)
                        .padding(.horizontal, 8)
                        .padding(.vertical, 4)
                        .background(
                            RoundedRectangle(cornerRadius: BTRadius.sm, style: .continuous)
                                .fill(doc.softProofEnabled ? BTTheme.controlSurface : Color.clear)
                        )
                }
                .buttonStyle(.plain)
                .help("Simulate how the graded frame looks through the target ICC profile")

                if !compact {
                    Picker("Profile", selection: Binding(
                        get: { doc.softProofProfile },
                        set: { doc.selectSoftProofProfile($0) }
                    )) {
                        ForEach(SoftProofTarget.allCases) { target in
                            Text(target.label).tag(target)
                        }
                    }
                    .labelsHidden()
                    .pickerStyle(.menu)
                    .frame(width: 148)
                    .disabled(!doc.softProofEnabled)
                    .help("ICC profile the soft proof simulates")
                }

                Spacer(minLength: 0)

                Button {
                    doc.setGamutWarningEnabled(!doc.gamutWarningEnabled)
                } label: {
                    Label("Gamut", systemImage: doc.gamutWarningEnabled ? "exclamationmark.triangle.fill" : "exclamationmark.triangle")
                        .font(BTTheme.fontLabel)
                        .foregroundStyle(doc.gamutWarningEnabled ? BTTheme.gamutWarning : BTTheme.textSecondary)
                        .padding(.horizontal, 8)
                        .padding(.vertical, 4)
                        .background(
                            RoundedRectangle(cornerRadius: BTRadius.sm, style: .continuous)
                                .fill(doc.gamutWarningEnabled ? BTTheme.controlSurface : Color.clear)
                        )
                }
                .buttonStyle(.plain)
                .help("Magenta/cyan hatched overlay where the target profile clips the colour")
            }

            if doc.softProofProfile == .custom, let path = doc.softProofICCPath {
                Text((path as NSString).lastPathComponent)
                    .font(BTTheme.fontCaption)
                    .foregroundStyle(BTTheme.textMuted)
                    .lineLimit(1)
                    .truncationMode(.middle)
            }
        }
    }
}
