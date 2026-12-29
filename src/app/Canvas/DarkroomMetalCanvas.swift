import SwiftUI
import AppKit
import Metal
import MetalKit
import UniformTypeIdentifiers

// MARK: - 16-bit Float EDR MetalKit Canvas View (Zero-Copy 120 Hz + GPU Split Wipe)

public final class EDRCanvasNSView: MTKView, MTKViewDelegate {
    public var engine: OpaquePointer?
    public var renderOriginalOnly: Bool = false
    public var compareMode: CompareMode = .off
    public var isHoldingOriginal: Bool = false
    public var splitPosition: CGFloat = 0.5
    /// Mutually exclusive canvas gesture owner. `isHoldingOriginal`, `compareMode`,
    /// `splitPosition`, `isSpeedEditing` and zoom/pan are orthogonal display toggles.
    public var interactionMode: CanvasInteractionMode = .none {
        didSet {
            // WHY: P22-C — a mode switch mid-scrub must close the direct-scrub gesture it interrupts,
            // WHY: so its gate holder and coalesced edit never outlive the drag.
            if interactionMode != .directScrub, directScrubGestureActive {
                directScrubGestureActive = false
                lastScrubPoint = nil
                onDirectScrub?(0, 0, true)
            }
        }
    }
    public var needsRender: Bool = true
    public var lastRenderTick: UInt64 = 0

    public var rawPixelWidth: CGFloat = 0
    public var rawPixelHeight: CGFloat = 0

    public var zoomScale: CGFloat = 1.0 { didSet { applyTransform() } }
    public var panOffset: CGSize = .zero { didSet { applyTransform() } }

    public var onStats: ((bt_stats_c) -> Void)?
    public var onCanvasClickMask: ((Float, Float, Int) -> Void)?
    public var onDirectScrub: ((CGFloat, CGFloat, Bool) -> Void)?
    public var onZoomPanChanged: ((CGFloat, CGSize) -> Void)?
    public var onFilesDropped: (([URL]) -> Void)?
    /// Hold-key Speed Edit: normalized delta (1.0 = one canvas height) + fine modifier.
    public var onSpeedEditDelta: ((Double, Bool) -> Void)?

    /// Set by the SwiftUI bridge whenever a Speed Edit key is held; drag/scroll is then
    /// routed to the parameter instead of panning or zooming the canvas.
    public var isSpeedEditing: Bool = false {
        didSet {
            // WHY: P22-C — releasing the Speed Edit key mid-drag ends the gesture here, so its gate
            // WHY: holder and coalesced edit cannot survive until the view leaves its window.
            if !isSpeedEditing, speedEditGestureActive || speedMouseDown {
                speedMouseDown = false
                endSpeedEditGesture()
            }
        }
    }

    private var lastSpeedDragY: CGFloat?
    private var speedScrollEnd: DispatchWorkItem?
    public var onSpeedEditGesture: ((Bool) -> Void)?

    /// WHY: P22-C — one logical gesture must produce exactly one coalesced edit and one gate hold,
    /// WHY: so the begin/end callbacks are tracked here rather than fired per input event.
    private var directScrubGestureActive = false
    private var speedEditGestureActive = false
    private var speedMouseDown = false
    private let scrubTag = UUID().uuidString

    private var originalScratchTexture: MTLTexture?
    private var blitQueue: MTLCommandQueue?
    private var dragStartPoint: CGPoint?
    private var dragStartPan: CGSize = .zero
    private var lastScrubPoint: CGPoint?

    /// WHY: P22-C — while a live gesture scrubs, the graded draw commits through
    /// WHY: bt_render_to_texture_async() and returns without the host wait; the engine's async slot
    /// WHY: is folded back by bt_wait_for_drawable_completion() on the final non-interactive frame.
    public var interactiveScrubbing: Bool = false
    private var pendingAsyncDrawable = false
    /// WHY: P22 advisory #1 — the drained async slot folds ONLY nan/inf/gpu_ms into the caller's
    /// WHY: struct (bt_capi.h R2 #8), so the drain must be seeded from the last frame whose telemetry
    /// WHY: was actually published instead of a zeroed bt_stats_c().
    private var lastCommittedStats: bt_stats_c?
    /// Commit-time telemetry of the interactive frame that owns the async slot, so a canvas that has
    /// only scrubbed since the RAW loaded still has real geometry to seed the drain from.
    private var pendingAsyncStats: bt_stats_c?
    public private(set) var lastDrawableError: String?
    /// Reports an async drawable frame that failed when it was drained.
    public var onDrawableError: ((String) -> Void)?

    /// Gate holder tokens qualified per canvas view, so dismantling one canvas (side-by-side,
    /// split-wipe transitions) can never release another canvas's or a panel slider's hold.
    public var directScrubHolder: String { "\(PipeDocument.canvasScrubHolder)#\(scrubTag)" }
    public var speedEditHolder: String { "\(PipeDocument.speedEditScrubHolder)#\(scrubTag)" }

    public override init(frame frameRect: NSRect, device: MTLDevice?) {
        super.init(frame: frameRect, device: device)
        self.framebufferOnly = false
        self.colorPixelFormat = .rgba16Float
        self.preferredFramesPerSecond = 120
        self.enableSetNeedsDisplay = false
        self.isPaused = false
        self.delegate = self
        self.wantsLayer = true
        self.clearColor = MTLClearColor(red: 0.047, green: 0.047, blue: 0.055, alpha: 1.0)
        if let metalLayer = self.layer as? CAMetalLayer {
            metalLayer.colorspace = CGColorSpace(name: CGColorSpace.extendedLinearDisplayP3)
            metalLayer.wantsExtendedDynamicRangeContent = true
        }
        self.blitQueue = device?.makeCommandQueue()
        self.registerForDraggedTypes([.fileURL])
    }

    @available(*, unavailable)
    public required init(coder: NSCoder) {
        fatalError("init(coder:) not supported")
    }

    public func exact100PercentZoom() -> CGFloat {
        guard rawPixelWidth > 0, bounds.width > 1 else { return 2.0 }
        let scaleFactor = window?.backingScaleFactor ?? NSScreen.main?.backingScaleFactor ?? 2.0
        let ratio = rawPixelWidth / (bounds.width * scaleFactor)
        return max(1.0, min(16.0, ratio))
    }

    public func resetZoom() {
        zoomScale = 1.0
        panOffset = .zero
        onZoomPanChanged?(zoomScale, panOffset)
    }

    public func applyTransform() {
        guard let l = layer else { return }
        CATransaction.begin()
        CATransaction.setDisableActions(true)
        l.anchorPoint = CGPoint(x: 0.5, y: 0.5)
        l.position = CGPoint(x: frame.midX, y: frame.midY)
        var t = CATransform3DIdentity
        t = CATransform3DTranslate(t, panOffset.width, -panOffset.height, 0)
        t = CATransform3DScale(t, zoomScale, zoomScale, 1.0)
        l.transform = t
        CATransaction.commit()
    }

    public override func layout() {
        super.layout()
        applyTransform()
    }

    // MARK: - Pointer, Pinch & Scroll Input

    public override func magnify(with event: NSEvent) {
        let nextZoom = max(0.25, min(16.0, zoomScale * (1.0 + event.magnification)))
        zoomScale = nextZoom
        if zoomScale <= 1.01 {
            panOffset = .zero
        }
        onZoomPanChanged?(zoomScale, panOffset)
    }

    public override func scrollWheel(with event: NSEvent) {
        if isSpeedEditing {
            speedScrollEnd?.cancel()
            beginSpeedEditGesture()
            let end = DispatchWorkItem { [weak self] in self?.finishScrollSpeedEdit() }
            speedScrollEnd = end
            DispatchQueue.main.asyncAfter(deadline: .now() + 0.18, execute: end)
            let raw = event.hasPreciseScrollingDeltas ? event.scrollingDeltaY : event.scrollingDeltaY * 8.0
            onSpeedEditDelta?(Double(raw) / 620.0, event.modifierFlags.contains(.option))
            return
        }
        let wantsZoom = event.modifierFlags.contains(.option) || event.modifierFlags.contains(.command)
        if wantsZoom {
            let factor = 1.0 + event.scrollingDeltaY * 0.008
            zoomScale = max(0.25, min(16.0, zoomScale * factor))
            if zoomScale <= 1.01 { panOffset = .zero }
            onZoomPanChanged?(zoomScale, panOffset)
            return
        }
        if zoomScale > 1.01 {
            panOffset.width += event.scrollingDeltaX
            panOffset.height -= event.scrollingDeltaY
            onZoomPanChanged?(zoomScale, panOffset)
        } else if !event.hasPreciseScrollingDeltas && abs(event.scrollingDeltaY) > 0.01 {
            let factor = 1.0 + event.scrollingDeltaY * 0.03
            zoomScale = max(1.0, min(16.0, zoomScale * factor))
            onZoomPanChanged?(zoomScale, panOffset)
        }
    }

    public override func mouseDown(with event: NSEvent) {
        let pt = convert(event.locationInWindow, from: nil)
        if isSpeedEditing {
            // WHY: P22-C — mouseDown must not close the coalesced edit it is about to own (it used to
            // WHY: fire end-then-start), and the scroll timer must not end this drag mid-gesture.
            speedScrollEnd?.cancel()
            speedScrollEnd = nil
            speedMouseDown = true
            beginSpeedEditGesture()
            lastSpeedDragY = pt.y
            return
        }
        switch interactionMode {
        case .maskPick:
            let nx = Float(max(0.0, min(1.0, pt.x / max(1.0, bounds.width))))
            let ny = Float(max(0.0, min(1.0, 1.0 - pt.y / max(1.0, bounds.height))))
            let label = event.modifierFlags.contains(.option) ? 0 : 1
            onCanvasClickMask?(nx, ny, label)
            return
        case .directScrub:
            lastScrubPoint = pt
            return
        case .crop, .none:
            break  // pan, double-click fit / 1:1
        }
        if event.clickCount == 2 {
            if zoomScale > 1.05 {
                resetZoom()
            } else {
                zoomScale = exact100PercentZoom()
                panOffset = .zero
                onZoomPanChanged?(zoomScale, panOffset)
            }
            return
        }
        if zoomScale > 1.01 {
            dragStartPoint = event.locationInWindow
            dragStartPan = panOffset
        }
    }

    public override func mouseDragged(with event: NSEvent) {
        if isSpeedEditing {
            beginSpeedEditGesture()
            let pt = convert(event.locationInWindow, from: nil)
            let prevY = lastSpeedDragY ?? pt.y
            lastSpeedDragY = pt.y
            onSpeedEditDelta?(Double(pt.y - prevY) / 420.0, event.modifierFlags.contains(.option))
            return
        }
        if interactionMode == .directScrub, let prev = lastScrubPoint {
            let pt = convert(event.locationInWindow, from: nil)
            let dx = (pt.x - prev.x) / max(1.0, bounds.width)
            let dy = (pt.y - prev.y) / max(1.0, bounds.height)
            lastScrubPoint = pt
            directScrubGestureActive = true
            onDirectScrub?(dx, dy, false)
            return
        }
        guard let start = dragStartPoint else { return }
        let cur = event.locationInWindow
        panOffset = CGSize(
            width: dragStartPan.width + (cur.x - start.x),
            height: dragStartPan.height - (cur.y - start.y)
        )
        onZoomPanChanged?(zoomScale, panOffset)
    }

    public override func mouseUp(with event: NSEvent) {
        speedMouseDown = false
        // WHY: P22-C — end whichever gesture is still active, not only the one the current mode says
        // WHY: is live: the Speed Edit key or the interaction mode may have switched mid-drag.
        if speedEditGestureActive {
            endSpeedEditGesture()
        }
        if directScrubGestureActive {
            directScrubGestureActive = false
            lastScrubPoint = nil
            onDirectScrub?(0, 0, true)
        }
        dragStartPoint = nil
    }

    /// Open the speed-edit gesture once (idempotent for repeated scroll events).
    private func beginSpeedEditGesture() {
        guard !speedEditGestureActive else { return }
        speedEditGestureActive = true
        onSpeedEditGesture?(true)
    }

    /// Close the speed-edit gesture once and drop the idle-scroll timer.
    private func endSpeedEditGesture() {
        speedScrollEnd?.cancel()
        speedScrollEnd = nil
        guard speedEditGestureActive else { return }
        speedEditGestureActive = false
        lastSpeedDragY = nil
        onSpeedEditGesture?(false)
    }

    /// WHY: a scroll-driven speed edit ends after a short idle window, but never while the mouse is
    /// WHY: still down on the canvas — mouseUp owns that end callback.
    private func finishScrollSpeedEdit() {
        speedScrollEnd = nil
        guard !speedMouseDown else { return }
        endSpeedEditGesture()
    }

    // MARK: - Drag and Drop

    public override func draggingEntered(_ sender: NSDraggingInfo) -> NSDragOperation { .copy }

    public override func performDragOperation(_ sender: NSDraggingInfo) -> Bool {
        guard let urls = sender.draggingPasteboard.readObjects(forClasses: [NSURL.self]) as? [URL],
              !urls.isEmpty else { return false }
        onFilesDropped?(urls)
        return true
    }

    // MARK: - MTKViewDelegate (Zero-Copy Metal Render + GPU Split Blit)

    public func mtkView(_ view: MTKView, drawableSizeWillChange size: CGSize) {
        needsRender = true
    }

    private func ensureScratchTexture(width: Int, height: Int) -> MTLTexture? {
        if let tex = originalScratchTexture, tex.width == width, tex.height == height {
            return tex
        }
        guard let dev = device, width > 0, height > 0 else { return nil }
        let desc = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .rgba16Float,
            width: width,
            height: height,
            mipmapped: false
        )
        desc.storageMode = .private
        desc.usage = [.shaderRead, .shaderWrite]
        let created = dev.makeTexture(descriptor: desc)
        originalScratchTexture = created
        return created
    }

    public func draw(in view: MTKView) {
        guard needsRender, let eng = engine, let drawable = currentDrawable else { return }
        needsRender = false
        // WHY: every synchronous path — a non-interactive redraw, hold-original, compare and split
        // WHY: wipe — drains the async slot first, so no in-flight interactive frame is left behind.
        // WHY: Successive interactive frames do not drain here: the engine's drawable gate serializes
        // WHY: them and consumes the older slot, keeping exactly one frame in flight.
        let synchronousPath = !interactiveScrubbing || renderOriginalOnly || isHoldingOriginal
            || compareMode != .off
        if synchronousPath {
            drainPendingDrawable(eng: eng)
        }

        var stats = bt_stats_c()
        let dstTex = drawable.texture
        let dstPtr = Unmanaged.passUnretained(dstTex as AnyObject).toOpaque()

        if renderOriginalOnly || isHoldingOriginal || compareMode == .holdOriginal {
            if bt_render_original_to_texture(eng, dstPtr, &stats) {
                drawable.present()
                lastCommittedStats = stats
                if !renderOriginalOnly {
                    onStats?(stats)
                }
            }
            return
        }

        if compareMode == .splitWipe {
            let splitPx = Int((max(0.0, min(1.0, splitPosition)) * CGFloat(dstTex.width)).rounded())
            if splitPx >= dstTex.width {
                if bt_render_original_to_texture(eng, dstPtr, &stats) {
                    drawable.present()
                    lastCommittedStats = stats
                    onStats?(stats)
                }
                return
            }

            guard bt_render_to_texture(eng, dstPtr, &stats) else { return }

            if splitPx > 0,
               let scratch = ensureScratchTexture(width: dstTex.width, height: dstTex.height),
               let queue = blitQueue {
                var origStats = bt_stats_c()
                let origPtr = Unmanaged.passUnretained(scratch as AnyObject).toOpaque()
                if bt_render_original_to_texture(eng, origPtr, &origStats),
                   let cb = queue.makeCommandBuffer(),
                   let blit = cb.makeBlitCommandEncoder() {
                    blit.copy(
                        from: scratch,
                        sourceSlice: 0,
                        sourceLevel: 0,
                        sourceOrigin: MTLOrigin(x: 0, y: 0, z: 0),
                        sourceSize: MTLSize(width: splitPx, height: dstTex.height, depth: 1),
                        to: dstTex,
                        destinationSlice: 0,
                        destinationLevel: 0,
                        destinationOrigin: MTLOrigin(x: 0, y: 0, z: 0)
                    )
                    blit.endEncoding()
                    cb.present(drawable)
                    cb.commit()
                    lastCommittedStats = stats
                    onStats?(stats)
                    return
                }
            }

            drawable.present()
            lastCommittedStats = stats
            onStats?(stats)
            return
        }

        if interactiveScrubbing {
            // WHY: the interactive commit returns with commit-time counters only, so the host thread
            // WHY: never stalls on the GPU while RAW frames scrub, and telemetry is NOT published
            // WHY: here — the drained slot publishes the authoritative nan/inf/gpu_ms (bt_capi.h).
            if bt_render_to_texture_async(eng, dstPtr, &stats) {
                pendingAsyncDrawable = true
                pendingAsyncStats = stats
                drawable.present()
            }
            return
        }

        if bt_render_to_texture(eng, dstPtr, &stats) {
            drawable.present()
            lastCommittedStats = stats
            onStats?(stats)
        }
    }

    /// WHY: bt_wait_for_drawable_completion() is the one host wait for an async drawable frame, so
    /// WHY: the non-interactive redraw, canvas teardown and window-disappear paths all funnel here.
    private func drainPendingDrawable(eng: OpaquePointer) {
        guard pendingAsyncDrawable else { return }
        pendingAsyncDrawable = false
        let pendingStats = pendingAsyncStats
        pendingAsyncStats = nil
        // WHY: P22 advisory #1 — bt_wait_for_drawable_completion() folds ONLY nan/inf/gpu_ms into the
        // WHY: caller's struct (R2 #8, bt_capi.h), so a fresh zeroed bt_stats_c() here would publish a
        // WHY: fake frame with 0 geometry, 0 dispatches and 0 wall_ms. Seed from the last known frame.
        let seed = lastCommittedStats ?? pendingStats
        var drainStats = seed ?? bt_stats_c()
        var errBuf = [CChar](repeating: 0, count: 512)
        guard bt_wait_for_drawable_completion(eng, &drainStats, &errBuf, Int32(errBuf.count)) else {
            let message = PipeDocument.decodeCBuffer(errBuf)
            lastDrawableError = message
            onDrawableError?(message)
            return
        }
        // WHY: with no known frame, or when the slot had nothing to fold, there is no honest telemetry
        // WHY: to publish — a zeroed struct must never reach onStats / document.refreshHistogram().
        guard let seed,
              drainStats.nan_count != seed.nan_count || drainStats.inf_count != seed.inf_count
                  || drainStats.gpu_ms != seed.gpu_ms else { return }
        lastCommittedStats = drainStats
        // WHY: the drained slot owns the last interactive frame's telemetry, so it is published once
        // WHY: the GPU has actually completed that frame.
        onStats?(drainStats)
    }

    public override func viewDidMoveToWindow() {
        super.viewDidMoveToWindow()
        if window == nil {
            // WHY: leaving the window is the disappear path — drain the in-flight async drawable and
            // WHY: release the scrub gate so decisional inference can never stay paused.
            releaseInteractiveState()
        }
    }

    /// Cancel gesture work, drain the in-flight async drawable and release the document scrub gate.
    private func releaseInteractiveState() {
        speedScrollEnd?.cancel()
        speedScrollEnd = nil
        speedMouseDown = false
        // WHY: P22-C — a gesture cut off by teardown or disappear must still close its coalesced edit
        // WHY: and release its own gate holder, or the document would keep isCoalescingEdit true for
        // WHY: the rest of the session and silently stop recording undo steps.
        if speedEditGestureActive {
            speedEditGestureActive = false
            lastSpeedDragY = nil
            onSpeedEditGesture?(false)
        }
        if directScrubGestureActive {
            directScrubGestureActive = false
            lastScrubPoint = nil
            onDirectScrub?(0, 0, true)
        }
        lastScrubPoint = nil
        dragStartPoint = nil
        if let eng = engine {
            drainPendingDrawable(eng: eng)
        }
        pendingAsyncDrawable = false
        pendingAsyncStats = nil
        interactiveScrubbing = false
    }

    /// WHY: P23-C advisory — a RAW or engine swap invalidates the frame telemetry carried from the
    /// WHY: previous decode, so both slots drop before the next drain can seed from a stale struct.
    public func resetFrameTelemetry() {
        lastCommittedStats = nil
        pendingAsyncStats = nil
    }

    /// Full teardown for the representable's dismantle path: release state, drop the engine handle.
    public func teardownCanvas() {
        releaseInteractiveState()
        resetFrameTelemetry()
        needsRender = false
        engine = nil
    }
}

// MARK: - Aspect-Fit Clipping Container NSView

public final class CanvasWellHostNSView: NSView {
    public let canvasView: EDRCanvasNSView
    public var imageAspectRatio: CGFloat = 3.0 / 2.0 {
        didSet {
            if abs(oldValue - imageAspectRatio) > 0.0005 {
                needsLayout = true
            }
        }
    }
    public var insetPadding: CGFloat = BTSpace.lg {
        didSet { needsLayout = true }
    }
    public var onFilesDropped: (([URL]) -> Void)?

    public init(device: MTLDevice?) {
        self.canvasView = EDRCanvasNSView(frame: .zero, device: device)
        super.init(frame: .zero)
        self.wantsLayer = true
        self.layer?.masksToBounds = true
        self.layer?.backgroundColor = BTTheme.nsCanvasWell.cgColor
        self.addSubview(canvasView)
        self.registerForDraggedTypes([.fileURL])
    }

    @available(*, unavailable)
    public required init(coder: NSCoder) {
        fatalError("init(coder:) not supported")
    }

    public func fittedImageRect(in containerSize: CGSize) -> CGRect {
        let availW = max(1.0, containerSize.width - insetPadding * 2)
        let availH = max(1.0, containerSize.height - insetPadding * 2)
        let aspect = max(0.1, imageAspectRatio)
        let fitW: CGFloat
        let fitH: CGFloat
        if availW / availH > aspect {
            fitH = availH
            fitW = availH * aspect
        } else {
            fitW = availW
            fitH = availW / aspect
        }
        let x = (containerSize.width - fitW) * 0.5
        let y = (containerSize.height - fitH) * 0.5
        return CGRect(x: x.rounded(.toNearestOrAwayFromZero),
                      y: y.rounded(.toNearestOrAwayFromZero),
                      width: max(1, fitW.rounded(.toNearestOrAwayFromZero)),
                      height: max(1, fitH.rounded(.toNearestOrAwayFromZero)))
    }

    public override func layout() {
        super.layout()
        let rect = fittedImageRect(in: bounds.size)
        if canvasView.frame != rect {
            // Reset transform before updating frame to prevent CALayer frame/transform drift
            CATransaction.begin()
            CATransaction.setDisableActions(true)
            canvasView.layer?.transform = CATransform3DIdentity
            canvasView.frame = rect
            CATransaction.commit()
            canvasView.applyTransform()
            canvasView.needsRender = true
        }
    }

    public override func magnify(with event: NSEvent) {
        canvasView.magnify(with: event)
    }

    public override func scrollWheel(with event: NSEvent) {
        canvasView.scrollWheel(with: event)
    }

    public override func draggingEntered(_ sender: NSDraggingInfo) -> NSDragOperation { .copy }

    public override func performDragOperation(_ sender: NSDraggingInfo) -> Bool {
        guard let urls = sender.draggingPasteboard.readObjects(forClasses: [NSURL.self]) as? [URL],
              !urls.isEmpty else { return false }
        onFilesDropped?(urls)
        return true
    }
}

// MARK: - SwiftUI NSViewRepresentable Bridge

public struct EDRMetalViewRepresentable: NSViewRepresentable {
    public let doc: PipeDocument
    public var renderOriginalOnly: Bool
    public var insetPadding: CGFloat

    public init(
        doc: PipeDocument,
        renderOriginalOnly: Bool = false,
        insetPadding: CGFloat = BTSpace.lg
    ) {
        self.doc = doc
        self.renderOriginalOnly = renderOriginalOnly
        self.insetPadding = insetPadding
    }

    public func makeNSView(context: Context) -> CanvasWellHostNSView {
        let host = CanvasWellHostNSView(device: doc.metalDevice)
        configure(host)
        return host
    }

    public func updateNSView(_ host: CanvasWellHostNSView, context: Context) {
        configure(host)
    }

    public static func dismantleNSView(_ host: CanvasWellHostNSView, coordinator: ()) {
        host.canvasView.teardownCanvas()
    }

    private func configure(_ host: CanvasWellHostNSView) {
        let view = host.canvasView
        host.imageAspectRatio = doc.displayAspectRatio
        host.insetPadding = insetPadding
        host.layer?.backgroundColor = doc.canvasSurround.nsColor.cgColor

        if view.engine != doc.engine {
            view.resetFrameTelemetry()
            view.engine = doc.engine
        }
        view.renderOriginalOnly = renderOriginalOnly
        view.rawPixelWidth = doc.uprightWidth
        view.rawPixelHeight = doc.uprightHeight
        view.interactionMode = renderOriginalOnly ? .none : doc.canvasInteraction
        view.isSpeedEditing = !renderOriginalOnly && doc.speedEditKey != nil

        var triggerRender = false
        let wantsAsyncScrub = !renderOriginalOnly && doc.isInteractiveScrubbing
        if view.interactiveScrubbing != wantsAsyncScrub {
            view.interactiveScrubbing = wantsAsyncScrub
            // WHY: entering or leaving the scrub gate swaps the drawable between the non-waiting
            // WHY: interactive commit and the synchronous final frame, so one redraw is forced.
            triggerRender = true
        }
        if view.compareMode != doc.compareMode {
            view.compareMode = doc.compareMode
            triggerRender = true
        }
        if view.isHoldingOriginal != doc.isHoldingOriginal {
            view.isHoldingOriginal = doc.isHoldingOriginal
            triggerRender = true
        }
        if abs(view.splitPosition - doc.splitPosition) > 0.0002 {
            view.splitPosition = doc.splitPosition
            if doc.compareMode == .splitWipe {
                triggerRender = true
            }
        }
        if view.lastRenderTick != doc.renderTick {
            view.lastRenderTick = doc.renderTick
            triggerRender = true
        }
        if triggerRender {
            view.needsRender = true
        }

        if abs(view.zoomScale - doc.zoomScale) > 0.0005 {
            view.zoomScale = doc.zoomScale
        }
        if abs(view.panOffset.width - doc.panOffset.width) > 0.5
            || abs(view.panOffset.height - doc.panOffset.height) > 0.5 {
            view.panOffset = doc.panOffset
        }

        let document = doc
        let directHolder = view.directScrubHolder
        let speedHolder = view.speedEditHolder
        view.onDrawableError = { [weak document] message in
            document?.lastError = message
        }
        view.onStats = { stats in
            document.stats = stats
            document.refreshHistogram()
        }
        view.onCanvasClickMask = { nx, ny, label in
            document.addAiMaskPoint(nx: nx, ny: ny, label: label)
        }
        view.onDirectScrub = { dx, dy, ended in
            if ended {
                document.endInteractiveScrubbing(directHolder)
                document.syncDecisionalScrubbing()
                document.endCoalescedEdit()
            } else {
                document.beginInteractiveScrubbing(directHolder)
                document.syncDecisionalScrubbing()
                document.beginCoalescedEdit()
                let curExp = document.paramDouble(op: "exposure", key: "exposure", fallback: 0.0)
                let curContrast = document.paramDouble(op: "colorbalancergb", key: "contrast", fallback: 0.08)
                let nextExp = max(-5.0, min(5.0, curExp + Double(dy) * 3.0))
                let nextCon = max(-0.5, min(0.6, curContrast + Double(dx) * 0.8))
                document.setParam(op: "exposure", key: "exposure", value: .double(nextExp))
                document.setParam(op: "colorbalancergb", key: "contrast", value: .double(nextCon))
            }
        }
        view.onSpeedEditGesture = { began in
            if began {
                document.beginInteractiveScrubbing(speedHolder)
                document.syncDecisionalScrubbing()
                document.beginCoalescedEdit()
            } else {
                document.endInteractiveScrubbing(speedHolder)
                document.syncDecisionalScrubbing()
                document.endCoalescedEdit()
            }
        }
        view.onSpeedEditDelta = { delta, fine in
            document.adjustSpeedEdit(delta: delta, fine: fine)
        }
        view.onZoomPanChanged = { zoom, pan in
            document.zoomScale = zoom
            document.panOffset = pan
        }
        let dropHandler: ([URL]) -> Void = { urls in
            if let first = urls.first {
                document.openURL(first)
            }
        }
        view.onFilesDropped = dropHandler
        host.onFilesDropped = dropHandler
    }
}

// MARK: - DarkroomCanvasContainer (Canvas + Split Wipe + Crop + AI Pins + Empty Dropzone)

public struct DarkroomCanvasContainer: View {
    @Bindable public var doc: PipeDocument
    @State private var isDropTargeted = false

    public init(doc: PipeDocument) {
        self.doc = doc
    }

    private func computeImageRect(in size: CGSize, padding: CGFloat) -> CGRect {
        let availW = max(1.0, size.width - padding * 2)
        let availH = max(1.0, size.height - padding * 2)
        let aspect = max(0.1, doc.displayAspectRatio)
        let fitW: CGFloat
        let fitH: CGFloat
        if availW / availH > aspect {
            fitH = availH
            fitW = availH * aspect
        } else {
            fitW = availW
            fitH = availW / aspect
        }
        return CGRect(
            x: (size.width - fitW) * 0.5,
            y: (size.height - fitH) * 0.5,
            width: fitW,
            height: fitH
        )
    }

    public var body: some View {
        GeometryReader { geo in
            let imageRect = computeImageRect(in: geo.size, padding: BTSpace.lg)

            ZStack {
                doc.canvasSurround.color

                if doc.currentPhotoURL == nil {
                    emptyDropzoneView
                } else if doc.compareMode == .sideBySide {
                    sideBySideView
                } else {
                    ZStack(alignment: .topLeading) {
                        EDRMetalViewRepresentable(doc: doc, renderOriginalOnly: false, insetPadding: BTSpace.lg)

                        if doc.compareMode == .splitWipe {
                            SplitWipeOverlay(
                                imageRect: imageRect,
                                splitPosition: $doc.splitPosition
                            )
                        }

                        if doc.cropModeActive {
                            CropStraightenOverlay(
                                doc: doc,
                                imageRect: imageRect
                            )
                        }

                        if doc.aiMaskPickMode {
                            AiMaskPinsOverlay(
                                points: doc.aiMaskPoints,
                                imageRect: imageRect,
                                onClear: { doc.clearAiMaskPoints() }
                            )
                        }
                    }
                }

                VStack {
                    HStack {
                        Picker("Surround", selection: $doc.canvasSurround) {
                            ForEach(CanvasSurround.allCases) { surround in
                                Text(surround.rawValue).tag(surround)
                            }
                        }
                        .labelsHidden()
                        .frame(width: 130)
                        .help("Canvas surround")
                        .padding(BTSpace.sm)
                        Spacer()
                    }
                    Spacer()
                }

                // Hold-Original / Mode micro-indicator
                if doc.currentPhotoURL != nil && doc.isShowingOriginal {
                    VStack {
                        DarkroomBadge("CAMERA NORMAL / ORIGINAL", tint: BTTheme.textPrimary, filled: false, icon: "eye")
                            .padding(.top, BTSpace.md)
                        Spacer()
                    }
                    .allowsHitTesting(false)
                }

                // Capture One-style floating Speed Edit HUD (bottom-center, above the canvas bar)
                if let spec = doc.activeSpeedEditSpec {
                    VStack {
                        Spacer()
                        SpeedEditHUD(spec: spec, doc: doc)
                            .padding(.bottom, BTSpace.lg + (doc.cropModeActive ? 92 : 44))
                    }
                    .allowsHitTesting(false)
                    .transition(.opacity.combined(with: .move(edge: .bottom)))
                }

                // Floating status toast
                if let toast = doc.statusToast {
                    VStack {
                        Spacer()
                        Text(toast)
                            .font(.system(size: 11.5, weight: .medium))
                            .foregroundStyle(BTTheme.textPrimary)
                            .padding(.horizontal, BTSpace.md)
                            .padding(.vertical, 6)
                            .btCapsule(fill: BTTheme.chromeBase.opacity(0.92), stroke: BTTheme.hairlineStrong)
                            .shadow(color: .black.opacity(0.45), radius: 8, y: 3)
                            .padding(.bottom, doc.cropModeActive ? 60 : BTSpace.lg)
                    }
                    .allowsHitTesting(false)
                    .transition(.opacity.combined(with: .move(edge: .bottom)))
                }
            }
            .clipped()
            .onAppear {
                doc.canvasViewportSize = imageRect.size
            }
            .onChange(of: geo.size) { _, newSize in
                doc.canvasViewportSize = computeImageRect(in: newSize, padding: BTSpace.lg).size
            }
            .onChange(of: doc.rawWidth) { _, _ in
                doc.canvasViewportSize = computeImageRect(in: geo.size, padding: BTSpace.lg).size
            }
        }
    }

    // MARK: - Side-by-Side Synchronized View

    private var sideBySideView: some View {
        HStack(spacing: 0) {
            ZStack(alignment: .topLeading) {
                EDRMetalViewRepresentable(doc: doc, renderOriginalOnly: true, insetPadding: BTSpace.md)
                DarkroomBadge("CAMERA NORMAL / ORIGINAL", tint: BTTheme.textSecondary)
                    .padding(BTSpace.md)
            }

            Rectangle()
                .fill(BTTheme.hairlineStrong)
                .frame(width: 1)

            ZStack(alignment: .topLeading) {
                EDRMetalViewRepresentable(doc: doc, renderOriginalOnly: false, insetPadding: BTSpace.md)
                DarkroomBadge("AFTER", tint: BTTheme.accentAmber)
                    .padding(BTSpace.md)
            }
        }
    }

    // MARK: - Empty Dropzone State

    private var emptyDropzoneView: some View {
        VStack(spacing: BTSpace.lg) {
            ZStack {
                Circle()
                    .strokeBorder(
                        isDropTargeted ? BTTheme.accentAmber : BTTheme.hairlineStrong,
                        style: StrokeStyle(lineWidth: 1, dash: [4, 4])
                    )
                    .frame(width: 72, height: 72)

                Image(systemName: "camera.aperture")
                    .font(.system(size: 28, weight: .ultraLight))
                    .foregroundStyle(isDropTargeted ? BTTheme.accentAmber : BTTheme.textSecondary)
            }

            VStack(spacing: BTSpace.xs) {
                Text("Drop RAW photo or shoot folder")
                    .font(.system(size: 15, weight: .medium))
                    .foregroundStyle(BTTheme.textPrimary)

                Text("ARW · DNG · CR3 · NEF · RAF · ORF · RW2 · HEIC · 16-bit XDR Metal")
                    .font(BTTheme.fontCaption)
                    .foregroundStyle(BTTheme.textMuted)
            }

            Button {
                doc.openPanelDialog()
            } label: {
                HStack(spacing: BTSpace.sm) {
                    Image(systemName: "folder.badge.plus")
                        .font(.system(size: 12, weight: .medium))
                    Text("Open RAW / Folder")
                        .font(.system(size: 12.5, weight: .medium))
                    Text("⌘O")
                        .font(BTTheme.fontBadge)
                        .foregroundStyle(BTTheme.textMuted)
                        .padding(.horizontal, 5)
                        .padding(.vertical, 2)
                        .background(
                            RoundedRectangle(cornerRadius: BTRadius.sm)
                                .fill(BTTheme.chromeBase)
                        )
                }
                .foregroundStyle(BTTheme.textPrimary)
                .padding(.horizontal, BTSpace.lg)
                .padding(.vertical, BTSpace.sm)
                .btCard(BTRadius.md, fill: BTTheme.panelSurface, stroke: BTTheme.hairlineStrong, lineWidth: 1)
            }
            .buttonStyle(.plain)
        }
        .padding(BTSpace.xxl)
        .frame(maxWidth: .infinity, maxHeight: .infinity)
        .background(
            RoundedRectangle(cornerRadius: BTRadius.lg)
                .strokeBorder(
                    isDropTargeted ? BTTheme.accentAmber.opacity(0.6) : Color.clear,
                    lineWidth: 1.5
                )
                .padding(BTSpace.lg)
        )
        .onDrop(of: [.fileURL], isTargeted: $isDropTargeted) { providers in
            guard let provider = providers.first else { return false }
            provider.loadItem(forTypeIdentifier: UTType.fileURL.identifier, options: nil) { item, _ in
                var resolved: URL?
                if let data = item as? Data {
                    resolved = URL(dataRepresentation: data, relativeTo: nil)
                } else if let url = item as? URL {
                    resolved = url
                }
                if let url = resolved {
                    Task { @MainActor in
                        doc.openURL(url)
                    }
                }
            }
            return true
        }
    }
}

// MARK: - Speed Edit Floating HUD Pill

/// Capture One-style translucent pill: key cap, parameter name, amber progress bar
/// with a neutral center tick, tabular value readout and a quiet gesture caption.
private struct SpeedEditHUD: View {
    let spec: SpeedEditSpec
    @Bindable var doc: PipeDocument

    private var barWidth: CGFloat { 104 }

    var body: some View {
        HStack(spacing: BTSpace.md) {
            Text(spec.key.uppercased())
                .font(.system(size: 11.5, weight: .bold, design: .monospaced))
                .foregroundStyle(BTTheme.textPrimary)
                .frame(width: 24, height: 22)
                .background(
                    RoundedRectangle(cornerRadius: BTRadius.sm)
                        .fill(BTTheme.controlSurface)
                )
                .overlay(
                    RoundedRectangle(cornerRadius: BTRadius.sm)
                        .strokeBorder(BTTheme.hairlineStrong, lineWidth: 1)
                )

            VStack(alignment: .leading, spacing: 5) {
                Text(spec.label)
                    .font(.system(size: 11.5, weight: .semibold))
                    .foregroundStyle(BTTheme.textPrimary)
                    .lineLimit(1)

                ZStack(alignment: .leading) {
                    Capsule()
                        .fill(BTTheme.controlSurface)
                        .frame(width: barWidth, height: 4)

                    Capsule()
                        .fill(BTTheme.accentAmber)
                        .frame(width: max(1, barWidth * CGFloat(min(1.0, max(0.0, doc.speedEditNormalized)))), height: 4)

                    Rectangle()
                        .fill(Color.white.opacity(0.42))
                        .frame(width: 1, height: 8)
                        .offset(x: barWidth * 0.5)
                }
                .frame(width: barWidth, height: 8)
            }

            Rectangle()
                .fill(BTTheme.hairline)
                .frame(width: 1, height: 18)

            Text(doc.speedEditFormattedValue.isEmpty ? spec.formatted(spec.neutral) : doc.speedEditFormattedValue)
                .font(.system(size: 12, weight: .medium, design: .monospaced))
                .foregroundStyle(BTTheme.textPrimary)
                .lineLimit(1)
                .frame(minWidth: 58, alignment: .trailing)

            Text("Drag / Scroll · Space reset")
                .font(.system(size: 9.5, weight: .medium))
                .foregroundStyle(BTTheme.textMuted)
                .lineLimit(1)
                .fixedSize()
        }
        .padding(.horizontal, BTSpace.md)
        .padding(.vertical, 7)
                .btCapsule(fill: BTTheme.chromeBase.opacity(0.94), stroke: BTTheme.hairlineStrong, lineWidth: 1)
        .shadow(color: .black.opacity(0.5), radius: 14, y: 5)
    }
}

// MARK: - Split Wipe Curtain Overlay

private struct SplitWipeOverlay: View {
    let imageRect: CGRect
    @Binding var splitPosition: CGFloat

    @State private var isDragging = false

    var body: some View {
        let clamped = max(0.0, min(1.0, splitPosition))
        let dividerX = imageRect.minX + imageRect.width * clamped

        ZStack(alignment: .topLeading) {
            // BEFORE / AFTER micro-pills
            DarkroomBadge("CAMERA NORMAL / ORIGINAL", tint: BTTheme.textPrimary)
                .position(x: imageRect.minX + 42, y: imageRect.minY + 18)
                .allowsHitTesting(false)

            DarkroomBadge("AFTER", tint: BTTheme.accentAmber)
                .position(x: imageRect.maxX - 38, y: imageRect.minY + 18)
                .allowsHitTesting(false)

            // Crisp vertical hairline
            Rectangle()
                .fill(isDragging ? BTTheme.accentAmber : Color.white.opacity(0.85))
                .frame(width: 1.25, height: imageRect.height)
                .shadow(color: .black.opacity(0.6), radius: 2)
                .position(x: dividerX, y: imageRect.midY)
                .allowsHitTesting(false)

            // Draggable thumb handle
            ZStack {
                Circle()
                    .fill(BTTheme.chromeBase.opacity(0.92))
                    .frame(width: 28, height: 28)
                    .overlay(
                        Circle()
                            .strokeBorder(isDragging ? BTTheme.accentAmber : Color.white.opacity(0.75), lineWidth: 1.25)
                    )
                    .shadow(color: .black.opacity(0.55), radius: 4, y: 1)

                Image(systemName: "chevron.left.chevron.right")
                    .font(.system(size: 10, weight: .bold))
                    .foregroundStyle(isDragging ? BTTheme.accentAmber : BTTheme.textPrimary)
            }
            .frame(width: 36, height: imageRect.height)
            .contentShape(Rectangle())
            .position(x: dividerX, y: imageRect.midY)
            .gesture(
                DragGesture(minimumDistance: 0)
                    .onChanged { drag in
                        isDragging = true
                        let rel = (drag.location.x - imageRect.minX) / max(1.0, imageRect.width)
                        splitPosition = max(0.0, min(1.0, rel))
                    }
                    .onEnded { _ in
                        isDragging = false
                    }
            )
        }
    }
}

// MARK: - Interactive Crop & Straighten Overlay

private struct CropStraightenOverlay: View {
    @Bindable var doc: PipeDocument
    let imageRect: CGRect

    @State private var selectedAspect: Double? = nil // width / height in image-normalized units, nil = free
    @State private var dragStartRect: CGRect?
    @State private var scrubTag = UUID().uuidString
    @State private var cropDragActive = false
    @State private var straightenDragActive = false

    private let minSpan: CGFloat = 0.08

    /// Per-overlay scrub-gate holders: the crop box/handles and the straighten slider hold separate
    /// names so one gesture's release can never resume decisional inference under the other.
    private var cropDragHolder: String { "\(PipeDocument.cropStraightenScrubHolder)#\(scrubTag)/crop" }
    private var straightenHolder: String { "\(PipeDocument.cropStraightenScrubHolder)#\(scrubTag)/straighten" }

    private func beginCropDrag() {
        guard !cropDragActive else { return }
        cropDragActive = true
        doc.beginInteractiveScrubbing(cropDragHolder)
        doc.syncDecisionalScrubbing()
        doc.beginCoalescedEdit()
    }

    private func endCropDrag() {
        guard cropDragActive else { return }
        cropDragActive = false
        doc.endInteractiveScrubbing(cropDragHolder)
        doc.syncDecisionalScrubbing()
        doc.endCoalescedEdit()
    }

    private func beginStraightenDrag() {
        guard !straightenDragActive else { return }
        straightenDragActive = true
        doc.beginInteractiveScrubbing(straightenHolder)
        doc.syncDecisionalScrubbing()
        doc.beginCoalescedEdit()
    }

    private func endStraightenDrag() {
        guard straightenDragActive else { return }
        straightenDragActive = false
        doc.endInteractiveScrubbing(straightenHolder)
        doc.syncDecisionalScrubbing()
        doc.endCoalescedEdit()
    }

    /// WHY: a cancelled gesture or a crop-mode switch can skip `onEnded`/`onEditingChanged(false)`,
    /// WHY: so disappearance and cancellation release every holder this overlay may still own and
    /// WHY: close the coalesced edit, leaving the scrub gate never stuck active.
    private func releaseScrubHolders() {
        dragStartRect = nil
        var wasEditing = false
        if cropDragActive {
            cropDragActive = false
            wasEditing = true
            doc.endInteractiveScrubbing(cropDragHolder)
        }
        if straightenDragActive {
            straightenDragActive = false
            wasEditing = true
            doc.endInteractiveScrubbing(straightenHolder)
        }
        if wasEditing { doc.syncDecisionalScrubbing() }
        if wasEditing { doc.endCoalescedEdit() }
    }

    private var cropNormRect: CGRect {
        let cx = CGFloat(max(0.0, min(0.92, doc.paramDouble(op: "crop", key: "cx", fallback: 0.0))))
        let cy = CGFloat(max(0.0, min(0.92, doc.paramDouble(op: "crop", key: "cy", fallback: 0.0))))
        let cw = CGFloat(max(Double(minSpan), min(1.0 - Double(cx), doc.paramDouble(op: "crop", key: "cw", fallback: 1.0))))
        let ch = CGFloat(max(Double(minSpan), min(1.0 - Double(cy), doc.paramDouble(op: "crop", key: "ch", fallback: 1.0))))
        return CGRect(x: cx, y: cy, width: cw, height: ch)
    }

    private func writeCrop(_ r: CGRect) {
        let cx = max(0.0, min(1.0 - minSpan, r.origin.x))
        let cy = max(0.0, min(1.0 - minSpan, r.origin.y))
        let cw = max(minSpan, min(1.0 - cx, r.size.width))
        let ch = max(minSpan, min(1.0 - cy, r.size.height))
        doc.setParam(op: "crop", key: "cx", value: .double(Double(cx)))
        doc.setParam(op: "crop", key: "cy", value: .double(Double(cy)))
        doc.setParam(op: "crop", key: "cw", value: .double(Double(cw)))
        doc.setParam(op: "crop", key: "ch", value: .double(Double(ch)))
    }

    private func applyAspectRatio(_ targetRatio: Double?) {
        selectedAspect = targetRatio
        guard let targetRatio, imageRect.width > 1, imageRect.height > 1 else { return }
        let imgAspect = Double(imageRect.width / imageRect.height)
        let r = cropNormRect
        let centerX = r.midX
        let centerY = r.midY
        // Desired pixel ratio = (cw * imgW) / (ch * imgH) = targetRatio => cw / ch = targetRatio / imgAspect
        let normRatio = CGFloat(targetRatio / imgAspect)
        var newW = r.width
        var newH = newW / normRatio
        if newH > 1.0 {
            newH = 1.0
            newW = newH * normRatio
        }
        if newW > 1.0 {
            newW = 1.0
            newH = newW / normRatio
        }
        let x = max(0.0, min(1.0 - newW, centerX - newW * 0.5))
        let y = max(0.0, min(1.0 - newH, centerY - newH * 0.5))
        doc.beginCoalescedEdit()
        writeCrop(CGRect(x: x, y: y, width: newW, height: newH))
        doc.endCoalescedEdit()
    }

    private var straightenBinding: Binding<Double> {
        Binding(
            get: { doc.paramDouble(op: "ashift", key: "rotation", fallback: 0.0) },
            set: { val in
                doc.setParam(op: "ashift", key: "rotation", value: .double(val), autoEnable: abs(val) > 0.01)
            }
        )
    }

    var body: some View {
        let norm = cropNormRect
        let cropBox = CGRect(
            x: imageRect.minX + norm.origin.x * imageRect.width,
            y: imageRect.minY + norm.origin.y * imageRect.height,
            width: norm.width * imageRect.width,
            height: norm.height * imageRect.height
        )

        ZStack(alignment: .topLeading) {
            // Dimmed outside-crop mask
            Path { path in
                path.addRect(imageRect)
                path.addRect(cropBox)
            }
            .fill(Color.black.opacity(0.62), style: FillStyle(eoFill: true))
            .allowsHitTesting(false)

            // Interior drag to pan crop window + rule-of-thirds grid
            ZStack {
                Path { path in
                    for i in 1...2 {
                        let gx = cropBox.width * CGFloat(i) / 3.0
                        path.move(to: CGPoint(x: gx, y: 0))
                        path.addLine(to: CGPoint(x: gx, y: cropBox.height))
                        let gy = cropBox.height * CGFloat(i) / 3.0
                        path.move(to: CGPoint(x: 0, y: gy))
                        path.addLine(to: CGPoint(x: cropBox.width, y: gy))
                    }
                }
                .stroke(Color.white.opacity(0.32), lineWidth: 0.75)

                Rectangle()
                    .strokeBorder(Color.white.opacity(0.92), lineWidth: 1.25)
            }
            .frame(width: cropBox.width, height: cropBox.height)
            .contentShape(Rectangle())
            .offset(x: cropBox.minX, y: cropBox.minY)
            .gesture(
                DragGesture(minimumDistance: 1)
                    .onChanged { drag in
                        if dragStartRect == nil {
                            dragStartRect = norm
                            beginCropDrag()
                        }
                        guard let start = dragStartRect else { return }
                        let dx = drag.translation.width / max(1.0, imageRect.width)
                        let dy = drag.translation.height / max(1.0, imageRect.height)
                        let nx = max(0.0, min(1.0 - start.width, start.origin.x + dx))
                        let ny = max(0.0, min(1.0 - start.height, start.origin.y + dy))
                        writeCrop(CGRect(x: nx, y: ny, width: start.width, height: start.height))
                    }
                    .onEnded { _ in
                        dragStartRect = nil
                        endCropDrag()
                    }
            )

            // 4 Corner handles
            cornerHandle(at: CGPoint(x: cropBox.minX, y: cropBox.minY), left: true, top: true, norm: norm)
            cornerHandle(at: CGPoint(x: cropBox.maxX, y: cropBox.minY), left: false, top: true, norm: norm)
            cornerHandle(at: CGPoint(x: cropBox.minX, y: cropBox.maxY), left: true, top: false, norm: norm)
            cornerHandle(at: CGPoint(x: cropBox.maxX, y: cropBox.maxY), left: false, top: false, norm: norm)

            // 4 Edge midpoint handles
            edgeHandle(at: CGPoint(x: cropBox.midX, y: cropBox.minY), horizontal: true, leading: true, norm: norm)
            edgeHandle(at: CGPoint(x: cropBox.midX, y: cropBox.maxY), horizontal: true, leading: false, norm: norm)
            edgeHandle(at: CGPoint(x: cropBox.minX, y: cropBox.midY), horizontal: false, leading: true, norm: norm)
            edgeHandle(at: CGPoint(x: cropBox.maxX, y: cropBox.midY), horizontal: false, leading: false, norm: norm)

            // Floating bottom aspect ratio + straighten bar
            VStack {
                Spacer()
                HStack(spacing: BTSpace.md) {
                    HStack(spacing: 3) {
                        aspectPill("Free", ratio: nil)
                        aspectPill("Orig", ratio: Double(doc.uprightWidth / max(1.0, doc.uprightHeight)))
                        aspectPill("3:2", ratio: 3.0 / 2.0)
                        aspectPill("4:3", ratio: 4.0 / 3.0)
                        aspectPill("16:9", ratio: 16.0 / 9.0)
                        aspectPill("1:1", ratio: 1.0)
                        aspectPill("4:5", ratio: 4.0 / 5.0)
                    }

                    Rectangle()
                        .fill(BTTheme.hairline)
                        .frame(width: 1, height: 20)

                    OpticalSlider(
                        label: "Straighten",
                        value: straightenBinding,
                        range: -15.0...15.0,
                        defaultValue: 0.0,
                        unit: "°",
                        precision: 1,
                        onEditingChanged: { editing in
                            if editing { beginStraightenDrag() } else { endStraightenDrag() }
                        }
                    )
                    .frame(width: 145)

                    Rectangle()
                        .fill(BTTheme.hairline)
                        .frame(width: 1, height: 20)

                    Button("Reset") {
                        selectedAspect = nil
                        doc.beginCoalescedEdit()
                        writeCrop(CGRect(x: 0, y: 0, width: 1, height: 1))
                        doc.setParam(op: "ashift", key: "rotation", value: .double(0.0), autoEnable: false)
                        doc.endCoalescedEdit()
                    }
                    .buttonStyle(.plain)
                    .font(.system(size: 11, weight: .medium))
                    .foregroundStyle(BTTheme.textSecondary)

                    Button {
                        doc.setCropMode(false)
                    } label: {
                        Text("Done")
                            .font(.system(size: 11, weight: .semibold))
                            .foregroundStyle(BTTheme.canvasWell)
                            .padding(.horizontal, 10)
                            .padding(.vertical, 4)
                            .background(Capsule().fill(BTTheme.accentAmber))
                    }
                    .buttonStyle(.plain)
                }
                .padding(.horizontal, BTSpace.md)
                .padding(.vertical, 6)
                .btCard(BTRadius.lg, fill: BTTheme.chromeBase.opacity(0.95), stroke: BTTheme.hairlineStrong, lineWidth: 1)
                .shadow(color: .black.opacity(0.55), radius: 12, y: 4)
                .padding(.bottom, BTSpace.md)
            }
            .frame(maxWidth: .infinity, maxHeight: .infinity)
        }
        .onDisappear { releaseScrubHolders() }
        .onChange(of: doc.cropModeActive) { _, active in
            if !active { releaseScrubHolders() }
        }
    }

    private func aspectPill(_ label: String, ratio: Double?) -> some View {
        let isActive: Bool = {
            switch (selectedAspect, ratio) {
            case (nil, nil): return true
            case let (a?, b?): return abs(a - b) < 0.01
            default: return false
            }
        }()
        return Button {
            applyAspectRatio(ratio)
        } label: {
            Text(label)
                .font(.system(size: 10.5, weight: isActive ? .semibold : .medium))
                .foregroundStyle(isActive ? BTTheme.accentAmber : BTTheme.textSecondary)
                .padding(.horizontal, 6)
                .padding(.vertical, 3)
                .background(
                    RoundedRectangle(cornerRadius: BTRadius.sm)
                        .fill(isActive ? BTTheme.accentAmber.opacity(0.16) : Color.clear)
                )
        }
        .buttonStyle(.plain)
    }

    private func cornerHandle(at pt: CGPoint, left: Bool, top: Bool, norm: CGRect) -> some View {
        RoundedRectangle(cornerRadius: 2)
            .fill(BTTheme.textPrimary)
            .frame(width: 12, height: 12)
            .overlay(
                RoundedRectangle(cornerRadius: 2)
                    .strokeBorder(BTTheme.canvasWell, lineWidth: 1.5)
            )
            .frame(width: 24, height: 24)
            .contentShape(Rectangle())
            .position(pt)
            .gesture(
                DragGesture(minimumDistance: 0)
                    .onChanged { drag in
                        if dragStartRect == nil {
                            dragStartRect = norm
                            beginCropDrag()
                        }
                        guard let start = dragStartRect else { return }
                        let dx = drag.translation.width / max(1.0, imageRect.width)
                        let dy = drag.translation.height / max(1.0, imageRect.height)

                        var minX = start.minX
                        var maxX = start.maxX
                        var minY = start.minY
                        var maxY = start.maxY

                        if left { minX = max(0.0, min(maxX - minSpan, start.minX + dx)) }
                        else    { maxX = min(1.0, max(minX + minSpan, start.maxX + dx)) }

                        if top  { minY = max(0.0, min(maxY - minSpan, start.minY + dy)) }
                        else    { maxY = min(1.0, max(minY + minSpan, start.maxY + dy)) }

                        writeCrop(CGRect(x: minX, y: minY, width: maxX - minX, height: maxY - minY))
                    }
                    .onEnded { _ in
                        dragStartRect = nil
                        endCropDrag()
                    }
            )
    }

    private func edgeHandle(at pt: CGPoint, horizontal: Bool, leading: Bool, norm: CGRect) -> some View {
        Capsule()
            .fill(BTTheme.textPrimary)
            .frame(width: horizontal ? 24 : 5, height: horizontal ? 5 : 24)
            .overlay(Capsule().strokeBorder(BTTheme.canvasWell, lineWidth: 1))
            .frame(width: horizontal ? 32 : 18, height: horizontal ? 18 : 32)
            .contentShape(Rectangle())
            .position(pt)
            .gesture(
                DragGesture(minimumDistance: 0)
                    .onChanged { drag in
                        if dragStartRect == nil {
                            dragStartRect = norm
                            beginCropDrag()
                        }
                        guard let start = dragStartRect else { return }
                        var minX = start.minX
                        var maxX = start.maxX
                        var minY = start.minY
                        var maxY = start.maxY

                        if horizontal {
                            let dy = drag.translation.height / max(1.0, imageRect.height)
                            if leading { minY = max(0.0, min(maxY - minSpan, start.minY + dy)) }
                            else       { maxY = min(1.0, max(minY + minSpan, start.maxY + dy)) }
                        } else {
                            let dx = drag.translation.width / max(1.0, imageRect.width)
                            if leading { minX = max(0.0, min(maxX - minSpan, start.minX + dx)) }
                            else       { maxX = min(1.0, max(minX + minSpan, start.maxX + dx)) }
                        }

                        writeCrop(CGRect(x: minX, y: minY, width: maxX - minX, height: maxY - minY))
                    }
                    .onEnded { _ in
                        dragStartRect = nil
                        endCropDrag()
                    }
            )
    }
}

// MARK: - AI Mask Point Pins Overlay

private struct AiMaskPinsOverlay: View {
    let points: [(Float, Float, Int)]
    let imageRect: CGRect
    let onClear: () -> Void

    var body: some View {
        ZStack(alignment: .topLeading) {
            ForEach(Array(points.enumerated()), id: \.offset) { _, pt in
                let px = imageRect.minX + CGFloat(pt.0) * imageRect.width
                let py = imageRect.minY + CGFloat(pt.1) * imageRect.height
                let isInclude = pt.2 != 0
                let tint = isInclude ? BTTheme.accentCyan : BTTheme.accentAmber

                ZStack {
                    Circle()
                        .fill(tint.opacity(0.24))
                        .frame(width: 24, height: 24)
                    Circle()
                        .fill(tint)
                        .frame(width: 14, height: 14)
                        .overlay(
                            Circle()
                                .strokeBorder(BTTheme.canvasWell, lineWidth: 1.5)
                        )
                    Image(systemName: isInclude ? "plus" : "minus")
                        .font(.system(size: 8, weight: .black))
                        .foregroundStyle(BTTheme.canvasWell)
                }
                .shadow(color: .black.opacity(0.5), radius: 3)
                .position(x: px, y: py)
                .allowsHitTesting(false)
            }

            VStack {
                HStack(spacing: BTSpace.sm) {
                    Image(systemName: "scope")
                        .font(.system(size: 11, weight: .semibold))
                        .foregroundStyle(BTTheme.accentCyan)
                    Text("Click to include · Option-click to exclude")
                        .font(.system(size: 11, weight: .medium))
                        .foregroundStyle(BTTheme.textPrimary)
                    if !points.isEmpty {
                        Button("Clear") {
                            onClear()
                        }
                        .buttonStyle(.plain)
                        .font(.system(size: 10.5, weight: .semibold))
                        .foregroundStyle(BTTheme.accentAmber)
                    }
                }
                .padding(.horizontal, BTSpace.md)
                .padding(.vertical, 5)
                .btCapsule(fill: BTTheme.chromeBase.opacity(0.92), stroke: BTTheme.accentCyan.opacity(0.4))
                .padding(.top, BTSpace.md)
                Spacer()
            }
            .frame(maxWidth: .infinity)
        }
    }
}
