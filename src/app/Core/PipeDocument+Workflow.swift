import SwiftUI
import AppKit
import Metal
import ImageIO
import UniformTypeIdentifiers

/// MARK: - PipeDocument · Workflow (JSON/engine sync, scopes, soft proof, files, culling, export)


/// P21 Track B — Foundation-only bridge between `CullPhotoItem` primitives and the survey model.
/// P21 SURVEY BRIDGE BEGIN
public struct SurveyTriageUpdate: Equatable, Sendable {
    public var path: String
    public var pickFlag: String
    public var rating: Int
    public var colorLabel: SurveyColorLabel

    public init(path: String, pickFlag: String, rating: Int, colorLabel: SurveyColorLabel) {
        self.path = path
        self.pickFlag = pickFlag
        self.rating = rating
        self.colorLabel = colorLabel
    }
}

public enum SurveyPhotoBridge {
    public static func flag(fromPickFlag token: String) -> SurveyFlag {
        switch token.lowercased() {
        case "pick":   return .pick
        case "review": return .review
        case "reject": return .reject
        default:       return .unflagged
        }
    }

    public static func pickFlag(from flag: SurveyFlag) -> String {
        switch flag {
        case .pick:      return "pick"
        case .review:    return "review"
        case .reject:    return "reject"
        case .unflagged: return "unflagged"
        }
    }

    /// WHY: live photo telemetry carries no decisional model output, so the mode stays honest.
    public static func frame(
        path: String,
        fileName: String,
        pickFlag: String,
        cullScore: Double,
        focusSharpness: Double,
        eyesOpen: Bool,
        rating: Int,
        colorLabel: SurveyColorLabel
    ) -> SurveyFrame {
        SurveyFrame(
            path: path,
            fileName: fileName,
            compositeScore: cullScore,
            focusSharpness: focusSharpness,
            eyesOpen: eyesOpen,
            decisionMode: SurveyDecisionMode.telemetryOnly,
            flag: flag(fromPickFlag: pickFlag),
            starRating: rating,
            colorLabel: colorLabel
        )
    }

    public static func triageUpdates(from state: SurveySessionState) -> [SurveyTriageUpdate] {
        state.frames.map { frame in
            SurveyTriageUpdate(
                path: frame.path,
                pickFlag: pickFlag(from: frame.flag),
                rating: min(5, max(0, frame.starRating)),
                colorLabel: frame.colorLabel
            )
        }
    }

    /// WHY: a report may carry the same path twice (two directories, or a telemetry copy
    /// WHY: beside its decisional twin), so each path keeps one entry and decisional wins
    /// WHY: over telemetry in either order.
    public static func deduplicatedReport(_ report: [SurveyFrame]) -> [SurveyFrame] {
        var order: [String] = []
        var byPath: [String: SurveyFrame] = [:]
        for frame in report {
            if let existing = byPath[frame.path] {
                if frame.isDecisional && !existing.isDecisional { byPath[frame.path] = frame }
            } else {
                byPath[frame.path] = frame
                order.append(frame.path)
            }
        }
        return order.compactMap { byPath[$0] }
    }

    /// WHY: a partial report must never read as fully decisional, so the first frame alone
    /// WHY: cannot carry the label and an empty drawer is never decisional.
    public static func allDecisional(_ frames: [SurveyFrame]) -> Bool {
        !frames.isEmpty && frames.allSatisfy(\.isDecisional)
    }

    /// WHY: SurveyModeView keys rows by path, so a complete report is exactly the expected
    /// WHY: paths once each; a set-only match would let duplicate ids reach the grid.
    public static func isCompleteMergedReport(_ merged: [SurveyFrame], expectedPaths: [String]) -> Bool {
        guard merged.count == expectedPaths.count else { return false }
        let paths = merged.map(\.path)
        return Set(paths).count == paths.count && Set(paths) == Set(expectedPaths)
    }

    /// WHY: a decoded report owns AI telemetry and decision_mode; the live document owns triage, and
    /// WHY: live frames the report does not cover (another directory, a mid-flight import) stay honest
    /// WHY: telemetry_only instead of vanishing from the drawer.
    public static func reconcile(report: [SurveyFrame], over live: [SurveyFrame]) -> [SurveyFrame] {
        var liveByPath: [String: SurveyFrame] = [:]
        for frame in live where liveByPath[frame.path] == nil { liveByPath[frame.path] = frame }
        let uniqueReport = deduplicatedReport(report)
        var seenPaths: Set<String> = []
        var mergedFrames: [SurveyFrame] = uniqueReport.map { decoded in
            seenPaths.insert(decoded.path)
            guard let current = liveByPath[decoded.path] else { return decoded }
            var merged = decoded
            merged.flag = current.flag
            merged.starRating = current.starRating
            merged.colorLabel = current.colorLabel
            return merged
        }
        for frame in live where !seenPaths.contains(frame.path) {
            seenPaths.insert(frame.path)
            mergedFrames.append(frame)
        }
        return mergedFrames
    }
}
/// P21 SURVEY BRIDGE END

@MainActor
extension PipeDocument {

    /// MARK: - Lossless JSON Serialization & Engine Sync

    public func serializeOpsJSON(suppressCrop: Bool = false) -> String {
        var jsonOps: [[String: Any]] = []
        jsonOps.reserveCapacity(ops.count)

        for item in ops {
            var dict: [String: Any] = [:]
            // EXT: start from the preserved rawFields (modversion, params_blob, blendop_params_blob, etc.).
            for (k, v) in item.rawFields {
                dict[k] = v.toFoundationObject()
            }
            dict["op"] = item.op
            dict["enabled"] = (suppressCrop && item.op == "crop") ? false : item.enabled
            dict["instance"] = item.instance
            if !item.multiName.isEmpty {
                dict["multi_name"] = item.multiName
            }
            if item.opaque {
                dict["opaque"] = true
            } else {
                var pDict: [String: Any] = [:]
                for (k, v) in item.params {
                    pDict[k] = v.toFoundationObject()
                }
                dict["params"] = pDict
            }
            if let mask = item.mask {
                var mDict: [String: Any] = [:]
                for (k, v) in mask {
                    mDict[k] = v.toFoundationObject()
                }
                dict["mask"] = mDict
            }
            jsonOps.append(dict)
        }

        // ABI: the published declarative contract is exactly `ops` (+ the render hint that seeds a
        // ABI: sidecar); op order is the array order.
        var root: [String: Any] = ["ops": jsonOps]
        if let sourceGrade, !sourceGrade.isEmpty {
            root["source_grade"] = sourceGrade
        }

        guard let data = try? JSONSerialization.data(withJSONObject: root, options: [.sortedKeys]),
              let str = String(data: data, encoding: .utf8) else {
            return "{\"ops\":[]}"
        }
        return str
    }

    /// Push the declarative op array to the engine; false when `bt_apply_json` rejected it.
    @discardableResult
    public func pushToEngine() -> Bool {
        guard let eng = engine else { return false }
        let json = serializeOpsJSON(suppressCrop: cropModeActive)
        var errBuf = [CChar](repeating: 0, count: 512)
        let baseDir = currentPhotoURL?.deletingLastPathComponent().path ?? "."
        let ok = bt_apply_json(eng, json, baseDir, &errBuf, Int32(errBuf.count))
        if ok {
            lastError = nil
            // WHY: bt_apply_json rebuilds PipeState, so every display option is re-applied.
            bt_set_display_options(eng, edrEnabled, hdrHeadroomEv, clippingZebras, softProofCS, autoLensEnabled)
            pushSoftProofToEngine()  // P18 Track C — display-only soft proof survives every edit
            renderTick &+= 1
            if pendingKernelCommit && !isCoalescingEdit {
                commitToKernel(message: "Desktop edit")
            }
        } else {
            lastError = Self.decodeCBuffer(errBuf)
        }
        return ok
    }

    public func pullFromEngine() {
        guard let eng = engine, let cPtr = bt_get_state_json(eng) else { return }
        defer { bt_free_string(cPtr) }
        let jsonText = String(cString: cPtr)
        guard let rootVal = JSONVal.parseJSON(jsonText)?.objectValue else { return }

        if let sx = rootVal["source_grade"]?.stringValue { sourceGrade = sx }

        guard let rawOps = rootVal["ops"]?.arrayValue else { return }
        ops = parseOpInstances(rawOps)
        renderTick &+= 1
    }

    /// Declarative edit-spec ops (engine state JSON or a Studio Kernel graph) → editable instances.
    /// Stable UUIDs are kept per `op#instance` so SwiftUI identity survives a re-sync.
    func parseOpInstances(_ rawOps: [JSONVal]) -> [PipeOpInstance] {
        let knownKeys: Set<String> = ["op", "enabled", "instance", "multi_name", "params", "mask", "opaque"]

        var existingIDs: [String: UUID] = [:]
        for o in ops {
            existingIDs["\(o.op)#\(o.instance)"] = o.id
        }

        var parsed: [PipeOpInstance] = []
        parsed.reserveCapacity(rawOps.count)

        for entry in rawOps {
            guard let obj = entry.objectValue,
                  let opName = obj["op"]?.stringValue, !opName.isEmpty else { continue }
            let enabled = obj["enabled"]?.boolValue ?? true
            let inst = obj["instance"]?.intValue ?? 0
            let mname = obj["multi_name"]?.stringValue ?? ""
            let opaque = obj["opaque"]?.boolValue ?? false
            let params = obj["params"]?.objectValue ?? [:]
            let mask = obj["mask"]?.objectValue

            var extras: [String: JSONVal] = [:]
            for (k, v) in obj where !knownKeys.contains(k) {
                extras[k] = v
            }

            let key = "\(opName)#\(inst)"
            let stableID = existingIDs[key] ?? UUID()
            parsed.append(
                PipeOpInstance(
                    id: stableID,
                    op: opName,
                    enabled: enabled,
                    instance: inst,
                    multiName: mname,
                    params: params,
                    mask: mask,
                    opaque: opaque,
                    rawFields: extras
                )
            )
        }

        return parsed
    }

    public func refreshHistogram() {
        guard let eng = engine else { return }
        var buf = [UInt32](repeating: 0, count: 1024)
        let ok = buf.withUnsafeMutableBufferPointer { ptr -> Bool in
            guard let base = ptr.baseAddress else { return false }
            return bt_get_scopes_histogram(eng, base)
        }
        if ok {
            histogram = buf
        }
        refreshScopeMetrics()
    }

    /// MARK: - P18 Track C — Live GPU Scopes & ICC Soft-Proofing (display-only)

    /// Zero-copy borrowed GPU scope texture (0=vectorscope, 1=waveform, 2=parade) on
    /// the engine's own MTLDevice, ready for a MTKView blit with no CPU pixel readback.
    public func scopeTexture(kind: Int32) -> MTLTexture? {
        guard let eng = engine, let raw = bt_get_scope_texture(eng, kind) else { return nil }
        return Unmanaged<MTLTexture>.fromOpaque(raw).takeUnretainedValue()
    }

    /// Reads the lightweight GPU-accumulated scope metrics of the last drawable render.
    public func refreshScopeMetrics() {
        guard let eng = engine else { return }
        var m = bt_scope_metrics_c()
        guard bt_get_scope_metrics(eng, &m), m.valid else { return }
        scopeMetrics = ScopeMetricsSnapshot(
            vectorscopeSkinLinePct: m.vectorscope_skin_line_pct,
            vectorscopeMeanHueDeg: m.vectorscope_mean_hue_deg,
            vectorscopeMeanChroma: m.vectorscope_mean_chroma,
            gamutOutOfGamutPixels: m.gamut_out_of_gamut_pixels,
            gamutTotalPixels: m.gamut_total_pixels,
            gamutOutOfGamutPct: m.gamut_out_of_gamut_pct,
            lumaMin: m.luma_min,
            lumaP50: m.luma_p50,
            lumaMax: m.luma_max,
            valid: true
        )
        scopeLive = true
    }

    func pushSoftProofToEngine() {
        guard let eng = engine else { return }
        let target: String
        if softProofProfile == .custom, let p = softProofICCPath, !p.isEmpty {
            target = p
        } else {
            target = softProofProfile.token
        }
        target.withCString { cpath in
            bt_set_soft_proof(eng, softProofEnabled, cpath, gamutWarningEnabled, 1)
        }
    }

    public func setSoftProofEnabled(_ on: Bool) {
        softProofEnabled = on
        pushSoftProofToEngine()
    }

    public func setGamutWarningEnabled(_ on: Bool) {
        gamutWarningEnabled = on
        pushSoftProofToEngine()
    }

    public func selectSoftProofProfile(_ target: SoftProofTarget) {
        if target == .custom {
            chooseCustomSoftProofProfile()
            return
        }
        softProofProfile = target
        softProofICCPath = nil
        softProofEnabled = true
        pushSoftProofToEngine()
    }

    /// NSOpenPanel picker for any ColorSync .icc/.icm profile on disk (display-only).
    public func chooseCustomSoftProofProfile() {
        let panel = NSOpenPanel()
        panel.allowsMultipleSelection = false
        panel.canChooseDirectories = false
        panel.canChooseFiles = true
        panel.title = "Choose an ICC Soft-Proof Profile"
        var types: [UTType] = []
        if let icc = UTType(filenameExtension: "icc") { types.append(icc) }
        if let icm = UTType(filenameExtension: "icm") { types.append(icm) }
        if !types.isEmpty { panel.allowedContentTypes = types }
        guard panel.runModal() == .OK, let url = panel.url else { return }
        softProofICCPath = url.path
        softProofProfile = .custom
        softProofEnabled = true
        pushSoftProofToEngine()
    }

    /// MARK: - File, Folder & Culling Actions

    public func openURL(_ url: URL, gradePath: String? = nil) {
        var isDir: ObjCBool = false
        guard FileManager.default.fileExists(atPath: url.path, isDirectory: &isDir) else {
            lastError = "File not found: \(url.path)"
            showToast("File not found")
            return
        }
        if isDir.boolValue {
            loadFolder(url)
            if let first = photos.first {
                loadPhoto(first.url, gradePath: gradePath)
            }
        } else {
            loadFolder(url.deletingLastPathComponent())
            loadPhoto(url, gradePath: gradePath)
        }
    }

    public func loadPhoto(_ url: URL, gradePath: String? = nil) {
        guard let eng = engine else {
            lastError = "Metal engine unavailable"
            return
        }
        var errBuf = [CChar](repeating: 0, count: 512)
        guard bt_load_raw(eng, url.path, &errBuf, Int32(errBuf.count)) else {
            let msg = Self.decodeCBuffer(errBuf)
            lastError = msg
            showToast("Load failed: \(msg)")
            return
        }

        var w: UInt32 = 0
        var h: UInt32 = 0
        var orient: Int32 = 1
        var isRgb: Bool = false
        if bt_get_raw_info(eng, &w, &h, &orient, &isRgb) {
            rawWidth = w
            rawHeight = h
            rawOrient = orient
            isRgbInput = isRgb
        }

        currentPhotoURL = url
        selectedPhotoIDs = [url]
        undoStack.removeAll(keepingCapacity: true)
        redoStack.removeAll(keepingCapacity: true)
        undoKernelFlags.removeAll(keepingCapacity: true)
        redoKernelFlags.removeAll(keepingCapacity: true)
        pendingKernelCommit = false
        cropModeActive = false
        lastError = nil

        // WHY: a newly loaded frame carries its own sidecar ops, so no curated style is applied.
        appliedCuratedStyleSlug = ""
        let sidecar = gradePath ?? (url.path + ".btgrade")
        var sidecarLoaded = false
        if FileManager.default.fileExists(atPath: sidecar) {
            if bt_load_btgrade(eng, sidecar, &errBuf, Int32(errBuf.count)) {
                sidecarLoaded = true
                sourceGrade = sidecar
                bt_set_display_options(eng, edrEnabled, hdrHeadroomEv, clippingZebras, softProofCS, autoLensEnabled)
                pullFromEngine()
            } else {
                sourceGrade = nil
                ops = Self.defaultOps()
                pushToEngine()
            }
        } else {
            sourceGrade = nil
            bt_reset_state(eng)
            ops = Self.defaultOps()
            pushToEngine()
        }

        openStudioDocument(for: url, sidecar: sidecarLoaded ? sidecar : nil)

        if let idx = photos.firstIndex(where: { $0.url == url }) {
            photos[idx].isLoaded = true
        }
        resetZoom()
        renderTick &+= 1
    }

    public func loadFolder(_ dir: URL) {
        let items: [URL]
        do {
            items = try FileManager.default.contentsOfDirectory(
                at: dir,
                includingPropertiesForKeys: [.isRegularFileKey],
                options: [.skipsHiddenFiles]
            )
        } catch {
            // WHY: an enumeration failure reports itself; the previous listing and selection stand.
            let msg = "Folder read failed: \(dir.lastPathComponent) — \(error.localizedDescription)"
            lastError = msg
            showToast("Folder unreadable: \(dir.lastPathComponent)")
            return
        }

        let matching = items
            .filter { Self.supportedExtensions.contains($0.pathExtension.lowercased()) }
            .sorted { $0.lastPathComponent.localizedStandardCompare($1.lastPathComponent) == .orderedAscending }

        folderLoadGeneration &+= 1
        let gen = folderLoadGeneration
        // SAFETY: stop the previous folder's probe group before it can enqueue more work.
        folderProbeTask?.cancel()
        folderProbeTask = nil

        let saved = UserDefaults.standard.dictionary(forKey: "BlazingtableCullDecisions") as? [String: [String: Any]] ?? [:]
        photos = matching.map { url in
            let decision = saved[url.absoluteString]
            return CullPhotoItem(url: url, pickFlag: decision?["flag"] as? String ?? "unflagged",
                                 rating: decision?["rating"] as? Int ?? 0, isLoaded: url == currentPhotoURL)
        }

        let urlsToProbe = photos.map(\.url)
        folderProbeTask = Task.detached(priority: .userInitiated) { [weak self] in
            await withTaskGroup(of: BackgroundPhotoProbe.self) { group in
                let maxConcurrent = 6
                var nextIdx = 0

                func enqueue(_ u: URL) {
                    group.addTask {
                        Self.probePhotoOffMain(url: u)
                    }
                }

                while nextIdx < min(maxConcurrent, urlsToProbe.count) {
                    if Task.isCancelled { group.cancelAll(); return }
                    enqueue(urlsToProbe[nextIdx])
                    nextIdx += 1
                }

                for await result in group {
                    // SAFETY: cancelled by a folder switch — stop enqueueing and apply nothing stale.
                    if Task.isCancelled { group.cancelAll(); return }
                    await MainActor.run { [weak self] in
                        guard let self, self.folderLoadGeneration == gen else { return }
                        guard let idx = self.photos.firstIndex(where: { $0.url == result.url }) else { return }
                        if let rgba = result.rgba, result.width > 0, result.height > 0,
                           let img = Self.makeNSImage(rgba: rgba, width: result.width, height: result.height) {
                            self.photos[idx].thumbnail = img
                        }
                        self.photos[idx].captureDate = result.captureDate
                        if let score = result.cullScore {
                            self.photos[idx].cullScore = score
                        }
                        if let sharp = result.focusSharpness {
                            self.photos[idx].focusSharpness = sharp
                        }
                        if let eyes = result.eyesOpen {
                            self.photos[idx].eyesOpen = eyes
                        }
                        self.photos[idx].analyzed = result.focusSharpness != nil && result.eyesOpen != nil
                    }

                    if nextIdx < urlsToProbe.count {
                        enqueue(urlsToProbe[nextIdx])
                        nextIdx += 1
                    }
                }
            }
            await MainActor.run { [weak self] in
                guard let self, self.folderLoadGeneration == gen else { return }
                self.folderProbeTask = nil
            }
        }
    }

    private nonisolated static func probePhotoOffMain(url: URL) -> BackgroundPhotoProbe {
        var rgbaData: Data?
        var outW = 0
        var outH = 0

        var rgbaPtr: UnsafeMutablePointer<UInt8>?
        var w: UInt32 = 0
        var h: UInt32 = 0
        if bt_extract_preview_rgba(url.path, 224, &rgbaPtr, &w, &h), let ptr = rgbaPtr {
            defer { bt_free_bytes(ptr) }
            let count = Int(w) * Int(h) * 4
            if count > 0 {
                rgbaData = Data(bytes: ptr, count: count)
                outW = Int(w)
                outH = Int(h)
            }
        }

        var flag: String?
        var score: Double?
        var sharp: Double?
        var eyes: Bool?
        if let cPtr = bt_cull_image_json(url.path) {
            defer { bt_free_string(cPtr) }
            let jsonStr = String(cString: cPtr)
            if let root = JSONVal.parseJSON(jsonStr)?.objectValue,
               let arr = root["items"]?.arrayValue,
               let first = arr.first?.objectValue {
                flag = first["pick_flag"]?.stringValue
                score = first["cull_score"]?.doubleValue
                sharp = first["focus_sharpness"]?.doubleValue
                eyes = first["eyes_open"]?.boolValue
            }
        }

        var captureDate: Date?
        if let source = CGImageSourceCreateWithURL(url as CFURL, nil),
           let properties = CGImageSourceCopyPropertiesAtIndex(source, 0, nil) as? [CFString: Any],
           let exif = properties[kCGImagePropertyExifDictionary] as? [CFString: Any],
           let dateString = exif[kCGImagePropertyExifDateTimeOriginal] as? String {
            let formatter = DateFormatter()
            formatter.locale = Locale(identifier: "en_US_POSIX")
            formatter.dateFormat = "yyyy:MM:dd HH:mm:ss"
            captureDate = formatter.date(from: dateString)
        }
        return BackgroundPhotoProbe(
            url: url,
            rgba: rgbaData,
            width: outW,
            height: outH,
            pickFlag: flag,
            cullScore: score,
            focusSharpness: sharp,
            eyesOpen: eyes,
            captureDate: captureDate
        )
    }

    private static func makeNSImage(rgba: Data, width: Int, height: Int) -> NSImage? {
        guard let provider = CGDataProvider(data: rgba as CFData),
              let cg = CGImage(
                  width: width,
                  height: height,
                  bitsPerComponent: 8,
                  bitsPerPixel: 32,
                  bytesPerRow: width * 4,
                  space: CGColorSpaceCreateDeviceRGB(),
                  bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.premultipliedLast.rawValue),
                  provider: provider,
                  decode: nil,
                  shouldInterpolate: true,
                  intent: .defaultIntent
              ) else { return nil }
        return NSImage(cgImage: cg, size: NSSize(width: width, height: height))
    }

    /// MARK: - Scene Intelligence, Export & Sidecar Actions

    public func runAutoGrade(impact: Float = 1.0) {
        guard let eng = engine else { return }
        recordUndoSnapshotIfNeeded()
        var errBuf = [CChar](repeating: 0, count: 512)
        if bt_auto_grade(eng, impact, &errBuf, Int32(errBuf.count)) {
            bt_set_display_options(eng, edrEnabled, hdrHeadroomEv, clippingZebras, softProofCS, autoLensEnabled)
            pullFromEngine()
            commitToKernel(message: "Auto-Grade", actor: .system("scene-intel"))
            showToast("Auto-Grade solved directly into editable IOPs")
        } else {
            let msg = Self.decodeCBuffer(errBuf)
            lastError = msg
            showToast("Auto-Grade failed: \(msg)")
        }
    }

    public func runMatchLook(refURL: URL, impact: Float = 1.0) {
        guard let eng = engine else { return }
        recordUndoSnapshotIfNeeded()
        var preDe: Float = 0
        var postDe: Float = 0
        var errBuf = [CChar](repeating: 0, count: 512)
        if bt_match_look(eng, refURL.path, impact, &preDe, &postDe, &errBuf, Int32(errBuf.count)) {
            bt_set_display_options(eng, edrEnabled, hdrHeadroomEv, clippingZebras, softProofCS, autoLensEnabled)
            pullFromEngine()
            commitToKernel(message: "Match Look: \(refURL.lastPathComponent)", actor: .system("match-look"))
            showToast(String(format: "Matched %@ · ΔE %.1f → %.1f", refURL.lastPathComponent, preDe, postDe))
        } else {
            let msg = Self.decodeCBuffer(errBuf)
            lastError = msg
            showToast("Match Look failed: \(msg)")
        }
    }

    @discardableResult
    public func saveGrade(to url: URL) -> Bool {
        guard let eng = engine else { return false }
        var errBuf = [CChar](repeating: 0, count: 512)
        if bt_save_btgrade(eng, url.path, &errBuf, Int32(errBuf.count)) {
            sourceGrade = url.path
            showToast("Saved \(url.lastPathComponent)")
            return true
        } else {
            let msg = Self.decodeCBuffer(errBuf)
            lastError = msg
            showToast("Save grade failed: \(msg)")
            return false
        }
    }

    @discardableResult
    public func exportFull(to url: URL, quality: Int = 95, bpp: Int = 16) -> Bool {
        guard let eng = engine else { return false }
        var ms: Double = 0
        var errBuf = [CChar](repeating: 0, count: 512)
        if bt_export_full(eng, url.path, Int32(quality), Int32(bpp), &ms, &errBuf, Int32(errBuf.count)) {
            showToast(String(format: "Exported %@ in %.0f ms", url.lastPathComponent, ms))
            return true
        } else {
            let msg = Self.decodeCBuffer(errBuf)
            lastError = msg
            showToast("Export failed: \(msg)")
            return false
        }
    }

    @discardableResult
    public func exportHdrGainMap(to url: URL, headroom: Float? = nil, quality: Int = 95) -> Bool {
        guard let eng = engine else { return false }
        var ms: Double = 0
        var errBuf = [CChar](repeating: 0, count: 512)
        let hr = headroom ?? hdrHeadroomEv
        if bt_export_hdr_gainmap(eng, url.path, hr, Int32(quality), &ms, &errBuf, Int32(errBuf.count)) {
            showToast(String(format: "Exported HDR Gain Map %@ in %.0f ms", url.lastPathComponent, ms))
            return true
        } else {
            let msg = Self.decodeCBuffer(errBuf)
            lastError = msg
            showToast("HDR export failed: \(msg)")
            return false
        }
    }

    public func syncEditsToPicks() {
        guard let eng = engine else { return }
        let targets: [URL]
        if selectedPhotoIDs.count > 1 {
            targets = photos.map(\.url).filter { selectedPhotoIDs.contains($0) }
        } else {
            targets = photos.filter { $0.pickFlag == "pick" }.map(\.url)
        }

        guard !targets.isEmpty else {
            showToast("No picked photos to sync")
            return
        }

        var synced = 0
        var errBuf = [CChar](repeating: 0, count: 256)
        for photoURL in targets {
            let sidecar = photoURL.path + ".btgrade"
            if bt_save_btgrade(eng, sidecar, &errBuf, Int32(errBuf.count)) {
                synced += 1
            }
        }
        showToast("Synced edits to \(synced) picked photo\(synced == 1 ? "" : "s")")
    }

    public func setPickFlag(_ flag: String, for url: URL? = nil) {
        guard let target = url ?? currentPhotoURL,
              let idx = photos.firstIndex(where: { $0.url == target }) else { return }
        photos[idx].pickFlag = flag
        saveCullDecision(photos[idx])
        showToast("\(photos[idx].filename) marked \(flag.uppercased())")
    }

    public func setRating(_ rating: Int, for url: URL? = nil) {
        guard let target = url ?? currentPhotoURL,
              let idx = photos.firstIndex(where: { $0.url == target }) else { return }
        let clamped = max(0, min(5, rating))
        photos[idx].rating = clamped
        saveCullDecision(photos[idx])
        showToast("\(photos[idx].filename) rated \(clamped)★")
    }

    private func saveCullDecision(_ photo: CullPhotoItem) {
        var saved = UserDefaults.standard.dictionary(forKey: "BlazingtableCullDecisions") as? [String: [String: Any]] ?? [:]
        saved[photo.url.absoluteString] = ["flag": photo.pickFlag, "rating": photo.rating]
        UserDefaults.standard.set(saved, forKey: "BlazingtableCullDecisions")
    }

    /// MARK: - P21 Track B — Survey Mode Bridge (read-only document projection + triage write-back)

    /// WHY: `CullPhotoItem` carries only probe telemetry, so frames projected from it are always
    /// WHY: honest `telemetry_only`; decisional fields arrive only from a decoded cull report.
    public func surveyFramesFromPhotos() -> [SurveyFrame] {
        photos.map { photo in
            SurveyPhotoBridge.frame(
                path: photo.url.path,
                fileName: photo.filename,
                pickFlag: photo.pickFlag,
                cullScore: photo.cullScore,
                focusSharpness: photo.focusSharpness,
                eyesOpen: photo.eyesOpen,
                rating: photo.rating,
                colorLabel: colorLabel(for: photo.url)
            )
        }
    }

    /// WHY: a decoded `blazingtable cull --json` payload supplies decisional telemetry while the
    /// WHY: live document stays the source of truth for pick/reject/review, stars and colour labels.
    public func surveyFrames(fromReportJSON data: Data) -> [SurveyFrame] {
        let live = surveyFramesFromPhotos()
        guard let decoded = try? decodeCullReportJSON(data), !decoded.isEmpty else { return live }
        return SurveyPhotoBridge.reconcile(report: decoded, over: live)
    }

    /// WHY: every survey triage mutation lands on the document's own mutators so a flag or star
    /// WHY: is written once (with its cull-decision record) instead of mirrored in a second store.
    public func applySurveyTriage(_ state: SurveySessionState) {
        let updates = SurveyPhotoBridge.triageUpdates(from: state)
        var touched = 0
        for update in updates {
            guard let photo = photos.first(where: { $0.url.path == update.path }) else { continue }
            if photo.pickFlag != update.pickFlag {
                setPickFlag(update.pickFlag, for: photo.url)
                touched += 1
            }
            if photo.rating != update.rating {
                setRating(update.rating, for: photo.url)
                touched += 1
            }
            if colorLabel(for: photo.url) != update.colorLabel {
                setColorLabel(update.colorLabel, for: photo.url, announce: false)
                touched += 1
            }
        }
        if touched > 0 {
            showToast("Survey triage applied to \(touched) field\(touched == 1 ? "" : "s")")
        }
    }

    /// WHY: the survey action drawer hands back one frame; flushing that frame keeps the document
    /// WHY: current without discarding the view's uncommitted session for every other frame.
    public func applySurveyFrameTriage(_ frame: SurveyFrame) {
        guard let photo = photos.first(where: { $0.url.path == frame.path }) else { return }
        let flag = SurveyPhotoBridge.pickFlag(from: frame.flag)
        if photo.pickFlag != flag { setPickFlag(flag, for: photo.url) }
        if photo.rating != frame.starRating { setRating(frame.starRating, for: photo.url) }
        if colorLabel(for: photo.url) != frame.colorLabel {
            setColorLabel(frame.colorLabel, for: photo.url, announce: false)
        }
    }

    /// P21 Track B — colour label is user triage metadata stored beside the cull decision.
    public func colorLabel(for url: URL) -> SurveyColorLabel {
        let saved = UserDefaults.standard.dictionary(forKey: Self.surveyColorLabelKey) as? [String: String] ?? [:]
        guard let raw = saved[url.absoluteString] else { return .none }
        return SurveyColorLabel(rawValue: raw) ?? .none
    }

    public func setColorLabel(_ label: SurveyColorLabel, for url: URL? = nil, announce: Bool = true) {
        guard let target = url ?? currentPhotoURL else { return }
        var saved = UserDefaults.standard.dictionary(forKey: Self.surveyColorLabelKey) as? [String: String] ?? [:]
        if label == .none {
            saved.removeValue(forKey: target.absoluteString)
        } else {
            saved[target.absoluteString] = label.rawValue
        }
        UserDefaults.standard.set(saved, forKey: Self.surveyColorLabelKey)
        if announce {
            showToast("\(target.lastPathComponent) labelled \(label.displayLabel)")
        }
    }

    private static let surveyColorLabelKey = "BlazingtableSurveyColorLabels"

    /// P21 Track B / Wave 3 — cooperative render-pause gate for decisional inference. The C ABI
    /// forwards into `DecisionalEngine::set_interactive_scrubbing`, so SwiftUI scrubbing keeps
    /// MLX off the GPU while the darkroom renders 120 Hz RAW frames.
    @MainActor private static var scrubbingGateActive = false

    public static var interactiveScrubbingActive: Bool { scrubbingGateActive }

    public static func setInteractiveScrubbing(_ active: Bool) {
        scrubbingGateActive = active
        bt_set_interactive_scrubbing(active)
    }

    public func stepPhoto(_ delta: Int) {
        let list = activePrototype == .velocity ? filteredPhotos.sorted {
            switch ($0.captureDate, $1.captureDate) {
            case let (a?, b?): return a == b ? $0.filename < $1.filename : a < b
            case (_?, nil): return true
            case (nil, _?): return false
            default: return $0.filename.localizedStandardCompare($1.filename) == .orderedAscending
            }
        } : filteredPhotos
        guard !list.isEmpty else { return }
        if let cur = currentPhotoURL, let idx = list.firstIndex(where: { $0.url == cur }) {
            let nextIdx = (idx + delta + list.count) % list.count
            loadPhoto(list[nextIdx].url, gradePath: nil)
        } else {
            loadPhoto(list[0].url, gradePath: nil)
        }
    }

    public func resetEdits() {
        guard let eng = engine else { return }
        recordUndoSnapshotIfNeeded()
        bt_reset_state(eng)
        ops = Self.defaultOps()
        appliedCuratedStyleSlug = ""
        cropModeActive = false
        pushToEngine()
        showToast("Reset edits to neutral")
    }

    /// Alias kept for callers written against the public contract name.
    public func resetAllEdits() { resetEdits() }

    /// Reset one module instance back to its catalogue defaults inside a single undo step.
    public func resetOp(op: String, instance: Int = 0) {
        guard let spec = ModuleCatalog.spec(for: op) else {
            removeInstance(op: op, instance: instance)
            return
        }
        beginCoalescedEdit()
        if findOpIndex(op, instance: instance) == nil {
            ops.append(PipeOpInstance(op: op, enabled: true, instance: instance))
        }
        for param in spec.params {
            switch param.kind {
            case .toggle:
                setParam(op: op, instance: instance, key: param.id, value: .bool(param.defaultValue != 0), autoEnable: false)
            case .choice:
                setParam(op: op, instance: instance, key: param.id, value: .int(Int(param.defaultValue)), autoEnable: false)
            case .stringPath:
                let defStr = (op == "ai_mask" && param.id == "mode") ? "subject"
                    : (op == "rasterfile" && param.id == "space") ? "sensor" : ""
                setParam(op: op, instance: instance, key: param.id, value: .string(defStr), autoEnable: false)
            case .slider:
                setParam(op: op, instance: instance, key: param.id, value: .double(param.defaultValue), autoEnable: false)
            case .evBands9:
                let vals = (0..<9).map { _ in JSONVal.double(param.defaultValue) }
                setParam(op: op, instance: instance, key: param.id, value: .array(vals), autoEnable: false)
            case .hsl8:
                let ones = (0..<8).map { _ in JSONVal.double(1.0) }
                let zeros = (0..<8).map { _ in JSONVal.double(0.0) }
                setParam(op: op, instance: instance, key: "sat", value: .array(ones), autoEnable: false)
                setParam(op: op, instance: instance, key: "hue", value: .array(zeros), autoEnable: false)
                setParam(op: op, instance: instance, key: "bright", value: .array(ones), autoEnable: false)
            }
        }
        endCoalescedEdit()
        pushToEngine()
    }
}


extension SurveyStyleParam {
    /// Declarative engine value for one curated-style parameter.
    var jsonValue: JSONVal {
        switch self {
        case .number(let value): return .double(value)
        case .numbers(let values): return .array(values.map { JSONVal.double($0) })
        }
    }
}

/// P22-C — live grade application of the 8 curated styles (src/core/decisional_crop_styles.cpp).
@MainActor
extension PipeDocument {

    /// The 8 curated style slugs the survey style picker offers, in library order.
    public static var curatedStyleSlugs: [String] { SurveyCuratedStyle.all.map(\.slug) }

    /// Apply one curated style as a live, undoable grade edit and return whether it landed.
    /// WHY: the style's own ops array is the declarative contract, but it only owns the params it
    /// WHY: declares — user-set params it never mentions, geometry (crop), masked layers and the AgX
    /// WHY: display tone map belong to the document and survive so the frame never goes flat.
    @discardableResult
    public func applyCuratedStyle(slug: String) -> Bool {
        guard let style = SurveyCuratedStyle.style(forSlug: slug) else {
            let message = slug == SurveyCuratedStyle.escapeSlug
                ? "Kept the current look (no curated style)"
                : "Unknown curated style: \(slug)"
            showToast(message)
            return false
        }
        guard engine != nil else { return false }

        let previous = SurveyCuratedStyle.style(forSlug: appliedCuratedStyleSlug)
        let before = ops
        let beforeSlug = appliedCuratedStyleSlug
        beginCoalescedEdit()
        // WHY: the recorded slug is the provenance of the live look, so a style switch retires the
        // WHY: previous style even after a user slider tweak or an FP32 round-trip moved its params.
        applyCuratedStylePlan(CuratedStyleOpPlanner.applyPlan(
            style: style, previous: previous, slots: curatedStyleOpSlots()
        ))
        appliedCuratedStyleSlug = style.slug
        guard pushToEngine() else {
            // WHY: the engine rejected the grade, so the op list, the applied slug and the kernel must
            // WHY: never record a look that did not render; roll back and re-sync the engine instead.
            let message = lastError ?? "engine rejected the curated style"
            ops = before
            appliedCuratedStyleSlug = beforeSlug
            pushToEngine()
            endCoalescedEdit()
            showToast("Style failed: \(message)")
            return false
        }
        endCoalescedEdit()
        showToast("Style · \(style.name)")
        return true
    }

    /// Project the live op list into the Foundation-only planner snapshot (numeric params only).
    /// WHY: engine params are FP32 after `pullFromEngine()` and `exposure#0` may be a masked
    /// WHY: imported layer, so the planner needs both the mask flag and float32-safe comparisons.
    private func curatedStyleOpSlots() -> [CuratedStyleOpSlot] {
        ops.map { item in
            var projected: [String: SurveyStyleParam] = [:]
            for (key, value) in item.params {
                if let scalar = value.doubleValue {
                    projected[key] = .number(scalar)
                } else if let array = value.arrayValue {
                    let numbers = array.compactMap { $0.doubleValue }
                    if numbers.count == array.count { projected[key] = .numbers(numbers) }
                }
            }
            return CuratedStyleOpSlot(
                op: item.op,
                instance: item.instance,
                enabled: item.enabled,
                masked: item.mask != nil,
                params: projected
            )
        }
    }

    /// Apply the planner's index-aligned in-place edits and append the new global style ops.
    /// WHY: the style only owns the params it declares, so merge them over undeclared user params
    /// WHY: instead of replacing the params dict; masked ops are already skipped by the plan.
    private func applyCuratedStylePlan(_ plan: CuratedStyleApplyPlan) {
        for edit in plan.edits where ops.indices.contains(edit.index) {
            for key in edit.removeParams { ops[edit.index].params.removeValue(forKey: key) }
            for (key, value) in edit.setParams { ops[edit.index].params[key] = value.jsonValue }
            if edit.disable { ops[edit.index].enabled = false }
            if edit.enable { ops[edit.index].enabled = true }
        }
        for slot in plan.appended {
            var params: [String: JSONVal] = [:]
            for (key, value) in slot.params { params[key] = value.jsonValue }
            ops.append(PipeOpInstance(op: slot.op, enabled: true, instance: slot.instance, params: params))
        }
    }
}
