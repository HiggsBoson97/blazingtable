import CoreGraphics
import CoreImage
import Foundation

// MARK: - P18 Track C — pure geometry for the live GPU scope blit

/// Aspect-fit placement + letterbox matte applied by `ProScopeMTKView.draw(in:)`.
///
/// Kept free of SwiftUI/AppKit so the orientation contract stays a pure value
/// computation that a deterministic swiftc + Metal probe asserts: the scope kernel
/// writes row 0 as the top of the scope (`100 IRE`, `+Cr`), Core Image maps that row
/// to drawable row 0, and the aspect fit never flips Y.
public enum ProScopeBlit {
    public struct Fit: Sendable, Equatable {
        public let scale: CGFloat
        public let tx: CGFloat
        public let ty: CGFloat
    }

    /// Aspect-fit of a `srcW x srcH` scope inside a `dstW x dstH` drawable, centred
    /// on whole pixels so the letterbox matte stays symmetric.
    public static func fit(srcW: CGFloat, srcH: CGFloat, dstW: CGFloat, dstH: CGFloat) -> Fit {
        let w = max(1, srcW), h = max(1, srcH)
        let dw = max(1, dstW), dh = max(1, dstH)
        let scale = min(dw / w, dh / h)
        let tx = ((dw - w * scale) * 0.5).rounded()
        let ty = ((dh - h * scale) * 0.5).rounded()
        return Fit(scale: scale, tx: tx, ty: ty)
    }

    /// Composites the borrowed scope texture over the letterbox matte in drawable space.
    /// Row 0 of `raw` is the top of the scope and lands on drawable row 0.
    public static func framed(_ raw: CIImage, dstW: CGFloat, dstH: CGFloat) -> CIImage {
        let src = raw.extent
        let dstExtent = CGRect(x: 0, y: 0, width: max(1, dstW), height: max(1, dstH))
        let f = fit(srcW: src.width, srcH: src.height, dstW: dstExtent.width, dstH: dstExtent.height)
        let placed = raw
            .transformed(by: CGAffineTransform(scaleX: f.scale, y: f.scale))
            .transformed(by: CGAffineTransform(translationX: f.tx, y: f.ty))
        let matte = CIImage(color: CIColor(red: 0.030, green: 0.034, blue: 0.042)).cropped(to: dstExtent)
        return placed.composited(over: matte)
    }
}
