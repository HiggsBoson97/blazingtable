#import "silicon/media_export.h"
#import <CoreGraphics/CoreGraphics.h>
#import <Foundation/Foundation.h>
#import <ImageIO/ImageIO.h>
#import <UniformTypeIdentifiers/UniformTypeIdentifiers.h>
#include <turbojpeg.h>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>

namespace bt {

namespace {
static double now_ms() {
  using clk = std::chrono::steady_clock;
  return std::chrono::duration<double, std::milli>(clk::now().time_since_epoch()).count();
}
}  // namespace

ExportFormat detect_export_format(const std::string& path) {
  auto dot = path.rfind('.');
  if (dot == std::string::npos) return ExportFormat::PNG16;
  std::string ext = path.substr(dot + 1);
  std::transform(ext.begin(), ext.end(), ext.begin(), ::tolower);
  if (ext == "heic" || ext == "heif") return ExportFormat::HEIF_HW;
  if (ext == "jpg" || ext == "jpeg") return ExportFormat::JPEG_HW;
  if (ext == "tif" || ext == "tiff") return ExportFormat::TIFF16;
  return ExportFormat::PNG16;
}

bool export_image_media_engine(const std::string& out_path,
                               ExportFormat fmt,
                               const void* pixels,
                               uint32_t width,
                               uint32_t height,
                               bool display_p3,
                               float quality,
                               double& out_ms,
                               std::string& err) {
  const double t0 = now_ms();

  // ARM64 NEON SIMD libjpeg-turbo zero-copy fast path for JPEG (TJPF_RGBX straight from Shared buffer!)
  if (fmt == ExportFormat::JPEG_HW) {
    thread_local tjhandle tj = tjInitCompress();
    if (tj) {
      unsigned char* jpegBuf = nullptr;
      unsigned long jpegSize = 0;
      const int q = std::clamp(int(quality * 100.0f + 0.5f), 1, 100);
      int rc = tjCompress2(tj, static_cast<const unsigned char*>(pixels),
                           int(width), int(width * 4), int(height),
                           TJPF_RGBX, &jpegBuf, &jpegSize, TJSAMP_420, q,
                           TJFLAG_FASTDCT);
      if (rc == 0 && jpegBuf) {
        FILE* fp = std::fopen(out_path.c_str(), "wb");
        bool ok = fp && std::fwrite(jpegBuf, 1, jpegSize, fp) == jpegSize;
        if (fp) std::fclose(fp);
        tjFree(jpegBuf);
        out_ms = now_ms() - t0;
        if (!ok) err = "fwrite JPEG failed";
        return ok;
      }
      if (jpegBuf) tjFree(jpegBuf);
    }
  }

  @autoreleasepool {
    const bool is16 = (fmt == ExportFormat::PNG16 || fmt == ExportFormat::TIFF16);
    const size_t bpc = is16 ? 16 : 8;
    const size_t bpp = is16 ? 64 : 32;
    const size_t bpr = size_t(width) * (is16 ? 8 : 4);
    const size_t total = bpr * height;

    CGColorSpaceRef cs = CGColorSpaceCreateWithName(
        display_p3 ? kCGColorSpaceDisplayP3 : kCGColorSpaceSRGB);
    CGDataProviderRef prov = CGDataProviderCreateWithData(nullptr, pixels, total, nullptr);
    CGBitmapInfo bi = is16
        ? CGBitmapInfo(uint32_t(kCGImageAlphaNoneSkipLast) | uint32_t(kCGBitmapByteOrder16Little))
        : CGBitmapInfo(uint32_t(kCGImageAlphaNoneSkipLast) | uint32_t(kCGBitmapByteOrderDefault));

    CGImageRef cgImg = CGImageCreate(
        width, height, bpc, bpp, bpr, cs, bi, prov, nullptr, false, kCGRenderingIntentDefault);
    CGDataProviderRelease(prov);
    CGColorSpaceRelease(cs);

    if (!cgImg) {
      err = "CGImageCreate failed";
      out_ms = now_ms() - t0;
      return false;
    }

    NSString* uti = UTTypePNG.identifier;
    if (fmt == ExportFormat::HEIF_HW) uti = UTTypeHEIC.identifier;
    else if (fmt == ExportFormat::JPEG_HW) uti = UTTypeJPEG.identifier;
    else if (fmt == ExportFormat::TIFF16) uti = UTTypeTIFF.identifier;

    NSURL* url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:out_path.c_str()]];
    CGImageDestinationRef dest =
        CGImageDestinationCreateWithURL((__bridge CFURLRef)url, (__bridge CFStringRef)uti, 1, nullptr);
    if (!dest) {
      CGImageRelease(cgImg);
      err = "CGImageDestinationCreateWithURL failed";
      out_ms = now_ms() - t0;
      return false;
    }

    NSDictionary* props = @{
      (id)kCGImageDestinationLossyCompressionQuality : @(quality),
    };
    CGImageDestinationAddImage(dest, cgImg, (__bridge CFDictionaryRef)props);
    BOOL ok = CGImageDestinationFinalize(dest);
    CFRelease(dest);
    CGImageRelease(cgImg);

    out_ms = now_ms() - t0;
    if (!ok) {
      err = "CGImageDestinationFinalize failed";
      return false;
    }
    return true;
  }
}

}  // namespace bt
