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

static CGColorSpaceRef create_cg_colorspace(OutputColorSpace cs,
                                            const std::string& icc_file_path,
                                            std::string& err) {
  if (!icc_file_path.empty()) {
    NSData* iccData = [NSData dataWithContentsOfFile:[NSString stringWithUTF8String:icc_file_path.c_str()]];
    if (!iccData || iccData.length == 0) {
      err = "Failed to read custom ICC profile file: " + icc_file_path;
      return nullptr;
    }
    CGColorSpaceRef custom = CGColorSpaceCreateWithICCData((__bridge CFDataRef)iccData);
    if (!custom) {
      err = "Invalid ICC profile data in: " + icc_file_path;
      return nullptr;
    }
    return custom;
  }
  switch (cs) {
    case OutputColorSpace::DisplayP3:
      return CGColorSpaceCreateWithName(kCGColorSpaceDisplayP3);
    case OutputColorSpace::AdobeRGB:
      return CGColorSpaceCreateWithName(kCGColorSpaceAdobeRGB1998);
    case OutputColorSpace::Rec2020:
      return CGColorSpaceCreateWithName(kCGColorSpaceITUR_2020);
    case OutputColorSpace::SRGB:
    default:
      return CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
  }
}

static CGColorRenderingIntent to_cg_intent(int32_t intent) {
  switch (intent) {
    case 1: return kCGRenderingIntentRelativeColorimetric;
    case 2: return kCGRenderingIntentSaturation;
    case 3: return kCGRenderingIntentAbsoluteColorimetric;
    default: return kCGRenderingIntentPerceptual;
  }
}
}  // namespace

ExportFormat detect_export_format(const std::string& path, int bpp_hint) {
  auto dot = path.rfind('.');
  if (dot == std::string::npos) return (bpp_hint == 8) ? ExportFormat::PNG8 : ExportFormat::PNG16;
  std::string ext = path.substr(dot + 1);
  std::transform(ext.begin(), ext.end(), ext.begin(), ::tolower);
  if (ext == "heic" || ext == "heif") return ExportFormat::HEIF_HW;
  if (ext == "jpg" || ext == "jpeg") return ExportFormat::JPEG_HW;
  if (ext == "tif" || ext == "tiff") return (bpp_hint == 8) ? ExportFormat::TIFF8 : ExportFormat::TIFF16;
  return (bpp_hint == 8) ? ExportFormat::PNG8 : ExportFormat::PNG16;
}

bool export_image_media_engine(const std::string& out_path,
                               ExportFormat fmt,
                               const void* pixels,
                               uint32_t width,
                               uint32_t height,
                               OutputColorSpace color_space,
                               float quality,
                               double& out_ms,
                               std::string& err,
                               const std::string& icc_file_path,
                               int32_t rendering_intent) {
  const double t0 = now_ms();

  // ARM64 NEON SIMD libjpeg-turbo fast path for sRGB JPEG; use ImageIO when non-sRGB / custom ICC must be embedded
  if (fmt == ExportFormat::JPEG_HW && color_space == OutputColorSpace::SRGB && icc_file_path.empty()) {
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

    CGColorSpaceRef cs = create_cg_colorspace(color_space, icc_file_path, err);
    if (!cs) {
      out_ms = now_ms() - t0;
      return false;
    }
    CGDataProviderRef prov = CGDataProviderCreateWithData(nullptr, pixels, total, nullptr);
    CGBitmapInfo bi = is16
        ? CGBitmapInfo(uint32_t(kCGImageAlphaNoneSkipLast) | uint32_t(kCGBitmapByteOrder16Little))
        : CGBitmapInfo(uint32_t(kCGImageAlphaNoneSkipLast) | uint32_t(kCGBitmapByteOrderDefault));

    CGImageRef cgImg = CGImageCreate(
        width, height, bpc, bpp, bpr, cs, bi, prov, nullptr, false, to_cg_intent(rendering_intent));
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
    else if (fmt == ExportFormat::TIFF16 || fmt == ExportFormat::TIFF8) uti = UTTypeTIFF.identifier;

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
