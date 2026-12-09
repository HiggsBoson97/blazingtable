#import "silicon/media_export.h"
#import <CoreGraphics/CoreGraphics.h>
#import <CoreVideo/CoreVideo.h>
#import <Foundation/Foundation.h>
#import <ImageIO/ImageIO.h>
#import <UniformTypeIdentifiers/UniformTypeIdentifiers.h>
#include <turbojpeg.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

namespace bt {

namespace {
static double now_ms() {
  using clk = std::chrono::steady_clock;
  return std::chrono::duration<double, std::milli>(clk::now().time_since_epoch()).count();
}

// EXIF wants "YYYY:MM:DD HH:MM:SS"; the kernel speaks ISO-8601. Convert when the
// input is ISO-8601, otherwise pass the caller's string through untouched.
static NSString* exif_datetime(const std::string& ts) {
  if (ts.empty()) return nil;
  std::string s = ts;
  if (s.size() >= 19 && s[4] == '-' && s[7] == '-') {
    s[4] = ':';
    s[7] = ':';
    s[10] = ' ';
    const auto dot = s.find('.');
    if (dot != std::string::npos) s = s.substr(0, dot);
    if (s.back() == 'Z') s.pop_back();
  }
  return [NSString stringWithUTF8String:s.c_str()];
}

// Builds the ImageIO property dictionary carrying source EXIF + the target
// orientation. Returns nil when there is nothing to embed (byte-exact legacy
// output for metadata-free exports).
static NSDictionary* build_export_property_dict(const bt::ExportMetadata* meta,
                                                float quality) {
  NSMutableDictionary* props = [NSMutableDictionary dictionary];
  props[(id)kCGImageDestinationLossyCompressionQuality] = @(quality);
  if (meta == nullptr || meta->empty()) return props;

  props[(id)kCGImagePropertyOrientation] = @(int(meta->orientation > 0 ? meta->orientation : 1));

  NSMutableDictionary* tiff = [NSMutableDictionary dictionary];
  if (!meta->make.empty()) tiff[(id)kCGImagePropertyTIFFMake] = [NSString stringWithUTF8String:meta->make.c_str()];
  if (!meta->model.empty()) tiff[(id)kCGImagePropertyTIFFModel] = [NSString stringWithUTF8String:meta->model.c_str()];
  if (!meta->software.empty()) tiff[(id)kCGImagePropertyTIFFSoftware] = [NSString stringWithUTF8String:meta->software.c_str()];
  tiff[(id)kCGImagePropertyTIFFOrientation] = @(int(meta->orientation > 0 ? meta->orientation : 1));
  if (tiff.count > 0) props[(id)kCGImagePropertyTIFFDictionary] = tiff;

  NSMutableDictionary* exif = [NSMutableDictionary dictionary];
  if (!meta->lens.empty()) exif[(id)kCGImagePropertyExifLensModel] = [NSString stringWithUTF8String:meta->lens.c_str()];
  if (meta->iso > 0.0f) exif[(id)kCGImagePropertyExifISOSpeedRatings] = @[@(int(meta->iso + 0.5f))];
  if (meta->aperture > 0.0f) exif[(id)kCGImagePropertyExifFNumber] = @(double(meta->aperture));
  if (meta->shutter > 0.0f) exif[(id)kCGImagePropertyExifExposureTime] = @(double(meta->shutter));
  NSString* dt = exif_datetime(meta->timestamp);
  if (dt) exif[(id)kCGImagePropertyExifDateTimeOriginal] = dt;
  if (dt) exif[(id)kCGImagePropertyExifDateTimeDigitized] = dt;
  if (exif.count > 0) props[(id)kCGImagePropertyExifDictionary] = exif;
  return props;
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
                               int32_t rendering_intent,
                               const ExportMetadata* metadata) {
  const double t0 = now_ms();
  const bool has_metadata = (metadata != nullptr && !metadata->empty());

  // ARM64 NEON SIMD libjpeg-turbo fast path for sRGB JPEG; use ImageIO when non-sRGB / custom ICC / metadata must be embedded
  if (fmt == ExportFormat::JPEG_HW && color_space == OutputColorSpace::SRGB && icc_file_path.empty() &&
      !has_metadata) {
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

    NSDictionary* props = build_export_property_dict(metadata, quality);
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

bool export_hdr_gainmap_media_engine(const std::string& out_path,
                                     ExportFormat fmt,
                                     const uint8_t* sdr_rgba8,
                                     const float* hdr_linear_rec2020_f4,
                                     uint32_t width,
                                     uint32_t height,
                                     OutputColorSpace color_space,
                                     float hdr_headroom_ev,
                                     float quality,
                                     double& out_ms,
                                     std::string& err,
                                     const uint8_t* gpu_gainmap_u8) {
  const double t0 = now_ms();
  if (!sdr_rgba8 || (!gpu_gainmap_u8 && !hdr_linear_rec2020_f4) || width == 0 || height == 0) {
    err = "Invalid buffers for ISO 21496-1 HDR Gain Map export";
    out_ms = now_ms() - t0;
    return false;
  }

  const float max_ev = std::clamp(hdr_headroom_ev, 0.5f, 4.0f);
  const float max_lin = std::exp2(max_ev);
  const float offset_k = 0.015625f;
  const uint32_t gw = width;
  const uint32_t gh = height;
  std::vector<uint8_t> gmap_fallback;
  const uint8_t* gmap_ptr = gpu_gainmap_u8;

  // Fallback only if caller didn't supply GPU-computed gainmap (identical matched-shoulder math)
  if (!gmap_ptr) {
    gmap_fallback.assign(size_t(gw) * gh, 0);
    auto srgb_to_lin = [](float c) -> float {
      return (c <= 0.04045f) ? (c / 12.92f) : std::pow((c + 0.055f) / 1.055f, 2.4f);
    };
    const float knee = 0.85f;
    for (uint32_t y = 0; y < gh; ++y) {
      for (uint32_t x = 0; x < gw; ++x) {
        const size_t idx = (size_t(y) * width + x) * 4;
        float sr = srgb_to_lin(sdr_rgba8[idx + 0] / 255.0f);
        float sg = srgb_to_lin(sdr_rgba8[idx + 1] / 255.0f);
        float sb = srgb_to_lin(sdr_rgba8[idx + 2] / 255.0f);
        float y_sdr = std::clamp(0.2126f * sr + 0.7152f * sg + 0.0722f * sb, 0.0f, 1.0f);
        float hr = std::max(0.0f, hdr_linear_rec2020_f4[idx + 0]);
        float hg = std::max(0.0f, hdr_linear_rec2020_f4[idx + 1]);
        float hb = std::max(0.0f, hdr_linear_rec2020_f4[idx + 2]);
        float y_scene = 0.2627f * hr + 0.6780f * hg + 0.0593f * hb;
        float y_hdr = y_sdr;
        if (y_sdr > knee && y_scene > y_sdr) {
          float t = std::clamp((y_sdr - knee) / (0.93f - knee), 0.0f, 1.0f);
          float w = t * t * (3.0f - 2.0f * t);
          float ex = std::max(0.0f, y_scene - knee);
          float span = std::max(max_lin - knee, 0.05f);
          float u = ex / span;
          float hdr_raw = knee + span * (u / std::pow(1.0f + std::pow(u, 2.5f), 0.4f));
          y_hdr = y_sdr + (std::max(y_sdr, hdr_raw) - y_sdr) * w;
        }
        float ratio = (y_hdr + offset_k) / (y_sdr + offset_k);
        float log2_g = std::clamp(std::log2(std::max(1.0f, ratio)), 0.0f, max_ev);
        float norm = std::clamp(log2_g / max_ev, 0.0f, 1.0f);
        gmap_fallback[size_t(y) * gw + x] = uint8_t(norm * 255.0f + 0.5f);
      }
    }
    gmap_ptr = gmap_fallback.data();
  }

  @autoreleasepool {
    // Tag CGImage with the EXACT OutputColorSpace rendered by MetalEngine (zero P3 mistagging!)
    CGColorSpaceRef cs = create_cg_colorspace(color_space, "", err);
    if (!cs) { out_ms = now_ms() - t0; return false; }

    CGDataProviderRef prov = CGDataProviderCreateWithData(nullptr, sdr_rgba8, size_t(width) * height * 4, nullptr);
    CGBitmapInfo bi = CGBitmapInfo(uint32_t(kCGImageAlphaNoneSkipLast) | uint32_t(kCGBitmapByteOrderDefault));
    CGImageRef baseImg = CGImageCreate(width, height, 8, 32, size_t(width) * 4, cs, bi, prov, nullptr, false, kCGRenderingIntentPerceptual);
    CGDataProviderRelease(prov);
    CGColorSpaceRelease(cs);
    if (!baseImg) { err = "CGImageCreate failed for HDR base"; out_ms = now_ms() - t0; return false; }

    NSString* uti = (fmt == ExportFormat::HEIF_HW) ? UTTypeHEIC.identifier : UTTypeJPEG.identifier;
    NSURL* url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:out_path.c_str()]];
    CGImageDestinationRef dest = CGImageDestinationCreateWithURL((__bridge CFURLRef)url, (__bridge CFStringRef)uti, 1, nullptr);
    if (!dest) { CGImageRelease(baseImg); err = "CGImageDestinationCreateWithURL failed"; out_ms = now_ms() - t0; return false; }

    NSDictionary* makerApple = @{ @"33" : @(max_ev), @"48" : @(0.0f) };
    NSDictionary* imgProps = @{
      (id)kCGImageDestinationLossyCompressionQuality : @(quality),
      (id)kCGImagePropertyMakerAppleDictionary : makerApple,
    };
    CGImageDestinationAddImage(dest, baseImg, (__bridge CFDictionaryRef)imgProps);

    CGMutableImageMetadataRef auxMeta = CGImageMetadataCreateMutable();
    if (auxMeta) {
      // Apple HDRGainMap namespace (macOS Preview / Photos / Safari / iOS XDR)
      CGImageMetadataRegisterNamespaceForPrefix(
          auxMeta, CFSTR("http://ns.apple.com/HDRGainMap/1.0/"), CFSTR("HDRGainMap"), nullptr);
      CGImageMetadataSetValueWithPath(
          auxMeta, nullptr, CFSTR("HDRGainMap:HDRGainMapVersion"), (__bridge CFTypeRef)@(131072));
      CGImageMetadataSetValueWithPath(
          auxMeta, nullptr, CFSTR("HDRGainMap:HDRGainMapHeadroom"), (__bridge CFTypeRef)@(double(max_lin)));

      // Full ISO 21496-1 / Adobe Gain Map XMP metadata (hdrgm:*)
      CGImageMetadataRegisterNamespaceForPrefix(
          auxMeta, CFSTR("http://ns.adobe.com/hdr-gain-map/1.0/"), CFSTR("hdrgm"), nullptr);
      CGImageMetadataSetValueWithPath(auxMeta, nullptr, CFSTR("hdrgm:Version"), CFSTR("1.0"));
      CGImageMetadataSetValueWithPath(auxMeta, nullptr, CFSTR("hdrgm:GainMapMin"), (__bridge CFTypeRef)@(0.0));
      CGImageMetadataSetValueWithPath(auxMeta, nullptr, CFSTR("hdrgm:GainMapMax"), (__bridge CFTypeRef)@(double(max_ev)));
      CGImageMetadataSetValueWithPath(auxMeta, nullptr, CFSTR("hdrgm:Gamma"), (__bridge CFTypeRef)@(1.0));
      CGImageMetadataSetValueWithPath(auxMeta, nullptr, CFSTR("hdrgm:OffsetSDR"), (__bridge CFTypeRef)@(double(offset_k)));
      CGImageMetadataSetValueWithPath(auxMeta, nullptr, CFSTR("hdrgm:OffsetHDR"), (__bridge CFTypeRef)@(double(offset_k)));
      CGImageMetadataSetValueWithPath(auxMeta, nullptr, CFSTR("hdrgm:HDRCapacityMin"), (__bridge CFTypeRef)@(0.0));
      CGImageMetadataSetValueWithPath(auxMeta, nullptr, CFSTR("hdrgm:HDRCapacityMax"), (__bridge CFTypeRef)@(double(max_ev)));
      CGImageMetadataSetValueWithPath(auxMeta, nullptr, CFSTR("hdrgm:BaseRenditionIsHDR"), CFSTR("False"));
    }
    NSData* gdata = [NSData dataWithBytesNoCopy:const_cast<uint8_t*>(gmap_ptr)
                                         length:size_t(gw) * gh
                                   freeWhenDone:NO];
    NSDictionary* auxDesc = @{
      (id)kCGImagePropertyWidth : @(gw),
      (id)kCGImagePropertyHeight : @(gh),
      (id)kCGImagePropertyBytesPerRow : @(gw),
      (id)kCGImagePropertyPixelFormat : @(kCVPixelFormatType_OneComponent8),
    };
    NSMutableDictionary* auxInfo = [NSMutableDictionary dictionaryWithDictionary:@{
      (id)kCGImageAuxiliaryDataInfoData : gdata,
      (id)kCGImageAuxiliaryDataInfoDataDescription : auxDesc,
    }];
    if (auxMeta) {
      auxInfo[(id)kCGImageAuxiliaryDataInfoMetadata] = (__bridge id)auxMeta;
    }
    CGImageDestinationAddAuxiliaryDataInfo(
        dest, kCGImageAuxiliaryDataTypeHDRGainMap, (__bridge CFDictionaryRef)auxInfo);
    if (auxMeta) CFRelease(auxMeta);

    BOOL ok = CGImageDestinationFinalize(dest);
    CFRelease(dest);
    CGImageRelease(baseImg);
    out_ms = now_ms() - t0;
    if (!ok) { err = "CGImageDestinationFinalize failed for HDR Gain Map"; return false; }
    return true;
  }
}

bool export_hdr_pq10_media_engine(const std::string& out_path,
                                  const uint16_t* pq_rgba16,
                                  uint32_t width,
                                  uint32_t height,
                                  float quality,
                                  double& out_ms,
                                  std::string& err) {
  const double t0 = now_ms();
  if (!pq_rgba16 || width == 0 || height == 0) {
    err = "Invalid PQ buffer";
    out_ms = now_ms() - t0;
    return false;
  }
  @autoreleasepool {
    CGColorSpaceRef cs = CGColorSpaceCreateWithName(kCGColorSpaceITUR_2100_PQ);
    if (!cs) cs = CGColorSpaceCreateWithName(kCGColorSpaceITUR_2020);
    CGDataProviderRef prov = CGDataProviderCreateWithData(nullptr, pq_rgba16, size_t(width) * height * 8, nullptr);
    CGBitmapInfo bi = CGBitmapInfo(uint32_t(kCGImageAlphaNoneSkipLast) | uint32_t(kCGBitmapByteOrder16Little));
    CGImageRef img = CGImageCreate(width, height, 16, 64, size_t(width) * 8, cs, bi, prov, nullptr, false, kCGRenderingIntentPerceptual);
    CGDataProviderRelease(prov);
    CGColorSpaceRelease(cs);
    if (!img) { err = "CGImageCreate(PQ16) failed"; out_ms = now_ms() - t0; return false; }

    NSURL* url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:out_path.c_str()]];
    CGImageDestinationRef dest = CGImageDestinationCreateWithURL((__bridge CFURLRef)url, (__bridge CFStringRef)UTTypeHEIC.identifier, 1, nullptr);
    if (!dest) { CGImageRelease(img); err = "CGImageDestinationCreateWithURL(HEIC PQ) failed"; out_ms = now_ms() - t0; return false; }
    NSDictionary* props = @{ (id)kCGImageDestinationLossyCompressionQuality : @(quality) };
    CGImageDestinationAddImage(dest, img, (__bridge CFDictionaryRef)props);
    BOOL ok = CGImageDestinationFinalize(dest);
    CFRelease(dest);
    CGImageRelease(img);
    out_ms = now_ms() - t0;
    if (!ok) { err = "Failed to finalize 10-bit PQ HEIC"; return false; }
    return true;
  }
}

}  // namespace bt
