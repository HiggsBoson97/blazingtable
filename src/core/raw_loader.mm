#import "core/raw_loader.h"
#include "core/camera_profiles.h"
#include "core/time_util.h"
#import <CoreGraphics/CoreGraphics.h>
#import <CoreImage/CoreImage.h>
#import <Foundation/Foundation.h>
#import <ImageIO/ImageIO.h>
#import <mach/mach.h>
#import <malloc/malloc.h>
#include <libraw/libraw.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <memory>
#include <vector>

namespace bt {

const char* raw_backend_name(RawBackend b) {
  switch (b) {
    case RawBackend::LibRaw: return "libraw";
    case RawBackend::CoreImageRaw: return "ciraw";
    case RawBackend::ImageIoRgb: return "imageio-rgb";
    case RawBackend::None: break;
  }
  return "none";
}

const char* raw_backend_json_name(RawBackend b) {
  if (b == RawBackend::None) return "failed";
  return raw_backend_name(b);
}

std::string DecodeDiagnostic::message() const {
  if (status == RawDecodeStatus::Ok) return "OK";
  return std::string(raw_decode_status_name(status)) + ": " + detail;
}

namespace {

static void mat3_mul(const float A[9], const float B[9], float C[9]) {
  for (int r = 0; r < 3; ++r) {
    for (int c = 0; c < 3; ++c) {
      C[r * 3 + c] = A[r * 3 + 0] * B[0 * 3 + c] +
                     A[r * 3 + 1] * B[1 * 3 + c] +
                     A[r * 3 + 2] * B[2 * 3 + c];
    }
  }
}

// Linear sRGB (D65) -> Linear Rec2020 (D65) exact matrix
static constexpr float kSrgbToRec2020[9] = {
    0.6274039f, 0.3292830f, 0.0433131f,
    0.0690973f, 0.9195404f, 0.0113623f,
    0.0163914f, 0.0880133f, 0.8955953f,
};

// Linear Display P3 (D65) -> Linear Rec2020 (D65) exact matrix
static constexpr float kDisplayP3ToRec2020[9] = {
    0.7538330f, 0.1985974f, 0.0475696f,
    0.0457438f, 0.9417772f, 0.0124789f,
   -0.0012103f, 0.0176017f, 0.9836086f,
};

static inline float srgb_eotf(float v) {
  v = std::max(0.0f, v);
  return (v <= 0.04045f) ? (v / 12.92f) : std::pow((v + 0.055f) / 1.055f, 2.4f);
}

// Metadata-only ImageIO probe used to fill gaps LibRaw leaves empty (notably
// sparse mobile DNGs: ISO 0 / numeric-only Model / no DateTimeOriginal).
struct ImageIoMeta {
  std::string datetime;
  std::string make;
  std::string model;
  float iso = 0.0f;
  bool ok = false;
};

static ImageIoMeta probe_imageio_metadata(const std::string& path) {
  ImageIoMeta m;
  @autoreleasepool {
    NSURL* url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:path.c_str()]];
    CGImageSourceRef src = CGImageSourceCreateWithURL((__bridge CFURLRef)url, nullptr);
    if (!src) return m;
    CFDictionaryRef props = CGImageSourceCopyPropertiesAtIndex(src, 0, nullptr);
    CFRelease(src);
    if (!props) return m;
    NSDictionary* ns = (__bridge NSDictionary*)props;
    NSDictionary* tiff = ns[(id)kCGImagePropertyTIFFDictionary];
    NSDictionary* exif = ns[(id)kCGImagePropertyExifDictionary];
    auto str = [](NSDictionary* d, CFStringRef k) -> std::string {
      if (![d isKindOfClass:[NSDictionary class]]) return {};
      id v = d[(__bridge id)k];
      return [v isKindOfClass:[NSString class]] ? std::string([(NSString*)v UTF8String]) : std::string{};
    };
    m.datetime = str(exif, kCGImagePropertyExifDateTimeOriginal);
    if (m.datetime.empty()) m.datetime = str(exif, kCGImagePropertyExifDateTimeDigitized);
    if (m.datetime.empty()) m.datetime = str(tiff, kCGImagePropertyTIFFDateTime);
    m.make = str(tiff, kCGImagePropertyTIFFMake);
    m.model = str(tiff, kCGImagePropertyTIFFModel);
    if ([exif isKindOfClass:[NSDictionary class]]) {
      id isos = exif[(id)kCGImagePropertyExifISOSpeedRatings];
      if ([isos isKindOfClass:[NSArray class]] && [(NSArray*)isos count] > 0 &&
          [[(NSArray*)isos firstObject] isKindOfClass:[NSNumber class]]) {
        m.iso = [[(NSArray*)isos firstObject] floatValue];
      }
    }
    CFRelease(props);
    m.ok = !(m.datetime.empty() && m.make.empty() && m.model.empty() && m.iso <= 0.0f);
  }
  return m;
}

// A bare model token like "12" is not a usable camera identity.
static bool model_is_weak(const std::string& model) {
  if (model.empty()) return true;
  return std::all_of(model.begin(), model.end(), [](char c) {
    return c >= '0' && c <= '9';
  });
}

static std::string format_libraw_timestamp(time_t t) {
  if (t <= 0) return {};
  std::tm tm {};
  // LibRaw decodes EXIF's timezone-less timestamp into local time, so format it
  // back with localtime to reproduce the original wall-clock string.
  if (!localtime_r(&t, &tm)) return {};
  char buf[32];
  std::strftime(buf, sizeof(buf), "%Y:%m:%d %H:%M:%S", &tm);
  return buf;
}

static void apply_scan_optics(const TiffHeaderScan& scan, RawImageInfo& info) {
  const TiffOpticsData& opt = scan.optics;
  if (!opt.has_dist && !opt.has_vig && !opt.has_tca) return;
  info.auto_lens_k1 = opt.k1;
  info.auto_lens_k2 = opt.k2;
  info.auto_lens_tca_r = opt.tca_r;
  info.auto_lens_tca_b = opt.tca_b;
  info.auto_lens_vig = opt.vig;
  info.has_verified_optical_profile = (opt.has_dist || opt.has_vig);
  info.auto_lens_source = info.has_verified_optical_profile && !opt.source.empty()
      ? opt.source
      : "none_sharpness_only";
}

static int32_t exif_orient_to_libraw_flip(int32_t exif_o) {
  // LibRaw flip conventions: 0=none, 3=180, 5=90CCW(EXIF 8), 6=90CW(EXIF 6)
  switch (exif_o) {
    case 3: return 3;
    case 6: return 6;
    case 8: return 5;
    default: return 0;
  }
}

static int32_t libraw_flip_to_exif_orient(int32_t flip) {
  switch (flip) {
    case 3: return 3;
    case 5: return 8;
    case 6: return 6;
    default: return 1;
  }
}

static bool is_rgb_container_ext(const std::string& path) {
  auto dot = path.rfind('.');
  if (dot == std::string::npos) return false;
  std::string ext = path.substr(dot + 1);
  std::transform(ext.begin(), ext.end(), ext.begin(), ::tolower);
  return (ext == "heic" || ext == "heif" || ext == "jpg" || ext == "jpeg" ||
          ext == "png" || ext == "tif" || ext == "tiff" || ext == "webp");
}

static CfaPattern detect_cfa(const libraw_iparams_t& ip, uint32_t left, uint32_t top) {
  auto c_at = [&](int y, int x) -> int {
    const unsigned f = ip.filters;
    return int((f >> ((((y + int(top)) << 1 & 14) + ((x + int(left)) & 1)) << 1)) & 3u);
  };
  int c00 = c_at(0, 0);
  int c01 = c_at(0, 1);
  int c10 = c_at(1, 0);
  int c11 = c_at(1, 1);
  if (c00 == 0 && c11 == 2) return CfaPattern::RGGB;
  if (c00 == 2 && c11 == 0) return CfaPattern::BGGR;
  if (c01 == 0 && c10 == 2) return CfaPattern::GRBG;
  if (c01 == 2 && c10 == 0) return CfaPattern::GBRG;
  return CfaPattern::RGGB;
}

static bool load_rgb_image_imageio(id<MTLDevice> device,
                                   const std::string& path,
                                   LoadedRaw& out,
                                   double t0,
                                   std::string& err) {
  @autoreleasepool {
    NSURL* url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:path.c_str()]];
    CGImageSourceRef src = CGImageSourceCreateWithURL((__bridge CFURLRef)url, nullptr);
    if (!src) {
      err = "ImageIO failed to open RGB image: " + path;
      return false;
    }

    int32_t exif_orient = 1;
    std::string exif_make, exif_model, exif_lens, exif_datetime;
    float exif_focal = 0.0f, exif_aperture = 0.0f, exif_iso = 100.0f, exif_shutter = 0.0f;
    CFDictionaryRef props = CGImageSourceCopyPropertiesAtIndex(src, 0, nullptr);
    if (props) {
      CFNumberRef oNum = (CFNumberRef)CFDictionaryGetValue(props, kCGImagePropertyOrientation);
      if (oNum) CFNumberGetValue(oNum, kCFNumberSInt32Type, &exif_orient);

      NSDictionary* nsProps = (__bridge NSDictionary*)props;
      NSDictionary* tiff = nsProps[(id)kCGImagePropertyTIFFDictionary];
      if ([tiff isKindOfClass:[NSDictionary class]]) {
        if ([tiff[(id)kCGImagePropertyTIFFMake] isKindOfClass:[NSString class]])
          exif_make = [tiff[(id)kCGImagePropertyTIFFMake] UTF8String];
        if ([tiff[(id)kCGImagePropertyTIFFModel] isKindOfClass:[NSString class]])
          exif_model = [tiff[(id)kCGImagePropertyTIFFModel] UTF8String];
        if ([tiff[(id)kCGImagePropertyTIFFDateTime] isKindOfClass:[NSString class]])
          exif_datetime = [tiff[(id)kCGImagePropertyTIFFDateTime] UTF8String];
      }
      NSDictionary* exif = nsProps[(id)kCGImagePropertyExifDictionary];
      if ([exif isKindOfClass:[NSDictionary class]]) {
        if ([exif[(id)kCGImagePropertyExifFocalLength] isKindOfClass:[NSNumber class]])
          exif_focal = [exif[(id)kCGImagePropertyExifFocalLength] floatValue];
        else if ([exif[(id)kCGImagePropertyExifFocalLenIn35mmFilm] isKindOfClass:[NSNumber class]])
          exif_focal = [exif[(id)kCGImagePropertyExifFocalLenIn35mmFilm] floatValue];
        if ([exif[(id)kCGImagePropertyExifFNumber] isKindOfClass:[NSNumber class]])
          exif_aperture = [exif[(id)kCGImagePropertyExifFNumber] floatValue];
        if ([exif[(id)kCGImagePropertyExifExposureTime] isKindOfClass:[NSNumber class]])
          exif_shutter = [exif[(id)kCGImagePropertyExifExposureTime] floatValue];
        if ([exif[(id)kCGImagePropertyExifLensModel] isKindOfClass:[NSString class]])
          exif_lens = [exif[(id)kCGImagePropertyExifLensModel] UTF8String];
        if ([exif[(id)kCGImagePropertyExifDateTimeOriginal] isKindOfClass:[NSString class]])
          exif_datetime = [exif[(id)kCGImagePropertyExifDateTimeOriginal] UTF8String];
        else if ([exif[(id)kCGImagePropertyExifDateTimeDigitized] isKindOfClass:[NSString class]])
          exif_datetime = [exif[(id)kCGImagePropertyExifDateTimeDigitized] UTF8String];
        id isos = exif[(id)kCGImagePropertyExifISOSpeedRatings];
        if ([isos isKindOfClass:[NSArray class]] && [(NSArray*)isos count] > 0 && [[(NSArray*)isos firstObject] isKindOfClass:[NSNumber class]])
          exif_iso = [[(NSArray*)isos firstObject] floatValue];
      }
      CFRelease(props);
    }

    CGImageRef img = CGImageSourceCreateImageAtIndex(src, 0, nullptr);
    CFRelease(src);
    if (!img) {
      err = "ImageIO failed to decode image frame: " + path;
      return false;
    }

    const uint32_t w = uint32_t(CGImageGetWidth(img));
    const uint32_t h = uint32_t(CGImageGetHeight(img));
    bool is_p3 = false;
    CGColorSpaceRef src_cs = CGImageGetColorSpace(img);
    if (src_cs) {
      CFStringRef name = CGColorSpaceGetName(src_cs);
      if (name && CFStringFind(name, CFSTR("P3"), 0).location != kCFNotFound) {
        is_p3 = true;
      }
    }

    // Decode into 16-bit RGBA in native Display P3 (if P3) or sRGB (preserving full 16-bit precision)
    CGColorSpaceRef dst_cs = CGColorSpaceCreateWithName(
        is_p3 ? kCGColorSpaceDisplayP3 : kCGColorSpaceSRGB);
    std::vector<uint16_t> rgba16(size_t(w) * h * 4);
    CGBitmapInfo bi = CGBitmapInfo(uint32_t(kCGImageAlphaPremultipliedLast) |
                                   uint32_t(kCGBitmapByteOrder16Little));
    CGContextRef ctx = CGBitmapContextCreate(
        rgba16.data(), w, h, 16, size_t(w) * 8, dst_cs, bi);
    CGColorSpaceRelease(dst_cs);
    if (!ctx) {
      CGImageRelease(img);
      err = "CGBitmapContextCreate(16-bit) failed";
      return false;
    }
    CGContextDrawImage(ctx, CGRectMake(0, 0, w, h), img);
    CGContextRelease(ctx);
    CGImageRelease(img);

    const size_t nbytes = size_t(w) * h * sizeof(float) * 4;
    out.raw_buffer = [device newBufferWithLength:nbytes options:MTLResourceStorageModeShared];
    if (!out.raw_buffer) {
      err = "Failed to allocate MTLStorageModeShared FP32 buffer for RGB image";
      return false;
    }
    float* dst = static_cast<float*>(out.raw_buffer.contents);
    const float* mat = is_p3 ? kDisplayP3ToRec2020 : kSrgbToRec2020;
    const float inv65535 = 1.0f / 65535.0f;
    const size_t npix = size_t(w) * h;
    for (size_t i = 0; i < npix; ++i) {
      float r = srgb_eotf(rgba16[i * 4 + 0] * inv65535);
      float g = srgb_eotf(rgba16[i * 4 + 1] * inv65535);
      float b = srgb_eotf(rgba16[i * 4 + 2] * inv65535);
      dst[i * 4 + 0] = mat[0] * r + mat[1] * g + mat[2] * b;
      dst[i * 4 + 1] = mat[3] * r + mat[4] * g + mat[5] * b;
      dst[i * 4 + 2] = mat[6] * r + mat[7] * g + mat[8] * b;
      dst[i * 4 + 3] = 1.0f;
    }

    out.info.is_rgb_input = true;
    out.info.raw_width = w;
    out.info.raw_height = h;
    out.info.width = w;
    out.info.height = h;
    out.info.rawprepare_width = w;
    out.info.rawprepare_height = h;
    out.info.exif_width = w;
    out.info.exif_height = h;
    out.info.exif_orientation = exif_orient;
    out.info.flip = exif_orient_to_libraw_flip(exif_orient);
    out.info.make = exif_make.empty() ? "RGB" : exif_make;
    out.info.model = exif_model.empty() ? (is_p3 ? "DisplayP3" : "sRGB") : exif_model;
    out.info.capture_datetime = exif_datetime;
    out.info.lens_name = exif_lens;
    out.info.focal_mm = exif_focal;
    out.info.aperture = exif_aperture;
    out.info.iso = exif_iso;
    out.info.shutter = exif_shutter;
    out.info.has_auto_lens = true;
    out.info.has_verified_optical_profile = false;
    out.info.auto_lens_source = "none_sharpness_only";
    out.info.auto_lens_k1 = 0.0f;
    out.info.auto_lens_k2 = 0.0f;
    out.info.auto_lens_tca_r = 1.0f;
    out.info.auto_lens_tca_b = 1.0f;
    out.info.auto_lens_vig = 0.0f;
    out.info.auto_lens_sharpness = 0.45f;
    // Identity cam_to_rec2020 since pixels are already linear Rec2020
    const float eye[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
    std::memcpy(out.info.cam_to_rec2020, eye, sizeof(eye));
    std::memcpy(out.info.cam_to_srgb, eye, sizeof(eye));
    out.info.load_ms = now_ms() - t0;
    return true;
  }
}

static bool parse_pfm_header(FILE* fp, uint32_t& w, uint32_t& h, bool& is_rgb, float& scale) {
  char magic[8] = {};
  if (std::fscanf(fp, "%7s", magic) != 1) return false;
  if (std::strcmp(magic, "Pf") == 0) is_rgb = false;
  else if (std::strcmp(magic, "PF") == 0) is_rgb = true;
  else return false;
  if (std::fscanf(fp, "%u %u %f", &w, &h, &scale) != 3) return false;
  int ch = std::fgetc(fp);
  if (ch == '\r') ch = std::fgetc(fp);
  (void)ch;
  return w > 0 && h > 0;
}

}  // namespace


bool raw_path_is_rgb_container(const std::string& path) { return is_rgb_container_ext(path); }

// WHY: P29-3 — Metal's zero-copy buffer contract is page alignment, and an Apple
// WHY: Silicon host's page is 16 KiB (`vm_page_size`), not the 4 KiB Intel default.
static size_t shared_raw_page_bytes() {
  const size_t p = size_t(vm_page_size);
  return (p > 0) ? p : size_t(16384);
}

// WHY: P29-3 — LibRaw unpacks a 60 MP sensor plane into its own heap buffer (~122 MB for
// WHY: a Sony ARW) and the old path then memcpy'd every byte into a second MTLBuffer:
// WHY: +97.3 MB of DRAM traffic per ARW on top of a 22.5 ms warm decode. Handing
// WHY: LibRaw's own page-aligned buffer to Metal removes that copy, so the sensor plane
// WHY: exists once in Unified Memory and the pixels are the very same bytes.
static id<MTLBuffer> adopt_libraw_raw_plane(id<MTLDevice> device,
                                            std::unique_ptr<LibRaw>& lr_owner,
                                            size_t nbytes) {
  LibRaw& lr = *lr_owner;
  const uint16_t* plane = lr.imgdata.rawdata.raw_image;
  void* alloc_base = lr.imgdata.rawdata.raw_alloc;
  if (!plane || nbytes == 0) return nil;
  // SAFETY: adopt only the base of the allocation LibRaw would otherwise recycle(), and
  // SAFETY: only while it satisfies the 16 KiB page alignment Metal demands, so the
  // SAFETY: wrapped range is exactly one live allocation LibRaw still owns.
  if (alloc_base != static_cast<void*>(const_cast<uint16_t*>(plane))) return nil;
  const size_t page = shared_raw_page_bytes();
  if ((reinterpret_cast<uintptr_t>(plane) % page) != 0) return nil;
  // WHY: Metal's wrap contract is a whole number of pages, not only a page-aligned base,
  // WHY: so the wrapped length is rounded up to the next page boundary. The rounding may
  // WHY: only reach into bytes this very allocation still owns: LibRaw unpacks the plane
  // WHY: with spare rows into a malloc-backed block, so malloc_size() answers the headroom
  // WHY: question exactly and refuses adoption whenever the last page would overrun it.
  const size_t wrapped_len = ((nbytes + page - 1) / page) * page;
  if (malloc_size(alloc_base) < wrapped_len) return nil;
  // SAFETY: LibRaw frees the plane through its own per-object memory pool
  // SAFETY: (`memmgr.cleanup()` inside recycle()) and the pool has no public way to hand
  // SAFETY: a buffer to a second owner, so the MTLBuffer keeps the LibRaw object alive
  // SAFETY: and releases it here: the plane is freed exactly once, at the only moment it
  // SAFETY: is safe to, after Metal has dropped the buffer.
  LibRaw* owner = lr_owner.release();
  id<MTLBuffer> wrapped =
      [device newBufferWithBytesNoCopy:const_cast<uint16_t*>(plane)
                                 length:wrapped_len
                                options:MTLResourceStorageModeShared
                            deallocator:^(void* pointer, NSUInteger length) {
                              (void)pointer;
                              (void)length;
                              delete owner;
                            }];
  if (!wrapped) {
    // SAFETY: Metal refused the wrap, so nothing can still observe the plane from the
    // SAFETY: GPU side: hand the LibRaw object back to the caller to recycle normally.
    lr_owner.reset(owner);
    return nil;
  }
  return wrapped;
}

// WHY: an arena too small for a page-aligned MTLBuffer (tiny synthetic frames, ~8 KiB)
// WHY: cannot be wrapped zero-copy, so those frames keep a byte-exact copy into a
// WHY: Metal-owned buffer: parity never depends on the allocator's alignment.
static bool copy_libraw_raw_plane(id<MTLDevice> device, const uint16_t* plane, size_t nbytes,
                                  id<MTLBuffer> __strong& out_buf) {
  out_buf = [device newBufferWithLength:nbytes options:MTLResourceStorageModeShared];
  if (!out_buf) return false;
  std::memcpy(out_buf.contents, plane, nbytes);
  return true;
}


// =============================================================================
// Backend 2: Apple CoreImage `CIRAWFilter` (native RAW decoder).
// ZERO-COPY: the FP32 image is rendered straight into an MTLBuffer-backed
// RGBA32Float texture in extended linear Rec.2020, never through a CPU loop.
// =============================================================================
static bool fill_dng_color_profile(const TiffHeaderScan& scan, const libraw_dng_color_t* lr_color,
                                   const libraw_dng_levels_t* lr_levels, DngColorProfile& out);

static bool load_raw_with_ciraw(id<MTLDevice> device, const std::string& path,
                                const TiffHeaderScan& scan, LoadedRaw& out,
                                double t0, std::string& err) {
  if (@available(macOS 12.0, *)) {
    @autoreleasepool {
      NSURL* url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:path.c_str()]];
      CIRAWFilter* filter = [CIRAWFilter filterWithImageURL:url];
      if (!filter) {
        err = "CIRAWFilter does not support this file";
        return false;
      }
      // Decode scene-linear: no boost, no gamut mapping, no lens correction, no
      // rotation (orientation is applied exactly once by the Metal flip stage).
      filter.boostAmount = 0.0f;
      filter.boostShadowAmount = 0.0f;
      filter.gamutMappingEnabled = NO;
      if ([filter isLensCorrectionSupported]) filter.lensCorrectionEnabled = NO;
      filter.scaleFactor = 1.0f;
      filter.orientation = kCGImagePropertyOrientationUp;

      CIImage* image = filter.outputImage;
      if (!image) {
        err = "CIRAWFilter produced no output image";
        return false;
      }
      const CGRect ext = image.extent;
      const uint32_t w = uint32_t(std::max(0.0, std::floor(ext.size.width)));
      const uint32_t h = uint32_t(std::max(0.0, std::floor(ext.size.height)));
      if (w == 0 || h == 0) {
        err = "CIRAWFilter output extent is empty";
        return false;
      }

      MTLTextureDescriptor* td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA32Float
                                                                              width:w
                                                                             height:h
                                                                          mipmapped:NO];
      td.usage = MTLTextureUsageShaderRead | MTLTextureUsageRenderTarget;
      td.storageMode = MTLStorageModeShared;
      const size_t row_bytes = size_t(w) * sizeof(float) * 4;
      id<MTLBuffer> buf = [device newBufferWithLength:row_bytes * h options:MTLResourceStorageModeShared];
      if (!buf) {
        err = "Failed to allocate MTLStorageModeShared buffer for CIRAWFilter output";
        return false;
      }
      id<MTLTexture> tex = [buf newTextureWithDescriptor:td offset:0 bytesPerRow:row_bytes];
      if (!tex) {
        err = "Failed to wrap MTLStorageModeShared buffer in a RGBA32Float texture";
        return false;
      }

      CGColorSpaceRef linear2020 = CGColorSpaceCreateWithName(kCGColorSpaceExtendedLinearITUR_2020);
      CIContext* ctx = [CIContext contextWithMTLDevice:device options:@{
        kCIContextWorkingColorSpace : (__bridge id)linear2020,
        kCIContextOutputColorSpace : (__bridge id)linear2020,
        kCIContextUseSoftwareRenderer : @NO,
      }];
      if (!ctx) {
        CGColorSpaceRelease(linear2020);
        err = "Failed to create a Metal CIContext for CIRAWFilter";
        return false;
      }
      [ctx render:image
        toMTLTexture:tex
       commandBuffer:nil
              bounds:CGRectMake(0, 0, w, h)
          colorSpace:linear2020];
      CGColorSpaceRelease(linear2020);

      std::string make = scan.make;
      std::string model = scan.model;
      if (model_is_weak(model) && !scan.unique_model.empty() && !model_is_weak(scan.unique_model)) {
        model = scan.unique_model;
      }
      std::string dt = scan.datetime;
      float iso = scan.iso;
      if (!scan.is_tiff || make.empty() || model_is_weak(model) || dt.empty() || iso <= 0.0f) {
        const ImageIoMeta meta = probe_imageio_metadata(path);
        if (make.empty()) make = meta.make;
        if (model_is_weak(model) && !meta.model.empty()) model = meta.model;
        if (dt.empty()) dt = meta.datetime;
        if (iso <= 0.0f && meta.iso > 0.0f) iso = meta.iso;
      }
      out.raw_buffer = buf;
      out.info.is_rgb_input = true;
      out.info.decoder_backend = "ciraw";
      out.info.raw_width = w;
      out.info.raw_height = h;
      out.info.width = w;
      out.info.height = h;
      out.info.rawprepare_width = w;
      out.info.rawprepare_height = h;
      out.info.exif_width = w;
      out.info.exif_height = h;
      out.info.flip = 0;
      out.info.exif_orientation = 1;
      out.info.make = make;
      out.info.model = model;
      out.info.capture_datetime = dt;
      if (iso > 0.0f) out.info.iso = iso;
      out.info.has_auto_lens = true;
      out.info.auto_lens_source = "ciraw_native";
      out.info.auto_lens_sharpness = 0.45f;
      // Record the DNG calibration for provenance/tests, but do NOT rebuild the
      // matrix here: CIRAWFilter already applies its own DNG colour pipeline
      // (including BaselineExposure), so overriding either would double-count.
      fill_dng_color_profile(scan, nullptr, nullptr, out.info.dng);
      const float eye[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
      std::memcpy(out.info.cam_to_rec2020, eye, sizeof(eye));
      std::memcpy(out.info.cam_to_srgb, eye, sizeof(eye));
      out.info.load_ms = now_ms() - t0;
      return true;
    }
  }
  err = "CIRAWFilter requires macOS 12 or newer";
  return false;
}

// DNG 1.4 colour calibration. The single-pass TIFF IFD0 scan is
// authoritative (LibRaw does not always surface profile 2's forward matrix or
// the analog balance); LibRaw's already-parsed copy is the fallback for files
// whose IFD0 the walker cannot reach.
static bool fill_dng_color_profile(const TiffHeaderScan& scan, const libraw_dng_color_t* lr_color,
                                   const libraw_dng_levels_t* lr_levels, DngColorProfile& out) {
  out = DngColorProfile{};
  if (scan.dng_color.valid) {
    out = scan.dng_color;
    return true;
  }
  if (!lr_color) return false;
  const bool has1 = std::fabs(lr_color[0].colormatrix[0][0]) + std::fabs(lr_color[0].colormatrix[0][1]) +
                        std::fabs(lr_color[0].colormatrix[0][2]) + std::fabs(lr_color[0].colormatrix[1][1]) > 1e-4f;
  if (!has1) return false;
  auto read_cm = [](const float src[4][3], float dst[9]) {
    for (int r = 0; r < 3; ++r)
      for (int c = 0; c < 3; ++c) dst[r * 3 + c] = src[r][c];
  };
  auto read_cc = [](const float src[4][4], float dst[9]) {
    for (int r = 0; r < 3; ++r)
      for (int c = 0; c < 3; ++c) dst[r * 3 + c] = src[r][c];
  };
  auto read_fm = [](const float src[3][4], float dst[9]) {
    for (int r = 0; r < 3; ++r)
      for (int c = 0; c < 3; ++c) dst[r * 3 + c] = src[r][c];
  };
  auto any9 = [](const float m[9]) {
    float s = 0.0f;
    for (int i = 0; i < 9; ++i) s += std::fabs(m[i]);
    return s > 1e-4f;
  };
  read_cm(lr_color[0].colormatrix, out.color_matrix1);
  read_cc(lr_color[0].calibration, out.calibration1);
  read_fm(lr_color[0].forwardmatrix, out.forward_matrix1);
  out.illuminant1 = int32_t(lr_color[0].illuminant);
  read_cm(lr_color[1].colormatrix, out.color_matrix2);
  out.has_dual = any9(out.color_matrix2);
  if (out.has_dual) {
    read_cc(lr_color[1].calibration, out.calibration2);
    read_fm(lr_color[1].forwardmatrix, out.forward_matrix2);
    out.illuminant2 = int32_t(lr_color[1].illuminant);
  } else {
    for (int i = 0; i < 9; ++i) {
      out.color_matrix2[i] = out.color_matrix1[i];
      out.calibration2[i] = out.calibration1[i];
      out.forward_matrix2[i] = out.forward_matrix1[i];
    }
    out.illuminant2 = out.illuminant1;
  }
  out.has_forward = any9(out.forward_matrix1);
  out.has_forward_dual = out.has_forward && any9(out.forward_matrix2);
  out.has_calibration = any9(out.calibration1);
  if (!out.has_calibration) {
    const float eye[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
    for (int i = 0; i < 9; ++i) {
      out.calibration1[i] = eye[i];
      out.calibration2[i] = eye[i];
    }
  }
  out.cct1 = dng_illuminant_cct(out.illuminant1);
  out.cct2 = dng_illuminant_cct(out.illuminant2);
  if (lr_levels) {
    if (lr_levels->asshotneutral[0] > 0.0f && lr_levels->asshotneutral[1] > 0.0f &&
        lr_levels->asshotneutral[2] > 0.0f) {
      for (int i = 0; i < 3; ++i) out.as_shot_neutral[i] = lr_levels->asshotneutral[i];
      out.has_as_shot_neutral = true;
    }
    if (lr_levels->analogbalance[0] > 0.0f && lr_levels->analogbalance[1] > 0.0f &&
        lr_levels->analogbalance[2] > 0.0f) {
      for (int i = 0; i < 3; ++i) out.analog_balance[i] = lr_levels->analogbalance[i];
    }
    if (lr_levels->baseline_exposure > -100.0f && lr_levels->baseline_exposure < 100.0f) {
      out.baseline_exposure = lr_levels->baseline_exposure;
      out.has_baseline_exposure = true;
    }
  }
  out.valid = true;
  out.from_tiff = false;
  return true;
}

// WHY: LibRaw reports a short read by printing "<file>: Unexpected end of file" from its
// WHY: data callback. An in-memory container has no file name, so LibRaw would print
// WHY: "unknown file: ..." where the on-disk decode of the very same bytes prints the path:
// WHY: the prefetched batch's stderr would then differ from the same batch without
// WHY: read-ahead. This handler prints the on-disk text, once per error, byte for byte.
static void raw_data_error_naming_path(void* data, const char* file, const INT64 offset) {
  (void)file;
  const char* name = data ? static_cast<const char*>(data) : "unknown file";
  if (offset < 0) {
    std::fprintf(stderr, "%s: Unexpected end of file\n", name);
  } else {
    std::fprintf(stderr, "%s: data corrupted at %lld\n", name, static_cast<long long>(offset));
  }
}

static bool load_raw_with_libraw(id<MTLDevice> device, const std::string& path,
                                 const void* container_bytes, size_t container_size,
                                 const TiffHeaderScan& scan, LoadedRaw& out,
                                 double t0, std::string& err) {
  out = LoadedRaw{};
  // Heap-allocate LibRaw: sizeof(LibRaw) > 512 KB exceeds macOS GCD worker thread stack!
  auto lr_ptr = std::make_unique<LibRaw>();
  LibRaw& lr = *lr_ptr;
  // WHY: a frame decoded from read-ahead bytes must stream the identical diagnostics as the
  // WHY: on-disk decode of that container, so the memory attempt names the same path LibRaw
  // WHY: prints for a file decode instead of its "unknown file" placeholder.
  if (container_bytes) {
    lr.set_dataerror_handler(&raw_data_error_naming_path, const_cast<char*>(path.c_str()));
  }
  // WHY: both entry points identify and unpack the identical container bytes, so a
  // WHY: frame streamed from a batch read-ahead buffer decodes to the same sensor plane.
  int rc = container_bytes ? lr.open_buffer(container_bytes, container_size)
                           : lr.open_file(path.c_str());
  if (rc != LIBRAW_SUCCESS) {
    err = std::string(container_bytes ? "open_buffer failed: " : "open_file failed: ") +
          libraw_strerror(rc);
    return false;
  }
  rc = lr.unpack();
  if (rc != LIBRAW_SUCCESS) {
    err = std::string("unpack failed: ") + libraw_strerror(rc);
    return false;
  }

  const auto& sz = lr.imgdata.sizes;
  const auto& col = lr.imgdata.color;
  const auto& ip = lr.imgdata.idata;
  const auto& oth = lr.imgdata.other;

  // X-Trans (ip.filters == 9) is unpacked into the same zero-copy uint16 CFA
  // buffer as Bayer and demosaiced natively on the Metal GPU
  // (kernel `xtrans_demosaic_f4`). LibRaw's CPU interpolator is never called,
  // so no CPU pixel-pipe island exists and orientation stays untouched here:
  // it is applied exactly once, later, by the Metal flip/crop stage.
  const bool is_xtrans = (ip.filters == 9);

  const uint16_t* raw_img = lr.imgdata.rawdata.raw_image;
  if (!raw_img) {
    err = is_xtrans ? "file does not contain X-Trans 16-bit CFA data"
                    : "file does not contain Bayer 16-bit CFA data";
    return false;
  }

  out.info.is_rgb_input = false;
  out.info.is_xtrans = is_xtrans;
  if (is_xtrans) {
    // `xtrans_demosaic_f4` indexes the 6x6 pattern by raw sensor coordinates
    // `(sy % 6, sx % 6)` where `sx = ox + crop_left`, `sy = oy + crop_top`.
    // Prefer LibRaw's `xtrans_abs` (already in raw sensor coordinates); if
    // unpopulated (e.g. synthetic DNG), shift `ip.xtrans` (cropped coordinates)
    // back by `(-top_margin, -left_margin) mod 6`.
    bool has_abs = false;
    for (int y = 0; y < 6 && !has_abs; ++y)
      for (int x = 0; x < 6; ++x)
        if (ip.xtrans_abs[y][x] != 0) { has_abs = true; break; }
    for (int y = 0; y < 6; ++y) {
      for (int x = 0; x < 6; ++x) {
        const int t = has_abs
            ? int(ip.xtrans_abs[y][x])
            : int(ip.xtrans[(y - int(sz.top_margin % 6u) + 6) % 6]
                           [(x - int(sz.left_margin % 6u) + 6) % 6]);
        out.info.xtrans[y][x] = uint8_t((t >= 0 && t <= 2) ? t : 1);
      }
    }
  }
  out.info.raw_width = sz.raw_width;
  out.info.raw_height = sz.raw_height;
  out.info.crop_left = sz.left_margin;
  out.info.crop_top = sz.top_margin;
  out.info.width = sz.width;
  out.info.height = sz.height;
  out.info.rawprepare_width = sz.width;
  out.info.rawprepare_height = sz.height;
  out.info.exif_width = (sz.iwidth > 0) ? sz.iwidth : sz.width;
  out.info.exif_height = (sz.iheight > 0) ? sz.iheight : sz.height;
  out.info.flip = sz.flip;
  out.info.exif_orientation = libraw_flip_to_exif_orient(sz.flip);
  // X-Trans has no 2x2 Bayer tile; keep the neutral default so no downstream
  // consumer ever indexes the Bayer CFA LUT for a 6x6 sensor.
  if (!out.info.is_xtrans) out.info.cfa = detect_cfa(ip, sz.left_margin, sz.top_margin);
  out.info.make = ip.make;
  out.info.model = ip.model;
  out.info.lens_name = lr.imgdata.lens.Lens;
  out.info.focal_mm = oth.focal_len;
  out.info.iso = oth.iso_speed;
  out.info.shutter = oth.shutter;
  out.info.aperture = oth.aperture;

  // Populate missing EXIF/identity fields from our single-pass TIFF scan first;
  // invoke macOS ImageIO ONLY as a last-resort fallback when essential fields are
  // still missing or weak (avoiding ~300 ms RawCamera.bundle startup on normal RAWs).
  {
    out.info.capture_datetime = !scan.datetime.empty()
        ? scan.datetime
        : format_libraw_timestamp(oth.timestamp);
    if (out.info.iso <= 0.0f && scan.iso > 0.0f) out.info.iso = scan.iso;
    if (out.info.make.empty() && !scan.make.empty()) out.info.make = scan.make;
    if (out.info.lens_name.empty() && !scan.lens_model.empty()) out.info.lens_name = scan.lens_model;
    if (out.info.focal_mm <= 0.0f && scan.focal_length > 0.0f) out.info.focal_mm = scan.focal_length;
    if (out.info.shutter <= 0.0f && scan.exposure_time > 0.0f) out.info.shutter = scan.exposure_time;
    if (out.info.aperture <= 0.0f && scan.f_number > 0.0f) out.info.aperture = scan.f_number;

    auto merge_model = [&](const std::string& cand_make, const std::string& cand_model) {
      if (!cand_model.empty() && !model_is_weak(cand_model)) {
        out.info.model = cand_model;
      } else if (!cand_model.empty() || !cand_make.empty()) {
        const std::string mk = cand_make.empty() ? out.info.make : cand_make;
        const std::string md = cand_model.empty() ? out.info.model : cand_model;
        out.info.model = mk.empty() ? md : (md.empty() ? mk : mk + " " + md);
      }
    };

    if (model_is_weak(out.info.model)) {
      if (!scan.unique_model.empty() && !model_is_weak(scan.unique_model)) {
        out.info.model = scan.unique_model;
      } else {
        merge_model(scan.make, scan.model);
      }
    }

    const bool need_imageio =
        out.info.make.empty() ||
        model_is_weak(out.info.model) ||
        out.info.iso <= 0.0f ||
        (!scan.is_tiff && out.info.capture_datetime.empty());
    if (need_imageio) {
      const ImageIoMeta meta = probe_imageio_metadata(path);
      if (out.info.capture_datetime.empty() && !meta.datetime.empty()) {
        out.info.capture_datetime = meta.datetime;
      }
      if (out.info.iso <= 0.0f && meta.iso > 0.0f) out.info.iso = meta.iso;
      if (out.info.make.empty() && !meta.make.empty()) out.info.make = meta.make;
      if (model_is_weak(out.info.model)) {
        merge_model(meta.make, meta.model);
      }
    }
  }

  // v0.7.1 Real Embedded RAW/DNG Optical Profile Extraction (zero guessing, zero lensfun!)
  // Uses single-pass scan results (DNG OpcodeLists / Adobe SR2 / Sony SubIFD / MakerNote).
  // When no verified embedded optical polynomial exists, k1=k2=vig=0 (NEVER invent distortion from focal length!).
  {
    out.info.has_auto_lens = true;
    out.info.has_verified_optical_profile = false;
    out.info.auto_lens_source = "none_sharpness_only";
    out.info.auto_lens_k1 = 0.0f;
    out.info.auto_lens_k2 = 0.0f;
    out.info.auto_lens_tca_r = 1.0f;
    out.info.auto_lens_tca_b = 1.0f;
    out.info.auto_lens_vig = 0.0f;
    out.info.auto_lens_sharpness = 0.45f;
    apply_scan_optics(scan, out.info);
  }

  // Black & white levels
  for (int i = 0; i < 4; ++i) {
    float bl = float(col.black) + float(col.cblack[i]);
    if (col.cblack[4] == 2 && col.cblack[5] == 2) {
      bl = float(col.black) + float(col.cblack[6 + i]);
    }
    out.info.black[i] = bl;
  }
  out.info.white = (col.maximum > 0) ? float(col.maximum) : 16383.0f;

  // Camera white balance multipliers normalized to G = 1.0
  float gmul = (col.cam_mul[1] > 1e-6f) ? col.cam_mul[1] : 1.0f;
  out.info.wb_mul[0] = (col.cam_mul[0] > 1e-6f) ? (col.cam_mul[0] / gmul) : 1.0f;
  out.info.wb_mul[1] = 1.0f;
  out.info.wb_mul[2] = (col.cam_mul[2] > 1e-6f) ? (col.cam_mul[2] / gmul) : 1.0f;
  out.info.wb_mul[3] = 1.0f;

  float cam_to_srgb[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
  float sum_abs = 0.0f;
  for (int r = 0; r < 3; ++r) {
    for (int c = 0; c < 3; ++c) {
      cam_to_srgb[r * 3 + c] = col.rgb_cam[r][c];
      sum_abs += std::fabs(col.rgb_cam[r][c]);
    }
  }
  if (sum_abs > 0.5f) {
    for (int r = 0; r < 3; ++r) {
      float rs = cam_to_srgb[r * 3 + 0] + cam_to_srgb[r * 3 + 1] + cam_to_srgb[r * 3 + 2];
      if (std::fabs(rs) > 1e-5f) {
        cam_to_srgb[r * 3 + 0] /= rs;
        cam_to_srgb[r * 3 + 1] /= rs;
        cam_to_srgb[r * 3 + 2] /= rs;
      }
    }
  } else {
    float eye[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
    std::memcpy(cam_to_srgb, eye, sizeof(eye));
  }
  std::memcpy(out.info.cam_to_srgb, cam_to_srgb, sizeof(cam_to_srgb));
  mat3_mul(kSrgbToRec2020, cam_to_srgb, out.info.cam_to_rec2020);

  // ---- DNG 1.4 dual-illuminant colour calibration -------------------------
  // LibRaw's `rgb_cam` is a single per-camera-model matrix: it cannot know that
  // two calibrations were shipped with two illuminants, so a warm (tungsten /
  // floodlight) frame gets the same matrix as a daylight frame and its skin
  // tones drift yellow-green. Rebuild camera -> Rec2020 from the file's own
  // calibration pair, interpolated for the illuminant this frame actually saw,
  // adapted with Bradford D50 -> D65, and folded through 2^BaselineExposure so
  // the DNG reference exposure is honoured in scene-linear FP32 (it applies
  // whether or not an `exposure` op exists, and identically with/without
  // fusion because it is baked into the ColorIn stage matrix).
  if (fill_dng_color_profile(scan, &col.dng_color[0], &col.dng_levels, out.info.dng) &&
      out.info.dng.valid) {
    DngColorProfile& prof = out.info.dng;
    float neutral[3];
    if (prof.has_as_shot_neutral) {
      neutral[0] = prof.as_shot_neutral[0];
      neutral[1] = prof.as_shot_neutral[1];
      neutral[2] = prof.as_shot_neutral[2];
    } else {
      neutral[0] = (out.info.wb_mul[0] > 1e-6f) ? 1.0f / out.info.wb_mul[0] : 1.0f;
      neutral[1] = 1.0f;
      neutral[2] = (out.info.wb_mul[2] > 1e-6f) ? 1.0f / out.info.wb_mul[2] : 1.0f;
    }
    float cct = 0.0f, tint = 0.0f, weight1 = 0.0f;
    if (dng_frame_solve(prof, neutral, cct, tint, weight1)) {
      prof.frame_cct = cct;
      prof.frame_tint = tint;
      prof.frame_weight1 = weight1;
    }
    float dng_matrix[9];
    if (dng_camera_to_rec2020(prof, neutral, dng_matrix)) {
      std::memcpy(out.info.cam_to_rec2020, dng_matrix, sizeof(dng_matrix));
    }
  } else {
    // Native non-DNG RAWs (e.g. Sony ILCE-7M5 ARW 6.0) do not embed DNG
    // ColorMatrix/ForwardMatrix/BaselineExposure tags: apply the built-in
    // dual-illuminant camera profile when no embedded DNG profile is present.
    apply_builtin_camera_profile(out.info.make, out.info.model, out.info);
  }

  const size_t nbytes = size_t(sz.raw_width) * sz.raw_height * sizeof(uint16_t);
  out.raw_buffer = adopt_libraw_raw_plane(device, lr_ptr, nbytes);
  if (!out.raw_buffer && !copy_libraw_raw_plane(device, raw_img, nbytes, out.raw_buffer)) {
    err = "Failed to allocate MTLStorageModeShared buffer for RAW";
    return false;
  }
  out.info.decoder_backend = "libraw";
  out.info.load_ms = now_ms() - t0;
  return true;
}

static bool load_raw_staged(id<MTLDevice> device,
                            const std::string& path,
                            const void* container_bytes,
                            size_t container_size,
                            LoadedRaw& out,
                            std::string& err) {
  const double t0 = now_ms();
  out = LoadedRaw{};
  err.clear();
  std::error_code ec;
  if (!std::filesystem::exists(path, ec)) {
    out.diag.status = RawDecodeStatus::FileNotFound;
    out.diag.backend = RawBackend::None;
    out.diag.code = raw_decode_status_name(out.diag.status);
    out.diag.detail = "no such file: " + path;
    err = out.diag.message();
    return false;
  }

  // Genuine RGB containers are decoded by ImageIO only. A RAW file is never
  // "recovered" through the ImageIO RGB path (that would silently export an
  // 8-bit preview as a graded scene-linear RAW).
  if (is_rgb_container_ext(path)) {
    const bool ok = load_rgb_image_imageio(device, path, out, t0, err);
    out.diag.backend_attempts.push_back(std::string("imageio-rgb: ") + (ok ? "ok" : err));
    if (ok) {
      out.diag.status = RawDecodeStatus::Ok;
      out.diag.backend = RawBackend::ImageIoRgb;
      out.diag.code = raw_decode_status_name(out.diag.status);
      out.diag.make = out.info.make;
      out.diag.model = out.info.model;
      out.info.decoder_backend = "imageio-rgb";
      return true;
    }
    out.diag.status = RawDecodeStatus::DecodeFailed;
    out.diag.backend = RawBackend::None;
    out.diag.code = raw_decode_status_name(out.diag.status);
    out.diag.detail = err;
    err = out.diag.message();
    return false;
  }

  // Single-pass TIFF header scan ONCE up front (extracts EXIF, optics,
  // DNG 1.4 color tags, and diagnostic compression without redundant opens).
  TiffHeaderScan scan;
  tiff_scan_header(path, scan, /*want_dng_color=*/true, /*want_optics=*/true);

  // Backend 1: LibRaw (zero-copy uint16 CFA, X-Trans aware).
  std::string libraw_err;
  if (load_raw_with_libraw(device, path, container_bytes, container_size, scan, out, t0,
                           libraw_err)) {
    out.diag.status = RawDecodeStatus::Ok;
    out.diag.backend = RawBackend::LibRaw;
    out.diag.code = raw_decode_status_name(out.diag.status);
    out.diag.make = out.info.make;
    out.diag.model = out.info.model;
    out.diag.compression = scan.compression;
    out.diag.backend_attempts.push_back("libraw: ok");
    return true;
  }
  std::vector<std::string> attempts;
  attempts.push_back(std::string("libraw: ") + libraw_err);

  // Metadata-aware diagnosis: reuse single-pass TIFF scan; wake ImageIO only if missing.
  std::string make = scan.make;
  std::string model = scan.model;
  if (make.empty() || model.empty()) {
    const ImageIoMeta meta = probe_imageio_metadata(path);
    if (make.empty()) make = meta.make;
    if (model.empty()) model = meta.model;
  }
  const int64_t compression = scan.compression;
  out = LoadedRaw{};

  // Backend 2: Apple CoreImage CIRAWFilter.
  std::string ciraw_err;
  if (load_raw_with_ciraw(device, path, scan, out, t0, ciraw_err)) {
    out.diag.status = RawDecodeStatus::Ok;
    out.diag.backend = RawBackend::CoreImageRaw;
    out.diag.code = raw_decode_status_name(out.diag.status);
    out.diag.make = out.info.make.empty() ? make : out.info.make;
    out.diag.model = out.info.model.empty() ? model : out.info.model;
    out.diag.compression = compression;
    out.diag.backend_attempts = attempts;
    out.diag.backend_attempts.push_back("ciraw: ok");
    return true;
  }
  attempts.push_back(std::string("ciraw: ") + ciraw_err);
  out = LoadedRaw{};

  const bool unsupported_compression =
      compression > 1 || libraw_err.find("Unsupported") != std::string::npos ||
      libraw_err.find("unsupported") != std::string::npos;
  out.diag.status = unsupported_compression ? RawDecodeStatus::UnsupportedRawCompression
                                            : RawDecodeStatus::DecodeFailed;
  out.diag.backend = RawBackend::None;
  out.diag.code = raw_decode_status_name(out.diag.status);
  out.diag.make = make;
  out.diag.model = model;
  out.diag.compression = compression;
  out.diag.backend_attempts = attempts;

  std::string ident = make;
  if (!model.empty()) ident += ident.empty() ? model : (" " + model);
  if (ident.empty()) ident = "unknown camera";
  std::string detail = ident;
  if (compression > 0) detail += " (compression " + std::to_string(compression) + ")";
  detail += "; ";
  for (size_t i = 0; i < attempts.size(); ++i) {
    if (i) detail += "; ";
    detail += attempts[i];
  }
  out.diag.detail = detail;
  err = out.diag.message();
  return false;
}

bool load_raw_zero_copy(id<MTLDevice> device,
                        const std::string& path,
                        LoadedRaw& out,
                        std::string& err) {
  return load_raw_staged(device, path, nullptr, 0, out, err);
}

bool load_raw_zero_copy_from_memory(id<MTLDevice> device,
                                    const std::string& path,
                                    const void* bytes,
                                    size_t size,
                                    LoadedRaw& out,
                                    std::string& err) {
  if (!bytes || size == 0) return load_raw_zero_copy(device, path, out, err);
  if (load_raw_staged(device, path, bytes, size, out, err)) return true;
  // WHY: a container LibRaw will not stream from RAM must never weaken the ladder's
  // WHY: typed diagnostics, so the RAM attempt failing re-runs the identical on-disk
  // WHY: ladder: the caller gets the same failure text a cold file decode would give.
  return load_raw_staged(device, path, nullptr, 0, out, err);
}

bool probe_raster_mask_dims(const std::string& path,
                            uint32_t& out_w,
                            uint32_t& out_h,
                            std::string& err) {
  out_w = out_h = 0;
  FILE* fp = std::fopen(path.c_str(), "rb");
  if (!fp) {
    err = "Raster mask file not found: " + path;
    return false;
  }
  char hdr[2] = {};
  size_t nr = std::fread(hdr, 1, 2, fp);
  if (nr == 2 && hdr[0] == 'P' && (hdr[1] == 'f' || hdr[1] == 'F')) {
    std::rewind(fp);
    bool is_rgb = false;
    float scale = -1.0f;
    bool ok = parse_pfm_header(fp, out_w, out_h, is_rgb, scale);
    std::fclose(fp);
    if (!ok) err = "Invalid PFM raster mask header: " + path;
    return ok;
  }
  std::fclose(fp);

  @autoreleasepool {
    NSURL* url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:path.c_str()]];
    CGImageSourceRef src = CGImageSourceCreateWithURL((__bridge CFURLRef)url, nullptr);
    if (!src) {
      err = "Cannot open raster mask image: " + path;
      return false;
    }
    CFDictionaryRef props = CGImageSourceCopyPropertiesAtIndex(src, 0, nullptr);
    CFRelease(src);
    if (!props) {
      err = "Cannot read raster mask dimensions: " + path;
      return false;
    }
    int32_t w = 0, h = 0;
    CFNumberRef wn = (CFNumberRef)CFDictionaryGetValue(props, kCGImagePropertyPixelWidth);
    CFNumberRef hn = (CFNumberRef)CFDictionaryGetValue(props, kCGImagePropertyPixelHeight);
    if (wn) CFNumberGetValue(wn, kCFNumberSInt32Type, &w);
    if (hn) CFNumberGetValue(hn, kCFNumberSInt32Type, &h);
    CFRelease(props);
    if (w <= 0 || h <= 0) {
      err = "Invalid raster mask dimensions in: " + path;
      return false;
    }
    out_w = uint32_t(w);
    out_h = uint32_t(h);
    return true;
  }
}

bool load_raster_mask_zero_copy(id<MTLDevice> device,
                                const std::string& path,
                                uint32_t expected_w,
                                uint32_t expected_h,
                                id<MTLBuffer> __strong& out_buf,
                                uint32_t& out_w,
                                uint32_t& out_h,
                                std::string& err) {
  out_buf = nil;
  if (!probe_raster_mask_dims(path, out_w, out_h, err)) return false;
  if (expected_w > 0 && expected_h > 0 && (out_w != expected_w || out_h != expected_h)) {
    err = "Raster mask dimensions (" + std::to_string(out_w) + "x" + std::to_string(out_h) +
          ") do not match sensor/rawprepare dimensions (" +
          std::to_string(expected_w) + "x" + std::to_string(expected_h) + "): " + path;
    return false;
  }

  // Check PFM fast path
  FILE* fp = std::fopen(path.c_str(), "rb");
  if (fp) {
    char hdr[2] = {};
    if (std::fread(hdr, 1, 2, fp) == 2 && hdr[0] == 'P' && (hdr[1] == 'f' || hdr[1] == 'F')) {
      std::rewind(fp);
      bool is_rgb = false;
      float scale = -1.0f;
      if (parse_pfm_header(fp, out_w, out_h, is_rgb, scale)) {
        const size_t chans = is_rgb ? 3 : 1;
        std::vector<float> raw(size_t(out_w) * out_h * chans);
        size_t got = std::fread(raw.data(), sizeof(float), raw.size(), fp);
        std::fclose(fp);
        if (got != raw.size()) {
          err = "Truncated PFM raster mask: " + path;
          return false;
        }
        out_buf = [device newBufferWithLength:size_t(out_w) * out_h * sizeof(float)
                                      options:MTLResourceStorageModeShared];
        float* dst = static_cast<float*>(out_buf.contents);
        // PFM rows are bottom-to-top
        for (uint32_t y = 0; y < out_h; ++y) {
          uint32_t sy = out_h - 1 - y;
          for (uint32_t x = 0; x < out_w; ++x) {
            float v = raw[(size_t(sy) * out_w + x) * chans];
            dst[size_t(y) * out_w + x] = std::clamp(v, 0.0f, 1.0f);
          }
        }
        return true;
      }
    }
    std::fclose(fp);
  }

  // PNG / TIFF 16-bit grayscale via ImageIO
  @autoreleasepool {
    NSURL* url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:path.c_str()]];
    CGImageSourceRef src = CGImageSourceCreateWithURL((__bridge CFURLRef)url, nullptr);
    if (!src) {
      err = "Cannot open raster mask: " + path;
      return false;
    }
    CGImageRef img = CGImageSourceCreateImageAtIndex(src, 0, nullptr);
    CFRelease(src);
    if (!img) {
      err = "Cannot decode raster mask: " + path;
      return false;
    }
    std::vector<uint16_t> g16(size_t(out_w) * out_h);
    CGColorSpaceRef cs = CGColorSpaceCreateDeviceGray();
    CGBitmapInfo bi = CGBitmapInfo(uint32_t(kCGImageAlphaNone) | uint32_t(kCGBitmapByteOrder16Little));
    CGContextRef ctx = CGBitmapContextCreate(g16.data(), out_w, out_h, 16, size_t(out_w) * 2, cs, bi);
    CGColorSpaceRelease(cs);
    if (!ctx) {
      CGImageRelease(img);
      err = "CGBitmapContextCreate(Gray16) failed";
      return false;
    }
    CGContextDrawImage(ctx, CGRectMake(0, 0, out_w, out_h), img);
    CGContextRelease(ctx);
    CGImageRelease(img);

    out_buf = [device newBufferWithLength:size_t(out_w) * out_h * sizeof(float)
                                  options:MTLResourceStorageModeShared];
    float* dst = static_cast<float*>(out_buf.contents);
    const float inv65535 = 1.0f / 65535.0f;
    for (size_t i = 0; i < size_t(out_w) * out_h; ++i) {
      dst[i] = float(g16[i]) * inv65535;
    }
    return true;
  }
}

bool extract_embedded_preview(const std::string& path,
                              uint32_t max_dim,
                              PreviewThumb& out) {
  const double t0 = now_ms();
  @autoreleasepool {
    NSURL* url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:path.c_str()]];
    CGImageSourceRef src = CGImageSourceCreateWithURL((__bridge CFURLRef)url, nullptr);
    if (!src) return false;
    NSDictionary* opts = @{
      (id)kCGImageSourceCreateThumbnailFromImageIfAbsent : @YES,
      (id)kCGImageSourceCreateThumbnailWithTransform : @YES,
      (id)kCGImageSourceThumbnailMaxPixelSize : @(max_dim),
    };
    CGImageRef img = CGImageSourceCreateThumbnailAtIndex(src, 0, (__bridge CFDictionaryRef)opts);
    CFRelease(src);
    if (!img) return false;

    const uint32_t w = uint32_t(CGImageGetWidth(img));
    const uint32_t h = uint32_t(CGImageGetHeight(img));
    out.width = w;
    out.height = h;
    out.rgba.resize(size_t(w) * h * 4);

    CGColorSpaceRef cs = CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
    CGContextRef ctx = CGBitmapContextCreate(
        out.rgba.data(), w, h, 8, w * 4, cs,
        uint32_t(kCGImageAlphaPremultipliedLast) | uint32_t(kCGBitmapByteOrder32Big));
    CGContextDrawImage(ctx, CGRectMake(0, 0, w, h), img);
    CGContextRelease(ctx);
    CGColorSpaceRelease(cs);
    CGImageRelease(img);
    out.used_media_engine = true;
    out.ms = now_ms() - t0;
    return true;
  }
}

const char* raw_decode_status_name(RawDecodeStatus s) {
  switch (s) {
    case RawDecodeStatus::Ok: return "OK";
    case RawDecodeStatus::FileNotFound: return "FILE_NOT_FOUND";
    case RawDecodeStatus::UnsupportedRawCompression: return "UNSUPPORTED_RAW_COMPRESSION";
    case RawDecodeStatus::DecodeFailed: return "DECODE_FAILED";
  }
  return "DECODE_FAILED";
}

std::string diagnose_raw_file(const std::string& path) {
  TiffHeaderScan scan;
  tiff_scan_header(path, scan, /*want_dng_color=*/false, /*want_optics=*/false);
  std::string make = scan.make;
  std::string model = scan.model;
  if (make.empty() || model.empty()) {
    const ImageIoMeta meta = probe_imageio_metadata(path);
    if (make.empty()) make = meta.make;
    if (model.empty()) model = meta.model;
  }
  if (!scan.any_diag && make.empty() && model.empty()) return {};

  std::string ident = make;
  if (!model.empty()) ident += ident.empty() ? model : (" " + model);
  if (ident.empty()) ident = "unknown camera";

  // A RAW compression tag (>1) means the container is real but no decoder we
  // ship understands it. Anything else is a plain decode failure.
  std::string out = (scan.compression > 1) ? "UNSUPPORTED_RAW_COMPRESSION" : "DECODE_FAILED";
  out += ": ";
  out += ident;
  if (scan.compression > 0) out += " (compression " + std::to_string(scan.compression) + ")";
  return out;
}

}  // namespace bt
