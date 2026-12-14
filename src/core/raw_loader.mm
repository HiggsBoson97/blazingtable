#import "core/raw_loader.h"
#include "core/camera_profiles.h"
#import <CoreGraphics/CoreGraphics.h>
#import <CoreImage/CoreImage.h>
#import <Foundation/Foundation.h>
#import <ImageIO/ImageIO.h>
#include <libraw/libraw.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <cstdio>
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

static double now_ms() {
  using clk = std::chrono::steady_clock;
  return std::chrono::duration<double, std::milli>(clk::now().time_since_epoch()).count();
}

static std::string typed_failure(const DecodeDiagnostic& d) { return d.message(); }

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

// Minimal TIFF/EXIF reader for tags LibRaw + ImageIO both miss on sparse mobile
// DNGs (notably 0x8827 PhotographicSensitivity / ISOSpeedRatings).
static bool file_read_at(FILE* fp, uint64_t off, void* dst, size_t n) {
  return std::fseek(fp, long(off), SEEK_SET) == 0 && std::fread(dst, 1, n, fp) == n;
}

static bool tiff_rd16(FILE* fp, uint64_t off, bool le, uint16_t& v) {
  uint8_t b[2];
  if (!file_read_at(fp, off, b, 2)) return false;
  v = le ? uint16_t(b[0] | (b[1] << 8)) : uint16_t((b[0] << 8) | b[1]);
  return true;
}

static bool tiff_rd32(FILE* fp, uint64_t off, bool le, uint32_t& v) {
  uint8_t b[4];
  if (!file_read_at(fp, off, b, 4)) return false;
  v = le ? (uint32_t(b[0]) | (uint32_t(b[1]) << 8) | (uint32_t(b[2]) << 16) | (uint32_t(b[3]) << 24))
        : (uint32_t(b[0]) << 24) | (uint32_t(b[1]) << 16) | (uint32_t(b[2]) << 8) | uint32_t(b[3]);
  return true;
}

// Walks IFD0 and the Exif SubIFD looking for SHORT/LONG tag 0x8827.
static float probe_tiff_exif_iso(const std::string& path) {
  FILE* fp = std::fopen(path.c_str(), "rb");
  if (!fp) return 0.0f;
  uint8_t hdr[8];
  float iso = 0.0f;
  if (file_read_at(fp, 0, hdr, 8) && (hdr[0] == 'I' || hdr[0] == 'M')) {
    const bool le = (hdr[0] == 'I');
    uint32_t ifd0 = 0;
    if (tiff_rd32(fp, 4, le, ifd0)) {
      uint32_t exif_ifd = 0;
      uint16_t n = 0;
      if (ifd0 < (1u << 30) && tiff_rd16(fp, ifd0, le, n) && n < 4096) {
        for (uint16_t i = 0; i < n && !iso; ++i) {
          const uint64_t e = uint64_t(ifd0) + 2 + uint64_t(i) * 12;
          uint16_t tag = 0, type = 0;
          uint32_t count = 0;
          if (!tiff_rd16(fp, e, le, tag) || !tiff_rd16(fp, e + 2, le, type) ||
              !tiff_rd32(fp, e + 4, le, count)) continue;
          if (tag == 0x8827 && count >= 1) {
            if (type == 3) {
              uint16_t v = 0;
              if (tiff_rd16(fp, e + 8, le, v)) iso = float(v);
            } else if (type == 4) {
              uint32_t v = 0;
              if (tiff_rd32(fp, e + 8, le, v)) iso = float(v);
            }
          } else if (tag == 0x8769 && type == 4) {
            tiff_rd32(fp, e + 8, le, exif_ifd);
          }
        }
      }
      if (exif_ifd && !iso && exif_ifd < (1u << 30) && tiff_rd16(fp, exif_ifd, le, n) && n < 4096) {
        for (uint16_t i = 0; i < n; ++i) {
          const uint64_t e = uint64_t(exif_ifd) + 2 + uint64_t(i) * 12;
          uint16_t tag = 0, type = 0;
          uint32_t count = 0;
          if (!tiff_rd16(fp, e, le, tag) || !tiff_rd16(fp, e + 2, le, type) ||
              !tiff_rd32(fp, e + 4, le, count)) continue;
          if (tag != 0x8827 || count < 1) continue;
          if (type == 3) {
            uint16_t v = 0;
            if (tiff_rd16(fp, e + 8, le, v)) iso = float(v);
          } else if (type == 4) {
            uint32_t v = 0;
            if (tiff_rd32(fp, e + 8, le, v)) iso = float(v);
          }
          if (iso > 0.0f) break;
        }
      }
    }
  }
  std::fclose(fp);
  return iso;
}


// TIFF/ARW IFD walk used only for *diagnostics*: when every decoder refuses a
// file we still report the real camera Make/Model and the compression tag
// instead of "unsupported file format".
struct TiffTags {
  std::string make;
  std::string model;
  int64_t compression = -1;
  uint64_t compression_pixels = 0;  // pixel count of the IFD that owns `compression`
  bool any = false;
};

static std::string tiff_read_ascii(FILE* fp, uint64_t off, uint32_t count) {
  if (count == 0 || count > 512) return {};
  std::string s(count, '\0');
  if (!file_read_at(fp, off, s.data(), count)) return {};
  while (!s.empty() && (s.back() == '\0' || s.back() == ' ' || s.back() == '\n')) s.pop_back();
  return s;
}

static void tiff_scan_ifd(FILE* fp, uint64_t ifd, bool le, int depth, TiffTags& out) {
  if (depth > 3 || ifd < 8 || ifd >= (1ull << 30)) return;
  uint16_t n = 0;
  if (!tiff_rd16(fp, ifd, le, n) || n == 0 || n > 4096) return;
  std::vector<uint64_t> sub_ifds;
  uint64_t exif_ifd = 0;
  // Per-IFD aggregation: ImageWidth/ImageLength/Compression may appear in any
  // order, so the IFD's own compression is only promoted once every entry has
  // been read.
  int64_t ifd_compression = -1;
  uint64_t ifd_w = 0, ifd_h = 0;
  for (uint16_t i = 0; i < n; ++i) {
    const uint64_t e = ifd + 2 + uint64_t(i) * 12;
    uint16_t tag = 0, type = 0;
    uint32_t count = 0;
    if (!tiff_rd16(fp, e, le, tag) || !tiff_rd16(fp, e + 2, le, type) ||
        !tiff_rd32(fp, e + 4, le, count)) continue;
    if (tag == 0x010F || tag == 0x0110) {
      std::string v;
      if (count > 4) {
        uint32_t off = 0;
        if (tiff_rd32(fp, e + 8, le, off)) v = tiff_read_ascii(fp, off, count);
      } else if (count > 0) {
        v = tiff_read_ascii(fp, e + 8, count);
      }
      if (tag == 0x010F && out.make.empty()) out.make = v;
      if (tag == 0x0110 && out.model.empty()) out.model = v;
      out.any = out.any || !v.empty();
    } else if (tag == 0x0100 || tag == 0x0101) {
      if (count < 1) continue;
      uint64_t v = 0;
      if (type == 3) { uint16_t x = 0; if (tiff_rd16(fp, e + 8, le, x)) v = x; }
      else if (type == 4) { uint32_t x = 0; if (tiff_rd32(fp, e + 8, le, x)) v = x; }
      if (tag == 0x0100) ifd_w = v;
      else ifd_h = v;
    } else if (tag == 0x0103 && count >= 1) {
      int64_t v = -1;
      if (type == 3) { uint16_t x = 0; if (tiff_rd16(fp, e + 8, le, x)) v = x; }
      else if (type == 4) { uint32_t x = 0; if (tiff_rd32(fp, e + 8, le, x)) v = x; }
      if (v > 0) ifd_compression = v;
      out.any = out.any || v > 0;
    } else if (tag == 0x8769 && type == 4) {
      uint32_t v = 0;
      if (tiff_rd32(fp, e + 8, le, v)) exif_ifd = v;
    } else if (tag == 0x014A && (type == 3 || type == 4) && count >= 1) {
      // SubIFDs: an array of IFD offsets. Up to 4 bytes fit inline in the entry
      // (one LONG or two SHORTs); a longer array lives at the offset stored in
      // the value field. Count == 1 means the value IS the SubIFD offset, not a
      // pointer to a one-element array.
      const uint32_t elem = (type == 4) ? 4u : 2u;
      uint64_t base = e + 8;
      if (uint64_t(count) * elem > 4u) {
        uint32_t off = 0;
        if (!tiff_rd32(fp, e + 8, le, off) || off == 0) continue;
        base = off;
      }
      const uint32_t nsub = std::min<uint32_t>(count, 8);
      for (uint32_t k = 0; k < nsub; ++k) {
        uint32_t v = 0;
        if (elem == 4) {
          if (!tiff_rd32(fp, base + uint64_t(k) * 4, le, v)) continue;
        } else {
          uint16_t x = 0;
          if (!tiff_rd16(fp, base + uint64_t(k) * 2, le, x)) continue;
          v = x;
        }
        if (v >= 8) sub_ifds.push_back(v);
      }
    }
  }
  if (ifd_compression >= 1) {
    // Sony ARW (and many DNGs) carry a JPEG thumbnail in IFD0/IFD1 and the real
    // sensor data in a SubIFD. Reporting the thumbnail's compression (6) instead
    // of the RAW SubIFD's (e.g. 32766 = ARW Compressed 2) is a lie, so the
    // largest image in the file owns the diagnostic. Ties (both dimensions
    // unknown) prefer a RAW compression over a plain thumbnail code.
    const uint64_t pixels = (ifd_w > 0 && ifd_h > 0) ? ifd_w * ifd_h : 0;
    const bool better = out.compression < 0 || pixels > out.compression_pixels ||
                        (pixels == out.compression_pixels && ifd_compression > 1 &&
                         out.compression <= 1);
    if (better) {
      out.compression = ifd_compression;
      out.compression_pixels = pixels;
    }
  }
  if (exif_ifd) tiff_scan_ifd(fp, exif_ifd, le, depth + 1, out);
  for (uint64_t s : sub_ifds) tiff_scan_ifd(fp, s, le, depth + 1, out);
}

static TiffTags probe_tiff_tags(const std::string& path) {
  TiffTags tags;
  FILE* fp = std::fopen(path.c_str(), "rb");
  if (!fp) return tags;
  uint8_t hdr[8];
  if (file_read_at(fp, 0, hdr, 8) && (hdr[0] == 'I' || hdr[0] == 'M')) {
    const bool le = (hdr[0] == 'I');
    uint32_t ifd0 = 0;
    if (tiff_rd32(fp, 4, le, ifd0)) tiff_scan_ifd(fp, ifd0, le, 0, tags);
  }
  std::fclose(fp);
  return tags;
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

// =============================================================================
// Real Embedded RAW/DNG Optical Profile Parser (DNG OpcodeList3 + Sony MakerNote)
// Zero hardcoded focal-length distortion guesses!
// =============================================================================
static uint16_t rd_u16(const uint8_t* p, bool le) {
  return le ? uint16_t(p[0] | (uint16_t(p[1]) << 8)) : uint16_t((uint16_t(p[0]) << 8) | p[1]);
}
static uint32_t rd_u32(const uint8_t* p, bool le) {
  return le ? (uint32_t(p[0]) | (uint32_t(p[1]) << 8) | (uint32_t(p[2]) << 16) | (uint32_t(p[3]) << 24))
            : ((uint32_t(p[0]) << 24) | (uint32_t(p[1]) << 16) | (uint32_t(p[2]) << 8) | uint32_t(p[3]));
}
static float rd_be_f32(const uint8_t* p) {
  uint32_t u = (uint32_t(p[0]) << 24) | (uint32_t(p[1]) << 16) | (uint32_t(p[2]) << 8) | uint32_t(p[3]);
  float f = 0.0f;
  std::memcpy(&f, &u, sizeof(f));
  return f;
}
static double rd_be_f64(const uint8_t* p) {
  uint64_t u = (uint64_t(p[0]) << 56) | (uint64_t(p[1]) << 48) | (uint64_t(p[2]) << 40) | (uint64_t(p[3]) << 32) |
               (uint64_t(p[4]) << 24) | (uint64_t(p[5]) << 16) | (uint64_t(p[6]) << 8) | uint64_t(p[7]);
  double d = 0.0;
  std::memcpy(&d, &u, sizeof(d));
  return d;
}

struct ParsedOptics {
  bool has_dist = false;
  bool has_vig = false;
  bool has_tca = false;
  float k1 = 0.0f;
  float k2 = 0.0f;
  float tca_r = 1.0f;
  float tca_b = 1.0f;
  float vig = 0.0f;
};

static bool parse_dng_opcode_list(const uint8_t* data, size_t len, ParsedOptics& out) {
  if (len < 4) return false;
  uint32_t count = rd_u32(data, false);
  if (count == 0 || count > 64) return false;
  size_t pos = 4;
  bool found_any = false;

  for (uint32_t i = 0; i < count && pos + 16 <= len; ++i) {
    uint32_t opcode_id = rd_u32(data + pos, false);
    // uint32_t dng_ver = rd_u32(data + pos + 4, false);
    // uint32_t flags = rd_u32(data + pos + 8, false);
    uint32_t param_bytes = rd_u32(data + pos + 12, false);
    pos += 16;
    if (param_bytes > len - pos) break;

    if (opcode_id == 1u && param_bytes >= 4 + 48 + 16) {
      // DNG WarpRectilinear: uint32 num_planes, [6 doubles per plane], double cx, double cy
      uint32_t nplanes = rd_u32(data + pos, false);
      if (nplanes >= 1 && nplanes <= 4 && size_t(4) + size_t(nplanes) * 48 + 16 <= param_bytes) {
        double kr0[4] = {1, 1, 1, 1}, kr1[4] = {}, kr2[4] = {};
        for (uint32_t pl = 0; pl < nplanes; ++pl) {
          const uint8_t* pp = data + pos + 4 + pl * 48;
          kr0[pl] = rd_be_f64(pp + 0);
          kr1[pl] = rd_be_f64(pp + 8);
          kr2[pl] = rd_be_f64(pp + 16);
        }
        uint32_t gpl = (nplanes >= 3) ? 1u : 0u;
        if (std::isfinite(kr1[gpl]) && std::isfinite(kr2[gpl])) {
          // Adobe DNG Converter emits CA-only WarpRectilinear with green kr1=kr2=0.
          // Only mark geometric distortion present when the green (or mono) plane is non-zero.
          if (!out.has_dist && (std::fabs(kr1[gpl]) > 1e-6 || std::fabs(kr2[gpl]) > 1e-6)) {
            out.k1 = std::clamp(float(kr1[gpl]), -0.35f, 0.35f);
            out.k2 = std::clamp(float(kr2[gpl]), -0.35f, 0.35f);
            out.has_dist = true;
            found_any = true;
          }
          if (!out.has_tca && nplanes >= 3 && std::fabs(kr0[1]) > 1e-4 &&
              std::isfinite(kr0[0]) && std::isfinite(kr0[2])) {
            out.tca_r = std::clamp(float(kr0[0] / kr0[1]), 0.985f, 1.015f);
            out.tca_b = std::clamp(float(kr0[2] / kr0[1]), 0.985f, 1.015f);
            if (std::fabs(out.tca_r - 1.0f) > 1e-6f || std::fabs(out.tca_b - 1.0f) > 1e-6f) {
              out.has_tca = true;
              found_any = true;
            }
          }
        }
      }
    } else if (opcode_id == 3u && param_bytes >= 56) {
      // DNG FixVignetteRadial: 5 doubles k0..k4 + double cx, cy
      double k0 = rd_be_f64(data + pos + 0);
      if (!out.has_vig && std::isfinite(k0) && std::fabs(k0) > 1e-6) {
        out.vig = std::clamp(float(k0), -0.5f, 1.5f);
        out.has_vig = true;
        found_any = true;
      }
    } else if (opcode_id == 9u && param_bytes >= 76) {
      // DNG GainMap: fit radial falloff if uniform vignette grid is present
      uint32_t mv = rd_u32(data + pos + 32, false);
      uint32_t mh = rd_u32(data + pos + 36, false);
      uint32_t mp = rd_u32(data + pos + 72, false);
      if (!out.has_vig && mv >= 3 && mh >= 3 && mv <= 256 && mh <= 256 && mp >= 1 && mp <= 4) {
        const size_t nvals = size_t(mv) * size_t(mh) * size_t(mp);
        if (76u + nvals * 4u <= param_bytes) {
          const uint8_t* gp = data + pos + 76;
          auto sample_avg = [&](uint32_t iy, uint32_t ix) -> double {
            double s = 0.0;
            size_t base = (size_t(iy) * mh + ix) * mp;
            for (uint32_t p = 0; p < mp; ++p) s += double(rd_be_f32(gp + (base + p) * 4u));
            return s / double(mp);
          };
          const double g_center = sample_avg(mv / 2u, mh / 2u);
          if (std::isfinite(g_center) && g_center > 1e-4) {
            double s4 = 0.0, sy2 = 0.0;
            for (uint32_t iy = 0; iy < mv; ++iy) {
              const double v = (2.0 * double(iy) / double(mv - 1u)) - 1.0;
              for (uint32_t ix = 0; ix < mh; ++ix) {
                const double u = (2.0 * double(ix) / double(mh - 1u)) - 1.0;
                const double r2 = u * u + v * v;
                if (r2 < 0.05) continue;
                const double g = sample_avg(iy, ix);
                if (!std::isfinite(g)) continue;
                const double y = g / g_center - 1.0;
                s4 += r2 * r2;
                sy2 += y * r2;
              }
            }
            if (s4 > 1e-6) {
              const double vig_fit = sy2 / s4;
              if (std::isfinite(vig_fit) && vig_fit > 0.01 && vig_fit < 1.5) {
                out.vig = std::clamp(float(vig_fit), -0.5f, 1.5f);
                out.has_vig = true;
                found_any = true;
              }
            }
          }
        }
      }
    }
    pos += param_bytes;
  }
  return found_any;
}

static bool parse_sony_optics_tag(uint16_t tag, uint16_t type, uint32_t cnt, uint32_t val_off,
                                  int64_t off_bias, const uint8_t* buf, size_t fsize, bool le,
                                  ParsedOptics& out) {
  if ((type != 3 && type != 8) || cnt < 17 || cnt > 64) return false;
  const int64_t rel_off = int64_t(val_off) - off_bias;
  if (rel_off < 0 || uint64_t(rel_off) + uint64_t(cnt) * 2ULL > uint64_t(fsize)) return false;
  const size_t base_off = size_t(rel_off);
  auto rd_s16 = [&](uint32_t idx) -> int16_t {
    return int16_t(rd_u16(buf + base_off + idx * 2, le));
  };

  if ((tag == 0x7037u || tag == 0x7982u) && rd_s16(0) == 16 && cnt >= 17) {
    // Sony DistortionCorrParams (0x7037 / SR2SubIFD 0x7982): 16 radial knots r = (k+1)/16,
    // scale = 1 + v/32768. ashift_lens_warp_f4 evaluates (1 + k1*r2 + k2*r2^2) where
    // corner r2 = 2.0, so fit y = k1 * (2*r^2) for exact corner-matched radial scaling.
    double s4 = 0.0, sy2 = 0.0;
    for (int k = 0; k < 16; ++k) {
      const double r = double(k + 1) / 16.0;
      const double r2 = 2.0 * r * r;
      const double y = double(rd_s16(uint32_t(k + 1))) / 32768.0;
      s4 += r2 * r2;
      sy2 += y * r2;
    }
    if (s4 > 1e-6) {
      out.k1 = std::clamp(float(sy2 / s4), -0.35f, 0.35f);
      out.k2 = 0.0f;
      out.has_dist = true;
      return true;
    }
  } else if ((tag == 0x7032u || tag == 0x797du) && rd_s16(0) == 16 && cnt >= 17) {
    // Sony VignettingCorrParams (0x7032 / SR2SubIFD 0x797d): 16 radial knots, EV falloff
    // encoded in 1/16384 stops (gain(r) = 2^(v/16384)); fit (gain - 1) = vig_corr * (2*r^2).
    double s4 = 0.0, sy2 = 0.0;
    for (int k = 0; k < 16; ++k) {
      const double r = double(k + 1) / 16.0;
      const double r2 = 2.0 * r * r;
      const double g = std::exp2(double(rd_s16(uint32_t(k + 1))) / 16384.0) - 1.0;
      s4 += r2 * r2;
      sy2 += g * r2;
    }
    if (s4 > 1e-6) {
      out.vig = std::clamp(float(sy2 / s4), -0.5f, 1.5f);
      out.has_vig = true;
      return true;
    }
  } else if ((tag == 0x7035u || tag == 0x7980u) && rd_s16(0) == 32 && cnt >= 33) {
    // Sony ChromaticAberrationCorrParams (0x7035 / SR2SubIFD 0x7980): 16 R knots (1..16)
    // + 16 B knots (17..32), scaled by 2^21 (2097152.0).
    double sum_r = 0.0, sum_b = 0.0;
    for (int k = 0; k < 16; ++k) {
      sum_r += double(rd_s16(uint32_t(1 + k)));
      sum_b += double(rd_s16(uint32_t(17 + k)));
    }
    const double dr = (sum_r / 16.0) / 2097152.0;
    const double db = (sum_b / 16.0) / 2097152.0;
    out.tca_r = std::clamp(float(1.0 + dr), 0.985f, 1.015f);
    out.tca_b = std::clamp(float(1.0 + db), 0.985f, 1.015f);
    out.has_tca = true;
    return true;
  }
  return false;
}

static bool parse_sony_makernote_optics(const uint8_t* buf, size_t buf_len, size_t mn_off, size_t mn_len,
                                        int64_t off_bias, bool le, ParsedOptics& out) {
  if (mn_off + 12 > buf_len || mn_len < 12) return false;
  // Sony MakerNote starts either immediately with IFD count or after "SONY DSC \0\0\0" (12 bytes)
  size_t ifd_off = mn_off;
  if (mn_len >= 14 && std::memcmp(buf + mn_off, "SONY DSC", 8) == 0) ifd_off = mn_off + 12;
  if (ifd_off + 2 > buf_len) return false;
  uint16_t nent = rd_u16(buf + ifd_off, le);
  if (nent == 0 || nent > 512) return false;
  bool found = false;

  for (uint16_t i = 0; i < nent; ++i) {
    size_t eoff = ifd_off + 2 + size_t(i) * 12;
    if (eoff + 12 > buf_len) break;
    uint16_t tag = rd_u16(buf + eoff, le);
    uint16_t type = rd_u16(buf + eoff + 2, le);
    uint32_t cnt = rd_u32(buf + eoff + 4, le);
    uint32_t val_off = rd_u32(buf + eoff + 8, le);
    if (parse_sony_optics_tag(tag, type, cnt, val_off, off_bias, buf, buf_len, le, out)) {
      found = true;
    }
  }
  return found;
}

static void sony_decrypt_bytes(uint8_t* data, size_t byte_len, uint32_t key) {
  uint32_t pad[128] = {};
  uint64_t k = key;
  for (int p = 0; p < 4; ++p) {
    k = k * 48828125ULL + 1ULL;
    pad[p] = uint32_t(k);
  }
  pad[3] = (pad[3] << 1) | ((pad[0] ^ pad[2]) >> 31);
  for (int p = 4; p < 127; ++p) {
    pad[p] = ((pad[p - 4] ^ pad[p - 2]) << 1) | ((pad[p - 3] ^ pad[p - 1]) >> 31);
  }
  uint8_t pad_be[128][4] = {};
  for (int p = 0; p < 127; ++p) {
    const uint32_t v = pad[p];
    pad_be[p][0] = uint8_t((v >> 24) & 0xFFu);
    pad_be[p][1] = uint8_t((v >> 16) & 0xFFu);
    pad_be[p][2] = uint8_t((v >> 8) & 0xFFu);
    pad_be[p][3] = uint8_t(v & 0xFFu);
  }
  const size_t nwords = byte_len / 4u;
  int p = 127;
  for (size_t i = 0; i < nwords; ++i) {
    const int d = p & 127;
    const int a = (p + 1) & 127;
    const int b = (p + 65) & 127;
    for (int kbyte = 0; kbyte < 4; ++kbyte) {
      pad_be[d][kbyte] = pad_be[a][kbyte] ^ pad_be[b][kbyte];
      data[i * 4u + kbyte] ^= pad_be[d][kbyte];
    }
    ++p;
  }
}

static bool parse_dng_private_sony_optics(const uint8_t* blob, size_t len, ParsedOptics& out) {
  // Adobe DNGPrivateData (tag 50740) wraps original MakerNote ("MakN") and Sony SR2 ("SR2 ")
  // sub-blocks when converting Sony .ARW to .dng.
  if (len < 16 || std::memcmp(blob, "Adobe\0", 6) != 0) return false;
  size_t pos = 6;
  bool found = false;

  while (pos + 8 <= len) {
    const uint8_t* sig = blob + pos;
    uint32_t block_len = rd_u32(blob + pos + 4, false);
    pos += 8;
    if (block_len > len - pos) break;
    const uint8_t* blk = blob + pos;

    if (std::memcmp(sig, "SR2 ", 4) == 0 && block_len >= 12) {
      const bool le = (blk[0] == 'I' && blk[1] == 'I');
      const bool mm = (blk[0] == 'M' && blk[1] == 'M');
      if (le || mm) {
        const uint32_t orig_off = rd_u32(blk + 2, false);  // Always big-endian in Adobe header
        const uint16_t nent = rd_u16(blk + 6, le);
        if (nent > 0 && nent <= 512 && size_t(8) + size_t(nent) * 12 <= block_len) {
          uint32_t sub_off = 0, sub_len = 0, sub_key = 0;
          bool have_off = false, have_len = false, have_key = false;
          for (uint16_t i = 0; i < nent; ++i) {
            const size_t eo = 8u + size_t(i) * 12u;
            const uint16_t tag = rd_u16(blk + eo, le);
            const uint16_t type = rd_u16(blk + eo + 2, le);
            const uint32_t cnt = rd_u32(blk + eo + 4, le);
            const uint32_t val = rd_u32(blk + eo + 8, le);
            if (tag == 0x7200u) { sub_off = val; have_off = true; }
            else if (tag == 0x7201u) { sub_len = val; have_len = true; }
            else if (tag == 0x7221u) { sub_key = val; have_key = true; }
            else if ((tag == 0x7037u || tag == 0x7032u || tag == 0x7035u)) {
              const int64_t bias = int64_t(orig_off) - 6;
              if (parse_sony_optics_tag(tag, type, cnt, val, bias, blk, block_len, le, out)) {
                found = true;
              }
            }
          }
          if (have_off && have_len && sub_len >= 14u && sub_len <= 10u * 1024u * 1024u) {
            const int64_t rel = int64_t(sub_off) - int64_t(orig_off) + 6;
            const size_t avail = (rel >= 6 && uint64_t(rel) < uint64_t(block_len)) ? (size_t(block_len) - size_t(rel)) : 0u;
            const size_t dec_len = std::min<size_t>(size_t(sub_len), avail);
            if (dec_len >= 14u) {
              std::vector<uint8_t> dec(blk + rel, blk + rel + dec_len);
              if (have_key) {
                sony_decrypt_bytes(dec.data(), dec.size(), sub_key);
              }
              const uint16_t sn = rd_u16(dec.data(), le);
              if (sn > 0 && sn <= 512 && size_t(2) + size_t(sn) * 12 <= dec.size()) {
                for (uint16_t j = 0; j < sn; ++j) {
                  const size_t eo = 2u + size_t(j) * 12u;
                  const uint16_t tag = rd_u16(dec.data() + eo, le);
                  const uint16_t type = rd_u16(dec.data() + eo + 2, le);
                  const uint32_t cnt = rd_u32(dec.data() + eo + 4, le);
                  const uint32_t val = rd_u32(dec.data() + eo + 8, le);
                  if (tag == 0x797du || tag == 0x7980u || tag == 0x7982u ||
                      tag == 0x7032u || tag == 0x7035u || tag == 0x7037u) {
                    if (parse_sony_optics_tag(tag, type, cnt, val, int64_t(sub_off),
                                              dec.data(), dec.size(), le, out)) {
                      found = true;
                    }
                  }
                }
              }
            }
          }
        }
      }
    } else if (std::memcmp(sig, "MakN", 4) == 0 && block_len >= 18) {
      const bool le = (blk[0] == 'I' && blk[1] == 'I');
      const bool mm = (blk[0] == 'M' && blk[1] == 'M');
      if (le || mm) {
        const uint32_t orig_off = rd_u32(blk + 2, false);
        if (parse_sony_makernote_optics(blk + 6, block_len - 6, 0, block_len - 6,
                                        int64_t(orig_off), le, out)) {
          found = true;
        }
      }
    }

    pos += block_len;
    if ((pos & 1u) && pos < len) ++pos;
  }
  return found;
}

static bool extract_embedded_raw_optical_profile(const std::string& path, RawImageInfo& info) {
  FILE* fp = std::fopen(path.c_str(), "rb");
  if (!fp) return false;
  std::fseek(fp, 0, SEEK_END);
  long fsz = std::ftell(fp);
  if (fsz < 16) { std::fclose(fp); return false; }
  // Read up to 4 MB header/metadata window (TIFF IFDs, OpcodeLists, DNGPrivateData, and MakerNotes sit in metadata header;
  // for small/medium DNGs read the full file so trailing IFDs are also covered).
  const size_t read_len = (fsz <= 16 * 1024 * 1024) ? size_t(fsz) : size_t(4 * 1024 * 1024);
  std::vector<uint8_t> buf(read_len);
  std::fseek(fp, 0, SEEK_SET);
  size_t got = std::fread(buf.data(), 1, read_len, fp);
  std::fclose(fp);
  if (got < 16) return false;

  bool le = false;
  if (buf[0] == 'I' && buf[1] == 'I') le = true;
  else if (buf[0] == 'M' && buf[1] == 'M') le = false;
  else return false;
  uint16_t magic = rd_u16(buf.data() + 2, le);
  if (magic != 42 && magic != 0x4F52 && magic != 0x55) return false;  // Standard TIFF/DNG/ARW/ORF/RW2

  std::vector<uint32_t> ifd_queue;
  uint32_t ifd0 = rd_u32(buf.data() + 4, le);
  if (ifd0 >= 8 && ifd0 < got) ifd_queue.push_back(ifd0);

  uint32_t exif_ifd = 0;
  uint32_t dng_priv_off = 0, dng_priv_len = 0;
  struct BlobSpan { uint32_t off = 0, len = 0; };
  BlobSpan op_list1, op_list2, op_list3;

  ParsedOptics sony_subifd;
  bool found_sony_subifd = false;
  size_t visited = 0;
  while (visited < ifd_queue.size() && visited < 16) {
    uint32_t off = ifd_queue[visited++];
    if (size_t(off) + 2 > got) continue;
    uint16_t nent = rd_u16(buf.data() + off, le);
    if (nent == 0 || nent > 512) continue;
    for (uint16_t i = 0; i < nent; ++i) {
      size_t eoff = size_t(off) + 2 + size_t(i) * 12;
      if (eoff + 12 > got) break;
      uint16_t tag = rd_u16(buf.data() + eoff, le);
      uint16_t type = rd_u16(buf.data() + eoff + 2, le);
      uint32_t cnt = rd_u32(buf.data() + eoff + 4, le);
      uint32_t val = rd_u32(buf.data() + eoff + 8, le);
      if (tag == 51022u && cnt >= 4 && cnt <= got && size_t(val) <= got - cnt) {
        op_list3 = {val, cnt};
      } else if (tag == 51009u && cnt >= 4 && cnt <= got && size_t(val) <= got - cnt) {
        op_list2 = {val, cnt};
      } else if (tag == 51008u && cnt >= 4 && cnt <= got && size_t(val) <= got - cnt) {
        op_list1 = {val, cnt};
      } else if (tag == 50740u && cnt >= 16 && cnt <= got && size_t(val) <= got - cnt) {
        dng_priv_off = val;
        dng_priv_len = cnt;
      } else if (tag == 0x7037u || tag == 0x7032u || tag == 0x7035u) {
        // Native Sony ARW SubIFD embedded optical correction tables (unencrypted
        // DistortionCorrParams 0x7037, VignettingCorrParams 0x7032, CA 0x7035).
        if (parse_sony_optics_tag(tag, type, cnt, val, 0, buf.data(), got, le, sony_subifd)) {
          found_sony_subifd = true;
        }
      } else if (tag == 330u) {
        // SubIFDs
        if (cnt == 1 && val >= 8 && val < got) {
          ifd_queue.push_back(val);
        } else if (cnt > 1 && cnt <= 8 && size_t(cnt) * 4 <= got && size_t(val) <= got - size_t(cnt) * 4) {
          for (uint32_t s = 0; s < cnt; ++s) {
            uint32_t sub = rd_u32(buf.data() + val + s * 4, le);
            if (sub >= 8 && sub < got) ifd_queue.push_back(sub);
          }
        }
      } else if (tag == 0x8769u && val >= 8 && val < got) {
        exif_ifd = val;
      }
    }
  }

  auto commit_optics = [&](const ParsedOptics& opt, const char* src) {
    info.auto_lens_k1 = opt.k1;
    info.auto_lens_k2 = opt.k2;
    info.auto_lens_tca_r = opt.tca_r;
    info.auto_lens_tca_b = opt.tca_b;
    info.auto_lens_vig = opt.vig;
    info.has_verified_optical_profile = (opt.has_dist || opt.has_vig);
    info.auto_lens_source = info.has_verified_optical_profile ? src : "none_sharpness_only";
  };

  if (found_sony_subifd && (sony_subifd.has_dist || sony_subifd.has_vig)) {
    commit_optics(sony_subifd, "sony_arw_subifd");
    return true;
  }

  ParsedOptics dng_opt;
  const char* op_src = nullptr;
  if (op_list3.len && parse_dng_opcode_list(buf.data() + op_list3.off, op_list3.len, dng_opt)) {
    if (dng_opt.has_dist || dng_opt.has_vig) op_src = "dng_opcode_list3";
  }
  if (op_list2.len && (!dng_opt.has_dist || !dng_opt.has_vig)) {
    const bool had_dv = (dng_opt.has_dist || dng_opt.has_vig);
    if (parse_dng_opcode_list(buf.data() + op_list2.off, op_list2.len, dng_opt) && !had_dv &&
        (dng_opt.has_dist || dng_opt.has_vig)) {
      op_src = "dng_opcode_list2";
    }
  }
  if (op_list1.len && (!dng_opt.has_dist || !dng_opt.has_vig)) {
    const bool had_dv = (dng_opt.has_dist || dng_opt.has_vig);
    if (parse_dng_opcode_list(buf.data() + op_list1.off, op_list1.len, dng_opt) && !had_dv &&
        (dng_opt.has_dist || dng_opt.has_vig)) {
      op_src = "dng_opcode_list1";
    }
  }

  if (dng_priv_len > 0 && (!dng_opt.has_dist || !dng_opt.has_vig)) {
    ParsedOptics sr2_opt;
    if (parse_dng_private_sony_optics(buf.data() + dng_priv_off, dng_priv_len, sr2_opt)) {
      if (!dng_opt.has_dist && sr2_opt.has_dist) {
        dng_opt.k1 = sr2_opt.k1;
        dng_opt.k2 = sr2_opt.k2;
        dng_opt.has_dist = true;
      }
      if (!dng_opt.has_vig && sr2_opt.has_vig) {
        dng_opt.vig = sr2_opt.vig;
        dng_opt.has_vig = true;
      }
      if (sr2_opt.has_tca && (sr2_opt.has_dist || sr2_opt.has_vig)) {
        dng_opt.tca_r = sr2_opt.tca_r;
        dng_opt.tca_b = sr2_opt.tca_b;
        dng_opt.has_tca = true;
      }
      if (!op_src && (dng_opt.has_dist || dng_opt.has_vig)) {
        op_src = "dng_private_sr2";
      }
    }
  }

  if (dng_opt.has_dist || dng_opt.has_vig || dng_opt.has_tca) {
    commit_optics(dng_opt, op_src ? op_src : "none_sharpness_only");
    if (info.has_verified_optical_profile) return true;
  }

  // Fallback: inspect EXIF MakerNote for Sony ARW optical correction tables (0x7032/0x7035/0x7037)
  if (exif_ifd >= 8 && size_t(exif_ifd) + 2 <= got) {
    uint16_t nent = rd_u16(buf.data() + exif_ifd, le);
    if (nent > 0 && nent <= 512) {
      ParsedOptics mn_opt;
      for (uint16_t i = 0; i < nent; ++i) {
        size_t eoff = size_t(exif_ifd) + 2 + size_t(i) * 12;
        if (eoff + 12 > got) break;
        uint16_t tag = rd_u16(buf.data() + eoff, le);
        uint32_t cnt = rd_u32(buf.data() + eoff + 4, le);
        uint32_t val = rd_u32(buf.data() + eoff + 8, le);
        if (tag == 0x927Cu && cnt >= 12 && cnt <= got && size_t(val) <= got - cnt) {
          if (parse_sony_makernote_optics(buf.data(), got, val, cnt, 0, le, mn_opt) &&
              (mn_opt.has_dist || mn_opt.has_vig)) {
            commit_optics(mn_opt, "makernote_sony");
            return true;
          }
        }
      }
    }
  }
  return false;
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


// =============================================================================
// Backend 2: Apple CoreImage `CIRAWFilter` (native RAW decoder).
// ZERO-COPY: the FP32 image is rendered straight into an MTLBuffer-backed
// RGBA32Float texture in extended linear Rec.2020, never through a CPU loop.
// =============================================================================
static bool fill_dng_color_profile(const std::string& path, const libraw_dng_color_t* lr_color,
                                   const libraw_dng_levels_t* lr_levels, DngColorProfile& out);

static bool load_raw_with_ciraw(id<MTLDevice> device, const std::string& path, LoadedRaw& out,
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

      const ImageIoMeta meta = probe_imageio_metadata(path);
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
      out.info.make = meta.make;
      out.info.model = meta.model;
      out.info.capture_datetime = meta.datetime;
      if (meta.iso > 0.0f) out.info.iso = meta.iso;
      out.info.has_auto_lens = true;
      out.info.auto_lens_source = "ciraw_native";
      out.info.auto_lens_sharpness = 0.45f;
      // Record the DNG calibration for provenance/tests, but do NOT rebuild the
      // matrix here: CIRAWFilter already applies its own DNG colour pipeline
      // (including BaselineExposure), so overriding either would double-count.
      fill_dng_color_profile(path, nullptr, nullptr, out.info.dng);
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

// DNG 1.4 colour calibration. The direct, bounds-checked TIFF IFD0 read is
// authoritative (LibRaw does not always surface profile 2's forward matrix or
// the analog balance); LibRaw's already-parsed copy is the fallback for files
// whose IFD0 the walker cannot reach. `colour_authoritative` reports which
// source won so a diagnostic can say whether the frame matrix came from the
// file tags or from the decoder.
static bool fill_dng_color_profile(const std::string& path, const libraw_dng_color_t* lr_color,
                                   const libraw_dng_levels_t* lr_levels, DngColorProfile& out) {
  out = DngColorProfile{};
  if (dng_read_tiff_color(path, out)) return true;
  out = DngColorProfile{};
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

static bool load_raw_with_libraw(id<MTLDevice> device, const std::string& path, LoadedRaw& out,
                                  double t0, std::string& err) {
  out = LoadedRaw{};
  // Heap-allocate LibRaw: sizeof(LibRaw) > 512 KB exceeds macOS GCD worker thread stack!
  auto lr_ptr = std::make_unique<LibRaw>();
  LibRaw& lr = *lr_ptr;
  int rc = lr.open_file(path.c_str());
  if (rc != LIBRAW_SUCCESS) {
    err = std::string("open_file failed: ") + libraw_strerror(rc);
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

  // B10: sparse mobile DNGs leave ISO/Model/DateTime empty in LibRaw's view.
  // ImageIO reads the real TIFF/EXIF tags, so use it as a fail-loud fallback
  // instead of exporting model "12" with ISO 0 and no DateTimeOriginal.
  {
    const ImageIoMeta meta = probe_imageio_metadata(path);
    out.info.capture_datetime = meta.datetime.empty()
        ? format_libraw_timestamp(oth.timestamp)
        : meta.datetime;
    if (out.info.iso <= 0.0f) out.info.iso = probe_tiff_exif_iso(path);
    if (out.info.iso <= 0.0f && meta.iso > 0.0f) out.info.iso = meta.iso;
    if (out.info.make.empty() && !meta.make.empty()) out.info.make = meta.make;
    if (model_is_weak(out.info.model)) {
      if (!meta.model.empty() && !model_is_weak(meta.model)) {
        out.info.model = meta.model;
      } else if (!meta.model.empty() || !meta.make.empty()) {
        const std::string make = meta.make.empty() ? out.info.make : meta.make;
        const std::string model = meta.model.empty() ? out.info.model : meta.model;
        out.info.model = make.empty() ? model : (model.empty() ? make : make + " " + model);
      }
    }
  }

  // v0.7.1 Real Embedded RAW/DNG Optical Profile Extraction (zero guessing, zero lensfun!)
  // Parses real DNG OpcodeList3 (WarpRectilinear / FixVignetteRadial) and Sony MakerNote optical tables.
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
    extract_embedded_raw_optical_profile(path, out.info);
  }
  out.info.aperture = oth.aperture;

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
  if (fill_dng_color_profile(path, &col.dng_color[0], &col.dng_levels, out.info.dng) &&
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
  out.raw_buffer = [device newBufferWithLength:nbytes options:MTLResourceStorageModeShared];
  if (!out.raw_buffer) {
    err = "Failed to allocate MTLStorageModeShared buffer for RAW";
    return false;
  }
  std::memcpy(out.raw_buffer.contents, raw_img, nbytes);
  out.info.decoder_backend = "libraw";
  out.info.load_ms = now_ms() - t0;
  return true;
}

bool load_raw_zero_copy(id<MTLDevice> device,
                        const std::string& path,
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

  // Backend 1: LibRaw (zero-copy uint16 CFA, X-Trans aware).
  std::string libraw_err;
  if (load_raw_with_libraw(device, path, out, t0, libraw_err)) {
    out.diag.status = RawDecodeStatus::Ok;
    out.diag.backend = RawBackend::LibRaw;
    out.diag.code = raw_decode_status_name(out.diag.status);
    out.diag.make = out.info.make;
    out.diag.model = out.info.model;
    // The RAW image's real compression code (Sony 32766 = ARW Compressed 2,
    // DNG 7 = lossless JPEG, ...), taken from the IFD that owns the sensor data
    // — never the JPEG thumbnail's code. Keeps `render --log-json` honest about
    // which container variant the decoder accepted.
    out.diag.compression = probe_tiff_tags(path).compression;
    out.diag.backend_attempts.push_back("libraw: ok");
    return true;
  }
  std::vector<std::string> attempts;
  attempts.push_back(std::string("libraw: ") + libraw_err);

  // Metadata-aware diagnosis: the real camera identity + compression tag even
  // when every decoder refuses the file.
  const TiffTags tags = probe_tiff_tags(path);
  const ImageIoMeta meta = probe_imageio_metadata(path);
  std::string make = !tags.make.empty() ? tags.make : meta.make;
  std::string model = !tags.model.empty() ? tags.model : meta.model;
  const int64_t compression = tags.compression;
  out = LoadedRaw{};

  // Backend 2: Apple CoreImage CIRAWFilter.
  std::string ciraw_err;
  if (load_raw_with_ciraw(device, path, out, t0, ciraw_err)) {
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
  const TiffTags tags = probe_tiff_tags(path);
  const ImageIoMeta meta = probe_imageio_metadata(path);
  const std::string make = !tags.make.empty() ? tags.make : meta.make;
  const std::string model = !tags.model.empty() ? tags.model : meta.model;
  if (!tags.any && make.empty() && model.empty()) return {};

  std::string ident = make;
  if (!model.empty()) ident += ident.empty() ? model : (" " + model);
  if (ident.empty()) ident = "unknown camera";

  // A RAW compression tag (>1) means the container is real but no decoder we
  // ship understands it. Anything else is a plain decode failure.
  std::string out = (tags.compression > 1) ? "UNSUPPORTED_RAW_COMPRESSION" : "DECODE_FAILED";
  out += ": ";
  out += ident;
  if (tags.compression > 0) out += " (compression " + std::to_string(tags.compression) + ")";
  return out;
}

}  // namespace bt
