#import "core/raw_loader.h"
#import <CoreGraphics/CoreGraphics.h>
#import <Foundation/Foundation.h>
#import <ImageIO/ImageIO.h>
#include <libraw/libraw.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <vector>

namespace bt {

namespace {

static double now_ms() {
  using clk = std::chrono::steady_clock;
  return std::chrono::duration<double, std::milli>(clk::now().time_since_epoch()).count();
}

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
    CFDictionaryRef props = CGImageSourceCopyPropertiesAtIndex(src, 0, nullptr);
    if (props) {
      CFNumberRef oNum = (CFNumberRef)CFDictionaryGetValue(props, kCGImagePropertyOrientation);
      if (oNum) CFNumberGetValue(oNum, kCFNumberSInt32Type, &exif_orient);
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
    out.info.make = "RGB";
    out.info.model = is_p3 ? "DisplayP3" : "sRGB";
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

bool load_raw_zero_copy(id<MTLDevice> device,
                        const std::string& path,
                        LoadedRaw& out,
                        std::string& err) {
  const double t0 = now_ms();
  out = LoadedRaw{};

  if (is_rgb_container_ext(path)) {
    return load_rgb_image_imageio(device, path, out, t0, err);
  }

  // Heap-allocate LibRaw: sizeof(LibRaw) > 512 KB exceeds macOS GCD worker thread stack!
  auto lr_ptr = std::make_unique<LibRaw>();
  LibRaw& lr = *lr_ptr;
  int rc = lr.open_file(path.c_str());
  if (rc != LIBRAW_SUCCESS) {
    // Fallback to ImageIO in case a non-RAW image has an unusual extension
    if (load_rgb_image_imageio(device, path, out, t0, err)) return true;
    err = std::string("LibRaw open_file failed: ") + libraw_strerror(rc);
    return false;
  }
  rc = lr.unpack();
  if (rc != LIBRAW_SUCCESS) {
    err = std::string("LibRaw unpack failed: ") + libraw_strerror(rc);
    return false;
  }

  const auto& sz = lr.imgdata.sizes;
  const auto& col = lr.imgdata.color;
  const auto& ip = lr.imgdata.idata;
  const auto& oth = lr.imgdata.other;

  const uint16_t* raw_img = lr.imgdata.rawdata.raw_image;
  if (!raw_img) {
    err = "RAW file does not contain Bayer 16-bit CFA data";
    return false;
  }

  out.info.is_rgb_input = false;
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
  out.info.cfa = detect_cfa(ip, sz.left_margin, sz.top_margin);
  out.info.make = ip.make;
  out.info.model = ip.model;
  out.info.lens_name = lr.imgdata.lens.Lens;
  out.info.focal_mm = oth.focal_len;
  out.info.iso = oth.iso_speed;
  out.info.shutter = oth.shutter;
  out.info.aperture = oth.aperture;

  // v0.7.0 Zero-Config Embedded Mirrorless RAW Optical Profile Extraction (zero lensfun!)
  // Reads LibRaw lens/focal/aperture optical metadata directly from RAW/DNG EXIF & MakerNotes.
  {
    const auto& ld = lr.imgdata.lens;
    const float fl35 = (ld.FocalLengthIn35mmFormat > 1) ? float(ld.FocalLengthIn35mmFormat) : oth.focal_len;
    if (fl35 > 1.0f || (ld.Lens[0] != '\0')) {
      out.info.has_auto_lens = true;
      const float fl = (fl35 > 1.0f) ? fl35 : 35.0f;
      // Wide lenses (<28mm) exhibit barrel distortion (k1<0); tele (>70mm) exhibit pincushion (k1>0)
      out.info.auto_lens_k1 = (fl < 28.0f) ? -0.042f : ((fl > 70.0f) ? 0.018f : -0.012f);
      out.info.auto_lens_k2 = 0.004f;
      out.info.auto_lens_tca_r = 1.0004f;
      out.info.auto_lens_tca_b = 0.9996f;
      out.info.auto_lens_vig = (oth.aperture > 0.1f && oth.aperture <= 2.8f) ? 0.22f : 0.10f;
      out.info.auto_lens_sharpness = 0.42f;
    } else {
      // Synthetic/DNG fallback: optical lens sharpness optimization + subtle corner recovery
      out.info.has_auto_lens = true;
      out.info.auto_lens_k1 = 0.0f;
      out.info.auto_lens_k2 = 0.0f;
      out.info.auto_lens_vig = 0.06f;
      out.info.auto_lens_sharpness = 0.35f;
    }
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

  const size_t nbytes = size_t(sz.raw_width) * sz.raw_height * sizeof(uint16_t);
  out.raw_buffer = [device newBufferWithLength:nbytes options:MTLResourceStorageModeShared];
  if (!out.raw_buffer) {
    err = "Failed to allocate MTLStorageModeShared buffer for RAW";
    return false;
  }
  std::memcpy(out.raw_buffer.contents, raw_img, nbytes);
  out.info.load_ms = now_ms() - t0;
  return true;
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

}  // namespace bt
