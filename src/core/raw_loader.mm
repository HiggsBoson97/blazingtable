#import "core/raw_loader.h"
#import <CoreGraphics/CoreGraphics.h>
#import <Foundation/Foundation.h>
#import <ImageIO/ImageIO.h>
#include <libraw/libraw.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>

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

static bool mat3_inv(const float m[9], float inv[9]) {
  const double a = m[0], b = m[1], c = m[2];
  const double d = m[3], e = m[4], f = m[5];
  const double g = m[6], h = m[7], i = m[8];
  const double det = a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g);
  if (std::fabs(det) < 1e-12) return false;
  const double id = 1.0 / det;
  inv[0] = float((e * i - f * h) * id);
  inv[1] = float((c * h - b * i) * id);
  inv[2] = float((b * f - c * e) * id);
  inv[3] = float((f * g - d * i) * id);
  inv[4] = float((a * i - c * g) * id);
  inv[5] = float((c * d - a * f) * id);
  inv[6] = float((d * h - e * g) * id);
  inv[7] = float((b * g - a * h) * id);
  inv[8] = float((a * e - b * d) * id);
  return true;
}

// Linear sRGB (D65) -> Linear Rec2020 (D65) exact matrix
static constexpr float kSrgbToRec2020[9] = {
    0.6274039f, 0.3292830f, 0.0433131f,
    0.0690973f, 0.9195404f, 0.0113623f,
    0.0163914f, 0.0880133f, 0.8955953f,
};

// XYZ D50 (ICC PCS) -> Linear sRGB (Bradford-adapted, matches darktable colorin/colorout)
static constexpr float kXyzD50ToSrgb[9] = {
     3.1338561f, -1.6168667f, -0.4906146f,
    -0.9787684f,  1.9161415f,  0.0334540f,
     0.0719453f, -0.2289914f,  1.4052427f,
};
static constexpr float kD50White[3] = {0.96422f, 1.00000f, 0.82521f};

static CfaPattern detect_cfa(const libraw_iparams_t& ip, uint32_t left, uint32_t top) {
  auto c_at = [&](int y, int x) -> int {
    const unsigned f = ip.filters;
    return int((f >> ((((y + int(top)) << 1 & 14) + ((x + int(left)) & 1)) << 1)) & 3u);
  };
  int c00 = c_at(0, 0);
  int c01 = c_at(0, 1);
  int c10 = c_at(1, 0);
  int c11 = c_at(1, 1);
  // LibRaw color indices: 0=R, 1=G, 2=B, 3=G2
  if (c00 == 0 && c11 == 2) return CfaPattern::RGGB;
  if (c00 == 2 && c11 == 0) return CfaPattern::BGGR;
  if (c01 == 0 && c10 == 2) return CfaPattern::GRBG;
  if (c01 == 2 && c10 == 0) return CfaPattern::GBRG;
  return CfaPattern::RGGB;
}

}  // namespace

bool load_raw_zero_copy(id<MTLDevice> device,
                        const std::string& path,
                        LoadedRaw& out,
                        std::string& err) {
  const double t0 = now_ms();
  // Heap-allocate LibRaw: sizeof(LibRaw) > 512 KB exceeds macOS GCD worker thread stack!
  auto lr_ptr = std::make_unique<LibRaw>();
  LibRaw& lr = *lr_ptr;
  int rc = lr.open_file(path.c_str());
  if (rc != LIBRAW_SUCCESS) {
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

  out.info.raw_width = sz.raw_width;
  out.info.raw_height = sz.raw_height;
  out.info.crop_left = sz.left_margin;
  out.info.crop_top = sz.top_margin;
  out.info.width = sz.width;
  out.info.height = sz.height;
  out.info.flip = sz.flip;
  out.info.cfa = detect_cfa(ip, sz.left_margin, sz.top_margin);
  out.info.make = ip.make;
  out.info.model = ip.model;
  out.info.iso = oth.iso_speed;
  out.info.shutter = oth.shutter;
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

  // Camera RGB -> Linear sRGB & Rec2020 matrices.
  // LibRaw computes col.rgb_cam directly as (cam_WB -> linear sRGB) for all 1,000+ cameras
  // (including Sony ILCE-7M2, Canon, Nikon, Fuji, and DNGs). Prefer rgb_cam directly!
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

  // Allocate unified memory zero-copy Metal buffer directly for active sensor region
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
