#import <CoreGraphics/CoreGraphics.h>
#import <Foundation/Foundation.h>
#import <ImageIO/ImageIO.h>
#import <Metal/Metal.h>

#include "core/raster_mask_loader.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <sstream>
#include <vector>

namespace bt {

namespace {

bool parse_pfm_header(FILE* fp, uint32_t& out_w, uint32_t& out_h, bool& out_rgb, float& out_scale) {
  char magic[4] = {};
  if (std::fscanf(fp, "%3s", magic) != 1) return false;
  if (std::strcmp(magic, "Pf") == 0) out_rgb = false;
  else if (std::strcmp(magic, "PF") == 0) out_rgb = true;
  else return false;

  auto next_token = [&](char* buf, size_t cap) -> bool {
    int c = 0;
    while ((c = std::fgetc(fp)) != EOF) {
      if (c == '#') {
        while ((c = std::fgetc(fp)) != EOF && c != '\n') {}
        continue;
      }
      if (!std::isspace(c)) break;
    }
    if (c == EOF) return false;
    size_t n = 0;
    while (c != EOF && !std::isspace(c) && n + 1 < cap) {
      buf[n++] = char(c);
      c = std::fgetc(fp);
    }
    buf[n] = '\0';
    return n > 0;
  };

  char tok_w[64], tok_h[64], tok_s[64];
  if (!next_token(tok_w, sizeof(tok_w))) return false;
  if (!next_token(tok_h, sizeof(tok_h))) return false;
  if (!next_token(tok_s, sizeof(tok_s))) return false;
  long w = std::strtol(tok_w, nullptr, 10);
  long h = std::strtol(tok_h, nullptr, 10);
  float s = float(std::strtod(tok_s, nullptr));
  if (w <= 0 || h <= 0 || s == 0.0f) return false;
  out_w = uint32_t(w);
  out_h = uint32_t(h);
  out_scale = s;
  return true;
}

inline float swap_f32_endian(float v) {
  uint32_t u = 0;
  std::memcpy(&u, &v, sizeof(u));
  u = ((u & 0x000000FFu) << 24) | ((u & 0x0000FF00u) << 8) |
      ((u & 0x00FF0000u) >> 8) | ((u & 0xFF000000u) >> 24);
  float out = 0.0f;
  std::memcpy(&out, &u, sizeof(out));
  return out;
}

}  // namespace

void resample_mask_bilinear_f32(const float* src,
                                uint32_t src_w,
                                uint32_t src_h,
                                float* dst,
                                uint32_t dst_w,
                                uint32_t dst_h) {
  if (!src || !dst || src_w == 0 || src_h == 0 || dst_w == 0 || dst_h == 0) return;
  if (src_w == dst_w && src_h == dst_h) {
    std::memcpy(dst, src, size_t(dst_w) * dst_h * sizeof(float));
    return;
  }
  const float sx_scale = float(src_w) / float(dst_w);
  const float sy_scale = float(src_h) / float(dst_h);
  for (uint32_t dy = 0; dy < dst_h; ++dy) {
    const float sy = std::clamp((float(dy) + 0.5f) * sy_scale - 0.5f, 0.0f, float(src_h - 1u));
    const uint32_t y0 = uint32_t(std::floor(sy));
    const uint32_t y1 = std::min(y0 + 1u, src_h - 1u);
    const float fy = sy - float(y0);
    const float* row0 = src + size_t(y0) * src_w;
    const float* row1 = src + size_t(y1) * src_w;
    float* out_row = dst + size_t(dy) * dst_w;
    for (uint32_t dx = 0; dx < dst_w; ++dx) {
      const float sx = std::clamp((float(dx) + 0.5f) * sx_scale - 0.5f, 0.0f, float(src_w - 1u));
      const uint32_t x0 = uint32_t(std::floor(sx));
      const uint32_t x1 = std::min(x0 + 1u, src_w - 1u);
      const float fx = sx - float(x0);
      const float top = row0[x0] + fx * (row0[x1] - row0[x0]);
      const float bot = row1[x0] + fx * (row1[x1] - row1[x0]);
      out_row[dx] = std::clamp(top + fy * (bot - top), 0.0f, 1.0f);
    }
  }
}

bool rotate_upright_mask_to_sensor_f32(const float* upright,
                                       uint32_t uw,
                                       uint32_t uh,
                                       uint32_t exif_orientation,
                                       float* sensor_out,
                                       uint32_t sensor_w,
                                       uint32_t sensor_h,
                                       std::string& err) {
  if (!upright || !sensor_out || uw == 0 || uh == 0 || sensor_w == 0 || sensor_h == 0) {
    err = "Invalid null or zero-sized buffer in rotate_upright_mask_to_sensor_f32";
    return false;
  }
  uint32_t exp_uw = 0, exp_uh = 0;
  sensor_dims_to_upright_dims(sensor_w, sensor_h, exif_orientation, exp_uw, exp_uh);
  if (uw != exp_uw || uh != exp_uh) {
    err = "Upright mask dimensions (" + std::to_string(uw) + "x" + std::to_string(uh) +
          ") do not match expected upright dimensions (" + std::to_string(exp_uw) + "x" +
          std::to_string(exp_uh) + ") for sensor (" + std::to_string(sensor_w) + "x" +
          std::to_string(sensor_h) + ") at EXIF orientation " + std::to_string(exif_orientation);
    return false;
  }

  switch (exif_orientation) {
    case 3u: {
      // 180 deg rotation: sensor(sx, sy) <- upright(uw - 1 - sx, uh - 1 - sy)
      for (uint32_t sy = 0; sy < sensor_h; ++sy) {
        const float* src_row = upright + size_t(uh - 1u - sy) * uw;
        float* dst_row = sensor_out + size_t(sy) * sensor_w;
        for (uint32_t sx = 0; sx < sensor_w; ++sx) {
          dst_row[sx] = src_row[uw - 1u - sx];
        }
      }
      return true;
    }
    case 6u: {
      // EXIF 6 (display 90 CW -> inverse 90 CCW):
      // upright_to_sensor_point(ux, uy, 6) = (uy, 1 - ux)
      // => sensor(sx, sy) <- upright(uw - 1 - sy, sx)
      for (uint32_t sy = 0; sy < sensor_h; ++sy) {
        const uint32_t ux = uw - 1u - sy;
        float* dst_row = sensor_out + size_t(sy) * sensor_w;
        for (uint32_t sx = 0; sx < sensor_w; ++sx) {
          const uint32_t uy = sx;
          dst_row[sx] = upright[size_t(uy) * uw + ux];
        }
      }
      return true;
    }
    case 8u: {
      // EXIF 8 (display 90 CCW -> inverse 90 CW, e.g. Sony vertical portrait):
      // upright_to_sensor_point(ux, uy, 8) = (1 - uy, ux)
      // => sensor(sx, sy) <- upright(sy, uh - 1 - sx)
      for (uint32_t sy = 0; sy < sensor_h; ++sy) {
        const uint32_t ux = sy;
        float* dst_row = sensor_out + size_t(sy) * sensor_w;
        for (uint32_t sx = 0; sx < sensor_w; ++sx) {
          const uint32_t uy = uh - 1u - sx;
          dst_row[sx] = upright[size_t(uy) * uw + ux];
        }
      }
      return true;
    }
    default: {
      // EXIF 1 (normal)
      std::memcpy(sensor_out, upright, size_t(sensor_w) * sensor_h * sizeof(float));
      return true;
    }
  }
}

bool resolve_raster_mask_path(const RasterFileInstance& rf,
                              const std::string& root_override,
                              std::string& out_path,
                              std::string& err) {
  namespace fs = std::filesystem;
  out_path.clear();
  err.clear();

  if (rf.path.empty() && rf.file.empty()) {
    err = "[RASTER_PATH_EMPTY] rasterfile requires a non-empty 'path' (full file path) "
          "or 'path' + 'file'";
    return false;
  }

  if (rf.file.empty()) {
    // Single full (or relative) file path in rf.path
    fs::path p(rf.path);
    if (p.is_relative() && !root_override.empty()) {
      out_path = (fs::path(root_override) / p).string();
    } else {
      out_path = p.string();
    }
    return true;
  }

  // Split path + file compatibility (v0.8.x)
  fs::path f(rf.file);
  if (f.is_absolute()) {
    out_path = f.string();
    return true;
  }
  const std::string dir = !root_override.empty() ? root_override : rf.path;
  out_path = !dir.empty() ? (fs::path(dir) / f).string() : f.string();
  return true;
}

bool decode_raster_mask_file_f32(const std::string& path,
                                 std::vector<float>& out_pixels,
                                 uint32_t& out_w,
                                 uint32_t& out_h,
                                 std::string& err) {
  out_pixels.clear();
  out_w = out_h = 0;
  err.clear();

  FILE* fp = std::fopen(path.c_str(), "rb");
  if (!fp) {
    err = "Raster mask file not found: " + path;
    return false;
  }
  char hdr[2] = {};
  const size_t nr = std::fread(hdr, 1, 2, fp);
  if (nr == 2 && hdr[0] == 'P' && (hdr[1] == 'f' || hdr[1] == 'F')) {
    std::rewind(fp);
    bool is_rgb = false;
    float scale = -1.0f;
    if (!parse_pfm_header(fp, out_w, out_h, is_rgb, scale)) {
      std::fclose(fp);
      err = "Invalid PFM raster mask header: " + path;
      return false;
    }
    const size_t chans = is_rgb ? 3u : 1u;
    std::vector<float> raw(size_t(out_w) * out_h * chans);
    const size_t got = std::fread(raw.data(), sizeof(float), raw.size(), fp);
    std::fclose(fp);
    if (got != raw.size()) {
      err = "Truncated PFM raster mask: " + path;
      return false;
    }
    const bool big_endian = (scale > 0.0f);
    out_pixels.resize(size_t(out_w) * out_h);
    // PFM rows are stored bottom-to-top
    for (uint32_t y = 0; y < out_h; ++y) {
      const uint32_t sy = out_h - 1u - y;
      for (uint32_t x = 0; x < out_w; ++x) {
        float v = raw[(size_t(sy) * out_w + x) * chans];
        if (big_endian) v = swap_f32_endian(v);
        out_pixels[size_t(y) * out_w + x] = std::clamp(v, 0.0f, 1.0f);
      }
    }
    return true;
  }
  std::fclose(fp);

  @autoreleasepool {
    NSURL* url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:path.c_str()]];
    CGImageSourceRef src = CGImageSourceCreateWithURL((__bridge CFURLRef)url, nullptr);
    if (!src) {
      err = "Cannot open raster mask image: " + path;
      return false;
    }
    CGImageRef img = CGImageSourceCreateImageAtIndex(src, 0, nullptr);
    CFRelease(src);
    if (!img) {
      err = "Cannot decode raster mask image: " + path;
      return false;
    }

    const size_t w = CGImageGetWidth(img);
    const size_t h = CGImageGetHeight(img);
    if (w == 0 || h == 0) {
      CGImageRelease(img);
      err = "Invalid zero-sized raster mask image: " + path;
      return false;
    }
    out_w = uint32_t(w);
    out_h = uint32_t(h);
    out_pixels.resize(w * h);

    // Fast exact raw read for single-channel 8-bit or 16-bit grayscale PNGs without color conversion
    const size_t bpc = CGImageGetBitsPerComponent(img);
    const size_t bpp = CGImageGetBitsPerPixel(img);
    const size_t bpr = CGImageGetBytesPerRow(img);
    const CGBitmapInfo info = CGImageGetBitmapInfo(img);
    const CGImageAlphaInfo alpha = CGImageGetAlphaInfo(img);
    const bool single_gray =
        (alpha == kCGImageAlphaNone) &&
        ((bpc == 8 && bpp == 8) || (bpc == 16 && bpp == 16));
    if (single_gray) {
      CFDataRef data = CGDataProviderCopyData(CGImageGetDataProvider(img));
      if (data != nullptr) {
        const uint8_t* ptr = CFDataGetBytePtr(data);
        const size_t len = size_t(CFDataGetLength(data));
        if (ptr != nullptr && len >= h * bpr) {
          if (bpc == 8) {
            constexpr float inv255 = 1.0f / 255.0f;
            for (size_t y = 0; y < h; ++y) {
              const uint8_t* row = ptr + y * bpr;
              float* dst = out_pixels.data() + y * w;
              for (size_t x = 0; x < w; ++x) dst[x] = float(row[x]) * inv255;
            }
          } else {
            const bool is_le = (info & kCGBitmapByteOrderMask) == kCGBitmapByteOrder16Little;
            constexpr float inv65535 = 1.0f / 65535.0f;
            for (size_t y = 0; y < h; ++y) {
              const uint8_t* row = ptr + y * bpr;
              float* dst = out_pixels.data() + y * w;
              for (size_t x = 0; x < w; ++x) {
                const uint16_t hi = row[x * 2 + (is_le ? 1 : 0)];
                const uint16_t lo = row[x * 2 + (is_le ? 0 : 1)];
                dst[x] = float(uint16_t((hi << 8) | lo)) * inv65535;
              }
            }
          }
          CFRelease(data);
          CGImageRelease(img);
          return true;
        }
        CFRelease(data);
      }
    }

    // General path (RGB/RGBA/indexed/alpha PNG/TIFF) -> 16-bit grayscale via CoreGraphics
    std::vector<uint16_t> g16(w * h);
    CGColorSpaceRef cs = CGColorSpaceCreateDeviceGray();
    const CGBitmapInfo bi = CGBitmapInfo(uint32_t(kCGImageAlphaNone) | uint32_t(kCGBitmapByteOrder16Little));
    CGContextRef ctx = CGBitmapContextCreate(g16.data(), w, h, 16, w * 2, cs, bi);
    CGColorSpaceRelease(cs);
    if (!ctx) {
      CGImageRelease(img);
      err = "CGBitmapContextCreate(Gray16) failed for raster mask: " + path;
      return false;
    }
    CGContextSetInterpolationQuality(ctx, kCGInterpolationNone);
    CGContextDrawImage(ctx, CGRectMake(0, 0, CGFloat(w), CGFloat(h)), img);
    CGContextRelease(ctx);
    CGImageRelease(img);

    constexpr float inv65535 = 1.0f / 65535.0f;
    for (size_t i = 0; i < w * h; ++i) {
      out_pixels[i] = float(g16[i]) * inv65535;
    }
    return true;
  }
}

bool load_raster_mask_oriented_zero_copy(id<MTLDevice> device,
                                         const std::string& path,
                                         const std::string& space_in,
                                         uint32_t sensor_w,
                                         uint32_t sensor_h,
                                         uint32_t exif_orientation,
                                         id<MTLBuffer> __strong& out_buf,
                                         uint32_t& out_w,
                                         uint32_t& out_h,
                                         std::string& err) {
  out_buf = nil;
  out_w = out_h = 0;
  err.clear();

  const std::string space = space_in.empty() ? std::string("sensor") : space_in;
  if (space != "sensor" && space != "upright") {
    err = "[INVALID_RASTER_SPACE] rasterfile.space must be 'sensor' or 'upright' (got '" +
          space + "')";
    return false;
  }

  std::vector<float> src_px;
  uint32_t src_w = 0, src_h = 0;
  if (!decode_raster_mask_file_f32(path, src_px, src_w, src_h, err)) {
    return false;
  }

  const uint32_t tgt_sw = (sensor_w > 0) ? sensor_w : src_w;
  const uint32_t tgt_sh = (sensor_h > 0) ? sensor_h : src_h;
  uint32_t uw = 0, uh = 0;
  sensor_dims_to_upright_dims(tgt_sw, tgt_sh, exif_orientation, uw, uh);

  if (space == "sensor") {
    if (sensor_w > 0 && sensor_h > 0 && (src_w != sensor_w || src_h != sensor_h)) {
      err = "Raster mask dimensions (" + std::to_string(src_w) + "x" + std::to_string(src_h) +
            ") do not match sensor dimensions (" + std::to_string(sensor_w) + "x" +
            std::to_string(sensor_h) + ") [upright dims: " + std::to_string(uw) + "x" +
            std::to_string(uh) + "; set space='upright' if authored in upright orientation]: " +
            path;
      return false;
    }
    out_w = src_w;
    out_h = src_h;
    out_buf = [device newBufferWithLength:size_t(out_w) * out_h * sizeof(float)
                                  options:MTLResourceStorageModeShared];
    if (!out_buf) {
      err = "Failed to allocate Metal shared buffer for sensor raster mask";
      return false;
    }
    std::memcpy(out_buf.contents, src_px.data(), size_t(out_w) * out_h * sizeof(float));
    return true;
  }

  // space == "upright"
  std::vector<float> upright_px;
  const float* upright_ptr = nullptr;
  if (src_w == uw && src_h == uh) {
    upright_ptr = src_px.data();
  } else {
    const double src_ar = double(src_w) / std::max(double(src_h), 1.0);
    const double tgt_ar = double(uw) / std::max(double(uh), 1.0);
    const double rel_diff = std::fabs(src_ar - tgt_ar) / std::max(tgt_ar, 1e-9);
    if (rel_diff > 0.015) {
      std::ostringstream os;
      os << "Upright raster mask dimensions (" << src_w << "x" << src_h
         << ") aspect ratio does not match upright dimensions (" << uw << "x" << uh
         << ") [sensor dimensions: " << tgt_sw << "x" << tgt_sh
         << ", EXIF orientation: " << exif_orientation << "]: " << path;
      err = os.str();
      return false;
    }
    upright_px.resize(size_t(uw) * uh);
    resample_mask_bilinear_f32(src_px.data(), src_w, src_h, upright_px.data(), uw, uh);
    upright_ptr = upright_px.data();
  }

  out_w = tgt_sw;
  out_h = tgt_sh;
  out_buf = [device newBufferWithLength:size_t(out_w) * out_h * sizeof(float)
                                options:MTLResourceStorageModeShared];
  if (!out_buf) {
    err = "Failed to allocate Metal shared buffer for upright->sensor raster mask";
    return false;
  }
  float* dst = static_cast<float*>(out_buf.contents);
  if (!rotate_upright_mask_to_sensor_f32(upright_ptr, uw, uh, exif_orientation, dst, out_w, out_h, err)) {
    out_buf = nil;
    return false;
  }
  return true;
}

}  // namespace bt
