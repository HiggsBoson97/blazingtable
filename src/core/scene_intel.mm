#import "core/scene_intel.h"
#import "core/raw_loader.h"
#import "core/module_catalog.h"
#import "core/time_util.h"
#import "metal/metal_engine.h"

#import <CoreGraphics/CoreGraphics.h>
#import <CoreVideo/CoreVideo.h>
#import <Foundation/Foundation.h>
#import <ImageIO/ImageIO.h>
#import <Vision/Vision.h>
#import <dispatch/dispatch.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <numeric>
#include <sstream>
#include <unordered_map>

namespace bt {

namespace {

// Per-item CPU time. `dispatch_apply` workers share the wall clock, so elapsed
// wall time per item is meaningless; thread CPU time is what an agent wants.
static double thread_cpu_ms() {
  struct timespec ts {};
  if (clock_gettime(CLOCK_THREAD_CPUTIME_ID, &ts) != 0) return 0.0;
  return double(ts.tv_sec) * 1000.0 + double(ts.tv_nsec) / 1e6;
}

// WHY: CGImageAlphaInfo and CGBitmapInfo are distinct enums, so OR-ing them directly is a deprecated enum-enum conversion.
static constexpr CGBitmapInfo kRgba8BitmapInfo =
    static_cast<CGBitmapInfo>(static_cast<uint32_t>(kCGImageAlphaPremultipliedLast) |
                              static_cast<uint32_t>(kCGBitmapByteOrder32Big));

/// P26 ordering probe begin: tests/test_p26_scene_intel_ordering.py compiles everything
/// between these two markers verbatim, so the probe proves the exact code the engine runs.
namespace p26_ordering {

// WHY: a NaN confidence, origin or size on element 0 would otherwise poison every
// WHY: later comparison lane, so the caller refuses a candidate whose members are
// WHY: not all finite (and whose area overflows) before any ranking happens.
inline bool vision_box_rankable(float conf, float x, float y, float w, float h) {
  if (!std::isfinite(conf) || !std::isfinite(x) || !std::isfinite(y)) return false;
  if (!std::isfinite(w) || !std::isfinite(h) || w <= 0.0f || h <= 0.0f) return false;
  return std::isfinite(w * h);
}

// WHY: the subject_box fallback must refuse any box whose origin or size is
// WHY: not all finite, because std::clamp on a NaN member is undefined and
// WHY: would otherwise set has_subject_box on a poisoned box.
inline bool subject_box_usable(float x, float y, float w, float h) {
  return std::isfinite(x) && std::isfinite(y) && std::isfinite(w) && std::isfinite(h) && w > 0.0f && h > 0.0f;
}

// WHY: the lookup passes the tuple (confidence, area, -x, -y, width, height) as a
// WHY: lexicographic comparison, so it is a strict total order over every box the
// WHY: rankable() gate admits; equal-area transposed boxes (0.2x0.4 vs 0.4x0.2)
// WHY: therefore still resolve to one fixed winner on the width lane.
inline bool vision_box_better(float conf, float area, float x, float y, float w, float h,
                              float best_conf, float best_area, float best_x, float best_y,
                              float best_w, float best_h) {
  if (conf != best_conf) return conf > best_conf;
  if (area != best_area) return area > best_area;
  if (x != best_x) return x < best_x;
  if (y != best_y) return y < best_y;
  if (w != best_w) return w > best_w;
  if (h != best_h) return h > best_h;
  return false;
}

// WHY: saliency ranks the same tuple with area first, because a salient box is
// WHY: chosen by size before confidence; the width/height lanes keep the order total.
inline bool vision_saliency_better(float area, float conf, float x, float y, float w, float h,
                                   float best_area, float best_conf, float best_x,
                                   float best_y, float best_w, float best_h) {
  if (area != best_area) return area > best_area;
  if (conf != best_conf) return conf > best_conf;
  if (x != best_x) return x < best_x;
  if (y != best_y) return y < best_y;
  if (w != best_w) return w > best_w;
  if (h != best_h) return h > best_h;
  return false;
}

// WHY: strong ordering on one score lane: finite scores rank descending ahead of any
// WHY: non-finite one (NaN or +-Inf), and all non-finite scores compare equal so the
// WHY: comparator stays a strict weak order instead of tripping std::sort on NaN.
inline bool cull_score_before(float a, float b) {
  const bool a_finite = std::isfinite(a);
  const bool b_finite = std::isfinite(b);
  if (a_finite != b_finite) return a_finite;
  if (!a_finite) return false;
  return a > b;
}

// WHY: score lane first, path second, so equal, both-NaN and both-Inf pairs still
// WHY: land in one deterministic report order independent of dispatch completion.
inline bool cull_item_before(float a_score, const std::string& a_path,
                             float b_score, const std::string& b_path) {
  if (cull_score_before(a_score, b_score)) return true;
  if (cull_score_before(b_score, a_score)) return false;
  return a_path < b_path;
}

}  // namespace p26_ordering
/// P26 ordering probe end.

// "YYYY:MM:DD HH:MM:SS" (EXIF) -> Unix epoch seconds. Returns false if absent.
static bool parse_exif_datetime(const std::string& s, double& out_epoch) {
  if (s.size() < 19) return false;
  int Y = 0, M = 0, D = 0, h = 0, m = 0, sec = 0;
  if (std::sscanf(s.c_str(), "%4d:%2d:%2d %2d:%2d:%2d", &Y, &M, &D, &h, &m, &sec) != 6) return false;
  if (Y < 1900 || M < 1 || M > 12 || D < 1 || D > 31) return false;
  std::tm tm {};
  tm.tm_year = Y - 1900;
  tm.tm_mon = M - 1;
  tm.tm_mday = D;
  tm.tm_hour = h;
  tm.tm_min = m;
  tm.tm_sec = sec;
  const time_t t = timegm(&tm);
  if (t <= 0) return false;
  out_epoch = double(t);
  return true;
}

// Capture timestamp for burst grouping: EXIF DateTimeOriginal, then
// DateTimeDigitized/TIFF DateTime, then the file mtime. A 0 return means the
// caller must fall back to filename ordering.
static double capture_epoch_seconds(const std::string& path) {
  double epoch = 0.0;
  @autoreleasepool {
    NSURL* url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:path.c_str()]];
    CGImageSourceRef src = CGImageSourceCreateWithURL((__bridge CFURLRef)url, nullptr);
    if (src) {
      CFDictionaryRef props = CGImageSourceCopyPropertiesAtIndex(src, 0, nullptr);
      if (props) {
        NSDictionary* ns = (__bridge NSDictionary*)props;
        NSDictionary* exif = ns[(id)kCGImagePropertyExifDictionary];
        NSDictionary* tiff = ns[(id)kCGImagePropertyTIFFDictionary];
        auto pick = [&](CFStringRef key, NSDictionary* dict) {
          if (![dict isKindOfClass:[NSDictionary class]]) return false;
          id v = dict[(__bridge id)key];
          if (![v isKindOfClass:[NSString class]]) return false;
          return parse_exif_datetime([(NSString*)v UTF8String], epoch);
        };
        if (!pick(kCGImagePropertyExifDateTimeOriginal, exif) &&
            !pick(kCGImagePropertyExifDateTimeDigitized, exif) &&
            !pick(kCGImagePropertyTIFFDateTime, tiff)) {
          epoch = 0.0;
        }
        CFRelease(props);
      }
      CFRelease(src);
    }
  }
  if (epoch <= 0.0) {
    std::error_code ec;
    const auto ft = std::filesystem::last_write_time(path, ec);
    if (!ec) {
      const auto sys = std::chrono::time_point_cast<std::chrono::system_clock::duration>(
          ft - decltype(ft)::clock::now() + std::chrono::system_clock::now());
      epoch = std::chrono::duration<double>(sys.time_since_epoch()).count();
    }
  }
  return epoch;
}

/// P21: bounded TIFF/EXIF IFD scanner for the ISO tags ImageIO does not surface on
/// DNG (ISOSpeedRatings 34855 sits in IFD0, not the EXIF sub-IFD). One EXIF-IFD hop
/// only, entry count and entry reads bounded; any anomaly returns 0, never a guess.
static uint16_t tiff_u16(const unsigned char* p, bool be) {
  return be ? uint16_t((p[0] << 8) | p[1]) : uint16_t((p[1] << 8) | p[0]);
}

static uint32_t tiff_u32(const unsigned char* p, bool be) {
  return be ? ((uint32_t(p[0]) << 24) | (uint32_t(p[1]) << 16) | (uint32_t(p[2]) << 8) | p[3])
            : ((uint32_t(p[3]) << 24) | (uint32_t(p[2]) << 16) | (uint32_t(p[1]) << 8) | p[0]);
}

static int32_t tiff_read_iso_ifd(std::ifstream& f, uint32_t off, int depth, bool be) {
  if (off < 8 || off > (1u << 22)) return 0;
  f.clear();
  f.seekg(off, std::ios::beg);
  unsigned char cnt_bytes[2] = {};
  if (!f.read(reinterpret_cast<char*>(cnt_bytes), 2)) return 0;
  const uint32_t count = tiff_u16(cnt_bytes, be);
  if (count == 0 || count > 4096) return 0;
  std::vector<unsigned char> entries(size_t(count) * 12);
  if (!f.read(reinterpret_cast<char*>(entries.data()), std::streamsize(entries.size()))) return 0;
  uint32_t exif_ifd = 0;
  int32_t found = 0;
  for (uint32_t i = 0; i < count; ++i) {
    const unsigned char* e = entries.data() + size_t(i) * 12;
    const uint16_t tag = tiff_u16(e, be);
    const uint16_t type = tiff_u16(e + 2, be);
    const uint32_t n = tiff_u32(e + 4, be);
    if (tag == 34665 && type == 4 && n >= 1) {
      exif_ifd = tiff_u32(e + 8, be);
      continue;
    }
    if (tag != 34855 && tag != 34867) continue;
    if (type == 3 && n >= 1) {  // SHORT
      if (n == 1) {
        const uint16_t v = tiff_u16(e + 8, be);
        if (v > 0) found = int32_t(v);
      } else {
        const uint32_t val_off = tiff_u32(e + 8, be);
        if (val_off > 8 && val_off < (1u << 22)) {
          unsigned char two[2] = {};
          f.clear();
          f.seekg(val_off, std::ios::beg);
          if (f.read(reinterpret_cast<char*>(two), 2)) {
            const uint16_t v = tiff_u16(two, be);
            if (v > 0) found = int32_t(v);
          }
        }
      }
    } else if (type == 4 && n >= 1) {  // LONG
      const uint32_t v = tiff_u32(e + 8, be);
      if (v > 0 && v < 1000000u) found = int32_t(v);
    }
    if (found > 0) break;
  }
  if (found > 0 || depth > 0 || exif_ifd == 0) return found;
  return tiff_read_iso_ifd(f, exif_ifd, depth + 1, be);
}

static int32_t tiff_ifd0_iso(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) return 0;
  unsigned char hdr[8] = {};
  if (!f.read(reinterpret_cast<char*>(hdr), 8)) return 0;
  const bool le = hdr[0] == 'I' && hdr[1] == 'I';
  const bool be = hdr[0] == 'M' && hdr[1] == 'M';
  if (!le && !be) return 0;
  if (tiff_u16(hdr + 2, be) != 42u) return 0;
  return tiff_read_iso_ifd(f, tiff_u32(hdr + 4, be), 0, be);
}

/// P21: EXIF ISO speed for the decisional state packet. ISOSpeedRatings is an
/// array in EXIF 2.3+, PhotographicSensitivity a scalar in newer cameras; the
/// first numeric value wins and 0 means "not present", never a made-up sentinel.
static int32_t capture_iso(const std::string& path) {
  int32_t iso = 0;
  @autoreleasepool {
    NSURL* url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:path.c_str()]];
    CGImageSourceRef src = CGImageSourceCreateWithURL((__bridge CFURLRef)url, nullptr);
    if (src) {
      CFDictionaryRef props = CGImageSourceCopyPropertiesAtIndex(src, 0, nullptr);
      if (props) {
        NSDictionary* ns = (__bridge NSDictionary*)props;
        NSDictionary* exif = ns[(id)kCGImagePropertyExifDictionary];
        if ([exif isKindOfClass:[NSDictionary class]]) {
          auto take = [&](id v) {
            if (iso > 0) return;
            if ([v isKindOfClass:[NSArray class]] && [(NSArray*)v count] > 0) v = [(NSArray*)v firstObject];
            if (![v isKindOfClass:[NSNumber class]]) return;
            const double d = [(NSNumber*)v doubleValue];
            if (!std::isfinite(d) || d < 1.0) return;
            iso = int32_t(std::min(1000000.0, std::floor(d + 0.5)));
          };
          take(exif[(id)kCGImagePropertyExifISOSpeedRatings]);
          take(exif[@"PhotographicSensitivity"]);
        }
        CFRelease(props);
      }
      CFRelease(src);
    }
  }
  if (iso <= 0) iso = tiff_ifd0_iso(path);
  return iso;
}

/// P21: 64-bit difference hash — a 9x8 grayscale grid compared column to column,
/// one bit per pair, row-major from bit 0. Only decoded pixels feed it.
static uint64_t compute_dhash_from_luma(const std::vector<float>& luma, uint32_t w, uint32_t h) {
  if (w == 0 || h == 0 || luma.size() < size_t(w) * h) return 0;
  float grid[8][9] = {};
  for (int gy = 0; gy < 8; ++gy) {
    const uint32_t py = std::min(h - 1, uint32_t((double(gy) + 0.5) * double(h) / 8.0));
    for (int gx = 0; gx < 9; ++gx) {
      const uint32_t px = std::min(w - 1, uint32_t((double(gx) + 0.5) * double(w) / 9.0));
      grid[gy][gx] = luma[size_t(py) * w + px];
    }
  }
  uint64_t hash = 0;
  for (int gy = 0; gy < 8; ++gy) {
    for (int gx = 0; gx < 8; ++gx) {
      if (grid[gy][gx] > grid[gy][gx + 1]) hash |= (uint64_t(1) << (gy * 8 + gx));
    }
  }
  return hash;
}

// Burst grouping identical to VelocityShootPrototype.swift: sort by capture
// timestamp, then start a new burst whenever the gap exceeds 2.0 seconds.
static std::vector<std::string> assign_burst_ids(const std::vector<std::string>& paths) {
  struct Entry {
    size_t idx;
    double ts;
  };
  std::vector<Entry> order;
  order.reserve(paths.size());
  for (size_t i = 0; i < paths.size(); ++i) order.push_back({i, capture_epoch_seconds(paths[i])});
  std::stable_sort(order.begin(), order.end(), [&](const Entry& a, const Entry& b) {
    if (a.ts != b.ts) return a.ts < b.ts;
    return paths[a.idx] < paths[b.idx];
  });
  std::vector<std::string> ids(paths.size());
  int burst = 0;
  double last_ts = 0.0;
  bool first = true;
  for (const auto& e : order) {
    // A missing timestamp must not swallow the next real burst: only group
    // timestamped neighbours; files without any timestamp start a new burst.
    if (first || e.ts <= 0.0 || last_ts <= 0.0 || (e.ts - last_ts) > 2.0) ++burst;
    std::ostringstream os;
    os << "burst_" << std::setw(3) << std::setfill('0') << burst;
    ids[e.idx] = os.str();
    last_ts = e.ts;
    first = false;
  }
  return ids;
}

// Fast RGBA8 preview loader supporting BOTH RAW (via extract_embedded_preview) and RGB (via ImageIO)
static bool load_fast_rgba8(const std::string& path,
                            uint32_t max_dim,
                            std::vector<uint8_t>& out_rgba,
                            uint32_t& out_w,
                            uint32_t& out_h) {
  PreviewThumb thumb;
  if (extract_embedded_preview(path, max_dim, thumb) && !thumb.rgba.empty()) {
    out_rgba = std::move(thumb.rgba);
    out_w = thumb.width;
    out_h = thumb.height;
    return true;
  }
  @autoreleasepool {
    NSURL* url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:path.c_str()]];
    CGImageSourceRef src = CGImageSourceCreateWithURL((__bridge CFURLRef)url, nullptr);
    if (!src) return false;
    NSDictionary* opts = @{
      (id)kCGImageSourceCreateThumbnailFromImageAlways : @YES,
      (id)kCGImageSourceThumbnailMaxPixelSize : @(max_dim),
      (id)kCGImageSourceCreateThumbnailWithTransform : @YES,
    };
    CGImageRef img = CGImageSourceCreateThumbnailAtIndex(src, 0, (__bridge CFDictionaryRef)opts);
    CFRelease(src);
    if (!img) return false;
    out_w = uint32_t(CGImageGetWidth(img));
    out_h = uint32_t(CGImageGetHeight(img));
    out_rgba.assign(size_t(out_w) * out_h * 4, 0);
    CGColorSpaceRef cs = CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
    CGContextRef ctx = CGBitmapContextCreate(
        out_rgba.data(), out_w, out_h, 8, size_t(out_w) * 4, cs, kRgba8BitmapInfo);
    CGColorSpaceRelease(cs);
    if (!ctx) { CGImageRelease(img); return false; }
    CGContextDrawImage(ctx, CGRectMake(0, 0, out_w, out_h), img);
    CGContextRelease(ctx);
    CGImageRelease(img);
    return out_w > 0 && out_h > 0;
  }
}

// sRGB <-> Linear helpers
static inline float srgb_to_lin(float c) {
  c = std::clamp(c, 0.0f, 1.0f);
  return (c <= 0.04045f) ? (c / 12.92f) : std::pow((c + 0.055f) / 1.055f, 2.4f);
}

// Exact sRGB -> CIE Lab (D65)
static inline void srgb_to_lab(float r8, float g8, float b8, float& L, float& a, float& b) {
  float r = srgb_to_lin(r8), g = srgb_to_lin(g8), bl = srgb_to_lin(b8);
  float X = (0.4124564f * r + 0.3575761f * g + 0.1804375f * bl) / 0.95047f;
  float Y = (0.2126729f * r + 0.7151522f * g + 0.0721750f * bl) / 1.00000f;
  float Z = (0.0193339f * r + 0.1191920f * g + 0.9503041f * bl) / 1.08883f;
  auto f = [](float t) {
    return (t > 0.008856f) ? std::cbrt(t) : (7.787f * t + 16.0f / 116.0f);
  };
  float fx = f(X), fy = f(Y), fz = f(Z);
  L = 116.0f * fy - 16.0f;
  a = 500.0f * (fx - fy);
  b = 200.0f * (fy - fz);
}

// Exact CIE DE2000 perceptual color difference (Sharma, Wu, Dalal 2005)
static inline float cie_de2000(float L1, float a1, float b1, float L2, float a2, float b2) {
  constexpr float kPi = 3.14159265358979323846f;
  constexpr float kRad = kPi / 180.0f;
  constexpr float kDeg = 180.0f / kPi;
  float C1 = std::sqrt(a1 * a1 + b1 * b1);
  float C2 = std::sqrt(a2 * a2 + b2 * b2);
  float Cbar = 0.5f * (C1 + C2);
  float Cbar7 = std::pow(Cbar, 7.0f);
  float G = 0.5f * (1.0f - std::sqrt(Cbar7 / (Cbar7 + 6103515625.0f)));  // 25^7
  float a1p = (1.0f + G) * a1, a2p = (1.0f + G) * a2;
  float C1p = std::sqrt(a1p * a1p + b1 * b1);
  float C2p = std::sqrt(a2p * a2p + b2 * b2);
  auto hp = [&](float ap, float b) {
    if (std::fabs(ap) < 1e-6f && std::fabs(b) < 1e-6f) return 0.0f;
    float h = std::atan2(b, ap) * kDeg;
    return (h < 0.0f) ? (h + 360.0f) : h;
  };
  float h1p = hp(a1p, b1), h2p = hp(a2p, b2);
  float dLp = L2 - L1;
  float dCp = C2p - C1p;
  float dhp = 0.0f;
  if (C1p * C2p > 1e-6f) {
    float dh = h2p - h1p;
    if (dh > 180.0f) dh -= 360.0f;
    else if (dh < -180.0f) dh += 360.0f;
    dhp = dh;
  }
  float dHp = 2.0f * std::sqrt(C1p * C2p) * std::sin(0.5f * dhp * kRad);
  float Lbarp = 0.5f * (L1 + L2);
  float Cbarp = 0.5f * (C1p + C2p);
  float hbarp = h1p + h2p;
  if (C1p * C2p > 1e-6f) {
    if (std::fabs(h1p - h2p) <= 180.0f) hbarp = 0.5f * (h1p + h2p);
    else if (h1p + h2p < 360.0f) hbarp = 0.5f * (h1p + h2p + 360.0f);
    else hbarp = 0.5f * (h1p + h2p - 360.0f);
  }
  float T = 1.0f - 0.17f * std::cos((hbarp - 30.0f) * kRad)
                 + 0.24f * std::cos((2.0f * hbarp) * kRad)
                 + 0.32f * std::cos((3.0f * hbarp + 6.0f) * kRad)
                 - 0.20f * std::cos((4.0f * hbarp - 63.0f) * kRad);
  float dTheta = 30.0f * std::exp(-std::pow((hbarp - 275.0f) / 25.0f, 2.0f));
  float Cbarp7 = std::pow(Cbarp, 7.0f);
  float RC = 2.0f * std::sqrt(Cbarp7 / (Cbarp7 + 6103515625.0f));
  float Lm50 = (Lbarp - 50.0f) * (Lbarp - 50.0f);
  float SL = 1.0f + (0.015f * Lm50) / std::sqrt(20.0f + Lm50);
  float SC = 1.0f + 0.045f * Cbarp;
  float SH = 1.0f + 0.015f * Cbarp * T;
  float RT = -std::sin(2.0f * dTheta * kRad) * RC;
  float tL = dLp / SL, tC = dCp / SC, tH = dHp / SH;
  return std::sqrt(std::max(0.0f, tL * tL + tC * tC + tH * tH + RT * tC * tH));
}

// Robust RMS Laplacian inside a normalized ROI (top-30% sharpest tiles). The
// return value is a continuous raw metric: the 0..100 mapping lives in
// sharpness_to_score() so focus ranking never saturates on typical detail.
static float compute_roi_rms_lap(const std::vector<float>& luma,
                                 uint32_t w,
                                 uint32_t h,
                                 float nx0, float ny0, float nx1, float ny1) {
  int x0 = std::max(1, int(nx0 * float(w)));
  int y0 = std::max(1, int(ny0 * float(h)));
  int x1 = std::min(int(w) - 2, int(nx1 * float(w)));
  int y1 = std::min(int(h) - 2, int(ny1 * float(h)));
  if (x1 <= x0 || y1 <= y0) return 0.0f;

  // Divide ROI into 4x4 tiles and take mean of top 30% sharpest tiles (robust to bokeh!)
  std::vector<float> tile_vars;
  const int tw = std::max(4, (x1 - x0) / 4);
  const int th = std::max(4, (y1 - y0) / 4);
  for (int ty = y0; ty < y1; ty += th) {
    for (int tx = x0; tx < x1; tx += tw) {
      int ex = std::min(x1, tx + tw);
      int ey = std::min(y1, ty + th);
      double sum = 0.0, sum2 = 0.0;
      int cnt = 0;
      for (int y = ty; y < ey; ++y) {
        for (int x = tx; x < ex; ++x) {
          float c = luma[size_t(y) * w + x];
          float lap = -4.0f * c
              + luma[size_t(y) * w + (x - 1)]
              + luma[size_t(y) * w + (x + 1)]
              + luma[size_t(y - 1) * w + x]
              + luma[size_t(y + 1) * w + x];
          sum += lap;
          sum2 += double(lap) * double(lap);
          ++cnt;
        }
      }
      if (cnt > 4) {
        double mean = sum / cnt;
        double var = std::max(0.0, sum2 / cnt - mean * mean);
        tile_vars.push_back(float(std::sqrt(var)));
      }
    }
  }
  if (tile_vars.empty()) return 0.0f;
  std::sort(tile_vars.begin(), tile_vars.end(), std::greater<float>());
  size_t keep = std::max<size_t>(1, tile_vars.size() / 3);
  float acc = 0.0f;
  for (size_t i = 0; i < keep; ++i) acc += tile_vars[i];
  return acc / float(keep);
}

// Smooth, asymptotic, non-saturating map: sharp RAWs land in 65..95, soft ones
// in ~15..55, and the score keeps a non-zero derivative even at the top end.
// half_point is calibrated on real RAW previews (RMS Laplacian ~0.05-0.35).
static inline float sharpness_to_score(float raw) {
  constexpr float kHalfPoint = 0.055f;
  const float x = std::max(0.0f, raw);
  return 100.0f * x / (x + kHalfPoint);
}

// No-face frames: weighted multi-ROI statistic (center + rule-of-thirds) so a
// single sharp object in a corner cannot dominate the whole frame. The center
// carries the weight the old default [0.15,0.85] ROI implicitly had.
static float compute_frame_raw_sharpness(const std::vector<float>& luma, uint32_t w, uint32_t h) {
  const float center = compute_roi_rms_lap(luma, w, h, 0.28f, 0.28f, 0.72f, 0.72f);
  const float tl = compute_roi_rms_lap(luma, w, h, 0.05f, 0.05f, 0.45f, 0.45f);
  const float tr = compute_roi_rms_lap(luma, w, h, 0.55f, 0.05f, 0.95f, 0.45f);
  const float bl = compute_roi_rms_lap(luma, w, h, 0.05f, 0.55f, 0.45f, 0.95f);
  const float br = compute_roi_rms_lap(luma, w, h, 0.55f, 0.55f, 0.95f, 0.95f);
  return 0.40f * center + 0.15f * (tl + tr + bl + br);
}

/// P21 Wave 3: JPEG (q=0.72, the quality the decisional helper thumbnail always
/// used) of an RGBA8 buffer already in memory, shrunk to `long_side` on the long edge
/// and never enlarged. `out_long_side` is the long edge the packet really carries.
static std::string encode_rgba8_jpeg_base64(const uint8_t* rgba, uint32_t w, uint32_t h,
                                            uint32_t long_side, uint32_t& out_long_side) {
  out_long_side = 0;
  std::string out;
  if (!rgba || w == 0 || h == 0 || long_side == 0) return out;
  @autoreleasepool {
    CGColorSpaceRef cs = CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
    if (!cs) return out;
    CGDataProviderRef prov =
        CGDataProviderCreateWithData(nullptr, rgba, size_t(w) * h * 4, nullptr);
    CGImageRef src = prov ? CGImageCreate(w, h, 8, 32, size_t(w) * 4, cs, kRgba8BitmapInfo,
                                          prov, nullptr, false, kCGRenderingIntentDefault)
                          : nullptr;
    if (prov) CGDataProviderRelease(prov);
    if (!src) { CGColorSpaceRelease(cs); return out; }

    CGImageRef packet = src;
    CGContextRef ctx = nullptr;
    const uint32_t long_edge = std::max(w, h);
    if (long_edge > long_side) {
      const double scale = double(long_side) / double(long_edge);
      const uint32_t tw = std::max(1u, uint32_t(std::lround(double(w) * scale)));
      const uint32_t th = std::max(1u, uint32_t(std::lround(double(h) * scale)));
      ctx = CGBitmapContextCreate(nullptr, tw, th, 8, size_t(tw) * 4, cs, kRgba8BitmapInfo);
      if (ctx) {
        CGContextSetInterpolationQuality(ctx, kCGInterpolationHigh);
        CGContextDrawImage(ctx, CGRectMake(0.0, 0.0, double(tw), double(th)), src);
        CGImageRef shrunk = CGBitmapContextCreateImage(ctx);
        if (shrunk) {
          packet = shrunk;
          out_long_side = std::max(tw, th);
        }
      }
    } else {
      out_long_side = long_edge;
    }

    NSMutableData* data = [NSMutableData data];
    CGImageDestinationRef dest = CGImageDestinationCreateWithData(
        (__bridge CFMutableDataRef)data, CFSTR("public.jpeg"), 1, nullptr);
    if (dest) {
      NSDictionary* jopts = @{ (id)kCGImageDestinationLossyCompressionQuality : @0.72 };
      CGImageDestinationAddImage(dest, packet, (__bridge CFDictionaryRef)jopts);
      if (CGImageDestinationFinalize(dest)) {
        // SAFETY: base64EncodedStringWithOptions may return nil, and UTF8String may
        // SAFETY: yield nullptr; never construct std::string from a null pointer.
        NSString* b64 = [(NSData*)data base64EncodedStringWithOptions:0];
        const char* utf8 = b64 ? [b64 UTF8String] : nullptr;
        if (utf8) out = std::string(utf8);
      }
      CFRelease(dest);
    }
    if (packet != src) CGImageRelease(packet);
    CGImageRelease(src);
    if (ctx) CGContextRelease(ctx);
    CGColorSpaceRelease(cs);
  }
  if (out.empty()) out_long_side = 0;
  return out;
}

static CullResult analyze_one_cull(const std::string& path, uint32_t thumb_long_side = 0,
                                   std::string* out_thumb_b64 = nullptr,
                                   uint32_t* out_thumb_long_side = nullptr) {
  CullResult r;
  r.path = path;
  const double t0 = now_ms();
  const double c0 = thread_cpu_ms();

  std::vector<uint8_t> rgba;
  uint32_t w = 0, h = 0;
  if (!load_fast_rgba8(path, 384, rgba, w, h)) {
    // An undecodable RAW must name itself: camera identity + compression tag from
    // a metadata-only probe, so a shooter can tell "this camera's compression is
    // not supported yet" from "this file is corrupt".
    const std::string diag = diagnose_raw_file(path);
    r.error = diag.empty() ? std::string("Failed to decode preview for culling") : diag;
    r.wall_ms = now_ms() - t0;
    r.cpu_ms = thread_cpu_ms() - c0;
    r.ms = r.cpu_ms > 0.0 ? r.cpu_ms : r.wall_ms;
    return r;
  }
  r.ok = true;
  r.backend = "imageio-rgb";
  r.thumb_w = w;
  r.thumb_h = h;
  r.timestamp_sec = capture_epoch_seconds(path);
  r.iso = capture_iso(path);

  const size_t n = size_t(w) * h;
  std::vector<float> luma(n);
  uint32_t hist[256] = {};
  double sum_l = 0.0, sum_r = 0.0, sum_g = 0.0, sum_b = 0.0;
  uint64_t clip_hi = 0, clip_lo = 0, wb_cnt = 0;

  for (size_t i = 0; i < n; ++i) {
    float rf = rgba[i * 4 + 0] / 255.0f;
    float gf = rgba[i * 4 + 1] / 255.0f;
    float bf = rgba[i * 4 + 2] / 255.0f;
    float y = 0.2126f * rf + 0.7152f * gf + 0.0722f * bf;
    luma[i] = y;
    sum_l += y;
    int bin = std::clamp(int(y * 255.0f + 0.5f), 0, 255);
    hist[bin]++;
    if (y > 0.985f) clip_hi++;
    if (y < 0.015f) clip_lo++;
    if (y > 0.12f && y < 0.88f) {
      sum_r += rf;
      sum_g += gf;
      sum_b += bf;
      wb_cnt++;
    }
  }

  r.dhash_64 = compute_dhash_from_luma(luma, w, h);
  r.has_dhash = true;

  r.mean_luma = float(sum_l / double(n));
  r.clip_hi_pct = float(100.0 * double(clip_hi) / double(n));
  r.clip_lo_pct = float(100.0 * double(clip_lo) / double(n));

  auto quantile = [&](double q) -> float {
    uint64_t target = uint64_t(q * double(n));
    uint64_t acc = 0;
    for (int i = 0; i < 256; ++i) {
      acc += hist[i];
      if (acc >= target) return float(i) / 255.0f;
    }
    return 1.0f;
  };
  r.p05_luma = quantile(0.05);
  r.p50_luma = quantile(0.50);
  r.p95_luma = quantile(0.95);

  float lin_lo = std::max(1e-4f, srgb_to_lin(r.p05_luma));
  float lin_hi = std::max(lin_lo * 1.1f, srgb_to_lin(r.p95_luma));
  r.dynamic_range_stops = std::log2(lin_hi / lin_lo);

  // Suggested EV to center median keytone around ~0.46 sRGB (~0.18 linear)
  float target_l = 0.46f;
  float cur_lin = std::max(0.005f, srgb_to_lin(r.p50_luma));
  r.suggested_ev = std::clamp(std::log2(srgb_to_lin(target_l) / cur_lin), -2.5f, 2.5f);
  if (r.clip_hi_pct > 3.0f && r.suggested_ev > 0.0f) r.suggested_ev *= 0.35f;

  if (wb_cnt > 100 && sum_r > 1.0 && sum_b > 1.0) {
    r.suggested_wb_r = std::clamp(float(sum_g / sum_r), 0.75f, 1.35f);
    r.suggested_wb_b = std::clamp(float(sum_g / sum_b), 0.75f, 1.35f);
  }

  // Vision ANE Face & Eye-Openness Detection (blink + eye-ROI sharpness!)
  float eye_roi_x0 = 0.15f, eye_roi_y0 = 0.15f, eye_roi_x1 = 0.85f, eye_roi_y1 = 0.85f;
  @autoreleasepool {
    CGColorSpaceRef cs = CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
    CGDataProviderRef prov = CGDataProviderCreateWithData(nullptr, rgba.data(), rgba.size(), nullptr);
    CGImageRef cg = CGImageCreate(w, h, 8, 32, size_t(w) * 4, cs, kRgba8BitmapInfo,
                                  prov, nullptr, false, kCGRenderingIntentDefault);
    CGDataProviderRelease(prov);
    CGColorSpaceRelease(cs);
    if (cg) {
      VNImageRequestHandler* handler = [[VNImageRequestHandler alloc] initWithCGImage:cg options:@{}];
      VNDetectFaceLandmarksRequest* faceReq = [[VNDetectFaceLandmarksRequest alloc] init];
      NSError* ferr = nil;
      if ([handler performRequests:@[ faceReq ] error:&ferr] && faceReq.results.count > 0) {
        r.face_count = int32_t(faceReq.results.count);
        std::vector<float> ears;
        // WHY: Vision does not guarantee result order (equal-confidence faces
        // WHY: flip pass-to-pass, cold or warm), so firstObject made the
        // WHY: subject box and eye ROI a coin flip between faces. Pick the
        // WHY: primary deterministically instead: confidence, then area,
        // WHY: then box position, all independent of Vision's ordering.
        // WHY: a NaN confidence, origin or size is refused before it can
        // WHY: poison a lane, and the ranking below is the exact tuple
        // WHY: (confidence, area, -x, -y, width, height), a strict total
        // WHY: order, so the winner cannot depend on Vision's ordering.
        VNFaceObservation* primary = nullptr;
        float best_conf = -1.0f;
        float best_area = -1.0f;
        float best_x = 0.0f, best_y = 0.0f, best_w = 0.0f, best_h = 0.0f;
        for (VNFaceObservation* f in faceReq.results) {
          const CGRect fb = f.boundingBox;  // Vision origin is bottom-left
          const float fw = float(fb.size.width), fh = float(fb.size.height);
          const float fx = float(fb.origin.x), fy = float(fb.origin.y);
          const float conf = float(f.confidence);
          if (!p26_ordering::vision_box_rankable(conf, fx, fy, fw, fh)) continue;
          const float area = fw * fh;
          const bool better =
              primary == nullptr ||
              p26_ordering::vision_box_better(conf, area, fx, fy, fw, fh, best_conf, best_area,
                                              best_x, best_y, best_w, best_h);
          if (!better) continue;
          primary = f;
          best_conf = conf;
          best_area = area;
          best_x = fx;
          best_y = fy;
          best_w = fw;
          best_h = fh;
        }
        CGRect bb = CGRectZero;
        if (primary == nullptr) primary = faceReq.results.firstObject;
        if (primary != nullptr) bb = primary.boundingBox;
        // WHY: an all-non-finite face set still falls back to firstObject, whose box
        // WHY: may be NaN, so the eye ROI keeps its sane defaults rather than clamping
        // WHY: a non-finite box (std::clamp on NaN is undefined).
        const float bb_x = float(bb.origin.x), bb_y = float(bb.origin.y);
        const float bb_w = float(bb.size.width), bb_h = float(bb.size.height);
        if (std::isfinite(bb_x) && std::isfinite(bb_y) && std::isfinite(bb_w) &&
            std::isfinite(bb_h)) {
          eye_roi_x0 = std::clamp(float(bb.origin.x), 0.0f, 0.95f);
          eye_roi_x1 = std::clamp(float(bb.origin.x + bb.size.width), eye_roi_x0 + 0.05f, 1.0f);
          eye_roi_y0 = std::clamp(float(1.0 - (bb.origin.y + bb.size.height)), 0.0f, 0.95f);
          eye_roi_y1 = std::clamp(float(1.0 - bb.origin.y), eye_roi_y0 + 0.05f, 1.0f);
        }
        // WHY: Vision's origin is bottom-left, the crop generator wants top-left x,y,w,h.
        const float sb_w = float(bb.size.width), sb_h = float(bb.size.height);
        if (p26_ordering::subject_box_usable(bb_x, bb_y, sb_w, sb_h)) {
          r.has_subject_box = true;
          r.subject_box[0] = std::clamp(float(bb.origin.x), 0.0f, 1.0f);
          r.subject_box[1] = std::clamp(float(1.0 - (bb.origin.y + bb.size.height)), 0.0f, 1.0f);
          r.subject_box[2] = std::clamp(sb_w, 0.0f, 1.0f);
          r.subject_box[3] = std::clamp(sb_h, 0.0f, 1.0f);
        }

        for (VNFaceObservation* f in faceReq.results) {
          for (VNFaceLandmarkRegion2D* eye in @[ f.landmarks.leftEye ?: (id)[NSNull null],
                                                 f.landmarks.rightEye ?: (id)[NSNull null] ]) {
            if (![eye isKindOfClass:[VNFaceLandmarkRegion2D class]] || eye.pointCount < 4) continue;
            const CGPoint* pts = eye.normalizedPoints;
            float minx = 1e9f, maxx = -1e9f, miny = 1e9f, maxy = -1e9f;
            for (NSUInteger k = 0; k < eye.pointCount; ++k) {
              minx = std::min(minx, float(pts[k].x));
              maxx = std::max(maxx, float(pts[k].x));
              miny = std::min(miny, float(pts[k].y));
              maxy = std::max(maxy, float(pts[k].y));
            }
            float ear = (maxy - miny) / std::max(1e-4f, maxx - minx);
            ears.push_back(ear);
          }
        }
        if (!ears.empty()) {
          r.eyes_detected_count = int32_t(ears.size());
          float min_ear = 1.0f;
          for (float ear : ears) min_ear = std::min(min_ear, ear);
          r.min_eye_aspect_ratio = min_ear;
          // Smooth EAR -> closed confidence: 0 at >= 0.16 (open), 1 at <= 0.08.
          auto smoothstep = [](float e0, float e1, float x) {
            const float t = std::clamp((x - e0) / (e1 - e0), 0.0f, 1.0f);
            return t * t * (3.0f - 2.0f * t);
          };
          float conf_sum = 0.0f;
          int32_t clearly_closed = 0;
          for (float ear : ears) {
            const float c = 1.0f - smoothstep(0.08f, 0.16f, ear);
            conf_sum += c;
            if (c >= 0.75f) ++clearly_closed;  // ~EAR <= 0.10
          }
          r.eyes_closed_count = clearly_closed;
          r.eye_closed_confidence = conf_sum / float(ears.size());
          r.eyes_open = !(r.face_count == 1 && clearly_closed * 2 > int32_t(ears.size()));
        }
      }
      CGImageRelease(cg);
    }
  }

  /// P21: horizon tilt (VNDetectHorizonRequest) and, for frames without a face,
  /// the Vision attention saliency box. Both run in their own handler so a failed
  /// or unsupported request leaves the deterministic telemetry untouched.
  {
    @autoreleasepool {
      CGColorSpaceRef hcs = CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
      CGDataProviderRef hprov = CGDataProviderCreateWithData(nullptr, rgba.data(), rgba.size(), nullptr);
      CGImageRef hcg = CGImageCreate(w, h, 8, 32, size_t(w) * 4, hcs, kRgba8BitmapInfo,
                                     hprov, nullptr, false, kCGRenderingIntentDefault);
      CGDataProviderRelease(hprov);
      CGColorSpaceRelease(hcs);
      if (hcg) {
        VNImageRequestHandler* hhandler = [[VNImageRequestHandler alloc] initWithCGImage:hcg options:@{}];
        VNDetectHorizonRequest* horizonReq = [[VNDetectHorizonRequest alloc] init];
        NSError* herr = nil;
        if ([hhandler performRequests:@[ horizonReq ] error:&herr] && horizonReq.results.count > 0) {
          VNHorizonObservation* obs = horizonReq.results.firstObject;
          const float deg = float(double(obs.angle) * 180.0 / 3.14159265358979323846);
          if (std::isfinite(deg)) r.horizon_angle_deg = std::clamp(deg, -45.0f, 45.0f);
        }
        if (!r.has_subject_box) {
          VNGenerateAttentionBasedSaliencyImageRequest* salReq =
              [[VNGenerateAttentionBasedSaliencyImageRequest alloc] init];
          NSError* serr = nil;
          if ([hhandler performRequests:@[ salReq ] error:&serr] && salReq.results.count > 0) {
            VNSaliencyImageObservation* obs = salReq.results.firstObject;
            // WHY: salientObjects order is not guaranteed either, so an exact
            // WHY: area tie must not let Vision's ordering pick the subject
            // WHY: box. Largest area wins; ties break on confidence, then box
            // WHY: position, then width/height, giving one box on every pass.
            float best_area = 0.0f;
            float best_conf = -1.0f;
            float best_x = 0.0f, best_y = 0.0f, best_w = 0.0f, best_h = 0.0f;
            CGRect best_box = CGRectZero;
            bool have_best = false;
            for (VNRectangleObservation* obj in obs.salientObjects ?: @[]) {
              const CGRect sbb = obj.boundingBox;
              const float sw = float(sbb.size.width), sh = float(sbb.size.height);
              const float sx = float(sbb.origin.x), sy = float(sbb.origin.y);
              const float conf = float(obj.confidence);
              if (!p26_ordering::vision_box_rankable(conf, sx, sy, sw, sh)) continue;
              const float area = sw * sh;
              const bool better =
                  !have_best ||
                  p26_ordering::vision_saliency_better(area, conf, sx, sy, sw, sh, best_area,
                                                       best_conf, best_x, best_y, best_w, best_h);
              if (!better) continue;
              have_best = true;
              best_area = area;
              best_conf = conf;
              best_x = sx;
              best_y = sy;
              best_w = sw;
              best_h = sh;
              best_box = sbb;
            }
            if (have_best) {
              r.has_subject_box = true;
              r.subject_box[0] = std::clamp(float(best_box.origin.x), 0.0f, 1.0f);
              r.subject_box[1] = std::clamp(float(1.0 - (best_box.origin.y + best_box.size.height)), 0.0f, 1.0f);
              r.subject_box[2] = std::clamp(float(best_box.size.width), 0.0f, 1.0f);
              r.subject_box[3] = std::clamp(float(best_box.size.height), 0.0f, 1.0f);
            }
          }
        }
        CGImageRelease(hcg);
      }
    }
  }

  // Focus: eye/face ROI when Vision found a subject, otherwise a weighted
  // multi-ROI statistic (center + rule-of-thirds) for no-face frames.
  if (r.face_count > 0) {
    r.raw_sharpness = compute_roi_rms_lap(luma, w, h, eye_roi_x0, eye_roi_y0, eye_roi_x1, eye_roi_y1);
  } else {
    r.raw_sharpness = compute_frame_raw_sharpness(luma, w, h);
  }
  r.focus_sharpness = sharpness_to_score(r.raw_sharpness);

  // Composite cull score & reject reasons
  float exp_pen = 0.0f;
  if (r.clip_hi_pct > 15.0f) { exp_pen += 30.0f; r.reject_reasons.push_back("overexposed"); }
  if (r.clip_lo_pct > 25.0f || r.mean_luma < 0.06f) { exp_pen += 30.0f; r.reject_reasons.push_back("underexposed"); }

  // B8: only a single, clearly-closed-face frame is a hard reject. Group shots
  // and borderline single-face blinks become review suspects (never -35).
  const bool has_eye_data = r.eyes_detected_count > 0;
  const bool majority_closed = has_eye_data && r.eyes_closed_count * 2 > r.eyes_detected_count;
  const bool borderline_ear = has_eye_data && r.min_eye_aspect_ratio < 0.16f;
  if (r.face_count == 1 && majority_closed) {
    exp_pen += 35.0f;
    r.reject_reasons.push_back("closed_eyes");
  } else if (has_eye_data && borderline_ear &&
             (r.face_count > 1 || r.min_eye_aspect_ratio >= 0.10f)) {
    r.suspect_reasons.push_back("closed_eyes_suspect");
  } else if (has_eye_data && r.eyes_closed_count > 0 && r.face_count > 1) {
    r.suspect_reasons.push_back("closed_eyes_suspect");
  }

  if (r.focus_sharpness < 14.0f) { exp_pen += 35.0f; r.reject_reasons.push_back("blurry"); }

  // Exposure quality keeps well-exposed soft frames from being promoted by a
  // flat +10, while still rewarding clean highlight/shadow rendering.
  float exposure_quality = 100.0f;
  exposure_quality -= std::min(60.0f, r.clip_hi_pct * 2.0f);
  exposure_quality -= std::min(60.0f, r.clip_lo_pct * 2.0f);
  exposure_quality -= std::min(60.0f, std::fabs(r.suggested_ev) * 22.0f);
  exposure_quality = std::clamp(exposure_quality, 0.0f, 100.0f);
  const float dr_bonus = std::clamp((r.dynamic_range_stops - 2.0f) * 2.0f, 0.0f, 10.0f);
  r.cull_score = std::clamp(r.focus_sharpness * 0.70f + exposure_quality * 0.22f + dr_bonus - exp_pen,
                            0.0f, 100.0f);

  if (!r.reject_reasons.empty() || r.cull_score < 35.0f) r.pick_flag = "reject";
  else if (!r.suspect_reasons.empty()) r.pick_flag = "review";
  else if (r.cull_score >= 75.0f) r.pick_flag = "pick";
  else r.pick_flag = "review";

  /// P21 Wave 3: the decisional helper's JPEG is encoded from the preview buffer this
  /// frame already decoded, so a cull never opens or decodes the RAW a second time.
  if (thumb_long_side > 0 && out_thumb_b64 != nullptr) {
    uint32_t edge = 0;
    *out_thumb_b64 = encode_rgba8_jpeg_base64(rgba.data(), w, h, thumb_long_side, edge);
    if (out_thumb_long_side != nullptr) *out_thumb_long_side = edge;
  }

  r.wall_ms = now_ms() - t0;
  r.cpu_ms = thread_cpu_ms() - c0;
  r.ms = r.cpu_ms > 0.0 ? r.cpu_ms : r.wall_ms;
  return r;
}

// Perceptual Lab signature + normalized distribution histograms for Zero-Drift Match Look
struct LabSig {
  float L_q[5] = {0, 0, 0, 0, 0};       // p05, p25, p50, p75, p95
  float sh_a = 0, sh_b = 0;             // bottom 25% tonal tertile chromaticity
  float mid_a = 0, mid_b = 0;           // middle 50% tonal tertile chromaticity
  float hi_a = 0, hi_b = 0;             // top 25% tonal tertile chromaticity
  float mean_C = 0.0f;                  // mean chroma sqrt(a^2+b^2)
  float sector_C[8] = {};               // 8 hue sectors (45 deg each)
  float L_norm_hist[16] = {};           // z-scored L* shape histogram (exposure-invariant!)
  float hue_norm_hist[8] = {};          // WB-centered hue-chroma distribution
  float chroma_spread = 0.0f;           // std of chroma across scene
};

static LabSig extract_lab_sig_rgba8(const uint8_t* rgba, uint32_t w, uint32_t h) {
  LabSig s;
  if (!rgba || w == 0 || h == 0) return s;
  const uint32_t stride = std::max(1u, uint32_t(std::sqrt(double(w) * h / 4096.0)));
  std::vector<float> Ls, As, Bs, Cs;
  Ls.reserve(4500); As.reserve(4500); Bs.reserve(4500); Cs.reserve(4500);

  double sa = 0, sb = 0, sc = 0;
  double ma = 0, mb = 0, mc = 0;
  double ha = 0, hb = 0, hc = 0;
  double sumL = 0, sumA = 0, sumB = 0, sumC = 0, sumC2 = 0;
  double secC[8] = {}, secN[8] = {};

  for (uint32_t y = 0; y < h; y += stride) {
    for (uint32_t x = 0; x < w; x += stride) {
      size_t idx = (size_t(y) * w + x) * 4;
      float L, a, b;
      srgb_to_lab(rgba[idx + 0] / 255.0f, rgba[idx + 1] / 255.0f, rgba[idx + 2] / 255.0f, L, a, b);
      float C = std::sqrt(a * a + b * b);
      Ls.push_back(L); As.push_back(a); Bs.push_back(b); Cs.push_back(C);
      sumL += L; sumA += a; sumB += b; sumC += C; sumC2 += double(C) * C;
      if (C > 4.0f) {
        float ang = std::atan2(b, a) * (180.0f / 3.14159265f);
        if (ang < 0.0f) ang += 360.0f;
        int sec = std::clamp(int(ang / 45.0f), 0, 7);
        secC[sec] += C;
        secN[sec] += 1.0;
      }
    }
  }
  const size_t n = Ls.size();
  if (n == 0) return s;

  const float meanL = float(sumL / double(n));
  const float meanA = float(sumA / double(n));
  const float meanB = float(sumB / double(n));
  s.mean_C = float(sumC / double(n));
  s.chroma_spread = float(std::sqrt(std::max(0.0, sumC2 / double(n) - double(s.mean_C) * s.mean_C)));

  double varL = 0.0;
  for (float L : Ls) varL += double(L - meanL) * (L - meanL);
  const float stdL = std::max(4.0f, float(std::sqrt(varL / double(n))));

  double hsum = 0.0;
  for (size_t i = 0; i < n; ++i) {
    float z = (Ls[i] - meanL) / stdL;
    int lb = std::clamp(int((z + 2.5f) / 5.0f * 16.0f), 0, 15);
    s.L_norm_hist[lb] += 1.0f;

    float da = As[i] - meanA;
    float db = Bs[i] - meanB;
    float dc = std::sqrt(da * da + db * db);
    if (dc > 2.5f) {
      float ang = std::atan2(db, da) * (180.0f / 3.14159265f);
      if (ang < 0.0f) ang += 360.0f;
      int hb_i = std::clamp(int(ang / 45.0f), 0, 7);
      s.hue_norm_hist[hb_i] += dc;
      hsum += dc;
    }
  }
  for (int i = 0; i < 16; ++i) s.L_norm_hist[i] /= float(n);
  if (hsum > 1e-4) {
    for (int k = 0; k < 8; ++k) s.hue_norm_hist[k] /= float(hsum);
  } else {
    for (int k = 0; k < 8; ++k) s.hue_norm_hist[k] = 0.125f;
  }

  std::vector<float> L_sorted = Ls;
  std::sort(L_sorted.begin(), L_sorted.end());
  const float qs[5] = {0.05f, 0.25f, 0.50f, 0.75f, 0.95f};
  for (int i = 0; i < 5; ++i) {
    size_t idx = std::min<size_t>(n - 1, size_t(qs[i] * float(n)));
    s.L_q[i] = L_sorted[idx];
  }
  // Smooth quantile-based tonal tertiles (never empty or discontinuous!)
  const float l_lo = s.L_q[1];
  const float l_hi = s.L_q[3];
  for (size_t i = 0; i < n; ++i) {
    if (Ls[i] <= l_lo) { sa += As[i]; sb += Bs[i]; sc += 1.0; }
    else if (Ls[i] >= l_hi) { ha += As[i]; hb += Bs[i]; hc += 1.0; }
    else { ma += As[i]; mb += Bs[i]; mc += 1.0; }
  }
  if (sc > 0) { s.sh_a = float(sa / sc); s.sh_b = float(sb / sc); }
  if (mc > 0) { s.mid_a = float(ma / mc); s.mid_b = float(mb / mc); }
  else { s.mid_a = meanA; s.mid_b = meanB; }
  if (hc > 0) { s.hi_a = float(ha / hc); s.hi_b = float(hb / hc); }
  for (int k = 0; k < 8; ++k) {
    s.sector_C[k] = (secN[k] > 5) ? float(secC[k] / secN[k]) : s.mean_C;
  }
  return s;
}

static float compute_scene_similarity(const LabSig& ref, const LabSig& cur) {
  float sim_L = 0.0f;
  for (int i = 0; i < 16; ++i) sim_L += std::min(ref.L_norm_hist[i], cur.L_norm_hist[i]);
  float sim_hue = 0.0f;
  for (int k = 0; k < 8; ++k) sim_hue += std::min(ref.hue_norm_hist[k], cur.hue_norm_hist[k]);
  // Hue-rotation-invariant palette concentration similarity (WB shifts rotate hues without changing scene palette structure!)
  std::array<float, 8> rh, ch;
  for (int k = 0; k < 8; ++k) { rh[k] = ref.hue_norm_hist[k]; ch[k] = cur.hue_norm_hist[k]; }
  std::sort(rh.begin(), rh.end());
  std::sort(ch.begin(), ch.end());
  float sim_pal = 0.0f;
  for (int k = 0; k < 8; ++k) sim_pal += std::min(rh[k], ch[k]);
  float c_lo = std::min(ref.mean_C + 3.0f, cur.mean_C + 3.0f);
  float c_hi = std::max(ref.mean_C + 3.0f, cur.mean_C + 3.0f);
  float sim_C = c_lo / std::max(c_hi, 1e-4f);
  float sp_lo = std::min(ref.chroma_spread + 2.0f, cur.chroma_spread + 2.0f);
  float sp_hi = std::max(ref.chroma_spread + 2.0f, cur.chroma_spread + 2.0f);
  float sim_sp = sp_lo / std::max(sp_hi, 1e-4f);
  return std::clamp(0.42f * sim_L + 0.16f * sim_hue + 0.14f * sim_pal + 0.16f * sim_C + 0.12f * sim_sp, 0.0f, 1.0f);
}

static float sig_de2000(const LabSig& a, const LabSig& b) {
  float d_sh = cie_de2000(a.L_q[0], a.sh_a, a.sh_b, b.L_q[0], b.sh_a, b.sh_b);
  float d_q1 = std::fabs(a.L_q[1] - b.L_q[1]);
  float d_mid = cie_de2000(a.L_q[2], a.mid_a, a.mid_b, b.L_q[2], b.mid_a, b.mid_b);
  float d_q3 = std::fabs(a.L_q[3] - b.L_q[3]);
  float d_hi = cie_de2000(a.L_q[4], a.hi_a, a.hi_b, b.L_q[4], b.hi_a, b.hi_b);
  float d_c = std::fabs(a.mean_C - b.mean_C) * 0.65f;
  return (d_sh + d_q1 + 1.5f * d_mid + d_q3 + d_hi + d_c) / 5.5f;
}

// Strict Single-Home Look Parameter Vector (optimized directly on real Metal 4 FP32 shaders!)
struct LookParams {
  float ev = 0.0f;          // Home: exposure.ev (normalize)
  float black = 0.0f;       // Home: exposure.black (normalize)
  float wb_temp = 0.0f;     // Home: channelmixerrgb CAT16 daylight-locus temperature axis (normalize/color)
  float wb_tint = 0.0f;     // Home: channelmixerrgb CAT16 orthogonal green/magenta tint axis (normalize/color)
  float sh_ev = 0.0f;       // Home: toneequal shadow bands (tone)
  float hi_ev = 0.0f;       // Home: toneequal highlight bands (tone)
  float contrast = 0.0f;    // Home: colorbalancergb.contrast ONLY (tone)
  float sat = 0.0f;         // Home: colorbalancergb.saturation_global ONLY (color)
  float sh_a = 0.0f, sh_b = 0.0f;   // Home: colorbalancergb shadows_C/H (color)
  float mid_a = 0.0f, mid_b = 0.0f; // Home: colorbalancergb midtones_C/H (color)
  float hi_a = 0.0f, hi_b = 0.0f;   // Home: colorbalancergb highlights_C/H (color)
};

static void populate_pipestate_from_look(const LookParams& p,
                                         const LabSig& ref_sig,
                                         const LabSig& cur_sig,
                                         const MatchLookOptions& opts,
                                         float color_scale,
                                         float tone_scale,
                                         PipeState& st) {
  const float imp = std::clamp(opts.impact, 0.0f, 1.25f);
  const float t_imp = imp * tone_scale;
  const float c_imp = imp * color_scale;

  // 1. Exposure (SINGLE HOME for global EV & black point — group: normalize)
  if (opts.group_normalize) {
    st.exposure.enabled = true;
    st.exposure.ev = std::clamp(p.ev * t_imp, -3.5f, 4.5f);
    st.exposure.black = std::clamp(p.black * t_imp, -0.04f, 0.05f);
    st.exposure_instances.clear();
    st.exposure_instances.push_back(st.exposure);
  } else {
    st.exposure.enabled = false;
    st.exposure.ev = 0.0f;
    st.exposure.black = 0.0f;
    st.exposure_instances.clear();
  }

  // 2. Chromatic adaptation (SINGLE HOME for global WB shift — orthogonal daylight temperature + tint!)
  if (opts.group_normalize || opts.group_color) {
    float dx = (p.wb_temp - 0.72f * p.wb_tint) * c_imp;
    float dy = (0.72f * p.wb_temp + p.wb_tint) * c_imp;
    if (std::fabs(dx) > 0.0015f || std::fabs(dy) > 0.0015f) {
      st.channelmixerrgb.enabled = true;
      st.channelmixerrgb.illuminant = 7;  // custom xy
      st.channelmixerrgb.adaptation = 1;  // CAT16
      st.channelmixerrgb.x = std::clamp(0.3127f + dx, 0.15f, 0.52f);
      st.channelmixerrgb.y = std::clamp(0.3290f + dy, 0.15f, 0.52f);
    } else {
      st.channelmixerrgb.enabled = false;
    }
  }

  // 3. Tone Equalizer (SINGLE HOME for shadow/highlight tone roll-off — group: tone)
  if (opts.group_tone) {
    float se = std::clamp(p.sh_ev * t_imp, -1.8f, 1.8f);
    float he = std::clamp(p.hi_ev * t_imp, -1.8f, 1.8f);
    if (std::fabs(se) > 0.02f || std::fabs(he) > 0.02f) {
      st.toneequal.enabled = true;
      st.toneequal.ev[0] = se * 0.70f;
      st.toneequal.ev[1] = se;
      st.toneequal.ev[2] = se * 0.65f;
      st.toneequal.ev[3] = se * 0.20f;
      st.toneequal.ev[4] = 0.0f;
      st.toneequal.ev[5] = he * 0.20f;
      st.toneequal.ev[6] = he * 0.65f;
      st.toneequal.ev[7] = he;
      st.toneequal.ev[8] = he * 0.70f;
    } else {
      st.toneequal.enabled = false;
    }
  }

  // 4. Color Balance RGB (SINGLE HOME for global contrast, global saturation, and 3-way split tint!)
  // Strictly ZERO double-stacking: vibrance=0, shadows_Y=0, highlights_Y=0, agx neutral!
  auto ab_to_ch = [&](float da, float db, float& out_C, float& out_H) {
    out_C = std::clamp(std::sqrt(da * da + db * db) * c_imp, 0.0f, 0.40f);
    float deg = std::atan2(db, da) * (180.0f / 3.14159265f);
    if (deg < 0.0f) deg += 360.0f;
    out_H = deg;
  };
  if (opts.group_tone || opts.group_color) {
    st.colorbalancergb.enabled = true;
    st.colorbalancergb.contrast = opts.group_tone ? std::clamp(p.contrast * t_imp, -0.50f, 0.80f) : 0.0f;
    st.colorbalancergb.saturation_global = opts.group_color ? std::clamp(p.sat * c_imp, -0.50f, 0.80f) : 0.0f;
    st.colorbalancergb.vibrance = 0.0f;
    st.colorbalancergb.shadows_Y = 0.0f;
    st.colorbalancergb.highlights_Y = 0.0f;
    if (opts.group_color) {
      // shadows_weight = highlights_weight = 1.0 makes w_mi = 1 - (1-t) - t == 0 everywhere,
      // which turned midtones_C/H into dead solver coordinates. Raising the falloff exponents to
      // 1.8 gives a real midtone bell so 3-way split tint can actually converge under AgX inset.
      st.colorbalancergb.shadows_weight = 1.8f;
      st.colorbalancergb.highlights_weight = 1.8f;
      ab_to_ch(p.sh_a, p.sh_b, st.colorbalancergb.shadows_C, st.colorbalancergb.shadows_H);
      ab_to_ch(p.mid_a, p.mid_b, st.colorbalancergb.midtones_C, st.colorbalancergb.midtones_H);
      ab_to_ch(p.hi_a, p.hi_b, st.colorbalancergb.highlights_C, st.colorbalancergb.highlights_H);
    } else {
      st.colorbalancergb.shadows_C = 0.0f;
      st.colorbalancergb.midtones_C = 0.0f;
      st.colorbalancergb.highlights_C = 0.0f;
    }
    st.colorbalancergb_instances.clear();
    st.colorbalancergb_instances.push_back(st.colorbalancergb);
  }

  // 5. Color Equalizer: kept neutral during global solve; optional zero-mean residual applied post-solve only if it reduces dE!
  st.colorequal.enabled = false;
  for (int k = 0; k < 8; ++k) st.colorequal.sat[k] = 1.0f;

  // 6. AgX Tone Mapper: strictly neutral baseline (zero contrast/saturation double-stacking!)
  st.agx.enabled = true;
  st.agx.curve_contrast_around_pivot = 2.65f;
  st.agx.look_saturation = 1.0f;
  st.agx.look_slope = 1.0f;
  st.agx.look_lift = 0.0f;
  st.agx.look_brightness = 1.0f;
}

}  // namespace

std::vector<CullResult> cull_images_streaming(const std::vector<std::string>& paths,
                                              const CullStreamOptions& opts,
                                              double& out_total_ms) {
  const double t0 = now_ms();
  std::vector<CullResult> results(paths.size());
  const size_t count = paths.size();
  auto* res_ptr = results.data();
  const auto* path_ptr = paths.data();
  const CullStreamOptions* opts_ptr = &opts;
  const uint32_t thumb_long_side = opts.thumb_long_side;
  const bool wants_thumb = thumb_long_side > 0;
  const bool wants_stream = static_cast<bool>(opts.on_ready);

  dispatch_apply(count, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t idx) {
    @autoreleasepool {
      std::string thumb_b64;
      uint32_t thumb_edge = 0;
      res_ptr[idx] = analyze_one_cull(path_ptr[idx], thumb_long_side,
                                      wants_thumb ? &thumb_b64 : nullptr,
                                      wants_thumb ? &thumb_edge : nullptr);
      /// P21 Wave 3: hand the frame to the consumer the instant its telemetry is ready,
      /// so the model judges frame 0 while the remaining frames are still decoding.
      if (wants_stream) {
        opts_ptr->on_ready(idx, res_ptr[idx], std::move(thumb_b64), thumb_edge);
      }
    }
  });

  // B7: burst grouping by capture timestamp (EXIF/mtime), <= 2.0 s gap.
  const std::vector<std::string> burst_ids = assign_burst_ids(paths);
  for (size_t i = 0; i < results.size(); ++i) results[i].burst_id = burst_ids[i];

  // WHY: equal cull scores must not depend on dispatch completion order and a
  // WHY: NaN or +-Inf score must not reach std::sort, so finite scores rank
  // WHY: first, non-finite scores tie, and path breaks every remaining tie.
  std::sort(results.begin(), results.end(), [](const CullResult& a, const CullResult& b) {
    return p26_ordering::cull_item_before(a.cull_score, a.path, b.cull_score, b.path);
  });
  out_total_ms = now_ms() - t0;
  return results;
}

std::vector<CullResult> cull_images(const std::vector<std::string>& paths, double& out_total_ms) {
  return cull_images_streaming(paths, CullStreamOptions{}, out_total_ms);
}

namespace {

/// One emitter owns both the legacy cull item and the P21 decisional item, so the
/// two views of the same frame can never drift apart.
void emit_cull_item_json(std::ostringstream& os, const CullResult& r,
                         const CullDecisionOutput* decision, const CullFrameExtras* extras) {
  os << "    {\"path\":\"" << json_escape(r.path) << "\""
     << ",\"ok\":" << (r.ok ? "true" : "false")
     << ",\"backend\":\"" << (r.ok ? r.backend : "failed") << "\""
     // WHY: a failed item carries the typed diagnostic (camera + compression tag) so
     // WHY: a caller never has to guess why a file dropped out.
     << ",\"error\":\"" << json_escape(r.ok ? std::string() : r.error) << "\""
     << ",\"burst_id\":\"" << r.burst_id << "\""
     << ",\"cull_score\":" << r.cull_score
     << ",\"pick_flag\":\"" << r.pick_flag << "\""
     << ",\"raw_sharpness\":" << r.raw_sharpness
     << ",\"focus_sharpness\":" << r.focus_sharpness
     << ",\"face_count\":" << r.face_count
     << ",\"eyes_open\":" << (r.eyes_open ? "true" : "false")
     << ",\"eyes_detected_count\":" << r.eyes_detected_count
     << ",\"eyes_closed_count\":" << r.eyes_closed_count
     << ",\"eye_closed_confidence\":" << r.eye_closed_confidence
     << ",\"min_eye_aspect_ratio\":" << r.min_eye_aspect_ratio
     << ",\"mean_luma\":" << r.mean_luma
     << ",\"clip_hi_pct\":" << r.clip_hi_pct
     << ",\"clip_lo_pct\":" << r.clip_lo_pct
     << ",\"dynamic_range_stops\":" << r.dynamic_range_stops
     << ",\"suggested_ev\":" << r.suggested_ev
     << ",\"suggested_wb_r\":" << r.suggested_wb_r
     << ",\"suggested_wb_b\":" << r.suggested_wb_b
     // WHY: dhash_64 travels as a decimal string so no JSON client rounds a
     // WHY: 64-bit hash through a double and silently splits an identical burst.
     << ",\"dhash_64\":\"" << r.dhash_64 << "\""
     << ",\"has_dhash\":" << (r.has_dhash ? "true" : "false")
     << ",\"timestamp_sec\":" << r.timestamp_sec
     << ",\"iso\":" << r.iso
     << ",\"horizon_angle_deg\":" << r.horizon_angle_deg;
  if (r.has_subject_box) {
    os << ",\"subject_box\":[" << r.subject_box[0] << "," << r.subject_box[1] << ","
       << r.subject_box[2] << "," << r.subject_box[3] << "]";
  }
  os << ",\"reject_reasons\":[";
  for (size_t k = 0; k < r.reject_reasons.size(); ++k) {
    if (k) os << ",";
    os << "\"" << r.reject_reasons[k] << "\"";
  }
  os << "],\"suspect_reasons\":[";
  for (size_t k = 0; k < r.suspect_reasons.size(); ++k) {
    if (k) os << ",";
    os << "\"" << r.suspect_reasons[k] << "\"";
  }
  os << "],\"cpu_ms\":" << r.cpu_ms
     << ",\"wall_ms\":" << r.wall_ms
     << ",\"ms\":" << r.ms;
  if (decision != nullptr) {
    os << ",\"composite_score\":" << decision->composite_score
       << ",\"burst_policy_id\":\"" << json_escape(decision->burst_id) << "\""
       << ",\"is_burst_winner\":" << (decision->is_burst_winner ? "true" : "false")
       << ",\"decision_mode\":\"" << json_escape(decision->decision_mode) << "\""
       << ",\"flag\":\"" << json_escape(decision->flag) << "\""
       << ",\"star_rating\":" << decision->star_rating
       << ",\"color_label\":\"" << json_escape(decision->color_label) << "\""
       << ",\"unresolved_review\":" << (decision->unresolved_review ? "true" : "false")
       << ",\"reasons\":[";
    for (size_t k = 0; k < decision->reasons.size(); ++k) {
      if (k) os << ",";
      os << "\"" << json_escape(decision->reasons[k]) << "\"";
    }
    os << "],\"review_notes\":[";
    for (size_t k = 0; k < decision->review_notes.size(); ++k) {
      if (k) os << ",";
      os << "\"" << json_escape(decision->review_notes[k]) << "\"";
    }
    os << "]";
  }
  if (extras != nullptr) {
    if (extras->has_decisional) {
      os << ",\"keeper_score_1to10\":" << extras->keeper_score_1_10
         << ",\"blur_noul\":" << extras->blur_noul
         << ",\"under_noul\":" << extras->under_noul
         << ",\"hiclip_noul\":" << extras->hiclip_noul
         << ",\"denoise_noul\":" << extras->denoise_noul;
    }
    if (!extras->crop_candidates_json.empty()) os << ",\"crop_candidates\":" << extras->crop_candidates_json;
    if (!extras->auto_triggers_json.empty()) os << ",\"auto_triggers\":" << extras->auto_triggers_json;
    if (!extras->style_suggest_json.empty()) os << ",\"style_suggest\":" << extras->style_suggest_json;
  }
  os << "}";
}

}  // namespace

std::string format_cull_json(const std::vector<CullResult>& results, double total_ms) {
  int picks = 0, reviews = 0, rejects = 0;
  for (const auto& r : results) {
    if (r.pick_flag == "pick") ++picks;
    else if (r.pick_flag == "reject") ++rejects;
    else ++reviews;
  }
  std::ostringstream os;
  os << std::fixed << std::setprecision(3);
  double per_image_sum = 0.0;
  double cpu_total = 0.0;
  for (const auto& r : results) {
    per_image_sum += r.ms;
    cpu_total += r.cpu_ms;
  }
  const double ms_per_image = results.empty() ? 0.0 : per_image_sum / double(results.size());
  os << "{\n"
     << "  \"ok\": true,\n"
     << "  \"count\": " << results.size() << ",\n"
     << "  \"total_ms\": " << total_ms << ",\n"
     << "  \"ms_per_image\": " << ms_per_image << ",\n"
     << "  \"cpu_ms_total\": " << cpu_total << ",\n"
     << "  \"summary\": {\"picks\": " << picks << ", \"reviews\": " << reviews << ", \"rejects\": " << rejects << "},\n"
     << "  \"items\": [\n";
  for (size_t i = 0; i < results.size(); ++i) {
    if (i) os << ",\n";
    emit_cull_item_json(os, results[i], nullptr, nullptr);
  }
  os << "\n  ]\n}\n";
  return os.str();
}

std::string format_cull_report_json(const std::vector<CullResult>& results, double total_ms,
                                    const std::vector<CullDecisionOutput>& decisions,
                                    const CullPolicyOptions& opts,
                                    const std::map<std::string, CullFrameExtras>& extras_by_path,
                                    const CullPipelineStats* pipeline) {
  int picks = 0, reviews = 0, rejects = 0, unresolved_cnt = 0, hybrid = 0;
  for (const auto& d : decisions) {
    if (d.flag == "pick") ++picks;
    else if (d.flag == "reject") ++rejects;
    else ++reviews;
    if (d.unresolved_review) ++unresolved_cnt;
    if (d.decision_mode == "hybrid_decisional") ++hybrid;
  }
  int legacy_picks = 0, legacy_reviews = 0, legacy_rejects = 0;
  double per_image_sum = 0.0, cpu_total = 0.0;
  for (const auto& r : results) {
    if (r.pick_flag == "pick") ++legacy_picks;
    else if (r.pick_flag == "reject") ++legacy_rejects;
    else ++legacy_reviews;
    per_image_sum += r.ms;
    cpu_total += r.cpu_ms;
  }
  const double ms_per_image = results.empty() ? 0.0 : per_image_sum / double(results.size());
  std::string mode = "telemetry_only";
  if (hybrid > 0) mode = (hybrid == static_cast<int>(decisions.size())) ? "hybrid_decisional" : "mixed_decisional";
  int target = 0;
  if (opts.cull_to_target_pct > 0) target = cull_target_count(decisions.size(), opts.cull_to_target_pct);

  std::ostringstream os;
  os << std::fixed << std::setprecision(3);
  os << "{\n"
     << "  \"ok\": true,\n"
     << "  \"policy\": \"p21-decisional-cull\",\n"
     << "  \"strictness\": \"" << cull_strictness_name(opts.strictness) << "\",\n"
     << "  \"decision_mode\": \"" << mode << "\",\n"
     << "  \"count\": " << results.size() << ",\n"
     << "  \"total_ms\": " << total_ms << ",\n"
     << "  \"ms_per_image\": " << ms_per_image << ",\n"
     << "  \"cpu_ms_total\": " << cpu_total << ",\n"
     << "  \"cull_to_target\": {\"pct\": " << opts.cull_to_target_pct << ", \"target\": " << target
     << ", \"selected\": " << picks << "},\n"
     << "  \"summary\": {\"picks\": " << legacy_picks << ", \"reviews\": " << legacy_reviews
     << ", \"rejects\": " << legacy_rejects << "},\n"
     << "  \"policy_summary\": {\"picks\": " << picks << ", \"reviews\": " << reviews
     << ", \"rejects\": " << rejects << ", \"unresolved\": " << unresolved_cnt << "},\n";
  if (pipeline != nullptr) {
    /// P21 Wave 3: measured throughput of the pipeline that produced this report. Fixed
    /// key set and fixed precision so an A/B comparison needs no schema guessing.
    const double wall_ms = std::max(0.0, pipeline->wall_ms);
    const double photos_per_sec =
       wall_ms > 0.0 ? double(results.size()) * 1000.0 / wall_ms : 0.0;
    os << "  \"pipeline\": {\"mode\": \"" << json_escape(pipeline->mode) << "\""
      << ", \"count\": " << results.size()
      << ", \"telemetry_ms\": " << pipeline->telemetry_ms
      << ", \"model_start_ms\": " << pipeline->model_start_ms
      << ", \"infer_total_ms\": " << pipeline->infer_total_ms
      << ", \"wall_ms\": " << wall_ms
      << ", \"photos_per_sec\": " << photos_per_sec << "},\n";
  }
  // WHY: the decisions vector is not in frame order, so a linear scan per frame
  // WHY: is O(N^2) on a full shoot. This index resolves each frame in O(1) and
  // WHY: emplace keeps the first decision declared per path, as the scan did.
  std::unordered_map<std::string, const CullDecisionOutput*> decision_by_path;
  decision_by_path.reserve(decisions.size() + 1);
  for (const auto& d : decisions) decision_by_path.emplace(d.path, &d);
  os << "  \"items\": [\n";
  for (size_t i = 0; i < results.size(); ++i) {
    if (i) os << ",\n";
    const CullDecisionOutput* decision = nullptr;
    auto dit = decision_by_path.find(results[i].path);
    if (dit != decision_by_path.end()) decision = dit->second;
    const CullFrameExtras* extras = nullptr;
    auto it = extras_by_path.find(results[i].path);
    if (it != extras_by_path.end()) extras = &it->second;
    emit_cull_item_json(os, results[i], decision, extras);
  }
  os << "\n  ]\n}\n";
  return os.str();
}

bool solve_match_look(const std::vector<std::string>& ref_paths,
                      const std::string& target_path,
                      const MatchLookOptions& opts,
                      PipeState& out_state,
                      MatchLookReport& out_report,
                      MetalEngine* engine_opt) {
  const double t0 = now_ms();
  out_report = MatchLookReport{};
  out_report.impact = opts.impact;

  {
    std::vector<std::string> gnames;
    if (opts.group_normalize) gnames.push_back("normalize");
    if (opts.group_tone) gnames.push_back("tone");
    if (opts.group_color) gnames.push_back("color");
    std::ostringstream gs;
    for (size_t i = 0; i < gnames.size(); ++i) {
      if (i) gs << ",";
      gs << gnames[i];
    }
    out_report.groups = gs.str();
  }

  if (ref_paths.empty()) {
    out_report.error = "No reference images provided for --match-look";
    return false;
  }

  // 1. Average Lab signatures across 1..N reference photos
  LabSig ref_sig {};
  int ref_ok = 0;
  for (const auto& rp : ref_paths) {
    std::vector<uint8_t> rgba;
    uint32_t rw = 0, rh = 0;
    if (!load_fast_rgba8(rp, 256, rgba, rw, rh)) continue;
    LabSig s = extract_lab_sig_rgba8(rgba.data(), rw, rh);
    for (int i = 0; i < 5; ++i) ref_sig.L_q[i] += s.L_q[i];
    ref_sig.sh_a += s.sh_a; ref_sig.sh_b += s.sh_b;
    ref_sig.mid_a += s.mid_a; ref_sig.mid_b += s.mid_b;
    ref_sig.hi_a += s.hi_a; ref_sig.hi_b += s.hi_b;
    ref_sig.mean_C += s.mean_C;
    ref_sig.chroma_spread += s.chroma_spread;
    for (int k = 0; k < 8; ++k) {
      ref_sig.sector_C[k] += s.sector_C[k];
      ref_sig.hue_norm_hist[k] += s.hue_norm_hist[k];
    }
    for (int i = 0; i < 16; ++i) ref_sig.L_norm_hist[i] += s.L_norm_hist[i];
    ref_ok++;
  }
  if (ref_ok == 0) {
    out_report.error = "Failed to decode reference image(s)";
    return false;
  }
  const float inv_r = 1.0f / float(ref_ok);
  for (int i = 0; i < 5; ++i) ref_sig.L_q[i] *= inv_r;
  ref_sig.sh_a *= inv_r; ref_sig.sh_b *= inv_r;
  ref_sig.mid_a *= inv_r; ref_sig.mid_b *= inv_r;
  ref_sig.hi_a *= inv_r; ref_sig.hi_b *= inv_r;
  ref_sig.mean_C *= inv_r;
  ref_sig.chroma_spread *= inv_r;
  for (int k = 0; k < 8; ++k) {
    ref_sig.sector_C[k] *= inv_r;
    ref_sig.hue_norm_hist[k] *= inv_r;
  }
  for (int i = 0; i < 16; ++i) ref_sig.L_norm_hist[i] *= inv_r;

  // 2. Use the REAL Metal 4 FP32 Engine directly (ZERO solver-vs-renderer drift!)
  std::unique_ptr<MetalEngine> owned_eng;
  MetalEngine* eng = engine_opt;
  std::string merr;
  if (!eng || !eng->has_raw()) {
    owned_eng = std::make_unique<MetalEngine>();
    std::string mlib = resolve_metallib_path();
    if (!owned_eng->init(mlib, merr) || !owned_eng->load_raw(target_path, merr)) {
      out_report.error = "Match Look Metal init failed: " + merr;
      return false;
    }
    eng = owned_eng.get();
  }

  constexpr uint32_t kThumbW = 160u;
  constexpr uint32_t kThumbH = 120u;

  auto eval_metal_state = [&](const PipeState& cand_st, LabSig& out_sig) -> bool {
    PipeStats st{};
    std::string e;
    if (!eng->process(cand_st, kThumbW, kThumbH, false, st, e)) return false;
    const auto* px = static_cast<const uint8_t*>(eng->output_pixels());
    if (!px) return false;
    out_sig = extract_lab_sig_rgba8(px, eng->output_width(), eng->output_height());
    return true;
  };

  // Measure baseline Metal 4 output (current state before Match Look)
  PipeState base_eval = out_state;
  base_eval.enable_fusion = false;
  base_eval.colorout.hdr_gainmap = false;
  base_eval.colorout.hdr_pq = false;
  base_eval.colorout.color_space = OutputColorSpace::SRGB;
  base_eval.colorout.display_p3 = false;
  LabSig init_sig{};
  if (!eval_metal_state(base_eval, init_sig)) {
    out_report.error = "Failed to evaluate baseline Metal 4 frame for --match-look";
    return false;
  }
  out_report.pre_de2000 = sig_de2000(init_sig, ref_sig);

  // 3. Scene Similarity Score & Cross-Scene Guardrail
  const float sim = compute_scene_similarity(ref_sig, init_sig);
  out_report.scene_similarity = sim;
  float color_scale = 1.0f;
  float tone_scale = 1.0f;
  if (sim < 0.55f && !opts.force_match) {
    out_report.low_similarity_attenuated = true;
    color_scale = std::clamp(0.28f + 0.72f * (sim / 0.55f), 0.28f, 1.0f);
    tone_scale = std::clamp(0.45f + 0.55f * (sim / 0.55f), 0.45f, 1.0f);
    std::ostringstream wm;
    wm << std::fixed << std::setprecision(2)
       << "Low scene similarity (" << sim << " < 0.55) between reference and target; "
       << "attenuated color pull to " << int(color_scale * 100.0f) << "% and tone pull to "
       << int(tone_scale * 100.0f) << "% to prevent unnatural chroma collapse (pass --force-match to override).";
    DiagnosticIssue diag;
    diag.severity = "warning";
    diag.code = "LOW_SCENE_SIMILARITY";
    diag.operation = "match_look";
    diag.message = wm.str();
    out_state.diagnostics.push_back(std::move(diag));
  }
  out_report.effective_color_scale = color_scale;

  // 4. Analytical warm start + Real Metal 4 FP32 Coordinate Descent
  LookParams best{};
  {
    auto lab_L_to_lin = [](float L) {
      float fy = (L + 16.0f) / 116.0f;
      return std::max(1e-4f, fy * fy * fy);
    };
    float ref_mid_y = lab_L_to_lin(ref_sig.L_q[2]);
    float tgt_mid_y = lab_L_to_lin(init_sig.L_q[2]);
    if (opts.group_normalize) {
      best.ev = std::clamp(std::log2(ref_mid_y / tgt_mid_y), -3.0f, 3.8f);
    }
    if (opts.group_tone) {
      float ref_span = std::max(5.0f, ref_sig.L_q[4] - ref_sig.L_q[0]);
      float tgt_span = std::max(5.0f, init_sig.L_q[4] - init_sig.L_q[0]);
      best.contrast = std::clamp(((ref_span / tgt_span) - 1.0f) * 0.45f, -0.35f, 0.45f);
    }
    if (opts.group_normalize || opts.group_color) {
      float da = ref_sig.mid_a - init_sig.mid_a;
      float db = ref_sig.mid_b - init_sig.mid_b;
      best.wb_temp = std::clamp(-db * 0.0024f, -0.14f, 0.16f);
      best.wb_tint = std::clamp(da * 0.0016f, -0.08f, 0.08f);
    }
  }

  // Optimization uses exact populate_pipestate_from_look -> Metal 4 FP32 shaders!
  auto eval_cand = [&](const LookParams& cand, LabSig* sig_out = nullptr) -> float {
    PipeState st = base_eval;
    populate_pipestate_from_look(cand, ref_sig, init_sig, opts, color_scale, tone_scale, st);
    st.enable_fusion = false;
    LabSig s{};
    if (!eval_metal_state(st, s)) return 1e6f;
    if (sig_out) *sig_out = s;
    float de = sig_de2000(s, ref_sig);
    // Gentle regularization preventing extreme unphotographic black crush or chroma destruction
    if (out_report.low_similarity_attenuated) {
      float black_pen = std::max(0.0f, 6.0f - s.L_q[0]) * 0.8f;
      float chroma_pen = std::max(0.0f, init_sig.mean_C * 0.45f - s.mean_C) * 0.6f;
      de += black_pen + chroma_pen;
    }
    return de;
  };

  LabSig best_sig{};
  float best_err = eval_cand(best, &best_sig);
  LookParams zero_p{};
  LabSig zero_sig{};
  float zero_err = eval_cand(zero_p, &zero_sig);
  if (zero_err < best_err) {
    best = zero_p;
    best_err = zero_err;
    best_sig = zero_sig;
  }
  // 2D WB warm-start probe: under Rec2020 AgX inset, moving temperature and tint
  // along one axis at a time can get trapped behind a quantile boundary when two
  // scene regions share similar lightness. A coarse 3x3 (temp, tint) probe takes
  // <15 ms on the 160x120 GPU thumbnail and escapes that basin cleanly.
  if (opts.group_normalize || opts.group_color) {
    const float base_t = best.wb_temp;
    const float base_g = best.wb_tint;
    for (float dt : {-0.035f, 0.0f, 0.035f}) {
      for (float dg : {-0.025f, 0.0f, 0.025f}) {
        if (dt == 0.0f && dg == 0.0f) continue;
        LookParams probe = best;
        probe.wb_temp = std::clamp(base_t + dt, -0.16f, 0.18f);
        probe.wb_tint = std::clamp(base_g + dg, -0.10f, 0.10f);
        LabSig ps{};
        float pe = eval_cand(probe, &ps);
        if (pe < best_err) {
          best = probe;
          best_err = pe;
          best_sig = ps;
        }
      }
    }
  }

  struct ParamAxis { float* ptr; float lo; float hi; float step; bool active; };
  const bool act_n = opts.group_normalize;
  const bool act_t = opts.group_tone;
  const bool act_c = opts.group_color;
  const bool act_wb = act_n || act_c;
  ParamAxis axes[14] = {
      {&best.ev,       -3.5f,  4.5f,  0.65f, act_n},
      {&best.black,    -0.035f,0.045f,0.010f,act_n},
      {&best.wb_temp,  -0.16f, 0.18f, 0.035f,act_wb},
      {&best.wb_tint,  -0.10f, 0.10f, 0.025f,act_wb},
      {&best.contrast, -0.50f, 0.80f, 0.22f, act_t},
      {&best.sh_ev,    -1.80f, 1.80f, 0.45f, act_t},
      {&best.hi_ev,    -1.80f, 1.80f, 0.45f, act_t},
      {&best.sat,      -0.50f, 0.80f, 0.22f, act_c},
      {&best.sh_a,     -0.32f, 0.32f, 0.09f, act_c},
      {&best.sh_b,     -0.32f, 0.32f, 0.09f, act_c},
      {&best.mid_a,    -0.32f, 0.32f, 0.09f, act_c},
      {&best.mid_b,    -0.32f, 0.32f, 0.09f, act_c},
      {&best.hi_a,     -0.32f, 0.32f, 0.09f, act_c},
      {&best.hi_b,     -0.32f, 0.32f, 0.09f, act_c},
  };

  // Stage 1: Lock in global exposure, WB, tone, contrast, saturation (axes 0..7) before 3-way tint
  for (int iter = 0; iter < 4; ++iter) {
    for (int k = 0; k < 8; ++k) {
      if (!axes[k].active) continue;
      float orig = *axes[k].ptr;
      float best_v = orig;
      for (int dir : {-1, 1}) {
        float cand_v = std::clamp(orig + float(dir) * axes[k].step, axes[k].lo, axes[k].hi);
        if (std::fabs(cand_v - orig) < 1e-6f) continue;
        *axes[k].ptr = cand_v;
        LabSig cs{};
        float e = eval_cand(best, &cs);
        if (e < best_err) {
          best_err = e;
          best_v = cand_v;
          best_sig = cs;
        }
      }
      *axes[k].ptr = best_v;
      axes[k].step *= 0.62f;
    }
  }
  // Stage 2: Jointly polish all 14 axes (including 3-way split tint; re-open WB/sat step slightly)
  axes[2].step = std::max(axes[2].step, 0.018f);
  axes[3].step = std::max(axes[3].step, 0.012f);
  axes[7].step = std::max(axes[7].step, 0.10f);
  for (int iter = 0; iter < 5; ++iter) {
    for (int k = 0; k < 14; ++k) {
      if (!axes[k].active) continue;
      float orig = *axes[k].ptr;
      float best_v = orig;
      for (int dir : {-1, 1}) {
        float cand_v = std::clamp(orig + float(dir) * axes[k].step, axes[k].lo, axes[k].hi);
        if (std::fabs(cand_v - orig) < 1e-6f) continue;
        *axes[k].ptr = cand_v;
        LabSig cs{};
        float e = eval_cand(best, &cs);
        if (e < best_err) {
          best_err = e;
          best_v = cand_v;
          best_sig = cs;
        }
      }
      *axes[k].ptr = best_v;
      axes[k].step *= 0.56f;
    }
  }

  // Write final single-home PipeState
  populate_pipestate_from_look(best, ref_sig, init_sig, opts, color_scale, tone_scale, out_state);

  // Optional zero-mean residual per-hue Color Equalizer polish (ONLY kept if it strictly reduces Metal 4 dE!)
  if (opts.group_color && color_scale >= 0.65f) {
    PipeState ce_try = out_state;
    ce_try.enable_fusion = false;
    ce_try.colorout.hdr_gainmap = false;
    ce_try.colorout.hdr_pq = false;
    ce_try.colorout.color_space = OutputColorSpace::SRGB;
    ce_try.colorout.display_p3 = false;
    float raw_s[8];
    float mean_s = 0.0f;
    for (int k = 0; k < 8; ++k) {
      float ratio = (ref_sig.sector_C[k] + 4.0f) / (best_sig.sector_C[k] + 4.0f);
      raw_s[k] = std::clamp(ratio, 0.78f, 1.28f);
      mean_s += raw_s[k];
    }
    mean_s *= 0.125f;
    const float c_imp = std::clamp(opts.impact, 0.0f, 1.25f) * color_scale;
    bool any_d = false;
    for (int k = 0; k < 8; ++k) {
      float rel = raw_s[k] / std::max(mean_s, 0.1f);
      ce_try.colorequal.sat[k] = std::clamp(1.0f + (rel - 1.0f) * 0.55f * c_imp, 0.78f, 1.26f);
      if (std::fabs(ce_try.colorequal.sat[k] - 1.0f) > 0.02f) any_d = true;
    }
    float ce_best_err = sig_de2000(best_sig, ref_sig);
    LabSig ce_best_sig = best_sig;
    bool ce_accepted = false;
    if (any_d) {
      ce_try.colorequal.enabled = true;
      LabSig ce_sig{};
      if (eval_metal_state(ce_try, ce_sig)) {
        float e = sig_de2000(ce_sig, ref_sig);
        if (e < ce_best_err - 0.05f) {
          ce_best_err = e;
          ce_best_sig = ce_sig;
          ce_accepted = true;
        } else {
          for (int k = 0; k < 8; ++k) ce_try.colorequal.sat[k] = 1.0f;
        }
      }
    }
    // Lightweight per-hue brightness & saturation refinement in Oklab Color Equalizer
    // (compensates for AgX primary inset luminance/chroma differences across hues without
    // violating single-home tone/contrast ownership).
    ce_try.colorequal.enabled = true;
    const float br_lo = 1.0f - 0.18f * std::min(c_imp, 1.0f);
    const float br_hi = 1.0f + 0.18f * std::min(c_imp, 1.0f);
    const float sat_lo = 1.0f - 0.25f * std::min(c_imp, 1.0f);
    const float sat_hi = 1.0f + 0.28f * std::min(c_imp, 1.0f);
    for (int pass = 0; pass < 2; ++pass) {
      const float br_step = (pass == 0) ? 0.08f : 0.035f;
      const float sat_step = (pass == 0) ? 0.10f : 0.045f;
      for (int k = 0; k < 8; ++k) {
        if (ref_sig.hue_norm_hist[k] < 0.02f && best_sig.hue_norm_hist[k] < 0.02f) continue;
        // Refine bright[k]
        float orig_b = ce_try.colorequal.bright[k];
        float best_b = orig_b;
        for (int dir : {-1, 1}) {
          float cand = std::clamp(orig_b + float(dir) * br_step, br_lo, br_hi);
          if (std::fabs(cand - orig_b) < 1e-4f) continue;
          ce_try.colorequal.bright[k] = cand;
          LabSig cs{};
          if (eval_metal_state(ce_try, cs)) {
            float e = sig_de2000(cs, ref_sig);
            if (e < ce_best_err - 0.02f) {
              ce_best_err = e;
              best_b = cand;
              ce_best_sig = cs;
              ce_accepted = true;
            }
          }
        }
        ce_try.colorequal.bright[k] = best_b;
        // Refine sat[k]
        float orig_s = ce_try.colorequal.sat[k];
        float best_s = orig_s;
        for (int dir : {-1, 1}) {
          float cand = std::clamp(orig_s + float(dir) * sat_step, sat_lo, sat_hi);
          if (std::fabs(cand - orig_s) < 1e-4f) continue;
          ce_try.colorequal.sat[k] = cand;
          LabSig cs{};
          if (eval_metal_state(ce_try, cs)) {
            float e = sig_de2000(cs, ref_sig);
            if (e < ce_best_err - 0.02f) {
              ce_best_err = e;
              best_s = cand;
              ce_best_sig = cs;
              ce_accepted = true;
            }
          }
        }
        ce_try.colorequal.sat[k] = best_s;
      }
    }
    if (ce_accepted) {
      out_state.colorequal = ce_try.colorequal;
      best_sig = ce_best_sig;
    }
  }

  PipeState verify_st = out_state;
  verify_st.colorout.hdr_gainmap = false;
  verify_st.colorout.hdr_pq = false;
  verify_st.colorout.color_space = OutputColorSpace::SRGB;
  verify_st.colorout.display_p3 = false;
  LabSig verified_sig{};
  if (eval_metal_state(verify_st, verified_sig)) {
    out_report.solver_renderer_drift_de = sig_de2000(best_sig, verified_sig);
    best_sig = verified_sig;
  }

  out_report.post_de2000 = sig_de2000(best_sig, ref_sig);
  out_report.reduction_pct = (out_report.pre_de2000 > 1e-4f)
      ? std::max(0.0f, (1.0f - out_report.post_de2000 / out_report.pre_de2000) * 100.0f)
      : 0.0f;
  out_report.solve_ms = now_ms() - t0;
  out_report.ok = true;
  return true;
}

bool solve_auto_grade(const std::string& target_path,
                      float impact,
                      PipeState& out_state,
                      MatchLookReport& out_report) {
  const double t0 = now_ms();
  out_report = MatchLookReport{};
  out_report.impact = impact;

  CullResult cr = analyze_one_cull(target_path);
  if (!cr.ok) {
    out_report.error = cr.error;
    return false;
  }

  const float imp = std::clamp(impact, 0.0f, 1.25f);
  out_state.exposure.enabled = true;
  out_state.exposure.ev = cr.suggested_ev * imp;
  out_state.exposure_instances.clear();
  out_state.exposure_instances.push_back(out_state.exposure);

  out_state.toneequal.enabled = true;
  float sh_lift = (cr.p05_luma < 0.08f) ? 0.55f * imp : 0.15f * imp;
  float hi_rec = (cr.clip_hi_pct > 1.5f) ? -0.65f * imp : -0.15f * imp;
  out_state.toneequal.ev[0] = sh_lift * 0.7f;
  out_state.toneequal.ev[1] = sh_lift;
  out_state.toneequal.ev[2] = sh_lift * 0.6f;
  out_state.toneequal.ev[6] = hi_rec * 0.6f;
  out_state.toneequal.ev[7] = hi_rec;
  out_state.toneequal.ev[8] = hi_rec * 0.7f;

  out_state.colorbalancergb.enabled = true;
  out_state.colorbalancergb.contrast = std::clamp((6.5f - cr.dynamic_range_stops) * 0.06f * imp, 0.04f, 0.25f);
  out_state.colorbalancergb.vibrance = 0.16f * imp;
  out_state.colorbalancergb.saturation_global = 0.04f * imp;
  out_state.colorbalancergb_instances.clear();
  out_state.colorbalancergb_instances.push_back(out_state.colorbalancergb);

  out_state.agx.enabled = true;
  out_state.agx.curve_contrast_around_pivot = 2.75f;

  out_report.ok = true;
  out_report.solve_ms = now_ms() - t0;
  return true;
}

}  // namespace bt
