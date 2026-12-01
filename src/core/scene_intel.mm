#import "core/scene_intel.h"
#import "core/raw_loader.h"
#import "core/xmp_codec.h"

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
#include <cstring>
#include <iomanip>
#include <numeric>
#include <sstream>

namespace bt {

namespace {

static double now_ms_s() {
  using clk = std::chrono::steady_clock;
  return std::chrono::duration<double, std::milli>(clk::now().time_since_epoch()).count();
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
        out_rgba.data(), out_w, out_h, 8, size_t(out_w) * 4, cs,
        kCGImageAlphaPremultipliedLast | kCGBitmapByteOrder32Big);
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
static inline float lin_to_srgb(float c) {
  c = std::clamp(c, 0.0f, 1.0f);
  return (c <= 0.0031308f) ? (12.92f * c) : (1.055f * std::pow(c, 1.0f / 2.4f) - 0.055f);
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

static inline float lab_de76_approx(float L1, float a1, float b1, float L2, float a2, float b2) {
  float dL = L1 - L2, da = a1 - a2, db = b1 - b2;
  return std::sqrt(dL * dL + da * da + db * db);
}

// Compute Laplacian focus sharpness inside a normalized ROI [x0..x1, y0..y1]
static float compute_roi_sharpness(const std::vector<float>& luma,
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
  float rms_lap = acc / float(keep);
  // Map RMS Laplacian [0..0.15] -> perceptual sharpness score [0..100]
  return std::clamp(rms_lap / 0.12f * 100.0f, 0.0f, 100.0f);
}

static CullResult analyze_one_cull(const std::string& path) {
  CullResult r;
  r.path = path;
  const double t0 = now_ms_s();

  std::vector<uint8_t> rgba;
  uint32_t w = 0, h = 0;
  if (!load_fast_rgba8(path, 384, rgba, w, h)) {
    r.error = "Failed to decode preview for culling";
    r.ms = now_ms_s() - t0;
    return r;
  }
  r.ok = true;
  r.thumb_w = w;
  r.thumb_h = h;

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
    CGImageRef cg = CGImageCreate(w, h, 8, 32, size_t(w) * 4, cs,
                                  kCGImageAlphaPremultipliedLast | kCGBitmapByteOrder32Big,
                                  prov, nullptr, false, kCGRenderingIntentDefault);
    CGDataProviderRelease(prov);
    CGColorSpaceRelease(cs);
    if (cg) {
      VNImageRequestHandler* handler = [[VNImageRequestHandler alloc] initWithCGImage:cg options:@{}];
      VNDetectFaceLandmarksRequest* faceReq = [[VNDetectFaceLandmarksRequest alloc] init];
      NSError* ferr = nil;
      if ([handler performRequests:@[ faceReq ] error:&ferr] && faceReq.results.count > 0) {
        r.face_count = int32_t(faceReq.results.count);
        float min_ear = 1.0f;
        bool has_eye = false;
        VNFaceObservation* primary = faceReq.results.firstObject;
        CGRect bb = primary.boundingBox;  // Vision origin is bottom-left
        eye_roi_x0 = std::clamp(float(bb.origin.x), 0.0f, 0.95f);
        eye_roi_x1 = std::clamp(float(bb.origin.x + bb.size.width), eye_roi_x0 + 0.05f, 1.0f);
        eye_roi_y0 = std::clamp(float(1.0 - (bb.origin.y + bb.size.height)), 0.0f, 0.95f);
        eye_roi_y1 = std::clamp(float(1.0 - bb.origin.y), eye_roi_y0 + 0.05f, 1.0f);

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
            min_ear = std::min(min_ear, ear);
            has_eye = true;
          }
        }
        if (has_eye) {
          r.min_eye_aspect_ratio = min_ear;
          r.eyes_open = (min_ear >= 0.16f);
        }
      }
      CGImageRelease(cg);
    }
  }

  r.focus_sharpness = compute_roi_sharpness(luma, w, h, eye_roi_x0, eye_roi_y0, eye_roi_x1, eye_roi_y1);

  // Composite cull score & reject reasons
  float exp_pen = 0.0f;
  if (r.clip_hi_pct > 15.0f) { exp_pen += 30.0f; r.reject_reasons.push_back("overexposed"); }
  if (r.clip_lo_pct > 25.0f || r.mean_luma < 0.06f) { exp_pen += 30.0f; r.reject_reasons.push_back("underexposed"); }
  if (!r.eyes_open) { exp_pen += 35.0f; r.reject_reasons.push_back("closed_eyes"); }
  if (r.focus_sharpness < 18.0f) { exp_pen += 35.0f; r.reject_reasons.push_back("blurry"); }

  float dr_bonus = std::clamp((r.dynamic_range_stops - 2.0f) * 3.0f, 0.0f, 15.0f);
  r.cull_score = std::clamp(r.focus_sharpness * 0.85f + dr_bonus + 10.0f - exp_pen, 0.0f, 100.0f);

  if (!r.reject_reasons.empty() || r.cull_score < 35.0f) r.pick_flag = "reject";
  else if (r.cull_score >= 62.0f) r.pick_flag = "pick";
  else r.pick_flag = "review";

  r.ms = now_ms_s() - t0;
  return r;
}

// Perceptual Lab signature for editable Match Look solver
struct LabSig {
  float L_q[5] = {10, 30, 50, 70, 90};  // p05, p25, p50, p75, p95
  float sh_a = 0, sh_b = 0;             // shadows chromaticity (L < 35)
  float mid_a = 0, mid_b = 0;           // midtones chromaticity (35 <= L <= 70)
  float hi_a = 0, hi_b = 0;             // highlights chromaticity (L > 70)
  float mean_C = 15.0f;                 // mean chroma sqrt(a^2+b^2)
  float sector_C[8] = {};               // 8 hue sectors (45 deg each)
};

static LabSig extract_lab_sig(const std::vector<float>& rgb_lin, uint32_t n) {
  LabSig s;
  std::vector<float> Ls;
  Ls.reserve(n);
  double sa = 0, sb = 0, sc = 0;
  double ma = 0, mb = 0, mc = 0;
  double ha = 0, hb = 0, hc = 0;
  double sumC = 0;
  double secC[8] = {}, secN[8] = {};

  for (uint32_t i = 0; i < n; ++i) {
    float r8 = lin_to_srgb(rgb_lin[i * 3 + 0]);
    float g8 = lin_to_srgb(rgb_lin[i * 3 + 1]);
    float b8 = lin_to_srgb(rgb_lin[i * 3 + 2]);
    float L, a, b;
    srgb_to_lab(r8, g8, b8, L, a, b);
    Ls.push_back(L);
    float C = std::sqrt(a * a + b * b);
    sumC += C;
    if (L < 35.0f) { sa += a; sb += b; sc += 1.0; }
    else if (L <= 70.0f) { ma += a; mb += b; mc += 1.0; }
    else { ha += a; hb += b; hc += 1.0; }
    if (C > 4.0f) {
      float ang = std::atan2(b, a) * (180.0f / 3.14159265f);
      if (ang < 0.0f) ang += 360.0f;
      int sec = std::clamp(int(ang / 45.0f), 0, 7);
      secC[sec] += C;
      secN[sec] += 1.0;
    }
  }
  std::sort(Ls.begin(), Ls.end());
  const float qs[5] = {0.05f, 0.25f, 0.50f, 0.75f, 0.95f};
  for (int i = 0; i < 5; ++i) {
    size_t idx = std::min<size_t>(Ls.size() - 1, size_t(qs[i] * float(Ls.size())));
    s.L_q[i] = Ls[idx];
  }
  if (sc > 1) { s.sh_a = float(sa / sc); s.sh_b = float(sb / sc); }
  if (mc > 1) { s.mid_a = float(ma / mc); s.mid_b = float(mb / mc); }
  if (hc > 1) { s.hi_a = float(ha / hc); s.hi_b = float(hb / hc); }
  s.mean_C = float(sumC / std::max(1u, n));
  for (int k = 0; k < 8; ++k) {
    s.sector_C[k] = (secN[k] > 5) ? float(secC[k] / secN[k]) : s.mean_C;
  }
  return s;
}

static float sig_de2000(const LabSig& a, const LabSig& b) {
  float d_sh = lab_de76_approx(a.L_q[0], a.sh_a, a.sh_b, b.L_q[0], b.sh_a, b.sh_b);
  float d_q1 = std::fabs(a.L_q[1] - b.L_q[1]);
  float d_mid = lab_de76_approx(a.L_q[2], a.mid_a, a.mid_b, b.L_q[2], b.mid_a, b.mid_b);
  float d_q3 = std::fabs(a.L_q[3] - b.L_q[3]);
  float d_hi = lab_de76_approx(a.L_q[4], a.hi_a, a.hi_b, b.L_q[4], b.hi_a, b.hi_b);
  float d_c = std::fabs(a.mean_C - b.mean_C) * 0.7f;
  return (d_sh + d_q1 + 1.5f * d_mid + d_q3 + d_hi + d_c) / 5.5f;
}

// Fast differentiable-style forward simulation of our editable IOP stack on subsampled linear pixels
struct LookParams {
  float ev = 0.0f;          // exposure.ev
  float black = 0.0f;       // exposure.black
  float wb_r = 1.0f;        // channelmixerrgb / temperature red scale
  float wb_b = 1.0f;        // channelmixerrgb / temperature blue scale
  float contrast = 0.0f;    // colorbalancergb.contrast
  float sat = 0.0f;         // colorbalancergb.saturation_global
  float sh_y = 0.0f;        // colorbalancergb.shadows_Y
  float hi_y = 0.0f;        // colorbalancergb.highlights_Y
  float sh_r = 0.0f, sh_b = 0.0f;   // shadow tint
  float mid_r = 0.0f, mid_b = 0.0f; // midtone tint
  float hi_r = 0.0f, hi_b = 0.0f;   // highlight tint
};

static std::vector<float> simulate_iops(const std::vector<float>& src_lin, uint32_t n, const LookParams& p) {
  std::vector<float> out(size_t(n) * 3);
  const float gain = std::exp2(p.ev);
  const float fulc = 0.1845f;
  const float c_pow = std::clamp(1.0f + p.contrast, 0.25f, 3.2f);
  const float sat_s = std::clamp(1.0f + p.sat, 0.10f, 3.0f);

  for (uint32_t i = 0; i < n; ++i) {
    float r = std::max(0.0f, (src_lin[i * 3 + 0] - p.black) * gain * p.wb_r);
    float g = std::max(0.0f, (src_lin[i * 3 + 1] - p.black) * gain);
    float b = std::max(0.0f, (src_lin[i * 3 + 2] - p.black) * gain * p.wb_b);

    // Shadows / Highlights Y shaping
    float y = 0.2126f * r + 0.7152f * g + 0.0722f * b;
    float w_sh = std::clamp(1.0f - y / 0.28f, 0.0f, 1.0f);
    float w_hi = std::clamp((y - 0.35f) / 0.65f, 0.0f, 1.0f);
    float w_mid = std::max(0.0f, 1.0f - w_sh - w_hi);
    float y_gain = std::max(0.08f, 1.0f + w_sh * p.sh_y + w_hi * p.hi_y);
    r *= y_gain; g *= y_gain; b *= y_gain;

    // 3-way tint
    r *= std::max(0.15f, 1.0f + w_sh * p.sh_r + w_mid * p.mid_r + w_hi * p.hi_r);
    b *= std::max(0.15f, 1.0f + w_sh * p.sh_b + w_mid * p.mid_b + w_hi * p.hi_b);

    // Fulcrum contrast
    auto apply_c = [&](float v) {
      return (v > 1e-6f) ? fulc * std::pow(v / fulc, c_pow) : 0.0f;
    };
    r = apply_c(r); g = apply_c(g); b = apply_c(b);

    // Saturation around luma
    float y2 = 0.2126f * r + 0.7152f * g + 0.0722f * b;
    r = std::clamp(y2 + (r - y2) * sat_s, 0.0f, 1.0f);
    g = std::clamp(y2 + (g - y2) * sat_s, 0.0f, 1.0f);
    b = std::clamp(y2 + (b - y2) * sat_s, 0.0f, 1.0f);

    out[i * 3 + 0] = r;
    out[i * 3 + 1] = g;
    out[i * 3 + 2] = b;
  }
  return out;
}

static std::vector<float> subsample_linear(const std::vector<uint8_t>& rgba, uint32_t w, uint32_t h, uint32_t& out_n) {
  const uint32_t stride = std::max(1u, uint32_t(std::sqrt(double(w) * h / 4096.0)));
  std::vector<float> lin;
  lin.reserve(4500 * 3);
  for (uint32_t y = 0; y < h; y += stride) {
    for (uint32_t x = 0; x < w; x += stride) {
      size_t idx = (size_t(y) * w + x) * 4;
      lin.push_back(srgb_to_lin(rgba[idx + 0] / 255.0f));
      lin.push_back(srgb_to_lin(rgba[idx + 1] / 255.0f));
      lin.push_back(srgb_to_lin(rgba[idx + 2] / 255.0f));
    }
  }
  out_n = uint32_t(lin.size() / 3);
  return lin;
}

static void populate_pipestate_from_look(const LookParams& p,
                                         const LabSig& ref_sig,
                                         const LabSig& cur_sig,
                                         float impact,
                                         PipeState& st) {
  const float imp = std::clamp(impact, 0.0f, 1.25f);
  st.exposure.enabled = true;
  st.exposure.ev = std::clamp(p.ev, -3.5f, 4.0f);
  st.exposure.black = std::clamp(p.black, -0.1f, 0.1f);
  st.exposure_instances.clear();
  st.exposure_instances.push_back(st.exposure);

  // Chromatic adaptation (channelmixerrgb CAT16) from solved WB shift
  if (std::fabs(p.wb_r - 1.0f) > 0.02f || std::fabs(p.wb_b - 1.0f) > 0.02f) {
    st.channelmixerrgb.enabled = true;
    st.channelmixerrgb.illuminant = 7;  // custom xy
    st.channelmixerrgb.adaptation = 1;  // CAT16
    float wr = 1.0f + (p.wb_r - 1.0f) * imp;
    float wb = 1.0f + (p.wb_b - 1.0f) * imp;
    // Map WB shift gently onto CIE xy around D65 (0.3127, 0.3290)
    st.channelmixerrgb.x = std::clamp(0.3127f - (wr - wb) * 0.045f, 0.22f, 0.45f);
    st.channelmixerrgb.y = std::clamp(0.3290f - (wr - wb) * 0.025f, 0.22f, 0.45f);
  }

  // Tone Equalizer for smooth shadow/highlight roll-off
  if (std::fabs(p.sh_y) > 0.03f || std::fabs(p.hi_y) > 0.03f) {
    st.toneequal.enabled = true;
    float sh_ev = std::clamp(p.sh_y * 1.4f * imp, -1.8f, 1.8f);
    float hi_ev = std::clamp(p.hi_y * 1.4f * imp, -1.8f, 1.8f);
    st.toneequal.ev[0] = sh_ev * 0.7f;
    st.toneequal.ev[1] = sh_ev;
    st.toneequal.ev[2] = sh_ev * 0.65f;
    st.toneequal.ev[3] = sh_ev * 0.2f;
    st.toneequal.ev[4] = 0.0f;
    st.toneequal.ev[5] = hi_ev * 0.2f;
    st.toneequal.ev[6] = hi_ev * 0.65f;
    st.toneequal.ev[7] = hi_ev;
    st.toneequal.ev[8] = hi_ev * 0.7f;
  }

  // Color Balance RGB (4-way Shadows / Midtones / Highlights + Contrast + Saturation)
  auto tint_to_ch = [&](float dr, float db, float& out_C, float& out_H) {
    float a_approx = dr * 0.8f;
    float b_approx = -db * 0.8f;
    out_C = std::clamp(std::sqrt(a_approx * a_approx + b_approx * b_approx) * 0.35f * imp, 0.0f, 0.35f);
    float deg = std::atan2(b_approx, a_approx) * (180.0f / 3.14159265f);
    if (deg < 0.0f) deg += 360.0f;
    out_H = deg;
  };
  st.colorbalancergb.enabled = true;
  st.colorbalancergb.contrast = std::clamp(p.contrast * imp, -0.5f, 0.8f);
  st.colorbalancergb.saturation_global = std::clamp(p.sat * imp, -0.7f, 0.7f);
  st.colorbalancergb.vibrance = std::clamp(p.sat * 0.35f * imp, -0.4f, 0.5f);
  st.colorbalancergb.shadows_Y = std::clamp(p.sh_y * 0.25f * imp, -0.35f, 0.35f);
  st.colorbalancergb.highlights_Y = std::clamp(p.hi_y * 0.25f * imp, -0.35f, 0.35f);
  tint_to_ch(p.sh_r, p.sh_b, st.colorbalancergb.shadows_C, st.colorbalancergb.shadows_H);
  tint_to_ch(p.mid_r, p.mid_b, st.colorbalancergb.midtones_C, st.colorbalancergb.midtones_H);
  tint_to_ch(p.hi_r, p.hi_b, st.colorbalancergb.highlights_C, st.colorbalancergb.highlights_H);
  st.colorbalancergb_instances.clear();
  st.colorbalancergb_instances.push_back(st.colorbalancergb);

  // Color Equalizer 8-sector saturation alignment
  st.colorequal.enabled = true;
  for (int k = 0; k < 8; ++k) {
    float ratio = ref_sig.sector_C[k] / std::max(3.0f, cur_sig.sector_C[k]);
    float s = 1.0f + (std::clamp(ratio, 0.55f, 1.65f) - 1.0f) * 0.55f * imp;
    st.colorequal.sat[k] = std::clamp(s, 0.4f, 1.7f);
  }

  // AgX tone mapper
  st.agx.enabled = true;
  st.agx.curve_contrast_around_pivot = std::clamp(2.65f + p.contrast * 0.75f * imp, 1.5f, 4.2f);
  st.agx.look_saturation = std::clamp(1.0f + p.sat * 0.25f * imp, 0.6f, 1.5f);
}

}  // namespace

std::vector<CullResult> cull_images(const std::vector<std::string>& paths, double& out_total_ms) {
  const double t0 = now_ms_s();
  std::vector<CullResult> results(paths.size());
  const size_t count = paths.size();
  auto* res_ptr = results.data();
  const auto* path_ptr = paths.data();

  dispatch_apply(count, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t idx) {
    @autoreleasepool {
      res_ptr[idx] = analyze_one_cull(path_ptr[idx]);
    }
  });

  std::sort(results.begin(), results.end(), [](const CullResult& a, const CullResult& b) {
    return a.cull_score > b.cull_score;
  });
  out_total_ms = now_ms_s() - t0;
  return results;
}

std::string format_cull_json(const std::vector<CullResult>& results, double total_ms) {
  int picks = 0, reviews = 0, rejects = 0;
  for (const auto& r : results) {
    if (r.pick_flag == "pick") ++picks;
    else if (r.pick_flag == "reject") ++rejects;
    else ++reviews;
  }
  std::ostringstream os;
  os << std::fixed << std::setprecision(3);
  os << "{\n"
     << "  \"ok\": true,\n"
     << "  \"count\": " << results.size() << ",\n"
     << "  \"total_ms\": " << total_ms << ",\n"
     << "  \"ms_per_image\": " << (results.empty() ? 0.0 : total_ms / double(results.size())) << ",\n"
     << "  \"summary\": {\"picks\": " << picks << ", \"reviews\": " << reviews << ", \"rejects\": " << rejects << "},\n"
     << "  \"items\": [\n";
  for (size_t i = 0; i < results.size(); ++i) {
    const auto& r = results[i];
    if (i) os << ",\n";
    os << "    {\"path\":\"" << json_escape(r.path) << "\""
       << ",\"ok\":" << (r.ok ? "true" : "false")
       << ",\"cull_score\":" << r.cull_score
       << ",\"pick_flag\":\"" << r.pick_flag << "\""
       << ",\"focus_sharpness\":" << r.focus_sharpness
       << ",\"face_count\":" << r.face_count
       << ",\"eyes_open\":" << (r.eyes_open ? "true" : "false")
       << ",\"min_eye_aspect_ratio\":" << r.min_eye_aspect_ratio
       << ",\"mean_luma\":" << r.mean_luma
       << ",\"clip_hi_pct\":" << r.clip_hi_pct
       << ",\"clip_lo_pct\":" << r.clip_lo_pct
       << ",\"dynamic_range_stops\":" << r.dynamic_range_stops
       << ",\"suggested_ev\":" << r.suggested_ev
       << ",\"suggested_wb_r\":" << r.suggested_wb_r
       << ",\"suggested_wb_b\":" << r.suggested_wb_b
       << ",\"reject_reasons\":[";
    for (size_t k = 0; k < r.reject_reasons.size(); ++k) {
      if (k) os << ",";
      os << "\"" << r.reject_reasons[k] << "\"";
    }
    os << "],\"ms\":" << r.ms << "}";
  }
  os << "\n  ]\n}\n";
  return os.str();
}

bool solve_match_look(const std::vector<std::string>& ref_paths,
                      const std::string& target_path,
                      float impact,
                      PipeState& out_state,
                      MatchLookReport& out_report) {
  const double t0 = now_ms_s();
  out_report = MatchLookReport{};
  out_report.impact = impact;

  if (ref_paths.empty()) {
    out_report.error = "No reference images provided for --match-look";
    return false;
  }

  // Average Lab signatures across 1..N reference photos
  LabSig ref_sig {};
  int ref_ok = 0;
  for (const auto& rp : ref_paths) {
    std::vector<uint8_t> rgba;
    uint32_t rw = 0, rh = 0;
    if (!load_fast_rgba8(rp, 256, rgba, rw, rh)) continue;
    uint32_t rn = 0;
    auto rlin = subsample_linear(rgba, rw, rh, rn);
    LabSig s = extract_lab_sig(rlin, rn);
    for (int i = 0; i < 5; ++i) ref_sig.L_q[i] += s.L_q[i];
    ref_sig.sh_a += s.sh_a; ref_sig.sh_b += s.sh_b;
    ref_sig.mid_a += s.mid_a; ref_sig.mid_b += s.mid_b;
    ref_sig.hi_a += s.hi_a; ref_sig.hi_b += s.hi_b;
    ref_sig.mean_C += s.mean_C;
    for (int k = 0; k < 8; ++k) ref_sig.sector_C[k] += s.sector_C[k];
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
  for (int k = 0; k < 8; ++k) ref_sig.sector_C[k] *= inv_r;

  std::vector<uint8_t> trgba;
  uint32_t tw = 0, th = 0;
  if (!load_fast_rgba8(target_path, 256, trgba, tw, th)) {
    out_report.error = "Failed to decode target image: " + target_path;
    return false;
  }
  uint32_t tn = 0;
  auto tlin = subsample_linear(trgba, tw, th, tn);
  LabSig init_sig = extract_lab_sig(tlin, tn);
  out_report.pre_de2000 = sig_de2000(init_sig, ref_sig);

  // Analytical warm start for EV, black point, contrast, and WB ratios BEFORE coordinate descent!
  LookParams best;
  {
    auto lab_L_to_lin = [](float L) {
      float fy = (L + 16.0f) / 116.0f;
      return std::max(1e-4f, fy * fy * fy);
    };
    float ref_mid_y = lab_L_to_lin(ref_sig.L_q[2]);
    float tgt_mid_y = lab_L_to_lin(init_sig.L_q[2]);
    best.ev = std::clamp(std::log2(ref_mid_y / tgt_mid_y), -3.5f, 4.0f);
    float ref_span = std::max(5.0f, ref_sig.L_q[4] - ref_sig.L_q[0]);
    float tgt_span = std::max(5.0f, init_sig.L_q[4] - init_sig.L_q[0]);
    best.contrast = std::clamp((ref_span / tgt_span) - 1.0f, -0.6f, 1.8f);
    best.wb_r = std::clamp(1.0f + (ref_sig.mid_a - init_sig.mid_a) * 0.025f, 0.35f, 2.8f);
    best.wb_b = std::clamp(1.0f - (ref_sig.mid_b - init_sig.mid_b) * 0.025f, 0.35f, 2.8f);
  }
  auto eval = [&](const LookParams& cand) -> float {
    auto sim = simulate_iops(tlin, tn, cand);
    return sig_de2000(extract_lab_sig(sim, tn), ref_sig);
  };
  float best_err = eval(best);
  if (best_err > out_report.pre_de2000) {
    best = LookParams{};
    best_err = out_report.pre_de2000;
  }

  float* fields[14] = {
      &best.ev, &best.black, &best.wb_r, &best.wb_b,
      &best.contrast, &best.sat, &best.sh_y, &best.hi_y,
      &best.sh_r, &best.sh_b, &best.mid_r, &best.mid_b, &best.hi_r, &best.hi_b};
  const float lo[14] = {-3.5f, -0.05f, 0.25f, 0.25f, -0.70f, -0.85f, -0.85f, -0.85f, -0.75f, -0.75f, -0.75f, -0.75f, -0.75f, -0.75f};
  const float hi[14] = { 4.5f,  0.10f, 3.50f, 3.50f,  2.20f,  1.80f,  1.60f,  1.60f,  0.95f,  0.95f,  0.95f,  0.95f,  0.95f,  0.95f};
  float step[14]     = { 0.8f,  0.02f, 0.45f, 0.45f,  0.45f,  0.40f,  0.35f,  0.35f,  0.28f,  0.28f,  0.28f,  0.28f,  0.28f,  0.28f};

  for (int iter = 0; iter < 8; ++iter) {
    for (int k = 0; k < 14; ++k) {
      float orig = *fields[k];
      float best_v = orig;
      for (int dir : {-1, 1}) {
        float cand_v = std::clamp(orig + float(dir) * step[k], lo[k], hi[k]);
        *fields[k] = cand_v;
        float e = eval(best);
        if (e < best_err) {
          best_err = e;
          best_v = cand_v;
        }
      }
      *fields[k] = best_v;
      step[k] *= 0.56f;
    }
  }

  auto final_sim = simulate_iops(tlin, tn, best);
  LabSig final_sig = extract_lab_sig(final_sim, tn);
  out_report.post_de2000 = sig_de2000(final_sig, ref_sig);
  out_report.reduction_pct = (out_report.pre_de2000 > 1e-4f)
      ? std::max(0.0f, (1.0f - out_report.post_de2000 / out_report.pre_de2000) * 100.0f)
      : 0.0f;
  out_report.solve_ms = now_ms_s() - t0;
  out_report.ok = true;

  populate_pipestate_from_look(best, ref_sig, init_sig, impact, out_state);
  return true;
}

bool solve_auto_grade(const std::string& target_path,
                      float impact,
                      PipeState& out_state,
                      MatchLookReport& out_report) {
  const double t0 = now_ms_s();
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
  out_report.solve_ms = now_ms_s() - t0;
  return true;
}

}  // namespace bt
