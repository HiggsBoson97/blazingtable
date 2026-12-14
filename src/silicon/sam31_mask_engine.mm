#ifndef ACCELERATE_NEW_LAPACK
#define ACCELERATE_NEW_LAPACK
#endif
#import <Accelerate/Accelerate.h>
#import <CoreML/CoreML.h>
#import <CoreVideo/CoreVideo.h>
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "core/raster_mask_loader.h"
#include "silicon/clip_bpe_tokenizer.h"
#include "silicon/coreml_guard.h"
#include "silicon/sam31_mask_engine.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <mutex>
#include <numeric>
#include <queue>
#include <unordered_map>
#include <utility>
#include <vector>

namespace bt {

namespace {

constexpr uint32_t kSamImgSize = 1008u;
constexpr uint32_t kSamMaskSize = 288u;
constexpr uint32_t kSamFpn1Size = 144u;
constexpr uint32_t kSamFpn2Size = 72u;
constexpr uint32_t kSamFpnC = 256u;
constexpr uint32_t kSamNumQueries = 200u;
constexpr uint32_t kBiRefSize = 1024u;

double now_ms() {
  using Clock = std::chrono::steady_clock;
  return std::chrono::duration<double, std::milli>(Clock::now().time_since_epoch()).count();
}

std::string model_not_installed_error(const std::string& model_id,
                                      const std::string& task,
                                      const std::string& models_dir) {
  const std::string dir = models_dir.empty() ? std::string("~/.local/share/blazingtable/models") : models_dir;
  return "[MODEL_NOT_INSTALLED] Required model '" + model_id + "' for '" + task +
         "' is not installed in '" + dir +
         "'. Run: blazingtable models install --model " + model_id;
}

inline float clamp01(float v) {
  if (!(v == v)) return 0.0f;  // NaN guard
  return v < 0.0f ? 0.0f : (v > 1.0f ? 1.0f : v);
}

inline float smoothstep_f(float e0, float e1, float x) {
  const float denom = e1 - e0;
  if (denom <= 1e-7f) return x >= e1 ? 1.0f : 0.0f;
  const float t = clamp01((x - e0) / denom);
  return t * t * (3.0f - 2.0f * t);
}

inline float fast_sigmoid(float x) {
  const float c = std::clamp(x, -20.0f, 20.0f);
  return 1.0f / (1.0f + std::exp(-c));
}

// Fast FNV-1a 64-bit content hash over strided samples + dimensions for frame cache keying.
uint64_t hash_frame_u8(const uint8_t* px, uint32_t w, uint32_t h, uint32_t channels, bool is_bgra) {
  uint64_t hval = 14695981039346656037ull;
  auto mix_u64 = [&](uint64_t v) {
    hval ^= v;
    hval *= 1099511628211ull;
  };
  mix_u64(w);
  mix_u64(h);
  mix_u64(channels);
  mix_u64(is_bgra ? 1ull : 0ull);
  const size_t total = size_t(w) * h * channels;
  if (!px || total == 0) return hval;
  const size_t stride = std::max<size_t>(1, total / 4096u);
  for (size_t i = 0; i < total; i += stride) {
    mix_u64(px[i]);
  }
  mix_u64(px[total - 1]);
  return hval;
}

// Fast separable box blur on a single-channel float array (used by guided filter & feather).
void box_blur_f32(const float* src, float* dst, uint32_t w, uint32_t h, int radius, std::vector<float>& tmp) {
  if (radius <= 0) {
    if (dst != src) std::memcpy(dst, src, size_t(w) * h * sizeof(float));
    return;
  }
  tmp.resize(size_t(w) * h);
  const int r = std::min<int>(radius, int(std::max(w, h)));

  // Horizontal pass
  for (uint32_t y = 0; y < h; ++y) {
    const float* row = src + size_t(y) * w;
    float* out = tmp.data() + size_t(y) * w;
    double sum = 0.0;
    int cnt = 0;
    const int x_end = std::min<int>(int(w) - 1, r);
    for (int x = 0; x <= x_end; ++x) { sum += row[x]; ++cnt; }
    for (int x = 0; x < int(w); ++x) {
      out[x] = float(sum / double(std::max(cnt, 1)));
      const int add_x = x + r + 1;
      const int rem_x = x - r;
      if (add_x < int(w)) { sum += row[add_x]; ++cnt; }
      if (rem_x >= 0) { sum -= row[rem_x]; --cnt; }
    }
  }

  // Vertical pass
  for (uint32_t x = 0; x < w; ++x) {
    double sum = 0.0;
    int cnt = 0;
    const int y_end = std::min<int>(int(h) - 1, r);
    for (int y = 0; y <= y_end; ++y) { sum += tmp[size_t(y) * w + x]; ++cnt; }
    for (int y = 0; y < int(h); ++y) {
      dst[size_t(y) * w + x] = float(sum / double(std::max(cnt, 1)));
      const int add_y = y + r + 1;
      const int rem_y = y - r;
      if (add_y < int(h)) { sum += tmp[size_t(add_y) * w + x]; ++cnt; }
      if (rem_y >= 0) { sum -= tmp[size_t(rem_y) * w + x]; --cnt; }
    }
  }
}

// O(N) He-Sun-Tang 3-channel RGB Color Guided Filter for razor-sharp edge &
// inter-finger matte snapping (snaps across both luma and chroma transitions).
void guided_filter_rgb_f32(const float* guide_r,
                           const float* guide_g,
                           const float* guide_b,
                           const float* p,
                           float* out,
                           uint32_t w,
                           uint32_t h,
                           int radius,
                           float eps) {
  const size_t n = size_t(w) * h;
  std::vector<float> tmp(n);
  std::vector<float> mr(n), mg(n), mb(n), mp(n);
  box_blur_f32(guide_r, mr.data(), w, h, radius, tmp);
  box_blur_f32(guide_g, mg.data(), w, h, radius, tmp);
  box_blur_f32(guide_b, mb.data(), w, h, radius, tmp);
  box_blur_f32(p, mp.data(), w, h, radius, tmp);

  std::vector<float> prod(n);
  auto blur_prod = [&](const float* a, const float* b, std::vector<float>& dst) {
    dst.resize(n);
    for (size_t i = 0; i < n; ++i) prod[i] = a[i] * b[i];
    box_blur_f32(prod.data(), dst.data(), w, h, radius, tmp);
  };

  std::vector<float> crr, crg, crb, cgg, cgb, cbb, crp, cgp, cbp;
  blur_prod(guide_r, guide_r, crr);
  blur_prod(guide_r, guide_g, crg);
  blur_prod(guide_r, guide_b, crb);
  blur_prod(guide_g, guide_g, cgg);
  blur_prod(guide_g, guide_b, cgb);
  blur_prod(guide_b, guide_b, cbb);
  blur_prod(guide_r, p, crp);
  blur_prod(guide_g, p, cgp);
  blur_prod(guide_b, p, cbp);

  std::vector<float> ar(n), ag(n), ab(n), bval(n);
  for (size_t i = 0; i < n; ++i) {
    const float vrr = crr[i] - mr[i] * mr[i] + eps;
    const float vrg = crg[i] - mr[i] * mg[i];
    const float vrb = crb[i] - mr[i] * mb[i];
    const float vgg = cgg[i] - mg[i] * mg[i] + eps;
    const float vgb = cgb[i] - mg[i] * mb[i];
    const float vbb = cbb[i] - mb[i] * mb[i] + eps;

    const float vrp = crp[i] - mr[i] * mp[i];
    const float vgp = cgp[i] - mg[i] * mp[i];
    const float vbp = cbp[i] - mb[i] * mp[i];

    // Closed-form symmetric 3x3 inverse of (Sigma + eps * I)
    const float i00 = vgg * vbb - vgb * vgb;
    const float i01 = vrb * vgb - vrg * vbb;
    const float i02 = vrg * vgb - vrb * vgg;
    const float i11 = vrr * vbb - vrb * vrb;
    const float i12 = vrb * vrg - vrr * vgb;
    const float i22 = vrr * vgg - vrg * vrg;
    const float det = vrr * i00 + vrg * i01 + vrb * i02;
    const float inv_det = (std::fabs(det) > 1e-12f) ? (1.0f / det) : 0.0f;

    ar[i] = (i00 * vrp + i01 * vgp + i02 * vbp) * inv_det;
    ag[i] = (i01 * vrp + i11 * vgp + i12 * vbp) * inv_det;
    ab[i] = (i02 * vrp + i12 * vgp + i22 * vbp) * inv_det;
    bval[i] = mp[i] - ar[i] * mr[i] - ag[i] * mg[i] - ab[i] * mb[i];
  }

  std::vector<float> mar(n), mag(n), mab(n), mbval(n);
  box_blur_f32(ar.data(), mar.data(), w, h, radius, tmp);
  box_blur_f32(ag.data(), mag.data(), w, h, radius, tmp);
  box_blur_f32(ab.data(), mab.data(), w, h, radius, tmp);
  box_blur_f32(bval.data(), mbval.data(), w, h, radius, tmp);
  for (size_t i = 0; i < n; ++i) {
    out[i] = clamp01(mar[i] * guide_r[i] + mag[i] * guide_g[i] + mab[i] * guide_b[i] + mbval[i]);
  }
}

// Fast confidence-weighted Joint Bilateral filter on 288->1024 boundary bands.
// Weights confident interior/exterior pixels higher than ambiguous transition halos
// so low-res spillover onto contrasting backgrounds (e.g. dark beanies/bricks) collapses.
void joint_bilateral_conf_band_f32(const std::vector<float>& gr,
                                   const std::vector<float>& gg,
                                   const std::vector<float>& gb,
                                   const std::vector<uint8_t>& active,
                                   std::vector<float>& mask,
                                   uint32_t w,
                                   uint32_t h,
                                   int rad,
                                   int step,
                                   float sig_c,
                                   float sig_s,
                                   float conf_gamma) {
  std::vector<float> out = mask;
  const float ic2 = -0.5f / std::max(sig_c * sig_c, 1e-6f);
  const float is2 = -0.5f / std::max(sig_s * sig_s, 1e-6f);
  const int iw = int(w);
  const int ih = int(h);
  for (int y = 0; y < ih; ++y) {
    for (int x = 0; x < iw; ++x) {
      const size_t i = size_t(y) * w + size_t(x);
      if (!active[i]) continue;
      const float r0 = gr[i], g0 = gg[i], b0 = gb[i];
      float num = 0.0f;
      float den = 0.0f;
      for (int dy = -rad; dy <= rad; dy += step) {
        const int yy = std::clamp(y + dy, 0, ih - 1);
        const size_t rrow = size_t(yy) * w;
        const float dy2 = float(dy * dy);
        for (int dx = -rad; dx <= rad; dx += step) {
          const int xx = std::clamp(x + dx, 0, iw - 1);
          const size_t j = rrow + size_t(xx);
          const float mj = mask[j];
          const float cw = 0.08f + 0.92f * std::pow(std::fabs(2.0f * mj - 1.0f), conf_gamma);
          const float dr = gr[j] - r0;
          const float dg = gg[j] - g0;
          const float db = gb[j] - b0;
          const float wt = cw * std::exp((dr * dr + dg * dg + db * db) * ic2 +
                                         (float(dx * dx) + dy2) * is2);
          num += wt * mj;
          den += wt;
        }
      }
      out[i] = num / std::max(den, 1e-8f);
    }
  }
  mask.swap(out);
}

void build_rgb_guide_f32(const uint8_t* px,
                         uint32_t src_w,
                         uint32_t src_h,
                         uint32_t channels,
                         bool is_bgra,
                         uint32_t dst_w,
                         uint32_t dst_h,
                         std::vector<float>& out_r,
                         std::vector<float>& out_g,
                         std::vector<float>& out_b) {
  const size_t n = size_t(dst_w) * dst_h;
  out_r.resize(n);
  out_g.resize(n);
  out_b.resize(n);
  const float sx_scale = float(src_w) / float(dst_w);
  const float sy_scale = float(src_h) / float(dst_h);
  const int r_off = is_bgra ? 2 : 0;
  const int g_off = 1;
  const int b_off = is_bgra ? 0 : 2;
  constexpr float inv255 = 1.0f / 255.0f;

  for (uint32_t dy = 0; dy < dst_h; ++dy) {
    const uint32_t sy = std::min<uint32_t>(src_h - 1u, uint32_t((float(dy) + 0.5f) * sy_scale));
    const uint8_t* srow = px + size_t(sy) * src_w * channels;
    const size_t row_off = size_t(dy) * dst_w;
    for (uint32_t dx = 0; dx < dst_w; ++dx) {
      const uint32_t sx = std::min<uint32_t>(src_w - 1u, uint32_t((float(dx) + 0.5f) * sx_scale));
      const uint8_t* p = srow + size_t(sx) * channels;
      out_r[row_off + dx] = float(p[r_off]) * inv255;
      out_g[row_off + dx] = float(p[g_off]) * inv255;
      out_b[row_off + dx] = float(p[b_off]) * inv255;
    }
  }
}

// Suppresses giant out-of-focus foreground silhouette domes in ai.hair that have
// near-zero BiRefNet response and low local RGB gradient texture (unlike sharp crowd hair).
void suppress_oof_non_biref_hair_silhouettes(const uint8_t* px,
                                            uint32_t uw,
                                            uint32_t uh,
                                            uint32_t ch,
                                            bool is_bgra,
                                            const std::vector<float>& biref_1024,
                                            std::vector<float>& mask_1024) {
  std::vector<float> gr, gg, gb;
  build_rgb_guide_f32(px, uw, uh, ch, is_bgra, kBiRefSize, kBiRefSize, gr, gg, gb);
  const size_t N = size_t(kBiRefSize) * kBiRefSize;
  // 3x3 smoothed luma cancels high-ISO preview shot noise before measuring focus sharpness.
  std::vector<float> luma(N), lsmooth(N);
  for (size_t i = 0; i < N; ++i) {
    luma[i] = 0.299f * gr[i] + 0.587f * gg[i] + 0.114f * gb[i];
  }
  {
    std::vector<float> tmp;
    box_blur_f32(luma.data(), lsmooth.data(), kBiRefSize, kBiRefSize, 2, tmp);
  }
  std::vector<uint8_t> vis(N, 0);
  std::vector<size_t> comp;
  std::vector<float> grads;
  const int w = int(kBiRefSize);
  for (uint32_t y = 0; y < kBiRefSize; ++y) {
    for (uint32_t x = 0; x < kBiRefSize; ++x) {
      const size_t idx = size_t(y) * kBiRefSize + x;
      if (vis[idx] || mask_1024[idx] < 0.25f) continue;
      std::queue<size_t> q;
      q.push(idx);
      vis[idx] = 1;
      comp.clear();
      float br_max = 0.0f;
      while (!q.empty()) {
        const size_t cur = q.front();
        q.pop();
        comp.push_back(cur);
        if (biref_1024[cur] > br_max) br_max = biref_1024[cur];
        const int cx = int(cur % kBiRefSize);
        const int cy = int(cur / kBiRefSize);
        const int dx4[4] = {-1, 1, 0, 0};
        const int dy4[4] = {0, 0, -1, 1};
        for (int k = 0; k < 4; ++k) {
          const int nx = cx + dx4[k], ny = cy + dy4[k];
          if (nx < 0 || ny < 0 || nx >= w || ny >= w) continue;
          const size_t nidx = size_t(ny) * kBiRefSize + size_t(nx);
          if (!vis[nidx] && mask_1024[nidx] >= 0.25f) {
            vis[nidx] = 1;
            q.push(nidx);
          }
        }
      }
      if (comp.size() < 4000u || br_max >= 0.08f) continue;
      grads.clear();
      grads.reserve(comp.size() / 2u + 1u);
      for (size_t k = 0; k < comp.size(); k += 2u) {
        const size_t cur = comp[k];
        const uint32_t cx = uint32_t(cur % kBiRefSize);
        const uint32_t cy = uint32_t(cur / kBiRefSize);
        if (cx < 2u || cy < 2u || cx + 2u >= kBiRefSize || cy + 2u >= kBiRefSize) continue;
        const float gx = std::fabs(lsmooth[cur + 2u] - lsmooth[cur - 2u]);
        const float gy = std::fabs(lsmooth[cur + 2u * kBiRefSize] - lsmooth[cur - 2u * kBiRefSize]);
        grads.push_back(gx + gy);
      }
      if (grads.empty()) continue;
      const size_t q90 = (grads.size() * 9u) / 10u;
      std::nth_element(grads.begin(), grads.begin() + q90, grads.end());
      if (grads[q90] < 0.090f) {
        for (size_t cur : comp) mask_1024[cur] = 0.0f;
      }
    }
  }
}

// Bilinearly resizes upright RGB/RGBA/BGRA u8 to planar [1, 3, 1008, 1008] FP16 in [-1, 1].
MLMultiArray* make_sam31_image_array(const uint8_t* px,
                                     uint32_t src_w,
                                     uint32_t src_h,
                                     uint32_t channels,
                                     bool is_bgra,
                                     std::string& err) {
  NSError* nserr = nil;
  NSArray<NSNumber*>* shape = @[@1, @3, @(kSamImgSize), @(kSamImgSize)];
  MLMultiArray* arr = [[MLMultiArray alloc] initWithShape:shape
                                                 dataType:MLMultiArrayDataTypeFloat16
                                                    error:&nserr];
  if (!arr || nserr) {
    err = "Failed to allocate SAM3.1 image MLMultiArray: " +
          std::string(nserr ? nserr.localizedDescription.UTF8String : "unknown");
    return nil;
  }

  const NSInteger sc = arr.strides[1].integerValue;
  const NSInteger sy_stride = arr.strides[2].integerValue;
  const NSInteger sx_stride = arr.strides[3].integerValue;
  __fp16* base = static_cast<__fp16*>(arr.dataPointer);
  __fp16* ch0 = base + 0 * sc;
  __fp16* ch1 = base + 1 * sc;
  __fp16* ch2 = base + 2 * sc;

  const int r_off = is_bgra ? 2 : 0;
  const int g_off = 1;
  const int b_off = is_bgra ? 0 : 2;
  const float scale_x = float(src_w) / float(kSamImgSize);
  const float scale_y = float(src_h) / float(kSamImgSize);
  constexpr float kNorm = 2.0f / 255.0f;

  // Precompute x interpolation tables
  std::vector<uint32_t> x0_lut(kSamImgSize), x1_lut(kSamImgSize);
  std::vector<float> fx_lut(kSamImgSize);
  for (uint32_t dx = 0; dx < kSamImgSize; ++dx) {
    const float sx = std::clamp((float(dx) + 0.5f) * scale_x - 0.5f, 0.0f, float(src_w - 1u));
    const uint32_t x0 = uint32_t(std::floor(sx));
    x0_lut[dx] = x0;
    x1_lut[dx] = std::min(x0 + 1u, src_w - 1u);
    fx_lut[dx] = sx - float(x0);
  }

  for (uint32_t dy = 0; dy < kSamImgSize; ++dy) {
    const float sy = std::clamp((float(dy) + 0.5f) * scale_y - 0.5f, 0.0f, float(src_h - 1u));
    const uint32_t y0 = uint32_t(std::floor(sy));
    const uint32_t y1 = std::min(y0 + 1u, src_h - 1u);
    const float fy = sy - float(y0);
    const float wy0 = 1.0f - fy;
    const uint8_t* row0 = px + size_t(y0) * src_w * channels;
    const uint8_t* row1 = px + size_t(y1) * src_w * channels;
    const NSInteger row_off = NSInteger(dy) * sy_stride;
    for (uint32_t dx = 0; dx < kSamImgSize; ++dx) {
      const uint32_t x0 = x0_lut[dx];
      const uint32_t x1 = x1_lut[dx];
      const float fx = fx_lut[dx];
      const float wx0 = 1.0f - fx;
      const float w00 = wx0 * wy0, w10 = fx * wy0, w01 = wx0 * fy, w11 = fx * fy;
      const uint8_t* p00 = row0 + size_t(x0) * channels;
      const uint8_t* p10 = row0 + size_t(x1) * channels;
      const uint8_t* p01 = row1 + size_t(x0) * channels;
      const uint8_t* p11 = row1 + size_t(x1) * channels;
      const float r = (w00 * p00[r_off] + w10 * p10[r_off] + w01 * p01[r_off] + w11 * p11[r_off]) * kNorm - 1.0f;
      const float g = (w00 * p00[g_off] + w10 * p10[g_off] + w01 * p01[g_off] + w11 * p11[g_off]) * kNorm - 1.0f;
      const float b = (w00 * p00[b_off] + w10 * p10[b_off] + w01 * p01[b_off] + w11 * p11[b_off]) * kNorm - 1.0f;
      const NSInteger off = row_off + NSInteger(dx) * sx_stride;
      ch0[off] = static_cast<__fp16>(r);
      ch1[off] = static_cast<__fp16>(g);
      ch2[off] = static_cast<__fp16>(b);
    }
  }
  return arr;
}

// Bilinearly resizes upright RGB/RGBA/BGRA u8 to 1024x1024 32BGRA CVPixelBuffer for BiRefNet v2.
CVPixelBufferRef make_birefnet_pixelbuffer(const uint8_t* px,
                                           uint32_t src_w,
                                           uint32_t src_h,
                                           uint32_t channels,
                                           bool is_bgra,
                                           std::string& err) {
  NSDictionary* attrs = @{
    (id)kCVPixelBufferIOSurfacePropertiesKey : @{},
    (id)kCVPixelBufferCGImageCompatibilityKey : @YES,
    (id)kCVPixelBufferCGBitmapContextCompatibilityKey : @YES,
  };
  CVPixelBufferRef pb = nullptr;
  CVReturn cvr = CVPixelBufferCreate(kCFAllocatorDefault, kBiRefSize, kBiRefSize,
                                     kCVPixelFormatType_32BGRA, (__bridge CFDictionaryRef)attrs, &pb);
  if (cvr != kCVReturnSuccess || !pb) {
    err = "CVPixelBufferCreate(1024x1024 BGRA) failed for BiRefNet v2";
    return nullptr;
  }

  CVPixelBufferLockBaseAddress(pb, 0);
  uint8_t* dst_base = static_cast<uint8_t*>(CVPixelBufferGetBaseAddress(pb));
  const size_t dst_bpr = CVPixelBufferGetBytesPerRow(pb);

  const int r_off = is_bgra ? 2 : 0;
  const int g_off = 1;
  const int b_off = is_bgra ? 0 : 2;
  const float scale_x = float(src_w) / float(kBiRefSize);
  const float scale_y = float(src_h) / float(kBiRefSize);

  std::vector<uint32_t> x0_lut(kBiRefSize), x1_lut(kBiRefSize);
  std::vector<float> fx_lut(kBiRefSize);
  for (uint32_t dx = 0; dx < kBiRefSize; ++dx) {
    const float sx = std::clamp((float(dx) + 0.5f) * scale_x - 0.5f, 0.0f, float(src_w - 1u));
    const uint32_t x0 = uint32_t(std::floor(sx));
    x0_lut[dx] = x0;
    x1_lut[dx] = std::min(x0 + 1u, src_w - 1u);
    fx_lut[dx] = sx - float(x0);
  }

  for (uint32_t dy = 0; dy < kBiRefSize; ++dy) {
    const float sy = std::clamp((float(dy) + 0.5f) * scale_y - 0.5f, 0.0f, float(src_h - 1u));
    const uint32_t y0 = uint32_t(std::floor(sy));
    const uint32_t y1 = std::min(y0 + 1u, src_h - 1u);
    const float fy = sy - float(y0);
    const float wy0 = 1.0f - fy;
    const uint8_t* row0 = px + size_t(y0) * src_w * channels;
    const uint8_t* row1 = px + size_t(y1) * src_w * channels;
    uint8_t* drow = dst_base + size_t(dy) * dst_bpr;
    for (uint32_t dx = 0; dx < kBiRefSize; ++dx) {
      const uint32_t x0 = x0_lut[dx];
      const uint32_t x1 = x1_lut[dx];
      const float fx = fx_lut[dx];
      const float wx0 = 1.0f - fx;
      const float w00 = wx0 * wy0, w10 = fx * wy0, w01 = wx0 * fy, w11 = fx * fy;
      const uint8_t* p00 = row0 + size_t(x0) * channels;
      const uint8_t* p10 = row0 + size_t(x1) * channels;
      const uint8_t* p01 = row1 + size_t(x0) * channels;
      const uint8_t* p11 = row1 + size_t(x1) * channels;
      const float r = w00 * p00[r_off] + w10 * p10[r_off] + w01 * p01[r_off] + w11 * p11[r_off];
      const float g = w00 * p00[g_off] + w10 * p10[g_off] + w01 * p01[g_off] + w11 * p11[g_off];
      const float b = w00 * p00[b_off] + w10 * p10[b_off] + w01 * p01[b_off] + w11 * p11[b_off];
      drow[dx * 4 + 0] = uint8_t(std::clamp(int(std::lround(b)), 0, 255));
      drow[dx * 4 + 1] = uint8_t(std::clamp(int(std::lround(g)), 0, 255));
      drow[dx * 4 + 2] = uint8_t(std::clamp(int(std::lround(r)), 0, 255));
      drow[dx * 4 + 3] = 255;
    }
  }

  CVPixelBufferUnlockBaseAddress(pb, 0);
  return pb;
}

// Casts a [1, 32] Float32/Float16 MLMultiArray to a fresh [1, 32] Float16 MLMultiArray.
MLMultiArray* cast_text_mask_to_fp16(MLMultiArray* src, std::string& err) {
  if (!src || src.shape.count < 2 || src.strides.count < 2 ||
      src.shape[1].integerValue < 32) {
    err = "SAM3.1 TextEncoder returned invalid text_mask tensor rank/shape";
    return nil;
  }
  NSError* nserr = nil;
  MLMultiArray* dst = [[MLMultiArray alloc] initWithShape:@[@1, @32]
                                                 dataType:MLMultiArrayDataTypeFloat16
                                                    error:&nserr];
  if (!dst || nserr) {
    err = "Failed to allocate FP16 text_mask MLMultiArray";
    return nil;
  }
  const NSInteger src_s = src.strides[1].integerValue;
  const NSInteger dst_s = dst.strides[1].integerValue;
  __fp16* dptr = static_cast<__fp16*>(dst.dataPointer);
  if (src.dataType == MLMultiArrayDataTypeFloat32) {
    const float* sptr = static_cast<const float*>(src.dataPointer);
    for (int i = 0; i < 32; ++i) dptr[i * dst_s] = static_cast<__fp16>(sptr[i * src_s]);
  } else if (src.dataType == MLMultiArrayDataTypeFloat16) {
    const __fp16* sptr = static_cast<const __fp16*>(src.dataPointer);
    for (int i = 0; i < 32; ++i) dptr[i * dst_s] = sptr[i * src_s];
  } else {
    for (int i = 0; i < 32; ++i) dptr[i * dst_s] = static_cast<__fp16>(src[@[@0, @(i)]].floatValue);
  }
  return dst;
}

// Unpacks [1, 256, H, W] FP16 FPN tensor into row-major [H*W, 256] L2-normalized FP32 matrix
// for fast AMX cblas_sgemv cosine similarity queries.
bool unpack_fpn_l2norm_hwc(MLMultiArray* arr, uint32_t H, uint32_t W, std::vector<float>& out_hwc, std::string& err) {
  if (!arr || arr.shape.count < 4 || arr.strides.count < 4 ||
      arr.shape[1].integerValue < NSInteger(kSamFpnC) ||
      arr.shape[2].integerValue < NSInteger(H) ||
      arr.shape[3].integerValue < NSInteger(W)) {
    err = "SAM3.1 ImageEncoder returned invalid FPN tensor shape/rank";
    return false;
  }
  const size_t HW = size_t(H) * W;
  out_hwc.assign(HW * kSamFpnC, 0.0f);
  const NSInteger sc = arr.strides[1].integerValue;
  const NSInteger sy = arr.strides[2].integerValue;
  const NSInteger sx = arr.strides[3].integerValue;

  if (arr.dataType == MLMultiArrayDataTypeFloat16) {
    const __fp16* base = static_cast<const __fp16*>(arr.dataPointer);
    for (uint32_t c = 0; c < kSamFpnC; ++c) {
      const __fp16* cptr = base + NSInteger(c) * sc;
      for (uint32_t y = 0; y < H; ++y) {
        const __fp16* yptr = cptr + NSInteger(y) * sy;
        const size_t row_pix = size_t(y) * W;
        for (uint32_t x = 0; x < W; ++x) {
          out_hwc[(row_pix + x) * kSamFpnC + c] = float(yptr[NSInteger(x) * sx]);
        }
      }
    }
  } else {
    const float* base = static_cast<const float*>(arr.dataPointer);
    for (uint32_t c = 0; c < kSamFpnC; ++c) {
      const float* cptr = base + NSInteger(c) * sc;
      for (uint32_t y = 0; y < H; ++y) {
        const float* yptr = cptr + NSInteger(y) * sy;
        const size_t row_pix = size_t(y) * W;
        for (uint32_t x = 0; x < W; ++x) {
          out_hwc[(row_pix + x) * kSamFpnC + c] = yptr[NSInteger(x) * sx];
        }
      }
    }
  }

  // Subtract per-frame spatial mean (removes ViT FPN scene/lighting anisotropy cone
  // that otherwise makes warm floodlit bricks & doors score >0.5 against any warm object)
  // before L2-normalizing each 256-dim spatial feature vector.
  std::array<double, kSamFpnC> fmean{};
  for (size_t p = 0; p < HW; ++p) {
    const float* v = out_hwc.data() + p * kSamFpnC;
    for (uint32_t c = 0; c < kSamFpnC; ++c) fmean[c] += double(v[c]);
  }
  const float inv_hw = 1.0f / float(std::max<size_t>(HW, 1u));
  std::array<float, kSamFpnC> fmean_f{};
  for (uint32_t c = 0; c < kSamFpnC; ++c) fmean_f[c] = float(fmean[c]) * inv_hw;

  for (size_t p = 0; p < HW; ++p) {
    float* v = out_hwc.data() + p * kSamFpnC;
    for (uint32_t c = 0; c < kSamFpnC; ++c) v[c] -= fmean_f[c];
    float norm2 = 0.0f;
    vDSP_dotpr(v, 1, v, 1, &norm2, kSamFpnC);
    const float inv = (norm2 > 1e-12f) ? (1.0f / std::sqrt(norm2)) : 0.0f;
    vDSP_vsmul(v, 1, &inv, v, 1, kSamFpnC);
  }
  return true;
}

void l2_normalize_256(float proto[kSamFpnC]) {
  float norm2 = 0.0f;
  vDSP_dotpr(proto, 1, proto, 1, &norm2, kSamFpnC);
  const float inv = (norm2 > 1e-12f) ? (1.0f / std::sqrt(norm2)) : 0.0f;
  vDSP_vsmul(proto, 1, &inv, proto, 1, kSamFpnC);
}

// Center-weighted RoI average prototype inside normalized box [x0, y0, x1, y1].
void pool_box_prototype(const std::vector<float>& hwc,
                        uint32_t H,
                        uint32_t W,
                        const float box[4],
                        float out_proto[kSamFpnC]) {
  std::memset(out_proto, 0, sizeof(float) * kSamFpnC);
  const int ix0 = std::clamp(int(std::floor(box[0] * float(W))), 0, int(W) - 1);
  const int iy0 = std::clamp(int(std::floor(box[1] * float(H))), 0, int(H) - 1);
  const int ix1 = std::clamp(int(std::ceil(box[2] * float(W))) - 1, ix0, int(W) - 1);
  const int iy1 = std::clamp(int(std::ceil(box[3] * float(H))) - 1, iy0, int(H) - 1);
  const float cx = 0.5f * float(ix0 + ix1);
  const float cy = 0.5f * float(iy0 + iy1);
  const float rx = std::max(0.5f * float(ix1 - ix0 + 1), 1.0f);
  const float ry = std::max(0.5f * float(iy1 - iy0 + 1), 1.0f);

  float wsum = 0.0f;
  for (int y = iy0; y <= iy1; ++y) {
    const float dy = (float(y) - cy) / ry;
    for (int x = ix0; x <= ix1; ++x) {
      const float dx = (float(x) - cx) / rx;
      // Gaussian center emphasis reduces background corner bleed inside rectangular boxes.
      const float w = std::exp(-1.5f * (dx * dx + dy * dy));
      const float* v = hwc.data() + (size_t(y) * W + size_t(x)) * kSamFpnC;
      for (uint32_t c = 0; c < kSamFpnC; ++c) out_proto[c] += w * v[c];
      wsum += w;
    }
  }
  if (wsum > 1e-8f) l2_normalize_256(out_proto);
}

// Local 3x3 neighborhood prototype around normalized point (px, py).
void pool_point_prototype(const std::vector<float>& hwc,
                          uint32_t H,
                          uint32_t W,
                          float px,
                          float py,
                          int radius,
                          float out_proto[kSamFpnC]) {
  std::memset(out_proto, 0, sizeof(float) * kSamFpnC);
  const int cx = std::clamp(int(std::lround(px * float(W - 1u))), 0, int(W) - 1);
  const int cy = std::clamp(int(std::lround(py * float(H - 1u))), 0, int(H) - 1);
  float wsum = 0.0f;
  for (int dy = -radius; dy <= radius; ++dy) {
    const int y = std::clamp(cy + dy, 0, int(H) - 1);
    for (int dx = -radius; dx <= radius; ++dx) {
      const int x = std::clamp(cx + dx, 0, int(W) - 1);
      const float w = (dx == 0 && dy == 0) ? 2.0f : 1.0f;
      const float* v = hwc.data() + (size_t(y) * W + size_t(x)) * kSamFpnC;
      for (uint32_t c = 0; c < kSamFpnC; ++c) out_proto[c] += w * v[c];
      wsum += w;
    }
  }
  if (wsum > 1e-8f) l2_normalize_256(out_proto);
}

// Computes cosine similarity map [H * W] = hwc [H*W, 256] * proto [256] via AMX cblas_sgemv.
void compute_cosine_map(const std::vector<float>& hwc,
                        uint32_t H,
                        uint32_t W,
                        const float proto[kSamFpnC],
                        std::vector<float>& out_sim) {
  const int M = int(H * W);
  const int N = int(kSamFpnC);
  out_sim.resize(size_t(M));
  cblas_sgemv(CblasRowMajor, CblasNoTrans, M, N, 1.0f, hwc.data(), N, proto, 1, 0.0f, out_sim.data(), 1);
}

struct CachedText {
  MLMultiArray* features = nil;  // [32, 1, 256] fp16
  MLMultiArray* mask = nil;      // [1, 32] fp16
};

struct CachedFrame {
  bool valid = false;
  uint64_t frame_key = 0;
  uint32_t upright_w = 0;
  uint32_t upright_h = 0;
  MLMultiArray* fpn0 = nil;
  MLMultiArray* fpn1 = nil;
  MLMultiArray* fpn2 = nil;
  MLMultiArray* vis_pos = nil;

  bool has_birefnet = false;
  std::vector<float> birefnet_1024;

  bool has_fpn_norm = false;
  std::vector<float> fpn0_norm_hwc;  // [288*288, 256]
  std::vector<float> fpn1_norm_hwc;  // [144*144, 256]
  std::vector<float> fpn2_norm_hwc;  // [72*72, 256] semantic level
};

}  // namespace

Sam31ModelPaths Sam31ModelPaths::from_models_root(const std::string& models_root) {
  namespace fs = std::filesystem;
  Sam31ModelPaths p;
  p.models_root = models_root;
  const fs::path root(models_root);
  const fs::path sam = root / "sam31";
  p.image_encoder_mlmodelc = (sam / "SAM3.1_ImageEncoder_FP16.mlmodelc").string();
  p.text_encoder_mlmodelc = (sam / "SAM3.1_TextEncoder_FP16.mlmodelc").string();
  p.detector_mlmodelc = (sam / "SAM3.1_Detector_FP16.mlmodelc").string();
  p.geometry_encoder_mlmodelc = (sam / "SAM3.1_GeometryEncoder_FP16.mlmodelc").string();
  p.bpe_vocab_gz = (sam / "bpe_simple_vocab_16e6.txt.gz").string();
  p.birefnet_v2_mlmodelc = (root / "birefnet_v2" / "birefnet_v2_lite_1024_fp16.mlmodelc").string();
  return p;
}

struct Sam31MaskEngine::Impl {
  Sam31ModelPaths paths;
  std::mutex mu;
  bool loaded = false;

  ClipBpeTokenizer tokenizer;
  MLModel* image_encoder = nil;
  MLModel* text_encoder = nil;
  MLModel* detector = nil;
  MLModel* birefnet_v2 = nil;

  std::unordered_map<std::string, CachedText> text_cache;
  CachedFrame frame_cache;

  bool validate_installed(std::string& err) const {
    namespace fs = std::filesystem;
    std::error_code ec;
    const bool sam_ok =
        !paths.image_encoder_mlmodelc.empty() && fs::exists(paths.image_encoder_mlmodelc, ec) &&
        !paths.text_encoder_mlmodelc.empty() && fs::exists(paths.text_encoder_mlmodelc, ec) &&
        !paths.detector_mlmodelc.empty() && fs::exists(paths.detector_mlmodelc, ec) &&
        !paths.bpe_vocab_gz.empty() && fs::exists(paths.bpe_vocab_gz, ec);
    if (!sam_ok) {
      err = model_not_installed_error("sam31", "ai_mask", paths.models_root);
      return false;
    }
    const bool biref_ok =
        !paths.birefnet_v2_mlmodelc.empty() && fs::exists(paths.birefnet_v2_mlmodelc, ec);
    if (!biref_ok) {
      err = model_not_installed_error("birefnet_v2", "ai_mask", paths.models_root);
      return false;
    }
    return true;
  }

  MLModel* load_mlmodelc(const std::string& path, const char* label, std::string& err) {
    NSURL* url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:path.c_str()]];
    MLModelConfiguration* cfg = [[MLModelConfiguration alloc] init];
    // Strictly CPU_AND_GPU (Metal 4 GPU + AMX) per Phase 1 M4 finding:
    // NEVER MLComputeUnitsAll (macOS 26.5 E5RT ANE compiler stalls >90s on ViT/BiRefNet).
    cfg.computeUnits = MLComputeUnitsCPUAndGPU;
    NSError* nserr = nil;
    MLModel* model = [MLModel modelWithContentsOfURL:url configuration:cfg error:&nserr];
    if (!model || nserr) {
      err = std::string("Failed to load CoreML model '") + label + "' from '" + path + "': " +
            (nserr ? nserr.localizedDescription.UTF8String : "unknown error");
      return nil;
    }
    return model;
  }

  bool ensure_loaded_locked(std::string& err) {
    if (loaded) return true;
    if (!validate_installed(err)) return false;

    if (!tokenizer.load_vocab_gz(paths.bpe_vocab_gz, err)) {
      return false;
    }

    @autoreleasepool {
      image_encoder = load_mlmodelc(paths.image_encoder_mlmodelc, "SAM3.1_ImageEncoder_FP16", err);
      if (!image_encoder) return false;
      text_encoder = load_mlmodelc(paths.text_encoder_mlmodelc, "SAM3.1_TextEncoder_FP16", err);
      if (!text_encoder) return false;
      detector = load_mlmodelc(paths.detector_mlmodelc, "SAM3.1_Detector_FP16", err);
      if (!detector) return false;
      birefnet_v2 = load_mlmodelc(paths.birefnet_v2_mlmodelc, "birefnet_v2_lite_1024_fp16", err);
      if (!birefnet_v2) return false;
    }
    loaded = true;
    return true;
  }

  bool ensure_frame_encoded_locked(const uint8_t* upright_px,
                                   uint32_t uw,
                                   uint32_t uh,
                                   uint32_t channels,
                                   bool is_bgra,
                                   uint64_t fkey,
                                   double& out_img_ms,
                                   bool& out_cache_hit,
                                   std::string& err) {
    if (frame_cache.valid && frame_cache.frame_key == fkey &&
        frame_cache.upright_w == uw && frame_cache.upright_h == uh &&
        frame_cache.fpn0 != nil) {
      out_img_ms = 0.0;
      out_cache_hit = true;
      return true;
    }

    out_cache_hit = false;
    const double t0 = now_ms();
    @autoreleasepool {
      MLMultiArray* img_arr = make_sam31_image_array(upright_px, uw, uh, channels, is_bgra, err);
      if (!img_arr) return false;

      NSError* nserr = nil;
      MLDictionaryFeatureProvider* inp = [[MLDictionaryFeatureProvider alloc]
          initWithDictionary:@{@"image" : [MLFeatureValue featureValueWithMultiArray:img_arr]}
                       error:&nserr];
      if (!inp || nserr) {
        err = "Failed to build SAM3.1 ImageEncoder input provider";
        return false;
      }
      id<MLFeatureProvider> out = [image_encoder predictionFromFeatures:inp error:&nserr];
      if (!out || nserr) {
        err = "SAM3.1 ImageEncoder inference failed: " +
              std::string(nserr ? nserr.localizedDescription.UTF8String : "unknown");
        return false;
      }

      frame_cache = CachedFrame{};
      frame_cache.valid = true;
      frame_cache.frame_key = fkey;
      frame_cache.upright_w = uw;
      frame_cache.upright_h = uh;
      frame_cache.fpn0 = [out featureValueForName:@"x_495"].multiArrayValue;
      frame_cache.fpn1 = [out featureValueForName:@"x_497"].multiArrayValue;
      frame_cache.fpn2 = [out featureValueForName:@"x_499"].multiArrayValue;
      frame_cache.vis_pos = [out featureValueForName:@"const_762"].multiArrayValue;
      if (!frame_cache.fpn0 || !frame_cache.fpn1 || !frame_cache.fpn2 || !frame_cache.vis_pos) {
        frame_cache = CachedFrame{};
        err = "SAM3.1 ImageEncoder returned missing FPN feature tensors";
        return false;
      }
    }
    out_img_ms = now_ms() - t0;
    return true;
  }

  bool ensure_birefnet_locked(const uint8_t* upright_px,
                              uint32_t uw,
                              uint32_t uh,
                              uint32_t channels,
                              bool is_bgra,
                              double& out_biref_ms,
                              std::string& err) {
    if (frame_cache.has_birefnet && frame_cache.birefnet_1024.size() == size_t(kBiRefSize) * kBiRefSize) {
      out_biref_ms = 0.0;
      return true;
    }

    const double t0 = now_ms();
    @autoreleasepool {
      CVPixelBufferRef pb = make_birefnet_pixelbuffer(upright_px, uw, uh, channels, is_bgra, err);
      if (!pb) return false;

      NSError* nserr = nil;
      MLDictionaryFeatureProvider* inp = [[MLDictionaryFeatureProvider alloc]
          initWithDictionary:@{@"image" : [MLFeatureValue featureValueWithPixelBuffer:pb]}
                       error:&nserr];
      CVPixelBufferRelease(pb);
      if (!inp || nserr) {
        err = "Failed to build BiRefNet v2 input provider";
        return false;
      }

      id<MLFeatureProvider> out = [birefnet_v2 predictionFromFeatures:inp error:&nserr];
      if (!out || nserr) {
        err = "BiRefNet v2 inference failed: " +
              std::string(nserr ? nserr.localizedDescription.UTF8String : "unknown");
        return false;
      }

      MLMultiArray* mask_arr = [out featureValueForName:@"mask"].multiArrayValue;
      if (!mask_arr || mask_arr.shape.count < 4 || mask_arr.strides.count < 4 ||
          mask_arr.shape[2].integerValue < NSInteger(kBiRefSize) ||
          mask_arr.shape[3].integerValue < NSInteger(kBiRefSize)) {
        err = "BiRefNet v2 returned invalid 'mask' tensor rank/shape";
        return false;
      }

      frame_cache.birefnet_1024.resize(size_t(kBiRefSize) * kBiRefSize);
      const NSInteger sy = mask_arr.strides[2].integerValue;
      const NSInteger sx = mask_arr.strides[3].integerValue;
      float min_v = 1e9f, max_v = -1e9f;
      if (mask_arr.dataType == MLMultiArrayDataTypeFloat16) {
        const __fp16* base = static_cast<const __fp16*>(mask_arr.dataPointer);
        for (uint32_t y = 0; y < kBiRefSize; ++y) {
          const __fp16* row = base + NSInteger(y) * sy;
          float* dst = frame_cache.birefnet_1024.data() + size_t(y) * kBiRefSize;
          for (uint32_t x = 0; x < kBiRefSize; ++x) {
            const float v = float(row[NSInteger(x) * sx]);
            dst[x] = v;
            if (v < min_v) min_v = v;
            if (v > max_v) max_v = v;
          }
        }
      } else {
        const float* base = static_cast<const float*>(mask_arr.dataPointer);
        for (uint32_t y = 0; y < kBiRefSize; ++y) {
          const float* row = base + NSInteger(y) * sy;
          float* dst = frame_cache.birefnet_1024.data() + size_t(y) * kBiRefSize;
          for (uint32_t x = 0; x < kBiRefSize; ++x) {
            const float v = row[NSInteger(x) * sx];
            dst[x] = v;
            if (v < min_v) min_v = v;
            if (v > max_v) max_v = v;
          }
        }
      }
      const bool needs_sigmoid = (min_v < -0.01f || max_v > 1.01f);
      for (float& v : frame_cache.birefnet_1024) {
        v = needs_sigmoid ? fast_sigmoid(v) : clamp01(v);
      }
      frame_cache.has_birefnet = true;
    }
    out_biref_ms = now_ms() - t0;
    return true;
  }

  bool ensure_fpn_norm_locked(std::string& err) {
    if (frame_cache.has_fpn_norm) return true;
    if (!unpack_fpn_l2norm_hwc(frame_cache.fpn0, kSamMaskSize, kSamMaskSize, frame_cache.fpn0_norm_hwc, err)) return false;
    if (!unpack_fpn_l2norm_hwc(frame_cache.fpn1, kSamFpn1Size, kSamFpn1Size, frame_cache.fpn1_norm_hwc, err)) return false;
    if (!unpack_fpn_l2norm_hwc(frame_cache.fpn2, kSamFpn2Size, kSamFpn2Size, frame_cache.fpn2_norm_hwc, err)) return false;
    frame_cache.has_fpn_norm = true;
    return true;
  }

  bool encode_text_locked(const std::string& prompt, CachedText& out_txt, std::string& err) {
    auto it = text_cache.find(prompt);
    if (it != text_cache.end()) {
      out_txt = it->second;
      return true;
    }

    @autoreleasepool {
      const auto ids = tokenizer.encode_32(prompt);
      NSError* nserr = nil;
      MLMultiArray* tok_arr = [[MLMultiArray alloc] initWithShape:@[@1, @32]
                                                         dataType:MLMultiArrayDataTypeInt32
                                                            error:&nserr];
      if (!tok_arr || nserr) {
        err = "Failed to allocate token_ids MLMultiArray";
        return false;
      }
      const NSInteger ts = tok_arr.strides[1].integerValue;
      int32_t* tptr = static_cast<int32_t*>(tok_arr.dataPointer);
      for (size_t i = 0; i < 32; ++i) tptr[NSInteger(i) * ts] = ids[i];

      MLDictionaryFeatureProvider* inp = [[MLDictionaryFeatureProvider alloc]
          initWithDictionary:@{@"token_ids" : [MLFeatureValue featureValueWithMultiArray:tok_arr]}
                       error:&nserr];
      if (!inp || nserr) {
        err = "Failed to build SAM3.1 TextEncoder input provider";
        return false;
      }
      id<MLFeatureProvider> out = [text_encoder predictionFromFeatures:inp error:&nserr];
      if (!out || nserr) {
        err = "SAM3.1 TextEncoder inference failed: " +
              std::string(nserr ? nserr.localizedDescription.UTF8String : "unknown");
        return false;
      }

      MLMultiArray* tf = [out featureValueForName:@"var_2489"].multiArrayValue;
      MLMultiArray* tm_raw = [out featureValueForName:@"var_5"].multiArrayValue;
      if (!tf || !tm_raw) {
        err = "SAM3.1 TextEncoder returned missing outputs";
        return false;
      }
      MLMultiArray* tm_fp16 = cast_text_mask_to_fp16(tm_raw, err);
      if (!tm_fp16) return false;

      CachedText ct;
      ct.features = tf;
      ct.mask = tm_fp16;
      text_cache[prompt] = ct;
      out_txt = ct;
    }
    return true;
  }

  // Runs SAM3.1_Detector for a text prompt and unions detections above `score_thresh` into mask_288.
  bool run_sam_text_prompt_locked(const std::string& prompt,
                                  float score_thresh,
                                  std::vector<float>& out_mask_288,
                                  int32_t& out_hits,
                                  float& out_max_score,
                                  std::string& err) {
    out_mask_288.assign(size_t(kSamMaskSize) * kSamMaskSize, 0.0f);
    out_hits = 0;
    out_max_score = 0.0f;

    CachedText txt;
    if (!encode_text_locked(prompt, txt, err)) return false;

    @autoreleasepool {
      NSError* nserr = nil;
      NSDictionary* dict = @{
        @"fpn_feat0" : [MLFeatureValue featureValueWithMultiArray:frame_cache.fpn0],
        @"fpn_feat1" : [MLFeatureValue featureValueWithMultiArray:frame_cache.fpn1],
        @"fpn_feat2" : [MLFeatureValue featureValueWithMultiArray:frame_cache.fpn2],
        @"vis_pos" : [MLFeatureValue featureValueWithMultiArray:frame_cache.vis_pos],
        @"text_features" : [MLFeatureValue featureValueWithMultiArray:txt.features],
        @"text_mask" : [MLFeatureValue featureValueWithMultiArray:txt.mask],
      };
      MLDictionaryFeatureProvider* inp = [[MLDictionaryFeatureProvider alloc] initWithDictionary:dict error:&nserr];
      if (!inp || nserr) {
        err = "Failed to build SAM3.1 Detector input provider";
        return false;
      }
      id<MLFeatureProvider> out = [detector predictionFromFeatures:inp error:&nserr];
      if (!out || nserr) {
        err = "SAM3.1 Detector inference failed for prompt '" + prompt + "': " +
              std::string(nserr ? nserr.localizedDescription.UTF8String : "unknown");
        return false;
      }

      MLMultiArray* logits_arr = [out featureValueForName:@"var_4806"].multiArrayValue;  // [1, 200]
      MLMultiArray* masks_arr = [out featureValueForName:@"var_5020"].multiArrayValue;   // [1, 200, 288, 288]
      if (!logits_arr || !masks_arr ||
          logits_arr.shape.count < 2 || logits_arr.strides.count < 2 ||
          logits_arr.shape[1].integerValue < NSInteger(kSamNumQueries) ||
          masks_arr.shape.count < 4 || masks_arr.strides.count < 4 ||
          masks_arr.shape[1].integerValue < NSInteger(kSamNumQueries) ||
          masks_arr.shape[2].integerValue < NSInteger(kSamMaskSize) ||
          masks_arr.shape[3].integerValue < NSInteger(kSamMaskSize)) {
        err = "SAM3.1 Detector returned missing or malformed score/mask tensors";
        return false;
      }

      // Read scores [200]
      std::array<float, kSamNumQueries> scores{};
      const NSInteger ls = logits_arr.strides[1].integerValue;
      float min_l = 1e9f, max_l = -1e9f;
      if (logits_arr.dataType == MLMultiArrayDataTypeFloat16) {
        const __fp16* lp = static_cast<const __fp16*>(logits_arr.dataPointer);
        for (uint32_t q = 0; q < kSamNumQueries; ++q) {
          const float v = float(lp[NSInteger(q) * ls]);
          scores[q] = v;
          if (v < min_l) min_l = v;
          if (v > max_l) max_l = v;
        }
      } else {
        const float* lp = static_cast<const float*>(logits_arr.dataPointer);
        for (uint32_t q = 0; q < kSamNumQueries; ++q) {
          const float v = lp[NSInteger(q) * ls];
          scores[q] = v;
          if (v < min_l) min_l = v;
          if (v > max_l) max_l = v;
        }
      }
      const bool scores_are_logits = (min_l < -0.01f || max_l > 1.01f);
      for (uint32_t q = 0; q < kSamNumQueries; ++q) {
        scores[q] = scores_are_logits ? fast_sigmoid(scores[q]) : clamp01(scores[q]);
        if (scores[q] > out_max_score) out_max_score = scores[q];
      }

      // Collect kept queries
      std::vector<uint32_t> keep;
      for (uint32_t q = 0; q < kSamNumQueries; ++q) {
        if (scores[q] >= score_thresh) keep.push_back(q);
      }
      out_hits = int32_t(keep.size());
      if (keep.empty()) return true;

      // Union sigmoid(mask_logits) across kept queries
      const NSInteger mq = masks_arr.strides[1].integerValue;
      const NSInteger my = masks_arr.strides[2].integerValue;
      const NSInteger mx = masks_arr.strides[3].integerValue;
      if (masks_arr.dataType == MLMultiArrayDataTypeFloat16) {
        const __fp16* base = static_cast<const __fp16*>(masks_arr.dataPointer);
        for (uint32_t q : keep) {
          const __fp16* qptr = base + NSInteger(q) * mq;
          for (uint32_t y = 0; y < kSamMaskSize; ++y) {
            const __fp16* yptr = qptr + NSInteger(y) * my;
            float* dst = out_mask_288.data() + size_t(y) * kSamMaskSize;
            for (uint32_t x = 0; x < kSamMaskSize; ++x) {
              const float prob = fast_sigmoid(float(yptr[NSInteger(x) * mx]));
              if (prob > dst[x]) dst[x] = prob;
            }
          }
        }
      } else {
        const float* base = static_cast<const float*>(masks_arr.dataPointer);
        for (uint32_t q : keep) {
          const float* qptr = base + NSInteger(q) * mq;
          for (uint32_t y = 0; y < kSamMaskSize; ++y) {
            const float* yptr = qptr + NSInteger(y) * my;
            float* dst = out_mask_288.data() + size_t(y) * kSamMaskSize;
            for (uint32_t x = 0; x < kSamMaskSize; ++x) {
              const float prob = fast_sigmoid(yptr[NSInteger(x) * mx]);
              if (prob > dst[x]) dst[x] = prob;
            }
          }
        }
      }
    }
    return true;
  }

  // Multi-scale mean-centered discriminative FPN visual exemplar matcher.
  // Combines high-level semantic FPN2 (72x72) with spatial FPN1/FPN0 prototypes,
  // multi-scale local-ring negative contrast, and q95 background calibration so
  // matching semantic instances are isolated cleanly without leaking onto shoes,
  // floor boxes, bricks, doors, or pavement shadows.
  bool run_fpn_exemplar_locked(const float box[4],
                               std::vector<float>& out_mask_288,
                               int32_t& out_hits,
                               float& out_max_score,
                               std::string& err) {
    if (!ensure_fpn_norm_locked(err)) return false;
    float proto0[kSamFpnC], proto1[kSamFpnC], proto2[kSamFpnC];
    pool_box_prototype(frame_cache.fpn0_norm_hwc, kSamMaskSize, kSamMaskSize, box, proto0);
    pool_box_prototype(frame_cache.fpn1_norm_hwc, kSamFpn1Size, kSamFpn1Size, box, proto1);
    pool_box_prototype(frame_cache.fpn2_norm_hwc, kSamFpn2Size, kSamFpn2Size, box, proto2);

    const int ix0 = std::clamp(int(std::floor(box[0] * float(kSamMaskSize))), 0, int(kSamMaskSize) - 1);
    const int iy0 = std::clamp(int(std::floor(box[1] * float(kSamMaskSize))), 0, int(kSamMaskSize) - 1);
    const int ix1 = std::clamp(int(std::ceil(box[2] * float(kSamMaskSize))) - 1, ix0, int(kSamMaskSize) - 1);
    const int iy1 = std::clamp(int(std::ceil(box[3] * float(kSamMaskSize))) - 1, iy0, int(kSamMaskSize) - 1);

    // Local ring background around the exemplar box at both FPN0 and semantic FPN2.
    float bg0[kSamFpnC] = {}, bg2[kSamFpnC] = {};
    const int pad = std::max(6, std::min(24, (ix1 - ix0 + iy1 - iy0) / 2 + 4));
    const int rx0 = std::max(0, ix0 - pad), ry0 = std::max(0, iy0 - pad);
    const int rx1 = std::min(int(kSamMaskSize) - 1, ix1 + pad), ry1 = std::min(int(kSamMaskSize) - 1, iy1 + pad);
    int bg_cnt = 0;
    for (int y = ry0; y <= ry1; ++y) {
      for (int x = rx0; x <= rx1; ++x) {
        if (x >= ix0 && x <= ix1 && y >= iy0 && y <= iy1) continue;
        const float* v = frame_cache.fpn0_norm_hwc.data() + (size_t(y) * kSamMaskSize + size_t(x)) * kSamFpnC;
        for (uint32_t c = 0; c < kSamFpnC; ++c) bg0[c] += v[c];
        ++bg_cnt;
      }
    }
    if (bg_cnt > 0) l2_normalize_256(bg0);

    const int ix2_0 = std::clamp(int(std::floor(box[0] * float(kSamFpn2Size))), 0, int(kSamFpn2Size) - 1);
    const int iy2_0 = std::clamp(int(std::floor(box[1] * float(kSamFpn2Size))), 0, int(kSamFpn2Size) - 1);
    const int ix2_1 = std::clamp(int(std::ceil(box[2] * float(kSamFpn2Size))) - 1, ix2_0, int(kSamFpn2Size) - 1);
    const int iy2_1 = std::clamp(int(std::ceil(box[3] * float(kSamFpn2Size))) - 1, iy2_0, int(kSamFpn2Size) - 1);
    const int pad2 = std::max(2, std::min(8, (ix2_1 - ix2_0 + iy2_1 - iy2_0) / 2 + 2));
    int bg2_cnt = 0;
    for (int y = std::max(0, iy2_0 - pad2); y <= std::min(int(kSamFpn2Size) - 1, iy2_1 + pad2); ++y) {
      for (int x = std::max(0, ix2_0 - pad2); x <= std::min(int(kSamFpn2Size) - 1, ix2_1 + pad2); ++x) {
        if (x >= ix2_0 && x <= ix2_1 && y >= iy2_0 && y <= iy2_1) continue;
        const float* v = frame_cache.fpn2_norm_hwc.data() + (size_t(y) * kSamFpn2Size + size_t(x)) * kSamFpnC;
        for (uint32_t c = 0; c < kSamFpnC; ++c) bg2[c] += v[c];
        ++bg2_cnt;
      }
    }
    if (bg2_cnt > 0) l2_normalize_256(bg2);

    const size_t N = size_t(kSamMaskSize) * kSamMaskSize;
    std::vector<float> sim0, sim1, sim2, sim_bg0, sim_bg2;
    std::vector<float> sim1_up(N), sim2_up(N), sim_bg2_up(N, 0.0f);
    compute_cosine_map(frame_cache.fpn0_norm_hwc, kSamMaskSize, kSamMaskSize, proto0, sim0);
    compute_cosine_map(frame_cache.fpn1_norm_hwc, kSamFpn1Size, kSamFpn1Size, proto1, sim1);
    compute_cosine_map(frame_cache.fpn2_norm_hwc, kSamFpn2Size, kSamFpn2Size, proto2, sim2);
    resample_mask_bilinear_f32(sim1.data(), kSamFpn1Size, kSamFpn1Size, sim1_up.data(), kSamMaskSize, kSamMaskSize);
    resample_mask_bilinear_f32(sim2.data(), kSamFpn2Size, kSamFpn2Size, sim2_up.data(), kSamMaskSize, kSamMaskSize);
    if (bg_cnt > 0) compute_cosine_map(frame_cache.fpn0_norm_hwc, kSamMaskSize, kSamMaskSize, bg0, sim_bg0);
    if (bg2_cnt > 0) {
      compute_cosine_map(frame_cache.fpn2_norm_hwc, kSamFpn2Size, kSamFpn2Size, bg2, sim_bg2);
      resample_mask_bilinear_f32(sim_bg2.data(), kSamFpn2Size, kSamFpn2Size, sim_bg2_up.data(), kSamMaskSize, kSamMaskSize);
    }

    std::vector<float> sim(N);
    for (size_t i = 0; i < N; ++i) {
      const float fg = 0.25f * sim0[i] + 0.30f * sim1_up[i] + 0.45f * sim2_up[i];
      const float bp0 = (bg_cnt > 0) ? std::max(0.0f, sim_bg0[i]) : 0.0f;
      const float bp2 = (bg2_cnt > 0) ? std::max(0.0f, sim_bg2_up[i]) : 0.0f;
      sim[i] = fg - 0.35f * (0.45f * bp0 + 0.55f * bp2);
    }

    // Measure self-similarity inside exemplar box core vs upper-tail global background (q95)
    std::vector<float> box_sims;
    box_sims.reserve(size_t((ix1 - ix0 + 1) * (iy1 - iy0 + 1)));
    for (int y = iy0; y <= iy1; ++y) {
      for (int x = ix0; x <= ix1; ++x) {
        box_sims.push_back(sim[size_t(y) * kSamMaskSize + size_t(x)]);
      }
    }
    std::sort(box_sims.begin(), box_sims.end());
    const float self_q75 = box_sims.empty() ? 0.75f : box_sims[(box_sims.size() * 3) / 4];
    const float self_q50 = box_sims.empty() ? 0.60f : box_sims[box_sims.size() / 2];

    std::vector<float> global_samp;
    global_samp.reserve(N / 16u + 1u);
    for (size_t i = 0; i < N; i += 16u) global_samp.push_back(sim[i]);
    std::sort(global_samp.begin(), global_samp.end());
    const float bg_q95 = global_samp.empty() ? 0.25f : global_samp[(global_samp.size() * 95) / 100];

    const float gap = std::max(self_q75 - bg_q95, 0.08f);
    const float lo = std::max(bg_q95 + 0.30f * gap, std::min(self_q50 * 0.72f, 0.48f));
    const float hi = std::max(lo + 0.08f, std::min(self_q75 - 0.02f, lo + 0.20f));

    out_mask_288.resize(N);
    out_max_score = 0.0f;
    for (size_t i = 0; i < N; ++i) {
      out_mask_288[i] = smoothstep_f(lo, hi, sim[i]);
      if (sim[i] > out_max_score) out_max_score = sim[i];
    }

    // Count distinct connected components >= 0.5 for diagnostics
    std::vector<uint8_t> visited(N, 0);
    int32_t comps = 0;
    for (uint32_t y = 0; y < kSamMaskSize; ++y) {
      for (uint32_t x = 0; x < kSamMaskSize; ++x) {
        const size_t idx = size_t(y) * kSamMaskSize + x;
        if (visited[idx] || out_mask_288[idx] < 0.5f) continue;
        std::queue<uint32_t> q;
        q.push(uint32_t(idx));
        visited[idx] = 1;
        int area = 0;
        while (!q.empty()) {
          const uint32_t cur = q.front();
          q.pop();
          ++area;
          const uint32_t cx = cur % kSamMaskSize;
          const uint32_t cy = cur / kSamMaskSize;
          const int dx[4] = {-1, 1, 0, 0};
          const int dy[4] = {0, 0, -1, 1};
          for (int k = 0; k < 4; ++k) {
            const int nx = int(cx) + dx[k];
            const int ny = int(cy) + dy[k];
            if (nx < 0 || ny < 0 || nx >= int(kSamMaskSize) || ny >= int(kSamMaskSize)) continue;
            const size_t nidx = size_t(ny) * kSamMaskSize + size_t(nx);
            if (!visited[nidx] && out_mask_288[nidx] >= 0.5f) {
              visited[nidx] = 1;
              q.push(uint32_t(nidx));
            }
          }
        }
        if (area >= 4) ++comps;
      }
    }
    out_hits = comps;
    return true;
  }

  // Multi-scale FPN visual matcher for single target `box` (discriminative fg vs ring-bg inside box).
  bool run_fpn_box_locked(const float box[4],
                          std::vector<float>& out_mask_288,
                          int32_t& out_hits,
                          float& out_max_score,
                          std::string& err) {
    if (!ensure_fpn_norm_locked(err)) return false;
    float proto0[kSamFpnC], proto1[kSamFpnC];
    pool_box_prototype(frame_cache.fpn0_norm_hwc, kSamMaskSize, kSamMaskSize, box, proto0);
    pool_box_prototype(frame_cache.fpn1_norm_hwc, kSamFpn1Size, kSamFpn1Size, box, proto1);

    // Sample local ring background outside box
    float bg0[kSamFpnC] = {};
    const int ix0 = std::clamp(int(std::floor(box[0] * float(kSamMaskSize))), 0, int(kSamMaskSize) - 1);
    const int iy0 = std::clamp(int(std::floor(box[1] * float(kSamMaskSize))), 0, int(kSamMaskSize) - 1);
    const int ix1 = std::clamp(int(std::ceil(box[2] * float(kSamMaskSize))) - 1, ix0, int(kSamMaskSize) - 1);
    const int iy1 = std::clamp(int(std::ceil(box[3] * float(kSamMaskSize))) - 1, iy0, int(kSamMaskSize) - 1);
    const int pad = std::max(4, std::min(20, (ix1 - ix0 + iy1 - iy0) / 8));
    const int rx0 = std::max(0, ix0 - pad), ry0 = std::max(0, iy0 - pad);
    const int rx1 = std::min(int(kSamMaskSize) - 1, ix1 + pad), ry1 = std::min(int(kSamMaskSize) - 1, iy1 + pad);
    int bg_cnt = 0;
    for (int y = ry0; y <= ry1; ++y) {
      for (int x = rx0; x <= rx1; ++x) {
        if (x >= ix0 && x <= ix1 && y >= iy0 && y <= iy1) continue;
        const float* v = frame_cache.fpn0_norm_hwc.data() + (size_t(y) * kSamMaskSize + size_t(x)) * kSamFpnC;
        for (uint32_t c = 0; c < kSamFpnC; ++c) bg0[c] += v[c];
        ++bg_cnt;
      }
    }
    if (bg_cnt > 0) l2_normalize_256(bg0);

    std::vector<float> sim0, sim1, sim_bg0, sim1_up(size_t(kSamMaskSize) * kSamMaskSize);
    compute_cosine_map(frame_cache.fpn0_norm_hwc, kSamMaskSize, kSamMaskSize, proto0, sim0);
    compute_cosine_map(frame_cache.fpn1_norm_hwc, kSamFpn1Size, kSamFpn1Size, proto1, sim1);
    resample_mask_bilinear_f32(sim1.data(), kSamFpn1Size, kSamFpn1Size, sim1_up.data(), kSamMaskSize, kSamMaskSize);
    if (bg_cnt > 0) compute_cosine_map(frame_cache.fpn0_norm_hwc, kSamMaskSize, kSamMaskSize, bg0, sim_bg0);

    const size_t N = size_t(kSamMaskSize) * kSamMaskSize;
    std::vector<float> score(N);
    out_max_score = -1e9f;
    for (size_t i = 0; i < N; ++i) {
      const float fg = 0.65f * sim0[i] + 0.35f * sim1_up[i];
      const float bg = (bg_cnt > 0) ? sim_bg0[i] : 0.0f;
      score[i] = fg - 0.45f * bg;
      if (score[i] > out_max_score) out_max_score = score[i];
    }

    // Center score inside box
    std::vector<float> box_sc;
    for (int y = iy0; y <= iy1; ++y) {
      for (int x = ix0; x <= ix1; ++x) box_sc.push_back(score[size_t(y) * kSamMaskSize + size_t(x)]);
    }
    std::sort(box_sc.begin(), box_sc.end());
    const float sc_med = box_sc.empty() ? 0.3f : box_sc[box_sc.size() / 2];
    const float sc_q25 = box_sc.empty() ? 0.15f : box_sc[box_sc.size() / 4];
    const float lo = std::min(sc_q25, sc_med - 0.18f);
    const float hi = std::max(lo + 0.08f, sc_med - 0.02f);

    out_mask_288.assign(N, 0.0f);
    const int mx0 = std::max(0, ix0 - 4), my0 = std::max(0, iy0 - 4);
    const int mx1 = std::min(int(kSamMaskSize) - 1, ix1 + 4), my1 = std::min(int(kSamMaskSize) - 1, iy1 + 4);
    int pos_cnt = 0;
    for (int y = my0; y <= my1; ++y) {
      for (int x = mx0; x <= mx1; ++x) {
        const size_t idx = size_t(y) * kSamMaskSize + size_t(x);
        // Gentle spatial window outside exact box boundary
        const float dx_out = float(std::max({0, ix0 - x, x - ix1})) / 4.0f;
        const float dy_out = float(std::max({0, iy0 - y, y - iy1})) / 4.0f;
        const float win = 1.0f - clamp01(std::sqrt(dx_out * dx_out + dy_out * dy_out));
        const float v = smoothstep_f(lo, hi, score[idx]) * win;
        out_mask_288[idx] = v;
        if (v >= 0.5f) ++pos_cnt;
      }
    }
    out_hits = pos_cnt > 0 ? 1 : 0;
    return true;
  }

  // Multi-scale FPN interactive `point` matcher supporting fg (label=1) and bg (label=0) exclusion points.
  bool run_fpn_points_locked(const std::vector<AiMaskPoint>& pts,
                             std::vector<float>& out_mask_288,
                             int32_t& out_hits,
                             float& out_max_score,
                             std::string& err) {
    if (!ensure_fpn_norm_locked(err)) return false;
    const size_t N = size_t(kSamMaskSize) * kSamMaskSize;
    out_mask_288.assign(N, 0.0f);
    out_hits = 0;
    out_max_score = 0.0f;

    std::vector<AiMaskPoint> fg_pts, bg_pts;
    for (const auto& pt : pts) {
      if (pt.label == 0) bg_pts.push_back(pt);
      else fg_pts.push_back(pt);
    }
    if (fg_pts.empty()) return true;

    std::vector<float> fg_sim(N, -1e9f);
    std::vector<float> s0, s1, s1_up(N);
    for (const auto& pt : fg_pts) {
      float p0[kSamFpnC], p1[kSamFpnC];
      pool_point_prototype(frame_cache.fpn0_norm_hwc, kSamMaskSize, kSamMaskSize, pt.x, pt.y, 1, p0);
      pool_point_prototype(frame_cache.fpn1_norm_hwc, kSamFpn1Size, kSamFpn1Size, pt.x, pt.y, 1, p1);
      compute_cosine_map(frame_cache.fpn0_norm_hwc, kSamMaskSize, kSamMaskSize, p0, s0);
      compute_cosine_map(frame_cache.fpn1_norm_hwc, kSamFpn1Size, kSamFpn1Size, p1, s1);
      resample_mask_bilinear_f32(s1.data(), kSamFpn1Size, kSamFpn1Size, s1_up.data(), kSamMaskSize, kSamMaskSize);
      for (size_t i = 0; i < N; ++i) {
        const float comb = 0.65f * s0[i] + 0.35f * s1_up[i];
        if (comb > fg_sim[i]) fg_sim[i] = comb;
      }
    }

    std::vector<float> bg_sim(N, -1e9f);
    const bool has_bg = !bg_pts.empty();
    if (has_bg) {
      for (const auto& pt : bg_pts) {
        float p0[kSamFpnC], p1[kSamFpnC];
        pool_point_prototype(frame_cache.fpn0_norm_hwc, kSamMaskSize, kSamMaskSize, pt.x, pt.y, 1, p0);
        pool_point_prototype(frame_cache.fpn1_norm_hwc, kSamFpn1Size, kSamFpn1Size, pt.x, pt.y, 1, p1);
        compute_cosine_map(frame_cache.fpn0_norm_hwc, kSamMaskSize, kSamMaskSize, p0, s0);
        compute_cosine_map(frame_cache.fpn1_norm_hwc, kSamFpn1Size, kSamFpn1Size, p1, s1);
        resample_mask_bilinear_f32(s1.data(), kSamFpn1Size, kSamFpn1Size, s1_up.data(), kSamMaskSize, kSamMaskSize);
        for (size_t i = 0; i < N; ++i) {
          const float comb = 0.65f * s0[i] + 0.35f * s1_up[i];
          if (comb > bg_sim[i]) bg_sim[i] = comb;
        }
      }
    }

    // Calibrate fg/bg discrimination relative to the seed's own margin so ViT FPN
    // anisotropy on uniform regions never collapses the clicked object to 1 pixel.
    std::vector<float> samp;
    samp.reserve(N / 16u + 1u);
    for (size_t i = 0; i < N; i += 16u) samp.push_back(fg_sim[i]);
    std::sort(samp.begin(), samp.end());
    const float bg_med = samp.empty() ? 0.25f : samp[samp.size() / 2];

    std::vector<float> margin(N, 0.0f);
    for (size_t i = 0; i < N; ++i) {
      margin[i] = has_bg ? (fg_sim[i] - bg_sim[i]) : (fg_sim[i] - bg_med);
    }

    float seed_margin = 0.0f;
    for (const auto& pt : fg_pts) {
      const int sx = std::clamp(int(std::lround(pt.x * float(kSamMaskSize - 1u))), 0, int(kSamMaskSize) - 1);
      const int sy = std::clamp(int(std::lround(pt.y * float(kSamMaskSize - 1u))), 0, int(kSamMaskSize) - 1);
      const size_t sidx = size_t(sy) * kSamMaskSize + size_t(sx);
      if (fg_sim[sidx] > out_max_score) out_max_score = fg_sim[sidx];
      if (margin[sidx] > seed_margin) seed_margin = margin[sidx];
    }
    const float inv_seed_margin = 1.0f / std::max(seed_margin, 0.025f);
    const float rel_connect = 0.28f;

    // Flood-fill connected component(s) starting from foreground points, respecting background exclusions
    std::vector<uint8_t> reached(N, 0);
    std::queue<uint32_t> q;
    for (const auto& pt : fg_pts) {
      const int sx = std::clamp(int(std::lround(pt.x * float(kSamMaskSize - 1u))), 0, int(kSamMaskSize) - 1);
      const int sy = std::clamp(int(std::lround(pt.y * float(kSamMaskSize - 1u))), 0, int(kSamMaskSize) - 1);
      const size_t idx = size_t(sy) * kSamMaskSize + size_t(sx);
      if (!reached[idx]) {
        reached[idx] = 1;
        q.push(uint32_t(idx));
      }
    }
    while (!q.empty()) {
      const uint32_t cur = q.front();
      q.pop();
      const uint32_t cx = cur % kSamMaskSize;
      const uint32_t cy = cur / kSamMaskSize;
      const int dx[4] = {-1, 1, 0, 0};
      const int dy[4] = {0, 0, -1, 1};
      for (int k = 0; k < 4; ++k) {
        const int nx = int(cx) + dx[k];
        const int ny = int(cy) + dy[k];
        if (nx < 0 || ny < 0 || nx >= int(kSamMaskSize) || ny >= int(kSamMaskSize)) continue;
        const size_t nidx = size_t(ny) * kSamMaskSize + size_t(nx);
        if (reached[nidx]) continue;
        const float rel = margin[nidx] * inv_seed_margin;
        if (rel < rel_connect) continue;
        if (has_bg && margin[nidx] <= 0.0f) continue;
        reached[nidx] = 1;
        q.push(uint32_t(nidx));
      }
    }

    int pos = 0;
    for (size_t i = 0; i < N; ++i) {
      if (!reached[i]) continue;
      const float rel = margin[i] * inv_seed_margin;
      const float v = smoothstep_f(0.20f, 0.55f, rel);
      out_mask_288[i] = v;
      if (v >= 0.5f) ++pos;
    }
    out_hits = pos > 0 ? int32_t(fg_pts.size()) : 0;
    return true;
  }
};

Sam31MaskEngine::Sam31MaskEngine(Sam31ModelPaths paths) : impl_(std::make_unique<Impl>()) {
  impl_->paths = std::move(paths);
}

Sam31MaskEngine::~Sam31MaskEngine() = default;

bool Sam31MaskEngine::validate_installed(std::string& err) const {
  return impl_->validate_installed(err);
}

bool Sam31MaskEngine::ensure_loaded(std::string& err) {
  CoreMlProcessLock coreml_lock;
  std::lock_guard<std::mutex> lk(impl_->mu);
  return impl_->ensure_loaded_locked(err);
}

void Sam31MaskEngine::clear_frame_cache() {
  std::lock_guard<std::mutex> lk(impl_->mu);
  impl_->frame_cache = CachedFrame{};
}

bool Sam31MaskEngine::compute_mask_upright_u8(const uint8_t* upright_pixels,
                                              uint32_t upright_w,
                                              uint32_t upright_h,
                                              uint32_t channels,
                                              bool is_bgra,
                                              uint32_t exif_orientation,
                                              uint32_t out_sensor_w,
                                              uint32_t out_sensor_h,
                                              const AiMaskSpec& spec,
                                              Sam31MaskResult& out,
                                              std::string& err,
                                              uint64_t frame_key,
                                              bool keep_upright_mask) {
  out = Sam31MaskResult{};
  err.clear();
  const double t_total0 = now_ms();

  if (!upright_pixels || upright_w == 0 || upright_h == 0 || (channels != 3 && channels != 4)) {
    err = "Invalid upright input image passed to Sam31MaskEngine";
    return false;
  }
  if (!is_supported_ai_mode(spec.mode)) {
    err = "[UNKNOWN_AI_MODE] Unsupported AI mask mode '" + spec.mode +
          "'; supported modes: " + kSupportedAiModesList;
    return false;
  }
  if (spec.mode == "text") {
    bool blank = true;
    for (unsigned char c : spec.prompt) {
      if (!std::isspace(c)) { blank = false; break; }
    }
    if (blank) {
      err = "[MISSING_AI_PROMPT] AI mask mode 'text' requires a non-empty string 'prompt'";
      return false;
    }
  }
  if (spec.mode == "exemplar") {
    const bool box_ok = spec.has_box &&
                        spec.box[0] >= 0.0f && spec.box[1] >= 0.0f &&
                        spec.box[2] <= 1.0f && spec.box[3] <= 1.0f &&
                        spec.box[2] > spec.box[0] && spec.box[3] > spec.box[1];
    if (!box_ok) {
      err = "[MISSING_EXEMPLAR_BOX] AI mask mode 'exemplar' requires normalized box [x0,y0,x1,y1] with x1>x0, y1>y0";
      return false;
    }
  }

  CoreMlProcessLock coreml_lock;
  std::lock_guard<std::mutex> lk(impl_->mu);
  if (!impl_->ensure_loaded_locked(err)) return false;

  const uint64_t fkey = (frame_key != 0) ? frame_key
                                         : hash_frame_u8(upright_pixels, upright_w, upright_h, channels, is_bgra);

  if (!impl_->ensure_frame_encoded_locked(upright_pixels, upright_w, upright_h, channels, is_bgra, fkey,
                                          out.image_encoder_ms, out.image_cache_hit, err)) {
    return false;
  }

  // Determine working matte resolution (1024x1024 when BiRefNet is involved, 288x288 otherwise)
  uint32_t work_w = kSamMaskSize, work_h = kSamMaskSize;
  std::vector<float> work_mask;

  const double t_prompt0 = now_ms();
  auto union_prompts = [&](const std::vector<std::pair<std::string, float>>& prompts,
                           std::vector<float>& dst_288) -> bool {
    dst_288.assign(size_t(kSamMaskSize) * kSamMaskSize, 0.0f);
    for (const auto& [p, thr] : prompts) {
      std::vector<float> m;
      int32_t hits = 0;
      float msc = 0.0f;
      if (!impl_->run_sam_text_prompt_locked(p, thr, m, hits, msc, err)) return false;
      out.detection_count += hits;
      if (msc > out.max_score) out.max_score = msc;
      for (size_t i = 0; i < dst_288.size(); ++i) {
        if (m[i] > dst_288[i]) dst_288[i] = m[i];
      }
    }
    return true;
  };

  if (spec.mode == "text") {
    if (!impl_->run_sam_text_prompt_locked(spec.prompt, 0.35f, work_mask, out.detection_count, out.max_score, err)) {
      return false;
    }
    // Check if primary threshold yielded 0 detections or very sparse (<0.5%) coverage
    // when secondary queries sit in [0.24..0.35) (e.g. glowing sheet music / subtle scarves).
    size_t pos_px = 0;
    for (float v : work_mask) if (v >= 0.5f) ++pos_px;
    const float cov_frac = float(pos_px) / float(std::max<size_t>(work_mask.size(), 1u));
    if ((out.detection_count == 0 || cov_frac < 0.005f) && out.max_score >= 0.24f) {
      if (!impl_->run_sam_text_prompt_locked(spec.prompt, 0.24f, work_mask, out.detection_count, out.max_score, err)) {
        return false;
      }
    }
  } else if (spec.mode == "subject" || spec.mode == "background") {
    if (!impl_->ensure_birefnet_locked(upright_pixels, upright_w, upright_h, channels, is_bgra,
                                       out.birefnet_ms, err)) {
      return false;
    }
    std::vector<float> sam_person;
    if (!union_prompts({{"person", 0.35f}}, sam_person)) return false;
    work_w = kBiRefSize;
    work_h = kBiRefSize;
    std::vector<float> sam_up(size_t(kBiRefSize) * kBiRefSize);
    resample_mask_bilinear_f32(sam_person.data(), kSamMaskSize, kSamMaskSize, sam_up.data(), kBiRefSize, kBiRefSize);
    work_mask.resize(size_t(kBiRefSize) * kBiRefSize);
    for (size_t i = 0; i < work_mask.size(); ++i) {
      const float br = impl_->frame_cache.birefnet_1024[i];
      // Preserve BiRefNet v2's hair-accurate 1024x1024 alpha boundaries while adding
      // high-confidence SAM 3.1 person interiors (distant choir members / raised hands).
      const float sam_core = smoothstep_f(0.55f, 0.85f, sam_up[i]);
      const float subj = std::max(br, sam_core);
      work_mask[i] = (spec.mode == "background") ? (1.0f - subj) : subj;
    }
  } else if (spec.mode == "sky") {
    if (!impl_->run_sam_text_prompt_locked("sky", 0.35f, work_mask, out.detection_count, out.max_score, err)) {
      return false;
    }
  } else if (spec.mode == "skin") {
    // Multi-prompt union catches faces, hands, and raised fingertips while avoiding
    // dark garment collars ("neck" previously bled onto jacket collars behind beards)
    // and winter gloves (which SAM detects under "hand" unless explicitly subtracted).
    std::vector<float> sam_skin, sam_garment, sam_glove;
    if (!union_prompts({{"face", 0.35f}, {"hand", 0.30f}, {"fingers", 0.32f}, {"skin", 0.42f}}, sam_skin)) {
      return false;
    }
    if (!union_prompts({{"coat", 0.42f}, {"jacket", 0.42f}, {"collar", 0.40f}}, sam_garment)) {
      return false;
    }
    if (!union_prompts({{"glove", 0.30f}}, sam_glove)) {
      return false;
    }
    work_mask.resize(sam_skin.size());
    for (size_t i = 0; i < work_mask.size(); ++i) {
      // Exclude garment collars (except strong skin) and gloved hands cleanly.
      const float g_excl = smoothstep_f(0.45f, 0.78f, sam_garment[i]) * (1.0f - smoothstep_f(0.70f, 0.90f, sam_skin[i]));
      const float glove_excl = smoothstep_f(0.28f, 0.58f, sam_glove[i]);
      work_mask[i] = sam_skin[i] * (1.0f - g_excl) * (1.0f - glove_excl);
    }
  } else if (spec.mode == "hair") {
    if (!impl_->ensure_birefnet_locked(upright_pixels, upright_w, upright_h, channels, is_bgra,
                                       out.birefnet_ms, err)) {
      return false;
    }
    std::vector<float> sam_hair, sam_headwear, sam_fg_excl;
    if (!union_prompts({{"hair", 0.34f}}, sam_hair)) return false;
    if (!union_prompts({{"beanie", 0.30f}, {"knit cap", 0.32f}, {"hat", 0.32f}, {"cap", 0.36f}, {"hood", 0.32f}}, sam_headwear)) return false;
    if (!union_prompts({{"face", 0.35f}, {"neck", 0.35f}, {"collar", 0.35f}, {"scarf", 0.35f}, {"coat", 0.35f}, {"jacket", 0.35f}}, sam_fg_excl)) return false;
    for (size_t i = 0; i < sam_hair.size(); ++i) {
      const float hw_excl = 1.0f - smoothstep_f(0.24f, 0.55f, sam_headwear[i]);
      const float fg_excl = smoothstep_f(0.35f, 0.68f, sam_fg_excl[i]) * (1.0f - smoothstep_f(0.62f, 0.88f, sam_hair[i]));
      sam_hair[i] = smoothstep_f(0.32f, 0.64f, sam_hair[i]) * hw_excl * (1.0f - fg_excl);
    }
    work_w = kBiRefSize;
    work_h = kBiRefSize;
    std::vector<float> sam_up(size_t(kBiRefSize) * kBiRefSize);
    resample_mask_bilinear_f32(sam_hair.data(), kSamMaskSize, kSamMaskSize, sam_up.data(), kBiRefSize, kBiRefSize);
    work_mask.resize(size_t(kBiRefSize) * kBiRefSize);
    for (size_t i = 0; i < work_mask.size(); ++i) {
      const float sh = sam_up[i];
      const float br = impl_->frame_cache.birefnet_1024[i];
      // Refine outer hair silhouette with BiRefNet v2 alpha while retaining dense crowd hair interiors.
      const float sil_gate = std::max(clamp01(br * 1.15f), smoothstep_f(0.65f, 0.90f, sh));
      work_mask[i] = sh * sil_gate;
    }
    suppress_oof_non_biref_hair_silhouettes(
        upright_pixels, upright_w, upright_h, channels, is_bgra,
        impl_->frame_cache.birefnet_1024, work_mask);
  } else if (spec.mode == "eyes") {
    if (!union_prompts({{"eye", 0.28f}}, work_mask)) return false;
  } else if (spec.mode == "teeth") {
    if (!union_prompts({{"teeth", 0.28f}}, work_mask)) return false;
  } else if (spec.mode == "clothes") {
    if (!impl_->ensure_birefnet_locked(upright_pixels, upright_w, upright_h, channels, is_bgra,
                                       out.birefnet_ms, err)) {
      return false;
    }
    std::vector<float> sam_clothes, sam_headwear, sam_person;
    if (!union_prompts({{"jacket", 0.35f}, {"coat", 0.35f}, {"shirt", 0.35f},
                        {"sweater", 0.35f}, {"dress", 0.35f}, {"pants", 0.35f}, {"scarf", 0.35f}}, sam_clothes)) {
      return false;
    }
    if (!union_prompts({{"beanie", 0.30f}, {"knit cap", 0.32f}, {"hat", 0.38f}, {"cap", 0.38f}}, sam_headwear)) return false;
    if (!union_prompts({{"person", 0.32f}}, sam_person)) return false;
    for (size_t i = 0; i < sam_clothes.size(); ++i) {
      const float hw_excl = 1.0f - smoothstep_f(0.32f, 0.65f, sam_headwear[i]);
      const float person_gate = smoothstep_f(0.20f, 0.55f, sam_person[i]);
      // Suppress sub-threshold logit tails (~0.15-0.25) so face/hair/hands stay 0.0.
      sam_clothes[i] = smoothstep_f(0.20f, 0.50f, sam_clothes[i]) * hw_excl * person_gate;
    }
    work_w = kBiRefSize;
    work_h = kBiRefSize;
    std::vector<float> sam_up(size_t(kBiRefSize) * kBiRefSize);
    resample_mask_bilinear_f32(sam_clothes.data(), kSamMaskSize, kSamMaskSize, sam_up.data(), kBiRefSize, kBiRefSize);
    work_mask.resize(size_t(kBiRefSize) * kBiRefSize);
    for (size_t i = 0; i < work_mask.size(); ++i) {
      const float sc = sam_up[i];
      const float br = impl_->frame_cache.birefnet_1024[i];
      const float sil_gate = std::max(clamp01(br * 1.15f), smoothstep_f(0.60f, 0.88f, sc));
      work_mask[i] = sc * sil_gate;
    }
  } else if (spec.mode == "exemplar") {
    if (!impl_->run_fpn_exemplar_locked(spec.box, work_mask, out.detection_count, out.max_score, err)) return false;
  } else if (spec.mode == "box") {
    float box[4] = {0.25f, 0.25f, 0.75f, 0.75f};
    if (spec.has_box) {
      for (int i = 0; i < 4; ++i) box[i] = clamp01(spec.box[i]);
    }
    if (!impl_->run_fpn_box_locked(box, work_mask, out.detection_count, out.max_score, err)) return false;
  } else if (spec.mode == "point") {
    if (!impl_->run_fpn_points_locked(spec.points, work_mask, out.detection_count, out.max_score, err)) return false;
  }
  out.prompt_ms = now_ms() - t_prompt0;

  // Broad architectural/surface continuity lift for text prompts covering >=12% of frame
  // so shadowed pilasters/seams inside detected walls stay solid while non-surface cutouts stay 0.0.
  if (work_w == kSamMaskSize && spec.mode == "text") {
    size_t pos35 = 0;
    for (float v : work_mask) if (v >= 0.35f) ++pos35;
    if (float(pos35) >= 0.12f * float(work_mask.size())) {
      for (float& v : work_mask) v = smoothstep_f(0.24f, 0.44f, v);
    }
  }

  std::vector<uint8_t> edge_288;
  if (spec.refine_radius >= 1.0f && work_w == kSamMaskSize) {
    edge_288.assign(size_t(kSamMaskSize) * kSamMaskSize, 0);
    for (uint32_t y = 0; y < kSamMaskSize; ++y) {
      const uint32_t y0 = (y > 5u) ? (y - 6u) : 0u;
      const uint32_t y1 = std::min(kSamMaskSize - 1u, y + 6u);
      for (uint32_t x = 0; x < kSamMaskSize; ++x) {
        const uint32_t x0 = (x > 5u) ? (x - 6u) : 0u;
        const uint32_t x1 = std::min(kSamMaskSize - 1u, x + 6u);
        float mn = 1.0f, mx = 0.0f;
        for (uint32_t yy = y0; yy <= y1; ++yy) {
          const size_t r = size_t(yy) * kSamMaskSize;
          for (uint32_t xx = x0; xx <= x1; ++xx) {
            const float v = work_mask[r + xx];
            if (v < mn) mn = v;
            if (v > mx) mx = v;
          }
        }
        edge_288[size_t(y) * kSamMaskSize + x] = (mx - mn > 0.02f) ? 1u : 0u;
      }
    }
  }

  // Optional edge-aware 3-channel RGB color guided refinement on upright preview resolution
  // (up to 1024px so fine inter-finger gaps and high-contrast garment edges snap cleanly).
  uint32_t refine_w = work_w, refine_h = work_h;
  std::vector<float> refined;
  if (spec.refine_radius >= 1.0f && work_w < 1024u && std::max(upright_w, upright_h) >= 512u) {
    const float target_long = std::min(1024.0f, float(std::max(upright_w, upright_h)));
    const float sc = target_long / float(std::max(upright_w, upright_h));
    refine_w = std::max(64u, uint32_t(std::lround(float(upright_w) * sc)));
    refine_h = std::max(64u, uint32_t(std::lround(float(upright_h) * sc)));
    refined.resize(size_t(refine_w) * refine_h);
    resample_mask_bilinear_f32(work_mask.data(), work_w, work_h, refined.data(), refine_w, refine_h);
  } else {
    refined = std::move(work_mask);
  }

  if (spec.refine_radius >= 1.0f) {
    std::vector<float> gr, gg, gb;
    build_rgb_guide_f32(upright_pixels, upright_w, upright_h, channels, is_bgra, refine_w, refine_h, gr, gg, gb);
    std::vector<float> gf_out(size_t(refine_w) * refine_h);
    if (work_w == kSamMaskSize) {
      std::vector<float> coarse_support(refined.size());
      {
        std::vector<float> tmp_sup;
        box_blur_f32(refined.data(), coarse_support.data(), refine_w, refine_h, 2, tmp_sup);
      }
      // Restrict Joint Bilateral passes to the 5-cell transition band from edge_288
      // so deep solid interiors never suffer pinholes while halos collapse tightly on boundaries.
      std::vector<uint8_t> active(size_t(refine_w) * refine_h, 0);
      for (uint32_t y = 0; y < refine_h; ++y) {
        const uint32_t sy = std::min(kSamMaskSize - 1u, uint32_t((float(y) + 0.5f) * float(kSamMaskSize) / float(refine_h)));
        for (uint32_t x = 0; x < refine_w; ++x) {
          const uint32_t sx = std::min(kSamMaskSize - 1u, uint32_t((float(x) + 0.5f) * float(kSamMaskSize) / float(refine_w)));
          active[size_t(y) * refine_w + x] = edge_288[size_t(sy) * kSamMaskSize + sx];
        }
      }
      joint_bilateral_conf_band_f32(gr, gg, gb, active, refined, refine_w, refine_h, 18, 3, 0.036f, 12.0f, 2.5f);
      joint_bilateral_conf_band_f32(gr, gg, gb, active, refined, refine_w, refine_h, 5,  1, 0.036f, 3.5f,  2.0f);
      for (size_t i = 0; i < refined.size(); ++i) {
        const float sup_gate = smoothstep_f(0.12f, 0.34f, coarse_support[i]);
        const float v = refined[i] * sup_gate;
        refined[i] = clamp01((v - 0.15f) / 0.65f);
      }
    } else {
      const int rad = (spec.mode == "hair")
          ? 3
          : std::clamp(int(std::lround(spec.refine_radius * 0.75f)), 2, 10);
      const float eps = (spec.mode == "hair") ? 1.5e-4f : 2.0e-4f;
      guided_filter_rgb_f32(gr.data(), gg.data(), gb.data(), refined.data(), gf_out.data(), refine_w, refine_h, rad, eps);
      refined = std::move(gf_out);
      if (spec.mode == "hair") {
        for (float& v : refined) v = clamp01((v - 0.12f) / 0.85f);
      }
    }
  }

  // Optional feathering (normalized radius in [0..0.5]; default 0.02 already gets crisp
  // anti-aliased edges from bilinear + guided refinement without eroding small masks)
  if (spec.feather > 0.025f) {
    const int f_rad = std::clamp(int(std::lround((spec.feather - 0.02f) * 0.18f * float(std::min(refine_w, refine_h)))), 1, 24);
    std::vector<float> tmp, blurred(refined.size());
    box_blur_f32(refined.data(), blurred.data(), refine_w, refine_h, f_rad, tmp);
    refined = std::move(blurred);
  }

  // Optional invert + strict [0, 1] clamp & NaN scrub
  for (float& v : refined) {
    v = clamp01(spec.invert ? (1.0f - v) : v);
  }

  // Determine exact target sensor dimensions & corresponding upright dimensions
  uint32_t sw = out_sensor_w;
  uint32_t sh = out_sensor_h;
  if (sw == 0 || sh == 0) {
    if (exif_orientation == 6u || exif_orientation == 8u) {
      sw = upright_h;
      sh = upright_w;
    } else {
      sw = upright_w;
      sh = upright_h;
    }
  }
  uint32_t target_uw = 0, target_uh = 0;
  sensor_dims_to_upright_dims(sw, sh, exif_orientation, target_uw, target_uh);

  std::vector<float> upright_final;
  const float* upright_ptr = nullptr;
  if (refine_w == target_uw && refine_h == target_uh) {
    upright_ptr = refined.data();
  } else {
    upright_final.resize(size_t(target_uw) * target_uh);
    resample_mask_bilinear_f32(refined.data(), refine_w, refine_h, upright_final.data(), target_uw, target_uh);
    upright_ptr = upright_final.data();
  }

  out.sensor_w = sw;
  out.sensor_h = sh;
  out.upright_w = target_uw;
  out.upright_h = target_uh;
  out.sensor_mask.resize(size_t(sw) * sh);
  if (!rotate_upright_mask_to_sensor_f32(upright_ptr, target_uw, target_uh, exif_orientation,
                                         out.sensor_mask.data(), sw, sh, err)) {
    return false;
  }
  if (keep_upright_mask) {
    out.upright_mask.assign(upright_ptr, upright_ptr + size_t(target_uw) * target_uh);
  }

  out.backend = "coreml_sam31_birefnet_gpu";
  out.total_ms = now_ms() - t_total0;
  return true;
}

bool Sam31MaskEngine::compute_mask_metal_zero_copy(id<MTLDevice> device,
                                                   const uint8_t* upright_pixels,
                                                   uint32_t upright_w,
                                                   uint32_t upright_h,
                                                   uint32_t channels,
                                                   bool is_bgra,
                                                   uint32_t exif_orientation,
                                                   uint32_t out_sensor_w,
                                                   uint32_t out_sensor_h,
                                                   const AiMaskSpec& spec,
                                                   id<MTLBuffer> __strong& out_mask_buf,
                                                   Sam31MaskResult& out_meta,
                                                   std::string& err,
                                                   uint64_t frame_key) {
  out_mask_buf = nil;
  if (!compute_mask_upright_u8(upright_pixels, upright_w, upright_h, channels, is_bgra,
                               exif_orientation, out_sensor_w, out_sensor_h, spec,
                               out_meta, err, frame_key, false)) {
    return false;
  }
  const size_t bytes = out_meta.sensor_mask.size() * sizeof(float);
  out_mask_buf = [device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
  if (!out_mask_buf) {
    err = "Failed to allocate Metal shared buffer for Sam31MaskEngine output";
    return false;
  }
  std::memcpy(out_mask_buf.contents, out_meta.sensor_mask.data(), bytes);
  return true;
}

}  // namespace bt
