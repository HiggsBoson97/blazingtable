#import "silicon/neural_denoise_sr.h"

#include "silicon/coreml_guard.h"
#include "silicon/model_manager.h"

#import <CoreML/CoreML.h>
#import <Foundation/Foundation.h>
#import <dispatch/dispatch.h>

#include <arm_neon.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <functional>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <vector>

namespace bt {

namespace {

static double now_ms() {
  using clk = std::chrono::steady_clock;
  return std::chrono::duration<double, std::milli>(clk::now().time_since_epoch()).count();
}

static inline float smoothstep_f(float e0, float e1, float x) {
  float t = std::clamp((x - e0) / std::max(e1 - e0, 1e-6f), 0.0f, 1.0f);
  return t * t * (3.0f - 2.0f * t);
}

// Raised-cosine 1D window for seam-free overlap-add across [0, core).
// Interior and outer image borders have weight 1.0; only overlapped ends taper.
static inline float raised_cosine_window(uint32_t pos,
                                         uint32_t core,
                                         uint32_t overlap,
                                         bool is_first,
                                         bool is_last) {
  float w = 1.0f;
  const uint32_t ov = std::max(1u, std::min(overlap, core / 2u));
  if (!is_first && pos < ov) {
    w = std::min(w, 0.5f - 0.5f * std::cos(float(M_PI) * (float(pos) + 0.5f) / float(ov)));
  }
  if (!is_last && pos + ov >= core) {
    const float d = float(core - 1u - pos) + 0.5f;
    w = std::min(w, 0.5f - 0.5f * std::cos(float(M_PI) * d / float(ov)));
  }
  return std::max(w, 1e-4f);
}

struct ArrayView4D {
  const uint8_t* bytes = nullptr;
  int64_t s1 = 0;
  int64_t s2 = 0;
  int64_t s3 = 0;
  bool is_f16 = false;
  bool valid = false;

  inline float at(uint32_t c, uint32_t y, uint32_t x) const {
    const int64_t idx = int64_t(c) * s1 + int64_t(y) * s2 + int64_t(x) * s3;
    if (is_f16) {
      const _Float16* p = reinterpret_cast<const _Float16*>(bytes);
      return float(p[idx]);
    }
    const float* p = reinterpret_cast<const float*>(bytes);
    return p[idx];
  }
};

static ArrayView4D make_array_view(MLMultiArray* arr, std::string& err) {
  ArrayView4D v;
  if (!arr || arr.shape.count < 4 || arr.strides.count < 4) {
    err = "Unexpected MLMultiArray rank (<4) from CoreML model";
    return v;
  }
  if (arr.dataType == MLMultiArrayDataTypeFloat32) {
    v.is_f16 = false;
  } else if (arr.dataType == MLMultiArrayDataTypeFloat16) {
    v.is_f16 = true;
  } else {
    err = "Unsupported MLMultiArray output dataType";
    return v;
  }
  v.bytes = static_cast<const uint8_t*>(arr.dataPointer);
  v.s1 = arr.strides[1].longLongValue;
  v.s2 = arr.strides[2].longLongValue;
  v.s3 = arr.strides[3].longLongValue;
  v.valid = (v.bytes != nullptr);
  return v;
}

// Period-preserving border reflection/clamp for CFA mosaics (period=2 Bayer, period=6 X-Trans).
static inline uint32_t cfa_clamp_coord(int64_t v, uint32_t limit, int64_t period) {
  if (limit <= 1u) return 0u;
  if (v < 0) {
    int64_t steps = (-v + period - 1) / period;
    v += steps * period;
    if (v >= int64_t(limit)) v %= period;
    if (v >= int64_t(limit)) v = 0;
    return uint32_t(v);
  }
  if (v >= int64_t(limit)) {
    int64_t steps = (v - int64_t(limit)) / period + 1;
    v -= steps * period;
    if (v < 0) {
      int64_t mod = (int64_t(limit) - 1) % period;
      int64_t want = ((v % period) + period) % period;
      v = int64_t(limit) - 1 - ((mod - want + period) % period);
      if (v < 0) v = 0;
    }
    return uint32_t(v);
  }
  return uint32_t(v);
}

static inline uint32_t clamp_coord(int64_t v, uint32_t limit) {
  if (limit == 0u) return 0u;
  if (v < 0) return 0u;
  if (v >= int64_t(limit)) return limit - 1u;
  return uint32_t(v);
}

template <typename Fn>
static void parallel_for_size(size_t n, size_t min_n, Fn&& fn) {
  if (n >= min_n) {
    constexpr size_t kChunks = 8u;
    const size_t per = (n + kChunks - 1u) / kChunks;
    dispatch_apply(kChunks, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t c) {
      const size_t i0 = c * per;
      const size_t i1 = std::min(n, i0 + per);
      if (i0 < i1) fn(i0, i1);
    });
  } else if (n > 0u) {
    fn(0u, n);
  }
}

static inline int bayer_color_from_phase(CfaPattern cfa, int bx, int by) {
  switch (cfa) {
    case CfaPattern::RGGB: return (by == 0 && bx == 0) ? 0 : ((by == 1 && bx == 1) ? 2 : 1);
    case CfaPattern::BGGR: return (by == 0 && bx == 0) ? 2 : ((by == 1 && bx == 1) ? 0 : 1);
    case CfaPattern::GRBG: return (by == 0 && bx == 1) ? 0 : ((by == 1 && bx == 0) ? 2 : 1);
    case CfaPattern::GBRG: return (by == 0 && bx == 1) ? 2 : ((by == 1 && bx == 0) ? 0 : 1);
  }
  return 1;
}

static inline int cfa_color_at(const RawImageInfo& info, uint32_t sx, uint32_t sy) {
  if (info.is_xtrans) {
    const uint8_t c = info.xtrans[sy % 6u][sx % 6u];
    return (c <= 2u) ? int(c) : 1;
  }
  return bayer_color_from_phase(info.cfa, (int(sx) - int(info.crop_left)) & 1,
                                (int(sy) - int(info.crop_top)) & 1);
}

// Precomputed per-row/col CFA phase + color/black/range tables (period=2 Bayer or period=6 X-Trans).
struct CfaLookupTables {
  int64_t period = 2;
  float white = 16383.0f;
  std::vector<uint8_t> x_phase;
  std::vector<uint8_t> y_phase;
  uint8_t color[6][6] = {};
  float black[6][6] = {};
  float inv_range[6][6] = {};
  uint8_t phase4[6][6] = {};

  static CfaLookupTables build(const RawImageInfo& info, uint32_t raw_w, uint32_t raw_h, float w_level) {
    CfaLookupTables t;
    t.period = info.is_xtrans ? 6 : 2;
    t.white = w_level;
    t.x_phase.resize(raw_w);
    t.y_phase.resize(raw_h);
    const int p = int(t.period);
    for (uint32_t sx = 0; sx < raw_w; ++sx) {
      t.x_phase[sx] = info.is_xtrans ? uint8_t(sx % 6u) : uint8_t((int(sx) - int(info.crop_left)) & 1);
    }
    for (uint32_t sy = 0; sy < raw_h; ++sy) {
      t.y_phase[sy] = info.is_xtrans ? uint8_t(sy % 6u) : uint8_t((int(sy) - int(info.crop_top)) & 1);
    }
    for (int yp = 0; yp < p; ++yp) {
      for (int xp = 0; xp < p; ++xp) {
        const int c = info.is_xtrans ? cfa_color_at(info, uint32_t(xp), uint32_t(yp))
                                     : bayer_color_from_phase(info.cfa, xp, yp);
        t.color[yp][xp] = uint8_t(c);
        t.black[yp][xp] = info.is_xtrans ? info.black[std::clamp(c, 0, 2)] : info.black[yp * 2 + xp];
        t.inv_range[yp][xp] = 1.0f / std::max(1.0f, w_level - t.black[yp][xp]);
        t.phase4[yp][xp] = info.is_xtrans ? uint8_t(c) : uint8_t((yp << 1) | xp);
      }
    }
    return t;
  }
};

// L1-resident piecewise-linear LUTs for sRGB OETF and EOTF (< 7e-8 max error on [0, 1]).
// CoreML SCUNet/RealPLKSR expect [0, 1] encoded input while callers preserve HDR > 1.0 separately;
// analytic srgb_oetf_exact() also backs HDR/out-of-range evaluations when needed.
struct SrgbLuts {
  static constexpr int kBins = 4096;
  static constexpr float kSplit = 0.0625f;
  static constexpr float kLinEnd = 0.0031308f;
  static constexpr float kEotfSplit = 0.04045f;
  std::array<float, kBins + 1> oetf_lo{};
  std::array<float, kBins + 1> oetf_hi{};
  std::array<float, kBins + 1> eotf_hi{};

  static inline float oetf_analytic(float v) {
    return (v <= kLinEnd) ? (12.92f * v) : (1.055f * std::pow(v, 1.0f / 2.4f) - 0.055f);
  }
  static inline float eotf_analytic(float v) {
    return (v <= kEotfSplit) ? (v / 12.92f) : std::pow((v + 0.055f) / 1.055f, 2.4f);
  }

  SrgbLuts() {
    for (int i = 0; i <= kBins; ++i) {
      const float t = float(i) / float(kBins);
      oetf_lo[i] = oetf_analytic(kLinEnd + t * (kSplit - kLinEnd));
      oetf_hi[i] = oetf_analytic(kSplit + t * (1.0f - kSplit));
      eotf_hi[i] = eotf_analytic(kEotfSplit + t * (1.0f - kEotfSplit));
    }
  }
};

static inline const SrgbLuts& get_srgb_luts() {
  static const SrgbLuts kLuts;
  return kLuts;
}

static inline float srgb_oetf(float v) {
  if (v <= 0.0f) return 0.0f;
  if (v <= SrgbLuts::kLinEnd) return 12.92f * v;
  if (v >= 1.0f) return 1.0f;
  const auto& L = get_srgb_luts();
  if (v < SrgbLuts::kSplit) {
    const float f = (v - SrgbLuts::kLinEnd) * (float(SrgbLuts::kBins) / (SrgbLuts::kSplit - SrgbLuts::kLinEnd));
    const int idx = std::min(SrgbLuts::kBins - 1, int(f));
    return L.oetf_lo[idx] + (f - float(idx)) * (L.oetf_lo[idx + 1] - L.oetf_lo[idx]);
  }
  const float f = (v - SrgbLuts::kSplit) * (float(SrgbLuts::kBins) / (1.0f - SrgbLuts::kSplit));
  const int idx = std::min(SrgbLuts::kBins - 1, int(f));
  return L.oetf_hi[idx] + (f - float(idx)) * (L.oetf_hi[idx + 1] - L.oetf_hi[idx]);
}

static inline float srgb_eotf(float v) {
  if (v <= 0.0f) return 0.0f;
  if (v <= SrgbLuts::kEotfSplit) return v / 12.92f;
  if (v >= 1.0f) return 1.0f;
  const auto& L = get_srgb_luts();
  const float f = (v - SrgbLuts::kEotfSplit) * (float(SrgbLuts::kBins) / (1.0f - SrgbLuts::kEotfSplit));
  const int idx = std::min(SrgbLuts::kBins - 1, int(f));
  return L.eotf_hi[idx] + (f - float(idx)) * (L.eotf_hi[idx + 1] - L.eotf_hi[idx]);
}

// Catmull-Rom 1D weights with anti-ringing clamp applied by caller.
static inline void catmull_rom_weights(float f, float w[4]) {
  const float f2 = f * f;
  const float f3 = f2 * f;
  w[0] = -0.5f * f + f2 - 0.5f * f3;
  w[1] = 1.0f - 2.5f * f2 + 1.5f * f3;
  w[2] = 0.5f * f + 2.0f * f2 - 1.5f * f3;
  w[3] = -0.5f * f2 + 0.5f * f3;
}

static MLComputeUnits parse_compute_units(const std::string& cu) {
  if (cu == "ALL") return MLComputeUnitsAll;
  return MLComputeUnitsCPUAndGPU;
}

// Fast O(N) separable (2*rad+1)x(2*rad+1) box filter with clamped borders (GCD parallelized).
static void box_blur_2d_f32(const float* src,
                            float* dst,
                            uint32_t w,
                            uint32_t h,
                            int rad) {
  if (!src || !dst || w == 0u || h == 0u || rad <= 0) return;
  const int iw = int(w);
  const int ih = int(h);
  const float inv_span = 1.0f / float(2 * rad + 1);

  // Horizontal pass -> dst using sliding window sum.
  parallel_for_size(h, 64u, [&](size_t y0, size_t y1) {
    for (size_t y = y0; y < y1; ++y) {
      const float* srow = src + y * w;
      float* drow = dst + y * w;
      double sum = double(rad) * double(srow[0]);
      for (int dx = 0; dx <= rad; ++dx) {
        sum += double(srow[std::min(iw - 1, dx)]);
      }
      for (int x = 0; x < iw; ++x) {
        drow[x] = float(sum) * inv_span;
        const int x_add = std::min(iw - 1, x + rad + 1);
        const int x_sub = std::max(0, x - rad);
        sum += double(srow[x_add]) - double(srow[x_sub]);
      }
    }
  });

  // Vertical pass in-place on dst using 64-column L1 strips (zero full-frame copy).
  constexpr uint32_t kStripW = 64u;
  const uint32_t n_strips = (w + kStripW - 1u) / kStripW;
  auto vert_strip = [&](uint32_t s_idx, std::vector<float>& strip) {
    const uint32_t x0 = s_idx * kStripW;
    const uint32_t cw = std::min(kStripW, w - x0);
    strip.resize(size_t(h) * cw);
    for (uint32_t y = 0; y < h; ++y) {
      std::memcpy(strip.data() + size_t(y) * cw, dst + size_t(y) * w + x0, size_t(cw) * sizeof(float));
    }
    double col_sum[kStripW];
    for (uint32_t k = 0; k < cw; ++k) col_sum[k] = double(rad) * double(strip[k]);
    for (int dy = 0; dy <= rad; ++dy) {
      const float* srow = strip.data() + size_t(std::min(ih - 1, dy)) * cw;
      for (uint32_t k = 0; k < cw; ++k) col_sum[k] += double(srow[k]);
    }
    for (int y = 0; y < ih; ++y) {
      float* drow = dst + size_t(y) * w + x0;
      for (uint32_t k = 0; k < cw; ++k) drow[k] = float(col_sum[k]) * inv_span;
      const int y_add = std::min(ih - 1, y + rad + 1);
      const int y_sub = std::max(0, y - rad);
      const float* arow = strip.data() + size_t(y_add) * cw;
      const float* rrow = strip.data() + size_t(y_sub) * cw;
      for (uint32_t k = 0; k < cw; ++k) col_sum[k] += double(arow[k]) - double(rrow[k]);
    }
  };
  if (size_t(w) * h >= 262144u && n_strips >= 4u) {
    dispatch_apply(n_strips, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t s_idx) {
      std::vector<float> strip;
      vert_strip(uint32_t(s_idx), strip);
    });
  } else {
    std::vector<float> strip;
    for (uint32_t s = 0; s < n_strips; ++s) vert_strip(s, strip);
  }
}

// Fast O(N) separable same-CFA-phase box filter so R, G1, G2, B guides never bleed across color channels.
static void phase_box_blur_2d_f32(const float* src,
                                  float* dst,
                                  uint32_t w,
                                  uint32_t h,
                                  const RawImageInfo& raw_info,
                                  int phase_rad,
                                  float* tmp_scratch = nullptr) {
  if (!src || !dst || w == 0u || h == 0u || phase_rad <= 0) return;
  const int iw = int(w);
  const int ih = int(h);
  if (raw_info.is_xtrans) {
    const int rad = phase_rad * 2;
    parallel_for_size(h, 64u, [&](size_t y0_s, size_t y1_s) {
      for (int y = int(y0_s); y < int(y1_s); ++y) {
        for (int x = 0; x < iw; ++x) {
          const int c0 = cfa_color_at(raw_info, uint32_t(x), uint32_t(y));
          double sum = 0.0;
          int cnt = 0;
          const int y0 = std::max(0, y - rad), y1 = std::min(ih - 1, y + rad);
          const int x0 = std::max(0, x - rad), x1 = std::min(iw - 1, x + rad);
          for (int yy = y0; yy <= y1; ++yy) {
            const float* srow = src + size_t(yy) * w;
            for (int xx = x0; xx <= x1; ++xx) {
              if (cfa_color_at(raw_info, uint32_t(xx), uint32_t(yy)) == c0) {
                sum += double(srow[xx]);
                ++cnt;
              }
            }
          }
          dst[size_t(y) * w + size_t(x)] = float(sum / double(std::max(cnt, 1)));
        }
      }
    });
    return;
  }

  // Bayer 2x2: each (px, py) phase forms an independent grid with stride 2.
  std::unique_ptr<float[]> owned_tmp;
  float* tmp_ptr = tmp_scratch;
  if (!tmp_ptr) {
    owned_tmp.reset(new float[size_t(w) * h]);
    tmp_ptr = owned_tmp.get();
  }
  parallel_for_size(h, 64u, [&](size_t y0_s, size_t y1_s) {
    for (int y = int(y0_s); y < int(y1_s); ++y) {
      const float* srow = src + size_t(y) * w;
      float* trow = tmp_ptr + size_t(y) * w;
      for (int px = 0; px < 2; ++px) {
        if (px >= iw) continue;
        const int nx = (iw - 1 - px) / 2 + 1;
        const int r = std::min(phase_rad, std::max(0, nx - 1));
        double sum = 0.0;
        int cnt = 0;
        for (int k = 0; k <= r; ++k) {
          sum += double(srow[px + k * 2]);
          ++cnt;
        }
        for (int k = 0; k < nx; ++k) {
          trow[px + k * 2] = float(sum / double(std::max(cnt, 1)));
          const int k_add = k + r + 1;
          const int k_rem = k - r;
          if (k_add < nx) { sum += double(srow[px + k_add * 2]); ++cnt; }
          if (k_rem >= 0) { sum -= double(srow[px + k_rem * 2]); --cnt; }
        }
      }
    }
  });
  parallel_for_size(w, 64u, [&](size_t x0_s, size_t x1_s) {
    for (int x = int(x0_s); x < int(x1_s); ++x) {
      for (int py = 0; py < 2; ++py) {
        if (py >= ih) continue;
        const int ny = (ih - 1 - py) / 2 + 1;
        const int r = std::min(phase_rad, std::max(0, ny - 1));
        double sum = 0.0;
        int cnt = 0;
        for (int k = 0; k <= r; ++k) {
          sum += double(tmp_ptr[size_t(py + k * 2) * w + size_t(x)]);
          ++cnt;
        }
        for (int k = 0; k < ny; ++k) {
          dst[size_t(py + k * 2) * w + size_t(x)] = float(sum / double(std::max(cnt, 1)));
          const int k_add = k + r + 1;
          const int k_rem = k - r;
          if (k_add < ny) { sum += double(tmp_ptr[size_t(py + k_add * 2) * w + size_t(x)]); ++cnt; }
          if (k_rem >= 0) { sum -= double(tmp_ptr[size_t(py + k_rem * 2) * w + size_t(x)]); --cnt; }
        }
      }
    }
  });
}

static void binomial_3x3_strided_f32(const float* src,
                                     float* dst,
                                     uint32_t w,
                                     uint32_t h,
                                     uint32_t step) {
  parallel_for_size(h, 64u, [&](size_t y0_s, size_t y1_s) {
    for (uint32_t sy = uint32_t(y0_s); sy < uint32_t(y1_s); ++sy) {
      const uint32_t sy_u = (sy >= step) ? (sy - step) : sy;
      const uint32_t sy_d = (sy + step < h) ? (sy + step) : sy;
      const float* ru = src + size_t(sy_u) * w;
      const float* rc = src + size_t(sy) * w;
      const float* rd = src + size_t(sy_d) * w;
      float* out = dst + size_t(sy) * w;
      const uint32_t x_hi = (w > step) ? (w - step) : 0u;
      for (uint32_t sx = 0; sx < std::min(step, w); ++sx) {
        const uint32_t sx_l = sx;
        const uint32_t sx_r = (sx + step < w) ? (sx + step) : sx;
        out[sx] = (4.0f * rc[sx] + 2.0f * (rc[sx_l] + rc[sx_r] + ru[sx] + rd[sx]) +
                   (ru[sx_l] + ru[sx_r] + rd[sx_l] + rd[sx_r])) * (1.0f / 16.0f);
      }
      for (uint32_t sx = step; sx < x_hi; ++sx) {
        out[sx] = (4.0f * rc[sx] + 2.0f * (rc[sx - step] + rc[sx + step] + ru[sx] + rd[sx]) +
                   (ru[sx - step] + ru[sx + step] + rd[sx - step] + rd[sx + step])) * (1.0f / 16.0f);
      }
      for (uint32_t sx = std::max(step, x_hi); sx < w; ++sx) {
        const uint32_t sx_l = (sx >= step) ? (sx - step) : sx;
        const uint32_t sx_r = sx;
        out[sx] = (4.0f * rc[sx] + 2.0f * (rc[sx_l] + rc[sx_r] + ru[sx] + rd[sx]) +
                   (ru[sx_l] + ru[sx_r] + rd[sx_l] + rd[sx_r])) * (1.0f / 16.0f);
      }
    }
  });
}

// Estimates scale-invariant Poisson+Gaussian raw noise parameter `k_noise` where
// sigma(norm) ≈ k_noise * sqrt(max(norm, 0) + 0.005), via 25th-percentile
// same-CFA-phase 3x3 Immerkaer Laplacian MAD (immune to CFA color edges).
static float estimate_raw_noise_k(const uint16_t* raw_in,
                                  uint32_t raw_w,
                                  uint32_t raw_h,
                                  const CfaLookupTables& cfa) {
  const uint32_t nb = uint32_t(cfa.period);
  if (raw_w <= 2u * nb + 2u || raw_h <= 2u * nb + 2u) return 0.0f;
  const uint32_t step_x = std::max(nb, ((raw_w - 2u * nb) / 96u / nb) * nb);
  const uint32_t step_y = std::max(nb, ((raw_h - 2u * nb) / 96u / nb) * nb);
  std::vector<float> norm_laps;
  norm_laps.reserve(96u * 96u);
  auto at_norm = [&](uint32_t sx, uint32_t sy) -> float {
    const uint8_t xp = cfa.x_phase[sx], yp = cfa.y_phase[sy];
    return (float(raw_in[size_t(sy) * raw_w + sx]) - cfa.black[yp][xp]) * cfa.inv_range[yp][xp];
  };
  for (uint32_t sy = nb; sy + nb < raw_h; sy += step_y) {
    for (uint32_t sx = nb; sx + nb < raw_w; sx += step_x) {
      const float c = at_norm(sx, sy);
      if (c < -0.02f || c > 0.50f) continue;
      const float l = at_norm(sx - nb, sy), r = at_norm(sx + nb, sy);
      const float u = at_norm(sx, sy - nb), d = at_norm(sx, sy + nb);
      const float ul = at_norm(sx - nb, sy - nb), ur = at_norm(sx + nb, sy - nb);
      const float dl = at_norm(sx - nb, sy + nb), dr = at_norm(sx + nb, sy + nb);
      const float lap = (4.0f * c - 2.0f * (l + r + u + d) + (ul + ur + dl + dr)) / 6.0f;
      const float scale = std::sqrt(std::max(c, 0.0f) + 0.005f);
      norm_laps.push_back(std::fabs(lap) / scale);
    }
  }
  if (norm_laps.size() < 64u) return 0.0f;
  const size_t q25 = norm_laps.size() / 4u;
  std::nth_element(norm_laps.begin(), norm_laps.begin() + q25, norm_laps.end());
  // For Z ~ N(0, 1), q25(|Z|) = 0.318639
  return norm_laps[q25] / 0.318639f;
}

struct BayerG2Align {
  bool active = false;
  uint8_t g1_yp = 0, g1_xp = 1, g2_yp = 1, g2_xp = 0;
  float alpha = 1.0f;  // g1 ~= alpha * g2 + beta
  float beta = 0.0f;
};

// Detects systematic G1/G2 black-lane or gain offset on Bayer mosaics (e.g. asymmetric
// per-lane black levels) so Ansel and opponent-green detail recovery never blur G1 vs G2
// across the 2x2 checkerboard; stays inactive (no-op) on normal balanced Bayer sensors.
static BayerG2Align fit_bayer_g2_to_g1(const uint16_t* raw_in,
                                        uint32_t raw_w,
                                        uint32_t raw_h,
                                        const RawImageInfo& raw_info,
                                        const CfaLookupTables& cfa) {
  BayerG2Align res;
  if (raw_info.is_xtrans || raw_w < 8u || raw_h < 8u) return res;
  uint8_t g_yp[2] = {}, g_xp[2] = {};
  int ng = 0;
  for (uint8_t yp = 0; yp < 2u; ++yp) {
    for (uint8_t xp = 0; xp < 2u; ++xp) {
      if (cfa.color[yp][xp] == 1u && ng < 2) {
        g_yp[ng] = yp;
        g_xp[ng] = xp;
        ++ng;
      }
    }
  }
  if (ng != 2) return res;
  res.g1_yp = g_yp[0];
  res.g1_xp = g_xp[0];
  res.g2_yp = g_yp[1];
  res.g2_xp = g_xp[1];

  auto norm_at = [&](uint32_t x, uint32_t y) -> float {
    const uint8_t yp = cfa.y_phase[y], xp = cfa.x_phase[x];
    return (float(raw_in[size_t(y) * raw_w + x]) - cfa.black[yp][xp]) * cfa.inv_range[yp][xp];
  };

  struct Pair { float g1; float g2; };
  std::vector<Pair> pairs;
  const uint32_t step = std::max(2u, ((std::min(raw_w, raw_h) / 96u) / 2u) * 2u);
  pairs.reserve(4096);
  double sx = 0.0, sy = 0.0;
  for (uint32_t y = 2u + res.g2_yp; y + 2u < raw_h; y += step) {
    for (uint32_t x = 2u + res.g2_xp; x + 2u < raw_w; x += step) {
      const float g2 = norm_at(x, y);
      const float a = norm_at(x - 1u, y - 1u);
      const float b = norm_at(x + 1u, y - 1u);
      const float c = norm_at(x - 1u, y + 1u);
      const float d = norm_at(x + 1u, y + 1u);
      const float g1_min = std::min({a, b, c, d});
      const float g1_max = std::max({a, b, c, d});
      const float g1 = 0.25f * (a + b + c + d);
      if (g1 < 0.02f || g1 > 0.90f || g2 < 0.02f || g2 > 0.90f) continue;
      if (g1_max - g1_min > 0.02f + 0.12f * g1) continue;
      pairs.push_back({g1, g2});
      sx += double(g2);
      sy += double(g1);
    }
  }
  if (pairs.size() < 64u) return res;
  const double cnt = double(pairs.size());
  const double mx = sx / cnt, my = sy / cnt;

  double lo_x = 0.0, lo_y = 0.0, hi_x = 0.0, hi_y = 0.0;
  double lo_n = 0.0, hi_n = 0.0;
  const double mid = 0.5 * (mx + my);
  for (const auto& pr : pairs) {
    if (0.5 * (double(pr.g1) + double(pr.g2)) < mid) {
      lo_x += pr.g2; lo_y += pr.g1; lo_n += 1.0;
    } else {
      hi_x += pr.g2; hi_y += pr.g1; hi_n += 1.0;
    }
  }
  const double lo_diff = (lo_n >= 16.0) ? std::fabs(lo_y / lo_n - lo_x / lo_n) : 0.0;
  const double hi_diff = (hi_n >= 16.0) ? std::fabs(hi_y / hi_n - hi_x / hi_n) : 0.0;
  if (std::fabs(my - mx) <= 0.010 && lo_diff <= 0.012 && hi_diff <= 0.012) {
    return res;
  }

  double alpha = 1.0;
  if (lo_n >= 16.0 && hi_n >= 16.0) {
    const double dx = (hi_x / hi_n) - (lo_x / lo_n);
    const double dy = (hi_y / hi_n) - (lo_y / lo_n);
    if (dx > 0.02) alpha = dy / dx;
  }
  res.active = true;
  res.alpha = float(std::clamp(alpha, 0.5, 2.0));
  res.beta = float(std::clamp(my - double(res.alpha) * mx, -0.30, 0.30));
  return res;
}

// Applies a per-CFA-phase luminance-stratified (8 tone bands), flatness-gated
// local zero-DC residual anchor plus coherent structure-preserving detail recovery
// so shadows AND warm mid-shadows stay color-neutral while facial/fabric texture stays natural.
static void apply_tone_banded_dc_anchor(const uint16_t* raw_in,
                                        std::vector<float>& acc,
                                        std::vector<float>& wsum,
                                        uint16_t* raw_out,
                                        uint32_t raw_w,
                                        uint32_t raw_h,
                                        const RawImageInfo& raw_info,
                                        const CfaLookupTables& cfa,
                                        float blend,
                                        float eff_str,
                                        float noise_k,
                                        int64_t cfa_period,
                                        float pedestal,
                                        const BayerG2Align& g2_align) {
  const size_t total_px = size_t(raw_w) * raw_h;
  std::unique_ptr<float[]> orig_buf(new float[total_px]);
  std::unique_ptr<float[]> scratch_a(new float[total_px]);
  float* orig_ptr = orig_buf.get();
  float* acc_ptr = acc.data();
  float* wsum_ptr = wsum.data();

  parallel_for_size(raw_h, 64u, [&](size_t y0, size_t y1) {
    for (uint32_t sy = uint32_t(y0); sy < uint32_t(y1); ++sy) {
      const uint8_t yp = cfa.y_phase[sy];
      const size_t row_off = size_t(sy) * raw_w;
      const uint16_t* rrow = raw_in + row_off;
      for (uint32_t sx = 0; sx < raw_w; ++sx) {
        const size_t gi = row_off + sx;
        const uint8_t xp = cfa.x_phase[sx];
        const float bk = cfa.black[yp][xp];
        float orig_norm = (float(rrow[sx]) - bk) * cfa.inv_range[yp][xp];
        if (g2_align.active && yp == g2_align.g2_yp && xp == g2_align.g2_xp) {
          orig_norm = g2_align.alpha * orig_norm + g2_align.beta;
        }
        orig_ptr[gi] = orig_norm;
        const float w = wsum_ptr[gi];
        acc_ptr[gi] = (w > 1e-6f) ? ((acc_ptr[gi] / w) - pedestal) : orig_norm;
      }
    }
  });
  // Same-CFA-phase spatial guide in `wsum` (5x5 same-phase taps = 9x9 Bayer footprint)
  // prevents bright R from shifting dark B into the wrong tone band in warm lighting.
  phase_box_blur_2d_f32(acc_ptr, wsum_ptr, raw_w, raw_h, raw_info, 2, scratch_a.get());

  constexpr uint32_t kCell = 64u;
  constexpr int kBands = 8;
  constexpr float kBandEdges[kBands - 1] = {0.0025f, 0.006f, 0.014f, 0.032f, 0.070f, 0.150f, 0.340f};
  constexpr float kBandKnots[kBands] = {0.0012f, 0.004f, 0.0095f, 0.022f, 0.048f, 0.105f, 0.230f, 0.550f};
  const uint32_t gw = std::max(1u, (raw_w + kCell - 1u) / kCell);
  const uint32_t gh = std::max(1u, (raw_h + kCell - 1u) / kCell);
  const size_t gsz = size_t(gw) * gh;
  constexpr size_t kStride = size_t(kBands) * 4u;
  std::vector<double> cell_sum(gsz * kStride, 0.0);
  std::vector<double> cell_cnt(gsz * kStride, 0.0);
  double global_sum[kBands][4] = {};
  double global_cnt[kBands][4] = {};

  auto band_of = [&](float v) -> int {
    for (int b = 0; b < kBands - 1; ++b) {
      if (v < kBandEdges[b]) return b;
    }
    return kBands - 1;
  };

  auto band_interp = [&](float guide_v, int& bd0, int& bd1, float& bt) {
    bt = 0.0f;
    if (guide_v <= kBandKnots[0]) {
      bd0 = bd1 = 0;
    } else if (guide_v >= kBandKnots[kBands - 1]) {
      bd0 = bd1 = kBands - 1;
    } else {
      bd0 = bd1 = 0;
      for (int b = 0; b < kBands - 1; ++b) {
        if (guide_v <= kBandKnots[b + 1]) {
          bd0 = b;
          bd1 = b + 1;
          bt = (guide_v - kBandKnots[b]) / (kBandKnots[b + 1] - kBandKnots[b]);
          break;
        }
      }
    }
  };

  // Precompute x cell interpolation LUT once for both DC passes.
  std::vector<uint32_t> x0_lut(raw_w), x1_lut(raw_w);
  std::vector<float> tx_lut(raw_w);
  for (uint32_t sx = 0; sx < raw_w; ++sx) {
    const float fx_g = (float(sx) + 0.5f) / float(kCell) - 0.5f;
    const int64_t gx0 = int64_t(std::floor(fx_g));
    tx_lut[sx] = std::clamp(fx_g - float(gx0), 0.0f, 1.0f);
    x0_lut[sx] = clamp_coord(gx0, gw);
    x1_lut[sx] = clamp_coord(gx0 + 1, gw);
  }
  const uint32_t* x0_p = x0_lut.data();
  const uint32_t* x1_p = x1_lut.data();
  const float* tx_p = tx_lut.data();
  std::vector<float> bias_grid(gsz * kStride, 0.0f);

  const float hl_start = 1.0f - pedestal - 0.05f;
  const uint32_t nb_step = uint32_t(cfa_period);
  auto run_dc_pass = [&](bool flat_only, double prior_count, float win_sig_mult) {
    std::fill(cell_sum.begin(), cell_sum.end(), 0.0);
    std::fill(cell_cnt.begin(), cell_cnt.end(), 0.0);
    std::memset(global_sum, 0, sizeof(global_sum));
    std::memset(global_cnt, 0, sizeof(global_cnt));

    const float* span_src = flat_only ? acc_ptr : wsum_ptr;
    struct LocalGlobal {
      double sum[kBands][4] = {};
      double cnt[kBands][4] = {};
    };
    std::vector<LocalGlobal> per_gy(gh);
    LocalGlobal* per_gy_p = per_gy.data();
    double* csum_p = cell_sum.data();
    double* ccnt_p = cell_cnt.data();
    const float noise_eff = std::max(noise_k, 1e-4f);

    auto accum_gy = [&](uint32_t gy) {
      const uint32_t sy0 = gy * kCell;
      const uint32_t sy1 = std::min(raw_h, sy0 + kCell);
      auto& lg = per_gy_p[gy];
      for (uint32_t sy = sy0; sy < sy1; ++sy) {
        const uint32_t sy_u = (sy >= nb_step) ? (sy - nb_step) : sy;
        const uint32_t sy_d = (sy + nb_step < raw_h) ? (sy + nb_step) : sy;
        const uint8_t yp = cfa.y_phase[sy];
        const size_t row_off = size_t(sy) * raw_w;
        const float* span_row = span_src + row_off;
        const float* span_u = span_src + size_t(sy_u) * raw_w;
        const float* span_d = span_src + size_t(sy_d) * raw_w;
        for (uint32_t sx = 0; sx < raw_w; ++sx) {
          const size_t gi = row_off + sx;
          const float orig_norm = orig_ptr[gi];
          if (orig_norm >= hl_start) continue;
          const float den_raw = acc_ptr[gi], guide_v = wsum_ptr[gi];
          if (den_raw >= hl_start || guide_v >= hl_start) continue;

          const uint32_t sx_l = (sx >= nb_step) ? (sx - nb_step) : sx;
          const uint32_t sx_r = (sx + nb_step < raw_w) ? (sx + nb_step) : sx;
          const float s0 = span_row[sx];
          const float d_l = span_row[sx_l], d_r = span_row[sx_r];
          const float d_u = span_u[sx], d_d = span_d[sx];
          const float d_span = std::max({s0, d_l, d_r, d_u, d_d}) - std::min({s0, d_l, d_r, d_u, d_d});
          const float local_tol = (flat_only ? 0.012f : 0.025f) + (flat_only ? 0.14f : 0.20f) * std::max(guide_v, 0.0f);
          if (d_span <= local_tol) {
            const int ph = int(cfa.phase4[yp][cfa.x_phase[sx]]), bd = band_of(guide_v);
            const uint32_t gx = std::min(gw - 1u, sx / kCell);
            const size_t ci = (size_t(gy) * gw + gx) * kStride + size_t(bd) * 4u + size_t(ph);
            float d_val = den_raw - orig_norm;
            if (win_sig_mult > 0.0f) {
              const float lim = win_sig_mult * noise_eff * std::sqrt(std::max(guide_v, 0.0f) + 0.005f);
              d_val = std::clamp(d_val, -lim, lim);
            }
            const double d = double(d_val);
            csum_p[ci] += d;
            ccnt_p[ci] += 1.0;
            lg.sum[bd][ph] += d;
            lg.cnt[bd][ph] += 1.0;
          }
        }
      }
    };
    if (total_px >= 262144u && gh >= 4u) {
      dispatch_apply(gh, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t gy) {
        accum_gy(uint32_t(gy));
      });
    } else {
      for (uint32_t gy = 0; gy < gh; ++gy) accum_gy(gy);
    }
    for (uint32_t gy = 0; gy < gh; ++gy) {
      for (int bd = 0; bd < kBands; ++bd) {
        for (int ph = 0; ph < 4; ++ph) {
          global_sum[bd][ph] += per_gy[gy].sum[bd][ph];
          global_cnt[bd][ph] += per_gy[gy].cnt[bd][ph];
        }
      }
    }

    float global_bias[kBands][4] = {};
    for (int bd = 0; bd < kBands; ++bd) {
      for (int ph = 0; ph < 4; ++ph) {
        if (global_cnt[bd][ph] > 0.0) {
          global_bias[bd][ph] = std::clamp(float(global_sum[bd][ph] / global_cnt[bd][ph]), -0.04f, 0.04f);
        }
      }
    }
    for (int ph = 0; ph < 4; ++ph) {
      for (int bd = 0; bd < kBands; ++bd) {
        if (global_cnt[bd][ph] > 0.0) continue;
        for (int dist = 1; dist < kBands; ++dist) {
          if (bd - dist >= 0 && global_cnt[bd - dist][ph] > 0.0) { global_bias[bd][ph] = global_bias[bd - dist][ph]; break; }
          if (bd + dist < kBands && global_cnt[bd + dist][ph] > 0.0) { global_bias[bd][ph] = global_bias[bd + dist][ph]; break; }
        }
      }
    }

    for (uint32_t gy = 0; gy < gh; ++gy) {
      for (uint32_t gx = 0; gx < gw; ++gx) {
        const size_t dst_cell = (size_t(gy) * gw + gx) * kStride;
        for (int bd = 0; bd < kBands; ++bd) {
          for (int ph = 0; ph < 4; ++ph) {
            double s = prior_count * double(global_bias[bd][ph]), w = prior_count;
            for (int dy = -1; dy <= 1; ++dy) {
              const uint32_t ny = clamp_coord(int64_t(gy) + dy, gh);
              for (int dx = -1; dx <= 1; ++dx) {
                const uint32_t nx = clamp_coord(int64_t(gx) + dx, gw);
                const size_t ci = (size_t(ny) * gw + nx) * kStride + size_t(bd) * 4u + size_t(ph);
                const double c = cell_cnt[ci];
                if (c > 0.0) {
                  const double kw = (dx == 0 && dy == 0) ? 4.0 : ((dx == 0 || dy == 0) ? 2.0 : 1.0);
                  s += cell_sum[ci] * kw; w += c * kw;
                }
              }
            }
            bias_grid[dst_cell + size_t(bd) * 4u + size_t(ph)] = std::clamp(float(s / w), -0.04f, 0.04f);
          }
        }
      }
    }

    const float* bg_p = bias_grid.data();
    auto interp_cell_bias = [bg_p, gw](uint32_t cx, uint32_t cy, int bd0, int bd1, float bt, int ph) -> float {
      const size_t base = (size_t(cy) * gw + cx) * kStride + size_t(ph);
      const float v0 = bg_p[base + size_t(bd0) * 4u];
      return v0 + (bg_p[base + size_t(bd1) * 4u] - v0) * bt;
    };

    parallel_for_size(raw_h, 64u, [&](size_t y0_s, size_t y1_s) {
      for (uint32_t sy = uint32_t(y0_s); sy < uint32_t(y1_s); ++sy) {
        const float fy_g = (float(sy) + 0.5f) / float(kCell) - 0.5f;
        const int64_t gy0 = int64_t(std::floor(fy_g));
        const float ty_f = std::clamp(fy_g - float(gy0), 0.0f, 1.0f);
        const uint32_t y0 = clamp_coord(gy0, gh), y1 = clamp_coord(gy0 + 1, gh);
        const uint8_t yp = cfa.y_phase[sy];
        const size_t row_off = size_t(sy) * raw_w;
        for (uint32_t sx = 0; sx < raw_w; ++sx) {
          const size_t gi = row_off + sx;
          const int ph = int(cfa.phase4[yp][cfa.x_phase[sx]]);
          int bd0, bd1;
          float bt;
          band_interp(wsum_ptr[gi], bd0, bd1, bt);
          const uint32_t x0 = x0_p[sx], x1 = x1_p[sx];
          const float tx_f = tx_p[sx];
          const float b00 = interp_cell_bias(x0, y0, bd0, bd1, bt, ph);
          const float b10 = interp_cell_bias(x1, y0, bd0, bd1, bt, ph);
          const float b01 = interp_cell_bias(x0, y1, bd0, bd1, bt, ph);
          const float b11 = interp_cell_bias(x1, y1, bd0, bd1, bt, ph);
          acc_ptr[gi] -= (b00 * (1.0f - tx_f) + b10 * tx_f) * (1.0f - ty_f) +
                         (b01 * (1.0f - tx_f) + b11 * tx_f) * ty_f;
        }
      }
    });
  };

  // Pass 1: anchor Ansel's initial per-phase DC bias on flat regions before detail analysis.
  run_dc_pass(true, 32.0, 0.0f);

  // 3x3 same-CFA-phase binomial [1,2,1]x[1,2,1]/16 smoothing of raw input
  // (7.1x uncorrelated noise variance reduction; used directly on X-Trans and for per-band noise).
  float* orig_smooth_ptr = scratch_a.get();
  binomial_3x3_strided_f32(orig_ptr, orig_smooth_ptr, raw_w, raw_h, nb_step);

  // Empirical per-tone-band noise std measured directly from |orig - orig_smooth|.
  std::vector<float> band_res[kBands];
  const uint32_t est_step = std::max(nb_step, ((std::min(raw_w, raw_h) / 128u) / nb_step) * nb_step);
  for (uint32_t sy = 0; sy < raw_h; sy += est_step) {
    for (uint32_t sx = 0; sx < raw_w; sx += est_step) {
      const size_t gi = size_t(sy) * raw_w + sx;
      const float g = wsum_ptr[gi];
      if (g < -0.02f || g >= hl_start) continue;
      const int bd = band_of(g);
      if (band_res[bd].size() < 8192u) band_res[bd].push_back(std::fabs(orig_ptr[gi] - orig_smooth_ptr[gi]));
    }
  }
  const float k_eff = std::max(noise_k, 1e-4f);
  float sigma_band[kBands] = {};
  for (int bd = 0; bd < kBands; ++bd) {
    const float fallback_sig = k_eff * std::sqrt(kBandKnots[bd] + 0.005f);
    if (band_res[bd].size() >= 64u) {
      const size_t q25 = band_res[bd].size() / 4u;
      std::nth_element(band_res[bd].begin(), band_res[bd].begin() + q25, band_res[bd].end());
      sigma_band[bd] = std::max(band_res[bd][q25] / 0.2550f, 0.25f * fallback_sig);
    } else {
      sigma_band[bd] = fallback_sig;
    }
  }

  auto sigma_at = [&](float guide_v) -> float {
    int bd0, bd1;
    float bt;
    band_interp(guide_v, bd0, bd1, bt);
    return std::max(1e-4f, sigma_band[bd0] + (sigma_band[bd1] - sigma_band[bd0]) * bt);
  };

  if (!raw_info.is_xtrans) {
    // Opponent luma-detail recovery on Bayer mosaic.
    // Reuse `scratch_a` (orig_smooth is unused in Bayer path) as `g_smooth`!
    std::unique_ptr<float[]> g_orig_b(new float[total_px]);
    std::unique_ptr<float[]> g_den_b(new float[total_px]);
    std::unique_ptr<float[]> g_guide_b(new float[total_px]);
    std::unique_ptr<float[]> g_lpf_b(new float[total_px]);
    std::unique_ptr<float[]> struct_b(new float[total_px]);
    float* g_orig = g_orig_b.get();
    float* g_den = g_den_b.get();
    float* g_guide = g_guide_b.get();
    float* g_smooth = orig_smooth_ptr;
    float* g_lpf = g_lpf_b.get();
    float* struct_map = struct_b.get();

    parallel_for_size(raw_h, 64u, [&](size_t y0_s, size_t y1_s) {
      for (uint32_t sy = uint32_t(y0_s); sy < uint32_t(y1_s); ++sy) {
        const uint8_t yp = cfa.y_phase[sy];
        const uint32_t sy_u = (sy > 0u) ? (sy - 1u) : sy, sy_d = (sy + 1u < raw_h) ? (sy + 1u) : sy;
        const size_t row_off = size_t(sy) * raw_w;
        for (uint32_t sx = 0; sx < raw_w; ++sx) {
          const size_t gi = row_off + sx;
          if (cfa.color[yp][cfa.x_phase[sx]] == 1u) {
            g_orig[gi] = orig_ptr[gi];
            g_den[gi] = acc_ptr[gi];
          } else {
            const uint32_t sx_l = (sx > 0u) ? (sx - 1u) : sx, sx_r = (sx + 1u < raw_w) ? (sx + 1u) : sx;
            g_orig[gi] = 0.25f * (orig_ptr[row_off + sx_l] + orig_ptr[row_off + sx_r] +
                                  orig_ptr[size_t(sy_u) * raw_w + sx] + orig_ptr[size_t(sy_d) * raw_w + sx]);
            g_den[gi] = 0.25f * (acc_ptr[row_off + sx_l] + acc_ptr[row_off + sx_r] +
                                 acc_ptr[size_t(sy_u) * raw_w + sx] + acc_ptr[size_t(sy_d) * raw_w + sx]);
          }
        }
      }
    });
    box_blur_2d_f32(g_den, g_guide, raw_w, raw_h, 3);
    binomial_3x3_strided_f32(g_orig, g_smooth, raw_w, raw_h, 1u);
    box_blur_2d_f32(g_orig, g_lpf, raw_w, raw_h, 3);

    parallel_for_size(raw_h, 64u, [&](size_t y0_s, size_t y1_s) {
      for (uint32_t sy = uint32_t(y0_s); sy < uint32_t(y1_s); ++sy) {
        const uint32_t sy_u = (sy > 3u) ? (sy - 4u) : 0u, sy_d = (sy + 4u < raw_h) ? (sy + 4u) : (raw_h - 1u);
        const uint32_t sy_u8 = (sy > 7u) ? (sy - 8u) : sy_u, sy_d8 = (sy + 8u < raw_h) ? (sy + 8u) : sy_d;
        const size_t row_off = size_t(sy) * raw_w;
        const float* r_c = g_lpf + row_off;
        const float* r_u = g_lpf + size_t(sy_u) * raw_w;
        const float* r_d = g_lpf + size_t(sy_d) * raw_w;
        const float* r_u8 = g_lpf + size_t(sy_u8) * raw_w;
        const float* r_d8 = g_lpf + size_t(sy_d8) * raw_w;
        for (uint32_t sx = 0; sx < raw_w; ++sx) {
          const size_t gi = row_off + sx;
          const uint32_t sx_l = (sx > 3u) ? (sx - 4u) : 0u, sx_r = (sx + 4u < raw_w) ? (sx + 4u) : (raw_w - 1u);
          const uint32_t sx_l8 = (sx > 7u) ? (sx - 8u) : sx_l, sx_r8 = (sx + 8u < raw_w) ? (sx + 8u) : sx_r;
          const float gx = std::fabs(r_c[sx_r] - r_c[sx_l]);
          const float gy = std::fabs(r_d[sx] - r_u[sx]);
          const float gxw = std::fabs(r_c[sx_r8] - r_c[sx_l8]);
          const float gyw = std::fabs(r_d8[sx] - r_u8[sx]);
          struct_map[gi] = 0.70f * std::max(gx, gy) + 0.70f * std::max(gxw, gyw) + 0.60f * std::fabs(r_c[sx] - g_guide[gi]);
        }
      }
    });

    const float keep_scale = std::clamp(0.96f - 0.04f * eff_str, 0.88f, 0.96f);
    parallel_for_size(total_px, 262144u, [&](size_t i0, size_t i1) {
      for (size_t gi = i0; gi < i1; ++gi) {
        const float gg = g_guide[gi], sigma_true_px = sigma_at(gg), s_val = struct_map[gi];
        const float detail_gate = smoothstep_f(0.50f * sigma_true_px, 1.08f * sigma_true_px, s_val);
        const float edge_gate = smoothstep_f(1.40f * sigma_true_px, 3.00f * sigma_true_px, s_val);
        const float raw_hp = g_smooth[gi] - g_lpf[gi];
        const float orig_hp = g_orig[gi] - g_lpf[gi];
        const float den_hp = g_den[gi] - gg;
        float target_hp = raw_hp;
        if (den_hp * raw_hp > 0.0f && std::fabs(den_hp) > std::fabs(raw_hp) && orig_hp * den_hp > 0.0f) {
          const float crisp_gate = smoothstep_f(2.20f * sigma_true_px, 3.80f * sigma_true_px, std::fabs(raw_hp));
          if (crisp_gate > 0.0f) {
            const float clamped_den_hp = std::copysign(std::min(std::fabs(den_hp), std::fabs(orig_hp)), den_hp);
            target_hp = raw_hp + crisp_gate * (clamped_den_hp - raw_hp);
          }
        }
        const float luma_delta = detail_gate * keep_scale * ((g_lpf[gi] - gg) + (target_hp - den_hp)) +
                                 edge_gate * 0.15f * (g_orig[gi] - g_smooth[gi]);
        const float ch_scale = (gg > 2e-4f) ? std::clamp(std::max(0.0f, wsum_ptr[gi]) / gg, 0.25f, 3.0f) : 1.0f;
        acc_ptr[gi] += luma_delta * ch_scale * smoothstep_f(0.001f, 0.005f, gg);
      }
    });
  } else {
    std::unique_ptr<float[]> struct_raw_b(new float[total_px]);
    std::unique_ptr<float[]> struct_map_b(new float[total_px]);
    float* struct_raw = struct_raw_b.get();
    float* struct_map = struct_map_b.get();
    const uint32_t nb2 = nb_step * 2u;
    parallel_for_size(raw_h, 64u, [&](size_t y0_s, size_t y1_s) {
      for (uint32_t sy = uint32_t(y0_s); sy < uint32_t(y1_s); ++sy) {
        const uint32_t sy_u = (sy >= nb_step) ? (sy - nb_step) : sy;
        const uint32_t sy_d = (sy + nb_step < raw_h) ? (sy + nb_step) : sy;
        const uint32_t sy_u2 = (sy >= nb2) ? (sy - nb2) : sy_u;
        const uint32_t sy_d2 = (sy + nb2 < raw_h) ? (sy + nb2) : sy_d;
        const size_t row_off = size_t(sy) * raw_w;
        for (uint32_t sx = 0; sx < raw_w; ++sx) {
          const size_t gi = row_off + sx;
          const uint32_t sx_l = (sx >= nb_step) ? (sx - nb_step) : sx;
          const uint32_t sx_r = (sx + nb_step < raw_w) ? (sx + nb_step) : sx;
          const uint32_t sx_l2 = (sx >= nb2) ? (sx - nb2) : sx_l;
          const uint32_t sx_r2 = (sx + nb2 < raw_w) ? (sx + nb2) : sx_r;
          const float gx = std::fabs(orig_smooth_ptr[row_off + sx_r] - orig_smooth_ptr[row_off + sx_l]);
          const float gy = std::fabs(orig_smooth_ptr[size_t(sy_d) * raw_w + sx] - orig_smooth_ptr[size_t(sy_u) * raw_w + sx]);
          const float gxw = std::fabs(orig_smooth_ptr[row_off + sx_r2] - orig_smooth_ptr[row_off + sx_l2]);
          const float gyw = std::fabs(orig_smooth_ptr[size_t(sy_d2) * raw_w + sx] - orig_smooth_ptr[size_t(sy_u2) * raw_w + sx]);
          const float coh_diff = std::fabs(orig_smooth_ptr[gi] - acc_ptr[gi]);
          struct_raw[gi] = 0.45f * std::max(gx, gy) + 0.45f * std::max(gxw, gyw) + 0.85f * coh_diff;
        }
      }
    });
    box_blur_2d_f32(struct_raw, struct_map, raw_w, raw_h, 1);

    const float keep_scale = std::clamp(1.0f - 0.06f * eff_str, 0.88f, 1.0f);
    parallel_for_size(total_px, 262144u, [&](size_t i0, size_t i1) {
      for (size_t gi = i0; gi < i1; ++gi) {
        const float den_unbiased = acc_ptr[gi];
        const float sigma_true_px = sigma_at(wsum_ptr[gi]);
        const float s_val = struct_map[gi];
        const float detail_gate = smoothstep_f(0.28f * sigma_true_px, 0.72f * sigma_true_px, s_val);
        const float edge_gate = smoothstep_f(1.40f * sigma_true_px, 3.20f * sigma_true_px, s_val);
        acc_ptr[gi] = den_unbiased
            + detail_gate * keep_scale * (orig_smooth_ptr[gi] - den_unbiased)
            + edge_gate * 0.35f * (orig_ptr[gi] - orig_smooth_ptr[gi]);
      }
    });
  }

  // Refresh phase guide after detail recovery, then run Pass 2 zero-DC calibration
  // to eliminate any warm-shadow R/B drift introduced by directional detail transfer.
  phase_box_blur_2d_f32(acc_ptr, wsum_ptr, raw_w, raw_h, raw_info, 2, scratch_a.get());
  run_dc_pass(false, 8.0, 4.0f);

  parallel_for_size(raw_h, 64u, [&](size_t y0_s, size_t y1_s) {
    for (uint32_t sy = uint32_t(y0_s); sy < uint32_t(y1_s); ++sy) {
      const uint8_t yp = cfa.y_phase[sy];
      const size_t row_off = size_t(sy) * raw_w;
      uint16_t* out_row = raw_out + row_off;
      for (uint32_t sx = 0; sx < raw_w; ++sx) {
        const size_t gi = row_off + sx;
        const uint8_t xp = cfa.x_phase[sx];
        const float bk = cfa.black[yp][xp];
        const float range = std::max(1.0f, cfa.white - bk);
        float orig_norm = orig_ptr[gi];
        float den_norm = acc_ptr[gi];
        const float hl_fade = (orig_norm > hl_start)
            ? std::clamp(1.0f - (orig_norm - hl_start) * 10.0f, 0.0f, 1.0f)
            : 1.0f;
        if (g2_align.active && yp == g2_align.g2_yp && xp == g2_align.g2_xp) {
          const float inv_a = 1.0f / std::max(g2_align.alpha, 0.25f);
          orig_norm = (orig_norm - g2_align.beta) * inv_a;
          den_norm = (den_norm - g2_align.beta) * inv_a;
        }
        const float final_norm = orig_norm + (den_norm - orig_norm) * blend * hl_fade;
        const float out_val = final_norm * range + bk;
        out_row[sx] = uint16_t(std::clamp(out_val, 0.0f, 65535.0f) + 0.5f);
      }
    }
  });
}

struct TiledCoremlConfig {
  std::string model_label;
  NSString* in_feature = nil;
  NSString* out_feature = nil;
  uint32_t in_w = 0;
  uint32_t in_h = 0;
  uint32_t in_channels = 3;
  uint32_t out_channels = 3;
  uint32_t in_tile = 512;
  uint32_t in_halo = 32;
  uint32_t scale = 1;
};

using TilePackFn = std::function<bool(uint32_t tx,
                                      uint32_t ty,
                                      float* inPtr,
                                      int64_t in_s1,
                                      int64_t in_s2,
                                      int64_t in_s3,
                                      std::string& err)>;

static inline bool is_finite_bits(float v) {
  uint32_t b;
  std::memcpy(&b, &v, sizeof(b));
  return (b & 0x7F800000u) != 0x7F800000u;
}

static bool accumulate_tiled_output(const ArrayView4D& outView,
                                    const TiledCoremlConfig& cfg,
                                    uint32_t tx,
                                    uint32_t ty,
                                    uint32_t in_core,
                                    uint32_t out_core,
                                    uint32_t out_halo,
                                    uint32_t sr_w,
                                    uint32_t sr_h,
                                    const std::array<std::vector<float>, 4>& win_lut,
                                    float* acc_ptr,
                                    float* wsum_ptr,
                                    std::string& err) {
  const uint32_t otx = tx * cfg.scale;
  const uint32_t oty = ty * cfg.scale;
  const float* wy_lut = win_lut[((ty == 0u) ? 1 : 0) | ((ty + in_core >= cfg.in_h) ? 2 : 0)].data();
  const float* wx_lut = win_lut[((tx == 0u) ? 1 : 0) | ((tx + in_core >= cfg.in_w) ? 2 : 0)].data();
  const uint32_t y_lim = std::min(out_core, sr_h - oty);
  const uint32_t x_lim = std::min(out_core, sr_w - otx);
  const uint32x4_t inf_mask = vdupq_n_u32(0x7F800000u);
  const float32x4_t vzero = vdupq_n_f32(0.0f);
  const float32x4_t vone = vdupq_n_f32(1.0f);

  if (outView.s3 == 1 && !outView.is_f16 && cfg.out_channels == 1u) {
    const float* base = reinterpret_cast<const float*>(outView.bytes);
    for (uint32_t y = 0; y < y_lim; ++y) {
      const float wy = wy_lut[y];
      const float32x4_t vwy = vdupq_n_f32(wy);
      const float* src = base + int64_t(y + out_halo) * outView.s2 + out_halo;
      const size_t row_gi = size_t(oty + y) * sr_w + otx;
      float* a_row = acc_ptr + row_gi;
      float* w_row = wsum_ptr + row_gi;
      uint32_t x = 0;
      for (; x + 4u <= x_lim; x += 4u) {
        const float32x4_t pv = vld1q_f32(src + x);
        const uint32x4_t bad = vceqq_u32(vandq_u32(vreinterpretq_u32_f32(pv), inf_mask), inf_mask);
        if (vmaxvq_u32(bad) != 0u) {
          err = "Non-finite output from " + cfg.model_label + " CoreML model";
          return false;
        }
        const float32x4_t clamped = vminq_f32(vmaxq_f32(pv, vzero), vone);
        const float32x4_t w = vmulq_f32(vwy, vld1q_f32(wx_lut + x));
        vst1q_f32(a_row + x, vfmaq_f32(vld1q_f32(a_row + x), clamped, w));
        vst1q_f32(w_row + x, vaddq_f32(vld1q_f32(w_row + x), w));
      }
      for (; x < x_lim; ++x) {
        const float pv = src[x];
        if (!is_finite_bits(pv)) {
          err = "Non-finite output from " + cfg.model_label + " CoreML model";
          return false;
        }
        const float w = wy * wx_lut[x];
        a_row[x] += std::clamp(pv, 0.0f, 1.0f) * w;
        w_row[x] += w;
      }
    }
    return true;
  }

  if (outView.s3 == 1 && !outView.is_f16 && cfg.out_channels == 3u) {
    const float* base = reinterpret_cast<const float*>(outView.bytes);
    const float* base0 = base + 0 * outView.s1;
    const float* base1 = base + 1 * outView.s1;
    const float* base2 = base + 2 * outView.s1;
    for (uint32_t y = 0; y < y_lim; ++y) {
      const float wy = wy_lut[y];
      const float32x4_t vwy = vdupq_n_f32(wy);
      const int64_t srow = int64_t(y + out_halo) * outView.s2 + out_halo;
      const float* r0 = base0 + srow;
      const float* r1 = base1 + srow;
      const float* r2 = base2 + srow;
      const size_t row_gi = size_t(oty + y) * sr_w + otx;
      float* a_row = acc_ptr + row_gi * 3u;
      float* w_row = wsum_ptr + row_gi;
      uint32_t x = 0;
      for (; x + 4u <= x_lim; x += 4u) {
        const float32x4_t p0 = vld1q_f32(r0 + x);
        const float32x4_t p1 = vld1q_f32(r1 + x);
        const float32x4_t p2 = vld1q_f32(r2 + x);
        const uint32x4_t bad0 = vceqq_u32(vandq_u32(vreinterpretq_u32_f32(p0), inf_mask), inf_mask);
        const uint32x4_t bad1 = vceqq_u32(vandq_u32(vreinterpretq_u32_f32(p1), inf_mask), inf_mask);
        const uint32x4_t bad2 = vceqq_u32(vandq_u32(vreinterpretq_u32_f32(p2), inf_mask), inf_mask);
        if (vmaxvq_u32(vorrq_u32(bad0, vorrq_u32(bad1, bad2))) != 0u) {
          err = "Non-finite output from " + cfg.model_label + " CoreML model";
          return false;
        }
        const float32x4_t w = vmulq_f32(vwy, vld1q_f32(wx_lut + x));
        float32x4x3_t cur = vld3q_f32(a_row + x * 3u);
        cur.val[0] = vfmaq_f32(cur.val[0], vminq_f32(vmaxq_f32(p0, vzero), vone), w);
        cur.val[1] = vfmaq_f32(cur.val[1], vminq_f32(vmaxq_f32(p1, vzero), vone), w);
        cur.val[2] = vfmaq_f32(cur.val[2], vminq_f32(vmaxq_f32(p2, vzero), vone), w);
        vst3q_f32(a_row + x * 3u, cur);
        vst1q_f32(w_row + x, vaddq_f32(vld1q_f32(w_row + x), w));
      }
      for (; x < x_lim; ++x) {
        const float c0 = r0[x], c1 = r1[x], c2 = r2[x];
        if (!is_finite_bits(c0) || !is_finite_bits(c1) || !is_finite_bits(c2)) {
          err = "Non-finite output from " + cfg.model_label + " CoreML model";
          return false;
        }
        const float w = wy * wx_lut[x];
        a_row[x * 3u + 0] += std::clamp(c0, 0.0f, 1.0f) * w;
        a_row[x * 3u + 1] += std::clamp(c1, 0.0f, 1.0f) * w;
        a_row[x * 3u + 2] += std::clamp(c2, 0.0f, 1.0f) * w;
        w_row[x] += w;
      }
    }
    return true;
  }

  for (uint32_t y = 0; y < y_lim; ++y) {
    const uint32_t gy = oty + y;
    const float wy = wy_lut[y];
    const size_t row_gi = size_t(gy) * sr_w + otx;
    for (uint32_t x = 0; x < x_lim; ++x) {
      const float w = wy * wx_lut[x];
      const size_t gi = row_gi + x;
      for (uint32_t c = 0; c < cfg.out_channels; ++c) {
        const float pv = outView.at(c, y + out_halo, x + out_halo);
        if (!is_finite_bits(pv)) {
          err = "Non-finite output from " + cfg.model_label + " CoreML model";
          return false;
        }
        acc_ptr[gi * cfg.out_channels + c] += std::clamp(pv, 0.0f, 1.0f) * w;
      }
      wsum_ptr[gi] += w;
    }
  }
  return true;
}

// Shared pipelined tiled CoreML inference & raised-cosine overlap-add driver used by Ansel, SCUNet, and RealPLKSR.
// Uses bounded pre-allocated tile slots (3 slots, max 2 in-flight CoreML predictions) overlapping CPU pack,
// CoreML prediction, and strict row-major (ty, tx) deterministic overlap-add.
static bool run_tiled_coreml_inference(MLModel* model,
                                       const TiledCoremlConfig& cfg,
                                       const TilePackFn& pack_fn,
                                       std::vector<float>& acc,
                                       std::vector<float>& wsum,
                                       std::string& err) {
  const uint32_t in_core = cfg.in_tile - 2u * cfg.in_halo;
  const uint32_t in_step = in_core - cfg.in_halo;
  const uint32_t out_halo = cfg.in_halo * cfg.scale;
  const uint32_t out_core = in_core * cfg.scale;
  const uint32_t sr_w = cfg.in_w * cfg.scale;
  const uint32_t sr_h = cfg.in_h * cfg.scale;

  struct TileCoord { uint32_t tx; uint32_t ty; };
  std::vector<TileCoord> tiles;
  tiles.reserve(size_t((cfg.in_h + in_step - 1u) / in_step) * ((cfg.in_w + in_step - 1u) / in_step));
  for (uint32_t ty = 0; ty < cfg.in_h; ty += in_step) {
    for (uint32_t tx = 0; tx < cfg.in_w; tx += in_step) {
      tiles.push_back({tx, ty});
    }
  }

  // Precompute the 4 possible 1D raised-cosine window tables for (first, last) edge flags.
  std::array<std::vector<float>, 4> win_lut;
  for (int mask = 0; mask < 4; ++mask) {
    const bool is_first = (mask & 1) != 0;
    const bool is_last = (mask & 2) != 0;
    win_lut[mask].resize(out_core);
    for (uint32_t p = 0; p < out_core; ++p) {
      win_lut[mask][p] = raised_cosine_window(p, out_core, out_halo, is_first, is_last);
    }
  }

  const size_t sr_px = size_t(sr_w) * sr_h;
  acc.assign(sr_px * cfg.out_channels, 0.0f);
  wsum.assign(sr_px, 0.0f);
  if (tiles.empty()) return true;

  constexpr size_t kMaxSlots = 3u;
  const size_t n_slots = std::min<size_t>(kMaxSlots, tiles.size());
  struct TileSlot {
    MLMultiArray* __strong inArr = nil;
    id<MLFeatureProvider> __strong inp = nil;
    float* inPtr = nullptr;
    int64_t in_s1 = 0, in_s2 = 0, in_s3 = 0;
    dispatch_semaphore_t done_sem = nil;
    id<MLFeatureProvider> __strong pred = nil;
    std::string pred_err;
    bool in_flight = false;
  };
  std::array<TileSlot, kMaxSlots> slots;
  NSError* nserr = nil;
  for (size_t s = 0; s < n_slots; ++s) {
    slots[s].inArr = [[MLMultiArray alloc] initWithShape:@[@1, @(cfg.in_channels), @(cfg.in_tile), @(cfg.in_tile)]
                                                dataType:MLMultiArrayDataTypeFloat32
                                                   error:&nserr];
    if (!slots[s].inArr) {
      err = "Failed to allocate CoreML MLMultiArray for " + cfg.model_label;
      return false;
    }
    slots[s].inp = [[MLDictionaryFeatureProvider alloc] initWithDictionary:@{cfg.in_feature : slots[s].inArr}
                                                                     error:&nserr];
    if (!slots[s].inp) {
      err = "Failed creating MLDictionaryFeatureProvider for " + cfg.model_label;
      return false;
    }
    slots[s].inPtr = static_cast<float*>(slots[s].inArr.dataPointer);
    slots[s].in_s1 = slots[s].inArr.strides[1].longLongValue;
    slots[s].in_s2 = slots[s].inArr.strides[2].longLongValue;
    slots[s].in_s3 = slots[s].inArr.strides[3].longLongValue;
    slots[s].done_sem = dispatch_semaphore_create(0);
  }

  auto consume_pred = [&](id<MLFeatureProvider> pred, const TileCoord& tc) -> bool {
    MLMultiArray* outArr = [pred featureValueForName:cfg.out_feature].multiArrayValue;
    if (!outArr) {
      err = "Missing '" + std::string(cfg.out_feature.UTF8String) + "' tensor from " + cfg.model_label;
      return false;
    }
    const ArrayView4D outView = make_array_view(outArr, err);
    if (!outView.valid) return false;
    return accumulate_tiled_output(outView, cfg, tc.tx, tc.ty, in_core, out_core, out_halo,
                                   sr_w, sr_h, win_lut, acc.data(), wsum.data(), err);
  };

  if (tiles.size() == 1u) {
    if (!pack_fn(tiles[0].tx, tiles[0].ty, slots[0].inPtr, slots[0].in_s1, slots[0].in_s2, slots[0].in_s3, err)) {
      return false;
    }
    id<MLFeatureProvider> pred = [model predictionFromFeatures:slots[0].inp error:&nserr];
    if (!pred) {
      err = "CoreML inference failed for " + cfg.model_label + ": " +
            (nserr ? std::string(nserr.localizedDescription.UTF8String) : "unknown error");
      return false;
    }
    return consume_pred(pred, tiles[0]);
  }

  auto submit_slot = [&](size_t s) {
    TileSlot* sl = &slots[s];
    sl->pred = nil;
    sl->pred_err.clear();
    sl->in_flight = true;
    dispatch_semaphore_t sem = sl->done_sem;
    const std::string label = cfg.model_label;
    [model predictionFromFeatures:sl->inp completionHandler:^(id<MLFeatureProvider> _Nullable out, NSError* _Nullable cerr) {
      if (!out) {
        sl->pred_err = "CoreML inference failed for " + label + ": " +
                       (cerr ? std::string(cerr.localizedDescription.UTF8String) : "unknown error");
      } else {
        sl->pred = out;
      }
      dispatch_semaphore_signal(sem);
    }];
  };

  auto drain_inflight = [&]() {
    for (size_t s = 0; s < n_slots; ++s) {
      if (slots[s].in_flight) {
        dispatch_semaphore_wait(slots[s].done_sem, DISPATCH_TIME_FOREVER);
        slots[s].in_flight = false;
        slots[s].pred = nil;
      }
    }
  };

  // Prime pipeline: submit tile 0, submit tile 1, pack tile 2 while CoreML runs 0 & 1.
  if (!pack_fn(tiles[0].tx, tiles[0].ty, slots[0].inPtr, slots[0].in_s1, slots[0].in_s2, slots[0].in_s3, err)) {
    return false;
  }
  submit_slot(0);
  if (!pack_fn(tiles[1].tx, tiles[1].ty, slots[1].inPtr, slots[1].in_s1, slots[1].in_s2, slots[1].in_s3, err)) {
    drain_inflight();
    return false;
  }
  submit_slot(1);

  bool slot2_packed = false;
  if (tiles.size() > 2u) {
    if (!pack_fn(tiles[2].tx, tiles[2].ty, slots[2].inPtr, slots[2].in_s1, slots[2].in_s2, slots[2].in_s3, err)) {
      drain_inflight();
      return false;
    }
    slot2_packed = true;
  }

  for (size_t i = 0; i < tiles.size(); ++i) {
    const size_t s = i % n_slots;
    dispatch_semaphore_wait(slots[s].done_sem, DISPATCH_TIME_FOREVER);
    slots[s].in_flight = false;
    id<MLFeatureProvider> pred = slots[s].pred;
    slots[s].pred = nil;
    std::string perr = std::move(slots[s].pred_err);
    slots[s].pred_err.clear();

    if (!pred) {
      err = perr;
      drain_inflight();
      return false;
    }

    // Immediately submit pre-packed tile i+2 so CoreML queue stays saturated while CPU runs OLA.
    if (i + 2u < tiles.size()) {
      const size_t s_next = (i + 2u) % n_slots;
      if (i == 0u ? slot2_packed : true) {
        submit_slot(s_next);
      }
    }

    @autoreleasepool {
      if (!consume_pred(pred, tiles[i])) {
        drain_inflight();
        return false;
      }
      pred = nil;
    }

    // Pre-pack tile i+3 into the newly freed slot `s` while CoreML runs i+1 & i+2.
    if (i + 3u < tiles.size()) {
      if (!pack_fn(tiles[i + 3u].tx, tiles[i + 3u].ty, slots[s].inPtr, slots[s].in_s1, slots[s].in_s2, slots[s].in_s3, err)) {
        drain_inflight();
        return false;
      }
    }
  }

  return true;
}

static bool pack_rgb_srgb_tile(const float* rgba_in,
                               uint32_t width,
                               uint32_t height,
                               uint32_t tx,
                               uint32_t ty,
                               uint32_t tile,
                               uint32_t halo,
                               const char* err_task,
                               float* inPtr,
                               int64_t in_s1,
                               int64_t in_s2,
                               int64_t in_s3,
                               std::string& err) {
  uint32_t sx_stack[512];
  std::vector<uint32_t> sx_heap;
  uint32_t* sx_lut = sx_stack;
  if (tile > 512u) {
    sx_heap.resize(tile);
    sx_lut = sx_heap.data();
  }
  for (uint32_t x = 0; x < tile; ++x) {
    sx_lut[x] = clamp_coord(int64_t(tx) + int64_t(x) - int64_t(halo), width);
  }
  float* ch0 = inPtr + 0 * in_s1;
  float* ch1 = inPtr + 1 * in_s1;
  float* ch2 = inPtr + 2 * in_s1;
  const bool unit_s3 = (in_s3 == 1);
  for (uint32_t y = 0; y < tile; ++y) {
    const uint32_t sy = clamp_coord(int64_t(ty) + int64_t(y) - int64_t(halo), height);
    const float* srow = rgba_in + size_t(sy) * width * 4u;
    const int64_t row_off = int64_t(y) * in_s2;
    if (unit_s3) {
      float* d0 = ch0 + row_off;
      float* d1 = ch1 + row_off;
      float* d2 = ch2 + row_off;
      for (uint32_t x = 0; x < tile; ++x) {
        const size_t si = size_t(sx_lut[x]) * 4u;
        const float r = srow[si + 0], g = srow[si + 1], b = srow[si + 2];
        if (!is_finite_bits(r) || !is_finite_bits(g) || !is_finite_bits(b)) {
          err = std::string("Non-finite input pixel passed to ") + err_task;
          return false;
        }
        d0[x] = srgb_oetf(r);
        d1[x] = srgb_oetf(g);
        d2[x] = srgb_oetf(b);
      }
    } else {
      for (uint32_t x = 0; x < tile; ++x) {
        const size_t si = size_t(sx_lut[x]) * 4u;
        const float r = srow[si + 0], g = srow[si + 1], b = srow[si + 2];
        if (!is_finite_bits(r) || !is_finite_bits(g) || !is_finite_bits(b)) {
          err = std::string("Non-finite input pixel passed to ") + err_task;
          return false;
        }
        const int64_t off = row_off + int64_t(x) * in_s3;
        ch0[off] = srgb_oetf(r);
        ch1[off] = srgb_oetf(g);
        ch2[off] = srgb_oetf(b);
      }
    }
  }
  return true;
}

}  // namespace

struct NeuralDenoiseSrEngine::Impl {
  struct CachedModel {
    std::string path;
    MLComputeUnits compute_units = MLComputeUnitsCPUAndGPU;
    MLModel* __strong model = nil;
  };

  struct SharedModelStore {
    std::mutex mu;
    std::unordered_map<std::string, CachedModel> cache;
  };

  static SharedModelStore& shared_store() {
    static SharedModelStore s;
    return s;
  }

  static MLModel* get_or_load_model(const std::string& model_id,
                                    const std::string& task,
                                    const std::string& dir_override,
                                    std::string& err) {
    ModelBundlePaths bundle;
    if (!ModelManager::resolve_model_bundle(model_id, task, bundle, err, dir_override)) {
      return nil;
    }
    const MLComputeUnits cu = parse_compute_units(bundle.compute_units);
    const std::string key = model_id + "|" + bundle.primary_path;

    CoreMlProcessLock coreml_lock;
    auto& st = shared_store();
    std::lock_guard<std::mutex> lock(st.mu);
    auto it = st.cache.find(key);
    if (it != st.cache.end() && it->second.model != nil && it->second.compute_units == cu) {
      return it->second.model;
    }

    @autoreleasepool {
      NSURL* url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:bundle.primary_path.c_str()]];
      MLModelConfiguration* cfg = [[MLModelConfiguration alloc] init];
      cfg.computeUnits = cu;
      NSError* nserr = nil;
      MLModel* loaded = [MLModel modelWithContentsOfURL:url configuration:cfg error:&nserr];
      if (!loaded) {
        err = "Failed to load CoreML model '" + model_id + "' at '" + bundle.primary_path + "': " +
              (nserr ? std::string(nserr.localizedDescription.UTF8String) : "unknown CoreML error");
        return nil;
      }
      CachedModel cm;
      cm.path = bundle.primary_path;
      cm.compute_units = cu;
      cm.model = loaded;
      st.cache[key] = cm;
      return loaded;
    }
  }
};

NeuralDenoiseSrEngine::NeuralDenoiseSrEngine() : impl_(std::make_unique<Impl>()) {}
NeuralDenoiseSrEngine::~NeuralDenoiseSrEngine() = default;

void NeuralDenoiseSrEngine::clear_cache() {
  auto& st = Impl::shared_store();
  std::lock_guard<std::mutex> lock(st.mu);
  st.cache.clear();
}

void NeuralDenoiseSrEngine::prewarm_model(const std::string& model_id,
                                          const std::string& task,
                                          const std::string& models_dir_override) {
  std::string ignored_err;
  Impl::get_or_load_model(model_id, task, models_dir_override, ignored_err);
}

bool NeuralDenoiseSrEngine::run_ansel_raw_denoise_u16(const uint16_t* raw_in,
                                                      uint16_t* raw_out,
                                                      uint32_t raw_w,
                                                      uint32_t raw_h,
                                                      const RawImageInfo& raw_info,
                                                      const AiRawDenoiseParams& params,
                                                      std::string& out_backend,
                                                      double& out_ms,
                                                      std::string& err,
                                                      const std::string& models_dir_override) {
  const double t0 = now_ms();
  out_backend = "coreml_ansel_raw_ane";
  if (!raw_in || !raw_out || raw_w < 8u || raw_h < 8u) {
    err = "Invalid RAW buffer dimensions for ai_raw_denoise";
    return false;
  }

  // Always resolve & validate model first if enabled with non-zero strength/blend;
  // strength == 0 is a documented bit-exact identity skip.
  const float str = std::clamp(params.strength, 0.0f, 1.0f);
  const float bl = std::clamp(params.blend, 0.0f, 1.0f);
  if (str <= 1e-6f || bl <= 1e-6f) {
    if (raw_out != raw_in) {
      std::memcpy(raw_out, raw_in, size_t(raw_w) * raw_h * sizeof(uint16_t));
    }
    out_ms = now_ms() - t0;
    return true;
  }

  CoreMlProcessLock coreml_lock;
  MLModel* model = impl_->get_or_load_model("ansel_raw_denoise", "ai_raw_denoise", models_dir_override, err);
  if (!model) return false;

  @autoreleasepool {
    constexpr uint32_t kTile = 512u;
    constexpr uint32_t kHalo = 32u;
    const float white = (raw_info.white > 1.0f) ? raw_info.white : 16383.0f;
    const float iso_eff = (raw_info.iso > 1.0f) ? raw_info.iso : 1600.0f;
    const float low_iso = smoothstep_f(100.0f, 400.0f, iso_eff);
    const float eff_str = str * (0.12f + 0.88f * low_iso);
    const CfaLookupTables cfa = CfaLookupTables::build(raw_info, raw_w, raw_h, white);
    const BayerG2Align g2_align = fit_bayer_g2_to_g1(raw_in, raw_w, raw_h, raw_info, cfa);
    const float noise_k = estimate_raw_noise_k(raw_in, raw_w, raw_h, cfa);
    // Representative mid-shadow noise std at norm=0.05 for Ansel's noise-conditioning input
    const float sigma_meas_ref = noise_k * std::sqrt(0.055f);
    const float sigma_iso = 0.00024f * std::sqrt(std::max(iso_eff, 100.0f)) * eff_str * 1.35f;
    const float sigma_from_meas = (sigma_meas_ref > 1e-5f) ? (sigma_meas_ref * 1.50f * eff_str) : sigma_iso;
    const float sigma_scale = std::clamp(
        std::max(0.50f * sigma_iso + 0.50f * sigma_from_meas, sigma_from_meas),
        0.0005f, 0.052f);
    const float sigma_floor_sq = (0.35f * sigma_scale) * (0.35f * sigma_scale);
    const float sigma_gain_sq = sigma_scale * sigma_scale;
    // Interior pedestal keeps sub-black negative Gaussian read noise strictly inside
    // Ansel's trained interior [0.05, 1.0] instead of zero-clamping into a half-normal
    // distribution (which caused asymmetric dark-shadow rectification and color cast).
    constexpr float kPedestal = 0.05f;

    float eff_scale[6][6] = {};
    float eff_bias[6][6] = {};
    for (int yp = 0; yp < cfa.period; ++yp) {
      for (int xp = 0; xp < cfa.period; ++xp) {
        const float bk = cfa.black[yp][xp];
        const float ir = cfa.inv_range[yp][xp];
        if (g2_align.active && yp == g2_align.g2_yp && xp == g2_align.g2_xp) {
          eff_scale[yp][xp] = ir * g2_align.alpha;
          eff_bias[yp][xp] = g2_align.beta - bk * ir * g2_align.alpha;
        } else {
          eff_scale[yp][xp] = ir;
          eff_bias[yp][xp] = -bk * ir;
        }
      }
    }

    auto pack_ansel = [&](uint32_t tx, uint32_t ty, float* inPtr,
                          int64_t in_s1, int64_t in_s2, int64_t in_s3, std::string&) -> bool {
      float* ch0 = inPtr + 0 * in_s1;
      float* ch1 = inPtr + 1 * in_s1;
      float* ch2 = inPtr + 2 * in_s1;
      float* ch3 = inPtr + 3 * in_s1;
      float* ch4 = inPtr + 4 * in_s1;

      const bool x_contig = (!raw_info.is_xtrans && in_s3 == 1 &&
                             tx >= kHalo && uint64_t(tx - kHalo) + kTile <= raw_w);
      if (x_contig) {
        const uint32_t sx0 = tx - kHalo;
        const uint8_t xp0 = cfa.x_phase[sx0];
        const uint8_t xp1 = xp0 ^ 1u;
        const float32x4_t vzero = vdupq_n_f32(0.0f);
        const float32x4_t vone = vdupq_n_f32(1.0f);
        const float32x4_t vped = vdupq_n_f32(kPedestal);
        const float32x4_t vgain = vdupq_n_f32(sigma_gain_sq);
        const float32x4_t vfloor = vdupq_n_f32(sigma_floor_sq);

        for (uint32_t y = 0; y < kTile; ++y) {
          const uint32_t sy = cfa_clamp_coord(int64_t(ty) + int64_t(y) - int64_t(kHalo), raw_h, cfa.period);
          const uint8_t yp = cfa.y_phase[sy];
          const uint16_t* srow = raw_in + size_t(sy) * raw_w + sx0;
          const int64_t row_off = int64_t(y) * in_s2;
          float* d0 = ch0 + row_off;
          float* d1 = ch1 + row_off;
          float* d2 = ch2 + row_off;
          float* d3 = ch3 + row_off;
          float* d4 = ch4 + row_off;

          const float sc0 = eff_scale[yp][xp0], sc1 = eff_scale[yp][xp1];
          const float bs0 = eff_bias[yp][xp0], bs1 = eff_bias[yp][xp1];
          const uint8_t c0 = cfa.color[yp][xp0], c1 = cfa.color[yp][xp1];
          const float32x4_t vsc = {sc0, sc1, sc0, sc1};
          const float32x4_t vbs = {bs0, bs1, bs0, bs1};
          const float32x4_t vc1 = {c0 == 0u ? 1.0f : 0.0f, c1 == 0u ? 1.0f : 0.0f,
                                   c0 == 0u ? 1.0f : 0.0f, c1 == 0u ? 1.0f : 0.0f};
          const float32x4_t vc2 = {c0 == 1u ? 1.0f : 0.0f, c1 == 1u ? 1.0f : 0.0f,
                                   c0 == 1u ? 1.0f : 0.0f, c1 == 1u ? 1.0f : 0.0f};
          const float32x4_t vc3 = {c0 == 2u ? 1.0f : 0.0f, c1 == 2u ? 1.0f : 0.0f,
                                   c0 == 2u ? 1.0f : 0.0f, c1 == 2u ? 1.0f : 0.0f};

          for (uint32_t x = 0; x < kTile; x += 4u) {
            const uint16x4_t u16 = vld1_u16(srow + x);
            const float32x4_t fv = vcvtq_f32_u32(vmovl_u16(u16));
            const float32x4_t orig = vfmaq_f32(vbs, fv, vsc);
            const float32x4_t norm_sig = vminq_f32(vmaxq_f32(orig, vzero), vone);
            const float32x4_t norm_in = vminq_f32(vmaxq_f32(vaddq_f32(orig, vped), vzero), vone);
            const float32x4_t noise = vsqrtq_f32(vfmaq_f32(vfloor, norm_sig, vgain));
            vst1q_f32(d0 + x, norm_in);
            vst1q_f32(d1 + x, vc1);
            vst1q_f32(d2 + x, vc2);
            vst1q_f32(d3 + x, vc3);
            vst1q_f32(d4 + x, noise);
          }
        }
        return true;
      }

      uint32_t sx_lut[kTile];
      uint8_t xp_lut[kTile];
      for (uint32_t x = 0; x < kTile; ++x) {
        const uint32_t sx = cfa_clamp_coord(int64_t(tx) + int64_t(x) - int64_t(kHalo), raw_w, cfa.period);
        sx_lut[x] = sx;
        xp_lut[x] = cfa.x_phase[sx];
      }
      for (uint32_t y = 0; y < kTile; ++y) {
        const uint32_t sy = cfa_clamp_coord(int64_t(ty) + int64_t(y) - int64_t(kHalo), raw_h, cfa.period);
        const uint8_t yp = cfa.y_phase[sy];
        const uint16_t* srow = raw_in + size_t(sy) * raw_w;
        const int64_t row_off = int64_t(y) * in_s2;
        for (uint32_t x = 0; x < kTile; ++x) {
          const uint32_t sx = sx_lut[x];
          const uint8_t xp = xp_lut[x];
          const float orig_norm = float(srow[sx]) * eff_scale[yp][xp] + eff_bias[yp][xp];
          const float norm_sig = std::clamp(orig_norm, 0.0f, 1.0f);
          const float norm_in = std::clamp(orig_norm + kPedestal, 0.0f, 1.0f);
          const uint8_t col = cfa.color[yp][xp];
          const int64_t off = row_off + int64_t(x) * in_s3;
          ch0[off] = norm_in;
          ch1[off] = (col == 0u) ? 1.0f : 0.0f;
          ch2[off] = (col == 1u) ? 1.0f : 0.0f;
          ch3[off] = (col == 2u) ? 1.0f : 0.0f;
          ch4[off] = std::sqrt(norm_sig * sigma_gain_sq + sigma_floor_sq);
        }
      }
      return true;
    };

    const TiledCoremlConfig cfg{
        "ansel_raw_denoise", @"mosaic_in", @"mosaic_out", raw_w, raw_h, 5u, 1u, kTile, kHalo, 1u};
    std::vector<float> acc, wsum;
    if (!run_tiled_coreml_inference(model, cfg, pack_ansel, acc, wsum, err)) return false;

    const float eff_blend = bl * (0.12f + 0.88f * low_iso);
    apply_tone_banded_dc_anchor(
        raw_in, acc, wsum, raw_out, raw_w, raw_h, raw_info, cfa, eff_blend, eff_str,
        noise_k, cfa.period, kPedestal, g2_align);

    out_ms = now_ms() - t0;
    return true;
  }
}

bool NeuralDenoiseSrEngine::run_scunet_rgb_denoise_f4(const float* rgba_in,
                                                      float* rgba_out,
                                                      uint32_t width,
                                                      uint32_t height,
                                                      const AiRgbDenoiseParams& params,
                                                      std::string& out_backend,
                                                      double& out_ms,
                                                      std::string& err,
                                                      const std::string& models_dir_override,
                                                      float iso) {
  const double t0 = now_ms();
  out_backend = "coreml_scunet_rgb_gpu";
  if (!rgba_in || !rgba_out || width == 0u || height == 0u) {
    err = "Invalid RGBA buffer dimensions for ai_denoise";
    return false;
  }

  const float str = std::clamp(params.strength, 0.0f, 1.0f);
  const float cstr = std::clamp(params.chroma_strength, 0.0f, 1.0f);
  const float det = std::clamp(params.detail_recovery, 0.0f, 1.0f);
  if (str <= 1e-6f && cstr <= 1e-6f) {
    if (rgba_out != rgba_in) {
      std::memcpy(rgba_out, rgba_in, size_t(width) * height * 4u * sizeof(float));
    }
    out_ms = now_ms() - t0;
    return true;
  }

  CoreMlProcessLock coreml_lock;
  MLModel* model = impl_->get_or_load_model("scunet_rgb_denoise", "ai_denoise", models_dir_override, err);
  if (!model) return false;

  @autoreleasepool {
    constexpr uint32_t kTile = 256u;
    constexpr uint32_t kHalo = 32u;
    auto pack_scunet = [&](uint32_t tx, uint32_t ty, float* inPtr,
                           int64_t in_s1, int64_t in_s2, int64_t in_s3, std::string& perr) -> bool {
      return pack_rgb_srgb_tile(rgba_in, width, height, tx, ty, kTile, kHalo, "ai_denoise",
                                inPtr, in_s1, in_s2, in_s3, perr);
    };
    const TiledCoremlConfig cfg{
        "scunet_rgb_denoise", @"image", @"denoised", width, height, 3u, 3u, kTile, kHalo, 1u};
    std::vector<float> acc, wsum;
    if (!run_tiled_coreml_inference(model, cfg, pack_scunet, acc, wsum, err)) return false;

    const size_t total_px = size_t(width) * height;
    // Rec.2020 luminance weights for clean opponent luma/chroma blend.
    constexpr float kYr = 0.2627f;
    constexpr float kYg = 0.6780f;
    constexpr float kYb = 0.0593f;

    // 1. EXIF ISO gating for RAW sources (iso > 0): base ISO 100 stays near-identity,
    //    while processed RGB inputs (iso == 0) and high-ISO RAWs (>= 400) run full strength.
    const float iso_gate = (iso > 0.0f) ? (0.04f + 0.96f * smoothstep_f(100.0f, 400.0f, iso)) : 1.0f;

    // 2. Clean-frame noise floor estimate (Immerkaer 3x3 Laplacian 25th-percentile MAD
    //    on perceptual luma) so noiseless high-ISO synthetic/studio frames don't get
    //    over-smoothed while genuinely noisy frames receive full neural denoising.
    float noise_gate = 1.0f;
    if (width >= 16u && height >= 16u) {
      std::vector<float> lap_samples;
      const uint32_t step = std::max(2u, std::min(width, height) / 64u);
      lap_samples.reserve(((height - 2u) / step + 1u) * ((width - 2u) / step + 1u));
      auto y_perc_at = [&](uint32_t x, uint32_t y) -> float {
        const size_t si = (size_t(y) * width + x) * 4u;
        const float yv = kYr * rgba_in[si + 0] + kYg * rgba_in[si + 1] + kYb * rgba_in[si + 2];
        return srgb_oetf(yv);
      };
      for (uint32_t y = 1; y + 1 < height; y += step) {
        for (uint32_t x = 1; x + 1 < width; x += step) {
          const float c = y_perc_at(x, y);
          const float lap = 4.0f * c
              - 2.0f * (y_perc_at(x - 1, y) + y_perc_at(x + 1, y) + y_perc_at(x, y - 1) + y_perc_at(x, y + 1))
              + (y_perc_at(x - 1, y - 1) + y_perc_at(x + 1, y - 1) + y_perc_at(x - 1, y + 1) + y_perc_at(x + 1, y + 1));
          lap_samples.push_back(std::fabs(lap) / 6.0f);
        }
      }
      if (lap_samples.size() >= 64u) {
        const size_t idx25 = lap_samples.size() / 4u;
        std::nth_element(lap_samples.begin(), lap_samples.begin() + idx25, lap_samples.end());
        const float sigma_p25 = lap_samples[idx25];
        noise_gate = 0.25f + 0.75f * smoothstep_f(0.0015f, 0.0065f, sigma_p25);
      }
    }

    const float alpha_y = str * (1.0f - 0.35f * det) * iso_gate * noise_gate;
    const float base_alpha_c = (cstr > 1e-6f) ? std::clamp(std::max(str, cstr), 0.0f, 1.0f) : 0.0f;
    const float alpha_c = base_alpha_c * (1.0f - 0.25f * det) * iso_gate;

    // 3. Cancel Jensen/network perceptual luma median bias (p50(y_den) - p50(y_orig))
    //    so high-ISO denoising never shifts frame tonality while preserving HDR > 1.0.
    std::vector<float> y_orig_samples;
    std::vector<float> y_den_samples;
    const size_t sample_stride = std::max<size_t>(1u, total_px / 16384u);
    y_orig_samples.reserve(total_px / sample_stride + 1u);
    y_den_samples.reserve(total_px / sample_stride + 1u);
    for (size_t gi = 0; gi < total_px; gi += sample_stride) {
      const size_t si = gi * 4u;
      const float w = wsum[gi];
      if (w <= 1e-6f) continue;
      const float or0 = rgba_in[si + 0], og0 = rgba_in[si + 1], ob0 = rgba_in[si + 2];
      const float y_orig = kYr * or0 + kYg * og0 + kYb * ob0;
      const float dr = srgb_eotf(acc[gi * 3u + 0] / w) + ((or0 > 1.0f) ? (or0 - 1.0f) : 0.0f) + ((or0 < 0.0f) ? or0 : 0.0f);
      const float dg = srgb_eotf(acc[gi * 3u + 1] / w) + ((og0 > 1.0f) ? (og0 - 1.0f) : 0.0f) + ((og0 < 0.0f) ? og0 : 0.0f);
      const float db = srgb_eotf(acc[gi * 3u + 2] / w) + ((ob0 > 1.0f) ? (ob0 - 1.0f) : 0.0f) + ((ob0 < 0.0f) ? ob0 : 0.0f);
      const float y_den = kYr * dr + kYg * dg + kYb * db;
      y_orig_samples.push_back(srgb_oetf(y_orig));
      y_den_samples.push_back(srgb_oetf(y_den));
    }
    float med_dy_perc = 0.0f;
    if (y_orig_samples.size() >= 64u) {
      const size_t mid = y_orig_samples.size() / 2u;
      std::nth_element(y_orig_samples.begin(), y_orig_samples.begin() + mid, y_orig_samples.end());
      std::nth_element(y_den_samples.begin(), y_den_samples.begin() + mid, y_den_samples.end());
      med_dy_perc = std::clamp(y_den_samples[mid] - y_orig_samples[mid], -0.05f, 0.05f);
    }

    const float* acc_ptr = acc.data();
    const float* wsum_ptr = wsum.data();
    parallel_for_size(total_px, 262144u, [&](size_t i0, size_t i1) {
      for (size_t gi = i0; gi < i1; ++gi) {
        const size_t si = gi * 4u;
        const float w = wsum_ptr[gi];
        float den[3];
        for (int c = 0; c < 3; ++c) {
          const float orig_v = rgba_in[si + c];
          const float hdr_excess = (orig_v > 1.0f) ? (orig_v - 1.0f) : 0.0f;
          const float neg_excess = (orig_v < 0.0f) ? orig_v : 0.0f;
          const float perc = (w > 1e-6f) ? (acc_ptr[gi * 3u + c] / w) : srgb_oetf(orig_v);
          den[c] = srgb_eotf(perc) + hdr_excess + neg_excess;
        }
        const float or0 = rgba_in[si + 0], og0 = rgba_in[si + 1], ob0 = rgba_in[si + 2];
        const float y_orig = kYr * or0 + kYg * og0 + kYb * ob0;
        const float y_den_raw = kYr * den[0] + kYg * den[1] + kYb * den[2];
        const float y_den_hdr = (y_den_raw > 1.0f) ? (y_den_raw - 1.0f) : 0.0f;
        const float y_den_neg = (y_den_raw < 0.0f) ? y_den_raw : 0.0f;
        const float y_den = (y_den_raw > 0.0f)
            ? (srgb_eotf(std::clamp(srgb_oetf(y_den_raw) - med_dy_perc, 0.0f, 1.0f)) + y_den_hdr)
            : y_den_neg;
        const float y_out = y_orig + (y_den - y_orig) * alpha_y;
        const float cr_orig = or0 - y_orig, cg_orig = og0 - y_orig, cb_orig = ob0 - y_orig;
        const float cr_den = den[0] - y_den_raw, cg_den = den[1] - y_den_raw, cb_den = den[2] - y_den_raw;
        rgba_out[si + 0] = y_out + cr_orig + (cr_den - cr_orig) * alpha_c;
        rgba_out[si + 1] = y_out + cg_orig + (cg_den - cg_orig) * alpha_c;
        rgba_out[si + 2] = y_out + cb_orig + (cb_den - cb_orig) * alpha_c;
        rgba_out[si + 3] = rgba_in[si + 3];
      }
    });

    out_ms = now_ms() - t0;
    return true;
  }
}

bool NeuralDenoiseSrEngine::run_realplksr_upscale_f4(const float* rgba_in,
                                                     float* rgba_out,
                                                     uint32_t width,
                                                     uint32_t height,
                                                     const AiUpscaleParams& params,
                                                     std::string& out_backend,
                                                     double& out_ms,
                                                     std::string& err,
                                                     const std::string& models_dir_override,
                                                     uint32_t out_w_override,
                                                     uint32_t out_h_override) {
  const double t0 = now_ms();
  if (!rgba_in || !rgba_out || width == 0u || height == 0u) {
    err = "Invalid RGBA buffer dimensions for ai_upscale";
    return false;
  }
  const uint32_t scale = params.scale;
  if (scale != 2u && scale != 4u) {
    err = "Unsupported ai_upscale scale " + std::to_string(scale) + " (must be 2 or 4)";
    return false;
  }
  const std::string model_id = (scale == 2u) ? "realplksr_2x" : "realplksr_4x";
  out_backend = (scale == 2u) ? "coreml_realplksr_2x_gpu" : "coreml_realplksr_4x_gpu";

  CoreMlProcessLock coreml_lock;
  MLModel* model = impl_->get_or_load_model(model_id, "ai_upscale", models_dir_override, err);
  if (!model) return false;

  @autoreleasepool {
    constexpr uint32_t kInTile = 512u;
    constexpr uint32_t kInHalo = 32u;
    auto pack_sr = [&](uint32_t tx, uint32_t ty, float* inPtr,
                       int64_t in_s1, int64_t in_s2, int64_t in_s3, std::string& perr) -> bool {
      return pack_rgb_srgb_tile(rgba_in, width, height, tx, ty, kInTile, kInHalo, "ai_upscale",
                                inPtr, in_s1, in_s2, in_s3, perr);
    };
    const TiledCoremlConfig cfg{
        model_id, @"input", @"output", width, height, 3u, 3u, kInTile, kInHalo, scale};
    std::vector<float> acc, wsum;
    if (!run_tiled_coreml_inference(model, cfg, pack_sr, acc, wsum, err)) return false;

    const uint32_t sr_w = width * scale;
    const uint32_t sr_h = height * scale;
    const uint32_t out_w = (out_w_override > 0u) ? out_w_override : sr_w;
    const uint32_t out_h = (out_h_override > 0u) ? out_h_override : sr_h;
    const bool exact_sr_grid = (out_w == sr_w && out_h == sr_h);
    const size_t out_px = size_t(out_w) * out_h;

    // Reconstruct scene-linear Rec.2020 with:
    //  1) Anti-ringing Catmull-Rom HDR (>1.0) & negative gamut (<0.0) excess,
    //  2) Perceptual luma-only super-resolution: RealPLKSR perceptual luma + smooth
    //     anti-ringing Catmull-Rom perceptual chroma (prevents chroma maze/fringing),
    //  3) Exact frame perceptual luma median bias cancellation (zero tonal shift).
    constexpr float kYr = 0.2627f, kYg = 0.6780f, kYb = 0.0593f;
    const uint32_t dy_step = std::max(1u, uint32_t(std::sqrt(double(out_px) / 16384.0)));
    const uint32_t ny_samp = (out_h + dy_step - 1u) / dy_step;
    const uint32_t nx_samp = (out_w + dy_step - 1u) / dy_step;
    std::vector<float> y_sr_samples(size_t(ny_samp) * nx_samp);
    std::vector<float> y_bc_samples(size_t(ny_samp) * nx_samp);

    // Precompute x Catmull-Rom coordinates & weights once outside the row loop.
    std::vector<int64_t> ix0_lut(out_w), irx0_lut(exact_sr_grid ? 0u : out_w);
    std::vector<std::array<float, 4>> wx_lut(out_w), wrx_lut(exact_sr_grid ? 0u : out_w);
    for (uint32_t ox = 0; ox < out_w; ++ox) {
      const float sx_f = exact_sr_grid
                             ? ((float(ox) + 0.5f) / float(scale) - 0.5f)
                             : float((double(ox) + 0.5) * double(width) / double(out_w) - 0.5);
      ix0_lut[ox] = int64_t(std::floor(sx_f));
      catmull_rom_weights(sx_f - float(ix0_lut[ox]), wx_lut[ox].data());
      if (!exact_sr_grid) {
        const float rx_f = float((double(ox) + 0.5) * double(sr_w) / double(out_w) - 0.5);
        irx0_lut[ox] = int64_t(std::floor(rx_f));
        catmull_rom_weights(rx_f - float(irx0_lut[ox]), wrx_lut[ox].data());
      }
    }

    const float* acc_ptr = acc.data();
    const float* wsum_ptr = wsum.data();
    const int64_t* ix0_ptr = ix0_lut.data();
    const std::array<float, 4>* wx_ptr = wx_lut.data();
    const int64_t* irx0_ptr = irx0_lut.data();
    const std::array<float, 4>* wrx_ptr = wrx_lut.data();
    float* y_sr_ptr = y_sr_samples.data();
    float* y_bc_ptr = y_bc_samples.data();

    parallel_for_size(out_h, (out_px >= 262144u) ? 16u : (out_h + 1u), [&](size_t oy0, size_t oy1) {
      for (uint32_t oy = uint32_t(oy0); oy < uint32_t(oy1); ++oy) {
        const float sy_f = exact_sr_grid
                               ? ((float(oy) + 0.5f) / float(scale) - 0.5f)
                               : float((double(oy) + 0.5) * double(height) / double(out_h) - 0.5);
        const int64_t iy0 = int64_t(std::floor(sy_f));
        float wy[4];
        catmull_rom_weights(sy_f - float(iy0), wy);

        const float ry_f = exact_sr_grid ? float(oy) : float((double(oy) + 0.5) * double(sr_h) / double(out_h) - 0.5);
        const int64_t iry0 = int64_t(std::floor(ry_f));
        float wry[4];
        if (!exact_sr_grid) catmull_rom_weights(ry_f - float(iry0), wry);

        const bool sample_y = ((oy % dy_step) == 0u);
        const size_t sy_samp_row = size_t(oy / dy_step) * nx_samp;
        for (uint32_t ox = 0; ox < out_w; ++ox) {
          const int64_t ix0 = ix0_ptr[ox];
          const float* wx = wx_ptr[ox].data();

          float base_p[3] = {}, base_p_min[3] = {1e9f, 1e9f, 1e9f}, base_p_max[3] = {-1e9f, -1e9f, -1e9f};
          float hdr_ex[3] = {}, hdr_min[3] = {1e9f, 1e9f, 1e9f}, hdr_max[3] = {-1e9f, -1e9f, -1e9f};
          float neg_ex[3] = {}, alpha_acc = 0.0f;
          for (int dy = 0; dy < 4; ++dy) {
            const uint32_t sy = clamp_coord(iy0 + dy - 1, height);
            for (int dx = 0; dx < 4; ++dx) {
              const uint32_t sx = clamp_coord(ix0 + dx - 1, width);
              const float wt = wy[dy] * wx[dx];
              const size_t si = (size_t(sy) * width + sx) * 4u;
              for (int c = 0; c < 3; ++c) {
                const float v = rgba_in[si + c], vp = srgb_oetf(v);
                const float he = (v > 1.0f) ? (v - 1.0f) : 0.0f, ne = (v < 0.0f) ? v : 0.0f;
                base_p[c] += vp * wt; hdr_ex[c] += he * wt; neg_ex[c] += ne * wt;
                if (dy >= 1 && dy <= 2 && dx >= 1 && dx <= 2) {
                  base_p_min[c] = std::min(base_p_min[c], vp); base_p_max[c] = std::max(base_p_max[c], vp);
                  hdr_min[c] = std::min(hdr_min[c], he); hdr_max[c] = std::max(hdr_max[c], he);
                }
              }
              alpha_acc += rgba_in[si + 3] * wt;
            }
          }

          const size_t gi = size_t(oy) * out_w + ox, di = gi * 4u;
          float sr_p[3] = {}, bc_p[3], ex[3];
          if (exact_sr_grid) {
            const float w = wsum_ptr[gi];
            for (int c = 0; c < 3; ++c) sr_p[c] = (w > 1e-6f) ? std::clamp(acc_ptr[gi * 3u + c] / w, 0.0f, 1.0f) : 0.0f;
          } else {
            // Anti-ringing Catmull-Rom resample when viewport scaling rounds an odd dimension (e.g. 3598 -> 3599).
            const int64_t irx0 = irx0_ptr[ox];
            const float* wrx = wrx_ptr[ox].data();
            float sr_min[3] = {1e9f, 1e9f, 1e9f}, sr_max[3] = {-1e9f, -1e9f, -1e9f};
            for (int dy = 0; dy < 4; ++dy) {
              const uint32_t sy = clamp_coord(iry0 + dy - 1, sr_h);
              for (int dx = 0; dx < 4; ++dx) {
                const uint32_t sx = clamp_coord(irx0 + dx - 1, sr_w);
                const size_t sri = size_t(sy) * sr_w + sx;
                const float wt = wry[dy] * wrx[dx], rw = wsum_ptr[sri];
                for (int c = 0; c < 3; ++c) {
                  const float sv = (rw > 1e-6f) ? std::clamp(acc_ptr[sri * 3u + c] / rw, 0.0f, 1.0f) : 0.0f;
                  sr_p[c] += sv * wt;
                  if (dy >= 1 && dy <= 2 && dx >= 1 && dx <= 2) {
                    sr_min[c] = std::min(sr_min[c], sv); sr_max[c] = std::max(sr_max[c], sv);
                  }
                }
              }
            }
            for (int c = 0; c < 3; ++c) sr_p[c] = std::clamp(sr_p[c], sr_min[c], sr_max[c]);
          }
          for (int c = 0; c < 3; ++c) {
            bc_p[c] = std::clamp(base_p[c], base_p_min[c], base_p_max[c]);
            ex[c] = std::clamp(hdr_ex[c], hdr_min[c], hdr_max[c]) + std::min(neg_ex[c], 0.0f);
          }

          const float y_sr_p = kYr * sr_p[0] + kYg * sr_p[1] + kYb * sr_p[2];
          const float y_bc_p = kYr * bc_p[0] + kYg * bc_p[1] + kYb * bc_p[2];
          if (sample_y && (ox % dy_step) == 0u) {
            const size_t s_idx = sy_samp_row + (ox / dy_step);
            y_sr_ptr[s_idx] = y_sr_p;
            y_bc_ptr[s_idx] = y_bc_p;
          }

          // Perceptual luma-only SR: sharp RealPLKSR luma + smooth anti-ringing chroma.
          for (int c = 0; c < 3; ++c) {
            rgba_out[di + c] = srgb_eotf(std::clamp(y_sr_p + (bc_p[c] - y_bc_p), 0.0f, 1.0f)) + ex[c];
          }
          rgba_out[di + 3] = std::clamp(alpha_acc, 0.0f, 1.0f);
        }
      }
    });

    // Cancel any network perceptual median luma drift while preserving HDR > 1.0 headroom.
    if (y_sr_samples.size() >= 256u) {
      const size_t mid = y_sr_samples.size() / 2u;
      std::nth_element(y_sr_samples.begin(), y_sr_samples.begin() + mid, y_sr_samples.end());
      std::nth_element(y_bc_samples.begin(), y_bc_samples.begin() + mid, y_bc_samples.end());
      const float med_dy_perc = std::clamp(y_sr_samples[mid] - y_bc_samples[mid], -0.04f, 0.04f);
      if (std::fabs(med_dy_perc) > 1e-4f) {
        parallel_for_size(out_px, 262144u, [&](size_t i0, size_t i1) {
          for (size_t i = i0; i < i1; ++i) {
            const size_t di = i * 4u;
            const float y_cur = kYr * rgba_out[di + 0] + kYg * rgba_out[di + 1] + kYb * rgba_out[di + 2];
            if (y_cur <= 1e-5f || y_cur >= 1.0f) continue;
            const float dy_lin = srgb_eotf(std::clamp(srgb_oetf(y_cur) - med_dy_perc, 0.0f, 1.0f)) - y_cur;
            rgba_out[di + 0] += dy_lin; rgba_out[di + 1] += dy_lin; rgba_out[di + 2] += dy_lin;
          }
        });
      }
    }

    // Optional bounded luminance-only post-sharpening ONLY when explicitly requested (default 0.0).
    const float sharp = std::clamp(params.sharpness, 0.0f, 1.0f);
    if (sharp > 1e-6f && out_w >= 3u && out_h >= 3u) {
      std::vector<float> luma(out_px);
      for (size_t i = 0; i < out_px; ++i) {
        const size_t di = i * 4u;
        luma[i] = kYr * rgba_out[di + 0] + kYg * rgba_out[di + 1] + kYb * rgba_out[di + 2];
      }
      const float gain = 0.15f * sharp;
      for (uint32_t y = 1; y + 1 < out_h; ++y) {
        for (uint32_t x = 1; x + 1 < out_w; ++x) {
          const size_t i = size_t(y) * out_w + x;
          const float yc = luma[i];
          if (yc <= 1e-5f) continue;
          const float avg = 0.25f * (luma[i - 1] + luma[i + 1] + luma[i - out_w] + luma[i + out_w]);
          const float y_target = std::max(0.0f, yc + gain * (yc - avg));
          const float ratio = std::clamp(y_target / yc, 0.925f, 1.075f);
          const size_t di = i * 4u;
          rgba_out[di + 0] *= ratio;
          rgba_out[di + 1] *= ratio;
          rgba_out[di + 2] *= ratio;
        }
      }
    }

    out_ms = now_ms() - t0;
    return true;
  }
}

}  // namespace bt
