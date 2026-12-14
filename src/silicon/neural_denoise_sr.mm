#import "silicon/neural_denoise_sr.h"

#include "silicon/coreml_guard.h"
#include "silicon/model_manager.h"

#import <CoreML/CoreML.h>
#import <Foundation/Foundation.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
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

// Color channel at sensor coordinate (sx, sy) for Bayer or X-Trans: 0=R, 1=G, 2=B.
static inline int cfa_color_at(const RawImageInfo& info, uint32_t sx, uint32_t sy) {
  if (info.is_xtrans) {
    const uint8_t c = info.xtrans[sy % 6u][sx % 6u];
    return (c <= 2u) ? int(c) : 1;
  }
  const int ax = int(sx) - int(info.crop_left);
  const int ay = int(sy) - int(info.crop_top);
  const int bx = ax & 1;
  const int by = ay & 1;
  switch (info.cfa) {
    case CfaPattern::RGGB:
      if (by == 0 && bx == 0) return 0;
      if (by == 1 && bx == 1) return 2;
      return 1;
    case CfaPattern::BGGR:
      if (by == 0 && bx == 0) return 2;
      if (by == 1 && bx == 1) return 0;
      return 1;
    case CfaPattern::GRBG:
      if (by == 0 && bx == 1) return 0;
      if (by == 1 && bx == 0) return 2;
      return 1;
    case CfaPattern::GBRG:
      if (by == 0 && bx == 1) return 2;
      if (by == 1 && bx == 0) return 0;
      return 1;
  }
  return 1;
}

static inline float black_at(const RawImageInfo& info, uint32_t sx, uint32_t sy) {
  if (info.is_xtrans) {
    const int c = cfa_color_at(info, sx, sy);
    return info.black[std::clamp(c, 0, 2)];
  }
  const int bx = (int(sx) - int(info.crop_left)) & 1;
  const int by = (int(sy) - int(info.crop_top)) & 1;
  return info.black[by * 2 + bx];
}

static inline float srgb_oetf(float v) {
  v = std::clamp(v, 0.0f, 1.0f);
  return (v <= 0.0031308f) ? (12.92f * v) : (1.055f * std::pow(v, 1.0f / 2.4f) - 0.055f);
}

static inline float srgb_eotf(float v) {
  v = std::clamp(v, 0.0f, 1.0f);
  return (v <= 0.04045f) ? (v / 12.92f) : std::pow((v + 0.055f) / 1.055f, 2.4f);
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

// Fast O(N) separable (2*rad+1)x(2*rad+1) box filter with clamped borders.
static void box_blur_2d_f32(const float* src,
                            float* dst,
                            uint32_t w,
                            uint32_t h,
                            int rad) {
  if (!src || !dst || w == 0u || h == 0u || rad <= 0) return;
  const int iw = int(w);
  const int ih = int(h);
  // Horizontal pass -> dst using sliding window sum.
  for (int y = 0; y < ih; ++y) {
    const float* srow = src + size_t(y) * w;
    float* drow = dst + size_t(y) * w;
    double sum = 0.0;
    for (int dx = 0; dx <= rad; ++dx) {
      sum += double(srow[std::min(iw - 1, dx)]);
    }
    // Left padding repeats edge pixel 0 (`rad` times).
    sum += double(rad) * double(srow[0]);
    const float inv_span = 1.0f / float(2 * rad + 1);
    for (int x = 0; x < iw; ++x) {
      drow[x] = float(sum) * inv_span;
      const int x_add = std::min(iw - 1, x + rad + 1);
      const int x_sub = std::max(0, x - rad);
      sum += double(srow[x_add]) - double(srow[x_sub]);
    }
  }
  // Vertical pass in-place on dst using a single 1D column buffer.
  std::vector<float> col(h, 0.0f);
  const float inv_span = 1.0f / float(2 * rad + 1);
  for (int x = 0; x < iw; ++x) {
    for (int y = 0; y < ih; ++y) col[size_t(y)] = dst[size_t(y) * w + size_t(x)];
    double sum = double(rad) * double(col[0]);
    for (int dy = 0; dy <= rad; ++dy) {
      sum += double(col[size_t(std::min(ih - 1, dy))]);
    }
    for (int y = 0; y < ih; ++y) {
      dst[size_t(y) * w + size_t(x)] = float(sum) * inv_span;
      const int y_add = std::min(ih - 1, y + rad + 1);
      const int y_sub = std::max(0, y - rad);
      sum += double(col[size_t(y_add)]) - double(col[size_t(y_sub)]);
    }
  }
}

// Fast O(N) separable same-CFA-phase box filter so R, G1, G2, B guides never bleed across color channels.
static void phase_box_blur_2d_f32(const float* src,
                                  float* dst,
                                  uint32_t w,
                                  uint32_t h,
                                  const RawImageInfo& raw_info,
                                  int phase_rad) {
  if (!src || !dst || w == 0u || h == 0u || phase_rad <= 0) return;
  const int iw = int(w);
  const int ih = int(h);
  if (raw_info.is_xtrans) {
    const int rad = phase_rad * 2;
    for (int y = 0; y < ih; ++y) {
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
    return;
  }

  // Bayer 2x2: each (px, py) phase forms an independent grid with stride 2.
  std::vector<float> tmp(size_t(w) * h, 0.0f);
  for (int y = 0; y < ih; ++y) {
    const float* srow = src + size_t(y) * w;
    float* trow = tmp.data() + size_t(y) * w;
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
  for (int x = 0; x < iw; ++x) {
    for (int py = 0; py < 2; ++py) {
      if (py >= ih) continue;
      const int ny = (ih - 1 - py) / 2 + 1;
      const int r = std::min(phase_rad, std::max(0, ny - 1));
      double sum = 0.0;
      int cnt = 0;
      for (int k = 0; k <= r; ++k) {
        sum += double(tmp[size_t(py + k * 2) * w + size_t(x)]);
        ++cnt;
      }
      for (int k = 0; k < ny; ++k) {
        dst[size_t(py + k * 2) * w + size_t(x)] = float(sum / double(std::max(cnt, 1)));
        const int k_add = k + r + 1;
        const int k_rem = k - r;
        if (k_add < ny) { sum += double(tmp[size_t(py + k_add * 2) * w + size_t(x)]); ++cnt; }
        if (k_rem >= 0) { sum -= double(tmp[size_t(py + k_rem * 2) * w + size_t(x)]); --cnt; }
      }
    }
  }
}

// Estimates scale-invariant Poisson+Gaussian raw noise parameter `k_noise` where
// sigma(norm) ≈ k_noise * sqrt(max(norm, 0) + 0.005), via 25th-percentile
// same-CFA-phase 3x3 Immerkaer Laplacian MAD (immune to CFA color edges).
static float estimate_raw_noise_k(const uint16_t* raw_in,
                                  uint32_t raw_w,
                                  uint32_t raw_h,
                                  const RawImageInfo& raw_info,
                                  float white,
                                  int64_t cfa_period) {
  const uint32_t nb = uint32_t(cfa_period);
  if (raw_w <= 2u * nb + 2u || raw_h <= 2u * nb + 2u) return 0.0f;
  const uint32_t step_x = std::max(nb, ((raw_w - 2u * nb) / 96u / nb) * nb);
  const uint32_t step_y = std::max(nb, ((raw_h - 2u * nb) / 96u / nb) * nb);
  std::vector<float> norm_laps;
  norm_laps.reserve(96u * 96u);
  auto at_norm = [&](uint32_t sx, uint32_t sy) -> float {
    const float bk = black_at(raw_info, sx, sy);
    const float range = std::max(1.0f, white - bk);
    return (float(raw_in[size_t(sy) * raw_w + sx]) - bk) / range;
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
                                        float white,
                                        float blend,
                                        float eff_str,
                                        float noise_k,
                                        int64_t cfa_period,
                                        float pedestal) {
  const size_t total_px = size_t(raw_w) * raw_h;
  std::vector<float> orig_buf(total_px);
  for (uint32_t sy = 0; sy < raw_h; ++sy) {
    for (uint32_t sx = 0; sx < raw_w; ++sx) {
      const size_t gi = size_t(sy) * raw_w + sx;
      const float bk = black_at(raw_info, sx, sy);
      const float range = std::max(1.0f, white - bk);
      const float orig_norm = (float(raw_in[gi]) - bk) / range;
      orig_buf[gi] = orig_norm;
      if (wsum[gi] > 1e-6f) {
        acc[gi] = (acc[gi] / wsum[gi]) - pedestal;
      } else {
        acc[gi] = orig_norm;
      }
    }
  }
  // Same-CFA-phase spatial guide in `wsum` (5x5 same-phase taps = 9x9 Bayer footprint)
  // prevents bright R from shifting dark B into the wrong tone band in warm lighting.
  phase_box_blur_2d_f32(acc.data(), wsum.data(), raw_w, raw_h, raw_info, 2);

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

  auto phase_of = [&](uint32_t sx, uint32_t sy) -> int {
    if (raw_info.is_xtrans) return std::clamp(cfa_color_at(raw_info, sx, sy), 0, 2);
    const int bx = (int(sx) - int(raw_info.crop_left)) & 1;
    const int by = (int(sy) - int(raw_info.crop_top)) & 1;
    return (by << 1) | bx;
  };
  auto band_of = [&](float v) -> int {
    for (int b = 0; b < kBands - 1; ++b) {
      if (v < kBandEdges[b]) return b;
    }
    return kBands - 1;
  };

  const float hl_start = 1.0f - pedestal - 0.05f;
  const uint32_t nb_step = uint32_t(cfa_period);
  auto run_dc_pass = [&](bool flat_only, double prior_count, float win_sig_mult) {
    std::fill(cell_sum.begin(), cell_sum.end(), 0.0);
    std::fill(cell_cnt.begin(), cell_cnt.end(), 0.0);
    for (int bd = 0; bd < kBands; ++bd) {
      for (int ph = 0; ph < 4; ++ph) {
        global_sum[bd][ph] = 0.0;
        global_cnt[bd][ph] = 0.0;
      }
    }

    const float* span_src = flat_only ? acc.data() : wsum.data();
    for (uint32_t sy = 0; sy < raw_h; ++sy) {
      const uint32_t gy = std::min(gh - 1u, sy / kCell);
      const uint32_t sy_u = (sy >= nb_step) ? (sy - nb_step) : sy;
      const uint32_t sy_d = (sy + nb_step < raw_h) ? (sy + nb_step) : sy;
      for (uint32_t sx = 0; sx < raw_w; ++sx) {
        const size_t gi = size_t(sy) * raw_w + sx;
        const float orig_norm = orig_buf[gi];
        if (orig_norm >= hl_start) continue;
        const float den_raw = acc[gi];
        const float guide_v = wsum[gi];
        if (den_raw >= hl_start || guide_v >= hl_start) continue;

        const uint32_t sx_l = (sx >= nb_step) ? (sx - nb_step) : sx;
        const uint32_t sx_r = (sx + nb_step < raw_w) ? (sx + nb_step) : sx;
        const float s0 = span_src[gi];
        const float d_l = span_src[size_t(sy) * raw_w + sx_l];
        const float d_r = span_src[size_t(sy) * raw_w + sx_r];
        const float d_u = span_src[size_t(sy_u) * raw_w + sx];
        const float d_d = span_src[size_t(sy_d) * raw_w + sx];
        const float d_span = std::max({s0, d_l, d_r, d_u, d_d}) - std::min({s0, d_l, d_r, d_u, d_d});
        const float local_tol = flat_only
            ? (0.012f + 0.14f * std::max(guide_v, 0.0f))
            : (0.025f + 0.20f * std::max(guide_v, 0.0f));
        if (d_span <= local_tol) {
          const int ph = phase_of(sx, sy);
          const int bd = band_of(guide_v);
          const uint32_t gx = std::min(gw - 1u, sx / kCell);
          const size_t ci = (size_t(gy) * gw + gx) * kStride + size_t(bd) * 4u + size_t(ph);
          float d_val = den_raw - orig_norm;
          if (win_sig_mult > 0.0f) {
            const float sig_est = std::max(noise_k, 1e-4f) * std::sqrt(std::max(guide_v, 0.0f) + 0.005f);
            const float lim = win_sig_mult * sig_est;
            d_val = std::clamp(d_val, -lim, lim);
          }
          const double d = double(d_val);
          cell_sum[ci] += d;
          cell_cnt[ci] += 1.0;
          global_sum[bd][ph] += d;
          global_cnt[bd][ph] += 1.0;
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
          if (bd - dist >= 0 && global_cnt[bd - dist][ph] > 0.0) {
            global_bias[bd][ph] = global_bias[bd - dist][ph];
            break;
          }
          if (bd + dist < kBands && global_cnt[bd + dist][ph] > 0.0) {
            global_bias[bd][ph] = global_bias[bd + dist][ph];
            break;
          }
        }
      }
    }

    std::vector<float> bias_grid(gsz * kStride, 0.0f);
    for (uint32_t gy = 0; gy < gh; ++gy) {
      for (uint32_t gx = 0; gx < gw; ++gx) {
        const size_t dst_cell = (size_t(gy) * gw + gx) * kStride;
        for (int bd = 0; bd < kBands; ++bd) {
          for (int ph = 0; ph < 4; ++ph) {
            double s = prior_count * double(global_bias[bd][ph]);
            double w = prior_count;
            for (int dy = -1; dy <= 1; ++dy) {
              const uint32_t ny = clamp_coord(int64_t(gy) + dy, gh);
              for (int dx = -1; dx <= 1; ++dx) {
                const uint32_t nx = clamp_coord(int64_t(gx) + dx, gw);
                const size_t ci = (size_t(ny) * gw + nx) * kStride + size_t(bd) * 4u + size_t(ph);
                const double c = cell_cnt[ci];
                if (c > 0.0) {
                  const double kw = (dx == 0 && dy == 0) ? 4.0 : ((dx == 0 || dy == 0) ? 2.0 : 1.0);
                  s += cell_sum[ci] * kw;
                  w += c * kw;
                }
              }
            }
            bias_grid[dst_cell + size_t(bd) * 4u + size_t(ph)] =
                std::clamp(float(s / w), -0.04f, 0.04f);
          }
        }
      }
    }

    auto interp_cell_bias = [&](uint32_t cx, uint32_t cy, int bd0, int bd1, float bt, int ph) -> float {
      const size_t base = (size_t(cy) * gw + cx) * kStride + size_t(ph);
      const float v0 = bias_grid[base + size_t(bd0) * 4u];
      const float v1 = bias_grid[base + size_t(bd1) * 4u];
      return v0 + (v1 - v0) * bt;
    };

    for (uint32_t sy = 0; sy < raw_h; ++sy) {
      const float fy_g = (float(sy) + 0.5f) / float(kCell) - 0.5f;
      const int64_t gy0 = int64_t(std::floor(fy_g));
      const float ty_f = std::clamp(fy_g - float(gy0), 0.0f, 1.0f);
      const uint32_t y0 = clamp_coord(gy0, gh);
      const uint32_t y1 = clamp_coord(gy0 + 1, gh);
      for (uint32_t sx = 0; sx < raw_w; ++sx) {
        const size_t gi = size_t(sy) * raw_w + sx;
        const int ph = phase_of(sx, sy);
        const float guide_v = wsum[gi];
        int bd0 = 0, bd1 = 0;
        float bt = 0.0f;
        if (guide_v <= kBandKnots[0]) {
          bd0 = bd1 = 0;
        } else if (guide_v >= kBandKnots[kBands - 1]) {
          bd0 = bd1 = kBands - 1;
        } else {
          for (int b = 0; b < kBands - 1; ++b) {
            if (guide_v <= kBandKnots[b + 1]) {
              bd0 = b;
              bd1 = b + 1;
              bt = (guide_v - kBandKnots[b]) / (kBandKnots[b + 1] - kBandKnots[b]);
              break;
            }
          }
        }

        const float fx_g = (float(sx) + 0.5f) / float(kCell) - 0.5f;
        const int64_t gx0 = int64_t(std::floor(fx_g));
        const float tx_f = std::clamp(fx_g - float(gx0), 0.0f, 1.0f);
        const uint32_t x0 = clamp_coord(gx0, gw);
        const uint32_t x1 = clamp_coord(gx0 + 1, gw);
        const float b00 = interp_cell_bias(x0, y0, bd0, bd1, bt, ph);
        const float b10 = interp_cell_bias(x1, y0, bd0, bd1, bt, ph);
        const float b01 = interp_cell_bias(x0, y1, bd0, bd1, bt, ph);
        const float b11 = interp_cell_bias(x1, y1, bd0, bd1, bt, ph);
        const float local_dc = (b00 * (1.0f - tx_f) + b10 * tx_f) * (1.0f - ty_f) +
                               (b01 * (1.0f - tx_f) + b11 * tx_f) * ty_f;
        acc[gi] = acc[gi] - local_dc;
      }
    }
  };

  // Pass 1: anchor Ansel's initial per-phase DC bias on flat regions before detail analysis.
  run_dc_pass(true, 32.0, 0.0f);

  // 3x3 same-CFA-phase binomial [1,2,1]x[1,2,1]/16 smoothing of raw input
  // (7.1x uncorrelated noise variance reduction; used directly on X-Trans and for per-band noise).
  std::vector<float> orig_smooth(total_px);
  for (uint32_t sy = 0; sy < raw_h; ++sy) {
    const uint32_t sy_u = (sy >= nb_step) ? (sy - nb_step) : sy;
    const uint32_t sy_d = (sy + nb_step < raw_h) ? (sy + nb_step) : sy;
    for (uint32_t sx = 0; sx < raw_w; ++sx) {
      const uint32_t sx_l = (sx >= nb_step) ? (sx - nb_step) : sx;
      const uint32_t sx_r = (sx + nb_step < raw_w) ? (sx + nb_step) : sx;
      const float c  = orig_buf[size_t(sy) * raw_w + sx];
      const float l  = orig_buf[size_t(sy) * raw_w + sx_l];
      const float r  = orig_buf[size_t(sy) * raw_w + sx_r];
      const float u  = orig_buf[size_t(sy_u) * raw_w + sx];
      const float d  = orig_buf[size_t(sy_d) * raw_w + sx];
      const float ul = orig_buf[size_t(sy_u) * raw_w + sx_l];
      const float ur = orig_buf[size_t(sy_u) * raw_w + sx_r];
      const float dl = orig_buf[size_t(sy_d) * raw_w + sx_l];
      const float dr = orig_buf[size_t(sy_d) * raw_w + sx_r];
      orig_smooth[size_t(sy) * raw_w + sx] =
          (4.0f * c + 2.0f * (l + r + u + d) + (ul + ur + dl + dr)) * (1.0f / 16.0f);
    }
  }

  // Empirical per-tone-band noise std measured directly from |orig - orig_smooth|.
  std::vector<float> band_res[kBands];
  const uint32_t est_step = std::max(nb_step, ((std::min(raw_w, raw_h) / 128u) / nb_step) * nb_step);
  for (uint32_t sy = 0; sy < raw_h; sy += est_step) {
    for (uint32_t sx = 0; sx < raw_w; sx += est_step) {
      const size_t gi = size_t(sy) * raw_w + sx;
      const float g = wsum[gi];
      if (g < -0.02f || g >= hl_start) continue;
      const int bd = band_of(g);
      if (band_res[bd].size() < 8192u) {
        band_res[bd].push_back(std::fabs(orig_buf[gi] - orig_smooth[gi]));
      }
    }
  }
  const float k_eff = std::max(noise_k, 1e-4f);
  float sigma_band[kBands] = {};
  for (int bd = 0; bd < kBands; ++bd) {
    const float fallback_sig = k_eff * std::sqrt(kBandKnots[bd] + 0.005f);
    if (band_res[bd].size() >= 64u) {
      const size_t q25 = band_res[bd].size() / 4u;
      std::nth_element(band_res[bd].begin(), band_res[bd].begin() + q25, band_res[bd].end());
      const float emp_sig = band_res[bd][q25] / 0.2550f;
      sigma_band[bd] = std::max(emp_sig, 0.25f * fallback_sig);
    } else {
      sigma_band[bd] = fallback_sig;
    }
  }

  auto sigma_at = [&](float guide_v) -> float {
    int bd0 = 0, bd1 = 0;
    float bt = 0.0f;
    if (guide_v <= kBandKnots[0]) {
      bd0 = bd1 = 0;
    } else if (guide_v >= kBandKnots[kBands - 1]) {
      bd0 = bd1 = kBands - 1;
    } else {
      for (int b = 0; b < kBands - 1; ++b) {
        if (guide_v <= kBandKnots[b + 1]) {
          bd0 = b;
          bd1 = b + 1;
          bt = (guide_v - kBandKnots[b]) / (kBandKnots[b + 1] - kBandKnots[b]);
          break;
        }
      }
    }
    return std::max(1e-4f, sigma_band[bd0] + (sigma_band[bd1] - sigma_band[bd0]) * bt);
  };

  if (!raw_info.is_xtrans) {
    // Opponent luma-detail recovery on Bayer mosaic:
    // Interpolate full-res Green (luminance proxy) on both original and unbiased denoised,
    // smooth `g_orig` with a tight 3x3 binomial (1-sensor-px footprint -> preserves 2400px
    // cheek/beard gradients while cutting noise variance 7x), and transfer only luminance
    // structure proportionally across R/G/B so chroma noise stays wiped out.
    std::vector<float> g_orig(total_px), g_den(total_px), g_guide(total_px);
    for (uint32_t sy = 0; sy < raw_h; ++sy) {
      const uint32_t sy_u = (sy > 0u) ? (sy - 1u) : sy;
      const uint32_t sy_d = (sy + 1u < raw_h) ? (sy + 1u) : sy;
      for (uint32_t sx = 0; sx < raw_w; ++sx) {
        const size_t gi = size_t(sy) * raw_w + sx;
        if (cfa_color_at(raw_info, sx, sy) == 1) {
          g_orig[gi] = orig_buf[gi];
          g_den[gi] = acc[gi];
        } else {
          const uint32_t sx_l = (sx > 0u) ? (sx - 1u) : sx;
          const uint32_t sx_r = (sx + 1u < raw_w) ? (sx + 1u) : sx;
          g_orig[gi] = 0.25f * (orig_buf[size_t(sy) * raw_w + sx_l] + orig_buf[size_t(sy) * raw_w + sx_r] +
                                orig_buf[size_t(sy_u) * raw_w + sx] + orig_buf[size_t(sy_d) * raw_w + sx]);
          g_den[gi] = 0.25f * (acc[size_t(sy) * raw_w + sx_l] + acc[size_t(sy) * raw_w + sx_r] +
                               acc[size_t(sy_u) * raw_w + sx] + acc[size_t(sy_d) * raw_w + sx]);
        }
      }
    }
    box_blur_2d_f32(g_den.data(), g_guide.data(), raw_w, raw_h, 3);

    std::vector<float> g_smooth(total_px);
    for (uint32_t sy = 0; sy < raw_h; ++sy) {
      const uint32_t sy_u = (sy > 0u) ? (sy - 1u) : sy;
      const uint32_t sy_d = (sy + 1u < raw_h) ? (sy + 1u) : sy;
      for (uint32_t sx = 0; sx < raw_w; ++sx) {
        const uint32_t sx_l = (sx > 0u) ? (sx - 1u) : sx;
        const uint32_t sx_r = (sx + 1u < raw_w) ? (sx + 1u) : sx;
        const float c  = g_orig[size_t(sy) * raw_w + sx];
        const float l  = g_orig[size_t(sy) * raw_w + sx_l];
        const float r  = g_orig[size_t(sy) * raw_w + sx_r];
        const float u  = g_orig[size_t(sy_u) * raw_w + sx];
        const float d  = g_orig[size_t(sy_d) * raw_w + sx];
        const float ul = g_orig[size_t(sy_u) * raw_w + sx_l];
        const float ur = g_orig[size_t(sy_u) * raw_w + sx_r];
        const float dl = g_orig[size_t(sy_d) * raw_w + sx_l];
        const float dr = g_orig[size_t(sy_d) * raw_w + sx_r];
        g_smooth[size_t(sy) * raw_w + sx] =
            (4.0f * c + 2.0f * (l + r + u + d) + (ul + ur + dl + dr)) * (1.0f / 16.0f);
      }
    }

    // Smooth g_orig with rad=2 (5x5 spatial box = 25 taps -> ~5x noise std drop) BEFORE taking
    // gradients so flat high-ISO noise floor drops to ~0.16*sigma while real facial/cheek
    // contours stand out cleanly above noise.
    // Smooth g_orig with rad=3 (7x7 spatial box -> ~5x noise std drop) BEFORE taking
    // gradients so flat high-ISO noise floor stays well below threshold while real facial/cheek
    // contours stand out cleanly above noise.
    std::vector<float> g_lpf(total_px);
    box_blur_2d_f32(g_orig.data(), g_lpf.data(), raw_w, raw_h, 3);

    std::vector<float> struct_map(total_px, 0.0f);
    for (uint32_t sy = 0; sy < raw_h; ++sy) {
      const uint32_t sy_u = (sy > 3u) ? (sy - 4u) : 0u;
      const uint32_t sy_d = (sy + 4u < raw_h) ? (sy + 4u) : (raw_h - 1u);
      const uint32_t sy_u8 = (sy > 7u) ? (sy - 8u) : sy_u;
      const uint32_t sy_d8 = (sy + 8u < raw_h) ? (sy + 8u) : sy_d;
      for (uint32_t sx = 0; sx < raw_w; ++sx) {
        const size_t gi = size_t(sy) * raw_w + sx;
        const uint32_t sx_l = (sx > 3u) ? (sx - 4u) : 0u;
        const uint32_t sx_r = (sx + 4u < raw_w) ? (sx + 4u) : (raw_w - 1u);
        const uint32_t sx_l8 = (sx > 7u) ? (sx - 8u) : sx_l;
        const uint32_t sx_r8 = (sx + 8u < raw_w) ? (sx + 8u) : sx_r;
        const float gx = std::fabs(g_lpf[size_t(sy) * raw_w + sx_r] - g_lpf[size_t(sy) * raw_w + sx_l]);
        const float gy = std::fabs(g_lpf[size_t(sy_d) * raw_w + sx] - g_lpf[size_t(sy_u) * raw_w + sx]);
        const float gxw = std::fabs(g_lpf[size_t(sy) * raw_w + sx_r8] - g_lpf[size_t(sy) * raw_w + sx_l8]);
        const float gyw = std::fabs(g_lpf[size_t(sy_d8) * raw_w + sx] - g_lpf[size_t(sy_u8) * raw_w + sx]);
        const float coh_diff = std::fabs(g_lpf[gi] - g_guide[gi]);
        struct_map[gi] = 0.70f * std::max(gx, gy) + 0.70f * std::max(gxw, gyw) + 0.60f * coh_diff;
      }
    }

    const float keep_scale = std::clamp(0.96f - 0.04f * eff_str, 0.88f, 0.96f);
    for (uint32_t sy = 0; sy < raw_h; ++sy) {
      for (uint32_t sx = 0; sx < raw_w; ++sx) {
        const size_t gi = size_t(sy) * raw_w + sx;
        const float den_unbiased = acc[gi];
        const float gg = g_guide[gi];
        const float sigma_true_px = sigma_at(gg);
        const float s_val = struct_map[gi];
        const float detail_gate = smoothstep_f(0.50f * sigma_true_px, 1.08f * sigma_true_px, s_val);
        const float edge_gate = smoothstep_f(1.40f * sigma_true_px, 3.00f * sigma_true_px, s_val);
        const float luma_delta =
            detail_gate * keep_scale * (g_smooth[gi] - g_den[gi]) +
            edge_gate * 0.15f * (g_orig[gi] - g_smooth[gi]);
        const float ch_scale = (gg > 2e-4f) ? std::clamp(std::max(0.0f, wsum[gi]) / gg, 0.25f, 3.0f) : 1.0f;
        const float black_guard = smoothstep_f(0.001f, 0.005f, gg);
        acc[gi] = den_unbiased + luma_delta * ch_scale * black_guard;
      }
    }
  } else {
    std::vector<float> struct_raw(total_px, 0.0f);
    const uint32_t nb2 = nb_step * 2u;
    for (uint32_t sy = 0; sy < raw_h; ++sy) {
      const uint32_t sy_u = (sy >= nb_step) ? (sy - nb_step) : sy;
      const uint32_t sy_d = (sy + nb_step < raw_h) ? (sy + nb_step) : sy;
      const uint32_t sy_u2 = (sy >= nb2) ? (sy - nb2) : sy_u;
      const uint32_t sy_d2 = (sy + nb2 < raw_h) ? (sy + nb2) : sy_d;
      for (uint32_t sx = 0; sx < raw_w; ++sx) {
        const size_t gi = size_t(sy) * raw_w + sx;
        const uint32_t sx_l = (sx >= nb_step) ? (sx - nb_step) : sx;
        const uint32_t sx_r = (sx + nb_step < raw_w) ? (sx + nb_step) : sx;
        const uint32_t sx_l2 = (sx >= nb2) ? (sx - nb2) : sx_l;
        const uint32_t sx_r2 = (sx + nb2 < raw_w) ? (sx + nb2) : sx_r;
        const float gx = std::fabs(orig_smooth[size_t(sy) * raw_w + sx_r] - orig_smooth[size_t(sy) * raw_w + sx_l]);
        const float gy = std::fabs(orig_smooth[size_t(sy_d) * raw_w + sx] - orig_smooth[size_t(sy_u) * raw_w + sx]);
        const float gxw = std::fabs(orig_smooth[size_t(sy) * raw_w + sx_r2] - orig_smooth[size_t(sy) * raw_w + sx_l2]);
        const float gyw = std::fabs(orig_smooth[size_t(sy_d2) * raw_w + sx] - orig_smooth[size_t(sy_u2) * raw_w + sx]);
        const float coh_diff = std::fabs(orig_smooth[gi] - acc[gi]);
        struct_raw[gi] = 0.45f * std::max(gx, gy) + 0.45f * std::max(gxw, gyw) + 0.85f * coh_diff;
      }
    }
    std::vector<float> struct_map(total_px, 0.0f);
    box_blur_2d_f32(struct_raw.data(), struct_map.data(), raw_w, raw_h, 1);

    const float keep_scale = std::clamp(1.0f - 0.06f * eff_str, 0.88f, 1.0f);
    for (uint32_t sy = 0; sy < raw_h; ++sy) {
      for (uint32_t sx = 0; sx < raw_w; ++sx) {
        const size_t gi = size_t(sy) * raw_w + sx;
        const float den_unbiased = acc[gi];
        const float sigma_true_px = sigma_at(wsum[gi]);
        const float s_val = struct_map[gi];
        const float detail_gate = smoothstep_f(0.28f * sigma_true_px, 0.72f * sigma_true_px, s_val);
        const float edge_gate = smoothstep_f(1.40f * sigma_true_px, 3.20f * sigma_true_px, s_val);
        acc[gi] = den_unbiased
            + detail_gate * keep_scale * (orig_smooth[gi] - den_unbiased)
            + edge_gate * 0.35f * (orig_buf[gi] - orig_smooth[gi]);
      }
    }
  }

  // Refresh phase guide after detail recovery, then run Pass 2 zero-DC calibration
  // to eliminate any warm-shadow R/B drift introduced by directional detail transfer.
  phase_box_blur_2d_f32(acc.data(), wsum.data(), raw_w, raw_h, raw_info, 2);
  run_dc_pass(false, 8.0, 4.0f);

  for (uint32_t sy = 0; sy < raw_h; ++sy) {
    for (uint32_t sx = 0; sx < raw_w; ++sx) {
      const size_t gi = size_t(sy) * raw_w + sx;
      const float bk = black_at(raw_info, sx, sy);
      const float range = std::max(1.0f, white - bk);
      const float orig_norm = orig_buf[gi];
      const float den_norm = acc[gi];
      const float hl_fade = (orig_norm > hl_start)
          ? std::clamp(1.0f - (orig_norm - hl_start) * 10.0f, 0.0f, 1.0f)
          : 1.0f;
      const float final_norm = orig_norm + (den_norm - orig_norm) * blend * hl_fade;
      const float out_val = final_norm * range + bk;
      raw_out[gi] = uint16_t(std::clamp(out_val, 0.0f, 65535.0f) + 0.5f);
    }
  }
}

}  // namespace

struct NeuralDenoiseSrEngine::Impl {
  struct CachedModel {
    std::string path;
    MLComputeUnits compute_units = MLComputeUnitsCPUAndGPU;
    MLModel* __strong model = nil;
  };

  std::mutex mu;
  std::unordered_map<std::string, CachedModel> cache;

  MLModel* get_or_load_model(const std::string& model_id,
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
    std::lock_guard<std::mutex> lock(mu);
    auto it = cache.find(key);
    if (it != cache.end() && it->second.model != nil && it->second.compute_units == cu) {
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
      cache[key] = cm;
      return loaded;
    }
  }
};

NeuralDenoiseSrEngine::NeuralDenoiseSrEngine() : impl_(std::make_unique<Impl>()) {}
NeuralDenoiseSrEngine::~NeuralDenoiseSrEngine() = default;

void NeuralDenoiseSrEngine::clear_cache() {
  std::lock_guard<std::mutex> lock(impl_->mu);
  impl_->cache.clear();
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
    constexpr uint32_t kCore = kTile - 2u * kHalo;  // 448
    constexpr uint32_t kStep = kCore - kHalo;       // 416 (32 px overlap)

    NSError* nserr = nil;
    MLMultiArray* inArr = [[MLMultiArray alloc] initWithShape:@[@1, @5, @(kTile), @(kTile)]
                                                     dataType:MLMultiArrayDataTypeFloat32
                                                        error:&nserr];
    if (!inArr) {
      err = "Failed to allocate CoreML MLMultiArray for ansel_raw_denoise";
      return false;
    }
    float* inPtr = static_cast<float*>(inArr.dataPointer);
    const int64_t in_s1 = inArr.strides[1].longLongValue;
    const int64_t in_s2 = inArr.strides[2].longLongValue;
    const int64_t in_s3 = inArr.strides[3].longLongValue;

    const float white = (raw_info.white > 1.0f) ? raw_info.white : 16383.0f;
    const float iso_eff = (raw_info.iso > 1.0f) ? raw_info.iso : 1600.0f;
    const float low_iso = smoothstep_f(100.0f, 400.0f, iso_eff);
    const float eff_str = str * (0.12f + 0.88f * low_iso);
    const int64_t cfa_period = raw_info.is_xtrans ? 6 : 2;
    const float noise_k = estimate_raw_noise_k(raw_in, raw_w, raw_h, raw_info, white, cfa_period);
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

    const size_t total_px = size_t(raw_w) * raw_h;
    std::vector<float> acc(total_px, 0.0f);
    std::vector<float> wsum(total_px, 0.0f);

    for (uint32_t ty = 0; ty < raw_h; ty += kStep) {
      for (uint32_t tx = 0; tx < raw_w; tx += kStep) {
        // Build 5-channel [mosaic, R, G, B, sigma] input tile.
        for (uint32_t y = 0; y < kTile; ++y) {
          const int64_t ry = int64_t(ty) + int64_t(y) - int64_t(kHalo);
          const uint32_t sy = cfa_clamp_coord(ry, raw_h, cfa_period);
          for (uint32_t x = 0; x < kTile; ++x) {
            const int64_t rx = int64_t(tx) + int64_t(x) - int64_t(kHalo);
            const uint32_t sx = cfa_clamp_coord(rx, raw_w, cfa_period);
            const int64_t row_off = int64_t(y) * in_s2 + int64_t(x) * in_s3;
            const float bk = black_at(raw_info, sx, sy);
            const float range = std::max(1.0f, white - bk);
            const float raw_val = float(raw_in[size_t(sy) * raw_w + sx]);
            const float orig_norm = (raw_val - bk) / range;
            const float norm_sig = std::clamp(orig_norm, 0.0f, 1.0f);
            const float norm_in = std::clamp(orig_norm + kPedestal, 0.0f, 1.0f);
            const int col = cfa_color_at(raw_info, sx, sy);
            inPtr[0 * in_s1 + row_off] = norm_in;
            inPtr[1 * in_s1 + row_off] = (col == 0) ? 1.0f : 0.0f;
            inPtr[2 * in_s1 + row_off] = (col == 1) ? 1.0f : 0.0f;
            inPtr[3 * in_s1 + row_off] = (col == 2) ? 1.0f : 0.0f;
            inPtr[4 * in_s1 + row_off] = std::sqrt(norm_sig * sigma_gain_sq + sigma_floor_sq);
          }
        }

        id<MLFeatureProvider> inp =
            [[MLDictionaryFeatureProvider alloc] initWithDictionary:@{@"mosaic_in" : inArr}
                                                              error:&nserr];
        if (!inp) {
          err = "Failed creating MLDictionaryFeatureProvider for ansel_raw_denoise";
          return false;
        }
        id<MLFeatureProvider> pred = [model predictionFromFeatures:inp error:&nserr];
        if (!pred) {
          err = "CoreML inference failed for ansel_raw_denoise: " +
                (nserr ? std::string(nserr.localizedDescription.UTF8String) : "unknown error");
          return false;
        }
        MLMultiArray* outArr = [pred featureValueForName:@"mosaic_out"].multiArrayValue;
        if (!outArr) {
          err = "Missing 'mosaic_out' tensor from ansel_raw_denoise";
          return false;
        }
        const ArrayView4D outView = make_array_view(outArr, err);
        if (!outView.valid) return false;

        const bool first_y = (ty == 0u);
        const bool last_y = (ty + kCore >= raw_h);
        const bool first_x = (tx == 0u);
        const bool last_x = (tx + kCore >= raw_w);
        for (uint32_t y = 0; y < kCore; ++y) {
          const uint32_t gy = ty + y;
          if (gy >= raw_h) break;
          const float wy = raised_cosine_window(y, kCore, kHalo, first_y, last_y);
          for (uint32_t x = 0; x < kCore; ++x) {
            const uint32_t gx = tx + x;
            if (gx >= raw_w) break;
            const float wx = raised_cosine_window(x, kCore, kHalo, first_x, last_x);
            const float w = wy * wx;
            float v = outView.at(0, y + kHalo, x + kHalo);
            if (!std::isfinite(v)) {
              err = "Non-finite output from ansel_raw_denoise CoreML model";
              return false;
            }
            v = std::clamp(v, 0.0f, 1.0f);
            const size_t gi = size_t(gy) * raw_w + gx;
            acc[gi] += v * w;
            wsum[gi] += w;
          }
        }
      }
    }

    apply_tone_banded_dc_anchor(
        raw_in, acc, wsum, raw_out, raw_w, raw_h, raw_info, white, bl, eff_str,
        noise_k, cfa_period, kPedestal);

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
    constexpr uint32_t kCore = kTile - 2u * kHalo;  // 192
    constexpr uint32_t kStep = kCore - kHalo;       // 160 (32 px overlap)

    NSError* nserr = nil;
    MLMultiArray* inArr = [[MLMultiArray alloc] initWithShape:@[@1, @3, @(kTile), @(kTile)]
                                                     dataType:MLMultiArrayDataTypeFloat32
                                                        error:&nserr];
    if (!inArr) {
      err = "Failed to allocate CoreML MLMultiArray for scunet_rgb_denoise";
      return false;
    }
    float* inPtr = static_cast<float*>(inArr.dataPointer);
    const int64_t in_s1 = inArr.strides[1].longLongValue;
    const int64_t in_s2 = inArr.strides[2].longLongValue;
    const int64_t in_s3 = inArr.strides[3].longLongValue;

    const size_t total_px = size_t(width) * height;
    std::vector<float> acc(total_px * 3u, 0.0f);
    std::vector<float> wsum(total_px, 0.0f);

    for (uint32_t ty = 0; ty < height; ty += kStep) {
      for (uint32_t tx = 0; tx < width; tx += kStep) {
        for (uint32_t y = 0; y < kTile; ++y) {
          const uint32_t sy = clamp_coord(int64_t(ty) + int64_t(y) - int64_t(kHalo), height);
          for (uint32_t x = 0; x < kTile; ++x) {
            const uint32_t sx = clamp_coord(int64_t(tx) + int64_t(x) - int64_t(kHalo), width);
            const size_t si = (size_t(sy) * width + sx) * 4u;
            const int64_t row_off = int64_t(y) * in_s2 + int64_t(x) * in_s3;
            for (int c = 0; c < 3; ++c) {
              const float v = rgba_in[si + c];
              if (!std::isfinite(v)) {
                err = "Non-finite input pixel passed to ai_denoise";
                return false;
              }
              inPtr[int64_t(c) * in_s1 + row_off] = srgb_oetf(v);
            }
          }
        }

        id<MLFeatureProvider> inp =
            [[MLDictionaryFeatureProvider alloc] initWithDictionary:@{@"image" : inArr}
                                                              error:&nserr];
        if (!inp) {
          err = "Failed creating MLDictionaryFeatureProvider for scunet_rgb_denoise";
          return false;
        }
        id<MLFeatureProvider> pred = [model predictionFromFeatures:inp error:&nserr];
        if (!pred) {
          err = "CoreML inference failed for scunet_rgb_denoise: " +
                (nserr ? std::string(nserr.localizedDescription.UTF8String) : "unknown error");
          return false;
        }
        MLMultiArray* outArr = [pred featureValueForName:@"denoised"].multiArrayValue;
        if (!outArr) {
          err = "Missing 'denoised' tensor from scunet_rgb_denoise";
          return false;
        }
        const ArrayView4D outView = make_array_view(outArr, err);
        if (!outView.valid) return false;

        const bool first_y = (ty == 0u);
        const bool last_y = (ty + kCore >= height);
        const bool first_x = (tx == 0u);
        const bool last_x = (tx + kCore >= width);
        for (uint32_t y = 0; y < kCore; ++y) {
          const uint32_t gy = ty + y;
          if (gy >= height) break;
          const float wy = raised_cosine_window(y, kCore, kHalo, first_y, last_y);
          for (uint32_t x = 0; x < kCore; ++x) {
            const uint32_t gx = tx + x;
            if (gx >= width) break;
            const float wx = raised_cosine_window(x, kCore, kHalo, first_x, last_x);
            const float w = wy * wx;
            const size_t gi = size_t(gy) * width + gx;
            for (uint32_t c = 0; c < 3u; ++c) {
              const float pv = outView.at(c, y + kHalo, x + kHalo);
              if (!std::isfinite(pv)) {
                err = "Non-finite output from scunet_rgb_denoise CoreML model";
                return false;
              }
              acc[gi * 3u + c] += std::clamp(pv, 0.0f, 1.0f) * w;
            }
            wsum[gi] += w;
          }
        }
      }
    }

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

    for (size_t gi = 0; gi < total_px; ++gi) {
      const size_t si = gi * 4u;
      const float w = wsum[gi];
      float den[3];
      for (int c = 0; c < 3; ++c) {
        const float orig_v = rgba_in[si + c];
        const float hdr_excess = (orig_v > 1.0f) ? (orig_v - 1.0f) : 0.0f;
        const float neg_excess = (orig_v < 0.0f) ? orig_v : 0.0f;
        const float perc = (w > 1e-6f) ? (acc[gi * 3u + c] / w) : srgb_oetf(orig_v);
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
    constexpr uint32_t kInCore = kInTile - 2u * kInHalo;   // 448
    constexpr uint32_t kInStep = kInCore - kInHalo;        // 416

    const uint32_t out_halo = kInHalo * scale;
    const uint32_t out_core = kInCore * scale;

    const uint32_t sr_w = width * scale;
    const uint32_t sr_h = height * scale;
    const uint32_t out_w = (out_w_override > 0u) ? out_w_override : sr_w;
    const uint32_t out_h = (out_h_override > 0u) ? out_h_override : sr_h;
    const bool exact_sr_grid = (out_w == sr_w && out_h == sr_h);

    NSError* nserr = nil;
    MLMultiArray* inArr = [[MLMultiArray alloc] initWithShape:@[@1, @3, @(kInTile), @(kInTile)]
                                                     dataType:MLMultiArrayDataTypeFloat32
                                                        error:&nserr];
    if (!inArr) {
      err = "Failed to allocate CoreML MLMultiArray for " + model_id;
      return false;
    }
    float* inPtr = static_cast<float*>(inArr.dataPointer);
    const int64_t in_s1 = inArr.strides[1].longLongValue;
    const int64_t in_s2 = inArr.strides[2].longLongValue;
    const int64_t in_s3 = inArr.strides[3].longLongValue;

    const size_t sr_px = size_t(sr_w) * sr_h;
    const size_t out_px = size_t(out_w) * out_h;
    std::vector<float> acc(sr_px * 3u, 0.0f);
    std::vector<float> wsum(sr_px, 0.0f);

    for (uint32_t ty = 0; ty < height; ty += kInStep) {
      for (uint32_t tx = 0; tx < width; tx += kInStep) {
        for (uint32_t y = 0; y < kInTile; ++y) {
          const uint32_t sy = clamp_coord(int64_t(ty) + int64_t(y) - int64_t(kInHalo), height);
          for (uint32_t x = 0; x < kInTile; ++x) {
            const uint32_t sx = clamp_coord(int64_t(tx) + int64_t(x) - int64_t(kInHalo), width);
            const size_t si = (size_t(sy) * width + sx) * 4u;
            const int64_t row_off = int64_t(y) * in_s2 + int64_t(x) * in_s3;
            for (int c = 0; c < 3; ++c) {
              const float v = rgba_in[si + c];
              if (!std::isfinite(v)) {
                err = "Non-finite input pixel passed to ai_upscale";
                return false;
              }
              inPtr[int64_t(c) * in_s1 + row_off] = srgb_oetf(v);
            }
          }
        }

        id<MLFeatureProvider> inp =
            [[MLDictionaryFeatureProvider alloc] initWithDictionary:@{@"input" : inArr}
                                                              error:&nserr];
        if (!inp) {
          err = "Failed creating MLDictionaryFeatureProvider for " + model_id;
          return false;
        }
        id<MLFeatureProvider> pred = [model predictionFromFeatures:inp error:&nserr];
        if (!pred) {
          err = "CoreML inference failed for " + model_id + ": " +
                (nserr ? std::string(nserr.localizedDescription.UTF8String) : "unknown error");
          return false;
        }
        MLMultiArray* outArr = [pred featureValueForName:@"output"].multiArrayValue;
        if (!outArr) {
          err = "Missing 'output' tensor from " + model_id;
          return false;
        }
        const ArrayView4D outView = make_array_view(outArr, err);
        if (!outView.valid) return false;

        const uint32_t otx = tx * scale;
        const uint32_t oty = ty * scale;
        const bool first_y = (ty == 0u);
        const bool last_y = (ty + kInCore >= height);
        const bool first_x = (tx == 0u);
        const bool last_x = (tx + kInCore >= width);
        for (uint32_t y = 0; y < out_core; ++y) {
          const uint32_t gy = oty + y;
          if (gy >= sr_h) break;
          const float wy = raised_cosine_window(y, out_core, out_halo, first_y, last_y);
          for (uint32_t x = 0; x < out_core; ++x) {
            const uint32_t gx = otx + x;
            if (gx >= sr_w) break;
            const float wx = raised_cosine_window(x, out_core, out_halo, first_x, last_x);
            const float w = wy * wx;
            const size_t gi = size_t(gy) * sr_w + gx;
            for (uint32_t c = 0; c < 3u; ++c) {
              const float pv = outView.at(c, y + out_halo, x + out_halo);
              if (!std::isfinite(pv)) {
                err = "Non-finite output from " + model_id + " CoreML model";
                return false;
              }
              acc[gi * 3u + c] += std::clamp(pv, 0.0f, 1.0f) * w;
            }
            wsum[gi] += w;
          }
        }
      }
    }

    // Reconstruct scene-linear Rec.2020 with:
    //  1) Anti-ringing Catmull-Rom HDR (>1.0) & negative gamut (<0.0) excess,
    //  2) Perceptual luma-only super-resolution: RealPLKSR perceptual luma + smooth
    //     anti-ringing Catmull-Rom perceptual chroma (prevents chroma maze/fringing),
    //  3) Exact frame perceptual luma median bias cancellation (zero tonal shift).
    constexpr float kYr = 0.2627f, kYg = 0.6780f, kYb = 0.0593f;
    std::vector<float> y_sr_samples;
    std::vector<float> y_bc_samples;
    const uint32_t dy_step = std::max(1u, uint32_t(std::sqrt(double(out_px) / 16384.0)));
    y_sr_samples.reserve(16384u);
    y_bc_samples.reserve(16384u);

    for (uint32_t oy = 0; oy < out_h; ++oy) {
      const float sy_f = exact_sr_grid
                             ? ((float(oy) + 0.5f) / float(scale) - 0.5f)
                             : float((double(oy) + 0.5) * double(height) / double(out_h) - 0.5);
      const int64_t iy0 = int64_t(std::floor(sy_f));
      float wy[4];
      catmull_rom_weights(sy_f - float(iy0), wy);

      const float ry_f = exact_sr_grid
                             ? float(oy)
                             : float((double(oy) + 0.5) * double(sr_h) / double(out_h) - 0.5);
      const int64_t iry0 = int64_t(std::floor(ry_f));
      float wry[4];
      if (!exact_sr_grid) catmull_rom_weights(ry_f - float(iry0), wry);

      for (uint32_t ox = 0; ox < out_w; ++ox) {
        const float sx_f = exact_sr_grid
                               ? ((float(ox) + 0.5f) / float(scale) - 0.5f)
                               : float((double(ox) + 0.5) * double(width) / double(out_w) - 0.5);
        const int64_t ix0 = int64_t(std::floor(sx_f));
        float wx[4];
        catmull_rom_weights(sx_f - float(ix0), wx);

        float base_p[3] = {0.0f, 0.0f, 0.0f};
        float base_p_min[3] = {1e9f, 1e9f, 1e9f};
        float base_p_max[3] = {-1e9f, -1e9f, -1e9f};
        float hdr_ex[3] = {0.0f, 0.0f, 0.0f};
        float hdr_min[3] = {1e9f, 1e9f, 1e9f};
        float hdr_max[3] = {-1e9f, -1e9f, -1e9f};
        float neg_ex[3] = {0.0f, 0.0f, 0.0f};
        float alpha_acc = 0.0f;
        for (int dy = 0; dy < 4; ++dy) {
          const uint32_t sy = clamp_coord(iy0 + dy - 1, height);
          for (int dx = 0; dx < 4; ++dx) {
            const uint32_t sx = clamp_coord(ix0 + dx - 1, width);
            const float wt = wy[dy] * wx[dx];
            const size_t si = (size_t(sy) * width + sx) * 4u;
            for (int c = 0; c < 3; ++c) {
              const float v = rgba_in[si + c];
              const float vp = srgb_oetf(v);
              const float he = (v > 1.0f) ? (v - 1.0f) : 0.0f;
              const float ne = (v < 0.0f) ? v : 0.0f;
              base_p[c] += vp * wt;
              hdr_ex[c] += he * wt;
              neg_ex[c] += ne * wt;
              if (dy >= 1 && dy <= 2 && dx >= 1 && dx <= 2) {
                base_p_min[c] = std::min(base_p_min[c], vp);
                base_p_max[c] = std::max(base_p_max[c], vp);
                hdr_min[c] = std::min(hdr_min[c], he);
                hdr_max[c] = std::max(hdr_max[c], he);
              }
            }
            alpha_acc += rgba_in[si + 3] * wt;
          }
        }

        const size_t gi = size_t(oy) * out_w + ox;
        const size_t di = gi * 4u;
        float sr_p[3] = {0.0f, 0.0f, 0.0f};
        float bc_p[3], ex[3];
        if (exact_sr_grid) {
          const float w = wsum[gi];
          for (int c = 0; c < 3; ++c) {
            sr_p[c] = (w > 1e-6f) ? std::clamp(acc[gi * 3u + c] / w, 0.0f, 1.0f) : 0.0f;
          }
        } else {
          // Anti-ringing Catmull-Rom resample when viewport scaling rounds an odd dimension (e.g. 3598 -> 3599).
          const float rx_f = float((double(ox) + 0.5) * double(sr_w) / double(out_w) - 0.5);
          const int64_t irx0 = int64_t(std::floor(rx_f));
          float wrx[4];
          catmull_rom_weights(rx_f - float(irx0), wrx);
          float sr_min[3] = {1e9f, 1e9f, 1e9f};
          float sr_max[3] = {-1e9f, -1e9f, -1e9f};
          for (int dy = 0; dy < 4; ++dy) {
            const uint32_t sy = clamp_coord(iry0 + dy - 1, sr_h);
            for (int dx = 0; dx < 4; ++dx) {
              const uint32_t sx = clamp_coord(irx0 + dx - 1, sr_w);
              const size_t sri = size_t(sy) * sr_w + sx;
              const float wt = wry[dy] * wrx[dx];
              const float rw = wsum[sri];
              for (int c = 0; c < 3; ++c) {
                const float sv = (rw > 1e-6f) ? std::clamp(acc[sri * 3u + c] / rw, 0.0f, 1.0f) : 0.0f;
                sr_p[c] += sv * wt;
                if (dy >= 1 && dy <= 2 && dx >= 1 && dx <= 2) {
                  sr_min[c] = std::min(sr_min[c], sv);
                  sr_max[c] = std::max(sr_max[c], sv);
                }
              }
            }
          }
          for (int c = 0; c < 3; ++c) {
            sr_p[c] = std::clamp(sr_p[c], sr_min[c], sr_max[c]);
          }
        }
        for (int c = 0; c < 3; ++c) {
          bc_p[c] = std::clamp(base_p[c], base_p_min[c], base_p_max[c]);
          ex[c] = std::clamp(hdr_ex[c], hdr_min[c], hdr_max[c]) + std::min(neg_ex[c], 0.0f);
        }

        const float y_sr_p = kYr * sr_p[0] + kYg * sr_p[1] + kYb * sr_p[2];
        const float y_bc_p = kYr * bc_p[0] + kYg * bc_p[1] + kYb * bc_p[2];
        if ((oy % dy_step) == 0u && (ox % dy_step) == 0u) {
          y_sr_samples.push_back(y_sr_p);
          y_bc_samples.push_back(y_bc_p);
        }

        // Perceptual luma-only SR: sharp RealPLKSR luma + smooth anti-ringing chroma.
        for (int c = 0; c < 3; ++c) {
          const float out_p = std::clamp(y_sr_p + (bc_p[c] - y_bc_p), 0.0f, 1.0f);
          rgba_out[di + c] = srgb_eotf(out_p) + ex[c];
        }
        rgba_out[di + 3] = std::clamp(alpha_acc, 0.0f, 1.0f);
      }
    }

    // Cancel any network perceptual median luma drift while preserving HDR > 1.0 headroom.
    if (y_sr_samples.size() >= 256u) {
      const size_t mid = y_sr_samples.size() / 2u;
      std::nth_element(y_sr_samples.begin(), y_sr_samples.begin() + mid, y_sr_samples.end());
      std::nth_element(y_bc_samples.begin(), y_bc_samples.begin() + mid, y_bc_samples.end());
      const float med_dy_perc = std::clamp(y_sr_samples[mid] - y_bc_samples[mid], -0.04f, 0.04f);
      if (std::fabs(med_dy_perc) > 1e-4f) {
        for (size_t i = 0; i < out_px; ++i) {
          const size_t di = i * 4u;
          const float y_cur = kYr * rgba_out[di + 0] + kYg * rgba_out[di + 1] + kYb * rgba_out[di + 2];
          if (y_cur <= 1e-5f || y_cur >= 1.0f) continue;
          const float y_adj = srgb_eotf(std::clamp(srgb_oetf(y_cur) - med_dy_perc, 0.0f, 1.0f));
          const float dy_lin = y_adj - y_cur;
          rgba_out[di + 0] += dy_lin;
          rgba_out[di + 1] += dy_lin;
          rgba_out[di + 2] += dy_lin;
        }
      }
    }

    // Optional bounded luminance-only post-sharpening ONLY when explicitly requested (default 0.0).
    const float sharp = std::clamp(params.sharpness, 0.0f, 1.0f);
    if (sharp > 1e-6f && out_w >= 3u && out_h >= 3u) {
      constexpr float kYr = 0.2627f, kYg = 0.6780f, kYb = 0.0593f;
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
