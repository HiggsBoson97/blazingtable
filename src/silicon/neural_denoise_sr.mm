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

// Applies a luminance-stratified (6 tone bands), flatness-gated, per-CFA-phase
// local zero-DC residual anchor so Ansel's FP16 residual never shifts shadow
// chromaticity and bright highlights/tungsten bricks never bleed bias into dark coats.
static void apply_tone_banded_dc_anchor(const uint16_t* raw_in,
                                        std::vector<float>& acc,
                                        std::vector<float>& wsum,
                                        uint16_t* raw_out,
                                        uint32_t raw_w,
                                        uint32_t raw_h,
                                        const RawImageInfo& raw_info,
                                        float white,
                                        float blend,
                                        int64_t cfa_period,
                                        float pedestal) {
  for (uint32_t sy = 0; sy < raw_h; ++sy) {
    for (uint32_t sx = 0; sx < raw_w; ++sx) {
      const size_t gi = size_t(sy) * raw_w + sx;
      if (wsum[gi] > 1e-6f) {
        acc[gi] = (acc[gi] / wsum[gi]) - pedestal;
      } else {
        const float bk = black_at(raw_info, sx, sy);
        const float range = std::max(1.0f, white - bk);
        acc[gi] = (float(raw_in[gi]) - bk) / range;
      }
    }
  }
  // Smooth spatial luminance guide in `wsum` avoids pixel-level noise feedback (df/dx == 1).
  constexpr int kGuideRad = 4;
  box_blur_2d_f32(acc.data(), wsum.data(), raw_w, raw_h, kGuideRad);

  constexpr uint32_t kCell = 64u;
  constexpr int kBands = 6;
  constexpr float kBandEdges[kBands - 1] = {0.004f, 0.012f, 0.036f, 0.110f, 0.330f};
  constexpr float kBandKnots[kBands] = {0.002f, 0.008f, 0.024f, 0.072f, 0.220f, 0.550f};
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
  for (uint32_t sy = 0; sy < raw_h; ++sy) {
    const uint32_t gy = std::min(gh - 1u, sy / kCell);
    const uint32_t sy_u = (sy >= nb_step) ? (sy - nb_step) : sy;
    const uint32_t sy_d = (sy + nb_step < raw_h) ? (sy + nb_step) : sy;
    for (uint32_t sx = 0; sx < raw_w; ++sx) {
      const size_t gi = size_t(sy) * raw_w + sx;
      const float bk = black_at(raw_info, sx, sy);
      const float range = std::max(1.0f, white - bk);
      const float orig_norm = (float(raw_in[gi]) - bk) / range;
      if (orig_norm >= hl_start) continue;
      const float den_raw = acc[gi];
      const float guide_v = wsum[gi];
      if (den_raw >= hl_start || guide_v >= hl_start) continue;

      // Gate out sharp spatial edges so edge-smoothing never mimics a tone-band DC bias.
      const uint32_t sx_l = (sx >= nb_step) ? (sx - nb_step) : sx;
      const uint32_t sx_r = (sx + nb_step < raw_w) ? (sx + nb_step) : sx;
      const float d_l = acc[size_t(sy) * raw_w + sx_l];
      const float d_r = acc[size_t(sy) * raw_w + sx_r];
      const float d_u = acc[size_t(sy_u) * raw_w + sx];
      const float d_d = acc[size_t(sy_d) * raw_w + sx];
      const float d_span = std::max({den_raw, d_l, d_r, d_u, d_d}) - std::min({den_raw, d_l, d_r, d_u, d_d});
      const float local_tol = 0.010f + 0.10f * std::max(guide_v, 0.0f);
      if (d_span <= local_tol) {
        const int ph = phase_of(sx, sy);
        const int bd = band_of(guide_v);
        const uint32_t gx = std::min(gw - 1u, sx / kCell);
        const size_t ci = (size_t(gy) * gw + gx) * kStride + size_t(bd) * 4u + size_t(ph);
        const double d = double(den_raw - orig_norm);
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

  // Count-weighted 3x3 pooling with Bayesian prior toward frame-wide tone-band bias.
  constexpr double kPriorCount = 64.0;
  std::vector<float> bias_grid(gsz * kStride, 0.0f);
  for (uint32_t gy = 0; gy < gh; ++gy) {
    for (uint32_t gx = 0; gx < gw; ++gx) {
      const size_t dst_cell = (size_t(gy) * gw + gx) * kStride;
      for (int bd = 0; bd < kBands; ++bd) {
        for (int ph = 0; ph < 4; ++ph) {
          double s = kPriorCount * double(global_bias[bd][ph]);
          double w = kPriorCount;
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
      const float bk = black_at(raw_info, sx, sy);
      const float range = std::max(1.0f, white - bk);
      const float orig_norm = (float(raw_in[gi]) - bk) / range;
      const int ph = phase_of(sx, sy);

      const float den_raw = acc[gi];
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
      const float den_norm = den_raw - local_dc;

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
    // Calibrate Ansel's per-pixel noise sigma channel so midtone (norm ~ 0.18)
    // matches real high-ISO sensor shot+read noise within Ansel's trained [0, 0.05] range
    // while keeping deep shadows free of over-estimated read-noise floor collapse.
    const float sigma_scale = std::clamp(
        0.00038f * std::sqrt(std::max(iso_eff, 100.0f)) * eff_str * 2.0f,
        0.0005f, 0.052f);
    const float sigma_floor_sq = (0.37f * sigma_scale) * (0.37f * sigma_scale);
    const float sigma_gain_sq = sigma_scale * sigma_scale;
    const int64_t cfa_period = raw_info.is_xtrans ? 6 : 2;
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
        raw_in, acc, wsum, raw_out, raw_w, raw_h, raw_info, white, bl, cfa_period, kPedestal);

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
                                                     const std::string& models_dir_override) {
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

    const uint32_t out_w = width * scale;
    const uint32_t out_h = height * scale;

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

    const size_t out_px = size_t(out_w) * out_h;
    std::vector<float> acc(out_px * 3u, 0.0f);
    std::vector<float> wsum(out_px, 0.0f);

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
          if (gy >= out_h) break;
          const float wy = raised_cosine_window(y, out_core, out_halo, first_y, last_y);
          for (uint32_t x = 0; x < out_core; ++x) {
            const uint32_t gx = otx + x;
            if (gx >= out_w) break;
            const float wx = raised_cosine_window(x, out_core, out_halo, first_x, last_x);
            const float w = wy * wx;
            const size_t gi = size_t(gy) * out_w + gx;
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
      const float sy_f = (float(oy) + 0.5f) / float(scale) - 0.5f;
      const int64_t iy0 = int64_t(std::floor(sy_f));
      float wy[4];
      catmull_rom_weights(sy_f - float(iy0), wy);

      for (uint32_t ox = 0; ox < out_w; ++ox) {
        const float sx_f = (float(ox) + 0.5f) / float(scale) - 0.5f;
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
        const float w = wsum[gi];
        float sr_p[3], bc_p[3], ex[3];
        for (int c = 0; c < 3; ++c) {
          sr_p[c] = (w > 1e-6f) ? std::clamp(acc[gi * 3u + c] / w, 0.0f, 1.0f) : 0.0f;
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
