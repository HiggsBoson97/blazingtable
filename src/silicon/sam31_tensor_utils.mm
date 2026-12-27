#ifndef ACCELERATE_NEW_LAPACK
#define ACCELERATE_NEW_LAPACK
#endif
#import <Accelerate/Accelerate.h>
#import <CoreML/CoreML.h>
#import <CoreVideo/CoreVideo.h>
#import <Foundation/Foundation.h>
#import <dispatch/dispatch.h>

#include "silicon/sam31_internal.h"

#include <arm_neon.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <vector>

namespace bt {
namespace sam31_detail {

/// Vectorized Accelerate fast_sigmoid: out[i] = 1 / (1 + exp(neg_clamped[i])) for i in [0, n).
void vectorized_fast_sigmoid_from_neg(const float* neg_clamped,
                                      float* out,
                                      size_t n,
                                      std::vector<float>& scratch_exp) {
  if (n == 0) return;
  scratch_exp.resize(n);
  const int n_int = int(n);
  vvexpf(scratch_exp.data(), neg_clamped, &n_int);
  const float one = 1.0f;
  vDSP_vsadd(scratch_exp.data(), 1, &one, scratch_exp.data(), 1, n);
  vDSP_svdiv(&one, scratch_exp.data(), 1, out, 1, n);
}

void vectorized_fast_sigmoid_inplace(float* data,
                                     size_t n,
                                     std::vector<float>& scratch_neg,
                                     std::vector<float>& scratch_exp) {
  if (n == 0) return;
  scratch_neg.resize(n);
  float* neg = scratch_neg.data();
  const float32x4_t vmin = vdupq_n_f32(-20.0f);
  const float32x4_t vmax = vdupq_n_f32(20.0f);
  size_t i = 0;
  for (; i + 4 <= n; i += 4) {
    float32x4_t v = vnegq_f32(vld1q_f32(data + i));
    v = vmaxq_f32(vmin, vminq_f32(vmax, v));
    vst1q_f32(neg + i, v);
  }
  for (; i < n; ++i) {
    neg[i] = std::clamp(-data[i], -20.0f, 20.0f);
  }
  vectorized_fast_sigmoid_from_neg(neg, data, n, scratch_exp);
}

/// Fast FNV-1a 64-bit content hash over strided samples + dimensions for frame cache keying.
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

/// Fast separable box blur on a single-channel float array (GCD row/column striped).
void box_blur_f32(const float* src, float* dst, uint32_t w, uint32_t h, int radius, std::vector<float>& tmp) {
  if (radius <= 0) {
    if (dst != src) std::memcpy(dst, src, size_t(w) * h * sizeof(float));
    return;
  }
  const size_t n = size_t(w) * h;
  tmp.resize(n);
  float* tmp_ptr = tmp.data();
  const int r = std::min<int>(radius, int(std::max(w, h)));
  const int iw = int(w);
  const int ih = int(h);
  const bool parallel = (n >= 65536u);
  dispatch_queue_t q = parallel ? dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0) : nullptr;

  auto horiz_rows = [&](uint32_t y0, uint32_t y1) {
    const int x_end = std::min<int>(iw - 1, r);
    for (uint32_t y = y0; y < y1; ++y) {
      const float* row = src + size_t(y) * w;
      float* out = tmp_ptr + size_t(y) * w;
      double sum = 0.0;
      int cnt = 0;
      for (int x = 0; x <= x_end; ++x) { sum += row[x]; ++cnt; }
      for (int x = 0; x < iw; ++x) {
        out[x] = float(sum / double(std::max(cnt, 1)));
        const int add_x = x + r + 1;
        const int rem_x = x - r;
        if (add_x < iw) { sum += row[add_x]; ++cnt; }
        if (rem_x >= 0) { sum -= row[rem_x]; --cnt; }
      }
    }
  };
  if (parallel && h >= 16u) {
    const uint32_t chunks = std::min<uint32_t>(8u, h);
    const uint32_t rows_per = (h + chunks - 1u) / chunks;
    dispatch_apply(chunks, q, ^(size_t c) {
      const uint32_t y0 = uint32_t(c) * rows_per;
      const uint32_t y1 = std::min(h, y0 + rows_per);
      if (y0 < y1) horiz_rows(y0, y1);
    });
  } else {
    horiz_rows(0u, h);
  }

  // WHY: vertical pass is sequential row-major sweeps over 64-column L1 strips.
  constexpr uint32_t kStripW = 64u;
  const uint32_t n_strips = (w + kStripW - 1u) / kStripW;
  auto vert_strip = [&](uint32_t s_idx) {
    const uint32_t x0 = s_idx * kStripW;
    const uint32_t cw = std::min(kStripW, w - x0);
    double col_sum[kStripW] = {};
    int cnt = 0;
    const int y_end = std::min<int>(ih - 1, r);
    for (int y = 0; y <= y_end; ++y) {
      const float* trow = tmp_ptr + size_t(y) * w + x0;
      for (uint32_t k = 0; k < cw; ++k) col_sum[k] += double(trow[k]);
      ++cnt;
    }
    for (int y = 0; y < ih; ++y) {
      const double inv_cnt = 1.0 / double(std::max(cnt, 1));
      float* drow = dst + size_t(y) * w + x0;
      for (uint32_t k = 0; k < cw; ++k) drow[k] = float(col_sum[k] * inv_cnt);
      const int add_y = y + r + 1;
      const int rem_y = y - r;
      if (add_y < ih) {
        const float* arow = tmp_ptr + size_t(add_y) * w + x0;
        for (uint32_t k = 0; k < cw; ++k) col_sum[k] += double(arow[k]);
        ++cnt;
      }
      if (rem_y >= 0) {
        const float* rrow = tmp_ptr + size_t(rem_y) * w + x0;
        for (uint32_t k = 0; k < cw; ++k) col_sum[k] -= double(rrow[k]);
        --cnt;
      }
    }
  };
  if (parallel && n_strips > 1u) {
    dispatch_apply(n_strips, q, ^(size_t s_idx) {
      vert_strip(uint32_t(s_idx));
    });
  } else {
    for (uint32_t s = 0; s < n_strips; ++s) vert_strip(s);
  }
}

/// O(N) He-Sun-Tang 3-channel RGB Color Guided Filter with reusable scratch buffers & GCD striping.
void guided_filter_rgb_f32(const float* guide_r,
                           const float* guide_g,
                           const float* guide_b,
                           const float* p,
                           float* out,
                           uint32_t w,
                           uint32_t h,
                           int radius,
                           float eps,
                           PostProcScratch& sc) {
  const size_t n = size_t(w) * h;
  sc.mr.resize(n); sc.mg.resize(n); sc.mb.resize(n); sc.mp.resize(n);
  sc.prod.resize(n);
  sc.crr.resize(n); sc.crg.resize(n); sc.crb.resize(n);
  sc.cgg.resize(n); sc.cgb.resize(n); sc.cbb.resize(n);
  sc.crp.resize(n); sc.cgp.resize(n); sc.cbp.resize(n);
  sc.ar.resize(n); sc.ag.resize(n); sc.ab.resize(n); sc.bval.resize(n);

  box_blur_f32(guide_r, sc.mr.data(), w, h, radius, sc.tmp);
  box_blur_f32(guide_g, sc.mg.data(), w, h, radius, sc.tmp);
  box_blur_f32(guide_b, sc.mb.data(), w, h, radius, sc.tmp);
  box_blur_f32(p, sc.mp.data(), w, h, radius, sc.tmp);

  auto blur_prod = [&](const float* a, const float* b, std::vector<float>& dst) {
    vDSP_vmul(a, 1, b, 1, sc.prod.data(), 1, n);
    box_blur_f32(sc.prod.data(), dst.data(), w, h, radius, sc.tmp);
  };
  blur_prod(guide_r, guide_r, sc.crr);
  blur_prod(guide_r, guide_g, sc.crg);
  blur_prod(guide_r, guide_b, sc.crb);
  blur_prod(guide_g, guide_g, sc.cgg);
  blur_prod(guide_g, guide_b, sc.cgb);
  blur_prod(guide_b, guide_b, sc.cbb);
  blur_prod(guide_r, p, sc.crp);
  blur_prod(guide_g, p, sc.cgp);
  blur_prod(guide_b, p, sc.cbp);

  const float *mr = sc.mr.data(), *mg = sc.mg.data(), *mb = sc.mb.data(), *mp = sc.mp.data();
  const float *crr = sc.crr.data(), *crg = sc.crg.data(), *crb = sc.crb.data();
  const float *cgg = sc.cgg.data(), *cgb = sc.cgb.data(), *cbb = sc.cbb.data();
  const float *crp = sc.crp.data(), *cgp = sc.cgp.data(), *cbp = sc.cbp.data();
  float *ar = sc.ar.data(), *ag = sc.ag.data(), *ab = sc.ab.data(), *bval = sc.bval.data();

  auto solve_range = [&](size_t i0, size_t i1) {
    for (size_t i = i0; i < i1; ++i) {
      const float vrr = crr[i] - mr[i] * mr[i] + eps;
      const float vrg = crg[i] - mr[i] * mg[i];
      const float vrb = crb[i] - mr[i] * mb[i];
      const float vgg = cgg[i] - mg[i] * mg[i] + eps;
      const float vgb = cgb[i] - mg[i] * mb[i];
      const float vbb = cbb[i] - mb[i] * mb[i] + eps;

      const float vrp = crp[i] - mr[i] * mp[i];
      const float vgp = cgp[i] - mg[i] * mp[i];
      const float vbp = cbp[i] - mb[i] * mp[i];

      const float i00 = vgg * vbb - vgb * vgb;
      const float i01 = vrb * vgb - vrg * vbb;
      const float i02 = vrg * vgb - vrb * vgg;
      const float i11 = vrr * vbb - vrb * vrb;
      const float i12 = vrb * vrg - vrr * vgb;
      const float i22 = vrr * vgg - vrg * vrg;
      const float det = vrr * i00 + vrg * i01 + vrb * i02;
      const float inv_det = (std::fabs(det) > 1e-12f) ? (1.0f / det) : 0.0f;

      const float a_r = (i00 * vrp + i01 * vgp + i02 * vbp) * inv_det;
      const float a_g = (i01 * vrp + i11 * vgp + i12 * vbp) * inv_det;
      const float a_b = (i02 * vrp + i12 * vgp + i22 * vbp) * inv_det;
      ar[i] = a_r;
      ag[i] = a_g;
      ab[i] = a_b;
      bval[i] = mp[i] - a_r * mr[i] - a_g * mg[i] - a_b * mb[i];
    }
  };
  const bool parallel = (n >= 65536u);
  dispatch_queue_t q = parallel ? dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0) : nullptr;
  if (parallel) {
    const size_t chunks = 8u;
    const size_t per = (n + chunks - 1u) / chunks;
    dispatch_apply(chunks, q, ^(size_t c) {
      const size_t i0 = c * per;
      const size_t i1 = std::min(n, i0 + per);
      if (i0 < i1) solve_range(i0, i1);
    });
  } else {
    solve_range(0u, n);
  }

  // WHY: mr/mg/mb/mp are dead after solve_range, so they are reused as mar/mag/mab/mbval.
  box_blur_f32(ar, sc.mr.data(), w, h, radius, sc.tmp);
  box_blur_f32(ag, sc.mg.data(), w, h, radius, sc.tmp);
  box_blur_f32(ab, sc.mb.data(), w, h, radius, sc.tmp);
  box_blur_f32(bval, sc.mp.data(), w, h, radius, sc.tmp);

  const float *mar = sc.mr.data(), *mag = sc.mg.data(), *mab = sc.mb.data(), *mbval = sc.mp.data();
  auto apply_range = [&](size_t i0, size_t i1) {
    for (size_t i = i0; i < i1; ++i) {
      out[i] = clamp01(mar[i] * guide_r[i] + mag[i] * guide_g[i] + mab[i] * guide_b[i] + mbval[i]);
    }
  };
  if (parallel) {
    const size_t chunks = 8u;
    const size_t per = (n + chunks - 1u) / chunks;
    dispatch_apply(chunks, q, ^(size_t c) {
      const size_t i0 = c * per;
      const size_t i1 = std::min(n, i0 + per);
      if (i0 < i1) apply_range(i0, i1);
    });
  } else {
    apply_range(0u, n);
  }
}

/// Fast confidence-weighted Joint Bilateral filter on 288->1024 boundary bands.
/// Precomputes spatial Gaussian LUT, confidence-weight LUT, and color-Gaussian LUT
/// (zero per-tap std::pow / std::exp) and parallelizes rows via GCD dispatch_apply.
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
                                   float conf_gamma,
                                   PostProcScratch& sc) {
  const size_t n = size_t(w) * h;
  sc.jbf_out.resize(n);
  std::memcpy(sc.jbf_out.data(), mask.data(), n * sizeof(float));
  sc.jbf_cw.resize(n);

  constexpr int kCwBins = 4096;
  std::array<float, kCwBins + 1> cw_lut;
  for (int k = 0; k <= kCwBins; ++k) {
    const float m = float(k) / float(kCwBins);
    cw_lut[k] = 0.08f + 0.92f * std::pow(std::fabs(2.0f * m - 1.0f), conf_gamma);
  }
  const float* mask_ptr = mask.data();
  float* cw_ptr = sc.jbf_cw.data();
  const float* cw_lut_ptr = cw_lut.data();

  const bool parallel = (n >= 65536u);
  dispatch_queue_t q = parallel ? dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0) : nullptr;
  auto fill_cw = [&](size_t i0, size_t i1) {
    for (size_t i = i0; i < i1; ++i) {
      const float m = clamp01(mask_ptr[i]);
      const float f = m * float(kCwBins);
      const int idx = std::min(kCwBins - 1, int(f));
      const float frac = f - float(idx);
      cw_ptr[i] = cw_lut_ptr[idx] + frac * (cw_lut_ptr[idx + 1] - cw_lut_ptr[idx]);
    }
  };
  if (parallel) {
    const size_t chunks = 8u;
    const size_t per = (n + chunks - 1u) / chunks;
    dispatch_apply(chunks, q, ^(size_t c) {
      const size_t i0 = c * per;
      const size_t i1 = std::min(n, i0 + per);
      if (i0 < i1) fill_cw(i0, i1);
    });
  } else {
    fill_cw(0u, n);
  }

  const float ic2 = -0.5f / std::max(sig_c * sig_c, 1e-6f);
  const float is2 = -0.5f / std::max(sig_s * sig_s, 1e-6f);
  const float d2_max = std::min(3.0f, 20.0f / std::max(-ic2, 1e-6f));
  constexpr int kColBins = 4096;
  const float d2_step = d2_max / float(kColBins);
  const float inv_d2_step = float(kColBins) / d2_max;
  std::array<float, kColBins + 1> color_lut;
  for (int k = 0; k < kColBins; ++k) {
    color_lut[k] = std::exp((float(k) * d2_step) * ic2);
  }
  color_lut[kColBins] = 0.0f;

  struct JbfTap {
    int dx;
    int dy;
    ptrdiff_t offset;
    float sw;
  };
  std::vector<JbfTap> taps;
  const int span = (2 * rad) / std::max(step, 1) + 1;
  taps.reserve(size_t(span) * span);
  for (int dy = -rad; dy <= rad; dy += step) {
    const float dy2 = float(dy * dy);
    for (int dx = -rad; dx <= rad; dx += step) {
      taps.push_back({dx, dy, ptrdiff_t(dy) * ptrdiff_t(w) + ptrdiff_t(dx),
                      std::exp((float(dx * dx) + dy2) * is2)});
    }
  }

  const int iw = int(w);
  const int ih = int(h);
  const float *gr_ptr = gr.data(), *gg_ptr = gg.data(), *gb_ptr = gb.data();
  const uint8_t* act_ptr = active.data();
  float* out_ptr = sc.jbf_out.data();
  const JbfTap* tap_ptr = taps.data();
  const size_t n_taps = taps.size();
  const float* col_lut_ptr = color_lut.data();

  auto process_rows = [&](int y0, int y1) {
    for (int y = y0; y < y1; ++y) {
      const bool y_interior = (y >= rad && y < ih - rad);
      const size_t row_base = size_t(y) * w;
      for (int x = 0; x < iw; ++x) {
        const size_t i = row_base + size_t(x);
        if (!act_ptr[i]) continue;
        const float r0 = gr_ptr[i], g0 = gg_ptr[i], b0 = gb_ptr[i];
        float num = 0.0f;
        float den = 0.0f;
        auto accum_tap = [&](size_t j, float sw) {
          const float dr = gr_ptr[j] - r0;
          const float dg = gg_ptr[j] - g0;
          const float db = gb_ptr[j] - b0;
          const float d2 = dr * dr + dg * dg + db * db;
          if (d2 >= d2_max) return;
          const float fidx = d2 * inv_d2_step;
          const int idx = std::min(kColBins - 1, int(fidx));
          const float frac = fidx - float(idx);
          const float cw_exp = col_lut_ptr[idx] + frac * (col_lut_ptr[idx + 1] - col_lut_ptr[idx]);
          const float wt = cw_ptr[j] * sw * cw_exp;
          num += wt * mask_ptr[j];
          den += wt;
        };
        if (y_interior && x >= rad && x < iw - rad) {
          for (size_t t = 0; t < n_taps; ++t) {
            accum_tap(size_t(ptrdiff_t(i) + tap_ptr[t].offset), tap_ptr[t].sw);
          }
        } else {
          for (size_t t = 0; t < n_taps; ++t) {
            const int yy = std::clamp(y + tap_ptr[t].dy, 0, ih - 1);
            const int xx = std::clamp(x + tap_ptr[t].dx, 0, iw - 1);
            accum_tap(size_t(yy) * w + size_t(xx), tap_ptr[t].sw);
          }
        }
        out_ptr[i] = num / std::max(den, 1e-8f);
      }
    }
  };
  if (parallel && ih >= 16) {
    const int chunks = std::min(8, ih);
    const int rows_per = (ih + chunks - 1) / chunks;
    dispatch_apply(size_t(chunks), q, ^(size_t c) {
      const int y0 = int(c) * rows_per;
      const int y1 = std::min(ih, y0 + rows_per);
      if (y0 < y1) process_rows(y0, y1);
    });
  } else {
    process_rows(0, ih);
  }
  mask.swap(sc.jbf_out);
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

  float *r_ptr = out_r.data(), *g_ptr = out_g.data(), *b_ptr = out_b.data();
  auto run_rows = [&](uint32_t dy0, uint32_t dy1) {
    for (uint32_t dy = dy0; dy < dy1; ++dy) {
      const uint32_t sy = std::min<uint32_t>(src_h - 1u, uint32_t((float(dy) + 0.5f) * sy_scale));
      const uint8_t* srow = px + size_t(sy) * src_w * channels;
      const size_t row_off = size_t(dy) * dst_w;
      for (uint32_t dx = 0; dx < dst_w; ++dx) {
        const uint32_t sx = std::min<uint32_t>(src_w - 1u, uint32_t((float(dx) + 0.5f) * sx_scale));
        const uint8_t* p = srow + size_t(sx) * channels;
        r_ptr[row_off + dx] = float(p[r_off]) * inv255;
        g_ptr[row_off + dx] = float(p[g_off]) * inv255;
        b_ptr[row_off + dx] = float(p[b_off]) * inv255;
      }
    }
  };
  if (n >= 65536u && dst_h >= 16u) {
    const uint32_t chunks = std::min<uint32_t>(8u, dst_h);
    const uint32_t per = (dst_h + chunks - 1u) / chunks;
    dispatch_apply(chunks, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t c) {
      const uint32_t dy0 = uint32_t(c) * per;
      const uint32_t dy1 = std::min(dst_h, dy0 + per);
      if (dy0 < dy1) run_rows(dy0, dy1);
    });
  } else {
    run_rows(0u, dst_h);
  }
}

/// Suppresses giant out-of-focus foreground silhouette domes in ai.hair that have
/// near-zero BiRefNet response and low local RGB gradient texture (unlike sharp crowd hair).
void suppress_oof_non_biref_hair_silhouettes(const std::vector<float>& gr,
                                            const std::vector<float>& gg,
                                            const std::vector<float>& gb,
                                            const std::vector<float>& biref_1024,
                                            std::vector<float>& mask_1024,
                                            PostProcScratch& sc) {
  const size_t N = size_t(kBiRefSize) * kBiRefSize;
  // WHY: 3x3 smoothed luma cancels high-ISO preview shot noise before measuring focus sharpness.
  sc.ar.resize(N);
  sc.ag.resize(N);
  float* luma = sc.ar.data();
  float* lsmooth = sc.ag.data();
  for (size_t i = 0; i < N; ++i) {
    luma[i] = 0.299f * gr[i] + 0.587f * gg[i] + 0.114f * gb[i];
  }
  box_blur_f32(luma, lsmooth, kBiRefSize, kBiRefSize, 2, sc.tmp);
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

/// Bilinearly resizes upright RGB/RGBA/BGRA u8 to planar [1, 3, 1008, 1008] FP16 in [-1, 1].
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

  std::vector<uint32_t> x0_lut(kSamImgSize), x1_lut(kSamImgSize);
  std::vector<float> fx_lut(kSamImgSize);
  for (uint32_t dx = 0; dx < kSamImgSize; ++dx) {
    const float sx = std::clamp((float(dx) + 0.5f) * scale_x - 0.5f, 0.0f, float(src_w - 1u));
    const uint32_t x0 = uint32_t(std::floor(sx));
    x0_lut[dx] = x0;
    x1_lut[dx] = std::min(x0 + 1u, src_w - 1u);
    fx_lut[dx] = sx - float(x0);
  }

  const uint32_t* x0_ptr = x0_lut.data();
  const uint32_t* x1_ptr = x1_lut.data();
  const float* fx_ptr = fx_lut.data();
  const uint32_t chunks = 8u;
  const uint32_t rows_per = (kSamImgSize + chunks - 1u) / chunks;
  dispatch_apply(chunks, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t c) {
    const uint32_t dy0 = uint32_t(c) * rows_per;
    const uint32_t dy1 = std::min(kSamImgSize, dy0 + rows_per);
    for (uint32_t dy = dy0; dy < dy1; ++dy) {
      const float sy = std::clamp((float(dy) + 0.5f) * scale_y - 0.5f, 0.0f, float(src_h - 1u));
      const uint32_t y0 = uint32_t(std::floor(sy));
      const uint32_t y1 = std::min(y0 + 1u, src_h - 1u);
      const float fy = sy - float(y0);
      const float wy0 = 1.0f - fy;
      const uint8_t* row0 = px + size_t(y0) * src_w * channels;
      const uint8_t* row1 = px + size_t(y1) * src_w * channels;
      const NSInteger row_off = NSInteger(dy) * sy_stride;
      for (uint32_t dx = 0; dx < kSamImgSize; ++dx) {
        const uint32_t x0 = x0_ptr[dx];
        const uint32_t x1 = x1_ptr[dx];
        const float fx = fx_ptr[dx];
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
  });
  return arr;
}

/// Bilinearly resizes upright RGB/RGBA/BGRA u8 to 1024x1024 32BGRA CVPixelBuffer for BiRefNet v2.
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

  const uint32_t* x0_ptr = x0_lut.data();
  const uint32_t* x1_ptr = x1_lut.data();
  const float* fx_ptr = fx_lut.data();
  const uint32_t chunks = 8u;
  const uint32_t rows_per = (kBiRefSize + chunks - 1u) / chunks;
  dispatch_apply(chunks, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t c) {
    const uint32_t dy0 = uint32_t(c) * rows_per;
    const uint32_t dy1 = std::min(kBiRefSize, dy0 + rows_per);
    for (uint32_t dy = dy0; dy < dy1; ++dy) {
      const float sy = std::clamp((float(dy) + 0.5f) * scale_y - 0.5f, 0.0f, float(src_h - 1u));
      const uint32_t y0 = uint32_t(std::floor(sy));
      const uint32_t y1 = std::min(y0 + 1u, src_h - 1u);
      const float fy = sy - float(y0);
      const float wy0 = 1.0f - fy;
      const uint8_t* row0 = px + size_t(y0) * src_w * channels;
      const uint8_t* row1 = px + size_t(y1) * src_w * channels;
      uint8_t* drow = dst_base + size_t(dy) * dst_bpr;
      for (uint32_t dx = 0; dx < kBiRefSize; ++dx) {
        const uint32_t x0 = x0_ptr[dx];
        const uint32_t x1 = x1_ptr[dx];
        const float fx = fx_ptr[dx];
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
  });

  CVPixelBufferUnlockBaseAddress(pb, 0);
  return pb;
}

/// Casts a [1, 32] Float32/Float16 MLMultiArray to a fresh [1, 32] Float16 MLMultiArray.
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

/// Unpacks [1, 256, H, W] FP16 FPN tensor into row-major [H*W, 256] L2-normalized FP32 matrix
/// for fast AMX cblas_sgemv cosine similarity queries.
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

  // WHY: per-frame spatial mean subtraction removes the ViT FPN scene/lighting anisotropy cone
  // WHY: that otherwise makes warm floodlit bricks & doors score >0.5 against any warm object
  // WHY: before L2-normalizing each 256-dim spatial feature vector.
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

/// Center-weighted RoI average prototype inside normalized box [x0, y0, x1, y1].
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
        // WHY: Gaussian center emphasis reduces background corner bleed inside rectangular boxes.
      const float w = std::exp(-1.5f * (dx * dx + dy * dy));
      const float* v = hwc.data() + (size_t(y) * W + size_t(x)) * kSamFpnC;
      for (uint32_t c = 0; c < kSamFpnC; ++c) out_proto[c] += w * v[c];
      wsum += w;
    }
  }
  if (wsum > 1e-8f) l2_normalize_256(out_proto);
}

/// Local 3x3 neighborhood prototype around normalized point (px, py).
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

/// Computes cosine similarity map [H * W] = hwc [H*W, 256] * proto [256] via AMX cblas_sgemv.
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

}  // namespace sam31_detail
}  // namespace bt
