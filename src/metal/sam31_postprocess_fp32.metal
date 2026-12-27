#include <metal_stdlib>
using namespace metal;

/// P20 B2 — SAM 3.1 postprocess compute kernels (Metal 4 FP32, shared Unified Memory).
/// Bit-faithful CPU parity: clamp/smoothstep/gate math mirrors the host reference.

struct Sam31JbfTapF32 {
  int dx;
  int dy;
  float sw;
};

static inline float s31_clamp01(float v) {
  return (v != v) ? 0.0f : precise::clamp(v, 0.0f, 1.0f);
}

static inline float s31_smoothstep(float e0, float e1, float x) {
  const float denom = e1 - e0;
  if (denom <= 1e-7f) return x >= e1 ? 1.0f : 0.0f;
  const float t = s31_clamp01((x - e0) / denom);
  return t * t * (3.0f - 2.0f * t);
}

// HW: FP16 detector logits [row_count, elem_count] -> fast sigmoid max-union reduction.
kernel void sam31_decode_union_f16(device const half* rows [[buffer(0)]],
                                   device float* dst [[buffer(1)]],
                                   constant uint& row_count [[buffer(2)]],
                                   constant uint& elem_count [[buffer(3)]],
                                   constant uint& reset [[buffer(4)]],
                                   uint gid [[thread_position_in_grid]]) {
  if (gid >= elem_count) return;
  float acc = reset != 0u ? 0.0f : dst[gid];
  for (uint r = 0; r < row_count; ++r) {
    const float x = float(rows[size_t(r) * size_t(elem_count) + gid]);
    const float c = precise::clamp(-x, -20.0f, 20.0f);
    const float s = 1.0f / (1.0f + precise::exp(c));
    acc = precise::max(acc, s);
  }
  dst[gid] = acc;
}

kernel void sam31_decode_union_f32(device const float* rows [[buffer(0)]],
                                   device float* dst [[buffer(1)]],
                                   constant uint& row_count [[buffer(2)]],
                                   constant uint& elem_count [[buffer(3)]],
                                   constant uint& reset [[buffer(4)]],
                                   uint gid [[thread_position_in_grid]]) {
  if (gid >= elem_count) return;
  float acc = reset != 0u ? 0.0f : dst[gid];
  for (uint r = 0; r < row_count; ++r) {
    const float x = rows[size_t(r) * size_t(elem_count) + gid];
    const float c = precise::clamp(-x, -20.0f, 20.0f);
    const float s = 1.0f / (1.0f + precise::exp(c));
    acc = precise::max(acc, s);
  }
  dst[gid] = acc;
}

// HW: 288x288 separable min/max edge band: horizontal pass then vertical pass.
kernel void sam31_edge_row_minmax_f32(device const float* src [[buffer(0)]],
                                      device float* rmin [[buffer(1)]],
                                      device float* rmax [[buffer(2)]],
                                      constant uint& w [[buffer(3)]],
                                      constant uint& h [[buffer(4)]],
                                      constant uint& rad [[buffer(5)]],
                                      uint gid [[thread_position_in_grid]]) {
  if (gid >= w * h) return;
  const uint x = gid % w;
  const uint y = gid / w;
  device const float* row = src + size_t(y) * size_t(w);
  const uint x0 = x > rad ? (x - rad) : 0u;
  const uint x1 = min(w - 1u, x + rad);
  float mn = 1.0f;
  float mx = 0.0f;
  for (uint xx = x0; xx <= x1; ++xx) {
    const float v = row[xx];
    mn = precise::min(mn, v);
    mx = precise::max(mx, v);
  }
  rmin[gid] = mn;
  rmax[gid] = mx;
}

kernel void sam31_edge_band_f32(device const float* rmin [[buffer(0)]],
                                device const float* rmax [[buffer(1)]],
                                device uchar* edge [[buffer(2)]],
                                constant uint& w [[buffer(3)]],
                                constant uint& h [[buffer(4)]],
                                constant uint& rad [[buffer(5)]],
                                constant float& thresh [[buffer(6)]],
                                uint gid [[thread_position_in_grid]]) {
  if (gid >= w * h) return;
  const uint x = gid % w;
  const uint y = gid / w;
  const uint y0 = y > rad ? (y - rad) : 0u;
  const uint y1 = min(h - 1u, y + rad);
  float mn = 1.0f;
  float mx = 0.0f;
  for (uint yy = y0; yy <= y1; ++yy) {
    mn = precise::min(mn, rmin[size_t(yy) * size_t(w) + x]);
    mx = precise::max(mx, rmax[size_t(yy) * size_t(w) + x]);
  }
  edge[gid] = (mx - mn) > thresh ? uchar(1) : uchar(0);
}

kernel void sam31_active_upsample_u8(device const uchar* edge [[buffer(0)]],
                                     device uchar* active [[buffer(1)]],
                                     constant uint& src_size [[buffer(2)]],
                                     constant uint& dst_w [[buffer(3)]],
                                     constant uint& dst_h [[buffer(4)]],
                                     uint gid [[thread_position_in_grid]]) {
  if (gid >= dst_w * dst_h) return;
  const uint x = gid % dst_w;
  const uint y = gid / dst_w;
  const uint sy = min(src_size - 1u, uint((float(y) + 0.5f) * float(src_size) / float(dst_h)));
  const uint sx = min(src_size - 1u, uint((float(x) + 0.5f) * float(src_size) / float(dst_w)));
  active[gid] = edge[size_t(sy) * size_t(src_size) + sx];
}

// HW: separable box blur (clamped window, direct sum).
kernel void sam31_box_blur_h_f32(device const float* src [[buffer(0)]],
                                 device float* dst [[buffer(1)]],
                                 constant uint& w [[buffer(2)]],
                                 constant uint& h [[buffer(3)]],
                                 constant uint& radius [[buffer(4)]],
                                 uint gid [[thread_position_in_grid]]) {
  if (gid >= w * h) return;
  const uint x = gid % w;
  const uint y = gid / w;
  const uint x0 = x > radius ? (x - radius) : 0u;
  const uint x1 = min(w - 1u, x + radius);
  device const float* row = src + size_t(y) * size_t(w);
  float sum = 0.0f;
  for (uint xx = x0; xx <= x1; ++xx) sum += row[xx];
  dst[gid] = sum / float(x1 - x0 + 1u);
}

kernel void sam31_box_blur_v_f32(device const float* src [[buffer(0)]],
                                 device float* dst [[buffer(1)]],
                                 constant uint& w [[buffer(2)]],
                                 constant uint& h [[buffer(3)]],
                                 constant uint& radius [[buffer(4)]],
                                 uint gid [[thread_position_in_grid]]) {
  if (gid >= w * h) return;
  const uint x = gid % w;
  const uint y = gid / w;
  const uint y0 = y > radius ? (y - radius) : 0u;
  const uint y1 = min(h - 1u, y + radius);
  float sum = 0.0f;
  for (uint yy = y0; yy <= y1; ++yy) sum += src[size_t(yy) * size_t(w) + x];
  dst[gid] = sum / float(y1 - y0 + 1u);
}

// HW: fused elementwise product + horizontal box mean (guided-filter moment pass).
kernel void sam31_mul_blur_h_f32(device const float* a [[buffer(0)]],
                                 device const float* b [[buffer(1)]],
                                 device float* dst [[buffer(2)]],
                                 constant uint& w [[buffer(3)]],
                                 constant uint& h [[buffer(4)]],
                                 constant uint& radius [[buffer(5)]],
                                 uint gid [[thread_position_in_grid]]) {
  if (gid >= w * h) return;
  const uint x = gid % w;
  const uint y = gid / w;
  const uint x0 = x > radius ? (x - radius) : 0u;
  const uint x1 = min(w - 1u, x + radius);
  const size_t base = size_t(y) * size_t(w);
  float sum = 0.0f;
  for (uint xx = x0; xx <= x1; ++xx) sum += a[base + xx] * b[base + xx];
  dst[gid] = sum / float(x1 - x0 + 1u);
}

// HW: He-Sun-Tang 3-channel guided filter: per-pixel 3x3 range solve.
kernel void sam31_guided_solve_f32(device const float* mr [[buffer(0)]],
                                   device const float* mg [[buffer(1)]],
                                   device const float* mb [[buffer(2)]],
                                   device const float* mp [[buffer(3)]],
                                   device const float* crr [[buffer(4)]],
                                   device const float* crg [[buffer(5)]],
                                   device const float* crb [[buffer(6)]],
                                   device const float* cgg [[buffer(7)]],
                                   device const float* cgb [[buffer(8)]],
                                   device const float* cbb [[buffer(9)]],
                                   device const float* crp [[buffer(10)]],
                                   device const float* cgp [[buffer(11)]],
                                   device const float* cbp [[buffer(12)]],
                                   device float* ar [[buffer(13)]],
                                   device float* ag [[buffer(14)]],
                                   device float* ab [[buffer(15)]],
                                   device float* bval [[buffer(16)]],
                                   constant float& eps [[buffer(17)]],
                                   constant uint& n [[buffer(18)]],
                                   uint gid [[thread_position_in_grid]]) {
  if (gid >= n) return;
  const float vrr = crr[gid] - mr[gid] * mr[gid] + eps;
  const float vrg = crg[gid] - mr[gid] * mg[gid];
  const float vrb = crb[gid] - mr[gid] * mb[gid];
  const float vgg = cgg[gid] - mg[gid] * mg[gid] + eps;
  const float vgb = cgb[gid] - mg[gid] * mb[gid];
  const float vbb = cbb[gid] - mb[gid] * mb[gid] + eps;
  const float vrp = crp[gid] - mr[gid] * mp[gid];
  const float vgp = cgp[gid] - mg[gid] * mp[gid];
  const float vbp = cbp[gid] - mb[gid] * mp[gid];

  const float i00 = vgg * vbb - vgb * vgb;
  const float i01 = vrb * vgb - vrg * vbb;
  const float i02 = vrg * vgb - vrb * vgg;
  const float i11 = vrr * vbb - vrb * vrb;
  const float i12 = vrb * vrg - vrr * vgb;
  const float i22 = vrr * vgg - vrg * vrg;
  const float det = vrr * i00 + vrg * i01 + vrb * i02;
  const float inv_det = precise::fabs(det) > 1e-12f ? (1.0f / det) : 0.0f;

  const float a_r = (i00 * vrp + i01 * vgp + i02 * vbp) * inv_det;
  const float a_g = (i01 * vrp + i11 * vgp + i12 * vbp) * inv_det;
  const float a_b = (i02 * vrp + i12 * vgp + i22 * vbp) * inv_det;
  ar[gid] = a_r;
  ag[gid] = a_g;
  ab[gid] = a_b;
  bval[gid] = mp[gid] - a_r * mr[gid] - a_g * mg[gid] - a_b * mb[gid];
}

kernel void sam31_guided_apply_f32(device const float* mar [[buffer(0)]],
                                   device const float* mag [[buffer(1)]],
                                   device const float* mab [[buffer(2)]],
                                   device const float* mbval [[buffer(3)]],
                                   device const float* gr [[buffer(4)]],
                                   device const float* gg [[buffer(5)]],
                                   device const float* gb [[buffer(6)]],
                                   device float* out [[buffer(7)]],
                                   constant uint& n [[buffer(8)]],
                                   uint gid [[thread_position_in_grid]]) {
  if (gid >= n) return;
  out[gid] = s31_clamp01(mar[gid] * gr[gid] + mag[gid] * gg[gid] + mab[gid] * gb[gid] + mbval[gid]);
}

kernel void sam31_jbf_cw_fill_f32(device const float* mask [[buffer(0)]],
                                  device float* cw [[buffer(1)]],
                                  device const float* cw_lut [[buffer(2)]],
                                  constant uint& n [[buffer(3)]],
                                  constant uint& bins [[buffer(4)]],
                                  uint gid [[thread_position_in_grid]]) {
  if (gid >= n) return;
  const float m = s31_clamp01(mask[gid]);
  const float f = m * float(bins);
  const int idx = min(int(bins) - 1, int(f));
  const float frac = f - float(idx);
  cw[gid] = cw_lut[idx] + frac * (cw_lut[idx + 1] - cw_lut[idx]);
}

kernel void sam31_jbf_band_f32(device const float* gr [[buffer(0)]],
                               device const float* gg [[buffer(1)]],
                               device const float* gb [[buffer(2)]],
                               device const float* mask [[buffer(3)]],
                               device const float* cw [[buffer(4)]],
                               device const uchar* active [[buffer(5)]],
                               device const Sam31JbfTapF32* taps [[buffer(6)]],
                               device const float* col_lut [[buffer(7)]],
                               device float* dst [[buffer(8)]],
                               constant uint& w [[buffer(9)]],
                               constant uint& h [[buffer(10)]],
                               constant uint& n_taps [[buffer(11)]],
                               constant uint& col_bins [[buffer(12)]],
                               constant float& d2_max [[buffer(13)]],
                               constant float& inv_d2_step [[buffer(14)]],
                               uint gid [[thread_position_in_grid]]) {
  if (gid >= w * h) return;
  const float m0 = mask[gid];
  if (active[gid] == 0u) {
    dst[gid] = m0;
    return;
  }
  const int x = int(gid % w);
  const int y = int(gid / w);
  const float r0 = gr[gid];
  const float g0 = gg[gid];
  const float b0 = gb[gid];
  float num = 0.0f;
  float den = 0.0f;
  for (uint t = 0; t < n_taps; ++t) {
    const int dx = taps[t].dx;
    const int dy = taps[t].dy;
    const float sw = taps[t].sw;
    const int xx = clamp(x + dx, 0, int(w) - 1);
    const int yy = clamp(y + dy, 0, int(h) - 1);
    const size_t j = size_t(yy) * size_t(w) + size_t(xx);
    const float dr = gr[j] - r0;
    const float dg = gg[j] - g0;
    const float db = gb[j] - b0;
    const float d2 = dr * dr + dg * dg + db * db;
    if (d2 >= d2_max) continue;
    const float fidx = d2 * inv_d2_step;
    const int idx = min(int(col_bins) - 1, int(fidx));
    const float frac = fidx - float(idx);
    const float cw_exp = col_lut[idx] + frac * (col_lut[idx + 1] - col_lut[idx]);
    const float wt = cw[j] * sw * cw_exp;
    num += wt * mask[j];
    den += wt;
  }
  dst[gid] = num / precise::max(den, 1e-8f);
}

kernel void sam31_gate_blend_f32(device const float* refined [[buffer(0)]],
                                 device const float* support [[buffer(1)]],
                                 device float* dst [[buffer(2)]],
                                 constant uint& n [[buffer(3)]],
                                 uint gid [[thread_position_in_grid]]) {
  if (gid >= n) return;
  const float sup_gate = s31_smoothstep(0.12f, 0.34f, support[gid]);
  const float v = refined[gid] * sup_gate;
  dst[gid] = s31_clamp01((v - 0.15f) / 0.65f);
}

kernel void sam31_clamp_affine_f32(device float* data [[buffer(0)]],
                                   constant float& offset [[buffer(1)]],
                                   constant float& scale [[buffer(2)]],
                                   constant uint& n [[buffer(3)]],
                                   uint gid [[thread_position_in_grid]]) {
  if (gid >= n) return;
  data[gid] = s31_clamp01((data[gid] - offset) / scale);
}

kernel void sam31_invert_clamp_f32(device float* data [[buffer(0)]],
                                   constant uint& invert [[buffer(1)]],
                                   constant uint& n [[buffer(2)]],
                                   uint gid [[thread_position_in_grid]]) {
  if (gid >= n) return;
  const float v = invert != 0u ? (1.0f - data[gid]) : data[gid];
  data[gid] = s31_clamp01(v);
}

kernel void sam31_resample_bilinear_f32(device const float* src [[buffer(0)]],
                                        device float* dst [[buffer(1)]],
                                        constant uint& sw [[buffer(2)]],
                                        constant uint& sh [[buffer(3)]],
                                        constant uint& dw [[buffer(4)]],
                                        constant uint& dh [[buffer(5)]],
                                        uint gid [[thread_position_in_grid]]) {
  if (gid >= dw * dh) return;
  const uint dx = gid % dw;
  const uint dy = gid / dw;
  const float sx_scale = float(sw) / float(dw);
  const float sy_scale = float(sh) / float(dh);
  const float sx = precise::clamp((float(dx) + 0.5f) * sx_scale - 0.5f, 0.0f, float(sw - 1u));
  const float sy = precise::clamp((float(dy) + 0.5f) * sy_scale - 0.5f, 0.0f, float(sh - 1u));
  const uint x0 = uint(precise::floor(sx));
  const uint x1 = min(x0 + 1u, sw - 1u);
  const float fx = sx - float(x0);
  const uint y0 = uint(precise::floor(sy));
  const uint y1 = min(y0 + 1u, sh - 1u);
  const float fy = sy - float(y0);
  device const float* row0 = src + size_t(y0) * size_t(sw);
  device const float* row1 = src + size_t(y1) * size_t(sw);
  const float top = row0[x0] + fx * (row0[x1] - row0[x0]);
  const float bot = row1[x0] + fx * (row1[x1] - row1[x0]);
  dst[gid] = precise::clamp(top + fy * (bot - top), 0.0f, 1.0f);
}

// HW: fused bilinear resample + EXIF upright->sensor orientation rotate.
kernel void sam31_resize_rotate_f32(device const float* src [[buffer(0)]],
                                    device float* dst [[buffer(1)]],
                                    constant uint& sw [[buffer(2)]],
                                    constant uint& sh [[buffer(3)]],
                                    constant uint& uw [[buffer(4)]],
                                    constant uint& uh [[buffer(5)]],
                                    constant uint& sensor_w [[buffer(6)]],
                                    constant uint& sensor_h [[buffer(7)]],
                                    constant uint& exif [[buffer(8)]],
                                    uint gid [[thread_position_in_grid]]) {
  if (gid >= sensor_w * sensor_h) return;
  const uint sx = gid % sensor_w;
  const uint sy = gid / sensor_w;
  uint ux = sx;
  uint uy = sy;
  if (exif == 3u) {
    ux = uw - 1u - sx;
    uy = uh - 1u - sy;
  } else if (exif == 6u) {
    ux = uw - 1u - sy;
    uy = sx;
  } else if (exif == 8u) {
    ux = sy;
    uy = uh - 1u - sx;
  }
  const float sx_scale = float(sw) / float(uw);
  const float sy_scale = float(sh) / float(uh);
  const float fx_pos = precise::clamp((float(ux) + 0.5f) * sx_scale - 0.5f, 0.0f, float(sw - 1u));
  const float fy_pos = precise::clamp((float(uy) + 0.5f) * sy_scale - 0.5f, 0.0f, float(sh - 1u));
  const uint x0 = uint(precise::floor(fx_pos));
  const uint x1 = min(x0 + 1u, sw - 1u);
  const float fx = fx_pos - float(x0);
  const uint y0 = uint(precise::floor(fy_pos));
  const uint y1 = min(y0 + 1u, sh - 1u);
  const float fy = fy_pos - float(y0);
  device const float* row0 = src + size_t(y0) * size_t(sw);
  device const float* row1 = src + size_t(y1) * size_t(sw);
  const float top = row0[x0] + fx * (row0[x1] - row0[x0]);
  const float bot = row1[x0] + fx * (row1[x1] - row1[x0]);
  dst[gid] = precise::clamp(top + fy * (bot - top), 0.0f, 1.0f);
}

// HW: BiRefNet alpha + SAM person core union (subject / background modes).
kernel void sam31_biref_union_f32(device const float* br [[buffer(0)]],
                                  device const float* sam_up [[buffer(1)]],
                                  device float* dst [[buffer(2)]],
                                  constant uint& n [[buffer(3)]],
                                  constant uint& invert_bg [[buffer(4)]],
                                  uint gid [[thread_position_in_grid]]) {
  if (gid >= n) return;
  const float sam_core = s31_smoothstep(0.55f, 0.85f, sam_up[gid]);
  const float subj = precise::max(br[gid], sam_core);
  dst[gid] = invert_bg != 0u ? (1.0f - subj) : subj;
}
