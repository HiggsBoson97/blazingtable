#define BT_DEFINE_FUSED_KERNELS 1
#include "pointwise_math.h"

// =============================================================================
// Blazingtable v0.9.4 — Pure FP32 Scene-Linear P0 Metal 4 Kernels
// Zero FP16 quantization, zero early [0,1] clamping before view transform,
// full multi-instance blendop v14 (drawn + JzAzBz parametric + raster masks),
// precompiled function-constant graph fusion, and explicit atomic GPU NaN/Inf audit.
// =============================================================================

static inline uint cfa_col(uint x, uint y, uint pat) {
  const uint idx = ((y & 1u) << 1) | (x & 1u);
  constexpr uint lut[4][4] = {
      {0, 1, 1, 2},
      {2, 1, 1, 0},
      {1, 0, 2, 1},
      {1, 2, 0, 1},
  };
  return lut[pat & 3u][idx];
}

static inline float sqf(float x) { return x * x; }

// =============================================================================
// 1. PURE FP32 SINGLE-PASS SRAM EXACT RCD DEMOSAIC (4-array 16B/px, ZERO FP16!)
//    16x16 core (256 threads = 8 M4 SIMD groups), 32x32 tile -> 16.0 KB SRAM (2x occupancy).
//    Preserves full 24-bit FP32 mantissa from uint16 sensor to scene-linear float4!
// =============================================================================
kernel void rawprepare_rcd_singlepass_sram_f4(device const ushort* raw_in [[buffer(0)]],
                                              device float4* rgb_out [[buffer(1)]],
                                              constant RawPrepFP32Uniforms& u [[buffer(2)]],
                                              uint2 tid [[thread_position_in_threadgroup]],
                                              uint2 tgid [[threadgroup_position_in_grid]]) {
  constexpr int CW = 16;
  constexpr int CH = 8;
  constexpr int TW = CW + 16;   // 32
  constexpr int TH = CH + 16;   // 24
  constexpr int TN = TW * TH;   // 768
  constexpr uint TGS = uint(CW * CH);  // 128
  threadgroup float cfa[TN];
  threadgroup float vh[TN];
  threadgroup float rgb1[TN];
  threadgroup float tmp[TN];

  const int core_x = int(tgid.x * uint(CW));
  const int core_y = int(tgid.y * uint(CH));
  const int bx = core_x - 8;
  const int by = core_y - 8;
  const int W = int(u.out_width);
  const int H = int(u.out_height);
  const uint pat = u.cfa_pattern;
  const uint rb_par = ((pat & 3u) >> 1u) & 1u;
  const uint ltid = tid.y * uint(CW) + tid.x;

  if (bx >= 0 && bx + TW <= W && by >= 0 && by + TH <= H) {
    const int lx = int(ltid & 31u);
    const int ly0 = int(ltid >> 5);
    const uint sx = uint(bx + lx) + u.crop_left;
    const uint sy0 = uint(by + ly0) + u.crop_top;
    const uint q = ((uint(by + ly0) & 1u) << 1) | (uint(bx + lx) & 1u);
    const float bl = u.black[q];
    const float inv_rng = 1.0f / max(u.white - bl, 1.0f);
    const uint ch = cfa_col(uint(bx + lx), uint(by + ly0), pat);
    const float wb = (ch == 0u) ? u.wb_mul.x : ((ch == 2u) ? u.wb_mul.z : u.wb_mul.y);
    const float scale = inv_rng * wb;
    const bool is_g = (ch == 1u);
    for (uint i = 0u; i < 6u; ++i) {
      const uint k = ltid + i * 128u;
      float v = (float(raw_in[(sy0 + i * 4u) * u.raw_width + sx]) - bl) * scale;
      if (u.hl_enabled) v = min(v, u.hl_clip);
      const float val = max(v, 0.0f) * u.rcd_inv_scale;
      cfa[k] = val;
      rgb1[k] = is_g ? val : 0.0f;
      vh[k] = 0.5f;
    }
  } else {
    for (uint k = ltid; k < uint(TN); k += TGS) {
      const int lx = int(k % uint(TW));
      const int ly = int(k / uint(TW));
      int gx = bx + lx;
      int gy = by + ly;
      if (gx < 0) gx = -gx;
      else if (gx >= W) gx = 2 * (W - 1) - gx;
      if (gy < 0) gy = -gy;
      else if (gy >= H) gy = 2 * (H - 1) - gy;
      gx = clamp(gx, 0, W - 1);
      gy = clamp(gy, 0, H - 1);

      const uint sx = uint(gx) + u.crop_left;
      const uint sy = uint(gy) + u.crop_top;
      const float raw_val = float(raw_in[sy * u.raw_width + sx]);
      const uint q = ((uint(gy) & 1u) << 1) | (uint(gx) & 1u);
      const float bl = u.black[q];
      float v = (raw_val - bl) / max(u.white - bl, 1.0f);
      const uint ch = cfa_col(uint(gx), uint(gy), pat);
      const float wb = (ch == 0u) ? u.wb_mul.x : ((ch == 2u) ? u.wb_mul.z : u.wb_mul.y);
      v *= wb;
      if (u.hl_enabled) v = min(v, u.hl_clip);
      const float val = max(v, 0.0f) * u.rcd_inv_scale;

      cfa[k] = val;
      rgb1[k] = (ch == 1u) ? val : 0.0f;
      vh[k] = 0.5f;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Step 1: Exact RCD LPF on [1..TW-2, 1..TH-2] -> tmp[]
  constexpr uint kLpfW = uint(TW - 2);
  constexpr uint kLpfN = kLpfW * uint(TH - 2);
  for (uint k = ltid; k < kLpfN; k += TGS) {
    const int lx = int(k % kLpfW) + 1;
    const int ly = int(k / kLpfW) + 1;
    const int o = ly * TW + lx;
    tmp[o] = cfa[o]
           + 0.5f * (cfa[o - TW] + cfa[o + TW] + cfa[o - 1] + cfa[o + 1])
           + 0.25f * (cfa[o - TW - 1] + cfa[o - TW + 1] + cfa[o + TW - 1] + cfa[o + TW + 1]);
  }

  // Step 2: Exact RCD VH_dir on [4..TW-5, 4..TH-5] -> vh[] (independent of Step 1!)
  constexpr float eps = 1e-5f;
  constexpr float epssq = 1e-10f;
  constexpr uint kDirW = uint(TW - 8);
  constexpr uint kDirN = kDirW * uint(TH - 8);
  for (uint k = ltid; k < kDirN; k += TGS) {
    const int lx = int(k % kDirW) + 4;
    const int ly = int(k / kDirW) + 4;
    const int o = ly * TW + lx;
    auto vd = [&](int p) -> float {
      return sqf(cfa[p - 3 * TW] - cfa[p - TW] - cfa[p + TW] + cfa[p + 3 * TW]
                 - 3.0f * (cfa[p - 2 * TW] + cfa[p + 2 * TW]) + 6.0f * cfa[p]);
    };
    auto hd = [&](int p) -> float {
      return sqf(cfa[p - 3] - cfa[p - 1] - cfa[p + 1] + cfa[p + 3]
                 - 3.0f * (cfa[p - 2] + cfa[p + 2]) + 6.0f * cfa[p]);
    };
    const float V_Stat = max(epssq, vd(o - TW) + vd(o) + vd(o + TW));
    const float H_Stat = max(epssq, hd(o - 1) + hd(o) + hd(o + 1));
    vh[o] = V_Stat / (V_Stat + H_Stat);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Step 3: Exact RCD Green at R/B sites ONLY on [4..TW-5, 4..TH-5] -> rgb1[]
  constexpr uint kRbW3 = kDirW / 2u;
  constexpr uint kRbN3 = kRbW3 * uint(TH - 8);
  for (uint k = ltid; k < kRbN3; k += TGS) {
    const int ly = int(k / kRbW3) + 4;
    const int lx = 4 + int(k % kRbW3) * 2 + int((uint(ly) ^ rb_par) & 1u);
    const int o = ly * TW + lx;
    const int w2 = 2 * TW, w3 = 3 * TW, w4 = 4 * TW;
    const float vhc = vh[o];
    const float vhn = 0.25f * (vh[o - TW - 1] + vh[o - TW + 1] + vh[o + TW - 1] + vh[o + TW + 1]);
    const float vhd = (fabs(0.5f - vhc) < fabs(0.5f - vhn)) ? vhn : vhc;
    const float lfpi = tmp[o];
    const float cfai = cfa[o];
    const float N_Grad = eps + fabs(cfa[o - TW] - cfa[o + TW]) + fabs(cfai - cfa[o - w2]) + fabs(cfa[o - TW] - cfa[o - w3]) + fabs(cfa[o - w2] - cfa[o - w4]);
    const float S_Grad = eps + fabs(cfa[o + TW] - cfa[o - TW]) + fabs(cfai - cfa[o + w2]) + fabs(cfa[o + TW] - cfa[o + w3]) + fabs(cfa[o + w2] - cfa[o + w4]);
    const float W_Grad = eps + fabs(cfa[o - 1] - cfa[o + 1]) + fabs(cfai - cfa[o - 2]) + fabs(cfa[o - 1] - cfa[o - 3]) + fabs(cfa[o - 2] - cfa[o - 4]);
    const float E_Grad = eps + fabs(cfa[o + 1] - cfa[o - 1]) + fabs(cfai - cfa[o + 2]) + fabs(cfa[o + 1] - cfa[o + 3]) + fabs(cfa[o + 2] - cfa[o + 4]);
    const float N_Est = cfa[o - TW] * (lfpi + lfpi) / (eps + lfpi + tmp[o - w2]);
    const float S_Est = cfa[o + TW] * (lfpi + lfpi) / (eps + lfpi + tmp[o + w2]);
    const float W_Est = cfa[o - 1]  * (lfpi + lfpi) / (eps + lfpi + tmp[o - 2]);
    const float E_Est = cfa[o + 1]  * (lfpi + lfpi) / (eps + lfpi + tmp[o + 2]);
    const float V_Est = (S_Grad * N_Est + N_Grad * S_Est) / (N_Grad + S_Grad);
    const float H_Est = (W_Grad * E_Est + E_Grad * W_Est) / (E_Grad + W_Grad);
    rgb1[o] = max(0.0f, mix(V_Est, H_Est, clamp(vhd, 0.0f, 1.0f)));
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Step 4.0: Exact RCD odd-column P/Q diagonal high-pass diff on [3..TW-4, 3..TH-4]
  // Pack P_diff into odd column tmp[o] and Q_diff into even column tmp[o - 1].
  constexpr uint kPqCols = uint(TW - 6) / 2u;  // 13 for TW=32
  constexpr uint kPqRows = uint(TH - 6);       // 26 for TH=32
  constexpr uint kPqN = kPqCols * kPqRows;
  for (uint k = ltid; k < kPqN; k += TGS) {
    const int lx = 3 + int((k % kPqCols) * 2u);
    const int ly = 3 + int(k / kPqCols);
    const int o = ly * TW + lx;
    const int w2 = 2 * TW, w3 = 3 * TW;
    tmp[o] = sqf((cfa[o - w3 - 3] - cfa[o - TW - 1] - cfa[o + TW + 1] + cfa[o + w3 + 3])
                 - 3.0f * (cfa[o - w2 - 2] + cfa[o + w2 + 2]) + 6.0f * cfa[o]);
    tmp[o - 1] = sqf((cfa[o - w3 + 3] - cfa[o - TW + 1] - cfa[o + TW - 1] + cfa[o + w3 - 3])
                     - 3.0f * (cfa[o - w2 + 2] + cfa[o + w2 - 2]) + 6.0f * cfa[o]);
  }
  if (ltid < kPqRows) {
    const int ly = 3 + int(ltid);
    tmp[ly * TW + (TW - 4)] = 0.0f;  // match original tmpB[TW - 3] == 0.0f
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Step 4.1: Exact RCD PQ_dir at R/B sites on [4..TW-5, 4..TH-5] -> tmp[ly * TW + (lx ^ 1)]
  constexpr uint kMaxPqPerThr = (kRbN3 + TGS - 1u) / TGS;
  float pq_val[kMaxPqPerThr];
  int pq_dst[kMaxPqPerThr];
  for (uint p = 0u; p < kMaxPqPerThr; ++p) {
    const uint k = ltid + p * TGS;
    if (k < kRbN3) {
      const int ly = int(k / kRbW3) + 4;
      const int lx = 4 + int(k % kRbW3) * 2 + int((uint(ly) ^ rb_par) & 1u);
      const int o_c = ly * TW + (lx | 1);
      const int o_u0 = (ly - 1) * TW + (((lx - 1) & ~1) | 1);
      const int o_u1 = o_u0 + 2;
      const int o_d0 = (ly + 1) * TW + (((lx - 1) & ~1) | 1);
      const int o_d1 = o_d0 + 2;
      const float P_Stat = max(epssq, tmp[o_u0] + tmp[o_c] + tmp[o_d1]);
      const float Q_Stat = max(epssq, tmp[o_u1 - 1] + tmp[o_c - 1] + tmp[o_d0 - 1]);
      pq_val[p] = P_Stat / (P_Stat + Q_Stat);
      pq_dst[p] = ly * TW + (lx ^ 1);
    } else {
      pq_dst[p] = -1;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint p = 0u; p < kMaxPqPerThr; ++p) {
    if (pq_dst[p] >= 0) tmp[pq_dst[p]] = pq_val[p];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Step 4.2: Opposite R/B at B/R sites on [5..TW-6, 5..TH-6] -> tmp[o] (R/B slots!)
  constexpr uint kRbW42 = uint(TW - 10) / 2u;
  constexpr uint kRbN42 = kRbW42 * uint(TH - 10);
  for (uint k = ltid; k < kRbN42; k += TGS) {
    const int ly = int(k / kRbW42) + 5;
    const int lx = 5 + int(k % kRbW42) * 2 + int((uint(ly) ^ rb_par ^ 1u) & 1u);
    const int o = ly * TW + lx;
    const int w2 = 2 * TW, w3 = 3 * TW;
    const float pqc = tmp[ly * TW + (lx ^ 1)];
    const float pqn = 0.25f * (tmp[(ly - 1) * TW + ((lx - 1) ^ 1)]
                             + tmp[(ly - 1) * TW + ((lx + 1) ^ 1)]
                             + tmp[(ly + 1) * TW + ((lx - 1) ^ 1)]
                             + tmp[(ly + 1) * TW + ((lx + 1) ^ 1)]);
    const float pqd = (fabs(0.5f - pqc) < fabs(0.5f - pqn)) ? pqn : pqc;
    const float g = rgb1[o];
    const float NW = cfa[o - TW - 1] - rgb1[o - TW - 1];
    const float SE = cfa[o + TW + 1] - rgb1[o + TW + 1];
    const float NE = cfa[o - TW + 1] - rgb1[o - TW + 1];
    const float SW = cfa[o + TW - 1] - rgb1[o + TW - 1];
    const float NW_G = eps + fabs(cfa[o - TW - 1] - cfa[o + TW + 1]) + fabs(cfa[o - TW - 1] - cfa[o - w3 - 3]) + fabs(g - rgb1[o - w2 - 2]);
    const float SE_G = eps + fabs(cfa[o - TW - 1] - cfa[o + TW + 1]) + fabs(cfa[o + TW + 1] - cfa[o + w3 + 3]) + fabs(g - rgb1[o + w2 + 2]);
    const float NE_G = eps + fabs(cfa[o - TW + 1] - cfa[o + TW - 1]) + fabs(cfa[o - TW + 1] - cfa[o - w3 + 3]) + fabs(g - rgb1[o - w2 + 2]);
    const float SW_G = eps + fabs(cfa[o - TW + 1] - cfa[o + TW - 1]) + fabs(cfa[o + TW - 1] - cfa[o + w3 - 3]) + fabs(g - rgb1[o + w2 - 2]);
    const float P_Est = (SE_G * NW + NW_G * SE) / (NW_G + SE_G);
    const float Q_Est = (SW_G * NE + NE_G * SW) / (NE_G + SW_G);
    tmp[o] = max(0.0f, g + mix(P_Est, Q_Est, clamp(pqd, 0.0f, 1.0f)));
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Step 4.3 + Writeout: Core CWxCH -> pure FP32 float4!
  const int gx = core_x + int(tid.x);
  const int gy = core_y + int(tid.y);
  if (gx >= W || gy >= H) return;
  const int lx = int(tid.x) + 8;
  const int ly = int(tid.y) + 8;
  const int o = ly * TW + lx;
  const uint ch = cfa_col(uint(lx), uint(ly), pat);
  const float inv_s = 1.0f / max(u.rcd_inv_scale, 1e-6f);
  float r, g = rgb1[o], b;
  if (ch == 0u) {
    r = cfa[o];
    b = tmp[o];
  } else if (ch == 2u) {
    r = tmp[o];
    b = cfa[o];
  } else {
    const float vhc = vh[o];
    const float vhn = 0.25f * (vh[o - TW - 1] + vh[o - TW + 1] + vh[o + TW - 1] + vh[o + TW + 1]);
    const float vhd = (fabs(0.5f - vhc) < fabs(0.5f - vhn)) ? vhn : vhc;
    const int w2 = 2 * TW, w3 = 3 * TW;
    const float N1 = eps + fabs(g - rgb1[o - w2]);
    const float S1 = eps + fabs(g - rgb1[o + w2]);
    const float W1 = eps + fabs(g - rgb1[o - 2]);
    const float E1 = eps + fabs(g - rgb1[o + 2]);
    const float gm_n = rgb1[o - TW], gm_s = rgb1[o + TW];
    const float gm_w = rgb1[o - 1], gm_e = rgb1[o + 1];
    const bool h_is_r = (cfa_col(uint(lx + 1), uint(ly), pat) == 0u);
    auto interp_c = [&](threadgroup const float* hc, threadgroup const float* vc) -> float {
      const float SNabs = fabs(vc[o - TW] - vc[o + TW]);
      const float EWabs = fabs(hc[o - 1] - hc[o + 1]);
      const float NG = N1 + SNabs + fabs(vc[o - TW] - vc[o - w3]);
      const float SG = S1 + SNabs + fabs(vc[o + TW] - vc[o + w3]);
      const float WG = W1 + EWabs + fabs(hc[o - 1] - hc[o - 3]);
      const float EG = E1 + EWabs + fabs(hc[o + 1] - hc[o + 3]);
      const float VE = (NG * (vc[o + TW] - gm_s) + SG * (vc[o - TW] - gm_n)) / (NG + SG);
      const float HE = (EG * (hc[o - 1] - gm_w) + WG * (hc[o + 1] - gm_e)) / (WG + EG);
      return g + mix(VE, HE, clamp(vhd, 0.0f, 1.0f));
    };
    r = h_is_r ? interp_c(cfa, tmp) : interp_c(tmp, cfa);
    b = h_is_r ? interp_c(tmp, cfa) : interp_c(cfa, tmp);
  }
  rgb_out[uint(gy) * u.out_width + uint(gx)] =
      float4(max(0.0f, r * inv_s), max(0.0f, g * inv_s), max(0.0f, b * inv_s), 1.0f);
}

// =============================================================================
// 2. EXIF FLIP + CROP + CATMULL-ROM / BILINEAR SCALE (FP32 float4!)
// =============================================================================
static inline float2 upright_uv_to_sensor_uv(float2 uv, uint flip_mode) {
  if (flip_mode == 3u) return float2(1.0f - uv.x, 1.0f - uv.y);
  if (flip_mode == 6u) return float2(uv.y, 1.0f - uv.x);
  if (flip_mode == 5u) return float2(1.0f - uv.y, uv.x);
  return uv;
}

static inline float lanczos2_wt(float t) {
  const float ax = fabs(t);
  if (ax >= 2.0f) return 0.0f;
  if (ax < 1e-4f) return 1.0f;
  constexpr float kPi = 3.14159265358979323846f;
  const float px = kPi * ax;
  return (sin(px) / px) * (sin(0.5f * px) / (0.5f * px));
}

kernel void flip_transpose_tiled_f4(device const float4* src [[buffer(0)]],
                                     device float4* dst [[buffer(1)]],
                                     constant FlipCropUniforms& u [[buffer(2)]],
                                     uint2 tid [[thread_position_in_threadgroup]],
                                     uint2 tgid [[threadgroup_position_in_grid]]) {
  threadgroup float4 tile[16][17];
  const int tx0 = int(tgid.x * 16u);
  const int ty0 = int(tgid.y * 16u);
  if (u.flip_mode == 5u) {
    const int sx = int(u.src_w) - 1 - ty0 - 15 + int(tid.x);
    const int sy = tx0 + int(tid.y);
    tile[tid.y][tid.x] = (sx >= 0 && sx < int(u.src_w) && sy >= 0 && sy < int(u.src_h))
        ? src[uint(sy) * u.src_w + uint(sx)] : float4(0.0f);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint gx = uint(tx0) + tid.x;
    const uint gy = uint(ty0) + tid.y;
    if (gx < u.dst_w && gy < u.dst_h) {
      dst[gy * u.dst_w + gx] = tile[tid.x][15u - tid.y];
    }
  } else {
    const int sx = ty0 + int(tid.x);
    const int sy = int(u.src_h) - 1 - tx0 - 15 + int(tid.y);
    tile[tid.y][tid.x] = (sx >= 0 && sx < int(u.src_w) && sy >= 0 && sy < int(u.src_h))
        ? src[uint(sy) * u.src_w + uint(sx)] : float4(0.0f);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint gx = uint(tx0) + tid.x;
    const uint gy = uint(ty0) + tid.y;
    if (gx < u.dst_w && gy < u.dst_h) {
      dst[gy * u.dst_w + gx] = tile[15u - tid.x][tid.y];
    }
  }
}

kernel void flip_crop_scale_f4(device const float4* src [[buffer(0)]],
                               device float4* dst [[buffer(1)]],
                               constant FlipCropUniforms& u [[buffer(2)]],
                               uint2 gid [[thread_position_in_grid]]) {
  if (gid.x >= u.dst_w || gid.y >= u.dst_h) return;
  if (u.flip_mode == 0u && u.aa_mode == 0u &&
      u.src_w == u.dst_w && u.src_h == u.dst_h &&
      u.cx == 0.0f && u.cy == 0.0f && u.cw == 1.0f && u.ch == 1.0f) {
    dst[gid.y * u.dst_w + gid.x] = src[gid.y * u.src_w + gid.x];
    return;
  }
  float2 out_uv = (float2(gid) + 0.5f) / float2(float(u.dst_w), float(u.dst_h));
  // Map output UV through crop box [cx..cw, cy..ch] in upright space
  float2 up_uv = float2(mix(u.cx, u.cw, out_uv.x), mix(u.cy, u.ch, out_uv.y));
  float2 sen_uv = upright_uv_to_sensor_uv(up_uv, u.flip_mode);

  const float sx = sen_uv.x * float(u.src_w) - 0.5f;
  const float sy = sen_uv.y * float(u.src_h) - 0.5f;

  if (u.aa_mode != 0u) {
    const bool swapped = (u.flip_mode == 5u || u.flip_mode == 6u);
    const float step_x = max(1.0f, swapped ? ((u.ch - u.cy) * float(u.src_w) / float(u.dst_h))
                                           : ((u.cw - u.cx) * float(u.src_w) / float(u.dst_w)));
    const float step_y = max(1.0f, swapped ? ((u.cw - u.cx) * float(u.src_h) / float(u.dst_w))
                                           : ((u.ch - u.cy) * float(u.src_h) / float(u.dst_h)));
    if (max(step_x, step_y) > 1.25f) {
      const float inv_sx = 1.0f / step_x;
      const float inv_sy = 1.0f / step_y;
      const int rx = min(int(ceil(2.0f * step_x)), 16);
      const int ry = min(int(ceil(2.0f * step_y)), 16);
      const int cx0 = int(floor(sx + 0.5f));
      const int cy0 = int(floor(sy + 0.5f));
      float4 acc = float4(0.0f);
      float wsum = 0.0f;
      float4 mn = float4(1e20f), mx = float4(-1e20f);
      for (int dy = -ry; dy <= ry; ++dy) {
        const int yy = clamp(cy0 + dy, 0, int(u.src_h) - 1);
        const float wy = lanczos2_wt((float(cy0 + dy) - sy) * inv_sy);
        if (fabs(wy) < 1e-6f) continue;
        const bool in_core_y = (fabs(float(cy0 + dy) - sy) <= 0.75f * step_y);
        for (int dx = -rx; dx <= rx; ++dx) {
          const int xx = clamp(cx0 + dx, 0, int(u.src_w) - 1);
          const float wx = lanczos2_wt((float(cx0 + dx) - sx) * inv_sx);
          const float wt = wy * wx;
          const float4 p = src[uint(yy) * u.src_w + uint(xx)];
          acc += p * wt;
          wsum += wt;
          if (in_core_y && fabs(float(cx0 + dx) - sx) <= 0.75f * step_x) {
            mn = min(mn, p);
            mx = max(mx, p);
          }
        }
      }
      if (fabs(wsum) > 1e-6f) {
        dst[gid.y * u.dst_w + gid.x] = clamp(acc / wsum, mn, mx);
        return;
      }
    }
  }

  const int x0 = clamp(int(floor(sx)), 0, int(u.src_w) - 1);
  const int y0 = clamp(int(floor(sy)), 0, int(u.src_h) - 1);
  const int x1 = min(x0 + 1, int(u.src_w) - 1);
  const int y1 = min(y0 + 1, int(u.src_h) - 1);
  const float fx = clamp(sx - float(x0), 0.0f, 1.0f);
  const float fy = clamp(sy - float(y0), 0.0f, 1.0f);

  float4 c00 = src[uint(y0) * u.src_w + uint(x0)];
  float4 c10 = src[uint(y0) * u.src_w + uint(x1)];
  float4 c01 = src[uint(y1) * u.src_w + uint(x0)];
  float4 c11 = src[uint(y1) * u.src_w + uint(x1)];
  dst[gid.y * u.dst_w + gid.x] = mix(mix(c00, c10, fx), mix(c01, c11, fx), fy);
}

// =============================================================================
// 3. FULL BLENDOP v14 MASK EVALUATOR (Drawn + JzAzBz/RGB Parametric + Raster!)
// =============================================================================
static inline float seg_dist_f32(float2 p, float2 a, float2 b) {
  float2 pa = p - a, ba = b - a;
  float h = clamp(dot(pa, ba) / max(dot(ba, ba), 1e-8f), 0.0f, 1.0f);
  return length(pa - ba * h);
}

static inline float trap_factor(float val, float4 p) {
  // blendif trapezoidal membership function [p.x, p.y, p.z, p.w]
  if (val < p.x || val > p.w) return 0.0f;
  float up = (p.y > p.x + 1e-6f) ? clamp((val - p.x) / (p.y - p.x), 0.0f, 1.0f) : 1.0f;
  float dn = (p.w > p.z + 1e-6f) ? clamp((p.w - val) / (p.w - p.z), 0.0f, 1.0f) : 1.0f;
  return min(up, dn);
}

// Exact Safdar 2017 JzAzBz from linear Rec2020
static inline float3 rec2020_to_jzazbz(float3 rgb) {
  // Rec2020 -> XYZ (D65)
  float X = 0.6369580f * rgb.r + 0.1446169f * rgb.g + 0.1688810f * rgb.b;
  float Y = 0.2627002f * rgb.r + 0.6779981f * rgb.g + 0.0593017f * rgb.b;
  float Z = 0.0000000f * rgb.r + 0.0280727f * rgb.g + 1.0609851f * rgb.b;
  float Xp = 1.15f * X - 0.15f * Z;
  float Yp = 0.66f * Y + 0.34f * X;
  float L = max(0.0f, 0.41478972f * Xp + 0.579999f * Yp + 0.0146480f * Z);
  float M = max(0.0f, -0.2015100f * Xp + 1.120649f * Yp + 0.0531008f * Z);
  float S = max(0.0f, -0.0166008f * Xp + 0.264800f * Yp + 0.6684799f * Z);
  constexpr float c1 = 0.8359375f, c2 = 18.8515625f, c3 = 18.6875f;
  constexpr float n = 0.1593017578125f, p = 134.034375f;
  auto pq = [](float v) -> float {
    float vn = pow(max(v * 0.01f, 0.0f), n);
    return pow((c1 + c2 * vn) / (1.0f + c3 * vn), p);
  };
  float Lp = pq(L), Mp = pq(M), Sp = pq(S);
  float Iz = 0.5f * (Lp + Mp);
  float az = 3.524000f * Lp - 4.066708f * Mp + 0.542708f * Sp;
  float bz = 0.199076f * Lp + 1.096799f * Mp - 1.295875f * Sp;
  float Jz = ((1.0f - 0.56f) * Iz) / max(1.0f - 0.56f * Iz, 1e-6f);
  float Cz = sqrt(az * az + bz * bz);
  float hz = atan2(bz, az) / (2.0f * 3.14159265f);
  if (hz < 0.0f) hz += 1.0f;
  return float3(Jz, Cz, hz);
}

// WHY: P20 Track B1 — shared drawn-shape mask evaluator. The standalone mask_eval_f4
// WHY: pass and the batched multi-instance kernels both call this exact code, so an
// WHY: inline batch mask is bit-identical to the mask buffer a mask pass would write.
static inline float mask_eval_drawn(device const MaskShapeF32* shapes,
                                    device const float2* vertices,
                                    uint shape_count,
                                    float2 sen_uv,
                                    float aspect) {
  float drawn = 0.0f;
  for (uint i = 0; i < shape_count; ++i) {
    MaskShapeF32 s = shapes[i];
    float val = 0.0f;
    float feather = max(s.feather, 0.002f);
    if (s.kind == 0u || s.kind == 1u) {
      float2 d = sen_uv - float2(s.cx, s.cy);
      d.x *= aspect;
      float ca = cos(-s.rotation), sa = sin(-s.rotation);
      float2 dr = float2(d.x * ca - d.y * sa, d.x * sa + d.y * ca);
      float rx = max(s.rx * aspect, 0.002f);
      float ry = max(s.ry, 0.002f);
      float nd = length(float2(dr.x / rx, dr.y / ry));
      float f_norm = max(feather / max(min(s.rx, s.ry), 0.01f), 0.02f);
      val = 1.0f - smoothstep(1.0f, 1.0f + f_norm, nd);
    } else if (s.kind == 2u) {
      float2 d = sen_uv - float2(s.cx, s.cy);
      float2 nrm = float2(-sin(s.rotation), cos(s.rotation));
      float proj = dot(d, nrm);
      val = smoothstep(-feather, feather, proj);
    } else if (s.kind == 4u && s.pt_count >= 3u) {
      // WHY: Closed polygon (Path): exact even-odd ray-casting interior test +
      // WHY: minimum distance to ALL closed edges (including closing edge n-1 -> 0)
      // WHY: in aspect-corrected sensor space.
      float2 p_sc = float2(sen_uv.x * aspect, sen_uv.y);
      bool inside = false;
      float md = 1e9f;
      for (uint p = 0u; p < s.pt_count; ++p) {
        uint q = (p + 1u < s.pt_count) ? (p + 1u) : 0u;
        float2 va = vertices[s.pt_offset + p];
        float2 vb = vertices[s.pt_offset + q];
        float2 a_sc = float2(va.x * aspect, va.y);
        float2 b_sc = float2(vb.x * aspect, vb.y);
        md = min(md, seg_dist_f32(p_sc, a_sc, b_sc));
        bool crosses_y = (a_sc.y > p_sc.y) != (b_sc.y > p_sc.y);
        if (crosses_y) {
          float x_int = a_sc.x + (p_sc.y - a_sc.y) * (b_sc.x - a_sc.x) / (b_sc.y - a_sc.y);
          if (p_sc.x < x_int) inside = !inside;
        }
      }
      if (inside) {
        val = 1.0f;
      } else if (s.feather <= 1e-6f) {
        val = 0.0f;
      } else {
        val = 1.0f - smoothstep(0.0f, s.feather, md);
      }
    } else if (s.kind == 3u && s.pt_count >= 1u) {
      // WHY: Aspect-correct brush stroke (1-point disc or open polyline capsule)
      const float2 p_sc = float2(sen_uv.x * aspect, sen_uv.y);
      float md = 1e9f;
      if (s.pt_count == 1u) {
        const float2 v0 = vertices[s.pt_offset];
        md = length(p_sc - float2(v0.x * aspect, v0.y));
      } else {
        for (uint p = 0u; p + 1u < s.pt_count; ++p) {
          const float2 va = vertices[s.pt_offset + p];
          const float2 vb = vertices[s.pt_offset + p + 1u];
          md = min(md, seg_dist_f32(p_sc, float2(va.x * aspect, va.y), float2(vb.x * aspect, vb.y)));
        }
      }
      const float half_w = max(s.rx, 0.002f);
      val = 1.0f - smoothstep(max(half_w - feather, 0.0f), half_w + feather, md);
    } else if (s.kind == 4u && s.pt_count == 2u) {
      // WHY: Degenerate 2-vertex Path
      const float md = seg_dist_f32(sen_uv, vertices[s.pt_offset], vertices[s.pt_offset + 1u]);
      val = 1.0f - smoothstep(0.0f, feather, md);
    }
    if (s.state & 4u) val = 1.0f - val;  // MASK_STATE_INVERSE
    val *= s.opacity;
    if (i == 0u) {
      drawn = val;
    } else if (s.state & 16u) {          // INTERSECTION
      drawn = min(drawn, val);
    } else if (s.state & 32u) {          // DIFFERENCE
      drawn = max(0.0f, drawn - val);
    } else if (s.state & 64u) {          // EXCLUSION
      drawn = fabs(drawn - val);
    } else {                             // UNION
      drawn = max(drawn, val);
    }
  }
  return drawn;
}

kernel void mask_eval_f4(device const float4* img [[buffer(0)]],
                         device float* mask_out [[buffer(1)]],
                         device const MaskShapeF32* shapes [[buffer(2)]],
                         device const float2* vertices [[buffer(3)]],
                         device const float* raster_buf [[buffer(4)]],
                         constant MaskEvalUniforms& u [[buffer(5)]],
                         uint2 gid [[thread_position_in_grid]]) {
  if (gid.x >= u.width || gid.y >= u.height) return;
  const uint idx = gid.y * u.width + gid.x;
  float2 out_uv = (float2(gid) + 0.5f) / float2(float(u.width), float(u.height));
  float2 up_uv = float2(mix(u.crop_cx, u.crop_cw, out_uv.x), mix(u.crop_cy, u.crop_ch, out_uv.y));
  float2 sen_uv = upright_uv_to_sensor_uv(up_uv, u.flip_mode);
  const float aspect = (u.flip_mode == 5u || u.flip_mode == 6u)
                       ? (float(u.height) / max(float(u.width), 1.0f))
                       : (float(u.width) / max(float(u.height), 1.0f));

  const bool inclusive = (u.mask_combine & 2u) != 0u;
  float combined = inclusive ? 0.0f : 1.0f;
  bool any_component = false;

  // 1. Drawn mask shapes (in sensor space!)
  if ((u.mask_mode & 2u) && u.shape_count > 0u) {
    any_component = true;
    const float drawn = mask_eval_drawn(shapes, vertices, u.shape_count, sen_uv, aspect);
    combined = inclusive ? max(combined, drawn) : min(combined, drawn);
  }

  // 2. Parametric mask (exact JzAzBz + RGB channels!)
  if ((u.mask_mode & 4u) && (u.blendif & 0x7FFFu)) {
    any_component = true;
    float3 rgb = max(img[idx].rgb, 0.0f);
    float gray = dot(rgb, float3(0.2627f, 0.6780f, 0.0593f));
    float3 jch = rec2020_to_jzazbz(rgb);
    float pm = inclusive ? 0.0f : 1.0f;
    for (uint c = 0; c < 15u; ++c) {
      if (!(u.blendif & (1u << c))) continue;
      float v = 0.0f;
      if (c == 0u || c == 4u) v = gray;
      else if (c == 1u || c == 5u) v = rgb.r;
      else if (c == 2u || c == 6u) v = rgb.g;
      else if (c == 3u || c == 7u) v = rgb.b;
      else if (c == 8u || c == 12u) v = jch.x;
      else if (c == 9u || c == 13u) v = jch.y;
      else if (c == 10u || c == 14u) v = jch.z;
      float boost = exp2(u.blendif_boost[c]);
      float f = trap_factor(v / max(boost, 1e-6f), u.blendif_params[c]);
      pm = inclusive ? max(pm, f) : min(pm, f);
    }
    combined = inclusive ? max(combined, pm) : min(combined, pm);
  }

  // 3. External raster mask (rasterfile — sampled in exact sensor space!)
  if ((u.mask_mode & 8u) && u.raster_w > 0u && u.raster_h > 0u) {
    any_component = true;
    float rx = clamp(sen_uv.x * float(u.raster_w) - 0.5f, 0.0f, float(u.raster_w - 1u));
    float ry = clamp(sen_uv.y * float(u.raster_h) - 0.5f, 0.0f, float(u.raster_h - 1u));
    uint x0 = uint(floor(rx)), y0 = uint(floor(ry));
    uint x1 = min(x0 + 1u, u.raster_w - 1u), y1 = min(y0 + 1u, u.raster_h - 1u);
    float fx = rx - float(x0), fy = ry - float(y0);
    float m00 = raster_buf[y0 * u.raster_w + x0];
    float m10 = raster_buf[y0 * u.raster_w + x1];
    float m01 = raster_buf[y1 * u.raster_w + x0];
    float m11 = raster_buf[y1 * u.raster_w + x1];
    float rv = mix(mix(m00, m10, fx), mix(m01, m11, fx), fy);
    if (u.raster_invert) rv = 1.0f - rv;
    combined = inclusive ? max(combined, rv) : min(combined, rv);
  }

  if (!any_component) combined = 1.0f;
  if (u.mask_combine & 1u) combined = 1.0f - combined;
  // SINGLE SOURCE OF TRUTH for blend opacity: the mask buffer stores the final
  // blended weight (drawn/parametric/raster coverage * module blend opacity).
  // Every consumer must use mask_buf[idx] verbatim; multiplying by any module
  // opacity uniform again would square the opacity (50% masked == 25% uniform).
  mask_out[idx] = clamp(combined * u.opacity, 0.0f, 1.0f);
}

// Separable affine (guided or plain) blur of an evaluated mask. Narrow parametric
// ramps used to posterize into hard bands because blendop v14 `feathering_radius`
// / `blur_radius` were decoded into `BlendOpParams` but never reached the shader.
// Two passes (horizontal then vertical) keep it O(2R) per pixel instead of O(R^2).
kernel void mask_blur_sep_f4(device const float* src [[buffer(0)]],
                             device float* dst [[buffer(1)]],
                             device const float4* guide [[buffer(2)]],
                             constant MaskBlurUniforms& u [[buffer(3)]],
                             uint2 gid [[thread_position_in_grid]]) {
  if (gid.x >= u.width || gid.y >= u.height) return;
  const uint idx = gid.y * u.width + gid.x;
  const float center = src[idx];
  if (u.radius <= 0) {
    dst[idx] = center;
    return;
  }
  const float3 gc = u.guided ? max(guide[idx].rgb, 0.0f) : float3(0.0f);
  // Cap the tap count so a 64 px radius stays ~17 samples per axis.
  const int step = max(1, u.radius / 8);
  float acc = 0.0f;
  float wsum = 0.0f;
  for (int t = -u.radius; t <= u.radius; t += step) {
    const int nx = int(gid.x) + (u.dir == 0u ? t : 0);
    const int ny = int(gid.y) + (u.dir == 1u ? t : 0);
    if (nx < 0 || ny < 0 || nx >= int(u.width) || ny >= int(u.height)) continue;
    const uint nidx = uint(ny) * u.width + uint(nx);
    float w = exp(-float(t * t) * u.inv_sigma_s * u.inv_sigma_s);
    if (u.guided) {
      const float3 d = max(guide[nidx].rgb, 0.0f) - gc;
      w *= exp(-dot(d, d) * u.inv_sigma_r * u.inv_sigma_r);
    }
    acc += w * src[nidx];
    wsum += w;
  }
  dst[idx] = wsum > 1e-8f ? acc / wsum : center;
}

// Compose an AI semantic/prompted mask with a drawn/parametric/raster mask on
// the same operation (replaces the old `if (uses_ai) ... else if (needs_mask)`
// branch that dropped shapes whenever `ai` was enabled). Safe for in-place use.
kernel void combine_ai_and_drawn_mask_f32(device const float* ai_mask [[buffer(0)]],
                                          device const float* drawn_mask [[buffer(1)]],
                                          device float* dst_mask [[buffer(2)]],
                                          constant CombineAiDrawnMaskUniforms& u [[buffer(3)]],
                                          uint2 gid [[thread_position_in_grid]]) {
  if (gid.x >= u.width || gid.y >= u.height) return;
  const uint idx = gid.y * u.width + gid.x;
  const float a = clamp(ai_mask[idx], 0.0f, 1.0f);
  const float b = clamp(drawn_mask[idx], 0.0f, 1.0f);
  float c = a;
  if (u.combine_op == 0u) {
    c = max(a, b);           // union
  } else if (u.combine_op == 1u) {
    c = min(a, b);           // intersection
  } else if (u.combine_op == 2u) {
    c = max(0.0f, a - b);    // difference (ai minus drawn)
  } else if (u.combine_op == 3u) {
    c = fabs(a - b);         // exclusion
  }
  if (u.invert_out != 0u) c = 1.0f - c;
  dst_mask[idx] = clamp(c * u.opacity, 0.0f, 1.0f);
}

// =============================================================================
// 4. STANDALONE PRECOMPILED POINTWISE KERNELS (Shared Math via pointwise_math.h)
// =============================================================================
kernel void colorin_f4(device const float4* src [[buffer(0)]],
                       device float4* dst [[buffer(1)]],
                       constant ColorInUniforms& u [[buffer(2)]],
                       device const float4* dng_hsm [[buffer(3)]],
                       device const float4* dng_look [[buffer(4)]],
                       device const float* dng_tc [[buffer(5)]],
                       uint2 gid [[thread_position_in_grid]]) {
  if (gid.x >= u.width || gid.y >= u.height) return;
  const uint idx = gid.y * u.width + gid.x;
  float3 rgb = src[idx].rgb;
  float3 out = float3(dot(u.row0.xyz, rgb), dot(u.row1.xyz, rgb), dot(u.row2.xyz, rgb));
  out = dng_apply_profile_colorin(out, dng_hsm, u.hsm_dims, dng_look, u.look_dims, dng_tc, u.has_tc, u.flare_k, u.flare_s, u.flare_a);
  dst[idx] = float4(out, 1.0f);
}

kernel void exposure_inst_f4(device const float4* src [[buffer(0)]],
                             device float4* dst [[buffer(1)]],
                             device const float* mask_buf [[buffer(2)]],
                             constant ExposureInstUniforms& u [[buffer(3)]],
                             uint2 gid [[thread_position_in_grid]]) {
  if (gid.x >= u.width || gid.y >= u.height) return;
  const uint idx = gid.y * u.width + gid.x;
  float w = u.has_mask ? mask_buf[idx] : u.opacity;
  dst[idx] = float4(pw_exposure(src[idx].rgb, u.black, u.scale, u.blend_mode, w), 1.0f);
}

kernel void channelmixerrgb_f4(device const float4* src [[buffer(0)]],
                               device float4* dst [[buffer(1)]],
                               device const float* mask_buf [[buffer(2)]],
                               constant Mat3Uniforms& u [[buffer(3)]],
                               uint2 gid [[thread_position_in_grid]]) {
  if (gid.x >= u.width || gid.y >= u.height) return;
  const uint idx = gid.y * u.width + gid.x;
  float w = u.has_mask ? mask_buf[idx] : u.opacity;
  dst[idx] = float4(pw_channelmixer(src[idx].rgb, u.row0.xyz, u.row1.xyz, u.row2.xyz, u.clip_neg != 0u, w), 1.0f);
}

kernel void colorequal_f4(device const float4* src [[buffer(0)]],
                          device float4* dst [[buffer(1)]],
                          device const float* mask_buf [[buffer(2)]],
                          constant ColorEqualUniforms& u [[buffer(3)]],
                          uint2 gid [[thread_position_in_grid]]) {
  if (gid.x >= u.width || gid.y >= u.height) return;
  const uint idx = gid.y * u.width + gid.x;
  float w = u.has_mask ? mask_buf[idx] : u.opacity;
  dst[idx] = float4(pw_colorequal(src[idx].rgb, u.threshold, u.smoothing_hue, u.hue_shift_rad,
                                  u.sat, u.hue, u.bright, w), 1.0f);
}

kernel void colorbalancergb_inst_f4(device const float4* src [[buffer(0)]],
                                    device float4* dst [[buffer(1)]],
                                    device const float* mask_buf [[buffer(2)]],
                                    constant ColorBalanceRGBUniforms& u [[buffer(3)]],
                                    uint2 gid [[thread_position_in_grid]]) {
  if (gid.x >= u.width || gid.y >= u.height) return;
  const uint idx = gid.y * u.width + gid.x;
  float w = u.has_mask ? mask_buf[idx] : u.opacity;
  dst[idx] = float4(pw_colorbalancergb(
      src[idx].rgb,
      u.shadows_Y, u.shadows_C, u.shadows_H, u.shadows_weight,
      u.midtones_Y, u.midtones_C, u.midtones_H, u.mask_grey_fulcrum,
      u.highlights_Y, u.highlights_C, u.highlights_H, u.highlights_weight,
      u.global_Y, u.global_C, u.global_H,
      u.chroma_shadows, u.chroma_midtones, u.chroma_highlights, u.chroma_global,
      u.sat_shadows, u.sat_midtones, u.sat_highlights, u.sat_global,
      u.brill_shadows, u.brill_midtones, u.brill_highlights, u.brill_global,
      u.vibrance, u.grey_fulcrum, u.contrast, u.hue_angle_rad,
      u.sat_formula, w), 1.0f);
}

// WHY: P20 Track B1 — inline drawn-shape mask weight for one batched instance. The
// WHY: host only batches masks whose every contribution is a pure function of pixel
// WHY: coordinates and shape uniforms (no parametric / raster / AI / blur / feather),
// WHY: so this reproduces mask_eval_f4 byte-for-byte for those masks.
static inline float mask_batch_weight(device const BatchMaskRef* mref,
                                      device const MaskShapeF32* shapes,
                                      device const float2* vertices,
                                      float2 out_uv,
                                      PointwiseBatchUniforms u) {
  const BatchMaskRef m = *mref;
  float2 up_uv = float2(mix(m.crop_cx, m.crop_cw, out_uv.x), mix(m.crop_cy, m.crop_ch, out_uv.y));
  float2 sen_uv = upright_uv_to_sensor_uv(up_uv, m.flip_mode);
  const float aspect = (m.flip_mode == 5u || m.flip_mode == 6u)
                       ? (float(u.height) / max(float(u.width), 1.0f))
                       : (float(u.width) / max(float(u.height), 1.0f));
  const bool inclusive = (m.mask_combine & 2u) != 0u;
  float combined = inclusive ? 0.0f : 1.0f;
  bool any_component = false;
  if ((m.mask_mode & 2u) && m.shape_count > 0u) {
    any_component = true;
    const float drawn = mask_eval_drawn(shapes + m.shape_base, vertices, m.shape_count, sen_uv, aspect);
    combined = inclusive ? max(combined, drawn) : min(combined, drawn);
  }
  if (!any_component) combined = 1.0f;
  if ((m.mask_combine & 1u) != 0u) combined = 1.0f - combined;
  return clamp(combined * m.opacity, 0.0f, 1.0f);
}

// WHY: P20 Track B1 — register-resident multi-instance exposure. The whole stack runs
// WHY: in ONE full-frame dispatch: each instance is applied to the pixel held in
// WHY: registers, so N exposures cost 1 read + 1 write instead of N. The per-instance
// WHY: uniform block is the same FusedPointwiseUniforms the fused stage fills, and
// WHY: every instance calls pw_exposure identically, so the result is bit-identical
// WHY: to N sequential exposure_inst_f4 passes (0 LSB).
kernel void exposure_multi_f4(device const float4* src [[buffer(0)]],
                              device float4* dst [[buffer(1)]],
                              device const FusedPointwiseUniforms* insts [[buffer(2)]],
                              device const BatchMaskRef* mask_refs [[buffer(3)]],
                              device const MaskShapeF32* shapes [[buffer(4)]],
                              device const float2* vertices [[buffer(5)]],
                              device const float4* dng_hsm [[buffer(6)]],
                              device const float4* dng_look [[buffer(7)]],
                              device const float* dng_tc [[buffer(8)]],
                              constant PointwiseBatchUniforms& u [[buffer(9)]],
                              device const FusedPointwiseUniforms* cin [[buffer(10)]],
                              uint2 gid [[thread_position_in_grid]]) {
  if (gid.x >= u.width || gid.y >= u.height) return;
  const uint idx = gid.y * u.width + gid.x;
  const float2 out_uv = (float2(gid) + 0.5f) / float2(float(u.width), float(u.height));
  float3 rgb = src[idx].rgb;
  // WHY: colorin is the only stage that can precede exposure: run it here so the
  // WHY: whole stack still costs ONE full-frame read + write.
  if ((u.flags & 1u) != 0u) {
    rgb = float3(dot(cin->cam_r0.xyz, rgb), dot(cin->cam_r1.xyz, rgb), dot(cin->cam_r2.xyz, rgb));
    rgb = dng_apply_profile_colorin(rgb, dng_hsm, cin->dng_hsm_dims, dng_look, cin->dng_look_dims,
                                    dng_tc, cin->dng_has_tc, cin->dng_flare_k, cin->dng_flare_s,
                                    cin->dng_flare_a);
  }
  for (uint i = 0; i < u.count; ++i) {
    float w = insts[i].exp_opacity;
    if ((insts[i].mask_flags & 1u) != 0u) {
      w = mask_batch_weight(mask_refs + i, shapes, vertices, out_uv, u);
    }
    rgb = pw_exposure(rgb, insts[i].exp_black, insts[i].exp_scale, insts[i].exp_blend_mode, w);
  }
  dst[idx] = float4(rgb, 1.0f);
}

// WHY: P20 Track B1 — register-resident multi-instance colorbalancergb, identical
// WHY: contract to exposure_multi_f4 (one dispatch for the whole stack, 0 LSB).
kernel void colorbalancergb_multi_f4(device const float4* src [[buffer(0)]],
                                     device float4* dst [[buffer(1)]],
                                     device const FusedPointwiseUniforms* insts [[buffer(2)]],
                                     device const BatchMaskRef* mask_refs [[buffer(3)]],
                                     device const MaskShapeF32* shapes [[buffer(4)]],
                                     device const float2* vertices [[buffer(5)]],
                                     device const float4* dng_hsm [[buffer(6)]],
                                     device const float4* dng_look [[buffer(7)]],
                                     device const float* dng_tc [[buffer(8)]],
                                     constant PointwiseBatchUniforms& u [[buffer(9)]],
                                     device const FusedPointwiseUniforms* cin [[buffer(10)]],
                                     uint2 gid [[thread_position_in_grid]]) {
  (void)cin;
  if (gid.x >= u.width || gid.y >= u.height) return;
  const uint idx = gid.y * u.width + gid.x;
  const float2 out_uv = (float2(gid) + 0.5f) / float2(float(u.width), float(u.height));
  float3 rgb = src[idx].rgb;
  for (uint i = 0; i < u.count; ++i) {
    float w = insts[i].cb_opacity;
    if ((insts[i].mask_flags & 2u) != 0u) {
      w = mask_batch_weight(mask_refs + i, shapes, vertices, out_uv, u);
    }
    rgb = pw_colorbalancergb(
        rgb,
        insts[i].cb_shadows_Y, insts[i].cb_shadows_C, insts[i].cb_shadows_H, insts[i].cb_shadows_weight,
        insts[i].cb_midtones_Y, insts[i].cb_midtones_C, insts[i].cb_midtones_H, insts[i].cb_mask_grey,
        insts[i].cb_highlights_Y, insts[i].cb_highlights_C, insts[i].cb_highlights_H, insts[i].cb_highlights_weight,
        insts[i].cb_global_Y, insts[i].cb_global_C, insts[i].cb_global_H,
        insts[i].cb_chroma_sh, insts[i].cb_chroma_mi, insts[i].cb_chroma_hi, insts[i].cb_chroma_gl,
        insts[i].cb_sat_sh, insts[i].cb_sat_mi, insts[i].cb_sat_hi, insts[i].cb_sat_gl,
        insts[i].cb_brill_sh, insts[i].cb_brill_mi, insts[i].cb_brill_hi, insts[i].cb_brill_gl,
        insts[i].cb_vibrance, insts[i].cb_grey_fulcrum, insts[i].cb_contrast, insts[i].cb_hue_rad,
        insts[i].cb_sat_formula, w);
  }
  dst[idx] = float4(rgb, 1.0f);
}

kernel void agx_f4(device const float4* src [[buffer(0)]],
                   device float4* dst [[buffer(1)]],
                   constant AgXUniforms& u [[buffer(2)]],
                   uint2 gid [[thread_position_in_grid]]) {
  if (gid.x >= u.width || gid.y >= u.height) return;
  const uint idx = gid.y * u.width + gid.x;
  dst[idx] = float4(pw_agx(src[idx].rgb,
                           u.inset_row0.xyz, u.inset_row1.xyz, u.inset_row2.xyz,
                           u.outset_row0.xyz, u.outset_row1.xyz, u.outset_row2.xyz,
                           u.black_ev, u.white_ev, u.pivot_x, u.pivot_y,
                           u.contrast, u.toe_power, u.shoulder_power,
                           u.look_slope, u.look_lift, u.look_brightness, u.look_saturation,
                           u.gamma, u.target_black, u.target_white,
                           u.look_hue_mix, u.chroma_gain), 1.0f);
}

kernel void sigmoid_f4(device const float4* src [[buffer(0)]],
                       device float4* dst [[buffer(1)]],
                       constant SigmoidUniforms& u [[buffer(2)]],
                       uint2 gid [[thread_position_in_grid]]) {
  if (gid.x >= u.width || gid.y >= u.height) return;
  const uint idx = gid.y * u.width + gid.x;
  dst[idx] = float4(pw_sigmoid(src[idx].rgb,
                               u.inset_row0.xyz, u.inset_row1.xyz, u.inset_row2.xyz,
                               u.outset_row0.xyz, u.outset_row1.xyz, u.outset_row2.xyz,
                               u.contrast, u.skew, u.white_target, u.black_target,
                               u.hue_preservation, u.color_processing), 1.0f);
}

kernel void filmicrgb_f4(device const float4* src [[buffer(0)]],
                         device float4* dst [[buffer(1)]],
                         constant FilmicUniforms& u [[buffer(2)]],
                         uint2 gid [[thread_position_in_grid]]) {
  if (gid.x >= u.width || gid.y >= u.height) return;
  const uint idx = gid.y * u.width + gid.x;
  dst[idx] = float4(pw_filmicrgb(src[idx].rgb, u.grey_source, u.black_ev, u.white_ev,
                                 u.contrast, u.saturation, u.output_power), 1.0f);
}

kernel void toneequal_q4_extract_f4(device const float4* src [[buffer(0)]],
                                    device float* map_out [[buffer(1)]],
                                    constant SpatialF32Uniforms& u [[buffer(2)]],
                                    uint2 gid [[thread_position_in_grid]]) {
  if (gid.x >= u.param0 || gid.y >= u.param1) return;
  uint sx = min(gid.x * 4u + 1u, u.width - 1u);
  uint sy = min(gid.y * 4u + 1u, u.height - 1u);
  float3 rgb = max(src[sy * u.width + sx].rgb - float3(u.f1), 1e-6f);
  float lum = dot(rgb, float3(0.2627f, 0.6780f, 0.0593f));
  map_out[gid.y * u.param0 + gid.x] = log2(max(lum, 1e-6f)) + u.f0;
}

kernel void toneequal_filter_q4_h(device const float* src [[buffer(0)]],
                                  device float* dst [[buffer(1)]],
                                  constant ToneEqUniforms& u [[buffer(2)]],
                                  uint2 gid [[thread_position_in_grid]]) {
  if (gid.x >= u.map_w || gid.y >= u.map_h) return;
  const int W = int(u.map_w), x = int(gid.x);
  const uint row = gid.y * u.map_w;
  const float center = src[row + gid.x];
  const float inv_2sr2 = 1.0f / max(2.0f * u.sigma_range * u.sigma_range, 0.05f);
  float sum = 0.0f, wsum = 0.0f;
  constexpr int off[9] = {-8, -6, -4, -2, 0, 2, 4, 6, 8};
  constexpr float sw[9] = {0.13f, 0.32f, 0.60f, 0.88f, 1.0f, 0.88f, 0.60f, 0.32f, 0.13f};
  for (int i = 0; i < 9; ++i) {
    float v = src[row + uint(clamp(x + off[i], 0, W - 1))];
    float d = v - center;
    float w = sw[i] * exp(-d * d * inv_2sr2);
    sum += v * w;
    wsum += w;
  }
  dst[row + gid.x] = sum / max(wsum, 1e-6f);
}

kernel void toneequal_filter_q4_v(device const float* src [[buffer(0)]],
                                  texture2d<float, access::write> dst_tex [[texture(0)]],
                                  constant ToneEqUniforms& u [[buffer(1)]],
                                  uint2 gid [[thread_position_in_grid]]) {
  if (gid.x >= u.map_w || gid.y >= u.map_h) return;
  const int H = int(u.map_h), y = int(gid.y);
  const float center = src[gid.y * u.map_w + gid.x];
  const float inv_2sr2 = 1.0f / max(2.0f * u.sigma_range * u.sigma_range, 0.05f);
  float sum = 0.0f, wsum = 0.0f;
  constexpr int off[9] = {-8, -6, -4, -2, 0, 2, 4, 6, 8};
  constexpr float sw[9] = {0.13f, 0.32f, 0.60f, 0.88f, 1.0f, 0.88f, 0.60f, 0.32f, 0.13f};
  for (int i = 0; i < 9; ++i) {
    float v = src[uint(clamp(y + off[i], 0, H - 1)) * u.map_w + gid.x];
    float d = v - center;
    float w = sw[i] * exp(-d * d * inv_2sr2);
    sum += v * w;
    wsum += w;
  }
  float lum_ev = clamp(sum / max(wsum, 1e-6f), -8.0f, 0.0f);
  dst_tex.write(float4(lum_ev, 0.0f, 0.0f, 1.0f), gid);
}

kernel void toneequal_apply_f4(device const float4* src [[buffer(0)]],
                               device float4* dst [[buffer(1)]],
                               texture2d<float, access::sample> te_map [[texture(0)]],
                               constant ToneEqApplyF32Uniforms& u [[buffer(2)]],
                               device const float* mask_buf [[buffer(3)]],
                               uint2 gid [[thread_position_in_grid]]) {
  if (gid.x >= u.width || gid.y >= u.height) return;
  constexpr sampler s_lin(address::clamp_to_edge, filter::linear);
  float2 uv = (float2(gid) + 0.5f) / float2(float(u.width), float(u.height));
  float ev_lum = te_map.sample(s_lin, uv).r;
  const uint idx = gid.y * u.width + gid.x;
  const float w = u.has_mask ? mask_buf[idx] : u.opacity;
  dst[idx] = float4(pw_toneequal(src[idx].rgb, ev_lum, u.ev, w), 1.0f);
}

kernel void denoise_dual_sram_f4(device const float4* src [[buffer(0)]],
                                 device float4* dst [[buffer(1)]],
                                 constant SpatialF32Uniforms& u [[buffer(2)]],
                                 uint2 tid [[thread_position_in_threadgroup]],
                                 uint2 tgid [[threadgroup_position_in_grid]],
                                 uint2 gid [[thread_position_in_grid]]) {
  // 3-plane SOA tile (13.5 KB SRAM -> 2x threadgroup occupancy on Apple M4 32 KB TG memory!)
  threadgroup float tAr[576], tAg[576], tAb[576];
  threadgroup float tBr[576], tBg[576], tBb[576];
  const int W = int(u.width), H = int(u.height);
  const int bx = int(tgid.x * 16) - 4, by = int(tgid.y * 16) - 4;
  const uint ltid = tid.y * 16u + tid.x;
  constexpr float kLog2E = 1.4426950408889634f;
  const float inv_s_l2 = kLog2E / max(u.f0, 1e-5f);
  const uint src_flip = u.param0;
  for (uint k = ltid; k < 576u; k += 256u) {
    int gx = clamp(bx + int(k % 24u), 0, W - 1);
    int gy = clamp(by + int(k / 24u), 0, H - 1);
    const uint idx = (src_flip == 0u) ? (uint(gy) * u.width + uint(gx))
                   : (src_flip == 6u) ? (uint(W - 1 - gx) * u.height + uint(gy))
                                      : (uint(gx) * u.height + uint(H - 1 - gy));
    float3 p = src[idx].rgb;
    tAr[k] = p.r; tAg[k] = p.g; tAb[k] = p.b;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  auto step = [&](threadgroup const float* rT, threadgroup const float* gT, threadgroup const float* bT,
                  int lx, int ly, int st, float thr) -> float3 {
    const int cidx = ly * 24 + lx;
    const float3 c = float3(rT[cidx], gT[cidx], bT[cidx]);
    constexpr float kw[3] = {0.25f, 0.5f, 0.25f};
    float3 acc = c * 0.25f;
    float ws = 0.25f;
    for (int dy = -1; dy <= 1; ++dy) {
      const int row = (ly + dy * st) * 24 + lx;
      const float wy = kw[dy + 1];
      for (int dx = -1; dx <= 1; ++dx) {
        if (dx == 0 && dy == 0) continue;
        const int ni = row + dx * st;
        const float3 p = float3(rT[ni], gT[ni], bT[ni]);
        const float3 d = p - c;
        const float w = wy * kw[dx + 1] * exp2(-dot(d, d) * inv_s_l2);
        acc += p * w;
        ws += w;
      }
    }
    const float3 base = acc / max(ws, 1e-6f);
    const float3 det = c - base;
    const float3 shrunk = sign(det) * max(fabs(det) - float3(thr), 0.0f);
    return base + shrunk;
  };
  for (uint k = ltid; k < 400u; k += 256u) {
    const int lx = int(k % 20u) + 2, ly = int(k / 20u) + 2;
    const float3 o1 = step(tAr, tAg, tAb, lx, ly, 1, u.f1);
    const int di = ly * 24 + lx;
    tBr[di] = o1.r; tBg[di] = o1.g; tBb[di] = o1.b;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (gid.x >= u.width || gid.y >= u.height) return;
  dst[gid.y * u.width + gid.x] = float4(step(tBr, tBg, tBb, int(tid.x) + 4, int(tid.y) + 4, 2, u.f2), 1.0f);
}

// `mask_buf` (buffer 3) is the generic blendop v14 mask weight produced by
// mask_eval_f4 (drawn / parametric / raster) or the AI refine pass. When
// `u.param0 != 0` every diffusion pass is blended with the untouched input at
// that pixel, so the module diffuses only inside its mask and the outside stays
// bit-exact (no post-blend double-pass, no extra full-frame copy).
kernel void diffuse_sram4_f4(device const float4* src [[buffer(0)]],
                             device float4* dst [[buffer(1)]],
                             constant SpatialF32Uniforms& u [[buffer(2)]],
                             device const float* mask_buf [[buffer(3)]],
                             uint2 tid [[thread_position_in_threadgroup]],
                             uint2 tgid [[threadgroup_position_in_grid]],
                             uint2 gid [[thread_position_in_grid]]) {
  // 20x20 FP32 tile (6.4 KB x 2 = 12.8 KB SRAM < 32 KB) -> 16x16 core, 2 iters per pass
  threadgroup float4 tA[20 * 20];
  threadgroup float4 tB[20 * 20];
  const int W = int(u.width), H = int(u.height);
  const int bx = int(tgid.x * 16) - 2, by = int(tgid.y * 16) - 2;
  const uint ltid = tid.y * 16u + tid.x;
  const float sharp = u.f0, speed = u.f1, aniso = u.f2;
  for (uint k = ltid; k < 400u; k += 256u) {
    int gx = clamp(bx + int(k % 20u), 0, W - 1);
    int gy = clamp(by + int(k / 20u), 0, H - 1);
    tA[k] = src[uint(gy) * u.width + uint(gx)];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  auto pde = [&](threadgroup const float4* inT, int lx, int ly) -> float4 {
    float3 c = inT[ly * 20 + lx].rgb;
    float3 l = inT[ly * 20 + lx - 1].rgb, r = inT[ly * 20 + lx + 1].rgb;
    float3 t = inT[(ly - 1) * 20 + lx].rgb, b = inT[(ly + 1) * 20 + lx].rgb;
    float3 lap = 0.25f * (l + r + t + b) - c;
    float3 gx = 0.5f * (r - l), gy = 0.5f * (b - t);
    float edge = 1.0f / (1.0f + aniso * 4.0f * (dot(gx, gx) + dot(gy, gy)));
    return float4(max(c - sharp * speed * edge * lap, 0.0f), 1.0f);
  };
  for (uint k = ltid; k < 18u * 18u; k += 256u) {
    int lx = int(k % 18u) + 1, ly = int(k / 18u) + 1;
    tB[ly * 20 + lx] = pde(tA, lx, ly);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (gid.x >= u.width || gid.y >= u.height) return;
  float4 out = pde(tB, int(tid.x) + 2, int(tid.y) + 2);
  if (u.param0 != 0u) {
    const int core = (int(tid.y) + 2) * 20 + int(tid.x) + 2;
    const float w = clamp(mask_buf[uint(gid.y) * u.width + uint(gid.x)], 0.0f, 1.0f);
    out = mix(tA[core], out, w);
  }
  dst[gid.y * u.width + gid.x] = out;
}

// =============================================================================
// 12. COLOROUT + OETF + EXPLICIT GPU NaN/Inf AUDIT + PRECOMPILED FUSED GRAPH
// =============================================================================
kernel void colorout_pack16_f4(device const float4* src [[buffer(0)]],
                               device ushort4* dst [[buffer(1)]],
                               device atomic_uint* audit [[buffer(2)]],
                               constant ColorOutUniforms& u [[buffer(3)]],
                               uint2 gid [[thread_position_in_grid]]) {
  if (gid.x >= u.width || gid.y >= u.height) return;
  const uint idx = gid.y * u.width + gid.x;
  float3 rgb = src[idx].rgb;
  if (any(isnan(rgb))) atomic_fetch_add_explicit(&audit[0], 1u, memory_order_relaxed);
  if (any(isinf(rgb))) atomic_fetch_add_explicit(&audit[1], 1u, memory_order_relaxed);
  float3 out = clamp(pw_colorout_oetf(rgb, u.row0.xyz, u.row1.xyz, u.row2.xyz,
                                      u.ox0.xyz, u.ox1.xyz, u.ox2.xyz,
                                      u.ix0.xyz, u.ix1.xyz, u.ix2.xyz, u.transfer_mode),
                     0.0f, 1.0f);
  dst[idx] = ushort4(ushort(out.r * 65535.0f + 0.5f),
                     ushort(out.g * 65535.0f + 0.5f),
                     ushort(out.b * 65535.0f + 0.5f),
                     65535);
}

kernel void colorout_pack8_f4(device const float4* src [[buffer(0)]],
                              device uchar4* dst [[buffer(1)]],
                              device atomic_uint* audit [[buffer(2)]],
                              constant ColorOutUniforms& u [[buffer(3)]],
                              uint2 gid [[thread_position_in_grid]]) {
  if (gid.x >= u.width || gid.y >= u.height) return;
  const uint idx = gid.y * u.width + gid.x;
  float3 rgb = src[idx].rgb;
  if (any(isnan(rgb))) atomic_fetch_add_explicit(&audit[0], 1u, memory_order_relaxed);
  if (any(isinf(rgb))) atomic_fetch_add_explicit(&audit[1], 1u, memory_order_relaxed);
  float3 out = clamp(pw_colorout_oetf(rgb, u.row0.xyz, u.row1.xyz, u.row2.xyz,
                                      u.ox0.xyz, u.ox1.xyz, u.ox2.xyz,
                                      u.ix0.xyz, u.ix1.xyz, u.ix2.xyz, u.transfer_mode),
                     0.0f, 1.0f);
  dst[idx] = uchar4(uchar(out.r * 255.0f + 0.5f),
                    uchar(out.g * 255.0f + 0.5f),
                    uchar(out.b * 255.0f + 0.5f),
                    255);
}

kernel void colorout_blit_f4(device const float4* src [[buffer(0)]],
                             texture2d<float, access::write> dst [[texture(0)]],
                             device atomic_uint* audit [[buffer(1)]],
                             constant ColorOutUniforms& u [[buffer(2)]],
                             uint2 gid [[thread_position_in_grid]]) {
  const uint dw = dst.get_width(), dh = dst.get_height();
  if (gid.x >= dw || gid.y >= dh) return;
  const float sx = (float(gid.x) + 0.5f) * (float(u.width) / float(dw)) - 0.5f;
  const float sy = (float(gid.y) + 0.5f) * (float(u.height) / float(dh)) - 0.5f;
  const int x0 = clamp(int(floor(sx)), 0, int(u.width) - 1);
  const int y0 = clamp(int(floor(sy)), 0, int(u.height) - 1);
  const int x1 = min(x0 + 1, int(u.width) - 1);
  const int y1 = min(y0 + 1, int(u.height) - 1);
  const float fx = clamp(sx - float(x0), 0.0f, 1.0f);
  const float fy = clamp(sy - float(y0), 0.0f, 1.0f);
  float3 rgb = mix(mix(src[uint(y0) * u.width + uint(x0)].rgb, src[uint(y0) * u.width + uint(x1)].rgb, fx),
                   mix(src[uint(y1) * u.width + uint(x0)].rgb, src[uint(y1) * u.width + uint(x1)].rgb, fx), fy);
  if (any(isnan(rgb))) atomic_fetch_add_explicit(&audit[0], 1u, memory_order_relaxed);
  if (any(isinf(rgb))) atomic_fetch_add_explicit(&audit[1], 1u, memory_order_relaxed);
  float3 out = float3(dot(u.row0.xyz, rgb), dot(u.row1.xyz, rgb), dot(u.row2.xyz, rgb));
  const float headroom = (u.flags >> 8u) > 0u ? float((u.flags >> 8u) & 0xFFu) / 16.0f : 1.0f;
  const bool hi_clip = (u.transfer_mode == 4u) ? (max(out.r, max(out.g, out.b)) > headroom)
                                               : (max(out.r, max(out.g, out.b)) > 0.998f);
  const bool lo_clip = (min(out.r, min(out.g, out.b)) < 0.0005f);
  if (u.transfer_mode < 4u) out = gamut_compress_out(out, u.ox0.xyz, u.ox1.xyz, u.ox2.xyz,
                                                     u.ix0.xyz, u.ix1.xyz, u.ix2.xyz);
  out = apply_oetf(out, u.transfer_mode);
  if ((u.flags & 1u) != 0u) {
    bool stripe = (((gid.x + gid.y) >> 2u) & 1u) == 0u;
    if (hi_clip && stripe) out = float3(1.0f, 0.12f, 0.12f);
    else if (lo_clip && stripe) out = float3(0.10f, 0.35f, 1.0f);
  }
  dst.write(float4(out, 1.0f), gid);
}

// WHY: P33-1 — one scope bin per channel for a sampled display pixel. compute_scopes_f4 and
// WHY: the fused pointwise entry points both call THIS helper, so the fused histogram and the
// WHY: standalone reference cannot drift by a single bin.
static inline uint4 scope_bins4(float3 s) {
  const float luma = 0.2126f * s.r + 0.7152f * s.g + 0.0722f * s.b;
  return uint4(uint(clamp(s.r * 255.0f, 0.0f, 255.0f)),
               uint(clamp(s.g * 255.0f, 0.0f, 255.0f)),
               uint(clamp(s.b * 255.0f, 0.0f, 255.0f)),
               uint(clamp(luma * 255.0f, 0.0f, 255.0f)));
}

// WHY: P33-1 — the 2x2 sampled grid the live scopes walk: one pixel in four, anchored at (0,0).
static inline bool scope_sample_pixel(uint2 gid) { return ((gid.x | gid.y) & 1u) == 0u; }

// Live 120 Hz GPU Scopes Kernel: 256-bin R/G/B/Luma Histogram (1024 uints)
kernel void compute_scopes_f4(device const float4* src [[buffer(0)]],
                              device atomic_uint* hist4 [[buffer(1)]],
                              constant ColorOutUniforms& u [[buffer(2)]],
                              uint2 gid [[thread_position_in_grid]]) {
  const uint x = gid.x * 2u;
  const uint y = gid.y * 2u;
  if (x >= u.width || y >= u.height) return;
  float3 s = pw_colorout_oetf(src[y * u.width + x].rgb,
                              u.row0.xyz, u.row1.xyz, u.row2.xyz,
                              u.ox0.xyz, u.ox1.xyz, u.ox2.xyz,
                              u.ix0.xyz, u.ix1.xyz, u.ix2.xyz, 0u);
  const uint4 b = scope_bins4(s);
  atomic_fetch_add_explicit(&hist4[b.x], 1u, memory_order_relaxed);
  atomic_fetch_add_explicit(&hist4[256u + b.y], 1u, memory_order_relaxed);
  atomic_fetch_add_explicit(&hist4[512u + b.z], 1u, memory_order_relaxed);
  atomic_fetch_add_explicit(&hist4[768u + b.w], 1u, memory_order_relaxed);
}

// WHY: P33-1 — action constant (not a stage): the fused pass that owns the graded frame also
// WHY: carries the 1024-bin scope histogram, so the live scopes cost no second full-plane read.
// WHY: Index 33 sits right after the P18 Track B constants (0..32) declared in pointwise_math.h.
constant bool fc_pack_scopes            [[function_constant(33)]];

// Precompiled Function-Constant Fused Pointwise Graph Entry Points (Zero MSL JIT!)
kernel void fused_pointwise_f4(device const float4* src [[buffer(0)]],
                               device float4* dst [[buffer(1)]],
                               constant FusedPointwiseUniforms& u [[buffer(2)]],
                               device const float* mask_exp [[buffer(3)]],
                               device const float* mask_cb [[buffer(4)]],
                               device atomic_uint* audit [[buffer(5)]],
                               device const float4* dng_hsm [[buffer(6)]],
                               device const float4* dng_look [[buffer(7)]],
                               device const float* dng_tc [[buffer(8)]],
                               device const float* pc_lut [[buffer(9)]],
                               device const float* pc_mask_curves [[buffer(10)]],
                               device const float* pc_mask_slice [[buffer(11)]],
                               device const float* pc_mask_skin [[buffer(12)]],
                               device float4* pc_hal_q4 [[buffer(13)]],
                               device float4* pc_bloom_q4 [[buffer(14)]],
                               device const float* pc_mask_hal [[buffer(15)]],
                               device atomic_uint* scope_hist [[buffer(16)]],
                               texture2d<float, access::sample> te_map [[texture(0)]],
                               uint2 gid [[thread_position_in_grid]],
                               uint2 tid [[thread_position_in_threadgroup]],
                                    uint2 tg [[threadgroup_position_in_grid]],
                                    uint2 tgs [[threads_per_threadgroup]]) {
  (void)audit;
  // P18 Track B: this pass may be the one that ends just before the halation
  // blur, in which case it also fills the quarter-res extract (fc_hal_extract).
  threadgroup float pc_hal_ex[256];
  // WHY: P33-1 — workgroup-local 1024-bin scope histogram, the Metal twin of the HIP
  // WHY: fused_pointwise_pack* LDS histogram: every sampled pixel accumulates in threadgroup
  // WHY: memory and the workgroup merges ONE atomic per non-empty bin, so the graded frame, its
  // WHY: packed surface and the live scopes come out of a single dispatch.
  threadgroup atomic_uint scope_bins[1024];
  const uint ltid = tid.y * tgs.x + tid.x;
  const uint lsize = tgs.x * tgs.y;
  if (fc_pack_scopes) {
    for (uint b = ltid; b < 1024u; b += lsize)
      atomic_store_explicit(&scope_bins[b], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  float pc_excess = 0.0f;
  if (gid.x < u.width && gid.y < u.height) {
    const uint idx = gid.y * u.width + gid.x;
    const float2 uv = (float2(gid) + 0.5f) / float2(float(u.width), float(u.height));
    float3 rgb = eval_fused_pointwise_stages(src[idx].rgb, idx, gid, uv, u,
                                             mask_exp, mask_cb, dng_hsm, dng_look, dng_tc, te_map,
                                             pc_lut, pc_mask_curves, pc_mask_slice, pc_mask_skin,
                                             pc_hal_q4, pc_bloom_q4, pc_mask_hal);
    dst[idx] = float4(rgb, 1.0f);
    // WHY: P33-1 — the bins always use the plain (mode 0) output transform over the exact
    // WHY: graded float3 this pass just stored, which is what compute_scopes_f4 re-reads.
    if (fc_pack_scopes && scope_sample_pixel(gid)) {
      const uint4 sb = scope_bins4(pw_colorout_oetf(rgb, u.out_r0.xyz, u.out_r1.xyz, u.out_r2.xyz,
                                                    u.out_ox0.xyz, u.out_ox1.xyz, u.out_ox2.xyz,
                                                    u.out_ix0.xyz, u.out_ix1.xyz, u.out_ix2.xyz, 0u));
      atomic_fetch_add_explicit(&scope_bins[sb.x], 1u, memory_order_relaxed);
      atomic_fetch_add_explicit(&scope_bins[256u + sb.y], 1u, memory_order_relaxed);
      atomic_fetch_add_explicit(&scope_bins[512u + sb.z], 1u, memory_order_relaxed);
      atomic_fetch_add_explicit(&scope_bins[768u + sb.w], 1u, memory_order_relaxed);
    }
    if (fc_hal_extract) pc_excess = pc_hal_excess(rgb, u);
  }
  if (fc_hal_extract) {
    pc_hal_extract_blocks(pc_hal_ex, tid, tg, pc_excess, u, pc_hal_q4, pc_bloom_q4);
  }
  if (fc_pack_scopes) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint b = ltid; b < 1024u; b += lsize) {
      const uint v = atomic_load_explicit(&scope_bins[b], memory_order_relaxed);
      if (v != 0u) atomic_fetch_add_explicit(&scope_hist[b], v, memory_order_relaxed);
    }
  }
}

kernel void fused_pointwise_pack16(device const float4* src [[buffer(0)]],
                                   device ushort4* dst [[buffer(1)]],
                                   constant FusedPointwiseUniforms& u [[buffer(2)]],
                                   device const float* mask_exp [[buffer(3)]],
                                   device const float* mask_cb [[buffer(4)]],
                                   device atomic_uint* audit [[buffer(5)]],
                                   device const float4* dng_hsm [[buffer(6)]],
                                   device const float4* dng_look [[buffer(7)]],
                                   device const float* dng_tc [[buffer(8)]],
                               device const float* pc_lut [[buffer(9)]],
                               device const float* pc_mask_curves [[buffer(10)]],
                               device const float* pc_mask_slice [[buffer(11)]],
                               device const float* pc_mask_skin [[buffer(12)]],
                               device float4* pc_hal_q4 [[buffer(13)]],
                               device float4* pc_bloom_q4 [[buffer(14)]],
                               device const float* pc_mask_hal [[buffer(15)]],
                                   device atomic_uint* scope_hist [[buffer(16)]],
                                   texture2d<float, access::sample> te_map [[texture(0)]],
                                   uint2 gid [[thread_position_in_grid]],
                                   uint2 tid [[thread_position_in_threadgroup]],
                                    uint2 tg [[threadgroup_position_in_grid]],
                                    uint2 tgs [[threads_per_threadgroup]]) {
  threadgroup float pc_hal_ex[256];
  // WHY: P33-1 — Metal twin of the P31 HIP pack+scopes win: the 1024-bin histogram
  // WHY: accumulates in threadgroup memory inside the pack dispatch and each workgroup merges
  // WHY: ONE atomic per non-empty bin into VRAM instead of a full-plane compute_scopes_f4 read
  // WHY: plus one atomic per sampled pixel.
  threadgroup atomic_uint scope_bins[1024];
  const uint ltid = tid.y * tgs.x + tid.x;
  const uint lsize = tgs.x * tgs.y;
  if (fc_pack_scopes) {
    for (uint b = ltid; b < 1024u; b += lsize)
      atomic_store_explicit(&scope_bins[b], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  float pc_excess = 0.0f;
  if (gid.x < u.width && gid.y < u.height) {
    const uint idx = gid.y * u.width + gid.x;
    const float2 uv = (float2(gid) + 0.5f) / float2(float(u.width), float(u.height));
  float3 rgb = eval_fused_pointwise_stages(src[idx].rgb, idx, gid, uv, u,
                                             mask_exp, mask_cb, dng_hsm, dng_look, dng_tc, te_map,
                                             pc_lut, pc_mask_curves, pc_mask_slice, pc_mask_skin,
                                             pc_hal_q4, pc_bloom_q4, pc_mask_hal);
  if (any(isnan(rgb))) atomic_fetch_add_explicit(&audit[0], 1u, memory_order_relaxed);
    if (any(isinf(rgb))) atomic_fetch_add_explicit(&audit[1], 1u, memory_order_relaxed);
  // WHY: P33-1 — the bins always use the plain (mode 0) output transform, so they reuse the
  // WHY: pack's own evaluation whenever that is the mode the pack itself applies: one
  // WHY: evaluation, both outputs; any other transfer pays the second call instead.
  const float3 s0 = fc_pack_scopes
        ? pw_colorout_oetf(rgb, u.out_r0.xyz, u.out_r1.xyz, u.out_r2.xyz,
                           u.out_ox0.xyz, u.out_ox1.xyz, u.out_ox2.xyz,
                           u.out_ix0.xyz, u.out_ix1.xyz, u.out_ix2.xyz, 0u)
      : float3(0.0f);
  const float3 o = clamp((fc_pack_scopes && u.transfer_mode == 0u)
        ? s0 : pw_colorout_oetf(rgb, u.out_r0.xyz, u.out_r1.xyz, u.out_r2.xyz,
                                u.out_ox0.xyz, u.out_ox1.xyz, u.out_ox2.xyz,
                                u.out_ix0.xyz, u.out_ix1.xyz, u.out_ix2.xyz, u.transfer_mode),
        0.0f, 1.0f);
  dst[idx] = ushort4(ushort(o.r * 65535.0f + 0.5f),
                    ushort(o.g * 65535.0f + 0.5f),
                    ushort(o.b * 65535.0f + 0.5f),
                    65535);
  if (fc_pack_scopes && scope_sample_pixel(gid)) {
    const uint4 sb = scope_bins4(s0);
    atomic_fetch_add_explicit(&scope_bins[sb.x], 1u, memory_order_relaxed);
    atomic_fetch_add_explicit(&scope_bins[256u + sb.y], 1u, memory_order_relaxed);
    atomic_fetch_add_explicit(&scope_bins[512u + sb.z], 1u, memory_order_relaxed);
    atomic_fetch_add_explicit(&scope_bins[768u + sb.w], 1u, memory_order_relaxed);
  }
  if (fc_hal_extract) pc_excess = pc_hal_excess(rgb, u);
  }
  if (fc_hal_extract) {
    pc_hal_extract_blocks(pc_hal_ex, tid, tg, pc_excess, u, pc_hal_q4, pc_bloom_q4);
  }
  if (fc_pack_scopes) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint b = ltid; b < 1024u; b += lsize) {
      const uint v = atomic_load_explicit(&scope_bins[b], memory_order_relaxed);
      if (v != 0u) atomic_fetch_add_explicit(&scope_hist[b], v, memory_order_relaxed);
    }
  }
}

kernel void fused_pointwise_pack8(device const float4* src [[buffer(0)]],
                                  device uchar4* dst [[buffer(1)]],
                                  constant FusedPointwiseUniforms& u [[buffer(2)]],
                                  device const float* mask_exp [[buffer(3)]],
                                  device const float* mask_cb [[buffer(4)]],
                                  device atomic_uint* audit [[buffer(5)]],
                                  device const float4* dng_hsm [[buffer(6)]],
                                  device const float4* dng_look [[buffer(7)]],
                                  device const float* dng_tc [[buffer(8)]],
                               device const float* pc_lut [[buffer(9)]],
                               device const float* pc_mask_curves [[buffer(10)]],
                               device const float* pc_mask_slice [[buffer(11)]],
                               device const float* pc_mask_skin [[buffer(12)]],
                               device float4* pc_hal_q4 [[buffer(13)]],
                               device float4* pc_bloom_q4 [[buffer(14)]],
                               device const float* pc_mask_hal [[buffer(15)]],
                                  device atomic_uint* scope_hist [[buffer(16)]],
                                  texture2d<float, access::sample> te_map [[texture(0)]],
                                   uint2 gid [[thread_position_in_grid]],
                                   uint2 tid [[thread_position_in_threadgroup]],
                                   uint2 tg [[threadgroup_position_in_grid]],
                                   uint2 tgs [[threads_per_threadgroup]]) {
  threadgroup float pc_hal_ex[256];
  // WHY: P33-1 — Metal twin of the P31 HIP pack+scopes win: the 1024-bin histogram
  // WHY: accumulates in threadgroup memory inside the pack dispatch and each workgroup merges
  // WHY: ONE atomic per non-empty bin into VRAM instead of a full-plane compute_scopes_f4 read
  // WHY: plus one atomic per sampled pixel.
  threadgroup atomic_uint scope_bins[1024];
  const uint ltid = tid.y * tgs.x + tid.x;
  const uint lsize = tgs.x * tgs.y;
  if (fc_pack_scopes) {
    for (uint b = ltid; b < 1024u; b += lsize)
      atomic_store_explicit(&scope_bins[b], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  float pc_excess = 0.0f;
  if (gid.x < u.width && gid.y < u.height) {
    const uint idx = gid.y * u.width + gid.x;
    const float2 uv = (float2(gid) + 0.5f) / float2(float(u.width), float(u.height));
  float3 rgb = eval_fused_pointwise_stages(src[idx].rgb, idx, gid, uv, u,
                                             mask_exp, mask_cb, dng_hsm, dng_look, dng_tc, te_map,
                                             pc_lut, pc_mask_curves, pc_mask_slice, pc_mask_skin,
                                             pc_hal_q4, pc_bloom_q4, pc_mask_hal);
  if (any(isnan(rgb))) atomic_fetch_add_explicit(&audit[0], 1u, memory_order_relaxed);
    if (any(isinf(rgb))) atomic_fetch_add_explicit(&audit[1], 1u, memory_order_relaxed);
  // WHY: P33-1 — the bins always use the plain (mode 0) output transform, so they reuse the
  // WHY: pack's own evaluation whenever that is the mode the pack itself applies: one
  // WHY: evaluation, both outputs; any other transfer pays the second call instead.
  const float3 s0 = fc_pack_scopes
      ? pw_colorout_oetf(rgb, u.out_r0.xyz, u.out_r1.xyz, u.out_r2.xyz,
                         u.out_ox0.xyz, u.out_ox1.xyz, u.out_ox2.xyz,
                         u.out_ix0.xyz, u.out_ix1.xyz, u.out_ix2.xyz, 0u)
      : float3(0.0f);
  const float3 o = clamp((fc_pack_scopes && u.transfer_mode == 0u)
        ? s0 : pw_colorout_oetf(rgb, u.out_r0.xyz, u.out_r1.xyz, u.out_r2.xyz,
                                u.out_ox0.xyz, u.out_ox1.xyz, u.out_ox2.xyz,
                                u.out_ix0.xyz, u.out_ix1.xyz, u.out_ix2.xyz, u.transfer_mode),
        0.0f, 1.0f);
  dst[idx] = uchar4(uchar(o.r * 255.0f + 0.5f),
                     uchar(o.g * 255.0f + 0.5f),
                     uchar(o.b * 255.0f + 0.5f),
                     255);
  if (fc_pack_scopes && scope_sample_pixel(gid)) {
    const uint4 sb = scope_bins4(s0);
    atomic_fetch_add_explicit(&scope_bins[sb.x], 1u, memory_order_relaxed);
    atomic_fetch_add_explicit(&scope_bins[256u + sb.y], 1u, memory_order_relaxed);
    atomic_fetch_add_explicit(&scope_bins[512u + sb.z], 1u, memory_order_relaxed);
    atomic_fetch_add_explicit(&scope_bins[768u + sb.w], 1u, memory_order_relaxed);
  }
  if (fc_hal_extract) pc_excess = pc_hal_excess(rgb, u);
  }
  if (fc_hal_extract) {
    pc_hal_extract_blocks(pc_hal_ex, tid, tg, pc_excess, u, pc_hal_q4, pc_bloom_q4);
  }
  if (fc_pack_scopes) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint b = ltid; b < 1024u; b += lsize) {
      const uint v = atomic_load_explicit(&scope_bins[b], memory_order_relaxed);
      if (v != 0u) atomic_fetch_add_explicit(&scope_hist[b], v, memory_order_relaxed);
    }
  }
}

kernel void fused_pointwise_blit(device const float4* src [[buffer(0)]],
                                 device float4* dst [[buffer(1)]],
                                 constant FusedPointwiseUniforms& u [[buffer(2)]],
                                 device const float* mask_exp [[buffer(3)]],
                                 device const float* mask_cb [[buffer(4)]],
                                 device atomic_uint* audit [[buffer(5)]],
                                 device const float4* dng_hsm [[buffer(6)]],
                                 device const float4* dng_look [[buffer(7)]],
                                 device const float* dng_tc [[buffer(8)]],
                               device const float* pc_lut [[buffer(9)]],
                               device const float* pc_mask_curves [[buffer(10)]],
                               device const float* pc_mask_slice [[buffer(11)]],
                               device const float* pc_mask_skin [[buffer(12)]],
                               device float4* pc_hal_q4 [[buffer(13)]],
                               device float4* pc_bloom_q4 [[buffer(14)]],
                               device const float* pc_mask_hal [[buffer(15)]],
                                 texture2d<float, access::sample> te_map [[texture(0)]],
                                 texture2d<float, access::write> out_tex [[texture(1)]],
                                 uint2 gid [[thread_position_in_grid]]) {
  (void)dst;
  const uint dw = out_tex.get_width(), dh = out_tex.get_height();
  if (gid.x >= dw || gid.y >= dh) return;
  const uint sx = min(uint((float(gid.x) + 0.5f) * (float(u.width) / float(dw))), u.width - 1u);
  const uint sy = min(uint((float(gid.y) + 0.5f) * (float(u.height) / float(dh))), u.height - 1u);
  const uint idx = sy * u.width + sx;
  const float2 uv = (float2(float(sx), float(sy)) + 0.5f) / float2(float(u.width), float(u.height));
  float3 rgb = eval_fused_pointwise_stages(src[idx].rgb, idx, uint2(sx, sy), uv, u,
                                           mask_exp, mask_cb, dng_hsm, dng_look, dng_tc, te_map,
                                           pc_lut, pc_mask_curves, pc_mask_slice, pc_mask_skin,
                                           pc_hal_q4, pc_bloom_q4, pc_mask_hal);
  if (any(isnan(rgb))) atomic_fetch_add_explicit(&audit[0], 1u, memory_order_relaxed);
  if (any(isinf(rgb))) atomic_fetch_add_explicit(&audit[1], 1u, memory_order_relaxed);
  float3 o = pw_colorout_oetf(rgb, u.out_r0.xyz, u.out_r1.xyz, u.out_r2.xyz,
                              u.out_ox0.xyz, u.out_ox1.xyz, u.out_ox2.xyz,
                              u.out_ix0.xyz, u.out_ix1.xyz, u.out_ix2.xyz, u.transfer_mode);
  out_tex.write(float4(o, 1.0f), gid);
}

// =============================================================================
// 13. EXACT GPU ISO 21496-1 ADAPTIVE HDR GAIN MAP (Matched AgX Shoulder Curve!)
// =============================================================================

kernel void hdr_gainmap_from_sdr_f4(device const uchar4* sdr_rgba8 [[buffer(0)]],
                                    device const float4* hdr_scene_f4 [[buffer(1)]],
                                    device uchar* gainmap_u8 [[buffer(2)]],
                                    constant HdrGainMapUniforms& u [[buffer(3)]],
                                    uint2 gid [[thread_position_in_grid]]) {
  if (gid.x >= u.out_w || gid.y >= u.out_h) return;
  const uint out_idx = gid.y * u.out_w + gid.x;

  // 1. Exact linear luminance of the quantized SDR base pixel in output primaries
  uchar4 s8 = sdr_rgba8[out_idx];
  float3 sdr_lin = apply_eotf_inv(float3(s8.r, s8.g, s8.b) / 255.0f, u.transfer_mode);
  float y_sdr = clamp(dot(sdr_lin, u.lum_w.xyz), 0.0f, 1.0f);

  // 2. Sample pre-tonemap scene-linear Rec2020 (supports upscaled output cleanly)
  uint hx = min(u.hdr_w - 1u, uint((float(gid.x) + 0.5f) * (float(u.hdr_w) / float(u.out_w))));
  uint hy = min(u.hdr_h - 1u, uint((float(gid.y) + 0.5f) * (float(u.hdr_h) / float(u.out_h))));
  float3 sc_rec = max(hdr_scene_f4[hy * u.hdr_w + hx].rgb, 0.0f);
  float3 sc_out = max(float3(dot(u.row0.xyz, sc_rec),
                             dot(u.row1.xyz, sc_rec),
                             dot(u.row2.xyz, sc_rec)), 0.0f);
  float y_scene = dot(sc_out, u.lum_w.xyz);

  // 3. Matched HDR curve: identically y_sdr for 100% of pixels <= knee (0.00% midtone leakage!)
  const float max_lin = exp2(u.max_ev);
  float y_hdr = y_sdr;
  if (y_sdr > u.knee && y_scene > y_sdr) {
    float t = clamp((y_sdr - u.knee) / max(0.93f - u.knee, 0.01f), 0.0f, 1.0f);
    float w = t * t * (3.0f - 2.0f * t);
    float ex = max(0.0f, y_scene - u.knee);
    float span = max(max_lin - u.knee, 0.05f);
    float u_norm = ex / span;
    float hdr_raw = u.knee + span * (u_norm / pow(1.0f + pow(u_norm, 2.5f), 0.4f));
    y_hdr = mix(y_sdr, max(y_sdr, hdr_raw), w);
  }

  // 4. Exact ISO 21496-1 log2 gain encoding (gamma=1.0, min=0.0, max=max_ev)
  float ratio = (y_hdr + u.offset_k) / (y_sdr + u.offset_k);
  float log2_g = clamp(log2(max(1.0f, ratio)), 0.0f, u.max_ev);
  float norm = clamp(log2_g / max(u.max_ev, 1e-4f), 0.0f, 1.0f);
  gainmap_u8[out_idx] = uchar(clamp(norm * 255.0f + 0.5f, 0.0f, 255.0f));
}
