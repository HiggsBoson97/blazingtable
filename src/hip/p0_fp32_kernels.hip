// =============================================================================
// Blazingtable — HIP (ROCm, gfx1103 / RDNA3 wave32) pure FP32 P0 kernels.
//
// The 31 `kernel void` entry points of src/metal/p0_fp32_kernels.metal, one for
// one, with the same block geometry and the same IEEE FP32 math as the Metal
// pipeline. Zero FP16 quantization, zero early [0,1] clamp before the view
// transform, explicit NaN/Inf audit, and the fused function-constant graph
// replaced by a 64-bit runtime stage mask (see pointwise_math.hip.h).
//
// Metal `constant X& u [[buffer(n)]]` binds become by-value kernel parameters
// (HIP kernarg memory), `texture2d<write>` outputs become flat float4* /
// ushort4* / uchar4* buffers, and `texture2d<float, access::sample>` becomes a
// flat clamp-to-edge bilinear read, so headless CLI parity is exact.
// =============================================================================

#include "pointwise_math.hip.h"

// =============================================================================
// Uniform ABI locks for the blocks these kernels consume (host/device parity).
// =============================================================================
static_assert(sizeof(RawPrepFP32Uniforms) == 80, "RawPrepFP32Uniforms size mismatch");
static_assert(sizeof(FlipCropUniforms) == 40, "FlipCropUniforms size mismatch");
static_assert(sizeof(MaskShapeF32) == 48, "MaskShapeF32 size mismatch");
static_assert(sizeof(MaskEvalUniforms) == 400, "MaskEvalUniforms size mismatch");
static_assert(sizeof(MaskBlurUniforms) == 32, "MaskBlurUniforms size mismatch");
static_assert(sizeof(CombineAiDrawnMaskUniforms) == 32, "CombineAiDrawnMaskUniforms size mismatch");
static_assert(sizeof(SpatialF32Uniforms) == 32, "SpatialF32Uniforms size mismatch");
static_assert(sizeof(ToneEqUniforms) == 32, "ToneEqUniforms size mismatch");
static_assert(sizeof(ExposureInstUniforms) == 32, "ExposureInstUniforms size mismatch");
static_assert(sizeof(ColorInUniforms) == 112, "ColorInUniforms size mismatch");
static_assert(sizeof(Mat3Uniforms) == 80, "Mat3Uniforms size mismatch");
static_assert(sizeof(ColorEqualUniforms) == 128, "ColorEqualUniforms size mismatch");
static_assert(sizeof(ColorBalanceRGBUniforms) == 160, "ColorBalanceRGBUniforms size mismatch");
static_assert(sizeof(PointwiseBatchUniforms) == 16, "PointwiseBatchUniforms size mismatch");
static_assert(sizeof(BatchMaskRef) == 48, "BatchMaskRef size mismatch");
static_assert(sizeof(AgXUniforms) == 176, "AgXUniforms size mismatch");
static_assert(sizeof(SigmoidUniforms) == 128, "SigmoidUniforms size mismatch");
static_assert(sizeof(FilmicUniforms) == 32, "FilmicUniforms size mismatch");
static_assert(sizeof(ToneEqApplyF32Uniforms) == 64, "ToneEqApplyF32Uniforms size mismatch");
static_assert(sizeof(ColorOutUniforms) == 160, "ColorOutUniforms size mismatch");
static_assert(sizeof(HdrGainMapUniforms) == 96, "HdrGainMapUniforms size mismatch");
static_assert(offsetof(RawPrepFP32Uniforms, black) == 32 &&
              offsetof(RawPrepFP32Uniforms, wb_mul) == 48 &&
              offsetof(ColorOutUniforms, row0) == 16 &&
              offsetof(ColorOutUniforms, ix2) == 144,
              "uniform block layout mismatch");


// =============================================================================
// Blazingtable v0.9.4 — Pure FP32 Scene-Linear P0 Metal 4 Kernels
// Zero FP16 quantization, zero early [0,1] clamping before view transform,
// full multi-instance blendop v14 (drawn + JzAzBz parametric + raster masks),
// precompiled function-graph fusion, and explicit atomic GPU NaN/Inf audit.
// =============================================================================

__device__ __forceinline__ uint cfa_col(uint x, uint y, uint pat) {
  const uint idx = ((y & 1u) << 1) | (x & 1u);
  constexpr uint lut[4][4] = {
      {0, 1, 1, 2},
      {2, 1, 1, 0},
      {1, 0, 2, 1},
      {1, 2, 0, 1},
  };
  return lut[pat & 3u][idx];
}

__device__ __forceinline__ float sqf(float x) { return x * x; }

// HW: P33-3 — the RCD nine-tap low-pass sum of one tile element. Kept as its own function so
// HW: the vector-loading LPF loop below evaluates exactly these terms in exactly this order.
__device__ __forceinline__ float rcd_lpf9(float up0, float up1, float up2,
                                         float md0, float md1, float md2,
                                         float dn0, float dn1, float dn2) {
  return md1 + 0.5f * (up1 + dn1 + md0 + md2) + 0.25f * (up0 + up2 + dn0 + dn2);
}

// =============================================================================
// 1. PURE FP32 SINGLE-PASS SRAM EXACT RCD DEMOSAIC (4-array 16B/px, ZERO FP16!)
//    16x16 core (256 threads = 8 M4 SIMD groups), 32x32 tile -> 16.0 KB SRAM (2x occupancy).
//    Preserves full 24-bit FP32 mantissa from uint16 sensor to scene-linear float4!
// =============================================================================
extern "C" __global__ void rawprepare_rcd_singlepass_sram_f4(const ushort* raw_in, float4* rgb_out, RawPrepFP32Uniforms u) {
  const uint2 tid = uint2(threadIdx.x, threadIdx.y);
  const uint2 tgid = uint2(blockIdx.x, blockIdx.y);

  constexpr int CW = 16;
  constexpr int CH = 8;
  constexpr int TW = CW + 16;   // 32
  constexpr int TH = CH + 16;   // 24
  constexpr int TN = TW * TH;   // 768
  constexpr uint TGS = uint(CW * CH);  // 128
  // HW: P33-3 — 16-byte alignment so the vector-loading steps can read the tile as float4
  // HW: chunks; 768 floats per array is already a multiple of 4, so the LDS footprint stays
  // HW: exactly 12288 B.
  __shared__ __align__(16) float cfa[TN];
  __shared__ __align__(16) float vh[TN];
  __shared__ __align__(16) float rgb1[TN];
  __shared__ __align__(16) float tmp[TN];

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
    const float bl = bt_comp4(u.black, q);
    const float inv_rng = 1.0f / bt_max(u.white - bl, 1.0f);
    const uint ch = cfa_col(uint(bx + lx), uint(by + ly0), pat);
    const float wb = (ch == 0u) ? u.wb_mul.x : ((ch == 2u) ? u.wb_mul.z : u.wb_mul.y);
    const float scale = inv_rng * wb;
    const bool is_g = (ch == 1u);
    for (uint i = 0u; i < 6u; ++i) {
      const uint k = ltid + i * 128u;
      float v = (float(raw_in[(sy0 + i * 4u) * u.raw_width + sx]) - bl) * scale;
      if (u.hl_enabled) v = bt_min(v, u.hl_clip);
      const float val = bt_max(v, 0.0f) * u.rcd_inv_scale;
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
      gx = bt_clamp(gx, 0, W - 1);
      gy = bt_clamp(gy, 0, H - 1);

      const uint sx = uint(gx) + u.crop_left;
      const uint sy = uint(gy) + u.crop_top;
      const float raw_val = float(raw_in[sy * u.raw_width + sx]);
      const uint q = ((uint(gy) & 1u) << 1) | (uint(gx) & 1u);
      const float bl = bt_comp4(u.black, q);
      float v = (raw_val - bl) / bt_max(u.white - bl, 1.0f);
      const uint ch = cfa_col(uint(gx), uint(gy), pat);
      const float wb = (ch == 0u) ? u.wb_mul.x : ((ch == 2u) ? u.wb_mul.z : u.wb_mul.y);
      v *= wb;
      if (u.hl_enabled) v = bt_min(v, u.hl_clip);
      const float val = bt_max(v, 0.0f) * u.rcd_inv_scale;

      cfa[k] = val;
      rgb1[k] = (ch == 1u) ? val : 0.0f;
      vh[k] = 0.5f;
    }
  }
  __syncthreads();

  // Step 1: Exact RCD LPF on [1..TW-2, 1..TH-2] -> tmp[]
  // HW: P33-3 — the nine-tap LPF is a sliding window: one thread owns a 4-column chunk of two
  // HW: adjacent tile rows (88 tasks over the 128 threads) and reads every tile row as two
  // HW: aligned float4 LDS chunks, so the tile costs 23760 -> 11264 LDS bytes instead of nine
  // HW: scalar loads per element. The RCD terms and their order are untouched, so tmp[] is
  // HW: bit-identical: this is the LDS-bandwidth half of the 27.3 ms kernel, not a filter change.
  constexpr uint kLpfChunks = 8u;
  constexpr uint kLpfPairs = uint(TH - 2) / 2u;
  if (ltid < kLpfChunks * kLpfPairs) {
    const uint ck = ltid & 7u;
    const int ly = 1 + 2 * int(ltid >> 3);
    const int base = int(ck) * 4;
    const int t2 = (ck == 7u) ? 28 : base + 4;
    const uint cnt = (ck == 7u) ? 2u : 4u;
    auto v4 = [&](int row, int col) {
      return *reinterpret_cast<const float4*>(&cfa[row * TW + col]);
    };
    const float4 a0 = v4(ly - 1, base), a1 = v4(ly - 1, t2);
    const float4 b0 = v4(ly, base), b1 = v4(ly, t2);
    const float4 c0 = v4(ly + 1, base), c1 = v4(ly + 1, t2);
    const float4 d0 = v4(ly + 2, base), d1 = v4(ly + 2, t2);
    auto emit = [&](int row, uint j, float u0, float u1, float u2,
                    float m0, float m1, float m2, float e0, float e1, float e2) {
      if (j < cnt) tmp[row * TW + base + 1 + int(j)] = rcd_lpf9(u0, u1, u2, m0, m1, m2, e0, e1, e2);
    };
    emit(ly, 0u, a0.x, a0.y, a0.z, b0.x, b0.y, b0.z, c0.x, c0.y, c0.z);
    emit(ly, 1u, a0.y, a0.z, a0.w, b0.y, b0.z, b0.w, c0.y, c0.z, c0.w);
    emit(ly, 2u, a0.z, a0.w, a1.x, b0.z, b0.w, b1.x, c0.z, c0.w, c1.x);
    emit(ly, 3u, a0.w, a1.x, a1.y, b0.w, b1.x, b1.y, c0.w, c1.x, c1.y);
    emit(ly + 1, 0u, b0.x, b0.y, b0.z, c0.x, c0.y, c0.z, d0.x, d0.y, d0.z);
    emit(ly + 1, 1u, b0.y, b0.z, b0.w, c0.y, c0.z, c0.w, d0.y, d0.z, d0.w);
    emit(ly + 1, 2u, b0.z, b0.w, b1.x, c0.z, c0.w, c1.x, d0.z, d0.w, d1.x);
    emit(ly + 1, 3u, b0.w, b1.x, b1.y, c0.w, c1.x, c1.y, d0.w, d1.x, d1.y);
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
    // P31-1 — the three vertical high-pass differences share most of their taps: reading the
    // 9-row window once (and the 9-column window once) turns 42 LDS loads into 18. Same terms
    // in the same order, so the IEEE result is bit-identical: this is the LDS-bandwidth half
    // of the 27.49 ms RCD kernel (16.2 GB/s against the 66 GB/s roof), not a filter change.
    const float wm4 = cfa[o - 4 * TW], wm3 = cfa[o - 3 * TW], wm2 = cfa[o - 2 * TW];
    const float wm1 = cfa[o - TW], wc0 = cfa[o], wp1 = cfa[o + TW];
    const float wp2 = cfa[o + 2 * TW], wp3 = cfa[o + 3 * TW], wp4 = cfa[o + 4 * TW];
    const float V_Stat = bt_max(epssq,
                                sqf(wm4 - wm2 - wc0 + wp2 - 3.0f * (wm3 + wp1) + 6.0f * wm1) +
                                sqf(wm3 - wm1 - wp1 + wp3 - 3.0f * (wm2 + wp2) + 6.0f * wc0) +
                                sqf(wm2 - wc0 - wp2 + wp4 - 3.0f * (wm1 + wp3) + 6.0f * wp1));
    const float km4 = cfa[o - 4], km3 = cfa[o - 3], km2 = cfa[o - 2];
    const float km1 = cfa[o - 1], kc0 = cfa[o], kp1 = cfa[o + 1];
    const float kp2 = cfa[o + 2], kp3 = cfa[o + 3], kp4 = cfa[o + 4];
    const float H_Stat = bt_max(epssq,
                                sqf(km4 - km2 - kc0 + kp2 - 3.0f * (km3 + kp1) + 6.0f * km1) +
                                sqf(km3 - km1 - kp1 + kp3 - 3.0f * (km2 + kp2) + 6.0f * kc0) +
                                sqf(km2 - kc0 - kp2 + kp4 - 3.0f * (km1 + kp3) + 6.0f * kp1));
    vh[o] = V_Stat / (V_Stat + H_Stat);
  }
  __syncthreads();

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
    const float vhd = (bt_abs(0.5f - vhc) < bt_abs(0.5f - vhn)) ? vhn : vhc;
    const float lfpi = tmp[o];
    const float cfai = cfa[o];
    // HW: P33-3 — the north/south and west/east gradients both open with |A - B| of the same
    // HW: pair, and x - y == -(y - x) exactly in IEEE FP32, so the absolute value is computed
    // HW: once and reused: same value, same order, one subtraction and one abs saved per pair.
    const float d_ns = bt_abs(cfa[o - TW] - cfa[o + TW]);
    const float d_we = bt_abs(cfa[o - 1] - cfa[o + 1]);
    const float N_Grad = eps + d_ns + bt_abs(cfai - cfa[o - w2]) + bt_abs(cfa[o - TW] - cfa[o - w3]) + bt_abs(cfa[o - w2] - cfa[o - w4]);
    const float S_Grad = eps + d_ns + bt_abs(cfai - cfa[o + w2]) + bt_abs(cfa[o + TW] - cfa[o + w3]) + bt_abs(cfa[o + w2] - cfa[o + w4]);
    const float W_Grad = eps + d_we + bt_abs(cfai - cfa[o - 2]) + bt_abs(cfa[o - 1] - cfa[o - 3]) + bt_abs(cfa[o - 2] - cfa[o - 4]);
    const float E_Grad = eps + d_we + bt_abs(cfai - cfa[o + 2]) + bt_abs(cfa[o + 1] - cfa[o + 3]) + bt_abs(cfa[o + 2] - cfa[o + 4]);
    const float N_Est = cfa[o - TW] * (lfpi + lfpi) / (eps + lfpi + tmp[o - w2]);
    const float S_Est = cfa[o + TW] * (lfpi + lfpi) / (eps + lfpi + tmp[o + w2]);
    const float W_Est = cfa[o - 1]  * (lfpi + lfpi) / (eps + lfpi + tmp[o - 2]);
    const float E_Est = cfa[o + 1]  * (lfpi + lfpi) / (eps + lfpi + tmp[o + 2]);
    const float V_Est = (S_Grad * N_Est + N_Grad * S_Est) / (N_Grad + S_Grad);
    const float H_Est = (W_Grad * E_Est + E_Grad * W_Est) / (E_Grad + W_Grad);
    rgb1[o] = bt_max(0.0f, bt_mix(V_Est, H_Est, bt_clamp(vhd, 0.0f, 1.0f)));
  }
  __syncthreads();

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
  __syncthreads();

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
      const float P_Stat = bt_max(epssq, tmp[o_u0] + tmp[o_c] + tmp[o_d1]);
      const float Q_Stat = bt_max(epssq, tmp[o_u1 - 1] + tmp[o_c - 1] + tmp[o_d0 - 1]);
      pq_val[p] = P_Stat / (P_Stat + Q_Stat);
      pq_dst[p] = ly * TW + (lx ^ 1);
    } else {
      pq_dst[p] = -1;
    }
  }
  __syncthreads();
  for (uint p = 0u; p < kMaxPqPerThr; ++p) {
    if (pq_dst[p] >= 0) tmp[pq_dst[p]] = pq_val[p];
  }
  __syncthreads();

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
    const float pqd = (bt_abs(0.5f - pqc) < bt_abs(0.5f - pqn)) ? pqn : pqc;
    const float g = rgb1[o];
    const float NW = cfa[o - TW - 1] - rgb1[o - TW - 1];
    const float SE = cfa[o + TW + 1] - rgb1[o + TW + 1];
    const float NE = cfa[o - TW + 1] - rgb1[o - TW + 1];
    const float SW = cfa[o + TW - 1] - rgb1[o + TW - 1];
    // HW: P33-3 — the diagonal gradient pairs share their opening |A - B| term exactly as the
    // HW: Green step's pairs do, so each diagonal difference is subtracted and abs'd once.
    const float d_nwse = bt_abs(cfa[o - TW - 1] - cfa[o + TW + 1]);
    const float d_nesw = bt_abs(cfa[o - TW + 1] - cfa[o + TW - 1]);
    const float NW_G = eps + d_nwse + bt_abs(cfa[o - TW - 1] - cfa[o - w3 - 3]) + bt_abs(g - rgb1[o - w2 - 2]);
    const float SE_G = eps + d_nwse + bt_abs(cfa[o + TW + 1] - cfa[o + w3 + 3]) + bt_abs(g - rgb1[o + w2 + 2]);
    const float NE_G = eps + d_nesw + bt_abs(cfa[o - TW + 1] - cfa[o - w3 + 3]) + bt_abs(g - rgb1[o - w2 + 2]);
    const float SW_G = eps + d_nesw + bt_abs(cfa[o + TW - 1] - cfa[o + w3 - 3]) + bt_abs(g - rgb1[o + w2 - 2]);
    const float P_Est = (SE_G * NW + NW_G * SE) / (NW_G + SE_G);
    const float Q_Est = (SW_G * NE + NE_G * SW) / (NE_G + SW_G);
    tmp[o] = bt_max(0.0f, g + bt_mix(P_Est, Q_Est, bt_clamp(pqd, 0.0f, 1.0f)));
  }
  __syncthreads();

  // Step 4.3 + Writeout: Core CWxCH -> pure FP32 float4!
  const int gx = core_x + int(tid.x);
  const int gy = core_y + int(tid.y);
  if (gx >= W || gy >= H) return;
  const int lx = int(tid.x) + 8;
  const int ly = int(tid.y) + 8;
  const int o = ly * TW + lx;
  const uint ch = cfa_col(uint(lx), uint(ly), pat);
  const float inv_s = 1.0f / bt_max(u.rcd_inv_scale, 1e-6f);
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
    const float vhd = (bt_abs(0.5f - vhc) < bt_abs(0.5f - vhn)) ? vhn : vhc;
    const int w2 = 2 * TW, w3 = 3 * TW;
    const float N1 = eps + bt_abs(g - rgb1[o - w2]);
    const float S1 = eps + bt_abs(g - rgb1[o + w2]);
    const float W1 = eps + bt_abs(g - rgb1[o - 2]);
    const float E1 = eps + bt_abs(g - rgb1[o + 2]);
    const float gm_n = rgb1[o - TW], gm_s = rgb1[o + TW];
    const float gm_w = rgb1[o - 1], gm_e = rgb1[o + 1];
    const bool h_is_r = (cfa_col(uint(lx + 1), uint(ly), pat) == 0u);
    auto interp_c = [&](const float* hc, const float* vc) -> float {
      const float SNabs = bt_abs(vc[o - TW] - vc[o + TW]);
      const float EWabs = bt_abs(hc[o - 1] - hc[o + 1]);
      const float NG = N1 + SNabs + bt_abs(vc[o - TW] - vc[o - w3]);
      const float SG = S1 + SNabs + bt_abs(vc[o + TW] - vc[o + w3]);
      const float WG = W1 + EWabs + bt_abs(hc[o - 1] - hc[o - 3]);
      const float EG = E1 + EWabs + bt_abs(hc[o + 1] - hc[o + 3]);
      const float VE = (NG * (vc[o + TW] - gm_s) + SG * (vc[o - TW] - gm_n)) / (NG + SG);
      const float HE = (EG * (hc[o - 1] - gm_w) + WG * (hc[o + 1] - gm_e)) / (WG + EG);
      return g + bt_mix(VE, HE, bt_clamp(vhd, 0.0f, 1.0f));
    };
    r = h_is_r ? interp_c(cfa, tmp) : interp_c(tmp, cfa);
    b = h_is_r ? interp_c(tmp, cfa) : interp_c(cfa, tmp);
  }
  rgb_out[uint(gy) * u.out_width + uint(gx)] =
      float4(bt_max(0.0f, r * inv_s), bt_max(0.0f, g * inv_s), bt_max(0.0f, b * inv_s), 1.0f);
}

// =============================================================================
// 2. EXIF FLIP + CROP + CATMULL-ROM / BILINEAR SCALE (FP32 float4!)
// =============================================================================
__device__ __forceinline__ float2 upright_uv_to_sensor_uv(float2 uv, uint flip_mode) {
  if (flip_mode == 3u) return float2(1.0f - uv.x, 1.0f - uv.y);
  if (flip_mode == 6u) return float2(uv.y, 1.0f - uv.x);
  if (flip_mode == 5u) return float2(1.0f - uv.y, uv.x);
  return uv;
}

__device__ __forceinline__ float lanczos2_wt(float t) {
  const float ax = bt_abs(t);
  if (ax >= 2.0f) return 0.0f;
  if (ax < 1e-4f) return 1.0f;
  constexpr float kPi = 3.14159265358979323846f;
  const float px = kPi * ax;
  return (sin(px) / px) * (sin(0.5f * px) / (0.5f * px));
}

extern "C" __global__ void flip_transpose_tiled_f4(const float4* src, float4* dst, FlipCropUniforms u) {
  const uint2 tid = uint2(threadIdx.x, threadIdx.y);
  const uint2 tgid = uint2(blockIdx.x, blockIdx.y);

  __shared__ float4 tile[16][17];
  const int tx0 = int(tgid.x * 16u);
  const int ty0 = int(tgid.y * 16u);
  if (u.flip_mode == 5u) {
    const int sx = int(u.src_w) - 1 - ty0 - 15 + int(tid.x);
    const int sy = tx0 + int(tid.y);
    tile[tid.y][tid.x] = (sx >= 0 && sx < int(u.src_w) && sy >= 0 && sy < int(u.src_h))
        ? src[uint(sy) * u.src_w + uint(sx)] : bt_splat4(0.0f);
    __syncthreads();
    const uint gx = uint(tx0) + tid.x;
    const uint gy = uint(ty0) + tid.y;
    if (gx < u.dst_w && gy < u.dst_h) {
      dst[gy * u.dst_w + gx] = tile[tid.x][15u - tid.y];
    }
  } else {
    const int sx = ty0 + int(tid.x);
    const int sy = int(u.src_h) - 1 - tx0 - 15 + int(tid.y);
    tile[tid.y][tid.x] = (sx >= 0 && sx < int(u.src_w) && sy >= 0 && sy < int(u.src_h))
        ? src[uint(sy) * u.src_w + uint(sx)] : bt_splat4(0.0f);
    __syncthreads();
    const uint gx = uint(tx0) + tid.x;
    const uint gy = uint(ty0) + tid.y;
    if (gx < u.dst_w && gy < u.dst_h) {
      dst[gy * u.dst_w + gx] = tile[15u - tid.x][tid.y];
    }
  }
}

extern "C" __global__ void flip_crop_scale_f4(const float4* src, float4* dst, FlipCropUniforms u) {
  const uint2 gid = uint2(blockIdx.x * blockDim.x + threadIdx.x, blockIdx.y * blockDim.y + threadIdx.y);

  if (gid.x >= u.dst_w || gid.y >= u.dst_h) return;
  if (u.flip_mode == 0u && u.aa_mode == 0u &&
      u.src_w == u.dst_w && u.src_h == u.dst_h &&
      u.cx == 0.0f && u.cy == 0.0f && u.cw == 1.0f && u.ch == 1.0f) {
    dst[gid.y * u.dst_w + gid.x] = src[gid.y * u.src_w + gid.x];
    return;
  }
  float2 out_uv = (bt_f2_from_u2(gid) + 0.5f) / float2(float(u.dst_w), float(u.dst_h));
  // Map output UV through crop box [cx..cw, cy..ch] in upright space
  float2 up_uv = float2(bt_mix(u.cx, u.cw, out_uv.x), bt_mix(u.cy, u.ch, out_uv.y));
  float2 sen_uv = upright_uv_to_sensor_uv(up_uv, u.flip_mode);

  const float sx = sen_uv.x * float(u.src_w) - 0.5f;
  const float sy = sen_uv.y * float(u.src_h) - 0.5f;

  if (u.aa_mode != 0u) {
    const bool swapped = (u.flip_mode == 5u || u.flip_mode == 6u);
    const float step_x = bt_max(1.0f, swapped ? ((u.ch - u.cy) * float(u.src_w) / float(u.dst_h))
                                           : ((u.cw - u.cx) * float(u.src_w) / float(u.dst_w)));
    const float step_y = bt_max(1.0f, swapped ? ((u.cw - u.cx) * float(u.src_h) / float(u.dst_w))
                                           : ((u.ch - u.cy) * float(u.src_h) / float(u.dst_h)));
    if (bt_max(step_x, step_y) > 1.25f) {
      const float inv_sx = 1.0f / step_x;
      const float inv_sy = 1.0f / step_y;
      const int rx = bt_min(int(ceil(2.0f * step_x)), 16);
      const int ry = bt_min(int(ceil(2.0f * step_y)), 16);
      const int cx0 = int(floor(sx + 0.5f));
      const int cy0 = int(floor(sy + 0.5f));
      float4 acc = bt_splat4(0.0f);
      float wsum = 0.0f;
      float4 mn = bt_splat4(1e20f), mx = bt_splat4(-1e20f);
      for (int dy = -ry; dy <= ry; ++dy) {
        const int yy = bt_clamp(cy0 + dy, 0, int(u.src_h) - 1);
        const float wy = lanczos2_wt((float(cy0 + dy) - sy) * inv_sy);
        if (bt_abs(wy) < 1e-6f) continue;
        const bool in_core_y = (bt_abs(float(cy0 + dy) - sy) <= 0.75f * step_y);
        for (int dx = -rx; dx <= rx; ++dx) {
          const int xx = bt_clamp(cx0 + dx, 0, int(u.src_w) - 1);
          const float wx = lanczos2_wt((float(cx0 + dx) - sx) * inv_sx);
          const float wt = wy * wx;
          const float4 p = src[uint(yy) * u.src_w + uint(xx)];
          acc += p * wt;
          wsum += wt;
          if (in_core_y && bt_abs(float(cx0 + dx) - sx) <= 0.75f * step_x) {
            mn = bt_min(mn, p);
            mx = bt_max(mx, p);
          }
        }
      }
      if (bt_abs(wsum) > 1e-6f) {
        dst[gid.y * u.dst_w + gid.x] = bt_clamp(acc / wsum, mn, mx);
        return;
      }
    }
  }

  const int x0 = bt_clamp(int(floor(sx)), 0, int(u.src_w) - 1);
  const int y0 = bt_clamp(int(floor(sy)), 0, int(u.src_h) - 1);
  const int x1 = bt_min(x0 + 1, int(u.src_w) - 1);
  const int y1 = bt_min(y0 + 1, int(u.src_h) - 1);
  const float fx = bt_clamp(sx - float(x0), 0.0f, 1.0f);
  const float fy = bt_clamp(sy - float(y0), 0.0f, 1.0f);

  float4 c00 = src[uint(y0) * u.src_w + uint(x0)];
  float4 c10 = src[uint(y0) * u.src_w + uint(x1)];
  float4 c01 = src[uint(y1) * u.src_w + uint(x0)];
  float4 c11 = src[uint(y1) * u.src_w + uint(x1)];
  dst[gid.y * u.dst_w + gid.x] = bt_mix(bt_mix(c00, c10, fx), bt_mix(c01, c11, fx), fy);
}

// =============================================================================
// 3. FULL BLENDOP v14 MASK EVALUATOR (Drawn + JzAzBz/RGB Parametric + Raster!)
// =============================================================================
__device__ __forceinline__ float seg_dist_f32(float2 p, float2 a, float2 b) {
  float2 pa = p - a, ba = b - a;
  float h = bt_clamp(bt_dot(pa, ba) / bt_max(bt_dot(ba, ba), 1e-8f), 0.0f, 1.0f);
  return bt_length(pa - ba * h);
}

__device__ __forceinline__ float trap_factor(float val, const bt_float4& p) {
  // blendif trapezoidal membership function [p.x, p.y, p.z, p.w]
  if (val < p.x || val > p.w) return 0.0f;
  float up = (p.y > p.x + 1e-6f) ? bt_clamp((val - p.x) / (p.y - p.x), 0.0f, 1.0f) : 1.0f;
  float dn = (p.w > p.z + 1e-6f) ? bt_clamp((p.w - val) / (p.w - p.z), 0.0f, 1.0f) : 1.0f;
  return bt_min(up, dn);
}

// Exact Safdar 2017 JzAzBz from linear Rec2020
__device__ __forceinline__ float3 rec2020_to_jzazbz(float3 rgb) {
  // Rec2020 -> XYZ (D65)
  float X = 0.6369580f * rgb.x + 0.1446169f * rgb.y + 0.1688810f * rgb.z;
  float Y = 0.2627002f * rgb.x + 0.6779981f * rgb.y + 0.0593017f * rgb.z;
  float Z = 0.0000000f * rgb.x + 0.0280727f * rgb.y + 1.0609851f * rgb.z;
  float Xp = 1.15f * X - 0.15f * Z;
  float Yp = 0.66f * Y + 0.34f * X;
  float L = bt_max(0.0f, 0.41478972f * Xp + 0.579999f * Yp + 0.0146480f * Z);
  float M = bt_max(0.0f, -0.2015100f * Xp + 1.120649f * Yp + 0.0531008f * Z);
  float S = bt_max(0.0f, -0.0166008f * Xp + 0.264800f * Yp + 0.6684799f * Z);
  constexpr float c1 = 0.8359375f, c2 = 18.8515625f, c3 = 18.6875f;
  constexpr float n = 0.1593017578125f, p = 134.034375f;
  auto pq = [](float v) -> float {
    float vn = bt_pow(bt_max(v * 0.01f, 0.0f), n);
    return bt_pow((c1 + c2 * vn) / (1.0f + c3 * vn), p);
  };
  float Lp = pq(L), Mp = pq(M), Sp = pq(S);
  float Iz = 0.5f * (Lp + Mp);
  float az = 3.524000f * Lp - 4.066708f * Mp + 0.542708f * Sp;
  float bz = 0.199076f * Lp + 1.096799f * Mp - 1.295875f * Sp;
  float Jz = ((1.0f - 0.56f) * Iz) / bt_max(1.0f - 0.56f * Iz, 1e-6f);
  float Cz = sqrt(az * az + bz * bz);
  float hz = atan2(bz, az) / (2.0f * 3.14159265f);
  if (hz < 0.0f) hz += 1.0f;
  return float3(Jz, Cz, hz);
}

// WHY: P20 Track B1 — shared drawn-shape mask evaluator. The standalone mask_eval_f4
// WHY: pass and the batched multi-instance kernels both call this exact code, so an
// WHY: inline batch mask is bit-identical to the mask buffer a mask pass would write.
__device__ __forceinline__ float mask_eval_drawn(const MaskShapeF32* shapes,
                                    const float2* vertices,
                                    uint shape_count,
                                    float2 sen_uv,
                                    float aspect) {
  float drawn = 0.0f;
  for (uint i = 0; i < shape_count; ++i) {
    MaskShapeF32 s = shapes[i];
    float val = 0.0f;
    float feather = bt_max(s.feather, 0.002f);
    if (s.kind == 0u || s.kind == 1u) {
      float2 d = sen_uv - float2(s.cx, s.cy);
      d.x *= aspect;
      float ca = cos(-s.rotation), sa = sin(-s.rotation);
      float2 dr = float2(d.x * ca - d.y * sa, d.x * sa + d.y * ca);
      float rx = bt_max(s.rx * aspect, 0.002f);
      float ry = bt_max(s.ry, 0.002f);
      float nd = bt_length(float2(dr.x / rx, dr.y / ry));
      float f_norm = bt_max(feather / bt_max(bt_min(s.rx, s.ry), 0.01f), 0.02f);
      val = 1.0f - bt_smoothstep(1.0f, 1.0f + f_norm, nd);
    } else if (s.kind == 2u) {
      float2 d = sen_uv - float2(s.cx, s.cy);
      float2 nrm = float2(-sin(s.rotation), cos(s.rotation));
      float proj = bt_dot(d, nrm);
      val = bt_smoothstep(-feather, feather, proj);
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
        md = bt_min(md, seg_dist_f32(p_sc, a_sc, b_sc));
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
        val = 1.0f - bt_smoothstep(0.0f, s.feather, md);
      }
    } else if (s.kind == 3u && s.pt_count >= 1u) {
      // WHY: Aspect-correct brush stroke (1-point disc or open polyline capsule)
      const float2 p_sc = float2(sen_uv.x * aspect, sen_uv.y);
      float md = 1e9f;
      if (s.pt_count == 1u) {
        const float2 v0 = vertices[s.pt_offset];
        md = bt_length(p_sc - float2(v0.x * aspect, v0.y));
      } else {
        for (uint p = 0u; p + 1u < s.pt_count; ++p) {
          const float2 va = vertices[s.pt_offset + p];
          const float2 vb = vertices[s.pt_offset + p + 1u];
          md = bt_min(md, seg_dist_f32(p_sc, float2(va.x * aspect, va.y), float2(vb.x * aspect, vb.y)));
        }
      }
      const float half_w = bt_max(s.rx, 0.002f);
      val = 1.0f - bt_smoothstep(bt_max(half_w - feather, 0.0f), half_w + feather, md);
    } else if (s.kind == 4u && s.pt_count == 2u) {
      // WHY: Degenerate 2-vertex Path
      const float md = seg_dist_f32(sen_uv, vertices[s.pt_offset], vertices[s.pt_offset + 1u]);
      val = 1.0f - bt_smoothstep(0.0f, feather, md);
    }
    if (s.state & 4u) val = 1.0f - val;  // MASK_STATE_INVERSE
    val *= s.opacity;
    if (i == 0u) {
      drawn = val;
    } else if (s.state & 16u) {          // INTERSECTION
      drawn = bt_min(drawn, val);
    } else if (s.state & 32u) {          // DIFFERENCE
      drawn = bt_max(0.0f, drawn - val);
    } else if (s.state & 64u) {          // EXCLUSION
      drawn = bt_abs(drawn - val);
    } else {                             // UNION
      drawn = bt_max(drawn, val);
    }
  }
  return drawn;
}

extern "C" __global__ void mask_eval_f4(const float4* img, float* mask_out, const MaskShapeF32* shapes, const float2* vertices, const float* raster_buf, MaskEvalUniforms u) {
  const uint2 gid = uint2(blockIdx.x * blockDim.x + threadIdx.x, blockIdx.y * blockDim.y + threadIdx.y);

  if (gid.x >= u.width || gid.y >= u.height) return;
  const uint idx = gid.y * u.width + gid.x;
  float2 out_uv = (bt_f2_from_u2(gid) + 0.5f) / float2(float(u.width), float(u.height));
  float2 up_uv = float2(bt_mix(u.crop_cx, u.crop_cw, out_uv.x), bt_mix(u.crop_cy, u.crop_ch, out_uv.y));
  float2 sen_uv = upright_uv_to_sensor_uv(up_uv, u.flip_mode);
  const float aspect = (u.flip_mode == 5u || u.flip_mode == 6u)
                       ? (float(u.height) / bt_max(float(u.width), 1.0f))
                       : (float(u.width) / bt_max(float(u.height), 1.0f));

  const bool inclusive = (u.mask_combine & 2u) != 0u;
  float combined = inclusive ? 0.0f : 1.0f;
  bool any_component = false;

  // 1. Drawn mask shapes (in sensor space!)
  if ((u.mask_mode & 2u) && u.shape_count > 0u) {
    any_component = true;
    const float drawn = mask_eval_drawn(shapes, vertices, u.shape_count, sen_uv, aspect);
    combined = inclusive ? bt_max(combined, drawn) : bt_min(combined, drawn);
  }

  // 2. Parametric mask (exact JzAzBz + RGB channels!)
  if ((u.mask_mode & 4u) && (u.blendif & 0x7FFFu)) {
    any_component = true;
    float3 rgb = bt_max(bt_xyz(img[idx]), 0.0f);
    float gray = bt_dot(rgb, float3(0.2627f, 0.6780f, 0.0593f));
    float3 jch = rec2020_to_jzazbz(rgb);
    float pm = inclusive ? 0.0f : 1.0f;
    for (uint c = 0; c < 15u; ++c) {
      if (!(u.blendif & (1u << c))) continue;
      float v = 0.0f;
      if (c == 0u || c == 4u) v = gray;
      else if (c == 1u || c == 5u) v = rgb.x;
      else if (c == 2u || c == 6u) v = rgb.y;
      else if (c == 3u || c == 7u) v = rgb.z;
      else if (c == 8u || c == 12u) v = jch.x;
      else if (c == 9u || c == 13u) v = jch.y;
      else if (c == 10u || c == 14u) v = jch.z;
      float boost = exp2(u.blendif_boost[c]);
      float f = trap_factor(v / bt_max(boost, 1e-6f), u.blendif_params[c]);
      pm = inclusive ? bt_max(pm, f) : bt_min(pm, f);
    }
    combined = inclusive ? bt_max(combined, pm) : bt_min(combined, pm);
  }

  // 3. External raster mask (rasterfile — sampled in exact sensor space!)
  if ((u.mask_mode & 8u) && u.raster_w > 0u && u.raster_h > 0u) {
    any_component = true;
    float rx = bt_clamp(sen_uv.x * float(u.raster_w) - 0.5f, 0.0f, float(u.raster_w - 1u));
    float ry = bt_clamp(sen_uv.y * float(u.raster_h) - 0.5f, 0.0f, float(u.raster_h - 1u));
    uint x0 = uint(floor(rx)), y0 = uint(floor(ry));
    uint x1 = bt_min(x0 + 1u, u.raster_w - 1u), y1 = bt_min(y0 + 1u, u.raster_h - 1u);
    float fx = rx - float(x0), fy = ry - float(y0);
    float m00 = raster_buf[y0 * u.raster_w + x0];
    float m10 = raster_buf[y0 * u.raster_w + x1];
    float m01 = raster_buf[y1 * u.raster_w + x0];
    float m11 = raster_buf[y1 * u.raster_w + x1];
    float rv = bt_mix(bt_mix(m00, m10, fx), bt_mix(m01, m11, fx), fy);
    if (u.raster_invert) rv = 1.0f - rv;
    combined = inclusive ? bt_max(combined, rv) : bt_min(combined, rv);
  }

  if (!any_component) combined = 1.0f;
  if (u.mask_combine & 1u) combined = 1.0f - combined;
  // SINGLE SOURCE OF TRUTH for blend opacity: the mask buffer stores the final
  // blended weight (drawn/parametric/raster coverage * module blend opacity).
  // Every consumer must use mask_buf[idx] verbatim; multiplying by any module
  // opacity uniform again would square the opacity (50% masked == 25% uniform).
  mask_out[idx] = bt_clamp(combined * u.opacity, 0.0f, 1.0f);
}

// Separable affine (guided or plain) blur of an evaluated mask. Narrow parametric
// ramps used to posterize into hard bands because blendop v14 `feathering_radius`
// / `blur_radius` were decoded into `BlendOpParams` but never reached the shader.
// Two passes (horizontal then vertical) keep it O(2R) per pixel instead of O(R^2).
extern "C" __global__ void mask_blur_sep_f4(const float* src, float* dst, const float4* guide, MaskBlurUniforms u) {
  const uint2 gid = uint2(blockIdx.x * blockDim.x + threadIdx.x, blockIdx.y * blockDim.y + threadIdx.y);

  if (gid.x >= u.width || gid.y >= u.height) return;
  const uint idx = gid.y * u.width + gid.x;
  const float center = src[idx];
  if (u.radius <= 0) {
    dst[idx] = center;
    return;
  }
  const float3 gc = u.guided ? bt_max(bt_xyz(guide[idx]), 0.0f) : bt_splat3(0.0f);
  // Cap the tap count so a 64 px radius stays ~17 samples per axis.
  const int step = bt_max(1, u.radius / 8);
  float acc = 0.0f;
  float wsum = 0.0f;
  for (int t = -u.radius; t <= u.radius; t += step) {
    const int nx = int(gid.x) + (u.dir == 0u ? t : 0);
    const int ny = int(gid.y) + (u.dir == 1u ? t : 0);
    if (nx < 0 || ny < 0 || nx >= int(u.width) || ny >= int(u.height)) continue;
    const uint nidx = uint(ny) * u.width + uint(nx);
    float w = exp(-float(t * t) * u.inv_sigma_s * u.inv_sigma_s);
    if (u.guided) {
      const float3 d = bt_max(bt_xyz(guide[nidx]), 0.0f) - gc;
      w *= exp(-bt_dot(d, d) * u.inv_sigma_r * u.inv_sigma_r);
    }
    acc += w * src[nidx];
    wsum += w;
  }
  dst[idx] = wsum > 1e-8f ? acc / wsum : center;
}

// Compose an AI semantic/prompted mask with a drawn/parametric/raster mask on
// the same operation (replaces the old `if (uses_ai) ... else if (needs_mask)`
// branch that dropped shapes whenever `ai` was enabled). Safe for in-place use.
extern "C" __global__ void combine_ai_and_drawn_mask_f32(const float* ai_mask, const float* drawn_mask, float* dst_mask, CombineAiDrawnMaskUniforms u) {
  const uint2 gid = uint2(blockIdx.x * blockDim.x + threadIdx.x, blockIdx.y * blockDim.y + threadIdx.y);

  if (gid.x >= u.width || gid.y >= u.height) return;
  const uint idx = gid.y * u.width + gid.x;
  const float a = bt_clamp(ai_mask[idx], 0.0f, 1.0f);
  const float b = bt_clamp(drawn_mask[idx], 0.0f, 1.0f);
  float c = a;
  if (u.combine_op == 0u) {
    c = bt_max(a, b);           // union
  } else if (u.combine_op == 1u) {
    c = bt_min(a, b);           // intersection
  } else if (u.combine_op == 2u) {
    c = bt_max(0.0f, a - b);    // difference (ai minus drawn)
  } else if (u.combine_op == 3u) {
    c = bt_abs(a - b);         // exclusion
  }
  if (u.invert_out != 0u) c = 1.0f - c;
  dst_mask[idx] = bt_clamp(c * u.opacity, 0.0f, 1.0f);
}

// =============================================================================
// 4. STANDALONE PRECOMPILED POINTWISE KERNELS (Shared Math via pointwise_math.h)
// =============================================================================
extern "C" __global__ void colorin_f4(const float4* src, float4* dst, ColorInUniforms u, const float4* dng_hsm, const float4* dng_look, const float* dng_tc) {
  const uint2 gid = uint2(blockIdx.x * blockDim.x + threadIdx.x, blockIdx.y * blockDim.y + threadIdx.y);

  if (gid.x >= u.width || gid.y >= u.height) return;
  const uint idx = gid.y * u.width + gid.x;
  float3 rgb = bt_xyz(src[idx]);
  float3 out = float3(bt_dot(bt_xyz(u.row0), rgb), bt_dot(bt_xyz(u.row1), rgb), bt_dot(bt_xyz(u.row2), rgb));
  out = dng_apply_profile_colorin(out, dng_hsm, u.hsm_dims, dng_look, u.look_dims, dng_tc, u.has_tc, u.flare_k, u.flare_s, u.flare_a);
  dst[idx] = bt_f4(out, 1.0f);
}

extern "C" __global__ void exposure_inst_f4(const float4* src, float4* dst, const float* mask_buf, ExposureInstUniforms u) {
  const uint2 gid = uint2(blockIdx.x * blockDim.x + threadIdx.x, blockIdx.y * blockDim.y + threadIdx.y);

  if (gid.x >= u.width || gid.y >= u.height) return;
  const uint idx = gid.y * u.width + gid.x;
  float w = u.has_mask ? mask_buf[idx] : u.opacity;
  dst[idx] = bt_f4(pw_exposure(bt_xyz(src[idx]), u.black, u.scale, u.blend_mode, w), 1.0f);
}

extern "C" __global__ void channelmixerrgb_f4(const float4* src, float4* dst, const float* mask_buf, Mat3Uniforms u) {
  const uint2 gid = uint2(blockIdx.x * blockDim.x + threadIdx.x, blockIdx.y * blockDim.y + threadIdx.y);

  if (gid.x >= u.width || gid.y >= u.height) return;
  const uint idx = gid.y * u.width + gid.x;
  float w = u.has_mask ? mask_buf[idx] : u.opacity;
  dst[idx] = bt_f4(pw_channelmixer(bt_xyz(src[idx]), bt_xyz(u.row0), bt_xyz(u.row1), bt_xyz(u.row2), u.clip_neg != 0u, w), 1.0f);
}

extern "C" __global__ void colorequal_f4(const float4* src, float4* dst, const float* mask_buf, ColorEqualUniforms u) {
  const uint2 gid = uint2(blockIdx.x * blockDim.x + threadIdx.x, blockIdx.y * blockDim.y + threadIdx.y);

  if (gid.x >= u.width || gid.y >= u.height) return;
  const uint idx = gid.y * u.width + gid.x;
  float w = u.has_mask ? mask_buf[idx] : u.opacity;
  dst[idx] = bt_f4(pw_colorequal(bt_xyz(src[idx]), u.threshold, u.smoothing_hue, u.hue_shift_rad,
                                  u.sat, u.hue, u.bright, w), 1.0f);
}

extern "C" __global__ void colorbalancergb_inst_f4(const float4* src, float4* dst, const float* mask_buf, ColorBalanceRGBUniforms u) {
  const uint2 gid = uint2(blockIdx.x * blockDim.x + threadIdx.x, blockIdx.y * blockDim.y + threadIdx.y);

  if (gid.x >= u.width || gid.y >= u.height) return;
  const uint idx = gid.y * u.width + gid.x;
  float w = u.has_mask ? mask_buf[idx] : u.opacity;
  dst[idx] = bt_f4(pw_colorbalancergb(
      bt_xyz(src[idx]),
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
__device__ __forceinline__ float mask_batch_weight(const BatchMaskRef* mref,
                                      const MaskShapeF32* shapes,
                                      const float2* vertices,
                                      float2 out_uv,
                                      PointwiseBatchUniforms u) {
  const BatchMaskRef m = *mref;
  float2 up_uv = float2(bt_mix(m.crop_cx, m.crop_cw, out_uv.x), bt_mix(m.crop_cy, m.crop_ch, out_uv.y));
  float2 sen_uv = upright_uv_to_sensor_uv(up_uv, m.flip_mode);
  const float aspect = (m.flip_mode == 5u || m.flip_mode == 6u)
                       ? (float(u.height) / bt_max(float(u.width), 1.0f))
                       : (float(u.width) / bt_max(float(u.height), 1.0f));
  const bool inclusive = (m.mask_combine & 2u) != 0u;
  float combined = inclusive ? 0.0f : 1.0f;
  bool any_component = false;
  if ((m.mask_mode & 2u) && m.shape_count > 0u) {
    any_component = true;
    const float drawn = mask_eval_drawn(shapes + m.shape_base, vertices, m.shape_count, sen_uv, aspect);
    combined = inclusive ? bt_max(combined, drawn) : bt_min(combined, drawn);
  }
  if (!any_component) combined = 1.0f;
  if ((m.mask_combine & 1u) != 0u) combined = 1.0f - combined;
  return bt_clamp(combined * m.opacity, 0.0f, 1.0f);
}

// WHY: P20 Track B1 — register-resident multi-instance exposure. The whole stack runs
// WHY: in ONE full-frame dispatch: each instance is applied to the pixel held in
// WHY: registers, so N exposures cost 1 read + 1 write instead of N. The per-instance
// WHY: uniform block is the same FusedPointwiseUniforms the fused stage fills, and
// WHY: every instance calls pw_exposure identically, so the result is bit-identical
// WHY: to N sequential exposure_inst_f4 passes (0 LSB).
extern "C" __global__ void exposure_multi_f4(const float4* src, float4* dst, const FusedPointwiseUniforms* insts, const BatchMaskRef* mask_refs, const MaskShapeF32* shapes, const float2* vertices, const float4* dng_hsm, const float4* dng_look, const float* dng_tc, PointwiseBatchUniforms u, const FusedPointwiseUniforms* cin) {
  const uint2 gid = uint2(blockIdx.x * blockDim.x + threadIdx.x, blockIdx.y * blockDim.y + threadIdx.y);

  if (gid.x >= u.width || gid.y >= u.height) return;
  const uint idx = gid.y * u.width + gid.x;
  const float2 out_uv = (bt_f2_from_u2(gid) + 0.5f) / float2(float(u.width), float(u.height));
  float3 rgb = bt_xyz(src[idx]);
  // WHY: colorin is the only stage that can precede exposure: run it here so the
  // WHY: whole stack still costs ONE full-frame read + write.
  if ((u.flags & 1u) != 0u) {
    rgb = float3(bt_dot(bt_xyz(cin->cam_r0), rgb), bt_dot(bt_xyz(cin->cam_r1), rgb), bt_dot(bt_xyz(cin->cam_r2), rgb));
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
  dst[idx] = bt_f4(rgb, 1.0f);
}

// WHY: P20 Track B1 — register-resident multi-instance colorbalancergb, identical
// WHY: contract to exposure_multi_f4 (one dispatch for the whole stack, 0 LSB).
extern "C" __global__ void colorbalancergb_multi_f4(const float4* src, float4* dst, const FusedPointwiseUniforms* insts, const BatchMaskRef* mask_refs, const MaskShapeF32* shapes, const float2* vertices, const float4* dng_hsm, const float4* dng_look, const float* dng_tc, PointwiseBatchUniforms u, const FusedPointwiseUniforms* cin) {
  const uint2 gid = uint2(blockIdx.x * blockDim.x + threadIdx.x, blockIdx.y * blockDim.y + threadIdx.y);

  (void)cin;
  if (gid.x >= u.width || gid.y >= u.height) return;
  const uint idx = gid.y * u.width + gid.x;
  const float2 out_uv = (bt_f2_from_u2(gid) + 0.5f) / float2(float(u.width), float(u.height));
  float3 rgb = bt_xyz(src[idx]);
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
  dst[idx] = bt_f4(rgb, 1.0f);
}

extern "C" __global__ void agx_f4(const float4* src, float4* dst, AgXUniforms u) {
  const uint2 gid = uint2(blockIdx.x * blockDim.x + threadIdx.x, blockIdx.y * blockDim.y + threadIdx.y);

  if (gid.x >= u.width || gid.y >= u.height) return;
  const uint idx = gid.y * u.width + gid.x;
  dst[idx] = bt_f4(pw_agx(bt_xyz(src[idx]),
                           bt_xyz(u.inset_row0), bt_xyz(u.inset_row1), bt_xyz(u.inset_row2),
                           bt_xyz(u.outset_row0), bt_xyz(u.outset_row1), bt_xyz(u.outset_row2),
                           u.black_ev, u.white_ev, u.pivot_x, u.pivot_y,
                           u.contrast, u.toe_power, u.shoulder_power,
                           u.look_slope, u.look_lift, u.look_brightness, u.look_saturation,
                           u.gamma, u.target_black, u.target_white,
                           u.look_hue_mix, u.chroma_gain), 1.0f);
}

extern "C" __global__ void sigmoid_f4(const float4* src, float4* dst, SigmoidUniforms u) {
  const uint2 gid = uint2(blockIdx.x * blockDim.x + threadIdx.x, blockIdx.y * blockDim.y + threadIdx.y);

  if (gid.x >= u.width || gid.y >= u.height) return;
  const uint idx = gid.y * u.width + gid.x;
  dst[idx] = bt_f4(pw_sigmoid(bt_xyz(src[idx]),
                               bt_xyz(u.inset_row0), bt_xyz(u.inset_row1), bt_xyz(u.inset_row2),
                               bt_xyz(u.outset_row0), bt_xyz(u.outset_row1), bt_xyz(u.outset_row2),
                               u.contrast, u.skew, u.white_target, u.black_target,
                               u.hue_preservation, u.color_processing), 1.0f);
}

extern "C" __global__ void filmicrgb_f4(const float4* src, float4* dst, FilmicUniforms u) {
  const uint2 gid = uint2(blockIdx.x * blockDim.x + threadIdx.x, blockIdx.y * blockDim.y + threadIdx.y);

  if (gid.x >= u.width || gid.y >= u.height) return;
  const uint idx = gid.y * u.width + gid.x;
  dst[idx] = bt_f4(pw_filmicrgb(bt_xyz(src[idx]), u.grey_source, u.black_ev, u.white_ev,
                                 u.contrast, u.saturation, u.output_power), 1.0f);
}

extern "C" __global__ void toneequal_q4_extract_f4(const float4* src, float* map_out, SpatialF32Uniforms u) {
  const uint2 gid = uint2(blockIdx.x * blockDim.x + threadIdx.x, blockIdx.y * blockDim.y + threadIdx.y);

  if (gid.x >= u.param0 || gid.y >= u.param1) return;
  uint sx = bt_min(gid.x * 4u + 1u, u.width - 1u);
  uint sy = bt_min(gid.y * 4u + 1u, u.height - 1u);
  float3 rgb = bt_max(bt_xyz(src[sy * u.width + sx]) - bt_splat3(u.f1), 1e-6f);
  float lum = bt_dot(rgb, float3(0.2627f, 0.6780f, 0.0593f));
  map_out[gid.y * u.param0 + gid.x] = bt_log2(bt_max(lum, 1e-6f)) + u.f0;
}

extern "C" __global__ void toneequal_filter_q4_h(const float* src, float* dst, ToneEqUniforms u) {
  const uint2 gid = uint2(blockIdx.x * blockDim.x + threadIdx.x, blockIdx.y * blockDim.y + threadIdx.y);

  if (gid.x >= u.map_w || gid.y >= u.map_h) return;
  const int W = int(u.map_w), x = int(gid.x);
  const uint row = gid.y * u.map_w;
  const float center = src[row + gid.x];
  const float inv_2sr2 = 1.0f / bt_max(2.0f * u.sigma_range * u.sigma_range, 0.05f);
  float sum = 0.0f, wsum = 0.0f;
  constexpr int off[9] = {-8, -6, -4, -2, 0, 2, 4, 6, 8};
  constexpr float sw[9] = {0.13f, 0.32f, 0.60f, 0.88f, 1.0f, 0.88f, 0.60f, 0.32f, 0.13f};
  for (int i = 0; i < 9; ++i) {
    float v = src[row + uint(bt_clamp(x + off[i], 0, W - 1))];
    float d = v - center;
    float w = sw[i] * exp(-d * d * inv_2sr2);
    sum += v * w;
    wsum += w;
  }
  dst[row + gid.x] = sum / bt_max(wsum, 1e-6f);
}

// WHY: the vertical pass feeds toneequal_apply_f4's flat one-float-per-texel map through
// WHY: bt_bilerp_clamp1, so it stores lum_ev as a scalar instead of a float4 texel.
extern "C" __global__ void toneequal_filter_q4_v(const float* src, float* dst_map, ToneEqUniforms u) {
  const uint2 gid = uint2(blockIdx.x * blockDim.x + threadIdx.x, blockIdx.y * blockDim.y + threadIdx.y);

  if (gid.x >= u.map_w || gid.y >= u.map_h) return;
  const int H = int(u.map_h), y = int(gid.y);
  const float center = src[gid.y * u.map_w + gid.x];
  const float inv_2sr2 = 1.0f / bt_max(2.0f * u.sigma_range * u.sigma_range, 0.05f);
  float sum = 0.0f, wsum = 0.0f;
  constexpr int off[9] = {-8, -6, -4, -2, 0, 2, 4, 6, 8};
  constexpr float sw[9] = {0.13f, 0.32f, 0.60f, 0.88f, 1.0f, 0.88f, 0.60f, 0.32f, 0.13f};
  for (int i = 0; i < 9; ++i) {
    float v = src[uint(bt_clamp(y + off[i], 0, H - 1)) * u.map_w + gid.x];
    float d = v - center;
    float w = sw[i] * exp(-d * d * inv_2sr2);
    sum += v * w;
    wsum += w;
  }
  float lum_ev = bt_clamp(sum / bt_max(wsum, 1e-6f), -8.0f, 0.0f);
  dst_map[gid.y * u.map_w + gid.x] = lum_ev;
}

extern "C" __global__ void toneequal_apply_f4(const float4* src, float4* dst, const float* te_map, uint te_w, uint te_h, ToneEqApplyF32Uniforms u, const float* mask_buf) {
  const uint2 gid = uint2(blockIdx.x * blockDim.x + threadIdx.x, blockIdx.y * blockDim.y + threadIdx.y);

  if (gid.x >= u.width || gid.y >= u.height) return;
  float2 uv = (bt_f2_from_u2(gid) + 0.5f) / float2(float(u.width), float(u.height));
  float ev_lum = bt_bilerp_clamp1(te_map, te_w, te_h, uv);
  const uint idx = gid.y * u.width + gid.x;
  const float w = u.has_mask ? mask_buf[idx] : u.opacity;
  dst[idx] = bt_f4(pw_toneequal(bt_xyz(src[idx]), ev_lum, u.ev, w), 1.0f);
}

extern "C" __global__ void denoise_dual_sram_f4(const float4* src, float4* dst, SpatialF32Uniforms u) {
  const uint2 tid = uint2(threadIdx.x, threadIdx.y);
  const uint2 tgid = uint2(blockIdx.x, blockIdx.y);
  const uint2 gid = uint2(blockIdx.x * blockDim.x + threadIdx.x, blockIdx.y * blockDim.y + threadIdx.y);

  // P31-1 — 32x16 core over a 38x22 SOA tile (512 threads, 20.1 KB SRAM, 2 workgroups per
  // CU). The stencil reach is exactly the tile: pass 2 (st=2) covers the 36x20 pass-1 region
  // and pass 1 (st=1) covers the whole tile, so no margin row is loaded and thrown away. The
  // global over-read drops from 576/256 = 2.25x to 836/512 = 1.63x, and the core-relative
  // geometry of both stencils is unchanged, so every output pixel is bit-identical.
  constexpr uint DTW = 38u, DTH = 22u;
  constexpr uint DTN = DTW * DTH;  // 836
  constexpr uint DCORE_X = 3u, DCORE_Y = 3u;
  __shared__ float tAr[DTN], tAg[DTN], tAb[DTN];
  __shared__ float tBr[DTN], tBg[DTN], tBb[DTN];
  const int W = int(u.width), H = int(u.height);
  const int bx = int(tgid.x * 32u) - int(DCORE_X), by = int(tgid.y * 16u) - int(DCORE_Y);
  const uint ltid = tid.y * 32u + tid.x;
  constexpr float kLog2E = 1.4426950408889634f;
  const float inv_s_l2 = kLog2E / bt_max(u.f0, 1e-5f);
  const uint src_flip = u.param0;
  for (uint k = ltid; k < DTN; k += 512u) {
    int gx = bt_clamp(bx + int(k % DTW), 0, W - 1);
    int gy = bt_clamp(by + int(k / DTW), 0, H - 1);
    const uint idx = (src_flip == 0u) ? (uint(gy) * u.width + uint(gx))
                   : (src_flip == 6u) ? (uint(W - 1 - gx) * u.height + uint(gy))
                                      : (uint(gx) * u.height + uint(H - 1 - gy));
    float3 p = bt_xyz(src[idx]);
    tAr[k] = p.x; tAg[k] = p.y; tAb[k] = p.z;
  }
  __syncthreads();
  auto step = [&](const float* rT, const float* gT, const float* bT,
                  int lx, int ly, int st, float thr) -> float3 {
    const int cidx = ly * int(DTW) + lx;
    const float3 c = float3(rT[cidx], gT[cidx], bT[cidx]);
    // HW: P30-3 — the 3x3 range stencil is unrolled with the bilinear tap weights folded
    // HW: into compile-time constants, so the eight exp2/dot pairs issue back to back with
    // HW: no centre-pixel branch to schedule around. The accumulation order is unchanged,
    // HW: so every output is bit-identical to the looped form.
    float3 acc = c * 0.25f;
    float ws = 0.25f;
    const int n00 = (ly - st) * int(DTW) + lx - st;
    const int n01 = (ly - st) * int(DTW) + lx;
    const int n02 = (ly - st) * int(DTW) + lx + st;
    const int n10 = ly * int(DTW) + lx - st;
    const int n12 = ly * int(DTW) + lx + st;
    const int n20 = (ly + st) * int(DTW) + lx - st;
    const int n21 = (ly + st) * int(DTW) + lx;
    const int n22 = (ly + st) * int(DTW) + lx + st;
    {
      const float3 p = float3(rT[n00], gT[n00], bT[n00]);
      const float3 d = p - c;
      const float w = 0.0625f * exp2(-bt_dot(d, d) * inv_s_l2);
      acc += p * w; ws += w;
    }
    {
      const float3 p = float3(rT[n01], gT[n01], bT[n01]);
      const float3 d = p - c;
      const float w = 0.125f * exp2(-bt_dot(d, d) * inv_s_l2);
      acc += p * w; ws += w;
    }
    {
      const float3 p = float3(rT[n02], gT[n02], bT[n02]);
      const float3 d = p - c;
      const float w = 0.0625f * exp2(-bt_dot(d, d) * inv_s_l2);
      acc += p * w; ws += w;
    }
    {
      const float3 p = float3(rT[n10], gT[n10], bT[n10]);
      const float3 d = p - c;
      const float w = 0.125f * exp2(-bt_dot(d, d) * inv_s_l2);
      acc += p * w; ws += w;
    }
    {
      const float3 p = float3(rT[n12], gT[n12], bT[n12]);
      const float3 d = p - c;
      const float w = 0.125f * exp2(-bt_dot(d, d) * inv_s_l2);
      acc += p * w; ws += w;
    }
    {
      const float3 p = float3(rT[n20], gT[n20], bT[n20]);
      const float3 d = p - c;
      const float w = 0.0625f * exp2(-bt_dot(d, d) * inv_s_l2);
      acc += p * w; ws += w;
    }
    {
      const float3 p = float3(rT[n21], gT[n21], bT[n21]);
      const float3 d = p - c;
      const float w = 0.125f * exp2(-bt_dot(d, d) * inv_s_l2);
      acc += p * w; ws += w;
    }
    {
      const float3 p = float3(rT[n22], gT[n22], bT[n22]);
      const float3 d = p - c;
      const float w = 0.0625f * exp2(-bt_dot(d, d) * inv_s_l2);
      acc += p * w; ws += w;
    }
    const float3 base = acc / bt_max(ws, 1e-6f);
    const float3 det = c - base;
    const float3 shrunk = bt_sign(det) * bt_max(bt_abs(det) - bt_splat3(thr), 0.0f);
    return base + shrunk;
  };
  constexpr uint DP1W = DTW - 2u, DP1H = DTH - 2u;
  for (uint k = ltid; k < DP1W * DP1H; k += 512u) {
    const int lx = int(k % DP1W) + 1, ly = int(k / DP1W) + 1;
    const float3 o1 = step(tAr, tAg, tAb, lx, ly, 1, u.f1);
    const int di = ly * int(DTW) + lx;
    tBr[di] = o1.x; tBg[di] = o1.y; tBb[di] = o1.z;
  }
  __syncthreads();
  if (gid.x >= u.width || gid.y >= u.height) return;
  dst[gid.y * u.width + gid.x] =
      bt_f4(step(tBr, tBg, tBb, int(tid.x) + int(DCORE_X), int(tid.y) + int(DCORE_Y), 2, u.f2),
            1.0f);
}

// `mask_buf` (buffer 3) is the generic blendop v14 mask weight produced by
// mask_eval_f4 (drawn / parametric / raster) or the AI refine pass. When
// `u.param0 != 0` every diffusion pass is blended with the untouched input at
// that pixel, so the module diffuses only inside its mask and the outside stays
// bit-exact (no post-blend double-pass, no extra full-frame copy).
extern "C" __global__ void diffuse_sram4_f4(const float4* src, float4* dst, SpatialF32Uniforms u, const float* mask_buf) {
  const uint2 tid = uint2(threadIdx.x, threadIdx.y);
  const uint2 tgid = uint2(blockIdx.x, blockIdx.y);
  const uint2 gid = uint2(blockIdx.x * blockDim.x + threadIdx.x, blockIdx.y * blockDim.y + threadIdx.y);

  // 20x20 FP32 tile (6.4 KB x 2 = 12.8 KB SRAM < 32 KB) -> 16x16 core, 2 iters per pass
  __shared__ float4 tA[20 * 20];
  __shared__ float4 tB[20 * 20];
  const int W = int(u.width), H = int(u.height);
  const int bx = int(tgid.x * 16) - 2, by = int(tgid.y * 16) - 2;
  const uint ltid = tid.y * 16u + tid.x;
  const float sharp = u.f0, speed = u.f1, aniso = u.f2;
  for (uint k = ltid; k < 400u; k += 256u) {
    int gx = bt_clamp(bx + int(k % 20u), 0, W - 1);
    int gy = bt_clamp(by + int(k / 20u), 0, H - 1);
    tA[k] = src[uint(gy) * u.width + uint(gx)];
  }
  __syncthreads();
  auto pde = [&](const float4* inT, int lx, int ly) -> float4 {
    float3 c = bt_xyz(inT[ly * 20 + lx]);
    float3 l = bt_xyz(inT[ly * 20 + lx - 1]), r = bt_xyz(inT[ly * 20 + lx + 1]);
    float3 t = bt_xyz(inT[(ly - 1) * 20 + lx]), b = bt_xyz(inT[(ly + 1) * 20 + lx]);
    float3 lap = 0.25f * (l + r + t + b) - c;
    float3 gx = 0.5f * (r - l), gy = 0.5f * (b - t);
    float edge = 1.0f / (1.0f + aniso * 4.0f * (bt_dot(gx, gx) + bt_dot(gy, gy)));
    return bt_f4(bt_max(c - sharp * speed * edge * lap, 0.0f), 1.0f);
  };
  for (uint k = ltid; k < 18u * 18u; k += 256u) {
    int lx = int(k % 18u) + 1, ly = int(k / 18u) + 1;
    tB[ly * 20 + lx] = pde(tA, lx, ly);
  }
  __syncthreads();
  if (gid.x >= u.width || gid.y >= u.height) return;
  float4 out = pde(tB, int(tid.x) + 2, int(tid.y) + 2);
  if (u.param0 != 0u) {
    const int core = (int(tid.y) + 2) * 20 + int(tid.x) + 2;
    const float w = bt_clamp(mask_buf[uint(gid.y) * u.width + uint(gid.x)], 0.0f, 1.0f);
    out = bt_mix(tA[core], out, w);
  }
  dst[gid.y * u.width + gid.x] = out;
}

// =============================================================================
// 12. COLOROUT + OETF + EXPLICIT GPU NaN/Inf AUDIT + PRECOMPILED FUSED GRAPH
// =============================================================================
extern "C" __global__ void colorout_pack16_f4(const float4* src, ushort4* dst, unsigned int* audit, ColorOutUniforms u) {
  const uint2 gid = uint2(blockIdx.x * blockDim.x + threadIdx.x, blockIdx.y * blockDim.y + threadIdx.y);

  if (gid.x >= u.width || gid.y >= u.height) return;
  const uint idx = gid.y * u.width + gid.x;
  float3 rgb = bt_xyz(src[idx]);
  if (bt_any_nan(rgb)) atomicAdd(&audit[0], 1u);
  if (bt_any_inf(rgb)) atomicAdd(&audit[1], 1u);
  float3 out = bt_clamp(pw_colorout_oetf(rgb, bt_xyz(u.row0), bt_xyz(u.row1), bt_xyz(u.row2),
                                      bt_xyz(u.ox0), bt_xyz(u.ox1), bt_xyz(u.ox2),
                                      bt_xyz(u.ix0), bt_xyz(u.ix1), bt_xyz(u.ix2), u.transfer_mode),
                     0.0f, 1.0f);
  dst[idx] = ushort4(ushort(out.x * 65535.0f + 0.5f),
                     ushort(out.y * 65535.0f + 0.5f),
                     ushort(out.z * 65535.0f + 0.5f),
                     65535);
}

extern "C" __global__ void colorout_pack8_f4(const float4* src, uchar4* dst, unsigned int* audit, ColorOutUniforms u) {
  const uint2 gid = uint2(blockIdx.x * blockDim.x + threadIdx.x, blockIdx.y * blockDim.y + threadIdx.y);

  if (gid.x >= u.width || gid.y >= u.height) return;
  const uint idx = gid.y * u.width + gid.x;
  float3 rgb = bt_xyz(src[idx]);
  if (bt_any_nan(rgb)) atomicAdd(&audit[0], 1u);
  if (bt_any_inf(rgb)) atomicAdd(&audit[1], 1u);
  float3 out = bt_clamp(pw_colorout_oetf(rgb, bt_xyz(u.row0), bt_xyz(u.row1), bt_xyz(u.row2),
                                      bt_xyz(u.ox0), bt_xyz(u.ox1), bt_xyz(u.ox2),
                                      bt_xyz(u.ix0), bt_xyz(u.ix1), bt_xyz(u.ix2), u.transfer_mode),
                     0.0f, 1.0f);
  dst[idx] = uchar4(uchar(out.x * 255.0f + 0.5f),
                    uchar(out.y * 255.0f + 0.5f),
                    uchar(out.z * 255.0f + 0.5f),
                    255);
}

extern "C" __global__ void colorout_blit_f4(const float4* src, float4* dst, uint dst_w, uint dst_h, unsigned int* audit, ColorOutUniforms u) {
  const uint2 gid = uint2(blockIdx.x * blockDim.x + threadIdx.x, blockIdx.y * blockDim.y + threadIdx.y);

  const uint dw = dst_w, dh = dst_h;
  if (gid.x >= dw || gid.y >= dh) return;
  const float sx = (float(gid.x) + 0.5f) * (float(u.width) / float(dw)) - 0.5f;
  const float sy = (float(gid.y) + 0.5f) * (float(u.height) / float(dh)) - 0.5f;
  const int x0 = bt_clamp(int(floor(sx)), 0, int(u.width) - 1);
  const int y0 = bt_clamp(int(floor(sy)), 0, int(u.height) - 1);
  const int x1 = bt_min(x0 + 1, int(u.width) - 1);
  const int y1 = bt_min(y0 + 1, int(u.height) - 1);
  const float fx = bt_clamp(sx - float(x0), 0.0f, 1.0f);
  const float fy = bt_clamp(sy - float(y0), 0.0f, 1.0f);
  float3 rgb = bt_mix(bt_mix(bt_xyz(src[uint(y0) * u.width + uint(x0)]), bt_xyz(src[uint(y0) * u.width + uint(x1)]), fx),
                   bt_mix(bt_xyz(src[uint(y1) * u.width + uint(x0)]), bt_xyz(src[uint(y1) * u.width + uint(x1)]), fx), fy);
  if (bt_any_nan(rgb)) atomicAdd(&audit[0], 1u);
  if (bt_any_inf(rgb)) atomicAdd(&audit[1], 1u);
  float3 out = float3(bt_dot(bt_xyz(u.row0), rgb), bt_dot(bt_xyz(u.row1), rgb), bt_dot(bt_xyz(u.row2), rgb));
  const float headroom = (u.flags >> 8u) > 0u ? float((u.flags >> 8u) & 0xFFu) / 16.0f : 1.0f;
  const bool hi_clip = (u.transfer_mode == 4u) ? (bt_max(out.x, bt_max(out.y, out.z)) > headroom)
                                               : (bt_max(out.x, bt_max(out.y, out.z)) > 0.998f);
  const bool lo_clip = (bt_min(out.x, bt_min(out.y, out.z)) < 0.0005f);
  if (u.transfer_mode < 4u) out = gamut_compress_out(out, bt_xyz(u.ox0), bt_xyz(u.ox1), bt_xyz(u.ox2),
                                                     bt_xyz(u.ix0), bt_xyz(u.ix1), bt_xyz(u.ix2));
  out = apply_oetf(out, u.transfer_mode);
  if ((u.flags & 1u) != 0u) {
    bool stripe = (((gid.x + gid.y) >> 2u) & 1u) == 0u;
    if (hi_clip && stripe) out = float3(1.0f, 0.12f, 0.12f);
    else if (lo_clip && stripe) out = float3(0.10f, 0.35f, 1.0f);
  }
  dst[gid.y * dst_w + gid.x] = bt_f4(out, 1.0f);
}

// P31-1 — one scope bin per channel for a sampled display pixel. compute_scopes_f4 and the
// fused colorout pack entry points both call THIS helper, so the fused histogram and the
// standalone reference cannot drift by a single bin.
__device__ __forceinline__ uint4 scope_bins4(float3 s) {
  const float luma = 0.2126f * s.x + 0.7152f * s.y + 0.0722f * s.z;
  return uint4(uint(bt_clamp(s.x * 255.0f, 0.0f, 255.0f)),
               uint(bt_clamp(s.y * 255.0f, 0.0f, 255.0f)),
               uint(bt_clamp(s.z * 255.0f, 0.0f, 255.0f)),
               uint(bt_clamp(luma * 255.0f, 0.0f, 255.0f)));
}

// P31-1 — the 2x2 sampled grid the live scopes walk: one pixel in four, anchored at (0,0).
__device__ __forceinline__ bool scope_sample_pixel(uint2 gid) {
  return ((gid.x | gid.y) & 1u) == 0u;
}

// Live 120 Hz GPU Scopes Kernel: 256-bin R/G/B/Luma Histogram (1024 uints)
extern "C" __global__ void compute_scopes_f4(const float4* src, unsigned int* hist4, ColorOutUniforms u) {
  const uint2 gid = uint2(blockIdx.x * blockDim.x + threadIdx.x, blockIdx.y * blockDim.y + threadIdx.y);

  const uint x = gid.x * 2u;
  const uint y = gid.y * 2u;
  if (x >= u.width || y >= u.height) return;
  float3 s = pw_colorout_oetf(bt_xyz(src[y * u.width + x]),
                              bt_xyz(u.row0), bt_xyz(u.row1), bt_xyz(u.row2),
                              bt_xyz(u.ox0), bt_xyz(u.ox1), bt_xyz(u.ox2),
                              bt_xyz(u.ix0), bt_xyz(u.ix1), bt_xyz(u.ix2), 0u);
  const uint4 b = scope_bins4(s);
  atomicAdd(&hist4[b.x], 1u);
  atomicAdd(&hist4[256u + b.y], 1u);
  atomicAdd(&hist4[512u + b.z], 1u);
  atomicAdd(&hist4[768u + b.w], 1u);
}

// Precompiled Function-Constant Fused Pointwise Graph Entry Points (Zero MSL JIT!)
extern "C" __global__ void fused_pointwise_f4(const float4* src, float4* dst, FusedPointwiseUniforms u, const float* mask_exp, const float* mask_cb, unsigned int* audit, const float4* dng_hsm, const float4* dng_look, const float* dng_tc, const float* pc_lut, const float* pc_mask_curves, const float* pc_mask_slice, const float* pc_mask_skin, float4* pc_hal_q4, float4* pc_bloom_q4, const float* pc_mask_hal, const float* te_map, uint te_w, uint te_h, uint64_t stage_mask) {
  const uint2 gid = uint2(blockIdx.x * blockDim.x + threadIdx.x, blockIdx.y * blockDim.y + threadIdx.y);
  const uint2 tid = uint2(threadIdx.x, threadIdx.y);
  const uint2 tg = uint2(blockIdx.x, blockIdx.y);

  (void)audit;
  // P18 Track B: this pass may be the one that ends just before the halation
  // blur, in which case it also fills the quarter-res extract (fc_hal_extract).
  __shared__ float pc_hal_ex[256];
  float pc_excess = 0.0f;
  if (gid.x < u.width && gid.y < u.height) {
    const uint idx = gid.y * u.width + gid.x;
    const float2 uv = (bt_f2_from_u2(gid) + 0.5f) / float2(float(u.width), float(u.height));
    float3 rgb = eval_fused_pointwise_stages_dyn(bt_xyz(src[idx]), idx, gid, uv, u,
                                             mask_exp, mask_cb, dng_hsm, dng_look, dng_tc, te_map, te_w, te_h,
                                             pc_lut, pc_mask_curves, pc_mask_slice, pc_mask_skin,
                                             pc_hal_q4, pc_bloom_q4, pc_mask_hal,
        stage_mask, u.mask_flags);
    dst[idx] = bt_f4(rgb, 1.0f);
    if ((stage_mask & STAGE_HAL_EXTRACT) != 0ull) pc_excess = pc_hal_excess(rgb, u);
  }
  if ((stage_mask & STAGE_HAL_EXTRACT) != 0ull) {
    pc_hal_extract_blocks(pc_hal_ex, tid, tg, pc_excess, u, pc_hal_q4, pc_bloom_q4);
  }
}

extern "C" __global__ void fused_pointwise_pack16(const float4* src, ushort4* dst, FusedPointwiseUniforms u, const float* mask_exp, const float* mask_cb, unsigned int* audit, const float4* dng_hsm, const float4* dng_look, const float* dng_tc, const float* pc_lut, const float* pc_mask_curves, const float* pc_mask_slice, const float* pc_mask_skin, float4* pc_hal_q4, float4* pc_bloom_q4, const float* pc_mask_hal, const float* te_map, uint te_w, uint te_h, uint64_t stage_mask, unsigned int* scope_hist) {
  const uint2 gid = uint2(blockIdx.x * blockDim.x + threadIdx.x, blockIdx.y * blockDim.y + threadIdx.y);
  const uint2 tid = uint2(threadIdx.x, threadIdx.y);
  const uint2 tg = uint2(blockIdx.x, blockIdx.y);

  __shared__ float pc_hal_ex[256];
  // P31-1 — the 1024-bin scope histogram accumulates in LDS for the whole workgroup and is
  // merged into VRAM with ONE atomic per non-empty bin instead of one per sampled pixel, so
  // the final frame is read, graded, packed and histogrammed in a single dispatch.
  __shared__ unsigned int scope_bins[1024];
  const uint ltid = tid.y * blockDim.x + tid.x;
  const uint lsize = blockDim.x * blockDim.y;
  if (scope_hist != nullptr) {
    for (uint b = ltid; b < 1024u; b += lsize) scope_bins[b] = 0u;
    __syncthreads();
  }
  float pc_excess = 0.0f;
  if (gid.x < u.width && gid.y < u.height) {
  const uint idx = gid.y * u.width + gid.x;
  const float2 uv = (bt_f2_from_u2(gid) + 0.5f) / float2(float(u.width), float(u.height));
  float3 rgb = eval_fused_pointwise_stages_dyn(bt_xyz(src[idx]), idx, gid, uv, u,
                                           mask_exp, mask_cb, dng_hsm, dng_look, dng_tc, te_map, te_w, te_h,
                                           pc_lut, pc_mask_curves, pc_mask_slice, pc_mask_skin,
                                           pc_hal_q4, pc_bloom_q4, pc_mask_hal,
        stage_mask, u.mask_flags);
  if (bt_any_nan(rgb)) atomicAdd(&audit[0], 1u);
  if (bt_any_inf(rgb)) atomicAdd(&audit[1], 1u);
  // P31-1 — the scope bins always use the plain (mode 0) output transform, so they reuse the
  // pack transform whenever that is the mode the pack itself applies: one evaluation, both
  // outputs. Any other transfer pays for the second call rather than sharing a wrong one.
  const float3 s0 = pw_colorout_oetf(rgb, bt_xyz(u.out_r0), bt_xyz(u.out_r1), bt_xyz(u.out_r2),
                                     bt_xyz(u.out_ox0), bt_xyz(u.out_ox1), bt_xyz(u.out_ox2),
                                     bt_xyz(u.out_ix0), bt_xyz(u.out_ix1), bt_xyz(u.out_ix2), 0u);
  float3 o = bt_clamp(u.transfer_mode == 0u ? s0
          : pw_colorout_oetf(rgb, bt_xyz(u.out_r0), bt_xyz(u.out_r1), bt_xyz(u.out_r2),
                             bt_xyz(u.out_ox0), bt_xyz(u.out_ox1), bt_xyz(u.out_ox2),
                             bt_xyz(u.out_ix0), bt_xyz(u.out_ix1), bt_xyz(u.out_ix2), u.transfer_mode),
                    0.0f, 1.0f);
  dst[idx] = ushort4(ushort(o.x * 65535.0f + 0.5f),
                     ushort(o.y * 65535.0f + 0.5f),
                     ushort(o.z * 65535.0f + 0.5f),
                     65535);
  if (scope_hist != nullptr && scope_sample_pixel(gid)) {
    const uint4 sb = scope_bins4(s0);
    atomicAdd(&scope_bins[sb.x], 1u);
    atomicAdd(&scope_bins[256u + sb.y], 1u);
    atomicAdd(&scope_bins[512u + sb.z], 1u);
    atomicAdd(&scope_bins[768u + sb.w], 1u);
  }
  if ((stage_mask & STAGE_HAL_EXTRACT) != 0ull) pc_excess = pc_hal_excess(rgb, u);
  }
  if ((stage_mask & STAGE_HAL_EXTRACT) != 0ull) {
    pc_hal_extract_blocks(pc_hal_ex, tid, tg, pc_excess, u, pc_hal_q4, pc_bloom_q4);
  }
  if (scope_hist != nullptr) {
    __syncthreads();
    for (uint b = ltid; b < 1024u; b += lsize) {
      const unsigned int v = scope_bins[b];
      if (v != 0u) atomicAdd(&scope_hist[b], v);
    }
  }
}

extern "C" __global__ void fused_pointwise_pack8(const float4* src, uchar4* dst, FusedPointwiseUniforms u, const float* mask_exp, const float* mask_cb, unsigned int* audit, const float4* dng_hsm, const float4* dng_look, const float* dng_tc, const float* pc_lut, const float* pc_mask_curves, const float* pc_mask_slice, const float* pc_mask_skin, float4* pc_hal_q4, float4* pc_bloom_q4, const float* pc_mask_hal, const float* te_map, uint te_w, uint te_h, uint64_t stage_mask, unsigned int* scope_hist) {
  const uint2 gid = uint2(blockIdx.x * blockDim.x + threadIdx.x, blockIdx.y * blockDim.y + threadIdx.y);
  const uint2 tid = uint2(threadIdx.x, threadIdx.y);
  const uint2 tg = uint2(blockIdx.x, blockIdx.y);

  __shared__ float pc_hal_ex[256];
  // P31-1 — workgroup-local 1024-bin scope histogram: one VRAM atomic per non-empty bin per
  // workgroup instead of one per sampled pixel, accumulated inside the same dispatch that
  // grades and packs the final frame.
  __shared__ unsigned int scope_bins[1024];
  const uint ltid = tid.y * blockDim.x + tid.x;
  const uint lsize = blockDim.x * blockDim.y;
  if (scope_hist != nullptr) {
    for (uint b = ltid; b < 1024u; b += lsize) scope_bins[b] = 0u;
    __syncthreads();
  }
  float pc_excess = 0.0f;
  if (gid.x < u.width && gid.y < u.height) {
  const uint idx = gid.y * u.width + gid.x;
  const float2 uv = (bt_f2_from_u2(gid) + 0.5f) / float2(float(u.width), float(u.height));
  float3 rgb = eval_fused_pointwise_stages_dyn(bt_xyz(src[idx]), idx, gid, uv, u,
                                           mask_exp, mask_cb, dng_hsm, dng_look, dng_tc, te_map, te_w, te_h,
                                           pc_lut, pc_mask_curves, pc_mask_slice, pc_mask_skin,
                                           pc_hal_q4, pc_bloom_q4, pc_mask_hal,
        stage_mask, u.mask_flags);
  if (bt_any_nan(rgb)) atomicAdd(&audit[0], 1u);
  if (bt_any_inf(rgb)) atomicAdd(&audit[1], 1u);
  // P31-1 — the bins always use the plain (mode 0) output transform, so they share the pack's
  // own evaluation whenever the pack applies that same transform.
  const float3 s0 = pw_colorout_oetf(rgb, bt_xyz(u.out_r0), bt_xyz(u.out_r1), bt_xyz(u.out_r2),
                                     bt_xyz(u.out_ox0), bt_xyz(u.out_ox1), bt_xyz(u.out_ox2),
                                     bt_xyz(u.out_ix0), bt_xyz(u.out_ix1), bt_xyz(u.out_ix2), 0u);
  float3 o = bt_clamp(u.transfer_mode == 0u ? s0
          : pw_colorout_oetf(rgb, bt_xyz(u.out_r0), bt_xyz(u.out_r1), bt_xyz(u.out_r2),
                             bt_xyz(u.out_ox0), bt_xyz(u.out_ox1), bt_xyz(u.out_ox2),
                             bt_xyz(u.out_ix0), bt_xyz(u.out_ix1), bt_xyz(u.out_ix2), u.transfer_mode),
                    0.0f, 1.0f);
  dst[idx] = uchar4(uchar(o.x * 255.0f + 0.5f),
                    uchar(o.y * 255.0f + 0.5f),
                    uchar(o.z * 255.0f + 0.5f),
                    255);
  if (scope_hist != nullptr && scope_sample_pixel(gid)) {
    const uint4 sb = scope_bins4(s0);
    atomicAdd(&scope_bins[sb.x], 1u);
    atomicAdd(&scope_bins[256u + sb.y], 1u);
    atomicAdd(&scope_bins[512u + sb.z], 1u);
    atomicAdd(&scope_bins[768u + sb.w], 1u);
  }
  if ((stage_mask & STAGE_HAL_EXTRACT) != 0ull) pc_excess = pc_hal_excess(rgb, u);
  }
  if ((stage_mask & STAGE_HAL_EXTRACT) != 0ull) {
    pc_hal_extract_blocks(pc_hal_ex, tid, tg, pc_excess, u, pc_hal_q4, pc_bloom_q4);
  }
  if (scope_hist != nullptr) {
    __syncthreads();
    for (uint b = ltid; b < 1024u; b += lsize) {
      const unsigned int v = scope_bins[b];
      if (v != 0u) atomicAdd(&scope_hist[b], v);
    }
  }
}

extern "C" __global__ void fused_pointwise_blit(const float4* src, float4* dst, FusedPointwiseUniforms u, const float* mask_exp, const float* mask_cb, unsigned int* audit, const float4* dng_hsm, const float4* dng_look, const float* dng_tc, const float* pc_lut, const float* pc_mask_curves, const float* pc_mask_slice, const float* pc_mask_skin, float4* pc_hal_q4, float4* pc_bloom_q4, const float* pc_mask_hal, const float* te_map, uint te_w, uint te_h, float4* out_tex, uint out_w, uint out_h, uint64_t stage_mask) {
  const uint2 gid = uint2(blockIdx.x * blockDim.x + threadIdx.x, blockIdx.y * blockDim.y + threadIdx.y);

  (void)dst;
  const uint dw = out_w, dh = out_h;
  if (gid.x >= dw || gid.y >= dh) return;
  const uint sx = bt_min(uint((float(gid.x) + 0.5f) * (float(u.width) / float(dw))), u.width - 1u);
  const uint sy = bt_min(uint((float(gid.y) + 0.5f) * (float(u.height) / float(dh))), u.height - 1u);
  const uint idx = sy * u.width + sx;
  const float2 uv = (float2(float(sx), float(sy)) + 0.5f) / float2(float(u.width), float(u.height));
  float3 rgb = eval_fused_pointwise_stages_dyn(bt_xyz(src[idx]), idx, uint2(sx, sy), uv, u,
                                           mask_exp, mask_cb, dng_hsm, dng_look, dng_tc, te_map, te_w, te_h,
                                           pc_lut, pc_mask_curves, pc_mask_slice, pc_mask_skin,
                                           pc_hal_q4, pc_bloom_q4, pc_mask_hal,
        stage_mask, u.mask_flags);
  if (bt_any_nan(rgb)) atomicAdd(&audit[0], 1u);
  if (bt_any_inf(rgb)) atomicAdd(&audit[1], 1u);
  float3 o = pw_colorout_oetf(rgb, bt_xyz(u.out_r0), bt_xyz(u.out_r1), bt_xyz(u.out_r2),
                              bt_xyz(u.out_ox0), bt_xyz(u.out_ox1), bt_xyz(u.out_ox2),
                              bt_xyz(u.out_ix0), bt_xyz(u.out_ix1), bt_xyz(u.out_ix2), u.transfer_mode);
  out_tex[gid.y * out_w + gid.x] = bt_f4(o, 1.0f);
}

// =============================================================================
// 13. EXACT GPU ISO 21496-1 ADAPTIVE HDR GAIN MAP (Matched AgX Shoulder Curve!)
// =============================================================================

extern "C" __global__ void hdr_gainmap_from_sdr_f4(const uchar4* sdr_rgba8, const float4* hdr_scene_f4, uchar* gainmap_u8, HdrGainMapUniforms u) {
  const uint2 gid = uint2(blockIdx.x * blockDim.x + threadIdx.x, blockIdx.y * blockDim.y + threadIdx.y);

  if (gid.x >= u.out_w || gid.y >= u.out_h) return;
  const uint out_idx = gid.y * u.out_w + gid.x;

  // 1. Exact linear luminance of the quantized SDR base pixel in output primaries
  uchar4 s8 = sdr_rgba8[out_idx];
  float3 sdr_lin = apply_eotf_inv(float3(s8.x, s8.y, s8.z) / 255.0f, u.transfer_mode);
  float y_sdr = bt_clamp(bt_dot(sdr_lin, bt_xyz(u.lum_w)), 0.0f, 1.0f);

  // 2. Sample pre-tonemap scene-linear Rec2020 (supports upscaled output cleanly)
  uint hx = bt_min(u.hdr_w - 1u, uint((float(gid.x) + 0.5f) * (float(u.hdr_w) / float(u.out_w))));
  uint hy = bt_min(u.hdr_h - 1u, uint((float(gid.y) + 0.5f) * (float(u.hdr_h) / float(u.out_h))));
  float3 sc_rec = bt_max(bt_xyz(hdr_scene_f4[hy * u.hdr_w + hx]), 0.0f);
  float3 sc_out = bt_max(float3(bt_dot(bt_xyz(u.row0), sc_rec),
                             bt_dot(bt_xyz(u.row1), sc_rec),
                             bt_dot(bt_xyz(u.row2), sc_rec)), 0.0f);
  float y_scene = bt_dot(sc_out, bt_xyz(u.lum_w));

  // 3. Matched HDR curve: identically y_sdr for 100% of pixels <= knee (0.00% midtone leakage!)
  const float max_lin = exp2(u.max_ev);
  float y_hdr = y_sdr;
  if (y_sdr > u.knee && y_scene > y_sdr) {
    float t = bt_clamp((y_sdr - u.knee) / bt_max(0.93f - u.knee, 0.01f), 0.0f, 1.0f);
    float w = t * t * (3.0f - 2.0f * t);
    float ex = bt_max(0.0f, y_scene - u.knee);
    float span = bt_max(max_lin - u.knee, 0.05f);
    float u_norm = ex / span;
    float hdr_raw = u.knee + span * (u_norm / bt_pow(1.0f + bt_pow(u_norm, 2.5f), 0.4f));
    y_hdr = bt_mix(y_sdr, bt_max(y_sdr, hdr_raw), w);
  }

  // 4. Exact ISO 21496-1 log2 gain encoding (gamma=1.0, min=0.0, max=max_ev)
  float ratio = (y_hdr + u.offset_k) / (y_sdr + u.offset_k);
  float log2_g = bt_clamp(bt_log2(bt_max(1.0f, ratio)), 0.0f, u.max_ev);
  float norm = bt_clamp(log2_g / bt_max(u.max_ev, 1e-4f), 0.0f, 1.0f);
  gainmap_u8[out_idx] = uchar(bt_clamp(norm * 255.0f + 0.5f, 0.0f, 255.0f));
}

// =============================================================================
// Thin extern "C" host launchers for the B5 HipEngine.
// Every grid/block decision for the 31 kernels lives here, so the engine never
// re-derives Metal's dispatch geometry. Geometry mirrors the Metal dispatch
// sites one for one: 16x16 threadgroups over the pass extent, 16x8 for the RCD
// demosaic core, and the half-resolution scope grid for compute_scopes_f4.
// =============================================================================
#ifndef __HIP_DEVICE_COMPILE__

namespace {
constexpr uint32_t kBtHipTw = 16u;
constexpr uint32_t kBtHipTh = 16u;

inline dim3 bt_hip_blocks(uint32_t tw = kBtHipTw, uint32_t th = kBtHipTh) {
  return dim3(tw, th, 1u);
}

inline dim3 bt_hip_grid(uint32_t w, uint32_t h, uint32_t tw = kBtHipTw, uint32_t th = kBtHipTh) {
  return dim3((w + tw - 1u) / tw, (h + th - 1u) / th, 1u);
}
}  // namespace

#define BT_HIP_EMPTY_EXTENT(w, h) \
  do {                            \
    if ((w) == 0u || (h) == 0u) return int(hipSuccess); \
  } while (0)

extern "C" int bt_hip_launch_rawprepare_rcd_singlepass_sram_f4(
    const ushort* raw_in, float4* rgb_out, const RawPrepFP32Uniforms* u, hipStream_t stream) {
  if (!u) return int(hipErrorInvalidValue);
  BT_HIP_EMPTY_EXTENT(u->out_width, u->out_height);
  hipLaunchKernelGGL(rawprepare_rcd_singlepass_sram_f4, bt_hip_grid(u->out_width, u->out_height, 16u, 8u),
                     bt_hip_blocks(16u, 8u), 0, stream, raw_in, rgb_out, *u);
  return int(hipGetLastError());
}

extern "C" int bt_hip_launch_flip_transpose_tiled_f4(
    const float4* src, float4* dst, const FlipCropUniforms* u, hipStream_t stream) {
  if (!u) return int(hipErrorInvalidValue);
  BT_HIP_EMPTY_EXTENT(u->dst_w, u->dst_h);
  hipLaunchKernelGGL(flip_transpose_tiled_f4, bt_hip_grid(u->dst_w, u->dst_h), bt_hip_blocks(), 0, stream,
                     src, dst, *u);
  return int(hipGetLastError());
}

extern "C" int bt_hip_launch_flip_crop_scale_f4(
    const float4* src, float4* dst, const FlipCropUniforms* u, hipStream_t stream) {
  if (!u) return int(hipErrorInvalidValue);
  BT_HIP_EMPTY_EXTENT(u->dst_w, u->dst_h);
  hipLaunchKernelGGL(flip_crop_scale_f4, bt_hip_grid(u->dst_w, u->dst_h), bt_hip_blocks(), 0, stream,
                     src, dst, *u);
  return int(hipGetLastError());
}

extern "C" int bt_hip_launch_mask_eval_f4(
    const float4* img, float* mask_out, const MaskShapeF32* shapes, const float2* vertices,
    const float* raster_buf, const MaskEvalUniforms* u, hipStream_t stream) {
  if (!u) return int(hipErrorInvalidValue);
  BT_HIP_EMPTY_EXTENT(u->width, u->height);
  hipLaunchKernelGGL(mask_eval_f4, bt_hip_grid(u->width, u->height), bt_hip_blocks(), 0, stream,
                     img, mask_out, shapes, vertices, raster_buf, *u);
  return int(hipGetLastError());
}

extern "C" int bt_hip_launch_mask_blur_sep_f4(
    const float* src, float* dst, const float4* guide, const MaskBlurUniforms* u, hipStream_t stream) {
  if (!u) return int(hipErrorInvalidValue);
  BT_HIP_EMPTY_EXTENT(u->width, u->height);
  hipLaunchKernelGGL(mask_blur_sep_f4, bt_hip_grid(u->width, u->height), bt_hip_blocks(), 0, stream,
                     src, dst, guide, *u);
  return int(hipGetLastError());
}

extern "C" int bt_hip_launch_combine_ai_and_drawn_mask_f32(
    const float* ai_mask, const float* drawn_mask, float* dst_mask,
    const CombineAiDrawnMaskUniforms* u, hipStream_t stream) {
  if (!u) return int(hipErrorInvalidValue);
  BT_HIP_EMPTY_EXTENT(u->width, u->height);
  hipLaunchKernelGGL(combine_ai_and_drawn_mask_f32, bt_hip_grid(u->width, u->height), bt_hip_blocks(),
                     0, stream, ai_mask, drawn_mask, dst_mask, *u);
  return int(hipGetLastError());
}

extern "C" int bt_hip_launch_colorin_f4(
    const float4* src, float4* dst, const ColorInUniforms* u, const float4* dng_hsm,
    const float4* dng_look, const float* dng_tc, hipStream_t stream) {
  if (!u) return int(hipErrorInvalidValue);
  BT_HIP_EMPTY_EXTENT(u->width, u->height);
  hipLaunchKernelGGL(colorin_f4, bt_hip_grid(u->width, u->height), bt_hip_blocks(), 0, stream,
                     src, dst, *u, dng_hsm, dng_look, dng_tc);
  return int(hipGetLastError());
}

extern "C" int bt_hip_launch_exposure_inst_f4(
    const float4* src, float4* dst, const float* mask_buf, const ExposureInstUniforms* u,
    hipStream_t stream) {
  if (!u) return int(hipErrorInvalidValue);
  BT_HIP_EMPTY_EXTENT(u->width, u->height);
  hipLaunchKernelGGL(exposure_inst_f4, bt_hip_grid(u->width, u->height), bt_hip_blocks(), 0, stream,
                     src, dst, mask_buf, *u);
  return int(hipGetLastError());
}

extern "C" int bt_hip_launch_channelmixerrgb_f4(
    const float4* src, float4* dst, const float* mask_buf, const Mat3Uniforms* u, hipStream_t stream) {
  if (!u) return int(hipErrorInvalidValue);
  BT_HIP_EMPTY_EXTENT(u->width, u->height);
  hipLaunchKernelGGL(channelmixerrgb_f4, bt_hip_grid(u->width, u->height), bt_hip_blocks(), 0, stream,
                     src, dst, mask_buf, *u);
  return int(hipGetLastError());
}

extern "C" int bt_hip_launch_colorequal_f4(
    const float4* src, float4* dst, const float* mask_buf, const ColorEqualUniforms* u,
    hipStream_t stream) {
  if (!u) return int(hipErrorInvalidValue);
  BT_HIP_EMPTY_EXTENT(u->width, u->height);
  hipLaunchKernelGGL(colorequal_f4, bt_hip_grid(u->width, u->height), bt_hip_blocks(), 0, stream,
                     src, dst, mask_buf, *u);
  return int(hipGetLastError());
}

extern "C" int bt_hip_launch_colorbalancergb_inst_f4(
    const float4* src, float4* dst, const float* mask_buf, const ColorBalanceRGBUniforms* u,
    hipStream_t stream) {
  if (!u) return int(hipErrorInvalidValue);
  BT_HIP_EMPTY_EXTENT(u->width, u->height);
  hipLaunchKernelGGL(colorbalancergb_inst_f4, bt_hip_grid(u->width, u->height), bt_hip_blocks(),
                     0, stream, src, dst, mask_buf, *u);
  return int(hipGetLastError());
}

extern "C" int bt_hip_launch_exposure_multi_f4(
    const float4* src, float4* dst, const FusedPointwiseUniforms* insts, const BatchMaskRef* mask_refs,
    const MaskShapeF32* shapes, const float2* vertices, const float4* dng_hsm,
    const float4* dng_look, const float* dng_tc, const PointwiseBatchUniforms* u,
    const FusedPointwiseUniforms* cin, hipStream_t stream) {
  if (!u) return int(hipErrorInvalidValue);
  BT_HIP_EMPTY_EXTENT(u->width, u->height);
  hipLaunchKernelGGL(exposure_multi_f4, bt_hip_grid(u->width, u->height), bt_hip_blocks(), 0, stream,
                     src, dst, insts, mask_refs, shapes, vertices, dng_hsm, dng_look, dng_tc, *u, cin);
  return int(hipGetLastError());
}

extern "C" int bt_hip_launch_colorbalancergb_multi_f4(
    const float4* src, float4* dst, const FusedPointwiseUniforms* insts, const BatchMaskRef* mask_refs,
    const MaskShapeF32* shapes, const float2* vertices, const float4* dng_hsm,
    const float4* dng_look, const float* dng_tc, const PointwiseBatchUniforms* u,
    const FusedPointwiseUniforms* cin, hipStream_t stream) {
  if (!u) return int(hipErrorInvalidValue);
  BT_HIP_EMPTY_EXTENT(u->width, u->height);
  hipLaunchKernelGGL(colorbalancergb_multi_f4, bt_hip_grid(u->width, u->height), bt_hip_blocks(),
                     0, stream, src, dst, insts, mask_refs, shapes, vertices, dng_hsm, dng_look,
                     dng_tc, *u, cin);
  return int(hipGetLastError());
}

extern "C" int bt_hip_launch_agx_f4(
    const float4* src, float4* dst, const AgXUniforms* u, hipStream_t stream) {
  if (!u) return int(hipErrorInvalidValue);
  BT_HIP_EMPTY_EXTENT(u->width, u->height);
  hipLaunchKernelGGL(agx_f4, bt_hip_grid(u->width, u->height), bt_hip_blocks(), 0, stream,
                     src, dst, *u);
  return int(hipGetLastError());
}

extern "C" int bt_hip_launch_sigmoid_f4(
    const float4* src, float4* dst, const SigmoidUniforms* u, hipStream_t stream) {
  if (!u) return int(hipErrorInvalidValue);
  BT_HIP_EMPTY_EXTENT(u->width, u->height);
  hipLaunchKernelGGL(sigmoid_f4, bt_hip_grid(u->width, u->height), bt_hip_blocks(), 0, stream,
                     src, dst, *u);
  return int(hipGetLastError());
}

extern "C" int bt_hip_launch_filmicrgb_f4(
    const float4* src, float4* dst, const FilmicUniforms* u, hipStream_t stream) {
  if (!u) return int(hipErrorInvalidValue);
  BT_HIP_EMPTY_EXTENT(u->width, u->height);
  hipLaunchKernelGGL(filmicrgb_f4, bt_hip_grid(u->width, u->height), bt_hip_blocks(), 0, stream,
                     src, dst, *u);
  return int(hipGetLastError());
}

extern "C" int bt_hip_launch_toneequal_q4_extract_f4(
    const float4* src, float* map_out, const SpatialF32Uniforms* u, hipStream_t stream) {
  if (!u) return int(hipErrorInvalidValue);
  BT_HIP_EMPTY_EXTENT(u->param0, u->param1);
  hipLaunchKernelGGL(toneequal_q4_extract_f4, bt_hip_grid(u->param0, u->param1), bt_hip_blocks(),
                     0, stream, src, map_out, *u);
  return int(hipGetLastError());
}

extern "C" int bt_hip_launch_toneequal_filter_q4_h(
    const float* src, float* dst, const ToneEqUniforms* u, hipStream_t stream) {
  if (!u) return int(hipErrorInvalidValue);
  BT_HIP_EMPTY_EXTENT(u->map_w, u->map_h);
  hipLaunchKernelGGL(toneequal_filter_q4_h, bt_hip_grid(u->map_w, u->map_h), bt_hip_blocks(), 0,
                     stream, src, dst, *u);
  return int(hipGetLastError());
}

extern "C" int bt_hip_launch_toneequal_filter_q4_v(
    const float* src, float* dst_map, const ToneEqUniforms* u, hipStream_t stream) {
  if (!u) return int(hipErrorInvalidValue);
  BT_HIP_EMPTY_EXTENT(u->map_w, u->map_h);
  hipLaunchKernelGGL(toneequal_filter_q4_v, bt_hip_grid(u->map_w, u->map_h), bt_hip_blocks(), 0,
                     stream, src, dst_map, *u);
  return int(hipGetLastError());
}

extern "C" int bt_hip_launch_toneequal_apply_f4(
    const float4* src, float4* dst, const float* te_map, uint32_t te_w, uint32_t te_h,
    const ToneEqApplyF32Uniforms* u, const float* mask_buf, hipStream_t stream) {
  if (!u) return int(hipErrorInvalidValue);
  BT_HIP_EMPTY_EXTENT(u->width, u->height);
  hipLaunchKernelGGL(toneequal_apply_f4, bt_hip_grid(u->width, u->height), bt_hip_blocks(), 0,
                     stream, src, dst, te_map, te_w, te_h, *u, mask_buf);
  return int(hipGetLastError());
}

extern "C" int bt_hip_launch_denoise_dual_sram_f4(
    const float4* src, float4* dst, const SpatialF32Uniforms* u, hipStream_t stream) {
  if (!u) return int(hipErrorInvalidValue);
  BT_HIP_EMPTY_EXTENT(u->width, u->height);
  hipLaunchKernelGGL(denoise_dual_sram_f4, bt_hip_grid(u->width, u->height, 32u, 16u),
                     bt_hip_blocks(32u, 16u), 0, stream, src, dst, *u);
  return int(hipGetLastError());
}

extern "C" int bt_hip_launch_diffuse_sram4_f4(
    const float4* src, float4* dst, const SpatialF32Uniforms* u, const float* mask_buf,
    hipStream_t stream) {
  if (!u) return int(hipErrorInvalidValue);
  BT_HIP_EMPTY_EXTENT(u->width, u->height);
  hipLaunchKernelGGL(diffuse_sram4_f4, bt_hip_grid(u->width, u->height), bt_hip_blocks(), 0, stream,
                     src, dst, *u, mask_buf);
  return int(hipGetLastError());
}

extern "C" int bt_hip_launch_colorout_pack16_f4(
    const float4* src, ushort4* dst, unsigned int* audit, const ColorOutUniforms* u,
    hipStream_t stream) {
  if (!u) return int(hipErrorInvalidValue);
  BT_HIP_EMPTY_EXTENT(u->width, u->height);
  hipLaunchKernelGGL(colorout_pack16_f4, bt_hip_grid(u->width, u->height), bt_hip_blocks(), 0, stream,
                     src, dst, audit, *u);
  return int(hipGetLastError());
}

extern "C" int bt_hip_launch_colorout_pack8_f4(
    const float4* src, uchar4* dst, unsigned int* audit, const ColorOutUniforms* u,
    hipStream_t stream) {
  if (!u) return int(hipErrorInvalidValue);
  BT_HIP_EMPTY_EXTENT(u->width, u->height);
  hipLaunchKernelGGL(colorout_pack8_f4, bt_hip_grid(u->width, u->height), bt_hip_blocks(), 0, stream,
                     src, dst, audit, *u);
  return int(hipGetLastError());
}

extern "C" int bt_hip_launch_colorout_blit_f4(
    const float4* src, float4* dst, uint32_t dst_w, uint32_t dst_h, unsigned int* audit,
    const ColorOutUniforms* u, hipStream_t stream) {
  if (!u) return int(hipErrorInvalidValue);
  BT_HIP_EMPTY_EXTENT(dst_w, dst_h);
  hipLaunchKernelGGL(colorout_blit_f4, bt_hip_grid(dst_w, dst_h), bt_hip_blocks(), 0, stream,
                     src, dst, dst_w, dst_h, audit, *u);
  return int(hipGetLastError());
}

extern "C" int bt_hip_launch_compute_scopes_f4(
    const float4* src, unsigned int* hist4, const ColorOutUniforms* u, hipStream_t stream) {
  if (!u) return int(hipErrorInvalidValue);
  BT_HIP_EMPTY_EXTENT(u->width, u->height);
  const uint32_t gw = (u->width + 1u) / 2u, gh = (u->height + 1u) / 2u;
  hipLaunchKernelGGL(compute_scopes_f4, bt_hip_grid(gw, gh), bt_hip_blocks(), 0, stream,
                     src, hist4, *u);
  return int(hipGetLastError());
}

extern "C" int bt_hip_launch_fused_pointwise_f4(
    const float4* src, float4* dst, const FusedPointwiseUniforms* u,
    const BtHipFusedLaunchArgs* a, hipStream_t stream) {
  if (!u || !a) return int(hipErrorInvalidValue);
  BT_HIP_EMPTY_EXTENT(u->width, u->height);
  hipLaunchKernelGGL(fused_pointwise_f4, bt_hip_grid(u->width, u->height), bt_hip_blocks(), 0, stream,
                     src, dst, *u, a->mask_exp, a->mask_cb, a->audit,
                     reinterpret_cast<const float4*>(a->dng_hsm),
                     reinterpret_cast<const float4*>(a->dng_look), a->dng_tc,
                     a->pc_lut, a->pc_mask_curves, a->pc_mask_slice, a->pc_mask_skin,
                     reinterpret_cast<float4*>(a->pc_hal_q4),
                     reinterpret_cast<float4*>(a->pc_bloom_q4), a->pc_mask_hal, a->te_map,
                     a->te_w, a->te_h, a->stage_mask);
  return int(hipGetLastError());
}

extern "C" int bt_hip_launch_fused_pointwise_pack16(
    const float4* src, ushort4* dst, const FusedPointwiseUniforms* u,
    const BtHipFusedLaunchArgs* a, hipStream_t stream) {
  if (!u || !a) return int(hipErrorInvalidValue);
  BT_HIP_EMPTY_EXTENT(u->width, u->height);
  hipLaunchKernelGGL(fused_pointwise_pack16, bt_hip_grid(u->width, u->height), bt_hip_blocks(), 0,
                     stream, src, dst, *u, a->mask_exp, a->mask_cb, a->audit,
                     reinterpret_cast<const float4*>(a->dng_hsm),
                     reinterpret_cast<const float4*>(a->dng_look), a->dng_tc,
                     a->pc_lut, a->pc_mask_curves, a->pc_mask_slice, a->pc_mask_skin,
                     reinterpret_cast<float4*>(a->pc_hal_q4),
                     reinterpret_cast<float4*>(a->pc_bloom_q4), a->pc_mask_hal, a->te_map,
                     a->te_w, a->te_h, a->stage_mask, a->scope_hist);
  return int(hipGetLastError());
}

extern "C" int bt_hip_launch_fused_pointwise_pack8(
    const float4* src, uchar4* dst, const FusedPointwiseUniforms* u,
    const BtHipFusedLaunchArgs* a, hipStream_t stream) {
  if (!u || !a) return int(hipErrorInvalidValue);
  BT_HIP_EMPTY_EXTENT(u->width, u->height);
  hipLaunchKernelGGL(fused_pointwise_pack8, bt_hip_grid(u->width, u->height), bt_hip_blocks(), 0,
                     stream, src, dst, *u, a->mask_exp, a->mask_cb, a->audit,
                     reinterpret_cast<const float4*>(a->dng_hsm),
                     reinterpret_cast<const float4*>(a->dng_look), a->dng_tc,
                     a->pc_lut, a->pc_mask_curves, a->pc_mask_slice, a->pc_mask_skin,
                     reinterpret_cast<float4*>(a->pc_hal_q4),
                     reinterpret_cast<float4*>(a->pc_bloom_q4), a->pc_mask_hal, a->te_map,
                     a->te_w, a->te_h, a->stage_mask, a->scope_hist);
  return int(hipGetLastError());
}

extern "C" int bt_hip_launch_fused_pointwise_blit(
    const float4* src, float4* dst, const FusedPointwiseUniforms* u,
    const BtHipFusedLaunchArgs* a, float4* out_tex, uint32_t out_w, uint32_t out_h,
    hipStream_t stream) {
  if (!u || !a) return int(hipErrorInvalidValue);
  BT_HIP_EMPTY_EXTENT(out_w, out_h);
  hipLaunchKernelGGL(fused_pointwise_blit, bt_hip_grid(out_w, out_h), bt_hip_blocks(), 0, stream,
                     src, dst, *u, a->mask_exp, a->mask_cb, a->audit,
                     reinterpret_cast<const float4*>(a->dng_hsm),
                     reinterpret_cast<const float4*>(a->dng_look), a->dng_tc,
                     a->pc_lut, a->pc_mask_curves, a->pc_mask_slice, a->pc_mask_skin,
                     reinterpret_cast<float4*>(a->pc_hal_q4),
                     reinterpret_cast<float4*>(a->pc_bloom_q4), a->pc_mask_hal, a->te_map,
                     a->te_w, a->te_h, out_tex, out_w, out_h, a->stage_mask);
  return int(hipGetLastError());
}

extern "C" int bt_hip_launch_hdr_gainmap_from_sdr_f4(
    const uchar4* sdr_rgba8, const float4* hdr_scene_f4, uchar* gainmap_u8,
    const HdrGainMapUniforms* u, hipStream_t stream) {
  if (!u) return int(hipErrorInvalidValue);
  BT_HIP_EMPTY_EXTENT(u->out_w, u->out_h);
  hipLaunchKernelGGL(hdr_gainmap_from_sdr_f4, bt_hip_grid(u->out_w, u->out_h), bt_hip_blocks(), 0,
                     stream, sdr_rgba8, hdr_scene_f4, gainmap_u8, *u);
  return int(hipGetLastError());
}

#undef BT_HIP_EMPTY_EXTENT

#endif  // __HIP_DEVICE_COMPILE__
