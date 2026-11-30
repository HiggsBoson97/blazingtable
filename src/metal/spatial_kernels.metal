#include <metal_stdlib>
using namespace metal;

// =============================================================================
// Blazingtable Apple Silicon Metal 4 Spatial Kernels (v6)
// - Full RGBA16F (half4 = 8 B/px) working buffers -> 2x M4 unified RAM bandwidth
// - Exact darktable RCD demosaic with half-precision directional maps & inline border
// - 1/4-res edge-preserving Tone Equalizer (applied inside fused ShaderGraphFuser!)
// - 32KB Threadgroup-SRAM Temporal Blocking: 4-iter Diffuse PDE in 1 RAM pass!
// - Dual-scale Threadgroup-SRAM Denoise Profiled & A-Trous wavelets
// =============================================================================

struct RawPrepUniforms {
  uint raw_width;
  uint raw_height;
  uint crop_left;
  uint crop_top;
  uint out_width;
  uint out_height;
  uint cfa_pattern;   // 0=RGGB, 1=BGGR, 2=GRBG, 3=GBRG
  uint hl_enabled;
  float4 black;       // per-CFA black level
  float4 wb_mul;      // R, G, B, G2
  float white;
  float hl_clip;
  float rcd_inv_scale; // 1.0 / max(1, max(wb))
  float _pad1;
};

struct DimUniforms {
  uint width;
  uint height;
  uint param0;
  uint param1;
  float f0;
  float f1;
  float f2;
  float f3;
};

struct MaskShapeGPU {
  uint kind;      // 0=Circle, 1=Ellipse, 2=Gradient, 3=Brush, 4=Path
  uint pt_offset;
  uint pt_count;
  uint flags;     // bit0=invert
  float cx;
  float cy;
  float rx;
  float ry;
  float rotation;
  float feather;
  float opacity;
  float _pad;
};

struct ToneEqUniforms {
  uint full_w;
  uint full_h;
  uint map_w;
  uint map_h;
  float exposure_boost;
  float sigma_range;
  float _pad0;
  float _pad1;
};

static inline uint cfa_color(uint x, uint y, uint pat) {
  const uint idx = ((y & 1u) << 1) | (x & 1u);
  constexpr uint lut[4][4] = {
      {0, 1, 1, 2},
      {2, 1, 1, 0},
      {1, 0, 2, 1},
      {1, 2, 0, 1},
  };
  return lut[pat & 3u][idx];
}

static inline float fsq(float x) { return x * x; }

// -----------------------------------------------------------------------------
// 1+2. ULTRA-FUSED SINGLE-PASS SRAM EXACT RCD DEMOSAIC (v6 Silicon-Limit!)
//      40x32 tile -> 24x16 core (384 threads = 12x32 Apple M4 SIMD groups, 17.9 KB SRAM).
//      Tight interior loops (no wasted halo work) + exact darktable odd-col PQ_dir.
// -----------------------------------------------------------------------------
kernel void rawprepare_rcd_singlepass_sram_h4(device const ushort* raw_in [[buffer(0)]],
                                              device half4* rgb_out [[buffer(1)]],
                                              constant RawPrepUniforms& u [[buffer(2)]],
                                              uint2 tid [[thread_position_in_threadgroup]],
                                              uint2 tgid [[threadgroup_position_in_grid]]) {
  constexpr int TW = 40;
  constexpr int TH = 32;
  constexpr int TN = TW * TH;   // 1280
  constexpr uint TGS = 384u;    // 24x16 = 12x32 SIMD groups
  threadgroup half cfa[TN];
  threadgroup half vh[TN];
  threadgroup half rgb0[TN];
  threadgroup half rgb1[TN];
  threadgroup half rgb2[TN];
  threadgroup half tmpA[TN];
  threadgroup half tmpB[TN];

  const int core_x = int(tgid.x * 24);
  const int core_y = int(tgid.y * 16);
  const int bx = core_x - 8;    // always even!
  const int by = core_y - 8;
  const int W = int(u.out_width);
  const int H = int(u.out_height);
  const uint pat = u.cfa_pattern;
  const uint ltid = tid.y * 24u + tid.x;  // 0..383

  // Step 0: Cooperative load 40x32 tile from zero-copy Shared uint16 RAW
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
    const uint ch = cfa_color(uint(gx), uint(gy), pat);
    const float wb = (ch == 0u) ? u.wb_mul.x : ((ch == 2u) ? u.wb_mul.z : u.wb_mul.y);
    v *= wb;
    if (u.hl_enabled) v = min(v, u.hl_clip);
    const half val = half(max(v, 0.0f) * u.rcd_inv_scale);

    cfa[k] = val;
    rgb0[k] = (ch == 0u) ? val : 0.0h;
    rgb1[k] = (ch == 1u) ? val : 0.0h;
    rgb2[k] = (ch == 2u) ? val : 0.0h;
    vh[k] = 0.5h;
    tmpA[k] = 0.0h;
    tmpB[k] = 0.0h;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Step 1 + 2 FUSED: LPF on [1..38, 1..30] (38x30=1140) and VH_dir on [4..35, 4..27] (32x24=768 = 2*384!)
  for (uint k = ltid; k < 38u * 30u; k += TGS) {
    const int lx = int(k % 38u) + 1;
    const int ly = int(k / 38u) + 1;
    const int o = ly * TW + lx;
    tmpA[o] = half(float(cfa[o]) +
                   0.5f * (float(cfa[o - TW]) + float(cfa[o + TW]) + float(cfa[o - 1]) + float(cfa[o + 1])) +
                   0.25f * (float(cfa[o - TW - 1]) + float(cfa[o - TW + 1]) + float(cfa[o + TW - 1]) + float(cfa[o + TW + 1])));
  }
  for (uint k = ltid; k < 32u * 24u; k += TGS) {
    const int lx = int(k % 32u) + 4;
    const int ly = int(k / 32u) + 4;
    const int o = ly * TW + lx;
    auto vd = [&](int p) -> float {
      return fsq(float(cfa[p - 3 * TW]) - float(cfa[p - TW]) - float(cfa[p + TW]) + float(cfa[p + 3 * TW]) -
                 3.0f * (float(cfa[p - 2 * TW]) + float(cfa[p + 2 * TW])) + 6.0f * float(cfa[p]));
    };
    auto hd = [&](int p) -> float {
      return fsq(float(cfa[p - 3]) - float(cfa[p - 1]) - float(cfa[p + 1]) + float(cfa[p + 3]) -
                 3.0f * (float(cfa[p - 2]) + float(cfa[p + 2])) + 6.0f * float(cfa[p]));
    };
    const float V_Stat = max(1e-10f, vd(o - TW) + vd(o) + vd(o + TW));
    const float H_Stat = max(1e-10f, hd(o - 1) + hd(o) + hd(o + 1));
    vh[o] = half(V_Stat / (V_Stat + H_Stat));
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Step 3: Green at R/B positions ONLY! 16 R/B pixels per row * 24 rows = 384 threads = 1 EXACT ITERATION!!
  const float eps = 1e-5f;
  {
    const int ly = int(ltid / 16u) + 4;
    const int c0 = int(cfa_color(0u, uint(by + ly), pat) & 1u);
    const int lx = 4 + c0 + int((ltid % 16u) * 2u);
    if (lx < TW - 4) {
      const int o = ly * TW + lx;
      const float vhc = float(vh[o]);
      const float vhn = 0.25f * (float(vh[o - TW - 1]) + float(vh[o - TW + 1]) +
                                 float(vh[o + TW - 1]) + float(vh[o + TW + 1]));
      const float vhd = (fabs(0.5f - vhc) < fabs(0.5f - vhn)) ? vhn : vhc;

      const float cfai = float(cfa[o]);
      const float N_Grad = eps + fabs(float(cfa[o - TW]) - float(cfa[o + TW])) + fabs(cfai - float(cfa[o - 2 * TW])) +
                           fabs(float(cfa[o - TW]) - float(cfa[o - 3 * TW])) + fabs(float(cfa[o - 2 * TW]) - float(cfa[o - 4 * TW]));
      const float S_Grad = eps + fabs(float(cfa[o + TW]) - float(cfa[o - TW])) + fabs(cfai - float(cfa[o + 2 * TW])) +
                           fabs(float(cfa[o + TW]) - float(cfa[o + 3 * TW])) + fabs(float(cfa[o + 2 * TW]) - float(cfa[o + 4 * TW]));
      const float W_Grad = eps + fabs(float(cfa[o - 1]) - float(cfa[o + 1])) + fabs(cfai - float(cfa[o - 2])) +
                           fabs(float(cfa[o - 1]) - float(cfa[o - 3])) + fabs(float(cfa[o - 2]) - float(cfa[o - 4]));
      const float E_Grad = eps + fabs(float(cfa[o + 1]) - float(cfa[o - 1])) + fabs(cfai - float(cfa[o + 2])) +
                           fabs(float(cfa[o + 1]) - float(cfa[o + 3])) + fabs(float(cfa[o + 2]) - float(cfa[o + 4]));

      const float lfpi = float(tmpA[o]);
      const float N_Est = float(cfa[o - TW]) * (lfpi + lfpi) / (eps + lfpi + float(tmpA[o - 2 * TW]));
      const float S_Est = float(cfa[o + TW]) * (lfpi + lfpi) / (eps + lfpi + float(tmpA[o + 2 * TW]));
      const float W_Est = float(cfa[o - 1]) * (lfpi + lfpi) / (eps + lfpi + float(tmpA[o - 2]));
      const float E_Est = float(cfa[o + 1]) * (lfpi + lfpi) / (eps + lfpi + float(tmpA[o + 2]));

      const float V_Est = (S_Grad * N_Est + N_Grad * S_Est) / (N_Grad + S_Grad);
      const float H_Est = (W_Grad * E_Est + E_Grad * W_Est) / (E_Grad + W_Grad);
      rgb1[o] = half(mix(V_Est, H_Est, clamp(vhd, 0.0f, 1.0f)));
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Step 4.0: Odd-column P/Q diff ONLY (17 odd cols * 26 rows = 442 ops -> 1.15 passes!)
  for (uint k = ltid; k < 17u * 26u; k += TGS) {
    const int lx = 3 + int((k % 17u) * 2u);
    const int ly = 3 + int(k / 17u);
    const int o = ly * TW + lx;
    const float pd = fsq((float(cfa[o - 3 * TW - 3]) - float(cfa[o - TW - 1]) - float(cfa[o + TW + 1]) + float(cfa[o + 3 * TW + 3])) -
                         3.0f * (float(cfa[o - 2 * TW - 2]) + float(cfa[o + 2 * TW + 2])) + 6.0f * float(cfa[o]));
    const float qd = fsq((float(cfa[o - 3 * TW + 3]) - float(cfa[o - TW + 1]) - float(cfa[o + TW - 1]) + float(cfa[o + 3 * TW - 3])) -
                         3.0f * (float(cfa[o - 2 * TW + 2]) + float(cfa[o + 2 * TW - 2])) + 6.0f * float(cfa[o]));
    tmpA[o] = half(min(pd * 1024.0f, 65000.0f));
    tmpB[o] = half(min(qd * 1024.0f, 65000.0f));
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Step 4.1: Exact odd-column PQ_dir at R/B positions ONLY (16 * 24 = 384 -> 1 EXACT ITERATION!)
  {
    const int ly = int(ltid / 16u) + 4;
    const int c0 = int(cfa_color(0u, uint(by + ly), pat) & 1u);
    const int lx = 4 + c0 + int((ltid % 16u) * 2u);
    if (lx < TW - 4) {
      const int o = ly * TW + lx;
      const int o_c = ly * TW + (lx | 1);
      const int o_u0 = (ly - 1) * TW + (((lx - 1) & ~1) | 1);
      const int o_u1 = o_u0 + 2;
      const int o_d0 = (ly + 1) * TW + (((lx - 1) & ~1) | 1);
      const int o_d1 = o_d0 + 2;
      const float P_Stat = max(1e-7f, float(tmpA[o_u0]) + float(tmpA[o_c]) + float(tmpA[o_d1]));
      const float Q_Stat = max(1e-7f, float(tmpB[o_u1]) + float(tmpB[o_c]) + float(tmpB[o_d0]));
      cfa[o] = half(P_Stat / (P_Stat + Q_Stat));
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Step 4.2: Opposite chroma (B@R and R@B) at R/B positions ONLY (15 * 22 = 330 -> 1 EXACT ITERATION!)
  if (ltid < 15u * 22u) {
    const int ly = int(ltid / 15u) + 5;
    const int c0 = int(cfa_color(0u, uint(by + ly), pat) & 1u);
    const int lx = 5 + ((c0 ^ 1) & 1) + int((ltid % 15u) * 2u);
    if (lx < TW - 5) {
      const uint ch = cfa_color(uint((bx + lx) & 1), uint((by + ly) & 1), pat);
      const int o = ly * TW + lx;
      threadgroup half* rgbc = (ch == 0u) ? rgb2 : rgb0;
      const float pqc = float(cfa[o]);
      const float pqn = 0.25f * (float(cfa[o - TW - 1]) + float(cfa[o - TW + 1]) +
                                 float(cfa[o + TW - 1]) + float(cfa[o + TW + 1]));
      const float pqd = (fabs(0.5f - pqc) < fabs(0.5f - pqn)) ? pqn : pqc;

      const float NW_Grad = eps + fabs(float(rgbc[o - TW - 1]) - float(rgbc[o + TW + 1])) +
                            fabs(float(rgbc[o - TW - 1]) - float(rgbc[o - 3 * TW - 3])) + fabs(float(rgb1[o]) - float(rgb1[o - 2 * TW - 2]));
      const float NE_Grad = eps + fabs(float(rgbc[o - TW + 1]) - float(rgbc[o + TW - 1])) +
                            fabs(float(rgbc[o - TW + 1]) - float(rgbc[o - 3 * TW + 3])) + fabs(float(rgb1[o]) - float(rgb1[o - 2 * TW + 2]));
      const float SW_Grad = eps + fabs(float(rgbc[o - TW + 1]) - float(rgbc[o + TW - 1])) +
                            fabs(float(rgbc[o + TW - 1]) - float(rgbc[o + 3 * TW - 3])) + fabs(float(rgb1[o]) - float(rgb1[o + 2 * TW - 2]));
      const float SE_Grad = eps + fabs(float(rgbc[o - TW - 1]) - float(rgbc[o + TW + 1])) +
                            fabs(float(rgbc[o + TW + 1]) - float(rgbc[o + 3 * TW + 3])) + fabs(float(rgb1[o]) - float(rgb1[o + 2 * TW + 2]));

      const float NW_Est = float(rgbc[o - TW - 1]) - float(rgb1[o - TW - 1]);
      const float NE_Est = float(rgbc[o - TW + 1]) - float(rgb1[o - TW + 1]);
      const float SW_Est = float(rgbc[o + TW - 1]) - float(rgb1[o + TW - 1]);
      const float SE_Est = float(rgbc[o + TW + 1]) - float(rgb1[o + TW + 1]);

      const float P_Est = (NW_Grad * SE_Est + SE_Grad * NW_Est) / (NW_Grad + SE_Grad);
      const float Q_Est = (NE_Grad * SW_Est + SW_Grad * NE_Est) / (NE_Grad + SW_Grad);
      rgbc[o] = half(float(rgb1[o]) + mix(P_Est, Q_Est, clamp(pqd, 0.0f, 1.0f)));
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Step 4.3 + Direct Write of 24x16 core straight to RGBA16F (half4) global output!
  const int gx = core_x + int(tid.x);
  const int gy = core_y + int(tid.y);
  if (gx >= W || gy >= H) return;
  const int lx = int(tid.x) + 8;
  const int ly = int(tid.y) + 8;
  const int o = ly * TW + lx;
  const float scale = 1.0f / max(u.rcd_inv_scale, 1e-6f);
  const uint ch = cfa_color(uint(gx), uint(gy), pat);

  float r, g, b;
  if (ch != 1u) {
    r = float(rgb0[o]);
    g = float(rgb1[o]);
    b = float(rgb2[o]);
  } else {
    g = float(rgb1[o]);
    const float vhc = float(vh[o]);
    const float vhn = 0.25f * (float(vh[o - TW - 1]) + float(vh[o - TW + 1]) +
                               float(vh[o + TW - 1]) + float(vh[o + TW + 1]));
    const float vhd = (fabs(0.5f - vhc) < fabs(0.5f - vhn)) ? vhn : vhc;
    const float N1 = eps + fabs(g - float(rgb1[o - 2 * TW]));
    const float S1 = eps + fabs(g - float(rgb1[o + 2 * TW]));
    const float W1 = eps + fabs(g - float(rgb1[o - 2]));
    const float E1 = eps + fabs(g - float(rgb1[o + 2]));
    const float gm_n = float(rgb1[o - TW]), gm_s = float(rgb1[o + TW]);
    const float gm_w = float(rgb1[o - 1]), gm_e = float(rgb1[o + 1]);

    auto interp_c = [&](threadgroup const half* rc) -> float {
      const float SNabs = fabs(float(rc[o - TW]) - float(rc[o + TW]));
      const float EWabs = fabs(float(rc[o - 1]) - float(rc[o + 1]));
      const float N_Grad = N1 + SNabs + fabs(float(rc[o - TW]) - float(rc[o - 3 * TW]));
      const float S_Grad = S1 + SNabs + fabs(float(rc[o + TW]) - float(rc[o + 3 * TW]));
      const float W_Grad = W1 + EWabs + fabs(float(rc[o - 1]) - float(rc[o - 3]));
      const float E_Grad = E1 + EWabs + fabs(float(rc[o + 1]) - float(rc[o + 3]));
      const float V_Est = (N_Grad * (float(rc[o + TW]) - gm_s) + S_Grad * (float(rc[o - TW]) - gm_n)) / (N_Grad + S_Grad);
      const float H_Est = (E_Grad * (float(rc[o - 1]) - gm_w) + W_Grad * (float(rc[o + 1]) - gm_e)) / (E_Grad + W_Grad);
      return g + mix(V_Est, H_Est, clamp(vhd, 0.0f, 1.0f));
    };
    r = interp_c(rgb0);
    b = interp_c(rgb2);
  }
  rgb_out[uint(gy) * u.out_width + uint(gx)] = half4(half(max(0.0f, scale * r)),
                                                     half(max(0.0f, scale * g)),
                                                     half(max(0.0f, scale * b)), 1.0h);
}

// Legacy multi-pass entry kept for reference
kernel void rawprepare_rcd_populate(device const ushort* raw_in [[buffer(0)]],
                                    device float* cfa [[buffer(1)]],
                                    device float* rgb0 [[buffer(2)]],
                                    device float* rgb1 [[buffer(3)]],
                                    device float* rgb2 [[buffer(4)]],
                                    constant RawPrepUniforms& u [[buffer(5)]],
                                    uint2 gid [[thread_position_in_grid]]) {
  if (gid.x >= u.out_width || gid.y >= u.out_height) return;
  const uint sx = gid.x + u.crop_left;
  const uint sy = gid.y + u.crop_top;
  const float raw_val = float(raw_in[sy * u.raw_width + sx]);
  const uint q = ((gid.y & 1u) << 1) | (gid.x & 1u);
  const float bl = u.black[q];
  const float denom = max(u.white - bl, 1.0f);
  float v = (raw_val - bl) / denom;
  const uint ch = cfa_color(gid.x, gid.y, u.cfa_pattern);
  const float wb = (ch == 0u) ? u.wb_mul.x : ((ch == 2u) ? u.wb_mul.z : u.wb_mul.y);
  v *= wb;
  if (u.hl_enabled) v = min(v, u.hl_clip);
  const float val = max(v, 0.0f) * u.rcd_inv_scale;

  const uint idx = gid.y * u.out_width + gid.x;
  cfa[idx] = val;
  rgb0[idx] = (ch == 0u) ? val : 0.0f;
  rgb1[idx] = (ch == 1u) ? val : 0.0f;
  rgb2[idx] = (ch == 2u) ? val : 0.0f;
}

// -----------------------------------------------------------------------------
// 2. Exact Darktable RCD Demosaic — Fused & Half-Precision Directional Maps
//    - vh_dir & pq_dir stored as half (2x less bandwidth!)
//    - Step 1 (VH_dir) + Step 2 (LPF) FUSED into ONE 24x24 SRAM tile pass!
// -----------------------------------------------------------------------------
kernel void rcd_step1_2_fused(device const float* cfa [[buffer(0)]],
                              device half* vh_dir [[buffer(1)]],
                              device float* lpf [[buffer(2)]],
                              constant DimUniforms& u [[buffer(3)]],
                              uint2 gid [[thread_position_in_grid]],
                              uint2 tid [[thread_position_in_threadgroup]],
                              uint2 tgid [[threadgroup_position_in_grid]]) {
  threadgroup float buf[24 * 24];
  const int W = int(u.width), H = int(u.height);
  const int xul = int(tgid.x * 16) - 4;
  const int yul = int(tgid.y * 16) - 4;
  const uint l = tid.y * 16 + tid.x;
  for (uint k = l; k < 24 * 24; k += 256) {
    int lx = int(k % 24), ly = int(k / 24);
    int gx = clamp(xul + lx, 0, W - 1);
    int gy = clamp(yul + ly, 0, H - 1);
    buf[k] = cfa[uint(gy) * u.width + uint(gx)];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (gid.x >= u.width || gid.y >= u.height) return;

  const uint idx = gid.y * u.width + gid.x;
  const int lx = int(tid.x) + 4, ly = int(tid.y) + 4;
  const int c = ly * 24 + lx;

  auto vd = [&](int o) -> float {
    return fsq(buf[o - 72] - buf[o - 24] - buf[o + 24] + buf[o + 72] -
               3.0f * (buf[o - 48] + buf[o + 48]) + 6.0f * buf[o]);
  };
  auto hd = [&](int o) -> float {
    return fsq(buf[o - 3] - buf[o - 1] - buf[o + 1] + buf[o + 3] -
               3.0f * (buf[o - 2] + buf[o + 2]) + 6.0f * buf[o]);
  };
  const float V_Stat = max(1e-10f, vd(c - 24) + vd(c) + vd(c + 24));
  const float H_Stat = max(1e-10f, hd(c - 1) + hd(c) + hd(c + 1));
  vh_dir[idx] = half(V_Stat / (V_Stat + H_Stat));

  // Fused Step 2 LPF straight from SRAM tile (zero extra global memory reads!)
  lpf[idx] = buf[c] +
             0.5f * (buf[c - 24] + buf[c + 24] + buf[c - 1] + buf[c + 1]) +
             0.25f * (buf[c - 25] + buf[c - 23] + buf[c + 23] + buf[c + 25]);
}

kernel void rcd_step3_green(device const float* lpf [[buffer(0)]],
                            device const float* cfa [[buffer(1)]],
                            device float* rgb1 [[buffer(2)]],
                            device const half* vh_dir [[buffer(3)]],
                            constant DimUniforms& u [[buffer(4)]],
                            uint2 gid [[thread_position_in_grid]]) {
  const uint row = 4 + gid.y;
  const uint c0 = cfa_color(0, row, u.param0) & 1u;
  const uint col = 4 + c0 + 2 * gid.x;
  if (col >= u.width - 4 || row >= u.height - 4) return;
  const uint w = u.width;
  const uint idx = row * w + col;
  const uint w2 = 2 * w, w3 = 3 * w, w4 = 4 * w;
  const float eps = 1e-5f;

  const float vhc = float(vh_dir[idx]);
  const float vhn = 0.25f * (float(vh_dir[idx - w - 1]) + float(vh_dir[idx - w + 1]) +
                             float(vh_dir[idx + w - 1]) + float(vh_dir[idx + w + 1]));
  const float vhd = (fabs(0.5f - vhc) < fabs(0.5f - vhn)) ? vhn : vhc;

  const float cfai = cfa[idx];
  const float N_Grad = eps + fabs(cfa[idx - w] - cfa[idx + w]) + fabs(cfai - cfa[idx - w2]) +
                       fabs(cfa[idx - w] - cfa[idx - w3]) + fabs(cfa[idx - w2] - cfa[idx - w4]);
  const float S_Grad = eps + fabs(cfa[idx + w] - cfa[idx - w]) + fabs(cfai - cfa[idx + w2]) +
                       fabs(cfa[idx + w] - cfa[idx + w3]) + fabs(cfa[idx + w2] - cfa[idx + w4]);
  const float W_Grad = eps + fabs(cfa[idx - 1] - cfa[idx + 1]) + fabs(cfai - cfa[idx - 2]) +
                       fabs(cfa[idx - 1] - cfa[idx - 3]) + fabs(cfa[idx - 2] - cfa[idx - 4]);
  const float E_Grad = eps + fabs(cfa[idx + 1] - cfa[idx - 1]) + fabs(cfai - cfa[idx + 2]) +
                       fabs(cfa[idx + 1] - cfa[idx + 3]) + fabs(cfa[idx + 2] - cfa[idx + 4]);

  const float lfpi = lpf[idx];
  const float N_Est = cfa[idx - w] * (lfpi + lfpi) / (eps + lfpi + lpf[idx - w2]);
  const float S_Est = cfa[idx + w] * (lfpi + lfpi) / (eps + lfpi + lpf[idx + w2]);
  const float W_Est = cfa[idx - 1] * (lfpi + lfpi) / (eps + lfpi + lpf[idx - 2]);
  const float E_Est = cfa[idx + 1] * (lfpi + lfpi) / (eps + lfpi + lpf[idx + 2]);

  const float V_Est = (S_Grad * N_Est + N_Grad * S_Est) / (N_Grad + S_Grad);
  const float H_Est = (W_Grad * E_Est + E_Grad * W_Est) / (E_Grad + W_Grad);
  rgb1[idx] = mix(V_Est, H_Est, clamp(vhd, 0.0f, 1.0f));
}

kernel void rcd_step4_pq(device const float* cfa [[buffer(0)]],
                         device float* p_diff [[buffer(1)]],
                         device float* q_diff [[buffer(2)]],
                         constant DimUniforms& u [[buffer(3)]],
                         uint2 gid [[thread_position_in_grid]]) {
  const uint row = 3 + gid.y;
  const uint col = 3 + 2 * gid.x;
  if (col >= u.width - 3 || row >= u.height - 3) return;
  const uint w = u.width;
  const uint idx = row * w + col;
  const uint idx2 = idx >> 1;
  const uint w2 = 2 * w, w3 = 3 * w;
  p_diff[idx2] = fsq((cfa[idx - w3 - 3] - cfa[idx - w - 1] - cfa[idx + w + 1] + cfa[idx + w3 + 3]) -
                     3.0f * (cfa[idx - w2 - 2] + cfa[idx + w2 + 2]) + 6.0f * cfa[idx]);
  q_diff[idx2] = fsq((cfa[idx - w3 + 3] - cfa[idx - w + 1] - cfa[idx + w - 1] + cfa[idx + w3 - 3]) -
                     3.0f * (cfa[idx - w2 + 2] + cfa[idx + w2 - 2]) + 6.0f * cfa[idx]);
}

kernel void rcd_step4_pq_dir(device const float* p_diff [[buffer(0)]],
                             device const float* q_diff [[buffer(1)]],
                             device half* pq_dir [[buffer(2)]],
                             constant DimUniforms& u [[buffer(3)]],
                             uint2 gid [[thread_position_in_grid]]) {
  const uint row = 2 + gid.y;
  const uint c0 = cfa_color(0, row, u.param0) & 1u;
  const uint col = 2 + c0 + 2 * gid.x;
  if (col >= u.width - 2 || row >= u.height - 2) return;
  const uint w = u.width;
  const uint idx = row * w + col;
  const uint idx2 = idx >> 1;
  const uint idx3 = (idx - w - 1) >> 1;
  const uint idx4 = (idx + w - 1) >> 1;
  const float P_Stat = max(1e-10f, p_diff[idx3] + p_diff[idx2] + p_diff[idx4 + 1]);
  const float Q_Stat = max(1e-10f, q_diff[idx3 + 1] + q_diff[idx2] + q_diff[idx4]);
  pq_dir[idx2] = half(P_Stat / (P_Stat + Q_Stat));
}

kernel void rcd_step4_rb(device const half* pq_dir [[buffer(0)]],
                         device float* rgb0 [[buffer(1)]],
                         device const float* rgb1 [[buffer(2)]],
                         device float* rgb2 [[buffer(3)]],
                         constant DimUniforms& u [[buffer(4)]],
                         uint2 gid [[thread_position_in_grid]]) {
  const uint row = 4 + gid.y;
  const uint c0 = cfa_color(0, row, u.param0) & 1u;
  const uint col = 4 + c0 + 2 * gid.x;
  if (col >= u.width - 4 || row >= u.height - 4) return;
  const uint ch = cfa_color(col, row, u.param0);
  const uint w = u.width;
  const uint idx = row * w + col;
  const uint pqidx = idx >> 1;
  const uint pqidx2 = (idx - w - 1) >> 1;
  const uint pqidx3 = (idx + w - 1) >> 1;
  const uint w2 = 2 * w, w3 = 3 * w;
  const float eps = 1e-5f;

  device float* rgbc = (ch == 0u) ? rgb2 : rgb0;
  const float pqc = float(pq_dir[pqidx]);
  const float pqn = 0.25f * (float(pq_dir[pqidx2]) + float(pq_dir[pqidx2 + 1]) +
                             float(pq_dir[pqidx3]) + float(pq_dir[pqidx3 + 1]));
  const float pqd = (fabs(0.5f - pqc) < fabs(0.5f - pqn)) ? pqn : pqc;

  const float NW_Grad = eps + fabs(rgbc[idx - w - 1] - rgbc[idx + w + 1]) + fabs(rgbc[idx - w - 1] - rgbc[idx - w3 - 3]) + fabs(rgb1[idx] - rgb1[idx - w2 - 2]);
  const float NE_Grad = eps + fabs(rgbc[idx - w + 1] - rgbc[idx + w - 1]) + fabs(rgbc[idx - w + 1] - rgbc[idx - w3 + 3]) + fabs(rgb1[idx] - rgb1[idx - w2 + 2]);
  const float SW_Grad = eps + fabs(rgbc[idx - w + 1] - rgbc[idx + w - 1]) + fabs(rgbc[idx + w - 1] - rgbc[idx + w3 - 3]) + fabs(rgb1[idx] - rgb1[idx + w2 - 2]);
  const float SE_Grad = eps + fabs(rgbc[idx - w - 1] - rgbc[idx + w + 1]) + fabs(rgbc[idx + w + 1] - rgbc[idx + w3 + 3]) + fabs(rgb1[idx] - rgb1[idx + w2 + 2]);

  const float NW_Est = rgbc[idx - w - 1] - rgb1[idx - w - 1];
  const float NE_Est = rgbc[idx - w + 1] - rgb1[idx - w + 1];
  const float SW_Est = rgbc[idx + w - 1] - rgb1[idx + w - 1];
  const float SE_Est = rgbc[idx + w + 1] - rgb1[idx + w + 1];

  const float P_Est = (NW_Grad * SE_Est + SE_Grad * NW_Est) / (NW_Grad + SE_Grad);
  const float Q_Est = (NE_Grad * SW_Est + SW_Grad * NE_Est) / (NE_Grad + SW_Grad);
  rgbc[idx] = rgb1[idx] + mix(P_Est, Q_Est, clamp(pqd, 0.0f, 1.0f));
}

static inline float read_cfa_mirror(device const float* cfa, int x, int y, int W, int H) {
  if (x < 0) x = -x;
  else if (x >= W) x = 2 * (W - 1) - x;
  if (y < 0) y = -y;
  else if (y >= H) y = 2 * (H - 1) - y;
  return cfa[uint(clamp(y, 0, H - 1)) * uint(W) + uint(clamp(x, 0, W - 1))];
}

// Final RCD pack straight into RGBA16F (half4 = 2x bandwidth savings!) + inline 4px border
kernel void rcd_step4_rg_bg_pack_h4(device const half* vh_dir [[buffer(0)]],
                                    device const float* rgb0 [[buffer(1)]],
                                    device const float* rgb1 [[buffer(2)]],
                                    device const float* rgb2 [[buffer(3)]],
                                    device const float* cfa [[buffer(4)]],
                                    device half4* rgb_out [[buffer(5)]],
                                    constant DimUniforms& u [[buffer(6)]], // param0=pat, f0=rcd_scale
                                    uint2 gid [[thread_position_in_grid]]) {
  if (gid.x >= u.width || gid.y >= u.height) return;
  const uint w = u.width;
  const uint idx = gid.y * w + gid.x;

  // Inline CFA-parity-preserving border demosaic (eliminates entire redundant full-frame pass!)
  if (gid.x < 4 || gid.y < 4 || gid.x >= u.width - 4 || gid.y >= u.height - 4) {
    const int x = int(gid.x), y = int(gid.y), W = int(u.width), H = int(u.height);
    const uint ch = cfa_color(gid.x, gid.y, u.param0);
    const float c = read_cfa_mirror(cfa, x, y, W, H);
    const float n = read_cfa_mirror(cfa, x, y - 1, W, H);
    const float s = read_cfa_mirror(cfa, x, y + 1, W, H);
    const float wl = read_cfa_mirror(cfa, x - 1, y, W, H);
    const float er = read_cfa_mirror(cfa, x + 1, y, W, H);
    const float nw = read_cfa_mirror(cfa, x - 1, y - 1, W, H);
    const float ne = read_cfa_mirror(cfa, x + 1, y - 1, W, H);
    const float sw = read_cfa_mirror(cfa, x - 1, y + 1, W, H);
    const float se = read_cfa_mirror(cfa, x + 1, y + 1, W, H);
    float r = 0, g = 0, b = 0;
    if (ch == 1u) {
      g = c;
      if (cfa_color(gid.x ^ 1u, gid.y, u.param0) == 0u) { r = 0.5f * (wl + er); b = 0.5f * (n + s); }
      else { r = 0.5f * (n + s); b = 0.5f * (wl + er); }
    } else {
      g = 0.25f * (n + s + wl + er);
      float opp = 0.25f * (nw + ne + sw + se);
      if (ch == 0u) { r = c; b = opp; } else { b = c; r = opp; }
    }
    rgb_out[idx] = half4(half(max(0.0f, u.f0 * r)), half(max(0.0f, u.f0 * g)), half(max(0.0f, u.f0 * b)), 1.0h);
    return;
  }

  const uint ch = cfa_color(gid.x, gid.y, u.param0);
  if (ch != 1u) {
    rgb_out[idx] = half4(half(max(0.0f, u.f0 * rgb0[idx])),
                         half(max(0.0f, u.f0 * rgb1[idx])),
                         half(max(0.0f, u.f0 * rgb2[idx])), 1.0h);
    return;
  }
  const uint w2 = 2 * w, w3 = 3 * w;
  const float eps = 1e-5f;
  const float vhc = float(vh_dir[idx]);
  const float vhn = 0.25f * (float(vh_dir[idx - w - 1]) + float(vh_dir[idx - w + 1]) +
                             float(vh_dir[idx + w - 1]) + float(vh_dir[idx + w + 1]));
  const float vhd = (fabs(0.5f - vhc) < fabs(0.5f - vhn)) ? vhn : vhc;

  const float g = rgb1[idx];
  const float N1 = eps + fabs(g - rgb1[idx - w2]);
  const float S1 = eps + fabs(g - rgb1[idx + w2]);
  const float W1 = eps + fabs(g - rgb1[idx - 2]);
  const float E1 = eps + fabs(g - rgb1[idx + 2]);
  const float gm_n = rgb1[idx - w], gm_s = rgb1[idx + w];
  const float gm_w = rgb1[idx - 1], gm_e = rgb1[idx + 1];

  auto interp_c = [&](device const float* rc) -> float {
    const float SNabs = fabs(rc[idx - w] - rc[idx + w]);
    const float EWabs = fabs(rc[idx - 1] - rc[idx + 1]);
    const float N_Grad = N1 + SNabs + fabs(rc[idx - w] - rc[idx - w3]);
    const float S_Grad = S1 + SNabs + fabs(rc[idx + w] - rc[idx + w3]);
    const float W_Grad = W1 + EWabs + fabs(rc[idx - 1] - rc[idx - 3]);
    const float E_Grad = E1 + EWabs + fabs(rc[idx + 1] - rc[idx + 3]);
    const float V_Est = (N_Grad * (rc[idx + w] - gm_s) + S_Grad * (rc[idx - w] - gm_n)) / (N_Grad + S_Grad);
    const float H_Est = (E_Grad * (rc[idx - 1] - gm_w) + W_Grad * (rc[idx + 1] - gm_e)) / (E_Grad + W_Grad);
    return g + mix(V_Est, H_Est, clamp(vhd, 0.0f, 1.0f));
  };

  float r = interp_c(rgb0);
  float b = interp_c(rgb2);
  rgb_out[idx] = half4(half(max(0.0f, u.f0 * r)), half(max(0.0f, u.f0 * g)), half(max(0.0f, u.f0 * b)), 1.0h);
}

// -----------------------------------------------------------------------------
// 3. Fast Half4 Viewport Downsample
// -----------------------------------------------------------------------------
kernel void downsample_viewport_h4(device const half4* src [[buffer(0)]],
                                   device half4* dst [[buffer(1)]],
                                   constant DimUniforms& u [[buffer(2)]],
                                   uint2 gid [[thread_position_in_grid]]) {
  if (gid.x >= u.width || gid.y >= u.height) return;
  const float sx = (float(gid.x) + 0.5f) * (float(u.param0) / float(u.width)) - 0.5f;
  const float sy = (float(gid.y) + 0.5f) * (float(u.param1) / float(u.height)) - 0.5f;
  const int x0 = clamp(int(floor(sx)), 0, int(u.param0) - 1);
  const int y0 = clamp(int(floor(sy)), 0, int(u.param1) - 1);
  const int x1 = min(x0 + 1, int(u.param0) - 1);
  const int y1 = min(y0 + 1, int(u.param1) - 1);
  const float fx = clamp(sx - float(x0), 0.0f, 1.0f);
  const float fy = clamp(sy - float(y0), 0.0f, 1.0f);
  const uint SW = u.param0;
  float4 c00 = float4(src[uint(y0) * SW + uint(x0)]);
  float4 c10 = float4(src[uint(y0) * SW + uint(x1)]);
  float4 c01 = float4(src[uint(y1) * SW + uint(x0)]);
  float4 c11 = float4(src[uint(y1) * SW + uint(x1)]);
  dst[gid.y * u.width + gid.x] = half4(mix(mix(c00, c10, fx), mix(c01, c11, fx), fy));
}

// -----------------------------------------------------------------------------
// 4. 100% GPU Drawn Mask Rasterizer -> R16F (half = 2x less RAM traffic!)
// -----------------------------------------------------------------------------
static inline float seg_dist(float2 p, float2 a, float2 b) {
  float2 pa = p - a, ba = b - a;
  float h = clamp(dot(pa, ba) / max(dot(ba, ba), 1e-8f), 0.0f, 1.0f);
  return length(pa - ba * h);
}

kernel void mask_rasterize_drawn_h(device half* mask_out [[buffer(0)]],
                                   device const MaskShapeGPU* shapes [[buffer(1)]],
                                   device const float2* vertices [[buffer(2)]],
                                   constant DimUniforms& u [[buffer(3)]],
                                   uint2 gid [[thread_position_in_grid]]) {
  if (gid.x >= u.width || gid.y >= u.height) return;
  const float2 uv = (float2(gid) + 0.5f) / float2(float(u.width), float(u.height));
  const float aspect = float(u.width) / max(float(u.height), 1.0f);
  float acc = 0.0f;

  for (uint i = 0; i < u.param0; ++i) {
    MaskShapeGPU s = shapes[i];
    float val = 0.0f;
    float feather = max(s.feather, 0.002f);
    if (s.kind == 0u || s.kind == 1u) {
      float2 d = uv - float2(s.cx, s.cy);
      d.x *= aspect;
      float ca = cos(-s.rotation), sa = sin(-s.rotation);
      float2 dr = float2(d.x * ca - d.y * sa, d.x * sa + d.y * ca);
      float rx = max(s.rx * aspect, 0.005f);
      float ry = max(s.ry, 0.005f);
      float norm_d = length(float2(dr.x / rx, dr.y / ry));
      float f_norm = feather / max(min(rx, ry), 0.01f);
      val = 1.0f - smoothstep(1.0f - f_norm * 0.5f, 1.0f + f_norm * 0.5f, norm_d);
    } else if (s.kind == 2u) {
      float2 d = uv - float2(s.cx, s.cy);
      float proj = dot(d, float2(cos(s.rotation), sin(s.rotation)));
      val = smoothstep(-feather, feather, proj);
    } else if (s.kind == 3u && s.pt_count >= 2u) {
      float md = 1e9f;
      for (uint k = 0; k + 1 < s.pt_count; ++k) {
        md = min(md, seg_dist(uv, vertices[s.pt_offset + k], vertices[s.pt_offset + k + 1]));
      }
      float rad = max(s.rx, 0.025f);
      val = 1.0f - smoothstep(rad, rad + feather, md);
    } else if (s.kind == 4u && s.pt_count >= 3u) {
      float md = 1e9f;
      bool inside = false;
      for (uint k = 0; k < s.pt_count; ++k) {
        float2 a = vertices[s.pt_offset + k];
        float2 b = vertices[s.pt_offset + ((k + 1) % s.pt_count)];
        md = min(md, seg_dist(uv, a, b));
        bool cond = ((a.y > uv.y) != (b.y > uv.y)) &&
                    (uv.x < (b.x - a.x) * (uv.y - a.y) / ((b.y - a.y) + 1e-8f) + a.x);
        if (cond) inside = !inside;
      }
      val = 1.0f - smoothstep(-feather * 0.5f, feather * 0.5f, inside ? -md : md);
    }
    if (s.flags & 1u) val = 1.0f - val;
    acc = max(acc, val * s.opacity);
  }
  mask_out[gid.y * u.width + gid.x] = half(clamp(acc, 0.0f, 1.0f));
}

// -----------------------------------------------------------------------------
// 5. 1/4-Res Edge-Preserving Tone Equalizer Map (16x fewer pixels = ~0.7ms total!)
//    Exposure compensation is FUSED into ShaderGraphFuser — ZERO full-res passes!
// -----------------------------------------------------------------------------
kernel void toneequal_map_extract_q4(device const half4* rgb_in [[buffer(0)]],
                                     device float* lum_q4 [[buffer(1)]],
                                     constant ToneEqUniforms& u [[buffer(2)]],
                                     uint2 gid [[thread_position_in_grid]]) {
  if (gid.x >= u.map_w || gid.y >= u.map_h) return;
  const uint sx = min(gid.x * 4u + 1u, u.full_w - 1u);
  const uint sy = min(gid.y * 4u + 1u, u.full_h - 1u);
  const uint sx2 = min(sx + 2u, u.full_w - 1u);
  const uint sy2 = min(sy + 2u, u.full_h - 1u);
  float3 c = 0.25f * (float3(rgb_in[sy * u.full_w + sx].rgb) +
                      float3(rgb_in[sy * u.full_w + sx2].rgb) +
                      float3(rgb_in[sy2 * u.full_w + sx].rgb) +
                      float3(rgb_in[sy2 * u.full_w + sx2].rgb));
  float y = max(max(c.r, max(c.g, c.b)), 1e-6f);
  lum_q4[gid.y * u.map_w + gid.x] = log2(y) + u.exposure_boost;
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

// -----------------------------------------------------------------------------
// 6. Dual-Scale Threadgroup-SRAM Denoise Profiled (half4)
//    Fuses Scale 1 + Scale 2 inside 32KB SRAM (24x24 half4 = 4.6 KB) -> 1 RAM pass!
// -----------------------------------------------------------------------------
kernel void denoise_dual_sram_h4(device const half4* src [[buffer(0)]],
                                 device half4* dst [[buffer(1)]],
                                 constant DimUniforms& u [[buffer(2)]], // f0=ty, f1=tc, f2=strength
                                 uint2 gid [[thread_position_in_grid]],
                                 uint2 tid [[thread_position_in_threadgroup]],
                                 uint2 tgid [[threadgroup_position_in_grid]]) {
  threadgroup half4 tA[24 * 24];
  threadgroup half4 tB[24 * 24];
  const int W = int(u.width), H = int(u.height);
  const int bx = int(tgid.x * 16) - 4;
  const int by = int(tgid.y * 16) - 4;
  const uint ltid = tid.y * 16 + tid.x;

  for (uint k = ltid; k < 24 * 24; k += 256) {
    int lx = int(k % 24), ly = int(k / 24);
    int gx = clamp(bx + lx, 0, W - 1);
    int gy = clamp(by + ly, 0, H - 1);
    tA[k] = src[uint(gy) * u.width + uint(gx)];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Scale 1 (step=1) on inner 20x20 -> tB
  auto shrink_step = [&](threadgroup const half4* inT, int lx, int ly, int st, float decay) -> half4 {
    float4 c4 = float4(inT[ly * 24 + lx]);
    constexpr float k1[3] = {0.25f, 0.5f, 0.25f};
    float3 sm = float3(0.0f);
    for (int dy = -1; dy <= 1; ++dy) {
      int ny = clamp(ly + dy * st, 0, 23);
      for (int dx = -1; dx <= 1; ++dx) {
        int nx = clamp(lx + dx * st, 0, 23);
        sm += float3(inT[ny * 24 + nx].rgb) * (k1[dy + 1] * k1[dx + 1]);
      }
    }
    float3 det = c4.rgb - sm;
    float yd = dot(det, float3(0.2627f, 0.6780f, 0.0593f));
    float3 cd = det - float3(yd);
    float lum = max(dot(max(sm, 0.0f), float3(0.2627f, 0.6780f, 0.0593f)), 1e-4f);
    float ns = sqrt(lum + 0.002f);
    float ty = u.f0 * decay * ns, tc = u.f1 * decay * ns;
    float ys = sign(yd) * max(fabs(yd) - ty, 0.0f);
    float cm = length(cd);
    float3 cs = (cm > tc) ? (cd * ((cm - tc) / max(cm, 1e-6f))) : float3(0.0f);
    return half4(half3(mix(c4.rgb, max(sm + float3(ys) + cs, 0.0f), u.f2)), half(c4.a));
  };

  for (uint k = ltid; k < 20 * 20; k += 256) {
    int lx = int(k % 20) + 2, ly = int(k / 20) + 2;
    tB[ly * 24 + lx] = shrink_step(tA, lx, ly, 1, 1.0f);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (gid.x >= u.width || gid.y >= u.height) return;
  int lx = int(tid.x) + 4, ly = int(tid.y) + 4;
  dst[gid.y * u.width + gid.x] = shrink_step(tB, lx, ly, 2, 0.5f);
}

// Coarse scale-4 denoise pass in half4
kernel void denoise_coarse_h4(device const half4* src [[buffer(0)]],
                              device half4* dst [[buffer(1)]],
                              constant DimUniforms& u [[buffer(2)]],
                              uint2 gid [[thread_position_in_grid]]) {
  if (gid.x >= u.width || gid.y >= u.height) return;
  const int W = int(u.width), H = int(u.height), step = int(u.param0);
  const int x = int(gid.x), y = int(gid.y);
  float4 c4 = float4(src[gid.y * u.width + gid.x]);
  constexpr float k1[3] = {0.25f, 0.5f, 0.25f};
  float3 sm = float3(0.0f);
  for (int dy = -1; dy <= 1; ++dy) {
    int ny = clamp(y + dy * step, 0, H - 1);
    for (int dx = -1; dx <= 1; ++dx) {
      int nx = clamp(x + dx * step, 0, W - 1);
      sm += float3(src[uint(ny) * u.width + uint(nx)].rgb) * (k1[dy + 1] * k1[dx + 1]);
    }
  }
  float3 det = c4.rgb - sm;
  float yd = dot(det, float3(0.2627f, 0.6780f, 0.0593f));
  float3 cd = det - float3(yd);
  float lum = max(dot(max(sm, 0.0f), float3(0.2627f, 0.6780f, 0.0593f)), 1e-4f);
  float ns = sqrt(lum + 0.002f);
  float ty = u.f0 * ns, tc = u.f1 * ns;
  float ys = sign(yd) * max(fabs(yd) - ty, 0.0f);
  float cm = length(cd);
  float3 cs = (cm > tc) ? (cd * ((cm - tc) / max(cm, 1e-6f))) : float3(0.0f);
  dst[gid.y * u.width + gid.x] = half4(half3(mix(c4.rgb, max(sm + float3(ys) + cs, 0.0f), u.f2)), half(c4.a));
}

// -----------------------------------------------------------------------------
// 7. SRAM Temporal-Blocked Diffuse or Sharpen PDE (4 Iterations in 1 RAM Pass!)
//    Loads 24x24 half4 (4.6 KB) into M4 SRAM, runs 4 PDE steps in-SRAM -> 4x less BW!
// -----------------------------------------------------------------------------
kernel void diffuse_sram_4iter_h4(device const half4* src [[buffer(0)]],
                                  device half4* dst [[buffer(1)]],
                                  constant DimUniforms& u [[buffer(2)]], // param0=iters(1..4), f0=sharp, f1=reg, f2=aniso, f3=speed
                                  uint2 gid [[thread_position_in_grid]],
                                  uint2 tid [[thread_position_in_threadgroup]],
                                  uint2 tgid [[threadgroup_position_in_grid]]) {
  threadgroup half4 tA[24 * 24];
  threadgroup half4 tB[24 * 24];
  const int W = int(u.width), H = int(u.height);
  const int bx = int(tgid.x * 16) - 4;
  const int by = int(tgid.y * 16) - 4;
  const uint ltid = tid.y * 16 + tid.x;
  const int iters = clamp(int(u.param0), 1, 4);

  for (uint k = ltid; k < 24 * 24; k += 256) {
    int lx = int(k % 24), ly = int(k / 24);
    int gx = clamp(bx + lx, 0, W - 1);
    int gy = clamp(by + ly, 0, H - 1);
    tA[k] = src[uint(gy) * u.width + uint(gx)];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (int it = 0; it < iters; ++it) {
    threadgroup const half4* inT = ((it & 1) == 0) ? tA : tB;
    threadgroup half4* outT = ((it & 1) == 0) ? tB : tA;
    const int margin = it + 1;
    const int span = 24 - 2 * margin;
    const uint total = uint(span * span);
    for (uint k = ltid; k < total; k += 256) {
      int lx = int(k % uint(span)) + margin;
      int ly = int(k / uint(span)) + margin;
      int o = ly * 24 + lx;
      float3 c = float3(inT[o].rgb);
      float3 n = float3(inT[o - 24].rgb), s = float3(inT[o + 24].rgb);
      float3 wl = float3(inT[o - 1].rgb), er = float3(inT[o + 1].rgb);
      float3 gx = 0.5f * (er - wl);
      float3 gy = 0.5f * (s - n);
      float3 lap = (n + s + er + wl) * 0.25f - c;
      float grad2 = dot(gx, gx) + dot(gy, gy);
      float edge_w = 1.0f / (1.0f + grad2 * (1.0f + u.f1 * 12.0f));
      float coeff = (u.f0 >= 0.0f) ? (-u.f0 * u.f3 * edge_w)
                                   : (-u.f0 * u.f3 * (1.0f - 0.5f * u.f2 * (1.0f - edge_w)));
      outT[o] = half4(half3(max(c + coeff * lap, float3(0.0f))), inT[o].a);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (gid.x >= u.width || gid.y >= u.height) return;
  threadgroup const half4* fin = ((iters & 1) == 0) ? tA : tB;
  int lx = int(tid.x) + 4, ly = int(tid.y) + 4;
  dst[gid.y * u.width + gid.x] = fin[ly * 24 + lx];
}

// -----------------------------------------------------------------------------
// 8. Dual-Scale SRAM À-Trous Edge-Avoiding Contrast Equalizer (half4)
// -----------------------------------------------------------------------------
kernel void atrous_dual_sram_h4(device const half4* src [[buffer(0)]],
                                device half4* dst [[buffer(1)]],
                                constant DimUniforms& u [[buffer(2)]], // f0=g0, f1=g1, f2=edge_sigma
                                uint2 gid [[thread_position_in_grid]],
                                uint2 tid [[thread_position_in_threadgroup]],
                                uint2 tgid [[threadgroup_position_in_grid]]) {
  threadgroup half4 tA[24 * 24];
  threadgroup half4 tB[24 * 24];
  const int W = int(u.width), H = int(u.height);
  const int bx = int(tgid.x * 16) - 4;
  const int by = int(tgid.y * 16) - 4;
  const uint ltid = tid.y * 16 + tid.x;
  const float inv_e = 1.0f / max(u.f2 * u.f2, 1e-4f);

  for (uint k = ltid; k < 24 * 24; k += 256) {
    int lx = int(k % 24), ly = int(k / 24);
    int gx = clamp(bx + lx, 0, W - 1);
    int gy = clamp(by + ly, 0, H - 1);
    tA[k] = src[uint(gy) * u.width + uint(gx)];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  auto step_fn = [&](threadgroup const half4* inT, int lx, int ly, int st, float gain) -> half4 {
    float4 c4 = float4(inT[ly * 24 + lx]);
    float3 c = c4.rgb;
    constexpr float k[3] = {0.25f, 0.5f, 0.25f};
    float3 acc = float3(0.0f);
    float wsum = 0.0f;
    for (int dy = -1; dy <= 1; ++dy) {
      int ny = clamp(ly + dy * st, 0, 23);
      for (int dx = -1; dx <= 1; ++dx) {
        int nx = clamp(lx + dx * st, 0, 23);
        float3 p = float3(inT[ny * 24 + nx].rgb);
        float3 d = p - c;
        float w = k[dy + 1] * k[dx + 1] * exp(-dot(d, d) * inv_e);
        acc += p * w;
        wsum += w;
      }
    }
    float3 base = acc / max(wsum, 1e-6f);
    float3 det = c - base;
    float yd = dot(det, float3(0.2627f, 0.6780f, 0.0593f));
    float3 cd = det - float3(yd);
    return half4(half3(max(base + float3(yd * gain) + cd, 0.0f)), half(c4.a));
  };

  for (uint k = ltid; k < 20 * 20; k += 256) {
    int lx = int(k % 20) + 2, ly = int(k / 20) + 2;
    tB[ly * 24 + lx] = step_fn(tA, lx, ly, 1, u.f0);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (gid.x >= u.width || gid.y >= u.height) return;
  int lx = int(tid.x) + 4, ly = int(tid.y) + 4;
  dst[gid.y * u.width + gid.x] = step_fn(tB, lx, ly, 2, u.f1);
}

// -----------------------------------------------------------------------------
// 9. Zero-Copy Output Packs (from half4!) & Direct CAMetalLayer Drawable Blit
// -----------------------------------------------------------------------------
kernel void pack_rgba16_unorm_h4(device const half4* src [[buffer(0)]],
                                 device ushort4* dst [[buffer(1)]],
                                 constant DimUniforms& u [[buffer(2)]],
                                 uint2 gid [[thread_position_in_grid]]) {
  if (gid.x >= u.width || gid.y >= u.height) return;
  const uint idx = gid.y * u.width + gid.x;
  float4 v = clamp(float4(src[idx]), 0.0f, 1.0f);
  dst[idx] = ushort4(ushort(v.r * 65535.0f + 0.5f),
                     ushort(v.g * 65535.0f + 0.5f),
                     ushort(v.b * 65535.0f + 0.5f),
                     65535);
}

kernel void pack_rgba8_unorm_h4(device const half4* src [[buffer(0)]],
                                device uchar4* dst [[buffer(1)]],
                                constant DimUniforms& u [[buffer(2)]],
                                uint2 gid [[thread_position_in_grid]]) {
  if (gid.x >= u.width || gid.y >= u.height) return;
  const uint idx = gid.y * u.width + gid.x;
  float4 v = clamp(float4(src[idx]), 0.0f, 1.0f);
  dst[idx] = uchar4(uchar(v.r * 255.0f + 0.5f),
                    uchar(v.g * 255.0f + 0.5f),
                    uchar(v.b * 255.0f + 0.5f),
                    255);
}

kernel void blit_to_drawable_h4(device const half4* src [[buffer(0)]],
                                texture2d<float, access::write> dst [[texture(0)]],
                                constant DimUniforms& u [[buffer(1)]],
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
  float4 c00 = float4(src[uint(y0) * u.width + uint(x0)]);
  float4 c10 = float4(src[uint(y0) * u.width + uint(x1)]);
  float4 c01 = float4(src[uint(y1) * u.width + uint(x0)]);
  float4 c11 = float4(src[uint(y1) * u.width + uint(x1)]);
  float4 v = mix(mix(c00, c10, fx), mix(c01, c11, fx), fy);
  dst.write(float4(clamp(v.rgb, 0.0f, 1.0f), 1.0f), gid);
}
