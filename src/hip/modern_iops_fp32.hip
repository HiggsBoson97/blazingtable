// =============================================================================
// Blazingtable — HIP (ROCm, gfx1103 / RDNA3 wave32) pure FP32 modern
// spatial / geometry / LUT kernels.
//
// The 12 kernel entry points of src/metal/modern_iops_fp32.metal, one for one,
// with the same block geometry and the same IEEE FP32 math. Metal
// constant X& u [[buffer(n)]] binds become by-value kernel parameters (kernarg
// memory), texture3d<float, access::sample> becomes a flat const float4* LUT
// buffer read through bt_trilerp_clamp4(), and every numeric constant, epsilon,
// branch and FP32 association order is kept from the Metal source.
// =============================================================================

#include "pointwise_math.hip.h"

// ABI: uniform-block size/offset locks, identical to the host translation unit.
static_assert(sizeof(HotPixelsUniforms) == 16, "HotPixelsUniforms size mismatch");
static_assert(sizeof(CaCorrectRgbUniforms) == 16, "CaCorrectRgbUniforms size mismatch");
static_assert(offsetof(AShiftLensUniforms, h_row0) == 16 && sizeof(AShiftLensUniforms) == 96,
              "AShiftLensUniforms layout mismatch");
static_assert(sizeof(LensSharpUniforms) == 16, "LensSharpUniforms size mismatch");
static_assert(offsetof(HazeUniforms, airlight) == 16 && sizeof(HazeUniforms) == 32,
              "HazeUniforms layout mismatch");
static_assert(offsetof(Lut3DUniforms, dom_min) == 32 && sizeof(Lut3DUniforms) == 64,
              "Lut3DUniforms layout mismatch");
static_assert(sizeof(LocalContrastUniforms) == 32, "LocalContrastUniforms size mismatch");
static_assert(sizeof(BlurCensorUniforms) == 32, "BlurCensorUniforms size mismatch");
static_assert(sizeof(GrainDitherUniforms) == 32, "GrainDitherUniforms size mismatch");
static_assert(offsetof(BordersUniforms, fill_color) == 32 && sizeof(BordersUniforms) == 48,
              "BordersUniforms layout mismatch");

/// --- flat-buffer replacement for texture3d<float, access::sample> ------------
/// Clamp-to-edge 3D linear filtering: Metal places texel centres at
/// (i + 0.5) / dim, so the fractional coordinate is (uv * dim - 0.5) per axis.
/// A .cube / ICC 3D LUT is stored R fastest (x), G middle (y), B slowest (z),
/// i.e. index = x + y * dim + z * dim * dim, the exact order Metal's 3D texture
/// replaceRegion lays down.
static __device__ inline float4 bt_trilerp_clamp4_rgba(const float4* lut, uint lut_dim, float3 uvw) {
  if (lut_dim == 0u) return float4(0.0f, 0.0f, 0.0f, 0.0f);
  const float sx = uvw.x * float(lut_dim) - 0.5f;
  const float sy = uvw.y * float(lut_dim) - 0.5f;
  const float sz = uvw.z * float(lut_dim) - 0.5f;
  const int x0 = int(floor(sx));
  const int y0 = int(floor(sy));
  const int z0 = int(floor(sz));
  const float fx = sx - float(x0);
  const float fy = sy - float(y0);
  const float fz = sz - float(z0);
  const int last = int(lut_dim) - 1;
  const int xa = bt_clamp(x0, 0, last), xb = bt_clamp(x0 + 1, 0, last);
  const int ya = bt_clamp(y0, 0, last), yb = bt_clamp(y0 + 1, 0, last);
  const int za = bt_clamp(z0, 0, last), zb = bt_clamp(z0 + 1, 0, last);
  const uint d = lut_dim;
  const uint d2 = d * d;
  const uint oa = uint(ya) * d + uint(za) * d2;
  const uint ob = uint(yb) * d + uint(za) * d2;
  const uint oc = uint(ya) * d + uint(zb) * d2;
  const uint od = uint(yb) * d + uint(zb) * d2;
  const float4 v_a0 = bt_mix(lut[oa + uint(xa)], lut[oa + uint(xb)], fx);
  const float4 v_b0 = bt_mix(lut[ob + uint(xa)], lut[ob + uint(xb)], fx);
  const float4 v_a1 = bt_mix(lut[oc + uint(xa)], lut[oc + uint(xb)], fx);
  const float4 v_b1 = bt_mix(lut[od + uint(xa)], lut[od + uint(xb)], fx);
  return bt_mix(bt_mix(v_a0, v_b0, fy), bt_mix(v_a1, v_b1, fy), fz);
}

static __device__ inline float3 bt_trilerp_clamp4(const float4* lut, uint lut_dim, float3 uvw) {
  const float4 v = bt_trilerp_clamp4_rgba(lut, lut_dim, uvw);
  return float3(v.x, v.y, v.z);
}

/// --- LUT3D domain / transfer helpers (exact Metal FP32 expressions) ----------
static __device__ inline float3 lin_rec2020_to_srgb_oetf(float3 rgb) {
  const float r =  1.6604910f * rgb.x - 0.5876411f * rgb.y - 0.0728499f * rgb.z;
  const float g = -0.1245505f * rgb.x + 1.1328999f * rgb.y - 0.0083494f * rgb.z;
  const float b = -0.0181508f * rgb.x - 0.1005789f * rgb.y + 1.1187297f * rgb.z;
  const float3 v = bt_clamp(float3(r, g, b), 0.0f, 1.0f);
  const float3 lo = v * 12.92f;
  const float3 hi = bt_splat3(1.055f) * bt_pow(bt_max(v, 1e-7f), bt_splat3(1.0f / 2.4f)) - bt_splat3(0.055f);
  // WHY: MSL select(hi, lo, c) == (c ? lo : hi), so the linear segment wins below
  // WHY: the knee -- identical to apply_oetf() in pointwise_math.hip.h.
  return float3(v.x <= 0.0031308f ? lo.x : hi.x,
                v.y <= 0.0031308f ? lo.y : hi.y,
                v.z <= 0.0031308f ? lo.z : hi.z);
}

static __device__ inline float3 srgb_oetf_to_lin_rec2020(float3 s) {
  s = bt_clamp(s, 0.0f, 1.0f);
  const float3 lo = s / 12.92f;
  const float3 hi = bt_pow((s + bt_splat3(0.055f)) / bt_splat3(1.055f), bt_splat3(2.4f));
  // WHY: MSL select(hi, lo, c) == (c ? lo : hi) -- identical to apply_eotf_inv().
  const float3 lin = float3(s.x <= 0.04045f ? lo.x : hi.x,
                            s.y <= 0.04045f ? lo.y : hi.y,
                            s.z <= 0.04045f ? lo.z : hi.z);
  return float3(
      0.6274039f * lin.x + 0.3292830f * lin.y + 0.0433131f * lin.z,
      0.0690973f * lin.x + 0.9195404f * lin.y + 0.0113623f * lin.z,
      0.0163914f * lin.x + 0.0880133f * lin.y + 0.8955953f * lin.z);
}

// =============================================================================
// 1. HOTPIXELS (Pre-Demosaic Bayer uint16 median outlier removal)
// =============================================================================
extern "C" __global__ void hotpixels_bayer_u16(const ushort* raw_in, ushort* raw_out, HotPixelsUniforms u) {
  const uint2 gid = uint2(blockIdx.x * blockDim.x + threadIdx.x, blockIdx.y * blockDim.y + threadIdx.y);
  if (gid.x >= u.raw_width || gid.y >= u.raw_height) return;
  const uint idx = gid.y * u.raw_width + gid.x;
  float c = float(raw_in[idx]);
  if (gid.x < 2u || gid.y < 2u || gid.x + 2u >= u.raw_width || gid.y + 2u >= u.raw_height) {
    raw_out[idx] = ushort(c);
    return;
  }
  float n0 = float(raw_in[(gid.y - 2u) * u.raw_width + gid.x]);
  float n1 = float(raw_in[(gid.y + 2u) * u.raw_width + gid.x]);
  float n2 = float(raw_in[gid.y * u.raw_width + (gid.x - 2u)]);
  float n3 = float(raw_in[gid.y * u.raw_width + (gid.x + 2u)]);
  float nmax = bt_max(bt_max(n0, n1), bt_max(n2, n3));
  float nmin = bt_min(bt_min(n0, n1), bt_min(n2, n3));
  float nmid = 0.25f * (n0 + n1 + n2 + n3);
  float thr = bt_max(u.threshold * 16383.0f, 16.0f);
  if (c > nmax + thr || c < nmin - thr) {
    c = bt_mix(c, nmid, bt_clamp(u.strength, 0.0f, 1.0f));
  }
  raw_out[idx] = ushort(bt_clamp(c + 0.5f, 0.0f, 65535.0f));
}

// =============================================================================
// 2. CACORRECT (Green-Guided Chromatic Aberration Suppression, FP32)
// =============================================================================
extern "C" __global__ void cacorrect_rgb_f4(const float4* src, float4* dst, CaCorrectRgbUniforms u) {
  const uint2 gid = uint2(blockIdx.x * blockDim.x + threadIdx.x, blockIdx.y * blockDim.y + threadIdx.y);
  if (gid.x >= u.width || gid.y >= u.height) return;
  const uint idx = gid.y * u.width + gid.x;
  const int W = int(u.width), H = int(u.height);
  const float3 c = bt_xyz(src[idx]);
  const int r = bt_clamp(int(roundf(u.radius * 0.5f)), 1, 4);
  float acc_rg = 0.0f, acc_bg = 0.0f, wsum = 0.0f;
  for (int dy = -r; dy <= r; ++dy) {
    const int ny = bt_clamp(int(gid.y) + dy, 0, H - 1);
    for (int dx = -r; dx <= r; ++dx) {
      const int nx = bt_clamp(int(gid.x) + dx, 0, W - 1);
      const float3 p = bt_xyz(src[uint(ny) * u.width + uint(nx)]);
      const float dg = p.y - c.y;
      const float w = exp(-dg * dg / 0.002f - float(dx * dx + dy * dy) * 0.25f);
      acc_rg += (p.x - p.y) * w;
      acc_bg += (p.z - p.y) * w;
      wsum += w;
    }
  }
  const float rg_ref = acc_rg / bt_max(wsum, 1e-6f);
  const float bg_ref = acc_bg / bt_max(wsum, 1e-6f);
  const float k = bt_clamp(u.strength, 0.0f, 1.0f);
  const float nr = bt_mix(c.x, c.y + rg_ref, k);
  const float nb = bt_mix(c.z, c.y + bg_ref, k);
  dst[idx] = bt_f4(bt_max(float3(nr, c.y, nb), 0.0f), 1.0f);
}

// =============================================================================
// 3. ASHIFT (3x3 Perspective Homography) + NATIVE LENS
// =============================================================================
static __device__ inline float4 catmull_weights(float t) {
  const float t2 = t * t;
  const float t3 = t2 * t;
  return float4(
      -0.5f * t + t2 - 0.5f * t3,
      1.0f - 2.5f * t2 + 1.5f * t3,
      0.5f * t + 2.0f * t2 - 1.5f * t3,
      -0.5f * t2 + 0.5f * t3);
}

static __device__ inline float4 sample_catmull_rom_f4(const float4* src, uint w, uint h, float2 uv) {
  if (uv.x < 0.0f || uv.x > 1.0f || uv.y < 0.0f || uv.y > 1.0f) return float4(0.0f, 0.0f, 0.0f, 1.0f);
  const float sx = bt_clamp(uv.x * float(w) - 0.5f, 0.0f, float(w - 1u));
  const float sy = bt_clamp(uv.y * float(h) - 0.5f, 0.0f, float(h - 1u));
  const int ix = int(floor(sx));
  const int iy = int(floor(sy));
  const float4 wx = catmull_weights(sx - float(ix));
  const float4 wy = catmull_weights(sy - float(iy));
  const int max_x = int(w) - 1;
  const int max_y = int(h) - 1;
  float4 acc = bt_splat4(0.0f);
  for (int dy = -1; dy <= 2; ++dy) {
    const uint yy = uint(bt_clamp(iy + dy, 0, max_y));
    float4 row_acc = bt_splat4(0.0f);
    for (int dx = -1; dx <= 2; ++dx) {
      const uint xx = uint(bt_clamp(ix + dx, 0, max_x));
      row_acc += src[yy * w + xx] * bt_comp4(wx, uint(dx + 1));
    }
    acc += row_acc * bt_comp4(wy, uint(dy + 1));
  }
  return bt_f4(bt_max(bt_xyz(acc), 0.0f), 1.0f);
}

extern "C" __global__ void ashift_lens_warp_f4(const float4* src, float4* dst, AShiftLensUniforms u) {
  const uint2 gid = uint2(blockIdx.x * blockDim.x + threadIdx.x, blockIdx.y * blockDim.y + threadIdx.y);
  if (gid.x >= u.dst_w || gid.y >= u.dst_h) return;
  const float2 uv = (bt_f2_from_u2(gid) + 0.5f) / float2(float(u.dst_w), float(u.dst_h));
  float2 p = uv * 2.0f - 1.0f;
  const float r2_out = bt_dot2(p, p);

  const bool is_identity_geo =
      (u.src_w == u.dst_w && u.src_h == u.dst_h) &&
      bt_abs(u.k1) < 1e-6f && bt_abs(u.k2) < 1e-6f &&
      bt_abs(u.tca_r - 1.0f) < 1e-6f && bt_abs(u.tca_b - 1.0f) < 1e-6f &&
      bt_abs(u.par - 1.0f) < 1e-6f &&
      bt_abs(u.h_row0.x - 1.0f) < 1e-6f && bt_abs(u.h_row0.y) < 1e-6f && bt_abs(u.h_row0.z) < 1e-6f &&
      bt_abs(u.h_row1.x) < 1e-6f && bt_abs(u.h_row1.y - 1.0f) < 1e-6f && bt_abs(u.h_row1.z) < 1e-6f &&
      bt_abs(u.h_row2.x) < 1e-6f && bt_abs(u.h_row2.y) < 1e-6f && bt_abs(u.h_row2.z - 1.0f) < 1e-6f;

  float3 rgb;
  float r2 = r2_out;
  if (is_identity_geo) {
    rgb = bt_xyz(src[gid.y * u.src_w + gid.x]);
  } else {
    p.x *= u.par;
    const float3 p3 = float3(p.x, p.y, 1.0f);
    const float3 hp = float3(bt_dot3(bt_xyz(u.h_row0), p3),
                             bt_dot3(bt_xyz(u.h_row1), p3),
                             bt_dot3(bt_xyz(u.h_row2), p3));
    const float hz = bt_max(bt_abs(hp.z), 1e-5f);
    const float sgn = bt_sign(hp.z);
    const float2 q = float2((hp.x / hz) * sgn, (hp.y / hz) * sgn);
    r2 = bt_dot2(q, q);
    const float dist = 1.0f + u.k1 * r2 + u.k2 * r2 * r2;
    const float2 q_g = q * dist;
    const float2 q_r = q_g * u.tca_r;
    const float2 q_b = q_g * u.tca_b;
    const float2 uv_g = q_g * 0.5f + 0.5f;
    if (bt_abs(u.tca_r - 1.0f) > 1e-5f || bt_abs(u.tca_b - 1.0f) > 1e-5f) {
      rgb.x = sample_catmull_rom_f4(src, u.src_w, u.src_h, q_r * 0.5f + 0.5f).x;
      rgb.y = sample_catmull_rom_f4(src, u.src_w, u.src_h, uv_g).y;
      rgb.z = sample_catmull_rom_f4(src, u.src_w, u.src_h, q_b * 0.5f + 0.5f).z;
    } else {
      rgb = bt_xyz(sample_catmull_rom_f4(src, u.src_w, u.src_h, uv_g));
    }
  }
  if (bt_abs(u.vig_corr) > 1e-5f) {
    rgb = rgb * bt_max(0.1f, 1.0f + u.vig_corr * r2);
  }
  dst[gid.y * u.dst_w + gid.x] = bt_f4(bt_max(rgb, 0.0f), 1.0f);
}

/// --- 2-pass separable multi-scale luminance radial deconvolution ------------
static __device__ inline float rec2020_y(float3 rgb) {
  return bt_dot(bt_max(rgb, 0.0f), float3(0.2627f, 0.6780f, 0.0593f));
}

// HW: lens radial tiles. The horizontal pass stages kLensTileCols luma samples per
// HW: row (its kLensHalo-column halo included); the vertical pass stages a
// HW: kLensVBlkX x kLensVBlkY output tile with the kLensHalo-row luma halo and the
// HW: kLensVWin-column span of its 5x5 min/max window. Both block shapes travel with
// HW: these constants and the launchers size their grids from them.
constexpr int kLensHalo = 7;
constexpr int kLensTileW = 128;
constexpr int kLensTileH = 2;
constexpr int kLensTileCols = kLensTileW + 2 * kLensHalo;
constexpr int kLensVBlkX = 32;
constexpr int kLensVBlkY = 32;
constexpr int kLensVWin = 2;
constexpr int kLensVTileRows = kLensVBlkY + 2 * kLensHalo;
constexpr int kLensVTileCols = kLensVBlkX + 2 * kLensVWin;
// WHY: the vertical pass recomputes the centre luma from src, so it stages its own
// WHY: rec2020_y tile of just the 5x5 range window's reach (kLensVWin rows/cols each way).
constexpr int kLensVY0Rows = kLensVBlkY + 2 * kLensVWin;
constexpr int kLensVY0Cols = kLensVBlkX + 2 * kLensVWin;

extern "C" __global__ void lens_radial_blur_h_f4(const float4* src, float4* tmp_luma, LensSharpUniforms u) {
  // HW: the pass reads +/- 7 luma samples of its own row for every output pixel, so a
  // HW: direct implementation loads 15 float4 and evaluates rec2020_y 15 times per
  // HW: pixel and over-reads each row by a 14-pixel halo per 16-pixel block. Staging
  // HW: the row strip in LDS evaluates rec2020_y once per src pixel and reads the row
  // HW: once (a 14-pixel halo per 128-column block).
  __shared__ float sh_y[kLensTileH * kLensTileCols];
  if (int(blockDim.x) != kLensTileW || int(blockDim.y) != kLensTileH) return;
  const int w = int(u.width);
  const int h = int(u.height);
  const int tile_x = int(blockIdx.x) * kLensTileW;
  const int tile_y = int(blockIdx.y) * kLensTileH;
  // HW: the strip is staged as (row, col) walks rather than a flat index whose row
  // HW: comes from a divide by the non-power-of-two kLensTileCols.
  const int r = int(threadIdx.y);
  const int gy = tile_y + r;
  if (gy < h) {
    const uint row = uint(gy) * u.width;
    for (int c = int(threadIdx.x); c < kLensTileCols; c += kLensTileW) {
      const uint gx = uint(bt_clamp(tile_x - kLensHalo + c, 0, w - 1));
      sh_y[r * kLensTileCols + c] = rec2020_y(bt_xyz(src[row + gx]));
    }
  }
  __syncthreads();
  const int x = tile_x + int(threadIdx.x);
  const int y = tile_y + int(threadIdx.y);
  if (x >= w || y >= h) return;

  constexpr float wf[5] = {0.2957f, 0.2248f, 0.0989f, 0.0252f, 0.0037f};
  constexpr float wc[8] = {0.1404f, 0.1320f, 0.1098f, 0.0807f, 0.0525f, 0.0302f, 0.0154f, 0.0069f};

  const float* row_y = &sh_y[int(threadIdx.y) * kLensTileCols + kLensHalo + int(threadIdx.x)];
  const float y0 = row_y[0];
  float yf = y0 * wf[0];
  float yc = y0 * wc[0];
  // WHY: the clamp of the direct reads is folded into the stage, so row_y[-k] and
  // WHY: row_y[k] are the same clamped samples; the accumulation order is unchanged.
  for (int k = 1; k <= 7; ++k) {
    const float ys = row_y[-k] + row_y[k];
    if (k <= 4) yf += ys * wf[k];
    yc += ys * wc[k];
  }
  // WHY: P33-2 — the horizontal pass only has to hand the vertical pass what it cannot
  // WHY: recompute cheaply: the fine and coarse row blurs (yf, yc). The centre luma y0
  // WHY: is rec2020_y of a src pixel the vertical pass already stages for the 5x5 range
  // WHY: window, so it is derived there instead of being shipped through DRAM. That
  // WHY: leaves two FP32 planes (8 B/px) inside the caller's W*H float4 scratch
  // WHY: (16 B/px): the pair writes 192 MB where P31-2 wrote 384 MB, with both launcher
  // WHY: ABIs frozen and the exact same bits.
  float* tmp = reinterpret_cast<float*>(tmp_luma);
  const uint idx = uint(y) * u.width + uint(x);
  const uint plane = uint(w) * uint(h);
  tmp[idx] = yf;
  tmp[plane + idx] = yc;
}

extern "C" __global__ void lens_radial_sharpen_v_f4(const float4* src, const float4* tmp_luma, float4* dst,
                                                    LensSharpUniforms u) {
  const uint2 gid = uint2(blockIdx.x * blockDim.x + threadIdx.x, blockIdx.y * blockDim.y + threadIdx.y);
  // HW: the vertical luma taps read 15 rows and the clamp window 5x5 samples of
  // HW: tmp_luma: 40 float4 loads per output pixel. A tile stages its kLensVTileRows x
  // HW: kLensVTileCols neighbourhood once in LDS as three float planes, so each tap
  // HW: reads 4 B instead of 16 B and the tmp_luma row is fetched once per tile.
  // WHY: P33-2 — the centre luma plane is staged from src (just the 5x5 range window's
  // WHY: reach) instead of being read back from the horizontal pass.
  __shared__ float sh_y0[kLensVY0Rows * kLensVY0Cols];
  __shared__ float sh_yf[kLensVTileRows * kLensVTileCols];
  __shared__ float sh_yc[kLensVTileRows * kLensVTileCols];
  if (int(blockDim.x) != kLensVBlkX || int(blockDim.y) != kLensVBlkY) return;
  const int h = int(u.height);
  const int w = int(u.width);
  const int tile_x = int(blockIdx.x) * kLensVBlkX;
  const int tile_y = int(blockIdx.y) * kLensVBlkY;
  // WHY: P33-2 — the horizontal pass hands over only two tightly packed FP32 planes
  // WHY: (yf, yc), 8 B/px of the 16 B/px float4 scratch the caller owns, and walks
  // WHY: (row, col) directly so no thread divides by the non-power-of-two tile width.
  // WHY: The centre luma y0 the transfer and the 5x5 range window need is rec2020_y of
  // WHY: the src pixel in that window, so it is staged from src instead: the same
  // WHY: expression on the same clamped samples, one plane less across DRAM.
  const float* tmp = reinterpret_cast<const float*>(tmp_luma);
  const uint plane = uint(w) * uint(h);
  const int tx0 = int(threadIdx.x);
  const int ty0 = int(threadIdx.y);
  for (int r = ty0; r < kLensVTileRows; r += kLensVBlkY) {
    const uint gy = uint(bt_clamp(tile_y - kLensHalo + r, 0, h - 1));
    const uint row = gy * u.width;
    for (int c = tx0; c < kLensVTileCols; c += kLensVBlkX) {
      const uint gx = uint(bt_clamp(tile_x - kLensVWin + c, 0, w - 1));
      const int i = r * kLensVTileCols + c;
      const uint idx = row + gx;
      sh_yf[i] = tmp[idx];
      sh_yc[i] = tmp[plane + idx];
    }
  }
  for (int r = ty0; r < kLensVY0Rows; r += kLensVBlkY) {
    const uint gy = uint(bt_clamp(tile_y - kLensVWin + r, 0, h - 1));
    const uint row = gy * u.width;
    for (int c = tx0; c < kLensVY0Cols; c += kLensVBlkX) {
      const uint gx = uint(bt_clamp(tile_x - kLensVWin + c, 0, w - 1));
      sh_y0[r * kLensVY0Cols + c] = rec2020_y(bt_xyz(src[row + gx]));
    }
  }
  __syncthreads();
  if (gid.x >= u.width || gid.y >= u.height) return;
  const int x = int(gid.x);
  const int y = int(gid.y);
  const uint idx = gid.y * u.width + gid.x;

  constexpr float wf[5] = {0.2957f, 0.2248f, 0.0989f, 0.0252f, 0.0037f};
  constexpr float wc[8] = {0.1404f, 0.1320f, 0.1098f, 0.0807f, 0.0525f, 0.0302f, 0.0154f, 0.0069f};

  // WHY: the stage folds both bt_clamp bounds of the direct reads (rows to the frame,
  // WHY: columns to the 5x5 window span), so ci holds the centre sample and the taps
  // WHY: walk the identical samples in the identical order.
  const int ci = (int(threadIdx.y) + kLensHalo) * kLensVTileCols + int(threadIdx.x) + kLensVWin;
  const int c0i = (int(threadIdx.y) + kLensVWin) * kLensVY0Cols + int(threadIdx.x) + kLensVWin;
  const float y_orig = sh_y0[c0i];
  float yf = sh_yf[ci] * wf[0];
  float yc = sh_yc[ci] * wc[0];
  for (int k = 1; k <= 7; ++k) {
    const int ofs = k * kLensVTileCols;
    if (k <= 4) yf += (sh_yf[ci - ofs] + sh_yf[ci + ofs]) * wf[k];
    yc += (sh_yc[ci - ofs] + sh_yc[ci + ofs]) * wc[k];
  }

  float y_min5 = y_orig;
  float y_max5 = y_orig;
  for (int dy = -2; dy <= 2; ++dy) {
    const int rowc = c0i + dy * kLensVY0Cols;
    for (int dx = -2; dx <= 2; ++dx) {
      const float yv = sh_y0[rowc + dx];
      y_min5 = bt_min(y_min5, yv);
      y_max5 = bt_max(y_max5, yv);
    }
  }

  const float d_fine = y_orig - yf;
  const float d_coarse = yf - yc;
  const float detail = 0.55f * d_fine + 0.45f * d_coarse;

  const float noise_floor = 0.0055f + 0.014f * sqrt(bt_max(y_orig, 0.0f));
  const float edge_energy = bt_abs(d_fine) + 0.90f * bt_abs(d_coarse);
  const float core_w = bt_smoothstep(noise_floor, noise_floor * 2.6f, edge_energy);

  const float2 uv = (bt_f2_from_u2(gid) + 0.5f) / float2(float(u.width), float(u.height));
  const float2 p = uv * 2.0f - 1.0f;
  const float r2 = bt_dot2(p, p);
  const float radial_gain = u.strength * (0.20f + 2.15f * bt_smoothstep(0.06f, 1.45f, r2));

  float y_sharp = y_orig + detail * radial_gain * core_w;
  const float span5 = bt_max(y_max5 - y_min5, 1e-4f);
  const float overshoot = 0.0015f * span5;
  y_sharp = bt_clamp(y_sharp, bt_max(0.0f, y_min5 - overshoot), y_max5 + overshoot);

  const float3 rgb = bt_max(bt_xyz(src[idx]), 0.0f);
  const float scale = (y_orig > 1e-5f) ? (y_sharp / y_orig) : 1.0f;
  dst[idx] = bt_f4(bt_max(rgb * scale, 0.0f), 1.0f);
}

// =============================================================================
// 4. HAZEREMOVAL (Dark-Channel Dehaze, FP32)
// =============================================================================
extern "C" __global__ void hazeremoval_f4(const float4* src, float4* dst, HazeUniforms u) {
  const uint2 gid = uint2(blockIdx.x * blockDim.x + threadIdx.x, blockIdx.y * blockDim.y + threadIdx.y);
  if (gid.x >= u.width || gid.y >= u.height) return;
  const int W = int(u.width), H = int(u.height);
  const float3 air = bt_xyz(u.airlight);
  float dark = 1e9f;
  for (int dy = -3; dy <= 3; dy += 2) {
    const int ny = bt_clamp(int(gid.y) + dy, 0, H - 1);
    for (int dx = -3; dx <= 3; dx += 2) {
      const int nx = bt_clamp(int(gid.x) + dx, 0, W - 1);
      const float3 p = bt_max(bt_xyz(src[uint(ny) * u.width + uint(nx)]), 0.0f) / bt_max(air, 1e-3f);
      dark = bt_min(dark, bt_min(p.x, bt_min(p.y, p.z)));
    }
  }
  const float t = bt_clamp(1.0f - u.strength * bt_clamp(dark, 0.0f, 1.0f), bt_max(u.distance, 0.12f), 1.0f);
  const float3 c = bt_xyz(src[gid.y * u.width + gid.x]);
  const float3 out = (c - air * (1.0f - t)) / t;
  dst[gid.y * u.width + gid.x] = bt_f4(bt_max(out, 0.0f), 1.0f);
}

// =============================================================================
// 5. LUT3D (.cube 3D LUT Lookup, FP32, flat buffer + clamp-to-edge trilinear)
// =============================================================================
extern "C" __global__ void lut3d_apply_f4(const float4* src, float4* dst, const float* mask_buf,
                                          const float4* lut, uint lut_dim, Lut3DUniforms u) {
  const uint2 gid = uint2(blockIdx.x * blockDim.x + threadIdx.x, blockIdx.y * blockDim.y + threadIdx.y);
  if (gid.x >= u.width || gid.y >= u.height) return;
  const uint idx = gid.y * u.width + gid.x;
  const float3 orig = bt_xyz(src[idx]);
  const float3 in_c = (u.colorspace == 2u) ? bt_clamp(orig, 0.0f, 1.0f) : lin_rec2020_to_srgb_oetf(orig);
  const float3 span = bt_max(bt_xyz(u.dom_max) - bt_xyz(u.dom_min), 1e-5f);
  const float3 uvw = bt_clamp((in_c - bt_xyz(u.dom_min)) / span, 0.0f, 1.0f);
  const float3 mapped = bt_trilerp_clamp4(lut, lut_dim, uvw);
  const float3 out_lin = (u.colorspace == 2u) ? mapped : srgb_oetf_to_lin_rec2020(mapped);
  const float w = u.has_mask ? mask_buf[idx] : u.opacity;
  dst[idx] = bt_f4(bt_mix(orig, out_lin, w), 1.0f);
}

// =============================================================================
// 5b. TMU 3D LUT SAMPLING (hardware trilinear filtering, RDNA3 texture unit)
//
// A .cube / ICC table is laid out R fastest, which is exactly the x/y/z order of a
// 3D array, so a hipArray<float4> of dim x dim x dim sampled with hipFilterModeLinear
// and hipAddressModeClamp evaluates the SAME function as bt_trilerp_clamp4_rgba:
// normalized coordinates put texel centres at (i + 0.5) / dim and clamp at the edge.
// The eight taps and seven FMAs per pixel leave the ALU for the TMU, which is what
// Metal's texture3d<float, access::sample> uses on the same .cube data.
// =============================================================================
static __device__ __forceinline__ float3 lut3d_tmu_sample(hipTextureObject_t tex, float3 uvw) {
  return bt_xyz(tex3D<float4>(tex, uvw.x, uvw.y, uvw.z));
}

static __global__ void lut3d_apply_tmu_f4(const float4* src, float4* dst, const float* mask_buf,
                                          hipTextureObject_t lut_tex, Lut3DUniforms u) {
  const uint2 gid = uint2(blockIdx.x * blockDim.x + threadIdx.x, blockIdx.y * blockDim.y + threadIdx.y);
  if (gid.x >= u.width || gid.y >= u.height) return;
  const uint idx = gid.y * u.width + gid.x;
  const float3 orig = bt_xyz(src[idx]);
  const float3 in_c = (u.colorspace == 2u) ? bt_clamp(orig, 0.0f, 1.0f) : lin_rec2020_to_srgb_oetf(orig);
  const float3 span = bt_max(bt_xyz(u.dom_max) - bt_xyz(u.dom_min), 1e-5f);
  const float3 uvw = bt_clamp((in_c - bt_xyz(u.dom_min)) / span, 0.0f, 1.0f);
  const float3 mapped = lut3d_tmu_sample(lut_tex, uvw);
  const float3 out_lin = (u.colorspace == 2u) ? mapped : srgb_oetf_to_lin_rec2020(mapped);
  const float w = u.has_mask ? mask_buf[idx] : u.opacity;
  dst[idx] = bt_f4(bt_mix(orig, out_lin, w), 1.0f);
}

// =============================================================================
// 6. CONTRASTNTEXTURE / BILAT / SHARPEN / HIGHPASS / LOWPASS / SOFTEN (FP32)
// =============================================================================
extern "C" __global__ void local_contrast_f4(const float4* src, float4* dst, LocalContrastUniforms u) {
  const uint2 gid = uint2(blockIdx.x * blockDim.x + threadIdx.x, blockIdx.y * blockDim.y + threadIdx.y);
  if (gid.x >= u.width || gid.y >= u.height) return;
  const int W = int(u.width), H = int(u.height);
  const uint idx = gid.y * u.width + gid.x;
  const float3 c = bt_xyz(src[idx]);
  const int rad = bt_clamp(int(u.radius), 1, 6);
  const float inv_r2 = 1.0f / bt_max(float(rad * rad) * 0.5f, 1.0f);
  const float inv_col = 1.0f / bt_max(u.f3, 0.01f);

  float3 acc_fine = bt_splat3(0.0f), acc_coarse = bt_splat3(0.0f);
  float wf = 0.0f, wc = 0.0f;
  for (int dy = -2; dy <= 2; ++dy) {
    for (int dx = -2; dx <= 2; ++dx) {
      const int nxf = bt_clamp(int(gid.x) + dx, 0, W - 1);
      const int nyf = bt_clamp(int(gid.y) + dy, 0, H - 1);
      const float3 pf = bt_xyz(src[uint(nyf) * u.width + uint(nxf)]);
      const float d2f = bt_dot(pf - c, pf - c);
      const float w1 = exp(-float(dx * dx + dy * dy) * 0.3f - d2f * inv_col);
      acc_fine += pf * w1; wf += w1;

      const int nxc = bt_clamp(int(gid.x) + dx * rad, 0, W - 1);
      const int nyc = bt_clamp(int(gid.y) + dy * rad, 0, H - 1);
      const float3 pc = bt_xyz(src[uint(nyc) * u.width + uint(nxc)]);
      const float d2c = bt_dot(pc - c, pc - c);
      const float w2 = exp(-float(dx * dx + dy * dy) * inv_r2 - d2c * inv_col);
      acc_coarse += pc * w2; wc += w2;
    }
  }
  const float3 lp_fine = acc_fine / bt_max(wf, 1e-6f);
  const float3 lp_coarse = acc_coarse / bt_max(wc, 1e-6f);
  const float3 det_fine = c - lp_fine;
  const float3 det_coarse = lp_fine - lp_coarse;

  float3 out = c;
  if (u.mode == 0u) {
    out = lp_coarse + det_coarse * u.f0 + det_fine * u.f2;
  } else if (u.mode == 1u) {
    const float sig_s = bt_clamp(u.f3, 0.25f, 12.0f);
    const float sig_r = bt_clamp(u.f2, 0.01f, 4.0f);
    const int rs = bt_clamp(int(ceil(2.0f * sig_s)), 1, 12);
    const float inv2ss = 1.0f / (2.0f * sig_s * sig_s);
    const float inv2sr = 1.0f / (2.0f * sig_r * sig_r);
    float3 bacc = bt_splat3(0.0f);
    float bw = 0.0f;
    for (int dy = -rs; dy <= rs; ++dy) {
      const int ny = bt_clamp(int(gid.y) + dy, 0, H - 1);
      for (int dx = -rs; dx <= rs; ++dx) {
        const int nx = bt_clamp(int(gid.x) + dx, 0, W - 1);
        const float3 p = bt_xyz(src[uint(ny) * u.width + uint(nx)]);
        const float3 d = p - c;
        const float ws = exp(-float(dx * dx + dy * dy) * inv2ss);
        const float wr = exp(-bt_dot(d, d) * inv2sr);
        const float w = ws * wr + 1e-8f;
        bacc += p * w; bw += w;
      }
    }
    const float3 base = bacc / bt_max(bw, 1e-6f);
    if (u.radius >= 2u) {
      out = bt_clamp(c + (c - base) * u.f0, 0.0f, 4.0f);
    } else {
      const float fulcrum = bt_clamp(u.f1, 0.0f, 1.0f);
      const float lum = bt_dot(bt_clamp(c, 0.0f, 1.0f), float3(0.2126f, 0.7152f, 0.0722f));
      const float lo = fulcrum * 0.5f;
      const float hi = bt_max(lo + 0.05f, fulcrum * 2.0f);
      const float gate = bt_smoothstep(lo, hi, lum);
      const float gain = 1.0f + u.f0 * bt_mix(1.0f - fulcrum, 1.0f + fulcrum, gate);
      out = bt_clamp(base + (c - base) * gain, 0.0f, 4.0f);
    }
  } else if (u.mode == 2u) {
    const float mag = bt_length(det_fine);
    const float gate = bt_smoothstep(u.f1 * 0.02f, u.f1 * 0.04f + 1e-4f, mag);
    out = c + det_fine * (u.f0 * gate);
  } else if (u.mode == 3u) {
    out = bt_splat3(0.5f) + det_coarse * u.f0;
  } else if (u.mode == 4u) {
    out = (lp_coarse - bt_splat3(0.18f)) * u.f0 + bt_splat3(0.18f) + bt_splat3(u.f1);
  } else {
    out = bt_mix(c, lp_coarse, bt_clamp(u.f0, 0.0f, 1.0f));
  }
  dst[idx] = bt_f4(bt_max(out, 0.0f), 1.0f);
}

/// Range-guided separable bilateral finish (detail / midtone fulcrum transfer).
static __device__ inline float4 bilat_finish_px(float3 c, float3 bacc, float bw, LocalContrastUniforms u) {
  const float3 base = bacc / bt_max(bw, 1e-6f);
  float3 out;
  if (u.radius >= 2u) {
    out = bt_clamp(c + (c - base) * u.f0, 0.0f, 4.0f);
  } else {
    const float fulcrum = bt_clamp(u.f1, 0.0f, 1.0f);
    const float lum = bt_dot(bt_clamp(c, 0.0f, 1.0f), float3(0.2126f, 0.7152f, 0.0722f));
    const float lo = fulcrum * 0.5f;
    const float hi = bt_max(lo + 0.05f, fulcrum * 2.0f);
    const float gate = bt_smoothstep(lo, hi, lum);
    const float gain = 1.0f + u.f0 * bt_mix(1.0f - fulcrum, 1.0f + fulcrum, gate);
    out = bt_clamp(base + (c - base) * gain, 0.0f, 4.0f);
  }
  return bt_f4(bt_max(out, 0.0f), 1.0f);
}

/// Row-filter pair: the gated row mean of pixels cx and cx+1 at virtual row vrow.
/// Both pixels share every loaded tap, and the tap order, spatial/range exponents
/// and clamp bounds match u.mode 1 one for one.
struct BilatRowPair {
  float4 lo;
  float4 hi;
  float3 c0;
  float3 c1;
};

static __device__ inline BilatRowPair bilat_row_pair(const float4* src, uint width, int W, int H,
                                          int vrow, int cx, int rs, float inv2ss_l2,
                                          float inv2sr_l2) {
  const int ry = bt_clamp(vrow, 0, H - 1);
  const uint rrow = uint(ry) * width;
  const int cx1 = bt_min(cx + 1, W - 1);
  const float3 c0 = bt_xyz(src[rrow + uint(cx)]);
  const float3 c1 = bt_xyz(src[rrow + uint(cx1)]);
  float3 a0 = bt_splat3(0.0f), a1 = bt_splat3(0.0f);
  float w0 = 0.0f, w1 = 0.0f;
  if (cx >= rs && cx + rs + 1 < W) {
    const float rs2 = float(rs * rs) * inv2ss_l2;
    const float4* rp = src + rrow + uint(cx - rs);
    {
      const float3 p = bt_xyz(rp[0]);
      const float3 d = p - c0;
      const float k = exp2(-rs2 - bt_dot(d, d) * inv2sr_l2);
      a0 += p * k; w0 += k;
    }
    rp += 1u;
    for (int sx = -rs + 1; sx <= rs + 1; ++sx, rp += 1u) {
      const float3 p = bt_xyz(rp[0]);
      const float ndx1 = -float((sx - 1) * (sx - 1)) * inv2ss_l2;
      const float3 d1 = p - c1;
      const float k1 = exp2(ndx1 - bt_dot(d1, d1) * inv2sr_l2);
      a1 += p * k1; w1 += k1;
      if (sx <= rs) {
        const float ndx0 = -float(sx * sx) * inv2ss_l2;
        const float3 d0 = p - c0;
        const float k0 = exp2(ndx0 - bt_dot(d0, d0) * inv2sr_l2);
        a0 += p * k0; w0 += k0;
      }
    }
  } else {
    for (int dx = -rs; dx <= rs + 1; ++dx) {
      const float3 p = bt_xyz(src[rrow + uint(bt_clamp(cx + dx, 0, W - 1))]);
      if (dx <= rs) {
        const float3 d0 = p - c0;
        const float k0 = exp2(-float(dx * dx) * inv2ss_l2 - bt_dot(d0, d0) * inv2sr_l2);
        a0 += p * k0; w0 += k0;
      }
      if (dx >= -rs + 1) {
        const float3 d1 = p - c1;
        const float k1 = exp2(-float((dx - 1) * (dx - 1)) * inv2ss_l2 - bt_dot(d1, d1) * inv2sr_l2);
        a1 += p * k1; w1 += k1;
      }
    }
  }
  BilatRowPair out;
  out.lo = bt_f4(a0 / bt_max(w0, 1e-6f), 1.0f);
  out.hi = bt_f4(a1 / bt_max(w1, 1e-6f), 1.0f);
  out.c0 = c0;
  out.c1 = c1;
  return out;
}

// WHY: the tile ring is six FP32 planes of kBilatTileRows x kBilatTileW: planes 0..2
// WHY: hold the row-filter ratio (m) the column pass accumulates, planes 3..5 the raw
// WHY: src pixel (v) its range gate differences against the centre.
static __device__ inline float3 bilat_ring_m(const float* dyn, int R, int i) {
  return float3(dyn[i], dyn[R + i], dyn[2 * R + i]);
}

static __device__ inline float3 bilat_ring_v(const float* dyn, int R, int i) {
  return float3(dyn[3 * R + i], dyn[4 * R + i], dyn[5 * R + i]);
}

static __device__ inline void bilat_ring_put(float* dyn, int R, int i, float4 m, float3 v) {
  dyn[i] = m.x;
  dyn[R + i] = m.y;
  dyn[2 * R + i] = m.z;
  dyn[3 * R + i] = v.x;
  dyn[4 * R + i] = v.y;
  dyn[5 * R + i] = v.z;
}

// HW: the fused bilat tile (pass selector above 2) keeps kBilatTileRows x kBilatTileW
// HW: row-ratio pairs in LDS, so the launcher must reserve exactly that ring as its
// HW: dynamic shared memory; the numbers live here so host and kernel cannot drift.
constexpr int kBilatTileW = 32;
constexpr int kBilatTileH = 32;
constexpr int kBilatTileRows = kBilatTileH + 24;
// WHY: P33-2 — the ring carries two pixel rows per slot: the row-filter ratio the
// WHY: column pass accumulates (m.rgb) and the raw src pixel its range gate reads
// WHY: (v.rgb). Both are three FP32 channels, so the ring is six float planes; the
// WHY: float4 quad it replaced spent its fourth channel on a constant 1.0 while the
// WHY: column pass re-read src from cache 26 rows per output pair.
constexpr int kBilatRingPlane = kBilatTileRows * kBilatTileW;
constexpr int kBilatRingBytes = 6 * kBilatRingPlane * int(sizeof(float));

// Range-guided separable bilateral (two 25-tap passes instead of 625 gated taps).
// WHY: the exact 2D joint bilateral needs one exp2 + one dot per tap, 625 gated
// WHY: taps per output pixel, and measured 67% of a 24 MP render. The 2D range
// WHY: gate does not factor across the two image axes, so the filter is split:
// WHY:   pass 1 (u.mode == 1) filters each row against its own centre pixel and
// WHY:          stores the gated row ratio;
// WHY:   pass 2 (u.mode == 2) filters those row ratios down each column, gated
// WHY:          by the raw column pixel, then applies the unchanged transfer.
// WHY: What survives is the second-order within-row deviation times the column
// WHY: colour step; the spatial Gaussian, range sigma and detail/fulcrum finish
// WHY: stay identical to the brute-force pass. Pass selection rides in u.mode
// WHY: because LocalContrastUniforms is ABI-locked at 32 bytes and bilat never
// WHY: used that slot; src/metal/modern_iops_fp32.metal mirrors every constant.
// WHY: both passes tile a 1x2 pixel pair per thread (columns on the row pass,
// WHY: rows on the column pass) so one loaded tap feeds two output pixels.
extern "C" __global__ void bilat_l1_1x2_f4(const float4* src, const float4* mid, float4* dst,
                                           LocalContrastUniforms u) {
  const uint2 gid = uint2(blockIdx.x * blockDim.x + threadIdx.x, blockIdx.y * blockDim.y + threadIdx.y);
  const uint gx = gid.x;
  const int W = int(u.width), H = int(u.height);
  const float sig_s = bt_clamp(u.f3, 0.25f, 12.0f), sig_r = bt_clamp(u.f2, 0.01f, 4.0f);
  const int rs = bt_clamp(int(ceil(2.0f * sig_s)), 1, 12);
  constexpr float kLog2E = 1.4426950408889634f;
  const float inv2ss_l2 = kLog2E / (2.0f * sig_s * sig_s);
  const float inv2sr_l2 = kLog2E / (2.0f * sig_r * sig_r);
  constexpr int kTileW = kBilatTileW;
  constexpr int kTileH = kBilatTileH;
  constexpr int kTileRows = kBilatTileRows;
  constexpr int kPlane = kBilatRingPlane;
  extern __shared__ float m_dyn[];
  if (u.mode <= 1u) {
    const uint gy = gid.y;
    const uint gx0 = gx * 2u;
    if (gx0 >= u.width || gy >= u.height) return;
    const uint gx1 = bt_min(gx0 + 1u, u.width - 1u);
    const uint row = gy * u.width;
    const float3 c0 = bt_xyz(src[row + gx0]);
    const float3 c1 = bt_xyz(src[row + gx1]);
    float3 a0 = bt_splat3(0.0f), a1 = bt_splat3(0.0f);
    float w0 = 0.0f, w1 = 0.0f;
    if (int(gx0) >= rs && int(gx0) + rs + 1 < W) {
      const float rs2 = float(rs * rs) * inv2ss_l2;
      const float4* rp = src + row + (gx0 - uint(rs));
      {
        const float3 p = bt_xyz(rp[0]);
        const float3 d = p - c0;
        const float k = exp2(-rs2 - bt_dot(d, d) * inv2sr_l2);
        a0 += p * k; w0 += k;
      }
      rp += 1u;
      for (int sx = -rs + 1; sx <= rs + 1; ++sx, rp += 1u) {
        const float3 p = bt_xyz(rp[0]);
        const float ndx1 = -float((sx - 1) * (sx - 1)) * inv2ss_l2;
        const float3 d1 = p - c1;
        const float k1 = exp2(ndx1 - bt_dot(d1, d1) * inv2sr_l2);
        a1 += p * k1; w1 += k1;
        if (sx <= rs) {
          const float ndx0 = -float(sx * sx) * inv2ss_l2;
          const float3 d0 = p - c0;
          const float k0 = exp2(ndx0 - bt_dot(d0, d0) * inv2sr_l2);
          a0 += p * k0; w0 += k0;
        }
      }
    } else {
      for (int dx = -rs; dx <= rs + 1; ++dx) {
        const float3 p = bt_xyz(src[row + uint(bt_clamp(int(gx0) + dx, 0, W - 1))]);
        if (dx <= rs) {
          const float3 d0 = p - c0;
          const float k0 = exp2(-float(dx * dx) * inv2ss_l2 - bt_dot(d0, d0) * inv2sr_l2);
          a0 += p * k0; w0 += k0;
        }
        if (dx >= -rs + 1) {
          const float3 d1 = p - c1;
          const float k1 = exp2(-float((dx - 1) * (dx - 1)) * inv2ss_l2 - bt_dot(d1, d1) * inv2sr_l2);
          a1 += p * k1; w1 += k1;
        }
      }
    }
    dst[row + gx0] = bt_f4(a0 / bt_max(w0, 1e-6f), 1.0f);
    if (gx0 + 1u < u.width) dst[row + gx1] = bt_f4(a1 / bt_max(w1, 1e-6f), 1.0f);
    return;
  }
  if (u.mode > 2u) {
    // WHY: P29-C — the two-pass path staged a full-resolution float4 row plane
    // WHY: (387.8 MB at 24.24 MP) and read src twice, so DRAM traffic was five
    // WHY: planes (1.94 GB, 23.83 ms). This tile keeps the row-filter rows of its
    // WHY: columns in a 56-row threadgroup ring (kTileH + 2rs), so src is read once and dst
    // WHY: written once. Every tap order, spatial/range exponent, clamp bound and
    // WHY: bilat_finish_px is unchanged, so the result matches the two-pass path
    // WHY: tap for tap.
    // HW: 32x16 threads hold one 32x32 chunk; a block walks as many chunks as its
    // HW: row slice needs and refills only the kTileH rows that scrolled out of
    // HW: the ring. The slice comes from the grid's y extent, so no host/kernel
    // HW: chunk count can drift, and a wrong threadgroup shape bails out.
    if (int(blockDim.x) != kTileW || int(blockDim.y) != kTileH / 2) return;
    const int tx = int(threadIdx.x);
    const int ty = int(threadIdx.y);
    const int x0 = int(blockIdx.x) * kTileW;
    const int nblocks = int(gridDim.y);
    const int chunks = bt_max(1, (H + nblocks * kTileH - 1) / (nblocks * kTileH));
    const int block_y = int(blockIdx.y) * kTileH * chunks;
    const int ti = int(threadIdx.y) * kTileW + int(threadIdx.x);
    const int pairs = kTileW / 2;
    const int stride = kTileW * kTileH / 2;
    if (block_y < H) {
      for (int t = int(ti); t < (kTileH + 2 * rs) * pairs; t += stride) {
        const int row_local = t / pairs;
        const int cpair = t - row_local * pairs;
        const int vrow = block_y - rs + row_local;
        const int cx = x0 + 2 * cpair;
        if (cx < W) {
          const BilatRowPair pr = bilat_row_pair(src, u.width, W, H, vrow, cx, rs, inv2ss_l2, inv2sr_l2);
          const int slot = (vrow + kTileRows) % kTileRows;
          bilat_ring_put(m_dyn, kPlane, slot * kTileW + 2 * cpair, pr.lo, pr.c0);
          if (cx + 1 < W) bilat_ring_put(m_dyn, kPlane, slot * kTileW + 2 * cpair + 1, pr.hi, pr.c1);
        }
      }
      for (int chunk = 0; chunk < chunks; ++chunk) {
        const int chunk_y = block_y + chunk * kTileH;
        if (chunk > 0 && chunk_y < H) {
          const int row_local = int(ti) / pairs;
          const int cpair = int(ti) - row_local * pairs;
          const int vrow = chunk_y + rs + row_local;
          const int cx = x0 + 2 * cpair;
          if (cx < W) {
            const BilatRowPair pr = bilat_row_pair(src, u.width, W, H, vrow, cx, rs, inv2ss_l2, inv2sr_l2);
            const int slot = (vrow + kTileRows) % kTileRows;
            bilat_ring_put(m_dyn, kPlane, slot * kTileW + 2 * cpair, pr.lo, pr.c0);
            if (cx + 1 < W) bilat_ring_put(m_dyn, kPlane, slot * kTileW + 2 * cpair + 1, pr.hi, pr.c1);
          }
        }
        __syncthreads();
        if (chunk_y < H) {
          const int col = x0 + tx;
          const int ya = chunk_y + 2 * ty;
          if (col < W && ya < H) {
            const uint orow = uint(ya) * u.width;
            // WHY: P33-2 — the ring now stages the raw src pixel of every row-filter
            // WHY: slot as well, so the column pass reads its 26 taps out of LDS instead
            // WHY: of re-reading src through L1/L2 (measured the dominant traffic of the
            // WHY: kernel: 26 float4 per output pair on top of the row-filter taps).
            const int slot_c = (ya + kTileRows) % kTileRows;
            const float3 c0 = bilat_ring_v(m_dyn, kPlane, slot_c * kTileW + tx);
            int slot_n = slot_c + 1;
            if (slot_n >= kTileRows) slot_n -= kTileRows;
            const float3 c1 = bilat_ring_v(m_dyn, kPlane, slot_n * kTileW + tx);
            float3 b0 = bt_splat3(0.0f), b1 = bt_splat3(0.0f);
            float w0 = 0.0f, w1 = 0.0f;
            int slot = (ya - rs + kTileRows) % kTileRows;
            if (ya >= rs && ya + rs + 1 < H) {
              const float rs2 = float(rs * rs) * inv2ss_l2;
              {
                const int ri = slot * kTileW + tx;
                const float3 m = bilat_ring_m(m_dyn, kPlane, ri);
                const float3 v = bilat_ring_v(m_dyn, kPlane, ri);
                const float3 d = v - c0;
                const float k = exp2(-rs2 - bt_dot(d, d) * inv2sr_l2);
                b0 += m * k; w0 += k;
              }
              slot += 1;
              if (slot >= kTileRows) slot -= kTileRows;
              for (int sy = -rs + 1; sy <= rs + 1; ++sy) {
                const int ri = slot * kTileW + tx;
                const float3 v = bilat_ring_v(m_dyn, kPlane, ri);
                const float3 m = bilat_ring_m(m_dyn, kPlane, ri);
                const float ndy1 = -float((sy - 1) * (sy - 1)) * inv2ss_l2;
                const float3 d1 = v - c1;
                const float k1 = exp2(ndy1 - bt_dot(d1, d1) * inv2sr_l2);
                b1 += m * k1; w1 += k1;
                if (sy <= rs) {
                  const float ndy0 = -float(sy * sy) * inv2ss_l2;
                  const float3 d0 = v - c0;
                  const float k0 = exp2(ndy0 - bt_dot(d0, d0) * inv2sr_l2);
                  b0 += m * k0; w0 += k0;
                }
                slot += 1;
                if (slot >= kTileRows) slot -= kTileRows;
              }
            } else {
              for (int dy = -rs; dy <= rs + 1; ++dy) {
                const int ri = slot * kTileW + tx;
                // WHY: the ring stages bt_clamp(vrow, 0, H - 1) rows, so a border tap
                // WHY: walks the same slot index the direct read clamped to.
                const float3 v = bilat_ring_v(m_dyn, kPlane, ri);
                if (dy <= rs) {
                  const float3 m = bilat_ring_m(m_dyn, kPlane, ri);
                  const float3 d0 = v - c0;
                  const float k0 = exp2(-float(dy * dy) * inv2ss_l2 - bt_dot(d0, d0) * inv2sr_l2);
                  b0 += m * k0; w0 += k0;
                }
                if (dy >= -rs + 1) {
                  const float3 m = bilat_ring_m(m_dyn, kPlane, ri);
                  const float3 d1 = v - c1;
                  const float k1 = exp2(-float((dy - 1) * (dy - 1)) * inv2ss_l2 - bt_dot(d1, d1) * inv2sr_l2);
                  b1 += m * k1; w1 += k1;
                }
                slot += 1;
                if (slot >= kTileRows) slot -= kTileRows;
              }
            }
            dst[orow + uint(col)] = bilat_finish_px(c0, b0, w0, u);
            if (ya + 1 < H) dst[uint(ya + 1) * u.width + uint(col)] = bilat_finish_px(c1, b1, w1, u);
          }
        }
        __syncthreads();
      }
    }
    return;
  }
  const uint gy0 = gid.y * 2u;
  if (gx >= u.width || gy0 >= u.height) return;
  const uint gy1 = bt_min(gy0 + 1u, u.height - 1u);
  const float3 c0 = bt_xyz(src[gy0 * u.width + gx]);
  const float3 c1 = bt_xyz(src[gy1 * u.width + gx]);
  float3 b0 = bt_splat3(0.0f), b1 = bt_splat3(0.0f);
  float w0 = 0.0f, w1 = 0.0f;
  const bool interior = (int(gy0) >= rs && int(gy0) + rs + 1 < H);
  if (interior) {
    const float rs2 = float(rs * rs) * inv2ss_l2;
    const float4* sp = src + uint(int(gy0) - rs) * u.width + gx;
    const float4* mp = mid + uint(int(gy0) - rs) * u.width + gx;
    {
      const float3 v = bt_xyz(sp[0]);
      const float3 m = bt_xyz(mp[0]);
      const float3 d = v - c0;
      const float k = exp2(-rs2 - bt_dot(d, d) * inv2sr_l2);
      b0 += m * k; w0 += k;
    }
    sp += u.width; mp += u.width;
    for (int sy = -rs + 1; sy <= rs + 1; ++sy, sp += u.width, mp += u.width) {
      const float3 v = bt_xyz(sp[0]);
      const float3 m = bt_xyz(mp[0]);
      const float ndy1 = -float((sy - 1) * (sy - 1)) * inv2ss_l2;
      const float3 d1 = v - c1;
      const float k1 = exp2(ndy1 - bt_dot(d1, d1) * inv2sr_l2);
      b1 += m * k1; w1 += k1;
      if (sy <= rs) {
        const float ndy0 = -float(sy * sy) * inv2ss_l2;
        const float3 d0 = v - c0;
        const float k0 = exp2(ndy0 - bt_dot(d0, d0) * inv2sr_l2);
        b0 += m * k0; w0 += k0;
      }
    }
  } else {
    for (int dy = -rs; dy <= rs + 1; ++dy) {
      const uint row = uint(bt_clamp(int(gy0) + dy, 0, H - 1)) * u.width + gx;
      const float3 v = bt_xyz(src[row]);
      const float3 m = bt_xyz(mid[row]);
      const bool r0 = (dy <= rs), r1 = (dy >= -rs + 1);
      if (r0) {
        const float3 d0 = v - c0;
        const float k0 = exp2(-float(dy * dy) * inv2ss_l2 - bt_dot(d0, d0) * inv2sr_l2);
        b0 += m * k0; w0 += k0;
      }
      if (r1) {
        const float3 d1 = v - c1;
        const float k1 = exp2(-float((dy - 1) * (dy - 1)) * inv2ss_l2 - bt_dot(d1, d1) * inv2sr_l2);
        b1 += m * k1; w1 += k1;
      }
    }
  }
  dst[gy0 * u.width + gx] = bilat_finish_px(c0, b0, w0, u);
  if (gy0 + 1u < u.height) dst[(gy0 + 1u) * u.width + gx] = bilat_finish_px(c1, b1, w1, u);
}

// =============================================================================
// 7. BLURS (Gaussian / Bokeh / Motion) & CENSORIZE (Pixelate + Blur)
// =============================================================================
extern "C" __global__ void blurs_censor_f4(const float4* src, float4* dst, const float* mask_buf,
                                           BlurCensorUniforms u) {
  const uint2 gid = uint2(blockIdx.x * blockDim.x + threadIdx.x, blockIdx.y * blockDim.y + threadIdx.y);
  if (gid.x >= u.width || gid.y >= u.height) return;
  const int W = int(u.width), H = int(u.height);
  const uint idx = gid.y * u.width + gid.x;
  const float3 orig = bt_xyz(src[idx]);
  float3 mod = orig;

  if (u.mode == 2u) {
    const uint bs = bt_max(uint(roundf(u.pixelate)), 2u);
    const uint bx = bt_min((gid.x / bs) * bs + bs / 2u, u.width - 1u);
    const uint by = bt_min((gid.y / bs) * bs + bs / 2u, u.height - 1u);
    mod = bt_xyz(src[by * u.width + bx]);
  } else if (u.mode == 1u) {
    const int rad = bt_clamp(int(u.radius), 1, 16);
    const float2 dir = float2(cos(u.angle_rad), sin(u.angle_rad));
    float3 acc = bt_splat3(0.0f);
    for (int k = -rad; k <= rad; ++k) {
      const int nx = bt_clamp(int(roundf(float(gid.x) + dir.x * float(k))), 0, W - 1);
      const int ny = bt_clamp(int(roundf(float(gid.y) + dir.y * float(k))), 0, H - 1);
      acc += bt_xyz(src[uint(ny) * u.width + uint(nx)]);
    }
    mod = acc / float(2 * rad + 1);
  } else {
    const int rad = bt_clamp(int(u.radius), 1, 8);
    const float inv2s2 = 0.5f / bt_max(float(rad * rad) * 0.35f, 0.5f);
    float3 acc = bt_splat3(0.0f);
    float ws = 0.0f;
    for (int dy = -rad; dy <= rad; ++dy) {
      const int ny = bt_clamp(int(gid.y) + dy, 0, H - 1);
      for (int dx = -rad; dx <= rad; ++dx) {
        const int nx = bt_clamp(int(gid.x) + dx, 0, W - 1);
        const float w = exp(-float(dx * dx + dy * dy) * inv2s2);
        acc += bt_xyz(src[uint(ny) * u.width + uint(nx)]) * w;
        ws += w;
      }
    }
    mod = acc / bt_max(ws, 1e-6f);
  }
  const float w = u.has_mask ? mask_buf[idx] : u.opacity;
  dst[idx] = bt_f4(bt_mix(orig, mod, w), 1.0f);
}

// =============================================================================
// 8. DETERMINISTIC FILM GRAIN & TPDF DITHER (bit-identical across runs)
// =============================================================================
extern "C" __global__ void grain_dither_f4(const float4* src, float4* dst, GrainDitherUniforms u) {
  const uint2 gid = uint2(blockIdx.x * blockDim.x + threadIdx.x, blockIdx.y * blockDim.y + threadIdx.y);
  if (gid.x >= u.width || gid.y >= u.height) return;
  const uint idx = gid.y * u.width + gid.x;
  const float3 rgb = pw_grain_dither(bt_xyz(src[idx]), gid, u.grain_en, u.dither_en,
                                     u.grain_strength, u.grain_scale,
                                     u.midtones_bias, u.dither_amp);
  dst[idx] = bt_f4(rgb, 1.0f);
}

// =============================================================================
// 9. BORDERS & ENLARGECANVAS (FP32 framing)
// =============================================================================
extern "C" __global__ void borders_enlarge_f4(const float4* src, float4* dst, BordersUniforms u) {
  const uint2 gid = uint2(blockIdx.x * blockDim.x + threadIdx.x, blockIdx.y * blockDim.y + threadIdx.y);
  if (gid.x >= u.dst_w || gid.y >= u.dst_h) return;
  const uint idx = gid.y * u.dst_w + gid.x;
  if (gid.x >= u.off_x && gid.x < u.off_x + u.src_w &&
      gid.y >= u.off_y && gid.y < u.off_y + u.src_h) {
    const uint sx = gid.x - u.off_x;
    const uint sy = gid.y - u.off_y;
    dst[idx] = src[sy * u.src_w + sx];
  } else {
    dst[idx] = bt_f4(bt_xyz(u.fill_color), 1.0f);
  }
}

// =============================================================================
// Thin extern "C" host launchers. Grid/block geometry mirrors the Metal
// dispatch sites one for one: 16x16 threadgroups over the pass extent, and the
// half-height 1x2 vertical tile grid for bilat_l1_1x2_f4.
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

extern "C" int bt_hip_launch_hotpixels_bayer_u16(
    const ushort* raw_in, ushort* raw_out, const HotPixelsUniforms* u, hipStream_t stream) {
  if (!u) return int(hipErrorInvalidValue);
  BT_HIP_EMPTY_EXTENT(u->raw_width, u->raw_height);
  hipLaunchKernelGGL(hotpixels_bayer_u16, bt_hip_grid(u->raw_width, u->raw_height),
                     bt_hip_blocks(), 0, stream, raw_in, raw_out, *u);
  return int(hipGetLastError());
}

extern "C" int bt_hip_launch_cacorrect_rgb_f4(
    const float4* src, float4* dst, const CaCorrectRgbUniforms* u, hipStream_t stream) {
  if (!u) return int(hipErrorInvalidValue);
  BT_HIP_EMPTY_EXTENT(u->width, u->height);
  hipLaunchKernelGGL(cacorrect_rgb_f4, bt_hip_grid(u->width, u->height), bt_hip_blocks(), 0, stream,
                     src, dst, *u);
  return int(hipGetLastError());
}

extern "C" int bt_hip_launch_ashift_lens_warp_f4(
    const float4* src, float4* dst, const AShiftLensUniforms* u, hipStream_t stream) {
  if (!u) return int(hipErrorInvalidValue);
  BT_HIP_EMPTY_EXTENT(u->dst_w, u->dst_h);
  hipLaunchKernelGGL(ashift_lens_warp_f4, bt_hip_grid(u->dst_w, u->dst_h), bt_hip_blocks(), 0, stream,
                     src, dst, *u);
  return int(hipGetLastError());
}

extern "C" int bt_hip_launch_lens_radial_blur_h_f4(
    const float4* src, float4* tmp_luma, const LensSharpUniforms* u, hipStream_t stream) {
  if (!u) return int(hipErrorInvalidValue);
  BT_HIP_EMPTY_EXTENT(u->width, u->height);
  hipLaunchKernelGGL(lens_radial_blur_h_f4, bt_hip_grid(u->width, u->height, kLensTileW, kLensTileH),
                     bt_hip_blocks(kLensTileW, kLensTileH), 0, stream, src, tmp_luma, *u);
  return int(hipGetLastError());
}

extern "C" int bt_hip_launch_lens_radial_sharpen_v_f4(
    const float4* src, const float4* tmp_luma, float4* dst, const LensSharpUniforms* u,
    hipStream_t stream) {
  if (!u) return int(hipErrorInvalidValue);
  BT_HIP_EMPTY_EXTENT(u->width, u->height);
  hipLaunchKernelGGL(lens_radial_sharpen_v_f4, bt_hip_grid(u->width, u->height, kLensVBlkX, kLensVBlkY),
                     bt_hip_blocks(kLensVBlkX, kLensVBlkY), 0, stream, src, tmp_luma, dst, *u);
  return int(hipGetLastError());
}

extern "C" int bt_hip_launch_hazeremoval_f4(
    const float4* src, float4* dst, const HazeUniforms* u, hipStream_t stream) {
  if (!u) return int(hipErrorInvalidValue);
  BT_HIP_EMPTY_EXTENT(u->width, u->height);
  hipLaunchKernelGGL(hazeremoval_f4, bt_hip_grid(u->width, u->height), bt_hip_blocks(), 0, stream,
                     src, dst, *u);
  return int(hipGetLastError());
}

namespace {
// P30-3 — the TMU table cache is keyed per STREAM, like the bilat mid plane below:
// HipEngine owns one non-blocking stream per engine and `batch --parallel N` calls this
// launcher from N host threads at once, so one process-global cache would let a lane
// destroy the texture object another lane is about to sample. Nodes are never moved or
// freed (intrusive heap list under an atomic spin lock, no std containers because this TU
// may only include pointwise_math.hip.h), so a slot handed out under the table lock stays
// valid after it is dropped and there is no fixed stream cap.
struct Lut3dTmuSlot {
  hipStream_t stream = nullptr;
  hipArray_t array = nullptr;
  hipTextureObject_t tex = nullptr;
  uint32_t dim = 0u;
  uint32_t epoch = 0u;
  int lock = 0;
  Lut3dTmuSlot* next = nullptr;
};

Lut3dTmuSlot* g_lut3d_tmu_head = nullptr;
int g_lut3d_tmu_table_lock = 0;
int g_lut3d_tmu_seq_lock = 0;
uint32_t g_lut3d_tmu_seq = 1u;

void tmu_spin(int* lock) {
  while (__atomic_exchange_n(lock, 1, __ATOMIC_ACQUIRE) != 0) {
    while (__atomic_load_n(lock, __ATOMIC_RELAXED) != 0) {}
  }
}

void tmu_spin_release(int* lock) { __atomic_store_n(lock, 0, __ATOMIC_RELEASE); }

uint32_t lut3d_tmu_seq() { return __atomic_load_n(&g_lut3d_tmu_seq, __ATOMIC_ACQUIRE); }

// SAFETY: nodes are never moved or freed, so the pointer returned under the table lock
// SAFETY: stays valid after it is dropped, every distinct stream gets its own table, and
// SAFETY: no destructor runs after the HIP runtime is torn down at process exit.
Lut3dTmuSlot* lut3d_tmu_slot(hipStream_t stream) {
  tmu_spin(&g_lut3d_tmu_table_lock);
  Lut3dTmuSlot* found = g_lut3d_tmu_head;
  while (found && found->stream != stream) found = found->next;
  if (!found) {
    found = new Lut3dTmuSlot();
    found->stream = stream;
    found->next = g_lut3d_tmu_head;
    g_lut3d_tmu_head = found;
  }
  tmu_spin_release(&g_lut3d_tmu_table_lock);
  return found;
}

void lut3d_tmu_release(Lut3dTmuSlot& slot) {
  if (slot.tex) {
    (void)hipDestroyTextureObject(slot.tex);
    slot.tex = nullptr;
  }
  if (slot.array) {
    (void)hipFreeArray(slot.array);
    slot.array = nullptr;
  }
  slot.dim = 0u;
  slot.epoch = 0u;
}

// SAFETY: rebuilding frees the array and texture object a previously launched lut3d pass on
// SAFETY: THIS stream may still be sampling, so that stream is drained first; the caller
// SAFETY: holds the slot lock, so no other launch on this stream can be queued while the
// SAFETY: pair is replaced. A rebuild happens only when the table really changed (once per
// SAFETY: .cube), never per frame.
// SAFETY: the table copy is hipMemcpy3DAsync on the SAME stream the sampling kernel launches
// SAFETY: on, so it is ordered behind the producer of the table (the engine uploads it on its
// SAFETY: copy stream and orders the compute stream after that upload by event); a
// SAFETY: host-synchronous hipMemcpy3D on the default stream could read the table before the
// SAFETY: upload landed.
// SAFETY: the epoch is read BEFORE the copy, so a concurrent table replacement in another
// SAFETY: lane can only make this slot look newer than its contents and force one rebuild,
// SAFETY: never let a stale table hide behind the current epoch.
bool lut3d_tmu_build(Lut3dTmuSlot& slot, const float4* lut, uint32_t dim, hipStream_t stream) {
  if (slot.tex || slot.array) {
    (void)hipStreamSynchronize(stream);
    lut3d_tmu_release(slot);
  }
  const uint32_t epoch = lut3d_tmu_seq();
  hipChannelFormatDesc desc = hipCreateChannelDesc<float4>();
  hipExtent extent;
  extent.width = size_t(dim);
  extent.height = size_t(dim);
  extent.depth = size_t(dim);
  if (hipMalloc3DArray(&slot.array, &desc, extent, hipArrayDefault) != hipSuccess || !slot.array) {
    slot.array = nullptr;
    return false;
  }
  hipMemcpy3DParms p{};
  p.kind = hipMemcpyDeviceToDevice;
  p.extent.width = size_t(dim);
  p.extent.height = size_t(dim);
  p.extent.depth = size_t(dim);
  p.srcPtr.ptr = const_cast<float4*>(lut);
  p.srcPtr.pitch = size_t(dim) * sizeof(float4);
  p.srcPtr.xsize = size_t(dim);
  p.srcPtr.ysize = size_t(dim);
  p.dstArray = slot.array;
  if (hipMemcpy3DAsync(&p, stream) != hipSuccess) {
    (void)hipFreeArray(slot.array);
    slot.array = nullptr;
    return false;
  }
  hipResourceDesc rd{};
  rd.resType = hipResourceTypeArray;
  rd.res.array.array = slot.array;
  hipTextureDesc td{};
  td.addressMode[0] = hipAddressModeClamp;
  td.addressMode[1] = hipAddressModeClamp;
  td.addressMode[2] = hipAddressModeClamp;
  td.filterMode = hipFilterModeLinear;
  td.readMode = hipReadModeElementType;
  td.normalizedCoords = 1;
  if (hipCreateTextureObject(&slot.tex, &rd, &td, nullptr) != hipSuccess || !slot.tex) {
    slot.tex = nullptr;
    (void)hipFreeArray(slot.array);
    slot.array = nullptr;
    return false;
  }
  slot.dim = dim;
  slot.epoch = epoch;
  return true;
}
}  // namespace

// WHY: the table's contents can change under a stable device pointer (a second .cube of the
// WHY: same dimension), so the engine bumps this sequence whenever it replaces the table.
extern "C" void bt_lut3d_tex_invalidate(void) {
  while (__atomic_exchange_n(&g_lut3d_tmu_seq_lock, 1, __ATOMIC_ACQUIRE) != 0) {
    while (__atomic_load_n(&g_lut3d_tmu_seq_lock, __ATOMIC_RELAXED) != 0) {}
  }
  // WHY: the sequence counter is only ever bumped while this spin lock is held, so a plain
  // WHY: load/store pair under the lock is the atomic step — no fetch-add intrinsic here.
  __atomic_store_n(&g_lut3d_tmu_seq, __atomic_load_n(&g_lut3d_tmu_seq, __ATOMIC_RELAXED) + 1u,
                   __ATOMIC_RELEASE);
  __atomic_store_n(&g_lut3d_tmu_seq_lock, 0, __ATOMIC_RELEASE);
}

extern "C" int bt_hip_launch_lut3d_apply_f4(
    const float4* src, float4* dst, const float* mask_buf, const float4* lut, uint32_t lut_dim,
    const Lut3DUniforms* u, hipStream_t stream) {
  if (!u) return int(hipErrorInvalidValue);
  BT_HIP_EMPTY_EXTENT(u->width, u->height);
  // HW: P30-3 — route the 3D LUT through the texture unit when the table is bound to this
  // HW: stream's cached TMU array (hardware trilinear + clamp-to-edge), and keep the flat
  // HW: buffer trilerp as the fallback whenever the array/texture cannot be created.
  // SAFETY: the slot lock is held across the stale check, the rebuild AND the launch, so a
  // SAFETY: rebuild can never free the texture object this thread is about to sample; it
  // SAFETY: serialises only launches that already share one stream, never two engines.
  if (lut && lut_dim >= 2u) {
    Lut3dTmuSlot* slot = lut3d_tmu_slot(stream);
    tmu_spin(&slot->lock);
    const bool stale = slot->tex == nullptr || slot->dim != lut_dim ||
                       slot->epoch != lut3d_tmu_seq();
    if (stale) (void)lut3d_tmu_build(*slot, lut, lut_dim, stream);
    if (slot->tex) {
      hipLaunchKernelGGL(lut3d_apply_tmu_f4, bt_hip_grid(u->width, u->height), bt_hip_blocks(), 0,
                         stream, src, dst, mask_buf, slot->tex, *u);
      const int rc = int(hipGetLastError());
      tmu_spin_release(&slot->lock);
      return rc;
    }
    tmu_spin_release(&slot->lock);
  }
  hipLaunchKernelGGL(lut3d_apply_f4, bt_hip_grid(u->width, u->height), bt_hip_blocks(), 0, stream,
                     src, dst, mask_buf, lut, lut_dim, *u);
  return int(hipGetLastError());
}

extern "C" int bt_hip_launch_local_contrast_f4(
    const float4* src, float4* dst, const LocalContrastUniforms* u, hipStream_t stream) {
  if (!u) return int(hipErrorInvalidValue);
  BT_HIP_EMPTY_EXTENT(u->width, u->height);
  hipLaunchKernelGGL(local_contrast_f4, bt_hip_grid(u->width, u->height), bt_hip_blocks(), 0, stream,
                     src, dst, *u);
  return int(hipGetLastError());
}

namespace {
// WHY: the two-pass range-guided bilateral stages its row ratios in one
// WHY: work-resolution device plane, the launcher ABI is frozen at
// WHY: (src, dst, uniforms, stream) by the P28-B kernel probes, and HipEngine
// WHY: owns one non-blocking stream per engine while portable batch lanes call
// WHY: the launcher from several host threads at once. A process-global plane
// WHY: would let one lane's row pass overwrite another lane's ratios, so the
// WHY: plane is keyed by stream and its own lock serialises that stream's pair.
// WHY: The TU may only include pointwise_math.hip.h, so the table is an
// WHY: intrusive heap list under an atomic spin lock instead of std::mutex +
// WHY: std::unordered_map: nodes never move, so a slot pointer handed out under
// WHY: the table lock stays valid after it is dropped, and there is no fixed
// WHY: stream cap.
struct BilatPlaneSlot {
  hipStream_t stream = nullptr;
  float4* ptr = nullptr;
  size_t bytes = 0;
  int lock = 0;
  BilatPlaneSlot* next = nullptr;
};

BilatPlaneSlot* g_bilat_head = nullptr;
int g_bilat_table_lock = 0;

void bilat_spin(int* lock) {
  while (__atomic_exchange_n(lock, 1, __ATOMIC_ACQUIRE) != 0) {
    while (__atomic_load_n(lock, __ATOMIC_RELAXED) != 0) {}
  }
}

void bilat_spin_release(int* lock) { __atomic_store_n(lock, 0, __ATOMIC_RELEASE); }

// SAFETY: nodes are never moved or freed, so a pointer returned under the table
// SAFETY: lock stays valid after it is dropped and every distinct stream, however
// SAFETY: many, gets its own plane; no destructor runs after the HIP runtime is
// SAFETY: torn down at process exit.
BilatPlaneSlot* bilat_plane_slot(hipStream_t stream) {
  bilat_spin(&g_bilat_table_lock);
  BilatPlaneSlot* found = g_bilat_head;
  while (found && found->stream != stream) found = found->next;
  if (!found) {
    found = new BilatPlaneSlot();
    found->stream = stream;
    found->next = g_bilat_head;
    g_bilat_head = found;
  }
  bilat_spin_release(&g_bilat_table_lock);
  return found;
}

// WHY: caller holds the slot lock, so this plane is only ever touched by
// WHY: launches queued on its own stream.
float4* bilat_mid_plane(BilatPlaneSlot& slot, size_t bytes, hipStream_t stream) {
  if (slot.bytes >= bytes) return slot.ptr;
  if (slot.ptr) {
    // SAFETY: the previous frame's column pass on this stream still reads the
    // SAFETY: old plane, so the stream is drained before hipFree replaces it.
    (void)hipStreamSynchronize(stream);
    (void)hipFree(slot.ptr);
    slot.ptr = nullptr;
    slot.bytes = 0;
  }
  void* p = nullptr;
  if (hipMalloc(&p, bytes) != hipSuccess) return nullptr;
  slot.ptr = static_cast<float4*>(p);
  slot.bytes = bytes;
  return slot.ptr;
}
}  // namespace

extern "C" int bt_hip_launch_bilat_l1_1x2_f4(
    const float4* src, float4* dst, const LocalContrastUniforms* u, hipStream_t stream) {
  if (!u) return int(hipErrorInvalidValue);
  BT_HIP_EMPTY_EXTENT(u->width, u->height);
  // WHY: P31-2 — the fused tile reads src once and writes dst once, keeping the
  // WHY: 56 row-filter rows of a 32-column tile in LDS. The two-pass path below
  // WHY: read src twice and moved five 24.24 MP planes (1.94 GB, 78.0 ms on
  // WHY: gfx1103), so it now serves sub-tile frames only: a frame smaller than one
  // WHY: tile would spend more row taps on the ring's halo than the plane it saves.
  if (u->width >= uint32_t(kBilatTileW) && u->height >= uint32_t(kBilatTileH)) {
    LocalContrastUniforms uf = *u;
    uf.mode = 3u;
    // HW: 32x16 workgroups over one 32-column tile; the kernel derives its chunk
    // HW: count from the grid's y extent, so the host only picks how many row
    // HW: blocks to spend (1024 rows each), exactly like the Metal dispatch.
    const uint32_t row_blocks = (u->height + 1023u) / 1024u;
    // WHY: the ring is six float planes (row ratio + src pixel of every slot), so the
    // WHY: reservation is the kernel's kBilatRingBytes: 6 * 56 * 32 * 4 = 43 KB, still
    // WHY: inside the 48 KB dynamic LDS a launch may request without an opt-in.
    const uint32_t ring_bytes = uint32_t(kBilatRingBytes);
    hipLaunchKernelGGL(bilat_l1_1x2_f4, bt_hip_grid(u->width, row_blocks * 16u, 32u, 16u),
                       bt_hip_blocks(32u, 16u), ring_bytes, stream, src, src, dst, uf);
    return int(hipGetLastError());
  }
  // WHY: range-guided separable bilateral = row pass, then column pass that
  // WHY: gates by the raw column pixel and applies the detail transfer. Two
  // WHY: 25-tap passes replace the 625-tap joint loop; see the kernel comment.
  BilatPlaneSlot* slot = bilat_plane_slot(stream);
  bilat_spin(&slot->lock);
  float4* plane = bilat_mid_plane(*slot, size_t(u->width) * u->height * sizeof(float4), stream);
  if (!plane) {
    bilat_spin_release(&slot->lock);
    return int(hipErrorMemoryAllocation);
  }
  LocalContrastUniforms uh = *u;
  uh.mode = 1u;
  // HW: the row pass processes a 1x2 horizontal pixel pair per thread, so the
  // HW: grid carries half the width like the Metal dispatch (w + 1) / 2.
  hipLaunchKernelGGL(bilat_l1_1x2_f4, bt_hip_grid((u->width + 1u) / 2u, u->height), bt_hip_blocks(),
                     0, stream, src, src, plane, uh);
  // HW: the column pass processes a 1x2 vertical pixel pair per thread, so the
  // HW: grid carries half the height exactly like the Metal dispatch (h + 1) / 2.
  LocalContrastUniforms uv = *u;
  uv.mode = 2u;
  hipLaunchKernelGGL(bilat_l1_1x2_f4, bt_hip_grid(u->width, (u->height + 1u) / 2u), bt_hip_blocks(),
                     0, stream, src, plane, dst, uv);
  const int rc = int(hipGetLastError());
  bilat_spin_release(&slot->lock);
  return rc;
}

extern "C" int bt_hip_launch_blurs_censor_f4(
    const float4* src, float4* dst, const float* mask_buf, const BlurCensorUniforms* u,
    hipStream_t stream) {
  if (!u) return int(hipErrorInvalidValue);
  BT_HIP_EMPTY_EXTENT(u->width, u->height);
  hipLaunchKernelGGL(blurs_censor_f4, bt_hip_grid(u->width, u->height), bt_hip_blocks(), 0, stream,
                     src, dst, mask_buf, *u);
  return int(hipGetLastError());
}

extern "C" int bt_hip_launch_grain_dither_f4(
    const float4* src, float4* dst, const GrainDitherUniforms* u, hipStream_t stream) {
  if (!u) return int(hipErrorInvalidValue);
  BT_HIP_EMPTY_EXTENT(u->width, u->height);
  hipLaunchKernelGGL(grain_dither_f4, bt_hip_grid(u->width, u->height), bt_hip_blocks(), 0, stream,
                     src, dst, *u);
  return int(hipGetLastError());
}

extern "C" int bt_hip_launch_borders_enlarge_f4(
    const float4* src, float4* dst, const BordersUniforms* u, hipStream_t stream) {
  if (!u) return int(hipErrorInvalidValue);
  BT_HIP_EMPTY_EXTENT(u->dst_w, u->dst_h);
  hipLaunchKernelGGL(borders_enlarge_f4, bt_hip_grid(u->dst_w, u->dst_h), bt_hip_blocks(), 0, stream,
                     src, dst, *u);
  return int(hipGetLastError());
}

#endif  // __HIP_DEVICE_COMPILE__
