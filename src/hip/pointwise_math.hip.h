#pragma once

/// =============================================================================
/// Blazingtable — HIP (ROCm, gfx1103 / RDNA3 wave32) single authoritative FP32
/// pointwise math & color science: the port of src/metal/pointwise_math.h.
//
/// Every formula below is the exact IEEE FP32 expression of the Metal header, so
/// the Apple M4 Metal pipeline and the RDNA3 HIP pipeline agree well inside
/// dE2000 p99 <= 0.05. Host and device translation units compile with
/// -O3 -fno-fast-math -ffp-contract=off (never --use_fast_math).
//
// ABI: `BT_GPU_PORTABLE_POD_VECTORS` selects the 16-byte aligned POD vector path
/// of ../gpu/gpu_uniforms_portable.h. HIP's own float3 is 12 bytes / 4-aligned
/// (HIP_vector_type<float, 3>), so the ext-vector size/alignment lock that holds
/// for Metal float3, simd_float3 and clang ext_vector_type cannot hold for the
/// HIP vector types; the POD path is exactly the layout Metal lays down in its
/// constant buffers, so every uniform block is a 1:1 copy on both backends.
/// =============================================================================

#define BT_GPU_PORTABLE_POD_VECTORS 1

#include <hip/hip_runtime.h>
#include "../gpu/gpu_uniforms_portable.h"

using namespace bt;

/// Fused pointwise mask-slot bits for the runtime evaluator: bits 0 and 1 are the
/// exposure and colorbalancergb pixel-mask slots, bits 2..5 are the P18 Pro Color
/// mask slots and match ProColorMaskBits one-for-one (i.e. FusedPointwiseUniforms
/// .mask_flags is passed verbatim).
enum BtHipFusedMaskBits : uint32_t {
  BT_HIP_MASK_EXP = 1u << 0,
  BT_HIP_MASK_CB  = 1u << 1,
};

/// =============================================================================
/// 0. Portable HIP vector/math shims
//
/// HIP vector types carry no swizzles, no vector/scalar comparison operators and
/// no (float3, float) constructor, so every Metal spelling resolves to one tiny
/// inline helper instead of relying on implicit vector conversions. All scalar
/// math stays IEEE FP32: the translation unit is built -O3 -fno-fast-math
/// -ffp-contract=off, matching the M4 Metal shader bit-for-bit on every guard.
/// =============================================================================

/// --- scalar min/max/clamp (float, int, uint) --------------------------------
__device__ __forceinline__ float bt_min(float a, float b) { return a < b ? a : b; }
__device__ __forceinline__ float bt_max(float a, float b) { return a > b ? a : b; }
__device__ __forceinline__ int bt_min(int a, int b) { return a < b ? a : b; }
__device__ __forceinline__ int bt_max(int a, int b) { return a > b ? a : b; }
__device__ __forceinline__ uint bt_min(uint a, uint b) { return a < b ? a : b; }
__device__ __forceinline__ uint bt_max(uint a, uint b) { return a > b ? a : b; }
__device__ __forceinline__ float bt_clamp(float x, float lo, float hi) { return bt_min(bt_max(x, lo), hi); }
__device__ __forceinline__ int bt_clamp(int x, int lo, int hi) { return bt_min(bt_max(x, lo), hi); }
__device__ __forceinline__ uint bt_clamp(uint x, uint lo, uint hi) { return bt_min(bt_max(x, lo), hi); }
__device__ __forceinline__ float bt_mix(float a, float b, float t) { return a + (b - a) * t; }
__device__ __forceinline__ float bt_smoothstep(float e0, float e1, float x) {
  const float t = bt_clamp((x - e0) / (e1 - e0), 0.0f, 1.0f);
  return t * t * (3.0f - 2.0f * t);
}
__device__ __forceinline__ float bt_abs(float x) { return fabsf(x); }
__device__ __forceinline__ float bt_sign(float x) { return (x > 0.0f) ? 1.0f : ((x < 0.0f) ? -1.0f : 0.0f); }
__device__ __forceinline__ float bt_pow(float a, float b) { return powf(a, b); }

/// --- vector constructors and lane reads --------------------------------------
__device__ __forceinline__ float2 bt_make_float2(float x, float y) { return float2(x, y); }
__device__ __forceinline__ float3 bt_make_float3(float x, float y, float z) { return float3(x, y, z); }
__device__ __forceinline__ float4 bt_make_float4(float x, float y, float z, float w) { return float4(x, y, z, w); }
__device__ __forceinline__ float4 bt_f4(float3 v, float w) { return float4(v.x, v.y, v.z, w); }
__device__ __forceinline__ float2 bt_splat2(float s) { return float2(s, s); }
__device__ __forceinline__ float3 bt_splat3(float s) { return float3(s, s, s); }
__device__ __forceinline__ float4 bt_splat4(float s) { return float4(s, s, s, s); }
__device__ __forceinline__ float2 bt_f2_from_u2(uint2 v) { return float2(float(v.x), float(v.y)); }
__device__ __forceinline__ float bt_comp4(float4 v, uint i) {
  return (i == 0u) ? v.x : ((i == 1u) ? v.y : ((i == 2u) ? v.z : v.w));
}
__device__ __forceinline__ float bt_comp4(bt_float4 v, uint i) { return bt_comp4(float4(v.x, v.y, v.z, v.w), i); }

/// --- swizzle reads (HIP vectors and the POD uniform vectors alike) -----------
template <class V> __device__ __forceinline__ float3 bt_xyz(const V& v) { return float3(v.x, v.y, v.z); }
template <class V> __device__ __forceinline__ float2 bt_xy(const V& v) { return float2(v.x, v.y); }
template <class V> __device__ __forceinline__ float2 bt_yz(const V& v) { return float2(v.y, v.z); }

/// --- dot / length ------------------------------------------------------------
__device__ __forceinline__ float bt_dot2(float2 a, float2 b) { return a.x * b.x + a.y * b.y; }
__device__ __forceinline__ float bt_dot3(float3 a, float3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
__device__ __forceinline__ float bt_dot(float2 a, float2 b) { return bt_dot2(a, b); }
__device__ __forceinline__ float bt_dot(float3 a, float3 b) { return bt_dot3(a, b); }
__device__ __forceinline__ float bt_length2(float2 v) { return sqrtf(v.x * v.x + v.y * v.y); }
__device__ __forceinline__ float bt_length3(float3 v) { return sqrtf(v.x * v.x + v.y * v.y + v.z * v.z); }
__device__ __forceinline__ float bt_length(float2 v) { return bt_length2(v); }
__device__ __forceinline__ float bt_length(float3 v) { return bt_length3(v); }

/// --- componentwise min/max/clamp/mix/smoothstep/abs/pow ----------------------
__device__ __forceinline__ float2 bt_min(float2 a, float2 b) { return float2(bt_min(a.x, b.x), bt_min(a.y, b.y)); }
__device__ __forceinline__ float2 bt_min(float2 a, float b) { return bt_min(a, bt_splat2(b)); }
__device__ __forceinline__ float2 bt_min(float a, float2 b) { return bt_min(bt_splat2(a), b); }
__device__ __forceinline__ float2 bt_max(float2 a, float2 b) { return float2(bt_max(a.x, b.x), bt_max(a.y, b.y)); }
__device__ __forceinline__ float2 bt_max(float2 a, float b) { return bt_max(a, bt_splat2(b)); }
__device__ __forceinline__ float2 bt_max(float a, float2 b) { return bt_max(bt_splat2(a), b); }
__device__ __forceinline__ float3 bt_min(float3 a, float3 b) {
  return float3(bt_min(a.x, b.x), bt_min(a.y, b.y), bt_min(a.z, b.z));
}
__device__ __forceinline__ float3 bt_min(float3 a, float b) { return bt_min(a, bt_splat3(b)); }
__device__ __forceinline__ float3 bt_min(float a, float3 b) { return bt_min(bt_splat3(a), b); }
__device__ __forceinline__ float3 bt_max(float3 a, float3 b) {
  return float3(bt_max(a.x, b.x), bt_max(a.y, b.y), bt_max(a.z, b.z));
}
__device__ __forceinline__ float3 bt_max(float3 a, float b) { return bt_max(a, bt_splat3(b)); }
__device__ __forceinline__ float3 bt_max(float a, float3 b) { return bt_max(bt_splat3(a), b); }
__device__ __forceinline__ float4 bt_min(float4 a, float4 b) {
  return float4(bt_min(a.x, b.x), bt_min(a.y, b.y), bt_min(a.z, b.z), bt_min(a.w, b.w));
}
__device__ __forceinline__ float4 bt_max(float4 a, float4 b) {
  return float4(bt_max(a.x, b.x), bt_max(a.y, b.y), bt_max(a.z, b.z), bt_max(a.w, b.w));
}
__device__ __forceinline__ float2 bt_clamp(float2 x, float2 lo, float2 hi) { return bt_min(bt_max(x, lo), hi); }
__device__ __forceinline__ float2 bt_clamp(float2 x, float lo, float hi) { return bt_clamp(x, bt_splat2(lo), bt_splat2(hi)); }
__device__ __forceinline__ float3 bt_clamp(float3 x, float3 lo, float3 hi) { return bt_min(bt_max(x, lo), hi); }
__device__ __forceinline__ float3 bt_clamp(float3 x, float lo, float hi) { return bt_clamp(x, bt_splat3(lo), bt_splat3(hi)); }
__device__ __forceinline__ float4 bt_clamp(float4 x, float4 lo, float4 hi) { return bt_min(bt_max(x, lo), hi); }
__device__ __forceinline__ float2 bt_mix(float2 a, float2 b, float t) { return a + (b - a) * t; }
__device__ __forceinline__ float2 bt_mix(float2 a, float2 b, float2 t) { return a + (b - a) * t; }
__device__ __forceinline__ float3 bt_mix(float3 a, float3 b, float t) { return a + (b - a) * t; }
__device__ __forceinline__ float3 bt_mix(float3 a, float3 b, float3 t) { return a + (b - a) * t; }
__device__ __forceinline__ float4 bt_mix(float4 a, float4 b, float t) { return a + (b - a) * t; }
__device__ __forceinline__ float3 bt_smoothstep(float e0, float e1, float3 x) {
  return float3(bt_smoothstep(e0, e1, x.x), bt_smoothstep(e0, e1, x.y), bt_smoothstep(e0, e1, x.z));
}
__device__ __forceinline__ float2 bt_abs(float2 v) { return float2(bt_abs(v.x), bt_abs(v.y)); }
__device__ __forceinline__ float3 bt_abs(float3 v) { return float3(bt_abs(v.x), bt_abs(v.y), bt_abs(v.z)); }
__device__ __forceinline__ float3 bt_sign(float3 v) { return float3(bt_sign(v.x), bt_sign(v.y), bt_sign(v.z)); }
__device__ __forceinline__ float3 bt_pow(float3 a, float3 b) {
  return float3(bt_pow(a.x, b.x), bt_pow(a.y, b.y), bt_pow(a.z, b.z));
}
__device__ __forceinline__ float3 bt_pow(float3 a, float b) { return bt_pow(a, bt_splat3(b)); }
__device__ __forceinline__ float3 bt_pow(float a, float3 b) { return bt_pow(bt_splat3(a), b); }
__device__ __forceinline__ float4 bt_pow(float4 a, float4 b) {
  return float4(bt_pow(a.x, b.x), bt_pow(a.y, b.y), bt_pow(a.z, b.z), bt_pow(a.w, b.w));
}

/// --- explicit GPU NaN/Inf audit + Metal `all(v >= lo && v <= hi)` ------------
__device__ __forceinline__ bool bt_any_nan(float3 v) { return isnan(v.x) || isnan(v.y) || isnan(v.z); }
__device__ __forceinline__ bool bt_any_inf(float3 v) { return isinf(v.x) || isinf(v.y) || isinf(v.z); }

/// --- flat-buffer replacement for texture2d<float, access::sample> ------------
/// Metal hardware bilinear filtering: clamp_to_edge addressing, texel centres at
/// (i + 0.5) / dims, so the fractional coordinate is (uv * dims - 0.5).
__device__ __forceinline__ float bt_bilerp_clamp1(const float* tex, uint w, uint h, float2 uv) {
  if (w == 0u || h == 0u) return 0.0f;
  const float sx = uv.x * float(w) - 0.5f;
  const float sy = uv.y * float(h) - 0.5f;
  const int x0 = int(floor(sx));
  const int y0 = int(floor(sy));
  const float fx = sx - float(x0);
  const float fy = sy - float(y0);
  const int xa = bt_clamp(x0, 0, int(w) - 1);
  const int xb = bt_clamp(x0 + 1, 0, int(w) - 1);
  const int ya = bt_clamp(y0, 0, int(h) - 1);
  const int yb = bt_clamp(y0 + 1, 0, int(h) - 1);
  const float v00 = tex[uint(ya) * w + uint(xa)];
  const float v10 = tex[uint(ya) * w + uint(xb)];
  const float v01 = tex[uint(yb) * w + uint(xa)];
  const float v11 = tex[uint(yb) * w + uint(xb)];
  return bt_mix(bt_mix(v00, v10, fx), bt_mix(v01, v11, fx), fy);
}

/// --- log2 / log10 (scalar and per-channel) -----------------------------------
__device__ __forceinline__ float bt_log2(float x) { return log2f(x); }
__device__ __forceinline__ float bt_log10(float x) { return log10f(x); }
__device__ __forceinline__ float3 bt_log2(float3 v) { return float3(bt_log2(v.x), bt_log2(v.y), bt_log2(v.z)); }
__device__ __forceinline__ float3 bt_log10(float3 v) { return float3(bt_log10(v.x), bt_log10(v.y), bt_log10(v.z)); }

/// =============================================================================
/// Uniform ABI locks: the exact sizeof/offsetof values the host translation unit
/// asserts against ../gpu/gpu_uniforms_portable.h, checked again for the HIP
/// device compilation unit so host/device drift fails the build.
/// =============================================================================
static_assert(sizeof(bt_float2) == 8 && alignof(bt_float2) == 8, "bt_float2 ABI mismatch");
static_assert(sizeof(bt_float3) == 16 && alignof(bt_float3) == 16, "bt_float3 ABI mismatch");
static_assert(sizeof(bt_float4) == 16 && alignof(bt_float4) == 16, "bt_float4 ABI mismatch");
static_assert(sizeof(bt_uint4) == 16 && alignof(bt_uint4) == 16, "bt_uint4 ABI mismatch");
static_assert(offsetof(FusedPointwiseUniforms, cam_r0) == 96 &&
              offsetof(FusedPointwiseUniforms, cm_r0) == 144 &&
              offsetof(FusedPointwiseUniforms, pr_r0) == 208 &&
              offsetof(FusedPointwiseUniforms, lv_black) == 272 &&
              offsetof(FusedPointwiseUniforms, cb_shadows_Y) == 432 &&
              offsetof(FusedPointwiseUniforms, agx_in0) == 768 &&
              offsetof(FusedPointwiseUniforms, out_r0) == 1024 &&
              offsetof(FusedPointwiseUniforms, dng_hsm_dims) == 1184 &&
              offsetof(FusedPointwiseUniforms, pc_curve_slope_luma) == 1264 &&
              offsetof(FusedPointwiseUniforms, pc_hal_tint) == 1360 &&
              offsetof(FusedPointwiseUniforms, pc_hal_q_w) == 1392 &&
              sizeof(FusedPointwiseUniforms) == 1408,
              "FusedPointwiseUniforms layout mismatch");
static_assert(STAGE_COLORIN == 1u && STAGE_EXPOSURE == 2u &&
              STAGE_GRAIN_DITHER == (1u << 19) &&
              STAGE_CURVES_LUMA == (1u << 23) &&
              STAGE_HALATION == (1u << 28) &&
              STAGE_HAL_EXTRACT == (1u << 29),
              "FusedStageBits stage-mask ABI mismatch");
static_assert(PC_MASK_CURVES == 4u && PC_MASK_SLICE == 8u &&
              PC_MASK_SKIN == 16u && PC_MASK_HAL == 32u,
              "ProColorMaskBits mask-slot ABI mismatch");



/// =============================================================================
/// Blazingtable v0.9.4 — Single Authoritative FP32 Pointwise Math & Color Science
//
/// Shared by:
///   - Precompiled function-fused kernels in `p0_fp32_kernels.metal`
///   - Standalone precompiled kernels (`colorin_f4`, `exposure_inst_f4`,
///     `toneequal_apply_f4`, `channelmixerrgb_f4`, `colorequal_f4`,
///     `colorbalancergb_inst_f4`, `agx_f4`, `sigmoid_f4`, `filmicrgb_f4`,
///     `colorout_*`, `compute_scopes_f4`) in `p0_fp32_kernels.metal`
///   - `grain_dither_f4` in `modern_iops_fp32.metal`
//
/// Zero MSL runtime string duplication: fused and `--no-fusion` paths execute
/// the exact same inline math functions.
/// =============================================================================



/// =============================================================================
/// 1. Shared Perceptual Color Science (Oklab, DNG 1.4 LUTs, Gamut Roll-off, OETF)
/// =============================================================================
static constexpr float3 kOklabR2L0 = float3(0.6166884418f, 0.3601590705f, 0.0230432935f);
static constexpr float3 kOklabR2L1 = float3(0.2651401962f, 0.6358564847f, 0.0990302336f);
static constexpr float3 kOklabR2L2 = float3(0.1001506451f, 0.2040043234f, 0.6963246774f);
static constexpr float3 kOklabL2R0 = float3(2.1401404110f, -1.2463559505f, 0.1064317259f);
static constexpr float3 kOklabL2R1 = float3(-0.8848324528f, 2.1631727207f, -0.2783615921f);
static constexpr float3 kOklabL2R2 = float3(-0.0485790580f, -0.4544909080f, 1.5023562946f);

__device__ __forceinline__ float3 oklab_from_linear(float3 c) {
  float3 lms = float3(bt_dot(kOklabR2L0, c), bt_dot(kOklabR2L1, c), bt_dot(kOklabR2L2, c));
  float3 p = bt_sign(lms) * bt_pow(bt_abs(lms), bt_splat3(1.0f / 3.0f));
  return float3(0.2104542553f * p.x + 0.7936177850f * p.y - 0.0040720468f * p.z,
                1.9779984951f * p.x - 2.4285922050f * p.y + 0.4505937099f * p.z,
                0.0259040371f * p.x + 0.7827717662f * p.y - 0.8086757660f * p.z);
}

__device__ __forceinline__ float3 linear_from_oklab(float3 lab) {
  float3 p = float3(0.9999999985f * lab.x + 0.3963377922f * lab.y + 0.2158037581f * lab.z,
                    1.0000000089f * lab.x - 0.1055613423f * lab.y - 0.0638541748f * lab.z,
                    1.0000000547f * lab.x - 0.0894841821f * lab.y - 1.2914855379f * lab.z);
  float3 lms = p * p * p;
  return float3(bt_dot(kOklabL2R0, lms), bt_dot(kOklabL2R1, lms), bt_dot(kOklabL2R2, lms));
}

__device__ __forceinline__ float3 restore_hue_chroma(float3 pre, float3 post, float hue_mix,
                                        float gain_limit, float sat_floor) {
  float3 lab_pre = oklab_from_linear(bt_max(pre, 1e-9f));
  float3 lab_post = oklab_from_linear(bt_max(post, 1e-9f));
  float c_pre = bt_length(bt_yz(lab_pre)), c_post = bt_length(bt_yz(lab_post));
  float gate = bt_clamp(c_pre / 0.02f, 0.0f, 1.0f) * bt_clamp(c_post / 0.02f, 0.0f, 1.0f);
  float h_pre = atan2(lab_pre.z, lab_pre.y), h_post = atan2(lab_post.z, lab_post.y);
  float dh = atan2(sin(h_pre - h_post), cos(h_pre - h_post));
  float h_out = h_post + bt_clamp(hue_mix, 0.0f, 1.0f) * gate * dh;
  float c = c_post;
  float base_c = bt_max(c_pre, 1e-6f);
  float head = base_c * bt_max(gain_limit, 0.0f);
  float over = c_post - base_c;
  if (over > 0.0f) c = (head > 1e-9f) ? (base_c + head * (1.0f - exp(-over / head))) : base_c;
  float w_mid = 1.0f - bt_smoothstep(0.68f, 0.86f, lab_pre.x);
  float target_c = c_pre * (lab_post.x / bt_max(lab_pre.x, 1e-4f)) * bt_clamp(sat_floor, 0.0f, 1.0f);
  if (c < target_c) c = bt_mix(c, target_c, w_mid * gate);
  return bt_max(linear_from_oklab(float3(lab_post.x, c * cos(h_out), c * sin(h_out))), 0.0f);
}

/// --- DNG 1.4 Color Profile Helpers ---
static constexpr float3 kR20ToPro0 = float3(0.8352061551f, 0.0487913259f, 0.1160025190f);
static constexpr float3 kR20ToPro1 = float3(0.0540191931f, 0.9289232394f, 0.0170575675f);
static constexpr float3 kR20ToPro2 = float3(-0.0023383386f, 0.0363207111f, 0.9660176275f);
static constexpr float3 kProToR200 = float3(1.2006250671f, -0.0574648202f, -0.1431602469f);
static constexpr float3 kProToR201 = float3(-0.0699209695f, 1.0806055504f, -0.0106845809f);
static constexpr float3 kProToR202 = float3(0.0055351446f, -0.0407681321f, 1.0352329875f);

__device__ __forceinline__ float dng_srgb_oetf_1(float x) {
  if (x <= 0.0f) return 0.0f;
  if (x <= 0.0031308f) return 12.92f * x;
  if (x <= 1.0f) return 1.055f * bt_pow(x, 1.0f / 2.4f) - 0.055f;
  return 1.0f + (1.055f / 2.4f) * (x - 1.0f);
}

__device__ __forceinline__ float dng_srgb_eotf_1(float e) {
  if (e <= 0.0f) return 0.0f;
  if (e <= 0.04045f) return e / 12.92f;
  if (e <= 1.0f) return bt_pow((e + 0.055f) / 1.055f, 2.4f);
  return 1.0f + (2.4f / 1.055f) * (e - 1.0f);
}

__device__ __forceinline__ float3 dng_rgb_to_hsv(float3 rgb) {
  float r = rgb.x, g = rgb.y, b = rgb.z;
  float mx = bt_max(r, bt_max(g, b));
  float mn = bt_min(r, bt_min(g, b));
  float d = mx - mn;
  float h = 0.0f;
  if (d > 1e-7f) {
    if (mx == r) h = (g - b) / d;
    else if (mx == g) h = 2.0f + (b - r) / d;
    else h = 4.0f + (r - g) / d;
    if (h < 0.0f) h += 6.0f;
  }
  float s = (mx > 1e-7f) ? (d / mx) : 0.0f;
  return float3(h, bt_clamp(s, 0.0f, 1.0f), mx);
}

__device__ __forceinline__ float3 dng_hsv_to_rgb(float3 hsv) {
  float h = hsv.x - 6.0f * floor(hsv.x / 6.0f);
  float s = bt_clamp(hsv.y, 0.0f, 1.0f);
  float v = bt_max(hsv.z, 0.0f);
  int sector = int(floor(h));
  float f = h - float(sector);
  float p = v * (1.0f - s);
  float q = v * (1.0f - s * f);
  float t = v * (1.0f - s * (1.0f - f));
  if (sector == 0) return float3(v, t, p);
  if (sector == 1) return float3(q, v, p);
  if (sector == 2) return float3(p, v, t);
  if (sector == 3) return float3(p, q, v);
  if (sector == 4) return float3(t, p, v);
  return float3(v, p, q);
}

__device__ __forceinline__ float3 dng_apply_hsv_lut(const float4* lut, bt_uint4 dims, float3 rgb) {
  if (dims.x == 0u || dims.y == 0u || dims.z == 0u) return rgb;
  float3 c = bt_max(rgb, 0.0f);
  if (dims.w == 1u) c = float3(dng_srgb_oetf_1(c.x), dng_srgb_oetf_1(c.y), dng_srgb_oetf_1(c.z));
  float3 hsv = dng_rgb_to_hsv(c);
  float h_scaled = (hsv.x / 6.0f) * float(dims.x);
  uint h0 = uint(floor(h_scaled)) % dims.x;
  uint h1 = (h0 + 1u) % dims.x;
  float hf = h_scaled - floor(h_scaled);
  float s_scaled = bt_clamp(hsv.y, 0.0f, 1.0f) * float(dims.y > 1u ? dims.y - 1u : 0u);
  uint s0 = bt_min(uint(floor(s_scaled)), dims.y > 1u ? dims.y - 1u : 0u);
  uint s1 = bt_min(s0 + 1u, dims.y > 1u ? dims.y - 1u : 0u);
  float sf = s_scaled - float(s0);
  float v_clamped = bt_clamp(hsv.z, 0.0f, 1.0f);
  float v_scaled = v_clamped * float(dims.z > 1u ? dims.z - 1u : 0u);
  uint v0 = bt_min(uint(floor(v_scaled)), dims.z > 1u ? dims.z - 1u : 0u);
  uint v1 = bt_min(v0 + 1u, dims.z > 1u ? dims.z - 1u : 0u);
  float vf = v_scaled - float(v0);
  auto fetch = [&](uint vv, uint hh, uint ss) -> float3 {
    return bt_xyz(lut[(vv * dims.x + hh) * dims.y + ss]);
  };
  float3 c000 = fetch(v0, h0, s0), c001 = fetch(v0, h0, s1);
  float3 c010 = fetch(v0, h1, s0), c011 = fetch(v0, h1, s1);
  float3 c100 = fetch(v1, h0, s0), c101 = fetch(v1, h0, s1);
  float3 c110 = fetch(v1, h1, s0), c111 = fetch(v1, h1, s1);
  float3 c0 = bt_mix(bt_mix(c000, c001, sf), bt_mix(c010, c011, sf), hf);
  float3 c1 = bt_mix(bt_mix(c100, c101, sf), bt_mix(c110, c111, sf), hf);
  float3 delta = bt_mix(c0, c1, vf);
  hsv.x += delta.x / 60.0f;
  hsv.y = bt_clamp(hsv.y * delta.y, 0.0f, 1.0f);
  hsv.z = bt_max(hsv.z * delta.z, 0.0f);
  float3 out = dng_hsv_to_rgb(hsv);
  if (dims.w == 1u) out = float3(dng_srgb_eotf_1(out.x), dng_srgb_eotf_1(out.y), dng_srgb_eotf_1(out.z));
  return out;
}

__device__ __forceinline__ float dng_eval_tc_1(const float* tc, float lin) {
  float e = dng_srgb_oetf_1(bt_max(lin, 0.0f));
  float y;
  if (e <= 0.0f) {
    y = tc[0];
  } else if (e >= 1.0f) {
    float slope = bt_max(0.0f, 256.0f * (tc[256] - tc[255]));
    y = tc[256] + slope * (e - 1.0f);
  } else {
    float f = e * 256.0f;
    uint i0 = bt_min(uint(floor(f)), 255u);
    float t = f - float(i0);
    y = bt_mix(tc[i0], tc[i0 + 1u], t);
  }
  return dng_srgb_eotf_1(bt_max(y, 0.0f));
}

__device__ __forceinline__ float3 dng_apply_profile_colorin(float3 rgb,
                                               const float4* hsm, bt_uint4 hsm_dims,
                                               const float4* look, bt_uint4 look_dims,
                                               const float* tc, uint has_tc,
                                               float flare_k, float flare_s, float flare_a) {
  if (hsm_dims.x > 0u || look_dims.x > 0u) {
    float3 pro = float3(bt_dot(kR20ToPro0, rgb), bt_dot(kR20ToPro1, rgb), bt_dot(kR20ToPro2, rgb));
    if (hsm_dims.x > 0u) pro = dng_apply_hsv_lut(hsm, hsm_dims, pro);
    if (look_dims.x > 0u) pro = dng_apply_hsv_lut(look, look_dims, pro);
    rgb = float3(bt_dot(kProToR200, pro), bt_dot(kProToR201, pro), bt_dot(kProToR202, pro));
  }
  if (has_tc != 0u) {
    rgb = float3(dng_eval_tc_1(tc, rgb.x), dng_eval_tc_1(tc, rgb.y), dng_eval_tc_1(tc, rgb.z));
  } else if (flare_k > 0.0f) {
    float3 p = bt_max(rgb, 0.0f);
    float3 toe = flare_s * p * (p + bt_splat3(flare_a)) / (p + bt_splat3(flare_k));
    rgb = bt_mix(toe, p, bt_smoothstep(0.18f, 0.55f, p));
  }
  return rgb;
}

/// --- Rec2020 Luma-Null Plane & ColorBalanceRGB Chroma Engine ---
static constexpr float3 kLumaPlaneP1 = float3(1.0522970f, -0.3650272f, -0.4881949f);
static constexpr float3 kLumaPlaneP2 = float3(-0.2644760f, 0.1834416f, -0.9257263f);
static constexpr float3 kLumaPlaneE1 = float3(0.8653021f, -0.3001613f, -0.4014419f);
static constexpr float3 kLumaPlaneE2 = float3(-0.3486883f, 0.2148938f, -0.9122703f);

__device__ __forceinline__ float3 cb_tint_vec(float C, float H_deg) {
  float h = H_deg * 0.0174532925f;
  return C * (cos(h) * kLumaPlaneP1 + sin(h) * kLumaPlaneP2);
}

__device__ __forceinline__ float3 cb_chroma_oklab(float3 rgb, float gain, float hue_rad) {
  float3 lab = oklab_from_linear(bt_max(rgb, 1e-8f));
  float C = bt_length(bt_yz(lab));
  if (C < 1e-7f) return rgb;
  float h = atan2(lab.z, lab.y) + hue_rad;
  float g = bt_max(gain, 0.0f), ch = cos(h), sh = sin(h);
  float3 out = linear_from_oklab(float3(lab.x, C * g * ch, C * g * sh));
  if (bt_min(out.x, bt_min(out.y, out.z)) >= 0.0f) return out;
  float lo = 0.0f, hi = g;
  for (int i = 0; i < 10; ++i) {
    float mid = 0.5f * (lo + hi);
    float3 t = linear_from_oklab(float3(lab.x, C * mid * ch, C * mid * sh));
    bool inside = bt_min(t.x, bt_min(t.y, t.z)) >= 0.0f;
    lo = inside ? mid : lo;
    hi = inside ? hi : mid;
  }
  return bt_max(linear_from_oklab(float3(lab.x, C * lo * ch, C * lo * sh)), 0.0f);
}

__device__ __forceinline__ float3 cb_chroma_linear(float3 rgb, float gain, float hue_rad) {
  float Y = bt_dot(rgb, float3(0.2627f, 0.6780f, 0.0593f));
  float3 diff = rgb - bt_splat3(Y);
  if (hue_rad == 0.0f) return bt_max(bt_splat3(Y) + diff * bt_max(gain, 0.0f), 0.0f);
  float a = bt_dot(diff, kLumaPlaneE1), b = bt_dot(diff, kLumaPlaneE2);
  float ca = cos(hue_rad), sa = sin(hue_rad);
  float3 rot = (a * ca - b * sa) * kLumaPlaneE1 + (a * sa + b * ca) * kLumaPlaneE2;
  return bt_max(bt_splat3(Y) + rot * bt_max(gain, 0.0f), 0.0f);
}

/// --- Output Gamut Roll-off & OETFs ---
static constexpr float3 kXyzToR2020A = float3(1.7166512f, -0.3556708f, -0.2533663f);
static constexpr float3 kXyzToR2020B = float3(-0.6666844f, 1.6164812f, 0.0157685f);
static constexpr float3 kXyzToR2020C = float3(0.0176399f, -0.0427706f, 0.9421031f);
static constexpr float3 kR2020ToXyzA = float3(0.6369580f, 0.1446169f, 0.1688810f);
static constexpr float3 kR2020ToXyzB = float3(0.2627002f, 0.6779981f, 0.0593017f);
static constexpr float3 kR2020ToXyzC = float3(0.0000000f, 0.0280727f, 1.0609851f);

__device__ __forceinline__ bool in_unit_cube(float3 v) {
  return v.x >= 0.0f && v.y >= 0.0f && v.z >= 0.0f &&
         v.x <= 1.0f && v.y <= 1.0f && v.z <= 1.0f;
}

__device__ __forceinline__ float3 out_rolloff_candidate(float L, float Ck, float ch, float sh, float Yl,
                                           float3 ix0, float3 ix1, float3 ix2) {
  float3 w = linear_from_oklab(float3(L, Ck * ch, Ck * sh));
  float Y1 = bt_dot(w, float3(0.2627f, 0.6780f, 0.0593f));
  if (Y1 > 1e-12f) w *= Yl / Y1;
  float3 xyz = float3(bt_dot(kR2020ToXyzA, w), bt_dot(kR2020ToXyzB, w), bt_dot(kR2020ToXyzC, w));
  return float3(bt_dot(ix0, xyz), bt_dot(ix1, xyz), bt_dot(ix2, xyz));
}

__device__ __forceinline__ float3 gamut_compress_out(float3 c, float3 ox0, float3 ox1, float3 ox2,
                                        float3 ix0, float3 ix1, float3 ix2) {
  if (in_unit_cube(c)) return c;
  float3 xyz = float3(bt_dot(ox0, c), bt_dot(ox1, c), bt_dot(ox2, c));
  float Y = xyz.y;
  if (!(Y > 1e-6f)) return bt_splat3(0.0f);
  if (Y >= 1.0f) return bt_splat3(1.0f);
  float3 w = float3(bt_dot(kXyzToR2020A, xyz), bt_dot(kXyzToR2020B, xyz), bt_dot(kXyzToR2020C, xyz));
  float3 lab = oklab_from_linear(w);
  float C = bt_length(bt_yz(lab));
  if (C < 1e-7f) return bt_clamp(c, 0.0f, 1.0f);
  float ch = lab.y / C, sh = lab.z / C;
  float lo = 0.0f, hi = 1.0f;
  for (int i = 0; i < 12; ++i) {
    float mid = 0.5f * (lo + hi);
    bool inside = in_unit_cube(out_rolloff_candidate(lab.x, C * mid, ch, sh, Y, ix0, ix1, ix2));
    lo = inside ? mid : lo;
    hi = inside ? hi : mid;
  }
  return bt_clamp(out_rolloff_candidate(lab.x, C * lo, ch, sh, Y, ix0, ix1, ix2), 0.0f, 1.0f);
}

__device__ __forceinline__ float agx_sigmoid(float x, float px, float py, float slope, float toe_p, float sh_p) {
  x = bt_clamp(x, 0.0f, 1.0f);
  if (x <= px) {
    float t = (px > 1e-5f) ? ((px - x) / px) : 0.0f;
    float s = slope * px / bt_max(py, 1e-5f);
    float d = bt_pow(1.0f + bt_pow(bt_max(s * t, 0.0f), bt_max(toe_p, 0.1f)), 1.0f / bt_max(toe_p, 0.1f));
    return py * (1.0f - (s * t) / bt_max(d, 1e-6f));
  } else {
    float sx = bt_max(1.0f - px, 1e-5f), sy = bt_max(1.0f - py, 1e-5f);
    float t = (x - px) / sx;
    float s = slope * sx / sy;
    float d = bt_pow(1.0f + bt_pow(bt_max(s * t, 0.0f), bt_max(sh_p, 0.1f)), 1.0f / bt_max(sh_p, 0.1f));
    return py + sy * ((s * t) / bt_max(d, 1e-6f));
  }
}

__device__ __forceinline__ float dt_gen_loglogistic(float x, float mag, float power, float offset) {
  float xp = bt_pow(bt_max(x, 0.0f), power);
  float op = bt_pow(bt_max(offset, 1e-6f), power);
  return mag * (xp / bt_max(xp + op, 1e-7f));
}

__device__ __forceinline__ float3 pq_st2084_oetf(float3 lin_10k) {
  float3 y = bt_clamp(lin_10k * 0.0203f, 0.0f, 1.0f);
  const float m1 = 0.1593017578125f;
  const float m2 = 78.84375f;
  const float c1 = 0.8359375f;
  const float c2 = 18.8515625f;
  const float c3 = 18.6875f;
  float3 ym = bt_pow(bt_max(y, 1e-8f), bt_splat3(m1));
  return bt_pow(bt_max((c1 + c2 * ym) / (1.0f + c3 * ym), 0.0f), bt_splat3(m2));
}

__device__ __forceinline__ float3 apply_oetf(float3 v, uint mode) {
  if (mode == 4u) return bt_max(v, 0.0f);
  if (mode == 5u) return pq_st2084_oetf(bt_max(v, 0.0f));
  v = bt_clamp(v, 0.0f, 1.0f);
  if (mode == 3u) return v;
  if (mode == 1u) return bt_pow(v, bt_splat3(1.0f / 2.19921875f));
  float3 lo = v * 12.92f;
  float3 hi = 1.055f * bt_pow(bt_max(v, 1e-7f), bt_splat3(1.0f / 2.4f)) - 0.055f;
  return float3(v.x <= 0.0031308f ? lo.x : hi.x, v.y <= 0.0031308f ? lo.y : hi.y,
                v.z <= 0.0031308f ? lo.z : hi.z);
}

__device__ __forceinline__ float3 apply_eotf_inv(float3 c, uint mode) {
  c = bt_clamp(c, 0.0f, 1.0f);
  if (mode == 3u) return c;
  if (mode == 1u) return bt_pow(c, bt_splat3(2.19921875f));
  float3 lo = c / 12.92f;
  float3 hi = bt_pow(bt_max((c + 0.055f) / 1.055f, 0.0f), bt_splat3(2.4f));
  return float3(c.x <= 0.04045f ? lo.x : hi.x, c.y <= 0.04045f ? lo.y : hi.y,
                c.z <= 0.04045f ? lo.z : hi.z);
}

/// =============================================================================
/// 2. Deterministic Film Grain + TPDF Dither (Shared with modern_iops_fp32.metal)
/// =============================================================================
__device__ __forceinline__ float hash12(uint2 p, uint seed) {
  uint h = p.x * 374761393u + p.y * 668265263u + seed * 1442695041u;
  h = (h ^ (h >> 13)) * 1274126177u;
  return float(h ^ (h >> 16)) * (1.0f / 4294967296.0f);
}

__device__ __forceinline__ float3 pw_grain_dither(float3 rgb, uint2 gid,
                                     uint grain_en, uint dither_en,
                                     float grain_strength, float grain_scale,
                                     float midtones_bias, float dither_amp) {
  if (grain_en != 0u) {
    uint2 cell = gid / bt_max(uint(round(grain_scale / 1600.0f)), 1u);
    float n = (hash12(cell, 11u) + hash12(cell, 29u) - 1.0f);
    float y = bt_max(bt_dot(rgb, float3(0.2627f, 0.6780f, 0.0593f)), 0.0f);
    float mid_env = 4.0f * bt_clamp(y, 0.0f, 1.0f) * (1.0f - bt_clamp(y, 0.0f, 1.0f));
    float amp = grain_strength * 0.14f * bt_mix(0.35f, 1.0f, bt_pow(mid_env, bt_max(midtones_bias, 0.25f)));
    rgb = bt_max(rgb + bt_splat3(n * amp), 0.0f);
  }
  if (dither_en != 0u) {
    float tpdf = (hash12(gid, 97u) - hash12(gid, 131u)) * dither_amp;
    rgb = bt_max(rgb + bt_splat3(tpdf), 0.0f);
  }
  return rgb;
}

/// =============================================================================
/// 3. Single Canonical Per-Stage Pointwise Evaluators
/// =============================================================================
__device__ __forceinline__ float3 pw_exposure(float3 orig, float black, float scale, uint blend_mode, float w) {
  float3 mod = (orig - bt_splat3(black)) * scale;
  if (blend_mode == 9u) return bt_mix(orig, orig * bt_max(mod, 0.0f), w);
  if (blend_mode == 19u) {
    float yo = bt_max(bt_dot(orig, float3(0.2627f, 0.6780f, 0.0593f)), 1e-6f);
    float ym = bt_max(bt_dot(mod, float3(0.2627f, 0.6780f, 0.0593f)), 0.0f);
    return bt_mix(orig, orig * (ym / yo), w);
  }
  return bt_mix(orig, mod, w);
}

__device__ __forceinline__ float3 pw_toneequal(float3 orig, float ev_lum, const float* ev, float w) {
  float corr = 0.0f, wsum = 1e-6f;
  for (int i = 0; i < 9; ++i) {
    float d = ev_lum - float(i - 8);
    float wt = exp(-0.5f * d * d);
    corr += wt * ev[i];
    wsum += wt;
  }
  float3 mod = orig * exp2(corr / wsum);
  return bt_mix(orig, mod, w);
}

__device__ __forceinline__ float3 pw_channelmixer(float3 orig, float3 r0, float3 r1, float3 r2, bool clip_neg, float w) {
  float3 mod = float3(bt_dot(r0, orig), bt_dot(r1, orig), bt_dot(r2, orig));
  if (clip_neg) mod = bt_max(mod, 0.0f);
  return bt_mix(orig, mod, w);
}

__device__ __forceinline__ float3 pw_colorequal(float3 orig, float threshold, float smoothing_hue,
                                   float hue_shift_rad,
                                   const float* sat,
                                   const float* hue,
                                   const float* bright,
                                   float w) {
  float3 c = bt_max(orig, 0.0f);
  float3 lab = oklab_from_linear(bt_max(c, 1e-8f));
  float C = bt_length(bt_yz(lab));
  float H = atan2(lab.z, lab.y);
  constexpr float kNodeH[8] = {
      0.5101100f, 0.9210495f, 1.9161565f, 2.4872907f,
      3.4001002f, 4.6086865f, 5.1650161f, 5.7307210f
  };
  float sigma = bt_max(0.2792527f * smoothing_hue, 0.0698132f);
  float inv2s2 = 0.5f / (sigma * sigma);
  float Hsel = H - hue_shift_rad;
  Hsel -= 6.2831853f * floor(Hsel * 0.15915494f);
  float wsum = 1e-6f, sm = 0.0f, hd = 0.0f, bm = 0.0f;
  for (int i = 0; i < 8; ++i) {
    float dh = bt_abs(Hsel - kNodeH[i]);
    dh = bt_min(dh, 6.2831853f - dh);
    float wi = exp(-dh * dh * inv2s2);
    wsum += wi;
    sm += wi * sat[i];
    hd += wi * hue[i];
    bm += wi * bright[i];
  }
  sm /= wsum;
  hd /= wsum;
  bm /= wsum;
  float3 mod = orig;
  if (!(bt_abs(sm - 1.0f) < 1e-6f && bt_abs(hd) < 1e-6f && bt_abs(bm - 1.0f) < 1e-6f)) {
    float gate = bt_smoothstep(0.0f, bt_max(threshold * 0.25f, 1e-4f), C);
    float nC = C * bt_mix(1.0f, sm, gate);
    float nH = H + hd * gate;
    float nL = lab.x * bt_mix(1.0f, bm, gate);
    mod = bt_max(linear_from_oklab(float3(nL, nC * cos(nH), nC * sin(nH))), 0.0f);
  }
  return bt_mix(orig, mod, w);
}

__device__ __forceinline__ float3 pw_colorbalancergb(float3 orig,
                                        float shadows_Y, float shadows_C, float shadows_H, float shadows_weight,
                                        float midtones_Y, float midtones_C, float midtones_H, float mask_grey,
                                        float highlights_Y, float highlights_C, float highlights_H, float highlights_weight,
                                        float global_Y, float global_C, float global_H,
                                        float chroma_sh, float chroma_mi, float chroma_hi, float chroma_gl,
                                        float sat_sh, float sat_mi, float sat_hi, float sat_gl,
                                        float brill_sh, float brill_mi, float brill_hi, float brill_gl,
                                        float vibrance, float grey_fulcrum, float contrast, float hue_rad,
                                        uint sat_formula, float w) {
  float3 c = bt_max(orig, 0.0f);
  float Y = bt_max(bt_dot(c, float3(0.2627f, 0.6780f, 0.0593f)), 1e-6f);
  float t = bt_clamp(Y / (Y + bt_max(mask_grey, 1e-3f)), 0.0f, 1.0f);
  float w_sh = bt_pow(1.0f - t, bt_max(shadows_weight, 0.1f));
  float w_hi = bt_pow(t, bt_max(highlights_weight, 0.1f));
  float w_mi = bt_max(0.0f, 1.0f - w_sh - w_hi);

  float yd = global_Y + w_sh * shadows_Y + w_mi * midtones_Y + w_hi * highlights_Y;
  float3 tint = cb_tint_vec(global_C, global_H)
              + w_sh * cb_tint_vec(shadows_C, shadows_H)
              + w_mi * cb_tint_vec(midtones_C, midtones_H)
              + w_hi * cb_tint_vec(highlights_C, highlights_H);
  c = bt_max(c * (1.0f + yd) + tint * (0.25f * Y), 0.0f);

  float br = brill_gl + w_sh * brill_sh + w_mi * brill_mi + w_hi * brill_hi;
  c *= bt_max(0.1f, 1.0f + 0.5f * br);

  if (bt_abs(contrast) > 1e-5f) {
    float g = bt_max(grey_fulcrum, 1e-4f);
    c = g * bt_pow(bt_max(c / g, 1e-6f), bt_splat3(1.0f + contrast));
  }

  float Y2 = bt_max(bt_dot(c, float3(0.2627f, 0.6780f, 0.0593f)), 1e-6f);
  float3 diff = c - bt_splat3(Y2);
  float cmag = bt_length(diff) / (Y2 + 1e-4f);
  float cg = 1.0f + chroma_gl + w_sh * chroma_sh + w_mi * chroma_mi + w_hi * chroma_hi
           + sat_gl + w_sh * sat_sh + w_mi * sat_mi + w_hi * sat_hi
           + vibrance * (1.0f - bt_clamp(cmag, 0.0f, 1.0f));
  float3 mod = c;
  if (!(cg == 1.0f && hue_rad == 0.0f)) {
    mod = (sat_formula == 1u) ? cb_chroma_oklab(c, cg, hue_rad)
                              : cb_chroma_linear(c, cg, hue_rad);
  }
  return bt_mix(orig, mod, w);
}

__device__ __forceinline__ float3 pw_sigmoid(float3 rgb,
                                float3 in0, float3 in1, float3 in2,
                                float3 out0, float3 out1, float3 out2,
                                float contrast, float skew, float white_t, float black_t,
                                float hue_pres, uint color_proc) {
  float3 c = bt_max(rgb, 0.0f);
  float3 ins = bt_max(float3(bt_dot(in0, c), bt_dot(in1, c), bt_dot(in2, c)), 0.0f);
  float p = bt_max(contrast * 1.4f, 0.2f);
  float mid = 0.1845f * exp2(-skew * 1.5f);
  float mag = white_t;
  float off = mid * bt_pow(bt_max((mag - 0.1845f) / 0.1845f, 1e-3f), 1.0f / p);
  float3 pc = float3(dt_gen_loglogistic(ins.x, mag, p, off),
                     dt_gen_loglogistic(ins.y, mag, p, off),
                     dt_gen_loglogistic(ins.z, mag, p, off));
  float li = bt_max(bt_dot(ins, float3(0.2627f, 0.6780f, 0.0593f)), 1e-6f);
  float3 ratio = ins * (dt_gen_loglogistic(li, mag, p, off) / li);
  float3 m = (color_proc == 1u) ? ratio : bt_mix(pc, ratio, bt_clamp(hue_pres * 0.5f, 0.0f, 1.0f));
  m = bt_max(m + bt_splat3(black_t), 0.0f);
  return bt_max(float3(bt_dot(out0, m), bt_dot(out1, m), bt_dot(out2, m)), 0.0f);
}

__device__ __forceinline__ float3 pw_agx(float3 rgb,
                            float3 in0, float3 in1, float3 in2,
                            float3 out0, float3 out1, float3 out2,
                            float black_ev, float white_ev, float pivot_x, float pivot_y,
                            float contrast, float toe_p, float sh_p,
                            float slope, float lift, float brightness, float sat,
                            float gamma, float target_black, float target_white,
                            float hue_mix, float chroma_gain) {
  float3 c = bt_max(rgb, 1e-7f);
  float3 ins = bt_max(float3(bt_dot(in0, c), bt_dot(in1, c), bt_dot(in2, c)), 1e-7f);
  float span = bt_max(white_ev - black_ev, 0.5f);
  float3 lv = bt_clamp((bt_log2(ins / 0.18f) - bt_splat3(black_ev)) / span, 0.0f, 1.0f);
  float pyg = bt_pow(bt_clamp(pivot_y, 1e-4f, 0.999f), 1.0f / bt_max(gamma, 0.1f));
  float3 cv = float3(agx_sigmoid(lv.x, pivot_x, pyg, contrast, toe_p, sh_p),
                     agx_sigmoid(lv.y, pivot_x, pyg, contrast, toe_p, sh_p),
                     agx_sigmoid(lv.z, pivot_x, pyg, contrast, toe_p, sh_p));
  cv = bt_pow(bt_max(cv * slope + bt_splat3(lift), 0.0f), bt_splat3(1.0f / bt_max(brightness, 0.05f)));
  float lu = bt_dot(cv, float3(0.2627f, 0.6780f, 0.0593f));
  cv = bt_max(bt_splat3(lu) + (cv - bt_splat3(lu)) * sat, 0.0f);
  float3 lin = bt_mix(bt_splat3(target_black), bt_splat3(target_white), bt_pow(bt_clamp(cv, 0.0f, 1.0f), bt_splat3(bt_max(gamma, 0.1f))));
  float3 out = bt_max(float3(bt_dot(out0, lin), bt_dot(out1, lin), bt_dot(out2, lin)), 0.0f);
  return restore_hue_chroma(c, out, hue_mix, chroma_gain, sat);
}

__device__ __forceinline__ float3 pw_filmicrgb(float3 rgb, float grey, float black_ev, float white_ev,
                                  float contrast, float sat, float out_pow) {
  float3 c = bt_max(rgb, 1e-6f);
  float nm = bt_max(bt_max(c.x, c.y), bt_max(c.z, 1e-6f));
  float ly = bt_log2(nm / bt_max(grey, 1e-4f));
  float t = bt_clamp((ly - black_ev) / bt_max(white_ev - black_ev, 0.5f), 0.0f, 1.0f);
  float k = bt_max(contrast * 2.2f, 0.5f);
  float s = 1.0f / (1.0f + exp(-k * (t - 0.5f)));
  float s0 = 1.0f / (1.0f + exp(0.5f * k)), s1 = 1.0f / (1.0f + exp(-0.5f * k));
  float m = bt_pow(bt_clamp((s - s0) / bt_max(s1 - s0, 1e-5f), 0.0f, 1.0f), bt_max(out_pow * 0.55f, 1.0f));
  float3 o = c * (m / nm);
  float lu = bt_dot(o, float3(0.2627f, 0.6780f, 0.0593f));
  return bt_max(bt_splat3(lu) + (o - bt_splat3(lu)) * bt_max(1.0f + sat * 0.01f, 0.0f), 0.0f);
}

__device__ __forceinline__ float3 pw_colorout_oetf(float3 rgb,
                                      float3 r0, float3 r1, float3 r2,
                                      float3 ox0, float3 ox1, float3 ox2,
                                      float3 ix0, float3 ix1, float3 ix2,
                                      uint transfer_mode) {
  float3 out = float3(bt_dot(r0, rgb), bt_dot(r1, rgb), bt_dot(r2, rgb));
  if (transfer_mode < 4u) out = gamut_compress_out(out, ox0, ox1, ox2, ix0, ix1, ix2);
  return apply_oetf(out, transfer_mode);
}

/// =============================================================================
/// 3b. P18 Track B — Programmable Pro Color Engine (scene-referred, pre-tonemap)
/// =============================================================================
/// Baked on the host by src/core/spline_lut.cpp into a 7 x 256 FP32 table
/// (channels: luma, red, green, blue, hue_vs_hue, hue_vs_sat, hue_vs_luma).
//
/// The tone curves live in an exponent-2.0 perceptual domain: v = sqrt(scene
/// linear), scene linear = v^2. That is a perceptually uniform [0..1] domain
/// (mid grey 0.18 sits at 0.42, just under the centre knot), it is EXACTLY
/// invertible, and it costs a single hardware sqrt instead of two bt_pow() per
/// channel - which is what keeps the whole Pro Color stack on the 120 Hz budget.
/// HDR values above 1.0 extend smoothly (sqrt keeps the shoulder monotone).
__device__ __forceinline__ float pc_tone_encode(float x) {
  return sqrt(bt_max(x, 0.0f));
}

__device__ __forceinline__ float pc_tone_decode(float v) {
  v = bt_max(v, 0.0f);
  return v * v;
}

/// Wraps an angle difference into [-pi, pi] without atan2/sin/cos.
__device__ __forceinline__ float pc_wrap_pi(float x) {
  return x - 6.2831853071795864f * rint(x * 0.15915494309189535f);
}

__device__ __forceinline__ float pc_lut_tone(const float* lut, uint ch, float t) {
  t = bt_clamp(t, 0.0f, 1.0f);
  const float f = t * 255.0f;
  int i = int(floor(f));
  i = bt_clamp(i, 0, 254);
  const float frac = f - float(i);
  const uint base = ch * 256u + uint(i);
  return bt_mix(lut[base], lut[base + 1u], frac);
}

__device__ __forceinline__ float pc_lut_hue(const float* lut, uint ch, float t) {
  t = t - floor(t);
  const float f = t * 256.0f;
  const int i = int(floor(f)) & 255;
  const float frac = f - floor(f);
  const uint base = ch * 256u;
  return bt_mix(lut[base + uint(i)], lut[base + uint((i + 1) & 255)], frac);
}

/// Monotone cubic tone curve over the perceptual domain, extended above scene
/// white along the endpoint tangent so HDR highlights keep a smooth shoulder.
__device__ __forceinline__ float pc_curve_apply(const float* lut, uint ch, float x, float end_slope) {
  const float v = pc_tone_encode(x);
  float v2;
  if (v <= 1.0f) {
    v2 = pc_lut_tone(lut, ch, v);
  } else {
    v2 = pc_lut_tone(lut, ch, 1.0f) + (v - 1.0f) * end_slope;
  }
  return pc_tone_decode(bt_max(v2, 0.0f));
}

__device__ __forceinline__ float3 pc_hal_bilerp(const float4* buf, uint qw, uint qh, float sx, float sy) {
  const int x0 = int(floor(sx));
  const int y0 = int(floor(sy));
  const float fx = sx - float(x0);
  const float fy = sy - float(y0);
  const int xa = bt_clamp(x0, 0, int(qw) - 1);
  const int xb = bt_clamp(x0 + 1, 0, int(qw) - 1);
  const int ya = bt_clamp(y0, 0, int(qh) - 1);
  const int yb = bt_clamp(y0 + 1, 0, int(qh) - 1);
  const float3 v00 = bt_xyz(buf[uint(ya) * qw + uint(xa)]);
  const float3 v10 = bt_xyz(buf[uint(ya) * qw + uint(xb)]);
  const float3 v01 = bt_xyz(buf[uint(yb) * qw + uint(xa)]);
  const float3 v11 = bt_xyz(buf[uint(yb) * qw + uint(xb)]);
  return bt_mix(bt_mix(v00, v10, fx), bt_mix(v01, v11, fx), fy);
}

/// curves: ratio-preserving monotone luma + per-channel RGB curves and the
/// periodic Oklab hue curves (hue shift / chroma / EV).
__device__ __forceinline__ float3 pc_eval_curves(float3 rgb, uint idx, const FusedPointwiseUniforms& u,
                                    const float* lut, const float* mask_curves) {
  if ((u.flags & (STAGE_CURVES_LUMA | STAGE_CURVES_RGB)) == 0u) return rgb;
  const float3 in_rgb = rgb;
  const float w = (u.mask_flags & PC_MASK_CURVES) ? bt_clamp(mask_curves[idx], 0.0f, 1.0f) : 1.0f;
  if (w <= 1e-6f) return rgb;
  float3 c = rgb;
  if ((u.flags & STAGE_CURVES_LUMA) != 0u) {
    /// Ratio-preserving luma curve: contrast in the perceptual tone domain scales
    /// every channel by the same luminance ratio, so midtone contrast never
    /// introduces a hue or chroma shift.
    const float Y = bt_max(bt_dot(c, float3(0.2627f, 0.6780f, 0.0593f)), 1e-6f);
    const float Y2 = bt_max(pc_curve_apply(lut, 0u, Y, u.pc_curve_slope_luma), 0.0f);
    c = c * (Y2 / Y);
  }
  if ((u.flags & STAGE_CURVES_RGB) != 0u) {
    c = float3(pc_curve_apply(lut, 1u, c.x, u.pc_curve_slope_red),
               pc_curve_apply(lut, 2u, c.y, u.pc_curve_slope_green),
               pc_curve_apply(lut, 3u, c.z, u.pc_curve_slope_blue));
  }
  return bt_mix(in_rgb, c, w);
}

/// (The Oklab stages live in slab form below: one Oklab evaluation serves the
///  hue curves, colorslice and skinuniformity in that exact order.)
__device__ __forceinline__ float3 pc_eval_oklab_stages(float3 rgb, uint idx, const FusedPointwiseUniforms& u,
                                          const float* lut, const float* mask_curves,
                                          const float* mask_slice, const float* mask_skin) {
  const bool curves_hue = (u.flags & STAGE_CURVES_HUE) != 0u;
  const bool slice_on = (u.flags & STAGE_COLORSLICE) != 0u;
  const bool skin_on = (u.flags & STAGE_SKINUNIFORMITY) != 0u;
  if (!curves_hue && !slice_on && !skin_on) return rgb;
  const float w_curves = (u.mask_flags & PC_MASK_CURVES) ? bt_clamp(mask_curves[idx], 0.0f, 1.0f) : 1.0f;
  const float w_slice = (u.mask_flags & PC_MASK_SLICE) ? bt_clamp(mask_slice[idx], 0.0f, 1.0f) : 1.0f;
  const float w_skin = (u.mask_flags & PC_MASK_SKIN) ? bt_clamp(mask_skin[idx], 0.0f, 1.0f) : 1.0f;
  if (w_curves <= 1e-6f && w_slice <= 1e-6f && w_skin <= 1e-6f) return rgb;
  const float3 lab = oklab_from_linear(bt_max(rgb, 1e-9f));
  float L = lab.x;
  float C = bt_length(bt_yz(lab));
  float h = atan2(lab.z, lab.y);
  bool touched = false;

  /// curves: periodic cubic hue curves (hue shift deg, chroma multiplier, EV)
  if (curves_hue && w_curves > 1e-6f) {
    float t = h * 0.15915494309189535f;   // Oklab hue -> [0, 1) (knot 0 = 0 deg)
    t = t - floor(t);
    const float dh = pc_lut_hue(lut, 4u, t) * 0.017453292519943295f;
    const float sm = pc_lut_hue(lut, 5u, t);
    const float ev = pc_lut_hue(lut, 6u, t);
    const float gate = bt_smoothstep(0.004f, 0.02f, C) * w_curves;
    h += dh * gate;
    C *= bt_max(bt_mix(1.0f, sm, gate), 0.0f);
    L *= exp2(ev * gate * 0.33333334f);
    touched = true;
  }

  /// colorslice: Point Color / Color Slice with Subtractive Dye Density
  if (slice_on && w_slice > 1e-6f) {
    const float dHue = bt_abs(pc_wrap_pi(h - u.pc_cs_hue_center_rad));
    const float hr = bt_max(u.pc_cs_hue_range_rad, 0.02f);
    const float fo = bt_clamp(u.pc_cs_falloff, 0.05f, 1.0f);
    const float wHue = 1.0f - bt_smoothstep(hr * (1.0f - fo), hr, dHue);
    const float wChroma = bt_smoothstep(u.pc_cs_chroma_min * 0.5f, u.pc_cs_chroma_min * 1.5f + 0.005f, C);
    const float edge = bt_clamp(0.08f * fo + 0.01f, 0.01f, 0.30f);
    const float wLuma = bt_smoothstep(u.pc_cs_luma_min - edge, u.pc_cs_luma_min + edge, L) *
                        (1.0f - bt_smoothstep(u.pc_cs_luma_max - edge, u.pc_cs_luma_max + edge, L));
    const float w = wHue * wChroma * wLuma * w_slice;
    if (w > 1e-6f) {
      h += u.pc_cs_hue_shift_rad * w;
      C *= bt_max(1.0f + u.pc_cs_sat_shift * w, 0.0f);
      L *= exp2(u.pc_cs_luma_shift * w);
      /// Subtractive Dye Density: positive density deepens perceptual lightness
      /// proportionally to chroma (L_new = L * exp(-k * density * C_norm)) while
      /// gently enriching dye purity - film-like density build-up that AgX then
      /// rolls off, so saturated color never clips into neon.
      const float Cnorm = bt_clamp(C / 0.25f, 0.0f, 1.0f);
      const float dens = u.pc_cs_density * w;
      L *= exp(-1.6f * dens * Cnorm);
      C *= (1.0f + 0.35f * dens * Cnorm);
      touched = true;
    }
  }

  /// skinuniformity: 3D skin tone uniformity around the Oklab anchor
  if (skin_on && w_skin > 1e-6f) {
    const float dh_anchor = pc_wrap_pi(u.pc_sk_anchor_hue_rad - h);
    const float dHue = bt_abs(dh_anchor);
    const float hr = bt_max(u.pc_sk_hue_range_rad, 0.02f);
    const float soft = bt_clamp(u.pc_sk_smoothness, 0.0f, 1.0f);
    const float wHue = 1.0f - bt_smoothstep(hr * (1.0f - soft), hr, dHue);
    const float wChroma = bt_smoothstep(0.004f, 0.02f, C);   // neutrals stay neutral
    const float w = wHue * wChroma * w_skin;
    if (w > 1e-6f) {
      h += dh_anchor * bt_clamp(u.pc_sk_hue_unif, 0.0f, 1.0f) * w;
      C = bt_max(bt_mix(C, bt_max(u.pc_sk_anchor_chroma, 0.0f), bt_clamp(u.pc_sk_chroma_unif, 0.0f, 1.0f) * w), 0.0f);
      /// Power-law contraction toward the anchor lightness keeps multiplicative
      /// micro-contrast (no plastic flattening).
      const float ul = bt_clamp(u.pc_sk_luma_unif, 0.0f, 1.0f) * w;
      if (ul > 1e-6f) {
        const float anchor = bt_max(u.pc_sk_anchor_luma, 1e-3f);
        const float ratio = bt_max(L, 1e-3f) / anchor;
        L = anchor * bt_pow(ratio, 1.0f - ul);
      }
      touched = true;
    }
  }

  if (!touched) return rgb;
  C = bt_max(C, 0.0f);
  L = bt_clamp(L, 0.0f, 4.0f);
  return bt_max(linear_from_oklab(float3(L, C * cos(h), C * sin(h))), 0.0f);
}

/// Scalar luminance excess above the halation threshold for a post-pro-color
/// scene-linear pixel.
__device__ __forceinline__ float pc_hal_excess(float3 rgb, const FusedPointwiseUniforms& u) {
  if (u.pc_hal_strength <= 0.0f && u.pc_bloom_strength <= 0.0f) return 0.0f;
  return bt_max(bt_dot(bt_max(rgb, 0.0f), float3(0.2627f, 0.6780f, 0.0593f)) - u.pc_hal_threshold, 0.0f);
}

/// Threadgroup-cooperative quarter-resolution extraction: every 16x16 // holds four 4x4 pixel blocks, so the block average is staged in // memory and one thread per block writes the tinted halation excess and the
/// neutral bloom excess. Runs inside the fused pass that ends just before the
/// halation blur, which removes an entire full-resolution read from the frame.
__device__ __forceinline__ void pc_hal_extract_blocks(float* ex, uint2 tid, uint2 tg, float excess,
                                         const FusedPointwiseUniforms& u,
                                         float4* hal_q4, float4* bloom_q4) {
  ex[tid.y * 16u + tid.x] = excess;
  __syncthreads();
  if ((tid.x & 3u) != 0u || (tid.y & 3u) != 0u) return;
  float acc = 0.0f;
  for (uint dy = 0u; dy < 4u; ++dy) {
    const uint row = (tid.y + dy) * 16u + tid.x;
    acc += ex[row] + ex[row + 1u] + ex[row + 2u] + ex[row + 3u];
  }
  const uint qx = (tg.x * 16u + tid.x) / 4u;
  const uint qy = (tg.y * 16u + tid.y) / 4u;
  if (qx >= u.pc_hal_q_w || qy >= u.pc_hal_q_h) return;
  /// Average over the block's real in-bounds pixels only: a border block that
  /// covers 2 valid columns must not be dimmed by the two out-of-frame zeros.
  const uint bx = qx * 4u, by = qy * 4u;
  const uint bw = bt_min(4u, u.width > bx ? u.width - bx : 0u);
  const uint bh = bt_min(4u, u.height > by ? u.height - by : 0u);
  const float inv = 1.0f / bt_max(float(bw * bh), 1.0f);
  const float e = bt_max(acc * inv, 0.0f);
  const uint qi = qy * u.pc_hal_q_w + qx;
  hal_q4[qi] = bt_f4(e * bt_xyz(u.pc_hal_tint), 1.0f);
  bloom_q4[qi] = float4(e, e, e, 1.0f);
}

/// halation: additive red-orange emulsion scatter + neutral optical bloom from
/// the quarter-resolution Gaussian pyramids, bilinear-sampled at this pixel.
__device__ __forceinline__ float3 pc_eval_halation(float3 rgb, uint idx, uint2 gid, const FusedPointwiseUniforms& u,
                                      const float4* hal_q4, const float4* bloom_q4,
                                      const float* mask_hal) {
  if (u.pc_hal_strength <= 0.0f && u.pc_bloom_strength <= 0.0f) return rgb;
  const float w = (u.pc_hal_has_mask != 0u) ? bt_clamp(mask_hal[idx], 0.0f, 1.0f) : 1.0f;
  if (w <= 1e-6f) return rgb;
  const float sx = (float(gid.x) + 0.5f) * (float(u.pc_hal_q_w) / float(u.width)) - 0.5f;
  const float sy = (float(gid.y) + 0.5f) * (float(u.pc_hal_q_h) / float(u.height)) - 0.5f;
  const float3 gh = (u.pc_hal_strength > 0.0f) ? pc_hal_bilerp(hal_q4, u.pc_hal_q_w, u.pc_hal_q_h, sx, sy) : bt_splat3(0.0f);
  const float3 gb = (u.pc_bloom_strength > 0.0f) ? pc_hal_bilerp(bloom_q4, u.pc_hal_q_w, u.pc_hal_q_h, sx, sy) : bt_splat3(0.0f);
  return bt_max(rgb + w * (u.pc_hal_strength * gh + u.pc_bloom_strength * gb), 0.0f);
}


/// =============================================================================
/// 5. Fused pointwise stage graph
//
/// Metal compiles one precompiled entry point per function-constant combination
/// (`fc_stage_*` / `fc_mask_*` / `fc_hal_extract`, 33 flags). HIP has no
/// function-constant stage: the same 33 flags arrive as a 64-bit stage mask
/// (FusedStageBits, including STAGE_HAL_EXTRACT) plus the uniform mask-slot bits.
//
///   eval_fused_pointwise_stages_dyn(...)          runtime mask, one compiled body
///   eval_fused_pointwise_stages<KStage, KMask>()  `if constexpr` folded preset:
///                                                 every untouched stage costs zero
///                                                 instructions, exactly like the
///                                                 Metal function-constant preset.
/// =============================================================================

template <bool kDyn, uint64_t kStageMask, uint32_t kMaskBits>
struct BtStageGate {
  uint64_t dyn_stage;
  uint32_t dyn_mask_bits;

  __device__ __forceinline__ BtStageGate(uint64_t s, uint32_t m)
      : dyn_stage(s), dyn_mask_bits(m) {}

  template <uint64_t kBit>
  __device__ __forceinline__ constexpr bool on() const {
    if constexpr (kDyn) {
      return (dyn_stage & kBit) != 0ull;
    } else {
      return (kStageMask & kBit) != 0ull;
    }
  }

  template <uint32_t kBit>
  __device__ __forceinline__ constexpr bool mask_on() const {
    if constexpr (kDyn) {
      return (dyn_mask_bits & kBit) != 0u;
    } else {
      return (kMaskBits & kBit) != 0u;
    }
  }
};

template <bool kDyn, uint64_t kStageMask, uint32_t kMaskBits>
__device__ __forceinline__ float3 bt_fused_pointwise_stages(
    float3 rgb,
    uint idx,
    uint2 gid,
    float2 uv,
    const FusedPointwiseUniforms& u,
    const float* mask_exp,
    const float* mask_cb,
    const float4* dng_hsm,
    const float4* dng_look,
    const float* dng_tc,
    const float* te_map,
    uint te_w,
    uint te_h,
    const float* pc_lut,
    const float* pc_mask_curves,
    const float* pc_mask_slice,
    const float* pc_mask_skin,
    const float4* pc_hal_q4,
    const float4* pc_bloom_q4,
    const float* pc_mask_hal,
    uint64_t dyn_stage,
    uint32_t dyn_mask_bits) {
  const BtStageGate<kDyn, kStageMask, kMaskBits> g(dyn_stage, dyn_mask_bits);
if (g.template on<STAGE_COLORIN>()) {
    rgb = float3(bt_dot(bt_xyz(u.cam_r0), rgb), bt_dot(bt_xyz(u.cam_r1), rgb), bt_dot(bt_xyz(u.cam_r2), rgb));
    rgb = dng_apply_profile_colorin(rgb, dng_hsm, u.dng_hsm_dims, dng_look, u.dng_look_dims,
                                    dng_tc, u.dng_has_tc, u.dng_flare_k, u.dng_flare_s, u.dng_flare_a);
  }
  if (g.template on<STAGE_EXPOSURE>()) {
    float w = g.template mask_on<BT_HIP_MASK_EXP>() ? mask_exp[idx] : u.exp_opacity;
    rgb = pw_exposure(rgb, u.exp_black, u.exp_scale, u.exp_blend_mode, w);
  }
  if (g.template on<STAGE_TONEEQUAL>()) {
    float ev_lum = bt_bilerp_clamp1(te_map, te_w, te_h, uv);
    rgb = pw_toneequal(rgb, ev_lum, u.te_ev, 1.0f);
  }
  if (g.template on<STAGE_CHANNELMIXER>()) {
    rgb = pw_channelmixer(rgb, bt_xyz(u.cm_r0), bt_xyz(u.cm_r1), bt_xyz(u.cm_r2),
                          u.chmix_clip > 0.5f, u.chmix_opacity);
  }
  if (g.template on<STAGE_PRIMARIES>()) {
    rgb = float3(bt_dot(bt_xyz(u.pr_r0), rgb), bt_dot(bt_xyz(u.pr_r1), rgb), bt_dot(bt_xyz(u.pr_r2), rgb));
    rgb = bt_max(rgb + bt_xyz(u.primaries_tint) * bt_dot(rgb, float3(0.2627f, 0.6780f, 0.0593f)), 0.0f);
  }
  if (g.template on<STAGE_NEGADOCTOR>()) {
    float3 d = bt_max(bt_xyz(u.neg_dmin) / bt_max(rgb, 1e-5f), 1.0f);
    float3 dens = bt_log10(d) / bt_max(u.neg_dmax, 0.1f);
    float3 pr = bt_pow(bt_max((dens + u.neg_black) * bt_xyz(u.neg_wb), 1e-5f), bt_splat3(u.neg_gamma));
    rgb = bt_clamp(pr / (1.0f + pr), 0.0f, 1.0f);
  }
  if (g.template on<STAGE_RGBLEVELS>()) {
    float3 n = bt_clamp((rgb - bt_xyz(u.lv_black)) / bt_max(bt_xyz(u.lv_white) - bt_xyz(u.lv_black), 1e-5f), 0.0f, 16.0f);
    rgb = bt_pow(bt_max(n, 0.0f), bt_xyz(u.lv_gamma));
  }
  if (g.template on<STAGE_COLOREQUAL>()) {
    rgb = pw_colorequal(rgb, u.ce_threshold, u.ce_smoothing, u.ce_hue_shift,
                        u.ce_sat, u.ce_hue, u.ce_bright, u.ce_opacity);
  }
  if (g.template on<STAGE_COLORBALANCERGB>()) {
    float w = g.template mask_on<BT_HIP_MASK_CB>() ? mask_cb[idx] : u.cb_opacity;
    rgb = pw_colorbalancergb(
        rgb,
        u.cb_shadows_Y, u.cb_shadows_C, u.cb_shadows_H, u.cb_shadows_weight,
        u.cb_midtones_Y, u.cb_midtones_C, u.cb_midtones_H, u.cb_mask_grey,
        u.cb_highlights_Y, u.cb_highlights_C, u.cb_highlights_H, u.cb_highlights_weight,
        u.cb_global_Y, u.cb_global_C, u.cb_global_H,
        u.cb_chroma_sh, u.cb_chroma_mi, u.cb_chroma_hi, u.cb_chroma_gl,
        u.cb_sat_sh, u.cb_sat_mi, u.cb_sat_hi, u.cb_sat_gl,
        u.cb_brill_sh, u.cb_brill_mi, u.cb_brill_hi, u.cb_brill_gl,
        u.cb_vibrance, u.cb_grey_fulcrum, u.cb_contrast, u.cb_hue_rad,
        u.cb_sat_formula, w);
  }
  if (g.template on<STAGE_COLORHARMONIZER>()) {
    float3 c = bt_max(rgb, 0.0f);
    float Y = bt_dot(c, float3(0.2627f, 0.6780f, 0.0593f));
    float a = c.x - 0.5f * (c.y + c.z), b = 0.8660254f * (c.y - c.z);
    float C = sqrt(a * a + b * b), H = atan2(b, a);
    float dh = atan2(sin(u.harm_anchor_rad - H), cos(u.harm_anchor_rad - H));
    float gate = bt_smoothstep(0.0f, bt_max(u.harm_neutral_prot, 0.02f), C / bt_max(Y + 1e-4f, 1e-4f));
    float nH = H + dh * u.harm_pull * gate;
    float na = C * cos(nH), nb = C * sin(nH), dg = nb * 1.1547005f;
    rgb = bt_max(float3(Y + 0.7373f * na - 0.30935f * dg,
                     Y - 0.2627f * na + 0.19065f * dg,
                     Y - 0.2627f * na - 0.80935f * dg), 0.0f);
  }
  if (g.template on<STAGE_MONOCHROME>()) {
    float wr = bt_clamp(0.2627f + 0.004f * u.mono_a, 0.02f, 0.90f);
    float wb = bt_clamp(0.0593f - 0.004f * u.mono_b, 0.02f, 0.90f);
    float wg = bt_max(1.0f - wr - wb, 0.05f);
    rgb = bt_splat3(bt_dot(bt_max(rgb, 0.0f), float3(wr, wg, wb)));
  }
  if (g.template on<STAGE_COLORCONTRAST>()) {
    float Y = bt_dot(rgb, float3(0.2627f, 0.6780f, 0.0593f));
    float3 d = rgb - bt_splat3(Y);
    rgb = bt_max(bt_splat3(Y) + float3(d.x * u.cc_a_steep,
                                 d.y * 0.5f * (u.cc_a_steep + u.cc_b_steep),
                                 d.z * u.cc_b_steep), 0.0f);
  }
  if (g.template on<STAGE_SPLITTONING>()) {
    float Y = bt_clamp(bt_dot(rgb, float3(0.2627f, 0.6780f, 0.0593f)), 0.0f, 1.0f);
    float hi = bt_smoothstep(bt_max(u.split_balance - 0.25f, 0.0f), bt_min(u.split_balance + 0.25f, 1.0f), Y);
    float3 tsh = cb_tint_vec(u.split_sh_s * 0.35f, u.split_sh_h * 360.0f);
    float3 thi = cb_tint_vec(u.split_hi_s * 0.35f, u.split_hi_h * 360.0f);
    rgb = bt_max(rgb + bt_mix(tsh, thi, hi) * (0.25f * Y + 0.05f), 0.0f);
  }
  if (g.template on<STAGE_GRADUATEDND>()) {
    float2 p = uv - float2(0.5f, u.gnd_offset * 0.01f);
    float proj = bt_dot(p, float2(sin(u.gnd_rot_rad), -cos(u.gnd_rot_rad)));
    float span = bt_mix(0.35f, 0.02f, bt_clamp(u.gnd_hardness * 0.01f, 0.0f, 1.0f));
    float g = bt_smoothstep(-span, span, proj);
    rgb *= exp2(-u.gnd_density * g);
  }
  if (g.template on<STAGE_VIGNETTE>()) {
    float2 d = (uv - (bt_splat2(0.5f) + float2(u.vig_cx, u.vig_cy) * 0.5f)) * 2.0f;
    d.x *= bt_max(u.vig_ratio, 0.2f);
    float r = bt_length(d);
    float s0 = bt_max(u.vig_scale * 0.01f, 0.05f);
    float f0 = bt_max(u.vig_falloff * 0.01f, 0.05f);
    float vf = bt_smoothstep(s0, s0 + f0, r);
    rgb *= exp2(u.vig_brightness * vf);
  }
  /// P18 Track B — Programmable Pro Color Engine, scene-referred and strictly
  /// before the view transform (sigmoid/agx/filmicrgb) so every stage rolls off
  /// filmically. Tone curves act in scene-linear; the hue curves, colorslice and
  /// skinuniformity share ONE Oklab evaluation; halation adds its quarter-res
  /// pyramid glow in linear light.
  if (g.template on<STAGE_CURVES_LUMA>() || g.template on<STAGE_CURVES_RGB>()) {
    rgb = pc_eval_curves(rgb, idx, u, pc_lut, pc_mask_curves);
  }
  if (g.template on<STAGE_CURVES_HUE>() || g.template on<STAGE_COLORSLICE>() || g.template on<STAGE_SKINUNIFORMITY>()) {
    rgb = pc_eval_oklab_stages(rgb, idx, u, pc_lut, pc_mask_curves, pc_mask_slice, pc_mask_skin);
  }
  if (g.template on<STAGE_HALATION>()) {
    rgb = pc_eval_halation(rgb, idx, gid, u, pc_hal_q4, pc_bloom_q4, pc_mask_hal);
  }
  if (g.template on<STAGE_SIGMOID>()) {
    rgb = pw_sigmoid(rgb, bt_xyz(u.sig_in0), bt_xyz(u.sig_in1), bt_xyz(u.sig_in2),
                     bt_xyz(u.sig_out0), bt_xyz(u.sig_out1), bt_xyz(u.sig_out2),
                     u.sig_contrast, u.sig_skew, u.sig_white, u.sig_black,
                     u.sig_hue_pres, u.sig_color_proc);
  }
  if (g.template on<STAGE_AGX>()) {
    rgb = pw_agx(rgb, bt_xyz(u.agx_in0), bt_xyz(u.agx_in1), bt_xyz(u.agx_in2),
                 bt_xyz(u.agx_out0), bt_xyz(u.agx_out1), bt_xyz(u.agx_out2),
                 u.agx_black_ev, u.agx_white_ev, u.agx_pivot_x, u.agx_pivot_y,
                 u.agx_contrast, u.agx_toe_p, u.agx_sh_p,
                 u.agx_slope, u.agx_lift, u.agx_brightness, u.agx_sat,
                 u.agx_gamma, u.agx_target_black, u.agx_target_white,
                 u.agx_hue_mix, u.agx_chroma_gain);
  }
  if (g.template on<STAGE_FILMICRGB>()) {
    rgb = pw_filmicrgb(rgb, u.filmic_grey, u.filmic_black_ev, u.filmic_white_ev,
                       u.filmic_contrast, u.filmic_sat, u.filmic_out_pow);
  }
  if (g.template on<STAGE_SPEKTRAFILM>()) {
    float3 c = bt_max(rgb, 0.0f);
    float3 mapped = bt_pow(c / (c + 0.35f), bt_splat3(bt_max(u.spektra_contrast, 0.5f)));
    float lu = bt_dot(mapped, float3(0.2627f, 0.6780f, 0.0593f));
    rgb = bt_max(bt_splat3(lu) + (mapped - bt_splat3(lu)) * u.spektra_sat, 0.0f);
  }
  if (g.template on<STAGE_GRAIN_DITHER>()) {
    rgb = pw_grain_dither(rgb, gid, u.grain_en, u.dither_en,
                          u.grain_strength, u.grain_scale, u.midtones_bias, u.dither_amp);
  }
  return rgb;
}

__device__ __forceinline__ float3 eval_fused_pointwise_stages_dyn(
    float3 rgb, uint idx, uint2 gid, float2 uv, const FusedPointwiseUniforms& u,
    const float* mask_exp, const float* mask_cb,
    const float4* dng_hsm, const float4* dng_look, const float* dng_tc,
    const float* te_map, uint te_w, uint te_h,
    const float* pc_lut, const float* pc_mask_curves, const float* pc_mask_slice, const float* pc_mask_skin,
    const float4* pc_hal_q4, const float4* pc_bloom_q4, const float* pc_mask_hal,
    uint64_t stage_mask, uint32_t mask_bits) {
  return bt_fused_pointwise_stages<true, 0ull, 0u>(
      rgb, idx, gid, uv, u, mask_exp, mask_cb, dng_hsm, dng_look, dng_tc, te_map, te_w, te_h,
      pc_lut, pc_mask_curves, pc_mask_slice, pc_mask_skin, pc_hal_q4, pc_bloom_q4, pc_mask_hal,
      stage_mask, mask_bits);
}

template <uint64_t kStageMask, uint32_t kMaskBits>
__device__ __forceinline__ float3 eval_fused_pointwise_stages(
    float3 rgb, uint idx, uint2 gid, float2 uv, const FusedPointwiseUniforms& u,
    const float* mask_exp, const float* mask_cb,
    const float4* dng_hsm, const float4* dng_look, const float* dng_tc,
    const float* te_map, uint te_w, uint te_h,
    const float* pc_lut, const float* pc_mask_curves, const float* pc_mask_slice, const float* pc_mask_skin,
    const float4* pc_hal_q4, const float4* pc_bloom_q4, const float* pc_mask_hal) {
  return bt_fused_pointwise_stages<false, kStageMask, kMaskBits>(
      rgb, idx, gid, uv, u, mask_exp, mask_cb, dng_hsm, dng_look, dng_tc, te_map, te_w, te_h,
      pc_lut, pc_mask_curves, pc_mask_slice, pc_mask_skin, pc_hal_q4, pc_bloom_q4, pc_mask_hal,
      0ull, 0u);
}

/// =============================================================================
/// Host launch-argument bundle for the fused pointwise entry points.
/// B5 HipEngine fills it once per dispatch instead of threading 17 parameters.
/// =============================================================================
struct BtHipFusedLaunchArgs {
  const float* mask_exp;
  const float* mask_cb;
  unsigned int* audit;
  const bt_float4* dng_hsm;
  const bt_float4* dng_look;
  const float* dng_tc;
  const float* pc_lut;
  const float* pc_mask_curves;
  const float* pc_mask_slice;
  const float* pc_mask_skin;
  bt_float4* pc_hal_q4;
  bt_float4* pc_bloom_q4;
  const float* pc_mask_hal;
  const float* te_map;
  uint32_t te_w;
  uint32_t te_h;
  uint64_t stage_mask;
  /// P31-1 — VRAM surface the fused colorout pack accumulates the 1024-bin scope histogram
  /// into (null when the caller does not want one, in which case the pack skips it).
  unsigned int* scope_hist;
};

