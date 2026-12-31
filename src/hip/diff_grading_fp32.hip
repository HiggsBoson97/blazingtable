// =============================================================================
// Blazingtable — HIP (ROCm, gfx1103 / RDNA3 wave32) pure FP32 differentiable
// inverse-grading kernels.
//
// The 2 kernel entry points of src/metal/diff_grading_fp32.metal, one for one,
// with the same block geometry (32-thread groups, group_count groups) and the
// same IEEE FP32 forward model: WB matrix in camera space -> pw_exposure ->
// pw_colorbalancergb -> monotone luma curve -> colorslice -> skinuniformity ->
// default sRGB output transform. The Metal threadgroup_discard-free reduction
// uses __shared__ memory and __syncthreads().
// =============================================================================

#include "pointwise_math.hip.h"

static constexpr int kDiffParamCount = 19;
static constexpr int kDiffAccCount = 80;
static constexpr int kDiffGroupThreads = 32;

/// ABI: the host block lives in src/core/diff_grader.cpp; this is the same
/// 92-float layout, locked here so host/device drift is a compile error.
struct DiffGradeUniforms {
  uint width;
  uint height;
  uint group_count;
  uint temp_active;
  uint wb_toe;
  float skin_weight;
  float p[kDiffParamCount];
  float eps[kDiffParamCount];
  float hi[kDiffParamCount];
  float wb_cam[9];
  float wb_cam_inv[9];
  float cs_hue_center_rad;
  float cs_hue_range_rad;
  float cs_chroma_min;
  float cs_luma_min;
  float cs_luma_max;
  float cs_falloff;
  float sk_anchor_hue_rad;
  float sk_anchor_chroma;
  float sk_anchor_luma;
  float sk_hue_range_rad;
  float sk_smoothness;
};
static_assert(sizeof(DiffGradeUniforms) == 92 * sizeof(float), "DiffGradeUniforms layout drift");
static_assert(offsetof(DiffGradeUniforms, p) == 6 * sizeof(float) &&
              offsetof(DiffGradeUniforms, cs_hue_center_rad) == 81 * sizeof(float) &&
              offsetof(DiffGradeUniforms, sk_anchor_hue_rad) == 87 * sizeof(float),
              "DiffGradeUniforms field offsets drift");

static constexpr float3 kDiffOutR0 = float3(1.6604910f, -0.5876411f, -0.0728499f);
static constexpr float3 kDiffOutR1 = float3(-0.1245505f, 1.1328999f, -0.0083494f);
static constexpr float3 kDiffOutR2 = float3(-0.0181508f, -0.1005789f, 1.1187297f);
static constexpr float3 kDiffGamutOx0 = float3(0.412390798f, 0.357584327f, 0.180480808f);
static constexpr float3 kDiffGamutOx1 = float3(0.212639034f, 0.715168715f, 0.072192349f);
static constexpr float3 kDiffGamutOx2 = float3(0.019330822f, 0.119194768f, 0.950532138f);
static constexpr float3 kDiffGamutIx0 = float3(3.240969896f, -1.537383080f, -0.498610795f);
static constexpr float3 kDiffGamutIx1 = float3(-0.969243765f, 1.875967503f, 0.041555036f);
static constexpr float3 kDiffGamutIx2 = float3(0.055630069f, -0.203976929f, 1.056971550f);
static constexpr float3 kDiffSrgbToRecR0 = float3(0.6274039f, 0.3292830f, 0.0433131f);
static constexpr float3 kDiffSrgbToRecR1 = float3(0.0690973f, 0.9195404f, 0.0113623f);
static constexpr float3 kDiffSrgbToRecR2 = float3(0.0163914f, 0.0880133f, 0.8955953f);
static constexpr float3 kDiffSrgbToXyzR0 = float3(0.4124564f, 0.3575761f, 0.1804375f);
static constexpr float3 kDiffSrgbToXyzR1 = float3(0.2126729f, 0.7151522f, 0.0721750f);
static constexpr float3 kDiffSrgbToXyzR2 = float3(0.0193339f, 0.1191920f, 0.9503041f);
static constexpr float3 kDiffLumaW = float3(0.2627f, 0.6780f, 0.0593f);
static constexpr float3 kDiffWhiteD65 = float3(0.95047f, 1.00000f, 1.08883f);

// =============================================================================
// Monotone luma curve + DNG toe (exact Metal FP32 expressions)
// =============================================================================
#define DIFF_PSIG_PARAMS \
  float p0, float p1, float p2, float p3, float p4, float p5, float p6, float p7, float p8, \
      float p9, float p10, float p11, float p12, float p13, float p14, float p15, float p16, \
      float p17, float p18
#define DIFF_PSIG_ARGS \
  p0, p1, p2, p3, p4, p5, p6, p7, p8, p9, p10, p11, p12, p13, p14, p15, p16, p17, p18

static __device__ inline void diff_luma_knots(float d1, float d3, float d5, float d7, float* knots) {
  const float o1 = 0.125f + d1;
  const float o3 = 0.375f + d3;
  const float o5 = 0.625f + d5;
  const float o7 = 0.875f + d7;
  knots[0] = 0.0f;
  knots[1] = o1;
  knots[2] = 0.5f * (o1 + o3);
  knots[3] = o3;
  knots[4] = 0.5f * (o3 + o5);
  knots[5] = o5;
  knots[6] = 0.5f * (o5 + o7);
  knots[7] = o7;
  knots[8] = 1.0f;
}

static __device__ inline bool diff_knots_identity(const float* knots) {
  for (int i = 0; i < 9; ++i) {
    if (knots[i] != float(i) * 0.125f) return false;
  }
  return true;
}

static __device__ inline void diff_tone_tangents(const float* y, float* m) {
  float d[8];
  for (int i = 0; i < 8; ++i) d[i] = (y[i + 1] - y[i]) * 8.0f;
  m[0] = d[0];
  m[8] = d[7];
  for (int i = 1; i < 8; ++i) m[i] = (d[i - 1] * d[i] <= 0.0f) ? 0.0f : 0.5f * (d[i - 1] + d[i]);
  for (int i = 0; i < 8; ++i) {
    if (d[i] == 0.0f) { m[i] = 0.0f; m[i + 1] = 0.0f; continue; }
    const float a = m[i] / d[i];
    const float b = m[i + 1] / d[i];
    const float s = a * a + b * b;
    if (s > 9.0f) {
      const float tau = 3.0f / sqrt(s);
      m[i] = tau * a * d[i];
      m[i + 1] = tau * b * d[i];
    }
  }
}

static __device__ inline float diff_hermite_segment(const float* y, const float* m, int k, float t) {
  const float t2 = t * t;
  const float t3 = t2 * t;
  const float h00 = 2.0f * t3 - 3.0f * t2 + 1.0f;
  const float h10 = t3 - 2.0f * t2 + t;
  const float h01 = -2.0f * t3 + 3.0f * t2;
  const float h11 = t3 - t2;
  return h00 * y[k] + h10 * 0.125f * m[k] + h01 * y[k + 1] + h11 * 0.125f * m[k + 1];
}

static __device__ inline float diff_curve_apply(const float* knots, const float* m, float x,
                                                float end_slope) {
  const float v = pc_tone_encode(x);
  float v2;
  if (v <= 1.0f) {
    const float u = v * 8.0f;
    int k = int(floor(u));
    k = bt_clamp(k, 0, 7);
    v2 = diff_hermite_segment(knots, m, k, u - float(k));
  } else {
    v2 = knots[8] + (v - 1.0f) * end_slope;
  }
  return pc_tone_decode(bt_max(v2, 0.0f));
}

static __device__ __attribute__((always_inline)) inline float3 diff_dng_toe(float3 v) {
  const float k = 0.016f;
  const float a = 0.004f;
  const float s = (0.18f + 0.016f) / (0.18f + 0.004f);
  const float3 p = bt_max(v, 0.0f);
  const float3 toe = s * p * (p + a) / (p + k);
  const float3 w = bt_smoothstep(0.18f, 0.55f, p);
  return bt_mix(toe, p, w);
}

static __device__ __attribute__((always_inline)) inline float3 diff_dng_inv_toe(float3 v) {
  float3 x = bt_max(v, 0.0f);
  for (int i = 0; i < 6; ++i) {
    const float h = 1e-3f;
    const float3 f0 = diff_dng_toe(x) - v;
    const float3 f1 = diff_dng_toe(x + bt_splat3(h)) - v;
    const float3 d = bt_max((f1 - f0) / h, bt_splat3(1e-3f));
    x = bt_max(x - f0 / d, 0.0f);
  }
  return x;
}

// =============================================================================
// Forward model: the engine's own scene-linear math (pointwise_math.hip.h)
// =============================================================================
static __device__ __attribute__((always_inline)) inline float3 diff_forward_scene(float3 src, const DiffGradeUniforms& u,
                                                   DIFF_PSIG_PARAMS) {
  float3 scene = bt_max(src, 0.0f);
  if (u.temp_active != 0u) {
    const float3 flat = (u.wb_toe != 0u) ? diff_dng_inv_toe(scene) : scene;
    const float3 cam = float3(bt_dot(float3(u.wb_cam_inv[0], u.wb_cam_inv[1], u.wb_cam_inv[2]), flat),
                              bt_dot(float3(u.wb_cam_inv[3], u.wb_cam_inv[4], u.wb_cam_inv[5]), flat),
                              bt_dot(float3(u.wb_cam_inv[6], u.wb_cam_inv[7], u.wb_cam_inv[8]), flat));
    const float gr = exp2(p1);
    const float gb = exp2(p2);
    const float3 scaled = float3(cam.x * gr, cam.y, cam.z * gb);
    const float3 out = float3(bt_dot(float3(u.wb_cam[0], u.wb_cam[1], u.wb_cam[2]), scaled),
                              bt_dot(float3(u.wb_cam[3], u.wb_cam[4], u.wb_cam[5]), scaled),
                              bt_dot(float3(u.wb_cam[6], u.wb_cam[7], u.wb_cam[8]), scaled));
    scene = (u.wb_toe != 0u) ? diff_dng_toe(out) : out;
  }
  scene = pw_exposure(scene, 0.0f, exp2(p0), 24u, 1.0f);
  scene = pw_colorbalancergb(scene,
                             0.0f, 0.0f, 0.0f, 1.0f,
                             0.0f, 0.0f, 0.0f, 0.1845f,
                             0.0f, 0.0f, 0.0f, 1.0f,
                             p3, p4, p5,
                             0.0f, 0.0f, 0.0f, 0.0f,
                             0.0f, 0.0f, 0.0f, p6,
                             0.0f, 0.0f, 0.0f, 0.0f,
                             0.0f, 0.1845f, p7, 0.0f, 1u, 1.0f);
  float knots[9];
  diff_luma_knots(p15, p16, p17, p18, knots);
  if (!diff_knots_identity(knots)) {
    float m[9];
    diff_tone_tangents(knots, m);
    const float Y = bt_max(bt_dot(scene, kDiffLumaW), 1e-6f);
    const float Y2 = bt_max(diff_curve_apply(knots, m, Y, m[8]), 0.0f);
    scene = scene * (Y2 / Y);
  }
  const bool slice_on = (p8 != 0.0f || p9 != 0.0f || p10 != 0.0f || p11 != 0.0f);
  const bool skin_on = (p12 != 0.0f || p13 != 0.0f || p14 != 0.0f);
  if (slice_on || skin_on) {
    const float3 lab = oklab_from_linear(bt_max(scene, 1e-9f));
    float L = lab.x;
    float C = bt_length2(bt_yz(lab));
    float h = atan2(lab.z, lab.y);
    bool touched = false;
    if (slice_on) {
      const float dHue = bt_abs(pc_wrap_pi(h - u.cs_hue_center_rad));
      const float hr = bt_max(u.cs_hue_range_rad, 0.02f);
      const float fo = bt_clamp(u.cs_falloff, 0.05f, 1.0f);
      const float wHue = 1.0f - bt_smoothstep(hr * (1.0f - fo), hr, dHue);
      const float wChroma = bt_smoothstep(u.cs_chroma_min * 0.5f, u.cs_chroma_min * 1.5f + 0.005f, C);
      const float edge = bt_clamp(0.08f * fo + 0.01f, 0.01f, 0.30f);
      const float wLuma = bt_smoothstep(u.cs_luma_min - edge, u.cs_luma_min + edge, L) *
                          (1.0f - bt_smoothstep(u.cs_luma_max - edge, u.cs_luma_max + edge, L));
      const float w = wHue * wChroma * wLuma;
      if (w > 1e-6f) {
        h += p8 * 0.017453292519943295f * w;
        C *= bt_max(1.0f + p9 * w, 0.0f);
        L *= exp2(p10 * w);
        const float Cnorm = bt_clamp(C / 0.25f, 0.0f, 1.0f);
        const float dens = p11 * w;
        L *= exp(-1.6f * dens * Cnorm);
        C *= (1.0f + 0.35f * dens * Cnorm);
        touched = true;
      }
    }
    if (skin_on) {
      const float dh_anchor = pc_wrap_pi(u.sk_anchor_hue_rad - h);
      const float dHue = bt_abs(dh_anchor);
      const float hr = bt_max(u.sk_hue_range_rad, 0.02f);
      const float soft = bt_clamp(u.sk_smoothness, 0.0f, 1.0f);
      const float wHue = 1.0f - bt_smoothstep(hr * (1.0f - soft), hr, dHue);
      const float wChroma = bt_smoothstep(0.004f, 0.02f, C);
      const float w = wHue * wChroma;
      if (w > 1e-6f) {
        h += dh_anchor * bt_clamp(p12, 0.0f, 1.0f) * w;
        C = bt_max(bt_mix(C, bt_max(u.sk_anchor_chroma, 0.0f), bt_clamp(p13, 0.0f, 1.0f) * w), 0.0f);
        const float ul = bt_clamp(p14, 0.0f, 1.0f) * w;
        if (ul > 1e-6f) {
          const float anchor = bt_max(u.sk_anchor_luma, 1e-3f);
          const float ratio = bt_max(L, 1e-3f) / anchor;
          L = anchor * bt_pow(ratio, 1.0f - ul);
        }
        touched = true;
      }
    }
    if (touched) {
      C = bt_max(C, 0.0f);
      L = bt_clamp(L, 0.0f, 4.0f);
      scene = bt_max(linear_from_oklab(float3(L, C * cos(h), C * sin(h))), 0.0f);
    }
  }
  return scene;
}

static __device__ __attribute__((always_inline)) inline float diff_srgb_eotf(float c) {
  c = bt_clamp(c, 0.0f, 1.0f);
  return (c <= 0.04045f) ? (c / 12.92f) : bt_pow((c + 0.055f) / 1.055f, 2.4f);
}

static __device__ __attribute__((always_inline)) inline float3 diff_display_to_oklab(float3 d) {
  const float3 lin = float3(diff_srgb_eotf(d.x), diff_srgb_eotf(d.y), diff_srgb_eotf(d.z));
  const float3 rec = float3(bt_dot(kDiffSrgbToRecR0, lin), bt_dot(kDiffSrgbToRecR1, lin),
                            bt_dot(kDiffSrgbToRecR2, lin));
  return oklab_from_linear(bt_max(rec, 1e-9f));
}

static __device__ __attribute__((always_inline)) inline float3 diff_forward_oklab(float3 src, const DiffGradeUniforms& u,
                                                   DIFF_PSIG_PARAMS) {
  const float3 scene = diff_forward_scene(src, u, DIFF_PSIG_ARGS);
  const float3 out = float3(bt_dot(kDiffOutR0, scene), bt_dot(kDiffOutR1, scene),
                            bt_dot(kDiffOutR2, scene));
  const float3 srgb = bt_clamp(gamut_compress_out(out, kDiffGamutOx0, kDiffGamutOx1, kDiffGamutOx2,
                                                  kDiffGamutIx0, kDiffGamutIx1, kDiffGamutIx2),
                               0.0f, 1.0f);
  const float3 rec = float3(bt_dot(kDiffSrgbToRecR0, srgb), bt_dot(kDiffSrgbToRecR1, srgb),
                            bt_dot(kDiffSrgbToRecR2, srgb));
  return oklab_from_linear(bt_max(rec, 1e-9f));
}

static __device__ __attribute__((always_inline)) inline float diff_skin_gate(float3 ref_lab) {
  const float C = bt_length2(bt_yz(ref_lab));
  if (!(C > 0.008f)) return 0.0f;
  const float h = atan2(ref_lab.z, ref_lab.y);
  const float ad = bt_abs(pc_wrap_pi(h - 0.73303829f));
  const float wHue = 1.0f - bt_smoothstep(0.20943951f, 0.55850536f, ad);
  const float wChroma = bt_smoothstep(0.010f, 0.032f, C);
  const float L = ref_lab.x;
  const float wLuma = bt_smoothstep(0.25f, 0.42f, L) * (1.0f - bt_smoothstep(0.80f, 0.95f, L));
  return wHue * wChroma * wLuma;
}

static __device__ __attribute__((always_inline)) inline float3 diff_cielab_from_display(float3 d) {
  const float3 lin = float3(diff_srgb_eotf(d.x), diff_srgb_eotf(d.y), diff_srgb_eotf(d.z));
  const float3 xyz = float3(bt_dot(kDiffSrgbToXyzR0, lin), bt_dot(kDiffSrgbToXyzR1, lin),
                            bt_dot(kDiffSrgbToXyzR2, lin));
  const float3 t = xyz / kDiffWhiteD65;
  float3 f;
  f.x = (t.x > 0.008856451679f) ? bt_pow(t.x, 0.33333333333333331f)
                                : (7.787037037037035f * t.x + 0.13793103448275862f);
  f.y = (t.y > 0.008856451679f) ? bt_pow(t.y, 0.33333333333333331f)
                                : (7.787037037037035f * t.y + 0.13793103448275862f);
  f.z = (t.z > 0.008856451679f) ? bt_pow(t.z, 0.33333333333333331f)
                                : (7.787037037037035f * t.z + 0.13793103448275862f);
  return float3(116.0f * f.y - 16.0f, 500.0f * (f.x - f.y), 200.0f * (f.y - f.z));
}

static __device__ __forceinline__ float diff_deg(float rad) {
  return rad * 57.29577951308232f;
}

static __device__ __forceinline__ float diff_rad(float deg) {
  return deg * 0.017453292519943295f;
}

/// Exact CIEDE2000 (Sharma 2005) between two CIELAB triples.
static __device__ __attribute__((always_inline)) inline float diff_de2000(float3 lab1, float3 lab2) {
  const float L1 = lab1.x, a1 = lab1.y, b1 = lab1.z;
  const float L2 = lab2.x, a2 = lab2.y, b2 = lab2.z;
  const float C1 = sqrt(a1 * a1 + b1 * b1);
  const float C2 = sqrt(a2 * a2 + b2 * b2);
  const float cbar = 0.5f * (C1 + C2);
  const float cbar7 = bt_pow(cbar, 7.0f);
  const float k25_7 = 6103515625.0f;
  const float G = 0.5f * (1.0f - sqrt(cbar7 / (cbar7 + k25_7)));
  const float ap1 = (1.0f + G) * a1;
  const float ap2 = (1.0f + G) * a2;
  const float Cp1 = bt_max(sqrt(ap1 * ap1 + b1 * b1), 1e-6f);
  const float Cp2 = bt_max(sqrt(ap2 * ap2 + b2 * b2), 1e-6f);
  float hp1 = (b1 == 0.0f && ap1 == 0.0f) ? 0.0f : diff_deg(atan2(b1, ap1));
  if (hp1 < 0.0f) hp1 += 360.0f;
  float hp2 = (b2 == 0.0f && ap2 == 0.0f) ? 0.0f : diff_deg(atan2(b2, ap2));
  if (hp2 < 0.0f) hp2 += 360.0f;
  const float dLp = L2 - L1;
  const float dCp = Cp2 - Cp1;
  float dhp = 0.0f;
  const float cprod = Cp1 * Cp2;
  if (cprod != 0.0f) {
    if (bt_abs(hp2 - hp1) <= 180.0f) dhp = hp2 - hp1;
    else if (hp2 - hp1 > 180.0f) dhp = hp2 - hp1 - 360.0f;
    else dhp = hp2 - hp1 + 360.0f;
  }
  const float dHp = 2.0f * sqrt(cprod) * sin(diff_rad(dhp * 0.5f));
  const float Lbp = 0.5f * (L1 + L2);
  const float Cbp = 0.5f * (Cp1 + Cp2);
  float hbp = hp1 + hp2;
  if (cprod != 0.0f) {
    if (bt_abs(hp1 - hp2) <= 180.0f) hbp = 0.5f * (hp1 + hp2);
    else if (hp1 + hp2 < 360.0f) hbp = 0.5f * (hp1 + hp2 + 360.0f);
    else hbp = 0.5f * (hp1 + hp2 - 360.0f);
  }
  const float T = 1.0f - 0.17f * cos(diff_rad(hbp - 30.0f)) +
                  0.24f * cos(diff_rad(2.0f * hbp)) +
                  0.32f * cos(diff_rad(3.0f * hbp + 6.0f)) -
                  0.20f * cos(diff_rad(4.0f * hbp - 63.0f));
  const float dtheta = 30.0f * exp(-bt_pow((hbp - 275.0f) / 25.0f, 2.0f));
  const float Cbp7 = bt_pow(Cbp, 7.0f);
  const float RC = 2.0f * sqrt(Cbp7 / (Cbp7 + k25_7));
  const float SL = 1.0f + (0.015f * (Lbp - 50.0f) * (Lbp - 50.0f)) /
                              sqrt(20.0f + (Lbp - 50.0f) * (Lbp - 50.0f));
  const float SC = 1.0f + 0.045f * Cbp;
  const float SH = 1.0f + 0.015f * Cbp * T;
  const float RT = -sin(diff_rad(2.0f * dtheta)) * RC;
  const float tl = dLp / SL;
  const float tc = dCp / SC;
  const float th = dHp / SH;
  return sqrt(bt_max(tl * tl + tc * tc + th * th + RT * tc * th, 0.0f));
}

// =============================================================================
// 1. Per-pixel loss + Jacobian partials, reduced per 32-thread group.
// =============================================================================
extern "C" __global__ void diff_loss_grad_f4(const float4* src_lin, const float4* ref_display,
                                             float* partials, DiffGradeUniforms u) {
  const uint lid = threadIdx.x;
  const uint tgid = blockIdx.x;
  const uint idx = tgid * uint(kDiffGroupThreads) + lid;
  const int kGAll = 0;
  const int kHAll = kDiffParamCount;
  const int kGSkin = 2 * kDiffParamCount;
  const int kHSkin = 3 * kDiffParamCount;
  const int kLossAll = kDiffAccCount - 4;
  const int kLossSkin = kDiffAccCount - 3;
  const int kGateSum = kDiffAccCount - 2;
  // WHY: the loss accumulators live straight in the shared reduction workspace and the 19
  // WHY: finite-difference parameter copies are passed as scalar arguments: the private
  // WHY: acc[80] plus p0/pp arrays this used to need cost 480 B of private segment per lane.
  __shared__ float tg[kDiffGroupThreads][kDiffAccCount];
  for (int a = 0; a < kDiffAccCount; ++a) tg[lid][a] = 0.0f;
  const uint npx = u.width * u.height;
  if (idx < npx) {
    const float3 src = bt_xyz(src_lin[idx]);
    const float3 ref_disp = bt_clamp(bt_xyz(ref_display[idx]), 0.0f, 1.0f);
    const float3 ref_lab = diff_display_to_oklab(ref_disp);
    const float gate = diff_skin_gate(ref_lab);
    const float p0 = u.p[0];
    const float p1 = u.p[1];
    const float p2 = u.p[2];
    const float p3 = u.p[3];
    const float p4 = u.p[4];
    const float p5 = u.p[5];
    const float p6 = u.p[6];
    const float p7 = u.p[7];
    const float p8 = u.p[8];
    const float p9 = u.p[9];
    const float p10 = u.p[10];
    const float p11 = u.p[11];
    const float p12 = u.p[12];
    const float p13 = u.p[13];
    const float p14 = u.p[14];
    const float p15 = u.p[15];
    const float p16 = u.p[16];
    const float p17 = u.p[17];
    const float p18 = u.p[18];
    const float3 lab_base = diff_forward_oklab(src, u, DIFF_PSIG_ARGS);
    float3 r = lab_base - ref_lab;
    float e2 = r.x * r.x + r.y * r.y + r.z * r.z;
    if (!isfinite(e2)) {
      e2 = 0.0f;
      r = bt_splat3(0.0f);
    }
    tg[lid][kLossAll] = e2;
    tg[lid][kLossSkin] = gate * e2;
    tg[lid][kGateSum] = gate;
    for (int k = 0; k < kDiffParamCount; ++k) {
      const float eps = u.eps[k];
      if (!(eps > 0.0f)) continue;
      const float pk = u.p[k];
      const float dir = (pk + eps <= u.hi[k]) ? eps : -eps;
      const float nv = pk + dir;
      const float3 lab_k = diff_forward_oklab(
          src, u,
          (k == 0) ? nv : p0,
          (k == 1) ? nv : p1,
          (k == 2) ? nv : p2,
          (k == 3) ? nv : p3,
          (k == 4) ? nv : p4,
          (k == 5) ? nv : p5,
          (k == 6) ? nv : p6,
          (k == 7) ? nv : p7,
          (k == 8) ? nv : p8,
          (k == 9) ? nv : p9,
          (k == 10) ? nv : p10,
          (k == 11) ? nv : p11,
          (k == 12) ? nv : p12,
          (k == 13) ? nv : p13,
          (k == 14) ? nv : p14,
          (k == 15) ? nv : p15,
          (k == 16) ? nv : p16,
          (k == 17) ? nv : p17,
          (k == 18) ? nv : p18);
      float3 jac = (lab_k - lab_base) / dir;
      if (!(isfinite(jac.x) && isfinite(jac.y) && isfinite(jac.z))) jac = bt_splat3(0.0f);
      const float gr = bt_dot(r, jac);
      const float hk = bt_dot(jac, jac);
      tg[lid][kGAll + k] = gr;
      tg[lid][kHAll + k] = hk;
      tg[lid][kGSkin + k] = gate * gr;
      tg[lid][kHSkin + k] = gate * hk;
    }
  }
  __syncthreads();
  for (uint c = lid; c < uint(kDiffAccCount); c += uint(kDiffGroupThreads)) {
    float s = 0.0f;
    for (int j = 0; j < kDiffGroupThreads; ++j) s += tg[j][c];
    partials[tgid * uint(kDiffAccCount) + c] = s;
  }
}

// =============================================================================
// 2. Per-pixel dE2000 metric accumulators, reduced per 32-thread group.
// =============================================================================
extern "C" __global__ void diff_de00_metric_f4(const float4* cand_display,
                                               const float4* ref_display, float* partials,
                                               DiffGradeUniforms u) {
  const uint lid = threadIdx.x;
  const uint tgid = blockIdx.x;
  const uint idx = tgid * uint(kDiffGroupThreads) + lid;
  const uint npx = u.width * u.height;
  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f;
  if (idx < npx) {
    const float3 cd = bt_clamp(bt_xyz(cand_display[idx]), 0.0f, 1.0f);
    const float3 rd = bt_clamp(bt_xyz(ref_display[idx]), 0.0f, 1.0f);
    float de = diff_de2000(diff_cielab_from_display(cd), diff_cielab_from_display(rd));
    if (!isfinite(de)) de = 0.0f;
    const float gate = diff_skin_gate(diff_display_to_oklab(rd));
    a0 = de;
    a1 = gate * de;
    a2 = gate;
    a3 = 1.0f;
    a4 = (gate >= 0.5f) ? 1.0f : 0.0f;
  }
  __shared__ float tg[kDiffGroupThreads][5];
  tg[lid][0] = a0;
  tg[lid][1] = a1;
  tg[lid][2] = a2;
  tg[lid][3] = a3;
  tg[lid][4] = a4;
  __syncthreads();
  for (uint c = lid; c < 5u; c += uint(kDiffGroupThreads)) {
    float s = 0.0f;
    for (int j = 0; j < kDiffGroupThreads; ++j) s += tg[j][c];
    partials[tgid * 5u + c] = s;
  }
}

// =============================================================================
// Thin extern "C" host launchers: one 32-thread group per group_count groups,
// exactly the Metal dispatchThreadgroups(groups, 1, 1) x 32 geometry.
// =============================================================================
#ifndef __HIP_DEVICE_COMPILE__

extern "C" int bt_hip_launch_diff_loss_grad_f4(const float4* src_lin, const float4* ref_display,
                                               float* partials, const DiffGradeUniforms* u,
                                               hipStream_t stream) {
  if (!u) return int(hipErrorInvalidValue);
  if (u->width == 0u || u->height == 0u || u->group_count == 0u) return int(hipSuccess);
  hipLaunchKernelGGL(diff_loss_grad_f4, dim3(u->group_count, 1u, 1u),
                     dim3(uint32_t(kDiffGroupThreads), 1u, 1u), 0, stream,
                     src_lin, ref_display, partials, *u);
  return int(hipGetLastError());
}

extern "C" int bt_hip_launch_diff_de00_metric_f4(const float4* cand_display,
                                                 const float4* ref_display, float* partials,
                                                 const DiffGradeUniforms* u, hipStream_t stream) {
  if (!u) return int(hipErrorInvalidValue);
  if (u->width == 0u || u->height == 0u || u->group_count == 0u) return int(hipSuccess);
  hipLaunchKernelGGL(diff_de00_metric_f4, dim3(u->group_count, 1u, 1u),
                     dim3(uint32_t(kDiffGroupThreads), 1u, 1u), 0, stream,
                     cand_display, ref_display, partials, *u);
  return int(hipGetLastError());
}

#endif  // __HIP_DEVICE_COMPILE__
