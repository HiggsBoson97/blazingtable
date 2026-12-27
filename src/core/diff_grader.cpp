#include "core/diff_grader.h"

#include "core/btgrade_codec.h"
#include "core/module_catalog.h"
#include "core/time_util.h"
#include "metal/metal_engine.h"

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

namespace bt {
namespace {

constexpr int kP = kInverseGradeParamCount;
constexpr uint32_t kGroupThreads = 32;
constexpr int kAccCount = 80;
constexpr int kMetricAccCount = 5;

constexpr float kAnalysisHueCenterDeg = 42.0f;
constexpr float kAnalysisHueRangeDeg = 60.0f;
constexpr float kAnalysisChromaMin = 0.02f;
constexpr float kAnalysisFalloff = 0.35f;
constexpr float kAnalysisSkinAnchorChroma = 0.085f;
constexpr float kAnalysisSkinAnchorLuma = 0.62f;
constexpr float kAnalysisSkinHueRangeDeg = 32.0f;
constexpr float kAnalysisSkinSmoothness = 0.35f;

/// ABI-locked host/device uniform block; the kernel file declares the same layout.
struct DiffGradeUniforms {
  uint32_t width;
  uint32_t height;
  uint32_t group_count;
  uint32_t temp_active;
  uint32_t wb_toe;
  float skin_weight;
  float p[kP];
  float eps[kP];
  float hi[kP];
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

struct ParamSpec {
  float lo = 0.0f;
  float hi = 0.0f;
  float eps = 0.0f;
  float scale = 1.0f;   // natural step unit used to normalize L-BFGS coordinates
  float reg = 1.0f;
};

float to_rad(float deg) { return deg * 3.14159265358979323846f / 180.0f; }

void sanitize(std::vector<float>& buf) {
  for (float& v : buf) {
    if (!std::isfinite(v)) v = 0.0f;
  }
}

bool mat3_inv(const float m[9], float inv[9]) {
  const double a = m[0], b = m[1], c = m[2], d = m[3], e = m[4], f = m[5], g = m[6], h = m[7], i = m[8];
  const double det = a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g);
  if (std::fabs(det) < 1e-14) return false;
  const double id = 1.0 / det;
  inv[0] = float((e * i - f * h) * id);
  inv[1] = float((c * h - b * i) * id);
  inv[2] = float((b * f - c * e) * id);
  inv[3] = float((f * g - d * i) * id);
  inv[4] = float((a * i - c * g) * id);
  inv[5] = float((c * d - a * f) * id);
  inv[6] = float((d * h - e * g) * id);
  inv[7] = float((b * g - a * h) * id);
  inv[8] = float((a * e - b * d) * id);
  return true;
}

/// Renders the neutral scene-linear Rec2020 analysis frame (post-colorin, pre-grade).
/// WHY: the engine copies the working buffer into its HDR-linear slot right after
/// colorin/exposure/colorbalancergb and before the Pro Color and view transforms,
/// so reading that slot gives the exact pre-grade scene-linear source without a
/// second decoder or an approximation of the RAW ladder.
bool render_scene_linear(MetalEngine& eng, const PipeState& state, uint32_t vw, uint32_t vh,
                         std::vector<float>& out, uint32_t& ow, uint32_t& oh, std::string& err) {
  PipeState st = state;
  st.enable_fusion = true;
  st.colorout.hdr_gainmap = true;
  PipeStats stats{};
  std::string e;
  if (!eng.process(st, vw, vh, false, stats, e)) {
    err = e;
    return false;
  }
  const float* px = eng.linear_hdr_pixels();
  ow = eng.output_width();
  oh = eng.output_height();
  if (!px || ow == 0 || oh == 0) {
    err = "scene-linear analysis buffer unavailable";
    return false;
  }
  out.assign(size_t(ow) * size_t(oh) * 4, 0.0f);
  std::memcpy(out.data(), px, out.size() * sizeof(float));
  sanitize(out);
  return true;
}

/// Renders the default sRGB 16-bit display frame at analysis resolution.
bool render_display(MetalEngine& eng, const PipeState& state, uint32_t vw, uint32_t vh,
                    uint32_t target_w, uint32_t target_h, std::vector<float>& out, std::string& err) {
  PipeStats stats{};
  std::string e;
  if (!eng.process(state, vw, vh, true, stats, e)) {
    err = e;
    return false;
  }
  const void* raw = eng.output_pixels();
  const uint32_t pw = eng.output_width();
  const uint32_t ph = eng.output_height();
  if (!raw || pw == 0 || ph == 0) {
    err = "display analysis buffer unavailable";
    return false;
  }
  const uint16_t* px = static_cast<const uint16_t*>(raw);
  std::vector<float> src(size_t(pw) * size_t(ph) * 4, 0.0f);
  for (size_t i = 0; i < size_t(pw) * size_t(ph); ++i) {
    src[i * 4 + 0] = float(px[i * 4 + 0]) / 65535.0f;
    src[i * 4 + 1] = float(px[i * 4 + 1]) / 65535.0f;
    src[i * 4 + 2] = float(px[i * 4 + 2]) / 65535.0f;
    src[i * 4 + 3] = 1.0f;
  }
  sanitize(src);
  if (pw == target_w && ph == target_h) {
    out.swap(src);
    return true;
  }
  out.assign(size_t(target_w) * size_t(target_h) * 4, 0.0f);
  for (uint32_t y = 0; y < target_h; ++y) {
    const float fy = (float(y) + 0.5f) * float(ph) / float(target_h) - 0.5f;
    int y0 = int(std::floor(fy));
    const float ty = fy - float(y0);
    y0 = std::clamp(y0, 0, int(ph) - 1);
    const int y1 = std::min(y0 + 1, int(ph) - 1);
    for (uint32_t x = 0; x < target_w; ++x) {
      const float fx = (float(x) + 0.5f) * float(pw) / float(target_w) - 0.5f;
      int x0 = int(std::floor(fx));
      const float tx = fx - float(x0);
      x0 = std::clamp(x0, 0, int(pw) - 1);
      const int x1 = std::min(x0 + 1, int(pw) - 1);
      const size_t o = (size_t(y) * target_w + x) * 4;
      for (int c = 0; c < 3; ++c) {
        const float v00 = src[(size_t(y0) * pw + size_t(x0)) * 4 + c];
        const float v10 = src[(size_t(y0) * pw + size_t(x1)) * 4 + c];
        const float v01 = src[(size_t(y1) * pw + size_t(x0)) * 4 + c];
        const float v11 = src[(size_t(y1) * pw + size_t(x1)) * 4 + c];
        const float top = v00 + (v10 - v00) * tx;
        const float bot = v01 + (v11 - v01) * tx;
        out[o + c] = top + (bot - top) * ty;
      }
      out[o + 3] = 1.0f;
    }
  }
  return true;
}

void build_param_specs(const InverseGradeOptions& o, bool temp_active, ParamSpec spec[kP], float init[kP]) {
  for (int k = 0; k < kP; ++k) spec[k] = ParamSpec{};
  spec[0] = ParamSpec{-2.5f, 2.5f, 0.01f, 1.0f, 1.0f};
  if (temp_active) {
    spec[1] = ParamSpec{-1.0f, 1.0f, 0.01f, 0.25f, 1.0f};
    spec[2] = ParamSpec{-1.0f, 1.0f, 0.01f, 0.25f, 1.0f};
  }
  spec[3] = ParamSpec{-0.45f, 0.45f, 0.004f, 0.12f, 1.0f};
  spec[4] = ParamSpec{0.0f, 0.30f, 0.004f, 0.08f, 1.0f};
  spec[5] = ParamSpec{0.0f, 360.0f, 1.0f, 30.0f, 0.25f};
  spec[6] = ParamSpec{-0.6f, 0.8f, 0.01f, 0.2f, 1.0f};
  spec[7] = ParamSpec{-0.45f, 0.6f, 0.008f, 0.15f, 1.0f};
  if (o.solve_colorslice) {
    spec[8] = ParamSpec{-45.0f, 45.0f, 0.4f, 8.0f, 1.0f};
    spec[9] = ParamSpec{-0.8f, 0.8f, 0.01f, 0.25f, 1.0f};
    spec[10] = ParamSpec{-0.6f, 0.6f, 0.01f, 0.2f, 1.0f};
    spec[11] = ParamSpec{-0.8f, 0.8f, 0.01f, 0.25f, 1.0f};
  }
  if (o.solve_skinuniformity) {
    spec[12] = ParamSpec{0.0f, 1.0f, 0.01f, 0.25f, 1.0f};
    spec[13] = ParamSpec{0.0f, 1.0f, 0.01f, 0.25f, 1.0f};
    spec[14] = ParamSpec{0.0f, 1.0f, 0.01f, 0.25f, 1.0f};
  }
  if (o.solve_curves) {
    spec[15] = ParamSpec{-0.10f, 0.10f, 0.002f, 0.03f, 1.0f};
    spec[16] = ParamSpec{-0.10f, 0.10f, 0.002f, 0.03f, 1.0f};
    spec[17] = ParamSpec{-0.10f, 0.10f, 0.002f, 0.03f, 1.0f};
    spec[18] = ParamSpec{-0.10f, 0.10f, 0.002f, 0.03f, 1.0f};
  }
  for (int k = 0; k < kP; ++k) init[k] = 0.0f;
}

/// Same odd-knot luma parameterization as the kernel: the four odd knots move
/// inside a monotone-safe band and the even knots sit at their neighbour mean.
void luma_knots_host(float d1, float d3, float d5, float d7, float knots[9]) {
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

std::string fmt_num(float v) {
  if (!std::isfinite(v)) v = 0.0f;
  if (std::fabs(v) < 1e-5f) v = 0.0f;
  char buf[32];
  std::snprintf(buf, sizeof(buf), "%.9g", double(v));
  return std::string(buf);
}

std::string build_ops_json(const float p[kP], bool temp_active, float wb0_r, float wb0_b) {
  std::ostringstream os;
  os << "{\"ops\":[";
  bool first = true;
  auto sep = [&]() {
    if (!first) os << ",";
    first = false;
  };
  const float gr = std::exp2(p[1]);
  const float gb = std::exp2(p[2]);
  if (temp_active && (std::fabs(gr - 1.0f) > 1e-4f || std::fabs(gb - 1.0f) > 1e-4f)) {
    sep();
    os << "{\"op\":\"temperature\",\"enabled\":true,\"params\":{\"red\":" << fmt_num(wb0_r * gr)
       << ",\"green\":1,\"blue\":" << fmt_num(wb0_b * gb) << "}}";
  }
  sep();
  os << "{\"op\":\"exposure\",\"enabled\":true,\"params\":{\"exposure\":" << fmt_num(p[0])
     << ",\"black\":0}}";
  if (std::fabs(p[3]) > 1e-5f || p[4] > 1e-5f || std::fabs(p[6]) > 1e-5f || std::fabs(p[7]) > 1e-5f) {
    sep();
    os << "{\"op\":\"colorbalancergb\",\"enabled\":true,\"params\":{\"global_Y\":" << fmt_num(p[3])
       << ",\"global_C\":" << fmt_num(std::max(p[4], 0.0f)) << ",\"global_H\":" << fmt_num(p[5])
       << ",\"saturation_global\":" << fmt_num(p[6]) << ",\"contrast\":" << fmt_num(p[7]) << "}}";
  }
  float knots[9];
  luma_knots_host(p[15], p[16], p[17], p[18], knots);
  bool curve_active = false;
  for (int i = 0; i < 9; ++i) {
    if (knots[i] != float(i) * 0.125f) curve_active = true;
  }
  if (curve_active) {
    sep();
    os << "{\"op\":\"curves\",\"enabled\":true,\"params\":{\"luma\":[";
    for (int i = 0; i < 9; ++i) os << (i ? "," : "") << fmt_num(knots[i]);
    os << "]}}";
  }
  if (std::fabs(p[8]) > 1e-4f || std::fabs(p[9]) > 1e-4f || std::fabs(p[10]) > 1e-4f ||
      std::fabs(p[11]) > 1e-4f) {
    sep();
    os << "{\"op\":\"colorslice\",\"enabled\":true,\"params\":{\"hue_shift\":" << fmt_num(p[8])
       << ",\"sat_shift\":" << fmt_num(p[9]) << ",\"luma_shift\":" << fmt_num(p[10])
       << ",\"density\":" << fmt_num(p[11])
       << ",\"hue_center\":42,\"hue_range\":60,\"chroma_min\":0.02,\"luma_min\":0,\"luma_max\":1,\"falloff\":0.35}}";
  }
  if (p[12] > 1e-4f || p[13] > 1e-4f || p[14] > 1e-4f) {
    sep();
    os << "{\"op\":\"skinuniformity\",\"enabled\":true,\"params\":{\"hue_uniformity\":"
       << fmt_num(p[12]) << ",\"chroma_uniformity\":" << fmt_num(p[13])
       << ",\"luma_uniformity\":" << fmt_num(p[14])
       << ",\"smoothness\":0.35,\"anchor_hue\":42,\"anchor_chroma\":0.085,\"anchor_luma\":0.62,\"hue_range\":32}}";
  }
  os << "]}";
  return os.str();
}

bool dispatch_loss(id<MTLCommandQueue> q, id<MTLComputePipelineState> pso,
                   id<MTLBuffer> buf_src, id<MTLBuffer> buf_ref, id<MTLBuffer> buf_part,
                   const DiffGradeUniforms& u, uint32_t groups, float* out_acc, std::string& err) {
  id<MTLCommandBuffer> cb = [q commandBuffer];
  if (!cb) {
    err = "inverse-grade command buffer unavailable";
    return false;
  }
  id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
  [enc setComputePipelineState:pso];
  [enc setBuffer:buf_src offset:0 atIndex:0];
  [enc setBuffer:buf_ref offset:0 atIndex:1];
  [enc setBuffer:buf_part offset:0 atIndex:2];
  [enc setBytes:&u length:sizeof(DiffGradeUniforms) atIndex:3];
  [enc dispatchThreadgroups:MTLSizeMake(groups, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(kGroupThreads, 1, 1)];
  [enc endEncoding];
  [cb commit];
  [cb waitUntilCompleted];
  if (cb.status != MTLCommandBufferStatusCompleted) {
    err = "inverse-grade loss kernel failed";
    return false;
  }
  const float* part = static_cast<const float*>(buf_part.contents);
  double acc[kAccCount];
  for (int a = 0; a < kAccCount; ++a) acc[a] = 0.0;
  for (uint32_t g = 0; g < groups; ++g) {
    for (int a = 0; a < kAccCount; ++a) acc[a] += double(part[size_t(g) * kAccCount + a]);
  }
  for (int a = 0; a < kAccCount; ++a) out_acc[a] = float(acc[a]);
  return true;
}

bool dispatch_metric(id<MTLCommandQueue> q, id<MTLComputePipelineState> pso,
                     id<MTLBuffer> buf_cand, id<MTLBuffer> buf_ref, id<MTLBuffer> buf_part,
                     const DiffGradeUniforms& u, uint32_t groups, float out_acc[kMetricAccCount],
                     std::string& err) {
  id<MTLCommandBuffer> cb = [q commandBuffer];
  if (!cb) {
    err = "inverse-grade metric command buffer unavailable";
    return false;
  }
  id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
  [enc setComputePipelineState:pso];
  [enc setBuffer:buf_cand offset:0 atIndex:0];
  [enc setBuffer:buf_ref offset:0 atIndex:1];
  [enc setBuffer:buf_part offset:0 atIndex:2];
  [enc setBytes:&u length:sizeof(DiffGradeUniforms) atIndex:3];
  [enc dispatchThreadgroups:MTLSizeMake(groups, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(kGroupThreads, 1, 1)];
  [enc endEncoding];
  [cb commit];
  [cb waitUntilCompleted];
  if (cb.status != MTLCommandBufferStatusCompleted) {
    err = "inverse-grade metric kernel failed";
    return false;
  }
  const float* part = static_cast<const float*>(buf_part.contents);
  double acc[kMetricAccCount];
  for (int a = 0; a < kMetricAccCount; ++a) acc[a] = 0.0;
  for (uint32_t g = 0; g < groups; ++g) {
    for (int a = 0; a < kMetricAccCount; ++a) acc[a] += double(part[size_t(g) * kMetricAccCount + a]);
  }
  for (int a = 0; a < kMetricAccCount; ++a) out_acc[a] = float(acc[a]);
  return true;
}

}  // namespace

bool solve_inverse_grade(const InverseGradeOptions& opts,
                         InverseGradeResult& out,
                         std::string& err) {
  out = InverseGradeResult{};
  err.clear();
  if (opts.source_path.empty()) {
    err = "INVERSE_GRADE_MISSING_SOURCE: --source is required";
    return false;
  }
  if (opts.reference_paths.empty()) {
    err = "INVERSE_GRADE_MISSING_REFERENCE: --reference or --anchor is required";
    return false;
  }
  for (const auto& rp : opts.reference_paths) {
    if (rp.empty()) {
      err = "INVERSE_GRADE_MISSING_REFERENCE: empty reference path";
      return false;
    }
  }
  if (!(std::isfinite(opts.skin_weight) && opts.skin_weight >= 0.0f && opts.skin_weight <= 1.0f)) {
    err = "INVERSE_GRADE_INVALID_PARAM: skin_weight must be finite and within [0, 1]";
    return false;
  }
  if (opts.analysis_long_edge < 128u || opts.analysis_long_edge > 512u) {
    err = "INVERSE_GRADE_INVALID_PARAM: max_dim must be within [128, 512]";
    return false;
  }
  if (opts.max_iters < 1 || opts.max_iters > 128) {
    err = "INVERSE_GRADE_INVALID_PARAM: iters must be within [1, 128]";
    return false;
  }

  const std::string mlib = resolve_metallib_path();
  MetalEngine eng;
  std::string merr;
  if (!eng.init(mlib, merr)) {
    err = "INVERSE_GRADE_METAL_INIT: " + merr;
    return false;
  }
  if (!eng.load_raw(opts.source_path, merr)) {
    err = "INVERSE_GRADE_SOURCE_DECODE: " + merr;
    return false;
  }
  const RawImageInfo src_info = eng.raw_info();
  out.source_info = src_info;
  const bool rgb_input = src_info.is_rgb_input;

  uint32_t up_w = src_info.width ? src_info.width : src_info.raw_width;
  uint32_t up_h = src_info.height ? src_info.height : src_info.raw_height;
  const int32_t orient = src_info.exif_orientation;
  if (orient == 5 || orient == 6 || orient == 7 || orient == 8) std::swap(up_w, up_h);
  if (up_w == 0 || up_h == 0) {
    err = "INVERSE_GRADE_BAD_SOURCE_GEOMETRY: source has no usable dimensions";
    return false;
  }
  const uint32_t long_edge = std::clamp<uint32_t>(opts.analysis_long_edge, 128u, 512u);
  const double scale = std::min(1.0, double(long_edge) / double(std::max(up_w, up_h)));
  const uint32_t aw = std::max<uint32_t>(1u, uint32_t(std::lround(double(up_w) * scale)));
  const uint32_t ah = std::max<uint32_t>(1u, uint32_t(std::lround(double(up_h) * scale)));

  std::vector<float> src_lin;
  uint32_t sw = 0, sh = 0;
  {
    PipeState neutral;
    if (!render_scene_linear(eng, neutral, aw, ah, src_lin, sw, sh, merr)) {
      err = "INVERSE_GRADE_ANALYSIS_SOURCE: " + merr;
      return false;
    }
  }
  out.analysis_w = sw;
  out.analysis_h = sh;

  const bool has_dual_dng = !rgb_input && src_info.dng.valid && src_info.dng.has_dual;
  bool temp_active = !rgb_input && !has_dual_dng && opts.solve_temperature;
  float wb_cam[9];
  float wb_cam_inv[9];
  for (int i = 0; i < 9; ++i) {
    wb_cam[i] = (i % 4 == 0) ? 1.0f : 0.0f;
    wb_cam_inv[i] = wb_cam[i];
  }
  const float w0_r = (src_info.wb_mul[0] > 1e-4f) ? src_info.wb_mul[0] : 1.0f;
  const float w0_b = (src_info.wb_mul[2] > 1e-4f) ? src_info.wb_mul[2] : 1.0f;
  if (temp_active) {
    const float probe_r = 0.75f * w0_r;
    const float probe_b = 0.50f * w0_b;
    PipeState pst;
    pst.temperature.enabled = true;
    pst.temperature.override_wb = true;
    pst.temperature.mul[0] = probe_r;
    pst.temperature.mul[1] = 1.0f;
    pst.temperature.mul[2] = probe_b;
    pst.temperature.mul[3] = 1.0f;
    std::vector<float> probe_lin;
    uint32_t pw = 0, ph = 0;
    if (render_scene_linear(eng, pst, aw, ah, probe_lin, pw, ph, merr) && pw == sw && ph == sh) {
      const double gr = double(probe_r / w0_r);
      const double gb = double(probe_b / w0_b);
      float cam[9];
      std::memcpy(cam, src_info.cam_to_rec2020, sizeof(cam));
      float cam_inv[9];
      if (!mat3_inv(cam, cam_inv)) {
        for (int i = 0; i < 9; ++i) cam[i] = (i % 4 == 0) ? 1.0f : 0.0f;
        for (int i = 0; i < 9; ++i) cam_inv[i] = cam[i];
      }
      double err_diag = 0.0, err_conj = 0.0;
      for (size_t i = 0; i < size_t(sw) * size_t(sh); ++i) {
        const double x = std::max(0.0, double(src_lin[i * 4 + 0]));
        const double y = std::max(0.0, double(src_lin[i * 4 + 1]));
        const double z = std::max(0.0, double(src_lin[i * 4 + 2]));
        const double px = double(probe_lin[i * 4 + 0]);
        const double py = double(probe_lin[i * 4 + 1]);
        const double pz = double(probe_lin[i * 4 + 2]);
        if (!(std::isfinite(px) && std::isfinite(py) && std::isfinite(pz))) continue;
        const double d0 = double(x * gr) - px, d1 = y - py, d2 = double(z * gb) - pz;
        err_diag += d0 * d0 + d1 * d1 + d2 * d2;
        const double cx = cam_inv[0] * x + cam_inv[1] * y + cam_inv[2] * z;
        const double cy = cam_inv[3] * x + cam_inv[4] * y + cam_inv[5] * z;
        const double cz = cam_inv[6] * x + cam_inv[7] * y + cam_inv[8] * z;
        const double sx = cx * gr, sy = cy, sz = cz * gb;
        const double qx = cam[0] * sx + cam[1] * sy + cam[2] * sz;
        const double qy = cam[3] * sx + cam[4] * sy + cam[5] * sz;
        const double qz = cam[6] * sx + cam[7] * sy + cam[8] * sz;
        const double e0 = qx - px, e1 = qy - py, e2 = qz - pz;
        err_conj += e0 * e0 + e1 * e1 + e2 * e2;
      }
      if (err_conj < err_diag) {
        std::memcpy(wb_cam, cam, sizeof(wb_cam));
        std::memcpy(wb_cam_inv, cam_inv, sizeof(wb_cam_inv));
      }
    } else {
      std::memcpy(wb_cam, src_info.cam_to_rec2020, sizeof(wb_cam));
      mat3_inv(wb_cam, wb_cam_inv);
    }
  }
  out.temperature_solved = temp_active;

  std::vector<float> before_disp;
  {
    PipeState st;
    if (!render_display(eng, st, sw, sh, sw, sh, before_disp, merr)) {
      err = "INVERSE_GRADE_ANALYSIS_BEFORE: " + merr;
      return false;
    }
  }

  std::vector<float> ref_disp(size_t(sw) * size_t(sh) * 4, 0.0f);
  for (const auto& rp : opts.reference_paths) {
    if (!eng.load_raw(rp, merr)) {
      err = "INVERSE_GRADE_REFERENCE_DECODE: " + merr;
      return false;
    }
    std::vector<float> rd;
    PipeState st;
    if (!render_display(eng, st, sw, sh, sw, sh, rd, merr)) {
      err = "INVERSE_GRADE_ANALYSIS_REFERENCE: " + merr;
      return false;
    }
    for (size_t i = 0; i < ref_disp.size(); ++i) ref_disp[i] += rd[i];
  }
  const float inv_refs = 1.0f / float(opts.reference_paths.size());
  for (float& v : ref_disp) v *= inv_refs;
  sanitize(ref_disp);
  if (!eng.load_raw(opts.source_path, merr)) {
    err = "INVERSE_GRADE_SOURCE_RELOAD: " + merr;
    return false;
  }

  const uint32_t npx = sw * sh;
  const uint32_t groups = (npx + kGroupThreads - 1u) / kGroupThreads;

  DiffGradeUniforms u{};
  u.width = sw;
  u.height = sh;
  u.group_count = groups;
  u.temp_active = temp_active ? 1u : 0u;
  u.wb_toe = (!rgb_input && !src_info.dng.has_tone_curve &&
              !(src_info.dng.valid && src_info.dng.has_default_black_render &&
                src_info.dng.default_black_render == 1))
                 ? 1u
                 : 0u;
  u.skin_weight = std::clamp(opts.skin_weight, 0.0f, 1.0f);
  std::memcpy(u.wb_cam, wb_cam, sizeof(wb_cam));
  std::memcpy(u.wb_cam_inv, wb_cam_inv, sizeof(wb_cam_inv));
  u.cs_hue_center_rad = to_rad(kAnalysisHueCenterDeg);
  u.cs_hue_range_rad = to_rad(kAnalysisHueRangeDeg);
  u.cs_chroma_min = kAnalysisChromaMin;
  u.cs_luma_min = 0.0f;
  u.cs_luma_max = 1.0f;
  u.cs_falloff = kAnalysisFalloff;
  u.sk_anchor_hue_rad = to_rad(kAnalysisHueCenterDeg);
  u.sk_anchor_chroma = kAnalysisSkinAnchorChroma;
  u.sk_anchor_luma = kAnalysisSkinAnchorLuma;
  u.sk_hue_range_rad = to_rad(kAnalysisSkinHueRangeDeg);
  u.sk_smoothness = kAnalysisSkinSmoothness;

  ParamSpec spec[kP];
  float init[kP];
  build_param_specs(opts, temp_active, spec, init);
  for (int k = 0; k < kP; ++k) {
    u.p[k] = init[k];
    u.eps[k] = spec[k].eps;
    u.hi[k] = spec[k].hi;
  }
  if (!temp_active) {
    out.note = rgb_input
        ? "temperature not solved: RGB sources ignore white-balance overrides in the engine"
        : "temperature not solved: dual-illuminant DNG rebuilds its colour matrix per white balance";
  }

  id<MTLDevice> dev = eng.device();
  id<MTLCommandQueue> q = eng.queue();
  if (!dev || !q) {
    err = "INVERSE_GRADE_NO_METAL_DEVICE";
    return false;
  }
  NSError* nserr = nil;
  NSURL* lib_url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:mlib.c_str()]];
  id<MTLLibrary> dlib = [dev newLibraryWithURL:lib_url error:&nserr];
  if (!dlib) {
    err = std::string("INVERSE_GRADE_METALLIB: ") +
          (nserr && nserr.localizedDescription ? nserr.localizedDescription.UTF8String : "load failed");
    return false;
  }
  id<MTLFunction> fn_loss = [dlib newFunctionWithName:@"diff_loss_grad_f4"];
  id<MTLFunction> fn_metric = [dlib newFunctionWithName:@"diff_de00_metric_f4"];
  if (!fn_loss || !fn_metric) {
    err = "INVERSE_GRADE_KERNEL_MISSING: spatial_kernels.metallib lacks diff_grading kernels";
    return false;
  }
  id<MTLComputePipelineState> pso_loss = [dev newComputePipelineStateWithFunction:fn_loss error:&nserr];
  id<MTLComputePipelineState> pso_metric = [dev newComputePipelineStateWithFunction:fn_metric error:&nserr];
  if (!pso_loss || !pso_metric) {
    err = std::string("INVERSE_GRADE_PIPELINE: ") +
          (nserr && nserr.localizedDescription ? nserr.localizedDescription.UTF8String : "pipeline failed");
    return false;
  }

  id<MTLBuffer> buf_src = [dev newBufferWithBytes:src_lin.data()
                                          length:src_lin.size() * sizeof(float)
                                         options:MTLResourceStorageModeShared];
  id<MTLBuffer> buf_ref = [dev newBufferWithBytes:ref_disp.data()
                                          length:ref_disp.size() * sizeof(float)
                                         options:MTLResourceStorageModeShared];
  id<MTLBuffer> buf_part = [dev newBufferWithLength:size_t(groups) * kAccCount * sizeof(float)
                                          options:MTLResourceStorageModeShared];
  id<MTLBuffer> buf_metric_part = [dev newBufferWithLength:size_t(groups) * kMetricAccCount * sizeof(float)
                                                  options:MTLResourceStorageModeShared];
  if (!buf_src || !buf_ref || !buf_part || !buf_metric_part) {
    err = "INVERSE_GRADE_BUFFER_ALLOC: analysis buffers unavailable";
    return false;
  }

  float q_lo[kP];
  float q_hi[kP];
  for (int k = 0; k < kP; ++k) {
    q_lo[k] = spec[k].lo / spec[k].scale;
    q_hi[k] = spec[k].hi / spec[k].scale;
  }

  constexpr float kRegLambda = 1e-4f;

  float best_p[kP];
  float acc[kAccCount];

  float qv[kP];
  float pv[kP];
  float grad_p[kP];
  float hess_p[kP];
  for (int k = 0; k < kP; ++k) {
    qv[k] = std::clamp(init[k] / spec[k].scale, q_lo[k], q_hi[k]);
    pv[k] = init[k];
    grad_p[k] = 0.0f;
    hess_p[k] = 0.0f;
  }
  float best_loss = std::numeric_limits<float>::infinity();
  bool have_best = false;
  int32_t steps = 0;
  /// Projected L-BFGS with a diagonal Gauss-Newton initial Hessian, run in
  /// deterministic stages (WB -> engine -> colorbalance -> curves -> joint polish).
  /// The objective is the skin-weighted Oklab loss plus a smooth L2 prior on the
  /// scaled q-space coordinate, so flat slider directions stay anchored near neutral.
  const int32_t lb_m = 8;
  std::vector<float> s_hist(size_t(lb_m) * kP, 0.0f);
  std::vector<float> y_hist(size_t(lb_m) * kP, 0.0f);
  std::vector<float> rho_hist(size_t(lb_m), 0.0f);
  auto eval_grad = [&](const float* cand, float& loss_out, float* grad_out, float* hess_out) -> bool {
    for (int k = 0; k < kP; ++k) u.p[k] = cand[k];
    std::string derr;
    if (!dispatch_loss(q, pso_loss, buf_src, buf_ref, buf_part, u, groups, acc, derr)) {
      err = "INVERSE_GRADE_KERNEL: " + derr;
      return false;
    }
    const double n = double(npx);
    const double skin_sum = double(acc[kAccCount - 2]);
    const double loss_all = double(acc[kAccCount - 4]) / std::max(1.0, n);
    const double loss_skin = (skin_sum > 0.0) ? double(acc[kAccCount - 3]) / skin_sum : 0.0;
    const float a = (skin_sum >= 16.0) ? std::clamp(opts.skin_weight, 0.0f, 1.0f) : 0.0f;
    const double total = (1.0 - double(a)) * loss_all + double(a) * loss_skin;
    loss_out = float(total);
    for (int k = 0; k < kP; ++k) {
      const double g_all = 2.0 * double(acc[k]) / std::max(1.0, n);
      const double h_all = 2.0 * double(acc[kP + k]) / std::max(1.0, n);
      const double g_skin = (skin_sum > 0.0) ? 2.0 * double(acc[2 * kP + k]) / skin_sum : 0.0;
      const double h_skin = (skin_sum > 0.0) ? 2.0 * double(acc[3 * kP + k]) / skin_sum : 0.0;
      grad_out[k] = float((1.0 - double(a)) * g_all + double(a) * g_skin);
      hess_out[k] = float((1.0 - double(a)) * h_all + double(a) * h_skin);
    }
    return true;
  };

  auto f_total = [&](float loss, const float* qx) -> float {
    double f = double(loss);
    for (int k = 0; k < kP; ++k) {
      if (!(spec[k].hi > spec[k].lo)) continue;
      f += 0.5 * double(kRegLambda) * double(spec[k].reg) * double(qx[k]) * double(qx[k]);
    }
    return float(f);
  };

  auto run_lbfgs = [&](const bool* active, int32_t stage_budget, int32_t& steps_io) -> bool {
    bool any_on = false;
    for (int k = 0; k < kP; ++k) {
      const bool on = active[k] && spec[k].hi > spec[k].lo;
      u.eps[k] = on ? spec[k].eps : 0.0f;
      if (on) any_on = true;
    }
    if (!any_on) return true;
    if (have_best) {
      for (int k = 0; k < kP; ++k) {
        pv[k] = best_p[k];
        qv[k] = std::clamp(pv[k] / spec[k].scale, q_lo[k], q_hi[k]);
      }
    }
    float loss_cur = 0.0f;
    if (!eval_grad(pv, loss_cur, grad_p, hess_p)) return false;
    float f_cur = f_total(loss_cur, qv);
    if (std::isfinite(loss_cur) && (!have_best || loss_cur < best_loss)) {
      best_loss = loss_cur;
      for (int k = 0; k < kP; ++k) best_p[k] = pv[k];
      have_best = true;
    }
    int32_t hist_len = 0;
    int32_t hist_head = 0;
    auto hist_index = [&](int32_t i) { return (hist_head - 1 - i + 2 * lb_m) % lb_m; };
    float t_step = 1.0f;
    int32_t no_progress = 0;

    for (int it = 0; it < stage_budget; ++it) {
      bool active_any = false;
      float hq_diag[kP];
      float grad_q[kP];
      for (int k = 0; k < kP; ++k) {
        if (!(u.eps[k] > 0.0f)) {
          grad_q[k] = 0.0f;
          hq_diag[k] = 1.0f;
          continue;
        }
        float gq = grad_p[k] * spec[k].scale + kRegLambda * spec[k].reg * qv[k];
        grad_q[k] = std::isfinite(gq) ? gq : 0.0f;
        float hk = hess_p[k] * spec[k].scale * spec[k].scale + kRegLambda * spec[k].reg;
        hq_diag[k] = (std::isfinite(hk) && hk > 1e-6f) ? hk : 1.0f;
        active_any = true;
      }
      if (!active_any) break;

      float d[kP];
      for (int k = 0; k < kP; ++k) d[k] = grad_q[k];
      float alpha[16];
      for (int32_t i = 0; i < hist_len; ++i) {
        const int32_t idx = hist_index(i);
        const float* si = &s_hist[size_t(idx) * kP];
        const float* yi = &y_hist[size_t(idx) * kP];
        double sy = 0.0;
        for (int k = 0; k < kP; ++k) sy += double(si[k]) * double(d[k]);
        const float a_i = rho_hist[size_t(idx)] * float(sy);
        alpha[i] = a_i;
        for (int k = 0; k < kP; ++k) d[k] -= a_i * yi[k];
      }
      for (int k = 0; k < kP; ++k) d[k] /= std::max(hq_diag[k], 1e-8f);
      for (int32_t i = hist_len - 1; i >= 0; --i) {
        const int32_t idx = hist_index(i);
        const float* si = &s_hist[size_t(idx) * kP];
        const float* yi = &y_hist[size_t(idx) * kP];
        double yr = 0.0;
        for (int k = 0; k < kP; ++k) yr += double(yi[k]) * double(d[k]);
        const float beta = rho_hist[size_t(idx)] * float(yr);
        const float diff = alpha[i] - beta;
        for (int k = 0; k < kP; ++k) d[k] += diff * si[k];
      }
      double slope = 0.0;
      for (int k = 0; k < kP; ++k) {
        d[k] = -d[k];
        if (!(u.eps[k] > 0.0f)) {
          d[k] = 0.0f;
          continue;
        }
        if (qv[k] <= q_lo[k] && d[k] < 0.0f) d[k] = 0.0f;
        if (qv[k] >= q_hi[k] && d[k] > 0.0f) d[k] = 0.0f;
        if (!std::isfinite(d[k])) d[k] = 0.0f;
        slope += double(grad_q[k]) * double(d[k]);
      }
      if (!(slope < -1e-16)) {
        for (int k = 0; k < kP; ++k) {
          d[k] = (u.eps[k] > 0.0f) ? -grad_q[k] / std::max(hq_diag[k], 1e-8f) : 0.0f;
          if (qv[k] <= q_lo[k] && d[k] < 0.0f) d[k] = 0.0f;
          if (qv[k] >= q_hi[k] && d[k] > 0.0f) d[k] = 0.0f;
        }
        slope = 0.0;
        for (int k = 0; k < kP; ++k) slope += double(grad_q[k]) * double(d[k]);
        if (!(slope < -1e-16)) break;
      }
      float max_d = 0.0f;
      for (int k = 0; k < kP; ++k) max_d = std::max(max_d, std::fabs(d[k]));
      if (max_d > 1.0f) {
        const double sc = 1.0 / double(max_d);
        for (int k = 0; k < kP; ++k) d[k] *= float(sc);
        slope *= sc;
      }

      float q_try[kP];
      float p_try[kP];
      for (int k = 0; k < kP; ++k) {
        q_try[k] = (u.eps[k] > 0.0f) ? std::clamp(qv[k] + t_step * d[k], q_lo[k], q_hi[k]) : qv[k];
        p_try[k] = std::clamp(q_try[k] * spec[k].scale, spec[k].lo, spec[k].hi);
      }
      float loss_try = 0.0f;
      float grad_try[kP];
      float hess_try[kP];
      if (!eval_grad(p_try, loss_try, grad_try, hess_try)) return false;
      const float f_try = f_total(loss_try, q_try);
      double step_dot = 0.0;
      for (int k = 0; k < kP; ++k) step_dot += double(grad_q[k]) * double(q_try[k] - qv[k]);
      if (!(std::isfinite(f_try) && double(f_try) <= double(f_cur) + 1e-4 * step_dot)) {
        t_step *= 0.25f;
        if (t_step < 1e-4f) break;
        continue;
      }
      ++steps_io;
      float svec[kP];
      float yvec[kP];
      double sy = 0.0;
      double yy = 0.0;
      for (int k = 0; k < kP; ++k) {
        svec[k] = q_try[k] - qv[k];
        yvec[k] = (grad_try[k] * spec[k].scale + kRegLambda * spec[k].reg * q_try[k]) - grad_q[k];
        if (!(u.eps[k] > 0.0f) || !std::isfinite(yvec[k])) yvec[k] = 0.0f;
        sy += double(svec[k]) * double(yvec[k]);
        yy += double(yvec[k]) * double(yvec[k]);
      }
      if (sy > 1e-14 && yy > 1e-20) {
        const int32_t idx = hist_head;
        float* sh = &s_hist[size_t(idx) * kP];
        float* yh = &y_hist[size_t(idx) * kP];
        for (int k = 0; k < kP; ++k) {
          sh[k] = svec[k];
          yh[k] = yvec[k];
        }
        rho_hist[size_t(idx)] = float(1.0 / sy);
        hist_head = (hist_head + 1) % lb_m;
        hist_len = std::min(hist_len + 1, lb_m);
      }
      for (int k = 0; k < kP; ++k) {
        qv[k] = q_try[k];
        pv[k] = p_try[k];
        grad_p[k] = grad_try[k];
        hess_p[k] = hess_try[k];
      }
      loss_cur = loss_try;
      f_cur = f_try;
      t_step = std::min(t_step * 1.5f, 1.0f);
      if (std::isfinite(loss_cur) && loss_cur < best_loss) {
        best_loss = loss_cur;
        for (int k = 0; k < kP; ++k) best_p[k] = pv[k];
        no_progress = 0;
      } else {
        ++no_progress;
        if (no_progress >= 10) break;
      }
    }
    return true;
  };

  bool a_norm[kP];
  bool a_cb[kP];
  bool a_curves[kP];
  bool a_engine[kP];
  bool a_all[kP];
  for (int k = 0; k < kP; ++k) {
    a_norm[k] = false;
    a_cb[k] = false;
    a_curves[k] = false;
    a_engine[k] = false;
    a_all[k] = (spec[k].hi > spec[k].lo);
  }
  a_norm[0] = a_norm[1] = a_norm[2] = a_norm[3] = true;
  a_cb[3] = a_cb[4] = a_cb[5] = a_cb[6] = a_cb[7] = true;
  a_curves[15] = a_curves[16] = a_curves[17] = a_curves[18] = true;
  for (int k = 8; k <= 14; ++k) a_engine[k] = true;

  /// solve_ms measures the optimization itself: Metal init, decode, analysis
  /// renders, verification renders and one-time shader specialization are outside.
  const double t_opt0 = now_ms();
  const int32_t budget = std::clamp<int32_t>(opts.max_iters, 1, 128);
  auto b_share = [&](int32_t num, int32_t den) {
    return std::max<int32_t>(2, int32_t(std::lround(double(budget) * double(num) / double(den))));
  };
  if (!run_lbfgs(a_norm, b_share(5, 48), steps)) return false;
  if (!run_lbfgs(a_engine, b_share(11, 48), steps)) return false;
  if (!run_lbfgs(a_cb, b_share(9, 48), steps)) return false;
  if (!run_lbfgs(a_curves, b_share(7, 48), steps)) return false;
  if (!run_lbfgs(a_all, b_share(16, 48), steps)) return false;
  out.solve_ms = now_ms() - t_opt0;
  out.iters = steps;
  for (int k = 0; k < kP; ++k) out.solved_params[k] = best_p[k];
  if (!temp_active) {
    out.solved_params[1] = 0.0f;
    out.solved_params[2] = 0.0f;
  }

  const float wb0_r = (src_info.wb_mul[0] > 1e-4f) ? src_info.wb_mul[0] : 1.0f;
  const float wb0_b = (src_info.wb_mul[2] > 1e-4f) ? src_info.wb_mul[2] : 1.0f;
  out.ops_json = build_ops_json(out.solved_params, temp_active, wb0_r, wb0_b);

  std::string lerr;
  if (!lower_edit_spec(out.ops_json, &src_info, out.solved_state, lerr)) {
    err = "INVERSE_GRADE_OPS_LOWERING: " + lerr;
    return false;
  }
  for (const auto& d : out.solved_state.diagnostics) {
    if (d.severity == "error") {
      err = "INVERSE_GRADE_OPS_VALIDATION: " + d.code + ": " + d.message;
      return false;
    }
  }

  std::vector<float> after_disp;
  if (!render_display(eng, out.solved_state, sw, sh, sw, sh, after_disp, merr)) {
    err = "INVERSE_GRADE_AFTER_RENDER: " + merr;
    return false;
  }

  id<MTLBuffer> buf_before = [dev newBufferWithBytes:before_disp.data()
                                              length:before_disp.size() * sizeof(float)
                                             options:MTLResourceStorageModeShared];
  id<MTLBuffer> buf_after = [dev newBufferWithBytes:after_disp.data()
                                            length:after_disp.size() * sizeof(float)
                                           options:MTLResourceStorageModeShared];
  if (!buf_before || !buf_after) {
    err = "INVERSE_GRADE_BUFFER_ALLOC: metric buffers unavailable";
    return false;
  }

  float m_before[kMetricAccCount];
  float m_after[kMetricAccCount];
  for (int k = 0; k < kP; ++k) u.p[k] = init[k];
  if (!dispatch_metric(q, pso_metric, buf_before, buf_ref, buf_metric_part, u, groups, m_before, merr)) {
    err = "INVERSE_GRADE_METRIC_BEFORE: " + merr;
    return false;
  }
  if (!dispatch_metric(q, pso_metric, buf_after, buf_ref, buf_metric_part, u, groups, m_after, merr)) {
    err = "INVERSE_GRADE_METRIC_AFTER: " + merr;
    return false;
  }
  const float inv_px = 1.0f / float(std::max(1u, npx));
  out.before_de00 = m_before[0] * inv_px;
  out.after_de00 = m_after[0] * inv_px;
  out.before_skin_de00 = (m_before[2] > 0.0f) ? (m_before[1] / m_before[2]) : 0.0f;
  out.skin_de00 = (m_after[2] > 0.0f) ? (m_after[1] / m_after[2]) : 0.0f;
  out.skin_pixels = uint32_t(m_after[4] + 0.5f);
  if (!std::isfinite(out.before_de00)) out.before_de00 = 0.0f;
  if (!std::isfinite(out.after_de00)) out.after_de00 = 0.0f;
  if (!std::isfinite(out.before_skin_de00)) out.before_skin_de00 = 0.0f;
  if (!std::isfinite(out.skin_de00)) out.skin_de00 = 0.0f;

  out.ok = true;
  return true;
}

}  // namespace bt
