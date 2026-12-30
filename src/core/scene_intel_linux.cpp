/// P28-B2 — portable C++20 cull telemetry for headless Linux (zero Apple frameworks).
///
/// WHAT RUNS HERE, MEASURED: the embedded preview decode (LibRaw `unpack_thumb`, or
/// libjpeg-turbo for a plain JPEG), per-item thread CPU time, burst grouping from the EXIF
/// timestamp, the weighted multi-ROI RMS Laplacian focus metric, the 256-bin exposure / WB
/// histogram, the 9x8 difference hash, and the composite cull score with the same reject
/// and suspect rules as the Apple pipeline.
///
/// WHAT CANNOT RUN HERE, AND IS NEVER FAKED: Vision face / eye / horizon / saliency. No
/// Linux model exists for them in this build, so `face_count`, `eyes_detected_count`,
/// `eyes_closed_count`, `eye_closed_confidence`, `min_eye_aspect_ratio`, `has_subject_box`
/// and `horizon_angle_deg` stay at their unknown sentinels (`eyes_open` stays the honest
/// "no eye data" default), and no score is invented for them.

#include "core/scene_intel.h"

#include "core/raw_loader.h"
#include "core/time_util.h"
#include "platform/platform_compat.h"

#include <turbojpeg.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <iomanip>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

namespace bt {

namespace {

double thread_cpu_ms() {
  struct timespec ts {};
  if (clock_gettime(CLOCK_THREAD_CPUTIME_ID, &ts) != 0) return 0.0;
  return double(ts.tv_sec) * 1000.0 + double(ts.tv_nsec) / 1e6;
}

/// "YYYY:MM:DD HH:MM:SS" (EXIF) -> Unix epoch seconds. Returns false if absent.
bool parse_exif_datetime(const std::string& s, double& out_epoch) {
  if (s.size() < 19) return false;
  int Y = 0, M = 0, D = 0, h = 0, m = 0, sec = 0;
  if (std::sscanf(s.c_str(), "%4d:%2d:%2d %2d:%2d:%2d", &Y, &M, &D, &h, &m, &sec) != 6) return false;
  if (Y < 1900 || M < 1 || M > 12 || D < 1 || D > 31) return false;
  std::tm tm {};
  tm.tm_year = Y - 1900;
  tm.tm_mon = M - 1;
  tm.tm_mday = D;
  tm.tm_hour = h;
  tm.tm_min = m;
  tm.tm_sec = sec;
  const time_t t = timegm(&tm);
  if (t <= 0) return false;
  out_epoch = double(t);
  return true;
}

/// Capture timestamp for burst grouping: the TIFF/EXIF DateTime value from the single-pass
/// header scan, then the file mtime. A 0 return means "no timestamp", never a guess.
double capture_epoch_seconds(const std::string& path) {
  double epoch = 0.0;
  TiffHeaderScan scan;
  if (tiff_scan_header(path, scan, /*want_dng_color=*/false, /*want_optics=*/false) &&
      !scan.datetime.empty()) {
    parse_exif_datetime(scan.datetime, epoch);
  }
  if (epoch <= 0.0) {
    std::error_code ec;
    const auto ft = std::filesystem::last_write_time(path, ec);
    if (!ec) {
      const auto sys = std::chrono::time_point_cast<std::chrono::system_clock::duration>(
          ft - decltype(ft)::clock::now() + std::chrono::system_clock::now());
      epoch = std::chrono::duration<double>(sys.time_since_epoch()).count();
    }
  }
  return epoch;
}

int32_t capture_iso(const std::string& path) {
  TiffHeaderScan scan;
  if (!tiff_scan_header(path, scan, /*want_dng_color=*/false, /*want_optics=*/false)) return 0;
  const double d = double(scan.iso);
  if (!std::isfinite(d) || d < 1.0) return 0;
  return int32_t(std::min(1000000.0, std::floor(d + 0.5)));
}

/// 64-bit difference hash — a 9x8 grayscale grid compared column to column, one bit per pair,
/// row-major from bit 0. Only decoded pixels feed it.
uint64_t compute_dhash_from_luma(const std::vector<float>& luma, uint32_t w, uint32_t h) {
  if (w == 0 || h == 0 || luma.size() < size_t(w) * h) return 0;
  float grid[8][9] = {};
  for (int gy = 0; gy < 8; ++gy) {
    const uint32_t py = std::min(h - 1, uint32_t((double(gy) + 0.5) * double(h) / 8.0));
    for (int gx = 0; gx < 9; ++gx) {
      const uint32_t px = std::min(w - 1, uint32_t((double(gx) + 0.5) * double(w) / 9.0));
      grid[gy][gx] = luma[size_t(py) * w + px];
    }
  }
  uint64_t hash = 0;
  for (int gy = 0; gy < 8; ++gy) {
    for (int gx = 0; gx < 8; ++gx) {
      if (grid[gy][gx] > grid[gy][gx + 1]) hash |= (uint64_t(1) << (gy * 8 + gx));
    }
  }
  return hash;
}

/// Burst grouping identical to the Apple implementation: sort by capture timestamp, then
/// start a new burst whenever the gap exceeds 2.0 seconds.
std::vector<std::string> assign_burst_ids(const std::vector<std::string>& paths) {
  struct Entry {
    size_t idx;
    double ts;
  };
  std::vector<Entry> order;
  order.reserve(paths.size());
  for (size_t i = 0; i < paths.size(); ++i) order.push_back({i, capture_epoch_seconds(paths[i])});
  std::stable_sort(order.begin(), order.end(), [&](const Entry& a, const Entry& b) {
    if (a.ts != b.ts) return a.ts < b.ts;
    return paths[a.idx] < paths[b.idx];
  });
  std::vector<std::string> ids(paths.size());
  int burst = 0;
  double last_ts = 0.0;
  bool first = true;
  for (const auto& e : order) {
    /// WHY: a missing timestamp must not swallow the next real burst: only timestamped
    /// WHY: neighbours group, and a file without any timestamp starts a new burst.
    if (first || e.ts <= 0.0 || last_ts <= 0.0 || (e.ts - last_ts) > 2.0) ++burst;
    std::ostringstream os;
    os << "burst_" << std::setw(3) << std::setfill('0') << burst;
    ids[e.idx] = os.str();
    last_ts = e.ts;
    first = false;
  }
  return ids;
}

bool has_jpeg_ext(const std::string& path) {
  const auto dot = path.rfind('.');
  if (dot == std::string::npos) return false;
  std::string ext = path.substr(dot + 1);
  std::transform(ext.begin(), ext.end(), ext.begin(), ::tolower);
  return ext == "jpg" || ext == "jpeg";
}

bool load_fast_rgba8(const std::string& path,
                     uint32_t max_dim,
                     std::vector<uint8_t>& out_rgba,
                     uint32_t& out_w,
                     uint32_t& out_h,
                     std::string& out_backend) {
  PreviewThumb thumb;
  if (!extract_embedded_preview(path, max_dim, thumb) || thumb.rgba.empty()) return false;
  out_rgba = std::move(thumb.rgba);
  out_w = thumb.width;
  out_h = thumb.height;
  out_backend = has_jpeg_ext(path) ? "turbojpeg-jpeg" : "libraw-thumb";
  return out_w > 0 && out_h > 0;
}

float srgb_to_lin(float c) {
  c = std::clamp(c, 0.0f, 1.0f);
  return (c <= 0.04045f) ? (c / 12.92f) : std::pow((c + 0.055f) / 1.055f, 2.4f);
}

/// Robust RMS Laplacian inside a normalized ROI (mean of the top 30% sharpest tiles). The
/// return value is a continuous raw metric; the 0..100 mapping lives in sharpness_to_score.
float compute_roi_rms_lap(const std::vector<float>& luma,
                          uint32_t w,
                          uint32_t h,
                          float nx0, float ny0, float nx1, float ny1) {
  int x0 = std::max(1, int(nx0 * float(w)));
  int y0 = std::max(1, int(ny0 * float(h)));
  int x1 = std::min(int(w) - 2, int(nx1 * float(w)));
  int y1 = std::min(int(h) - 2, int(ny1 * float(h)));
  if (x1 <= x0 || y1 <= y0) return 0.0f;

  std::vector<float> tile_vars;
  const int tw = std::max(4, (x1 - x0) / 4);
  const int th = std::max(4, (y1 - y0) / 4);
  for (int ty = y0; ty < y1; ty += th) {
    for (int tx = x0; tx < x1; tx += tw) {
      int ex = std::min(x1, tx + tw);
      int ey = std::min(y1, ty + th);
      double sum = 0.0, sum2 = 0.0;
      int cnt = 0;
      for (int y = ty; y < ey; ++y) {
        for (int x = tx; x < ex; ++x) {
          float c = luma[size_t(y) * w + x];
          float lap = -4.0f * c
              + luma[size_t(y) * w + (x - 1)]
              + luma[size_t(y) * w + (x + 1)]
              + luma[size_t(y - 1) * w + x]
              + luma[size_t(y + 1) * w + x];
          sum += lap;
          sum2 += double(lap) * double(lap);
          ++cnt;
        }
      }
      if (cnt > 4) {
        double mean = sum / cnt;
        double var = std::max(0.0, sum2 / cnt - mean * mean);
        tile_vars.push_back(float(std::sqrt(var)));
      }
    }
  }
  if (tile_vars.empty()) return 0.0f;
  std::sort(tile_vars.begin(), tile_vars.end(), std::greater<float>());
  size_t keep = std::max<size_t>(1, tile_vars.size() / 3);
  float acc = 0.0f;
  for (size_t i = 0; i < keep; ++i) acc += tile_vars[i];
  return acc / float(keep);
}

float sharpness_to_score(float raw) {
  constexpr float kHalfPoint = 0.055f;
  const float x = std::max(0.0f, raw);
  return 100.0f * x / (x + kHalfPoint);
}

/// Weighted multi-ROI statistic (center + rule-of-thirds) so a single sharp object in a
/// corner cannot dominate the whole frame.
float compute_frame_raw_sharpness(const std::vector<float>& luma, uint32_t w, uint32_t h) {
  const float center = compute_roi_rms_lap(luma, w, h, 0.28f, 0.28f, 0.72f, 0.72f);
  const float tl = compute_roi_rms_lap(luma, w, h, 0.05f, 0.05f, 0.45f, 0.45f);
  const float tr = compute_roi_rms_lap(luma, w, h, 0.55f, 0.05f, 0.95f, 0.45f);
  const float bl = compute_roi_rms_lap(luma, w, h, 0.05f, 0.55f, 0.45f, 0.95f);
  const float br = compute_roi_rms_lap(luma, w, h, 0.55f, 0.55f, 0.95f, 0.95f);
  return 0.40f * center + 0.15f * (tl + tr + bl + br);
}

std::string base64_encode(const uint8_t* data, size_t len) {
  static const char kTab[] =
      "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
  std::string out;
  out.reserve(((len + 2) / 3) * 4);
  size_t i = 0;
  for (; i + 3 <= len; i += 3) {
    const uint32_t v = (uint32_t(data[i]) << 16) | (uint32_t(data[i + 1]) << 8) | uint32_t(data[i + 2]);
    out.push_back(kTab[(v >> 18) & 0x3F]);
    out.push_back(kTab[(v >> 12) & 0x3F]);
    out.push_back(kTab[(v >> 6) & 0x3F]);
    out.push_back(kTab[v & 0x3F]);
  }
  if (i + 1 == len) {
    const uint32_t v = uint32_t(data[i]) << 16;
    out.push_back(kTab[(v >> 18) & 0x3F]);
    out.push_back(kTab[(v >> 12) & 0x3F]);
    out.push_back('=');
    out.push_back('=');
  } else if (i + 2 == len) {
    const uint32_t v = (uint32_t(data[i]) << 16) | (uint32_t(data[i + 1]) << 8);
    out.push_back(kTab[(v >> 18) & 0x3F]);
    out.push_back(kTab[(v >> 12) & 0x3F]);
    out.push_back(kTab[(v >> 6) & 0x3F]);
    out.push_back('=');
  }
  return out;
}

/// JPEG (q=0.72, the quality the decisional helper thumbnail always used) of an RGBA8 buffer
/// already in memory, shrunk to `long_side` on the long edge and never enlarged.
std::string encode_rgba8_jpeg_base64(const uint8_t* rgba, uint32_t w, uint32_t h,
                                     uint32_t long_side, uint32_t& out_long_side) {
  out_long_side = 0;
  std::string out;
  if (!rgba || w == 0 || h == 0 || long_side == 0) return out;
  std::vector<uint8_t> scaled;
  const uint8_t* src = rgba;
  uint32_t sw = w, sh = h;
  const uint32_t long_edge = std::max(w, h);
  if (long_edge > long_side) {
    const double scale = double(long_side) / double(long_edge);
    sw = std::max(1u, uint32_t(std::lround(double(w) * scale)));
    sh = std::max(1u, uint32_t(std::lround(double(h) * scale)));
    scaled.assign(size_t(sw) * sh * 4, 255);
    const double sx_scale = double(w) / double(sw);
    const double sy_scale = double(h) / double(sh);
    for (uint32_t dy = 0; dy < sh; ++dy) {
      const double sy = std::clamp((double(dy) + 0.5) * sy_scale - 0.5, 0.0, double(h - 1));
      const uint32_t y0 = uint32_t(sy);
      const uint32_t y1 = std::min(y0 + 1u, h - 1u);
      const double fy = sy - double(y0);
      for (uint32_t dx = 0; dx < sw; ++dx) {
        const double sx = std::clamp((double(dx) + 0.5) * sx_scale - 0.5, 0.0, double(w - 1));
        const uint32_t x0 = uint32_t(sx);
        const uint32_t x1 = std::min(x0 + 1u, w - 1u);
        const double fx = sx - double(x0);
        for (int c = 0; c < 4; ++c) {
          const double top = double(rgba[(size_t(y0) * w + x0) * 4 + c]) * (1.0 - fx) +
                             double(rgba[(size_t(y0) * w + x1) * 4 + c]) * fx;
          const double bot = double(rgba[(size_t(y1) * w + x0) * 4 + c]) * (1.0 - fx) +
                             double(rgba[(size_t(y1) * w + x1) * 4 + c]) * fx;
          scaled[(size_t(dy) * sw + dx) * 4 + c] = uint8_t(std::lround(top * (1.0 - fy) + bot * fy));
        }
      }
    }
    src = scaled.data();
    out_long_side = std::max(sw, sh);
  } else {
    out_long_side = long_edge;
  }
  tjhandle tj = tjInitCompress();
  if (!tj) {
    out_long_side = 0;
    return out;
  }
  unsigned char* buf = nullptr;
  unsigned long size = 0;
  const int rc = tjCompress2(tj, src, int(sw), int(sw * 4), int(sh), TJPF_RGBA, &buf, &size,
                             TJSAMP_420, 72, TJFLAG_FASTDCT);
  tjDestroy(tj);
  if (rc == 0 && buf && size > 0) out = base64_encode(buf, size_t(size));
  if (buf) tjFree(buf);
  if (out.empty()) out_long_side = 0;
  return out;
}

CullResult analyze_one_cull(const std::string& path, uint32_t thumb_long_side = 0,
                            std::string* out_thumb_b64 = nullptr,
                            uint32_t* out_thumb_long_side = nullptr) {
  CullResult r;
  r.path = path;
  const double t0 = now_ms();
  const double c0 = thread_cpu_ms();

  std::vector<uint8_t> rgba;
  uint32_t w = 0, h = 0;
  std::string backend;
  if (!load_fast_rgba8(path, 384, rgba, w, h, backend)) {
    const std::string diag = diagnose_raw_file(path);
    r.error = diag.empty() ? std::string("Failed to decode preview for culling") : diag;
    r.wall_ms = now_ms() - t0;
    r.cpu_ms = thread_cpu_ms() - c0;
    r.ms = r.cpu_ms > 0.0 ? r.cpu_ms : r.wall_ms;
    return r;
  }
  r.ok = true;
  r.backend = backend;
  r.thumb_w = w;
  r.thumb_h = h;
  r.timestamp_sec = capture_epoch_seconds(path);
  r.iso = capture_iso(path);

  const size_t n = size_t(w) * h;
  std::vector<float> luma(n);
  uint32_t hist[256] = {};
  double sum_l = 0.0, sum_r = 0.0, sum_g = 0.0, sum_b = 0.0;
  uint64_t clip_hi = 0, clip_lo = 0, wb_cnt = 0;

  for (size_t i = 0; i < n; ++i) {
    float rf = rgba[i * 4 + 0] / 255.0f;
    float gf = rgba[i * 4 + 1] / 255.0f;
    float bf = rgba[i * 4 + 2] / 255.0f;
    float y = 0.2126f * rf + 0.7152f * gf + 0.0722f * bf;
    luma[i] = y;
    sum_l += y;
    int bin = std::clamp(int(y * 255.0f + 0.5f), 0, 255);
    hist[bin]++;
    if (y > 0.985f) clip_hi++;
    if (y < 0.015f) clip_lo++;
    if (y > 0.12f && y < 0.88f) {
      sum_r += rf;
      sum_g += gf;
      sum_b += bf;
      wb_cnt++;
    }
  }

  r.dhash_64 = compute_dhash_from_luma(luma, w, h);
  r.has_dhash = true;

  r.mean_luma = float(sum_l / double(n));
  r.clip_hi_pct = float(100.0 * double(clip_hi) / double(n));
  r.clip_lo_pct = float(100.0 * double(clip_lo) / double(n));

  auto quantile = [&](double q) -> float {
    uint64_t target = uint64_t(q * double(n));
    uint64_t acc = 0;
    for (int i = 0; i < 256; ++i) {
      acc += hist[i];
      if (acc >= target) return float(i) / 255.0f;
    }
    return 1.0f;
  };
  r.p05_luma = quantile(0.05);
  r.p50_luma = quantile(0.50);
  r.p95_luma = quantile(0.95);

  float lin_lo = std::max(1e-4f, srgb_to_lin(r.p05_luma));
  float lin_hi = std::max(lin_lo * 1.1f, srgb_to_lin(r.p95_luma));
  r.dynamic_range_stops = std::log2(lin_hi / lin_lo);

  float target_l = 0.46f;
  float cur_lin = std::max(0.005f, srgb_to_lin(r.p50_luma));
  r.suggested_ev = std::clamp(std::log2(srgb_to_lin(target_l) / cur_lin), -2.5f, 2.5f);
  if (r.clip_hi_pct > 3.0f && r.suggested_ev > 0.0f) r.suggested_ev *= 0.35f;

  if (wb_cnt > 100 && sum_r > 1.0 && sum_b > 1.0) {
    r.suggested_wb_r = std::clamp(float(sum_g / sum_r), 0.75f, 1.35f);
    r.suggested_wb_b = std::clamp(float(sum_g / sum_b), 0.75f, 1.35f);
  }

  /// WHY: no face, eye, horizon or saliency model runs on Linux. The Vision-only fields keep
  /// WHY: their unknown sentinels (0 / false / 1.0) and the focus statistic falls through to
  /// WHY: the no-face multi-ROI measurement, so no score is invented for absent data.
  r.raw_sharpness = compute_frame_raw_sharpness(luma, w, h);
  r.focus_sharpness = sharpness_to_score(r.raw_sharpness);

  float exp_pen = 0.0f;
  if (r.clip_hi_pct > 15.0f) { exp_pen += 30.0f; r.reject_reasons.push_back("overexposed"); }
  if (r.clip_lo_pct > 25.0f || r.mean_luma < 0.06f) { exp_pen += 30.0f; r.reject_reasons.push_back("underexposed"); }
  if (r.focus_sharpness < 14.0f) { exp_pen += 35.0f; r.reject_reasons.push_back("blurry"); }

  float exposure_quality = 100.0f;
  exposure_quality -= std::min(60.0f, r.clip_hi_pct * 2.0f);
  exposure_quality -= std::min(60.0f, r.clip_lo_pct * 2.0f);
  exposure_quality -= std::min(60.0f, std::fabs(r.suggested_ev) * 22.0f);
  exposure_quality = std::clamp(exposure_quality, 0.0f, 100.0f);
  const float dr_bonus = std::clamp((r.dynamic_range_stops - 2.0f) * 2.0f, 0.0f, 10.0f);
  r.cull_score = std::clamp(r.focus_sharpness * 0.70f + exposure_quality * 0.22f + dr_bonus - exp_pen,
                            0.0f, 100.0f);

  if (!r.reject_reasons.empty() || r.cull_score < 35.0f) r.pick_flag = "reject";
  else if (r.cull_score >= 75.0f) r.pick_flag = "pick";
  else r.pick_flag = "review";

  if (thumb_long_side > 0 && out_thumb_b64 != nullptr) {
    uint32_t edge = 0;
    *out_thumb_b64 = encode_rgba8_jpeg_base64(rgba.data(), w, h, thumb_long_side, edge);
    if (out_thumb_long_side != nullptr) *out_thumb_long_side = edge;
  }

  r.wall_ms = now_ms() - t0;
  r.cpu_ms = thread_cpu_ms() - c0;
  r.ms = r.cpu_ms > 0.0 ? r.cpu_ms : r.wall_ms;
  return r;
}

/// Finite scores rank first, non-finite scores tie, then the path breaks every remaining tie,
/// so an equal-score ordering never depends on which worker finished first.
bool cull_item_before(float a_score, const std::string& a_path,
                      float b_score, const std::string& b_path) {
  const bool a_finite = std::isfinite(a_score);
  const bool b_finite = std::isfinite(b_score);
  if (a_finite != b_finite) return a_finite;
  if (a_finite && a_score != b_score) return a_score > b_score;
  return a_path < b_path;
}

/// WHY: a local JSON escaper keeps this TU linkable without module_catalog_codec.cpp, so a
/// WHY: standalone portable probe can compile scene_intel_linux.cpp alone; the escaping rules
/// WHY: are byte-identical to bt::json_escape.
std::string json_escape_local(const std::string& s) {
  std::string o;
  o.reserve(s.size() + 8);
  for (char c : s) {
    if (c == '"' || c == '\\') {
      o += '\\';
      o += c;
    } else if (c == '\n') {
      o += "\\n";
    } else if (c == '\r') {
      o += "\\r";
    } else if (c == '\t') {
      o += "\\t";
    } else if (static_cast<unsigned char>(c) < 0x20) {
      char buf[8];
      std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(static_cast<unsigned char>(c)));
      o += buf;
    } else {
      o += c;
    }
  }
  return o;
}

/// One emitter owns both the legacy cull item and the P21 decisional item, so the two views
/// of the same frame can never drift apart.
void emit_cull_item_json(std::ostringstream& os, const CullResult& r,
                         const CullDecisionOutput* decision, const CullFrameExtras* extras) {
  os << "    {\"path\":\"" << json_escape_local(r.path) << "\""
     << ",\"ok\":" << (r.ok ? "true" : "false")
     << ",\"backend\":\"" << (r.ok ? r.backend : std::string("failed")) << "\""
     << ",\"error\":\"" << json_escape_local(r.ok ? std::string() : r.error) << "\""
     << ",\"burst_id\":\"" << r.burst_id << "\""
     << ",\"cull_score\":" << r.cull_score
     << ",\"pick_flag\":\"" << r.pick_flag << "\""
     << ",\"raw_sharpness\":" << r.raw_sharpness
     << ",\"focus_sharpness\":" << r.focus_sharpness
     << ",\"face_count\":" << r.face_count
     << ",\"eyes_open\":" << (r.eyes_open ? "true" : "false")
     << ",\"eyes_detected_count\":" << r.eyes_detected_count
     << ",\"eyes_closed_count\":" << r.eyes_closed_count
     << ",\"eye_closed_confidence\":" << r.eye_closed_confidence
     << ",\"min_eye_aspect_ratio\":" << r.min_eye_aspect_ratio
     << ",\"mean_luma\":" << r.mean_luma
     << ",\"clip_hi_pct\":" << r.clip_hi_pct
     << ",\"clip_lo_pct\":" << r.clip_lo_pct
     << ",\"dynamic_range_stops\":" << r.dynamic_range_stops
     << ",\"suggested_ev\":" << r.suggested_ev
     << ",\"suggested_wb_r\":" << r.suggested_wb_r
     << ",\"suggested_wb_b\":" << r.suggested_wb_b
     << ",\"dhash_64\":\"" << r.dhash_64 << "\""
     << ",\"has_dhash\":" << (r.has_dhash ? "true" : "false")
     << ",\"timestamp_sec\":" << r.timestamp_sec
     << ",\"iso\":" << r.iso
     << ",\"horizon_angle_deg\":" << r.horizon_angle_deg;
  if (r.has_subject_box) {
    os << ",\"subject_box\":[" << r.subject_box[0] << "," << r.subject_box[1] << ","
       << r.subject_box[2] << "," << r.subject_box[3] << "]";
  }
  os << ",\"reject_reasons\":[";
  for (size_t k = 0; k < r.reject_reasons.size(); ++k) {
    if (k) os << ",";
    os << "\"" << r.reject_reasons[k] << "\"";
  }
  os << "],\"suspect_reasons\":[";
  for (size_t k = 0; k < r.suspect_reasons.size(); ++k) {
    if (k) os << ",";
    os << "\"" << r.suspect_reasons[k] << "\"";
  }
  os << "],\"cpu_ms\":" << r.cpu_ms
     << ",\"wall_ms\":" << r.wall_ms
     << ",\"ms\":" << r.ms;
  if (decision != nullptr) {
    os << ",\"composite_score\":" << decision->composite_score
       << ",\"burst_policy_id\":\"" << json_escape_local(decision->burst_id) << "\""
       << ",\"is_burst_winner\":" << (decision->is_burst_winner ? "true" : "false")
       << ",\"decision_mode\":\"" << json_escape_local(decision->decision_mode) << "\""
       << ",\"flag\":\"" << json_escape_local(decision->flag) << "\""
       << ",\"star_rating\":" << decision->star_rating
       << ",\"color_label\":\"" << json_escape_local(decision->color_label) << "\""
       << ",\"unresolved_review\":" << (decision->unresolved_review ? "true" : "false")
       << ",\"reasons\":[";
    for (size_t k = 0; k < decision->reasons.size(); ++k) {
      if (k) os << ",";
      os << "\"" << json_escape_local(decision->reasons[k]) << "\"";
    }
    os << "],\"review_notes\":[";
    for (size_t k = 0; k < decision->review_notes.size(); ++k) {
      if (k) os << ",";
      os << "\"" << json_escape_local(decision->review_notes[k]) << "\"";
    }
    os << "]";
  }
  if (extras != nullptr) {
    if (extras->has_decisional) {
      os << ",\"keeper_score_1to10\":" << extras->keeper_score_1_10
         << ",\"blur_noul\":" << extras->blur_noul
         << ",\"under_noul\":" << extras->under_noul
         << ",\"hiclip_noul\":" << extras->hiclip_noul
         << ",\"denoise_noul\":" << extras->denoise_noul;
    }
    if (!extras->crop_candidates_json.empty()) os << ",\"crop_candidates\":" << extras->crop_candidates_json;
    if (!extras->auto_triggers_json.empty()) os << ",\"auto_triggers\":" << extras->auto_triggers_json;
    if (!extras->style_suggest_json.empty()) os << ",\"style_suggest\":" << extras->style_suggest_json;
  }
  os << "}";
}

}  // namespace

std::vector<CullResult> cull_images_streaming(const std::vector<std::string>& paths,
                                              const CullStreamOptions& opts,
                                              double& out_total_ms) {
  const double t0 = now_ms();
  std::vector<CullResult> results(paths.size());
  const size_t count = paths.size();
  const uint32_t thumb_long_side = opts.thumb_long_side;
  const bool wants_thumb = thumb_long_side > 0;
  const bool wants_stream = static_cast<bool>(opts.on_ready);

  /// HW: one bounded std::thread pool instead of dispatch_apply, so the same cull runs on a
  /// HW: Linux host with no GCD; every frame still lands at its own index.
  bt::platform::parallel_for(count, [&](size_t idx) {
    std::string thumb_b64;
    uint32_t thumb_edge = 0;
    results[idx] = analyze_one_cull(paths[idx], thumb_long_side,
                                    wants_thumb ? &thumb_b64 : nullptr,
                                    wants_thumb ? &thumb_edge : nullptr);
    if (wants_stream) {
      opts.on_ready(idx, results[idx], std::move(thumb_b64), thumb_edge);
    }
  });

  const std::vector<std::string> burst_ids = assign_burst_ids(paths);
  for (size_t i = 0; i < results.size(); ++i) results[i].burst_id = burst_ids[i];

  std::sort(results.begin(), results.end(), [](const CullResult& a, const CullResult& b) {
    return cull_item_before(a.cull_score, a.path, b.cull_score, b.path);
  });
  out_total_ms = now_ms() - t0;
  return results;
}

std::vector<CullResult> cull_images(const std::vector<std::string>& paths, double& out_total_ms) {
  return cull_images_streaming(paths, CullStreamOptions{}, out_total_ms);
}

std::string format_cull_json(const std::vector<CullResult>& results, double total_ms) {
  int picks = 0, reviews = 0, rejects = 0;
  for (const auto& r : results) {
    if (r.pick_flag == "pick") ++picks;
    else if (r.pick_flag == "reject") ++rejects;
    else ++reviews;
  }
  std::ostringstream os;
  os << std::fixed << std::setprecision(3);
  double per_image_sum = 0.0;
  double cpu_total = 0.0;
  for (const auto& r : results) {
    per_image_sum += r.ms;
    cpu_total += r.cpu_ms;
  }
  const double ms_per_image = results.empty() ? 0.0 : per_image_sum / double(results.size());
  os << "{\n"
     << "  \"ok\": true,\n"
     << "  \"count\": " << results.size() << ",\n"
     << "  \"total_ms\": " << total_ms << ",\n"
     << "  \"ms_per_image\": " << ms_per_image << ",\n"
     << "  \"cpu_ms_total\": " << cpu_total << ",\n"
     << "  \"summary\": {\"picks\": " << picks << ", \"reviews\": " << reviews << ", \"rejects\": " << rejects << "},\n"
     << "  \"items\": [\n";
  for (size_t i = 0; i < results.size(); ++i) {
    if (i) os << ",\n";
    emit_cull_item_json(os, results[i], nullptr, nullptr);
  }
  os << "\n  ]\n}\n";
  return os.str();
}

std::string format_cull_report_json(const std::vector<CullResult>& results, double total_ms,
                                    const std::vector<CullDecisionOutput>& decisions,
                                    const CullPolicyOptions& opts,
                                    const std::map<std::string, CullFrameExtras>& extras_by_path,
                                    const CullPipelineStats* pipeline) {
  int picks = 0, reviews = 0, rejects = 0, unresolved_cnt = 0, hybrid = 0;
  for (const auto& d : decisions) {
    if (d.flag == "pick") ++picks;
    else if (d.flag == "reject") ++rejects;
    else ++reviews;
    if (d.unresolved_review) ++unresolved_cnt;
    if (d.decision_mode == "hybrid_decisional") ++hybrid;
  }
  int legacy_picks = 0, legacy_reviews = 0, legacy_rejects = 0;
  double per_image_sum = 0.0, cpu_total = 0.0;
  for (const auto& r : results) {
    if (r.pick_flag == "pick") ++legacy_picks;
    else if (r.pick_flag == "reject") ++legacy_rejects;
    else ++legacy_reviews;
    per_image_sum += r.ms;
    cpu_total += r.cpu_ms;
  }
  const double ms_per_image = results.empty() ? 0.0 : per_image_sum / double(results.size());
  std::string mode = "telemetry_only";
  if (hybrid > 0) mode = (hybrid == static_cast<int>(decisions.size())) ? "hybrid_decisional" : "mixed_decisional";
  int target = 0;
  if (opts.cull_to_target_pct > 0) target = cull_target_count(decisions.size(), opts.cull_to_target_pct);

  std::ostringstream os;
  os << std::fixed << std::setprecision(3);
  os << "{\n"
     << "  \"ok\": true,\n"
     << "  \"policy\": \"p21-decisional-cull\",\n"
     << "  \"strictness\": \"" << cull_strictness_name(opts.strictness) << "\",\n"
     << "  \"decision_mode\": \"" << mode << "\",\n"
     << "  \"count\": " << results.size() << ",\n"
     << "  \"total_ms\": " << total_ms << ",\n"
     << "  \"ms_per_image\": " << ms_per_image << ",\n"
     << "  \"cpu_ms_total\": " << cpu_total << ",\n"
     << "  \"cull_to_target\": {\"pct\": " << opts.cull_to_target_pct << ", \"target\": " << target
     << ", \"selected\": " << picks << "},\n"
     << "  \"summary\": {\"picks\": " << legacy_picks << ", \"reviews\": " << legacy_reviews
     << ", \"rejects\": " << legacy_rejects << "},\n"
     << "  \"policy_summary\": {\"picks\": " << picks << ", \"reviews\": " << reviews
     << ", \"rejects\": " << rejects << ", \"unresolved\": " << unresolved_cnt << "},\n";
  if (pipeline != nullptr) {
    const double wall_ms = std::max(0.0, pipeline->wall_ms);
    const double photos_per_sec =
        wall_ms > 0.0 ? double(results.size()) * 1000.0 / wall_ms : 0.0;
    os << "  \"pipeline\": {\"mode\": \"" << json_escape_local(pipeline->mode) << "\""
       << ", \"count\": " << results.size()
       << ", \"telemetry_ms\": " << pipeline->telemetry_ms
       << ", \"model_start_ms\": " << pipeline->model_start_ms
       << ", \"infer_total_ms\": " << pipeline->infer_total_ms
       << ", \"wall_ms\": " << wall_ms
       << ", \"photos_per_sec\": " << photos_per_sec << "},\n";
  }
  std::unordered_map<std::string, const CullDecisionOutput*> decision_by_path;
  decision_by_path.reserve(decisions.size() + 1);
  for (const auto& d : decisions) decision_by_path.emplace(d.path, &d);
  os << "  \"items\": [\n";
  for (size_t i = 0; i < results.size(); ++i) {
    if (i) os << ",\n";
    const CullDecisionOutput* decision = nullptr;
    auto dit = decision_by_path.find(results[i].path);
    if (dit != decision_by_path.end()) decision = dit->second;
    const CullFrameExtras* extras = nullptr;
    auto it = extras_by_path.find(results[i].path);
    if (it != extras_by_path.end()) extras = &it->second;
    emit_cull_item_json(os, results[i], decision, extras);
  }
  os << "\n  ]\n}\n";
  return os.str();
}

bool solve_match_look(const std::vector<std::string>& ref_paths,
                      const std::string& target_path,
                      const MatchLookOptions& opts,
                      PipeState& out_state,
                      MatchLookReport& out_report,
                      MetalEngine* engine_opt) {
  (void)ref_paths;
  (void)target_path;
  (void)opts;
  (void)out_state;
  (void)engine_opt;
  out_report = MatchLookReport{};
  out_report.ok = false;
  out_report.error = "MATCH_SOLVER_UNSUPPORTED_ON_LINUX: solve_match_look optimizes against "
                     "the live GPU inverse-grade renderer, which a headless Linux build does "
                     "not have; refusing to return an unsolved look as if it matched";
  return false;
}

bool solve_auto_grade(const std::string& target_path,
                      float impact,
                      PipeState& out_state,
                      MatchLookReport& out_report) {
  (void)target_path;
  (void)impact;
  (void)out_state;
  out_report = MatchLookReport{};
  out_report.ok = false;
  out_report.error = "MATCH_SOLVER_UNSUPPORTED_ON_LINUX: solve_auto_grade optimizes against "
                     "the live GPU renderer, which a headless Linux build does not have";
  return false;
}

}  // namespace bt
