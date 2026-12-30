/// P28-B2 — portable C++20 RAW decode for headless Linux (zero Apple frameworks).
///
/// The vendored static LibRaw 0.23+ decode (native Sony A7 V ARW 6.0 / compression 32766)
/// is the whole ladder here: there is no CoreImage CIRAWFilter and no ImageIO on Linux, so
/// an undecodable file fails with the same typed `DecodeDiagnostic` (camera identity +
/// compression tag) instead of a second backend pretending to recover it.
///
/// HW: the sensor plane comes back as a host allocation, never a Metal buffer, so a caller
/// HW: uploads the Bayer u16 straight into its own GPU buffer and frees the unpack memory
/// HW: immediately — a 60 MP frame is 120 MiB and the 14 GiB UMA host must not hold it twice.

#include "core/raw_loader.h"

#include "core/camera_profiles.h"
#include "core/time_util.h"

#include <libraw/libraw.h>
#include <turbojpeg.h>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <memory>
#include <vector>

namespace bt {

const char* raw_backend_name(RawBackend b) {
  switch (b) {
    case RawBackend::LibRaw: return "libraw";
    case RawBackend::CoreImageRaw: return "ciraw";
    case RawBackend::ImageIoRgb: return "imageio-rgb";
    case RawBackend::None: break;
  }
  return "none";
}

const char* raw_backend_json_name(RawBackend b) {
  if (b == RawBackend::None) return "failed";
  return raw_backend_name(b);
}

const char* raw_decode_status_name(RawDecodeStatus s) {
  switch (s) {
    case RawDecodeStatus::Ok: return "OK";
    case RawDecodeStatus::FileNotFound: return "FILE_NOT_FOUND";
    case RawDecodeStatus::UnsupportedRawCompression: return "UNSUPPORTED_RAW_COMPRESSION";
    case RawDecodeStatus::DecodeFailed: return "DECODE_FAILED";
  }
  return "DECODE_FAILED";
}

std::string DecodeDiagnostic::message() const {
  if (status == RawDecodeStatus::Ok) return "OK";
  return std::string(raw_decode_status_name(status)) + ": " + detail;
}

namespace {

void mat3_mul(const float A[9], const float B[9], float C[9]) {
  for (int r = 0; r < 3; ++r) {
    for (int c = 0; c < 3; ++c) {
      C[r * 3 + c] = A[r * 3 + 0] * B[0 * 3 + c] +
                     A[r * 3 + 1] * B[1 * 3 + c] +
                     A[r * 3 + 2] * B[2 * 3 + c];
    }
  }
}

/// Linear sRGB (D65) -> Linear Rec2020 (D65), identical to the Apple ladder's constant so a
/// frame decoded on Linux carries the same cam_to_rec2020 matrix as on macOS.
constexpr float kSrgbToRec2020[9] = {
    0.6274039f, 0.3292830f, 0.0433131f,
    0.0690973f, 0.9195404f, 0.0113623f,
    0.0163914f, 0.0880133f, 0.8955953f,
};

/// A bare model token like "12" is not a usable camera identity.
bool model_is_weak(const std::string& model) {
  if (model.empty()) return true;
  return std::all_of(model.begin(), model.end(), [](char c) {
    return c >= '0' && c <= '9';
  });
}

std::string format_libraw_timestamp(time_t t) {
  if (t <= 0) return {};
  std::tm tm {};
  /// WHY: LibRaw decodes EXIF's timezone-less timestamp into local time, so formatting it
  /// WHY: back with localtime reproduces the original wall-clock string on Linux too.
  if (!localtime_r(&t, &tm)) return {};
  char buf[32];
  std::strftime(buf, sizeof(buf), "%Y:%m:%d %H:%M:%S", &tm);
  return buf;
}

void apply_scan_optics(const TiffHeaderScan& scan, RawImageInfo& info) {
  const TiffOpticsData& opt = scan.optics;
  if (!opt.has_dist && !opt.has_vig && !opt.has_tca) return;
  info.auto_lens_k1 = opt.k1;
  info.auto_lens_k2 = opt.k2;
  info.auto_lens_tca_r = opt.tca_r;
  info.auto_lens_tca_b = opt.tca_b;
  info.auto_lens_vig = opt.vig;
  info.has_verified_optical_profile = (opt.has_dist || opt.has_vig);
  info.auto_lens_source = info.has_verified_optical_profile && !opt.source.empty()
      ? opt.source
      : "none_sharpness_only";
}

int32_t libraw_flip_to_exif_orient(int32_t flip) {
  switch (flip) {
    case 3: return 3;
    case 5: return 8;
    case 6: return 6;
    default: return 1;
  }
}

bool has_rgb_container_ext(const std::string& path) {
  auto dot = path.rfind('.');
  if (dot == std::string::npos) return false;
  std::string ext = path.substr(dot + 1);
  std::transform(ext.begin(), ext.end(), ext.begin(), ::tolower);
  return (ext == "heic" || ext == "heif" || ext == "jpg" || ext == "jpeg" ||
          ext == "png" || ext == "tif" || ext == "tiff" || ext == "webp");
}

CfaPattern detect_cfa(const libraw_iparams_t& ip, uint32_t left, uint32_t top) {
  auto c_at = [&](int y, int x) -> int {
    const unsigned f = ip.filters;
    return int((f >> ((((y + int(top)) << 1 & 14) + ((x + int(left)) & 1)) << 1)) & 3u);
  };
  int c00 = c_at(0, 0);
  int c01 = c_at(0, 1);
  int c10 = c_at(1, 0);
  int c11 = c_at(1, 1);
  if (c00 == 0 && c11 == 2) return CfaPattern::RGGB;
  if (c00 == 2 && c11 == 0) return CfaPattern::BGGR;
  if (c01 == 0 && c10 == 2) return CfaPattern::GRBG;
  if (c01 == 2 && c10 == 0) return CfaPattern::GBRG;
  return CfaPattern::RGGB;
}

bool fill_dng_color_profile(const TiffHeaderScan& scan, const libraw_dng_color_t* lr_color,
                            const libraw_dng_levels_t* lr_levels, DngColorProfile& out) {
  out = DngColorProfile{};
  if (scan.dng_color.valid) {
    out = scan.dng_color;
    return true;
  }
  if (!lr_color) return false;
  const bool has1 = std::fabs(lr_color[0].colormatrix[0][0]) + std::fabs(lr_color[0].colormatrix[0][1]) +
                        std::fabs(lr_color[0].colormatrix[0][2]) + std::fabs(lr_color[0].colormatrix[1][1]) > 1e-4f;
  if (!has1) return false;
  auto read_cm = [](const float src[4][3], float dst[9]) {
    for (int r = 0; r < 3; ++r)
      for (int c = 0; c < 3; ++c) dst[r * 3 + c] = src[r][c];
  };
  auto read_cc = [](const float src[4][4], float dst[9]) {
    for (int r = 0; r < 3; ++r)
      for (int c = 0; c < 3; ++c) dst[r * 3 + c] = src[r][c];
  };
  auto read_fm = [](const float src[3][4], float dst[9]) {
    for (int r = 0; r < 3; ++r)
      for (int c = 0; c < 3; ++c) dst[r * 3 + c] = src[r][c];
  };
  auto any9 = [](const float m[9]) {
    float s = 0.0f;
    for (int i = 0; i < 9; ++i) s += std::fabs(m[i]);
    return s > 1e-4f;
  };
  read_cm(lr_color[0].colormatrix, out.color_matrix1);
  read_cc(lr_color[0].calibration, out.calibration1);
  read_fm(lr_color[0].forwardmatrix, out.forward_matrix1);
  out.illuminant1 = int32_t(lr_color[0].illuminant);
  read_cm(lr_color[1].colormatrix, out.color_matrix2);
  out.has_dual = any9(out.color_matrix2);
  if (out.has_dual) {
    read_cc(lr_color[1].calibration, out.calibration2);
    read_fm(lr_color[1].forwardmatrix, out.forward_matrix2);
    out.illuminant2 = int32_t(lr_color[1].illuminant);
  } else {
    for (int i = 0; i < 9; ++i) {
      out.color_matrix2[i] = out.color_matrix1[i];
      out.calibration2[i] = out.calibration1[i];
      out.forward_matrix2[i] = out.forward_matrix1[i];
    }
    out.illuminant2 = out.illuminant1;
  }
  out.has_forward = any9(out.forward_matrix1);
  out.has_forward_dual = out.has_forward && any9(out.forward_matrix2);
  out.has_calibration = any9(out.calibration1);
  if (!out.has_calibration) {
    const float eye[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
    for (int i = 0; i < 9; ++i) {
      out.calibration1[i] = eye[i];
      out.calibration2[i] = eye[i];
    }
  }
  out.cct1 = dng_illuminant_cct(out.illuminant1);
  out.cct2 = dng_illuminant_cct(out.illuminant2);
  if (lr_levels) {
    if (lr_levels->asshotneutral[0] > 0.0f && lr_levels->asshotneutral[1] > 0.0f &&
        lr_levels->asshotneutral[2] > 0.0f) {
      for (int i = 0; i < 3; ++i) out.as_shot_neutral[i] = lr_levels->asshotneutral[i];
      out.has_as_shot_neutral = true;
    }
    if (lr_levels->analogbalance[0] > 0.0f && lr_levels->analogbalance[1] > 0.0f &&
        lr_levels->analogbalance[2] > 0.0f) {
      for (int i = 0; i < 3; ++i) out.analog_balance[i] = lr_levels->analogbalance[i];
    }
    if (lr_levels->baseline_exposure > -100.0f && lr_levels->baseline_exposure < 100.0f) {
      out.baseline_exposure = lr_levels->baseline_exposure;
      out.has_baseline_exposure = true;
    }
  }
  out.valid = true;
  out.from_tiff = false;
  return true;
}

/// Bilinear fit of an RGBA8 preview down to `max_dim` on the long edge (never enlarges).
void fit_rgba8_down(uint32_t max_dim, std::vector<uint8_t>& rgba, uint32_t& w, uint32_t& h) {
  if (max_dim == 0 || w == 0 || h == 0) return;
  const uint32_t long_edge = std::max(w, h);
  if (long_edge <= max_dim) return;
  const double scale = double(max_dim) / double(long_edge);
  const uint32_t tw = std::max(1u, uint32_t(std::lround(double(w) * scale)));
  const uint32_t th = std::max(1u, uint32_t(std::lround(double(h) * scale)));
  std::vector<uint8_t> dst(size_t(tw) * th * 4);
  const double sx_scale = double(w) / double(tw);
  const double sy_scale = double(h) / double(th);
  for (uint32_t dy = 0; dy < th; ++dy) {
    const double sy = std::clamp((double(dy) + 0.5) * sy_scale - 0.5, 0.0, double(h - 1));
    const uint32_t y0 = uint32_t(sy);
    const uint32_t y1 = std::min(y0 + 1u, h - 1u);
    const double fy = sy - double(y0);
    for (uint32_t dx = 0; dx < tw; ++dx) {
      const double sx = std::clamp((double(dx) + 0.5) * sx_scale - 0.5, 0.0, double(w - 1));
      const uint32_t x0 = uint32_t(sx);
      const uint32_t x1 = std::min(x0 + 1u, w - 1u);
      const double fx = sx - double(x0);
      for (int c = 0; c < 4; ++c) {
        const double top = double(rgba[(size_t(y0) * w + x0) * 4 + c]) * (1.0 - fx) +
                           double(rgba[(size_t(y0) * w + x1) * 4 + c]) * fx;
        const double bot = double(rgba[(size_t(y1) * w + x0) * 4 + c]) * (1.0 - fx) +
                           double(rgba[(size_t(y1) * w + x1) * 4 + c]) * fx;
        dst[(size_t(dy) * tw + dx) * 4 + c] = uint8_t(std::lround(top * (1.0 - fy) + bot * fy));
      }
    }
  }
  rgba.swap(dst);
  w = tw;
  h = th;
}

bool decode_jpeg_rgba(const uint8_t* data, size_t len, uint32_t max_dim, PreviewThumb& out) {
  if (!data || len < 2) return false;
  tjhandle tj = tjInitDecompress();
  if (!tj) return false;
  int jw = 0, jh = 0, subsamp = 0, colorspace = 0;
  bool ok = false;
  const unsigned long jlen = static_cast<unsigned long>(len);
  if (tjDecompressHeader3(tj, data, jlen, &jw, &jh, &subsamp, &colorspace) == 0 &&
      jw > 0 && jh > 0) {
    std::vector<uint8_t> rgba(size_t(jw) * size_t(jh) * 4u);
    if (tjDecompress2(tj, data, jlen, rgba.data(), jw, 0, jh, TJPF_RGBA,
                      TJFLAG_FASTDCT) == 0) {
      out.width = uint32_t(jw);
      out.height = uint32_t(jh);
      out.rgba = std::move(rgba);
      fit_rgba8_down(max_dim, out.rgba, out.width, out.height);
      ok = true;
    }
  }
  tjDestroy(tj);
  return ok;
}

bool bitmap_rgb_to_rgba(const unsigned char* src, uint32_t w, uint32_t h, int colors,
                        uint32_t max_dim, PreviewThumb& out) {
  if (!src || w == 0 || h == 0 || colors != 3) return false;
  out.width = w;
  out.height = h;
  out.rgba.assign(size_t(w) * h * 4, 255);
  for (size_t i = 0, n = size_t(w) * h; i < n; ++i) {
    out.rgba[i * 4 + 0] = src[i * 3 + 0];
    out.rgba[i * 4 + 1] = src[i * 3 + 1];
    out.rgba[i * 4 + 2] = src[i * 3 + 2];
  }
  fit_rgba8_down(max_dim, out.rgba, out.width, out.height);
  return true;
}

/// Single LibRaw backend: open -> unpack -> copy the u16 sensor plane out of the unpack
/// buffer, then fill RawImageInfo + DNG 1.4 colour exactly as the Apple ladder does.
bool load_raw_with_libraw_host(const std::string& path, const TiffHeaderScan& scan,
                               LoadedRaw& out, double t0, std::string& err) {
  out = LoadedRaw{};
  /// WHY: sizeof(LibRaw) > 512 KB, so heap-allocate it and never put it on a worker stack.
  auto lr_ptr = std::make_unique<LibRaw>();
  LibRaw& lr = *lr_ptr;
  int rc = lr.open_file(path.c_str());
  if (rc != LIBRAW_SUCCESS) {
    err = std::string("open_file failed: ") + libraw_strerror(rc);
    return false;
  }
  rc = lr.unpack();
  if (rc != LIBRAW_SUCCESS) {
    err = std::string("unpack failed: ") + libraw_strerror(rc);
    return false;
  }

  const auto& sz = lr.imgdata.sizes;
  const auto& col = lr.imgdata.color;
  const auto& ip = lr.imgdata.idata;
  const auto& oth = lr.imgdata.other;
  const bool is_xtrans = (ip.filters == 9);

  const uint16_t* raw_img = lr.imgdata.rawdata.raw_image;
  if (!raw_img) {
    err = is_xtrans ? "file does not contain X-Trans 16-bit CFA data"
                    : "file does not contain Bayer 16-bit CFA data";
    return false;
  }

  out.info.is_rgb_input = false;
  out.info.is_xtrans = is_xtrans;
  if (is_xtrans) {
    bool has_abs = false;
    for (int y = 0; y < 6 && !has_abs; ++y)
      for (int x = 0; x < 6; ++x)
        if (ip.xtrans_abs[y][x] != 0) { has_abs = true; break; }
    for (int y = 0; y < 6; ++y) {
      for (int x = 0; x < 6; ++x) {
        const int t = has_abs
            ? int(ip.xtrans_abs[y][x])
            : int(ip.xtrans[(y - int(sz.top_margin % 6u) + 6) % 6]
                           [(x - int(sz.left_margin % 6u) + 6) % 6]);
        out.info.xtrans[y][x] = uint8_t((t >= 0 && t <= 2) ? t : 1);
      }
    }
  }
  out.info.raw_width = sz.raw_width;
  out.info.raw_height = sz.raw_height;
  out.info.crop_left = sz.left_margin;
  out.info.crop_top = sz.top_margin;
  out.info.width = sz.width;
  out.info.height = sz.height;
  out.info.rawprepare_width = sz.width;
  out.info.rawprepare_height = sz.height;
  out.info.exif_width = (sz.iwidth > 0) ? sz.iwidth : sz.width;
  out.info.exif_height = (sz.iheight > 0) ? sz.iheight : sz.height;
  out.info.flip = sz.flip;
  out.info.exif_orientation = libraw_flip_to_exif_orient(sz.flip);
  if (!out.info.is_xtrans) out.info.cfa = detect_cfa(ip, sz.left_margin, sz.top_margin);
  out.info.make = ip.make;
  out.info.model = ip.model;
  out.info.lens_name = lr.imgdata.lens.Lens;
  out.info.focal_mm = oth.focal_len;
  out.info.iso = oth.iso_speed;
  out.info.shutter = oth.shutter;
  out.info.aperture = oth.aperture;

  {
    out.info.capture_datetime = !scan.datetime.empty()
        ? scan.datetime
        : format_libraw_timestamp(oth.timestamp);
    if (out.info.iso <= 0.0f && scan.iso > 0.0f) out.info.iso = scan.iso;
    if (out.info.make.empty() && !scan.make.empty()) out.info.make = scan.make;
    if (out.info.lens_name.empty() && !scan.lens_model.empty()) out.info.lens_name = scan.lens_model;
    if (out.info.focal_mm <= 0.0f && scan.focal_length > 0.0f) out.info.focal_mm = scan.focal_length;
    if (out.info.shutter <= 0.0f && scan.exposure_time > 0.0f) out.info.shutter = scan.exposure_time;
    if (out.info.aperture <= 0.0f && scan.f_number > 0.0f) out.info.aperture = scan.f_number;

    auto merge_model = [&](const std::string& cand_make, const std::string& cand_model) {
      if (!cand_model.empty() && !model_is_weak(cand_model)) {
        out.info.model = cand_model;
      } else if (!cand_model.empty() || !cand_make.empty()) {
        const std::string mk = cand_make.empty() ? out.info.make : cand_make;
        const std::string md = cand_model.empty() ? out.info.model : cand_model;
        out.info.model = mk.empty() ? md : (md.empty() ? mk : mk + " " + md);
      }
    };
    if (model_is_weak(out.info.model)) {
      if (!scan.unique_model.empty() && !model_is_weak(scan.unique_model)) {
        out.info.model = scan.unique_model;
      } else {
        merge_model(scan.make, scan.model);
      }
    }
  }

  {
    out.info.has_auto_lens = true;
    out.info.has_verified_optical_profile = false;
    out.info.auto_lens_source = "none_sharpness_only";
    out.info.auto_lens_k1 = 0.0f;
    out.info.auto_lens_k2 = 0.0f;
    out.info.auto_lens_tca_r = 1.0f;
    out.info.auto_lens_tca_b = 1.0f;
    out.info.auto_lens_vig = 0.0f;
    out.info.auto_lens_sharpness = 0.45f;
    apply_scan_optics(scan, out.info);
  }

  for (int i = 0; i < 4; ++i) {
    float bl = float(col.black) + float(col.cblack[i]);
    if (col.cblack[4] == 2 && col.cblack[5] == 2) {
      bl = float(col.black) + float(col.cblack[6 + i]);
    }
    out.info.black[i] = bl;
  }
  out.info.white = (col.maximum > 0) ? float(col.maximum) : 16383.0f;

  float gmul = (col.cam_mul[1] > 1e-6f) ? col.cam_mul[1] : 1.0f;
  out.info.wb_mul[0] = (col.cam_mul[0] > 1e-6f) ? (col.cam_mul[0] / gmul) : 1.0f;
  out.info.wb_mul[1] = 1.0f;
  out.info.wb_mul[2] = (col.cam_mul[2] > 1e-6f) ? (col.cam_mul[2] / gmul) : 1.0f;
  out.info.wb_mul[3] = 1.0f;

  float cam_to_srgb[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
  float sum_abs = 0.0f;
  for (int r = 0; r < 3; ++r) {
    for (int c = 0; c < 3; ++c) {
      cam_to_srgb[r * 3 + c] = col.rgb_cam[r][c];
      sum_abs += std::fabs(col.rgb_cam[r][c]);
    }
  }
  if (sum_abs > 0.5f) {
    for (int r = 0; r < 3; ++r) {
      float rs = cam_to_srgb[r * 3 + 0] + cam_to_srgb[r * 3 + 1] + cam_to_srgb[r * 3 + 2];
      if (std::fabs(rs) > 1e-5f) {
        cam_to_srgb[r * 3 + 0] /= rs;
        cam_to_srgb[r * 3 + 1] /= rs;
        cam_to_srgb[r * 3 + 2] /= rs;
      }
    }
  } else {
    float eye[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
    std::memcpy(cam_to_srgb, eye, sizeof(eye));
  }
  std::memcpy(out.info.cam_to_srgb, cam_to_srgb, sizeof(cam_to_srgb));
  mat3_mul(kSrgbToRec2020, cam_to_srgb, out.info.cam_to_rec2020);

  if (fill_dng_color_profile(scan, &col.dng_color[0], &col.dng_levels, out.info.dng) &&
      out.info.dng.valid) {
    DngColorProfile& prof = out.info.dng;
    float neutral[3];
    if (prof.has_as_shot_neutral) {
      neutral[0] = prof.as_shot_neutral[0];
      neutral[1] = prof.as_shot_neutral[1];
      neutral[2] = prof.as_shot_neutral[2];
    } else {
      neutral[0] = (out.info.wb_mul[0] > 1e-6f) ? 1.0f / out.info.wb_mul[0] : 1.0f;
      neutral[1] = 1.0f;
      neutral[2] = (out.info.wb_mul[2] > 1e-6f) ? 1.0f / out.info.wb_mul[2] : 1.0f;
    }
    float cct = 0.0f, tint = 0.0f, weight1 = 0.0f;
    if (dng_frame_solve(prof, neutral, cct, tint, weight1)) {
      prof.frame_cct = cct;
      prof.frame_tint = tint;
      prof.frame_weight1 = weight1;
    }
    float dng_matrix[9];
    if (dng_camera_to_rec2020(prof, neutral, dng_matrix)) {
      std::memcpy(out.info.cam_to_rec2020, dng_matrix, sizeof(dng_matrix));
    }
  } else {
    apply_builtin_camera_profile(out.info.make, out.info.model, out.info);
  }

  const size_t nbytes = size_t(sz.raw_width) * sz.raw_height * sizeof(uint16_t);
  void* buf = std::malloc(nbytes);
  if (!buf) {
    err = "Failed to allocate host buffer for RAW (" + std::to_string(nbytes) + " bytes)";
    return false;
  }
  std::memcpy(buf, raw_img, nbytes);
  out.raw_buffer = buf;
  out.info.decoder_backend = "libraw";
  out.info.load_ms = now_ms() - t0;
  /// WHY: the LibRaw object is destroyed on return, which releases its own unpack buffer,
  /// WHY: so the only surviving sensor copy is the caller-owned host block above.
  return true;
}

}  // namespace

bool load_raw_host(const std::string& path, LoadedRaw& out, std::string& err) {
  const double t0 = now_ms();
  out = LoadedRaw{};
  err.clear();
  std::error_code ec;
  if (!std::filesystem::exists(path, ec)) {
    out.diag.status = RawDecodeStatus::FileNotFound;
    out.diag.backend = RawBackend::None;
    out.diag.code = raw_decode_status_name(out.diag.status);
    out.diag.detail = "no such file: " + path;
    err = out.diag.message();
    return false;
  }

  /// WHY: an RGB container is never "recovered" through the RAW path on Linux either — it
  /// WHY: would export an 8-bit preview as a graded scene-linear RAW.
  if (has_rgb_container_ext(path)) {
    out.diag.status = RawDecodeStatus::DecodeFailed;
    out.diag.backend = RawBackend::None;
    out.diag.code = raw_decode_status_name(out.diag.status);
    out.diag.detail = "RGB container scene-linear decode has no Linux backend: " + path;
    out.diag.backend_attempts.push_back("imageio-rgb: unavailable on Linux");
    err = out.diag.message();
    return false;
  }

  TiffHeaderScan scan;
  tiff_scan_header(path, scan, /*want_dng_color=*/true, /*want_optics=*/true);

  std::string libraw_err;
  if (load_raw_with_libraw_host(path, scan, out, t0, libraw_err)) {
    out.diag.status = RawDecodeStatus::Ok;
    out.diag.backend = RawBackend::LibRaw;
    out.diag.code = raw_decode_status_name(out.diag.status);
    out.diag.make = out.info.make;
    out.diag.model = out.info.model;
    out.diag.compression = scan.compression;
    out.diag.backend_attempts.push_back("libraw: ok");
    return true;
  }

  const std::string make = scan.make;
  const std::string model = scan.model;
  const int64_t compression = scan.compression;
  const std::string attempt = std::string("libraw: ") + libraw_err;
  out = LoadedRaw{};

  const bool unsupported_compression =
      compression > 1 || libraw_err.find("Unsupported") != std::string::npos ||
      libraw_err.find("unsupported") != std::string::npos;
  out.diag.status = unsupported_compression ? RawDecodeStatus::UnsupportedRawCompression
                                            : RawDecodeStatus::DecodeFailed;
  out.diag.backend = RawBackend::None;
  out.diag.code = raw_decode_status_name(out.diag.status);
  out.diag.make = make;
  out.diag.model = model;
  out.diag.compression = compression;
  out.diag.backend_attempts.push_back(attempt);

  std::string ident = make;
  if (!model.empty()) ident += ident.empty() ? model : (" " + model);
  if (ident.empty()) ident = "unknown camera";
  std::string detail = ident;
  if (compression > 0) detail += " (compression " + std::to_string(compression) + ")";
  detail += "; " + attempt;
  out.diag.detail = detail;
  err = out.diag.message();
  return false;
}

void free_loaded_raw_host(LoadedRaw& out) {
  if (out.raw_buffer) {
    std::free(out.raw_buffer);
    out.raw_buffer = nullptr;
  }
}

size_t loaded_raw_host_bytes(const LoadedRaw& out) {
  if (!out.raw_buffer) return 0;
  return size_t(out.info.raw_width) * size_t(out.info.raw_height) * sizeof(uint16_t);
}

namespace {

/// Reads one PFM header token, skipping whitespace and '#' comment lines, exactly like the
/// Apple mask decoder's header grammar.
bool next_pfm_token(FILE* fp, long* out_value) {
  int c = 0;
  while ((c = std::fgetc(fp)) != EOF) {
    if (c == '#') {
      while ((c = std::fgetc(fp)) != EOF && c != '\n') {}
      continue;
    }
    if (!std::isspace(c)) break;
  }
  if (c == EOF) return false;
  char buf[32] = {};
  size_t n = 0;
  while (c != EOF && !std::isspace(c) && n + 1 < sizeof(buf)) {
    buf[n++] = char(c);
    c = std::fgetc(fp);
  }
  buf[n] = '\0';
  if (n == 0) return false;
  char* end = nullptr;
  const long v = std::strtol(buf, &end, 10);
  if (end == buf) return false;
  *out_value = v;
  return true;
}

bool png_dimensions(const std::string& path, uint32_t& out_w, uint32_t& out_h, std::string& err) {
  FILE* fp = std::fopen(path.c_str(), "rb");
  if (!fp) {
    err = "Cannot open raster mask image: " + path;
    return false;
  }
  uint8_t buf[24] = {};
  const size_t nr = std::fread(buf, 1, sizeof(buf), fp);
  std::fclose(fp);
  static const uint8_t kSig[8] = {0x89, 'P', 'N', 'G', 0x0D, 0x0A, 0x1A, 0x0A};
  if (nr < sizeof(buf) || std::memcmp(buf, kSig, 8) != 0 ||
      std::memcmp(buf + 12, "IHDR", 4) != 0) {
    err = "Cannot read raster mask dimensions: " + path;
    return false;
  }
  const uint32_t w = (uint32_t(buf[16]) << 24) | (uint32_t(buf[17]) << 16) |
                     (uint32_t(buf[18]) << 8) | uint32_t(buf[19]);
  const uint32_t h = (uint32_t(buf[20]) << 24) | (uint32_t(buf[21]) << 16) |
                     (uint32_t(buf[22]) << 8) | uint32_t(buf[23]);
  if (w == 0 || h == 0) {
    err = "Invalid raster mask dimensions in: " + path;
    return false;
  }
  out_w = w;
  out_h = h;
  return true;
}

}  // namespace

bool probe_raster_mask_dims(const std::string& path,
                            uint32_t& out_w,
                            uint32_t& out_h,
                            std::string& err) {
  out_w = out_h = 0;
  FILE* fp = std::fopen(path.c_str(), "rb");
  if (!fp) {
    err = "Raster mask file not found: " + path;
    return false;
  }
  char hdr[2] = {};
  const size_t nr = std::fread(hdr, 1, 2, fp);
  if (nr == 2 && hdr[0] == 'P' && (hdr[1] == 'f' || hdr[1] == 'F')) {
    std::fclose(fp);
    auto parse_pfm_dims = [](FILE* f, uint32_t& w, uint32_t& h) -> bool {
      char magic[4] = {};
      if (std::fscanf(f, "%3s", magic) != 1) return false;
      if (std::strcmp(magic, "Pf") != 0 && std::strcmp(magic, "PF") != 0) return false;
      long dims[2] = {0, 0};
      for (int i = 0; i < 2; ++i) {
        if (!next_pfm_token(f, &dims[i])) return false;
      }
      float scale = 0.0f;
      if (std::fscanf(f, "%f", &scale) != 1 || scale == 0.0f) return false;
      if (dims[0] <= 0 || dims[1] <= 0) return false;
      w = uint32_t(dims[0]);
      h = uint32_t(dims[1]);
      return true;
    };
    FILE* rfp = std::fopen(path.c_str(), "rb");
    if (!rfp) {
      err = "Raster mask file not found: " + path;
      return false;
    }
    const bool ok = parse_pfm_dims(rfp, out_w, out_h);
    std::fclose(rfp);
    if (!ok) err = "Invalid PFM raster mask header: " + path;
    return ok;
  }
  std::fclose(fp);
  return png_dimensions(path, out_w, out_h, err);
}

bool extract_embedded_preview(const std::string& path,
                              uint32_t max_dim,
                              PreviewThumb& out) {
  const double t0 = now_ms();
  out = PreviewThumb{};
  {
    auto lr_ptr = std::make_unique<LibRaw>();
    LibRaw& lr = *lr_ptr;
    if (lr.open_file(path.c_str()) == LIBRAW_SUCCESS &&
        lr.unpack_thumb() == LIBRAW_SUCCESS) {
      const libraw_thumbnail_t& th = lr.imgdata.thumbnail;
      bool ok = false;
      if (th.thumb && th.tlength > 0) {
        if (th.tformat == LIBRAW_THUMBNAIL_JPEG) {
          ok = decode_jpeg_rgba(reinterpret_cast<const uint8_t*>(th.thumb), size_t(th.tlength),
                                max_dim, out);
        } else if (th.tformat == LIBRAW_THUMBNAIL_BITMAP && th.twidth > 0 && th.theight > 0) {
          ok = bitmap_rgb_to_rgba(reinterpret_cast<const unsigned char*>(th.thumb), th.twidth,
                                  th.theight, th.tcolors, max_dim, out);
        }
      }
      if (ok) {
        /// HW: LibRaw's software unpack is not the Apple Media Engine, so the flag stays
        /// HW: false and no caller can mistake it for the hardware decode path.
        out.used_media_engine = false;
        out.ms = now_ms() - t0;
        return true;
      }
    }
  }
  if (has_rgb_container_ext(path)) {
    FILE* fp = std::fopen(path.c_str(), "rb");
    if (fp) {
      std::fseek(fp, 0, SEEK_END);
      const long len = std::ftell(fp);
      std::rewind(fp);
      bool ok = false;
      if (len > 0 && len <= (64L << 20)) {
        std::vector<uint8_t> bytes(static_cast<size_t>(len));
        if (std::fread(bytes.data(), 1, bytes.size(), fp) == bytes.size()) {
          ok = decode_jpeg_rgba(bytes.data(), bytes.size(), max_dim, out);
        }
      }
      std::fclose(fp);
      if (ok) {
        out.used_media_engine = false;
        out.ms = now_ms() - t0;
        return true;
      }
    }
  }
  return false;
}

std::string diagnose_raw_file(const std::string& path) {
  TiffHeaderScan scan;
  tiff_scan_header(path, scan, /*want_dng_color=*/false, /*want_optics=*/false);
  const std::string make = scan.make;
  const std::string model = scan.model;
  if (!scan.any_diag && make.empty() && model.empty()) return {};

  std::string ident = make;
  if (!model.empty()) ident += ident.empty() ? model : (" " + model);
  if (ident.empty()) ident = "unknown camera";

  std::string out = (scan.compression > 1) ? "UNSUPPORTED_RAW_COMPRESSION" : "DECODE_FAILED";
  out += ": ";
  out += ident;
  if (scan.compression > 0) out += " (compression " + std::to_string(scan.compression) + ")";
  return out;
}

}  // namespace bt
