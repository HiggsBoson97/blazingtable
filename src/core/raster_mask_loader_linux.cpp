/// P28-B2 — portable C++20 raster mask decoder for headless Linux (zero Apple frameworks).
///
/// PNG 8/16-bit gray, RGB and RGBA via zlib inflate plus the PNG unfilter chain, and PFM
/// ('Pf'/'PF'). No libpng, no ImageIO: the only colour dependency is the exact integer
/// sample -> float [0..1] mapping below.
///
/// WHY: RGB/RGBA rasters fold to gray with Rec.709 luma weights (0.2126/0.7152/0.0722): the
/// WHY: Apple path asks CoreGraphics for a color-matched Gray16 conversion, which needs a
/// WHY: ColorSync colour engine Linux does not have, so this is the documented portable rule.

#include "core/raster_mask_loader.h"

#include <zlib.h>

#include <algorithm>
#include <cctype>
#include <new>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <sstream>
#include <vector>

namespace bt {

namespace {

bool parse_pfm_header(FILE* fp, uint32_t& out_w, uint32_t& out_h, bool& out_rgb, float& out_scale) {
  char magic[4] = {};
  if (std::fscanf(fp, "%3s", magic) != 1) return false;
  if (std::strcmp(magic, "Pf") == 0) out_rgb = false;
  else if (std::strcmp(magic, "PF") == 0) out_rgb = true;
  else return false;

  auto next_token = [&](char* buf, size_t cap) -> bool {
    int c = 0;
    while ((c = std::fgetc(fp)) != EOF) {
      if (c == '#') {
        while ((c = std::fgetc(fp)) != EOF && c != '\n') {}
        continue;
      }
      if (!std::isspace(c)) break;
    }
    if (c == EOF) return false;
    size_t n = 0;
    while (c != EOF && !std::isspace(c) && n + 1 < cap) {
      buf[n++] = char(c);
      c = std::fgetc(fp);
    }
    buf[n] = '\0';
    return n > 0;
  };

  char tok_w[64], tok_h[64], tok_s[64];
  if (!next_token(tok_w, sizeof(tok_w))) return false;
  if (!next_token(tok_h, sizeof(tok_h))) return false;
  if (!next_token(tok_s, sizeof(tok_s))) return false;
  long w = std::strtol(tok_w, nullptr, 10);
  long h = std::strtol(tok_h, nullptr, 10);
  float s = float(std::strtod(tok_s, nullptr));
  if (w <= 0 || h <= 0 || s == 0.0f) return false;
  out_w = uint32_t(w);
  out_h = uint32_t(h);
  out_scale = s;
  return true;
}

float swap_f32_endian(float v) {
  uint32_t u = 0;
  std::memcpy(&u, &v, sizeof(u));
  u = ((u & 0x000000FFu) << 24) | ((u & 0x0000FF00u) << 8) |
      ((u & 0x00FF0000u) >> 8) | ((u & 0xFF000000u) >> 24);
  float out = 0.0f;
  std::memcpy(&out, &u, sizeof(out));
  return out;
}

uint32_t be32(const uint8_t* p) {
  return (uint32_t(p[0]) << 24) | (uint32_t(p[1]) << 16) | (uint32_t(p[2]) << 8) | uint32_t(p[3]);
}

uint8_t paeth_predictor(int a, int b, int c) {
  const int p = a + b - c;
  const int pa = std::abs(p - a);
  const int pb = std::abs(p - b);
  const int pc = std::abs(p - c);
  if (pa <= pb && pa <= pc) return uint8_t(a);
  if (pb <= pc) return uint8_t(b);
  return uint8_t(c);
}

bool decode_png_f32(const std::string& path,
                    std::vector<float>& out_pixels,
                    uint32_t& out_w,
                    uint32_t& out_h,
                    std::string& err) {
  FILE* fp = std::fopen(path.c_str(), "rb");
  if (!fp) {
    err = "Cannot open raster mask image: " + path;
    return false;
  }
  std::fseek(fp, 0, SEEK_END);
  const long flen = std::ftell(fp);
  std::rewind(fp);
  std::vector<uint8_t> bytes;
  if (flen > 0) {
    if (flen > (256L << 20)) {
      std::fclose(fp);
      err = "PNG raster mask exceeds the 256 MiB decode bound: " + path;
      return false;
    }
    bytes.resize(size_t(flen));
    if (std::fread(bytes.data(), 1, bytes.size(), fp) != bytes.size()) {
      std::fclose(fp);
      err = "Truncated PNG raster mask: " + path;
      return false;
    }
  }
  std::fclose(fp);

  static const uint8_t kSig[8] = {0x89, 'P', 'N', 'G', 0x0D, 0x0A, 0x1A, 0x0A};
  if (bytes.size() < 8 || std::memcmp(bytes.data(), kSig, 8) != 0) {
    err = "Not a PNG raster mask image: " + path;
    return false;
  }

  uint32_t w = 0, h = 0;
  uint8_t bit_depth = 0, color_type = 0;
  bool have_ihdr = false;
  std::vector<uint8_t> idat;
  size_t at = 8;
  while (at + 12 <= bytes.size()) {
    const uint32_t len = be32(bytes.data() + at);
    const uint8_t* type = bytes.data() + at + 4;
    if (at + 12 + size_t(len) > bytes.size()) {
      err = "Truncated PNG chunk in raster mask: " + path;
      return false;
    }
    const uint8_t* data = bytes.data() + at + 8;
    const uint32_t crc_stored = be32(data + len);
    uLong crc = crc32(crc32(0L, Z_NULL, 0), type, 4);
    crc = crc32(crc, data, uInt(len));
    if (uint32_t(crc) != crc_stored) {
      err = "PNG chunk CRC mismatch in raster mask: " + path;
      return false;
    }
    if (std::memcmp(type, "IHDR", 4) == 0) {
      if (len != 13) {
        err = "Invalid PNG IHDR length in raster mask: " + path;
        return false;
      }
      w = be32(data);
      h = be32(data + 4);
      bit_depth = data[8];
      color_type = data[9];
      /// WHY: an interlaced PNG has a different row layout per pass, and no mask author
      /// WHY: writes one; failing loud beats silently decoding garbage.
      if (data[10] != 0 || data[11] != 0 || data[12] != 0) {
        err = "Unsupported PNG compression/filter/interlace mode in raster mask: " + path;
        return false;
      }
      have_ihdr = true;
    } else if (std::memcmp(type, "IDAT", 4) == 0) {
      idat.insert(idat.end(), data, data + len);
    } else if (std::memcmp(type, "IEND", 4) == 0) {
      break;
    }
    at += 12 + size_t(len);
  }
  if (!have_ihdr || w == 0 || h == 0) {
    err = "Invalid raster mask dimensions in: " + path;
    return false;
  }
  uint32_t channels = 0;
  switch (color_type) {
    case 0: channels = 1; break;                       // gray
    case 2: channels = 3; break;                       // RGB
    case 4: channels = 2; break;                       // gray + alpha
    case 6: channels = 4; break;                       // RGBA
    default:
      err = "Unsupported PNG colour type (" + std::to_string(int(color_type)) +
            ") in raster mask: " + path;
      return false;
  }
  if (bit_depth != 8 && bit_depth != 16) {
    err = "Unsupported PNG bit depth (" + std::to_string(int(bit_depth)) +
          ") in raster mask: " + path;
    return false;
  }
  const size_t sample_bytes = bit_depth / 8u;
  const size_t bpp = channels * sample_bytes;
  const uint64_t row_bytes_64 = uint64_t(w) * uint64_t(bpp);
  const uint64_t raw_len_64 = uint64_t(h) * (1u + row_bytes_64);
  if (idat.empty()) {
    err = "PNG raster mask carries no IDAT data: " + path;
    return false;
  }
  /// SAFETY: width/height/bit depth come from an untrusted header and the inflated sizes are
  /// SAFETY: derived from them, so the bound is checked on the DECODED size (the 256 MiB
  /// SAFETY: compressed-file cap says nothing about a 4 KiB deflate bomb). 64 Mpx keeps the
  /// SAFETY: raw plane, the filtered plane and the float mask inside ~1.5 GiB worst case.
  if (uint64_t(w) * uint64_t(h) > (uint64_t(1) << 26) || raw_len_64 > (uint64_t(1) << 30)) {
    err = "PNG raster mask dimensions (" + std::to_string(w) + "x" + std::to_string(h) +
          ", " + std::to_string(int(bit_depth)) + "-bit, " + std::to_string(channels) +
          " channels) exceed the raster mask decode bound: " + path;
    return false;
  }
  const size_t row_bytes = size_t(row_bytes_64);
  const size_t raw_len = size_t(raw_len_64);

  std::vector<uint8_t> raw;
  std::vector<uint8_t> pixels;
  try {
    raw.resize(raw_len);
    pixels.resize(size_t(h) * row_bytes);
  } catch (const std::bad_alloc&) {
    err = "Out of memory allocating raster mask buffers: " + path;
    return false;
  }
  uLongf dest_len = uLongf(raw_len);
  if (uncompress(raw.data(), &dest_len, idat.data(), uLong(idat.size())) != Z_OK ||
      size_t(dest_len) != raw_len) {
    err = "PNG raster mask inflate failed: " + path;
    return false;
  }

  for (uint32_t y = 0; y < h; ++y) {
    const uint8_t* src = raw.data() + size_t(y) * (1u + row_bytes);
    const uint8_t filter = src[0];
    const uint8_t* line = src + 1;
    uint8_t* dst = pixels.data() + size_t(y) * row_bytes;
    const uint8_t* prev = (y == 0) ? nullptr : (pixels.data() + size_t(y - 1) * row_bytes);
    for (size_t x = 0; x < row_bytes; ++x) {
      const int a = (x >= bpp) ? dst[x - bpp] : 0;
      const int b = prev ? prev[x] : 0;
      const int c = (prev && x >= bpp) ? prev[x - bpp] : 0;
      uint8_t v = line[x];
      switch (filter) {
        case 0: break;
        case 1: v = uint8_t(v + a); break;
        case 2: v = uint8_t(v + b); break;
        case 3: v = uint8_t(v + ((a + b) >> 1)); break;
        case 4: v = uint8_t(v + paeth_predictor(a, b, c)); break;
        default:
          err = "Invalid PNG row filter (" + std::to_string(int(filter)) +
                ") in raster mask: " + path;
          return false;
      }
      dst[x] = v;
    }
  }

  out_w = w;
  out_h = h;
  try {
    out_pixels.assign(size_t(w) * h, 0.0f);
  } catch (const std::bad_alloc&) {
    err = "Out of memory allocating the raster mask float plane: " + path;
    return false;
  }
  const bool wide = (bit_depth == 16);
  const double inv = wide ? (1.0 / 65535.0) : (1.0 / 255.0);
  for (uint32_t y = 0; y < h; ++y) {
    const uint8_t* row = pixels.data() + size_t(y) * row_bytes;
    float* dst = out_pixels.data() + size_t(y) * w;
    for (uint32_t x = 0; x < w; ++x) {
      auto sample = [&](uint32_t ch) -> double {
        const uint8_t* p = row + size_t(x) * bpp + size_t(ch) * sample_bytes;
        if (!wide) return double(p[0]);
        return double((uint32_t(p[0]) << 8) | uint32_t(p[1]));
      };
      if (channels <= 2) {
        dst[x] = float(sample(0) * inv);
      } else {
        const double r = sample(0), g = sample(1), b = sample(2);
        dst[x] = float((0.2126 * r + 0.7152 * g + 0.0722 * b) * inv);
      }
    }
  }
  return true;
}

}  // namespace

void resample_mask_bilinear_f32(const float* src,
                                uint32_t src_w,
                                uint32_t src_h,
                                float* dst,
                                uint32_t dst_w,
                                uint32_t dst_h) {
  if (!src || !dst || src_w == 0 || src_h == 0 || dst_w == 0 || dst_h == 0) return;
  if (src_w == dst_w && src_h == dst_h) {
    std::memcpy(dst, src, size_t(dst_w) * dst_h * sizeof(float));
    return;
  }
  const float sx_scale = float(src_w) / float(dst_w);
  const float sy_scale = float(src_h) / float(dst_h);
  for (uint32_t dy = 0; dy < dst_h; ++dy) {
    const float sy = std::clamp((float(dy) + 0.5f) * sy_scale - 0.5f, 0.0f, float(src_h - 1u));
    const uint32_t y0 = uint32_t(std::floor(sy));
    const uint32_t y1 = std::min(y0 + 1u, src_h - 1u);
    const float fy = sy - float(y0);
    const float* row0 = src + size_t(y0) * src_w;
    const float* row1 = src + size_t(y1) * src_w;
    float* out_row = dst + size_t(dy) * dst_w;
    for (uint32_t dx = 0; dx < dst_w; ++dx) {
      const float sx = std::clamp((float(dx) + 0.5f) * sx_scale - 0.5f, 0.0f, float(src_w - 1u));
      const uint32_t x0 = uint32_t(std::floor(sx));
      const uint32_t x1 = std::min(x0 + 1u, src_w - 1u);
      const float fx = sx - float(x0);
      const float top = row0[x0] + fx * (row0[x1] - row0[x0]);
      const float bot = row1[x0] + fx * (row1[x1] - row1[x0]);
      out_row[dx] = std::clamp(top + fy * (bot - top), 0.0f, 1.0f);
    }
  }
}

bool rotate_upright_mask_to_sensor_f32(const float* upright,
                                       uint32_t uw,
                                       uint32_t uh,
                                       uint32_t exif_orientation,
                                       float* sensor_out,
                                       uint32_t sensor_w,
                                       uint32_t sensor_h,
                                       std::string& err) {
  if (!upright || !sensor_out || uw == 0 || uh == 0 || sensor_w == 0 || sensor_h == 0) {
    err = "Invalid null or zero-sized buffer in rotate_upright_mask_to_sensor_f32";
    return false;
  }
  uint32_t exp_uw = 0, exp_uh = 0;
  sensor_dims_to_upright_dims(sensor_w, sensor_h, exif_orientation, exp_uw, exp_uh);
  if (uw != exp_uw || uh != exp_uh) {
    err = "Upright mask dimensions (" + std::to_string(uw) + "x" + std::to_string(uh) +
          ") do not match expected upright dimensions (" + std::to_string(exp_uw) + "x" +
          std::to_string(exp_uh) + ") for sensor (" + std::to_string(sensor_w) + "x" +
          std::to_string(sensor_h) + ") at EXIF orientation " + std::to_string(exif_orientation);
    return false;
  }

  switch (exif_orientation) {
    case 3u: {
      for (uint32_t sy = 0; sy < sensor_h; ++sy) {
        const float* src_row = upright + size_t(uh - 1u - sy) * uw;
        float* dst_row = sensor_out + size_t(sy) * sensor_w;
        for (uint32_t sx = 0; sx < sensor_w; ++sx) {
          dst_row[sx] = src_row[uw - 1u - sx];
        }
      }
      return true;
    }
    case 6u: {
      for (uint32_t sy = 0; sy < sensor_h; ++sy) {
        const uint32_t ux = uw - 1u - sy;
        float* dst_row = sensor_out + size_t(sy) * sensor_w;
        for (uint32_t sx = 0; sx < sensor_w; ++sx) {
          const uint32_t uy = sx;
          dst_row[sx] = upright[size_t(uy) * uw + ux];
        }
      }
      return true;
    }
    case 8u: {
      for (uint32_t sy = 0; sy < sensor_h; ++sy) {
        const uint32_t ux = sy;
        float* dst_row = sensor_out + size_t(sy) * sensor_w;
        for (uint32_t sx = 0; sx < sensor_w; ++sx) {
          const uint32_t uy = uh - 1u - sx;
          dst_row[sx] = upright[size_t(uy) * uw + ux];
        }
      }
      return true;
    }
    default: {
      std::memcpy(sensor_out, upright, size_t(sensor_w) * sensor_h * sizeof(float));
      return true;
    }
  }
}

bool resolve_raster_mask_path(const RasterFileInstance& rf,
                              const std::string& root_override,
                              std::string& out_path,
                              std::string& err) {
  namespace fs = std::filesystem;
  out_path.clear();
  err.clear();

  if (rf.path.empty() && rf.file.empty()) {
    err = "[RASTER_PATH_EMPTY] rasterfile requires a non-empty 'path' (full file path) "
          "or 'path' + 'file'";
    return false;
  }

  if (rf.file.empty()) {
    fs::path p(rf.path);
    if (p.is_relative() && !root_override.empty()) {
      out_path = (fs::path(root_override) / p).string();
    } else {
      out_path = p.string();
    }
    return true;
  }

  fs::path f(rf.file);
  if (f.is_absolute()) {
    out_path = f.string();
    return true;
  }
  const std::string dir = !root_override.empty() ? root_override : rf.path;
  out_path = !dir.empty() ? (fs::path(dir) / f).string() : f.string();
  return true;
}

bool decode_raster_mask_file_f32(const std::string& path,
                                 std::vector<float>& out_pixels,
                                 uint32_t& out_w,
                                 uint32_t& out_h,
                                 std::string& err) {
  out_pixels.clear();
  out_w = out_h = 0;
  err.clear();

  FILE* fp = std::fopen(path.c_str(), "rb");
  if (!fp) {
    err = "Raster mask file not found: " + path;
    return false;
  }
  char hdr[2] = {};
  const size_t nr = std::fread(hdr, 1, 2, fp);
  if (nr == 2 && hdr[0] == 'P' && (hdr[1] == 'f' || hdr[1] == 'F')) {
    std::rewind(fp);
    bool is_rgb = false;
    float scale = -1.0f;
    if (!parse_pfm_header(fp, out_w, out_h, is_rgb, scale)) {
      std::fclose(fp);
      err = "Invalid PFM raster mask header: " + path;
      return false;
    }
    const size_t chans = is_rgb ? 3u : 1u;
    std::vector<float> raw(size_t(out_w) * out_h * chans);
    const size_t got = std::fread(raw.data(), sizeof(float), raw.size(), fp);
    std::fclose(fp);
    if (got != raw.size()) {
      err = "Truncated PFM raster mask: " + path;
      return false;
    }
    const bool big_endian = (scale > 0.0f);
    out_pixels.resize(size_t(out_w) * out_h);
    /// WHY: PFM rows are stored bottom-to-top, so the float plane is flipped here once and
    /// WHY: every downstream consumer sees the same top-to-bottom layout as a PNG mask.
    for (uint32_t y = 0; y < out_h; ++y) {
      const uint32_t sy = out_h - 1u - y;
      for (uint32_t x = 0; x < out_w; ++x) {
        float v = raw[(size_t(sy) * out_w + x) * chans];
        if (big_endian) v = swap_f32_endian(v);
        out_pixels[size_t(y) * out_w + x] = std::clamp(v, 0.0f, 1.0f);
      }
    }
    return true;
  }
  std::fclose(fp);

  uint32_t w = 0, h = 0;
  if (!decode_png_f32(path, out_pixels, w, h, err)) {
    if (err.rfind("Not a PNG raster mask image", 0) == 0) {
      err = "Cannot decode raster mask image (PNG 8/16-bit gray/RGB/RGBA or PFM only on "
            "Linux): " + path;
    }
    return false;
  }
  out_w = w;
  out_h = h;
  return true;
}

bool load_raster_mask_oriented_f32(const std::string& path,
                                   const std::string& space_in,
                                   uint32_t sensor_w,
                                   uint32_t sensor_h,
                                   uint32_t exif_orientation,
                                   std::vector<float>& out_pixels,
                                   uint32_t& out_w,
                                   uint32_t& out_h,
                                   std::string& err) {
  out_pixels.clear();
  out_w = out_h = 0;
  err.clear();

  const std::string space = space_in.empty() ? std::string("sensor") : space_in;
  if (space != "sensor" && space != "upright") {
    err = "[INVALID_RASTER_SPACE] rasterfile.space must be 'sensor' or 'upright' (got '" +
          space + "')";
    return false;
  }

  std::vector<float> src_px;
  uint32_t src_w = 0, src_h = 0;
  if (!decode_raster_mask_file_f32(path, src_px, src_w, src_h, err)) return false;

  const uint32_t tgt_sw = (sensor_w > 0) ? sensor_w : src_w;
  const uint32_t tgt_sh = (sensor_h > 0) ? sensor_h : src_h;
  uint32_t uw = 0, uh = 0;
  sensor_dims_to_upright_dims(tgt_sw, tgt_sh, exif_orientation, uw, uh);

  if (space == "sensor") {
    if (sensor_w > 0 && sensor_h > 0 && (src_w != sensor_w || src_h != sensor_h)) {
      err = "Raster mask dimensions (" + std::to_string(src_w) + "x" + std::to_string(src_h) +
            ") do not match sensor dimensions (" + std::to_string(sensor_w) + "x" +
            std::to_string(sensor_h) + ") [upright dims: " + std::to_string(uw) + "x" +
            std::to_string(uh) + "; set space='upright' if authored in upright orientation]: " +
            path;
      return false;
    }
    out_w = src_w;
    out_h = src_h;
    out_pixels = std::move(src_px);
    return true;
  }

  std::vector<float> upright_px;
  const float* upright_ptr = nullptr;
  if (src_w == uw && src_h == uh) {
    upright_ptr = src_px.data();
  } else {
    const double src_ar = double(src_w) / std::max(double(src_h), 1.0);
    const double tgt_ar = double(uw) / std::max(double(uh), 1.0);
    const double rel_diff = std::fabs(src_ar - tgt_ar) / std::max(tgt_ar, 1e-9);
    if (rel_diff > 0.015) {
      std::ostringstream os;
      os << "Upright raster mask dimensions (" << src_w << "x" << src_h
         << ") aspect ratio does not match upright dimensions (" << uw << "x" << uh
         << ") [sensor dimensions: " << tgt_sw << "x" << tgt_sh
         << ", EXIF orientation: " << exif_orientation << "]: " << path;
      err = os.str();
      return false;
    }
    upright_px.resize(size_t(uw) * uh);
    resample_mask_bilinear_f32(src_px.data(), src_w, src_h, upright_px.data(), uw, uh);
    upright_ptr = upright_px.data();
  }

  out_w = tgt_sw;
  out_h = tgt_sh;
  out_pixels.assign(size_t(out_w) * out_h, 0.0f);
  return rotate_upright_mask_to_sensor_f32(upright_ptr, uw, uh, exif_orientation,
                                           out_pixels.data(), out_w, out_h, err);
}

}  // namespace bt
