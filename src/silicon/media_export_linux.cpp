/// P28-B2 — portable C++20 image export for headless Linux (zero Apple frameworks).
///
///   * PNG8 / PNG16 : direct zlib encoder, Sub row filter filled in parallel across row
///                    bands, plus the same `iCCP` and `eXIf` chunks the Apple path writes.
///   * JPEG         : libjpeg-turbo `tjCompress2` (TJPF_RGBX, 4:2:0, FASTDCT) with the
///                    same APP1 ("Exif\0\0" + TIFF blob) and APP2 ICC_PROFILE segments.
///   * TIFF8/TIFF16/HEIF_HW/gain map/PQ10 fail with UNSUPPORTED_EXPORT_FORMAT: Linux has no
///     Apple ImageIO/Media Engine container encoder, and writing a look-alike container
///     would be a silent downgrade.
///
/// WHY: the embedded standard ICC profiles are minimal v2 matrix-shaper descriptors built
/// WHY: from each target space's real primaries (Bradford D50-adapted) and transfer gamma.
/// WHY: macOS asks ColorSync for the system profile; Linux has no colour engine here and
/// WHY: lcms2/colord are banned, so the profile describes the pixels instead of inventing
/// WHY: a byte copy of a system file that does not exist.

#include "silicon/media_export.h"

#include "core/time_util.h"
#include "platform/platform_compat.h"

#include <turbojpeg.h>
#include <zlib.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>

namespace bt {

namespace {

std::string exif_datetime_str(const std::string& ts) {
  if (ts.empty()) return {};
  std::string s = ts;
  if (s.size() >= 19 && s[4] == '-' && s[7] == '-') {
    s[4] = ':';
    s[7] = ':';
    s[10] = ' ';
    const auto dot = s.find('.');
    if (dot != std::string::npos) s = s.substr(0, dot);
    if (!s.empty() && s.back() == 'Z') s.pop_back();
  }
  return s;
}

void put_be32_ptr(uint8_t* p, uint32_t v) {
  p[0] = uint8_t(v >> 24);
  p[1] = uint8_t(v >> 16);
  p[2] = uint8_t(v >> 8);
  p[3] = uint8_t(v);
}

void put_be32(std::vector<uint8_t>& b, size_t at, uint32_t v) { put_be32_ptr(b.data() + at, v); }

void put_be16(uint8_t* p, uint16_t v) {
  p[0] = uint8_t(v >> 8);
  p[1] = uint8_t(v);
}

void push_u16le(std::vector<uint8_t>& b, uint16_t v) {
  b.push_back(uint8_t(v));
  b.push_back(uint8_t(v >> 8));
}

void push_u32le(std::vector<uint8_t>& b, uint32_t v) {
  b.push_back(uint8_t(v));
  b.push_back(uint8_t(v >> 8));
  b.push_back(uint8_t(v >> 16));
  b.push_back(uint8_t(v >> 24));
}

bool read_file_bytes(const std::string& path, std::vector<uint8_t>& out) {
  FILE* fp = std::fopen(path.c_str(), "rb");
  if (!fp) return false;
  std::fseek(fp, 0, SEEK_END);
  const long len = std::ftell(fp);
  std::rewind(fp);
  if (len <= 0) {
    std::fclose(fp);
    return false;
  }
  out.resize(size_t(len));
  const size_t got = std::fread(out.data(), 1, out.size(), fp);
  std::fclose(fp);
  out.resize(got);
  return got == size_t(len);
}

bool write_file_bytes_atomic(const std::string& path, const std::vector<uint8_t>& bytes,
                             std::string& err) {
  const std::string tmp = path + ".bt.tmp";
  FILE* fp = std::fopen(tmp.c_str(), "wb");
  if (!fp) {
    err = "Cannot open temporary export output: " + tmp;
    return false;
  }
  const size_t wrote = std::fwrite(bytes.data(), 1, bytes.size(), fp);
  const int close_rc = std::fclose(fp);
  if (wrote != bytes.size() || close_rc != 0) {
    std::remove(tmp.c_str());
    err = "Failed writing export output: " + path;
    return false;
  }
  if (std::rename(tmp.c_str(), path.c_str()) != 0) {
    std::remove(tmp.c_str());
    err = "Cannot replace export output: " + path;
    return false;
  }
  return true;
}

bool build_png_iccp_chunk(const std::vector<uint8_t>& icc, std::vector<uint8_t>& chunk) {
  uLongf comp_len = compressBound(uLong(icc.size()));
  std::vector<uint8_t> comp(comp_len);
  if (compress2(comp.data(), &comp_len, icc.data(), uLong(icc.size()), Z_BEST_COMPRESSION) != Z_OK) {
    return false;
  }
  comp.resize(comp_len);

  std::vector<uint8_t> data;
  static const char kName[] = "ICC Profile";
  data.reserve(sizeof(kName) + 1 + comp.size());
  data.insert(data.end(), kName, kName + sizeof(kName));
  data.push_back(0);
  data.insert(data.end(), comp.begin(), comp.end());

  chunk.resize(4 + 4 + data.size() + 4);
  put_be32(chunk, 0, uint32_t(data.size()));
  std::memcpy(chunk.data() + 4, "iCCP", 4);
  std::memcpy(chunk.data() + 8, data.data(), data.size());
  uLong crc = crc32(0L, Z_NULL, 0);
  crc = crc32(crc, chunk.data() + 4, uInt(4 + data.size()));
  put_be32(chunk, 4 + 4 + data.size(), uint32_t(crc));
  return true;
}

void append_jpeg_icc_segments(std::vector<uint8_t>& out, const std::vector<uint8_t>& icc) {
  constexpr size_t kMaxPayload = 65519;
  const size_t chunks = std::max<size_t>(1, (icc.size() + kMaxPayload - 1) / kMaxPayload);
  if (chunks > 255) return;
  size_t off = 0;
  for (size_t seq = 1; seq <= chunks; ++seq) {
    const size_t len = std::min(kMaxPayload, icc.size() - off);
    const uint16_t seg_len = uint16_t(16 + len);
    out.push_back(0xFF);
    out.push_back(0xE2);
    out.push_back(uint8_t(seg_len >> 8));
    out.push_back(uint8_t(seg_len & 0xFF));
    static const char sig[12] = {'I', 'C', 'C', '_', 'P', 'R', 'O', 'F', 'I', 'L', 'E', 0};
    out.insert(out.end(), sig, sig + 12);
    out.push_back(uint8_t(seq));
    out.push_back(uint8_t(chunks));
    out.insert(out.end(), icc.begin() + long(off), icc.begin() + long(off + len));
    off += len;
  }
}

bool invert3(const double m[9], double inv[9]) {
  const double a = m[0], b = m[1], c = m[2];
  const double d = m[3], e = m[4], f = m[5];
  const double g = m[6], h = m[7], i = m[8];
  const double det = a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g);
  if (!std::isfinite(det) || std::fabs(det) < 1e-12) return false;
  const double k = 1.0 / det;
  inv[0] = (e * i - f * h) * k;
  inv[1] = (c * h - b * i) * k;
  inv[2] = (b * f - c * e) * k;
  inv[3] = (f * g - d * i) * k;
  inv[4] = (a * i - c * g) * k;
  inv[5] = (c * d - a * f) * k;
  inv[6] = (d * h - e * g) * k;
  inv[7] = (b * g - a * h) * k;
  inv[8] = (a * e - b * d) * k;
  return true;
}

void mul3(const double A[9], const double B[9], double C[9]) {
  for (int r = 0; r < 3; ++r) {
    for (int c = 0; c < 3; ++c) {
      C[r * 3 + c] = A[r * 3 + 0] * B[0 * 3 + c] +
                     A[r * 3 + 1] * B[1 * 3 + c] +
                     A[r * 3 + 2] * B[2 * 3 + c];
    }
  }
}

/// One target space's primaries, white point and transfer gamma for the built-in ICC.
struct SpaceDesc {
  double rx, ry, gx, gy, bx, by;
  double wx, wy;
  double gamma;
  const char* label;
};

bool space_desc(OutputColorSpace cs, SpaceDesc& out) {
  switch (cs) {
    case OutputColorSpace::DisplayP3:
      out = {0.680, 0.320, 0.265, 0.690, 0.150, 0.060, 0.3127, 0.3290, 2.2, "Display P3"};
      return true;
    case OutputColorSpace::AdobeRGB:
      out = {0.640, 0.330, 0.210, 0.710, 0.150, 0.060, 0.3127, 0.3290, 2.199, "Adobe RGB (1998)"};
      return true;
    case OutputColorSpace::Rec2020:
      out = {0.708, 0.292, 0.170, 0.797, 0.131, 0.046, 0.3127, 0.3290, 2.4, "Rec. ITU-R BT.2020"};
      return true;
    case OutputColorSpace::SRGB:
      out = {0.640, 0.330, 0.300, 0.600, 0.150, 0.060, 0.3127, 0.3290, 2.2, "sRGB IEC61966-2.1"};
      return true;
    case OutputColorSpace::CustomICC:
      break;
  }
  return false;
}

int32_t s15fixed16(double v) { return int32_t(std::lround(v * 65536.0)); }

/// ICC tag payloads are big-endian on the wire; the little-endian pushers above belong to the
/// TIFF EXIF blob and must never be reused here (a count byte-swapped is a different count).
void push_be16(std::vector<uint8_t>& b, uint16_t v) {
  b.push_back(uint8_t(v >> 8));
  b.push_back(uint8_t(v));
}

void push_be32(std::vector<uint8_t>& b, uint32_t v) {
  b.push_back(uint8_t(v >> 24));
  b.push_back(uint8_t(v >> 16));
  b.push_back(uint8_t(v >> 8));
  b.push_back(uint8_t(v));
}

void push_be32_zero(std::vector<uint8_t>& b) {
  b.push_back(0);
  b.push_back(0);
  b.push_back(0);
  b.push_back(0);
}

void push_s15(std::vector<uint8_t>& b, double v) {
  const uint32_t u = uint32_t(s15fixed16(v));
  b.push_back(uint8_t(u >> 24));
  b.push_back(uint8_t(u >> 16));
  b.push_back(uint8_t(u >> 8));
  b.push_back(uint8_t(u));
}

/// Minimal ICC v2 matrix-shaper profile for `cs`: header + desc/cprt/wtpt/rXYZ/gXYZ/bXYZ +
/// gamma rTRC/gTRC/bTRC. Every offset and size is computed, never hand-typed.
bool build_standard_icc(OutputColorSpace cs, std::vector<uint8_t>& out, std::string& err) {
  SpaceDesc d {};
  if (!space_desc(cs, d)) {
    err = "no built-in ICC profile model for this colour space";
    return false;
  }
  const double xyz_r[3] = {d.rx / d.ry, 1.0, (1.0 - d.rx - d.ry) / d.ry};
  const double xyz_g[3] = {d.gx / d.gy, 1.0, (1.0 - d.gx - d.gy) / d.gy};
  const double xyz_b[3] = {d.bx / d.by, 1.0, (1.0 - d.bx - d.by) / d.by};
  const double w_d65[3] = {d.wx / d.wy, 1.0, (1.0 - d.wx - d.wy) / d.wy};
  double M[9] = {xyz_r[0], xyz_g[0], xyz_b[0],
                 xyz_r[1], xyz_g[1], xyz_b[1],
                 xyz_r[2], xyz_g[2], xyz_b[2]};
  double Minv[9];
  if (!invert3(M, Minv)) {
    err = "target primaries are not invertible";
    return false;
  }
  double S[3];
  for (int r = 0; r < 3; ++r) {
    S[r] = Minv[r * 3 + 0] * w_d65[0] + Minv[r * 3 + 1] * w_d65[1] + Minv[r * 3 + 2] * w_d65[2];
  }
  double rgb_to_d65[9];
  for (int r = 0; r < 3; ++r) {
    for (int c = 0; c < 3; ++c) rgb_to_d65[r * 3 + c] = M[r * 3 + c] * S[c];
  }
  /// WHY: ICC PCS is D50, so the D65 primaries are Bradford-adapted; a profile without the
  /// WHY: adaptation tags the wrong white and shifts every proof.
  const double bradford[9] = {0.8951, 0.2664, -0.1614,
                              -0.7502, 1.7135, 0.0367,
                              0.0389, -0.0685, 1.0296};
  double bradford_inv[9];
  if (!invert3(bradford, bradford_inv)) {
    err = "Bradford matrix is not invertible";
    return false;
  }
  const double w_d50[3] = {0.9642, 1.0, 0.8249};
  double cone_src[3] = {0, 0, 0}, cone_dst[3] = {0, 0, 0};
  for (int r = 0; r < 3; ++r) {
    for (int c = 0; c < 3; ++c) {
      cone_src[r] += bradford[r * 3 + c] * w_d65[c];
      cone_dst[r] += bradford[r * 3 + c] * w_d50[c];
    }
  }
  double scale[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};
  for (int r = 0; r < 3; ++r) {
    const double k = (std::fabs(cone_src[r]) > 1e-12) ? (cone_dst[r] / cone_src[r]) : 1.0;
    scale[r * 3 + r] = k;
  }
  double tmp[9], adapt[9];
  mul3(scale, bradford, tmp);
  mul3(bradford_inv, tmp, adapt);
  double rgb_to_d50[9];
  mul3(adapt, rgb_to_d65, rgb_to_d50);

  std::vector<uint8_t> desc;
  {
    const char* text = d.label;
    const size_t n = std::strlen(text) + 1;
    desc.push_back('d'); desc.push_back('e'); desc.push_back('s'); desc.push_back('c');
    push_be32_zero(desc);
    push_be32(desc, uint32_t(n));
    desc.insert(desc.end(), text, text + n);
    push_be32_zero(desc);
    push_be32_zero(desc);
    push_be16(desc, 0);
    desc.push_back(0);
    desc.insert(desc.end(), 67, 0);
  }
  std::vector<uint8_t> cprt;
  {
    static const char kCopy[] = "blazingtable portable export";
    const size_t n = sizeof(kCopy);
    cprt.push_back('t'); cprt.push_back('e'); cprt.push_back('x'); cprt.push_back('t');
    push_be32_zero(cprt);
    push_be32(cprt, uint32_t(n));
    cprt.insert(cprt.end(), kCopy, kCopy + n);
  }
  auto xyz_tag = [](double x, double y, double z) {
    std::vector<uint8_t> t;
    t.push_back('X'); t.push_back('Y'); t.push_back('Z'); t.push_back(' ');
    push_be32_zero(t);
    push_s15(t, x);
    push_s15(t, y);
    push_s15(t, z);
    return t;
  };
  auto curve_tag = [&]() {
    std::vector<uint8_t> t;
    t.push_back('c'); t.push_back('u'); t.push_back('r'); t.push_back('v');
    push_be32_zero(t);
    push_be32(t, 1);
    const uint16_t g = uint16_t(std::clamp<long>(std::lround(d.gamma * 256.0), 1L, 65535L));
    push_be16(t, g);
    return t;
  };

  const std::vector<uint8_t> rtrc = curve_tag();
  struct Tag {
    const char* sig;
    std::vector<uint8_t> data;
  };
  std::vector<Tag> tags = {
      {"desc", desc},
      {"cprt", cprt},
      {"wtpt", xyz_tag(w_d50[0], w_d50[1], w_d50[2])},
      {"rXYZ", xyz_tag(rgb_to_d50[0], rgb_to_d50[3], rgb_to_d50[6])},
      {"gXYZ", xyz_tag(rgb_to_d50[1], rgb_to_d50[4], rgb_to_d50[7])},
      {"bXYZ", xyz_tag(rgb_to_d50[2], rgb_to_d50[5], rgb_to_d50[8])},
      {"rTRC", rtrc},
      {"gTRC", rtrc},
      {"bTRC", rtrc},
  };

  uint32_t cursor = uint32_t(128 + 4 + tags.size() * 12);
  std::vector<uint32_t> offs(tags.size(), 0);
  for (size_t i = 0; i < tags.size(); ++i) {
    cursor = (cursor + 3u) & ~3u;
    offs[i] = cursor;
    cursor += uint32_t(tags[i].data.size());
  }
  const uint32_t total = cursor;

  out.assign(size_t(total), 0);
  put_be32(out, 0, total);
  std::memcpy(out.data() + 4, "BT  ", 4);
  put_be32(out, 8, 0x02100000u);
  std::memcpy(out.data() + 12, "mntr", 4);
  std::memcpy(out.data() + 16, "RGB ", 4);
  std::memcpy(out.data() + 20, "XYZ ", 4);
  put_be16(out.data() + 24, 2024);
  put_be16(out.data() + 26, 1);
  put_be16(out.data() + 28, 1);
  std::memcpy(out.data() + 36, "acsp", 4);
  std::memcpy(out.data() + 40, "APPL", 4);
  /// WHY: ICC header offsets are fixed by the spec: rendering intent at 64, PCS illuminant
  /// WHY: X/Y/Z at 68/72/76 (s15Fixed16 D50), profile creator at 80. A stray word at 68
  /// WHY: shifts the white point into the creator field and a parser rejects the profile.
  put_be32(out, 64, 0u);
  put_be32(out, 68, uint32_t(s15fixed16(w_d50[0])));
  put_be32(out, 72, uint32_t(s15fixed16(w_d50[1])));
  put_be32(out, 76, uint32_t(s15fixed16(w_d50[2])));
  put_be32(out, 80, 0u);
  put_be32(out, 128, uint32_t(tags.size()));
  for (size_t i = 0; i < tags.size(); ++i) {
    const size_t at = 132 + i * 12;
    std::memcpy(out.data() + at, tags[i].sig, 4);
    put_be32(out, at + 4, offs[i]);
    put_be32(out, at + 8, uint32_t(tags[i].data.size()));
    std::memcpy(out.data() + offs[i], tags[i].data.data(), tags[i].data.size());
  }
  return true;
}

struct CachedIcc {
  std::vector<uint8_t> raw;
  std::vector<uint8_t> png_iccp_chunk;
  std::vector<uint8_t> jpeg_app2_segs;
  bool valid = false;
};

enum class IccState { Uninitialized, Ready, Failed };

struct IccSlot {
  IccState state = IccState::Uninitialized;
  CachedIcc icc;
  std::string error;
};

/// Returns the cached standard ICC payload for `cs`, or nullptr with `err` set to the
/// concrete encode failure. A failure is never cached as permanent, so a later call retries.
const CachedIcc* get_cached_standard_icc(OutputColorSpace cs, std::string& err) {
  size_t idx = 0;
  switch (cs) {
    case OutputColorSpace::DisplayP3: idx = 1; break;
    case OutputColorSpace::AdobeRGB: idx = 2; break;
    case OutputColorSpace::Rec2020: idx = 3; break;
    case OutputColorSpace::SRGB:
    case OutputColorSpace::CustomICC:
    default: idx = 0; cs = OutputColorSpace::SRGB; break;
  }
  static std::mutex mu;
  static std::array<IccSlot, 4> slots;
  std::lock_guard<std::mutex> lock(mu);
  IccSlot& slot = slots[idx];
  if (slot.state == IccState::Ready) return &slot.icc;

  CachedIcc loaded;
  std::string lerr;
  if (!build_standard_icc(cs, loaded.raw, lerr) || loaded.raw.empty()) {
    slot.state = IccState::Failed;
    slot.error = lerr.empty() ? "standard ICC profile came back empty" : lerr;
    err = slot.error;
    return nullptr;
  }
  if (!build_png_iccp_chunk(loaded.raw, loaded.png_iccp_chunk)) {
    slot.state = IccState::Failed;
    slot.error = "PNG iCCP chunk encode failed";
    err = slot.error;
    return nullptr;
  }
  append_jpeg_icc_segments(loaded.jpeg_app2_segs, loaded.raw);
  if (loaded.jpeg_app2_segs.empty()) {
    slot.state = IccState::Failed;
    slot.error = "JPEG APP2 ICC segment encode failed";
    err = slot.error;
    return nullptr;
  }
  loaded.valid = true;
  slot.icc = std::move(loaded);
  slot.error.clear();
  slot.state = IccState::Ready;
  return &slot.icc;
}

/// Custom .icc/.icm: the profile bytes travel verbatim; only the "acsp" signature is
/// validated so a text file renamed .icc never reaches a container.
bool load_target_icc(OutputColorSpace cs, const std::string& icc_file_path,
                     std::vector<uint8_t>& out, std::string& err) {
  if (!icc_file_path.empty()) {
    if (!read_file_bytes(icc_file_path, out) || out.empty()) {
      err = "Failed to read custom ICC profile file: " + icc_file_path;
      return false;
    }
    if (out.size() < 132 || std::memcmp(out.data() + 36, "acsp", 4) != 0) {
      err = "Invalid ICC profile data in: " + icc_file_path;
      return false;
    }
    return true;
  }
  const CachedIcc* cached = get_cached_standard_icc(cs, err);
  if (!cached) return false;
  out = cached->raw;
  return !out.empty();
}

/// Little-endian TIFF EXIF blob (IFD0 + ExifIFD) shared by the PNG `eXIf` chunk and the
/// JPEG APP1 segment, byte-identical in layout to the Apple exporter's blob.
std::vector<uint8_t> build_exif_tiff_blob(const ExportMetadata* meta,
                                          uint32_t width,
                                          uint32_t height,
                                          OutputColorSpace cs) {
  if (meta == nullptr || meta->empty()) return {};

  struct Entry {
    uint16_t tag;
    uint16_t type;
    uint32_t count;
    std::vector<uint8_t> data;
  };
  auto make_ascii = [](uint16_t tag, const std::string& s) {
    Entry e{tag, 2, uint32_t(s.size() + 1), {}};
    e.data.assign(s.begin(), s.end());
    e.data.push_back(0);
    return e;
  };
  auto make_u16 = [](uint16_t tag, uint16_t v) {
    Entry e{tag, 3, 1, {}};
    push_u16le(e.data, v);
    return e;
  };
  auto make_u32 = [](uint16_t tag, uint32_t v) {
    Entry e{tag, 4, 1, {}};
    push_u32le(e.data, v);
    return e;
  };
  auto make_rat = [](uint16_t tag, uint32_t num, uint32_t den) {
    Entry e{tag, 5, 1, {}};
    push_u32le(e.data, num);
    push_u32le(e.data, den);
    return e;
  };

  const std::string dt = exif_datetime_str(meta->timestamp);
  const uint16_t orient = uint16_t(meta->orientation > 0 ? meta->orientation : 1);

  std::vector<Entry> ifd0;
  if (!meta->make.empty()) ifd0.push_back(make_ascii(0x010F, meta->make));
  if (!meta->model.empty()) ifd0.push_back(make_ascii(0x0110, meta->model));
  ifd0.push_back(make_u16(0x0112, orient));
  if (!meta->software.empty()) ifd0.push_back(make_ascii(0x0131, meta->software));
  if (!dt.empty()) ifd0.push_back(make_ascii(0x0132, dt));

  std::vector<Entry> exif;
  if (meta->shutter > 0.0f && std::isfinite(meta->shutter)) {
    const double s = double(meta->shutter);
    if (s >= 1.0) {
      const long long num = std::clamp<long long>(std::llround(s * 1000.0), 1LL, 0xFFFFFFFFLL);
      exif.push_back(make_rat(0x829A, uint32_t(num), 1000u));
    } else {
      const long long num = std::clamp<long long>(std::llround(s * 1000000.0), 1LL, 0xFFFFFFFFLL);
      exif.push_back(make_rat(0x829A, uint32_t(num), 1000000u));
    }
  }
  if (meta->aperture > 0.0f && std::isfinite(meta->aperture)) {
    const long long num = std::clamp<long long>(std::llround(double(meta->aperture) * 100.0), 1LL, 0xFFFFFFFFLL);
    exif.push_back(make_rat(0x829D, uint32_t(num), 100u));
  }
  if (meta->iso > 0.0f && std::isfinite(meta->iso)) {
    const long iso_val = std::lround(meta->iso);
    exif.push_back(make_u16(0x8827, uint16_t(std::clamp(iso_val, 1L, 65535L))));
    if (iso_val > 65535L) exif.push_back(make_u32(0x8833, uint32_t(iso_val)));
  }
  if (!dt.empty()) {
    exif.push_back(make_ascii(0x9003, dt));
    exif.push_back(make_ascii(0x9004, dt));
  }
  exif.push_back(make_u16(0xA001, (cs == OutputColorSpace::SRGB) ? 1u : 0xFFFFu));
  exif.push_back(make_u32(0xA002, width));
  exif.push_back(make_u32(0xA003, height));
  if (!meta->lens.empty()) exif.push_back(make_ascii(0xA434, meta->lens));

  ifd0.push_back(make_u32(0x8769, 0));

  auto by_tag = [](const Entry& a, const Entry& b) { return a.tag < b.tag; };
  std::sort(ifd0.begin(), ifd0.end(), by_tag);
  std::sort(exif.begin(), exif.end(), by_tag);

  const uint32_t ifd0_off = 8u;
  const uint32_t ifd0_bytes = 2u + uint32_t(ifd0.size()) * 12u + 4u;
  uint32_t cursor = ifd0_off + ifd0_bytes;

  std::vector<uint32_t> ifd0_val_offs(ifd0.size(), 0);
  for (size_t i = 0; i < ifd0.size(); ++i) {
    if (ifd0[i].data.size() > 4) {
      ifd0_val_offs[i] = cursor;
      cursor += uint32_t(ifd0[i].data.size());
      if (cursor & 1u) ++cursor;
    }
  }
  const uint32_t exif_off = cursor;
  for (auto& e : ifd0) {
    if (e.tag == 0x8769) {
      e.data.clear();
      push_u32le(e.data, exif_off);
      break;
    }
  }

  const uint32_t exif_bytes = 2u + uint32_t(exif.size()) * 12u + 4u;
  cursor += exif_bytes;
  std::vector<uint32_t> exif_val_offs(exif.size(), 0);
  for (size_t i = 0; i < exif.size(); ++i) {
    if (exif[i].data.size() > 4) {
      exif_val_offs[i] = cursor;
      cursor += uint32_t(exif[i].data.size());
      if (cursor & 1u) ++cursor;
    }
  }

  std::vector<uint8_t> out;
  out.reserve(cursor);
  out.push_back('I');
  out.push_back('I');
  push_u16le(out, 42);
  push_u32le(out, ifd0_off);

  auto emit_ifd = [&](const std::vector<Entry>& list, const std::vector<uint32_t>& offs) {
    push_u16le(out, uint16_t(list.size()));
    for (size_t i = 0; i < list.size(); ++i) {
      push_u16le(out, list[i].tag);
      push_u16le(out, list[i].type);
      push_u32le(out, list[i].count);
      if (list[i].data.size() <= 4) {
        for (size_t k = 0; k < 4; ++k) out.push_back(k < list[i].data.size() ? list[i].data[k] : 0);
      } else {
        push_u32le(out, offs[i]);
      }
    }
    push_u32le(out, 0);
    for (size_t i = 0; i < list.size(); ++i) {
      if (list[i].data.size() > 4) {
        out.insert(out.end(), list[i].data.begin(), list[i].data.end());
        if (out.size() & 1u) out.push_back(0);
      }
    }
  };
  emit_ifd(ifd0, ifd0_val_offs);
  emit_ifd(exif, exif_val_offs);
  return out;
}

void pack_sub_row8(const uint8_t* sp, uint8_t* dp, uint32_t width) {
  dp[0] = 1;
  uint8_t* dst = dp + 1;
  uint8_t pr = 0, pg = 0, pb = 0;
  for (uint32_t x = 0; x < width; ++x) {
    const uint8_t* p = sp + size_t(x) * 4u;
    uint8_t* d = dst + size_t(x) * 3u;
    d[0] = uint8_t(p[0] - pr); pr = p[0];
    d[1] = uint8_t(p[1] - pg); pg = p[1];
    d[2] = uint8_t(p[2] - pb); pb = p[2];
  }
}

void pack_sub_row16(const uint16_t* sp, uint8_t* dp, uint32_t width) {
  dp[0] = 1;
  uint8_t* dst = dp + 1;
  uint8_t pr_hi = 0, pr_lo = 0, pg_hi = 0, pg_lo = 0, pb_hi = 0, pb_lo = 0;
  for (uint32_t x = 0; x < width; ++x) {
    const uint16_t* p = sp + size_t(x) * 4u;
    const uint8_t r_hi = uint8_t(p[0] >> 8), r_lo = uint8_t(p[0]);
    const uint8_t g_hi = uint8_t(p[1] >> 8), g_lo = uint8_t(p[1]);
    const uint8_t b_hi = uint8_t(p[2] >> 8), b_lo = uint8_t(p[2]);
    uint8_t* d = dst + size_t(x) * 6u;
    d[0] = uint8_t(r_hi - pr_hi); pr_hi = r_hi;
    d[1] = uint8_t(r_lo - pr_lo); pr_lo = r_lo;
    d[2] = uint8_t(g_hi - pg_hi); pg_hi = g_hi;
    d[3] = uint8_t(g_lo - pg_lo); pg_lo = g_lo;
    d[4] = uint8_t(b_hi - pb_hi); pb_hi = b_hi;
    d[5] = uint8_t(b_lo - pb_lo); pb_lo = b_lo;
  }
}

/// Writes one complete PNG chunk (length, tag, payload, CRC32 over tag+payload) to an open
/// stream, so the encoder never has to hold the whole file in memory.
bool write_chunk(FILE* fp, const char tag[4], const uint8_t* payload, size_t len) {
  if (len > 0x7FFFFFFFULL) return false;
  uint8_t head[8];
  put_be32_ptr(head, uint32_t(len));
  std::memcpy(head + 4, tag, 4);
  uLong crc = crc32(0L, Z_NULL, 0);
  crc = crc32(crc, head + 4, 4);
  if (len) crc = crc32_z(crc, payload, len);
  uint8_t tail[4];
  put_be32_ptr(tail, uint32_t(crc));
  if (std::fwrite(head, 1, sizeof(head), fp) != sizeof(head)) return false;
  if (len && std::fwrite(payload, 1, len, fp) != len) return false;
  return std::fwrite(tail, 1, sizeof(tail), fp) == sizeof(tail);
}

/// Direct zlib PNG8/PNG16 encoder: parallel Sub row filtering over row bands, one zlib
/// IDAT stream written chunk by chunk, and the iCCP + eXIf chunks in spec order (both
/// before IDAT).
bool write_png_zlib(const std::string& out_path,
                    bool is16,
                    const void* pixels,
                    uint32_t width,
                    uint32_t height,
                    OutputColorSpace cs,
                    const std::vector<uint8_t>& iccp_chunk,
                    const ExportMetadata* metadata,
                    bool* out_icc_embedded,
                    std::string& err) {
  if (!pixels || width == 0 || height == 0) {
    err = "Invalid pixel buffer for PNG export";
    return false;
  }
  if (iccp_chunk.size() < 12) {
    err = "Failed to load standard ICC profile for PNG: empty iCCP chunk";
    return false;
  }

  const size_t bpp = is16 ? 6u : 3u;
  const size_t row_stride = 1u + size_t(width) * bpp;
  /// HW: a 60 MP PNG16 row is 360 MB unfiltered, so the filter + deflate run one band at a
  /// HW: time: peak extra memory is one band plus the deflate window instead of the whole
  /// HW: image (the Apple writer streams the same way with iovec).
  const size_t kBandBytes = size_t(16) << 20;
  const uint32_t rows_per_band = uint32_t(std::max<size_t>(
      1, std::min<size_t>(size_t(height), kBandBytes / row_stride + 1)));
  std::vector<uint8_t> band(static_cast<size_t>(rows_per_band) * row_stride);

  const std::vector<uint8_t> exif_blob = build_exif_tiff_blob(metadata, width, height, cs);
  if (exif_blob.size() > 0x7FFFFFFFULL) {
    err = "EXIF blob exceeds PNG chunk limit";
    return false;
  }

  const std::string tmp = out_path + ".bt.tmp";
  FILE* fp = std::fopen(tmp.c_str(), "wb");
  if (!fp) {
    err = "Cannot open temporary PNG output: " + tmp;
    return false;
  }
  auto fail = [&](const std::string& msg) {
    std::fclose(fp);
    std::remove(tmp.c_str());
    err = msg;
    return false;
  };

  static const uint8_t kSig[8] = {0x89, 'P', 'N', 'G', 0x0D, 0x0A, 0x1A, 0x0A};
  if (std::fwrite(kSig, 1, sizeof(kSig), fp) != sizeof(kSig)) {
    return fail("Failed writing PNG output: " + out_path);
  }
  uint8_t ihdr[13];
  put_be32_ptr(ihdr + 0, width);
  put_be32_ptr(ihdr + 4, height);
  ihdr[8] = is16 ? 16 : 8;
  ihdr[9] = 2;
  ihdr[10] = 0;
  ihdr[11] = 0;
  ihdr[12] = 0;
  if (!write_chunk(fp, "IHDR", ihdr, sizeof(ihdr))) {
    return fail("Failed writing PNG header: " + out_path);
  }
  if (!write_chunk(fp, "iCCP", iccp_chunk.data() + 8, iccp_chunk.size() - 12)) {
    return fail("Failed writing PNG iCCP chunk: " + out_path);
  }
  if (!exif_blob.empty() &&
      !write_chunk(fp, "eXIf", exif_blob.data(), exif_blob.size())) {
    return fail("Failed writing PNG eXIf chunk: " + out_path);
  }

  z_stream zs {};
  if (deflateInit(&zs, Z_DEFAULT_COMPRESSION) != Z_OK) {
    return fail("PNG zlib deflate init failed");
  }
  std::vector<uint8_t> zout(size_t(256) << 10);
  bool stream_ok = true;
  uint32_t y_next = 0;
  while (y_next < height && stream_ok) {
    const uint32_t y0 = y_next;
    const uint32_t y1 = std::min(height, y0 + rows_per_band);
    const uint32_t band_rows = y1 - y0;
    const uint32_t row_band = 32;
    const uint32_t bands = (band_rows + row_band - 1u) / row_band;
    bt::platform::parallel_for(bands, [&](size_t bi) {
      const uint32_t ry0 = y0 + uint32_t(bi) * row_band;
      const uint32_t ry1 = std::min(y1, ry0 + row_band);
      if (is16) {
        const uint16_t* base = static_cast<const uint16_t*>(pixels);
        for (uint32_t y = ry0; y < ry1; ++y) {
          pack_sub_row16(base + size_t(y) * width * 4u,
                         band.data() + size_t(y - y0) * row_stride, width);
        }
      } else {
        const uint8_t* base = static_cast<const uint8_t*>(pixels);
        for (uint32_t y = ry0; y < ry1; ++y) {
          pack_sub_row8(base + size_t(y) * width * 4u,
                        band.data() + size_t(y - y0) * row_stride, width);
        }
      }
    });
    zs.next_in = band.data();
    zs.avail_in = uInt(size_t(band_rows) * row_stride);
    const int flush = (y1 == height) ? Z_FINISH : Z_NO_FLUSH;
    for (;;) {
      zs.next_out = zout.data();
      zs.avail_out = uInt(zout.size());
      const int zrc = deflate(&zs, flush);
      if (zrc == Z_STREAM_ERROR) {
        stream_ok = false;
        break;
      }
      const size_t produced = zout.size() - size_t(zs.avail_out);
      if (produced && !write_chunk(fp, "IDAT", zout.data(), produced)) {
        stream_ok = false;
        break;
      }
      if (zrc == Z_STREAM_END) break;
      /// WHY: a full output buffer means deflate still has pending bytes; anything else
      /// WHY: means this band is fully emitted and the next one can be filtered.
      if (zs.avail_out != 0) break;
    }
    y_next = y1;
  }
  deflateEnd(&zs);
  if (!stream_ok) return fail("PNG zlib deflate failed");
  if (!write_chunk(fp, "IEND", nullptr, 0)) {
    return fail("Failed writing PNG trailer: " + out_path);
  }
  if (std::fclose(fp) != 0) {
    std::remove(tmp.c_str());
    err = "Failed closing PNG output: " + out_path;
    return false;
  }
  if (std::rename(tmp.c_str(), out_path.c_str()) != 0) {
    std::remove(tmp.c_str());
    err = "Cannot replace output PNG: " + out_path;
    return false;
  }
  if (out_icc_embedded) *out_icc_embedded = true;
  return true;
}

bool write_jpeg_turbo(const std::string& out_path,
                      const void* pixels,
                      uint32_t width,
                      uint32_t height,
                      OutputColorSpace cs,
                      float quality,
                      const std::vector<uint8_t>& jpeg_icc_segs,
                      const ExportMetadata* metadata,
                      bool* out_icc_embedded,
                      std::string& err) {
  if (!pixels || width == 0 || height == 0) {
    err = "Invalid pixel buffer for JPEG export";
    return false;
  }
  if (jpeg_icc_segs.empty()) {
    err = "Failed to load standard ICC profile for JPEG: empty APP2 ICC segment set";
    return false;
  }
  tjhandle tj = tjInitCompress();
  if (!tj) {
    err = "tjInitCompress failed";
    return false;
  }
  unsigned char* jpegBuf = nullptr;
  unsigned long jpegSize = 0;
  const int q = std::clamp(int(quality * 100.0f + 0.5f), 1, 100);
  const int rc = tjCompress2(tj, static_cast<const unsigned char*>(pixels),
                             int(width), int(width * 4), int(height),
                             TJPF_RGBX, &jpegBuf, &jpegSize, TJSAMP_420, q,
                             TJFLAG_FASTDCT);
  tjDestroy(tj);
  if (rc != 0 || !jpegBuf || jpegSize < 2 || jpegBuf[0] != 0xFF || jpegBuf[1] != 0xD8) {
    if (jpegBuf) tjFree(jpegBuf);
    err = "tjCompress2 failed";
    return false;
  }

  std::vector<uint8_t> file;
  const std::vector<uint8_t> exif_blob = build_exif_tiff_blob(metadata, width, height, cs);
  file.reserve(2 + (exif_blob.empty() ? 0 : (10 + exif_blob.size())) +
               jpeg_icc_segs.size() + size_t(jpegSize));
  file.push_back(0xFF);
  file.push_back(0xD8);
  if (!exif_blob.empty() && exif_blob.size() <= 65527u) {
    const uint16_t app1_len = uint16_t(8u + exif_blob.size());
    file.push_back(0xFF);
    file.push_back(0xE1);
    file.push_back(uint8_t(app1_len >> 8));
    file.push_back(uint8_t(app1_len & 0xFF));
    static const char kExifHdr[6] = {'E', 'x', 'i', 'f', 0, 0};
    file.insert(file.end(), kExifHdr, kExifHdr + 6);
    file.insert(file.end(), exif_blob.begin(), exif_blob.end());
  }
  file.insert(file.end(), jpeg_icc_segs.begin(), jpeg_icc_segs.end());
  file.insert(file.end(), jpegBuf + 2, jpegBuf + jpegSize);
  tjFree(jpegBuf);

  if (!write_file_bytes_atomic(out_path, file, err)) return false;
  if (out_icc_embedded) *out_icc_embedded = true;
  return true;
}

const char* format_name(ExportFormat fmt) {
  switch (fmt) {
    case ExportFormat::PNG8: return "PNG8";
    case ExportFormat::PNG16: return "PNG16";
    case ExportFormat::TIFF8: return "TIFF8";
    case ExportFormat::TIFF16: return "TIFF16";
    case ExportFormat::HEIF_HW: return "HEIF_HW";
    case ExportFormat::JPEG_HW: return "JPEG_HW";
  }
  return "UNKNOWN";
}

}  // namespace

ExportFormat detect_export_format(const std::string& path, int bpp_hint) {
  auto dot = path.rfind('.');
  if (dot == std::string::npos) return (bpp_hint == 8) ? ExportFormat::PNG8 : ExportFormat::PNG16;
  std::string ext = path.substr(dot + 1);
  std::transform(ext.begin(), ext.end(), ext.begin(), ::tolower);
  if (ext == "heic" || ext == "heif") return ExportFormat::HEIF_HW;
  if (ext == "jpg" || ext == "jpeg") return ExportFormat::JPEG_HW;
  if (ext == "tif" || ext == "tiff") return (bpp_hint == 8) ? ExportFormat::TIFF8 : ExportFormat::TIFF16;
  return (bpp_hint == 8) ? ExportFormat::PNG8 : ExportFormat::PNG16;
}

bool export_image_media_engine(const std::string& out_path,
                               ExportFormat fmt,
                               const void* pixels,
                               uint32_t width,
                               uint32_t height,
                               OutputColorSpace color_space,
                               float quality,
                               double& out_ms,
                               std::string& err,
                               const std::string& icc_file_path,
                               int32_t rendering_intent,
                               const ExportMetadata* metadata,
                               bool* out_icc_embedded) {
  const double t0 = now_ms();
  if (out_icc_embedded) *out_icc_embedded = false;
  (void)rendering_intent;

  if (fmt == ExportFormat::TIFF8 || fmt == ExportFormat::TIFF16 || fmt == ExportFormat::HEIF_HW) {
    err = std::string("UNSUPPORTED_EXPORT_FORMAT: ") + format_name(fmt) +
          " has no Linux container encoder (Apple ImageIO / Media Engine only; use PNG8, "
          "PNG16 or JPEG on headless Linux)";
    out_ms = now_ms() - t0;
    return false;
  }
  if (color_space == OutputColorSpace::CustomICC && icc_file_path.empty()) {
    err = "Failed to read custom ICC profile file: OutputColorSpace::CustomICC needs "
          "--icc-file on Linux";
    out_ms = now_ms() - t0;
    return false;
  }
  bool ok = false;
  if (fmt == ExportFormat::PNG8 || fmt == ExportFormat::PNG16) {
    std::vector<uint8_t> iccp;
    if (!icc_file_path.empty()) {
      /// WHY: a custom profile is embedded verbatim, so the standard-space cache must not
      /// WHY: tag the pixels with the wrong built-in profile.
      std::vector<uint8_t> raw;
      if (!load_target_icc(color_space, icc_file_path, raw, err) ||
          !build_png_iccp_chunk(raw, iccp)) {
        if (err.empty()) err = "PNG iCCP chunk encode failed";
        out_ms = now_ms() - t0;
        return false;
      }
    } else {
      std::string icc_err;
      const CachedIcc* cached = get_cached_standard_icc(color_space, icc_err);
      if (!cached) {
        err = "Failed to load standard ICC profile for PNG" +
              (icc_err.empty() ? std::string() : ": " + icc_err);
        out_ms = now_ms() - t0;
        return false;
      }
      iccp = cached->png_iccp_chunk;
    }
    ok = write_png_zlib(out_path, fmt == ExportFormat::PNG16, pixels, width, height,
                        color_space, iccp, metadata, out_icc_embedded, err);
  } else {
    std::vector<uint8_t> segs;
    if (!icc_file_path.empty()) {
      std::vector<uint8_t> raw;
      if (!load_target_icc(color_space, icc_file_path, raw, err)) {
        out_ms = now_ms() - t0;
        return false;
      }
      append_jpeg_icc_segments(segs, raw);
      if (segs.empty()) {
        err = "JPEG APP2 ICC segment encode failed";
        out_ms = now_ms() - t0;
        return false;
      }
    } else {
      std::string icc_err;
      const CachedIcc* cached = get_cached_standard_icc(color_space, icc_err);
      if (!cached) {
        err = "Failed to load standard ICC profile for JPEG" +
              (icc_err.empty() ? std::string() : ": " + icc_err);
        out_ms = now_ms() - t0;
        return false;
      }
      segs = cached->jpeg_app2_segs;
    }
    ok = write_jpeg_turbo(out_path, pixels, width, height, color_space, quality, segs,
                          metadata, out_icc_embedded, err);
  }
  out_ms = now_ms() - t0;
  return ok;
}

bool export_hdr_gainmap_media_engine(const std::string& out_path,
                                     ExportFormat fmt,
                                     const uint8_t* sdr_rgba8,
                                     const float* hdr_linear_rec2020_f4,
                                     uint32_t width,
                                     uint32_t height,
                                     OutputColorSpace color_space,
                                     float hdr_headroom_ev,
                                     float quality,
                                     double& out_ms,
                                     std::string& err,
                                     const uint8_t* gpu_gainmap_u8) {
  (void)out_path;
  (void)fmt;
  (void)sdr_rgba8;
  (void)hdr_linear_rec2020_f4;
  (void)width;
  (void)height;
  (void)color_space;
  (void)hdr_headroom_ev;
  (void)quality;
  (void)gpu_gainmap_u8;
  out_ms = 0.0;
  err = "UNSUPPORTED_EXPORT_FORMAT: ISO 21496-1 HDR gain map export (JPEG/HEIC auxiliary "
        "image + hdrgm:* metadata) has no Linux container encoder (Apple Media Engine only)";
  return false;
}

bool export_hdr_pq10_media_engine(const std::string& out_path,
                                  const uint16_t* pq_rgba16,
                                  uint32_t width,
                                  uint32_t height,
                                  float quality,
                                  double& out_ms,
                                  std::string& err) {
  (void)out_path;
  (void)pq_rgba16;
  (void)width;
  (void)height;
  (void)quality;
  out_ms = 0.0;
  err = "UNSUPPORTED_EXPORT_FORMAT: 10-bit ITU-R BT.2100 PQ Rec.2020 HEIC export has no "
        "Linux container encoder (Apple Media Engine only)";
  return false;
}

}  // namespace bt
