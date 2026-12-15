#import "silicon/media_export.h"
#import <CoreGraphics/CoreGraphics.h>
#import <CoreVideo/CoreVideo.h>
#import <Foundation/Foundation.h>
#import <ImageIO/ImageIO.h>
#import <UniformTypeIdentifiers/UniformTypeIdentifiers.h>
#include <dispatch/dispatch.h>
#include <fcntl.h>
#include <sys/uio.h>
#include <turbojpeg.h>
#include <unistd.h>
#include <zlib.h>
#include <algorithm>
#include <array>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <mutex>
#include <vector>

namespace bt {

namespace {
static double now_ms() {
  using clk = std::chrono::steady_clock;
  return std::chrono::duration<double, std::milli>(clk::now().time_since_epoch()).count();
}

// EXIF wants "YYYY:MM:DD HH:MM:SS"; the kernel speaks ISO-8601. Convert when the
// input is ISO-8601, otherwise pass the caller's string through untouched.
static std::string exif_datetime_str(const std::string& ts) {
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

static NSString* exif_datetime(const std::string& ts) {
  const std::string s = exif_datetime_str(ts);
  return s.empty() ? nil : [NSString stringWithUTF8String:s.c_str()];
}

// Builds the ImageIO property dictionary carrying source EXIF + the target
// orientation. Returns nil when there is nothing to embed (byte-exact legacy
// output for metadata-free exports).
static NSDictionary* build_export_property_dict(const bt::ExportMetadata* meta,
                                                float quality) {
  NSMutableDictionary* props = [NSMutableDictionary dictionary];
  props[(id)kCGImageDestinationLossyCompressionQuality] = @(quality);
  if (meta == nullptr || meta->empty()) return props;

  props[(id)kCGImagePropertyOrientation] = @(int(meta->orientation > 0 ? meta->orientation : 1));

  NSMutableDictionary* tiff = [NSMutableDictionary dictionary];
  if (!meta->make.empty()) tiff[(id)kCGImagePropertyTIFFMake] = [NSString stringWithUTF8String:meta->make.c_str()];
  if (!meta->model.empty()) tiff[(id)kCGImagePropertyTIFFModel] = [NSString stringWithUTF8String:meta->model.c_str()];
  if (!meta->software.empty()) tiff[(id)kCGImagePropertyTIFFSoftware] = [NSString stringWithUTF8String:meta->software.c_str()];
  tiff[(id)kCGImagePropertyTIFFOrientation] = @(int(meta->orientation > 0 ? meta->orientation : 1));
  if (tiff.count > 0) props[(id)kCGImagePropertyTIFFDictionary] = tiff;

  NSMutableDictionary* exif = [NSMutableDictionary dictionary];
  if (!meta->lens.empty()) exif[(id)kCGImagePropertyExifLensModel] = [NSString stringWithUTF8String:meta->lens.c_str()];
  if (meta->iso > 0.0f) exif[(id)kCGImagePropertyExifISOSpeedRatings] = @[@(int(meta->iso + 0.5f))];
  if (meta->aperture > 0.0f) exif[(id)kCGImagePropertyExifFNumber] = @(double(meta->aperture));
  if (meta->shutter > 0.0f) exif[(id)kCGImagePropertyExifExposureTime] = @(double(meta->shutter));
  NSString* dt = exif_datetime(meta->timestamp);
  if (dt) exif[(id)kCGImagePropertyExifDateTimeOriginal] = dt;
  if (dt) exif[(id)kCGImagePropertyExifDateTimeDigitized] = dt;
  if (exif.count > 0) props[(id)kCGImagePropertyExifDictionary] = exif;
  return props;
}

static CGColorSpaceRef create_cg_colorspace(OutputColorSpace cs,
                                            const std::string& icc_file_path,
                                            std::string& err) {
  if (!icc_file_path.empty()) {
    NSData* iccData = [NSData dataWithContentsOfFile:[NSString stringWithUTF8String:icc_file_path.c_str()]];
    if (!iccData || iccData.length == 0) {
      err = "Failed to read custom ICC profile file: " + icc_file_path;
      return nullptr;
    }
    CGColorSpaceRef custom = CGColorSpaceCreateWithICCData((__bridge CFDataRef)iccData);
    if (!custom) {
      err = "Invalid ICC profile data in: " + icc_file_path;
      return nullptr;
    }
    return custom;
  }
  switch (cs) {
    case OutputColorSpace::DisplayP3:
      return CGColorSpaceCreateWithName(kCGColorSpaceDisplayP3);
    case OutputColorSpace::AdobeRGB:
      return CGColorSpaceCreateWithName(kCGColorSpaceAdobeRGB1998);
    case OutputColorSpace::Rec2020:
      return CGColorSpaceCreateWithName(kCGColorSpaceITUR_2020);
    case OutputColorSpace::SRGB:
    default:
      return CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
  }
}

static CGColorRenderingIntent to_cg_intent(int32_t intent) {
  switch (intent) {
    case 1: return kCGRenderingIntentRelativeColorimetric;
    case 2: return kCGRenderingIntentSaturation;
    case 3: return kCGRenderingIntentAbsoluteColorimetric;
    default: return kCGRenderingIntentPerceptual;
  }
}

// ---------------------------------------------------------------------------
// B11: real ICC embedding / verification.
//
// ImageIO silently elides an sRGB ICC profile from JPEG (and from PNG/TIFF for
// every space), which made `icc.embedded` report a heuristic instead of the
// bytes on disk. We keep ImageIO for pixels/metadata and then splice the actual
// profile into the container ourselves (JPEG APP2, PNG iCCP, TIFF tag 34675),
// using only ImageIO + zlib (both already linked; zero new dependencies).
// ---------------------------------------------------------------------------
static bool read_file_bytes(const std::string& path, std::vector<uint8_t>& out) {
  FILE* fp = std::fopen(path.c_str(), "rb");
  if (!fp) return false;
  std::fseek(fp, 0, SEEK_END);
  const long n = std::ftell(fp);
  std::fseek(fp, 0, SEEK_SET);
  if (n < 0) { std::fclose(fp); return false; }
  out.resize(size_t(n));
  const size_t got = out.empty() ? 0 : std::fread(out.data(), 1, out.size(), fp);
  std::fclose(fp);
  return got == out.size();
}

static bool write_file_bytes_atomic(const std::string& path, const std::vector<uint8_t>& bytes,
                                    std::string& err) {
  const std::string tmp = path + ".icc.tmp";
  FILE* fp = std::fopen(tmp.c_str(), "wb");
  if (!fp) { err = "Cannot open temporary ICC output: " + tmp; return false; }
  const bool ok = bytes.empty() || std::fwrite(bytes.data(), 1, bytes.size(), fp) == bytes.size();
  if (std::fclose(fp) != 0 || !ok) {
    std::remove(tmp.c_str());
    err = "Cannot write temporary ICC output: " + tmp;
    return false;
  }
  if (std::rename(tmp.c_str(), path.c_str()) != 0) {
    std::remove(tmp.c_str());
    err = "Cannot replace output with ICC-embedded file: " + path;
    return false;
  }
  return true;
}

static bool has_bytes(const std::vector<uint8_t>& b, const char* needle) {
  const size_t n = std::strlen(needle);
  if (n == 0 || b.size() < n) return false;
  return std::search(b.begin(), b.end(), needle, needle + n) != b.end();
}

static bool jpeg_has_icc(const std::vector<uint8_t>& b) { return has_bytes(b, "ICC_PROFILE"); }
static bool png_has_icc(const std::vector<uint8_t>& b) { return has_bytes(b, "iCCP"); }
// A TIFF ICC profile is raw ICC data (never compressed), so its mandatory
// header signature "acsp" is present verbatim in the file.
static bool tiff_has_icc(const std::vector<uint8_t>& b) { return has_bytes(b, "acsp"); }

static bool heic_has_icc(const std::vector<uint8_t>& b) {
  // HEIF colour information is a `colr` box whose payload starts with `prof`
  // (ICC) or `nclx` (numeric). Only `prof` is a real embedded ICC profile.
  for (size_t i = 0; i + 8 <= b.size(); ++i) {
    if (b[i] == 'c' && b[i + 1] == 'o' && b[i + 2] == 'l' && b[i + 3] == 'r') {
      if (b[i + 4] == 'p' && b[i + 5] == 'r' && b[i + 6] == 'o' && b[i + 7] == 'f') return true;
    }
  }
  return false;
}

static bool file_has_icc(ExportFormat fmt, const std::vector<uint8_t>& b) {
  switch (fmt) {
    case ExportFormat::JPEG_HW: return jpeg_has_icc(b);
    case ExportFormat::PNG8:
    case ExportFormat::PNG16: return png_has_icc(b);
    case ExportFormat::TIFF8:
    case ExportFormat::TIFF16: return tiff_has_icc(b);
    case ExportFormat::HEIF_HW: return heic_has_icc(b);
  }
  return false;
}

static bool load_target_icc(OutputColorSpace cs, const std::string& icc_file_path,
                            std::vector<uint8_t>& out, std::string& err) {
  if (!icc_file_path.empty()) return read_file_bytes(icc_file_path, out);
  CGColorSpaceRef space = create_cg_colorspace(cs, std::string(), err);
  if (!space) return false;
  CFDataRef data = CGColorSpaceCopyICCData(space);
  CGColorSpaceRelease(space);
  if (!data) { err = "CGColorSpaceCopyICCData failed"; return false; }
  out.assign(CFDataGetBytePtr(data), CFDataGetBytePtr(data) + CFDataGetLength(data));
  CFRelease(data);
  return !out.empty();
}

static void append_jpeg_icc_segments(std::vector<uint8_t>& out, const std::vector<uint8_t>& icc) {
  constexpr size_t kMaxPayload = 65519;  // 65535 - 2 len - 12 signature - 2 seq/total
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

static bool inject_jpeg_icc(std::vector<uint8_t>& b, const std::vector<uint8_t>& icc) {
  if (b.size() < 2 || b[0] != 0xFF || b[1] != 0xD8) return false;
  constexpr size_t kMaxPayload = 65519;
  const size_t chunks = std::max<size_t>(1, (icc.size() + kMaxPayload - 1) / kMaxPayload);
  if (chunks > 255) return false;
  std::vector<uint8_t> out;
  out.reserve(b.size() + icc.size() + 32 * chunks);
  out.push_back(0xFF);
  out.push_back(0xD8);
  append_jpeg_icc_segments(out, icc);
  out.insert(out.end(), b.begin() + 2, b.end());
  b.swap(out);
  return true;
}

static void put_be32_ptr(uint8_t* p, uint32_t v) {
  p[0] = uint8_t(v >> 24);
  p[1] = uint8_t(v >> 16);
  p[2] = uint8_t(v >> 8);
  p[3] = uint8_t(v);
}

static void put_be32(std::vector<uint8_t>& b, size_t at, uint32_t v) {
  put_be32_ptr(b.data() + at, v);
}

static uint32_t get_be32(const uint8_t* p) {
  return (uint32_t(p[0]) << 24) | (uint32_t(p[1]) << 16) | (uint32_t(p[2]) << 8) | uint32_t(p[3]);
}

static bool build_png_iccp_chunk(const std::vector<uint8_t>& icc, std::vector<uint8_t>& chunk) {
  uLongf comp_len = compressBound(uLong(icc.size()));
  std::vector<uint8_t> comp(comp_len);
  if (compress2(comp.data(), &comp_len, icc.data(), uLong(icc.size()), Z_BEST_COMPRESSION) != Z_OK) return false;
  comp.resize(comp_len);

  std::vector<uint8_t> data;
  static const char kName[] = "ICC Profile";
  data.reserve(sizeof(kName) + 1 + comp.size());
  data.insert(data.end(), kName, kName + sizeof(kName));  // includes trailing NUL
  data.push_back(0);                                      // compression method: deflate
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

static bool inject_png_icc(std::vector<uint8_t>& b, const std::vector<uint8_t>& icc) {
  static const uint8_t kSig[8] = {0x89, 'P', 'N', 'G', 0x0D, 0x0A, 0x1A, 0x0A};
  if (b.size() < 8 || std::memcmp(b.data(), kSig, 8) != 0) return false;
  // Insert right after IHDR (spec: iCCP must be before IDAT).
  if (b.size() < 8 + 8 + 4) return false;
  const uint32_t ihdr_len = get_be32(b.data() + 8);
  const size_t insert_at = size_t(8) + 8 + ihdr_len + 4;  // sig + len/type + data + crc
  if (insert_at > b.size()) return false;

  std::vector<uint8_t> chunk;
  if (!build_png_iccp_chunk(icc, chunk)) return false;
  b.insert(b.begin() + long(insert_at), chunk.begin(), chunk.end());
  return true;
}

struct CachedStandardIcc {
  std::vector<uint8_t> raw_icc;
  std::vector<uint8_t> png_iccp_chunk;
  std::vector<uint8_t> jpeg_app2_segs;
  bool valid = false;
};

static const CachedStandardIcc* get_cached_standard_icc(OutputColorSpace cs) {
  static std::array<CachedStandardIcc, 4> cache;
  static std::array<std::once_flag, 4> once;
  size_t idx = 0;
  switch (cs) {
    case OutputColorSpace::DisplayP3: idx = 1; break;
    case OutputColorSpace::AdobeRGB: idx = 2; break;
    case OutputColorSpace::Rec2020: idx = 3; break;
    case OutputColorSpace::SRGB:
    default: idx = 0; cs = OutputColorSpace::SRGB; break;
  }
  std::call_once(once[idx], [idx, cs]() {
    std::string err;
    CachedStandardIcc& c = cache[idx];
    if (!load_target_icc(cs, std::string(), c.raw_icc, err)) return;
    if (!build_png_iccp_chunk(c.raw_icc, c.png_iccp_chunk)) return;
    append_jpeg_icc_segments(c.jpeg_app2_segs, c.raw_icc);
    c.valid = !c.raw_icc.empty() && !c.png_iccp_chunk.empty() && !c.jpeg_app2_segs.empty();
  });
  return cache[idx].valid ? &cache[idx] : nullptr;
}

// Builds a standard little-endian TIFF EXIF blob (IFD0 + ExifIFD) shared
// directly by PNG `eXIf` chunks and JPEG `APP1` ("Exif\0\0" + blob) segments.
static std::vector<uint8_t> build_exif_tiff_blob(const ExportMetadata* meta,
                                                 uint32_t width,
                                                 uint32_t height,
                                                 OutputColorSpace cs) {
  if (meta == nullptr || meta->empty()) return {};

  struct Entry {
    uint16_t tag;
    uint16_t type;   // 2=ASCII, 3=SHORT, 4=LONG, 5=RATIONAL
    uint32_t count;
    std::vector<uint8_t> data;
  };
  auto push_u16 = [](std::vector<uint8_t>& b, uint16_t v) {
    b.push_back(uint8_t(v));
    b.push_back(uint8_t(v >> 8));
  };
  auto push_u32 = [](std::vector<uint8_t>& b, uint32_t v) {
    b.push_back(uint8_t(v));
    b.push_back(uint8_t(v >> 8));
    b.push_back(uint8_t(v >> 16));
    b.push_back(uint8_t(v >> 24));
  };
  auto make_ascii = [](uint16_t tag, const std::string& s) {
    Entry e{tag, 2, uint32_t(s.size() + 1), {}};
    e.data.assign(s.begin(), s.end());
    e.data.push_back(0);
    return e;
  };
  auto make_u16 = [&](uint16_t tag, uint16_t v) {
    Entry e{tag, 3, 1, {}};
    push_u16(e.data, v);
    return e;
  };
  auto make_u32 = [&](uint16_t tag, uint32_t v) {
    Entry e{tag, 4, 1, {}};
    push_u32(e.data, v);
    return e;
  };
  auto make_rat = [&](uint16_t tag, uint32_t num, uint32_t den) {
    Entry e{tag, 5, 1, {}};
    push_u32(e.data, num);
    push_u32(e.data, den);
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
    if (iso_val > 65535L) {
      exif.push_back(make_u32(0x8833, uint32_t(iso_val)));
    }
  }
  if (!dt.empty()) {
    exif.push_back(make_ascii(0x9003, dt));
    exif.push_back(make_ascii(0x9004, dt));
  }
  exif.push_back(make_u16(0xA001, (cs == OutputColorSpace::SRGB) ? 1u : 0xFFFFu));
  exif.push_back(make_u32(0xA002, width));
  exif.push_back(make_u32(0xA003, height));
  if (!meta->lens.empty()) exif.push_back(make_ascii(0xA434, meta->lens));

  // Reserve ExifIFD pointer slot in IFD0 (updated once offset is known)
  ifd0.push_back(make_u32(0x8769, 0));

  auto by_tag = [](const Entry& a, const Entry& b) { return a.tag < b.tag; };
  std::sort(ifd0.begin(), ifd0.end(), by_tag);
  std::sort(exif.begin(), exif.end(), by_tag);

  // Layout: [8B TIFF hdr] [IFD0] [IFD0 overflow data] [ExifIFD] [ExifIFD overflow data]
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
      push_u32(e.data, exif_off);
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
  out.push_back('I'); out.push_back('I');
  push_u16(out, 42);
  push_u32(out, ifd0_off);

  auto emit_ifd = [&](const std::vector<Entry>& list, const std::vector<uint32_t>& offs) {
    push_u16(out, uint16_t(list.size()));
    for (size_t i = 0; i < list.size(); ++i) {
      push_u16(out, list[i].tag);
      push_u16(out, list[i].type);
      push_u32(out, list[i].count);
      if (list[i].data.size() <= 4) {
        for (size_t k = 0; k < 4; ++k) out.push_back(k < list[i].data.size() ? list[i].data[k] : 0);
      } else {
        push_u32(out, offs[i]);
      }
    }
    push_u32(out, 0);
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

static bool write_all_fd(int fd, const uint8_t* p, size_t len) {
  size_t off = 0;
  while (off < len) {
    const ssize_t n = ::write(fd, p + off, len - off);
    if (n < 0) {
      if (errno == EINTR) continue;
      return false;
    }
    off += size_t(n);
  }
  return true;
}

static bool write_png_chunk_fp(FILE* fp, const char tag[4],
                               const uint8_t* p0, size_t n0,
                               const uint8_t* p1 = nullptr, size_t n1 = 0,
                               const uint8_t* p2 = nullptr, size_t n2 = 0) {
  const uint64_t total_len = uint64_t(n0) + n1 + n2;
  if (total_len > 0x7FFFFFFFULL) return false;
  uint8_t hdr[8];
  put_be32_ptr(hdr, uint32_t(total_len));
  std::memcpy(hdr + 4, tag, 4);
  if (std::fwrite(hdr, 1, 8, fp) != 8) return false;
  uLong crc = crc32(0L, Z_NULL, 0);
  crc = crc32(crc, hdr + 4, 4);
  if (n0 > 0) {
    if (std::fwrite(p0, 1, n0, fp) != n0) return false;
    crc = crc32(crc, p0, uInt(n0));
  }
  if (n1 > 0) {
    if (std::fwrite(p1, 1, n1, fp) != n1) return false;
    crc = crc32(crc, p1, uInt(n1));
  }
  if (n2 > 0) {
    if (std::fwrite(p2, 1, n2, fp) != n2) return false;
    crc = crc32(crc, p2, uInt(n2));
  }
  uint8_t crc_be[4];
  put_be32_ptr(crc_be, uint32_t(crc));
  return std::fwrite(crc_be, 1, 4, fp) == 4;
}

// Direct single-pass parallel zlib PNG8 / PNG16 encoder (Sub row filter +
// GCD-parallel raw deflate + single atomic disk write with iCCP + eXIf).
static bool write_png_direct_fast(const std::string& out_path,
                                  bool is16,
                                  const void* pixels,
                                  uint32_t width,
                                  uint32_t height,
                                  OutputColorSpace cs,
                                  const ExportMetadata* metadata,
                                  bool* out_icc_embedded,
                                  std::string& err) {
  if (!pixels || width == 0 || height == 0) {
    err = "Invalid pixel buffer for PNG export";
    return false;
  }
  const CachedStandardIcc* icc = get_cached_standard_icc(cs);
  if (!icc) {
    err = "Failed to load standard ICC profile for PNG";
    return false;
  }

  const size_t bpp = is16 ? 6u : 3u;
  const size_t row_payload = size_t(width) * bpp;
  const size_t row_stride = 1u + row_payload;
  const uint64_t total_raw = uint64_t(height) * uint64_t(row_stride);
  const uint32_t slices = (total_raw >= 512ULL * 1024ULL)
      ? std::min<uint32_t>(height, std::clamp<uint32_t>(uint32_t(total_raw / (512ULL * 1024ULL)), 8u, 32u))
      : 1u;

  struct SliceOut {
    std::vector<uint8_t> comp;
    uLong adler = 1;
    size_t raw_len = 0;
    bool ok = false;
  };
  std::vector<SliceOut> res(slices);
  SliceOut* res_ptr = res.data();

  auto encode_slice = [&](size_t si) {
    const uint32_t y0 = uint32_t((uint64_t(si) * height) / slices);
    const uint32_t y1 = uint32_t((uint64_t(si + 1) * height) / slices);
    const uint32_t nh = y1 - y0;
    const size_t raw_len = size_t(nh) * row_stride;
    std::unique_ptr<uint8_t[]> raw(new uint8_t[raw_len]);

    if (is16) {
      const uint16_t* base16 = static_cast<const uint16_t*>(pixels);
      for (uint32_t ry = 0; ry < nh; ++ry) {
        const uint16_t* sp = base16 + size_t(y0 + ry) * width * 4u;
        uint8_t* dp = raw.get() + size_t(ry) * row_stride;
        dp[0] = 1;  // PNG Sub filter
        uint8_t* dst = dp + 1;
        uint8_t pr_hi = 0, pr_lo = 0, pg_hi = 0, pg_lo = 0, pb_hi = 0, pb_lo = 0;
        for (uint32_t x = 0; x < width; ++x) {
          const uint16_t r = sp[0], g = sp[1], b = sp[2];
          sp += 4;
          const uint8_t r_hi = uint8_t(r >> 8), r_lo = uint8_t(r);
          const uint8_t g_hi = uint8_t(g >> 8), g_lo = uint8_t(g);
          const uint8_t b_hi = uint8_t(b >> 8), b_lo = uint8_t(b);
          dst[0] = uint8_t(r_hi - pr_hi); pr_hi = r_hi;
          dst[1] = uint8_t(r_lo - pr_lo); pr_lo = r_lo;
          dst[2] = uint8_t(g_hi - pg_hi); pg_hi = g_hi;
          dst[3] = uint8_t(g_lo - pg_lo); pg_lo = g_lo;
          dst[4] = uint8_t(b_hi - pb_hi); pb_hi = b_hi;
          dst[5] = uint8_t(b_lo - pb_lo); pb_lo = b_lo;
          dst += 6;
        }
      }
    } else {
      const uint8_t* base8 = static_cast<const uint8_t*>(pixels);
      for (uint32_t ry = 0; ry < nh; ++ry) {
        const uint8_t* sp = base8 + size_t(y0 + ry) * width * 4u;
        uint8_t* dp = raw.get() + size_t(ry) * row_stride;
        dp[0] = 1;  // PNG Sub filter
        uint8_t* dst = dp + 1;
        uint8_t pr = 0, pg = 0, pb = 0;
        for (uint32_t x = 0; x < width; ++x) {
          const uint8_t r = sp[0], g = sp[1], b = sp[2];
          sp += 4;
          dst[0] = uint8_t(r - pr); pr = r;
          dst[1] = uint8_t(g - pg); pg = g;
          dst[2] = uint8_t(b - pb); pb = b;
          dst += 3;
        }
      }
    }

    SliceOut& so = res_ptr[si];
    so.raw_len = raw_len;
    uLong ad = adler32(0L, Z_NULL, 0);
    for (size_t off = 0; off < raw_len;) {
      const size_t chunk = std::min<size_t>(raw_len - off, 1u << 30);
      ad = adler32_z(ad, raw.get() + off, chunk);
      off += chunk;
    }
    so.adler = ad;

    z_stream zs{};
    if (deflateInit2(&zs, /*level=*/1, Z_DEFLATED, -15, 9, Z_DEFAULT_STRATEGY) != Z_OK) return;
    const bool is_last = (si + 1 == slices);
    const size_t init_cap = size_t(deflateBound(&zs, uLong(std::min<size_t>(raw_len, 1u << 30)))) + 256u;
    so.comp.resize(init_cap);
    size_t in_off = 0;
    size_t out_off = 0;
    bool ok = true;
    while (true) {
      const size_t rem_in = raw_len - in_off;
      const uInt take = uInt(std::min<size_t>(rem_in, 1u << 29));
      const bool final_piece = (in_off + take == raw_len);
      const int flush = final_piece ? (is_last ? Z_FINISH : Z_FULL_FLUSH) : Z_NO_FLUSH;
      zs.next_in = raw.get() + in_off;
      zs.avail_in = take;
      while (true) {
        if (out_off == so.comp.size()) {
          so.comp.resize(so.comp.size() + std::max<size_t>(65536u, so.comp.size() / 4u));
        }
        zs.next_out = so.comp.data() + out_off;
        zs.avail_out = uInt(std::min<size_t>(so.comp.size() - out_off, 1u << 29));
        const uInt prev_out = zs.avail_out;
        const int rc = deflate(&zs, flush);
        out_off += size_t(prev_out - zs.avail_out);
        if (rc == Z_STREAM_ERROR) { ok = false; break; }
        if (rc == Z_BUF_ERROR && zs.avail_out > 0) {
          if (zs.avail_in == 0) break;
          ok = false;
          break;
        }
        if (zs.avail_in == 0 && zs.avail_out > 0) {
          if (flush == Z_FINISH && rc != Z_STREAM_END) continue;
          break;
        }
      }
      in_off += take;
      if (!ok || in_off == raw_len) break;
    }
    deflateEnd(&zs);
    if (ok) {
      so.comp.resize(out_off);
      so.ok = true;
    }
  };

  if (slices == 1) {
    encode_slice(0);
  } else {
    dispatch_apply(slices, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t si) {
      encode_slice(si);
    });
  }

  for (const auto& s : res) {
    if (!s.ok) {
      err = "zlib PNG deflate failed";
      return false;
    }
  }

  const std::vector<uint8_t> exif_blob = build_exif_tiff_blob(metadata, width, height, cs);
  const std::string tmp = out_path + ".bt.tmp";
  FILE* fp = std::fopen(tmp.c_str(), "wb");
  if (!fp) {
    err = "Cannot open temporary PNG output: " + tmp;
    return false;
  }
  std::unique_ptr<char[]> io_buf(new char[256u * 1024u]);
  std::setvbuf(fp, io_buf.get(), _IOFBF, 256u * 1024u);

  static const uint8_t kSig[8] = {0x89, 'P', 'N', 'G', 0x0D, 0x0A, 0x1A, 0x0A};
  uint8_t ihdr[13];
  put_be32_ptr(ihdr + 0, width);
  put_be32_ptr(ihdr + 4, height);
  ihdr[8] = is16 ? 16 : 8;
  ihdr[9] = 2;   // RGB
  ihdr[10] = 0;  // deflate
  ihdr[11] = 0;  // adaptive filtering
  ihdr[12] = 0;  // non-interlaced

  bool ok = std::fwrite(kSig, 1, 8, fp) == 8 &&
            write_png_chunk_fp(fp, "IHDR", ihdr, 13) &&
            std::fwrite(icc->png_iccp_chunk.data(), 1, icc->png_iccp_chunk.size(), fp) == icc->png_iccp_chunk.size();

  if (ok && !exif_blob.empty()) {
    ok = write_png_chunk_fp(fp, "eXIf", exif_blob.data(), exif_blob.size());
  }

  uLong total_adler = adler32(0L, Z_NULL, 0);
  for (uint32_t si = 0; ok && si < slices; ++si) {
    total_adler = adler32_combine(total_adler, res[si].adler, z_off_t(res[si].raw_len));
    const uint8_t zhdr[2] = {0x78, 0x01};
    uint8_t adler_be[4];
    put_be32_ptr(adler_be, uint32_t(total_adler));
    const uint8_t* p0 = (si == 0) ? zhdr : res[si].comp.data();
    const size_t n0 = (si == 0) ? 2u : res[si].comp.size();
    const uint8_t* p1 = (si == 0) ? res[si].comp.data() : ((si + 1 == slices) ? adler_be : nullptr);
    const size_t n1 = (si == 0) ? res[si].comp.size() : ((si + 1 == slices) ? 4u : 0u);
    const uint8_t* p2 = (si == 0 && slices == 1) ? adler_be : nullptr;
    const size_t n2 = (si == 0 && slices == 1) ? 4u : 0u;
    ok = write_png_chunk_fp(fp, "IDAT", p0, n0, p1, n1, p2, n2);
  }
  if (ok) ok = write_png_chunk_fp(fp, "IEND", nullptr, 0);

  if (std::fclose(fp) != 0 || !ok) {
    std::remove(tmp.c_str());
    err = "Failed writing PNG output: " + out_path;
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

static bool write_jpeg_turbo_fast(const std::string& out_path,
                                  const void* pixels,
                                  uint32_t width,
                                  uint32_t height,
                                  OutputColorSpace cs,
                                  float quality,
                                  const ExportMetadata* metadata,
                                  bool* out_icc_embedded,
                                  std::string& err) {
  if (!pixels || width == 0 || height == 0) {
    err = "Invalid pixel buffer for JPEG export";
    return false;
  }
  const CachedStandardIcc* icc = get_cached_standard_icc(cs);
  if (!icc) {
    err = "Failed to load standard ICC profile for JPEG";
    return false;
  }
  thread_local tjhandle tj = tjInitCompress();
  if (!tj) return false;

  unsigned char* jpegBuf = nullptr;
  unsigned long jpegSize = 0;
  const int q = std::clamp(int(quality * 100.0f + 0.5f), 1, 100);
  const int rc = tjCompress2(tj, static_cast<const unsigned char*>(pixels),
                             int(width), int(width * 4), int(height),
                             TJPF_RGBX, &jpegBuf, &jpegSize, TJSAMP_420, q,
                             TJFLAG_FASTDCT);
  if (rc != 0 || !jpegBuf || jpegSize < 2 || jpegBuf[0] != 0xFF || jpegBuf[1] != 0xD8) {
    if (jpegBuf) tjFree(jpegBuf);
    return false;
  }

  std::vector<uint8_t> head;
  const std::vector<uint8_t> exif_blob = build_exif_tiff_blob(metadata, width, height, cs);
  head.reserve(2 + (exif_blob.empty() ? 0 : (10 + exif_blob.size())) + icc->jpeg_app2_segs.size());
  head.push_back(0xFF);
  head.push_back(0xD8);
  if (!exif_blob.empty() && exif_blob.size() <= 65527u) {
    const uint16_t app1_len = uint16_t(8u + exif_blob.size());
    head.push_back(0xFF);
    head.push_back(0xE1);
    head.push_back(uint8_t(app1_len >> 8));
    head.push_back(uint8_t(app1_len & 0xFF));
    static const char kExifHdr[6] = {'E', 'x', 'i', 'f', 0, 0};
    head.insert(head.end(), kExifHdr, kExifHdr + 6);
    head.insert(head.end(), exif_blob.begin(), exif_blob.end());
  }
  head.insert(head.end(), icc->jpeg_app2_segs.begin(), icc->jpeg_app2_segs.end());

  const std::string tmp = out_path + ".bt.tmp";
  const int fd = ::open(tmp.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
  if (fd < 0) {
    tjFree(jpegBuf);
    err = "Cannot open temporary JPEG output: " + tmp;
    return false;
  }

  bool ok = write_all_fd(fd, head.data(), head.size()) &&
            write_all_fd(fd, jpegBuf + 2, size_t(jpegSize - 2));
  const int close_rc = ::close(fd);
  tjFree(jpegBuf);
  if (close_rc != 0 || !ok) {
    std::remove(tmp.c_str());
    err = "Failed writing JPEG output: " + out_path;
    return false;
  }
  if (std::rename(tmp.c_str(), out_path.c_str()) != 0) {
    std::remove(tmp.c_str());
    err = "Cannot replace output JPEG: " + out_path;
    return false;
  }
  if (out_icc_embedded) *out_icc_embedded = true;
  return true;
}

static uint16_t tiff_u16(const std::vector<uint8_t>& b, size_t at, bool le) {
  return le ? uint16_t(b[at] | (b[at + 1] << 8)) : uint16_t((b[at] << 8) | b[at + 1]);
}
static uint32_t tiff_u32(const std::vector<uint8_t>& b, size_t at, bool le) {
  return le ? (uint32_t(b[at]) | (uint32_t(b[at + 1]) << 8) | (uint32_t(b[at + 2]) << 16) |
                  (uint32_t(b[at + 3]) << 24))
            : (uint32_t(b[at]) << 24) | (uint32_t(b[at + 1]) << 16) | (uint32_t(b[at + 2]) << 8) |
                  uint32_t(b[at + 3]);
}
static void tiff_w16(std::vector<uint8_t>& b, size_t at, uint16_t v, bool le) {
  if (le) { b[at] = uint8_t(v); b[at + 1] = uint8_t(v >> 8); }
  else { b[at] = uint8_t(v >> 8); b[at + 1] = uint8_t(v); }
}
static void tiff_w32(std::vector<uint8_t>& b, size_t at, uint32_t v, bool le) {
  if (le) {
    b[at] = uint8_t(v); b[at + 1] = uint8_t(v >> 8); b[at + 2] = uint8_t(v >> 16); b[at + 3] = uint8_t(v >> 24);
  } else {
    b[at] = uint8_t(v >> 24); b[at + 1] = uint8_t(v >> 16); b[at + 2] = uint8_t(v >> 8); b[at + 3] = uint8_t(v);
  }
}

// Append a fresh IFD0 carrying every original entry plus tag 34675 (ICC
// Profile), then point the TIFF header at it. Existing value offsets stay valid
// because no original byte is moved; only the header pointer changes.
static bool inject_tiff_icc(std::vector<uint8_t>& b, const std::vector<uint8_t>& icc) {
  if (b.size() < 8) return false;
  const bool le = (b[0] == 'I' && b[1] == 'I');
  const bool be = (b[0] == 'M' && b[1] == 'M');
  if (!le && !be) return false;
  if (tiff_u16(b, 2, le) != 42) return false;  // classic TIFF only (BigTIFF = 43)
  const uint32_t ifd0 = tiff_u32(b, 4, le);
  if (size_t(ifd0) + 2 > b.size()) return false;
  const uint16_t count = tiff_u16(b, ifd0, le);
  const size_t entries_end = size_t(ifd0) + 2 + size_t(count) * 12;
  if (entries_end + 4 > b.size()) return false;

  std::vector<uint8_t> old_entries(b.begin() + long(ifd0) + 2, b.begin() + long(entries_end));
  const uint32_t next_ifd = tiff_u32(b, entries_end, le);

  const size_t new_ifd = (b.size() + 1) & ~size_t(1);
  size_t icc_off = new_ifd + 2 + (size_t(count) + 1) * 12 + 4;
  icc_off = (icc_off + 1) & ~size_t(1);
  b.resize(icc_off + icc.size(), 0);

  tiff_w16(b, new_ifd, uint16_t(count + 1), le);
  size_t out_pos = new_ifd + 2;
  bool inserted = false;
  for (size_t i = 0; i < count; ++i) {
    const uint8_t* e = old_entries.data() + i * 12;
    const uint16_t tag = le ? uint16_t(e[0] | (e[1] << 8)) : uint16_t((e[0] << 8) | e[1]);
    if (!inserted && tag > 34675) {
      tiff_w16(b, out_pos, 34675, le);
      tiff_w16(b, out_pos + 2, 7, le);  // UNDEFINED
      tiff_w32(b, out_pos + 4, uint32_t(icc.size()), le);
      tiff_w32(b, out_pos + 8, uint32_t(icc_off), le);
      out_pos += 12;
      inserted = true;
    }
    std::memcpy(b.data() + out_pos, e, 12);
    out_pos += 12;
  }
  if (!inserted) {
    tiff_w16(b, out_pos, 34675, le);
    tiff_w16(b, out_pos + 2, 7, le);
    tiff_w32(b, out_pos + 4, uint32_t(icc.size()), le);
    tiff_w32(b, out_pos + 8, uint32_t(icc_off), le);
    out_pos += 12;
  }
  tiff_w32(b, out_pos, next_ifd, le);
  tiff_w32(b, 4, uint32_t(new_ifd), le);
  std::memcpy(b.data() + icc_off, icc.data(), icc.size());
  return true;
}

// Ensures the written file carries a real ICC profile, then reports what is
// actually on disk (never the caller's intent).
static bool finalize_icc(ExportFormat fmt, const std::string& path, OutputColorSpace cs,
                         const std::string& icc_file_path, bool* out_embedded, std::string& err) {
  std::vector<uint8_t> b;
  if (!read_file_bytes(path, b)) {
    err = "Cannot read back exported file for ICC verification: " + path;
    return false;
  }
  bool present = file_has_icc(fmt, b);
  // ImageIO embeds P3/AdobeRGB/Rec2020 profiles in JPEG/PNG and HEIC, but elides
  // sRGB JPEG and every TIFF profile. Splice the real profile in when missing.
  if (!present && fmt != ExportFormat::HEIF_HW) {
    std::vector<uint8_t> icc;
    if (!load_target_icc(cs, icc_file_path, icc, err)) return false;
    bool ok = false;
    switch (fmt) {
      case ExportFormat::JPEG_HW: ok = inject_jpeg_icc(b, icc); break;
      case ExportFormat::PNG8:
      case ExportFormat::PNG16: ok = inject_png_icc(b, icc); break;
      case ExportFormat::TIFF8:
      case ExportFormat::TIFF16: ok = inject_tiff_icc(b, icc); break;
      case ExportFormat::HEIF_HW: break;
    }
    if (!ok) {
      err = "Failed to embed the ICC profile in the exported container";
      return false;
    }
    if (!write_file_bytes_atomic(path, b, err)) return false;
    present = file_has_icc(fmt, b);
  }
  if (out_embedded) *out_embedded = present;
  return true;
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

  // Fast native paths when pixels are already rendered in a standard target
  // color space (sRGB / DisplayP3 / AdobeRGB / Rec2020) without a custom ICC file.
  const bool standard_space = icc_file_path.empty() && color_space != OutputColorSpace::CustomICC;
  if (standard_space) {
    if (fmt == ExportFormat::PNG8 || fmt == ExportFormat::PNG16) {
      const bool ok = write_png_direct_fast(out_path, fmt == ExportFormat::PNG16,
                                            pixels, width, height, color_space,
                                            metadata, out_icc_embedded, err);
      out_ms = now_ms() - t0;
      return ok;
    }
    if (fmt == ExportFormat::JPEG_HW) {
      if (write_jpeg_turbo_fast(out_path, pixels, width, height, color_space, quality,
                                metadata, out_icc_embedded, err)) {
        out_ms = now_ms() - t0;
        return true;
      }
      if (!err.empty()) {
        out_ms = now_ms() - t0;
        return false;
      }
    }
  }

  @autoreleasepool {
    const bool is16 = (fmt == ExportFormat::PNG16 || fmt == ExportFormat::TIFF16);
    const size_t bpc = is16 ? 16 : 8;
    const size_t bpp = is16 ? 64 : 32;
    const size_t bpr = size_t(width) * (is16 ? 8 : 4);
    const size_t total = bpr * height;

    CGColorSpaceRef cs = create_cg_colorspace(color_space, icc_file_path, err);
    if (!cs) {
      out_ms = now_ms() - t0;
      return false;
    }
    CGDataProviderRef prov = CGDataProviderCreateWithData(nullptr, pixels, total, nullptr);
    CGBitmapInfo bi = is16
        ? CGBitmapInfo(uint32_t(kCGImageAlphaNoneSkipLast) | uint32_t(kCGBitmapByteOrder16Little))
        : CGBitmapInfo(uint32_t(kCGImageAlphaNoneSkipLast) | uint32_t(kCGBitmapByteOrderDefault));

    CGImageRef cgImg = CGImageCreate(
        width, height, bpc, bpp, bpr, cs, bi, prov, nullptr, false, to_cg_intent(rendering_intent));
    CGDataProviderRelease(prov);
    CGColorSpaceRelease(cs);

    if (!cgImg) {
      err = "CGImageCreate failed";
      out_ms = now_ms() - t0;
      return false;
    }

    NSString* uti = UTTypePNG.identifier;
    if (fmt == ExportFormat::HEIF_HW) uti = UTTypeHEIC.identifier;
    else if (fmt == ExportFormat::JPEG_HW) uti = UTTypeJPEG.identifier;
    else if (fmt == ExportFormat::TIFF16 || fmt == ExportFormat::TIFF8) uti = UTTypeTIFF.identifier;

    NSURL* url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:out_path.c_str()]];
    CGImageDestinationRef dest =
        CGImageDestinationCreateWithURL((__bridge CFURLRef)url, (__bridge CFStringRef)uti, 1, nullptr);
    if (!dest) {
      CGImageRelease(cgImg);
      err = "CGImageDestinationCreateWithURL failed";
      out_ms = now_ms() - t0;
      return false;
    }

    NSDictionary* props = build_export_property_dict(metadata, quality);
    CGImageDestinationAddImage(dest, cgImg, (__bridge CFDictionaryRef)props);
    BOOL ok = CGImageDestinationFinalize(dest);
    CFRelease(dest);
    CGImageRelease(cgImg);

    if (!ok) {
      err = "CGImageDestinationFinalize failed";
      out_ms = now_ms() - t0;
      return false;
    }
    const bool finalized = finalize_icc(fmt, out_path, color_space, icc_file_path, out_icc_embedded, err);
    out_ms = now_ms() - t0;
    return finalized;
  }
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
  const double t0 = now_ms();
  if (!sdr_rgba8 || (!gpu_gainmap_u8 && !hdr_linear_rec2020_f4) || width == 0 || height == 0) {
    err = "Invalid buffers for ISO 21496-1 HDR Gain Map export";
    out_ms = now_ms() - t0;
    return false;
  }

  const float max_ev = std::clamp(hdr_headroom_ev, 0.5f, 4.0f);
  const float max_lin = std::exp2(max_ev);
  const float offset_k = 0.015625f;
  const uint32_t gw = width;
  const uint32_t gh = height;
  std::vector<uint8_t> gmap_fallback;
  const uint8_t* gmap_ptr = gpu_gainmap_u8;

  // Fallback only if caller didn't supply GPU-computed gainmap (identical matched-shoulder math)
  if (!gmap_ptr) {
    gmap_fallback.assign(size_t(gw) * gh, 0);
    auto srgb_to_lin = [](float c) -> float {
      return (c <= 0.04045f) ? (c / 12.92f) : std::pow((c + 0.055f) / 1.055f, 2.4f);
    };
    const float knee = 0.85f;
    for (uint32_t y = 0; y < gh; ++y) {
      for (uint32_t x = 0; x < gw; ++x) {
        const size_t idx = (size_t(y) * width + x) * 4;
        float sr = srgb_to_lin(sdr_rgba8[idx + 0] / 255.0f);
        float sg = srgb_to_lin(sdr_rgba8[idx + 1] / 255.0f);
        float sb = srgb_to_lin(sdr_rgba8[idx + 2] / 255.0f);
        float y_sdr = std::clamp(0.2126f * sr + 0.7152f * sg + 0.0722f * sb, 0.0f, 1.0f);
        float hr = std::max(0.0f, hdr_linear_rec2020_f4[idx + 0]);
        float hg = std::max(0.0f, hdr_linear_rec2020_f4[idx + 1]);
        float hb = std::max(0.0f, hdr_linear_rec2020_f4[idx + 2]);
        float y_scene = 0.2627f * hr + 0.6780f * hg + 0.0593f * hb;
        float y_hdr = y_sdr;
        if (y_sdr > knee && y_scene > y_sdr) {
          float t = std::clamp((y_sdr - knee) / (0.93f - knee), 0.0f, 1.0f);
          float w = t * t * (3.0f - 2.0f * t);
          float ex = std::max(0.0f, y_scene - knee);
          float span = std::max(max_lin - knee, 0.05f);
          float u = ex / span;
          float hdr_raw = knee + span * (u / std::pow(1.0f + std::pow(u, 2.5f), 0.4f));
          y_hdr = y_sdr + (std::max(y_sdr, hdr_raw) - y_sdr) * w;
        }
        float ratio = (y_hdr + offset_k) / (y_sdr + offset_k);
        float log2_g = std::clamp(std::log2(std::max(1.0f, ratio)), 0.0f, max_ev);
        float norm = std::clamp(log2_g / max_ev, 0.0f, 1.0f);
        gmap_fallback[size_t(y) * gw + x] = uint8_t(norm * 255.0f + 0.5f);
      }
    }
    gmap_ptr = gmap_fallback.data();
  }

  @autoreleasepool {
    // Tag CGImage with the EXACT OutputColorSpace rendered by MetalEngine (zero P3 mistagging!)
    CGColorSpaceRef cs = create_cg_colorspace(color_space, "", err);
    if (!cs) { out_ms = now_ms() - t0; return false; }

    CGDataProviderRef prov = CGDataProviderCreateWithData(nullptr, sdr_rgba8, size_t(width) * height * 4, nullptr);
    CGBitmapInfo bi = CGBitmapInfo(uint32_t(kCGImageAlphaNoneSkipLast) | uint32_t(kCGBitmapByteOrderDefault));
    CGImageRef baseImg = CGImageCreate(width, height, 8, 32, size_t(width) * 4, cs, bi, prov, nullptr, false, kCGRenderingIntentPerceptual);
    CGDataProviderRelease(prov);
    CGColorSpaceRelease(cs);
    if (!baseImg) { err = "CGImageCreate failed for HDR base"; out_ms = now_ms() - t0; return false; }

    NSString* uti = (fmt == ExportFormat::HEIF_HW) ? UTTypeHEIC.identifier : UTTypeJPEG.identifier;
    NSURL* url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:out_path.c_str()]];
    CGImageDestinationRef dest = CGImageDestinationCreateWithURL((__bridge CFURLRef)url, (__bridge CFStringRef)uti, 1, nullptr);
    if (!dest) { CGImageRelease(baseImg); err = "CGImageDestinationCreateWithURL failed"; out_ms = now_ms() - t0; return false; }

    NSDictionary* makerApple = @{ @"33" : @(max_ev), @"48" : @(0.0f) };
    NSDictionary* imgProps = @{
      (id)kCGImageDestinationLossyCompressionQuality : @(quality),
      (id)kCGImagePropertyMakerAppleDictionary : makerApple,
    };
    CGImageDestinationAddImage(dest, baseImg, (__bridge CFDictionaryRef)imgProps);

    CGMutableImageMetadataRef auxMeta = CGImageMetadataCreateMutable();
    if (auxMeta) {
      // Apple HDRGainMap namespace (macOS Preview / Photos / Safari / iOS XDR)
      CGImageMetadataRegisterNamespaceForPrefix(
          auxMeta, CFSTR("http://ns.apple.com/HDRGainMap/1.0/"), CFSTR("HDRGainMap"), nullptr);
      CGImageMetadataSetValueWithPath(
          auxMeta, nullptr, CFSTR("HDRGainMap:HDRGainMapVersion"), (__bridge CFTypeRef)@(131072));
      CGImageMetadataSetValueWithPath(
          auxMeta, nullptr, CFSTR("HDRGainMap:HDRGainMapHeadroom"), (__bridge CFTypeRef)@(double(max_lin)));

      // Full ISO 21496-1 / Adobe Gain Map XMP metadata (hdrgm:*)
      CGImageMetadataRegisterNamespaceForPrefix(
          auxMeta, CFSTR("http://ns.adobe.com/hdr-gain-map/1.0/"), CFSTR("hdrgm"), nullptr);
      CGImageMetadataSetValueWithPath(auxMeta, nullptr, CFSTR("hdrgm:Version"), CFSTR("1.0"));
      CGImageMetadataSetValueWithPath(auxMeta, nullptr, CFSTR("hdrgm:GainMapMin"), (__bridge CFTypeRef)@(0.0));
      CGImageMetadataSetValueWithPath(auxMeta, nullptr, CFSTR("hdrgm:GainMapMax"), (__bridge CFTypeRef)@(double(max_ev)));
      CGImageMetadataSetValueWithPath(auxMeta, nullptr, CFSTR("hdrgm:Gamma"), (__bridge CFTypeRef)@(1.0));
      CGImageMetadataSetValueWithPath(auxMeta, nullptr, CFSTR("hdrgm:OffsetSDR"), (__bridge CFTypeRef)@(double(offset_k)));
      CGImageMetadataSetValueWithPath(auxMeta, nullptr, CFSTR("hdrgm:OffsetHDR"), (__bridge CFTypeRef)@(double(offset_k)));
      CGImageMetadataSetValueWithPath(auxMeta, nullptr, CFSTR("hdrgm:HDRCapacityMin"), (__bridge CFTypeRef)@(0.0));
      CGImageMetadataSetValueWithPath(auxMeta, nullptr, CFSTR("hdrgm:HDRCapacityMax"), (__bridge CFTypeRef)@(double(max_ev)));
      CGImageMetadataSetValueWithPath(auxMeta, nullptr, CFSTR("hdrgm:BaseRenditionIsHDR"), CFSTR("False"));
    }
    NSData* gdata = [NSData dataWithBytesNoCopy:const_cast<uint8_t*>(gmap_ptr)
                                         length:size_t(gw) * gh
                                   freeWhenDone:NO];
    NSDictionary* auxDesc = @{
      (id)kCGImagePropertyWidth : @(gw),
      (id)kCGImagePropertyHeight : @(gh),
      (id)kCGImagePropertyBytesPerRow : @(gw),
      (id)kCGImagePropertyPixelFormat : @(kCVPixelFormatType_OneComponent8),
    };
    NSMutableDictionary* auxInfo = [NSMutableDictionary dictionaryWithDictionary:@{
      (id)kCGImageAuxiliaryDataInfoData : gdata,
      (id)kCGImageAuxiliaryDataInfoDataDescription : auxDesc,
    }];
    if (auxMeta) {
      auxInfo[(id)kCGImageAuxiliaryDataInfoMetadata] = (__bridge id)auxMeta;
    }
    CGImageDestinationAddAuxiliaryDataInfo(
        dest, kCGImageAuxiliaryDataTypeHDRGainMap, (__bridge CFDictionaryRef)auxInfo);
    if (auxMeta) CFRelease(auxMeta);

    BOOL ok = CGImageDestinationFinalize(dest);
    CFRelease(dest);
    CGImageRelease(baseImg);
    out_ms = now_ms() - t0;
    if (!ok) { err = "CGImageDestinationFinalize failed for HDR Gain Map"; return false; }
    return true;
  }
}

bool export_hdr_pq10_media_engine(const std::string& out_path,
                                  const uint16_t* pq_rgba16,
                                  uint32_t width,
                                  uint32_t height,
                                  float quality,
                                  double& out_ms,
                                  std::string& err) {
  const double t0 = now_ms();
  if (!pq_rgba16 || width == 0 || height == 0) {
    err = "Invalid PQ buffer";
    out_ms = now_ms() - t0;
    return false;
  }
  @autoreleasepool {
    CGColorSpaceRef cs = CGColorSpaceCreateWithName(kCGColorSpaceITUR_2100_PQ);
    if (!cs) cs = CGColorSpaceCreateWithName(kCGColorSpaceITUR_2020);
    CGDataProviderRef prov = CGDataProviderCreateWithData(nullptr, pq_rgba16, size_t(width) * height * 8, nullptr);
    CGBitmapInfo bi = CGBitmapInfo(uint32_t(kCGImageAlphaNoneSkipLast) | uint32_t(kCGBitmapByteOrder16Little));
    CGImageRef img = CGImageCreate(width, height, 16, 64, size_t(width) * 8, cs, bi, prov, nullptr, false, kCGRenderingIntentPerceptual);
    CGDataProviderRelease(prov);
    CGColorSpaceRelease(cs);
    if (!img) { err = "CGImageCreate(PQ16) failed"; out_ms = now_ms() - t0; return false; }

    NSURL* url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:out_path.c_str()]];
    CGImageDestinationRef dest = CGImageDestinationCreateWithURL((__bridge CFURLRef)url, (__bridge CFStringRef)UTTypeHEIC.identifier, 1, nullptr);
    if (!dest) { CGImageRelease(img); err = "CGImageDestinationCreateWithURL(HEIC PQ) failed"; out_ms = now_ms() - t0; return false; }
    NSDictionary* props = @{ (id)kCGImageDestinationLossyCompressionQuality : @(quality) };
    CGImageDestinationAddImage(dest, img, (__bridge CFDictionaryRef)props);
    BOOL ok = CGImageDestinationFinalize(dest);
    CFRelease(dest);
    CGImageRelease(img);
    out_ms = now_ms() - t0;
    if (!ok) { err = "Failed to finalize 10-bit PQ HEIC"; return false; }
    return true;
  }
}

}  // namespace bt
