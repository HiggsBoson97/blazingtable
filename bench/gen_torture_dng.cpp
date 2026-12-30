// Synthesizes spec-compliant 14-bit RGGB Bayer DNG RAW test files (24 MP / 60 MP)
// for reproducible Apple M4 benchmarking and exact CIEDE2000 pixel-parity testing.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

namespace {

struct TiffEntry {
  uint16_t tag;
  uint16_t type;   // 1=BYTE, 2=ASCII, 3=SHORT, 4=LONG, 5=RATIONAL, 10=SRATIONAL
  uint32_t count;
  std::vector<uint8_t> data;
};

static inline void append_u16(std::vector<uint8_t>& b, uint16_t v) {
  b.push_back(uint8_t(v & 0xFF));
  b.push_back(uint8_t((v >> 8) & 0xFF));
}
static inline void append_u32(std::vector<uint8_t>& b, uint32_t v) {
  b.push_back(uint8_t(v & 0xFF));
  b.push_back(uint8_t((v >> 8) & 0xFF));
  b.push_back(uint8_t((v >> 16) & 0xFF));
  b.push_back(uint8_t((v >> 24) & 0xFF));
}
static inline void append_i32(std::vector<uint8_t>& b, int32_t v) {
  append_u32(b, static_cast<uint32_t>(v));
}

static TiffEntry make_u16(uint16_t tag, std::initializer_list<uint16_t> vals) {
  TiffEntry e{tag, 3, uint32_t(vals.size()), {}};
  for (uint16_t v : vals) append_u16(e.data, v);
  return e;
}
static TiffEntry make_u32(uint16_t tag, std::initializer_list<uint32_t> vals) {
  TiffEntry e{tag, 4, uint32_t(vals.size()), {}};
  for (uint32_t v : vals) append_u32(e.data, v);
  return e;
}
static TiffEntry make_bytes(uint16_t tag, std::initializer_list<uint8_t> vals) {
  TiffEntry e{tag, 1, uint32_t(vals.size()), {vals.begin(), vals.end()}};
  return e;
}
static TiffEntry make_ascii(uint16_t tag, const std::string& s) {
  TiffEntry e{tag, 2, uint32_t(s.size() + 1), {}};
  e.data.assign(s.begin(), s.end());
  e.data.push_back(0);
  return e;
}
static TiffEntry make_rational(uint16_t tag, std::initializer_list<std::pair<uint32_t, uint32_t>> vals) {
  TiffEntry e{tag, 5, uint32_t(vals.size()), {}};
  for (auto [n, d] : vals) {
    append_u32(e.data, n);
    append_u32(e.data, d);
  }
  return e;
}
static TiffEntry make_srational(uint16_t tag, std::initializer_list<std::pair<int32_t, int32_t>> vals) {
  TiffEntry e{tag, 10, uint32_t(vals.size()), {}};
  for (auto [n, d] : vals) {
    append_i32(e.data, n);
    append_i32(e.data, d);
  }
  return e;
}

// Fast deterministic PRNG per pixel (SplitMix32) for repeatable sensor noise.
static inline float hash_norm(uint32_t x) {
  x += 0x9e3779b9u;
  x = (x ^ (x >> 16)) * 0x85ebca6bu;
  x = (x ^ (x >> 13)) * 0xc2b2ae35u;
  x = x ^ (x >> 16);
  return float(x & 0x00FFFFFFu) / 16777216.0f;
}

// 24 classic Macbeth ColorChecker linear sRGB reflectance approximations.
static constexpr float kMacbeth[24][3] = {
    {0.171f, 0.082f, 0.056f}, {0.562f, 0.305f, 0.223f}, {0.114f, 0.195f, 0.337f},
    {0.095f, 0.145f, 0.055f}, {0.223f, 0.219f, 0.440f}, {0.132f, 0.503f, 0.405f},
    {0.687f, 0.195f, 0.028f}, {0.068f, 0.105f, 0.391f}, {0.539f, 0.088f, 0.120f},
    {0.109f, 0.044f, 0.141f}, {0.347f, 0.503f, 0.051f}, {0.752f, 0.366f, 0.030f},
    {0.033f, 0.051f, 0.287f}, {0.065f, 0.305f, 0.068f}, {0.429f, 0.037f, 0.041f},
    {0.831f, 0.562f, 0.025f}, {0.491f, 0.088f, 0.296f}, {0.020f, 0.242f, 0.382f},
    {0.896f, 0.896f, 0.880f}, {0.591f, 0.591f, 0.591f}, {0.366f, 0.366f, 0.366f},
    {0.191f, 0.191f, 0.191f}, {0.088f, 0.088f, 0.088f}, {0.031f, 0.031f, 0.031f},
};

static inline void scene_rgb(float u, float v, float& r, float& g, float& b) {
  // Background: HDR twilight sky (top) + dark textured foreground (bottom)
  if (v < 0.45f) {
    float t = v / 0.45f;
    r = 0.04f + 0.55f * t * t;
    g = 0.09f + 0.32f * t;
    b = 0.26f + 0.45f * (1.0f - t);
    // Bright clipped sun disc for highlight reconstruction + ToneEQ + AgX
    float dx = u - 0.78f, dy = v - 0.18f;
    float d2 = dx * dx + dy * dy;
    if (d2 < 0.0045f) {
      float s = std::exp(-d2 / 0.0012f) * 3.8f;
      r += s;
      g += s * 0.92f;
      b += s * 0.75f;
    }
  } else {
    float t = (v - 0.45f) / 0.55f;
    float hill = 0.015f + 0.06f * (1.0f - t) + 0.02f * std::sin(u * 40.0f) * std::cos(v * 35.0f);
    r = hill * 0.9f;
    g = hill * 1.15f;
    b = hill * 0.75f;
  }

  // Siemens star + concentric high-frequency rings (left mid) for demosaic & sharpening
  {
    float cx = 0.24f, cy = 0.52f;
    float dx = (u - cx) * 1.5f, dy = (v - cy);
    float rad = std::sqrt(dx * dx + dy * dy);
    if (rad < 0.22f) {
      float ang = std::atan2(dy, dx);
      float spokes = 0.5f + 0.5f * std::sin(ang * 36.0f);
      float rings = 0.5f + 0.5f * std::sin(rad * 420.0f);
      float val = (rad < 0.13f) ? spokes : rings;
      float lum = 0.02f + 0.85f * val;
      r = lum;
      g = lum * 0.98f;
      b = lum * 0.95f;
    }
  }

  // 24-patch Macbeth ColorChecker (right lower) for Delta-E2000 verification
  {
    float x0 = 0.50f, y0 = 0.50f, w = 0.42f, h = 0.36f;
    if (u >= x0 && u < x0 + w && v >= y0 && v < y0 + h) {
      float lx = (u - x0) / w * 6.0f;
      float ly = (v - y0) / h * 4.0f;
      int col = std::min(5, int(lx));
      int row = std::min(3, int(ly));
      float fx = lx - col, fy = ly - row;
      if (fx < 0.08f || fx > 0.92f || fy < 0.08f || fy > 0.92f) {
        r = g = b = 0.015f;
      } else {
        int idx = row * 6 + col;
        r = kMacbeth[idx][0];
        g = kMacbeth[idx][1];
        b = kMacbeth[idx][2];
      }
    }
  }
}

static bool write_dng(const std::string& path, uint32_t width, uint32_t height, bool xtrans,
                       uint32_t iso = 3200u, uint32_t crop_l = 0u, uint32_t crop_t = 0u) {
  std::vector<uint16_t> raw(size_t(width) * height);

  // Camera multipliers matching AsShotNeutral = [0.50, 1.00, 0.625]
  // Raw camera channel = linear_scene * neutral_scale (so WB divides back to 1.0)
  constexpr float kNeutralR = 0.50f;
  constexpr float kNeutralG = 1.00f;
  constexpr float kNeutralB = 0.625f;
  constexpr float kBlack = 512.0f;
  constexpr float kWhite = 16383.0f;
  constexpr float kRange = kWhite - kBlack;

  uint16_t* raw_ptr = raw.data();
  auto fill_row = [&](size_t y) {
    const float v = (float(y) + 0.5f) / float(height);
    const bool odd_y = (y & 1u) != 0;
    uint16_t* row = raw_ptr + y * width;
    for (uint32_t x = 0; x < width; ++x) {
      const float u = (float(x) + 0.5f) / float(width);
      float r, g, b;
      scene_rgb(u, v, r, g, b);

      // RGGB Bayer CFA selection
      float sig = 0.0f;
      if (xtrans) {
        static constexpr uint8_t xt[6][6] = {
            {1, 0, 1, 1, 2, 1},
            {2, 1, 2, 0, 1, 0},
            {1, 0, 1, 1, 2, 1},
            {1, 2, 1, 1, 0, 1},
            {0, 1, 0, 2, 1, 2},
            {1, 2, 1, 1, 0, 1},
        };
        const uint8_t ch = xt[y % 6][x % 6];
        sig = (ch == 0) ? r * kNeutralR : ((ch == 2) ? b * kNeutralB : g * kNeutralG);
      } else {
        const bool odd_x = (x & 1u) != 0;
        if (!odd_y && !odd_x) sig = r * kNeutralR;
        else if (odd_y && odd_x) sig = b * kNeutralB;
        else sig = g * kNeutralG;
      }

      // Realistic ISO 3200 shot + read noise (Box-Muller approx via sum of 2 uniforms)
      uint32_t seed = uint32_t(y * width + x) * 1664525u + 1013904223u;
      float n = (hash_norm(seed) + hash_norm(seed ^ 0x5bd1e995u) - 1.0f);
      float sigma = 0.0045f + 0.018f * std::sqrt(std::max(0.0f, sig));
      float dn = kBlack + (sig + n * sigma) * kRange;
      dn = std::clamp(dn, 0.0f, kWhite);
      row[x] = uint16_t(dn + 0.5f);
    }
  };
  const unsigned hw = std::thread::hardware_concurrency();
  const size_t nthreads = std::max<size_t>(1, std::min<size_t>(hw ? hw : 1, std::min<size_t>(16, height)));
  std::vector<std::thread> workers;
  workers.reserve(nthreads);
  for (size_t t = 0; t < nthreads; ++t) {
    const size_t y0 = (size_t(height) * t) / nthreads;
    const size_t y1 = (size_t(height) * (t + 1)) / nthreads;
    workers.emplace_back([&, y0, y1]() {
      for (size_t y = y0; y < y1; ++y) fill_row(y);
    });
  }
  for (auto& w : workers) w.join();

  // Build DNG 1.4 IFD0 (tags MUST be strictly ascending)
  const uint32_t pixel_bytes = width * height * 2;
  std::vector<TiffEntry> entries;
  entries.push_back(make_u32(254, {0}));                                    // NewSubfileType: full-res
  entries.push_back(make_u32(256, {width}));                                // ImageWidth
  entries.push_back(make_u32(257, {height}));                               // ImageLength
  entries.push_back(make_u16(258, {16}));                                   // BitsPerSample
  entries.push_back(make_u16(259, {1}));                                    // Compression = Uncompressed
  entries.push_back(make_u16(262, {32803}));                                // Photometric = CFA
  entries.push_back(make_ascii(271, "AppleM4Bench"));                       // Make
  entries.push_back(make_ascii(272, "TortureSensor"));                      // Model
  entries.push_back(make_u32(273, {0}));                                    // StripOffsets (patched below)
  entries.push_back(make_u16(274, {1}));                                    // Orientation = Normal
  entries.push_back(make_u16(277, {1}));                                    // SamplesPerPixel
  entries.push_back(make_u32(278, {height}));                               // RowsPerStrip
  entries.push_back(make_u32(279, {pixel_bytes}));                          // StripByteCounts
  entries.push_back(make_u16(284, {1}));                                    // PlanarConfiguration = Chunky
  entries.push_back(make_ascii(305, "blazingtable bench generator"));       // Software
  if (xtrans) {
    entries.push_back(make_u16(33421, {6, 6}));                             // CFARepeatPatternDim
    entries.push_back(make_bytes(33422, {
        1, 0, 1, 1, 2, 1,
        2, 1, 2, 0, 1, 0,
        1, 0, 1, 1, 2, 1,
        1, 2, 1, 1, 0, 1,
        0, 1, 0, 2, 1, 2,
        1, 2, 1, 1, 0, 1,
    }));                                                                     // CFAPattern = X-Trans
  } else {
    entries.push_back(make_u16(33421, {2, 2}));                             // CFARepeatPatternDim
    entries.push_back(make_bytes(33422, {0, 1, 1, 2}));                     // CFAPattern = RGGB
  }
  // ISOSpeedRatings (EXIF-coded tag in IFD0 so the loader's ISO probe sees it).
  // The generator synthesizes realistic ISO 3200 shot noise plus read noise, so
  // the metadata must tell the ISO-adaptive AI denoisers the same thing.
  entries.push_back(make_u16(34855, {uint16_t(std::min<uint32_t>(iso, 65535u))}));
  entries.push_back(make_bytes(50706, {1, 4, 0, 0}));                       // DNGVersion 1.4.0.0
  entries.push_back(make_bytes(50707, {1, 1, 0, 0}));                       // DNGBackwardVersion 1.1.0.0
  entries.push_back(make_ascii(50708, "AppleM4Bench TortureSensor"));       // UniqueCameraModel
  entries.push_back(make_u16(50713, {2, 2}));                               // BlackLevelRepeatDim
  entries.push_back(make_u32(50714, {512, 512, 512, 512}));                 // BlackLevel
  entries.push_back(make_u32(50717, {16383}));                              // WhiteLevel
  entries.push_back(make_rational(50718, {{1, 1}, {1, 1}}));                // DefaultScale
  entries.push_back(make_rational(50719, {{crop_l, 1}, {crop_t, 1}}));      // DefaultCropOrigin
  entries.push_back(make_rational(50720, {{width - crop_l, 1}, {height - crop_t, 1}}));  // CropSize
  // ActiveArea (Top, Left, Bottom, Right) — the only DNG tag LibRaw honours to
  // derive `left_margin` / `top_margin`. An ODD margin shifts the CFA phase, so
  // this is the generator-level fixture for the black-lane / crop-parity tests.
  entries.push_back(make_u32(50829, {crop_t, crop_l, height, width}));
  // ColorMatrix1: DNG 1.4 spec XYZ(D65) -> camera raw = diag(AsShotNeutral) * XYZ_D65_to_sRGB
  entries.push_back(make_srational(50721, {
      {16203, 10000}, {-7686, 10000}, {-2493, 10000},
      {-9689, 10000}, {18758, 10000}, {415, 10000},
      {348, 10000},   {-1275, 10000}, {6606, 10000},
  }));
  entries.push_back(make_rational(50728, {{500, 1000}, {1000, 1000}, {625, 1000}}));  // AsShotNeutral
  entries.push_back(make_srational(50730, {{0, 1}}));                       // BaselineExposure
  entries.push_back(make_u16(50778, {21}));                                 // CalibrationIlluminant1 = D65

  std::sort(entries.begin(), entries.end(),
            [](const TiffEntry& a, const TiffEntry& b) { return a.tag < b.tag; });

  // Layout: [8B TIFF header] [IFD0: 2B count + N*12B + 4B next] [external tag values] [4KB-aligned RAW strip]
  const uint32_t ifd_offset = 8;
  const uint32_t ifd_size = 2 + uint32_t(entries.size()) * 12 + 4;
  uint32_t ext_cursor = ifd_offset + ifd_size;

  std::vector<uint32_t> value_offsets(entries.size(), 0);
  for (size_t i = 0; i < entries.size(); ++i) {
    if (entries[i].data.size() > 4) {
      ext_cursor = (ext_cursor + 3u) & ~3u;
      value_offsets[i] = ext_cursor;
      ext_cursor += uint32_t(entries[i].data.size());
    }
  }
  const uint32_t strip_offset = (ext_cursor + 4095u) & ~4095u;

  // Patch StripOffsets (tag 273)
  for (auto& e : entries) {
    if (e.tag == 273) {
      e.data.clear();
      append_u32(e.data, strip_offset);
    }
  }

  std::vector<uint8_t> header(strip_offset, 0);
  // TIFF header
  header[0] = 'I';
  header[1] = 'I';
  header[2] = 42;
  header[3] = 0;
  std::memcpy(&header[4], &ifd_offset, 4);

  size_t pos = ifd_offset;
  uint16_t count = uint16_t(entries.size());
  std::memcpy(&header[pos], &count, 2);
  pos += 2;

  for (size_t i = 0; i < entries.size(); ++i) {
    const auto& e = entries[i];
    std::memcpy(&header[pos], &e.tag, 2);
    std::memcpy(&header[pos + 2], &e.type, 2);
    std::memcpy(&header[pos + 4], &e.count, 4);
    if (e.data.size() <= 4) {
      std::memcpy(&header[pos + 8], e.data.data(), e.data.size());
    } else {
      uint32_t off = value_offsets[i];
      std::memcpy(&header[pos + 8], &off, 4);
      std::memcpy(&header[off], e.data.data(), e.data.size());
    }
    pos += 12;
  }

  FILE* fp = std::fopen(path.c_str(), "wb");
  if (!fp) {
    std::perror("fopen");
    return false;
  }
  bool ok = std::fwrite(header.data(), 1, header.size(), fp) == header.size() &&
            std::fwrite(raw.data(), 1, pixel_bytes, fp) == pixel_bytes;
  std::fclose(fp);
  return ok;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 4) {
    std::fprintf(stderr,
                 "usage: %s <out.dng> <width> <height> [xtrans] [iso=<n>] [crop=<l>,<t>]\n",
                 argv[0]);
    return 1;
  }
  const std::string out = argv[1];
  bool xtrans = false;
  uint32_t iso = 3200u;
  uint32_t crop_l = 0u, crop_t = 0u;
  for (int i = 4; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "xtrans") xtrans = true;
    else if (a.rfind("iso=", 0) == 0) iso = uint32_t(std::strtoul(a.c_str() + 4, nullptr, 10));
    else if (a.rfind("crop=", 0) == 0) {
      const char* v = a.c_str() + 5;
      char* end = nullptr;
      crop_l = uint32_t(std::strtoul(v, &end, 10));
      if (end && *end == ',') crop_t = uint32_t(std::strtoul(end + 1, nullptr, 10));
      crop_l = std::min(crop_l, 4u);
      crop_t = std::min(crop_t, 4u);
    }
  }
  uint32_t w = uint32_t(std::strtoul(argv[2], nullptr, 10)) & ~1u;
  uint32_t h = uint32_t(std::strtoul(argv[3], nullptr, 10)) & ~1u;
  if (xtrans) { w -= w % 6u; h -= h % 6u; }
  if (!write_dng(out, w, h, xtrans, iso, crop_l, crop_t)) return 2;
  std::printf("wrote %s (%ux%u, %.1f MP, %.1f MB, ISO %u, crop %u,%u)\n", out.c_str(), w, h,
              (double(w) * h) / 1e6, (double(w) * h * 2.0) / (1024.0 * 1024.0), iso,
              crop_l, crop_t);
  return 0;
}
