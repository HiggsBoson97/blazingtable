// Fast Apple Silicon CIEDE2000 + PSNR pixel-parity checker for 8-bit/16-bit PNGs.
// Gate invariant: mean Delta-E2000 <= 0.1, p99 <= 0.5, PSNR >= 60 dB.

#include <png.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>
#include <dispatch/dispatch.h>

namespace {

struct Image {
  uint32_t w = 0, h = 0;
  std::vector<float> rgb;  // interleaved [0, 1] sRGB
};

static bool load_png(const std::string& path, Image& out) {
  FILE* fp = std::fopen(path.c_str(), "rb");
  if (!fp) {
    std::fprintf(stderr, "cannot open %s\n", path.c_str());
    return false;
  }
  png_structp png = png_create_read_struct(PNG_LIBPNG_VER_STRING, nullptr, nullptr, nullptr);
  png_infop info = png_create_info_struct(png);
  if (!png || !info || setjmp(png_jmpbuf(png))) {
    if (png) png_destroy_read_struct(&png, &info, nullptr);
    std::fclose(fp);
    return false;
  }
  png_init_io(png, fp);
  png_read_info(png, info);

  out.w = png_get_image_width(png, info);
  out.h = png_get_image_height(png, info);
  const int bit_depth = png_get_bit_depth(png, info);
  const int color_type = png_get_color_type(png, info);

  if (color_type == PNG_COLOR_TYPE_PALETTE) png_set_palette_to_rgb(png);
  if (color_type == PNG_COLOR_TYPE_GRAY && bit_depth < 8) png_set_expand_gray_1_2_4_to_8(png);
  if (color_type == PNG_COLOR_TYPE_GRAY || color_type == PNG_COLOR_TYPE_GRAY_ALPHA)
    png_set_gray_to_rgb(png);
  if (color_type & PNG_COLOR_MASK_ALPHA) png_set_strip_alpha(png);
  if (bit_depth == 16) png_set_swap(png);  // PNG is big-endian -> little-endian uint16
  png_read_update_info(png, info);

  const size_t rowbytes = png_get_rowbytes(png, info);
  std::vector<uint8_t> buf(rowbytes * out.h);
  std::vector<png_bytep> rows(out.h);
  for (uint32_t y = 0; y < out.h; ++y) rows[y] = buf.data() + y * rowbytes;
  png_read_image(png, rows.data());
  png_destroy_read_struct(&png, &info, nullptr);
  std::fclose(fp);

  out.rgb.resize(size_t(out.w) * out.h * 3);
  if (bit_depth == 16) {
    const uint16_t* src = reinterpret_cast<const uint16_t*>(buf.data());
    constexpr float inv = 1.0f / 65535.0f;
    for (size_t i = 0; i < out.rgb.size(); ++i) out.rgb[i] = float(src[i]) * inv;
  } else {
    constexpr float inv = 1.0f / 255.0f;
    for (size_t i = 0; i < out.rgb.size(); ++i) out.rgb[i] = float(buf[i]) * inv;
  }
  return true;
}

static inline float srgb_to_linear(float c) {
  return (c <= 0.04045f) ? (c / 12.92f) : std::pow((c + 0.055f) / 1.055f, 2.4f);
}

static inline void srgb_to_lab(float r, float g, float b, float& L, float& a, float& bb) {
  float rl = srgb_to_linear(r);
  float gl = srgb_to_linear(g);
  float bl = srgb_to_linear(b);
  // sRGB D65 -> XYZ (normalized to D65 white Xn=0.95047, Yn=1.0, Zn=1.08883)
  float x = (0.4124564f * rl + 0.3575761f * gl + 0.1804375f * bl) / 0.95047f;
  float y = (0.2126729f * rl + 0.7151522f * gl + 0.0721750f * bl);
  float z = (0.0193339f * rl + 0.1191920f * gl + 0.9503041f * bl) / 1.08883f;
  auto f = [](float t) -> float {
    return (t > 0.00885645168f) ? std::cbrt(t) : (7.787037037f * t + 16.0f / 116.0f);
  };
  float fx = f(x), fy = f(y), fz = f(z);
  L = 116.0f * fy - 16.0f;
  a = 500.0f * (fx - fy);
  bb = 200.0f * (fy - fz);
}

static inline float ciede2000(float L1, float a1, float b1, float L2, float a2, float b2) {
  constexpr double kRad = 3.14159265358979323846 / 180.0;
  constexpr double kDeg = 180.0 / 3.14159265358979323846;
  const double C1 = std::hypot(double(a1), double(b1));
  const double C2 = std::hypot(double(a2), double(b2));
  const double Cbar = 0.5 * (C1 + C2);
  const double Cbar7 = std::pow(Cbar, 7.0);
  const double G = 0.5 * (1.0 - std::sqrt(Cbar7 / (Cbar7 + 6103515625.0)));
  const double a1p = (1.0 + G) * a1;
  const double a2p = (1.0 + G) * a2;
  const double C1p = std::hypot(a1p, double(b1));
  const double C2p = std::hypot(a2p, double(b2));

  auto hp = [](double b, double ap) -> double {
    if (ap == 0.0 && b == 0.0) return 0.0;
    double h = std::atan2(b, ap) * kDeg;
    return (h < 0.0) ? (h + 360.0) : h;
  };
  const double h1p = hp(b1, a1p);
  const double h2p = hp(b2, a2p);

  const double dLp = double(L2) - double(L1);
  const double dCp = C2p - C1p;
  double dhp = 0.0;
  if (C1p * C2p != 0.0) {
    double dh = h2p - h1p;
    if (dh > 180.0) dh -= 360.0;
    else if (dh < -180.0) dh += 360.0;
    dhp = dh;
  }
  const double dHp = 2.0 * std::sqrt(C1p * C2p) * std::sin(0.5 * dhp * kRad);

  const double Lbarp = 0.5 * (L1 + L2);
  const double Cbarp = 0.5 * (C1p + C2p);
  double hbarp = h1p + h2p;
  if (C1p * C2p != 0.0) {
    if (std::fabs(h1p - h2p) > 180.0) {
      hbarp = (h1p + h2p < 360.0) ? (h1p + h2p + 360.0) * 0.5 : (h1p + h2p - 360.0) * 0.5;
    } else {
      hbarp *= 0.5;
    }
  }
  const double T = 1.0 - 0.17 * std::cos((hbarp - 30.0) * kRad) +
                   0.24 * std::cos((2.0 * hbarp) * kRad) +
                   0.32 * std::cos((3.0 * hbarp + 6.0) * kRad) -
                   0.20 * std::cos((4.0 * hbarp - 63.0) * kRad);
  const double dtheta = 30.0 * std::exp(-std::pow((hbarp - 275.0) / 25.0, 2.0));
  const double Cbarp7 = std::pow(Cbarp, 7.0);
  const double RC = 2.0 * std::sqrt(Cbarp7 / (Cbarp7 + 6103515625.0));
  const double L50 = Lbarp - 50.0;
  const double SL = 1.0 + (0.015 * L50 * L50) / std::sqrt(20.0 + L50 * L50);
  const double SC = 1.0 + 0.045 * Cbarp;
  const double SH = 1.0 + 0.015 * Cbarp * T;
  const double RT = -std::sin(2.0 * dtheta * kRad) * RC;
  const double tL = dLp / SL;
  const double tC = dCp / SC;
  const double tH = dHp / SH;
  return float(std::sqrt(std::max(0.0, tL * tL + tC * tC + tH * tH + RT * tC * tH)));
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 3) {
    std::fprintf(stderr, "usage: %s <ref.png> <test.png>\n", argv[0]);
    return 1;
  }
  Image ref, tst;
  if (!load_png(argv[1], ref) || !load_png(argv[2], tst)) return 2;
  if (ref.w != tst.w || ref.h != tst.h) {
    std::fprintf(stderr, "dimension mismatch: %ux%u vs %ux%u\n", ref.w, ref.h, tst.w, tst.h);
    return 3;
  }

  const size_t n = size_t(ref.w) * ref.h;
  std::vector<float> de(n);
  std::vector<double> row_sq(ref.h, 0.0);
  std::vector<float> row_max_diff(ref.h, 0.0f);

  const float* p1 = ref.rgb.data();
  const float* p2 = tst.rgb.data();
  float* de_ptr = de.data();
  double* rsq = row_sq.data();
  float* rmax = row_max_diff.data();
  const uint32_t w = ref.w;

  dispatch_apply(ref.h, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t y) {
    double sq = 0.0;
    float md = 0.0f;
    for (uint32_t x = 0; x < w; ++x) {
      const size_t idx = y * w + x;
      const float r1 = p1[idx * 3 + 0], g1 = p1[idx * 3 + 1], b1 = p1[idx * 3 + 2];
      const float r2 = p2[idx * 3 + 0], g2 = p2[idx * 3 + 1], b2 = p2[idx * 3 + 2];
      const float dr = r1 - r2, dg = g1 - g2, db = b1 - b2;
      sq += double(dr) * dr + double(dg) * dg + double(db) * db;
      md = std::max(md, std::max(std::fabs(dr), std::max(std::fabs(dg), std::fabs(db))));
      if (dr == 0.0f && dg == 0.0f && db == 0.0f) {
        de_ptr[idx] = 0.0f;
      } else {
        float L1, a1, bb1, L2, a2, bb2;
        srgb_to_lab(r1, g1, b1, L1, a1, bb1);
        srgb_to_lab(r2, g2, b2, L2, a2, bb2);
        de_ptr[idx] = ciede2000(L1, a1, bb1, L2, a2, bb2);
      }
    }
    rsq[y] = sq;
    rmax[y] = md;
  });

  double mse_sum = 0.0;
  float max_diff = 0.0f;
  for (uint32_t y = 0; y < ref.h; ++y) {
    mse_sum += row_sq[y];
    max_diff = std::max(max_diff, row_max_diff[y]);
  }
  const double mse = mse_sum / (double(n) * 3.0);
  const double psnr = (mse > 0.0) ? (10.0 * std::log10(1.0 / mse)) : 120.0;

  double de_sum = 0.0;
  for (float v : de) de_sum += v;
  const double mean_de = de_sum / double(n);
  std::sort(de.begin(), de.end());
  const float p95 = de[size_t(double(n - 1) * 0.95)];
  const float p99 = de[size_t(double(n - 1) * 0.99)];
  const float max_de = de.back();
  const bool pass = (mean_de <= 0.1 && p99 <= 0.5 && psnr >= 60.0);

  std::printf(
      "{\"width\":%u,\"height\":%u,\"mean_de2000\":%.6f,\"p95_de2000\":%.6f,"
      "\"p99_de2000\":%.6f,\"max_de2000\":%.6f,\"psnr_db\":%.3f,"
      "\"max_channel_diff\":%.6f,\"pass\":%s}\n",
      ref.w, ref.h, mean_de, p95, p99, max_de, psnr, max_diff, pass ? "true" : "false");
  return 0;
}
