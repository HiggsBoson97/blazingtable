// =============================================================================
// Blazingtable P18 Track A — Cross-Photo Sensor Dust Radar (strictly read-only)
//
// Dust on the sensor attenuates the same sensor pixels in every frame while the
// scene content moves. The radar decodes each frame read-only, builds a
// sensor-plane luminance grid, computes the normalised local attenuation
// residual (I - local_bg) / max(local_bg, eps) with saturated highlights,
// near-black shadows and busy high-gradient edges masked out, aggregates the
// robust median residual across >= min_frames compatible frames, thresholds
// connected dark blobs and emits sensor-space retouch heal spots with a clean
// nearby source point. Nothing is ever written next to a source RAW.
// =============================================================================

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "core/dust_radar.h"

#include "core/btgrade_codec.h"
#include "core/module_catalog.h"
#include "core/raw_loader.h"
#include "core/time_util.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <string>
#include <vector>

namespace bt {
namespace {

// CFA colour at active-frame coordinates (same table as the RCD demosaic).
inline uint32_t cfa_col(uint32_t x, uint32_t y, uint32_t pat) {
  static const uint8_t lut[4][4] = {
      {0, 1, 1, 2}, {2, 1, 1, 0}, {1, 0, 2, 1}, {1, 2, 0, 1}};
  return lut[pat & 3u][((y & 1u) << 1) | (x & 1u)];
}

// Separable box blur with clamped edges (O(N), deterministic).
void box_blur(const std::vector<float>& in, int w, int h, int radius,
              std::vector<float>& out, std::vector<float>& scratch) {
  if (radius < 1) { out = in; return; }
  out.resize(size_t(w) * h);
  scratch.resize(size_t(w) * h);
  // horizontal pass
  for (int y = 0; y < h; ++y) {
    const float* row = in.data() + size_t(y) * w;
    float* dst = scratch.data() + size_t(y) * w;
    const int x0 = -radius, x1 = radius;
    float sum = 0.0f;
    int cnt = 0;
    for (int x = x0; x <= x1; ++x) {
      const int cx = std::clamp(x, 0, w - 1);
      sum += row[cx];
      ++cnt;
    }
    for (int x = 0; x < w; ++x) {
      dst[x] = sum / float(cnt);
      const int add = std::clamp(x + radius + 1, 0, w - 1);
      const int sub = std::clamp(x - radius, 0, w - 1);
      sum += row[add] - row[sub];
    }
  }
  // vertical pass
  for (int x = 0; x < w; ++x) {
    float sum = 0.0f;
    int cnt = 0;
    for (int y = -radius; y <= radius; ++y) {
      sum += scratch[size_t(std::clamp(y, 0, h - 1)) * w + x];
      ++cnt;
    }
    for (int y = 0; y < h; ++y) {
      out[size_t(y) * w + x] = sum / float(cnt);
      const int add = std::clamp(y + radius + 1, 0, h - 1);
      const int sub = std::clamp(y - radius, 0, h - 1);
      sum += scratch[size_t(add) * w + x] - scratch[size_t(sub) * w + x];
    }
  }
}

// Downsamples a loaded frame into a sensor-plane luminance grid (green channel
// for Bayer, Rec.2020 luma for RGB). Sensor-normalised extent: the grid spans
// the active sensor frame, i.e. the same space \`retouch\` calls "sensor".
bool frame_luminance_grid(const LoadedRaw& lr, int gw, int gh, std::vector<float>& grid,
                          std::string& err) {
  const RawImageInfo& info = lr.info;
  grid.assign(size_t(gw) * gh, 0.0f);
  if (!lr.raw_buffer) { err = "frame has no decoded buffer"; return false; }
  if (gw < 8 || gh < 8) { err = "grid too small"; return false; }

  if (info.is_rgb_input) {
    const uint32_t aw = info.width, ah = info.height;
    if (aw == 0u || ah == 0u) { err = "empty RGB frame"; return false; }
    const float* px = static_cast<const float*>(lr.raw_buffer.contents);
    for (int gy = 0; gy < gh; ++gy) {
      const uint32_t y0 = uint32_t(double(gy) * ah / gh);
      const uint32_t y1 = std::max(y0 + 1u, uint32_t(double(gy + 1) * ah / gh));
      for (int gx = 0; gx < gw; ++gx) {
        const uint32_t x0 = uint32_t(double(gx) * aw / gw);
        const uint32_t x1 = std::max(x0 + 1u, uint32_t(double(gx + 1) * aw / gw));
        double acc = 0.0, n = 0.0;
        for (uint32_t y = y0; y < std::min(y1, ah); ++y) {
          for (uint32_t x = x0; x < std::min(x1, aw); ++x) {
            const float* p = px + (size_t(y) * aw + x) * 4;
            // A non-finite sample must never poison box_blur()'s sliding-window sum.
            if (!std::isfinite(p[0]) || !std::isfinite(p[1]) || !std::isfinite(p[2])) continue;
            acc += 0.2627 * double(p[0]) + 0.6780 * double(p[1]) + 0.0593 * double(p[2]);
            n += 1.0;
          }
        }
        grid[size_t(gy) * gw + gx] = n > 0.0 ? float(acc / n) : 0.0f;
      }
    }
    return true;
  }

  const uint16_t* raw = static_cast<const uint16_t*>(lr.raw_buffer.contents);
  const uint32_t aw = info.width, ah = info.height;
  if (aw == 0u || ah == 0u || info.raw_width == 0u || info.raw_height == 0u) {
    err = "empty sensor frame";
    return false;
  }
  const uint32_t cl = info.crop_left, ct = info.crop_top;
  // The grid reads the green sublattice only: the 2x2 Bayer mosaic (and its
  // per-channel white balance) would otherwise alternate cell to cell and bury
  // a smooth dust attenuation under a one-pixel checkerboard.
  const uint32_t cfa = uint32_t(info.cfa);
  auto green_at = [&](uint32_t ax, uint32_t ay, double& out) -> bool {
    const uint32_t rx = ax + cl, ry = ay + ct;
    if (rx >= info.raw_width || ry >= info.raw_height) return false;
    const uint32_t q = ((ay & 1u) << 1) | (ax & 1u);
    const uint32_t ch = info.is_xtrans ? 1u : cfa_col(ax, ay, cfa);
    if (ch != 1u) return false;
    const float bl = info.black[q & 3u];
    const float rng = std::max(info.white - bl, 1.0f);
    const float wb = (ch == 2u) ? info.wb_mul[2] : info.wb_mul[1];
    out = double(raw[size_t(ry) * info.raw_width + rx] - bl) / double(rng) * double(wb);
    return true;
  };
  static const int kGreenScan[13][2] = {{0, 0}, {1, 0}, {0, 1}, {1, 1}, {-1, 0}, {0, -1},
                                        {-1, -1}, {-1, 1}, {1, -1}, {2, 0}, {0, 2}, {2, 1}, {1, 2}};
  for (int gy = 0; gy < gh; ++gy) {
    const uint32_t y0 = uint32_t(double(gy) * ah / gh);
    const uint32_t y1 = std::max(y0 + 1u, uint32_t(double(gy + 1) * ah / gh));
    for (int gx = 0; gx < gw; ++gx) {
      const uint32_t x0 = uint32_t(double(gx) * aw / gw);
      const uint32_t x1 = std::max(x0 + 1u, uint32_t(double(gx + 1) * aw / gw));
      double gacc = 0.0, gcnt = 0.0;
      for (uint32_t ay = y0; ay < std::min(y1, ah); ++ay) {
        for (uint32_t ax = x0; ax < std::min(x1, aw); ++ax) {
          double v = 0.0;
          if (green_at(ax, ay, v)) { gacc += v; gcnt += 1.0; }
        }
      }
      if (gcnt == 0.0) {
        // Cell smaller than the 2x2 Bayer tile: take the nearest green sample.
        const uint32_t cx = (x0 + std::min(x1, aw)) / 2u;
        const uint32_t cy = (y0 + std::min(y1, ah)) / 2u;
        for (const auto& o : kGreenScan) {
          const int64_t nx = int64_t(cx) + o[0], ny = int64_t(cy) + o[1];
          if (nx < 0 || ny < 0 || nx >= int64_t(aw) || ny >= int64_t(ah)) continue;
          double v = 0.0;
          if (green_at(uint32_t(nx), uint32_t(ny), v)) { gacc += v; gcnt += 1.0; break; }
        }
      }
      grid[size_t(gy) * gw + gx] = gcnt > 0.0 ? float(gacc / gcnt) : 0.0f;
    }
  }
  return true;
}

std::string q(const std::string& s) { return "\"" + json_escape(s) + "\""; }

std::string fnum(double v) {
  if (!std::isfinite(v)) return "0";
  std::ostringstream os;
  os << std::setprecision(9) << v;
  return os.str();
}

}  // namespace

std::string dust_spots_json(const std::vector<DustSpotHit>& spots) {
  std::ostringstream os;
  os << "[";
  for (size_t i = 0; i < spots.size(); ++i) {
    const DustSpotHit& s = spots[i];
    if (i) os << ",";
    os << "{\"kind\":\"heal\",\"x\":" << fnum(s.x) << ",\"y\":" << fnum(s.y)
       << ",\"src_x\":" << fnum(s.src_x) << ",\"src_y\":" << fnum(s.src_y)
       << ",\"radius\":" << fnum(s.radius) << ",\"feather\":0.35,\"opacity\":1.0"
       << ",\"space\":\"sensor\"}";
  }
  os << "]";
  return os.str();
}

std::string format_dust_detect_json(const DustDetectResult& res) {
  std::ostringstream os;
  os << "{\"ok\":" << (res.ok ? "true" : "false");
  if (!res.ok) os << ",\"error\":" << q(res.error);
  os << ",\"sensor\":{\"width\":" << res.sensor_width << ",\"height\":" << res.sensor_height << "}";
  os << ",\"grid\":{\"w\":" << res.grid_w << ",\"h\":" << res.grid_h << "}";
  os << ",\"frames_considered\":" << res.frames_considered
     << ",\"frames_used\":" << res.frames_used
     << ",\"threshold\":" << fnum(res.threshold);
  os << ",\"camera\":{\"make\":" << q(res.camera_make) << ",\"model\":" << q(res.camera_model) << "}";
  os << ",\"frames\":[";
  for (size_t i = 0; i < res.frames.size(); ++i) {
    const DustSourceFrame& f = res.frames[i];
    if (i) os << ",";
    os << "{\"path\":" << q(f.path) << ",\"used\":" << (f.used ? "true" : "false")
       << ",\"note\":" << q(f.note) << "}";
  }
  os << "],\"spots\":[";
  for (size_t i = 0; i < res.spots.size(); ++i) {
    const DustSpotHit& s = res.spots[i];
    if (i) os << ",";
    os << "{\"kind\":\"heal\",\"x\":" << fnum(s.x) << ",\"y\":" << fnum(s.y)
       << ",\"src_x\":" << fnum(s.src_x) << ",\"src_y\":" << fnum(s.src_y)
       << ",\"radius\":" << fnum(s.radius) << ",\"feather\":0.35,\"opacity\":1.0"
       << ",\"space\":\"sensor\",\"confidence\":" << fnum(s.confidence)
       << ",\"attenuation\":" << fnum(s.attenuation) << ",\"area_cells\":" << s.area_cells << "}";
  }
  os << "],\"retouch_spots\":" << dust_spots_json(res.spots);
  os << ",\"ms\":" << fnum(res.ms) << ",\"read_only\":true}";
  return os.str();
}

DustDetectResult detect_sensor_dust(const std::vector<std::string>& paths,
                                    const DustDetectOptions& opts_in) {
  DustDetectResult res;
  const double t0 = now_ms();
  DustDetectOptions opts = opts_in;
  opts.min_frames = std::max(1, opts.min_frames);
  opts.sensitivity = std::clamp(opts.sensitivity, 0.0, 1.0);
  opts.grid_long = std::clamp(opts.grid_long, 64, 2048);
  opts.max_frames = std::clamp(opts.max_frames, 2, 48);
  res.frames_considered = int32_t(paths.size());
  if (paths.empty()) {
    res.error = "NO_INPUT_FRAMES";
    res.ms = now_ms() - t0;
    return res;
  }

  struct FrameGrid {
    int index = 0;
    int gw = 0, gh = 0;
    uint32_t aw = 0, ah = 0;
    bool is_rgb = false;
    std::vector<float> grid;
  };
  std::vector<FrameGrid> grids;

  @autoreleasepool {
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    if (!dev) {
      res.error = "NO_METAL_DEVICE";
      res.ms = now_ms() - t0;
      return res;
    }
    for (size_t i = 0; i < paths.size(); ++i) {
      DustSourceFrame f;
      f.path = paths[i];
      LoadedRaw lr;
      std::string err;
      if (!load_raw_zero_copy(dev, paths[i], lr, err)) {
        f.note = err.empty() ? "decode failed" : err;
        res.frames.push_back(std::move(f));
        continue;
      }
      f.info = lr.info;
      f.note = "decoded";
      const uint32_t aw = lr.info.width, ah = lr.info.height;
      FrameGrid fg;
      fg.index = int(res.frames.size());
      fg.aw = aw; fg.ah = ah; fg.is_rgb = lr.info.is_rgb_input;
      // Never upsample: the working grid is at most the active sensor raster so
      // one cell is always at least one sensor pixel (fake upsampling would only
      // bloom the dust profile and hide the attenuation peak).
      const double scale = std::min(1.0, double(opts.grid_long) / double(std::max(aw, ah)));
      fg.gw = std::max(8, int(std::lround(double(aw) * scale)));
      fg.gh = std::max(8, int(std::lround(double(ah) * scale)));
      std::string gerr;
      if (frame_luminance_grid(lr, fg.gw, fg.gh, fg.grid, gerr)) {
        grids.push_back(std::move(fg));
      } else {
        f.note = "grid failed: " + gerr;
      }
      res.frames.push_back(std::move(f));
    }
  }

  if (grids.empty()) {
    res.error = "NO_DECODABLE_FRAMES";
    res.ms = now_ms() - t0;
    return res;
  }

  // Group compatible sensor geometry; pick the largest group.
  struct Group {
    uint32_t aw = 0, ah = 0;
    bool is_rgb = false;
    int gw = 0, gh = 0;
    std::vector<size_t> members;
  };
  std::vector<Group> groups;
  for (size_t gi = 0; gi < grids.size(); ++gi) {
    const FrameGrid& fg = grids[gi];
    Group* hit = nullptr;
    for (auto& g : groups) {
      if (g.aw == fg.aw && g.ah == fg.ah && g.is_rgb == fg.is_rgb && g.gw == fg.gw && g.gh == fg.gh) {
        hit = &g;
        break;
      }
    }
    if (!hit) {
      Group g;
      g.aw = fg.aw; g.ah = fg.ah; g.is_rgb = fg.is_rgb; g.gw = fg.gw; g.gh = fg.gh;
      groups.push_back(std::move(g));
      hit = &groups.back();
    }
    hit->members.push_back(gi);
  }
  size_t best = 0;
  for (size_t i = 1; i < groups.size(); ++i) {
    if (groups[i].members.size() > groups[best].members.size()) best = i;
  }
  Group& grp = groups[best];
  if (int(grp.members.size()) < opts.min_frames) {
    res.error = "NOT_ENOUGH_COMPATIBLE_FRAMES";
    res.sensor_width = grp.aw;
    res.sensor_height = grp.ah;
    res.grid_w = grp.gw;
    res.grid_h = grp.gh;
    res.frames_used = 0;
    for (size_t gi = 0; gi < grids.size(); ++gi) {
      res.frames[grids[gi].index].note = "incompatible geometry or below min_frames";
    }
    res.ms = now_ms() - t0;
    return res;
  }
  // Mark used frames (largest group, bounded by max_frames).
  std::vector<size_t> used;
  for (size_t k = 0; k < grp.members.size() && int(used.size()) < opts.max_frames; ++k) {
    used.push_back(grp.members[k]);
  }
  for (size_t gi = 0; gi < grids.size(); ++gi) {
    const bool in_used = std::find(used.begin(), used.end(), gi) != used.end();
    res.frames[grids[gi].index].used = in_used;
    res.frames[grids[gi].index].note = in_used ? "used" : "skipped (geometry group / frame cap)";
  }
  res.frames_used = int32_t(used.size());
  res.sensor_width = grp.aw;
  res.sensor_height = grp.ah;
  res.grid_w = grp.gw;
  res.grid_h = grp.gh;
  res.camera_make = res.frames[grids[used.front()].index].info.make;
  res.camera_model = res.frames[grids[used.front()].index].info.model;

  const int gw = grp.gw, gh = grp.gh;
  const size_t cells = size_t(gw) * gh;
  // Background scale: ~1/120 of the frame short side (a few dust radii, so the
  // spot still stands out against its own local background while scene trends
  // are averaged away).
  const int bg_radius = std::clamp(std::min(gw, gh) / 120, 2, 16);
  const double thr = std::clamp(0.06 - 0.05 * opts.sensitivity, 0.01, 0.06);
  res.threshold = thr;

  // Per-frame normalised local attenuation residual + validity mask.
  std::vector<std::vector<float>> resids;
  std::vector<std::vector<uint8_t>> valids;
  std::vector<float> bg, scratch, fine, hpf, local;
  for (size_t u : used) {
    const FrameGrid& fg = grids[u];
    box_blur(fg.grid, gw, gh, bg_radius, bg, scratch);
    // Local texture energy from a 1-cell high-pass: dust is a smooth low-frequency
    // attenuation, so its own high-pass is tiny while genuine busy edges light up.
    box_blur(fg.grid, gw, gh, 1, fine, scratch);
    hpf.resize(cells);
    for (size_t i = 0; i < cells; ++i) hpf[i] = std::fabs(fg.grid[i] - fine[i]);
    box_blur(hpf, gw, gh, 2, local, scratch);
    std::vector<float> r(cells, 0.0f);
    std::vector<uint8_t> v(cells, 0);
    for (size_t i = 0; i < cells; ++i) {
      const float b = bg[i];
      const float denom = std::max(b, 1e-3f);
      r[i] = (fg.grid[i] - b) / denom;
      // Mask saturated highlights, deep shadows (where sensor noise is large
      // relative to the signal) and busy high-gradient edges (both absolute and
      // relative local texture must be quiet).
      const float local_rel = local[i] / std::max(b, 1e-3f);
      v[i] = (b > 0.08f && b < 0.78f && fg.grid[i] < 0.92f &&
              local[i] < 0.05f && local_rel < 0.08f) ? 1u : 0u;
    }
    resids.push_back(std::move(r));
    valids.push_back(std::move(v));
  }
  const int nframes = int(used.size());

  // Robust median across frames.
  std::vector<float> med(cells, 0.0f);
  std::vector<int16_t> vcount(cells, 0);
  std::vector<float> vals;
  vals.reserve(size_t(nframes));
  for (size_t i = 0; i < cells; ++i) {
    vals.clear();
    for (int f = 0; f < nframes; ++f) {
      if (valids[f][i]) vals.push_back(resids[f][i]);
    }
    vcount[i] = int16_t(vals.size());
    if (!vals.empty()) {
      const size_t mid = vals.size() / 2;
      std::nth_element(vals.begin(), vals.begin() + mid, vals.end());
      float m = vals[mid];
      if (vals.size() % 2 == 0) {
        const float lo = *std::max_element(vals.begin(), vals.begin() + mid);
        m = 0.5f * (m + lo);
      }
      med[i] = m;
    }
  }

  // Threshold + connected components (4-neighbourhood). A border margin of
  // bg_radius + 2 cells is excluded: the clamped box blur and the RAW guard
  // band make frame edges noisy and they are never dust on the sensor proper.
  const int margin = bg_radius + 2;
  std::vector<uint8_t> mask(cells, 0);
  for (size_t i = 0; i < cells; ++i) {
    if (vcount[i] >= opts.min_frames && med[i] < -float(thr)) mask[i] = 1u;
  }
  std::vector<uint8_t> seen(cells, 0);
  std::vector<size_t> stack;
  std::vector<DustSpotHit> hits;
  for (size_t start = 0; start < cells; ++start) {
    if (!mask[start] || seen[start]) continue;
    {
      const int sx0 = int(start % gw), sy0 = int(start / gw);
      if (sx0 < margin || sy0 < margin || sx0 >= gw - margin || sy0 >= gh - margin) {
        seen[start] = 1u;
        continue;
      }
    }
    stack.clear();
    stack.push_back(start);
    seen[start] = 1u;
    std::vector<size_t> comp;
    while (!stack.empty()) {
      const size_t cur = stack.back();
      stack.pop_back();
      comp.push_back(cur);
      const int cx = int(cur % gw), cy = int(cur / gw);
      const int nb[4][2] = {{cx - 1, cy}, {cx + 1, cy}, {cx, cy - 1}, {cx, cy + 1}};
      for (const auto& n : nb) {
        if (n[0] < 0 || n[1] < 0 || n[0] >= gw || n[1] >= gh) continue;
        const size_t ni = size_t(n[1]) * gw + n[0];
        if (mask[ni] && !seen[ni]) { seen[ni] = 1u; stack.push_back(ni); }
      }
    }
    const int area = int(comp.size());
    if (area < 2) continue;
    double wsum = 0.0, sx = 0.0, sy = 0.0, satt = 0.0, vsum = 0.0;
    for (size_t ci : comp) {
      vsum += double(vcount[ci]);
      const double wgt = std::max(0.0, -double(med[ci]));
      const double cx = double(ci % gw) + 0.5, cy = double(ci / gw) + 0.5;
      wsum += wgt; sx += wgt * cx; sy += wgt * cy;
      satt += double(med[ci]);
    }
    if (wsum <= 0.0) continue;
    const double mx = sx / wsum, my = sy / wsum;
    // second central moments -> reject line-like edges (aspect check)
    double mxx = 0.0, myy = 0.0, mxy = 0.0;
    for (size_t ci : comp) {
      const double wgt = std::max(0.0, -double(med[ci]));
      const double dx = double(ci % gw) + 0.5 - mx, dy = double(ci / gw) + 0.5 - my;
      mxx += wgt * dx * dx; myy += wgt * dy * dy; mxy += wgt * dx * dy;
    }
    mxx /= wsum; myy /= wsum; mxy /= wsum;
    const double tr = mxx + myy;
    const double det = mxx * myy - mxy * mxy;
    const double disc = std::sqrt(std::max(0.0, tr * tr * 0.25 - det));
    const double l1 = tr * 0.5 + disc, l2 = std::max(1e-9, tr * 0.5 - disc);
    if (l1 / l2 > 9.0) continue;               // elongated edge, not a dust disc
    const double radius_cells = std::sqrt(double(area) / 3.141592653589793);
    if (radius_cells > 0.06 * double(std::max(gw, gh))) continue;
    const double mean_att = satt / double(area);
    if (-mean_att < thr) continue;
    if (mx < double(margin) || my < double(margin) ||
        mx > double(gw - margin) || my > double(gh - margin)) continue;

    DustSpotHit hit;
    hit.x = mx / double(gw);
    hit.y = my / double(gh);
    // Radius normalised to the sensor min side. The thresholded blob is the
    // dense core of the attenuation profile; the soft skirt (where dust still
    // dims by a few percent) reaches about twice as far, so the emitted heal
    // stamp covers 2x the core radius.
    const double cell_px = 0.5 * (double(grp.aw) / gw + double(grp.ah) / gh);
    hit.radius = std::clamp(2.0 * radius_cells * cell_px / double(std::min(grp.aw, grp.ah)), 0.003, 0.2);
    hit.area_cells = area;
    hit.attenuation = mean_att;
    // Confidence in [0..1]: attenuation depth against a 50% reference darkening,
    // scaled by how many frames saw the pixel valid.
    hit.confidence = std::clamp(-mean_att / 0.5, 0.0, 1.0) *
                     std::clamp(2.0 * vsum / double(area * nframes), 0.0, 1.0);
    if (hit.confidence < 0.15) continue;
    // Clean nearby source point for the heal stamp: walk 8 directions outward.
    double best_d = radius_cells * 2.5 + 3.0;
    double bx = mx + best_d, by = my;
    bool found = false;
    const double dirs[8][2] = {{1, 0}, {0, -1}, {-1, 0}, {0, 1}, {0.7071, 0.7071},
                               {-0.7071, 0.7071}, {0.7071, -0.7071}, {-0.7071, -0.7071}};
    for (int di = 0; di < 8 && !found; ++di) {
      for (double mult = 1.0; mult <= 2.5 && !found; mult += 0.5) {
        const double d = (radius_cells * 2.5 + 3.0) * mult;
        const double tx = mx + dirs[di][0] * d, ty = my + dirs[di][1] * d;
        const int tix = int(tx), tiy = int(ty);
        if (tix < 1 || tiy < 1 || tix >= gw - 1 || tiy >= gh - 1) continue;
        const size_t ti = size_t(tiy) * gw + tix;
        if (!mask[ti] && med[ti] > -float(thr) * 0.5f && vcount[ti] >= opts.min_frames) {
          bx = tx; by = ty;
          found = true;
        }
      }
    }
    hit.src_x = std::clamp(bx / double(gw), 0.0, 1.0);
    hit.src_y = std::clamp(by / double(gh), 0.0, 1.0);
    hits.push_back(hit);
  }

  // Strongest first, stable tie-break on position so replay is deterministic.
  std::sort(hits.begin(), hits.end(), [](const DustSpotHit& a, const DustSpotHit& b) {
    if (a.confidence != b.confidence) return a.confidence > b.confidence;
    if (a.y != b.y) return a.y < b.y;
    return a.x < b.x;
  });
  if (int(hits.size()) > opts.max_spots) hits.resize(size_t(opts.max_spots));
  res.spots = std::move(hits);
  res.ok = true;
  res.ms = now_ms() - t0;
  return res;
}

bool write_dust_grade(const DustSourceFrame& frame, const std::string& out_dir,
                      const std::vector<DustSpotHit>& spots, std::string& out_path,
                      std::string& err) {
  namespace fs = std::filesystem;
  std::error_code ec;
  fs::create_directories(out_dir, ec);
  if (ec) {
    err = "cannot create output directory: " + out_dir;
    return false;
  }
  const fs::path src(frame.path);
  const fs::path target = fs::path(out_dir) / (src.stem().string() + std::string(kBtGradeExtension));
  out_path = target.string();

  PipeState state;
  BtGradeMeta meta;
  if (fs::exists(target, ec)) {
    // Merge: keep every op already in the sidecar, only add the dust spots.
    std::string text;
    if (read_text_file(out_path, text, err)) {
      PipeState prev;
      BtGradeMeta prev_meta;
      std::string perr;
      if (parse_btgrade_json(text, &frame.info, prev, prev_meta, perr)) {
        state = std::move(prev);
        meta = prev_meta;
      }
    }
  }
  const BtGradeMeta fresh = make_btgrade_meta(frame.info, out_path, 95, 16);
  if (meta.source_backend.empty()) meta = fresh;
  meta.exif_orientation = fresh.exif_orientation;
  meta.source_kind = fresh.source_kind;
  meta.source_width = fresh.source_width;
  meta.source_height = fresh.source_height;
  meta.source_camera_make = fresh.source_camera_make;
  meta.source_camera_model = fresh.source_camera_model;
  meta.source_path_hint = fresh.source_path_hint;
  for (int i = 0; i < 9; ++i) meta.source_cam_to_rec2020[size_t(i)] = fresh.source_cam_to_rec2020[size_t(i)];

  state.retouch.enabled = true;
  for (const auto& h : spots) {
    bool dup = false;
    for (const auto& s : state.retouch.spots) {
      if (std::fabs(double(s.x) - h.x) < 0.004 && std::fabs(double(s.y) - h.y) < 0.004) {
        dup = true;
        break;
      }
    }
    if (dup) continue;
    RetouchSpot s;
    s.kind = "heal";
    s.x = float(h.x);
    s.y = float(h.y);
    s.src_x = float(h.src_x);
    s.src_y = float(h.src_y);
    s.radius = float(h.radius);
    s.feather = 0.35f;
    s.opacity = 1.0f;
    s.space = "sensor";
    state.retouch.spots.push_back(std::move(s));
  }
  return write_btgrade_file(out_path, state, meta, err);
}

}  // namespace bt
