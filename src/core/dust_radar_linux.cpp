/// P28-B6a — portable C++20 cross-photo sensor dust radar for headless Linux.
///
/// WHAT RUNS HERE, MEASURED: the two canonical JSON emitters (`dust_spots_json` and
/// `format_dust_detect_json`) are byte-identical to the Apple ones because they are the
/// contract the CLI `--json` report and the Studio `dust.detect` RPC publish, and
/// `write_dust_grade` merges sensor-space heal spots into a non-destructive `.btgrade`
/// sidecar through the shared pure C++ codec (existing ops preserved).
///
/// WHAT CANNOT RUN HERE, AND IS NEVER FAKED: the attenuation-median map itself. It needs
/// one decoded sensor-plane luminance grid per frame, and this build has no portable RAW
/// decoder entry point that hands back host float planes — the Apple path reads the Metal
/// zero-copy buffer, the Linux path would have to go through the HIP engine's device
/// buffers. `detect_sensor_dust` therefore reports `ok=false` with a typed error, marks
/// every frame `used=false` with the reason, and returns ZERO spots: no threshold, no
/// confidence and no invented heal spot is ever emitted.

#include "core/dust_radar.h"

#include "core/btgrade_codec.h"
#include "core/module_catalog.h"
#include "core/time_util.h"

#include <cmath>
#include <cstdio>
#include <filesystem>
#include <iomanip>
#include <sstream>
#include <string>
#include <vector>

namespace bt {

namespace {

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
     << ",\"frames_used\":" << res.frames_used << ",\"threshold\":" << fnum(res.threshold);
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
  const double t0 = now_ms();
  DustDetectResult res;
  const DustDetectOptions opts = opts_in;
  res.frames_considered = int32_t(paths.size());
  res.frames_used = 0;
  res.grid_w = 0;
  res.grid_h = 0;
  res.threshold = 0.0;
  res.ok = false;
  res.error =
      "DUST_DETECT_UNSUPPORTED_ON_LINUX: the sensor-plane attenuation map needs a decoded "
      "host luminance grid per frame, and this build decodes RAW only into the HIP engine's "
      "device buffers. Nothing was measured: frames_considered=" +
      std::to_string(paths.size()) + " min_frames=" + std::to_string(opts.min_frames) +
      " sensitivity=" + fnum(opts.sensitivity) +
      " grid_long=" + std::to_string(opts.grid_long) + " — zero spots invented";
  for (const std::string& p : paths) {
    DustSourceFrame f;
    f.path = p;
    f.used = false;
    f.note = "not decoded: no portable host luminance grid in this build";
    res.frames.push_back(std::move(f));
  }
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
    /// WHY: the sidecar on disk is authoritative and non-destructive: a re-run of the dust
    /// WHY: radar must add its spots beside the grade the photographer already committed.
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
  for (int i = 0; i < 9; ++i) {
    meta.source_cam_to_rec2020[size_t(i)] = fresh.source_cam_to_rec2020[size_t(i)];
  }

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
