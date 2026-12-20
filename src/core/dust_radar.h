#pragma once

// Blazingtable P18 Track A — Cross-Photo Sensor Dust Radar.
//
// Dust sitting on the sensor (or the rear element) attenuates the same sensor
// pixels in every frame of a shoot, while the scene keeps moving. The radar
// exploits exactly that: it reads each frame strictly read-only, builds a
// sensor-plane luminance grid, computes a normalised local attenuation residual
// (I - local_bg) / max(local_bg, eps) with saturated highlights, near-black
// shadows and busy high-gradient edges masked out, aggregates the robust median
// residual across >= min_frames compatible frames, thresholds connected dark
// blobs and emits sensor-space `retouch` heal spots (with a nearby clean
// source point) that can be written as non-destructive .btgrade sidecars.

#include "core/types.h"

#include <cstdint>
#include <string>
#include <vector>

namespace bt {

struct DustSpotHit {
  double x = 0.5;          // sensor-space normalised centre [0..1]
  double y = 0.5;
  double src_x = 0.5;      // clean nearby source for the heal stamp [0..1]
  double src_y = 0.5;
  double radius = 0.01;    // normalised to the sensor min side
  double confidence = 0.0; // [0..1]
  double attenuation = 0.0; // median normalised darkening (negative = dust)
  int32_t area_cells = 0;
};

struct DustSourceFrame {
  std::string path;
  std::string note;         // why it was used / skipped
  bool used = false;
  RawImageInfo info;        // decoded identity (camera, geometry, EXIF)
};

struct DustDetectOptions {
  int32_t min_frames = 3;   // frames required for a static attenuation map
  double sensitivity = 0.5; // [0..1], higher = detects fainter dust
  int32_t grid_long = 1024; // working sensor-plane grid long edge
  int32_t max_frames = 24;  // aggregate cap (bounded memory + time)
  int32_t max_spots = 32;
};

struct DustDetectResult {
  bool ok = false;
  std::string error;
  int32_t frames_considered = 0;
  int32_t frames_used = 0;
  uint32_t sensor_width = 0;
  uint32_t sensor_height = 0;
  int32_t grid_w = 0;
  int32_t grid_h = 0;
  double threshold = 0.0;
  double ms = 0.0;
  std::string camera_make;
  std::string camera_model;
  std::vector<DustSourceFrame> frames;
  std::vector<DustSpotHit> spots;
};

// Strictly read-only over the source frames; never writes next to a RAW.
DustDetectResult detect_sensor_dust(const std::vector<std::string>& paths,
                                    const DustDetectOptions& opts);

// Canonical JSON: the spots as `retouch.spots` objects (sensor space).
std::string dust_spots_json(const std::vector<DustSpotHit>& spots);

// Canonical JSON for the CLI `--json` report and the Studio `dust.detect` RPC.
std::string format_dust_detect_json(const DustDetectResult& res);

// Writes/merges a non-destructive .btgrade sidecar for `frame` under `out_dir`
// with the detected sensor-space heal spots. Existing sidecar ops are preserved.
bool write_dust_grade(const DustSourceFrame& frame, const std::string& out_dir,
                      const std::vector<DustSpotHit>& spots, std::string& out_path,
                      std::string& err);

}  // namespace bt
