#pragma once

#include "core/types.h"

#include <cstdint>
#include <string>
#include <vector>

#ifdef __OBJC__
#import <Metal/Metal.h>
#endif

namespace bt {

// Computes upright dimensions from sensor dimensions and EXIF orientation (1/3/6/8).
inline void sensor_dims_to_upright_dims(uint32_t sensor_w,
                                        uint32_t sensor_h,
                                        uint32_t exif_orientation,
                                        uint32_t& out_upright_w,
                                        uint32_t& out_upright_h) {
  if (exif_orientation == 6u || exif_orientation == 8u) {
    out_upright_w = sensor_h;
    out_upright_h = sensor_w;
  } else {
    out_upright_w = sensor_w;
    out_upright_h = sensor_h;
  }
}

// Bilinearly resamples a single-channel float [0..1] mask from (src_w x src_h)
// to (dst_w x dst_h).
void resample_mask_bilinear_f32(const float* src,
                                uint32_t src_w,
                                uint32_t src_h,
                                float* dst,
                                uint32_t dst_w,
                                uint32_t dst_h);

// Rotates an upright-space float [0..1] mask (uw x uh) into exact sensor layout
// (sensor_w x sensor_h) matching EXIF orientation 1, 3 (180 deg), 6 (90 CW display ->
// 90 CCW inverse), or 8 (90 CCW display -> 90 CW inverse).
// Precondition: (uw, uh) == sensor_dims_to_upright_dims(sensor_w, sensor_h, exif_orientation).
bool rotate_upright_mask_to_sensor_f32(const float* upright,
                                       uint32_t uw,
                                       uint32_t uh,
                                       uint32_t exif_orientation,
                                       float* sensor_out,
                                       uint32_t sensor_w,
                                       uint32_t sensor_h,
                                       std::string& err);

// Resolves a RasterFileInstance's path/file into a concrete filesystem path:
//   - If file is empty and path is non-empty: treats path directly as a full/relative file path
//     (applying root_override only when path is relative).
//   - If both path and file are non-empty: joins dir / file (preserving v0.8.x split compat).
//   - If both are empty: fails loudly with typed error [RASTER_PATH_EMPTY].
bool resolve_raster_mask_path(const RasterFileInstance& rf,
                              const std::string& root_override,
                              std::string& out_path,
                              std::string& err);

// Pure-CPU decoder helper (8-bit/16-bit PNG/TIFF via ImageIO + PFM 'Pf'/'PF').
// Decodes into tightly packed row-major float [0..1] (top-to-bottom).
bool decode_raster_mask_file_f32(const std::string& path,
                                 std::vector<float>& out_pixels,
                                 uint32_t& out_w,
                                 uint32_t& out_h,
                                 std::string& err);

#if !defined(__OBJC__)
/// Linux/portable host counterpart of `load_raster_mask_oriented_zero_copy` (P28-B2):
/// decodes `path` (PNG 8/16-bit gray or RGB/RGBA via zlib, or PFM 'Pf'/'PF') and
/// writes tightly packed row-major float [0..1] in exact sensor layout
/// (sensor_w x sensor_h) into `out_pixels`. `space` is "sensor" (default: requires an
/// exact sensor match) or "upright" (accepts the upright dims, resamples an
/// aspect-matched raster within 1.5%, then rotates upright -> sensor for EXIF 1/3/6/8).
/// Mismatched dimensions fail loudly naming both sensor and upright dimensions.
bool load_raster_mask_oriented_f32(const std::string& path,
                                   const std::string& space,
                                   uint32_t sensor_w,
                                   uint32_t sensor_h,
                                   uint32_t exif_orientation,
                                   std::vector<float>& out_pixels,
                                   uint32_t& out_w,
                                   uint32_t& out_h,
                                   std::string& err);
#endif

#ifdef __OBJC__
// Loads an external raster mask (PNG 8/16-bit or PFM) directly into a zero-copy
// MTLResourceStorageModeShared float32 buffer in exact sensor layout (sensor_w x sensor_h).
//   - space == "sensor" (default): requires exact (sensor_w x sensor_h) match.
//   - space == "upright": accepts exact upright dims (uw x uh) or aspect-matched upright rasters
//     (within 1.5% aspect tolerance, bilinearly resampled to uw x uh), then rotates upright -> sensor
//     for EXIF 1/3/6/8.
//   - Mismatched dims fail loudly with a diagnostic naming BOTH sensor and upright dimensions.
bool load_raster_mask_oriented_zero_copy(id<MTLDevice> device,
                                         const std::string& path,
                                         const std::string& space,
                                         uint32_t sensor_w,
                                         uint32_t sensor_h,
                                         uint32_t exif_orientation,
                                         id<MTLBuffer> __strong& out_buf,
                                         uint32_t& out_w,
                                         uint32_t& out_h,
                                         std::string& err);
#endif

}  // namespace bt
