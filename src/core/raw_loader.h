#pragma once

#include "core/types.h"
#include <string>
#include <vector>

#ifdef __OBJC__
#import <Metal/Metal.h>
#endif

namespace bt {

struct LoadedRaw {
  RawImageInfo info;
#ifdef __OBJC__
  // Zero-copy MTLStorageModeShared buffer:
  // - For Bayer RAW: uint16_t[raw_width * raw_height]
  // - For RGB non-RAW (HEIC/JPG/PNG/TIFF): float4[width * height] in linear Rec2020
  id<MTLBuffer> raw_buffer = nil;
#else
  void* raw_buffer = nullptr;
#endif
};

#ifdef __OBJC__
// Loads RAW (LibRaw) OR HEIC/JPG/PNG/TIFF (Apple ImageIO -> linear Rec2020 FP32)
// into a zero-copy MTLStorageModeShared buffer.
bool load_raw_zero_copy(id<MTLDevice> device,
                        const std::string& path,
                        LoadedRaw& out,
                        std::string& err);

// Loads an external 16-bit/8-bit PNG or PFM raster mask for darktable `rasterfile`.
// Enforces exact sensor dimension match when expected_w > 0 && expected_h > 0.
bool load_raster_mask_zero_copy(id<MTLDevice> device,
                                const std::string& path,
                                uint32_t expected_w,
                                uint32_t expected_h,
                                id<MTLBuffer> __strong& out_buf,
                                uint32_t& out_w,
                                uint32_t& out_h,
                                std::string& err);
#endif

// Validates an external raster mask file header/dimensions BEFORE GPU init (< 1 ms).
bool probe_raster_mask_dims(const std::string& path,
                            uint32_t& out_w,
                            uint32_t& out_h,
                            std::string& err);

// Media Engine accelerated embedded preview extraction for 100+ RAW/s culling
struct PreviewThumb {
  uint32_t width = 0;
  uint32_t height = 0;
  std::vector<uint8_t> rgba;
  double ms = 0.0;
  bool used_media_engine = false;
};

bool extract_embedded_preview(const std::string& path,
                              uint32_t max_dim,
                              PreviewThumb& out);

}  // namespace bt
