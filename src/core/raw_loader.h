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
  // Zero-copy MTLStorageModeShared uint16 Bayer CFA buffer (no GPU upload needed!)
  id<MTLBuffer> raw_buffer = nil;
#else
  void* raw_buffer = nullptr;
#endif
};

#ifdef __OBJC__
bool load_raw_zero_copy(id<MTLDevice> device,
                        const std::string& path,
                        LoadedRaw& out,
                        std::string& err);
#endif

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
