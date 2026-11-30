#pragma once

#include "core/types.h"
#include <cstdint>
#include <string>

namespace bt {

enum class ExportFormat {
  PNG8,
  PNG16,
  TIFF8,
  TIFF16,
  HEIF_HW,   // Apple Media Engine hardware HEVC/HEIF
  JPEG_HW,   // Apple Media Engine / NEON libjpeg-turbo JPEG
};

// Exports directly from a zero-copy MTLStorageModeShared buffer using Apple ImageIO
// (hardware Media Engine for HEIF, NEON libjpeg-turbo for JPEG, ImageIO for 8/16-bit PNG/TIFF).
bool export_image_media_engine(const std::string& out_path,
                               ExportFormat fmt,
                               const void* pixels,  // uint16 RGBA for 16-bit, uint8 RGBA for 8-bit
                               uint32_t width,
                               uint32_t height,
                               OutputColorSpace color_space,
                               float quality,
                               double& out_ms,
                               std::string& err);

// Convenience overload preserving v0.1.x signature
inline bool export_image_media_engine(const std::string& out_path,
                                      ExportFormat fmt,
                                      const void* pixels,
                                      uint32_t width,
                                      uint32_t height,
                                      bool display_p3,
                                      float quality,
                                      double& out_ms,
                                      std::string& err) {
  return export_image_media_engine(
      out_path, fmt, pixels, width, height,
      display_p3 ? OutputColorSpace::DisplayP3 : OutputColorSpace::SRGB,
      quality, out_ms, err);
}

ExportFormat detect_export_format(const std::string& path, int bpp_hint = 16);

}  // namespace bt
