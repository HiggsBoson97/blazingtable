#pragma once

#include <cstdint>
#include <string>

namespace bt {

enum class ExportFormat {
  PNG16,
  TIFF16,
  HEIF_HW,   // Apple Media Engine hardware HEVC/HEIF
  JPEG_HW,   // Apple Media Engine hardware JPEG
};

// Exports directly from a zero-copy MTLStorageModeShared buffer using Apple ImageIO
// (hardware Media Engine for HEIF/JPEG, libpng/ImageIO for 16-bit PNG/TIFF).
bool export_image_media_engine(const std::string& out_path,
                               ExportFormat fmt,
                               const void* pixels,  // uint16 RGBA for 16-bit, uint8 RGBA for 8-bit
                               uint32_t width,
                               uint32_t height,
                               bool display_p3,
                               float quality,
                               double& out_ms,
                               std::string& err);

ExportFormat detect_export_format(const std::string& path);

}  // namespace bt
