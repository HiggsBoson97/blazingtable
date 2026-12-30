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

// Source metadata embedded into an exported file (JPEG / PNG / TIFF / HEIC).
// Every field is optional: an empty `ExportMetadata` embeds nothing and keeps the
// byte-exact legacy output. Orientation is always written as 1 because the
// pipeline bakes the rotation into the pixels before export.
struct ExportMetadata {
  std::string make;
  std::string model;
  std::string lens;
  float iso = 0.0f;
  float aperture = 0.0f;
  float shutter = 0.0f;      // exposure time in seconds
  int32_t orientation = 1;   // EXIF orientation of the *written* pixels
  std::string timestamp;     // ISO-8601 or EXIF "YYYY:MM:DD HH:MM:SS"
  std::string software;

  bool empty() const {
    return make.empty() && model.empty() && lens.empty() && iso <= 0.0f &&
           aperture <= 0.0f && shutter <= 0.0f && timestamp.empty() && software.empty();
  }
};

// Exports directly from a zero-copy MTLStorageModeShared buffer using Apple ImageIO
// (hardware Media Engine for HEIF, NEON libjpeg-turbo for JPEG, ImageIO for 8/16-bit PNG/TIFF).
// Supports custom .icc/.icm profiles natively via Apple ColorSync (zero lcms2!).
bool export_image_media_engine(const std::string& out_path,
                               ExportFormat fmt,
                               const void* pixels,
                               uint32_t width,
                               uint32_t height,
                               OutputColorSpace color_space,
                               float quality,
                               double& out_ms,
                               std::string& err,
                               const std::string& icc_file_path = "",
                               int32_t rendering_intent = 0,
                               const ExportMetadata* metadata = nullptr,
                               bool* out_icc_embedded = nullptr);

// v0.7.1 ISO 21496-1 Adaptive HDR Gain Map export (JPEG / HEIC):
// Embeds exact SDR base image (matching exact rendered OutputColorSpace!) + GPU-computed 8-bit log2
// HDR Gain Map auxiliary image + complete ISO 21496-1 (hdrgm:*) & Apple (HDRGainMap:*) metadata.
bool export_hdr_gainmap_media_engine(const std::string& out_path,
                                     ExportFormat fmt,
                                     const uint8_t* sdr_rgba8,
                                     const float* hdr_linear_rec2020_f4,
                                     uint32_t width,
                                     uint32_t height,
                                     OutputColorSpace color_space,
                                     float hdr_headroom_ev,
                                     float quality,
                                     double& out_ms,
                                     std::string& err,
                                     const uint8_t* gpu_gainmap_u8 = nullptr);

// v0.7.0 10-bit ITU-R BT.2100 PQ (ST 2084) Rec.2020 HEIC export via Apple Media Engine.
bool export_hdr_pq10_media_engine(const std::string& out_path,
                                  const uint16_t* pq_rgba16,
                                  uint32_t width,
                                  uint32_t height,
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

/// P28-B2 Linux/portable surface (media_export_linux.cpp, pure C++20 + zlib +
/// libjpeg-turbo, zero Apple framework): `export_image_media_engine` writes PNG8/PNG16
/// (direct zlib, iCCP + eXIf chunks) and JPEG (`tjCompress2`, APP1 EXIF + APP2 ICC).
/// TIFF8, TIFF16, HEIF_HW, the ISO 21496-1 gain map and PQ10 don't have a Linux container
/// encoder yet, so they fail with an explicit `UNSUPPORTED_EXPORT_FORMAT` error instead
/// of silently writing a different format.
ExportFormat detect_export_format(const std::string& path, int bpp_hint = 16);

}  // namespace bt
