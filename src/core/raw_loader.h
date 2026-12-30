#pragma once

#include "core/types.h"
#include <cstddef>
#include <string>
#include <vector>

#ifdef __OBJC__
#import <Metal/Metal.h>
#endif

namespace bt {

// Multi-backend RAW decoding ladder (LibRaw -> Apple CoreImage CIRAWFilter ->
// ImageIO RGB for genuine RGB containers). Every failure is typed: callers get
// a `DecodeDiagnostic` they can surface verbatim in JSON / RPC / logs instead of
// a generic "unsupported file format".
enum class RawDecodeStatus {
  Ok = 0,
  FileNotFound,
  UnsupportedRawCompression,
  DecodeFailed,
};

enum class RawBackend {
  None = 0,
  LibRaw,
  CoreImageRaw,
  ImageIoRgb,
};

const char* raw_backend_name(RawBackend b);
// Same value, but the decode ladder's `None` (== total failure) is reported as
// "failed", so JSON logs carry `libraw | ciraw | imageio-rgb | failed`.
const char* raw_backend_json_name(RawBackend b);
const char* raw_decode_status_name(RawDecodeStatus s);

struct DecodeDiagnostic {
  RawDecodeStatus status = RawDecodeStatus::Ok;
  RawBackend backend = RawBackend::None;  // winning backend (None == failed)
  std::string code;                       // "OK" | "FILE_NOT_FOUND" | ...
  std::string make;
  std::string model;
  int64_t compression = -1;               // TIFF/ARW compression tag when readable
  std::string detail;                     // human-readable, metadata-aware
  std::vector<std::string> backend_attempts;

  bool ok() const { return status == RawDecodeStatus::Ok; }
  std::string message() const;  // "CODE: detail"
};

struct LoadedRaw {
  RawImageInfo info;
  DecodeDiagnostic diag;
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
// Loads RAW (LibRaw, with a CoreImage CIRAWFilter fallback) OR genuine RGB
// containers (HEIC/JPG/PNG/TIFF via Apple ImageIO) into a zero-copy
// MTLStorageModeShared buffer. `err` is the typed `out.diag.message()`; callers
// that need the structured failure read `out.diag`.
bool load_raw_zero_copy(id<MTLDevice> device,
                        const std::string& path,
                        LoadedRaw& out,
                        std::string& err);

/// Loads a RAW whose container bytes are already in DRAM (a batch read-ahead buffer)
/// instead of reading the file again. `bytes`/`size` are the whole container and must
/// stay valid for the duration of the call; `path` still identifies the frame for the
/// TIFF metadata scan, the RGB-container check and every diagnostic. When the in-memory
/// container cannot be decoded the exact on-disk ladder runs instead, so pixels and
/// error text are byte-identical to `load_raw_zero_copy`, only without the SSD read.
bool load_raw_zero_copy_from_memory(id<MTLDevice> device,
                                    const std::string& path,
                                    const void* bytes,
                                    size_t size,
                                    LoadedRaw& out,
                                    std::string& err);

/// True when `path` names a genuine RGB container (HEIC/JPG/PNG/TIFF/WebP) that
/// ImageIO decodes, i.e. a file the in-memory LibRaw path cannot consume.
bool raw_path_is_rgb_container(const std::string& path);

// Loads an external 16-bit/8-bit PNG or PFM raster mask for the `rasterfile` op.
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

#if !defined(__OBJC__)
/// Linux/portable host decode (P28-B2). Decodes `path` with the vendored static LibRaw
/// 0.23+ and fills `out` exactly as `load_raw_zero_copy` does, except the sensor
/// plane lives in a host allocation instead of a Metal buffer:
///
///   * `out.raw_buffer`           uint16_t[raw_width * raw_height], row-major sensor Bayer
///                               (or X-Trans) plane, no orientation applied.
///   * `loaded_raw_host_bytes()`  its size in bytes.
///   * ownership                   the CALLER owns it and must call
///                               `free_loaded_raw_host(out)` the moment the GPU upload
///                               is done. A 60 MP Bayer frame is 120 MiB, and the
///                               headless 14 GiB UMA host must never hold it twice.
///
/// `err` is the typed `out.diag.message()`; a failure is never a silent empty buffer.
bool load_raw_host(const std::string& path, LoadedRaw& out, std::string& err);

/// Releases `out.raw_buffer` and resets the pointer to nullptr. Idempotent.
void free_loaded_raw_host(LoadedRaw& out);

/// Byte size of `out.raw_buffer`, or 0 when nothing is loaded.
size_t loaded_raw_host_bytes(const LoadedRaw& out);
#endif

/// Validates an external raster mask file header/dimensions BEFORE GPU init (< 1 ms).
bool probe_raster_mask_dims(const std::string& path,
                            uint32_t& out_w,
                            uint32_t& out_h,
                            std::string& err);

// Engine-free, GPU-free diagnosis for a file no decoder accepted (used by
// `blazingtable cull` so an undecodable RAW is reported with the camera identity
// and compression tag instead of a generic message). Returns an empty string
// when the file carries no readable TIFF/EXIF identity at all, so the caller can
// keep its own message. Never throws and never allocates a sensor buffer.
//
//   "UNSUPPORTED_RAW_COMPRESSION: SONY ILCE-7M5 (compression 32766)"
std::string diagnose_raw_file(const std::string& path);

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
