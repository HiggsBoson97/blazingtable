#pragma once

/// Blazingtable — portable `.xmp` sidecar codec (P21 Wave 1).
///
/// A pure C++17 hand-written XMP packet codec: zero third-party XML libraries,
/// zero external editor libraries, zero sidecar-converter dependencies. It emits
/// the standard Adobe XMP packet shape (`x:xmpmeta` / `rdf:RDF` /
/// `rdf:Description`) using the namespaces Lightroom/Bridge, Camera Raw, Capture
/// One and Aftershoot read:
///
///   xmp:Rating        0..5 stars, "-1" for rejected (Adobe's convention)
///   xmp:Label         "Red" | "Yellow" | "Green" | "Blue" | "Purple"
///   bt:PickFlag       "pick" | "reject" | "unflagged"  (xmlns:bt, Blazingtable only)
///   dc:subject        <rdf:Bag><rdf:li>keyword</rdf:li></rdf:Bag>
///   crs:Exposure2012, crs:WhiteBalance, crs:Temperature, crs:Tint,
///   crs:HasCrop, crs:CropTop/Left/Bottom/Right, crs:CropAngle
///
/// `.btgrade` stays the authoritative grade sidecar (full op graph, ledger,
/// masks). The XMP packet carries the portable subset: cull metadata plus the
/// develop fields above. It never replaces `.btgrade` and never encodes the op
/// array.
///
/// Safety: DOCTYPE/ENTITY declarations (XXE) are rejected outright, tag depth is
/// bounded, entity decoding accepts only the five predefined entities and numeric
/// character references, every number is parsed strictly and must be finite.

#include "core/types.h"

#include <string>
#include <vector>

namespace bt {

constexpr const char* kXmpSidecarExtension = ".xmp";
constexpr const char* kXmpBlazingtableNamespace = "https://blazingtable.app/ns/1.0/";

/// Bounds enforced identically on serialize and parse.
constexpr int kXmpRatingMin = 0;
constexpr int kXmpRatingMax = 5;
constexpr float kXmpExposureEvMin = -16.0f;
constexpr float kXmpExposureEvMax = 16.0f;
constexpr float kXmpTemperatureKMin = 1500.0f;
constexpr float kXmpTemperatureKMax = 50000.0f;
constexpr float kXmpTintMin = -150.0f;
constexpr float kXmpTintMax = 150.0f;
constexpr float kXmpCropAngleMin = -45.0f;
constexpr float kXmpCropAngleMax = 45.0f;

struct XmpSidecarData {
  /// ---- cull metadata (portfolio / cull / sync) ------------------------------
  int rating = 0;              // 0..5 stars; `pick_flag == "reject"` is written as xmp:Rating="-1"
  std::string label;           // "" | "Red" | "Yellow" | "Green" | "Blue" | "Purple"
  std::string pick_flag = "unflagged";  // "pick" | "reject" | "unflagged"
  std::vector<std::string> keywords;    // dc:subject bag, order preserved

  /// ---- crs: develop fields (has_* so an unset field is never fabricated) -----
  bool has_exposure = false;
  float exposure_ev = 0.0f;    // crs:Exposure2012 [-16, 16]

  bool has_white_balance = false;
  std::string white_balance;   // crs:WhiteBalance: "As Shot" | "Auto" | "Custom"

  bool has_temperature = false;
  float temperature_kelvin = 0.0f;  // crs:Temperature [1500, 50000]

  bool has_tint = false;
  float tint = 0.0f;           // crs:Tint [-150, 150]

  bool has_crop = false;
  float crop_top = 0.0f;       // crs:CropTop    [0, 1]
  float crop_left = 0.0f;      // crs:CropLeft   [0, 1]
  float crop_bottom = 1.0f;    // crs:CropBottom [0, 1]
  float crop_right = 1.0f;     // crs:CropRight  [0, 1]

  bool has_crop_angle = false;
  float crop_angle_deg = 0.0f;  // crs:CropAngle [-45, 45]
};

/// `"XMP_CODE: detail"` — the error-prefix shape every function below returns.
std::string format_xmp_error(const char* code, const std::string& detail);

/// Validates every bounded field. On failure `err` carries the `XMP_*` code
/// (`XMP_RATING_RANGE`, `XMP_LABEL_INVALID`, `XMP_PICK_FLAG_INVALID`,
/// `XMP_EXPOSURE_RANGE`, `XMP_WHITE_BALANCE_INVALID`, `XMP_TEMPERATURE_RANGE`,
/// `XMP_TINT_RANGE`, `XMP_CROP_RANGE`, `XMP_CROP_BOUNDS`, `XMP_CROP_ANGLE_RANGE`,
/// `XMP_NON_FINITE`).
bool validate_xmp_data(const XmpSidecarData& data, std::string& err);

/// Serializes a complete XMP packet. Returns an empty string when `data` fails
/// validation, so an invalid packet can never be emitted.
std::string serialize_xmp_packet(const XmpSidecarData& data);

/// Strict parse. Rejects XXE/DOCTYPE, malformed or unbalanced XML, unknown
/// entities, non-finite numbers and out-of-range values; `out` is only assigned
/// on success. Unknown elements/attributes (other editors' namespaces) are
/// ignored, not preserved.
bool parse_xmp_packet(const std::string& xml, XmpSidecarData& out, std::string& err);

/// Atomic write: temp file next to `path`, then rename. An existing file at
/// `path` is never truncated on a failure path.
bool write_xmp_file(const std::string& path, const XmpSidecarData& data, std::string& err);

/// Reads and parses `path`. Bounded at 4 MiB.
bool load_xmp_file(const std::string& path, XmpSidecarData& out, std::string& err);

/// Bridge to the engine pipe state (Wave 2 CLI/app integration).
///
/// Mapping (only what the pipe actually stores — nothing is invented):
///   exposure     <-> st.exposure.enabled / st.exposure.ev
///   white balance -> st.temperature.enabled / st.temperature.override_wb
///                    ("Custom" == override_wb, "As Shot"/"Auto" == camera as-shot)
///   crop         <-> st.crop.enabled, cx=left, cy=top, cw=right, ch=bottom
///   crop angle   <-> st.ashift.rotation (degrees; enabled only for a non-zero angle)
///   rating/label/pick_flag/keywords <- `metadata_opt` (cull metadata is not part
///                    of PipeState; passing nullptr leaves them at their defaults)
///
/// `crs:Temperature` / `crs:Tint` round-trip inside the packet but are NOT
/// pushed into `TemperatureParams.mul`: turning a kelvin/tint pair into
/// multipliers needs the source camera's as-shot multipliers
/// (`RawImageInfo.wb_mul`), which a PipeState does not carry. The caller that has
/// the raw info resolves that (Wave 2 CLI).
XmpSidecarData xmp_from_pipe_state(const PipeState& st, const XmpSidecarData* metadata_opt = nullptr);

/// Applies the validated develop fields to `st`. Unset (`has_*` false) fields
/// leave the pipe untouched; non-finite or out-of-range values are ignored
/// rather than written through. Returns `true` when at least one op field was
/// applied.
bool apply_xmp_to_pipe_state(const XmpSidecarData& xmp, PipeState& st);

}  // namespace bt
