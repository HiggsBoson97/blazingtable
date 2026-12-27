#pragma once

// Studio Kernel — content-addressed, immutable grade graph.
//
// Design rules (Stage 1, non-negotiable):
//   * Everything that defines the *image* lives in this file and is encoded with
//     ONE canonical binary writer (explicit little-endian integers, length
//     prefixed strings, IEEE-754 float32 bit patterns, explicit parameter order,
//     no default elision). The canonical bytes are hashed with SHA-256
//     (Apple CommonCrypto) so hashes are deterministic across runs, processes,
//     and machines.
//   * float32 normalization: -0.0f is folded to +0.0f; NaN and Inf are
//     rejected (fail loud, never silently coerced).
//   * OutputSpec (render target) and ViewOptions (display-only) are NOT part of
//     the grade graph or commit hashes. They are hashed on their own so a
//     viewport setting can never invalidate a render cache or a grade identity.
//   * This header/impl MUST NOT depend on the .btgrade codec or the module
//     catalog. Serialization lives strictly at the boundary (btgrade_boundary.h).

#include <array>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace bt {
namespace studio {

// Bumped whenever the canonical encoding changes in a way that must invalidate
// previously stored object hashes.
// v2 adds the parametric mask `feather` / `blur` radii to the wire encoding.
// v3 adds `mask.space` ("upright"|"sensor") and `mask.ai.prompt` to the wire encoding.
/// P19 Track B adds no wire fields: multi-instance layer nodes are already canonical
/// (op + instance + multi_name + sorted params + mask), so kGradeSchemaVersion stays 3
/// and every previously stored graph hash remains valid.
// The wire format is length-free, so the version MUST be bumped whenever fields change.
constexpr int32_t kGradeSchemaVersion = 3;
constexpr int32_t kCommitSchemaVersion = 1;

// ---------------------------------------------------------------------------
// SHA-256 helpers (Apple CommonCrypto, zero new dependencies)
// ---------------------------------------------------------------------------
std::string sha256_hex(const void* data, size_t size);
std::string sha256_hex(const std::vector<uint8_t>& bytes);
std::string sha256_hex(const std::string& bytes);

// ---------------------------------------------------------------------------
// Scalar parameter values
// ---------------------------------------------------------------------------
enum class ParamKind : uint8_t {
  Float32 = 0,
  Int32 = 1,
  Bool = 2,
  String = 3,
};

struct GradeParamValue {
  std::string key;                                 // explicit ordering, no elision
  ParamKind kind = ParamKind::Float32;
  std::vector<float> floats;                       // Float32 (1..n)
  std::vector<int32_t> ints;                       // Int32 (1..n)
  bool boolean = false;                            // Bool
  std::string str;                                 // String

  static GradeParamValue f32(std::string key, float v);
  static GradeParamValue f32(std::string key, std::vector<float> v);
  static GradeParamValue i32(std::string key, int32_t v);
  static GradeParamValue i32(std::string key, std::vector<int32_t> v);
  static GradeParamValue boolean_of(std::string key, bool v);
  static GradeParamValue string_of(std::string key, std::string v);
};

// ---------------------------------------------------------------------------
// Masks (preserves authored coordinate space: "upright" or "sensor")
// ---------------------------------------------------------------------------
enum class MaskShapeKind : uint8_t {
  Ellipse = 0,
  Circle = 1,
  Gradient = 2,
  Brush = 3,
  Path = 4,
};

struct GradeMaskShape {
  MaskShapeKind kind = MaskShapeKind::Ellipse;
  int32_t form_id = 0;
  float cx = 0.5f;
  float cy = 0.5f;
  float rx = 0.25f;
  float ry = 0.25f;
  float rotation = 0.0f;  // radians
  float feather = 0.08f;
  float opacity = 1.0f;
  uint32_t state = 1u | 2u;  // MASK_STATE_USE | MASK_STATE_SHOW
  bool invert = false;
  std::vector<float> points;  // packed (x, y) sensor-space vertices
};

// Parametric (blendif) channels: gray, red, green, blue, Jz, Cz, hz (16 slots).
struct GradeParametricMask {
  bool enabled = false;
  uint32_t blendif = 0;
  std::array<float, 64> channels{};  // 16 * (min, low, high, max)
  std::array<float, 16> boost{};
  // blend vector v14 `feathering_radius` / `blur_radius`, in pixels. They
  // are the only spatial refinement a parametric (blendif) mask has: without them
  // a narrow luminance ramp posterizes into hard bands instead of feathering.
  float feather = 0.0f;
  float blur = 0.0f;
};

struct GradeRasterMask {
  bool enabled = false;
  std::string source;  // e.g. "rasterfile"
  int32_t instance = 0;
  int32_t id = 0;
  bool invert = false;
};

struct GradeAiMask {
  bool enabled = false;
  std::string mode = "subject";  // one of kSupportedAiModes (core/types.h)
  std::string prompt;            // required for mode == "text"; optional hint otherwise
  float feather = 0.02f;
  bool invert = false;
  std::vector<std::array<float, 2>> points;
  std::vector<int32_t> point_labels;
  bool has_box = false;
  std::array<float, 4> box{{0.0f, 0.0f, 1.0f, 1.0f}};
};

struct GradeMask {
  bool enabled = false;
  std::string space = "upright";  // "upright" or "sensor"
  float opacity = 100.0f;  // percent scale
  bool invert = false;
  std::string combine = "exclusive";  // exclusive | inclusive
  std::string blend_mode = "normal";
  std::vector<GradeMaskShape> shapes;
  GradeParametricMask parametric;
  GradeRasterMask raster;
  GradeAiMask ai;
};

// Blend parameters for a node (the blend-vector subset the kernel evaluates).
struct GradeBlend {
  bool enabled = false;
  float opacity = 100.0f;
  std::string blend_mode = "normal";
  float parameter = 0.0f;
  uint32_t mask_combine = 0;
  int32_t blend_cst = 4;  // DEVELOP_BLEND_CS_RGB_SCENE
};

// ---------------------------------------------------------------------------
// Node / graph
// ---------------------------------------------------------------------------
struct GradeNode {
  std::string op;  // catalog operation name (exposure, agx, ...)
  int32_t instance = 0;
  std::string multi_name;
  bool enabled = true;
  std::vector<GradeParamValue> params;  // explicit order, never elided
  std::optional<GradeMask> mask;
  GradeBlend blend;

  // Studio-only nodes (op prefix "studio_") are never representable in .btgrade.
  bool is_studio_only() const { return op.rfind("studio_", 0) == 0; }
};

struct SourceRef {
  std::string kind = "raw";  // raw | rgb | synthetic
  std::string identity;      // path-free content identity (sensor fingerprint)
  uint32_t width = 0;
  uint32_t height = 0;
  int32_t exif_orientation = 1;
  std::array<float, 9> cam_to_rec2020{{1, 0, 0, 0, 1, 0, 0, 0, 1}};
  std::string camera_make;
  std::string camera_model;
};

struct GradeGraph {
  int32_t schema_version = kGradeSchemaVersion;
  SourceRef source;
  std::vector<GradeNode> nodes;
};

// ---------------------------------------------------------------------------
// Commit / actor
// ---------------------------------------------------------------------------
struct ActorInfo {
  std::string kind = "human";  // human | agent | system
  std::string id;
  std::string model;  // AI model id when kind == "agent"
};

struct GradeCommit {
  int32_t schema_version = kCommitSchemaVersion;
  std::string graph_hash;  // content address of the GradeGraph object
  std::vector<std::string> parents;
  ActorInfo actor;
  std::string message;
  std::string timestamp_utc;  // ISO-8601 Z, supplied by the caller (deterministic)
  std::string change_summary;
};

// ---------------------------------------------------------------------------
// Render target + display state (NEVER part of grade/commit hashes)
// ---------------------------------------------------------------------------
enum class OutputFormat : uint8_t {
  Png = 0,
  Tiff = 1,
  Jpeg = 2,
  Heic = 3,
  None = 4,
};

struct OutputSpec {
  std::string color_space = "srgb";
  int32_t bit_depth = 16;
  uint32_t width = 0;
  uint32_t height = 0;
  bool has_roi = false;
  std::array<float, 4> roi{{0.0f, 0.0f, 1.0f, 1.0f}};
  OutputFormat format = OutputFormat::Png;
  int32_t quality = 95;
  std::string icc_path;
};

struct ViewOptions {
  bool edr = false;
  bool zebras = false;
  bool soft_proof = false;
  std::string soft_proof_profile;
  float exposure_boost = 0.0f;
  float zoom = 1.0f;
  // P18 Track C — display-only ICC soft-proofing + out-of-gamut warning overlay.
  bool gamut_warning = false;
  std::string soft_proof_icc_path;
};

// ---------------------------------------------------------------------------
// Canonical encoding / hashing
// ---------------------------------------------------------------------------
// Canonical bytes of a single value (node, mask, graph, commit, ...).
bool encode_node(const GradeNode& node, std::vector<uint8_t>& out, std::string& err);
bool encode_graph(const GradeGraph& graph, std::vector<uint8_t>& out, std::string& err);
bool encode_commit(const GradeCommit& commit, std::vector<uint8_t>& out, std::string& err);
bool encode_output_spec(const OutputSpec& spec, std::vector<uint8_t>& out, std::string& err);
bool encode_view_options(const ViewOptions& view, std::vector<uint8_t>& out, std::string& err);

// Decoders (used by the object store round-trip and by the ledger tests).
bool decode_graph(const std::vector<uint8_t>& bytes, GradeGraph& out, std::string& err);
bool decode_commit(const std::vector<uint8_t>& bytes, GradeCommit& out, std::string& err);

// Content addresses.
bool node_hash(const GradeNode& node, std::string& out_hash, std::string& err);
bool graph_hash(const GradeGraph& graph, std::string& out_hash, std::string& err);
bool commit_hash(const GradeCommit& commit, std::string& out_hash, std::string& err);
bool output_spec_hash(const OutputSpec& spec, std::string& out_hash, std::string& err);
bool view_options_hash(const ViewOptions& view, std::string& out_hash, std::string& err);

// Validation (NaN / Inf rejection; -0 -> +0 folding is applied on encode).
bool validate_graph(const GradeGraph& graph, std::string& err);

// Applies the float32 normalization rule (-0.0f -> +0.0f) in place.
GradeGraph normalize_graph(GradeGraph graph);

// Canonical parameter order for a node: sorted by key, insertion order kept on
// ties. Shared by the binary hash encoder and every JSON emitter (edit-spec and
// `.btgrade`), so hashing a graph never depends on the order parameters were
// pushed in and a document round-trip is byte-stable.
std::vector<const GradeParamValue*> canonical_params(const GradeNode& node);

/// Canonical identity key of a node instance ("op#instance"): the unique identity
/// multi-instance layer stacks rely on for change reporting and validation.
std::string node_instance_key(const GradeNode& node);

// Sorted list of changed operation names between two graphs ("exposure#0" form).
std::vector<std::string> changed_ops(const GradeGraph& before, const GradeGraph& after);

// Small helpers shared by the store / ledger.
std::string to_hex(const std::vector<uint8_t>& bytes);
std::string utc_now_iso8601();

}  // namespace studio
}  // namespace bt
