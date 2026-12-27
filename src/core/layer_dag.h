#pragma once

/// P19 Track B — Unlimited Multi-Instance Compiled Layer DAG (core model).
///
/// One typed LayerInstance carries a single ordered grading layer over the
/// catalog's multi-instance grading operations:
///   exposure, colorbalancergb, toneequal, curves, colorslice,
///   skinuniformity, channelmixerrgb, colorequal, lut3d.
///
/// The DAG helpers below own:
///   * canonical parameter normalization + sorting (independent of JSON key
///     insertion order, -0.0f folded to +0.0f),
///   * canonical digest of the whole ordered layer stack (order sensitive),
///   * validation (unknown op, non-finite floats, duplicate (op, priority)
///     pairs, invalid masks),
///   * GPU uniform packing into the shared `LayerGpuLayer` / `MaskEvalUniforms`
///     layout declared in `metal/gpu_uniforms.h`.
///
/// This header is included by `core/types.h` INSIDE `namespace bt`, after the
/// op parameter structs and `DiagnosticIssue`, because `PipeState` owns the
/// additive `std::vector<LayerInstance> layers`. Include `core/types.h`
/// (never this header alone) in translation units.

#include <cstdint>
#include <string>
#include <vector>

enum class LayerOpKind : uint8_t {
  Exposure = 0,
  ColorBalanceRGB = 1,
  ToneEqual = 2,
  Curves = 3,
  ColorSlice = 4,
  SkinUniformity = 5,
  ChannelMixer = 6,
  ColorEqual = 7,
  Lut3D = 8,
  Unknown = 0xFF,
};

/// One stacked grading layer: canonical op name, instance metadata, the typed
/// parameter block for its operation and its own ModuleMask.
struct LayerInstance {
  std::string op;
  LayerOpKind kind = LayerOpKind::Unknown;
  bool enabled = true;
  int32_t priority = 0;
  std::string multi_name;
  ModuleMask mask;
  ExposureParams exposure;
  ColorBalanceRGBParams colorbalancergb;
  ToneEqualParams toneequal;
  CurvesParams curves;
  ColorSliceParams colorslice;
  SkinUniformityParams skinuniformity;
  ChannelMixerRGBParams channelmixer;
  ColorEqualParams colorequal;
  Lut3DParams lut3d;

  bool is_valid() const { return kind != LayerOpKind::Unknown; }
};

/// Catalog multi-instance grading ops that the compiled layer DAG supports.
bool layer_dag_op_supported(const std::string& op);
const std::vector<std::string>& layer_dag_supported_ops();
LayerOpKind layer_dag_op_kind(const std::string& op);
const char* layer_dag_op_name(LayerOpKind kind);

/// Layer factories: copy the typed parameter block, stamp the canonical op name
/// and kind, and lift the op's ModuleMask onto the LayerInstance.
LayerInstance layer_instance_from_exposure(const ExposureParams& p);
LayerInstance layer_instance_from_colorbalancergb(const ColorBalanceRGBParams& p);
LayerInstance layer_instance_from_toneequal(const ToneEqualParams& p);
LayerInstance layer_instance_from_curves(const CurvesParams& p);
LayerInstance layer_instance_from_colorslice(const ColorSliceParams& p);
LayerInstance layer_instance_from_skinuniformity(const SkinUniformityParams& p);
LayerInstance layer_instance_from_channelmixer(const ChannelMixerRGBParams& p);
LayerInstance layer_instance_from_colorequal(const ColorEqualParams& p);
LayerInstance layer_instance_from_lut3d(const Lut3DParams& p);

/// The layer's authoritative mask (also mirrored into the op parameter block's
/// own `.mask` member when a typed struct is materialised).
const ModuleMask& layer_module_mask(const LayerInstance& layer);
ModuleMask& layer_module_mask(LayerInstance& layer);

/// Canonical scalar parameter view (sorted by key, floats normalized).
struct LayerParamScalar {
  enum class Kind : uint8_t { Float, Int, Bool, String } kind = Kind::Float;
  std::string key;
  std::vector<float> floats;
  std::vector<int32_t> ints;
  bool boolean = false;
  std::string str;
};

std::vector<LayerParamScalar> layer_canonical_params(const LayerInstance& layer);

/// Canonical JSON text of a single layer (sorted keys, fixed key order for the
/// structural fields, `-0` folded) and of the ordered stack.
std::string layer_instance_canonical_json(const LayerInstance& layer);
std::string layer_dag_canonical_json(const std::vector<LayerInstance>& layers);

/// Deterministic 64-bit FNV-1a content hash of the canonical layer stack text
/// (16 lowercase hex chars). Invariant across parameter insertion order, order
/// sensitive across layers.
std::string layer_dag_content_hash(const std::vector<LayerInstance>& layers);

/// DAG validation. Appends error diagnostics for: unknown op, non-finite
/// float32 in any parameter or mask field, duplicate (op, priority) pair,
/// duplicate priority inside the same op, malformed masks (space/combine/blend
/// mode/AI mode/exemplar box) and invalid curve/LUT geometry.
bool layer_dag_validate(const std::vector<LayerInstance>& layers,
                        std::vector<DiagnosticIssue>& diags);
bool layer_dag_validate_err(const std::vector<LayerInstance>& layers, std::string& err);

/// Mask helpers shared with the renderer's fast-path decision.
bool layer_dag_mask_active(const ModuleMask& m);
bool layer_dag_mask_needs_pixels(const ModuleMask& m);

/// Context for GPU packing (working geometry that mask evaluation depends on).
struct LayerDagPackContext {
  uint32_t width = 0;
  uint32_t height = 0;
  uint32_t flip_mode = 0;
  float crop_cx = 0.0f;
  float crop_cy = 0.0f;
  float crop_cw = 1.0f;
  float crop_ch = 1.0f;
};

/// Result of packing a layer stack into the kernel-ready uniform arrays. Vectors
/// are aligned by layer index; lut3d layers carry `op == LAYER_OP_LUT3D`.
struct LayerDagPacked {
  std::vector<LayerGpuLayer> layers;
  std::vector<MaskEvalUniforms> masks;
  std::vector<MaskShapeF32> shapes;
  std::vector<float> vertices;
  std::vector<float> curve_luts;
  std::vector<float> shape_aux;
  std::vector<int32_t> source_index;
};

/// Pack the enabled layers in authored order into GPU uniforms. Returns false
/// only on an unsupported op or non-finite parameter (validation already ran).
bool layer_dag_pack_gpu(const std::vector<LayerInstance>& layers,
                        const LayerDagPackContext& ctx,
                        LayerDagPacked& out,
                        std::string& err);

