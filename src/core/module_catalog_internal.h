#pragma once

/// Blazingtable — private header shared by the `module_catalog_*.cpp` translation
/// units. The published contract lives in `core/module_catalog.h`; this header only
/// shares the canonical OpSpec table, the IEEE-754-safe numeric helpers and the
/// mask / PipeState codec between the split units. `engine_op_catalog()` in
/// `module_catalog.cpp` stays the ONE registry: `module_catalog_ops.cpp` builds the
/// spec table and every lookup goes through that registry.

#include "core/module_catalog.h"
#include "core/json.h"

#include <cstddef>
#include <cstdint>
#include <sstream>
#include <string>
#include <vector>

namespace bt {
namespace mc_detail {

/// P18 Track A — RetouchSpots carries the structured `retouch.spots` array
/// ([{kind, x, y, src_x, src_y, radius, feather, opacity, space}, ...]); every
/// other kind is a scalar or a fixed-count array.
enum class ParamKind { Float, Int, UInt, Bool, String, Points, RetouchSpots };

struct ParamSpec {
  const char* key;
  ParamKind kind;
  int count = 1;
  double def = 0.0;
  void* (*at)(PipeState&) = nullptr;
  std::vector<int> values = {};
  const char* alias = nullptr;
  /// native_only: the field is carried through the grade graph and the .btgrade
  /// sidecar field-for-field, but no Metal uniform consumes it yet. It is
  /// therefore NOT part of the published rendered contract (schema / describe):
  /// advertising a parameter that cannot change a pixel would be a lie.
  bool native_only = false;
  bool optional = false;
  const char* effect = "pixels";
  /// Closed string enum (e.g. ai_mask.mode, rasterfile.space). Empty == any string.
  std::vector<std::string> allowed = {};
  bool strict_bool = false;
  /// Backward alias target (e.g. colorequal scalar `sat_red` -> `sat[0]`).
  std::string alias_of = {};
};

struct OpSpec {
  const char* op;
  bool* (*enabled)(PipeState&);
  ModuleMask* (*mask)(PipeState&);
  std::vector<ParamSpec> params;
  /// custom_lowering: op uses non-trivial PipeState layout/units (multi-instance
  /// vectors, temperature G-ratio, rasterfiles, ai_mask, rgblevels[3], colorequal
  /// per-band scalar aliases). Simple ops lower and emit purely from OpSpec.
  bool custom_lowering = false;
  /// -1 inherits (mask != nullptr); 0/1 overrides catalog metadata flag.
  int schema_mask = -1;
  const char* normalized = nullptr;
};

bool multi_instance_op(const std::string& op);
const char* engine_param_type(ParamKind k);
uint32_t fp_bits(float v);
uint64_t fp_bits(double v);
bool fp_bits_finite(float v);
bool fp_bits_finite(double v);
bool fp_bits_nan(double v);
extern bool g_emit_nonfinite_seen;
extern std::string g_emit_nonfinite_detail;
void note_nonfinite_emit(const char* what, double v);
float finite_or(float v, const char* what = "value");
void emit_json_number(std::ostringstream& os, float v, const char* what = "value");
void emit_json_number(std::ostringstream& os, int64_t v);
const char* blend_mode_name(uint32_t bm);
const char* mask_shape_op_name(uint32_t state);
void emit_mask_json(std::ostringstream& os, const ModuleMask& m);
bool mask_is_meaningful(const ModuleMask& m);
void parse_json_mask(const JsonVal& jmask,
                     int32_t exif_orient,
                     ModuleMask& out,
                     std::vector<DiagnosticIssue>& diags,
                     const std::string& ptr,
                     bool transform_to_sensor,
                     const std::string& op = "",
                     int32_t inst = 0);
void emit_retouch_spots_json(std::ostringstream& os, const std::vector<RetouchSpot>& spots);
int64_t canonical_enum(const ParamSpec& p, int64_t v);
void emit_param_value(std::ostringstream& os, const ParamSpec& p, const void* src, int idx);
void emit_mask_for(std::ostringstream& os, const OpSpec& spec, PipeState& st);
void emit_spec_params(std::ostringstream& os, const OpSpec& spec, PipeState& st,
                      bool include_native_only = false);
void emit_op_spec_json(std::ostringstream& os, const OpSpec& spec, PipeState& st,
                       bool include_native_only = false);
std::vector<std::string> ai_mode_enum();
extern const char* const kColorEqualNames[8];
std::vector<OpSpec> build_all_op_specs();
const std::vector<OpSpec>& op_specs();
const OpSpec* find_op_spec(const std::string& op);
bool op_accepts_key(const std::string& op, const std::string& key);
bool json_matches_kind(const JsonVal& v, ParamKind kind, bool strict_bool = false);
bool number_is_float_representable(double v);
bool number_is_int_representable(double v, bool is_unsigned);
bool number_fits_kind(double v, ParamKind kind);
std::string number_convert_error(const std::string& key, double v, ParamKind kind);
void assign_param(const ParamSpec& p, void* dst, int idx, double v);
bool retouch_spot_kind_ok(const std::string& k);
bool retouch_spot_space_ok(const std::string& s);
bool retouch_spot_scalar(const JsonVal& e, const char* key, float def, float lo, float hi,
                         bool lo_open, const std::string& op, int32_t inst,
                         const std::string& ptr, std::vector<DiagnosticIssue>& diags,
                         float& out);
void parse_retouch_spots(const OpSpec& spec, const JsonVal& v, int32_t inst,
                         const std::string& kp, std::vector<RetouchSpot>& out,
                         std::vector<DiagnosticIssue>& diags);
void apply_op_spec(const OpSpec& spec, PipeState& st, const JsonVal* params, int32_t inst,
                   const std::string& ptr);
bool is_blank_str(const std::string& s);
std::string format_hz_range_error(const char* field, double v);
bool valid_exemplar_box(const float box[4]);
void add_mask_diag(std::vector<DiagnosticIssue>& diags,
                   const std::string& code,
                   const std::string& op,
                   int32_t inst,
                   const std::string& ptr,
                   const std::string& msg);
bool validate_mask_json_impl(const JsonVal& jmask,
                             std::vector<DiagnosticIssue>& diags,
                             const std::string& ptr,
                             const std::string& op,
                             int32_t inst);
void add_param_diag(std::vector<DiagnosticIssue>& diags, const std::string& code, const std::string& op,
                    int32_t inst, const std::string& ptr, const std::string& msg);
void flatten_points(const JsonVal& arr, std::vector<float>& out);
void flatten_retouch_spots(const JsonVal& arr, std::vector<float>& out);
DeclarativeParam declarative_param_from_json(const EngineOpMeta* meta, const std::string& key,
                                             const JsonVal& v);
bool parse_strict_csv_floats(const std::string& s,
                             size_t expected_count,
                             std::vector<float>& out);
const ParamSpec* find_param_spec(const OpSpec& spec, const std::string& key);
void validate_op_aliases(const OpSpec& spec,
                         const JsonVal& params,
                         int32_t inst,
                         const std::string& ptr,
                         std::vector<DiagnosticIssue>& diags);
void validate_custom_params(const OpSpec& spec,
                            const JsonVal& params,
                            int32_t inst,
                            const std::string& ptr,
                            std::vector<DiagnosticIssue>& diags);
std::string json_string_array(const char* const* items, std::size_t count);

}  // namespace mc_detail
}  // namespace bt
