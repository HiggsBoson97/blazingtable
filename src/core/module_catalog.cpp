#include "core/module_catalog_internal.h"

#include <cstdint>
#include <sstream>
#include <string>
#include <vector>

namespace bt {
namespace mc_detail {

/// Operations PipeState can instantiate more than once (dedicated instance
/// vectors in the pipeline state). One authority for the CLI, the agent RPC and
/// the Studio kernel.

bool multi_instance_op(const std::string& op) {
  if (op == "exposure" || op == "colorbalancergb" || op == "rasterfile" || op == "toneequal") return true;
  return layer_dag_op_supported(op);
}

const char* engine_param_type(ParamKind k) {
  switch (k) {
    case ParamKind::Float: return "number";
    case ParamKind::Bool: return "boolean";
    case ParamKind::String: return "string";
    case ParamKind::Points: return "points";
    /// P18 Track A — structured retouch spot list.
    case ParamKind::RetouchSpots: return "spots";
    case ParamKind::Int:
    case ParamKind::UInt: return "integer";
  }
  return "number";
}

}  // namespace mc_detail

using namespace mc_detail;

/// Public engine op/param catalog — one table for --print-schema,
/// lower_edit_spec, Studio Kernel and the desktop GUI.

const std::vector<EngineOpMeta>& engine_op_catalog() {
  static const std::vector<EngineOpMeta> catalog = [] {
    std::vector<EngineOpMeta> out;
    out.reserve(op_specs().size());
    for (const auto& spec : op_specs()) {
      EngineOpMeta m;
      m.op = spec.op;
      m.mask = (spec.schema_mask >= 0) ? (spec.schema_mask != 0) : (spec.mask != nullptr);
      m.multi_instance = multi_instance_op(m.op);
      if (spec.normalized) m.normalized = spec.normalized;
      for (const auto& p : spec.params) {
        EngineParamMeta pm;
        pm.key = p.key;
        pm.type = engine_param_type(p.kind);
        pm.count = p.count;
        for (int v : p.values) pm.values.push_back(v);
        pm.native_only = p.native_only;
        pm.optional = p.optional;
        pm.effect = p.native_only ? "carried" : p.effect;
        pm.allowed = p.allowed;
        if (!p.alias_of.empty()) {
          pm.alias_of = p.alias_of;
        } else if (p.kind == ParamKind::Float || p.kind == ParamKind::Int ||
                   p.kind == ParamKind::UInt || p.kind == ParamKind::Bool) {
          pm.default_value = p.def;
          pm.has_default = true;
        }
        /// A ParamSpec alias ("gray" -> grey_source, "ev" -> exposure) is published
        /// as its own entry pointing at the canonical key.
        const char* alias = p.alias;
        const EngineParamMeta canonical = pm;
        m.params.push_back(std::move(pm));
        if (alias != nullptr) {
          EngineParamMeta am = canonical;
          am.key = alias;
          am.alias_of = canonical.key;
          am.has_default = false;
          m.params.push_back(std::move(am));
        }
      }
      out.push_back(std::move(m));
    }
    return out;
  }();
  return catalog;
}

const EngineOpMeta* find_engine_op(const std::string& op) {
  /// 'cacorrect' is the historical alias of the same module.
  const std::string name = (op == "cacorrect") ? "cacorrectrgb" : op;
  for (const auto& m : engine_op_catalog()) {
    if (m.op == name) return &m;
  }
  return nullptr;
}

bool engine_op_known(const std::string& op) { return find_engine_op(op) != nullptr; }

bool engine_applies_op(const std::string& op) {
  if (find_engine_op(op) != nullptr) return true;
  /// Baseline modules are applied by the raw loader / colour pipeline rather than
  /// by a parameterized IOP, so they are not part of the op catalog but are still
  /// fully executed: rawprepare (levels + crop), demosaic (RCD / EXIF geometry),
  /// colorin / colorout (ICC in/out), gamma (display curve) and highlights.
  return op == "rawprepare" || op == "demosaic" || op == "colorin" || op == "colorout" ||
         op == "gamma" || op == "highlights" || op == "flip" || op == "crop" ||
         op == "temperature" || op == "mask_manager" || op == "finalscale";
}

const EngineParamMeta* find_engine_op_param(const EngineOpMeta& op, const std::string& key,
                                            int32_t* index) {
  if (index) *index = -1;
  for (const auto& p : op.params) {
    if (p.key == key) return &p;
  }
  for (const auto& p : op.params) {
    if (p.alias_of.empty() || p.alias_of != key) continue;
    return &p;
  }
  /// Array-slot aliases ("sat_red" -> "sat[0]"): the metadata lives on the
  /// canonical array parameter, the index names the slot the alias writes to.
  for (const auto& p : op.params) {
    for (size_t i = 0; i < p.alias_of.size(); ++i) {
      if (p.alias_of[i] != '[') continue;
      const std::string base = p.alias_of.substr(0, i);
      if (base != key) continue;
      const int32_t slot = std::atoi(p.alias_of.c_str() + i + 1);
      const EngineParamMeta* arr = find_engine_op_param(op, base);
      if (!arr) return nullptr;
      if (index) *index = slot;
      return arr;
    }
  }
  return nullptr;
}

std::vector<std::string> engine_multi_instance_ops() {
  std::vector<std::string> out;
  for (const auto& m : engine_op_catalog()) {
    if (m.multi_instance) out.push_back(m.op);
  }
  return out;
}

}  // namespace bt
