#include "core/module_catalog_internal.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

namespace bt {
namespace mc_detail {

bool is_blank_str(const std::string& s) {
  for (unsigned char c : s) {
    if (!std::isspace(c)) return false;
  }
  return true;
}

std::string format_hz_range_error(const char* field, double v) {
  std::ostringstream os;
  os << "parametric.hz bounds must be normalized in [0.0, 1.0] (degrees / 360.0); got "
     << field << "=";
  if (!fp_bits_finite(v)) {
    os << "non-finite";
  } else {
    os << std::setprecision(6) << v;
    if (v > 1.0 && v <= 360.0) {
      os << " (for " << std::setprecision(6) << v << " deg use "
         << std::fixed << std::setprecision(4) << (v / 360.0) << ")";
    } else if (v > 360.0) {
      os << " (for X deg use X/360)";
    }
  }
  return os.str();
}

bool valid_exemplar_box(const float box[4]) {
  for (int i = 0; i < 4; ++i) {
    if (!fp_bits_finite(box[i])) return false;
  }
  return box[0] >= 0.0f && box[1] >= 0.0f && box[2] <= 1.0f && box[3] <= 1.0f &&
         box[2] > box[0] && box[3] > box[1];
}

void add_mask_diag(std::vector<DiagnosticIssue>& diags,
                   const std::string& code,
                   const std::string& op,
                   int32_t inst,
                   const std::string& ptr,
                   const std::string& msg) {
  DiagnosticIssue d;
  d.severity = "error";
  d.code = code;
  d.operation = op;
  d.instance = inst;
  d.json_pointer = ptr;
  d.message = msg;
  diags.push_back(std::move(d));
}

bool validate_mask_json_impl(const JsonVal& jmask,
                             std::vector<DiagnosticIssue>& diags,
                             const std::string& ptr,
                             const std::string& op,
                             int32_t inst) {
  const size_t start_diags = diags.size();
  auto fail_diag = [&](const std::string& code, const std::string& subptr, const std::string& msg) {
    add_mask_diag(diags, code, op, inst, subptr, msg);
  };
  auto check_finite_num = [&](const JsonVal& v, const std::string& subptr, const std::string& label) -> bool {
    const double max_f = double(std::numeric_limits<float>::max());
    if (!v.is_num() || !fp_bits_finite(v.num) || v.num < -max_f || v.num > max_f) {
      fail_diag("INVALID_MASK_NUMERIC", subptr, label + " must be a finite number");
      return false;
    }
    return true;
  };
  auto check_bool_or_num = [&](const JsonVal& v, const std::string& subptr, const std::string& label) {
    if (!v.is_bool() && !(v.is_num() && fp_bits_finite(v.num))) {
      fail_diag("INVALID_PARAM_VALUE", subptr, label + " must be a boolean");
    }
  };
  auto join_table = [](const char* const* items, std::size_t count) {
    std::string out;
    for (std::size_t i = 0; i < count; ++i) {
      if (i) out += ", ";
      out += items[i];
    }
    return out;
  };

  if (!jmask.is_obj()) {
    fail_diag("INVALID_PARAM_VALUE", ptr, "mask must be a JSON object");
    return false;
  }

  if (const JsonVal* ev = jmask.get("enabled")) {
    check_bool_or_num(*ev, ptr + "/enabled", "mask.enabled");
  }
  if (const JsonVal* iv = jmask.get("invert")) {
    check_bool_or_num(*iv, ptr + "/invert", "mask.invert");
  }
  if (const JsonVal* ov = jmask.get("opacity")) {
    check_finite_num(*ov, ptr + "/opacity", "mask.opacity");
  }
  if (const JsonVal* sp = jmask.get("space")) {
    if (!sp->is_str() || !is_supported_mask_space(sp->str)) {
      fail_diag("INVALID_PARAM_VALUE", ptr + "/space",
                "Parameter 'mask.space' must be 'upright' or 'sensor'");
    }
  }
  if (const JsonVal* cv = jmask.get("combine")) {
    if (!cv->is_str() || !is_supported_mask_combine(cv->str)) {
      const std::string got = cv->is_str() ? ("'" + cv->str + "'") : std::string("<non-string>");
      fail_diag("INVALID_MASK_COMBINE", ptr + "/combine",
                "Unsupported mask.combine " + got +
                    "; mask.combine must be 'exclusive' (intersect AI with drawn/parametric/raster masks) "
                    "or 'inclusive' (union). Hint: use mask.combine ('exclusive'|'inclusive') at the mask "
                    "level, and shapes[].op ('union'|'intersect'|'diff') to combine individual drawn shapes");
    }
  }
  if (const JsonVal* bmv = jmask.get("blend_mode")) {
    if (!bmv->is_str() || !is_supported_mask_blend_mode(bmv->str)) {
      const std::string got = bmv->is_str() ? ("'" + bmv->str + "'") : std::string("<non-string>");
      fail_diag("INVALID_MASK_BLEND_MODE", ptr + "/blend_mode",
                "Unsupported mask.blend_mode " + got + "; supported blend modes: " +
                    join_table(kSupportedMaskBlendModes, kSupportedMaskBlendModeCount));
    }
  }

  /// Drawn shapes
  if (const JsonVal* shapes = jmask.get("shapes")) {
    if (!shapes->is_arr()) {
      fail_diag("INVALID_MASK_SHAPE_TYPE", ptr + "/shapes", "mask.shapes must be an array of shape objects");
    } else {
      for (size_t i = 0; i < shapes->arr.size(); ++i) {
        const auto& js = shapes->arr[i];
        const std::string sptr = ptr + "/shapes/" + std::to_string(i);
        const std::string slabel = "mask.shapes[" + std::to_string(i) + "]";
        if (!js.is_obj()) {
          fail_diag("INVALID_MASK_SHAPE_TYPE", sptr, slabel + " must be an object");
          continue;
        }
        std::string shape_type = "ellipse";
        if (const JsonVal* tv = js.get("type")) {
          if (!tv->is_str()) {
            fail_diag("INVALID_MASK_SHAPE_TYPE", sptr + "/type",
                      slabel + ".type must be a string (supported: " +
                          join_table(kSupportedMaskShapeTypes, kSupportedMaskShapeTypeCount) + ")");
          } else if (!is_supported_mask_shape_type(tv->str)) {
            std::string msg = "Unsupported mask shape type '" + tv->str + "'; supported types: " +
                              join_table(kSupportedMaskShapeTypes, kSupportedMaskShapeTypeCount) + ".";
            if (tv->str == "box" || tv->str == "rect") {
              msg += " Hint: for a rectangular mask, use a 4-point 'path' shape: "
                     "{\"type\":\"path\",\"points\":[[x0,y0],[x1,y0],[x1,y1],[x0,y1]]}";
            }
            fail_diag("INVALID_MASK_SHAPE_TYPE", sptr + "/type", msg);
          } else {
            shape_type = tv->str;
          }
        }
        if (const JsonVal* sop = js.get("op")) {
          if (!sop->is_str() || !is_supported_mask_shape_op(sop->str)) {
            const std::string got = sop->is_str() ? ("'" + sop->str + "'") : std::string("<non-string>");
            fail_diag("INVALID_MASK_SHAPE_OP", sptr + "/op",
                      "Unsupported mask shape op " + got + "; supported shapes[].op values: " +
                          join_table(kSupportedMaskShapeOps, kSupportedMaskShapeOpCount));
          }
        }
        if (const JsonVal* siv = js.get("invert")) {
          check_bool_or_num(*siv, sptr + "/invert", slabel + ".invert");
        }
        for (const char* nf : {"cx", "cy", "rx", "ry", "radius", "width", "rotation_deg", "feather", "opacity"}) {
          if (const JsonVal* nv = js.get(nf)) {
            check_finite_num(*nv, sptr + "/" + nf, slabel + "." + nf);
          }
        }
        if (const JsonVal* pts = js.get("points")) {
          if (!pts->is_arr()) {
            fail_diag("INVALID_MASK_NUMERIC", sptr + "/points",
                      slabel + ".points must be an array of [x, y] or {x, y} points");
          } else {
            for (size_t pidx = 0; pidx < pts->arr.size(); ++pidx) {
              const auto& pt = pts->arr[pidx];
              const std::string pptr = sptr + "/points/" + std::to_string(pidx);
              if (pt.is_arr()) {
                if (shape_type == "brush" && pt.arr.size() >= 3) {
                  fail_diag("INVALID_MASK_BRUSH_POINT", pptr,
                            "Brush point [" + std::to_string(pidx) + "] has " +
                                std::to_string(pt.arr.size()) +
                                " elements ([x,y,r] per-point radius is not supported); pass 2-element [x, y] "
                                "points and set stroke width via 'width', 'rx', or 'radius' on the brush shape");
                } else if (pt.arr.size() != 2) {
                  fail_diag("INVALID_MASK_NUMERIC", pptr,
                            slabel + ".points[" + std::to_string(pidx) +
                                "] must be a 2-element [x, y] array or {x, y} object");
                } else {
                  if (!pt.arr[0].is_num() || !fp_bits_finite(pt.arr[0].num) ||
                      !pt.arr[1].is_num() || !fp_bits_finite(pt.arr[1].num)) {
                    fail_diag("INVALID_MASK_NUMERIC", pptr,
                              slabel + ".points[" + std::to_string(pidx) +
                                  "] coordinates must be finite numbers");
                  }
                }
              } else if (pt.is_obj()) {
                if (shape_type == "brush" &&
                    (pt.get("r") != nullptr || pt.get("radius") != nullptr || pt.get("width") != nullptr)) {
                  fail_diag("INVALID_MASK_BRUSH_POINT", pptr,
                            "Per-point radius/width on brush points is not supported; pass {x, y} "
                            "and set stroke width via 'width', 'rx', or 'radius' on the brush shape");
                }
                const JsonVal* vx = pt.get("x");
                const JsonVal* vy = pt.get("y");
                if (!vx || !vy || !vx->is_num() || !fp_bits_finite(vx->num) ||
                    !vy->is_num() || !fp_bits_finite(vy->num)) {
                  fail_diag("INVALID_MASK_NUMERIC", pptr,
                            slabel + ".points[" + std::to_string(pidx) +
                                "] {x, y} must have finite numeric x and y");
                }
              } else {
                fail_diag("INVALID_MASK_NUMERIC", pptr,
                          slabel + ".points[" + std::to_string(pidx) + "] must be [x, y] or {x, y}");
              }
            }
          }
        }
      }
    }
  }

  /// Parametric mask (Jz / Cz / hz / gray / R / G / B)
  if (const JsonVal* param = jmask.get("parametric")) {
    if (!param->is_obj()) {
      fail_diag("INVALID_PARAM_VALUE", ptr + "/parametric", "mask.parametric must be an object");
    } else {
      const JsonVal* raw_bf = param->get("blendif");
      const bool has_raw_bf = raw_bf && raw_bf->is_num() && fp_bits_finite(raw_bf->num);
      if (raw_bf && !has_raw_bf) {
        fail_diag("INVALID_MASK_NUMERIC", ptr + "/parametric/blendif",
                  "mask.parametric.blendif must be a finite integer");
      }
      uint32_t blendif_bits = has_raw_bf ? uint32_t(static_cast<uint32_t>(int64_t(raw_bf->num))) : 0u;
      for (const char* pf : {"feathering_radius", "feather", "blur_radius", "blur"}) {
        if (const JsonVal* pfv = param->get(pf)) {
          check_finite_num(*pfv, ptr + "/parametric/" + pf, std::string("mask.parametric.") + pf);
        }
      }
      struct ChanInfo { const char* key; int idx; };
      static const ChanInfo kChans[] = {
          {"gray", 0}, {"red", 1}, {"green", 2}, {"blue", 3}, {"Jz", 8}, {"Cz", 9}, {"hz", 10}};
      for (const auto& ch : kChans) {
        const JsonVal* jc = param->get(ch.key);
        if (!jc) continue;
        if (!jc->is_obj()) {
          fail_diag("INVALID_PARAM_VALUE", ptr + "/parametric/" + ch.key,
                    std::string("mask.parametric.") + ch.key + " must be an object");
          continue;
        }
        blendif_bits |= (1u << 31) | (1u << ch.idx);
        if (ch.idx == 10) {
          for (const char* hf : {"min", "low", "high", "max"}) {
            const JsonVal* fv = jc->get(hf);
            if (!fv) continue;
            if (!fv->is_num()) {
              fail_diag("INVALID_PARAMETRIC_HZ_RANGE", ptr + "/parametric/hz/" + hf,
                        "parametric.hz." + std::string(hf) +
                            " must be a finite number normalized in [0.0, 1.0] (degrees / 360.0)");
            } else if (!fp_bits_finite(fv->num) || fv->num < 0.0 || fv->num > 1.0) {
              fail_diag("INVALID_PARAMETRIC_HZ_RANGE", ptr + "/parametric/hz/" + hf,
                        format_hz_range_error(hf, fv->num));
            }
          }
          if (const JsonVal* bv = jc->get("boost")) {
            check_finite_num(*bv, ptr + "/parametric/hz/boost", "mask.parametric.hz.boost");
          }
        } else {
          for (const char* cf : {"min", "low", "high", "max", "boost"}) {
            if (const JsonVal* fv = jc->get(cf)) {
              check_finite_num(*fv, ptr + "/parametric/" + ch.key + "/" + cf,
                               std::string("mask.parametric.") + ch.key + "." + cf);
            }
          }
        }
      }
      if (!has_raw_bf && (blendif_bits & 0x7FFFu) == 0) {
        fail_diag("EMPTY_PARAMETRIC_MASK", ptr + "/parametric",
                  "Parametric mask specified with no active channel (expected Jz, Cz, hz, gray, red, green, or blue)");
      }
    }
  }

  /// Raster mask reference
  if (const JsonVal* rast = jmask.get("raster")) {
    if (!rast->is_obj()) {
      fail_diag("INVALID_RASTER_MASK_REF", ptr + "/raster",
                "mask.raster must be an object with keys {source, instance, id, invert}");
    } else {
      for (const auto& [k, v] : rast->obj) {
        (void)v;
        if (k != "source" && k != "instance" && k != "id" && k != "invert") {
          fail_diag("INVALID_RASTER_MASK_REF", ptr + "/raster/" + k,
                    "Unknown key '" + k + "' in mask.raster (allowed keys: source, instance, id, invert). "
                    "Define raster path/space on a producer op {\"op\":\"rasterfile\",\"instance\":0,"
                    "\"params\":{\"path\":\"...\",\"space\":\"upright\"}} and reference it from mask.raster");
        }
      }
      if (const JsonVal* sv = rast->get("source")) {
        if (!sv->is_str() || is_blank_str(sv->str)) {
          fail_diag("INVALID_RASTER_MASK_REF", ptr + "/raster/source",
                    "mask.raster.source must be a non-empty string (e.g. 'rasterfile')");
        }
      }
    }
  }

  /// AI mask
  if (const JsonVal* ai = jmask.get("ai")) {
    if (!ai->is_obj()) {
      fail_diag("INVALID_PARAM_VALUE", ptr + "/ai", "mask.ai must be an object");
    } else {
      bool mode_valid_type = true;
      std::string mode = "subject";
      if (const JsonVal* mv = ai->get("mode")) {
        if (!mv->is_str()) {
          mode_valid_type = false;
          fail_diag("INVALID_PARAM_VALUE", ptr + "/ai/mode", "Parameter 'mask.ai.mode' must be a string");
        } else {
          mode = mv->str;
        }
      }
      if (mode_valid_type && !is_supported_ai_mode(mode)) {
        fail_diag("UNKNOWN_AI_MODE", ptr + "/ai/mode",
                  "Unsupported AI mask mode '" + mode + "'; supported modes: " + kSupportedAiModesList);
      }
      std::string prompt;
      if (const JsonVal* pv = ai->get("prompt")) {
        if (!pv->is_str()) {
          fail_diag("INVALID_PARAM_VALUE", ptr + "/ai/prompt", "Parameter 'mask.ai.prompt' must be a string");
        } else {
          prompt = pv->str;
        }
      }
      if (const JsonVal* fv = ai->get("feather")) {
        check_finite_num(*fv, ptr + "/ai/feather", "mask.ai.feather");
      }
      if (const JsonVal* iv = ai->get("invert")) {
        check_bool_or_num(*iv, ptr + "/ai/invert", "mask.ai.invert");
      }
      if (const JsonVal* pts = ai->get("points")) {
        if (!pts->is_arr()) {
          fail_diag("INVALID_PARAM_VALUE", ptr + "/ai/points", "mask.ai.points must be an array");
        } else {
          for (size_t pidx = 0; pidx < pts->arr.size(); ++pidx) {
            const auto& pt = pts->arr[pidx];
            const std::string pptr = ptr + "/ai/points/" + std::to_string(pidx);
            if (!pt.is_obj()) {
              fail_diag("INVALID_MASK_NUMERIC", pptr, "mask.ai.points entry must be {x, y, label}");
              continue;
            }
            const JsonVal* vx = pt.get("x");
            const JsonVal* vy = pt.get("y");
            if (!vx || !vy || !vx->is_num() || !fp_bits_finite(vx->num) ||
                !vy->is_num() || !fp_bits_finite(vy->num)) {
              fail_diag("INVALID_MASK_NUMERIC", pptr, "mask.ai.points entry requires finite numeric x and y");
            }
          }
        }
      }
      bool has_box = false;
      bool box_valid_nums = false;
      float box[4] = {0.0f, 0.0f, 1.0f, 1.0f};
      if (const JsonVal* bx = ai->get("box")) {
        if (bx->is_arr() && bx->arr.size() == 4) {
          box_valid_nums = true;
          for (int i = 0; i < 4; ++i) {
            if (!bx->arr[i].is_num() || !fp_bits_finite(bx->arr[i].num)) {
              box_valid_nums = false;
              fail_diag("INVALID_MASK_NUMERIC", ptr + "/ai/box/" + std::to_string(i),
                        "mask.ai.box elements must be finite numbers");
              break;
            }
            box[i] = float(bx->arr[i].num);
          }
          if (box_valid_nums) has_box = true;
        } else if (mode != "exemplar") {
          fail_diag("INVALID_MASK_NUMERIC", ptr + "/ai/box", "mask.ai.box must be a 4-element number array");
        }
      }
      if (mode_valid_type && mode == "text" && is_blank_str(prompt)) {
        fail_diag("MISSING_AI_PROMPT", ptr + "/ai/prompt",
                  "AI mask mode 'text' requires a non-empty string 'prompt' (e.g. \"red scarf\")");
      }
      if (mode_valid_type && mode == "exemplar" &&
          (!has_box || !box_valid_nums || !valid_exemplar_box(box))) {
        fail_diag("MISSING_EXEMPLAR_BOX", ptr + "/ai/box",
                  "AI mask mode 'exemplar' requires 'box': [x0, y0, x1, y1] with 4 finite normalized coordinates in [0, 1] (x1 > x0, y1 > y0)");
      }
    }
  }

  return diags.size() == start_diags;
}

void add_param_diag(std::vector<DiagnosticIssue>& diags, const std::string& code, const std::string& op,
                    int32_t inst, const std::string& ptr, const std::string& msg) {
  DiagnosticIssue d;
  d.severity = "error";
  d.code = code;
  d.operation = op;
  d.instance = inst;
  d.json_pointer = ptr;
  d.message = msg;
  diags.push_back(std::move(d));
}
/// Flattens one canonical point list ([{x,y,label},...] or [[x,y],...]) into the
/// engine's x,y,label triple encoding used by DeclarativeParam::nums.

void flatten_points(const JsonVal& arr, std::vector<float>& out) {
  for (const auto& pt : arr.arr) {
    if (pt.is_obj()) {
      out.push_back(pt.get_f("x", 0.5f));
      out.push_back(pt.get_f("y", 0.5f));
      out.push_back(float(pt.get_i("label", 1)));
    } else if (pt.is_arr() && pt.arr.size() >= 2) {
      out.push_back(pt.arr[0].is_num() ? float(pt.arr[0].num) : 0.5f);
      out.push_back(pt.arr[1].is_num() ? float(pt.arr[1].num) : 0.5f);
      out.push_back(pt.arr.size() >= 3 && pt.arr[2].is_num() ? float(pt.arr[2].num) : 1.0f);
    }
  }
}
/// P18 Track A — retouch spots ride the canonical graph as 9-float records
/// [kind(0=heal,1=clone,2=remove), space(0=upright,1=sensor), x, y, src_x,
/// src_y, radius, feather, opacity], the same flattening trick `points` uses.

void flatten_retouch_spots(const JsonVal& arr, std::vector<float>& out) {
  for (const auto& sp : arr.arr) {
    if (!sp.is_obj()) continue;
    const std::string kind = sp.get_s("kind", "heal");
    const std::string space = sp.get_s("space", "upright");
    out.push_back(kind == "clone" ? 1.0f : (kind == "remove" ? 2.0f : 0.0f));
    out.push_back(space == "sensor" ? 1.0f : 0.0f);
    out.push_back(sp.get_f("x", 0.5f));
    out.push_back(sp.get_f("y", 0.5f));
    out.push_back(sp.get_f("src_x", 0.5f));
    out.push_back(sp.get_f("src_y", 0.5f));
    out.push_back(sp.get_f("radius", 0.015f));
    out.push_back(sp.get_f("feather", 0.35f));
    out.push_back(sp.get_f("opacity", 1.0f));
  }
}

DeclarativeParam declarative_param_from_json(const EngineOpMeta* meta, const std::string& key,
                                             const JsonVal& v) {
  DeclarativeParam out;
  const EngineParamMeta* pm = meta ? find_engine_op_param(*meta, key) : nullptr;
  const std::string type = pm ? pm->type : std::string();
  if (type == "string") {
    out.kind = DeclarativeParam::Kind::String;
    out.str = v.is_str() ? v.str : std::string();
    return out;
  }
  if (type == "boolean") {
    out.kind = DeclarativeParam::Kind::Boolean;
    out.boolean = v.is_bool() ? v.b : (v.is_num() && v.num != 0.0);
    return out;
  }
  if (type == "points") {
    out.kind = DeclarativeParam::Kind::Number;
    if (v.is_arr()) flatten_points(v, out.nums);
    return out;
  }
  /// P18 Track A — structured retouch spots.
  if (type == "spots") {
    out.kind = DeclarativeParam::Kind::Number;
    if (v.is_arr()) flatten_retouch_spots(v, out.nums);
    return out;
  }
  const bool wants_int = (type == "integer");
  auto push = [&](const JsonVal& e) {
    if (wants_int) out.ints.push_back(int32_t(std::llround(e.num)));
    else out.nums.push_back(float(e.num));
  };
  out.kind = wants_int ? DeclarativeParam::Kind::Integer : DeclarativeParam::Kind::Number;
  if (v.is_arr()) {
    for (const auto& e : v.arr) {
      if (e.is_num()) push(e);
    }
  } else if (v.is_num()) {
    push(v);
  } else if (v.is_bool()) {
    if (wants_int) out.ints.push_back(v.b ? 1 : 0);
    else out.nums.push_back(v.b ? 1.0f : 0.0f);
  }
  return out;
}

bool parse_strict_csv_floats(const std::string& s,
                             size_t expected_count,
                             std::vector<float>& out) {
  out.clear();
  out.reserve(expected_count);
  const char* p = s.c_str();
  const char* const end = p + s.size();
  for (size_t idx = 0; idx < expected_count; ++idx) {
    while (p < end && std::isspace(static_cast<unsigned char>(*p))) ++p;
    if (p >= end) return false;
    char* next = nullptr;
    errno = 0;
    const double val = std::strtod(p, &next);
    if (next == p || errno == ERANGE || !fp_bits_finite(val)) return false;
    /// Reject hex floats / NaN / Inf text forms explicitly
    if (!(val >= -1e30 && val <= 1e30)) return false;
    out.push_back(static_cast<float>(val));
    p = next;
    while (p < end && std::isspace(static_cast<unsigned char>(*p))) ++p;
    if (idx + 1 < expected_count) {
      if (p >= end || *p != ',') return false;
      ++p;
    }
  }
  while (p < end && std::isspace(static_cast<unsigned char>(*p))) ++p;
  return p == end;
}
/// Custom-operation parameter validation.
///
/// The operations handled outside OpSpec (exposure, temperature, flip, crop,
/// rgblevels, rasterfile, ai_mask, colorequal, colorbalancergb) used to read their
/// fields with JsonVal::get_f()/get_i(), which silently falls back to a default on
/// a type mismatch and happily converts 1e400 into a float infinity. This routine
/// is the single gate in front of them: it enforces the declared type, the exact
/// array length, the finite/representable float range and alias consistency.

const ParamSpec* find_param_spec(const OpSpec& spec, const std::string& key) {
  for (const auto& p : spec.params) {
    if (key == p.key || (p.alias && key == p.alias)) return &p;
  }
  return nullptr;
}

void validate_op_aliases(const OpSpec& spec,
                         const JsonVal& params,
                         int32_t inst,
                         const std::string& ptr,
                         std::vector<DiagnosticIssue>& diags) {
  for (const auto& p : spec.params) {
    if (p.alias != nullptr) {
      const JsonVal* canon_val = params.get(p.key);
      const JsonVal* alias_val = params.get(p.alias);
      if (canon_val && alias_val && canon_val->is_num() && alias_val->is_num() &&
          std::fabs(canon_val->num - alias_val->num) >
              1e-9 * std::max(1.0, std::fabs(alias_val->num))) {
        add_param_diag(diags, "ALIAS_CONFLICT", spec.op, inst, ptr + "/params/" + p.alias,
                       "Parameter '" + std::string(p.alias) + "' conflicts with alias target '" + p.key +
                           "' for operation '" + spec.op + "'; provide only one of them or identical values");
      }
    }
    if (p.alias_of.empty()) continue;
    const JsonVal* alias_val = params.get(p.key);
    const std::string& target = p.alias_of;
    if (const auto* arr = params.get(target); arr && arr->is_arr()) continue;
    auto bracket = target.find('[');
    if (bracket != std::string::npos) {
      const std::string base = target.substr(0, bracket);
      const size_t idx = size_t(std::atoi(target.c_str() + bracket + 1));
      const JsonVal* arr = params.get(base);
      if (!arr || !arr->is_arr() || idx >= arr->arr.size() || !alias_val) continue;
      const double a = alias_val->is_num() ? alias_val->num : 0.0;
      const double b = arr->arr[idx].is_num() ? arr->arr[idx].num : 0.0;
      if (alias_val->is_num() && arr->arr[idx].is_num() &&
          std::fabs(a - b) > 1e-9 * std::max(1.0, std::fabs(a))) {
        add_param_diag(diags, "ALIAS_CONFLICT", spec.op, inst, ptr + "/params/" + p.key,
                       "Parameter '" + std::string(p.key) + "' conflicts with alias target '" + p.alias_of +
                           "' for operation '" + spec.op + "'; provide only one of them or identical values");
      }
    }
  }
}

void validate_custom_params(const OpSpec& spec,
                            const JsonVal& params,
                            int32_t inst,
                            const std::string& ptr,
                            std::vector<DiagnosticIssue>& diags) {
  const std::string op = spec.op;
  for (const auto& [key, value] : params.obj) {
    const std::string kp = ptr + "/params/" + key;
    const ParamSpec* ck = find_param_spec(spec, key);
    if (!ck) {
      add_param_diag(diags, "UNKNOWN_PARAM", op, inst, kp,
                     "Unknown parameter '" + key + "' for operation '" + op +
                         "'; check for a typo or consult --print-schema");
      continue;
    }
    if (ck->kind == ParamKind::String) {
      if (!value.is_str()) {
        add_param_diag(diags, "INVALID_PARAM_VALUE", op, inst, kp,
                       "Parameter '" + key + "' for operation '" + op + "' must be a string");
        continue;
      }
      if (!ck->allowed.empty() &&
          std::find(ck->allowed.begin(), ck->allowed.end(), value.str) == ck->allowed.end()) {
        std::string allowed_list;
        for (const auto& a : ck->allowed) allowed_list += (allowed_list.empty() ? "" : ", ") + a;
        /// `ai.mode` has its own boundary code so an agent can branch on it
        /// instead of pattern-matching a message.
        add_param_diag(diags, op == "ai_mask" && key == "mode" ? "UNKNOWN_AI_MODE" : "INVALID_PARAM_VALUE",
                       op, inst, kp,
                       "Unsupported value '" + value.str + "' for '" + key + "'; supported values: " +
                           allowed_list);
      }
      continue;
    }
    if (ck->kind == ParamKind::Bool) {
      if (ck->strict_bool ? !value.is_bool() : (!value.is_bool() && !value.is_num())) {
        add_param_diag(diags, "INVALID_PARAM_VALUE", op, inst, kp,
                       "Parameter '" + key + "' for operation '" + op + "' must be a boolean");
      }
      continue;
    }
    if (ck->kind == ParamKind::Points) {
      if (!value.is_arr()) {
        add_param_diag(diags, "INVALID_PARAM_VALUE", op, inst, kp,
                       "Parameter '" + key + "' for operation '" + op +
                           "' must be an array of {x, y, label} objects");
        continue;
      }
      for (size_t i = 0; i < value.arr.size(); ++i) {
        const auto& pt = value.arr[i];
        const std::string pp = kp + "/" + std::to_string(i);
        if (!pt.is_obj()) {
          add_param_diag(diags, "INVALID_PARAM_VALUE", op, inst, pp,
                         "Parameter '" + key + "' entry must be an object with x, y and optional label");
          continue;
        }
        for (const char* f : {"x", "y"}) {
          const JsonVal* fv = pt.get(f);
          if (!fv || !fv->is_num() || !number_is_float_representable(fv->num)) {
            add_param_diag(diags, "INVALID_PARAM_VALUE", op, inst, pp + "/" + f,
                           "Parameter '" + key + "." + f + "' for operation '" + op +
                               "' must be a finite number in the representable range");
          }
        }
        if (const JsonVal* lv = pt.get("label"); lv &&
            (!lv->is_num() || !number_is_int_representable(lv->num, false))) {
          add_param_diag(diags, "INVALID_PARAM_VALUE", op, inst, pp + "/label",
                         "Parameter '" + key + ".label' for operation '" + op + "' must be an integer");
        }
      }
      continue;
    }

    const bool wants_integer = (ck->kind == ParamKind::Int || ck->kind == ParamKind::UInt);
    if (ck->count > 1) {
      if (!value.is_arr() || int(value.arr.size()) != ck->count) {
        add_param_diag(diags, "INVALID_PARAM_VALUE", op, inst, kp,
                       "Parameter '" + key + "' for operation '" + op + "' must be an array of exactly " +
                           std::to_string(ck->count) + " numbers");
        continue;
      }
      for (size_t i = 0; i < value.arr.size(); ++i) {
        const auto& e = value.arr[i];
        if (!e.is_num() || !number_is_float_representable(e.num) ||
            (wants_integer && !number_is_int_representable(e.num, ck->kind == ParamKind::UInt))) {
          add_param_diag(diags, "INVALID_PARAM_VALUE", op, inst, kp + "/" + std::to_string(i),
                         "Parameter '" + key + "' for operation '" + op +
                             "' must contain only " + (wants_integer ? "integers" : "finite numbers") +
                             " in the representable range");
        }
      }
      continue;
    }
    if (!value.is_num()) {
      add_param_diag(diags, "INVALID_PARAM_VALUE", op, inst, kp,
                     "Parameter '" + key + "' for operation '" + op + "' must be " +
                         (wants_integer ? "an integer" : "a finite number"));
      continue;
    }
    if (!number_is_float_representable(value.num) ||
        (wants_integer && !number_is_int_representable(value.num, ck->kind == ParamKind::UInt))) {
      add_param_diag(diags, "INVALID_PARAM_VALUE", op, inst, kp,
                     number_convert_error(key, value.num, ck->kind) + " for operation '" + op + "'");
    }
  }

  validate_op_aliases(spec, params, inst, ptr, diags);

  /// Mode-dependent required fields for standalone `ai_mask` op.
  if (op == "ai_mask") {
    const JsonVal* mv = params.get("mode");
    const std::string mode = (mv && mv->is_str()) ? mv->str : std::string("subject");
    if (mode == "text") {
      const JsonVal* pv = params.get("prompt");
      if (!pv || !pv->is_str() || is_blank_str(pv->str)) {
        add_param_diag(diags, "MISSING_AI_PROMPT", op, inst, ptr + "/params/prompt",
                       "AI mask mode 'text' requires a non-empty string 'prompt' (e.g. \"red scarf\")");
      }
    } else if (mode == "exemplar") {
      const JsonVal* bx = params.get("box");
      float b[4] = {0, 0, 0, 0};
      bool ok = (bx && bx->is_arr() && bx->arr.size() == 4);
      for (int i = 0; ok && i < 4; ++i) {
        if (!bx->arr[i].is_num() || !fp_bits_finite(bx->arr[i].num)) ok = false;
        else b[i] = float(bx->arr[i].num);
      }
      if (!ok || !valid_exemplar_box(b)) {
        add_param_diag(diags, "MISSING_EXEMPLAR_BOX", op, inst, ptr + "/params/box",
                       "AI mask mode 'exemplar' requires 'box': [x0, y0, x1, y1] with 4 finite normalized coordinates in [0, 1] (x1 > x0, y1 > y0)");
      }
    }
  }
}

}  // namespace mc_detail

using namespace mc_detail;

bool validate_mask_json(const JsonVal& jmask,
                        std::vector<DiagnosticIssue>& diags,
                        const std::string& ptr,
                        const std::string& op,
                        int32_t inst) {
  return validate_mask_json_impl(jmask, diags, ptr, op, inst);
}

bool parse_ops_to_declarative(const JsonVal& ops_array,
                              int32_t exif_orientation,
                              std::vector<DeclarativeOp>& out_ops,
                              std::vector<DiagnosticIssue>& out_diags,
                              std::string& err) {
  out_ops.clear();
  if (!ops_array.is_arr()) {
    err = "Grade document 'ops' must be an array";
    return false;
  }
  for (size_t i = 0; i < ops_array.arr.size(); ++i) {
    const JsonVal& jo = ops_array.arr[i];
    if (!jo.is_obj()) {
      err = "Grade op at index " + std::to_string(i) + " must be an object";
      return false;
    }
    DeclarativeOp op;
    op.op = jo.get_s("op", "");
    if (op.op.empty()) {
      err = "Grade op at index " + std::to_string(i) + " is missing 'op'";
      return false;
    }
    const EngineOpMeta* meta = find_engine_op(op.op);
    if (meta == nullptr) {
      err = "GRADE_UNSUPPORTED_OP: unknown operation '" + op.op + "' at /ops/" + std::to_string(i);
      return false;
    }
    op.op = meta->op;
    op.enabled = jo.get_b("enabled", true);
    op.instance = jo.get_i("instance", 0);
    op.multi_name = jo.get_s("multi_name", "");
    if (const JsonVal* params = jo.get("params"); params && params->is_obj()) {
      for (const auto& [key, value] : params->obj) {
        const EngineParamMeta* pm = find_engine_op_param(*meta, key);
        if (pm == nullptr) {
          DiagnosticIssue d{"error", "UNKNOWN_PARAM", op.op, op.instance, op.multi_name, 0,
                            "/ops/" + std::to_string(i) + "/params/" + key,
                            "Unknown parameter '" + key + "' for operation '" + op.op + "'"};
          out_diags.push_back(std::move(d));
          continue;
        }
        op.params.emplace_back(key, declarative_param_from_json(meta, key, value));
      }
    }
    if (const JsonVal* mask = jo.get("mask"); mask && mask->kind != JsonVal::Null) {
      op.has_mask = true;
      parse_json_mask(*mask, exif_orientation, op.mask, out_diags,
                      "/ops/" + std::to_string(i) + "/mask", false, op.op, op.instance);
    }
    out_ops.push_back(std::move(op));
  }
  for (const auto& d : out_diags) {
    if (d.severity == "error") {
      err = "[" + d.code + "] " + d.message;
      return false;
    }
  }
  return true;
}

bool parse_mask_json_text(const std::string& mask_json,
                          int32_t exif_orientation,
                          ModuleMask& out_mask,
                          std::vector<DiagnosticIssue>& diags) {
  JsonVal root;
  JsonParser parser(mask_json);
  std::string err;
  if (!parser.parse(root, err)) return false;
  if (!root.is_obj()) return false;
  parse_json_mask(root, exif_orientation, out_mask, diags, "/mask", false);
  return true;
}

bool parse_cli_ai_mask_arg(const std::string& arg,
                           AiMaskSpec& out_spec,
                           std::string& out_code,
                           std::string& out_err) {
  out_code.clear();
  out_err.clear();
  if (arg.empty()) {
    out_code = "INVALID_AI_MASK_ARG";
    out_err = "--ai-mask requires a non-empty mode (" + std::string(kSupportedAiModesList) + ")";
    return false;
  }
  if (arg == "point" || arg == "box" || arg == "exemplar" || arg == "text") {
    out_code = "INVALID_AI_MASK_ARG";
    out_err = "--ai-mask '" + arg + "' requires arguments: point:x,y | box:x0,y0,x1,y1 | exemplar:x0,y0,x1,y1 | text:<prompt>";
    return false;
  }
  if (arg.rfind("point:", 0) == 0) {
    std::vector<float> coords;
    if (!parse_strict_csv_floats(arg.substr(6), 2, coords) ||
        coords[0] < 0.0f || coords[0] > 1.0f || coords[1] < 0.0f || coords[1] > 1.0f) {
      out_code = "INVALID_AI_MASK_ARG";
      out_err = "--ai-mask point:x,y requires exactly 2 finite normalized coordinates in [0, 1] (got '" + arg + "')";
      return false;
    }
    out_spec.mode = "point";
    out_spec.points.clear();
    out_spec.points.push_back({coords[0], coords[1], 1});
    return true;
  }
  if (arg.rfind("box:", 0) == 0 || arg.rfind("exemplar:", 0) == 0) {
    const bool is_exemplar = (arg.rfind("exemplar:", 0) == 0);
    const std::string mode = is_exemplar ? "exemplar" : "box";
    const size_t off = is_exemplar ? 9u : 4u;
    std::vector<float> coords;
    if (!parse_strict_csv_floats(arg.substr(off), 4, coords) ||
        coords[0] < 0.0f || coords[1] < 0.0f || coords[2] > 1.0f || coords[3] > 1.0f ||
        !(coords[2] > coords[0]) || !(coords[3] > coords[1])) {
      out_code = "INVALID_AI_MASK_ARG";
      out_err = "--ai-mask " + mode + ":x0,y0,x1,y1 requires exactly 4 finite normalized coordinates in [0, 1] with x1 > x0 and y1 > y0 (got '" + arg + "')";
      return false;
    }
    out_spec.mode = mode;
    out_spec.has_box = true;
    for (int i = 0; i < 4; ++i) out_spec.box[i] = coords[size_t(i)];
    return true;
  }
  if (arg.rfind("text:", 0) == 0) {
    const std::string prompt = arg.substr(5);
    if (is_blank_str(prompt)) {
      out_code = "MISSING_AI_PROMPT";
      out_err = "--ai-mask text:<prompt> requires a non-empty prompt";
      return false;
    }
    out_spec.mode = "text";
    out_spec.prompt = prompt;
    return true;
  }
  if (is_supported_ai_mode(arg)) {
    out_spec.mode = arg;
    return true;
  }
  out_code = "UNKNOWN_AI_MODE";
  out_err = "Unsupported --ai-mask mode '" + arg + "'; supported modes: " +
            std::string(kSupportedAiModesList) +
            " (or point:x,y, box:x0,y0,x1,y1, exemplar:x0,y0,x1,y1, text:<prompt>)";
  return false;
}

}  // namespace bt
