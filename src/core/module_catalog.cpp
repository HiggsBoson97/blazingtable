#include "core/module_catalog.h"
#include "core/json.h"
#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <limits>
#include <map>
#include <set>
#include <sstream>
#include <variant>

namespace bt {

// Defined after the internal OpSpec/custom-key tables below; the published
// contract body is a pure function of those tables.
std::string engine_op_catalog_json();

namespace {

// Forward declarations for -ffast-math-safe finiteness predicates defined below.
static bool fp_bits_finite(float v);
static bool fp_bits_finite(double v);

static bool is_blank_str(const std::string& s) {
  for (unsigned char c : s) {
    if (!std::isspace(c)) return false;
  }
  return true;
}

static std::string format_hz_range_error(const char* field, double v) {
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

static bool valid_exemplar_box(const float box[4]) {
  for (int i = 0; i < 4; ++i) {
    if (!fp_bits_finite(box[i])) return false;
  }
  return box[0] >= 0.0f && box[1] >= 0.0f && box[2] <= 1.0f && box[3] <= 1.0f &&
         box[2] > box[0] && box[3] > box[1];
}

static void add_mask_diag(std::vector<DiagnosticIssue>& diags,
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

static bool validate_mask_json_impl(const JsonVal& jmask,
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

  // Drawn shapes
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

  // Parametric mask (Jz / Cz / hz / gray / R / G / B)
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

  // Raster mask reference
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

  // AI mask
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

// -----------------------------------------------------------------------------
// Minimal, zero-dependency, strict RFC 8259 JSON parser (for --edit-json)
static void parse_json_mask(const JsonVal& jmask,
                            int32_t exif_orient,
                            ModuleMask& out,
                            std::vector<DiagnosticIssue>& diags,
                            const std::string& ptr,
                            bool transform_to_sensor,
                            const std::string& op = "",
                            int32_t inst = 0) {
  if (!validate_mask_json_impl(jmask, diags, ptr, op, inst)) return;
  if (!jmask.get_b("enabled", true)) {
    out.enabled = false;
    return;
  }
  out.has_blend = true;
  out.enabled = true;
  auto& bp = out.blend;
  bp.opacity = jmask.get_f("opacity", 100.0f);
  out.opacity = std::clamp(bp.opacity / 100.0f, 0.0f, 1.0f);
  bool inv_out = jmask.get_b("invert", false);
  out.invert = inv_out;
  bp.mask_combine = inv_out ? 1u : 0u;
  if (jmask.get_s("combine", "exclusive") == "inclusive") bp.mask_combine |= 2u;

  std::string bm = jmask.get_s("blend_mode", "normal");
  if (bm == "multiply") bp.blend_mode = 9;
  else if (bm == "luminance" || bm == "lightness") bp.blend_mode = 19;
  else if (bm == "chroma") bp.blend_mode = 20;
  else bp.blend_mode = 24;  // DEVELOP_BLEND_NORMAL2

  const std::string space = jmask.get_s("space", "upright");
  const bool upright = (space != "sensor");
  const bool do_rotate = transform_to_sensor && upright;
  out.space = transform_to_sensor ? std::string("sensor") : space;

  // Drawn shapes
  if (const auto* shapes = jmask.get("shapes"); shapes && shapes->is_arr() && !shapes->arr.empty()) {
    bp.mask_mode |= 3u;  // DEVELOP_MASK_ENABLED | DEVELOP_MASK_MASK
    for (size_t i = 0; i < shapes->arr.size(); ++i) {
      const auto& js = shapes->arr[i];
      if (!js.is_obj()) continue;
      MaskShape s;
      std::string kind = js.get_s("type", "ellipse");
      if (kind == "circle") s.kind = MaskShapeKind::Circle;
      else if (kind == "gradient") s.kind = MaskShapeKind::Gradient;
      else if (kind == "path") s.kind = MaskShapeKind::Path;
      else if (kind == "brush") s.kind = MaskShapeKind::Brush;
      else s.kind = MaskShapeKind::Ellipse;

      float x = js.get_f("cx", 0.5f);
      float y = js.get_f("cy", 0.5f);
      float rx = 0.25f;
      float ry = 0.25f;
      if (s.kind == MaskShapeKind::Brush) {
        float half_w = kDefaultBrushHalfWidth;
        if (js.get("width") != nullptr) {
          half_w = js.get_f("width", kDefaultBrushHalfWidth * 2.0f) * 0.5f;
        } else if (js.get("rx") != nullptr) {
          half_w = js.get_f("rx", kDefaultBrushHalfWidth);
        } else if (js.get("radius") != nullptr) {
          half_w = js.get_f("radius", kDefaultBrushHalfWidth);
        }
        rx = std::max(0.002f, half_w);
        ry = rx;
      } else {
        rx = js.get_f("rx", js.get_f("radius", 0.25f));
        ry = js.get_f("ry", rx);
      }
      float deg = js.get_f("rotation_deg", 0.0f);
      if (do_rotate && exif_orient != 1) {
        upright_to_sensor_point(x, y, exif_orient, s.cx, s.cy);
        if (exif_orient == 6 || exif_orient == 8) std::swap(rx, ry);
        deg = upright_to_sensor_angle_deg(deg, exif_orient);
      } else {
        s.cx = x;
        s.cy = y;
      }
      s.rx = std::max(0.002f, rx);
      s.ry = std::max(0.002f, ry);
      s.rotation = deg_to_rad(deg);
      // Defaults match what a legacy sidecar reconstructs, but
      // an authored value is preserved exactly: the .btgrade writer stores the
      // full shape in `blazingtable:shape_params` next to the standard mask blob.
      const float feather_default = (s.kind == MaskShapeKind::Path || s.kind == MaskShapeKind::Brush)
                                        ? 0.04f : 0.08f;
      s.feather = std::clamp(js.get_f("feather", feather_default), 0.0f, 1.0f);
      s.opacity = std::clamp(js.get_f("opacity", 1.0f), 0.0f, 1.0f);
      s.invert = js.get_b("invert", false);
      std::string op_mode = js.get_s("op", "union");
      s.state = MASK_STATE_USE | MASK_STATE_SHOW;
      if (op_mode == "intersect" || op_mode == "intersection") s.state |= MASK_STATE_INTERSECTION;
      else if (op_mode == "diff" || op_mode == "difference") s.state |= MASK_STATE_DIFFERENCE;
      else s.state |= MASK_STATE_UNION;
      if (s.invert) s.state |= MASK_STATE_INVERSE;

      if (const auto* pts = js.get("points"); pts && pts->is_arr()) {
        for (const auto& pt : pts->arr) {
          float px = 0.0f, py = 0.0f;
          bool has_pt = false;
          if (pt.is_arr() && pt.arr.size() >= 2 && pt.arr[0].is_num() && pt.arr[1].is_num()) {
            px = float(pt.arr[0].num);
            py = float(pt.arr[1].num);
            has_pt = true;
          } else if (pt.is_obj() && pt.get("x") && pt.get("x")->is_num() &&
                     pt.get("y") && pt.get("y")->is_num()) {
            px = float(pt.get("x")->num);
            py = float(pt.get("y")->num);
            has_pt = true;
          }
          if (has_pt) {
            float sx = px, sy = py;
            if (do_rotate && exif_orient != 1) upright_to_sensor_point(px, py, exif_orient, sx, sy);
            s.points.push_back(sx);
            s.points.push_back(sy);
          }
        }
      }
      out.shapes.push_back(std::move(s));
    }
  }

  // Parametric mask (Jz / Cz / hz / gray / R / G / B)
  if (const auto* param = jmask.get("parametric"); param && param->is_obj()) {
    bp.mask_mode |= 5u;  // DEVELOP_MASK_ENABLED | DEVELOP_MASK_CONDITIONAL
    out.parametric.enabled = true;
    const JsonVal* raw_bf = param->get("blendif");
    if (raw_bf && raw_bf->is_num()) bp.blendif |= uint32_t(static_cast<uint32_t>(int64_t(raw_bf->num)));
    bp.feathering_radius = std::clamp(param->get_f("feathering_radius",
                                                   param->get_f("feather", bp.feathering_radius)),
                                      0.0f, 1000.0f);
    bp.blur_radius = std::clamp(param->get_f("blur_radius", param->get_f("blur", bp.blur_radius)),
                                0.0f, 1000.0f);
    auto load_chan = [&](const char* key, int ch_idx) {
      const auto* jc = param->get(key);
      if (!jc || !jc->is_obj()) return;
      bp.blendif |= (1u << 31) | (1u << ch_idx);
      bp.blendif_parameters[ch_idx * 4 + 0] = jc->get_f("min", 0.0f);
      bp.blendif_parameters[ch_idx * 4 + 1] = jc->get_f("low", 0.0f);
      bp.blendif_parameters[ch_idx * 4 + 2] = jc->get_f("high", 1.0f);
      bp.blendif_parameters[ch_idx * 4 + 3] = jc->get_f("max", 1.0f);
      bp.blendif_boost_factors[ch_idx] = jc->get_f("boost", 0.0f);
    };
    load_chan("gray", 0);
    load_chan("red", 1);
    load_chan("green", 2);
    load_chan("blue", 3);
    load_chan("Jz", 8);
    load_chan("Cz", 9);
    load_chan("hz", 10);
  }

  // Raster mask reference
  if (const auto* rast = jmask.get("raster"); rast && rast->is_obj()) {
    bp.mask_mode |= 9u;  // DEVELOP_MASK_ENABLED | DEVELOP_MASK_RASTER
    bp.raster_mask_source = rast->get_s("source", "rasterfile");
    bp.raster_mask_instance = rast->get_i("instance", 0);
    bp.raster_mask_id = rast->get_i("id", 0);
    bp.raster_mask_invert = rast->get_b("invert", false);
  }

  // v0.9.0 Native CoreML SAM 3.1 + BiRefNet v2 AI mask
  if (const auto* ai = jmask.get("ai"); ai && ai->is_obj()) {
    out.ai.enabled = true;
    out.ai.mode = ai->get_s("mode", "subject");
    out.ai.prompt = ai->get_s("prompt", "");
    out.ai.feather = std::clamp(ai->get_f("feather", 0.02f), 0.002f, 0.5f);
    out.ai.invert = ai->get_b("invert", false);
    out.ai.export_png_path = ai->get_s("export_png", "");
    out.ai.export_overlay_path = ai->get_s("export_overlay", "");
    if (const auto* pts = ai->get("points"); pts && pts->is_arr()) {
      for (const auto& pt : pts->arr) {
        if (!pt.is_obj()) continue;
        out.ai.points.push_back({pt.get_f("x", 0.5f), pt.get_f("y", 0.5f), pt.get_i("label", 1)});
      }
    }
    if (const auto* bx = ai->get("box"); bx && bx->is_arr() && bx->arr.size() == 4) {
      out.ai.has_box = true;
      for (int i = 0; i < 4; ++i) out.ai.box[i] = float(bx->arr[i].num);
    }
  }

  if (bp.mask_mode == 0 && bp.opacity < 99.99f) {
    bp.mask_mode = 1u;  // uniform opacity blend
  }
}

// -----------------------------------------------------------------------------
// IEEE-754 finiteness predicates.
//
// This translation unit is compiled with -ffast-math, which enables
// -ffinite-math-only: the compiler may then assume that no NaN/Inf can ever reach
// any operation and folds std::isfinite()/std::isnan() to constants. It is even
// aggressive enough to constant-fold a plain integer bit test, because the value it
// reads is assumed finite. Both effects silently disabled every non-finite guard in
// this codec: a `1e100` JSON literal became +Inf inside PipeState and was then
// printed verbatim as the non-JSON token `inf`, so `--dump-grade-json` emitted
// documents that no JSON parser accepts. Forcing the value through a volatile
// round-trip makes the read opaque to the optimizer, so the bit pattern that is
// actually stored is the one tested. This is the only reliable finiteness test
// available in a -ffast-math translation unit.
static uint32_t fp_bits(float v) {
  volatile float opaque = v;  // defeat -ffinite-math-only value propagation
  const uint32_t b = [](float f) { uint32_t t = 0; std::memcpy(&t, &f, sizeof(t)); return t; }(opaque);
  return b;
}

static uint64_t fp_bits(double v) {
  volatile double opaque = v;  // defeat -ffinite-math-only value propagation
  const uint64_t b = [](double d) { uint64_t t = 0; std::memcpy(&t, &d, sizeof(t)); return t; }(opaque);
  return b;
}

// Exponent all ones => Inf or NaN.
static bool fp_bits_finite(float v) { return ((fp_bits(v) >> 23) & 0xFFu) != 0xFFu; }
static bool fp_bits_finite(double v) { return ((fp_bits(v) >> 52) & 0x7FFull) != 0x7FFull; }

static bool fp_bits_nan(double v) {
  const uint64_t b = fp_bits(v);
  return ((b >> 52) & 0x7FFull) == 0x7FFull && (b & 0x000FFFFFFFFFFFFFull) != 0;
}

// -----------------------------------------------------------------------------
// Canonical JSON number emission.
//
// JSON (RFC 8259) has no representation for Inf or NaN, so a non-finite float in
// PipeState would produce a canonical dump that no JSON parser accepts. Every
// scalar emitted by the codec goes through finite_or(), and a non-finite value is
// reported loudly instead of being smuggled into the output.
static bool g_emit_nonfinite_seen = false;
static std::string g_emit_nonfinite_detail;

static void note_nonfinite_emit(const char* what, double v) {
  g_emit_nonfinite_seen = true;
  if (g_emit_nonfinite_detail.empty()) {
    g_emit_nonfinite_detail = std::string(what) + "=" + (fp_bits_nan(v) ? "NaN" : "Infinity");
  }
}

static float finite_or(float v, const char* what = "value") {
  if (fp_bits_finite(v)) return v;
  note_nonfinite_emit(what, double(v));
  return 0.0f;
}

static void emit_json_number(std::ostringstream& os, float v, const char* what = "value") {
  os << finite_or(v, what);
}

static void emit_json_number(std::ostringstream& os, int64_t v) { os << v; }

static const char* blend_mode_name(uint32_t bm) {
  switch (bm) {
    case 9: return "multiply";
    case 19: return "luminance";
    case 20: return "chroma";
    default: return "normal";
  }
}

static const char* mask_shape_op_name(uint32_t state) {
  if (state & MASK_STATE_INTERSECTION) return "intersect";
  if (state & MASK_STATE_DIFFERENCE) return "difference";
  return "union";
}

// Single shared mask contract: every mask-capable operation emits (dump) and
// parses (compile) exactly this structure, so a mask can never be silently lost
// between a direct render, a canonical dump and a recompile from that dump.
static void emit_mask_json(std::ostringstream& os, const ModuleMask& m) {
  os << "{";
  os << "\"enabled\":" << (m.enabled ? "true" : "false");
  os << ",\"opacity\":";
  emit_json_number(os, m.blend.opacity, "mask.opacity");
  os << ",\"invert\":" << (m.invert ? "true" : "false");
  os << ",\"space\":\"" << json_escape(m.space.empty() ? "upright" : m.space) << "\"";
  os << ",\"combine\":\"" << (((m.blend.mask_combine & 2u) != 0u) ? "inclusive" : "exclusive") << "\"";
  os << ",\"blend_mode\":\"" << blend_mode_name(m.blend.blend_mode) << "\"";

  if (!m.shapes.empty()) {
    os << ",\"shapes\":[";
    for (size_t i = 0; i < m.shapes.size(); ++i) {
      if (i) os << ",";
      const auto& s = m.shapes[i];
      const char* kind = "ellipse";
      if (s.kind == MaskShapeKind::Circle) kind = "circle";
      else if (s.kind == MaskShapeKind::Gradient) kind = "gradient";
      else if (s.kind == MaskShapeKind::Path) kind = "path";
      else if (s.kind == MaskShapeKind::Brush) kind = "brush";
      os << "{\"type\":\"" << kind << "\""
         << ",\"cx\":";
      emit_json_number(os, s.cx, "mask.shape.cx");
      os << ",\"cy\":";
      emit_json_number(os, s.cy, "mask.shape.cy");
      os << ",\"rx\":";
      emit_json_number(os, s.rx, "mask.shape.rx");
      os << ",\"ry\":";
      emit_json_number(os, s.ry, "mask.shape.ry");
      if (s.kind == MaskShapeKind::Brush) {
        os << ",\"width\":";
        emit_json_number(os, s.rx * 2.0f, "mask.shape.width");
      }
      os << ",\"rotation_deg\":";
      emit_json_number(os, rad_to_deg(s.rotation), "mask.shape.rotation_deg");
      os << ",\"feather\":";
      emit_json_number(os, s.feather, "mask.shape.feather");
      os << ",\"opacity\":";
      emit_json_number(os, (s.opacity > 0.0f) ? s.opacity : 1.0f, "mask.shape.opacity");
      os << ",\"invert\":" << (s.invert ? "true" : "false")
         << ",\"op\":\"" << mask_shape_op_name(s.state) << "\"";
      if (s.points.size() >= 2) {
        os << ",\"points\":[";
        for (size_t p = 0; p + 1 < s.points.size(); p += 2) {
          if (p) os << ",";
          os << "[";
          emit_json_number(os, s.points[p], "mask.shape.points");
          os << ",";
          emit_json_number(os, s.points[p + 1], "mask.shape.points");
          os << "]";
        }
        os << "]";
      }
      os << "}";
    }
    os << "]";
  }
  if (m.blend.mask_mode & 4u) {
    // Full parametric state (per-channel min/low/high/max + boost) round-trips;
    // the compile side accepts either these channel objects or the raw bitfield.
    os << ",\"parametric\":{\"blendif\":" << m.blend.blendif
       << ",\"feather\":";
    emit_json_number(os, m.blend.feathering_radius, "mask.parametric.feather");
    os << ",\"blur\":";
    emit_json_number(os, m.blend.blur_radius, "mask.parametric.blur");
    static const char* const kChanNames[15] = {"gray", "red", "green", "blue", "gray", "red", "green",
                                              "blue", "Jz", "Cz", "hz", "Jz", "Cz", "hz", nullptr};
    std::set<std::string> emitted;
    for (int c = 0; c < 15; ++c) {
      if (!(m.blend.blendif & (1u << c)) || kChanNames[c] == nullptr) continue;
      if (!emitted.insert(kChanNames[c]).second) continue;
      os << ",\"" << kChanNames[c] << "\":{\"min\":";
      emit_json_number(os, m.blend.blendif_parameters[c * 4 + 0], "mask.parametric.min");
      os << ",\"low\":";
      emit_json_number(os, m.blend.blendif_parameters[c * 4 + 1], "mask.parametric.low");
      os << ",\"high\":";
      emit_json_number(os, m.blend.blendif_parameters[c * 4 + 2], "mask.parametric.high");
      os << ",\"max\":";
      emit_json_number(os, m.blend.blendif_parameters[c * 4 + 3], "mask.parametric.max");
      os << ",\"boost\":";
      emit_json_number(os, m.blend.blendif_boost_factors[c], "mask.parametric.boost");
      os << "}";
    }
    os << "}";
  }
  if (m.blend.mask_mode & 8u) {
    os << ",\"raster\":{\"source\":\"" << json_escape(m.blend.raster_mask_source)
       << "\",\"instance\":" << m.blend.raster_mask_instance
       << ",\"id\":" << m.blend.raster_mask_id
       << ",\"invert\":" << (m.blend.raster_mask_invert ? "true" : "false") << "}";
  }
  if (m.ai.enabled) {
    os << ",\"ai\":{\"mode\":\"" << json_escape(m.ai.mode) << "\"";
    if (!m.ai.prompt.empty()) {
      os << ",\"prompt\":\"" << json_escape(m.ai.prompt) << "\"";
    }
    os << ",\"feather\":";
    emit_json_number(os, m.ai.feather, "mask.ai.feather");
    os << ",\"invert\":" << (m.ai.invert ? "true" : "false");
    if (!m.ai.points.empty()) {
      os << ",\"points\":[";
      for (size_t i = 0; i < m.ai.points.size(); ++i) {
        if (i) os << ",";
        os << "{\"x\":";
        emit_json_number(os, m.ai.points[i].x, "mask.ai.points.x");
        os << ",\"y\":";
        emit_json_number(os, m.ai.points[i].y, "mask.ai.points.y");
        os << ",\"label\":" << m.ai.points[i].label << "}";
      }
      os << "]";
    }
    if (m.ai.has_box) {
      os << ",\"box\":[";
      for (int i = 0; i < 4; ++i) {
        if (i) os << ",";
        emit_json_number(os, m.ai.box[i], "mask.ai.box");
      }
      os << "]";
    }
    os << "}";
  }
  os << "}";
}

// True when the operation carries mask or non-identity blend state worth serializing.
static bool mask_is_meaningful(const ModuleMask& m) {
  const bool non_identity_blend =
      m.has_blend && (m.blend.opacity < 99.99f || m.blend.blend_mode != 24u || (m.blend.mask_mode & 0x0Fu) != 0u);
  return m.enabled || non_identity_blend || !m.shapes.empty() || m.parametric.enabled ||
         m.ai.enabled || (m.blend.mask_mode & 0x0Eu) != 0u;
}

// P18 Track A — RetouchSpots carries the structured `retouch.spots` array
// ([{kind, x, y, src_x, src_y, radius, feather, opacity, space}, ...]); every
// other kind is a scalar or a fixed-count array.
enum class ParamKind { Float, Int, UInt, Bool, String, Points, RetouchSpots };

struct ParamSpec {
  const char* key;
  ParamKind kind;
  int count = 1;
  double def = 0.0;
  void* (*at)(PipeState&) = nullptr;
  std::vector<int> values = {};
  const char* alias = nullptr;
  // native_only: the field is carried through the grade graph and the .btgrade
  // sidecar field-for-field, but no Metal uniform consumes it yet. It is
  // therefore NOT part of the published rendered contract (schema / describe):
  // advertising a parameter that cannot change a pixel would be a lie.
  bool native_only = false;
  bool optional = false;
  const char* effect = "pixels";
  // Closed string enum (e.g. ai_mask.mode, rasterfile.space). Empty == any string.
  std::vector<std::string> allowed = {};
  bool strict_bool = false;
  // Backward alias target (e.g. colorequal scalar `sat_red` -> `sat[0]`).
  std::string alias_of = {};
};

struct OpSpec {
  const char* op;
  bool* (*enabled)(PipeState&);
  ModuleMask* (*mask)(PipeState&);
  std::vector<ParamSpec> params;
  // custom_lowering: op uses non-trivial PipeState layout/units (multi-instance
  // vectors, temperature G-ratio, rasterfiles, ai_mask, rgblevels[3], colorequal
  // per-band scalar aliases). Simple ops lower and emit purely from OpSpec.
  bool custom_lowering = false;
  // -1 inherits (mask != nullptr); 0/1 overrides catalog metadata flag.
  int schema_mask = -1;
  const char* normalized = nullptr;
};

static std::vector<std::string> ai_mode_enum() {
  std::vector<std::string> v;
  v.reserve(kSupportedAiModeCount);
  for (std::size_t i = 0; i < kSupportedAiModeCount; ++i) v.emplace_back(kSupportedAiModes[i]);
  return v;
}

static const char* const kColorEqualNames[8] = {"red", "orange", "yellow", "green", "cyan", "blue", "lavender", "magenta"};

#define BT_AT(expr) [](PipeState& s) -> void* { return &(s.expr); }
#define BT_EN(expr) [](PipeState& s) -> bool* { return &(s.expr); }
#define BT_MASK(expr) [](PipeState& s) -> ModuleMask* { return &(s.expr); }
#define BT_F(op, field, def) ParamSpec{#field, ParamKind::Float, 1, def, BT_AT(op.field)}
#define BT_I(op, field, def, ...) ParamSpec{#field, ParamKind::Int, 1, def, BT_AT(op.field), {__VA_ARGS__}}
// Carried-but-not-published fields (see ParamSpec::native_only): accepted and
// preserved, but never published in the rendered contract.
#define BT_X_F(op, field, def) ParamSpec{#field, ParamKind::Float, 1, def, BT_AT(op.field), {}, nullptr, true}
#define BT_X_I(op, field, def) ParamSpec{#field, ParamKind::Int, 1, def, BT_AT(op.field), {}, nullptr, true}
#define BT_X_B(op, field, def) ParamSpec{#field, ParamKind::Bool, 1, def, BT_AT(op.field), {}, nullptr, true}

static std::vector<OpSpec> build_all_op_specs() {
  std::vector<OpSpec> specs = {
      {"toneequal", BT_EN(toneequal.enabled), BT_MASK(toneequal.mask),
       // feathering/contrast_boost live in the toneequal v2 blob (offsets 44 and
       // 52) next to the guided-filter working range. They must stay carried so
       // a loaded .btgrade re-emits them field-for-field, but the Metal
       // tone-equalizer consumes neither of them, so they are native_only and
       // never published as a rendered contract key.
       {ParamSpec{"ev", ParamKind::Float, 9, 0.0, BT_AT(toneequal.ev)},
        BT_F(toneequal, smoothing, 1.41421356), BT_F(toneequal, exposure_boost, 0.0),
        BT_X_F(toneequal, feathering, 1.0), BT_X_F(toneequal, contrast_boost, 0.0)},
       true},
      {"denoiseprofile", BT_EN(denoiseprofile.enabled), nullptr, {BT_F(denoiseprofile, strength, 1.0)}},
      {"diffuse", BT_EN(diffuse.enabled), BT_MASK(diffuse.mask),
       {BT_I(diffuse, iterations, 8), BT_F(diffuse, sharpness, 0.25)}},
      {"hazeremoval", BT_EN(hazeremoval.enabled), nullptr,
       {BT_F(hazeremoval, strength, 0.5), BT_F(hazeremoval, distance, 0.2)}},
      {"lens", BT_EN(lens.enabled), nullptr,
       {BT_F(lens, k1, 0.0), BT_F(lens, k2, 0.0), BT_F(lens, tca_r, 1.0), BT_F(lens, tca_b, 1.0),
        BT_F(lens, vignette_corr, 0.0), BT_F(lens, lens_sharpness, 0.0),
        ParamSpec{"auto_lens", ParamKind::Bool, 1, 0.0, BT_AT(lens.auto_lens)}}},
      {"channelmixerrgb", BT_EN(channelmixerrgb.enabled), BT_MASK(channelmixerrgb.mask),
       {BT_I(channelmixerrgb, illuminant, 7, 7), BT_I(channelmixerrgb, adaptation, 1, 1, 4),
        BT_F(channelmixerrgb, x, 0.3127), BT_F(channelmixerrgb, y, 0.3290),
        ParamSpec{"clip", ParamKind::Bool, 1, 1.0, BT_AT(channelmixerrgb.clip)}}},
      {"hotpixels", BT_EN(hotpixels.enabled), nullptr,
       {BT_F(hotpixels, strength, 0.25), BT_F(hotpixels, threshold, 0.05)}},
      {"rawdenoise", BT_EN(rawdenoise.enabled), nullptr, {}},
      {"cacorrectrgb", BT_EN(cacorrectrgb.enabled), nullptr,
       {BT_F(cacorrectrgb, radius, 8.0), BT_F(cacorrectrgb, strength, 1.0)}},
      {"ashift", BT_EN(ashift.enabled), nullptr,
       {BT_F(ashift, rotation, 0.0), BT_F(ashift, lensshift_v, 0.0), BT_F(ashift, lensshift_h, 0.0),
        BT_F(ashift, shear, 0.0)}},
      {"primaries", BT_EN(primaries.enabled), BT_MASK(primaries.mask),
       {BT_F(primaries, achromatic_tint_hue, 0.0), BT_F(primaries, achromatic_tint_purity, 0.0),
        BT_F(primaries, red_purity, 0.0), BT_F(primaries, green_purity, 0.0), BT_F(primaries, blue_purity, 0.0)}},
      {"colorharmonizer", BT_EN(colorharmonizer.enabled), BT_MASK(colorharmonizer.mask),
       {BT_F(colorharmonizer, anchor_hue, 0.0), BT_F(colorharmonizer, pull_strength, 0.25),
        BT_F(colorharmonizer, neutral_protection, 0.1)}},
      {"contrastntexture", BT_EN(contrastntexture.enabled), BT_MASK(contrastntexture.mask),
       {BT_F(contrastntexture, gain_coarse, 1.0), BT_F(contrastntexture, gain_fine, 1.0)}},
      {"lut3d", BT_EN(lut3d.enabled), BT_MASK(lut3d.mask),
       {ParamSpec{"filepath", ParamKind::String, 1, 0.0, BT_AT(lut3d.filepath)},
        BT_I(lut3d, colorspace, 0, 0, 1, 2)}},
      {"negadoctor", BT_EN(negadoctor.enabled), nullptr,
       {BT_F(negadoctor, dmax, 1.0), BT_F(negadoctor, black, -0.05), BT_F(negadoctor, gamma, 4.0),
        ParamSpec{"dmin", ParamKind::Float, 4, 1.0, BT_AT(negadoctor.dmin)},
        ParamSpec{"wb_high", ParamKind::Float, 4, 1.0, BT_AT(negadoctor.wb_high)}}},
      {"spektrafilm", BT_EN(spektrafilm.enabled), nullptr,
       {BT_F(spektrafilm, contrast, 1.15), BT_F(spektrafilm, saturation, 1.05)}},
      {"monochrome", BT_EN(monochrome.enabled), BT_MASK(monochrome.mask),
       {BT_F(monochrome, a, 0.0), BT_F(monochrome, b, 0.0)}},
      {"colorcontrast", BT_EN(colorcontrast.enabled), BT_MASK(colorcontrast.mask),
       {BT_F(colorcontrast, a_steepness, 1.0), BT_F(colorcontrast, b_steepness, 1.0)}},
      {"splittoning", BT_EN(splittoning.enabled), BT_MASK(splittoning.mask),
       {BT_F(splittoning, shadow_hue, 0.0), BT_F(splittoning, shadow_saturation, 0.0),
        BT_F(splittoning, highlight_hue, 0.2), BT_F(splittoning, highlight_saturation, 0.0),
        BT_F(splittoning, balance, 0.5)}},
      {"graduatednd", BT_EN(graduatednd.enabled), BT_MASK(graduatednd.mask),
       {BT_F(graduatednd, density, 1.0), BT_F(graduatednd, hardness, 0.0), BT_F(graduatednd, rotation, 0.0),
        BT_F(graduatednd, offset, 50.0)}},
      {"vignette", BT_EN(vignette.enabled), BT_MASK(vignette.mask),
       {BT_F(vignette, scale, 80.0), BT_F(vignette, falloff_scale, 50.0), BT_F(vignette, brightness, -1.0),
        BT_F(vignette, cx, 0.0), BT_F(vignette, cy, 0.0),
        BT_F(vignette, ratio, 1.0)}},
      {"blurs", BT_EN(blurs.enabled), BT_MASK(blurs.mask),
       {BT_I(blurs, type, 2, 1, 2), BT_I(blurs, radius, 4), BT_F(blurs, angle, 0.0)}},
      {"grain", BT_EN(grain.enabled), BT_MASK(grain.mask),
       {BT_F(grain, strength, 25.0), BT_F(grain, scale, 1600.0), BT_F(grain, midtones_bias, 1.0)}},
      {"bilat", BT_EN(bilat.enabled), BT_MASK(bilat.mask),
       {ParamSpec{"mode", ParamKind::Int, 1, 1.0, BT_AT(bilat.mode), {1, 2}},
        BT_F(bilat, sigma_r, 0.5), BT_F(bilat, sigma_s, 0.5),
        BT_F(bilat, detail, 0.25), BT_F(bilat, midtone, 0.2)}},
      {"nlmeans", BT_EN(nlmeans.enabled), BT_MASK(nlmeans.mask), {BT_F(nlmeans, strength, 50.0)}},
      {"sharpen", BT_EN(sharpen.enabled), BT_MASK(sharpen.mask),
       {BT_F(sharpen, amount, 0.5), BT_F(sharpen, threshold, 0.5)}},
      {"highpass", BT_EN(highpass.enabled), BT_MASK(highpass.mask), {BT_F(highpass, contrast, 50.0)}},
      {"lowpass", BT_EN(lowpass.enabled), BT_MASK(lowpass.mask),
       {BT_F(lowpass, radius, 10.0), BT_F(lowpass, contrast, 1.0), BT_F(lowpass, brightness, 0.0)}},
      {"soften", BT_EN(soften.enabled), BT_MASK(soften.mask), {BT_F(soften, amount, 50.0)}},
      {"censorize", BT_EN(censorize.enabled), BT_MASK(censorize.mask), {BT_F(censorize, pixelate, 12.0)}},
      {"borders", BT_EN(borders.enabled), nullptr,
       {BT_F(borders, size, 0.05), ParamSpec{"r", ParamKind::Float, 1, 1.0, BT_AT(borders.color[0])},
        ParamSpec{"g", ParamKind::Float, 1, 1.0, BT_AT(borders.color[1])},
        ParamSpec{"b", ParamKind::Float, 1, 1.0, BT_AT(borders.color[2])}}},
      {"enlargecanvas", BT_EN(enlargecanvas.enabled), nullptr,
       {BT_F(enlargecanvas, percent_left, 0.0), BT_F(enlargecanvas, percent_right, 0.0),
        BT_F(enlargecanvas, percent_top, 0.0), BT_F(enlargecanvas, percent_bottom, 0.0)}},
      {"dither", BT_EN(dither.enabled), nullptr, {}},
      {"sigmoid", BT_EN(sigmoid.enabled), nullptr,
       {BT_F(sigmoid, middle_grey_contrast, 1.5), BT_F(sigmoid, contrast_skewness, 0.0),
        BT_F(sigmoid, display_white_target, 100.0), BT_F(sigmoid, display_black_target, 0.0152),
        BT_I(sigmoid, color_processing, 0, 0, 1), BT_F(sigmoid, hue_preservation, 100.0),
        BT_F(sigmoid, red_inset, 0.0), BT_F(sigmoid, green_inset, 0.0), BT_F(sigmoid, blue_inset, 0.0)}},
      {"agx", BT_EN(agx.enabled), nullptr,
       // Canonical agx parameter order (rendered + carried native_only fields).
       {BT_F(agx, look_lift, 0.0), BT_F(agx, look_slope, 1.0), BT_F(agx, look_brightness, 1.0),
        BT_F(agx, look_saturation, 1.0), BT_F(agx, look_original_hue_mix_ratio, 0.70),
        BT_F(agx, look_chroma_gain_limit, 0.25),
        BT_F(agx, range_black_relative_ev, -10.0),
        BT_F(agx, range_white_relative_ev, 6.5), BT_X_F(agx, dynamic_range_scaling, 0.1),
        BT_F(agx, curve_pivot_x, 0.606060606061),
        BT_F(agx, curve_pivot_y_linear_output, 0.18), BT_F(agx, curve_contrast_around_pivot, 2.65),
        BT_X_F(agx, curve_linear_ratio_below_pivot, 0.0),
        BT_X_F(agx, curve_linear_ratio_above_pivot, 0.0),
        BT_F(agx, curve_toe_power, 1.15), BT_F(agx, curve_shoulder_power, 3.3), BT_F(agx, curve_gamma, 2.2),
        BT_X_B(agx, auto_gamma, 0.0),
        BT_F(agx, curve_target_display_black_ratio, 0.0), BT_F(agx, curve_target_display_white_ratio, 1.0),
        BT_I(agx, base_primaries, 1, 0, 1, 2),
        ParamSpec{"disable_primaries_adjustments", ParamKind::Bool, 1, 0.0, BT_AT(agx.disable_primaries_adjustments)},
        BT_F(agx, red_inset, 0.7054), BT_F(agx, red_rotation, -2.256),
        BT_F(agx, green_inset, 0.4212), BT_F(agx, green_rotation, 1.110),
        BT_F(agx, blue_inset, 0.2346), BT_F(agx, blue_rotation, 3.186),
        BT_F(agx, master_outset_ratio, 1.0), BT_X_F(agx, master_unrotation_ratio, 1.0),
        BT_F(agx, red_outset, 0.0), BT_F(agx, red_unrotation, 0.0),
        BT_F(agx, green_outset, 0.0), BT_F(agx, green_unrotation, 0.0),
        BT_F(agx, blue_outset, 0.0), BT_F(agx, blue_unrotation, 0.0),
        BT_X_B(agx, completely_reverse_primaries, 0.0),
        BT_X_B(agx, target_white_from_output, 0.0),
        BT_X_F(agx, hdr_purity, 0.5)}},
      {"filmicrgb", BT_EN(filmicrgb.enabled), nullptr,
       {ParamSpec{"grey_source", ParamKind::Float, 1, 0.1845, BT_AT(filmicrgb.grey_source), {}, "gray"},
        BT_F(filmicrgb, black_ev, -8.0), BT_F(filmicrgb, white_ev, 4.0), BT_F(filmicrgb, contrast, 1.25),
        BT_F(filmicrgb, saturation, 0.0)}},
      {"ai_raw_denoise", BT_EN(ane.raw_denoise.enabled), nullptr,
       {BT_F(ane.raw_denoise, strength, 0.30), BT_F(ane.raw_denoise, blend, 0.70)}},
      {"ai_denoise", BT_EN(ane.rgb_denoise.enabled), nullptr,
       {BT_F(ane.rgb_denoise, strength, 0.65), BT_F(ane.rgb_denoise, detail_recovery, 0.35),
        BT_F(ane.rgb_denoise, chroma_strength, 0.85)}},
      {"ai_upscale", BT_EN(ane.upscale.enabled), nullptr,
       {ParamSpec{"scale", ParamKind::UInt, 1, 2.0, BT_AT(ane.upscale.scale), {2, 4}},
        BT_F(ane.upscale, sharpness, 0.0)}},
      {"ai_mask", BT_EN(ane.mask.enabled), nullptr,
       {ParamSpec{"mode", ParamKind::String, 1, 0.0, nullptr, {}, nullptr, false, false, "pixels", ai_mode_enum()},
        ParamSpec{"prompt", ParamKind::String, 1, 0.0, nullptr, {}, nullptr, false, true},
        ParamSpec{"feather", ParamKind::Float, 1, 0.02},
        ParamSpec{"invert", ParamKind::Bool, 1, 0.0, nullptr, {}, nullptr, false, false, "pixels", {}, true},
        ParamSpec{"export_png", ParamKind::String, 1, 0.0, nullptr, {}, nullptr, false, true, "writes_file"},
        ParamSpec{"points", ParamKind::Points, 1, 0.0, nullptr, {}, nullptr, false, true},
        ParamSpec{"box", ParamKind::Float, 4, 0.0, nullptr, {}, nullptr, false, true}},
       true},
      {"colorbalancergb", BT_EN(colorbalancergb.enabled), BT_MASK(colorbalancergb.mask),
       {BT_F(colorbalancergb, shadows_Y, 0.0), BT_F(colorbalancergb, shadows_C, 0.0), BT_F(colorbalancergb, shadows_H, 0.0),
        BT_F(colorbalancergb, midtones_Y, 0.0), BT_F(colorbalancergb, midtones_C, 0.0), BT_F(colorbalancergb, midtones_H, 0.0),
        BT_F(colorbalancergb, highlights_Y, 0.0), BT_F(colorbalancergb, highlights_C, 0.0), BT_F(colorbalancergb, highlights_H, 0.0),
        BT_F(colorbalancergb, global_Y, 0.0), BT_F(colorbalancergb, global_C, 0.0), BT_F(colorbalancergb, global_H, 0.0),
        BT_F(colorbalancergb, shadows_weight, 1.0), BT_F(colorbalancergb, highlights_weight, 1.0),
        BT_F(colorbalancergb, chroma_shadows, 0.0), BT_F(colorbalancergb, chroma_midtones, 0.0),
        BT_F(colorbalancergb, chroma_highlights, 0.0), BT_F(colorbalancergb, chroma_global, 0.0),
        BT_F(colorbalancergb, saturation_shadows, 0.0), BT_F(colorbalancergb, saturation_midtones, 0.0),
        BT_F(colorbalancergb, saturation_highlights, 0.0), BT_F(colorbalancergb, saturation_global, 0.0),
        BT_F(colorbalancergb, brilliance_shadows, 0.0), BT_F(colorbalancergb, brilliance_midtones, 0.0),
        BT_F(colorbalancergb, brilliance_highlights, 0.0), BT_F(colorbalancergb, brilliance_global, 0.0),
        BT_F(colorbalancergb, mask_grey_fulcrum, 0.1845), BT_F(colorbalancergb, vibrance, 0.0),
        BT_F(colorbalancergb, contrast, 0.0), BT_F(colorbalancergb, grey_fulcrum, 0.1845),
        BT_F(colorbalancergb, hue_angle, 0.0),
        ParamSpec{"saturation_formula", ParamKind::Int, 1, 1.0, BT_AT(colorbalancergb.saturation_formula)}},
       true},
      {"colorequal", BT_EN(colorequal.enabled), BT_MASK(colorequal.mask), {}, true},
      // P18 Track B — Programmable Pro Color Engine (scene-referred Metal FP32).
      // fixed-count FP32 arrays (zero new ParamKind); the 9-knot tone ramps carry
      // a non-constant default (the identity ramp), so the op lowers from the
      // PipeState struct defaults instead of a scalar ParamSpec::def.
      {"curves", BT_EN(curves.enabled), BT_MASK(curves.mask),
       {ParamSpec{"luma", ParamKind::Float, 9, 0.0, BT_AT(curves.luma)},
        ParamSpec{"red", ParamKind::Float, 9, 0.0, BT_AT(curves.red)},
        ParamSpec{"green", ParamKind::Float, 9, 0.0, BT_AT(curves.green)},
        ParamSpec{"blue", ParamKind::Float, 9, 0.0, BT_AT(curves.blue)},
        ParamSpec{"hue_vs_hue", ParamKind::Float, 8, 0.0, BT_AT(curves.hue_vs_hue)},
        ParamSpec{"hue_vs_sat", ParamKind::Float, 8, 1.0, BT_AT(curves.hue_vs_sat)},
        ParamSpec{"hue_vs_luma", ParamKind::Float, 8, 0.0, BT_AT(curves.hue_vs_luma)}},
       true},
      // Shift/density parameters lead each op's parameter order: they are the
      // knobs that make the window itself observable, so the published contract
      // probes them first.
      {"colorslice", BT_EN(colorslice.enabled), BT_MASK(colorslice.mask),
       {BT_F(colorslice, hue_shift, 0.0), BT_F(colorslice, sat_shift, 0.0),
        BT_F(colorslice, luma_shift, 0.0), BT_F(colorslice, density, 0.0),
        BT_F(colorslice, hue_center, 30.0), BT_F(colorslice, hue_range, 60.0),
        BT_F(colorslice, chroma_min, 0.02), BT_F(colorslice, luma_min, 0.0),
        BT_F(colorslice, luma_max, 1.0), BT_F(colorslice, falloff, 0.35)}},
      {"skinuniformity", BT_EN(skinuniformity.enabled), BT_MASK(skinuniformity.mask),
       {BT_F(skinuniformity, hue_uniformity, 0.0), BT_F(skinuniformity, chroma_uniformity, 0.0),
        BT_F(skinuniformity, luma_uniformity, 0.0), BT_F(skinuniformity, smoothness, 0.35),
        BT_F(skinuniformity, anchor_hue, 42.0), BT_F(skinuniformity, anchor_chroma, 0.085),
        BT_F(skinuniformity, anchor_luma, 0.62), BT_F(skinuniformity, hue_range, 32.0)}},
      {"halation", BT_EN(halation.enabled), BT_MASK(halation.mask),
       {BT_F(halation, halation_strength, 0.0), BT_F(halation, bloom_strength, 0.0),
        BT_F(halation, threshold, 0.85), BT_F(halation, halation_radius, 12.0),
        BT_F(halation, halation_hue, 12.0), BT_F(halation, bloom_radius, 24.0)}},
      {"crop", BT_EN(crop.enabled), nullptr,
       {BT_F(crop, cx, 0.0), BT_F(crop, cy, 0.0), BT_F(crop, cw, 1.0), BT_F(crop, ch, 1.0)}},
      {"exposure", BT_EN(exposure.enabled), BT_MASK(exposure.mask),
       {ParamSpec{"exposure", ParamKind::Float, 1, 0.0, BT_AT(exposure.ev), {}, "ev"},
        BT_F(exposure, black, 0.0)},
       true},
      {"flip", BT_EN(flip.enabled), nullptr, {BT_I(flip, orientation, -1)}},
      {"rasterfile", nullptr, nullptr,
       {ParamSpec{"mode", ParamKind::Int}, ParamSpec{"path", ParamKind::String},
        ParamSpec{"file", ParamKind::String},
        ParamSpec{"space", ParamKind::String, 1, 0.0, nullptr, {}, nullptr, false, true, "pixels", {"sensor", "upright"}}},
       true},
      {"rgblevels", BT_EN(rgblevels.enabled), BT_MASK(rgblevels.mask),
       {ParamSpec{"black", ParamKind::Float, 1, 0.0, BT_AT(rgblevels.levels[0][0])},
        ParamSpec{"gray", ParamKind::Float, 1, 0.5, BT_AT(rgblevels.levels[0][1])},
        ParamSpec{"white", ParamKind::Float, 1, 1.0, BT_AT(rgblevels.levels[0][2])}},
       true, 0},
      {"temperature", BT_EN(temperature.enabled), nullptr,
       {ParamSpec{"red", ParamKind::Float, 1, 1.0},
        ParamSpec{"green", ParamKind::Float, 1, 1.0},
        ParamSpec{"blue", ParamKind::Float, 1, 1.0}},
       true, -1, "red and blue are stored as ratios to green"},
       // P18 Track A — non-destructive pro retouch (spot heal / clone / on-device
      // PatchMatch remove). `spots` is the structured spot catalog
      // ([{kind, x, y, src_x, src_y, radius, feather, opacity, space}]).
      {"retouch", BT_EN(retouch.enabled), BT_MASK(retouch.mask),
       {ParamSpec{"patchmatch_iters", ParamKind::Int, 1, 4.0, BT_AT(retouch.patchmatch_iters),
                  {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16}},
        ParamSpec{"spots", ParamKind::RetouchSpots, 1, 0.0, BT_AT(retouch.spots)}}},
  };
  // Append colorequal base array keys + 24 named scalar aliases (e.g. sat_red -> sat[0]).
  for (auto& spec : specs) {
    if (std::string(spec.op) != "colorequal") continue;
    spec.params = {
        BT_F(colorequal, hue_shift, 0.0),
        BT_F(colorequal, smoothing_hue, 1.0),
        BT_F(colorequal, threshold, 0.1),
        ParamSpec{"sat", ParamKind::Float, 8, 1.0, BT_AT(colorequal.sat)},
        ParamSpec{"hue", ParamKind::Float, 8, 0.0, BT_AT(colorequal.hue)},
        ParamSpec{"bright", ParamKind::Float, 8, 1.0, BT_AT(colorequal.bright)},
    };
    for (int i = 0; i < 8; ++i) {
      for (const char* prefix : {"sat", "hue", "bright"}) {
        // Static storage so ParamSpec::key pointer lives for process lifetime.
        static std::vector<std::string> kColorEqualKeyNames;
        kColorEqualKeyNames.reserve(24);
        kColorEqualKeyNames.push_back(std::string(prefix) + "_" + kColorEqualNames[i]);
        ParamSpec alias_spec;
        alias_spec.key = kColorEqualKeyNames.back().c_str();
        alias_spec.kind = ParamKind::Float;
        alias_spec.count = 1;
        alias_spec.def = (std::string(prefix) == "hue") ? 0.0 : 1.0;
        alias_spec.alias_of = std::string(prefix) + "[" + std::to_string(i) + "]";
        spec.params.push_back(std::move(alias_spec));
      }
    }
    break;
  }
  return specs;
}

static const std::vector<OpSpec>& op_specs() {
  static const std::vector<OpSpec> specs = build_all_op_specs();
  return specs;
}

#undef BT_AT
#undef BT_EN
#undef BT_MASK
#undef BT_F
#undef BT_I
#undef BT_X_F
#undef BT_X_I
#undef BT_X_B

static const OpSpec* find_op_spec(const std::string& op) {
  const std::string name = (op == "cacorrect") ? "cacorrectrgb" : op;
  for (const auto& s : op_specs()) if (name == s.op) return &s;
  return nullptr;
}

static bool op_accepts_key(const std::string& op, const std::string& key) {
  if (const auto* spec = find_op_spec(op)) {
    for (const auto& p : spec->params)
      if (key == p.key || (p.alias && key == p.alias)) return true;
    return false;
  }
  return true;
}

static void add_param_diag(std::vector<DiagnosticIssue>& diags, const std::string& code, const std::string& op,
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

static bool json_matches_kind(const JsonVal& v, ParamKind kind, bool strict_bool = false) {
  switch (kind) {
    case ParamKind::Bool: return strict_bool ? v.is_bool() : (v.is_bool() || v.is_num());
    case ParamKind::String: return v.is_str();
    case ParamKind::Int:
    case ParamKind::UInt: return v.is_num() && v.num == std::floor(v.num);
    case ParamKind::Float: return v.is_num();
    case ParamKind::Points: return v.is_arr();
    case ParamKind::RetouchSpots: return v.is_arr();
  }
  return false;
}

// A number is only usable if it survives the double -> float conversion the
// PipeState structs need: JSON can carry 1e100 or a huge exponent that silently
// becomes +Inf (or overflows an integer) after the cast.
static bool number_is_float_representable(double v) {
  if (!fp_bits_finite(v)) return false;
  const double max_f = double(std::numeric_limits<float>::max());
  return v >= -max_f && v <= max_f;
}

static bool number_is_int_representable(double v, bool is_unsigned) {
  if (!fp_bits_finite(v) || v != std::floor(v)) return false;
  if (is_unsigned) return v >= 0.0 && v <= double(std::numeric_limits<uint32_t>::max());
  return v >= double(std::numeric_limits<int32_t>::min()) && v <= double(std::numeric_limits<int32_t>::max());
}

// The single gate every scalar parameter passes through, whatever its kind.
static bool number_fits_kind(double v, ParamKind kind) {
  switch (kind) {
    case ParamKind::Float: return number_is_float_representable(v);
    case ParamKind::Int: return number_is_int_representable(v, false);
    case ParamKind::UInt: return number_is_int_representable(v, true);
    case ParamKind::Bool: return fp_bits_finite(v) && v >= 0.0 && v <= 1.0;
    case ParamKind::String:
    case ParamKind::Points:
    case ParamKind::RetouchSpots: return false;
  }
  return false;
}

static std::string number_convert_error(const std::string& key, double v, ParamKind kind) {
  if (!fp_bits_finite(v)) {
    return "Parameter '" + key + "' must be a finite JSON number (got " +
           std::string(fp_bits_nan(v) ? "NaN" : "Infinity") + ")";
  }
  if (kind == ParamKind::Int || kind == ParamKind::UInt) {
    return "Parameter '" + key + "' must be a whole number in the representable " +
           std::string(kind == ParamKind::UInt ? "unsigned 32-bit" : "signed 32-bit") + " integer range";
  }
  return "Parameter '" + key + "' is out of the representable range [-FLT_MAX, FLT_MAX]";
}

static void assign_param(const ParamSpec& p, void* dst, int idx, double v) {
  switch (p.kind) {
    case ParamKind::Float: static_cast<float*>(dst)[idx] = float(v); break;
    case ParamKind::Int: static_cast<int32_t*>(dst)[idx] = int32_t(std::llround(v)); break;
    case ParamKind::UInt: static_cast<uint32_t*>(dst)[idx] = uint32_t(std::llround(v)); break;
    case ParamKind::Bool: static_cast<bool*>(dst)[idx] = v != 0.0; break;
    case ParamKind::String:
    case ParamKind::Points:
    case ParamKind::RetouchSpots: break;
  }
}


// -----------------------------------------------------------------------------
// P18 Track A — `retouch.spots` contract (parse + canonical emit)
//
// Every spot is validated strictly: kind in {heal, clone, remove}, space in
// {upright, sensor}, finite x/y/src_x/src_y in [0, 1], radius in (0, 0.5],
// feather and opacity in [0, 1]. Anything else is a typed INVALID_PARAM_VALUE
// diagnostic, never a silent clamp.
// -----------------------------------------------------------------------------
static bool retouch_spot_kind_ok(const std::string& k) {
  return k == "heal" || k == "clone" || k == "remove";
}

static bool retouch_spot_space_ok(const std::string& s) {
  return s == "upright" || s == "sensor";
}

static bool retouch_spot_scalar(const JsonVal& e, const char* key, float def, float lo, float hi,
                                bool lo_open, const std::string& op, int32_t inst,
                                const std::string& ptr, std::vector<DiagnosticIssue>& diags,
                                float& out) {
  out = def;
  const JsonVal* v = e.get(key);
  if (!v) return true;
  if (!v->is_num()) {
    add_param_diag(diags, "INVALID_PARAM_VALUE", op, inst, ptr + "/" + key,
                   std::string("retouch spot field '") + key + "' must be a finite JSON number");
    return false;
  }
  const float f = float(v->num);
  const bool finite = fp_bits_finite(v->num) && std::isfinite(f);
  const bool lower_ok = lo_open ? (f > lo) : (f >= lo);
  if (!finite || !lower_ok || f > hi) {
    add_param_diag(diags, "INVALID_PARAM_VALUE", op, inst, ptr + "/" + key,
                   std::string("retouch spot field '") + key + "' must be finite and in " +
                       (lo_open ? std::string("(") : std::string("[")) + std::to_string(lo) + ", " +
                       std::to_string(hi) + "]");
    return false;
  }
  out = f;
  return true;
}

static void parse_retouch_spots(const OpSpec& spec, const JsonVal& v, int32_t inst,
                                const std::string& kp, std::vector<RetouchSpot>& out,
                                std::vector<DiagnosticIssue>& diags) {
  out.clear();
  if (!v.is_arr()) {
    add_param_diag(diags, "INVALID_PARAM_VALUE", spec.op, inst, kp,
                   "Parameter 'spots' for operation '" + std::string(spec.op) +
                       "' must be an array of spot objects");
    return;
  }
  for (size_t i = 0; i < v.arr.size(); ++i) {
    const JsonVal& e = v.arr[i];
    const std::string ptr = kp + "/" + std::to_string(i);
    if (!e.is_obj()) {
      add_param_diag(diags, "INVALID_PARAM_VALUE", spec.op, inst, ptr,
                     "retouch spot must be an object {kind, x, y, src_x, src_y, radius, feather, opacity, space}");
      continue;
    }
    // Strict schema (same as Studio Kernel): a typo'd spot key must fail loud
    // under --validate instead of silently collapsing to defaults.
    {
      static const char* const kSpotFields[] = {"kind", "space", "x", "y", "src_x",
                                                "src_y", "radius", "feather", "opacity"};
      bool unknown = false;
      for (const auto& kvp : e.obj) {
        bool known = false;
        for (const char* f : kSpotFields) {
          if (kvp.first == f) { known = true; break; }
        }
        if (!known) {
          add_param_diag(diags, "INVALID_PARAM_VALUE", spec.op, inst, ptr,
                         "retouch spot has unknown field '" + kvp.first +
                             "' (allowed: kind, space, x, y, src_x, src_y, radius, feather, opacity)");
          unknown = true;
          break;
        }
      }
      if (unknown) continue;
    }
    RetouchSpot s;
    const JsonVal* kv = e.get("kind");
    if (kv) {
      if (!kv->is_str()) {
        add_param_diag(diags, "INVALID_PARAM_VALUE", spec.op, inst, ptr + "/kind",
                       "retouch spot field 'kind' must be a string (heal, clone, remove)");
        continue;
      }
      s.kind = kv->str;
    }
    if (!retouch_spot_kind_ok(s.kind)) {
      add_param_diag(diags, "INVALID_PARAM_VALUE", spec.op, inst, ptr + "/kind",
                     "retouch spot kind '" + s.kind + "' must be one of heal, clone, remove");
      continue;
    }
    const JsonVal* sv = e.get("space");
    if (sv) {
      if (!sv->is_str()) {
        add_param_diag(diags, "INVALID_PARAM_VALUE", spec.op, inst, ptr + "/space",
                       "retouch spot field 'space' must be a string (upright, sensor)");
        continue;
      }
      s.space = sv->str;
    }
    if (!retouch_spot_space_ok(s.space)) {
      add_param_diag(diags, "INVALID_PARAM_VALUE", spec.op, inst, ptr + "/space",
                     "retouch spot space '" + s.space + "' must be one of upright, sensor");
      continue;
    }
    bool ok = true;
    ok = ok && retouch_spot_scalar(e, "x", s.x, 0.0f, 1.0f, false, spec.op, inst, ptr, diags, s.x);
    ok = ok && retouch_spot_scalar(e, "y", s.y, 0.0f, 1.0f, false, spec.op, inst, ptr, diags, s.y);
    ok = ok && retouch_spot_scalar(e, "src_x", s.src_x, 0.0f, 1.0f, false, spec.op, inst, ptr, diags, s.src_x);
    ok = ok && retouch_spot_scalar(e, "src_y", s.src_y, 0.0f, 1.0f, false, spec.op, inst, ptr, diags, s.src_y);
    ok = ok && retouch_spot_scalar(e, "radius", s.radius, 0.0f, 0.5f, true, spec.op, inst, ptr, diags, s.radius);
    ok = ok && retouch_spot_scalar(e, "feather", s.feather, 0.0f, 1.0f, false, spec.op, inst, ptr, diags, s.feather);
    ok = ok && retouch_spot_scalar(e, "opacity", s.opacity, 0.0f, 1.0f, false, spec.op, inst, ptr, diags, s.opacity);
    if (!ok) continue;
    out.push_back(std::move(s));
  }
}

static void emit_retouch_spots_json(std::ostringstream& os, const std::vector<RetouchSpot>& spots) {
  os << "[";
  for (size_t i = 0; i < spots.size(); ++i) {
    const RetouchSpot& s = spots[i];
    if (i) os << ",";
    os << "{\"kind\":\"" << json_escape(s.kind) << "\",\"x\":";
    emit_json_number(os, s.x, "retouch.spots.x");
    os << ",\"y\":";
    emit_json_number(os, s.y, "retouch.spots.y");
    os << ",\"src_x\":";
    emit_json_number(os, s.src_x, "retouch.spots.src_x");
    os << ",\"src_y\":";
    emit_json_number(os, s.src_y, "retouch.spots.src_y");
    os << ",\"radius\":";
    emit_json_number(os, s.radius, "retouch.spots.radius");
    os << ",\"feather\":";
    emit_json_number(os, s.feather, "retouch.spots.feather");
    os << ",\"opacity\":";
    emit_json_number(os, s.opacity, "retouch.spots.opacity");
    os << ",\"space\":\"" << json_escape(s.space) << "\"}";
  }
  os << "]";
}

static void apply_op_spec(const OpSpec& spec, PipeState& st, const JsonVal* params, int32_t inst,
                           const std::string& ptr) {
  if (!params || !params->is_obj()) return;
  for (const auto& p : spec.params) {
    if (!p.at) continue;
    void* dst = p.at(st);
    // P18 Track A — the structured retouch spot array is the one non-scalar kind.
    if (p.kind == ParamKind::RetouchSpots) {
      const JsonVal* v = params->get(p.key);
      if (!v && p.alias) v = params->get(p.alias);
      if (!v) continue;
      parse_retouch_spots(spec, *v, inst, ptr + "/params/" + p.key,
                          *static_cast<std::vector<RetouchSpot>*>(dst), st.diagnostics);
      continue;
    }
    if (p.kind == ParamKind::String) {
      *static_cast<std::string*>(dst) = std::string();
    } else {
      for (int i = 0; i < p.count; ++i) assign_param(p, dst, i, p.def);
    }
    const JsonVal* v = params->get(p.key);
    if (!v && p.alias) v = params->get(p.alias);
    if (!v) continue;
    const std::string kp = ptr + "/params/" + p.key;
    if (p.count > 1) {
      bool ok = v->is_arr() && int(v->arr.size()) == p.count;
      for (size_t i = 0; ok && i < v->arr.size(); ++i) {
        ok = json_matches_kind(v->arr[i], p.kind) && number_fits_kind(v->arr[i].num, p.kind);
      }
      if (!ok) {
        add_param_diag(st.diagnostics, "INVALID_PARAM_VALUE", spec.op, inst, kp,
                       "Parameter '" + std::string(p.key) + "' for operation '" + spec.op + "' must be an array of " +
                           std::to_string(p.count) + " finite numbers in the representable range");
        continue;
      }
      for (int i = 0; i < p.count; ++i) assign_param(p, dst, i, v->arr[size_t(i)].num);
      continue;
    }
    if (!json_matches_kind(*v, p.kind)) {
      add_param_diag(st.diagnostics, "INVALID_PARAM_VALUE", spec.op, inst, kp,
                     "Parameter '" + std::string(p.key) + "' for operation '" + spec.op + "' has the wrong type");
      continue;
    }
    if (p.kind == ParamKind::String) {
      *static_cast<std::string*>(dst) = v->str;
      continue;
    }
    const double num = v->is_bool() ? (v->b ? 1.0 : 0.0) : v->num;
    if (!number_fits_kind(num, p.kind)) {
      add_param_diag(st.diagnostics, "INVALID_PARAM_VALUE", spec.op, inst, kp,
                     number_convert_error(std::string(p.key), num, p.kind) + " for operation '" + spec.op + "'");
      continue;
    }
    if (!p.values.empty() && std::find(p.values.begin(), p.values.end(), int(num)) == p.values.end()) {
      std::string allowed;
      for (int a : p.values) allowed += (allowed.empty() ? "" : ", ") + std::to_string(a);
      add_param_diag(st.diagnostics, "INVALID_PARAM_VALUE", spec.op, inst, kp,
                     "Parameter '" + std::string(p.key) + "' for operation '" + spec.op +
                         "' only supports: " + allowed);
      continue;
    }
    assign_param(p, dst, 0, num);
  }
  // Every operation that owns a ModuleMask parses the shared mask contract from
  // the operation object itself (see apply_op_obj), so a masked edit survives
  // dump/recompile for all mask-capable operations.
}

static int64_t canonical_enum(const ParamSpec& p, int64_t v) {
  if (p.values.empty() || std::find(p.values.begin(), p.values.end(), int(v)) != p.values.end()) return v;
  return int64_t(p.def);
}

static void emit_param_value(std::ostringstream& os, const ParamSpec& p, const void* src, int idx) {
  switch (p.kind) {
    case ParamKind::Float: emit_json_number(os, static_cast<const float*>(src)[idx], p.key); break;
    case ParamKind::Int: emit_json_number(os, canonical_enum(p, static_cast<const int32_t*>(src)[idx])); break;
    case ParamKind::UInt: emit_json_number(os, canonical_enum(p, static_cast<const uint32_t*>(src)[idx])); break;
    case ParamKind::Bool: os << (static_cast<const bool*>(src)[idx] ? "true" : "false"); break;
    case ParamKind::String: os << "\"" << json_escape(*static_cast<const std::string*>(src)) << "\""; break;
    case ParamKind::Points: break;
    case ParamKind::RetouchSpots: break;
  }
}

static void emit_mask_for(std::ostringstream& os, const OpSpec& spec, PipeState& st) {
  if (!spec.mask) return;
  const ModuleMask& m = *spec.mask(st);
  if (!mask_is_meaningful(m)) return;
  os << ",\"mask\":";
  emit_mask_json(os, m);
}

// Emits the `"params":{...}` fragment of an OpSpec exactly once, so every
// hand-written multi-instance emitter (exposure, colorbalancergb, toneequal) is
// guaranteed to publish the same contract as the generic single-instance path.
// `include_native_only` is false for every *rendered* surface (agent params), and
// true for the `.btgrade`/canonical dump writer so carried struct fields reach the
// document (and the GradeGraph) and can be re-packaged byte-for-byte. The op
// catalog publishes carried keys too, but always with `"effect":"carried"` so no
// reader mistakes them for a pixel-changing knob.
static void emit_spec_params(std::ostringstream& os, const OpSpec& spec, PipeState& st,
                             bool include_native_only = false) {
  os << "\"params\":{";
  bool first = true;
  for (const auto& p : spec.params) {
    if (!p.at) continue;
    if (p.native_only && !include_native_only) continue;
    os << (first ? "" : ",") << "\"" << p.key << "\":";
    first = false;
    const void* src = p.at(st);
    // P18 Track A — structured retouch spot array.
    if (p.kind == ParamKind::RetouchSpots) {
      emit_retouch_spots_json(os, *static_cast<const std::vector<RetouchSpot>*>(src));
      continue;
    }
    if (p.count > 1) {
      os << "[";
      for (int k = 0; k < p.count; ++k) {
        if (k) os << ",";
        emit_param_value(os, p, src, k);
      }
      os << "]";
    } else {
      emit_param_value(os, p, src, 0);
    }
  }
  os << "}";
}

static void emit_op_spec_json(std::ostringstream& os, const OpSpec& spec, PipeState& st,
                              bool include_native_only = false) {
  os << "    {\"op\":\"" << spec.op << "\",\"enabled\":true,";
  emit_spec_params(os, spec, st, include_native_only);
  emit_mask_for(os, spec, st);
  os << "}";
}

}  // namespace

// ---------------------------------------------------------------------------
// Public engine op/param catalog — one table for --print-schema,
// lower_edit_spec, Studio Kernel and the desktop GUI.
// ---------------------------------------------------------------------------
namespace {

// Operations PipeState can instantiate more than once (dedicated instance
// vectors in the pipeline state). One authority for the CLI, the agent RPC and
// the Studio kernel.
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
    // P18 Track A — structured retouch spot list.
    case ParamKind::RetouchSpots: return "spots";
    case ParamKind::Int:
    case ParamKind::UInt: return "integer";
  }
  return "number";
}

}  // namespace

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
        // A ParamSpec alias ("gray" -> grey_source, "ev" -> exposure) is published
        // as its own entry pointing at the canonical key.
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
  // 'cacorrect' is the historical alias of the same module.
  const std::string name = (op == "cacorrect") ? "cacorrectrgb" : op;
  for (const auto& m : engine_op_catalog()) {
    if (m.op == name) return &m;
  }
  return nullptr;
}

bool engine_op_known(const std::string& op) { return find_engine_op(op) != nullptr; }

bool engine_applies_op(const std::string& op) {
  if (find_engine_op(op) != nullptr) return true;
  // Baseline modules are applied by the raw loader / colour pipeline rather than
  // by a parameterized IOP, so they are not part of the op catalog but are still
  // fully executed: rawprepare (levels + crop), demosaic (RCD / EXIF geometry),
  // colorin / colorout (ICC in/out), gamma (display curve) and highlights.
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
  // Array-slot aliases ("sat_red" -> "sat[0]"): the metadata lives on the
  // canonical array parameter, the index names the slot the alias writes to.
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

std::string engine_op_catalog_json() {
  std::ostringstream os;
  os << std::setprecision(std::numeric_limits<float>::max_digits10);
  os << "{";
  bool first_op = true;
  for (const auto& m : engine_op_catalog()) {
    os << (first_op ? "" : ",") << "\n      \"" << m.op << "\": {";
    first_op = false;
    os << "\"mask\":" << (m.mask ? "true" : "false");
    if (!m.normalized.empty()) os << ",\"normalized\":\"" << json_escape(m.normalized) << "\"";
    if (m.multi_instance) os << ",\"multi_instance\":true";
    os << ",\"params\":{";
    // One entry per accepted key, emitted once: a canonical parameter first,
    // then its aliases with `alias_of` pointing back at it. Carried struct
    // fields are published with `"effect":"carried"` — accepted, validated and
    // re-emitted verbatim, but never advertised as a rendered knob.
    bool first_param = true;
    for (const auto& p : m.params) {
      os << (first_param ? "" : ",") << "\"" << p.key << "\":{\"type\":\"" << p.type << "\"";
      first_param = false;
      if (p.count > 1) os << ",\"count\":" << p.count;
      if (!p.values.empty()) {
        os << ",\"enum\":[";
        for (size_t k = 0; k < p.values.size(); ++k) os << (k ? "," : "") << p.values[k];
        os << "]";
      }
      if (!p.allowed.empty()) {
        os << ",\"allowed\":[";
        for (size_t k = 0; k < p.allowed.size(); ++k)
          os << (k ? "," : "") << "\"" << json_escape(p.allowed[k]) << "\"";
        os << "]";
      }
      if (!p.alias_of.empty()) os << ",\"alias_of\":\"" << json_escape(p.alias_of) << "\"";
      if (p.optional) os << ",\"optional\":true";
      if (p.effect != "pixels") os << ",\"effect\":\"" << json_escape(p.effect) << "\"";
      if (p.has_default) {
        os << ",\"default\":";
        if (p.type == "boolean") {
          os << (p.default_value != 0.0 ? "true" : "false");
        } else if (p.type == "integer") {
          os << int64_t(std::llround(p.default_value));
        } else {
          os << (std::isfinite(p.default_value) ? p.default_value : 0.0);
        }
      }
      os << "}";
    }
    os << "}}";
  }
  os << "\n    }";
  return os.str();
}

static std::string json_string_array(const char* const* items, std::size_t count) {
  std::string out = "[";
  for (std::size_t i = 0; i < count; ++i) {
    if (i) out += ",";
    out += "\"" + json_escape(items[i]) + "\"";
  }
  out += "]";
  return out;
}

std::string engine_mask_schema_json() {
  std::ostringstream os;
  os << std::setprecision(std::numeric_limits<float>::max_digits10);
  // Every enum list (space, shapes, shape_ops, blend_modes, combine, ai.modes)
  // is generated from the canonical tables in module_catalog.h so schema,
  // validate_mask_json(), and runtime execution cannot drift.
  os << "{\"space\":" << json_string_array(kSupportedMaskSpaces, kSupportedMaskSpaceCount)
     << ",\"default_space\":\"upright\""
     << ",\"shapes\":" << json_string_array(kSupportedMaskShapeTypes, kSupportedMaskShapeTypeCount)
     << ",\"shape_ops\":" << json_string_array(kSupportedMaskShapeOps, kSupportedMaskShapeOpCount)
     << ",\"shape_fields\":[\"type\",\"cx\",\"cy\",\"rx\",\"ry\",\"radius\",\"width\",\"rotation_deg\",\"feather\","
     << "\"opacity\",\"invert\",\"op\",\"points\"]"
     << ",\"shape_notes\":{\"brush\":\"stroke half-width uses width*0.5, rx, or radius (default half-width "
     << kDefaultBrushHalfWidth
     << " when omitted); points must be [x,y] or {x,y} pairs (3-tuple [x,y,r] is rejected with INVALID_MASK_BRUSH_POINT)\","
     << "\"box_or_rect\":\"rectangular shapes are unsupported as type='box'|'rect'; use a 4-point 'path' [[x0,y0],[x1,y0],[x1,y1],[x0,y1]]\"}"
     << ",\"brush_defaults\":{\"default_half_width\":" << kDefaultBrushHalfWidth
     << ",\"width_fields\":[\"width\",\"rx\",\"radius\"],\"points_format\":\"[x,y] or {x,y}\"}"
     << ",\"parametric_channels\":[\"Jz\",\"Cz\",\"hz\",\"gray\",\"red\",\"green\",\"blue\"]"
     << ",\"parametric_fields\":[\"min\",\"low\",\"high\",\"max\",\"boost\",\"feather\",\"blur\"]"
     << ",\"parametric_notes\":{\"hz\":\"normalized [0.0, 1.0] = degrees / 360.0 (values outside [0, 1] fail with INVALID_PARAMETRIC_HZ_RANGE)\"},"
     << "\"raster\":{\"fields\":[\"source\",\"instance\",\"id\",\"invert\"],"
     << "\"sources\":[\"rasterfile\"],\"spaces\":"
     << json_string_array(kSupportedMaskSpaces, kSupportedMaskSpaceCount)
     << ",\"default_space\":\"sensor\"},"
     << "\"ai\":{\"modes\":" << json_string_array(kSupportedAiModes, kSupportedAiModeCount) << ","
     << "\"fields\":[\"mode\",\"prompt\",\"feather\",\"invert\",\"points\",\"box\"],"
     << "\"requirements\":{\"text\":\"requires non-empty string prompt\",\"exemplar\":\"requires normalized box [x0,y0,x1,y1] with x1>x0, y1>y0\"}},"
     << "\"blend_modes\":" << json_string_array(kSupportedMaskBlendModes, kSupportedMaskBlendModeCount)
     << ",\"combine\":" << json_string_array(kSupportedMaskCombines, kSupportedMaskCombineCount)
     << ",\"combine_notes\":{\"exclusive\":\"intersect ai with drawn/parametric/raster masks\","
     << "\"inclusive\":\"union ai with drawn/parametric/raster masks (distinct from shapes[].op)\"}}";
  return os.str();
}

bool validate_mask_json(const JsonVal& jmask,
                        std::vector<DiagnosticIssue>& diags,
                        const std::string& ptr,
                        const std::string& op,
                        int32_t inst) {
  return validate_mask_json_impl(jmask, diags, ptr, op, inst);
}

std::string emit_mask_json_text(const ModuleMask& mask) {
  std::ostringstream os;
  os << std::setprecision(std::numeric_limits<float>::max_digits10);
  emit_mask_json(os, mask);
  return os.str();
}

std::string json_escape(const std::string& s) {
  std::string out;
  out.reserve(s.size() + 4);
  for (unsigned char c : s) {
    switch (c) {
      case '"': out += "\\\""; break;
      case '\\': out += "\\\\"; break;
      case '\b': out += "\\b"; break;
      case '\f': out += "\\f"; break;
      case '\n': out += "\\n"; break;
      case '\r': out += "\\r"; break;
      case '\t': out += "\\t"; break;
      default:
        if (c < 0x20) {
          char buf[8];
          std::snprintf(buf, sizeof(buf), "\\u%04x", c);
          out += buf;
        } else {
          out.push_back(char(c));
        }
    }
  }
  return out;
}

void upright_to_sensor_point(float ux, float uy, int32_t exif_orient, float& sx, float& sy) {
  switch (exif_orient) {
    case 3:  // 180 deg
      sx = 1.0f - ux;
      sy = 1.0f - uy;
      break;
    case 6:  // 90 CW display -> sensor x = uy, sensor y = 1 - ux
      sx = uy;
      sy = 1.0f - ux;
      break;
    case 8:  // 90 CCW display (Sony vertical portrait!) -> sensor x = 1 - uy, sensor y = ux
      sx = 1.0f - uy;
      sy = ux;
      break;
    default:
      sx = ux;
      sy = uy;
      break;
  }
}

void sensor_to_upright_point(float sx, float sy, int32_t exif_orient, float& ux, float& uy) {
  switch (exif_orient) {
    case 3:
      ux = 1.0f - sx;
      uy = 1.0f - sy;
      break;
    case 6:
      ux = 1.0f - sy;
      uy = sx;
      break;
    case 8:
      ux = sy;
      uy = 1.0f - sx;
      break;
    default:
      ux = sx;
      uy = sy;
      break;
  }
}

float upright_to_sensor_angle_deg(float deg, int32_t exif_orient) {
  switch (exif_orient) {
    case 3: return deg + 180.0f;
    case 6: return deg - 90.0f;
    case 8: return deg + 90.0f;
    default: return deg;
  }
}

float deg_to_rad(float deg) {
  // -ffast-math may reassociate `deg * pi / 180`; the volatile hops force the
  // double-precision evaluation order so every caller rounds identically.
  volatile float d = deg;
  volatile double r = static_cast<double>(d) * 3.14159265358979323846 / 180.0;
  return static_cast<float>(r);
}

float rad_to_deg(float rad) {
  volatile float r = rad;
  volatile double d = static_cast<double>(r) * 180.0 / 3.14159265358979323846;
  return static_cast<float>(d);
}

std::string serialize_pipestate_to_json(const PipeState& in_state, bool include_native_only) {
  PipeState st = in_state;
  g_emit_nonfinite_seen = false;
  g_emit_nonfinite_detail.clear();

  std::ostringstream os;
  os << std::setprecision(std::numeric_limits<float>::max_digits10);
  os << "{\n";
  os << "  \"schema_version\": \"1.0.0\",\n";
  os << "  \"ops\": [\n";
  bool first = true;
  auto sep = [&]() { if (!first) os << ",\n"; first = false; };
  auto emit_spec = [&](const char* op) {
    const OpSpec* spec = find_op_spec(op);
    if (!spec || !*spec->enabled(st)) return;
    sep();
    emit_op_spec_json(os, *spec, st, include_native_only);
  };
  // Shared mask tail so the hand-written emit paths below use the exact same
  // contract as emit_op_spec_json().
  auto emit_mask_tail = [&](const ModuleMask& m) {
    if (!mask_is_meaningful(m)) return;
    os << ",\"mask\":";
    emit_mask_json(os, m);
  };
  // toneequal is multi-instance (each instance carries its own curve + mask), so
  // it gets the same explicit instance emit as exposure and colorbalancergb
  // instead of collapsing onto the single-instance slot.
  auto emit_te = [&](const ToneEqualParams& te, bool with_instance) {
    const OpSpec* spec = find_op_spec("toneequal");
    if (!spec) return;
    PipeState one = st;
    one.toneequal = te;
    sep();
    os << "    {\"op\":\"toneequal\",\"enabled\":" << (te.enabled ? "true" : "false");
    if (with_instance)
      os << ",\"instance\":" << te.multi_priority << ",\"multi_name\":\"" << json_escape(te.multi_name) << "\"";
    os << ",";
    emit_spec_params(os, *spec, one, include_native_only);
    emit_mask_tail(te.mask);
    os << "}";
  };
  auto emit_cb = [&](const ColorBalanceRGBParams& cb, bool with_instance) {
    const OpSpec* spec = find_op_spec("colorbalancergb");
    if (!spec) return;
    PipeState one = st;
    one.colorbalancergb = cb;
    sep();
    os << "    {\"op\":\"colorbalancergb\",\"enabled\":" << (cb.enabled ? "true" : "false");
    if (with_instance)
      os << ",\"instance\":" << cb.multi_priority << ",\"multi_name\":\"" << json_escape(cb.multi_name) << "\"";
    os << ",";
    emit_spec_params(os, *spec, one, include_native_only);
    emit_mask_tail(cb.mask);
    os << "}";
  };

  if (st.temperature.enabled && st.temperature.override_wb) {
    sep();
    const float green = st.temperature.mul[1];
    os << "    {\"op\":\"temperature\",\"enabled\":true,\"params\":{\"red\":";
    emit_json_number(os, st.temperature.mul[0] * green, "temperature.red");
    os << ",\"green\":";
    emit_json_number(os, green, "temperature.green");
    os << ",\"blue\":";
    emit_json_number(os, st.temperature.mul[2] * green, "temperature.blue");
    os << "}}";
  }
  emit_spec("flip");
  for (const auto& rf : st.rasterfiles) {
    sep();
    os << "    {\"op\":\"rasterfile\",\"enabled\":" << (rf.enabled ? "true" : "false")
       << ",\"instance\":" << rf.multi_priority
       << ",\"multi_name\":\"" << json_escape(rf.multi_name)
       << "\",\"params\":{\"mode\":" << rf.mode
       << ",\"path\":\"" << json_escape(rf.path)
       << "\",\"file\":\"" << json_escape(rf.file)
       << "\",\"space\":\"" << json_escape(rf.space.empty() ? "sensor" : rf.space) << "\"}}";
  }
  if (!st.exposure_instances.empty()) {
    for (const auto& ep : st.exposure_instances) {
      sep();
      os << "    {\"op\":\"exposure\",\"enabled\":" << (ep.enabled ? "true" : "false")
         << ",\"instance\":" << ep.multi_priority
         << ",\"multi_name\":\"" << json_escape(ep.multi_name)
         << "\",\"params\":{\"black\":";
      emit_json_number(os, ep.black, "exposure.black");
      os << ",\"exposure\":";
      emit_json_number(os, ep.ev, "exposure.exposure");
      os << "}";
      emit_mask_tail(ep.mask);
      os << "}";
    }
  } else if (st.exposure.enabled) {
    sep();
    os << "    {\"op\":\"exposure\",\"enabled\":true,\"instance\":0,\"params\":{\"exposure\":";
    emit_json_number(os, st.exposure.ev, "exposure.exposure");
    os << ",\"black\":";
    emit_json_number(os, st.exposure.black, "exposure.black");
    os << "}";
    emit_mask_tail(st.exposure.mask);
    os << "}";
  }
  emit_spec("crop");
  if (!st.toneequal_instances.empty()) {
    for (const auto& te : st.toneequal_instances) emit_te(te, true);
  } else {
    emit_spec("toneequal");
  }
  for (const char* op : {"denoiseprofile", "diffuse", "hazeremoval", "lens", "channelmixerrgb"})
    emit_spec(op);
  if (st.colorequal.enabled) {
    sep();
    os << "    {\"op\":\"colorequal\",\"enabled\":true,\"params\":{\"hue_shift\":";
    emit_json_number(os, st.colorequal.hue_shift, "colorequal.hue_shift");
    os << ",\"smoothing_hue\":";
    emit_json_number(os, st.colorequal.smoothing_hue, "colorequal.smoothing_hue");
    os << ",\"threshold\":";
    emit_json_number(os, st.colorequal.threshold, "colorequal.threshold");
    os << ",\"sat\":[";
    for (int i = 0; i < 8; ++i) {
      if (i) os << ",";
      emit_json_number(os, st.colorequal.sat[i], "colorequal.sat");
    }
    os << "],\"hue\":[";
    for (int i = 0; i < 8; ++i) {
      if (i) os << ",";
      emit_json_number(os, st.colorequal.hue[i], "colorequal.hue");
    }
    os << "],\"bright\":[";
    for (int i = 0; i < 8; ++i) {
      if (i) os << ",";
      emit_json_number(os, st.colorequal.bright[i], "colorequal.bright");
    }
    os << "]}";
    emit_mask_tail(st.colorequal.mask);
    os << "}";
  }
  if (!st.colorbalancergb_instances.empty()) {
    for (const auto& cb : st.colorbalancergb_instances) emit_cb(cb, true);
  } else if (st.colorbalancergb.enabled) {
    emit_cb(st.colorbalancergb, false);
  }
  for (const char* op : {"hotpixels", "rawdenoise", "cacorrectrgb", "ashift", "primaries"}) emit_spec(op);
  if (st.rgblevels.enabled) {
    sep();
    os << "    {\"op\":\"rgblevels\",\"enabled\":true,\"params\":{\"black\":";
    emit_json_number(os, st.rgblevels.levels[0][0], "rgblevels.black");
    os << ",\"gray\":";
    emit_json_number(os, st.rgblevels.levels[0][1], "rgblevels.gray");
    os << ",\"white\":";
    emit_json_number(os, st.rgblevels.levels[0][2], "rgblevels.white");
    os << "}";
    emit_mask_tail(st.rgblevels.mask);
    os << "}";
  }
  for (const char* op : {"colorharmonizer", "contrastntexture", "lut3d", "negadoctor", "spektrafilm", "monochrome",
                         "colorcontrast", "splittoning", "graduatednd", "blurs", "bilat", "nlmeans", "sharpen",
                         "highpass", "lowpass", "soften", "censorize", "borders", "enlargecanvas", "dither",
                         "vignette", "grain", "sigmoid", "agx", "filmicrgb", "ai_raw_denoise", "ai_denoise",
                         // P18 Track A: non-destructive retouch
                         "retouch",
                         // P18 Track B: Programmable Pro Color Engine
                         "curves", "colorslice", "skinuniformity", "halation"})
    emit_spec(op);
  if (st.ane.mask.enabled) {
    sep();
    os << "    {\"op\":\"ai_mask\",\"enabled\":true,\"params\":{\"mode\":\""
       << json_escape(st.ane.mask.mode) << "\"";
    if (!st.ane.mask.prompt.empty()) {
      os << ",\"prompt\":\"" << json_escape(st.ane.mask.prompt) << "\"";
    }
    os << ",\"invert\":"
       << (st.ane.mask.invert ? "true" : "false") << ",\"feather\":";
    emit_json_number(os, st.ane.mask.feather, "ai_mask.feather");
    if (!st.ane.mask.export_png_path.empty())
      os << ",\"export_png\":\"" << json_escape(st.ane.mask.export_png_path) << "\"";
    if (!st.ane.mask.points.empty()) {
      os << ",\"points\":[";
      for (size_t i = 0; i < st.ane.mask.points.size(); ++i) {
        if (i) os << ",";
        os << "{\"x\":";
        emit_json_number(os, st.ane.mask.points[i].x, "ai_mask.points.x");
        os << ",\"y\":";
        emit_json_number(os, st.ane.mask.points[i].y, "ai_mask.points.y");
        os << ",\"label\":" << st.ane.mask.points[i].label << "}";
      }
      os << "]";
    }
    if (st.ane.mask.has_box) {
      os << ",\"box\":[";
      for (int i = 0; i < 4; ++i) {
        if (i) os << ",";
        emit_json_number(os, st.ane.mask.box[i], "ai_mask.box");
      }
      os << "]";
    }
    os << "}}";
  }
  for (const auto& lay : st.layers) {
    const OpSpec* lspec = find_op_spec(lay.op);
    sep();
    os << "    {\"op\":\"" << json_escape(lay.op) << "\",\"enabled\":"
       << (lay.enabled ? "true" : "false") << ",\"instance\":" << lay.priority
       << ",\"multi_name\":\"" << json_escape(lay.multi_name) << "\"";
    if (lay.op == "exposure") {
      os << ",\"params\":{\"black\":";
      emit_json_number(os, lay.exposure.black, "exposure.black");
      os << ",\"exposure\":";
      emit_json_number(os, lay.exposure.ev, "exposure.exposure");
      os << "}";
      emit_mask_tail(lay.mask);
    } else if (lay.op == "colorequal") {
      const ColorEqualParams& ce = lay.colorequal;
      os << ",\"params\":{\"hue_shift\":";
      emit_json_number(os, ce.hue_shift, "colorequal.hue_shift");
      os << ",\"smoothing_hue\":";
      emit_json_number(os, ce.smoothing_hue, "colorequal.smoothing_hue");
      os << ",\"threshold\":";
      emit_json_number(os, ce.threshold, "colorequal.threshold");
      os << ",\"sat\":[";
      for (int i = 0; i < 8; ++i) {
        if (i) os << ",";
        emit_json_number(os, ce.sat[i], "colorequal.sat");
      }
      os << "],\"hue\":[";
      for (int i = 0; i < 8; ++i) {
        if (i) os << ",";
        emit_json_number(os, ce.hue[i], "colorequal.hue");
      }
      os << "],\"bright\":[";
      for (int i = 0; i < 8; ++i) {
        if (i) os << ",";
        emit_json_number(os, ce.bright[i], "colorequal.bright");
      }
      os << "]}";
      emit_mask_tail(lay.mask);
    } else if (lspec) {
      PipeState one = st;
      if (lay.op == "toneequal") one.toneequal = lay.toneequal;
      else if (lay.op == "colorbalancergb") one.colorbalancergb = lay.colorbalancergb;
      else if (lay.op == "channelmixerrgb") one.channelmixerrgb = lay.channelmixer;
      else if (lay.op == "curves") one.curves = lay.curves;
      else if (lay.op == "colorslice") one.colorslice = lay.colorslice;
      else if (lay.op == "skinuniformity") one.skinuniformity = lay.skinuniformity;
      else if (lay.op == "lut3d") one.lut3d = lay.lut3d;
      os << ",";
      emit_spec_params(os, *lspec, one, include_native_only);
      emit_mask_tail(lay.mask);
    }
    os << "}";
  }
  emit_spec("ai_upscale");
  os << "\n  ]\n}\n";
  return os.str();
}

namespace {

// Flattens one canonical point list ([{x,y,label},...] or [[x,y],...]) into the
// engine's x,y,label triple encoding used by DeclarativeParam::nums.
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

// P18 Track A — retouch spots ride the canonical graph as 9-float records
// [kind(0=heal,1=clone,2=remove), space(0=upright,1=sensor), x, y, src_x,
// src_y, radius, feather, opacity], the same flattening trick `points` uses.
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
  // P18 Track A — structured retouch spots.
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

}  // namespace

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

static bool parse_strict_csv_floats(const std::string& s,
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
    // Reject hex floats / NaN / Inf text forms explicitly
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

// -----------------------------------------------------------------------------
// Custom-operation parameter validation.
//
// The operations handled outside OpSpec (exposure, temperature, flip, crop,
// rgblevels, rasterfile, ai_mask, colorequal, colorbalancergb) used to read their
// fields with JsonVal::get_f()/get_i(), which silently falls back to a default on
// a type mismatch and happily converts 1e400 into a float infinity. This routine
// is the single gate in front of them: it enforces the declared type, the exact
// array length, the finite/representable float range and alias consistency.
static const ParamSpec* find_param_spec(const OpSpec& spec, const std::string& key) {
  for (const auto& p : spec.params) {
    if (key == p.key || (p.alias && key == p.alias)) return &p;
  }
  return nullptr;
}

static void validate_op_aliases(const OpSpec& spec,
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

static void validate_custom_params(const OpSpec& spec,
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
        // `ai.mode` has its own boundary code so an agent can branch on it
        // instead of pattern-matching a message.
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

  // Mode-dependent required fields for standalone `ai_mask` op.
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

bool lower_edit_spec(const std::string& json_text,
                     const RawImageInfo* raw_info_opt,
                     PipeState& out_state,
                     std::string& err) {
  JsonVal root;
  JsonParser parser(json_text);
  if (!parser.parse(root, err) || !root.is_obj()) {
    if (err.empty()) err = "Edit spec JSON root must be an object";
    DiagnosticIssue d{"error", "JSON_PARSE", "", 0, "", 0, "", err};
    out_state.diagnostics.push_back(std::move(d));
    return false;
  }

  const bool transform_to_sensor = (raw_info_opt != nullptr);
  const int32_t exif_orient = raw_info_opt ? raw_info_opt->exif_orientation
                                           : root.get_i("exif_orientation", 1);

  auto apply_op_obj = [&](PipeState& dst, const JsonVal& jo, const std::string& ptr) {
    const std::string op = jo.get_s("op", "");
    const bool enabled = jo.get_b("enabled", true);
    const int32_t inst = jo.get_i("instance", 0);
    const std::string mname = jo.get_s("multi_name", "");
    const JsonVal* params = jo.get("params");
    const JsonVal* raw_mask = jo.get("mask");
    const JsonVal* mask = (raw_mask && raw_mask->kind != JsonVal::Null) ? raw_mask : nullptr;
    const OpSpec* spec = find_op_spec(op);

    if (params && params->is_obj()) {
      for (const auto& [key, value] : params->obj) {
        (void)value;
        if (!op_accepts_key(op, key)) {
          add_param_diag(dst.diagnostics, "UNKNOWN_PARAM", op, inst, ptr + "/params/" + key,
                         "Unknown parameter '" + key + "' for operation '" + op +
                             "'; check for a typo or consult --print-schema");
        }
      }
      if (spec) {
        if (spec->custom_lowering) {
          validate_custom_params(*spec, *params, inst, ptr, dst.diagnostics);
        } else {
          validate_op_aliases(*spec, *params, inst, ptr, dst.diagnostics);
        }
      }
    }

    if (jo.get_b("opaque", false)) {
      add_param_diag(dst.diagnostics, "OPAQUE_OP_UNSUPPORTED", op, inst, ptr,
                     "Blazingtable grade documents are fully declarative; opaque '" + op +
                         "' pass-through rows are not accepted");
      return;
    }

    if (op == "toneequal") {
      // toneequal instances keep their own curve AND their own mask.
      PipeState scratch;
      apply_op_spec(*spec, scratch, params, inst, ptr);
      ToneEqualParams te = scratch.toneequal;
      te.enabled = enabled;
      te.multi_priority = inst;
      te.multi_name = mname;
      if (mask) parse_json_mask(*mask, exif_orient, te.mask, dst.diagnostics, ptr + "/mask", transform_to_sensor, op, inst);
      bool replaced = false;
      for (auto& existing : dst.toneequal_instances) {
        if (existing.multi_priority == inst) { existing = te; replaced = true; break; }
      }
      if (!replaced) dst.toneequal_instances.push_back(te);
      dst.toneequal = te;
      return;
    }
    if (spec && !spec->custom_lowering) {
      *spec->enabled(dst) = enabled;
      apply_op_spec(*spec, dst, params, inst, ptr);
      if (op == "channelmixerrgb") {
        dst.channelmixerrgb.multi_priority = inst;
        dst.channelmixerrgb.multi_name = mname;
      }
      if (op == "diffuse") dst.diffuse.iterations = std::clamp(dst.diffuse.iterations, 1, 32);
      if (op.rfind("ai_", 0) == 0) dst.ane.enabled = true;
      if (mask) {
        if (spec->mask) {
          parse_json_mask(*mask, exif_orient, *spec->mask(dst), dst.diagnostics, ptr + "/mask", transform_to_sensor, op, inst);
        } else {
          validate_mask_json(*mask, dst.diagnostics, ptr + "/mask", op, inst);
        }
      }
      return;
    }
    if (op == "exposure") {
      ExposureParams ep;
      ep.enabled = enabled;
      ep.multi_priority = inst;
      ep.multi_name = mname;
      if (params && params->is_obj()) {
        ep.black = params->get_f("black", 0.0f);
        ep.ev = params->get_f("exposure", params->get_f("ev", 0.0f));
      }
      if (mask) parse_json_mask(*mask, exif_orient, ep.mask, dst.diagnostics, ptr + "/mask", transform_to_sensor, op, inst);
      bool replaced = false;
      for (auto& existing : dst.exposure_instances) {
        if (existing.multi_priority == inst) { existing = ep; replaced = true; break; }
      }
      if (!replaced) dst.exposure_instances.push_back(ep);
      if (inst == 0) dst.exposure = ep;
    } else if (op == "temperature") {
      dst.temperature.enabled = enabled;
      dst.temperature.override_wb = enabled;
      if (params && params->is_obj()) {
        const float green = params->get_f("green", 1.0f);
        const float red = params->get_f("red", green);
        const float blue = params->get_f("blue", green);
        if (green > 1e-4f) {
          dst.temperature.mul[0] = red / green;
          dst.temperature.mul[1] = 1.0f;
          dst.temperature.mul[2] = blue / green;
          dst.temperature.mul[3] = 1.0f;
        }
      }
      if (mask) validate_mask_json(*mask, dst.diagnostics, ptr + "/mask", op, inst);
    } else if (op == "colorequal") {
      PipeState scratch;
      if (spec) apply_op_spec(*spec, scratch, params, inst, ptr);
      dst.colorequal = scratch.colorequal;
      dst.colorequal.enabled = enabled;
      if (params && params->is_obj()) {
        for (int i = 0; i < 8; ++i) {
          dst.colorequal.sat[i] = params->get_f(std::string("sat_") + kColorEqualNames[i], dst.colorequal.sat[i]);
          dst.colorequal.hue[i] = params->get_f(std::string("hue_") + kColorEqualNames[i], dst.colorequal.hue[i]);
          dst.colorequal.bright[i] = params->get_f(std::string("bright_") + kColorEqualNames[i], dst.colorequal.bright[i]);
        }
      }
      if (mask) parse_json_mask(*mask, exif_orient, dst.colorequal.mask, dst.diagnostics, ptr + "/mask", transform_to_sensor, op, inst);
    } else if (op == "curves") {
      // P18 Track B: the four 9-knot tone ramps default to the identity curve,
      // which no single scalar ParamSpec::def can express, so the op lowers from
      // the PipeState struct defaults and applies only the supplied arrays.
      dst.curves.enabled = enabled;
      if (params && params->is_obj()) {
        auto read_arr = [&](const char* key, float* arr_dst, int n) {
          const JsonVal* v = params->get(key);
          if (!v) return;
          if (!v->is_arr() || int(v->arr.size()) != n) {
            add_param_diag(dst.diagnostics, "INVALID_PARAM_VALUE", op, inst, ptr + "/params/" + key,
                           "Parameter '" + std::string(key) + "' for operation 'curves' must be an array of exactly " +
                               std::to_string(n) + " finite numbers");
            return;
          }
          for (int i = 0; i < n; ++i) {
            const auto& e = v->arr[size_t(i)];
            if (!e.is_num() || !number_is_float_representable(e.num)) {
              add_param_diag(dst.diagnostics, "INVALID_PARAM_VALUE", op, inst,
                             ptr + "/params/" + key + "/" + std::to_string(i),
                             "Parameter '" + std::string(key) +
                                 "' for operation 'curves' must contain only finite numbers");
              return;
            }
            arr_dst[i] = float(e.num);
          }
        };
        read_arr("luma", dst.curves.luma, 9);
        read_arr("red", dst.curves.red, 9);
        read_arr("green", dst.curves.green, 9);
        read_arr("blue", dst.curves.blue, 9);
        read_arr("hue_vs_hue", dst.curves.hue_vs_hue, 8);
        read_arr("hue_vs_sat", dst.curves.hue_vs_sat, 8);
        read_arr("hue_vs_luma", dst.curves.hue_vs_luma, 8);
      }
      if (mask) parse_json_mask(*mask, exif_orient, dst.curves.mask, dst.diagnostics, ptr + "/mask", transform_to_sensor, op, inst);
    } else if (op == "colorbalancergb") {
      PipeState scratch;
      if (spec) apply_op_spec(*spec, scratch, params, inst, ptr);
      ColorBalanceRGBParams cb = scratch.colorbalancergb;
      cb.enabled = enabled;
      cb.multi_priority = inst;
      cb.multi_name = mname;
      if (mask) parse_json_mask(*mask, exif_orient, cb.mask, dst.diagnostics, ptr + "/mask", transform_to_sensor, op, inst);
      bool replaced = false;
      for (auto& existing : dst.colorbalancergb_instances) {
        if (existing.multi_priority == inst) { existing = cb; replaced = true; break; }
      }
      if (!replaced) dst.colorbalancergb_instances.push_back(cb);
      if (inst == 0) dst.colorbalancergb = cb;
    } else if (op == "rasterfile") {
      RasterFileInstance rf;
      rf.enabled = enabled;
      rf.multi_priority = inst;
      rf.multi_name = mname;
      if (params && params->is_obj()) {
        rf.mode = params->get_i("mode", 0);
        rf.path = params->get_s("path", "");
        rf.file = params->get_s("file", "");
        rf.space = params->get_s("space", "sensor");
      }
      if (mask) validate_mask_json(*mask, dst.diagnostics, ptr + "/mask", op, inst);
      bool replaced = false;
      for (auto& existing : dst.rasterfiles) {
        if (existing.multi_priority == inst) { existing = rf; replaced = true; break; }
      }
      if (!replaced) dst.rasterfiles.push_back(std::move(rf));
    } else if (op == "ai_mask") {
      dst.ane.enabled = true;
      dst.ane.mask.enabled = enabled;
      if (params && params->is_obj()) {
        dst.ane.mask.mode = params->get_s("mode", "subject");
        dst.ane.mask.prompt = params->get_s("prompt", "");
        dst.ane.mask.feather = params->get_f("feather", 0.02f);
        dst.ane.mask.invert = params->get_b("invert", false);
        dst.ane.mask.export_png_path = params->get_s("export_png", "");
        if (const auto* pts = params->get("points"); pts && pts->is_arr()) {
          for (const auto& pt : pts->arr) {
            if (!pt.is_obj()) continue;
            dst.ane.mask.points.push_back({pt.get_f("x", 0.5f), pt.get_f("y", 0.5f), pt.get_i("label", 1)});
          }
        }
        if (const auto* bx = params->get("box"); bx && bx->is_arr() && bx->arr.size() >= 4) {
          dst.ane.mask.has_box = true;
          for (int i = 0; i < 4; ++i) dst.ane.mask.box[i] = float(bx->arr[i].num);
        }
      }
      if (mask) validate_mask_json(*mask, dst.diagnostics, ptr + "/mask", op, inst);
    } else if (op == "rgblevels") {
      dst.rgblevels.enabled = enabled;
      if (params && params->is_obj()) {
        float bl = params->get_f("black", 0.0f), gr = params->get_f("gray", 0.5f), wh = params->get_f("white", 1.0f);
        for (int c = 0; c < 3; ++c) {
          dst.rgblevels.levels[c][0] = bl;
          dst.rgblevels.levels[c][1] = gr;
          dst.rgblevels.levels[c][2] = wh;
        }
      }
      if (mask) parse_json_mask(*mask, exif_orient, dst.rgblevels.mask, dst.diagnostics, ptr + "/mask", transform_to_sensor, op, inst);
    } else if (enabled) {
      DiagnosticIssue d;
      d.severity = "error";
      d.code = "GRADE_UNSUPPORTED_OP";
      d.operation = op;
      d.instance = inst;
      d.json_pointer = ptr;
      d.message = "Unsupported operation '" + op + "' in edit spec JSON";
      dst.diagnostics.push_back(std::move(d));
    }
  };

  auto layer_rank = [](const std::string& op) -> int {
    static const char* const kOrder[] = {"exposure", "toneequal", "channelmixerrgb", "lut3d",
                                         "colorequal", "colorbalancergb", "curves", "colorslice",
                                         "skinuniformity"};
    for (int i = 0; i < 9; ++i) {
      if (op == kOrder[i]) return i;
    }
    return -1;
  };
  bool layered_mode = false;
  {
    int last_rank = -1;
    std::map<std::string, int32_t> layer_counts;
    auto scan_layer_record = [&](const JsonVal& jo) {
      if (!jo.is_obj()) return;
      const std::string lo = jo.get_s("op", "");
      const int rank = layer_rank(lo);
      if (rank < 0) return;
      ++layer_counts[lo];
      if (rank < last_rank) layered_mode = true;
      else last_rank = rank;
    };
    if (const auto* ops0 = root.get("ops"); ops0 && ops0->is_arr()) {
      for (const auto& jo : ops0->arr) scan_layer_record(jo);
    }
    // WHY: patches adding an explicit layer instance join ordered-layer detection, so a
    // WHY: second curves (etc.) stacks instead of silently overwriting.
    if (const auto* patches0 = root.get("patches"); patches0 && patches0->is_arr()) {
      for (const auto& jp : patches0->arr) {
        if (!jp.is_obj()) continue;
        if (jp.get_s("action", "set") != "add_instance") continue;
        scan_layer_record(jp);
      }
    }
    for (const auto& kv : layer_counts) {
      if (kv.second > 1 && kv.first != "exposure" && kv.first != "toneequal" &&
          kv.first != "colorbalancergb")
        layered_mode = true;
    }
  }

  auto lower_layer_record = [&](const JsonVal& jo, const std::string& ptr) {
    const std::string raw_op = jo.get_s("op", "");
    const std::string op = (raw_op == "cacorrect") ? "cacorrectrgb" : raw_op;
    const bool enabled = jo.get_b("enabled", true);
    const int32_t inst = jo.get_i("instance", 0);
    const std::string mname = jo.get_s("multi_name", "");
    PipeState scratch;
    apply_op_obj(scratch, jo, ptr);
    for (auto& d : scratch.diagnostics) out_state.diagnostics.push_back(d);
    LayerInstance li;
    if (op == "exposure") {
      ExposureParams p = scratch.exposure_instances.empty() ? scratch.exposure : scratch.exposure_instances.back();
      p.enabled = enabled;
      li = layer_instance_from_exposure(p);
    } else if (op == "toneequal") {
      ToneEqualParams p = scratch.toneequal;
      p.enabled = enabled;
      li = layer_instance_from_toneequal(p);
    } else if (op == "colorbalancergb") {
      ColorBalanceRGBParams p = scratch.colorbalancergb_instances.empty() ? scratch.colorbalancergb
                                                                           : scratch.colorbalancergb_instances.back();
      p.enabled = enabled;
      li = layer_instance_from_colorbalancergb(p);
    } else if (op == "curves") {
      CurvesParams p = scratch.curves;
      p.enabled = enabled;
      li = layer_instance_from_curves(p);
    } else if (op == "colorslice") {
      ColorSliceParams p = scratch.colorslice;
      p.enabled = enabled;
      li = layer_instance_from_colorslice(p);
    } else if (op == "skinuniformity") {
      SkinUniformityParams p = scratch.skinuniformity;
      p.enabled = enabled;
      li = layer_instance_from_skinuniformity(p);
    } else if (op == "channelmixerrgb") {
      ChannelMixerRGBParams p = scratch.channelmixerrgb;
      p.enabled = enabled;
      li = layer_instance_from_channelmixer(p);
    } else if (op == "colorequal") {
      ColorEqualParams p = scratch.colorequal;
      p.enabled = enabled;
      li = layer_instance_from_colorequal(p);
    } else if (op == "lut3d") {
      Lut3DParams p = scratch.lut3d;
      p.enabled = enabled;
      li = layer_instance_from_lut3d(p);
    }
    if (!li.is_valid()) return;
    li.enabled = enabled;
    li.priority = inst;
    li.multi_name = mname;
    out_state.layers.push_back(std::move(li));
  };
  auto apply_record = [&](const JsonVal& jo, const std::string& ptr) {
    const std::string op = jo.get_s("op", "");
    if (layered_mode && layer_dag_op_supported(op)) lower_layer_record(jo, ptr);
    else apply_op_obj(out_state, jo, ptr);
  };

    if (const auto* ops = root.get("ops"); ops && ops->is_arr()) {
    for (size_t i = 0; i < ops->arr.size(); ++i) {
      if (ops->arr[i].is_obj()) {
        apply_record(ops->arr[i], "/ops/" + std::to_string(i));
      }
    }
  }
  if (const auto* patches = root.get("patches"); patches && patches->is_arr()) {
    for (size_t i = 0; i < patches->arr.size(); ++i) {
      const auto& p = patches->arr[i];
      if (!p.is_obj()) continue;
      std::string action = p.get_s("action", "set");
      if (action == "set" || action == "add_instance" || action == "enable") {
        apply_record(p, "/patches/" + std::to_string(i));
      } else if (action == "disable" || action == "remove") {
        const std::string op = p.get_s("op", "");
        const int32_t inst = p.get_i("instance", 0);
        const bool has_instance = p.get("instance") != nullptr;
        if (layered_mode && layer_dag_op_supported(op)) {
          out_state.layers.erase(
              std::remove_if(out_state.layers.begin(), out_state.layers.end(),
                             [&](const LayerInstance& l) {
                               return l.op == op && (!has_instance || l.priority == inst);
                             }),
              out_state.layers.end());
        } else if (op == "exposure") {
          out_state.exposure_instances.erase(
              std::remove_if(out_state.exposure_instances.begin(), out_state.exposure_instances.end(),
                             [inst](const ExposureParams& e) { return e.multi_priority == inst; }),
              out_state.exposure_instances.end());
        } else if (op == "colorbalancergb") {
          out_state.colorbalancergb_instances.erase(
              std::remove_if(out_state.colorbalancergb_instances.begin(), out_state.colorbalancergb_instances.end(),
                             [inst](const ColorBalanceRGBParams& e) { return e.multi_priority == inst; }),
              out_state.colorbalancergb_instances.end());
        } else if (op == "toneequal") {
          out_state.toneequal_instances.erase(
              std::remove_if(out_state.toneequal_instances.begin(), out_state.toneequal_instances.end(),
                             [inst](const ToneEqualParams& e) { return e.multi_priority == inst; }),
              out_state.toneequal_instances.end());
          if (inst == out_state.toneequal.multi_priority) out_state.toneequal.enabled = false;
        } else if (op == "agx") out_state.agx.enabled = false;
        else if (op == "sigmoid") out_state.sigmoid.enabled = false;
        else if (op == "colorequal") out_state.colorequal.enabled = false;
        else if (op == "crop") out_state.crop.enabled = false;
        // P18 Track B: Programmable Pro Color Engine
        else if (op == "curves") out_state.curves.enabled = false;
        else if (op == "colorslice") out_state.colorslice.enabled = false;
        else if (op == "skinuniformity") out_state.skinuniformity.enabled = false;
        else if (op == "halation") out_state.halation.enabled = false;
          else if (op == "retouch") out_state.retouch.enabled = false;
      }
    }
  }

  if (layered_mode) {
    out_state.exposure.enabled = false;
    out_state.exposure_instances.clear();
    out_state.toneequal.enabled = false;
    out_state.toneequal_instances.clear();
    out_state.colorbalancergb.enabled = false;
    out_state.colorbalancergb_instances.clear();
    out_state.channelmixerrgb.enabled = false;
    out_state.colorequal.enabled = false;
    out_state.lut3d.enabled = false;
    out_state.curves.enabled = false;
    out_state.colorslice.enabled = false;
    out_state.skinuniformity.enabled = false;
    layer_dag_validate(out_state.layers, out_state.diagnostics);
  }

  // Validate every enabled mask.raster reference resolves to a present & enabled
  // rasterfile producer op (fail loud instead of silently ignoring orphan refs).
  auto check_raster_ref = [&](const std::string& op_name, int32_t op_inst, const ModuleMask& mm) {
    if ((mm.blend.mask_mode & 8u) == 0u) return;
    const std::string& src = mm.blend.raster_mask_source;
    const int32_t target_inst = mm.blend.raster_mask_instance;
    bool found_enabled = false;
    if (src == "rasterfile") {
      for (const auto& rf : out_state.rasterfiles) {
        if (rf.enabled && rf.multi_priority == target_inst) {
          found_enabled = true;
          break;
        }
      }
    }
    if (!found_enabled) {
      DiagnosticIssue d;
      d.severity = "error";
      d.code = "INVALID_RASTER_MASK_REF";
      d.operation = op_name;
      d.instance = op_inst;
      d.json_pointer = "/" + op_name + "/mask/raster";
      d.message = "Operation '" + op_name + "' (instance " + std::to_string(op_inst) +
                  ") references mask.raster source='" + src + "' instance=" +
                  std::to_string(target_inst) + ", but no enabled producer op 'rasterfile' with instance=" +
                  std::to_string(target_inst) + " is present in the grade. Add {\"op\":\"rasterfile\","
                  "\"instance\":" + std::to_string(target_inst) +
                  ",\"params\":{\"path\":\"...\",\"space\":\"upright\"}}";
      out_state.diagnostics.push_back(std::move(d));
    }
  };
  for (const auto& spec : op_specs()) {
    const std::string sop = spec.op ? std::string(spec.op) : std::string();
    const bool dedicated = sop == "exposure" || sop == "toneequal" ||
                           sop == "colorbalancergb" || sop == "rasterfile";
    if (!dedicated && spec.mask && spec.enabled && *spec.enabled(out_state)) {
      check_raster_ref(spec.op, 0, *spec.mask(out_state));
    }
  }
  if (!out_state.exposure_instances.empty()) {
    for (const auto& e : out_state.exposure_instances)
      if (e.enabled) check_raster_ref("exposure", e.multi_priority, e.mask);
  } else if (out_state.exposure.enabled) {
    check_raster_ref("exposure", out_state.exposure.multi_priority, out_state.exposure.mask);
  }
  if (!out_state.toneequal_instances.empty()) {
    for (const auto& te : out_state.toneequal_instances)
      if (te.enabled) check_raster_ref("toneequal", te.multi_priority, te.mask);
  } else if (out_state.toneequal.enabled) {
    check_raster_ref("toneequal", out_state.toneequal.multi_priority, out_state.toneequal.mask);
  }
  if (!out_state.colorbalancergb_instances.empty()) {
    for (const auto& cb : out_state.colorbalancergb_instances)
      if (cb.enabled) check_raster_ref("colorbalancergb", cb.multi_priority, cb.mask);
  } else if (out_state.colorbalancergb.enabled) {
    check_raster_ref("colorbalancergb", out_state.colorbalancergb.multi_priority, out_state.colorbalancergb.mask);
  }
  if (layered_mode) {
    for (const auto& l : out_state.layers) {
      if (l.enabled) check_raster_ref(l.op, l.priority, l.mask);
    }
  }

  for (const auto& d : out_state.diagnostics) {
    if (d.severity == "error") {
      err = "[" + d.code + "] " + d.message;
      return false;
    }
  }

  return true;
}

std::string format_diagnostics_json(const std::vector<DiagnosticIssue>& diags,
                                    bool ok,
                                    const std::string& source_path) {
  std::ostringstream os;
  os << "{\"ok\":" << (ok ? "true" : "false");
  if (!source_path.empty()) os << ",\"source\":\"" << json_escape(source_path) << "\"";
  os << ",\"diagnostics\":[";
  for (size_t i = 0; i < diags.size(); ++i) {
    if (i) os << ",";
    const auto& d = diags[i];
    os << "{\"severity\":\"" << json_escape(d.severity) << "\""
       << ",\"code\":\"" << json_escape(d.code) << "\""
       << ",\"operation\":\"" << json_escape(d.operation) << "\""
       << ",\"instance\":" << d.instance
       << ",\"multi_name\":\"" << json_escape(d.multi_name) << "\""
       << ",\"modversion\":" << d.modversion
       << ",\"json_pointer\":\"" << json_escape(d.json_pointer) << "\""
       << ",\"message\":\"" << json_escape(d.message) << "\"}";
  }
  os << "]}\n";
  return os.str();
}

std::string get_edit_spec_schema() {
  std::string schema = R"JSON({
  "$schema": "https://json-schema.org/draft/2020-12/schema",
  "title": "Blazingtable Declarative Edit Spec v1.0.0",
  "type": "object",
  "properties": {
    "source": {
      "type": "object",
      "description": "Optional content identity of the image the edit was authored on",
      "properties": {
        "sha256": { "type": "string" },
        "path_hint": { "type": "string", "description": "File name only, never an absolute path" },
        "backend": { "type": "string", "enum": ["libraw", "ciraw", "imageio-rgb"] }
      }
    },
    "exif_orientation": { "type": "integer", "enum": [1, 3, 6, 8], "default": 1 },
    "ops": {
      "type": "array",
      "items": {
        "type": "object",
        "required": ["op"],
        "properties": {
          "op": { "type": "string", "enum": @OPS@ },
          "enabled": { "type": "boolean", "default": true },
          "instance": { "type": "integer", "default": 0 },
          "multi_name": { "type": "string" },
          "params": {
            "type": "object",
            "description": "Canonical parameter keys from x-blazingtable-ops. Units: exposure/black=EV, rotation_deg/hue/hue_shift=degrees, opacity/display_white_target=percent, cx/cy/cw/ch/rx/ry/feather=normalized_0_1"
          },
          "mask": {
            "type": "object",
            "properties": {
              "space": { "type": "string", "enum": @MASK_SPACES@, "default": "upright" },
              "opacity": { "type": "number", "minimum": 0, "maximum": 100, "default": 100 },
              "invert": { "type": "boolean", "default": false },
              "combine": { "type": "string", "enum": @MASK_COMBINE@, "default": "exclusive" },
              "blend_mode": { "type": "string", "enum": @MASK_BLEND_MODES@, "default": "normal" },
              "shapes": { "type": "array" },
              "parametric": { "type": "object", "description": "Channels: Jz, Cz, hz ([0.0, 1.0] = degrees / 360.0), gray, red, green, blue with {min, low, high, max, boost}" },
              "raster": { "type": "object", "description": "{source, instance, id, invert}; rasterfile supports single full path + space ('sensor' default or 'upright')" },
              "ai": { "type": "object", "description": "{mode, prompt (required for mode='text'), feather, invert, points, box (required for mode='exemplar')}" }
            }
          }
        }
      }
    },
    "patches": { "type": "array", "description": "Incremental edits: {action: set|add_instance|enable|disable|remove, op, instance, params, mask}" }
  },
  "x-blazingtable-ops": @CONTRACT@,
  "x-blazingtable-mask": @MASK@
}
)JSON";
  std::string ops = "[";
  for (const auto& m : engine_op_catalog()) ops += std::string(ops.size() > 1 ? "," : "") + "\"" + m.op + "\"";
  ops += "]";
  auto replace_tok = [&](const char* tok, const std::string& val) {
    const size_t pos = schema.find(tok);
    if (pos != std::string::npos) schema.replace(pos, std::strlen(tok), val);
  };
  replace_tok("@OPS@", ops);
  replace_tok("@MASK_SPACES@", json_string_array(kSupportedMaskSpaces, kSupportedMaskSpaceCount));
  replace_tok("@MASK_COMBINE@", json_string_array(kSupportedMaskCombines, kSupportedMaskCombineCount));
  replace_tok("@MASK_BLEND_MODES@", json_string_array(kSupportedMaskBlendModes, kSupportedMaskBlendModeCount));
  replace_tok("@CONTRACT@", engine_op_catalog_json());
  replace_tok("@MASK@", engine_mask_schema_json());
  return schema;
}

}  // namespace bt
