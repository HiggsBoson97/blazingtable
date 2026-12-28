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
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <variant>
#include <vector>

namespace bt {
using namespace mc_detail;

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
  /// Without the volatile hops the optimizer may reassociate `deg * pi / 180`;
  /// they force the double-precision evaluation order so every caller rounds
  /// identically.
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
  /// Shared mask tail so the hand-written emit paths below use the exact same
  /// contract as emit_op_spec_json().
  auto emit_mask_tail = [&](const ModuleMask& m) {
    if (!mask_is_meaningful(m)) return;
    os << ",\"mask\":";
    emit_mask_json(os, m);
  };
  /// toneequal is multi-instance (each instance carries its own curve + mask), so
  /// it gets the same explicit instance emit as exposure and colorbalancergb
  /// instead of collapsing onto the single-instance slot.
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
                         /// P18 Track A: non-destructive retouch
                         "retouch",
                         /// P18 Track B: Programmable Pro Color Engine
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
      /// toneequal instances keep their own curve AND their own mask.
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
      /// P18 Track B: the four 9-knot tone ramps default to the identity curve,
      /// which no single scalar ParamSpec::def can express, so the op lowers from
      /// the PipeState struct defaults and applies only the supplied arrays.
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
        /// P18 Track B: Programmable Pro Color Engine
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

  /// Validate every enabled mask.raster reference resolves to a present & enabled
  /// rasterfile producer op (fail loud instead of silently ignoring orphan refs).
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

}  // namespace bt
