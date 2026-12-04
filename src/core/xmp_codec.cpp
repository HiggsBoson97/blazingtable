#include "core/xmp_codec.h"
#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <map>
#include <set>
#include <sstream>
#include <variant>

namespace bt {

namespace {

// -----------------------------------------------------------------------------
// Minimal, zero-dependency, strict RFC 8259 JSON parser (for --edit-json)
// -----------------------------------------------------------------------------
struct JsonVal;
using JsonArr = std::vector<JsonVal>;
using JsonObj = std::map<std::string, JsonVal>;

struct JsonVal {
  enum Kind { Null, Bool, Number, String, Array, Object } kind = Null;
  bool b = false;
  double num = 0.0;
  std::string str;
  JsonArr arr;
  JsonObj obj;

  bool is_obj() const { return kind == Object; }
  bool is_arr() const { return kind == Array; }
  bool is_str() const { return kind == String; }
  bool is_num() const { return kind == Number; }
  bool is_bool() const { return kind == Bool; }

  const JsonVal* get(const std::string& k) const {
    if (kind != Object) return nullptr;
    auto it = obj.find(k);
    return (it == obj.end()) ? nullptr : &it->second;
  }
  double get_num(const std::string& k, double def) const {
    const auto* v = get(k);
    return (v && v->is_num()) ? v->num : def;
  }
  float get_f(const std::string& k, float def) const { return float(get_num(k, def)); }
  int32_t get_i(const std::string& k, int32_t def) const { return int32_t(std::llround(get_num(k, def))); }
  bool get_b(const std::string& k, bool def) const {
    const auto* v = get(k);
    if (!v) return def;
    if (v->is_bool()) return v->b;
    if (v->is_num()) return v->num != 0.0;
    return def;
  }
  std::string get_s(const std::string& k, const std::string& def = "") const {
    const auto* v = get(k);
    return (v && v->is_str()) ? v->str : def;
  }
};

class JsonParser {
 public:
  explicit JsonParser(const std::string& s) : s_(s) {}

  bool parse(JsonVal& out, std::string& err) {
    skip_ws();
    if (!parse_val(out, err)) return false;
    skip_ws();
    if (pos_ != s_.size()) {
      err = "Trailing characters after JSON root at byte " + std::to_string(pos_);
      return false;
    }
    return true;
  }

 private:
  void skip_ws() {
    while (pos_ < s_.size() && std::isspace(uint8_t(s_[pos_]))) ++pos_;
  }

  bool parse_val(JsonVal& out, std::string& err) {
    skip_ws();
    if (pos_ >= s_.size()) { err = "Unexpected EOF in JSON"; return false; }
    char c = s_[pos_];
    if (c == '{') return parse_obj(out, err);
    if (c == '[') return parse_arr(out, err);
    if (c == '"') { out.kind = JsonVal::String; return parse_str(out.str, err); }
    if (c == 't' && s_.compare(pos_, 4, "true") == 0) { pos_ += 4; out.kind = JsonVal::Bool; out.b = true; return true; }
    if (c == 'f' && s_.compare(pos_, 5, "false") == 0) { pos_ += 5; out.kind = JsonVal::Bool; out.b = false; return true; }
    if (c == 'n' && s_.compare(pos_, 4, "null") == 0) { pos_ += 4; out.kind = JsonVal::Null; return true; }
    if (c == '-' || std::isdigit(uint8_t(c))) return parse_num(out, err);
    err = std::string("Unexpected JSON token '") + c + "' at byte " + std::to_string(pos_);
    return false;
  }

  bool parse_str(std::string& out, std::string& err) {
    if (s_[pos_] != '"') { err = "Expected '\"'"; return false; }
    ++pos_;
    out.clear();
    while (pos_ < s_.size()) {
      char c = s_[pos_++];
      if (c == '"') return true;
      if (c == '\\') {
        if (pos_ >= s_.size()) { err = "Unterminated escape"; return false; }
        char e = s_[pos_++];
        switch (e) {
          case '"': out.push_back('"'); break;
          case '\\': out.push_back('\\'); break;
          case '/': out.push_back('/'); break;
          case 'b': out.push_back('\b'); break;
          case 'f': out.push_back('\f'); break;
          case 'n': out.push_back('\n'); break;
          case 'r': out.push_back('\r'); break;
          case 't': out.push_back('\t'); break;
          case 'u':
            if (pos_ + 4 > s_.size()) { err = "Bad \\u escape"; return false; }
            pos_ += 4;
            out.push_back('?');
            break;
          default: out.push_back(e); break;
        }
      } else {
        out.push_back(c);
      }
    }
    err = "Unterminated JSON string";
    return false;
  }

  bool parse_num(JsonVal& out, std::string& err) {
    const char* start = s_.c_str() + pos_;
    char* end = nullptr;
    double v = std::strtod(start, &end);
    if (end == start) { err = "Invalid JSON number"; return false; }
    pos_ = size_t(end - s_.c_str());
    out.kind = JsonVal::Number;
    out.num = v;
    return true;
  }

  bool parse_arr(JsonVal& out, std::string& err) {
    ++pos_;
    out.kind = JsonVal::Array;
    out.arr.clear();
    skip_ws();
    if (pos_ < s_.size() && s_[pos_] == ']') { ++pos_; return true; }
    while (pos_ < s_.size()) {
      JsonVal elem;
      if (!parse_val(elem, err)) return false;
      out.arr.push_back(std::move(elem));
      skip_ws();
      if (pos_ < s_.size() && s_[pos_] == ',') { ++pos_; continue; }
      if (pos_ < s_.size() && s_[pos_] == ']') { ++pos_; return true; }
      err = "Expected ',' or ']' in JSON array at byte " + std::to_string(pos_);
      return false;
    }
    err = "Unterminated JSON array";
    return false;
  }

  bool parse_obj(JsonVal& out, std::string& err) {
    ++pos_;
    out.kind = JsonVal::Object;
    out.obj.clear();
    skip_ws();
    if (pos_ < s_.size() && s_[pos_] == '}') { ++pos_; return true; }
    while (pos_ < s_.size()) {
      skip_ws();
      std::string k;
      if (!parse_str(k, err)) return false;
      skip_ws();
      if (pos_ >= s_.size() || s_[pos_] != ':') { err = "Expected ':' after JSON key"; return false; }
      ++pos_;
      JsonVal v;
      if (!parse_val(v, err)) return false;
      out.obj[std::move(k)] = std::move(v);
      skip_ws();
      if (pos_ < s_.size() && s_[pos_] == ',') { ++pos_; continue; }
      if (pos_ < s_.size() && s_[pos_] == '}') { ++pos_; return true; }
      err = "Expected ',' or '}' in JSON object at byte " + std::to_string(pos_);
      return false;
    }
    err = "Unterminated JSON object";
    return false;
  }

  const std::string& s_;
  size_t pos_ = 0;
};

template <typename T>
static void write_at(std::vector<uint8_t>& b, size_t off, const T& val) {
  if (off + sizeof(T) > b.size()) b.resize(off + sizeof(T), 0);
  std::memcpy(b.data() + off, &val, sizeof(T));
}

static void write_cstr(std::vector<uint8_t>& b, size_t off, size_t cap, const std::string& s) {
  if (off + cap > b.size()) b.resize(off + cap, 0);
  size_t n = std::min(s.size(), cap > 0 ? cap - 1 : 0);
  if (n > 0) std::memcpy(b.data() + off, s.data(), n);
  if (cap > 0) b[off + n] = 0;
}

static std::string xml_escape(const std::string& s) {
  std::string out;
  out.reserve(s.size());
  for (char c : s) {
    if (c == '&') out += "&amp;";
    else if (c == '<') out += "&lt;";
    else if (c == '>') out += "&gt;";
    else if (c == '"') out += "&quot;";
    else out.push_back(c);
  }
  return out;
}

static std::vector<uint8_t> pack_blendop_v14(const BlendOpParams& bp) {
  std::vector<uint8_t> b(420, 0);
  write_at(b, 0, bp.mask_mode);
  write_at(b, 4, bp.blend_cst);
  write_at(b, 8, bp.blend_mode);
  write_at(b, 12, bp.blend_parameter);
  write_at(b, 16, bp.opacity);
  write_at(b, 20, bp.mask_combine);
  write_at(b, 24, bp.mask_id);
  write_at(b, 28, bp.blendif);
  write_at(b, 32, bp.feathering_radius);
  write_at(b, 36, bp.feathering_guide);
  write_at(b, 40, bp.blur_radius);
  write_at(b, 44, bp.contrast);
  write_at(b, 48, bp.brightness);
  write_at(b, 52, bp.details);
  write_at(b, 56, bp.feather_version);
  write_at(b, 60, bp.mask_lock);
  write_at(b, 64, bp.blend_mask_id);
  std::memcpy(b.data() + 68, bp.blendif_parameters.data(), 64 * sizeof(float));
  std::memcpy(b.data() + 324, bp.blendif_boost_factors.data(), 16 * sizeof(float));
  write_cstr(b, 388, 20, bp.raster_mask_source);
  write_at(b, 408, bp.raster_mask_instance);
  write_at(b, 412, bp.raster_mask_id);
  int32_t rinv = bp.raster_mask_invert ? 1 : 0;
  write_at(b, 416, rinv);
  return b;
}

static std::vector<uint8_t> pack_exposure_v7(const ExposureParams& p) {
  std::vector<uint8_t> b(28, 0);
  write_at(b, 0, p.mode);
  write_at(b, 4, p.black);
  write_at(b, 8, p.ev);
  write_at(b, 12, p.deflicker_percentile);
  write_at(b, 16, p.deflicker_target_level);
  int32_t cb = p.compensate_exposure_bias ? 1 : 0;
  int32_t ch = p.compensate_hilite_pres ? 1 : 0;
  write_at(b, 20, cb);
  write_at(b, 24, ch);
  return b;
}

static std::vector<uint8_t> pack_flip_v2(const FlipParams& p) {
  std::vector<uint8_t> b(4, 0);
  write_at(b, 0, p.orientation);
  return b;
}

static std::vector<uint8_t> pack_crop_v3(const CropParams& p) {
  std::vector<uint8_t> b(24, 0);
  write_at(b, 0, p.cx);
  write_at(b, 4, p.cy);
  write_at(b, 8, p.cw);
  write_at(b, 12, p.ch);
  write_at(b, 16, p.ratio_n);
  write_at(b, 20, p.ratio_d);
  return b;
}

static std::vector<uint8_t> pack_channelmixerrgb_v3(const ChannelMixerRGBParams& p) {
  std::vector<uint8_t> b(160, 0);
  for (int i = 0; i < 4; ++i) write_at(b, size_t(i) * 4, p.red[i]);
  for (int i = 0; i < 4; ++i) write_at(b, 16 + size_t(i) * 4, p.green[i]);
  for (int i = 0; i < 4; ++i) write_at(b, 32 + size_t(i) * 4, p.blue[i]);
  for (int i = 0; i < 4; ++i) write_at(b, 48 + size_t(i) * 4, p.saturation_ch[i]);
  for (int i = 0; i < 4; ++i) write_at(b, 64 + size_t(i) * 4, p.lightness_ch[i]);
  for (int i = 0; i < 4; ++i) write_at(b, 80 + size_t(i) * 4, p.grey_ch[i]);
  write_at(b, 120, p.illuminant);
  write_at(b, 132, p.adaptation);
  write_at(b, 136, p.x);
  write_at(b, 140, p.y);
  write_at(b, 144, p.temperature);
  write_at(b, 148, p.gamut);
  int32_t cl = p.clip ? 1 : 0;
  write_at(b, 152, cl);
  write_at(b, 156, p.version);
  return b;
}

static std::vector<uint8_t> pack_colorequal_v4(const ColorEqualParams& p) {
  std::vector<uint8_t> b(128, 0);
  write_at(b, 0, p.threshold);
  write_at(b, 4, p.smoothing_hue);
  write_at(b, 8, p.contrast);
  write_at(b, 12, p.white_level);
  write_at(b, 16, p.chroma_size);
  write_at(b, 20, p.param_size);
  int32_t uf = p.use_filter ? 1 : 0;
  write_at(b, 24, uf);
  for (int i = 0; i < 8; ++i) write_at(b, 28 + size_t(i) * 4, p.sat[i]);
  for (int i = 0; i < 8; ++i) write_at(b, 60 + size_t(i) * 4, p.hue[i]);
  for (int i = 0; i < 8; ++i) write_at(b, 92 + size_t(i) * 4, p.bright[i]);
  write_at(b, 124, p.hue_shift);
  return b;
}

static std::vector<uint8_t> pack_colorbalancergb_v5(const ColorBalanceRGBParams& p) {
  std::vector<uint8_t> b(132, 0);
  write_at(b, 0, p.shadows_Y);
  write_at(b, 4, p.shadows_C);
  write_at(b, 8, p.shadows_H);
  write_at(b, 12, p.midtones_Y);
  write_at(b, 16, p.midtones_C);
  write_at(b, 20, p.midtones_H);
  write_at(b, 24, p.highlights_Y);
  write_at(b, 28, p.highlights_C);
  write_at(b, 32, p.highlights_H);
  write_at(b, 36, p.global_Y);
  write_at(b, 40, p.global_C);
  write_at(b, 44, p.global_H);
  write_at(b, 48, p.shadows_weight);
  write_at(b, 52, p.white_fulcrum);
  write_at(b, 56, p.highlights_weight);
  write_at(b, 60, p.chroma_shadows);
  write_at(b, 64, p.chroma_highlights);
  write_at(b, 68, p.chroma_global);
  write_at(b, 72, p.chroma_midtones);
  write_at(b, 76, p.saturation_global);
  write_at(b, 80, p.saturation_highlights);
  write_at(b, 84, p.saturation_midtones);
  write_at(b, 88, p.saturation_shadows);
  write_at(b, 92, p.hue_angle);
  write_at(b, 96, p.brilliance_global);
  write_at(b, 100, p.brilliance_highlights);
  write_at(b, 104, p.brilliance_midtones);
  write_at(b, 108, p.brilliance_shadows);
  write_at(b, 112, p.mask_grey_fulcrum);
  write_at(b, 116, p.vibrance);
  write_at(b, 120, p.grey_fulcrum);
  write_at(b, 124, p.contrast);
  write_at(b, 128, p.saturation_formula);
  return b;
}

static std::vector<uint8_t> pack_sigmoid_v3(const SigmoidParams& p, bool v4) {
  std::vector<uint8_t> b(v4 ? 60 : 56, 0);
  write_at(b, 0, p.middle_grey_contrast);
  write_at(b, 4, p.contrast_skewness);
  write_at(b, 8, p.display_white_target);
  write_at(b, 12, p.display_black_target);
  write_at(b, 16, p.color_processing);
  write_at(b, 20, p.hue_preservation);
  write_at(b, 24, p.red_inset);
  write_at(b, 28, p.red_rotation);
  write_at(b, 32, p.green_inset);
  write_at(b, 36, p.green_rotation);
  write_at(b, 40, p.blue_inset);
  write_at(b, 44, p.blue_rotation);
  write_at(b, 48, p.purity);
  write_at(b, 52, p.base_primaries);
  if (v4) {
    int32_t wtf = p.white_target_from_output ? 1 : 0;
    write_at(b, 56, wtf);
  }
  return b;
}

static std::vector<uint8_t> pack_agx(const AgXParams& p, bool v8) {
  std::vector<uint8_t> b(v8 ? 152 : 144, 0);
  write_at(b, 0, p.look_lift);
  write_at(b, 4, p.look_slope);
  write_at(b, 8, p.look_brightness);
  write_at(b, 12, p.look_saturation);
  write_at(b, 16, p.look_original_hue_mix_ratio);
  write_at(b, 20, p.range_black_relative_ev);
  write_at(b, 24, p.range_white_relative_ev);
  write_at(b, 28, p.dynamic_range_scaling);
  write_at(b, 32, p.curve_pivot_x);
  write_at(b, 36, p.curve_pivot_y_linear_output);
  write_at(b, 40, p.curve_contrast_around_pivot);
  write_at(b, 44, p.curve_linear_ratio_below_pivot);
  write_at(b, 48, p.curve_linear_ratio_above_pivot);
  write_at(b, 52, p.curve_toe_power);
  write_at(b, 56, p.curve_shoulder_power);
  write_at(b, 60, p.curve_gamma);
  int32_t ag = p.auto_gamma ? 1 : 0;
  write_at(b, 64, ag);
  write_at(b, 68, p.curve_target_display_black_ratio);
  write_at(b, 72, p.curve_target_display_white_ratio);
  write_at(b, 76, p.base_primaries);
  int32_t dp = p.disable_primaries_adjustments ? 1 : 0;
  write_at(b, 80, dp);
  write_at(b, 84, p.red_inset);
  write_at(b, 88, p.red_rotation);
  write_at(b, 92, p.green_inset);
  write_at(b, 96, p.green_rotation);
  write_at(b, 100, p.blue_inset);
  write_at(b, 104, p.blue_rotation);
  write_at(b, 108, p.master_outset_ratio);
  write_at(b, 112, p.master_unrotation_ratio);
  write_at(b, 116, p.red_outset);
  write_at(b, 120, p.red_unrotation);
  write_at(b, 124, p.green_outset);
  write_at(b, 128, p.green_unrotation);
  write_at(b, 132, p.blue_outset);
  write_at(b, 136, p.blue_unrotation);
  int32_t crp = p.completely_reverse_primaries ? 1 : 0;
  write_at(b, 140, crp);
  if (v8) {
    int32_t two = p.target_white_from_output ? 1 : 0;
    write_at(b, 144, two);
    write_at(b, 148, p.hdr_purity);
  }
  return b;
}

static std::vector<uint8_t> pack_toneequal_v2(const ToneEqualParams& p) {
  std::vector<uint8_t> b(48, 0);
  for (int i = 0; i < 9; ++i) write_at(b, size_t(i) * 4, p.ev[i]);
  write_at(b, 36, p.smoothing);
  write_at(b, 40, p.feathering);
  write_at(b, 44, p.exposure_boost);
  return b;
}

static std::vector<uint8_t> pack_rasterfile_v1(const RasterFileInstance& rf) {
  std::vector<uint8_t> b(4100, 0);
  write_at(b, 0, rf.mode);
  write_cstr(b, 4, 2048, rf.path);
  write_cstr(b, 2052, 2048, rf.file);
  return b;
}

static void parse_json_mask(const JsonVal& jmask,
                            int32_t exif_orient,
                            ModuleMask& out,
                            std::vector<DiagnosticIssue>& diags,
                            const std::string& ptr) {
  if (!jmask.is_obj()) return;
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
      float rx = js.get_f("rx", js.get_f("radius", 0.25f));
      float ry = js.get_f("ry", rx);
      float deg = js.get_f("rotation_deg", 0.0f);
      if (upright && exif_orient != 1) {
        upright_to_sensor_point(x, y, exif_orient, s.cx, s.cy);
        if (exif_orient == 6 || exif_orient == 8) std::swap(rx, ry);
        deg = upright_to_sensor_angle_deg(deg, exif_orient);
      } else {
        s.cx = x;
        s.cy = y;
      }
      s.rx = std::max(0.002f, rx);
      s.ry = std::max(0.002f, ry);
      s.rotation = deg * 3.14159265f / 180.0f;
      s.feather = std::clamp(js.get_f("feather", 0.08f), 0.0f, 1.0f);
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
          if (pt.is_arr() && pt.arr.size() >= 2 && pt.arr[0].is_num() && pt.arr[1].is_num()) {
            float px = float(pt.arr[0].num), py = float(pt.arr[1].num);
            float sx = px, sy = py;
            if (upright && exif_orient != 1) upright_to_sensor_point(px, py, exif_orient, sx, sy);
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
    if ((bp.blendif & 0x7FFFu) == 0) {
      DiagnosticIssue d;
      d.severity = "error";
      d.code = "EMPTY_PARAMETRIC_MASK";
      d.json_pointer = ptr + "/parametric";
      d.message = "Parametric mask specified with no active channel (expected Jz, Cz, hz, gray, red, green, or blue)";
      diags.push_back(std::move(d));
    }
  }

  // Raster mask reference
  if (const auto* rast = jmask.get("raster"); rast && rast->is_obj()) {
    bp.mask_mode |= 9u;  // DEVELOP_MASK_ENABLED | DEVELOP_MASK_RASTER
    bp.raster_mask_source = rast->get_s("source", "rasterfile");
    bp.raster_mask_instance = rast->get_i("instance", 0);
    bp.raster_mask_id = rast->get_i("id", 0);
    bp.raster_mask_invert = rast->get_b("invert", false);
  }

  // v0.3.0 Native Apple Silicon AI mask (subject / point / box)
  if (const auto* ai = jmask.get("ai"); ai && ai->is_obj()) {
    out.ai.enabled = true;
    out.ai.mode = ai->get_s("mode", "subject");
    out.ai.feather = std::clamp(ai->get_f("feather", 0.02f), 0.002f, 0.5f);
    out.ai.invert = ai->get_b("invert", false);
    out.ai.export_png_path = ai->get_s("export_png", "");
    if (const auto* pts = ai->get("points"); pts && pts->is_arr()) {
      for (const auto& pt : pts->arr) {
        if (!pt.is_obj()) continue;
        AiMaskPoint p;
        p.x = pt.get_f("x", 0.5f);
        p.y = pt.get_f("y", 0.5f);
        p.label = pt.get_i("label", 1);
        out.ai.points.push_back(p);
      }
    }
    if (const auto* bx = ai->get("box"); bx && bx->is_arr() && bx->arr.size() >= 4) {
      out.ai.has_box = true;
      for (int i = 0; i < 4; ++i) out.ai.box[i] = float(bx->arr[i].num);
    }
  }

  if (bp.mask_mode == 0 && bp.opacity < 99.99f) {
    bp.mask_mode = 1u;  // uniform opacity blend
  }
}

static void emit_mask_json(std::ostringstream& os, const ModuleMask& m) {
  os << "{";
  os << "\"enabled\":" << (m.enabled ? "true" : "false");
  os << ",\"opacity\":" << m.blend.opacity;
  os << ",\"invert\":" << (m.invert ? "true" : "false");
  os << ",\"space\":\"sensor\"";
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
         << ",\"cx\":" << s.cx << ",\"cy\":" << s.cy
         << ",\"rx\":" << s.rx << ",\"ry\":" << s.ry
         << ",\"rotation_deg\":" << (s.rotation * 180.0f / 3.14159265f)
         << ",\"feather\":" << s.feather
         << ",\"opacity\":" << s.opacity
         << ",\"invert\":" << (s.invert ? "true" : "false") << "}";
    }
    os << "]";
  }
  if (m.blend.mask_mode & 4u) {
    os << ",\"parametric\":{\"blendif\":" << m.blend.blendif << "}";
  }
  if (m.blend.mask_mode & 8u) {
    os << ",\"raster\":{\"source\":\"" << json_escape(m.blend.raster_mask_source)
       << "\",\"instance\":" << m.blend.raster_mask_instance
       << ",\"invert\":" << (m.blend.raster_mask_invert ? "true" : "false") << "}";
  }
  os << "}";
}

}  // namespace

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

std::string emit_darktable_xmp(const PipeState& state,
                               const std::string& dt_target,
                               bool is_rgb_input) {
  const bool dt57 = (dt_target == "5.7");
  std::ostringstream masks_xml;
  std::ostringstream hist_xml;
  std::vector<std::string> order_entries;

  int32_t next_mask_id = 1000;
  int32_t next_hist_num = 0;

  auto emit_mask_and_blend = [&](const ModuleMask& m) -> std::string {
    if (!m.has_blend && !m.enabled) return {};
    BlendOpParams bp = m.blend;
    if ((bp.mask_mode & 2u) && !m.shapes.empty()) {
      std::vector<std::tuple<int32_t, uint32_t, float>> child_refs;
      for (const auto& s : m.shapes) {
        int32_t fid = next_mask_id++;
        std::vector<uint8_t> pts;
        int32_t mtype = 32;  // ELLIPSE
        int32_t nb = 1;
        if (s.kind == MaskShapeKind::Circle) {
          mtype = 1;
          pts.resize(16, 0);
          write_at(pts, 0, s.cx);
          write_at(pts, 4, s.cy);
          write_at(pts, 8, s.rx);
          write_at(pts, 12, s.feather);
        } else if (s.kind == MaskShapeKind::Gradient) {
          mtype = 16;
          pts.resize(24, 0);
          write_at(pts, 0, s.cx);
          write_at(pts, 4, s.cy);
          float deg = s.rotation * 180.0f / 3.14159265f;
          write_at(pts, 8, deg);
          write_at(pts, 12, s.feather);
        } else if (s.kind == MaskShapeKind::Path || s.kind == MaskShapeKind::Brush) {
          mtype = (s.kind == MaskShapeKind::Brush) ? 64 : 2;
          nb = int32_t(s.points.size() / 2);
          pts.resize(size_t(nb) * 8, 0);
          for (int i = 0; i < nb; ++i) {
            write_at(pts, size_t(i) * 8 + 0, s.points[size_t(i) * 2 + 0]);
            write_at(pts, size_t(i) * 8 + 4, s.points[size_t(i) * 2 + 1]);
          }
        } else {
          mtype = 32;
          pts.resize(28, 0);
          write_at(pts, 0, s.cx);
          write_at(pts, 4, s.cy);
          write_at(pts, 8, s.rx);
          write_at(pts, 12, s.ry);
          float deg = s.rotation * 180.0f / 3.14159265f;
          write_at(pts, 16, deg);
          write_at(pts, 20, s.feather);
        }
        masks_xml << "     <rdf:li\n"
                  << "      darktable:mask_num=\"0\"\n"
                  << "      darktable:mask_id=\"" << fid << "\"\n"
                  << "      darktable:mask_type=\"" << (mtype | 128) << "\"\n"
                  << "      darktable:mask_name=\"shape_" << fid << "\"\n"
                  << "      darktable:mask_version=\"6\"\n"
                  << "      darktable:mask_points=\"" << encode_dt_blob_hex(pts) << "\"\n"
                  << "      darktable:mask_nb=\"" << nb << "\"\n"
                  << "      darktable:mask_src=\"0000000000000000\"/>\n";
        child_refs.push_back({fid, s.state, s.opacity});
      }
      int32_t gid = next_mask_id++;
      std::vector<uint8_t> gpts(child_refs.size() * 16, 0);
      for (size_t i = 0; i < child_refs.size(); ++i) {
        auto [fid, st, op] = child_refs[i];
        write_at(gpts, i * 16 + 0, fid);
        write_at(gpts, i * 16 + 4, gid);
        write_at(gpts, i * 16 + 8, st);
        write_at(gpts, i * 16 + 12, op);
      }
      masks_xml << "     <rdf:li\n"
                << "      darktable:mask_num=\"0\"\n"
                << "      darktable:mask_id=\"" << gid << "\"\n"
                << "      darktable:mask_type=\"132\"\n"
                << "      darktable:mask_name=\"grp_" << gid << "\"\n"
                << "      darktable:mask_version=\"6\"\n"
                << "      darktable:mask_points=\"" << encode_dt_blob_hex(gpts) << "\"\n"
                << "      darktable:mask_nb=\"" << child_refs.size() << "\"\n"
                << "      darktable:mask_src=\"0000000000000000\"/>\n";
      bp.mask_id = gid;
    }
    return encode_dt_blob_gz(pack_blendop_v14(bp));
  };

  auto emit_hist = [&](const std::string& op, bool enabled, int32_t modver,
                       const std::string& params_blob, int32_t prio,
                       const std::string& mname, const std::string& blend_blob) {
    hist_xml << "     <rdf:li\n"
             << "      darktable:num=\"" << next_hist_num++ << "\"\n"
             << "      darktable:operation=\"" << xml_escape(op) << "\"\n"
             << "      darktable:enabled=\"" << (enabled ? 1 : 0) << "\"\n"
             << "      darktable:modversion=\"" << modver << "\"\n"
             << "      darktable:params=\"" << xml_escape(params_blob) << "\"\n"
             << "      darktable:multi_name=\"" << xml_escape(mname) << "\"\n"
             << "      darktable:multi_priority=\"" << prio << "\"\n";
    if (!blend_blob.empty()) {
      hist_xml << "      darktable:blendop_version=\"14\"\n"
               << "      darktable:blendop_params=\"" << xml_escape(blend_blob) << "\"";
    } else {
      hist_xml << "      darktable:blendop_version=\"14\"\n"
               << "      darktable:blendop_params=\""
               << encode_dt_blob_gz(pack_blendop_v14(BlendOpParams{})) << "\"";
    }
    hist_xml << "/>\n";
    if (enabled) {
      order_entries.push_back(op + ":" + std::to_string(prio));
    }
  };

  // Emit rasterfiles
  for (const auto& rf : state.rasterfiles) {
    emit_hist("rasterfile", rf.enabled, 1, encode_dt_blob_gz(pack_rasterfile_v1(rf)),
              rf.multi_priority, rf.multi_name, "");
  }
  // White balance multipliers are stored by darktable as unnormalized
  // red/green/blue camera coefficients.
  if (state.temperature.enabled && state.temperature.override_wb) {
    auto b = std::vector<uint8_t>(20, 0);
    const float red = state.temperature.mul[0] * state.temperature.mul[1];
    const float green = state.temperature.mul[1];
    const float blue = state.temperature.mul[2] * state.temperature.mul[1];
    const float g2 = state.temperature.mul[3] * state.temperature.mul[1];
    write_at(b, 0, red); write_at(b, 4, green); write_at(b, 8, blue); write_at(b, 12, g2);
    emit_hist("temperature", true, 4, encode_dt_blob_hex(b), 0, "", "");
  }
  // Flip
  if (state.flip.enabled) {
    emit_hist("flip", true, 2, encode_dt_blob_hex(pack_flip_v2(state.flip)), 0, "", "");
  }
  // Exposure (multi-instance)
  if (!state.exposure_instances.empty()) {
    for (const auto& ep : state.exposure_instances) {
      emit_hist("exposure", ep.enabled, 7, encode_dt_blob_hex(pack_exposure_v7(ep)),
                ep.multi_priority, ep.multi_name, emit_mask_and_blend(ep.mask));
    }
  } else if (state.exposure.enabled) {
    emit_hist("exposure", true, 7, encode_dt_blob_hex(pack_exposure_v7(state.exposure)),
              0, state.exposure.multi_name, emit_mask_and_blend(state.exposure.mask));
  }
  // Tone Equalizer
  if (state.toneequal.enabled) {
    emit_hist("toneequal", true, 2, encode_dt_blob_gz(pack_toneequal_v2(state.toneequal)),
              0, "", emit_mask_and_blend(state.toneequal.mask));
  }
  // Crop
  if (state.crop.enabled) {
    emit_hist("crop", true, 3, encode_dt_blob_hex(pack_crop_v3(state.crop)), 0, "", "");
  }
  // ChannelMixerRGB
  if (state.channelmixerrgb.enabled) {
    emit_hist("channelmixerrgb", true, 3,
              encode_dt_blob_gz(pack_channelmixerrgb_v3(state.channelmixerrgb)),
              state.channelmixerrgb.multi_priority, state.channelmixerrgb.multi_name,
              emit_mask_and_blend(state.channelmixerrgb.mask));
  }
  // ColorEqual
  if (state.colorequal.enabled) {
    emit_hist("colorequal", true, 4,
              encode_dt_blob_gz(pack_colorequal_v4(state.colorequal)),
              state.colorequal.multi_priority, state.colorequal.multi_name,
              emit_mask_and_blend(state.colorequal.mask));
  }
  // ColorBalanceRGB (multi-instance)
  if (!state.colorbalancergb_instances.empty()) {
    for (const auto& cb : state.colorbalancergb_instances) {
      emit_hist("colorbalancergb", cb.enabled, 5,
                encode_dt_blob_gz(pack_colorbalancergb_v5(cb)),
                cb.multi_priority, cb.multi_name, emit_mask_and_blend(cb.mask));
    }
  } else if (state.colorbalancergb.enabled) {
    emit_hist("colorbalancergb", true, 5,
              encode_dt_blob_gz(pack_colorbalancergb_v5(state.colorbalancergb)),
              0, state.colorbalancergb.multi_name, emit_mask_and_blend(state.colorbalancergb.mask));
  }
  // Tone mappers
  if (state.filmicrgb.enabled) {
    auto b = std::vector<uint8_t>(36, 0);
    write_at(b, 0, state.filmicrgb.grey_source); write_at(b, 4, state.filmicrgb.black_ev);
    write_at(b, 8, state.filmicrgb.white_ev); write_at(b, 20, state.filmicrgb.contrast);
    write_at(b, 24, state.filmicrgb.latitude); write_at(b, 32, state.filmicrgb.saturation);
    emit_hist("filmicrgb", true, 6, encode_dt_blob_gz(b), 0, "", "");
  }
  if (state.sigmoid.enabled) {
    emit_hist("sigmoid", true, dt57 ? 4 : 3,
              encode_dt_blob_gz(pack_sigmoid_v3(state.sigmoid, dt57)), 0, "", "");
  }
  if (state.agx.enabled) {
    emit_hist("agx", true, dt57 ? 8 : 7,
              encode_dt_blob_gz(pack_agx(state.agx, dt57)), 0, "", "");
  }
  // v0.7.x modern IOP round-trip serialization. These writers intentionally
  // use the same field offsets decoded by xmp_parser.cpp; zero padding preserves
  // forward-compatible darktable struct tails.
  auto blob = [](size_t n) { return std::vector<uint8_t>(n, 0); };
  auto hexz = [](const std::vector<uint8_t>& b) { return encode_dt_blob_gz(b); };

  if (state.hotpixels.enabled) {
    auto b = blob(8);
    write_at(b, 0, state.hotpixels.strength); write_at(b, 4, state.hotpixels.threshold);
    emit_hist("hotpixels", true, 1, hexz(b), 0, "", "");
  }
  if (state.rawdenoise.enabled) {
    auto b = blob(4); write_at(b, 0, state.rawdenoise.threshold);
    emit_hist("rawdenoise", true, 2, hexz(b), 0, "", "");
  }
  if (state.cacorrectrgb.enabled) {
    auto b = blob(12);
    write_at(b, 0, state.cacorrectrgb.guide_channel); write_at(b, 4, state.cacorrectrgb.radius); write_at(b, 8, state.cacorrectrgb.strength);
    emit_hist("cacorrectrgb", true, 1, hexz(b), 0, "", "");
  }
  if (state.ashift.enabled) {
    auto b = blob(16);
    write_at(b, 0, state.ashift.rotation); write_at(b, 4, state.ashift.lensshift_v);
    write_at(b, 8, state.ashift.lensshift_h); write_at(b, 12, state.ashift.shear);
    emit_hist("ashift", true, 1, hexz(b), 0, "", "");
  }
  if (state.lens.enabled) {
    auto b = blob(24);
    write_at(b, 0, state.lens.k1); write_at(b, 4, state.lens.k2); write_at(b, 8, state.lens.tca_r);
    write_at(b, 12, state.lens.tca_b); write_at(b, 16, state.lens.vignette_corr); write_at(b, 20, state.lens.lens_sharpness);
    emit_hist("lens", true, 1, hexz(b), 0, "", "");
  }
  if (state.hazeremoval.enabled) {
    auto b = blob(8); write_at(b, 0, state.hazeremoval.strength); write_at(b, 4, state.hazeremoval.distance);
    emit_hist("hazeremoval", true, 1, hexz(b), 0, "", "");
  }
  if (state.denoiseprofile.enabled) {
    auto b = blob(20); float radius = 1.0f;
    write_at(b, 0, radius); write_at(b, 4, state.denoiseprofile.strength);
    emit_hist("denoiseprofile", true, 12, hexz(b), 0, "", "");
  }
  if (state.diffuse.enabled) {
    auto b = blob(48);
    write_at(b, 0, state.diffuse.iterations); write_at(b, 4, state.diffuse.radius); write_at(b, 12, state.diffuse.sharpness);
    emit_hist("diffuse", true, 2, hexz(b), state.diffuse.multi_priority, state.diffuse.multi_name,
              emit_mask_and_blend(state.diffuse.mask));
  }
  if (state.primaries.enabled) {
    auto b = blob(32);
    write_at(b, 0, state.primaries.achromatic_tint_hue); write_at(b, 4, state.primaries.achromatic_tint_purity);
    write_at(b, 8, state.primaries.red_hue); write_at(b, 12, state.primaries.red_purity);
    write_at(b, 16, state.primaries.green_hue); write_at(b, 20, state.primaries.green_purity);
    write_at(b, 24, state.primaries.blue_hue); write_at(b, 28, state.primaries.blue_purity);
    emit_hist("primaries", true, 1, hexz(b), 0, "", emit_mask_and_blend(state.primaries.mask));
  }
  if (state.rgblevels.enabled) {
    auto b = blob(44); write_at(b, 0, state.rgblevels.autoscale);
    for (int c = 0; c < 3; ++c) for (int k = 0; k < 3; ++k)
      write_at(b, 8 + size_t(c * 3 + k) * 4, state.rgblevels.levels[c][k]);
    emit_hist("rgblevels", true, 1, hexz(b), 0, "", emit_mask_and_blend(state.rgblevels.mask));
  }
  if (state.colorharmonizer.enabled) {
    auto b = blob(16);
    write_at(b, 0, state.colorharmonizer.rule); write_at(b, 4, state.colorharmonizer.anchor_hue);
    write_at(b, 8, state.colorharmonizer.pull_strength); write_at(b, 12, state.colorharmonizer.neutral_protection);
    emit_hist("colorharmonizer", true, 1, hexz(b), 0, "", "");
  }
  if (state.contrastntexture.enabled) {
    auto b = blob(20);
    write_at(b, 0, state.contrastntexture.gain_coarse); write_at(b, 4, state.contrastntexture.gain_medium);
    write_at(b, 8, state.contrastntexture.gain_fine); write_at(b, 16, state.contrastntexture.halo_control);
    emit_hist("contrastntexture", true, 1, hexz(b), 0, "", "");
  }
  if (state.lut3d.enabled) {
    auto b = blob(520);
    const size_t n = std::min<size_t>(511, state.lut3d.filepath.size());
    if (n) std::memcpy(b.data(), state.lut3d.filepath.data(), n);
    write_at(b, 512, state.lut3d.colorspace); write_at(b, 516, state.lut3d.interpolation);
    emit_hist("lut3d", true, 3, hexz(b), 0, "", emit_mask_and_blend(state.lut3d.mask));
  }
  if (state.negadoctor.enabled) {
    auto b = blob(68);
    write_at(b, 0, state.negadoctor.film_stock);
    for (int i = 0; i < 4; ++i) write_at(b, 4 + size_t(i) * 4, state.negadoctor.dmin[i]);
    for (int i = 0; i < 4; ++i) write_at(b, 20 + size_t(i) * 4, state.negadoctor.wb_high[i]);
    for (int i = 0; i < 4; ++i) write_at(b, 36 + size_t(i) * 4, state.negadoctor.offset[i]);
    write_at(b, 52, state.negadoctor.dmax); write_at(b, 56, state.negadoctor.black);
    write_at(b, 60, state.negadoctor.gamma); write_at(b, 64, state.negadoctor.soft_clip);
    emit_hist("negadoctor", true, 2, hexz(b), 0, "", "");
  }
  if (state.spektrafilm.enabled) {
    auto b = blob(8); write_at(b, 0, state.spektrafilm.contrast); write_at(b, 4, state.spektrafilm.saturation);
    emit_hist("spektrafilm", true, 1, hexz(b), 0, "", "");
  }
  if (state.monochrome.enabled) {
    auto b = blob(16);
    write_at(b, 0, state.monochrome.a); write_at(b, 4, state.monochrome.b);
    write_at(b, 8, state.monochrome.size); write_at(b, 12, state.monochrome.highlights);
    emit_hist("monochrome", true, 2, hexz(b), 0, "", "");
  }
  if (state.colorcontrast.enabled) {
    auto b = blob(16);
    write_at(b, 0, state.colorcontrast.a_steepness); write_at(b, 4, state.colorcontrast.a_offset);
    write_at(b, 8, state.colorcontrast.b_steepness); write_at(b, 12, state.colorcontrast.b_offset);
    emit_hist("colorcontrast", true, 2, hexz(b), 0, "", "");
  }
  if (state.splittoning.enabled) {
    auto b = blob(24);
    write_at(b, 0, state.splittoning.shadow_hue); write_at(b, 4, state.splittoning.shadow_saturation);
    write_at(b, 8, state.splittoning.highlight_hue); write_at(b, 12, state.splittoning.highlight_saturation);
    write_at(b, 16, state.splittoning.balance); write_at(b, 20, state.splittoning.compress);
    emit_hist("splittoning", true, 1, hexz(b), 0, "", "");
  }
  if (state.graduatednd.enabled) {
    auto b = blob(24);
    write_at(b, 0, state.graduatednd.density); write_at(b, 4, state.graduatednd.hardness);
    write_at(b, 8, state.graduatednd.rotation); write_at(b, 12, state.graduatednd.offset);
    write_at(b, 16, state.graduatednd.hue); write_at(b, 20, state.graduatednd.saturation);
    emit_hist("graduatednd", true, 1, hexz(b), 0, "", "");
  }
  if (state.vignette.enabled) {
    auto b = blob(28);
    write_at(b, 0, state.vignette.scale); write_at(b, 4, state.vignette.falloff_scale);
    write_at(b, 8, state.vignette.brightness); write_at(b, 12, state.vignette.saturation);
    write_at(b, 16, state.vignette.cx); write_at(b, 20, state.vignette.cy);
    emit_hist("vignette", true, 4, hexz(b), 0, "", "");
  }
  if (state.blurs.enabled) {
    auto b = blob(12); write_at(b, 0, state.blurs.type); write_at(b, 4, state.blurs.radius); write_at(b, 8, state.blurs.angle);
    emit_hist("blurs", true, 1, hexz(b), 0, "", "");
  }
  if (state.grain.enabled) {
    auto b = blob(16); uint32_t zero = 0;
    write_at(b, 0, zero); write_at(b, 4, state.grain.scale); write_at(b, 8, state.grain.strength); write_at(b, 12, state.grain.midtones_bias);
    emit_hist("grain", true, 2, hexz(b), 0, "", "");
  }
  if (state.bilat.enabled) {
    auto b = blob(20);
    write_at(b, 0, state.bilat.mode); write_at(b, 4, state.bilat.sigma_r); write_at(b, 8, state.bilat.sigma_s);
    write_at(b, 12, state.bilat.detail); write_at(b, 16, state.bilat.midtone);
    emit_hist("bilat", true, 3, hexz(b), 0, "", "");
  }
  if (state.nlmeans.enabled) {
    auto b = blob(16);
    write_at(b, 0, state.nlmeans.radius); write_at(b, 4, state.nlmeans.strength);
    write_at(b, 8, state.nlmeans.luma); write_at(b, 12, state.nlmeans.chroma);
    emit_hist("nlmeans", true, 2, hexz(b), 0, "", "");
  }
  if (state.sharpen.enabled) {
    auto b = blob(12);
    write_at(b, 0, state.sharpen.radius); write_at(b, 4, state.sharpen.amount); write_at(b, 8, state.sharpen.threshold);
    emit_hist("sharpen", true, 1, hexz(b), 0, "", "");
  }
  if (state.highpass.enabled) {
    auto b = blob(8); write_at(b, 0, state.highpass.sharpness); write_at(b, 4, state.highpass.contrast);
    emit_hist("highpass", true, 1, hexz(b), 0, "", "");
  }
  if (state.lowpass.enabled) {
    auto b = blob(20);
    write_at(b, 4, state.lowpass.radius); write_at(b, 8, state.lowpass.contrast);
    write_at(b, 12, state.lowpass.brightness); write_at(b, 16, state.lowpass.saturation);
    emit_hist("lowpass", true, 4, hexz(b), 0, "", "");
  }
  if (state.soften.enabled) {
    auto b = blob(16);
    write_at(b, 0, state.soften.size); write_at(b, 4, state.soften.saturation);
    write_at(b, 8, state.soften.brightness); write_at(b, 12, state.soften.amount);
    emit_hist("soften", true, 1, hexz(b), 0, "", "");
  }
  if (state.censorize.enabled) {
    auto b = blob(16);
    write_at(b, 0, state.censorize.radius_1); write_at(b, 4, state.censorize.pixelate);
    write_at(b, 8, state.censorize.radius_2); write_at(b, 12, state.censorize.noise);
    emit_hist("censorize", true, 1, hexz(b), 0, "", emit_mask_and_blend(state.censorize.mask));
  }
  if (state.borders.enabled) {
    auto b = blob(24);
    write_at(b, 0, state.borders.color[0]); write_at(b, 4, state.borders.color[1]);
    write_at(b, 8, state.borders.color[2]); write_at(b, 20, state.borders.size);
    emit_hist("borders", true, 4, hexz(b), 0, "", "");
  }
  if (state.enlargecanvas.enabled) {
    auto b = blob(16);
    write_at(b, 0, state.enlargecanvas.percent_left); write_at(b, 4, state.enlargecanvas.percent_right);
    write_at(b, 8, state.enlargecanvas.percent_top); write_at(b, 12, state.enlargecanvas.percent_bottom);
    emit_hist("enlargecanvas", true, 1, hexz(b), 0, "", "");
  }
  if (state.dither.enabled) {
    auto b = blob(4); write_at(b, 0, state.dither.dither_type);
    emit_hist("dither", true, 2, hexz(b), 0, "", "");
  }


  // Opaque round-trip pass-through entries
  for (const auto& oe : state.opaque_entries) {
    emit_hist(oe.operation, oe.enabled, oe.modversion, oe.params_blob,
              oe.multi_priority, oe.multi_name, oe.blendop_params_blob);
  }

  // Check if multi-instance requires custom iop_order_version="0" + complete v50/v50_jpg iop_order_list
  bool has_multi = (state.exposure_instances.size() > 1 ||
                    state.colorbalancergb_instances.size() > 1 ||
                    state.rasterfiles.size() > 1);
  int32_t out_order_ver = has_multi ? 0 : (is_rgb_input ? 5 : state.iop_order_version);

  std::string full_order_list;
  if (out_order_ver == 0) {
    static const char* kV50Raw[] = {
        "rawprepare", "invert", "temperature", "rasterfile", "highlights",
        "cacorrect", "hotpixels", "rawdenoise", "demosaic", "denoiseprofile",
        "bilateral", "rotatepixels", "scalepixels", "lens", "cacorrectrgb",
        "hazeremoval", "ashift", "flip", "enlargecanvas", "overlay", "clipping",
        "liquify", "spots", "retouch", "exposure", "mask_manager", "tonemap",
        "toneequal", "crop", "graduatednd", "profile_gamma", "equalizer",
        "colorin", "channelmixerrgb", "diffuse", "censorize", "negadoctor",
        "blurs", "primaries", "nlmeans", "colorchecker", "defringe", "atrous",
        "lowpass", "highpass", "sharpen", "colortransfer", "colormapping",
        "channelmixer", "basicadj", "colorbalance", "colorequal", "colorbalancergb",
        "rgbcurve", "rgblevels", "basecurve", "filmic", "sigmoid", "agx",
        "filmicrgb", "lut3d", "colisa", "tonecurve", "levels", "shadhi",
        "zonesystem", "globaltonemap", "relight", "bilat", "colorcorrection",
        "colorcontrast", "velvia", "vibrance", "colorzones", "bloom", "colorize",
        "lowlight", "monochrome", "grain", "soften", "splittoning", "vignette",
        "colorreconstruct", "colorout", "clahe", "finalscale", "overexposed",
        "rawoverexposed", "dither", "borders", "watermark", "gamma"
    };
    static const char* kV50Jpg[] = {
        "rawprepare", "invert", "temperature", "rasterfile", "highlights",
        "cacorrect", "hotpixels", "rawdenoise", "demosaic",
        "colorin",
        "denoiseprofile", "bilateral", "rotatepixels", "scalepixels", "lens",
        "cacorrectrgb", "hazeremoval", "ashift", "flip", "enlargecanvas",
        "overlay", "clipping", "liquify", "spots", "retouch", "exposure",
        "mask_manager", "tonemap", "toneequal", "crop", "graduatednd",
        "profile_gamma", "equalizer",
        "channelmixerrgb", "diffuse", "censorize", "negadoctor",
        "blurs", "primaries", "nlmeans", "colorchecker", "defringe", "atrous",
        "lowpass", "highpass", "sharpen", "colortransfer", "colormapping",
        "channelmixer", "basicadj", "colorbalance", "colorequal", "colorbalancergb",
        "rgbcurve", "rgblevels", "basecurve", "filmic", "sigmoid", "agx",
        "filmicrgb", "lut3d", "colisa", "tonecurve", "levels", "shadhi",
        "zonesystem", "globaltonemap", "relight", "bilat", "colorcorrection",
        "colorcontrast", "velvia", "vibrance", "colorzones", "bloom", "colorize",
        "lowlight", "monochrome", "grain", "soften", "splittoning", "vignette",
        "colorreconstruct", "colorout", "clahe", "finalscale", "overexposed",
        "rawoverexposed", "dither", "borders", "watermark", "gamma"
    };
    const char* const* base_arr = is_rgb_input ? kV50Jpg : kV50Raw;
    const size_t base_len = is_rgb_input ? (sizeof(kV50Jpg) / sizeof(kV50Jpg[0]))
                                         : (sizeof(kV50Raw) / sizeof(kV50Raw[0]));
    std::ostringstream ol;
    bool first_o = true;
    auto push_o = [&](const std::string& s) {
      if (!first_o) ol << ",";
      first_o = false;
      ol << s;
    };
    for (size_t idx = 0; idx < base_len; ++idx) {
      std::string op(base_arr[idx]);
      if (op == "exposure" && !state.exposure_instances.empty()) {
        for (const auto& ep : state.exposure_instances) {
          push_o("exposure," + std::to_string(ep.multi_priority));
        }
      } else if (op == "colorbalancergb" && !state.colorbalancergb_instances.empty()) {
        for (const auto& cb : state.colorbalancergb_instances) {
          push_o("colorbalancergb," + std::to_string(cb.multi_priority));
        }
      } else if (op == "rasterfile" && !state.rasterfiles.empty()) {
        for (const auto& rf : state.rasterfiles) {
          push_o("rasterfile," + std::to_string(rf.multi_priority));
        }
      } else {
        push_o(op + ",0");
      }
    }
    full_order_list = ol.str();
  }

  std::ostringstream doc;
  doc << "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n"
      << "<x:xmpmeta xmlns:x=\"adobe:ns:meta/\" x:xmptk=\"Blazingtable 0.4.0\">\n"
      << " <rdf:RDF xmlns:rdf=\"http://www.w3.org/1999/02/22-rdf-syntax-ns#\">\n"
      << "  <rdf:Description rdf:about=\"\"\n"
      << "    xmlns:darktable=\"http://darktable.sf.net/\"\n"
      << "    xmlns:blazingtable=\"https://github.com/HiggsBoson97/blazingtable/ns/1.0/\"\n"
      << "    darktable:xmp_version=\"5\"\n"
      << "    darktable:history_end=\"" << next_hist_num << "\"\n"
      << "    darktable:iop_order_version=\"" << out_order_ver << "\"";
  if (state.ane.raw_denoise.enabled) {
    doc << "\n    blazingtable:ai_raw_denoise_strength=\"" << state.ane.raw_denoise.strength << "\""
        << "\n    blazingtable:ai_raw_denoise_blend=\"" << state.ane.raw_denoise.blend << "\"";
  }
  if (state.ane.rgb_denoise.enabled) {
    doc << "\n    blazingtable:ai_denoise_strength=\"" << state.ane.rgb_denoise.strength << "\""
        << "\n    blazingtable:ai_denoise_detail=\"" << state.ane.rgb_denoise.detail_recovery << "\"";
  }
  if (state.ane.upscale.enabled) {
    doc << "\n    blazingtable:ai_upscale_scale=\"" << state.ane.upscale.scale << "\""
        << "\n    blazingtable:ai_upscale_sharpness=\"" << state.ane.upscale.sharpness << "\"";
  }
  if (state.ane.mask.enabled && !state.ane.mask.mode.empty()) {
    doc << "\n    blazingtable:ai_mask_mode=\"" << state.ane.mask.mode << "\""
        << "\n    blazingtable:ai_mask_feather=\"" << state.ane.mask.feather << "\""
        << "\n    blazingtable:ai_mask_invert=\"" << (state.ane.mask.invert ? 1 : 0) << "\"";
    if (!state.ane.mask.export_png_path.empty())
      doc << "\n    blazingtable:ai_mask_export_png=\"" << xml_escape(state.ane.mask.export_png_path) << "\"";
    if (!state.ane.mask.points.empty()) {
      doc << "\n    blazingtable:ai_mask_points=\"";
      for (size_t i = 0; i < state.ane.mask.points.size(); ++i) {
        const auto& pt = state.ane.mask.points[i];
        if (i) doc << ";";
        doc << pt.x << "," << pt.y << "," << pt.label;
      }
      doc << "\"";
    }
    if (state.ane.mask.has_box) {
      doc << "\n    blazingtable:ai_mask_box=\"" << state.ane.mask.box[0] << "," << state.ane.mask.box[1]
          << "," << state.ane.mask.box[2] << "," << state.ane.mask.box[3] << "\"";
    }
  }
  if (out_order_ver == 0 && !full_order_list.empty()) {
    doc << "\n    darktable:iop_order_list=\"" << full_order_list << "\"";
  }
  doc << ">\n";
  if (!masks_xml.str().empty()) {
    doc << "   <darktable:masks_history>\n    <rdf:Seq>\n"
        << masks_xml.str()
        << "    </rdf:Seq>\n   </darktable:masks_history>\n";
  }
  doc << "   <darktable:history>\n    <rdf:Seq>\n"
      << hist_xml.str()
      << "    </rdf:Seq>\n   </darktable:history>\n"
      << "  </rdf:Description>\n"
      << " </rdf:RDF>\n"
      << "</x:xmpmeta>\n";
  return doc.str();
}

std::string serialize_pipestate_to_json(const PipeState& st,
                                        const std::string& source_xmp) {
  std::ostringstream os;
  os << std::setprecision(7);
  os << "{\n";
  os << "  \"schema_version\": \"0.5.0\",\n";
  if (!source_xmp.empty()) {
    os << "  \"source_xmp\": \"" << json_escape(source_xmp) << "\",\n";
  }
  os << "  \"history_end\": " << st.history_end << ",\n";
  os << "  \"iop_order_version\": " << st.iop_order_version << ",\n";
  os << "  \"ops\": [\n";
  bool first = true;
  auto sep = [&]() { if (!first) os << ",\n"; first = false; };

  if (st.temperature.enabled && st.temperature.override_wb) {
    sep();
    const float green = st.temperature.mul[1];
    os << "    {\"op\":\"temperature\",\"enabled\":true,\"params\":{\"red\":" << st.temperature.mul[0] * green
       << ",\"green\":" << green << ",\"blue\":" << st.temperature.mul[2] * green << "}}";
  }
  if (st.flip.enabled) {
    sep();
    os << "    {\"op\":\"flip\",\"enabled\":true,\"params\":{\"orientation\":" << st.flip.orientation << "}}";
  }
  for (const auto& rf : st.rasterfiles) {
    sep();
    os << "    {\"op\":\"rasterfile\",\"enabled\":" << (rf.enabled ? "true" : "false")
       << ",\"instance\":" << rf.multi_priority
       << ",\"multi_name\":\"" << json_escape(rf.multi_name)
       << "\",\"params\":{\"mode\":" << rf.mode
       << ",\"path\":\"" << json_escape(rf.path)
       << "\",\"file\":\"" << json_escape(rf.file) << "\"}}";
  }
  if (!st.exposure_instances.empty()) {
    for (const auto& ep : st.exposure_instances) {
      sep();
      os << "    {\"op\":\"exposure\",\"enabled\":" << (ep.enabled ? "true" : "false")
         << ",\"instance\":" << ep.multi_priority
         << ",\"multi_name\":\"" << json_escape(ep.multi_name)
         << "\",\"params\":{\"mode\":" << ep.mode
         << ",\"black\":" << ep.black
         << ",\"exposure\":" << ep.ev
         << ",\"compensate_exposure_bias\":" << (ep.compensate_exposure_bias ? "true" : "false")
         << ",\"compensate_hilite_pres\":" << (ep.compensate_hilite_pres ? "true" : "false") << "}";
      if (ep.mask.enabled || ep.mask.has_blend) {
        os << ",\"mask\":";
        emit_mask_json(os, ep.mask);
      }
      os << "}";
    }
  } else if (st.exposure.enabled) {
    sep();
    os << "    {\"op\":\"exposure\",\"enabled\":true,\"instance\":0,\"params\":{\"exposure\":"
       << st.exposure.ev << ",\"black\":" << st.exposure.black << "}}";
  }
  if (st.crop.enabled) {
    sep();
    os << "    {\"op\":\"crop\",\"enabled\":true,\"params\":{\"cx\":" << st.crop.cx
       << ",\"cy\":" << st.crop.cy << ",\"cw\":" << st.crop.cw << ",\"ch\":" << st.crop.ch << "}}";
  }
  if (st.toneequal.enabled) {
    sep();
    os << "    {\"op\":\"toneequal\",\"enabled\":true,\"params\":{\"ev\":[";
    for (int i = 0; i < 9; ++i) os << (i ? "," : "") << st.toneequal.ev[i];
    os << "],\"smoothing\":" << st.toneequal.smoothing
       << ",\"feathering\":" << st.toneequal.feathering
       << ",\"exposure_boost\":" << st.toneequal.exposure_boost << "}}";
  }
  if (st.denoiseprofile.enabled) {
    sep();
    os << "    {\"op\":\"denoiseprofile\",\"enabled\":true,\"params\":{\"strength\":"
       << st.denoiseprofile.strength << "}}";
  }
  if (st.diffuse.enabled) {
    sep();
    os << "    {\"op\":\"diffuse\",\"enabled\":true,\"params\":{\"iterations\":"
       << st.diffuse.iterations << ",\"radius\":" << st.diffuse.radius
       << ",\"sharpness\":" << st.diffuse.sharpness << "}}";
  }
  if (st.hazeremoval.enabled) {
    sep();
    os << "    {\"op\":\"hazeremoval\",\"enabled\":true,\"params\":{\"strength\":"
       << st.hazeremoval.strength << ",\"distance\":" << st.hazeremoval.distance << "}}";
  }
  if (st.lens.enabled) {
    sep();
    os << "    {\"op\":\"lens\",\"enabled\":true,\"params\":{\"k1\":" << st.lens.k1
       << ",\"k2\":" << st.lens.k2 << ",\"tca_r\":" << st.lens.tca_r
       << ",\"tca_b\":" << st.lens.tca_b << ",\"vignette_corr\":" << st.lens.vignette_corr << "}}";
  }
  if (st.channelmixerrgb.enabled) {
    sep();
    os << "    {\"op\":\"channelmixerrgb\",\"enabled\":true,\"params\":{"
       << "\"illuminant\":" << st.channelmixerrgb.illuminant
       << ",\"adaptation\":" << st.channelmixerrgb.adaptation
       << ",\"x\":" << st.channelmixerrgb.x
       << ",\"y\":" << st.channelmixerrgb.y
       << ",\"temperature\":" << st.channelmixerrgb.temperature
       << ",\"gamut\":" << st.channelmixerrgb.gamut
       << ",\"clip\":" << (st.channelmixerrgb.clip ? "true" : "false") << "}}";
  }
  if (st.colorequal.enabled) {
    sep();
    os << "    {\"op\":\"colorequal\",\"enabled\":true,\"params\":{\"hue_shift\":" << st.colorequal.hue_shift
       << ",\"smoothing_hue\":" << st.colorequal.smoothing_hue
       << ",\"threshold\":" << st.colorequal.threshold
       << ",\"sat\":[";
    for (int i = 0; i < 8; ++i) os << (i ? "," : "") << st.colorequal.sat[i];
    os << "],\"hue\":[";
    for (int i = 0; i < 8; ++i) os << (i ? "," : "") << st.colorequal.hue[i];
    os << "],\"bright\":[";
    for (int i = 0; i < 8; ++i) os << (i ? "," : "") << st.colorequal.bright[i];
    os << "]}}";
  }
  if (!st.colorbalancergb_instances.empty()) {
    for (const auto& cb : st.colorbalancergb_instances) {
      sep();
      os << "    {\"op\":\"colorbalancergb\",\"enabled\":" << (cb.enabled ? "true" : "false")
         << ",\"instance\":" << cb.multi_priority
         << ",\"multi_name\":\"" << json_escape(cb.multi_name)
         << "\",\"params\":{\"shadows_Y\":" << cb.shadows_Y
         << ",\"shadows_C\":" << cb.shadows_C << ",\"shadows_H\":" << cb.shadows_H
         << ",\"midtones_Y\":" << cb.midtones_Y << ",\"midtones_C\":" << cb.midtones_C << ",\"midtones_H\":" << cb.midtones_H
         << ",\"highlights_Y\":" << cb.highlights_Y << ",\"highlights_C\":" << cb.highlights_C << ",\"highlights_H\":" << cb.highlights_H
         << ",\"global_Y\":" << cb.global_Y << ",\"global_C\":" << cb.global_C << ",\"global_H\":" << cb.global_H
         << ",\"chroma_global\":" << cb.chroma_global
         << ",\"saturation_global\":" << cb.saturation_global
         << ",\"vibrance\":" << cb.vibrance
         << ",\"contrast\":" << cb.contrast
         << ",\"grey_fulcrum\":" << cb.grey_fulcrum << "}";
      if (cb.mask.enabled || cb.mask.has_blend) {
        os << ",\"mask\":";
        emit_mask_json(os, cb.mask);
      }
      os << "}";
    }
  } else if (st.colorbalancergb.enabled) {
    sep();
    const auto& cb = st.colorbalancergb;
    os << "    {\"op\":\"colorbalancergb\",\"enabled\":true,\"instance\":0,\"params\":{"
       << "\"contrast\":" << cb.contrast << ",\"vibrance\":" << cb.vibrance
       << ",\"saturation_global\":" << cb.saturation_global << "}}";
  }
  if (st.hotpixels.enabled) {
    sep(); os << "    {\"op\":\"hotpixels\",\"enabled\":true,\"params\":{\"strength\":" << st.hotpixels.strength << ",\"threshold\":" << st.hotpixels.threshold << "}}";
  }
  if (st.rawdenoise.enabled) {
    sep(); os << "    {\"op\":\"rawdenoise\",\"enabled\":true,\"params\":{\"threshold\":" << st.rawdenoise.threshold << "}}";
  }
  if (st.cacorrectrgb.enabled) {
    sep(); os << "    {\"op\":\"cacorrectrgb\",\"enabled\":true,\"params\":{\"radius\":" << st.cacorrectrgb.radius << ",\"strength\":" << st.cacorrectrgb.strength << "}}";
  }
  if (st.ashift.enabled) {
    sep(); os << "    {\"op\":\"ashift\",\"enabled\":true,\"params\":{\"rotation\":" << st.ashift.rotation << ",\"lensshift_v\":" << st.ashift.lensshift_v << ",\"lensshift_h\":" << st.ashift.lensshift_h << ",\"shear\":" << st.ashift.shear << "}}";
  }
  if (st.primaries.enabled) {
    sep(); os << "    {\"op\":\"primaries\",\"enabled\":true,\"params\":{\"achromatic_tint_hue\":" << st.primaries.achromatic_tint_hue
       << ",\"achromatic_tint_purity\":" << st.primaries.achromatic_tint_purity
       << ",\"red_hue\":" << st.primaries.red_hue << ",\"red_purity\":" << st.primaries.red_purity
       << ",\"green_hue\":" << st.primaries.green_hue << ",\"green_purity\":" << st.primaries.green_purity
       << ",\"blue_hue\":" << st.primaries.blue_hue << ",\"blue_purity\":" << st.primaries.blue_purity << "}}";
  }
  if (st.rgblevels.enabled) {
    sep(); os << "    {\"op\":\"rgblevels\",\"enabled\":true,\"params\":{\"black\":" << st.rgblevels.levels[0][0]
       << ",\"gray\":" << st.rgblevels.levels[0][1] << ",\"white\":" << st.rgblevels.levels[0][2] << "}}";
  }
  if (st.colorharmonizer.enabled) {
    sep(); os << "    {\"op\":\"colorharmonizer\",\"enabled\":true,\"params\":{\"anchor_hue\":" << st.colorharmonizer.anchor_hue
       << ",\"pull_strength\":" << st.colorharmonizer.pull_strength << ",\"neutral_protection\":" << st.colorharmonizer.neutral_protection << "}}";
  }
  if (st.contrastntexture.enabled) {
    sep(); os << "    {\"op\":\"contrastntexture\",\"enabled\":true,\"params\":{\"gain_coarse\":" << st.contrastntexture.gain_coarse
       << ",\"gain_medium\":" << st.contrastntexture.gain_medium << ",\"gain_fine\":" << st.contrastntexture.gain_fine << "}}";
  }
  if (st.lut3d.enabled) {
    sep(); os << "    {\"op\":\"lut3d\",\"enabled\":true,\"params\":{\"filepath\":\"" << json_escape(st.lut3d.filepath)
       << "\",\"colorspace\":" << st.lut3d.colorspace << "}}";
  }
  if (st.negadoctor.enabled) {
    sep(); os << "    {\"op\":\"negadoctor\",\"enabled\":true,\"params\":{\"dmax\":" << st.negadoctor.dmax
       << ",\"black\":" << st.negadoctor.black << ",\"gamma\":" << st.negadoctor.gamma << "}}";
  }
  if (st.spektrafilm.enabled) {
    sep(); os << "    {\"op\":\"spektrafilm\",\"enabled\":true,\"params\":{\"contrast\":" << st.spektrafilm.contrast
       << ",\"saturation\":" << st.spektrafilm.saturation << "}}";
  }
  if (st.monochrome.enabled) {
    sep(); os << "    {\"op\":\"monochrome\",\"enabled\":true,\"params\":{\"a\":" << st.monochrome.a << ",\"b\":" << st.monochrome.b << "}}";
  }
  if (st.colorcontrast.enabled) {
    sep(); os << "    {\"op\":\"colorcontrast\",\"enabled\":true,\"params\":{\"a_steepness\":" << st.colorcontrast.a_steepness
       << ",\"b_steepness\":" << st.colorcontrast.b_steepness << "}}";
  }
  if (st.splittoning.enabled) {
    sep(); os << "    {\"op\":\"splittoning\",\"enabled\":true,\"params\":{\"shadow_hue\":" << st.splittoning.shadow_hue
       << ",\"shadow_saturation\":" << st.splittoning.shadow_saturation
       << ",\"highlight_hue\":" << st.splittoning.highlight_hue << ",\"highlight_saturation\":" << st.splittoning.highlight_saturation
       << ",\"balance\":" << st.splittoning.balance << ",\"compress\":" << st.splittoning.compress << "}}";
  }
  if (st.graduatednd.enabled) {
    sep(); os << "    {\"op\":\"graduatednd\",\"enabled\":true,\"params\":{\"density\":" << st.graduatednd.density
       << ",\"hardness\":" << st.graduatednd.hardness << ",\"rotation\":" << st.graduatednd.rotation
       << ",\"offset\":" << st.graduatednd.offset << ",\"hue\":" << st.graduatednd.hue << ",\"saturation\":" << st.graduatednd.saturation << "}}";
  }
  if (st.blurs.enabled) {
    sep(); os << "    {\"op\":\"blurs\",\"enabled\":true,\"params\":{\"type\":" << st.blurs.type << ",\"radius\":" << st.blurs.radius << ",\"angle\":" << st.blurs.angle << "}}";
  }
  if (st.bilat.enabled) {
    sep(); os << "    {\"op\":\"bilat\",\"enabled\":true,\"params\":{\"detail\":" << st.bilat.detail << ",\"midtone\":" << st.bilat.midtone << "}}";
  }
  if (st.nlmeans.enabled) {
    sep(); os << "    {\"op\":\"nlmeans\",\"enabled\":true,\"params\":{\"strength\":" << st.nlmeans.strength << "}}";
  }
  if (st.sharpen.enabled) {
    sep(); os << "    {\"op\":\"sharpen\",\"enabled\":true,\"params\":{\"radius\":" << st.sharpen.radius
       << ",\"amount\":" << st.sharpen.amount << ",\"threshold\":" << st.sharpen.threshold << "}}";
  }
  if (st.highpass.enabled) {
    sep(); os << "    {\"op\":\"highpass\",\"enabled\":true,\"params\":{\"sharpness\":" << st.highpass.sharpness
       << ",\"contrast\":" << st.highpass.contrast << "}}";
  }
  if (st.lowpass.enabled) {
    sep(); os << "    {\"op\":\"lowpass\",\"enabled\":true,\"params\":{\"radius\":" << st.lowpass.radius
       << ",\"contrast\":" << st.lowpass.contrast << ",\"brightness\":" << st.lowpass.brightness << "}}";
  }
  if (st.soften.enabled) {
    sep(); os << "    {\"op\":\"soften\",\"enabled\":true,\"params\":{\"size\":" << st.soften.size << ",\"amount\":" << st.soften.amount << "}}";
  }
  if (st.censorize.enabled) {
    sep(); os << "    {\"op\":\"censorize\",\"enabled\":true,\"params\":{\"pixelate\":" << st.censorize.pixelate << "}}";
  }
  if (st.borders.enabled) {
    sep(); os << "    {\"op\":\"borders\",\"enabled\":true,\"params\":{\"size\":" << st.borders.size
       << ",\"r\":" << st.borders.color[0] << ",\"g\":" << st.borders.color[1] << ",\"b\":" << st.borders.color[2] << "}}";
  }
  if (st.enlargecanvas.enabled) {
    sep(); os << "    {\"op\":\"enlargecanvas\",\"enabled\":true,\"params\":{\"percent_left\":" << st.enlargecanvas.percent_left
       << ",\"percent_right\":" << st.enlargecanvas.percent_right << ",\"percent_top\":" << st.enlargecanvas.percent_top
       << ",\"percent_bottom\":" << st.enlargecanvas.percent_bottom << "}}";
  }
  if (st.dither.enabled) {
    sep(); os << "    {\"op\":\"dither\",\"enabled\":true,\"params\":{\"dither_type\":" << st.dither.dither_type << "}}";
  }
  if (st.vignette.enabled) {
    sep();
    os << "    {\"op\":\"vignette\",\"enabled\":true,\"params\":{\"scale\":" << st.vignette.scale
       << ",\"falloff_scale\":" << st.vignette.falloff_scale
       << ",\"brightness\":" << st.vignette.brightness << "}}";
  }
  if (st.grain.enabled) {
    sep();
    os << "    {\"op\":\"grain\",\"enabled\":true,\"params\":{\"strength\":" << st.grain.strength
       << ",\"scale\":" << st.grain.scale << "}}";
  }
  if (st.sigmoid.enabled) {
    sep();
    os << "    {\"op\":\"sigmoid\",\"enabled\":true,\"params\":{"
       << "\"middle_grey_contrast\":" << st.sigmoid.middle_grey_contrast
       << ",\"contrast_skewness\":" << st.sigmoid.contrast_skewness
       << ",\"display_white_target\":" << st.sigmoid.display_white_target
       << ",\"display_black_target\":" << st.sigmoid.display_black_target
       << ",\"color_processing\":" << st.sigmoid.color_processing
       << ",\"hue_preservation\":" << st.sigmoid.hue_preservation
       << ",\"purity\":" << st.sigmoid.purity << "}}";
  }
  if (st.agx.enabled) {
    sep();
    os << "    {\"op\":\"agx\",\"enabled\":true,\"params\":{"
       << "\"look_lift\":" << st.agx.look_lift
       << ",\"look_slope\":" << st.agx.look_slope
       << ",\"look_brightness\":" << st.agx.look_brightness
       << ",\"look_saturation\":" << st.agx.look_saturation
       << ",\"look_original_hue_mix_ratio\":" << st.agx.look_original_hue_mix_ratio
       << ",\"range_black_relative_ev\":" << st.agx.range_black_relative_ev
       << ",\"range_white_relative_ev\":" << st.agx.range_white_relative_ev
       << ",\"curve_pivot_x\":" << st.agx.curve_pivot_x
       << ",\"curve_pivot_y_linear_output\":" << st.agx.curve_pivot_y_linear_output
       << ",\"curve_contrast_around_pivot\":" << st.agx.curve_contrast_around_pivot
       << ",\"curve_toe_power\":" << st.agx.curve_toe_power
       << ",\"curve_shoulder_power\":" << st.agx.curve_shoulder_power
       << ",\"curve_gamma\":" << st.agx.curve_gamma << "}}";
  }
  if (st.filmicrgb.enabled) {
    sep();
    os << "    {\"op\":\"filmicrgb\",\"enabled\":true,\"params\":{\"contrast\":"
       << st.filmicrgb.contrast << ",\"saturation\":" << st.filmicrgb.saturation
       << ",\"grey_source\":" << st.filmicrgb.grey_source
       << ",\"black_ev\":" << st.filmicrgb.black_ev << ",\"white_ev\":" << st.filmicrgb.white_ev << "}}";
  }
  if (st.ane.raw_denoise.enabled) {
    sep();
    os << "    {\"op\":\"ai_raw_denoise\",\"enabled\":true,\"params\":{\"strength\":"
       << st.ane.raw_denoise.strength << ",\"blend\":" << st.ane.raw_denoise.blend << "}}";
  }
  if (st.ane.rgb_denoise.enabled) {
    sep();
    os << "    {\"op\":\"ai_denoise\",\"enabled\":true,\"params\":{\"strength\":"
       << st.ane.rgb_denoise.strength << ",\"detail_recovery\":" << st.ane.rgb_denoise.detail_recovery << "}}";
  }
  if (st.ane.mask.enabled) {
    sep();
    os << "    {\"op\":\"ai_mask\",\"enabled\":true,\"params\":{\"mode\":\""
       << json_escape(st.ane.mask.mode) << "\",\"invert\":"
       << (st.ane.mask.invert ? "true" : "false") << ",\"feather\":" << st.ane.mask.feather;
    if (!st.ane.mask.points.empty()) {
      os << ",\"points\":[";
      for (size_t i = 0; i < st.ane.mask.points.size(); ++i) {
        if (i) os << ",";
        os << "{\"x\":" << st.ane.mask.points[i].x << ",\"y\":" << st.ane.mask.points[i].y
           << ",\"label\":" << st.ane.mask.points[i].label << "}";
      }
      os << "]";
    }
    if (st.ane.mask.has_box) {
      os << ",\"box\":[" << st.ane.mask.box[0] << "," << st.ane.mask.box[1] << ","
         << st.ane.mask.box[2] << "," << st.ane.mask.box[3] << "]";
    }
    os << "}}";
  }
  if (st.ane.upscale.enabled) {
    sep();
    os << "    {\"op\":\"ai_upscale\",\"enabled\":true,\"params\":{\"scale\":"
       << st.ane.upscale.scale << ",\"sharpness\":" << st.ane.upscale.sharpness << "}}";
  }
  for (const auto& oe : st.opaque_entries) {
    sep();
    os << "    {\"op\":\"" << json_escape(oe.operation) << "\",\"enabled\":" << (oe.enabled ? "true" : "false")
       << ",\"instance\":" << oe.multi_priority
       << ",\"modversion\":" << oe.modversion
       << ",\"opaque\":true"
       << ",\"params_blob\":\"" << json_escape(oe.params_blob) << "\""
       << ",\"blendop_params_blob\":\"" << json_escape(oe.blendop_params_blob) << "\"}";
  }
  os << "\n  ]\n}\n";
  return os.str();
}

bool dump_xmp_to_json(const std::string& xmp_path,
                      std::string& out_json,
                      std::string& err,
                      const XmpParseOptions& opts) {
  PipeState st;
  XmpParseOptions dump_opts = opts;
  // During dump, preserve unknown ops as opaque instead of aborting
  dump_opts.unsupported_policy = UnsupportedPolicy::Warn;
  parse_darktable_xmp(xmp_path, st, err, dump_opts);
  if (st.diagnostics.size() == 1 && st.diagnostics[0].code == "XMP_XML_PARSE") {
    return false;
  }
  out_json = serialize_pipestate_to_json(st, xmp_path);
  return true;
}

bool compile_edit_json(const std::string& json_text,
                       const std::string& base_dir,
                       const RawImageInfo* raw_info_opt,
                       PipeState& out_state,
                       std::string& out_xmp_xml,
                       std::string& out_write_xmp_path,
                       std::string& err,
                       const XmpParseOptions& opts) {
  JsonVal root;
  JsonParser parser(json_text);
  if (!parser.parse(root, err) || !root.is_obj()) {
    if (err.empty()) err = "Edit spec JSON root must be an object";
    DiagnosticIssue d{"error", "JSON_PARSE", "", 0, "", 0, "", err};
    out_state.diagnostics.push_back(std::move(d));
    return false;
  }

  const int32_t exif_orient = raw_info_opt ? raw_info_opt->exif_orientation
                                           : root.get_i("exif_orientation", 1);
  const std::string dt_target = root.get_s("dt_target", "5.6");
  out_write_xmp_path = root.get_s("write_xmp", "");

  // Optional base_xmp inheritance
  const std::string base_xmp = root.get_s("base_xmp", "");
  if (!base_xmp.empty()) {
    namespace fs = std::filesystem;
    fs::path p(base_xmp);
    if (p.is_relative() && !base_dir.empty()) p = fs::path(base_dir) / p;
    std::string berr;
    if (!parse_darktable_xmp(p.string(), out_state, berr, opts)) {
      err = "base_xmp error: " + berr;
      return false;
    }
  }

  static const std::set<std::string> kKnownParamKeys = {
      "a","a_steepness","achromatic_tint_hue","achromatic_tint_purity","adaptation","amount","anchor_hue","angle","auto_lens",
      "b","b_steepness","balance","black","black_ev","blend","blue_hue","blue_purity","brightness","brilliance_global","brilliance_highlights",
      "brilliance_midtones","brilliance_shadows","ch","chroma_global","chroma_highlights","chroma_midtones","chroma_shadows","chroma_strength",
      "clip","color_processing","colorspace","compensate_exposure_bias","compensate_hilite_pres","contrast","contrast_skewness",
      "curve_contrast_around_pivot","curve_gamma","curve_pivot_x","curve_pivot_y_linear_output","curve_shoulder_power","curve_toe_power",
      "cw","cx","cy","density","detail","detail_recovery","display_black_target","display_white_target","distance","dmax","ev",
      "export_png","exposure","exposure_boost","falloff_scale","feather","feathering","file","filepath","g","gain_coarse","gain_fine",
      "gain_medium","gamma","gamut","global_C","global_H","global_Y","gray","green_hue","green_purity","grey_fulcrum","hardness",
      "highlight_hue","highlight_saturation","highlights_C","highlights_H","highlights_Y","hue_angle","hue_preservation","hue_shift",
      "illuminant","invert","iterations","k1","k2","lens_sharpness","lensshift_h","lensshift_v","look_brightness","look_lift",
      "look_original_hue_mix_ratio","look_saturation","look_slope","middle_grey_contrast","midtones_C","midtones_H","midtones_Y",
      "midtones_bias","mode","neutral_protection","offset","orientation","path","percent_bottom","percent_left","percent_right",
      "percent_top","pixelate","pull_strength","purity","r","radius","range_black_relative_ev","range_white_relative_ev","ratio",
      "red","green","blue","red_hue","red_purity","rotation","saturation","saturation_global","saturation_highlights","saturation_midtones",
      "saturation_shadows","scale","shadow_hue","shadow_saturation","shadows_C","shadows_H","shadows_Y","sharpness","shear","size",
      "smoothing","smoothing_hue","strength","tca_b","tca_r","temperature","threshold","type","vibrance","vignette_corr","white","white_ev","grey_source","latitude","x","y","sat","hue","bright","box","points","label","export_overlay"
  };

  static const std::set<std::string> kFilmicParamKeys = {
      "grey_source", "gray", "black_ev", "white_ev", "contrast", "saturation"
  };

  auto apply_op_obj = [&](const JsonVal& jo, const std::string& ptr) {
    const std::string op = jo.get_s("op", "");
    const bool enabled = jo.get_b("enabled", true);
    const int32_t inst = jo.get_i("instance", 0);
    const std::string mname = jo.get_s("multi_name", "");
    const JsonVal* params = jo.get("params");
    const JsonVal* mask = jo.get("mask");

    if (params && params->is_obj()) {
      for (const auto& [key, value] : params->obj) {
        (void)value;
        const bool dynamic_color_key =
            (key.rfind("sat_", 0) == 0 || key.rfind("hue_", 0) == 0 || key.rfind("bright_", 0) == 0);
        const bool known_key = op == "filmicrgb" ? kFilmicParamKeys.count(key) != 0
                                                    : kKnownParamKeys.count(key) || dynamic_color_key;
        if (!known_key) {
          DiagnosticIssue d;
          d.severity = "error";
          d.code = "UNKNOWN_PARAM";
          d.operation = op;
          d.instance = inst;
          d.json_pointer = ptr + "/params/" + key;
          d.message = "Unknown parameter '" + key + "' for operation '" + op +
                      "'; check for a typo or consult --print-schema";
          out_state.diagnostics.push_back(std::move(d));
        }
      }
    }

    if (jo.get_b("opaque", false)) {
      OpaqueHistoryEntry oe;
      oe.operation = op;
      oe.enabled = enabled;
      oe.modversion = jo.get_i("modversion", 1);
      oe.multi_priority = inst;
      oe.multi_name = mname;
      oe.params_blob = jo.get_s("params_blob", "");
      oe.blendop_params_blob = jo.get_s("blendop_params_blob", "");
      out_state.opaque_entries.push_back(std::move(oe));
      return;
    }

    if (op == "exposure") {
      ExposureParams ep;
      ep.enabled = enabled;
      ep.multi_priority = inst;
      ep.multi_name = mname;
      if (params && params->is_obj()) {
        ep.mode = params->get_i("mode", 0);
        ep.black = params->get_f("black", 0.0f);
        ep.ev = params->get_f("exposure", params->get_f("ev", 0.0f));
        ep.compensate_exposure_bias = params->get_b("compensate_exposure_bias", false);
        ep.compensate_hilite_pres = params->get_b("compensate_hilite_pres", true);
      }
      if (mask) parse_json_mask(*mask, exif_orient, ep.mask, out_state.diagnostics, ptr + "/mask");
      // Replace existing instance if present, else append
      bool replaced = false;
      for (auto& existing : out_state.exposure_instances) {
        if (existing.multi_priority == inst) { existing = ep; replaced = true; break; }
      }
      if (!replaced) out_state.exposure_instances.push_back(ep);
      if (inst == 0) out_state.exposure = ep;
    } else if (op == "temperature") {
      out_state.temperature.enabled = enabled;
      out_state.temperature.override_wb = enabled;
      if (params && params->is_obj()) {
        const float green = params->get_f("green", 1.0f);
        const float red = params->get_f("red", green);
        const float blue = params->get_f("blue", green);
        if (green > 1e-4f) {
          out_state.temperature.mul[0] = red / green;
          out_state.temperature.mul[1] = 1.0f;
          out_state.temperature.mul[2] = blue / green;
          out_state.temperature.mul[3] = 1.0f;
        }
      }
    } else if (op == "flip") {
      out_state.flip.enabled = enabled;
      if (params && params->is_obj()) out_state.flip.orientation = params->get_i("orientation", -1);
    } else if (op == "crop") {
      out_state.crop.enabled = enabled;
      if (params && params->is_obj()) {
        out_state.crop.cx = params->get_f("cx", 0.0f);
        out_state.crop.cy = params->get_f("cy", 0.0f);
        out_state.crop.cw = params->get_f("cw", 1.0f);
        out_state.crop.ch = params->get_f("ch", 1.0f);
      }
    } else if (op == "toneequal") {
      out_state.toneequal.enabled = enabled;
      if (params && params->is_obj()) {
        if (const auto* ev = params->get("ev"); ev && ev->is_arr()) {
          for (size_t i = 0; i < std::min<size_t>(9, ev->arr.size()); ++i) {
            if (ev->arr[i].is_num()) out_state.toneequal.ev[i] = float(ev->arr[i].num);
          }
        }
        out_state.toneequal.smoothing = params->get_f("smoothing", 1.41421356f);
        out_state.toneequal.feathering = params->get_f("feathering", 1.0f);
        out_state.toneequal.exposure_boost = params->get_f("exposure_boost", 0.0f);
      }
      if (mask) parse_json_mask(*mask, exif_orient, out_state.toneequal.mask, out_state.diagnostics, ptr + "/mask");
    } else if (op == "channelmixerrgb") {
      out_state.channelmixerrgb.enabled = enabled;
      out_state.channelmixerrgb.multi_priority = inst;
      out_state.channelmixerrgb.multi_name = mname;
      if (params && params->is_obj()) {
        out_state.channelmixerrgb.illuminant = params->get_i("illuminant", 5);
        out_state.channelmixerrgb.adaptation = params->get_i("adaptation", 1);
        out_state.channelmixerrgb.x = params->get_f("x", 0.3127f);
        out_state.channelmixerrgb.y = params->get_f("y", 0.3290f);
        out_state.channelmixerrgb.temperature = params->get_f("temperature", 5003.0f);
        out_state.channelmixerrgb.gamut = params->get_f("gamut", 1.0f);
        out_state.channelmixerrgb.clip = params->get_b("clip", true);
      }
      if (mask) parse_json_mask(*mask, exif_orient, out_state.channelmixerrgb.mask, out_state.diagnostics, ptr + "/mask");
    } else if (op == "diffuse") {
      out_state.diffuse.enabled = enabled;
      if (params && params->is_obj()) {
        out_state.diffuse.iterations = std::clamp(params->get_i("iterations", 8), 1, 32);
        out_state.diffuse.radius = std::clamp(params->get_i("radius", 4), 1, 16);
        out_state.diffuse.sharpness = params->get_f("sharpness", 0.25f);
      }
    } else if (op == "denoiseprofile") {
      out_state.denoiseprofile.enabled = enabled;
      if (params && params->is_obj()) {
        out_state.denoiseprofile.strength = params->get_f("strength", 1.0f);
      }
    } else if (op == "colorequal") {
      out_state.colorequal.enabled = enabled;
      if (params && params->is_obj()) {
        out_state.colorequal.threshold = params->get_f("threshold", 0.1f);
        out_state.colorequal.smoothing_hue = params->get_f("smoothing_hue", 1.0f);
        out_state.colorequal.hue_shift = params->get_f("hue_shift", 0.0f);
        auto read8 = [&](const char* k, float dst[8]) {
          if (const auto* a = params->get(k); a && a->is_arr()) {
            for (size_t i = 0; i < std::min<size_t>(8, a->arr.size()); ++i) {
              if (a->arr[i].is_num()) dst[i] = float(a->arr[i].num);
            }
          }
        };
        read8("sat", out_state.colorequal.sat);
        read8("hue", out_state.colorequal.hue);
        read8("bright", out_state.colorequal.bright);
        const char* names[8] = {"red","orange","yellow","green","cyan","blue","lavender","magenta"};
        for (int i = 0; i < 8; ++i) {
          out_state.colorequal.sat[i] = params->get_f(std::string("sat_") + names[i], out_state.colorequal.sat[i]);
          out_state.colorequal.hue[i] = params->get_f(std::string("hue_") + names[i], out_state.colorequal.hue[i]);
          out_state.colorequal.bright[i] = params->get_f(std::string("bright_") + names[i], out_state.colorequal.bright[i]);
        }
      }
      if (mask) parse_json_mask(*mask, exif_orient, out_state.colorequal.mask, out_state.diagnostics, ptr + "/mask");
    } else if (op == "colorbalancergb") {
      ColorBalanceRGBParams cb;
      cb.enabled = enabled;
      cb.multi_priority = inst;
      cb.multi_name = mname;
      if (params && params->is_obj()) {
        cb.shadows_Y = params->get_f("shadows_Y", 0.0f);
        cb.shadows_C = params->get_f("shadows_C", 0.0f);
        cb.shadows_H = params->get_f("shadows_H", 0.0f);
        cb.midtones_Y = params->get_f("midtones_Y", 0.0f);
        cb.midtones_C = params->get_f("midtones_C", 0.0f);
        cb.midtones_H = params->get_f("midtones_H", 0.0f);
        cb.highlights_Y = params->get_f("highlights_Y", 0.0f);
        cb.highlights_C = params->get_f("highlights_C", 0.0f);
        cb.highlights_H = params->get_f("highlights_H", 0.0f);
        cb.global_Y = params->get_f("global_Y", 0.0f);
        cb.global_C = params->get_f("global_C", 0.0f);
        cb.global_H = params->get_f("global_H", 0.0f);
        cb.chroma_shadows = params->get_f("chroma_shadows", 0.0f);
        cb.chroma_midtones = params->get_f("chroma_midtones", 0.0f);
        cb.chroma_highlights = params->get_f("chroma_highlights", 0.0f);
        cb.chroma_global = params->get_f("chroma_global", 0.0f);
        cb.saturation_shadows = params->get_f("saturation_shadows", 0.0f);
        cb.saturation_midtones = params->get_f("saturation_midtones", 0.0f);
        cb.saturation_highlights = params->get_f("saturation_highlights", 0.0f);
        cb.saturation_global = params->get_f("saturation_global", 0.0f);
        cb.brilliance_shadows = params->get_f("brilliance_shadows", 0.0f);
        cb.brilliance_midtones = params->get_f("brilliance_midtones", 0.0f);
        cb.brilliance_highlights = params->get_f("brilliance_highlights", 0.0f);
        cb.brilliance_global = params->get_f("brilliance_global", 0.0f);
        cb.vibrance = params->get_f("vibrance", 0.0f);
        cb.contrast = params->get_f("contrast", 0.0f);
        cb.grey_fulcrum = params->get_f("grey_fulcrum", 0.1845f);
        cb.hue_angle = params->get_f("hue_angle", 0.0f);
      }
      if (mask) parse_json_mask(*mask, exif_orient, cb.mask, out_state.diagnostics, ptr + "/mask");
      bool replaced = false;
      for (auto& existing : out_state.colorbalancergb_instances) {
        if (existing.multi_priority == inst) { existing = cb; replaced = true; break; }
      }
      if (!replaced) out_state.colorbalancergb_instances.push_back(cb);
      if (inst == 0) out_state.colorbalancergb = cb;
    } else if (op == "filmicrgb") {
      out_state.filmicrgb.enabled = enabled;
      if (params && params->is_obj()) {
        out_state.filmicrgb.grey_source = params->get_f("grey_source", params->get_f("gray", out_state.filmicrgb.grey_source));
        out_state.filmicrgb.black_ev = params->get_f("black_ev", out_state.filmicrgb.black_ev);
        out_state.filmicrgb.white_ev = params->get_f("white_ev", out_state.filmicrgb.white_ev);
        out_state.filmicrgb.contrast = params->get_f("contrast", out_state.filmicrgb.contrast);
        out_state.filmicrgb.saturation = params->get_f("saturation", out_state.filmicrgb.saturation);
      }
    } else if (op == "sigmoid") {
      out_state.sigmoid.enabled = enabled;
      if (params && params->is_obj()) {
        out_state.sigmoid.middle_grey_contrast = params->get_f("middle_grey_contrast", 1.5f);
        out_state.sigmoid.contrast_skewness = params->get_f("contrast_skewness", 0.0f);
        out_state.sigmoid.display_white_target = params->get_f("display_white_target", 100.0f);
        out_state.sigmoid.display_black_target = params->get_f("display_black_target", 0.0152f);
        out_state.sigmoid.color_processing = params->get_i("color_processing", 0);
        out_state.sigmoid.hue_preservation = params->get_f("hue_preservation", 100.0f);
        out_state.sigmoid.purity = params->get_f("purity", 0.0f);
      }
    } else if (op == "agx") {
      out_state.agx.enabled = enabled;
      if (params && params->is_obj()) {
        out_state.agx.look_lift = params->get_f("look_lift", 0.0f);
        out_state.agx.look_slope = params->get_f("look_slope", 1.0f);
        out_state.agx.look_brightness = params->get_f("look_brightness", 1.0f);
        out_state.agx.look_saturation = params->get_f("look_saturation", 1.0f);
        out_state.agx.look_original_hue_mix_ratio = params->get_f("look_original_hue_mix_ratio", 0.6f);
        out_state.agx.range_black_relative_ev = params->get_f("range_black_relative_ev", -10.0f);
        out_state.agx.range_white_relative_ev = params->get_f("range_white_relative_ev", 6.5f);
        out_state.agx.curve_pivot_x = params->get_f("curve_pivot_x", 0.606060606061f);
        out_state.agx.curve_pivot_y_linear_output = params->get_f("curve_pivot_y_linear_output", 0.18f);
        out_state.agx.curve_contrast_around_pivot = params->get_f("curve_contrast_around_pivot", 3.0f);
        out_state.agx.curve_toe_power = params->get_f("curve_toe_power", 1.5f);
        out_state.agx.curve_shoulder_power = params->get_f("curve_shoulder_power", 3.3f);
        out_state.agx.curve_gamma = params->get_f("curve_gamma", 2.2f);
      }
    } else if (op == "rasterfile") {
      RasterFileInstance rf;
      rf.enabled = enabled;
      rf.multi_priority = inst;
      rf.multi_name = mname;
      if (params && params->is_obj()) {
        rf.mode = params->get_i("mode", 0);
        rf.path = params->get_s("path", "");
        rf.file = params->get_s("file", "");
      }
      out_state.rasterfiles.push_back(std::move(rf));
    } else if (op == "ai_raw_denoise") {
      out_state.ane.enabled = true;
      out_state.ane.raw_denoise.enabled = enabled;
      if (params && params->is_obj()) {
        out_state.ane.raw_denoise.strength = params->get_f("strength", 0.65f);
        out_state.ane.raw_denoise.blend = params->get_f("blend", 1.0f);
      }
    } else if (op == "ai_denoise") {
      out_state.ane.enabled = true;
      out_state.ane.rgb_denoise.enabled = enabled;
      if (params && params->is_obj()) {
        out_state.ane.rgb_denoise.strength = params->get_f("strength", 0.65f);
        out_state.ane.rgb_denoise.detail_recovery = params->get_f("detail_recovery", 0.35f);
        out_state.ane.rgb_denoise.chroma_strength = params->get_f("chroma_strength", 0.85f);
      }
    } else if (op == "ai_upscale") {
      out_state.ane.enabled = true;
      out_state.ane.upscale.enabled = enabled;
      if (params && params->is_obj()) {
        int32_t sc = params->get_i("scale", 2);
        out_state.ane.upscale.scale = (sc == 4) ? 4u : 2u;
        out_state.ane.upscale.sharpness = params->get_f("sharpness", 0.25f);
      }
    } else if (op == "ai_mask") {
      out_state.ane.enabled = true;
      out_state.ane.mask.enabled = enabled;
      if (params && params->is_obj()) {
        out_state.ane.mask.mode = params->get_s("mode", "subject");
        out_state.ane.mask.feather = params->get_f("feather", 0.02f);
        out_state.ane.mask.invert = params->get_b("invert", false);
        out_state.ane.mask.export_png_path = params->get_s("export_png", "");
        if (const auto* pts = params->get("points"); pts && pts->is_arr()) {
          for (const auto& pt : pts->arr) {
            if (!pt.is_obj()) continue;
            out_state.ane.mask.points.push_back({pt.get_f("x", 0.5f), pt.get_f("y", 0.5f), pt.get_i("label", 1)});
          }
        }
        if (const auto* bx = params->get("box"); bx && bx->is_arr() && bx->arr.size() >= 4) {
          out_state.ane.mask.has_box = true;
          for (int i = 0; i < 4; ++i) out_state.ane.mask.box[i] = float(bx->arr[i].num);
        }
      }
    } else if (op == "hotpixels") {
      out_state.hotpixels.enabled = enabled;
      if (params && params->is_obj()) {
        out_state.hotpixels.strength = params->get_f("strength", 0.25f);
        out_state.hotpixels.threshold = params->get_f("threshold", 0.05f);
      }
    } else if (op == "rawdenoise") {
      out_state.rawdenoise.enabled = enabled;
      if (params && params->is_obj()) out_state.rawdenoise.threshold = params->get_f("threshold", 0.01f);
    } else if (op == "cacorrect" || op == "cacorrectrgb") {
      out_state.cacorrectrgb.enabled = enabled;
      if (params && params->is_obj()) {
        out_state.cacorrectrgb.radius = params->get_f("radius", 8.0f);
        out_state.cacorrectrgb.strength = params->get_f("strength", 1.0f);
      }
    } else if (op == "ashift") {
      out_state.ashift.enabled = enabled;
      if (params && params->is_obj()) {
        out_state.ashift.rotation = params->get_f("rotation", 0.0f);
        out_state.ashift.lensshift_v = params->get_f("lensshift_v", 0.0f);
        out_state.ashift.lensshift_h = params->get_f("lensshift_h", 0.0f);
        out_state.ashift.shear = params->get_f("shear", 0.0f);
      }
    } else if (op == "lens") {
      out_state.lens.enabled = enabled;
      if (params && params->is_obj()) {
        out_state.lens.auto_lens = params->get_b("auto_lens", false);
        out_state.lens.k1 = params->get_f("k1", 0.0f);
        out_state.lens.k2 = params->get_f("k2", 0.0f);
        out_state.lens.tca_r = params->get_f("tca_r", 1.0f);
        out_state.lens.tca_b = params->get_f("tca_b", 1.0f);
        out_state.lens.vignette_corr = params->get_f("vignette_corr", 0.0f);
        out_state.lens.lens_sharpness = params->get_f("lens_sharpness", 0.0f);
      }
    } else if (op == "hazeremoval") {
      out_state.hazeremoval.enabled = enabled;
      if (params && params->is_obj()) {
        out_state.hazeremoval.strength = params->get_f("strength", 0.5f);
        out_state.hazeremoval.distance = params->get_f("distance", 0.2f);
      }
    } else if (op == "primaries") {
      out_state.primaries.enabled = enabled;
      if (params && params->is_obj()) {
        out_state.primaries.achromatic_tint_hue = params->get_f("achromatic_tint_hue", 0.0f);
        out_state.primaries.achromatic_tint_purity = params->get_f("achromatic_tint_purity", 0.0f);
        out_state.primaries.red_hue = params->get_f("red_hue", 0.0f);
        out_state.primaries.red_purity = params->get_f("red_purity", 0.0f);
        out_state.primaries.green_hue = params->get_f("green_hue", 0.0f);
        out_state.primaries.green_purity = params->get_f("green_purity", 0.0f);
        out_state.primaries.blue_hue = params->get_f("blue_hue", 0.0f);
        out_state.primaries.blue_purity = params->get_f("blue_purity", 0.0f);
      }
    } else if (op == "rgblevels") {
      out_state.rgblevels.enabled = enabled;
      if (params && params->is_obj()) {
        float bl = params->get_f("black", 0.0f), gr = params->get_f("gray", 0.5f), wh = params->get_f("white", 1.0f);
        for (int c = 0; c < 3; ++c) {
          out_state.rgblevels.levels[c][0] = bl;
          out_state.rgblevels.levels[c][1] = gr;
          out_state.rgblevels.levels[c][2] = wh;
        }
      }
    } else if (op == "colorharmonizer") {
      out_state.colorharmonizer.enabled = enabled;
      if (params && params->is_obj()) {
        out_state.colorharmonizer.anchor_hue = params->get_f("anchor_hue", 0.0f);
        out_state.colorharmonizer.pull_strength = params->get_f("pull_strength", 0.25f);
        out_state.colorharmonizer.neutral_protection = params->get_f("neutral_protection", 0.1f);
      }
    } else if (op == "contrastntexture") {
      out_state.contrastntexture.enabled = enabled;
      if (params && params->is_obj()) {
        out_state.contrastntexture.gain_coarse = params->get_f("gain_coarse", 1.0f);
        out_state.contrastntexture.gain_medium = params->get_f("gain_medium", 1.0f);
        out_state.contrastntexture.gain_fine = params->get_f("gain_fine", 1.0f);
      }
    } else if (op == "lut3d") {
      out_state.lut3d.enabled = enabled;
      if (params && params->is_obj()) {
        out_state.lut3d.filepath = params->get_s("filepath", "");
        out_state.lut3d.colorspace = params->get_i("colorspace", 0);
      }
      if (mask) parse_json_mask(*mask, exif_orient, out_state.lut3d.mask, out_state.diagnostics, ptr + "/mask");
    } else if (op == "negadoctor") {
      out_state.negadoctor.enabled = enabled;
      if (params && params->is_obj()) {
        out_state.negadoctor.dmax = params->get_f("dmax", 1.0f);
        out_state.negadoctor.black = params->get_f("black", -0.05f);
        out_state.negadoctor.gamma = params->get_f("gamma", 4.0f);
      }
    } else if (op == "spektrafilm") {
      out_state.spektrafilm.enabled = enabled;
      if (params && params->is_obj()) {
        out_state.spektrafilm.contrast = params->get_f("contrast", 1.15f);
        out_state.spektrafilm.saturation = params->get_f("saturation", 1.05f);
      }
    } else if (op == "monochrome") {
      out_state.monochrome.enabled = enabled;
      if (params && params->is_obj()) {
        out_state.monochrome.a = params->get_f("a", 0.0f);
        out_state.monochrome.b = params->get_f("b", 0.0f);
      }
    } else if (op == "colorcontrast") {
      out_state.colorcontrast.enabled = enabled;
      if (params && params->is_obj()) {
        out_state.colorcontrast.a_steepness = params->get_f("a_steepness", 1.0f);
        out_state.colorcontrast.b_steepness = params->get_f("b_steepness", 1.0f);
      }
    } else if (op == "splittoning") {
      out_state.splittoning.enabled = enabled;
      if (params && params->is_obj()) {
        out_state.splittoning.shadow_hue = params->get_f("shadow_hue", 0.0f);
        out_state.splittoning.shadow_saturation = params->get_f("shadow_saturation", 0.0f);
        out_state.splittoning.highlight_hue = params->get_f("highlight_hue", 0.2f);
        out_state.splittoning.highlight_saturation = params->get_f("highlight_saturation", 0.0f);
        out_state.splittoning.balance = params->get_f("balance", 0.5f);
      }
    } else if (op == "graduatednd") {
      out_state.graduatednd.enabled = enabled;
      if (params && params->is_obj()) {
        out_state.graduatednd.density = params->get_f("density", 1.0f);
        out_state.graduatednd.hardness = params->get_f("hardness", 0.0f);
        out_state.graduatednd.rotation = params->get_f("rotation", 0.0f);
        out_state.graduatednd.offset = params->get_f("offset", 50.0f);
      }
    } else if (op == "vignette") {
      out_state.vignette.enabled = enabled;
      if (params && params->is_obj()) {
        out_state.vignette.scale = params->get_f("scale", 80.0f);
        out_state.vignette.falloff_scale = params->get_f("falloff_scale", 50.0f);
        out_state.vignette.brightness = params->get_f("brightness", -1.0f);
        out_state.vignette.ratio = params->get_f("ratio", 1.0f);
      }
    } else if (op == "blurs") {
      out_state.blurs.enabled = enabled;
      if (params && params->is_obj()) {
        out_state.blurs.type = params->get_i("type", 2);
        out_state.blurs.radius = params->get_i("radius", 4);
        out_state.blurs.angle = params->get_f("angle", 0.0f);
      }
    } else if (op == "grain") {
      out_state.grain.enabled = enabled;
      if (params && params->is_obj()) {
        out_state.grain.scale = params->get_f("scale", 1600.0f);
        out_state.grain.strength = params->get_f("strength", 25.0f);
        out_state.grain.midtones_bias = params->get_f("midtones_bias", 1.0f);
      }
    } else if (op == "bilat") {
      out_state.bilat.enabled = enabled;
      if (params && params->is_obj()) out_state.bilat.detail = params->get_f("detail", 0.25f);
    } else if (op == "nlmeans") {
      out_state.nlmeans.enabled = enabled;
      if (params && params->is_obj()) out_state.nlmeans.strength = params->get_f("strength", 50.0f);
    } else if (op == "sharpen") {
      out_state.sharpen.enabled = enabled;
      if (params && params->is_obj()) {
        out_state.sharpen.radius = params->get_f("radius", 2.0f);
        out_state.sharpen.amount = params->get_f("amount", 0.5f);
        out_state.sharpen.threshold = params->get_f("threshold", 0.5f);
      }
    } else if (op == "highpass") {
      out_state.highpass.enabled = enabled;
      if (params && params->is_obj()) out_state.highpass.contrast = params->get_f("contrast", 50.0f);
    } else if (op == "lowpass") {
      out_state.lowpass.enabled = enabled;
      if (params && params->is_obj()) {
        out_state.lowpass.radius = params->get_f("radius", 10.0f);
        out_state.lowpass.contrast = params->get_f("contrast", 1.0f);
      }
    } else if (op == "soften") {
      out_state.soften.enabled = enabled;
      if (params && params->is_obj()) out_state.soften.amount = params->get_f("amount", 50.0f);
    } else if (op == "censorize") {
      out_state.censorize.enabled = enabled;
      if (params && params->is_obj()) out_state.censorize.pixelate = params->get_f("pixelate", 12.0f);
      if (mask) parse_json_mask(*mask, exif_orient, out_state.censorize.mask, out_state.diagnostics, ptr + "/mask");
    } else if (op == "borders") {
      out_state.borders.enabled = enabled;
      if (params && params->is_obj()) {
        out_state.borders.size = params->get_f("size", 0.05f);
        out_state.borders.color[0] = params->get_f("r", 1.0f);
        out_state.borders.color[1] = params->get_f("g", 1.0f);
        out_state.borders.color[2] = params->get_f("b", 1.0f);
      }
    } else if (op == "enlargecanvas") {
      out_state.enlargecanvas.enabled = enabled;
      if (params && params->is_obj()) {
        out_state.enlargecanvas.percent_left = params->get_f("percent_left", 0.0f);
        out_state.enlargecanvas.percent_right = params->get_f("percent_right", 0.0f);
        out_state.enlargecanvas.percent_top = params->get_f("percent_top", 0.0f);
        out_state.enlargecanvas.percent_bottom = params->get_f("percent_bottom", 0.0f);
      }
    } else if (op == "dither") {
      out_state.dither.enabled = enabled;
    } else if (enabled) {
      DiagnosticIssue d;
      d.severity = (opts.unsupported_policy == UnsupportedPolicy::Error) ? "error" : "warning";
      d.code = "UNSUPPORTED_OP";
      d.operation = op;
      d.instance = inst;
      d.json_pointer = ptr;
      d.message = "Unsupported operation '" + op + "' in edit spec JSON";
      out_state.diagnostics.push_back(std::move(d));
    }
  };

  if (const auto* ops = root.get("ops"); ops && ops->is_arr()) {
    for (size_t i = 0; i < ops->arr.size(); ++i) {
      if (ops->arr[i].is_obj()) {
        apply_op_obj(ops->arr[i], "/ops/" + std::to_string(i));
      }
    }
  }
  if (const auto* patches = root.get("patches"); patches && patches->is_arr()) {
    for (size_t i = 0; i < patches->arr.size(); ++i) {
      const auto& p = patches->arr[i];
      if (!p.is_obj()) continue;
      std::string action = p.get_s("action", "set");
      if (action == "set" || action == "add_instance" || action == "enable") {
        apply_op_obj(p, "/patches/" + std::to_string(i));
      } else if (action == "disable" || action == "remove") {
        const std::string op = p.get_s("op", "");
        const int32_t inst = p.get_i("instance", 0);
        if (op == "exposure") {
          out_state.exposure_instances.erase(
              std::remove_if(out_state.exposure_instances.begin(), out_state.exposure_instances.end(),
                             [inst](const ExposureParams& e) { return e.multi_priority == inst; }),
              out_state.exposure_instances.end());
        } else if (op == "colorbalancergb") {
          out_state.colorbalancergb_instances.erase(
              std::remove_if(out_state.colorbalancergb_instances.begin(), out_state.colorbalancergb_instances.end(),
                             [inst](const ColorBalanceRGBParams& e) { return e.multi_priority == inst; }),
              out_state.colorbalancergb_instances.end());
        } else if (op == "agx") out_state.agx.enabled = false;
        else if (op == "sigmoid") out_state.sigmoid.enabled = false;
        else if (op == "colorequal") out_state.colorequal.enabled = false;
        else if (op == "crop") out_state.crop.enabled = false;
      }
    }
  }

  for (const auto& d : out_state.diagnostics) {
    if (d.severity == "error") {
      err = "[" + d.code + "] " + d.message;
      return false;
    }
  }

  out_xmp_xml = emit_darktable_xmp(out_state, dt_target, raw_info_opt ? raw_info_opt->is_rgb_input : false);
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

std::string get_edit_json_schema() {
  return R"JSON({
  "$schema": "https://json-schema.org/draft/2020-12/schema",
  "title": "Blazingtable Declarative Edit Spec v0.4.0",
  "type": "object",
  "properties": {
    "base_xmp": { "type": "string", "description": "Optional darktable .xmp sidecar to inherit before applying ops/patches" },
    "write_xmp": { "type": "string", "description": "Optional path to emit compiled binary darktable .xmp sidecar" },
    "dt_target": { "type": "string", "enum": ["5.6", "5.7"], "default": "5.6" },
    "exif_orientation": { "type": "integer", "enum": [1, 3, 6, 8], "default": 1 },
    "ops": {
      "type": "array",
      "items": {
        "type": "object",
        "required": ["op"],
        "properties": {
          "op": { "type": "string", "enum": ["rawprepare","temperature","rasterfile","highlights","demosaic","flip","crop","exposure","toneequal","colorin","channelmixerrgb","denoiseprofile","diffuse","atrous","colorequal","colorbalancergb","filmicrgb","sigmoid","agx","colorout","gamma","ai_mask","ai_raw_denoise","ai_denoise","ai_upscale"] },
          "enabled": { "type": "boolean", "default": true },
          "instance": { "type": "integer", "default": 0 },
          "multi_name": { "type": "string" },
          "opaque": { "type": "boolean", "description": "Preserve raw params_blob verbatim on round-trip" },
          "params": {
            "type": "object",
            "description": "Exact darktable introspection field names. Units: exposure/black=EV, rotation_deg/hue/hue_shift=degrees, display_white_target/opacity=percent, cx/cy/cw/ch/rx/ry/feather=normalized_0_1"
          },
          "mask": {
            "type": "object",
            "properties": {
              "space": { "type": "string", "enum": ["upright", "sensor"], "default": "upright" },
              "opacity": { "type": "number", "minimum": 0, "maximum": 100, "default": 100 },
              "invert": { "type": "boolean", "default": false },
              "blend_mode": { "type": "string", "enum": ["normal", "multiply", "luminance", "chroma"], "default": "normal" },
              "shapes": { "type": "array" },
              "parametric": { "type": "object", "description": "Channels: Jz, Cz, hz, gray, red, green, blue with {min, low, high, max, boost}" },
              "raster": { "type": "object", "description": "{source, instance, id, invert}" }
            }
          }
        }
      }
    },
    "patches": { "type": "array" }
  }
}
)JSON";
}

}  // namespace bt
