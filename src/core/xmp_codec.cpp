#include "core/xmp_codec.h"
#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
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
  std::vector<uint8_t> b(72, 0);
  for (int i = 0; i < 9; ++i) write_at(b, size_t(i) * 4, p.ev[i]);
  write_at(b, 36, 5.0f);
  write_at(b, 40, p.smoothing);
  write_at(b, 44, p.feathering);
  write_at(b, 52, p.contrast_boost);
  write_at(b, 56, p.exposure_boost);
  write_at(b, 60, int32_t{4});
  write_at(b, 64, int32_t{5});
  write_at(b, 68, int32_t{1});
  return b;
}

// Blazingtable extension: darktable's `mask_points` blob cannot carry a brush/
// path radius, rotation or feather (its layout is just packed x,y pairs), so a
// graph -> .xmp -> graph round trip used to lose every authored shape parameter.
// We keep the standard blob untouched (stock darktable must still read the
// geometry) and add one namespaced attribute per shape that carries the exact
// values. Stock darktable ignores unknown `rdf:li` attributes.
//
// Format (deliberately tiny, no JSON parser needed on the read side):
//   v1,<kind>,<cx>,<cy>,<rx>,<ry>,<feather>,<opacity>,<state>,<invert>,x0,y0,x1,y1,...
static const char* shape_kind_name(MaskShapeKind k) {
  switch (k) {
    case MaskShapeKind::Circle: return "circle";
    case MaskShapeKind::Gradient: return "gradient";
    case MaskShapeKind::Path: return "path";
    case MaskShapeKind::Brush: return "brush";
    default: return "ellipse";
  }
}

static std::string shape_params_attr(const MaskShape& s) {
  std::ostringstream os;
  os << std::setprecision(9);  // 9 significant digits round-trip a float exactly
  // v2 adds the rotation that darktable's mask_points blob cannot carry for
  // brush/path shapes (gradient stores degrees, ellipse stores degrees, but the
  // polyline blob has no angle slot at all). Kept as an explicit version tag so
  // v1 sidecars written earlier on this dev branch still parse.
  os << "v2," << shape_kind_name(s.kind) << ',' << s.cx << ',' << s.cy << ',' << s.rx << ','
     << s.ry << ',' << s.feather << ',' << s.opacity << ',' << s.state << ',' << (s.invert ? 1 : 0)
     << ',' << xmp_rad_to_deg(s.rotation);
  for (size_t i = 0; i + 1 < s.points.size(); i += 2) {
    os << ',' << s.points[i] << ',' << s.points[i + 1];
  }
  return os.str();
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
      s.rotation = xmp_deg_to_rad(deg);
      // Defaults match what a legacy (stock darktable) sidecar reconstructs, but
      // an authored value is now preserved exactly: the .xmp writer stores the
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
    // The canonical dump publishes darktable's raw channel bitfield next to the
    // named channel objects. Honouring it keeps a condition-less parametric mask
    // (`blendif == 0`, where darktable's mask is fully open and only the blend
    // opacity gates the module) round-tripping byte-exactly instead of being
    // rewritten into an EMPTY_PARAMETRIC_MASK export failure.
    const JsonVal* raw_bf = param->get("blendif");
    const bool has_raw_bf = raw_bf && raw_bf->is_num();
    if (has_raw_bf) bp.blendif |= uint32_t(static_cast<uint32_t>(int64_t(raw_bf->num)));
    // Spatial refinement of the parametric mask (blendop v14 feathering_radius /
    // blur_radius). Accepted under both the darktable field names and the short
    // `feather` / `blur` spellings the mask JSON publishes.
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
    if (!has_raw_bf && (bp.blendif & 0x7FFFu) == 0) {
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

// -----------------------------------------------------------------------------
// IEEE-754 finiteness predicates.
//
// This translation unit is compiled with -ffast-math, which enables
// -ffinite-math-only: the compiler may then assume that no NaN/Inf can ever reach
// any operation and folds std::isfinite()/std::isnan() to constants. It is even
// aggressive enough to constant-fold a plain integer bit test, because the value it
// reads is assumed finite. Both effects silently disabled every non-finite guard in
// this codec: a `1e100` JSON literal became +Inf inside PipeState and was then
// printed verbatim as the non-JSON token `inf`, so `--dump-xmp-json` emitted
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
  os << ",\"space\":\"sensor\"";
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
      os << ",\"rotation_deg\":";
      emit_json_number(os, xmp_rad_to_deg(s.rotation), "mask.shape.rotation_deg");
      os << ",\"feather\":";
      emit_json_number(os, s.feather, "mask.shape.feather");
      os << ",\"opacity\":";
      emit_json_number(os, (s.opacity > 0.0f) ? s.opacity : 1.0f, "mask.shape.opacity");
      os << ",\"invert\":" << (s.invert ? "true" : "false")
         << ",\"op\":\"" << mask_shape_op_name(s.state) << "\"";
      if (s.points.size() >= 4) {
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
    os << ",\"ai\":{\"mode\":\"" << json_escape(m.ai.mode) << "\",\"feather\":";
    emit_json_number(os, m.ai.feather, "mask.ai.feather");
    os << ",\"invert\":" << (m.ai.invert ? "true" : "false") << "}";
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

enum class ParamKind { Float, Int, UInt, Bool, String };

struct ParamSpec {
  const char* key;
  ParamKind kind;
  int count;
  double def;
  void* (*at)(PipeState&);
  std::vector<int> values = {};
  const char* alias = nullptr;
  // xmp_only: the field exists in darktable's binary struct -- so --edit-json,
  // the Studio Graph and the .xmp round-trip must carry it field-for-field --
  // but no Metal uniform consumes it yet. It is therefore NOT part of the
  // published rendered contract (--print-schema / --describe / --dump-xmp-json):
  // advertising a parameter that cannot change a pixel would be a lie, and the
  // contract gate (bench/edit_contract.py) rejects exactly that.
  bool xmp_only = false;
};

struct OpSpec {
  const char* op;
  bool* (*enabled)(PipeState&);
  ModuleMask* (*mask)(PipeState&);
  std::vector<ParamSpec> params;
};

#define BT_AT(expr) [](PipeState& s) -> void* { return &(s.expr); }
#define BT_EN(expr) [](PipeState& s) -> bool* { return &(s.expr); }
#define BT_MASK(expr) [](PipeState& s) -> ModuleMask* { return &(s.expr); }
#define BT_F(op, field, def) ParamSpec{#field, ParamKind::Float, 1, def, BT_AT(op.field)}
#define BT_I(op, field, def, ...) ParamSpec{#field, ParamKind::Int, 1, def, BT_AT(op.field), {__VA_ARGS__}}
// XMP-struct-only fields (see ParamSpec::xmp_only): accepted, preserved and
// re-packaged, but never published in the rendered contract.
#define BT_X_F(op, field, def) ParamSpec{#field, ParamKind::Float, 1, def, BT_AT(op.field), {}, nullptr, true}
#define BT_X_I(op, field, def) ParamSpec{#field, ParamKind::Int, 1, def, BT_AT(op.field), {}, nullptr, true}
#define BT_X_B(op, field, def) ParamSpec{#field, ParamKind::Bool, 1, def, BT_AT(op.field), {}, nullptr, true}

static const std::vector<OpSpec>& op_specs() {
  static const std::vector<OpSpec> specs = {
      {"toneequal", BT_EN(toneequal.enabled), BT_MASK(toneequal.mask),
       // feathering/contrast_boost live in the toneequal v2 blob (offsets 44 and
       // 52) next to the guided-filter working range. They must stay carried so
       // an imported .xmp re-exports its 72-byte blob field-for-field, but the
       // Metal tone-equalizer consumes neither of them, so they are xmp_only and
       // never published as a rendered contract key.
       {ParamSpec{"ev", ParamKind::Float, 9, 0.0, BT_AT(toneequal.ev)},
        BT_F(toneequal, smoothing, 1.41421356), BT_F(toneequal, exposure_boost, 0.0),
        BT_X_F(toneequal, feathering, 1.0), BT_X_F(toneequal, contrast_boost, 0.0)}},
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
      {"bilat", BT_EN(bilat.enabled), BT_MASK(bilat.mask), {BT_F(bilat, detail, 0.25)}},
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
       // Field-for-field the darktable 5.7 agx blob layout (see pack_agx). The
       // fields the Metal agx kernel consumes (look, relative-EV range, curve,
       // inset primaries, primaries kill switch) are the published rendered
       // contract; the remaining struct fields (hue-mix ratio, dynamic-range
       // scaling, linear pivot ratios, auto gamma, base primaries,
       // rotations / outsets / unrotations, hdr purity) are carried xmp_only so
       // an imported .xmp keeps its look and its primaries verbatim without
       // promising a pixel change the shader does not implement yet.
       {BT_F(agx, look_lift, 0.0), BT_F(agx, look_slope, 1.0), BT_F(agx, look_brightness, 1.0),
        BT_F(agx, look_saturation, 1.0), BT_X_F(agx, look_original_hue_mix_ratio, 0.6),
        BT_F(agx, range_black_relative_ev, -10.0),
        BT_F(agx, range_white_relative_ev, 6.5), BT_X_F(agx, dynamic_range_scaling, 0.1),
        BT_F(agx, curve_pivot_x, 0.606060606061),
        BT_F(agx, curve_pivot_y_linear_output, 0.18), BT_F(agx, curve_contrast_around_pivot, 3.0),
        BT_X_F(agx, curve_linear_ratio_below_pivot, 0.0),
        BT_X_F(agx, curve_linear_ratio_above_pivot, 0.0),
        BT_F(agx, curve_toe_power, 1.5), BT_F(agx, curve_shoulder_power, 3.3), BT_F(agx, curve_gamma, 2.2),
        BT_X_B(agx, auto_gamma, 0.0),
        BT_F(agx, curve_target_display_black_ratio, 0.0), BT_F(agx, curve_target_display_white_ratio, 1.0),
        BT_X_I(agx, base_primaries, 1),
        ParamSpec{"disable_primaries_adjustments", ParamKind::Bool, 1, 0.0, BT_AT(agx.disable_primaries_adjustments)},
        BT_F(agx, red_inset, 0.0), BT_X_F(agx, red_rotation, 0.0),
        BT_F(agx, green_inset, 0.0), BT_X_F(agx, green_rotation, 0.0),
        BT_F(agx, blue_inset, 0.0), BT_X_F(agx, blue_rotation, 0.0),
        BT_X_F(agx, master_outset_ratio, 1.0), BT_X_F(agx, master_unrotation_ratio, 1.0),
        BT_X_F(agx, red_outset, 0.0), BT_X_F(agx, red_unrotation, 0.0),
        BT_X_F(agx, green_outset, 0.0), BT_X_F(agx, green_unrotation, 0.0),
        BT_X_F(agx, blue_outset, 0.0), BT_X_F(agx, blue_unrotation, 0.0),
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
  };
  return specs;
}

#undef BT_AT
#undef BT_EN
#undef BT_MASK
#undef BT_F
#undef BT_I

static const OpSpec* find_op_spec(const std::string& op) {
  const std::string name = (op == "cacorrect") ? "cacorrectrgb" : op;
  for (const auto& s : op_specs()) if (name == s.op) return &s;
  return nullptr;
}

static const char* const kColorEqualNames[8] = {"red", "orange", "yellow", "green", "cyan", "blue", "lavender", "magenta"};

struct CustomKey {
  std::string key;
  const char* type;
  int count = 1;
  std::string alias = {};
  bool optional = false;
  const char* effect = "pixels";
};

static const std::map<std::string, std::vector<CustomKey>>& custom_op_keys() {
  static const std::map<std::string, std::vector<CustomKey>> keys = [] {
    auto nums = [](std::initializer_list<const char*> names) {
      std::vector<CustomKey> v;
      for (const char* n : names) v.push_back({n, "number"});
      return v;
    };
    std::map<std::string, std::vector<CustomKey>> k = {
        {"exposure", {{"exposure", "number"}, {"ev", "number", 1, "exposure"}, {"black", "number"}}},
        {"temperature", nums({"red", "green", "blue"})},
        {"flip", {{"orientation", "integer"}}},
        {"crop", nums({"cx", "cy", "cw", "ch"})},
        {"rgblevels", nums({"black", "gray", "white"})},
        {"rasterfile", {{"mode", "integer"}, {"path", "string"}, {"file", "string"}}},
        {"ai_mask", {{"mode", "string"}, {"feather", "number"}, {"invert", "boolean"}, {"export_png", "string", 1, "", true, "writes_file"},
                     {"points", "points", 1, "", true}, {"box", "number", 4, "", true}}},
        {"colorbalancergb",
         nums({"shadows_Y", "shadows_C", "shadows_H", "midtones_Y", "midtones_C", "midtones_H", "highlights_Y",
               "highlights_C", "highlights_H", "global_Y", "global_C", "global_H", "shadows_weight",
               "highlights_weight", "chroma_shadows", "chroma_midtones", "chroma_highlights", "chroma_global",
               "saturation_shadows", "saturation_midtones", "saturation_highlights", "saturation_global",
               "brilliance_shadows", "brilliance_midtones", "brilliance_highlights", "brilliance_global",
               "mask_grey_fulcrum", "vibrance", "contrast", "grey_fulcrum"})},
        {"colorequal", {{"hue_shift", "number"}, {"smoothing_hue", "number"}, {"threshold", "number"},
                        {"sat", "number", 8}, {"hue", "number", 8}, {"bright", "number", 8}}},
    };
    for (int i = 0; i < 8; ++i)
      for (const char* p : {"sat", "hue", "bright"})
        k["colorequal"].push_back({std::string(p) + "_" + kColorEqualNames[i], "number", 1,
                                   std::string(p) + "[" + std::to_string(i) + "]"});
    return k;
  }();
  return keys;
}

static bool op_accepts_key(const std::string& op, const std::string& key) {
  if (const auto* spec = find_op_spec(op)) {
    for (const auto& p : spec->params)
      if (key == p.key || (p.alias && key == p.alias)) return true;
    return false;
  }
  const auto& custom = custom_op_keys();
  if (auto it = custom.find(op); it != custom.end())
    return std::any_of(it->second.begin(), it->second.end(), [&](const CustomKey& c) { return c.key == key; });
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

static bool json_matches_kind(const JsonVal& v, ParamKind kind) {
  switch (kind) {
    case ParamKind::Bool: return v.is_bool() || v.is_num();
    case ParamKind::String: return v.is_str();
    case ParamKind::Int:
    case ParamKind::UInt: return v.is_num() && v.num == std::floor(v.num);
    case ParamKind::Float: return v.is_num();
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
    case ParamKind::String: return false;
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
    case ParamKind::String: break;
  }
}

static void apply_op_spec(const OpSpec& spec, PipeState& st, const JsonVal* params, int32_t inst,
                          const std::string& ptr) {
  if (!params || !params->is_obj()) return;
  for (const auto& p : spec.params) {
    void* dst = p.at(st);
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
// `include_xmp_only` is false for every published surface (canonical dump, MCP,
// --print-schema); the Studio import path sets it so the xmp_only struct fields
// reach the GradeGraph and can be re-packaged byte-for-byte.
static void emit_spec_params(std::ostringstream& os, const OpSpec& spec, PipeState& st,
                             bool include_xmp_only = false) {
  os << "\"params\":{";
  bool first = true;
  for (const auto& p : spec.params) {
    if (p.xmp_only && !include_xmp_only) continue;
    os << (first ? "" : ",") << "\"" << p.key << "\":";
    first = false;
    const void* src = p.at(st);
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
                              bool include_xmp_only = false) {
  os << "    {\"op\":\"" << spec.op << "\",\"enabled\":true,";
  emit_spec_params(os, spec, st, include_xmp_only);
  emit_mask_for(os, spec, st);
  os << "}";
}

}  // namespace

// ---------------------------------------------------------------------------
// Public engine op/param catalog — one table for --print-schema,
// compile_edit_json, Studio Kernel, MCP and the desktop GUI.
// ---------------------------------------------------------------------------
namespace {

// Operations PipeState can instantiate more than once (dedicated instance
// vectors in the pipeline state). One authority for Studio + .xmp boundary.
bool multi_instance_op(const std::string& op) {
  return op == "exposure" || op == "colorbalancergb" || op == "rasterfile" || op == "toneequal";
}

const char* engine_param_type(ParamKind k) {
  switch (k) {
    case ParamKind::Float: return "number";
    case ParamKind::Bool: return "boolean";
    case ParamKind::String: return "string";
    case ParamKind::Int:
    case ParamKind::UInt: return "integer";
  }
  return "number";
}

}  // namespace

const std::vector<EngineOpMeta>& engine_op_catalog() {
  static const std::vector<EngineOpMeta> catalog = [] {
    std::vector<EngineOpMeta> out;
    out.reserve(op_specs().size() + custom_op_keys().size());
    for (const auto& spec : op_specs()) {
      EngineOpMeta m;
      m.op = spec.op;
      m.mask = spec.mask != nullptr;
      m.multi_instance = multi_instance_op(m.op);
      for (const auto& p : spec.params) {
        EngineParamMeta pm;
        pm.key = p.key;
        pm.type = engine_param_type(p.kind);
        pm.count = p.count;
        for (int v : p.values) pm.values.push_back(v);
        pm.xmp_only = p.xmp_only;
        // A ParamSpec alias ("gray" -> grey_source) is published as its own
        // entry pointing at the canonical key, never as an alias_of on the
        // canonical parameter itself: reverting that direction made
        // `--print-schema` advertise `grey_source` as an alias of `gray`, so
        // the contract, the canonical dump and the public reference disagreed.
        const char* alias = p.alias;
        const EngineParamMeta canonical = pm;
        m.params.push_back(std::move(pm));
        if (alias != nullptr) {
          EngineParamMeta am = canonical;
          am.key = alias;
          am.alias_of = canonical.key;
          m.params.push_back(std::move(am));
        }
      }
      out.push_back(std::move(m));
    }
    for (const auto& [op, keys] : custom_op_keys()) {
      EngineOpMeta m;
      m.op = op;
      m.mask = (op == "exposure" || op == "colorbalancergb" || op == "colorequal");
      m.multi_instance = multi_instance_op(op);
      if (op == "temperature") m.normalized = "red and blue are stored as ratios to green";
      for (const auto& k : keys) {
        EngineParamMeta pm;
        pm.key = k.key;
        pm.type = k.type;
        pm.count = k.count;
        if (!k.alias.empty()) pm.alias_of = k.alias;
        pm.optional = k.optional;
        pm.effect = k.effect;
        m.params.push_back(std::move(pm));
      }
      out.push_back(std::move(m));
    }
    return out;
  }();
  return catalog;
}

const EngineOpMeta* find_engine_op(const std::string& op) {
  // 'cacorrect' is darktable's pre-5.6 name of the same module.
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
    // then its aliases with `alias_of` pointing back at it. xmp_only struct
    // fields are deliberately omitted — see ParamSpec::xmp_only.
    bool first_param = true;
    for (const auto& p : m.params) {
      if (p.xmp_only) continue;
      os << (first_param ? "" : ",") << "\"" << p.key << "\":{\"type\":\"" << p.type << "\"";
      first_param = false;
      if (p.count > 1) os << ",\"count\":" << p.count;
      if (!p.values.empty()) {
        os << ",\"enum\":[";
        for (size_t k = 0; k < p.values.size(); ++k) os << (k ? "," : "") << p.values[k];
        os << "]";
      }
      if (!p.alias_of.empty()) os << ",\"alias_of\":\"" << json_escape(p.alias_of) << "\"";
      if (p.optional) os << ",\"optional\":true";
      if (p.effect != "pixels") os << ",\"effect\":\"" << json_escape(p.effect) << "\"";
      os << "}";
    }
    os << "}}";
  }
  os << "\n    }";
  return os.str();
}

std::string engine_mask_schema_json() {
  std::ostringstream os;
  os << "{\"space\":[\"upright\",\"sensor\"],\"default_space\":\"upright\""
     << ",\"shapes\":[\"ellipse\",\"circle\",\"gradient\",\"brush\",\"path\"]"
     << ",\"shape_ops\":[\"union\",\"intersect\",\"diff\"],"
     << "\"shape_fields\":[\"type\",\"cx\",\"cy\",\"rx\",\"ry\",\"rotation_deg\",\"feather\","
     << "\"opacity\",\"invert\",\"op\",\"points\"],"
     << "\"parametric_channels\":[\"Jz\",\"Cz\",\"hz\",\"gray\",\"red\",\"green\",\"blue\"],"
     << "\"parametric_fields\":[\"min\",\"low\",\"high\",\"max\",\"boost\",\"feather\",\"blur\"],"
     << "\"raster\":{\"fields\":[\"source\",\"instance\",\"id\",\"invert\"],"
     << "\"sources\":[\"rasterfile\"]},"
     << "\"ai\":{\"modes\":[\"subject\",\"point\",\"box\"],"
     << "\"fields\":[\"mode\",\"feather\",\"invert\",\"points\",\"box\"]},"
     << "\"blend_modes\":[\"normal\",\"multiply\",\"luminance\",\"chroma\"],"
     << "\"combine\":[\"exclusive\",\"inclusive\"]}";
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

float xmp_deg_to_rad(float deg) {
  // -ffast-math may reassociate `deg * pi / 180`; the volatile hops force the
  // double-precision evaluation order so every caller rounds identically.
  volatile float d = deg;
  volatile double r = static_cast<double>(d) * 3.14159265358979323846 / 180.0;
  return static_cast<float>(r);
}

float xmp_rad_to_deg(float rad) {
  volatile float r = rad;
  volatile double d = static_cast<double>(r) * 180.0 / 3.14159265358979323846;
  return static_cast<float>(d);
}

std::string emit_darktable_xmp(const PipeState& state,
                               const std::string& dt_target,
                               bool is_rgb_input,
                               std::map<std::string, std::string>* emitted_params) {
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
          float deg = xmp_rad_to_deg(s.rotation);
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
          float deg = xmp_rad_to_deg(s.rotation);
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
                  << "      darktable:mask_src=\"0000000000000000\"\n"
                  << "      blazingtable:shape_params=\"" << xml_escape(shape_params_attr(s)) << "\"/>\n";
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

  // Rows preserved verbatim own their operation slot: emitting the declarative
  // pack as well would produce a second history row with a *truncated* parameter
  // block, and darktable replays the last row for a given (op, multi_priority).
  std::set<std::string> verbatim_keys;
  for (const auto& oe : state.opaque_entries) {
    verbatim_keys.insert(oe.operation + "#" + std::to_string(oe.multi_priority));
  }

  auto emit_hist = [&](const std::string& op, bool enabled, int32_t modver,
                       const std::string& params_blob, int32_t prio,
                       const std::string& mname, const std::string& blend_blob,
                       bool from_verbatim = false) {
    if (!from_verbatim && verbatim_keys.count(op + "#" + std::to_string(prio)) != 0) return;
    hist_xml << "     <rdf:li\n"
             << "      darktable:num=\"" << next_hist_num++ << "\"\n"
             << "      darktable:operation=\"" << xml_escape(op) << "\"\n"
             << "      darktable:enabled=\"" << (enabled ? 1 : 0) << "\"\n"
             << "      darktable:modversion=\"" << modver << "\"\n"
             << "      darktable:params=\"" << xml_escape(params_blob) << "\"\n"
             << "      darktable:multi_name=\"" << xml_escape(mname) << "\"\n"
             << "      darktable:multi_priority=\"" << prio << "\"\n";
    if (emitted_params != nullptr && enabled) {
      (*emitted_params)[op + "#" + std::to_string(prio)] = params_blob;
    }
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
  // Tone Equalizer (multi-instance in darktable: each instance owns its own
  // 9-band curve AND its own mask, so collapsing them would silently change the
  // render -- see the `toneequal` instance audit)
  if (!state.toneequal_instances.empty()) {
    for (const auto& te : state.toneequal_instances) {
      emit_hist("toneequal", te.enabled, 2, encode_dt_blob_gz(pack_toneequal_v2(te)),
                te.multi_priority, te.multi_name, emit_mask_and_blend(te.mask));
    }
  } else if (state.toneequal.enabled) {
    emit_hist("toneequal", true, 2, encode_dt_blob_gz(pack_toneequal_v2(state.toneequal)),
              state.toneequal.multi_priority, state.toneequal.multi_name,
              emit_mask_and_blend(state.toneequal.mask));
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
    auto b = blob(28);
    const int32_t auto_lens = state.lens.auto_lens ? 1 : 0;
    write_at(b, 0, state.lens.k1); write_at(b, 4, state.lens.k2); write_at(b, 8, state.lens.tca_r);
    write_at(b, 12, state.lens.tca_b); write_at(b, 16, state.lens.vignette_corr); write_at(b, 20, state.lens.lens_sharpness);
    write_at(b, 24, auto_lens);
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
    auto b = blob(60);
    write_at(b, 0, state.diffuse.iterations); write_at(b, 4, state.diffuse.sharpness); write_at(b, 8, state.diffuse.radius);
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
    auto b = blob(44);
    const int32_t autoratio = 0, dithering = 0, unbound = 1;
    const float shape = 1.0f;
    write_at(b, 0, state.vignette.scale); write_at(b, 4, state.vignette.falloff_scale);
    write_at(b, 8, state.vignette.brightness); write_at(b, 12, state.vignette.saturation);
    write_at(b, 16, state.vignette.cx); write_at(b, 20, state.vignette.cy);
    write_at(b, 24, autoratio); write_at(b, 28, state.vignette.ratio); write_at(b, 32, shape);
    write_at(b, 36, dithering); write_at(b, 40, unbound);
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
              oe.multi_priority, oe.multi_name, oe.blendop_params_blob, true);
  }

  // Check if multi-instance requires custom iop_order_version="0" + complete v50/v50_jpg iop_order_list
  bool has_multi = (state.exposure_instances.size() > 1 ||
                    state.colorbalancergb_instances.size() > 1 ||
                    state.toneequal_instances.size() > 1 ||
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
      } else if (op == "toneequal" && !state.toneequal_instances.empty()) {
        for (const auto& te : state.toneequal_instances) {
          push_o("toneequal," + std::to_string(te.multi_priority));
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
  doc << std::setprecision(std::numeric_limits<float>::max_digits10);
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
        << "\n    blazingtable:ai_denoise_detail=\"" << state.ane.rgb_denoise.detail_recovery << "\""
        << "\n    blazingtable:ai_denoise_chroma=\"" << state.ane.rgb_denoise.chroma_strength << "\"";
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

// -----------------------------------------------------------------------------
// Byte-fidelity gate: never rewrite a module you cannot reproduce.
//
// The declarative op contract packs a module's parameter block itself, and a few
// blocks are not fully covered yet (the complete `denoiseprofile`, `ashift` and
// `diffuse` structs, for instance). Importing such a row as declarative params and
// re-emitting it produces a *shorter* block, which is the worst possible outcome:
// the graph claims the edit is losslessly preserved while darktable would then
// apply a truncated module. A truncated module is strictly worse than an opaque
// one, because an opaque row keeps darktable's own bytes and the engine still
// applies it natively (see replay_opaque_entries).
//
// So every enabled row whose re-packed blob does not match the bytes darktable
// actually wrote is demoted to a verbatim opaque entry. The check is a measurement,
// not a hand-maintained list: it compares against what the encoder really emits.
//
// Two deliberate exceptions:
//  * a row with a drawn mask keeps its declarative form (masks_history entries
//    would otherwise be lost) and reports XMP_PARTIAL_MODULE instead;
//  * the multi-instance custom ops (exposure / toneequal / colorbalancergb /
//    colorequal) stay declarative because a verbatim row cannot be merged with
//    their declarative siblings.
static void demote_unreproducible_rows(PipeState& st) {
  if (st.history_rows.empty()) return;

  std::map<std::string, std::string> emitted;
  emit_darktable_xmp(st, "5.6", false, &emitted);

  std::map<std::string, const OpaqueHistoryEntry*> source;
  for (const auto& hr : st.history_rows) {
    if (!hr.enabled) continue;
    source[hr.operation + "#" + std::to_string(hr.multi_priority)] = &hr;
  }
  std::set<std::string> already_opaque;
  for (const auto& oe : st.opaque_entries) {
    already_opaque.insert(oe.operation + "#" + std::to_string(oe.multi_priority));
  }
  static const std::set<std::string> kMultiInstance = {"exposure", "toneequal", "colorbalancergb",
                                                       "colorequal", "filmicrgb", "sigmoid"};

  for (const auto& [key, row] : source) {
    if (already_opaque.count(key) != 0) continue;
    const auto eit = emitted.find(key);
    if (eit != emitted.end() && eit->second == row->params_blob) continue;

    DiagnosticIssue d;
    d.severity = "warning";
    d.operation = row->operation;
    d.instance = row->multi_priority;
    d.multi_name = row->multi_name;
    d.modversion = row->modversion;
    d.json_pointer = "/ops";

    // Drawn mask: masks_history is only produced on the declarative path.
    const ModuleMask* mask = nullptr;
    if (const OpSpec* spec = find_op_spec(row->operation)) mask = spec->mask ? spec->mask(st) : nullptr;
    if (mask != nullptr && (mask->blend.mask_mode & 2u) != 0) {
      d.code = "XMP_PARTIAL_MODULE";
      d.message = "operation '" + row->operation +
                  "' has a drawn mask, so it stays declarative; the encoder does not "
                  "reproduce its full parameter block yet";
      st.diagnostics.push_back(std::move(d));
      continue;
    }
    if (kMultiInstance.count(row->operation) != 0) {
      d.code = "XMP_PARTIAL_MODULE";
      d.message = "operation '" + row->operation +
                  "' is multi-instance, so it stays declarative; the encoder does not "
                  "reproduce its full parameter block yet";
      st.diagnostics.push_back(std::move(d));
      continue;
    }

    d.code = "XMP_VERBATIM_PASSTHROUGH";
    d.message = "operation '" + row->operation + "' is preserved verbatim: the encoder "
                "cannot reproduce its " + std::to_string(row->params_blob.size()) +
                "-byte parameter block yet, so darktable's own blob is kept untouched "
                "(the engine still applies the module on render)";
    st.diagnostics.push_back(std::move(d));

    // Drop the declarative representation so the serializer emits only the
    // verbatim row, and record the row for the .xmp re-emit.
    if (const OpSpec* spec = find_op_spec(row->operation)) {
      *spec->enabled(st) = false;
    } else if (row->operation == "temperature") {
      st.temperature.enabled = false;
    } else if (row->operation == "flip") {
      st.flip.enabled = false;
    } else if (row->operation == "crop") {
      st.crop.enabled = false;
    } else {
      // No declarative slot at all: nothing to disable.
    }
    OpaqueHistoryEntry oe = *row;
    oe.num = row->num;
    st.opaque_entries.push_back(std::move(oe));
  }
}

std::string serialize_pipestate_to_json(const PipeState& in_state,
                                        const std::string& source_xmp,
                                        bool include_xmp_only) {
  PipeState st = in_state;
  g_emit_nonfinite_seen = false;
  g_emit_nonfinite_detail.clear();
  demote_unreproducible_rows(st);

  std::ostringstream os;
  os << std::setprecision(std::numeric_limits<float>::max_digits10);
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
  auto emit_spec = [&](const char* op) {
    const OpSpec* spec = find_op_spec(op);
    if (!spec || !*spec->enabled(st)) return;
    sep();
    emit_op_spec_json(os, *spec, st, include_xmp_only);
  };
  // Shared mask tail so the hand-written emit paths below use the exact same
  // contract as emit_op_spec_json().
  auto emit_mask_tail = [&](const ModuleMask& m) {
    if (!mask_is_meaningful(m)) return;
    os << ",\"mask\":";
    emit_mask_json(os, m);
  };
  // toneequal is multi-instance in darktable (each instance carries its own
  // curve + mask), so it gets the same explicit instance emit as exposure and
  // colorbalancergb instead of collapsing onto the single-instance slot.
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
    emit_spec_params(os, *spec, one, include_xmp_only);
    emit_mask_tail(te.mask);
    os << "}";
  };
  auto emit_cb = [&](const ColorBalanceRGBParams& cb, bool with_instance) {
    sep();
    os << "    {\"op\":\"colorbalancergb\",\"enabled\":" << (cb.enabled ? "true" : "false");
    if (with_instance)
      os << ",\"instance\":" << cb.multi_priority << ",\"multi_name\":\"" << json_escape(cb.multi_name) << "\"";
    os << ",\"params\":{\"shadows_Y\":";
    emit_json_number(os, cb.shadows_Y, "shadows_Y");
    os << ",\"shadows_C\":";
    emit_json_number(os, cb.shadows_C, "shadows_C");
    os << ",\"shadows_H\":";
    emit_json_number(os, cb.shadows_H, "shadows_H");
    os << ",\"midtones_Y\":";
    emit_json_number(os, cb.midtones_Y, "midtones_Y");
    os << ",\"midtones_C\":";
    emit_json_number(os, cb.midtones_C, "midtones_C");
    os << ",\"midtones_H\":";
    emit_json_number(os, cb.midtones_H, "midtones_H");
    os << ",\"highlights_Y\":";
    emit_json_number(os, cb.highlights_Y, "highlights_Y");
    os << ",\"highlights_C\":";
    emit_json_number(os, cb.highlights_C, "highlights_C");
    os << ",\"highlights_H\":";
    emit_json_number(os, cb.highlights_H, "highlights_H");
    os << ",\"global_Y\":";
    emit_json_number(os, cb.global_Y, "global_Y");
    os << ",\"global_C\":";
    emit_json_number(os, cb.global_C, "global_C");
    os << ",\"global_H\":";
    emit_json_number(os, cb.global_H, "global_H");
    os << ",\"shadows_weight\":";
    emit_json_number(os, cb.shadows_weight, "shadows_weight");
    os << ",\"highlights_weight\":";
    emit_json_number(os, cb.highlights_weight, "highlights_weight");
    os << ",\"chroma_shadows\":";
    emit_json_number(os, cb.chroma_shadows, "chroma_shadows");
    os << ",\"chroma_midtones\":";
    emit_json_number(os, cb.chroma_midtones, "chroma_midtones");
    os << ",\"chroma_highlights\":";
    emit_json_number(os, cb.chroma_highlights, "chroma_highlights");
    os << ",\"chroma_global\":";
    emit_json_number(os, cb.chroma_global, "chroma_global");
    os << ",\"saturation_shadows\":";
    emit_json_number(os, cb.saturation_shadows, "saturation_shadows");
    os << ",\"saturation_midtones\":";
    emit_json_number(os, cb.saturation_midtones, "saturation_midtones");
    os << ",\"saturation_highlights\":";
    emit_json_number(os, cb.saturation_highlights, "saturation_highlights");
    os << ",\"saturation_global\":";
    emit_json_number(os, cb.saturation_global, "saturation_global");
    os << ",\"brilliance_shadows\":";
    emit_json_number(os, cb.brilliance_shadows, "brilliance_shadows");
    os << ",\"brilliance_midtones\":";
    emit_json_number(os, cb.brilliance_midtones, "brilliance_midtones");
    os << ",\"brilliance_highlights\":";
    emit_json_number(os, cb.brilliance_highlights, "brilliance_highlights");
    os << ",\"brilliance_global\":";
    emit_json_number(os, cb.brilliance_global, "brilliance_global");
    os << ",\"mask_grey_fulcrum\":";
    emit_json_number(os, cb.mask_grey_fulcrum, "mask_grey_fulcrum");
    os << ",\"vibrance\":";
    emit_json_number(os, cb.vibrance, "vibrance");
    os << ",\"contrast\":";
    emit_json_number(os, cb.contrast, "contrast");
    os << ",\"grey_fulcrum\":";
    emit_json_number(os, cb.grey_fulcrum, "grey_fulcrum");
    os << "}";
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
  if (st.crop.enabled) {
    sep();
    os << "    {\"op\":\"crop\",\"enabled\":true,\"params\":{\"cx\":";
    emit_json_number(os, st.crop.cx, "crop.cx");
    os << ",\"cy\":";
    emit_json_number(os, st.crop.cy, "crop.cy");
    os << ",\"cw\":";
    emit_json_number(os, st.crop.cw, "crop.cw");
    os << ",\"ch\":";
    emit_json_number(os, st.crop.ch, "crop.ch");
    os << "}}";
  }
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
                         "vignette", "grain", "sigmoid", "agx", "filmicrgb", "ai_raw_denoise", "ai_denoise"})
    emit_spec(op);
  if (st.ane.mask.enabled) {
    sep();
    os << "    {\"op\":\"ai_mask\",\"enabled\":true,\"params\":{\"mode\":\""
       << json_escape(st.ane.mask.mode) << "\",\"invert\":"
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
  emit_spec("ai_upscale");
  for (const auto& oe : st.opaque_entries) {
    sep();
    os << "    {\"op\":\"" << json_escape(oe.operation) << "\",\"enabled\":" << (oe.enabled ? "true" : "false")
       << ",\"instance\":" << oe.multi_priority
       << ",\"multi_name\":\"" << json_escape(oe.multi_name) << "\""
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
  if (g_emit_nonfinite_seen) {
    DiagnosticIssue d;
    d.severity = "warning";
    d.code = "NONFINITE_COERCED";
    d.message = "Canonical JSON cannot represent non-finite numbers; coerced " +
                g_emit_nonfinite_detail + " to 0";
    st.diagnostics.push_back(std::move(d));
  }
  return true;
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

bool dump_xmp_to_edit_ops(const std::string& xmp_path,
                          std::vector<DeclarativeOp>& out_ops,
                          std::vector<DiagnosticIssue>& out_diags,
                          std::string& err,
                          const XmpParseOptions& opts) {
  out_ops.clear();
  out_diags.clear();
  PipeState st;
  XmpParseOptions dump_opts = opts;
  dump_opts.unsupported_policy = UnsupportedPolicy::Warn;
  parse_darktable_xmp(xmp_path, st, err, dump_opts);
  if (st.diagnostics.size() == 1 && st.diagnostics[0].code == "XMP_XML_PARSE") return false;
  // Studio import path: keep the xmp_only struct fields (toneequal's feathering/
  // contrast_boost, agx's look/rotation/outset tail, ...) so the GradeGraph can
  // hand them back to the .xmp writer unchanged. The public `--dump-xmp-json`
  // surface keeps them out of the published rendered contract.
  std::string json = serialize_pipestate_to_json(st, xmp_path, /*include_xmp_only=*/true);
  if (g_emit_nonfinite_seen) {
    DiagnosticIssue d;
    d.severity = "warning";
    d.code = "NONFINITE_COERCED";
    d.message = "Canonical JSON cannot represent non-finite numbers; coerced " +
                g_emit_nonfinite_detail + " to 0";
    st.diagnostics.push_back(std::move(d));
  }
  out_diags = st.diagnostics;

  JsonVal root;
  JsonParser parser(json);
  if (!parser.parse(root, err)) {
    err = "canonical op dump is not valid JSON: " + err;
    return false;
  }
  const JsonVal* ops = root.get("ops");
  if (!ops || !ops->is_arr()) {
    err = "canonical op dump has no ops array";
    return false;
  }
  out_ops.reserve(ops->arr.size());
  for (const auto& o : ops->arr) {
    if (!o.is_obj()) continue;
    DeclarativeOp op;
    op.op = o.get_s("op", "");
    if (op.op.empty()) continue;
    op.enabled = o.get_b("enabled", true);
    op.instance = o.get_i("instance", 0);
    op.multi_name = o.get_s("multi_name", "");
    const EngineOpMeta* meta = find_engine_op(op.op);
    // Opaque pass-through entries carry their binary blobs at the operation
    // level (the compiler's canonical dump shape).
    op.opaque = o.get_b("opaque", false);
    op.params_blob = o.get_s("params_blob", "");
    op.blendop_params_blob = o.get_s("blendop_params_blob", "");
    op.modversion = o.get_i("modversion", 1);
    if (const JsonVal* params = o.get("params"); params && params->is_obj()) {
      for (const auto& [key, v] : params->obj) {
        if (key == "opaque") {
          op.opaque = true;
          op.params_blob = v.is_str() ? v.str : std::string();
          continue;
        }
        if (key == "blendop_params_blob") {
          op.blendop_params_blob = v.is_str() ? v.str : std::string();
          continue;
        }
        if (key == "modversion") {
          op.modversion = v.is_num() ? int32_t(std::llround(v.num)) : 1;
          continue;
        }
        op.params.emplace_back(key, declarative_param_from_json(meta, key, v));
      }
    }
    if (const JsonVal* m = o.get("mask"); m && m->is_obj()) {
      std::vector<DiagnosticIssue> mdiags;
      parse_json_mask(*m, 1, op.mask, mdiags, "/mask");
      op.has_mask = mask_is_meaningful(op.mask);
      for (auto& d : mdiags) {
        d.operation = op.op;
        d.instance = op.instance;
        out_diags.push_back(std::move(d));
      }
    }
    out_ops.push_back(std::move(op));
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
  parse_json_mask(root, exif_orientation, out_mask, diags, "/mask");
  return true;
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
static void validate_custom_params(const std::string& op,
                                   const JsonVal& params,
                                   int32_t inst,
                                   const std::string& ptr,
                                   std::vector<DiagnosticIssue>& diags) {
  const auto& custom = custom_op_keys();
  auto it = custom.find(op);
  if (it == custom.end()) return;
  const auto& keys = it->second;

  for (const auto& [key, value] : params.obj) {
    const std::string kp = ptr + "/params/" + key;
    const CustomKey* ck = nullptr;
    for (const auto& c : keys) {
      if (c.key == key) { ck = &c; break; }
    }
    if (!ck) {
      add_param_diag(diags, "UNKNOWN_PARAM", op, inst, kp,
                     "Unknown parameter '" + key + "' for operation '" + op +
                         "'; check for a typo or consult --print-schema");
      continue;
    }
    const std::string type = ck->type;
    if (type == "string") {
      if (!value.is_str()) {
        add_param_diag(diags, "INVALID_PARAM_VALUE", op, inst, kp,
                       "Parameter '" + key + "' for operation '" + op + "' must be a string");
      }
      continue;
    }
    if (type == "boolean") {
      if (!value.is_bool()) {
        add_param_diag(diags, "INVALID_PARAM_VALUE", op, inst, kp,
                       "Parameter '" + key + "' for operation '" + op + "' must be a boolean");
      }
      continue;
    }
    if (type == "points") {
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

    const bool wants_integer = (type == "integer");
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
            (wants_integer && !number_is_int_representable(e.num, false))) {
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
        (wants_integer && !number_is_int_representable(value.num, false))) {
      add_param_diag(diags, "INVALID_PARAM_VALUE", op, inst, kp,
                     number_convert_error(key, value.num, wants_integer ? ParamKind::Int : ParamKind::Float) + " for operation '" + op + "'");
    }
  }

  // Alias conflicts: an alias and its target are the same darktable field, so
  // supplying both with different values is ambiguous and must be rejected.
  for (const auto& c : keys) {
    if (c.alias.empty()) continue;
    const JsonVal* alias_val = params.get(c.key);
    std::string target = c.alias;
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
        add_param_diag(diags, "ALIAS_CONFLICT", op, inst, ptr + "/params/" + c.key,
                       "Parameter '" + c.key + "' conflicts with alias target '" + c.alias +
                           "' for operation '" + op + "'; provide only one of them or identical values");
      }
      continue;
    }
    const JsonVal* target_val = params.get(target);
    if (!alias_val || !target_val || !alias_val->is_num() || !target_val->is_num()) continue;
    if (std::fabs(alias_val->num - target_val->num) >
        1e-9 * std::max(1.0, std::fabs(alias_val->num))) {
      add_param_diag(diags, "ALIAS_CONFLICT", op, inst, ptr + "/params/" + c.key,
                     "Parameter '" + c.key + "' conflicts with alias target '" + c.alias +
                         "' for operation '" + op + "'; provide only one of them or identical values");
    }
  }
}

// Opaque pass-through rows reach the compiler as verbatim blobs (unknown modules
// such as darktable's `spots`, baseline modules like `demosaic`, and modules whose
// parameter block the declarative encoder cannot reproduce). The rendered pipe
// still needs whatever the engine can apply, so those rows are replayed through
// the canonical .xmp reader: exactly one author of the native decode, shared by
// the direct-parse and the graph paths, with the blobs left untouched for the
// byte-exact re-emit.
static void replay_opaque_entries(PipeState& st) {
  if (st.opaque_entries.empty()) return;

  std::ostringstream xml;
  xml << "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n"
      << "<x:xmpmeta xmlns:x=\"adobe:ns:meta/\" x:xmptk=\"Blazingtable opaque replay\">\n"
      << " <rdf:RDF xmlns:rdf=\"http://www.w3.org/1999/02/22-rdf-syntax-ns#\">\n"
      << "  <rdf:Description rdf:about=\"\" xmlns:darktable=\"http://darktable.sf.net/\"\n"
      << "    darktable:history_end=\"" << st.opaque_entries.size() << "\">\n"
      << "   <darktable:history>\n    <rdf:Seq>\n";
  int32_t num = 0;
  for (const auto& oe : st.opaque_entries) {
    xml << "     <rdf:li darktable:num=\"" << num++ << "\" darktable:operation=\"" << oe.operation
        << "\" darktable:enabled=\"" << (oe.enabled ? 1 : 0) << "\" darktable:modversion=\""
        << oe.modversion << "\" darktable:params=\"" << xml_escape(oe.params_blob)
        << "\" darktable:multi_name=\"" << xml_escape(oe.multi_name) << "\" darktable:multi_priority=\""
        << oe.multi_priority << "\"/>\n";
  }
  xml << "    </rdf:Seq>\n   </darktable:history>\n  </rdf:Description>\n </rdf:RDF>\n</x:xmpmeta>\n";

  PipeState replay;
  XmpParseOptions replay_opts;
  replay_opts.unsupported_policy = UnsupportedPolicy::Ignore;
  std::string replay_err;
  if (!parse_darktable_xmp_string(xml.str(), replay, replay_err, replay_opts)) {
    std::fprintf(stderr,
                 "blazingtable: internal: opaque history replay failed to parse its own "
                 "canonical .xmp (%s); %zu verbatim row(s) are preserved in the sidecar but "
                 "not applied on render\n",
                 replay_err.c_str(), st.opaque_entries.size());
    return;
  }

  for (const auto& oe : st.opaque_entries) {
    const std::string& op = oe.operation;
    if (op == "rawprepare") st.rawprepare = replay.rawprepare;
    else if (op == "demosaic") st.demosaic = replay.demosaic;
    else if (op == "highlights") st.highlights = replay.highlights;
    else if (op == "colorout") st.colorout = replay.colorout;
    else if (op == "denoiseprofile") st.denoiseprofile = replay.denoiseprofile;
    else if (op == "ashift") st.ashift = replay.ashift;
    else if (op == "diffuse") { st.diffuse = replay.diffuse; st.diffuse.enabled = oe.enabled; }
    else if (op == "temperature") st.temperature = replay.temperature;
    else if (op == "flip") st.flip = replay.flip;
    else if (op == "crop") st.crop = replay.crop;
  }

  // Anything the table above does not name is replayed through the declarative
  // catalog instead of a hand-maintained list. `demote_unreproducible_rows()`
  // demotes rows whose blob the encoder cannot reproduce byte-for-byte (agx,
  // channelmixerrgb, lens, cacorrectrgb, sigmoid, colorbalancergb, ...) while the
  // comment promises "the engine still applies the module on render" — that was
  // only true for the ten ops hardcoded above, so a `.dtstyle` lost exactly the
  // recent modules photographers tune most. Emitting the canonical op object from
  // the re-parsed state and running it through the SAME spec application the
  // compiler uses makes the contract hold for every catalogued op, automatically.
  const size_t diag_mark = st.diagnostics.size();
  // The re-emitted mask JSON is always in sensor space (`emit_mask_json` writes
  // space:"sensor"), so the orientation is never consulted on this path.
  const int32_t exif_orient = 1;
  for (const auto& oe : st.opaque_entries) {
    const std::string& op = oe.operation;
    const OpSpec* spec = find_op_spec(op);
    if (spec == nullptr || multi_instance_op(op)) continue;
    if (op == "rawprepare" || op == "demosaic" || op == "highlights" || op == "colorout" ||
        op == "denoiseprofile" || op == "ashift" || op == "diffuse" || op == "temperature" ||
        op == "flip" || op == "crop") {
      continue;  // already replayed above
    }
    std::ostringstream ojs;
    ojs << "{";
    emit_spec_params(ojs, *spec, replay, /*include_xmp_only=*/true);
    emit_mask_for(ojs, *spec, replay);
    ojs << "}";
    // JsonParser keeps a *reference* to the text it parses, so the string must
    // outlive the parser. Binding it to the temporary returned by ojs.str() left
    // it dangling and made the parse fail nondeterministically ("Unexpected EOF"),
    // which silently dropped every catalogued opaque row (agx, lens,
    // cacorrectrgb, channelmixerrgb, ...) from the rendered pipe.
    const std::string ojs_text = ojs.str();
    JsonVal opv;
    JsonParser jp(ojs_text);
    std::string perr;
    if (!jp.parse(opv, perr) || !opv.is_obj()) {
      std::fprintf(stderr,
                   "blazingtable: internal: opaque history row '%s' re-emitted invalid JSON "
                   "(%s); the row stays verbatim in the sidecar but is not applied on "
                   "render\n",
                   op.c_str(), perr.c_str());
      continue;
    }
    *spec->enabled(st) = oe.enabled;
    apply_op_spec(*spec, st, opv.get("params"), oe.multi_priority, "opaque/" + op);
    if (const JsonVal* jmask = opv.get("mask"); jmask && spec->mask) {
      parse_json_mask(*jmask, exif_orient, *spec->mask(st), st.diagnostics,
                      "opaque/" + op + "/mask");
    }
  }
  // Replay diagnostics describe the re-parse of bytes that already passed the
  // .xmp reader. They are never user-facing: drop them so a verbatim row cannot
  // surface a phantom warning about parameters the caller never supplied.
  if (st.diagnostics.size() > diag_mark) st.diagnostics.resize(diag_mark);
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

  auto apply_op_obj = [&](const JsonVal& jo, const std::string& ptr) {
    const std::string op = jo.get_s("op", "");
    const bool enabled = jo.get_b("enabled", true);
    const int32_t inst = jo.get_i("instance", 0);
    const std::string mname = jo.get_s("multi_name", "");
    const JsonVal* params = jo.get("params");
    const JsonVal* mask = jo.get("mask");

    if (params && params->is_obj() && !jo.get_b("opaque", false)) {
      for (const auto& [key, value] : params->obj) {
        (void)value;
        if (!op_accepts_key(op, key)) {
          add_param_diag(out_state.diagnostics, "UNKNOWN_PARAM", op, inst, ptr + "/params/" + key,
                         "Unknown parameter '" + key + "' for operation '" + op +
                             "'; check for a typo or consult --print-schema");
        }
      }
      // Type / length / finite-range / alias validation for the operations that
      // are parsed outside the OpSpec table.
      validate_custom_params(op, *params, inst, ptr, out_state.diagnostics);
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

    if (op == "toneequal") {
      // toneequal instances keep their own curve AND their own mask. Collapsing
      // them onto one slot silently dropped every instance after the first (and
      // rewrote the survivor), so instances are keyed by multi_priority exactly
      // like exposure / colorbalancergb.
      PipeState scratch;
      if (const OpSpec* ts = find_op_spec("toneequal")) {
        apply_op_spec(*ts, scratch, params, inst, ptr);
      }
      ToneEqualParams te = scratch.toneequal;
      te.enabled = enabled;
      te.multi_priority = inst;
      te.multi_name = mname;
      if (mask) parse_json_mask(*mask, exif_orient, te.mask, out_state.diagnostics, ptr + "/mask");
      bool replaced = false;
      for (auto& existing : out_state.toneequal_instances) {
        if (existing.multi_priority == inst) { existing = te; replaced = true; break; }
      }
      if (!replaced) out_state.toneequal_instances.push_back(te);
      out_state.toneequal = te;
      return;
    }
    if (const OpSpec* spec = find_op_spec(op)) {
      *spec->enabled(out_state) = enabled;
      apply_op_spec(*spec, out_state, params, inst, ptr);
      if (op == "channelmixerrgb") {
        out_state.channelmixerrgb.multi_priority = inst;
        out_state.channelmixerrgb.multi_name = mname;
      }
      if (op == "diffuse") out_state.diffuse.iterations = std::clamp(out_state.diffuse.iterations, 1, 32);
      if (op.rfind("ai_", 0) == 0) out_state.ane.enabled = true;
      if (mask && spec->mask) parse_json_mask(*mask, exif_orient, *spec->mask(out_state), out_state.diagnostics, ptr + "/mask");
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
        cb.shadows_weight = params->get_f("shadows_weight", 1.0f);
        cb.highlights_weight = params->get_f("highlights_weight", 1.0f);
        cb.mask_grey_fulcrum = params->get_f("mask_grey_fulcrum", 0.1845f);
      }
      if (mask) parse_json_mask(*mask, exif_orient, cb.mask, out_state.diagnostics, ptr + "/mask");
      bool replaced = false;
      for (auto& existing : out_state.colorbalancergb_instances) {
        if (existing.multi_priority == inst) { existing = cb; replaced = true; break; }
      }
      if (!replaced) out_state.colorbalancergb_instances.push_back(cb);
      if (inst == 0) out_state.colorbalancergb = cb;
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
      if (mask) parse_json_mask(*mask, exif_orient, out_state.rgblevels.mask, out_state.diagnostics, ptr + "/mask");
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
      }
    }
  }

  replay_opaque_entries(out_state);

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
  std::string schema = R"JSON({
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
          "op": { "type": "string", "enum": @OPS@ },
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
  },
  "x-blazingtable-ops": @CONTRACT@
}
)JSON";
  std::string ops = "[";
  for (const auto& m : engine_op_catalog()) ops += std::string(ops.size() > 1 ? "," : "") + "\"" + m.op + "\"";
  ops += "]";
  schema.replace(schema.find("@OPS@"), 5, ops);
  schema.replace(schema.find("@CONTRACT@"), 10, engine_op_catalog_json());
  return schema;
}

}  // namespace bt
