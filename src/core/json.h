#pragma once

// Minimal, zero-dependency, strict RFC 8259 JSON parser shared by the native
// module catalog and the `.btgrade` document codec. One parser, one set of
// number/escape rules, no third-party dependency.

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <limits>
#include <map>
#include <string>
#include <utility>
#include <vector>

namespace bt {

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
  // WHY: exact-integer accessor for protocol fields where silent rounding of a fractional,
  // WHY: non-finite or out-of-range float would misattribute a value to another slot.
  bool try_get_exact_i32(const std::string& k, int32_t& out) const {
    const auto* v = get(k);
    if (!v || !v->is_num()) return false;
    const double d = v->num;
    if (!std::isfinite(d) || std::trunc(d) != d) return false;
    if (d < double(std::numeric_limits<int32_t>::min()) ||
        d > double(std::numeric_limits<int32_t>::max())) {
      return false;
    }
    out = int32_t(d);
    return true;
  }
  int32_t get_i(const std::string& k, int32_t def) const {
    const auto* v = get(k);
    if (!v || !v->is_num()) return def;
    const double d = v->num;
    // WHY: std::llround is undefined for non-finite or out-of-range doubles, so those fall back
    // WHY: to the caller default while in-range values keep the previous rounding behaviour.
    if (!std::isfinite(d) || d < double(std::numeric_limits<int32_t>::min()) ||
        d > double(std::numeric_limits<int32_t>::max())) {
      return def;
    }
    return int32_t(std::llround(d));
  }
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


// Compact canonical serialization (stable key order: insertion order of the
// std::map, i.e. lexicographic). Used to re-emit parsed subtrees verbatim.
inline void json_write_string(std::string& out, const std::string& s) {
  out.push_back('"');
  for (char c : s) {
    switch (c) {
      case '"': out += "\\\""; break;
      case '\\': out += "\\\\"; break;
      case '\n': out += "\\n"; break;
      case '\r': out += "\\r"; break;
      case '\t': out += "\\t"; break;
      default:
        if (static_cast<unsigned char>(c) < 0x20) {
          char buf[8];
          std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(c));
          out += buf;
        } else {
          out.push_back(c);
        }
    }
  }
  out.push_back('"');
}

inline void json_serialize_into(std::string& out, const JsonVal& v) {
  switch (v.kind) {
    case JsonVal::Null: out += "null"; break;
    case JsonVal::Bool: out += v.b ? "true" : "false"; break;
    case JsonVal::Number: {
      char buf[40];
      std::snprintf(buf, sizeof(buf), "%.17g", v.num);
      out += buf;
      break;
    }
    case JsonVal::String: json_write_string(out, v.str); break;
    case JsonVal::Array: {
      out.push_back('[');
      bool first = true;
      for (const auto& e : v.arr) {
        if (!first) out.push_back(',');
        first = false;
        json_serialize_into(out, e);
      }
      out.push_back(']');
      break;
    }
    case JsonVal::Object: {
      out.push_back('{');
      bool first = true;
      for (const auto& [k, val] : v.obj) {
        if (!first) out.push_back(',');
        first = false;
        json_write_string(out, k);
        out.push_back(':');
        json_serialize_into(out, val);
      }
      out.push_back('}');
      break;
    }
  }
}

inline std::string json_serialize(const JsonVal& v) {
  std::string out;
  json_serialize_into(out, v);
  return out;
}

}  // namespace bt
