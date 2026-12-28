#include "core/xmp_sidecar.h"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <utility>
#include <vector>

namespace bt {

namespace {

constexpr size_t kMaxXmpBytes = 4u * 1024u * 1024u;
constexpr size_t kMaxXmlDepth = 64;
constexpr size_t kMaxKeywordLen = 1024;
constexpr size_t kMaxKeywordCount = 1024;

bool is_space(char c) { return c == ' ' || c == 0x09 || c == 0x0A || c == 0x0D; }

bool is_tag_name_char(char c) {
  if (is_space(c)) return false;
  return c != '<' && c != '>' && c != '&' && c != '"' && c != '\'' && c != '/' && c != '=';
}

std::string trim_ascii(const std::string& s) {
  size_t b = 0, e = s.size();
  while (b < e && is_space(s[b])) ++b;
  while (e > b && is_space(s[e - 1])) --e;
  return s.substr(b, e - b);
}

std::string lower_ascii(const std::string& s) {
  std::string o;
  o.reserve(s.size());
  for (const unsigned char c : s) o.push_back(c > 0x7f ? char(c) : static_cast<char>(std::tolower(c)));
  return o;
}

/// QName local part: "xmp:Rating" and a bare "Rating" resolve to the same field, so
/// a packet written with a different namespace prefix still reads.
std::string local_name(const std::string& qname) {
  const size_t c = qname.rfind(':');
  return c == std::string::npos ? qname : qname.substr(c + 1);
}

bool has_control_char(const std::string& s) {
  for (const unsigned char c : s) {
    if (c < 0x20 && c != 0x09 && c != 0x0A && c != 0x0D) return true;
  }
  return false;
}

bool canonical_label(const std::string& raw, std::string& out) {
  const std::string k = lower_ascii(trim_ascii(raw));
  if (k.empty()) { out.clear(); return true; }
  if (k == "red") { out = "Red"; return true; }
  if (k == "yellow") { out = "Yellow"; return true; }
  if (k == "green") { out = "Green"; return true; }
  if (k == "blue") { out = "Blue"; return true; }
  if (k == "purple") { out = "Purple"; return true; }
  return false;
}

bool canonical_white_balance(const std::string& raw, std::string& out) {
  const std::string k = lower_ascii(trim_ascii(raw));
  if (k == "as shot") { out = "As Shot"; return true; }
  if (k == "auto") { out = "Auto"; return true; }
  if (k == "custom") { out = "Custom"; return true; }
  return false;
}

bool pick_flag_known(const std::string& s) {
  return s == "pick" || s == "reject" || s == "unflagged";
}

/// Strict decimal float: only [+-]?digits[.digits][e[+-]digits]. That rejects
/// "nan"/"inf"/hex/any trailing junk before strtod ever sees it.
bool parse_float_strict(const std::string& raw, float& out) {
  const std::string s = trim_ascii(raw);
  if (s.empty() || s.size() > 64) return false;
  size_t i = 0;
  if (s[i] == '+' || s[i] == '-') ++i;
  size_t digits = 0;
  while (i < s.size() && std::isdigit(static_cast<unsigned char>(s[i]))) { ++i; ++digits; }
  if (i < s.size() && s[i] == '.') {
    ++i;
    while (i < s.size() && std::isdigit(static_cast<unsigned char>(s[i]))) { ++i; ++digits; }
  }
  if (digits == 0) return false;
  if (i < s.size() && (s[i] == 'e' || s[i] == 'E')) {
    ++i;
    if (i < s.size() && (s[i] == '+' || s[i] == '-')) ++i;
    size_t exp_digits = 0;
    while (i < s.size() && std::isdigit(static_cast<unsigned char>(s[i]))) { ++i; ++exp_digits; }
    if (exp_digits == 0) return false;
  }
  if (i != s.size()) return false;
  errno = 0;
  char* end = nullptr;
  const double d = std::strtod(s.c_str(), &end);
  if (end != s.c_str() + s.size() || errno == ERANGE) return false;
  if (!std::isfinite(d)) return false;
  const float f = static_cast<float>(d);
  if (!std::isfinite(f)) return false;
  out = f;
  return true;
}

bool parse_int_strict(const std::string& raw, int& out) {
  const std::string s = trim_ascii(raw);
  if (s.empty() || s.size() > 8) return false;
  size_t i = 0;
  bool neg = false;
  if (s[i] == '+' || s[i] == '-') { neg = s[i] == '-'; ++i; }
  if (i >= s.size()) return false;
  long v = 0;
  for (; i < s.size(); ++i) {
    if (!std::isdigit(static_cast<unsigned char>(s[i]))) return false;
    v = v * 10 + (s[i] - '0');
    if (v > 1000000) return false;
  }
  out = static_cast<int>(neg ? -v : v);
  return true;
}

/// Shortest representation that still round-trips to the same float32. The C
/// locale decimal point is assumed (Blazingtable never calls setlocale).
std::string format_float(float v) {
  if (v == 0.0f) v = 0.0f;  // normalize -0.0 to 0
  char buf[64];
  for (int prec = 6; prec <= 9; ++prec) {
    std::snprintf(buf, sizeof(buf), "%.*g", prec, static_cast<double>(v));
    float back = 0.0f;
    if (parse_float_strict(buf, back) && back == v) return std::string(buf);
  }
  std::snprintf(buf, sizeof(buf), "%.9g", static_cast<double>(v));
  return std::string(buf);
}

std::string xml_escape(const std::string& s) {
  std::string o;
  o.reserve(s.size() + 8);
  for (const char c : s) {
    switch (c) {
      case '&': o += "&amp;"; break;
      case '<': o += "&lt;"; break;
      case '>': o += "&gt;"; break;
      case '"': o += "&quot;"; break;
      case '\'': o += "&apos;"; break;
      default: o.push_back(c);
    }
  }
  return o;
}

void append_utf8(uint32_t cp, std::string& out) {
  if (cp < 0x80) {
    out.push_back(static_cast<char>(cp));
  } else if (cp < 0x800) {
    out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
    out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
  } else if (cp < 0x10000) {
    out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
    out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
    out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
  } else {
    out.push_back(static_cast<char>(0xF0 | (cp >> 18)));
    out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
    out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
    out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
  }
}

/// Only the five predefined entities and numeric references are accepted; every
/// other entity (or a bare '&') is an error, so an external entity reference can
/// never sneak through a text or attribute value.
bool xml_unescape(const std::string& s, std::string& out) {
  out.clear();
  out.reserve(s.size());
  size_t i = 0;
  while (i < s.size()) {
    if (s[i] != '&') { out.push_back(s[i++]); continue; }
    const size_t semi = s.find(';', i + 1);
    if (semi == std::string::npos || semi - i > 16) return false;
    const std::string ent = s.substr(i + 1, semi - i - 1);
    if (ent == "amp") out.push_back('&');
    else if (ent == "lt") out.push_back('<');
    else if (ent == "gt") out.push_back('>');
    else if (ent == "quot") out.push_back('"');
    else if (ent == "apos") out.push_back('\'');
    else if (!ent.empty() && ent[0] == '#') {
      uint32_t cp = 0;
      size_t k = 1;
      int base = 10;
      if (ent.size() > 1 && (ent[1] == 'x' || ent[1] == 'X')) { base = 16; k = 2; }
      if (k >= ent.size()) return false;
      for (; k < ent.size(); ++k) {
        const unsigned char c = static_cast<unsigned char>(ent[k]);
        int dv = -1;
        if (c >= '0' && c <= '9') dv = c - '0';
        else if (base == 16 && c >= 'a' && c <= 'f') dv = 10 + (c - 'a');
        else if (base == 16 && c >= 'A' && c <= 'F') dv = 10 + (c - 'A');
        if (dv < 0) return false;
        cp = cp * uint32_t(base) + uint32_t(dv);
        if (cp > 0x10FFFFu) return false;
      }
      if (cp == 0 || (cp >= 0xD800u && cp <= 0xDFFFu)) return false;
      append_utf8(cp, out);
    } else {
      return false;
    }
    i = semi + 1;
  }
  return true;
}

enum class TagKind { Text, CData, Open, Close, SelfClose };

struct XmlTag {
  TagKind kind = TagKind::Text;
  std::string name;
  std::vector<std::pair<std::string, std::string>> attrs;
  std::string text;
};

/// DOCTYPE / ENTITY anywhere in a packet is refused up front (XXE, billion laughs).
bool has_xxe_decl(const std::string& xml) {
  for (size_t i = 0; i + 2 <= xml.size(); ++i) {
    if (xml[i] != '<' || xml[i + 1] != '!') continue;
    size_t j = i + 2;
    while (j < xml.size() && is_space(xml[j])) ++j;
    std::string n;
    for (size_t k = j; k < xml.size() && n.size() < 7; ++k) {
      const unsigned char c = static_cast<unsigned char>(xml[k]);
      if (std::isalpha(c)) n.push_back(static_cast<char>(std::tolower(c)));
      else break;
    }
    if (n == "doctype" || n == "entity") return true;
  }
  return false;
}

bool tokenize_xml(const std::string& xml, std::vector<XmlTag>& tags, std::string& err) {
  const size_t n = xml.size();
  size_t i = 0;
  while (i < n) {
    if (xml[i] != '<') {
      const size_t next = xml.find('<', i);
      const size_t stop = next == std::string::npos ? n : next;
      XmlTag t;
      t.kind = TagKind::Text;
      t.text = xml.substr(i, stop - i);
      tags.push_back(std::move(t));
      i = stop;
      continue;
    }
    if (xml.compare(i, 4, "<!--") == 0) {
      const size_t close = xml.find("-->", i + 4);
      if (close == std::string::npos) {
        err = format_xmp_error("XMP_XML_MALFORMED", "unterminated comment");
        return false;
      }
      i = close + 3;
      continue;
    }
    if (xml.compare(i, 9, "<![CDATA[") == 0) {
      const size_t close = xml.find("]]>", i + 9);
      if (close == std::string::npos) {
        err = format_xmp_error("XMP_XML_MALFORMED", "unterminated CDATA section");
        return false;
      }
      XmlTag t;
      t.kind = TagKind::CData;
      t.text = xml.substr(i + 9, close - (i + 9));
      tags.push_back(std::move(t));
      i = close + 3;
      continue;
    }
    if (xml.compare(i, 2, "<?") == 0) {
      const size_t close = xml.find("?>", i + 2);
      if (close == std::string::npos) {
        err = format_xmp_error("XMP_XML_MALFORMED", "unterminated processing instruction");
        return false;
      }
      i = close + 2;
      continue;
    }
    if (xml.compare(i, 2, "<!") == 0) {
      /// DOCTYPE/ENTITY never reach here (has_xxe_decl); nothing else is legal in XMP.
      err = format_xmp_error("XMP_XML_UNSUPPORTED_DECL",
                             "declaration at byte " + std::to_string(i));
      return false;
    }
    if (xml.compare(i, 2, "</") == 0) {
      const size_t close = xml.find('>', i + 2);
      if (close == std::string::npos) {
        err = format_xmp_error("XMP_XML_MALFORMED", "unterminated end tag");
        return false;
      }
      XmlTag t;
      t.kind = TagKind::Close;
      t.name = trim_ascii(xml.substr(i + 2, close - (i + 2)));
      if (t.name.empty()) {
        err = format_xmp_error("XMP_XML_MALFORMED", "empty end tag");
        return false;
      }
      for (const char c : t.name) {
        if (!is_tag_name_char(c) && c != ':') {
          err = format_xmp_error("XMP_XML_MALFORMED", "bad end tag </" + t.name + ">");
          return false;
        }
      }
      tags.push_back(std::move(t));
      i = close + 1;
      continue;
    }
    size_t e = i + 1;
    char quote = 0;
    while (e < n) {
      const char ch = xml[e];
      if (quote != 0) {
        if (ch == quote) quote = 0;
      } else if (ch == '"' || ch == '\'') {
        quote = ch;
      } else if (ch == '>') {
        break;
      }
      ++e;
    }
    if (e >= n) {
      err = format_xmp_error("XMP_XML_MALFORMED", "unterminated start tag");
      return false;
    }
    std::string body = xml.substr(i + 1, e - (i + 1));
    bool self_close = false;
    if (!body.empty() && body.back() == '/') {
      self_close = true;
      body.pop_back();
    }
    XmlTag t;
    t.kind = self_close ? TagKind::SelfClose : TagKind::Open;
    size_t k = 0;
    while (k < body.size() && is_space(body[k])) ++k;
    const size_t ns = k;
    while (k < body.size() && body[k] != '=' && body[k] != '<' && body[k] != '"' &&
           body[k] != '\'' && !is_space(body[k])) {
      ++k;
    }
    t.name = body.substr(ns, k - ns);
    if (t.name.empty()) {
      err = format_xmp_error("XMP_XML_MALFORMED", "empty tag name");
      return false;
    }
    bool attrs_ok = true;
    while (k < body.size()) {
      while (k < body.size() && is_space(body[k])) ++k;
      if (k >= body.size()) break;
      const size_t as = k;
      while (k < body.size() && body[k] != '=' && body[k] != '<' && body[k] != '"' &&
             body[k] != '\'' && !is_space(body[k])) {
        ++k;
      }
      std::string an = body.substr(as, k - as);
      if (an.empty()) { attrs_ok = false; break; }
      while (k < body.size() && is_space(body[k])) ++k;
      if (k >= body.size() || body[k] != '=') { attrs_ok = false; break; }
      ++k;
      while (k < body.size() && is_space(body[k])) ++k;
      if (k >= body.size() || (body[k] != '"' && body[k] != '\'')) { attrs_ok = false; break; }
      const char q = body[k++];
      const size_t ve = body.find(q, k);
      if (ve == std::string::npos) { attrs_ok = false; break; }
      std::string av = body.substr(k, ve - k);
      k = ve + 1;
      for (const auto& existing : t.attrs) {
        if (existing.first == an) {
          err = format_xmp_error("XMP_XML_MALFORMED", "duplicate attribute " + an);
          return false;
        }
      }
      t.attrs.emplace_back(std::move(an), std::move(av));
    }
    if (!attrs_ok) {
      err = format_xmp_error("XMP_XML_MALFORMED", "bad attribute in <" + t.name + ">");
      return false;
    }
    tags.push_back(std::move(t));
    i = e + 1;
  }
  return true;
}

bool check_well_formed(const std::vector<XmlTag>& tags, std::string& err) {
  std::vector<std::string> stack;
  bool saw_root = false;
  std::string root;
  for (const auto& t : tags) {
    if (t.kind == TagKind::Text || t.kind == TagKind::CData) continue;
    const std::string ln = local_name(t.name);
    if (t.kind == TagKind::Open || t.kind == TagKind::SelfClose) {
      if (stack.empty()) {
        if (saw_root) {
          err = format_xmp_error("XMP_XML_MALFORMED", "multiple root elements");
          return false;
        }
        saw_root = true;
        root = ln;
      }
      if (t.kind == TagKind::Open) {
        if (stack.size() >= kMaxXmlDepth) {
          err = format_xmp_error("XMP_XML_TOO_DEEP",
                                 "element depth exceeds " + std::to_string(kMaxXmlDepth));
          return false;
        }
        stack.push_back(ln);
      }
    } else {
      if (stack.empty() || stack.back() != ln) {
        err = format_xmp_error("XMP_XML_MALFORMED", "mismatched end tag </" + t.name + ">");
        return false;
      }
      stack.pop_back();
    }
  }
  if (!saw_root) {
    err = format_xmp_error("XMP_NOT_XMP_PACKET", "no elements in packet");
    return false;
  }
  if (!stack.empty()) {
    err = format_xmp_error("XMP_XML_MALFORMED", "unclosed element <" + stack.back() + ">");
    return false;
  }
  if (root != "xmpmeta") {
    err = format_xmp_error("XMP_NOT_XMP_PACKET",
                           "root element is <" + root + ">, not <x:xmpmeta>");
    return false;
  }
  return true;
}

bool contains_local(const std::vector<std::string>& stack, const char* name) {
  for (const auto& e : stack) {
    if (e == name) return true;
  }
  return false;
}

struct FieldState {
  XmpSidecarData d;
  bool saw_rdf = false;
  bool saw_description = false;
  bool has_rating_attr = false;
  int rating_attr = 0;
  bool has_pick_attr = false;
  std::string pick_attr;
  bool has_hascrop_attr = false;
  bool hascrop_attr = false;
  bool has_crop_rect_attr = false;

  bool eat_description_attrs(const XmlTag& t, std::string& err) {
    for (const auto& kv : t.attrs) {
      const std::string aln = local_name(kv.first);
      std::string val;
      if (!xml_unescape(kv.second, val)) {
        err = format_xmp_error("XMP_XML_BAD_ENTITY", "attribute " + kv.first);
        return false;
      }
      if (aln == "Rating") {
        int r = 0;
        if (!parse_int_strict(val, r) || r < -1 || r > kXmpRatingMax) {
          err = format_xmp_error("XMP_RATING_RANGE",
                                 "xmp:Rating must be an integer in [-1,5], got \"" + val + "\"");
          return false;
        }
        has_rating_attr = true;
        rating_attr = r;
      } else if (aln == "Label") {
        std::string canon;
        if (!canonical_label(val, canon)) {
          err = format_xmp_error("XMP_LABEL_INVALID",
                                 "xmp:Label \"" + val + "\" is not Red/Yellow/Green/Blue/Purple");
          return false;
        }
        d.label = canon;
      } else if (aln == "PickFlag") {
        const std::string k = lower_ascii(trim_ascii(val));
        if (!pick_flag_known(k)) {
          err = format_xmp_error("XMP_PICK_FLAG_INVALID",
                                 "bt:PickFlag \"" + val + "\" is not pick/reject/unflagged");
          return false;
        }
        has_pick_attr = true;
        pick_attr = k;
      } else if (aln == "Exposure2012") {
        float f = 0.0f;
        if (!parse_float_strict(val, f)) {
          err = format_xmp_error("XMP_NON_FINITE", "crs:Exposure2012 \"" + val + "\"");
          return false;
        }
        if (f < kXmpExposureEvMin || f > kXmpExposureEvMax) {
          err = format_xmp_error("XMP_EXPOSURE_RANGE", "crs:Exposure2012 \"" + val + "\"");
          return false;
        }
        d.has_exposure = true;
        d.exposure_ev = f;
      } else if (aln == "WhiteBalance") {
        std::string canon;
        if (!canonical_white_balance(val, canon)) {
          err = format_xmp_error("XMP_WHITE_BALANCE_INVALID",
                                 "crs:WhiteBalance \"" + val + "\" is not As Shot/Auto/Custom");
          return false;
        }
        d.has_white_balance = true;
        d.white_balance = canon;
      } else if (aln == "Temperature") {
        float f = 0.0f;
        if (!parse_float_strict(val, f)) {
          err = format_xmp_error("XMP_NON_FINITE", "crs:Temperature \"" + val + "\"");
          return false;
        }
        if (f < kXmpTemperatureKMin || f > kXmpTemperatureKMax) {
          err = format_xmp_error("XMP_TEMPERATURE_RANGE", "crs:Temperature \"" + val + "\"");
          return false;
        }
        d.has_temperature = true;
        d.temperature_kelvin = f;
      } else if (aln == "Tint") {
        float f = 0.0f;
        if (!parse_float_strict(val, f)) {
          err = format_xmp_error("XMP_NON_FINITE", "crs:Tint \"" + val + "\"");
          return false;
        }
        if (f < kXmpTintMin || f > kXmpTintMax) {
          err = format_xmp_error("XMP_TINT_RANGE", "crs:Tint \"" + val + "\"");
          return false;
        }
        d.has_tint = true;
        d.tint = f;
      } else if (aln == "HasCrop") {
        const std::string k = lower_ascii(trim_ascii(val));
        if (k != "true" && k != "false") {
          err = format_xmp_error("XMP_CROP_RANGE",
                                 "crs:HasCrop must be True or False, got \"" + val + "\"");
          return false;
        }
        has_hascrop_attr = true;
        hascrop_attr = (k == "true");
      } else if (aln == "CropTop" || aln == "CropLeft" || aln == "CropBottom" ||
                 aln == "CropRight" || aln == "CropAngle") {
        float f = 0.0f;
        if (!parse_float_strict(val, f)) {
          err = format_xmp_error("XMP_NON_FINITE", "crs:" + aln + " \"" + val + "\"");
          return false;
        }
        if (aln == "CropAngle") {
          if (f < kXmpCropAngleMin || f > kXmpCropAngleMax) {
            err = format_xmp_error("XMP_CROP_ANGLE_RANGE", "crs:CropAngle \"" + val + "\"");
            return false;
          }
          d.has_crop_angle = true;
          d.crop_angle_deg = f;
        } else {
          if (f < 0.0f || f > 1.0f) {
            err = format_xmp_error("XMP_CROP_RANGE", "crs:" + aln + " \"" + val + "\"");
            return false;
          }
          has_crop_rect_attr = true;
          if (aln == "CropTop") d.crop_top = f;
          else if (aln == "CropLeft") d.crop_left = f;
          else if (aln == "CropBottom") d.crop_bottom = f;
          else d.crop_right = f;
        }
      }
      /// Unknown attributes (other editors' namespaces) are ignored.
    }
    return true;
  }
};

}  // namespace

std::string format_xmp_error(const char* code, const std::string& detail) {
  return std::string(code ? code : "XMP_ERROR") + ": " + detail;
}

bool validate_xmp_data(const XmpSidecarData& data, std::string& err) {
  err.clear();
  if (data.rating < kXmpRatingMin || data.rating > kXmpRatingMax) {
    err = format_xmp_error("XMP_RATING_RANGE",
                           "rating " + std::to_string(data.rating) + " is outside [0,5]");
    return false;
  }
  if (!pick_flag_known(data.pick_flag)) {
    err = format_xmp_error("XMP_PICK_FLAG_INVALID",
                           "pick_flag \"" + data.pick_flag + "\" is not pick/reject/unflagged");
    return false;
  }
  if (data.pick_flag == "reject" && data.rating != 0) {
    err = format_xmp_error("XMP_PICK_FLAG_CONFLICT",
                           "a rejected frame carries no star rating (rating must be 0)");
    return false;
  }
  if (has_control_char(data.label)) {
    err = format_xmp_error("XMP_LABEL_INVALID", "label contains a control character");
    return false;
  }
  std::string canon;
  if (!canonical_label(data.label, canon)) {
    err = format_xmp_error("XMP_LABEL_INVALID",
                           "label \"" + data.label + "\" is not Red/Yellow/Green/Blue/Purple");
    return false;
  }
  if (data.keywords.size() > kMaxKeywordCount) {
    err = format_xmp_error("XMP_KEYWORD_LIMIT",
                           "more than " + std::to_string(kMaxKeywordCount) + " keywords");
    return false;
  }
  for (const auto& kw : data.keywords) {
    if (kw.empty() || kw.size() > kMaxKeywordLen || has_control_char(kw)) {
      err = format_xmp_error("XMP_KEYWORD_INVALID",
                             "empty, over-long or control-char keyword");
      return false;
    }
  }
  if (data.has_exposure) {
    if (!std::isfinite(data.exposure_ev)) {
      err = format_xmp_error("XMP_NON_FINITE", "exposure_ev");
      return false;
    }
    if (data.exposure_ev < kXmpExposureEvMin || data.exposure_ev > kXmpExposureEvMax) {
      err = format_xmp_error("XMP_EXPOSURE_RANGE", "exposure_ev outside [-16,16] EV");
      return false;
    }
  }
  if (data.has_white_balance && !canonical_white_balance(data.white_balance, canon)) {
    err = format_xmp_error("XMP_WHITE_BALANCE_INVALID",
                           "white_balance \"" + data.white_balance +
                               "\" is not As Shot/Auto/Custom");
    return false;
  }
  if (data.has_temperature) {
    if (!std::isfinite(data.temperature_kelvin)) {
      err = format_xmp_error("XMP_NON_FINITE", "temperature_kelvin");
      return false;
    }
    if (data.temperature_kelvin < kXmpTemperatureKMin ||
        data.temperature_kelvin > kXmpTemperatureKMax) {
      err = format_xmp_error("XMP_TEMPERATURE_RANGE", "temperature_kelvin outside [1500,50000] K");
      return false;
    }
  }
  if (data.has_tint) {
    if (!std::isfinite(data.tint)) {
      err = format_xmp_error("XMP_NON_FINITE", "tint");
      return false;
    }
    if (data.tint < kXmpTintMin || data.tint > kXmpTintMax) {
      err = format_xmp_error("XMP_TINT_RANGE", "tint outside [-150,150]");
      return false;
    }
  }
  if (data.has_crop) {
    const float rect[4] = {data.crop_top, data.crop_left, data.crop_bottom, data.crop_right};
    for (const float f : rect) {
      if (!std::isfinite(f)) {
        err = format_xmp_error("XMP_NON_FINITE", "crop rect");
        return false;
      }
      if (f < 0.0f || f > 1.0f) {
        err = format_xmp_error("XMP_CROP_RANGE", "crop rect outside [0,1]");
        return false;
      }
    }
    if (!(data.crop_left < data.crop_right) || !(data.crop_top < data.crop_bottom)) {
      err = format_xmp_error("XMP_CROP_BOUNDS",
                             "crop rect is inverted (need left < right and top < bottom)");
      return false;
    }
  }
  if (data.has_crop_angle) {
    if (!std::isfinite(data.crop_angle_deg)) {
      err = format_xmp_error("XMP_NON_FINITE", "crop_angle_deg");
      return false;
    }
    if (data.crop_angle_deg < kXmpCropAngleMin || data.crop_angle_deg > kXmpCropAngleMax) {
      err = format_xmp_error("XMP_CROP_ANGLE_RANGE", "crop_angle_deg outside [-45,45]");
      return false;
    }
  }
  return true;
}

std::string serialize_xmp_packet(const XmpSidecarData& data) {
  std::string verr;
  if (!validate_xmp_data(data, verr)) return std::string();

  std::string canon_label;
  canonical_label(data.label, canon_label);
  std::string canon_wb;
  if (data.has_white_balance) canonical_white_balance(data.white_balance, canon_wb);

  std::vector<std::string> attrs;
  attrs.push_back("xmp:Rating=\"" +
                  (data.pick_flag == "reject" ? std::string("-1")
                                              : std::to_string(data.rating)) + "\"");
  if (!canon_label.empty()) attrs.push_back("xmp:Label=\"" + canon_label + "\"");
  attrs.push_back("bt:PickFlag=\"" + data.pick_flag + "\"");
  if (data.has_exposure) {
    attrs.push_back("crs:Exposure2012=\"" + format_float(data.exposure_ev) + "\"");
  }
  if (data.has_white_balance) attrs.push_back("crs:WhiteBalance=\"" + canon_wb + "\"");
  if (data.has_temperature) {
    attrs.push_back("crs:Temperature=\"" + format_float(data.temperature_kelvin) + "\"");
  }
  if (data.has_tint) attrs.push_back("crs:Tint=\"" + format_float(data.tint) + "\"");
  if (data.has_crop) {
    attrs.push_back("crs:HasCrop=\"True\"");
    attrs.push_back("crs:CropTop=\"" + format_float(data.crop_top) + "\"");
    attrs.push_back("crs:CropLeft=\"" + format_float(data.crop_left) + "\"");
    attrs.push_back("crs:CropBottom=\"" + format_float(data.crop_bottom) + "\"");
    attrs.push_back("crs:CropRight=\"" + format_float(data.crop_right) + "\"");
  }
  if (data.has_crop_angle) {
    attrs.push_back("crs:CropAngle=\"" + format_float(data.crop_angle_deg) + "\"");
  }

  std::string o;
  o += "<?xpacket begin=\"\xEF\xBB\xBF\" id=\"W5M0MpCehiHzreSzNTczkc9d\"?>\n";
  o += "<x:xmpmeta xmlns:x=\"adobe:ns:meta/\" x:xmptk=\"Blazingtable\">\n";
  o += " <rdf:RDF xmlns:rdf=\"http://www.w3.org/1999/02/22-rdf-syntax-ns#\">\n";
  o += "  <rdf:Description rdf:about=\"\"\n";
  o += "    xmlns:xmp=\"http://ns.adobe.com/xap/1.0/\"\n";
  o += "    xmlns:dc=\"http://purl.org/dc/elements/1.1/\"\n";
  o += "    xmlns:crs=\"http://ns.adobe.com/camera-raw-settings/1.0/\"\n";
  o += "    xmlns:bt=\"" + std::string(kXmpBlazingtableNamespace) + "\"";
  for (size_t i = 0; i < attrs.size(); ++i) {
    const bool last = (i + 1 == attrs.size());
    o += "\n    " + attrs[i] + (last ? ">\n" : "");
  }
  if (!data.keywords.empty()) {
    o += "   <dc:subject>\n    <rdf:Bag>\n";
    for (const auto& kw : data.keywords) {
      o += "     <rdf:li>" + xml_escape(kw) + "</rdf:li>\n";
    }
    o += "    </rdf:Bag>\n   </dc:subject>\n";
  }
  o += "  </rdf:Description>\n </rdf:RDF>\n</x:xmpmeta>\n";
  o += "<?xpacket end=\"w\"?>\n";
  return o;
}

bool parse_xmp_packet(const std::string& xml, XmpSidecarData& out, std::string& err) {
  err.clear();
  if (xml.size() > kMaxXmpBytes) {
    err = format_xmp_error("XMP_TOO_LARGE", "packet exceeds 4 MiB");
    return false;
  }
  if (has_xxe_decl(xml)) {
    err = format_xmp_error("XMP_XXE_REJECTED",
                           "DOCTYPE/ENTITY declarations are never legal in an XMP packet");
    return false;
  }
  std::vector<XmlTag> tags;
  if (!tokenize_xml(xml, tags, err)) return false;
  if (!check_well_formed(tags, err)) return false;

  FieldState st;
  std::vector<std::string> stack;  // local names of the open elements
  bool in_li = false;
  std::string li_text;
  for (const auto& t : tags) {
    switch (t.kind) {
      case TagKind::Open:
      case TagKind::SelfClose: {
        const std::string ln = local_name(t.name);
        if (ln == "RDF") st.saw_rdf = true;
        if (ln == "Description") {
          st.saw_description = true;
          if (!st.eat_description_attrs(t, err)) return false;
        }
        if (ln == "li" && contains_local(stack, "subject")) {
          if (t.kind == TagKind::SelfClose) break;  // an empty <rdf:li/> adds no keyword
          in_li = true;
          li_text.clear();
        }
        if (t.kind == TagKind::Open) stack.push_back(ln);
        break;
      }
      case TagKind::Close: {
        const std::string ln = local_name(t.name);
        if (ln == "li" && in_li) {
          if (!trim_ascii(li_text).empty()) st.d.keywords.push_back(li_text);
          in_li = false;
          li_text.clear();
        }
        if (!stack.empty() && stack.back() == ln) stack.pop_back();
        break;
      }
      case TagKind::Text:
        if (in_li) {
          std::string decoded;
          if (!xml_unescape(t.text, decoded)) {
            err = format_xmp_error("XMP_XML_BAD_ENTITY", "keyword text");
            return false;
          }
          li_text += decoded;
        }
        break;
      case TagKind::CData:
        if (in_li) li_text += t.text;
        break;
    }
  }
  if (!st.saw_rdf) {
    err = format_xmp_error("XMP_NO_RDF", "packet has no <rdf:RDF> element");
    return false;
  }
  if (!st.saw_description) {
    err = format_xmp_error("XMP_NO_DESCRIPTION", "packet has no <rdf:Description> element");
    return false;
  }

  /// Resolve the Adobe reject convention: xmp:Rating="-1" is the wire form of a
  /// rejected frame, so the in-memory rating stays a 0..5 star count.
  const bool rating_reject = st.has_rating_attr && st.rating_attr == -1;
  const bool pick_reject = st.has_pick_attr && st.pick_attr == "reject";
  if (rating_reject && st.has_pick_attr && st.pick_attr != "reject") {
    err = format_xmp_error("XMP_PICK_FLAG_CONFLICT",
                           "xmp:Rating=\"-1\" disagrees with bt:PickFlag=\"" + st.pick_attr + "\"");
    return false;
  }
  if (pick_reject && st.has_rating_attr && st.rating_attr != -1) {
    err = format_xmp_error("XMP_PICK_FLAG_CONFLICT",
                           "bt:PickFlag=\"reject\" requires xmp:Rating=\"-1\"");
    return false;
  }
  if (rating_reject || pick_reject) {
    st.d.pick_flag = "reject";
    st.d.rating = 0;
  } else {
    st.d.rating = st.has_rating_attr ? st.rating_attr : 0;
    st.d.pick_flag = st.has_pick_attr ? st.pick_attr : "unflagged";
  }

  /// crs:HasCrop="False" keeps has_crop false (Adobe writes the attribute with
  /// default values); a crop rect without HasCrop implies a crop.
  if (st.has_hascrop_attr) st.d.has_crop = st.hascrop_attr;
  else st.d.has_crop = st.has_crop_rect_attr;

  std::string verr;
  if (!validate_xmp_data(st.d, verr)) {
    err = verr;
    return false;
  }
  out = st.d;
  return true;
}

bool write_xmp_file(const std::string& path, const XmpSidecarData& data, std::string& err) {
  err.clear();
  if (path.empty()) {
    err = format_xmp_error("XMP_WRITE_FAILED", "empty path");
    return false;
  }
  std::string verr;
  if (!validate_xmp_data(data, verr)) {
    err = format_xmp_error("XMP_WRITE_FAILED", verr);
    return false;
  }
  const std::string doc = serialize_xmp_packet(data);
  if (doc.empty()) {
    err = format_xmp_error("XMP_WRITE_FAILED", "serializer refused the packet");
    return false;
  }
  namespace fs = std::filesystem;
  std::error_code ec;
  const fs::path target(path);
  const fs::path parent = target.parent_path();
  if (!parent.empty()) {
    fs::create_directories(parent, ec);
    if (ec) {
      err = format_xmp_error("XMP_WRITE_FAILED", ec.message() + " (" + parent.string() + ")");
      return false;
    }
  }
  // SAFETY: unique temp name opened with O_CREAT|O_EXCL|O_NOFOLLOW, so concurrent
  // SAFETY: writers cannot race and a pre-existing symlink is never followed.
  const std::string tmp_prefix =
      (parent.empty() ? std::string(".") : parent.string()) + "/" +
      target.filename().string() + ".tmp";
  int fd = -1;
  std::string tmp;
  for (int attempt = 0; attempt < 128 && fd < 0; ++attempt) {
    std::string cand =
        tmp_prefix + "." + std::to_string(::getpid()) + "." + std::to_string(attempt);
    fd = ::open(cand.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW, 0644);
    if (fd >= 0) {
      tmp = std::move(cand);
    } else if (errno != EEXIST) {
      break;
    }
  }
  if (fd < 0) {
    err = format_xmp_error("XMP_WRITE_FAILED",
                           "cannot create temp file next to " + path + ": " +
                               std::strerror(errno));
    return false;
  }
  // SAFETY: every failure path closes the descriptor and unlinks the temp file so a
  // SAFETY: half-written packet never reaches the target path.
  auto drop_temp = [&](const std::string& detail) {
    ::close(fd);
    fd = -1;
    std::error_code ig;
    fs::remove(tmp, ig);
    err = format_xmp_error("XMP_WRITE_FAILED", detail);
    return false;
  };
  size_t written = 0;
  while (written < doc.size()) {
    const ssize_t n = ::write(fd, doc.data() + written, doc.size() - written);
    if (n > 0) {
      written += static_cast<size_t>(n);
    } else if (n < 0 && errno == EINTR) {
      continue;
    } else {
      return drop_temp("short write " + tmp + ": " + std::strerror(errno));
    }
  }
  if (::close(fd) != 0) {
    const std::string detail = "close failed " + tmp + ": " + std::strerror(errno);
    fd = -1;
    std::error_code ig;
    fs::remove(tmp, ig);
    err = format_xmp_error("XMP_WRITE_FAILED", detail);
    return false;
  }
  fd = -1;
  fs::rename(tmp, path, ec);
  if (ec) {
    std::error_code ig;
    fs::remove(tmp, ig);
    err = format_xmp_error("XMP_WRITE_FAILED", ec.message() + " (" + path + ")");
    return false;
  }
  return true;
}

bool load_xmp_file(const std::string& path, XmpSidecarData& out, std::string& err) {
  err.clear();
  std::ifstream in(path, std::ios::binary);
  if (!in) {
    err = format_xmp_error("XMP_READ_FAILED", "cannot open " + path);
    return false;
  }
  std::string xml;
  char buf[8192];
  while (in) {
    in.read(buf, sizeof(buf));
    xml.append(buf, static_cast<size_t>(in.gcount()));
    if (xml.size() > kMaxXmpBytes) {
      err = format_xmp_error("XMP_TOO_LARGE", "packet exceeds 4 MiB (" + path + ")");
      return false;
    }
  }
  return parse_xmp_packet(xml, out, err);
}

XmpSidecarData xmp_from_pipe_state(const PipeState& st, const XmpSidecarData* metadata_opt) {
  XmpSidecarData d;
  if (metadata_opt != nullptr) {
    d.rating = metadata_opt->rating;
    d.label = metadata_opt->label;
    d.pick_flag = metadata_opt->pick_flag.empty() ? "unflagged" : metadata_opt->pick_flag;
    d.keywords = metadata_opt->keywords;
  }
  if (st.exposure.enabled && std::isfinite(st.exposure.ev) &&
      st.exposure.ev >= kXmpExposureEvMin && st.exposure.ev <= kXmpExposureEvMax) {
    d.has_exposure = true;
    d.exposure_ev = st.exposure.ev;
  }
  if (st.temperature.enabled) {
    d.has_white_balance = true;
    d.white_balance = st.temperature.override_wb ? "Custom" : "As Shot";
  }
  if (st.crop.enabled && std::isfinite(st.crop.cx) && std::isfinite(st.crop.cy) &&
      std::isfinite(st.crop.cw) && std::isfinite(st.crop.ch) && st.crop.cx >= 0.0f &&
      st.crop.cx < st.crop.cw && st.crop.cw <= 1.0f && st.crop.cy >= 0.0f &&
      st.crop.cy < st.crop.ch && st.crop.ch <= 1.0f) {
    d.has_crop = true;
    d.crop_left = st.crop.cx;
    d.crop_top = st.crop.cy;
    d.crop_right = st.crop.cw;
    d.crop_bottom = st.crop.ch;
  }
  if (st.ashift.enabled && std::isfinite(st.ashift.rotation) &&
      st.ashift.rotation >= kXmpCropAngleMin && st.ashift.rotation <= kXmpCropAngleMax) {
    d.has_crop_angle = true;
    d.crop_angle_deg = st.ashift.rotation;
  }
  return d;
}

bool apply_xmp_to_pipe_state(const XmpSidecarData& xmp, PipeState& st) {
  bool applied = false;
  if (xmp.has_exposure && std::isfinite(xmp.exposure_ev) &&
      xmp.exposure_ev >= kXmpExposureEvMin && xmp.exposure_ev <= kXmpExposureEvMax) {
    st.exposure.enabled = true;
    st.exposure.ev = xmp.exposure_ev;
    applied = true;
  }
  if (xmp.has_white_balance) {
    std::string wb;
    if (canonical_white_balance(xmp.white_balance, wb)) {
      /// PipeState carries camera as-shot multipliers plus an override flag, not a
      /// kelvin/tint pair, so the white-balance *intent* is what maps. "Auto" has no
      /// separate flag; the raw loader owns auto/as-shot selection.
      st.temperature.enabled = true;
      st.temperature.override_wb = (wb == "Custom");
      applied = true;
    }
  }
  if (xmp.has_crop && std::isfinite(xmp.crop_left) && std::isfinite(xmp.crop_top) &&
      std::isfinite(xmp.crop_right) && std::isfinite(xmp.crop_bottom) &&
      xmp.crop_left >= 0.0f && xmp.crop_left < xmp.crop_right && xmp.crop_right <= 1.0f &&
      xmp.crop_top >= 0.0f && xmp.crop_top < xmp.crop_bottom && xmp.crop_bottom <= 1.0f) {
    st.crop.enabled = true;
    st.crop.cx = xmp.crop_left;
    st.crop.cy = xmp.crop_top;
    st.crop.cw = xmp.crop_right;
    st.crop.ch = xmp.crop_bottom;
    applied = true;
  }
  if (xmp.has_crop_angle && std::isfinite(xmp.crop_angle_deg) &&
      xmp.crop_angle_deg >= kXmpCropAngleMin && xmp.crop_angle_deg <= kXmpCropAngleMax) {
    st.ashift.rotation = xmp.crop_angle_deg;
    if (xmp.crop_angle_deg != 0.0f) st.ashift.enabled = true;
    applied = true;
  }
  return applied;
}

}  // namespace bt
