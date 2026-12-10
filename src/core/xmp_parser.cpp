#include "core/xmp_parser.h"
#include "core/xmp_codec.h"
#include "core/raw_loader.h"
#include <pugixml.hpp>
#include <zlib.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <map>
#include <set>
#include <sstream>
#include <unordered_map>
#include <vector>

namespace bt {

namespace {

static std::vector<uint8_t> decode_base64(const char* s, size_t len) {
  static constexpr int8_t kDec[256] = {
      -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
      -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
      -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,62,-1,-1,-1,63,
      52,53,54,55,56,57,58,59,60,61,-1,-1,-1,-1,-1,-1,
      -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9,10,11,12,13,14,
      15,16,17,18,19,20,21,22,23,24,25,-1,-1,-1,-1,-1,
      -1,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,
      41,42,43,44,45,46,47,48,49,50,51,-1,-1,-1,-1,-1,
      -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
      -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
      -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
      -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
      -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
      -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
      -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
      -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
  };
  std::vector<uint8_t> out;
  out.reserve(len * 3 / 4);
  uint32_t val = 0;
  int valb = -8;
  for (size_t i = 0; i < len; ++i) {
    int8_t d = kDec[uint8_t(s[i])];
    if (d == -1) continue;
    val = (val << 6) | uint32_t(d);
    valb += 6;
    if (valb >= 0) {
      out.push_back(uint8_t((val >> valb) & 0xFF));
      valb -= 8;
    }
  }
  return out;
}

static std::string encode_base64(const uint8_t* data, size_t len) {
  static constexpr char kEnc[] =
      "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
  std::string out;
  out.reserve(((len + 2) / 3) * 4);
  uint32_t val = 0;
  int valb = -6;
  for (size_t i = 0; i < len; ++i) {
    val = (val << 8) + data[i];
    valb += 8;
    while (valb >= 0) {
      out.push_back(kEnc[(val >> valb) & 0x3F]);
      valb -= 6;
    }
  }
  if (valb > -6) out.push_back(kEnc[((val << 8) >> (valb + 8)) & 0x3F]);
  while (out.size() % 4) out.push_back('=');
  return out;
}

template <typename T>
static bool read_at(const std::vector<uint8_t>& b, size_t off, T& dst) {
  if (off + sizeof(T) > b.size()) return false;
  std::memcpy(&dst, b.data() + off, sizeof(T));
  return true;
}

static std::string read_cstr(const std::vector<uint8_t>& b, size_t off, size_t max_len) {
  if (off >= b.size()) return {};
  size_t avail = std::min(max_len, b.size() - off);
  size_t n = 0;
  while (n < avail && b[off + n] != 0) ++n;
  return std::string(reinterpret_cast<const char*>(b.data() + off), n);
}

struct GroupChildRef {
  int32_t formid = 0;
  uint32_t state = MASK_STATE_USE | MASK_STATE_UNION;
  float opacity = 1.0f;
};

struct ParsedMaskEntry {
  int32_t id = 0;
  int32_t type = 0;
  std::vector<MaskShape> shapes;
  std::vector<GroupChildRef> children;
};

// Restore the exact shape parameters Blazingtable wrote next to the standard
// darktable mask blob (see shape_params_attr() in xmp_codec.cpp). Returns false
// when the attribute is absent (legacy stock-darktable sidecar) or malformed, in
// which case the values reconstructed from `mask_points` stand. Format v2 adds
// the shape rotation after `invert`; v1 (written earlier on this branch, no
// rotation slot) stays readable.
static bool apply_shape_params_attr(const std::string& attr, MaskShape& s) {
  if (attr.empty()) return false;
  std::vector<std::string> tok;
  size_t start = 0;
  while (true) {
    const size_t comma = attr.find(',', start);
    tok.push_back(attr.substr(start, comma == std::string::npos ? std::string::npos : comma - start));
    if (comma == std::string::npos) break;
    start = comma + 1;
  }
  if (tok.size() < 10 || (tok[0] != "v1" && tok[0] != "v2")) return false;
  const bool has_rotation = (tok[0] == "v2");
  const size_t points_at = has_rotation ? 11 : 10;
  const std::string& kind = tok[1];
  auto fnum = [&](size_t i, float fallback) -> float {
    if (i >= tok.size() || tok[i].empty()) return fallback;
    char* end = nullptr;
    const float v = std::strtof(tok[i].c_str(), &end);
    return (end != tok[i].c_str() && std::isfinite(v)) ? v : fallback;
  };
  if (kind == "circle") s.kind = MaskShapeKind::Circle;
  else if (kind == "gradient") s.kind = MaskShapeKind::Gradient;
  else if (kind == "path") s.kind = MaskShapeKind::Path;
  else if (kind == "brush") s.kind = MaskShapeKind::Brush;
  else s.kind = MaskShapeKind::Ellipse;
  s.cx = fnum(2, s.cx);
  s.cy = fnum(3, s.cy);
  s.rx = std::max(0.002f, fnum(4, s.rx));
  s.ry = std::max(0.002f, fnum(5, s.ry));
  s.feather = std::clamp(fnum(6, s.feather), 0.0f, 1.0f);
  s.opacity = std::clamp(fnum(7, s.opacity), 0.0f, 1.0f);
  s.state = int32_t(fnum(8, float(s.state)));
  s.invert = fnum(9, 0.0f) != 0.0f;
  if (s.invert) s.state |= MASK_STATE_INVERSE;
  if (has_rotation) s.rotation = xmp_deg_to_rad(fnum(10, 0.0f));
  std::vector<float> pts;
  for (size_t i = points_at; i < tok.size(); ++i) {
    if (tok[i].empty()) continue;
    char* end = nullptr;
    const float v = std::strtof(tok[i].c_str(), &end);
    if (end == tok[i].c_str() || !std::isfinite(v)) continue;
    pts.push_back(v);
  }
  if (s.kind == MaskShapeKind::Path || s.kind == MaskShapeKind::Brush) {
    if (pts.size() >= 2) {
      pts.resize(pts.size() & ~size_t(1));
      s.points = std::move(pts);
    }
  }
  return true;
}

static void add_diag(PipeState& state,
                     const std::string& severity,
                     const std::string& code,
                     const std::string& op,
                     int32_t inst,
                     const std::string& multi_name,
                     int32_t modver,
                     const std::string& msg) {
  DiagnosticIssue d;
  d.severity = severity;
  d.code = code;
  d.operation = op;
  d.instance = inst;
  d.multi_name = multi_name;
  d.modversion = modver;
  d.message = msg;
  state.diagnostics.push_back(std::move(d));
}

// Baseline modules that the engine applies natively but that the declarative op
// contract cannot parameterize (raw geometry, demosaic algorithm, ICC in/out
// profiles, display gamma, highlight reconstruction). Their history rows are
// preserved verbatim as pass-through entries (see the parse loop) so a
// graph/.xmp round-trip never silently drops them.
static bool baseline_passthrough_op(const std::string& op) {
  return op == "rawprepare" || op == "demosaic" || op == "colorin" || op == "colorout" ||
         op == "gamma" || op == "highlights";
}

static void decode_blendop_full(const std::string& blob_str,
                                const std::unordered_map<int32_t, ParsedMaskEntry>& masks,
                                const std::string& op_name,
                                int32_t inst,
                                const std::string& multi_name,
                                int32_t modver,
                                ModuleMask& out,
                                PipeState& state) {
  out = ModuleMask{};
  if (blob_str.empty()) return;
  auto b = decode_dt_blob(blob_str);
  if (b.size() < 28) return;

  out.has_blend = true;
  auto& bp = out.blend;
  read_at(b, 0, bp.mask_mode);
  read_at(b, 4, bp.blend_cst);
  read_at(b, 8, bp.blend_mode);
  read_at(b, 12, bp.blend_parameter);
  read_at(b, 16, bp.opacity);
  read_at(b, 20, bp.mask_combine);
  read_at(b, 24, bp.mask_id);
  if (b.size() >= 68) {
    read_at(b, 28, bp.blendif);
    read_at(b, 32, bp.feathering_radius);
    read_at(b, 36, bp.feathering_guide);
    read_at(b, 40, bp.blur_radius);
    read_at(b, 44, bp.contrast);
    read_at(b, 48, bp.brightness);
    read_at(b, 52, bp.details);
    read_at(b, 56, bp.feather_version);
    read_at(b, 60, bp.mask_lock);
    read_at(b, 64, bp.blend_mask_id);
  }
  if (b.size() >= 324) {
    std::memcpy(bp.blendif_parameters.data(), b.data() + 68, 64 * sizeof(float));
  }
  if (b.size() >= 388) {
    std::memcpy(bp.blendif_boost_factors.data(), b.data() + 324, 16 * sizeof(float));
  }
  if (b.size() >= 420) {
    bp.raster_mask_source = read_cstr(b, 388, 20);
    read_at(b, 408, bp.raster_mask_instance);
    read_at(b, 412, bp.raster_mask_id);
    int32_t rinv = 0;
    read_at(b, 416, rinv);
    bp.raster_mask_invert = (rinv != 0);
  }

  if (bp.mask_mode == 0) return;

  out.opacity = std::clamp(bp.opacity / 100.0f, 0.0f, 1.0f);
  out.invert = (bp.mask_combine & 1u) != 0;

  // Trap #1: Drawn mask mode active -> mask_id MUST exist in masks_history
  if (bp.mask_mode & 2u) {
    if (bp.mask_id <= 0 || masks.find(bp.mask_id) == masks.end()) {
      add_diag(state, "error", "MISSING_MASK_ID", op_name, inst, multi_name, modver,
               "Drawn mask references mask_id=" + std::to_string(bp.mask_id) +
               " which is not present in darktable:masks_history");
    } else {
      const auto& me = masks.at(bp.mask_id);
      out.enabled = true;
      for (const auto& s : me.shapes) out.shapes.push_back(s);
      for (const auto& ch : me.children) {
        auto cit = masks.find(ch.formid);
        if (cit == masks.end()) {
          add_diag(state, "error", "MISSING_MASK_ID", op_name, inst, multi_name, modver,
                   "Mask group " + std::to_string(bp.mask_id) +
                   " references child formid=" + std::to_string(ch.formid) +
                   " not present in darktable:masks_history");
          continue;
        }
        for (auto s : cit->second.shapes) {
          s.state = ch.state;
          s.opacity = std::clamp(ch.opacity, 0.0f, 1.0f);
          s.invert = (ch.state & MASK_STATE_INVERSE) != 0;
          out.shapes.push_back(std::move(s));
        }
      }
    }
  }

  // Trap #5: Parametric mask active -> check blendif channels & boost/parameter sanity
  if (bp.mask_mode & 4u) {
    out.enabled = true;
    out.parametric.enabled = true;
    const uint32_t active_channels = bp.blendif & 0x7FFFu;
    if (active_channels != 0) {
      // Check for the infamous zero-filled blendop bug:
      // If active parametric bits are set AND all blendif_parameters for active channels are 0,0,0,0
      // AND all boost factors are 0 (or NaN), fail loudly instead of silently killing the mask!
      bool any_nonzero_param = false;
      bool any_nonzero_boost = false;
      for (int c = 0; c < 15; ++c) {
        if (!(active_channels & (1u << c))) continue;
        float p0 = bp.blendif_parameters[c * 4 + 0];
        float p1 = bp.blendif_parameters[c * 4 + 1];
        float p2 = bp.blendif_parameters[c * 4 + 2];
        float p3 = bp.blendif_parameters[c * 4 + 3];
        if (p0 != 0.0f || p1 != 0.0f || p2 != 0.0f || p3 != 0.0f) any_nonzero_param = true;
        if (bp.blendif_boost_factors[c] != 0.0f) any_nonzero_boost = true;
      }
      // Also check explicit zero-filled boost trap when boost is required:
      // In darktable 5.6, Jz/Cz/hz channels with zero-filled blendop have all-zero parameters [0,0,0,0]
      // which matches nothing (0% mask)!
      if (!any_nonzero_param && !any_nonzero_boost) {
        add_diag(state, "error", "INVALID_BLENDIF_ZERO_FILLED", op_name, inst, multi_name, modver,
                 "Parametric mask has active blendif channels (0x" +
                 std::to_string(active_channels) +
                 ") with all-zero blendif_parameters and blendif_boost_factors (degenerate zero-filled blendop)");
      }
      // Populate legacy ParametricMask convenience fields from GRAY_in(0) or Jz_in(8)
      int lc = (active_channels & (1u << 8)) ? 8 : 0;
      out.parametric.l_min = bp.blendif_parameters[lc * 4 + 0];
      out.parametric.l_low = bp.blendif_parameters[lc * 4 + 1];
      out.parametric.l_high = bp.blendif_parameters[lc * 4 + 2];
      out.parametric.l_max = bp.blendif_parameters[lc * 4 + 3];
    }
  }

  // Raster mask mode
  if (bp.mask_mode & 8u) {
    out.enabled = true;
  }
}

static std::vector<IopOrderEntry> parse_iop_order_list(const std::string& list_str) {
  std::vector<IopOrderEntry> out;
  std::vector<std::string> tokens;
  std::stringstream ss(list_str);
  std::string tok;
  while (std::getline(ss, tok, ',')) {
    size_t a = tok.find_first_not_of(" \t\r\n");
    if (a == std::string::npos) continue;
    size_t b = tok.find_last_not_of(" \t\r\n");
    tokens.push_back(tok.substr(a, b - a + 1));
  }
  for (size_t i = 0; i < tokens.size(); ++i) {
    const std::string& t = tokens[i];
    auto colon = t.find(':');
    if (colon != std::string::npos) {
      IopOrderEntry e;
      e.operation = t.substr(0, colon);
      e.instance = std::atoi(t.substr(colon + 1).c_str());
      if (!e.operation.empty()) out.push_back(std::move(e));
    } else if (i + 1 < tokens.size() && !tokens[i + 1].empty() &&
               (std::isdigit(uint8_t(tokens[i + 1][0])) || tokens[i + 1][0] == '-')) {
      // Exact darktable format: "op,instance,op,instance,..."
      IopOrderEntry e;
      e.operation = t;
      e.instance = std::atoi(tokens[i + 1].c_str());
      out.push_back(std::move(e));
      ++i;
    } else {
      out.push_back({t, 0});
    }
  }
  return out;
}

static std::string resolve_raster_path(const RasterFileInstance& rf,
                                       const XmpParseOptions& opts) {
  namespace fs = std::filesystem;
  std::string dir = !opts.raster_root_override.empty() ? opts.raster_root_override : rf.path;
  if (!dir.empty() && !rf.file.empty()) {
    fs::path p = fs::path(dir) / rf.file;
    if (fs::exists(p)) return p.string();
    return p.string();
  }
  if (!rf.file.empty()) {
    fs::path f(rf.file);
    if (f.is_absolute()) return f.string();
    if (!opts.base_dir.empty()) return (fs::path(opts.base_dir) / f).string();
    return f.string();
  }
  return {};
}

}  // namespace

std::vector<uint8_t> decode_dt_blob(const std::string& input) {
  if (input.empty()) return {};
  if (input.size() >= 4 && input[0] == 'g' && input[1] == 'z') {
    int factor = std::clamp((input[2] - '0') * 10 + (input[3] - '0'), 1, 99);
    auto compressed = decode_base64(input.data() + 4, input.size() - 4);
    if (compressed.empty()) return {};
    uLongf dest_len = uLongf(compressed.size()) * uLongf(factor + 2) + 256;
    for (int tries = 0; tries < 5; ++tries) {
      std::vector<uint8_t> out(dest_len);
      int zrc = uncompress(out.data(), &dest_len, compressed.data(), compressed.size());
      if (zrc == Z_OK) {
        out.resize(dest_len);
        return out;
      }
      if (zrc != Z_BUF_ERROR) return {};
      dest_len *= 4;
    }
    return {};
  }
  std::vector<uint8_t> out;
  out.reserve(input.size() / 2);
  auto hex = [](char c) -> int {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return 10 + (c - 'a');
    if (c >= 'A' && c <= 'F') return 10 + (c - 'A');
    return -1;
  };
  for (size_t i = 0; i + 1 < input.size(); i += 2) {
    int hi = hex(input[i]), lo = hex(input[i + 1]);
    if (hi < 0 || lo < 0) break;
    out.push_back(uint8_t((hi << 4) | lo));
  }
  return out;
}

std::string encode_dt_blob_hex(const std::vector<uint8_t>& raw) {
  static constexpr char kHex[] = "0123456789abcdef";
  std::string out;
  out.reserve(raw.size() * 2);
  for (uint8_t byte : raw) {
    out.push_back(kHex[(byte >> 4) & 0xF]);
    out.push_back(kHex[byte & 0xF]);
  }
  return out;
}

std::string encode_dt_blob_gz(const std::vector<uint8_t>& raw) {
  if (raw.empty()) return {};
  uLongf comp_len = compressBound(uLong(raw.size()));
  std::vector<uint8_t> comp(comp_len);
  if (compress2(comp.data(), &comp_len, raw.data(), uLong(raw.size()), Z_DEFAULT_COMPRESSION) != Z_OK) {
    return encode_dt_blob_hex(raw);
  }
  comp.resize(comp_len);
  int factor = std::clamp(int((raw.size() + comp_len - 1) / std::max<uLongf>(1, comp_len)) + 1, 2, 99);
  char prefix[8];
  std::snprintf(prefix, sizeof(prefix), "gz%02d", factor);
  return std::string(prefix) + encode_base64(comp.data(), comp.size());
}

bool is_supported_operation(const std::string& op, int32_t modversion) {
  // Core P0 Scene-Referred Pipeline
  if (op == "rawprepare") return modversion == 0 || modversion == 1 || modversion == 2;
  if (op == "temperature") return modversion == 0 || modversion == 3 || modversion == 4;
  if (op == "highlights") return modversion == 0 || modversion == 2 || modversion == 3 || modversion == 4;
  if (op == "demosaic") return modversion == 0 || modversion == 3 || modversion == 4 || modversion == 5 || modversion == 6;
  if (op == "flip") return modversion == 0 || modversion == 2;
  if (op == "crop") return modversion == 0 || modversion == 1 || modversion == 2 || modversion == 3;
  if (op == "exposure") return modversion == 0 || modversion == 6 || modversion == 7;
  if (op == "colorin") return modversion == 0 || modversion == 6 || modversion == 7;
  if (op == "channelmixerrgb") return modversion == 0 || modversion == 3 || modversion == 4;
  if (op == "toneequal") return modversion == 0 || modversion == 2;
  if (op == "denoiseprofile") return modversion == 0 || modversion == 11 || modversion == 12;
  if (op == "diffuse") return modversion == 0 || modversion == 2;
  if (op == "atrous") return modversion == 0 || modversion == 2;
  if (op == "colorequal") return modversion == 0 || modversion == 4;
  if (op == "colorbalancergb") return modversion == 0 || modversion == 4 || modversion == 5;
  if (op == "filmicrgb") return modversion == 0 || modversion == 4 || modversion == 5 || modversion == 6;
  if (op == "sigmoid") return modversion == 0 || modversion == 3 || modversion == 4;
  if (op == "agx") return modversion == 0 || modversion == 7 || modversion == 8;
  if (op == "colorout") return modversion == 0 || modversion == 5;
  if (op == "gamma") return modversion == 0 || modversion == 1;
  if (op == "rasterfile") return modversion == 0 || modversion == 1 || modversion == 2;
  if (op == "mask_manager" || op == "finalscale") return true;

  // v0.4.0 Complete Modern Darktable 5.7 Native Apple Silicon IOP Suite
  if (op == "hotpixels") return modversion == 0 || modversion == 1;
  if (op == "rawdenoise") return modversion == 0 || modversion == 2;
  if (op == "cacorrect") return modversion == 0 || modversion == 2;
  if (op == "cacorrectrgb") return modversion == 0 || modversion == 1;
  if (op == "ashift") return modversion == 0 || modversion >= 1;
  if (op == "lens") return modversion == 0 || modversion >= 1;
  if (op == "scalepixels") return modversion == 0 || modversion == 1;
  if (op == "hazeremoval") return modversion == 0 || modversion >= 1;
  if (op == "primaries") return modversion == 0 || modversion == 1;
  if (op == "rgblevels") return modversion == 0 || modversion == 1;
  if (op == "rgbcurve") return modversion == 0 || modversion == 1;
  if (op == "satcurvergb") return modversion == 0 || modversion == 1;
  if (op == "colorharmonizer") return modversion == 0 || modversion == 1;
  if (op == "contrastntexture") return modversion == 0 || modversion >= 1;
  if (op == "lut3d") return modversion == 0 || modversion == 3;
  if (op == "negadoctor") return modversion == 0 || modversion == 2;
  if (op == "spektrafilm") return modversion == 0 || modversion >= 1;
  if (op == "monochrome") return modversion == 0 || modversion == 2;
  if (op == "colorcontrast") return modversion == 0 || modversion == 2;
  if (op == "colorcorrection") return modversion == 0 || modversion == 1;
  if (op == "splittoning") return modversion == 0 || modversion == 1;
  if (op == "graduatednd") return modversion == 0 || modversion == 1;
  if (op == "vignette") return modversion == 0 || modversion == 4;
  if (op == "blurs") return modversion == 0 || modversion == 1;
  if (op == "grain") return modversion == 0 || modversion == 2;
  if (op == "bilat") return modversion == 0 || modversion == 3;
  if (op == "nlmeans") return modversion == 0 || modversion == 2;
  if (op == "sharpen") return modversion == 0 || modversion == 1;
  if (op == "highpass") return modversion == 0 || modversion == 1;
  if (op == "lowpass") return modversion == 0 || modversion == 4;
  if (op == "soften") return modversion == 0 || modversion == 1;
  if (op == "censorize") return modversion == 0 || modversion == 1;
  if (op == "borders") return modversion == 0 || modversion == 4;
  if (op == "enlargecanvas") return modversion == 0 || modversion == 1;
  if (op == "dither") return modversion == 0 || modversion == 2;
  if (op == "tonecurve") return modversion == 0 || modversion == 5;
  if (op == "colorzones") return modversion == 0 || modversion == 5;
  if (op == "retouch" || op == "liquify" || op == "overlay" || op == "watermark") return modversion >= 0;
  return false;
}

static bool parse_xmp_doc(const pugi::xml_document& doc,
                          PipeState& state,
                          std::string& err,
                          const XmpParseOptions& opts) {
  // Reset mutable pipeline state before replaying history
  state.denoiseprofile.enabled = false;
  state.toneequal.enabled = false;
  state.diffuse.enabled = false;
  state.atrous.enabled = false;
  state.channelmixerrgb.enabled = false;
  state.colorequal.enabled = false;
  state.colorbalancergb.enabled = false;
  state.filmicrgb.enabled = false;
  state.sigmoid.enabled = false;
  state.agx.enabled = false;
  state.crop.enabled = false;
  state.rasterfiles.clear();
  state.exposure_instances.clear();
  state.colorbalancergb_instances.clear();
  state.iop_order_list.clear();
  state.opaque_entries.clear();
  state.diagnostics.clear();

  pugi::xml_node desc = doc.select_node("//*[local-name()='Description']").node();
  if (!desc) {
    err = "No rdf:Description in XMP";
    add_diag(state, "error", "XMP_NO_DESCRIPTION", "", 0, "", 0, err);
    return false;
  }

  state.history_end = desc.attribute("darktable:history_end").as_int(-1);
  state.iop_order_version = desc.attribute("darktable:iop_order_version").as_int(4);
  const std::string order_list_str = desc.attribute("darktable:iop_order_list").as_string("");
  if (!order_list_str.empty()) {
    state.iop_order_list = parse_iop_order_list(order_list_str);
  }

  // v0.3.0 Native Blazingtable AI sidecar persistence attributes (ignored cleanly by stock darktable)
  if (auto a = desc.attribute("blazingtable:ai_raw_denoise_strength")) {
    state.ane.enabled = true;
    state.ane.raw_denoise.enabled = true;
    state.ane.raw_denoise.strength = a.as_float(0.65f);
    state.ane.raw_denoise.blend = desc.attribute("blazingtable:ai_raw_denoise_blend").as_float(1.0f);
  }
  if (auto a = desc.attribute("blazingtable:ai_denoise_strength")) {
    state.ane.enabled = true;
    state.ane.rgb_denoise.enabled = true;
    state.ane.rgb_denoise.strength = a.as_float(0.65f);
    state.ane.rgb_denoise.detail_recovery = desc.attribute("blazingtable:ai_denoise_detail").as_float(0.35f);
    state.ane.rgb_denoise.chroma_strength = desc.attribute("blazingtable:ai_denoise_chroma").as_float(0.85f);
  }
  if (auto a = desc.attribute("blazingtable:ai_upscale_scale")) {
    state.ane.enabled = true;
    state.ane.upscale.enabled = true;
    state.ane.upscale.scale = (a.as_int(2) == 4) ? 4u : 2u;
    state.ane.upscale.sharpness = desc.attribute("blazingtable:ai_upscale_sharpness").as_float(0.25f);
  }
  if (auto a = desc.attribute("blazingtable:ai_mask_mode")) {
    std::string m = a.as_string("");
    if (!m.empty()) {
      state.ane.enabled = true;
      state.ane.mask.enabled = true;
      state.ane.mask.mode = m;
      state.ane.mask.feather = desc.attribute("blazingtable:ai_mask_feather").as_float(0.02f);
      state.ane.mask.invert = desc.attribute("blazingtable:ai_mask_invert").as_bool(false);
      state.ane.mask.export_png_path = desc.attribute("blazingtable:ai_mask_export_png").as_string("");
      if (auto pa = desc.attribute("blazingtable:ai_mask_points")) {
        std::stringstream ss(pa.as_string(""));
        std::string rec;
        while (std::getline(ss, rec, ';')) {
          float x = 0.5f, y = 0.5f; int label = 1;
          if (std::sscanf(rec.c_str(), "%f,%f,%d", &x, &y, &label) >= 2)
            state.ane.mask.points.push_back({x, y, label});
        }
      }
      if (auto ba = desc.attribute("blazingtable:ai_mask_box")) {
        float v[4] = {0, 0, 1, 1};
        if (std::sscanf(ba.as_string(""), "%f,%f,%f,%f", &v[0], &v[1], &v[2], &v[3]) == 4) {
          state.ane.mask.has_box = true;
          for (int i = 0; i < 4; ++i) state.ane.mask.box[i] = v[i];
        }
      }
    }
  }

  // 1. Parse masks_history
  std::unordered_map<int32_t, ParsedMaskEntry> mask_map;
  for (pugi::xml_node li : desc.child("darktable:masks_history").child("rdf:Seq").children("rdf:li")) {
    ParsedMaskEntry me;
    me.id = li.attribute("darktable:mask_id").as_int(0);
    me.type = li.attribute("darktable:mask_type").as_int(0);
    const int nb = li.attribute("darktable:mask_nb").as_int(0);
    auto pts = decode_dt_blob(li.attribute("darktable:mask_points").as_string(""));

    // darktable mask type bits: 1=CIRCLE, 2=PATH, 4=GROUP, 16=GRADIENT, 32=ELLIPSE, 64=BRUSH
    if (me.type & 4) {
      // Group: array of { int formid; int parentid; int state; float opacity; } (16 bytes each)
      for (int i = 0; i < nb && size_t(i + 1) * 16 <= pts.size(); ++i) {
        GroupChildRef ch;
        read_at(pts, size_t(i) * 16 + 0, ch.formid);
        read_at(pts, size_t(i) * 16 + 8, ch.state);
        read_at(pts, size_t(i) * 16 + 12, ch.opacity);
        if (ch.formid != 0) me.children.push_back(ch);
      }
    } else if ((me.type & 32) && pts.size() >= 24) {
      // Ellipse: center[2], radius[2], rotation(deg), border, flags
      MaskShape s;
      s.kind = MaskShapeKind::Ellipse;
      s.form_id = me.id;
      read_at(pts, 0, s.cx);
      read_at(pts, 4, s.cy);
      read_at(pts, 8, s.rx);
      read_at(pts, 12, s.ry);
      float deg = 0.0f;
      read_at(pts, 16, deg);
      s.rotation = xmp_deg_to_rad(deg);
      read_at(pts, 20, s.feather);
      s.rx = std::max(0.002f, s.rx);
      s.ry = std::max(0.002f, s.ry);
      s.feather = std::clamp(s.feather, 0.0f, 1.0f);
      me.shapes.push_back(s);
    } else if ((me.type & 1) && pts.size() >= 16) {
      MaskShape s;
      s.kind = MaskShapeKind::Circle;
      s.form_id = me.id;
      read_at(pts, 0, s.cx);
      read_at(pts, 4, s.cy);
      read_at(pts, 8, s.rx);
      s.ry = s.rx;
      read_at(pts, 12, s.feather);
      s.rx = std::max(0.002f, s.rx);
      s.ry = s.rx;
      s.feather = std::clamp(s.feather, 0.0f, 1.0f);
      me.shapes.push_back(s);
    } else if ((me.type & 16) && pts.size() >= 16) {
      MaskShape s;
      s.kind = MaskShapeKind::Gradient;
      s.form_id = me.id;
      read_at(pts, 0, s.cx);
      read_at(pts, 4, s.cy);
      float deg = 0.0f;
      read_at(pts, 8, deg);
      s.rotation = xmp_deg_to_rad(deg);
      read_at(pts, 12, s.feather);
      s.feather = std::clamp(s.feather, 0.005f, 1.0f);
      me.shapes.push_back(s);
    } else if (((me.type & 2) || (me.type & 64)) && nb > 0 && pts.size() >= 8) {
      MaskShape s;
      s.kind = (me.type & 64) ? MaskShapeKind::Brush : MaskShapeKind::Path;
      s.form_id = me.id;
      const size_t stride = pts.size() / size_t(nb);
      s.feather = 0.04f;
      for (int i = 0; i < nb && size_t(i) * stride + 8 <= pts.size(); ++i) {
        float x = 0.5f, y = 0.5f;
        read_at(pts, size_t(i) * stride + 0, x);
        read_at(pts, size_t(i) * stride + 4, y);
        if (std::isfinite(x) && std::isfinite(y)) {
          s.points.push_back(x);
          s.points.push_back(y);
        }
      }
      if (s.points.size() >= 4) me.shapes.push_back(s);
    }
    // Blazingtable extension attribute: restores the exact shape parameters that
    // the standard mask_points blob cannot represent (brush/path radius, rotation
    // and feather, gradient radii). Absent in stock darktable sidecars, where the
    // reconstructed defaults above remain authoritative.
    const std::string shape_attr = li.attribute("blazingtable:shape_params").as_string("");
    if (!shape_attr.empty()) {
      for (auto& sh : me.shapes) apply_shape_params_attr(shape_attr, sh);
    }
    mask_map[me.id] = std::move(me);
  }

  // Collect latest state per (operation, multi_priority) up to history_end!
  struct HistRow {
    int32_t num = 0;
    std::string op;
    bool enabled = false;
    int32_t modversion = 0;
    std::string params_str;
    std::string multi_name;
    int32_t multi_priority = 0;
    std::string blend_str;
    int32_t blend_ver = 14;
  };
  std::vector<HistRow> rows;
  int32_t seq_idx = 0;
  for (pugi::xml_node li : desc.child("darktable:history").child("rdf:Seq").children("rdf:li")) {
    HistRow r;
    r.num = li.attribute("darktable:num").as_int(seq_idx);
    ++seq_idx;
    if (state.history_end >= 0 && r.num >= state.history_end) continue;
    r.op = li.attribute("darktable:operation").as_string("");
    r.enabled = li.attribute("darktable:enabled").as_int(0) != 0;
    r.modversion = li.attribute("darktable:modversion").as_int(0);
    r.params_str = li.attribute("darktable:params").as_string("");
    r.multi_name = li.attribute("darktable:multi_name").as_string("");
    r.multi_priority = li.attribute("darktable:multi_priority").as_int(0);
    r.blend_str = li.attribute("darktable:blendop_params").as_string("");
    r.blend_ver = li.attribute("darktable:blendop_version").as_int(14);
    rows.push_back(std::move(r));
  }
  std::stable_sort(rows.begin(), rows.end(), [](const HistRow& a, const HistRow& b) {
    return a.num < b.num;
  });

  // Deduplicate history: latest entry for each (op, multi_priority) wins (darktable replay semantics!)
  std::map<std::pair<std::string, int32_t>, HistRow> effective;
  for (const auto& r : rows) {
    effective[{r.op, r.multi_priority}] = r;
  }

  // Keep the raw source of every effective row so import can verify that the
  // declarative encoder reproduces the module byte-for-byte (see
  // dump_xmp_to_edit_ops). Never used as a write source itself.
  for (const auto& [key, r] : effective) {
    OpaqueHistoryEntry sr;
    sr.num = r.num;
    sr.operation = r.op;
    sr.enabled = r.enabled;
    sr.modversion = r.modversion;
    sr.params_blob = r.params_str;
    sr.multi_name = r.multi_name;
    sr.multi_priority = r.multi_priority;
    sr.blendop_params_blob = r.blend_str;
    sr.blendop_version = r.blend_ver;
    state.history_rows.push_back(std::move(sr));
  }

  // Track enabled (op, instance) pairs to verify custom iop_order_list (Trap #4)
  std::set<std::pair<std::string, int32_t>> enabled_instances;
  std::map<int32_t, ExposureParams> exp_map;
  std::map<int32_t, ColorBalanceRGBParams> cb_map;
  std::map<int32_t, RasterFileInstance> rf_map;
  std::map<int32_t, ToneEqualParams> te_map;

  for (const auto& [key, r] : effective) {
    const std::string& op = r.op;
    const bool enabled = r.enabled;

    // Disabled ops are always preserved as opaque (if unknown) and NEVER cause errors!
    if (!is_supported_operation(op, r.modversion)) {
      OpaqueHistoryEntry oe;
      oe.num = r.num;
      oe.operation = op;
      oe.enabled = enabled;
      oe.modversion = r.modversion;
      oe.params_blob = r.params_str;
      oe.multi_name = r.multi_name;
      oe.multi_priority = r.multi_priority;
      oe.blendop_params_blob = r.blend_str;
      oe.blendop_version = r.blend_ver;
      state.opaque_entries.push_back(std::move(oe));

      if (enabled) {
        std::string sev = (opts.unsupported_policy == UnsupportedPolicy::Error) ? "error" :
                          (opts.unsupported_policy == UnsupportedPolicy::Warn)  ? "warning" : "info";
        if (opts.unsupported_policy != UnsupportedPolicy::Ignore) {
          add_diag(state, sev, "UNSUPPORTED_OP", op, r.multi_priority, r.multi_name, r.modversion,
                   "Enabled operation '" + op + "' (modversion=" + std::to_string(r.modversion) +
                   ", instance=" + std::to_string(r.multi_priority) +
                   ") is not implemented in Blazingtable v0.2.0");
        }
      }
      continue;
    }

    if (enabled) {
      enabled_instances.insert({op, r.multi_priority});
    }

    // Baseline modules own raw-pipeline geometry, the demosaic algorithm, the
    // ICC colour in/out profiles and the display transfer curve. Their blobs
    // carry opaque payloads (embedded ICC profiles, raw crops) that no
    // declarative parameter table can express, so the row is ALSO preserved
    // verbatim as a pass-through entry: the native decode below still drives the
    // pipe, and a graph/.xmp round-trip re-emits the exact bytes darktable wrote
    // instead of silently dropping the module.
    if (baseline_passthrough_op(op)) {
      OpaqueHistoryEntry oe;
      oe.num = r.num;
      oe.operation = op;
      oe.enabled = enabled;
      oe.modversion = r.modversion;
      oe.params_blob = r.params_str;
      oe.multi_name = r.multi_name;
      oe.multi_priority = r.multi_priority;
      oe.blendop_params_blob = r.blend_str;
      oe.blendop_version = r.blend_ver;
      state.opaque_entries.push_back(std::move(oe));
      add_diag(state, "info", "XMP_BASELINE_PASSTHROUGH", op, r.multi_priority, r.multi_name, r.modversion,
               "Baseline module '" + op + "' (modversion=" + std::to_string(r.modversion) +
                   ") is applied natively and preserved verbatim in the graph");
    }

    auto b = decode_dt_blob(r.params_str);
    // A non-empty params blob that does not decode (truncated hex, corrupt gz
    // stream, foreign container) used to fall back to darktable's defaults with
    // no trace at all. Baseline rows are exempt: their blobs are re-emitted
    // verbatim, so nothing is lost there. Everything else reports the downgrade.
    if (!r.params_str.empty() && b.empty() && !baseline_passthrough_op(op)) {
      add_diag(state, "warning", "XMP_PARAMS_UNDECODABLE", op, r.multi_priority, r.multi_name,
               r.modversion,
               "Operation '" + op + "' (instance=" + std::to_string(r.multi_priority) +
                   ") has a params blob that does not decode; darktable defaults are used for it");
    }

    if (op == "rawprepare") {
      state.rawprepare.enabled = enabled;
      if (b.size() >= 26) {
        read_at(b, 0, state.rawprepare.crop_left);
        read_at(b, 4, state.rawprepare.crop_top);
        read_at(b, 8, state.rawprepare.crop_right);
        read_at(b, 12, state.rawprepare.crop_bottom);
        uint16_t bl[4] = {};
        uint16_t wh = 0;
        read_at(b, 16, bl[0]);
        read_at(b, 18, bl[1]);
        read_at(b, 20, bl[2]);
        read_at(b, 22, bl[3]);
        read_at(b, 24, wh);
        if (wh > 0) {
          for (int i = 0; i < 4; ++i) state.rawprepare.black[i] = float(bl[i]);
          state.rawprepare.white = float(wh);
          state.rawprepare.override_levels = true;
        }
      }
    } else if (op == "temperature") {
      state.temperature.enabled = enabled;
      if (b.size() >= 16) {
        float red = 1, green = 1, blue = 1, g2 = 1;
        read_at(b, 0, red);
        read_at(b, 4, green);
        read_at(b, 8, blue);
        read_at(b, 12, g2);
        if (b.size() >= 20) read_at(b, 16, state.temperature.preset);
        if (red > 0.01f && green > 0.01f && blue > 0.01f) {
          state.temperature.mul[0] = red / green;
          state.temperature.mul[1] = 1.0f;
          state.temperature.mul[2] = blue / green;
          state.temperature.mul[3] = (g2 > 0.01f) ? (g2 / green) : 1.0f;
          state.temperature.override_wb = true;
        }
      }
    } else if (op == "rasterfile") {
      RasterFileInstance rf;
      rf.enabled = enabled;
      rf.multi_priority = r.multi_priority;
      rf.multi_name = r.multi_name;
      if (b.size() >= 4) read_at(b, 0, rf.mode);
      if (b.size() >= 4100) {
        rf.path = read_cstr(b, 4, 2048);
        rf.file = read_cstr(b, 2052, 2048);
      }
      if (b.size() >= 4180) {
        rf.entry = read_cstr(b, 4100, 64);
      }
      rf_map[r.multi_priority] = rf;
      if (enabled) {
        std::string full_path = resolve_raster_path(rf, opts);
        if (full_path.empty() || !std::filesystem::exists(full_path)) {
          add_diag(state, "error", "MISSING_RASTER_FILE", op, r.multi_priority, r.multi_name,
                   r.modversion, "External raster mask file not found: '" + full_path + "'");
        } else if (opts.expected_sensor_w > 0 && opts.expected_sensor_h > 0) {
          uint32_t rw = 0, rh = 0;
          std::string perr;
          if (!probe_raster_mask_dims(full_path, rw, rh, perr)) {
            add_diag(state, "error", "INVALID_RASTER_FILE", op, r.multi_priority, r.multi_name,
                     r.modversion, perr);
          } else if (rw != opts.expected_sensor_w || rh != opts.expected_sensor_h) {
            add_diag(state, "error", "RASTER_DIM_MISMATCH", op, r.multi_priority, r.multi_name,
                     r.modversion,
                     "Raster mask dimensions (" + std::to_string(rw) + "x" + std::to_string(rh) +
                     ") do not match sensor/rawprepare dimensions (" +
                     std::to_string(opts.expected_sensor_w) + "x" +
                     std::to_string(opts.expected_sensor_h) + "): " + full_path);
          }
        }
      }
    } else if (op == "highlights") {
      state.highlights.enabled = enabled;
      if (b.size() >= 20) {
        read_at(b, 0, state.highlights.mode);
        read_at(b, 4, state.highlights.blendL);
        read_at(b, 8, state.highlights.blendC);
        read_at(b, 12, state.highlights.strength);
        read_at(b, 16, state.highlights.clip);
      }
    } else if (op == "demosaic") {
      state.demosaic.enabled = enabled;
      if (b.size() >= 12) {
        uint32_t method = 0;
        read_at(b, 8, method);
        state.demosaic.method = (method == 5 || method == 0) ? 0u : 1u;
      }
    } else if (op == "flip") {
      state.flip.enabled = enabled;
      if (b.size() >= 4) {
        read_at(b, 0, state.flip.orientation);
      }
    } else if (op == "crop") {
      state.crop.enabled = enabled;
      if (b.size() >= 16) {
        read_at(b, 0, state.crop.cx);
        read_at(b, 4, state.crop.cy);
        read_at(b, 8, state.crop.cw);
        read_at(b, 12, state.crop.ch);
      }
      if (b.size() >= 24) {
        read_at(b, 16, state.crop.ratio_n);
        read_at(b, 20, state.crop.ratio_d);
      }
    } else if (op == "denoiseprofile") {
      state.denoiseprofile.enabled = enabled;
      if (b.size() >= 20) {
        float radius = 1.0f, nb_str = 1.0f;
        read_at(b, 0, radius);
        read_at(b, 4, nb_str);
        state.denoiseprofile.strength = std::clamp(nb_str, 0.1f, 4.0f);
        state.denoiseprofile.scales = 4;
      }
    } else if (op == "toneequal") {
      ToneEqualParams tep;
      tep.enabled = enabled;
      tep.multi_priority = r.multi_priority;
      tep.multi_name = r.multi_name;
      if (b.size() >= 36) {
        for (int i = 0; i < 9; ++i) read_at(b, size_t(i) * 4, tep.ev[i]);
      }
      if (b.size() >= 72) {
        read_at(b, 40, tep.smoothing);
        read_at(b, 44, tep.feathering);
        read_at(b, 52, tep.contrast_boost);
        read_at(b, 56, tep.exposure_boost);
      }
      if (enabled) {
        decode_blendop_full(r.blend_str, mask_map, op, r.multi_priority, r.multi_name,
                            r.modversion, tep.mask, state);
      }
      te_map[r.multi_priority] = tep;
      state.toneequal = tep;
    } else if (op == "exposure") {
      ExposureParams ep;
      ep.enabled = enabled;
      ep.multi_priority = r.multi_priority;
      ep.multi_name = r.multi_name;
      if (b.size() >= 12) {
        read_at(b, 0, ep.mode);
        read_at(b, 4, ep.black);
        read_at(b, 8, ep.ev);
      }
      if (b.size() >= 28) {
        read_at(b, 12, ep.deflicker_percentile);
        read_at(b, 16, ep.deflicker_target_level);
        int32_t cb = 0, ch = 1;
        read_at(b, 20, cb);
        read_at(b, 24, ch);
        ep.compensate_exposure_bias = (cb != 0);
        ep.compensate_hilite_pres = (ch != 0);
      }
      if (enabled) {
        decode_blendop_full(r.blend_str, mask_map, op, r.multi_priority, r.multi_name,
                            r.modversion, ep.mask, state);
      }
      exp_map[r.multi_priority] = ep;
    } else if (op == "channelmixerrgb") {
      state.channelmixerrgb.enabled = enabled;
      state.channelmixerrgb.multi_priority = r.multi_priority;
      state.channelmixerrgb.multi_name = r.multi_name;
      if (b.size() >= 48) {
        for (int i = 0; i < 4; ++i) read_at(b, size_t(i) * 4, state.channelmixerrgb.red[i]);
        for (int i = 0; i < 4; ++i) read_at(b, 16 + size_t(i) * 4, state.channelmixerrgb.green[i]);
        for (int i = 0; i < 4; ++i) read_at(b, 32 + size_t(i) * 4, state.channelmixerrgb.blue[i]);
        state.channelmixerrgb.matrix[0] = state.channelmixerrgb.red[0];
        state.channelmixerrgb.matrix[1] = state.channelmixerrgb.red[1];
        state.channelmixerrgb.matrix[2] = state.channelmixerrgb.red[2];
        state.channelmixerrgb.matrix[3] = state.channelmixerrgb.green[0];
        state.channelmixerrgb.matrix[4] = state.channelmixerrgb.green[1];
        state.channelmixerrgb.matrix[5] = state.channelmixerrgb.green[2];
        state.channelmixerrgb.matrix[6] = state.channelmixerrgb.blue[0];
        state.channelmixerrgb.matrix[7] = state.channelmixerrgb.blue[1];
        state.channelmixerrgb.matrix[8] = state.channelmixerrgb.blue[2];
      }
      if (b.size() >= 96) {
        for (int i = 0; i < 4; ++i) read_at(b, 48 + size_t(i) * 4, state.channelmixerrgb.saturation_ch[i]);
        for (int i = 0; i < 4; ++i) read_at(b, 64 + size_t(i) * 4, state.channelmixerrgb.lightness_ch[i]);
        for (int i = 0; i < 4; ++i) read_at(b, 80 + size_t(i) * 4, state.channelmixerrgb.grey_ch[i]);
      }
      if (b.size() >= 156) {
        read_at(b, 120, state.channelmixerrgb.illuminant);
        read_at(b, 132, state.channelmixerrgb.adaptation);
        read_at(b, 136, state.channelmixerrgb.x);
        read_at(b, 140, state.channelmixerrgb.y);
        read_at(b, 144, state.channelmixerrgb.temperature);
        read_at(b, 148, state.channelmixerrgb.gamut);
        int32_t cl = 1;
        read_at(b, 152, cl);
        state.channelmixerrgb.clip = (cl != 0);
      }
      if (b.size() >= 160) read_at(b, 156, state.channelmixerrgb.version);
      if (enabled) {
        decode_blendop_full(r.blend_str, mask_map, op, r.multi_priority, r.multi_name,
                            r.modversion, state.channelmixerrgb.mask, state);
      }
    } else if (op == "diffuse") {
      state.diffuse.enabled = enabled;
      state.diffuse.multi_priority = r.multi_priority;
      state.diffuse.multi_name = r.multi_name;
      if (b.size() >= 60) {
        read_at(b, 0, state.diffuse.iterations);
        read_at(b, 4, state.diffuse.sharpness);
        read_at(b, 8, state.diffuse.radius);
        state.diffuse.iterations = std::clamp(state.diffuse.iterations, 1, 32);
        state.diffuse.radius = std::clamp(state.diffuse.radius, 1, 16);
      }
      if (enabled) {
        decode_blendop_full(r.blend_str, mask_map, op, r.multi_priority, r.multi_name,
                            r.modversion, state.diffuse.mask, state);
      }
    } else if (op == "atrous") {
      state.atrous.enabled = enabled;
      if (enabled) {
        decode_blendop_full(r.blend_str, mask_map, op, r.multi_priority, r.multi_name,
                            r.modversion, state.atrous.mask, state);
      }
    } else if (op == "colorequal") {
      state.colorequal.enabled = enabled;
      state.colorequal.multi_priority = r.multi_priority;
      state.colorequal.multi_name = r.multi_name;
      if (b.size() >= 128) {
        read_at(b, 0, state.colorequal.threshold);
        read_at(b, 4, state.colorequal.smoothing_hue);
        read_at(b, 8, state.colorequal.contrast);
        read_at(b, 12, state.colorequal.white_level);
        read_at(b, 16, state.colorequal.chroma_size);
        read_at(b, 20, state.colorequal.param_size);
        int32_t uf = 1;
        read_at(b, 24, uf);
        state.colorequal.use_filter = (uf != 0);
        for (int i = 0; i < 8; ++i) read_at(b, 28 + size_t(i) * 4, state.colorequal.sat[i]);
        for (int i = 0; i < 8; ++i) read_at(b, 60 + size_t(i) * 4, state.colorequal.hue[i]);
        for (int i = 0; i < 8; ++i) read_at(b, 92 + size_t(i) * 4, state.colorequal.bright[i]);
        read_at(b, 124, state.colorequal.hue_shift);
      }
      if (enabled) {
        decode_blendop_full(r.blend_str, mask_map, op, r.multi_priority, r.multi_name,
                            r.modversion, state.colorequal.mask, state);
      }
    } else if (op == "colorbalancergb") {
      ColorBalanceRGBParams cb;
      cb.enabled = enabled;
      cb.multi_priority = r.multi_priority;
      cb.multi_name = r.multi_name;
      if (b.size() >= 128) {
        read_at(b, 0, cb.shadows_Y);
        read_at(b, 4, cb.shadows_C);
        read_at(b, 8, cb.shadows_H);
        read_at(b, 12, cb.midtones_Y);
        read_at(b, 16, cb.midtones_C);
        read_at(b, 20, cb.midtones_H);
        read_at(b, 24, cb.highlights_Y);
        read_at(b, 28, cb.highlights_C);
        read_at(b, 32, cb.highlights_H);
        read_at(b, 36, cb.global_Y);
        read_at(b, 40, cb.global_C);
        read_at(b, 44, cb.global_H);
        read_at(b, 48, cb.shadows_weight);
        read_at(b, 52, cb.white_fulcrum);
        read_at(b, 56, cb.highlights_weight);
        read_at(b, 60, cb.chroma_shadows);
        read_at(b, 64, cb.chroma_highlights);
        read_at(b, 68, cb.chroma_global);
        read_at(b, 72, cb.chroma_midtones);
        read_at(b, 76, cb.saturation_global);
        read_at(b, 80, cb.saturation_highlights);
        read_at(b, 84, cb.saturation_midtones);
        read_at(b, 88, cb.saturation_shadows);
        read_at(b, 92, cb.hue_angle);
        read_at(b, 96, cb.brilliance_global);
        read_at(b, 100, cb.brilliance_highlights);
        read_at(b, 104, cb.brilliance_midtones);
        read_at(b, 108, cb.brilliance_shadows);
        read_at(b, 112, cb.mask_grey_fulcrum);
        read_at(b, 116, cb.vibrance);
        read_at(b, 120, cb.grey_fulcrum);
        read_at(b, 124, cb.contrast);
        if (b.size() >= 132) read_at(b, 128, cb.saturation_formula);
      }
      if (enabled) {
        decode_blendop_full(r.blend_str, mask_map, op, r.multi_priority, r.multi_name,
                            r.modversion, cb.mask, state);
      }
      cb_map[r.multi_priority] = cb;
    } else if (op == "filmicrgb") {
      state.filmicrgb.enabled = enabled;
      if (b.size() >= 36) {
        read_at(b, 0, state.filmicrgb.grey_source);
        read_at(b, 4, state.filmicrgb.black_ev);
        read_at(b, 8, state.filmicrgb.white_ev);
        read_at(b, 20, state.filmicrgb.contrast);
        read_at(b, 24, state.filmicrgb.latitude);
        read_at(b, 32, state.filmicrgb.saturation);
      }
    } else if (op == "sigmoid") {
      state.sigmoid.enabled = enabled;
      if (b.size() >= 56) {
        read_at(b, 0, state.sigmoid.middle_grey_contrast);
        read_at(b, 4, state.sigmoid.contrast_skewness);
        read_at(b, 8, state.sigmoid.display_white_target);
        read_at(b, 12, state.sigmoid.display_black_target);
        read_at(b, 16, state.sigmoid.color_processing);
        read_at(b, 20, state.sigmoid.hue_preservation);
        read_at(b, 24, state.sigmoid.red_inset);
        read_at(b, 28, state.sigmoid.red_rotation);
        read_at(b, 32, state.sigmoid.green_inset);
        read_at(b, 36, state.sigmoid.green_rotation);
        read_at(b, 40, state.sigmoid.blue_inset);
        read_at(b, 44, state.sigmoid.blue_rotation);
        read_at(b, 48, state.sigmoid.purity);
        read_at(b, 52, state.sigmoid.base_primaries);
      }
      if (b.size() >= 60) {
        int32_t wtf = 0;
        read_at(b, 56, wtf);
        state.sigmoid.white_target_from_output = (wtf != 0);
      }
    } else if (op == "agx") {
      state.agx.enabled = enabled;
      if (b.size() >= 144) {
        read_at(b, 0, state.agx.look_lift);
        read_at(b, 4, state.agx.look_slope);
        read_at(b, 8, state.agx.look_brightness);
        read_at(b, 12, state.agx.look_saturation);
        read_at(b, 16, state.agx.look_original_hue_mix_ratio);
        read_at(b, 20, state.agx.range_black_relative_ev);
        read_at(b, 24, state.agx.range_white_relative_ev);
        read_at(b, 28, state.agx.dynamic_range_scaling);
        read_at(b, 32, state.agx.curve_pivot_x);
        read_at(b, 36, state.agx.curve_pivot_y_linear_output);
        read_at(b, 40, state.agx.curve_contrast_around_pivot);
        read_at(b, 44, state.agx.curve_linear_ratio_below_pivot);
        read_at(b, 48, state.agx.curve_linear_ratio_above_pivot);
        read_at(b, 52, state.agx.curve_toe_power);
        read_at(b, 56, state.agx.curve_shoulder_power);
        read_at(b, 60, state.agx.curve_gamma);
        int32_t ag = 0;
        read_at(b, 64, ag);
        state.agx.auto_gamma = (ag != 0);
        read_at(b, 68, state.agx.curve_target_display_black_ratio);
        read_at(b, 72, state.agx.curve_target_display_white_ratio);
        read_at(b, 76, state.agx.base_primaries);
        int32_t dp = 0;
        read_at(b, 80, dp);
        state.agx.disable_primaries_adjustments = (dp != 0);
        read_at(b, 84, state.agx.red_inset);
        read_at(b, 88, state.agx.red_rotation);
        read_at(b, 92, state.agx.green_inset);
        read_at(b, 96, state.agx.green_rotation);
        read_at(b, 100, state.agx.blue_inset);
        read_at(b, 104, state.agx.blue_rotation);
        read_at(b, 108, state.agx.master_outset_ratio);
        read_at(b, 112, state.agx.master_unrotation_ratio);
        read_at(b, 116, state.agx.red_outset);
        read_at(b, 120, state.agx.red_unrotation);
        read_at(b, 124, state.agx.green_outset);
        read_at(b, 128, state.agx.green_unrotation);
        read_at(b, 132, state.agx.blue_outset);
        read_at(b, 136, state.agx.blue_unrotation);
        int32_t crp = 0;
        read_at(b, 140, crp);
        state.agx.completely_reverse_primaries = (crp != 0);
        if (b.size() >= 152) {
          int32_t two = 0;
          read_at(b, 144, two);
          state.agx.target_white_from_output = (two != 0);
          read_at(b, 148, state.agx.hdr_purity);
        }
      }
    } else if (op == "hotpixels") {
      state.hotpixels.enabled = enabled;
      if (b.size() >= 8) { read_at(b, 0, state.hotpixels.strength); read_at(b, 4, state.hotpixels.threshold); }
    } else if (op == "rawdenoise") {
      state.rawdenoise.enabled = enabled;
      if (b.size() >= 4) read_at(b, 0, state.rawdenoise.threshold);
    } else if (op == "cacorrect") {
      state.cacorrect.enabled = enabled;
    } else if (op == "cacorrectrgb") {
      state.cacorrectrgb.enabled = enabled;
      if (b.size() >= 12) { read_at(b, 0, state.cacorrectrgb.guide_channel); read_at(b, 4, state.cacorrectrgb.radius); read_at(b, 8, state.cacorrectrgb.strength); }
    } else if (op == "ashift") {
      state.ashift.enabled = enabled;
      if (b.size() >= 16) { read_at(b, 0, state.ashift.rotation); read_at(b, 4, state.ashift.lensshift_v); read_at(b, 8, state.ashift.lensshift_h); read_at(b, 12, state.ashift.shear); }
    } else if (op == "lens") {
      state.lens.enabled = enabled;
      if (b.size() >= 20) { read_at(b, 0, state.lens.k1); read_at(b, 4, state.lens.k2); read_at(b, 8, state.lens.tca_r); read_at(b, 12, state.lens.tca_b); read_at(b, 16, state.lens.vignette_corr); }
      if (r.modversion == 1 && b.size() >= 24) read_at(b, 20, state.lens.lens_sharpness);
      if (r.modversion == 1 && b.size() >= 28) {
        int32_t al = 0;
        read_at(b, 24, al);
        state.lens.auto_lens = al != 0;
      }
    } else if (op == "scalepixels") {
      state.scalepixels.enabled = enabled;
      if (b.size() >= 4) read_at(b, 0, state.scalepixels.pixel_aspect_ratio);
    } else if (op == "hazeremoval") {
      state.hazeremoval.enabled = enabled;
      if (b.size() >= 8) { read_at(b, 0, state.hazeremoval.strength); read_at(b, 4, state.hazeremoval.distance); }
    } else if (op == "primaries") {
      state.primaries.enabled = enabled;
      if (b.size() >= 32) {
        read_at(b, 0, state.primaries.achromatic_tint_hue);
        read_at(b, 4, state.primaries.achromatic_tint_purity);
        read_at(b, 8, state.primaries.red_hue);
        read_at(b, 12, state.primaries.red_purity);
        read_at(b, 16, state.primaries.green_hue);
        read_at(b, 20, state.primaries.green_purity);
        read_at(b, 24, state.primaries.blue_hue);
        read_at(b, 28, state.primaries.blue_purity);
      }
      if (enabled) decode_blendop_full(r.blend_str, mask_map, op, r.multi_priority, r.multi_name, r.modversion, state.primaries.mask, state);
    } else if (op == "rgblevels") {
      state.rgblevels.enabled = enabled;
      if (b.size() >= 44) {
        read_at(b, 0, state.rgblevels.autoscale);
        for (int c = 0; c < 3; ++c)
          for (int k = 0; k < 3; ++k)
            read_at(b, 8 + size_t(c * 3 + k) * 4, state.rgblevels.levels[c][k]);
      }
      if (enabled) decode_blendop_full(r.blend_str, mask_map, op, r.multi_priority, r.multi_name, r.modversion, state.rgblevels.mask, state);
    } else if (op == "rgbcurve") {
      state.rgbcurve.enabled = enabled;
    } else if (op == "satcurvergb") {
      state.satcurvergb.enabled = enabled;
    } else if (op == "colorharmonizer") {
      state.colorharmonizer.enabled = enabled;
      if (b.size() >= 16) {
        read_at(b, 0, state.colorharmonizer.rule);
        read_at(b, 4, state.colorharmonizer.anchor_hue);
        read_at(b, 8, state.colorharmonizer.pull_strength);
        read_at(b, 12, state.colorharmonizer.neutral_protection);
      }
    } else if (op == "contrastntexture") {
      state.contrastntexture.enabled = enabled;
      if (b.size() >= 20) {
        read_at(b, 0, state.contrastntexture.gain_coarse);
        read_at(b, 4, state.contrastntexture.gain_medium);
        read_at(b, 8, state.contrastntexture.gain_fine);
        read_at(b, 16, state.contrastntexture.halo_control);
      }
    } else if (op == "lut3d") {
      state.lut3d.enabled = enabled;
      if (b.size() >= 520) {
        state.lut3d.filepath = read_cstr(b, 0, 512);
        read_at(b, 512, state.lut3d.colorspace);
        read_at(b, 516, state.lut3d.interpolation);
      }
      if (enabled && !state.lut3d.filepath.empty() && !std::filesystem::exists(state.lut3d.filepath)) {
        add_diag(state, "error", "MISSING_LUT3D_FILE", op, r.multi_priority, r.multi_name, r.modversion,
                 "3D LUT (.cube) file not found: '" + state.lut3d.filepath + "'");
      }
      if (enabled) decode_blendop_full(r.blend_str, mask_map, op, r.multi_priority, r.multi_name, r.modversion, state.lut3d.mask, state);
    } else if (op == "negadoctor") {
      state.negadoctor.enabled = enabled;
      if (b.size() >= 68) {
        read_at(b, 0, state.negadoctor.film_stock);
        for (int i = 0; i < 4; ++i) read_at(b, 4 + size_t(i) * 4, state.negadoctor.dmin[i]);
        for (int i = 0; i < 4; ++i) read_at(b, 20 + size_t(i) * 4, state.negadoctor.wb_high[i]);
        for (int i = 0; i < 4; ++i) read_at(b, 36 + size_t(i) * 4, state.negadoctor.offset[i]);
        read_at(b, 52, state.negadoctor.dmax);
        read_at(b, 56, state.negadoctor.black);
        read_at(b, 60, state.negadoctor.gamma);
        read_at(b, 64, state.negadoctor.soft_clip);
      }
    } else if (op == "spektrafilm") {
      state.spektrafilm.enabled = enabled;
      if (b.size() >= 8) { read_at(b, 0, state.spektrafilm.contrast); read_at(b, 4, state.spektrafilm.saturation); }
    } else if (op == "monochrome") {
      state.monochrome.enabled = enabled;
      if (b.size() >= 16) { read_at(b, 0, state.monochrome.a); read_at(b, 4, state.monochrome.b); read_at(b, 8, state.monochrome.size); read_at(b, 12, state.monochrome.highlights); }
    } else if (op == "colorcontrast") {
      state.colorcontrast.enabled = enabled;
      if (b.size() >= 16) { read_at(b, 0, state.colorcontrast.a_steepness); read_at(b, 4, state.colorcontrast.a_offset); read_at(b, 8, state.colorcontrast.b_steepness); read_at(b, 12, state.colorcontrast.b_offset); }
    } else if (op == "colorcorrection") {
      state.colorcorrection.enabled = enabled;
      if (b.size() >= 20) { read_at(b, 0, state.colorcorrection.hia); read_at(b, 4, state.colorcorrection.hib); read_at(b, 8, state.colorcorrection.loa); read_at(b, 12, state.colorcorrection.lob); read_at(b, 16, state.colorcorrection.saturation); }
    } else if (op == "splittoning") {
      state.splittoning.enabled = enabled;
      if (b.size() >= 24) { read_at(b, 0, state.splittoning.shadow_hue); read_at(b, 4, state.splittoning.shadow_saturation); read_at(b, 8, state.splittoning.highlight_hue); read_at(b, 12, state.splittoning.highlight_saturation); read_at(b, 16, state.splittoning.balance); read_at(b, 20, state.splittoning.compress); }
    } else if (op == "graduatednd") {
      state.graduatednd.enabled = enabled;
      if (b.size() >= 24) { read_at(b, 0, state.graduatednd.density); read_at(b, 4, state.graduatednd.hardness); read_at(b, 8, state.graduatednd.rotation); read_at(b, 12, state.graduatednd.offset); read_at(b, 16, state.graduatednd.hue); read_at(b, 20, state.graduatednd.saturation); }
    } else if (op == "vignette") {
      state.vignette.enabled = enabled;
      if (b.size() >= 28) { read_at(b, 0, state.vignette.scale); read_at(b, 4, state.vignette.falloff_scale); read_at(b, 8, state.vignette.brightness); read_at(b, 12, state.vignette.saturation); read_at(b, 16, state.vignette.cx); read_at(b, 20, state.vignette.cy); }
      if (b.size() >= 32) read_at(b, 28, state.vignette.ratio);
    } else if (op == "blurs") {
      state.blurs.enabled = enabled;
      if (b.size() >= 8) { read_at(b, 0, state.blurs.type); read_at(b, 4, state.blurs.radius); }
      if (b.size() >= 12) read_at(b, 8, state.blurs.angle);
    } else if (op == "grain") {
      state.grain.enabled = enabled;
      if (b.size() >= 16) { read_at(b, 4, state.grain.scale); read_at(b, 8, state.grain.strength); read_at(b, 12, state.grain.midtones_bias); }
    } else if (op == "bilat") {
      state.bilat.enabled = enabled;
      if (b.size() >= 20) { read_at(b, 0, state.bilat.mode); read_at(b, 4, state.bilat.sigma_r); read_at(b, 8, state.bilat.sigma_s); read_at(b, 12, state.bilat.detail); read_at(b, 16, state.bilat.midtone); }
    } else if (op == "nlmeans") {
      state.nlmeans.enabled = enabled;
      if (b.size() >= 16) { read_at(b, 0, state.nlmeans.radius); read_at(b, 4, state.nlmeans.strength); read_at(b, 8, state.nlmeans.luma); read_at(b, 12, state.nlmeans.chroma); }
    } else if (op == "sharpen") {
      state.sharpen.enabled = enabled;
      if (b.size() >= 12) { read_at(b, 0, state.sharpen.radius); read_at(b, 4, state.sharpen.amount); read_at(b, 8, state.sharpen.threshold); }
    } else if (op == "highpass") {
      state.highpass.enabled = enabled;
      if (b.size() >= 8) { read_at(b, 0, state.highpass.sharpness); read_at(b, 4, state.highpass.contrast); }
    } else if (op == "lowpass") {
      state.lowpass.enabled = enabled;
      if (b.size() >= 20) { read_at(b, 4, state.lowpass.radius); read_at(b, 8, state.lowpass.contrast); read_at(b, 12, state.lowpass.brightness); read_at(b, 16, state.lowpass.saturation); }
    } else if (op == "soften") {
      state.soften.enabled = enabled;
      if (b.size() >= 16) { read_at(b, 0, state.soften.size); read_at(b, 4, state.soften.saturation); read_at(b, 8, state.soften.brightness); read_at(b, 12, state.soften.amount); }
    } else if (op == "censorize") {
      state.censorize.enabled = enabled;
      if (b.size() >= 16) { read_at(b, 0, state.censorize.radius_1); read_at(b, 4, state.censorize.pixelate); read_at(b, 8, state.censorize.radius_2); read_at(b, 12, state.censorize.noise); }
      if (enabled) decode_blendop_full(r.blend_str, mask_map, op, r.multi_priority, r.multi_name, r.modversion, state.censorize.mask, state);
    } else if (op == "borders") {
      state.borders.enabled = enabled;
      if (b.size() >= 24) { read_at(b, 0, state.borders.color[0]); read_at(b, 4, state.borders.color[1]); read_at(b, 8, state.borders.color[2]); read_at(b, 20, state.borders.size); }
    } else if (op == "enlargecanvas") {
      state.enlargecanvas.enabled = enabled;
      if (b.size() >= 16) { read_at(b, 0, state.enlargecanvas.percent_left); read_at(b, 4, state.enlargecanvas.percent_right); read_at(b, 8, state.enlargecanvas.percent_top); read_at(b, 12, state.enlargecanvas.percent_bottom); }
    } else if (op == "dither") {
      state.dither.enabled = enabled;
      if (b.size() >= 4) read_at(b, 0, state.dither.dither_type);
    } else if (op == "tonecurve" || op == "colorzones" || op == "retouch" || op == "liquify" || op == "overlay" || op == "watermark") {
      if (enabled) {
        const std::string sev = (opts.unsupported_policy == UnsupportedPolicy::Error) ? "error" :
                                (opts.unsupported_policy == UnsupportedPolicy::Warn) ? "warning" : "info";
        if (opts.unsupported_policy != UnsupportedPolicy::Ignore) {
          add_diag(state, sev, "UNSUPPORTED_OP", op, r.multi_priority, r.multi_name, r.modversion,
                   "Enabled operation '" + op + "' is recognized but its pixel pipeline is not implemented; refusing silent success");
        }
      }
      if (op == "tonecurve") state.tonecurve.enabled = enabled;
      else if (op == "colorzones") state.colorzones.enabled = enabled;
      else if (op == "retouch") state.retouch.enabled = enabled;
      else if (op == "liquify") state.liquify.enabled = enabled;
      else if (op == "overlay") state.overlay.enabled = enabled;
      else if (op == "watermark") state.watermark.enabled = enabled;
    } else if (op == "colorout") {
      if (b.size() >= 4) {
        int32_t cs_type = 2;  // DT_COLORSPACE_SRGB
        read_at(b, 0, cs_type);
        // darktable dt_colorspaces_color_profile_type_t:
        // 2=SRGB, 3=ADOBERGB, 4=LIN_REC709, 5=LIN_REC2020, 12=DISPLAY_P3
        if (cs_type == 12) {
          state.colorout.color_space = OutputColorSpace::DisplayP3;
          state.colorout.display_p3 = true;
        } else if (cs_type == 3) {
          state.colorout.color_space = OutputColorSpace::AdobeRGB;
          state.colorout.display_p3 = false;
        } else if (cs_type == 5) {
          state.colorout.color_space = OutputColorSpace::Rec2020;
          state.colorout.display_p3 = false;
        } else {
          state.colorout.color_space = OutputColorSpace::SRGB;
          state.colorout.display_p3 = false;
        }
      }
    }
  }

  // Populate multi-instance vectors in deterministic multi_priority order (0, 1, 2, ...)
  for (auto& [prio, ep] : exp_map) {
    if (ep.enabled) state.exposure_instances.push_back(ep);
  }
  if (!state.exposure_instances.empty()) {
    state.exposure = state.exposure_instances.front();
  } else if (exp_map.count(0)) {
    state.exposure = exp_map[0];
  }

  for (auto& [prio, cb] : cb_map) {
    if (cb.enabled) state.colorbalancergb_instances.push_back(cb);
  }
  if (!state.colorbalancergb_instances.empty()) {
    state.colorbalancergb = state.colorbalancergb_instances.front();
  } else if (cb_map.count(0)) {
    state.colorbalancergb = cb_map[0];
  }

  for (auto& [prio, rf] : rf_map) {
    if (rf.enabled) state.rasterfiles.push_back(rf);
  }

  for (auto& [prio, te] : te_map) {
    if (te.enabled) state.toneequal_instances.push_back(te);
  }
  if (!state.toneequal_instances.empty()) {
    state.toneequal = state.toneequal_instances.front();
  } else if (te_map.count(0)) {
    state.toneequal = te_map[0];
  }

  // Trap #4: Custom iop_order_version="0" -> EVERY enabled multi-instance (or custom op)
  // MUST be present in darktable:iop_order_list, otherwise darktable silently drops it!
  if (state.iop_order_version == 0 && !state.iop_order_list.empty()) {
    std::set<std::pair<std::string, int32_t>> listed;
    for (const auto& oe : state.iop_order_list) {
      listed.insert({oe.operation, oe.instance});
    }
    for (const auto& ei : enabled_instances) {
      if (listed.find(ei) == listed.end()) {
        add_diag(state, "error", "MISSING_IOP_ORDER_ENTRY", ei.first, ei.second, "", 0,
                 "Custom iop_order_version=0 omits enabled instance '" + ei.first + ":" +
                 std::to_string(ei.second) + "' from darktable:iop_order_list");
      }
    }
  }

  // Check if any error diagnostics were recorded
  for (const auto& d : state.diagnostics) {
    if (d.severity == "error") {
      err = "[" + d.code + "] " + d.message;
      return false;
    }
  }
  return true;
}

bool parse_darktable_xmp(const std::string& xmp_path,
                         PipeState& state,
                         std::string& err,
                         const XmpParseOptions& opts) {
  pugi::xml_document doc;
  pugi::xml_parse_result res = doc.load_file(xmp_path.c_str());
  if (!res) {
    err = std::string("XMP parse failed: ") + res.description();
    add_diag(state, "error", "XMP_XML_PARSE", "", 0, "", 0, err);
    return false;
  }
  XmpParseOptions local_opts = opts;
  if (local_opts.base_dir.empty()) {
    local_opts.base_dir = std::filesystem::path(xmp_path).parent_path().string();
  }
  return parse_xmp_doc(doc, state, err, local_opts);
}

bool parse_darktable_xmp_string(const std::string& xml_content,
                                PipeState& state,
                                std::string& err,
                                const XmpParseOptions& opts) {
  pugi::xml_document doc;
  pugi::xml_parse_result res = doc.load_string(xml_content.c_str());
  if (!res) {
    err = std::string("XMP parse failed: ") + res.description();
    add_diag(state, "error", "XMP_XML_PARSE", "", 0, "", 0, err);
    return false;
  }
  return parse_xmp_doc(doc, state, err, opts);
}

}  // namespace bt
