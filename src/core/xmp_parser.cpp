#include "core/xmp_parser.h"
#include <pugixml.hpp>
#include <zlib.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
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

static std::vector<uint8_t> decode_dt_blob(const std::string& input) {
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
  // Hex encoding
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

template <typename T>
static bool read_at(const std::vector<uint8_t>& b, size_t off, T& dst) {
  if (off + sizeof(T) > b.size()) return false;
  std::memcpy(&dst, b.data() + off, sizeof(T));
  return true;
}

struct ParsedMaskEntry {
  int32_t id = 0;
  int32_t type = 0;
  std::vector<MaskShape> shapes;
  std::vector<int32_t> child_ids;
};

static void decode_blendop(const std::string& blob_str,
                           const std::unordered_map<int32_t, ParsedMaskEntry>& masks,
                           ModuleMask& out) {
  auto b = decode_dt_blob(blob_str);
  if (b.size() < 28) return;
  uint32_t mask_mode = 0;
  float opacity = 100.0f;
  int32_t mask_id = 0;
  // Exact darktable dt_develop_blend_params_t layout (src/develop/blend.h:180):
  // 0: mask_mode, 4: blend_cst, 8: blend_mode, 12: blend_parameter, 16: opacity, 20: mask_combine, 24: mask_id
  read_at(b, 0, mask_mode);
  read_at(b, 16, opacity);
  read_at(b, 24, mask_id);
  if (mask_mode == 0) return;
  out.opacity = std::clamp(opacity / 100.0f, 0.0f, 1.0f);
  if ((mask_mode & 2u) && mask_id != 0) {
    auto it = masks.find(mask_id);
    if (it != masks.end()) {
      out.enabled = true;
      for (const auto& s : it->second.shapes) out.shapes.push_back(s);
      for (int32_t cid : it->second.child_ids) {
        auto cit = masks.find(cid);
        if (cit != masks.end()) {
          for (const auto& s : cit->second.shapes) out.shapes.push_back(s);
        }
      }
    }
  }
  if (mask_mode & 4u) {
    out.enabled = true;
    out.parametric.enabled = true;
  }
}

}  // namespace

bool parse_darktable_xmp(const std::string& xmp_path,
                         PipeState& state,
                         std::string& err) {
  pugi::xml_document doc;
  pugi::xml_parse_result res = doc.load_file(xmp_path.c_str());
  if (!res) {
    err = std::string("XMP parse failed: ") + res.description();
    return false;
  }

  // Reset optional modules before replaying XMP history
  state.denoiseprofile.enabled = false;
  state.toneequal.enabled = false;
  state.diffuse.enabled = false;
  state.atrous.enabled = false;
  state.channelmixerrgb.enabled = false;
  state.colorbalancergb.enabled = false;
  state.filmicrgb.enabled = false;
  state.agx.enabled = false;

  pugi::xml_node desc = doc.select_node("//*[local-name()='Description']").node();
  if (!desc) {
    err = "No rdf:Description in XMP";
    return false;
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
        int32_t formid = 0;
        read_at(pts, size_t(i) * 16, formid);
        if (formid != 0) me.child_ids.push_back(formid);
      }
    } else if ((me.type & 32) && pts.size() >= 24) {
      // Ellipse: center[2], radius[2], rotation, border, flags
      MaskShape s;
      s.kind = MaskShapeKind::Ellipse;
      read_at(pts, 0, s.cx);
      read_at(pts, 4, s.cy);
      read_at(pts, 8, s.rx);
      read_at(pts, 12, s.ry);
      float deg = 0.0f;
      read_at(pts, 16, deg);
      s.rotation = deg * 3.14159265f / 180.0f;
      read_at(pts, 20, s.feather);
      s.rx = std::max(0.01f, s.rx);
      s.ry = std::max(0.01f, s.ry);
      s.feather = std::clamp(s.feather, 0.005f, 0.5f);
      me.shapes.push_back(s);
    } else if ((me.type & 1) && pts.size() >= 16) {
      // Circle: center[2], radius, border
      MaskShape s;
      s.kind = MaskShapeKind::Circle;
      read_at(pts, 0, s.cx);
      read_at(pts, 4, s.cy);
      read_at(pts, 8, s.rx);
      s.ry = s.rx;
      read_at(pts, 12, s.feather);
      s.rx = std::max(0.01f, s.rx);
      s.ry = s.rx;
      s.feather = std::clamp(s.feather, 0.005f, 0.5f);
      me.shapes.push_back(s);
    } else if ((me.type & 16) && pts.size() >= 16) {
      // Gradient: anchor[2], rotation, compression
      MaskShape s;
      s.kind = MaskShapeKind::Gradient;
      read_at(pts, 0, s.cx);
      read_at(pts, 4, s.cy);
      float deg = 0.0f;
      read_at(pts, 8, deg);
      s.rotation = deg * 3.14159265f / 180.0f;
      read_at(pts, 12, s.feather);
      s.feather = std::clamp(s.feather, 0.01f, 0.8f);
      me.shapes.push_back(s);
    } else if (((me.type & 2) || (me.type & 64)) && nb > 0 && pts.size() >= 8) {
      // Path or Brush: extract control point (x, y) pairs
      MaskShape s;
      s.kind = (me.type & 64) ? MaskShapeKind::Brush : MaskShapeKind::Path;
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
    mask_map[me.id] = std::move(me);
  }

  // 2. Replay history in order
  for (pugi::xml_node li : desc.child("darktable:history").child("rdf:Seq").children("rdf:li")) {
    const std::string op = li.attribute("darktable:operation").as_string("");
    const bool enabled = li.attribute("darktable:enabled").as_int(0) != 0;
    const std::string params_str = li.attribute("darktable:params").as_string("");
    const std::string blend_str = li.attribute("darktable:blendop_params").as_string("");
    auto b = decode_dt_blob(params_str);

    if (op == "rawprepare") {
      state.rawprepare.enabled = enabled;
      if (enabled && b.size() >= 26) {
        read_at(b, 0, state.rawprepare.crop_left);
        read_at(b, 4, state.rawprepare.crop_top);
        read_at(b, 8, state.rawprepare.crop_right);
        read_at(b, 12, state.rawprepare.crop_bottom);
        uint16_t bl[4], wp = 16383;
        if (read_at(b, 16, bl) && read_at(b, 24, wp) && wp > 0) {
          for (int i = 0; i < 4; ++i) state.rawprepare.black[i] = float(bl[i]);
          state.rawprepare.white = float(wp);
          state.rawprepare.override_levels = true;
        }
      }
    } else if (op == "temperature") {
      state.temperature.enabled = enabled;
      if (enabled && b.size() >= 16) {
        float m[4];
        read_at(b, 0, m);
        if (m[0] > 0.01f && m[1] > 0.01f && m[2] > 0.01f) {
          for (int i = 0; i < 4; ++i) state.temperature.mul[i] = m[i];
          state.temperature.override_wb = true;
        }
      }
    } else if (op == "highlights") {
      state.highlights.enabled = enabled;
    } else if (op == "demosaic") {
      state.demosaic.enabled = enabled;
    } else if (op == "exposure") {
      state.exposure.enabled = enabled;
      if (enabled && b.size() >= 12) {
        read_at(b, 4, state.exposure.black);
        read_at(b, 8, state.exposure.ev);
        decode_blendop(blend_str, mask_map, state.exposure.mask);
      }
    } else if (op == "toneequal") {
      state.toneequal.enabled = enabled;
      if (enabled && b.size() >= 60) {
        for (int i = 0; i < 9; ++i) read_at(b, size_t(i) * 4, state.toneequal.ev[i]);
        read_at(b, 40, state.toneequal.smoothing);
        read_at(b, 44, state.toneequal.feathering);
        read_at(b, 52, state.toneequal.contrast_boost);
        read_at(b, 56, state.toneequal.exposure_boost);
      }
    } else if (op == "denoiseprofile") {
      state.denoiseprofile.enabled = state.denoiseprofile.enabled || enabled;
      if (enabled && b.size() >= 56) {
        read_at(b, 8, state.denoiseprofile.strength);
        read_at(b, 12, state.denoiseprofile.shadows);
        read_at(b, 32, state.denoiseprofile.a);
        read_at(b, 44, state.denoiseprofile.b);
        state.denoiseprofile.strength = std::clamp(state.denoiseprofile.strength, 0.01f, 10.0f);
      }
    } else if (op == "diffuse") {
      state.diffuse.enabled = enabled;
      if (enabled && b.size() >= 56) {
        read_at(b, 0, state.diffuse.iterations);
        read_at(b, 4, state.diffuse.sharpness);
        read_at(b, 8, state.diffuse.radius);
        read_at(b, 12, state.diffuse.regularization);
        read_at(b, 20, state.diffuse.anisotropy);
        read_at(b, 40, state.diffuse.speed);
        state.diffuse.iterations = std::clamp(state.diffuse.iterations, 1, 32);
        decode_blendop(blend_str, mask_map, state.diffuse.mask);
      }
    } else if (op == "atrous") {
      state.atrous.enabled = enabled;
      if (enabled) {
        state.atrous.luma_gain[0] = 1.15f;
        state.atrous.luma_gain[1] = 1.10f;
        state.atrous.luma_gain[2] = 1.05f;
        decode_blendop(blend_str, mask_map, state.atrous.mask);
      }
    } else if (op == "channelmixerrgb") {
      state.channelmixerrgb.enabled = enabled;
      if (enabled && b.size() >= 48) {
        float r[4], g[4], bl[4];
        read_at(b, 0, r);
        read_at(b, 16, g);
        read_at(b, 32, bl);
        state.channelmixerrgb.matrix[0] = r[0]; state.channelmixerrgb.matrix[1] = r[1]; state.channelmixerrgb.matrix[2] = r[2];
        state.channelmixerrgb.matrix[3] = g[0]; state.channelmixerrgb.matrix[4] = g[1]; state.channelmixerrgb.matrix[5] = g[2];
        state.channelmixerrgb.matrix[6] = bl[0]; state.channelmixerrgb.matrix[7] = bl[1]; state.channelmixerrgb.matrix[8] = bl[2];
      }
    } else if (op == "colorbalancergb") {
      state.colorbalancergb.enabled = enabled;
      if (enabled && b.size() >= 48) {
        read_at(b, 0, state.colorbalancergb.shadows_Y);
        read_at(b, 12, state.colorbalancergb.midtones_Y);
        read_at(b, 24, state.colorbalancergb.highlights_Y);
        read_at(b, 36, state.colorbalancergb.global_Y);
        if (b.size() >= 84) {
          read_at(b, 56, state.colorbalancergb.chroma_global);
          read_at(b, 60, state.colorbalancergb.vibrance);
          read_at(b, 64, state.colorbalancergb.contrast);
          read_at(b, 68, state.colorbalancergb.saturation_global);
        }
        decode_blendop(blend_str, mask_map, state.colorbalancergb.mask);
      }
    } else if (op == "filmicrgb") {
      state.filmicrgb.enabled = enabled;
      if (enabled && b.size() >= 56) {
        float gs = 18.45f;
        read_at(b, 0, gs);
        state.filmicrgb.grey_source = std::clamp(gs / 100.0f, 0.01f, 0.9f);
        read_at(b, 4, state.filmicrgb.black_ev);
        read_at(b, 8, state.filmicrgb.white_ev);
        float bt = 0.01517634f, wt = 100.0f;
        read_at(b, 40, bt);
        read_at(b, 44, wt);
        state.filmicrgb.black_target = bt / 100.0f;
        state.filmicrgb.white_target = wt / 100.0f;
        read_at(b, 48, state.filmicrgb.output_power);
        if (b.size() >= 64) {
          read_at(b, 52, state.filmicrgb.latitude);
          read_at(b, 56, state.filmicrgb.contrast);
          read_at(b, 60, state.filmicrgb.saturation);
        }
      }
    }
  }
  return true;
}

}  // namespace bt
