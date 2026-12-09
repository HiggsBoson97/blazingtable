#include "core/lut_style_loader.h"
#include <pugixml.hpp>
#include <algorithm>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <sstream>

namespace bt {

bool load_cube_lut3d(const std::string& path, CubeLut3D& out, std::string& err) {
  out = CubeLut3D{};
  std::ifstream ifs(path);
  if (!ifs) {
    err = "Cannot open .cube 3D LUT file: " + path;
    return false;
  }
  std::string line;
  std::vector<float> triplets;
  while (std::getline(ifs, line)) {
    auto hash = line.find('#');
    if (hash != std::string::npos) line = line.substr(0, hash);
    size_t a = line.find_first_not_of(" \t\r\n");
    if (a == std::string::npos) continue;
    line = line.substr(a);
    std::istringstream ss(line);
    std::string tok;
    ss >> tok;
    if (tok == "TITLE") continue;
    if (tok == "LUT_3D_SIZE") {
      ss >> out.size;
      if (out.size < 2 || out.size > 129) {
        err = "Invalid LUT_3D_SIZE (" + std::to_string(out.size) + ") in " + path;
        return false;
      }
      triplets.reserve(size_t(out.size) * out.size * out.size * 3);
    } else if (tok == "DOMAIN_MIN") {
      ss >> out.domain_min[0] >> out.domain_min[1] >> out.domain_min[2];
    } else if (tok == "DOMAIN_MAX") {
      ss >> out.domain_max[0] >> out.domain_max[1] >> out.domain_max[2];
    } else if (tok == "LUT_1D_SIZE") {
      err = "1D .cube LUTs are not supported in lut3d: " + path;
      return false;
    } else {
      // Numeric RGB triplet
      try {
        float r = std::stof(tok);
        float g = 0.f, b = 0.f;
        if (ss >> g >> b) {
          triplets.push_back(r);
          triplets.push_back(g);
          triplets.push_back(b);
        }
      } catch (...) {
        // Ignore unknown metadata keywords
      }
    }
  }
  const size_t expected = size_t(out.size) * out.size * out.size;
  if (out.size == 0 || triplets.size() < expected * 3) {
    err = "Truncated or invalid .cube 3D LUT (" + std::to_string(triplets.size() / 3) +
          " entries, expected " + std::to_string(expected) + "): " + path;
    return false;
  }
  out.rgba.resize(expected * 4);
  for (size_t i = 0; i < expected; ++i) {
    out.rgba[i * 4 + 0] = triplets[i * 3 + 0];
    out.rgba[i * 4 + 1] = triplets[i * 3 + 1];
    out.rgba[i * 4 + 2] = triplets[i * 3 + 2];
    out.rgba[i * 4 + 3] = 1.0f;
  }
  return true;
}

static std::string resolve_style_path(const std::string& style_arg) {
  namespace fs = std::filesystem;
  std::error_code ec;
  if (fs::exists(style_arg, ec)) return style_arg;
  std::string with_ext = style_arg.size() > 8 && style_arg.substr(style_arg.size() - 8) == ".dtstyle"
                             ? style_arg
                             : (style_arg + ".dtstyle");
  if (fs::exists(with_ext, ec)) return with_ext;
  if (const char* env_s = std::getenv("BLAZINGTABLE_STYLES"); env_s && env_s[0]) {
    fs::path p = fs::path(env_s) / with_ext;
    if (fs::exists(p, ec)) return p.string();
  }
  if (const char* home = std::getenv("HOME"); home && home[0]) {
    fs::path p = fs::path(home) / ".local" / "share" / "blazingtable" / "styles" / with_ext;
    if (fs::exists(p, ec)) return p.string();
  }
  return {};
}

bool apply_dtstyle_file(const std::string& style_name_or_path,
                        bool overwrite,
                        PipeState& state,
                        std::string& err,
                        const XmpParseOptions& opts) {
  std::string xmp_xml;
  if (!dtstyle_to_xmp_string(style_name_or_path, xmp_xml, err)) return false;

  if (overwrite) {
    PipeState fresh;
    fresh.enable_fusion = state.enable_fusion;
    fresh.upscale = state.upscale;
    fresh.export_masks = state.export_masks;
    fresh.export_masks_prefix = state.export_masks_prefix;
    if (!parse_darktable_xmp_string(xmp_xml, fresh, err, opts)) return false;
    state = std::move(fresh);
    return true;
  }

  // Merge style onto existing state cleanly
  PipeState style_st;
  if (!parse_darktable_xmp_string(xmp_xml, style_st, err, opts)) return false;
  if (!style_st.exposure_instances.empty()) {
    for (auto ep : style_st.exposure_instances) {
      ep.multi_priority = int32_t(state.exposure_instances.size());
      state.exposure_instances.push_back(ep);
    }
  }
  if (!style_st.colorbalancergb_instances.empty()) {
    for (auto cb : style_st.colorbalancergb_instances) {
      cb.multi_priority = int32_t(state.colorbalancergb_instances.size());
      state.colorbalancergb_instances.push_back(cb);
    }
  }
  if (style_st.colorequal.enabled) state.colorequal = style_st.colorequal;
  if (style_st.channelmixerrgb.enabled) state.channelmixerrgb = style_st.channelmixerrgb;
  if (style_st.toneequal.enabled) state.toneequal = style_st.toneequal;
  if (style_st.diffuse.enabled) state.diffuse = style_st.diffuse;
  if (style_st.agx.enabled) state.agx = style_st.agx;
  if (style_st.sigmoid.enabled) state.sigmoid = style_st.sigmoid;
  if (style_st.filmicrgb.enabled) state.filmicrgb = style_st.filmicrgb;
  if (style_st.primaries.enabled) state.primaries = style_st.primaries;
  if (style_st.rgblevels.enabled) state.rgblevels = style_st.rgblevels;
  if (style_st.lut3d.enabled) state.lut3d = style_st.lut3d;
  if (style_st.vignette.enabled) state.vignette = style_st.vignette;
  if (style_st.grain.enabled) state.grain = style_st.grain;
  if (style_st.monochrome.enabled) state.monochrome = style_st.monochrome;
  if (style_st.graduatednd.enabled) state.graduatednd = style_st.graduatednd;
  if (style_st.hazeremoval.enabled) state.hazeremoval = style_st.hazeremoval;
  if (style_st.borders.enabled) state.borders = style_st.borders;
  return true;
}

bool dtstyle_to_xmp_string(const std::string& style_name_or_path,
                           std::string& out_xmp_xml,
                           std::string& err) {
  out_xmp_xml.clear();
  err.clear();
  std::string path = resolve_style_path(style_name_or_path);
  if (path.empty()) {
    err = "Darktable style (.dtstyle) not found: '" + style_name_or_path +
          "' (pass explicit path or place in ~/.local/share/blazingtable/styles/)";
    return false;
  }

  pugi::xml_document doc;
  pugi::xml_parse_result res = doc.load_file(path.c_str());
  if (!res) {
    err = std::string("Failed to parse .dtstyle XML '") + path + "': " + res.description();
    return false;
  }

  pugi::xml_node style_node = doc.child("darktable_style").child("style");
  if (!style_node) {
    err = "Invalid .dtstyle XML (missing <darktable_style><style>): " + path;
    return false;
  }

  // Convert <plugin> entries into a canonical darktable XMP history XML so the
  // ONE .xmp reader (CLI --style, Studio style.apply) replays the same ops.
  std::ostringstream hist;
  int num = 0;
  for (pugi::xml_node pl : style_node.children("plugin")) {
    const std::string op = pl.child_value("operation");
    const int enabled = std::atoi(pl.child_value("enabled"));
    const int modver = std::atoi(pl.child_value("module"));
    const std::string params = pl.child_value("op_params");
    const std::string mname = pl.child_value("multi_name");
    const int mprio = std::atoi(pl.child_value("multi_priority"));
    const std::string blend = pl.child_value("blendop_params");
    const int bver = pl.child("blendop_version") ? std::atoi(pl.child_value("blendop_version")) : 14;
    hist << "     <rdf:li darktable:num=\"" << num++ << "\""
         << " darktable:operation=\"" << op << "\""
         << " darktable:enabled=\"" << enabled << "\""
         << " darktable:modversion=\"" << modver << "\""
         << " darktable:params=\"" << params << "\""
         << " darktable:multi_name=\"" << mname << "\""
         << " darktable:multi_priority=\"" << mprio << "\""
         << " darktable:blendop_version=\"" << bver << "\""
         << " darktable:blendop_params=\"" << blend << "\"/>\n";
  }

  std::ostringstream xmp;
  xmp << "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n"
      << "<x:xmpmeta xmlns:x=\"adobe:ns:meta/\"><rdf:RDF xmlns:rdf=\"http://www.w3.org/1999/02/22-rdf-syntax-ns#\">"
      << "<rdf:Description rdf:about=\"\" xmlns:darktable=\"http://darktable.sf.net/\" darktable:history_end=\"" << num << "\">"
      << "<darktable:history><rdf:Seq>\n" << hist.str() << "</rdf:Seq></darktable:history>"
      << "</rdf:Description></rdf:RDF></x:xmpmeta>";
  out_xmp_xml = xmp.str();
  return true;
}

}  // namespace bt
