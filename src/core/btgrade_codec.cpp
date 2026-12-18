#include "core/btgrade_codec.h"

#include "core/json.h"
#include "core/module_catalog.h"

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <sstream>

namespace bt {

namespace {

std::string grade_error(const char* code, const std::string& detail) {
  return format_grade_error(code, detail);
}

}  // namespace

std::string format_grade_error(const char* code, const std::string& detail) {
  return std::string(code ? code : "GRADE_ERROR") + ": " + detail;
}

std::string extract_grade_error_code(const std::string& err, const char* fallback_code) {
  const auto looks_like_code = [](const std::string& s) {
    if (s.empty() || s.size() >= 48) return false;
    for (unsigned char c : s) {
      if (!(std::isupper(c) || std::isdigit(c) || c == '_')) return false;
    }
    return true;
  };
  // Prefer inner bracketed mask/param code like "[INVALID_MASK_SHAPE_TYPE] ..." even when
  // wrapped by "GRADE_VALIDATION_FAILED: [INVALID_MASK_SHAPE_TYPE] ...".
  const size_t lb = err.find('[');
  const size_t rb = (lb != std::string::npos) ? err.find(']', lb + 1) : std::string::npos;
  if (lb != std::string::npos && rb != std::string::npos && rb > lb + 1) {
    const std::string inner = err.substr(lb + 1, rb - lb - 1);
    if (looks_like_code(inner)) return inner;
  }
  const size_t colon = err.find(':');
  if (colon != std::string::npos && colon > 0 && colon < 48) {
    const std::string head = err.substr(0, colon);
    if (looks_like_code(head)) return head;
  }
  return fallback_code ? std::string(fallback_code) : std::string("GRADE_VALIDATION_FAILED");
}

bool read_text_file(const std::string& path,
                    std::string& out,
                    std::string& err,
                    const char* missing_code,
                    const char* io_code) {
  std::error_code ec;
  if (!std::filesystem::exists(path, ec)) {
    err = format_grade_error(missing_code, "no such file: " + path);
    return false;
  }
  std::ifstream in(path, std::ios::binary);
  if (!in) {
    err = format_grade_error(io_code, "cannot open: " + path);
    return false;
  }
  std::ostringstream ss;
  ss << in.rdbuf();
  out = ss.str();
  return true;
}

BtGradeMeta parse_btgrade_meta(const JsonVal& root, int32_t default_version) {
  BtGradeMeta meta;
  meta.version = root.get_i("version", default_version);
  if (const JsonVal* src = root.get("source"); src && src->is_obj()) {
    meta.source_kind = src->get_s("kind", meta.source_kind);
    meta.source_sha256 = src->get_s("sha256", "");
    meta.source_path_hint = src->get_s("path_hint", "");
    meta.source_backend = src->get_s("backend", "");
    meta.source_width = uint32_t(src->get_i("width", 0));
    meta.source_height = uint32_t(src->get_i("height", 0));
    meta.source_camera_make = src->get_s("camera_make", "");
    meta.source_camera_model = src->get_s("camera_model", "");
    if (const JsonVal* m = src->get("cam_to_rec2020"); m && m->is_arr() && m->arr.size() >= 9) {
      for (int i = 0; i < 9; ++i) {
        meta.source_cam_to_rec2020[size_t(i)] = m->arr[size_t(i)].is_num() ? float(m->arr[size_t(i)].num) : 0.0f;
      }
    }
  }
  meta.graph_hash = root.get_s("graph_hash", "");
  meta.parent = root.get_s("parent", "");
  meta.ledger_head = root.get_s("ledger_head", "");
  meta.exif_orientation = root.get_i("exif_orientation", 1);
  if (const JsonVal* out = root.get("output"); out && out->is_obj()) {
    meta.out_width = uint32_t(out->get_i("width", 0));
    meta.out_height = uint32_t(out->get_i("height", 0));
    meta.out_format = out->get_s("format", "");
    meta.out_icc = out->get_s("icc", "");
    meta.out_quality = out->get_i("quality", 95);
    meta.out_bit_depth = out->get_i("bit_depth", 16);
  }
  if (const JsonVal* view = root.get("view"); view && view->is_obj()) {
    meta.view_zoom = view->get_f("zoom", 1.0f);
    if (const JsonVal* pan = view->get("pan"); pan && pan->is_arr() && pan->arr.size() >= 2) {
      meta.view_pan_x = pan->arr[0].is_num() ? float(pan->arr[0].num) : 0.0f;
      meta.view_pan_y = pan->arr[1].is_num() ? float(pan->arr[1].num) : 0.0f;
    }
  }
  if (const JsonVal* md = root.get("metadata"); md && md->is_obj()) {
    meta.metadata_exif = md->get_b("exif", true);
    meta.metadata_iptc = md->get_b("iptc", true);
    meta.metadata_icc = md->get_b("icc", true);
  }
  return meta;
}

bool parse_btgrade_json(const std::string& json_text,
                        const RawImageInfo* raw_info_opt,
                        PipeState& out_state,
                        BtGradeMeta& out_meta,
                        std::string& err) {
  err.clear();
  JsonVal root;
  JsonParser parser(json_text);
  std::string perr;
  if (!parser.parse(root, perr) || !root.is_obj()) {
    err = grade_error("GRADE_PARSE_FAILED", perr.empty() ? "document root must be an object" : perr);
    return false;
  }
  const std::string format = root.get_s("format", "");
  if (format != kBtGradeFormat) {
    err = grade_error("GRADE_FORMAT",
                      "expected format '" + std::string(kBtGradeFormat) + "', got '" + format + "'");
    return false;
  }
  const int32_t version = root.get_i("version", 0);
  if (version != kBtGradeVersion) {
    err = grade_error("GRADE_VERSION", "unsupported .btgrade version " + std::to_string(version) +
                                           " (this build reads version " + std::to_string(kBtGradeVersion) + ")");
    return false;
  }

  BtGradeMeta meta = parse_btgrade_meta(root, version);

  const JsonVal* ops = root.get("ops");
  if (ops == nullptr) {
    err = grade_error("GRADE_VALIDATION_FAILED", "document has no 'ops' array");
    return false;
  }

  // The op array is the canonical declarative contract; rebuild a spec document
  // and hand it to the ONE lowering in module_catalog.
  std::ostringstream spec;
  spec << "{\"exif_orientation\":" << (raw_info_opt ? raw_info_opt->exif_orientation : meta.exif_orientation)
       << ",\"ops\":[";
  for (size_t i = 0; i < ops->arr.size(); ++i) {
    if (i) spec << ",";
    spec << json_serialize(ops->arr[i]);
  }
  spec << "]}";

  PipeState state;
  std::string lerr;
  if (!lower_edit_spec(spec.str(), raw_info_opt, state, lerr)) {
    out_state.diagnostics = std::move(state.diagnostics);
    err = grade_error("GRADE_VALIDATION_FAILED", lerr);
    return false;
  }
  out_state = std::move(state);
  out_meta = meta;
  return true;
}

bool load_btgrade_file(const std::string& path,
                       const RawImageInfo* raw_info_opt,
                       PipeState& out_state,
                       BtGradeMeta& out_meta,
                       std::string& err) {
  std::string text;
  if (!read_text_file(path, text, err)) return false;
  return parse_btgrade_json(text, raw_info_opt, out_state, out_meta, err);
}

BtGradeMeta make_btgrade_meta(const RawImageInfo& info,
                              const std::string& output_path,
                              int quality,
                              int bit_depth) {
  BtGradeMeta meta;
  meta.exif_orientation = info.exif_orientation > 0 ? info.exif_orientation : 1;
  meta.source_backend = info.decoder_backend.empty() ? "libraw" : info.decoder_backend;
  meta.source_kind = info.is_rgb_input ? "rgb" : "raw";
  meta.source_width = info.width;
  meta.source_height = info.height;
  meta.source_camera_make = info.make;
  meta.source_camera_model = info.model;
  for (int i = 0; i < 9; ++i) meta.source_cam_to_rec2020[size_t(i)] = info.cam_to_rec2020[i];
  {
    namespace fs = std::filesystem;
    const fs::path p(output_path);
    // Only the file name is persisted: a sidecar must never leak an absolute
    // local path (repository/privacy hygiene).
    meta.source_path_hint = p.filename().empty() ? std::string() : p.stem().string();
    std::string ext = p.extension().string();
    if (!ext.empty() && ext.front() == '.') ext.erase(ext.begin());
    std::transform(ext.begin(), ext.end(), ext.begin(),
                   [](unsigned char c) { return char(std::tolower(c)); });
    meta.out_format = ext.empty() ? "jpg" : ext;
  }
  meta.out_quality = quality > 0 ? quality : 95;
  meta.out_bit_depth = bit_depth > 0 ? bit_depth : 8;
  return meta;
}

std::string emit_btgrade_source_json(const BtGradeMeta& meta) {
  std::ostringstream os;
  os << std::setprecision(std::numeric_limits<float>::max_digits10);
  os << "{\"sha256\": \"" << json_escape(meta.source_sha256) << "\""
     << ", \"path_hint\": \"" << json_escape(meta.source_path_hint) << "\""
     << ", \"backend\": \"" << json_escape(meta.source_backend) << "\""
     << ", \"kind\": \"" << json_escape(meta.source_kind) << "\""
     << ", \"width\": " << meta.source_width
     << ", \"height\": " << meta.source_height
     << ", \"camera_make\": \"" << json_escape(meta.source_camera_make) << "\""
     << ", \"camera_model\": \"" << json_escape(meta.source_camera_model) << "\""
     << ", \"cam_to_rec2020\": [";
  for (size_t i = 0; i < meta.source_cam_to_rec2020.size(); ++i) {
    if (i) os << ", ";
    // -0 -> 0 for the same reason the hash encoder folds it: a normalized graph
    // must re-export byte-identically to the document it was imported from.
    const float v = meta.source_cam_to_rec2020[i];
    os << (v == 0.0f ? 0.0f : v);
  }
  os << "]}";
  return os.str();
}

std::string emit_btgrade_from_ops_json(const std::string& ops_inner_json, const BtGradeMeta& meta) {
  std::ostringstream os;
  os << "{\n";
  os << "  \"format\": \"" << kBtGradeFormat << "\",\n";
  os << "  \"version\": " << kBtGradeVersion << ",\n";
  os << "  \"source\": " << emit_btgrade_source_json(meta) << ",\n";
  os << "  \"graph_hash\": \"" << json_escape(meta.graph_hash) << "\",\n";
  os << "  \"parent\": \"" << json_escape(meta.parent) << "\",\n";
  os << "  \"ledger_head\": \"" << json_escape(meta.ledger_head) << "\",\n";
  os << "  \"exif_orientation\": " << meta.exif_orientation << ",\n";
  os << "  \"ops\": [" << ops_inner_json << "],\n";
  os << "  \"output\": {\"width\": " << meta.out_width << ", \"height\": " << meta.out_height
     << ", \"format\": \"" << json_escape(meta.out_format) << "\", \"icc\": \"" << json_escape(meta.out_icc)
     << "\", \"quality\": " << meta.out_quality << ", \"bit_depth\": " << meta.out_bit_depth << "},\n";
  os << "  \"view\": {\"zoom\": " << meta.view_zoom << ", \"pan\": [" << meta.view_pan_x << ", "
     << meta.view_pan_y << "]},\n";
  os << "  \"metadata\": {\"exif\": " << (meta.metadata_exif ? "true" : "false") << ", \"iptc\": "
     << (meta.metadata_iptc ? "true" : "false") << ", \"icc\": " << (meta.metadata_icc ? "true" : "false")
     << "}\n";
  os << "}\n";
  return os.str();
}

std::string emit_btgrade_document(const PipeState& state, const BtGradeMeta& meta) {
  // Reuse the catalog serializer and re-indent its op array into this document.
  const std::string body = serialize_pipestate_to_json(state, true);
  const size_t ops_begin = body.find('[');
  const size_t ops_end = body.rfind(']');
  std::string ops_inner;
  if (ops_begin != std::string::npos && ops_end != std::string::npos && ops_end >= ops_begin) {
    ops_inner = body.substr(ops_begin + 1, ops_end - ops_begin - 1);
    while (!ops_inner.empty() && (ops_inner.back() == '\n' || ops_inner.back() == ' ')) ops_inner.pop_back();
  }
  return emit_btgrade_from_ops_json(ops_inner, meta);
}

bool write_btgrade_file(const std::string& path,
                        const PipeState& state,
                        const BtGradeMeta& meta,
                        std::string& err) {
  err.clear();
  const std::string doc = emit_btgrade_document(state, meta);
  if (doc.empty()) {
    err = grade_error("WRITE_GRADE_FAILED", "empty document");
    return false;
  }
  namespace fs = std::filesystem;
  std::error_code ec;
  if (const fs::path parent = fs::path(path).parent_path(); !parent.empty()) {
    fs::create_directories(parent, ec);
  }
  const std::string tmp = path + ".tmp";
  {
    std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
    if (!out) {
      err = grade_error("WRITE_GRADE_FAILED", "cannot open: " + tmp);
      return false;
    }
    out << doc;
    if (!out.good()) {
      err = grade_error("WRITE_GRADE_FAILED", "short write: " + tmp);
      return false;
    }
  }
  fs::rename(tmp, path, ec);
  if (ec) {
    err = grade_error("WRITE_GRADE_FAILED", ec.message() + " (" + path + ")");
    return false;
  }
  return true;
}

namespace {

// Extracts the balanced `{ ... }` object that starts at the first '{' at or
// after `from`. String-literal aware, so braces inside descriptions never
// unbalance the scan.
bool slice_balanced_object(const std::string& s, size_t from, std::string& out) {
  const size_t open = s.find('{', from);
  if (open == std::string::npos) return false;
  int depth = 0;
  bool in_str = false, esc = false;
  for (size_t i = open; i < s.size(); ++i) {
    const char c = s[i];
    if (in_str) {
      if (esc) esc = false;
      else if (c == '\\') esc = true;
      else if (c == '"') in_str = false;
      continue;
    }
    if (c == '"') { in_str = true; continue; }
    if (c == '{') { ++depth; continue; }
    if (c == '}') {
      if (--depth == 0) {
        out = s.substr(open, i - open + 1);
        return true;
      }
    }
  }
  return false;
}

}  // namespace

std::string get_btgrade_schema() {
  // The `ops` array of a .btgrade document IS the edit-spec `ops` array, so its
  // JSON Schema is lifted verbatim out of the edit-spec contract: one op schema
  // is published, never a second hand-maintained copy. The splice is a balanced
  // object scan, so the emitted schema can never carry a stray trailing comma.
  std::string ops_schema;
  const std::string edit = get_edit_spec_schema();
  const size_t ops_at = edit.find("\"ops\":");
  if (ops_at == std::string::npos || !slice_balanced_object(edit, ops_at, ops_schema)) {
    ops_schema = "{\"type\": \"array\"}";
  }

  std::ostringstream os;
  os << "{\n";
  os << "  \"$schema\": \"https://json-schema.org/draft/2020-12/schema\",\n";
  os << "  \"title\": \"Blazingtable .btgrade sidecar v1\",\n";
  os << "  \"type\": \"object\",\n";
  os << "  \"required\": [\"format\", \"version\", \"ops\"],\n";
  os << "  \"properties\": {\n";
  os << "    \"format\": {\"const\": \"blazingtable-grade\"},\n";
  os << "    \"version\": {\"const\": 1},\n";
  os << "    \"source\": {\"type\": \"object\", \"properties\": {\"sha256\": {\"type\": \"string\"},"
        " \"path_hint\": {\"type\": \"string\"}, \"backend\": {\"type\": \"string\","
        " \"enum\": [\"libraw\", \"ciraw\", \"imageio-rgb\"]},"
        " \"kind\": {\"type\": \"string\", \"enum\": [\"raw\", \"rgb\"]},"
        " \"width\": {\"type\": \"integer\"}, \"height\": {\"type\": \"integer\"},"
        " \"camera_make\": {\"type\": \"string\"}, \"camera_model\": {\"type\": \"string\"},"
        " \"cam_to_rec2020\": {\"type\": \"array\", \"items\": {\"type\": \"number\"},"
        " \"minItems\": 9, \"maxItems\": 9}}},\n";
  os << "    \"graph_hash\": {\"type\": \"string\"},\n";
  os << "    \"parent\": {\"type\": \"string\"},\n";
  os << "    \"ledger_head\": {\"type\": \"string\"},\n";
  os << "    \"exif_orientation\": {\"type\": \"integer\", \"enum\": [1, 3, 6, 8]},\n";
  os << "    \"ops\": " << ops_schema << ",\n";
  os << "    \"output\": {\"type\": \"object\"},\n";
  os << "    \"view\": {\"type\": \"object\"},\n";
  os << "    \"metadata\": {\"type\": \"object\"}\n";
  os << "  },\n";
  // Root-level annotations mirror the edit-spec contract so one catalog serves
  // both documents.
  os << "  \"x-blazingtable-ops\": " << engine_op_catalog_json() << ",\n";
  os << "  \"x-blazingtable-mask\": " << engine_mask_schema_json() << "\n";
  os << "}\n";
  return os.str();
}

}  // namespace bt
