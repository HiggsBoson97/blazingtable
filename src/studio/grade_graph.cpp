// Studio Kernel — canonical binary encoding + SHA-256 for the immutable grade graph.
// See grade_graph.h for the invariants. No sidecar-format knowledge lives here.

#include "studio/grade_graph.h"

#include "core/module_catalog.h"
#include "core/types.h"  // mask-state bit flags (MASK_STATE_*)

#include <CommonCrypto/CommonDigest.h>

#include <algorithm>
#include <cctype>
#include <cstring>
#include <ctime>
#include <iomanip>
#include <set>
#include <sstream>
#include <string>

namespace bt {
namespace studio {
namespace {

// ---- float32 bit helpers -------------------------------------------------
// WHY: all non-finiteness checks here inspect the raw IEEE-754 bits instead of
// WHY: relying on std::isfinite()/x != x, so the codec stays correct in any
// WHY: translation unit regardless of the optimizer's FP assumptions.
inline uint32_t f32_bits(float v) {
  uint32_t bits = 0;
  std::memcpy(&bits, &v, sizeof(bits));
  return bits;
}

inline float bits_f32(uint32_t bits) {
  float v = 0.0f;
  std::memcpy(&v, &bits, sizeof(v));
  return v;
}

inline bool bits_finite(uint32_t bits) { return ((bits >> 23) & 0xFFu) != 0xFFu; }

// -0.0f -> +0.0f, NaN/Inf rejected by the caller.
inline uint32_t canonical_f32_bits(uint32_t bits) {
  if ((bits & 0x7FFFFFFFu) == 0u) return 0u;  // +0 and -0 both encode as +0
  return bits;
}

class Writer {
 public:
  explicit Writer(std::vector<uint8_t>& out) : out_(out) {}

  bool ok() const { return ok_; }
  const std::string& err() const { return err_; }

  void u8(uint8_t v) { out_.push_back(v); }
  void u32(uint32_t v) {
    for (int i = 0; i < 4; ++i) out_.push_back(static_cast<uint8_t>((v >> (8 * i)) & 0xFFu));
  }
  void i32(int32_t v) { u32(static_cast<uint32_t>(v)); }
  void f32(float v) {
    const uint32_t bits = f32_bits(v);
    if (!bits_finite(bits)) {
      fail("non-finite float32 parameter (NaN/Inf is never a legal grade value)");
      u32(canonical_f32_bits(bits));
      return;
    }
    u32(canonical_f32_bits(bits));
  }
  void str(const std::string& v) {
    u32(static_cast<uint32_t>(v.size()));
    out_.insert(out_.end(), v.begin(), v.end());
  }
  void fail(const std::string& msg) {
    if (ok_) {
      ok_ = false;
      err_ = msg;
    }
  }

 private:
  std::vector<uint8_t>& out_;
  bool ok_ = true;
  std::string err_;
};

class Reader {
 public:
  Reader(const std::vector<uint8_t>& in, size_t begin = 0) : in_(in), pos_(begin) {}

  bool ok() const { return ok_; }
  const std::string& err() const { return err_; }
  size_t pos() const { return pos_; }

  uint8_t u8() {
    if (pos_ + 1 > in_.size()) return fail_u8();
    return in_[pos_++];
  }
  uint32_t u32() {
    if (pos_ + 4 > in_.size()) {
      fail("truncated buffer");
      return 0;
    }
    uint32_t v = 0;
    for (int i = 0; i < 4; ++i) v |= static_cast<uint32_t>(in_[pos_ + i]) << (8 * i);
    pos_ += 4;
    return v;
  }
  int32_t i32() { return static_cast<int32_t>(u32()); }
  float f32() {
    const uint32_t bits = u32();
    if (!bits_finite(bits)) {
      fail("non-finite float32 in encoded object");
      return 0.0f;
    }
    return bits_f32(bits);
  }
  std::string str() {
    const uint32_t n = u32();
    if (!ok_) return {};
    if (pos_ + n > in_.size()) {
      fail("truncated string");
      return {};
    }
    std::string s(reinterpret_cast<const char*>(in_.data() + pos_), n);
    pos_ += n;
    return s;
  }
  void fail(const std::string& msg) {
    if (ok_) {
      ok_ = false;
      err_ = msg;
    }
  }

 private:
  uint8_t fail_u8() {
    fail("truncated buffer");
    return 0;
  }

  const std::vector<uint8_t>& in_;
  size_t pos_ = 0;
  bool ok_ = true;
  std::string err_;
};

void write_blend(Writer& w, const GradeBlend& b) {
  w.u8(b.enabled ? 1u : 0u);
  w.f32(b.opacity);
  w.str(b.blend_mode);
  w.f32(b.parameter);
  w.u32(b.mask_combine);
  w.i32(b.blend_cst);
}

GradeBlend read_blend(Reader& r) {
  GradeBlend b;
  b.enabled = r.u8() != 0u;
  b.opacity = r.f32();
  b.blend_mode = r.str();
  b.parameter = r.f32();
  b.mask_combine = r.u32();
  b.blend_cst = r.i32();
  return b;
}

void write_mask(Writer& w, const GradeMask& m) {
  w.u8(m.enabled ? 1u : 0u);
  w.str(m.space.empty() ? std::string("upright") : m.space);
  w.f32(m.opacity);
  w.u8(m.invert ? 1u : 0u);
  w.str(m.combine);
  w.str(m.blend_mode);

  w.u32(static_cast<uint32_t>(m.shapes.size()));
  for (const auto& s : m.shapes) {
    w.u8(static_cast<uint8_t>(s.kind));
    w.i32(s.form_id);
    w.f32(s.cx);
    w.f32(s.cy);
    w.f32(s.rx);
    w.f32(s.ry);
    w.f32(s.rotation);
    w.f32(s.feather);
    w.f32(s.opacity);
    w.u32(s.state);
    w.u8(s.invert ? 1u : 0u);
    w.u32(static_cast<uint32_t>(s.points.size()));
    for (float p : s.points) w.f32(p);
  }

  w.u8(m.parametric.enabled ? 1u : 0u);
  w.u32(m.parametric.blendif);
  for (float v : m.parametric.channels) w.f32(v);
  for (float v : m.parametric.boost) w.f32(v);
  w.f32(m.parametric.feather);
  w.f32(m.parametric.blur);

  w.u8(m.raster.enabled ? 1u : 0u);
  w.str(m.raster.source);
  w.i32(m.raster.instance);
  w.i32(m.raster.id);
  w.u8(m.raster.invert ? 1u : 0u);

  w.u8(m.ai.enabled ? 1u : 0u);
  w.str(m.ai.mode);
  w.str(m.ai.prompt);
  w.f32(m.ai.feather);
  w.u8(m.ai.invert ? 1u : 0u);
  w.u32(static_cast<uint32_t>(m.ai.points.size()));
  for (const auto& pt : m.ai.points) {
    w.f32(pt[0]);
    w.f32(pt[1]);
  }
  w.u32(static_cast<uint32_t>(m.ai.point_labels.size()));
  for (int32_t l : m.ai.point_labels) w.i32(l);
  w.u8(m.ai.has_box ? 1u : 0u);
  for (float v : m.ai.box) w.f32(v);
}

GradeMask read_mask(Reader& r) {
  GradeMask m;
  m.enabled = r.u8() != 0u;
  m.space = r.str();
  m.opacity = r.f32();
  m.invert = r.u8() != 0u;
  m.combine = r.str();
  m.blend_mode = r.str();

  const uint32_t nshapes = r.u32();
  for (uint32_t i = 0; i < nshapes && r.ok(); ++i) {
    GradeMaskShape s;
    s.kind = static_cast<MaskShapeKind>(r.u8());
    s.form_id = r.i32();
    s.cx = r.f32();
    s.cy = r.f32();
    s.rx = r.f32();
    s.ry = r.f32();
    s.rotation = r.f32();
    s.feather = r.f32();
    s.opacity = r.f32();
    s.state = r.u32();
    s.invert = r.u8() != 0u;
    const uint32_t np = r.u32();
    for (uint32_t k = 0; k < np && r.ok(); ++k) s.points.push_back(r.f32());
    m.shapes.push_back(std::move(s));
  }

  m.parametric.enabled = r.u8() != 0u;
  m.parametric.blendif = r.u32();
  for (float& v : m.parametric.channels) v = r.f32();
  for (float& v : m.parametric.boost) v = r.f32();
  m.parametric.feather = r.f32();
  m.parametric.blur = r.f32();

  m.raster.enabled = r.u8() != 0u;
  m.raster.source = r.str();
  m.raster.instance = r.i32();
  m.raster.id = r.i32();
  m.raster.invert = r.u8() != 0u;

  m.ai.enabled = r.u8() != 0u;
  m.ai.mode = r.str();
  m.ai.prompt = r.str();
  m.ai.feather = r.f32();
  m.ai.invert = r.u8() != 0u;
  const uint32_t npts = r.u32();
  for (uint32_t i = 0; i < npts && r.ok(); ++i) {
    std::array<float, 2> pt{{r.f32(), r.f32()}};
    m.ai.points.push_back(pt);
  }
  const uint32_t nlbl = r.u32();
  for (uint32_t i = 0; i < nlbl && r.ok(); ++i) m.ai.point_labels.push_back(r.i32());
  m.ai.has_box = r.u8() != 0u;
  for (float& v : m.ai.box) v = r.f32();
  return m;
}

void write_param(Writer& w, const GradeParamValue& p) {  w.str(p.key);
  w.u8(static_cast<uint8_t>(p.kind));
  switch (p.kind) {
    case ParamKind::Float32:
      w.u32(static_cast<uint32_t>(p.floats.size()));
      for (float v : p.floats) w.f32(v);
      break;
    case ParamKind::Int32:
      w.u32(static_cast<uint32_t>(p.ints.size()));
      for (int32_t v : p.ints) w.i32(v);
      break;
    case ParamKind::Bool:
      w.u8(p.boolean ? 1u : 0u);
      break;
    case ParamKind::String:
      w.str(p.str);
      break;
  }
}

GradeParamValue read_param(Reader& r) {
  GradeParamValue p;
  p.key = r.str();
  p.kind = static_cast<ParamKind>(r.u8());
  switch (p.kind) {
    case ParamKind::Float32: {
      const uint32_t n = r.u32();
      for (uint32_t i = 0; i < n && r.ok(); ++i) p.floats.push_back(r.f32());
      break;
    }
    case ParamKind::Int32: {
      const uint32_t n = r.u32();
      for (uint32_t i = 0; i < n && r.ok(); ++i) p.ints.push_back(r.i32());
      break;
    }
    case ParamKind::Bool:
      p.boolean = r.u8() != 0u;
      break;
    case ParamKind::String:
      p.str = r.str();
      break;
    default:
      r.fail("unknown parameter kind in encoded object");
      break;
  }
  return p;
}

}  // namespace

std::string sha256_hex(const void* data, size_t size) {
  unsigned char digest[CC_SHA256_DIGEST_LENGTH];
  CC_SHA256(data, static_cast<CC_LONG>(size), digest);
  return to_hex(std::vector<uint8_t>(digest, digest + CC_SHA256_DIGEST_LENGTH));
}

std::string sha256_hex(const std::vector<uint8_t>& bytes) {
  return sha256_hex(bytes.data(), bytes.size());
}

std::string sha256_hex(const std::string& bytes) { return sha256_hex(bytes.data(), bytes.size()); }

std::string to_hex(const std::vector<uint8_t>& bytes) {
  static const char* kHex = "0123456789abcdef";
  std::string out;
  out.reserve(bytes.size() * 2);
  for (uint8_t b : bytes) {
    out.push_back(kHex[b >> 4]);
    out.push_back(kHex[b & 0x0Fu]);
  }
  return out;
}

std::string utc_now_iso8601() {
  const std::time_t now = std::time(nullptr);
  std::tm tm_utc{};
  gmtime_r(&now, &tm_utc);
  std::ostringstream os;
  os << std::put_time(&tm_utc, "%Y-%m-%dT%H:%M:%SZ");
  return os.str();
}

// ---------------------------------------------------------------------------
// Factories
// ---------------------------------------------------------------------------
GradeParamValue GradeParamValue::f32(std::string key, float v) {
  GradeParamValue p;
  p.key = std::move(key);
  p.kind = ParamKind::Float32;
  p.floats = {v};
  return p;
}

GradeParamValue GradeParamValue::f32(std::string key, std::vector<float> v) {
  GradeParamValue p;
  p.key = std::move(key);
  p.kind = ParamKind::Float32;
  p.floats = std::move(v);
  return p;
}

GradeParamValue GradeParamValue::i32(std::string key, int32_t v) {
  GradeParamValue p;
  p.key = std::move(key);
  p.kind = ParamKind::Int32;
  p.ints = {v};
  return p;
}

GradeParamValue GradeParamValue::i32(std::string key, std::vector<int32_t> v) {
  GradeParamValue p;
  p.key = std::move(key);
  p.kind = ParamKind::Int32;
  p.ints = std::move(v);
  return p;
}

GradeParamValue GradeParamValue::boolean_of(std::string key, bool v) {
  GradeParamValue p;
  p.key = std::move(key);
  p.kind = ParamKind::Bool;
  p.boolean = v;
  return p;
}

GradeParamValue GradeParamValue::string_of(std::string key, std::string v) {
  GradeParamValue p;
  p.key = std::move(key);
  p.kind = ParamKind::String;
  p.str = std::move(v);
  return p;
}

namespace {

void write_node_body(Writer& w, const GradeNode& node) {
  w.str(node.op);
  w.i32(node.instance);
  w.str(node.multi_name);
  w.u8(node.enabled ? 1u : 0u);
  w.u32(static_cast<uint32_t>(node.params.size()));
  // Canonical parameter order: the hash of a node (and therefore of a graph)
  // must not depend on the order a UI / agent happened to push parameters in,
  // and a `.btgrade` round-trip re-materialises params from a sorted map. Both
  // sides therefore encode params sorted by key.
  for (const GradeParamValue* p : canonical_params(node)) write_param(w, *p);
  w.u8(node.mask.has_value() ? 1u : 0u);
  if (node.mask) write_mask(w, *node.mask);
  write_blend(w, node.blend);
}

GradeNode read_node_body(Reader& r) {
  GradeNode node;
  node.op = r.str();
  node.instance = r.i32();
  node.multi_name = r.str();
  node.enabled = r.u8() != 0u;
  const uint32_t nparams = r.u32();
  for (uint32_t i = 0; i < nparams && r.ok(); ++i) node.params.push_back(read_param(r));
  if (r.u8() != 0u) node.mask = read_mask(r);
  node.blend = read_blend(r);
  return node;
}

void write_source(Writer& w, const SourceRef& s) {
  w.str(s.kind);
  w.str(s.identity);
  w.u32(s.width);
  w.u32(s.height);
  w.i32(s.exif_orientation);
  for (float v : s.cam_to_rec2020) w.f32(v);
  w.str(s.camera_make);
  w.str(s.camera_model);
}

SourceRef read_source(Reader& r) {
  SourceRef s;
  s.kind = r.str();
  s.identity = r.str();
  s.width = r.u32();
  s.height = r.u32();
  s.exif_orientation = r.i32();
  for (float& v : s.cam_to_rec2020) v = r.f32();
  s.camera_make = r.str();
  s.camera_model = r.str();
  return s;
}

}  // namespace

// ---------------------------------------------------------------------------
// Encoders
// ---------------------------------------------------------------------------
bool encode_node(const GradeNode& node, std::vector<uint8_t>& out, std::string& err) {
  out.clear();
  Writer w(out);
  write_node_body(w, node);
  if (!w.ok()) {
    err = w.err();
    out.clear();
    return false;
  }
  return true;
}

bool encode_graph(const GradeGraph& graph, std::vector<uint8_t>& out, std::string& err) {
  out.clear();
  Writer w(out);
  w.u32(static_cast<uint32_t>(graph.schema_version));
  write_source(w, graph.source);
  w.u32(static_cast<uint32_t>(graph.nodes.size()));
  for (const auto& node : graph.nodes) write_node_body(w, node);
  if (!w.ok()) {
    err = w.err();
    out.clear();
    return false;
  }
  return true;
}

bool encode_commit(const GradeCommit& commit, std::vector<uint8_t>& out, std::string& err) {
  out.clear();
  Writer w(out);
  w.u32(static_cast<uint32_t>(commit.schema_version));
  w.str(commit.graph_hash);
  w.u32(static_cast<uint32_t>(commit.parents.size()));
  for (const auto& p : commit.parents) w.str(p);
  w.str(commit.actor.kind);
  w.str(commit.actor.id);
  w.str(commit.actor.model);
  w.str(commit.message);
  w.str(commit.timestamp_utc);
  w.str(commit.change_summary);
  if (!w.ok()) {
    err = w.err();
    out.clear();
    return false;
  }
  return true;
}

bool encode_output_spec(const OutputSpec& spec, std::vector<uint8_t>& out, std::string& err) {
  out.clear();
  Writer w(out);
  w.str(spec.color_space);
  w.i32(spec.bit_depth);
  w.u32(spec.width);
  w.u32(spec.height);
  w.u8(spec.has_roi ? 1u : 0u);
  for (float v : spec.roi) w.f32(v);
  w.u8(static_cast<uint8_t>(spec.format));
  w.i32(spec.quality);
  w.str(spec.icc_path);
  if (!w.ok()) {
    err = w.err();
    out.clear();
    return false;
  }
  return true;
}

bool encode_view_options(const ViewOptions& view, std::vector<uint8_t>& out, std::string& err) {
  out.clear();
  Writer w(out);
  w.u8(view.edr ? 1u : 0u);
  w.u8(view.zebras ? 1u : 0u);
  w.u8(view.soft_proof ? 1u : 0u);
  w.str(view.soft_proof_profile);
  // P18 Track C — ICC soft-proof mode is part of the display-only view hash.
  w.u8(view.gamut_warning ? 1u : 0u);
  w.str(view.soft_proof_icc_path);
  w.f32(view.exposure_boost);
  w.f32(view.zoom);
  if (!w.ok()) {
    err = w.err();
    out.clear();
    return false;
  }
  return true;
}

// ---------------------------------------------------------------------------
// Decoders
// ---------------------------------------------------------------------------
bool decode_graph(const std::vector<uint8_t>& bytes, GradeGraph& out, std::string& err) {
  Reader r(bytes);
  GradeGraph g;
  g.schema_version = r.i32();
  g.source = read_source(r);
  const uint32_t nnodes = r.u32();
  for (uint32_t i = 0; i < nnodes && r.ok(); ++i) g.nodes.push_back(read_node_body(r));
  if (!r.ok()) {
    err = r.err();
    return false;
  }
  out = std::move(g);
  return true;
}

bool decode_commit(const std::vector<uint8_t>& bytes, GradeCommit& out, std::string& err) {
  Reader r(bytes);
  GradeCommit c;
  c.schema_version = r.i32();
  c.graph_hash = r.str();
  const uint32_t nparents = r.u32();
  for (uint32_t i = 0; i < nparents && r.ok(); ++i) c.parents.push_back(r.str());
  c.actor.kind = r.str();
  c.actor.id = r.str();
  c.actor.model = r.str();
  c.message = r.str();
  c.timestamp_utc = r.str();
  c.change_summary = r.str();
  if (!r.ok()) {
    err = r.err();
    return false;
  }
  out = std::move(c);
  return true;
}

// ---------------------------------------------------------------------------
// Content addresses
// ---------------------------------------------------------------------------
namespace {

std::string domain_hash(const char* domain, const std::vector<uint8_t>& payload, std::string& err) {
  std::vector<uint8_t> framed;
  const std::string tag = std::string("blazingtable.studio/") + domain + "/v1";
  framed.reserve(tag.size() + payload.size() + 8);
  framed.push_back(static_cast<uint8_t>(tag.size()));
  framed.insert(framed.end(), tag.begin(), tag.end());
  framed.insert(framed.end(), payload.begin(), payload.end());
  err.clear();
  return sha256_hex(framed);
}

}  // namespace

bool node_hash(const GradeNode& node, std::string& out_hash, std::string& err) {
  std::vector<uint8_t> bytes;
  if (!encode_node(node, bytes, err)) return false;
  out_hash = domain_hash("node", bytes, err);
  return true;
}

bool graph_hash(const GradeGraph& graph, std::string& out_hash, std::string& err) {
  std::vector<uint8_t> bytes;
  if (!encode_graph(graph, bytes, err)) return false;
  out_hash = domain_hash("graph", bytes, err);
  return true;
}

bool commit_hash(const GradeCommit& commit, std::string& out_hash, std::string& err) {
  std::vector<uint8_t> bytes;
  if (!encode_commit(commit, bytes, err)) return false;
  out_hash = domain_hash("commit", bytes, err);
  return true;
}

bool output_spec_hash(const OutputSpec& spec, std::string& out_hash, std::string& err) {
  std::vector<uint8_t> bytes;
  if (!encode_output_spec(spec, bytes, err)) return false;
  out_hash = domain_hash("output_spec", bytes, err);
  return true;
}

bool view_options_hash(const ViewOptions& view, std::string& out_hash, std::string& err) {
  std::vector<uint8_t> bytes;
  if (!encode_view_options(view, bytes, err)) return false;
  out_hash = domain_hash("view_options", bytes, err);
  return true;
}

// ---------------------------------------------------------------------------
// Normalization / validation
// ---------------------------------------------------------------------------
namespace {

inline float fold_negative_zero(float v) {
  const uint32_t bits = f32_bits(v);
  if ((bits & 0x7FFFFFFFu) == 0u) return 0.0f;
  return v;
}

// Returns false and sets err on the first non-finite float found.
bool check_param_value(const GradeParamValue& p, const std::string& where, std::string& err) {
  for (size_t i = 0; i < p.floats.size(); ++i) {
    const uint32_t bits = f32_bits(p.floats[i]);
    if (!bits_finite(bits)) {
      err = "non-finite float32 in " + where + "." + p.key + "[" + std::to_string(i) +
            "] (NaN/Inf is rejected, never coerced)";
      return false;
    }
  }
  if (p.kind == ParamKind::Float32 && p.floats.empty()) {
    err = "empty float32 parameter list for " + where + "." + p.key;
    return false;
  }
  if (p.kind == ParamKind::Int32 && p.ints.empty()) {
    err = "empty int32 parameter list for " + where + "." + p.key;
    return false;
  }
  return true;
}

bool is_blank_str(const std::string& s) {
  for (unsigned char c : s) {
    if (!std::isspace(c)) return false;
  }
  return true;
}

bool check_mask(const GradeMask& m, const std::string& where, std::string& err) {
  auto bad = [&](const char* field) {
    err = "[INVALID_MASK_NUMERIC] non-finite float32 in " + where + ".mask." + field;
    return false;
  };
  if (!m.space.empty() && !is_supported_mask_space(m.space)) {
    err = "[INVALID_MASK_SPACE] invalid mask.space '" + m.space + "' in " + where +
          ".mask.space (expected 'upright' or 'sensor')";
    return false;
  }
  if (!m.combine.empty() && !is_supported_mask_combine(m.combine)) {
    err = "[INVALID_MASK_COMBINE] invalid mask.combine '" + m.combine + "' in " + where +
          ".mask.combine (valid: 'exclusive', 'inclusive'; hint: per-shape boolean operations like 'intersect'/'diff'/'union' go on shapes[].op, not mask.combine)";
    return false;
  }
  if (!m.blend_mode.empty() && !is_supported_mask_blend_mode(m.blend_mode)) {
    err = "[INVALID_MASK_BLEND_MODE] invalid mask.blend_mode '" + m.blend_mode + "' in " + where +
          ".mask.blend_mode (valid: 'normal', 'multiply', 'luminance', 'lightness', 'chroma')";
    return false;
  }
  if (!bits_finite(f32_bits(m.opacity))) return bad("opacity");
  if (!bits_finite(f32_bits(m.parametric.channels[0])) && !m.parametric.enabled) {
    // a disabled parametric mask may keep legacy zeros; nothing to reject
  }
  for (float v : m.parametric.channels) {
    if (!bits_finite(f32_bits(v))) return bad("parametric.channels");
  }
  for (float v : m.parametric.boost) {
    if (!bits_finite(f32_bits(v))) return bad("parametric.boost");
  }
  if (m.parametric.enabled) {
    static const char* const kHzFieldNames[4] = {"min", "low", "high", "max"};
    for (int ch : {10, 14}) {
      if (!(m.parametric.blendif & (1u << ch))) continue;
      for (int k = 0; k < 4; ++k) {
        const float v = m.parametric.channels[size_t(ch * 4 + k)];
        if (!bits_finite(f32_bits(v)) || v < 0.0f || v > 1.0f) {
          std::ostringstream os;
          os << "[INVALID_PARAMETRIC_HZ_RANGE] parametric.hz bounds must be normalized in [0.0, 1.0] "
             << "(degrees / 360.0); got " << kHzFieldNames[k] << "=" << std::setprecision(6) << v;
          if (bits_finite(f32_bits(v)) && v > 1.0f && v <= 360.0f) {
            os << " (for " << std::setprecision(6) << v << " deg use "
               << std::fixed << std::setprecision(4) << (v / 360.0f) << ")";
          }
          os << " in " << where << ".mask.parametric.hz." << kHzFieldNames[k];
          err = os.str();
          return false;
        }
      }
    }
  }
  for (const auto& s : m.shapes) {
    for (float v : {s.cx, s.cy, s.rx, s.ry, s.rotation, s.feather, s.opacity}) {
      if (!bits_finite(f32_bits(v))) return bad("shapes");
    }
    for (float v : s.points) {
      if (!bits_finite(f32_bits(v))) return bad("shapes.points");
    }
  }
  for (const auto& pt : m.ai.points) {
    for (float v : pt) {
      if (!bits_finite(f32_bits(v))) return bad("ai.points");
    }
  }
  for (float v : m.ai.box) {
    if (!bits_finite(f32_bits(v))) return bad("ai.box");
  }
  if (!bits_finite(f32_bits(m.ai.feather))) return bad("ai.feather");
  // `ai.mode` is the closed enum owned by the core catalog.
  if (m.ai.enabled && !is_supported_ai_mode(m.ai.mode)) {
    err = "unsupported ai.mode '" + m.ai.mode + "' in " + where +
          ".mask.ai.mode; supported modes: " + kSupportedAiModesList;
    return false;
  }
  if (m.ai.enabled && m.ai.mode == "text" && is_blank_str(m.ai.prompt)) {
    err = "[MISSING_AI_PROMPT] ai.mode 'text' requires a non-empty string 'prompt' in " + where +
          ".mask.ai.prompt";
    return false;
  }
  if (m.ai.enabled && m.ai.mode == "exemplar") {
    const bool box_ok = m.ai.has_box &&
                        m.ai.box[0] >= 0.0f && m.ai.box[1] >= 0.0f &&
                        m.ai.box[2] <= 1.0f && m.ai.box[3] <= 1.0f &&
                        m.ai.box[2] > m.ai.box[0] && m.ai.box[3] > m.ai.box[1];
    if (!box_ok) {
      err = "[MISSING_EXEMPLAR_BOX] ai.mode 'exemplar' requires normalized box [x0, y0, x1, y1] "
            "with x1 > x0 and y1 > y0 in " + where + ".mask.ai.box";
      return false;
    }
  }
  return true;
}

}  // namespace

bool validate_graph(const GradeGraph& graph, std::string& err) {
  err.clear();
  if (graph.schema_version != kGradeSchemaVersion) {
    err = "unsupported grade schema version " + std::to_string(graph.schema_version);
    return false;
  }
  for (const auto& v : graph.source.cam_to_rec2020) {
    if (!bits_finite(f32_bits(v))) {
      err = "non-finite float32 in source.cam_to_rec2020";
      return false;
    }
  }
  std::set<std::string> seen;
  for (size_t i = 0; i < graph.nodes.size(); ++i) {
    const GradeNode& n = graph.nodes[i];
    if (n.op.empty()) {
      err = "node[" + std::to_string(i) + "] has an empty operation name";
      return false;
    }
    const std::string id = n.op + "#" + std::to_string(n.instance);
    if (!seen.insert(id).second) {
      err = "duplicate node " + id + " (op/instance pairs must be unique)";
      return false;
    }
    const std::string where = "nodes[" + std::to_string(i) + "]";
    std::set<std::string> keys;
    for (const auto& p : n.params) {
      if (p.key.empty()) {
        err = where + " has a parameter with an empty key";
        return false;
      }
      if (!keys.insert(p.key).second) {
        err = where + " has a duplicate parameter key '" + p.key + "'";
        return false;
      }
      if (!check_param_value(p, where, err)) return false;
      if (n.op == "ai_mask" && p.key == "mode") {
        if (p.kind != ParamKind::String || !is_supported_ai_mode(p.str)) {
          err = "unsupported ai.mode '" + p.str + "' in " + where +
                ".params.mode; supported modes: " + kSupportedAiModesList;
          return false;
        }
      }
      if (n.op == "rasterfile" && p.key == "space") {
        if (p.kind != ParamKind::String || (p.str != "sensor" && p.str != "upright")) {
          err = "invalid rasterfile.space '" + p.str + "' in " + where +
                ".params.space (expected 'sensor' or 'upright')";
          return false;
        }
      }
    }
    if (n.op == "ai_mask") {
      std::string mode = "subject";
      std::string prompt;
      const GradeParamValue* box_p = nullptr;
      for (const auto& p : n.params) {
        if (p.key == "mode" && p.kind == ParamKind::String) mode = p.str;
        else if (p.key == "prompt" && p.kind == ParamKind::String) prompt = p.str;
        else if (p.key == "box") box_p = &p;
      }
      if (mode == "text" && is_blank_str(prompt)) {
        err = "[MISSING_AI_PROMPT] ai_mask mode 'text' requires a non-empty string 'prompt' in " +
              where + ".params.prompt";
        return false;
      }
      if (mode == "exemplar") {
        const bool box_ok = box_p && box_p->kind == ParamKind::Float32 && box_p->floats.size() == 4 &&
                            box_p->floats[0] >= 0.0f && box_p->floats[1] >= 0.0f &&
                            box_p->floats[2] <= 1.0f && box_p->floats[3] <= 1.0f &&
                            box_p->floats[2] > box_p->floats[0] && box_p->floats[3] > box_p->floats[1];
        if (!box_ok) {
          err = "[MISSING_EXEMPLAR_BOX] ai_mask mode 'exemplar' requires normalized box [x0, y0, x1, y1] "
                "with x1 > x0 and y1 > y0 in " + where + ".params.box";
          return false;
        }
      }
    }
    if (!bits_finite(f32_bits(n.blend.opacity)) || !bits_finite(f32_bits(n.blend.parameter))) {
      err = where + " has a non-finite blend parameter";
      return false;
    }
    if (n.mask) {
      if (!check_mask(*n.mask, where, err)) return false;
    }
  }
  // Cross-node validation: every enabled op referencing mask.raster must resolve
  // to an enabled `rasterfile` producer node with matching instance.
  std::set<int32_t> enabled_rasterfiles;
  for (const auto& n : graph.nodes) {
    if (n.op == "rasterfile" && n.enabled) enabled_rasterfiles.insert(n.instance);
  }
  for (size_t i = 0; i < graph.nodes.size(); ++i) {
    const GradeNode& n = graph.nodes[i];
    if (!n.enabled || !n.mask || !n.mask->raster.enabled) continue;
    const auto& rm = n.mask->raster;
    if (rm.source != "rasterfile" || enabled_rasterfiles.find(rm.instance) == enabled_rasterfiles.end()) {
      err = "[INVALID_RASTER_MASK_REF] nodes[" + std::to_string(i) + "] ('" + n.op +
            "') references mask.raster source='" + rm.source + "' instance=" +
            std::to_string(rm.instance) + ", but no enabled producer op 'rasterfile' with instance=" +
            std::to_string(rm.instance) + " exists in the grade. Add {\"op\":\"rasterfile\","
            "\"instance\":" + std::to_string(rm.instance) +
            ",\"params\":{\"path\":\"...\",\"space\":\"upright\"}}";
      return false;
    }
  }
  return true;
}

// Stable, deterministic parameter ordering shared by the binary hash encoder
// and every JSON emitter: sorted by key, insertion order preserved on ties.
std::vector<const GradeParamValue*> canonical_params(const GradeNode& node) {
  std::vector<const GradeParamValue*> out;
  out.reserve(node.params.size());
  for (const auto& p : node.params) out.push_back(&p);
  std::stable_sort(out.begin(), out.end(),
                   [](const GradeParamValue* a, const GradeParamValue* b) { return a->key < b->key; });
  return out;
}

GradeGraph normalize_graph(GradeGraph graph) {  for (auto& v : graph.source.cam_to_rec2020) v = fold_negative_zero(v);
  for (auto& n : graph.nodes) {
    for (auto& p : n.params) {
      for (auto& f : p.floats) f = fold_negative_zero(f);
    }
    n.blend.opacity = fold_negative_zero(n.blend.opacity);
    n.blend.parameter = fold_negative_zero(n.blend.parameter);
    if (!n.mask) continue;
    GradeMask& m = *n.mask;
    if (m.space.empty()) m.space = "upright";
    m.opacity = fold_negative_zero(m.opacity);
    for (auto& f : m.parametric.channels) f = fold_negative_zero(f);
    for (auto& f : m.parametric.boost) f = fold_negative_zero(f);
    for (auto& s : m.shapes) {
      s.cx = fold_negative_zero(s.cx);
      s.cy = fold_negative_zero(s.cy);
      s.rx = fold_negative_zero(s.rx);
      s.ry = fold_negative_zero(s.ry);
      s.rotation = fold_negative_zero(s.rotation);
      s.feather = fold_negative_zero(s.feather);
      s.opacity = fold_negative_zero(s.opacity);
      // Exactly one combination bit, always spelled out: a graph authored in code
      // may leave the redundant UNION bit off while the edit-spec parser (like
      // serialized blob) always sets it. Folding to a single canonical
      // op bit keeps both sides hashing and re-exporting identically.
      constexpr uint32_t kOpBits =
          MASK_STATE_INTERSECTION | MASK_STATE_DIFFERENCE | MASK_STATE_EXCLUSION | MASK_STATE_UNION;
      uint32_t op = s.state & kOpBits;
      if (op & MASK_STATE_INTERSECTION) op = MASK_STATE_INTERSECTION;
      else if (op & MASK_STATE_DIFFERENCE) op = MASK_STATE_DIFFERENCE;
      else if (op & MASK_STATE_EXCLUSION) op = MASK_STATE_EXCLUSION;
      else op = MASK_STATE_UNION;
      s.state = (s.state & ~kOpBits) | op;
      for (auto& f : s.points) f = fold_negative_zero(f);
    }
    for (auto& pt : m.ai.points) {
      for (auto& f : pt) f = fold_negative_zero(f);
    }
    for (auto& f : m.ai.box) f = fold_negative_zero(f);
    m.ai.feather = fold_negative_zero(m.ai.feather);
  }
  return graph;
}

std::string node_instance_key(const GradeNode& node) {
  return node.op + "#" + std::to_string(node.instance);
}

std::vector<std::string> changed_ops(const GradeGraph& before, const GradeGraph& after) {
  std::vector<std::string> out;
  auto key = [](const GradeNode& n) { return node_instance_key(n); };

  std::vector<std::string> before_keys;
  std::vector<std::string> after_keys;
  for (const auto& n : before.nodes) before_keys.push_back(key(n));
  for (const auto& n : after.nodes) after_keys.push_back(key(n));

  auto node_bytes = [](const GradeNode& n, std::vector<uint8_t>& out, std::string& err) {
    return encode_node(n, out, err);
  };

  auto find_node = [](const GradeGraph& g, const std::string& k) -> const GradeNode* {
    for (const auto& n : g.nodes) {
      if (node_instance_key(n) == k) return &n;
    }
    return nullptr;
  };

  for (const auto& k : before_keys) {
    const GradeNode* a = find_node(before, k);
    const GradeNode* b = find_node(after, k);
    if (b == nullptr) {
      out.push_back(k);  // removed
      continue;
    }
    std::vector<uint8_t> ba, bb;
    std::string e1, e2;
    if (!node_bytes(*a, ba, e1) || !node_bytes(*b, bb, e2) || ba != bb) out.push_back(k);
  }
  for (const auto& k : after_keys) {
    if (find_node(before, k) == nullptr) out.push_back(k);  // added
  }
  std::sort(out.begin(), out.end());
  out.erase(std::unique(out.begin(), out.end()), out.end());
  return out;
}

}  // namespace studio
}  // namespace bt
