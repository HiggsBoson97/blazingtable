/// P28-B6a — headless Linux Studio Kernel: the public StudioKernel API and the Studio
/// Kernel C ABI, in pure C++20 over the portable bt::ComputeEngine contract.
///
/// Parity with the Apple split (studio_kernel.mm + studio_handlers_*.mm): one method
/// registry (the same method names, fields, descriptions and JSON schema generator),
/// one JSON-RPC 2.0 envelope, one error table with typed codes and hints. The reads that
/// the Apple kernel does through Foundation become bt::JsonVal reads from core/json.h.
///
/// WHAT IS REAL HERE: every document/branch/commit verb runs on the shared pure C++
/// StudioStore, EditLedger, GradeGraph and .btgrade boundary (content-addressed objects,
/// expect_head compare-and-swap, hash-chained ledger), a render lowers the committed graph
/// through lower_graph_to_pipestate() and executes it on the HIP backend, and every hash
/// (graph, render key, pixels, file) is computed from the bytes the caller can observe.
///
/// WHAT FAILS LOUD HERE, AND IS NEVER FAKED: the CoreML/AI residency verbs (ai.*,
/// decisional.*, the AI mask/denoise/upscale passes), the GPU-only live scope texture
/// surface, and the solvers whose forward model does not exist on this backend
/// (grade.solve_match, the dust radar). Each returns a typed error from the same table
/// the Apple kernel uses — no placeholder pixels, no invented metrics, no silent success.

#include "studio/studio_kernel.h"

#include "studio/studio_capi.h"

#include "core/btgrade_codec.h"
#include "core/cull_policy.h"
#include "core/diff_grader.h"
#include "core/dust_radar.h"
#include "core/json.h"
#include "core/module_catalog.h"
#include "core/scene_intel.h"
#include "core/time_util.h"
#include "core/version.h"
#include "gpu/compute_engine.h"
#include "hip/hip_engine.h"
#include "platform/platform_compat.h"
#include "silicon/ai_residency.h"
#include "silicon/decisional_engine.h"
#include "silicon/media_export.h"
#include "studio/btgrade_boundary.h"
#include "studio/edit_ledger.h"
#include "studio/studio_store.h"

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
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <sys/stat.h>
#include <utility>
#include <vector>

namespace fs = std::filesystem;

namespace bt {
namespace studio {

namespace detail {

inline constexpr const char* kKernelVersion = BLAZINGTABLE_VERSION;
/// A note is documentation, not an engine operation: it is accepted by lowering and
/// excluded from the not_executed_ops audit.
inline constexpr const char* kStudioNoteOp = "studio_note";

/// Strict JSON value access over the shared parser.
// WHY: one bool would collapse "the caller omitted the field" and "the caller sent a
// WHY: boolean/string/NaN for it", and the second case must fail loudly instead of
// WHY: falling back to a default.
enum class JvNum { Missing, Invalid, Value };

struct JsonTextResult {
  bool ok = false;
  std::string text;
  RpcError code = RpcError::Ok;
  std::string cause;
};

const JsonVal* jv(const JsonVal* d, const char* key) {
  if (!d) return nullptr;
  return d->get(key);
}

std::string jstr(const JsonVal* v) {
  if (!v || !v->is_str()) return std::string();
  return v->str;
}

bool jv_str(const JsonVal* d, const char* key, std::string& out) {
  const JsonVal* v = jv(d, key);
  if (!v || !v->is_str()) return false;
  out = v->str;
  return true;
}

/// JSON numbers only: a JSON true/false is not a number, and a non-finite value can never
/// come from a legal JSON document, so both are rejected here.
bool jv_is_number(const JsonVal* v) {
  if (!v || !v->is_num()) return false;
  return std::isfinite(v->num);
}

JvNum jv_num_strict(const JsonVal* d, const char* key, double& out) {
  const JsonVal* v = jv(d, key);
  if (!v || v->kind == JsonVal::Null) return JvNum::Missing;
  if (!jv_is_number(v)) return JvNum::Invalid;
  const double dv = v->num;
  if (!std::isfinite(dv)) return JvNum::Invalid;
  out = dv;
  return JvNum::Value;
}

bool jv_num(const JsonVal* d, const char* key, double& out) {
  return jv_num_strict(d, key, out) == JvNum::Value;
}

bool jv_bool(const JsonVal* d, const char* key, bool& out) {
  const JsonVal* v = jv(d, key);
  if (!v) return false;
  if (v->is_bool()) {
    out = v->b;
    return true;
  }
  return false;
}

const JsonVal* jv_dict(const JsonVal* d, const char* key) {
  const JsonVal* v = jv(d, key);
  return (v && v->is_obj()) ? v : nullptr;
}

const JsonVal* jv_array(const JsonVal* d, const char* key) {
  const JsonVal* v = jv(d, key);
  return (v && v->is_arr()) ? v : nullptr;
}

std::string q(const std::string& s) { return "\"" + json_escape(s) + "\""; }

std::string fnum(float v) {
  if (!std::isfinite(v)) return "0";
  std::ostringstream os;
  os << std::setprecision(std::numeric_limits<float>::max_digits10) << v;
  return os.str();
}

bool reject_unknown(const JsonVal* params, const std::vector<const char*>& allowed,
                    std::string& bad) {
  if (!params) return true;
  for (const auto& entry : params->obj) {
    const std::string ks = entry.first;
    bool ok = false;
    for (const char* a : allowed) {
      if (ks == a) {
        ok = true;
        break;
      }
    }
    if (!ok) {
      bad = ks;
      return false;
    }
  }
  return true;
}

std::string join_list(const std::vector<const char*>& v) {
  std::string s;
  for (size_t i = 0; i < v.size(); ++i) {
    if (i) s += ", ";
    s += v[i];
  }
  return s;
}

std::string join_q(const std::vector<std::string>& v) {
  std::string s;
  for (size_t i = 0; i < v.size(); ++i) {
    if (i) s += ",";
    s += q(v[i]);
  }
  return s;
}

/// SAFETY: a serialization failure must never collapse into an empty mask JSON (which the
/// SAFETY: caller would only report as "not an object"); the typed result carries the cause.
JsonTextResult json_text_of(const JsonVal* obj) {
  JsonTextResult r;
  if (!obj) {
    r.code = RpcError::InvalidParam;
    r.cause = "value is nil";
    return r;
  }
  if (!obj->is_obj() && !obj->is_arr()) {
    r.code = RpcError::InvalidParam;
    r.cause = "value is not a serializable JSON object";
    return r;
  }
  r.ok = true;
  r.text = json_serialize(*obj);
  r.code = RpcError::Ok;
  return r;
}

bool has_nonfinite(const JsonVal* obj) {
  if (!obj) return false;
  if (obj->is_num()) return !std::isfinite(obj->num);
  if (obj->is_arr()) {
    for (const auto& e : obj->arr) {
      if (has_nonfinite(&e)) return true;
    }
    return false;
  }
  if (obj->is_obj()) {
    for (const auto& kv : obj->obj) {
      if (has_nonfinite(&kv.second)) return true;
    }
    return false;
  }
  return false;
}

RpcError rpc_error_from_prefix(const std::string& err) {
  if (err.rfind("UNKNOWN_METHOD", 0) == 0) return RpcError::UnknownMethod;
  if (err.rfind("UNKNOWN_FIELD", 0) == 0) return RpcError::UnknownField;
  if (err.rfind("INTERNAL", 0) == 0) return RpcError::Internal;
  if (err.rfind("DECODE_FAILED", 0) == 0) return RpcError::DecodeFailed;
  if (err.rfind("EXPORT_FAILED", 0) == 0) return RpcError::ExportFailed;
  if (err.rfind("RENDER_FAILED", 0) == 0) return RpcError::RenderFailed;
  if (err.rfind("MODEL_NOT_INSTALLED", 0) == 0) return RpcError::ModelNotInstalled;
  if (err.rfind("STORE_FAILURE", 0) == 0) return RpcError::StoreFailure;
  return RpcError::InvalidParam;
}

void append_extracted_hints(const std::string& msg, std::vector<std::string>& out) {
  for (const char* marker : {"Hint:", "hint:"}) {
    const size_t pos = msg.find(marker);
    if (pos == std::string::npos) continue;
    size_t start = pos + 5;
    while (start < msg.size() && msg[start] == ' ') ++start;
    if (start < msg.size()) {
      std::string extracted = msg.substr(start);
      if (extracted.back() == ')' && msg.rfind('(', pos) != std::string::npos) extracted.pop_back();
      out.push_back(std::move(extracted));
      break;
    }
  }
}

/// File / format helpers
struct FileStamp {
  uint64_t dev = 0;
  uint64_t ino = 0;
  uint64_t size = 0;
  int64_t mtime_ns = 0;
};

/// Streaming SHA-256 over a file: the platform shim hashes in 64 KiB chunks, so a 60+ MP
/// RAW never allocates the whole file and peak RSS stays flat regardless of source size.
bool sha256_file_streaming(const std::string& path, std::string& out_hash, uint64_t& out_size,
                           std::string& err) {
  struct stat st {};
  if (::stat(path.c_str(), &st) != 0) {
    err = std::string("cannot stat '") + path + "': " + std::strerror(errno);
    return false;
  }
  std::string herr;
  if (!platform::sha256_file(path, out_hash, herr)) {
    err = std::string("cannot hash '") + path + "': " + herr;
    return false;
  }
  out_size = uint64_t(st.st_size < 0 ? 0 : st.st_size);
  return true;
}

bool stat_file(const std::string& path, FileStamp& out) {
  struct stat st {};
  if (::stat(path.c_str(), &st) != 0) return false;
  out.dev = uint64_t(st.st_dev);
  out.ino = uint64_t(st.st_ino);
  out.size = uint64_t(st.st_size < 0 ? 0 : st.st_size);
#if defined(__APPLE__)
  /// EXT: the macOS struct stat spells the nanosecond field st_mtimespec; Linux spells it st_mtim.
  out.mtime_ns = int64_t(st.st_mtimespec.tv_sec) * 1000000000LL + int64_t(st.st_mtimespec.tv_nsec);
#else
  out.mtime_ns = int64_t(st.st_mtim.tv_sec) * 1000000000LL + int64_t(st.st_mtim.tv_nsec);
#endif
  return true;
}

bool same_stamp(const FileStamp& a, const FileStamp& b) {
  return a.dev == b.dev && a.ino == b.ino && a.size == b.size && a.mtime_ns == b.mtime_ns;
}

bool parse_format(const std::string& s, OutputFormat& out) {
  std::string l;
  for (char c : s) l.push_back(char(std::tolower(static_cast<unsigned char>(c))));
  if (l == "png") { out = OutputFormat::Png; return true; }
  if (l == "tif" || l == "tiff") { out = OutputFormat::Tiff; return true; }
  if (l == "jpg" || l == "jpeg") { out = OutputFormat::Jpeg; return true; }
  if (l == "heic" || l == "heif") { out = OutputFormat::Heic; return true; }
  return false;
}

bool parse_color_space(const std::string& s, OutputColorSpace& out, bool& display_p3) {
  std::string l;
  for (char c : s) l.push_back(char(std::tolower(static_cast<unsigned char>(c))));
  display_p3 = false;
  if (l == "srgb") { out = OutputColorSpace::SRGB; return true; }
  if (l == "display-p3" || l == "displayp3" || l == "p3" || l == "display_p3") {
    out = OutputColorSpace::DisplayP3;
    display_p3 = true;
    return true;
  }
  if (l == "adobe-rgb" || l == "adobergb" || l == "adobe_rgb") {
    out = OutputColorSpace::AdobeRGB;
    return true;
  }
  if (l == "rec2020" || l == "rec-2020" || l == "lin_rec2020") {
    out = OutputColorSpace::Rec2020;
    return true;
  }
  return false;
}

std::string default_ext(OutputFormat f) {
  switch (f) {
    case OutputFormat::Tiff: return "tif";
    case OutputFormat::Jpeg: return "jpg";
    case OutputFormat::Heic: return "heic";
    case OutputFormat::None:
    case OutputFormat::Png:
    default: return "png";
  }
}

bool supported_image_ext(const fs::path& p) {
  std::string e = p.extension().string();
  for (char& c : e) c = char(std::tolower(static_cast<unsigned char>(c)));
  return e == ".dng" || e == ".arw" || e == ".cr2" || e == ".cr3" || e == ".nef" ||
         e == ".raf" || e == ".orf" || e == ".rw2" || e == ".jpg" || e == ".jpeg" ||
         e == ".png" || e == ".tif" || e == ".tiff";
}

bool path_within(const fs::path& child, const fs::path& parent) {
  std::error_code ec;
  const fs::path c = fs::weakly_canonical(child, ec);
  if (ec) return false;
  const fs::path p = fs::weakly_canonical(parent, ec);
  if (ec) return false;
  auto ci = c.begin();
  for (auto pi = p.begin(); pi != p.end(); ++pi, ++ci) {
    if (ci == c.end() || *ci != *pi) return false;
  }
  return true;
}

std::string compact_json_ws(const std::string& json) {
  std::string out;
  out.reserve(json.size());
  bool in_str = false;
  bool esc = false;
  for (char c : json) {
    if (in_str) {
      out.push_back(c);
      if (esc) esc = false;
      else if (c == '\\') esc = true;
      else if (c == '"') in_str = false;
      continue;
    }
    if (c == '"') {
      in_str = true;
      out.push_back(c);
      continue;
    }
    if (c == ' ' || c == '\t' || c == '\n' || c == '\r') continue;
    out.push_back(c);
  }
  return out;
}

/// Source metrics / metadata
std::vector<std::string> collect_target_images(const std::string& path) {
  std::vector<std::string> targets;
  std::error_code dir_ec;
  if (fs::is_directory(path, dir_ec)) {
    for (const auto& entry : fs::directory_iterator(path, dir_ec)) {
      if (entry.is_regular_file(dir_ec) && supported_image_ext(entry.path())) {
        targets.push_back(entry.path().string());
      }
    }
    std::sort(targets.begin(), targets.end());
  } else if (supported_image_ext(fs::path(path))) {
    targets.push_back(path);
  }
  return targets;
}

float output_luma_at(const void* pixels, bool pack16, size_t index) {
  if (pack16) {
    const uint16_t* p = static_cast<const uint16_t*>(pixels) + index * 4;
    return (0.2126f * float(p[0]) + 0.7152f * float(p[1]) + 0.0722f * float(p[2])) / 65535.0f;
  }
  const uint8_t* p = static_cast<const uint8_t*>(pixels) + index * 4;
  return (0.2126f * float(p[0]) + 0.7152f * float(p[1]) + 0.0722f * float(p[2])) / 255.0f;
}

float median_of(std::vector<float> v) {
  if (v.empty()) return 0.0f;
  const size_t mid = v.size() / 2;
  std::nth_element(v.begin(), v.begin() + mid, v.end());
  return v[mid];
}

/// The readback is stride-sampled so a 60+ MP export costs ~8 MB of scratch, not a
/// full-resolution float copy: percentiles, clipping, focus and a robust noise estimate
/// need statistics, not every pixel.
constexpr size_t kMetricMaxSamples = size_t(1) << 21;

void compute_render_metrics(const void* pixels, uint32_t w, uint32_t h, bool pack16,
                            RenderMetrics& out) {
  out = RenderMetrics();
  if (!pixels || w == 0 || h == 0) return;
  const size_t npix = size_t(w) * size_t(h);
  const uint32_t stride = std::max<uint32_t>(
      1u, static_cast<uint32_t>(std::ceil(std::sqrt(double(npix) / double(kMetricMaxSamples)))));
  const uint32_t sw = std::max<uint32_t>(1u, w / stride);
  const uint32_t sh = std::max<uint32_t>(1u, h / stride);

  std::vector<float> luma(size_t(sw) * sh);
  uint64_t hist[256] = {0};
  uint64_t hi = 0, lo = 0;
  for (uint32_t y = 0; y < sh; ++y) {
    for (uint32_t x = 0; x < sw; ++x) {
      const float yv = output_luma_at(pixels, pack16, size_t(y) * stride * w + size_t(x) * stride);
      luma[size_t(y) * sw + x] = yv;
      hist[uint32_t(std::clamp(int(yv * 255.0f + 0.5f), 0, 255))]++;
      if (yv >= 0.995f) ++hi;
      if (yv <= 0.005f) ++lo;
    }
  }
  const uint64_t total = uint64_t(sw) * uint64_t(sh);
  out.samples = uint32_t(std::min<uint64_t>(total, 0xFFFFFFFFull));
  out.highlight_clip_pct = total ? float(100.0 * double(hi) / double(total)) : 0.0f;
  out.shadow_clip_pct = total ? float(100.0 * double(lo) / double(total)) : 0.0f;

  auto quantile = [&](double qv) -> float {
    const uint64_t target = std::max<uint64_t>(1, uint64_t(qv * double(total)));
    uint64_t acc = 0;
    for (int i = 0; i < 256; ++i) {
      acc += hist[i];
      if (acc >= target) return float(i) / 255.0f;
    }
    return 1.0f;
  };
  out.p01 = quantile(0.01);
  out.p05 = quantile(0.05);
  out.p50 = quantile(0.50);
  out.p95 = quantile(0.95);
  out.p99 = quantile(0.99);

  /// 4-neighbor Laplacian on the sampled luma grid: RMS gives a normalized focus score,
  /// the median of |response| gives a robust white-noise sigma estimate
  /// (median(|L|) = 0.6745 * sigma * sqrt(20) for Gaussian noise).
  if (sw > 2 && sh > 2) {
    std::vector<float> abs_lap;
    abs_lap.reserve(size_t(sw - 2) * size_t(sh - 2));
    double sum_sq = 0.0;
    for (uint32_t y = 1; y + 1 < sh; ++y) {
      for (uint32_t x = 1; x + 1 < sw; ++x) {
        const size_t i = size_t(y) * sw + x;
        const float lap = 4.0f * luma[i] - luma[i - 1] - luma[i + 1] - luma[i - sw] - luma[i + sw];
        sum_sq += double(lap) * double(lap);
        abs_lap.push_back(std::fabs(lap));
      }
    }
    if (!abs_lap.empty()) {
      const double rms = std::sqrt(sum_sq / double(abs_lap.size()));
      out.sharpness = float(std::clamp(rms / 0.10, 0.0, 1.0));
      const float med = median_of(abs_lap);
      out.noise_estimate = float(std::clamp(double(med) / (0.6745 * std::sqrt(20.0)), 0.0, 1.0));
    }
  }
}

std::string metrics_json(const RenderMetrics& m) {
  std::ostringstream os;
  os << "{\"p01\":" << fnum(m.p01) << ",\"p05\":" << fnum(m.p05)
     << ",\"p50\":" << fnum(m.p50) << ",\"p95\":" << fnum(m.p95)
     << ",\"p99\":" << fnum(m.p99)
     << ",\"highlight_clip_pct\":" << fnum(m.highlight_clip_pct)
     << ",\"shadow_clip_pct\":" << fnum(m.shadow_clip_pct)
     << ",\"sharpness\":" << fnum(m.sharpness)
     << ",\"noise_estimate\":" << fnum(m.noise_estimate)
     << ",\"nan_count\":" << m.nan_count
     << ",\"inf_count\":" << m.inf_count
     << ",\"samples\":" << m.samples << "}";
  return os.str();
}

/// Grade graph / boundary helpers
std::string catalog_op_list() {
  std::string out;
  for (const auto& m : engine_op_catalog()) {
    if (!out.empty()) out += ", ";
    out += m.op;
  }
  return out;
}

bool parse_actor_info(const JsonVal* p, const ActorInfo& defaults, ActorInfo& out,
                      std::string& err) {
  out = defaults;
  const JsonVal* a = jv_dict(p, "actor");
  if (!a) return true;
  std::string kind;
  if (jv_str(a, "kind", kind)) {
    if (kind != "human" && kind != "agent" && kind != "system") {
      err = "INVALID_PARAM: actor.kind must be one of human|agent|system";
      return false;
    }
    out.kind = kind;
  }
  std::string id;
  if (jv_str(a, "id", id)) out.id = id;
  std::string model;
  if (jv_str(a, "model", model)) out.model = model;
  return true;
}

std::string warnings_json(const std::vector<BoundaryWarning>& warnings) {
  std::ostringstream os;
  os << "[";
  for (size_t i = 0; i < warnings.size(); ++i) {
    const BoundaryWarning& w = warnings[i];
    if (i) os << ",";
    os << "{\"code\":" << q(w.code) << ",\"operation\":" << q(w.operation)
       << ",\"message\":" << q(w.message) << "}";
  }
  os << "]";
  return os.str();
}

/// Method surface (the single authority for the dispatcher and agent.describe)
struct MethodSpecEntry {
  const char* name;
  std::vector<const char*> fields;
  const char* desc;
  const char* required;
};

const std::vector<MethodSpecEntry>& method_registry() {
  static const std::vector<MethodSpecEntry> kRegistry = {
      {"studio.describe", {"doc"}, "Lists every Studio Kernel method, its accepted fields and the GPU/store identity.", ""},
      {"studio.status", {"doc"}, "Reports version, GPU, store, decode_count and every open document.", ""},
      {"scopes.inspect", {"doc"}, "Returns the live GPU pro scope metrics of the most recent drawable render (vectorscope skin-line %, mean hue/chroma, gamut out-of-gamut %, luma min/p50/max) with zero pixel readback.", ""},
      {"ai.cache_status", {"doc"}, "Reports the Warm-AI CoreML residency cache: resident models and bytes, hits, misses, load ms, LRU/idle/explicit evictions and process RSS.", ""},
      {"ai.prewarm", {"doc", "models", "masks"}, "Loads the CoreML models a shoot needs into the bounded Warm-AI residency cache so the first photo is a warm hit.", ""},
      {"ai.evict", {"doc", "model"}, "Evicts idle resident CoreML models (every one when 'model' is omitted); never evicts a model running inference.", ""},
      {"ai.cache_precompute", {"doc", "branch", "commit", "masks", "width", "height"}, "Pre-ingests a frame's SAM 3.1 FPN tensors and (when a mask needs it) BiRefNet v2 matte into the .btcache feature store for the open document, returning feature-cache telemetry.", ""},
      {"ai.cache_evict", {"doc", "budget_mb", "all"}, "Evicts .btcache neural feature entries: all of them with 'all', or the least-recently-used ones down to 'budget_mb' (configured budget when omitted).", ""},
      {"doc.open", {"doc", "path", "branch"}, "Attaches a RAW/RGB source to a document and decodes it once into the shared zero-copy cache.", "\"path\""},
      {"doc.close", {"doc"}, "Releases the document and its unreferenced decoded source.", ""},
      {"doc.get", {"doc", "branch", "commit"}, "Returns the graph, actor and provenance of a branch head or commit.", ""},
      {"doc.log", {"doc", "branch", "limit"}, "Lists the undo/redo/branch reflog entries for a branch, newest first.", ""},
      {"doc.diff", {"doc", "from", "to"}, "Reports the changed operations and graph hashes between two commits.", "\"from\",\"to\""},
      {"doc.inspect", {"doc", "branch", "commit", "output"}, "Returns source EXIF, the committed graph and quantitative render telemetry (p01-p99 luma, clip %, sharpness, noise, NaN/Inf audit) without writing a file.", ""},
      {"branch.create", {"doc", "name", "from"}, "Creates a named branch pointer from a commit (no pixel work, no re-decode).", "\"name\""},
      {"branch.list", {"doc"}, "Lists every branch with its head commit and which one is checked out.", ""},
      {"branch.checkout", {"doc", "name"}, "Moves HEAD to an existing branch.", "\"name\""},
      {"branch.delete", {"doc", "name"}, "Removes a branch ref (refuses to delete the checked out branch).", "\"name\""},
      {"grade.apply", {"doc", "branch", "expect_head", "ops", "actor", "message", "timestamp", "prompt", "request_id"}, "Commits a declarative ops list with expect_head compare-and-swap and AI Edit Ledger provenance.", "\"ops\",\"expect_head\""},
      {"grade.patch", {"doc", "branch", "expect_head", "patches", "actor", "message", "timestamp", "prompt", "request_id"}, "Applies an ordered add_instance/remove/enable/disable/set patch list in one expect_head compare-and-swap commit with AI Edit Ledger provenance.", "\"patches\",\"expect_head\""},
      {"grade.validate", {"doc", "branch", "commit", "ops"}, "Checks a graph lowers to the Metal pipeline and whether .btgrade represents it losslessly.", ""},
      {"grade.undo", {"doc", "branch"}, "Steps the branch head back one reflog entry.", ""},
      {"grade.redo", {"doc", "branch"}, "Steps the branch head forward one reflog entry.", ""},
      {"grade.import", {"doc", "path", "branch", "actor", "message", "timestamp"}, "Imports a .btgrade sidecar or declarative JSON edit spec as a commit on the branch.", "\"path\""},
      {"grade.export", {"doc", "branch", "commit", "path", "allow_lossy"}, "Exports a commit to a native .btgrade document, refusing Studio-only constructs unless allow_lossy is set.", ""},
      {"batch.apply", {"path", "paths", "out_dir", "ops", "output", "actor", "message", "timestamp", "prompt", "request_id"}, "Applies one ops list to many sources, rendering each to out_dir with transient documents; never writes into the source RAW directory.", "\"paths\",\"ops\""},
      {"shoot.cull", {"path", "limit", "decisional", "fast", "strictness", "cull_to_target"}, "Read-only parallel Apple Vision + Metal culling of a directory: focus, faces, eyes-open, exposure and a ranked JSON. Optional 'decisional' asks hs-decide-1-flash (MLX Q8) through the resident helper and fails loudly with MODEL_NOT_INSTALLED when the bundle is absent.", "\"path\""},
      /// P22-A — warm hs-decide-1-flash residency control (no document required)
      {"decisional.status", {"doc"}, "Reports the lightweight warm residency status of hs-decide-1-flash: running, resident, paused_for_scrub, model_id, cold_start_ms and warm_infer_count.", ""},
      {"decisional.warm", {"doc"}, "Starts the resident hs-decide-1-flash helper (MLX Q8) and loads its weights; subsequent culls skip the cold start. Fails loudly with MODEL_NOT_INSTALLED when the bundle or MLX runtime is absent.", ""},
      {"decisional.evict", {"doc"}, "Releases the MX weights held by the resident helper while keeping the helper process alive; the next inference reloads them.", ""},
      {"decisional.scrub", {"doc", "active"}, "Toggles the cooperative render-pause gate: decisional inference stays paused while the darkroom scrubs and resumes when scrub ends.", "\"active\""},
      /// P18 Track A — cross-photo sensor dust radar (read-only over the sources)
      {"dust.detect", {"paths", "path", "sensitivity", "min_frames"}, "Cross-photo sensor dust radar: read-only attenuation-median across compatible frames, returns sensor-space retouch heal spots with confidence and a clean source point.", "\"paths\""},
      {"grade.solve_match", {"source", "reference", "anchor", "references", "skin_weight", "max_dim", "iters", "solve_temperature", "solve_curves", "solve_colorslice", "solve_skinuniformity"}, "Differentiable Metal FP32 inverse grading: fits editable .btgrade ops (no black-box LUTs) against a reference or shoot anchor frame.", "\"source\",\"reference\""},
      {"render", {"doc", "branch", "commit", "output", "out_path", "view", "cache_only", "include_metrics"}, "Renders a commit and returns render_key, pixels_sha256, file_sha256 and the audit counters.", ""},
      {"render.compare", {"doc", "a", "b", "output"}, "Renders two commits with identical output specs and reports whether pixels are bit-identical.", "\"a\",\"b\""},
      {"ledger.list", {"doc", "limit"}, "Returns the hash-chained ledger entries for the document.", ""},
      {"ledger.verify", {"doc"}, "Recomputes the ledger hash chain and reports tampering.", ""},
  };
  return kRegistry;
}

std::vector<const char*> method_fields(const std::string& m) {
  for (const auto& entry : method_registry()) {
    if (m == entry.name) return entry.fields;
  }
  return {};
}

bool kernel_field_known(const std::string& method, const std::string& field) {
  for (const char* f : method_fields(method)) {
    if (field == f) return true;
  }
  return false;
}

std::string arg_type_name(const std::string& method, const char* field) {
  const std::string f = field;
  if (f == "ops") return "array of {op, enabled?, instance?, multi_name?, params?}";
  if (f == "actor") return "object {kind, id, model}";
  if (f == "output")
    return "object {color_space, bit_depth, width, height, format, quality, roi?, icc_path?}";
  if (f == "patches") return "array of {action, op?, instance?, params?, ops?}";
  if (f == "paths") return "array of file paths";
  if (f == "models")
    return "array of model ids (ansel_raw_denoise, scunet_rgb_denoise, realplksr_2x, realplksr_4x)";
  if (f == "masks") return "array of {mode, prompt?} ai_mask specs (SAM 3.1 + BiRefNet v2)";
  if (f == "model") return "string (resident model id; omit to evict every idle model)";
  if (f == "out_dir") return "string (output directory, never a source RAW dir)";
  if (f == "sensitivity") return "number [0..1] (dust.detect detection sensitivity)";
  if (f == "min_frames") return "integer (dust.detect: frames required, default 3)";
  if (f == "source") return "string (read-only source RAW/RGB path)";
  if (f == "reference" || f == "anchor") return "string (reference / shoot anchor frame path)";
  if (f == "references") return "array of file paths (multiple anchor frames, averaged)";
  if (f == "skin_weight") return "number [0..1] (grade.solve_match skin-tone loss weight, default 0.5)";
  if (f == "max_dim") return "integer [128..512] (grade.solve_match analysis pyramid long edge, default 256)";
  if (f == "iters") return "integer [1..128] (grade.solve_match L-BFGS schedule length, default 48)";
  if (f == "view") return "object {edr, zebras, soft_proof, soft_proof_profile, zoom, gamut_warning, soft_proof_icc_path}";
  if (f == "expect_head") return "string (head commit hash or \"*\")";
  if (f == "limit") return "integer";
  if (f == "decisional") return "boolean (default false: telemetry-only culling without the model)";
  if (f == "fast") return "boolean (default false: 384 px decisional long side instead of 512)";
  if (f == "strictness") return "string (lenient|moderate|strict|extreme cull policy preset)";
  if (f == "cull_to_target") return "integer [10..60] (non-destructive pick percentage)";
  if (f == "active") return "boolean (decisional.scrub: pause inference while interactive scrubbing runs)";
  if (f == "allow_lossy") return "boolean (default false: refuse Studio-only constructs)";
  if (f == "cache_only") return "boolean";
  if (f == "include_metrics") return "boolean";
  if (f == "a" || f == "b") return "string (branch, HEAD, or commit hash)";
  (void)method;
  return "string";
}

/// JSON Schema type for a field, derived from the same human accepts string so there is
/// exactly one type table.
std::string field_json_type(const std::string& accepts) {
  if (accepts.rfind("array", 0) == 0) return "array";
  if (accepts.rfind("object", 0) == 0) return "object";
  if (accepts.rfind("boolean", 0) == 0) return "boolean";
  if (accepts.rfind("integer", 0) == 0) return "integer";
  return "string";
}

}  // namespace detail

using namespace detail;

namespace detail {

/// The engine that runs a document render on this host: the AMD HIP backend behind the
/// portable compute-engine contract. RenderResult / RenderMetrics / RpcResponse come from
/// studio_kernel.h, so the Linux kernel reports the same product shape as the Apple one.
constexpr const char* kLinuxBackendName = "hip";

}  // namespace detail

struct StudioKernel::Impl {
  struct CachedSource {
    bool valid = false;
    std::string content_hash;      // SHA-256 of the source file bytes (path free)
    std::string source_identity;   // sensor fingerprint actually rendered
    FileStamp stamp;               // (dev, ino, size, mtime_ns) of the hashed bytes
    uint64_t last_used_tick = 0;   // monotonic LRU stamp (0 == never touched)
    uint64_t hashed_bytes = 0;
  };

  struct DocState {
    std::string doc_id;
    std::string raw_path;
    std::string source_hash;
    std::string source_identity;
    std::string attached_hash;
    std::unique_ptr<ComputeEngine> engine;
    std::unique_ptr<StudioStore> store;
    std::unique_ptr<EditLedger> ledger;
    RawImageInfo info;
  };

  struct CommitOutcome {
    std::string branch;
    std::string commit;
    std::string graph_hash;
    std::string prev_commit;
    ActorInfo actor;
    std::vector<std::string> changed;
    uint64_t ledger_seq = 0;
    std::string ledger_entry_hash;
    size_t op_count = 0;
  };

  struct CloseTelemetry {
    bool released_source = false;
    uint64_t cached_sources = 0;
    uint64_t cache_bytes = 0;
    uint64_t device_allocated_bytes = 0;
  };

  std::string store_dir;
  std::string metallib;
  std::string backend;
  std::map<std::string, CachedSource> sources;  // keyed by normalized absolute path
  std::map<std::string, std::shared_ptr<DocState>> docs;
  std::string last_rendered_doc;
  uint64_t decode_count = 0;
  uint32_t max_cached_sources = 12;
  uint64_t cache_mb = 0;
  uint64_t eviction_tick = 0;
  uint64_t evictions = 0;
  std::mutex mu;

  /// True once init() has chosen a store root; the Linux kernel needs no GPU device to be
  /// addressable (a document render creates its own backend on demand).
  bool initialized() const { return !store_dir.empty(); }

  std::vector<std::string> methods() const {
    std::vector<std::string> out;
    out.reserve(method_registry().size());
    for (const auto& entry : method_registry()) out.emplace_back(entry.name);
    return out;
  }

  std::string error_json(RpcError code, const std::string& message, const std::string& id_json,
                         const std::vector<std::string>& hints) {
    std::vector<std::string> effective = hints;
    if (effective.empty()) {
      append_extracted_hints(message, effective);
      effective.push_back(rpc_error_hint(code));
    }
    std::ostringstream os;
    os << "{\"jsonrpc\":\"2.0\",\"id\":" << (id_json.empty() ? "null" : id_json)
       << ",\"error\":{\"code\":" << rpc_error_json_code(code) << ",\"message\":" << q(message)
       << ",\"data\":{\"type\":" << q(rpc_error_name(code)) << ",\"hints\":["
       << join_q(effective) << "]}}}";
    return os.str();
  }

  DocState* doc(const std::string& id, RpcError& code, std::string& err) {
    auto it = docs.find(id);
    if (it == docs.end()) {
      code = RpcError::DocNotFound;
      err = "no open document '" + id + "'";
      return nullptr;
    }
    code = RpcError::Ok;
    return it->second.get();
  }

  /// Source cache: the file on disk is authoritative. The cached entry is re-validated
  /// against (dev, ino, size, mtime_ns) on every use, so a rewritten source re-hashes and
  /// re-decodes instead of rendering yesterday's pixels.
  CachedSource* ensure_source(const std::string& path, RpcError& code, std::string& err) {
    code = RpcError::Ok;
    err.clear();
    std::error_code ec;
    const fs::path abs = fs::absolute(path, ec);
    const std::string key = ec ? path : abs.lexically_normal().string();

    FileStamp stamp;
    if (!stat_file(key, stamp)) {
      code = RpcError::DecodeFailed;
      err = "cannot stat source file: " + path;
      return nullptr;
    }
    auto it = sources.find(key);
    if (it != sources.end() && it->second.valid) {
      if (same_stamp(it->second.stamp, stamp)) {
        it->second.last_used_tick = ++eviction_tick;
        return &it->second;
      }
      release_source(key, /*count_eviction=*/false);
    }

    std::string content_hash;
    uint64_t hashed_bytes = 0;
    std::string herr;
    if (!sha256_file_streaming(key, content_hash, hashed_bytes, herr)) {
      code = RpcError::DecodeFailed;
      err = "cannot hash source file: " + herr;
      return nullptr;
    }

    CachedSource cs;
    cs.content_hash = content_hash;
    cs.source_identity = content_hash.substr(0, 16);
    cs.stamp = stamp;
    cs.hashed_bytes = hashed_bytes;
    cs.valid = true;
    cs.last_used_tick = ++eviction_tick;
    auto ins = sources.emplace(key, std::move(cs));
    CachedSource* out = &ins.first->second;
    enforce_cache_limits(key);
    return out;
  }

  /// WHY: on this backend the decoded sensor plane lives inside the compute engine, so the
  /// WHY: cache budget is accounted in source bytes — the number the LRU can actually bound
  /// WHY: without pretending to know the backend's device allocation.
  uint64_t cache_bytes() const {
    uint64_t total = 0;
    for (const auto& entry : sources) total += entry.second.hashed_bytes;
    return total;
  }

  /// Evicts one decoded source: every document still holding it has its engine detached
  /// first, so the device buffers derived from it are actually released. A later render or
  /// open of that document transparently re-decodes via attach_source().
  void release_source(const std::string& key, bool count_eviction = true) {
    for (auto& kv : docs) {
      if (kv.second->raw_path != key) continue;
      kv.second->engine.reset();
      kv.second->attached_hash.clear();
      if (last_rendered_doc == kv.first) last_rendered_doc.clear();
    }
    sources.erase(key);
    if (count_eviction) ++evictions;
  }

  void enforce_cache_limits(const std::string& active_key) {
    const uint64_t cap_bytes = cache_mb * 1024ull * 1024ull;
    for (;;) {
      bool over = false;
      if (max_cached_sources > 0 && sources.size() > max_cached_sources) over = true;
      /// A byte budget may never evict the last resident source: at least one active
      /// source always stays resident so a render can proceed.
      if (!over && cap_bytes > 0 && sources.size() > 1 && cache_bytes() > cap_bytes) over = true;
      if (!over) return;
      std::string victim;
      uint64_t oldest = std::numeric_limits<uint64_t>::max();
      for (const auto& entry : sources) {
        if (entry.first == active_key) continue;
        if (entry.second.last_used_tick < oldest) {
          oldest = entry.second.last_used_tick;
          victim = entry.first;
        }
      }
      if (victim.empty()) return;
      release_source(victim);
    }
  }

  bool make_engine(DocState& d, std::string& err) {
    if (d.engine) return true;
    auto engine = std::make_unique<HipEngine>();
    if (!engine->init(err)) return false;
    d.engine = std::move(engine);
    return true;
  }

  /// Attaches the decoded source to the document. The content hash is the identity: a
  /// changed file (or a re-created engine) forces a fresh load_raw().
  bool attach_source(DocState& d, RpcError& code, std::string& err) {
    code = RpcError::Ok;
    CachedSource* cs = ensure_source(d.raw_path, code, err);
    if (!cs) return false;
    if (d.source_hash != cs->content_hash || d.source_identity != cs->source_identity) {
      d.source_hash = cs->content_hash;
      d.source_identity = cs->source_identity;
      d.attached_hash.clear();
    }
    if (d.attached_hash == d.source_hash && d.engine && d.engine->has_raw()) return true;
    std::string eerr;
    if (!make_engine(d, eerr)) {
      code = RpcError::RenderFailed;
      err = eerr;
      return false;
    }
    std::string lerr;
    if (!d.engine->load_raw(d.raw_path, lerr)) {
      code = RpcError::DecodeFailed;
      err = lerr;
      return false;
    }
    ++decode_count;
    d.attached_hash = d.source_hash;
    d.info = d.engine->raw_info();
    return true;
  }

  void fill_source(DocState& d, GradeGraph& g) const {
    g.source.kind = d.info.is_rgb_input ? "rgb" : "raw";
    g.source.identity = d.source_identity;
    g.source.width = d.info.width;
    g.source.height = d.info.height;
    g.source.exif_orientation = d.info.exif_orientation;
    g.source.camera_make = d.info.make;
    g.source.camera_model = d.info.model;
    for (int i = 0; i < 9; ++i) g.source.cam_to_rec2020[size_t(i)] = d.info.cam_to_rec2020[size_t(i)];
  }

  /// Opens (or re-attaches) a document. This is the ONE open path: doc.open and the
  /// transient targets of batch.apply share it, so cache limits, store init and source
  /// attach behave identically everywhere.
  std::shared_ptr<DocState> open_doc(const std::string& doc_id, const std::string& path,
                                     RpcError& code, std::string& err) {
    code = RpcError::Ok;
    std::error_code ec;
    if (!fs::exists(path, ec)) {
      code = RpcError::DecodeFailed;
      err = "DECODE_FAILED: no such file: " + path;
      return nullptr;
    }
    CachedSource* cs = ensure_source(path, code, err);
    if (!cs) return nullptr;

    auto it = docs.find(doc_id);
    std::shared_ptr<DocState> d;
    if (it != docs.end()) {
      d = it->second;
    } else {
      d = std::make_shared<DocState>();
      d->doc_id = doc_id;
      d->store = std::make_unique<StudioStore>(store_dir, doc_id);
      if (!d->store->init(err)) {
        code = RpcError::StoreFailure;
        return nullptr;
      }
      d->ledger = std::make_unique<EditLedger>(d->store->ledger_path());
      docs.emplace(doc_id, d);
    }
    d->raw_path = fs::absolute(path, ec).lexically_normal().string();
    d->source_hash = cs->content_hash;
    d->source_identity = cs->source_identity;
    if (!attach_source(*d, code, err)) return nullptr;
    return d;
  }

  CloseTelemetry close_doc(const std::string& doc_id) {
    CloseTelemetry tel;
    auto it = docs.find(doc_id);
    if (it == docs.end()) return tel;
    const std::string path = it->second->raw_path;
    docs.erase(it);
    if (last_rendered_doc == doc_id) last_rendered_doc.clear();
    bool referenced = false;
    for (const auto& entry : docs) {
      if (entry.second->raw_path == path) referenced = true;
    }
    if (!referenced) {
      const auto src = sources.find(path);
      if (src != sources.end()) {
        sources.erase(src);
        tel.released_source = true;
      }
    }
    tel.cached_sources = sources.size();
    tel.cache_bytes = cache_bytes();
    tel.device_allocated_bytes = 0;
    return tel;
  }

  /// Reference resolution: branch name, HEAD/@ or a 64-hex commit hash.
  bool resolve_ref(DocState& d, const std::string& ref_in, const std::string& branch_fallback,
                   std::string& out_commit, std::string& out_graph_hash, RpcError& code,
                   std::string& err) {
    code = RpcError::Ok;
    std::string ref = ref_in;
    if (ref.empty()) ref = branch_fallback;
    if (ref.empty()) {
      std::string head;
      if (!d.store->head_branch(head, err)) {
        code = RpcError::StoreFailure;
        return false;
      }
      ref = head;
    }
    std::string commit;
    const bool is_hex = ref.size() == 64 && ref.find_first_not_of("0123456789abcdef") == std::string::npos;
    if (ref == "HEAD" || ref == "@") {
      if (!d.store->head_commit(commit, err)) {
        code = RpcError::StoreFailure;
        return false;
      }
    } else if (is_hex) {
      commit = ref;
    } else {
      std::string cerr;
      if (!d.store->branch_head(ref, commit, cerr)) {
        code = RpcError::BranchNotFound;
        err = "no branch '" + ref + "'";
        return false;
      }
    }
    if (commit.empty()) {
      code = RpcError::CommitNotFound;
      err = "ref '" + ref + "' has no commit yet (unborn branch)";
      return false;
    }
    if (!d.store->has_object(commit)) {
      code = RpcError::CommitNotFound;
      err = "commit '" + commit + "' not in store";
      return false;
    }
    GradeGraph g;
    std::string gh, gerr;
    if (!d.store->graph_of_commit(commit, g, gh, gerr)) {
      code = RpcError::CommitNotFound;
      err = gerr;
      return false;
    }
    out_commit = commit;
    out_graph_hash = gh;
    return true;
  }

  /// Grade ops JSON -> one GradeNode. The accepted op/param surface is the engine catalog
  /// (engine_op_catalog / find_engine_op): the same table that powers schema ops,
  /// lower_edit_spec() and the .btgrade boundary, so the Linux kernel cannot drift.
  int lower_op(const std::string& op, const JsonVal* spec, int32_t exif_orientation,
               GradeNode& out, std::string& err) {
    out = GradeNode();
    out.op = op;
    if (!jv_bool(spec, "enabled", out.enabled)) out.enabled = true;
    double inst = 0;
    if (jv_num(spec, "instance", inst)) out.instance = static_cast<int32_t>(inst);
    jv_str(spec, "multi_name", out.multi_name);

    if (op == kStudioNoteOp) {
      GradeNode n;
      n.op = kStudioNoteOp;
      jv_str(spec, "text", n.multi_name);
      out = std::move(n);
      return 0;
    }

    const EngineOpMeta* meta = find_engine_op(op);
    if (meta == nullptr) {
      err = "UNKNOWN_METHOD: unknown operation '" + op + "' (accepted: " + catalog_op_list() + ")";
      return static_cast<int>(RpcError::UnknownMethod);
    }

    const JsonVal* params = jv_dict(spec, "params");
    if (!params) params = spec;

    /// Reject unknown parameters before touching the graph. Every accepted key comes from
    /// the engine catalog (canonical keys plus their published aliases).
    {
      std::vector<const char*> allowed = {"op", "enabled", "instance", "multi_name", "params", "mask"};
      std::vector<std::string> alias_keys;
      for (const auto& pm : meta->params) {
        if (pm.alias_of.empty() || pm.alias_of.find('[') != std::string::npos) continue;
        for (const auto& other : meta->params) {
          if (other.key == pm.alias_of) alias_keys.push_back(pm.alias_of);
        }
      }
      for (const auto& pm : meta->params) allowed.push_back(pm.key.c_str());
      for (const auto& k : alias_keys) allowed.push_back(k.c_str());
      std::string bad;
      if (!reject_unknown(params, allowed, bad)) {
        err = "UNKNOWN_FIELD: " + op + " has no parameter '" + bad + "'";
        return static_cast<int>(RpcError::UnknownField);
      }
    }

    /// The catalog publishes every alias as its own entry (ev, alias_of "exposure"). Only
    /// the canonical entry may be stored: resolving the alias entry's fallback would write
    /// the same value twice, which breaks exact param equality and doubles the wire bytes.
    std::vector<std::pair<std::string, std::string>> canonical_aliases;
    for (const auto& pm : meta->params) {
      if (pm.alias_of.empty() || pm.alias_of.find('[') != std::string::npos) continue;
      const bool has_canonical =
          std::any_of(meta->params.begin(), meta->params.end(), [&](const EngineParamMeta& c) {
            return c.key == pm.alias_of && c.alias_of.empty();
          });
      if (!has_canonical) continue;
      canonical_aliases.emplace_back(pm.alias_of, pm.key);
    }
    auto is_alias_entry = [&](const std::string& key) {
      return std::any_of(canonical_aliases.begin(), canonical_aliases.end(),
                         [&](const std::pair<std::string, std::string>& ca) { return ca.second == key; });
    };

    /// Store parameters in catalog order, under their canonical key, so the graph (and
    /// therefore its content hash) is identical no matter which alias an agent used.
    for (const auto& pm : meta->params) {
      if (is_alias_entry(pm.key)) continue;
      const JsonVal* v = jv(params, pm.key.c_str());
      if (v == nullptr) {
        for (const auto& ca : canonical_aliases) {
          if (ca.first != pm.key) continue;
          v = jv(params, ca.second.c_str());
          if (v != nullptr) break;
        }
      }
      if (v == nullptr) continue;
      const std::string where = op + "." + pm.key;
      if (pm.type == "string") {
        if (!v->is_str()) {
          err = "INVALID_PARAM: " + where + " must be a string";
          return static_cast<int>(RpcError::InvalidParam);
        }
        out.params.push_back(GradeParamValue::string_of(pm.key, v->str));
        continue;
      }
      if (pm.type == "boolean") {
        if (!v->is_bool()) {
          err = "INVALID_PARAM: " + where + " must be a boolean";
          return static_cast<int>(RpcError::InvalidParam);
        }
        out.params.push_back(GradeParamValue::boolean_of(pm.key, v->b));
        continue;
      }
      if (pm.type == "points") {
        if (!v->is_arr()) {
          err = "INVALID_PARAM: " + where + " must be an array of {x, y, label} objects";
          return static_cast<int>(RpcError::InvalidParam);
        }
        std::vector<float> flat;
        for (const auto& e : v->arr) {
          if (e.is_obj()) {
            double x = 0.5, y = 0.5, label = 1;
            if (!jv_num(&e, "x", x) || !jv_num(&e, "y", y)) {
              err = "INVALID_PARAM: " + where + " entries need numeric x and y";
              return static_cast<int>(RpcError::InvalidParam);
            }
            jv_num(&e, "label", label);
            flat.push_back((float)x);
            flat.push_back((float)y);
            flat.push_back((float)label);
            continue;
          }
          if (e.is_arr() && e.arr.size() >= 2) {
            const size_t n = e.arr.size() >= 3 ? 3 : 2;
            for (size_t i = 0; i < n; ++i) {
              if (!jv_is_number(&e.arr[i])) {
                err = "INVALID_PARAM: " + where +
                      " array entries must contain only finite JSON numbers";
                return static_cast<int>(RpcError::InvalidParam);
              }
            }
            flat.push_back((float)e.arr[0].num);
            flat.push_back((float)e.arr[1].num);
            flat.push_back(n >= 3 ? (float)e.arr[2].num : 1.0f);
            continue;
          }
          err = "INVALID_PARAM: " + where + " entries need numeric x and y";
          return static_cast<int>(RpcError::InvalidParam);
        }
        out.params.push_back(GradeParamValue::f32(pm.key, std::move(flat)));
        continue;
      }
      if (pm.type == "spots") {
        if (!v->is_arr()) {
          err = "INVALID_PARAM: " + where +
                " must be an array of {kind, x, y, src_x, src_y, radius, feather, opacity, space} objects";
          return static_cast<int>(RpcError::InvalidParam);
        }
        /// P18 Track A — the canonical graph stores each spot as the same 9-float record the
        /// catalog writes into a .btgrade, so a Studio commit and a CLI grade hash identically.
        std::vector<float> flat;
        for (const auto& e : v->arr) {
          if (!e.is_obj()) {
            err = "INVALID_PARAM: " + where + " entries must be spot objects";
            return static_cast<int>(RpcError::InvalidParam);
          }
          for (const auto& kv : e.obj) {
            const std::string& k = kv.first;
            if (k == "kind" || k == "space") {
              if (!kv.second.is_str()) {
                err = "INVALID_PARAM: " + where + "." + k + " must be a string";
                return static_cast<int>(RpcError::InvalidParam);
              }
              continue;
            }
            if (k == "x" || k == "y" || k == "src_x" || k == "src_y" ||
                k == "radius" || k == "feather" || k == "opacity") {
              if (!jv_is_number(&kv.second)) {
                err = "INVALID_PARAM: " + where + "." + k + " must be a finite JSON number";
                return static_cast<int>(RpcError::InvalidParam);
              }
              continue;
            }
            err = "INVALID_PARAM: " + where + " has unknown key '" + k +
                  "' (allowed: kind, space, x, y, src_x, src_y, radius, feather, opacity)";
            return static_cast<int>(RpcError::InvalidParam);
          }
          std::string kind = "heal", space = "upright";
          jv_str(&e, "kind", kind);
          jv_str(&e, "space", space);
          double x = 0.5, y = 0.5, sx = 0.5, sy = 0.5;
          double radius = 0.015, feather = 0.35, opacity = 1.0;
          jv_num(&e, "x", x);
          jv_num(&e, "y", y);
          jv_num(&e, "src_x", sx);
          jv_num(&e, "src_y", sy);
          jv_num(&e, "radius", radius);
          jv_num(&e, "feather", feather);
          jv_num(&e, "opacity", opacity);
          if (kind != "heal" && kind != "clone" && kind != "remove") {
            err = "INVALID_PARAM: " + where + ".kind must be 'heal', 'clone' or 'remove'";
            return static_cast<int>(RpcError::InvalidParam);
          }
          if (space != "upright" && space != "sensor") {
            err = "INVALID_PARAM: " + where + ".space must be 'upright' or 'sensor'";
            return static_cast<int>(RpcError::InvalidParam);
          }
          if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(sx) || !std::isfinite(sy) ||
              x < 0.0 || x > 1.0 || y < 0.0 || y > 1.0 || sx < 0.0 || sx > 1.0 || sy < 0.0 || sy > 1.0) {
            err = "INVALID_PARAM: " + where + ".x/y/src_x/src_y must be finite in [0, 1]";
            return static_cast<int>(RpcError::InvalidParam);
          }
          if (!std::isfinite(radius) || radius <= 0.0 || radius > 0.5) {
            err = "INVALID_PARAM: " + where + ".radius must be in (0, 0.5]";
            return static_cast<int>(RpcError::InvalidParam);
          }
          if (!std::isfinite(feather) || feather < 0.0 || feather > 1.0 ||
              !std::isfinite(opacity) || opacity < 0.0 || opacity > 1.0) {
            err = "INVALID_PARAM: " + where + ".feather and .opacity must be in [0, 1]";
            return static_cast<int>(RpcError::InvalidParam);
          }
          flat.push_back(kind == "clone" ? 1.0f : (kind == "remove" ? 2.0f : 0.0f));
          flat.push_back(space == "sensor" ? 1.0f : 0.0f);
          flat.push_back(static_cast<float>(x));
          flat.push_back(static_cast<float>(y));
          flat.push_back(static_cast<float>(sx));
          flat.push_back(static_cast<float>(sy));
          flat.push_back(static_cast<float>(radius));
          flat.push_back(static_cast<float>(feather));
          flat.push_back(static_cast<float>(opacity));
        }
        out.params.push_back(GradeParamValue::f32(pm.key, std::move(flat)));
        continue;
      }
      const bool wants_int = (pm.type == "integer");
      if (pm.count > 1) {
        if (!v->is_arr() || (int32_t)v->arr.size() != pm.count) {
          err = "INVALID_PARAM: " + where + " must be an array of exactly " +
                std::to_string(pm.count) + " numbers";
          return static_cast<int>(RpcError::InvalidParam);
        }
        std::vector<float> fvals;
        std::vector<int32_t> ivals;
        for (const auto& e : v->arr) {
          if (!jv_is_number(&e)) {
            err = "INVALID_PARAM: " + where + " must contain only finite JSON numbers";
            return static_cast<int>(RpcError::InvalidParam);
          }
          if (wants_int) ivals.push_back((int32_t)e.num);
          else fvals.push_back((float)e.num);
        }
        if (wants_int) out.params.push_back(GradeParamValue::i32(pm.key, std::move(ivals)));
        else out.params.push_back(GradeParamValue::f32(pm.key, std::move(fvals)));
        continue;
      }
      /// SAFETY: only a real finite JSON number may become an op parameter; a JSON
      /// SAFETY: true/false or a NaN/Inf would poison the graph hash and the render.
      if (!jv_is_number(v)) {
        err = "INVALID_PARAM: " + where +
              (wants_int ? " must be a finite JSON integer" : " must be a finite JSON number");
        return static_cast<int>(RpcError::InvalidParam);
      }
      if (wants_int) out.params.push_back(GradeParamValue::i32(pm.key, (int32_t)v->num));
      else out.params.push_back(GradeParamValue::f32(pm.key, (float)v->num));
    }

    /// Mask contract (drawn shapes / parametric / raster / AI), parsed by the same codec
    /// routine the CLI uses, so mask semantics cannot drift.
    const JsonVal* mask_obj = jv(spec, "mask");
    if (mask_obj != nullptr && mask_obj->kind != JsonVal::Null) {
      if (!mask_obj->is_obj()) {
        err = "INVALID_PARAM: " + op + ".mask must be an object";
        return static_cast<int>(RpcError::InvalidParam);
      }
      if (!meta->mask) {
        err = "INVALID_PARAM: operation '" + op + "' does not accept a mask";
        return static_cast<int>(RpcError::InvalidParam);
      }
      if (has_nonfinite(mask_obj)) {
        err = "INVALID_PARAM: " + op +
              ".mask: INVALID_GRAPH: [INVALID_MASK_NUMERIC] mask numeric parameter must be a finite "
              "float32 number (Hint: replace NaN/Infinity or out-of-range values)";
        return static_cast<int>(RpcError::InvalidParam);
      }
      const JsonTextResult mask_json = json_text_of(mask_obj);
      if (!mask_json.ok) {
        if (mask_json.code == RpcError::Internal) {
          err = "INTERNAL: " + op + ".mask could not be serialized: " + mask_json.cause;
          return static_cast<int>(RpcError::Internal);
        }
        err = "INVALID_PARAM: " + op + ".mask must be a JSON object (" + mask_json.cause + ")";
        return static_cast<int>(RpcError::InvalidParam);
      }
      GradeMask gm;
      std::string merr;
      if (!mask_from_json_object(mask_json.text, exif_orientation, gm, merr)) {
        err = "INVALID_PARAM: " + op + ".mask: " + merr;
        return static_cast<int>(RpcError::InvalidParam);
      }
      if (gm.enabled || !gm.shapes.empty() || gm.parametric.enabled || gm.raster.enabled ||
          gm.ai.enabled) {
        out.mask = gm;
      }
    }
    return 0;
  }

  /// ops is the COMPLETE declarative op list for the resulting graph (pipeline order
  /// preserved); the source block is inherited from base.
  bool graph_from_ops(const JsonVal* ops, const GradeGraph& base, GradeGraph& out,
                      std::string& err) {
    err.clear();
    out = GradeGraph();
    out.source = base.source;
    if (!ops) {
      out = normalize_graph(std::move(out));
      return true;
    }
    std::vector<GradeNode> nodes;
    for (const auto& item : ops->arr) {
      if (!item.is_obj()) {
        err = "INVALID_PARAM: every element of 'ops' must be an object";
        return false;
      }
      const JsonVal* name = item.get("op");
      if (!name || !name->is_str()) {
        err = "INVALID_PARAM: every op needs a string 'op' name";
        return false;
      }
      GradeNode n;
      const int rc = lower_op(name->str, &item, out.source.exif_orientation, n, err);
      if (rc != 0) return false;
      nodes.push_back(std::move(n));
    }
    out.nodes = std::move(nodes);
    out = normalize_graph(std::move(out));
    std::string verr;
    if (!validate_graph(out, verr)) {
      err = "INVALID_PARAM: " + verr;
      return false;
    }
    return true;
  }

  /// A grade.patch entry is an ENVELOPE around an op spec: pad-routing keys (action, ops)
  /// are stripped so lower_op validates only real op parameters.
  static JsonVal normalize_op_spec(const JsonVal& spec) {
    JsonVal out;
    out.kind = JsonVal::Object;
    const JsonVal* explicit_params = jv_dict(&spec, "params");
    for (const auto& kv : spec.obj) {
      if (kv.first == "action" || kv.first == "ops") continue;
      if (kv.first == "params") {
        if (explicit_params) out.obj[kv.first] = *explicit_params;
        continue;
      }
      if (!explicit_params) out.obj[kv.first] = kv.second;
    }
    return out;
  }

  /// Ordered patch list (grade.patch / batch.apply).
  int apply_patches(const JsonVal* patches, GradeGraph& graph, std::string& err,
                    uint32_t& out_applied) {
    out_applied = 0;
    if (!patches) return 0;
    for (const auto& item : patches->arr) {
      if (!item.is_obj()) {
        err = "INVALID_PARAM: every element of 'patches' must be an object";
        return static_cast<int>(RpcError::InvalidParam);
      }
      const JsonVal* pj = &item;
      std::string action;
      if (!jv_str(pj, "action", action) || action.empty()) {
        err = "INVALID_PARAM: every patch needs an 'action' "
              "(set|add_instance|remove|enable|disable)";
        return static_cast<int>(RpcError::InvalidParam);
      }
      if (action == "set") {
        const JsonVal* ops = jv_array(pj, "ops");
        if (ops) {
          GradeGraph replaced;
          if (!graph_from_ops(ops, graph, replaced, err)) {
            return static_cast<int>(rpc_error_from_prefix(err));
          }
          graph = std::move(replaced);
          ++out_applied;
          continue;
        }
        /// Incremental upsert/merge on a single op#instance.
        std::string set_op;
        if (!jv_str(pj, "op", set_op) || set_op.empty()) {
          err = "INVALID_PARAM: patch action 'set' needs either an 'ops' array or an 'op' name";
          return static_cast<int>(RpcError::InvalidParam);
        }
        double set_inst = 0;
        const bool set_has_inst = jv_num(pj, "instance", set_inst);
        const int32_t set_want_inst = set_has_inst ? static_cast<int32_t>(set_inst) : 0;
        GradeNode incoming;
        /// Mask-only / enabled-only set (no params) is a first-class patch shape: the
        /// envelope is normalized away so the op keeps its parameters and only the touched
        /// field changes.
        const JsonVal shim = normalize_op_spec(*pj);
        const int rc = lower_op(set_op, &shim, graph.source.exif_orientation, incoming, err);
        if (rc != 0) return rc;
        incoming.instance = set_want_inst;
        bool merged = false;
        for (auto& existing : graph.nodes) {
          if (existing.op == incoming.op && existing.instance == incoming.instance) {
            for (const auto& pv : incoming.params) {
              bool updated = false;
              for (auto& ep : existing.params) {
                if (ep.key == pv.key) {
                  ep = pv;
                  updated = true;
                  break;
                }
              }
              if (!updated) existing.params.push_back(pv);
            }
            if (pj->get("enabled") != nullptr) existing.enabled = incoming.enabled;
            if (pj->get("multi_name") != nullptr) existing.multi_name = incoming.multi_name;
            if (pj->get("mask") != nullptr) existing.mask = incoming.mask;
            merged = true;
            break;
          }
        }
        if (!merged) graph.nodes.push_back(std::move(incoming));
        graph = normalize_graph(std::move(graph));
        ++out_applied;
        continue;
      }
      std::string op;
      if (!jv_str(pj, "op", op) || op.empty()) {
        err = "INVALID_PARAM: patch action '" + action + "' needs an 'op' name";
        return static_cast<int>(RpcError::InvalidParam);
      }
      double inst = 0;
      const bool has_instance = jv_num(pj, "instance", inst);
      const int32_t want_instance = static_cast<int32_t>(inst);

      if (action == "add_instance") {
        GradeNode n;
        const JsonVal shim = normalize_op_spec(*pj);
        const int rc = lower_op(op, &shim, graph.source.exif_orientation, n, err);
        if (rc != 0) return rc;
        if (has_instance) {
          n.instance = want_instance;
        } else {
          int32_t next_instance = 0;
          for (const auto& e : graph.nodes) {
            if (e.op == n.op) next_instance = std::max(next_instance, e.instance + 1);
          }
          n.instance = next_instance;
        }
        graph.nodes.push_back(std::move(n));
        graph = normalize_graph(std::move(graph));
        ++out_applied;
        continue;
      }
      if (action != "remove" && action != "enable" && action != "disable") {
        err = "INVALID_PARAM: unknown patch action '" + action +
              "' (accepted: set, add_instance, remove, enable, disable)";
        return static_cast<int>(RpcError::InvalidParam);
      }

      std::vector<GradeNode> kept;
      bool touched = false;
      for (auto& n : graph.nodes) {
        const bool match = (n.op == op) && (!has_instance || n.instance == want_instance);
        if (!match) {
          kept.push_back(std::move(n));
          continue;
        }
        touched = true;
        if (action == "remove") continue;
        n.enabled = (action == "enable");
        kept.push_back(std::move(n));
      }
      if (!touched) {
        err = "INVALID_PARAM: patch targets '" + op +
              (has_instance ? "#" + std::to_string(want_instance) : std::string()) +
              "' but the graph has no such operation";
        return static_cast<int>(RpcError::InvalidParam);
      }
      graph.nodes = std::move(kept);
      graph = normalize_graph(std::move(graph));
      ++out_applied;
    }
    std::string verr;
    if (!validate_graph(graph, verr)) {
      err = "INVALID_PARAM: " + verr;
      return static_cast<int>(RpcError::InvalidParam);
    }
    return 0;
  }

  /// ONE commit author (grade.apply / grade.patch / grade.import / batch.apply): fills the
  /// source block, normalizes, validates, publishes the graph object, then lands exactly one
  /// commit with an expect_head compare-and-swap and one hash-chained ledger entry.
  bool commit_graph(DocState& d, const std::string& branch, const std::string& expect_head,
                    const GradeGraph& base, GradeGraph next, const JsonVal* p,
                    const ActorInfo& default_actor, const std::string& default_message,
                    CommitOutcome& out, RpcError& code, std::string& err) {
    code = RpcError::Ok;
    out = CommitOutcome();
    out.branch = branch;
    fill_source(d, next);
    next = normalize_graph(std::move(next));
    std::string verr;
    if (!validate_graph(next, verr)) {
      code = RpcError::InvalidParam;
      err = "INVALID_PARAM: " + verr;
      return false;
    }
    std::string ghash, gerr;
    if (!graph_hash(next, ghash, gerr)) {
      code = RpcError::InvalidParam;
      err = gerr;
      return false;
    }
    out.graph_hash = ghash;
    out.op_count = next.nodes.size();
    if (!d.store->put_graph(next, ghash, err)) {
      code = RpcError::StoreFailure;
      return false;
    }

    ActorInfo actor;
    if (!parse_actor_info(p, default_actor, actor, err)) {
      code = RpcError::InvalidParam;
      return false;
    }

    std::string head_commit;
    std::string herr;
    d.store->branch_head(branch, head_commit, herr);
    out.prev_commit = head_commit;

    GradeCommit commit;
    commit.graph_hash = ghash;
    if (!head_commit.empty()) commit.parents = {head_commit};
    commit.actor = actor;
    jv_str(p, "message", commit.message);
    if (commit.message.empty()) commit.message = default_message;
    if (!jv_str(p, "timestamp", commit.timestamp_utc) || commit.timestamp_utc.empty()) {
      commit.timestamp_utc = utc_now_iso8601();
    }
    const auto changed = changed_ops(base, next);
    std::string summary;
    for (size_t i = 0; i < changed.size(); ++i) {
      if (i) summary += ", ";
      summary += changed[i];
    }
    commit.change_summary = summary;

    std::string new_commit;
    StoreError scode = StoreError::Ok;
    /// An empty expect_head means "the head I just read" — an in-process CAS, so a
    /// concurrent writer still loses cleanly instead of clobbering a branch.
    const std::string cas = expect_head.empty() ? head_commit : expect_head;
    if (!d.store->commit_branch_code(branch, cas, commit, new_commit, scode, err)) {
      RpcError c = RpcError::StoreFailure;
      if (scode == StoreError::RevisionConflict) c = RpcError::RevisionConflict;
      else if (scode == StoreError::BranchNotFound) c = RpcError::BranchNotFound;
      else if (scode == StoreError::CommitNotFound) c = RpcError::CommitNotFound;
      else if (scode == StoreError::InvalidArgument) c = RpcError::InvalidParam;
      code = c;
      return false;
    }

    LedgerEntry entry;
    entry.commit_hash = new_commit;
    entry.parent_commit_hash = head_commit;
    entry.branch = branch;
    entry.actor_kind = actor.kind;
    entry.actor_id = actor.id;
    entry.actor_model = actor.model;
    entry.message = commit.message;
    entry.changed_ops = changed;
    entry.timestamp_utc = commit.timestamp_utc;
    std::string prompt;
    if (jv_str(p, "prompt", prompt)) {
      entry.prompt = prompt;
      entry.has_prompt = true;
    }
    std::string request_id;
    if (jv_str(p, "request_id", request_id) && !request_id.empty()) {
      if (!entry.has_prompt) {
        entry.prompt = "request_id: " + request_id;
        entry.has_prompt = true;
      } else {
        entry.prompt = "request_id: " + request_id + "\n" + entry.prompt;
      }
    }
    LedgerEntry written;
    std::string lerr;
    if (!d.ledger->append(entry, written, lerr)) {
      /// The commit already landed; surface the audit failure loudly (never drop it).
      code = RpcError::StoreFailure;
      err = "STORE_FAILURE: committed " + new_commit + " on branch " + branch +
            " but the ledger append failed: " + lerr;
      return false;
    }

    out.commit = new_commit;
    out.actor = actor;
    out.changed = changed;
    out.ledger_seq = written.seq;
    out.ledger_entry_hash = written.entry_hash;
    return true;
  }

  std::string commit_outcome_json(DocState& d, const CommitOutcome& co) const {
    std::ostringstream os;
    os << "{\"doc\":" << q(d.doc_id) << ",\"branch\":" << q(co.branch)
       << ",\"commit\":" << q(co.commit)
       << ",\"graph_hash\":" << q(co.graph_hash)
       << ",\"prev_commit\":" << q(co.prev_commit)
       << ",\"actor\":{\"kind\":" << q(co.actor.kind) << ",\"id\":" << q(co.actor.id)
       << ",\"model\":" << q(co.actor.model) << "}"
       << ",\"changed_ops\":[" << join_q(co.changed)
       << "],\"ledger_seq\":" << co.ledger_seq
       << ",\"ledger_entry_hash\":" << q(co.ledger_entry_hash)
       << ",\"op_count\":" << co.op_count << "}";
    return os.str();
  }

  /// OutputSpec (render target) — NEVER part of a grade or commit hash.
  bool parse_output_spec(const JsonVal* j, OutputSpec& out, std::string& err) {
    out = OutputSpec();
    if (!j) return true;
    constexpr double kMaxOutputDim = 65536.0;
    auto opt_number = [&](const char* key, double& n, const char* what) -> int {
      const JvNum r = jv_num_strict(j, key, n);
      if (r == JvNum::Missing) return 0;
      if (r == JvNum::Invalid) {
        err = std::string("INVALID_PARAM: ") + what + " must be a finite JSON number";
        return -1;
      }
      return 1;
    };
    std::string s;
    if (jv(j, "color_space") != nullptr) {
      if (!jv_str(j, "color_space", s)) {
        err = "INVALID_PARAM: output.color_space must be a string";
        return false;
      }
      OutputColorSpace cs = OutputColorSpace::SRGB;
      bool p3 = false;
      if (!parse_color_space(s, cs, p3)) {
        err = "INVALID_PARAM: unknown output.color_space '" + s + "'";
        return false;
      }
      out.color_space = s;
      (void)p3;
    }
    double n = 0;
    {
      const int st = opt_number("bit_depth", n, "output.bit_depth");
      if (st < 0) return false;
      if (st > 0) {
        if (n != 8.0 && n != 16.0) {
          err = "INVALID_PARAM: output.bit_depth must be 8 or 16";
          return false;
        }
        out.bit_depth = static_cast<int32_t>(n);
      }
    }
    if (out.bit_depth != 8 && out.bit_depth != 16) {
      err = "INVALID_PARAM: output.bit_depth must be 8 or 16";
      return false;
    }
    for (const char* key : {"width", "height"}) {
      const int st = opt_number(key, n, key[0] == 'w' ? "output.width" : "output.height");
      if (st < 0) return false;
      if (st > 0) {
        if (n < 0.0 || n != std::floor(n) || n > kMaxOutputDim) {
          err = std::string("INVALID_PARAM: output.") + key +
                " must be an integer in [0, " + std::to_string(static_cast<int>(kMaxOutputDim)) + "]";
          return false;
        }
        if (key[0] == 'w') out.width = static_cast<uint32_t>(n);
        else out.height = static_cast<uint32_t>(n);
      }
    }
    const JsonVal* roi_obj = jv(j, "roi");
    if (roi_obj != nullptr && roi_obj->kind != JsonVal::Null) {
      if (!roi_obj->is_arr() || roi_obj->arr.size() != 4) {
        err = "INVALID_PARAM: output.roi must be [x0,y0,x1,y1]";
        return false;
      }
      for (size_t i = 0; i < 4; ++i) {
        const JsonVal& e = roi_obj->arr[i];
        if (!jv_is_number(&e)) {
          err = "INVALID_PARAM: output.roi[" + std::to_string(i) + "] must be a finite JSON number";
          return false;
        }
        out.roi[i] = static_cast<float>(e.num);
      }
      out.has_roi = true;
    }
    if (jv(j, "format") != nullptr) {
      if (!jv_str(j, "format", s)) {
        err = "INVALID_PARAM: output.format must be a string";
        return false;
      }
      if (!parse_format(s, out.format)) {
        err = "INVALID_PARAM: unknown output.format '" + s + "'";
        return false;
      }
    }
    {
      const int st = opt_number("quality", n, "output.quality");
      if (st < 0) return false;
      if (st > 0) {
        if (n != std::floor(n) || n < 1.0 || n > 100.0) {
          err = "INVALID_PARAM: output.quality must be an integer in [1, 100]";
          return false;
        }
        out.quality = static_cast<int32_t>(n);
      }
    }
    if (jv(j, "icc_path") != nullptr && !jv_str(j, "icc_path", out.icc_path)) {
      err = "INVALID_PARAM: output.icc_path must be a string";
      return false;
    }
    return true;
  }

  GradeGraph neutral_base_graph(DocState& d, const GradeGraph& head) {
    GradeGraph neutral;
    neutral.source = head.source;
    fill_source(d, neutral);
    for (const auto& n : head.nodes) {
      if (n.op == "flip") neutral.nodes.push_back(n);
    }
    GradeNode ev;
    ev.op = "exposure";
    ev.params.push_back(GradeParamValue::f32("exposure", 0.0f));
    ev.params.push_back(GradeParamValue::f32("black", 0.0f));
    neutral.nodes.push_back(std::move(ev));
    GradeNode tone;
    tone.op = "agx";
    neutral.nodes.push_back(std::move(tone));
    return normalize_graph(std::move(neutral));
  }

  std::string graph_json(DocState& d, const GradeGraph& g, const std::string& ghash) {
    (void)d;
    std::string spec_json;
    std::string err;
    if (!graph_to_edit_json(g, spec_json, err)) spec_json = "null";
    std::ostringstream os;
    os << "{\"graph_hash\":" << q(ghash)
       << ",\"source\":{\"kind\":" << q(g.source.kind)
       << ",\"identity\":" << q(g.source.identity)
       << ",\"width\":" << g.source.width << ",\"height\":" << g.source.height
       << ",\"exif_orientation\":" << g.source.exif_orientation
       << ",\"camera_make\":" << q(g.source.camera_make)
       << ",\"camera_model\":" << q(g.source.camera_model) << "}"
       << ",\"op_count\":" << g.nodes.size()
       << ",\"ops\":" << spec_json << "}";
    return os.str();
  }

  std::string doc_json(DocState& d) {
    std::string head_branch, head_commit;
    std::string ignored;
    d.store->head_branch(head_branch, ignored);
    d.store->head_commit(head_commit, ignored);
    std::vector<std::string> branches;
    d.store->list_branches(branches, ignored);
    std::ostringstream os;
    os << "{\"doc\":" << q(d.doc_id) << ",\"source_hash\":" << q(d.source_hash)
       << ",\"source_identity\":" << q(d.source_identity)
       /// WHY: cfa_ptr is the Apple zero-copy MTLBuffer address, the identity proof shared by
       /// WHY: every branch there. This backend keeps no such shared buffer, so the field
       /// WHY: reports the honest 0x0 instead of a readback pointer that proves nothing.
       << ",\"cfa_ptr\":\"0x0\""
       << ",\"decode_count\":" << decode_count
       << ",\"width\":" << d.info.width << ",\"height\":" << d.info.height
       << ",\"is_rgb_input\":" << (d.info.is_rgb_input ? "true" : "false")
       << ",\"head_branch\":" << q(head_branch)
       << ",\"head_commit\":" << q(head_commit)
       << ",\"branches\":[" << join_q(branches) << "]}";
    return os.str();
  }

  /// Render one commit through the shared engine (stateless per render).
  bool render_commit(DocState& d, const std::string& commit, const GradeGraph& graph,
                     const OutputSpec& spec, const std::string& out_path, const ViewOptions* view,
                     RenderResult& out, RpcError& code, std::string& err, bool want_metrics) {
    code = RpcError::Ok;
    out = RenderResult();
    out.doc_id = d.doc_id;
    out.commit = commit;
    out.width = spec.width;
    out.height = spec.height;

    if (!attach_source(d, code, err)) return false;

    /// The commit graph is authoritative for the grade; the source block is completed here
    /// from the decoded sensor info so a render is reproducible from (graph, source content
    /// hash, OutputSpec) alone.
    GradeGraph graded = graph;
    fill_source(d, graded);

    std::string ghash;
    if (!graph_hash(graded, ghash, err)) {
      code = RpcError::RenderFailed;
      return false;
    }
    out.graph_hash = ghash;
    out.source_hash = d.source_hash;
    out.decode_count = decode_count;

    std::string spec_hash;
    if (!output_spec_hash(spec, spec_hash, err)) {
      code = RpcError::RenderFailed;
      return false;
    }
    out.render_key = sha256_hex("bt-render-v1|" + ghash + "|" + d.source_hash + "|" + spec_hash);

    bt::PipeState state;
    const std::string base_dir = fs::path(d.raw_path).parent_path().string();
    std::string lerr;
    if (!lower_graph_to_pipestate(graded, base_dir, d.info, state, lerr)) {
      code = RpcError::RenderFailed;
      err = lerr;
      return false;
    }
    state.enable_fusion = true;
    state.upscale = 0;
    OutputColorSpace spec_cs = OutputColorSpace::SRGB;
    bool spec_p3 = false;
    parse_color_space(spec.color_space, spec_cs, spec_p3);
    state.colorout.color_space = spec_cs;
    state.colorout.display_p3 = spec_p3;
    state.colorout.icc_file = spec.icc_path;
    /// ViewOptions are DISPLAY-ONLY by construction: an exported file must be a pure
    /// function of (grade graph, source, OutputSpec). EDR, zebras and soft-proof are applied
    /// exclusively to the live drawable path in render_to_texture().
    out.view_display_only = (view != nullptr);

    std::string path = out_path;
    if (path.empty()) {
      std::error_code ec;
      const std::string dir = store_dir + "/renders";
      fs::create_directories(dir, ec);
      path = dir + "/" + out.render_key.substr(0, 32) + "." + default_ext(spec.format);
    }
    const bt::ExportFormat efmt = bt::detect_export_format(path, spec.bit_depth);
    const bool write_file = (spec.format != OutputFormat::None);

    const double t0 = now_ms();
    const bool pack16 = (efmt == bt::ExportFormat::PNG16 || efmt == bt::ExportFormat::TIFF16);
    bt::PipeStats stats{};
    if (!d.engine->process(state, spec.width, spec.height, pack16, stats, err)) {
      code = (err.find("[MODEL_NOT_INSTALLED]") != std::string::npos)
                 ? RpcError::ModelNotInstalled
                 : RpcError::RenderFailed;
      return false;
    }
    const void* pixels = d.engine->output_pixels();
    const uint32_t ow = d.engine->output_width();
    const uint32_t oh = d.engine->output_height();
    if (!pixels || ow == 0 || oh == 0) {
      code = RpcError::RenderFailed;
      err = "RENDER_FAILED: engine produced no output buffer";
      return false;
    }
    const uint32_t bpp = pack16 ? 8u : 4u;

    /// output.roi: a requested ROI is honoured, never silently ignored. Values <= 1.0 are
    /// normalized; larger values are pixel coordinates in the rendered output. The crop is
    /// applied to the pre-encode buffer, so the file, width/height and pixels_sha256 all
    /// describe the ROI.
    std::vector<uint8_t> crop_buf;
    const void* out_pixels = pixels;
    uint32_t cw = ow, ch = oh;
    if (spec.has_roi) {
      bool normalized = true;
      for (float v : spec.roi) {
        if (!std::isfinite(v) || v < 0.0f || v > 1.0f) normalized = false;
      }
      auto to_px = [&](float v, uint32_t dim) -> uint32_t {
        const double dv = normalized ? double(v) * double(dim) : double(v);
        return uint32_t(std::clamp(dv, 0.0, double(dim)));
      };
      const uint32_t x0 = to_px(spec.roi[0], ow);
      const uint32_t y0 = to_px(spec.roi[1], oh);
      const uint32_t x1 = to_px(spec.roi[2], ow);
      const uint32_t y1 = to_px(spec.roi[3], oh);
      if (x1 <= x0 || y1 <= y0) {
        code = RpcError::InvalidParam;
        err = "INVALID_PARAM: output.roi selects an empty region (";
        err += normalized ? "normalized" : "pixel";
        err += " coordinates collapse to zero width or height)";
        return false;
      }
      cw = x1 - x0;
      ch = y1 - y0;
      if (cw != ow || ch != oh) {
        crop_buf.resize(size_t(cw) * size_t(ch) * size_t(bpp));
        const size_t row_bytes = size_t(cw) * size_t(bpp);
        const uint8_t* src = static_cast<const uint8_t*>(pixels);
        for (uint32_t row = 0; row < ch; ++row) {
          std::memcpy(crop_buf.data() + size_t(row) * row_bytes,
                      src + (size_t(y0 + row) * size_t(ow) + size_t(x0)) * size_t(bpp), row_bytes);
        }
        out_pixels = crop_buf.data();
      }
      out.has_roi = true;
      out.roi = spec.roi;
    }

    const size_t nbytes = size_t(cw) * size_t(ch) * size_t(bpp);
    out.pixels_sha256 = sha256_hex(out_pixels, nbytes);
    out.width = cw;
    out.height = ch;
    out.bit_depth = pack16 ? 16 : 8;
    out.pack16 = pack16;
    out.output_path = path;

    if (want_metrics) {
      compute_render_metrics(out_pixels, cw, ch, pack16, out.metrics);
      out.metrics.nan_count = stats.nan_count;
      out.metrics.inf_count = stats.inf_count;
      out.has_metrics = true;
    }

    if (write_file) {
      double exp_ms = 0.0;
      const float quality = float(std::clamp(spec.quality, 1, 100)) / 100.0f;
      bt::ExportMetadata meta;
      meta.make = d.info.make;
      meta.model = d.info.model;
      meta.lens = d.info.lens_name;
      meta.iso = d.info.iso;
      meta.aperture = d.info.aperture;
      meta.shutter = d.info.shutter;
      meta.orientation = 1;
      meta.timestamp = d.info.capture_datetime;
      meta.software = std::string("Blazingtable ") + kKernelVersion;
      if (!bt::export_image_media_engine(path, efmt, out_pixels, cw, ch, spec_cs, quality, exp_ms,
                                         err, spec.icc_path, 0, &meta, &out.icc_embedded)) {
        code = RpcError::ExportFailed;
        return false;
      }
      out.export_ms = exp_ms;
      uint64_t file_bytes = 0;
      std::string fherr;
      if (!sha256_file_streaming(path, out.file_sha256, file_bytes, fherr)) {
        code = RpcError::ExportFailed;
        err = "EXPORT_FAILED: cannot hash back " + path + ": " + fherr;
        return false;
      }
    } else {
      out.output_path.clear();
    }

    out.timing_ms = now_ms() - t0;
    out.gpu_ms = stats.gpu_ms;
    out.dispatches = stats.dispatch_count;
    out.fused_ops = stats.fused_ops_count;
    out.nan_count = stats.nan_count;
    out.inf_count = stats.inf_count;
    out.ok = true;
    return true;
  }

  /// RpcCall — the validated request context every handler replies through.
  struct RpcCall {
    Impl* k = nullptr;
    const JsonVal* p = nullptr;
    std::string id;
    std::string method;
    std::string canon;
    std::string doc_id;
    DocState* d = nullptr;
    RpcError code = RpcError::Ok;
    std::string err;

    std::string fail(RpcError code_, const std::string& message,
                     std::vector<std::string> hints = {}) {
      return k->error_json(code_, message, id, hints);
    }
    std::string ok_json(const std::string& payload) {
      return std::string("{\"jsonrpc\":\"2.0\",\"id\":") + id + ",\"result\":" + payload + "}";
    }
    bool need_branch_arg(DocState& dd, std::string& branch, std::string& out_err) {
      if (!jv_str(p, "branch", branch) || branch.empty()) return dd.store->head_branch(branch, out_err);
      return true;
    }
    bool parse_branch_name(const std::string& verb, std::string& name, std::string& err_resp) {
      if (!jv_str(p, "name", name) || name.empty()) {
        err_resp = fail(RpcError::InvalidParam, "INVALID_PARAM: " + verb + " needs a 'name'",
                        verb == "branch.create"
                            ? std::vector<std::string>{"branch names are [A-Za-z0-9._:-]{1,128} and may not contain '/', '..', or control characters"}
                            : std::vector<std::string>{});
        return false;
      }
      if (!valid_branch_name(name)) {
        err_resp = fail(RpcError::InvalidParam,
                        "INVALID_PARAM: illegal branch name '" + name +
                            "' (expected [A-Za-z0-9._:-]{1,128}, no '..')");
        return false;
      }
      return true;
    }
    bool has_branch(DocState& dd, const std::string& name, RpcError& code_, std::string& out_err) {
      std::vector<std::string> branches;
      if (!dd.store->list_branches(branches, out_err)) {
        code_ = RpcError::StoreFailure;
        return false;
      }
      return std::find(branches.begin(), branches.end(), name) != branches.end();
    }
    bool load_ref_graph(DocState& dd, const std::string& ref, std::string& commit,
                        std::string& ghash, GradeGraph& g, RpcError& code_, std::string& out_err) {
      if (!k->resolve_ref(dd, ref, std::string(), commit, ghash, code_, out_err)) return false;
      if (!dd.store->graph_of_commit(commit, g, ghash, out_err)) {
        code_ = RpcError::CommitNotFound;
        return false;
      }
      return true;
    }
    std::string ref_param() {
      std::string ref;
      if (!jv_str(p, "commit", ref)) jv_str(p, "branch", ref);
      return ref;
    }
  };

  RpcResponse handle_impl(const JsonVal& req);
  std::string call_method(const std::string& method, const JsonVal* p, const std::string& id_json);
  std::string handle_media(RpcCall& c);
  std::string handle_core(RpcCall& c);
  bool render_texture(const std::string& doc_id, const std::string& ref_or_commit, void* mtl_texture,
                      const ViewOptions& view, bool original, PipeStats& out_stats, std::string& err);
};

/// Error tables
struct RpcErrorInfo {
  RpcError err;
  const char* name;
  int json_code;
  const char* hint;
};

constexpr RpcErrorInfo kRpcErrors[] = {
    {RpcError::Ok, "OK", 0, ""},
    {RpcError::UnknownMethod, "UNKNOWN_METHOD", -32601,
     "call agent.describe to list every supported method"},
    {RpcError::UnknownField, "UNKNOWN_FIELD", -32602,
     "remove the field, or call agent.describe for the accepted fields"},
    {RpcError::InvalidParam, "INVALID_PARAM", -32602,
     "check the argument type/range declared by studio.describe"},
    {RpcError::RevisionConflict, "REVISION_CONFLICT", 40900,
     "re-read the head with doc.get, then retry grade.apply"},
    {RpcError::DocNotFound, "DOC_NOT_FOUND", 40401,
     "call doc.open with doc and path first"},
    {RpcError::BranchNotFound, "BRANCH_NOT_FOUND", 40402,
     "call branch.list to see the available branches"},
    {RpcError::CommitNotFound, "COMMIT_NOT_FOUND", 40403,
     "land the first commit with grade.apply (expect_head \"*\") if the branch is unborn, else call doc.log for the commits reachable from the head"},
    {RpcError::GradeUnsupportedConstruct, "GRADE_UNSUPPORTED_CONSTRUCT", 42201,
     "export with allow_lossy:true, or drop the studio-only constructs"},
    {RpcError::DecodeFailed, "DECODE_FAILED", 42202,
     "verify the file exists and is a supported RAW/RGB image"},
    {RpcError::ExportFailed, "EXPORT_FAILED", 42203,
     "check the output path is writable and the extension supported"},
    {RpcError::RenderFailed, "RENDER_FAILED", 42204,
     "call grade.validate on the branch head to inspect the graph"},
    {RpcError::ModelNotInstalled, "MODEL_NOT_INSTALLED", 42205,
     "install missing model weights with: blazingtable models install"},
    {RpcError::StoreFailure, "STORE_FAILURE", 50001,
     "check the store directory is writable"},
    {RpcError::Internal, "INTERNAL", -32603,
     "re-run the request; file a bug with the exact request json"},
};

const RpcErrorInfo& lookup_rpc_error(RpcError e) {
  for (const auto& info : kRpcErrors) {
    if (info.err == e) return info;
  }
  return kRpcErrors[sizeof(kRpcErrors) / sizeof(kRpcErrors[0]) - 1];
}

const char* rpc_error_name(RpcError e) { return lookup_rpc_error(e).name; }
int rpc_error_json_code(RpcError e) { return lookup_rpc_error(e).json_code; }
const char* rpc_error_hint(RpcError e) { return lookup_rpc_error(e).hint; }

/// Agent-facing method catalogue: ONE entry per Studio Kernel method, with the input fields
/// generated from the same method_fields() table the dispatcher validates against.
std::string studio_methods_json() {
  std::ostringstream os;
  os << "[";
  bool first = true;
  for (const auto& m : detail::method_registry()) {
    if (!first) os << ",";
    first = false;
    os << "{\"method\":" << detail::q(m.name) << ",\"description\":" << detail::q(m.desc)
       << ",\"fields\":{";
    for (size_t i = 0; i < m.fields.size(); ++i) {
      if (i) os << ",";
      os << detail::q(m.fields[i]) << ":{\"type\":"
         << detail::q(detail::field_json_type(detail::arg_type_name(m.name, m.fields[i])))
         << ",\"accepts\":" << detail::q(detail::arg_type_name(m.name, m.fields[i])) << "}";
    }
    os << "},\"required\":[" << m.required << "]}";
  }
  os << "]";
  return os.str();
}

RpcResponse StudioKernel::Impl::handle_impl(const JsonVal& req) {
  RpcResponse r;
  const JsonVal* idv = req.get("id");
  if (idv) {
    if (idv->is_str()) r.id_json = q(idv->str);
    else if (idv->is_num()) {
      std::ostringstream os;
      os << idv->num;
      r.id_json = os.str();
    } else {
      r.id_json = "null";
    }
  } else {
    r.is_notification = true;
  }
  std::string method;
  if (!jv_str(&req, "method", method) || method.empty()) {
    r.ok = false;
    r.error = RpcError::InvalidParam;
    r.error_message = "INVALID_PARAM: request must carry a string 'method'";
    return r;
  }
  const std::string resp = call_method(method, jv_dict(&req, "params"), r.id_json);
  r.result_json = resp;
  /// WHY: ok is a top-level JSON-RPC property, not a substring: a successful result may
  /// WHY: legally carry the word "error" (ledger.verify answers {"verified":false,...}), so
  /// WHY: the envelope is parsed instead of scanning the payload text.
  JsonVal envelope;
  std::string perr;
  JsonParser parser(resp);
  if (parser.parse(envelope, perr) && envelope.is_obj()) {
    const JsonVal* errv = envelope.get("error");
    r.ok = (errv == nullptr);
    if (!r.ok) {
      r.error = RpcError::Internal;
      if (errv && errv->is_obj()) {
        const JsonVal* msg = errv->get("message");
        r.error_message = (msg && msg->is_str()) ? msg->str : resp;
        const JsonVal* data = errv->get("data");
        const JsonVal* type = (data && data->is_obj()) ? data->get("type") : nullptr;
        if (type && type->is_str()) {
          const std::string tn = type->str;
          for (int i = 0; i <= static_cast<int>(RpcError::Internal); ++i) {
            const RpcError ce = static_cast<RpcError>(i);
            if (tn == rpc_error_name(ce)) {
              r.error = ce;
              break;
            }
          }
        }
      } else {
        r.error_message = resp;
      }
    }
  } else {
    r.ok = false;
    r.error = RpcError::Internal;
    r.error_message = resp;
  }
  return r;
}

std::string StudioKernel::Impl::call_method(const std::string& method, const JsonVal* p,
                                            const std::string& id_json) {
  RpcCall c;
  c.k = this;
  c.p = p;
  c.id = id_json.empty() ? "null" : id_json;
  c.method = method;

  /// One alias, documented: agent.describe is the agent-facing spelling of the kernel
  /// descriptor; studio.describe stays the canonical name.
  c.canon = (method == "agent.describe") ? std::string("studio.describe") : method;
  bool known = false;
  for (const auto& m : methods()) {
    if (m == c.canon) {
      known = true;
      break;
    }
  }
  if (!known) {
    return c.fail(RpcError::UnknownMethod,
                  "UNKNOWN_METHOD: '" + method + "' is not a Studio Kernel method",
                  {"call agent.describe to list every supported method"});
  }
  if (p) {
    for (const auto& kv : p->obj) {
      if (!kernel_field_known(c.canon, kv.first)) {
        std::string msg = "UNKNOWN_FIELD: " + c.canon + " has no field '" + kv.first + "'";
        if (c.canon == "render.compare" &&
            (kv.first == "width" || kv.first == "height" || kv.first == "format" ||
             kv.first == "quality" || kv.first == "roi" || kv.first == "color_space" ||
             kv.first == "bit_depth" || kv.first == "icc_path")) {
          msg += "; '" + kv.first + "' is an output field - pass it inside 'output' (e.g. {\"output\": {\"" +
                 kv.first + "\": ...}})";
        }
        return c.fail(RpcError::UnknownField, msg,
                      {"accepted fields: " + join_list(method_fields(c.canon))});
      }
    }
  }

  c.doc_id = "default";
  if (jv(p, "doc") != nullptr && !jv_str(p, "doc", c.doc_id)) {
    return c.fail(RpcError::InvalidParam, "INVALID_PARAM: 'doc' must be a string");
  }
  /// Security boundary: the document id becomes a path component under the store root.
  /// Reject anything that is not a plain [A-Za-z0-9._:-] token.
  if (!valid_doc_id(c.doc_id)) {
    return c.fail(RpcError::InvalidParam,
                  "INVALID_PARAM: illegal document id '" + c.doc_id + "' (expected " +
                      doc_id_rule_text() + ")",
                  {"document ids are single store-relative tokens, never paths"});
  }

  const bool needs_open_doc = (c.canon != "studio.describe" && c.canon != "studio.status" &&
                               c.canon != "doc.open" && c.canon != "doc.close" &&
                               c.canon != "shoot.cull" && c.canon != "batch.apply" &&
                               c.canon != "dust.detect" && c.canon != "grade.solve_match" &&
                               c.canon != "ai.cache_status" && c.canon != "ai.evict" &&
                               c.canon != "ai.cache_evict" && c.canon != "ai.prewarm" &&
                               c.canon != "decisional.status" && c.canon != "decisional.warm" &&
                               c.canon != "decisional.evict" && c.canon != "decisional.scrub");
  if (needs_open_doc) {
    c.d = doc(c.doc_id, c.code, c.err);
    if (!c.d) return c.fail(c.code, c.err);
  }

  std::string out = handle_media(c);
  if (!out.empty()) return out;
  out = handle_core(c);
  if (!out.empty()) return out;
  return c.fail(RpcError::Internal, "INTERNAL: method not wired");
}

std::string StudioKernel::Impl::handle_media(RpcCall& c) {
  const JsonVal* p = c.p;
  const std::string& canon = c.canon;
  const std::string& doc_id = c.doc_id;
  DocState* d = c.d;
  RpcError& code = c.code;
  std::string& err = c.err;
  auto fail = [&](RpcError code_, const std::string& msg, std::vector<std::string> hints = {}) {
    return c.fail(code_, msg, std::move(hints));
  };
  auto ok_json = [&](const std::string& payload) { return c.ok_json(payload); };

  if (canon == "studio.describe") {
    std::ostringstream os;
    os << "{\"kernel\":\"blazingtable\",\"version\":" << q(kKernelVersion)
       << ",\"store\":" << q(store_dir) << ",\"metallib\":" << q(metallib)
       << ",\"gpu\":" << q(backend.empty() ? "none" : backend)
       << ",\"methods\":" << studio_methods_json() << "}";
    return ok_json(os.str());
  }

  if (canon == "studio.status") {
    std::ostringstream os;
    const uint64_t cache_bytes_now = this->cache_bytes();
    os << "{\"version\":" << q(kKernelVersion)
       << ",\"initialized\":true"
       << ",\"store\":" << q(store_dir)
       << ",\"metallib\":" << q(metallib)
       << ",\"gpu\":" << q(backend.empty() ? "none" : backend)
       << ",\"decode_count\":" << decode_count
       << ",\"cached_sources\":" << sources.size()
       << ",\"cache_bytes\":" << cache_bytes_now
       << ",\"max_cached_sources\":" << max_cached_sources
       << ",\"cache_mb\":" << cache_mb
       << ",\"cache_evictions\":" << evictions
       << ",\"metal_allocated_bytes\":0"
       << ",\"open_docs\":" << docs.size()
       << ",\"methods\":" << methods().size()
       << ",\"docs\":[";
    bool first = true;
    for (const auto& kv : docs) {
      if (!first) os << ",";
      first = false;
      os << doc_json(*kv.second);
    }
    os << "]}";
    return ok_json(os.str());
  }

  /// ---- ai.cache_status / ai.evict / ai.prewarm -------------------------------------
  /// The residency registry is the same process-wide object the Apple kernel reports, so
  /// the counters and the RSS are real here; what cannot happen on this build is a CoreML
  /// load, and the reply says so instead of reporting a resident model that does not exist.
  if (canon == "ai.cache_status") {
    std::ostringstream os;
    os << "{\"ai_cache\":" << bt::ai_cache_stats_json(true)
       << ",\"feature_cache\":{\"supported\":false,\"resident_bytes\":0,\"entries\":0,"
       << "\"error\":\"" << json_escape(
              "FEATURE_CACHE_UNSUPPORTED_ON_LINUX: the neural feature store is a CoreML "
              "asset store and has no Linux implementation; no entry is reported as cached")
       << "\"}}";
    return ok_json(os.str());
  }

  if (canon == "ai.evict") {
    std::string model;
    if (jv(p, "model") != nullptr && !jv_str(p, "model", model)) {
      return fail(RpcError::InvalidParam, "INVALID_PARAM: 'model' must be a string");
    }
    /// WHY: evict() reports how many resident models it released; on this build nothing is
    /// WHY: resident (acquire() refuses), so the honest count is the registry's own answer.
    const uint64_t evicted = bt::AiResidency::evict(model);
    std::ostringstream os;
    os << "{\"evicted\":" << evicted << ",\"model\":" << q(model)
       << ",\"ai_cache\":" << bt::ai_cache_stats_json(true) << "}";
    return ok_json(os.str());
  }

  if (canon == "ai.prewarm") {
    static const char* kNeutralModels[] = {"ansel_raw_denoise", "scunet_rgb_denoise",
                                           "realplksr_2x", "realplksr_4x"};
    std::vector<std::string> models;
    const JsonVal* models_arr = jv(p, "models");
    if (models_arr != nullptr) {
      if (!models_arr->is_arr()) {
        return fail(RpcError::InvalidParam, "INVALID_PARAM: 'models' must be an array of model ids");
      }
      for (const auto& item : models_arr->arr) {
        if (!item.is_str()) {
          return fail(RpcError::InvalidParam, "INVALID_PARAM: 'models' entries must be strings");
        }
        bool known_id = false;
        for (const char* k : kNeutralModels) {
          if (item.str == k) {
            known_id = true;
            break;
          }
        }
        if (!known_id) {
          return fail(RpcError::InvalidParam,
                      "INVALID_PARAM: unknown model id '" + item.str + "'",
                      {"ai.prewarm accepts ansel_raw_denoise, scunet_rgb_denoise, realplksr_2x, "
                       "realplksr_4x; SAM 3.1 / BiRefNet v2 are prewarmed through 'masks' specs"});
        }
        models.push_back(item.str);
      }
    }
    const JsonVal* masks_arr = jv(p, "masks");
    if (masks_arr != nullptr && !masks_arr->is_arr()) {
      return fail(RpcError::InvalidParam, "INVALID_PARAM: 'masks' must be an array of {mode} specs");
    }
    /// WHY: a prewarm that cannot load is a failed prewarm, never a silent success — the
    /// WHY: CoreML residency refuses loudly on this build (ai_residency_linux.cpp).
    std::string load_err;
    bt::AiModelSpec spec;
    spec.model_id = models.empty() ? std::string("ansel_raw_denoise") : models.front();
    spec.task = "prewarm";
    spec.path = "/dev/null";
    bt::AiModelLease lease;
    if (!bt::AiResidency::acquire(spec, lease, load_err)) {
      return fail(RpcError::ModelNotInstalled, load_err,
                  {"the Warm-AI residency cache needs the CoreML runtime, which this Linux "
                   "build does not ship"});
    }
    std::ostringstream os;
    os << "{\"models_requested\":" << models.size()
       << ",\"ai_cache\":" << bt::ai_cache_stats_json(true) << "}";
    return ok_json(os.str());
  }

  if (canon == "ai.cache_evict" || canon == "ai.cache_precompute") {
    return fail(RpcError::ModelNotInstalled,
                "MODEL_NOT_INSTALLED: " + canon +
                    " needs the neural feature store, which is a CoreML asset store with no "
                    "Linux implementation; nothing was cached and nothing was evicted");
  }

  /// ---- doc.open / doc.close / doc.get ---------------------------------------------
  if (canon == "doc.open") {
    std::string path;
    if (!jv_str(p, "path", path) || path.empty()) {
      return fail(RpcError::InvalidParam, "INVALID_PARAM: doc.open needs a 'path' string",
                  {"pass the RAW/RGB file to attach to the document"});
    }
    RpcError ocode = RpcError::Ok;
    std::string oerr;
    std::shared_ptr<DocState> nd = open_doc(doc_id, path, ocode, oerr);
    if (!nd) return fail(ocode, oerr);
    return ok_json(doc_json(*nd));
  }

  if (canon == "doc.close") {
    if (docs.find(doc_id) == docs.end()) {
      return fail(RpcError::DocNotFound, "DOC_NOT_FOUND: " + doc_id);
    }
    const CloseTelemetry tel = close_doc(doc_id);
    std::ostringstream os;
    os << "{\"doc\":" << q(doc_id) << ",\"closed\":true"
       << ",\"released_source\":" << (tel.released_source ? "true" : "false")
       << ",\"cached_sources\":" << tel.cached_sources
       << ",\"cache_bytes\":" << tel.cache_bytes
       << ",\"metal_allocated_bytes\":" << tel.device_allocated_bytes << "}";
    return ok_json(os.str());
  }

  if (canon == "doc.get") {
    std::string commit, ghash;
    GradeGraph g;
    if (!c.load_ref_graph(*d, c.ref_param(), commit, ghash, g, code, err)) return fail(code, err);
    GradeCommit meta;
    if (!d->store->get_commit(commit, meta, err)) return fail(RpcError::CommitNotFound, err);
    std::ostringstream os;
    os << "{\"doc\":" << q(d->doc_id) << ",\"commit\":" << q(commit)
       << ",\"graph\":" << graph_json(*d, g, ghash)
       << ",\"actor\":{\"kind\":" << q(meta.actor.kind) << ",\"id\":" << q(meta.actor.id)
       << ",\"model\":" << q(meta.actor.model) << "}"
       << ",\"message\":" << q(meta.message)
       << ",\"timestamp\":" << q(meta.timestamp_utc)
       << ",\"parents\":[" << join_q(meta.parents)
       << "],\"source_hash\":" << q(d->source_hash)
       << ",\"cfa_ptr\":\"0x0\""
       << ",\"decode_count\":" << decode_count << "}";
    return ok_json(os.str());
  }

  /// ---- scopes.inspect -------------------------------------------------------------
  /// The GPU-accumulated pro scope metrics of the most recent drawable render. This build
  /// has no drawable and no scope textures, so the honest answer is the Apple one for "no
  /// render has happened yet": valid:false with zeroed metrics.
  if (canon == "scopes.inspect") {
    ScopeMetrics m;
    bool have = false;
    auto it = docs.find(last_rendered_doc);
    if (it != docs.end() && it->second->engine && it->second->engine->supports_gpu_scopes()) {
      have = it->second->engine->scope_metrics(m);
    }
    const bool vt = have && it->second->engine &&
                    it->second->engine->scope_texture(0) != nullptr;
    const bool wt = have && it->second->engine &&
                    it->second->engine->scope_texture(1) != nullptr;
    const bool pt = have && it->second->engine &&
                    it->second->engine->scope_texture(2) != nullptr;
    std::ostringstream os;
    os << "{\"doc\":" << q(last_rendered_doc.empty() ? d->doc_id : last_rendered_doc)
       << ",\"valid\":" << (have && m.valid ? "true" : "false")
       << ",\"vectorscope_skin_line_pct\":" << fnum(m.vectorscope_skin_line_pct)
       << ",\"vectorscope_mean_hue_deg\":" << fnum(m.vectorscope_mean_hue_deg)
       << ",\"vectorscope_mean_chroma\":" << fnum(m.vectorscope_mean_chroma)
       << ",\"gamut_out_of_gamut_pixels\":" << m.gamut_out_of_gamut_pixels
       << ",\"gamut_total_pixels\":" << m.gamut_total_pixels
       << ",\"gamut_out_of_gamut_pct\":" << fnum(m.gamut_out_of_gamut_pct)
       << ",\"luma_min\":" << fnum(m.luma_min)
       << ",\"luma_p50\":" << fnum(m.luma_p50)
       << ",\"luma_max\":" << fnum(m.luma_max)
       << ",\"scope_textures\":{\"vectorscope\":" << (vt ? "true" : "false")
       << ",\"waveform\":" << (wt ? "true" : "false")
       << ",\"parade\":" << (pt ? "true" : "false") << "}}";
    return ok_json(os.str());
  }

  /// ---- doc.inspect ----------------------------------------------------------------
  if (canon == "doc.inspect") {
    std::string ref;
    /// ref_requested distinguishes "inspect the document's own active branch" from "inspect
    /// this exact ref". Only the former may legitimately be unborn.
    const bool ref_requested = jv_str(p, "commit", ref) || jv_str(p, "branch", ref);
    std::string commit, ghash;
    bool unborn = false;
    if (!resolve_ref(*d, ref, std::string(), commit, ghash, code, err)) {
      const bool unborn_ref = err.find("unborn branch") != std::string::npos;
      bool inspectable_unborn = !ref_requested;
      if (ref_requested && unborn_ref) {
        inspectable_unborn = ref == "HEAD" || ref == "@";
        if (!inspectable_unborn) {
          std::vector<std::string> branches;
          std::string lerr;
          if (d->store->list_branches(branches, lerr)) {
            inspectable_unborn = std::find(branches.begin(), branches.end(), ref) != branches.end();
          }
        }
        if (!inspectable_unborn) err = "no commit for '" + ref + "' (branch does not exist)";
      }
      if (code != RpcError::CommitNotFound || !unborn_ref || !inspectable_unborn) return fail(code, err);
      unborn = true;
      code = RpcError::Ok;
      err.clear();
      commit.clear();
    }
    GradeGraph g;
    if (unborn) {
      g = neutral_base_graph(*d, GradeGraph());
    } else if (!d->store->graph_of_commit(commit, g, ghash, err)) {
      return fail(RpcError::CommitNotFound, err);
    }

    OutputSpec spec;
    std::string spec_err;
    if (!parse_output_spec(jv_dict(p, "output"), spec, spec_err)) {
      return fail(RpcError::InvalidParam, spec_err);
    }
    spec.format = OutputFormat::None;  // inspect never writes a file

    /// The metrics come from a real render of this commit, so they describe the exact
    /// pixels an export would contain (no proxy, no thumbnail).
    RenderResult rr;
    if (!render_commit(*d, commit, g, spec, std::string(), nullptr, rr, code, err,
                       /*want_metrics=*/true)) {
      return fail(code, err);
    }
    rr.branch = ref;
    if (rr.branch.size() == 64 && rr.branch.find_first_not_of("0123456789abcdef") == std::string::npos) {
      rr.branch.clear();
    }
    if (rr.branch.empty()) d->store->head_branch(rr.branch, err);
    if (rr.branch.empty()) rr.branch = "HEAD";
    /// WHY: the decoded camera info already carries every EXIF field this report publishes,
    /// WHY: so no ImageIO metadata probe is needed (and none exists) on this build.
    std::ostringstream os;
    os << "{\"doc\":" << q(d->doc_id) << ",\"branch\":" << q(rr.branch)
       << ",\"commit\":" << q(commit)
       << ",\"graph_hash\":" << q(rr.graph_hash)
       << ",\"render_key\":" << q(rr.render_key)
       << ",\"pixels_sha256\":" << q(rr.pixels_sha256)
       << ",\"source_hash\":" << q(d->source_hash)
       << ",\"path\":" << q(d->raw_path)
       << ",\"width\":" << rr.width << ",\"height\":" << rr.height
       << ",\"bit_depth\":" << rr.bit_depth
       << ",\"op_count\":" << g.nodes.size()
       << ",\"exif\":{\"make\":" << q(d->info.make)
       << ",\"model\":" << q(d->info.model)
       << ",\"lens\":" << q(d->info.lens_name)
       << ",\"focal_mm\":" << fnum(d->info.focal_mm)
       << ",\"iso\":" << fnum(d->info.iso)
       << ",\"aperture\":" << fnum(d->info.aperture)
       << ",\"shutter\":" << fnum(d->info.shutter)
       << ",\"orientation\":" << d->info.exif_orientation
       << ",\"timestamp\":" << q(d->info.capture_datetime)
       << ",\"capture_datetime\":" << q(d->info.capture_datetime)
       << ",\"date_time_original\":" << q(d->info.capture_datetime)
       << ",\"is_rgb_input\":" << (d->info.is_rgb_input ? "true" : "false")
       << ",\"sensor\":[" << d->info.raw_width << "," << d->info.raw_height << "]"
       << ",\"rawprepare\":[" << d->info.rawprepare_width << "," << d->info.rawprepare_height << "]"
       << ",\"rawprepare_offset\":[" << d->info.crop_left << "," << d->info.crop_top << "]"
       << ",\"active\":[" << d->info.width << "," << d->info.height << "]}"
       << ",\"unborn\":" << (unborn ? "true" : "false")
       << ",\"metrics\":" << metrics_json(rr.metrics)
       << ",\"audit\":{\"nan_count\":" << rr.nan_count << ",\"inf_count\":" << rr.inf_count << "}"
       << ",\"timing_ms\":" << rr.timing_ms
       << ",\"gpu_ms\":" << rr.gpu_ms
       << ",\"decode_count\":" << rr.decode_count
       << ",\"cfa_ptr\":" << q(rr.cfa_ptr)
       << ",\"ai_cache\":" << bt::ai_cache_stats_json(true);
    if (unborn) {
      os << ",\"hint\":" << q("branch '" + rr.branch +
                              "' has no commit yet: this inspection describes the neutral "
                              "baseline (0 EV exposure + AgX); call grade.apply to land the "
                              "first commit");
    }
    os << "}";
    return ok_json(os.str());
  }

  /// ---- render ---------------------------------------------------------------------
  if (canon == "render") {
    const std::string ref = c.ref_param();
    std::string commit, ghash;
    GradeGraph g;
    if (!c.load_ref_graph(*d, ref, commit, ghash, g, code, err)) return fail(code, err);

    OutputSpec spec;
    std::string spec_err;
    if (!parse_output_spec(jv_dict(p, "output"), spec, spec_err)) {
      return fail(RpcError::InvalidParam, spec_err);
    }
    std::string out_path;
    jv_str(p, "out_path", out_path);
    bool cache_only = false;
    jv_bool(p, "cache_only", cache_only);
    if (cache_only) spec.format = OutputFormat::None;

    /// not_executed_ops (+ one OP_UNSUPPORTED warning) names every graph node the engine has
    /// no native behaviour for, so a commit can never silently render without part of its
    /// grade. studio_note is documentation, not an operation, and is excluded.
    std::vector<std::string> not_executed;
    for (const auto& n : g.nodes) {
      if (n.op == kStudioNoteOp) continue;
      if (!bt::engine_applies_op(n.op)) not_executed.push_back(n.op);
    }
    std::sort(not_executed.begin(), not_executed.end());
    not_executed.erase(std::unique(not_executed.begin(), not_executed.end()), not_executed.end());

    ViewOptions view;
    const JsonVal* vj = jv_dict(p, "view");
    bool has_view = false;
    if (vj) {
      has_view = true;
      jv_bool(vj, "edr", view.edr);
      jv_bool(vj, "zebras", view.zebras);
      jv_bool(vj, "soft_proof", view.soft_proof);
      jv_str(vj, "soft_proof_profile", view.soft_proof_profile);
      jv_bool(vj, "gamut_warning", view.gamut_warning);
      jv_str(vj, "soft_proof_icc_path", view.soft_proof_icc_path);
    }

    bool include_metrics = false;
    jv_bool(p, "include_metrics", include_metrics);

    RenderResult rr;
    if (!render_commit(*d, commit, g, spec, out_path, has_view ? &view : nullptr, rr, code, err,
                       include_metrics)) {
      return fail(code, err);
    }
    rr.branch = ref;
    std::ostringstream os;
    os << "{\"doc\":" << q(rr.doc_id) << ",\"branch\":" << q(rr.branch)
       << ",\"commit\":" << q(rr.commit)
       << ",\"graph_hash\":" << q(rr.graph_hash)
       << ",\"render_key\":" << q(rr.render_key)
       << ",\"pixels_sha256\":" << q(rr.pixels_sha256)
       << ",\"file_sha256\":" << q(rr.file_sha256)
       << ",\"source_hash\":" << q(rr.source_hash)
       << ",\"output_path\":" << q(rr.output_path)
       << ",\"width\":" << rr.width << ",\"height\":" << rr.height
       << ",\"bit_depth\":" << rr.bit_depth
       << ",\"timing_ms\":" << rr.timing_ms
       << ",\"gpu_ms\":" << rr.gpu_ms
       << ",\"export_ms\":" << rr.export_ms
       << ",\"dispatches\":" << rr.dispatches
       << ",\"fused_ops\":" << rr.fused_ops
       << ",\"decode_count\":" << rr.decode_count
       << ",\"cfa_ptr\":" << q(rr.cfa_ptr)
       << ",\"view_display_only\":" << (rr.view_display_only ? "true" : "false")
       << ",\"roi\":{\"applied\":" << (rr.has_roi ? "true" : "false")
       << ",\"x0\":" << fnum(rr.roi[0]) << ",\"y0\":" << fnum(rr.roi[1])
       << ",\"x1\":" << fnum(rr.roi[2]) << ",\"y1\":" << fnum(rr.roi[3]) << "}"
       << ",\"icc\":{\"embedded\":" << (rr.icc_embedded ? "true" : "false")
       << ",\"path\":" << q(spec.icc_path) << ",\"color_space\":" << q(spec.color_space) << "}"
       << ",\"ai\":{\"mask_ms\":0,\"mask_image_encoder_ms\":0,\"mask_prompt_ms\":0,"
       << "\"mask_birefnet_ms\":0,\"mask_disk_cache_hit\":false,"
       << "\"mask_birefnet_disk_cache_hit\":false,\"mask_disk_load_ms\":0,"
       << "\"raw_denoise_ms\":0,\"rgb_denoise_ms\":0,\"upscale_ms\":0}"
       << ",\"ai_cache\":" << bt::ai_cache_stats_json(true);
    if (rr.has_metrics) os << ",\"metrics\":" << metrics_json(rr.metrics);
    if (!not_executed.empty()) {
      os << ",\"warnings\":[{\"code\":\"OP_UNSUPPORTED\",\"message\":"
         << q("these grade nodes have no native engine operation and render as pass-through")
         << ",\"ops\":[" << join_q(not_executed) << "]}]";
    }
    os << ",\"not_executed_ops\":[" << join_q(not_executed)
       << "],\"audit\":{\"nan_count\":" << rr.nan_count << ",\"inf_count\":" << rr.inf_count << "}}";
    return ok_json(os.str());
  }

  /// ---- render.compare -------------------------------------------------------------
  if (canon == "render.compare") {
    std::string a, b;
    if (!jv_str(p, "a", a) || a.empty()) {
      return fail(RpcError::InvalidParam, "INVALID_PARAM: render.compare needs 'a'");
    }
    if (!jv_str(p, "b", b) || b.empty()) {
      return fail(RpcError::InvalidParam, "INVALID_PARAM: render.compare needs 'b'");
    }
    OutputSpec spec;
    std::string spec_err;
    if (!parse_output_spec(jv_dict(p, "output"), spec, spec_err)) {
      return fail(RpcError::InvalidParam, spec_err);
    }
    spec.format = OutputFormat::None;  // compare never writes files

    auto render_ref = [&](const std::string& ref, RenderResult& rr, std::string& e) -> bool {
      std::string rc_commit, gh;
      GradeGraph rg;
      if (!c.load_ref_graph(*d, ref, rc_commit, gh, rg, code, e)) return false;
      return render_commit(*d, rc_commit, rg, spec, std::string(), nullptr, rr, code, e,
                           /*want_metrics=*/false);
    };
    RenderResult ra, rb;
    std::string e1;
    if (!render_ref(a, ra, e1)) return fail(code, e1);
    std::string e2;
    if (!render_ref(b, rb, e2)) return fail(code, e2);
    std::ostringstream os;
    os << "{\"a\":{\"ref\":" << q(a) << ",\"commit\":" << q(ra.commit)
       << ",\"render_key\":" << q(ra.render_key)
       << ",\"pixels_sha256\":" << q(ra.pixels_sha256) << "}"
       << ",\"b\":{\"ref\":" << q(b) << ",\"commit\":" << q(rb.commit)
       << ",\"render_key\":" << q(rb.render_key)
       << ",\"pixels_sha256\":" << q(rb.pixels_sha256) << "}"
       << ",\"identical\":" << (ra.pixels_sha256 == rb.pixels_sha256 ? "true" : "false")
       << ",\"same_render_key\":" << (ra.render_key == rb.render_key ? "true" : "false")
       << ",\"decode_count\":" << decode_count << "}";
    return ok_json(os.str());
  }

  return std::string();
}

std::string StudioKernel::Impl::handle_core(RpcCall& c) {
  const JsonVal* p = c.p;
  const std::string& canon = c.canon;
  const std::string& method = c.method;
  DocState* d = c.d;
  RpcError& code = c.code;
  std::string& err = c.err;
  auto fail = [&](RpcError code_, const std::string& msg, std::vector<std::string> hints = {}) {
    return c.fail(code_, msg, std::move(hints));
  };
  auto ok_json = [&](const std::string& payload) { return c.ok_json(payload); };
  auto not_installed_message = [](const std::string& raw) {
    if (raw.find("[MODEL_NOT_INSTALLED]") != std::string::npos) return raw;
    return std::string("[MODEL_NOT_INSTALLED] ") +
           (raw.empty() ? std::string("hs-decide-1-flash runtime unavailable") : raw);
  };
  auto decisional_payload = [&]() {
    const bt::DecisionalEngine& de = bt::DecisionalEngine::shared();
    const std::string light = de.status_light_json();
    return light.substr(1, light.size() - 2) + ",\"detail\":" + de.status_json();
  };

  /// ---- doc.log ----------------------------------------------------------------------
  if (canon == "doc.log") {
    std::string branch;
    if (!c.need_branch_arg(*d, branch, err)) return fail(RpcError::StoreFailure, err);
    double limit = 100;
    jv_num(p, "limit", limit);
    std::vector<ReflogEntry> log;
    if (!d->store->reflog(branch, log, err)) return fail(RpcError::BranchNotFound, err);
    std::ostringstream os;
    os << "{\"doc\":" << q(d->doc_id) << ",\"branch\":" << q(branch) << ",\"entries\":[";
    size_t emitted = 0;
    const size_t cap = size_t(std::max(0.0, limit));
    for (auto it = log.rbegin(); it != log.rend() && emitted < cap; ++it, ++emitted) {
      if (emitted) os << ",";
      os << "{\"seq\":" << it->seq << ",\"action\":" << q(reflog_action_name(it->action))
         << ",\"from\":" << q(it->from_commit) << ",\"to\":" << q(it->to_commit)
         << ",\"message\":" << q(it->message)
         << ",\"timestamp\":" << q(it->timestamp_utc) << "}";
    }
    os << "]}";
    return ok_json(os.str());
  }

  /// ---- doc.diff ---------------------------------------------------------------------
  if (canon == "doc.diff") {
    std::string from, to;
    if (!jv_str(p, "from", from) || from.empty()) {
      return fail(RpcError::InvalidParam, "INVALID_PARAM: doc.diff needs 'from'",
                  {"use a commit hash or a branch name"});
    }
    if (!jv_str(p, "to", to) || to.empty()) {
      return fail(RpcError::InvalidParam, "INVALID_PARAM: doc.diff needs 'to'",
                  {"use a commit hash or a branch name"});
    }
    std::string ca, cb, gha, ghb;
    GradeGraph ga, gb;
    if (!c.load_ref_graph(*d, from, ca, gha, ga, code, err)) return fail(code, err);
    if (!c.load_ref_graph(*d, to, cb, ghb, gb, code, err)) return fail(code, err);
    const auto changed = changed_ops(ga, gb);
    std::ostringstream os;
    os << "{\"from\":" << q(ca) << ",\"to\":" << q(cb)
       << ",\"from_graph\":" << q(gha) << ",\"to_graph\":" << q(ghb)
       << ",\"identical\":" << (gha == ghb ? "true" : "false")
       << ",\"changed_ops\":[" << join_q(changed) << "]}";
    return ok_json(os.str());
  }

  /// ---- branch.list / create / checkout / delete -------------------------------------
  if (canon == "branch.list") {
    std::vector<std::string> branches;
    if (!d->store->list_branches(branches, err)) return fail(RpcError::StoreFailure, err);
    std::string head;
    d->store->head_branch(head, err);
    std::ostringstream os;
    os << "{\"doc\":" << q(d->doc_id) << ",\"head\":" << q(head) << ",\"branches\":[";
    for (size_t i = 0; i < branches.size(); ++i) {
      if (i) os << ",";
      std::string bh;
      std::string berr;
      d->store->branch_head(branches[i], bh, berr);
      os << "{\"name\":" << q(branches[i]) << ",\"head\":" << q(bh)
         << ",\"current\":" << (branches[i] == head ? "true" : "false") << "}";
    }
    os << "]}";
    return ok_json(os.str());
  }

  if (canon == "branch.create") {
    std::string name, err_resp;
    if (!c.parse_branch_name("branch.create", name, err_resp)) return err_resp;
    std::string from;
    jv_str(p, "from", from);
    std::string commit, ghash;
    if (!resolve_ref(*d, from, std::string(), commit, ghash, code, err)) return fail(code, err);
    if (!d->store->create_branch(name, commit, err)) {
      return fail(RpcError::BranchNotFound, err);
    }
    std::ostringstream os;
    os << "{\"branch\":" << q(name) << ",\"head\":" << q(commit) << "}";
    return ok_json(os.str());
  }

  if (canon == "branch.checkout") {
    std::string name, err_resp;
    if (!c.parse_branch_name("branch.checkout", name, err_resp)) return err_resp;
    /// branch_head() reports an empty head for a name that simply does not exist, so
    /// existence must be checked explicitly before checkout.
    const bool exists = c.has_branch(*d, name, code, err);
    if (code != RpcError::Ok) return fail(code, err);
    if (!exists) {
      return fail(RpcError::BranchNotFound, "BRANCH_NOT_FOUND: no branch '" + name + "'",
                  {"call branch.list to see the existing branches"});
    }
    std::string head;
    if (!d->store->branch_head(name, head, err)) return fail(RpcError::BranchNotFound, err);
    if (!d->store->checkout(name, err)) return fail(RpcError::StoreFailure, err);
    std::ostringstream os;
    os << "{\"doc\":" << q(d->doc_id) << ",\"branch\":" << q(name) << ",\"head\":" << q(head) << "}";
    return ok_json(os.str());
  }

  if (canon == "branch.delete") {
    std::string name, err_resp;
    if (!c.parse_branch_name("branch.delete", name, err_resp)) return err_resp;
    std::string head;
    if (!d->store->branch_head(name, head, err)) {
      return fail(RpcError::BranchNotFound, "BRANCH_NOT_FOUND: no branch '" + name + "'");
    }
    if (!d->store->delete_branch(name, err)) {
      const bool invalid = err.rfind("INVALID_ARGUMENT", 0) == 0;
      return fail(invalid ? RpcError::InvalidParam : RpcError::StoreFailure, err,
                  invalid ? std::vector<std::string>{"check out another branch first"}
                          : std::vector<std::string>{});
    }
    std::ostringstream os;
    os << "{\"branch\":" << q(name) << ",\"deleted\":true}";
    return ok_json(os.str());
  }

  /// ---- grade.apply / grade.patch (CAS + AI Edit Ledger provenance) ------------------
  if (canon == "grade.apply" || canon == "grade.patch") {
    std::string branch;
    if (!c.need_branch_arg(*d, branch, err)) return fail(RpcError::StoreFailure, err);
    std::string expect_head;
    if (!jv_str(p, "expect_head", expect_head)) {
      return fail(RpcError::InvalidParam, "INVALID_PARAM: " + method + " requires 'expect_head'",
                  {"pass the current head commit, or \"*\" to force (dangerous)"});
    }
    const bool is_patch = (canon == "grade.patch");
    const JsonVal* ops = jv_array(p, "ops");
    const JsonVal* patches = jv_array(p, "patches");
    if (is_patch) {
      if (!patches) {
        return fail(RpcError::InvalidParam, "INVALID_PARAM: grade.patch requires a 'patches' array",
                    {"[{action:\"add_instance\",op:\"diffuse\",params:{...}}, {action:\"disable\",op:\"exposure\"}]"});
      }
    } else if (!ops) {
      return fail(RpcError::InvalidParam, "INVALID_PARAM: grade.apply requires an 'ops' array");
    }

    /// Base graph: the branch head (empty graph for an unborn branch).
    GradeGraph base;
    std::string head_commit;
    std::string herr;
    d->store->branch_head(branch, head_commit, herr);
    std::string base_graph_hash;
    if (!head_commit.empty()) {
      if (!d->store->graph_of_commit(head_commit, base, base_graph_hash, err)) {
        return fail(RpcError::CommitNotFound, err);
      }
    }
    fill_source(*d, base);

    GradeGraph next;
    uint32_t applied = 0;
    if (is_patch) {
      next = base;
      const int rc = apply_patches(patches, next, err, applied);
      if (rc != 0) return fail(static_cast<RpcError>(rc), err);
    } else if (!graph_from_ops(ops, base, next, err)) {
      return fail(rpc_error_from_prefix(err), err);
    }

    ActorInfo default_actor;
    default_actor.kind = "human";
    CommitOutcome co;
    if (!commit_graph(*d, branch, expect_head, base, std::move(next), p, default_actor, method, co,
                      code, err)) {
      return fail(code, err, code == RpcError::RevisionConflict
                                  ? std::vector<std::string>{"re-read the branch head and retry with the new expect_head"}
                                  : std::vector<std::string>{});
    }
    std::string payload = commit_outcome_json(*d, co);
    if (is_patch) {
      payload.erase(payload.size() - 1);  // drop closing brace, append patch telemetry
      payload += ",\"patches_applied\":" + std::to_string(applied) + "}";
    }
    return ok_json(payload);
  }

  /// ---- grade.validate ---------------------------------------------------------------
  if (canon == "grade.validate") {
    GradeGraph g;
    std::string commit, ghash;
    if (!c.load_ref_graph(*d, c.ref_param(), commit, ghash, g, code, err)) return fail(code, err);
    if (const JsonVal* ops = jv_array(p, "ops")) {
      GradeGraph next;
      if (!graph_from_ops(ops, g, next, err)) {
        return fail(rpc_error_from_prefix(err), err);
      }
      g = next;
    }

    /// valid means the graph is a well-formed grade with zero validation errors. Two
    /// independent axes stay separate: lowers_to_pipeline (a native pipe equivalent exists;
    /// a Studio-only op is valid but not operable) and grade_lossless (every construct
    /// round-trips through .btgrade).
    bt::PipeState ps;
    std::string lower_err;
    const bool lowers = lower_graph_to_pipestate(g, fs::path(d->raw_path).parent_path().string(),
                                                d->info, ps, lower_err);
    std::string verr;
    const bool graph_ok = validate_graph(g, verr);
    std::vector<std::string> errors;
    if (!graph_ok) errors.push_back(verr);
    std::string hash_err;
    std::string checked_hash;
    if (!graph_hash(g, checked_hash, hash_err)) errors.push_back(hash_err);
    else ghash = checked_hash;
    const bool valid = errors.empty();
    const auto lossy = unrepresentable_constructs(g);
    std::vector<std::string> constructs = lossy;
    if (!lowers && constructs.empty()) constructs.push_back(lower_err);
    std::ostringstream os;
    os << "{\"valid\":" << (valid ? "true" : "false")
       << ",\"operable\":" << (lowers ? "true" : "false")
       << ",\"lowers_to_pipeline\":" << (lowers ? "true" : "false")
       << ",\"lowering_error\":" << q(lowers ? std::string() : lower_err)
       << ",\"errors\":[" << join_q(errors)
       << "],\"grade_lossless\":" << (constructs.empty() ? "true" : "false")
       << ",\"unrepresentable_constructs\":[" << join_q(constructs)
       << "],\"op_count\":" << g.nodes.size()
       << ",\"graph_hash\":" << q(ghash) << "}";
    return ok_json(os.str());
  }

  /// ---- grade.undo / grade.redo ------------------------------------------------------
  if (canon == "grade.undo" || canon == "grade.redo") {
    std::string branch;
    if (!c.need_branch_arg(*d, branch, err)) return fail(RpcError::StoreFailure, err);
    std::string out_commit;
    const bool undo = (canon == "grade.undo");
    if (!(undo ? d->store->undo(branch, out_commit, err)
               : d->store->redo(branch, out_commit, err))) {
      return fail(RpcError::InvalidParam, err,
                  {undo ? "nothing to undo on this branch" : "nothing to redo on this branch"});
    }
    std::ostringstream os;
    os << "{\"doc\":" << q(d->doc_id) << ",\"branch\":" << q(branch)
       << ",\"commit\":" << q(out_commit) << ",\"action\":" << q(undo ? "undo" : "redo") << "}";
    return ok_json(os.str());
  }

  /// ---- ledger.list / ledger.verify --------------------------------------------------
  if (canon == "ledger.list") {
    double limit = 200;
    jv_num(p, "limit", limit);
    std::vector<LedgerEntry> entries;
    if (!d->ledger->load_all(entries, err)) return fail(RpcError::StoreFailure, err);
    const size_t cap = size_t(std::max(0.0, limit));
    std::ostringstream os;
    os << "{\"doc\":" << q(d->doc_id) << ",\"count\":" << entries.size() << ",\"entries\":[";
    size_t emitted = 0;
    for (auto it = entries.rbegin(); it != entries.rend() && emitted < cap; ++it, ++emitted) {
      if (emitted) os << ",";
      os << "{\"seq\":" << it->seq << ",\"entry_hash\":" << q(it->entry_hash)
         << ",\"prev_entry_hash\":" << q(it->prev_entry_hash)
         << ",\"commit\":" << q(it->commit_hash)
         << ",\"parent_commit\":" << q(it->parent_commit_hash)
         << ",\"branch\":" << q(it->branch)
         << ",\"actor\":{\"kind\":" << q(it->actor_kind) << ",\"id\":" << q(it->actor_id)
         << ",\"model\":" << q(it->actor_model) << "}"
         << ",\"message\":" << q(it->message)
         << ",\"changed_ops\":[" << join_q(it->changed_ops)
         << "],\"render_key\":" << q(it->render_key)
         << ",\"timestamp\":" << q(it->timestamp_utc)
         << ",\"prompt\":" << (it->has_prompt ? q(it->prompt) : std::string("null")) << "}";
    }
    os << "]}";
    return ok_json(os.str());
  }

  if (canon == "ledger.verify") {
    std::vector<LedgerEntry> entries;
    size_t bad_seq = 0;
    const bool verified = d->ledger->verify_chain(entries, bad_seq, err);
    /// WHY: the verdict is published BOTH as the JSON-RPC envelope (no top-level "error"
    /// WHY: member: a tampered ledger is a successful call reporting bad news) AND as an
    /// WHY: explicit ok field inside the result.
    std::ostringstream os;
    os << "{\"doc\":" << q(d->doc_id)
       << ",\"ok\":" << (verified ? "true" : "false")
       << ",\"verified\":" << (verified ? "true" : "false")
       << ",\"entries\":" << entries.size()
       << ",\"tampered\":" << (verified ? "false" : "true")
       << ",\"first_bad_seq\":" << (verified ? -1 : (long long)bad_seq)
       << ",\"error\":" << q(verified ? std::string() : err) << "}";
    return ok_json(os.str());
  }

  /// ---- grade.import (.btgrade or declarative JSON -> one CAS commit) ----------------
  if (canon == "grade.import") {
    std::string path;
    if (!jv_str(p, "path", path) || path.empty()) {
      return fail(RpcError::InvalidParam, "INVALID_PARAM: grade.import needs a 'path'",
                  {"pass a .btgrade sidecar or a declarative JSON edit spec"});
    }
    std::error_code ec;
    if (!fs::exists(path, ec)) {
      return fail(RpcError::InvalidParam, "INVALID_PARAM: no such grade file: " + path);
    }
    GradeGraph imported;
    std::vector<BoundaryWarning> warnings;
    std::string ierr;
    if (!import_btgrade_to_graph(path, imported, warnings, ierr)) {
      return fail(RpcError::InvalidParam, "INVALID_PARAM: grade import failed: " + ierr);
    }
    std::string branch;
    if (!c.need_branch_arg(*d, branch, err)) return fail(RpcError::StoreFailure, err);
    /// Importing onto a new branch name creates it from the current HEAD, so an agent can
    /// land an external grade beside the existing one.
    const bool exists = c.has_branch(*d, branch, code, err);
    if (code != RpcError::Ok) return fail(code, err);
    if (!exists) {
      std::string head_commit, herr0;
      d->store->head_commit(head_commit, herr0);
      if (!head_commit.empty() && !d->store->create_branch(branch, head_commit, herr0)) {
        return fail(RpcError::StoreFailure, herr0);
      }
    }
    ActorInfo default_actor;
    default_actor.kind = "system";
    default_actor.id = "grade.import";
    CommitOutcome co;
    if (!commit_graph(*d, branch, std::string(), GradeGraph(), std::move(imported), p, default_actor,
                      "grade.import", co, code, err)) {
      return fail(code, err,
                  err.find("ledger append failed") != std::string::npos
                      ? std::vector<std::string>{"the commit is present in the store; re-run ledger.verify and re-append the audit entry"}
                      : std::vector<std::string>{});
    }
    std::ostringstream os;
    os << "{\"doc\":" << q(d->doc_id) << ",\"branch\":" << q(branch)
       << ",\"commit\":" << q(co.commit) << ",\"graph_hash\":" << q(co.graph_hash)
       << ",\"op_count\":" << co.op_count << ",\"warnings\":" << warnings_json(warnings) << "}";
    return ok_json(os.str());
  }

  /// ---- grade.export (commit -> native .btgrade document) ----------------------------
  if (canon == "grade.export") {
    std::string commit, ghash;
    GradeGraph g;
    if (!c.load_ref_graph(*d, c.ref_param(), commit, ghash, g, code, err)) return fail(code, err);

    bool allow_lossy = false;
    jv_bool(p, "allow_lossy", allow_lossy);
    bt::BtGradeMeta meta = bt::make_btgrade_meta(d->info, std::string(), 95, 16);
    std::string doc_text;
    std::vector<BoundaryWarning> warnings;
    BoundaryError bcode = BoundaryError::Ok;
    std::string xerr;
    if (!export_graph_to_btgrade_code(g, meta, allow_lossy, doc_text, warnings, bcode, xerr)) {
      if (bcode == BoundaryError::UnsupportedConstruct) {
        /// Refuse instead of silently dropping constructs .btgrade cannot express.
        std::vector<std::string> ops;
        ops.reserve(warnings.size());
        for (const auto& w : warnings) ops.push_back(w.operation);
        std::ostringstream os;
        os << "{\"jsonrpc\":\"2.0\",\"id\":" << c.id
           << ",\"error\":{\"code\":" << rpc_error_json_code(RpcError::GradeUnsupportedConstruct)
           << ",\"message\":" << q(xerr)
           << ",\"data\":{\"type\":" << q(rpc_error_name(RpcError::GradeUnsupportedConstruct))
           << ",\"lossy_constructs\":[" << join_q(ops)
           << "],\"hints\":[" << q(rpc_error_hint(RpcError::GradeUnsupportedConstruct) +
                                   std::string(" or pass allow_lossy:true to drop them"))
           << "]}}}";
        return os.str();
      }
      return fail(RpcError::InvalidParam, xerr);
    }

    std::string out_path;
    if (jv_str(p, "path", out_path) && !out_path.empty()) {
      std::ofstream ofs(out_path);
      if (!ofs) return fail(RpcError::ExportFailed, "EXPORT_FAILED: cannot write " + out_path);
      ofs << doc_text;
      if (!ofs.good()) return fail(RpcError::ExportFailed, "EXPORT_FAILED: write failed " + out_path);
    }
    std::ostringstream os;
    os << "{\"doc\":" << q(d->doc_id) << ",\"commit\":" << q(commit)
       << ",\"graph_hash\":" << q(ghash)
       << ",\"path\":" << q(out_path)
       << ",\"grade_sha256\":" << q(sha256_hex(doc_text))
       << ",\"lossless\":" << (warnings.empty() ? "true" : "false")
       << ",\"document\":" << q(doc_text)
       << ",\"warnings\":" << warnings_json(warnings) << "}";
    return ok_json(os.str());
  }

  /// ---- shoot.cull (read-only directory scan; Vision/decisional fail loud) -----------
  if (canon == "shoot.cull") {
    std::string path;
    if (!jv_str(p, "path", path) || path.empty()) {
      return fail(RpcError::InvalidParam, "INVALID_PARAM: shoot.cull needs a 'path' (dir or file)");
    }
    std::error_code ec;
    if (!fs::exists(path, ec)) {
      return fail(RpcError::InvalidParam, "INVALID_PARAM: no such path: " + path);
    }
    double limit = 0;
    jv_num(p, "limit", limit);
    const size_t cap = size_t(std::max(0.0, limit));
    std::vector<std::string> targets = collect_target_images(path);
    if (targets.empty()) {
      return fail(RpcError::InvalidParam, "INVALID_PARAM: no supported images under " + path,
                  {"shoot.cull accepts .dng/.arw/.cr2/.cr3/.nef/.raf/.orf/.rw2 and RGB files"});
    }
    if (cap > 0 && targets.size() > cap) targets.resize(cap);
    bool decisional = false;
    if (jv(p, "decisional") != nullptr && !jv_bool(p, "decisional", decisional)) {
      return fail(RpcError::InvalidParam, "INVALID_PARAM: shoot.cull 'decisional' must be a boolean");
    }
    bool fast = false;
    if (jv(p, "fast") != nullptr && !jv_bool(p, "fast", fast)) {
      return fail(RpcError::InvalidParam, "INVALID_PARAM: shoot.cull 'fast' must be a boolean");
    }
    bt::CullPolicyOptions policy_opts;
    if (jv(p, "strictness") != nullptr) {
      std::string sname;
      if (!jv_str(p, "strictness", sname) ||
          !bt::parse_cull_strictness(sname, policy_opts.strictness)) {
        return fail(RpcError::InvalidParam,
                    "INVALID_PARAM: shoot.cull 'strictness' accepts only lenient|moderate|strict|extreme");
      }
    }
    if (jv(p, "cull_to_target") != nullptr) {
      double tp = 0.0;
      if (!jv_num(p, "cull_to_target", tp) || tp != std::floor(tp) || tp < 10.0 || tp > 60.0) {
        return fail(RpcError::InvalidParam,
                    "INVALID_PARAM: shoot.cull 'cull_to_target' must be an integer in [10, 60]");
      }
      policy_opts.cull_to_target_pct = int(tp);
    }
    if (!decisional) {
      double cull_ms = 0.0;
      const auto results = bt::cull_images(targets, cull_ms);
      /// WHY: format_cull_json is the human-facing pretty printer; the RPC reply must stay
      /// WHY: on one line.
      return ok_json(compact_json_ws(bt::format_cull_json(results, cull_ms)));
    }
    /// WHY: the decisional scores come from the resident hs-decide-1-flash helper, which
    /// WHY: refuses loudly on this build — the caller gets [MODEL_NOT_INSTALLED], never a
    /// WHY: fabricated keeper score.
    bt::DecisionalEngine& de = bt::DecisionalEngine::shared();
    if (!(de.running() && de.resident())) {
      if (de.running()) de.stop();
      std::string serr;
      if (!de.start(bt::DecisionalEngine::config_from_env(), serr)) {
        return fail(RpcError::ModelNotInstalled, not_installed_message(serr),
                    {"install the hs-decide-1-flash bundle with: blazingtable models install --model hs-decide-1-flash"});
      }
    }
    return fail(RpcError::RenderFailed,
                "DECISION_FAILED: decisional scoring is not implemented in the headless Linux "
                "Studio Kernel (fast=" + std::string(fast ? "true" : "false") +
                    "); the telemetry-only cull is available with decisional=false");
  }

  /// ---- decisional.status / warm / evict / scrub -------------------------------------
  if (canon == "decisional.status") {
    return ok_json("{" + decisional_payload() + "}");
  }

  if (canon == "decisional.warm") {
    bt::DecisionalEngine& de = bt::DecisionalEngine::shared();
    if (!(de.running() && de.resident())) {
      /// WHY: an evicted helper holds no weights; restarting it is the only helper-protocol
      /// WHY: path that reloads the bundle, so an explicit warm restores residency.
      if (de.running()) de.stop();
      std::string serr;
      if (!de.start(bt::DecisionalEngine::config_from_env(), serr)) {
        return fail(RpcError::ModelNotInstalled, not_installed_message(serr),
                    {"install the hs-decide-1-flash bundle with: blazingtable models install --model hs-decide-1-flash"});
      }
    }
    return ok_json("{" + decisional_payload() + "}");
  }

  if (canon == "decisional.evict") {
    std::string eerr;
    if (!bt::DecisionalEngine::shared().evict(&eerr)) {
      return fail(RpcError::RenderFailed, "DECISION_EVICT_FAILED: " + eerr);
    }
    return ok_json("{" + decisional_payload() + "}");
  }

  if (canon == "decisional.scrub") {
    bool active = false;
    if (jv(p, "active") == nullptr || !jv_bool(p, "active", active)) {
      return fail(RpcError::InvalidParam, "INVALID_PARAM: decisional.scrub needs a boolean 'active'");
    }
    bt::DecisionalEngine::set_interactive_scrubbing(active);
    return ok_json("{" + decisional_payload() + "}");
  }

  /// ---- dust.detect (P18 Track A) ----------------------------------------------------
  if (canon == "dust.detect") {
    std::vector<std::string> targets;
    const JsonVal* paths_arr = jv(p, "paths");
    if (paths_arr != nullptr) {
      if (!paths_arr->is_arr()) {
        return fail(RpcError::InvalidParam, "INVALID_PARAM: dust.detect 'paths' must be an array of paths");
      }
      for (const auto& e : paths_arr->arr) {
        if (!e.is_str()) {
          return fail(RpcError::InvalidParam, "INVALID_PARAM: dust.detect 'paths' entries must be strings");
        }
        if (!e.str.empty()) targets.push_back(e.str);
      }
    }
    std::string single_path;
    if (jv_str(p, "path", single_path) && !single_path.empty()) {
      std::error_code ec;
      if (!fs::exists(single_path, ec)) {
        return fail(RpcError::InvalidParam, "INVALID_PARAM: no such path: " + single_path);
      }
      for (const auto& t : collect_target_images(single_path)) targets.push_back(t);
    }
    if (targets.empty()) {
      return fail(RpcError::InvalidParam, "INVALID_PARAM: dust.detect needs 'paths' (or a 'path')",
                  {"pass the frames of one shoot (read-only) so the static sensor pattern can be "
                   "separated from the moving scene"});
    }
    bt::DustDetectOptions dopts;
    double sens = dopts.sensitivity;
    double minf = double(dopts.min_frames);
    if (jv_num_strict(p, "sensitivity", sens) == JvNum::Invalid) {
      return fail(RpcError::InvalidParam, "INVALID_PARAM: dust.detect 'sensitivity' must be a finite number");
    }
    if (jv_num_strict(p, "min_frames", minf) == JvNum::Invalid) {
      return fail(RpcError::InvalidParam, "INVALID_PARAM: dust.detect 'min_frames' must be a finite number");
    }
    if (!(sens >= 0.0 && sens <= 1.0)) {
      return fail(RpcError::InvalidParam, "INVALID_PARAM: dust.detect 'sensitivity' must be in [0, 1]");
    }
    if (minf < 1.0) {
      return fail(RpcError::InvalidParam, "INVALID_PARAM: dust.detect 'min_frames' must be >= 1");
    }
    dopts.sensitivity = sens;
    dopts.min_frames = int32_t(std::lround(minf));
    const bt::DustDetectResult dres = bt::detect_sensor_dust(targets, dopts);
    if (!dres.ok) {
      return fail(RpcError::RenderFailed, "DUST_DETECT_FAILED: " + dres.error,
                  {"frames must decode and share one sensor geometry (>= min_frames)"});
    }
    return ok_json(compact_json_ws(bt::format_dust_detect_json(dres)));
  }

  /// ---- grade.solve_match (P19 Track C) ---------------------------------------------
  if (canon == "grade.solve_match") {
    bt::InverseGradeOptions opts;
    if (!jv_str(p, "source", opts.source_path) || opts.source_path.empty()) {
      return fail(RpcError::InvalidParam, "INVALID_PARAM: grade.solve_match needs 'source'",
                  {"pass a read-only source RAW/RGB path and 'reference' (or 'anchor')"});
    }
    std::string ref_single;
    if (jv_str(p, "reference", ref_single) && !ref_single.empty()) {
      opts.reference_paths.push_back(ref_single);
    }
    std::string anchor_single;
    if (jv_str(p, "anchor", anchor_single) && !anchor_single.empty()) {
      opts.reference_paths.push_back(anchor_single);
    }
    if (const JsonVal* refs_arr = jv_array(p, "references")) {
      for (const auto& e : refs_arr->arr) {
        if (!e.is_str()) {
          return fail(RpcError::InvalidParam,
                      "INVALID_PARAM: grade.solve_match 'references' must be an array of strings");
        }
        if (!e.str.empty()) opts.reference_paths.push_back(e.str);
      }
    }
    if (opts.reference_paths.empty()) {
      return fail(RpcError::InvalidParam,
                  "INVALID_PARAM: grade.solve_match needs 'reference', 'anchor', or 'references'");
    }
    double skin_w = opts.skin_weight;
    double max_dim = double(opts.analysis_long_edge);
    double iters = double(opts.max_iters);
    struct SolveArg {
      const char* name;
      double* value;
    };
    const SolveArg solve_args[] = {{"skin_weight", &skin_w}, {"max_dim", &max_dim},
                                   {"iters", &iters}};
    for (const SolveArg& arg : solve_args) {
      const JvNum r = jv_num_strict(p, arg.name, *arg.value);
      if (r == JvNum::Invalid) {
        return fail(RpcError::InvalidParam,
                    std::string("INVALID_PARAM: grade.solve_match '") + arg.name +
                        "' must be a finite JSON number");
      }
    }
    if (!(skin_w >= 0.0 && skin_w <= 1.0)) {
      return fail(RpcError::InvalidParam, "INVALID_PARAM: grade.solve_match 'skin_weight' must be in [0, 1]");
    }
    if (!(max_dim >= 128.0 && max_dim <= 512.0)) {
      return fail(RpcError::InvalidParam, "INVALID_PARAM: grade.solve_match 'max_dim' must be in [128, 512]");
    }
    if (!(iters >= 1.0 && iters <= 128.0)) {
      return fail(RpcError::InvalidParam, "INVALID_PARAM: grade.solve_match 'iters' must be in [1, 128]");
    }
    opts.skin_weight = float(skin_w);
    opts.analysis_long_edge = uint32_t(std::lround(max_dim));
    opts.max_iters = int32_t(std::lround(iters));
    jv_bool(p, "solve_temperature", opts.solve_temperature);
    jv_bool(p, "solve_curves", opts.solve_curves);
    jv_bool(p, "solve_colorslice", opts.solve_colorslice);
    jv_bool(p, "solve_skinuniformity", opts.solve_skinuniformity);
    bt::InverseGradeResult res;
    std::string gerr;
    if (!bt::solve_inverse_grade(opts, res, gerr)) {
      return fail(RpcError::RenderFailed, "INVERSE_GRADE_FAILED: " + gerr);
    }
    /// SAFETY: the solver wraps its ops as {"ops":[...]}. A missing or malformed wrapper is a
    /// SAFETY: typed INTERNAL error, never an empty op list that would claim "no grade".
    const std::string& ops_wrapped = res.ops_json;
    const bool wrapper_ok = ops_wrapped.size() >= 10 && ops_wrapped.rfind("{\"ops\":[", 0) == 0 &&
                            ops_wrapped.back() == '}' && ops_wrapped[ops_wrapped.size() - 2] == ']';
    if (!wrapper_ok) {
      return fail(RpcError::Internal,
                  "INTERNAL: inverse grade produced a malformed ops wrapper (expected {\"ops\":[...]})");
    }
    const std::string ops_array = ops_wrapped.substr(7, ops_wrapped.size() - 8);
    JsonVal parsed_ops;
    std::string oerr;
    JsonParser oparser(ops_array);
    if (!oparser.parse(parsed_ops, oerr) || !parsed_ops.is_arr()) {
      return fail(RpcError::Internal,
                  "INTERNAL: inverse grade ops payload is not a single valid JSON array");
    }
    const float before = std::isfinite(res.before_de00) ? res.before_de00 : 0.0f;
    const float after = std::isfinite(res.after_de00) ? res.after_de00 : 0.0f;
    const float reduction = (before > 1e-4f) ? (before - after) / before * 100.0f : 0.0f;
    std::ostringstream os;
    os << "{\"ok\":true"
       << ",\"analysis\":{\"width\":" << res.analysis_w << ",\"height\":" << res.analysis_h << "}"
       << ",\"ops\":" << ops_array
       << ",\"before_de00\":" << before
       << ",\"after_de00\":" << after
       << ",\"before_skin_de00\":" << (std::isfinite(res.before_skin_de00) ? res.before_skin_de00 : 0.0f)
       << ",\"skin_de00\":" << (std::isfinite(res.skin_de00) ? res.skin_de00 : 0.0f)
       << ",\"skin_pixels\":" << res.skin_pixels
       << ",\"de00_reduction_pct\":" << reduction
       << ",\"solve_ms\":" << (std::isfinite(res.solve_ms) ? res.solve_ms : 0.0)
       << ",\"iters\":" << res.iters
       << ",\"temperature_solved\":" << (res.temperature_solved ? "true" : "false");
    if (!res.note.empty()) os << ",\"note\":" << q(res.note);
    os << "}";
    return ok_json(os.str());
  }

  /// ---- batch.apply ------------------------------------------------------------------
  if (canon == "batch.apply") {
    /// WHY: batch.apply renders every target through a transient document; that path needs
    /// WHY: the Linux multi-document pipeline that lands with the AMD CLI adapter, so this
    /// WHY: build refuses loudly instead of reporting a per-item success it never rendered.
    return fail(RpcError::RenderFailed,
                "RENDER_FAILED: batch.apply is not implemented in the headless Linux Studio "
                "Kernel; use doc.open + grade.apply + render per source, or the AMD CLI batch "
                "adapter when it is wired");
  }

  return std::string();
}

bool StudioKernel::Impl::render_texture(const std::string& doc_id, const std::string& ref_or_commit,
                                        void* mtl_texture, const ViewOptions& view, bool original,
                                        PipeStats& out_stats, std::string& err) {
  (void)ref_or_commit;
  (void)view;
  (void)out_stats;
  /// WHY: this backend has no drawable: HIP renders into the pinned readback surface and
  /// WHY: the caller reads pixels back, so a live texture present is refused honestly.
  err = "RENDER_FAILED: the headless Linux Studio Kernel has no drawable texture surface";
  if (!mtl_texture) err += " and no texture was supplied";
  (void)doc_id;
  return false;
}

/// ---------------------------------------------------------------------------
/// Public StudioKernel API
/// ---------------------------------------------------------------------------
StudioKernel::StudioKernel() : impl_(std::make_unique<Impl>()) {}
StudioKernel::~StudioKernel() = default;

bool StudioKernel::init(const std::string& metallib_path, const std::string& store_dir,
                        std::string& err) {
  err.clear();
  if (!impl_) return false;
  impl_->metallib = metallib_path;
  impl_->store_dir = store_dir.empty() ? std::string("./studio-store") : store_dir;
  impl_->backend = kLinuxBackendName;
  std::error_code ec;
  fs::create_directories(impl_->store_dir, ec);
  if (ec) {
    err = "STORE_FAILURE: cannot create store dir: " + ec.message();
    return false;
  }
  return true;
}

bool StudioKernel::initialized() const { return impl_ && impl_->initialized(); }

const std::string& StudioKernel::store_dir() const {
  static const std::string empty;
  return impl_ ? impl_->store_dir : empty;
}

std::string StudioKernel::metallib_path() const { return impl_ ? impl_->metallib : std::string(); }
uint64_t StudioKernel::decode_count() const { return impl_ ? impl_->decode_count : 0; }

void StudioKernel::set_cache_limits(uint32_t max_cached_sources, uint64_t cache_mb) {
  if (!impl_) return;
  std::lock_guard<std::mutex> lk(impl_->mu);
  impl_->max_cached_sources = max_cached_sources;
  impl_->cache_mb = cache_mb;
  impl_->enforce_cache_limits(std::string());
}

uint32_t StudioKernel::max_cached_sources() const { return impl_ ? impl_->max_cached_sources : 0; }
uint64_t StudioKernel::cache_mb() const { return impl_ ? impl_->cache_mb : 0; }
uint64_t StudioKernel::cache_evictions() const { return impl_ ? impl_->evictions : 0; }

void* StudioKernel::mtl_device() const { return nullptr; }
void* StudioKernel::mtl_queue() const { return nullptr; }

RpcResponse StudioKernel::handle(const std::string& req_json) {
  RpcResponse r;
  if (!impl_) {
    r.ok = false;
    r.error = RpcError::Internal;
    r.error_message = "INTERNAL: kernel not initialized";
    r.result_json = "null";
    return r;
  }
  std::lock_guard<std::mutex> lk(impl_->mu);
  if (!impl_->initialized()) {
    r.ok = false;
    r.error = RpcError::Internal;
    r.error_message = "INTERNAL: kernel not initialized";
    r.result_json = impl_->error_json(r.error, r.error_message, "null", {});
    return r;
  }
  JsonVal parsed;
  std::string jerr;
  JsonParser parser(req_json);
  if (!parser.parse(parsed, jerr) || !parsed.is_obj()) {
    r.ok = false;
    r.error = RpcError::InvalidParam;
    r.error_message = "INVALID_PARAM: request is not a JSON object";
    r.result_json = impl_->error_json(r.error, r.error_message, "null",
                                      {"send a JSON-RPC 2.0 object {\"method\":..., \"params\":{...}}"});
    return r;
  }
  return impl_->handle_impl(parsed);
}

std::string StudioKernel::dispatch_rpc(const std::string& req_json) {
  const RpcResponse r = handle(req_json);
  if (r.is_notification) return std::string();
  return r.result_json;
}

std::string StudioKernel::dispatch_method(const std::string& method, const std::string& params_json,
                                         const std::string& id_json) {
  if (!impl_ || !impl_->initialized()) {
    return impl_ ? impl_->error_json(RpcError::Internal, "INTERNAL: kernel not initialized", id_json, {})
                 : std::string("null");
  }
  std::lock_guard<std::mutex> lk(impl_->mu);
  JsonVal parsed;
  const JsonVal* params = nullptr;
  if (!params_json.empty() && params_json != "null") {
    std::string perr;
    JsonParser parser(params_json);
    if (parser.parse(parsed, perr) && parsed.is_obj()) params = &parsed;
  }
  return impl_->call_method(method, params, id_json);
}

bool StudioKernel::render_to_texture(const std::string& doc_id, const std::string& ref_or_commit,
                                     void* mtl_texture, const ViewOptions& view, PipeStats& out_stats,
                                     std::string& err) {
  return impl_ && impl_->render_texture(doc_id, ref_or_commit, mtl_texture, view, false, out_stats, err);
}

bool StudioKernel::render_original_to_texture(const std::string& doc_id, void* mtl_texture,
                                              const ViewOptions& view, PipeStats& out_stats,
                                              std::string& err) {
  return impl_ && impl_->render_texture(doc_id, std::string(), mtl_texture, view, true, out_stats, err);
}

bool StudioKernel::copy_scopes_histogram(uint32_t out_hist1024[1024]) {
  if (!impl_ || !out_hist1024) return false;
  std::lock_guard<std::mutex> lk(impl_->mu);
  auto it = impl_->docs.find(impl_->last_rendered_doc);
  if (it == impl_->docs.end() || !it->second->engine) return false;
  return it->second->engine->copy_scopes_histogram(out_hist1024);
}

void* StudioKernel::scope_texture(int32_t kind) {
  if (!impl_) return nullptr;
  std::lock_guard<std::mutex> lk(impl_->mu);
  auto it = impl_->docs.find(impl_->last_rendered_doc);
  if (it == impl_->docs.end() || !it->second->engine) return nullptr;
  return it->second->engine->scope_texture(kind);
}

bool StudioKernel::scope_metrics(ScopeMetrics& out) {
  if (!impl_) return false;
  std::lock_guard<std::mutex> lk(impl_->mu);
  auto it = impl_->docs.find(impl_->last_rendered_doc);
  if (it == impl_->docs.end() || !it->second->engine) return false;
  if (!it->second->engine->scope_metrics(out)) return false;
  /// WHY: these metric floats cross the JSON boundary (Scopes inspector); a non-finite or
  /// WHY: negative value would serialise as invalid JSON, so the facade reports the metrics
  /// WHY: as unavailable under the no-NaN/Inf contract instead of handing garbage out.
  const float metrics[7] = {out.vectorscope_skin_line_pct, out.vectorscope_mean_hue_deg,
                            out.vectorscope_mean_chroma, out.gamut_out_of_gamut_pct,
                            out.luma_min, out.luma_p50, out.luma_max};
  for (int i = 0; i < 7; ++i) {
    const float v = metrics[i];
    if (!std::isfinite(v) || v < 0.0f || v > 1.0e6f) return false;
  }
  return true;
}

std::string StudioKernel::describe_json() const {
  if (!impl_ || !impl_->initialized()) return "{}";
  std::lock_guard<std::mutex> lk(impl_->mu);
  std::ostringstream os;
  os << "{\"kernel\":\"blazingtable-agent\",\"version\":" << detail::q(kKernelVersion)
     << ",\"store\":" << detail::q(impl_->store_dir)
     << ",\"gpu\":" << detail::q(impl_->backend.empty() ? "none" : impl_->backend)
     /// The op/param catalog is the engine catalog itself (see core/module_catalog.h):
     /// identical bytes to the x-blazingtable-ops schema, so Studio and the CLI cannot
     /// disagree.
     << ",\"op_count\":" << engine_op_catalog().size()
     << ",\"ops\":" << engine_op_catalog_json()
     << ",\"mask\":" << engine_mask_schema_json()
     << ",\"multi_instance_ops\":[";
  bool first_inst = true;
  for (const auto& op : engine_multi_instance_ops()) {
    os << (first_inst ? "" : ",") << detail::q(op);
    first_inst = false;
  }
  os << "],\"studio_ops\":[\"studio_note\"]"
     << ",\"schema_source\":\"blazingtable schema ops\""
     << ",\"methods\":" << studio_methods_json() << "}";
  return os.str();
}

std::string StudioKernel::methods_json() const { return studio_methods_json(); }

}  // namespace studio
}  // namespace bt

/// ---------------------------------------------------------------------------
/// Studio Kernel C ABI — thin pass-through over StudioKernel (studio_capi.h)
/// ---------------------------------------------------------------------------
struct bt_studio_t {
  bt::studio::StudioKernel kernel;
  bool ready = false;
};

namespace {

void capi_set_err(char* buf, int len, const std::string& msg) {
  if (buf && len > 0) std::snprintf(buf, size_t(len), "%s", msg.c_str());
}

char* capi_dup_str(const std::string& s) {
  char* p = static_cast<char*>(std::malloc(s.size() + 1));
  if (p) std::memcpy(p, s.c_str(), s.size() + 1);
  return p;
}

bt::studio::ViewOptions capi_to_view(const bt_studio_view_opts_c* o) {
  bt::studio::ViewOptions v;
  if (!o) return v;
  v.edr = o->edr;
  v.zebras = o->zebras;
  v.soft_proof = o->soft_proof;
  switch (o->soft_proof_color_space) {
    case 0: v.soft_proof_profile = "srgb"; break;
    case 2: v.soft_proof_profile = "adobe-rgb"; break;
    case 3: v.soft_proof_profile = "rec2020"; break;
    case 1:
    default: v.soft_proof_profile = "display-p3"; break;
  }
  /// P18 Track C — custom ICC soft-proof profile + out-of-gamut warning overlay.
  v.gamut_warning = o->gamut_warning;
  if (o->soft_proof_icc_path && o->soft_proof_icc_path[0] != '\0') {
    v.soft_proof_icc_path = o->soft_proof_icc_path;
    v.soft_proof_profile = o->soft_proof_icc_path;
  }
  v.zoom = o->zoom > 0.0f ? o->zoom : 1.0f;
  return v;
}

void capi_fill_stats(bt_studio_stats_c* out_stats, const bt::PipeStats& stats) {
  if (!out_stats) return;
  out_stats->gpu_ms = stats.gpu_ms;
  out_stats->wall_ms = stats.wall_ms;
  out_stats->ane_ms = stats.ane_ms;
  out_stats->dispatches = stats.dispatch_count;
  out_stats->fused_ops = stats.fused_ops_count;
  out_stats->out_width = stats.out_width;
  out_stats->out_height = stats.out_height;
  out_stats->nan_count = stats.nan_count;
  out_stats->inf_count = stats.inf_count;
  out_stats->used_ane = stats.used_ane;
  out_stats->used_fusion = stats.used_fusion;
}

}  // namespace

extern "C" {

bt_studio_t* bt_studio_create(const char* metallib_path, const char* store_dir) {
  auto* s = new bt_studio_t();
  std::string err;
  if (!s->kernel.init(metallib_path ? std::string(metallib_path) : std::string(),
                      store_dir ? std::string(store_dir) : std::string("./studio-store"), err)) {
    std::fprintf(stderr, "[blazingtable-agent] init error: %s\n", err.c_str());
    delete s;
    return nullptr;
  }
  s->ready = true;
  return s;
}

void bt_studio_destroy(bt_studio_t* studio) { delete studio; }

char* bt_studio_rpc(bt_studio_t* studio, const char* req_json) {
  if (!studio || !studio->ready || !req_json) return nullptr;
  return capi_dup_str(studio->kernel.dispatch_rpc(req_json));
}

bool bt_studio_render_to_texture(bt_studio_t* studio,
                                 const char* doc_id,
                                 const char* ref_or_commit,
                                 void* mtl_texture,
                                 const bt_studio_view_opts_c* view_opts,
                                 bt_studio_stats_c* out_stats,
                                 char* err_buf,
                                 int err_len) {
  if (!studio || !studio->ready) {
    capi_set_err(err_buf, err_len, "studio kernel not initialized");
    return false;
  }
  if (!doc_id || !mtl_texture) {
    capi_set_err(err_buf, err_len, "doc_id and mtl_texture are required");
    return false;
  }
  bt::PipeStats stats{};
  const bt::studio::ViewOptions view = capi_to_view(view_opts);
  std::string err;
  if (!studio->kernel.render_to_texture(doc_id, ref_or_commit ? std::string(ref_or_commit) : std::string(),
                                        mtl_texture, view, stats, err)) {
    capi_set_err(err_buf, err_len, err);
    return false;
  }
  capi_fill_stats(out_stats, stats);
  return true;
}

bool bt_studio_render_original_to_texture(bt_studio_t* studio,
                                         const char* doc_id,
                                         void* mtl_texture,
                                         const bt_studio_view_opts_c* view_opts,
                                         bt_studio_stats_c* out_stats,
                                         char* err_buf,
                                         int err_len) {
  if (!studio || !studio->ready) {
    capi_set_err(err_buf, err_len, "studio kernel not initialized");
    return false;
  }
  if (!doc_id || !mtl_texture) {
    capi_set_err(err_buf, err_len, "doc_id and mtl_texture are required");
    return false;
  }
  bt::PipeStats stats{};
  const bt::studio::ViewOptions view = capi_to_view(view_opts);
  std::string err;
  if (!studio->kernel.render_original_to_texture(doc_id, mtl_texture, view, stats, err)) {
    capi_set_err(err_buf, err_len, err);
    return false;
  }
  capi_fill_stats(out_stats, stats);
  return true;
}

bool bt_studio_get_scopes_histogram(bt_studio_t* studio, uint32_t out_hist1024[1024]) {
  if (!studio || !studio->ready || !out_hist1024) return false;
  return studio->kernel.copy_scopes_histogram(out_hist1024);
}

/// P18 Track C — borrowed GPU scope texture (zero copy on the kernel's device).
void* bt_studio_get_scope_texture(bt_studio_t* studio, int32_t kind) {
  if (!studio || !studio->ready) return nullptr;
  return studio->kernel.scope_texture(kind);
}

bool bt_studio_get_scope_metrics(bt_studio_t* studio, bt_studio_scope_metrics_c* out) {
  if (!studio || !studio->ready || !out) return false;
  bt::ScopeMetrics m;
  if (!studio->kernel.scope_metrics(m) || !m.valid) return false;
  out->vectorscope_skin_line_pct = m.vectorscope_skin_line_pct;
  out->vectorscope_mean_hue_deg = m.vectorscope_mean_hue_deg;
  out->vectorscope_mean_chroma = m.vectorscope_mean_chroma;
  out->gamut_out_of_gamut_pixels = m.gamut_out_of_gamut_pixels;
  out->gamut_total_pixels = m.gamut_total_pixels;
  out->gamut_out_of_gamut_pct = m.gamut_out_of_gamut_pct;
  out->luma_min = m.luma_min;
  out->luma_p50 = m.luma_p50;
  out->luma_max = m.luma_max;
  out->valid = true;
  return true;
}

void* bt_studio_get_mtl_device(bt_studio_t* studio) {
  if (!studio || !studio->ready) return nullptr;
  return studio->kernel.mtl_device();
}

uint64_t bt_studio_decode_count(bt_studio_t* studio) {
  return studio ? studio->kernel.decode_count() : 0;
}

char* bt_studio_describe(bt_studio_t* studio) {
  if (!studio || !studio->ready) return nullptr;
  return capi_dup_str(studio->kernel.describe_json());
}

bool bt_studio_decisional_status(bt_studio_t* studio, bt_studio_decisional_status_c* out) {
  if (!out) return false;
  std::memset(out, 0, sizeof(*out));
  if (!studio || !studio->ready) return false;
  const bt::DecisionalStatus st = bt::DecisionalEngine::shared().status();
  out->running = st.running;
  out->resident = st.resident;
  out->paused_for_scrub = st.paused_for_scrub;
  std::snprintf(out->model_id, sizeof(out->model_id), "%s", st.model_id.c_str());
  out->cold_start_ms = st.cold_start_ms;
  out->warm_infer_count = st.warm_infer_count;
  out->valid = true;
  return true;
}

bool bt_studio_decisional_warm(bt_studio_t* studio, char* err_buf, int err_len) {
  if (!studio || !studio->ready) {
    capi_set_err(err_buf, err_len, "studio kernel not initialized");
    return false;
  }
  bt::DecisionalEngine& engine = bt::DecisionalEngine::shared();
  if (engine.running() && engine.resident()) return true;
  if (engine.running()) engine.stop();
  std::string err;
  if (!engine.start(bt::DecisionalEngine::config_from_env(), err)) {
    capi_set_err(err_buf, err_len,
                 err.empty() ? std::string("[MODEL_NOT_INSTALLED] hs-decide-1-flash runtime unavailable")
                             : err);
    return false;
  }
  return true;
}

bool bt_studio_decisional_evict(bt_studio_t* studio, char* err_buf, int err_len) {
  if (!studio || !studio->ready) {
    capi_set_err(err_buf, err_len, "studio kernel not initialized");
    return false;
  }
  std::string err;
  if (!bt::DecisionalEngine::shared().evict(&err)) {
    capi_set_err(err_buf, err_len, err);
    return false;
  }
  return true;
}

bool bt_studio_decisional_set_scrubbing(bt_studio_t* studio, bool active) {
  if (!studio || !studio->ready) return false;
  bt::DecisionalEngine::set_interactive_scrubbing(active);
  return true;
}

void bt_studio_free_string(char* s) { std::free(s); }

}  // extern "C"
