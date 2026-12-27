/// Studio Kernel split — RPC error tables, strict JSON parsing/validation and the
/// file/format helpers every other studio_kernel_* translation unit builds on.

#include "studio/studio_kernel_internal.h"

#include <CommonCrypto/CommonDigest.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <iomanip>
#include <limits>
#include <set>
#include <sstream>
#include <string>
#include <vector>

namespace bt {
namespace studio {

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
     "install missing CoreML weights with: blazingtable models install"},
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

namespace detail {

/// Foundation JSON helpers (NSJSONSerialization only: zero new dependencies)
id jv(NSDictionary* d, const char* key) {
  if (!d) return nil;
  return d[[NSString stringWithUTF8String:key]];
}

std::string jstr(id v) {
  if (![v isKindOfClass:[NSString class]]) return std::string();
  return std::string([(NSString*)v UTF8String]);
}

bool jv_str(NSDictionary* d, const char* key, std::string& out) {
  id v = jv(d, key);
  if (![v isKindOfClass:[NSString class]]) return false;
  out = jstr(v);
  return true;
}

/// JSON numbers only: Foundation bridges JSON true/false to NSNumber as well, so a
/// boolean must never pass a numeric field check. Non-finite values are rejected
/// too: a legal JSON document cannot produce them.
bool jv_is_number(id v) {
  if (![v isKindOfClass:[NSNumber class]]) return false;
  if (CFGetTypeID((__bridge CFTypeRef)v) == CFBooleanGetTypeID()) return false;
  return std::isfinite([(NSNumber*)v doubleValue]);
}

// WHY: one bool would collapse "the caller omitted the field" and "the caller
/// sent a boolean/string/NaN for it", and the second case must fail loudly
/// instead of falling back to a default.
JvNum jv_num_strict(NSDictionary* d, const char* key, double& out) {
  id v = jv(d, key);
  if (v == nil || v == [NSNull null]) return JvNum::Missing;
  if (!jv_is_number(v)) return JvNum::Invalid;
  const double dv = [(NSNumber*)v doubleValue];
  if (!std::isfinite(dv)) return JvNum::Invalid;
  out = dv;
  return JvNum::Value;
}

bool jv_num(NSDictionary* d, const char* key, double& out) {
  return jv_num_strict(d, key, out) == JvNum::Value;
}

bool jv_bool(NSDictionary* d, const char* key, bool& out) {
  id v = jv(d, key);
  if (![v isKindOfClass:[NSNumber class]]) return false;
  out = [(NSNumber*)v boolValue];
  return true;
}

NSDictionary* jv_dict(NSDictionary* d, const char* key) {
  id v = jv(d, key);
  return [v isKindOfClass:[NSDictionary class]] ? (NSDictionary*)v : nil;
}

NSArray* jv_array(NSDictionary* d, const char* key) {
  id v = jv(d, key);
  return [v isKindOfClass:[NSArray class]] ? (NSArray*)v : nil;
}

std::string q(const std::string& s) { return "\"" + json_escape(s) + "\""; }

std::string fnum(float v) {
  if (!std::isfinite(v)) return "0";
  std::ostringstream os;
  os << std::setprecision(std::numeric_limits<float>::max_digits10) << v;
  return os.str();
}

bool reject_unknown(NSDictionary* params, const std::vector<const char*>& allowed, std::string& bad) {
  if (!params) return true;
  for (id k in params) {
    if (![k isKindOfClass:[NSString class]]) { bad = "<non-string key>"; return false; }
    const std::string ks = jstr(k);
    bool ok = false;
    for (const char* a : allowed) {
      if (ks == a) { ok = true; break; }
    }
    if (!ok) { bad = ks; return false; }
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

// SAFETY: a serialization failure must never collapse into an empty mask JSON
/// (which the caller would only report as "not an object"); the typed result
/// carries the cause so the diagnostic names what actually went wrong.
JsonTextResult json_text_of(id obj) {
  JsonTextResult r;
  if (obj == nil) {
    r.code = RpcError::InvalidParam;
    r.cause = "value is nil";
    return r;
  }
  @try {
    if (![NSJSONSerialization isValidJSONObject:obj]) {
      r.code = RpcError::InvalidParam;
      r.cause = "value is not a serializable JSON object";
      return r;
    }
    NSError* jerr = nil;
    NSData* data = [NSJSONSerialization dataWithJSONObject:obj options:0 error:&jerr];
    if (data == nil) {
      r.code = RpcError::Internal;
      r.cause = jerr ? std::string([[jerr localizedDescription] UTF8String])
                     : std::string("NSJSONSerialization returned no data");
      return r;
    }
    r.text.assign(static_cast<const char*>(data.bytes), data.length);
    r.ok = true;
    return r;
  } @catch (NSException* ex) {
    r.code = RpcError::Internal;
    r.cause = [ex reason] ? std::string([[[ex reason] description] UTF8String])
                          : std::string("Objective-C exception");
    return r;
  } @catch (...) {
    r.code = RpcError::Internal;
    r.cause = "unknown Objective-C exception";
    return r;
  }
}

/// Strict: the text must be exactly ONE JSON value of `expected` with no trailing
/// garbage, so a malformed payload can never be mistaken for a valid array.
bool json_parse_exact(const std::string& text, Class expected, id* out) {
  if (out) *out = nil;
  if (text.empty()) return false;
  NSError* perr = nil;
  id parsed = [NSJSONSerialization JSONObjectWithData:
                                [NSData dataWithBytes:text.data() length:text.size()]
                                                options:0
                                                  error:&perr];
  if (perr != nil || parsed == nil) return false;
  if (expected != nil && ![parsed isKindOfClass:expected]) return false;
  if (out) *out = parsed;
  return true;
}

bool has_nonfinite_nsnumber(id obj) {
  if (obj == nil || obj == [NSNull null]) return false;
  if ([obj isKindOfClass:[NSNumber class]]) {
    const double d = [(NSNumber*)obj doubleValue];
    const float max_f = std::numeric_limits<float>::max();
    uint64_t bits = 0;
    std::memcpy(&bits, &d, sizeof(bits));
    if (((bits >> 52) & 0x7FFull) == 0x7FFull) return true;
    return d < -double(max_f) || d > double(max_f);
  }
  if ([obj isKindOfClass:[NSArray class]]) {
    for (id el in (NSArray*)obj) {
      if (has_nonfinite_nsnumber(el)) return true;
    }
  } else if ([obj isKindOfClass:[NSDictionary class]]) {
    for (id key in (NSDictionary*)obj) {
      if (has_nonfinite_nsnumber([(NSDictionary*)obj objectForKey:key])) return true;
    }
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

/// Streaming SHA-256 over a file: 64 KiB chunks through CC_SHA256_Init/Update/
/// Final, so hashing a 60+ MP RAW never allocates the whole file (peak RSS stays
/// flat regardless of source size). Returns the hex digest in `out_hash`.
constexpr size_t kHashChunkBytes = 64 * 1024;

bool sha256_file_streaming(const std::string& path, std::string& out_hash, uint64_t& out_size,
                          std::string& err) {
  int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
  if (fd < 0) {
    err = std::string("cannot open '") + path + "': " + std::strerror(errno);
    return false;
  }
  CC_SHA256_CTX ctx;
  CC_SHA256_Init(&ctx);
  std::vector<uint8_t> buf(kHashChunkBytes);
  uint64_t total = 0;
  for (;;) {
    const ssize_t n = ::read(fd, buf.data(), buf.size());
    if (n < 0) {
      if (errno == EINTR) continue;
      err = std::string("read failed for '") + path + "': " + std::strerror(errno);
      ::close(fd);
      return false;
    }
    if (n == 0) break;
    CC_SHA256_Update(&ctx, buf.data(), static_cast<CC_LONG>(n));
    total += static_cast<uint64_t>(n);
  }
  ::close(fd);
  unsigned char digest[CC_SHA256_DIGEST_LENGTH];
  CC_SHA256_Final(digest, &ctx);
  out_hash = to_hex(std::vector<uint8_t>(digest, digest + CC_SHA256_DIGEST_LENGTH));
  out_size = total;
  return true;
}

/// Identity of a source file on disk: changes to any of these mean the bytes we
/// already decoded are stale and must be re-decoded.

bool stat_file(const std::string& path, FileStamp& out) {
  struct ::stat st{};
  if (::stat(path.c_str(), &st) != 0) return false;
  out.dev = static_cast<uint64_t>(st.st_dev);
  out.ino = static_cast<uint64_t>(st.st_ino);
  out.size = static_cast<uint64_t>(st.st_size);
  out.mtime_ns = static_cast<int64_t>(st.st_mtimespec.tv_sec) * 1000000000LL +
                 static_cast<int64_t>(st.st_mtimespec.tv_nsec);
  return true;
}

bool same_stamp(const FileStamp& a, const FileStamp& b) {
  return a.dev == b.dev && a.ino == b.ino && a.size == b.size && a.mtime_ns == b.mtime_ns;
}

std::string hex_ptr(const void* p) {
  char buf[32];
  std::snprintf(buf, sizeof(buf), "0x%llx",
                static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(p)));
  return std::string(buf);
}

bool parse_format(const std::string& s, OutputFormat& out) {
  std::string v = s;
  std::transform(v.begin(), v.end(), v.begin(), ::tolower);
  if (v == "png") { out = OutputFormat::Png; return true; }
  if (v == "tiff" || v == "tif") { out = OutputFormat::Tiff; return true; }
  if (v == "jpeg" || v == "jpg") { out = OutputFormat::Jpeg; return true; }
  if (v == "heic" || v == "heif") { out = OutputFormat::Heic; return true; }
  if (v == "none") { out = OutputFormat::None; return true; }
  return false;
}

bool parse_color_space(const std::string& s, OutputColorSpace& out, bool& display_p3) {
  std::string v = s;
  std::transform(v.begin(), v.end(), v.begin(), ::tolower);
  display_p3 = false;
  if (v == "srgb" || v.empty()) { out = OutputColorSpace::SRGB; return true; }
  if (v == "display-p3" || v == "displayp3" || v == "p3") {
    out = OutputColorSpace::DisplayP3; display_p3 = true; return true;
  }
  if (v == "adobe-rgb" || v == "adobergb" || v == "adobe_rgb") { out = OutputColorSpace::AdobeRGB; return true; }
  if (v == "rec2020" || v == "lin_rec2020") { out = OutputColorSpace::Rec2020; return true; }
  return false;
}

/// The RPC transport frames exactly one response per line, so any payload handed to
/// it must be a single line of JSON. Whitespace outside string literals is dropped;
/// string contents (paths, names) are left byte-for-byte intact.
std::string compact_json_ws(const std::string& json) {
  std::string out;
  out.reserve(json.size());
  bool in_string = false;
  bool escaped = false;
  for (const char c : json) {
    if (in_string) {
      out.push_back(c);
      if (escaped) escaped = false;
      else if (c == '\\') escaped = true;
      else if (c == '"') in_string = false;
      continue;
    }
    if (c == '"') {
      in_string = true;
      out.push_back(c);
      continue;
    }
    if (c == ' ' || c == '\t' || c == '\n' || c == '\r') continue;
    out.push_back(c);
  }
  return out;
}

bool supported_image_ext(const fs::path& p) {
  std::string e = p.extension().string();
  std::transform(e.begin(), e.end(), e.begin(), ::tolower);
  static const std::set<std::string> kExts = {
      ".arw", ".dng", ".cr2", ".cr3", ".nef", ".raf", ".orf", ".rw2", ".pef", ".srw",
      ".3fr", ".ari", ".bay", ".dcr", ".erf", ".fff", ".iiq", ".k25", ".kdc", ".mef",
      ".mos", ".mrw", ".nef", ".nrw", ".pxn", ".r3d", ".raw", ".rwl", ".sr2", ".srf",
      ".x3f", ".jpg", ".jpeg", ".png", ".tif", ".tiff", ".heic", ".heif", ".webp"};
  return kExts.count(e) > 0;
}

/// `child` is `parent` itself or lives inside it (both resolved).
bool path_within(const fs::path& child, const fs::path& parent) {
  std::error_code ec;
  const fs::path c = fs::weakly_canonical(fs::absolute(child, ec), ec);
  if (ec) return false;
  const fs::path p = fs::weakly_canonical(fs::absolute(parent, ec), ec);
  if (ec) return false;
  auto ci = c.begin();
  for (auto pi = p.begin(); pi != p.end(); ++pi, ++ci) {
    if (ci == c.end() || *ci != *pi) return false;
  }
  return true;
}

std::string default_ext(OutputFormat f) {
  switch (f) {
    case OutputFormat::Png: return "png";
    case OutputFormat::Tiff: return "tiff";
    case OutputFormat::Jpeg: return "jpg";
    case OutputFormat::Heic: return "heic";
    case OutputFormat::None: return "png";
  }
  return "png";
}

}  // namespace detail

std::string StudioKernel::Impl::error_json(RpcError code, const std::string& message,
                                           const std::string& id_json,
                                           const std::vector<std::string>& hints) {
  std::vector<std::string> effective = hints;
  if (effective.empty()) {
    append_extracted_hints(message, effective);
    effective.push_back(rpc_error_hint(code));
  }
  std::ostringstream os;
  os << "{\"jsonrpc\":\"2.0\",\"id\":" << (id_json.empty() ? "null" : id_json)
     << ",\"error\":{\"code\":" << rpc_error_json_code(code) << ",\"message\":" << q(message)
     << ",\"data\":{\"type\":" << q(rpc_error_name(code)) << ",\"hints\":[" << join_q(effective) << "]}}}";
  return os.str();
}

}  // namespace studio
}  // namespace bt
