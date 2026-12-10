// Studio Kernel (Stage 2) — implementation.
//
// One MTLDevice + one MTLCommandQueue + one decoded-RAW source cache for the
// whole process. Every document gets its own MetalEngine (init_shared) and its
// own content-addressed StudioStore + EditLedger, but the sensor buffer is
// shared, so one load_raw_zero_copy() feeds every branch and every render.

#include "studio/studio_kernel.h"

#include "core/lut_style_loader.h"
#include "core/scene_intel.h"
#include "core/xmp_codec.h"
#include "metal/metal_engine.h"
#include "silicon/media_export.h"
#include "studio/edit_ledger.h"
#include "studio/studio_store.h"
#include "studio/xmp_boundary.h"

#import <Foundation/Foundation.h>
#import <ImageIO/ImageIO.h>
#import <Metal/Metal.h>

#include <CommonCrypto/CommonDigest.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <map>
#include <mutex>
#include <set>
#include <sstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace bt {
namespace studio {

// ---------------------------------------------------------------------------
// Error tables
// ---------------------------------------------------------------------------
const char* rpc_error_name(RpcError e) {
  switch (e) {
    case RpcError::Ok: return "OK";
    case RpcError::UnknownMethod: return "UNKNOWN_METHOD";
    case RpcError::UnknownField: return "UNKNOWN_FIELD";
    case RpcError::InvalidParam: return "INVALID_PARAM";
    case RpcError::RevisionConflict: return "REVISION_CONFLICT";
    case RpcError::DocNotFound: return "DOC_NOT_FOUND";
    case RpcError::BranchNotFound: return "BRANCH_NOT_FOUND";
    case RpcError::CommitNotFound: return "COMMIT_NOT_FOUND";
    case RpcError::XmpLossyExport: return "XMP_LOSSY_EXPORT";
    case RpcError::DecodeFailed: return "DECODE_FAILED";
    case RpcError::ExportFailed: return "EXPORT_FAILED";
    case RpcError::RenderFailed: return "RENDER_FAILED";
    case RpcError::StoreFailure: return "STORE_FAILURE";
    case RpcError::Internal: return "INTERNAL";
  }
  return "INTERNAL";
}

int rpc_error_json_code(RpcError e) {
  switch (e) {
    case RpcError::Ok: return 0;
    case RpcError::UnknownMethod: return -32601;
    case RpcError::UnknownField: return -32602;
    case RpcError::InvalidParam: return -32602;
    case RpcError::RevisionConflict: return 40900;
    case RpcError::DocNotFound: return 40401;
    case RpcError::BranchNotFound: return 40402;
    case RpcError::CommitNotFound: return 40403;
    case RpcError::XmpLossyExport: return 42201;
    case RpcError::DecodeFailed: return 42202;
    case RpcError::ExportFailed: return 42203;
    case RpcError::RenderFailed: return 42204;
    case RpcError::StoreFailure: return 50001;
    case RpcError::Internal: return -32603;
  }
  return -32603;
}

const char* rpc_error_hint(RpcError e) {
  switch (e) {
    case RpcError::Ok: return "";
    case RpcError::UnknownMethod: return "call studio.describe to list every supported method";
    case RpcError::UnknownField: return "remove the field, or call studio.describe for the accepted fields";
    case RpcError::InvalidParam: return "check the argument type/range declared by studio.describe";
    case RpcError::RevisionConflict: return "re-read the head with doc.get, then retry grade.apply";
    case RpcError::DocNotFound: return "call doc.open with doc and path first";
    case RpcError::BranchNotFound: return "call branch.list to see the available branches";
    case RpcError::CommitNotFound: return "call doc.log for the commits reachable from the head";
    case RpcError::XmpLossyExport: return "export with allow_lossy:true, or drop the studio-only nodes";
    case RpcError::DecodeFailed: return "verify the file exists and is a supported RAW/RGB image";
    case RpcError::ExportFailed: return "check the output path is writable and the extension supported";
    case RpcError::RenderFailed: return "call grade.validate on the branch head to inspect the graph";
    case RpcError::StoreFailure: return "check the store directory is writable";
    case RpcError::Internal: return "re-run the request; file a bug with the exact request json";
  }
  return "";
}

namespace {

constexpr const char* kKernelVersion = BLAZINGTABLE_VERSION;

// ---------------------------------------------------------------------------
// Foundation JSON helpers (NSJSONSerialization only: zero new dependencies)
// ---------------------------------------------------------------------------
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

bool jv_num(NSDictionary* d, const char* key, double& out) {
  id v = jv(d, key);
  if (![v isKindOfClass:[NSNumber class]]) return false;
  out = [(NSNumber*)v doubleValue];
  return true;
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

// Streaming SHA-256 over a file: 64 KiB chunks through CC_SHA256_Init/Update/
// Final, so hashing a 60+ MP RAW never allocates the whole file (peak RSS stays
// flat regardless of source size). Returns the hex digest in `out_hash`.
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

// Identity of a source file on disk: changes to any of these mean the bytes we
// already decoded are stale and must be re-decoded.
struct FileStamp {
  uint64_t dev = 0;
  uint64_t ino = 0;
  uint64_t size = 0;
  int64_t mtime_ns = 0;
};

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

const char* format_name(OutputFormat f) {
  switch (f) {
    case OutputFormat::Png: return "png";
    case OutputFormat::Tiff: return "tiff";
    case OutputFormat::Jpeg: return "jpeg";
    case OutputFormat::Heic: return "heic";
    case OutputFormat::None: return "none";
  }
  return "png";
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

// ---------------------------------------------------------------------------
// Output telemetry (doc.inspect / render include_metrics)
//
// The readback is stride-sampled so a 60+ MP export costs ~8 MB of scratch, not
// a full-resolution float copy: percentiles, clipping, focus and a robust noise
// estimate need statistics, not every pixel.
// ---------------------------------------------------------------------------
constexpr size_t kMetricMaxSamples = size_t(1) << 21;  // 2 M sampled pixels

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

  // 4-neighbor Laplacian on the sampled luma grid: RMS gives a normalized focus
  // score, the median of |response| gives a robust white-noise sigma estimate
  // (median(|L|) = 0.6745 * sigma * sqrt(20) for Gaussian noise).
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

// The RPC transport frames exactly one response per line, so any payload handed to
// it must be a single line of JSON. Whitespace outside string literals is dropped;
// string contents (paths, names) are left byte-for-byte intact.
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

// ---------------------------------------------------------------------------
// Cheap metadata probes / path guards
// ---------------------------------------------------------------------------
struct SourceExif {
  std::string make, model, lens, timestamp;
  float iso = 0.0f, aperture = 0.0f, shutter = 0.0f;
  int32_t orientation = 1;
  bool ok = false;
};

// Metadata-only ImageIO read (never decodes pixels), so probing 100 RAWs costs
// a few milliseconds per file and no sensor-sized allocations.
SourceExif probe_source_exif(const std::string& path) {
  SourceExif out;
  @autoreleasepool {
    NSURL* url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:path.c_str()]];
    CGImageSourceRef src = CGImageSourceCreateWithURL((__bridge CFURLRef)url, nullptr);
    if (!src) return out;
    CFDictionaryRef props = CGImageSourceCopyPropertiesAtIndex(src, 0, nullptr);
    if (props) {
      NSDictionary* ns = (__bridge NSDictionary*)props;
      NSDictionary* tiff = ns[(id)kCGImagePropertyTIFFDictionary];
      if ([tiff isKindOfClass:[NSDictionary class]]) {
        if ([tiff[(id)kCGImagePropertyTIFFMake] isKindOfClass:[NSString class]])
          out.make = [tiff[(id)kCGImagePropertyTIFFMake] UTF8String];
        if ([tiff[(id)kCGImagePropertyTIFFModel] isKindOfClass:[NSString class]])
          out.model = [tiff[(id)kCGImagePropertyTIFFModel] UTF8String];
        if ([tiff[(id)kCGImagePropertyTIFFDateTime] isKindOfClass:[NSString class]])
          out.timestamp = [tiff[(id)kCGImagePropertyTIFFDateTime] UTF8String];
      }
      NSNumber* orient = ns[(id)kCGImagePropertyOrientation];
      if ([orient isKindOfClass:[NSNumber class]]) out.orientation = int32_t([orient intValue]);
      NSDictionary* exif = ns[(id)kCGImagePropertyExifDictionary];
      if ([exif isKindOfClass:[NSDictionary class]]) {
        if ([exif[(id)kCGImagePropertyExifLensModel] isKindOfClass:[NSString class]])
          out.lens = [exif[(id)kCGImagePropertyExifLensModel] UTF8String];
        if ([exif[(id)kCGImagePropertyExifFNumber] isKindOfClass:[NSNumber class]])
          out.aperture = [exif[(id)kCGImagePropertyExifFNumber] floatValue];
        if ([exif[(id)kCGImagePropertyExifExposureTime] isKindOfClass:[NSNumber class]])
          out.shutter = [exif[(id)kCGImagePropertyExifExposureTime] floatValue];
        NSArray* isos = exif[(id)kCGImagePropertyExifISOSpeedRatings];
        if ([isos isKindOfClass:[NSArray class]] && isos.count > 0 &&
            [isos[0] isKindOfClass:[NSNumber class]])
          out.iso = [isos[0] floatValue];
        if ([exif[(id)kCGImagePropertyExifDateTimeOriginal] isKindOfClass:[NSString class]])
          out.timestamp = [exif[(id)kCGImagePropertyExifDateTimeOriginal] UTF8String];
      }
      CFRelease(props);
    }
    CFRelease(src);
    out.ok = true;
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

// `child` is `parent` itself or lives inside it (both resolved).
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

std::string temp_xmp_path() {
  std::error_code ec;
  fs::path dir = fs::temp_directory_path(ec);
  if (ec) dir = fs::path("/tmp");
  static uint64_t counter = 0;
  std::ostringstream os;
  os << "bt-style-" << ::getpid() << "-" << ++counter << ".xmp";
  return (dir / os.str()).string();
}

}  // namespace

// ---------------------------------------------------------------------------
// Impl
// ---------------------------------------------------------------------------
struct StudioKernel::Impl {
  struct CachedSource {
    bool valid = false;
    LoadedRaw raw;
    std::string content_hash;  // SHA-256 of the source file bytes (path free)
    std::string cfa_ptr;       // zero-copy MTLBuffer address (identity proof)
    std::string source_identity;  // sensor fingerprint actually rendered
    FileStamp stamp;              // (dev, ino, size, mtime_ns) of the cached bytes
    uint64_t last_used_tick = 0;  // monotonic LRU stamp (0 == never touched)
    uint64_t hashed_bytes = 0;    // bytes streamed through CC_SHA256_Update
  };

  struct DocState {
    std::string doc_id;
    std::string raw_path;
    std::string source_hash;
    std::string cfa_ptr;
    std::string source_identity;
    std::string attached_hash;
    std::unique_ptr<MetalEngine> engine;
    std::unique_ptr<StudioStore> store;
    std::unique_ptr<EditLedger> ledger;
    RawImageInfo info;
  };

  std::string store_dir;
  std::string metallib;
  id<MTLDevice> device = nil;
  id<MTLCommandQueue> queue = nil;
  std::map<std::string, CachedSource> sources;  // keyed by normalized absolute path
  std::map<std::string, std::shared_ptr<DocState>> docs;
  // Doc whose engine produced the most recent drawable render; the live scopes
  // histogram is read back from it (the GPU writes the bins during the render).
  std::string last_rendered_doc;
  uint64_t decode_count = 0;
  // Bounded LRU cache configuration + telemetry (Stage 2b).
  uint32_t max_cached_sources = 12;  // 0 == unlimited
  uint64_t cache_mb = 0;             // 0 == no extra byte cap
  uint64_t eviction_tick = 0;        // monotonic LRU clock
  uint64_t evictions = 0;            // decoded sources released by the LRU
  std::mutex mu;

  DocState* doc(const std::string& id, RpcError& code, std::string& err);
  CachedSource* ensure_source(const std::string& path, RpcError& code, std::string& err);
  bool make_engine(DocState& d, std::string& err);
  bool attach_source(DocState& d, RpcError& code, std::string& err);
  // Bounded LRU decoded-source cache.
  uint64_t cache_bytes() const;
  void release_source(const std::string& key, bool count_eviction = true);
  void enforce_cache_limits(const std::string& active_key);
  // Opens (or attaches) a document without going through the RPC surface; used
  // by batch.apply for transient targets and by doc.open.
  std::shared_ptr<DocState> open_doc(const std::string& doc_id, const std::string& path, RpcError& code,
                                     std::string& err);
  struct CloseTelemetry {
    bool released_source = false;
    uint64_t cached_sources = 0;
    uint64_t cache_bytes = 0;
    uint64_t metal_allocated_bytes = 0;
  };
  CloseTelemetry close_doc(const std::string& doc_id);
  // Completes graph.source from the decoded sensor info. Used by every commit
  // creator and renderer, so the stored graph hash and the rendered graph hash
  // are the same value (commit graph_hash == render.graph_hash).
  void fill_source(DocState& d, GradeGraph& g) const;

  int lower_op(NSString* op_name, NSDictionary* spec, int32_t exif_orientation, GradeNode& out,
               std::string& err);
  bool graph_from_ops(NSArray* ops, const GradeGraph& base, GradeGraph& out, std::string& err);
  // Applies an ordered patch list (grade.patch / batch.apply) to `graph` in
  // place. Returns 0 on success, otherwise the RpcError cast to int.
  int apply_patches(NSArray* patches, GradeGraph& graph, std::string& err, uint32_t& out_applied);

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
  // Commits `next` on `branch` with expect_head CAS + a mandatory AI Edit Ledger
  // entry. ONE author for grade.apply / grade.patch / style.apply / batch.apply.
  bool commit_graph(DocState& d, const std::string& branch, const std::string& expect_head,
                    const GradeGraph& base, GradeGraph next, NSDictionary* p,
                    const ActorInfo& default_actor, const std::string& default_message,
                    CommitOutcome& out, RpcError& code, std::string& err);
  std::string commit_outcome_json(DocState& d, const CommitOutcome& co) const;

  bool resolve_ref(DocState& d, const std::string& ref, const std::string& branch_fallback,
                   std::string& out_commit, std::string& out_graph_hash, RpcError& code, std::string& err);
  bool parse_output_spec(NSDictionary* spec_json, OutputSpec& out, std::string& err);
  bool render_commit(DocState& d, const std::string& commit, const GradeGraph& graph,
                     const OutputSpec& spec, const std::string& out_path, const ViewOptions* view,
                     RenderResult& out, RpcError& code, std::string& err,
                     bool want_metrics = false);
  // Camera-normal baseline: the shot geometry (explicit `flip` rows only) plus a
  // neutral 0 EV exposure and the AgX tone mapper. Shared by the hold-to-compare
  // display path and `doc.inspect` on an unborn branch, so an inspect of an empty
  // branch describes exactly the pixels a display-only baseline would show.
  GradeGraph neutral_base_graph(DocState& d, const GradeGraph& head);
  std::string graph_json(DocState& d, const GradeGraph& g, const std::string& graph_hash);
  std::string doc_json(DocState& d);

  std::string error_json(RpcError code, const std::string& message, const std::string& id_json,
                         const std::vector<std::string>& hints);
  std::string describe_methods_json() const;
  std::vector<std::string> methods() const;
  RpcResponse handle_impl(NSDictionary* req);
  std::string call_method(const std::string& method, NSDictionary* params,
                          const std::string& id_json);
};

// ---------------------------------------------------------------------------
// Source cache + document plumbing
// ---------------------------------------------------------------------------
StudioKernel::Impl::CachedSource* StudioKernel::Impl::ensure_source(const std::string& path, RpcError& code,
                                                                   std::string& err) {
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
    // Cache invalidation: the file on disk is authoritative. If any identity
    // field moved (dev/ino/size/mtime) the decoded buffer is stale, so drop it
    // and re-hash + re-decode below instead of rendering yesterday's pixels.
    if (same_stamp(it->second.stamp, stamp)) {
      it->second.last_used_tick = ++eviction_tick;  // LRU touch
      return &it->second;
    }
    release_source(key, /*count_eviction=*/false);
  }

  // Stream the hash (64 KiB chunks): constant memory for a 60+ MP RAW.
  std::string content_hash;
  uint64_t hashed_bytes = 0;
  std::string herr;
  if (!sha256_file_streaming(key, content_hash, hashed_bytes, herr)) {
    code = RpcError::DecodeFailed;
    err = "cannot hash source file: " + herr;
    return nullptr;
  }

  CachedSource cs;
  std::string derr;
  if (!load_raw_zero_copy(device, key, cs.raw, derr)) {
    code = RpcError::DecodeFailed;
    err = derr;
    return nullptr;
  }
  cs.content_hash = content_hash;
  cs.cfa_ptr = hex_ptr((__bridge void*)cs.raw.raw_buffer);
  cs.source_identity = cs.content_hash.substr(0, 16);
  cs.stamp = stamp;
  cs.hashed_bytes = hashed_bytes;
  cs.valid = true;
  cs.last_used_tick = ++eviction_tick;
  ++decode_count;
  auto ins = sources.emplace(key, std::move(cs));
  CachedSource* out = &ins.first->second;
  // Bounded LRU: a decode that pushes the cache over its configured budget drops
  // the least-recently-used OTHER sources right now, so Unified-Memory pressure
  // never accumulates between requests.
  enforce_cache_limits(key);
  return out;
}

uint64_t StudioKernel::Impl::cache_bytes() const {
  uint64_t total = 0;
  for (const auto& entry : sources) total += [entry.second.raw.raw_buffer length];
  return total;
}

// Evicts one decoded source: every document still holding it has its MetalEngine
// detached first, so the zero-copy MTLBuffer and every MTLTexture derived from it
// are actually released (not just dropped from the cache map). A later
// render/open of that document transparently re-decodes via attach_source().
void StudioKernel::Impl::release_source(const std::string& key, bool count_eviction) {
  for (auto& kv : docs) {
    if (kv.second->raw_path != key) continue;
    kv.second->engine.reset();
    kv.second->attached_hash.clear();
    if (last_rendered_doc == kv.first) last_rendered_doc.clear();
  }
  sources.erase(key);
  if (count_eviction) ++evictions;
}

void StudioKernel::Impl::enforce_cache_limits(const std::string& active_key) {
  const uint64_t cap_bytes = cache_mb * 1024ull * 1024ull;
  for (;;) {
    bool over = false;
    if (max_cached_sources > 0 && sources.size() > max_cached_sources) over = true;
    // A byte budget may never evict the last resident source: at least one active
    // source always stays resident so a render can proceed.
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
    if (victim.empty()) return;  // only the active source is resident
    release_source(victim);
  }
}

bool StudioKernel::Impl::make_engine(DocState& d, std::string& err) {
  if (!d.engine) d.engine = std::make_unique<MetalEngine>();
  return d.engine->init_shared(device, queue, metallib, err);
}

bool StudioKernel::Impl::attach_source(DocState& d, RpcError& code, std::string& err) {
  code = RpcError::Ok;
  // The file on disk is authoritative. ensure_source() re-validates the cached
  // decode (dev/ino/size/mtime) and, when the source was rewritten between two
  // requests, erases the stale entry and re-inserts it. That erase invalidates
  // any iterator into `sources`, so this function must work from the pointer
  // ensure_source() returns — never from a cached iterator — or a re-decode
  // would leave `d` pointing at freed memory.
  CachedSource* cs = ensure_source(d.raw_path, code, err);
  if (!cs) return false;
  if (d.source_hash != cs->content_hash || d.cfa_ptr != cs->cfa_ptr ||
      d.source_identity != cs->source_identity) {
    d.source_hash = cs->content_hash;
    d.cfa_ptr = cs->cfa_ptr;
    d.source_identity = cs->source_identity;
    d.attached_hash.clear();  // force set_preloaded_raw() with the new buffer
  }
  if (d.attached_hash == d.source_hash && d.engine && d.engine->has_raw()) return true;
  std::string eerr;
  if (!make_engine(d, eerr)) {
    code = RpcError::RenderFailed;
    err = eerr;
    return false;
  }
  LoadedRaw copy = cs->raw;  // retains the shared zero-copy MTLBuffer
  d.engine->set_preloaded_raw(std::move(copy));
  d.attached_hash = d.source_hash;
  d.info = d.engine->raw_info();
  return true;
}

void StudioKernel::Impl::fill_source(DocState& d, GradeGraph& g) const {
  g.source.kind = d.info.is_rgb_input ? "rgb" : "raw";
  g.source.identity = d.source_identity;
  g.source.width = d.info.width;
  g.source.height = d.info.height;
  g.source.exif_orientation = d.info.exif_orientation;
  g.source.camera_make = d.info.make;
  g.source.camera_model = d.info.model;
  for (int i = 0; i < 9; ++i) g.source.cam_to_rec2020[i] = d.info.cam_to_rec2020[i];
}

// Opens (or re-attaches) a document. This is the ONE open path: doc.open, the
// transient targets of batch.apply and any internal caller share it, so cache
// limits, store init and source attach behave identically everywhere.
std::shared_ptr<StudioKernel::Impl::DocState> StudioKernel::Impl::open_doc(
    const std::string& doc_id, const std::string& path, RpcError& code, std::string& err) {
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
  d->cfa_ptr = cs->cfa_ptr;
  d->source_identity = cs->source_identity;
  if (!attach_source(*d, code, err)) return nullptr;
  return d;
}

StudioKernel::Impl::CloseTelemetry StudioKernel::Impl::close_doc(const std::string& doc_id) {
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
  // B12: report whether the decoded source was actually evicted, plus the
  // post-close cache/Metal footprint, instead of a blind "closed": true.
  if (!referenced) {
    const auto src = sources.find(path);
    if (src != sources.end()) {
      sources.erase(src);
      tel.released_source = true;
    }
  }
  tel.cached_sources = sources.size();
  tel.cache_bytes = cache_bytes();
  tel.metal_allocated_bytes = device ? uint64_t([device currentAllocatedSize]) : 0;
  return tel;
}

StudioKernel::Impl::DocState* StudioKernel::Impl::doc(const std::string& id, RpcError& code, std::string& err) {
  auto it = docs.find(id);
  if (it == docs.end()) {
    code = RpcError::DocNotFound;
    err = "no open document '" + id + "'";
    return nullptr;
  }
  code = RpcError::Ok;
  return it->second.get();
}

bool StudioKernel::Impl::resolve_ref(DocState& d, const std::string& ref_in, const std::string& branch_fallback,
                                     std::string& out_commit, std::string& out_graph_hash,
                                     RpcError& code, std::string& err) {
  code = RpcError::Ok;
  std::string ref = ref_in;
  if (ref.empty()) ref = branch_fallback;
  if (ref.empty()) {
    std::string head;
    if (!d.store->head_branch(head, err)) { code = RpcError::StoreFailure; return false; }
    ref = head;
  }
  std::string commit;
  const bool is_hex = ref.size() == 64 && ref.find_first_not_of("0123456789abcdef") == std::string::npos;
  if (ref == "HEAD" || ref == "@") {
    if (!d.store->head_commit(commit, err)) { code = RpcError::StoreFailure; return false; }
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

// ---------------------------------------------------------------------------
// Grade ops JSON -> GradeGraph.
//
// The accepted op/param surface is NOT hardcoded here: it is the engine catalog
// from core/xmp_codec.h (`engine_op_catalog()` / `find_engine_op()`), i.e. the
// exact same table that powers `blazingtable-cli --print-schema`,
// compile_edit_json() and the .xmp boundary. Adding a new IOP to the engine
// makes it immediately usable from the MCP surface — there is nothing to keep
// in sync by hand.
// ---------------------------------------------------------------------------
namespace {

const char* const kStudioNoteOp = "studio_note";

std::string catalog_op_list() {
  std::string list;
  for (const auto& m : engine_op_catalog()) {
    list += (list.empty() ? "" : ", ");
    list += m.op;
  }
  list += ", ";
  list += kStudioNoteOp;
  return list;
}

// True when the parameter can be addressed by `key` without an array-slot alias
// ("sat_red" style). Slot aliases are rejected because the graph stores the
// canonical fixed-size array, so an agent must send the array form instead.
std::string json_text_of(id obj) {
  if (obj == nil) return std::string();
  NSError* jerr = nil;
  NSData* data = [NSJSONSerialization dataWithJSONObject:obj options:0 error:&jerr];
  if (data == nil) return std::string();
  return std::string(static_cast<const char*>(data.bytes), data.length);
}

}  // namespace

int StudioKernel::Impl::lower_op(NSString* op_name, NSDictionary* spec, int32_t exif_orientation,
                                 GradeNode& out, std::string& err) {
  const std::string op = jstr(op_name);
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
    double ts = 0;
    if (jv_num(spec, "timestamp", ts)) n.instance = 0;  // notes never carry instances
    out = std::move(n);
    return 0;
  }

  const EngineOpMeta* meta = find_engine_op(op);
  if (meta == nullptr) {
    err = "UNKNOWN_METHOD: unknown operation '" + op + "' (accepted: " + catalog_op_list() + ")";
    return static_cast<int>(RpcError::UnknownMethod);
  }

  NSDictionary* params = jv_dict(spec, "params");
  if (!params) params = spec;  // top-level parameters stay accepted for compatibility

  // Reject unknown parameters before touching the graph. Every accepted key
  // comes from the engine catalog (canonical keys plus their published aliases).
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

  // The catalog publishes every alias as its own entry (`ev`, alias_of
  // "exposure"). Only the canonical entry may be stored: resolving the alias
  // entry's fallback would write the same value twice (`exposure` AND `ev`),
  // which breaks exact param equality and doubles the canonical wire bytes.
  std::vector<std::pair<std::string, std::string>> canonical_aliases;  // canonical -> alias
  for (const auto& pm : meta->params) {
    if (pm.alias_of.empty() || pm.alias_of.find('[') != std::string::npos) continue;
    const bool has_canonical =
        std::any_of(meta->params.begin(), meta->params.end(), [&](const EngineParamMeta& c) {
          return c.key == pm.alias_of && c.alias_of.empty();
        });
    // A lone entry that merely declares alias_of is the only key for that value:
    // keep it (the `sat_hue_red` -> `sat[0]` slot aliases are handled this way).
    if (!has_canonical) continue;
    canonical_aliases.emplace_back(pm.alias_of, pm.key);
  }
  auto is_alias_entry = [&](const std::string& key) {
    return std::any_of(canonical_aliases.begin(), canonical_aliases.end(),
                       [&](const std::pair<std::string, std::string>& ca) { return ca.second == key; });
  };

  // Store parameters in catalog order, under their canonical key, so the graph
  // (and therefore its content hash) is identical no matter which alias an
  // agent used.
  for (const auto& pm : meta->params) {
    if (is_alias_entry(pm.key)) continue;
    id v = jv(params, pm.key.c_str());
    if (v == nil) {
      for (const auto& ca : canonical_aliases) {
        if (ca.first != pm.key) continue;
        v = jv(params, ca.second.c_str());
        if (v != nil) break;
      }
    }
    if (v == nil) continue;
    const std::string where = op + "." + pm.key;
    if (pm.type == "string") {
      if (![v isKindOfClass:[NSString class]]) {
        err = "INVALID_PARAM: " + where + " must be a string";
        return static_cast<int>(RpcError::InvalidParam);
      }
      out.params.push_back(GradeParamValue::string_of(pm.key, jstr((NSString*)v)));
      continue;
    }
    if (pm.type == "boolean") {
      if (![v isKindOfClass:[NSNumber class]]) {
        err = "INVALID_PARAM: " + where + " must be a boolean";
        return static_cast<int>(RpcError::InvalidParam);
      }
      out.params.push_back(GradeParamValue::boolean_of(pm.key, [(NSNumber*)v boolValue]));
      continue;
    }
    if (pm.type == "points") {
      if (![v isKindOfClass:[NSArray class]]) {
        err = "INVALID_PARAM: " + where + " must be an array of {x, y, label} objects";
        return static_cast<int>(RpcError::InvalidParam);
      }
      std::vector<float> flat;  // flattened x, y, label triples
      for (id e in (NSArray*)v) {
        if ([e isKindOfClass:[NSDictionary class]]) {
          NSDictionary* d = (NSDictionary*)e;
          double x = 0.5, y = 0.5, label = 1;
          if (!jv_num(d, "x", x) || !jv_num(d, "y", y)) {
            err = "INVALID_PARAM: " + where + " entries need numeric x and y";
            return static_cast<int>(RpcError::InvalidParam);
          }
          jv_num(d, "label", label);
          flat.push_back((float)x);
          flat.push_back((float)y);
          flat.push_back((float)label);
          continue;
        }
        if ([e isKindOfClass:[NSArray class]] && [(NSArray*)e count] >= 2) {
          NSArray* a = (NSArray*)e;
          flat.push_back((float)[(NSNumber*)a[0] doubleValue]);
          flat.push_back((float)[(NSNumber*)a[1] doubleValue]);
          flat.push_back(a.count >= 3 ? (float)[(NSNumber*)a[2] doubleValue] : 1.0f);
          continue;
        }
        err = "INVALID_PARAM: " + where + " entries need numeric x and y";
        return static_cast<int>(RpcError::InvalidParam);
      }
      out.params.push_back(GradeParamValue::f32(pm.key, std::move(flat)));
      continue;
    }
    const bool wants_int = (pm.type == "integer");
    if (pm.count > 1) {
      if (![v isKindOfClass:[NSArray class]] || (int32_t)[(NSArray*)v count] != pm.count) {
        err = "INVALID_PARAM: " + where + " must be an array of exactly " + std::to_string(pm.count) + " numbers";
        return static_cast<int>(RpcError::InvalidParam);
      }
      std::vector<float> fvals;
      std::vector<int32_t> ivals;
      for (id e in (NSArray*)v) {
        if (![e isKindOfClass:[NSNumber class]]) {
          err = "INVALID_PARAM: " + where + " must contain only numbers";
          return static_cast<int>(RpcError::InvalidParam);
        }
        if (wants_int) ivals.push_back((int32_t)[(NSNumber*)e intValue]);
        else fvals.push_back((float)[(NSNumber*)e doubleValue]);
      }
      if (wants_int) out.params.push_back(GradeParamValue::i32(pm.key, std::move(ivals)));
      else out.params.push_back(GradeParamValue::f32(pm.key, std::move(fvals)));
      continue;
    }
    if (![v isKindOfClass:[NSNumber class]]) {
      err = "INVALID_PARAM: " + where + (wants_int ? " must be an integer" : " must be a number");
      return static_cast<int>(RpcError::InvalidParam);
    }
    if (wants_int) out.params.push_back(GradeParamValue::i32(pm.key, (int32_t)[(NSNumber*)v intValue]));
    else out.params.push_back(GradeParamValue::f32(pm.key, (float)[(NSNumber*)v doubleValue]));
  }

  // Mask contract (drawn shapes / parametric / raster / AI), parsed by the same
  // codec routine the CLI uses, so mask semantics cannot drift.
  id mask_obj = jv(spec, "mask");
  if (mask_obj != nil) {
    if (![mask_obj isKindOfClass:[NSDictionary class]]) {
      err = "INVALID_PARAM: " + op + ".mask must be an object";
      return static_cast<int>(RpcError::InvalidParam);
    }
    if (!meta->mask) {
      err = "INVALID_PARAM: operation '" + op + "' does not accept a mask";
      return static_cast<int>(RpcError::InvalidParam);
    }
    const std::string mask_json = json_text_of(mask_obj);
    if (mask_json.empty()) {
      err = "INVALID_PARAM: " + op + ".mask must be a JSON object";
      return static_cast<int>(RpcError::InvalidParam);
    }
    GradeMask gm;
    std::string merr;
    if (!mask_from_json_object(mask_json, exif_orientation, gm, merr)) {
      err = "INVALID_PARAM: " + op + ".mask: " + merr;
      return static_cast<int>(RpcError::InvalidParam);
    }
    if (gm.enabled || !gm.shapes.empty() || gm.parametric.enabled || gm.raster.enabled || gm.ai.enabled) {
      out.mask = gm;
    }
  }
  return 0;
}

// `ops` is the COMPLETE declarative op list for the resulting graph (pipeline
// order preserved); the source block is inherited from `base`. This keeps
// grade.apply deterministic and lets doc.diff report exact op-level changes.
bool StudioKernel::Impl::graph_from_ops(NSArray* ops, const GradeGraph& base, GradeGraph& out,
                                        std::string& err) {
  err.clear();
  out = GradeGraph();
  out.source = base.source;
  if (!ops) {
    out = normalize_graph(std::move(out));
    return true;
  }
  std::vector<GradeNode> nodes;
  for (id item in ops) {
    if (![item isKindOfClass:[NSDictionary class]]) {
      err = "INVALID_PARAM: every element of 'ops' must be an object";
      return false;
    }
    NSDictionary* spec = (NSDictionary*)item;
    id name = jv(spec, "op");
    if (![name isKindOfClass:[NSString class]]) {
      err = "INVALID_PARAM: every op needs a string 'op' name";
      return false;
    }
    GradeNode n;
    const int rc = lower_op((NSString*)name, spec, out.source.exif_orientation, n, err);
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

// ---------------------------------------------------------------------------
// ONE commit author (grade.apply / grade.patch / style.apply / batch.apply)
// ---------------------------------------------------------------------------
// Fills the source block, normalizes, validates, publishes the graph object,
// then lands exactly one commit with a `expect_head` compare-and-swap and one
// hash-chained AI Edit Ledger entry. Every grade-writing verb goes through this
// function so provenance can never be forgotten on a new code path.
bool StudioKernel::Impl::commit_graph(DocState& d, const std::string& branch,
                                      const std::string& expect_head, const GradeGraph& base,
                                      GradeGraph next, NSDictionary* p,
                                      const ActorInfo& default_actor,
                                      const std::string& default_message, CommitOutcome& out,
                                      RpcError& code, std::string& err) {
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

  ActorInfo actor = default_actor;
  NSDictionary* aj = jv_dict(p, "actor");
  if (aj) {
    std::string s;
    if (jv_str(aj, "kind", s)) actor.kind = s;
    if (jv_str(aj, "id", s)) actor.id = s;
    if (jv_str(aj, "model", s)) actor.model = s;
  } else if (jv(p, "actor")) {
    code = RpcError::InvalidParam;
    err = "INVALID_PARAM: actor must be an object {kind,id,model}";
    return false;
  }
  if (actor.kind != "human" && actor.kind != "agent" && actor.kind != "system") {
    code = RpcError::InvalidParam;
    err = "INVALID_PARAM: actor.kind must be human|agent|system";
    return false;
  }
  if (actor.kind == "agent" && actor.model.empty()) {
    code = RpcError::InvalidParam;
    err = "INVALID_PARAM: actor.model is required when actor.kind is 'agent'";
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
  // An empty expect_head means "the head I just read" — an in-process CAS, so a
  // concurrent writer still loses cleanly instead of clobbering a branch.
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
    // The commit already landed; surface the audit failure loudly (never drop it).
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

std::string StudioKernel::Impl::commit_outcome_json(DocState& d, const CommitOutcome& co) const {
  std::ostringstream os;
  os << "{\"doc\":" << q(d.doc_id) << ",\"branch\":" << q(co.branch)
     << ",\"commit\":" << q(co.commit)
     << ",\"graph_hash\":" << q(co.graph_hash)
     << ",\"prev_commit\":" << q(co.prev_commit)
     << ",\"actor\":{\"kind\":" << q(co.actor.kind) << ",\"id\":" << q(co.actor.id)
     << ",\"model\":" << q(co.actor.model) << "}"
     << ",\"changed_ops\":[";
  for (size_t i = 0; i < co.changed.size(); ++i) {
    if (i) os << ",";
    os << q(co.changed[i]);
  }
  os << "],\"ledger_seq\":" << co.ledger_seq
     << ",\"ledger_entry_hash\":" << q(co.ledger_entry_hash)
     << ",\"op_count\":" << co.op_count << "}";
  return os.str();
}

// A `grade.patch` entry is an ENVELOPE around an op spec:
//   {"action":"set","op":"diffuse","instance":1,"mask":{...}}
// lower_op() validates every key it is handed against the engine catalog, so
// handing it the raw envelope would raise `UNKNOWN_FIELD: diffuse has no
// parameter 'action'`. Strip the envelope keys (they are patch-routing, not op
// parameters) and keep everything else as implicit params, so a mask-only `set`
// needs no `params` object at all while genuine typos still fail loudly.
static NSDictionary* normalize_op_spec(NSDictionary* spec) {
  // Patch-routing keys that are NOT op parameters and must never reach lower_op.
  static NSSet* routing = [NSSet setWithObjects:@"action", @"ops", nil];
  NSMutableDictionary* out = [NSMutableDictionary dictionaryWithCapacity:spec.count];
  NSDictionary* explicit_params = jv_dict(spec, "params");
  for (id k in spec) {
    if (![k isKindOfClass:[NSString class]]) continue;
    NSString* key = (NSString*)k;
    if ([routing containsObject:key]) continue;  // strip, do not copy
    if ([key isEqualToString:@"params"]) {
      if (explicit_params) out[key] = explicit_params;
      continue;
    }
    // Not a routing key: an op parameter. An explicit `params` object wins over
    // a flattened top-level parameter (the flattening only exists for back-compat).
    if (!explicit_params) out[key] = spec[key];
  }
  return out;
}

// ---------------------------------------------------------------------------
// Ordered patch list (grade.patch / batch.apply)
// ---------------------------------------------------------------------------
// Each patch is one of
//   {"action":"set",         "ops":[{op,...},...]}   replace the whole op list
//   {"action":"add_instance","op":..., "params":{...}, "multi_name":..., "enabled":...}
//   {"action":"remove",      "op":..., "instance"?}
//   {"action":"enable"|"disable", "op":..., "instance"?}
// Patches apply in array order, so an agent can express "add diffuse, disable
// exposure, drop denoiseprofile" in one CAS commit.
int StudioKernel::Impl::apply_patches(NSArray* patches, GradeGraph& graph, std::string& err,
                                      uint32_t& out_applied) {
  out_applied = 0;
  if (!patches) return 0;
  for (id item in patches) {
    if (![item isKindOfClass:[NSDictionary class]]) {
      err = "INVALID_PARAM: every element of 'patches' must be an object";
      return static_cast<int>(RpcError::InvalidParam);
    }
    NSDictionary* pj = (NSDictionary*)item;
    std::string action;
    if (!jv_str(pj, "action", action) || action.empty()) {
      err = "INVALID_PARAM: every patch needs an 'action' "
            "(set|add_instance|remove|enable|disable)";
      return static_cast<int>(RpcError::InvalidParam);
    }
    if (action == "set") {
      NSArray* ops = jv_array(pj, "ops");
      if (ops) {
        GradeGraph replaced;
        if (!graph_from_ops(ops, graph, replaced, err)) {
          return static_cast<int>(err.rfind("UNKNOWN_FIELD", 0) == 0 ? RpcError::UnknownField
                                                                    : (err.rfind("UNKNOWN_METHOD", 0) == 0
                                                                           ? RpcError::UnknownMethod
                                                                           : RpcError::InvalidParam));
        }
        graph = std::move(replaced);
        ++out_applied;
        continue;
      }
      // Incremental upsert/merge on a single op#instance: {"action":"set","op":"...","params":{...}}
      std::string set_op;
      if (!jv_str(pj, "op", set_op) || set_op.empty()) {
        err = "INVALID_PARAM: patch action 'set' needs either an 'ops' array or an 'op' name";
        return static_cast<int>(RpcError::InvalidParam);
      }
      double set_inst = 0;
      const bool set_has_inst = jv_num(pj, "instance", set_inst);
      const int32_t set_want_inst = set_has_inst ? static_cast<int32_t>(set_inst) : 0;
      GradeNode incoming;
      // Mask-only / enabled-only `set` (no `params`) is a first-class patch shape:
      // the envelope is normalized away so the op keeps its existing parameters
      // and only the touched field changes.
      NSDictionary* shim = normalize_op_spec(pj);
      const int rc = lower_op([NSString stringWithUTF8String:set_op.c_str()], shim,
                              graph.source.exif_orientation, incoming, err);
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
          if ([pj objectForKey:@"enabled"]) existing.enabled = incoming.enabled;
          if ([pj objectForKey:@"multi_name"]) existing.multi_name = incoming.multi_name;
          if ([pj objectForKey:@"mask"]) existing.mask = incoming.mask;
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
      // lower_op reads the op name from the same dict shape the RPC surface uses.
      NSDictionary* shim = normalize_op_spec(pj);
      const int rc = lower_op([NSString stringWithUTF8String:op.c_str()], shim,
                               graph.source.exif_orientation, n, err);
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

// ---------------------------------------------------------------------------
// OutputSpec (render target) — NEVER part of a grade or commit hash
// ---------------------------------------------------------------------------
bool StudioKernel::Impl::parse_output_spec(NSDictionary* j, OutputSpec& out, std::string& err) {
  out = OutputSpec();
  if (!j) return true;
  std::string s;
  if (jv_str(j, "color_space", s)) {
    OutputColorSpace cs = OutputColorSpace::SRGB;
    bool p3 = false;
    if (!parse_color_space(s, cs, p3)) {
      err = "INVALID_PARAM: unknown output.color_space '" + s + "'";
      return false;
    }
    out.color_space = s;  // validated above; canonical, hash-encoded as-is
    (void)p3;
  }
  double n = 0;
  if (jv_num(j, "bit_depth", n)) out.bit_depth = (int32_t)n;
  if (out.bit_depth != 8 && out.bit_depth != 16) {
    err = "INVALID_PARAM: output.bit_depth must be 8 or 16";
    return false;
  }
  if (jv_num(j, "width", n)) out.width = (uint32_t)std::max(0.0, n);
  if (jv_num(j, "height", n)) out.height = (uint32_t)std::max(0.0, n);
  NSArray* roi = jv_array(j, "roi");
  if (roi) {
    if (roi.count != 4) {
      err = "INVALID_PARAM: output.roi must be [x0,y0,x1,y1]";
      return false;
    }
    for (NSUInteger i = 0; i < 4; ++i) out.roi[i] = (float)[(NSNumber*)roi[i] doubleValue];
    out.has_roi = true;
  }
  if (jv_str(j, "format", s)) {
    if (!parse_format(s, out.format)) {
      err = "INVALID_PARAM: unknown output.format '" + s + "'";
      return false;
    }
  }
  if (jv_num(j, "quality", n)) out.quality = (int32_t)std::clamp(n, 1.0, 100.0);
  jv_str(j, "icc_path", out.icc_path);
  return true;
}

namespace {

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

}  // namespace

// ---------------------------------------------------------------------------
// Render one commit through the shared engine (stateless per render)
// ---------------------------------------------------------------------------
GradeGraph StudioKernel::Impl::neutral_base_graph(DocState& d, const GradeGraph& head) {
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

bool StudioKernel::Impl::render_commit(DocState& d, const std::string& commit, const GradeGraph& graph,
                                       const OutputSpec& spec, const std::string& out_path,
                                       const ViewOptions* view, RenderResult& out, RpcError& code,
                                       std::string& err, bool want_metrics) {
  code = RpcError::Ok;
  out = RenderResult();
  out.doc_id = d.doc_id;
  out.commit = commit;
  out.width = spec.width;
  out.height = spec.height;

  if (!attach_source(d, code, err)) return false;

  // The commit graph is authoritative for the grade; the source block is
  // completed here from the decoded sensor info so a render is byte-for-byte
  // reproducible from (graph, source content hash, OutputSpec) alone.
  GradeGraph graded = graph;
  fill_source(d, graded);

  std::string ghash;
  if (!graph_hash(graded, ghash, err)) {
    code = RpcError::RenderFailed;
    return false;
  }
  out.graph_hash = ghash;
  out.source_hash = d.source_hash;
  out.source_identity = d.source_identity;
  out.decode_count = decode_count;
  out.cfa_ptr = d.cfa_ptr;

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
  // ViewOptions are DISPLAY-ONLY by construction: an exported/rendered file must
  // be a pure function of (grade graph, source, OutputSpec). EDR, zebras and
  // soft-proof are applied exclusively to the live drawable path in
  // render_to_texture(); accepting them here keeps the RPC surface uniform but
  // they cannot influence pixels, hashes or the encoded file.
  out.view_display_only = (view != nullptr);

  std::string path = out_path;
  OutputFormat declared = spec.format;
  if (path.empty()) {
    std::error_code ec;
    const std::string dir = store_dir + "/renders";
    fs::create_directories(dir, ec);
    path = dir + "/" + out.render_key.substr(0, 32) + "." + default_ext(declared);
  }
  // The on-disk extension is authoritative: it must match what exists on disk.
  const bt::ExportFormat efmt = bt::detect_export_format(path, spec.bit_depth);
  switch (efmt) {
    case bt::ExportFormat::PNG8:
    case bt::ExportFormat::PNG16: declared = OutputFormat::Png; break;
    case bt::ExportFormat::TIFF8:
    case bt::ExportFormat::TIFF16: declared = OutputFormat::Tiff; break;
    case bt::ExportFormat::JPEG_HW: declared = OutputFormat::Jpeg; break;
    case bt::ExportFormat::HEIF_HW: declared = OutputFormat::Heic; break;
  }
  const bool write_file = (spec.format != OutputFormat::None);

  const double t0 = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
  const bool pack16 = (efmt == bt::ExportFormat::PNG16 || efmt == bt::ExportFormat::TIFF16);
  bt::PipeStats stats{};
  if (!d.engine->process(state, spec.width, spec.height, pack16, stats, err)) {
    code = RpcError::RenderFailed;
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

  // ------------------------------------------------------------------------
  // output.roi (B5): a requested ROI is honoured, never silently ignored.
  // Values <= 1.0 are normalized; larger values are pixel coordinates in the
  // rendered output. The crop is applied to the pre-encode buffer, so the
  // exported file, width/height and pixels_sha256 all describe the ROI.
  // ------------------------------------------------------------------------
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
    // Source EXIF + the target ICC profile are embedded through the same Media
    // Engine exporter `blazingtable-cli` uses. Orientation is 1 because the
    // pipeline bakes the EXIF rotation into the pixels before export.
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
    if (!bt::export_image_media_engine(path, efmt, out_pixels, cw, ch, spec_cs, quality, exp_ms, err,
                                       spec.icc_path, 0, &meta, &out.icc_embedded)) {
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
  (void)declared;

  const double t1 = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
  out.timing_ms = t1 - t0;
  out.gpu_ms = stats.gpu_ms;
  out.dispatches = stats.dispatch_count;
  out.fused_ops = stats.fused_ops_count;
  out.nan_count = stats.nan_count;
  out.inf_count = stats.inf_count;
  out.ok = true;
  return true;
}

std::string StudioKernel::Impl::graph_json(DocState& d, const GradeGraph& g, const std::string& ghash) {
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

std::string StudioKernel::Impl::doc_json(DocState& d) {
  std::string head_branch, head_commit;
  std::string ignored;
  d.store->head_branch(head_branch, ignored);
  d.store->head_commit(head_commit, ignored);
  std::vector<std::string> branches;
  d.store->list_branches(branches, ignored);
  std::ostringstream os;
  os << "{\"doc\":" << q(d.doc_id) << ",\"source_hash\":" << q(d.source_hash)
     << ",\"source_identity\":" << q(d.source_identity)
     << ",\"cfa_ptr\":" << q(d.cfa_ptr)
     << ",\"decode_count\":" << decode_count
     << ",\"width\":" << d.info.width << ",\"height\":" << d.info.height
     << ",\"is_rgb_input\":" << (d.info.is_rgb_input ? "true" : "false")
     << ",\"head_branch\":" << q(head_branch)
     << ",\"head_commit\":" << q(head_commit)
     << ",\"branches\":[";
  for (size_t i = 0; i < branches.size(); ++i) {
    if (i) os << ",";
    os << q(branches[i]);
  }
  os << "]}";
  return os.str();
}

std::string StudioKernel::Impl::error_json(RpcError code, const std::string& message,
                                           const std::string& id_json,
                                           const std::vector<std::string>& hints) {
  std::ostringstream os;
  os << "{\"jsonrpc\":\"2.0\",\"id\":" << (id_json.empty() ? "null" : id_json)
     << ",\"error\":{\"code\":" << rpc_error_json_code(code) << ",\"message\":" << q(message)
     << ",\"data\":{\"type\":" << q(rpc_error_name(code)) << ",\"hints\":[";
  for (size_t i = 0; i < hints.size(); ++i) {
    if (i) os << ",";
    os << q(hints[i]);
  }
  if (hints.empty()) os << q(rpc_error_hint(code));
  os << "]}}}";
  return os.str();
}

// ---------------------------------------------------------------------------
// Method surface (single authority for dispatcher + studio.describe + MCP)
// ---------------------------------------------------------------------------
namespace {

std::vector<const char*> method_fields(const std::string& m) {
  if (m == "studio.describe" || m == "studio.status") return {"doc"};
  if (m == "doc.open") return {"doc", "path", "branch"};
  if (m == "doc.close") return {"doc"};
  if (m == "doc.get") return {"doc", "branch", "commit"};
  if (m == "doc.log") return {"doc", "branch", "limit"};
  if (m == "doc.diff") return {"doc", "from", "to"};
  if (m == "doc.inspect") return {"doc", "branch", "commit", "output"};
  if (m == "branch.create") return {"doc", "name", "from"};
  if (m == "branch.list") return {"doc"};
  if (m == "branch.checkout") return {"doc", "name"};
  if (m == "branch.delete") return {"doc", "name"};
  if (m == "grade.apply")
    return {"doc", "branch", "expect_head", "ops", "actor", "message", "timestamp", "prompt", "request_id"};
  if (m == "grade.patch")
    return {"doc", "branch", "expect_head", "patches", "actor", "message", "timestamp", "prompt",
            "request_id"};
  if (m == "style.apply")
    return {"doc", "branch", "expect_head", "style", "style_path", "overwrite", "actor", "message",
            "timestamp", "prompt", "request_id"};
  if (m == "batch.apply")
    return {"path", "paths", "out_dir", "style", "style_path", "ops", "output", "actor", "message",
            "timestamp", "prompt", "request_id"};
  if (m == "shoot.cull") return {"path", "limit"};
  if (m == "grade.validate") return {"doc", "branch", "commit", "ops"};
  if (m == "grade.undo" || m == "grade.redo") return {"doc", "branch"};
  if (m == "render")
    return {"doc", "branch", "commit", "output", "out_path", "view", "cache_only", "include_metrics"};
  if (m == "render.compare") return {"doc", "a", "b", "output"};
  if (m == "ledger.list") return {"doc", "limit"};
  if (m == "ledger.verify") return {"doc"};
  if (m == "xmp.import") return {"doc", "path", "branch", "actor", "message", "timestamp"};
  if (m == "xmp.export") return {"doc", "branch", "commit", "path", "allow_lossy", "dt_target"};
  if (m == "studio.tools") return {};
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
  if (f == "out_dir") return "string (output directory, never a source RAW dir)";
  if (f == "style" || f == "style_path") return "string (darktable style name or .dtstyle path)";
  if (f == "overwrite") return "boolean";
  if (f == "view") return "object {edr, zebras, soft_proof, soft_proof_profile, zoom}";
  if (f == "expect_head") return "string (head commit hash or \"*\")";
  if (f == "limit") return "integer";
  if (f == "allow_lossy") return "boolean";
  if (f == "cache_only") return "boolean";
  if (f == "include_metrics") return "boolean";
  if (f == "a" || f == "b") return "string (branch, HEAD, or commit hash)";
  (void)method;
  return "string";
}

}  // namespace

std::vector<std::string> StudioKernel::Impl::methods() const {
  return {"studio.describe", "studio.status",  "doc.open",       "doc.close",      "doc.get",
          "doc.log",        "doc.diff",       "doc.inspect",    "branch.create",  "branch.list",
          "branch.checkout", "branch.delete",  "grade.apply",    "grade.patch",    "grade.validate",
          "grade.undo",     "grade.redo",     "style.apply",    "batch.apply",    "shoot.cull",
          "render",         "render.compare", "ledger.list",    "ledger.verify",  "xmp.import",
          "xmp.export"};
}

std::string StudioKernel::Impl::describe_methods_json() const {
  std::ostringstream os;
  os << "[";
  const auto ms = methods();
  for (size_t i = 0; i < ms.size(); ++i) {
    if (i) os << ",";
    os << "{\"method\":" << q(ms[i]) << ",\"fields\":{";
    const auto fs = method_fields(ms[i]);
    for (size_t k = 0; k < fs.size(); ++k) {
      if (k) os << ",";
      os << q(fs[k]) << ":" << q(arg_type_name(ms[i], fs[k]));
    }
    os << "}}";
  }
  os << "]";
  return os.str();
}

// ---------------------------------------------------------------------------
// Dispatch (JSON-RPC 2.0 single request, batch handled by the caller)
// ---------------------------------------------------------------------------
RpcResponse StudioKernel::Impl::handle_impl(NSDictionary* req) {
  RpcResponse r;
  if (!req) {
    r.ok = false;
    r.error = RpcError::InvalidParam;
    r.error_message = "INVALID_PARAM: request body must be a JSON object";
    return r;
  }
  id idv = jv(req, "id");
  if (idv) {
    if ([idv isKindOfClass:[NSString class]]) r.id_json = q(jstr(idv));
    else if ([idv isKindOfClass:[NSNumber class]]) {
      std::ostringstream os;
      os << [(NSNumber*)idv doubleValue];
      r.id_json = os.str();
    } else {
      r.id_json = "null";
    }
  } else {
    r.is_notification = true;
  }
  std::string method;
  if (!jv_str(req, "method", method) || method.empty()) {
    r.ok = false;
    r.error = RpcError::InvalidParam;
    r.error_message = "INVALID_PARAM: request must carry a string 'method'";
    return r;
  }
  const std::string resp = call_method(method, jv_dict(req, "params"), r.id_json);
  r.result_json = resp;
  // `ok` is a top-level JSON-RPC property, not a substring: a successful result
  // may legally carry the word "error" (ledger.verify answers
  // {"verified":false,...,"error":"..."}), so parse the envelope instead of
  // scanning the payload text.
  NSError* perr = nil;
  id envelope = [NSJSONSerialization JSONObjectWithData:
                                        [NSData dataWithBytes:resp.data() length:resp.size()]
                                                    options:0
                                                      error:&perr];
  if ([envelope isKindOfClass:[NSDictionary class]]) {
    id errv = ((NSDictionary*)envelope)[@"error"];
    r.ok = (errv == nil);
    if (!r.ok) {
      r.error = RpcError::Internal;
      if ([errv isKindOfClass:[NSDictionary class]]) {
        NSDictionary* e = (NSDictionary*)errv;
        NSString* msg = [e[@"message"] isKindOfClass:[NSString class]] ? (NSString*)e[@"message"] : nil;
        r.error_message = msg ? [msg UTF8String] : resp;
        NSDictionary* data = [e[@"data"] isKindOfClass:[NSDictionary class]] ? (NSDictionary*)e[@"data"] : nil;
        NSString* type = data && [data[@"type"] isKindOfClass:[NSString class]]
                             ? (NSString*)data[@"type"]
                             : nil;
        if (type) {
          const std::string tn = [type UTF8String];
          for (int i = 0; i <= static_cast<int>(RpcError::Internal); ++i) {
            const RpcError ce = static_cast<RpcError>(i);
            if (tn == rpc_error_name(ce)) { r.error = ce; break; }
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

std::string StudioKernel::Impl::call_method(const std::string& method, NSDictionary* p,
                                            const std::string& id_json) {
  const std::string id = id_json.empty() ? "null" : id_json;
  auto fail = [&](RpcError code, const std::string& msg, std::vector<std::string> hints = {}) {
    return error_json(code, msg, id, hints);
  };
  auto ok_json = [&](const std::string& payload) {
    return std::string("{\"jsonrpc\":\"2.0\",\"id\":") + id + ",\"result\":" + payload + "}";
  };

  bool known = false;
  for (const auto& m : methods()) {
    if (m == method) { known = true; break; }
  }
  if (!known) {
    return fail(RpcError::UnknownMethod, "UNKNOWN_METHOD: '" + method + "' is not a Studio Kernel method",
                {"call studio.describe to list every supported method"});
  }
  if (p) {
    for (NSString* key_obj in p) {
      const std::string ks = jstr(key_obj);
      if (!kernel_field_known(method, ks)) {
        return fail(RpcError::UnknownField,
                    "UNKNOWN_FIELD: " + method + " has no field '" + ks + "'",
                    {"accepted fields: " + join_list(method_fields(method))});
      }
    }
  }

  std::string doc_id = "default";
  if (jv(p, "doc") != nil && !jv_str(p, "doc", doc_id)) {
    return fail(RpcError::InvalidParam, "INVALID_PARAM: 'doc' must be a string");
  }
  // Security boundary: the document id becomes a path component under the store
  // root. Reject anything that is not a plain [A-Za-z0-9._:-] token, so no RPC
  // or MCP caller can ever reach /tmp, .., or a sibling of the store.
  if (!valid_doc_id(doc_id)) {
    return fail(RpcError::InvalidParam,
                "INVALID_PARAM: illegal document id '" + doc_id + "' (expected " + doc_id_rule_text() +
                    ")",
                {"document ids are single store-relative tokens, never paths"});
  }

  if (method == "studio.describe") {
    std::ostringstream os;
    os << "{\"kernel\":\"blazingtable-studio\",\"version\":" << q(kKernelVersion)
       << ",\"store\":" << q(store_dir) << ",\"metallib\":" << q(metallib)
       << ",\"gpu\":" << q(device ? [[device name] UTF8String] : "none")
       << ",\"methods\":" << describe_methods_json()
       << ",\"tools\":" << studio_tools_json() << "}";
    return ok_json(os.str());
  }

  if (method == "studio.status") {
    std::ostringstream os;
    const uint64_t cache_bytes = this->cache_bytes();
    os << "{\"version\":" << q(kKernelVersion)
       << ",\"initialized\":true"
       << ",\"store\":" << q(store_dir)
       << ",\"metallib\":" << q(metallib)
       << ",\"gpu\":" << q(device ? [[device name] UTF8String] : "none")
       << ",\"decode_count\":" << decode_count
       << ",\"cached_sources\":" << sources.size()
       << ",\"cache_bytes\":" << cache_bytes
       << ",\"max_cached_sources\":" << max_cached_sources
       << ",\"cache_mb\":" << cache_mb
       << ",\"cache_evictions\":" << evictions
       << ",\"metal_allocated_bytes\":" << (device ? [device currentAllocatedSize] : 0)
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

  // ---- doc.open ----------------------------------------------------------
  if (method == "doc.open") {
    std::string path;
    if (!jv_str(p, "path", path) || path.empty()) {
      return fail(RpcError::InvalidParam, "INVALID_PARAM: doc.open needs a 'path' string",
                  {"pass the RAW/RGB file to attach to the document"});
    }
    RpcError code = RpcError::Ok;
    std::string err;
    std::shared_ptr<DocState> d = open_doc(doc_id, path, code, err);
    if (!d) return fail(code, err);
    return ok_json(doc_json(*d));
  }

  if (method == "doc.close") {
    if (docs.find(doc_id) == docs.end()) return fail(RpcError::DocNotFound, "DOC_NOT_FOUND: " + doc_id);
    const CloseTelemetry tel = close_doc(doc_id);
    std::ostringstream os;
    os << "{\"doc\":" << q(doc_id) << ",\"closed\":true"
       << ",\"released_source\":" << (tel.released_source ? "true" : "false")
       << ",\"cached_sources\":" << tel.cached_sources
       << ",\"cache_bytes\":" << tel.cache_bytes
       << ",\"metal_allocated_bytes\":" << tel.metal_allocated_bytes << "}";
    return ok_json(os.str());
  }

  // ---- doc.get -----------------------------------------------------------
  if (method == "doc.get") {
    RpcError code = RpcError::Ok;
    std::string err;
    DocState* d = doc(doc_id, code, err);
    if (!d) return fail(code, err);
    std::string ref;
    if (!jv_str(p, "commit", ref)) jv_str(p, "branch", ref);
    std::string commit, ghash;
    if (!resolve_ref(*d, ref, std::string(), commit, ghash, code, err)) return fail(code, err);
    GradeGraph g;
    if (!d->store->graph_of_commit(commit, g, ghash, err)) return fail(RpcError::CommitNotFound, err);
    GradeCommit meta;
    if (!d->store->get_commit(commit, meta, err)) return fail(RpcError::CommitNotFound, err);
    std::ostringstream os;
    os << "{\"doc\":" << q(d->doc_id) << ",\"commit\":" << q(commit)
       << ",\"graph\":" << graph_json(*d, g, ghash)
       << ",\"actor\":{\"kind\":" << q(meta.actor.kind) << ",\"id\":" << q(meta.actor.id)
       << ",\"model\":" << q(meta.actor.model) << "}"
       << ",\"message\":" << q(meta.message)
       << ",\"timestamp\":" << q(meta.timestamp_utc)
       << ",\"parents\":[";
    for (size_t i = 0; i < meta.parents.size(); ++i) {
      if (i) os << ",";
      os << q(meta.parents[i]);
    }
    os << "],\"source_hash\":" << q(d->source_hash)
       << ",\"cfa_ptr\":" << q(d->cfa_ptr)
       << ",\"decode_count\":" << decode_count << "}";
    return ok_json(os.str());
  }

  // ---- doc.log -----------------------------------------------------------
  if (method == "doc.log") {
    RpcError code = RpcError::Ok;
    std::string err;
    DocState* d = doc(doc_id, code, err);
    if (!d) return fail(code, err);
    std::string branch;
    if (!jv_str(p, "branch", branch) || branch.empty()) {
      if (!d->store->head_branch(branch, err)) return fail(RpcError::StoreFailure, err);
    }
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

  // ---- doc.diff ----------------------------------------------------------
  if (method == "doc.diff") {
    RpcError code = RpcError::Ok;
    std::string err;
    DocState* d = doc(doc_id, code, err);
    if (!d) return fail(code, err);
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
    if (!resolve_ref(*d, from, std::string(), ca, gha, code, err)) return fail(code, err);
    if (!resolve_ref(*d, to, std::string(), cb, ghb, code, err)) return fail(code, err);
    GradeGraph ga, gb;
    if (!d->store->graph_of_commit(ca, ga, gha, err)) return fail(RpcError::CommitNotFound, err);
    if (!d->store->graph_of_commit(cb, gb, ghb, err)) return fail(RpcError::CommitNotFound, err);
    const auto changed = changed_ops(ga, gb);
    std::ostringstream os;
    os << "{\"from\":" << q(ca) << ",\"to\":" << q(cb)
       << ",\"from_graph\":" << q(gha) << ",\"to_graph\":" << q(ghb)
       << ",\"identical\":" << (gha == ghb ? "true" : "false")
       << ",\"changed_ops\":[";
    for (size_t i = 0; i < changed.size(); ++i) {
      if (i) os << ",";
      os << q(changed[i]);
    }
    os << "]}";
    return ok_json(os.str());
  }

  // ---- branch.create / list / checkout / delete --------------------------
  if (method == "branch.list") {
    RpcError code = RpcError::Ok;
    std::string err;
    DocState* d = doc(doc_id, code, err);
    if (!d) return fail(code, err);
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

  if (method == "branch.create") {
    RpcError code = RpcError::Ok;
    std::string err;
    DocState* d = doc(doc_id, code, err);
    if (!d) return fail(code, err);
    std::string name;
    if (!jv_str(p, "name", name) || name.empty()) {
      return fail(RpcError::InvalidParam, "INVALID_PARAM: branch.create needs a 'name'",
                  {"branch names are [A-Za-z0-9._:-]{1,128} and may not contain '/', '..', or control characters"});
    }
    if (!valid_branch_name(name)) {
      return fail(RpcError::InvalidParam,
                  "INVALID_PARAM: illegal branch name '" + name +
                      "' (expected [A-Za-z0-9._:-]{1,128}, no '..')");
    }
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

  if (method == "branch.checkout") {
    RpcError code = RpcError::Ok;
    std::string err;
    DocState* d = doc(doc_id, code, err);
    if (!d) return fail(code, err);
    std::string name;
    if (!jv_str(p, "name", name) || name.empty()) {
      return fail(RpcError::InvalidParam, "INVALID_PARAM: branch.checkout needs a 'name'");
    }
    if (!valid_branch_name(name)) {
      return fail(RpcError::InvalidParam,
                  "INVALID_PARAM: illegal branch name '" + name +
                      "' (expected [A-Za-z0-9._:-]{1,128}, no '..')");
    }
    // branch_head() reports an empty head for a name that simply does not exist,
    // so existence must be checked explicitly before checkout.
    std::vector<std::string> branches;
    if (!d->store->list_branches(branches, err)) return fail(RpcError::StoreFailure, err);
    bool exists = false;
    for (const auto& b : branches) {
      if (b == name) { exists = true; break; }
    }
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

  if (method == "branch.delete") {
    RpcError code = RpcError::Ok;
    std::string err;
    DocState* d = doc(doc_id, code, err);
    if (!d) return fail(code, err);
    std::string name;
    if (!jv_str(p, "name", name) || name.empty()) {
      return fail(RpcError::InvalidParam, "INVALID_PARAM: branch.delete needs a 'name'");
    }
    if (!valid_branch_name(name)) {
      return fail(RpcError::InvalidParam,
                  "INVALID_PARAM: illegal branch name '" + name +
                      "' (expected [A-Za-z0-9._:-]{1,128}, no '..')");
    }
    std::string head;
    if (!d->store->branch_head(name, head, err)) {
      return fail(RpcError::BranchNotFound, "BRANCH_NOT_FOUND: no branch '" + name + "'");
    }
    if (!d->store->delete_branch(name, err)) {
      const bool invalid = err.rfind("INVALID_ARGUMENT", 0) == 0;
      return fail(invalid ? RpcError::InvalidParam : RpcError::StoreFailure, err,
                  invalid ? std::vector<std::string>{"check out another branch first"} : std::vector<std::string>{});
    }
    std::ostringstream os;
    os << "{\"branch\":" << q(name) << ",\"deleted\":true}";
    return ok_json(os.str());
  }

  // ---- grade.apply / grade.patch (CAS + AI Edit Ledger provenance) -------
  if (method == "grade.apply" || method == "grade.patch") {
    RpcError code = RpcError::Ok;
    std::string err;
    DocState* d = doc(doc_id, code, err);
    if (!d) return fail(code, err);
    std::string branch;
    if (!jv_str(p, "branch", branch) || branch.empty()) {
      if (!d->store->head_branch(branch, err)) return fail(RpcError::StoreFailure, err);
    }
    std::string expect_head;
    if (!jv_str(p, "expect_head", expect_head)) {
      return fail(RpcError::InvalidParam, "INVALID_PARAM: " + method + " requires 'expect_head'",
                  {"pass the current head commit, or \"*\" to force (dangerous)"});
    }
    const bool is_patch = (method == "grade.patch");
    NSArray* ops = jv_array(p, "ops");
    NSArray* patches = jv_array(p, "patches");
    if (is_patch) {
      if (!patches) {
        return fail(RpcError::InvalidParam, "INVALID_PARAM: grade.patch requires a 'patches' array",
                    {"[{action:\"add_instance\",op:\"diffuse\",params:{...}}, {action:\"disable\",op:\"exposure\"}]"});
      }
    } else if (!ops) {
      return fail(RpcError::InvalidParam, "INVALID_PARAM: grade.apply requires an 'ops' array");
    }

    // Base graph: the branch head (empty graph for an unborn branch).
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
      const bool unknown_method = err.rfind("UNKNOWN_METHOD", 0) == 0;
      const bool unknown_field = err.rfind("UNKNOWN_FIELD", 0) == 0;
      RpcError c = unknown_method ? RpcError::UnknownMethod
                                  : (unknown_field ? RpcError::UnknownField : RpcError::InvalidParam);
      return fail(c, err);
    }

    ActorInfo default_actor;
    default_actor.kind = "human";
    Impl::CommitOutcome co;
    if (!commit_graph(*d, branch, expect_head, base, std::move(next), p, default_actor, method, co, code,
                      err)) {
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

  // ---- style.apply (darktable .dtstyle -> one CAS commit) -----------------
  if (method == "style.apply") {
    RpcError code = RpcError::Ok;
    std::string err;
    DocState* d = doc(doc_id, code, err);
    if (!d) return fail(code, err);
    std::string style, style_path;
    if (!jv_str(p, "style", style)) jv_str(p, "style_path", style);
    if (style.empty()) {
      return fail(RpcError::InvalidParam, "INVALID_PARAM: style.apply needs 'style' (name or .dtstyle path)",
                  {"pass a darktable .dtstyle file path, a name resolved from "
                   "$BLAZINGTABLE_STYLES or ~/.local/share/blazingtable/styles/"});
    }
    std::string branch;
    if (!jv_str(p, "branch", branch) || branch.empty()) {
      if (!d->store->head_branch(branch, err)) return fail(RpcError::StoreFailure, err);
    }
    std::string expect_head;
    if (!jv_str(p, "expect_head", expect_head)) {
      return fail(RpcError::InvalidParam, "INVALID_PARAM: style.apply requires 'expect_head'",
                  {"pass the current head commit, or \"*\" to force (dangerous)"});
    }
    bool overwrite = false;
    jv_bool(p, "overwrite", overwrite);

    // One author for ".dtstyle -> ops": the loader converts the style into a
    // canonical darktable XMP history document, and the SAME .xmp reader the CLI
    // uses replays it, so `style.apply` and `blazingtable-cli --style` agree.
    std::string xmp_xml, serr;
    if (!bt::dtstyle_to_xmp_string(style, xmp_xml, serr)) {
      return fail(RpcError::InvalidParam, "INVALID_PARAM: " + serr);
    }
    const std::string tmp = temp_xmp_path();
    {
      std::ofstream ofs(tmp, std::ios::binary);
      if (!ofs) return fail(RpcError::ExportFailed, "EXPORT_FAILED: cannot write " + tmp);
      ofs << xmp_xml;
      if (!ofs.good()) return fail(RpcError::ExportFailed, "EXPORT_FAILED: write failed " + tmp);
    }
    GradeGraph styled;
    std::vector<BoundaryWarning> warnings;
    std::string ierr;
    const bool imported = import_xmp_to_graph(tmp, styled, warnings, ierr);
    std::error_code rmec;
    fs::remove(tmp, rmec);
    if (!imported) {
      return fail(RpcError::InvalidParam, "INVALID_PARAM: .dtstyle replay failed: " + ierr);
    }

    GradeGraph base;
    std::string head_commit, herr;
    d->store->branch_head(branch, head_commit, herr);
    std::string base_graph_hash;
    if (!head_commit.empty()) {
      if (!d->store->graph_of_commit(head_commit, base, base_graph_hash, err)) {
        return fail(RpcError::CommitNotFound, err);
      }
    }
    fill_source(*d, base);

    GradeGraph next;
    if (overwrite) {
      next = std::move(styled);
    } else {
      // Merge semantics identical to `blazingtable-cli --style`: the style's ops
      // replace same-named ops and are appended otherwise.
      next = base;
      for (const auto& sn : styled.nodes) {
        int32_t next_instance = 0;
        for (const auto& e : next.nodes) {
          if (e.op == sn.op) next_instance = std::max(next_instance, e.instance + 1);
        }
        GradeNode n = sn;
        n.instance = next_instance;
        next.nodes.push_back(std::move(n));
      }
    }

    ActorInfo default_actor;
    default_actor.kind = "system";
    default_actor.id = "style.apply";
    Impl::CommitOutcome co;
    if (!commit_graph(*d, branch, expect_head, base, std::move(next), p, default_actor, "style.apply",
                      co, code, err)) {
      return fail(code, err);
    }
    std::string payload = commit_outcome_json(*d, co);
    payload.erase(payload.size() - 1);
    payload += ",\"style\":" + q(style) + ",\"overwrite\":" + (overwrite ? "true" : "false") +
               ",\"warnings\":[";
    for (size_t i = 0; i < warnings.size(); ++i) {
      if (i) payload += ",";
      payload += "{\"code\":" + q(warnings[i].code) + ",\"operation\":" + q(warnings[i].operation) +
                 ",\"message\":" + q(warnings[i].message) + "}";
    }
    payload += "]}";
    return ok_json(payload);
  }

  // ---- doc.inspect (EXIF + graph + optical telemetry) ---------------------
  if (method == "doc.inspect") {
    RpcError code = RpcError::Ok;
    std::string err;
    DocState* d = doc(doc_id, code, err);
    if (!d) return fail(code, err);
    std::string ref;
    // `ref_requested` distinguishes "inspect the document's own active branch"
    // from "inspect this exact ref". Only the former may legitimately be unborn:
    // an explicitly named branch/commit that does not exist is a real error.
    const bool ref_requested = jv_str(p, "commit", ref) || jv_str(p, "branch", ref);
    std::string commit, ghash;
    // An unborn branch (doc.open creates one before the first commit) has no
    // graph to read, but inspection must still work: read-only verbs report the
    // neutral baseline instead of failing and forcing a junk commit. An explicitly
    // named branch that does not exist stays CommitNotFound.
    bool unborn = false;
    if (!resolve_ref(*d, ref, std::string(), commit, ghash, code, err)) {
      // Only a ref that EXISTS but has no commits can be inspected: the store
      // reports that case as CommitNotFound with the "(unborn branch)" marker, so
      // match on the marker instead of on the error code alone. A branch that was
      // never created and a bogus commit hash are hard errors.
      const bool unborn_ref = err.find("unborn branch") != std::string::npos;
      bool inspectable_unborn = !ref_requested;
      if (ref_requested && unborn_ref) {
        // HEAD/@ always name the document's own branch; any other named branch
        // must actually exist in the store to count as an inspectable unborn.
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

    // The metrics come from a real render of this commit, so they describe the
    // exact pixels an export would contain (no proxy, no thumbnail).
    RenderResult rr;
    if (!render_commit(*d, commit, g, spec, std::string(), nullptr, rr, code, err,
                        /*want_metrics=*/true)) {
      return fail(code, err);
    }
    // `branch` echoes the branch NAME (never an empty string when the caller
    // omitted it and the head branch was used).
    rr.branch = ref;
    if (rr.branch.size() == 64 && rr.branch.find_first_not_of("0123456789abcdef") == std::string::npos) {
      rr.branch.clear();  // a raw commit hash is not a branch name
    }
    if (rr.branch.empty()) d->store->head_branch(rr.branch, err);
    if (rr.branch.empty()) rr.branch = "HEAD";
    const SourceExif probe = probe_source_exif(d->raw_path);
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
       << ",\"exif\":{\"make\":" << q(probe.ok ? probe.make : d->info.make)
       << ",\"model\":" << q(probe.ok && !probe.model.empty() ? probe.model : d->info.model)
       << ",\"lens\":" << q(probe.ok && !probe.lens.empty() ? probe.lens : d->info.lens_name)
       << ",\"focal_mm\":" << fnum(d->info.focal_mm)
       << ",\"iso\":" << fnum(probe.iso > 0.0f ? probe.iso : d->info.iso)
       << ",\"aperture\":" << fnum(probe.aperture > 0.0f ? probe.aperture : d->info.aperture)
       << ",\"shutter\":" << fnum(probe.shutter > 0.0f ? probe.shutter : d->info.shutter)
       << ",\"orientation\":" << d->info.exif_orientation
       << ",\"timestamp\":" << q(probe.timestamp)
       << ",\"capture_datetime\":"
       << q(!probe.timestamp.empty() ? probe.timestamp : d->info.capture_datetime)
       << ",\"date_time_original\":"
       << q(!probe.timestamp.empty() ? probe.timestamp : d->info.capture_datetime)
       << ",\"is_rgb_input\":" << (d->info.is_rgb_input ? "true" : "false")
       << ",\"sensor\":[" << d->info.raw_width << "," << d->info.raw_height << "]"
       // `rawprepare` is the frame every raster mask must match and the size
       // `ai_mask export_png` writes; `active` is the post-rawprepare sensor
       // window (sensor minus the masked border), exposed so an agent never has
       // to guess which of the two numbers a given tool wants.
       << ",\"rawprepare\":[" << d->info.rawprepare_width << "," << d->info.rawprepare_height << "]"
       << ",\"rawprepare_offset\":[" << d->info.crop_left << "," << d->info.crop_top << "]"
       << ",\"active\":[" << d->info.width << "," << d->info.height << "]}"
       << ",\"unborn\":" << (unborn ? "true" : "false")
       << ",\"metrics\":" << metrics_json(rr.metrics)
       << ",\"audit\":{\"nan_count\":" << rr.nan_count << ",\"inf_count\":" << rr.inf_count << "}"
       << ",\"timing_ms\":" << rr.timing_ms
       << ",\"gpu_ms\":" << rr.gpu_ms
       << ",\"decode_count\":" << rr.decode_count
       << ",\"cfa_ptr\":" << q(rr.cfa_ptr);
    if (unborn) {
      os << ",\"hint\":" << q("branch '" + rr.branch +
                               "' has no commit yet: this inspection describes the neutral "
                               "baseline (0 EV exposure + AgX); call grade.apply to land the "
                               "first commit");
    }
    os << "}";
    return ok_json(os.str());
  }

  // ---- shoot.cull (READ-ONLY directory scan + parallel ANE culling) ------
  if (method == "shoot.cull") {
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
    std::vector<std::string> targets;
    std::error_code dir_ec;
    if (fs::is_directory(path, dir_ec)) {
      std::vector<std::string> listing;
      for (const auto& entry : fs::directory_iterator(path, dir_ec)) {
        if (entry.is_regular_file(dir_ec) && supported_image_ext(entry.path())) {
          listing.push_back(entry.path().string());
        }
      }
      std::sort(listing.begin(), listing.end());
      targets = std::move(listing);
    } else if (supported_image_ext(fs::path(path))) {
      targets.push_back(path);
    }
    if (targets.empty()) {
      return fail(RpcError::InvalidParam, "INVALID_PARAM: no supported images under " + path,
                  {"shoot.cull accepts .dng/.arw/.cr2/.cr3/.nef/.raf/.orf/.rw2 and RGB files"});
    }
    if (cap > 0 && targets.size() > cap) targets.resize(cap);
    double cull_ms = 0.0;
    const auto results = bt::cull_images(targets, cull_ms);
    // format_cull_json is the human-facing pretty printer used by
    // `blazingtable-cli --cull`; the RPC reply must stay on one line.
    std::string payload = compact_json_ws(bt::format_cull_json(results, cull_ms));
    // Read-only by construction: culling never writes a sidecar, a rating or a
    // pixel file next to the source, and the reply says so explicitly.
    while (!payload.empty() && (payload.back() == '\n' || payload.back() == ' ' || payload.back() == '\t')) {
      payload.pop_back();
    }
    if (!payload.empty() && payload.back() == '}') {
      payload.pop_back();
      payload += ",\"read_only\":true}";
    }
    return std::string("{\"jsonrpc\":\"2.0\",\"id\":") + id + ",\"result\":" + payload + "}";
  }

  // ---- batch.apply (one style/ops list over many sources) ----------------
  if (method == "batch.apply") {
    std::string style, style_path, out_dir, path;
    if (!jv_str(p, "style", style)) jv_str(p, "style_path", style);
    NSArray* ops = jv_array(p, "ops");
    NSArray* paths = jv_array(p, "paths");
    jv_str(p, "path", path);
    jv_str(p, "out_dir", out_dir);
    if (style.empty() && !ops) {
      return fail(RpcError::InvalidParam, "INVALID_PARAM: batch.apply needs 'style' or 'ops'");
    }
    // Collect the targets: explicit 'paths', or a single 'path' directory.
    std::vector<std::string> targets;
    if (paths) {
      for (NSObject* e in paths) {
        if ([e isKindOfClass:[NSString class]]) targets.push_back(jstr((NSString*)e));
      }
    } else if (!path.empty()) {
      std::error_code ec;
      if (!fs::exists(path, ec)) {
        return fail(RpcError::InvalidParam, "INVALID_PARAM: no such path: " + path);
      }
      std::error_code dir_ec;
      if (fs::is_directory(path, dir_ec)) {
        std::vector<std::string> listing;
        for (const auto& entry : fs::directory_iterator(path, dir_ec)) {
          if (entry.is_regular_file(dir_ec) && supported_image_ext(entry.path())) {
            listing.push_back(entry.path().string());
          }
        }
        std::sort(listing.begin(), listing.end());
        targets = std::move(listing);
      } else {
        targets.push_back(path);
      }
    }
    if (targets.empty()) {
      return fail(RpcError::InvalidParam, "INVALID_PARAM: batch.apply found no supported images");
    }

    // A style is parsed ONCE and replayed into every target, so a 100-image batch
    // pays one .dtstyle XML parse.
    GradeGraph styled;
    std::vector<BoundaryWarning> warnings;
    bool have_style = false;
    if (!style.empty()) {
      std::string xmp_xml, serr;
      if (!bt::dtstyle_to_xmp_string(style, xmp_xml, serr)) {
        return fail(RpcError::InvalidParam, "INVALID_PARAM: " + serr);
      }
      const std::string tmp = temp_xmp_path();
      {
        std::ofstream ofs(tmp, std::ios::binary);
        if (!ofs) return fail(RpcError::ExportFailed, "EXPORT_FAILED: cannot write " + tmp);
        ofs << xmp_xml;
        if (!ofs.good()) return fail(RpcError::ExportFailed, "EXPORT_FAILED: write failed " + tmp);
      }
      std::string ierr;
      have_style = import_xmp_to_graph(tmp, styled, warnings, ierr);
      std::error_code rmec;
      fs::remove(tmp, rmec);
      if (!have_style) {
        return fail(RpcError::InvalidParam, "INVALID_PARAM: .dtstyle replay failed: " + ierr);
      }
    }

    ActorInfo merged_actor;
    merged_actor.kind = "system";
    merged_actor.id = "batch.apply";
    NSDictionary* aj = jv_dict(p, "actor");
    if (aj) {
      std::string s;
      if (jv_str(aj, "kind", s)) merged_actor.kind = s;
      if (jv_str(aj, "id", s)) merged_actor.id = s;
      if (jv_str(aj, "model", s)) merged_actor.model = s;
    }
    if (merged_actor.kind != "human" && merged_actor.kind != "agent" && merged_actor.kind != "system") {
      return fail(RpcError::InvalidParam, "INVALID_PARAM: actor.kind must be human|agent|system");
    }
    if (merged_actor.kind == "agent" && merged_actor.model.empty()) {
      return fail(RpcError::InvalidParam,
                  "INVALID_PARAM: actor.model is required when actor.kind is 'agent'");
    }

    OutputSpec spec;
    std::string spec_err;
    NSDictionary* oj = jv_dict(p, "output");
    if (oj && !parse_output_spec(oj, spec, spec_err)) return fail(RpcError::InvalidParam, spec_err);
    if (spec.format == OutputFormat::None) spec.format = OutputFormat::Png;

    // Destination guard: a batch may NEVER write into the directory that holds
    // its own source RAWs (that is the photographer's originals directory).
    std::vector<std::string> items;
    size_t ok_count = 0, fail_count = 0;
    for (size_t i = 0; i < targets.size(); ++i) {
      const std::string& target = targets[i];
      std::ostringstream item;
      item << "{\"path\":" << q(target);
      auto emit_fail = [&](const std::string& msg) {
        ++fail_count;
        item << ",\"ok\":false,\"error\":" << q(msg) << "}";
        items.push_back(item.str());
      };

      std::string out_path;
      if (!out_dir.empty()) {
        std::error_code cec;
        fs::create_directories(out_dir, cec);
        const fs::path dst_dir(out_dir);
        const fs::path src_dir = fs::path(target).parent_path();
        std::error_code cec2;
        const bool same_dir = fs::weakly_canonical(fs::absolute(dst_dir, cec2), cec2) ==
                              fs::weakly_canonical(fs::absolute(src_dir, cec2), cec2);
        // Never write next to (or above) the photographer's originals: an
        // agent batch must not pollute a source RAW directory.
        if (!cec2 && same_dir) {
          emit_fail("INVALID_PARAM: out_dir must not be the directory holding the source RAW(s)");
          continue;
        }
        if (!cec2 && path_within(src_dir, dst_dir)) {
          emit_fail("INVALID_PARAM: out_dir must not contain the source RAW directory");
          continue;
        }
        std::string base = fs::path(target).stem().string();
        out_path = (dst_dir / (base + "." + default_ext(spec.format))).string();
      }

      // Transient document id per target: store-relative, unique, and closed at
      // the end of the iteration so the LRU can evict its decoded source unless
      // another (real) document still references it.
      std::string safe;
      for (char c : fs::path(target).stem().string()) {
        safe += (std::isalnum(static_cast<unsigned char>(c)) || c == '-' || c == '_') ? c : '_';
      }
      const std::string transient = "batch-" + std::to_string(i) + "-" + safe;
      RpcError code = RpcError::Ok;
      std::string err;
      auto td = open_doc(transient, target, code, err);
      if (!td) {
        emit_fail(err);
        continue;
      }

      GradeGraph next;
      if (have_style) {
        next = styled;
      } else {
        GradeGraph empty;
        if (!graph_from_ops(ops, empty, next, err)) {
          close_doc(transient);
          emit_fail(err);
          continue;
        }
      }
      Impl::CommitOutcome co;
      if (!commit_graph(*td, "main", "*", GradeGraph(), std::move(next), p, merged_actor,
                        "batch.apply", co, code, err)) {
        close_doc(transient);
        emit_fail(err);
        continue;
      }
      GradeGraph committed_graph;
      std::string cgh, cerr2;
      if (!td->store->graph_of_commit(co.commit, committed_graph, cgh, cerr2)) {
        close_doc(transient);
        emit_fail(cerr2);
        continue;
      }
      RenderResult rr;
      RpcError rcode = RpcError::Ok;
      std::string rerr;
      if (!render_commit(*td, co.commit, committed_graph, spec, out_path, nullptr, rr, rcode, rerr)) {
        close_doc(transient);
        emit_fail(rerr);
        continue;
      }
      ++ok_count;
      item << ",\"ok\":true,\"commit\":" << q(co.commit)
           << ",\"graph_hash\":" << q(co.graph_hash)
           << ",\"render_key\":" << q(rr.render_key)
           << ",\"pixels_sha256\":" << q(rr.pixels_sha256)
           << ",\"file_sha256\":" << q(rr.file_sha256)
           << ",\"output_path\":" << q(rr.output_path) << "}";
      items.push_back(item.str());
      close_doc(transient);
    }

    std::ostringstream os;
    os << "{\"count\":" << targets.size() << ",\"style\":" << q(style)
       << ",\"read_only_sources\":true"
       << ",\"ok_count\":" << ok_count << ",\"fail_count\":" << fail_count
       << ",\"decode_count\":" << decode_count
       << ",\"cache_evictions\":" << evictions
       << ",\"results\":[";
    for (size_t i = 0; i < items.size(); ++i) {
      if (i) os << ",";
      os << items[i];
    }
    os << "],\"warnings\":[";
    for (size_t i = 0; i < warnings.size(); ++i) {
      if (i) os << ",";
      os << "{\"code\":" << q(warnings[i].code) << ",\"operation\":" << q(warnings[i].operation)
         << ",\"message\":" << q(warnings[i].message) << "}";
    }
    os << "]}";
    return ok_json(os.str());
  }

  // ---- grade.validate ----------------------------------------------------
  if (method == "grade.validate") {
    RpcError code = RpcError::Ok;
    std::string err;
    DocState* d = doc(doc_id, code, err);
    if (!d) return fail(code, err);
    GradeGraph g;
    std::string commit, ghash;
    std::string ref;
    if (!jv_str(p, "commit", ref)) jv_str(p, "branch", ref);
    NSArray* ops = jv_array(p, "ops");
    if (ops) {
      if (!resolve_ref(*d, ref, std::string(), commit, ghash, code, err)) return fail(code, err);
      if (!d->store->graph_of_commit(commit, g, ghash, err)) return fail(RpcError::CommitNotFound, err);
      GradeGraph next;
      if (!graph_from_ops(ops, g, next, err)) {
        const bool um = err.rfind("UNKNOWN_METHOD", 0) == 0;
        const bool uf = err.rfind("UNKNOWN_FIELD", 0) == 0;
        return fail(um ? RpcError::UnknownMethod : (uf ? RpcError::UnknownField : RpcError::InvalidParam), err);
      }
      g = next;
    } else {
      if (!resolve_ref(*d, ref, std::string(), commit, ghash, code, err)) return fail(code, err);
      if (!d->store->graph_of_commit(commit, g, ghash, err)) return fail(RpcError::CommitNotFound, err);
    }

    // `valid` means the graph is a well-formed grade with zero validation
    // errors (validate_graph() passes, every hash is computable, no non-finite
    // parameter). Two independent axes stay separate:
    //   * lowers_to_pipeline — has a native darktable pipe equivalent (a
    //     Studio-only op like studio_note is valid but not operable);
    //   * xmp_lossless — every construct round-trips through .xmp.
    bt::PipeState ps;
    std::string lower_err;
    const bool lowers = lower_graph_to_pipestate(
        g, fs::path(d->raw_path).parent_path().string(), d->info, ps, lower_err);
    std::string verr;
    const bool graph_ok = validate_graph(g, verr);
    std::vector<std::string> errors;
    if (!graph_ok) errors.push_back(verr);
    std::string hash_err;
    std::string checked_hash;
    if (!graph_hash(g, checked_hash, hash_err)) errors.push_back(hash_err);
    // Report the hash of the graph that was actually validated (base graph +
    // `ops`), never the base commit's hash: an agent feeds this value back as
    // expect_head, so it has to name the result, not the starting point.
    else ghash = checked_hash;
    const bool valid = errors.empty();
    const auto lossy = lossy_constructs(g);
    // A graph that cannot be lowered cannot be exported either, so `xmp_lossless`
    // must never be true for it: report the compile failure as the unrepresentable
    // construct instead of claiming a lossless .xmp round-trip.
    std::vector<std::string> constructs = lossy;
    if (!lowers && constructs.empty()) constructs.push_back(lower_err);
    std::ostringstream os;
    os << "{\"valid\":" << (valid ? "true" : "false")
       << ",\"operable\":" << (lowers ? "true" : "false")
       << ",\"lowers_to_pipeline\":" << (lowers ? "true" : "false")
       << ",\"lowering_error\":" << q(lowers ? std::string() : lower_err)
       << ",\"errors\":[";
    for (size_t i = 0; i < errors.size(); ++i) {
      if (i) os << ",";
      os << q(errors[i]);
    }
    const auto dt_ignored = darktable_ignored_constructs(g);
    os << "],\"xmp_lossless\":" << (constructs.empty() ? "true" : "false")
       << ",\"darktable_lossless\":" << ((constructs.empty() && dt_ignored.empty()) ? "true" : "false")
       << ",\"darktable_ignored\":[";
    for (size_t i = 0; i < dt_ignored.size(); ++i) {
      if (i) os << ",";
      os << q(dt_ignored[i]);
    }
    os << "],\"lossy_constructs\":[";
    for (size_t i = 0; i < constructs.size(); ++i) {
      if (i) os << ",";
      os << q(constructs[i]);
    }
    os << "],\"op_count\":" << g.nodes.size()
       << ",\"graph_hash\":" << q(ghash) << "}";
    return ok_json(os.str());
  }

  // ---- grade.undo / grade.redo ------------------------------------------
  if (method == "grade.undo" || method == "grade.redo") {
    RpcError code = RpcError::Ok;
    std::string err;
    DocState* d = doc(doc_id, code, err);
    if (!d) return fail(code, err);
    std::string branch;
    if (!jv_str(p, "branch", branch) || branch.empty()) {
      if (!d->store->head_branch(branch, err)) return fail(RpcError::StoreFailure, err);
    }
    std::string out_commit;
    const bool undo = (method == "grade.undo");
    if (!(undo ? d->store->undo(branch, out_commit, err) : d->store->redo(branch, out_commit, err))) {
      return fail(RpcError::InvalidParam, err,
                  {undo ? "nothing to undo on this branch" : "nothing to redo on this branch"});
    }
    std::ostringstream os;
    os << "{\"doc\":" << q(d->doc_id) << ",\"branch\":" << q(branch)
       << ",\"commit\":" << q(out_commit) << ",\"action\":" << q(undo ? "undo" : "redo") << "}";
    return ok_json(os.str());
  }

  // ---- render ------------------------------------------------------------
  if (method == "render") {
    RpcError code = RpcError::Ok;
    std::string err;
    DocState* d = doc(doc_id, code, err);
    if (!d) return fail(code, err);
    std::string ref;
    if (!jv_str(p, "commit", ref)) jv_str(p, "branch", ref);
    std::string commit, ghash;
    if (!resolve_ref(*d, ref, std::string(), commit, ghash, code, err)) return fail(code, err);
    GradeGraph g;
    if (!d->store->graph_of_commit(commit, g, ghash, err)) return fail(RpcError::CommitNotFound, err);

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

    // Opaque history rows are reported in two DIFFERENT buckets:
    //   * `opaque_ops` — every verbatim pass-through row (baseline modules such as
    //     demosaic/highlights, demoted-but-replayable rows such as agx/lens, and
    //     genuinely unknown modules). Preserved in the .xmp and, for the first two
    //     groups, executed natively by the engine.
    //   * `not_executed_ops` (+ one `OPAQUE_PASSTHROUGH` warning) — only the rows
    //     nothing applies, e.g. `spots`. Warning about baseline modules used to
    //     make `style.apply` look broken when the modules did run.
    const std::vector<std::string> opaque = opaque_nodes(g);
    const std::vector<std::string> not_executed = opaque_not_executed_nodes(g);

    ViewOptions view;
    NSDictionary* vj = jv_dict(p, "view");
    bool has_view = false;
    if (vj) {
      has_view = true;
      jv_bool(vj, "edr", view.edr);
      jv_bool(vj, "zebras", view.zebras);
      jv_bool(vj, "soft_proof", view.soft_proof);
      jv_str(vj, "soft_proof_profile", view.soft_proof_profile);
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
       << ",\"path\":" << q(spec.icc_path) << ",\"color_space\":" << q(spec.color_space) << "}";
    if (rr.has_metrics) os << ",\"metrics\":" << metrics_json(rr.metrics);
    if (!not_executed.empty()) {
      os << ",\"warnings\":[{\"code\":\"OPAQUE_PASSTHROUGH\",\"message\":"
         << q("these history rows are preserved verbatim in the .xmp but no engine "
              "operation executes them")
         << ",\"ops\":[";
      for (size_t i = 0; i < not_executed.size(); ++i) {
        if (i) os << ",";
        os << q(not_executed[i]);
      }
      os << "]}]";  // close "ops", the warning object, then the warnings array
    }
    os << ",\"not_executed_ops\":[";
    for (size_t i = 0; i < not_executed.size(); ++i) {
      if (i) os << ",";
      os << q(not_executed[i]);
    }
    os << "]";
    os << ",\"opaque_ops\":[";
    for (size_t i = 0; i < opaque.size(); ++i) {
      if (i) os << ",";
      os << q(opaque[i]);
    }
    os << "]";
    os << ",\"audit\":{\"nan_count\":" << rr.nan_count << ",\"inf_count\":" << rr.inf_count << "}}";
    return ok_json(os.str());
  }

  // ---- render.compare ----------------------------------------------------
  if (method == "render.compare") {
    RpcError code = RpcError::Ok;
    std::string err;
    DocState* d = doc(doc_id, code, err);
    if (!d) return fail(code, err);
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
      std::string c, gh;
      if (!resolve_ref(*d, ref, std::string(), c, gh, code, e)) return false;
      GradeGraph g;
      if (!d->store->graph_of_commit(c, g, gh, e)) {
        code = RpcError::CommitNotFound;
        return false;
      }
      return render_commit(*d, c, g, spec, std::string(), nullptr, rr, code, e);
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

  // ---- ledger.list / ledger.verify ---------------------------------------
  if (method == "ledger.list") {
    RpcError code = RpcError::Ok;
    std::string err;
    DocState* d = doc(doc_id, code, err);
    if (!d) return fail(code, err);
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
         << ",\"changed_ops\":[";
      for (size_t i = 0; i < it->changed_ops.size(); ++i) {
        if (i) os << ",";
        os << q(it->changed_ops[i]);
      }
      os << "],\"render_key\":" << q(it->render_key)
         << ",\"timestamp\":" << q(it->timestamp_utc)
         << ",\"prompt\":" << (it->has_prompt ? q(it->prompt) : std::string("null")) << "}";
    }
    os << "]}";
    return ok_json(os.str());
  }

  if (method == "ledger.verify") {
    RpcError code = RpcError::Ok;
    std::string err;
    DocState* d = doc(doc_id, code, err);
    if (!d) return fail(code, err);
    std::vector<LedgerEntry> entries;
    size_t bad_seq = 0;
    const bool verified = d->ledger->verify_chain(entries, bad_seq, err);
    // F3: the verdict is published BOTH as the JSON-RPC envelope (no top-level
    // "error" member: a tampered ledger is a successful call reporting bad
    // news) AND as an explicit `ok` field inside the result, so MCP clients
    // that unwrap `result` can tell tampering from a transport failure without
    // re-inspecting the envelope. `error` stays a result field (the forensic
    // reason), never a JSON-RPC error object.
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

  // ---- xmp.import --------------------------------------------------------
  if (method == "xmp.import") {
    RpcError code = RpcError::Ok;
    std::string err;
    DocState* d = doc(doc_id, code, err);
    if (!d) return fail(code, err);
    std::string path;
    if (!jv_str(p, "path", path) || path.empty()) {
      return fail(RpcError::InvalidParam, "INVALID_PARAM: xmp.import needs a 'path'",
                  {"pass the darktable .xmp sidecar to import"});
    }
    std::error_code ec;
    if (!fs::exists(path, ec)) {
      return fail(RpcError::InvalidParam, "INVALID_PARAM: no such .xmp: " + path);
    }
    GradeGraph imported;
    std::vector<BoundaryWarning> warnings;
    std::string ierr;
    if (!import_xmp_to_graph(path, imported, warnings, ierr)) {
      return fail(RpcError::InvalidParam, "INVALID_PARAM: .xmp import failed: " + ierr);
    }
    fill_source(*d, imported);
    imported = normalize_graph(std::move(imported));

    std::string ghash, gerr;
    if (!graph_hash(imported, ghash, gerr)) return fail(RpcError::InvalidParam, gerr);
    if (!d->store->put_graph(imported, ghash, err)) return fail(RpcError::StoreFailure, err);

    std::string branch;
    if (!jv_str(p, "branch", branch) || branch.empty()) {
      if (!d->store->head_branch(branch, err)) return fail(RpcError::StoreFailure, err);
    }
    // Importing onto a new branch name creates it from the current HEAD, so an
    // agent can land an external .xmp beside the existing grade.
    std::vector<std::string> existing;
    d->store->list_branches(existing, err);
    bool branch_exists = false;
    for (const auto& b : existing) {
      if (b == branch) { branch_exists = true; break; }
    }
    if (!branch_exists) {
      std::string head_commit;
      std::string herr0;
      d->store->head_commit(head_commit, herr0);
      if (!head_commit.empty() && !d->store->create_branch(branch, head_commit, herr0)) {
        return fail(RpcError::StoreFailure, herr0);
      }
    }
    ActorInfo actor;
    actor.kind = "system";
    actor.id = "xmp.import";
    NSDictionary* aj = jv_dict(p, "actor");
    if (aj) {
      std::string s;
      if (jv_str(aj, "kind", s)) actor.kind = s;
      if (jv_str(aj, "id", s)) actor.id = s;
      if (jv_str(aj, "model", s)) actor.model = s;
    }
    GradeCommit commit;
    commit.graph_hash = ghash;
    std::string cur;
    std::string herr;
    d->store->branch_head(branch, cur, herr);
    if (!cur.empty()) commit.parents = {cur};
    commit.actor = actor;
    jv_str(p, "message", commit.message);
    if (commit.message.empty()) commit.message = "xmp.import";
    if (!jv_str(p, "timestamp", commit.timestamp_utc) || commit.timestamp_utc.empty()) {
      commit.timestamp_utc = utc_now_iso8601();
    }
    std::string new_commit;
    StoreError scode = StoreError::Ok;
    if (!d->store->commit_branch_code(branch, cur, commit, new_commit, scode, err)) {
      return fail(scode == StoreError::RevisionConflict ? RpcError::RevisionConflict : RpcError::StoreFailure, err);
    }
    LedgerEntry entry;
    entry.commit_hash = new_commit;
    entry.parent_commit_hash = cur;
    entry.branch = branch;
    entry.actor_kind = actor.kind;
    entry.actor_id = actor.id;
    entry.actor_model = actor.model;
    entry.message = commit.message;
    entry.timestamp_utc = commit.timestamp_utc;
    entry.changed_ops = changed_ops(GradeGraph(), imported);
    LedgerEntry written;
    std::string lerr2;
    // The commit already landed in the store, so a ledger failure must be
    // surfaced loudly (structured, non-ok) rather than silently dropping the
    // audit record: an agent that only checks ok/error must see it.
    if (!d->ledger->append(entry, written, lerr2)) {
      return fail(RpcError::StoreFailure,
                  "STORE_FAILURE: xmp.import committed " + new_commit +
                      " on branch " + branch + " but the ledger append failed: " + lerr2,
                  {"the commit is present in the store; re-run ledger.verify and re-append the audit entry"});
    }

    std::ostringstream os;
    os << "{\"doc\":" << q(d->doc_id) << ",\"branch\":" << q(branch)
       << ",\"commit\":" << q(new_commit) << ",\"graph_hash\":" << q(ghash)
       << ",\"op_count\":" << imported.nodes.size() << ",\"warnings\":[";
    for (size_t i = 0; i < warnings.size(); ++i) {
      if (i) os << ",";
      os << "{\"code\":" << q(warnings[i].code) << ",\"operation\":" << q(warnings[i].operation)
         << ",\"message\":" << q(warnings[i].message) << "}";
    }
    os << "]}";
    return ok_json(os.str());
  }

  // ---- xmp.export --------------------------------------------------------
  if (method == "xmp.export") {
    RpcError code = RpcError::Ok;
    std::string err;
    DocState* d = doc(doc_id, code, err);
    if (!d) return fail(code, err);
    std::string ref;
    if (!jv_str(p, "commit", ref)) jv_str(p, "branch", ref);
    std::string commit, ghash;
    if (!resolve_ref(*d, ref, std::string(), commit, ghash, code, err)) return fail(code, err);
    GradeGraph g;
    if (!d->store->graph_of_commit(commit, g, ghash, err)) return fail(RpcError::CommitNotFound, err);

    bool allow_lossy = false;
    jv_bool(p, "allow_lossy", allow_lossy);
    std::string dt_target = "5.6";
    jv_str(p, "dt_target", dt_target);
    std::string xml;
    std::vector<BoundaryWarning> warnings;
    BoundaryError bcode = BoundaryError::Ok;
    std::string xerr;
    bool darktable_lossless = true;
    std::vector<std::string> disabled_nodes;
    if (!export_graph_to_xmp_code(g, dt_target, d->info.is_rgb_input, allow_lossy, xml, warnings, bcode,
                                  xerr, &darktable_lossless, &disabled_nodes)) {
      if (bcode == BoundaryError::LossyExport) {
        // Refuse instead of silently dropping constructs darktable .xmp cannot
        // express; the caller either narrows the grade or opts into allow_lossy.
        std::ostringstream os;
        os << "{\"jsonrpc\":\"2.0\",\"id\":" << id
           << ",\"error\":{\"code\":" << rpc_error_json_code(RpcError::XmpLossyExport)
           << ",\"message\":" << q(xerr)
           << ",\"data\":{\"type\":" << q(rpc_error_name(RpcError::XmpLossyExport))
           << ",\"lossy_constructs\":[";
        for (size_t i = 0; i < warnings.size(); ++i) {
          if (i) os << ",";
          os << q(warnings[i].operation);
        }
        os << "],\"hints\":[" << q(rpc_error_hint(RpcError::XmpLossyExport)
                                   + std::string(" or pass allow_lossy:true to drop them"))
           << "]}}}";
        return os.str();
      }
      return fail(RpcError::InvalidParam, xerr);
    }

    std::string out_path;
    if (jv_str(p, "path", out_path) && !out_path.empty()) {
      std::ofstream ofs(out_path);
      if (!ofs) return fail(RpcError::ExportFailed, "EXPORT_FAILED: cannot write " + out_path);
      ofs << xml;
      if (!ofs.good()) return fail(RpcError::ExportFailed, "EXPORT_FAILED: write failed " + out_path);
    }
    std::ostringstream os;
    os << "{\"doc\":" << q(d->doc_id) << ",\"commit\":" << q(commit)
       << ",\"graph_hash\":" << q(ghash)
       << ",\"path\":" << q(out_path)
       << ",\"xmp_sha256\":" << q(sha256_hex(xml))
       << ",\"lossless\":" << (warnings.empty() ? "true" : "false")
       // `lossless` = Blazingtable's own codec round-trips the graph. `darktable_lossless`
       // additionally requires stock darktable to reproduce it, which the ai_* ops
       // (exported only as blazingtable:* attributes) never satisfy.
       << ",\"darktable_lossless\":" << (darktable_lossless ? "true" : "false")
       << ",\"disabled_nodes\":[";
    for (size_t i = 0; i < disabled_nodes.size(); ++i) {
      if (i) os << ",";
      os << q(disabled_nodes[i]);
    }
    os << "],\"warnings\":[";
    for (size_t i = 0; i < warnings.size(); ++i) {
      if (i) os << ",";
      os << "{\"code\":" << q(warnings[i].code) << ",\"operation\":" << q(warnings[i].operation)
         << ",\"message\":" << q(warnings[i].message) << "}";
    }
    os << "]}";
    return ok_json(os.str());
  }

  return fail(RpcError::Internal, "INTERNAL: method not wired");
}

// ---------------------------------------------------------------------------
// Public StudioKernel API
// ---------------------------------------------------------------------------
StudioKernel::StudioKernel() : impl_(std::make_unique<Impl>()) {}
StudioKernel::~StudioKernel() = default;

bool StudioKernel::init(const std::string& metallib_path, const std::string& store_dir, std::string& err) {
  err.clear();
  if (!impl_) return false;
  impl_->device = MTLCreateSystemDefaultDevice();
  if (!impl_->device) {
    err = "METAL_INIT_FAILED: no Metal device available";
    return false;
  }
  impl_->queue = [impl_->device newCommandQueue];
  if (!impl_->queue) {
    err = "METAL_INIT_FAILED: cannot create a command queue";
    return false;
  }
  impl_->metallib = bt::resolve_metallib_path(metallib_path);
  impl_->store_dir = store_dir.empty() ? std::string("./studio-store") : store_dir;
  std::error_code ec;
  fs::create_directories(impl_->store_dir, ec);
  if (ec) {
    err = "STORE_FAILURE: cannot create store dir: " + ec.message();
    return false;
  }
  return true;
}

bool StudioKernel::initialized() const { return impl_ && impl_->device && impl_->queue; }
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
void* StudioKernel::mtl_device() const {
  return (impl_ && impl_->device) ? (__bridge void*)impl_->device : nullptr;
}
void* StudioKernel::mtl_queue() const {
  return (impl_ && impl_->queue) ? (__bridge void*)impl_->queue : nullptr;
}

RpcResponse StudioKernel::handle(const std::string& req_json) {
  RpcResponse r;
  if (!impl_ || !impl_->device) {
    r.ok = false;
    r.error = RpcError::Internal;
    r.error_message = "INTERNAL: kernel not initialized";
    r.result_json = impl_ ? impl_->error_json(r.error, r.error_message, "null", {}) : "null";
    return r;
  }
  std::lock_guard<std::mutex> lk(impl_->mu);
  NSError* jerr = nil;
  id parsed = [NSJSONSerialization JSONObjectWithData:
                                     [NSData dataWithBytes:req_json.data() length:req_json.size()]
                                                 options:0
                                                   error:&jerr];
  if (!parsed || ![parsed isKindOfClass:[NSDictionary class]]) {
    r.ok = false;
    r.error = RpcError::InvalidParam;
    r.error_message = "INVALID_PARAM: request is not a JSON object";
    r.result_json = impl_->error_json(r.error, r.error_message, "null",
                                     {"send a JSON-RPC 2.0 object {\"method\":..., \"params\":{...}}"});
    return r;
  }
  return impl_->handle_impl((NSDictionary*)parsed);
}

std::string StudioKernel::dispatch_rpc(const std::string& req_json) {
  const RpcResponse r = handle(req_json);
  if (r.is_notification) return std::string();
  return r.result_json;
}

std::string StudioKernel::dispatch_method(const std::string& method, const std::string& params_json,
                                         const std::string& id_json) {
  if (!impl_ || !impl_->device) {
    return impl_ ? impl_->error_json(RpcError::Internal, "INTERNAL: kernel not initialized", id_json, {})
                 : std::string("null");
  }
  std::lock_guard<std::mutex> lk(impl_->mu);
  NSDictionary* params = nil;
  if (!params_json.empty() && params_json != "null") {
    NSError* jerr = nil;
    id parsed = [NSJSONSerialization JSONObjectWithData:
                                       [NSData dataWithBytes:params_json.data() length:params_json.size()]
                                                   options:0
                                                     error:&jerr];
    if (parsed && [parsed isKindOfClass:[NSDictionary class]]) params = (NSDictionary*)parsed;
  }
  return impl_->call_method(method, params, id_json);
}

bool StudioKernel::render_to_texture(const std::string& doc_id, const std::string& ref_or_commit,
                                    void* mtl_texture, const ViewOptions& view, PipeStats& out_stats,
                                    std::string& err) {
  if (!impl_ || !impl_->device || !mtl_texture) {
    err = "RENDER_FAILED: kernel not initialized or no drawable texture";
    return false;
  }
  std::lock_guard<std::mutex> lk(impl_->mu);
  RpcError code = RpcError::Ok;
  Impl::DocState* d = impl_->doc(doc_id, code, err);
  if (!d) return false;
  std::string commit, ghash;
  if (!impl_->resolve_ref(*d, ref_or_commit, std::string(), commit, ghash, code, err)) return false;
  GradeGraph g;
  if (!d->store->graph_of_commit(commit, g, ghash, err)) return false;
  if (!impl_->attach_source(*d, code, err)) return false;

  GradeGraph graded = g;
  impl_->fill_source(*d, graded);

  bt::PipeState state;
  std::string lerr;
  if (!lower_graph_to_pipestate(graded, fs::path(d->raw_path).parent_path().string(), d->info, state, lerr)) {
    err = lerr;
    return false;
  }
  state.enable_fusion = true;
  // Display-only options: applied to this drawable render ONLY.
  state.colorout.edr_linear = view.edr;
  state.colorout.clipping_zebras = view.zebras;
  if (view.soft_proof) {
    OutputColorSpace cs = OutputColorSpace::SRGB;
    bool p3 = false;
    if (!view.soft_proof_profile.empty()) parse_color_space(view.soft_proof_profile, cs, p3);
    state.colorout.color_space = cs;
    state.colorout.display_p3 = p3;
  }
  id<MTLTexture> tex = (__bridge id<MTLTexture>)mtl_texture;
  impl_->last_rendered_doc = d->doc_id;
  return d->engine->render_to_drawable(state, tex, out_stats, err);
}

bool StudioKernel::render_original_to_texture(const std::string& doc_id, void* mtl_texture,
                                             const ViewOptions& view, PipeStats& out_stats,
                                             std::string& err) {
  if (!impl_ || !impl_->device || !mtl_texture) {
    err = "RENDER_FAILED: kernel not initialized or no drawable texture";
    return false;
  }
  std::lock_guard<std::mutex> lk(impl_->mu);
  RpcError code = RpcError::Ok;
  Impl::DocState* d = impl_->doc(doc_id, code, err);
  if (!d) return false;
  // The baseline is always derived from the checked-out branch head, so a
  // hold-to-compare / split wipe can never show a different geometry than the
  // graded view it is being compared against.
  std::string commit, ghash;
  if (!impl_->resolve_ref(*d, std::string(), std::string(), commit, ghash, code, err)) return false;
  GradeGraph head;
  if (!d->store->graph_of_commit(commit, head, ghash, err)) return false;
  if (!impl_->attach_source(*d, code, err)) return false;

  // Camera-normal baseline: keep the shot geometry (an explicit flip node if the
  // photographer rotated the frame; otherwise the default AUTO flip applies the
  // EXIF orientation), replace the grade with a neutral 0 EV exposure + AgX.
  GradeGraph neutral = impl_->neutral_base_graph(*d, head);

  bt::PipeState state;
  std::string lerr;
  if (!lower_graph_to_pipestate(neutral, fs::path(d->raw_path).parent_path().string(), d->info, state,
                               lerr)) {
    err = lerr;
    return false;
  }
  state.enable_fusion = true;
  // Display-only options: identical treatment to the graded drawable render.
  state.colorout.edr_linear = view.edr;
  state.colorout.clipping_zebras = view.zebras;
  if (view.soft_proof) {
    OutputColorSpace cs = OutputColorSpace::SRGB;
    bool p3 = false;
    if (!view.soft_proof_profile.empty()) parse_color_space(view.soft_proof_profile, cs, p3);
    state.colorout.color_space = cs;
    state.colorout.display_p3 = p3;
  }
  id<MTLTexture> tex = (__bridge id<MTLTexture>)mtl_texture;
  impl_->last_rendered_doc = d->doc_id;
  return d->engine->render_to_drawable(state, tex, out_stats, err);
}

bool StudioKernel::copy_scopes_histogram(uint32_t out_hist1024[1024]) {
  if (!impl_ || !out_hist1024) return false;
  std::lock_guard<std::mutex> lk(impl_->mu);
  auto it = impl_->docs.find(impl_->last_rendered_doc);
  if (it == impl_->docs.end() || !it->second->engine) return false;
  return it->second->engine->copy_scopes_histogram(out_hist1024);
}

std::string StudioKernel::describe_json() const {
  if (!impl_ || !impl_->device) return "{}";
  std::lock_guard<std::mutex> lk(impl_->mu);
  std::ostringstream os;
  os << "{\"kernel\":\"blazingtable-studio\",\"version\":" << q(kKernelVersion)
     << ",\"store\":" << q(impl_->store_dir)
     << ",\"gpu\":" << q(impl_->device ? [[impl_->device name] UTF8String] : "none")
     // The op/param catalog is the engine catalog itself (see
     // core/xmp_codec.h): identical bytes to `blazingtable-cli --print-schema`'s
     // x-blazingtable-ops, so Studio and the CLI can never disagree again.
     << ",\"op_count\":" << engine_op_catalog().size()
     << ",\"ops\":" << engine_op_catalog_json()
     << ",\"mask\":" << engine_mask_schema_json()
     << ",\"multi_instance_ops\":[";
  bool first_inst = true;
  for (const auto& op : engine_multi_instance_ops()) {
    os << (first_inst ? "" : ",") << q(op);
    first_inst = false;
  }
  os << "],\"studio_ops\":[\"studio_note\"]"
     << ",\"schema_source\":\"blazingtable-cli --print-schema x-blazingtable-ops\""
     << ",\"methods\":" << impl_->describe_methods_json()
     << ",\"tools\":" << studio_tools_json() << "}";
  return os.str();
}

std::string StudioKernel::tools_json() const { return studio_tools_json(); }

// MCP tool catalogue: one Tool per Studio Kernel method, with an input schema
// generated from the same field table the dispatcher validates against, so the
// agent-facing contract can never drift from the implementation.
std::string studio_tools_json() {
  struct ToolDesc { const char* name; const char* title; const char* desc; };
  static const ToolDesc kTools[] = {
      {"studio.describe", "Describe the kernel", "Lists every Studio Kernel method, its accepted fields and the GPU/store identity."},
      {"studio.status", "Kernel status", "Reports version, GPU, store, decode_count and every open document."},
      {"doc.open", "Open a document", "Attaches a RAW/RGB source to a document and decodes it once into the shared zero-copy cache."},
      {"doc.close", "Close a document", "Releases the document and its unreferenced decoded source."},
      {"doc.get", "Get a document revision", "Returns the graph, actor and provenance of a branch head or commit."},
      {"doc.log", "Read the reflog", "Lists the undo/redo/branch reflog entries for a branch, newest first."},
      {"doc.diff", "Diff two revisions", "Reports the changed operations and graph hashes between two commits."},
      {"branch.create", "Create a branch", "Creates a named branch pointer from a commit (no pixel work, no re-decode)."},
      {"branch.list", "List branches", "Lists every branch with its head commit and which one is checked out."},
      {"branch.checkout", "Check out a branch", "Moves HEAD to an existing branch."},
      {"branch.delete", "Delete a branch", "Removes a branch ref (refuses to delete the checked out branch)."},
      {"grade.apply", "Apply a grade", "Commits a declarative ops list with expect_head compare-and-swap and AI Edit Ledger provenance."},
      {"grade.validate", "Validate a grade", "Checks a graph lowers to the Metal pipeline and whether .xmp can represent it losslessly."},
      {"grade.undo", "Undo", "Steps the branch head back one reflog entry."},
      {"grade.redo", "Redo", "Steps the branch head forward one reflog entry."},
      {"render", "Render a commit", "Renders a commit and returns render_key, pixels_sha256, file_sha256 and the audit counters."},
      {"render.compare", "Compare two revisions", "Renders two commits with identical output specs and reports whether pixels are bit-identical."},
      {"ledger.list", "List the AI Edit Ledger", "Returns the hash-chained ledger entries for the document."},
      {"ledger.verify", "Verify the ledger", "Recomputes the ledger hash chain and reports tampering."},
      {"xmp.import", "Import an .xmp sidecar", "Imports a darktable .xmp as a commit on the branch."},
      {"xmp.export", "Export an .xmp sidecar", "Exports a commit to darktable .xmp, refusing lossy exports unless allow_lossy is set."},
      {"doc.inspect", "Inspect a revision", "Returns source EXIF, the committed graph and quantitative render telemetry (p01-p99 luma, clip %, sharpness, noise, NaN/Inf audit) without writing a file."},
      {"grade.patch", "Patch a grade", "Applies an ordered add_instance/remove/enable/disable/set patch list in one expect_head compare-and-swap commit with AI Edit Ledger provenance."},
      {"style.apply", "Apply a darktable style", "Replays a .dtstyle file as one commit on the branch (same reader as `blazingtable-cli --style`)."},
      {"batch.apply", "Batch apply a style", "Applies a style or an ops list to many sources, rendering each to out_dir with transient documents; never writes into the source RAW directory."},
      {"shoot.cull", "Cull a shoot", "Read-only parallel Apple Vision + Metal culling of a directory: focus, faces, eyes-open, exposure and a ranked JSON."},
  };
  std::ostringstream os;
  os << "[";
  bool first = true;
  for (const auto& t : kTools) {
    if (!first) os << ",";
    first = false;
    os << "{\"name\":" << q(t.name) << ",\"title\":" << q(t.title)
       << ",\"description\":" << q(t.desc)
       << ",\"inputSchema\":{\"type\":\"object\",\"properties\":{";
    const auto fs = method_fields(t.name);
    bool ffirst = true;
    for (const char* f : fs) {
      if (!ffirst) os << ",";
      ffirst = false;
      const std::string ft = arg_type_name(t.name, f);
      if (ft.rfind("object", 0) == 0) {
        os << q(f) << ":{\"type\":\"object\"}";
      } else if (ft.rfind("array", 0) == 0) {
        os << q(f) << ":{\"type\":\"array\"}";
      } else if (ft.rfind("boolean", 0) == 0) {
        os << q(f) << ":{\"type\":\"boolean\"}";
      } else if (ft.rfind("integer", 0) == 0) {
        os << q(f) << ":{\"type\":\"integer\"}";
      } else {
        os << q(f) << ":{\"type\":\"string\"}";
      }
    }
    os << "},\"additionalProperties\":false,\"required\":[";
    const std::string n = t.name;
    std::string req;
    if (n == "doc.open" || n == "shoot.cull") req = "\"path\"";
    else if (n == "branch.create" || n == "branch.checkout" || n == "branch.delete") req = "\"name\"";
    else if (n == "grade.apply") req = "\"ops\",\"expect_head\"";
    else if (n == "grade.patch") req = "\"patches\",\"expect_head\"";
    else if (n == "style.apply") req = "\"style\",\"expect_head\"";
    else if (n == "batch.apply") req = "\"paths\"";
    else if (n == "doc.diff") req = "\"from\",\"to\"";
    else if (n == "render.compare") req = "\"a\",\"b\"";
    else if (n == "xmp.import") req = "\"path\"";
    os << req << "]}}";
  }
  os << "]";
  return os.str();
}

}  // namespace studio
}  // namespace bt
