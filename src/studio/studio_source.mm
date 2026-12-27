/// Studio Kernel split — source telemetry, metadata probes and the decoded-source
/// cache/document lifecycle (open, attach, LRU evict, close).

#include "studio/studio_kernel_internal.h"

#import <ImageIO/ImageIO.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <filesystem>
#include <limits>
#include <map>
#include <sstream>
#include <string>
#include <vector>

namespace bt {
namespace studio {

namespace detail {

/// Output telemetry (doc.inspect / render include_metrics)
//
/// The readback is stride-sampled so a 60+ MP export costs ~8 MB of scratch, not
/// a full-resolution float copy: percentiles, clipping, focus and a robust noise
/// estimate need statistics, not every pixel.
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

  /// 4-neighbor Laplacian on the sampled luma grid: RMS gives a normalized focus
  /// score, the median of |response| gives a robust white-noise sigma estimate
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

/// Cheap metadata probes / path guards

/// Metadata-only ImageIO read (never decodes pixels), so probing 100 RAWs costs
/// a few milliseconds per file and no sensor-sized allocations.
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

}  // namespace detail

/// Source cache + document plumbing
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
    /// Cache invalidation: the file on disk is authoritative. If any identity
    /// field moved (dev/ino/size/mtime) the decoded buffer is stale, so drop it
    /// and re-hash + re-decode below instead of rendering yesterday's pixels.
    if (same_stamp(it->second.stamp, stamp)) {
      it->second.last_used_tick = ++eviction_tick;  // LRU touch
      return &it->second;
    }
    release_source(key, /*count_eviction=*/false);
  }

  /// Stream the hash (64 KiB chunks): constant memory for a 60+ MP RAW.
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
  /// Bounded LRU: a decode that pushes the cache over its configured budget drops
  /// the least-recently-used OTHER sources right now, so Unified-Memory pressure
  /// never accumulates between requests.
  enforce_cache_limits(key);
  return out;
}

uint64_t StudioKernel::Impl::cache_bytes() const {
  uint64_t total = 0;
  for (const auto& entry : sources) total += [entry.second.raw.raw_buffer length];
  return total;
}

/// Evicts one decoded source: every document still holding it has its MetalEngine
/// detached first, so the zero-copy MTLBuffer and every MTLTexture derived from it
/// are actually released (not just dropped from the cache map). A later
/// render/open of that document transparently re-decodes via attach_source().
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
  /// The file on disk is authoritative. ensure_source() re-validates the cached
  /// decode (dev/ino/size/mtime) and, when the source was rewritten between two
  /// requests, erases the stale entry and re-inserts it. That erase invalidates
  /// any iterator into `sources`, so this function must work from the pointer
  /// ensure_source() returns — never from a cached iterator — or a re-decode
  /// would leave `d` pointing at freed memory.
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

/// Opens (or re-attaches) a document. This is the ONE open path: doc.open, the
/// transient targets of batch.apply and any internal caller share it, so cache
/// limits, store init and source attach behave identically everywhere.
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
  /// B12: report whether the decoded source was actually evicted, plus the
  /// post-close cache/Metal footprint, instead of a blind "closed": true.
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

}  // namespace studio
}  // namespace bt
