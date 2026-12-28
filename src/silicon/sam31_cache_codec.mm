#import <CoreML/CoreML.h>
#import <Foundation/Foundation.h>

#include "silicon/sam31_internal.h"

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <utility>
#include <vector>
#include <zlib.h>

namespace bt {
namespace sam31_detail {

namespace {

struct Digest128 {
  uint64_t hi = 14695981039346656037ull;
  uint64_t lo = 0x9e3779b97f4a7c15ull;

  void mix_bytes(const void* data, size_t len) {
    const uint8_t* p = static_cast<const uint8_t*>(data);
    for (size_t i = 0; i < len; ++i) {
      hi ^= uint64_t(p[i]);
      hi *= 1099511628211ull;
      lo ^= uint64_t(p[i]) + 0x517cc1b727220a95ull;
      lo *= 0xbf58476d1ce4e5b9ull;
    }
  }

  void mix_u64(uint64_t v) { mix_bytes(&v, sizeof(v)); }

  void mix_str(const std::string& s) {
    mix_u64(uint64_t(s.size()));
    mix_bytes(s.data(), s.size());
  }
};

std::filesystem::path resolve_sam31_text_cache_dir() {
  namespace fs = std::filesystem;
  const char* home = std::getenv("HOME");
  if (home && home[0] != '\0') {
    return fs::path(home) / ".local" / "share" / "blazingtable" / "cache" / "sam31_text_v1";
  }
  const char* tmpdir = std::getenv("TMPDIR");
  if (tmpdir && tmpdir[0] != '\0') {
    return fs::path(tmpdir) / "blazingtable_sam31_text_v1";
  }
  return fs::temp_directory_path() / "blazingtable_sam31_text_v1";
}

void mix_file_meta(Digest128& d, const std::filesystem::path& p) {
  namespace fs = std::filesystem;
  std::error_code ec;
  d.mix_str(p.filename().string());
  if (!fs::exists(p, ec)) {
    d.mix_u64(0);
    return;
  }
  d.mix_u64(1);
  if (fs::is_regular_file(p, ec)) {
    const auto sz = fs::file_size(p, ec);
    d.mix_u64(ec ? 0ull : uint64_t(sz));
  }
  const auto mt = fs::last_write_time(p, ec);
  d.mix_u64(ec ? 0ull : uint64_t(mt.time_since_epoch().count()));
}

}  // namespace

void compute_text_encoder_sig_digest(const Sam31ModelPaths& paths, uint64_t& out_hi, uint64_t& out_lo) {
  namespace fs = std::filesystem;
  Digest128 d;
  d.mix_str("sam31_text_v1");
  d.mix_str(paths.text_encoder_mlmodelc);
  d.mix_str(paths.bpe_vocab_gz);
  const fs::path te(paths.text_encoder_mlmodelc);
  mix_file_meta(d, te / "coremldata.bin");
  mix_file_meta(d, te / "model.espresso.net");
  mix_file_meta(d, te / "weights" / "weight.bin");
  mix_file_meta(d, te / "Data" / "com.apple.CoreML" / "weights" / "weight.bin");
  mix_file_meta(d, fs::path(paths.bpe_vocab_gz));
  out_hi = d.hi;
  out_lo = d.lo;
}

void ensure_text_encoder_sig(const Sam31ModelPaths& paths, Sam31TextSigCache& cache,
                             uint64_t& out_hi, uint64_t& out_lo) {
  if (cache.valid && cache.text_encoder_path == paths.text_encoder_mlmodelc &&
      cache.bpe_vocab_path == paths.bpe_vocab_gz) {
    out_hi = cache.hi;
    out_lo = cache.lo;
    return;
  }
  compute_text_encoder_sig_digest(paths, cache.hi, cache.lo);
  cache.text_encoder_path = paths.text_encoder_mlmodelc;
  cache.bpe_vocab_path = paths.bpe_vocab_gz;
  cache.valid = true;
  out_hi = cache.hi;
  out_lo = cache.lo;
}

namespace {

std::filesystem::path text_cache_file_path(uint64_t w_hi, uint64_t w_lo, const std::string& prompt) {
  Digest128 d;
  d.mix_u64(w_hi);
  d.mix_u64(w_lo);
  d.mix_str(prompt);
  char buf[48];
  std::snprintf(buf, sizeof(buf), "%016llx_%016llx.bttxt",
                static_cast<unsigned long long>(d.hi),
                static_cast<unsigned long long>(d.lo));
  return resolve_sam31_text_cache_dir() / buf;
}

size_t ml_dtype_elem_size(MLMultiArrayDataType dt) {
  switch (dt) {
    case MLMultiArrayDataTypeFloat16: return 2;
    case MLMultiArrayDataTypeFloat32: return 4;
    case MLMultiArrayDataTypeInt32: return 4;
    default: return 0;
  }
}

bool pack_multiarray_contiguous(MLMultiArray* arr,
                                std::vector<uint8_t>& out_bytes,
                                uint32_t& out_rank,
                                uint32_t out_dims[8],
                                int32_t& out_dtype) {
  if (!arr || arr.shape.count == 0 || arr.shape.count > 8 || arr.strides.count != arr.shape.count) {
    return false;
  }
  const size_t elem_sz = ml_dtype_elem_size(arr.dataType);
  if (elem_sz == 0) return false;

  out_rank = uint32_t(arr.shape.count);
  out_dtype = int32_t(arr.dataType);
  std::fill(out_dims, out_dims + 8, 0u);
  size_t total_elems = 1;
  bool row_major_contig = true;
  NSInteger expected_stride = 1;
  for (int d = int(out_rank) - 1; d >= 0; --d) {
    const NSInteger dim = arr.shape[d].integerValue;
    const NSInteger st = arr.strides[d].integerValue;
    if (dim <= 0) return false;
    out_dims[d] = uint32_t(dim);
    total_elems *= size_t(dim);
    if (st != expected_stride) row_major_contig = false;
    expected_stride *= dim;
  }

  out_bytes.resize(total_elems * elem_sz);
  const uint8_t* src = static_cast<const uint8_t*>(arr.dataPointer);
  if (row_major_contig) {
    std::memcpy(out_bytes.data(), src, out_bytes.size());
    return true;
  }

  std::array<NSInteger, 8> idx{};
  for (size_t e = 0; e < total_elems; ++e) {
    NSInteger off = 0;
    for (uint32_t d = 0; d < out_rank; ++d) {
      off += idx[d] * arr.strides[d].integerValue;
    }
    std::memcpy(out_bytes.data() + e * elem_sz, src + off * NSInteger(elem_sz), elem_sz);
    for (int d = int(out_rank) - 1; d >= 0; --d) {
      if (++idx[d] < NSInteger(out_dims[d])) break;
      idx[d] = 0;
    }
  }
  return true;
}

MLMultiArray* unpack_multiarray_from_bytes(uint32_t rank,
                                           const uint32_t dims[8],
                                           int32_t dtype_i,
                                           const uint8_t* bytes,
                                           size_t byte_len) {
  if (rank == 0 || rank > 8) return nil;
  const auto dt = static_cast<MLMultiArrayDataType>(dtype_i);
  const size_t elem_sz = ml_dtype_elem_size(dt);
  if (elem_sz == 0) return nil;

  NSMutableArray<NSNumber*>* shape = [NSMutableArray arrayWithCapacity:rank];
  size_t total_elems = 1;
  for (uint32_t d = 0; d < rank; ++d) {
    if (dims[d] == 0) return nil;
    if (total_elems > SIZE_MAX / size_t(dims[d])) return nil;
    total_elems *= size_t(dims[d]);
    [shape addObject:@(dims[d])];
  }
  if (total_elems > SIZE_MAX / elem_sz || total_elems * elem_sz != byte_len) return nil;

  NSError* nserr = nil;
  MLMultiArray* arr = [[MLMultiArray alloc] initWithShape:shape dataType:dt error:&nserr];
  if (!arr || nserr || arr.strides.count != rank) return nil;

  bool row_major_contig = true;
  NSInteger expected_stride = 1;
  for (int d = int(rank) - 1; d >= 0; --d) {
    if (arr.strides[d].integerValue != expected_stride) {
      row_major_contig = false;
      break;
    }
    expected_stride *= NSInteger(dims[d]);
  }

  uint8_t* dst = static_cast<uint8_t*>(arr.dataPointer);
  if (row_major_contig) {
    std::memcpy(dst, bytes, byte_len);
    return arr;
  }

  std::array<NSInteger, 8> idx{};
  for (size_t e = 0; e < total_elems; ++e) {
    NSInteger off = 0;
    for (uint32_t d = 0; d < rank; ++d) {
      off += idx[d] * arr.strides[d].integerValue;
    }
    std::memcpy(dst + off * NSInteger(elem_sz), bytes + e * elem_sz, elem_sz);
    for (int d = int(rank) - 1; d >= 0; --d) {
      if (++idx[d] < NSInteger(dims[d])) break;
      idx[d] = 0;
    }
  }
  return arr;
}

void append_le_u32(std::vector<uint8_t>& out, uint32_t v) {
  out.push_back(uint8_t(v & 0xFF));
  out.push_back(uint8_t((v >> 8) & 0xFF));
  out.push_back(uint8_t((v >> 16) & 0xFF));
  out.push_back(uint8_t((v >> 24) & 0xFF));
}

void append_le_u64(std::vector<uint8_t>& out, uint64_t v) {
  for (int i = 0; i < 8; ++i) out.push_back(uint8_t((v >> (i * 8)) & 0xFF));
}

bool read_le_u32(const uint8_t* p, size_t avail, size_t& off, uint32_t& out) {
  if (avail < off + 4) return false;
  out = uint32_t(p[off]) | (uint32_t(p[off + 1]) << 8) | (uint32_t(p[off + 2]) << 16) |
        (uint32_t(p[off + 3]) << 24);
  off += 4;
  return true;
}

bool read_le_u64(const uint8_t* p, size_t avail, size_t& off, uint64_t& out) {
  if (avail < off + 8) return false;
  uint64_t v = 0;
  for (int i = 0; i < 8; ++i) v |= uint64_t(p[off + i]) << (i * 8);
  off += 8;
  out = v;
  return true;
}

#pragma pack(push, 1)
struct Sam31TextCacheHeader {
  char magic[8];
  uint32_t version;
  uint32_t prompt_len;
  uint64_t weights_hi;
  uint64_t weights_lo;
  uint32_t tf_rank;
  uint32_t tf_dims[8];
  int32_t tf_dtype;
  uint32_t tf_bytes;
  uint32_t tm_rank;
  uint32_t tm_dims[8];
  int32_t tm_dtype;
  uint32_t tm_bytes;
};
#pragma pack(pop)

}  // namespace

std::string compute_feature_encoder_version(const std::string& mlmodelc_path, const char* tag) {
  namespace fs = std::filesystem;
  Digest128 d;
  d.mix_str("btcache_encoder_v1");
  d.mix_str(tag ? tag : "");
  d.mix_str(mlmodelc_path);
  const fs::path p(mlmodelc_path);
  mix_file_meta(d, p / "coremldata.bin");
  mix_file_meta(d, p / "model.espresso.net");
  mix_file_meta(d, p / "weights" / "weight.bin");
  mix_file_meta(d, p / "Data" / "com.apple.CoreML" / "weights" / "weight.bin");
  char buf[40];
  std::snprintf(buf, sizeof(buf), "%016llx%016llx",
                static_cast<unsigned long long>(d.hi),
                static_cast<unsigned long long>(d.lo));
  return std::string(buf);
}

bool serialize_tensor_records(const std::vector<std::pair<std::string, MLMultiArray*>>& tensors,
                              std::vector<uint8_t>& out) {
  out.clear();
  static const char kMagic[8] = {'B', 'T', 'F', 'T', 'N', 'S', '1', '\0'};
  out.insert(out.end(), kMagic, kMagic + 8);
  append_le_u32(out, uint32_t(tensors.size()));
  for (const auto& kv : tensors) {
    if (!kv.second || kv.first.empty() || kv.first.size() > 15) return false;
    std::vector<uint8_t> bytes;
    uint32_t rank = 0;
    uint32_t dims[8]{};
    int32_t dtype = 0;
    if (!pack_multiarray_contiguous(kv.second, bytes, rank, dims, dtype)) return false;
    if (rank == 0 || rank > 8 || bytes.empty()) return false;
    char namebuf[16]{};
    std::memcpy(namebuf, kv.first.data(), kv.first.size());
    out.insert(out.end(), namebuf, namebuf + 16);
    append_le_u32(out, rank);
    for (uint32_t d = 0; d < 8; ++d) append_le_u32(out, dims[d]);
    append_le_u32(out, uint32_t(dtype));
    append_le_u64(out, uint64_t(bytes.size()));
    out.insert(out.end(), bytes.begin(), bytes.end());
  }
  return true;
}

bool parse_tensor_record_views(const uint8_t* payload,
                               size_t payload_len,
                               std::vector<CachedTensorRecordView>& recs) {
  recs.clear();
  if (!payload || payload_len < 12 || std::memcmp(payload, "BTFTNS1\0", 8) != 0) return false;
  size_t off = 8;
  uint32_t count = 0;
  if (!read_le_u32(payload, payload_len, off, count) || count == 0 || count > 16) return false;
  recs.resize(count);
  for (auto& rec : recs) {
    if (payload_len - off < 64) return false;
    char namebuf[16]{};
    std::memcpy(namebuf, payload + off, 16);
    off += 16;
    rec.name.assign(namebuf, strnlen(namebuf, 16));
    if (rec.name.empty()) return false;
    if (!read_le_u32(payload, payload_len, off, rec.rank) || rec.rank == 0 || rec.rank > 8) return false;
    for (uint32_t d = 0; d < 8; ++d) {
      if (!read_le_u32(payload, payload_len, off, rec.dims[d])) return false;
    }
    uint32_t dtype_u32 = 0;
    if (!read_le_u32(payload, payload_len, off, dtype_u32)) return false;
    rec.dtype = int32_t(dtype_u32);
    uint64_t len = 0;
    if (!read_le_u64(payload, payload_len, off, len) || len == 0 || len > payload_len - off) return false;
    // SAFETY: the shape and dtype must agree with byte_len and the record data must be
    // SAFETY: element-aligned, so CoreML only ever receives a pointer this parser proved
    // SAFETY: to be fully inside the payload; anything else fails closed here.
    const size_t elem_sz = ml_dtype_elem_size(static_cast<MLMultiArrayDataType>(rec.dtype));
    if (elem_sz == 0) return false;
    size_t total_elems = 1;
    for (uint32_t d = 0; d < rec.rank; ++d) {
      if (rec.dims[d] == 0 || total_elems > SIZE_MAX / size_t(rec.dims[d])) return false;
      total_elems *= size_t(rec.dims[d]);
    }
    if (total_elems > SIZE_MAX / elem_sz || total_elems * elem_sz != size_t(len)) return false;
    const uint8_t* data = payload + off;
    if (reinterpret_cast<uintptr_t>(data) % elem_sz != 0) return false;
    rec.data = data;
    rec.byte_len = size_t(len);
    off += size_t(len);
  }
  return off == payload_len;
}

MLMultiArray* multiarray_from_record_view(const CachedTensorRecordView& rec,
                                          std::shared_ptr<MappedEntry> owner) {
  if (rec.rank == 0 || rec.rank > 8 || rec.data == nullptr || rec.byte_len == 0) return nil;
  const auto dt = static_cast<MLMultiArrayDataType>(rec.dtype);
  const size_t elem_sz = ml_dtype_elem_size(dt);
  if (elem_sz == 0) return nil;

  uint64_t strides_elems[8]{};
  uint64_t total_elems = 1;
  for (int d = int(rec.rank) - 1; d >= 0; --d) {
    if (rec.dims[d] == 0) return nil;
    strides_elems[d] = total_elems;
    total_elems *= uint64_t(rec.dims[d]);
  }
  if (total_elems > SIZE_MAX / elem_sz || size_t(total_elems) * elem_sz != rec.byte_len) return nil;

  NSMutableArray<NSNumber*>* shape = [NSMutableArray arrayWithCapacity:rec.rank];
  NSMutableArray<NSNumber*>* strides = [NSMutableArray arrayWithCapacity:rec.rank];
  for (uint32_t d = 0; d < rec.rank; ++d) {
    [shape addObject:@(rec.dims[d])];
    [strides addObject:@(strides_elems[d])];
  }
  NSError* nserr = nil;
  // SAFETY: the array points straight at the payload bytes and the block captures the
  // SAFETY: payload owner by value, so the page-aligned mmap (or the owned decode) stays
  // SAFETY: alive for the exact lifetime of the MLMultiArray and is unmapped with it.
  MLMultiArray* arr = [[MLMultiArray alloc] initWithDataPointer:const_cast<uint8_t*>(rec.data)
                                                           shape:shape
                                                        dataType:dt
                                                         strides:strides
                                                     deallocator:^(void* bytes) {
                                                       (void)bytes;
                                                       (void)owner;
                                                     }
                                                           error:&nserr];
  if (!arr || nserr) return nil;
  return arr;
}

bool apply_birefnet_mask_array(MLMultiArray* mask_arr,
                               std::vector<float>& out_1024,
                               PostProcScratch& scratch,
                               std::string& err) {
  if (!mask_arr || mask_arr.shape.count < 4 || mask_arr.strides.count < 4 ||
      mask_arr.shape[2].integerValue < NSInteger(kBiRefSize) ||
      mask_arr.shape[3].integerValue < NSInteger(kBiRefSize)) {
    err = "BiRefNet v2 returned invalid 'mask' tensor rank/shape";
    return false;
  }
  out_1024.resize(size_t(kBiRefSize) * kBiRefSize);
  const NSInteger sy = mask_arr.strides[2].integerValue;
  const NSInteger sx = mask_arr.strides[3].integerValue;
  float min_v = 1e9f, max_v = -1e9f;
  if (mask_arr.dataType == MLMultiArrayDataTypeFloat16) {
    const __fp16* base = static_cast<const __fp16*>(mask_arr.dataPointer);
    for (uint32_t y = 0; y < kBiRefSize; ++y) {
      const __fp16* row = base + NSInteger(y) * sy;
      float* dst = out_1024.data() + size_t(y) * kBiRefSize;
      for (uint32_t x = 0; x < kBiRefSize; ++x) {
        const float v = float(row[NSInteger(x) * sx]);
        dst[x] = v;
        if (v < min_v) min_v = v;
        if (v > max_v) max_v = v;
      }
    }
  } else {
    const float* base = static_cast<const float*>(mask_arr.dataPointer);
    for (uint32_t y = 0; y < kBiRefSize; ++y) {
      const float* row = base + NSInteger(y) * sy;
      float* dst = out_1024.data() + size_t(y) * kBiRefSize;
      for (uint32_t x = 0; x < kBiRefSize; ++x) {
        const float v = row[NSInteger(x) * sx];
        dst[x] = v;
        if (v < min_v) min_v = v;
        if (v > max_v) max_v = v;
      }
    }
  }
  const bool needs_sigmoid = (min_v < -0.01f || max_v > 1.01f);
  if (needs_sigmoid) {
    vectorized_fast_sigmoid_inplace(out_1024.data(), out_1024.size(), scratch.sig_neg, scratch.sig_exp);
  } else {
    for (float& v : out_1024) v = clamp01(v);
  }
  return true;
}

bool try_load_cached_text_from_disk(const Sam31ModelPaths& paths,
                                    const std::string& prompt,
                                    CachedText& out_ct,
                                    Sam31TextSigCache* sig_cache) {
  namespace fs = std::filesystem;
  uint64_t w_hi = 0, w_lo = 0;
  if (sig_cache) {
    ensure_text_encoder_sig(paths, *sig_cache, w_hi, w_lo);
  } else {
    compute_text_encoder_sig_digest(paths, w_hi, w_lo);
  }
  const fs::path fpath = text_cache_file_path(w_hi, w_lo, prompt);
  std::error_code ec;
  if (!fs::is_regular_file(fpath, ec)) return false;

  std::ifstream ifs(fpath, std::ios::binary);
  if (!ifs.is_open()) return false;
  Sam31TextCacheHeader hdr{};
  ifs.read(reinterpret_cast<char*>(&hdr), sizeof(hdr));
  if (!ifs.good()) return false;
  if (std::memcmp(hdr.magic, "BTTXTE01", 8) != 0 || hdr.version != 1u ||
      hdr.weights_hi != w_hi || hdr.weights_lo != w_lo ||
      hdr.prompt_len != prompt.size() ||
      hdr.tf_bytes == 0 || hdr.tf_bytes > 16u * 1024u * 1024u ||
      hdr.tm_bytes == 0 || hdr.tm_bytes > 1024u * 1024u) {
    return false;
  }

  std::string fprompt(hdr.prompt_len, '\0');
  std::vector<uint8_t> tf_bytes(hdr.tf_bytes);
  std::vector<uint8_t> tm_bytes(hdr.tm_bytes);
  uint32_t stored_crc = 0;
  if (!fprompt.empty()) ifs.read(fprompt.data(), std::streamsize(fprompt.size()));
  ifs.read(reinterpret_cast<char*>(tf_bytes.data()), std::streamsize(tf_bytes.size()));
  ifs.read(reinterpret_cast<char*>(tm_bytes.data()), std::streamsize(tm_bytes.size()));
  ifs.read(reinterpret_cast<char*>(&stored_crc), sizeof(stored_crc));
  if (!ifs.good() || fprompt != prompt) return false;

  uLong crc = crc32(0L, Z_NULL, 0);
  crc = crc32(crc, reinterpret_cast<const Bytef*>(&hdr), uInt(sizeof(hdr)));
  if (!fprompt.empty()) {
    crc = crc32(crc, reinterpret_cast<const Bytef*>(fprompt.data()), uInt(fprompt.size()));
  }
  crc = crc32(crc, reinterpret_cast<const Bytef*>(tf_bytes.data()), uInt(tf_bytes.size()));
  crc = crc32(crc, reinterpret_cast<const Bytef*>(tm_bytes.data()), uInt(tm_bytes.size()));
  if (uint32_t(crc) != stored_crc) return false;

  MLMultiArray* tf = unpack_multiarray_from_bytes(hdr.tf_rank, hdr.tf_dims, hdr.tf_dtype,
                                                  tf_bytes.data(), tf_bytes.size());
  MLMultiArray* tm = unpack_multiarray_from_bytes(hdr.tm_rank, hdr.tm_dims, hdr.tm_dtype,
                                                  tm_bytes.data(), tm_bytes.size());
  if (!tf || !tm) return false;
  out_ct.features = tf;
  out_ct.mask = tm;
  return true;
}

void save_cached_text_to_disk(const Sam31ModelPaths& paths,
                              const std::string& prompt,
                              MLMultiArray* tf,
                              MLMultiArray* tm_fp16,
                              Sam31TextSigCache* sig_cache) {
  namespace fs = std::filesystem;
  Sam31TextCacheHeader hdr{};
  std::memcpy(hdr.magic, "BTTXTE01", 8);
  hdr.version = 1u;
  hdr.prompt_len = uint32_t(prompt.size());
  if (sig_cache) {
    ensure_text_encoder_sig(paths, *sig_cache, hdr.weights_hi, hdr.weights_lo);
  } else {
    compute_text_encoder_sig_digest(paths, hdr.weights_hi, hdr.weights_lo);
  }

  std::vector<uint8_t> tf_bytes, tm_bytes;
  if (!pack_multiarray_contiguous(tf, tf_bytes, hdr.tf_rank, hdr.tf_dims, hdr.tf_dtype)) return;
  if (!pack_multiarray_contiguous(tm_fp16, tm_bytes, hdr.tm_rank, hdr.tm_dims, hdr.tm_dtype)) return;
  hdr.tf_bytes = uint32_t(tf_bytes.size());
  hdr.tm_bytes = uint32_t(tm_bytes.size());

  uLong crc = crc32(0L, Z_NULL, 0);
  crc = crc32(crc, reinterpret_cast<const Bytef*>(&hdr), uInt(sizeof(hdr)));
  if (!prompt.empty()) {
    crc = crc32(crc, reinterpret_cast<const Bytef*>(prompt.data()), uInt(prompt.size()));
  }
  crc = crc32(crc, reinterpret_cast<const Bytef*>(tf_bytes.data()), uInt(tf_bytes.size()));
  crc = crc32(crc, reinterpret_cast<const Bytef*>(tm_bytes.data()), uInt(tm_bytes.size()));
  const uint32_t final_crc = uint32_t(crc);

  const fs::path dst = text_cache_file_path(hdr.weights_hi, hdr.weights_lo, prompt);
  std::error_code ec;
  fs::create_directories(dst.parent_path(), ec);
  if (ec) return;

  const fs::path tmp = dst.string() + ".tmp." + std::to_string(long(::getpid()));
  {
    std::ofstream ofs(tmp, std::ios::binary | std::ios::trunc);
    if (!ofs.is_open()) return;
    ofs.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
    if (!prompt.empty()) ofs.write(prompt.data(), std::streamsize(prompt.size()));
    ofs.write(reinterpret_cast<const char*>(tf_bytes.data()), std::streamsize(tf_bytes.size()));
    ofs.write(reinterpret_cast<const char*>(tm_bytes.data()), std::streamsize(tm_bytes.size()));
    ofs.write(reinterpret_cast<const char*>(&final_crc), sizeof(final_crc));
    ofs.flush();
    if (!ofs.good()) {
      fs::remove(tmp, ec);
      return;
    }
  }
  fs::rename(tmp, dst, ec);
  if (ec) fs::remove(tmp, ec);
}

const std::vector<std::pair<std::string, float>>& fixed_prompts_for_mode(const std::string& mode) {
  static const std::vector<std::pair<std::string, float>> kEmpty{};
  static const std::vector<std::pair<std::string, float>> kSubject{{"person", 0.35f}};
  static const std::vector<std::pair<std::string, float>> kSky{{"sky", 0.35f}};
  static const std::vector<std::pair<std::string, float>> kSkin{
      {"face", 0.35f}, {"hand", 0.30f}, {"fingers", 0.32f}, {"skin", 0.42f},
      {"coat", 0.42f}, {"jacket", 0.42f}, {"collar", 0.40f}, {"glove", 0.30f}};
  static const std::vector<std::pair<std::string, float>> kHair{
      {"hair", 0.34f},
      {"beanie", 0.30f}, {"knit cap", 0.32f}, {"hat", 0.32f}, {"cap", 0.36f}, {"hood", 0.32f},
      {"face", 0.35f}, {"neck", 0.35f}, {"collar", 0.35f}, {"scarf", 0.35f}, {"coat", 0.35f}, {"jacket", 0.35f}};
  static const std::vector<std::pair<std::string, float>> kEyes{{"eye", 0.28f}};
  static const std::vector<std::pair<std::string, float>> kTeeth{{"teeth", 0.28f}};
  static const std::vector<std::pair<std::string, float>> kClothes{
      {"jacket", 0.35f}, {"coat", 0.35f}, {"shirt", 0.35f}, {"sweater", 0.35f},
      {"dress", 0.35f}, {"pants", 0.35f}, {"scarf", 0.35f},
      {"beanie", 0.30f}, {"knit cap", 0.32f}, {"hat", 0.38f}, {"cap", 0.38f},
      {"person", 0.32f}};
  if (mode == "subject" || mode == "background") return kSubject;
  if (mode == "sky") return kSky;
  if (mode == "skin") return kSkin;
  if (mode == "hair") return kHair;
  if (mode == "eyes") return kEyes;
  if (mode == "teeth") return kTeeth;
  if (mode == "clothes") return kClothes;
  return kEmpty;
}

}  // namespace sam31_detail
}  // namespace bt
