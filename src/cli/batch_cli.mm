// blazingtable batch — 3-stage async ring-buffered batch renderer.
//
//   blazingtable batch <input...> <output_dir> [flags]
//
// Overlaps simultaneously across the whole Apple SoC:
//   Stage 1: N-thread GCD RAW decode  -> zero-copy MTLStorageModeShared ring
//   Stage 2: 2 alternating lean MetalEngine async queues (zero GPU idle gaps)
//   Stage 3: N-thread Apple Media Engine (ImageIO hardware JPEG/HEIF) export
//
// Each input renders with its own `.btgrade` sidecar (auto-loaded from
// `<input>.btgrade`). Every grade is decoded and validated BEFORE any Metal
// initialisation, so a batch with one bad sidecar fails in microseconds and
// never writes a partially correct set of outputs.

#include "cli/cli.h"
#include "cli/cli_parse.h"
#include "cli/stdout_guard.h"

#include "core/btgrade_codec.h"
#include "core/module_catalog.h"
#include "core/raw_loader.h"
#include "core/sidecar_mode.h"
#include "core/xmp_sidecar.h"
#include "silicon/ai_residency.h"
#include "silicon/media_export.h"
#include "silicon/neural_denoise_sr.h"

// WHY: macOS runs the 3-stage ring pipeline on GCD with two lean MetalEngine lanes and reads
// WHY: peak RSS from the Mach task info. Every other host (portable C++20 + HIP) drives
// WHY: bt::HipEngine through the same bt::ComputeEngine contract on std::thread lanes and asks
// WHY: bt::platform for the resident set, so no Apple header is reachable from this TU.
#if defined(__APPLE__)
#include "metal/metal_engine.h"
#import <Foundation/Foundation.h>
#include <dispatch/dispatch.h>
#include <fcntl.h>
#include <mach-o/dyld.h>
#include <mach/mach.h>
#include <sys/stat.h>
#include <unistd.h>
#else
#include "hip/hip_engine.h"
#include "platform/platform_compat.h"
#endif

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

static double peak_rss_mb() {
#if defined(__APPLE__)
  mach_task_basic_info info;
  mach_msg_type_number_t count = MACH_TASK_BASIC_INFO_COUNT;
  if (task_info(mach_task_self(), MACH_TASK_BASIC_INFO,
                reinterpret_cast<task_info_t>(&info), &count) == KERN_SUCCESS) {
    return double(info.resident_size_max) / (1024.0 * 1024.0);
  }
  return 0.0;
#else
  // WHY: bt::platform reads VmRSS from /proc/self/status; 0.0 means the query itself failed,
  // WHY: which is reported as 0 MB instead of a fabricated number.
  return bt::platform::current_rss_mb();
#endif
}

// WHY: Warm-AI prewarm overlap: on macOS the CoreML load runs on a GCD queue while the engine
// WHY: initialises and the first RAW decodes, so frames 1..N are warm. The portable backend has
// WHY: no CoreML residency (BT_COREML_ENABLED=0), so the same handle is an inert no-op there
// WHY: instead of pretending to warm a model that cannot exist.
#if defined(__APPLE__)
struct PrewarmHandle {
  dispatch_group_t grp = nil;

  void spawn(const bt::cli::AiPrewarmPlan& plan) {
    grp = dispatch_group_create();
    bt::cli::AiPrewarmPlan plan_copy = plan;
    dispatch_group_async(grp, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^{
      @autoreleasepool { bt::cli::run_ai_prewarm(plan_copy); }
    });
  }

  void wait() {
    if (grp) dispatch_group_wait(grp, DISPATCH_TIME_FOREVER);
  }
};
#else
struct PrewarmHandle {
  void spawn(const bt::cli::AiPrewarmPlan&) {}
  void wait() {}
};
#endif

struct Job {
  int idx = 0;
  int wf_idx = 0;
  std::string raw_path;
  std::string grade_path;   // empty == unedited camera baseline
  std::string xmp_path;     // portable .xmp subset used when no .btgrade was found
  std::string out_path;
};

struct JobMetric {
  int idx = 0;
  int wf_idx = 0;
  double load_ms = 0;
  double gpu_ms = 0;
  double pipe_ms = 0;
  double export_ms = 0;
  double total_ms = 0;
  uint32_t dispatches = 0;
  bool ok = false;
};


// -----------------------------------------------------------------------------
// Exact final export geometry.
//
// The async pipeline hands MetalEngine::submit_async() a pre-allocated
// MTLStorageModeShared ring slot as `custom_out_buf`. The engine validates that
// slot against the geometry it actually produced and hard-fails if it is short
// (`Custom output buffer too small for export`). So this allocation MUST be the
// engine's real final geometry -- not an approximation -- otherwise a rotated
// photo silently loses its export.
//
// This function therefore mirrors MetalEngine::execute() (src/metal/metal_engine.mm)
// stage for stage, in the same order and with the same clamps/rounding:
//
//   1. rawprepare crop  -> full_w/full_h  (skipped for RGB inputs / disabled op)
//   2. effective flip   -> axis swap for orientations 5/6
//   3. crop             -> fractions clamped to [0.01, 1.0]
//   4. viewport         -> aspect-fit scale, never > 1.0 unless `upscale`
//   5. borders | enlargecanvas
//   6. ai_upscale       -> RealPLKSR 2x/4x multiplies the export geometry
//
// Keep this in lock-step with metal_engine.mm: any change there must land here.
// -----------------------------------------------------------------------------
// WHY: The geometry mirror below predicts the exact ring-slot size the Apple async pipeline hands
// WHY: MetalEngine::submit_async(). The portable pipeline reads the geometry back from the engine
// WHY: itself, so it needs no prediction and the two helpers exist on the Apple path only.
#if defined(__APPLE__)
static uint32_t resolve_effective_flip_mode(const bt::FlipParams& fp, const bt::RawImageInfo& info) {
  // Mirrors the engine's resolve_effective_flip(): the grade's `flip` op overrides
  // the EXIF/LibRaw orientation; -1 means ORIENTATION_AUTO (follow the file).
  // The engine maps 0/1/2/4/7 to "no geometric change", so only 5 and 6 swap axes.
  if (!fp.enabled) return 0u;
  if (fp.orientation < 0) return uint32_t(info.flip);
  if (fp.orientation == 3) return 3u;
  if (fp.orientation == 5) return 5u;
  if (fp.orientation == 6) return 6u;
  return 0u;
}

static void expected_export_geometry(const bt::LoadedRaw& raw, const bt::PipeState& st,
                                     uint32_t vp_w, uint32_t vp_h,
                                     uint32_t& out_w, uint32_t& out_h) {
  // 1. rawprepare crop (only for Bayer sensor inputs with the op enabled).
  const bool rp_on = (!raw.info.is_rgb_input && st.rawprepare.enabled);
  const uint32_t rp_l = rp_on ? uint32_t(std::max(0, st.rawprepare.crop_left)) : 0u;
  const uint32_t rp_t = rp_on ? uint32_t(std::max(0, st.rawprepare.crop_top)) : 0u;
  const uint32_t rp_r = rp_on ? uint32_t(std::max(0, st.rawprepare.crop_right)) : 0u;
  const uint32_t rp_b = rp_on ? uint32_t(std::max(0, st.rawprepare.crop_bottom)) : 0u;
  const uint32_t full_w = (raw.info.width > rp_l + rp_r) ? (raw.info.width - rp_l - rp_r) : raw.info.width;
  const uint32_t full_h = (raw.info.height > rp_t + rp_b) ? (raw.info.height - rp_t - rp_b) : raw.info.height;

  // 2. EXIF / grade flip: 90-degree modes transpose the sensor axes. This is the
  // step the pre-fix code got wrong (it only looked at EXIF orientation and
  // ignored the grade `flip` override), which under-sized the ring slot exactly
  // for rotated photos.
  const uint32_t flip_mode = resolve_effective_flip_mode(st.flip, raw.info);
  const bool swapped_axes = (flip_mode == 5u || flip_mode == 6u);
  const uint32_t up_w = swapped_axes ? full_h : full_w;
  const uint32_t up_h = swapped_axes ? full_w : full_h;

  // 3. crop, with the engine's 1% floor on the remaining fraction.
  const float crop_w_frac = st.crop.enabled ? std::clamp(st.crop.cw - st.crop.cx, 0.01f, 1.0f) : 1.0f;
  const float crop_h_frac = st.crop.enabled ? std::clamp(st.crop.ch - st.crop.cy, 0.01f, 1.0f) : 1.0f;
  const uint32_t cropped_w = std::max(1u, uint32_t(std::lround(double(up_w) * crop_w_frac)));
  const uint32_t cropped_h = std::max(1u, uint32_t(std::lround(double(up_h) * crop_h_frac)));

  // 4. viewport aspect-fit (only shrink unless `upscale` is requested).
  uint32_t ow = cropped_w, oh = cropped_h;
  if (vp_w > 0 || vp_h > 0) {
    const double sx = (vp_w > 0) ? (double(vp_w) / double(cropped_w)) : 1e9;
    const double sy = (vp_h > 0) ? (double(vp_h) / double(cropped_h)) : 1e9;
    double s = std::min(sx, sy);
    if (!st.upscale) s = std::min(s, 1.0);
    ow = std::max(1u, uint32_t(std::lround(double(cropped_w) * s)));
    oh = std::max(1u, uint32_t(std::lround(double(cropped_h) * s)));
  }

  // 5. borders (uniform frame) or enlargecanvas (per-side percentages).
  if (st.borders.enabled) {
    const uint32_t bpx = std::max(1u, uint32_t(std::lround(std::min(ow, oh) * std::clamp(st.borders.size, 0.005f, 0.4f))));
    ow += 2u * bpx; oh += 2u * bpx;
  } else if (st.enlargecanvas.enabled) {
    const uint32_t pl = uint32_t(std::lround(ow * std::max(0.0f, st.enlargecanvas.percent_left * 0.01f)));
    const uint32_t pr = uint32_t(std::lround(ow * std::max(0.0f, st.enlargecanvas.percent_right * 0.01f)));
    const uint32_t pt = uint32_t(std::lround(oh * std::max(0.0f, st.enlargecanvas.percent_top * 0.01f)));
    const uint32_t pb = uint32_t(std::lround(oh * std::max(0.0f, st.enlargecanvas.percent_bottom * 0.01f)));
    ow += pl + pr; oh += pt + pb;
  }

  // 6. neural ai_upscale: RealPLKSR 2x/4x doubles/quadruples the export geometry, and
  //    with no border/canvas op it recomputes from the crop + viewport source size.
  if (st.ane.upscale.enabled && (st.ane.upscale.scale == 2u || st.ane.upscale.scale == 4u)) {
    const uint32_t scale = st.ane.upscale.scale;
    uint32_t target_w = ow * scale, target_h = oh * scale;
    if (!st.borders.enabled && !st.enlargecanvas.enabled && (vp_w > 0u || vp_h > 0u)) {
      const double sx = (vp_w > 0u) ? (double(vp_w) / double(cropped_w)) : 1e9;
      const double sy = (vp_h > 0u) ? (double(vp_h) / double(cropped_h)) : 1e9;
      double base_s = std::min(sx, sy);
      if (!st.upscale) base_s = std::min(base_s, 1.0);
      target_w = std::max(1u, uint32_t(std::lround(double(cropped_w) * base_s * double(scale))));
      target_h = std::max(1u, uint32_t(std::lround(double(cropped_h) * base_s * double(scale))));
    }
    ow = target_w; oh = target_h;
  }

  out_w = ow; out_h = oh;
}
#endif  // __APPLE__ — Metal ring-slot geometry mirror

struct DecodedItem {
  size_t job_i = 0;
  bt::LoadedRaw raw;
  size_t dec_bytes = 0;
  bool ok = false;
  bool ansel_done = false;
  double ansel_ms = 0.0;
  bool model_missing = false;
};

namespace {

class ByteBudget {
 public:
  explicit ByteBudget(size_t max_bytes) : max_bytes_(std::max<size_t>(max_bytes, 1)) {}

  // Reserves `bytes`, blocking while `used_ + bytes > max_bytes_` unless
  // `used_ == 0` so any single oversized image still makes forward progress.
  size_t acquire(size_t bytes) {
    const size_t req = std::max<size_t>(bytes, 1);
    std::unique_lock<std::mutex> lk(mu_);
    cv_.wait(lk, [&] { return used_ == 0 || (used_ + req <= max_bytes_); });
    used_ += req;
    return req;
  }

  void adjust(size_t reserved, size_t actual) {
    std::lock_guard<std::mutex> lk(mu_);
    used_ = (used_ >= reserved) ? (used_ - reserved) : 0;
    used_ += actual;
    cv_.notify_all();
  }

  void release(size_t bytes) {
    if (bytes == 0) return;
    std::lock_guard<std::mutex> lk(mu_);
    used_ = (used_ >= bytes) ? (used_ - bytes) : 0;
    cv_.notify_all();
  }

 private:
  size_t max_bytes_;
  size_t used_ = 0;
  std::mutex mu_;
  std::condition_variable cv_;
};

#if defined(__APPLE__)
static size_t estimate_raw_budget_bytes(const std::string& path) {
  std::error_code ec;
  const auto fsz = std::filesystem::file_size(path, ec);
  if (ec || fsz == 0) return 48ULL * 1024ULL * 1024ULL;
  // Compressed/uncompressed RAW unpacks ~1.5-2.5x file size in u16; clamp sensibly.
  return std::clamp<size_t>(size_t(fsz) * 2ULL, 16ULL * 1024ULL * 1024ULL, 192ULL * 1024ULL * 1024ULL);
}
#endif  // __APPLE__ — ByteBudget reserve estimate of the Metal ring pipeline

#if defined(__APPLE__)
/// Reads a whole file into one buffer, read-only: the source RAW is opened O_RDONLY and
/// never modified, exactly like the loader's own file read it replaces.
static std::shared_ptr<std::vector<uint8_t>> read_file_bytes(const std::string& path) {
  const int fd = ::open(path.c_str(), O_RDONLY);
  if (fd < 0) return nullptr;
  struct stat st {};
  if (::fstat(fd, &st) != 0 || st.st_size <= 0) {
    ::close(fd);
    return nullptr;
  }
  auto buf = std::make_shared<std::vector<uint8_t>>(size_t(st.st_size));
  size_t got = 0;
  while (got < buf->size()) {
    const ssize_t n = ::read(fd, buf->data() + got, buf->size() - got);
    if (n < 0 && errno == EINTR) continue;
    if (n <= 0) {
      ::close(fd);
      return nullptr;
    }
    got += size_t(n);
  }
  ::close(fd);
  return buf;
}

// WHY: P29-3 — a cold USB SSD hands a 28-40 MB ARW over at ~50 ms/file and every frame
// WHY: paid that latency serially inside its own decode, so a cold batch ran at the
// WHY: SSD's pace. One background thread now streams the job files in job order while
// WHY: the frame already decoded renders on the GPU, and the decode step consumes those
// WHY: bytes straight from DRAM instead of re-reading the file.
class RawReadAhead {
 public:
  static constexpr size_t kMaxInflightFiles = 2;
  static constexpr size_t kMaxInflightBytes = 256ULL * 1024ULL * 1024ULL;

  // WHY: the per-file sizes come from the caller's job list so the byte cap is enforced
  // WHY: before a read starts rather than after the bytes have already landed in DRAM.
  RawReadAhead(std::vector<std::string> paths, std::vector<size_t> sizes)
      : paths_(std::move(paths)),
        sizes_(std::move(sizes)),
        state_(paths_.size(), State::Idle),
        bytes_(paths_.size()),
        worker_(&RawReadAhead::run, this) {}

  ~RawReadAhead() {
    {
      std::lock_guard<std::mutex> lk(mu_);
      stop_ = true;
    }
    cv_.notify_all();
    if (worker_.joinable()) worker_.join();
  }

  RawReadAhead(const RawReadAhead&) = delete;
  RawReadAhead& operator=(const RawReadAhead&) = delete;

  /// Returns job `i`'s container bytes, owned by the caller and freed the moment the
  /// decode is done, or nullptr when the file is not prefetched/failed: the caller then
  /// decodes straight from disk and reports the failure exactly as before. The handed-out
  /// bytes keep their read-ahead slot charged until the decoder drops them, so the 2-file /
  /// 256 MiB cap bounds the bytes live in decoder hands, not only the ones still queued.
  std::shared_ptr<std::vector<uint8_t>> acquire(size_t i) {
    if (i >= paths_.size()) return nullptr;
    std::shared_ptr<std::vector<uint8_t>> owned;
    {
      std::unique_lock<std::mutex> lk(mu_);
      cv_.wait(lk, [&] {
        return stop_ || state_[i] == State::Ready || state_[i] == State::Failed ||
               state_[i] == State::Skip || state_[i] == State::Done;
      });
      if (state_[i] != State::Ready) {
        finish_locked(i);
        return nullptr;
      }
      owned = std::move(bytes_[i]);
      state_[i] = State::Handed;
    }
    // SAFETY: the slot stays charged until the decoder drops its last reference to these
    // SAFETY: bytes, so every handed-out buffer is counted in kMaxInflightFiles and
    // SAFETY: kMaxInflightBytes; run_batch joins every decoder before the read-ahead dies.
    return std::shared_ptr<std::vector<uint8_t>>(
        owned.get(), [this, i, keep = owned](std::vector<uint8_t>* p) {
          (void)p;
          (void)keep;
          std::lock_guard<std::mutex> lk(mu_);
          finish_locked(i);
        });
  }

 private:
  enum class State : uint8_t { Idle, Reading, Ready, Failed, Skip, Handed, Done };

  // SAFETY: a slot reserved by the worker for job `i` is refunded exactly once: when its
  // SAFETY: bytes are dropped, or when a consumer finds there were never any; the state
  // SAFETY: machine charges and refunds each slot at most once.
  void finish_locked(size_t i) {
    if (state_[i] == State::Ready || state_[i] == State::Failed ||
        state_[i] == State::Handed) {
      if (inflight_files_ > 0) --inflight_files_;
      inflight_bytes_ -= std::min(inflight_bytes_, sizes_[i]);
    }
    state_[i] = State::Done;
    bytes_[i].reset();
    cv_.notify_all();
  }

  void run() {
    for (size_t i = 0; i < paths_.size(); ++i) {
      const size_t sz = sizes_[i];
      {
        std::unique_lock<std::mutex> lk(mu_);
        // SAFETY: a file above the whole read-ahead budget is never buffered here, so
        // SAFETY: kMaxInflightBytes stays a hard bound instead of an estimate and the
        // SAFETY: job simply falls back to the on-disk decode.
        if (sz == 0 || sz > kMaxInflightBytes) {
          state_[i] = State::Skip;
          cv_.notify_all();
          continue;
        }
        cv_.wait(lk, [&] {
          return stop_ || (inflight_files_ < kMaxInflightFiles &&
                           inflight_bytes_ + sz <= kMaxInflightBytes);
        });
        if (stop_) return;
        ++inflight_files_;
        inflight_bytes_ += sz;
        state_[i] = State::Reading;
      }
      auto buf = read_file_bytes(paths_[i]);
      std::lock_guard<std::mutex> lk(mu_);
      state_[i] = buf ? State::Ready : State::Failed;
      bytes_[i] = std::move(buf);
      cv_.notify_all();
    }
  }

  std::vector<std::string> paths_;
  std::vector<size_t> sizes_;
  std::vector<State> state_;
  std::vector<std::shared_ptr<std::vector<uint8_t>>> bytes_;
  size_t inflight_files_ = 0;
  size_t inflight_bytes_ = 0;
  bool stop_ = false;
  std::mutex mu_;
  std::condition_variable cv_;
  std::thread worker_;
};

// WHY: both batch pipelines must report the same failure text and the same pixels, so
// WHY: the read-ahead bytes and the on-disk path funnel through one loader here.
static bool load_job_into_engine(bt::MetalEngine& eng, RawReadAhead* read_ahead, size_t i,
                                 const std::string& raw_path, std::string& err) {
  if (read_ahead) {
    auto bytes = read_ahead->acquire(i);
    if (bytes && !bytes->empty()) {
      bt::LoadedRaw raw;
      const bool ok = bt::load_raw_zero_copy_from_memory(eng.device(), raw_path, bytes->data(),
                                                        bytes->size(), raw, err);
      if (!ok) return false;
      eng.set_preloaded_raw(std::move(raw));
      return true;
    }
  }
  return eng.load_raw(raw_path, err);
}
#endif  // __APPLE__ — bounded SSD read-ahead

static bt::OutputColorSpace resolve_effective_ocs(const bt::PipeState& st) {
  return (st.colorout.display_p3 && st.colorout.color_space == bt::OutputColorSpace::SRGB)
             ? bt::OutputColorSpace::DisplayP3
             : st.colorout.color_space;
}

static bt::ExportMetadata make_batch_export_meta(const bt::RawImageInfo& info) {
  bt::ExportMetadata meta;
  meta.make = info.make;
  meta.model = info.model;
  meta.lens = info.lens_name;
  meta.iso = info.iso;
  meta.aperture = info.aperture;
  meta.shutter = info.shutter;
  meta.orientation = 1;
  meta.timestamp = info.capture_datetime;
  meta.software = std::string("Blazingtable ") + BLAZINGTABLE_VERSION;
  return meta;
}

}  // namespace

namespace bt {
namespace cli {

namespace {

void batch_usage(FILE* out) {
  std::fprintf(
      out,
      "blazingtable batch %s — async pipelined batch renderer\n"
      "\n"
      "Usage: blazingtable batch <input...> <output_dir> [flags]\n"
      "\n"
      "Flags:\n"
      "  --out-ext jpg|png|tiff|heic   Output container (default: jpg)\n"
      "  --parallel N                  Decode/export worker count (default: 1)\n"
      "  --width N, --height N         Max output bounding box (0 = full res)\n"
      "  --vp WxH                      Same, in one token\n"
      "  --quality N                   JPEG/HEIC quality 1..100 (default 90)\n"
      "  --bpp 8|16                    PNG/TIFF bit depth (default: 16)\n"
      "  --no-grade-autoload           Ignore <input>.btgrade sidecars\n"
      "  --sidecar btgrade|xmp|both    Sidecar family to auto-load (default btgrade). .btgrade\n"
      "                                stays authoritative; .xmp is the portable subset and is\n"
      "                                only read for its bounded develop fields (exposure,\n"
      "                                white balance, crop, crop angle).\n"
      "  --ai-cache-mb N               Warm-AI CoreML residency budget in MiB (default 2048)\n"
      "  --ai-idle-sec N               evict a resident CoreML model idle for N s (default 600)\n"
      "  --budget-mb N                 force the decode/export ByteBudget cap in MiB (throttling test)\n"
      "  --no-prefetch                 disable the background SSD read-ahead that overlaps the next\n"
      "                                RAW read with the current frame's decode and GPU render\n"
      "  --json                        Emit the machine-readable report\n"
      "  --version, --help\n"
      "\n"
      "Each input renders with its own <input>.btgrade when present. Exit code 1\n"
      "means at least one input failed; the JSON report names every failure.\n",
      BLAZINGTABLE_VERSION);
}

}  // namespace

int run_batch(int argc, char** argv) {
  BT_CLI_SCOPE {
    std::vector<std::string> inputs;
    std::string out_dir;
    std::string ext = "jpg";
    int parallel_workers = 1;
    uint32_t vp_w = 0, vp_h = 0;
    int quality = 90;
    int bpp = 16;
    bool autoload = true;
    bool json_out = false;
    bt::SidecarMode sidecar_mode = bt::SidecarMode::BtGrade;
    bool ane_wf4 = false;
    long long ai_cache_mb = -1;      // < 0 = keep the Warm-AI default budget
    long long ai_idle_sec = -1;      // < 0 = keep the Warm-AI default idle TTL
    size_t budget_mb_override = 0;   // 0 = default 384/512 MiB ByteBudget caps
#if defined(__APPLE__)
    bool no_prefetch = false;        // --no-prefetch: A/B the SSD read-ahead off
#endif

    for (int i = 1; i < argc; ++i) {
      const std::string a = argv[i];
      auto next = [&](const char* what) -> const char* {
        if (i + 1 >= argc) {
          std::fprintf(stderr, "blazingtable batch: %s requires a value\n", what);
          std::exit(kExitUsage);
        }
        return argv[++i];
      };
      if (a == "--help" || a == "-h") { batch_usage(stdout); return kExitOk; }
      if (a == "--version" || a == "-V") {
#if defined(__APPLE__)
        std::printf("%s %s (batch)\n", kBinaryName, BLAZINGTABLE_VERSION);
#else
        std::printf("%s %s (batch, %s compute, %s decide)\n", kBinaryName, BLAZINGTABLE_VERSION,
                    kComputeBackendName, kDecisionBackendName);
#endif
        return kExitOk;
      }
      if (a == "--out-ext") { ext = next("--out-ext"); continue; }
      if (a == "--parallel") {
        int64_t n = 0;
        if (!parse_strict_i64_range(next("--parallel"), 1, 0x7FFFFFFFLL, n)) {
          std::fprintf(stderr, "blazingtable batch: --parallel needs a positive integer\n");
          return kExitUsage;
        }
        parallel_workers = int(n);
        continue;
      }
      if (a == "--width") {
        if (!parse_strict_u32(next("--width"), vp_w)) {
          std::fprintf(stderr, "blazingtable batch: --width needs a non-negative integer\n");
          return kExitUsage;
        }
        continue;
      }
      if (a == "--height") {
        if (!parse_strict_u32(next("--height"), vp_h)) {
          std::fprintf(stderr, "blazingtable batch: --height needs a non-negative integer\n");
          return kExitUsage;
        }
        continue;
      }
      if (a == "--vp") {
        if (!parse_strict_viewport(next("--vp"), vp_w, vp_h)) {
          std::fprintf(stderr, "blazingtable batch: --vp needs WxH (two non-negative integers)\n");
          return kExitUsage;
        }
        continue;
      }
      if (a == "--quality") {
        int64_t q = 0;
        if (!parse_strict_i64_range(next("--quality"), 1, 100, q)) {
          std::fprintf(stderr, "blazingtable batch: --quality needs an integer in [1, 100]\n");
          return kExitUsage;
        }
        quality = int(q);
        continue;
      }
      if (a == "--bpp") {
        int64_t b = 0;
        if (!parse_strict_i64(next("--bpp"), b) || (b != 8 && b != 16)) {
          std::fprintf(stderr, "blazingtable batch: --bpp must be 8 or 16\n");
          return kExitUsage;
        }
        bpp = int(b);
        continue;
      }
      if (a == "--ai-cache-mb" || a == "--ai-idle-sec" || a == "--budget-mb") {
        uint64_t n = 0;
        if (!parse_strict_u64(next(a.c_str()), n) || n > 0x7FFFFFFFull) {
          std::fprintf(stderr, "blazingtable batch: %s needs a non-negative integer\n", a.c_str());
          return kExitUsage;
        }
        if (a == "--ai-cache-mb") ai_cache_mb = static_cast<long long>(n);
        else if (a == "--ai-idle-sec") ai_idle_sec = static_cast<long long>(n);
        else budget_mb_override = static_cast<size_t>(n);
        continue;
      }
      if (a == "--no-grade-autoload") { autoload = false; continue; }
      if (a == "--no-prefetch") {
#if defined(__APPLE__)
        no_prefetch = true;
#endif
        continue;
      }
      if (a == "--sidecar") {
        const char* v = next("--sidecar");
        if (!bt::parse_sidecar_mode(v, sidecar_mode)) {
          std::fprintf(stderr, "blazingtable batch: --sidecar accepts only btgrade|xmp|both\n");
          return kExitUsage;
        }
        continue;
      }
      if (a == "--json") { json_out = true; continue; }
      if (a == "--ane-wf4") { ane_wf4 = true; continue; }
      if (!a.empty() && a[0] == '-') {
        std::fprintf(stderr, "blazingtable batch: unknown flag '%s'\n", a.c_str());
        return kExitUsage;
      }
      inputs.push_back(a);
    }

    if (inputs.size() < 2) {
      batch_usage(stderr);
      return kExitUsage;
    }
    out_dir = inputs.back();
    inputs.pop_back();
    if (std::filesystem::is_regular_file(out_dir)) {
      std::fprintf(stderr, "blazingtable batch: output must be a directory: %s\n", out_dir.c_str());
      return kExitUsage;
    }
    if (!out_dir.empty() && out_dir.back() != '/') out_dir.push_back('/');

    // Expand directories exactly like `render` does.
    std::vector<std::string> files;
    for (const auto& in : inputs) {
      if (!std::filesystem::exists(in)) {
        std::fprintf(stderr, "error[INPUT_NOT_FOUND]: %s\n", in.c_str());
        return kExitUsage;
      }
      collect_images_from_path(in, files);
    }
    if (files.empty()) {
      std::fprintf(stderr, "error[NO_IMAGES]: no supported images found\n");
      return kExitUsage;
    }

    StdoutJsonGuard json_guard(json_out);

    const bool do_export = (ext != "none");
    const bt::ExportFormat fmt = do_export ? bt::detect_export_format("x." + ext, bpp) : bt::ExportFormat::JPEG_HW;
    const bool is16 = (fmt == bt::ExportFormat::PNG16 || fmt == bt::ExportFormat::TIFF16);

    std::vector<Job> jobs(files.size());
    std::vector<bt::PipeState> parsed_states(files.size());
    for (size_t i = 0; i < files.size(); ++i) {
      Job& j = jobs[i];
      j.idx = int(i);
      j.wf_idx = 0;
      j.raw_path = files[i];
      const std::filesystem::path p(files[i]);
      j.out_path = out_dir + p.stem().string() + "." + ext;
      if (autoload) {
        if (sidecar_mode != bt::SidecarMode::Xmp) {
          const std::string cand = files[i] + bt::kBtGradeExtension;
          if (std::filesystem::exists(cand)) j.grade_path = cand;
        }
        if (j.grade_path.empty() && sidecar_mode != bt::SidecarMode::BtGrade) {
          const std::string cand = files[i] + bt::kXmpSidecarExtension;
          if (std::filesystem::exists(cand)) j.xmp_path = cand;
        }
      }
      // Validate/lower EVERY grade before Metal init: one bad sidecar must not
      // cost eleven good exports.
      if (!j.grade_path.empty()) {
        bt::BtGradeMeta gmeta;
        std::string gerr;
        if (!bt::load_btgrade_file(j.grade_path, nullptr, parsed_states[i], gmeta, gerr)) {
          std::fprintf(stderr, "error[GRADE_REJECTED] %s: %s\n", j.grade_path.c_str(), gerr.c_str());
          return kExitGradeRejected;
        }
      } else if (!j.xmp_path.empty()) {
        bt::XmpSidecarData xmp;
        std::string xerr;
        if (!bt::load_xmp_file(j.xmp_path, xmp, xerr)) {
          std::fprintf(stderr, "error[GRADE_REJECTED] %s: %s\n", j.xmp_path.c_str(), xerr.c_str());
          return kExitGradeRejected;
        }
        (void)bt::apply_xmp_to_pipe_state(xmp, parsed_states[i]);
      }
      parsed_states[i].enable_fusion = true;
      if (ane_wf4 && i % 5 == 3) {
        parsed_states[i].ane.enabled = true;
        parsed_states[i].ane.ai_subject_mask = true;
      }
    }

    {
      std::error_code ec;
      std::filesystem::create_directories(out_dir, ec);
    }

    // Warm-AI residency limits: one controller, shared with `render` / `agent`.
    if (ai_cache_mb >= 0 || ai_idle_sec >= 0) {
      const bt::AiResidency::Limits cur = bt::AiResidency::limits();
      bt::AiResidency::set_limits(
          ai_cache_mb >= 0 ? uint64_t(ai_cache_mb) : cur.budget_mb,
          ai_idle_sec >= 0 ? uint64_t(ai_idle_sec) : cur.idle_sec);
    }

    // Prewarm every CoreML model this shoot needs exactly ONCE, overlapped with
    // Metal init and the first RAW decode, so frames 1..N run warm.
    bt::cli::AiPrewarmPlan prewarm_plan;
    for (const auto& st : parsed_states) prewarm_plan.merge(bt::cli::plan_ai_prewarm(st));
    PrewarmHandle prewarm;
    if (!prewarm_plan.empty()) prewarm.spawn(prewarm_plan);

#if !defined(__APPLE__)
    // WHY: The decode/export ByteBudget only exists in the Apple ring pipeline; the portable path
    // WHY: has no GPU ring to throttle, so say so instead of pretending the cap was applied.
    if (budget_mb_override != 0) {
      std::fprintf(stderr,
                   "warning[BYTE_BUDGET_UNAVAILABLE]: --budget-mb caps the Apple decode/export "
                   "ring and is not applied by the portable batch pipeline\n");
    }
#endif

    std::vector<JobMetric> metrics(jobs.size());
    std::atomic<bool> any_model_missing{false};
    const double t_all0 = now_ms();
#if defined(__APPLE__)
    const std::string metallib = bt::resolve_metallib_path();
    // WHY: P29-3 — the read-ahead starts before Metal/CoreML init, so the first cold
    // WHY: frame's SSD latency hides behind the engine warm-up instead of being paid
    // WHY: after it; a single-job batch has nothing to overlap and stays untouched.
    std::unique_ptr<RawReadAhead> read_ahead;
    if (!no_prefetch && jobs.size() > 1) {
      std::vector<std::string> ra_paths;
      std::vector<size_t> ra_sizes;
      ra_paths.reserve(jobs.size());
      ra_sizes.reserve(jobs.size());
      for (const auto& j : jobs) {
        ra_paths.push_back(j.raw_path);
        std::error_code ec;
        const auto fsz = std::filesystem::file_size(j.raw_path, ec);
        // WHY: ImageIO decodes RGB containers from the file itself, so buffering one
        // WHY: here would be a read no decode step ever consumes.
        ra_sizes.push_back((ec || bt::raw_path_is_rgb_container(j.raw_path)) ? size_t(0)
                                                                             : size_t(fsz));
      }
      read_ahead = std::make_unique<RawReadAhead>(std::move(ra_paths), std::move(ra_sizes));
    }
    RawReadAhead* const read_ahead_p = read_ahead.get();
#endif

    if (parallel_workers <= 1) {
      bt::cli::CliEngine eng;
      std::string err;
      if (!cli_engine_init(eng, err)) {
        std::fprintf(stderr, "error[%s]: %s\n", kEngineInitFailedCode, err.c_str());
        return kExitBackendUnavailable;
      }
      prewarm.wait();
      for (size_t i = 0; i < jobs.size(); ++i) {
        BT_CLI_SCOPE {
          const double t0 = now_ms();
          auto& m = metrics[i];
          m.idx = jobs[i].idx;
          m.wf_idx = jobs[i].wf_idx;
          std::string jerr;
#if defined(__APPLE__)
            const bool loaded =
                load_job_into_engine(eng, read_ahead_p, i, jobs[i].raw_path, jerr);
#else
            const bool loaded = eng.load_raw(jobs[i].raw_path, jerr);
#endif
            if (!loaded) {
            std::fprintf(stderr, "error[IMAGE_LOAD_FAILED] %s: %s\n", jobs[i].raw_path.c_str(), jerr.c_str());
            m.total_ms = now_ms() - t0;
            continue;
          }
          m.load_ms = eng.raw_info().load_ms;
          bt::PipeStats st;
          if (!eng.process(parsed_states[i], vp_w, vp_h, is16, st, jerr)) {
            if (jerr.find("[MODEL_NOT_INSTALLED]") != std::string::npos) {
              any_model_missing = true;
              std::fprintf(stderr, "error[MODEL_NOT_INSTALLED] %s: %s\n", jobs[i].raw_path.c_str(), jerr.c_str());
            } else {
              std::fprintf(stderr, "error[RENDER_FAILED] %s: %s\n", jobs[i].raw_path.c_str(), jerr.c_str());
            }
            m.total_ms = now_ms() - t0;
            continue;
          }
          m.gpu_ms = st.gpu_ms;
          m.pipe_ms = st.wall_ms;
          m.dispatches = st.dispatch_count;
          if (do_export) {
            const bt::OutputColorSpace effective_ocs = resolve_effective_ocs(parsed_states[i]);
            const bt::ExportMetadata meta = make_batch_export_meta(eng.raw_info());
            if (!bt::export_image_media_engine(jobs[i].out_path, fmt, eng.output_pixels(),
                                               eng.output_width(), eng.output_height(),
                                               effective_ocs, float(quality) / 100.0f,
                                               m.export_ms, jerr,
                                               parsed_states[i].colorout.icc_file,
                                               parsed_states[i].colorout.intent,
                                               &meta)) {
              std::fprintf(stderr, "error[EXPORT_FAILED] %s: %s\n", jobs[i].out_path.c_str(), jerr.c_str());
              m.total_ms = now_ms() - t0;
              continue;
            }
          }
          m.total_ms = now_ms() - t0;
          m.ok = true;
        }
      }
    } else {
#if defined(__APPLE__)
      // ======================================================================
      // BYTE-BOUNDED 3-STAGE ASYNC RING-BUFFERED PIPELINE
      //   Stage 1: N CPU GCD RAW decoders -> byte-bounded Shared RAW queue
      //   Stage 2: 2 alternating lean MetalEngine async queues (zero GPU gaps)
      //   Stage 3: N Media Engine / RFC1951 concurrent hardware exporters
      // ======================================================================
      constexpr int kGpuLanes = 2;
      constexpr int kOutRing = 8;
      constexpr int kMaxDecodedSlots = 6;
      const size_t budget_override_bytes = budget_mb_override * 1024ull * 1024ull;
      const size_t kMaxDecBytes =
          budget_mb_override ? budget_override_bytes : 384ULL * 1024ULL * 1024ULL;
      const size_t kMaxOutBytes =
          budget_mb_override ? budget_override_bytes : 512ULL * 1024ULL * 1024ULL;

      id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
      id<MTLCommandQueue> shared_q = [dev newCommandQueue];
      bt::MetalEngine gpu_engines[kGpuLanes];
      for (int g = 0; g < kGpuLanes; ++g) {
        std::string err;
        if (!gpu_engines[g].init_shared(dev, shared_q, metallib, err)) {
          std::fprintf(stderr, "GPU lane %d init failed: %s\n", g, err.c_str());
          return kExitBackendUnavailable;
        }
      }
      const size_t n_jobs = jobs.size();
      const int n_out_slots = std::max(1, std::min<int>(kOutRing, int(n_jobs)));
      // Lazy zero-copy Shared output ring slots (sized on demand to exact export
      // bytes and capped by `out_budget` + idle eviction).
      std::vector<id<MTLBuffer>> out_ring(n_out_slots, nil);
      std::deque<int> free_out_slots;
      for (int s = 0; s < n_out_slots; ++s) {
        free_out_slots.push_back(s);
      }

      bool any_stage2a_ansel = false;
      for (const auto& st : parsed_states) {
        if (st.ane.raw_denoise.enabled && st.ane.raw_denoise.strength > 1e-6f &&
            st.ane.raw_denoise.blend > 1e-6f && !st.hotpixels.enabled) {
          any_stage2a_ansel = true;
          break;
        }
      }

      ByteBudget dec_budget(kMaxDecBytes);
      ByteBudget out_budget(kMaxOutBytes);
      std::mutex dec_mtx, out_mtx;
      std::deque<DecodedItem> dec_q;
      dispatch_semaphore_t sem_dec_space = dispatch_semaphore_create(kMaxDecodedSlots);
      dispatch_semaphore_t sem_dec_ready = dispatch_semaphore_create(0);
      dispatch_semaphore_t sem_out_avail = dispatch_semaphore_create(n_out_slots);
      dispatch_semaphore_t sem_gpu_lane[kGpuLanes] = {
          dispatch_semaphore_create(1), dispatch_semaphore_create(1)};
      dispatch_group_t export_group = dispatch_group_create();
      dispatch_queue_t dec_queue = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
      dispatch_queue_t exp_queue = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);

      std::atomic<size_t> next_dec{0};
      const auto* jobs_ptr = jobs.data();
      const auto* states_ptr = parsed_states.data();
      auto* met_ptr = metrics.data();
      auto* dec_mtx_p = &dec_mtx;
      auto* dec_q_p = &dec_q;
      auto* next_dec_p = &next_dec;
      auto* dec_budget_p = &dec_budget;
      auto* out_budget_p = &out_budget;
      auto* missing_flag_p = &any_model_missing;
      const float req_quality = float(quality) / 100.0f;

      // Launch Stage 1 BEFORE waiting on CoreML prewarm so initial CPU LibRaw
      // decode overlaps with model loading.
      const int n_dec = std::max(1, std::min<int>(std::clamp(parallel_workers, 2, 6), int(n_jobs)));
      dispatch_group_t dec_group = dispatch_group_create();
      for (int t = 0; t < n_dec; ++t) {
        dispatch_group_async(dec_group, dec_queue, ^{
          while (true) {
            size_t i = next_dec_p->fetch_add(1);
            if (i >= n_jobs) break;
            dispatch_semaphore_wait(sem_dec_space, DISPATCH_TIME_FOREVER);
            const size_t est_dec = estimate_raw_budget_bytes(jobs_ptr[i].raw_path);
            const size_t res_dec = dec_budget_p->acquire(est_dec);
            @autoreleasepool {
              DecodedItem item;
              item.job_i = i;
              std::string derr;
              // WHY: the bytes the read-ahead already pulled off the SSD decode straight
              // WHY: from DRAM; when there are none (failed read, RGB container, single
              // WHY: job, --no-prefetch) the loader reads the file exactly as before.
              auto ra_bytes = read_ahead_p ? read_ahead_p->acquire(i) : nullptr;
              if (ra_bytes) {
                item.ok = bt::load_raw_zero_copy_from_memory(dev, jobs_ptr[i].raw_path,
                                                             ra_bytes->data(), ra_bytes->size(),
                                                             item.raw, derr);
              } else {
                item.ok = bt::load_raw_zero_copy(dev, jobs_ptr[i].raw_path, item.raw, derr);
              }
              // SAFETY: the file bytes are dropped before the item is queued, so a
              // SAFETY: read-ahead slot frees the moment its decode finishes and never
              // SAFETY: rides along with the decoded frame.
              ra_bytes.reset();
              if (!item.ok) {
                std::fprintf(stderr, "job %d: load failed: %s\n", jobs_ptr[i].idx, derr.c_str());
                dec_budget_p->adjust(res_dec, 0);
                item.dec_bytes = 0;
              } else {
                const size_t actual_dec = item.raw.raw_buffer
                                              ? size_t(item.raw.raw_buffer.length)
                                              : size_t(item.raw.info.width) * item.raw.info.height * 2u;
                dec_budget_p->adjust(res_dec, actual_dec);
                item.dec_bytes = actual_dec;
              }
              {
                std::lock_guard<std::mutex> lk(*dec_mtx_p);
                dec_q_p->push_back(std::move(item));
              }
              dispatch_semaphore_signal(sem_dec_ready);
            }
          }
        });
      }

      prewarm.wait();

      // Optional Stage 2a: single dedicated ANE lane (concurrency=1) for
      // ai_raw_denoise (Ansel). Disabled completely when no job needs Ansel so
      // pure Metal and non-Ansel batches stay on the untouched 2-lane path.
      std::unique_ptr<bt::NeuralDenoiseSrEngine> ane_neural;
      std::mutex ane_mtx;
      std::deque<DecodedItem> ane_q;
      dispatch_semaphore_t sem_ane_space = nil;
      dispatch_semaphore_t sem_ane_ready = nil;
      dispatch_group_t ane_group = nil;
      if (any_stage2a_ansel) {
        ane_neural = std::make_unique<bt::NeuralDenoiseSrEngine>();
        sem_ane_space = dispatch_semaphore_create(2);
        sem_ane_ready = dispatch_semaphore_create(0);
        ane_group = dispatch_group_create();
        auto* ane_neural_p = ane_neural.get();
        auto* ane_mtx_p = &ane_mtx;
        auto* ane_q_p = &ane_q;
        dispatch_group_async(ane_group, dec_queue, ^{
          for (size_t a_idx = 0; a_idx < n_jobs; ++a_idx) {
            dispatch_semaphore_wait(sem_dec_ready, DISPATCH_TIME_FOREVER);
            @autoreleasepool {
              DecodedItem item;
              {
                std::lock_guard<std::mutex> lk(*dec_mtx_p);
                item = std::move(dec_q_p->front());
                dec_q_p->pop_front();
              }
              const size_t i = item.job_i;
              const bt::PipeState& st = states_ptr[i];
              const uint32_t raw_w = item.raw.info.raw_width;
              const uint32_t raw_h = item.raw.info.raw_height;
              const size_t raw_bytes = size_t(raw_w) * size_t(raw_h) * sizeof(uint16_t);
              const bool can_stage2a_ansel =
                  item.ok && !item.raw.info.is_rgb_input && !st.hotpixels.enabled &&
                  st.ane.raw_denoise.enabled && st.ane.raw_denoise.strength > 1e-6f &&
                  st.ane.raw_denoise.blend > 1e-6f &&
                  item.raw.raw_buffer != nil &&
                  item.raw.raw_buffer.storageMode == MTLStorageModeShared &&
                  raw_w >= 8u && raw_h >= 8u &&
                  size_t(item.raw.raw_buffer.length) >= raw_bytes;
              if (can_stage2a_ansel) {
                id<MTLBuffer> denoised_buf =
                    [dev newBufferWithLength:raw_bytes options:MTLResourceStorageModeShared];
                if (denoised_buf == nil) {
                  std::fprintf(stderr, "job %d: cannot allocate %zu-byte Ansel buffer\n",
                               jobs_ptr[i].idx, raw_bytes);
                  item.ok = false;
                } else {
                  bt::RawImageInfo eff_info = item.raw.info;
                  if (st.rawprepare.override_levels) {
                    for (int c = 0; c < 4; ++c) eff_info.black[c] = st.rawprepare.black[c];
                    eff_info.white = st.rawprepare.white;
                  }
                  std::string ansel_bk;
                  double ansel_ms = 0.0;
                  std::string aerr;
                  const bool ok_a = ane_neural_p->run_ansel_raw_denoise_u16(
                      static_cast<const uint16_t*>(item.raw.raw_buffer.contents),
                      static_cast<uint16_t*>(denoised_buf.contents),
                      raw_w, raw_h, eff_info, st.ane.raw_denoise, ansel_bk, ansel_ms, aerr);
                  if (!ok_a) {
                    if (aerr.find("[MODEL_NOT_INSTALLED]") != std::string::npos) {
                      item.model_missing = true;
                      missing_flag_p->store(true);
                      std::fprintf(stderr, "error[MODEL_NOT_INSTALLED] job %d: %s\n",
                                   jobs_ptr[i].idx, aerr.c_str());
                    } else {
                      std::fprintf(stderr, "job %d: ai_raw_denoise failed: %s\n",
                                   jobs_ptr[i].idx, aerr.c_str());
                    }
                    item.ok = false;
                  } else {
                    item.raw.raw_buffer = denoised_buf;
                    const size_t new_bytes = size_t(denoised_buf.length);
                    dec_budget_p->adjust(item.dec_bytes, new_bytes);
                    item.dec_bytes = new_bytes;
                    item.ansel_done = true;
                    item.ansel_ms = ansel_ms;
                  }
                }
              }
              // Bounded handoff without touching dec_budget (avoids --budget-mb 2 deadlock).
              dispatch_semaphore_wait(sem_ane_space, DISPATCH_TIME_FOREVER);
              {
                std::lock_guard<std::mutex> lk(*ane_mtx_p);
                ane_q_p->push_back(std::move(item));
              }
              dispatch_semaphore_signal(sem_ane_ready);
            }
          }
        });
      }

      // Stage 2b: Async double-buffered Metal 4 GPU + GPU-AI dispatcher on main thread
      auto* out_mtx_p = &out_mtx;
      auto* free_slots_p = &free_out_slots;
      auto* out_ring_p = out_ring.data();

      for (size_t done_sub = 0; done_sub < n_jobs; ++done_sub) {
        DecodedItem item;
        if (any_stage2a_ansel) {
          dispatch_semaphore_wait(sem_ane_ready, DISPATCH_TIME_FOREVER);
          {
            std::lock_guard<std::mutex> lk(ane_mtx);
            item = std::move(ane_q.front());
            ane_q.pop_front();
          }
          dispatch_semaphore_signal(sem_ane_space);
        } else {
          dispatch_semaphore_wait(sem_dec_ready, DISPATCH_TIME_FOREVER);
          {
            std::lock_guard<std::mutex> lk(dec_mtx);
            item = std::move(dec_q.front());
            dec_q.pop_front();
          }
        }
        const size_t i = item.job_i;
        const size_t item_dec_bytes = item.dec_bytes;
        auto& m = met_ptr[i];
        m.idx = jobs_ptr[i].idx;
        m.wf_idx = jobs_ptr[i].wf_idx;
        if (!item.ok) {
          m.load_ms = item.raw.info.load_ms;
          m.total_ms = m.load_ms;
          dec_budget.release(item_dec_bytes);
          dispatch_semaphore_signal(sem_dec_space);
          continue;
        }
        m.load_ms = item.raw.info.load_ms;

        // Capture EXIF & ColorOut before moving `item.raw` into `gpu_engines[lane]`.
        const bt::ExportMetadata item_meta = make_batch_export_meta(item.raw.info);
        const bt::OutputColorSpace item_ocs = resolve_effective_ocs(states_ptr[i]);
        const std::string item_icc = states_ptr[i].colorout.icc_file;
        const int32_t item_intent = states_ptr[i].colorout.intent;

        uint32_t est_w = 0, est_h = 0;
        expected_export_geometry(item.raw, states_ptr[i], vp_w, vp_h, est_w, est_h);
        const size_t need_out_bytes = std::max<size_t>(1u, size_t(est_w) * est_h * (is16 ? 8u : 4u));

        dispatch_semaphore_wait(sem_out_avail, DISPATCH_TIME_FOREVER);
        int out_slot = 0;
        {
          std::lock_guard<std::mutex> lk(out_mtx);
          out_slot = free_out_slots.front();
          free_out_slots.pop_front();
        }

        const size_t res_out_bytes = out_budget.acquire(need_out_bytes);
        {
          std::lock_guard<std::mutex> lk(out_mtx);
          id<MTLBuffer> cur = out_ring_p[out_slot];
          const bool need_grow = (!cur || cur.length < need_out_bytes);
          const bool need_shrink = (cur && cur.length > std::max<size_t>(need_out_bytes * 2ULL, 64ULL * 1024ULL * 1024ULL));
          if (need_grow || need_shrink) {
            out_ring_p[out_slot] = nil;
          }
          // Evict idle slots if resident pool exceeds kMaxOutBytes to prevent mixed-size memory creep.
          size_t total_resident = need_out_bytes;
          for (int s = 0; s < n_out_slots; ++s) {
            if (s != out_slot && out_ring_p[s]) total_resident += out_ring_p[s].length;
          }
          if (total_resident > kMaxOutBytes) {
            for (int idle_s : free_out_slots) {
              if (out_ring_p[idle_s] && total_resident > kMaxOutBytes) {
                total_resident -= out_ring_p[idle_s].length;
                out_ring_p[idle_s] = nil;
              }
            }
          }
          if (out_ring_p[out_slot] == nil) {
            out_ring_p[out_slot] = [dev newBufferWithLength:need_out_bytes options:MTLResourceStorageModeShared];
          }
        }

        if (out_ring_p[out_slot] == nil) {
          std::fprintf(stderr, "job %d: cannot allocate %zu-byte output ring slot\n",
                       jobs_ptr[i].idx, need_out_bytes);
          met_ptr[i].total_ms = met_ptr[i].load_ms;
          out_budget.release(res_out_bytes);
          {
            std::lock_guard<std::mutex> lk(out_mtx);
            free_out_slots.push_back(out_slot);
          }
          dispatch_semaphore_signal(sem_out_avail);
          dec_budget.release(item_dec_bytes);
          dispatch_semaphore_signal(sem_dec_space);
          continue;
        }

        const int lane = int(done_sub & 1);
        dispatch_semaphore_wait(sem_gpu_lane[lane], DISPATCH_TIME_FOREVER);

        const bool stage2a_done = item.ansel_done;
        const double stage2a_ms = item.ansel_ms;
        bt::PipeState eff_state_local;
        const bt::PipeState* submit_state = &states_ptr[i];
        if (stage2a_done) {
          eff_state_local = states_ptr[i];
          eff_state_local.ane.raw_denoise.enabled = false;
          submit_state = &eff_state_local;
        }

        gpu_engines[lane].set_preloaded_raw(std::move(item.raw));
        id<MTLBuffer> target_buf = out_ring_p[out_slot];
        dispatch_semaphore_t lane_sem = sem_gpu_lane[lane];

        std::string gerr;
        dispatch_group_enter(export_group);
        bool sub_ok = gpu_engines[lane].submit_async(
            *submit_state, vp_w, vp_h, is16, target_buf,
            ^(const bt::PipeStats& st) {
              // GPU done! Immediately release GPU lane & decode budget/slot so next RAW runs with ZERO gap!
              met_ptr[i].gpu_ms = st.gpu_ms;
              met_ptr[i].pipe_ms = stage2a_ms + st.wall_ms;
              met_ptr[i].dispatches = st.dispatch_count;
              dispatch_semaphore_signal(lane_sem);
              dec_budget_p->release(item_dec_bytes);
              dispatch_semaphore_signal(sem_dec_space);

              const bool gpu_failed = (st.nan_count == UINT32_MAX && st.inf_count == UINT32_MAX);
              if (gpu_failed) {
                std::fprintf(stderr, "job %d: GPU render failed\n", jobs_ptr[i].idx);
                met_ptr[i].total_ms = met_ptr[i].load_ms + met_ptr[i].pipe_ms;
                out_budget_p->release(res_out_bytes);
                {
                  std::lock_guard<std::mutex> lk(*out_mtx_p);
                  free_slots_p->push_back(out_slot);
                }
                dispatch_semaphore_signal(sem_out_avail);
                dispatch_group_leave(export_group);
              } else if (do_export) {
                const uint32_t ow = st.out_width;
                const uint32_t oh = st.out_height;
                dispatch_async(exp_queue, ^{
                  @autoreleasepool {
                    double ems = 0.0;
                    std::string eerr;
                    const bool exported = bt::export_image_media_engine(
                        jobs_ptr[i].out_path, fmt, target_buf.contents, ow, oh,
                        item_ocs, req_quality, ems, eerr, item_icc, item_intent, &item_meta);
                    if (!exported) {
                      std::fprintf(stderr, "job %d: export failed (%s): %s\n",
                                   jobs_ptr[i].idx, jobs_ptr[i].out_path.c_str(), eerr.c_str());
                    }
                    met_ptr[i].export_ms = ems;
                    met_ptr[i].total_ms = met_ptr[i].load_ms + met_ptr[i].pipe_ms + ems;
                    met_ptr[i].ok = exported;
                    out_budget_p->release(res_out_bytes);
                    {
                      std::lock_guard<std::mutex> lk(*out_mtx_p);
                      free_slots_p->push_back(out_slot);
                    }
                    dispatch_semaphore_signal(sem_out_avail);
                    dispatch_group_leave(export_group);
                  }
                });
              } else {
                met_ptr[i].total_ms = met_ptr[i].load_ms + met_ptr[i].pipe_ms;
                met_ptr[i].ok = true;
                out_budget_p->release(res_out_bytes);
                {
                  std::lock_guard<std::mutex> lk(*out_mtx_p);
                  free_slots_p->push_back(out_slot);
                }
                dispatch_semaphore_signal(sem_out_avail);
                dispatch_group_leave(export_group);
              }
            },
            gerr);

        if (!sub_ok) {
          if (gerr.find("[MODEL_NOT_INSTALLED]") != std::string::npos) {
            missing_flag_p->store(true);
            std::fprintf(stderr, "error[MODEL_NOT_INSTALLED] job %d: %s\n", jobs_ptr[i].idx, gerr.c_str());
          } else {
            std::fprintf(stderr, "job %d: render submit failed: %s\n", jobs_ptr[i].idx, gerr.c_str());
          }
          met_ptr[i].total_ms = met_ptr[i].load_ms;
          dispatch_semaphore_signal(lane_sem);
          dec_budget.release(item_dec_bytes);
          dispatch_semaphore_signal(sem_dec_space);
          out_budget.release(res_out_bytes);
          {
            std::lock_guard<std::mutex> lk(out_mtx);
            free_out_slots.push_back(out_slot);
          }
          dispatch_semaphore_signal(sem_out_avail);
          dispatch_group_leave(export_group);
        }
      }

      dispatch_group_wait(dec_group, DISPATCH_TIME_FOREVER);
      if (any_stage2a_ansel) {
        dispatch_group_wait(ane_group, DISPATCH_TIME_FOREVER);
      }
      dispatch_group_wait(export_group, DISPATCH_TIME_FOREVER);

#else
      // WHY: portable parallel pipeline (non-Apple). One HIP device serves one command
      // WHY: stream per engine, so --parallel N runs N worker threads, each owning its own
      // WHY: bt::HipEngine lane and pulling the next unclaimed job from one atomic counter.
      // WHY: Decode, render and export all go through the same bt::ComputeEngine and
      // WHY: media-export surface the single-worker path uses, so the report and the per-job
      // WHY: metrics keep exactly the same shape whatever N is.
      prewarm.wait();
      const size_t n_jobs = jobs.size();
      const int n_lanes = std::max(1, std::min<int>(parallel_workers, int(n_jobs)));
      std::atomic<size_t> next_job{0};
      std::mutex lane_mtx;
      bool lane_init_failed = false;
      std::string lane_init_err;
      {
        std::vector<std::thread> lanes;
        lanes.reserve(size_t(n_lanes));
        for (int lane = 0; lane < n_lanes; ++lane) {
          lanes.emplace_back([&] {
            bt::cli::CliEngine eng;
            std::string lerr;
            if (!cli_engine_init(eng, lerr)) {
              std::lock_guard<std::mutex> lk(lane_mtx);
              lane_init_failed = true;
              if (lane_init_err.empty()) lane_init_err = lerr;
              return;
            }
            for (;;) {
              const size_t i = next_job.fetch_add(1);
              if (i >= n_jobs) return;
              const double t0 = now_ms();
              auto& m = metrics[i];
              m.idx = jobs[i].idx;
              m.wf_idx = jobs[i].wf_idx;
              std::string jerr;
              if (!eng.load_raw(jobs[i].raw_path, jerr)) {
                std::fprintf(stderr, "error[IMAGE_LOAD_FAILED] %s: %s\n", jobs[i].raw_path.c_str(),
                             jerr.c_str());
                m.total_ms = now_ms() - t0;
                continue;
              }
              m.load_ms = eng.raw_info().load_ms;
              bt::PipeStats st;
              if (!eng.process(parsed_states[i], vp_w, vp_h, is16, st, jerr)) {
                if (jerr.find("[MODEL_NOT_INSTALLED]") != std::string::npos) {
                  any_model_missing = true;
                  std::fprintf(stderr, "error[MODEL_NOT_INSTALLED] %s: %s\n",
                               jobs[i].raw_path.c_str(), jerr.c_str());
                } else {
                  std::fprintf(stderr, "error[RENDER_FAILED] %s: %s\n", jobs[i].raw_path.c_str(),
                               jerr.c_str());
                }
                m.total_ms = now_ms() - t0;
                continue;
              }
              m.gpu_ms = st.gpu_ms;
              m.pipe_ms = st.wall_ms;
              m.dispatches = st.dispatch_count;
              if (do_export) {
                const bt::OutputColorSpace effective_ocs = resolve_effective_ocs(parsed_states[i]);
                const bt::ExportMetadata meta = make_batch_export_meta(eng.raw_info());
                if (!bt::export_image_media_engine(jobs[i].out_path, fmt, eng.output_pixels(),
                                                   eng.output_width(), eng.output_height(),
                                                   effective_ocs, float(quality) / 100.0f,
                                                   m.export_ms, jerr,
                                                   parsed_states[i].colorout.icc_file,
                                                   parsed_states[i].colorout.intent, &meta)) {
                  std::fprintf(stderr, "error[EXPORT_FAILED] %s: %s\n", jobs[i].out_path.c_str(),
                               jerr.c_str());
                  m.total_ms = now_ms() - t0;
                  continue;
                }
              }
              m.total_ms = now_ms() - t0;
              m.ok = true;
            }
          });
        }
        for (auto& t : lanes) t.join();
      }
      if (lane_init_failed) {
        std::fprintf(stderr, "error[%s]: %s\n", kEngineInitFailedCode, lane_init_err.c_str());
        return kExitBackendUnavailable;
      }
#endif
    }

    const double wall_total_ms = now_ms() - t_all0;
    int ok_cnt = 0;
    double sum_load = 0, sum_gpu = 0, sum_pipe = 0, sum_exp = 0;
    int wf_cnt[5] = {0};
    double wf_gpu[5] = {0}, wf_pipe[5] = {0}, wf_tot[5] = {0}, wf_load[5] = {0}, wf_exp[5] = {0};

    for (const auto& m : metrics) {
      if (!m.ok) continue;
      ok_cnt++;
      sum_load += m.load_ms;
      sum_gpu += m.gpu_ms;
      sum_pipe += m.pipe_ms;
      sum_exp += m.export_ms;
      int w = std::clamp(m.wf_idx, 0, 4);
      wf_cnt[w]++;
      wf_load[w] += m.load_ms;
      wf_gpu[w] += m.gpu_ms;
      wf_pipe[w] += m.pipe_ms;
      wf_exp[w] += m.export_ms;
      wf_tot[w] += m.total_ms;
    }

    const double photos_per_sec = (wall_total_ms > 0.0) ? (double(ok_cnt) / (wall_total_ms / 1000.0)) : 0.0;
    json_guard.restore();
    std::printf(
        "{\n"
        "  \"photos_ok\": %d, \"photos_total\": %zu, \"workers\": %d, \"export_ext\": \"%s\",\n"
        "  \"sidecar_mode\": \"%s\",\n"
#if !defined(__APPLE__)
        "  \"compute_backend\": \"%s\", \"decide_backend\": \"%s\",\n"
#endif
        "  \"wall_total_ms\": %.1f, \"wall_total_s\": %.3f, \"amortized_ms_per_photo\": %.2f, \"photos_per_sec\": %.2f,\n"
        "  \"avg_load_ms\": %.2f, \"avg_gpu_ms\": %.2f, \"avg_pipe_ms\": %.2f, \"avg_export_ms\": %.2f,\n"
        "  \"peak_rss_mb\": %.1f,\n"
        "  \"ai_cache\": %s,\n"
        "  \"workflows\": [\n",
        ok_cnt, jobs.size(), parallel_workers, ext.c_str(), bt::sidecar_mode_name(sidecar_mode),
#if !defined(__APPLE__)
        kComputeBackendName, kDecisionBackendName,
#endif
        wall_total_ms, wall_total_ms / 1000.0,
        ok_cnt ? wall_total_ms / ok_cnt : 0.0, photos_per_sec,
        ok_cnt ? sum_load / ok_cnt : 0.0, ok_cnt ? sum_gpu / ok_cnt : 0.0,
        ok_cnt ? sum_pipe / ok_cnt : 0.0, ok_cnt ? sum_exp / ok_cnt : 0.0,
        peak_rss_mb(), bt::ai_cache_stats_json(true).c_str());

    for (int w = 0; w < 5; ++w) {
      double d = std::max(wf_cnt[w], 1);
      std::printf(
          "    {\"wf\": %d, \"n\": %d, \"avg_load_ms\": %.2f, \"avg_gpu_ms\": %.2f, \"avg_pipe_ms\": %.2f, \"avg_export_ms\": %.2f, \"avg_total_ms\": %.2f}%s\n",
          w + 1, wf_cnt[w], wf_load[w] / d, wf_gpu[w] / d, wf_pipe[w] / d, wf_exp[w] / d, wf_tot[w] / d,
          (w < 4 ? "," : ""));
    }
    std::printf("  ]\n}\n");

    // Any requested export that did not complete is a hard failure: never report
    // success (and never exit 0) while silently dropping output files.
    if (ok_cnt != int(jobs.size())) {
      if (any_model_missing) {
        std::fprintf(stderr, "error[MODEL_NOT_INSTALLED]: %d of %zu photos failed due to missing CoreML model weights\n",
                     int(jobs.size()) - ok_cnt, jobs.size());
        return kExitBackendUnavailable;
      }
      std::fprintf(stderr, "error[BATCH_INCOMPLETE]: %d of %zu photos failed to export\n",
                   int(jobs.size()) - ok_cnt, jobs.size());
      return kExitFailure;
    }
    if (!json_out) {
      std::fprintf(stderr, "%d/%zu photos rendered in %.2f s (%.2f photos/s)\n",
                   ok_cnt, jobs.size(), wall_total_ms / 1000.0, photos_per_sec);
    }
    return kExitOk;
  }
}

}  // namespace cli
}  // namespace bt

