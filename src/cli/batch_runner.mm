// Universal 3-Stage 4-Engine Async Ring-Buffered Batch Processor (v5 Silicon-Limit)
// Overlaps simultaneously across the entire Apple M4 SoC:
//   Stage 1: 6-thread GCD CPU RAW Unpack -> zero-copy MTLStorageModeShared RAW ring
//   Stage 2: 2 alternating lean MetalEngine async queues (0 RCD scratch, 0 GPU idle gaps!)
//   Stage 3: 6-thread concurrent Apple Media Engine (ImageIO hardware JPEG/HEIF) export

#import "core/raw_loader.h"
#import "core/xmp_parser.h"
#import "metal/metal_engine.h"
#import "silicon/media_export.h"
#import <Foundation/Foundation.h>
#include <dispatch/dispatch.h>
#include <mach-o/dyld.h>
#include <mach/mach.h>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <deque>
#include <fstream>
#include <mutex>
#include <string>
#include <vector>

static double now_ms() {
  using clk = std::chrono::steady_clock;
  return std::chrono::duration<double, std::milli>(clk::now().time_since_epoch()).count();
}

static double peak_rss_mb() {
  mach_task_basic_info info;
  mach_msg_type_number_t count = MACH_TASK_BASIC_INFO_COUNT;
  if (task_info(mach_task_self(), MACH_TASK_BASIC_INFO,
                reinterpret_cast<task_info_t>(&info), &count) == KERN_SUCCESS) {
    return double(info.resident_size_max) / (1024.0 * 1024.0);
  }
  return 0.0;
}

static std::string exe_dir() {
  char buf[4096];
  uint32_t sz = sizeof(buf);
  if (_NSGetExecutablePath(buf, &sz) == 0) {
    std::string p(buf);
    auto slash = p.rfind('/');
    if (slash != std::string::npos) return p.substr(0, slash);
  }
  return ".";
}

struct Job {
  int idx;
  int wf_idx;
  std::string raw_path;
  std::string xmp_path;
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
//   2. effective flip   -> axis swap for darktable orientations 5/6
//   3. crop             -> fractions clamped to [0.01, 1.0]
//   4. viewport         -> aspect-fit scale, never > 1.0 unless `upscale`
//   5. borders | enlargecanvas
//
// Keep this in lock-step with metal_engine.mm: any change there must land here.
// Note: the MetalFX 2x/4x AI upscale stage is deliberately absent because the
// engine only runs it when `custom_out_buf == nil`, which is never the case on
// this path.
// -----------------------------------------------------------------------------
static uint32_t resolve_effective_flip_mode(const bt::FlipParams& fp, const bt::RawImageInfo& info) {
  // Mirrors the engine's resolve_effective_flip(): the XMP `flip` op overrides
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

  // 2. EXIF / XMP flip: 90-degree modes transpose the sensor axes. This is the
  // step the pre-fix code got wrong (it only looked at EXIF orientation and
  // ignored the XMP `flip` override), which under-sized the ring slot exactly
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

  out_w = ow; out_h = oh;
}

struct DecodedItem {
  size_t job_i = 0;
  bt::LoadedRaw raw;
  bool ok = false;
};

int main(int argc, char** argv) {
  @autoreleasepool {
    if (argc < 4) {
      std::fprintf(stderr,
                   "usage: %s <manifest_jobs.txt> <out_dir> <ext:heic|jpg|png|none> "
                   "[--parallel N] [--vp WxH] [--ane-wf4]\n",
                   argv[0]);
      return 1;
    }
    const std::string jobs_file = argv[1];
    const std::string out_dir = argv[2];
    const std::string ext = argv[3];
    int parallel_workers = 1;
    uint32_t vp_w = 0, vp_h = 0;
    bool ane_wf4 = false;

    for (int i = 4; i < argc; ++i) {
      std::string a = argv[i];
      if (a == "--parallel" && i + 1 < argc) parallel_workers = std::max(1, std::atoi(argv[++i]));
      else if (a == "--vp" && i + 1 < argc) std::sscanf(argv[++i], "%ux%u", &vp_w, &vp_h);
      else if (a == "--ane-wf4") ane_wf4 = true;
    }

    std::vector<Job> jobs;
    std::ifstream in(jobs_file);
    std::string line;
    while (std::getline(in, line)) {
      if (line.empty()) continue;
      size_t p1 = line.find('\t');
      size_t p2 = line.find('\t', p1 + 1);
      size_t p3 = line.find('\t', p2 + 1);
      if (p1 == std::string::npos || p2 == std::string::npos || p3 == std::string::npos) continue;
      Job j;
      j.idx = std::atoi(line.substr(0, p1).c_str());
      j.wf_idx = std::atoi(line.substr(p1 + 1, p2 - p1 - 1).c_str());
      j.raw_path = line.substr(p2 + 1, p3 - p2 - 1);
      j.xmp_path = line.substr(p3 + 1);
      char buf[64];
      std::snprintf(buf, sizeof(buf), "/photo_%03d_wf%d.%s", j.idx, j.wf_idx + 1, ext.c_str());
      j.out_path = out_dir + buf;
      jobs.push_back(std::move(j));
    }

    const std::string metallib = bt::resolve_metallib_path();
    const bool do_export = (ext != "none");
    const bt::ExportFormat fmt = do_export ? bt::detect_export_format("x." + ext) : bt::ExportFormat::JPEG_HW;
    const bool is16 = (fmt == bt::ExportFormat::PNG16 || fmt == bt::ExportFormat::TIFF16);

    std::vector<bt::PipeState> parsed_states(jobs.size());
    for (size_t i = 0; i < jobs.size(); ++i) {
      if (!jobs[i].xmp_path.empty() && jobs[i].xmp_path != "-") {
        std::string xerr;
        if (!bt::parse_darktable_xmp(jobs[i].xmp_path, parsed_states[i], xerr)) {
          std::fprintf(stderr, "XMP validation failed for job %d (%s): %s\n",
                       jobs[i].idx, jobs[i].xmp_path.c_str(), xerr.c_str());
          return 3;
        }
      }
      parsed_states[i].enable_fusion = true;
      if (ane_wf4 && jobs[i].wf_idx == 3) {
        parsed_states[i].ane.enabled = true;
        parsed_states[i].ane.ai_subject_mask = true;
      }
    }

    std::vector<JobMetric> metrics(jobs.size());
    const double t_all0 = now_ms();

    if (parallel_workers <= 1) {
      bt::MetalEngine eng;
      std::string err;
      if (!eng.init(metallib, err)) {
        std::fprintf(stderr, "Metal init failed: %s\n", err.c_str());
        return 2;
      }
      for (size_t i = 0; i < jobs.size(); ++i) {
        @autoreleasepool {
          const double t0 = now_ms();
          auto& m = metrics[i];
          m.idx = jobs[i].idx;
          m.wf_idx = jobs[i].wf_idx;
          std::string jerr;
          if (!eng.load_raw(jobs[i].raw_path, jerr)) {
            std::fprintf(stderr, "job %d: load failed: %s\n", jobs[i].idx, jerr.c_str());
            m.total_ms = now_ms() - t0;
            continue;
          }
          m.load_ms = eng.raw_info().load_ms;
          bt::PipeStats st;
          if (!eng.process(parsed_states[i], vp_w, vp_h, is16, st, jerr)) {
            std::fprintf(stderr, "job %d: render failed: %s\n", jobs[i].idx, jerr.c_str());
            m.total_ms = now_ms() - t0;
            continue;
          }
          m.gpu_ms = st.gpu_ms;
          m.pipe_ms = st.wall_ms;
          m.dispatches = st.dispatch_count;
          if (do_export) {
            if (!bt::export_image_media_engine(jobs[i].out_path, fmt, eng.output_pixels(),
                                               eng.output_width(), eng.output_height(),
                                               false, 0.90f, m.export_ms, jerr)) {
              std::fprintf(stderr, "job %d: export failed (%s): %s\n",
                           jobs[i].idx, jobs[i].out_path.c_str(), jerr.c_str());
              m.total_ms = now_ms() - t0;
              continue;
            }
          }
          m.total_ms = now_ms() - t0;
          m.ok = true;
        }
      }
    } else {
      // ======================================================================
      // TRUE 3-STAGE 4-ENGINE ASYNC RING-BUFFERED PIPELINE (v5 Silicon-Limit!)
      //   Stage 1: N CPU GCD RAW decoders -> 8-slot Shared RAW ring
      //   Stage 2: 2 alternating lean MetalEngine async queues (zero GPU gaps!)
      //   Stage 3: N Media Engine concurrent ImageIO hardware exporters
      // ======================================================================
      constexpr int kGpuLanes = 2;
      constexpr int kOutRing = 8;
      constexpr int kMaxDecoded = 8;

      // Share ONE MTLCommandQueue across the 2 alternating lean GPU lanes:
      // Metal executes command buffers strictly FIFO on one queue -> ZERO L2 cache thrashing
      // AND ZERO inter-frame GPU idle bubble because CB[i+1] is pre-encoded before CB[i] finishes!
      id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
      id<MTLCommandQueue> shared_q = [dev newCommandQueue];
      bt::MetalEngine gpu_engines[kGpuLanes];
      for (int g = 0; g < kGpuLanes; ++g) {
        std::string err;
        if (!gpu_engines[g].init_shared(dev, shared_q, metallib, err)) {
          std::fprintf(stderr, "GPU lane %d init failed: %s\n", g, err.c_str());
          return 2;
        }
      }

      // Allocate zero-copy Shared output ring slots. Slots start small and grow
      // per image to the exact export byte size, so >26 MP RAWs cannot overrun
      // a 24 MP-sized ring buffer.
      const size_t min_out_bytes = (is16 ? 8ULL : 4ULL) * 1024ULL * 1024ULL;
      std::vector<id<MTLBuffer>> out_ring(kOutRing);
      std::deque<int> free_out_slots;
      for (int s = 0; s < kOutRing; ++s) {
        out_ring[s] = [dev newBufferWithLength:min_out_bytes options:MTLResourceStorageModeShared];
        free_out_slots.push_back(s);
      }

      std::mutex dec_mtx, out_mtx;
      std::deque<DecodedItem> dec_q;
      dispatch_semaphore_t sem_dec_space = dispatch_semaphore_create(kMaxDecoded);
      dispatch_semaphore_t sem_dec_ready = dispatch_semaphore_create(0);
      dispatch_semaphore_t sem_out_avail = dispatch_semaphore_create(kOutRing);
      dispatch_semaphore_t sem_gpu_lane[kGpuLanes] = {
          dispatch_semaphore_create(1), dispatch_semaphore_create(1)};
      dispatch_group_t export_group = dispatch_group_create();
      dispatch_queue_t dec_queue = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
      dispatch_queue_t exp_queue = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);

      std::atomic<size_t> next_dec{0};
      const size_t n_jobs = jobs.size();
      const auto* jobs_ptr = jobs.data();
      auto* met_ptr = metrics.data();
      auto* dec_mtx_p = &dec_mtx;
      auto* dec_q_p = &dec_q;
      auto* next_dec_p = &next_dec;

      // Launch Stage 1: concurrent CPU RAW decode pool
      const int n_dec = std::clamp(parallel_workers, 2, 8);
      dispatch_group_t dec_group = dispatch_group_create();
      for (int t = 0; t < n_dec; ++t) {
        dispatch_group_async(dec_group, dec_queue, ^{
          while (true) {
            size_t i = next_dec_p->fetch_add(1);
            if (i >= n_jobs) break;
            dispatch_semaphore_wait(sem_dec_space, DISPATCH_TIME_FOREVER);
            @autoreleasepool {
              DecodedItem item;
              item.job_i = i;
              std::string derr;
              item.ok = bt::load_raw_zero_copy(dev, jobs_ptr[i].raw_path, item.raw, derr);
              if (!item.ok) {
                std::fprintf(stderr, "job %d: load failed: %s\n", jobs_ptr[i].idx, derr.c_str());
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

      // Stage 2: Async double-buffered Metal 4 GPU dispatcher on main thread
      auto* out_mtx_p = &out_mtx;
      auto* free_slots_p = &free_out_slots;
      auto* out_ring_p = out_ring.data();

      for (size_t done_sub = 0; done_sub < n_jobs; ++done_sub) {
        dispatch_semaphore_wait(sem_dec_ready, DISPATCH_TIME_FOREVER);
        DecodedItem item;
        {
          std::lock_guard<std::mutex> lk(dec_mtx);
          item = std::move(dec_q.front());
          dec_q.pop_front();
        }
        const size_t i = item.job_i;
        auto& m = met_ptr[i];
        m.idx = jobs_ptr[i].idx;
        m.wf_idx = jobs_ptr[i].wf_idx;
        if (!item.ok) {
          dispatch_semaphore_signal(sem_dec_space);
          continue;
        }
        m.load_ms = item.raw.info.load_ms;

        const int lane = int(done_sub & 1);
        dispatch_semaphore_wait(sem_gpu_lane[lane], DISPATCH_TIME_FOREVER);
        dispatch_semaphore_wait(sem_out_avail, DISPATCH_TIME_FOREVER);
        int out_slot = 0;
        {
          std::lock_guard<std::mutex> lk(out_mtx);
          out_slot = free_out_slots.front();
          free_out_slots.pop_front();
        }

        uint32_t est_w = 0, est_h = 0;
        expected_export_geometry(item.raw, parsed_states[i], vp_w, vp_h, est_w, est_h);
        const size_t need_out_bytes = size_t(est_w) * est_h * (is16 ? 8u : 4u);
        if (out_ring_p[out_slot].length < need_out_bytes) {
          out_ring_p[out_slot] = [dev newBufferWithLength:need_out_bytes options:MTLResourceStorageModeShared];
        }
        // A nil ring slot (out of Unified Memory) would make the engine fall back to
        // its internal buffer and we would export from a nil pointer -- fail loudly
        // and non-zero instead of writing a corrupt image.
        if (out_ring_p[out_slot] == nil) {
          std::fprintf(stderr, "job %d: cannot allocate %zu-byte output ring slot\n",
                       jobs_ptr[i].idx, need_out_bytes);
          met_ptr[i].total_ms = met_ptr[i].load_ms;
          dispatch_semaphore_signal(sem_gpu_lane[lane]);
          dispatch_semaphore_signal(sem_dec_space);
          {
            std::lock_guard<std::mutex> lk(out_mtx);
            free_out_slots.push_back(out_slot);
          }
          dispatch_semaphore_signal(sem_out_avail);
          continue;
        }
        gpu_engines[lane].set_preloaded_raw(std::move(item.raw));
        id<MTLBuffer> target_buf = out_ring_p[out_slot];
        dispatch_semaphore_t lane_sem = sem_gpu_lane[lane];

        std::string gerr;
        dispatch_group_enter(export_group);
        bool sub_ok = gpu_engines[lane].submit_async(
            parsed_states[i], vp_w, vp_h, is16, target_buf,
            ^(const bt::PipeStats& st) {
              // GPU done! Immediately release GPU lane & decode slot so next RAW runs with ZERO gap!
              met_ptr[i].gpu_ms = st.gpu_ms;
              met_ptr[i].pipe_ms = st.wall_ms;
              met_ptr[i].dispatches = st.dispatch_count;
              dispatch_semaphore_signal(lane_sem);
              dispatch_semaphore_signal(sem_dec_space);

              const bool gpu_failed = (st.nan_count == UINT32_MAX && st.inf_count == UINT32_MAX);
              if (gpu_failed) {
                std::fprintf(stderr, "job %d: GPU render failed\n", jobs_ptr[i].idx);
                met_ptr[i].total_ms = met_ptr[i].load_ms + met_ptr[i].pipe_ms;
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
                        false, 0.90f, ems, eerr);
                    if (!exported) {
                      std::fprintf(stderr, "job %d: export failed (%s): %s\n",
                                   jobs_ptr[i].idx, jobs_ptr[i].out_path.c_str(), eerr.c_str());
                    }
                    met_ptr[i].export_ms = ems;
                    met_ptr[i].total_ms = met_ptr[i].load_ms + met_ptr[i].pipe_ms + ems;
                    met_ptr[i].ok = exported;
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
          std::fprintf(stderr, "job %d: render submit failed: %s\n", jobs_ptr[i].idx, gerr.c_str());
          met_ptr[i].total_ms = met_ptr[i].load_ms;
          dispatch_semaphore_signal(lane_sem);
          dispatch_semaphore_signal(sem_dec_space);
          {
            std::lock_guard<std::mutex> lk(out_mtx);
            free_out_slots.push_back(out_slot);
          }
          dispatch_semaphore_signal(sem_out_avail);
          dispatch_group_leave(export_group);
        }
      }

      dispatch_group_wait(dec_group, DISPATCH_TIME_FOREVER);
      dispatch_group_wait(export_group, DISPATCH_TIME_FOREVER);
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
    std::printf(
        "{\n"
        "  \"photos_ok\": %d, \"photos_total\": %zu, \"workers\": %d, \"export_ext\": \"%s\",\n"
        "  \"wall_total_ms\": %.1f, \"wall_total_s\": %.3f, \"amortized_ms_per_photo\": %.2f, \"photos_per_sec\": %.2f,\n"
        "  \"avg_load_ms\": %.2f, \"avg_gpu_ms\": %.2f, \"avg_pipe_ms\": %.2f, \"avg_export_ms\": %.2f,\n"
        "  \"peak_rss_mb\": %.1f,\n"
        "  \"workflows\": [\n",
        ok_cnt, jobs.size(), parallel_workers, ext.c_str(),
        wall_total_ms, wall_total_ms / 1000.0,
        ok_cnt ? wall_total_ms / ok_cnt : 0.0, photos_per_sec,
        ok_cnt ? sum_load / ok_cnt : 0.0, ok_cnt ? sum_gpu / ok_cnt : 0.0,
        ok_cnt ? sum_pipe / ok_cnt : 0.0, ok_cnt ? sum_exp / ok_cnt : 0.0,
        peak_rss_mb());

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
      std::fprintf(stderr, "batch error: %d of %zu photos failed to export\n",
                   int(jobs.size()) - ok_cnt, jobs.size());
      return 4;
    }
  }
  return 0;
}
