#import "metal/metal_engine.h"
#import <Foundation/Foundation.h>
#include <mach-o/dyld.h>
#include <mach/mach.h>
#include <limits.h>
#include <stdlib.h>
#include <unistd.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

namespace bt {

std::string resolve_metallib_path(const std::string& explicit_hint) {
  auto exists = [](const std::string& p) -> bool {
    return !p.empty() && access(p.c_str(), R_OK) == 0;
  };
  if (exists(explicit_hint)) return explicit_hint;
  if (const char* env = std::getenv("BLAZINGTABLE_METALLIB")) {
    if (exists(env)) return std::string(env);
  }

  std::string exe_dir = ".";
  char raw_buf[4096];
  uint32_t sz = sizeof(raw_buf);
  if (_NSGetExecutablePath(raw_buf, &sz) == 0) {
    char resolved[PATH_MAX];
    std::string exe_path = realpath(raw_buf, resolved) ? std::string(resolved) : std::string(raw_buf);
    auto slash = exe_path.rfind('/');
    if (slash != std::string::npos) exe_dir = exe_path.substr(0, slash);
  }

  const std::string candidates[] = {
      exe_dir + "/spatial_kernels.metallib",
      exe_dir + "/../share/blazingtable/spatial_kernels.metallib",
      exe_dir + "/../Resources/spatial_kernels.metallib",
      "/opt/homebrew/share/blazingtable/spatial_kernels.metallib",
      "/usr/local/share/blazingtable/spatial_kernels.metallib",
  };
  for (const auto& c : candidates) {
    if (exists(c)) return c;
  }
  return explicit_hint.empty() ? (exe_dir + "/spatial_kernels.metallib") : explicit_hint;
}

namespace {

static double now_ms() {
  using clk = std::chrono::steady_clock;
  return std::chrono::duration<double, std::milli>(clk::now().time_since_epoch()).count();
}

static double current_rss_mb() {
  mach_task_basic_info info;
  mach_msg_type_number_t count = MACH_TASK_BASIC_INFO_COUNT;
  if (task_info(mach_task_self(), MACH_TASK_BASIC_INFO,
                reinterpret_cast<task_info_t>(&info), &count) == KERN_SUCCESS) {
    return double(info.resident_size_max) / (1024.0 * 1024.0);
  }
  return 0.0;
}

struct RawPrepUniforms {
  uint32_t raw_width, raw_height, crop_left, crop_top;
  uint32_t out_width, out_height, cfa_pattern, hl_enabled;
  float black[4];
  float wb_mul[4];
  float white, hl_clip, rcd_inv_scale, _pad1;
};

struct DimUniforms {
  uint32_t width, height, param0, param1;
  float f0, f1, f2, f3;
};

struct MaskShapeGPU {
  uint32_t kind, pt_offset, pt_count, flags;
  float cx, cy, rx, ry, rotation, feather, opacity, _pad;
};

struct ToneEqUniforms {
  uint32_t full_w, full_h, map_w, map_h;
  float exposure_boost, sigma_range, _pad0, _pad1;
};

static constexpr float kRec2020ToSrgb[9] = {
     1.6604910f, -0.5876411f, -0.0728499f,
    -0.1245505f,  1.1328999f, -0.0083494f,
    -0.0181508f, -0.1005789f,  1.1187297f,
};

static constexpr float kRec2020ToP3[9] = {
     1.3435783f, -0.2821797f, -0.0613986f,
    -0.0652975f,  1.0757879f, -0.0104905f,
     0.0028218f, -0.0195985f,  1.0167767f,
};

static inline void pack_mat3_float4(const float m[9], float dst[12]) {
  dst[0] = m[0]; dst[1] = m[1]; dst[2] = m[2]; dst[3] = 0.0f;
  dst[4] = m[3]; dst[5] = m[4]; dst[6] = m[5]; dst[7] = 0.0f;
  dst[8] = m[6]; dst[9] = m[7]; dst[10] = m[8]; dst[11] = 0.0f;
}

static inline void dispatch_2d(id<MTLComputeCommandEncoder> enc, uint32_t w, uint32_t h) {
  [enc dispatchThreads:MTLSizeMake(w, h, 1) threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
}

static inline uint64_t hash_bytes(uint64_t h, const void* ptr, size_t n) {
  const uint8_t* p = static_cast<const uint8_t*>(ptr);
  for (size_t i = 0; i < n; ++i) {
    h ^= p[i];
    h *= 1099511628211ULL;
  }
  return h;
}

}  // namespace

MetalEngine::MetalEngine() = default;
MetalEngine::~MetalEngine() = default;

bool MetalEngine::init(const std::string& metallib_path, std::string& err) {
  id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
  if (!dev) { err = "No Metal device found"; return false; }
  id<MTLCommandQueue> q = [dev newCommandQueue];
  if (!q) { err = "Failed to create MTLCommandQueue"; return false; }
  return init_shared(dev, q, metallib_path, err);
}

bool MetalEngine::init_shared(id<MTLDevice> dev, id<MTLCommandQueue> shared_q,
                              const std::string& metallib_path, std::string& err) {
  device_ = dev;
  queue_ = shared_q;

  NSError* nserr = nil;
  NSURL* url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:metallib_path.c_str()]];
  spatial_lib_ = [device_ newLibraryWithURL:url error:&nserr];
  if (!spatial_lib_) {
    err = std::string("Failed to load metallib ") + metallib_path + ": " +
          (nserr ? nserr.localizedDescription.UTF8String : "unknown");
    return false;
  }

  auto make_pso = [&](NSString* name) -> id<MTLComputePipelineState> {
    NSError* pe = nil;
    id<MTLFunction> fn = [spatial_lib_ newFunctionWithName:name];
    if (!fn) {
      err = std::string("Missing kernel: ") + name.UTF8String;
      return nil;
    }
    id<MTLComputePipelineState> pso = [device_ newComputePipelineStateWithFunction:fn error:&pe];
    if (!pso) {
      err = std::string("PSO compile failed (") + name.UTF8String + "): " +
            (pe ? pe.localizedDescription.UTF8String : "unknown");
      return nil;
    }
    return pso;
  };

  if (!(pso_rcd_singlepass_ = make_pso(@"rawprepare_rcd_singlepass_sram_h4"))) return false;
  if (!(pso_rawprep_rcd_ = make_pso(@"rawprepare_rcd_populate"))) return false;
  if (!(pso_rcd_s12_ = make_pso(@"rcd_step1_2_fused"))) return false;
  if (!(pso_rcd_s3_ = make_pso(@"rcd_step3_green"))) return false;
  if (!(pso_rcd_s4pq_ = make_pso(@"rcd_step4_pq"))) return false;
  if (!(pso_rcd_s4pqd_ = make_pso(@"rcd_step4_pq_dir"))) return false;
  if (!(pso_rcd_s4rb_ = make_pso(@"rcd_step4_rb"))) return false;
  if (!(pso_rcd_pack_h4_ = make_pso(@"rcd_step4_rg_bg_pack_h4"))) return false;
  if (!(pso_downsample_h4_ = make_pso(@"downsample_viewport_h4"))) return false;
  if (!(pso_mask_drawn_h_ = make_pso(@"mask_rasterize_drawn_h"))) return false;
  if (!(pso_te_q4_ext_ = make_pso(@"toneequal_map_extract_q4"))) return false;
  if (!(pso_te_q4_h_ = make_pso(@"toneequal_filter_q4_h"))) return false;
  if (!(pso_te_q4_v_ = make_pso(@"toneequal_filter_q4_v"))) return false;
  if (!(pso_denoise_dual_ = make_pso(@"denoise_dual_sram_h4"))) return false;
  if (!(pso_denoise_coarse_ = make_pso(@"denoise_coarse_h4"))) return false;
  if (!(pso_diffuse_sram4_ = make_pso(@"diffuse_sram_4iter_h4"))) return false;
  if (!(pso_atrous_dual_ = make_pso(@"atrous_dual_sram_h4"))) return false;
  if (!(pso_pack16_h4_ = make_pso(@"pack_rgba16_unorm_h4"))) return false;
  if (!(pso_pack8_h4_ = make_pso(@"pack_rgba8_unorm_h4"))) return false;
  if (!(pso_blit_h4_ = make_pso(@"blit_to_drawable_h4"))) return false;

  fuser_ = std::make_unique<ShaderGraphFuser>(device_);
  ane_ = std::make_unique<AneEngine>(device_);
  return true;
}

bool MetalEngine::load_raw(const std::string& path, std::string& err) {
  demosaic_cache_valid_ = false;
  spatial_cache_valid_ = false;
  cached_te_hash_ = 0;
  ane_cache_valid_ = false;
  ane_mask_tex_ = nil;
  return load_raw_zero_copy(device_, path, raw_, err);
}

void MetalEngine::set_preloaded_raw(LoadedRaw&& raw) {
  raw_ = std::move(raw);
  demosaic_cache_valid_ = false;
  spatial_cache_valid_ = false;
  cached_te_hash_ = 0;
  ane_cache_valid_ = false;
  ane_mask_tex_ = nil;
}

bool MetalEngine::ensure_buffers(uint32_t full_w, uint32_t full_h, uint32_t work_w, uint32_t work_h) {
  if (full_w != alloc_full_w_ || full_h != alloc_full_h_) {
    const size_t full_px = size_t(full_w) * full_h;
    // ZERO RCD global scratch buffers needed! Single-pass SRAM RCD writes directly to half4!
    buf_demosaic_ = [device_ newBufferWithLength:full_px * 8 options:MTLResourceStorageModePrivate];
    alloc_full_w_ = full_w;
    alloc_full_h_ = full_h;
    demosaic_cache_valid_ = false;
    spatial_cache_valid_ = false;
  }

  if (work_w != alloc_work_w_ || work_h != alloc_work_h_) {
    const size_t work_px = size_t(work_w) * work_h;
    buf_vp_base_ = [device_ newBufferWithLength:work_px * 8 options:MTLResourceStorageModePrivate];
    buf_spatial_cache_ = [device_ newBufferWithLength:work_px * 8 options:MTLResourceStorageModePrivate];
    buf_ping_ = [device_ newBufferWithLength:work_px * 8 options:MTLResourceStorageModePrivate];
    buf_pong_ = [device_ newBufferWithLength:work_px * 8 options:MTLResourceStorageModePrivate];

    // 1/4-res Tone Equalizer guided luminance map (16x smaller!)
    te_map_w_ = std::max(16u, (work_w + 3u) / 4u);
    te_map_h_ = std::max(16u, (work_h + 3u) / 4u);
    const size_t q4_px = size_t(te_map_w_) * te_map_h_;
    buf_te_q4_a_ = [device_ newBufferWithLength:q4_px * 4 options:MTLResourceStorageModePrivate];
    buf_te_q4_b_ = [device_ newBufferWithLength:q4_px * 4 options:MTLResourceStorageModePrivate];
    MTLTextureDescriptor* td =
        [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatR32Float
                                                           width:te_map_w_
                                                          height:te_map_h_
                                                       mipmapped:NO];
    td.storageMode = MTLStorageModePrivate;
    td.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
    tex_te_q4_ = [device_ newTextureWithDescriptor:td];

    // R16F (half = 2 B/px) GPU drawn masks
    buf_mask_exp_ = [device_ newBufferWithLength:work_px * 2 options:MTLResourceStorageModePrivate];
    buf_mask_cb_ = [device_ newBufferWithLength:work_px * 2 options:MTLResourceStorageModePrivate];
    buf_out_pack_ = [device_ newBufferWithLength:work_px * 8 options:MTLResourceStorageModeShared];

    alloc_work_w_ = work_w;
    alloc_work_h_ = work_h;
    spatial_cache_valid_ = false;
    cached_te_hash_ = 0;
    cached_mask_exp_hash_ = 0;
    cached_mask_cb_hash_ = 0;
  }
  return buf_demosaic_ && buf_spatial_cache_ && buf_ping_ && buf_pong_ && tex_te_q4_ && buf_out_pack_;
}

void MetalEngine::encode_mask(id<MTLComputeCommandEncoder> enc,
                              const ModuleMask& mask,
                              id<MTLBuffer> dst_mask,
                              uint32_t w,
                              uint32_t h,
                              uint32_t& dispatch_count,
                              uint32_t& mask_passes) {
  if (!mask.enabled || mask.shapes.empty()) return;
  std::vector<MaskShapeGPU> gpu_shapes;
  std::vector<float> gpu_verts;
  gpu_shapes.reserve(mask.shapes.size());
  for (const auto& s : mask.shapes) {
    MaskShapeGPU g{};
    g.kind = uint32_t(s.kind);
    g.pt_offset = uint32_t(gpu_verts.size() / 2);
    g.pt_count = uint32_t(s.points.size() / 2);
    g.flags = s.invert ? 1u : 0u;
    g.cx = s.cx; g.cy = s.cy; g.rx = s.rx; g.ry = s.ry;
    g.rotation = s.rotation; g.feather = s.feather; g.opacity = s.opacity;
    gpu_shapes.push_back(g);
    for (float v : s.points) gpu_verts.push_back(v);
  }
  if (gpu_verts.empty()) { gpu_verts.push_back(0.0f); gpu_verts.push_back(0.0f); }

  id<MTLBuffer> sBuf = [device_ newBufferWithBytes:gpu_shapes.data()
                                            length:gpu_shapes.size() * sizeof(MaskShapeGPU)
                                           options:MTLResourceStorageModeShared];
  id<MTLBuffer> vBuf = [device_ newBufferWithBytes:gpu_verts.data()
                                            length:gpu_verts.size() * sizeof(float)
                                           options:MTLResourceStorageModeShared];
  DimUniforms du{w, h, uint32_t(gpu_shapes.size()), 0, 0, 0, 0, 0};

  [enc setComputePipelineState:pso_mask_drawn_h_];
  [enc setBuffer:dst_mask offset:0 atIndex:0];
  [enc setBuffer:sBuf offset:0 atIndex:1];
  [enc setBuffer:vBuf offset:0 atIndex:2];
  [enc setBytes:&du length:sizeof(du) atIndex:3];
  dispatch_2d(enc, w, h);
  dispatch_count++;
  mask_passes++;
}

void MetalEngine::fill_fused_uniforms(const PipeState& state,
                                      uint32_t w,
                                      uint32_t h,
                                      bool has_drawable,
                                      bool pack_16bit,
                                      uint32_t& stage_bits,
                                      uint32_t& mask_bits,
                                      FusedPointwiseUniforms& u) const {
  std::memset(&u, 0, sizeof(u));
  u.width = w;
  u.height = h;
  stage_bits = 0;
  mask_bits = 0;

  if (state.toneequal.enabled) {
    stage_bits |= STAGE_TONEEQUAL;
    for (int i = 0; i < 9; ++i) u.te_ev[i] = state.toneequal.ev[i];
    u.te_sigma_spatial = std::max(state.toneequal.smoothing, 0.5f);
  }

  if (state.exposure.enabled) {
    stage_bits |= STAGE_EXPOSURE;
    u.exp_black = state.exposure.black;
    const float denom = std::max(std::exp2(-state.exposure.ev) - state.exposure.black, 1e-6f);
    u.exp_scale = 1.0f / denom;
    u.exp_mask_opacity = state.exposure.mask.opacity;
    if (state.exposure.mask.enabled && !state.exposure.mask.shapes.empty()) mask_bits |= 1u;
  }

  stage_bits |= STAGE_COLORIN;
  pack_mat3_float4(raw_.info.cam_to_rec2020, u.cam_to_rec2020);

  if (state.channelmixerrgb.enabled) {
    stage_bits |= STAGE_CHANNELMIXER;
    pack_mat3_float4(state.channelmixerrgb.matrix, u.chmix);
    u.chmix_sat = state.channelmixerrgb.saturation;
    u.chmix_clip = state.channelmixerrgb.clip ? 1.0f : 0.0f;
  }

  if (state.colorbalancergb.enabled) {
    stage_bits |= STAGE_COLORBALANCERGB;
    u.cb_shadows_Y = state.colorbalancergb.shadows_Y;
    u.cb_midtones_Y = state.colorbalancergb.midtones_Y;
    u.cb_highlights_Y = state.colorbalancergb.highlights_Y;
    u.cb_global_Y = state.colorbalancergb.global_Y;
    u.cb_contrast = state.colorbalancergb.contrast;
    u.cb_vibrance = state.colorbalancergb.vibrance;
    u.cb_chroma = state.colorbalancergb.chroma_global;
    u.cb_saturation = state.colorbalancergb.saturation_global;
    u.cb_grey_fulcrum = state.colorbalancergb.grey_fulcrum;
    u.cb_mask_opacity = state.colorbalancergb.mask.opacity;
    if (state.colorbalancergb.mask.enabled && !state.colorbalancergb.mask.shapes.empty())
      mask_bits |= 2u;
  }

  if (state.ane.enabled && state.ane.ai_subject_mask && ane_mask_tex_ != nil) {
    stage_bits |= STAGE_ANE_MASK;
    mask_bits |= 4u;
    u.ane_exp_boost = state.ane.ai_mask_exposure_boost;
    u.ane_strength = state.ane.ai_mask_strength;
  }

  if (state.filmicrgb.enabled) {
    stage_bits |= STAGE_FILMICRGB;
    u.filmic_grey = state.filmicrgb.grey_source;
    u.filmic_black_ev = state.filmicrgb.black_ev;
    u.filmic_white_ev = state.filmicrgb.white_ev;
    u.filmic_contrast = state.filmicrgb.contrast;
    u.filmic_saturation = state.filmicrgb.saturation;
    u.filmic_white_target = state.filmicrgb.white_target;
    u.filmic_black_target = state.filmicrgb.black_target;
    u.filmic_output_power = state.filmicrgb.output_power;
  } else if (state.agx.enabled) {
    stage_bits |= STAGE_AGX;
    u.agx_exposure = state.agx.exposure;
    u.agx_contrast = state.agx.contrast;
    u.agx_saturation = state.agx.saturation;
  }

  stage_bits |= state.colorout.edr_linear ? STAGE_COLOROUT_EDR : STAGE_COLOROUT_SRGB;
  pack_mat3_float4(state.colorout.display_p3 ? kRec2020ToP3 : kRec2020ToSrgb, u.work_to_out);

  // When fusing directly to shared export buffer, fuse pack8/pack16 into the SAME pass!
  if (!has_drawable && state.enable_fusion) {
    stage_bits |= pack_16bit ? STAGE_OUT_PACK16 : STAGE_OUT_PACK8;
  }
  u.flags = stage_bits;
  u.mask_flags = mask_bits;
}

bool MetalEngine::process(const PipeState& state,
                          uint32_t viewport_w,
                          uint32_t viewport_h,
                          bool pack_16bit,
                          PipeStats& stats,
                          std::string& err) {
  return execute(state, viewport_w, viewport_h, pack_16bit, nil, nil, nil, stats, err);
}

bool MetalEngine::render_to_drawable(const PipeState& state,
                                     id<MTLTexture> drawable_tex,
                                     PipeStats& stats,
                                     std::string& err) {
  return execute(state, 0, 0, false, drawable_tex, nil, nil, stats, err);
}

bool MetalEngine::submit_async(const PipeState& state,
                               uint32_t viewport_w,
                               uint32_t viewport_h,
                               bool pack_16bit,
                               id<MTLBuffer> custom_out_buf,
                               void (^on_done)(const PipeStats&),
                               std::string& err) {
  PipeStats dummy;
  return execute(state, viewport_w, viewport_h, pack_16bit, nil, custom_out_buf, on_done, dummy, err);
}

bool MetalEngine::execute(const PipeState& state,
                          uint32_t viewport_w,
                          uint32_t viewport_h,
                          bool pack_16bit,
                          id<MTLTexture> drawable_tex,
                          id<MTLBuffer> custom_out_buf,
                          void (^on_done)(const PipeStats&),
                          PipeStats& stats,
                          std::string& err) {
  if (!raw_.raw_buffer) {
    err = "No RAW loaded";
    return false;
  }
  const double t0 = now_ms();
  stats = PipeStats{};

  const uint32_t crop_l = raw_.info.crop_left + (state.rawprepare.enabled ? uint32_t(std::max(0, state.rawprepare.crop_left)) : 0u);
  const uint32_t crop_t = raw_.info.crop_top + (state.rawprepare.enabled ? uint32_t(std::max(0, state.rawprepare.crop_top)) : 0u);
  const uint32_t crop_r = state.rawprepare.enabled ? uint32_t(std::max(0, state.rawprepare.crop_right)) : 0u;
  const uint32_t crop_b = state.rawprepare.enabled ? uint32_t(std::max(0, state.rawprepare.crop_bottom)) : 0u;
  const uint32_t full_w = (raw_.info.width > crop_l + crop_r) ? (raw_.info.width - crop_l - crop_r) : raw_.info.width;
  const uint32_t full_h = (raw_.info.height > crop_t + crop_b) ? (raw_.info.height - crop_t - crop_b) : raw_.info.height;

  uint32_t work_w = full_w, work_h = full_h;
  if (drawable_tex != nil) {
    const float sc = std::min(1.0f, std::min(float(drawable_tex.width) / float(full_w),
                                             float(drawable_tex.height) / float(full_h)));
    work_w = std::max(64u, uint32_t(std::round(full_w * sc)));
    work_h = std::max(64u, uint32_t(std::round(full_h * sc)));
  } else if (viewport_w > 0 && viewport_h > 0) {
    const float sc = std::min(1.0f, std::min(float(viewport_w) / float(full_w),
                                             float(viewport_h) / float(full_h)));
    work_w = std::max(64u, uint32_t(std::round(full_w * sc)));
    work_h = std::max(64u, uint32_t(std::round(full_h * sc)));
  }

  if (!ensure_buffers(full_w, full_h, work_w, work_h)) {
    err = "Failed to allocate Metal GPU buffers";
    return false;
  }
  cur_w_ = work_w;
  cur_h_ = work_h;

  float wb[4];
  if (state.temperature.enabled && state.temperature.override_wb) {
    for (int i = 0; i < 4; ++i) wb[i] = state.temperature.mul[i];
  } else {
    for (int i = 0; i < 4; ++i) wb[i] = raw_.info.wb_mul[i];
  }
  const float rcd_max = std::max(1.0f, std::max(wb[0], std::max(wb[1], wb[2])));

  const bool same_front = demosaic_cache_valid_ &&
                          cached_vp_w_ == work_w && cached_vp_h_ == work_h &&
                          cached_hl_ == state.highlights.enabled &&
                          std::fabs(cached_wb_[0] - wb[0]) < 1e-5f &&
                          std::fabs(cached_wb_[1] - wb[1]) < 1e-5f &&
                          std::fabs(cached_wb_[2] - wb[2]) < 1e-5f &&
                          cached_crop_[0] == int32_t(crop_l) && cached_crop_[1] == int32_t(crop_t) &&
                          cached_crop_[2] == int32_t(crop_r) && cached_crop_[3] == int32_t(crop_b);

  auto encode_front = [&](id<MTLComputeCommandEncoder> e) {
    RawPrepUniforms ru{};
    ru.raw_width = raw_.info.raw_width; ru.raw_height = raw_.info.raw_height;
    ru.crop_left = crop_l; ru.crop_top = crop_t;
    ru.out_width = full_w; ru.out_height = full_h;
    ru.cfa_pattern = uint32_t(raw_.info.cfa);
    ru.hl_enabled = state.highlights.enabled ? 1u : 0u;
    for (int i = 0; i < 4; ++i) {
      ru.black[i] = state.rawprepare.override_levels ? state.rawprepare.black[i] : raw_.info.black[i];
      ru.wb_mul[i] = wb[i];
    }
    ru.white = state.rawprepare.override_levels ? state.rawprepare.white : raw_.info.white;
    ru.hl_clip = state.highlights.clip;
    ru.rcd_inv_scale = 1.0f / rcd_max;

    // 1+2 ULTRA-FUSED SINGLE-PASS SRAM EXACT RCD DEMOSAIC (24x16 core = 384 threads = 12x32 SIMD!)
    [e setComputePipelineState:pso_rcd_singlepass_];
    [e setBuffer:raw_.raw_buffer offset:0 atIndex:0];
    [e setBuffer:buf_demosaic_ offset:0 atIndex:1];
    [e setBytes:&ru length:sizeof(ru) atIndex:2];
    const uint32_t tg_w = (full_w + 23u) / 24u;
    const uint32_t tg_h = (full_h + 15u) / 16u;
    [e dispatchThreadgroups:MTLSizeMake(tg_w, tg_h, 1) threadsPerThreadgroup:MTLSizeMake(24, 16, 1)];
  };

  // Optional ANE CoreML subject mask (zero-copy IOSurface -> MTLTexture)
  if (state.ane.enabled && state.ane.ai_subject_mask && !ane_cache_valid_) {
    const uint32_t aw = 512, ah = std::max(64u, uint32_t(512.0 * double(full_h) / double(full_w)));
    id<MTLBuffer> tmpH4 = [device_ newBufferWithLength:size_t(aw) * ah * 8 options:MTLResourceStorageModePrivate];
    id<MTLBuffer> tmpU8 = [device_ newBufferWithLength:size_t(aw) * ah * 4 options:MTLResourceStorageModeShared];
    id<MTLCommandBuffer> acb = [queue_ commandBuffer];
    id<MTLComputeCommandEncoder> aenc = [acb computeCommandEncoder];
    if (!demosaic_cache_valid_) {
      encode_front(aenc);
    }
    DimUniforms dsu{aw, ah, full_w, full_h, 0, 0, 0, 0};
    [aenc setComputePipelineState:pso_downsample_h4_];
    [aenc setBuffer:buf_demosaic_ offset:0 atIndex:0];
    [aenc setBuffer:tmpH4 offset:0 atIndex:1];
    [aenc setBytes:&dsu length:sizeof(dsu) atIndex:2];
    dispatch_2d(aenc, aw, ah);

    DimUniforms pku{aw, ah, 0, 0, 0, 0, 0, 0};
    [aenc setComputePipelineState:pso_pack8_h4_];
    [aenc setBuffer:tmpH4 offset:0 atIndex:0];
    [aenc setBuffer:tmpU8 offset:0 atIndex:1];
    [aenc setBytes:&pku length:sizeof(pku) atIndex:2];
    dispatch_2d(aenc, aw, ah);
    [aenc endEncoding];
    [acb commit];
    [acb waitUntilCompleted];

    ane_mask_tex_ = ane_->compute_subject_mask_zero_copy(
        static_cast<const uint8_t*>(tmpU8.contents), aw, ah, stats.ane_ms);
    ane_cache_valid_ = true;
    stats.used_ane = (ane_mask_tex_ != nil && ane_mask_tex_ != ane_->dummy_mask_texture());
  } else if (state.ane.enabled && state.ane.ai_subject_mask && ane_mask_tex_ != nil) {
    stats.used_ane = true;
  }

  // =========================================================================
  // SINGLE MTLCommandBuffer FOR THE ENTIRE v3 HALF4 + SRAM PIXELPIPE
  // =========================================================================
  id<MTLCommandBuffer> cb = [queue_ commandBuffer];
  id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

  id<MTLBuffer> cur_in = nil;
  id<MTLBuffer> cur_out = buf_ping_;

  if (!same_front) {
    encode_front(enc);
    stats.dispatch_count += 1;
    stats.spatial_passes++;

    if (work_w != full_w || work_h != full_h) {
      DimUniforms dsu{work_w, work_h, full_w, full_h, 0, 0, 0, 0};
      [enc setComputePipelineState:pso_downsample_h4_];
      [enc setBuffer:buf_demosaic_ offset:0 atIndex:0];
      [enc setBuffer:buf_vp_base_ offset:0 atIndex:1];
      [enc setBytes:&dsu length:sizeof(dsu) atIndex:2];
      dispatch_2d(enc, work_w, work_h);
      stats.dispatch_count++;
      cur_in = buf_vp_base_;
    } else {
      cur_in = buf_demosaic_;
    }

    demosaic_cache_valid_ = true;
    spatial_cache_valid_ = false;
    cached_te_hash_ = 0;
    cached_vp_w_ = work_w; cached_vp_h_ = work_h;
    cached_wb_[0] = wb[0]; cached_wb_[1] = wb[1]; cached_wb_[2] = wb[2];
    cached_crop_[0] = int32_t(crop_l); cached_crop_[1] = int32_t(crop_t);
    cached_crop_[2] = int32_t(crop_r); cached_crop_[3] = int32_t(crop_b);
    cached_hl_ = state.highlights.enabled;
  } else {
    cur_in = (work_w != full_w || work_h != full_h) ? buf_vp_base_ : buf_demosaic_;
  }

  auto swap_buf = [&]() {
    cur_in = cur_out;
    cur_out = (cur_out == buf_ping_) ? buf_pong_ : buf_ping_;
  };

  // Spatial DAG hash (Denoise + Diffuse + Atrous — ToneEQ apply is now FUSED in pointwise!)
  uint64_t sp_hash = 14695981039346656037ULL;
  sp_hash = hash_bytes(sp_hash, &state.denoiseprofile, sizeof(state.denoiseprofile));
  sp_hash = hash_bytes(sp_hash, &state.diffuse.enabled, sizeof(bool));
  sp_hash = hash_bytes(sp_hash, &state.diffuse.iterations, sizeof(int32_t));
  sp_hash = hash_bytes(sp_hash, &state.diffuse.sharpness, sizeof(float));
  sp_hash = hash_bytes(sp_hash, &state.diffuse.regularization, sizeof(float));
  sp_hash = hash_bytes(sp_hash, &state.diffuse.anisotropy, sizeof(float));
  sp_hash = hash_bytes(sp_hash, &state.diffuse.speed, sizeof(float));
  sp_hash = hash_bytes(sp_hash, &state.atrous.enabled, sizeof(bool));
  sp_hash = hash_bytes(sp_hash, state.atrous.luma_gain, sizeof(state.atrous.luma_gain));

  const bool has_spatial = state.denoiseprofile.enabled ||
                           (state.diffuse.enabled && state.diffuse.iterations > 0) ||
                           state.atrous.enabled;

  if (has_spatial && spatial_cache_valid_ && same_front && sp_hash == cached_spatial_hash_) {
    cur_in = buf_spatial_cache_;
  } else {
    // 3. Dual-Scale SRAM Denoise Profiled (half4: 2 RAM passes instead of 4!)
    if (state.denoiseprofile.enabled) {
      const float base_sigma = std::sqrt(std::max(state.denoiseprofile.a[1], 1e-6f)) *
                               state.denoiseprofile.strength;
      const float str = std::clamp(state.denoiseprofile.strength * 0.65f, 0.0f, 1.0f);
      DimUniforms du12{work_w, work_h, 0, 0, base_sigma * 0.35f, base_sigma * 1.15f, str, 0.0f};
      [enc setComputePipelineState:pso_denoise_dual_];
      [enc setBuffer:cur_in offset:0 atIndex:0];
      [enc setBuffer:cur_out offset:0 atIndex:1];
      [enc setBytes:&du12 length:sizeof(du12) atIndex:2];
      dispatch_2d(enc, work_w, work_h);
      stats.dispatch_count++;
      stats.spatial_passes++;
      swap_buf();

      if (state.denoiseprofile.scales >= 3) {
        DimUniforms du4{work_w, work_h, 4, 0, base_sigma * 0.09f, base_sigma * 0.30f, str, 0.0f};
        [enc setComputePipelineState:pso_denoise_coarse_];
        [enc setBuffer:cur_in offset:0 atIndex:0];
        [enc setBuffer:cur_out offset:0 atIndex:1];
        [enc setBytes:&du4 length:sizeof(du4) atIndex:2];
        dispatch_2d(enc, work_w, work_h);
        stats.dispatch_count++;
        stats.spatial_passes++;
        swap_buf();
      }
    }

    // 4. SRAM Temporal-Blocked Diffuse/Sharpen PDE (4 iters per 1 RAM pass -> 4x less BW!)
    if (state.diffuse.enabled && state.diffuse.iterations > 0) {
      int rem = std::clamp(state.diffuse.iterations, 1, 16);
      while (rem > 0) {
        int chunk = std::min(rem, 4);
        DimUniforms du{work_w, work_h, uint32_t(chunk), 0,
                       state.diffuse.sharpness,
                       state.diffuse.regularization,
                       state.diffuse.anisotropy,
                       std::max(state.diffuse.speed, 0.15f)};
        [enc setComputePipelineState:pso_diffuse_sram4_];
        [enc setBuffer:cur_in offset:0 atIndex:0];
        [enc setBuffer:cur_out offset:0 atIndex:1];
        [enc setBytes:&du length:sizeof(du) atIndex:2];
        dispatch_2d(enc, work_w, work_h);
        stats.dispatch_count++;
        stats.spatial_passes++;
        swap_buf();
        rem -= chunk;
      }
    }

    // 5. Dual-Scale SRAM À-Trous Contrast Equalizer (1 RAM pass instead of 3!)
    if (state.atrous.enabled) {
      DimUniforms du{work_w, work_h, 0, 0,
                     state.atrous.luma_gain[0],
                     state.atrous.luma_gain[1],
                     0.15f, 0.0f};
      [enc setComputePipelineState:pso_atrous_dual_];
      [enc setBuffer:cur_in offset:0 atIndex:0];
      [enc setBuffer:cur_out offset:0 atIndex:1];
      [enc setBytes:&du length:sizeof(du) atIndex:2];
      dispatch_2d(enc, work_w, work_h);
      stats.dispatch_count++;
      stats.spatial_passes++;
      swap_buf();
    }

    if (has_spatial) {
      if (cur_in == buf_ping_) {
        std::swap(buf_ping_, buf_spatial_cache_);
        cur_in = buf_spatial_cache_;
        cur_out = buf_ping_;
      } else if (cur_in == buf_pong_) {
        std::swap(buf_pong_, buf_spatial_cache_);
        cur_in = buf_spatial_cache_;
        cur_out = buf_pong_;
      }
      spatial_cache_valid_ = true;
      cached_spatial_hash_ = sp_hash;
    }
  }

  // 6. 1/4-Res Edge-Preserving Tone Equalizer Map (~0.5ms total, applied inside FUSED shader!)
  if (state.toneequal.enabled) {
    uint64_t te_h = hash_bytes(sp_hash, &state.toneequal.exposure_boost, sizeof(float));
    te_h = hash_bytes(te_h, &state.toneequal.feathering, sizeof(float));
    if (!same_front || te_h != cached_te_hash_) {
      ToneEqUniforms tu{work_w, work_h, te_map_w_, te_map_h_,
                        state.toneequal.exposure_boost,
                        std::max(state.toneequal.feathering, 0.25f), 0.0f, 0.0f};
      [enc setComputePipelineState:pso_te_q4_ext_];
      [enc setBuffer:cur_in offset:0 atIndex:0];
      [enc setBuffer:buf_te_q4_a_ offset:0 atIndex:1];
      [enc setBytes:&tu length:sizeof(tu) atIndex:2];
      dispatch_2d(enc, te_map_w_, te_map_h_);

      [enc setComputePipelineState:pso_te_q4_h_];
      [enc setBuffer:buf_te_q4_a_ offset:0 atIndex:0];
      [enc setBuffer:buf_te_q4_b_ offset:0 atIndex:1];
      [enc setBytes:&tu length:sizeof(tu) atIndex:2];
      dispatch_2d(enc, te_map_w_, te_map_h_);

      [enc setComputePipelineState:pso_te_q4_v_];
      [enc setBuffer:buf_te_q4_b_ offset:0 atIndex:0];
      [enc setTexture:tex_te_q4_ atIndex:0];
      [enc setBytes:&tu length:sizeof(tu) atIndex:1];
      dispatch_2d(enc, te_map_w_, te_map_h_);

      stats.dispatch_count += 3;
      cached_te_hash_ = te_h;
    }
  }

  // 7. 100% GPU Drawn Masks (R16F half + geometry cache)
  auto mask_geom_hash = [&](const ModuleMask& m) -> uint64_t {
    if (!m.enabled || m.shapes.empty()) return 0;
    uint64_t h = (uint64_t(work_w) << 32) ^ uint64_t(work_h) ^ 0x9e3779b97f4a7c15ULL;
    for (const auto& s : m.shapes) {
      h = hash_bytes(h, &s.kind, sizeof(s.kind));
      h = hash_bytes(h, &s.cx, sizeof(float) * 7);
      h = hash_bytes(h, &s.invert, sizeof(bool));
      if (!s.points.empty()) h = hash_bytes(h, s.points.data(), s.points.size() * sizeof(float));
    }
    return h ? h : 1;
  };
  uint64_t h_exp = mask_geom_hash(state.exposure.mask);
  if (h_exp && h_exp != cached_mask_exp_hash_) {
    encode_mask(enc, state.exposure.mask, buf_mask_exp_, work_w, work_h,
                stats.dispatch_count, stats.mask_passes);
    cached_mask_exp_hash_ = h_exp;
  }
  uint64_t h_cb = mask_geom_hash(state.colorbalancergb.mask);
  if (h_cb && h_cb != cached_mask_cb_hash_) {
    encode_mask(enc, state.colorbalancergb.mask, buf_mask_cb_, work_w, work_h,
                stats.dispatch_count, stats.mask_passes);
    cached_mask_cb_hash_ = h_cb;
  }

  // 8. Runtime-Compiled Fused Pointwise + ToneEQ + Output Pack (1 single register pass!)
  uint32_t stage_bits = 0, mask_bits = 0;
  FusedPointwiseUniforms fu{};
  fill_fused_uniforms(state, work_w, work_h, drawable_tex != nil, pack_16bit, stage_bits, mask_bits, fu);
  id<MTLTexture> ane_tex = (ane_mask_tex_ != nil) ? ane_mask_tex_ : ane_->dummy_mask_texture();

  if (state.enable_fusion) {
    stats.used_fusion = true;
    id<MTLComputePipelineState> pso = fuser_->get_fused_pipeline(stage_bits, mask_bits, stats.fused_ops_count);
    [enc setComputePipelineState:pso];
    [enc setBuffer:cur_in offset:0 atIndex:0];
    // Write straight into custom_out_buf or buf_out_pack_ (MTLStorageModeShared) — ZERO extra pack pass!
    id<MTLBuffer> out_target = custom_out_buf ? custom_out_buf : buf_out_pack_;
    id<MTLBuffer> dst_buf = (drawable_tex == nil) ? out_target : cur_out;
    [enc setBuffer:dst_buf offset:0 atIndex:1];
    [enc setBytes:&fu length:sizeof(fu) atIndex:2];
    [enc setBuffer:buf_mask_exp_ offset:0 atIndex:3];
    [enc setBuffer:buf_mask_cb_ offset:0 atIndex:4];
    [enc setTexture:ane_tex atIndex:0];
    [enc setTexture:tex_te_q4_ atIndex:1];
    dispatch_2d(enc, work_w, work_h);
    stats.dispatch_count++;
    if (drawable_tex != nil) {
      swap_buf();
      DimUniforms bu{work_w, work_h, 0, 0, 0, 0, 0, 0};
      [enc setComputePipelineState:pso_blit_h4_];
      [enc setBuffer:cur_in offset:0 atIndex:0];
      [enc setTexture:drawable_tex atIndex:0];
      [enc setBytes:&bu length:sizeof(bu) atIndex:1];
      dispatch_2d(enc, uint32_t(drawable_tex.width), uint32_t(drawable_tex.height));
      stats.dispatch_count++;
    }
  } else {
    stats.used_fusion = false;
    stats.fused_ops_count = 0;
    const uint32_t order[] = {
        STAGE_TONEEQUAL, STAGE_EXPOSURE, STAGE_COLORIN, STAGE_CHANNELMIXER, STAGE_COLORBALANCERGB,
        STAGE_ANE_MASK, STAGE_FILMICRGB, STAGE_AGX, STAGE_COLOROUT_SRGB, STAGE_COLOROUT_EDR};
    for (uint32_t bit : order) {
      if (!(stage_bits & bit)) continue;
      id<MTLComputePipelineState> pso = fuser_->get_single_stage_pipeline(bit, mask_bits);
      [enc setComputePipelineState:pso];
      [enc setBuffer:cur_in offset:0 atIndex:0];
      [enc setBuffer:cur_out offset:0 atIndex:1];
      [enc setBytes:&fu length:sizeof(fu) atIndex:2];
      [enc setBuffer:buf_mask_exp_ offset:0 atIndex:3];
      [enc setBuffer:buf_mask_cb_ offset:0 atIndex:4];
      [enc setTexture:ane_tex atIndex:0];
      [enc setTexture:tex_te_q4_ atIndex:1];
      dispatch_2d(enc, work_w, work_h);
      stats.dispatch_count++;
      swap_buf();
    }
    DimUniforms pu{work_w, work_h, 0, 0, 0, 0, 0, 0};
    [enc setComputePipelineState:(pack_16bit ? pso_pack16_h4_ : pso_pack8_h4_)];
    [enc setBuffer:cur_in offset:0 atIndex:0];
    [enc setBuffer:buf_out_pack_ offset:0 atIndex:1];
    [enc setBytes:&pu length:sizeof(pu) atIndex:2];
    dispatch_2d(enc, work_w, work_h);
    stats.dispatch_count++;
  }

  [enc endEncoding];

  stats.cpu_islands = 0;
  stats.host_device_copies = 0;
  stats.out_width = work_w;
  stats.out_height = work_h;

  if (on_done != nil) {
    PipeStats captured = stats;
    [cb addCompletedHandler:^(id<MTLCommandBuffer> completed) {
      PipeStats fin = captured;
      fin.gpu_ms = (completed.GPUEndTime > completed.GPUStartTime)
                       ? ((completed.GPUEndTime - completed.GPUStartTime) * 1000.0)
                       : (now_ms() - t0);
      fin.wall_ms = now_ms() - t0;
      fin.peak_rss_mb = current_rss_mb();
      on_done(fin);
    }];
    [cb commit];
    return true;
  }

  [cb commit];
  [cb waitUntilCompleted];

  stats.gpu_ms = (cb.GPUEndTime > cb.GPUStartTime)
                     ? ((cb.GPUEndTime - cb.GPUStartTime) * 1000.0)
                     : (now_ms() - t0);
  stats.wall_ms = now_ms() - t0;
  stats.peak_rss_mb = current_rss_mb();
  return true;
}

const void* MetalEngine::output_pixels() const {
  return buf_out_pack_ ? buf_out_pack_.contents : nullptr;
}

}  // namespace bt
