#import "metal/metal_engine.h"
#import <Foundation/Foundation.h>
#include <mach-o/dyld.h>
#include <mach/mach.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <vector>

namespace bt {

std::string resolve_metallib_path(const std::string& explicit_hint) {
  namespace fs = std::filesystem;
  if (!explicit_hint.empty() && fs::exists(explicit_hint)) return explicit_hint;
  if (const char* env_p = std::getenv("BLAZINGTABLE_METALLIB"); env_p && env_p[0]) {
    if (fs::exists(env_p)) return std::string(env_p);
  }
  uint32_t sz = 0;
  _NSGetExecutablePath(nullptr, &sz);
  std::string exe(sz, '\0');
  if (_NSGetExecutablePath(exe.data(), &sz) == 0) {
    std::error_code ec;
    fs::path exe_p = fs::canonical(fs::path(exe.c_str()), ec);
    if (ec) exe_p = fs::path(exe.c_str());
    const fs::path exe_dir = exe_p.parent_path();
    const fs::path candidates[] = {
        exe_dir / "spatial_kernels.metallib",
        exe_dir / ".." / "share" / "blazingtable" / "spatial_kernels.metallib",
        exe_dir / ".." / "Resources" / "spatial_kernels.metallib",
        fs::path("/opt/homebrew/share/blazingtable/spatial_kernels.metallib"),
        fs::path("/usr/local/share/blazingtable/spatial_kernels.metallib"),
    };
    for (const auto& c : candidates) {
      if (fs::exists(c, ec)) return c.lexically_normal().string();
    }
    return (exe_dir / "spatial_kernels.metallib").string();
  }
  return "spatial_kernels.metallib";
}

namespace {

static double now_ms() {
  using clk = std::chrono::steady_clock;
  return std::chrono::duration<double, std::milli>(clk::now().time_since_epoch()).count();
}

static double current_rss_mb() {
  mach_task_basic_info info;
  mach_msg_type_number_t count = MACH_TASK_BASIC_INFO_COUNT;
  if (task_info(mach_task_self(), MACH_TASK_BASIC_INFO, (task_info_t)&info, &count) == KERN_SUCCESS) {
    return double(info.resident_size) / (1024.0 * 1024.0);
  }
  return 0.0;
}

// GPU uniform structs matching p0_fp32_kernels.metal EXACTLY
struct RawPrepFP32UniformsGPU {
  uint32_t raw_width, raw_height, crop_left, crop_top;
  uint32_t out_width, out_height, cfa_pattern, hl_enabled;
  float black[4];
  float wb_mul[4];
  float white, hl_clip, rcd_inv_scale, _pad;
};

struct FlipCropUniformsGPU {
  uint32_t src_w, src_h, dst_w, dst_h, flip_mode, _pad0;
  float cx, cy, cw, ch;
};

struct MaskShapeF32GPU {
  uint32_t kind, pt_offset, pt_count, state;
  float cx, cy, rx, ry, rotation, feather, opacity, _pad;
};

struct MaskEvalUniformsGPU {
  uint32_t width, height, mask_mode, mask_combine;
  uint32_t shape_count, blendif, raster_w, raster_h;
  uint32_t raster_invert, flip_mode;
  float opacity, crop_cx, crop_cy, crop_cw, crop_ch, _pad0;
  float blendif_params[64];
  float blendif_boost[16];
};

struct ExposureInstUniformsGPU {
  uint32_t width, height, has_mask, blend_mode;
  float black, scale, opacity, _pad;
};

struct Mat3UniformsGPU {
  uint32_t width, height, has_mask, clip_neg;
  float row0[4], row1[4], row2[4];
  float gamut, opacity, _pad0, _pad1;
};

struct ColorEqualUniformsGPU {
  uint32_t width, height, has_mask;
  float opacity, threshold, smoothing_hue, hue_shift_rad, _pad0;
  float sat[8], hue[8], bright[8];
};

struct ColorBalanceRGBUniformsGPU {
  uint32_t width, height, has_mask, blend_mode;
  float opacity;
  float shadows_Y, shadows_C, shadows_H;
  float midtones_Y, midtones_C, midtones_H;
  float highlights_Y, highlights_C, highlights_H;
  float global_Y, global_C, global_H;
  float shadows_weight, white_fulcrum, highlights_weight;
  float chroma_shadows, chroma_midtones, chroma_highlights, chroma_global;
  float sat_shadows, sat_midtones, sat_highlights, sat_global;
  float brill_shadows, brill_midtones, brill_highlights, brill_global;
  float mask_grey_fulcrum, vibrance, grey_fulcrum, contrast, hue_angle_rad, _pad0;
};

struct AgXUniformsGPU {
  uint32_t width, height;
  float look_lift, look_slope, look_brightness, look_saturation, look_hue_mix;
  float black_ev, white_ev, pivot_x, pivot_y, contrast, toe_power, shoulder_power, gamma;
  float target_black, target_white, _pad0, _pad1, _pad2;
  float inset_row0[4], inset_row1[4], inset_row2[4];
  float outset_row0[4], outset_row1[4], outset_row2[4];
};

struct SigmoidUniformsGPU {
  uint32_t width, height, color_processing;
  float contrast, skew, white_target, black_target, hue_preservation;
  float inset_row0[4], inset_row1[4], inset_row2[4];
  float outset_row0[4], outset_row1[4], outset_row2[4];
};

struct FilmicUniformsGPU {
  uint32_t width, height;
  float grey_source, black_ev, white_ev, contrast, saturation, output_power;
};

struct ColorOutUniformsGPU {
  uint32_t width, height, transfer_mode, _pad0;
  float row0[4], row1[4], row2[4];
};

struct SpatialF32UniformsGPU {
  uint32_t width, height, param0, param1;
  float f0, f1, f2, f3;
};

struct ToneEqApplyF32UniformsGPU {
  uint32_t width, height;
  float ev[9];
  float exposure_boost;
};

struct ToneEqBlurUniformsGPU {
  uint32_t full_w, full_h, map_w, map_h;
  float exposure_boost, sigma_range, _pad0, _pad1;
};

struct AiRawDenoiseUniformsGPU {
  uint32_t raw_width, raw_height, crop_left, crop_top;
  uint32_t width, height, cfa_pattern;
  float strength, blend, white;
  float _align_pad[2];
  float black[4];
};

struct AiPreviewUniformsGPU {
  uint32_t src_w, src_h, dst_w, dst_h;
};

struct AiMaskRefineUniformsGPU {
  uint32_t width, height, raw_mask_w, raw_mask_h;
  uint32_t invert, has_box, has_fg_seed, _pad0;
  float feather, opacity;
  float _align_pad[2];
  float box[4];
  float fg_color[4];
  float bg_color[4];
};

struct AiRgbDenoiseUniformsGPU {
  uint32_t width, height, step_stride;
  float luma_sigma, chroma_sigma, detail_recovery, _pad0, _pad1;
};

struct AiMetalFxBridgeUniformsGPU {
  uint32_t width, height;
  float sharpness, _pad0;
};

// Exact linear working Rec2020 -> Output Color Spaces (D65)
static constexpr float kRec2020ToSrgb[9] = {
     1.6604910f, -0.5876411f, -0.0728499f,
    -0.1245505f,  1.1328999f, -0.0083494f,
    -0.0181508f, -0.1005789f,  1.1187297f,
};
static constexpr float kRec2020ToDisplayP3[9] = {
     1.3435782f, -0.2821797f, -0.0613986f,
    -0.0652975f,  1.0757879f, -0.0104905f,
     0.0028218f, -0.0195985f,  1.0167767f,
};
static constexpr float kRec2020ToAdobeRGB[9] = {
     1.1797160f, -0.1292556f, -0.0504604f,
    -0.0000000f,  1.0000000f,  0.0000000f,
    -0.0183735f, -0.0445770f,  1.0629505f,
};
static constexpr float kIdentity3[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};

// Rec2020 <-> XYZ (D65) for exact CAT16 chromatic adaptation in channelmixerrgb
static constexpr float kRec2020ToXYZ[9] = {
    0.6369580f, 0.1446169f, 0.1688810f,
    0.2627002f, 0.6779981f, 0.0593017f,
    0.0000000f, 0.0280727f, 1.0609851f,
};
static constexpr float kXYZToRec2020[9] = {
     1.7166512f, -0.3556708f, -0.2533663f,
    -0.6666844f,  1.6164812f,  0.0157685f,
     0.0176399f, -0.0427706f,  0.9421031f,
};
static constexpr float kCAT16[9] = {
     0.401288f,  0.650173f, -0.051461f,
    -0.250268f,  1.204414f,  0.045854f,
    -0.002079f,  0.048952f,  0.953127f,
};
static constexpr float kCAT16Inv[9] = {
     1.8620679f, -1.0112546f,  0.1491868f,
     0.3875265f,  0.6214474f, -0.0089740f,
    -0.0158415f, -0.0341229f,  1.0499644f,
};

static void mat3_mul(const float A[9], const float B[9], float C[9]) {
  for (int r = 0; r < 3; ++r) {
    for (int c = 0; c < 3; ++c) {
      C[r * 3 + c] = A[r * 3 + 0] * B[0 * 3 + c] +
                     A[r * 3 + 1] * B[1 * 3 + c] +
                     A[r * 3 + 2] * B[2 * 3 + c];
    }
  }
}

static bool mat3_inv(const float m[9], float inv[9]) {
  const double a = m[0], b = m[1], c = m[2];
  const double d = m[3], e = m[4], f = m[5];
  const double g = m[6], h = m[7], i = m[8];
  const double det = a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g);
  if (std::fabs(det) < 1e-12) return false;
  const double id = 1.0 / det;
  inv[0] = float((e * i - f * h) * id);
  inv[1] = float((c * h - b * i) * id);
  inv[2] = float((b * f - c * e) * id);
  inv[3] = float((f * g - d * i) * id);
  inv[4] = float((a * i - c * g) * id);
  inv[5] = float((c * d - a * f) * id);
  inv[6] = float((d * h - e * g) * id);
  inv[7] = float((b * g - a * h) * id);
  inv[8] = float((a * e - b * d) * id);
  return true;
}

static void mat3_vec(const float M[9], const float v[3], float o[3]) {
  o[0] = M[0] * v[0] + M[1] * v[1] + M[2] * v[2];
  o[1] = M[3] * v[0] + M[4] * v[1] + M[5] * v[2];
  o[2] = M[6] * v[0] + M[7] * v[1] + M[8] * v[2];
}

static void compute_channelmixerrgb_matrix(const ChannelMixerRGBParams& p, float out_m[9]) {
  // Start with user RGB channel mixer matrix
  float user_m[9];
  std::memcpy(user_m, p.matrix, sizeof(user_m));

  // If adaptation enabled (CAT16/Bradford) & custom/daylight illuminant xy differs from D65
  if (p.adaptation != 4 && p.y > 0.05f && p.x > 0.05f) {
    float src_xyz[3] = {p.x / p.y, 1.0f, (1.0f - p.x - p.y) / p.y};
    float d65_xyz[3] = {0.95047f, 1.00000f, 1.08883f};
    float src_lms[3], dst_lms[3];
    mat3_vec(kCAT16, src_xyz, src_lms);
    mat3_vec(kCAT16, d65_xyz, dst_lms);
    float diag[9] = {
        dst_lms[0] / std::max(src_lms[0], 1e-5f), 0, 0,
        0, dst_lms[1] / std::max(src_lms[1], 1e-5f), 0,
        0, 0, dst_lms[2] / std::max(src_lms[2], 1e-5f),
    };
    float t1[9], cat_xyz[9], t2[9], cat_rec2020[9];
    mat3_mul(diag, kCAT16, t1);
    mat3_mul(kCAT16Inv, t1, cat_xyz);
    mat3_mul(cat_xyz, kRec2020ToXYZ, t2);
    mat3_mul(kXYZToRec2020, t2, cat_rec2020);
    mat3_mul(user_m, cat_rec2020, out_m);
  } else {
    std::memcpy(out_m, user_m, sizeof(user_m));
  }
}

static void build_inset_matrix(float r_in, float g_in, float b_in, float out_m[9]) {
  // Simple purity-preserving primaries inset (moves R/G/B slightly toward neutral white)
  const float r = std::clamp(r_in, 0.0f, 0.9f);
  const float g = std::clamp(g_in, 0.0f, 0.9f);
  const float b = std::clamp(b_in, 0.0f, 0.9f);
  out_m[0] = 1.0f - r; out_m[1] = 0.5f * g; out_m[2] = 0.5f * b;
  out_m[3] = 0.5f * r; out_m[4] = 1.0f - g; out_m[5] = 0.5f * b;
  out_m[6] = 0.5f * r; out_m[7] = 0.5f * g; out_m[8] = 1.0f - b;
  for (int row = 0; row < 3; ++row) {
    float s = out_m[row * 3 + 0] + out_m[row * 3 + 1] + out_m[row * 3 + 2];
    if (std::fabs(s) > 1e-5f) {
      out_m[row * 3 + 0] /= s;
      out_m[row * 3 + 1] /= s;
      out_m[row * 3 + 2] /= s;
    }
  }
}

static void set_mat3_rows(float r0[4], float r1[4], float r2[4], const float m[9]) {
  r0[0] = m[0]; r0[1] = m[1]; r0[2] = m[2]; r0[3] = 0.0f;
  r1[0] = m[3]; r1[1] = m[4]; r1[2] = m[5]; r1[3] = 0.0f;
  r2[0] = m[6]; r2[1] = m[7]; r2[2] = m[8]; r2[3] = 0.0f;
}

static void dispatch_2d(id<MTLComputeCommandEncoder> enc,
                        id<MTLComputePipelineState> pso,
                        uint32_t w, uint32_t h,
                        uint32_t tw = 16, uint32_t th = 16) {
  [enc setComputePipelineState:pso];
  MTLSize tg = MTLSizeMake(tw, th, 1);
  MTLSize grid = MTLSizeMake((w + tw - 1) / tw, (h + th - 1) / th, 1);
  [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];
}

static uint32_t resolve_effective_flip(const FlipParams& fp, const RawImageInfo& info) {
  if (!fp.enabled) return 0u;
  if (fp.orientation < 0) return uint32_t(info.flip);
  // darktable dt_image_orientation_t -> our flip_mode
  if (fp.orientation == 3) return 3u;
  if (fp.orientation == 5) return 5u;
  if (fp.orientation == 6) return 6u;
  return 0u;
}

}  // namespace

MetalEngine::MetalEngine() = default;
MetalEngine::~MetalEngine() = default;

bool MetalEngine::init(const std::string& metallib_path, std::string& err) {
  id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
  if (!dev) {
    err = "No Apple Silicon Metal device found";
    return false;
  }
  id<MTLCommandQueue> q = [dev newCommandQueue];
  if (!q) {
    err = "Failed to create Metal command queue";
    return false;
  }
  return init_shared(dev, q, metallib_path, err);
}

bool MetalEngine::init_shared(id<MTLDevice> dev,
                              id<MTLCommandQueue> shared_q,
                              const std::string& metallib_path,
                              std::string& err) {
  device_ = dev;
  queue_ = shared_q;
  if (!device_ || !queue_) {
    err = "Invalid Metal device or command queue";
    return false;
  }

  NSError* nserr = nil;
  NSURL* url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:metallib_path.c_str()]];
  spatial_lib_ = [device_ newLibraryWithURL:url error:&nserr];
  if (!spatial_lib_) {
    err = std::string("Failed to load spatial_kernels.metallib at '") + metallib_path + "': " +
          (nserr ? nserr.localizedDescription.UTF8String : "unknown");
    return false;
  }

  auto make_pso = [&](NSString* name) -> id<MTLComputePipelineState> {
    id<MTLFunction> fn = [spatial_lib_ newFunctionWithName:name];
    if (!fn) {
      err = std::string("Missing Metal kernel: ") + name.UTF8String;
      return nil;
    }
    NSError* pe = nil;
    id<MTLComputePipelineState> pso = [device_ newComputePipelineStateWithFunction:fn error:&pe];
    if (!pso) {
      err = std::string("PSO compile failed for ") + name.UTF8String + ": " +
            (pe ? pe.localizedDescription.UTF8String : "unknown");
    }
    return pso;
  };

  if (!(pso_rcd_f4_ = make_pso(@"rawprepare_rcd_singlepass_sram_f4"))) return false;
  if (!(pso_flip_crop_f4_ = make_pso(@"flip_crop_scale_f4"))) return false;
  if (!(pso_mask_eval_f4_ = make_pso(@"mask_eval_f4"))) return false;
  if (!(pso_colorin_f4_ = make_pso(@"colorin_f4"))) return false;
  if (!(pso_exposure_f4_ = make_pso(@"exposure_inst_f4"))) return false;
  if (!(pso_te_ext_f4_ = make_pso(@"toneequal_q4_extract_f4"))) return false;
  if (!(pso_te_q4_h_ = make_pso(@"toneequal_filter_q4_h"))) return false;
  if (!(pso_te_q4_v_ = make_pso(@"toneequal_filter_q4_v"))) return false;
  if (!(pso_te_apply_f4_ = make_pso(@"toneequal_apply_f4"))) return false;
  if (!(pso_denoise_f4_ = make_pso(@"denoise_dual_sram_f4"))) return false;
  if (!(pso_diffuse_f4_ = make_pso(@"diffuse_sram4_f4"))) return false;
  if (!(pso_chmix_f4_ = make_pso(@"channelmixerrgb_f4"))) return false;
  if (!(pso_colorequal_f4_ = make_pso(@"colorequal_f4"))) return false;
  if (!(pso_cbrgb_f4_ = make_pso(@"colorbalancergb_inst_f4"))) return false;
  if (!(pso_agx_f4_ = make_pso(@"agx_f4"))) return false;
  if (!(pso_sigmoid_f4_ = make_pso(@"sigmoid_f4"))) return false;
  if (!(pso_filmic_f4_ = make_pso(@"filmicrgb_f4"))) return false;
  if (!(pso_pack16_f4_ = make_pso(@"colorout_pack16_f4"))) return false;
  if (!(pso_pack8_f4_ = make_pso(@"colorout_pack8_f4"))) return false;
  if (!(pso_blit_f4_ = make_pso(@"colorout_blit_f4"))) return false;

  // v0.3.0 Native Apple Silicon AI PSOs
  if (!(pso_ai_raw_denoise_ = make_pso(@"raw_bayer_denoise_u16"))) return false;
  if (!(pso_ai_preview_bgra_ = make_pso(@"ai_preview_bgra8_from_f4"))) return false;
  if (!(pso_ai_mask_refine_ = make_pso(@"ai_mask_guided_refine_f4"))) return false;
  if (!(pso_ai_rgb_denoise_ = make_pso(@"ai_rgb_denoise_f4"))) return false;
  if (!(pso_ai_dwt_recover_ = make_pso(@"ai_dwt_detail_recover_f4"))) return false;
  if (!(pso_mfx_buf_to_tex_ = make_pso(@"buf_f4_to_tex_f4"))) return false;
  if (!(pso_mfx_tex_to_buf_ = make_pso(@"tex_f4_to_buf_f4_sharpen"))) return false;

  buf_dummy_f32_ = [device_ newBufferWithLength:64 options:MTLResourceStorageModePrivate];
  buf_audit_ = [device_ newBufferWithLength:sizeof(uint32_t) * 2 options:MTLResourceStorageModeShared];

  fuser_ = std::make_unique<ShaderGraphFuser>(device_);
  ane_ = std::make_unique<AneEngine>(device_);
  return true;
}

bool MetalEngine::load_raw(const std::string& path, std::string& err) {
  demosaic_cache_valid_ = false;
  raster_cache_.clear();
  return load_raw_zero_copy(device_, path, raw_, err);
}

void MetalEngine::set_preloaded_raw(LoadedRaw&& raw) {
  demosaic_cache_valid_ = false;
  raster_cache_.clear();
  raw_ = std::move(raw);
}

bool MetalEngine::ensure_buffers(uint32_t full_w, uint32_t full_h,
                                 uint32_t work_w, uint32_t work_h) {
  const MTLResourceOptions priv = MTLResourceStorageModePrivate;
  const MTLResourceOptions shared = MTLResourceStorageModeShared;

  if (full_w != alloc_full_w_ || full_h != alloc_full_h_) {
    const size_t full_f4 = size_t(full_w) * full_h * sizeof(float) * 4;
    buf_demosaic_f4_ = [device_ newBufferWithLength:full_f4 options:priv];
    alloc_full_w_ = full_w;
    alloc_full_h_ = full_h;
    demosaic_cache_valid_ = false;
  }

  if (work_w != alloc_work_w_ || work_h != alloc_work_h_) {
    const size_t npix = size_t(work_w) * work_h;
    buf_ping_f4_ = [device_ newBufferWithLength:npix * sizeof(float) * 4 options:priv];
    buf_pong_f4_ = [device_ newBufferWithLength:npix * sizeof(float) * 4 options:priv];
    buf_orig_f4_ = [device_ newBufferWithLength:npix * sizeof(float) * 4 options:priv];
    buf_mask_f32_ = [device_ newBufferWithLength:npix * sizeof(float) options:shared];
    const size_t out_bytes = npix * sizeof(uint16_t) * 4;
    if (out_bytes > alloc_out_pack_bytes_ || !buf_out_pack_) {
      buf_out_pack_ = [device_ newBufferWithLength:out_bytes options:shared];
      alloc_out_pack_bytes_ = out_bytes;
    }

    te_map_w_ = std::max(1u, (work_w + 3u) / 4u);
    te_map_h_ = std::max(1u, (work_h + 3u) / 4u);
    const size_t te_bytes = size_t(te_map_w_) * te_map_h_ * sizeof(float);
    buf_te_q4_a_ = [device_ newBufferWithLength:te_bytes options:priv];
    buf_te_q4_b_ = [device_ newBufferWithLength:te_bytes options:priv];
    MTLTextureDescriptor* td =
        [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatR32Float
                                                           width:te_map_w_
                                                          height:te_map_h_
                                                       mipmapped:NO];
    td.storageMode = MTLStorageModePrivate;
    td.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
    tex_te_q4_ = [device_ newTextureWithDescriptor:td];

    alloc_work_w_ = work_w;
    alloc_work_h_ = work_h;
  }
  return true;
}

bool MetalEngine::ensure_rasters(const PipeState& state, std::string& err) {
  namespace fs = std::filesystem;
  for (const auto& rf : state.rasterfiles) {
    if (!rf.enabled) continue;
    std::string dir = !raster_root_override_.empty() ? raster_root_override_ : rf.path;
    std::string full_path = !dir.empty() ? (fs::path(dir) / rf.file).string() : rf.file;
    auto it = raster_cache_.find(rf.multi_priority);
    if (it != raster_cache_.end() && it->second.path == full_path) continue;
    LoadedRaster lr;
    lr.path = full_path;
    if (!load_raster_mask_zero_copy(device_, full_path,
                                    raw_.info.rawprepare_width, raw_.info.rawprepare_height,
                                    lr.buf, lr.w, lr.h, err)) {
      return false;
    }
    raster_cache_[rf.multi_priority] = std::move(lr);
  }
  return true;
}

void MetalEngine::encode_mask_f4(id<MTLComputeCommandEncoder> enc,
                                 id<MTLBuffer> img_buf,
                                 const ModuleMask& mask,
                                 uint32_t w,
                                 uint32_t h,
                                 uint32_t flip_mode,
                                 const CropParams& crop,
                                 uint32_t& dispatch_count,
                                 uint32_t& mask_passes) {
  std::vector<MaskShapeF32GPU> gpu_shapes;
  std::vector<float> verts;
  for (const auto& s : mask.shapes) {
    MaskShapeF32GPU gs{};
    gs.kind = uint32_t(s.kind);
    gs.pt_offset = uint32_t(verts.size() / 2);
    gs.pt_count = uint32_t(s.points.size() / 2);
    gs.state = s.state | (s.invert ? MASK_STATE_INVERSE : 0u);
    gs.cx = s.cx;
    gs.cy = s.cy;
    gs.rx = s.rx;
    gs.ry = s.ry;
    gs.rotation = s.rotation;
    gs.feather = s.feather;
    gs.opacity = s.opacity;
    gpu_shapes.push_back(gs);
    verts.insert(verts.end(), s.points.begin(), s.points.end());
  }
  if (gpu_shapes.empty()) gpu_shapes.push_back(MaskShapeF32GPU{});
  if (verts.empty()) verts.resize(2, 0.0f);

  id<MTLBuffer> shape_buf = [device_ newBufferWithBytes:gpu_shapes.data()
                                                 length:gpu_shapes.size() * sizeof(MaskShapeF32GPU)
                                                options:MTLResourceStorageModeShared];
  id<MTLBuffer> vert_buf = [device_ newBufferWithBytes:verts.data()
                                                length:verts.size() * sizeof(float)
                                               options:MTLResourceStorageModeShared];

  MaskEvalUniformsGPU mu{};
  mu.width = w;
  mu.height = h;
  mu.mask_mode = mask.has_blend ? mask.blend.mask_mode : (mask.shapes.empty() ? 0u : 2u);
  if (mask.parametric.enabled) mu.mask_mode |= 4u;
  mu.mask_combine = mask.has_blend ? mask.blend.mask_combine : (mask.invert ? 1u : 0u);
  mu.shape_count = uint32_t(mask.shapes.size());
  mu.blendif = mask.blend.blendif;
  mu.opacity = mask.has_blend ? std::clamp(mask.blend.opacity / 100.0f, 0.0f, 1.0f) : mask.opacity;
  mu.flip_mode = flip_mode;
  mu.crop_cx = crop.enabled ? crop.cx : 0.0f;
  mu.crop_cy = crop.enabled ? crop.cy : 0.0f;
  mu.crop_cw = crop.enabled ? crop.cw : 1.0f;
  mu.crop_ch = crop.enabled ? crop.ch : 1.0f;
  std::memcpy(mu.blendif_params, mask.blend.blendif_parameters.data(), sizeof(mu.blendif_params));
  std::memcpy(mu.blendif_boost, mask.blend.blendif_boost_factors.data(), sizeof(mu.blendif_boost));

  id<MTLBuffer> raster_buf = buf_dummy_f32_;
  if (mu.mask_mode & 8u) {
    auto it = raster_cache_.find(mask.blend.raster_mask_instance);
    if (it != raster_cache_.end() && it->second.buf) {
      raster_buf = it->second.buf;
      mu.raster_w = it->second.w;
      mu.raster_h = it->second.h;
      mu.raster_invert = mask.blend.raster_mask_invert ? 1u : 0u;
    }
  }

  [enc setBuffer:img_buf offset:0 atIndex:0];
  [enc setBuffer:buf_mask_f32_ offset:0 atIndex:1];
  [enc setBuffer:shape_buf offset:0 atIndex:2];
  [enc setBuffer:vert_buf offset:0 atIndex:3];
  [enc setBuffer:raster_buf offset:0 atIndex:4];
  [enc setBytes:&mu length:sizeof(mu) atIndex:5];
  dispatch_2d(enc, pso_mask_eval_f4_, w, h);
  dispatch_count += 1;
  mask_passes += 1;
}

bool MetalEngine::compute_ai_mask_into_buf(id<MTLBuffer> img_buf,
                                           const AiMaskSpec& spec,
                                           float opacity,
                                           bool invert_override,
                                           uint32_t w,
                                           uint32_t h,
                                           PipeStats& stats,
                                           std::string& err) {
  const double t0 = now_ms();
  // 1. Render fast BGRA8 preview (<= 768 px) on GPU into zero-copy Shared buffer
  const uint32_t max_side = 768u;
  uint32_t pw = w, ph = h;
  if (std::max(w, h) > max_side) {
    double s = double(max_side) / double(std::max(w, h));
    pw = std::max(16u, uint32_t(std::lround(w * s)));
    ph = std::max(16u, uint32_t(std::lround(h * s)));
  }
  id<MTLBuffer> prev_buf = [device_ newBufferWithLength:size_t(pw) * ph * 4
                                                options:MTLResourceStorageModeShared];
  {
    id<MTLCommandBuffer> pcb = [queue_ commandBuffer];
    id<MTLComputeCommandEncoder> penc = [pcb computeCommandEncoder];
    AiPreviewUniformsGPU pu{w, h, pw, ph};
    [penc setBuffer:img_buf offset:0 atIndex:0];
    [penc setBuffer:prev_buf offset:0 atIndex:1];
    [penc setBytes:&pu length:sizeof(pu) atIndex:2];
    dispatch_2d(penc, pso_ai_preview_bgra_, pw, ph);
    [penc endEncoding];
    [pcb commit];
    [pcb waitUntilCompleted];
    stats.dispatch_count += 1;
  }

  // Sample linear RGB colors at foreground/background prompt points (for guided color affinity)
  AiMaskRefineUniformsGPU ru{};
  ru.width = w;
  ru.height = h;
  ru.invert = (spec.invert ^ invert_override) ? 1u : 0u;
  ru.has_box = spec.has_box ? 1u : 0u;
  ru.feather = spec.feather;
  ru.opacity = std::clamp(opacity, 0.0f, 1.0f);
  for (int i = 0; i < 4; ++i) ru.box[i] = spec.box[i];
  const uint8_t* pbytes = static_cast<const uint8_t*>(prev_buf.contents);
  auto sample_prev_lin = [&](float nx, float ny, float out_rgb[4]) {
    uint32_t x = std::min(pw - 1u, uint32_t(std::clamp(nx, 0.0f, 1.0f) * float(pw)));
    uint32_t y = std::min(ph - 1u, uint32_t(std::clamp(ny, 0.0f, 1.0f) * float(ph)));
    const uint8_t* p = pbytes + (size_t(y) * pw + x) * 4;
    auto to_lin = [](uint8_t c) -> float { float v = float(c) / 255.0f; return v * v; };
    out_rgb[0] = to_lin(p[2]);
    out_rgb[1] = to_lin(p[1]);
    out_rgb[2] = to_lin(p[0]);
    out_rgb[3] = 1.0f;
  };
  for (const auto& pt : spec.points) {
    if (pt.label == 1 && !ru.has_fg_seed) {
      sample_prev_lin(pt.x, pt.y, ru.fg_color);
      ru.has_fg_seed = 1u;
    } else if (pt.label == 0 && ru.bg_color[3] < 0.5f) {
      sample_prev_lin(pt.x, pt.y, ru.bg_color);
    }
  }

  // 2. Run Apple Vision ANE / CoreML SAM 2.1 segmentation
  id<MTLBuffer> coarse_buf = nil;
  uint32_t mw = 0, mh = 0;
  std::string backend;
  double ane_ms = 0.0;
  if (!ane_->compute_ai_mask_f32(pbytes, pw, ph, spec, coarse_buf, mw, mh, backend, ane_ms) || !coarse_buf) {
    err = "AI mask ANE inference failed";
    return false;
  }

  // 3. Full-res Metal 4 Joint Bilateral Guided Refinement into Shared buf_mask_f32_
  ru.raw_mask_w = mw;
  ru.raw_mask_h = mh;
  {
    id<MTLCommandBuffer> rcb = [queue_ commandBuffer];
    id<MTLComputeCommandEncoder> renc = [rcb computeCommandEncoder];
    [renc setBuffer:img_buf offset:0 atIndex:0];
    [renc setBuffer:coarse_buf offset:0 atIndex:1];
    [renc setBuffer:buf_mask_f32_ offset:0 atIndex:2];
    [renc setBytes:&ru length:sizeof(ru) atIndex:3];
    dispatch_2d(renc, pso_ai_mask_refine_, w, h);
    [renc endEncoding];
    [rcb commit];
    [rcb waitUntilCompleted];
    stats.dispatch_count += 1;
    stats.mask_passes += 1;
  }

  // 4. Optional exact 16-bit grayscale PNG export for darktable rasterfile persistence!
  if (!spec.export_png_path.empty()) {
    if (!export_mask_png16(spec.export_png_path,
                           static_cast<const float*>(buf_mask_f32_.contents), w, h, err)) {
      return false;
    }
  }

  stats.used_ane = true;
  stats.ane_ms += ane_ms;
  stats.ai_mask_ms += (now_ms() - t0);
  stats.ai_mask_backend = backend;
  return true;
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
  const double t_wall0 = now_ms();
  if (!has_raw()) {
    err = "No image loaded";
    return false;
  }
  if (!ensure_rasters(state, err)) return false;

  const uint32_t rp_l = (!raw_.info.is_rgb_input && state.rawprepare.enabled) ? uint32_t(std::max(0, state.rawprepare.crop_left)) : 0u;
  const uint32_t rp_t = (!raw_.info.is_rgb_input && state.rawprepare.enabled) ? uint32_t(std::max(0, state.rawprepare.crop_top)) : 0u;
  const uint32_t rp_r = (!raw_.info.is_rgb_input && state.rawprepare.enabled) ? uint32_t(std::max(0, state.rawprepare.crop_right)) : 0u;
  const uint32_t rp_b = (!raw_.info.is_rgb_input && state.rawprepare.enabled) ? uint32_t(std::max(0, state.rawprepare.crop_bottom)) : 0u;
  const uint32_t full_w = (raw_.info.width > rp_l + rp_r) ? (raw_.info.width - rp_l - rp_r) : raw_.info.width;
  const uint32_t full_h = (raw_.info.height > rp_t + rp_b) ? (raw_.info.height - rp_t - rp_b) : raw_.info.height;
  const uint32_t flip_mode = resolve_effective_flip(state.flip, raw_.info);
  const bool swapped_axes = (flip_mode == 5u || flip_mode == 6u);
  const uint32_t up_w = swapped_axes ? full_h : full_w;
  const uint32_t up_h = swapped_axes ? full_w : full_h;

  // Apply normalized crop dimensions in upright space
  const float crop_w_frac = state.crop.enabled ? std::clamp(state.crop.cw - state.crop.cx, 0.01f, 1.0f) : 1.0f;
  const float crop_h_frac = state.crop.enabled ? std::clamp(state.crop.ch - state.crop.cy, 0.01f, 1.0f) : 1.0f;
  uint32_t cropped_w = std::max(1u, uint32_t(std::lround(double(up_w) * crop_w_frac)));
  uint32_t cropped_h = std::max(1u, uint32_t(std::lround(double(up_h) * crop_h_frac)));

  // Target output dimensions honoring bounding box (--width / --height) & --upscale=false
  uint32_t work_w = cropped_w;
  uint32_t work_h = cropped_h;
  if (viewport_w > 0 || viewport_h > 0) {
    double sx = (viewport_w > 0) ? (double(viewport_w) / double(cropped_w)) : 1e9;
    double sy = (viewport_h > 0) ? (double(viewport_h) / double(cropped_h)) : 1e9;
    double s = std::min(sx, sy);
    if (!state.upscale) s = std::min(s, 1.0);
    work_w = std::max(1u, uint32_t(std::lround(double(cropped_w) * s)));
    work_h = std::max(1u, uint32_t(std::lround(double(cropped_h) * s)));
  }

  ensure_buffers(full_w, full_h, work_w, work_h);
  cur_w_ = work_w;
  cur_h_ = work_h;

  // Clear GPU NaN/Inf audit counters
  auto* audit_ptr = static_cast<uint32_t*>(buf_audit_.contents);
  audit_ptr[0] = 0;
  audit_ptr[1] = 0;

  stats = PipeStats{};
  stats.out_width = work_w;
  stats.out_height = work_h;
  stats.fp32_pipeline = true;
  stats.used_fusion = state.enable_fusion;

  @autoreleasepool {
    id<MTLCommandBuffer> cb = [queue_ commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

    id<MTLBuffer> cur = buf_ping_f4_;
    id<MTLBuffer> nxt = buf_pong_f4_;
    auto swap_io = [&]() { std::swap(cur, nxt); };

    // -------------------------------------------------------------------------
    // Stage 0 + 1: Pre-Demosaic AI RAW Denoise (optional) + Pure FP32 SRAM RCD
    // -------------------------------------------------------------------------
    if (!raw_.info.is_rgb_input) {
      float wb[3];
      wb[0] = state.temperature.override_wb ? state.temperature.mul[0] : raw_.info.wb_mul[0];
      wb[1] = state.temperature.override_wb ? state.temperature.mul[1] : raw_.info.wb_mul[1];
      wb[2] = state.temperature.override_wb ? state.temperature.mul[2] : raw_.info.wb_mul[2];
      const bool raw_den = state.ane.raw_denoise.enabled;
      const float raw_den_str = state.ane.raw_denoise.strength;
      const bool demosaic_dirty =
          !demosaic_cache_valid_ ||
          cached_wb_[0] != wb[0] || cached_wb_[1] != wb[1] || cached_wb_[2] != wb[2] ||
          cached_hl_ != state.highlights.enabled ||
          cached_raw_denoise_ != raw_den ||
          cached_raw_denoise_str_ != raw_den_str;

      if (demosaic_dirty) {
        id<MTLBuffer> cfa_source = raw_.raw_buffer;
        if (raw_den) {
          const size_t raw_bytes = size_t(raw_.info.raw_width) * raw_.info.raw_height * sizeof(uint16_t);
          if (!buf_raw_denoised_ || buf_raw_denoised_.length < raw_bytes) {
            buf_raw_denoised_ = [device_ newBufferWithLength:raw_bytes options:MTLResourceStorageModePrivate];
          }
          AiRawDenoiseUniformsGPU ardu{};
          ardu.raw_width = raw_.info.raw_width;
          ardu.raw_height = raw_.info.raw_height;
          ardu.crop_left = raw_.info.crop_left + rp_l;
          ardu.crop_top = raw_.info.crop_top + rp_t;
          ardu.width = full_w;
          ardu.height = full_h;
          ardu.cfa_pattern = uint32_t(raw_.info.cfa);
          ardu.strength = std::clamp(state.ane.raw_denoise.strength, 0.05f, 1.0f);
          ardu.blend = std::clamp(state.ane.raw_denoise.blend, 0.0f, 1.0f);
          ardu.white = state.rawprepare.override_levels ? state.rawprepare.white : raw_.info.white;
          for (int i = 0; i < 4; ++i) {
            ardu.black[i] = state.rawprepare.override_levels ? state.rawprepare.black[i] : raw_.info.black[i];
          }
          [enc setBuffer:raw_.raw_buffer offset:0 atIndex:0];
          [enc setBuffer:buf_raw_denoised_ offset:0 atIndex:1];
          [enc setBytes:&ardu length:sizeof(ardu) atIndex:2];
          dispatch_2d(enc, pso_ai_raw_denoise_, (raw_.info.raw_width + 1u) / 2u, (raw_.info.raw_height + 1u) / 2u);
          cfa_source = buf_raw_denoised_;
          stats.dispatch_count += 1;
          stats.spatial_passes += 1;
          stats.used_ane = true;
          stats.ai_raw_denoise_backend = "metal4_bayer_vst_fp32";
        }

        RawPrepFP32UniformsGPU rpu{};
        rpu.raw_width = raw_.info.raw_width;
        rpu.raw_height = raw_.info.raw_height;
        rpu.crop_left = raw_.info.crop_left + rp_l;
        rpu.crop_top = raw_.info.crop_top + rp_t;
        rpu.out_width = full_w;
        rpu.out_height = full_h;
        rpu.cfa_pattern = uint32_t(raw_.info.cfa);
        rpu.hl_enabled = state.highlights.enabled ? 1u : 0u;
        for (int i = 0; i < 4; ++i) {
          rpu.black[i] = state.rawprepare.override_levels ? state.rawprepare.black[i] : raw_.info.black[i];
        }
        rpu.white = state.rawprepare.override_levels ? state.rawprepare.white : raw_.info.white;
        rpu.wb_mul[0] = wb[0]; rpu.wb_mul[1] = wb[1]; rpu.wb_mul[2] = wb[2]; rpu.wb_mul[3] = 1.0f;
        rpu.hl_clip = state.highlights.clip;
        rpu.rcd_inv_scale = 1.0f / std::max(1.0f, std::max({wb[0], wb[1], wb[2]}));

        [enc setComputePipelineState:pso_rcd_f4_];
        [enc setBuffer:cfa_source offset:0 atIndex:0];
        [enc setBuffer:buf_demosaic_f4_ offset:0 atIndex:1];
        [enc setBytes:&rpu length:sizeof(rpu) atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake((full_w + 15) / 16, (full_h + 7) / 8, 1)
            threadsPerThreadgroup:MTLSizeMake(16, 8, 1)];
        stats.dispatch_count += 1;
        stats.spatial_passes += 1;

        demosaic_cache_valid_ = true;
        cached_wb_[0] = wb[0]; cached_wb_[1] = wb[1]; cached_wb_[2] = wb[2];
        cached_hl_ = state.highlights.enabled;
        cached_raw_denoise_ = raw_den;
        cached_raw_denoise_str_ = raw_den_str;
      }
    }

    // -------------------------------------------------------------------------
    // Stage 2: EXIF Flip + Crop + Scale into cur (work_w x work_h FP32!)
    // -------------------------------------------------------------------------
    {
      FlipCropUniformsGPU fcu{};
      fcu.src_w = full_w;
      fcu.src_h = full_h;
      fcu.dst_w = work_w;
      fcu.dst_h = work_h;
      fcu.flip_mode = flip_mode;
      fcu.cx = state.crop.enabled ? state.crop.cx : 0.0f;
      fcu.cy = state.crop.enabled ? state.crop.cy : 0.0f;
      fcu.cw = state.crop.enabled ? state.crop.cw : 1.0f;
      fcu.ch = state.crop.enabled ? state.crop.ch : 1.0f;

      id<MTLBuffer> src_full = raw_.info.is_rgb_input ? raw_.raw_buffer : buf_demosaic_f4_;
      [enc setBuffer:src_full offset:0 atIndex:0];
      [enc setBuffer:cur offset:0 atIndex:1];
      [enc setBytes:&fcu length:sizeof(fcu) atIndex:2];
      dispatch_2d(enc, pso_flip_crop_f4_, work_w, work_h);
      stats.dispatch_count += 1;
    }

    // -------------------------------------------------------------------------
    // Stage 3: Denoise Profiled (FP32 SRAM dual-scale, if enabled)
    // -------------------------------------------------------------------------
    if (state.denoiseprofile.enabled) {
      SpatialF32UniformsGPU du{};
      du.width = work_w;
      du.height = work_h;
      du.f0 = 0.002f * std::max(state.denoiseprofile.strength, 0.1f);
      du.f1 = 0.0025f * state.denoiseprofile.strength;
      du.f2 = 0.0015f * state.denoiseprofile.strength;
      [enc setBuffer:cur offset:0 atIndex:0];
      [enc setBuffer:nxt offset:0 atIndex:1];
      [enc setBytes:&du length:sizeof(du) atIndex:2];
      dispatch_2d(enc, pso_denoise_f4_, work_w, work_h);
      swap_io();
      stats.dispatch_count += 1;
      stats.spatial_passes += 1;
    }

    // -------------------------------------------------------------------------
    // Stage 4: ColorIn (Camera RGB -> Linear Rec2020 FP32 for RAW inputs)
    // -------------------------------------------------------------------------
    if (!raw_.info.is_rgb_input) {
      Mat3UniformsGPU cu{};
      cu.width = work_w;
      cu.height = work_h;
      set_mat3_rows(cu.row0, cu.row1, cu.row2, raw_.info.cam_to_rec2020);
      [enc setBuffer:cur offset:0 atIndex:0];
      [enc setBuffer:nxt offset:0 atIndex:1];
      [enc setBytes:&cu length:sizeof(cu) atIndex:2];
      dispatch_2d(enc, pso_colorin_f4_, work_w, work_h);
      swap_io();
      stats.dispatch_count += 1;
    }

    // Helper to flush current command buffer cleanly before ANE Vision inference
    auto flush_for_ane = [&]() {
      [enc endEncoding];
      [cb commit];
      [cb waitUntilCompleted];
      cb = [queue_ commandBuffer];
      enc = [cb computeCommandEncoder];
    };

    // Standalone CLI / top-level AI Mask (--ai-mask / --ai-mask-out / --ane)
    if (state.ane.mask.enabled || (state.ane.enabled && state.ane.ai_subject_mask)) {
      AiMaskSpec top_spec = state.ane.mask;
      if (!top_spec.enabled) {
        top_spec.enabled = true;
        top_spec.mode = "subject";
      }
      flush_for_ane();
      if (!compute_ai_mask_into_buf(cur, top_spec, state.ane.ai_mask_strength, false,
                                    work_w, work_h, stats, err)) {
        [enc endEncoding];
        return false;
      }
      if (state.ane.ai_subject_mask && std::fabs(state.ane.ai_mask_exposure_boost) > 1e-4f) {
        ExposureInstUniformsGPU eu{};
        eu.width = work_w; eu.height = work_h;
        eu.has_mask = 1u; eu.blend_mode = 24u;
        eu.black = 0.0f;
        eu.scale = std::exp2(state.ane.ai_mask_exposure_boost);
        eu.opacity = state.ane.ai_mask_strength;
        [enc setBuffer:cur offset:0 atIndex:0];
        [enc setBuffer:nxt offset:0 atIndex:1];
        [enc setBuffer:buf_mask_f32_ offset:0 atIndex:2];
        [enc setBytes:&eu length:sizeof(eu) atIndex:3];
        dispatch_2d(enc, pso_exposure_f4_, work_w, work_h);
        swap_io();
        stats.dispatch_count += 1;
      }
    }

    // -------------------------------------------------------------------------
    // Stage 5: Multi-Instance Masked Exposure (Drawn + Parametric + Raster + AI!)
    // -------------------------------------------------------------------------
    std::vector<ExposureParams> exp_list = state.exposure_instances;
    if (exp_list.empty() && state.exposure.enabled) exp_list.push_back(state.exposure);
    for (const auto& ep : exp_list) {
      if (!ep.enabled) continue;
      const bool uses_ai_mask = ep.mask.ai.enabled;
      const bool needs_mask = uses_ai_mask || (ep.mask.enabled &&
          ((ep.mask.has_blend && (ep.mask.blend.mask_mode & 0x0Eu)) || !ep.mask.shapes.empty()));
      if (uses_ai_mask) {
        flush_for_ane();
        float op = ep.mask.has_blend ? std::clamp(ep.mask.blend.opacity / 100.0f, 0.0f, 1.0f) : ep.mask.opacity;
        if (!compute_ai_mask_into_buf(cur, ep.mask.ai, op, ep.mask.invert, work_w, work_h, stats, err)) {
          [enc endEncoding];
          return false;
        }
      } else if (needs_mask) {
        encode_mask_f4(enc, cur, ep.mask, work_w, work_h, flip_mode, state.crop,
                       stats.dispatch_count, stats.mask_passes);
      }
      ExposureInstUniformsGPU eu{};
      eu.width = work_w;
      eu.height = work_h;
      eu.has_mask = needs_mask ? 1u : 0u;
      eu.blend_mode = ep.mask.has_blend ? ep.mask.blend.blend_mode : 24u;
      eu.black = ep.black;
      eu.scale = std::exp2(ep.ev);
      eu.opacity = ep.mask.has_blend ? std::clamp(ep.mask.blend.opacity / 100.0f, 0.0f, 1.0f) : 1.0f;
      [enc setBuffer:cur offset:0 atIndex:0];
      [enc setBuffer:nxt offset:0 atIndex:1];
      [enc setBuffer:(needs_mask ? buf_mask_f32_ : buf_dummy_f32_) offset:0 atIndex:2];
      [enc setBytes:&eu length:sizeof(eu) atIndex:3];
      dispatch_2d(enc, pso_exposure_f4_, work_w, work_h);
      swap_io();
      stats.dispatch_count += 1;
    }

    // -------------------------------------------------------------------------
    // Stage 6: Tone Equalizer (1/4-res edge-preserving guided map + FP32 apply!)
    // -------------------------------------------------------------------------
    if (state.toneequal.enabled) {
      SpatialF32UniformsGPU tu{};
      tu.width = work_w; tu.height = work_h;
      tu.param0 = te_map_w_; tu.param1 = te_map_h_;
      tu.f0 = state.toneequal.exposure_boost;
      [enc setBuffer:cur offset:0 atIndex:0];
      [enc setBuffer:buf_te_q4_a_ offset:0 atIndex:1];
      [enc setBytes:&tu length:sizeof(tu) atIndex:2];
      dispatch_2d(enc, pso_te_ext_f4_, te_map_w_, te_map_h_);

      ToneEqBlurUniformsGPU tbu{};
      tbu.full_w = work_w; tbu.full_h = work_h;
      tbu.map_w = te_map_w_; tbu.map_h = te_map_h_;
      tbu.exposure_boost = state.toneequal.exposure_boost;
      tbu.sigma_range = std::max(0.25f, state.toneequal.smoothing);
      [enc setBuffer:buf_te_q4_a_ offset:0 atIndex:0];
      [enc setBuffer:buf_te_q4_b_ offset:0 atIndex:1];
      [enc setBytes:&tbu length:sizeof(tbu) atIndex:2];
      dispatch_2d(enc, pso_te_q4_h_, te_map_w_, te_map_h_);

      [enc setBuffer:buf_te_q4_b_ offset:0 atIndex:0];
      [enc setTexture:tex_te_q4_ atIndex:0];
      [enc setBytes:&tbu length:sizeof(tbu) atIndex:1];
      dispatch_2d(enc, pso_te_q4_v_, te_map_w_, te_map_h_);

      ToneEqApplyF32UniformsGPU tau{};
      tau.width = work_w; tau.height = work_h;
      for (int i = 0; i < 9; ++i) tau.ev[i] = state.toneequal.ev[i];
      tau.exposure_boost = state.toneequal.exposure_boost;
      [enc setBuffer:cur offset:0 atIndex:0];
      [enc setBuffer:nxt offset:0 atIndex:1];
      [enc setTexture:tex_te_q4_ atIndex:0];
      [enc setBytes:&tau length:sizeof(tau) atIndex:2];
      dispatch_2d(enc, pso_te_apply_f4_, work_w, work_h);
      swap_io();
      stats.dispatch_count += 4;
      stats.spatial_passes += 1;
    }

    // -------------------------------------------------------------------------
    // Stage 7: ChannelMixerRGB (Exact CAT16 Chromatic Adaptation + 3x3 Mixer!)
    // -------------------------------------------------------------------------
    if (state.channelmixerrgb.enabled) {
      const bool needs_mask = state.channelmixerrgb.mask.enabled &&
          ((state.channelmixerrgb.mask.has_blend && (state.channelmixerrgb.mask.blend.mask_mode & 0x0Eu)) ||
           !state.channelmixerrgb.mask.shapes.empty());
      if (needs_mask) {
        encode_mask_f4(enc, cur, state.channelmixerrgb.mask, work_w, work_h, flip_mode, state.crop,
                       stats.dispatch_count, stats.mask_passes);
      }
      float m[9];
      compute_channelmixerrgb_matrix(state.channelmixerrgb, m);
      Mat3UniformsGPU mu{};
      mu.width = work_w; mu.height = work_h;
      mu.has_mask = needs_mask ? 1u : 0u;
      mu.clip_neg = state.channelmixerrgb.clip ? 1u : 0u;
      set_mat3_rows(mu.row0, mu.row1, mu.row2, m);
      mu.gamut = state.channelmixerrgb.gamut;
      mu.opacity = state.channelmixerrgb.mask.has_blend
                       ? std::clamp(state.channelmixerrgb.mask.blend.opacity / 100.0f, 0.0f, 1.0f)
                       : 1.0f;
      [enc setBuffer:cur offset:0 atIndex:0];
      [enc setBuffer:nxt offset:0 atIndex:1];
      [enc setBuffer:(needs_mask ? buf_mask_f32_ : buf_dummy_f32_) offset:0 atIndex:2];
      [enc setBytes:&mu length:sizeof(mu) atIndex:3];
      dispatch_2d(enc, pso_chmix_f4_, work_w, work_h);
      swap_io();
      stats.dispatch_count += 1;
    }

    // -------------------------------------------------------------------------
    // Stage 8: Diffuse or Sharpen (FP32 SRAM Temporal Blocking)
    // -------------------------------------------------------------------------
    if (state.diffuse.enabled) {
      int passes = std::max(1, (state.diffuse.iterations + 1) / 2);
      SpatialF32UniformsGPU du{};
      du.width = work_w; du.height = work_h;
      du.f0 = state.diffuse.sharpness;
      du.f1 = state.diffuse.speed;
      du.f2 = state.diffuse.anisotropy;
      for (int p = 0; p < passes; ++p) {
        [enc setBuffer:cur offset:0 atIndex:0];
        [enc setBuffer:nxt offset:0 atIndex:1];
        [enc setBytes:&du length:sizeof(du) atIndex:2];
        dispatch_2d(enc, pso_diffuse_f4_, work_w, work_h);
        swap_io();
        stats.dispatch_count += 1;
        stats.spatial_passes += 1;
      }
    }

    // -------------------------------------------------------------------------
    // Stage 9: ColorEqual v4 (8-Node Periodic Smooth Hue/Sat/Brightness, FP32!)
    // -------------------------------------------------------------------------
    if (state.colorequal.enabled) {
      const bool needs_mask = state.colorequal.mask.enabled &&
          ((state.colorequal.mask.has_blend && (state.colorequal.mask.blend.mask_mode & 0x0Eu)) ||
           !state.colorequal.mask.shapes.empty());
      if (needs_mask) {
        encode_mask_f4(enc, cur, state.colorequal.mask, work_w, work_h, flip_mode, state.crop,
                       stats.dispatch_count, stats.mask_passes);
      }
      ColorEqualUniformsGPU ceu{};
      ceu.width = work_w; ceu.height = work_h;
      ceu.has_mask = needs_mask ? 1u : 0u;
      ceu.opacity = state.colorequal.mask.has_blend
                        ? std::clamp(state.colorequal.mask.blend.opacity / 100.0f, 0.0f, 1.0f)
                        : 1.0f;
      ceu.threshold = state.colorequal.threshold;
      ceu.smoothing_hue = state.colorequal.smoothing_hue;
      ceu.hue_shift_rad = state.colorequal.hue_shift * 3.14159265f / 180.0f;
      for (int i = 0; i < 8; ++i) {
        ceu.sat[i] = state.colorequal.sat[i];
        ceu.hue[i] = state.colorequal.hue[i] * 3.14159265f / 180.0f;
        ceu.bright[i] = state.colorequal.bright[i];
      }
      [enc setBuffer:cur offset:0 atIndex:0];
      [enc setBuffer:nxt offset:0 atIndex:1];
      [enc setBuffer:(needs_mask ? buf_mask_f32_ : buf_dummy_f32_) offset:0 atIndex:2];
      [enc setBytes:&ceu length:sizeof(ceu) atIndex:3];
      dispatch_2d(enc, pso_colorequal_f4_, work_w, work_h);
      swap_io();
      stats.dispatch_count += 1;
    }

    // -------------------------------------------------------------------------
    // Stage 10: Multi-Instance Masked ColorBalanceRGB v5 (FP32!)
    // -------------------------------------------------------------------------
    std::vector<ColorBalanceRGBParams> cb_list = state.colorbalancergb_instances;
    if (cb_list.empty() && state.colorbalancergb.enabled) cb_list.push_back(state.colorbalancergb);
    for (const auto& cb_p : cb_list) {
      if (!cb_p.enabled) continue;
      const bool needs_mask = cb_p.mask.enabled &&
          ((cb_p.mask.has_blend && (cb_p.mask.blend.mask_mode & 0x0Eu)) || !cb_p.mask.shapes.empty());
      if (needs_mask) {
        encode_mask_f4(enc, cur, cb_p.mask, work_w, work_h, flip_mode, state.crop,
                       stats.dispatch_count, stats.mask_passes);
      }
      ColorBalanceRGBUniformsGPU cbu{};
      cbu.width = work_w; cbu.height = work_h;
      cbu.has_mask = needs_mask ? 1u : 0u;
      cbu.blend_mode = cb_p.mask.has_blend ? cb_p.mask.blend.blend_mode : 3u;
      cbu.opacity = cb_p.mask.has_blend ? std::clamp(cb_p.mask.blend.opacity / 100.0f, 0.0f, 1.0f) : 1.0f;
      cbu.shadows_Y = cb_p.shadows_Y; cbu.shadows_C = cb_p.shadows_C; cbu.shadows_H = cb_p.shadows_H;
      cbu.midtones_Y = cb_p.midtones_Y; cbu.midtones_C = cb_p.midtones_C; cbu.midtones_H = cb_p.midtones_H;
      cbu.highlights_Y = cb_p.highlights_Y; cbu.highlights_C = cb_p.highlights_C; cbu.highlights_H = cb_p.highlights_H;
      cbu.global_Y = cb_p.global_Y; cbu.global_C = cb_p.global_C; cbu.global_H = cb_p.global_H;
      cbu.shadows_weight = cb_p.shadows_weight;
      cbu.white_fulcrum = cb_p.white_fulcrum;
      cbu.highlights_weight = cb_p.highlights_weight;
      cbu.chroma_shadows = cb_p.chroma_shadows;
      cbu.chroma_midtones = cb_p.chroma_midtones;
      cbu.chroma_highlights = cb_p.chroma_highlights;
      cbu.chroma_global = cb_p.chroma_global;
      cbu.sat_shadows = cb_p.saturation_shadows;
      cbu.sat_midtones = cb_p.saturation_midtones;
      cbu.sat_highlights = cb_p.saturation_highlights;
      cbu.sat_global = cb_p.saturation_global;
      cbu.brill_shadows = cb_p.brilliance_shadows;
      cbu.brill_midtones = cb_p.brilliance_midtones;
      cbu.brill_highlights = cb_p.brilliance_highlights;
      cbu.brill_global = cb_p.brilliance_global;
      cbu.mask_grey_fulcrum = cb_p.mask_grey_fulcrum;
      cbu.vibrance = cb_p.vibrance;
      cbu.grey_fulcrum = cb_p.grey_fulcrum;
      cbu.contrast = cb_p.contrast;
      cbu.hue_angle_rad = cb_p.hue_angle * 3.14159265f / 180.0f;
      [enc setBuffer:cur offset:0 atIndex:0];
      [enc setBuffer:nxt offset:0 atIndex:1];
      [enc setBuffer:(needs_mask ? buf_mask_f32_ : buf_dummy_f32_) offset:0 atIndex:2];
      [enc setBytes:&cbu length:sizeof(cbu) atIndex:3];
      dispatch_2d(enc, pso_cbrgb_f4_, work_w, work_h);
      swap_io();
      stats.dispatch_count += 1;
    }

    // -------------------------------------------------------------------------
    // Stage 11: Tone Mapper (Sigmoid / AgX / FilmicRGB — Pure FP32!)
    // -------------------------------------------------------------------------
    if (state.sigmoid.enabled) {
      SigmoidUniformsGPU su{};
      su.width = work_w; su.height = work_h;
      su.color_processing = uint32_t(state.sigmoid.color_processing);
      su.contrast = state.sigmoid.middle_grey_contrast;
      su.skew = state.sigmoid.contrast_skewness;
      su.white_target = std::max(state.sigmoid.display_white_target * 0.01f, 0.2f);
      su.black_target = std::max(state.sigmoid.display_black_target * 0.01f, 0.0f);
      su.hue_preservation = std::clamp(state.sigmoid.hue_preservation * 0.01f, 0.0f, 1.0f);
      float ins[9], outs[9];
      build_inset_matrix(state.sigmoid.red_inset, state.sigmoid.green_inset, state.sigmoid.blue_inset, ins);
      if (!mat3_inv(ins, outs)) std::memcpy(outs, kIdentity3, sizeof(outs));
      set_mat3_rows(su.inset_row0, su.inset_row1, su.inset_row2, ins);
      set_mat3_rows(su.outset_row0, su.outset_row1, su.outset_row2, outs);
      [enc setBuffer:cur offset:0 atIndex:0];
      [enc setBuffer:nxt offset:0 atIndex:1];
      [enc setBytes:&su length:sizeof(su) atIndex:2];
      dispatch_2d(enc, pso_sigmoid_f4_, work_w, work_h);
      swap_io();
      stats.dispatch_count += 1;
    } else if (state.agx.enabled) {
      AgXUniformsGPU au{};
      au.width = work_w; au.height = work_h;
      au.look_lift = state.agx.look_lift;
      au.look_slope = state.agx.look_slope;
      au.look_brightness = state.agx.look_brightness;
      au.look_saturation = state.agx.look_saturation;
      au.look_hue_mix = state.agx.look_original_hue_mix_ratio;
      au.black_ev = state.agx.range_black_relative_ev;
      au.white_ev = state.agx.range_white_relative_ev;
      au.pivot_x = state.agx.curve_pivot_x;
      au.pivot_y = state.agx.curve_pivot_y_linear_output;
      au.contrast = state.agx.curve_contrast_around_pivot;
      au.toe_power = state.agx.curve_toe_power;
      au.shoulder_power = state.agx.curve_shoulder_power;
      au.gamma = state.agx.curve_gamma;
      au.target_black = state.agx.curve_target_display_black_ratio;
      au.target_white = state.agx.curve_target_display_white_ratio;
      float ins[9], outs[9];
      if (state.agx.disable_primaries_adjustments) {
        std::memcpy(ins, kIdentity3, sizeof(ins));
        std::memcpy(outs, kIdentity3, sizeof(outs));
      } else {
        build_inset_matrix(state.agx.red_inset, state.agx.green_inset, state.agx.blue_inset, ins);
        if (!mat3_inv(ins, outs)) std::memcpy(outs, kIdentity3, sizeof(outs));
      }
      set_mat3_rows(au.inset_row0, au.inset_row1, au.inset_row2, ins);
      set_mat3_rows(au.outset_row0, au.outset_row1, au.outset_row2, outs);
      [enc setBuffer:cur offset:0 atIndex:0];
      [enc setBuffer:nxt offset:0 atIndex:1];
      [enc setBytes:&au length:sizeof(au) atIndex:2];
      dispatch_2d(enc, pso_agx_f4_, work_w, work_h);
      swap_io();
      stats.dispatch_count += 1;
    } else if (state.filmicrgb.enabled) {
      FilmicUniformsGPU fu{};
      fu.width = work_w; fu.height = work_h;
      fu.grey_source = state.filmicrgb.grey_source;
      fu.black_ev = state.filmicrgb.black_ev;
      fu.white_ev = state.filmicrgb.white_ev;
      fu.contrast = state.filmicrgb.contrast;
      fu.saturation = state.filmicrgb.saturation;
      fu.output_power = state.filmicrgb.output_power;
      [enc setBuffer:cur offset:0 atIndex:0];
      [enc setBuffer:nxt offset:0 atIndex:1];
      [enc setBytes:&fu length:sizeof(fu) atIndex:2];
      dispatch_2d(enc, pso_filmic_f4_, work_w, work_h);
      swap_io();
      stats.dispatch_count += 1;
    }

    // -------------------------------------------------------------------------
    // Stage 11.2: AI RGB Denoise + Exact Wavelet DWT Detail Recovery (FP32!)
    // -------------------------------------------------------------------------
    if (state.ane.rgb_denoise.enabled || state.ane.ai_denoise) {
      const float str = state.ane.rgb_denoise.enabled ? state.ane.rgb_denoise.strength : state.ane.ai_denoise_strength;
      const float det = state.ane.rgb_denoise.enabled ? state.ane.rgb_denoise.detail_recovery : 0.35f;
      const float cstr = state.ane.rgb_denoise.enabled ? state.ane.rgb_denoise.chroma_strength : 0.85f;
      // Preserve pre-denoise snapshot for exact DWT luminance detail recovery!
      id<MTLBuffer> pre_denoise = buf_orig_f4_;
      [enc endEncoding];
      id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
      [blit copyFromBuffer:cur sourceOffset:0 toBuffer:pre_denoise destinationOffset:0
                      size:size_t(work_w) * work_h * sizeof(float) * 4];
      [blit endEncoding];
      enc = [cb computeCommandEncoder];

      AiRgbDenoiseUniformsGPU adu{};
      adu.width = work_w; adu.height = work_h;
      adu.luma_sigma = std::max(0.015f, 0.16f * str);
      adu.chroma_sigma = std::max(0.025f, 0.28f * str * cstr);
      adu.detail_recovery = std::clamp(det, 0.0f, 1.0f);

      // Pass 1 (fine stride 1)
      adu.step_stride = 1u;
      [enc setBuffer:cur offset:0 atIndex:0];
      [enc setBuffer:nxt offset:0 atIndex:1];
      [enc setBytes:&adu length:sizeof(adu) atIndex:2];
      dispatch_2d(enc, pso_ai_rgb_denoise_, work_w, work_h);
      swap_io();

      // Pass 2 (medium stride 2)
      adu.step_stride = 2u;
      adu.luma_sigma *= 0.85f;
      [enc setBuffer:cur offset:0 atIndex:0];
      [enc setBuffer:nxt offset:0 atIndex:1];
      [enc setBytes:&adu length:sizeof(adu) atIndex:2];
      dispatch_2d(enc, pso_ai_rgb_denoise_, work_w, work_h);
      swap_io();

      // Pass 3: Exact Wavelet (DWT) luminance detail recovery!
      if (adu.detail_recovery > 1e-4f) {
        [enc setBuffer:pre_denoise offset:0 atIndex:0];
        [enc setBuffer:cur offset:0 atIndex:1];
        [enc setBuffer:nxt offset:0 atIndex:2];
        [enc setBytes:&adu length:sizeof(adu) atIndex:3];
        dispatch_2d(enc, pso_ai_dwt_recover_, work_w, work_h);
        swap_io();
        stats.dispatch_count += 1;
      }
      stats.dispatch_count += 2;
      stats.spatial_passes += 2;
      stats.used_ane = true;
      stats.ai_rgb_denoise_backend = "metal4_opponent_dwt_fp32";
    }

    // -------------------------------------------------------------------------
    // Stage 11.5: Native Apple MetalFX Hardware Spatial Upscaler (2x / 4x!)
    // -------------------------------------------------------------------------
    uint32_t out_w = work_w;
    uint32_t out_h = work_h;
    id<MTLBuffer> final_f4 = cur;
    if (state.ane.upscale.enabled && (state.ane.upscale.scale == 2u || state.ane.upscale.scale == 4u) &&
        drawable_tex == nil && custom_out_buf == nil) {
      const uint32_t scale = state.ane.upscale.scale;
      const uint32_t target_w = work_w * scale;
      const uint32_t target_h = work_h * scale;
      auto make_rgba16f_tex = [&](uint32_t tw, uint32_t th) -> id<MTLTexture> {
        MTLTextureDescriptor* td =
            [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA16Float
                                                               width:tw
                                                              height:th
                                                           mipmapped:NO];
        td.storageMode = MTLStorageModePrivate;
        td.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite | MTLTextureUsageRenderTarget;
        return [device_ newTextureWithDescriptor:td];
      };
      id<MTLTexture> tex_in = make_rgba16f_tex(work_w, work_h);
      id<MTLTexture> tex_s1 = make_rgba16f_tex(work_w * 2u, work_h * 2u);
      id<MTLTexture> tex_fin = (scale == 4u) ? make_rgba16f_tex(target_w, target_h) : tex_s1;

      AiMetalFxBridgeUniformsGPU bu_in{work_w, work_h, 0.0f, 0.0f};
      [enc setBuffer:cur offset:0 atIndex:0];
      [enc setTexture:tex_in atIndex:0];
      [enc setBytes:&bu_in length:sizeof(bu_in) atIndex:1];
      dispatch_2d(enc, pso_mfx_buf_to_tex_, work_w, work_h);
      [enc endEncoding];

      std::string up_backend;
      if (!ane_->encode_metalfx_upscale(cb, tex_in, tex_s1, up_backend, err)) return false;
      if (scale == 4u) {
        if (!ane_->encode_metalfx_upscale(cb, tex_s1, tex_fin, up_backend, err)) return false;
      }

      enc = [cb computeCommandEncoder];
      const size_t up_f4_bytes = size_t(target_w) * target_h * sizeof(float) * 4;
      final_f4 = [device_ newBufferWithLength:up_f4_bytes options:MTLResourceStorageModePrivate];
      AiMetalFxBridgeUniformsGPU bu_out{target_w, target_h, state.ane.upscale.sharpness, 0.0f};
      [enc setTexture:tex_fin atIndex:0];
      [enc setBuffer:final_f4 offset:0 atIndex:0];
      [enc setBytes:&bu_out length:sizeof(bu_out) atIndex:1];
      dispatch_2d(enc, pso_mfx_tex_to_buf_, target_w, target_h);

      out_w = target_w;
      out_h = target_h;
      cur_w_ = out_w;
      cur_h_ = out_h;
      stats.out_width = out_w;
      stats.out_height = out_h;
      const size_t need_pack = size_t(out_w) * out_h * sizeof(uint16_t) * 4;
      if (need_pack > alloc_out_pack_bytes_ || !buf_out_pack_) {
        buf_out_pack_ = [device_ newBufferWithLength:need_pack options:MTLResourceStorageModeShared];
        alloc_out_pack_bytes_ = need_pack;
      }
      stats.dispatch_count += (scale == 4u ? 4u : 3u);
      stats.used_ane = true;
      stats.ai_upscale_backend = up_backend;
    }

    // -------------------------------------------------------------------------
    // Stage 12: ColorOut + OETF + Atomic NaN/Inf Audit + Zero-Copy Output Pack
    // -------------------------------------------------------------------------
    ColorOutUniformsGPU cou{};
    cou.width = out_w; cou.height = out_h;
    OutputColorSpace ocs = state.colorout.color_space;
    if (state.colorout.display_p3 && ocs == OutputColorSpace::SRGB) {
      ocs = OutputColorSpace::DisplayP3;
    }
    const float* omat = kRec2020ToSrgb;
    cou.transfer_mode = state.colorout.edr_linear ? 3u : 0u;
    if (ocs == OutputColorSpace::DisplayP3) omat = kRec2020ToDisplayP3;
    else if (ocs == OutputColorSpace::AdobeRGB) { omat = kRec2020ToAdobeRGB; cou.transfer_mode = 1u; }
    else if (ocs == OutputColorSpace::Rec2020) { omat = kIdentity3; }
    set_mat3_rows(cou.row0, cou.row1, cou.row2, omat);

    if (drawable_tex != nil) {
      [enc setBuffer:final_f4 offset:0 atIndex:0];
      [enc setTexture:drawable_tex atIndex:0];
      [enc setBuffer:buf_audit_ offset:0 atIndex:1];
      [enc setBytes:&cou length:sizeof(cou) atIndex:2];
      dispatch_2d(enc, pso_blit_f4_, uint32_t(drawable_tex.width), uint32_t(drawable_tex.height));
      stats.dispatch_count += 1;
    } else {
      id<MTLBuffer> target_out = custom_out_buf ? custom_out_buf : buf_out_pack_;
      [enc setBuffer:final_f4 offset:0 atIndex:0];
      [enc setBuffer:target_out offset:0 atIndex:1];
      [enc setBuffer:buf_audit_ offset:0 atIndex:2];
      [enc setBytes:&cou length:sizeof(cou) atIndex:3];
      dispatch_2d(enc, pack_16bit ? pso_pack16_f4_ : pso_pack8_f4_, out_w, out_h);
      stats.dispatch_count += 1;
    }

    [enc endEncoding];

    if (on_done != nil) {
      PipeStats base_stats = stats;
      id<MTLBuffer> audit_ref = buf_audit_;
      [cb addCompletedHandler:^(id<MTLCommandBuffer> completed) {
        PipeStats fin = base_stats;
        if (completed.GPUEndTime > completed.GPUStartTime) {
          fin.gpu_ms = (completed.GPUEndTime - completed.GPUStartTime) * 1000.0;
        }
        auto* ap = static_cast<const uint32_t*>(audit_ref.contents);
        fin.nan_count = ap[0];
        fin.inf_count = ap[1];
        fin.wall_ms = now_ms() - t_wall0;
        fin.peak_rss_mb = current_rss_mb();
        on_done(fin);
      }];
      [cb commit];
      return true;
    }

    [cb commit];
    [cb waitUntilCompleted];
    if (cb.error) {
      err = std::string("Metal command buffer error: ") + cb.error.localizedDescription.UTF8String;
      return false;
    }
    if (cb.GPUEndTime > cb.GPUStartTime) {
      stats.gpu_ms = (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
    }
    stats.nan_count = audit_ptr[0];
    stats.inf_count = audit_ptr[1];
  }

  stats.wall_ms = now_ms() - t_wall0;
  stats.peak_rss_mb = current_rss_mb();
  return true;
}

bool MetalEngine::submit_async(const PipeState& state,
                               uint32_t viewport_w,
                               uint32_t viewport_h,
                               bool pack_16bit,
                               id<MTLBuffer> custom_out_buf,
                               void (^on_done)(const PipeStats&),
                               std::string& err) {
  PipeStats dummy{};
  return execute(state, viewport_w, viewport_h, pack_16bit, nil, custom_out_buf, on_done, dummy, err);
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
  return execute(state, uint32_t(drawable_tex.width), uint32_t(drawable_tex.height),
                 false, drawable_tex, nil, nil, stats, err);
}

const void* MetalEngine::output_pixels() const {
  return buf_out_pack_ ? buf_out_pack_.contents : nullptr;
}

}  // namespace bt
