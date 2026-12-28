#import "metal/metal_engine_internal.h"

namespace bt {
using namespace me;

MetalEngine::MetalEngine() = default;
MetalEngine::~MetalEngine() = default;


void MetalEngine::commit_cache_state(const CacheCommit& c) {
  // WHY: apply only the slots this render actually encoded; every other slot keeps its old key.
  if (c.demosaic.valid()) demosaic_cache_ = c.demosaic;
  if (c.spatial.valid()) spatial_cache_ = c.spatial;
  if (c.te.valid()) te_cache_ = c.te;
  if (c.mask_exp.valid()) mask_exp_cache_ = c.mask_exp;
  if (c.mask_cb.valid()) mask_cb_cache_ = c.mask_cb;
}

void MetalEngine::invalidate_cache_state() {
  // WHY: empty every cache slot, so a failed or early-returning render leaves no valid payload.
  demosaic_cache_.invalidate();
  spatial_cache_.invalidate();
  te_cache_.invalidate();
  mask_exp_cache_.invalidate();
  mask_cb_cache_.invalidate();
  ai_preview_cache_.invalidate();
  ai_preview_bgra_cache_.invalidate();
}

bool MetalEngine::init(const std::string& metallib_path, std::string& err) {
  id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
  if (!dev) { err = "No Apple Silicon Metal device found"; return false; }
  id<MTLCommandQueue> q = [dev newCommandQueue];
  if (!q) { err = "Failed to create Metal command queue"; return false; }
  return init_shared(dev, q, metallib_path, err);
}

bool MetalEngine::init_shared(id<MTLDevice> dev, id<MTLCommandQueue> shared_q,
                              const std::string& metallib_path, std::string& err) {
  device_ = dev;
  queue_ = shared_q;
  if (!device_ || !queue_) { err = "Invalid Metal device or command queue"; return false; }

  NSError* nserr = nil;
  NSURL* url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:metallib_path.c_str()]];
  spatial_lib_ = [device_ newLibraryWithURL:url error:&nserr];
  if (!spatial_lib_) {
    err = std::string("Failed to load spatial_kernels.metallib at '") + metallib_path + "': " +
          (nserr ? nserr.localizedDescription.UTF8String : "unknown");
    return false;
  }

  struct PsoSlot {
    id<MTLComputePipelineState> __strong* slot;
    NSString* name;
  };
  const PsoSlot kPsoTable[] = {
      {&pso_rcd_f4_, @"rawprepare_rcd_singlepass_sram_f4"},
      {&pso_xtrans_f4_, @"xtrans_demosaic_f4"},
      {&pso_flip_crop_f4_, @"flip_crop_scale_f4"},
      {&pso_flip_transpose_f4_, @"flip_transpose_tiled_f4"},
      {&pso_mask_eval_f4_, @"mask_eval_f4"},
      {&pso_mask_blur_sep_f4_, @"mask_blur_sep_f4"},
      {&pso_combine_ai_drawn_mask_, @"combine_ai_and_drawn_mask_f32"},
      {&pso_exposure_f4_, @"exposure_inst_f4"},
      // WHY: P20 Track B1 — register-resident multi-instance batch pipelines
      {&pso_exposure_multi_f4_, @"exposure_multi_f4"},
      {&pso_colorbalancergb_multi_f4_, @"colorbalancergb_multi_f4"},
      {&pso_te_ext_f4_, @"toneequal_q4_extract_f4"},
      {&pso_te_q4_h_, @"toneequal_filter_q4_h"},
      {&pso_te_q4_v_, @"toneequal_filter_q4_v"},
      {&pso_te_apply_f4_, @"toneequal_apply_f4"},
      {&pso_denoise_f4_, @"denoise_dual_sram_f4"},
      {&pso_diffuse_f4_, @"diffuse_sram4_f4"},
      {&pso_chmix_f4_, @"channelmixerrgb_f4"},
      {&pso_colorequal_f4_, @"colorequal_f4"},
      {&pso_pack16_f4_, @"colorout_pack16_f4"},
      {&pso_pack8_f4_, @"colorout_pack8_f4"},
      {&pso_blit_f4_, @"colorout_blit_f4"},
      {&pso_scopes_f4_, @"compute_scopes_f4"},
      {&pso_hdr_gainmap_f4_, @"hdr_gainmap_from_sdr_f4"},
      {&pso_ai_preview_bgra_, @"ai_preview_bgra8_from_f4"},
      {&pso_ai_mask_preview_sample_, @"ai_mask_preview_sample_f4"},
      {&pso_ai_mask_refine_, @"ai_mask_guided_refine_f4"},
      {&pso_ai_mask_sensor_refine_, @"ai_mask_sensor_refine_f4"},
      {&pso_hotpixels_u16_, @"hotpixels_bayer_u16"},
      {&pso_cacorrect_rgb_f4_, @"cacorrect_rgb_f4"},
      {&pso_ashift_lens_f4_, @"ashift_lens_warp_f4"},
      {&pso_lens_blur_h_f4_, @"lens_radial_blur_h_f4"},
      {&pso_lens_sharp_v_f4_, @"lens_radial_sharpen_v_f4"},
      {&pso_hazeremoval_f4_, @"hazeremoval_f4"},
      {&pso_lut3d_f4_, @"lut3d_apply_f4"},
      {&pso_local_contrast_f4_, @"local_contrast_f4"},
      {&pso_bilat_f4_, @"bilat_l1_1x2_f4"},
      {&pso_blurs_censor_f4_, @"blurs_censor_f4"},
      {&pso_borders_f4_, @"borders_enlarge_f4"},
        // HW: P18 Track A — non-destructive retouch (heal / clone / PatchMatch remove)
      {&pso_retouch_clone_f4_, @"retouch_clone_f4"},
      {&pso_retouch_heal_seed_f4_, @"retouch_heal_seed_f4"},
      {&pso_retouch_heal_relax_f4_, @"retouch_heal_relax_f4"},
      {&pso_retouch_heal_apply_f4_, @"retouch_heal_apply_f4"},
      {&pso_retouch_pm_search_f4_, @"retouch_pm_search_f4"},
      {&pso_retouch_pm_apply_f4_, @"retouch_pm_apply_f4"},
      // HW: P18 Track B — Programmable Pro Color Engine (pro_color_fp32.metal)
      {&pso_hal_extract_q4_f4_, @"halation_extract_q4_f4"},
      {&pso_hal_blur_h_f4_, @"halation_blur_h_f4"},
      {&pso_hal_blur_v_f4_, @"halation_blur_v_f4"},
      {&pso_hal_composite_f4_, @"halation_composite_f4"},
    // HW: P18 Track C — live GPU pro scopes + ICC soft-proof
    {&pso_clear_pro_scopes_, @"clear_pro_scopes_f4"},
    {&pso_compute_pro_scopes_, @"compute_pro_scopes_f4"},
    {&pso_render_pro_scopes_, @"render_pro_scopes_tex_f4"},
    {&pso_softproof_blit_, @"softproof_colorout_blit_f4"},
    {&pso_softproof_pack16_, @"softproof_colorout_pack16_f4"},
    {&pso_softproof_pack8_, @"softproof_colorout_pack8_f4"},
      /// P19 Track B — unlimited multi-instance compiled layer DAG
    {&pso_layer_dag_f4_, @"layer_dag_apply_f4"},
    {&pso_layer_dag_finish_f4_, @"layer_dag_finish_f4"},
  };
  for (const auto& entry : kPsoTable) {
    id<MTLFunction> fn = [spatial_lib_ newFunctionWithName:entry.name];
    if (!fn) { err = std::string("Missing Metal kernel: ") + entry.name.UTF8String; return false; }
    NSError* pe = nil;
    *entry.slot = [device_ newComputePipelineStateWithFunction:fn error:&pe];
    if (!*entry.slot) {
      err = std::string("PSO compile failed for ") + entry.name.UTF8String;
      return false;
    }
  }

  buf_dummy_f32_ = [device_ newBufferWithLength:64 options:MTLResourceStorageModePrivate];
  buf_audit_ = [device_ newBufferWithLength:sizeof(uint32_t) * 2 options:MTLResourceStorageModeShared];
  {
    MTLTextureDescriptor* ldtd = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                                                  width:1 height:1 mipmapped:NO];
    ldtd.usage = MTLTextureUsageShaderWrite;
    ldtd.storageMode = MTLStorageModeShared;
    tex_layer_dummy_ = [device_ newTextureWithDescriptor:ldtd];
  }
  buf_scopes_hist_ = [device_ newBufferWithLength:sizeof(uint32_t) * 1024 options:MTLResourceStorageModeShared];
  // HW: P18 Track C — lightweight scope metrics + identity soft-proof 3D LUT fallback.
  buf_scope_metrics_ = [device_ newBufferWithLength:sizeof(uint32_t) * 16 options:MTLResourceStorageModeShared];
  {
    SoftProofLut ident = softproof_identity_lut();
    const int kn = SoftProofLut::kSize;
    MTLTextureDescriptor* ltd = [MTLTextureDescriptor new];
    ltd.textureType = MTLTextureType3D;
    ltd.pixelFormat = MTLPixelFormatRGBA32Float;
    ltd.width = kn; ltd.height = kn; ltd.depth = kn;
    ltd.mipmapLevelCount = 1;
    ltd.storageMode = MTLStorageModeShared;
    ltd.usage = MTLTextureUsageShaderRead;
    tex_softproof_lut_ = [device_ newTextureWithDescriptor:ltd];
    if (tex_softproof_lut_) {
      [tex_softproof_lut_ replaceRegion:MTLRegionMake3D(0, 0, 0, kn, kn, kn)
                            mipmapLevel:0 slice:0
                              withBytes:ident.rgba.data()
                            bytesPerRow:size_t(kn) * 4 * sizeof(float)
                          bytesPerImage:size_t(kn) * kn * 4 * sizeof(float)];
    }
    softproof_lut_key_ = "identity";
    softproof_profile_label_ = "identity";
    softproof_lut_gamut_valid_ = false;
  }

  fuser_ = std::make_unique<ShaderGraphFuser>(device_, spatial_lib_);
  ane_ = std::make_unique<AneEngine>(device_);
  neural_ = std::make_unique<NeuralDenoiseSrEngine>();
  return true;
}

bool MetalEngine::load_raw(const std::string& path, std::string& err) {
  drain_async_drawable_slot();
  invalidate_cache_state();
  raster_cache_.clear();
  if (!load_raw_zero_copy(device_, path, raw_, err)) return false;
  ++raw_generation_;
  return true;
}

void MetalEngine::set_preloaded_raw(LoadedRaw&& raw) {
  drain_async_drawable_slot();
  invalidate_cache_state();
  raster_cache_.clear();
  raw_ = std::move(raw);
  ++raw_generation_;
}

bool MetalEngine::ensure_buffers(uint32_t full_w, uint32_t full_h, uint32_t work_w, uint32_t work_h) {
  const MTLResourceOptions priv = MTLResourceStorageModePrivate;
  const MTLResourceOptions shared = MTLResourceStorageModeShared;

  if (full_w != alloc_full_w_ || full_h != alloc_full_h_) {
    buf_demosaic_f4_ = [device_ newBufferWithLength:size_t(full_w) * full_h * sizeof(float) * 4 options:priv];
    alloc_full_w_ = full_w;
    alloc_full_h_ = full_h;
    demosaic_cache_.invalidate();
    spatial_cache_.invalidate();
  }

  if (work_w != alloc_work_w_ || work_h != alloc_work_h_) {
    const size_t npix = size_t(work_w) * work_h;
    const size_t f4_bytes = npix * sizeof(float) * 4;
    for (id<MTLBuffer> __strong* b : {&buf_spatial_cache_f4_, &buf_ping_f4_, &buf_pong_f4_}) {
      *b = [device_ newBufferWithLength:f4_bytes options:shared];
    }
    buf_orig_f4_ = [device_ newBufferWithLength:f4_bytes options:priv];
    for (id<MTLBuffer> __strong* b : {&buf_mask_f32_, &buf_mask_drawn_f32_, &buf_mask_exp_f32_, &buf_mask_cb_f32_}) {
      *b = [device_ newBufferWithLength:npix * sizeof(float) options:shared];
    }
    ensure_buf_opts(device_, buf_out_pack_, npix * sizeof(uint16_t) * 4, shared);

    te_map_w_ = std::max(1u, (work_w + 3u) / 4u);
    te_map_h_ = std::max(1u, (work_h + 3u) / 4u);
    const size_t te_bytes = size_t(te_map_w_) * te_map_h_ * sizeof(float);
    buf_te_q4_a_ = [device_ newBufferWithLength:te_bytes options:priv];
    buf_te_q4_b_ = [device_ newBufferWithLength:te_bytes options:priv];
    MTLTextureDescriptor* td =
        [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatR32Float
                                                           width:te_map_w_ height:te_map_h_ mipmapped:NO];
    td.storageMode = MTLStorageModePrivate;
    td.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
    tex_te_q4_ = [device_ newTextureWithDescriptor:td];

    // WHY: P18 Track B: quarter-resolution halation / bloom pyramid scratch (private,
    // WHY: GPU-only). Sized from the working resolution like the tone-equalizer map.
    hal_q_w_ = std::max(1u, (work_w + 3u) / 4u);
    hal_q_h_ = std::max(1u, (work_h + 3u) / 4u);
    const size_t hal_bytes = size_t(hal_q_w_) * hal_q_h_ * sizeof(float) * 4;
    for (id<MTLBuffer> __strong* b : {&buf_hal_q4_a_, &buf_hal_q4_b_, &buf_hal_q4_c_, &buf_hal_q4_d_}) {
      *b = [device_ newBufferWithLength:hal_bytes options:priv];
    }

    alloc_work_w_ = work_w;
    alloc_work_h_ = work_h;
    spatial_cache_.invalidate();
    te_cache_.invalidate();
    mask_exp_cache_.invalidate();
    mask_cb_cache_.invalidate();
  }
  return true;
}

bool MetalEngine::ensure_rasters(const PipeState& state, std::string& err) {
  namespace fs = std::filesystem;
  for (const auto& rf : state.rasterfiles) {
    if (!rf.enabled) continue;
    std::string full_path;
    if (!resolve_raster_mask_path(rf, raster_root_override_, full_path, err)) return false;
    std::error_code ec;
    uint64_t fsz = fs::file_size(full_path, ec);
    auto it = raster_cache_.find(rf.multi_priority);
    if (it != raster_cache_.end() && it->second.path == full_path &&
        it->second.file_size == fsz && it->second.space == rf.space &&
        it->second.exif_orientation == raw_.info.exif_orientation) {
      continue;
    }
    LoadedRaster lr{nil, 0, 0, full_path, rf.space, raw_.info.exif_orientation, fsz};
    if (!load_raster_mask_oriented_zero_copy(device_, full_path, rf.space,
                                             raw_.info.rawprepare_width, raw_.info.rawprepare_height,
                                             raw_.info.exif_orientation, lr.buf, lr.w, lr.h, err)) {
      return false;
    }
    raster_cache_[rf.multi_priority] = std::move(lr);
    // WHY: a fresh raster mask invalidates the masks cached against the previous one.
    mask_exp_cache_.invalidate();
    mask_cb_cache_.invalidate();
  }
  return true;
}

bool MetalEngine::ensure_lut3d(const Lut3DParams& p, std::string& err) {
  if (!p.enabled || p.filepath.empty()) return true;
  if (lut3d_cache_.tex != nil && lut3d_cache_.path == p.filepath) return true;
  CubeLut3D cube;
  if (!load_cube_lut3d(p.filepath, cube, err)) return false;
  MTLTextureDescriptor* td = [[MTLTextureDescriptor alloc] init];
  td.textureType = MTLTextureType3D;
  td.pixelFormat = MTLPixelFormatRGBA32Float;
  td.width = cube.size;
  td.height = cube.size;
  td.depth = cube.size;
  td.storageMode = MTLStorageModeShared;
  td.usage = MTLTextureUsageShaderRead;
  id<MTLTexture> tex = [device_ newTextureWithDescriptor:td];
  if (!tex) { err = "Failed to allocate Metal 3D LUT texture"; return false; }
  [tex replaceRegion:MTLRegionMake3D(0, 0, 0, cube.size, cube.size, cube.size)
         mipmapLevel:0 slice:0
           withBytes:cube.rgba.data()
         bytesPerRow:size_t(cube.size) * 4 * sizeof(float)
       bytesPerImage:size_t(cube.size) * cube.size * 4 * sizeof(float)];
  lut3d_cache_.tex = tex;
  lut3d_cache_.path = p.filepath;
  std::memcpy(lut3d_cache_.dom_min, cube.domain_min, sizeof(cube.domain_min));
  std::memcpy(lut3d_cache_.dom_max, cube.domain_max, sizeof(cube.domain_max));
  return true;
}

// HW: P18 Track C — live GPU pro scopes + ColorSync ICC soft-proof 3D LUT
bool MetalEngine::ensure_scope_resources() {
if (!buf_scope_metrics_) {
  buf_scope_metrics_ = [device_ newBufferWithLength:sizeof(uint32_t) * 16
                                           options:MTLResourceStorageModeShared];
}
if (!buf_vs_density_) {
  buf_vs_density_ = [device_ newBufferWithLength:256u * 256u * sizeof(uint32_t)
                                         options:MTLResourceStorageModeShared];
  buf_wf_density_ = [device_ newBufferWithLength:256u * 128u * sizeof(uint32_t)
                                         options:MTLResourceStorageModeShared];
  buf_pd_density_ = [device_ newBufferWithLength:384u * 128u * sizeof(uint32_t)
                                         options:MTLResourceStorageModeShared];
}
if (!tex_scope_vs_) {
  auto make = [&](uint32_t w, uint32_t h) -> id<MTLTexture> {
    MTLTextureDescriptor* td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                                                 width:w
                                                                                height:h
                                                                             mipmapped:NO];
    td.storageMode = MTLStorageModeShared;
    td.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
    return [device_ newTextureWithDescriptor:td];
  };
  tex_scope_vs_ = make(256u, 256u);
  tex_scope_wf_ = make(256u, 128u);
  tex_scope_pd_ = make(384u, 128u);
}
return buf_scope_metrics_ && buf_vs_density_ && buf_wf_density_ && buf_pd_density_ &&
       tex_scope_vs_ && tex_scope_wf_ && tex_scope_pd_;
}

bool MetalEngine::ensure_softproof_lut(const SoftProofParams& sp, const ColorOutParams& co,
                                     bool soft_proof_active, std::string& err) {
std::string target;
std::string icc_path;
int32_t intent = 1;  // relative colorimetric for the gamut probe
if (soft_proof_active) {
  target = sp.profile;
  icc_path = sp.icc_path;
  intent = sp.intent;
} else {
  if (!co.icc_file.empty()) {
    target = co.icc_file;
  } else {
    switch (co.color_space) {
      case OutputColorSpace::DisplayP3: target = "display-p3"; break;
      case OutputColorSpace::AdobeRGB: target = "adobe-rgb"; break;
      case OutputColorSpace::Rec2020: target = "rec2020"; break;
      case OutputColorSpace::CustomICC: target = co.icc_file; break;
      case OutputColorSpace::SRGB:
      default: target = co.display_p3 ? "display-p3" : "srgb"; break;
    }
  }
}
std::string label, icc_file, rerr;
if (!softproof_resolve_target(target, icc_path, label, icc_file, rerr)) {
  if (soft_proof_active) { err = rerr; return false; }
  // WHY: An unresolvable display gamut must never fail a render: keep identity metrics.
  if (softproof_lut_key_ != "identity") {
    SoftProofLut ident = softproof_identity_lut();
    const int kn = SoftProofLut::kSize;
    if (tex_softproof_lut_) {
      [tex_softproof_lut_ replaceRegion:MTLRegionMake3D(0, 0, 0, kn, kn, kn)
                            mipmapLevel:0 slice:0
                              withBytes:ident.rgba.data()
                            bytesPerRow:size_t(kn) * 4 * sizeof(float)
                          bytesPerImage:size_t(kn) * kn * 4 * sizeof(float)];
    }
    softproof_lut_key_ = "identity";
    softproof_profile_label_ = "identity";
    softproof_lut_gamut_valid_ = false;
  }
  return true;
}
const std::string key = label + "|" + icc_file + "|" + std::to_string(intent);
if (key == softproof_lut_key_ && tex_softproof_lut_ != nil) return true;
SoftProofLut lut;
std::string lerr;
if (!softproof_build_lut(target, icc_path, intent, lut, lerr) || !tex_softproof_lut_) {
  if (soft_proof_active) {
    err = lerr.empty() ? "SOFT_PROOF_LUT_FAILED: cannot build the soft-proof 3D LUT" : lerr;
    return false;
  }
  softproof_lut_key_ = key;
  softproof_profile_label_ = label;
  softproof_lut_gamut_valid_ = false;
  return true;
}
const int kn = SoftProofLut::kSize;
[tex_softproof_lut_ replaceRegion:MTLRegionMake3D(0, 0, 0, kn, kn, kn)
                      mipmapLevel:0 slice:0
                        withBytes:lut.rgba.data()
                      bytesPerRow:size_t(kn) * 4 * sizeof(float)
                    bytesPerImage:size_t(kn) * kn * 4 * sizeof(float)];
softproof_lut_key_ = key;
softproof_profile_label_ = label;
softproof_lut_gamut_valid_ = lut.gamut_valid;
return true;
}

}  // namespace bt
