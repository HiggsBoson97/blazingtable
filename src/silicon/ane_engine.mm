#import "silicon/ane_engine.h"
#import "silicon/model_manager.h"
#import "silicon/sam31_mask_engine.h"
#import <CoreGraphics/CoreGraphics.h>
#import <Foundation/Foundation.h>
#import <ImageIO/ImageIO.h>
#import <UniformTypeIdentifiers/UniformTypeIdentifiers.h>
#include <algorithm>
#include <cctype>
#include <vector>

namespace bt {

std::string list_ai_models_json() {
  return format_models_list_json();
}

bool export_mask_png16(const std::string& out_path,
                       const float* mask_f32,
                       uint32_t width,
                       uint32_t height,
                       std::string& err) {
  if (!mask_f32 || width == 0 || height == 0) {
    err = "Invalid mask buffer for PNG export";
    return false;
  }
  @autoreleasepool {
    std::vector<uint16_t> g16(size_t(width) * height);
    for (size_t i = 0; i < g16.size(); ++i) {
      float v = std::clamp(mask_f32[i], 0.0f, 1.0f);
      g16[i] = uint16_t(v * 65535.0f + 0.5f);
    }
    CGColorSpaceRef cs = CGColorSpaceCreateDeviceGray();
    CGDataProviderRef prov = CGDataProviderCreateWithData(
        nullptr, g16.data(), g16.size() * sizeof(uint16_t), nullptr);
    CGBitmapInfo bi = CGBitmapInfo(uint32_t(kCGImageAlphaNone) | uint32_t(kCGBitmapByteOrder16Little));
    CGImageRef img = CGImageCreate(width, height, 16, 16, size_t(width) * 2,
                                   cs, bi, prov, nullptr, false, kCGRenderingIntentDefault);
    CGDataProviderRelease(prov);
    CGColorSpaceRelease(cs);
    if (!img) {
      err = "CGImageCreate(Gray16) failed for AI mask";
      return false;
    }
    NSURL* url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:out_path.c_str()]];
    CGImageDestinationRef dest = CGImageDestinationCreateWithURL(
        (__bridge CFURLRef)url, (__bridge CFStringRef)UTTypePNG.identifier, 1, nullptr);
    if (!dest) {
      CGImageRelease(img);
      err = "CGImageDestinationCreateWithURL failed for AI mask: " + out_path;
      return false;
    }
    CGImageDestinationAddImage(dest, img, nullptr);
    BOOL ok = CGImageDestinationFinalize(dest);
    CFRelease(dest);
    CGImageRelease(img);
    if (!ok) err = "Failed to finalize AI mask PNG: " + out_path;
    return ok == YES;
  }
}

bool export_mask_overlay_image(const std::string& out_path,
                               const uint8_t* bgra8_preview,
                               uint32_t preview_w,
                               uint32_t preview_h,
                               const float* mask_f32,
                               uint32_t mask_w,
                               uint32_t mask_h,
                               std::string& err,
                               uint32_t req_out_w,
                               uint32_t req_out_h) {
  if (!bgra8_preview || !mask_f32 || preview_w == 0 || preview_h == 0 || mask_w == 0 || mask_h == 0) {
    err = "Invalid buffers for mask overlay export";
    return false;
  }
  const uint32_t ow = (req_out_w > 0 && req_out_h > 0) ? req_out_w : preview_w;
  const uint32_t oh = (req_out_w > 0 && req_out_h > 0) ? req_out_h : preview_h;
  @autoreleasepool {
    std::vector<uint8_t> rgba(size_t(ow) * oh * 4);
    const float sx_scale = float(preview_w) / float(ow);
    const float sy_scale = float(preview_h) / float(oh);
    for (uint32_t y = 0; y < oh; ++y) {
      const float py_f = std::clamp((float(y) + 0.5f) * sy_scale - 0.5f, 0.0f, float(preview_h - 1u));
      const uint32_t py0 = uint32_t(std::floor(py_f));
      const uint32_t py1 = std::min(py0 + 1u, preview_h - 1u);
      const float fy = py_f - float(py0);
      const uint32_t my = std::min(mask_h - 1u, uint32_t((uint64_t(y) * mask_h) / oh));
      for (uint32_t x = 0; x < ow; ++x) {
        const float px_f = std::clamp((float(x) + 0.5f) * sx_scale - 0.5f, 0.0f, float(preview_w - 1u));
        const uint32_t px0 = uint32_t(std::floor(px_f));
        const uint32_t px1 = std::min(px0 + 1u, preview_w - 1u);
        const float fx = px_f - float(px0);
        const uint32_t mx = std::min(mask_w - 1u, uint32_t((uint64_t(x) * mask_w) / ow));
        const float m = std::clamp(mask_f32[size_t(my) * mask_w + mx], 0.0f, 1.0f);
        const size_t i00 = (size_t(py0) * preview_w + px0) * 4;
        const size_t i10 = (size_t(py0) * preview_w + px1) * 4;
        const size_t i01 = (size_t(py1) * preview_w + px0) * 4;
        const size_t i11 = (size_t(py1) * preview_w + px1) * 4;
        const float w00 = (1.0f - fx) * (1.0f - fy), w10 = fx * (1.0f - fy);
        const float w01 = (1.0f - fx) * fy, w11 = fx * fy;
        const float r = w00 * bgra8_preview[i00 + 2] + w10 * bgra8_preview[i10 + 2] +
                        w01 * bgra8_preview[i01 + 2] + w11 * bgra8_preview[i11 + 2];
        const float g = w00 * bgra8_preview[i00 + 1] + w10 * bgra8_preview[i10 + 1] +
                        w01 * bgra8_preview[i01 + 1] + w11 * bgra8_preview[i11 + 1];
        const float b = w00 * bgra8_preview[i00 + 0] + w10 * bgra8_preview[i10 + 0] +
                        w01 * bgra8_preview[i01 + 0] + w11 * bgra8_preview[i11 + 0];
        // Semi-transparent ruby overlay + crisp contour rim at mask transition
        float alpha = 0.50f * m;
        bool rim = (m > 0.28f && m < 0.72f);
        float or_ = rim ? 255.0f : 235.0f;
        float og_ = rim ? 55.0f : 32.0f;
        float ob_ = rim ? 95.0f : 72.0f;
        float a = rim ? 0.85f : alpha;
        const size_t idx = (size_t(y) * ow + x) * 4;
        rgba[idx + 0] = uint8_t(std::clamp(r * (1.0f - a) + or_ * a, 0.0f, 255.0f));
        rgba[idx + 1] = uint8_t(std::clamp(g * (1.0f - a) + og_ * a, 0.0f, 255.0f));
        rgba[idx + 2] = uint8_t(std::clamp(b * (1.0f - a) + ob_ * a, 0.0f, 255.0f));
        rgba[idx + 3] = 255;
      }
    }
    CGColorSpaceRef cs = CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
    CGDataProviderRef prov = CGDataProviderCreateWithData(nullptr, rgba.data(), rgba.size(), nullptr);
    CGBitmapInfo bi = CGBitmapInfo(uint32_t(kCGImageAlphaNoneSkipLast) | uint32_t(kCGBitmapByteOrderDefault));
    CGImageRef img = CGImageCreate(ow, oh, 8, 32, size_t(ow) * 4,
                                   cs, bi, prov, nullptr, false, kCGRenderingIntentPerceptual);
    CGDataProviderRelease(prov);
    CGColorSpaceRelease(cs);
    if (!img) { err = "CGImageCreate failed for mask overlay"; return false; }

    std::string ext;
    auto dot = out_path.rfind('.');
    if (dot != std::string::npos) {
      ext = out_path.substr(dot + 1);
      std::transform(ext.begin(), ext.end(), ext.begin(), ::tolower);
    }
    NSString* uti = (ext == "png") ? UTTypePNG.identifier : UTTypeJPEG.identifier;
    NSURL* url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:out_path.c_str()]];
    CGImageDestinationRef dest = CGImageDestinationCreateWithURL((__bridge CFURLRef)url, (__bridge CFStringRef)uti, 1, nullptr);
    if (!dest) { CGImageRelease(img); err = "CGImageDestinationCreateWithURL failed for overlay"; return false; }
    NSDictionary* props = @{ (id)kCGImageDestinationLossyCompressionQuality : @(0.92) };
    CGImageDestinationAddImage(dest, img, (__bridge CFDictionaryRef)props);
    BOOL ok = CGImageDestinationFinalize(dest);
    CFRelease(dest);
    CGImageRelease(img);
    if (!ok) err = "Failed to write mask overlay: " + out_path;
    return ok == YES;
  }
}

AneEngine::AneEngine(id<MTLDevice> device) : device_(device) {}

AneEngine::~AneEngine() {
  sam31_.reset();
}

void AneEngine::clear_mask_cache() {
  if (sam31_) sam31_->clear_frame_cache();
}

bool AneEngine::prewarm_for_specs(const std::vector<AiMaskSpec>& specs, std::string* err) {
  if (specs.empty()) return true;
  const std::string models_root = ModelManager::default_models_dir();
  return Sam31MaskEngine::prewarm_for_specs(Sam31ModelPaths::from_models_root(models_root), specs, err);
}

bool AneEngine::compute_ai_mask_f32(const uint8_t* bgra8,
                                    uint32_t width,
                                    uint32_t height,
                                    uint32_t exif_orientation,
                                    const AiMaskSpec& spec,
                                    id<MTLBuffer> __strong& out_mask_buf,
                                    uint32_t& out_w,
                                    uint32_t& out_h,
                                    std::string& out_backend,
                                    double& out_ms,
                                    std::string& err,
                                    uint64_t frame_key,
                                    double* out_image_encoder_ms,
                                    double* out_prompt_ms,
                                    double* out_birefnet_ms,
                                    bool* out_disk_cache_hit,
                                    bool* out_birefnet_disk_cache_hit,
                                    double* out_disk_load_ms) {
  out_mask_buf = nil;
  out_w = 0;
  out_h = 0;
  out_backend.clear();
  out_ms = 0.0;
  err.clear();

  const std::string models_root = ModelManager::default_models_dir();
  if (!sam31_ || sam31_models_root_ != models_root) {
    sam31_models_root_ = models_root;
    sam31_ = std::make_unique<Sam31MaskEngine>(Sam31ModelPaths::from_models_root(models_root));
  }

  Sam31MaskResult meta;
  if (!sam31_->compute_mask_metal_zero_copy(device_, bgra8, width, height, 4u, true,
                                            exif_orientation, 0u, 0u, spec,
                                            out_mask_buf, meta, err, frame_key)) {
    return false;
  }

  out_w = meta.sensor_w;
  out_h = meta.sensor_h;
  out_backend = meta.backend;
  out_ms = meta.total_ms;
  if (out_image_encoder_ms) *out_image_encoder_ms = meta.image_encoder_ms;
  if (out_prompt_ms) *out_prompt_ms = meta.prompt_ms;
  if (out_birefnet_ms) *out_birefnet_ms = meta.birefnet_ms;
  if (out_disk_cache_hit) *out_disk_cache_hit = meta.disk_cache_hit;
  if (out_birefnet_disk_cache_hit) *out_birefnet_disk_cache_hit = meta.birefnet_disk_cache_hit;
  if (out_disk_load_ms) *out_disk_load_ms = meta.disk_load_ms;
  return out_mask_buf != nil;
}

}  // namespace bt
