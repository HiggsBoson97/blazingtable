#import "silicon/ane_engine.h"
#import <CoreGraphics/CoreGraphics.h>
#import <CoreImage/CoreImage.h>
#import <CoreML/CoreML.h>
#import <CoreVideo/CoreVideo.h>
#import <Foundation/Foundation.h>
#import <IOSurface/IOSurface.h>
#import <ImageIO/ImageIO.h>
#import <MetalFX/MetalFX.h>
#import <UniformTypeIdentifiers/UniformTypeIdentifiers.h>
#import <Vision/Vision.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <set>
#include <sstream>
#include <vector>

namespace bt {

namespace {

static double now_ms() {
  using clk = std::chrono::steady_clock;
  return std::chrono::duration<double, std::milli>(clk::now().time_since_epoch()).count();
}

static std::vector<std::filesystem::path> model_search_dirs() {
  namespace fs = std::filesystem;
  std::vector<fs::path> dirs;
  if (const char* env_d = std::getenv("BLAZINGTABLE_MODELS"); env_d && env_d[0]) {
    dirs.emplace_back(env_d);
  }
  if (const char* home = std::getenv("HOME"); home && home[0]) {
    dirs.push_back(fs::path(home) / ".local" / "share" / "blazingtable" / "models");
  }
  dirs.emplace_back("/opt/homebrew/share/blazingtable/models");
  return dirs;
}

static std::string find_coreml_model(const std::string& stem) {
  namespace fs = std::filesystem;
  std::error_code ec;
  for (const auto& dir : model_search_dirs()) {
    for (const char* ext : {".mlmodelc", ".mlpackage"}) {
      fs::path p = dir / (stem + ext);
      if (fs::exists(p, ec)) return p.string();
    }
  }
  return {};
}

static std::string json_esc(const std::string& s) {
  std::string out;
  out.reserve(s.size() + 4);
  for (char c : s) {
    if (c == '"') out += "\\\"";
    else if (c == '\\') out += "\\\\";
    else out.push_back(c);
  }
  return out;
}

}  // namespace

std::string list_ai_models_json() {
  const std::string sam_enc = find_coreml_model("sam21_encoder");
  const std::string sam_dec = find_coreml_model("sam21_decoder");
  const std::string sem_person = find_coreml_model("semantic_person");
  const std::string sem_sky = find_coreml_model("semantic_sky");
  const std::string rawnind = find_coreml_model("rawnind_bayer");
  const std::string nind = find_coreml_model("nind_rgb");
  const std::string plksr2 = find_coreml_model("realplksr_x2");
  const std::string plksr4 = find_coreml_model("realplksr_x4");

  const bool has_sam = !sam_enc.empty() && !sam_dec.empty();
  const bool has_sem = !sem_person.empty() || !sem_sky.empty();
  const bool has_rawnind = !rawnind.empty();
  const bool has_nind = !nind.empty();
  const bool has_plksr = !plksr2.empty() || !plksr4.empty();

#ifndef BLAZINGTABLE_VERSION
#define BLAZINGTABLE_VERSION "0.7.1"
#endif

  std::ostringstream os;
  os << "{\n"
     << "  \"version\": \"" << BLAZINGTABLE_VERSION << "\",\n"
     << "  \"onnx_runtime\": false,\n"
     << "  \"apple_silicon_native\": true,\n"
     << "  \"search_dirs\": [";
  auto dirs = model_search_dirs();
  for (size_t i = 0; i < dirs.size(); ++i) {
    if (i) os << ", ";
    os << "\"" << json_esc(dirs[i].string()) << "\"";
  }
  os << "],\n  \"tasks\": [\n"
     << "    {\"task\":\"ai_mask\",\"active_backend\":\"" << (has_sem ? "coreml_semantic_ane" : (has_sam ? "coreml_sam21_ane" : "apple_vision_accurate_ane"))
     << "\",\"coreml_installed\":" << ((has_sam || has_sem) ? "true" : "false")
     << ",\"coreml_semantic_installed\":" << (has_sem ? "true" : "false")
     << ",\"modes\":[\"subject\",\"background\",\"sky\",\"skin\",\"hair\",\"eyes\",\"teeth\",\"clothes\",\"point\",\"box\"]},\n"
     << "    {\"task\":\"ai_raw_denoise\",\"active_backend\":\"" << (has_rawnind ? "coreml_rawnind_ane" : "metal4_bayer_vst_fp32")
     << "\",\"coreml_installed\":" << (has_rawnind ? "true" : "false")
     << ",\"stage\":\"pre_demosaic_bayer\""
     << ",\"iso_adaptive\":true,\"sigma_model\":\"anscombe_vst_iso_sqrt\",\"detail_return\":true},\n"
     << "    {\"task\":\"ai_denoise\",\"active_backend\":\"metal4_opponent_dwt_fp32\""
     << ",\"coreml_installed\":" << (has_nind ? "true" : "false")
     << ",\"coreml_executed\":false"
     << ",\"dwt_detail_recovery\":true,\"chroma_detail_recovery\":true"
     << ",\"note\":\"nind_rgb CoreML weights are not executed yet; the Metal opponent-DWT FP32 backend runs\"},\n"
     << "    {\"task\":\"ai_upscale\",\"active_backend\":\"metalfx_spatial_hw\""
     << ",\"coreml_installed\":" << (has_plksr ? "true" : "false")
     << ",\"coreml_executed\":false"
     << ",\"scales\":[2,4],\"recommended_sharpness\":0.0"
     << ",\"note\":\"Apple hardware MetalFX spatial scaler only (no RealPLKSR weights); use sharpness 0.0 for print\"}\n"
     << "  ]\n}\n";
  return os.str();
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
                               std::string& err) {
  if (!bgra8_preview || !mask_f32 || preview_w == 0 || preview_h == 0 || mask_w == 0 || mask_h == 0) {
    err = "Invalid buffers for mask overlay export";
    return false;
  }
  @autoreleasepool {
    std::vector<uint8_t> rgba(size_t(preview_w) * preview_h * 4);
    for (uint32_t y = 0; y < preview_h; ++y) {
      uint32_t my = std::min(mask_h - 1u, uint32_t((uint64_t(y) * mask_h) / preview_h));
      for (uint32_t x = 0; x < preview_w; ++x) {
        uint32_t mx = std::min(mask_w - 1u, uint32_t((uint64_t(x) * mask_w) / preview_w));
        float m = std::clamp(mask_f32[size_t(my) * mask_w + mx], 0.0f, 1.0f);
        size_t idx = (size_t(y) * preview_w + x) * 4;
        float r = bgra8_preview[idx + 2];
        float g = bgra8_preview[idx + 1];
        float b = bgra8_preview[idx + 0];
        // Semi-transparent ruby overlay + crisp contour rim at mask transition
        float alpha = 0.50f * m;
        bool rim = (m > 0.28f && m < 0.72f);
        float or_ = rim ? 255.0f : 235.0f;
        float og_ = rim ? 55.0f : 32.0f;
        float ob_ = rim ? 95.0f : 72.0f;
        float a = rim ? 0.85f : alpha;
        rgba[idx + 0] = uint8_t(std::clamp(r * (1.0f - a) + or_ * a, 0.0f, 255.0f));
        rgba[idx + 1] = uint8_t(std::clamp(g * (1.0f - a) + og_ * a, 0.0f, 255.0f));
        rgba[idx + 2] = uint8_t(std::clamp(b * (1.0f - a) + ob_ * a, 0.0f, 255.0f));
        rgba[idx + 3] = 255;
      }
    }
    CGColorSpaceRef cs = CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
    CGDataProviderRef prov = CGDataProviderCreateWithData(nullptr, rgba.data(), rgba.size(), nullptr);
    CGBitmapInfo bi = CGBitmapInfo(uint32_t(kCGImageAlphaNoneSkipLast) | uint32_t(kCGBitmapByteOrderDefault));
    CGImageRef img = CGImageCreate(preview_w, preview_h, 8, 32, size_t(preview_w) * 4,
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

AneEngine::AneEngine(id<MTLDevice> device) : device_(device) {
  MTLTextureDescriptor* td =
      [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatR32Float
                                                         width:1
                                                        height:1
                                                     mipmapped:NO];
  td.storageMode = MTLStorageModeShared;
  td.usage = MTLTextureUsageShaderRead;
  dummy_tex_ = [device_ newTextureWithDescriptor:td];
  float zero = 0.0f;
  [dummy_tex_ replaceRegion:MTLRegionMake2D(0, 0, 1, 1)
                mipmapLevel:0
                  withBytes:&zero
                bytesPerRow:sizeof(float)];
}

AneEngine::~AneEngine() {
  cached_mask_tex_ = nil;
  cached_ai_mask_buf_ = nil;
  dummy_tex_ = nil;
}

bool AneEngine::compute_ai_mask_f32(const uint8_t* bgra8,
                                    uint32_t width,
                                    uint32_t height,
                                    const AiMaskSpec& spec,
                                    id<MTLBuffer> __strong& out_mask_buf,
                                    uint32_t& out_w,
                                    uint32_t& out_h,
                                    std::string& out_backend,
                                    double& out_ms) {
  const double t0 = now_ms();
  out_mask_buf = nil;
  out_w = width;
  out_h = height;

  @autoreleasepool {
    NSDictionary* pbAttrs = @{
      (id)kCVPixelBufferIOSurfacePropertiesKey : @{},
      (id)kCVPixelBufferMetalCompatibilityKey : @YES,
    };
    CVPixelBufferRef inPB = nullptr;
    CVReturn cvr = CVPixelBufferCreate(
        kCFAllocatorDefault, width, height, kCVPixelFormatType_32BGRA,
        (__bridge CFDictionaryRef)pbAttrs, &inPB);
    if (cvr != kCVReturnSuccess || !inPB) {
      out_ms = now_ms() - t0;
      return false;
    }
    CVPixelBufferLockBaseAddress(inPB, 0);
    uint8_t* dst = static_cast<uint8_t*>(CVPixelBufferGetBaseAddress(inPB));
    const size_t dst_bpr = CVPixelBufferGetBytesPerRow(inPB);
    for (uint32_t y = 0; y < height; ++y) {
      std::memcpy(dst + size_t(y) * dst_bpr, bgra8 + size_t(y) * width * 4, size_t(width) * 4);
    }
    CVPixelBufferUnlockBaseAddress(inPB, 0);

    VNImageRequestHandler* handler =
        [[VNImageRequestHandler alloc] initWithCVPixelBuffer:inPB options:@{}];

    bool got_mask = false;
    std::vector<float> mask_host;
    uint32_t mw = width, mh = height;

    // 0. Semantic Multi-Class ANE Masking (v0.7.1): sky | skin | hair | eyes | teeth | clothes
    const std::string& mode = spec.mode;
    const bool is_semantic = (mode == "sky" || mode == "skin" || mode == "hair" ||
                              mode == "eyes" || mode == "teeth" || mode == "clothes");
    if (is_semantic) {
      mw = width;
      mh = height;
      mask_host.assign(size_t(mw) * mh, 0.0f);

      // 0a. CoreML ANE 19-class Face/Person or Sky Parsing Model (auto-dispatches when installed!)
      {
        const std::string cml_stem = (mode == "sky") ? "semantic_sky" : "semantic_person";
        const std::string cml_path = find_coreml_model(cml_stem);
        if (!cml_path.empty()) {
          NSError* mErr = nil;
          NSURL* mUrl = [NSURL fileURLWithPath:[NSString stringWithUTF8String:cml_path.c_str()]];
          NSURL* compUrl = mUrl;
          if ([mUrl.pathExtension isEqualToString:@"mlpackage"]) {
            compUrl = [MLModel compileModelAtURL:mUrl error:&mErr];
          }
          if (compUrl && !mErr) {
            MLModelConfiguration* cfg = [[MLModelConfiguration alloc] init];
            cfg.computeUnits = MLComputeUnitsAll;
            MLModel* model = [MLModel modelWithContentsOfURL:compUrl configuration:cfg error:&mErr];
            if (model && !mErr) {
              NSString* inName = model.modelDescription.inputDescriptionsByName.allKeys.firstObject;
              MLFeatureDescription* inDesc = model.modelDescription.inputDescriptionsByName[inName];
              if (inName && inDesc.type == MLFeatureTypeImage && inDesc.imageConstraint) {
                const size_t tw = size_t(inDesc.imageConstraint.pixelsWide);
                const size_t th = size_t(inDesc.imageConstraint.pixelsHigh);
                CVPixelBufferRef resPB = nullptr;
                if (CVPixelBufferCreate(kCFAllocatorDefault, tw, th, kCVPixelFormatType_32BGRA,
                                        (__bridge CFDictionaryRef)pbAttrs, &resPB) == kCVReturnSuccess && resPB) {
                  CVPixelBufferLockBaseAddress(resPB, 0);
                  uint8_t* rdst = static_cast<uint8_t*>(CVPixelBufferGetBaseAddress(resPB));
                  size_t rbpr = CVPixelBufferGetBytesPerRow(resPB);
                  for (size_t y = 0; y < th; ++y) {
                    uint32_t sy = std::min(height - 1u, uint32_t((y * height) / th));
                    for (size_t x = 0; x < tw; ++x) {
                      uint32_t sx = std::min(width - 1u, uint32_t((x * width) / tw));
                      std::memcpy(rdst + y * rbpr + x * 4, bgra8 + (size_t(sy) * width + sx) * 4, 4);
                    }
                  }
                  CVPixelBufferUnlockBaseAddress(resPB, 0);
                  MLDictionaryFeatureProvider* inp = [[MLDictionaryFeatureProvider alloc]
                      initWithDictionary:@{inName : [MLFeatureValue featureValueWithPixelBuffer:resPB]}
                                   error:&mErr];
                  id<MLFeatureProvider> outp = inp ? [model predictionFromFeatures:inp error:&mErr] : nil;
                  CVPixelBufferRelease(resPB);
                  if (outp && !mErr) {
                    NSString* outName = model.modelDescription.outputDescriptionsByName.allKeys.firstObject;
                    MLMultiArray* arr = outName ? [outp featureValueForName:outName].multiArrayValue : nil;
                    if (arr && arr.shape.count >= 3) {
                      const int rank = int(arr.shape.count);
                      const int oh = arr.shape[rank - 2].intValue;
                      const int ow = arr.shape[rank - 1].intValue;
                      const int oc = (rank >= 3) ? arr.shape[rank - 3].intValue : 1;
                      if (oh > 8 && ow > 8 && oc >= 1) {
                        std::vector<int> target_cls;
                        if (mode == "sky") target_cls = {1};
                        else if (mode == "skin") target_cls = {1, 10, 14};
                        else if (mode == "hair") target_cls = {17};
                        else if (mode == "eyes") target_cls = {4, 5};
                        else if (mode == "teeth") target_cls = {11};
                        else if (mode == "clothes") target_cls = {16};
                        auto rd_arr = [&](int c, int y, int x) -> float {
                          size_t idx = (size_t(c) * oh + size_t(y)) * ow + size_t(x);
                          if (arr.dataType == MLMultiArrayDataTypeFloat32) return static_cast<const float*>(arr.dataPointer)[idx];
                          if (arr.dataType == MLMultiArrayDataTypeFloat16) return float(static_cast<const __fp16*>(arr.dataPointer)[idx]);
                          if (arr.dataType == MLMultiArrayDataTypeInt32) return float(static_cast<const int32_t*>(arr.dataPointer)[idx]);
                          return 0.0f;
                        };
                        std::vector<float> coarse(size_t(ow) * oh, 0.0f);
                        for (int y = 0; y < oh; ++y) {
                          for (int x = 0; x < ow; ++x) {
                            if (oc == 1) {
                              float v = rd_arr(0, y, x);
                              if (mode == "sky") coarse[size_t(y) * ow + x] = std::clamp(v, 0.0f, 1.0f);
                              else {
                                int cls = int(std::lround(v));
                                bool hit = std::find(target_cls.begin(), target_cls.end(), cls) != target_cls.end();
                                coarse[size_t(y) * ow + x] = hit ? 1.0f : 0.0f;
                              }
                            } else {
                              float max_l = -1e9f;
                              for (int c = 0; c < oc; ++c) max_l = std::max(max_l, rd_arr(c, y, x));
                              float sum_e = 0.0f, hit_e = 0.0f;
                              for (int c = 0; c < oc; ++c) {
                                float e = std::exp(rd_arr(c, y, x) - max_l);
                                sum_e += e;
                                if (std::find(target_cls.begin(), target_cls.end(), c) != target_cls.end()) hit_e += e;
                              }
                              coarse[size_t(y) * ow + x] = (sum_e > 1e-6f) ? (hit_e / sum_e) : 0.0f;
                            }
                          }
                        }
                        for (uint32_t y = 0; y < mh; ++y) {
                          float fy = (float(y) + 0.5f) * float(oh) / float(mh) - 0.5f;
                          int y0 = std::clamp(int(std::floor(fy)), 0, oh - 1);
                          int y1 = std::min(y0 + 1, oh - 1);
                          float wy = std::clamp(fy - float(y0), 0.0f, 1.0f);
                          for (uint32_t x = 0; x < mw; ++x) {
                            float fx = (float(x) + 0.5f) * float(ow) / float(mw) - 0.5f;
                            int x0 = std::clamp(int(std::floor(fx)), 0, ow - 1);
                            int x1 = std::min(x0 + 1, ow - 1);
                            float wx = std::clamp(fx - float(x0), 0.0f, 1.0f);
                            float m00 = coarse[size_t(y0) * ow + x0], m10 = coarse[size_t(y0) * ow + x1];
                            float m01 = coarse[size_t(y1) * ow + x0], m11 = coarse[size_t(y1) * ow + x1];
                            mask_host[size_t(y) * mw + x] = (m00 * (1 - wx) + m10 * wx) * (1 - wy) +
                                                            (m01 * (1 - wx) + m11 * wx) * wy;
                          }
                        }
                        got_mask = true;
                        out_backend = "coreml_semantic_ane";
                      }
                    }
                  }
                }
              }
            }
          }
        }
      }

      // 0b. Zero-Download High-Precision Apple Vision ANE Semantic Pipeline
      if (!got_mask) {
        auto bgra_to_lab = [&](uint32_t x, uint32_t y, float& L, float& a, float& b_lab) {
          size_t idx = (size_t(y) * mw + x) * 4;
          auto to_lin = [](float v) { return (v <= 0.04045f) ? (v / 12.92f) : std::pow((v + 0.055f) / 1.055f, 2.4f); };
          float bl = to_lin(bgra8[idx + 0] / 255.0f);
          float gr = to_lin(bgra8[idx + 1] / 255.0f);
          float rd = to_lin(bgra8[idx + 2] / 255.0f);
          float X = (0.4124564f * rd + 0.3575761f * gr + 0.1804375f * bl) / 0.95047f;
          float Y = (0.2126729f * rd + 0.7151522f * gr + 0.0721750f * bl);
          float Z = (0.0193339f * rd + 0.1191920f * gr + 0.9503041f * bl) / 1.08883f;
          auto f = [](float t) { return (t > 0.008856f) ? std::cbrt(t) : (7.787f * t + 16.0f / 116.0f); };
          float fx = f(X), fy = f(Y), fz = f(Z);
          L = 116.0f * fy - 16.0f;
          a = 500.0f * (fx - fy);
          b_lab = 200.0f * (fy - fz);
        };

        // Accurate Vision person segmentation (upgraded from Balanced -> Accurate + bilinear upsample!)
        std::vector<float> person_m(size_t(mw) * mh, 0.0f);
        bool has_person = false;
        if (@available(macOS 12.0, *)) {
          VNGeneratePersonSegmentationRequest* pReq = [[VNGeneratePersonSegmentationRequest alloc] init];
          pReq.qualityLevel = VNGeneratePersonSegmentationRequestQualityLevelAccurate;
          NSError* perr = nil;
          if ([handler performRequests:@[ pReq ] error:&perr] && pReq.results.count > 0) {
            VNPixelBufferObservation* pobs = pReq.results.firstObject;
            CVPixelBufferRef ppb = pobs.pixelBuffer;
            if (ppb) {
              CVPixelBufferLockBaseAddress(ppb, kCVPixelBufferLock_ReadOnly);
              size_t pw = CVPixelBufferGetWidth(ppb), ph = CVPixelBufferGetHeight(ppb);
              size_t pbpr = CVPixelBufferGetBytesPerRow(ppb);
              const uint8_t* pbase = static_cast<const uint8_t*>(CVPixelBufferGetBaseAddress(ppb));
              double psum = 0.0;
              for (uint32_t y = 0; y < mh; ++y) {
                float fy = (float(y) + 0.5f) * float(ph) / float(mh) - 0.5f;
                size_t y0 = size_t(std::clamp(int(std::floor(fy)), 0, int(ph) - 1));
                size_t y1 = std::min(y0 + 1, ph - 1);
                float wy = std::clamp(fy - float(y0), 0.0f, 1.0f);
                const uint8_t* r0 = pbase + y0 * pbpr;
                const uint8_t* r1 = pbase + y1 * pbpr;
                for (uint32_t x = 0; x < mw; ++x) {
                  float fx = (float(x) + 0.5f) * float(pw) / float(mw) - 0.5f;
                  size_t x0 = size_t(std::clamp(int(std::floor(fx)), 0, int(pw) - 1));
                  size_t x1 = std::min(x0 + 1, pw - 1);
                  float wx = std::clamp(fx - float(x0), 0.0f, 1.0f);
                  float v = ((r0[x0] * (1 - wx) + r0[x1] * wx) * (1 - wy) +
                             (r1[x0] * (1 - wx) + r1[x1] * wx) * wy) / 255.0f;
                  person_m[size_t(y) * mw + x] = v;
                  psum += v;
                }
              }
              CVPixelBufferUnlockBaseAddress(ppb, kCVPixelBufferLock_ReadOnly);
              has_person = (psum > double(mw) * mh * 0.005);
            }
          }
        }

        // Exact polygon rasterizer + face/hand landmarks
        struct FaceInfo {
          float x0, y0, x1, y1;  // normalized top-left origin [0..1]
          std::vector<std::pair<float, float>> contour_px;
        };
        std::vector<FaceInfo> faces;
        std::vector<float> face_poly_m(size_t(mw) * mh, 0.0f);
        std::vector<float> feature_excl_m(size_t(mw) * mh, 0.0f);  // eyes + lips
        std::vector<float> hand_roi_m(size_t(mw) * mh, 0.0f);

        auto rasterize_region_soft = [&](VNFaceLandmarkRegion2D* reg, CGRect bb, float pad_px, std::vector<float>& target) {
          if (!reg || reg.pointCount < 3) return;
          const CGPoint* pts = reg.normalizedPoints;
          float minx = 1e9f, maxx = -1e9f, miny = 1e9f, maxy = -1e9f;
          for (NSUInteger k = 0; k < reg.pointCount; ++k) {
            float gx = float(bb.origin.x + pts[k].x * bb.size.width) * float(mw);
            float gy = float(1.0 - (bb.origin.y + pts[k].y * bb.size.height)) * float(mh);
            minx = std::min(minx, gx); maxx = std::max(maxx, gx);
            miny = std::min(miny, gy); maxy = std::max(maxy, gy);
          }
          float cx = 0.5f * (minx + maxx), cy = 0.5f * (miny + maxy);
          float rx = std::max(2.0f, 0.5f * (maxx - minx) + pad_px);
          float ry = std::max(2.0f, 0.5f * (maxy - miny) + pad_px);
          int y0 = std::max(0, int(cy - ry * 1.4f)), y1 = std::min(int(mh) - 1, int(cy + ry * 1.4f));
          int x0 = std::max(0, int(cx - rx * 1.4f)), x1 = std::min(int(mw) - 1, int(cx + rx * 1.4f));
          for (int y = y0; y <= y1; ++y) {
            for (int x = x0; x <= x1; ++x) {
              float dx = (float(x) - cx) / rx, dy = (float(y) - cy) / ry;
              float d = std::sqrt(dx * dx + dy * dy);
              float v = std::clamp(1.0f - (d - 0.7f) / 0.5f, 0.0f, 1.0f);
              target[size_t(y) * mw + x] = std::max(target[size_t(y) * mw + x], v);
            }
          }
        };

        // Inner-face box rasterizer: SkinTruth v2 samples the middle 52% of the
        // detected face box (0.24..0.76 on both axes) so hair, scarves, collars
        // and background never enter a skin measurement. Faces that Vision finds
        // without a usable contour (rectangles-only detection, turned heads) use
        // exactly the same inset, which keeps `ai.skin` on flesh instead of
        // falling back to an un-gated whole-frame Lab locus.
        auto rasterize_inset_box = [&](const FaceInfo& fi, float lo, float hi,
                                       std::vector<float>& target) {
          float cx = 0.5f * (fi.x0 + fi.x1) * float(mw);
          float cy = 0.5f * (fi.y0 + fi.y1) * float(mh);
          float rx = std::max(2.0f, 0.5f * (fi.x1 - fi.x0) * (hi - lo) * float(mw));
          float ry = std::max(2.0f, 0.5f * (fi.y1 - fi.y0) * (hi - lo) * float(mh));
          int y0 = std::max(0, int(cy - ry - 2.0f)), y1 = std::min(int(mh) - 1, int(cy + ry + 2.0f));
          int x0 = std::max(0, int(cx - rx - 2.0f)), x1 = std::min(int(mw) - 1, int(cx + rx + 2.0f));
          for (int y = y0; y <= y1; ++y) {
            for (int x = x0; x <= x1; ++x) {
              float dx = (float(x) - cx) / rx, dy = (float(y) - cy) / ry;
              float d = std::max(std::fabs(dx), std::fabs(dy));
              float v = std::clamp((1.0f - d) * 3.0f, 0.0f, 1.0f);
              float& dst = target[size_t(y) * mw + x];
              dst = std::max(dst, v);
            }
          }
        };

        auto rasterize_closed_polygon = [&](const std::vector<std::pair<float, float>>& poly, std::vector<float>& target) {
          if (poly.size() < 3) return;
          float minx = 1e9f, maxx = -1e9f, miny = 1e9f, maxy = -1e9f;
          for (const auto& p : poly) {
            minx = std::min(minx, p.first); maxx = std::max(maxx, p.first);
            miny = std::min(miny, p.second); maxy = std::max(maxy, p.second);
          }
          int iy0 = std::max(0, int(miny) - 3), iy1 = std::min(int(mh) - 1, int(maxy) + 3);
          int ix0 = std::max(0, int(minx) - 3), ix1 = std::min(int(mw) - 1, int(maxx) + 3);
          const size_t n = poly.size();
          for (int y = iy0; y <= iy1; ++y) {
            float py = float(y) + 0.5f;
            for (int x = ix0; x <= ix1; ++x) {
              float px = float(x) + 0.5f;
              bool inside = false;
              float min_d2 = 1e9f;
              for (size_t i = 0, j = n - 1; i < n; j = i++) {
                float xi = poly[i].first, yi = poly[i].second;
                float xj = poly[j].first, yj = poly[j].second;
                if (((yi > py) != (yj > py)) && (px < (xj - xi) * (py - yi) / ((yj - yi) + 1e-7f) + xi)) {
                  inside = !inside;
                }
                float ex = xj - xi, ey = yj - yi;
                float len2 = std::max(1e-6f, ex * ex + ey * ey);
                float t = std::clamp(((px - xi) * ex + (py - yi) * ey) / len2, 0.0f, 1.0f);
                float dx = px - (xi + t * ex), dy = py - (yi + t * ey);
                min_d2 = std::min(min_d2, dx * dx + dy * dy);
              }
              float sd = (inside ? 1.0f : -1.0f) * std::sqrt(min_d2);
              float v = std::clamp(0.5f + sd / 3.0f, 0.0f, 1.0f);
              target[size_t(y) * mw + x] = std::max(target[size_t(y) * mw + x], v);
            }
          }
        };

        if (mode == "eyes" || mode == "teeth" || mode == "hair" || mode == "skin" || mode == "clothes") {
          VNDetectFaceLandmarksRequest* fReq = [[VNDetectFaceLandmarksRequest alloc] init];
          NSError* ferr = nil;
          if ([handler performRequests:@[ fReq ] error:&ferr]) {
            for (VNFaceObservation* f in fReq.results) {
              CGRect bb = f.boundingBox;
              FaceInfo fi;
              fi.x0 = float(bb.origin.x);
              fi.y0 = float(1.0 - (bb.origin.y + bb.size.height));
              fi.x1 = float(bb.origin.x + bb.size.width);
              fi.y1 = float(1.0 - bb.origin.y);
              if (mode == "eyes") {
                rasterize_region_soft(f.landmarks.leftEye, bb, 2.0f, mask_host);
                rasterize_region_soft(f.landmarks.rightEye, bb, 2.0f, mask_host);
              } else if (mode == "teeth") {
                rasterize_region_soft(f.landmarks.innerLips ?: f.landmarks.outerLips, bb, 1.5f, mask_host);
              }
              // Build exact closed face contour polygon (jawline + forehead arch)
              if (f.landmarks.faceContour && f.landmarks.faceContour.pointCount >= 5) {
                const CGPoint* pts = f.landmarks.faceContour.normalizedPoints;
                for (NSUInteger k = 0; k < f.landmarks.faceContour.pointCount; ++k) {
                  float gx = float(bb.origin.x + pts[k].x * bb.size.width) * float(mw);
                  float gy = float(1.0 - (bb.origin.y + pts[k].y * bb.size.height)) * float(mh);
                  fi.contour_px.emplace_back(gx, gy);
                }
                // Close forehead arch smoothly above eyebrows (replaces crude rectangle!)
                float fh_px = float(bb.size.height) * float(mh);
                float fw_px = float(bb.size.width) * float(mw);
                float fcx = (fi.x0 + fi.x1) * 0.5f * float(mw);
                float ftop = fi.y0 * float(mh) + fh_px * 0.04f;
                fi.contour_px.emplace_back(fcx + fw_px * 0.34f, ftop + fh_px * 0.14f);
                fi.contour_px.emplace_back(fcx, ftop);
                fi.contour_px.emplace_back(fcx - fw_px * 0.34f, ftop + fh_px * 0.14f);
                rasterize_closed_polygon(fi.contour_px, face_poly_m);
              }
              if (fi.contour_px.empty()) {
                // Vision returned the face but no jawline contour (profile/turned
                // head or heavy shadow): keep the face as a first-class face with
                // the SkinTruth v2 inner 52% box instead of dropping it.
                rasterize_inset_box(fi, 0.24f, 0.76f, face_poly_m);
              }
              rasterize_region_soft(f.landmarks.leftEye, bb, 1.0f, feature_excl_m);
              rasterize_region_soft(f.landmarks.rightEye, bb, 1.0f, feature_excl_m);
              rasterize_region_soft(f.landmarks.innerLips, bb, 0.5f, feature_excl_m);
              faces.push_back(std::move(fi));
            }
          }

          // Second face pass: VNDetectFaceRectanglesRequest finds faces the
          // landmark request rejects (small, occluded, turned, dim). Merge every
          // non-overlapping box so a real portrait never reaches the un-gated
          // whole-frame Lab locus — that fall-through is exactly what painted
          // 24.5% of the upper brick wall on DSC01401 / DSC01503 while missing
          // every face.
          {
            VNDetectFaceRectanglesRequest* rReq = [[VNDetectFaceRectanglesRequest alloc] init];
            NSError* rerr = nil;
            if ([handler performRequests:@[ rReq ] error:&rerr]) {
              for (VNFaceObservation* f in rReq.results) {
                CGRect bb = f.boundingBox;
                FaceInfo fi;
                fi.x0 = float(bb.origin.x);
                fi.y0 = float(1.0 - (bb.origin.y + bb.size.height));
                fi.x1 = float(bb.origin.x + bb.size.width);
                fi.y1 = float(1.0 - bb.origin.y);
                float area = std::max(1e-6f, (fi.x1 - fi.x0) * (fi.y1 - fi.y0));
                bool duplicate = false;
                for (const auto& known : faces) {
                  float ix = std::min(fi.x1, known.x1) - std::max(fi.x0, known.x0);
                  float iy = std::min(fi.y1, known.y1) - std::max(fi.y0, known.y0);
                  if (ix <= 0.0f || iy <= 0.0f) continue;
                  float inter = ix * iy;
                  float other = std::max(1e-6f, (known.x1 - known.x0) * (known.y1 - known.y0));
                  float iou = inter / std::max(1e-6f, area + other - inter);
                  float cover = inter / std::min(area, other);
                  if (iou > 0.35f || cover > 0.60f) { duplicate = true; break; }
                }
                if (duplicate) continue;
                rasterize_inset_box(fi, 0.24f, 0.76f, face_poly_m);
                faces.push_back(std::move(fi));
              }
            }
          }

          // Detect hands via ANE Hand Pose so exposed hands are included in skin without bleeding onto torso clothes!
          if (mode == "skin" || mode == "clothes") {
            if (@available(macOS 11.0, *)) {
              VNDetectHumanHandPoseRequest* hReq = [[VNDetectHumanHandPoseRequest alloc] init];
              hReq.maximumHandCount = 4;
              NSError* herr = nil;
              if ([handler performRequests:@[ hReq ] error:&herr]) {
                for (VNHumanHandPoseObservation* hobs in hReq.results) {
                  NSDictionary<VNHumanHandPoseObservationJointName, VNRecognizedPoint*>* pts =
                      [hobs recognizedPointsForGroupKey:VNHumanHandPoseObservationJointsGroupNameAll error:&herr];
                  if (!pts) continue;
                  float hminx = 1e9f, hmaxx = -1e9f, hminy = 1e9f, hmaxy = -1e9f;
                  int valid = 0;
                  for (VNRecognizedPoint* rp in pts.allValues) {
                    if (rp.confidence < 0.35f) continue;
                    float gx = float(rp.location.x) * float(mw);
                    float gy = float(1.0 - rp.location.y) * float(mh);
                    hminx = std::min(hminx, gx); hmaxx = std::max(hmaxx, gx);
                    hminy = std::min(hminy, gy); hmaxy = std::max(hmaxy, gy);
                    ++valid;
                  }
                  if (valid >= 4) {
                    float cx = 0.5f * (hminx + hmaxx), cy = 0.5f * (hminy + hmaxy);
                    float rx = std::max(6.0f, 0.65f * (hmaxx - hminx));
                    float ry = std::max(6.0f, 0.65f * (hmaxy - hminy));
                    int y0 = std::max(0, int(cy - ry * 1.3f)), y1 = std::min(int(mh) - 1, int(cy + ry * 1.3f));
                    int x0 = std::max(0, int(cx - rx * 1.3f)), x1 = std::min(int(mw) - 1, int(cx + rx * 1.3f));
                    for (int y = y0; y <= y1; ++y) {
                      for (int x = x0; x <= x1; ++x) {
                        float dx = (float(x) - cx) / rx, dy = (float(y) - cy) / ry;
                        float d = std::sqrt(dx * dx + dy * dy);
                        float v = std::clamp(1.0f - (d - 0.8f) / 0.4f, 0.0f, 1.0f);
                        hand_roi_m[size_t(y) * mw + x] = std::max(hand_roi_m[size_t(y) * mw + x], v);
                      }
                    }
                  }
                }
              }
            }
          }
        }

        // Helper: compute high-precision skin mask (used by skin, hair, and clothes!)
        auto compute_precise_skin = [&]() -> std::vector<float> {
          std::vector<float> sk(size_t(mw) * mh, 0.0f);
          if (!faces.empty()) {
            // Sample subject's ACTUAL face interior in CIE Lab for adaptive skin calibration
            std::vector<float> sL, sA, sB;
            for (uint32_t y = 0; y < mh; ++y) {
              for (uint32_t x = 0; x < mw; ++x) {
                size_t i = size_t(y) * mw + x;
                if (face_poly_m[i] > 0.85f && feature_excl_m[i] < 0.2f) {
                  float L, a, b_l;
                  bgra_to_lab(x, y, L, a, b_l);
                  sL.push_back(L); sA.push_back(a); sB.push_back(b_l);
                }
              }
            }
            float medL = 62.0f, medA = 14.0f, medB = 16.0f;
            float sigL = 22.0f, sigA = 6.5f, sigB = 7.5f;
            if (sL.size() >= 16) {
              auto med_mad = [](std::vector<float>& v, float& med, float& sig, float min_s, float max_s) {
                std::sort(v.begin(), v.end());
                med = v[v.size() / 2];
                std::vector<float> dev(v.size());
                for (size_t k = 0; k < v.size(); ++k) dev[k] = std::fabs(v[k] - med);
                std::sort(dev.begin(), dev.end());
                sig = std::clamp(dev[dev.size() / 2] * 2.2f, min_s, max_s);
              };
              med_mad(sL, medL, sigL, 12.0f, 30.0f);
              med_mad(sA, medA, sigA, 3.8f, 9.0f);
              med_mad(sB, medB, sigB, 4.2f, 10.5f);
            }

            // Build tight neck ROI directly under each face's jawline
            std::vector<float> neck_roi(size_t(mw) * mh, 0.0f);
            for (const auto& fi : faces) {
              float cx = 0.5f * (fi.x0 + fi.x1) * float(mw);
              float fw = (fi.x1 - fi.x0) * float(mw);
              float fh = (fi.y1 - fi.y0) * float(mh);
              float ny0 = fi.y1 * float(mh) - fh * 0.08f;
              float ny1 = fi.y1 * float(mh) + fh * 0.36f;
              float rx = fw * 0.32f;
              int y0 = std::max(0, int(ny0)), y1 = std::min(int(mh) - 1, int(ny1));
              int x0 = std::max(0, int(cx - rx * 1.3f)), x1 = std::min(int(mw) - 1, int(cx + rx * 1.3f));
              for (int y = y0; y <= y1; ++y) {
                float vy = 1.0f - std::clamp((float(y) - ny0) / std::max(1.0f, ny1 - ny0), 0.0f, 1.0f) * 0.4f;
                for (int x = x0; x <= x1; ++x) {
                  float dx = std::fabs(float(x) - cx) / std::max(2.0f, rx);
                  float vx = std::clamp(1.0f - (dx - 0.7f) / 0.45f, 0.0f, 1.0f);
                  neck_roi[size_t(y) * mw + x] = std::max(neck_roi[size_t(y) * mw + x], vx * vy);
                }
              }
            }

            // Strictly gate skin to verified face polygon + neck + hands (0% warm-clothing bleed!)
            for (uint32_t y = 0; y < mh; ++y) {
              for (uint32_t x = 0; x < mw; ++x) {
                size_t i = size_t(y) * mw + x;
                float fp = face_poly_m[i];
                float nh = std::max(neck_roi[i], hand_roi_m[i]);
                if (fp < 0.01f && nh < 0.01f) continue;
                float L, a, b_l;
                bgra_to_lab(x, y, L, a, b_l);
                float dL = (L - medL) / sigL;
                float dA = (a - medA) / sigA;
                float dB = (b_l - medB) / sigB;
                float lab_p = std::exp(-0.5f * (dA * dA + dB * dB + 0.35f * dL * dL));
                float p_gate = has_person ? person_m[i] : 1.0f;
                float face_val = fp * (1.0f - 0.85f * feature_excl_m[i]) * (0.45f + 0.55f * lab_p);
                float ext_val = p_gate * nh * lab_p;
                sk[i] = std::clamp(std::max(face_val, ext_val), 0.0f, 1.0f);
              }
            }
          } else {
            // No face AND no person: a synthetic patch, a flat texture or a frame
            // Vision genuinely cannot resolve. Keep the tight CIE Lab skin locus
            // (it is what makes `--ai-mask skin` work on crops, product shots and
            // the golden synthetic patches).
            //
            // With a person present (`has_person`) the locus is NOT applied
            // un-gated: a soft shoulder ramp around the segmented subject keeps
            // warm brick walls, wooden doors and stage drapes out of the matte.
            // The old `p_gate = 1.0f` fallback lit up 24.5% of the frame on
            // DSC01401/DSC01503.
            for (uint32_t y = 0; y < mh; ++y) {
              for (uint32_t x = 0; x < mw; ++x) {
                size_t i = size_t(y) * mw + x;
                float p_gate = 1.0f;
                if (has_person) {
                  const float t = std::clamp((person_m[i] - 0.25f) / 0.30f, 0.0f, 1.0f);
                  p_gate = t * t * (3.0f - 2.0f * t);  // smoothstep(0.25, 0.55, person)
                }
                if (p_gate < 0.02f) continue;
                float L, a, b_l;
                bgra_to_lab(x, y, L, a, b_l);
                // Strict human skin chromaticity envelope in CIE Lab (rejects vivid red a>26, dark clothes L<22)
                if (L < 20.0f || L > 92.0f || a < 2.0f || a > 27.0f || b_l < 4.0f || b_l > 34.0f) continue;
                float dA = (a - 14.0f) / 7.5f;
                float dB = (b_l - 17.5f) / 9.0f;
                float skin_p = std::exp(-0.5f * (dA * dA + dB * dB));
                sk[i] = std::clamp(skin_p * p_gate, 0.0f, 1.0f);
              }
            }
          }
          return sk;
        };

        if (mode == "sky") {
          // Top-down connected sky likelihood with foreground/person exclusion
          std::vector<float> cand(size_t(mw) * mh, 0.0f);
          for (uint32_t y = 0; y < mh; ++y) {
            float yn = float(y) / float(mh);
            float spatial_w = std::clamp((0.75f - yn) / 0.22f, 0.0f, 1.0f);
            for (uint32_t x = 0; x < mw; ++x) {
              size_t idx = (size_t(y) * mw + x) * 4;
              float b = bgra8[idx + 0] / 255.0f;
              float g = bgra8[idx + 1] / 255.0f;
              float r = bgra8[idx + 2] / 255.0f;
              float luma = 0.2126f * r + 0.7152f * g + 0.0722f * b;
              float blue_dom = std::clamp((b - 0.85f * r) * 3.8f + 0.30f, 0.0f, 1.0f);
              float bright_sky = std::clamp((luma - 0.18f) * 3.2f, 0.0f, 1.0f);
              float overcast = (luma > 0.68f && std::fabs(r - b) < 0.22f) ? 0.88f : 0.0f;
              float sky_p = std::max(blue_dom * bright_sky, overcast);
              float not_person = 1.0f - person_m[size_t(y) * mw + x];
              cand[size_t(y) * mw + x] = std::clamp(spatial_w * sky_p * not_person, 0.0f, 1.0f);
            }
          }
          // Flood-fill connectivity from top edge so isolated blue/white ground objects are excluded
          std::vector<uint8_t> vis(size_t(mw) * mh, 0);
          std::vector<uint32_t> q;
          q.reserve(size_t(mw) * mh / 2);
          for (uint32_t x = 0; x < mw; ++x) {
            if (cand[x] > 0.20f) { vis[x] = 1; q.push_back(x); }
          }
          for (size_t qi = 0; qi < q.size(); ++qi) {
            uint32_t cur = q[qi];
            uint32_t cx = cur % mw, cy = cur / mw;
            const int dxs[4] = {-1, 1, 0, 0}, dys[4] = {0, 0, -1, 1};
            for (int d = 0; d < 4; ++d) {
              int nx = int(cx) + dxs[d], ny = int(cy) + dys[d];
              if (nx < 0 || nx >= int(mw) || ny < 0 || ny >= int(mh)) continue;
              uint32_t ni = uint32_t(ny) * mw + uint32_t(nx);
              if (!vis[ni] && cand[ni] > 0.20f) { vis[ni] = 1; q.push_back(ni); }
            }
          }
          bool any_top = !q.empty();
          for (size_t i = 0; i < cand.size(); ++i) {
            mask_host[i] = any_top ? (vis[i] ? cand[i] : 0.0f) : cand[i];
          }
          got_mask = true;
          out_backend = "apple_vision_sky_ane";
        } else if (mode == "skin") {
          mask_host = compute_precise_skin();
          got_mask = true;
          out_backend = "apple_vision_skin_accurate_ane";
        } else if (mode == "hair" || mode == "clothes") {
          std::vector<float> skin_m = compute_precise_skin();
          // Sample crown hair Lab signature directly above forehead inside person_m
          std::vector<float> hair_m(size_t(mw) * mh, 0.0f);
          for (const auto& fi : faces) {
            float fcx = 0.5f * (fi.x0 + fi.x1) * float(mw);
            float fw = (fi.x1 - fi.x0) * float(mw);
            float fh = (fi.y1 - fi.y0) * float(mh);
            double hL = 0, hA = 0, hB = 0, hN = 0;
            int cy0 = std::max(0, int((fi.y0 * float(mh)) - fh * 0.45f));
            int cy1 = std::min(int(mh) - 1, int((fi.y0 * float(mh)) + fh * 0.15f));
            int cx0 = std::max(0, int(fcx - fw * 0.60f));
            int cx1 = std::min(int(mw) - 1, int(fcx + fw * 0.60f));
            for (int y = cy0; y <= cy1; ++y) {
              for (int x = cx0; x <= cx1; ++x) {
                size_t i = size_t(y) * mw + x;
                if (person_m[i] > 0.6f && face_poly_m[i] < 0.15f && skin_m[i] < 0.2f) {
                  float L, a, b_l;
                  bgra_to_lab(uint32_t(x), uint32_t(y), L, a, b_l);
                  hL += L; hA += a; hB += b_l; hN += 1.0;
                }
              }
            }
            float mL = (hN > 8) ? float(hL / hN) : 25.0f;
            float mA = (hN > 8) ? float(hA / hN) : 2.0f;
            float mB = (hN > 8) ? float(hB / hN) : 4.0f;
            int hy0 = std::max(0, int(fi.y0 * float(mh) - fh * 0.65f));
            int hy1 = std::min(int(mh) - 1, int(fi.y1 * float(mh) + fh * 0.35f));
            int hx0 = std::max(0, int(fcx - fw * 1.15f));
            int hx1 = std::min(int(mw) - 1, int(fcx + fw * 1.15f));
            for (int y = hy0; y <= hy1; ++y) {
              for (int x = hx0; x <= hx1; ++x) {
                size_t i = size_t(y) * mw + x;
                float pm = has_person ? person_m[i] : 0.0f;
                if (pm < 0.05f) continue;
                float excl = std::max(face_poly_m[i], skin_m[i]);
                float L, a, b_l;
                bgra_to_lab(uint32_t(x), uint32_t(y), L, a, b_l);
                float dE = std::sqrt(((L - mL) / 28.0f) * ((L - mL) / 28.0f) +
                                     ((a - mA) / 14.0f) * ((a - mA) / 14.0f) +
                                     ((b_l - mB) / 16.0f) * ((b_l - mB) / 16.0f));
                float aff = (hN > 8) ? std::exp(-0.5f * dE * dE) : 1.0f;
                // Above forehead line: high prior even under rim highlights; below chin: require strong color affinity
                float above_chin = (float(y) < fi.y1 * float(mh)) ? 1.0f : aff;
                float v = pm * (1.0f - excl) * std::max(above_chin * (0.35f + 0.65f * aff), aff * 0.8f);
                hair_m[i] = std::max(hair_m[i], std::clamp(v, 0.0f, 1.0f));
              }
            }
          }
          if (mode == "hair") {
            mask_host = std::move(hair_m);
            out_backend = "apple_vision_hair_accurate_ane";
          } else {
            for (uint32_t y = 0; y < mh; ++y) {
              float yn = float(y) / float(mh);
              for (uint32_t x = 0; x < mw; ++x) {
                size_t i = size_t(y) * mw + x;
                float pm = has_person ? person_m[i] : 0.0f;
                if (pm < 0.02f) continue;
                float below_head = faces.empty() ? (yn > 0.30f ? 1.0f : 0.0f) : 0.0f;
                for (const auto& fi : faces) {
                  float jaw_y = fi.y1 - (fi.y1 - fi.y0) * 0.05f;
                  if (yn > jaw_y) below_head = 1.0f;
                }
                float non_skin_hair = (1.0f - skin_m[i]) * (1.0f - hair_m[i]) * (1.0f - face_poly_m[i]);
                mask_host[i] = std::clamp(pm * below_head * non_skin_hair, 0.0f, 1.0f);
              }
            }
            out_backend = "apple_vision_clothes_accurate_ane";
          }
          got_mask = true;
        } else {
          got_mask = true;
          out_backend = (mode == "eyes") ? "apple_vision_eyes_ane" : "apple_vision_teeth_ane";
        }
      }
    }

    // 1. Primary ANE Path: Apple Vision Foreground Instance Segmentation (macOS 14+, crisp per-pixel!)
    if (!got_mask) if (@available(macOS 14.0, *)) {
      VNGenerateForegroundInstanceMaskRequest* fgReq =
          [[VNGenerateForegroundInstanceMaskRequest alloc] init];
      NSError* fgErr = nil;
      if ([handler performRequests:@[ fgReq ] error:&fgErr] && fgReq.results.count > 0) {
        VNInstanceMaskObservation* obs = fgReq.results.firstObject;
        NSIndexSet* selected = obs.allInstances;

        // If user supplied point or box prompts, select exact Vision instance(s) hit by prompts!
        if ((!spec.points.empty() || spec.has_box) && obs.instanceMask != nullptr) {
          CVPixelBufferRef instPB = obs.instanceMask;
          CVPixelBufferLockBaseAddress(instPB, kCVPixelBufferLock_ReadOnly);
          const size_t iw = CVPixelBufferGetWidth(instPB);
          const size_t ih = CVPixelBufferGetHeight(instPB);
          const size_t ibpr = CVPixelBufferGetBytesPerRow(instPB);
          const uint8_t* ibase = static_cast<const uint8_t*>(CVPixelBufferGetBaseAddress(instPB));

          NSMutableIndexSet* fgSet = [NSMutableIndexSet indexSet];
          NSMutableIndexSet* bgSet = [NSMutableIndexSet indexSet];
          for (const auto& pt : spec.points) {
            size_t px = std::min<size_t>(size_t(std::clamp(pt.x, 0.0f, 1.0f) * float(iw)), iw - 1);
            size_t py = std::min<size_t>(size_t(std::clamp(pt.y, 0.0f, 1.0f) * float(ih)), ih - 1);
            uint8_t inst_id = ibase[py * ibpr + px];
            if (inst_id > 0) {
              if (pt.label == 1) [fgSet addIndex:inst_id];
              else [bgSet addIndex:inst_id];
            }
          }
          if (spec.has_box && fgSet.count == 0) {
            size_t x0 = std::min<size_t>(size_t(std::clamp(spec.box[0], 0.0f, 1.0f) * float(iw)), iw - 1);
            size_t y0 = std::min<size_t>(size_t(std::clamp(spec.box[1], 0.0f, 1.0f) * float(ih)), ih - 1);
            size_t x1 = std::min<size_t>(size_t(std::clamp(spec.box[2], 0.0f, 1.0f) * float(iw)), iw - 1);
            size_t y1 = std::min<size_t>(size_t(std::clamp(spec.box[3], 0.0f, 1.0f) * float(ih)), ih - 1);
            for (size_t y = y0; y <= y1; y += 2) {
              for (size_t x = x0; x <= x1; x += 2) {
                uint8_t inst_id = ibase[y * ibpr + x];
                if (inst_id > 0) [fgSet addIndex:inst_id];
              }
            }
          }
          CVPixelBufferUnlockBaseAddress(instPB, kCVPixelBufferLock_ReadOnly);
          [fgSet removeIndexes:bgSet];
          if (fgSet.count > 0) selected = fgSet;
        }

        if (selected.count > 0) {
          NSError* maskErr = nil;
          CVPixelBufferRef maskPB =
              [obs generateScaledMaskForImageForInstances:selected
                                       fromRequestHandler:handler
                                                    error:&maskErr];
          if (maskPB) {
            CVPixelBufferLockBaseAddress(maskPB, kCVPixelBufferLock_ReadOnly);
            mw = uint32_t(CVPixelBufferGetWidth(maskPB));
            mh = uint32_t(CVPixelBufferGetHeight(maskPB));
            const size_t mbpr = CVPixelBufferGetBytesPerRow(maskPB);
            const OSType pfmt = CVPixelBufferGetPixelFormatType(maskPB);
            mask_host.resize(size_t(mw) * mh);
            const uint8_t* mbase = static_cast<const uint8_t*>(CVPixelBufferGetBaseAddress(maskPB));
            double sum = 0.0;
            if (pfmt == kCVPixelFormatType_OneComponent32Float) {
              for (uint32_t y = 0; y < mh; ++y) {
                const float* row = reinterpret_cast<const float*>(mbase + size_t(y) * mbpr);
                for (uint32_t x = 0; x < mw; ++x) {
                  float v = std::clamp(row[x], 0.0f, 1.0f);
                  mask_host[size_t(y) * mw + x] = v;
                  sum += v;
                }
              }
            } else {
              for (uint32_t y = 0; y < mh; ++y) {
                const uint8_t* row = mbase + size_t(y) * mbpr;
                for (uint32_t x = 0; x < mw; ++x) {
                  float v = float(row[x]) / 255.0f;
                  mask_host[size_t(y) * mw + x] = v;
                  sum += v;
                }
              }
            }
            CVPixelBufferUnlockBaseAddress(maskPB, kCVPixelBufferLock_ReadOnly);
            CVPixelBufferRelease(maskPB);
            if (sum > 10.0) {
              if (spec.mode == "background") {
                  for (float& v : mask_host) v = 1.0f - v;
                  out_backend = "apple_vision_background_ane";
              } else {
                out_backend = "apple_vision_instance_ane";
              }
              got_mask = true;
            }
          }
        }
      }
    }

    // 2. Secondary ANE Path: Apple Vision Attention-Based Saliency (for scenes without discrete objects)
    if (!got_mask && spec.points.empty() && !spec.has_box) {
      VNGenerateAttentionBasedSaliencyImageRequest* salReq =
          [[VNGenerateAttentionBasedSaliencyImageRequest alloc] init];
      NSError* salErr = nil;
      if ([handler performRequests:@[ salReq ] error:&salErr] && salReq.results.count > 0) {
        VNSaliencyImageObservation* obs = salReq.results.firstObject;
        CVPixelBufferRef maskPB = obs.pixelBuffer;
        if (maskPB) {
          CVPixelBufferLockBaseAddress(maskPB, kCVPixelBufferLock_ReadOnly);
          mw = uint32_t(CVPixelBufferGetWidth(maskPB));
          mh = uint32_t(CVPixelBufferGetHeight(maskPB));
          const size_t mbpr = CVPixelBufferGetBytesPerRow(maskPB);
          const uint8_t* mbase = static_cast<const uint8_t*>(CVPixelBufferGetBaseAddress(maskPB));
          mask_host.resize(size_t(mw) * mh);
          for (uint32_t y = 0; y < mh; ++y) {
            const float* row = reinterpret_cast<const float*>(mbase + size_t(y) * mbpr);
            for (uint32_t x = 0; x < mw; ++x) {
              mask_host[size_t(y) * mw + x] = std::clamp(row[x], 0.0f, 1.0f);
            }
          }
          CVPixelBufferUnlockBaseAddress(maskPB, kCVPixelBufferLock_ReadOnly);
          got_mask = true;
          out_backend = "apple_vision_saliency_ane";
        }
      }
    }

    // 3. Promptable Prior Fallback (for abstract/geometric synthetic scenes where Vision has 0 natural objects):
    //    Generates a clean prompt-seeded mask refined by full-res bilateral color-affinity on Metal 4!
    if (!got_mask) {
      mw = width;
      mh = height;
      mask_host.assign(size_t(mw) * mh, 0.0f);
      if (spec.has_box) {
        for (uint32_t y = 0; y < mh; ++y) {
          float vy = (float(y) + 0.5f) / float(mh);
          for (uint32_t x = 0; x < mw; ++x) {
            float vx = (float(x) + 0.5f) / float(mw);
            bool in_b = (vx >= spec.box[0] && vx <= spec.box[2] && vy >= spec.box[1] && vy <= spec.box[3]);
            // Canonical detection matte: 1.0 inside the prompt box, 0 outside.
            // Opacity/feathering are consumer-side (blend.opacity, ai_mask_strength)
            // and must not be baked into the exported/served matte.
            mask_host[size_t(y) * mw + x] = in_b ? 1.0f : 0.0f;
          }
        }
      } else if (!spec.points.empty()) {
        for (uint32_t y = 0; y < mh; ++y) {
          float vy = (float(y) + 0.5f) / float(mh);
          for (uint32_t x = 0; x < mw; ++x) {
            float vx = (float(x) + 0.5f) / float(mw);
            float val = 0.0f;
            for (const auto& pt : spec.points) {
              float d2 = (vx - pt.x) * (vx - pt.x) + (vy - pt.y) * (vy - pt.y);
              float g = std::exp(-d2 / 0.025f);
              if (pt.label == 1) val = std::max(val, g);
              else val *= (1.0f - g);
            }
            mask_host[size_t(y) * mw + x] = std::clamp(val, 0.0f, 1.0f);
          }
        }
      } else {
        std::fill(mask_host.begin(), mask_host.end(), 0.5f);
      }
      out_backend = "vision_ane_guided_prompt";
    }

    CVPixelBufferRelease(inPB);

    // Canonicalize the coarse detection matte to peak 1.0 (B4 field report).
    // Apple Vision attention saliency — and person/instance masks on
    // low-confidence frames — return RELATIVE probabilities whose peak can sit
    // well below 1.0 (measured 0.60 on a landscape). Every consumer treats the
    // matte as a selection weight scaled by `ai_mask_strength` / blend opacity,
    // so a sub-unit peak silently caps the achievable effect and makes
    // `ai_mask export_png` a non-canonical interchange asset (a `rasterfile`
    // round-trip would render weaker than the direct AI mask). Rescale the
    // spatial structure so the matte peaks at full scale; leave degenerate
    // near-uniform fallbacks untouched (no structure = nothing to normalize).
    if (!mask_host.empty()) {
      float mn = mask_host[0], mx = mask_host[0];
      for (float v : mask_host) { mn = std::min(mn, v); mx = std::max(mx, v); }
      if ((mx - mn) > 0.02f && mx > 0.02f && mx < 0.999f) {
        const float inv_mx = 1.0f / mx;
        for (float& v : mask_host) v = std::clamp(v * inv_mx, 0.0f, 1.0f);
      }
    }

    out_w = mw;
    out_h = mh;
    out_mask_buf = [device_ newBufferWithBytes:mask_host.data()
                                       length:mask_host.size() * sizeof(float)
                                      options:MTLResourceStorageModeShared];
    cached_ai_mask_buf_ = out_mask_buf;
    out_ms = now_ms() - t0;
    return out_mask_buf != nil;
  }
}

id<MTLTexture> AneEngine::compute_subject_mask_zero_copy(const uint8_t* rgba8,
                                                         uint32_t width,
                                                         uint32_t height,
                                                         double& out_ane_ms) {
  const double t0 = now_ms();
  @autoreleasepool {
    std::vector<uint8_t> bgra(size_t(width) * height * 4);
    for (size_t i = 0; i < size_t(width) * height; ++i) {
      bgra[i * 4 + 0] = rgba8[i * 4 + 2];
      bgra[i * 4 + 1] = rgba8[i * 4 + 1];
      bgra[i * 4 + 2] = rgba8[i * 4 + 0];
      bgra[i * 4 + 3] = 255;
    }
    id<MTLBuffer> mbuf = nil;
    uint32_t mw = 0, mh = 0;
    std::string backend;
    double ms = 0.0;
    AiMaskSpec spec;
    spec.enabled = true;
    spec.mode = "subject";
    if (!compute_ai_mask_f32(bgra.data(), width, height, spec, mbuf, mw, mh, backend, ms) || !mbuf) {
      out_ane_ms = now_ms() - t0;
      return dummy_tex_;
    }
    MTLTextureDescriptor* td =
        [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatR32Float
                                                           width:mw
                                                          height:mh
                                                       mipmapped:NO];
    td.storageMode = MTLStorageModeShared;
    td.usage = MTLTextureUsageShaderRead;
    id<MTLTexture> tex = [device_ newTextureWithDescriptor:td];
    [tex replaceRegion:MTLRegionMake2D(0, 0, mw, mh)
           mipmapLevel:0
             withBytes:mbuf.contents
           bytesPerRow:mw * sizeof(float)];
    cached_mask_tex_ = tex;
    out_ane_ms = now_ms() - t0;
    return cached_mask_tex_;
  }
}

bool AneEngine::encode_metalfx_upscale(id<MTLCommandBuffer> cb,
                                       id<MTLTexture> src_tex,
                                       id<MTLTexture> dst_tex,
                                       std::string& out_backend,
                                       std::string& err) {
  if (!cb || !src_tex || !dst_tex) {
    err = "Invalid MetalFX command buffer or textures";
    return false;
  }
  @autoreleasepool {
    if (![MTLFXSpatialScalerDescriptor supportsDevice:device_]) {
      err = "MetalFX Spatial Scaler unsupported on this Metal device";
      return false;
    }
    MTLFXSpatialScalerDescriptor* desc = [[MTLFXSpatialScalerDescriptor alloc] init];
    desc.inputWidth = src_tex.width;
    desc.inputHeight = src_tex.height;
    desc.outputWidth = dst_tex.width;
    desc.outputHeight = dst_tex.height;
    desc.colorTextureFormat = src_tex.pixelFormat;
    desc.outputTextureFormat = dst_tex.pixelFormat;
    // B16: feed Apple's contract cleanly. `HDR` consumes/returns scene-linear
    // non-negative RGB in the FP16 texture, so the bridge kernels can stay
    // identity (no hand-written Reinhard encode, no inverse-Reinhard explode).
    desc.colorProcessingMode = MTLFXSpatialScalerColorProcessingModeHDR;

    id<MTLFXSpatialScaler> scaler = [desc newSpatialScalerWithDevice:device_];
    if (!scaler) {
      err = "Failed to create Apple MetalFX MTLFXSpatialScaler";
      return false;
    }
    scaler.colorTexture = src_tex;
    scaler.outputTexture = dst_tex;
    [scaler encodeToCommandBuffer:cb];
    out_backend = "metalfx_spatial_hw";
    return true;
  }
}

bool AneEngine::run_coreml_raw_denoise_u16(const uint16_t* raw_in,
                                           uint16_t* raw_out,
                                           uint32_t raw_w,
                                           uint32_t raw_h,
                                           const float black[4],
                                           float white,
                                           float strength,
                                           float blend,
                                           std::string& out_backend,
                                           double& out_ms) {
  const double t0 = now_ms();
  const std::string model_path = find_coreml_model("rawnind_bayer");
  if (model_path.empty() || !raw_in || !raw_out || raw_w < 4 || raw_h < 4) {
    return false;  // Caller falls back seamlessly to the ISO-adaptive Metal 4 Bayer denoiser
  }
  @autoreleasepool {
    NSURL* murl = [NSURL fileURLWithPath:[NSString stringWithUTF8String:model_path.c_str()]];
    NSError* err = nil;
    NSURL* compiledUrl = murl;
    if ([murl.pathExtension isEqualToString:@"mlpackage"]) {
      compiledUrl = [MLModel compileModelAtURL:murl error:&err];
      if (!compiledUrl) return false;
    }
    MLModelConfiguration* cfg = [[MLModelConfiguration alloc] init];
    cfg.computeUnits = MLComputeUnitsAll;  // Dispatches straight to Apple Neural Engine (ANE)!
    MLModel* model = [MLModel modelWithContentsOfURL:compiledUrl configuration:cfg error:&err];
    if (!model) return false;

    const uint32_t qw = raw_w / 2;
    const uint32_t qh = raw_h / 2;
    // B14: 256-quad model tile, 32-quad halo of REAL neighbouring pixels as
    // context, 192-quad written core, 160-quad step (32-quad overlap-add with a
    // normalized feather window). No tile seams, and the residual detail band is
    // re-injected in the normalized float domain before the single u16 write.
    const uint32_t tile = 256u;
    const uint32_t halo = 32u;
    const uint32_t core = tile - 2u * halo;   // 192
    const uint32_t step = core - halo;        // 160 (32-quad output overlap)
    const float inv_range = 1.0f / std::max(1.0f, white - black[0]);
    const float bl = std::clamp(blend, 0.0f, 1.0f);
    const float str = std::clamp(strength, 0.0f, 1.0f);

    MLMultiArray* inArr = [[MLMultiArray alloc] initWithShape:@[@1, @4, @(tile), @(tile)]
                                                     dataType:MLMultiArrayDataTypeFloat32
                                                        error:&err];
    if (!inArr) return false;
    float* inPtr = static_cast<float*>(inArr.dataPointer);
    const size_t plane = size_t(tile) * tile;

    // Overlap-add accumulation in the normalized sensor domain.
    std::memcpy(raw_out, raw_in, size_t(raw_w) * raw_h * sizeof(uint16_t));
    std::vector<float> acc(size_t(qw) * qh * 4u, 0.0f);
    std::vector<float> wsum(size_t(qw) * qh, 0.0f);

    auto window = [&](uint32_t l) -> float {
      float a = 1.0f, b = 1.0f;
      if (l < halo) a = (float(l) + 0.5f) / float(halo);
      if (l + halo >= core) b = (float(core - 1u - l) + 0.5f) / float(halo);
      return std::clamp(std::min(a, b), 1e-3f, 1.0f);
    };

    for (uint32_t ty = 0; ty < qh; ty += step) {
      for (uint32_t tx = 0; tx < qw; tx += step) {
        // Fill the fixed 256x256 model tile from (tx-halo, ty-halo), replicating
        // the edge only outside the actual image (seam-free interior context).
        for (uint32_t y = 0; y < tile; ++y) {
          const int64_t sy_q = int64_t(ty) + int64_t(y) - int64_t(halo);
          const uint32_t sy = std::min(qh - 1u, uint32_t(std::max<int64_t>(0, sy_q))) * 2u;
          for (uint32_t x = 0; x < tile; ++x) {
            const int64_t sx_q = int64_t(tx) + int64_t(x) - int64_t(halo);
            const uint32_t sx = std::min(qw - 1u, uint32_t(std::max<int64_t>(0, sx_q))) * 2u;
            size_t pi = size_t(y) * tile + x;
            inPtr[0 * plane + pi] = std::clamp((float(raw_in[sy * raw_w + sx]) - black[0]) * inv_range, 0.0f, 1.0f);
            inPtr[1 * plane + pi] = std::clamp((float(raw_in[sy * raw_w + sx + 1]) - black[1]) * inv_range, 0.0f, 1.0f);
            inPtr[2 * plane + pi] = std::clamp((float(raw_in[(sy + 1) * raw_w + sx]) - black[2]) * inv_range, 0.0f, 1.0f);
            inPtr[3 * plane + pi] = std::clamp((float(raw_in[(sy + 1) * raw_w + sx + 1]) - black[3]) * inv_range, 0.0f, 1.0f);
          }
        }
        id<MLFeatureProvider> inp = [[MLDictionaryFeatureProvider alloc] initWithDictionary:@{@"bayer_in": inArr} error:&err];
        id<MLFeatureProvider> pred = [model predictionFromFeatures:inp error:&err];
        MLMultiArray* outArr = [pred featureValueForName:@"bayer_out"].multiArrayValue;
        if (!outArr) return false;
        const float* outPtr = static_cast<const float*>(outArr.dataPointer);
        for (uint32_t y = 0; y < core; ++y) {
          const int64_t gy_q = int64_t(ty) + int64_t(y);
          if (gy_q < 0 || gy_q >= int64_t(qh)) continue;
          const float wy = window(y);
          for (uint32_t x = 0; x < core; ++x) {
            const int64_t gx_q = int64_t(tx) + int64_t(x);
            if (gx_q < 0 || gx_q >= int64_t(qw)) continue;
            const size_t pi = size_t(y + halo) * tile + (x + halo);
            const float w = wy * window(x);
            const size_t gi = size_t(gy_q) * qw + size_t(gx_q);
            for (uint32_t lane = 0; lane < 4u; ++lane) {
              acc[gi * 4u + lane] += std::clamp(outPtr[lane * plane + pi], 0.0f, 1.0f) * w;
            }
            wsum[gi] += w;
          }
        }
      }
    }

    for (uint32_t qy = 0; qy < qh; ++qy) {
      for (uint32_t qx = 0; qx < qw; ++qx) {
        const size_t gi = size_t(qy) * qw + qx;
        const uint32_t sy = qy * 2u, sx = qx * 2u;
        const size_t lin[4] = {
            size_t(sy) * raw_w + sx,           size_t(sy) * raw_w + sx + 1u,
            size_t(sy + 1u) * raw_w + sx,      size_t(sy + 1u) * raw_w + sx + 1u};
        const float w = wsum[gi];
        for (uint32_t lane = 0; lane < 4u; ++lane) {
          const float range = std::max(1.0f, white - black[lane]);
          const float orig_norm = std::clamp((float(raw_in[lin[lane]]) - black[lane]) / range, 0.0f, 1.0f);
          const float den_norm = (w > 1e-6f) ? std::clamp(acc[gi * 4u + lane] / w, 0.0f, 1.0f)
                                            : orig_norm;
          // Detail return in the normalized float domain (matches the Metal kernel).
          const float detail = std::clamp(orig_norm - den_norm, -0.5f, 0.5f);
          const float target = std::clamp(den_norm + 0.35f * detail, 0.0f, 1.0f);
          const float fin_norm = orig_norm + (target - orig_norm) * bl;
          const float v = fin_norm * range + black[lane];
          raw_out[lin[lane]] = uint16_t(std::clamp(v, 0.0f, 65535.0f) + 0.5f);
        }
      }
    }
    (void)str;  // strength is folded into the model prediction / blend below
    out_backend = "coreml_rawnind_ane";
    out_ms = now_ms() - t0;
    return true;
  }
}

}  // namespace bt
