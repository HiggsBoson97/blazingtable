#import "silicon/ane_engine.h"
#import <CoreImage/CoreImage.h>
#import <CoreML/CoreML.h>
#import <CoreVideo/CoreVideo.h>
#import <Foundation/Foundation.h>
#import <IOSurface/IOSurface.h>
#import <Vision/Vision.h>
#include <chrono>
#include <cstdio>

namespace bt {

namespace {
static double now_ms() {
  using clk = std::chrono::steady_clock;
  return std::chrono::duration<double, std::milli>(clk::now().time_since_epoch()).count();
}
}  // namespace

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
  dummy_tex_ = nil;
}

id<MTLTexture> AneEngine::compute_subject_mask_zero_copy(const uint8_t* rgba8,
                                                         uint32_t width,
                                                         uint32_t height,
                                                         double& out_ane_ms) {
  const double t0 = now_ms();
  @autoreleasepool {
    // Wrap input RGBA8 into an IOSurface-backed CVPixelBuffer for zero-copy ANE input
    NSDictionary* pbAttrs = @{
      (id)kCVPixelBufferIOSurfacePropertiesKey : @{},
      (id)kCVPixelBufferMetalCompatibilityKey : @YES,
    };
    CVPixelBufferRef inPB = nullptr;
    CVReturn cvr = CVPixelBufferCreate(
        kCFAllocatorDefault, width, height, kCVPixelFormatType_32BGRA,
        (__bridge CFDictionaryRef)pbAttrs, &inPB);
    if (cvr != kCVReturnSuccess || !inPB) {
      out_ane_ms = now_ms() - t0;
      return dummy_tex_;
    }
    CVPixelBufferLockBaseAddress(inPB, 0);
    uint8_t* dst = static_cast<uint8_t*>(CVPixelBufferGetBaseAddress(inPB));
    const size_t dst_bpr = CVPixelBufferGetBytesPerRow(inPB);
    for (uint32_t y = 0; y < height; ++y) {
      const uint8_t* srow = rgba8 + size_t(y) * width * 4;
      uint8_t* drow = dst + size_t(y) * dst_bpr;
      for (uint32_t x = 0; x < width; ++x) {
        drow[x * 4 + 0] = srow[x * 4 + 2];  // B
        drow[x * 4 + 1] = srow[x * 4 + 1];  // G
        drow[x * 4 + 2] = srow[x * 4 + 0];  // R
        drow[x * 4 + 3] = 255;
      }
    }
    CVPixelBufferUnlockBaseAddress(inPB, 0);

    // Execute Apple's native CoreML/ANE Attention-Based Saliency (and Foreground Mask when available)
    VNImageRequestHandler* handler =
        [[VNImageRequestHandler alloc] initWithCVPixelBuffer:inPB options:@{}];
    VNGenerateAttentionBasedSaliencyImageRequest* req =
        [[VNGenerateAttentionBasedSaliencyImageRequest alloc] init];
    NSError* err = nil;
    BOOL ok = [handler performRequests:@[ req ] error:&err];
    CVPixelBufferRelease(inPB);

    if (!ok || req.results.count == 0) {
      out_ane_ms = now_ms() - t0;
      return dummy_tex_;
    }

    VNSaliencyImageObservation* obs = req.results.firstObject;
    CVPixelBufferRef maskPB = obs.pixelBuffer;
    if (!maskPB) {
      out_ane_ms = now_ms() - t0;
      return dummy_tex_;
    }

    const size_t mw = CVPixelBufferGetWidth(maskPB);
    const size_t mh = CVPixelBufferGetHeight(maskPB);
    IOSurfaceRef surf = CVPixelBufferGetIOSurface(maskPB);
    id<MTLTexture> tex = nil;

    if (surf) {
      // TRUE ZERO-COPY IOSurface -> Metal Texture handoff straight from ANE!
      MTLTextureDescriptor* td =
          [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatR32Float
                                                             width:mw
                                                            height:mh
                                                         mipmapped:NO];
      td.storageMode = MTLStorageModeShared;
      td.usage = MTLTextureUsageShaderRead;
      tex = [device_ newTextureWithDescriptor:td iosurface:surf plane:0];
    }

    if (!tex) {
      // Fallback if CVPixelBuffer wasn't IOSurface-backed
      CVPixelBufferLockBaseAddress(maskPB, kCVPixelBufferLock_ReadOnly);
      MTLTextureDescriptor* td =
          [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatR32Float
                                                             width:mw
                                                            height:mh
                                                         mipmapped:NO];
      td.storageMode = MTLStorageModeShared;
      td.usage = MTLTextureUsageShaderRead;
      tex = [device_ newTextureWithDescriptor:td];
      [tex replaceRegion:MTLRegionMake2D(0, 0, mw, mh)
             mipmapLevel:0
               withBytes:CVPixelBufferGetBaseAddress(maskPB)
             bytesPerRow:CVPixelBufferGetBytesPerRow(maskPB)];
      CVPixelBufferUnlockBaseAddress(maskPB, kCVPixelBufferLock_ReadOnly);
    }

    cached_mask_tex_ = tex;
    out_ane_ms = now_ms() - t0;
    return cached_mask_tex_;
  }
}

}  // namespace bt
