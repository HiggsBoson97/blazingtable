// Apple M4 Hardware Roofline & Shader-Graph Fusion Proof (Native Metal).
// Measures real unified memory bandwidth, FP32/FP16 ALU TFLOPS, dispatch overhead,
// and 15 unfused RGBA32F passes (one dispatch per op) vs 1 fused Metal pass.

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>

static NSString* const kRooflineMSL = @R"MSL(
#include <metal_stdlib>
using namespace metal;

kernel void bw_copy(device const float4* inBuf [[buffer(0)]],
                    device float4* outBuf [[buffer(1)]],
                    constant uint& n [[buffer(2)]],
                    uint gid [[thread_position_in_grid]]) {
  if (gid < n) outBuf[gid] = inBuf[gid];
}

// Simulates one unfused point-wise op pass (exposure/WB/matrix/tone-curve/blend step)
kernel void unfused_op(device const float4* inBuf [[buffer(0)]],
                       device float4* outBuf [[buffer(1)]],
                       constant uint& n [[buffer(2)]],
                       constant float4& p [[buffer(3)]],
                       uint gid [[thread_position_in_grid]]) {
  if (gid >= n) return;
  float4 v = inBuf[gid];
  v.rgb = max(v.rgb * p.x + p.y, float3(0.0f));
  v.rgb = v.rgb / (v.rgb + p.z);
  outBuf[gid] = v;
}

// All 15 point-wise IOP passes fused into ONE register-resident Metal kernel
kernel void fused_15_ops(device const float4* inBuf [[buffer(0)]],
                         device float4* outBuf [[buffer(1)]],
                         constant uint& n [[buffer(2)]],
                         constant float4* params [[buffer(3)]],
                         uint gid [[thread_position_in_grid]]) {
  if (gid >= n) return;
  float4 v = inBuf[gid];
  for (uint i = 0; i < 15; ++i) {
    float4 p = params[i];
    v.rgb = max(v.rgb * p.x + p.y, float3(0.0f));
    v.rgb = v.rgb / (v.rgb + p.z);
  }
  outBuf[gid] = v;
}

kernel void fp32_fma(device const float4* inBuf [[buffer(0)]],
                     device float4* outBuf [[buffer(1)]],
                     uint gid [[thread_position_in_grid]]) {
  float4 a = inBuf[gid];
  float4 b = float4(0.9997f, 1.0003f, 0.9996f, 1.0004f);
  float4 c = float4(0.0001f);
  for (uint i = 0; i < 512; ++i) {
    a = fma(a, b, c);
    b = fma(b, a, c);
    a = fma(a, b, c);
    b = fma(b, a, c);
  }
  outBuf[gid] = a + b;
}

kernel void fp16_fma(device const half4* inBuf [[buffer(0)]],
                     device half4* outBuf [[buffer(1)]],
                     uint gid [[thread_position_in_grid]]) {
  half4 a = inBuf[gid];
  half4 b = half4(0.999h, 1.001h, 0.998h, 1.002h);
  half4 c = half4(0.0005h);
  for (uint i = 0; i < 512; ++i) {
    a = fma(a, b, c);
    b = fma(b, a, c);
    a = fma(a, b, c);
    b = fma(b, a, c);
  }
  outBuf[gid] = a + b;
}
)MSL";

static double now_ms() {
  using clk = std::chrono::steady_clock;
  return std::chrono::duration<double, std::milli>(clk::now().time_since_epoch()).count();
}

static id<MTLComputePipelineState> make_pso(id<MTLDevice> dev, id<MTLLibrary> lib, NSString* name) {
  NSError* err = nil;
  id<MTLFunction> fn = [lib newFunctionWithName:name];
  id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&err];
  if (!pso) {
    std::fprintf(stderr, "PSO error (%s): %s\n", name.UTF8String, err.localizedDescription.UTF8String);
    std::exit(1);
  }
  return pso;
}

int main() {
  @autoreleasepool {
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    if (!dev) {
      std::fprintf(stderr, "No Metal device\n");
      return 1;
    }
    id<MTLCommandQueue> q = [dev newCommandQueue];
    NSError* err = nil;
    id<MTLLibrary> lib = [dev newLibraryWithSource:kRooflineMSL options:nil error:&err];
    if (!lib) {
      std::fprintf(stderr, "MSL compile error: %s\n", err.localizedDescription.UTF8String);
      return 1;
    }

    auto pso_copy = make_pso(dev, lib, @"bw_copy");
    auto pso_unfused = make_pso(dev, lib, @"unfused_op");
    auto pso_fused = make_pso(dev, lib, @"fused_15_ops");
    auto pso_fp32 = make_pso(dev, lib, @"fp32_fma");
    auto pso_fp16 = make_pso(dev, lib, @"fp16_fma");

    // 24 MP (6000x4000) RGBA32F = 384 MB per buffer
    const uint32_t n24 = 6000u * 4000u;
    const size_t bytes24 = size_t(n24) * 16;
    id<MTLBuffer> bufA = [dev newBufferWithLength:bytes24 options:MTLResourceStorageModeShared];
    id<MTLBuffer> bufB = [dev newBufferWithLength:bytes24 options:MTLResourceStorageModeShared];
    float* pA = static_cast<float*>(bufA.contents);
    for (uint32_t i = 0; i < n24 * 4; i += 4) {
      pA[i] = 0.25f; pA[i+1] = 0.5f; pA[i+2] = 0.75f; pA[i+3] = 1.0f;
    }

    float params[15][4];
    for (int i = 0; i < 15; ++i) {
      params[i][0] = 1.05f + 0.01f * i;
      params[i][1] = 0.002f;
      params[i][2] = 1.0f;
      params[i][3] = 0.0f;
    }
    id<MTLBuffer> paramBuf = [dev newBufferWithBytes:params length:sizeof(params) options:MTLResourceStorageModeShared];

    auto run_bw = [&](uint32_t count, int reps) -> double {
      double best = 1e9;
      for (int r = 0; r < reps; ++r) {
        double t0 = now_ms();
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:pso_copy];
        [enc setBuffer:bufA offset:0 atIndex:0];
        [enc setBuffer:bufB offset:0 atIndex:1];
        [enc setBytes:&count length:sizeof(count) atIndex:2];
        [enc dispatchThreads:MTLSizeMake(count, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        best = std::min(best, now_ms() - t0);
      }
      return best;
    };

    auto run_15_unfused = [&](uint32_t count, int reps) -> double {
      double best = 1e9;
      for (int r = 0; r < reps; ++r) {
        double t0 = now_ms();
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:pso_unfused];
        for (int i = 0; i < 15; ++i) {
          [enc setBuffer:(i % 2 == 0 ? bufA : bufB) offset:0 atIndex:0];
          [enc setBuffer:(i % 2 == 0 ? bufB : bufA) offset:0 atIndex:1];
          [enc setBytes:&count length:sizeof(count) atIndex:2];
          [enc setBytes:params[i] length:16 atIndex:3];
          [enc dispatchThreads:MTLSizeMake(count, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        best = std::min(best, now_ms() - t0);
      }
      return best;
    };

    auto run_15_fused = [&](uint32_t count, int reps) -> double {
      double best = 1e9;
      for (int r = 0; r < reps; ++r) {
        double t0 = now_ms();
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:pso_fused];
        [enc setBuffer:bufA offset:0 atIndex:0];
        [enc setBuffer:bufB offset:0 atIndex:1];
        [enc setBytes:&count length:sizeof(count) atIndex:2];
        [enc setBuffer:paramBuf offset:0 atIndex:3];
        [enc dispatchThreads:MTLSizeMake(count, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        best = std::min(best, now_ms() - t0);
      }
      return best;
    };

    // Warmup + measure
    run_bw(n24, 2);
    const double bw_ms = run_bw(n24, 8);
    const double bw_gbs = (2.0 * double(bytes24)) / (bw_ms * 1e-3) / 1e9;

    const uint32_t n4k = 3840u * 2160u;
    const double unfused_24_ms = run_15_unfused(n24, 5);
    const double fused_24_ms = run_15_fused(n24, 8);
    const double unfused_4k_ms = run_15_unfused(n4k, 8);
    const double fused_4k_ms = run_15_fused(n4k, 10);

    // FP32 & FP16 TFLOPS
    const uint32_t nAlu = 1u << 20;
    id<MTLBuffer> aluBuf = [dev newBufferWithLength:size_t(nAlu) * 16 options:MTLResourceStorageModePrivate];
    auto bench_alu = [&](id<MTLComputePipelineState> pso) -> double {
      double best = 1e9;
      for (int r = 0; r < 6; ++r) {
        double t0 = now_ms();
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:pso];
        [enc setBuffer:bufA offset:0 atIndex:0];
        [enc setBuffer:aluBuf offset:0 atIndex:1];
        [enc dispatchThreads:MTLSizeMake(nAlu, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        best = std::min(best, now_ms() - t0);
      }
      // 512 iters * 4 fma * 4 lanes * 2 flops = 16384 flops/thread
      double flops = double(nAlu) * 16384.0;
      return flops / (best * 1e-3) / 1e12;
    };
    const double fp32_tflops = bench_alu(pso_fp32);
    const double fp16_tflops = bench_alu(pso_fp16);

    // Command buffer submit+wait overhead
    double cb_sum = 0.0;
    for (int r = 0; r < 50; ++r) {
      double t0 = now_ms();
      id<MTLCommandBuffer> cb = [q commandBuffer];
      [cb commit];
      [cb waitUntilCompleted];
      if (r >= 5) cb_sum += (now_ms() - t0) * 1000.0;
    }
    const double cb_us = cb_sum / 45.0;

    // CPU memcpy round-trip cost (what OpenCL non-zero-copy pays on 24 MP RGBA32F)
    double t_cp0 = now_ms();
    std::memcpy(bufB.contents, bufA.contents, bytes24);
    const double cpu_copy_24_ms = now_ms() - t_cp0;

    std::printf(
        "{\"device\":\"%s\",\"unified_memory\":%s,\"recommended_vram_mb\":%.0f,"
        "\"bw_24mp_ms\":%.3f,\"unified_bw_gbs\":%.2f,"
        "\"unfused_15_24mp_ms\":%.3f,\"fused_15_24mp_ms\":%.3f,\"fusion_speedup_24mp\":%.2f,"
        "\"unfused_15_4k_ms\":%.3f,\"fused_15_4k_ms\":%.3f,\"fusion_speedup_4k\":%.2f,"
        "\"fp32_tflops\":%.2f,\"fp16_tflops\":%.2f,"
        "\"cmdbuf_overhead_us\":%.1f,\"cpu_memcpy_24mp_ms\":%.2f}\n",
        dev.name.UTF8String, dev.hasUnifiedMemory ? "true" : "false",
        double(dev.recommendedMaxWorkingSetSize) / (1024.0 * 1024.0),
        bw_ms, bw_gbs,
        unfused_24_ms, fused_24_ms, unfused_24_ms / fused_24_ms,
        unfused_4k_ms, fused_4k_ms, unfused_4k_ms / fused_4k_ms,
        fp32_tflops, fp16_tflops,
        cb_us, cpu_copy_24_ms);
  }
  return 0;
}
