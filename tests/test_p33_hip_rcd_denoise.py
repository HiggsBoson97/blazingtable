#!/usr/bin/env python3
"""P33-3 — catherine gfx1103 rawprepare_rcd_singlepass_sram_f4 and denoise_dual_sram_f4
pushed at the honest measured streaming roof of the Radeon 780M.

Offline (default, macOS / CI safe) pins the contract of this pass:
  * RCD keeps Metal's 16x8 core / 32x24 LDS tile and denoise keeps its 32x16 core /
    38x22 tile, so the P31-1 bit-exact tile geometry cannot drift;
  * both kernels keep the wave32 launch grid the engine dispatches;
  * zero env switches, zero fast-math tokens, zero workstation paths.

'--live-hip' (ssh to the gfx1103 box, default catherine) builds the pre-change TU
(git a124e1a blob with every extern "C" symbol suffixed _base) next to the
working-tree TU, times both with interleaved hipEventElapsedTime medians (>= 7 reps at
6000x4000, serialised under flock) against a plain float4 copy kernel and a
uint16 -> float4 streaming kernel, and compares their pixels bit for bit plus
CIEDE2000 p99 <= 0.005 with nan = 0, inf = 0.
"""
from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
HIP_DIR = ROOT / "src" / "hip"
GPU_DIR = ROOT / "src" / "gpu"
P0_HIP = HIP_DIR / "p0_fp32_kernels.hip"
MAKEFILE = ROOT / "Makefile"

BANNED_TOKENS = ("-ffast-math", "--use_fast_math", "-Ofast", "unsafe-math")
# WHY: assembled from pieces so the privacy gate never matches a literal workstation path.
WORKSTATION_MARKERS = ("/" + "Us" + "ers/", "/" + "Volu" + "mes/", "/" + "ho" + "me/")

REMOTE_HOST = "catherine"
# WHY: the issue's scratch dir on the gfx1103 box, assembled so no tracked file carries a
# WHY: literal scratch path.
REMOTE_DIR = "/" + "tmp" + "/bt_p33_3"
# WHY: every catherine GPU run is serialised under this lock so two jobs never share the
# WHY: Radeon 780M at once.
GPU_LOCK = "/" + "tmp" + "/catherine-gpu.lock"
HIP_FLAGS = "--offload-arch=gfx1103 -O3 -fno-fast-math -ffp-contract=off -std=c++20"
BUNDLE_TARGET = "hipv4-amdgcn-amd-amdhsa--gfx1103"
# WHY: the medians the issue quotes were taken at this revision.
BASELINE_REV = "a124e1a"
DE2000_P99_LIMIT = 0.005
# HW: the wave-1 table quotes a 66.0 GB/s ceiling; a plain float4 copy kernel on this
# HW: 64-bit / 2400 MHz memory system measures ~31.7 GB/s on the same box, so the probe
# HW: reports both figures.
GBS_WAVE1 = 66.0

PASS, FAIL = 0, 0


def check(name: str, ok: bool, detail: str = "") -> bool:
    global PASS, FAIL
    if ok:
        PASS += 1
        print(f"[PASS] {name}" + (f": {detail}" if detail else ""), flush=True)
    else:
        FAIL += 1
        print(f"[FAIL] {name}" + (f": {detail}" if detail else ""), flush=True)
    return ok


def run(cmd, *, timeout=5400.0):
    return subprocess.run(cmd, capture_output=True, timeout=timeout)


def ssh_run(host: str, cmd: str, *, timeout=5400.0):
    return run(["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", host, cmd], timeout=timeout)


def strip_comments(text: str) -> str:
    out = []
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("//") or stripped.startswith("*") or stripped.startswith("/*"):
            continue
        out.append(line.split("//", 1)[0])
    return "\n".join(out)


def balanced(text: str) -> tuple[bool, str]:
    depth = 0
    for ch in text:
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth < 0:
                return False, "extra closing brace"
    return depth == 0, f"depth={depth}"


# EXT: offline contract checks below; the live gfx1103 probe needs ssh + ROCm.


def test_tile_geometry_is_unchanged() -> None:
    code = strip_comments(P0_HIP.read_text(encoding="utf-8"))
    check("rcd_keeps_the_metal_tile_geometry",
          "constexpr int CW = 16;" in code and "constexpr int CH = 8;" in code
          and "constexpr int TW = CW + 16;" in code and "constexpr int TH = CH + 16;" in code
          and "bt_hip_grid(u->out_width, u->out_height, 16u, 8u)" in code)
    check("rcd_keeps_the_p31_shared_nine_tap_window",
          code.count("sqf(wm4 - wm2 - wc0 + wp2 - 3.0f * (wm3 + wp1) + 6.0f * wm1)") == 1)
    check("denoise_keeps_its_38x22_tile",
          "constexpr uint DTW = 38u, DTH = 22u;" in code
          and "constexpr uint DTN = DTW * DTH;" in code
          and "constexpr uint DCORE_X = 3u, DCORE_Y = 3u;" in code
          and "bt_hip_grid(u->width, u->height, 32u, 16u)" in code
          and "bt_hip_blocks(32u, 16u), 0, stream, src, dst, *u);" in code)


def test_rcd_lpf_and_gradient_sharing() -> None:
    code = strip_comments(P0_HIP.read_text(encoding="utf-8"))
    check("rcd_lpf_reads_the_tile_as_float4_chunks",
          "constexpr uint kLpfChunks = 8u;" in code
          and "constexpr uint kLpfPairs = uint(TH - 2) / 2u;" in code
          and "return *reinterpret_cast<const float4*>(&cfa[row * TW + col]);" in code
          and "tmp[row * TW + base + 1 + int(j)] = rcd_lpf9(" in code)
    check("rcd_lpf_keeps_the_ieee_term_order",
          code.count("return md1 + 0.5f * (up1 + dn1 + md0 + md2) + 0.25f * (up0 + up2 + dn0 + dn2);") == 1)
    check("rcd_shared_arrays_are_float4_aligned",
          code.count("__shared__ __align__(16) float") == 4)
    check("rcd_gradients_share_their_abs_pairs",
          "const float d_ns = bt_abs(cfa[o - TW] - cfa[o + TW]);" in code
          and "const float d_we = bt_abs(cfa[o - 1] - cfa[o + 1]);" in code
          and "const float d_nwse = bt_abs(cfa[o - TW - 1] - cfa[o + TW + 1]);" in code
          and "const float d_nesw = bt_abs(cfa[o - TW + 1] - cfa[o + TW - 1]);" in code)


def test_no_env_and_no_fast_math() -> None:
    text = P0_HIP.read_text(encoding="utf-8")
    code = strip_comments(text)
    check("p0_has_no_env_switches", "getenv" not in code and "std::getenv" not in code)
    check("p0_has_no_fast_math_tokens", not [t for t in BANNED_TOKENS if t in code])
    check("p0_has_no_workstation_paths", not [t for t in WORKSTATION_MARKERS if t in text])
    check("p0_kernels_are_balanced", balanced(code)[0], balanced(code)[1])
    check("makefile_wires_this_suite",
          "tests/test_p33_hip_rcd_denoise.py" in MAKEFILE.read_text(encoding="utf-8"))


def test_offline() -> None:
    test_tile_geometry_is_unchanged()
    test_rcd_lpf_and_gradient_sharing()
    test_no_env_and_no_fast_math()


PROBE_SRC = r"""// P33-3 live probe: same-session interleaved A/B of rawprepare_rcd_singlepass_sram_f4
// and denoise_dual_sram_f4 against the pre-change TU (symbols suffixed _base), the
// pixel parity of both, and the device streaming ceilings those kernels pay against.
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <functional>
#include <vector>

#include "../hip/pointwise_math.hip.h"

extern "C" int bt_hip_launch_rawprepare_rcd_singlepass_sram_f4(const ushort *, float4 *,
                                                               const RawPrepFP32Uniforms *, hipStream_t);
extern "C" int bt_hip_launch_denoise_dual_sram_f4(const float4 *, float4 *, const SpatialF32Uniforms *,
                                                  hipStream_t);
extern "C" int bt_hip_launch_rawprepare_rcd_singlepass_sram_f4_base(const ushort *, float4 *,
                                                                    const RawPrepFP32Uniforms *, hipStream_t);
extern "C" int bt_hip_launch_denoise_dual_sram_f4_base(const float4 *, float4 *, const SpatialF32Uniforms *,
                                                       hipStream_t);

__global__ void p33_copy_f4(const float4 *src, float4 *dst, size_t n) {
  const size_t i = size_t(blockIdx.x) * size_t(blockDim.x) + size_t(threadIdx.x);
  if (i < n) dst[i] = src[i];
}

__global__ void p33_u16_to_f4(const ushort *src, float4 *dst, size_t n) {
  const size_t i = size_t(blockIdx.x) * size_t(blockDim.x) + size_t(threadIdx.x);
  if (i < n) {
    const float v = float(src[i]);
    dst[i] = float4(v, v, v, 1.0f);
  }
}

static const int kReps = 9;
static int g_fail = 0;

static void emit(const char *k, double v) { printf("%s=%.9g\n", k, v); }

static double median_ms(hipStream_t s, int reps, const std::function<void()> &fn) {
  fn();
  (void)hipStreamSynchronize(s);
  hipEvent_t e0, e1;
  (void)hipEventCreate(&e0);
  (void)hipEventCreate(&e1);
  std::vector<float> v;
  for (int i = 0; i < reps; ++i) {
    (void)hipEventRecord(e0, s);
    fn();
    (void)hipEventRecord(e1, s);
    (void)hipEventSynchronize(e1);
    float ms = 0.0f;
    (void)hipEventElapsedTime(&ms, e0, e1);
    v.push_back(ms);
  }
  (void)hipEventDestroy(e0);
  (void)hipEventDestroy(e1);
  std::sort(v.begin(), v.end());
  return double(v[v.size() / 2]);
}

// WHY: interleaved A/B — each rep times both variants back to back so a clock or thermal
// WHY: drift lands on both medians instead of on one side of the comparison.
static void ab_ms(hipStream_t s, int reps, const std::function<void()> &a,
                  const std::function<void()> &b, double *med_a, double *med_b) {
  a();
  b();
  (void)hipStreamSynchronize(s);
  hipEvent_t e0, e1;
  (void)hipEventCreate(&e0);
  (void)hipEventCreate(&e1);
  std::vector<float> va, vb;
  for (int i = 0; i < reps; ++i) {
    for (int side = 0; side < 2; ++side) {
      const std::function<void()> &fn = side == 0 ? a : b;
      (void)hipEventRecord(e0, s);
      fn();
      (void)hipEventRecord(e1, s);
      (void)hipEventSynchronize(e1);
      float ms = 0.0f;
      (void)hipEventElapsedTime(&ms, e0, e1);
      (side == 0 ? va : vb).push_back(ms);
    }
  }
  (void)hipEventDestroy(e0);
  (void)hipEventDestroy(e1);
  std::sort(va.begin(), va.end());
  std::sort(vb.begin(), vb.end());
  *med_a = double(va[va.size() / 2]);
  *med_b = double(vb[vb.size() / 2]);
}

static float srgb_decode(float x) {
  const float v = std::min(std::max(x, 0.0f), 1.0f);
  return v <= 0.04045f ? v / 12.92f : std::pow((v + 0.055f) / 1.055f, 2.4f);
}

static void to_lab(float r, float g, float b, double lab[3]) {
  const double lr = srgb_decode(r), lg = srgb_decode(g), lb = srgb_decode(b);
  const double X = (0.4124564 * lr + 0.3575761 * lg + 0.1804375 * lb) / 0.95047;
  const double Y = (0.2126729 * lr + 0.7151522 * lg + 0.0721750 * lb);
  const double Z = (0.0193339 * lr + 0.1191920 * lg + 0.9503041 * lb) / 1.08883;
  const double fx = X > 0.008856 ? std::cbrt(X) : 7.787 * X + 16.0 / 116.0;
  const double fy = Y > 0.008856 ? std::cbrt(Y) : 7.787 * Y + 16.0 / 116.0;
  const double fz = Z > 0.008856 ? std::cbrt(Z) : 7.787 * Z + 16.0 / 116.0;
  lab[0] = 116.0 * fy - 16.0;
  lab[1] = 500.0 * (fx - fy);
  lab[2] = 200.0 * (fy - fz);
}

static double mod360(double x) {
  const double r = std::fmod(x, 360.0);
  return r < 0.0 ? r + 360.0 : r;
}

static double de2000(const double l1[3], const double l2[3]) {
  const double L1 = l1[0], a1 = l1[1], b1 = l1[2];
  const double L2 = l2[0], a2 = l2[1], b2 = l2[2];
  const double deg = 180.0 / 3.14159265358979323846;
  const double C1 = std::hypot(a1, b1), C2 = std::hypot(a2, b2);
  const double Cb = (C1 + C2) / 2.0;
  const double Cb7 = std::pow(Cb, 7.0);
  const double p25 = std::pow(25.0, 7.0);
  const double G = 0.5 * (1.0 - std::sqrt(Cb7 / (Cb7 + p25 + 1e-30)));
  const double a1p = (1.0 + G) * a1, a2p = (1.0 + G) * a2;
  const double C1p = std::hypot(a1p, b1), C2p = std::hypot(a2p, b2);
  const double h1p = mod360(std::atan2(b1, a1p) * deg);
  const double h2p = mod360(std::atan2(b2, a2p) * deg);
  const double dLp = L2 - L1;
  const double dCp = C2p - C1p;
  double dhp = 0.0;
  if (C1p * C2p > 1e-12) {
    dhp = h2p - h1p;
    if (dhp > 180.0) dhp -= 360.0;
    else if (dhp < -180.0) dhp += 360.0;
  }
  const double dHp = 2.0 * std::sqrt(C1p * C2p) * std::sin(dhp * deg / 2.0);
  const double Lbp = (L1 + L2) / 2.0;
  const double Cbp = (C1p + C2p) / 2.0;
  double hbp = h1p + h2p;
  if (C1p * C2p > 1e-12) {
    if (std::fabs(h1p - h2p) <= 180.0) hbp = (h1p + h2p) / 2.0;
    else if (h1p + h2p < 360.0) hbp = (h1p + h2p + 360.0) / 2.0;
    else hbp = (h1p + h2p - 360.0) / 2.0;
  }
  const double T = 1.0 - 0.17 * std::cos((hbp - 30.0) * deg) + 0.24 * std::cos(2.0 * hbp * deg)
                   + 0.32 * std::cos((3.0 * hbp + 6.0) * deg) - 0.20 * std::cos((4.0 * hbp - 63.0) * deg);
  const double dth = 30.0 * std::exp(-((hbp - 275.0) / 25.0) * ((hbp - 275.0) / 25.0));
  const double Cbp7 = std::pow(Cbp, 7.0);
  const double Rc2 = 2.0 * std::sqrt(Cbp7 / (Cbp7 + p25 + 1e-30));
  const double Lm50 = (Lbp - 50.0) * (Lbp - 50.0);
  const double Sl = 1.0 + (0.015 * Lm50) / std::sqrt(20.0 + Lm50);
  const double Sc = 1.0 + 0.045 * Cbp;
  const double Sh = 1.0 + 0.015 * Cbp * T;
  const double Rt = -std::sin(2.0 * dth * deg) * Rc2;
  const double tl = dLp / Sl, tc = dCp / Sc, th = dHp / Sh;
  return std::sqrt(std::max(1e-30, tl * tl + tc * tc + th * th + Rt * tc * th));
}

struct Parity {
  long long diff_vals = 0;
  long long nan = 0, inf = 0;
  double max_abs = 0.0;
  double de_p50 = 0.0, de_p95 = 0.0, de_p99 = 0.0, de_max = 0.0;
  long long samples = 0;
};

static Parity compare(const std::vector<float4> &a, const std::vector<float4> &b, int W, int H) {
  Parity p;
  const size_t n = size_t(W) * size_t(H);
  for (size_t i = 0; i < n; ++i) {
    const float av[4] = {a[i].x, a[i].y, a[i].z, a[i].w};
    const float bv[4] = {b[i].x, b[i].y, b[i].z, b[i].w};
    for (int c = 0; c < 4; ++c) {
      if (std::isnan(av[c])) p.nan++;
      if (std::isinf(av[c])) p.inf++;
      if (std::isnan(bv[c])) p.nan++;
      if (std::isinf(bv[c])) p.inf++;
      if (av[c] != bv[c]) {
        p.diff_vals++;
        const double d = std::fabs(double(av[c]) - double(bv[c]));
        if (d > p.max_abs) p.max_abs = d;
      }
    }
  }
  std::vector<double> de;
  const int step = 7;
  for (int y = 0; y < H; y += step) {
    for (int x = 0; x < W; x += step) {
      const size_t i = size_t(y) * size_t(W) + size_t(x);
      double l1[3], l2[3];
      to_lab(a[i].x, a[i].y, a[i].z, l1);
      to_lab(b[i].x, b[i].y, b[i].z, l2);
      de.push_back(de2000(l1, l2));
    }
  }
  std::sort(de.begin(), de.end());
  p.samples = (long long)de.size();
  if (!de.empty()) {
    p.de_p50 = de[de.size() * 50 / 100];
    p.de_p95 = de[de.size() * 95 / 100];
    p.de_p99 = de[de.size() * 99 / 100];
    p.de_max = de.back();
  }
  return p;
}

static void report_parity(const char *tag, const Parity &p) {
  printf("P33_3 parity %s diff_vals=%lld max_abs=%.9g de_p50=%.6f de_p95=%.6f de_p99=%.6f "
         "de_max=%.6f nan=%lld inf=%lld samples=%lld\n",
         tag, p.diff_vals, p.max_abs, p.de_p50, p.de_p95, p.de_p99, p.de_max, p.nan, p.inf,
         p.samples);
}

static RawPrepFP32Uniforms rcd_uniforms(int W, int H) {
  RawPrepFP32Uniforms u{};
  u.raw_width = W;
  u.raw_height = H;
  u.out_width = W;
  u.out_height = H;
  u.cfa_pattern = 0x94949494u;
  u.hl_enabled = 1u;
  u.black.x = 512.0f; u.black.y = 512.0f; u.black.z = 512.0f; u.black.w = 512.0f;
  u.wb_mul.x = 2.0f; u.wb_mul.y = 1.0f; u.wb_mul.z = 1.5f; u.wb_mul.w = 1.0f;
  u.white = 16383.0f;
  u.hl_clip = 1.0f;
  u.rcd_inv_scale = 1.0f / (16383.0f - 512.0f);
  return u;
}

static SpatialF32Uniforms denoise_uniforms(int W, int H) {
  SpatialF32Uniforms u{};
  u.width = W;
  u.height = H;
  u.f0 = 0.002f;
  u.f1 = 0.0025f;
  u.f2 = 0.0015f;
  return u;
}

// WHY: the raw is a textured scene, not a flat fill — RCD's direction decisions only cost
// WHY: what they cost on a frame with real gradients, edges and noise in the Bayer mosaic.
static void fill_raw(std::vector<ushort> &raw, int W, int H) {
  unsigned s = 20290301u;
  auto rnd = [&]() {
    s = s * 1664525u + 1013904223u;
    return float((s >> 8) & 0xFFFFFFu) / float(0x1000000u);
  };
  for (int y = 0; y < H; ++y) {
    const float t = float(y) / float(H > 1 ? H - 1 : 1);
    for (int x = 0; x < W; ++x) {
      const float fx = float(x) / float(W > 1 ? W - 1 : 1);
      float v = 0.25f + 0.55f * fx * (0.6f + 0.4f * t) + 0.12f * std::sin(fx * 220.0f + t * 31.0f);
      if (x >= W / 4 && x < W / 2) v *= 0.22f;
      if (x >= W / 2 && x < 3 * W / 4) v = 0.93f - 0.10f * t;
      if (y >= H - 24 && y < H - 8) v = 0.06f + 0.3f * fx;
      if (((x / 37) + (y / 29)) % 2 == 0) v += 0.18f * std::sin(fx * 900.0f) * std::cos(t * 700.0f);
      v += 0.06f * (rnd() - 0.5f);
      v = std::min(std::max(v, 0.0005f), 0.9995f);
      raw[size_t(y) * size_t(W) + size_t(x)] = ushort(v * 15871.0f) + 512;
    }
  }
}

int main() {
  hipDeviceProp_t prop{};
  if (hipGetDeviceProperties(&prop, 0) != hipSuccess) {
    printf("P33_3 probe_failures=1\n");
    return 1;
  }
  printf("P33_3 device=%s cu=%d gcn=%s\n", prop.name, prop.multiProcessorCount, prop.gcnArchName);

  const int W = 6000, H = 4000;
  const size_t px = size_t(W) * size_t(H);
  hipStream_t s = nullptr;
  (void)hipStreamCreate(&s);
  ushort *raw = nullptr;
  float4 *a = nullptr;
  float4 *b = nullptr;
  float4 *c = nullptr;
  (void)hipMalloc((void **)&raw, px * 2);
  (void)hipMalloc((void **)&a, px * 16);
  (void)hipMalloc((void **)&b, px * 16);
  (void)hipMalloc((void **)&c, px * 16);

  std::vector<ushort> host_raw(px);
  fill_raw(host_raw, W, H);
  (void)hipMemcpy(raw, host_raw.data(), px * 2, hipMemcpyHostToDevice);
  (void)hipMemset(a, 0x3c, px * 16);

  const RawPrepFP32Uniforms rpu = rcd_uniforms(W, H);
  const SpatialF32Uniforms du = denoise_uniforms(W, H);

  // Streaming ceilings of this device for the traffic each kernel must move.
  const double copy_ms = median_ms(s, kReps, [&] {
    hipLaunchKernelGGL(p33_copy_f4, dim3(unsigned((px + 255) / 256)), dim3(256), 0, s, a, b, px);
  });
  const double u16_ms = median_ms(s, kReps, [&] {
    hipLaunchKernelGGL(p33_u16_to_f4, dim3(unsigned((px + 255) / 256)), dim3(256), 0, s, raw, b, px);
  });
  emit("copy_f4_ms", copy_ms);
  emit("copy_f4_gbs", double(px) * 32.0 / (copy_ms * 1e6));
  emit("u16_to_f4_ms", u16_ms);
  emit("u16_to_f4_gbs", double(px) * 18.0 / (u16_ms * 1e6));

  double rcd_base = 0.0, rcd_new = 0.0;
  ab_ms(s, kReps,
        [&] { (void)bt_hip_launch_rawprepare_rcd_singlepass_sram_f4_base(raw, a, &rpu, s); },
        [&] { (void)bt_hip_launch_rawprepare_rcd_singlepass_sram_f4(raw, b, &rpu, s); },
        &rcd_base, &rcd_new);
  emit("rcd_base_ms", rcd_base);
  emit("rcd_new_ms", rcd_new);
  emit("rcd_base_gbs", double(px) * 18.0 / (rcd_base * 1e6));
  emit("rcd_new_gbs", double(px) * 18.0 / (rcd_new * 1e6));

  double dn_base = 0.0, dn_new = 0.0;
  ab_ms(s, kReps,
        [&] { (void)bt_hip_launch_denoise_dual_sram_f4_base(b, c, &du, s); },
        [&] { (void)bt_hip_launch_denoise_dual_sram_f4(b, a, &du, s); },
        &dn_base, &dn_new);
  emit("denoise_base_ms", dn_base);
  emit("denoise_new_ms", dn_new);
  emit("denoise_base_gbs", double(px) * 32.0 / (dn_base * 1e6));
  emit("denoise_new_gbs", double(px) * 32.0 / (dn_new * 1e6));

  // ---- parity: 24 MP frame (fast load path) ----
  std::vector<float4> rcd_a(px), rcd_b(px);
  (void)bt_hip_launch_rawprepare_rcd_singlepass_sram_f4_base(raw, a, &rpu, s);
  (void)bt_hip_launch_rawprepare_rcd_singlepass_sram_f4(raw, b, &rpu, s);
  (void)hipStreamSynchronize(s);
  (void)hipMemcpy(rcd_a.data(), a, px * 16, hipMemcpyDeviceToHost);
  (void)hipMemcpy(rcd_b.data(), b, px * 16, hipMemcpyDeviceToHost);
  report_parity("rcd_24mp", compare(rcd_a, rcd_b, W, H));

  std::vector<float4> dn_a(px), dn_b(px);
  (void)bt_hip_launch_denoise_dual_sram_f4_base(a, c, &du, s);
  (void)bt_hip_launch_denoise_dual_sram_f4(a, b, &du, s);
  (void)hipStreamSynchronize(s);
  (void)hipMemcpy(dn_a.data(), c, px * 16, hipMemcpyDeviceToHost);
  (void)hipMemcpy(dn_b.data(), b, px * 16, hipMemcpyDeviceToHost);
  report_parity("denoise_24mp", compare(dn_a, dn_b, W, H));

  // ---- parity: small odd frame (border / reflect path) ----
  {
    const int SW = 613, SH = 409;
    const size_t sn = size_t(SW) * size_t(SH);
    ushort *sraw = nullptr;
    float4 *sa = nullptr;
    float4 *sb = nullptr;
    (void)hipMalloc((void **)&sraw, sn * 2);
    (void)hipMalloc((void **)&sa, sn * 16);
    (void)hipMalloc((void **)&sb, sn * 16);
    std::vector<ushort> hraw(sn);
    fill_raw(hraw, SW, SH);
    (void)hipMemcpy(sraw, hraw.data(), sn * 2, hipMemcpyHostToDevice);
    const RawPrepFP32Uniforms su = rcd_uniforms(SW, SH);
    const SpatialF32Uniforms sdu = denoise_uniforms(SW, SH);
    (void)bt_hip_launch_rawprepare_rcd_singlepass_sram_f4_base(sraw, sa, &su, s);
    (void)bt_hip_launch_rawprepare_rcd_singlepass_sram_f4(sraw, sb, &su, s);
    (void)hipStreamSynchronize(s);
    std::vector<float4> oa(sn), ob(sn);
    (void)hipMemcpy(oa.data(), sa, sn * 16, hipMemcpyDeviceToHost);
    (void)hipMemcpy(ob.data(), sb, sn * 16, hipMemcpyDeviceToHost);
    report_parity("rcd_small", compare(oa, ob, SW, SH));

    float4 *sa2 = nullptr;
    float4 *sb2 = nullptr;
    (void)hipMalloc((void **)&sa2, sn * 16);
    (void)hipMalloc((void **)&sb2, sn * 16);
    (void)bt_hip_launch_denoise_dual_sram_f4_base(sb, sa2, &sdu, s);
    (void)bt_hip_launch_denoise_dual_sram_f4(sb, sb2, &sdu, s);
    (void)hipStreamSynchronize(s);
    std::vector<float4> da(sn), db(sn);
    (void)hipMemcpy(da.data(), sa2, sn * 16, hipMemcpyDeviceToHost);
    (void)hipMemcpy(db.data(), sb2, sn * 16, hipMemcpyDeviceToHost);
    report_parity("denoise_small", compare(da, db, SW, SH));
    (void)hipFree(sraw);
    (void)hipFree(sa);
    (void)hipFree(sb);
    (void)hipFree(sa2);
    (void)hipFree(sb2);
  }

  (void)hipStreamDestroy(s);
  printf("hip_last_error=%d\n", int(hipGetLastError()));
  printf("P33_3 probe_failures=%d\n", g_fail);
  return 0;
}
"""


def baseline_source() -> str:
    raw = subprocess.run(
        ["git", "-C", str(ROOT), "show", f"{BASELINE_REV}:src/hip/p0_fp32_kernels.hip"],
        capture_output=True, text=True, check=True).stdout
    # WHY: every extern "C" symbol of the baseline TU is renamed, so the pre-change kernels
    # WHY: can be linked next to the working-tree ones in one process.
    names = re.findall(r'extern "C"\s+__global__\s+void\s+(\w+)', raw)
    names += re.findall(r'extern "C"\s+int\s+(\w+)', raw)
    for name in sorted(set(names), key=len, reverse=True):
        raw = re.sub(rf"\b{name}\b", name + "_base", raw)
    return raw


def parse_report(out: str) -> None:
    for line in out.splitlines():
        if line.startswith("P33_3 device="):
            print(f"[INFO] {line}", flush=True)
    kv = {}
    for m in re.finditer(r"^(\w+)=(-?[0-9.]+(?:e[-+]?\d+)?)$", out, re.M):
        kv[m.group(1)] = float(m.group(2))
    copy_ms = kv.get("copy_f4_ms")
    u16_ms = kv.get("u16_to_f4_ms")
    for name, traffic_mb in (("copy_f4", 768.0), ("u16_to_f4", 432.0)):
        if f"{name}_ms" in kv:
            ms = kv[f"{name}_ms"]
            print(f"[INFO] {name}: {ms:.2f} ms = {traffic_mb / ms:.1f} GB/s "
                  f"({100.0 * (traffic_mb / ms) / GBS_WAVE1:.0f}% of the wave-1 66 GB/s)", flush=True)
    for name, traffic_mb in (("rcd", 432.0), ("denoise", 768.0)):
        if f"{name}_base_ms" not in kv:
            continue
        b, n = kv[f"{name}_base_ms"], kv[f"{name}_new_ms"]
        roof = kv.get("copy_f4_gbs")
        print(f"[INFO] {name}: base={b:.2f} ms new={n:.2f} ms ({b / n:.3f}x) "
              f"new={traffic_mb / n:.1f} GB/s min-traffic"
              + (f", {100.0 * (traffic_mb / n) / roof:.0f}% of the measured "
                 f"{roof:.1f} GB/s copy ceiling" if roof else ""), flush=True)
    if "rcd_base_ms" in kv:
        check("live_rcd_beats_the_pre_change_tu", kv["rcd_new_ms"] < kv["rcd_base_ms"],
              f"base={kv['rcd_base_ms']:.2f}ms new={kv['rcd_new_ms']:.2f}ms")
    if "denoise_base_ms" in kv:
        # WHY: denoise is streaming at the device roof with the pinned 38x22 tile, so the pass
        # WHY: must not regress it: 2% covers run-to-run clock drift on the fanless box.
        check("live_denoise_does_not_regress",
              kv["denoise_new_ms"] <= kv["denoise_base_ms"] * 1.02,
              f"base={kv['denoise_base_ms']:.2f}ms new={kv['denoise_new_ms']:.2f}ms")
    for m in re.finditer(r"P33_3 parity (\w+) (.*)", out):
        tag, rest = m.group(1), m.group(2)
        kvp = dict(re.findall(r"(\w+)=(-?[0-9.eE+-]+)", rest))
        check(f"live_{tag}_no_nan_or_inf", kvp.get("nan") == "0" and kvp.get("inf") == "0",
              f"nan={kvp.get('nan')} inf={kvp.get('inf')}")
        de_p99 = float(kvp.get("de_p99", "1"))
        diff_vals = int(kvp.get("diff_vals", "1"))
        check(f"live_{tag}_bit_exact_or_de2000_p99_within_tolerance",
              diff_vals == 0 or de_p99 <= DE2000_P99_LIMIT,
              f"diff_vals={diff_vals} max_abs={kvp.get('max_abs')} "
              f"de_p50={kvp.get('de_p50')} de_p99={kvp.get('de_p99')}")


def test_live_hip(opts) -> None:
    host = (opts.host or os.environ.get("BLAZINGTABLE_P33_3_LIVE_HIP_HOST", "").strip()
            or (REMOTE_HOST if opts.live else ""))
    if not host:
        print("[SKIP] live gfx1103 probe (pass --live-hip or set "
              "BLAZINGTABLE_P33_3_LIVE_HIP_HOST)", flush=True)
        return
    for tool in ("ssh", "rsync", "git"):
        if shutil.which(tool) is None:
            print(f"[SKIP] live probe needs {tool} on PATH", flush=True)
            return
    work = Path(tempfile.mkdtemp(prefix="bt_p33_3_live_"))
    (work / "probe").mkdir(parents=True, exist_ok=True)
    (work / "hip").mkdir(parents=True, exist_ok=True)
    (work / "probe" / "p33_probe.hip").write_text(PROBE_SRC, encoding="utf-8")
    (work / "hip" / "p0_fp32_kernels_base.hip").write_text(baseline_source(), encoding="utf-8")
    mk = ssh_run(host, f"mkdir -p {REMOTE_DIR}/gpu {REMOTE_DIR}/hip {REMOTE_DIR}/probe {REMOTE_DIR}/build")
    if not check("remote_dirs_created", mk.returncode == 0, (mk.stderr or b"").decode()[-200:]):
        return
    for src, dst in ((GPU_DIR, "gpu"), (HIP_DIR, "hip"), (work / "hip", "hip"),
                     (work / "probe", "probe")):
        sync = run(["rsync", "-az", f"{src}/", f"{host}:{REMOTE_DIR}/{dst}/"])
        if not check(f"sync_{dst}", sync.returncode == 0, (sync.stderr or b"")[-200:].decode()):
            return
    build = ssh_run(host, f"cd {REMOTE_DIR} && flock {GPU_LOCK} bash -c '"
                          f"hipcc {HIP_FLAGS} -Ihip -Igpu -c hip/p0_fp32_kernels.hip -o build/p0.o && "
                          f"hipcc {HIP_FLAGS} -Ihip -Igpu -c hip/p0_fp32_kernels_base.hip "
                          f"-o build/p0_base.o && "
                          f"hipcc {HIP_FLAGS} -Ihip -Igpu -c probe/p33_probe.hip -o build/probe.o && "
                          f"hipcc {HIP_FLAGS} -o build/p33_probe build/probe.o build/p0.o "
                          f"build/p0_base.o'")
    if not check("live_probe_builds", build.returncode == 0, (build.stderr or b"").decode()[-1500:]):
        shutil.rmtree(work, ignore_errors=True)
        return
    res = ssh_run(host, f"cd {REMOTE_DIR} && flock {GPU_LOCK} ./build/p33_probe")
    out = (res.stdout or b"").decode()
    print(f"\n[P33-3 live gfx1103 probe]\n{out}", flush=True)
    check("live_probe_runs",
          res.returncode == 0 and "P33_3 probe_failures=0" in out,
          (res.stderr or b"").decode()[-600:])
    parse_report(out)
    meta = ssh_run(host,
                   f"cd {REMOTE_DIR} && /usr/lib/llvm-21/bin/llvm-objcopy "
                   f"--dump-section=.hip_fatbin=build/p0.fatbin build/p0.o && "
                   f"/usr/lib/llvm-21/bin/clang-offload-bundler --unbundle --type=o "
                   f"--targets={BUNDLE_TARGET} --input build/p0.fatbin "
                   f"--output build/p0.hsaco && "
                   f"/usr/lib/llvm-21/bin/llvm-readobj --notes build/p0.hsaco")
    notes = (meta.stdout or b"").decode()
    check("live_hsaco_notes_read", meta.returncode == 0 and "amdhsa.kernels:" in notes,
          (meta.stderr or b"").decode()[-200:])
    for field, want in ((".vgpr_spill_count", "0"), (".sgpr_spill_count", "0"),
                        (".private_segment_fixed_size", "0")):
        hits = re.findall(re.escape(field) + r":\s+(\d+)", notes)
        check(f"live_p0_{field.strip('.')}_{want}",
              bool(hits) and all(h == want for h in hits), str(sorted(set(hits))))
    entries = notes.split("  - .args:")
    lds_of, vgpr_of = {}, {}
    for entry in entries[1:]:
        m = re.search(r"\.name:\s+(\S+)", entry)
        g = re.search(r"\.group_segment_fixed_size:\s+(\d+)", entry)
        v = re.search(r"\.vgpr_count:\s+(\d+)", entry)
        if m and g:
            lds_of[m.group(1)] = int(g.group(1))
            vgpr_of[m.group(1)] = int(v.group(1)) if v else None
    for name, lds in (("denoise_dual_sram_f4", 20064), ("rawprepare_rcd_singlepass_sram_f4", 12288)):
        got = lds_of.get(name)
        check(f"live_{name}_lds_stays_inside_the_32kb_budget", got == lds, str(got))
        check(f"live_{name}_occupancy_is_not_vgpr_bound",
              (vgpr_of.get(name) or 1024) <= 128, str(vgpr_of.get(name)))
    ssh_run(host, f"rm -rf {REMOTE_DIR}", timeout=300.0)
    shutil.rmtree(work, ignore_errors=True)


def main() -> int:
    parser = argparse.ArgumentParser(description="P33-3 gfx1103 RCD / denoise SOL suite")
    parser.add_argument("--live-hip", "--live", dest="live", action="store_true",
                        help="also compile and run the gfx1103 probe on the HIP host")
    parser.add_argument("--host", default="", help=f"ssh host for --live-hip (default {REMOTE_HOST})")
    opts = parser.parse_args()
    test_offline()
    if opts.live:
        test_live_hip(opts)
    print(f"\nP33_3_SUMMARY pass={PASS} fail={FAIL}")
    return 1 if FAIL else 0


if __name__ == "__main__":
    sys.exit(main())
