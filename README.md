# Blazingtable

**A native Apple Silicon (Metal 4 + Neural Engine + Media Engine) RAW image processing engine built for darktable `.xmp` workflows.**

Blazingtable is an ambitious clean-sheet rewrite of the darktable pixel pipeline directly on Apple Silicon hardware — eliminating GTK, Cairo, X11, OpenGL, OpenCL, CPU pixel-pipe islands, and host↔device memory copies in favor of Unified Memory zero-copy buffers, single-dispatch SRAM demosaicing, runtime MSL shader-graph fusion, the 16-core Apple Neural Engine, and hardware Media Engine / NEON export.

> **Version:** `v0.7.2` (Field-Test AI Quality Fixes: ISO-adaptive Anscombe-VST Bayer denoise with per-channel black lanes and gentler `0.30/0.70` defaults, perceptually consistent opponent RGB denoise with bounded chroma DWT detail return and RAW-only ISO conditioning, scene-linear MetalFX upscale with off-by-default bounded sharpening, ColorOut overshoot clamp; plus hardware-verified ISO 21496-1 HDR gain maps, zero-drift `--match-look`, zero-guess `--auto-lens`, and accurate Vision/CoreML semantic masks; 88 automated + visual-invariant checks green)
> **Target Platform:** Apple Silicon macOS (arm64, M1/M2/M3/M4)
> **Coexistence:** 100% isolated from stock `darktable.app` — separate binaries, zero shared config/cache/SQLite files.

---

## Quick Install (One Command, Side-by-Side Safe)

### Option 1 — Prebuilt Apple Silicon Binary (Fastest, No Xcode Needed)

```bash
curl -fsSL https://raw.githubusercontent.com/HiggsBoson97/blazingtable/main/install.sh | sh
```

*(Pass `INSTALL_APP=1` to also install `/Applications/Blazingtable.app`, or `PREFIX=/usr/local` to choose the install prefix. Requires `libraw`, `pugixml`, and `jpeg-turbo` via Homebrew.)*

### Option 2 — Homebrew Formula (Builds Cleanly & Resolves All Dependencies)

```bash
brew tap HiggsBoson97/blazingtable https://github.com/HiggsBoson97/blazingtable && brew trust higgsboson97/blazingtable && brew install blazingtable
```

*(Or from a local checkout: `brew install --build-from-source ./Formula/blazingtable.rb`)*

### Option 3 — Local Developer Build (One Command)

```bash
make test          # Build + forbidden-library audit + 24 MP smoke test
make install       # Install CLIs + metallib into ~/.local/bin
make install-app   # Install /Applications/Blazingtable.app
```

---

## Verified `v0.1.0` Performance Benchmarks

Measured on **Apple M4 (10-core CPU, 10-core GPU, 16-core ANE, 16 GB Unified Memory, macOS 26)** against stock **darktable 5.7.0 arm64** (`CPU` and `OpenCL`) on the exact same files and `.xmp` stacks.

### 100 Real-World 24 MP RAWs (5 Heavy Multi-Module Workflows, 20 Random Photos Each)

Workflows cover low-light dual-pass denoising (`wf1`), landscape clarity/sharpening (`wf2`), editorial color grading with drawn masks (`wf3`), all-modules-on worst case (`wf4`), and commercial multi-instance batch (`wf5`).

| Workload (100 × 24 MP Sony `.ARW`) | Wall Time | Throughput | Amortized / Photo | Peak RSS | Speedup vs Stock DT |
|---|---:|---:|---:|---:|---:|
| Stock darktable 5.7 CPU (projected from 15-photo sample) | ~1,132 s | 0.09 img/s | ~11,320 ms | 5,507 MB | 1× |
| Stock darktable 5.7 OpenCL (projected from 15-photo sample) | ~907 s | 0.11 img/s | ~9,070 ms | 4,768 MB | 1.25× |
| **Blazingtable v0.1.0 — Full Compute (`blazingtable-batch`)** | **3.84 s** | **26.05 img/s** | **38.4 ms** | **771 MB** | **~236–295×** |
| **Blazingtable v0.1.0 — Full Compute + Full-Res JPEG Export** | **4.01 s** | **24.91 img/s** | **40.1 ms** | **1,439 MB** | **~226–282×** |
| **Blazingtable v0.1.0 — Full Compute + JPEG + ANE Subject Mask** | **4.88 s** | **20.48 img/s** | **48.8 ms** | **1,580 MB** | **~186–232×** |
| **Blazingtable v0.1.0 — Full Compute + Hardware HEIC Export** | **7.49 s** | **13.36 img/s** | **74.9 ms** | **2,913 MB** | **~121–151×** |

### Interactive Scrubbing & Synthetic Roofline (24 MP & 60 MP)

| Metric | Blazingtable v0.1.0 | Notes |
|---|---:|---|
| 2560px Retina interactive scrub (`wf4` worst case, fused) | **1.22 ms p50 (823 FPS)** | 1 GPU dispatch, 7 fused IOPs, 0 CPU islands |
| 4K interactive scrub (`wf4` worst case, fused vs unfused) | **2.06 ms p50 (486 FPS)** | 5.6× faster than unfused 8-dispatch Metal |
| Cold launch → first rendered 24 MP frame | **105–136 ms** | Metal init + LibRaw decode + full GPU pipe |
| Full-res 24 MP exact parity vs stock DT CPU (RCD + exposure + colorin/out) | **ΔE2000 = 0.019 / PSNR 75.7 dB** | Exceeds `ΔE2000 ≤ 0.1` / `60 dB` target |
| Peak RSS (single 24 MP image, CLI) | **111 MB** | ~30–50× lower than stock darktable |
| Forbidden legacy links (`GTK/Cairo/X11/OpenGL/OpenCL/ONNX`) | **0** | Verified via `otool -L` on every binary |

---

## What `v0.1.0` Ships (Improvements)

- **Zero-Copy Unified Memory Pipeline (`src/core/raw_loader.mm`)**: Universal RAW decoding via `LibRaw` directly into page-aligned `MTLBuffer`s (`newBufferWithBytesNoCopy` / `MTLResourceStorageModeShared`), zero host↔device staging copies, full EXIF orientation support.
- **Single-Dispatch Threadgroup-SRAM Exact RCD Demosaic (`src/metal/spatial_kernels.metal`)**: Fuses rawprepare, white balance, highlight clip, and all 5 Ratio-Corrected Demosaicing (RCD) stages into a single Metal dispatch using 40×32 threadgroup SRAM tiles (`half` precision with exact overflow scaling), eliminating 8 full-res VRAM passes.
- **Runtime MSL Shader-Graph Fuser (`src/metal/shader_fuser.mm`)**: Compiles active point-wise darktable IOP chains (`colorin`, `exposure`, `channelmixerrgb`, `colorbalancergb`, `filmicrgb`, `agx`, `colorout`, plus drawn & ANE mask blending) into a single specialized Metal kernel with zero intermediate memory traffic and DAG-level caching for interactive scrubbing.
- **FP16 Spatial & Temporal-Blocked Metal Kernels**: Half-precision `half4` SRAM-tiled implementations of `denoiseprofile` (wavelet), `toneequal` (guided filter), `diffuse` (anisotropic diffusion), `atrous` (edge-aware wavelets), and GPU drawn-mask rasterization (`circle`, `ellipse`, `gradient`, `brush`, `path`).
- **3-Stage Pipelined Batch Engine (`blazingtable-batch`)**: Decouples parallel LibRaw decode, dual-lane overlapping Metal GPU execution on a shared command queue, and parallel libjpeg-turbo NEON / Apple Media Engine HEIC export.
- **Darktable 5.7 `.xmp` Sidecar Reader (`src/core/xmp_parser.cpp`)**: Parses `iop_params` (`gzXX` zlib+base64 and hex blobs), `blendop_params`, multi-instance module stacks, and `masks_history`.
- **Native SwiftUI + AppKit + `MTKView` Desktop App (`Blazingtable`)**: Direct Metal drawable rendering with live slider controls, zero X11/GTK/Quartz overhead.
- **Apple Neural Engine Saliency Mask (`src/silicon/ane_engine.mm`)**: Built-in macOS Vision saliency segmentation running on the M4 ANE (`--ane`).

---

## Explicit `v0.1.0` Limitations & Known Gaps

We keep this section brutally honest so both humans and AI agents know exactly what `v0.1.0` can and cannot do today:

1. **IOP Module Coverage (13 of ~75 darktable modules)**:
   - Currently implemented: `rawprepare`, `temperature`, `highlights`, `demosaic` (RCD), `denoiseprofile`, `toneequal`, `exposure`, `colorin`, `channelmixerrgb`, `diffuse`, `atrous`, `colorbalancergb`, `filmicrgb`, `agx`, `colorout`.
   - **Not yet implemented** (silently skipped if present in an `.xmp`): `crop`, `flip`/rotation overrides beyond EXIF, `ashift` (perspective), `lens` (lensfun distortion/CA/vignette), `sigmoid`, `lut3d`, `colorzones`, `tonecurve`, `rgbcurve`, `retouch`, `liquify`, `vignette`, `borders`, `watermark`, parametric blend masks (`blendif`), and legacy display-referred modules.
2. **Numerical Parity Scope**:
   - **Exact numerical parity** (`ΔE2000 = 0.019`, `PSNR = 75.7 dB` vs stock darktable CPU) is verified for the core RAW → RCD → colorin → exposure → colorout pipeline.
   - `filmicrgb`, `toneequal`, `diffuse`, `atrous`, `denoiseprofile`, and `colorbalancergb` are fast Metal implementations that approximate darktable's behavior, **not yet bit-for-bit parity-audited** against darktable's v5 CPU reference.
3. **`darktable-cli` Flag Compatibility**:
   - `blazingtable-cli` currently uses its own minimal flag syntax (`<raw> [sidecar.xmp] <out> [--ane] [--p3] [--vp WxH]`). It does **not yet** accept drop-in `darktable-cli` flags (`--width`, `--height`, `--out-ext`, `--hq`, `--upscale`, `--style`, `--core --conf`).
4. **CLI AI Features**:
   - Only basic Apple Vision saliency masking (`--ane`) is wired today. Darktable 5.7's 4 AI capabilities — **SAM 2.1 / SegNext promptable object masking**, **RawNIND AI RAW denoise**, **NIND AI RGB denoise**, and **RealPLKSR 2×/4× AI upscale** — are **not yet implemented** in `v0.1.0`. (See `docs/PHOTO_EDITOR_AGENT_INTERVIEW.md` for our active design phase.)
5. **No Catalog / Lighttable / XMP Writer Yet**:
   - `v0.1.0` is a read-only `.xmp` processor + minimal interactive darkroom viewer. It does not yet manage a photo library or write modified `.xmp` sidecars back to disk.
6. **Platform Requirement**:
   - Exclusively targets Apple Silicon (arm64) macOS with Metal 4 / Xcode command-line tools. No Intel Mac, Linux, or Windows support.

---

## Building From Source (Manual)

```bash
brew install cmake ninja libraw pugixml libpng jpeg-turbo
make               # Builds CLIs + Blazingtable.app
make install       # Installs into ~/.local/bin + ~/.local/share/blazingtable
make install-app   # Installs /Applications/Blazingtable.app
```

### CLI Examples

```bash
# Check version
blazingtable-cli --version

# Process a RAW file with a darktable .xmp sidecar to JPEG/HEIC/PNG/TIFF
blazingtable-cli photo.ARW edit.xmp output.jpg

# Enable Apple Neural Engine subject mask and Display P3 output
blazingtable-cli photo.ARW edit.xmp output.heic --ane --p3

# Fast viewport render (2560x1440)
blazingtable-cli photo.ARW edit.xmp preview.jpg --vp 2560x1440

# Launch the native macOS app bundle
open /Applications/Blazingtable.app
```

---

## AI Denoise & Upscale Contracts (`v0.7.2`)

`blazingtable-cli --list-ai-models` is the **single source of truth** for which backend
actually runs — it reports `active_backend`, `coreml_executed`, and a per-task note.
The guarantees below are covered by `tests/test_p5_fieldtest_fixes.py` (synthetic
`build/gen_torture_dng` fixtures only, no personal media needed):

| Capability | What actually runs | Defaults | Honest limits |
|---|---|---|---|
| `--ai-raw-denoise` | Metal 4 Bayer denoise in the **Anscombe VST** domain, sigma from an ISO curve `0.0065·√(ISO/160)` refined per 2×2 quad by `√(local signal)`; low-ISO guard keeps < ISO 400 near-identity; detail returned in the normalized float domain | `strength 0.30`, `blend 0.70` | CoreML RawNIND weights are **not** executed unless a model is exported into a search dir; `black[]` is read in raster (2×2 position) order, honouring per-channel DNG `BlackLevel`/`BlackLevelRepeatDim` and ActiveArea crops |
| `--ai-denoise` | Metal 4 opponent (linear Rec.2020 luma + signed-sRGB-encoded chroma) bilateral denoise + gated stride-2 pass + exact 3×3 B3-spline DWT detail recovery | `strength 0.65`, `--ai-detail 0.35` | nind_rgb CoreML weights are **not** executed; ISO conditioning applies to **RAW-origin** buffers only (PNG/TIFF/HEIC EXIF ISO is ignored, and `image-derived` denoise is strength-driven); chroma detail return is a bounded 0.5× of `detail_recovery` |
| `--ai-upscale` | Apple **hardware MetalFX spatial scaler** driven with `MTLFXSpatialScalerColorProcessingModeHDR` (scene-linear, non-negative, no Reinhard tone-map) | `--ai-upscale 2`, `--ai-upscale-sharpness 0.0` | RealPLKSR / CoreML upscale weights are **not** executed; sharpening (`≤ +7.5 %` bounded luminance-only gain) is a mild post-sharpen, not a learned super-resolution model |
| `--ai-mask` | Apple Vision ANE promptable instance masking + Metal 4 FP32 bilateral mask refine | `--ai-mask subject` | SAM 2.1 / SegNext prompt specs are mapped onto Vision + refine heuristics, not a learned SAM decoder |

Rules of thumb for photo-editing agents:

- Prefer the **defaults**. `--ai-raw-denoise 0.7` is no longer needed and over-smooths texture.
- `blend` (`--ai-raw-blend`) is honoured by the kernel *and* invalidates the render cache, so it is safe to drive from a slider.
- Denoise/upscale never wrap highlights: ColorOut clamps to `[0,1]` before quantization, and DWT detail is bounded to `base·4 + 0.05`.

---

## Repository Structure

```text
blazingtable/
├── AGENTS.md                           # Engineering rules, invariants & release policy for AI agents
├── CMakeLists.txt                      # Apple Silicon arm64 + Metal + Swift 6 build system
├── LICENSE                             # GNU GPL v3.0
├── README.md                           # Project overview, benchmarks, improvements & limitations
├── docs/
│   └── PHOTO_EDITOR_AGENT_INTERVIEW.md # Deep design questionnaire for photo-editing AI agents
├── src/
│   ├── core/                           # Zero-copy LibRaw loader, PipeState, darktable .xmp parser
│   ├── metal/                          # Metal 4 engine, runtime MSL shader fuser, SRAM spatial kernels
│   ├── silicon/                        # Apple Neural Engine (Vision/CoreML) & Media Engine / NEON export
│   ├── bridge/                         # C ABI bridge (bt_capi.{h,mm}) for Swift 6 interop
│   ├── cli/                            # blazingtable-cli, blazingtable-batch, blazingtable-bench
│   └── app/                            # Native SwiftUI + AppKit + MTKView macOS app
└── bench/
    ├── gen_torture_dng.cpp             # Synthetic 24 MP / 60 MP Bayer DNG generator
    ├── m4_roofline.mm                  # Metal memory-bandwidth & fusion roofline probe
    ├── parity_check.cpp                # CIEDE2000 ΔE & PSNR reference comparison tool
    ├── stacks/                         # Reference darktable .xmp benchmark stacks
    ├── workflows/                      # 5 realistic multi-module grading .xmp workflows
    └── results/                        # Sanitized JSON benchmark telemetry (no personal media/paths)
```

---

## Roadmap

Each improvement package ships as its own semantic release version (see `AGENTS.md`):

- **`v0.1.0`** *(current)* — Native Apple Silicon Metal 4 + ANE + Media Engine foundation, 13 core IOPs, 1-dispatch SRAM RCD, runtime MSL fusion, 3-stage batch runner, SwiftUI/Metal app.
- **`v0.2.0`** *(next, shaped by photo-editor agent interview)* — Drop-in `darktable-cli` compatibility + agent-native JSON inspect/edit & `.xmp` writer.
- **`v0.3.0`** — Complete modern scene-referred + geometry/lens IOP suite on Metal 4 with exact `ΔE2000 ≤ 0.1` parity across every module.
- **`v0.4.0`** — Full CLI + GUI Apple Neural Engine AI suite (SAM 2.1 promptable masking, RawNIND RAW denoise, NIND RGB denoise, RealPLKSR / MetalFX upscaling) with `.xmp` persistence.
- **`v0.7.2`** *(current)* — AI visual-quality field-test fixes: ISO-adaptive VST Bayer denoise (B13/B14), perceptual RGB denoise with bounded chroma detail (B15), scene-linear MetalFX upscale (B16), plus the Track 1a/1b studio + CLI contract fixes (B1-B12, F1, F5).
- **`v1.0.0`** — Complete native Apple Silicon replacement for darktable's image processing pipeline with zero legacy slow paths.
