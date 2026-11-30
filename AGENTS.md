# AGENTS.md — Engineering & Release Guide for Blazingtable

This file is the authoritative contract for AI coding agents and photo-editing agents working on **Blazingtable**. Read this before making architectural changes, adding modules, or cutting releases.

---

## 1. Mission & Non-Negotiable Architecture

Blazingtable's goal is to **fully deprecate stock darktable** on Apple Silicon by making the **entire** modern RAW image processing + AI pipeline **100% Apple Silicon native** — zero hybrid slow paths, zero GTK/Cairo/X11/OpenGL/OpenCL/ONNX Runtime fallback islands.

### Architectural Decisions Locked In

1. **Stock Darktable Is Deprecated as a Runtime Dependency**:
   Blazingtable is the primary engine. All 4 AI capabilities (promptable SAM 2.1 object masking, RawNIND RAW denoise, NIND RGB denoise + DWT detail recovery, RealPLKSR / MetalFX upscaling) MUST be ported to run **100% natively inside Blazingtable** (Apple Neural Engine CoreML `MLProgram` + macOS Vision + Metal 4 over zero-copy `IOSurface`), with their outputs seamlessly integrated into the live pixelpipe and saved non-destructively in `.xmp`.
2. **Drop Deprecated Legacy Darktable Modules**:
   Any module explicitly discouraged/deprecated by modern darktable documentation (legacy display-referred modules such as `basecurve`, `filmic` v1–v3, `velvia`, `zone`, `shadhi`, `relight`, `bloom`, etc.) is **dropped** — do not waste effort porting them. Focus 100% on porting every modern scene-referred, geometry, lens, mask, and creative IOP to native Metal 4.
3. **Local Gitignored Reference Oracle (`.oracle/`)**:
   A local upstream darktable 5.7.0 checkout/build may be kept in `.oracle/` (strictly gitignored in `.gitignore`) for reading exact IOP math, struct layouts, and running `parity_check` — never committed to git.
4. **Declarative JSON Edit-Spec ↔ `.xmp` Compiler**:
   First-class bidirectional JSON ↔ `.xmp` compiler (`--edit-json`, `--dump-xmp-json`, `--validate`, `--print-schema`) shipped in `v0.2.0` — compiles exact binary darktable 5.6/5.7 structs, multi-instance `iop_order_list`, upright→sensor EXIF transforms, and opaque pass-through.

### Hard Invariants (Checked on Every Release)

1. **Zero Forbidden Libraries (`otool -L` Gate)**:
   Every compiled binary (`blazingtable-cli`, `blazingtable-batch`, `blazingtable-bench`, `Blazingtable.app/Contents/MacOS/Blazingtable`) MUST have **0** dynamic links to:
   `gtk`, `gdk`, `cairo`, `pango`, `glib`, `X11`, `OpenGL`, `OpenCL`, `onnx`, `lensfun`, `gphoto`, `flickcurl`, `colord`.
2. **Zero-Copy Unified Memory**:
   Sensor buffers and intermediate textures live in Apple Silicon Unified Memory (`MTLResourceStorageModeShared` / `IOSurface`). Never add redundant CPU↔GPU copies or CPU pixel-pipe islands.
3. **Universal RAW Support + Brand Fast Paths**:
   Every optimization MUST work universally across all RAW formats (`DNG`, `ARW`, `CR2`, `CR3`, `NEF`, `RAF`, `ORF`, `RW2`). Brand-specific fast paths (e.g., Sony ARW) are encouraged only as additive accelerations that fall back cleanly to the universal path.
4. **Exact Parity Bar (`ΔE2000 ≤ 0.1`, `PSNR ≥ 60 dB`)**:
   Whenever an IOP is marked "parity-verified", prove it against stock darktable CPU output using `build/parity_check` on both synthetic DNGs (`build/gen_torture_dng`) and real camera RAWs. Never claim parity on unverified approximations.
5. **Real A/B Performance Proof**:
   Every optimization claim must be measured before and after on the same workload and hardware, reporting both wins and any regressions (including peak RSS).
6. **Side-by-Side Isolation**:
   Blazingtable MUST NEVER mutate `/Applications/darktable.app`, `~/.config/darktable`, `~/.cache/darktable`, or darktable's SQLite databases.
7. **Privacy & Repository Hygiene**:
   NEVER commit personal RAW files, user directories, `/Volumes/...` paths, `/Users/...` paths, `.oracle/`, or generated binary artifacts (`.dng`, `.png`, `.jpg`, `.heic`, `.tiff`). Sanitize all benchmark JSONs before committing. Use GitHub noreply commit emails.

---

## 2. Mandatory Release Versioning Policy

> **Every improvement package MUST ship as its own semantic release version.**

Do NOT accumulate multiple unrelated improvement packages on an unversioned `main` branch. For every cohesive improvement package (for example: drop-in `darktable-cli` parity, a batch of newly ported native Metal IOPs, CLI AI masking, CLI AI RawNIND denoising, or XMP write-back):

1. Bump the semantic version (`v0.X.0` for new capability packages, `v0.X.Y` for parity/bug fixes, `v1.0.0` once the full native pipeline replaces stock darktable).
2. Update `README.md` (`What Ships` + `Explicit Limitations & Known Gaps` + verified benchmark tables) so the docs never overclaim.
3. Run the full verification gate:
   - Clean CMake + Ninja build (`cmake --build build`)
   - `otool -L` forbidden-library check across all 4 binaries
   - `parity_check` on parity-verified IOPs
   - End-to-end CLI + bench smoke test
   - Privacy grep check (no local paths or user media)
4. Commit cleanly with scoped commit messages (`type(scope): subject`), create an annotated git tag (`git tag -a v0.X.0 -m "..."`), push both `main` and the tag, and publish a GitHub Release (`gh release create v0.X.0`) whose notes explicitly list:
   - **What Improved** (with real A/B benchmark numbers)
   - **What Was Verified** (exact commands, hardware, parity metrics)
   - **Remaining Limitations** (what is still missing or approximate)

---

## 3. Codebase Map

| Path | Responsibility |
|---|---|
| `src/core/types.h` | `PipeState`, module parameter structs, `MaskShape`, `RawImageInfo`, `PipeStats` |
| `src/core/raw_loader.{h,mm}` | Universal LibRaw decode into zero-copy page-aligned `MTLBuffer` + EXIF/camera matrix extraction |
| `src/core/xmp_parser.{h,cpp}` | Darktable 5.7 `.xmp` reader (`gzXX` zlib+base64 & hex binary params, `blendop_params`, `masks_history`) |
| `src/metal/spatial_kernels.metal` | Precompiled MSL kernels: 1-dispatch SRAM RCD, `half4` SRAM wavelet denoise, guided-filter toneequal, anisotropic diffuse, atrous, drawn masks |
| `src/metal/shader_fuser.{h,mm}` | Runtime MSL codegen & PSO cache fusing active point-wise IOP chains into 1 GPU dispatch |
| `src/metal/metal_engine.{h,mm}` | DAG scheduler, node-level dirty caching, dual-lane shared-queue execution, drawable/buffer output |
| `src/silicon/ane_engine.{h,mm}` | Apple Neural Engine inference (Vision / CoreML `MLProgram` over zero-copy `IOSurface`) |
| `src/silicon/media_export.{h,mm}` | Hardware Media Engine HEIC + NEON `libjpeg-turbo` JPEG + 16-bit PNG/TIFF export |
| `src/bridge/bt_capi.{h,mm}` | C ABI bridge between `libblazingtable_core.a` and Swift 6 |
| `src/cli/main.mm` | `blazingtable-cli` single-image CLI |
| `src/cli/batch_runner.mm` | `blazingtable-batch` 3-stage async pipelined batch runner |
| `src/cli/bench_slider.mm` | `blazingtable-bench` interactive scrub, roofline & export benchmark harness |
| `src/app/BlazingtableApp.swift` | Native SwiftUI + AppKit + `MTKView` macOS GUI |
| `docs/PHOTO_EDITOR_AGENT_INTERVIEW.md` | Specification interview for autonomous photo-editing agents |

---

## 4. Build & Quick Verification Commands

```bash
make            # Build all CLIs, Metal library, and Blazingtable.app
make test       # Run otool -L forbidden-library audit + 24 MP CLI & bench smoke test
make install    # Install CLIs + metallib into ~/.local (or PREFIX=/usr/local)
make install-app # Install /Applications/Blazingtable.app
make package    # Produce universal arm64 release tarball + SHA256 in dist/
```
