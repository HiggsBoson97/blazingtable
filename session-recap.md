# session-recap.md — living handoff capsule

Updated at the end of every merged package. It is the one file a new agent reads after `AGENTS.md`.

## Current state

- **Engine version:** `0.9.6` (pinned, unchanged on top of `v0.9.6` / `p16` Warm-AI baseline).
- **Single source of truth:** `CMakeLists.txt` `project(blazingtable VERSION 0.9.6)` — mirrored in
  `src/core/version.h`, `README.md`, `skills/blazingtable/SKILL.md` and `Formula/blazingtable.rb`.
  `scripts/check_repo_parity.py` fails `make audit` when any of them drifts.
- **Branch/worktree for this package:** `feat/p17-ai-quant-and-overlap` (`p17-ai-quant-and-overlap`, built on `d037535`).
  P18 is split across the sibling worktrees `feat/p18-track-a-retouch`, `feat/p18-track-b-color-engine`
  and `feat/p18-track-c-scopes-softproof` (all based on `main @ dd7aac1`).

## What this package changed (p18-track-c-scopes-softproof — P18 Track C)

1. **Real-time Metal-computed Pro Scopes, zero CPU pixel readback.** New
   `src/metal/scopes_fp32.metal` (compiled to `scopes_fp32.air`, linked into
   `spatial_kernels.metallib`): `clear_pro_scopes_f4`, `compute_pro_scopes_f4` (per-pixel
   atomic scatter + strided metric accumulation), `render_pro_scopes_tex_f4` (256×256 RGBA8
   Vectorscope with Rec.709 CbCr scatter, outer circle, 75% R/Mg/B/Cy/G/Yl targets and the
   123° I-line skin axis; 256×128 Luma Waveform; 384×128 RGB Parade with IRE graticules).
   The existing 1024-bin histogram (`compute_scopes_f4`) is untouched. Uniforms live in
   `src/metal/gpu_uniforms.h` (layout-locked). `bt_studio_get_scope_texture` /
   `bt_studio_get_scope_metrics` (`studio_capi`) and `bt_get_scope_texture` /
   `bt_get_scope_metrics` (`bt_capi`) expose the borrowed textures (same `MTLDevice`, zero
   copy) plus 8 unified-memory metrics; `scopes.inspect` is the Studio JSON-RPC twin.
2. **Apple ColorSync ICC soft-proofing + out-of-gamut overlay.** New
   `src/silicon/icc_softproof.{h,mm}` builds a cached 33×33×33 RGBA32Float 3D LUT with
   `CGColorConversionInfoCreateFromList` + `vImageConvert_AnyToAny` (no lcms2, `-fno-fast-math`
   pinned): `.rgb` = target-profile encoded RGB, `.a` = round-trip gamut clip distance in
   linear Rec.2020. `softproof_colorout_{blit,pack16,pack8}_f4` apply it in Metal FP32 with an
   optional magenta/cyan hatched out-of-gamut overlay on the Studio drawable and on
   `blazingtable render --soft-proof <srgb|display-p3|adobe-rgb|rec2020|/path.icc> [--gamut-warning]`
   (reported as `"soft_proof"` in `--log-json`, loud exit on a bad/unreadable .icc). View state
   is display-only: `ViewOptions` gained `gamut_warning` + `soft_proof_icc_path` (appended at
   the end of `bt_studio_view_opts_c`), never touching commit hashes or master pixels.
3. **Native SwiftUI + MetalKit live scopes and soft-proof UI.** New
   `src/app/Theme/ProScopesView.swift` (`ProScopeMode` Hist | Vector | Wave | Parade,
   `ProScopeMTKView` blitting the borrowed GPU scope texture through CoreImage on the shared
   device at 120 Hz, `SoftProofControlsView` with sRGB / Display P3 / AdobeRGB / Rec.2020 /
   Custom .icc… via `NSOpenPanel` and the gamut warning toggle), wired into `PipeDocument`,
   `StudioKernelClient` (`StudioScopeMetrics`), `FocusIntentPrototype` and
   `VelocityShootPrototype`; the app still builds under Swift 6 with zero warnings.
4. **Behavioral proof + 120 Hz zero-stall benchmark.** `tests/test_p18_track_c_scopes_softproof.py`
   (wired into `Makefile` `PY_SUITES_FAST`): 65 checks green — skin patch on the I-line
   (hue 125.5° vs 123°, 100% skin-line), red/green/blue at 102.9°/229.7°/352.9°, populated
   GPU scope textures, ramp luma 0..1 with p50 0.494, wide-gamut sRGB proof 100% out-of-gamut /
   Rec.2020 0%, system ColorSync `.icc` transform, invalid ICC loud failure, ViewOptions never
   mutating `pixels_sha256`/commit, and `render_to_drawable` at 2560×1440 with Vectorscope +
   Waveform + Parade + ICC soft proof + gamut warning active: **p50 4.90 ms** on a synthetic
   4K DNG and **p50 2.04 ms** on a real 24 MP Sony A7 II `.ARW` (budget 8.33 ms, Apple M4).

## What this package changed (p17-ai-quant-and-overlap)

1. **Track A CoreML quantization ceiling (no model weights changed).** Probed 54 variants across all
   5 production CoreML models (`ansel_raw_denoise`, `scunet_rgb_denoise`, `birefnet_v2`,
   `realplksr_2x`, `SAM3.1_ImageEncoder_FP16`) on Apple M4: `0/5 KEEP`, FP16 retained everywhere.
   `SAM3.1_ImageEncoder_FP16` is GPU compute-bound (1,592/1,592 ops; 3.3× smaller INT4 weights cut
   latency only 2.3%); INT8/INT4 on `ALL` bounced 128 `linear` ops to GPU (0.58–0.59× ping-pong);
   `realplksr_2x` `ALL` cleared speed (1.12×) but failed quality (`KILL_QUALITY`, min PSNR 40.90 dB,
   max p99 ΔE 8.17).
2. **`CoreMlProcessLock` narrowed to load / compile / evict / destroy.** Verified every
   `modelWithContentsOfURL`, `CFBridgingRetain`, and `CFBridgingRelease` in `src/` lives inside
   `src/silicon/ai_residency.mm`. Removed warm-inference locks in `src/metal/metal_engine.mm`,
   `src/silicon/neural_denoise_sr.mm`, and `src/silicon/sam31_mask_engine.mm` (`ensure_loaded` +
   `compute_mask_internal`, fixing a latent lock-order inversion) and updated lock comments in
   `src/silicon/coreml_guard.h` and `src/silicon/ai_residency.{h,mm}`. `MLComputeUnitsCPUAndGPU`
   for SAM/BiRefNet remains unchanged.
3. **Decoupled 4-stage heterogeneous batch pipeline (`src/cli/batch_cli.mm`, `parallel > 1`).**
   Starts Stage 1 CPU LibRaw decode before waiting on CoreML prewarm. When any job needs
   `ai_raw_denoise` (strength > 0, blend > 0, no `hotpixels`), spawns one dedicated Stage 2a ANE
   lane (concurrency=1) running Ansel concurrently with Stage 2b GPU Metal + SAM 3.1/SCUNet/RealPLKSR
   and Stage 3 export. Pure Metal and non-Ansel batches stay untouched on the 2-lane path. Stage 2a
   mirrors `rawprepare.override_levels`, adjusts `dec_budget` in place without calling `acquire`,
   passes a local `raw_denoise.enabled = false` copy to Stage 2b, and fails loudly with exit `4` /
   `[MODEL_NOT_INSTALLED]` on missing weights.
4. **`mask_prompt_ms` telemetry fix (`src/silicon/sam31_mask_engine.mm`).** Reset
   `t_prompt0 = now_ms()` after `ensure_birefnet_locked(...)` returns in `subject`/`background`,
   `hair`, and `clothes`, eliminating BiRefNet double-counting (on `_DSC0003.ARW` `subject`,
   `sum - mask_ms` went from `+358.7 ms` to `-61.8 ms`; `hair`: `-60.9 ms`).
5. **Behavioral CoreML oracle suite (`tests/test_p17_heterogeneous_overlap.py`, wired in `Makefile`
   `PY_SUITES_AI`).** 22/22 pass on synthetic DNGs (max 2 concurrent renders): W4/W5/mixed+`hotpixels`/
   `--budget-mb 2` 0-LSB parity (`p=1` vs `p=2`), `ai_cache.loads` parity, fail-loud exit `4` /
   `[MODEL_NOT_INSTALLED]` on Stage 2a, honest `mask_prompt_ms` telemetry, and 2-process lock-free
   warm inference safety.
6. **Apple M4 A/B (5 Sony A7 II RAW frames, 2400 px PNG16, warm `r2`):**

   | Workload | `p=1` (ms) | `p=2` (ms) | Speedup vs `p=1` | Speedup vs pre-fix `p=2` | Peak RSS | Parity |
   |---|---:|---:|---:|---:|---:|---|
   | W1 `pure_metal_png16` | 293.9 | 205.1 | `1.433×` | — | 418.1 MB | `0 LSB` |
   | W2 `ansel_png16` | 7,011.8 | 6,786.4 | `1.033×` | — | 1,361.0 MB | `0 LSB` |
   | W3 `sam_subject_png16` | 12,847.3 | 12,804.5 | `1.003×` | — | 2,118.5 MB | `0 LSB` |
   | W4 `ansel_plus_sam_subject_png16` | 19,717.9 | 14,819.4 | **`1.331×`** | `1.313×` (19,452.7 ms) | 2,850.1 MB | `0 LSB` |
   | W5 `ansel_plus_scunet_png16` | 67,438.6 | 63,177.9 | **`1.067×`** | `1.059×` (66,927.0 ms) | 1,656.6 MB | `0 LSB` |

## Prior baseline on v0.9.6 (p16 Warm-AI Shoot Mode)

- Established `src/silicon/ai_residency.*` as the ONE owner of resident CoreML `MLModel*` leases
  (LRU `--ai-cache-mb` default 2048 MiB, idle TTL `--ai-idle-sec` default 600 s, live RSS via
  `mach_task_basic_info`); `MLComputeUnitsCPUAndGPU` for SAM/BiRefNet and fail-loud
  `[MODEL_NOT_INSTALLED]` (exit `4`) are retained, while `CoreMlProcessLock` is now narrowed by
  `p17` above.
- Unified `ai.cache_status`, `ai.prewarm`, and `ai.evict` RPCs (`studio_methods_json()`),
  `batch` prewarm via shared `bt::cli::AiPrewarmPlan` + `--budget-mb`, `ai_cache` telemetry across
  `render`/`batch`/`agent`/`daemon`, split mask timings
  (`mask_image_encoder_ms` / `mask_prompt_ms` / `mask_birefnet_ms`), `src/core/time_util.h`
  (`bt::now_ms()`), and the `v0.9.6` `Formula/blazingtable.rb` pin (`sha256 9369c15a…83bb`).
- Added the 4 `test_p16_*` suites (`test_p16_wave2_oracles.py`, `test_p16_warm_ai.py`,
  `test_p16_warm_ai_coreml.py`, `test_p16_tile_seams.py`). Wave 2 verification on Apple M4
  (5× 2400 px Sony A7 II RAWs): EXIF 1/3/6/8 mask IoU `1.000000`, warm agent frames 2–5
  end-to-end / render-only medians Ansel `1447.4 / 1400.1 ms` (cold `1467.1 ms`) and SAM
  `2731.6 / 2689.0 ms` (cold `3210.3 ms`), 5/5 `0 LSB` / `IoU 1.0`.

## Open follow-ups (not in this package)

- Sony A7 V `ARW 6.0` unpack (queued until the external disk is mounted).
- Splitting `studio_kernel.mm` / `PipeDocument.swift`, and the `Prototypes/` rename.
- `batch` still has no per-photo AI-mask CLI flag (masks arrive through `<input>.btgrade`).
