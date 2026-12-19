# session-recap.md — living handoff capsule

Updated at the end of every merged package. It is the one file a new agent reads after `AGENTS.md`.

## Current state

- **Engine version:** `0.9.6` (unchanged in this package: `v0.9.6` is pinned, Wave 2 hardening lands on top).
- **Single source of truth:** `CMakeLists.txt` `project(blazingtable VERSION 0.9.6)` — mirrored in
  `src/core/version.h`, `README.md`, `skills/blazingtable/SKILL.md` and `Formula/blazingtable.rb`.
  `scripts/check_repo_parity.py` fails `make audit` when any of them drifts.
- **Branch/worktree for this package:** `feat/p17-ai-quant-and-overlap` (`p17-ai-quant-and-overlap`, built on `d037535`).

## What this package changed (on top of `v0.9.6`)

1. **Persistent Warm-AI Shoot Session Mode.** `src/silicon/ai_residency.*` is now the ONE owner of
   every resident CoreML `MLModel*` (`Ansel`, `SCUNet`, `RealPLKSR` 2x/4x, `SAM 3.1`
   ImageEncoder/TextEncoder/Detector, `BiRefNet v2`). `NeuralDenoiseSrEngine` and `Sam31MaskEngine`
   borrow a lease per inference call instead of keeping opaque process-wide maps; a lease pins the
   model against eviction, and the cache is bounded by `--ai-cache-mb` (default 2048 MiB, LRU
   eviction of the coldest idle model) plus an idle TTL `--ai-idle-sec` (default 600 s, 0 = never),
   with live RSS (`mach_task_basic_info`). `CoreMlProcessLock` and
   `MLComputeUnitsCPUAndGPU` for SAM/BiRefNet are unchanged, and missing weights still fail loud
   with `[MODEL_NOT_INSTALLED]` (exit `4`).
2. **One unified surface, no second CLI.** `blazingtable agent` / `StudioKernel` gained
   `ai.cache_status`, `ai.prewarm` and `ai.evict` (registered in `studio_methods_json()` so
   `agent --describe` is the authority) plus `--ai-cache-mb` / `--ai-idle-sec`.
   `blazingtable batch` prewarms the shoot's CoreML models once (overlapped with Metal init) through
   the shared `bt::cli::AiPrewarmPlan` (`src/cli/main.mm`, the same helper `render` uses), keeps
   them warm across frames, reports `ai_cache` in `--json`, and accepts `--budget-mb N` to force
   the decode/export `ByteBudget` cap. `render` (incl. multi-input and `--session`),
   `batch`, `agent` and the legacy `src/core/daemon.mm` warm session all share the one controller;
   `render --log-json`, the daemon response, the RPC `render`/`doc.inspect` results and
   `batch --json` embed the same `ai_cache` telemetry. The render `ai` block also splits mask time
   into `mask_image_encoder_ms` / `mask_prompt_ms` / `mask_birefnet_ms`.
3. **Wave 2 hygiene.** `src/core/time_util.h` (`bt::now_ms()`) replaces the nine duplicated
   `now_ms` / `now_ms_d` / `now_ms_s` / `now_ms_local` copies. `Formula/blazingtable.rb` pins
   the `v0.9.6` tarball `sha256 9369c15a…83bb`.
4. **Wave 2 behavioral oracles** (wired into the Makefile, so `check_repo_parity.py` sees 0 orphans):
   `tests/test_p16_wave2_oracles.py` (CI-safe: EXIF 1/3/6/8 upright placement + exact rotation
   permutations, forced `batch --parallel 2 --budget-mb 2` throttle/drain with byte-identical
   outputs, strict JSON + contract exit codes under `BLAZINGTABLE_MODELS=<empty>` for
   render/batch/agent/cull/models, PNG16 `iCCP`+`eXIf` on flat and noisy exports),
   `tests/test_p16_warm_ai.py` (CI-safe: `ai.*` method catalogue, `--ai-cache-mb`/`--ai-idle-sec`
   validation, typed JSON-RPC errors, `ai_cache` telemetry in `render`/`batch`),
   `tests/test_p16_warm_ai_coreml.py` (CoreML: frame-2..N zero reloads + cache hits, cold-vs-warm
   `0 LSB` pixels and `IoU 1.0` masks, forced LRU eviction under a 200 MiB cap with byte-identical
   pixels, idle-TTL eviction and clean reload, `batch` prewarm parity),
   `tests/test_p16_tile_seams.py` (CoreML: SCUNet 256 px and RealPLKSR 2x/4x 512 px tile-seam
   curvature oracle + cold-vs-warm `0 LSB`).

## Wave 2 hardening and verification

- Typed fail-loud prewarm errors and open-document prewarm merge; idle TTL is reaped on warm hits and over-budget models are evicted after lease release. EXIF 1/3/6/8 AI-mask alignment oracle reports IoU 1.000000.
- Apple M4, five 2400 px Sony A7 II RAW frames: cold CLI median [range] versus warm agent frames 2–5 end-to-end / render-only ms: Ansel 1467.1 [1457.6, 1483.3] versus 1447.4 [1439.7, 1504.9] / 1400.1 [1397.1, 1461.9]; SAM 3210.3 [3163.7, 3988.7] versus 2731.6 [2729.8, 2743.0] / 2689.0 [2687.1, 2695.4]. Batch amortized 1401.96 / 2776.92 ms per photo.
- Post-close RSS MiB over frames: Ansel 1102.0, 1108.3, 1110.3, 1114.8, 1117.8; SAM 1561.1, 1621.2, 1625.6, 1628.0, 1629.8. Growth slows but five samples do not prove a plateau. Pixel comparisons 5/5 identical for each warm arm, masks 5/5 identical (0 LSB, IoU 1.0).
- Cold median load versus agent median inference: Ansel 30.1 vs 1280.8 ms; SAM 318.9 vs 2605.4 ms. Inference limits wall-clock gains despite no additional loads on frames 2–5. Resident bytes estimate bundle sizes, not CoreML allocation. Benchmark details and final gate results belong in the shared handoff.

## `p17-ai-quant-and-overlap` (Track A ceiling + Track B heterogeneous overlap)

1. **Track A CoreML quantization ceiling (no model weights changed).** Probed 54 variants across all 5 production CoreML models (`ansel_raw_denoise`, `scunet_rgb_denoise`, `birefnet_v2`, `realplksr_2x`, `SAM3.1_ImageEncoder_FP16`) on Apple M4: `0/5 KEEP`, FP16 retained everywhere. `SAM3.1_ImageEncoder_FP16` is compute-bound on M4 GPU (100% GPU, 1,592/1,592 ops; 3.3× smaller INT4 weights cut latency only 2.3%); INT8/INT4 on `ALL` bounced 128 `linear` ops to GPU (0.58–0.59× ping-pong); `realplksr_2x` `ALL` cleared speed (1.12×) but failed quality (`KILL_QUALITY`, min PSNR 40.90 dB, max p99 ΔE 8.17).
2. **`CoreMlProcessLock` narrowed to load / compile / evict / destroy.** Verified every `modelWithContentsOfURL`, `CFBridgingRetain`, and `CFBridgingRelease` in `src/` lives inside `src/silicon/ai_residency.mm`. Removed outer `CoreMlProcessLock` around warm inference in `src/metal/metal_engine.mm`, `src/silicon/neural_denoise_sr.mm`, and `src/silicon/sam31_mask_engine.mm` (`ensure_loaded` + `compute_mask_internal`, eliminating a latent lock-order inversion) and updated lock comments in `src/silicon/coreml_guard.h` and `src/silicon/ai_residency.{h,mm}`.
3. **Decoupled 4-stage heterogeneous batch pipeline (`src/cli/batch_cli.mm`, `parallel > 1`).** Starts Stage 1 CPU LibRaw decode before waiting on CoreML prewarm. When any job needs `ai_raw_denoise` (strength > 0, blend > 0, no `hotpixels`), spawns one dedicated Stage 2a ANE lane (concurrency=1) running Ansel in parallel with Stage 2b GPU Metal + SAM 3.1 / SCUNet / RealPLKSR and Stage 3 export. Pure Metal and non-Ansel batches stay on the untouched 2-lane path with zero overhead. Stage 2a mirrors `rawprepare.override_levels`, adjusts `dec_budget` in place without calling `acquire`, passes a local `raw_denoise.enabled = false` copy to Stage 2b, and fails loudly with exit `4` / `[MODEL_NOT_INSTALLED]` on missing weights.
4. **`mask_prompt_ms` telemetry fix (`src/silicon/sam31_mask_engine.mm`).** Reset `t_prompt0 = now_ms()` after `ensure_birefnet_locked(...)` returns in `subject`/`background`, `hair`, and `clothes`, eliminating BiRefNet double-counting (on `_DSC0003.ARW` `subject`, `sum - mask_ms` went from `+358.7 ms` to `-61.8 ms`; `hair`: `-60.9 ms`).
5. **Behavioral CoreML oracle suite (`tests/test_p17_heterogeneous_overlap.py`, wired in `Makefile` `PY_SUITES_AI`).** 22/22 checks pass on synthetic DNGs (max 2 concurrent renders): W4/W5/mixed+`hotpixels`/`--budget-mb 2` 0-LSB parity (`p=1` vs `p=2`), `ai_cache.loads` parity, fail-loud exit `4` / `[MODEL_NOT_INSTALLED]` on Stage 2a, honest `mask_prompt_ms` telemetry, and 2-process lock-free warm inference safety.
6. **Apple M4 A/B (5 Sony A7 II RAW frames, 2400 px PNG16, warm `r2`):**
   - W1 `pure_metal_png16`: `293.9 → 205.1 ms` (`1.433×`, RSS `418.1 MB`, `0 LSB`)
   - W2 `ansel_png16`: `7,011.8 → 6,786.4 ms` (`1.033×`, RSS `1,361.0 MB`, `0 LSB`)
   - W3 `sam_subject_png16`: `12,847.3 → 12,804.5 ms` (`1.003×`, RSS `2,118.5 MB`, `0 LSB`)
   - W4 `ansel_plus_sam_subject_png16`: `19,717.9 → 14,819.4 ms` (**`1.331×`** vs `p=1`, `1.313×` vs pre-fix `p=2` `19,452.7 ms`, RSS `2,850.1 MB`, `0 LSB`)
   - W5 `ansel_plus_scunet_png16`: `67,438.6 → 63,177.9 ms` (**`1.067×`** vs `p=1`, `1.059×` vs pre-fix `p=2` `66,927.0 ms`, RSS `1,656.6 MB`, `0 LSB`)

## Open follow-ups (not in this package)

- Sony A7 V `ARW 6.0` unpack (queued until the external disk is mounted).
- Splitting `studio_kernel.mm` / `PipeDocument.swift`, and the `Prototypes/` rename.
- `batch` still has no per-photo AI-mask CLI flag (masks arrive through `<input>.btgrade`).
