# session-recap.md — living handoff capsule

Updated at the end of every merged package. It is the one file a new agent reads after `AGENTS.md`.

## Current state

- **Engine version:** `0.9.6` (unchanged in this package: `v0.9.6` is pinned, Wave 2 hardening lands on top).
- **Single source of truth:** `CMakeLists.txt` `project(blazingtable VERSION 0.9.6)` — mirrored in
  `src/core/version.h`, `README.md`, `skills/blazingtable/SKILL.md` and `Formula/blazingtable.rb`.
  `scripts/check_repo_parity.py` fails `make audit` when any of them drifts.
- **Branch/worktree for this package:** `feat/p16-warm-ai-shoot-and-polish` (Wave 1 of
  `p16-warm-ai-shoot-and-polish`).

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

## How this package was verified

- `make build`, `make audit` (0 forbidden links, 0 tracked paths, 0 legacy symbols, REPO_PARITY
  failures=0), `make check-fast`, `make test` — see the handoff JSON for the exact exit codes.
- Real Apple M4 multi-photo cold-vs-warm benchmark on read-only Sony A7 II RAWs (5 frames, 2400 px,
  max 2 concurrent renders) with per-stage `load_ms` vs `infer_ms` roofline, `0 LSB` / `IoU 1.0`
  parity and bounded peak RSS: `warm-ai-benchmark.md` in the shared work dir.

## Outstanding P16 issues

- `ai.prewarm` currently suppresses missing-model errors; it must return a typed failure.
- The residency budget uses bundle-file sizes as an estimate, not measured CoreML allocations;
  a model larger than the cap can remain over budget after its lease is released. Idle TTL is
  reaped on status/miss, not necessarily before a warm hit. These limits need hardening.
- An EXIF 1/3/6/8 AI-mask alignment oracle is still needed; the fast oracle only covers pixels.
- Gate exit codes must be captured for the final tree; the earlier full-test process lacked an exit-code record.

## Open follow-ups (not in this package)

- Sony A7 V `ARW 6.0` unpack (queued until the external disk is mounted).
- Splitting `studio_kernel.mm` / `PipeDocument.swift`, and the `Prototypes/` rename.
- `batch` still has no per-photo AI-mask CLI flag (masks arrive through `<input>.btgrade`).
