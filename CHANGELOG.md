# Changelog

All notable changes to Blazingtable are recorded here. Entries cover only merged pull requests, so
every line traces to a commit on the release branch.

## v0.9.9 — 2026-12-31

The release wraps the 5 merged PRs since `v0.9.8` — `P30` through `P33`: cross-platform `%SOL` on
Apple M4 Metal 4 and AMD CLI ROCm/HIP `gfx1103`, the canonical Jev wire format, and the clean
decisional state packet.

### Added and changed

- **P30 — cross-platform `%SOL` optimization on M4 Metal 4 and `gfx1103` HIP** (`448e5e2`, PR #92):
  M4 folds identity / EXIF 5-6 full-res transposes into `denoise_dual_sram_f4` and submits the
  sensor-only command buffer before blocking CoreML ANE inference (`full_res_fused`
  `42.57 -> 35.86 ms`, `torture` `82.19 -> 74.69 ms`, ANE overlap `serial_delta`
  `1.3–13.98 ms`); HIP removes every `.hsaco` register spill and private segment across **87/87**
  kernels (`TOTAL_SPILLS=0`, `priv=0 B`), adds dedicated `copy_stream` SDMA staging and a fused
  pointwise segment (24.0 MP `t24.dng` 9-op chain `1.55×–1.82×` faster).
- **P31 — `catherine` `gfx1103` VRAM scopes, LDS pack+scopes fusion and spatial `%SOL`**
  (`a2e811b`, PR #95): splits the scopes histogram into VRAM + pinned host (the `84.3×`
  coherent-host `atomicAdd` stall goes, `859.83 -> 10.20 ms`), fuses `compute_scopes_f4` into
  `fused_pointwise_pack8/16` (`14.49 ms` vs `24.22 ms` for the pair, `diff_bins=0`), and mirrors
  the fused `bilat` LDS ring (`78.49 -> 37.43 ms`, `2.10×`, bit-exact). On 24.0 MP `t24.dng`:
  `bare` `418.69 -> 97.81 ms` (`4.28×`), `bilat` `3.50×`, `spatial` `2.84×`, 9-op chain `2.33×`.
- **P32-1 — canonical Jev `"assets"` wire format, fail-loud blind-answer guard and keeper EV parity**
  (`b3b4f2a`, PR #97): `jev_request_json` emits the typed `"assets"` map the engine, helper and
  oracle actually read, and a response whose `engine_metrics.multimodal` is explicitly `false` for
  an image request is rejected instead of answering blind.
- **P32-2 — clean decisional state packet** (`a124e1a`, PR #99): strips the uncalibrated telemetry
  anchors (`raw_sharpness`, `focus_sharpness`, `mean_luma`, `iso`) from `decisional_state_json`
  in both callers (`356` live text tokens, `-22.9 %`); `d1-2B@catherine` reaches calibrated culling
  (`policy_summary` `9 / 82 / 9 / 71`, was `0 / 77 / 23 / 77`), while local M4 Q8
  `hs-decide-1-flash` stays the offline default.
- **P33 — M4 Metal 4 fused `pack+scopes`, `catherine` `gfx1103` spatial `%SOL` and HIP
  `toneequal` parity fix** (`22bfdca`, PR #104): the M4 fused pointwise passes accumulate the
  1024-bin scopes histogram (`9 -> 7` preview / `5 -> 1` export dispatches, `diff_bins=0`, output
  pixels identical); `catherine` gains packed two-plane `lens_radial` (`68.2 -> 51.9 ms`), the
  six-plane `bilat` LDS ring (`36.4 -> 32.7 ms`) and a `float4` LDS sliding-window RCD LPF
  (`27.3 -> 25.7 ms`); `toneequal_filter_q4_v` writes the map scalar directly, so all 6 workloads
  hold `ΔE2000 p50=p95=p99=0.000000` between M4 Metal 4 and `catherine` `gfx1103`.

### Version parity

The engine version is bumped to `0.9.9` across `CMakeLists.txt`, `src/core/version.h`,
`README.md`, `skills/blazingtable/SKILL.md` and `Formula/blazingtable.rb` (the tag archive URL
moves to `v0.9.9.tar.gz` and the `sha256` line is dropped here for the follow-up commit right after
the `v0.9.9` tag is cut).

## v0.9.8 — 2026-12-30

The release wraps the 5 merged PRs since `v0.9.7` plus the P23 stress-probe fix bundled in this
release PR.

### Added and changed

- **P28-A — pluggable `DecisionBackend` (`local` + BYOK TypeSafe Jev)** (`0dd1c98`, PR #61).
- **P28-B — AMD CLI ROCm/HIP `gfx1103` backend and cross-SoC parity** (`d2c5a1f`, PR #72).
- **P29-A — separable 25-tap bilateral, compact `shoot.cull` prompt, zero-copy LibRaw plane and
  bounded SSD read-ahead** (`9295fbe`, PR #76).
- **P29-B — Q4 `shoot.cull` eval (`KEEP Q8 DEFAULT`) and CLI `cull --decisional` through
  `make_decision_backend()`** (`3f4bddc`, PR #79).
- **P29-C — fused tiled 24 MP `bilat`, HIP stream-slot/stats and Linux `no_prefetch` cleanup**
  (`e55bfb0`, PR #82).

### Stability

- **P23 engine-lock stress probe** — lease lifecycle churn against `infer()`/`batch_infer()` in
  `tests/test_p23_batch_and_engine_lock.py` with strict attempt-answer checks (closes #83,
  `20/20` consecutive runs and `5/5` under full CPU load).

### Version parity

The engine version is bumped to `0.9.8` across `CMakeLists.txt`, `src/core/version.h`,
`README.md`, `skills/blazingtable/SKILL.md` and `Formula/blazingtable.rb`.

## v0.9.7 — 2026-12-29

The release wraps the 13 merged PRs since `v0.9.6`.

### Added and changed

- **P16 — persistent warm-AI shoot residency and Wave 2 oracles** (`d037535`, PR #19).
- **P17 — heterogeneous ANE||GPU overlap and narrowed CoreML lock** (`dd7aac1`, PR #20).
- **P18 — pro retouch, programmable color engine, live GPU scopes and ICC soft-proof**
  (`c6bde99`, PR #21).
- **Smart adaptive CI — 3-tier gate and a diff-level comment gate** (`6b74a24`, PR #22).
- **P19 — pre-ingest `.btcache` feature cache, compiled layer DAG and inverse grading**
  (`d066649`, PR #23).
- **P20 — full-codebase audit, subtraction, FSM hardening and Apple Silicon M4 wins**
  (`8893295`, PR #24).
- **P21 — decisional engine (`hs-decide-1-flash` MLX Q8), AI culling, Survey Mode, crop/styles
  and `.XMP` sidecars** (`61024eb`, PR #25).
- **P22 — warm decisional residency, MLX batching, live Survey wiring and async drawable safety**
  (`50eeff9`, PR #30).
- **P23 — one-command `hs-decide-1-flash` install, `batch_infer` RPC, app warm wiring and UI
  polish** (`6ce3019`, PR #35).
- **P24-A — P23 advisory hardening, live `hs-decide-1-flash` E2E fixes and Survey decisional
  wiring** (`6d0c05b`, PR #40).
- **P25-A — Survey reliability, scrub gate, Vision determinism and the 100-ARW soak**
  (`1d84d79`, PR #45).
- **P26-A — P25 advisory hardening and Survey control-bar polish** (`5c6f4f7`, PR #50).
- **P27-A — P26 advisory hardening and Triage drawer word-boundary wrap** (`7d25684`, PR #55).

### Version parity

The engine version is bumped to `0.9.7` across `CMakeLists.txt`, `src/core/version.h`,
`README.md`, `skills/blazingtable/SKILL.md` and `Formula/blazingtable.rb`.
