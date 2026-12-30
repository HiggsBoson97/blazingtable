# Changelog

All notable changes to Blazingtable are recorded here. Entries cover only merged pull requests, so
every line traces to a commit on the release branch.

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
