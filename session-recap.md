# session-recap.md — living handoff capsule

Updated at the end of every merged package. It is the one file a new agent reads after `AGENTS.md`.

## Current state

- **Engine version:** `0.9.6` (P0/P1 hardening + CI/packaging/agent-repo overhaul).
- **Single source of truth:** `CMakeLists.txt` `project(blazingtable VERSION 0.9.6)` — mirrored in
  `src/core/version.h`, `README.md`, `skills/blazingtable/SKILL.md` and `Formula/blazingtable.rb`.
  `scripts/check_repo_parity.py` fails `make audit` when any of them drifts.
- **Branch/worktree for this package:** `feat/p15-p0-p1-overhaul` (Wave 1 of `p15-p0-p1-overhaul`).

## What v0.9.6 changed

1. **FP safety (`-ffast-math` removed).** `CMakeLists.txt` compiles host TUs with `-fno-fast-math`, so
   `std::isfinite()` guards in `src/studio/studio_kernel.mm`, `src/metal/metal_engine.mm`,
   `src/silicon/media_export.mm` and `src/core/module_catalog.cpp` are real instructions again
   (verified in LLVM IR: `@llvm.is.fpclass` present, absent under `-ffast-math`).
   `src/core/dng_color.cpp`, `src/core/camera_profiles.cpp`, `src/core/lut_loader.cpp` and
   `src/silicon/neural_denoise_sr.mm` additionally pin `-fno-fast-math` per file.
   `src/core/lut_loader.cpp` now rejects NaN/Inf `.cube` entries and DOMAIN bounds.
2. **`batch --parallel >= 2` honours `ai_upscale`.** `MetalEngine::execute()` no longer refuses the
   RealPLKSR 2x/4x stage when the caller supplies `custom_out_buf`, and
   `expected_export_geometry()` in `src/cli/batch_cli.mm` sizes the ring slot with `ai_upscale.scale`.
   Serial and parallel export now match in dimensions and pixels; missing weights fail loudly
   (`[MODEL_NOT_INSTALLED]`, exit `4`) on both paths.
3. **Binary privacy + install.** `src/silicon/model_manager.mm` resolves `convert_v090_models.py`
   from the executable/install share path (no `__FILE__`), `CMakeLists.txt` installs that script
   into `share/blazingtable`, stops installing a second `bin/blazingtable-app`, and passes the
   keg-only `jpeg-turbo` lib dir to `swiftc`. `strings build/blazingtable` carries no workstation
   path and is gated by `scripts/check_repo_parity.py`.
4. **Schema/CLI/daemon consistency.** `source.backend` enum is `libraw | ciraw | imageio-rgb`
   everywhere (`btgrade_codec.cpp`, `module_catalog.cpp`, `raw_loader.h`, ops reference doc).
   `cull` and `models --json` run under `StdoutJsonGuard`; the warm-session `hdr_headroom` parses as
   a float instead of truncating to int.
5. **Gates, CI, packaging, docs.** `scripts/check_repo_parity.py` is wired into `make audit`;
   `bench/edit_contract.py` and `tests/test_v093_field_polish.py` are wired into the Makefile;
   `tests/test_v093_field_polish.py` / `tests/test_v095_silicon_leap.py` assert version parity
   against `CMakeLists.txt` instead of hardcoding a release literal; `make check-fast` is the new
   CI-safe gate; `.github/workflows/ci.yml` added, `release.yml` repaired; `Formula/blazingtable.rb`
   and `install.sh` follow the single `blazingtable` binary; `LICENSE` is the full GPL-3.0 text.

## How this package was verified

- `make build` (exit 0), `make audit` (0 forbidden links, 0 tracked paths, 0 legacy symbols,
  REPO_PARITY failures=0), `make check-fast` (exit 0: 8 CI-safe suites + C++ studio proofs +
  bench-smoke), `make test` (exit 0: 25 suites, 0 FAIL lines), and a clean install prefix check
  (`cmake --install build --prefix /tmp/...` gives one `bin/blazingtable` + `share/blazingtable/`).
- `tests/test_p15_hardening.py` (23 checks) covers NaN/Inf `.cube` rejection, the LLVM-IR proof
  (`@llvm.is.fpclass` = 5 instructions with `-fno-fast-math`, 0 with `-ffast-math`), the canonical
  backend enum vs emitted grades, strict JSON on `cull`/`models --json`, and warm-vs-cold byte
  parity at `--hdr-headroom 2.5`.
- `tests/test_p15_batch_ai_upscale.py` (28 checks) proves `batch --parallel 1` and `--parallel 2`
  export identical 2x/4x pixels and fail loudly with `[MODEL_NOT_INSTALLED]` (exit 4, no output)
  when weights are absent. Failing-before check: with `custom_out_buf == nil` restored in
  `metal_engine.mm` the same suite reports 12 failures, including `missing_models_p2_exit4: rc=0`
  with un-upscaled files on disk.

## Open follow-ups (not in this package)

- `Formula/blazingtable.rb` has no `sha256` yet: the v0.9.6 tag archive digest cannot exist before
  the tag does. `release.yml` prints it (and warns) on the first tag run — paste it into the formula.
- CoreML tiled-inference oracles, forced `ByteBudget` overflow test, EXIF rotation oracle (see the
  2026-12-18 audit §3.1.6), splitting `studio_kernel.mm` / `PipeDocument.swift`, and `Prototypes/`
  rename remain planned waves.
