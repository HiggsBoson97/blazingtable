# session-recap.md — living handoff capsule

Updated at the end of every merged package. It is the one file a new agent reads after `AGENTS.md`.

## Current state

- **Engine version:** `0.9.9` (release prep on `issue-105` off `main @ 22bfdca`, bundling
  the 5 merged PRs since `v0.9.8`: `#92` `P30`, `#95` `P31`, `#97` `P32-1`, `#99` `P32-2` and
  `#104` `P33`).
- **Single source of truth:** `CMakeLists.txt` `project(blazingtable VERSION 0.9.9)` — mirrored in
  `src/core/version.h`, `README.md`, `skills/blazingtable/SKILL.md` and `Formula/blazingtable.rb`.
  `scripts/check_repo_parity.py` fails `make audit` when any of them drifts.
- **Branch/worktree for this package:** `issue-105` (`v0.9.9` release prep) — version parity
  `0.9.8 -> 0.9.9`, `CHANGELOG.md` `## v0.9.9 — 2026-12-31`, and the new `impossible/AGENTS.md`
  living-walls index. No git tag is cut on this branch.
- **Latest merged package:** `P33` (PR `#104`, `main @ 22bfdca`) — M4 Metal 4 fused `pack+scopes`
  (`9 -> 7` preview / `5 -> 1` export dispatches, `diff_bins=0`), `catherine` `gfx1103` spatial
  `%SOL` (`lens_radial` `68.2 -> 51.9 ms`, `bilat` `36.4 -> 32.7 ms`, `rcd` `27.3 -> 25.7 ms`)
  and the `toneequal_filter_q4_v` scalar map fix (`ΔE2000 p50=p95=p99=0.000000` across all 6
  workloads, M4 Metal 4 vs `catherine` `gfx1103`).
- **Earlier packages:** `P32` (`issue-96` + `issue-98`, `main @ a124e1a`), `integ-p31` (PR `#95`),
  `integ-p30` (PR `#92`), `integ-v098` (PR `#85` + PR `#88`), `integ-p29c`, `integ-p29a`,
  `integ-p29b`, `integ-p28b`, and `issue-60`.
- **Release status:** `v0.9.9` ready to tag once this release-prep PR merges; the Homebrew `sha256`
  pin follows the tag.

## v0.9.9 Release Prep (`issue-105`, base `main @ 22bfdca`)

- **Version parity `0.9.8 -> 0.9.9`:** `CMakeLists.txt`, `src/core/version.h`,
  `skills/blazingtable/SKILL.md`, `README.md` (engine-version line now summarizes `P30–P33`),
  `Formula/blazingtable.rb` (tag archive URL moved to `v0.9.9.tar.gz`; the `sha256` line is dropped
  here and pinned in the follow-up commit right after the `v0.9.9` tag is cut) and
  `tests/test_p28b_b6b_linux_cli.py` (probe-compile `-DBLAZINGTABLE_VERSION` literal only, no logic
  or tolerance touched).
- **`CHANGELOG.md`:** prepends `## v0.9.9 — 2026-12-31`, documenting only the 5 verified merged PRs
  since `v0.9.8` (`#92` `P30`, `#95` `P31`, `#97` `P32-1`, `#99` `P32-2`, `#104` `P33`).
- **New `impossible/AGENTS.md` living-walls index:** one row per closed wall with its trigger
  condition (today: `ane-full-hs-decide-1-flash.md` — re-open only when all four numbered conditions
  hold), the rules that keep this folder to walls (append, never delete the closing measurement; a
  wall never softens `[MODEL_NOT_INSTALLED]` exit `4`), and a pointer from the `AGENTS.md` folder
  map. `impossible/ane-full-hs-decide-1-flash.md` is untouched.
- **Verification:** `make build NATIVE=OFF`, `make package`, `make check-fast NATIVE=OFF` and
  `make audit` pass (71/71 `PY_SUITES_FAST` — the full Makefile list, 66 under `tests/` plus 5
  under `bench/` — `REPO_PARITY failures=0`, 0 forbidden libs, 0 tracked absolute paths,
  `bench-smoke` PASS: render 47.1 ms, replay 40.8 ms, scrub p50 2.23 ms, export 5.5 ms). The
  unpacked `dist/blazingtable-v0.9.9-macos-arm64.tar.gz` (`sha256 7ba36fa3…`) was checked in a
  clean temp directory with an empty `HOME`: `--version` and `version` = `0.9.9`,
  `otool -L` 0 forbidden libs on both the CLI and the app binary, 0 absolute local path strings,
  `models verify --model hs-decide-1-flash` exit `4` `[MODEL_NOT_INSTALLED]`, synthetic 800x600 DNG
  render exit `0` with `nan_count == 0` and `inf_count == 0`, and the render log `software` plus
  `agent --describe` both report `0.9.9`. `git grep "0\.9\.8"` now matches only the historical
  `CHANGELOG.md`/`session-recap.md` entries plus the v0.9.8 -> v0.9.9 transition prose.

## P33-4 HIP `toneequal_filter_q4_v` Scalar Map Parity (`issue-103`, base `main @ a124e1a`)

- **Root cause:** `toneequal_filter_q4_v` wrote `float4(lum_ev, ...)` while `hip_engine.cpp`
  ran a pitched `hipMemcpy2DAsync` trying to de-interleave `.x` into `d.te_map`; off column 0 the
  layout diverged (`max_diff=8.17` on the `16×12` probe, `dE2000 p99=2.89` on `8op`/`2.84` on
  `9op` vs M4 Metal 4).
- **Fix:** `toneequal_filter_q4_v` now writes `dst_map[gid.y * u.map_w + gid.x] = lum_ev;`
  directly into `d.te_map` (matching Metal's `R32Float` write), deleting the `te_v` scratch buffer
  and the `hipMemcpy2DAsync` copy.
- **Verified integrated `integ-p33` parity (`24.0 MP t24.dng`, `catherine` `gfx1103` vs M4 Metal 4):**
  `bare` (`93.41 ms` vs `36.91 ms`), `bilat` (`129.09 ms` vs `54.18 ms`), `spatial`
  (`denoise+lens+bilat`: `200.75 ms` vs `88.56 ms`), `toneequal` (`101.40 ms` vs `41.76 ms`),
  `8op` (`281.91 ms` vs `66.48 ms`, `max_lsb=1`), and `9op` (`326.87 ms` vs `92.13 ms`,
  `max_lsb=1`) ALL pass **`ΔE2000 p50=p95=p99=0.000000`** (`mean=0.000013–0.000121`, `nan=0, inf=0`).
  Live probe `tests/test_p33_hip_toneequal_parity.py --live-hip` passes (`max_abs_diff=2.38e-7`,
  `dE2000 p50=0.000000, p95=0.000003, p99=0.000004`, `legacy_bad=180` rejected);
  `tests/test_p30_hip_elf_spills.py --live-hip` `99/0` (`TOTAL_SPILLS=0`, `priv=0 B`);
  `FORBIDDEN_LIBS=0`. (Note: P33-3's `spatial` `155.33 -> 150.46 ms` below measured its
  isolated pre-`#101` two-op `spatial` fixture, whereas the `200.75 ms` integrated run matches
  P31's full 3-op `denoise+lens+bilat` stack.)

## P33-1 M4 Metal 4 Fused Pack+Scopes (`issue-100`, base `main @ a124e1a`)

- **Mirror of the P31-1 HIP win (`#93`) on Apple M4:** `fused_pointwise_f4`,
  `fused_pointwise_pack8` and `fused_pointwise_pack16` accumulate the 1024-bin R/G/B/luma
  histogram in a `threadgroup atomic_uint scope_bins[1024]` array and merge it with ONE atomic
  per non-empty bin per threadgroup — through the very `scope_bins4` / `scope_sample_pixel`
  helpers `compute_scopes_f4` calls, so the fused and standalone histograms cannot drift by a
  bin. Gated by the `fc_pack_scopes` function constant (index 33) fed from the new
  `STAGE_FUSED_SCOPES` action bit (`1u << 30`), with the histogram bound at buffer index 16;
  the action bit is masked out of the fuser op census, so `fused_ops` never moves.
- **Engine:** the drawable/preview path clears `buf_scopes_hist_` on the host and skips the
  standalone `compute_scopes_f4` dispatch whenever the fused grade pass owns the graded frame
  (fusion on, no borders/enlarge, no neural upscale, no scene-linear HDR, no soft proof); the
  standalone pass stays intact for soft-proof, borders/upscale, HDR readback and `--no-fusion`.
  The full-res export path populates the same histogram inside the fused pack, and
  `copy_scopes_histogram` refuses stale bins via `scopes_hist_valid_`.
- **Measured (M4, interleaved 5-pair medians, synthetic DNGs):** preview path `7` dispatches
  vs `9` unfused (`8` with the soft-proof fallback, i.e. the fused grade replaces exactly the
  standalone scopes dispatch), `diff_bins=0` (one `hist_hash` for the fused grade, the fused
  export pack and standalone `compute_scopes_f4`: `963` nonzero bins, `sum=307200`), `0`
  differing pixel bytes (drawable `tex_hash` plus 24.24 MP and 60.2 MP PNG `sha256` identical
  to `a124e1a`), `nan=0, inf=0`. Export medians unchanged within noise: 24.24 MP `torture`
  `75.26 -> 72.04 ms` (`4` dispatches), 60.2 MP `bare` `90.84 -> 91.22 ms` (`3`),
  `torture` `176.46 -> 175.03 ms` (`4`), `full_res_fused` `168.73 -> 169.33 ms` (`4`),
  `retina_2560` `2.03 -> 2.03 ms`, `4K` `3.41 -> 3.41 ms`, RSS within `0.7 MB`.
- **Tests:** new `tests/test_p33_m4_pack_scopes.py` (wired into `PY_SUITES_FAST`): source
  contract plus a live Metal probe proving bin parity, pixel parity and the dispatch saving.

## P33-2 `catherine` `gfx1103` Spatial Parity (`issue-101`, base `main @ a124e1a`)

- **Packed two-plane `lens_radial` & `32×32` vertical tile:** `lens_radial_blur_h_f4` writes `yf`/`yc`
  into two tightly packed FP32 planes (`8 B/px`) inside the unchanged `16 B/px` scratch buffer;
  `lens_radial_sharpen_v_f4` stages `sh_yf`/`sh_yc` from those planes, recomputes `y0` from the
  staged `src` tile with the exact `rec2020_y` formula, and widens its block tile `32×16 -> 32×32`.
- **Six-plane `bilat_l1_1x2_f4` LDS ring:** replaces the padded `float4` ring with six scalar FP32
  planes (`6 × 56 × 32 × 4 = 43 008 B`) keeping tap order, weights, and `rs<=12` refill coverage exact.
- **Measured (`catherine` `gfx1103`, `6000×4000`, 9-rep `hipEvent` medians):**
  `lens_radial_blur_h_f4` `23.56 -> 16.97 ms` (`1.39×`), `lens_radial_sharpen_v_f4`
  `44.64 -> 34.89 ms` (`1.28×`), `bilat_l1_1x2_f4 (rs=12)` `36.53 -> 32.69 ms` (`1.12×`).
  Bit-exact parity (`ΔE2000 p50=p95=p99=max=0.000000`, `max_abs=0.000000000`, `nan=0, inf=0`),
  `86/86` kernels `TOTAL_SPILLS=0`, `priv=0 B`.
- **Tests:** new `tests/test_p33_hip_spatial_parity.py` (wired into `PY_SUITES_FAST`, `60/0` live).

## P33-3 `catherine` `gfx1103` Demosaic & Denoise Roof (`issue-102`, base `main @ a124e1a`)

- **The `66.0 GB/s` roof in the wave-1 table is not this device's ceiling.** Measured in the same
  session on the same box: a plain `float4` copy kernel moves `768 MB` in `23.48 ms` = **`32.7 GB/s`**
  and a `uint16 -> float4` streaming kernel — the exact minimum traffic RCD must move, `48 MB` raw in
  plus `384 MB` float4 out — moves `432 MB` in `13.35 ms` = **`32.4 GB/s`**. Both sit at **`50 %`** of
  the `66.0 GB/s` figure, which is the `flip_crop_scale_f4` mis-timing P31-2 already recorded
  (two planes counted, one moved).
- **`rawprepare_rcd_singlepass_sram_f4`: `28.30 -> 25.74 ms` (`1.10×`)**, interleaved
  `hipEventElapsedTime` medians, 9 reps, `6 000×4 000`: `16.8 GB/s` of minimum traffic = **`51 %`**
  of the measured `32.7 GB/s` ceiling (the `6.5 ms` DRAM floor in the issue assumes the `66 GB/s`
  figure; at the real ceiling the floor is `13.35 ms`). Bit-exact against the pre-change TU
  (`0` differing channel values of `96M`, `ΔE2000 p50=p95=p99=0.000000` over `490 776` samples,
  `nan=0, inf=0`, plus the `613×409` border frame), and end-to-end on 24 MP `t24.dng`:
  `bare` `96.55 -> 93.44 ms`, `spatial` `155.33 -> 150.46 ms`, both output PNGs byte-identical.
- **What moved (Default-ON, zero env flags, `VGPR 42`, `LDS 12288 B`, `TOTAL_SPILLS=0`, `priv=0 B`):**
  the nine-tap LPF step reads the tile as aligned `float4` LDS chunks in a 4-column × 2-row sliding
  window (88 tasks over the 128 threads, `23 760 -> 11 264` LDS bytes per tile) with the RCD terms and
  their order untouched; the Green and opposite-R/B gradient steps share their `|A - B|` pairs (real
  `fabs`); the four shared arrays are `__align__(16)`. P31's fused `pack + scopes` win is intact:
  `fused_pointwise_pack8` `14.50 ms` vs `24.22 ms` for the pair, `diff_bins=0`, `403` bins.
- **Honest measured frontier — the kernel is LDS-bandwidth bound, not ALU bound.** Per-tile ablation
  (steps branch-disabled in the same kernel): load+write floor `14.37 ms` (already at the streaming
  ceiling), LPF `4.40`, VH `5.09`, Green `4.91`, P/Q high-pass `3.17`, P/Q direction `1.25`,
  opposite R/B `2.98`, core interpolation `2.11` ms. `--use_fast_math`
  (which deletes the multi-instruction IEEE divisions) saves only `2.0 ms`, so no bit-exactness was
  traded for division shortcuts. `VH_dir` is the largest LDS consumer (`27.6 KB/tile`, 18 scalar
  taps per element) and its nine-tap window is pinned by `tests/test_p31_hip_demosaic_pack.py`, as are
  the `16×8 / 32×24` and `32×16 / 38×22` tile geometries that set the `6×` halo redundancy.
- **`denoise_dual_sram_f4`: `28.61 ms`, unchanged, and it is at the DRAM roof.** `26.8 GB/s` of
  minimum traffic = **`82 %`** of the measured `32.7 GB/s` ceiling; with the pinned `38×22` tile its
  `1.63×` halo over-read moves `1012 MB`, i.e. `30.9 ms` at the copy ceiling, so the kernel already
  beats the naive DRAM floor through L2 halo reuse. Ablation: with the global loads disabled it runs
  `11.65 ms`, so `17 ms` of the `28.7 ms` is the read stream. Column-major block rasterisation to turn
  the `1.375×` vertical halo into an L2 hit was tried and rejected (`28.61 -> 31.81 ms`: it costs the
  DRAM page locality the horizontal rasterisation has).
- **Verification:** `tests/test_p33_hip_rcd_denoise.py --live-hip` `37/0`,
  `tests/test_p31_hip_demosaic_pack.py --live-hip` `89/0`,
  `tests/test_p30_hip_elf_spills.py --live-hip` `99/0` (`TOTAL_SPILLS=0`, `priv=0 B` on every
  kernel), `make audit` clean on macOS (`0` forbidden libs, `0` absolute local paths,
  `REPO_PARITY failures=0`).

## P32-2 Clean Decisional State Packet (`issue-98`, base `main @ b3b4f2a`)

- **Root cause (second one, after `#96`):** `decisional_state_json` in `src/cli/main.mm` and
  `src/studio/studio_handlers_core.mm` sent `raw_sharpness`, `focus_sharpness`, `mean_luma` and
  `iso` to the decisional VLM. Those are uncalibrated telemetry proxies the model cannot verify
  against its own pixels, and `cull_policy.cpp` already blends `0.20 * telemetry`, so sending them
  double-counted telemetry and anchored `d1-2B@catherine` against the frame it was looking at. A
  leave-one-in ablation on the 100-frame burst put the whole skew on those four fields
  (`ONLY_FRAME_ID` keeper `6.99` on `_DSC0502.ARW` vs `ALL_FIELDS` `4.46`).
- **Fix:** both callers now emit the identical clean packet — `frame`, `thumb_w`, `thumb_h`,
  `face_count`, `eyes_open`, `eye_closed_confidence`, `highlight_clip_pct`,
  `shadow_clip_pct`: `157` state chars on the pinned reference item, was `229` (`-72`), and
  `356` live text tokens (`401` on the P29 packet, `462` on the verbose P21 replay, `-22.9 %`).
  `cull_policy.cpp` thresholds, the local M4 `hs-decide-1-flash` Q8 default,
  `decide-engine.service` and the model catalog are untouched.
- **Measured A/B, read-only `bench/corpus/sony-a7ii-random-100` (100 real frames: `97` `.ARW` +
  `3` `.dng`, `--decisional --fast --json`, `0` errors, `100/100` frames answered,
  `multimodal=true`, deterministic — a repeat of a variant reproduced `100/100` identical answers):**
  `summary` is the same `{picks 10, reviews 83, rejects 7}` in every run because it is the
  telemetry `pick_flag` ranking; the decisional outcome is `policy_summary`.

  `d1-2B@catherine` (`jev_http`, `model_start_ms = 0`):

  | state | `policy_summary` P/R/J/unres | blur | under | hiclip | noisy | keeper | `decision_score_100` | wall / infer |
  |---|---|---|---|---|---|---|---|---|
  | before (`all` fields) | `0 / 77 / 23 / 77` | `0.762` | `0.508` | `0.247` | `0.630` | `4.326` | `1.152` (max `26.71`) | `60.3 s` / `60.0 s` |
  | `strip_4` (shipped) | `9 / 82 / 9 / 71` | `0.369` | `0.297` | `0.230` | `0.270` | `5.255` | `22.630` (max `68.59`) | `55.5 s` / `55.2 s` |
  | `frame_thumb` (not taken) | `8 / 84 / 8 / 68` | `0.335` | `0.311` | `0.197` | `0.314` | `5.412` | `24.805` (max `69.61`) | `55.5 s` / `55.2 s` |
  | frame-id only (diagnostic) | `9 / 81 / 10 / 63` | `0.319` | `0.302` | `0.192` | `0.297` | `5.399` | `26.043` (max `69.88`) | `49.9 s` / `49.6 s` |

  local M4 `hs-decide-1-flash` Q8 (`model_start_ms` `5.1 s` on the shipped run):

  | state | `policy_summary` P/R/J/unres | blur | under | hiclip | noisy | keeper | `decision_score_100` | wall / infer |
  |---|---|---|---|---|---|---|---|---|
  | before (`all` fields) | `0 / 98 / 2 / 70` | `0.279` | `0.376` | `0.189` | `0.288` | `5.699` | `24.236` (max `43.36`) | `30.6 s` / `23.7 s` |
  | `strip_4` (shipped) | `0 / 99 / 1 / 53` | `0.244` | `0.331` | `0.164` | `0.106` | `5.875` | `30.010` (max `49.56`) | `27.7 s` / `22.1 s` |
  | `frame_thumb` (not taken) | `0 / 97 / 3 / 47` | `0.264` | `0.315` | `0.138` | `0.112` | `5.833` | `29.411` (max `49.22`) | `26.7 s` / `20.5 s` |
  | frame-id only (diagnostic) | `0 / 98 / 2 / 47` | `0.259` | `0.303` | `0.135` | `0.114` | `5.902` | `30.917` (max `49.82`) | `25.5 s` / `19.4 s` |

  Spearman rho vs ground-truth telemetry:

  | backend / state | blur`~``-focus` | under`~``-luma` | hiclip`~``clip_hi` | noisy`~``iso` |
  |---|---|---|---|---|
  | `d1-2B` before | `+0.597` | `+0.504` | `-0.387` | `+0.471` |
  | `d1-2B` `strip_4` | `+0.106` | `+0.490` | `-0.372` | `-0.103` |
  | `d1-2B` `frame_thumb` | `+0.155` | `+0.480` | `+0.178` | `-0.139` |
  | local before | `-0.025` | `+0.704` | `+0.172` | `+0.204` |
  | local `strip_4` | `+0.040` | `+0.608` | `+0.227` | `+0.177` |
  | local `frame_thumb` | `+0.048` | `+0.579` | `+0.004` | `+0.199` |

  The pre-fix high blur / iso correlations on `d1-2B` were the anchoring artifact (the model
  echoing the numbers it was handed); post-fix its answers track the pixels and the exposure head
  still tracks `mean_luma` at `+0.49` / `+0.61`.
- **Why `strip_4`:** it removes exactly the four ablation-proven poison fields and keeps the face /
  eye / clipping cues the policy mirrors itself; `frame_thumb` sits at parity on the remote oracle
  (`9` vs `8` picks, keeper `5.255` vs `5.412`, unresolved `71` vs `68`) while dropping those
  cues, and the frame-id-only diagnostic adds nothing (`9 / 81 / 10`).
- **Acceptance re-scope (pick/review/reject balance on the default local Q8):** the shipped local
  M4 Q8 cull still returns `picks = 0` under `moderate`, and that is the model's keeper scale, not
  a `cull_policy.cpp` threshold defect:
  - the identical thresholds balance `d1-2B@catherine` at `9 / 82 / 9` while giving the local
    model `0 / 99 / 1`, so the thresholds are not the failing half;
  - local Q8 keeper on real frames spans `5.059..6.637` across the four state variants here and
    `4.908..6.162` on the 32-frame P21 record — `132` real frames, none above `6.64`. The bar is
    `0.8 * decision_score_100 + 0.2 * telemetry >= 58`, which needs `keeper ≈ 6.5` on the best
    frame (nouls `0.13 / 0.14`, telemetry `85`) up to `keeper ≈ 7.5` at telemetry `70` with
    `0.2 / 0.2` nouls — the local ceiling lands `1.1..1.4` composite points under it
    (`composite max 56.6..57.1` across the variants);
  - `0` picks is invariant across every state variant (`all`, `strip_4`, `frame_thumb`,
    frame-id only) and was already `0` before the fix (`0 / 98 / 2`), so the state packet never
    gated picks;
  - the issue's `picks=30, reviews=65, rejects=5` reference is not reproducible from the shipped
    formula: even the frame-id-only state leaves local keeper at `5.902` (never `6.565`) and the
    composite under the `58` bar in every run;
  - the balanced distribution is reachable through the existing levers with zero threshold changes,
    measured on the same 100 frames with the shipped local Q8: `--cull-to-target 30` gives
    `{picks 30, reviews 69, rejects 1, unresolved 53}` (30 Blue picks, round-robin, never picking
    an unresolved frame) and `--strictness lenient` gives
    `{picks 17, reviews 83, rejects 0, unresolved 53}`.
  - Read as: balanced pick/review/reject is met on `d1-2B@catherine` (`9 / 82 / 9`) and reachable
    on the default local Q8 through `--cull-to-target 30` (`30 / 69 / 1`) or
    `--strictness lenient` (`17 / 83 / 0`), without lowering the `moderate` absolute bar below
    the model's keeper ceiling.
- **Tests (`0` failures):** `tests/test_p29_compact_cull_prompt.py` (`66` passed live with the
  local Q8 helper, weights + corpus) pins the eight kept cues, the four withheld fields and the
  tighter budgets (`state <= 165` chars, `prompt <= 620` chars, `356 <= 365` live text tokens).
  Its live A/B now compares the shipped packet against the verbose P21 replay **with the four
  P32-2 fields already removed**, so compaction alone is measured and the original `0.06` bar
  holds for every cue (measured drift blur `0.009`, underexposed `0.035`,
  highlights_clipped `0.005`, noisy `0.009`, keeper spearman `1.000`, mean delta `0.032`);
  the P32-2 withdrawal against the old P21 packet is a separate, explicitly pinned check
  (`live_ab_p21_withdrawal_noisy_drift` `0.123 <= 0.18`, `live_ab_p21_withdrawal_noisy_band_flips`
  `0/6`). `tests/test_p29b_cli_decision_backend.py` (`78` passed offline, `82` live) requires the
  wire state to carry the frame box and the kept cues and to withhold the four fields;
  `tests/test_p32_jev_assets_multimodal.py` (`73` passed offline, `88` live with
  `multimodal=true`, black `under 0.975` > white `0.128`) adds the source-contract check on both
  state builders plus a shipped-CLI outbound `jev_http` state regression.
  `tests/test_p28_decision_backend.py` `325` passed, `scripts/check_repo_parity.py`
  `failures=0`, `make forbidden-libs` `0` forbidden libraries on the CLI and the app bundle.

## P32-1 Jev `"assets"` Wire Format, Blind-Answer Guard & Keeper EV (`issue-96`)

- **Root cause:** `jev_request_json` (`src/core/decision_backend.cpp`) emitted `"images": {name: b64}`
  while `decisional_engine.mm`, `tools/decide_worker.py` and the `decide-engine` oracle read
  `"assets": {name: {"type": "image", "data_base64": b64}}`; the oracle silently ignored the
  unknown key, answered HTTP `200` with `engine_metrics.multimodal=false` and ran blind
  (`keeper` EV `2.68`, `blur` `0.822`, `policy={picks:0, reviews:48, rejects:52}`).
- **Fix:** the wire body now emits the canonical typed `"assets"` map (omitted when no image is
  attached); `decode_jev_payload` rejects a response whose `engine_metrics.multimodal` is
  explicitly `false` when the request carried an image (a response without `engine_metrics`
  still decodes), and a `score` answer reports the expected level `sum(level * p[level])` of
  its distribution when the distribution sums to `1 ± 0.02`, matching local
  `hs-decide-1-flash` `expected_level()`. The local M4 Q8 backend stays the default.
- **Tests:** new `tests/test_p32_jev_assets_multimodal.py` (wired into `PY_SUITES_FAST`)
  proves the typed `assets` body, the `multimodal=false` fail-loud, the no-metrics and
  no-asset compatibility paths and the keeper EV parity; `test_p28`/`test_p29b` mock
  expectations moved to the canonical `assets` shape and EV keeper values.
- **Measured live (`d1-2B@catherine`, `http://100.115.32.3:18081/v1/decisions`):**
  `100` real `.ARW` frames, `0` errors, `54.7 s` wall / `total_ms 53282`
  (`30.4 ms/img`), `summary={picks:28, reviews:64, rejects:8}`,
  `policy_summary={picks:0, reviews:74, rejects:26, unresolved:74}`, `keeper` EV mean
  `3.37` (max `5.52`); `multimodal=true`, BLACK `under 0.976` > WHITE `0.254`, and the
  sampled `.ARW` keeper EV `4.27-4.59`.

## P31 — `catherine` `gfx1103` Demosaic & Spatial `%SOL` (`integ-p31`, base `main @ 448e5e2`)

- **Root cause & fusion (`#93`, `P31-1`):** Splits `d.hist` into device-local `hist_dev` (VRAM,
  4 KiB cleared on compute stream) + pinned `hist_host` (4 KiB D2H on `copy_stream`), removing the
  `84.3×` coherent-host `atomicAdd()` stall (`859.83 -> 10.20 ms`). Fuses `compute_scopes_f4` into
  `fused_pointwise_pack8/16` via a 1024-bin LDS histogram (`14.49 ms` fused vs `24.22 ms` pair,
  `diff_bins=0`, `403` bins, `2400 == 2400`, `0` differing pixel bytes), reserves `d.out_pack`
  before `ev_start`, skips identity `flip_crop_scale_f4`, and tightens `denoise_dual_sram_f4` to a
  32×16 core / 38×22 tile (`30.07 -> 28.57 ms`, `max_rel=3.32e-07`). `rawprepare_rcd_singlepass_sram_f4`
  shares one 9-tap LDS window (bit-identical, `27.57 ms`). Scene-linear readbacks (`hdr_pq`,
  `edr_linear`, `hdr_gainmap`) stay on the standalone unfused pack path.
- **Spatial `%SOL` (`#94`, `P31-2`):** Mirrors the fused `u.mode 3` LDS ring dispatch in
  `bilat_l1_1x2_f4` (`78.49 -> 37.43 ms`, **`2.10×`** on `6000×4000`, `rs=12`, bit-exact) and adds
  LDS staging to `lens_radial_blur_h_f4` (`24.59 -> 23.66 ms`) and `lens_radial_sharpen_v_f4`
  (`46.16 -> 44.96 ms`).
- **Measured `catherine` `gfx1103` `24.0 MP t24.dng` scoreboard (interleaved A/B, Default-ON, `0` forbidden libs):**
  - `bare`: `418.69 -> 97.81 ms` (**`4.28×`**, `-76.6%`, `disp 5 -> 2`, `fused 2 -> 3`)
  - `batch` (`3× t24.dng` warm): `avg_gpu 412.96 -> 95.41 ms` (**`4.33×`**), wall `1844.5 -> 914.7 ms`, `1.63 -> 3.28 p/s` (**`2.02×`**)
  - `bilat` (`rs=12`): `482.95 -> 138.12 ms` (**`3.50×`**, `-71.4%`, `disp 6 -> 3`; isolated delta `64.26 -> 40.31 ms`, `1.59×`)
  - `spatial` (`denoise+lens+bilat`): `640.43 -> 225.18 ms` (**`2.84×`**, `-64.8%`, `disp 9 -> 6`)
  - `8-op` fused chain: `588.03 -> 239.97 ms` (**`2.45×`**, `-59.2%`, `disp 7 -> 5`)
  - `9-op` chain (`+borders`): `629.01 -> 269.53 ms` (**`2.33×`**, `-57.1%`, `disp 8 -> 7`)
- **Verification & parity:** `P31` vs `P30` on `catherine` is bit-exact (`0/72M ch`, `max_lsb=0`)
  on `bare`, `bilat`, and `8-op`; `borders` centre vs `bare` is `0` nonzero ch / `0` LSB. Cross-SoC
  M4 Metal vs `catherine` `gfx1103` full 24 MP `ΔE2000` holds **`p50=p95=p99=0.000000`** across all
  5 workloads (`mean=0.000011–0.000074`, `nan=0, inf=0`). ELF spill gate `127/0` (**87/87** kernels
  `TOTAL_SPILLS=0`, `priv=0 B`), `P31-1` `89/0`, `P31-2` `51/0`.

## P30 — Cross-Platform `%SOL` Optimization (`integ-p30`, base `main @ 7d720a8`)

- **Mac M4 Metal 4 (`#89`):** Folds identity / EXIF 5/6 full-res transposes into
  `denoise_dual_sram_f4` (`u.param0 = 0/5/6`, bit-exact) and submits the sensor-only command buffer
  before blocking CoreML ANE inference. On 24.24 MP `_DSC0003.ARW`: `full_res_fused` **`35.86 ms`**
  (was `42.57 ms`, `-15.8%`), `torture_multi_tier.json` **`74.69 ms`** / `4` dispatches (was
  `82.19 ms` / `5` dispatches, `-9.1%`), `ane_coreml` `serial_delta` **`1.3–13.98 ms`** (was
  `25.13 ms` serialized).
- **`catherine` `gfx1103` HIP (`#90` + `#91` + round-3 fixes):** Eliminates all `.hsaco` ELF
  register spills and private-segment stack across **87/87** kernels (86 `extern "C"` + static
  `lut3d_apply_tmu_f4`: `vspill=0`, `sspill=0`, `priv=0`), adds dedicated `copy_stream` SDMA async
  staging, fused pointwise segment (5-stage VGPR-optimal cap), per-stream hardware TMU 3D LUT cache,
  `final_f4 = cur` refresh after `borders` flush, and keeps `colorout_pack*` after `flush_seg()` so
  `compute_scopes_f4` reads the exact post-segment linear plane (`403` nonzero bins, matching
  unfused). On 24.0 MP `t24.dng`: `bare` **`418.05 ms`** (`disp=5`, `fused=2`, was `438.41–449.97 ms`),
  9-op chain **`441.30 ms`** (`disp=9`, `fused=8`, was `685.69–802.09 ms`, **`1.55×–1.82×` faster**),
  `borders` centre vs `bare` **`0` differing channels / `0` LSB**.
- **Cross-SoC parity & culling:** M4 Metal vs `catherine` HIP `ΔE2000`: `bare` & `borders`
  **`p99=0.000000`** (`mean=0.000016` / `0.000014`), 9-op chain **`p99=0.001699`** (`mean=0.000060`).
  `d1-2B@catherine` solo 100-ARW burst completed cleanly (`0` errors, `49.27s`, `492.7 ms/img`),
  but local M4 `hs-decide-1-flash` Q8 remains default because `d1-2B` still skews rejects
  (`policy={picks:0, reviews:48, rejects:52, unresolved:48}`).

## v0.9.8 Release Prep & Stability (`integ-v098`, base `main @ e55bfb0`)

- **Version parity `0.9.7 -> 0.9.8`:** `CMakeLists.txt`, `src/core/version.h`,
  `skills/blazingtable/SKILL.md`, `README.md` (engine-version line now summarizes P28-A/B + P29-A/B/C;
  the "Known limits" first item now names the P28-B headless Linux CLI), `Formula/blazingtable.rb`
  (tag archive URL moved to `v0.9.8.tar.gz`; the `sha256` line is dropped here and pinned in the
  follow-up commit right after the `v0.9.8` tag is cut) and `tests/test_p28b_b6b_linux_cli.py`
  (probe-compile `-DBLAZINGTABLE_VERSION` literal only, no logic or tolerance touched).
- **`CHANGELOG.md`:** prepends `## v0.9.8 — 2026-12-30`, documenting only the 5 verified merged PRs
  since `v0.9.7` (`#61` P28-A, `#72` P28-B, `#76` P29-A, `#79` P29-B, `#82` P29-C).
- **Bundled stability fix (`issue-83`, closes `#83`):** `tests/test_p23_batch_and_engine_lock.py`
  now leases lifecycle churn (`start`/`stop`/`infer`/`batch_infer`) under a mutex/cv matching the
  `shoot.cull` pattern, with strict `stress_every_infer_attempt_answered` and
  `stress_every_batch_attempt_answered` assertions (`20/20` consecutive runs PASS, `5/5` under full
  CPU load). No git tag is created in this branch: tagging and the Homebrew `sha256` pin follow the
  merge of `integ-v098` to `main`.
- **Verification:** `make build NATIVE=OFF`, `make package`, `make check-fast NATIVE=OFF` and
  `make audit` pass (61/61 `PY_SUITES_FAST`, `REPO_PARITY failures=0`, 0 forbidden libs, 0 tracked
  absolute paths, `bench-smoke` PASS: render 46.9 ms, replay 44.1 ms, scrub p50 2.20 ms, export
  6.2 ms). The unpacked `dist/blazingtable-v0.9.8-macos-arm64.tar.gz` (`sha256 ba26db19…`) was
  checked in a clean temp directory with an empty `HOME`: `--version` and `version` = `0.9.8`,
  `otool -L` 0 forbidden libs, 0 absolute local path strings, `models verify --model
  hs-decide-1-flash` exit `4` `[MODEL_NOT_INSTALLED]`, synthetic 800x600 DNG render exit `0` with
  `nan_count == 0` and `inf_count == 0`, and the render log plus `agent --describe` both report
  `0.9.8`. `git grep "0\.9\.7"` now matches only historical `CHANGELOG.md`/`session-recap.md`
  entries plus the v0.9.7 -> v0.9.8 transition prose.

## P29-C1 Fused tiled bilateral, HIP stream-slot/stats cleanup (`issue-80`)

- **Metal bilat, one dispatch, no plane:** `bilat_l1_1x2_f4` gained the `u.mode > 2` fused path
  (`src/metal/modern_iops_fp32.metal`, `src/metal/metal_engine_spatial.mm`, `src/metal/metal_engine.h`):
  32x16 threadgroups over 32x32 chunks, a block walks 32 chunks (1024 rows) down its column tile and
  refills only the 32 rows that scrolled out of the 56-row threadgroup ring (row-filter halo 1.023x).
  Tap order, spatial/range exponents, clamp bounds and `bilat_finish_px` are untouched, so the fused
  output is bit-exact with the pre-change FP32 separable two-pass plane kernel on every parameter
  set; `buf_bilat_mid_f4_` (387.8 MB at 24.24 MP) is gone, leaving one src read plus one dst write
  (775.6 MB) instead of five planes (1.94 GB).
- **Real 24.24 MP (`4024x6024`) Metal numbers (interleaved A/B, graded `torture_multi_tier`):**
  `bilat` delta **`23.83 -> 11.3-19.9 ms`** across runs (median `14.0-18.2 ms`, same-session
  pre-change A/B `31.59 ms`), `delta/baseline 0.23-0.27` (locked gate `<= 0.45`), graded GPU
  **`86-89 -> 80.6-84.9 ms`**. The `<= 15.0 ms` target sits inside the run-to-run band and is not
  reliably met: after the plane traffic was removed the pass is bounded by the exact FP32 tap work
  (50 taps/px x 3 channels, ~13 instructions each) plus the 775 MB src/dst floor, not by DRAM volume.
  Measured candidate frontier (`4024x6024`, rs=12, torture stack, same-session interleaved A/B;
  dE2000 p50/p95/p99/max against the float32 separable reference on the torture fixture; DRAM is
  the logical plane traffic at 24.24 MP, one plane = 387.8 MB):

  | candidate | DRAM | shape | delta ms | dE p50 | dE p95 | dE p99 | dE max |
  |---|---|---|---|---|---|---|---|
  | brute-force 25x25 joint | 775.6 MB | 625 taps/px, 1 pass | 169 (135.52 P29-A) | 0.0052 | 0.1730 | 0.4811 | 15.38 |
  | separable two-pass, FP32 plane (pre-change) | 1939 MB | 5 planes | 23.83 rec. / 31.59 here | 0.0009 | 0.0020 | 0.0026 | 14.77 |
  | separable two-pass, half-height mid plane (2x down, nearest up) | 1357 MB | 2 passes, 0.5 row work | 17.7 | 0.0525 | 0.1523 | 0.3562 | 14.81 |
  | fused per-column rolling strip, shared ring | 775.6 MB | 1 pass, 25-row ring | 78.2 | 0.0009 | 0.0020 | 0.0026 | 14.77 |
  | fused per-column strip, global per-strip ring | 853 MB | 1 pass, 77 MB ring | 148.1 | 0.0009 | 0.0020 | 0.0026 | 14.77 |
  | fused 32x32 tile | 775.6 MB (+1.75x src halo) | 1 pass, threadgroup ring | 30.2 | 0.0009 | 0.0020 | 0.0026 | 14.77 |
  | fused chunked tile (shipped) | 775.6 MB (+1.023x src halo) | 1 pass, threadgroup ring, 32x32 chunks | 11.3-20.9 (median 14.0-18.2) | 0.0009 | 0.0020 | 0.0026 | 14.77 |

  (The near-black clamp makes `max` 14.8 for every exact variant; `p50/p95/p99` are identical
  because every exact variant is bit-exact with the pre-change render. FP16 staging was rejected
  by the P28-B pure-FP32 contract, and the downsampled mid plane fails the `p99 <= 0.05` gate by
  7x while buying no time, so `<= 15.0 ms` is bounded by exact-FP32 tap arithmetic plus the
  775.6 MB src/dst floor, not by DRAM volume.)
- **HIP cleanup (same slice):** `src/hip/modern_iops_fp32.hip` replaces the fixed 32-slot
  `g_bilat_slots` array with an intrusive heap list under one atomic spin lock (nodes never move,
  so a slot pointer stays valid after the table lock is dropped; no fixed stream cap, no static
  destructor after the HIP runtime is torn down) and mirrors the fused `u.mode > 2` branch so the two
  TUs stay one-for-one; `src/hip/hip_engine.cpp` now reports the same two logical passes as Metal
  (`stats.spatial_passes += 2u`). The launcher ABI stays frozen at
  `(src, dst, uniforms, stream)` and HIP still launches the mirrored two-pass pair over its
  per-stream plane.
- **Live gfx1103 verification (scratch build under `/tmp` on `catherine`, host tree untouched):**
  `hipcc --offload-arch=gfx1103 -O3 -fno-fast-math -ffp-contract=off -std=c++20` compiles
  `modern_iops_fp32.hip` clean; the probe reports **max abs err `3.0e-7` / `1.2e-7`** against a
  float64 separable two-pass reference for the rs=12 and mode-2 sets, `nan=0`, and **40 distinct
  streams** all launching (`launch_failures=0`) with bit-identical outputs.
- **Wiring & checks:** `Makefile` wires new `tests/test_p29c_bilat_15ms.py` (six parameter sets vs the
  FP32 separable reference at `dE2000 p99 <= 0.05`, 24 MP delta gate, dynamic-table/stats/HIP-surface
  checks, env-gated `BLAZINGTABLE_P29C_LIVE_HIP_HOST` probe) into `PY_SUITES_FAST`; locked
  `tests/test_p29_bilat_perf_parity.py` untouched and passing (delta `17.16 ms`, ratio `0.2652`,
  rs12/rs1 `1.94`).

## P29-B CLI `cull --decisional` on the pluggable backend (`issue-77`, closes `#77`)

- **One call site, two transports:** `src/cli/main.mm` no longer calls
  `DecisionalEngine::shared()`; `blazingtable cull --decisional` resolves
  `bt::decision_backend_config_from_env()` and builds the backend with
  `bt::make_decision_backend()`. The local `hs-decide-1-flash` MLX Q8 helper stays the
  default (unset or `local`): identical `--decisional`/`--require-model`/`--fast`,
  identical cold-start measurement, identical exit `4` + `[MODEL_NOT_INSTALLED]` and
  stderr-only failure. The CLI starts the `DecisionalEngine` that
  `LocalHelperDecisionBackend` wraps, so `pipeline.model_start_ms` stays honest.
- **`jev_http` (alias `jev`):** frames are POSTed to the configured TypeSafe Jev
  `POST /v1/decisions` endpoint with the bearer key, the compact five-question packet and
  the `"frame-0"` base64 JPEG in the `images` map; no local weights are touched
  (`pipeline.model_start_ms == 0.0`). The env is validated before the first frame is
  decoded, so a bogus backend, a `file://` endpoint or a banned model is `BAD_REQUEST`
  (exit `2`) with pure JSON on stdout through `StdoutJsonGuard`; an HTTP 401/500 or infer
  failure is `DECISION_FAILED` (exit `1`) as pure JSON plus the typed stderr line, and
  the API key never reaches stdout, stderr or JSON.
- **Additive, honest report metadata:** every legacy `cull --json` key keeps its name,
  order and value; the report gains a `decision_backend` block (`backend`, `model_id`,
  `model_start_ms`, `decision_mode`) spliced after the opening brace, so a remote run can
  never read as the local helper. `cull --help` documents the new env contract.
- **Wiring & checks:** `Makefile` wires `tests/test_p29b_cli_decision_backend.py` into
  `PY_SUITES_FAST`. The suite spawns the real `build/blazingtable` against an ephemeral
  `127.0.0.1` Jev mock: request schema (model, `state`, five typed questions, 10-level
  keeper ladder, `images` map with a base64 JPEG), bearer auth, keeper/blur parsed into
  `keeper_score_1to10`/`blur_noul` (two distinct answer sets), the `jev` alias + env
  model, 401/500 `DECISION_FAILED`, bogus backend / `file://` / banned model
  `BAD_REQUEST`, local `MODEL_NOT_INSTALLED` exit `4` with empty stdout, and an optional
  live endpoint via `BLAZINGTABLE_P29B_LIVE_JEV_URL`.

## P29-A M4 `%SOL` Quick Wins (`integ-p29a`, closes `#73`, `#74`, `#75`)

- **P29-1 — Separable 25-tap bilateral (`#73`):** replaced the brute-force `25×25`
  `bilat_l1_1x2_f4` pass with a mirrored two-pass separable 25-tap row+column bilateral kernel in
  `src/metal/modern_iops_fp32.metal` (`src/metal/metal_engine.h`, `src/metal/metal_engine_spatial.mm`)
  and `src/hip/modern_iops_fp32.hip` (per-`hipStream_t` slot table with spin locks; frozen launcher
  ABI unchanged). On `_DSC0003.ARW` (`4024×6024`, 24.24 MP): `bilat` delta **`135.52 -> 23.83 ms`**
  (**`5.69×`**), full graded GPU **`201.66 -> 89.40 ms` med** (`86.42 ms` min, **`2.26–2.33×`**),
  `bench full_res_fused` GPU **`218.35 -> 80.29 ms`** (**`2.72×`**). Cross-SoC M4 Metal vs
  `catherine` `gfx1103` HIP parity holds at **`ΔE2000 p50=p95=p99=0.000000`** (`nan=0, inf=0`) on
  `bilat_1600`, `multiop_1600` (10 unmasked ops), and `bilat_24mp`.
- **P29-2 — Compact `shoot.cull` / CLI `cull` prompt (`#74`):** compacted the shared 5-question
  decisional packet identically in `src/cli/main.mm` and `src/studio/studio_handlers_core.mm`
  (preserving `frame-0` binding, `prompt_version 2`, all 11 telemetry cues, and the 1..10 ladder):
  text tokens **`462.7 -> 401.1` (`-13.3%`)**. On the live 100-ARW warm MLX Q8 soak (`fast=384`):
  `wall_ms` **`29,066.3 -> 23,934.5 ms`**, `infer_total_ms` **`28,038.2 -> 23,073.3 ms`**
  (**`280.4 -> 230.7 ms/img`**), throughput **`3.44 -> 4.18 p/s` (`+21.5%`)**, `0` orphans, corpus
  read-only. The 5-question / 10-level prompt floor alone is `~217–221` text tokens, so the
  initial `115–130 ms/img` stretch target is unreachable without dropping questions or score levels.
- **P29-3 — Zero-copy LibRaw plane & bounded SSD read-ahead (`#75`):** `adopt_libraw_raw_plane`
  in `src/core/raw_loader.{h,mm}` wraps LibRaw's own 16 KiB page-aligned buffer via
  `newBufferWithBytesNoCopy` (`MTLResourceStorageModeShared`, single-owner deallocator), avoiding
  the `+97.3 MB/ARW` double `memcpy`. `src/cli/batch_cli.mm` adds a bounded `2`-file / `256 MiB`
  async read-ahead thread (with `--no-prefetch` A/B flag; exports byte-identical, stderr parity
  preserved). Warm `_DSC0003.ARW` load **`22.52 -> 13.39 ms` med** (`13.23 ms` min, **`1.68×`**).
- **Wiring & checks:** `Makefile` wires `tests/test_p29_bilat_perf_parity.py`,
  `tests/test_p29_compact_cull_prompt.py`, and `tests/test_p29_zerocopy_libraw.py` into
  `PY_SUITES_FAST`. All three passed independent Cold Review (`deepseek-eco-review`); `make build`,
  `make audit` (`REPO_PARITY failures=0`), `make bench-smoke`, and the P29 suites (`6/6`, `43/43`,
  `106/106`) plus P25-3 100-ARW soak (`65/65`) pass.


## v0.9.7 Release Prep (`issue-56`, base `main @ 7d25684`)

- **Version parity `0.9.6 -> 0.9.7`:** `CMakeLists.txt`, `src/core/version.h`,
  `skills/blazingtable/SKILL.md`, `README.md` (engine-version line now summarizes P16–P27-A) and
  `Formula/blazingtable.rb` (tag archive URL moved to `v0.9.7.tar.gz`; the `sha256` line is
  dropped here and pinned in the follow-up commit once the tag archive is published).
- **`CHANGELOG.md` (new):** documents only the 13 verified merged PRs since `v0.9.6` (`#19`
  P16 through `#55` P27-A).
- **Verification:** `make build`, `make package`, `make audit` and `make check-fast` (45/45
  `PY_SUITES_FAST`, `REPO_PARITY failures=0`, `bench-smoke` PASS); the unpacked
  `dist/blazingtable-v0.9.7-macos-arm64.tar.gz` was checked in a clean temp directory
  (`version` = `0.9.7`, `otool -L` 0 forbidden libs, 0 absolute local paths, `models verify`
  exit `4` `MODEL_NOT_INSTALLED`, synthetic DNG render exit `0` with `nan_count == 0`).

## P28-A Pluggable Decision Backend (`issue-60`, closes `#60`)

- **One interface, two transports:** `src/core/decision_backend.h` declares `bt::DecisionBackend`
  (`backend_kind`, `model_id`, `infer`, `batch_infer`, `status`, `status_light_json`, `last_log`,
  `calibration`) plus `DecisionBackendConfig`, `LocalHelperDecisionBackend`,
  `HttpJevDecisionBackend`, `DecisionHttpTransport` and `make_decision_backend`. The header is
  plain C++20 (no Foundation/Metal/NSURL* anywhere in its includes) and reuses the existing
  `DecisionRequest`/`DecisionOutcome`/`DecisionCalibration`/`DecisionalStatus` types.
- **Env contract:** `BLAZINGTABLE_DECIDE_BACKEND` = `local` (default, no flag for existing users) |
  `jev_http` (alias `jev`); `_ENDPOINT` (http/https only, non-empty host, no CR/LF, no embedded
  credentials), `_MODEL` (default `jev-latest`), `_API_KEY` (optional bearer, never echoed),
  `_TIMEOUT_MS` (default `30000`, clamped to `50..600000`). Invalid backend/endpoint/model fails
  loudly with `BAD_REQUEST`; `Depth Anything V2`/`CLIP`/`LFM3-1.7B` are rejected by
  `decision_model_banned`.
- **TypeSafe Jev wire codec** (`src/core/decision_backend.cpp`): request `{model, state (parsed
  JSON or string fallback), questions.{noul|score|choice} with criteria, images}`; responses fail
  loud on HTTP != 2xx, malformed JSON, non-finite numbers, out-of-range probabilities, missing
  question ids and bad `usage` integers; answers route through `route_decision_answer` so the
  unresolved `[0.35, 0.65]` noul band and the score/choice confidence thresholds are unchanged;
  `usage.prompt_tokens`/`completion_tokens` and `latency_ms` land in the `DecisionLog`;
  `redact_secret`/`strip_url_query` keep the key out of every error, `status_light_json()` and
  `last_log()`.
- **macOS transport** (`src/silicon/jev_http_backend.mm`): ephemeral `NSURLSession` (no cookies, no
  disk cache, no credential store), `Content-Type: application/json`, optional
  `Authorization: Bearer <key>`, 4 MiB response cap, deadline-framed timeout and cross-host /
  scheme-changing redirects refused so the token is never forwarded.
- **Local adapter:** `LocalHelperDecisionBackend` lazily starts the resident
  `DecisionalEngine` helper, forwards `batch_infer` chunking unchanged and returns
  `MODEL_NOT_INSTALLED` + `[MODEL_NOT_INSTALLED]` when the MLX weights are absent.
- **Wiring:** `CMakeLists.txt` adds both TUs to `blazingtable_core` and pins `-fno-fast-math`;
  `Makefile` adds `tests/test_p28_decision_backend.py` to `PY_SUITES_FAST`.
- **Verification:** `tests/test_p28_decision_backend.py` (235 checks, 0 failed) compiles a C++20
  probe against `libblazingtable_core.a` and drives the real `NSURLSession` transport live
  against an ephemeral `127.0.0.1` Python HTTP server: exact Jev request schema, bearer header
  present/absent, answer decode + routes (incl. the unresolved band), 401/500/malformed/inf/out-of-
  range/missing-answer/bad-usage/oversized/timeout/cross-host-redirect fail-loud, scrub-pause gate
  with 0 HTTP requests, `MODEL_NOT_INSTALLED`, `BAD_REQUEST` config rejections and the API-key
  redaction proof. `make build`, `make audit` (`REPO_PARITY failures=0`, 0 forbidden libs) and
  `make check-fast` (46/46 `PY_SUITES_FAST`) pass.

## P26-A Unified Integration (`integ-p26`, closes `#46`, `#47`, `#48`, `#49`)

- **P26-1 — Deterministic scene-intel ordering & NaN hardening (`#46`):** `src/core/scene_intel.mm`
  guards `confidence`/`origin.x`/`origin.y` NaN in both Vision primary-selection loops, adds a
  strict total tie-break (`width`/`height`) for transposed equal-area boxes, adds a NaN-safe
  strict-weak-ordering comparator to `cull_images_streaming`, cleans touched-block indentation and
  guards the eye ROI. Tests: `tests/test_p26_scene_intel_ordering.py` (62 passed, 0 failed; wired
  into `Makefile` `PY_SUITES_FAST` by `#46`).
- **P26-2 — Survey control-bar chip truncation under the AI-paused pill (`#47`):**
  `src/app/Workspaces/SurveyModeView.swift` wraps `controlBar` in
  `ViewThatFits(in: .horizontal)` (single-row / two-row / scrollable tiers), pins every chip label
  (`fixedSizeLabel: true` + `fixedSize(horizontal: true, vertical: false)`), lets only the
  `Cull to target` slider compress (`minWidth 72 / idealWidth 132 / maxWidth 132`) and gives the
  `AI paused · 120 Hz Metal priority` pill `fixedSize`. Tests:
  `tests/test_p26_survey_control_bar.py` (35/35 checks passed) — wired into `Makefile`
  `PY_SUITES_FAST` by this integration gate.
- **P26-3 — Trailing EOF newline (`#48`):** `src/app/Core/PipeDocument+Studio.swift` now ends with a
  single newline.
- **P26-4 — Deadline-framed 100-ARW soak RPC reads (`#49`):** `tests/test_p25_100arw_soak.py`
  `AgentSession.call()` replaces blocking `readline()` with `select.select` + buffered newline
  framing and an automated stall self-test (`selftest_session_partial_line_times_out`,
  `selftest_session_timeout_reaps_child_no_orphan`). Suite grew to 62 passed, 0 failed, 0 skipped.
- **Integration wiring:** `Makefile` `PY_SUITES_FAST` now lists 45 suites (44 + the P26-2 control-bar
  suite; the P26-1 source suite was wired by `#46`).
- **Verified fast gate (`integ-p26`):** `cmake -S . -B build && cmake --build build -j9` exit `0`;
  `blazingtable models verify --model hs-decide-1-flash --json` exit `0` (`installed:true`,
  `verified:true`, `GPU_MLX`); locked `make check-fast` exit `0`: build + `make audit`
  (`0 forbidden libraries`, `0 absolute local paths`, `0 legacy fallback symbols`,
  `REPO_PARITY failures=0`) + C++ studio proofs + 45/45 `PY_SUITES_FAST` with 0 failures
  (`test_p26_scene_intel_ordering.py` 62 passed, `test_p26_survey_control_bar.py` 35/35,
  `test_p25_first_cull_determinism.py` 42 passed, `test_p25_survey_reliability.py` 29 checks,
  `test_p25_100arw_soak.py` 62 passed, `test_p25_survey_scrub_gate.py` 33 checks,
  `test_p22_survey_live_wiring.py` 184 checks, `test_p21_survey_ui.py` 92 checks) +
  `bench-smoke` PASS (`75.3 / 55.3 / 2.22 / 15.1 ms`). R2 100-ARW soak telemetry:
  `wall_s=26.16`, `3.823 p/s`, `peak_rss_mb=2742` (bound 12288), `bursts=85`,
  `burst_winners=85`, flags `review=100`, orphans `[]`, corpus read-only unchanged
  (before 100 / after 100, no new sidecars). R2 updated
  `tests/test_p26_survey_control_bar.py` (`pill_layout_footprint_constant_across_scrub`); the
  2-row resting header tier at `1480 pt` is the intentional constant-footprint trade-off
  keeping the `Cull to target` slider identity stable during scrubs.
- **Live `cua-driver` Survey control-bar dogfood (round 1 — FAIL, fixed below):** the built app opened on
  4 read-only `chmod 444` Sony A7 II `.ARW` copies, `Cmd+3` Cull -> `Survey` settled to
  `4 frames · 0P 0R 0X · decisional` + `decisional warm`. At `1480x920 pt` and `1366x920 pt` an
  `8 s / 200`-step foreground drag on the `Cull to target` knob only nudged the slider by one step
  (`25% -> 21%` at 1480; `57% -> 56%` at 1366) and then froze: `AI paused · 120 Hz Metal priority`
  never rendered and `decisional paused` never appeared in 18+ AX samples; the badge stayed
  `decisional warm` and the scrub gate never held. Root cause is proven live at `1000x920 pt`
  where the resting layout is already the two-row tier: the identical drag held the gate across 15+
  samples (`decisional paused` + `AI paused · 120 Hz Metal priority`, slider advancing
  `25% -> 50%` linearly) and recovered to `decisional warm` on release. At 1366-1480 pt the
  resting layout is the single-row tier, so `state.isScrubbingActive` flipping true inserts the pill
  and makes `ViewThatFits` switch single-row -> two-row, which swaps the in-flight `Slider` view
  identity and drops the drag, instantly releasing the scrub gate. Chips stayed readable with no
  ellipsis in the warm single-row header at both widths (OCR: `Review`, `Rejects`,
  `Unresolved`, `Picks`, `All`, `Bursts`), but the pill + chip coexistence at 1366-1480 pt could
  not be verified because the pill never survives. Gate verdict: **FAIL** — block merge until P26-2
  preserves live slider tracking (view identity) while the pill appears at 1366-1480 pt.
- **P26-2 round 2 — #47 slider identity swap fix (`src/app/Workspaces/SurveyModeView.swift`):**
  `scrubStatusPill` always lays out `DarkroomBadge("AI paused · 120 Hz Metal priority",
  tint: BTTheme.accentCyan, icon: "pause.circle.fill")` with
  `.fixedSize(horizontal: true, vertical: false)`, `.opacity(state.isScrubbingActive ? 1 : 0)`,
  `.accessibilityHidden(!state.isScrubbingActive)` and `.allowsHitTesting(state.isScrubbingActive)`.
  Dropping the `if state.isScrubbingActive` branch from inside `ViewThatFits` reserves the pill's
  intrinsic width at rest, so the ladder picks the identical tier before and during a drag and the
  in-flight `Slider` keeps its view identity. `tests/test_p26_survey_control_bar.py` now asserts
  `pill_layout_footprint_constant_across_scrub` (35/35 checks passed, Swift 6 typecheck clean).
  Round-2 fast gate (`check-fast-r2.log`): exit `0`, 45/45 `PY_SUITES_FAST` 0 failures, `bench-smoke`
  PASS (render `75.3 ms`, replay `52.5 ms`/`55.3 ms`, scrub p50 `2.22 ms`, export `15.1 ms`), 100-ARW
  soak `wall_s=26.16`, `photos_per_sec=3.82`, `peak_rss_mb=2742`, `warm_infer_count_delta=100`.
- **Live `cua-driver` Survey control-bar dogfood round 2 (PASS):** rebuilt app on 4 read-only
  `chmod 444` Sony A7 II `.ARW` copies, `Cmd+3` Cull -> `Survey` -> `decisional warm`. At `1480x920 pt`
  and `1366x920 pt` an `8 s / 200`-step foreground drag on the `Cull to target` knob tracks smoothly
  (1480: 51% -> 44% at 2.5 s -> 60% clamp; 1366: 60% -> 49% at 2.5 s -> 60% clamp), holding
  `decisional paused` + `AI paused · 120 Hz Metal priority` in 24/26 (1480) and 25/27 (1366) AX samples
  across the drag, with the `ViewThatFits` two-row tier identical (row 1 y=346 native, row 2 y=398
  native) in warm / mid-drag / after, `Review` and `Unresolved` readable in AX + OCR with no ellipsis,
  the pill absent from AX and pixels at rest (`.accessibilityHidden`), and clean recovery to
  `decisional warm` 2.5 s after mouse-up. `Cmd+Q` left zero `Blazingtable` / `decide_worker.py`
  processes; temp shoot folder removed. Evidence: `dogfood-screenshots-r2/index.md`.

## P25 Unified Integration (`integ-p25`, closes `#41`, `#42`, `#43`, `#44`)

- **P25-1 — Survey EOF + stuck in-flight release (`#41`):** `SurveyModels.swift` ends with a
  single trailing newline, and a telemetry-only `shoot.cull` completion with zero decisional
  items routes through the failure callback with paused semantics (never success), so both
  dedup path sets release and Survey re-entry retries instead of sticking; leaving the
  prototype in `onDisappear` clears both sets. Tests: `tests/test_p25_survey_reliability.py`
  (29 checks, 0 failed; behavioural Swift harness + Swift 6 typecheck, 0 warnings/errors).
- **P25-2 — Deterministic Vision primary selection (`#42`):** root cause was Vision
  `VNDetectFaceLandmarksRequest` returning its face array unordered, so `results.firstObject`
  picked a different primary face per process; `src/core/scene_intel.mm` now selects the
  primary face lexicographically with a deterministic saliency tie-break. Tests:
  `tests/test_p25_first_cull_determinism.py` (42 passed, 0 failed). Real-corpus branch ran
  (no silent skip): `IMG20261205210401.dng` 3x identical `box=(0.181, 0.244, 0.68, 0.589)`
  `faces=0`, `_DSC0003.ARW` 3x identical `box=(0.0, 0.274, 0.938, 0.439)` `faces=0`, and the
  two-face fixture (`face_count=2`) 10x identical `box=(0.167, 0.319, 0.209, 0.418)`.
- **P25-3 — Live 100-ARW decisional soak (`#43`):** `tests/test_p25_100arw_soak.py`
  (54 passed, 0 failed, 0 skipped) drove the real 100-frame corpus warm:
  `cold_start_ms=4942.86`, `warm_infer_count` delta `100`, `infer_total_ms=25989.822`,
  pipeline `wall_ms=26790.316`, `photos_per_sec=3.733`, `peak_rss_mb=2740`, `bursts=85`,
  `burst_winners=85`, orphans `[]`, corpus unchanged (100 frames, no new sidecars).
- **P25-4 — Survey `Cull to target` slider scrub gate (`#44`):** `SurveyModeView` gained an
  `onScrubbingChanged: ((Bool) -> Void)?` callback and wires the target `Slider`'s
  `onEditingChanged` (plus an `onDisappear` release) through it; `VelocityShootPrototype`
  routes it via `handleSurveyScrubbing` onto `doc.beginInteractiveScrubbing` /
  `doc.endInteractiveScrubbing` with the dedicated holder `survey-target-slider` and
  `doc.syncDecisionalScrubbing()`. The drag holds only the cooperative scrub gate — it opens no
  coalesced Develop edit, so the Develop undo stack is untouched while the decisional badge flips
  `warm -> paused -> warm`. Tests: `tests/test_p25_survey_scrub_gate.py` (33 checks, 0 failed;
  includes `handle_survey_scrubbing_never_touches_develop_undo`).
- **Integration wiring:** `Makefile` `PY_SUITES_FAST` lists all four P25 suites
  (`test_p25_first_cull_determinism.py`, `test_p25_survey_reliability.py`,
  `test_p25_100arw_soak.py`, `test_p25_survey_scrub_gate.py`) — 43 suites.
- **Gate R2 — `integ-p25` after the `#44` merge:** `cmake -S . -B build && cmake --build build
  -j9` exit `0` (app bundle rebuilt post-merge); `blazingtable models verify --model
  hs-decide-1-flash --json` exit `0` (`installed:true`, `verified:true`, `GPU_MLX`);
  `make audit` `0 forbidden libraries` / `0 absolute local paths` / `REPO_PARITY failures=0`;
  `check_comment_gate.py --base origin/main --head HEAD` PASS (`files=11 added_lines=2015
  violations=0`); `git diff --check origin/main..HEAD` clean. Locked `make check-fast` exit
  `0`: 43/43 `PY_SUITES_FAST` + C++ proofs + `bench-smoke` PASS (render `78.7 ms`, replay
  `55.2 ms`, scrub p50 `2.22 ms`, export `15.0 ms`, `nan_count == 0`), no flakes.
  `test_p22_survey_live_wiring.py` 184 checks, 0 failed. R2 100-ARW soak telemetry:
  `cold_start_ms=4569.22`, `warm_infer_count` delta `100`, `infer_total_ms=25833.476`,
  pipeline `wall_ms=26612.359`, `photos_per_sec=3.758`, `peak_rss_mb=2744`, `bursts=85`,
  `burst_winners=85`, orphans `[]`, corpus unchanged (100 frames, no new sidecars).
- **Live GUI dogfood R2 (warm -> paused -> warm proven):** the built app launched on 4 read-only
  `.ARW` copies; in Survey Mode the badge read `decisional warm` (`52% · 3 of 4 kept`,
  `Hybrid Decisional` drawer populated). A foreground drag on `Cull to target` (`8 s`, 200
  steps) held the gate: mid-drag AX reported `decisional paused` (help `Inference waits while a
  live gesture scrubs the canvas`) with the control-bar badge `AI paused · 120 Hz Metal
  priority` while the slider advanced `40% -> 44%`; on release it recovered to `decisional
  warm` (`57% · 3 of 4 kept`). Leaving Survey for Develop and re-entering (Cull -> Survey)
  settled to `decisional warm` + `Hybrid Decisional` with no stuck spinner, no `.paused` row
  and no `Telemetry Only` relapse. Undo controls kept identical `enabled` state across the
  drag. `Cmd+Q` left zero app/helper processes; temp shoot folder removed; corpus untouched.
  Gate verdict R2: PASS.

## P24 Unified Integration (`integ-p24`, closes `#36`, `#37`, `#38`, `#39`)

- **P24-1 — Exact-integer JSON index guard in `batch_infer` (`#36`):** `src/core/json.h` adds
  `try_get_exact_i32()`, so `DecisionalEngine.batch_infer` rejects non-integer `index` echoes
  (`0.4`, `1.0001`, `99999999999`, `"0"`) loudly as `DECISION_FAILED` instead of silently
  misattaching answers to the wrong photo slot. Tests: `tests/test_p24_json_int_and_batch.py`.
- **P24-2 — Decisional residency scrub badge sync & lifecycle guard (`#37`):**
  `PipeDocument+Controls.swift` calls `syncDecisionalScrubbing()` from the shared
  `coalesceHandler` on both the scrub start and scrub end branches, so every `Theme/` and workspace
  grade slider flips `DecisionalResidency.state` `.warm -> .paused -> .warm`; a monotonic
  `lifecycleGeneration` token in `PipeDocument+Studio.swift` serializes `warm()` behind any
  in-flight `evict()` so rapid `warm -> evict -> warm` never commits a stale state. Tests:
  `tests/test_p24_residency_and_scrub_sync.py`.
- **P24-3 — POSIX shell-quoted install hints (`#38`):** `src/silicon/model_manager.mm`
  single-quotes hostile tokens (spaces, `$HOME`, `$(...)`, quotes, backticks, semicolons) in the
  display-only `install_cmd` / `venv_bootstrap_cmd` hints, so an echoed hint never expands or
  executes and still round-trips through `shlex.split`. Tests:
  `tests/test_p24_shell_quoted_hints.py`.
- **P24-4 — Live Survey Mode decisional wiring (`#39`, P24-D1):** the R1 gap is closed — the app now
  runs the off-main `shoot.cull {decisional: true}` RPC and feeds `surveyFrames(fromReportJSON:)`,
  with multi-directory report dedup, stale-failure gating and generation-scoped cancel reset, so
  leaving and re-entering Survey never strands on `Telemetry Only` or spins. Tests:
  `tests/test_p24_survey_decisional_wiring.py` (84 checks, 0 failed).
- **Integration wiring:** Wired all 4 `tests/test_p24_*.py` suites into `Makefile` `PY_SUITES_FAST`
  (39 suites).
- **Live `hs-decide-1-flash` E2E gate fixes:** the detached gate ran the real one-command install
  and the real Sony A7 II cull and fixed three defects it surfaced. `as_existing_path()` no longer
  `weakly_canonical()`s `mlx-venv/bin/python` (the symlink resolved to the base interpreter and
  dropped `pyvenv.cfg`, so the bootstrap probe and the resident helper ran a Python without `mlx`);
  `mlx_runtime_packages()`/`mlx_runtime_modules()` now carry `torch` and `torchvision` (transformers 5
  `AutoProcessor` resolves the Qwen3-VL video sub-processor, which requires `torchvision`, and the
  helper asks the image processor for torch tensors), with the three assertions that pinned the old
  five-entry list updated to the seven-entry contract; and `find_decide_worker_script()` also
  resolves `$HOME/.local/share/blazingtable/decide_worker.py`, so the packaged app (`open -n`, cwd
  `/`) finds the helper instead of pinning the Survey badge at `decisional not installed`.
  Verified live in the Round 2 gate (4 read-only Sony A7 II frames): Survey shows `4 frames ·
  0P 0R 0X · decisional`, badge `decisional warm`, drawer `Hybrid Decisional` with real
  `hs-decide-1-flash` numbers (`Keeper 5.5 / 10`, `Blur risk 0.29`, `Underexp. 0.29` — no dashes),
  and re-entry after Develop/Loupe keeps the same readout without spinning or relapsing to
  `Telemetry Only`.

## P23 Unified Integration (`integ-p23`, closes `#31`, `#32`, `#33`, `#34`)

- **P23-A — One-command `hs-decide-1-flash` install (`#31`):** `blazingtable models install --model
  hs-decide-1-flash` bootstraps the `mlx-venv` runtime it needs instead of failing on a missing Python
  environment, so the install is a single command and still fails loudly with `[MODEL_NOT_INSTALLED]`
  (exit `4`) when weights are absent. Tests: `tests/test_p23_models_install.py`.
- **P23-B — `batch_infer` cull wiring & decisional lifecycle lock (`#32`):** `shoot.cull` drives the
  resident helper's `batch_infer` path with strict batch index mapping (no silent reordering), batch
  telemetry and idle config reads held under the decisional lifecycle lock. Tests:
  `tests/test_p23_batch_and_engine_lock.py`.
- **P23-C — `Blazingtable.app` live warm & honest drain (`#33`):** `DecisionalResidency` in
  `PipeDocument+Studio.swift` warms `hs-decide-1-flash` off the main thread on open and Survey entry,
  evicts on leave, syncs the cooperative scrub gate, and surfaces `.notInstalled` with the exact
  `blazingtable models install --model hs-decide-1-flash` hint rather than a fake warm state.
  `drainPendingDrawable` seeds from `lastCommittedStats` so a drained async slot never publishes a
  zeroed `bt_stats_c()`; frame telemetry drops on an engine swap (`configure` when `view.engine`
  changes) and in `teardownCanvas()`. Tests: `tests/test_p23_app_warm_and_drain.py`.
- **P23-D — Theme scrub gate & narrow `SCOPE` pills (`#34`):** `SchemaHSL8` (and `SchemaEVBands`),
  `FourWayColorWheelsView` and `VisualHSLEqualizerView` dropped their private `coalesceHandler`
  closures and now route through `doc.coalesceHandler`, joining `InteractiveToneCurveView` drags, so
  every `Theme/` grading control holds the P22-C interactive scrub gate. The `SCOPE` tab pills
  (`Hist` `Vector` `Wave` `Parade`) share a `ScopePillSwitcher` with `lineLimit(1)` + `fixedSize`
  and a `ViewThatFits` fallback, so a narrow `Cull > Loupe` sidebar never breaks a label mid-word.
  Tests: `tests/test_p23_theme_scrub_and_scopes.py`.
- **Integration wiring:** Wired all 4 `tests/test_p23_*.py` suites into `Makefile` `PY_SUITES_FAST`
  (35 suites) and corrected the stale `coalesceHandler` note in `PipeDocument+Controls.swift`.

## P22 Unified Integration (`integ-p22`, closes `#26`, `#27`, `#28`, `#29`)

- **P22-A — Warm `hs-decide-1-flash` residency (`#26`):** `SessionHost` and Studio Kernel gain
  `decisional.status|warm|evict|scrub` RPCs and `bt_studio_decisional_status/warm/evict/set_scrubbing`
  C ABI backed by the shared `DecisionalEngine` (`BLAZINGTABLE_DECIDE_IDLE_EVICT_SEC`, default `300s`).
  Repeated session warms and `shoot.cull` (`decisional=true`) reuse one helper (`model_start_ms == 0.0`
  on second cull); cooperative scrub pause returns `DECISION_PAUSED` after `~2.02s` wait and resumes
  after scrub end; missing weights/runtime fail loudly with `[MODEL_NOT_INSTALLED]` (no telemetry
  fallback). Tests: `tests/test_p22_warm_residency.py` (40/40).
- **P22-B — Multi-photo MLX batching, 100-ARW benchmark & R2 `#7`/`#9` (`#27`):** `tools/decide_worker.py`
  adds `batch_infer` (26/26 batch calls on 100 Sony A7 II ARWs, peak Metal `~1.9 GB`, `batched-512`
  `max|dp|=0.0157` vs `0.02` bound, keeper agreement `0.990` at 512 px / `0.890` at 384 px; throughput
  is flat at `3.01` vs `2.97` photos/s @ 512 px and `3.75` vs `3.68` @ 384 px, so batching amortizes
  RPC overhead rather than speeding inference). Closes R2 `#7` (`scene_intel.mm` nil-safe JPEG base64
  `UTF8String` guard) and R2 `#9` (`format_cull_report_json` linear `decision_by_path` map, N=8000
  median `19.55 ms`, ×1.04). Tests: `tests/test_p22_mlx_batching_100arw.py` (106/106).
- **P22-C — Live Survey Mode wiring & R2 `#3` (`#28`):** Wires `setInteractiveScrubbing(_:)` across
  crop/straighten drags (`CropStraightenOverlay` per-overlay scrub holders) and Survey controls,
  async drawable rendering, 8 curated styles selector via `CuratedStyleOpPlanner` (counts masked +
  unmasked instances, FP32-safe `1e-4` retirement on slug switch, rejection rollback), and
  `SurveyThumbnailLoader` post-await cancel + in-flight dedup. Tests:
  `tests/test_p22_survey_live_wiring.py` (184/184, Swift 6 zero warnings, real binary renders).
- **P22-D — Async drawable safety (R2 `#8`/`#10`) & `bench-smoke` (`#29`):**
  `bt_wait_for_drawable_completion()` leaves caller stats untouched when no frame was pending
  (`out_had_frame=false`); `drain_async_drawable_slot()` drains pending async frames before RAW swap
  in `load_raw()` and `set_preloaded_raw()`. Root-caused `bench-smoke` `60.2 -> 110.9 ms` delta as
  cold Metal PSO/page-in variance (`32–88 ms` bimodal), steady-state render `57.6 ms` / replay `53.2 ms`
  (`0 LSB` byte-identical, `nan=0, inf=0`), scrub p50 `2.26 ms`. Tests:
  `tests/test_p22_bench_smoke_and_drawable.py` (77/77).
- **Integration wiring:** Wired all 4 `tests/test_p22_*.py` suites into `Makefile` `PY_SUITES_FAST`.

## P21 Wave 2 Track A — CLI, build & docs (p21-w2-cli-build-docs, from `integ-p21`)

- **Build wiring:** `CMakeLists.txt` adds `src/core/cull_policy.cpp`, `src/core/decisional_crop_styles.cpp`,
  `src/core/xmp_sidecar.cpp`, `src/core/sidecar_mode.cpp` and `src/silicon/decisional_engine.mm` to
  `blazingtable_core`, pins `-fno-fast-math` per TU for the four pure C++ P21 files, and installs
  `tools/decide_worker.py` next to `convert_v090_models.py` into `share/blazingtable/`.
  `Makefile` wires `tests/test_p21_survey_ui.py`, `tests/test_p21_cull_crop_styles.py`,
  `tests/test_p21_xmp_and_p20_fixes.py`, `tests/test_p21_decide_runtime.py` and
  `tests/test_p21_cli_e2e.py` into `PY_SUITES_FAST`.
- **Real telemetry enrichment** (`src/core/scene_intel.{h,mm}`): `CullResult` now carries EXIF
  capture `timestamp_sec`, a 64-bit 9x8 grayscale `dhash_64` (`has_dhash`), EXIF `iso`, the Apple
  Vision face/saliency `subject_box` and `VNDetectHorizonRequest` `horizon_angle_deg` bounded to
  `[-45, 45]`. `format_cull_json()` stays backward-compatible and emits the new fields;
  `format_cull_report_json()` is the single `cull` emitter that merges the legacy telemetry item
  with the `bt::evaluate_cull_policy` decision (one item emitter for both views).
- **CLI:** `cull` gains `--strictness lenient|moderate|strict|extreme`, `--cull-to-target 10..60`,
  `--sidecar btgrade|xmp|both`, `--write-sidecars <dir>`, `--decisional` / `--require-model`
  (fail-loud `[MODEL_NOT_INSTALLED]`, exit `4`), `--fast`, `--crop-suggest`, `--auto-triggers`,
  `--style-suggest` while preserving every legacy report key. `render` and `batch` gain `--sidecar`
  (default `btgrade`), writing `<path>.xmp` / `<stem>.xmp` companions and reading `.xmp` develop
  fields in `batch` only as a fallback to an absent `.btgrade`. `match` gains `--style <slug>`
  (curated-style handoff through `plan_adaptive_style`, unknown slug exits `2` listing valid slugs),
  `--list-styles` and `--sidecar`; new help topics `sidecar` and `cull`.
- **Docs:** `AGENTS.md` (80 lines) keeps `.btgrade` authoritative and now indexes `impossible/`;
  `README.md`, `skills/blazingtable/SKILL.md` and `references/ops-and-grade.md` document the .xmp
  subset, the cull report keys and the `hs-decide-1-flash` MLX Q8 helper (ANE blocked, see
  `impossible/ane-full-hs-decide-1-flash.md`). Version stays `0.9.6` for formula/version parity.

## P19 Unified Integration (integ-p19)

- **Track A — Pre-ingest `.btcache/` neural feature cache** (`src/silicon/feature_cache.{h,mm}`,
  `src/cli/cache_cli.mm`, `ai.cache_precompute|evict` + `feature_cache` in `ai.cache_status`,
  `tests/test_p19_track_a_fpn_cache.py`): LZ4 `<compression.h>` store with global `const_762`
  dedupe (`2.65 MB -> 63 KB`), SHA-256 keying, atomic `.tmp` + `rename`, integrity checks,
  bounded 10 GB LRU budget, EXIF 1/3/6/8 warp on read. Real 5-frame warm `disk_load_ms`
  `30.16–33.47 ms` (`19.9–25.6 ms` test), `IoU=1.000000` (`0` diff px) vs live FP16 encode;
  warm total `mask_ms` `295–390 ms` vs cold `3.3–6.2 s` (~10–17×) because `SAM3.1_Detector` alone
  takes `135.6–137.0 ms` under `CPU_AND_GPU` (`MLComputeUnitsAll` stalls E5RT ANE compiler `>90 s`).
- **Track B — Unlimited multi-instance compiled layer DAG** (`src/core/layer_dag.{h,cpp}`,
  `src/metal/layer_dag_fp32.metal`, `src/core/module_catalog.cpp`, `src/metal/metal_engine.mm`,
  `tests/test_p19_track_b_layer_dag.py`): lifts the 4-op cap to all 9 core grading ops
  (`exposure`, `colorbalancergb`, `toneequal`, `curves`, `colorslice`, `skinuniformity`,
  `channelmixerrgb`, `colorequal`, `lut3d`) + `rasterfile` with order-sensitive hashing,
  zero-regression legacy fused fast path, and single-dispatch 10-layer masked execution. On Apple
  M4 bare metal: 10 masked layers 4K synthetic DNG p50 **5.86 ms** (`2.87 ms` Retina, `dispatches=1`,
  `fused_ops=10`, `0` NaN/Inf); 24 MP real ARW 4K p50 **3.19 ms** (`2.03 ms` Retina, `118 MB` RSS).
- **Track C — Differentiable Metal FP32 inverse grading** (`src/core/diff_grader.{h,cpp}`,
  `src/metal/diff_grading_fp32.metal`, `src/cli/match_cli.mm`, `grade.solve_match` Studio RPC,
  `tests/test_p19_track_c_diff_grading.py`): deterministic projected L-BFGS with diagonal
  Gauss-Newton preconditioner emitting editable `.btgrade` ops (no black-box LUTs). Synthetic RAW
  `6.12 -> 0.84` ΔE00 (`skin 10.06 -> 0.94`), multi-frame shoot skin lock `0.21–0.58` ΔE00,
  independent full-res Python ΔE00 `6.17 -> 0.64`, bit-identical repeats, `solve_ms` (opt loop
  only) `98.95 ms` cold / `35–52 ms` warm.
- **Integration fixes on `integ-p19`:** wired `grade.solve_match` RPC in `src/studio/studio_kernel.mm`
  (sharing `bt::solve_inverse_grade` with `match_cli.mm`), corrected stale `Adam` text to
  `projected L-BFGS` in `diff_grader.{h,cpp}` / `match_cli.mm`, trimmed trailing blank line in
  `layer_dag.h`, and aligned `AGENTS.md`, `bench/btio.py`, `skills/blazingtable/SKILL.md`.

## P18 Unified Integration (p18-u2-integrate)

- **One pipeline, three islands.** `retouch` runs inside `encode_spatial_stages()` **before**
  `buf_spatial_cache_f4_` (0.0 ms scrub cost); `curves`/`colorslice`/`skinuniformity` join the fused
  scene-referred pointwise segment and `halation` builds its quarter-res pyramids between the two fused
  segments, all before the view transform; `softproof` + `pro_scopes` run strictly in display space
  (`render_to_drawable` and CLI `--soft-proof`/`--gamut-warning`), keeping `ViewOptions` display-only.
  `retouch_fp32.air`, `pro_color_fp32.air` and `scopes_fp32.air` all link into the one
  `spatial_kernels.metallib`.
- **Defects found in the island audits and fixed here:**
  `--no-fusion` halation rendered no tint (unfused `HalationUniforms` never set `hal_tint_{r,g,b}`) —
  now one shared `halation_scatter_tint()` feeds both the fused uniform and the unfused extract, which
  also averages the same per-pixel thresholded excess over the block's real in-bounds pixels.
  `pc_hal_extract_blocks()` divided every 4x4 block by 16 (border blocks dimmed falsely) and the
  per-render `pc_bind_*` slots were never cleared between frames; both fixed.
  `pro_softproof_count()` skipped row 0 (so row-0 out-of-gamut pixels were never counted) and the
  drawable soft-proof blit did not bind `buf_audit_`; both fixed (total pixel count is now the full frame).
  `ProScopeMTKView.draw(in:)` rendered with `commandBuffer: nil` — now one explicit `MTLCommandBuffer`
  (CoreImage draw + `present` + `commit`), the scope texture passed upright (row 0 top in both the
  kernel and the drawable, no Y-flip) and letterboxed by aspect fit (`ProScopeBlit`).
  `retouch_pm_cost()` scored reference taps inside the spot mask as valid texture; interior taps are now
  skipped and the cost is normalized by the taps actually used.
  The Studio Kernel `grade.apply` validator had no `spots` parameter type (every `retouch` commit over RPC
  failed with `INVALID_PARAM`); it now validates and packs the same 9-float spot records as `.btgrade`.
- **New unified oracle** `tests/test_p18_integrated.py` (wired into `PY_SUITES_FAST`): fused vs
  `--no-fusion` halation glow parity (0 LSB max difference, R > G > B non-zero), row-0 out-of-gamut
  counting through a real drawable `bt_render_to_texture` (64/64 top-row pixels, 2048 total), the whole
  combined stack rendering with 0 NaN/Inf and an exact `.btgrade` replay, a combined Studio drawable with
  ICC soft proof + gamut warning + Vectorscope/Waveform/Parade leaving the commit hash and master export
  pixels bit-identical plus live `scopes.inspect`/`dust.detect` RPCs, and the full combined stack
  scrubbing at 120 Hz on the real read-only 24 MP Sony A7 II `.ARW`.

## P18 Track C — Live GPU Pro Scopes & ColorSync ICC Soft-Proofing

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

## P18 Track A — Non-Destructive Pro Retouch & Cross-Photo Dust Radar

- **Non-destructive `retouch` op** (`src/metal/retouch_fp32.metal`, `src/core/types.h`,
  `src/core/module_catalog.cpp`, `src/metal/metal_engine.{h,mm}`, `src/metal/gpu_uniforms.h`):
  `RetouchSpot` + `RetouchParams` (`patchmatch_iters` + `spots[]`), `ParamKind::RetouchSpots`
  (`type: "spots"`) with strict validation and canonical JSON round-trip, and six Metal 4 FP32
  kernels — cosine-feathered `clone`, gradient-domain Poisson `heal` (Coons seed + damped Jacobi
  relaxation on the correction field), and deterministic on-device PatchMatch `remove`
  (geometry-hash seed, 0-LSB replay). The stage runs inside `encode_spatial_stages()` **before**
  `buf_spatial_cache_f4_` and joins the spatial cache hash, so color scrubs stay at 120 Hz.
  Sensor-space spots transform through `flip_mode` + the crop rect on the host (EXIF 1/3/6/8).
- **Cross-photo sensor dust radar** (`src/core/dust_radar.{h,mm}`, `src/cli/dust_cli.mm`,
  `dust.detect` in `src/studio/studio_kernel.mm`): `blazingtable dust-detect <dir|file...>
  [--min-frames N] [--sensitivity F] [--write-grades <out-dir>] [--json]`; strictly read-only,
  green-sublattice sensor-plane luminance grid, normalized local attenuation residual with
  saturated/deep-shadow/busy-edge masking, robust median across compatible frames, connected-blob
  extraction with ellipse/edge rejection, sensor-space heal spots with a nearby clean source point,
  and non-destructive `.btgrade` writing/merging that never touches a source RAW folder.
- **Behavioral oracle** `tests/test_p18_track_a_retouch.py` (wired in `Makefile` `PY_SUITES_FAST`,
  62 checks): heal/clone/remove on synthetic DNGs, 0-LSB `.btgrade` + canonical JSON replay,
  sensor-space alignment across EXIF 1/3/6/8 and crops, dust-radar precision/recall (1.0 recall,
  0 false positives on the clean control shoot), valid sidecars, graded render removing the dust,
  and `dust.detect` RPC parity with the CLI.
- **Measured on real 24 MP Sony A7 II RAW** (read-only corpus, runtime-resolved): 5-spot retouch
  stack (3 heal + clone + PatchMatch remove) — 2560 px scrub p50 0.77 ms vs 0.76 ms without
  retouch (<= 8.33 ms 120 Hz budget, 0 NaN/Inf), 4K scrub p50 1.21 ms, full-res export
  78.6 ms vs 36.4 ms (retouch cached once in the spatial stage, never on a scrub).
  `dust-detect` across 6 A7 II frames: 334 ms wall, sensor 6024x4024 -> 1024x684 grid,
  6/6 frames used, 5 sensor-space heal spots (confidence 0.19-0.26, attenuation -0.10 to -0.13).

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


## P18 Track B — Programmable Pro Color Engine

- **New host spline engine (`src/core/spline_lut.{h,cpp}`)**: Fritsch-Carlson monotone cubic
  Hermite tangents for the four 9-knot tone curves (exact knot interpolation, C1, zero overshoot,
  zero inversion on monotone input) + a C2 periodic cubic spline for the three 8-knot hue curves.
  All seven are baked on the host into a compact `7 x 256` FP32 LUT (7168 bytes) uploaded once
  into a `MTLResourceStorageModeShared` unified-memory buffer for O(1) branchless GPU sampling.
  `src/core/spline_lut.cpp` is pinned `-fno-fast-math` in `CMakeLists.txt`.
- **Four new ops, one op catalog** (`src/core/types.h`, `src/core/module_catalog.cpp`,
  `src/metal/gpu_uniforms.h`, `src/metal/pointwise_math.h`, `src/metal/pro_color_fp32.metal`,
  `src/metal/metal_engine.{h,mm}`), all scene-referred linear Rec.2020 and evaluated **before**
  the view transform (`sigmoid`/`agx`/`filmicrgb`), each with its own `ModuleMask`:
  - `curves`: `luma[9]`/`red[9]`/`green[9]`/`blue[9]` monotone tone curves (ratio-preserving
    luma, exponent-2 perceptual tone domain, HDR shoulder above 1.0) + `hue_vs_hue[8]` (deg),
    `hue_vs_sat[8]`, `hue_vs_luma[8]` (EV) periodic hue curves over OKLCH hue.
  - `colorslice`: Point Color / Color Slice window (`hue_center`, `hue_range`, `chroma_min`,
    `luma_min`, `luma_max`, `falloff`) with `hue_shift`, `sat_shift`, `luma_shift` and
    **Subtractive Dye Density** (`density`: `L' = L * exp(-1.6 * density * C_norm)` while
    enriching dye purity, so saturated colour never clips into neon).
  - `skinuniformity`: 3D skin manifold contraction around an OKLCH anchor (`anchor_hue` 42,
    `anchor_chroma` 0.085, `anchor_luma` 0.62) with a power-law lightness pull that preserves
    multiplicative micro-contrast; non-skin hues stay untouched.
  - `halation`: physical red-orange emulsion scatter (`halation_strength`, `halation_radius`,
    `halation_hue` -30..45 deg, always `R > G > B`) plus neutral optical bloom
    (`bloom_strength`, `bloom_radius`, exactly `R = G = B`) above a scene-linear `threshold`,
    from quarter-resolution separable Gaussian pyramids with resolution-scaled radii
    (`radius * max(w, h) / 2400`). The quarter-res extract is written as a side output of the
    fused pass that ends just before the blur, so the pyramid costs no extra full-res read.
- **120 Hz scrub proof** (`blazingtable bench`, full Track B stack + `agx`, frames=8,
  `bench/stacks/p18_track_b_color.json`, Apple M4 / 16 GB):
  | Light | retina 2560x1600 p50 | 4K viewport p50 | peak RSS |
  |---|---:|---:|---:|
  | synthetic 4K DNG | 3.27 ms | 7.60 ms | 53.7 MB |
  | real 24 MP Sony A7 II `.ARW` | 2.03 ms | 3.62 ms | 115.1 MB |
  Both viewports hold the 8.33 ms (120 Hz) budget; the same stack is single-dispatch when
  `halation` is off.
- **Tests**: `tests/test_p18_track_b_color.py` (11 cases, wired into `PY_SUITES_FAST`) proves
  monotone spline knot exactness / zero overshoot / identity parity (0 LSB), S-curve contrast with
  zero clipping, hue-curve and colour-slice window isolation, Subtractive Dye Density behaviour,
  skin manifold spread + dE2000 cut >= 50% with blue/green controls < 0.5 dE2000, halation
  R>G>B glow / neutral bloom / untouched dark regions / 0 NaN-Inf, `.btgrade` round trip and the
  120 Hz benches. `python3 bench/edit_contract.py` reports `CONTRACT_RESULT failures=0` with
  `bench/edit_contract.py` untouched; `skills/blazingtable/references/ops-and-grade.md` carries
  the four new op rows plus a Pro Color Engine reference section.

## Open follow-ups (not in this package)

- Sony A7 V `ARW 6.0` unpack (queued until the external disk is mounted).
- Splitting `studio_kernel.mm` / `PipeDocument.swift`, and the `Prototypes/` rename.
- `batch` still has no per-photo AI-mask CLI flag (masks arrive through `<input>.btgrade`).
