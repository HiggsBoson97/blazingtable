---
name: blazingtable
description: Render RAW, DNG, HEIC, JPEG, PNG and TIFF files with Blazingtable's native Apple
  Silicon Metal 4 pipeline, and read/write its .btgrade grade sidecars (plus the optional portable
  .xmp subset via --sidecar), batch runner, JSONL agent kernel, curated styles and decisional shoot
  culling. Use for photo rendering, non-destructive grading, batch export, agent-driven editing
  sessions, style handoff and cull ranking.
version: 0.9.6
---

# blazingtable

One binary. One authoritative sidecar (`.btgrade`, JSON) plus the optional portable `.xmp` subset
(`--sidecar btgrade|xmp|both`). One op catalog shared with the engine, so the docs and the renderer
cannot disagree.

```bash
blazingtable render  <input> [<grade.btgrade>] <output> [flags]
blazingtable batch   <input...> <output_dir> [flags]
blazingtable agent   --rpc '<json>' | --rpc-file <path> | --serve | --describe
blazingtable cull    <dir|file...> [--json] [--strictness lenient|moderate|strict|extreme]
                     [--cull-to-target 10..60] [--decisional] [--crop-suggest] [--auto-triggers]
blazingtable dust-detect <dir|file...> [--min-frames N] [--sensitivity F] [--write-grades <dir>] [--json]
blazingtable match   --source <frame> --reference <anchor> [--skin-weight F] [--style <slug>]
                     [--out-grade <path>] [--sidecar btgrade|xmp|both] [--json]
blazingtable match   --list-styles
blazingtable cache   status|evict|verify|selftest|precompute [flags]
blazingtable bench   [--frames N] [--json] [--out-dir DIR]
blazingtable schema  [edit-spec|grade|masks|ops|all]
blazingtable docs    [--skill] [--reference <name>]
blazingtable models  list|verify|install [--model <id|all>] [--dir <path>] [--json]
blazingtable list-ai-models
blazingtable version | help [render|grade|sidecar|cull|icc-type|icc-intent]
```

`blazingtable render --help` (and `render -h`, `help render`) prints the render-specific
flag list instead of top-level usage.

Exit codes: `0` ok · `1` IO/decode/render/export failure · `2` bad command line · `3` grade or edit
spec rejected · `4` Metal/AI backend unavailable or `[MODEL_NOT_INSTALLED]`. Add `--log-json` to any
render for a machine-readable report (`ok`, `code`, `geometry`, `audit.nan_count`, `timing_ms`,
`peak_rss_mb`, `ai`, `warnings`).

**Full op table, defaults, `.btgrade` envelope and mask contract:** `references/ops-and-grade.md`.
Machine-readable truth: `blazingtable schema ops|grade|edit-spec|masks` (never parse help text).

## Render

```bash
blazingtable render shot.dng out.jpg                        # camera baseline
blazingtable render shot.dng shot.btgrade out.tiff          # explicit grade
blazingtable render shot.dng out.png                        # auto-loads shot.dng.btgrade
blazingtable render --edit-json draft.json shot.dng out.png # unsaved draft
blazingtable render shot.dng out.jpg --write-grade shot.btgrade
blazingtable render --validate shot.btgrade                 # no Metal init, exit 3 on error
blazingtable render --validate shot.btgrade --log-json      # same, strict JSON diagnostics on stdout
blazingtable render in.dng shot.btgrade out.jpg --validate --log-json   # validate grade pre-Metal, then render (exit 3 + zero output if invalid)
blazingtable render --dump-grade-json shot.btgrade          # resolved params incl. defaults
```

`--validate` never eats a following flag: `--validate --log-json`, `--log-json --validate` and
`render in grade out --validate` all parse cleanly (flag order does not matter); bare
`render --validate` with no file and no positional grade exits `2 MISSING_ARG`.

- `<input>.btgrade` is auto-loaded when present; disable with `--no-grade-autoload`.
- Sizing: `--width`/`--height`/`--vp WxH` (aspect-fit, never upscale unless `--upscale`).
- Export: `--out-ext jpg|png|tiff|heic`, `--quality 1..100`, `--bpp 8|16`,
  `--icc-type SRGB|DISPLAYP3|ADOBERGB|REC2020|LIN_REC2020`, `--icc-file <icc>`,
  `--icc-intent PERCEPTUAL|RELATIVE_COLORIMETRIC|SATURATION|ABSOLUTE_COLORIMETRIC`,
  `--hdr-gainmap`, `--hdr-pq`, `--hdr-headroom <n>`.
  `--soft-proof <srgb|display-p3|adobe-rgb|rec2020|/path.icc>` (+ `--gamut-warning`) renders a
  ColorSync ICC soft-proof verification frame and reports `soft_proof` (profile,
  `out_of_gamut_pixels`, `out_of_gamut_pct`) in `--log-json`; a bad .icc fails loudly.
  PNG8/PNG16 uses an ARM64 NEON Sub row filter
  and parallel RFC 1951 fast-Huffman encoder with full `iCCP` + `eXIf` chunks and atomic disk writes.
- AI (CoreML, zero fallbacks — install weights once with `blazingtable models install`, else exit `4`
  `MODEL_NOT_INSTALLED`; cross-process CoreML/E5RT access is serialized via `flock`, CPU RAW decode
  overlaps with background CoreML prewarm, SAM 3.1 caches verified fixed-prompt text embeddings on
  disk under `$HOME/.local/share/blazingtable/cache/sam31_text_v1`, and `--json` stdout
  is isolated from Apple framework diagnostics): `--ai-raw-denoise [s]` (Ansel Bayer+X-Trans ANE,
  3-slot async pipelined tiled inference, tone-banded CFA zero-DC shadow neutrality + high-frequency edge detail preservation), `--ai-raw-blend [b]`, `--ai-denoise [s]` (SCUNet RGB GPU),
  `--ai-detail [d]`, `--ai-upscale 2|4` (RealPLKSR print-safe SR with anti-aliased Lanczos-2 downscale prefilter and exact base output geometry on odd portrait heights — always runs after denoise; on high-ISO
  RAW `ISO >= 1600` without active denoise, 4× emits `[UPSCALE_HIGH_ISO_NO_DENOISE]` warning — recommended
  high-ISO print recipe: `--ai-raw-denoise 0.8 --ai-upscale 4`), `--ai-upscale-sharpness [s]` (default `0.0`),
  `--ai-mask subject|background|sky|skin|hair|eyes|teeth|clothes|point:x,y|box:x0,y0,x1,y1|text:<prompt>|exemplar:x0,y0,x1,y1`
  (SAM 3.1 + BiRefNet v2; strict parser fails fast exit `3` with `[UNKNOWN_AI_MODE]` / `[INVALID_AI_MASK_ARG]` /
  `[MISSING_AI_PROMPT]` and zero output file written), `--ai-mask-out <png>` and `--ai-mask-overlay <jpg|png>`
  (honor `--width`/`--height` to match rendered geometry; default preview scale when omitted; `op: "ai_mask"`
  `export_png` in grades stays canonical sensor-sized), `--ane`.
- AI masks are `ashift`/`lens`-aligned (v0.9.3): the SAM/BiRefNet preview snapshot and the
  canonical sensor matte share the Stage 2.5 geometry (rotation/shear/lensshift + Brown-Conrady
  k1/k2 + pixel aspect), so `ai.*`, `text:` and `exemplar:` masks stay pixel-tight on the
  graded composition; renders without geometry warp are bit-identical to v0.9.2.
- Mixed-light architectural surfaces: prefer an open-vocabulary `text:` mask over whole-scene
  `ai.background` (e.g. `text:floodlit brick wall` cleanly isolates the floodlit wall while
  `ai.background` also grabs the dark wooden door and blue-lit stone steps beside it).
- Native RAW & optics: vendored LibRaw 0.23+ decodes Sony A7 V (`ILCE-7M5`, `ARW 6.0` compression `32766`)
  natively at exact active sensor dimensions (`7030×4688`) with built-in dual-illuminant calibration and
  native `SubIFD` optical correction tables (`optics.source = "sony_arw_subifd"` on `.ARW`, matched seamlessly across DNG `OpcodeList1/2/3`, `GainMap`, and embedded `DNGPrivateData` Sony SR2 tables when `--auto-lens` is enabled; `opcodes_available` JSON
  telemetry, `[OPTICS_PROFILE_UNAVAILABLE]` warning when `--auto-lens` runs without embedded opcodes).
- Masks: `mask.space` (`"upright"` default | `"sensor"`) honored across EXIF 1/3/6/8 (incl. closed
  `path` polygon fill and `--dump-grade-json`), strict fail-loud validation before coercion in both
  CLI (`--validate`, `render`, `batch`, exit `3` + 0 outputs) and `agent` RPC (`grade.apply`/`patch`/`validate`
  typed RPC error + hints): `shapes[].type` (`ellipse|circle|gradient|brush|path`, rejects `"box"`/`"rect"`
  with `INVALID_MASK_SHAPE_TYPE` + 4-point `path` hint), `shapes[].op` (`union|intersect|intersection|diff|difference`,
  else `INVALID_MASK_SHAPE_OP`), `mask.combine` (`exclusive|inclusive`, else `INVALID_MASK_COMBINE` + hint),
  `mask.blend_mode` (`normal|multiply|luminance|lightness|chroma`, else `INVALID_MASK_BLEND_MODE`), finite
  float32 numerics (`INVALID_MASK_NUMERIC`), and `brush` width (`width` = full width, `rx`/`radius` = half-width,
  default half-width `0.01`; 3-tuple `[x,y,r]` brush points rejected with `INVALID_MASK_BRUSH_POINT`).
  `parametric.hz` strictly `[0.0, 1.0]` (`deg/360`, else `INVALID_PARAMETRIC_HZ_RANGE`), `rasterfile` accepts
  full file `path` + `space: "sensor"|"upright"`, `mask.raster` accepts only `{source, instance, id, invert}`
  and must reference an enabled `op: "rasterfile"` producer (else exit `3` `[INVALID_RASTER_MASK_REF]`),
  and `ai` + drawn/parametric/raster masks compose on the same op.
- Optics/look: `--auto-lens` (needs EXIF), `--auto-grade`, `--match-look <ref...>`,
  `--match-groups`, `--impact`, `--force-match`.
- Warm AI residency: `--ai-cache-mb N` (bounded CoreML Unified-Memory budget, default 2048 MiB),
  `--ai-idle-sec N` (evict a resident model idle for N s, default 600, 0 = never). `render`,
  `batch` and `agent` all share the ONE process-wide residency cache, so a shoot keeps Ansel,
  SCUNet, RealPLKSR 2x/4x, SAM 3.1 and BiRefNet v2 warm instead of reloading them per photo.
  `--log-json` reports it as `ai_cache` (budget, hits, misses, loads, `load_ms_total`,
  `evictions_lru|idle|explicit`, resident models/bytes, `rss_mb`, `peak_rss_mb`).
- Diagnostics: `--log-json`, `--verbose`, `--no-fusion`, `--no-disk-write`.
- Feature cache (`.btcache/`): `blazingtable cache precompute|status|evict|verify|selftest` caches
  LZ4-compressed SAM 3.1 FPN tensors (with global `const_762` dedupe) and BiRefNet v2 mattes in
  sensor space (EXIF 1/3/6/8 warp on read, bounded LRU default 10 GB; disable with
  `BLAZINGTABLE_FEATURE_CACHE=0`). Studio RPC twins: `ai.cache_precompute`, `ai.cache_status`,
  `ai.cache_evict`.
- Multi-instance layer DAG: all 9 core grading ops (`exposure`, `colorbalancergb`, `toneequal`,
  `curves`, `colorslice`, `skinuniformity`, `channelmixerrgb`, `colorequal`, `lut3d`) plus
  `rasterfile` support unlimited ordered masked layers while legacy single-op `.btgrade` documents
  stay byte-compatible on the fused fast path.
- Inverse grading: `blazingtable match --source <frame> --reference <anchor>` (Studio RPC:
  `grade.solve_match`) runs deterministic Metal FP32 projected L-BFGS to emit editable `.btgrade`
  ops (never black-box LUTs) targeting `<1.0` skin ΔE2000 lock across shoot sequences.
  `--style <slug>` is the curated-style handoff: the style supplies skin weight and temperature
  policy (an explicit flag wins), `--style none` escapes, an unknown slug exits `2` listing every
  valid slug, and `--list-styles` prints the 8 curated styles as JSON.
- Build parallelism: `make build` and `make package` automatically run CMake at `JOBS = ncpu - 1`
  (override with `make JOBS=N`) while keeping AI test suites strictly serial (`<= 2` concurrent CoreML renders).

## `.btgrade` sidecars

`.btgrade` is the authoritative grade sidecar. `--sidecar btgrade|xmp|both` (default `btgrade`) adds
an optional portable `.xmp` interoperability subset — `xmp:Rating` (reject = `-1`), `xmp:Label`,
`bt:PickFlag`, `dc:subject` keywords, `crs:Exposure2012`, `crs:WhiteBalance`, `crs:Temperature`,
`crs:Tint`, `crs:HasCrop` + crop rect, `crs:CropAngle` — and never encodes the op array, never
replaces `.btgrade`, and never reads another editor's catalog. With `--write-grade <path>` /
`--out-grade <path>` the companion is `<path>.xmp` (`<stem>.xmp` when `<path>` ends in `.btgrade`);
`--sidecar xmp` writes only the `.xmp`, `both` writes the pair, and an invalid value exits `2`.
`blazingtable help sidecar` is the normative text.

JSON, `format: "blazingtable-grade"`, `version: 1`. `ops[]` is the same declarative array
`--edit-json` accepts: `{"op": "...", "instance": 0, "enabled": true, "params": {...}, "mask": {...}}`.
Multi-instance ops: `exposure`, `colorbalancergb`, `toneequal`, `rasterfile`.

Workflow: `render --write-grade` (or `grade.apply`/`grade.patch` over RPC) → edit JSON → replay with
`render input.btgrade out` → `--dump-grade-json` to inspect resolved defaults. Writes are atomic.
Boundary codes: `GRADE_COERCED` (value clamped), `GRADE_DROPPED` (unknown op dropped),
`GRADE_UNSUPPORTED_OP` (also the `--validate` diagnostic code for unknown ops in an edit spec), `GRADE_UNSUPPORTED_CONSTRUCT` (strict export refuses).

## Agent (persistent JSONL RPC)

```bash
blazingtable agent --store ./store --describe
echo '{"jsonrpc":"2.0","id":1,"method":"doc.open","params":{"doc":"a","path":"shot.dng"}}' \
  | blazingtable agent --store ./store --rpc-file -
```

Methods: `studio.describe|status`, `ai.cache_status|prewarm|evict`, `dust.detect`, `scopes.inspect`,
`doc.open|close|get|log|diff|inspect`,
`branch.create|list|checkout|delete`, `grade.apply|patch|validate|undo|redo|import|export`,
`batch.apply`, `shoot.cull`, `render`, `render.compare`, `ledger.list|verify`.

Warm-AI residency over RPC: `ai.prewarm` (`models: [ansel_raw_denoise|scunet_rgb_denoise|realplksr_2x|realplksr_4x]`
and/or `masks: [{"mode": "subject"|"background"|"sky"|"skin"|"text"|"exemplar"|"points"}]`) loads the
CoreML bundles the shoot needs once; `ai.cache_status` returns the live `ai_cache` telemetry and
`ai.evict` (`model?`) drops idle resident models. `render` and `doc.inspect` results carry the same
`ai_cache` object. Never evicts a model that is running inference, and `--ai-cache-mb` /
`--ai-idle-sec` configure the budget and TTL at launch.

Rules an agent must respect:

- `doc.open` before anything doc-scoped, else `DOC_NOT_FOUND`.
- A freshly opened doc's branch is **unborn**: `doc.inspect` works (returns `unborn: true` plus the
  neutral baseline) but `render` fails with `COMMIT_NOT_FOUND` until `grade.apply` lands the first
  commit. Use `expect_head: "*"` for the first commit, then the returned `commit` hash.
- `grade.patch` entries need `action`: `set|add_instance|remove|enable|disable`.
- `render.compare` takes two refs (`a`, `b`) plus an optional `output` sub-object
  (`{"output": {"width": ..., "height": ..., "format": ..., "quality": ..., "roi": [...],
  "color_space": ..., "bit_depth": ..., "icc_path": ...}}`) and reports `identical` plus both
  `pixels_sha256`. Top-level output fields are rejected with `UNKNOWN_FIELD`; the error names
  `output.<field>` (e.g. pass `width` as `{"output": {"width": 2048}}`).
- `doc.close` releases the doc and its unreferenced decoded source.
- `--max-cached-sources N` (0 = unlimited) and `--cache-mb N` bound memory for big shoots.

## Pro retouch, Pro Color Engine and live scopes (P18)

Five ops, one catalog, one scene-referred Metal FP32 pipeline (`blazingtable schema ops` is the truth;
full parameter/default contract in `references/ops-and-grade.md`):

- `retouch` — non-destructive spot editing: `spots[]` of `{kind, x, y, src_x, src_y, radius, feather,
  opacity, space}` with `kind` `heal` (Poisson gradient-domain blend), `clone` (feathered offset
  stamp) or `remove` (deterministic on-device PatchMatch, `patchmatch_iters` `1..16`), and `space`
  `upright`|`sensor` (sensor spots follow the EXIF flip and crop). It runs in the spatial stage
  **before** the spatial cache, so color scrubs never re-pay it; a `.btgrade` replay is 0-LSB.
  `blazingtable dust-detect <dir|file...>` (and the `dust.detect` RPC) cross-correlates static
  attenuation spots across a shoot strictly read-only and emits sensor-space `heal` spots
  (`--write-grades <out-dir>` writes/merges `.btgrade` sidecars; sources are never touched).
- `curves` — monotone Fritsch-Carlson `luma`/`red`/`green`/`blue` curves plus periodic
  `hue_vs_hue`/`hue_vs_sat`/`hue_vs_luma` hue curves (baked once into a 7 x 256 FP32 LUT).
- `colorslice` — Point Color / Color Slice window with **Subtractive Dye Density** (`density`
  deepens lightness with chroma instead of clipping neon).
- `skinuniformity` — 3D skin manifold pull toward an OKLCH anchor (hue/chroma/luma uniformity).
- `halation` — physical red-orange highlight scatter (`R > G > B`) plus neutral bloom from
  quarter-resolution Gaussian pyramids; radii scale with the working resolution.

All four color ops run in linear Rec.2020 **before** the view transform (`agx`/`sigmoid`/`filmicrgb`),
honor their own `mask`, and are bit-identical no-ops at their defaults.

Display-side (never part of a commit): `--soft-proof <srgb|display-p3|adobe-rgb|rec2020|/path.icc>`
with `--gamut-warning` (ColorSync ICC 3D-LUT proof + out-of-gamut overlay, reported as `soft_proof`
in `--log-json`), and the live GPU Pro Scopes — Vectorscope (123 deg I-line), Luma Waveform and RGB
Parade — exposed as borrowed Metal textures (`bt_studio_get_scope_texture`,
`bt_get_scope_texture`) plus atomic metrics (`bt_studio_get_scope_metrics`, `scopes.inspect` RPC).
`ViewOptions` is display-only: it never alters a commit hash or an exported master pixel.

## Batch and cull

```bash
blazingtable batch shots/*.dng ./out --out-ext jpg --quality 92 --parallel 4 --width 3000 --json
blazingtable cull shots/ --json
```

`batch` runs a byte-bounded 3-stage streaming pipeline (decoded RAW + output ring backpressure),
prewarms the CoreML models the whole shoot needs once (overlapped with Metal init) and keeps them
resident across frames under `--ai-cache-mb` / `--ai-idle-sec`, reports the `ai_cache` telemetry in
`--json`, honors `--budget-mb N` to force the decode/export ByteBudget cap (throttling proof),
honors `--bpp 8|16`, `--quality`, ICC profile/intent, and EXIF metadata across both serial and
parallel paths, uses each `<input>.btgrade` when present, validates every grade before Metal init,
and names every failure in its JSON report (exit 1 if any input failed). `batch --sidecar
btgrade|xmp|both` auto-loads `<input>.btgrade` (authoritative) or, in `xmp`/`both` mode without a
`.btgrade`, the bounded develop fields of `<input>.xmp`; an invalid value exits `2`.

`cull` is read-only on sources and grades: it ranks by Vision face/eye, focus and exposure/WB
telemetry and then runs the deterministic P21 cull policy. Flags: `--strictness
lenient|moderate|strict|extreme` (default `moderate`), `--cull-to-target 10..60` (round-robin,
burst-diverse, never a hard pick of an unresolved frame), `--crop-suggest` (3-5 deterministic crop
candidates), `--auto-triggers` (ISO/noise-gated smart-pipeline plan), `--style-suggest` (the 8
curated styles + choice question), `--fast` (384 px decisional thumb) and `--decisional` /
`--require-model`. Every item keeps the legacy keys (`cull_score`, `pick_flag`, `eyes_open`,
`focus_sharpness`, `raw_sharpness`, `face_count`, `burst_id`) and adds `composite_score`,
`is_burst_winner`, `decision_mode`, `flag`, `star_rating`, `color_label`, `unresolved_review`,
`reasons`, `review_notes`, plus `dhash_64`, `iso`, `horizon_angle_deg` and `subject_box` when
Vision supplied one. `--decisional` drives `hs-decide-1-flash` (MLX Q8, 0 generated tokens, resident
`tools/decide_worker.py` helper) and fails loudly with `[MODEL_NOT_INSTALLED]` (exit `4`) when the
weights or the MLX runtime are absent — `decision_mode` never claims a model that did not answer.
Invalid `--strictness` / `--cull-to-target` / `--sidecar` values exit `2`. `--sidecar xmp|both`
writes per-frame cull `.xmp` sidecars only into an explicit `--write-sidecars <dir>` (never beside
the camera RAW). Undecodable files appear with `ok: false` and a typed `error`, never a crash.

## Verification habits

```bash
blazingtable models verify --json             # verify all 6 canonical CoreML models (exit 4 if missing)
blazingtable schema ops | grep bilat          # bilat params: mode, sigma_r, sigma_s, detail, midtone
blazingtable render --validate g.btgrade      # before a long batch
blazingtable list-ai-models                   # canonical CoreML backends & install status
```

Defaults are read from the engine, never guessed: write a grade with an op and empty `params`, then
`render --dump-grade-json` shows the resolved values (e.g. `bilat` → `mode 1`, `sigma_r 0.5`,
`sigma_s 0.5`, `detail 0.25`, `midtone 0.2`).

Never trust a render you did not check: `--log-json` for `audit.nan_count == 0`, and re-load the
written `.btgrade` (or `doc.inspect` for `metrics.p01..p99`, `shadow_clip_pct`, `sharpness`) before
declaring a grade correct.
