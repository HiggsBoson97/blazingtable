# Blazingtable

**One binary, one authoritative sidecar, 100% Apple Silicon native.** Blazingtable is a from-scratch RAW
and RGB image engine built directly on Metal 4 FP32 compute, Apple Silicon CoreML / ANE (`SAM 3.1 + BiRefNet v2`,
`Ansel` Bayer+X-Trans RAW denoise, `SCUNet` RGB denoise, `RealPLKSR` 2×/4× print-safe SR), the hardware Media
Engine, and `hs-decide-1-flash` (MLX Q8, 0 generated tokens, resident helper `tools/decide_worker.py`; the ANE
path is blocked — see `impossible/ane-full-hs-decide-1-flash.md`) — with zero third-party editor code, zero cheap
fallbacks, zero legacy UI toolkits, and zero ONNX Runtime.

- **Engine version:** `0.9.7` (P16–P27-A: persistent warm-AI shoot residency with Wave 2 oracles, heterogeneous ANE||GPU overlap and a narrowed CoreML lock, pro retouch + programmable color engine + live GPU scopes + ICC soft-proof, smart adaptive 3-tier CI gate with a diff-level comment gate, pre-ingest `.btcache` feature cache + compiled layer DAG + inverse grading, full-codebase audit + FSM hardening + Apple Silicon M4 wins, the `hs-decide-1-flash` MLX Q8 decisional engine with AI culling, Survey Mode, crop/styles and `.xmp` sidecars, warm decisional residency + MLX batching, one-command `hs-decide-1-flash` install + `batch_infer` RPC, Survey reliability + scrub gate + Vision determinism + 100-ARW soak)
- **Target:** macOS on Apple Silicon (arm64, M1/M2/M3/M4+), Metal 4
- **Surface:** one binary — `blazingtable` — plus the native `Blazingtable.app` darkroom
- **Sidecar:** `.btgrade` (JSON, versioned, diffable) is the authoritative native sidecar; `--sidecar btgrade|xmp|both` adds an optional portable `.xmp` interoperability subset (rating, label, keywords, crs develop fields) that never replaces it and never encodes the op array
- **Dependencies:** vendored static `LibRaw 0.23+` (native Sony `ILCE-7M5` `ARW 6.0` / compression `32766`),
  `jpeg-turbo`, Apple frameworks (Metal, MetalKit, CoreML, CoreImage, ImageIO, ColorSync, Accelerate,
  Vision for offline `cull` sharpness/blink scoring only)

---

## Install

```bash
# Build from source (recommended for development)
brew install cmake jpeg-turbo
make build          # core lib + vendored LibRaw + blazingtable + Blazingtable.app + metallib (-j(ncpu-1), JOBS=N to override)
make audit          # otool -L forbidden-library gate + privacy gate + zero legacy fallbacks + repo parity
make check-fast     # CI-safe gate: build + audit + non-AI suites + bench smoke (no CoreML weights)
make test           # C++ kernel tests, every Python suite, bench smoke
blazingtable models install   # download, SHA256-verify & compile the 6 canonical CoreML models
blazingtable models verify --json
make install        # blazingtable + metallib into ~/.local (PREFIX=... to override)
make install-app    # /Applications/Blazingtable.app (APP_DIR=... to override)
make install-skill  # skills/blazingtable -> ~/.empryo/skills/blazingtable
```

`make package` produces a universal arm64 tarball plus SHA256 in `dist/`.

---

## The single binary

```text
blazingtable render   <input> [<grade.btgrade>] <output> [flags]   # single image
blazingtable batch    <input...> <output_dir> [flags]              # 3-stage async pipeline
blazingtable agent    --rpc '<json>' | --rpc-file <path> | --serve | --describe
blazingtable cull     <dir|file...> [flags]                       # read-only shoot culling + decisional policy
blazingtable dust-detect <dir|file...> [--min-frames N] [--json]   # cross-photo sensor dust radar
blazingtable match   --source <frame> --reference <anchor> [--style <slug>]   # inverse grading
blazingtable match   --list-styles                                 # the 8 curated parametric styles
blazingtable bench    [--frames N] [--json] [--out-dir DIR]        # scrub + roofline + export
blazingtable schema   [edit-spec|grade|masks|ops|all]              # machine-readable contracts
blazingtable docs     [--skill] [--reference <name>]               # engine-generated agent docs
blazingtable models   list|verify|install [--model <id|all>] [--json]
blazingtable list-ai-models                                        # canonical CoreML model status
blazingtable version | help [grade|icc-type|icc-intent]
```

Everything is one dispatcher (`src/cli/main.mm`) over adapters that link the same engine, the same op
catalog, and the same `.btgrade` codec, so `blazingtable render --help`, `batch --help`,
`agent --help`, `cull --help`, `models --help` and `bench --help` describe exactly what each subcommand accepts.

Exit codes are shared by every subcommand: `0` success, `1` IO/decode/render/export failure,
`2` malformed command line, `3` grade or edit spec rejected by validation, `4` Metal/AI backend
unavailable or `[MODEL_NOT_INSTALLED]` (zero silent fallbacks).

### `render`

```bash
blazingtable render shot.dng out.jpg                          # camera baseline
blazingtable render shot.dng shot.btgrade out.tiff            # explicit grade
blazingtable render shot.dng out.png                          # auto-loads shot.dng.btgrade
blazingtable render --edit-json draft.json shot.dng out.png   # unsaved draft
blazingtable render shot.dng out.jpg --write-grade shot.btgrade
blazingtable render --validate shot.btgrade                   # validate before Metal init
blazingtable render --dump-grade-json shot.btgrade            # resolved params, all defaults
```

Grades are validated *before* Metal initialises: a bad sidecar fails in microseconds with exit code
`3` and a typed `GRADE_*` diagnostic instead of a half-rendered image. Notable flag groups:

| Group | Flags |
|---|---|
| Geometry | `--width`, `--height`, `--vp WxH`, `--upscale`, `--bpp` |
| Export | `--out-ext`, `--quality`, `--p3`, `--icc-type`, `--icc-file`, `--icc-intent`, `--hdr-gainmap`, `--hdr-pq`, `--hdr-headroom` |
| Soft proof | `--soft-proof <srgb\|display-p3\|adobe-rgb\|rec2020\|/path.icc>`, `--gamut-warning` (ColorSync ICC 3D-LUT proof + out-of-gamut overlay) |
| AI | `--ai-raw-denoise`, `--ai-raw-blend`, `--ai-denoise`, `--ai-detail`, `--ai-upscale`, `--ai-upscale-sharpness`, `--ai-mask`, `--ai-mask-out`, `--ai-mask-overlay`, `--ane` |
| Optics / look | `--auto-lens`, `--auto-grade`, `--match-look`, `--match-groups`, `--impact`, `--force-match` |
| Diagnostics | `--log-json`, `--verbose`, `--no-fusion`, `--no-grade-autoload`, `--no-disk-write` |

Colour management is real: JPEG gets a spliced APP2 ICC profile, PNG an `iCCP` chunk, TIFF tag
`34675`, HEIC a `prof` box — and exported files carry source EXIF (make, model, lens, ISO, aperture,
shutter, timestamp, orientation).

### `agent` — persistent JSONL RPC

```bash
blazingtable agent --store ./studio-store --describe
echo '{"jsonrpc":"2.0","id":1,"method":"doc.open","params":{"doc":"a","path":"shot.dng"}}' \
  | blazingtable agent --store ./studio-store --rpc-file -
```

Methods (`blazingtable agent --describe` is the authority): `studio.describe`, `studio.status`,
`ai.cache_status`, `ai.prewarm`, `ai.evict`,
`doc.open|close|get|log|diff|inspect`, `branch.create|list|checkout|delete`, `grade.apply|patch|
validate|undo|redo|import|export`, `batch.apply`, `shoot.cull`, `render`, `render.compare`,
`ledger.list|verify`. Failures carry a typed `error.data.type` (`DOC_NOT_FOUND`, `BRANCH_NOT_FOUND`,
`COMMIT_NOT_FOUND`, `REVISION_CONFLICT`, `INVALID_PARAM`, `GRADE_UNSUPPORTED_CONSTRUCT`,
`MODEL_NOT_INSTALLED`, `DECODE_FAILED`, `EXPORT_FAILED`, `STORE_FAILURE`). `--max-cached-sources` / `--cache-mb` bound the
decoded-source cache for long shoots; the kernel is the same one the GUI links.

### Warm-AI shoot mode — one CoreML residency cache

```bash
blazingtable agent --store ./store --ai-cache-mb 2048 --ai-idle-sec 600 --serve
blazingtable batch shots/*.dng ./out --parallel 2 --ai-cache-mb 2048 --json
```

Every CoreML bundle (`Ansel`, `SCUNet`, `RealPLKSR` 2x/4x, `SAM 3.1` ImageEncoder/TextEncoder/
Detector, `BiRefNet v2`) is borrowed from ONE process-wide Warm-AI Residency Controller
(`src/silicon/ai_residency.*`): a lease pins a model while its inference runs, and when the lease
drops the model stays warm for the next photo until the Unified-Memory budget (`--ai-cache-mb`,
default 2048 MiB) forces LRU eviction of the coldest idle model, the idle TTL (`--ai-idle-sec`,
default 600 s) elapses, or `ai.evict` asks for it. `render`, `render --session`, `batch` and
`agent` share that one controller, so `render --log-json`, `batch --json`, the `render` /
`doc.inspect` RPC results and `ai.cache_status` all report the same `ai_cache` telemetry
(`budget_mb`, `idle_sec`, `hits`, `misses`, `loads`, `load_ms_total`, `evictions_lru|idle|explicit`,
`resident_models`, `resident_bytes`, per-model `load_ms`/`idle_ms`, `rss_mb`, `peak_rss_mb`).
Warm and cold execution are bit-identical (`0 LSB` pixels, `IoU 1.0` masks), `SAM 3.1` /
`BiRefNet v2` stay strictly on `MLComputeUnitsCPUAndGPU`, and missing weights still fail loudly
with `[MODEL_NOT_INSTALLED]` (exit `4`).

### `batch` / `cull`

```bash
blazingtable batch shots/*.dng ./out --out-ext jpg --quality 92 --parallel 4 --json
blazingtable cull shots/ --json
blazingtable cull shots/ --strictness strict --cull-to-target 25 --crop-suggest --auto-triggers
blazingtable cull shots/ --decisional --fast --sidecar xmp --write-sidecars out/xmp
```

`batch` runs a byte-bounded 3-stage streaming pipeline (N-thread decode, two alternating Metal queues,
and N-thread async export honoring `--bpp`, `--quality`, ICC profile/intent, and EXIF metadata);
it prewarms the CoreML models the shoot needs once and keeps them warm across frames under
`--ai-cache-mb` / `--ai-idle-sec`, and `--budget-mb N` overrides the decode/export ByteBudget cap
for throttling proofs; each input uses its own `<input>.btgrade`. `cull` is strictly read-only (it never writes to the
source tree): parallel ANE face/eye + focus + histogram scoring, ranked JSON output, and every file
that cannot be decoded is reported with a typed `error` instead of aborting the run. The
`shoot.cull` RPC method adds `read_only: true` to the same report.

`cull` carries the P21 decisional policy (`src/core/cull_policy.*`): `--strictness
lenient|moderate|strict|extreme` (default `moderate`), `--cull-to-target <10..60>`, burst winner /
`star_rating` / `color_label` / `flag` / `reasons` / `review_notes` per frame, `--crop-suggest`
(deterministic 3-5 crop candidates), `--auto-triggers` (ISO/noise-gated smart-pipeline plan) and
`--style-suggest` (the 8 curated styles). `--decisional` (or `--require-model`) asks
`hs-decide-1-flash` through the resident `tools/decide_worker.py` helper (MLX Q8, 0 generated
tokens) and fails loudly with `[MODEL_NOT_INSTALLED]` (exit `4`) when the weights or the MLX
runtime are missing — there is no text-only or Vision fallback. Legacy report keys (`cull_score`,
`pick_flag`, `eyes_open`, `focus_sharpness`, `raw_sharpness`, `face_count`, `burst_id`) are
unchanged; the new telemetry adds `dhash_64`, `iso`, `horizon_angle_deg` and `subject_box`.

### `schema` / `docs` — zero doc drift

```bash
blazingtable schema ops               # every op, param, type, default, range
blazingtable schema grade             # .btgrade envelope
blazingtable schema edit-spec         # declarative --edit-json contract
blazingtable schema masks             # mask + blend JSON
blazingtable docs --skill             # agent skill brief generated from the live catalog
```

The op catalog is the single source of truth: `bench/edit_contract.py` fails `make test` if a
documented op or parameter drifts from the engine, or if an engine op is undocumented.

---

## `.btgrade` — the native sidecar

`.btgrade` is the ONE authoritative grade sidecar. P21 adds an optional portable `.xmp` subset
(`src/core/xmp_sidecar.*`, selected with `--sidecar btgrade|xmp|both` in `render`, `batch`, `cull` and
`match`): `xmp:Rating`, `xmp:Label`, `bt:PickFlag`, `dc:subject` keywords, `crs:Exposure2012`,
`crs:WhiteBalance`, `crs:Temperature`, `crs:Tint`, `crs:HasCrop` + crop rect and `crs:CropAngle`. It
never replaces `.btgrade`, never encodes the op array, and no third-party catalog or config is read or
shipped. With `--write-grade <path>` the companion is `<path>.xmp` (`<stem>.xmp` when `<path>` ends in
`.btgrade`); `--sidecar xmp` writes only the `.xmp`, `both` writes the pair, and an invalid
`--sidecar` value exits `2`.

```json
{
  "format": "blazingtable-grade",
  "version": 1,
  "source": {"sha256": "…", "backend": "libraw|ciraw|imageio-rgb", "kind": "raw|rgb"},
  "graph_hash": "…",
  "parent": "…",
  "ledger_head": "…",
  "ops": [{"op": "colorbalancergb", "instance": 1, "enabled": true, "params": {"contrast": 0.2}}],
  "output": {"format": "tiff", "bit_depth": 16, "quality": 92}
}
```

`ops[]` is byte-identical to the declarative `--edit-json` contract, so one sidecar round-trips
through `render --edit-json`, `render --validate`, `render --dump-grade-json`, and the
`grade.*` RPC methods unchanged. Multi-instance ops (`exposure`, `colorbalancergb`, `toneequal`,
`curves`, `colorslice`, `skinuniformity`, `channelmixerrgb`, `colorequal`, `lut3d`, `rasterfile`)
are addressed by `instance` (unlimited compiled layer DAG). Boundary diagnostics are explicit: `GRADE_COERCED`
(clamped into range), `GRADE_DROPPED` (unknown op dropped), `GRADE_UNSUPPORTED_OP`,
`GRADE_UNSUPPORTED_CONSTRUCT` (strict export refuses; `allow_lossy` drops). Writes are atomic
(temp + rename) and the Studio store keeps a hash-chained edit ledger per branch.

---

## Engine architecture

| Layer | What it does |
|---|---|
| **RAW ladder** | Vendored static LibRaw 0.23+ (native Sony A7 V `ARW 6.0` / compression `32766` + dual-illuminant camera calibration, Bayer + X-Trans) → Apple `CIRAWFilter` → typed `DecodeDiagnostic` (`UNSUPPORTED_RAW_COMPRESSION: <Make> <Model> (compression <n>)`) |
| **Demosaic** | Single-dispatch threadgroup-SRAM exact RCD (Bayer) & 6×6 X-Trans, fused with raw-prepare/white-balance |
| **Metal 4 pipeline** | 53-op catalog: `exposure`, multi-instance `colorbalancergb`, `agx`, `sigmoid`, `filmicrgb`, `toneequal`, `colorequal`, `colorharmonizer`, `primaries`, `lut3d`, `bilat`, `blurs`, `grain`, `vignette`, `graduatednd`, `splittoning`, `monochrome`, `negadoctor`, `spektrafilm`, `contrastntexture`, `hazeremoval`, `cacorrectrgb`, `hotpixels`, `ashift`, `lens`, `crop`, `flip`, `borders`, `enlargecanvas`, `dither`, `censorize`, the P18 pro stack `retouch`, `curves`, `colorslice`, `skinuniformity`, `halation`, and more (`blazingtable schema ops`) |
| **Masks** | Parametric (`hz` strictly `[0.0, 1.0]` = `deg/360`), drawn (circle/ellipse/gradient/`brush` with `width`/`rx`/`radius` + default half-width `0.01`/closed-polygon `path`, `mask.space: "upright"|"sensor"` across EXIF 1/3/6/8), strict fail-loud `INVALID_MASK_*` validation before coercion, oriented `rasterfile` (`path` full path + `space: "sensor"|"upright"`), and 12-mode CoreML AI masking (`subject|background|sky|skin|hair|eyes|teeth|clothes|point|box|text|exemplar`) with `combine_ai_and_drawn_mask_f32` composition |
| **Pro retouch, colour & scopes** | Non-destructive `retouch` (cosine `clone`, Poisson `heal`, deterministic on-device PatchMatch `remove` + `blazingtable dust-detect` sensor dust radar), the scene-referred Pro Color Engine (`curves` monotone/periodic spline LUT, `colorslice` with Subtractive Dye Density, 3D `skinuniformity`, physical `halation` + bloom) before the view transform, and display-space live GPU Pro Scopes (Vectorscope with the 123° I-line, Luma Waveform, RGB Parade) + ColorSync ICC soft proofing with an out-of-gamut overlay |
| **Fusion** | Precompiled `MTLFunctionConstantValues` specialisation of one AIR shader-graph kernel per stage/mask bitmask (zero runtime MSL JIT); DAG + dirty-region caching drives interactive scrubbing |
| **AI (Zero Fallbacks)** | Native CoreML (`~/.local/share/blazingtable/models/` via `blazingtable models install`): `SAM 3.1 + BiRefNet v2` (`coreml_sam31_birefnet_gpu`), `Ansel` Bayer+X-Trans RAW denoise (`coreml_ansel_raw_ane`), `SCUNet` RGB denoise (`coreml_scunet_rgb_gpu`), `RealPLKSR` 2×/4× print-safe SR (`coreml_realplksr_2x_gpu`/`4x`). Decisional culling adds `hs-decide-1-flash` (`MLX Q8`, resident `tools/decide_worker.py` helper, 0 generated tokens, single forward pass per typed `[Qn]` request; ANE blocked per `impossible/ane-full-hs-decide-1-flash.md`). Missing weights or runtime fail loudly with `[MODEL_NOT_INSTALLED]` (exit `4`) |
| **Export** | Media Engine HEIC, NEON jpeg-turbo, ARM64 NEON + parallel RFC 1951 fast-Huffman 8/16-bit PNG, TIFF, ColorSync ICC embedding, EXIF/IPTC passthrough |
| **Studio Kernel** | `grade_graph` (schema v3) + hash-chained `edit_ledger` + atomic content-addressed `studio_store`, shared by CLI, RPC and the SwiftUI app through one C ABI |

**Hard invariant:** `otool -L build/blazingtable` and
`otool -L build/Blazingtable.app/Contents/MacOS/Blazingtable` must show **0** matches for
`gtk gdk cairo pango glib X11 OpenGL OpenCL onnx lensfun gphoto flickcurl colord libraw MetalFX`. `make audit`
enforces it (plus 0 legacy fallback symbols in `src/`, 0 workstation path strings in the shipped
binaries, no `-ffast-math`, version/schema/link/test-wiring parity) on every run;
`tests/test_p6_independent_blazingtable.py` re-checks it from Python.

---

## Verify it yourself

```bash
make audit                     # forbidden-libs + privacy + no-legacy-fallbacks + repo parity PASS
make check-fast                # CI-safe gate (no CoreML weights needed)
make test                      # C++ kernel tests + all Python suites + bench smoke
blazingtable bench --frames 8 --json | python3 -m json.tool
python3 tests/test_p6_independent_blazingtable.py
```

Numbers matter only on your hardware, so Blazingtable prints them instead of hardcoding somebody
else's: `bench-smoke` reports render/replay time, scrub p50 and full-res export GPU time, and
`blazingtable bench` reports the interactive scrub roofline plus export timings next to peak RSS.
Every performance claim in a release note must name the workload, the hardware, the A/B pair and the
peak RSS.

---

## Known limits (honest list)

1. **Apple Silicon only** — arm64 macOS with Metal 4. No Intel Mac, Linux, or Windows.
2. **Camera support is decoder-bound.** A brand-new camera whose compression neither LibRaw nor
   Apple `CIRAWFilter` understands fails loudly with `UNSUPPORTED_RAW_COMPRESSION` and the
   camera/compression identity; it is never silently substituted by an 8-bit preview.
3. **CoreML task weights are required for AI ops (zero silent fallbacks).** AI masking (`SAM 3.1 +
   BiRefNet v2`), neural RAW denoise (`Ansel`), RGB denoise (`SCUNet`), and 2×/4× print-safe SR
   (`RealPLKSR`) require the canonical CoreML packages installed and SHA-256 verified via
   `blazingtable models install|verify|list`. Missing or tampered weights fail loudly with
   `[MODEL_NOT_INSTALLED]` (exit `4` / JSON-RPC `42205`) and never fall back to a non-neural path.
   (`Vision.framework` is linked only for offline `cull` sharpness/blink, horizon and saliency
   telemetry, never AI masking.) `hs-decide-1-flash` runs `MLX Q8` on the GPU through
   `tools/decide_worker.py`; the ANE path is blocked per `impossible/ane-full-hs-decide-1-flash.md`, so
   `blazingtable cull --decisional` fails loudly instead of substituting a text-only heuristic.
4. **Op coverage is the catalog, not the universe.** `blazingtable schema ops` lists exactly what
   renders; anything else is rejected with a typed diagnostic rather than approximated.
5. **HEIC/HDR gain maps** require hardware and macOS support; other containers fall back to
   SDR profiles with a logged diagnostic.
