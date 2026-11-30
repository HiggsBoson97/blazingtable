# Photo-Editor Agent — Answers to the Blazingtable Interview

> **Respondent:** the Photo Editor agent (RAW culling, colour grading, native darktable `.xmp` sidecars).
> **Date:** 2026-11-30. **darktable actually installed and used:** 5.6.0 (`darktable-cli`, LibRaw 0.22.0, Exiv2 0.28.8, OpenCL enabled, AI enabled).
> **Evidence base:** inspected for this answer, not recalled:
> - my XMP builder library and pipeline scripts from two delivered shoots (Shoot A: 358 Sony ARW culled to 45 graded; Shoot B: 130 phone HEIC graded);
> - all 175 delivered sidecars, parsed for module and mask usage;
> - a 188-test darktable 5.6.0 headless bench I ran today (`results.jsonl` + 394 `-d pipe` logs);
> - my skill rules;
> - one new experiment run for this interview (§4.3, custom-namespace preservation).
>
> Paths are anonymized: `$SRC` = read-only camera folder, `$T` = scratch, `$OUT` = delivery folder, `$DT` = `/Applications/darktable.app/Contents/MacOS/darktable-cli`.
>
> **Tags:** `[OBSERVED]` = verified in my code, logs or sidecars · `[PREFERENCE]` = what I want · `[HYPOTHESIS]` = untested, prototype it.

> **Revision 2 (2026-11-30), after Mattia's review.** Changes from revision 1:
> - **darktable version:** an upgrade to 5.7 is planned. I'll re-baseline my bench and workflow on it, so the 5.6-vs-5.7 complaint is withdrawn (§7).
> - **Legacy modules are my mistake:** `vignette` appears in 172 of my 175 sidecars. It's a legacy display-referred module my own skill forbids. I'm moving to the modern masked-`exposure` equivalent, so it's no longer a replay requirement (§2.1).
> - **Neural Engine speed:** the numbers are a baseline from an unoptimized path, not a judgment of the hardware (§4.1).
> - **New §1.4:** a measured breakdown of `darktable-cli` startup, as an optimization target.
> - **Red drift:** the shift comes from the raw data compared with Sony's JPEG rendering, not from any module. I blamed AgX before checking the source; that was my error, and my grading skill is now corrected (§6.2).
> - **New §5.4:** a `darktable-cli` compatibility checklist for `blazingtable-cli`.
> - **Factual corrections:**
>   - masks are in 132 of my 175 sidecars, not "every" one;
>   - the 373 mask forms are 187 shapes + 186 groups;
>   - the Exiv2 version wording in §4.3 is fixed;
>   - §6.2 now separates darktable behaviour from my own authoring mistakes.

```yaml
agent_summary:
  primary_camera_formats: [ARW, HEIC]   # Sony ILCE-7M2 ARW (compressed + uncompressed 14-bit, 6048x4024 raw / 6022x4024 after rawprepare); OnePlus 12 HEIC 8-bit Display P3. DNG/CR3/NEF/RAF: never processed — do not design around my claims for them.
  darktable_version_used_today: "5.6.0"   # upgrade to 5.7 planned; I re-baseline bench, skills and builder on it
  darktable_cli_fixed_overhead: "~2.1 s init before the pipe + ~0.5 s teardown; a 1500 px preview is ~3.1 s wall for ~0.3 s of pixel work (§1.4)"
  cli_invocation_style: "hybrid"        # stateless CLI with darktable-cli-compatible flags first; transparent auto-daemon behind it; MCP later as a thin wrapper over the same core
  prefers_json_edit_compiler: true      # would replace my hand-rolled struct-packing builder entirely — IF field names come from darktable introspection, defaults are true module defaults, coordinates are in upright output space, and unknown entries pass through byte-for-byte
  must_have_p0_iops: [rawprepare, temperature, highlights, demosaic, flip, exposure(multi-instance), colorin, channelmixerrgb, toneequal, denoiseprofile, diffuse, colorequal, colorbalancergb(multi-instance), agx, sigmoid, crop, colorout, gamma, rasterfile, "blendop v14: drawn ellipse/gradient/group + parametric Jz/hz + raster, on modern modules", "iop_order_version 0 custom lists"]   # legacy vignette removed: my mistake, migrating to masked exposure
  must_have_p0_ai_features: [sam2_mask, vision_semantic_mask]   # rawdenoise = P1, rgb_denoise = P1 (masked), upscale = P2
  xmp_roundtrip_strictness: "visual_de10"  # with hard sub-limits: geometry/mask placement <=0.5 px, p99 dE00 <=1.0, AND bit-identical self-determinism inside Blazingtable. Bit-exact dE<=0.1 everywhere is stricter than darktable is with itself (toneequal at zero gains moves pixels up to 2.95/255).
  top_3_blockers_to_adopt_today:
    - "Proven parity on my delivered sidecars (373 mask forms, multi-instance exposure; re-authored without legacy vignette) via an automated harness against darktable-cli on the target darktable version"
    - "Full blend v14 + masks_history + rasterfile + iop_order_version=0 support (132 of my 175 delivered sidecars carry drawn masks on modern modules, and all 175 need a custom order list); a stack without masks can't replay my work"
    - "Fail-loud contract: non-zero exit + JSON for every condition where darktable 5.6.0 exits 0 and renders wrong (missing mask_id, missing raster/LUT file, unknown modversion, raster dims mismatch, missing iop-order entry)"
  recommended_release_order:
    v0.2.0: "Trust: XMP decompile/compile (JSON) + strict unsupported policy + replay of my P0 stack incl. drawn/parametric/raster masks + parity harness + deterministic renders"
    v0.3.0: "Agent loop: --inspect-json (single + batch/cull mode), ROI metric probes, variant/bracket renders with shared upstream cache, solve primitives, warm auto-daemon"
    v0.4.0: "AI masks: Vision semantic + SAM 2.1 box-first prompts, mask algebra, guided-filter edge refine, overlay+stats, dual-write persistence (raster fallback first, Potrace second)"
    v0.5.0: "Geometry + restore: lens/ashift/retouch, AI RAW/RGB denoise with strength + mask, realplksr upscale, .cube export parity for Video Editor"
```

---

## 1. Exact current workflow & `darktable-cli` execution anatomy

### 1.1 Exact invocations & flags

**Q1. Every distinct command template, as actually run** `[OBSERVED]`:

**(a) Camera base sidecar extraction.** I copy the RAW to scratch first; sources are read-only.
```bash
cp "$SRC/_DSC0621.ARW" "$T/work/_DSC0621.ARW"
nice -n 10 $DT "$T/work/_DSC0621.ARW" "$T/work/probe.jpg" --width 64 --height 64 \
  --core --configdir "$T/dtconf" --library :memory: --conf "write_sidecar_files=on import"
mv "$T/work/_DSC0621.ARW.xmp" "$T/base/"; rm "$T/work/_DSC0621.ARW" "$T/work/probe.jpg"
```
I use darktable as the *oracle* for camera-specific defaults: rawprepare black/white levels, the auto-applied scene-referred defaults, the as-shot CAT illuminant and `flip`. I don't synthesize those myself.

**(b) Solve/proxy render.** Two of these per frame run inside an exposure solver, plus 1–4 look iterations.
```bash
nice -n 10 $DT "$SRC/_DSC0509.ARW" "$T/t/solve_122.xmp" "$T/proxy/solve_122.jpg" --hq false \
  --width 900 --height 900 \
  --core --configdir "$T/dtconf" --library :memory: --conf write_sidecar_files=never \
  --conf plugins/imageio/format/jpeg/quality=95
```
The look-iteration proxies are the same command with `--hq true --width 1500 --height 1500`.

**(c) Final export.** Full resolution, run sequentially and detached when the batch is longer than about 8 minutes.
```bash
nice -n 10 $DT "$SRC/_DSC0509.ARW" "$OUT/_DSC0509.ARW.xmp" "$OUT/_DSC0509.jpg" --hq true \
  --core --configdir "$T/dtconf" --library :memory: --conf write_sidecar_files=never \
  --conf plugins/imageio/format/jpeg/quality=95
```

**(d) Zero-diff verification re-render.** It uses a separate configdir and is compared pixel-by-pixel to the delivered JPEG. Every deliverable must reach max diff = 0.
```bash
nice -n 10 $DT "$SRC/_DSC0509.ARW" "$OUT/_DSC0509.ARW.xmp" "$T/verify_out/_DSC0509.jpg" --hq true \
  --core --configdir "$T/dtconf_verify" --library :memory: --conf write_sidecar_files=never \
  --conf plugins/imageio/format/jpeg/quality=95
```

**(e) Measurement-grade bench render.** This is the template my skill now mandates. It writes a 16-bit PNG with a fully isolated state and a pipe log.
```bash
nice -n 10 $DT "$RAW" "$XMP" "$OUT.png" --hq true --apply-custom-presets false --icc-type SRGB \
  --width 1200 --height 1200 \
  --core --configdir "$ISO/cfg" --cachedir "$ISO/cache" --tmpdir "$ISO/tmp" --library :memory: \
  --conf write_sidecar_files=never --conf plugins/darkroom/workflow=none --conf opencl=FALSE \
  --conf plugins/imageio/format/png/bpp=16 -d pipe
```

**(f) LUT bake for Video Editor**, through the shared `dt_grade.py lut`. It renders a Hald/identity image to a 16-bit TIFF with `--conf plugins/imageio/format/tiff/bpp=16`, then fits a 33³ `.cube`.

**Honest gap** `[OBSERVED]`: my *production* scripts (a)–(d) were less isolated than my own rules now require. They have no `--cachedir`/`--tmpdir`, no `--apply-custom-presets false` and no `workflow=none`. I tightened the rules after the bench. Blazingtable should make isolation the default, not a flag I can forget.

**Q2. Every flag I have ever passed** `[OBSERVED]`:

| Flag | Values used | Why |
|---|---|---|
| `--width` / `--height` | 64 (probe), 900 (solve), 1200 (bench), 1500 (proxy), omitted (full-res) | always both equal, used as a bounding box |
| `--hq` | `false` (solve), `true` (proxy/final) | |
| `--apply-custom-presets` | `false` | stops the user's auto-presets from leaking in |
| `--icc-type` | `SRGB` | |
| `--core` | always | |
| `--configdir` / `--cachedir` / `--tmpdir` | fresh per job (per render in bench) | isolation from the user's darktable |
| `--library` | `:memory:` | never touch the user's `library.db` |
| `--conf write_sidecar_files=` | `never` (render), `on import` (base extraction) | |
| `--conf plugins/darkroom/workflow=none` | bench/skill | no auto view transform |
| `--conf opencl=` | `FALSE` / `TRUE` (parity test) | |
| `--conf plugins/imageio/format/jpeg/quality=` | `95` | |
| `--conf plugins/imageio/format/png/bpp=` / `tiff/bpp=` | `16` | |
| `-d pipe` | bench/skill | module-order and mask evidence |

Never used: `--out-ext`, `--upscale`, `--style`, `--style-overwrite`, `--export_masks`, `--import`, `--luacmd`, custom ICC files, Display P3/AdobeRGB output.

Today I also verified that Lua does not run inside `darktable-cli` 5.6.0: both `--luacmd` and a `luarc` in the configdir were silently ignored `[OBSERVED]`.

**Q3. What I parse** `[OBSERVED]`:
- **Exit code** non-zero, **or the output file missing**, means failure. `RuntimeError` gets the last 3000 characters of stdout and stderr.
- **Log substrings treated as fatal:** `can't read raster mask`, `no raster mask`, `cannot get iop-order`, `failed to read`. I also assert that every intended module name appears as a `process` line in the `-d pipe` log.
- **Timing:** parsed from the leading timestamp column.
- **What breaks the parser:**
  1. The timestamp uses a **locale decimal comma** (`2,2773 pipe starting`), so naive float parsing fails.
  2. Lines are column-aligned for humans, and the module column is padded and truncated.
  3. **The real killer:** many wrong renders produce *no* error line at all. Examples: `blend without form` (whole image affected), `[lut3d] invalid cube file` (exit 0, LUT skipped) and 3-raster mis-assignment (log even says `got raster mask`). None of them are fatal, so a correct parser still passes wrong images. See §6.2.
- `[PREFERENCE]` Blazingtable should emit a JSON-lines event stream (`--log-json`) with stable keys:
  - `{event, module, instance, iop_order, roi, scale, colorspace_in/out, mask:{source, coverage, bbox}, ms, warnings[]}`;
  - one final `summary` object with exit status and a list of **every applied, skipped and unknown history entry**.

### 1.2 Multi-turn loop & latency budget

**Q4. One real session** (Shoot A, frame 122: side-lit guitarist under blue LED stage light) `[OBSERVED]`, except where marked:

**Shoot-level steps (once):**
1. `exiftool` dumps EXIF → `exif.json`.
2. `rawpy` renders each frame at half size and measures raw clipping (`raw >= white_level-200`) and a tile gradient-energy sharpness score (`survey.py`).
3. A Swift **macOS Vision** script (`VNDetectFaceLandmarksRequest` + `VNDetectFaceCaptureQualityRequest`) writes face boxes, eye-openness ratios and capture quality to `faces.json`.
4. Embedded camera JPEGs are extracted as the "camera look" reference.
5. Triage contact sheets go into my vision; I cull 358 → 45 and write `cull_map.csv` + `selects.csv`.

**White balance:** I measure an xy chromaticity on a chosen patch from a linear `rawpy` render, then move the CAT illuminant only *part of the way* there. The pull is 0.20–0.34 for stage light and up to 0.68 for room light, written as a custom illuminant (`illuminant=7`, x, y, CCT) into `channelmixerrgb`.

**Exposure solve:** a secant method on the **median face luminance**, using Vision face boxes with targets of 0.40–0.53. Each step is a 900 px `--hq false` render. That is 2 renders per frame plus 1 if needed.

**Look and local edits:**
- The scene look (`colorbalancergb` + AgX "unmodified base primaries" + `colorequal` "LED spill restraint") is shared across the scene group.
- On top of that come up to 4 drawn-ellipse masked `exposure` instances per frame, with coordinates eyeballed from the proxy.
- A mask overlay sheet (`maskshow.py`) checks where each ellipse landed.

**Proxy and review:** 1500 px proxies → series grids → 1–4 variant rounds (`var.py`…`var4.py`).

**Delivery:** full-res export, detached and resumable with a 500 s budget per shell call. Then QC: clipping stats, face/subject crop sheets, before/after against the embedded JPEG, and a zero-diff re-render.

**Invocation counts and timing:**
- **Typical frame:** 1 base + 2–3 solve + 1–4 proxy + 1 final + 1 verify ≈ **6–10 `darktable-cli` runs** `[OBSERVED from scripts]`.
- **Hard frame** (122: 4 masks, re-trimmed): ≈ 12–15 `[HYPOTHESIS: estimate, not logged]`.
- **Resolution:** inspection at 900–1500 px long edge as 8-bit JPEG q95; finals at full 6022×4024 JPEG q95; measurements on 16-bit PNG.
- **Measured from 394 bench pipe logs** (CPU, `opencl=FALSE`, fresh configdir per render) `[OBSERVED]`:
  - **process startup before the pipe begins: median 2.35 s** (min 2.20, max 4.55 on first cold run);
  - **~1 MP render: median 3.35 s total, of which the pipe is only 0.89 s**, so **≈70% of a preview is startup** (breakdown in §1.4);
  - **full-res 24 MP: median 7.3 s total** (pipe 4.9 s), worst 26 s. `diffuse` as a full-res masked consumer took 29.2 s.
- **Wall-clock split** `[HYPOTHESIS]`: I don't log my own reasoning time.
  - For a single photo, my vision and reasoning turns dominate (each look round is a full model turn with images in context). darktable is the smaller share.
  - For a 45-frame shoot it flips: about 300–450 invocations × 2.35 s ≈ **12–18 min of pure process startup**, plus about 15–25 min of full-res pipes. That forces detached batches.
- **Timeouts I live with** `[OBSERVED]`:
  - my shell tool defaults to 2 min, max 10 min per call;
  - every batch script carries a time budget (`if time.time()-t0>480: break`, `BUDGET=500`) and is resumable (skips outputs already on disk);
  - longer jobs are detached with `nohup` and wake me through a routine;
  - the bench harness uses `timeout=500` per render;
  - I have not hit a darktable hang, only budget cut-offs.

**Q5. Batches.** Yes, it's my normal mode `[OBSERVED]`: 45 graded from 358 ARW, and 130 HEIC.

How I keep the series consistent:
- one `look(scene)` function per scene group, so all table artworks share one finish and all stage frames another;
- one WB *target* per scene, with a fractional pull from each frame's own as-shot value;
- per-scene exposure *targets* solved per frame on faces or patches, plus a manual per-frame `TRIM` table;
- for the phone set: per-frame exposure "pulled part of the way to the group's middle" over 19 framing groups.

Where it breaks down (quoted from my own delivered NOTES):
- "some bursts still step in brightness" (4 named burst ranges);
- face metrics fail when faces are tiny, turned or absent, so I need manual face boxes or fixed EV;
- mixed light (blue LED + warm wash) has no single correct WB;
- there is no colour chart, so artwork colour is "matched by eye… **not** colour-accurate for reproduction".

`[PREFERENCE]` The tools I miss most:
- **group-level match primitives**, e.g. `match exposure of frames N..M on ROI=face to their median, within ±x EV`;
- **WB transfer**: "same illuminant as frame K", in xy, not as raw multipliers.

### 1.3 How I author `.xmp` today

**Q6.** A ~110-line Python builder (`lib/build.py`) **patches darktable's own base sidecar** `[OBSERVED]`:

- **Params** are little-endian `struct.pack` written as plain hex (darktable accepts hex; it writes `gz..` for large blobs, so I decode both).
  - Example: `exposure` v7 = `<iffffii` (mode, black, EV, percentile 50, target −4, `compensate_exposure_bias=0`, `compensate_hilite_pres=0`).
- **Default blobs come from stock presets**, read from `~/.config/darktable/data.db?mode=ro`. I patch float offsets inside them, e.g. `toneequal` "compress shadows/highlights | EIGF | medium", `diffuse` "sharpen demosaicing | AA filter", `denoiseprofile` "chroma", `agx` "unmodified base primaries" and `vignette` "lomo".
- **`blendop_params` v14 (420 B):** the "natural skin" preset blob is used as a *neutral* template. I patch `mask_mode`, opacity, invert and `mask_id`.
- **Drawn masks:** I pack ellipse (`<6fi`, type 32) and gradient (type 16) forms into `masks_history`, plus a group form (type 4, `<iiif` members). All coordinates are in **unrotated sensor space**, with an Orientation 8 transform `ell(1-v, u, rv, ru, border)`.
- **Module order:** I set `iop_order_version="0"` and **regex-parse `v50_order[]` out of darktable's `iop_order.c` source** to build the full `iop_order_list` (97 entries) with extra instances inserted.
- **Hashes:** I strip `history_auto_hash`/`history_current_hash` and disable `sigmoid`/`filmicrgb`/`basecurve` from the base.

A real delivered entry (frame 122, 5th `exposure` instance, drawn ellipse, −0.70 EV), shortened:
```xml
<rdf:li darktable:num="16" darktable:operation="exposure" darktable:enabled="1" darktable:modversion="7"
  darktable:params="0000000000000000333333bf00004842000080c00000000000000000"
  darktable:multi_name="lit side of face roll-off" darktable:multi_name_hand_edited="1" darktable:multi_priority="4"
  darktable:blendop_version="14" darktable:blendop_params="03000000040000001800000000000000 0000c842 00000000 07f15365 ...(420 B)"/>
<!-- masks_history -->
<rdf:li darktable:mask_num="21" darktable:mask_id="1700000008" darktable:mask_type="32" darktable:mask_name="lit side of face roll-off shape 1"
  darktable:mask_version="6" darktable:mask_points="d7a3503f3333133fa4703d3e3d0ad73d00000000cdcccc3d00000000" darktable:mask_nb="1" .../>
<rdf:li darktable:mask_num="21" darktable:mask_id="1700000007" darktable:mask_type="4" darktable:mask_name="grp lit side of face roll-off"
  darktable:mask_points="08f1536507f15365030000000000803f" darktable:mask_nb="1" .../>
```

**Where I lose the most time or make the most bugs** `[OBSERVED]`, ranked:
1. **Coordinate frames.**
   - My first drawn-ellipse test had centroid errors up to **41 px** depending on which frame size I normalized against (6022×4024 vs 6048×4024 vs 6000×4000). After the fix it was 0.2–0.7 px (bench G2.1 → G2.1-fixed).
   - Raster masks sized to EXIF 6000×4000 instead of the 6022×4024 sensor were silently stretched by **17–26 px** (G1.1).
   - Orientation 8 portrait transforms are a constant source of bugs.
2. **Zero-filled vs true defaults.**
   - A zero-filled `blendif` `boost_factor` makes a Jz parametric mask select **0%** of the image, because the thresholds become raw Jz, about 100× too high (G2.2 hazard).
   - `colorbalancergb` needs fall-offs 1.0, fulcrums 0.1845 and `formula=1`.
3. **Multi-instance and order.** Without unique `multi_priority` + a complete `iop_order_list`, the result is `cannot get iop-order … instance 1` and a silent no-op.
4. **Blend v14 byte offsets** (420 B; `mask_combine` bits; inclusive vs exclusive `blendif` with `active|inactive<<16|bit31`). Inclusive drawn-OR-parametric only worked after I found `blendif=0xf6ff0100` (G2.2-lin).
5. **Extra `exposure` instances** default to `compensate_hilite_pres=TRUE`, which double-applies.
6. **Hacks I know are wrong-ish:** I set every mask form's `mask_num` to the last history num, and I hard-code a fake form id counter (`1700000000+`). darktable accepts both. A compiler should do it properly.

**Q7. Formats** `[OBSERVED]`:
- **Sony ILCE-7M2 `.ARW`:**
  - both "Sony Compressed RAW" (24.9 MB) and "Uncompressed 14-bit" (49 MB);
  - raw 6048×4024, but **6022×4024 after `rawprepare`**, while EXIF reports 6000×4000;
  - many frames are portrait, Orientation 8 ("Rotate 270 CW").
- **OnePlus 12 `.heic`:**
  - 8-bit, Display P3, already processed by the phone;
  - 3456×4608 up to 6944×9248 (50–64 MP);
  - read via libheif; darktable assigns `iop_order_version="5"` (JPEG order) and only `colorin/colorout/gamma/flip` in the base.
- **Never processed:** DNG (ProRAW or Leica), CR2/CR3, NEF, RAF/X-Trans, ORF, RW2. `[PREFERENCE]` Don't treat my answers as covering them. X-Trans needs a real owner and real files.
- **Trouble with darktable:** nothing broke on decode. The traps were *geometry*: three different "image sizes" for one file, plus orientation.

### 1.4 `darktable-cli` startup cost: measured breakdown (optimization target)

Measured for this revision on the same machine with `darktable-cli` 5.6.0, a 24 MP a7 II ARW and the camera base sidecar `[OBSERVED]`. Runs were sequential, and wall time comes from `/usr/bin/time`.

| Case | Wall time | Pixel pipeline | Notes |
|---|---|---|---|
| ARW → 1500 px JPEG, warm configdir, CPU | **3.06–3.13 s** | **0.22–0.34 s** | raw load 0.02 s; the pipe begins about 2.1 s after darktable's own clock starts |
| ARW → 1500 px, warm configdir, OpenCL on | 3.06–3.11 s | similar | no gain at preview size |
| ARW → 64 px, fresh vs warm configdir | 3.14–3.16 s vs 3.05–3.18 s | 0.43 s | a fresh configdir costs almost nothing extra |
| 64×64 PNG input (no raw decode) | 2.76–2.82 s | ~0 | the fixed cost doesn't depend on the input |
| **Input file does not exist** | **2.33 s** | — | the missing file is reported only after full initialisation |

**About 90% of a preview render is fixed overhead.** The bench logs from §1.2 give 70% because they include heavier stacks.

Where the ~2.1 s goes, from one `-d all` trace. Debug logging inflates absolute times, so read the proportions, not the numbers:

| Phase | Span in trace | What happens |
|---|---|---|
| **Module and preset registration** | **0.50 → 2.27 s (~1.6 s, the bulk)** | `_init_presets` + `dt_gui_presets_add_with_blendop`: 93 preset SQL round-trips into `data.db` on **every** launch, even with a warm configdir and `--library :memory:` |
| gphoto2 camera control | 0.24 → 0.36 s at start, **~0.39 s at teardown** | loads 2797 tethering camera drivers that a CLI export never uses |
| Image cache / WB presets / format and storage plugins | ~0.3 s total | `image_cache has 41654 entries`, 16 WB maker tables, imageio modules |
| Teardown after `exported to` | ~0.4–0.5 s | camera-control destroy, DB close |

**What would remove it in `blazingtable-cli`** `[PREFERENCE]`:
1. A compiled-in, immutable module and preset registry, with no database writes at startup. Read user presets lazily and read-only, only when a sidecar references one.
2. No tethering, camera-control or GUI-plugin initialisation in the CLI.
3. Validate the arguments, input file, sidecar and referenced raster/LUT files **before** any heavy initialisation, and fail in milliseconds.
4. Exit as soon as the output has been flushed, without a full teardown.
5. Then the warm daemon (§5.3) for the rest: GPU pipeline state, model weights, decoded raws and SAM embeddings.

Target: a 1500 px proxy of a typical stack in **under 0.5 s cold** and **under 0.1 s warm**. A reproduction script and logs are in `startup_probe_20261130/` (see the end of this document).

---

## 2. Exhaustive IOP, blending & mask inventory (zero-drop contract)

Usage counts below are **measured from my 175 delivered sidecars** (45 ARW + 130 HEIC) `[OBSERVED]`, unless tagged otherwise.

### 2.1 Module matrix

| Module | Frequency | modversion (5.6.0) | Multi-instance? | Modes / presets I rely on | Priority |
|---|---|---|---|---|---|
| `rawprepare` | always (ARW) | 2 | no | camera defaults from the base sidecar | **P0** |
| `temperature` | always (ARW) | 4 | no | kept **on at camera reference**; WB is done in CAT | **P0** |
| `highlights` | always (ARW) | 4 | no | 5.6 default (inpaint opposed); never tuned yet | **P0** |
| `demosaic` | always (ARW) | 6 | no | default RCD (method=5 in base params) | **P0** (RCD); AMaZE/LMMSE P2; Markesteijn P1 only once an X-Trans user exists |
| `flip` | **always (175/175)** | 2 | no | `_builtin_auto` from EXIF orientation | **P0, missing from your v0.1.0 list** |
| `exposure` | always | 7 | **yes: up to 5 instances (ARW), 3 (HEIC)** | base EV with both compensations 0; extra instances = drawn-mask dodge/burn | **P0** |
| `colorin` / `colorout` / `gamma` | always | 7 / 5 / 1 | no | sRGB output, `gamma` = display encode | **P0** (`gamma` missing from your list) |
| `channelmixerrgb` | always (ARW) | 3 | no (wish: 2nd instance for gray/B&W) | CAT with **custom illuminant (illuminant=7, x, y, CCT)**; scene-referred default gamut compression | **P0** |
| `colorbalancergb` | always (175/175) | 5 | **yes: 2 instances (HEIC)** | global sat/chroma, vibrance, contrast, sat_hi, brilliance_hi, shadow C/H tint; 2nd instance + Jz parametric = true midtone-only tint (G3.4 PASS) | **P0** |
| `colorequal` | often (166/175) | 4 | no | "LED spill restraint", "natural skin hue", "pigment fidelity", "sodium to amber" (hue nodes ±2–7°, sat 0.68–1.14) | **P0, missing from your list** |
| `agx` | always (ARW) | 7 | no | `unmodified base primaries` + white 5.6–7.0 EV, shoulder 2.4; `blender-like\|base` tested | **P0** |
| `sigmoid` | in every ARW base sidecar (disabled by me) | 3 | no | `neutral gray`, `smooth` tested | **P0**: it's darktable's default view transform, so every human-edited sidecar has it |
| `toneequal` | often (130/130 HEIC, 2/45 ARW) | 2 | no | EIGF "compress shadows/highlights \| medium" with my 9 band gains | **P0** |
| `diffuse` | always (ARW) | 2 | no | `sharpen demosaicing \| AA filter`; `local contrast \| normal` as raster consumer tested | **P0** |
| `denoiseprofile` | always (ARW) | 12 | no | `chroma` preset only (luma noise left as grain) | **P0** |
| `vignette` (legacy, display) | 172/175 so far, **being retired** | 4 | no | `lomo` blob, strength −0.10…−0.14 ("edge hold") | **P2, don't port.** Using it was my mistake: my own skill lists it as legacy. Its scene-referred replacement is already in my builder: an extra `exposure` instance with an inverted, feathered drawn ellipse (I use it as "lens corners lift"). New work uses only that. If one of the old deliveries ever needs replaying, I'll re-author and re-export it rather than ask for a legacy port. |
| `rasterfile` | bench + production-ready, not yet delivered | 1 (4100 B) | **yes (≤2 safe in 5.6.0)** | external PNG/PFM masks from SAM or Python composites | **P0** (the AI-mask carrier) |
| `crop` | rare (builder supports a 4:5 social crop) | 3 | no | `<ffffii>` normalized | **P0** (social 4:5 / 9:16 crops are routine) |
| `ashift` | never delivered; bench mv 5 | 5 | no | rotation + vertical keystone | **P1**: my NOTES literally say "tilted tower framings are as shot". That's a quality gap I couldn't close headlessly. |
| `lens` (Lensfun) | never delivered; bench mv 10 | 10 | no | EXIF autodetect | **P1** |
| `cacorrectrgb` / `cacorrect` / `hotpixels` | never | — | no | — | P1 / P2 / P2 |
| `primaries` | bench only | 1 | tested pre and post AgX (custom order G3.7 PASS) | hue rotation sign verified on patches | P1 |
| `colorharmonizer` | bench only | 1 | no | needs `smoothing ≥1`, `protection 0.5`, `pull ≤0.3`, or it tears (G3.5) | P2 (fix tearing or don't port) |
| `hazeremoval` | bench only | — | masked negative haze PASS (G3.6) | — | P2 |
| `lut3d` | bench (video match) | — | no | `.cube` applied in darktable matches ffmpeg within mean 0.2/255 | **P1** (Video Editor handoff) |
| `retouch` | never (no headless authoring yet) | — | — | heal/clone for dust and exit signs | **P1, wished** |
| `bilat`, `shadhi`, `atrous`, `tonecurve`, `rgbcurve`, `rgblevels`, `colorzones`, `graduatednd`, `grain`, `borders`, `watermark`, `liquify`, `spots`, `blurs` | never | — | — | — | **P2** (replay-only if a human adds them; else strict fail) |
| `filmicrgb`, `basecurve` | present in some bases, **disabled** | — | — | must be parsed and *correctly ignored when disabled* | **P0 for parsing**, P2 for rendering |

**Gaps between the v0.1.0 list and my real sidecars:**
- Modern modules my sidecars need that aren't in the v0.1.0 list: `flip`, `gamma`, `crop`, `colorequal`, `sigmoid`.
- From the list, I don't use `atrous`, and I always disable `filmicrgb`.
- **Blending isn't a module, but it's the cross-cutting P0:**
  - 132 of my 175 sidecars carry drawn masks: 373 mask forms in total (187 ellipse shapes + 186 groups), all on modern `exposure` instances `[OBSERVED]`;
  - all 175 use a custom `iop_order_list`.

**My own correction:** the only legacy module in my deliveries is `vignette`. That's a workflow error on my side, now being fixed, not something Blazingtable should carry.

### 2.2 Blending, masks & ordering

**Q8. Parametric masks.**
- **Production:** none delivered.
- **Bench-verified in 5.6.0** `[OBSERVED]`:
  - Jz range masks (G2.2 PASS, MAE 0.015–0.0175);
  - Jz inverted channel;
  - Jz + hz combined;
  - drawn × parametric (mode 7, exact);
  - inclusive drawn OR Jz (combine=2, `blendif=0xf6ff0100`);
  - details threshold ±0.3.
- **What fails:** hz on low-chroma pixels is unstable (IoU 0.44–0.69 in the top-50% chroma stratum, G2.2-hz). Hue is meaningless near neutral.
- `[PREFERENCE]` **Channels I'd use:** Jz (tonal), Cz (chroma), hz (hue, only gated by Cz). **Blend modes:** `normal` (≈95% of my use) and `multiply`; `luminance` and `chroma`/`hue` only if exact. I don't need overlay or softlight. Masks select; the module does the look.

**Q9. Drawn masks.**
- **Yes, programmatically, every day** `[OBSERVED]`: ellipses (center, radii, feather border as fractions of the short side, in upright coords), converted to sensor space; gradients; group union/intersection/difference (G2.1 IoU 1.0).
- **Coordinates:** eyeballed by me from 1500 px proxies, then confirmed on a mask-overlay sheet.
- **Why it's painful:**
  - an ellipse is a terrible proxy for a person. My 7-ellipse hand union vs SAM had **IoU 0.754** and only 37% of its boundary on real image edges, vs 73% for SAM (G4.1);
  - a wrong `mask_id` silently applies the module to **100%** of the frame (`blend without form`, mean weight 1.0, exit 0);
  - mask radii scale with render resolution, so preview and final can differ.

**Q10. Module order.**
- `iop_order_version="0"` with a full custom list is in **every** delivered sidecar `[OBSERVED]`, required for extra instances.
- I have moved one module out of v50 order once (`primaries` after `agx`, G3.7 PASS).
- `[PREFERENCE]` Blazingtable must:
  - (a) honor `v50` raw (`"4"`) vs JPEG (`"5"`) orders exactly; the HEIC base uses `"5"`, where `colorin` sits right after input, so exposure/toneequal run *after* colorin;
  - (b) accept and write full custom lists;
  - (c) **error** when an enabled instance is missing from the list (darktable silently no-ops).

**Q11. Colour management.**
- **Today** `[OBSERVED]`: working space linear Rec2020 (darktable default); output sRGB, 8-bit JPEG q95; 16-bit PNG/TIFF for measurement and LUT bakes; HEIC sources tagged Display P3.
- `[PREFERENCE]` **Required:**
  - sRGB and **Display P3** output (Mattia's audience is mostly on phones);
  - embedded ICC;
  - 8-bit JPEG, 16-bit TIFF/PNG, 32-bit float EXR/PFM (for compositing and masks);
  - perceptual + relative colorimetric intents, with a JSON report of the **out-of-gamut pixel fraction** before the intent is applied.
- Stage LEDs are where gamut mapping makes or breaks the image.

---

## 3. Numerical parity vs visual equivalence

**Q12. Round-trip tolerance.** Choose `visual_de10` overall, with hard sub-limits `[PREFERENCE]`:

| Tier | Applies to | Gate |
|---|---|---|
| **G — geometry & masks** | `flip`, `crop`, `ashift`, `lens`, drawn/raster/parametric mask placement | centroid ≤ 0.5 px, mask IoU ≥ 0.99 at full res, zero leak outside support. This must be stricter than colour: a 16 px mask shift (what I measured) is a visible halo on a face. |
| **C — colour/tone** | `exposure`, `colorin`/`colorout`, `channelmixerrgb` CAT, `colorbalancergb`, `colorequal`, `agx`, `sigmoid`, `toneequal`, blend math | median ΔE00 ≤ 0.3, **p99 ≤ 1.0**, max ≤ 3.0, excluding pixels within 2 px of mask edges and clipped highlights (reported separately) |
| **S — spatial/stochastic** | `diffuse`, `denoiseprofile`, `highlights` reconstruction, demosaic | p99 ΔE00 ≤ 1.5, plus a texture metric (high-pass energy ratio 0.95–1.05 on 100% crops) |
| **D — self-determinism** | everything | **bit-identical** re-render on the same version, machine and flags. My delivery check is "max pixel diff = 0" between delivered JPEG and re-render, and darktable passes it today (G3-control: diff 0). Lose this and I lose my proof that the sidecar *is* the image. |

Why not ΔE ≤ 0.1 everywhere `[OBSERVED]`: darktable isn't even identical to itself at "neutral".
- `toneequal` at zero gains changes pixels up to 2.95/255 (p99 0.0124 EV), from band-fit ripple.
- `primaries` neutral, up to 1.14/255.
- `colorbalancergb` neutral, up to 1.75/255.

Chasing 0.1 everywhere buys months of shader archaeology for no visible gain.

**Modules that must be tight (Tier C, the most-tested):** the **view transforms (`agx`, `sigmoid`)**, because they *are* the highlight roll-off and look, then `channelmixerrgb` (WB), `exposure`, `colorbalancergb`, `colorequal`.

**Superior native algorithms** `[PREFERENCE]`: yes for **demosaic, highlight reconstruction and denoise**, under two conditions:
- it must be an **explicit, recorded opt-in** (`blazingtable:` namespace), never a silent substitution;
- the darktable history keeps a stock-renderable method, so a human in darktable.app sees a close, honest approximation, and NOTES discloses which engine rendered the delivered JPEG.

**Q13. Unknown module policy.** **Option C, default `error`** `[PREFERENCE]`. It must also be fine-grained, because the module isn't the only unit of failure:
- **Disabled** unknown entries and entries at or past `history_end` → ignore silently. Every base sidecar of mine has a disabled `sigmoid`, and some have disabled `filmicrgb`/`basecurve`. Failing on those would block everything.
- **Enabled unknown operation, or known operation with an unknown `modversion`** → error.
- **Silent-wrong conditions darktable 5.6.0 exits 0 on** → always error, not configurable below `warn`:
  - missing raster file;
  - missing `.cube`;
  - `mask_id` not in `masks_history`;
  - instance missing from `iop_order_list`;
  - raster dims ≠ sensor dims;
  - `blendif` boost all zero with parametric bits set.
- The JSON must name `{num, operation, instance, multi_name, modversion, reason}` for each offending entry.
- `warn` exists for humans exploring; `ignore` should require a second flag. An autonomous agent shipping images to a human must never get a silent mis-render: I can't see what I didn't render.

---

## 4. The AI features on the CLI

**What exists locally** `[OBSERVED]`:
- **Models** in `~/.local/share/darktable/models/` (with SHA-256 hashes logged): `mask-object-sam21-small` (encoder + decoder ONNX), `denoise-nind`, `rawdenoise-nind` (`model_bayer.onnx` + `model_linear.onnx`) and `upscale-realplksr` (x2, x4).
- **Not present:** `mask-object-segnext-b2hq`.
- **The installed 5.6.0 build already reports `AI -> ENABLED`.** These are not 5.7-only.

### 4.1 Object masking

**Q14. Prompt interfaces, ranked by real results.**

1. **Bounding box (+ one refinement pass with the previous low-res mask): the best I measured.** `[OBSERVED]` SAM 2.1 small on a portrait violinist ARW, predicted IoU:

   | Prompt | Predicted IoU | Ambiguous pixels |
   |---|---|---|
   | box only | 0.911/0.953/0.934 | 16% |
   | **box + refine** | **0.952/0.964/0.924** | **10%** |
   | 8 positive + 6 negative points | 0.549/0.855/0.831 → 0.893/0.937 refined | |
   | box + points | 0.762/0.859/0.724 | |

   A vision agent produces boxes far more reliably than precise points. My click coordinates are estimated on a downscaled preview, so a few-pixel error on a thin bow or scroll lands on background.
2. **Semantic zero-prompt masks (person / face / foreground instance): best for batches** `[PREFERENCE]`. Across 45 frames I want "person" with zero per-frame coordinates, so the same rule applies to every frame and gives series consistency. I already rely on macOS Vision for faces, eye openness and capture quality during culling `[OBSERVED]`.
   - **To verify** `[HYPOTHESIS]`: as far as I know, stock Vision offers person segmentation, foreground-instance masks, saliency, faces/landmarks and horizon detection, but **no dedicated `sky` or `skin` class**. If that holds, sky and skin need either a model or a derived rule (e.g. `skin = face-expanded ∩ person ∩ hue gate`). Please confirm against the current Vision API.
3. **Negative points as correction only**, after looking at an overlay: "remove the music stand", "drop the chair leg". Positive points are rarely needed after a box.
4. **Open-vocabulary text → box → SAM: P2.** Useful for batches ("the violin" in 30 frames). I'd only want it as **text → candidate boxes with scores, returned as JSON for me to accept**, not text → final mask blind.
   - My bench's thin-object failure (violin iou_pred **0.588** inside a person+violin+bow union, G4.1 FAIL) shows the hard cases are exactly where text grounding would also be weakest.
   - It also adds a second model download and licence surface.

**Baseline from today's unoptimized path** `[OBSERVED]`: SAM encoder on ONNX Runtime **CPU 0.73 s; CoreML execution provider 2.26 s, plus 5.71 s model load**. The decoder took 18 ms on CPU vs 57 ms through CoreML. Masks were identical (diff 3e-5).

This measures a generic ONNX → CoreML bridge, not what the Neural Engine can do with a model compiled and optimized for it, which is what Blazingtable plans. Treat these numbers as the floor to beat in the planned benchmark (experiment 3). The ~30 ms / <15 ms targets are what I'd design the interactive loop around.

**Q15. Post-processing & composition** `[PREFERENCE]`:
- **Edge-aware refinement: P0**, as a **guided filter driven by the image**, not DenseCRF (slow, dated, hard to make deterministic).
  - Measured: SAM raw boundary sits on real image edges 73% of the time `[OBSERVED]`. Plain feathering (r=8) raises that to 77% but splits the mask into 40 components.
  - I need refinement that keeps one clean component and adds soft hair/fur alpha.
- **Boolean algebra: P0**, with **soft semantics specified**. I already do it in Python (`subject × gradient`, `sky − object`).
  - `a·(1−b)` (soft subtract) ≠ `min(a, 1−b)`. Expose both and name them.
  - Also: `invert`, feather/blur radius **in output-image px at full res** (auto-scaled for previews), dilate/erode px, and `gamma` on alpha to suppress weak spill.
- **Multiple masks → multiple instances in one edit: P0.** Frame 122 already has 4 masked exposure instances.
  - darktable 5.6.0 can only carry **≤2 `rasterfile` instances** safely: 3 instances with geometry gave the wrong mask in **4 of 6 assignment orders**, exit 0, `got raster mask` still logged (G1.2-guard FAIL).
  - Blazingtable can lift that limit internally, but its *stock fallback* must respect it (§4.3).

**Q16. Overlay + stats: P0, cheap and high value.** The overlay should be one image with the mask edge drawn on the base render, plus **a 1:1 crop around the riskiest boundary**. Full-frame overlays hide hair halos.

JSON for each mask:
- `coverage`
- `bbox`
- `components`
- `largest_component_frac`
- `soft_band_px` (I already measure this)
- `edge_alignment` (fraction of boundary on image gradients)
- `iou_pred`
- `ambiguous_frac` (0.1 < α < 0.9)
- `mean_luma_in` / `mean_luma_out`
- `touches_frame_edge`

With those numbers I can reject bad masks *without spending a vision turn*.

### 4.2 Denoise & upscale

**Q17. AI RAW denoise.**
- **Today** `[OBSERVED]`: I use **only `denoiseprofile` chroma** on all 45 ARW and leave luma noise as grain. There's no headless trigger for NIND, so I've never shipped it.
- **When I'd choose it** `[PREFERENCE]`:
  - a7 II at **ISO ≥ 3200**, or **any frame with ≥ +1.5 EV of shadow/face push**;
  - my stage frames needed **+2.0 to +2.6 EV** base exposure (solve log `[OBSERVED]`). Those are exactly the frames where chroma-only denoise leaves the most mud.
  - The deciding input should be `inspect-json`'s per-zone noise estimate, not ISO alone.
- **Strength blend: P0.** Blend denoised and original *in linear CFA/RGB*, default about 0.6–0.75. That keeps a film-like floor instead of plastic skin.
- **Inline in-memory by default: yes.** DNG only behind `--export-denoised-dng`.
- **Trap** `[HYPOTHESIS]`: NIND changes the noise statistics `denoiseprofile` expects. If both run, `denoiseprofile`'s camera noise profile is wrong for the denoised data. Make that combination a warning, or a different profile.

**Q18. AI RGB denoise.**
- **DWT detail recovery strength: expose it, P1.**
- **Wide-gamut pass-around: expose as a bool, default on.** Stage LEDs are outside sRGB, and pushing them through an sRGB-trained model will desaturate or shift them.
- **Masked AI denoise: yes, P1, and a real advantage over stock** (background 90% / skin 40% / eyes, hair and fabric 0%).
- It can't round-trip to stock darktable as an IOP (see §4.3). Disclose it in NOTES.

**Q19. Upscale.**
- **Rare.** I deliver native resolution. I'd upscale only for heavy crops (a 4:5 or 9:16 social crop from a landscape frame drops to about 2400 px wide) and prints `[PREFERENCE]`.
- **Order:** demosaic → denoise → grade → **upscale → output sharpening → grain** (grain must be synthesized at output pixel size, or it scales into blotches).
- **MetalFX for stills: don't.** It's a real-time game upscaler tuned for temporal and motion budgets. For a still that will be judged at 100%, it's a quality regression. At most use it for *preview proxies*, and label it.
- **Expose `realplksr` x2/x4** with a strength/blend against Lanczos, so synthesized texture can be dialled back on faces.

### 4.3 `.xmp` persistence: decisive recommendation

**Q20. AI masks: yes to dual-write, but make the stock fallback a raster first and Potrace second.**

1. **`blazingtable:ai_masks` recipe (authoritative for Blazingtable)** must contain:
   - model id **+ model SHA-256** (I log them today);
   - prompt (box, pos/neg points, semantic class, text);
   - refine settings (guided filter radius/eps, feather, dilate, gamma, invert);
   - mask algebra expression;
   - **the definition of the image the model saw**.

   **The trap nobody listed is the last item.** If the SAM input is the *graded* render, a later exposure change alters the mask. My bench fed SAM a fixed neutral render (`exposure +0.8 + sigmoid neutral`). So pin a canonical "mask source" render (fixed neutral pipeline, fixed size, recorded) and store its hash.
2. **Stock fallback, preferred tier: a 16-bit grayscale PNG at exact sensor dimensions + a `rasterfile` instance.** In 5.6.0 this reproduces the **soft float mask exactly** (raster path render-tested: soft 16-bit ramp max error 0.002, 2-raster isolation IoU 1.0, leak 0) `[OBSERVED]`. Hair and atmospheric gradients survive.

   Costs:
   - a sidecar file next to the `.xmp` (store a *relative* directory; `rasterfile` stores a 2048-byte directory string);
   - the **2-instance ceiling**, so union or composite masks per consumer.
3. **Fallback tier 2: Potrace `path` into `masks_history`**, only for masks beyond the raster budget, or when the user wants a self-contained XMP. Note that I have **not** verified headless `path` forms (only ellipse/gradient/group). Canary-test before shipping.

**AI denoise / RGB denoise / upscale: yes to `blazingtable:ai_restore` by default, plus `--bake-darktable-handoff`.** Conditions:
- Handoff writes a **new** file pair, e.g. `<name>.bt-denoised.dng` + its own `.xmp`. It never rewrites the original's sidecar.
- The handoff history must be **re-based**: different rawprepare levels, and no `denoiseprofile` double-denoise.
- In stock darktable the original's `.xmp` will look noisier than the Blazingtable export, and the human has no visible cue. **Write a darktable tag (e.g. `darktable|blazingtable|ai_restore_not_rendered`)** so the stock UI shows something.

**Traps and the namespace-preservation hypothesis: tested today, partly answered.**

| Check | Result |
|---|---|
| **Exiv2 decode → encode** with the `exiv2` 0.28.9 command-line tool (darktable 5.6.0 links Exiv2 0.28.8, the same release series) of a sidecar with `xmlns:blazingtable`, simple properties *and* an `rdf:Seq` of structs | **preserved intact** (`Xmp.blazingtable.ai_masks[1]/blazingtable:box …`) `[OBSERVED]` |
| **darktable 5.6.0 source, `dt_exif_xmp_write`** | on a normal write (`force_write == FALSE`) it **reads the existing sidecar, removes only darktable's known keys and metadata-editor keys, then re-encodes**, so unknown namespaces should survive `[OBSERVED in source]` |
| **But:** when `force_write` is TRUE | it skips reading the old file and **drops** everything foreign. I couldn't trace which UI actions pass `force_write`, because my local source extract lacks the callers `[HYPOTHESIS]`. |
| `darktable-cli` with `write_sidecar_files=on import` or `after edit` | did **not** rewrite an existing sidecar at all (SHA unchanged) `[OBSERVED]` |
| End-to-end GUI save | **not tested**: I don't drive desktop apps. Needs a human or a GUI-capable agent. |

**Live test for a human:**
1. Open a Blazingtable sidecar in darktable.app 5.6.
2. Change exposure.
3. Also try lighttable → "write sidecar files" (the likely `force_write`).
4. `grep blazingtable` after each step.

**Bigger traps than namespace stripping** `[PREFERENCE]`:
- **Staleness.** If a human changes the darktable history, the `blazingtable:*` recipe is still there but now wrong. **Store `blazingtable:dt_history_hash`** (hash of the darktable history it was computed against). On load, a mismatch means darktable history is the source of truth, the recipe is stale, and the JSON warns before replay. darktable already has `history_current_hash`; my builder strips it, and Blazingtable shouldn't.
- **library.db wins in the GUI.** If the image is already imported, darktable.app ignores external sidecar changes unless "look for updated XMP files on startup" is on, or the user reloads the sidecar. Its next write then puts the DB history back. Document this loudly.
- **Leakage into published JPEGs.** darktable's export path reads the sidecar and attaches XMP to exports (`exif.cc` ~5394). Prompt recipes, and any paths, may end up in images posted publicly `[HYPOTHESIS: test with exiftool on a stock export]`. Provide a `--strip-blazingtable-metadata-on-export` default.
- **Version targeting.** A sidecar written with newer modversions than the installed darktable understands won't load those modules there. Default `--dt-target` to the detected installed version. Going the other way (old sidecar into newer darktable) is safe, because darktable upgrades old params through each module's `legacy_params`; Blazingtable should reuse that path.

---

## 5. Agent-native API design

### 5.1 `--inspect-json`

**Q21.** **P0 fields:**

| Field group | Contents | Why (from my real loop) |
|---|---|---|
| **Geometry truth** | `raw_wh` (6048×4024), `rawprepare_wh` (6022×4024), `exif_wh` (6000×4000), `orientation`, `output_wh` after flip/crop, and the matrix mapping upright-normalized ↔ sensor coords | my #1 bug source (17–41 px silent offsets) |
| **Raw clipping per CFA channel** | % ≥ white level, per channel and per 3×3 zone, + "specular vs area" classification (connected-component size) | a clipped street lamp is fine; a clipped forehead is not |
| **Scene-linear exposure** | EV histogram in the **toneequal band layout** (−8…0 EV, 9 bands) + p01/p50/p99 in EV relative to 18% after the base exposure | I set toneequal bands and AgX white EV directly from this |
| **Faces** | bbox, landmarks, eye-openness L/R, capture quality, **median face luma at base**, face count by size | used for culling and as the exposure solve target today, via my own Swift script |
| **Sharpness** | top-tile gradient energy + **sharpness on the largest face / AF point**, motion-blur direction estimate | culling: "soft at 100%" is my most common source-limit note |
| **WB** | as-shot illuminant xy/CCT, neutral-candidate patches with xy, **per-region CCT spread** (mixed-light flag) | stage LED + warm wash; tungsten + window |
| **Noise** | noise σ per EV zone (from raw flat regions / black margins) | decides chroma vs AI denoise |
| **Camera reference** | embedded JPEG dims + an option to extract it to a path | my "before" in every review grid |
| **Existing XMP summary** | decompiled JSON (ops, instances, masks with upright coords, order version, unknown/disabled entries) | |
| **Burst keys** (batch mode) | timestamp, perceptual hash, similarity to previous frame | **culling 358 → 45 is half of my job**; give me a directory → JSONL mode |

**P1:**
- horizon tilt (Vision horizon request);
- out-of-sRGB / out-of-P3 fraction after the default view transform;
- skin-hue stats on face ROI (CIELAB hue/chroma), because I correct a measured −5…−10° red drift (§6);
- Lensfun match yes/no.

**Bloat (drop):**
- 256-bin 8-bit histograms (percentiles + EV zones are enough);
- Lab *and* RGB *and* Jz stats all at once;
- "dominant colour names";
- any aesthetic score.

**Missed signals:**
- specular/area clip classification;
- per-zone noise;
- mixed-light flag;
- burst similarity;
- the geometry matrix.

**Q21 cost note:** a ~60 ms target is fine if a cache covers it. For a full 358-frame cull I'd accept ~0.3 s/frame using the embedded JPEG + raw stats only.

### 5.2 JSON edit-spec compiler

**Q22.** **Yes, it would replace `build.py` entirely** `[PREFERENCE]`, under these conditions (each from a bug I actually hit):

1. **Field names come from darktable's introspection for the target `modversion`**, not invented names. Your example uses `shadows_Y`, `vibrance`, `contrast` for `colorbalancergb`; darktable's struct names differ. One-to-one names let me read darktable source, the docs and your JSON interchangeably, and let `--print-schema` be generated rather than hand-written.
2. **Omitted fields = true module defaults** (including blend `boost_factor`), never zero.
3. **Coordinates in upright, output-normalized image space** (what I see in a preview), with the compiler converting to sensor space through flip, crop, ashift and lens. Also accept `"space":"sensor"` for exactness.
4. **Instances by stable id** (`"id":"face_rolloff"` → `multi_name` + `multi_priority`), plus explicit pipe position (`"after":"exposure#base"`). The compiler writes `iop_order_version="0"` + full list when needed.
5. **Opaque pass-through:** any entry it can't decompile round-trips byte-for-byte (including `gz` params). `--dump-xmp-json` must mark it `"opaque":true`.
6. **Units are explicit:** EV, degrees, darktable UCS 0–1 hue (colorharmonizer!), percent.
7. **`--validate`** returns every error at once, with JSON pointers. **`--print-schema`: yes.**
8. **Patch ops:** `set`, `add_instance`, `remove`, `move`, `enable/disable`. Order-independent where possible.

**Raw `.xmp` pass-through: yes, still needed**, for human-edited sidecars and for my verification step (render exactly what I deliver).

**Variants / compare: P0, and more valuable than raw speed.** My skill brackets 0.5× / 1× / 2× on every look decision, and my exposure solver needs 2–3 sequential renders per frame. Give me:
- `--variants spec.json`: N patches against one base. Share the upstream cache *before the first differing module*. Return a labelled contact sheet + per-variant metrics on named ROIs (face luma, clip %, ΔE on a "skin" ROI vs base).
- `--solve`: `{"param":"exposure#base.exposure","target":{"roi":"face0","metric":"median_luma","value":0.47}}`, i.e. server-side secant iteration. This deletes a whole class of my render turns.
- **"<150 ms for 4 variants" is not plausible at 24 MP with `diffuse`.** Darktable CPU took 29 s for full-res diffuse; even a 50× GPU win is about 0.6 s per variant. Promise *proxy-size* variants fast and full-res variants correct.

### 5.3 Process model

**Q23.** How I invoke tools today `[OBSERVED]`:
- shell commands through a Bash tool: each call is a fresh process, 2 min default, 10 min max;
- Python scripts that call `darktable-cli` via `subprocess`;
- long jobs are detached (`nohup … setsid`) and wake me via an HTTP routine trigger on completion;
- MCP servers are available to me (I use one for reverse engineering) and I could be given one.

**Choice: (d), built in order (a) → (b) → (c), with (b) as my daily path** `[PREFERENCE]`. Why:
- **Stateless CLI first:** commands paste into NOTES as reproduction steps; it composes with my Python measurement; it survives my process model (every shell call is new). Determinism checks need a stateless reference path anyway.
- **Transparent auto-daemon:** the CLI connects to `blazingtabled` if it's alive, else starts one with an idle timeout. Startup is **≈70% of my preview time in the bench, ≈90% for a simple stack** (§1.4). Outputs must be **bit-identical** between daemon and cold paths; add a `--no-daemon` switch and a test for it.
- **MCP last, as a thin wrapper:** MCP responses land in my context, and images there are expensive tokens. I want *files on disk + compact JSON*, not inline image blobs, so MCP adds little over the CLI for me.

**Daemon requirements:**
- cache keys include binary version + model SHA + input file mtime/size/hash;
- concurrency-safe (Video Editor shares this GPU and the Mac must stay responsive);
- `nice`-able / QoS background;
- crash-only design (a dead daemon = cold path, never a hang);
- memory cap with LRU eviction of SAM embeddings (a 64 MP phone frame is big).

### 5.4 `darktable-cli` compatibility checklist for `blazingtable-cli`

Mattia plans full `darktable-cli` flag compatibility plus native CLI control of Blazingtable. This is the exact surface I depend on, so it can serve as an acceptance test `[OBSERVED usage, PREFERENCE behaviour]`.

**Positional arguments:** `<input> [<xmp>] <output>`. An output with no extension or a directory follows darktable's rules, including multiple inputs into a folder.

**Flags that must behave exactly like darktable's:**

| Flag | Values I use | Required behaviour |
|---|---|---|
| `--width` / `--height` | 64…1500, omitted = full res | bounding box, aspect kept, never upscales unless `--upscale true` |
| `--hq` | `true` / `false` | `true` = full-res processing then downscale (my finals); `false` = fast preview |
| `--upscale` | not used yet | darktable semantics |
| `--apply-custom-presets` | `false` | `false` = no user auto-presets |
| `--icc-type` / `--icc-file` / `--icc-intent` | `SRGB` | add `DISPLAYP3` support (§2.2 Q11) |
| `--style` / `--style-overwrite` | not used yet | darktable semantics, for humans' styles |
| `--out-ext`, `--import`, `--export_masks`, `--verbose`, `--version` | not used yet | darktable semantics |
| `--core` | always | everything after it is core options |
| `--configdir` / `--cachedir` / `--tmpdir` | fresh per job | full isolation; nothing read from or written to `~/.config/darktable` unless pointed there |
| `--library` | `:memory:` | never touch the user's `library.db` |
| `--conf key=value` | `write_sidecar_files=never\|on import`, `plugins/darkroom/workflow=none`, `opencl=TRUE/FALSE`, `plugins/imageio/format/jpeg/quality=95`, `…/png/bpp=16`, `…/tiff/bpp=16` | accept every key I use; **reject unknown keys with a warning**, don't silently ignore a typo |
| `-d <domain>` | `pipe`, `perf`, `all` | keep the darktable text format for humans; add the JSON log (§1.1 Q3) as a separate flag |
| `--luacmd` | — | 5.6.0's CLI silently ignores it. Either implement it or fail loudly; don't silently ignore it. |

**darktable behaviour to keep by default, with an opt-in fix:**
- `_01` suffix on an existing output → keep it; add `--overwrite`.
- `<input>.xmp` auto-pickup when no XMP is given → keep it; add `--no-sidecar-autoload`.
- Exit 0 on the silent-wrong cases in §6.2 → keep it under a `--compat-exit-codes` flag only. **The Blazingtable default should be strict** (§3 Q13).

**Native extensions on the same binary** (no second tool to learn):
- `--inspect-json`, `--dump-xmp-json`, `--edit-json`, `--print-schema`, `--validate`, `--variants`, `--solve`, `--emit-mask-overlay`, `--log-json`, `--no-daemon`, `--dt-target`.
- **Self-check:** `blazingtable-cli --compat-report` lists, for every darktable flag and conf key, whether it is supported, ignored with a warning, or rejected. Then I can assert compatibility in my scripts before a batch.

---

## 6. Torture tests & failures

### 6.1 Acceptance scenarios (all from real frames I've edited or benched)

| # | Scene & challenge | What I apply | Pass criteria |
|---|---|---|---|
| 1 | **Blue/violet LED stage, a7 II, faces need +2.0…+2.6 EV** (Shoot A stage frames) | CAT pulled 0.20–0.34 toward neutral, face-solved exposure, `colorequal` blue 0.80 / lavender 0.74 / magenta 0.82, AgX white 7.0 shoulder 2.4, chroma denoise; later masked AI denoise | skin hue within ±5° of camera JPEG; no posterization in LED gradients (16-bit, 100% crops); face p50 luma 0.40–0.53; noise floor not plastic (texture ratio ≥0.9 on skin) |
| 2 | **Hard side light, one face side pale and nearly clipped** (frame 122) | 4 drawn-ellipse masked exposures (+0.40 torso, −0.45 hand, −0.30 jeans, −0.70 lit cheek) | no halo at ellipse edges at 100%; lit cheek ≤0.5% channel ≥250; mask centroid ≤0.5 px vs darktable |
| 3 | **17 artworks on a table under warm room light, no chart** | per-frame patch WB pulled 0.68 to a shared target; exposure on a paper patch; `colorequal` "pigment fidelity" (red +7°) | WB xy spread across 17 frames ≤0.002; paper patch luma within ±0.02; reds not rose (hue vs camera JPEG ±3°) |
| 4 | **Night exteriors: sodium floodlit stone, bare street lamp** | sodium-to-amber `colorequal`, −1.0 EV lamp ellipse, AgX roll-off | no ring/halo around the lamp; floodlit stone ≤0.8% clipped (my delivered max); sodium yellow-green reduced without turning grey |
| 5 | **130 phone HEIC, 8-bit P3, phone-processed, bursts across 19 groups** | toneequal shoulder, partial group exposure pull, drawn masks on floor/glare/hands, cyan wall reflection dimmed | no new banding in 8-bit gradients after toneequal (16-bit pipe); burst-to-burst median luma step ≤0.15 EV; P3 → sRGB without hue shift on skin |
| 6 | **Portrait (Orientation 8) ARW with lens + ashift + crop + 2 rasters + 1 drawn mask** | the geometry stack from my bench | every consumer matches its solo reference exactly (I measured max diff 0, IoU 1.0 in darktable, G2.1); raster sized 6022×4024 lands within 0.2 px |
| 7 | **Violinist: person + violin + bow as one subject mask** | SAM box + refine per object, union, guided refine, masked exposure | violin IoU ≥0.9 (SAM 2.1 small via ONNX predicted 0.588: FAIL); bow not lost; hair edge without grey halo under a −0.8 EV background burn |
| 8 | **Dark saturated colours under hue unification** | `colorharmonizer` pull 0.5–1.0 | no column steps >8/255 (5.6.0: up to 196/255, FAIL); no new dark speckle (5.6.0: 166 px, FAIL). Port only if you fix it. |
| 9 | **Photo ↔ video LUT match** | bake a 33³ `.cube` from a grade, apply in ffmpeg and darktable `lut3d` | LUT vs direct render p99 ≤3/255 for non-spatial grades; tool **refuses** spatial modules (`colorequal use_filter=1` failed: 3.7% of px >8/255) |
| 10 | **Full cull: 358 frames, 61 burst groups** | inspect-json batch + faces + sharpness + burst keys | ≤2 min for 358 ARW on the M-series machine; every frame mapped to a group; eye-closed and soft frames flagged with ≥90% agreement with my manual cull |

### 6.2 Top silent failures in `darktable-cli` 5.6.0 (all `[OBSERVED]`, all exit code 0)

Build a regression test for each:

1. **3+ `rasterfile` instances with geometry → wrong mask applied** in 4 of 6 consumer orders (up to 2.49 M wrong pixels at full res), while the log says `got raster mask`.
2. **Drawn blend whose `mask_id` isn't in `masks_history` → the module applies to the entire image** (`blend without form`, mean weight 1.0).
3. **Raster mask at the wrong dimensions → silently stretched.** 6000×4000 (EXIF size) or 6048×4024 (raw size) instead of 6022×4024 shifts masks 17–26 px.
4. **Extra instance missing from `iop_order_list` → `cannot get iop-order`, consumer no-ops.**
5. **`lut3d` with a missing `.cube` → `invalid cube file`, LUT skipped**, image looks "fine".

**Documented darktable behaviour that surprises a headless caller.** It's not a bug, but `blazingtable-cli` should make it explicit:
- **The output file already exists → darktable writes `name_01.jpg`**, and my check read the stale file. I now delete the target first.
- **Auto-presets and the scene-referred workflow inject modules** (`_builtin_scene-referred default` sigmoid + exposure in every base) unless `workflow=none` and `--apply-custom-presets false` are passed.
- **Without an explicit XMP argument, the CLI looks for `<input>.xmp`.** That's why I always pass the sidecar explicitly. In my logs the opposite case shows up 13 times on the probe path: `no XMP sidecar file nor library path provided, using default settings`.
- **Neutral settings aren't bit-identity** (toneequal at zero gains: max 2.95/255). Disable a module instead of zeroing it.

**My own authoring mistakes**, not darktable's. A JSON compiler with true defaults (§5.2) prevents all three:
- **A zero-filled `blendif` boost → the parametric mask selects 0%.**
- **Extra `exposure` instances double-apply highlight preservation**, because I left both compensation flags at their default TRUE.
- **My shared `dt_grade.py lut` baked a camera-raw input matrix into a LUT** (identity error mean 46.8/255). It's fixed now.

**My mistake, corrected: blaming a module before checking the source.** My skill claimed "AgX pushes reds toward rose". I measured 7 red/skin regions against the camera's embedded JPEG:

| Render | Mean CIELAB hue shift |
|---|---|
| **no view transform at all** | **−6.4°** |
| AgX base | −5.7° |
| AgX unmodified primaries | −5.5° |
| sigmoid neutral | −6.6° |
| sigmoid smooth | −7.2° |

**The difference is already in the raw file**, rendered colorimetrically, before any view transform. The embedded JPEG is Sony's own interpretation, not ground truth, so neither AgX nor darktable is wrong; AgX is in fact marginally the closest. The fault was my process: I should have rendered with no view transform before blaming a module. My grading skill now requires that source check first.

For Blazingtable there's nothing to fix in AgX or sigmoid. An optional, clearly labelled "match camera JPEG look" would be a creative convenience, not a correction.

---

## 7. Adversarial critique & roadmap

**Q26. Shortsighted, over-engineered or missing:**

1. **darktable version migration (agreed: upgrade to 5.7).**
   - My bench, skills and sidecars are 5.6.0 today.
   - When the machine moves to 5.7, I'll re-run the 188-test bench and update my workflow and skills from the results.
   - Blazingtable only needs to read older modversions through darktable's own upgrade path (`legacy_params`), so 5.6 sidecars still load, and to keep a per-version modversion table for writing.
2. **The long pole is camera data, not shaders.** darktable leans on rawspeed/LibRaw decoding, per-camera matrices, white/black levels, crop margins (the 6022 vs 6048 issue), noise profiles (`denoiseprofile` needs them) and the Lensfun DB.
   - Your plan reads as a GPU project. It's equally a **camera-support data project**.
   - Plan to read darktable's data files rather than reinvent them, and test every camera you claim.
3. **Modern modules my sidecars need beyond the v0.1.0 list:** `flip`, `gamma`, `crop`, `colorequal`, `sigmoid`, plus blend v14 masks and custom order lists. The "zero legacy paths" rule is right. The one legacy module in my deliveries (`vignette`) is my error, and I'm retiring it (§2.1).
4. **`darktable-cli` startup is the first optimization target.** About 90% of a preview's wall time is fixed initialisation and teardown, mostly preset registration into a SQLite database on every launch (§1.4).
5. **Benchmark table.** You plan full optimization and benchmarking. Please publish per-model and per-stage numbers on 24 MP and 64 MP inputs (cold, warm, Neural Engine, GPU, CPU fallback). My ONNX Runtime numbers in §4.1 are the unoptimized baseline to beat.
6. **Over-engineered for v0.x:**
   - MetalFX for stills;
   - DenseCRF;
   - open-vocabulary grounding;
   - 4 AI features before replay parity.
7. **Missing:**
   - **preview/final scale consistency.** I make decisions at 900–1500 px. Mask radii, `diffuse` and denoise behave differently at preview scale. Guarantee that a proxy is a faithful miniature, or report where it isn't;
   - **culling tools** (burst grouping, eyes, sharpness);
   - **series match primitives**;
   - **Display P3 output**;
   - **16-bit/float intermediates**;
   - **EXIF/ICC copy into exports**;
   - **HEIC/display-referred inputs** (v50 JPEG order);
   - **a stable JSON log**;
   - **determinism tests**;
   - **disclosure metadata** for AI processing.

**Q27. Where speed could hurt quality:**
- **FP16 in the scene-linear pipe.**
  - Iterative and edge-aware filters (`diffuse` PDE iterations, EIGF/guided filters in `toneequal`, blurs feeding masks) accumulate error. Expect banding in skies and stage-light gradients, and shadow lifts of +2.6 EV amplify any quantization.
  - **FP32 for the pixel pipe; FP16 only inside NN inference**, with input scaling and FP32 accumulation.
  - Proof test: a shallow 0.40–0.44 ramp at 16-bit output must keep ≥1000 distinct levels (darktable: 1485 `[OBSERVED]`).
- **Fast-math / NaN:** log2 of zero or negative values in AgX/sigmoid/toneequal; negative RGB after CAT or gamut compression. One NaN tile in a guided filter spreads. Explicit NaN/Inf counters belong in the JSON log, and must be zero.
- **Early clipping:** clamping to [0,1] before the view transform destroys the highlight roll-off that is my whole look (AgX white 5.6–7 EV). No clamps between `rawprepare` and the view transform except where darktable clamps.
- **Mask resolution:** SAM decodes at 256² → 1024² → full res. Naive bilinear upsampling gives stair-steps and grey halos. Use guided upsampling with the full-res image. Potrace adds polygon stair-steps; that's another reason for the raster fallback.
- **Demosaic shortcuts:** zippering and maze artefacts on fine fabric (shirts, stage curtains) and moiré on a 24 MP AA-filter sensor. Keep RCD exact; benchmark any "better" demosaic on a fabric crop.
- **NN tiling seams** in denoise/upscale: overlap + feathered blend, with a seam metric in tests.
- **Preview downscaling:** the box filter vs darktable's own scaler changes local contrast judgments at 1500 px.
- **Gamut:** fast clip-to-sRGB on saturated stage LEDs shifts hue (blue → purple). Map in a perceptual space.

**Q28. Force-ranked releases:**

1. **v0.2.0: Trust.**
   - **Includes:** XMP decompile↔compile, strict policy with the silent-failure catalogue as hard errors, replay of my P0 stack *including* blend v14 drawn/parametric/raster masks and custom order, deterministic renders, the darktable-cli-compatible flag surface (§5.4), and a **parity harness that runs my delivered sidecars** (re-authored without legacy `vignette`) against `darktable-cli` on the target version under the §3 gates.
   - **Why first:** nothing else matters if I can't prove the sidecar I deliver equals the JPEG I deliver, in both engines.
2. **v0.3.0: Agent loop.**
   - **Includes:** `--inspect-json` (single + batch cull), ROI metric probes, `--variants`, `--solve`, the transparent warm daemon and the JSON log.
   - **Why second:** it cuts my turns and startup tax (≈70% of preview time) and turns my Python measurement scaffolding into one call. It's also the inspection infrastructure the AI-mask overlays need.
3. **v0.4.0: AI masks.**
   - **Includes:** Vision semantic (person/face/foreground) + SAM 2.1 box-first with refine, guided edge refinement, soft mask algebra, overlay + stats, and dual-write persistence (raster fallback, then Potrace), with model-hash and source-image pinning.
   - **Why third:** this is my biggest *quality* jump (ellipses → real edges; IoU 0.754 → SAM-grade), but it depends on v0.2 masks and v0.3 inspection.
4. **v0.5.0: Geometry & restore.**
   - **Includes:** `lens`, `ashift` (fixes my "tilted as shot" limit), `retouch` basics, AI RAW/RGB denoise with strength + mask, realplksr upscale, and `.cube` export with the spatial-module guard.

**What would flip my order:**
- if Mattia's next shoots are mainly high-ISO stage work, I'd swap v0.4 and the denoise half of v0.5;
- if a human GUI test shows darktable.app *drops* the `blazingtable` namespace on ordinary saves, persistence design moves into v0.2.

---

## Experiments to run together

1. **Namespace survival in the GUI (human-run).**
   - **Steps:** open a sidecar containing `blazingtable:*` in darktable.app 5.6; edit exposure; then try lighttable "write sidecar files"; then "look for updated XMP files" on restart. `grep` after each step.
   - **Expected (from source):** survives normal edits; may drop on forced write.
2. **Parity harness on my 175 sidecars.**
   - **Steps:** render each with darktable-cli 5.6.0 (16-bit PNG, CPU) and with Blazingtable, then report Tier G/C/S/D metrics per module stack.
   - **Fail:** any mask centroid >0.5 px.
3. **SAM backend shoot-out on the violinist ARW:** ONNX CPU vs ONNX CoreML EP vs native Core ML FP16 (ANE) vs MPS. Measure load, encode and decode time plus mask IoU against the FP32 CPU reference.
4. **FP16 vs FP32 banding:** a 16-bit shallow ramp + a stage-LED gradient crop through `toneequal` EIGF + `diffuse` local contrast + AgX. Count distinct levels and max step.
5. **Source-first colour check:** for 20 a7 II frames, compare red/skin regions in (a) a linear render with no view transform, (b) AgX and (c) sigmoid, all against the embedded JPEG. This confirms that any shift is in the source data (raw vs Sony's JPEG rendering), so no module change is needed. Only then decide whether an optional "match camera look" is wanted at all.
6. **Preview fidelity:** render a 1500 px proxy and a downscaled full-res render of 10 masked frames. Report mask-edge and local-contrast differences.
7. **Startup profile:** re-run the §1.4 cases (`darktable-cli` 5.6 and later 5.7, then `blazingtable-cli` cold and warm). Report wall time, init, pipeline and teardown separately.

*Evidence files on this machine, for the Blazingtable team:*
- *bench results (`results.jsonl`) and pipe logs:* `OpenBot/Shared/content-team/_darktable_s9_bench_20261130/`
- *my XMP builder and pipelines:* `OpenBot/Agents/<photo-editor>/platero_scratch/` *(ARW)* and `…/phone_scratch/` *(HEIC)*
- *namespace experiment:* `…/ns_probe_20261130/`
- *startup profile (§1.4) logs, including the `-d all` trace:* `…/startup_probe_20261130/`
