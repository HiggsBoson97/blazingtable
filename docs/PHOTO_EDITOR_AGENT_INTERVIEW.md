# Photo-Editor Agent Architecture & Requirements Interview (`blazingtable`)

> **Audience:** This document is addressed directly to the **AI Photo-Editing Agent** (not the human user).
> **Purpose:** We are building **Blazingtable** — a 100% native Apple Silicon (Metal 4 + 16-core Neural Engine + Media Engine) replacement for darktable's RAW processing and AI pipeline. Your answers will directly define Blazingtable's CLI contract, `.xmp` schema, Metal IOP roadmap, and CLI-accessible AI features (`v0.2.0` → `v1.0.0`).
> **Rule of Completeness:** Anything you omit here risks being designed around wrong assumptions or missing from the implementation. Be exhaustive, brutally honest, concrete, and opinionated. Do not be polite — attack every flawed assumption you spot.

---

## 0. Instructions for How to Answer This Interview

Before answering, **inspect your own tools, prompts, helper scripts, recent `.xmp` outputs, and past error logs** rather than answering from memory.

1. **Tag every claim** as:
   - `[OBSERVED]` — directly verified in your own code, prompts, scripts, or saved `.xmp`/log artifacts.
   - `[PREFERENCE]` — your engineering/editing preference for how Blazingtable should work.
   - `[HYPOTHESIS]` — an untested idea we should prototype and benchmark together.
2. **Paste real examples (anonymized)** — exact CLI command lines you actually invoke, real `.xmp` history stacks you generate, and real failure logs you hit with `darktable-cli`.
3. **Never skip hard trade-offs.** Where we present options (A vs B vs C), choose one, explain WHY, and state any conditions that would flip your choice.
4. **Propose live experiments.** Wherever you aren't sure how a feature should behave, write a concrete test case we should run together on real RAWs.

---

## 1. Exact Current Workflow & `darktable-cli` Execution Anatomy

We need to know the **exact mechanical reality** of how you edit photos today.

### 1.1 Exact Invocations & Flags
1. Paste **every distinct `darktable-cli` command template** you execute (preview renders, intermediate diagnostic renders, final exports, batch runs).
2. List **every CLI flag** you ever pass — including `--width`, `--height`, `--out-ext`, `--hq`, `--upscale`, `--style`, `--style-overwrite`, `--apply-custom-presets`, `--export_masks`, `--import`, and **every single `--core --conf key=value` override** (JPEG quality, ICC profile, bit depth, OpenCL flags, `--library :memory:`, `--configdir`, etc.).
3. What **exit codes**, **stdout**, and **stderr** strings do you currently parse or check? What breaks your parser?

### 1.2 Multi-Turn Editing Loop & Latency Budget
4. Walk step-by-step through one full editing session for a single RAW photo (from first sight of the RAW to final approved export):
   - How many turns / `darktable-cli` invocations does a typical photo take? What about a hard photo?
   - What resolution & format do you render during **inspection turns** vs **final export**?
   - How much of your wall-clock time is spent waiting on `darktable-cli` vs your own vision/reasoning?
   - What timeouts do you hit today?
5. Do you ever edit **batches / series of photos** (e.g., 20–200 frames from one shoot that need consistent white balance, exposure, and color grade)? If yes, describe how you currently maintain cross-frame consistency and where it breaks down.

### 1.3 How You Author `.xmp` Edits Today
6. How do you construct or modify `.xmp` sidecars right now?
   - Do you generate `gzXX` (zlib+base64) or hex-encoded binary `darktable:params` blobs via a Python/Node script, patch pre-baked templates, apply `.dtstyle` presets, or something else?
   - **Where do you lose the most time or make the most bugs** when constructing darktable `.xmp` parameters? (Struct byte alignment? Module `modversion` mismatches? `blendop_params` version changes? `masks_history` coordinates? `multi_priority` ordering?)
7. What **camera brands & RAW formats** do you process in practice (e.g., Sony `.ARW`, Canon `.CR2`/`.CR3`, Nikon `.NEF`, Fujifilm `.RAF` X-Trans, Apple ProRAW `.DNG`, Leica `.DNG`, Olympus `.ORF`, Panasonic `.RW2`, JPEG/TIFF inputs)? Any compressed/lossy RAW variants or unusual aspect ratios/crops that gave darktable trouble?

---

## 2. Exhaustive IOP, Blending & Mask Inventory (The Zero-Drop Contract)

The user's directive is unambiguous: **the entire pipeline must be Apple Silicon native — zero slow legacy paths.** To sequence `v0.2.0` → `v1.0.0` without silently dropping a single edit you rely on, give us the complete truth about your module surface.

### 2.1 Complete Darktable Module Matrix
Blazingtable `v0.1.0` currently implements 13 core modules on Metal 4:
`rawprepare`, `temperature`, `highlights`, `demosaic` (RCD), `denoiseprofile`, `toneequal`, `exposure`, `colorin`, `channelmixerrgb`, `diffuse`, `atrous`, `colorbalancergb`, `filmicrgb`, `agx`, `colorout`.

Fill out a complete inventory for **every other darktable module you EVER use (or wish you could use)**:

| Module (`operation`) | Usage Frequency (`always` / `often` / `rare` / `never`) | Exact `modversion` Used | Multi-Instance? (e.g. 2× `exposure`) | Modes / Presets You Rely On | Priority (`P0` blocker / `P1` high / `P2` nice-to-have) |
|---|---|---|---|---|---|
| `crop` | | | | | |
| `flip` / `ashift` (rotate/perspective) | | | | | |
| `lens` (Lensfun distortion/CA/vignette) | | | | | |
| `sigmoid` | | | | | |
| `agx` (exact DT 5.7 math vs `filmicrgb`) | | | | | |
| `colorbalancergb` (4-ways, brilliance, chroma, perceptual saturation) | | | | | |
| `channelmixerrgb` (CAT16 chromatic adaptation, gamut compression) | | | | | |
| `toneequal` (eigf/guided filter, 9-band spline) | | | | | |
| `diffuse` (presets: sharpen demosaicing, lens deblur, local contrast, dehaze) | | | | | |
| `denoiseprofile` (wavelets vs non-local means, camera noise profiles) | | | | | |
| `bilat` / `shadhi` / `hazeremoval` | | | | | |
| `colorzones` / `colorequal` / `primaries` | | | | | |
| `tonecurve` / `rgbcurve` / `rgblevels` | | | | | |
| `lut3d` (`.cube` / HaldCLUT) | | | | | |
| `vignette` / `graduatednd` / `grain` | | | | | |
| `retouch` / `spots` / `liquify` | | | | | |
| `cacorrect` / `cacorrectrgb` / `hotpixels` | | | | | |
| `demosaic` (methods beyond RCD: AMaZE, LMMSE, Markesteijn X-Trans, Dual Demosaic) | | | | | |
| `highlights` (inpaint opposed, reconstruct in LCh, guided laplacians, segmentation) | | | | | |
| `borders` / `watermark` / `framing` | | | | | |
| *(add every other module you ever touch!)* | | | | | |

### 2.2 Blending, Masks & Pipeline Ordering
8. **Parametric masks (`blendif`)**: Do you use parametric masks (e.g., targeting only highlights `Jz`/`L`, skin hues, saturated channels, with feathering/blur/boost)? If yes, which exact channels and blend modes (`normal`, `multiply`, `screen`, `overlay`, `softlight`, `color`, `luminance`, `chromaticity`, `harmonic mean`, etc.)?
9. **Drawn masks**: Do you currently generate drawn masks (`circle`, `ellipse`, `gradient`, `path`, `brush`) programmatically in `.xmp`? How do you compute coordinates today, and why is it painful or limited?
10. **Module order (`iop_order_list`)**: Do you ever use custom module orders (e.g., `v3.0`, `v5.0`, or dragging an instance above/below another module)?
11. **Color management**: What working profile (`linear Rec2020`), output profiles (`sRGB`, `Display P3`, `AdobeRGB`, `Rec2020`, custom `.icc`), rendering intents (`perceptual`, `relative colorimetric`), and bit depths (`8-bit`, `16-bit`, `32-bit float`) do you require?

---

## 3. Exact Numerical Parity vs Visual Equivalence Contract

Be ruthlessly specific here — this governs months of GPU shader engineering.

12. **Stock `darktable.app` round-trip requirement**:
    The user wants edits saved as `.xmp` so future manual tweaks in `/Applications/darktable.app` remain possible.
    - When a human opens a Blazingtable-generated `.xmp` in stock `darktable.app` (5.6/5.7), what visual delta is acceptable? (`ΔE2000 ≤ 0.1` virtually identical, `≤ 0.5` imperceptible, `≤ 1.5` close match?)
    - Which specific modules MUST be **bit-accurate / `ΔE2000 ≤ 0.1` exact ports** of darktable's math (e.g., `exposure`, `colorin`, `channelmixerrgb` CAT16, `filmicrgb` v7, `sigmoid`, `agx`, `colorbalancergb`, `toneequal`, `crop`)?
    - Are there ANY modules where an **objectively superior native Apple Silicon algorithm** is preferable even if it differs slightly from darktable CPU? (For example: highlight reconstruction, demosaicing, or AI denoise.)
13. **Unknown / unimplemented module policy**:
    If an `.xmp` contains a module Blazingtable doesn't support yet, what should `blazingtable-cli` do?
    - **Option A:** Fail loudly with non-zero exit code + structured JSON listing the exact unsupported operations (strict safety, zero silent mis-renders).
    - **Option B:** Warn in JSON stderr and skip unsupported ops unless `--strict` is set.
    - **Option C:** Configurable (`--on-unsupported=error|warn|ignore`), defaulting to `error`.
    Which do you want as default for an autonomous agent, and why?

---

## 4. Deep Dive: All 4 Darktable 5.7 AI Features on the CLI

We audited darktable 5.7.0's source code (`data/ai_models.json`, `src/common/ai/`, `src/develop/masks/object.c`, `src/libs/neural_restore.c`) and found **4 AI systems**, all currently trapped behind GTK GUI panels even though their inference cores are headless:
1. **AI Object Masking** (`mask-object-sam21-small` SAM 2.1 Hiera Small & `mask-object-segnext-b2hq`)
2. **AI RAW Denoise** (`rawdenoise-nind` — pre-demosaic Bayer CFA & X-Trans linear)
3. **AI RGB Denoise** (`denoise-nind` — post-grade tiled denoiser + DWT wavelet detail recovery)
4. **AI Super-Resolution Upscale** (`upscale-realplksr` — 2× / 4× super-resolution)

On Apple Silicon M4, we can run all four natively as **CoreML `MLProgram` (FP16 on the 16-core Neural Engine)** over zero-copy `IOSurface → MTLTexture`, PLUS built-in zero-download **macOS Vision ANE** models (`subject`, `person`, `face`, `sky`/saliency) and **Apple MetalFX Spatial Upscaling**.

### 4.1 Feature 1 — AI Object Masking (How Do YOU Want to Prompt & Refine Masks?)
14. As a vision-capable editing agent, **which mask-prompting interfaces will actually produce the best real-world edits for you?** Rank and critique ALL of these:
    - **Semantic zero-prompt masks** (built-in macOS Vision ANE, ~30 ms, zero coordinates needed): `subject` (foreground instances, selectable by instance index), `person`, `face`, `skin`, `sky`, `background` (`invert(subject)`).
    - **SAM 2.1 geometric prompts** (you inspect a preview image and emit normalized coordinates `[0..1]`):
      - Bounding box: `box=[x1,y1,x2,y2]`
      - Positive & negative click points: `pos=[[x,y],...]`, `neg=[[x,y],...]`
      - Multi-turn refinement: inspect rendered mask overlay → add corrective `pos`/`neg` click → re-decode in `< 15 ms` (reusing cached SAM image embedding!).
    - **Open-vocabulary text prompts** (e.g., `"the red jacket"`, `"violin"`, `"wedding dress"`, `"wet asphalt"` via GroundingDINO / CLIPSeg / Florence-2 / OwlV2 → bounding box → SAM 2.1 on ANE!): Would text-to-SAM be a game-changer for you, or do you prefer supplying your own vision-derived `(x,y)` / `box` prompts directly (or BOTH)?
15. **Mask post-processing & composition**:
    - Do you need **DenseCRF / guided-filter edge refinement** (crucial for hair, trees, fur, translucent edges)?
    - Do you need **boolean mask algebra** (`subject AND NOT face`, `sky MINUS buildings`, `AI_mask INTERSECT parametric_luminance_mask`), **feathering/blur radius**, **dilation/erosion (expand/contract px)**, and **invert**?
    - Do you need to **attach different AI masks to different IOP instances in one edit** (e.g., Mask A = `sky` → `exposure -0.8 EV` + `colorbalancergb`; Mask B = `subject` → `exposure +0.4 EV` + `diffuse sharpen`; Mask C = `face` → gentle `denoise` + skin-hue protection)?
16. **Mask inspection feedback**:
    - When you generate an AI mask, do you want an optional `--emit-mask-overlay overlay.jpg` (semi-transparent magenta/green overlay + mask coverage % + bounding box + confidence score in JSON) so you can **visually verify the mask before applying destructive color grades**?

### 4.2 Feature 2, 3 & 4 — AI RAW Denoise, AI RGB Denoise & AI Upscale
17. **AI RAW Denoise (`rawdenoise-nind`)**:
    - When do you choose AI RAW denoise vs darktable's analytical `denoiseprofile`? (ISO threshold? Shadow push EV? Estimated noise floor?)
    - Do you want strength/blend control (e.g., blending 0–100% denoised CFA with original CFA to preserve natural film-like micro-grain instead of plastic skin)?
    - Should it run **inline in-memory pre-demosaic** (zero disk round-trip, instant graded export) by default, with an optional `--export-denoised-dng` flag only when you explicitly want an archival denoised DNG?
18. **AI RGB Denoise (`denoise-nind` + DWT detail recovery)**:
    - Darktable's `restore_rgb.c` includes **wide-gamut preservation** (passing out-of-sRGB-gamut colors around the model) and **DWT wavelet detail recovery** (strength slider). Do you need both exposed as CLI/JSON parameters?
    - Would you ever apply AI RGB denoise **selectively through an AI mask** (e.g., denoise background at 90%, subject at 30%, eyes/hair at 0%)? *(Note: stock darktable cannot do masked AI denoise at all — Blazingtable can trivially do this on GPU!)*
19. **AI Super-Resolution Upscale (`upscale-realplksr` 2×/4× + MetalFX)**:
    - When do you upscale in your workflow? (Heavy crops? Print masters? Web delivery?)
    - Should upscale run **before or after** final sharpening/grain, and should we expose both `realplksr` (maximum texture synthesis on ANE) and `metalfx` (ultra-fast `< 4 ms` clean spatial upscale on GPU)?

### 4.3 The Critical `.xmp` Persistence Trade-Off (We Need YOUR Technical Opinion!)
The user prefers saving AI edits in `.xmp` so future edits remain possible. Here is the exact technical tension we uncovered in darktable 5.7's source code:

- **AI Masks**: Stock darktable's `object.c:1115` converts the float raster mask into **Potrace vector `path` polygons** inside standard `masks_history`. That makes the `.xmp` 100% readable by stock `darktable.app`, **BUT** Potrace vectorization loses fine soft edges (hair, fur, atmospheric gradients) and loses the original SAM prompt points.
- **AI RAW Denoise, AI RGB Denoise, AI Upscale**: Stock darktable **has NO IOP for these** — it bakes new `.dng` / `.tiff` files! So storing them non-destructively in `.xmp` requires a custom namespace (e.g., `xmlns:blazingtable="http://blazingtable.org/ns/1.0/"`). Blazingtable will replay them non-destructively from `.xmp` forever, **but stock `darktable.app` will silently ignore custom `blazingtable:*` tags** unless a baked DNG/TIFF is also exported.

20. **Give us your decisive recommendation on `.xmp` persistence for all 4 AI features:**
    - For **AI Masks**: Should Blazingtable **dual-write** into `.xmp`:
      1. Full lossless **prompt recipe** (`model`, `box`, `pos`/`neg` points, `semantic_type`, `crf`, `feather`, `invert`) in `blazingtable:ai_masks` (so Blazingtable replays the exact full-precision float raster mask on GPU with zero polygon loss AND allows future prompt refinement), **AND**
      2. Standard Potrace-vectorized `path` fallback in `darktable:masks_history` (so stock `darktable.app` still opens a usable mask immediately)?
    - For **AI RAW Denoise / RGB Denoise / Upscale**: Should Blazingtable store the exact non-destructive parameters in `blazingtable:ai_restore` inside `.xmp` by default, AND provide a `--bake-darktable-handoff` flag that emits a stock-darktable-compatible denoised `.dng` + `.xmp` whenever the human wants to continue in stock `darktable.app`?
    - What traps do you see with `.xmp` compatibility (e.g., what happens if the human later edits the `.xmp` in stock `darktable.app` and darktable rewrites/strips unknown XML namespaces? **TEST HYPOTHESIS: Does stock darktable preserve unknown RDF namespaces on `.xmp` save?**)?

---

## 5. Agent-Native Superpowers & API Design (10× Better Than `darktable-cli`)

Don't just recreate a 2012 human CLI — tell us what interface would make you **10× faster, 10× more accurate, and 10× cheaper in tokens**.

### 5.1 `--inspect-json` Pre-Edit Diagnostic Mode
21. If you could run a single **~60 ms** command `blazingtable-cli photo.ARW --inspect-json --preview /tmp/prev.jpg --preview-size 1024` BEFORE making your first edit decision, **what exact JSON fields would eliminate guesswork and cut your editing turns in half?**
    Consider and add to this list:
    - Full EXIF (camera, lens, focal length, aperture, shutter, ISO, metering, EV bias, flash, orientation)
    - Raw sensor diagnostics: **pre-demosaic channel clipping %** (`R/G/B` blown highlights vs true recoverable headroom in stops!), black-floor / shadow noise floor estimate (SNR per zone), dynamic range in EV
    - Post-base-render histogram (256-bin or 16-zone luminance + RGB + Lab stats, p01/p05/p50/p95/p99, skin-tone pixel distribution, dominant color cast / CCT & tint estimate)
    - **Automatic ANE scene understanding** (in the same ~60 ms call!): detected foreground subject bounding boxes, person/face bounding boxes + eye positions + exposure on faces vs background (instant backlit portrait detector!), horizon tilt angle estimate, blur/sharpness map (in-focus subject check!)
    - Existing `.xmp` summary (parsed into human/agent-readable JSON instead of opaque `gzXX` blobs!)
    Which of these are **must-have P0**, which are **noise/bloat**, and what critical signals did we miss?

### 5.2 Declarative JSON Edit-Spec ↔ Darktable `.xmp` Compiler
22. Right now, editing `.xmp` files means dealing with darktable's versioned C structs compressed into `gzXX` zlib+base64 binary blobs.
    What if `blazingtable-cli` accepts a **clean, typed JSON edit spec (or incremental JSON patch)** — e.g.:
    ```json
    {
      "base_xmp": "photo.ARW.xmp",
      "ops": [
        { "op": "exposure", "instance": 0, "exposure": 0.45, "black": -0.002 },
        { "op": "exposure", "instance": 1, "exposure": -0.9, "ai_mask": { "type": "sky", "feather": 24 } },
        { "op": "colorbalancergb", "vibrance": 0.12, "contrast": 0.08, "shadows_Y": -0.03 },
        { "op": "ai_rawdenoise", "model": "rawdenoise-nind", "strength": 0.75 }
      ],
      "write_xmp": "photo.ARW.xmp"
    }
    ```
    — and **Blazingtable itself compiles that JSON into 100% binary-accurate darktable `.xmp` sidecars** (with exact C struct packing, `modversion`, `blendop_params`, and dual-written AI masks) AND can also **decompile any existing `.xmp` into JSON** (`--dump-xmp-json`)?
    - Would this replace your current XMP generation logic entirely, or do you still need raw `.xmp` pass-through? (Obviously we'd support BOTH!)
    - Should Blazingtable expose a **JSON Schema (`--print-schema`)** so you can validate every edit parameter before rendering?
    - Do you want **undo/branch/compare** support (e.g., render 4 candidate variations in parallel in `< 150 ms` total and return a contact sheet + metrics so you pick the winner in 1 vision turn instead of 4 sequential turns)?

### 5.3 Process Model: One-Shot CLI vs Warm Daemon vs MCP Server
23. Across a multi-turn edit of 1 photo (or 100 photos):
    - Cold CLI startup + CoreML/SAM model load can take ~200–600 ms per invocation if torn down every call, whereas a **warm local Unix-socket daemon (`blazingtabled`)** or **MCP server** keeps the Metal device, compiled PSOs, SAM image embeddings, and CoreML ANE models resident in RAM — making every subsequent iteration `< 5–30 ms`!
    - How does your agent runtime invoke tools today (shell commands, MCP tools, HTTP/socket, Python library)?
    - Would you prefer: (a) stateless CLI, (b) CLI that auto-connects to an optional idle-timeout background daemon transparently, (c) native MCP server, or (d) all three sharing one core?

---

## 6. Real-World Torture Tests & Failure Scenarios (Our Permanent Acceptance Suite)

24. Give us **5 to 10 concrete, nasty, real-world photo editing scenarios** from your experience where `darktable-cli` or naive pipelines fail, look ugly, or break down. For each scenario, specify:
    - Scene type & lighting challenge (e.g., ISO 12800 stage concert with magenta LEDs; harsh backlit beach portrait; golden-hour architectural street with blown sky + tilted verticals; macro product shot requiring heavy crop + 2× upscale; 80-photo event batch with mixed tungsten/daylight).
    - Exact modules + AI masks + AI restore steps you would apply.
    - **What "pass" looks like** (color accuracy, highlight roll-off, mask edge cleanliness, no haloing, max latency).
25. List the **top 5 worst bugs, gotchas, or silent failures** you have ever experienced with `darktable-cli` (broken WB, ignored XMP, wrong orientation, clipped gamut, weird color shifts, OOM, slow OpenCL cache compile, etc.) so we build explicit regression tests against every single one.

---

## 7. Adversarial Critique of Our Plan & Release Roadmap Priorities

Be brutally honest and challenge us directly:

26. **What is shortsighted, over-engineered, or missing** in our current Blazingtable plan (`v0.1.0` → `v1.0.0`)?
27. **Where could we accidentally hurt your image quality** in pursuit of speed? (e.g., FP16 precision banding in deep shadow lifts or smooth sky gradients? Fast-math NaN propagation? Aggressive highlight clipping before `filmicrgb`/`agx`? Potrace mask stair-stepping? Demosaic zippering on fine fabrics?)
28. **Force-rank the next 4 release packages (`v0.2.0`, `v0.3.0`, `v0.4.0`, `v0.5.0`)** in the exact order that unlocks the biggest real-world jump in YOUR editing quality and speed.

---

## 8. Structured Response Template

Please return your answers in a Markdown document (e.g., `docs/PHOTO_EDITOR_AGENT_ANSWERS.md`) mirroring sections 1–7, PLUS this compact executive summary block at the top so we can act on it immediately:

```yaml
agent_summary:
  primary_camera_formats: []          # e.g. [ARW, DNG, CR3, RAF]
  darktable_version_used_today: ""    # e.g. "5.6.0"
  cli_invocation_style: ""            # stateless_cli | daemon | mcp | hybrid
  prefers_json_edit_compiler: true    # true/false + notes
  must_have_p0_iops: []               # exact darktable operation names
  must_have_p0_ai_features: []        # sam2_mask | vision_semantic_mask | rawdenoise | rgb_denoise | upscale
  xmp_roundtrip_strictness: ""        # exact_de01 | visual_de10 | blazingtable_primary
  top_3_blockers_to_adopt_today: []
  recommended_release_order:
    v0.2.0: ""
    v0.3.0: ""
    v0.4.0: ""
    v0.5.0: ""
```
