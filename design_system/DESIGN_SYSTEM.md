# Design System — Optical Darkroom

**Optical Darkroom** is Blazingtable's native macOS design language: calibrated achromatic surfaces borrowed from precision optical hardware and color-grading suites, engineered so **the photograph is the only chromatic object in the room**.

Every rule below answers a documented failure — the reference pain points in [`RESEARCH_REFERENCE_VS_COMPETITORS.md`](./RESEARCH_DARKTABLE_VS_COMPETITORS.md) and the 13 baseline defects in [`CURRENT_APP_UI_AUDIT.md`](./CURRENT_APP_UI_AUDIT.md). Tokens are implemented in `blazingtable/src/app/Theme/DesignTokens.swift` (`BTTheme`, `BTSpace`, `BTRadius`); the module catalogue in `src/app/Core/ModuleCatalog.swift`; the document model in `src/app/Core/PipeDocument.swift`; the canvas in `src/app/Canvas/DarkroomMetalCanvas.swift`.

---

## 1. Principles

1. **Chromatic silence around the frame.** Chrome is strictly achromatic (`R=G=B` within ±3/255). Colour only appears where it carries information: safelight amber for *active*, optical cyan for *AI*, green/red for cull flags, and the photograph itself.
2. **Legibility without glare.** Every essential label clears WCAG 2.1 AA (`≥ 4.5:1`); primary labels clear AAA (`> 12:1`). Never repeat the `1.62:1` failure measured on reference's redesign.
3. **Progressive disclosure, not a kitchen sink.** Core 8 → task intent → the full 46-op catalogue. **0% raw JSON** on every photographic surface.
4. **Direct manipulation over modal detours.** Crop, straighten, compare, AI mask pins and 1:1 inspection happen on the canvas.
5. **One 4pt scale, no magic numbers.** Every pad, gap, radius, bar height derives from `BTSpace`/`BTRadius`.
6. **A gesture is a unit.** One drag = one undo step.

---

## 2. Palette

### 2.1 Surfaces (achromatic, 18%-grey anchored)

Middle-grey anchoring keeps simultaneous contrast from biasing perception: a neutral surround makes shadow detail read as shadow, not as "darker than the UI". Values below are sRGB 0-1 as declared in `DesignTokens.swift`, with hex and measured contrast against the text tokens.

| Token | sRGB | Hex | Role |
|---|---|---|---|
| `canvasWell` | `0.047, 0.047, 0.055` | `#0C0C0E` | Canvas well behind the photograph |
| `chromeBase` | `0.082, 0.082, 0.090` | `#151517` | Top bar, filmstrip well, window chrome |
| `panelSurface` | `0.110, 0.110, 0.122` | `#1C1C1F` | Inspector panels, cards |
| `controlSurface` | `0.153, 0.153, 0.169` | `#27272B` | Slider tracks, control wells, segmented tracks |
| `hairline` | `white @ 0.09` | — | Structural dividers (0.5pt), decorative only |
| `hairlineStrong` | `white @ 0.16` | — | Card edges, popover outlines |

The blue channel runs 2-3 points above red/green in every surface: a deliberately imperceptible cool cast (`ΔC` under 1.5 in Oklab) that reads as "glass" rather than "mud" on OLED and XDR panels while staying perceptually neutral beside the image.

### 2.2 Foreground and accents — measured, not asserted

Contrast ratios computed with the WCAG 2.1 relative-luminance formula against each surface:

| Token | Hex | on `canvasWell` | on `chromeBase` | on `panelSurface` | on `controlSurface` | Grade & use |
|---|---|---:|---:|---:|---:|---|
| `textPrimary` | `#F1F1F5` | 17.34 | 16.20 | 15.08 | 13.20 | **AAA everywhere** — module titles, numeric readouts, active labels |
| `textSecondary` | `#9E9EAA` | 7.38 | 6.89 | 6.42 | 5.62 | **AAA/AA** — parameter labels, units, captions |
| `textMuted` | `#70707C` | 4.01 | 3.74 | 3.49 | 3.05 | Decorative only — separators, disabled glyphs, watermark metadata. **Never** for a label a photographer must read. |
| `accentAmber` | `#E89A3C` | 8.49 | 7.93 | 7.38 | 6.46 | **AAA** — modified dot, active tool, safelight state |
| `accentCyan` | `#38BDF8` | 9.12 | 8.52 | 7.93 | 6.94 | **AAA** — AI mask pins, ANE activity, optical readouts |
| `pickGreen` | `#3CC77A` | 8.97 | 8.37 | 7.80 | 6.82 | **AAA** — Pick flag, positive mask point |
| `rejectRed` | `#E84C52` | 5.21 | 4.87 | 4.53 | 3.97 | **AA** on panels — Reject flag, negative mask point, clipping indicator |

`rejectRed` is the tightest token: it passes AA on `panelSurface` (4.53) and dips just under on `controlSurface` (3.97). Rule: red is never used for text on `controlSurface`; there it appears only as a filled shape with a `textPrimary` glyph inside.

`textMuted`'s honest status: it fails AA at every surface. It exists for non-informational marks only — if a value must be legible, it uses `textSecondary` or brighter. This replaces reference's habit of dimming real information, without inventing a "muted but accessible" fiction.

### 2.3 Rules of colour use

- One accent per state, never two. Active tool = amber. Active AI = cyan. Cull flags = green/red.
- Cull flags are **6pt dots or corner badges**, never full-frame borders (the baseline used `2px` saturated `systemGreen` borders, `BlazingtableApp.swift:672-673`).
- Clipping zebras are opt-in overlay only; the HUD never sits on the photo.
- No token carries meaning by hue alone: every state also changes shape, fill, or glyph.

---

## 3. Spacing, radii, structure

| Token | Value | Use |
|---|---:|---|
| `BTSpace.xs` | 4 | Label ↔ numeric readout, icon ↔ badge |
| `BTSpace.sm` | 8 | Control row gaps, chip padding |
| `BTSpace.md` | 12 | Card interior padding |
| `BTSpace.lg` | 16 | Panel margins |
| `BTSpace.xl` | 20 | Section separation |
| `BTSpace.xxl` | 24 | Empty states, sheets |
| `BTRadius.sm` | 4 | Slider tracks, badges |
| `BTRadius.md` | 6 | Buttons, thumbnails |
| `BTRadius.lg` | 10 | Cards, floating glass |
| `BTRadius.pill` | 999 | Pills, filter chips, dock buttons |

| Region | Dimension | Behaviour |
|---|---:|---|
| Top chrome | `38-40pt` | Filename + resolution badge, prototype switcher, telemetry pill, export |
| Inspector (Focus / Velocity) | `300-320pt` | Resizable, collapsible to `0` via focus mode |
| Floating inspector (Aperture) | `310pt` | Dismisses on second click of the same intent |
| Filmstrip | `88-110pt` | Virtualised `LazyHStack`, no 120-item cap, `F` toggles |

**No fixed walls.** The baseline's `sidebarW: CGFloat = 340` (`BlazingtableApp.swift:354`) does not survive.

---

## 4. Typography

System fonts only (`SF Pro Text`, `SF Mono`), no bundled webfonts.

| Role | Font | Size | Weight | Rule |
|---|---|---:|---|---|
| Module title | SF Pro Text | 12 | Semibold | **Sentence case.** Never the baseline's `ALL 64 IOPs — LIVE JSON SPEC` |
| Control label | SF Pro Text | 11.5 | Medium | Prefixed by a 4pt amber dot when modified |
| Numeric readout | SF Mono / `.monospacedDigit()` | 11 | Regular | Tabular figures, fixed decimals — digits must not shift during a scrub |
| Section micro | SF Pro Text | 10 | Semibold | Small caps allowed only here |
| Badge / keycap | SF Mono | 10 | Semibold | Technical name badges, `⌘K` hints |

**Rule:** every number is a `BTTypography`-class tabular readout with a unit — `+0.45 EV`, `5600 K`, `1.4 ms`, `100%`. The baseline had zero numeric readouts anywhere (`BlazingtableApp.swift:439-457`).

---

## 5. `OpticalSlider`

Replaces every bare `NSSlider` in the app.

```text
 • Exposure                                              +0.45 EV
 ├───────────────┊══════════════●───────────────────────────────┤
                 ▲ 0.00 (default tick)      ▲ amber active fill
   ▲ amber modified dot                      ▲ current value
```

Implemented in `DesignTokens.swift:54` with this contract:

| Interaction | Behaviour | Kills |
|---|---|---|
| Drag | Value maps to track fraction; active fill runs from the default tick to the current value | Blind scrubbing |
| Double-click track or label | Resets to `defaultValue` | Hunting for exactly `0.00` |
| `Option` held during drag | `0.2×` fine scrub (`NSEvent.modifierFlags.contains(.option)`) | Coarse track jumps |
| Numeric readout | Right-aligned, tabular monospaced, `value + unit` | Baseline defect #5 |
| Modified dot | Amber dot appears when `abs(value - defaultValue) > 1e-4` | Not knowing what changed |
| Gradient backdrop | Optional cool-to-warm ramp for `temperature`, `tint`, `saturation`, `exposure` | Abstract numbers with no physical meaning |
| Scroll wheel | **Never** changes the value | Phoblographer's documented scroll-over-slider accident |
| Drag lifecycle | `onEditingChanged(true/false)` → `doc.beginCoalescedEdit()` / `endCoalescedEdit()` → one undo step | Baseline defect #12 (60-120 undo frames per drag) |

Every parameter is rendered by these primitives only: `OpticalSlider`, `Toggle`, `Picker` for choice params, a **9-band EV bar** for `toneequal`, and **8 hue-gear sliders** for `colorequal`. There is no path that shows a text editor of raw parameters.

---

## 6. Progressive disclosure — 3 tiers

Grounded in Andrew Raub's 7-8 module reference 5.4 AgX walkthrough (Dec 2025). No deprecated nameless-legacy op (`basecurve`, `velvia`, `shadhi`, `zone`, `relight`, `bloom`) appears in any tier.

### Tier 1 — Core 8 (`ModuleSpec.tier == 1`), visible on launch

| # | Display name | Native Metal op | Day-one controls |
|---|---|---|---|
| 1 | Auto Optics | `lens` (+`cacorrectrgb`) | Auto-lens toggle, CA defringe, corner sharpness |
| 2 | Crop & Horizon | `crop`, `ashift`, `flip` | On-canvas crop, aspect lock, straighten angle (`°`) |
| 3 | Exposure | `exposure` | Exposure (`EV`), black point |
| 4 | White Balance & Color | `channelmixerrgb` | Temp (`K`), tint, neutral eyedropper — no "White Balance Applied Twice" trap because there is only one WB surface |
| 5 | Filmic Tone | `agx` (default) / `sigmoid` / `filmicrgb` | Tone mapper switch, contrast, pivot |
| 6 | Shadows & Highlights | `toneequal` | 3 bands collapsed, 9-band EV equalizer expanded |
| 7 | Color & Vibrance | `colorbalancergb` | Contrast, vibrance, saturation, 4-way grading |
| 8 | Detail & Denoise | `ai_raw_denoise`, `ai_denoise`, `diffuse`, `contrastntexture` | AI RAW denoise, AI RGB denoise + DWT, `Lens Deblur` / `Local Contrast` / `Dehaze` presets |

### Tier 2 — Task intent (`ModuleSpec.tier == 2`)

Masking (`ai_mask`), Shoot Brain (Auto-Grade / Match Look), and the finishing tools: `colorequal`, `hazeremoval`, `vignette`, `grain`, `lut3d`, `splittoning`, `monochrome`, `spektrafilm`, `negadoctor`, `colorharmonizer`, `contrastntexture`, `primaries`, `rgblevels`, `graduatednd`, `borders`, `censorize`, `dither`.

### Tier 3 — Full catalogue (`ModuleSpec.tier == 3`)

Everything else, reachable only through `⌘K` or *All 46*: `hotpixels`, `rawdenoise`, `cacorrect`, `blurs`, `bilat`, `nlmeans`, `sharpen`, `highpass`, `lowpass`, `soften`, `enlargecanvas`, `ai_upscale`. `ModuleCatalog.search` indexes `displayName`, `op`, `technicalName`, `synonyms` and `summary`, ranking exact then prefix matches first.

### The `⌘K` synonym map

| Photographer says | Resolves to |
|---|---|
| `dehaze`, `fog`, `atmosphere` | `hazeremoval` / `diffuse` → `Dehaze` |
| `clarity`, `microcontrast`, `punch` | `contrastntexture` / `diffuse` → `Local Contrast` |
| `hsl`, `color mixer`, `skin tone` | `colorequal` |
| `wb`, `temp`, `tint`, `white balance` | `channelmixerrgb` |
| `shadows`, `highlights`, `dodge`, `burn` | `toneequal` |
| `denoise`, `noise`, `high iso` | `ai_raw_denoise` / `ai_denoise` |
| `straighten`, `horizon`, `keystone` | `crop` / `ashift` |
| `curves`, `levels`, `blacks`, `whites` | `agx` / `rgblevels` |
| `subject`, `sky`, `mask` | `ai_mask` |
| `film`, `grain`, `tri-x` | `spektrafilm` / `grain` |

---

## 7. Canvas contract (`DarkroomMetalCanvas.swift`)

1. **16-bit float EDR**: `rgba16Float`, `extendedLinearDisplayP3`, `wantsExtendedDynamicRangeContent`, `preferredFramesPerSecond = 120`.
2. **Before/After, three modes** (`CompareMode`):
   - `.holdOriginal` — hold `\`, render the baseline through `bt_render_original_to_texture`.
   - `.splitWipe` — the original is rendered into a second texture, then a `MTLBlitCommandEncoder` copies `0..<splitPx` into the drawable *on the GPU*. No CPU readback, no second window.
   - `.sideBySide` — two hosted canvas views, synchronised zoom/pan.
3. **Truthful 100%**: computed from `bt_get_raw_info` × `backingScaleFactor`; never a hardcoded `2.0` layer scale.
4. **Direct manipulation**: draggable crop corners with rule-of-thirds grid and aspect pills, a straighten slider writing `ashift.rotation`, and AI mask pins drawn in cyan/red at the actual sensor-normalised position — clicks map through zoom, pan and letterbox before normalising.
5. **Idle silence**: the display link is demand-driven; no 120 Hz wakeups when nothing changes.

---

## 8. The three prototypes

All three run inside one app over one `PipeDocument`, switchable live (`⌘1` / `⌘2` / `⌘3`, or `--prototype`) against the same open RAW and the same engine state. They are deliberately divergent: the point is a measured choice, not a blend.

| | **Aperture** | **Focus** | **Velocity** |
|---|---|---|---|
| Subtitle | Canvas-First Direct | Intent & ⌘K | Shoot-to-Deliver |
| Metaphor | Floating darkroom glass over a full-bleed photo | Progressive-disclosure studio | Three-stage production line |
| Canvas share | **≥ 88%** of the window at all times | ~90% in focus mode | ~65% in Loupe, 100% in Cull |
| Chrome | Bottom glass dock, 7 intents; one 310pt card at bottom-right; the same intent clicked twice dismisses it for pure canvas | 320pt right inspector, 4 real tabs; collapsible; permanent `⌘K` button | 3-stage switcher (Cull → Loupe → Deliver) + 300pt speed column |
| Core interaction | Vertical **direct canvas scrub** with a live value pill (`+0.45 EV`) | `⌘K` palette searching actions and all 46 ops | Pinned *Sync Edits to All Picks* |
| Solves | Photographers who want the photo, not the tool | reference's 3-clicks-to-Exposure, tab/chip confusion and vocabulary lock | Culling throughput and batch sync |
| File | `src/app/Workspaces/FocusIntentPrototype.swift` (`ApertureCanvasPrototype` view) | `src/app/Workspaces/FocusIntentPrototype.swift` | `src/app/Workspaces/VelocityShootPrototype.swift` |

---

## 9. KLM targets — six canonical tasks

Keystroke-Level Model: `K` keystroke, `P` pointer move, `B` button press, `M` mental preparation. Times are wall-clock targets for an experienced operator on a loaded 24 MP DNG.

| # | Task | reference 5.6 today | Blazingtable baseline (`v0.7.1`) | Aperture | Focus | Velocity |
|---|---|---|---|---|---|---|
| T1 | Open a folder, cull 100 RAWs to picks | 180-240 s: catalog import, modal Lighttable | **Blocked**: 120-item cap, no grid, no pick keys | ≤ 35 s (`F` filmstrip, `P`/`X`) | ≤ 40 s | **≤ 25 s** (Cull Grid + `P`/`X`/`U`) |
| T2 | Global develop: optics, crop, exposure, WB, tone | 90-140 s, 14-22 clicks (3 clicks to Exposure) | **Blocked**: no WB, no crop, no tone-mapper UI | ≤ 22 s, 6 interactions | **≤ 18 s** (Core 8 always present) | ≤ 20 s |
| T3 | Local AI subject lift +0.6 EV | 45-75 s (opt-in AI, mask manager, multiple masks) | **Broken**: one hardcoded `+` point, wrong coords | ≤ 12 s | ≤ 10 s | **≤ 9 s** |
| T4 | High-ISO denoise + true 1:1 check | 60-120 s (Neural Restore writes a new file) | **Broken**: `100%` is a blurry `2.0×` layer scale | ≤ 10 s | ≤ 9 s | **≤ 8 s** |
| T5 | Match a look, sync to 20 frames | 50-90 s, no native Match Look, no sync-to-selected | **Blocked**: single-photo model | ≤ 14 s | ≤ 15 s | **≤ 8 s** (`Sync Edits to All Picks`) |
| T6 | Before/after proof, `.xmp`, export HDR | 35-60 s (snapshot setup, slow export) | **Broken**: no compare at all | ≤ 8 s | ≤ 8 s | **≤ 6 s** |

Evaluation gates: measured wall-clock and click counts; state integrity (Auto-Grade → drag → CLI patch → undo → save preserves 100% of ops); screenshot audit at 1440×900 and 2560×1440 with zero clipped labels; slider scrub `≤ 2.5 ms` GPU p50; and a cold-start test where a Lightroom user completes T2 and T3 in under 60 seconds without a manual.

---

## 10. What this system deletes

| Baseline behaviour | Replacement |
|---|---|
| `EditModel` shadow state (`BlazingtableApp.swift:132-226`) | `PipeDocument` projecting `bt_get_state_json()`, writing surgical single-op patches |
| 190pt raw JSON `NSTextView` (`:556-570`) | `SchemaModuleEditor` over `ModuleCatalog` — every op has controls |
| Neon-green HUD (`:380-387`) | Opt-in telemetry pill in the top chrome, `textSecondary` |
| Fixed 340pt sidebar (`:354`) | Collapsible inspector / floating cards / focus mode |
| `zoomScale = 2.0` for "100%" (`:805`) | Sensor-derived 1:1 ROI |
| Undo per continuous callback (`:581-590`) | Coalesced per gesture |
| 120-item filmstrip with neon borders (`:625-680`) | Virtualised filmstrip + grid culling with 6pt flag dots |
| ALL-CAPS developer headers (`:480-556`) | Sentence-case module titles |

See [`README.md`](./README.md) for the reading order and [`CURRENT_APP_UI_AUDIT.md`](./CURRENT_APP_UI_AUDIT.md) for the defect evidence behind each row.
