# Current App UI Audit — Blazingtable `v0.7.1` Baseline

## 0. What This App Is (and Is Not)

> **Blazingtable is not built on darktable's GTK UI.** There is no GTK, GDK, Cairo, Pango, GLib, X11, OpenGL, OpenCL or ONNX Runtime anywhere in the graph: every shipped binary passes the `otool -L` forbidden-library gate with **0** matching links (`AGENTS.md:24-26`).

What actually exists today is a **single-file, ~883-line AppKit + `MTKView` developer prototype**: `blazingtable/src/app/BlazingtableApp.swift`. It imports only `AppKit`, `Metal`, `MetalKit`, `Foundation` and `UniformTypeIdentifiers` — **zero SwiftUI** (`BlazingtableApp.swift:6-10`), despite `AGENTS.md:84` describing the app as "SwiftUI + AppKit + MTKView". It compiles to `Blazingtable.app` through `swiftc -O` and one window (`BlazingtableApp.swift:341-579`).

The paradox this audit records: the app starts from a totally clean Apple Silicon slate, and yet it **reproduces darktable's worst UX mental models** — one flat undifferentiated wall of algorithm-named controls, no direct canvas manipulation, no comparison, bottom-of-the-barrel discoverability — **while adding a second layer of raw developer-prototype friction** that darktable does not even have: one-way state that destroys edits, sliders with no numbers, and a neon debug HUD painted over the photograph.

Baseline inventory:

| Surface | Implementation | Location |
|---|---|---|
| Canvas | `DarkroomCanvasView: MTKView`, `.rgba16Float`, extended-linear Display P3, 120 Hz, unpaused | `BlazingtableApp.swift:14-128` |
| Edit state | `struct EditModel: Equatable` — 27 flat properties, one-way `toJSON()` | `BlazingtableApp.swift:132-226` |
| Window / menus | Single `1520×960` `NSWindow`; 4 menus (App, File, Edit, View) | `BlazingtableApp.swift:303-355` |
| Canvas HUD | Hardcoded `880×24` opaque black bar, `NSColor.systemGreen` monospace | `BlazingtableApp.swift:380-405` |
| Filmstrip | Horizontal `NSScrollView` + `NSStackView`, 96pt tall, `.prefix(120)` cap | `BlazingtableApp.swift:408-418, 625-680` |
| Inspector | Fixed `340pt` vertical `NSStackView`: 7 buttons, 1 custom scope view, 11 toggles, 11 sliders, 2 popups, one `190pt` raw-JSON `NSTextView` | `BlazingtableApp.swift:420-574` |
| Live CLI socket | `bt_start_live_server()` callback → `syncJsonEditorFromEngine()` | `BlazingtableApp.swift:284-301` |

---

## 1. Defect Catalog — 13 Verified Defects

| # | Sev | Defect | Exact citation |
|---|---|---|---|
| 1 | P0 | Only ~10 of 48 JSON-compilable native Metal IOPs have controls; the rest live in a 190px raw JSON box | `BlazingtableApp.swift:486-570` |
| 2 | P0 | One-way `EditModel` clobbers `PipeState`; any slider wipes Auto-Grade, Match Look, `.xmp` stacks and CLI patches | `BlazingtableApp.swift:161-225, 596-605` |
| 3 | P0 | `syncJsonEditorFromEngine()` never updates sliders/toggles; stale model leaks across photos | `BlazingtableApp.swift:607-611, 691-697` |
| 4 | P0 | `bt_apply_json()` rebuilds `PipeState` from scratch, dropping `edr_linear`, `clipping_zebras`, soft-proof CS, `auto_lens` | `bt_capi.mm:143-168` |
| 5 | P1 | Sliders have no numeric readout, no units, no double-click reset, no fine scrub, no modified dot | `BlazingtableApp.swift:439-457` |
| 6 | P1 | No Before/After of any kind | absent (`bt_capi.h:62-67`) |
| 7 | P1 | No on-canvas Crop/Straighten handles; AI mask pins invisible and mis-mapped when zoomed | `BlazingtableApp.swift:80-88, 172, 368-376` |
| 8 | P1 | `zoom100()` hardcodes `zoomScale = 2.0`, ignoring sensor resolution; `CALayer` scaling blurs pixels | `BlazingtableApp.swift:53-65, 805` |
| 9 | P1 | Filmstrip capped at 120, `96×78` buttons with crude colored borders, no grid, no pick/reject, no ratings, no batch sync | `BlazingtableApp.swift:625-680` |
| 10 | P2 | Neon-green monospace HUD over the photo; stale `v0.5.0` window title | `BlazingtableApp.swift:348, 380-387, 690` |
| 11 | P2 | Fixed `340px` sidebar, no collapse/focus mode, ALL-CAPS developer headers, idle 120 Hz wakeups | `BlazingtableApp.swift:33-35, 354, 428, 480-556` |
| 12 | P1 | Continuous drag registers hundreds of undo snapshots; undo never moves the sliders back | `BlazingtableApp.swift:448, 581-590, 798-799` |
| 13 | P0 | `serialize_pipestate_to_json()` only emitted 21 of the compiled IOPs (now fixed — see §3) | `xmp_codec.cpp` (baseline revision) |

### 1.1 Defect 1 — IOP coverage: ~10 controls for 46+ native Metal IOPs

- `xmp_parser.cpp:365-430` (`is_supported_operation`) recognizes **64** darktable operations.
- `xmp_codec.cpp` (`compile_edit_json`, from line 1556) compiles **48** distinct native Metal IOPs; `serialize_pipestate_to_json` now emits the same 48 (verified: set difference empty).
- `BlazingtableApp.swift:486-554` wires controls for **10**: `exposure` (global + masked instance 1), `agx`, `colorbalancergb`, `toneequal`, `hazeremoval`, `vignette`, `grain`, `ai_raw_denoise`, `ai_denoise`, and `lens.auto_lens` (through `bt_set_display_options`).
- Not one control exists for **white balance (`channelmixerrgb`), crop/straighten (`crop`/`flip`/`ashift`), HSL equalizer (`colorequal`), clarity (`contrastntexture`/`diffuse`), the tone-mapper switch (`sigmoid`/`filmicrgb`), or 3D LUTs (`lut3d`)**.
- Six `EditModel` fields are dead — declared, never bound: `exposureBlack`, `toneMapper`, `sigmoidContrast`, `vignetteBrightness`, `grainStrength`, `aiRgbDenoiseStr` (`BlazingtableApp.swift:134-154`).
- Everything else is dumped into a `190pt` `NSTextView` plus an "Apply Raw JSON (All 64 IOPs)" button (`BlazingtableApp.swift:556-570`) — an engineering escape hatch, never a photographer's surface.

### 1.2 Defect 2 — One-way `EditModel` silently destroys engine state

`EditModel.toJSON()` (`BlazingtableApp.swift:161-225`) serializes only the ~9-11 ops the struct models. `pushModelToEngine()` (`:596-605`) hands that minimal document to `bt_apply_json(eng, j, …)`.

Consequence: after **Auto-Grade** (`:747-755`), **Match Look** (`:757-775`), loading a `.xmp` sidecar (`:691-694`), pasting JSON (`:702-711`), or receiving a live CLI patch over the Unix socket (`:284-301`), touching **any single slider** calls `mutateModel()` → `pushModelToEngine()` and **erases every op the struct cannot express** — `colorequal`, `channelmixerrgb`, `crop`, `diffuse`, multi-instance stacks, all masks. The photograph silently loses edits and the UI reports success.

This is the load-bearing defect of the whole app: the engine's state is richer than the UI's model, and the UI writes as if it were equal.

### 1.3 Defect 3 — `syncJsonEditorFromEngine()` never syncs controls

`syncJsonEditorFromEngine()` (`:607-611`) reads `bt_get_state_json()`, assigns the string to `jsonTextView`, and stops. No slider, checkbox, popup, or `EditModel` field moves. `buildWindow()` (`:439-468`) does not even retain references to the `NSSlider`/`NSButton` objects it creates, so programmatic sync is impossible without restructuring.

Secondary leak in `loadPhoto()` (`:691-697`): opening a RAW *without* a sidecar calls `pushModelToEngine()`, stamping the **previous photo's** edits onto a fresh frame; opening *with* a sidecar leaves `self.model` stale from the previous photo, ready to clobber the sidecar on the next slider touch.

### 1.4 Defect 4 — `bt_apply_json()` reset display options on every drag

In the baseline bridge, `bt_apply_json()` allocated a fresh `bt::PipeState next`, hardcoded `next.colorout.display_p3 = true; next.colorout.color_space = DisplayP3;` and assigned `eng->state = std::move(next)` — so every display option set through `bt_set_display_options()` (EDR, headroom EV, clipping zebras, soft-proof space, `lens.auto_lens`) was wiped on every slider drag while the sidebar checkboxes kept claiming they were on. `bt_load_xmp`, `bt_auto_grade` and `bt_match_look` shared the bug.

**Status: fixed.** `preserve_display_options(prev, next, preserve_auto_lens)` now runs on every state-mutating path, and `bt_apply_json` only drops `auto_lens` when the incoming JSON mentions it (`bt_capi.mm:160-162, 174, 347, 366`).

### 1.5 Defect 5 — Bare `NSSlider`

`addSlider()` (`:439-457`) builds a `115pt` label plus a `175pt` `NSSlider` (`isContinuous = true`, `:448`). Missing: numeric readout, units (`EV`, `K`, `°`, `%`), double-click reset, `Option` fine-scrub, click-to-type, modified-from-default indicator. `:523` even carries a redundant closure workaround (`$0.exposureEv = $0.exposureEv == $1 ? $0.exposureEv : $1`) — a symptom of writing control logic inline in a builder closure.

### 1.6 Defect 6 — No Before/After

No hold-to-compare, no split curtain, no side-by-side anywhere in the app or the ABI it was written against. A photographer cannot tell whether Auto-Grade, Match Look, or AI denoise improved the frame except by toggling modules off by hand.

### 1.7 Defect 7 — No on-canvas geometry, broken mask geometry

- No crop handles, aspect guides or horizon dial on `DarkroomCanvasView`.
- No mask overlay, no visible prompt pins.
- `mouseDown()` computes `label = option ? 0 : 1` (`:80-88`) but the delegate **discards it** (`nx, ny, _ in`, `:368`), and `toJSON()` hardcodes a single positive point (`:172`) — negative/iterative refinement is impossible.
- Coordinates are normalized against raw view bounds (`:83-84`) without inverting `zoomScale`, `panOffset`, or letterbox margins, so clicks land wrong the moment image aspect ≠ canvas aspect or the view is zoomed.

### 1.8 Defect 8 — `zoom100()` is a lie

`zoom100()` (`:805`) sets `canvas.zoomScale = 2.0`. It never calls `bt_get_raw_info()` (`bt_capi.h:39`), never reads `backingScaleFactor`. And `applyTransform()` (`:53-65`) magnifies the `MTKView` layer with `CATransform3DScale` instead of re-rendering a cropped GPU ROI — so 200-800% inspection is blurry upscaling of a viewport-sized drawable, not 1:1 sensor pixels. Focus and denoise cannot be judged.

### 1.9 Defect 9 — Filmstrip instead of a lighttable

`loadFolderFilmstrip()` (`:625-680`): `.prefix(120)` (`:630`) silently hides frame 121+ of any event shoot; `96×78` `NSButton` thumbnails (`:631-637`) with `2px` saturated `systemGreen`/`systemRed`/`systemOrange` borders (`:672-673`) that contaminate color perception; up to 120 unthrottled concurrent global-queue preview + `bt_cull_image_json()` jobs (`:644-678`); no grid, no pick/review/reject filter, no manual flags or stars, no selection highlight, no multi-select copy/paste/sync.

### 1.10 Defect 10 — Neon HUD and stale version

`hudLabel` (`:380-387`) is an `880×24` black bar at 75% alpha with `NSColor.systemGreen` monospace text (`EDR:4.0x | GPU 1.84ms (543 FPS) | NaN:0 | ANE:OFF | --session desktop`) pinned over the top-left of the photograph — saturated green telemetry sitting on top of a color-critical image. Window titles (`:348, 690`) and the initial HUD string still say `v0.5.0` while the repo ships `v0.7.1`.

### 1.11 Defect 11 — Fixed wall, developer typography, idle wakeups

`sidebarW: CGFloat = 340` (`:354`) with no collapse, no focus mode, no resize. Section headers (`:480, 513, 522, 529, 538, 556`) are ALL-CAPS engineering banners: `LIVE GPU SCOPES & XDR EDR (v0.7.0)`, `ZERO-CLICK SHOOT BRAIN (v0.6.0 ANE)`, `ALL 64 IOPs — LIVE JSON SPEC` at `7pt` stack spacing (`:428`). `DarkroomCanvasView.init()` sets `preferredFramesPerSecond = 120`, `enableSetNeedsDisplay = false`, `isPaused = false` (`:33-35`) — rendering 120 times a second forever, idle or not.

### 1.12 Defect 12 — Undo flooding and visual desync

`mutateModel()` (`:581-590`) registers an undo entry on every call, and every slider is continuous (`:448`). One second of dragging Exposure pushes 60-120 frames onto `UndoManager`. Worse, `performUndo()` (`:798`) restores `model` and re-renders but never moves the on-screen thumbs — the UI and the engine disagree about what the user is looking at.

### 1.13 Defect 13 — Incomplete JSON round-trip (fixed)

Baseline `serialize_pipestate_to_json()` emitted **21** ops: `flip`, `rasterfile`, `exposure`, `crop`, `toneequal`, `denoiseprofile`, `diffuse`, `hazeremoval`, `lens`, `channelmixerrgb`, `colorequal`, `colorbalancergb`, `vignette`, `grain`, `sigmoid`, `agx`, `filmicrgb`, `ai_raw_denoise`, `ai_denoise`, `ai_mask`, `ai_upscale`. Missing on round-trip: `hotpixels`, `rawdenoise`, `cacorrect`, `cacorrectrgb`, `ashift`, `primaries`, `rgblevels`, `colorharmonizer`, `contrastntexture`, `lut3d`, `negadoctor`, `spektrafilm`, `monochrome`, `colorcontrast`, `splittoning`, `graduatednd`, `blurs`, `bilat`, `nlmeans`, `sharpen`, `highpass`, `lowpass`, `soften`, `censorize`, `borders`, `enlargecanvas`, `dither`. `filmicrgb` was the mirror bug: serialized, never compiled.

**Status: fixed.** Serialize and compile now cover the identical 48-op set.

---

## 2. Systemic Diagnosis (what the 13 defects have in common)

1. **The UI owns a shadow model of engine state.** `EditModel` is a lossy, one-way projection of `PipeState`; writing it back is destructive by construction. Every other defect from #2, #3, #12 flows from this.
2. **Control surface is derived from the engine's op list, not from photographer intent.** 46 IOPs exist; 10 got controls; the remainder got a JSON text box. The mapping step from intent → op was never designed.
3. **The canvas is a display, not an instrument.** No geometry, no mask feedback, no comparison, no truthful zoom. Everything requires leaving the photograph.
4. **Developer instrumentation shipped as product UI.** Green HUD, version banners, ALL-CAPS headers, an editable JSON pane in the main inspector.
5. **State changes are unbounded in time.** Continuous callbacks drive both the engine push and the undo stack, so a gesture is not a unit.

---

## 3. Preconditions for the New UI (engine/bridge contract)

The ground-up UI depends on four invariants, all now satisfied:

| # | Invariant | Where enforced |
|---|---|---|
| 1 | Every op `compile_edit_json()` accepts is also serialized — lossless read-modify-write | `xmp_codec.cpp` `serialize_pipestate_to_json` ↔ `compile_edit_json` (48 ops, set-identical) |
| 2 | Display options (`edr_linear`, `hdr_headroom_ev`, `clipping_zebras`, `color_space`) and `lens.auto_lens` survive every patch | `bt_capi.mm:37` `preserve_display_options`, called from all 6 state-mutating paths |
| 3 | A true unedited reference render exists for Before/After | `bt_capi.h:69` / `bt_capi.mm:224` `bt_render_original_to_texture` |
| 4 | The app keeps no shadow model — the UI is a projection of `bt_get_state_json()` | `src/app/Core/PipeDocument.swift` (`PipeOpInstance`, `setParam`, `pushToEngine`/`pullFromEngine`) |

Anything built on top of the baseline `EditModel` reproduces Defect 2. The baseline file is scheduled for deletion; the replacements are specified in [`DESIGN_SYSTEM.md`](./DESIGN_SYSTEM.md).
