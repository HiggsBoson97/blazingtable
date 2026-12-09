# Research — darktable vs. Modern RAW Competitors (2025-2026)

## Thesis

darktable 5.x holds genuinely first-class scene-referred color science — AgX, Sigmoid, Color Balance RGB, Tone Equalizer, Diffuse or Sharpen, parametric and drawn masks, and since **5.6.0 (June 2026)** optional SAM 2.1 / SegNext AI object masking plus Neural Restore. Photographers still leave it, and 2025-2026 primary sources say plainly that the reason is **interface structure, not image quality**: deprecated modules squatting on the obvious names, chrome at `1.62:1` contrast, filter chips that pretend to be tabs, a pixelpipe list running bottom-to-top against visual workflow order, scroll-over-slider accidents, and a C/GTK3 codebase whose UI is gated behind a GTK4 migration.

Blazingtable's advantage is structural, not incremental. It replaces the whole execution stack with native AppKit/SwiftUI + Metal 4 + Apple Neural Engine (zero GTK/Cairo/X11/OpenGL/OpenCL/ONNX) and keeps darktable's non-destructive `.xmp` contract. That means the interface can be designed from photographer intent instead of inherited from a module graph.

---

## 1. Primary Sources: Why darktable's UX Fails

### 1.1 Becker Wales, *Revisiting darktable* (2025)

Written after cancelling Adobe over mandatory-cloud pricing, by a photographer who stayed and now edits efficiently — which is what makes the diagnosis credible. His verdict: *"The learning process is not just unfriendly, it is actively hostile."*

- **Deprecated modules squat on the obvious names.** *Sharpen* is the module you would search for to sharpen; the docs steer you to *Diffuse or Sharpen* or *Local Contrast* with anisotropy sliders. *Shadows & Highlights* is the name you would search for; it is explicitly recommended against. *White Balance* is the name you would search for; adjusting it raises **"White Balance Applied Twice"**, and the correct tool is *Color Calibration*.
  > *"It should not be up to the user to check every module they want to use, to ensure that no one has snuck a small note somewhere stating that, actually, this module is not fit for purpose."*
- **Contrast: `1.62:1`.** Measured on inactive elements of the community Penpot rebrand. WCAG asks for `3:1` (large text / UI components) and `4.5:1` (body text). Wales calls the accessibility *"catastrophic"* for fully sighted users, let alone users with vision differences.
- **Skeuomorphic standby toggles.** Whether a module is on is hard to read; the standby glyph sacrifices legibility for a metaphor that does not even describe a toggle. He proposes a plain high-contrast pill/radio, arguing it stays clear at any resolution because it needs no thin lines.
- **Icon-everything clutter.** In the same rebrand, "a clothes iron means denoise" — arbitrary glyphs make elements harder to find, not easier.

His prescription is exactly what a clean-sheet app can do: deprioritise deprecated modules out of search, add hidden synonyms so `sharpen` also surfaces the recommended tools, and rename what remains.

### 1.2 PIXLS.us community threads (2025-2026)

**A. *Darktable UI Work* — `thumper`, 23 Feb 2026 (topic 56268).** 266 posts, 32 participants; top posters `thumper` (44), `Masterpiga` (43), `paperdigits` (27), `Qor` (20). `thumper` restyled the elegant-grey theme and named the cause as *insufficient whitespace, unclear UI presentation, and an inclination towards distinction rather than simplification.*

The thread's central finding, traced to a prior report by `Terry Pinfold`: **the module-group buttons are filter chips, not tabs.** Clicking a group icon filters to that group; clicking it *again* clears the filter and shows everything. Styled like tabs, they are read as tabs — so the second click is always a surprise on beginners. `thumper`'s fix: make them look like pills, because users read pill = filter. `Pascal Obry` proposed the behaviour fix (select never unselect; explicit unselect modifier), `EspE1` proposed renaming the active tab to *pixelpipe* with a tooltip, `Masterpiga` proposed dropping group tabs entirely for a workflow combobox plus three honest tabs.

`Qor` ran a parallel CSS effort (*New darktable themes*, 22 Feb 2026): card-like modules, subtler borders, whole-module active state, less visual fatigue. `thumper` disagreed on borders and pushed for *simplicity, almost to the extreme*. `paperdigits` supplied the hierarchy rule that both had to respect: **Group > module header > tab > slider** — a tab may never outrank the module header.

`paperdigits` also named the pixelpipe resolution: put execution order in the powered-on tab and let other tabs order freely — while conceding that is bad UX even if it does not bother him personally. `Masterpiga` framed the cost: modules appearing and disappearing by tab *"breaks the 'modules are listed in the order in which they are applied' paradigm."* `thumper` defended transparency, comparing it to Photoshop layers, where bottom-up raises no complaints.

**B. *Another dt UI discussion* — `dfcsd`, June 2026.** A UI engineer of 12+ years reports needing **3 clicks just to reach Exposure** before judging a frame; unrelated concerns packed under one opaque name (*Channel Mixer* + white balance under *Color Calibration*); and bottom-to-top ordering fighting natural visual editing order. Defenders in the thread (`mino`, `Masterpiga`) position darktable as a keyboard-first *"woodworking shop"*; critics answer that photo editing is visual and pointer-primary.

**C. *Improvement Suggestions* — March 2025.** A Capture One migrant's summary is the whole problem in one line: *"too many modules and too many ways of doing the same thing."* `Diffuse or Sharpen` needs five physical-diffusion sliders (iterations, radius, sharpness, anisotropy, speed) for one task — sharpen, or dehaze — and most users survive by clicking presets. Brush masking is called a *"disaster"* next to darktable's parametric masking.

**D. *New User Thoughts After a Month* (2025).** An event photographer editing 3,000-4,000 frames reports **two weeks** of forced daily use to get comfortable, versus about **one hour** to teach someone Lightroom. Specific complaints: flat ungraded RAW defaults, no right-click context menus, **Quick Access Panel** confusion, docs that explain what a module computes rather than when to pick it, copy-paste/sync quirks (white-balance copy needing an Exposure touch to recalculate), and no equivalent of Lightroom's *"Sync edits to selected."*

### 1.3 GitHub: the architectural deadlock

- **#15994 *Better readability*** — the low-contrast/typography complaint, answered by shipping an optional high-contrast **CSS** theme rather than changing defaults. The official answer is "edit CSS yourself."
- **#19596 *UI redesign approach*** — maintainer `TurboGit` deferred structural UI change until after the **GTK3 → GTK4** migration, to avoid merge conflicts; a later maintainer summary is one line about CSS themes on pixls.us.

That coupling is the real constraint: in a 500k-line C codebase with custom `bauhaus` slider widgets and `dtgtk` subclasses driven by raw `GdkEvent` polling, no amount of design thinking ships without a toolkit migration first. A native app has no such excuse — and no such delay.

### 1.4 Mainstream press

**The Phoblographer, *Is Darktable 5.0 Finally Usable?* (20 June 2025).** Tested on a 16 GB M1 Mac Mini that comfortably runs Lightroom, Capture One and Photoshop simultaneously. Findings: mastering darktable takes **6-9 months at an hour a day**; it *"looks more like a scientific image analysis tool"* and *"feels like editing images using very outdated software from the late 90s"*; **trackpad scrolling over a slider changes the value** instead of scrolling the sidebar; basic controls (Exposure, shadows, highlights) are *"infuriatingly difficult to find"*; RAW editing *"choked"* the machine at ~695% CPU while JPEG editing stayed fast. His conclusion — not recommended for professionals — is the market gap this project exists to close.

**darktable 5.6.0 (June 2026), XDA (May 2026) and OneCameraOneLens (June 2026).** 5.6 finally ships AI: an opt-in ONNX subsystem (`-DUSE_AI=ON`, off by default, models downloaded separately), **SAM 2.1 / SegNext click-to-mask** in the mask manager (encoder runs once per image, 1-10 s, cached; a mask is one connected region, so separated subjects need multiple masks unioned), a **Neural Restore** module, and a darkroom preview jump from **720×450 to 1440×900**. Both reviewers treat the arrival as real progress and the discoverability problem as unchanged: AI lives behind preferences, external model downloads, and a separate mask-manager workflow. The lesson for Blazingtable is not "add AI" — it already has ANE masking — but **make the AI the first thing a photographer can reach**.

### 1.5 The 80/20 proof — Andrew Raub, *darktable 5.4 Beginner Workflow* (Dec 2025)

darktable's own blog walked a complete scene-referred AgX edit in **7-8 modules** in a predictable sequence: technical corrections (demosaic capture-sharpen, profiled denoise, lens correction) → framing and balance (crop, exposure to mid-grey, color calibration) → tone mapping (AgX, auto tune levels) → local contrast and sharpening (diffuse *lens deblur | medium*, contrast equalizer *clarity* ~20%) → finishing (color balance RGB).

Photographers need eight modules. The app ships 60-105. Everything below is built on that gap.

---

## 2. Competitor Comparison (2025-2026)

| Dimension | **darktable 5.6** (Jun 2026) | **Lightroom Classic 15.x / CC** | **DxO PhotoLab 9 / 10** (Sep 2025 / 2026) | **Affinity by Canva** (relaunched 30 Oct 2025) | **AfterShot Pro 3** (Update 7, Jan 2021) | **Capture One Pro / Studio** | **Photomator** |
|---|---|---|---|---|---|---|---|
| **Workspace philosophy** | Algorithm-first module graph; bottom-to-top pixelpipe; CSS-themed GTK3 | Task-first fixed linear panels: Basic → Curve → Color Mixer → Detail; separate Library / Develop | Collapsible optical / tonal / colour palettes in a Customize tab; Essential or custom layouts | One free app, three Studios (Vector / Pixel / Layout) plus user-composable workspaces | Traditional tabbed Qt panels (Standard / Color / Detail / Tone), 2016-era layout | Modular tool tabs, floating tool windows, tethering-first | Minimal collapsible right inspector over a full-bleed canvas |
| **DAM / folder model** | Mandatory SQLite catalog + `.xmp`; modal Lighttable; single vs double click confusion | Mandatory `.lrcat` + `.acr`; Assisted Culling (15.0-15.4); CC is cloud-first | Folder browser, **zero mandatory import**; optional Projects/Favourites; `.dop` sidecars | File-open centric, no culling library | Folder browser + optional catalogs | **Sessions** (per-shoot folders) + **Catalogs** (archive) | Apple Photos library **or** Files/Folders, no lock-in |
| **Optical auto-fix** | Manual `lens correction` (lensfun) + `cacorrectrgb` | Auto profile detection, Guided Upright, Distraction Removal | **Benchmark**: lab-measured DxO Optics Modules applied on open; DeepPRIME XD3; Lens Sharpness Optimization | Built-in lens profiles, CA, defringe, vignette | 2016-era profiles; **no new cameras since Jan 2021** | Manufacturer-calibrated profiles + Keystone + AI Crop | Apple RAW lens corrections + auto-straighten |
| **Masking / local** | Excellent parametric + drawn masks; **5.6 adds SAM 2.1 / SegNext** (opt-in); brush still weak | **Benchmark**: Select Subject, People (facial parts), Sky, Landscape, Object; Add/Subtract/Intersect | **PL9**: AI Masks (click, box, preset subject types) + U Point; **PL10**: Depth Masks, Control Brush | Brush, gradient, object selection; Canva AI selections gated to premium | Circular/polygon/brush layers, no AI | Assisted Masking (Subject/Background), Luma Range, layer styles | Smart Selections (Subject, Sky, Background, Object) on ANE |
| **Batch sync** | Lighttable copy/paste history stack, cryptic modal, WB recalculation quirks; **no "sync to selected"** | Instant `Sync…` / Auto-Sync + Previous button | Copy/paste correction settings, reusable presets, batch rename | Macros and batch jobs; weak interactive develop sync | Copy/paste across thumbnails | **Benchmark**: selective clipboard, **Match Look**, Next Capture Adjustments | Copy/paste adjustments + batch workflows |
| **Learning curve** | Very steep — two weeks to comfort, 6-9 months to mastery | Low — 30-60 min | Low-moderate — optics + Smart Lighting give strong defaults | Low per RAW, but Develop → Pixel Studio context switch | Low, on a dead ecosystem | Moderate — a day; sessions and layers reward pros | Lowest — minutes |
| **Performance on Apple Silicon** | Sluggish; preview-pipe bump reverted in 5.6.1 for UI speed; multi-GB RSS | Heavier catalogs, background AI improving | Responsive canvas, heavy export | Fast Metal for single documents | Intel-era build, not Apple Silicon native | Fast native Metal, instant culling | Reference native smoothness: Metal + ANE, instant launch |

> **AfterShot Pro 3 currency caveat.** Its final release is **Update 7 (build `3.7.0.446`, 28 January 2021)**, before Corel's 2022 rebrand to Alludo: no updates and no new camera profiles in over five years. Its lesson still stands — photographers loved the zero-import folder browsing and batch speed — but it cannot be recommended for current cameras, and nothing in Blazingtable's design should depend on it being alive.

**What to take, what to leave.**

- **Lightroom**: take non-blocking background AI, selective batch sync, honest intent labels (*Exposure, Shadows, Highlights, Dehaze*), instant `\` compare, AI-stale awareness. Leave mandatory catalogs and subscription structure.
- **DxO PhotoLab**: take optical correction applied on open (our DNG `OpcodeList3` / Sony MakerNote auto-lens path), preset subject-type masks refined by parametric tools, folder-first browsing. Leave export latency and opaque sidecars.
- **Capture One**: take Sessions, Match Look with Normalize/Tone/Color groups, selective clipboard, zero-delay culling. Leave price tiers and chrome sprawl.
- **Affinity by Canva**: take the unified-app idea — one window, switchable studios on the same document — and native Metal responsiveness. Leave the modal Develop → Apply → Pixel Studio switch. Note that as of **30 October 2025** Affinity is one free app for Mac and Windows with a free Canva account, Pixel Studio absorbing Affinity Photo; that reset expectations for what a pro RAW tool may cost, which helps a free native alternative.
- **Photomator**: take edge-to-edge canvas restraint and ANE-powered selections. Leave the missing scene-referred depth and the absence of an open `.xmp` contract.
- **AfterShot Pro**: take zero-import folder sessions and fast batch output. Nothing else is current.

---

## 3. Ten Pain Points → Blazingtable Primitives

| # | darktable / competitor failure | Source | Blazingtable primitive | Aperture / Focus / Velocity |
|---|---|---|---|---|
| 1 | First-run overwhelm; 60-105 modules; deprecated names squat the obvious words | Wales (2025); PIXLS 2025-2026; Raub (Dec 2025) | **Three-tier disclosure**: Core 8 on launch → task intent packs → full 46-op catalogue; zero deprecated IOPs in any tier | Aperture: floating intent dock; Focus: Develop tab; Velocity: accordion groups |
| 2 | Three clicks to Exposure; pixelpipe order ≠ workflow order | PIXLS (`dfcsd`, `D_M`, `Popanz`, 2026) | **Workflow ordering** (Optics → Crop → Exposure → WB → Tone → Shadows/Highlights → Color → Detail) decoupled from the GPU DAG; a `Workflow order / Pixelpipe order` toggle makes execution order inspectable, not mandatory | Aperture: 7 dock intents; Focus: active-stack chip strip with the toggle; Velocity: rapid accordions |
| 3 | Vocabulary lock-in (*Color Calibration*, *Diffuse or Sharpen*, *Tone Equalizer*) | Wales (2025); Phoblographer (2025); PIXLS | **Synonym-aware `⌘K` palette**: `dehaze`, `clarity`, `hsl`, `wb`, `shadows`, `skin tone`, `film` resolve to the right native Metal op, exact/prefix matches ranked first | Same palette everywhere; Focus exposes it as a permanent button, Velocity as the power launcher |
| 4 | `1.62:1` contrast; skeuomorphic standby toggles | Wales (2025); GitHub #15994 | **Achromatic calibrated tokens**: `#0C0C0E` canvas well, `#151517` chrome, `>12:1` primary text, `>5:1` secondary, illuminated pill toggles, no glyph that hides state | Shared `BTTheme` across all three |
| 5 | Scroll-over-slider accidents; no readouts; undo flooding | Phoblographer (2025); Audit #5, #12 | **`OpticalSlider`**: tabular numeric readout + unit, double-click reset, `Option` 0.2× fine scrub, scroll-safe by construction, one coalesced undo per gesture (`beginCoalescedEdit`/`endCoalescedEdit`) | Shared component |
| 6 | Filter chips dressed as tabs; modal Lighttable/Darkroom | PIXLS (`thumper`, `Pascal Obry`, `EspE1`, 2026) | **Real tabs where tabs are meant, pills where filters are meant**; stage switching is a segmented control on the same document — no modal mode change | Aperture: 7 dock pills; Focus: 4 true tabs; Velocity: 3-stage switcher |
| 7 | Physics sprawl (`Diffuse or Sharpen`) and flat ungraded starts | PIXLS 2025; Raub (Dec 2025) | **Intent presets + editable Shoot Brain**: one-click Auto-Grade and Match Look that write real IOPs (no opaque LUT), with named presets (`Lens Deblur`, `Local Contrast`, `Dehaze`) mapped to the right op | Aperture: Auto in the dock; Focus: Develop top bar; Velocity: Shoot Brain card |
| 8 | Buried AI, weak brush, invisible mask boundaries | PIXLS 2025; darktable 5.6 notes; PhotoLab 9 | **First-class ANE masking**: one-click Subject / Sky / Skin / Background, click-to-pin with visible `+` / `-` pins, invert, feather, per-mask Exposure | Aperture: AI Mask intent; Focus: Masking tab layer list; Velocity: AI Masks accordion |
| 9 | No fast before/after, no truthful 1:1 | Audit #6, #8; darktable 5.6.1 preview rollback | **GPU Before/After** via `bt_render_original_to_texture`: hold for original, split curtain (GPU blit of the original texture through the drawable), side-by-side; 100% computed from `bt_get_raw_info` × backing scale | Shared `DarkroomMetalCanvas` |
| 10 | Slow culling; no batch edit sync | PIXLS; Lightroom 15.x; Capture One | **Zero-import folder sessions + ANE cull + explicit sync**: embedded-preview thumbnails at 100+ RAW/s, `P`/`X`/`U`/1-5, focus-sharpness and eyes-open badges, one-click *Sync Edits to All Picks* writing `.xmp` sidecars | Velocity's whole first and third stages; Aperture's filmstrip; Focus's filmstrip |

The design consequences are specified in [`DESIGN_SYSTEM.md`](./DESIGN_SYSTEM.md); the defects being replaced are catalogued in [`CURRENT_APP_UI_AUDIT.md`](./CURRENT_APP_UI_AUDIT.md).

---

## 4. 2025–2026 Cross-Competitor Deep Dive (Lightroom 15/16, Capture One, DxO PhotoLab 9/10, DaVinci Resolve 21, Photomator, Nitro, Affinity)

Round-two field notes, one row per defect a photographer actually reports in 2025–2026. The right column is the Blazingtable Studio decision that closes it.

### 4.1 Verified pain points

| Competitor | Verified pain point (2025–2026) | What it costs the photographer |
|---|---|---|
| **Lightroom Classic 15 / 16** | Long-session Develop freezes and beachball spikes on 45–61 MP R5/GFX files; catalog rebuilds after a crash; GPU acceleration toggle that help text tells you to switch *off* | The edit you were making is gone; export queues stall behind a sync index |
| **Lightroom Classic 15 / 16** | **No true Waveform or RGB Parade** — only a luma/RGB histogram in the Develop panel (a *Loupe* overlay, not a scope) | You cannot read cast vs. clip in the shadows; skin work is guesswork |
| **Capture One** | Speed Edit (hold a key, drag anywhere) is beloved but **buried in a modal picker**; nothing tells you which keys are live | The feature exists and new users never find it |
| **Capture One** | Skin Uniformity is per-file work; batch skin work means duplicate variants or a Session round trip. Subscription tiering keeps raising the price of the same three tools | Cost per keeper goes up every year |
| **DxO PhotoLab 9 / 10** | Auto-Optics is superb, but the **histogram is not sticky** — it scrolls away with the palette, so you grade blind | Constant scrolling to re-read the scope |
| **DxO PhotoLab 9 / 10** | Depth masks + DeepPRIME are excellent, yet palettes are dense and text-heavy; labels truncate at narrow widths | Dense chrome eats the canvas for the thing you do every frame |
| **DaVinci Resolve 21** | 4-way color wheels and full scopes are the reference — and the rest of the app is a video editor's timeline, not a RAW pipeline | Right controls, wrong product around them |
| **Photomator / Nitro (Apple Silicon)** | Native speed and restraint are right; scene-referred depth, open `.xmp` sidecars and a batch proof sheet are missing | Fast but shallow; no exit path to darktable |
| **Affinity (Oct 2025 reset)** | One free app, one window, switchable studios — which reset everyone's price expectation for pro RAW tooling | Any paid alternative must justify itself with depth |

### 4.2 The 15 "Steal This / Invert Their Defect" UI wins shipped in Blazingtable Studio

| # | Win | Stolen from | Defect it inverts |
|---|---|---|---|
| 1 | **One 42 pt titlebar**: filename + `6000×4000 · P3 EDR`, 3-workspace switcher, `⌘K` pill, live `1.8ms · 120Hz · EDR`, undo/redo, white Export | Aperture / Photomator restraint | Lightroom's stacked bars + Capture One's chrome sprawl |
| 2 | **Three named workspaces on one document** — `Develop` (`⌘1`), `Canvas` (`⌘2`), `Cull` (`⌘3`), Develop by default | Affinity's unified-app idea | darktable's modal Lighttable/Darkroom switch |
| 3 | **Sticky scope header** above every inspector tab | Resolve's fixed scopes | DxO's non-sticky histogram |
| 4 | **True RGB Parade** with 25/50/75 graticules and 10 % peak headroom so sky spikes never flatten | Resolve scopes | Lightroom's missing Waveform/Parade |
| 5 | **Speed Edit HUD pill** — hold `Q`/`W`/`A`/`S`/`1`/`2`/`Z`, drag or scroll, `Space` resets, key-up commits, floating keycap + amber bar + tabular readout | Capture One Speed Edit | Capture One's hidden modal picker |
| 6 | **Tactile 3-Way / 4-Way / Focus color wheels** wired straight to `colorbalancergb`, neutral-calibrated (no neon) | Resolve 4-way wheels | Resolve's video-editor shell |
| 7 | **8-band visual HSL equalizer** with one-click *Skin Balance* | Capture One Skin Uniformity | Per-file skin work |
| 8 | **Draggable 9-band tone curve** with histogram backdrop and `Flat / Soft S / Shadow + / Roll-off` | Resolve curves | DxO's dense slider palettes |
| 9 | **One-click Auto-Optics** on the Smart Start bar | DxO Auto-Optics | Buried per-lens dialogs elsewhere |
| 10 | **Non-modal Export & Proof sheet** (`⌘E`): gamut, zebras, 16-bit EDR headroom, 4 recipes, batch sync, live integrity footer | Photoshop-style proofing | Capture One / Lightroom modal export dialogs that freeze the pipeline |
| 11 | **Global `⌘K` palette** that works from all three workspaces | Focus prototype / Raycast | darktable's vocabulary lock-in |
| 12 | **Zero-truncation tabs** — `Light · Color · Masks · All 46` (5–6 chars each) | Photomator restraint | DxO / Capture One label ellipsis |
| 13 | **Hold `\` for original, `Tab` solo, `F` filmstrip, `C` crop, `M` mask, `J` zebras** — no modifier gymnastics | Aperture / Lightroom muscle memory | Modal mode switching |
| 14 | **True-aspect cull thumbnails** in a neutral `#0E0E11` 3:2 box (`.fit`, never stretched) + high-contrast `AF` badges | Photomator grid | Squished portraits and `AF 100.00` over white sky |
| 15 | **Pipeline integrity footer** — `GPU ms · Dispatches · NaN: 0 · ANE active` always visible in the export sheet | Resolve's node/scope readout | Silent freezes with no telemetry to point at |
