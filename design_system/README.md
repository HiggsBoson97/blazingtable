# Blazingtable UI Research & Design System

> **Historical research (pre-v0.8.0).** These documents are retained as the design
> record for the current app. Any mention of an external editor's sidecar format or
> module order describes the *old* interoperability target and is superseded: the
> shipped contract is the native `.btgrade` JSON sidecar plus the 48-op catalog
> returned by `blazingtable schema ops`.

**Optical Darkroom** — a ground-up native Apple Silicon interface for Blazingtable's Metal 4 + Apple Neural Engine RAW pipeline.

Blazingtable's engine is finished: native Metal IOPs across the full reference scene-referred set, ANE masking and denoise, a bidirectional JSON ↔ `.xmp` compiler, and zero GTK/Cairo/X11/OpenGL/OpenCL/ONNX links in any shipped binary. What was missing is a desktop interface worthy of it. This directory contains the research, the forensic audit of the current prototype, and the design system plus three runnable prototypes built to replace it.

---

## Reading order

| # | Document | Contents |
|---|---|---|
| 1 | [`RESEARCH_REFERENCE_VS_COMPETITORS.md`](./RESEARCH_DARKTABLE_VS_COMPETITORS.md) | 2025-2026 primary-source synthesis of reference's UX failures (Becker Wales, PIXLS.us, GitHub #15994/#19596, The Phoblographer, XDA, Andrew Raub), an 8-way competitor matrix (Lightroom, DxO PhotoLab 9/10, Affinity by Canva, AfterShot Pro 3 with its Jan 2021 currency caveat, Capture One, Photomator), and the 10-point pain-point → primitive matrix. |
| 2 | [`CURRENT_APP_UI_AUDIT.md`](./CURRENT_APP_UI_AUDIT.md) | Forensic audit of the current app: proof that it is **not** reference's GTK UI but an 883-line single-file AppKit + `MTKView` prototype, the 13 verified defects with `file:line` citations, the systemic diagnosis, and the engine/bridge preconditions (all now met). |
| 3 | [`DESIGN_SYSTEM.md`](./DESIGN_SYSTEM.md) | The Optical Darkroom system: measured palette and contrast tables, 4pt scale, typography, `OpticalSlider` ergonomics, 3-tier progressive disclosure to all 46 IOPs with 0% raw JSON, the `⌘K` synonym map, the canvas contract, the three prototypes, and KLM targets for six canonical tasks. |
| 4 | This file | Orientation, invariants, and where each rule lives in code. |

Read in that order. Document 1 explains why the interface must change, document 2 proves what is broken today, document 3 specifies the replacement.

---

## Non-negotiable UI invariants

1. **Zero forbidden libraries.** Swift + SwiftUI + AppKit + MetalKit only. The `otool -L` gate (`AGENTS.md:24-26`) applies to the UI too: no GTK, Cairo, Pango, X11, OpenGL, OpenCL, ONNX Runtime.
2. **One source of truth.** `PipeDocument` projects `bt_get_state_json()` and writes surgical per-op patches. No shadow edit model that overwrites the engine — that is what destroyed Auto-Grade, Match Look, `.xmp` stacks and live CLI edits in the baseline (`BlazingtableApp.swift:161-225, 596-605`).
3. **Display and optics state survive every edit.** `edr_linear`, `hdr_headroom_ev`, `clipping_zebras`, soft-proof colour space and `lens.auto_lens` are preserved by `preserve_display_options()` across all state-mutating bridge calls (`bt_capi.mm:37`).
4. **Measured contrast, not asserted.** `textPrimary` 13.2-17.3:1, `textSecondary` 5.6-7.4:1 across every surface. `textMuted` (3.0-4.0:1) is decorative only and never carries a value. Failures like reference's `1.62:1` cannot ship.
5. **Progressive disclosure.** Core 8 on launch, task-intent packs next, the full 46-op catalogue behind `⌘K` or *All 46*. **Zero raw JSON** anywhere on a photographic surface.
6. **A gesture is one undo step.** `beginCoalescedEdit()` / `endCoalescedEdit()` around every drag.
7. **The canvas is an instrument.** Before/after (hold, split wipe via GPU blit, side-by-side), truthful 1:1 from `bt_get_raw_info`, on-canvas crop and AI mask pins, demand-driven 120 Hz.

---

## Where each rule lives

| Layer | Path | Role |
|---|---|---|
| Tokens & components | `src/app/Theme/DesignTokens.swift` | `BTTheme`, `BTSpace`, `BTRadius`, `OpticalSlider`, `LiveScopeView`, `DarkroomBadge` |
| Module catalogue | `src/app/Core/ModuleCatalog.swift` | All 46 native Metal IOPs as `ModuleSpec` (display name, technical name, synonyms, presets, params, tier) |
| Document model | `src/app/Core/PipeDocument.swift` (+ `PipeDocumentTypes.swift`, `PipeDocument+Workflow.swift`, `PipeDocument+Controls.swift`, `PipeDocument+Studio.swift`) | `@Observable` projection of engine state, coalesced undo, cull flags, batch sync, display options |
| Canvas | `src/app/Canvas/DarkroomMetalCanvas.swift` | 16-bit EDR `MTKView`, split-wipe GPU blit, crop and AI-pin overlays, drop target |
| Prototype A | `src/app/Workspaces/FocusIntentPrototype.swift` (`ApertureCanvasPrototype` view) | Canvas-first direct manipulation, floating glass dock |
| Prototype B | `src/app/Workspaces/FocusIntentPrototype.swift` (`FocusIntentPrototype` view) | Progressive-disclosure studio, `⌘K` palette |
| Prototype C | `src/app/Workspaces/VelocityShootPrototype.swift` | Cull → Loupe → Deliver production line |
| Host app | `src/app/main.swift` | Window, menu bar, prototype switcher, CLI and screenshot flags |
| Engine bridge | `src/bridge/bt_capi.h`, `bt_capi.mm` | `bt_render_original_to_texture`, display-option preservation, state JSON |
| JSON ↔ `.xmp` | `src/core/xmp_codec.cpp` | `serialize_pipestate_to_json` ↔ `compile_edit_json`, now the same 48-op set |
| Baseline (retired) | `src/app/BlazingtableApp.swift` | The 883-line AppKit prototype audited in document 2; replaced by the files above |

---

## How to evaluate the three prototypes

Run each against the same open RAW and the same `PipeState`, then compare on the six KLM tasks in [`DESIGN_SYSTEM.md` §9](./DESIGN_SYSTEM.md): measured time and click counts, state integrity through an Auto-Grade → drag → CLI-patch → undo → save cycle, screenshot fidelity at 1440×900 and 2560×1440, scrub latency (`≤ 2.5 ms` GPU p50), and whether a Lightroom user can finish global and local develop in under a minute on a cold launch.
