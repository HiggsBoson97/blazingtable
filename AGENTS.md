# AGENTS.md — Independent Big-League v1.0 Contract

Authoritative contract for AI coding agents and photo-editing agents working on **Blazingtable**.
Read this before changing architecture, adding an op, or cutting a release. Blazingtable is a
standalone engine: it does not read, write, wrap, or ship any third-party editor's sidecars,
catalogs, config, or code.

## 1. Non-negotiable architecture

1. **One binary — `blazingtable`** (`src/cli/main.mm` dispatcher, adapters in `src/cli/*_cli.mm`).
   Subcommands: `render`, `batch`, `agent`, `cull`, `models`, `schema`, `docs`, `bench`,
   `list-ai-models`, `version`, `help`. Never add a second CLI, side protocol, or server bridge.
2. **One sidecar format — `.btgrade`** (`src/core/btgrade_codec.*`, `src/studio/`). JSON, versioned,
   diffable, content-addressed graph + hash-chained edit ledger + atomic store. `ops[]` is the same
   declarative array `render --edit-json` accepts, so one schema covers every path. No other sidecar
   format may be introduced, imported, or exported.
3. **One op catalog** (`src/core/module_catalog.cpp`). `blazingtable schema ops` is generated from it,
   `blazingtable docs` renders from it; documentation cannot drift from the engine.
4. **100% Apple Silicon native, zero cheap fallbacks.** Metal 4 FP32 compute, zero-copy Unified
   Memory (`MTLResourceStorageModeShared`/`IOSurface`), CoreML (`SAM 3.1 + BiRefNet v2`, `Ansel`
   Bayer+X-Trans RAW denoise, `SCUNet` RGB denoise, `RealPLKSR` 2×/4× SR), Media Engine. Missing AI
   weights fail loudly with `[MODEL_NOT_INSTALLED]` (exit `4`) — never Vision masking, MetalFX, or
   non-neural VST/DWT fallbacks.
5. **Multi-backend RAW ladder, honest diagnostics** (`src/core/raw_loader.mm`): vendored static
   LibRaw 0.23+ (native Sony A7 V `ARW 6.0`/32766 + `camera_profiles`) → Apple `CIRAWFilter` →
   ImageIO (genuine RGB only). Failures emit typed `UNSUPPORTED_RAW_COMPRESSION: <Make> <Model> (compression <n>)`.
6. **`Blazingtable.app`** (SwiftUI + MetalKit) links the same `libblazingtable_core.a` and the same
   Studio Kernel C ABI as the CLI, so the GUI and an agent can never diverge.

## 2. Hard invariants (checked every release)

| Invariant | Gate |
|---|---|
| **0 forbidden dynamic links** (`gtk gdk cairo pango glib X11 OpenGL OpenCL onnx lensfun gphoto flickcurl colord libraw MetalFX`) & **0 legacy fallback symbols** | `make audit` |
| **No absolute local paths** or personal media in tracked files (policy strings use `$HOME`) | `make privacy` |
| **No black frames, no NaN/Inf, no unrequested shadow crush** on every golden-shoot fixture | `make test` |
| **Universal RAW support** (`DNG ARW CR2 CR3 NEF RAF ORF RW2`); brand fast paths are additive and must fall back cleanly | real-image suite section |
| **Real A/B numbers** for every performance claim (same workload, same hardware, report peak RSS and any regression) | release notes |
| **Read-only sources**: never modify user photo directories; write only to temp/output paths | review |
| **Documentation must match the engine**: `make audit` + `bench/edit_contract.py` | `make test` |

## 3. "No-BS" Pro-Shoot Verification Gate (3 tiers)

1. **Tier 1 — Contract & surface (fast, synthetic).** `make audit`, then
   `blazingtable schema|docs|agent --describe` must expose the live catalog and **zero** foreign
   verbs or sidecar names. Every op/param must round-trip `.btgrade` → `--edit-json` → render
   pixel-identically (`bench/edit_contract.py`).
2. **Tier 2 — Real-engine E2E (synthetic + agent/cull/batch).** `.btgrade` save/load/render round
   trip, multi-instance `colorbalancergb`, `bilat` (`sigma_r`/`sigma_s`/`midtone`, default
   `midtone = 0.2`), native `ai_denoise`, JSONL `blazingtable agent` (`DOC_NOT_FOUND`, unborn-branch
   `render`, `render.compare`, `doc.inspect`, `grade.patch`, `doc.close`, `shoot.cull`), `batch`
   and `cull` including undecodable-RAW reporting. Assert healthy RGB histograms, EXIF + ICC in
   exported JPEG/TIFF, `nan_count == inf_count == 0`.
3. **Tier 3 — Real castelvetro shoot fixtures (when present locally, read-only).** Render the
   reference `.dng` natively with a healthy histogram; a camera whose compression the decoders reject
   must fail *loudly* with the typed diagnostic and stay cullable. Never embed fixture paths in code
   or docs — locate them through `$HOME` at runtime.

## 4. Codebase map

| Path | Responsibility |
|---|---|
| `src/core/types.h` | `PipeState`, per-op parameter structs, masks/blend, `RawImageInfo`, `PipeStats` |
| `src/core/raw_loader.{h,mm}` | Multi-backend RAW ladder + ImageIO RGB loader + typed diagnostics |
| `src/core/module_catalog.{h,cpp}` | The ONE op/param/default/range catalog + JSON schemas |
| `src/core/btgrade_codec.{h,cpp}` | `.btgrade` envelope, validation, atomic write, boundary codes |
| `src/studio/` | `grade_graph`, hash-chained `edit_ledger`, atomic content-addressed `studio_store`, `studio_kernel` RPC, C ABI |
| `src/metal/` | Metal 4 FP32 kernels, DAG scheduler, shader fuser, dirty/multi-mask caches |
| `src/silicon/` | CoreML `SAM 3.1 + BiRefNet v2`, `Ansel`/`SCUNet`/`RealPLKSR`, `ModelManager`, Media Engine export |
| `src/bridge/bt_capi.{h,mm}` | C ABI between `libblazingtable_core.a` and Swift 6 |
| `src/cli/` | `blazingtable` dispatcher + `render`/`batch`/`agent`/`bench` adapters |
| `src/app/` | SwiftUI + MetalKit 120 Hz darkroom |
| `skills/blazingtable/` | Authoritative agent skill (`SKILL.md` + `references/ops-and-grade.md`) |
| `tests/`, `bench/test_*.py` | Golden-shoot, contract, and visual-invariant suites |

## 5. Build, verify, ship

```bash
make build          # CMake (parallel JOBS = ncpu - 1): core lib, blazingtable, Blazingtable.app
make audit          # forbidden-libs (otool -L) + privacy (tracked-file path scan)
make test           # audit + C++ kernels + every Python suite + bench-smoke
make install        # one binary + metallib into ~/.local (PREFIX=... to override)
make install-app    # /Applications/Blazingtable.app (APP_DIR=... to override)
make install-skill  # skills/blazingtable -> ~/.empryo/skills/blazingtable
make package        # universal arm64 tarball + SHA256 in dist/
```

## 6. Release policy

Every cohesive improvement package ships as its own semantic version (`v0.X.0` capability,
`v0.X.Y` fix, `v1.0.0` once the native pipeline fully replaces every reference workflow).
Per release: bump the version, update `README.md` **and** `skills/blazingtable/` (bump the skill
version, document every new/changed subcommand, flag, op, param, RPC method, exit code and
diagnostic; prune stale entries; `make install-skill`), run the full gate above, commit with
`type(scope): subject`, then tag/release only with explicit maintainer approval.
Never commit personal media, generated images, or absolute workstation paths.
