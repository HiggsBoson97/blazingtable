# AGENTS.md — Independent Big-League v1.0 Contract

Authoritative contract for AI coding agents and photo-editing agents on **Blazingtable**. Read it before
changing architecture, adding an op, or cutting a release. It never reads, writes, wraps, or ships any
third-party editor's sidecars, catalogs, config, or code.

## 1. Non-negotiable architecture

1. **One binary — `blazingtable`** (`src/cli/main.mm` dispatcher, adapters in `src/cli/*_cli.mm`).
   Subcommands: `render`, `batch`, `agent`, `cull`, `dust-detect`, `match`, `cache`, `models`, `schema`,
   `docs`, `bench`, `list-ai-models`, `version`, `help`. Never add a second CLI, side protocol, server bridge.
2. **One authoritative grade sidecar — `.btgrade`** (`src/core/btgrade_codec.*`, `src/studio/`): JSON, versioned,
   content-addressed graph + hash-chained ledger + atomic store. `ops[]` is the same declarative
   array `render --edit-json` accepts. `--sidecar btgrade|xmp|both` adds an optional portable
   `.xmp` interoperability subset (`src/core/xmp_sidecar.*`: rating, label, keywords, crs develop
   fields) that never replaces `.btgrade` and never encodes the op array. No foreign catalog or config is read.
3. **One op catalog** (`src/core/module_catalog.cpp`): `blazingtable schema` and `docs` are generated
   from it, so documentation cannot drift from the engine.
4. **100% Apple Silicon native, zero cheap fallbacks.** Metal 4 FP32 compute, zero-copy Unified
   Memory, CoreML (`SAM 3.1 + BiRefNet v2`, `Ansel`, `SCUNet`, `RealPLKSR` 2x/4x), Media Engine, and
   `hs-decide-1-flash` (`MLX Q8`, 0 generated tokens, resident helper `tools/decide_worker.py`; ANE
   blocked per `impossible/ane-full-hs-decide-1-flash.md`). Missing weights fail loudly with
   `[MODEL_NOT_INSTALLED]` (exit `4`) — never Vision masking, MetalFX, or non-neural VST/DWT fallbacks.
5. **Multi-backend RAW ladder, honest diagnostics** (`src/core/raw_loader.mm`): vendored static
   LibRaw 0.23+ → Apple `CIRAWFilter` (`ciraw`) → ImageIO (genuine RGB only, `imageio-rgb`); failures
   emit `UNSUPPORTED_RAW_COMPRESSION: <Make> <Model> (compression <n>)`.
6. **`Blazingtable.app`** links the same `libblazingtable_core.a` and Studio Kernel C ABI as the CLI.
7. **No `-ffast-math`:** host TUs compile `-fno-fast-math`, so `std::isfinite()` guards execute.

## 2. Hard invariants (checked every release)

| Invariant | Gate |
|---|---|
| **0 forbidden dynamic links** (`gtk gdk cairo pango glib X11 OpenGL OpenCL onnx lensfun gphoto flickcurl colord libraw MetalFX`), **0 legacy fallback symbols** | `make forbidden-libs`, `make no-legacy-fallbacks` |
| **No absolute local paths** in tracked files or shipped binaries (`strings`), **no `-ffast-math`**, version/schema/test-wiring/link parity | `make privacy`, `scripts/check_repo_parity.py` |
| **No black frames, no NaN/Inf** on every golden-shoot fixture; every op round-trips `.btgrade` → `--edit-json` → render | `make test`, `bench/edit_contract.py` |
| **Universal RAW** (`DNG ARW CR2 CR3 NEF RAF ORF RW2`), **real A/B numbers** per claim (workload, hardware, peak RSS), **read-only sources** | suites, release notes, review |

## 3. Verification gate (3 tiers)

1. **Tier 1 — contract & surface (CI-safe).** `make check-fast`: build + audit + C++ studio proofs + non-AI Python suites + `bench-smoke`.
2. **Tier 2 — real-engine E2E.** `make test`: Tier 1 + every CoreML AI suite + `bench/edit_contract.py`
   (weights installed, serial, max 2 concurrent renders): `.btgrade` round trip, `colorbalancergb`, `bilat`,
   `ai_denoise`/`ai_upscale`/`ai_mask`, `agent`, `batch --parallel 1|N`, `cull`, zero NaN/Inf.
3. **Tier 3 — real shoot fixtures (when present locally, read-only).** Resolve through `$HOME` at
   runtime; never embed fixture paths in code or docs.

## 4. Codebase map (every tracked top-level folder)

| Path | Responsibility |
|---|---|
| `src/core/`, `src/studio/`, `src/platform/` | `types.h` (`PipeState`, `layers`), `time_util.h`, RAW ladder, op catalog + schemas, `.btgrade` codec, DNG colour, LUT loader, `spline_lut.*`, `layer_dag.*`, `diff_grader.*`, `dust_radar.*`; `grade_graph`, `edit_ledger`, `studio_store`, `studio_kernel` RPC (`ai.prewarm|evict|cache_status|cache_precompute|cache_evict|dust.detect|scopes.inspect|grade.solve_match`); `platform_compat` (SHA-256, exe path, RSS/RAM, LZ4, `parallel_for`) |
| `src/metal/`, `src/silicon/`, `src/bridge/` | Metal 4 FP32 kernels + `shader_fuser` (retouch / Pro Color / scopes / layer DAG / inverse grade) + ICC soft-proof; CoreML behind `ai_residency` + `.btcache/` LZ4 `feature_cache` + Media Engine; C ABI to Swift 6 |
| `src/cli/`, `src/app/` | `blazingtable` dispatcher + adapters; SwiftUI + MetalKit 120 Hz darkroom |
| `skills/blazingtable/` | Authoritative agent skill (`SKILL.md` + `references/ops-and-grade.md`) |
| `tests/`, `bench/` | Behavioral/contract suites; `btio.py`, `edit_contract.py`, fixture generator, stacks |
| `scripts/`, `tools/`, `design_system/`, `impossible/` | `check_repo_parity.py` gate; `convert_v090_models.py` + `decide_worker.py` (installed to `share/blazingtable/`); UI design-system docs; blocked-approach records (e.g. ANE `hs-decide-1-flash`) indexed by `impossible/AGENTS.md` |
| `third_party/libraw/` | Vendored static LibRaw 0.23+ |
| `.github/workflows/`, `Formula/`, `install.sh` | `ci.yml` (PR + `main`), `release.yml` (tag `v*`), Homebrew formula, installer |
| `CMakeLists.txt`, `Makefile`, `README.md`, `session-recap.md`, `LICENSE`, `.gitignore` | Build graph + flags, single-command gates, contract docs, handoff capsule, GPL-3.0, ignore list |

## 5. Build, verify, ship

```bash
make build         # CMake (JOBS = ncpu - 1): core lib, blazingtable, Blazingtable.app
make audit         # forbidden-libs + privacy + no-legacy-fallbacks + repo parity
make check-fast    # CI-safe: build + audit + C++ proofs + non-AI suites + bench-smoke
make test          # check-fast + every CoreML AI suite (full local gate)
make install       # binary + metallib + converter script into ~/.local (PREFIX=... overrides)
make install-app   # /Applications/Blazingtable.app (APP_DIR=... overrides)
make install-skill # skills/blazingtable -> ~/.empryo/skills/blazingtable
make package       # universal arm64 tarball + SHA256 in dist/
```

## 6. Release policy

Semantic version per cohesive package (`v0.X.0` capability, `v0.X.Y` fix). Per release: bump
`CMakeLists.txt`, update `README.md`, `skills/blazingtable/` (`make install-skill`),
`Formula/blazingtable.rb` and `session-recap.md`; run `make audit` + `make test`; commit with
`type(scope): subject`; tag/release only with maintainer approval. Never commit media or workstation paths.
