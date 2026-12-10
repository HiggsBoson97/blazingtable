---
name: blazingtable-cli
description: "Use when processing, color-grading, batch-exporting, AI-masking, denoising, or upscaling RAW/HEIC/JPG/PNG photos via blazingtable-cli or replacing darktable-cli workflows on Apple Silicon."
---

# Blazingtable CLI (`blazingtable-cli` v0.7.2)

Native Apple Silicon (Metal 4 FP32 + Apple Vision/CoreML ANE + MetalFX + Media Engine) drop-in replacement for `darktable-cli`, plus a declarative JSON↔`.xmp` compiler and 4 built-in native AI engines. Zero GTK, OpenCL, ONNX Runtime, `lcms2`, or `lensfun`; 100% isolated from `~/.config/darktable` and darktable's SQLite DBs.

## When to Use

- Exporting or batch-processing RAW (`.ARW`, `.DNG`, `.CR2`, `.CR3`, `.NEF`, `.RAF`, `.ORF`, `.RW2`) or RGB (`.HEIC`, `.JPG`, `.PNG`, `.TIF`) images on macOS Apple Silicon.
- Replacing `darktable-cli` commands with `blazingtable-cli` (drop-in flags, `.xmp` sidecars, `.dtstyle` styles, custom `.icc` profiles, `--export_masks`).
- Running AI subject/point/box masking, pre-demosaic Bayer RAW denoising, RGB denoising + wavelet DWT detail recovery, or MetalFX 2×/4× super-resolution from the CLI.
- Building or patching `.xmp` edits programmatically via `--edit-json`, `--dump-xmp-json`, or `--validate`.

Not for: editing Blazingtable's C++/Metal source code (see the repo's `AGENTS.md`).

## Pick the Workflow Branch

| Goal | Primary Command | Load Reference If Needed |
|---|---|---|
| Replay existing `.xmp` or replace `darktable-cli` | `blazingtable-cli <in> [sidecar.xmp] <out> [flags]` | `references/cli-flags-and-telemetry.md` |
| Batch a folder or multiple files | `blazingtable-cli --import <dir\|file> ... <out_dir> --out-ext <ext>` | `references/cli-flags-and-telemetry.md` |
| Apply a `.dtstyle` XML style | `blazingtable-cli <in> <out> --style <name\|path.dtstyle> [--style-overwrite]` | `references/cli-flags-and-telemetry.md` |
| Programmatic edits, masks, or multi-instance stacks | `blazingtable-cli <in> <out> --edit-json <spec.json> --log-json` | `references/edit-json-and-iops.md` |
| Warm iterative edits (`<= 5 ms` via `blazingtabled`) | `blazingtable-cli <in> <out> --session <name> --edit-json <spec.json>` | `references/cli-flags-and-telemetry.md` |
| Live 120 Hz push into open `Blazingtable.app` | `blazingtable-cli --live-push --session desktop --edit-json <spec.json>` | `references/cli-flags-and-telemetry.md` |
| Inspect or validate a darktable `.xmp` | `blazingtable-cli --dump-xmp-json <xmp>` / `--validate <xmp\|json>` | `references/edit-json-and-iops.md` |
| Run AI masking, RAW/RGB denoise, or 2×/4× upscale | `--ai-mask`, `--ai-raw-denoise`, `--ai-raw-blend`, `--ai-denoise`, `--ai-detail`, `--ai-upscale`, `--ai-upscale-sharpness` | `references/edit-json-and-iops.md` |
| Offline shoot culling (100 RAWs in <= 2s, eye/focus/EV) | `blazingtable-cli --cull <dir\|files...>` | `references/cli-flags-and-telemetry.md` |
| Editable Match Look or 1-click Auto-Grade (0 LUTs, zero GPU drift) | `blazingtable-cli <in> <out> --match-look <ref> [--match-groups normalize,tone,color] [--force-match] --impact 1.0 --write-xmp <xmp>` | `references/cli-flags-and-telemetry.md` |
| ISO 21496-1 HDR Gain Map / 10-bit PQ / `--auto-lens` | `blazingtable-cli <in> <out.heic> --hdr-gainmap --hdr-headroom 3.0 --auto-lens` | `references/cli-flags-and-telemetry.md` |
| Semantic AI mask + ruby visual QA overlay | `blazingtable-cli <in> <out.jpg> --ai-mask skin --ai-mask-out mask.png --ai-mask-overlay qa.jpg` | `references/cli-flags-and-telemetry.md` |

Verify installation first if unsure: `blazingtable-cli --version` (expect `0.7.2+`) and `blazingtable-cli --list-ai-models`.

## Drop-In `darktable-cli` Workflow

Swap `darktable-cli` for `blazingtable-cli` (or `alias darktable-cli=blazingtable-cli`):

```bash
# Single RAW + sidecar -> JPEG (omit sidecar to auto-load <input>.xmp; pass --no-sidecar-autoload to skip)
blazingtable-cli photo.ARW photo.ARW.xmp out.jpg \
  --width 2000 --height 2000 --hq true --upscale false --overwrite \
  --core --conf plugins/imageio/format/jpeg/quality=94

# 16-bit PNG + Display P3 ICC + export every active module mask as 16-bit PNG
blazingtable-cli photo.ARW edit.xmp out.png \
  --icc-type DISPLAYP3 --export_masks true \
  --core --conf plugins/imageio/format/png/bpp=16

# Custom .icc/.icm profile via native Apple ColorSync (zero lcms2)
blazingtable-cli photo.ARW out.tif --icc-file "/System/Library/ColorSync/Profiles/Display P3.icc" \
  --icc-intent RELATIVE_COLORIMETRIC --core --conf plugins/imageio/format/tiff/bpp=16

# Batch folder + extra files -> output directory
blazingtable-cli --import ./shoot_raws/ --import hero.ARW ./exports/ --out-ext jpg --width 2400 --log-json
```

**Done when**: exit code is `0` and all expected output files (and `<stem>_<op>_<inst>_mask.png` files when `--export_masks true`) exist.

## Native Apple Silicon AI Workflow

All 4 darktable 5.7 AI tasks run natively out of the box (zero download, zero ONNX Runtime) on Metal 4 + Vision + MetalFX, and automatically upgrade to CoreML ANE if `.mlmodelc`/`.mlpackage` models exist in `~/.local/share/blazingtable/models/` or `$BLAZINGTABLE_MODELS`. **`--list-ai-models` is the source of truth**: it reports `active_backend`, `coreml_executed`, and a per-task note, so never assume a learned model ran.

| Capability | Backend that actually runs | Defaults |
|---|---|---|
| `--ai-raw-denoise` | `metal4_bayer_vst_fp32` (Anscombe-VST, ISO-adaptive sigma `0.0065·√(ISO/160)`, per-quad signal dependence, low-ISO guard) | `strength 0.30`, `blend 0.70` |
| `--ai-denoise` | `metal4_opponent_dwt_fp32` (linear Rec.2020 opponent + signed-sRGB encode, gated stride-2 pass, exact 3×3 B3-spline DWT) | `strength 0.65`, `--ai-detail 0.35` |
| `--ai-upscale` | `metalfx_spatial_hw` (Apple hardware MetalFX **spatial** scaler, `MTLFXSpatialScalerColorProcessingModeHDR` scene-linear — no Reinhard) | `2×`, `--ai-upscale-sharpness 0.0` |
| `--ai-mask` | `apple_vision_instance_ane` + Metal 4 FP32 mask refine | `--ai-mask subject` |

Honest limits: nind_rgb (RGB denoise) and RealPLKSR (upscale) CoreML weights are **not** shipped/executed; RawNIND runs through a CoreML tile overlap-add path only when a model exists; ISO conditioning for `--ai-denoise` applies to **RAW-origin** inputs only.

```bash
# 1. Pre-demosaic Bayer RAW denoise (runs BEFORE FP32 SRAM RCD demosaic)
blazingtable-cli high_iso.ARW out.jpg --ai-raw-denoise 0.30 --ai-raw-blend 0.70

# 2. RGB denoise + exact wavelet DWT luminance detail recovery (prevents plastic skin/texture)
blazingtable-cli noisy.jpg out.png --ai-denoise 0.65 --ai-detail 0.35

# 3. Promptable & Semantic Vision/CoreML ANE mask + 16-bit PNG & ruby visual QA overlay
blazingtable-cli portrait.ARW out.jpg --ai-mask skin --ai-mask-out skin_mask.png --ai-mask-overlay skin_qa.jpg
blazingtable-cli stage.ARW out.jpg --ai-mask point:0.55,0.60 --ai-mask-out actor_mask.png
blazingtable-cli frame.jpg out.jpg --ai-mask box:0.20,0.20,0.80,0.80 --ai-mask-out box_mask.png

# 4. Native Apple MetalFX hardware 2x or 4x super-resolution (scene-linear HDR contract, sharpening off by default)
blazingtable-cli crop.jpg print.png --ai-upscale 2 --ai-upscale-sharpness 0.0
```

To drive module-level AI masking (e.g. `+0.55 EV` on subject AND `-0.50 EV` inverted background vignette in one pass) or persist AI ops into `.xmp`, use `--edit-json` (`references/edit-json-and-iops.md`).

**Done when**: `--log-json` reports `ai.used == true`, expected backend names in `ai.*_backend`, `ai.raw_denoise_sigma_q > 0` when the Bayer denoiser ran, `ai.raw_denoise_iso` / `ai.rgb_denoise_iso` echoing the ISO that actually conditioned each filter (`0` when it was ignored for processed RGB input), and `audit.nan_count == 0`.

## Agent JSON Edit-Spec & `.xmp` Compiler Workflow

Prefer `--edit-json` over hand-editing binary `.xmp` blobs. It validates before GPU init, auto-transforms upright mask coordinates into sensor space for EXIF orientations `1/3/6/8`, emits valid multi-instance `v50`/`v50_jpg` `iop_order_list` headers, and preserves unknown disabled ops verbatim (`"opaque": true`).

1. **Inspect existing edits (optional)**: `blazingtable-cli --dump-xmp-json photo.ARW.xmp > base.json`
2. **Author a declarative spec** (set `"write_xmp"` to persist a darktable-compatible `.xmp` sidecar; see `references/edit-json-and-iops.md` for all 55+ IOPs and mask schemas):
   ```json
   {
     "write_xmp": "photo.ARW.xmp",
     "ops": [
       {"op": "ai_raw_denoise", "params": {"strength": 0.75, "blend": 0.95}},
       {"op": "exposure", "instance": 0, "params": {"exposure": 0.4}},
       {"op": "exposure", "instance": 1, "params": {"exposure": 0.6},
        "mask": {"opacity": 90, "ai": {"mode": "subject", "export_png": "subject_mask.png"}}},
       {"op": "colorbalancergb", "instance": 0, "params": {"contrast": 0.14, "vibrance": 0.16}},
       {"op": "agx", "params": {"curve_contrast_around_pivot": 2.75}}
     ]
   }
   ```
3. **Validate fast (`< 6 ms`, zero GPU init)**: `blazingtable-cli --validate spec.json`
4. **Render with telemetry**: `blazingtable-cli photo.ARW out.jpg --edit-json spec.json --width 1600 --overwrite --log-json`

**Done when**: `--validate` returns `{"ok":true,...}` and the render returns `{"ok":true,...}` with a valid emitted `.xmp` if `"write_xmp"` was requested.

## Self-Check & Verification Loop

After every non-trivial edit or batch render, verify ALL four checks before finishing:

1. **JSON telemetry gate**: Run with `--log-json` and confirm `ok == true`, `audit.nan_count == 0`, `audit.inf_count == 0`, and `warnings` has no unexpected `UNKNOWN_CONF_KEY`.
2. **Geometry gate**: Confirm `geometry.out_width` × `geometry.out_height` matches the expected EXIF orientation, crop aspect ratio, `--width`/`--height` box, and `--ai-upscale` multiplier.
3. **Sidecar gate**: If `"write_xmp"` was written, run `blazingtable-cli --validate <written.xmp>` and confirm `ok == true`.
4. **Visual gate**: Open the rendered image (and any exported `*_mask.png`) to confirm mask alignment, tonal balance, and highlight roll-off; iterate `--edit-json` and re-render (`~150–400 ms`) until clean.

## Gotchas & Fail-Loud Rules

- **Fail-loud by default (`--on-unsupported=error`)**: Enabled deprecated legacy display-referred ops (`basecurve`, `velvia`, `shadhi`, `globaltonemap`, `bloom`) and all 5 darktable 5.6 silent-wrong traps (missing `mask_id`, missing raster/LUT file, raster dimensions ≠ `rawprepare` sensor dimensions, missing custom `iop_order_list` entry, zero-filled active `blendif`) exit non-zero (`2` or `3`) with structured JSON diagnostics. Disabled legacy ops are safely ignored. Pass `--on-unsupported=warn` only when best-effort replay of legacy sidecars is explicitly wanted.
- **`--luacmd` refuses loudly (`exit 2`)**: Unlike `darktable-cli`, which silently ignores `--luacmd`, Blazingtable fails fast.
- **Mask coordinate spaces**: `--edit-json` defaults `"mask": {"space": "upright"}` (auto-rotated for EXIF 1/3/6/8). Use `"space": "sensor"` only when supplying pre-rotated sensor coordinates.
- **Unlimited multi-mask immunity**: Blazingtable has zero 2-mask / 3-mask raster collision bugs (darktable 5.6 PR #21428 & PR #22837); arbitrary N `rasterfile` instances work cleanly across `flip`, `crop`, and `ashift`.
- **Single-command schema discovery**: Run `blazingtable-cli --print-schema` or `blazingtable-cli --help icc-type` / `--help icc-intent` directly as the live source of truth.

## References

- `references/edit-json-and-iops.md` — Load when writing `--edit-json` specs, multi-instance stacks, masks (drawn/JzAzBz parametric/raster/AI), `patches`, or looking up exact field names & units for the 55+ supported modern darktable 5.7 IOPs.
- `references/cli-flags-and-telemetry.md` — Load when mapping full `darktable-cli` flags, `--core --conf` keys, exit codes, `--log-json` schema, `.dtstyle` search paths, or high-throughput `blazingtable-batch`.
