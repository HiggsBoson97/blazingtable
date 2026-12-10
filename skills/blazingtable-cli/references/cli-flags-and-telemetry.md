# CLI Flags, `--core --conf`, Exit Codes & Telemetry Reference (v0.4.0)

Load this reference when mapping full `darktable-cli` invocations, batch directories, `.dtstyle` lookups, ICC profiles, exit codes, or parsing `--log-json`.

## Complete Flag Reference

### Positional & Batch Input/Output
- `blazingtable-cli <input_file|input_dir> [sidecar.xmp] <output_file|output_dir>`
- `--import <file|dir>` — Add input image or folder (repeatable; supports mixed RAW + HEIC/JPG/PNG/TIFF in one Metal engine init).
- `--out-ext <ext>` — Output extension (`jpg`, `png`, `tif`, `heic`) when destination is a directory, or overrides single-file extension.
- `--overwrite` — Explicitly overwrite existing output (native default; never silently renames to `_01`).
- `--no-sidecar-autoload` — Disable automatic pickup of `<input>.xmp`.

### Standard `darktable-cli` Flags
- `--width <px>`, `--height <px>` — Bounding box max dimensions (`0` = full resolution; never upscales unless `--upscale true`).
- `--hq <0|1|false|true>` — Accepted; Blazingtable always runs pure FP32 HQ.
- `--upscale <0|1|false|true>` — Allow scaling above source dimensions (default: `false`).
- `--apply-custom-presets <0|1|false|true>` — Accepted for drop-in compatibility.
- `--export_masks <0|1|false|true>` — Export every evaluated module mask as `<output_stem>_<op>_<instance>_mask.png` (16-bit grayscale PNG).
- `--style <name|path.dtstyle>` — Apply darktable XML `.dtstyle` file. Search order: explicit path → `<name>.dtstyle` → `$BLAZINGTABLE_STYLES/<name>.dtstyle` → `~/.local/share/blazingtable/styles/<name>.dtstyle`.
- `--style-overwrite` — Replace existing history with the style instead of appending.
- `--icc-type <type>` — `SRGB`, `DISPLAYP3`, `ADOBERGB`, `REC2020`, `LIN_REC2020`, `NONE`. Run `--help icc-type` for live list.
- `--icc-file <path.icc|.icm>` — Load custom ICC profile natively via Apple ColorSync (`CGColorSpaceCreateWithICCData`, zero `lcms2`).
- `--icc-intent <intent>` — `PERCEPTUAL`, `RELATIVE_COLORIMETRIC`, `SATURATION`, `ABSOLUTE_COLORIMETRIC`, `LAST`. Run `--help icc-intent` for live list.
- **Export metadata**: every JPEG/TIFF/PNG/HEIC carries the source `DateTimeOriginal` (fallback `DateTimeDigitized` → TIFF `DateTime` → LibRaw timestamp), `Make`/`Model`, lens, ISO, aperture and shutter when known — including sparse mobile DNGs whose LibRaw identity is empty or numeric-only (ImageIO + direct EXIF-tag fallback). Exported files always embed a real ICC profile for sRGB/Display P3/custom profiles: JPEG APP2 `ICC_PROFILE`, PNG `iCCP`, TIFF tag 34675; sRGB is no longer assumed implicitly by the viewer.
- `--bpp <8|16>` — Deprecated compatibility flag (mapped to `png/bpp` and `tiff/bpp` with warning).
- `--library <path>` — Accepted as isolated no-op (Blazingtable never touches darktable SQLite DBs).
- `--verbose`, `--version` (`-v`), `--help` (`-h`) `[icc-type|icc-intent]`.
- `--luacmd <cmd>` — **Fails loudly (`exit 2`, `UNSUPPORTED_FLAG`)**.

### `--core` & `--conf` Keys
Pass `--core` before darktable core flags (`--configdir`, `--cachedir`, `--tmpdir`, `--library`, `-d pipe|perf|all`, `--conf key=value`):
- `plugins/imageio/format/jpeg/quality=<1..100>` (default `95`)
- `plugins/imageio/format/png/bpp=<8|16>` (default `16`)
- `plugins/imageio/format/tiff/bpp=<8|16>` (default `16`)
- `plugins/darkroom/rasterfile/root=<dir>` (overrides root folder stored in `rasterfile` v1 params)
- `opencl`, `opencl_device_priority`, `worker_threads` — accepted cleanly.
- Any unknown `--conf` key emits a structured `UNKNOWN_CONF_KEY` warning (never silently dropped).

### Native Blazingtable Compiler, Diagnostic & AI Flags
- `--edit-json <spec.json>` — Compile declarative JSON edit spec → `PipeState` (+ optional `write_xmp`) and render.
- `--dump-xmp-json <file.xmp>` — Decompile binary `.xmp` to readable JSON (instant pre-init).
- `--validate <file.xmp|spec.json>` — Validate syntax, supported ops, masks, raster paths, and `iop_order_list` in `< 6 ms` without waking Metal.
- `--print-schema` — Emit JSON Schema for `--edit-json`.
- `--list-ai-models` — List all 4 AI tasks, active backends, and CoreML search dirs (`$BLAZINGTABLE_MODELS`, `~/.local/share/blazingtable/models`, `/opt/homebrew/share/blazingtable/models`).
- `--log-json` / `--compat-report` — Machine-readable JSON telemetry to stdout (single object for 1 file, `{"ok":true,"count":N,"items":[...]}` for batch).
- `--on-unsupported=<error|warn|ignore>` — Default `error`.
- `--dt-target <5.6|5.7>` — Target XMP struct version for `write_xmp`.
- `--compat-exit-codes` — Collapse all non-zero exit codes to `1`.
- `--session <name>` — Route render through a persistent warm `blazingtabled` Metal 4 daemon (auto-spawned on `/tmp/blazingtable_<uid>_<name>.sock`, `0600`; cuts warm 24 MP iterative edits from ~300–1100 ms to ~0.85 ms GPU+IPC / ~2.7 ms JPEG export, bit-identical to cold CLI).
- `--live-push` — Push an `--edit-json` patch live into an open `Blazingtable.app` window (default `--session desktop`) or running daemon at 120 Hz (`< 1 ms`).
- `--no-disk-write` — Skip disk encode in `--session` mode for ultra-fast warm GPU/audit probing.
- `--daemon-stop` — Cleanly shut down the named `--session` daemon.
- `--cull <dir|file>` — Offline parallel ANE+Metal shoot culling (embedded previews + Vision face/eye-openness + continuous RMS-Laplacian sharpness + 256-bin exposure/WB JSON ranking). Emits `burst_id` (<= 2.0 s capture groups), `raw_sharpness`/`focus_sharpness`, per-eye `eyes_detected_count`/`eyes_closed_count`/`eye_closed_confidence`, per-item `cpu_ms`/`wall_ms`, batch `total_ms`/`ms_per_image`/`cpu_ms_total`, and separates hard `reject_reasons` from `suspect_reasons` (e.g. `closed_eyes_suspect` → `pick_flag:"review"`).
- `--match-look <ref_img>` — Solve an editable look match directly into standard IOPs (`exposure`, `toneequal`, `colorbalancergb`, `colorequal`, `agx`, 0 opaque LUTs; repeatable for multi-ref).
- `--auto-grade` — 1-click editable auto-grade into standard IOPs.
- `--impact <0..1.25>` — Strength scale for `--match-look` / `--auto-grade`.
- `--write-xmp <out.xmp>` — Persist the computed `PipeState` as a darktable-compatible `.xmp` sidecar.
- `--hdr-gainmap` — Export standards-compliant ISO 21496-1 / Apple Adaptive HDR Gain Map JPEG or HEIC (simultaneous SDR base + log2 HDR auxiliary gain map via Apple ImageIO).
- `--hdr-pq` — Export 10-bit ITU-R BT.2100 PQ (ST 2084) Rec.2020 HEIC via Apple Media Engine.
- `--hdr-headroom <0.5..4.0>` — HDR highlight headroom stops above SDR white (default `2.5`).
- `--auto-lens` — Zero-config embedded RAW optical correction + spatially-varying radial corner Lens Sharpness Optimization (zero `lensfun`).
- `--ai-mask <subject|background|sky|skin|hair|eyes|teeth|clothes|point:x,y|box:x0,y0,x1,y1>`, `--ai-mask-out <mask.png>`.
- `--ai-raw-denoise [0..1]` (default `0.30`) — Metal 4 Bayer denoise in the Anscombe-VST domain, ISO-adaptive sigma, low-ISO guard.
- `--ai-raw-blend <0..1>` (default `0.70`) — how much of the denoised result replaces the original; honoured by the kernel **and** part of the render-cache key, so slider scrubbing never shows stale pixels.
- `--ai-denoise [0..1]` (default `0.65`) — Metal 4 opponent (linear Rec.2020 luma + signed-sRGB chroma) bilateral denoise with a gated stride-2 pass.
- `--ai-detail <0..1]` (default `0.35`) — exact 3×3 B3-spline DWT detail recovery; chroma detail is a bounded `0.5×` of this value.
- `--ai-upscale <2|4>` — Apple hardware MetalFX **spatial** scaler in `HDR` (scene-linear) colour-processing mode. RealPLKSR/CoreML weights are not executed.
- `--ai-upscale-sharpness <0..1>` (default `0.0`) — off by default; bounded luminance-only unsharp (`≤ +7.5 %`) after upscaling.

> **Behavioural notes (see `--list-ai-models` for the authoritative backend report)**
> - ISO conditioning applies to **RAW-origin** inputs only. Processed RGB inputs (PNG/TIFF/HEIC) ignore their EXIF ISO, so hand-denoiser strength stays predictable.
> - `ai_denoise` / `ai_upscale` report `coreml_executed:false`: nind_rgb and RealPLKSR weights are not shipped, so `active_backend` is `metal4_opponent_dwt_fp32` / `metalfx_spatial_hw`.
> - `ai_raw_denoise` `sigma_model` is `anscombe_vst_iso_sqrt`; set `BLAZINGTABLE_MODELS` (or drop a model into `~/.local/share/blazingtable/models`) to enable a CoreML RawNIND path when one is exported.
- `--p3`, `--vp <WxH>`, `--quality <0..1>`, `--no-fusion`.

## Exit Codes

| Code | Meaning |
|---|---|
| `0` | Success (or valid in `--validate`) |
| `2` | CLI / argument / missing input / `--validate` failure (fast pre-init, `< 10 ms`) |
| `3` | XMP / JSON / style / raster dimension validation error |
| `4` | Metal init, image decode, GPU execution, or export failure |

## `--log-json` Schema (Single-File Output)

```json
{
  "ok": true,
  "version": "0.4.0",
  "input": "...",
  "output": "...",
  "is_rgb_input": false,
  "fp32_pipeline": true,
  "geometry": {
    "raw_width": 6048, "raw_height": 4024,
    "raw_crop_left": 12, "raw_crop_top": 0,
    "rawprepare_width": 6024, "rawprepare_height": 4024,
    "exif_width": 6024, "exif_height": 4024,
    "exif_orientation": 8,
    "out_width": 935, "out_height": 1400
  },
  "audit": {"nan_count": 0, "inf_count": 0},
  "timing_ms": {"load": 31.2, "gpu": 6.5, "export": 1.8, "total": 237.1},
  "dispatches": 10,
  "fused_ops": 7,
  "mask_passes": 1,
  "ai": {
    "used": true,
    "mask_backend": "apple_vision_instance_ane",
    "mask_ms": 121.1,
    "raw_denoise_backend": "metal4_bayer_vst_fp32",
    "raw_denoise_sigma_q": 0.00832,
    "iso": 3200,
    "raw_denoise_iso": 3200,
    "rgb_denoise_backend": "metal4_opponent_dwt_fp32",
    "rgb_denoise_iso": 0,
    "upscale_backend": ""
  },
  "match_look": {
    "used": true,
    "impact": 1.0,
    "groups": "normalize,tone,color",
    "scene_similarity": 0.90,
    "low_similarity_attenuated": false,
    "effective_color_scale": 1.0,
    "solver_renderer_drift_de": 0.0,
    "pre_de2000": 21.94,
    "post_de2000": 2.43,
    "reduction_pct": 88.9,
    "solve_ms": 90.7
  },
  "optics": {
    "auto_lens": true,
    "verified_profile": true,
    "source": "dng_opcode_list3",
    "k1": -0.065,
    "k2": 0.012,
    "vig_corr": 0.28,
    "lens_sharpness": 0.45,
    "focal_mm": 35.0,
    "aperture": 1.8,
    "lens_name": ""
  },
  "exposure_instances": 2,
  "colorbalancergb_instances": 1,
  "rasterfiles": 0,
  "opaque_entries": 0,
  "warnings": []
}
```

### v0.7.1 Visual-Quality Flags

- `--match-groups <normalize,tone,color>` — Restrict `--match-look` to any subset of `normalize` (exposure + WB), `tone` (`toneequal` + `colorbalancergb.contrast`), or `color` (`colorbalancergb.saturation_global` + 3-way tint + residual `colorequal`).
- `--force-match` — Override the automatic `LOW_SCENE_SIMILARITY` attenuation guardrail when transferring looks across dissimilar scenes.
- `--ai-mask-overlay <out.jpg|png>` — Export a semi-transparent ruby mask overlay with boundary rim for quick visual QA.
- `--hdr-gainmap` — GPU-computed ISO 21496-1 (`hdrgm:*` + Apple `HDRGainMap:*`) matched-shoulder gain map with bit-exact SDR base (`0.00 ΔE2000`, exact sRGB/P3 primaries) and `0.0%` midtone gain leakage.
- `--auto-lens` — Parses embedded DNG `OpcodeList3` (`WarpRectilinear`, `FixVignetteRadial`) and Sony MakerNote optical tags (`0x7032`/`0x7035`/`0x7037`), applies 16-tap Catmull-Rom warp + 2-pass multi-scale luminance radial sharpening with noise-floor coring, and never invents `k1`/`vig` when no verified optical profile exists.

## High-Throughput Pipelined Batch Binary (`blazingtable-batch`)

For 50–1000+ RAW exports with overlapping CPU LibRaw decode + dual-lane Metal GPU + NEON JPEG/HEIF export, use the companion `blazingtable-batch` binary installed alongside `blazingtable-cli`.
