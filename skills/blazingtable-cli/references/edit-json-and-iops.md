# Declarative `--edit-json` & Modern IOP Reference (v0.4.0)

Load this reference when authoring `--edit-json` files, multi-instance stacks, complex masks, or picking modern darktable 5.7 IOP parameters.

## Top-Level `--edit-json` Structure

```json
{
  "base_xmp": "optional_existing.xmp",
  "write_xmp": "optional_output.xmp",
  "dt_target": "5.6",
  "exif_orientation": 1,
  "ops": [ ... ],
  "patches": [
    {"action": "set|add_instance|enable|disable|remove", "op": "exposure", "instance": 1, "params": {...}}
  ]
}
```

- `base_xmp`: Inherits all modules and opaque entries from an existing `.xmp` before applying `ops`/`patches`.
- `write_xmp`: Emits a valid darktable binary `.xmp` (auto-emits comma-pair `v50`/`v50_jpg` `iop_order_list` whenever multi-instances exist, plus `blazingtable:*` attributes for AI ops).
- `dt_target`: `"5.6"` (default) or `"5.7"` (selects `sigmoid` v3 vs v4 and `agx` v7 vs v8 binary struct sizes).
- Opaque pass-through: `{"op": "basecurve", "enabled": false, "opaque": true, "modversion": 6, "params_blob": "..."}` is preserved verbatim on round-trip.

## Supported `--edit-json` Operations & Parameters

All internal working buffers are **pure FP32 scene-linear Rec2020** (zero early `[0, 1]` clipping before tone mapping).

The **Keys** column lists every accepted parameter and nothing else. `--print-schema` publishes the same contract as `x-blazingtable-ops` (types, array sizes, allowed integer values, aliases). Any other key fails with `UNKNOWN_PARAM`, a wrong type or an unsupported enum value fails with `INVALID_PARAM_VALUE`, and an unsupported op fails with `UNSUPPORTED_OP` (all exit 3). `--dump-xmp-json` emits exactly these canonical keys with float32-exact precision, so a dumped op recompiles to identical pixels.

Beyond the listed keys, `agx` (hue-mix ratio, dynamic-range scaling, linear pivot ratios, auto gamma, base primaries, rotations/outsets/unrotations, `hdr_purity`) and `toneequal` (`feathering`, `contrast_boost`) carry the rest of darktable's binary struct. Those fields are **accepted and preserved field-for-field** (settability: `--edit-json`, `grade.apply`, `grade.patch`; preservation: `.xmp` → Studio `GradeGraph` → `.xmp`, and `--write-xmp` straight from a source sidecar), but they are deliberately **not published** in `--print-schema` / `--describe` / `--dump-xmp-json` because no Metal uniform consumes them yet — publishing them would promise a pixel change that does not happen. Consequence to know: a recompile that round-trips through `--dump-xmp-json` cannot restore them (they stay at their darktable defaults); keep the source sidecar or use the Studio import/export path when they must survive. `filmicrgb` publishes `gray` as an explicit alias of `grey_source`.

### Sensor, Optical & Geometry
| `op` | Keys | Units & notes |
|---|---|---|
| `temperature` | `red`, `green`, `blue` | WB multipliers; stored and dumped as ratios to green |
| `hotpixels` | `strength`, `threshold` | `0..1`; pre-demosaic Bayer outlier removal |
| `rawdenoise` | none | Enable-only pre-demosaic Bayer denoise at fixed strength |
| `flip` | `orientation` | `-1`=EXIF auto, `0`=none, `3`=180°, `5`=90°CCW, `6`=90°CW |
| `crop` | `cx`, `cy`, `cw`, `ch` | Normalized `0..1` upright bounds `[left, top, right, bottom]` |
| `ashift` | `rotation`, `lensshift_v`, `lensshift_h`, `shear` | Rotation in degrees; 3×3 perspective warp |
| `lens` | `k1`, `k2`, `tca_r`, `tca_b`, `vignette_corr`, `lens_sharpness`, `auto_lens` | Native Brown-Conrady geometry (zero `lensfun`); `auto_lens` uses embedded DNG opcodes |
| `cacorrectrgb` | `radius`, `strength` | Radius in px, strength `0..1`; op name cacorrect is accepted as an alias |
| `hazeremoval` | `strength`, `distance` | `0..1`, `0.12..1` |
| `borders` | `size`, `r`, `g`, `b` | Size `0.005..0.4` normalized, color `0..1` |
| `enlargecanvas` | `percent_left`, `percent_right`, `percent_top`, `percent_bottom` | `0..100` |

### Exposure, Color & Tone (Fused into 1 FP32 Dispatch when contiguous)
| `op` | Keys | Units & notes |
|---|---|---|
| `exposure` | `exposure`, `black`, `ev` | EV; `ev` is an alias of `exposure`; multi-instance (`instance` 0, 1, 2, ...) |
| `toneequal` | `ev`, `smoothing`, `exposure_boost` | `ev` is 9 floats for `-8..0 EV` |
| `channelmixerrgb` | `illuminant`, `adaptation`, `x`, `y`, `clip` | Custom CIE `x`,`y` illuminant only: `illuminant` must be `7`; `adaptation` `1`=CAT16 or `4`=none |
| `primaries` | `red_purity`, `green_purity`, `blue_purity`, `achromatic_tint_hue`, `achromatic_tint_purity` | Tint hue in degrees |
| `rgblevels` | `black`, `gray`, `white` | `0..1`, applied to all channels |
| `colorequal` | `sat`, `hue`, `bright`, `hue_shift`, `smoothing_hue`, `threshold` | `sat`/`hue`/`bright` are 8-float arrays for red, orange, yellow, green, cyan, blue, lavender, magenta; aliases `sat_<color>`, `hue_<color>` (deg), `bright_<color>` set one element |
| `colorbalancergb` | `shadows_Y`, `shadows_C`, `shadows_H`, `midtones_Y`, `midtones_C`, `midtones_H`, `highlights_Y`, `highlights_C`, `highlights_H`, `global_Y`, `global_C`, `global_H`, `shadows_weight`, `highlights_weight`, `chroma_shadows`, `chroma_midtones`, `chroma_highlights`, `chroma_global`, `saturation_shadows`, `saturation_midtones`, `saturation_highlights`, `saturation_global`, `brilliance_shadows`, `brilliance_midtones`, `brilliance_highlights`, `brilliance_global`, `mask_grey_fulcrum`, `vibrance`, `contrast`, `grey_fulcrum` | H in degrees, fulcrums default `0.1845`; midtones need weights other than `1`; multi-instance |
| `colorharmonizer` | `anchor_hue`, `pull_strength`, `neutral_protection` | Hue in degrees, pull `0..1` |
| `lut3d` | `filepath`, `colorspace` | `.cube` path; `0`=sRGB, `1`=AdobeRGB, `2`=Rec2020 |
| `negadoctor` | `dmax`, `black`, `gamma`, `dmin`, `wb_high` | Film negative inversion; `dmin`/`wb_high` are 4-float arrays |
| `monochrome` | `a`, `b` | Color filter coordinates |
| `colorcontrast` | `a_steepness`, `b_steepness` | |
| `splittoning` | `shadow_hue`, `shadow_saturation`, `highlight_hue`, `highlight_saturation`, `balance` | Hues `0..1`; a hue has no effect while its saturation is `0` |
| `graduatednd` | `density`, `hardness`, `rotation`, `offset` | EV, `0..100`, degrees, `0..100` % |
| `vignette` | `scale`, `falloff_scale`, `brightness`, `cx`, `cy`, `ratio` | `%`, `%`, EV, center offset `-1..1`, width/height ratio |
| `agx` | `range_black_relative_ev`, `range_white_relative_ev`, `curve_pivot_x`, `curve_pivot_y_linear_output`, `curve_contrast_around_pivot`, `curve_toe_power`, `curve_shoulder_power`, `curve_gamma`, `curve_target_display_black_ratio`, `curve_target_display_white_ratio`, `look_lift`, `look_slope`, `look_brightness`, `look_saturation`, `red_inset`, `green_inset`, `blue_inset`, `disable_primaries_adjustments` | Defaults `-10`, `6.5`, contrast `3.0`, gamma `2.2` |
| `sigmoid` | `middle_grey_contrast`, `contrast_skewness`, `display_white_target`, `display_black_target`, `color_processing`, `hue_preservation`, `red_inset`, `green_inset`, `blue_inset` | Targets in %, `color_processing` `0`=per-channel or `1`=RGB ratio, hue preservation `0..100` % |
| `filmicrgb` | `grey_source`, `black_ev`, `white_ev`, `contrast`, `saturation`, `gray` | `grey_source` default `0.1845`; `gray` is an alias of `grey_source` |
| `spektrafilm` | `contrast`, `saturation` | |

When several tone mappers are enabled, only one renders, in the order `sigmoid`, `agx`, `filmicrgb`.

### Spatial, Frequency, Noise & Creative
| `op` | Keys | Units & notes |
|---|---|---|
| `denoiseprofile` | `strength` | `0.1..4.0` |
| `nlmeans` | `strength` | `0..100` |
| `diffuse` | `iterations`, `sharpness` | Iterations `1..32`, run in passes of two |
| `contrastntexture` | `gain_coarse`, `gain_fine` | Detail gains |
| `bilat` | `detail` | Local contrast |
| `sharpen` | `amount`, `threshold` | Unsharp mask on the fine detail band |
| `highpass` | `contrast` | |
| `lowpass` | `radius`, `contrast`, `brightness` | |
| `soften` | `amount` | `0..100` |
| `blurs` | `type`, `radius`, `angle` | `type` `1`=motion or `2`=gaussian; radius `1..12` px; `angle` (deg) applies to motion blur |
| `censorize` | `pixelate` | Block px; attach `mask` to pixelate a region |
| `grain` | `strength`, `scale`, `midtones_bias` | Strength `0..100`, ISO scale (`1600`), deterministic hash |
| `dither` | none | TPDF output dither |
| `rasterfile` | `mode`, `path`, `file` | Unlimited instances: `path` (dir), `file` (16-bit PNG or PFM matching exact `rawprepare` sensor dims) |

### Native Apple Silicon AI Ops (`v0.3.0+`)
| `op` | Keys | Units & notes |
|---|---|---|
| `ai_raw_denoise` | `strength`, `blend` | defaults `0.30` / `0.70`; pre-demosaic Anscombe-VST Bayer denoise with ISO-adaptive sigma (`0.0065·√(ISO/160)`), per-quad signal dependence, low-ISO guard and per-channel `black[]` lanes; `blend` is applied in-kernel and part of the render-cache key |
| `ai_denoise` | `strength`, `detail_recovery`, `chroma_strength` | defaults `0.65` / `0.35` / `0.85`; linear Rec.2020 opponent denoise with exact signed-sRGB encode, gated stride-2 pass, and a 3×3 B3-spline DWT return. `detail_recovery` restores luminance detail, chroma detail is a bounded `0.5×` of it, and `chroma_strength` is pure chroma NR (higher = smoother). EXIF ISO conditions this filter only for RAW-origin sources; the luma range sigma fades with the ISO noise model below EXIF ISO 400 (so base-ISO frames stay a near-identity instead of being spatially averaged). `strength: 0` (and `chroma_strength: 0`) is a bit-exact identity: the stage is skipped entirely rather than clamped up to a range-sigma floor |
| `ai_mask` | `mode`, `points`, `box`, `invert`, `feather`, `export_png` | Mode `"subject"`, `"background"`, `"point"`, `"box"` or a semantic class; points `[{"x":0.5,"y":0.5,"label":1}]`, box `[x0,y0,x1,y1]`; the standalone op only produces the exported mask |
| `ai_upscale` | `scale`, `sharpness` | Scale `2` or `4`; `sharpness` defaults to `0.0` (off) and when enabled is a bounded luminance-only unsharp (`≤ +7.5 %`). Runs Apple hardware MetalFX spatial scaler in `MTLFXSpatialScalerColorProcessingModeHDR` (scene-linear, no Reinhard); RealPLKSR weights are not executed |

Modules decoded only from darktable `.xmp` sidecars and rejected in `--edit-json`: rawprepare, highlights, demosaic, scalepixels, rgbcurve, satcurvergb, tonecurve, colorzones, colorcorrection.

## Mask Schema (`"mask"` on `exposure`, `colorbalancergb`, `colorequal`, `channelmixerrgb`, `toneequal`, `lut3d`, `censorize`)

```json
"mask": {
  "space": "upright",
  "opacity": 100,
  "invert": false,
  "combine": "exclusive",
  "blend_mode": "normal",
  "shapes": [
    {"type": "ellipse", "cx": 0.5, "cy": 0.4, "rx": 0.2, "ry": 0.15, "rotation_deg": 15, "feather": 0.08, "op": "union"},
    {"type": "gradient", "cx": 0.5, "cy": 0.3, "rotation_deg": 0, "feather": 0.15, "op": "intersect"}
  ],
  "parametric": {
    "Jz": {"min": 0.0, "low": 0.05, "high": 0.85, "max": 1.0, "boost": 0.0}
  },
  "raster": {"source": "rasterfile", "instance": 0, "invert": false},
  "ai": {
    "mode": "point",
    "points": [{"x": 0.55, "y": 0.60, "label": 1}, {"x": 0.10, "y": 0.60, "label": 0}],
    "export_png": "actor_mask.png"
  }
}
```

- `blend_mode`: `"normal"` (`24`), `"multiply"` (`9`), `"luminance"` (`19`), `"chroma"` (`20`).
- `shapes[].type`: `"circle"`, `"ellipse"`, `"gradient"`, `"path"`, `"brush"` (`points: [[x,y], ...]`); `op`: `"union"`, `"intersect"`, `"difference"`.
- `parametric` channels: `Jz`, `Cz`, `hz` (exact Safdar JzAzBz) or `gray`, `red`, `green`, `blue`. `parametric.feather` / `parametric.blur` (darktable `feathering_radius` / `blur_radius`, px, default `0`) add an edge-aware / plain GPU blur to the evaluated condition; `shapes` feather (`0–1`) is separate and applies to drawn shapes only.
- `ai.export_png` writes a canonical sensor-orientation matte at `exif.rawprepare` dimensions, peak normalized to `1.0` (no mask opacity baked in) so it can be re-fed as a `rasterfile` mask of equal strength.
