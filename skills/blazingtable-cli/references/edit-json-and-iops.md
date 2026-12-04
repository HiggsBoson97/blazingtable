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

## Supported Modern Darktable 5.7 IOPs & Parameter Units

All internal working buffers are **pure FP32 scene-linear Rec2020** (zero early `[0, 1]` clipping before tone mapping).

### Sensor, Optical & Geometry
| `op` | Key `params` (units) | Notes |
|---|---|---|
| `rawprepare` | `crop_left/top/right/bottom` (px), `black[4]`, `white` | Auto-read from RAW; override only when needed |
| `temperature` | WB multipliers | Auto-read from camera as-shot WB |
| `hotpixels` | `strength` (`0..1`), `threshold` (`0..1`) | Pre-demosaic Bayer median outlier removal |
| `rawdenoise` | `threshold` (`0..1`) | Pre-demosaic Bayer denoise |
| `highlights` | `clip` (`1.0`), `strength` | Clip/highlight roll-off |
| `demosaic` | `method` (`0`=RCD) | 21 KB SRAM pure FP32 exact RCD (`0.015 ΔE2000`) |
| `flip` | `orientation` (`-1`=EXIF auto, `0`=none, `3`=180°, `5`=90°CCW, `6`=90°CW) | Runs before upright crop/masks |
| `crop` | `cx`, `cy`, `cw`, `ch` (normalized `0..1` upright bounds) | `[left, top, right, bottom]` |
| `ashift` | `rotation` (deg), `lensshift_v`, `lensshift_h`, `shear` | 3×3 perspective homography warp |
| `lens` | `k1`, `k2`, `tca_r`, `tca_b`, `vignette_corr` | Native Brown-Conrady geometry (zero `lensfun`) |
| `scalepixels` | `pixel_aspect_ratio` | Anamorphic / non-square pixel ratio |
| `cacorrect` / `cacorrectrgb` | `radius` (px), `strength` (`0..1`) | Green-guided R/B chromatic aberration suppression |
| `hazeremoval` | `strength` (`0..1`), `distance` (`0.12..1`) | Dark-channel atmospheric dehaze |
| `borders` | `size` (`0.005..0.4` normalized), `r`, `g`, `b` (`0..1`) | Adds frame around output |
| `enlargecanvas` | `percent_left/right/top/bottom` (`0..100`) | Canvas expansion |

### Exposure, Color & Tone (Fused into 1 FP32 Dispatch when contiguous)
| `op` | Multi-Instance | Key `params` (units) |
|---|---|---|
| `exposure` | Yes (`0,1,2,...`) | `exposure` (EV), `black` (EV), `compensate_exposure_bias`, `compensate_hilite_pres` |
| `toneequal` | Single | `ev` (9-float array for `-8..0 EV`), `smoothing`, `feathering`, `exposure_boost` |
| `channelmixerrgb` | Single | `illuminant` (`5`=D, `7`=custom xy), `adaptation` (`1`=CAT16, `4`=none), `x`, `y`, `gamut`, `clip` |
| `primaries` | Single | `red_purity`, `green_purity`, `blue_purity`, `achromatic_tint_hue` (deg), `achromatic_tint_purity` |
| `rgblevels` | Single | `black`, `gray`, `white` (`0..1`) |
| `rgbcurve` / `satcurvergb` / `tonecurve` / `colorzones` | Single | Decoded from darktable `.xmp` |
| `colorequal` | Single | `sat_<color>` (`0..2`), `hue_<color>` (`-180..180` deg), `bright_<color>` (`0..2`) for `red/orange/yellow/green/cyan/blue/lavender/magenta`, `hue_shift` (deg), `smoothing_hue`, `threshold` |
| `colorbalancergb` | Yes (`0,1,2,...`) | `shadows_Y/C/H`, `midtones_Y/C/H`, `highlights_Y/C/H`, `global_Y/C/H` (H in deg), `chroma_*`, `saturation_*`, `brilliance_*`, `vibrance`, `contrast`, `grey_fulcrum` (`0.1845`) |
| `colorharmonizer` | Single | `anchor_hue` (deg), `pull_strength` (`0..1`), `neutral_protection` |
| `lut3d` | Single | `filepath` (`.cube` 3D LUT path), `colorspace` (`0`=sRGB, `1`=AdobeRGB, `2`=Rec2020) |
| `negadoctor` | Single | `dmax`, `black`, `gamma` (film negative inversion) |
| `monochrome` | Single | `a`, `b` (color filter coords) |
| `colorcontrast` | Single | `a_steepness`, `b_steepness` |
| `colorcorrection` | Single | `hia`, `hib`, `loa`, `lob`, `saturation` |
| `splittoning` | Single | `shadow_hue` (`0..1`), `shadow_saturation`, `highlight_hue`, `highlight_saturation`, `balance` |
| `graduatednd` | Single | `density` (EV), `hardness` (`0..100`), `rotation` (deg), `offset` (`0..100` %) |
| `vignette` | Single | `scale` (`%`), `falloff_scale` (`%`), `brightness` (EV), `ratio` |
| `agx` | Single | `range_black_relative_ev` (`-10`), `range_white_relative_ev` (`6.5`), `curve_contrast_around_pivot` (`3.0`), `curve_toe_power`, `curve_shoulder_power`, `curve_gamma` (`2.2`), `look_lift/slope/brightness/saturation` |
| `sigmoid` | Single | `middle_grey_contrast` (`1.5`), `contrast_skewness`, `display_white_target` (`100` %), `display_black_target` (`0.0152` %), `color_processing` (`0`=per-ch, `1`=rgb-ratio), `hue_preservation` (`0..100` %) |
| `filmicrgb` | Single | `grey_source` (`0.1845`, alias `gray`), `black_ev`, `white_ev`, `contrast`, `saturation`. Other keys, including unimplemented `latitude`, fail with `UNKNOWN_PARAM` (exit 3). |
| `spektrafilm` | Single | `contrast`, `saturation` |

### Spatial, Frequency, Noise & Creative
| `op` | Key `params` |
|---|---|
| `denoiseprofile` | `strength` (`0.1..4.0`) |
| `nlmeans` | `strength` (`0..100`) |
| `diffuse` | `iterations` (`1..32`), `radius` (`1..16`), `sharpness` |
| `contrastntexture` | `gain_coarse`, `gain_medium`, `gain_fine` |
| `bilat` | `detail` |
| `sharpen` | `radius`, `amount`, `threshold` |
| `highpass` / `lowpass` / `soften` | `contrast`, `radius`, `amount` |
| `blurs` | `type` (`0`=lens, `1`=motion, `2`=gaussian), `radius`, `angle` (deg) |
| `censorize` | `pixelate` (block px); attach `mask` to blur/pixelate a region |
| `grain` | `strength` (`0..100`), `scale` (ISO `1600`), `midtones_bias` (deterministic hash) |
| `dither` | TPDF output dither |
| `rasterfile` | Unlimited instances (`0,1,2,...`): `path` (dir), `file` (16-bit PNG or PFM matching exact `rawprepare` sensor dims) |

### Native Apple Silicon AI Ops (`v0.3.0+`)
| `op` | Key `params` |
|---|---|
| `ai_raw_denoise` | `strength` (`0.05..1.0`), `blend` (`0..1`) — pre-demosaic 4-plane Bayer VST |
| `ai_denoise` | `strength` (`0.05..1.0`), `detail_recovery` (`0..1` wavelet DWT), `chroma_strength` (`0..1`) |
| `ai_mask` | `mode` (`"subject"\|"point"\|"box"`), `points` (`[{"x":0.5,"y":0.5,"label":1\|0}]`), `box` (`[x0,y0,x1,y1]`), `invert`, `export_png` |
| `ai_upscale` | `scale` (`2` or `4`), `sharpness` (`0..1`) — Apple Hardware MetalFX |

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
- `parametric` channels: `Jz`, `Cz`, `hz` (exact Safdar JzAzBz) or `gray`, `red`, `green`, `blue`.
