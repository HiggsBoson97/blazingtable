# Ops and the `.btgrade` contract

Generated from `blazingtable schema ops` — the live engine catalog. This table is a
machine-checked contract: `bench/edit_contract.py` fails when a documented op or
parameter drifts from the engine, and when an engine op is undocumented.

## Operations

| op | params | mask | multi-instance |
|---|---|---|---|
| `toneequal` | `ev`, `smoothing`, `exposure_boost`, `feathering`, `contrast_boost` | yes | yes |
| `denoiseprofile` | `strength` | no | no |
| `diffuse` | `iterations`, `sharpness` | yes | no |
| `hazeremoval` | `strength`, `distance` | no | no |
| `lens` | `k1`, `k2`, `tca_r`, `tca_b`, `vignette_corr`, `lens_sharpness`, `auto_lens` | no | no |
| `channelmixerrgb` | `illuminant`, `adaptation`, `x`, `y`, `clip` | yes | yes |
| `hotpixels` | `strength`, `threshold` | no | no |
| `rawdenoise` |  | no | no |
| `cacorrectrgb` | `radius`, `strength` | no | no |
| `ashift` | `rotation`, `lensshift_v`, `lensshift_h`, `shear` | no | no |
| `primaries` | `achromatic_tint_hue`, `achromatic_tint_purity`, `red_purity`, `green_purity`, `blue_purity` | yes | no |
| `colorharmonizer` | `anchor_hue`, `pull_strength`, `neutral_protection` | yes | no |
| `contrastntexture` | `gain_coarse`, `gain_fine` | yes | no |
| `lut3d` | `filepath`, `colorspace` | yes | yes |
| `negadoctor` | `dmax`, `black`, `gamma`, `dmin`, `wb_high` | no | no |
| `spektrafilm` | `contrast`, `saturation` | no | no |
| `monochrome` | `a`, `b` | yes | no |
| `colorcontrast` | `a_steepness`, `b_steepness` | yes | no |
| `splittoning` | `shadow_hue`, `shadow_saturation`, `highlight_hue`, `highlight_saturation`, `balance` | yes | no |
| `graduatednd` | `density`, `hardness`, `rotation`, `offset` | yes | no |
| `vignette` | `scale`, `falloff_scale`, `brightness`, `cx`, `cy`, `ratio` | yes | no |
| `blurs` | `type`, `radius`, `angle` | yes | no |
| `grain` | `strength`, `scale`, `midtones_bias` | yes | no |
| `bilat` | `mode`, `sigma_r`, `sigma_s`, `detail`, `midtone` | yes | no |
| `nlmeans` | `strength` | yes | no |
| `sharpen` | `amount`, `threshold` | yes | no |
| `highpass` | `contrast` | yes | no |
| `lowpass` | `radius`, `contrast`, `brightness` | yes | no |
| `soften` | `amount` | yes | no |
| `censorize` | `pixelate` | yes | no |
| `borders` | `size`, `r`, `g`, `b` | no | no |
| `enlargecanvas` | `percent_left`, `percent_right`, `percent_top`, `percent_bottom` | no | no |
| `dither` |  | no | no |
| `retouch` | `patchmatch_iters`, `spots` | yes | no |
| `sigmoid` | `middle_grey_contrast`, `contrast_skewness`, `display_white_target`, `display_black_target`, `color_processing`, `hue_preservation`, `red_inset`, `green_inset`, `blue_inset` | no | no |
| `agx` | `look_lift`, `look_slope`, `look_brightness`, `look_saturation`, `look_original_hue_mix_ratio`, `look_chroma_gain_limit`, `range_black_relative_ev`, `range_white_relative_ev`, `dynamic_range_scaling`, `curve_pivot_x`, `curve_pivot_y_linear_output`, `curve_contrast_around_pivot`, `curve_linear_ratio_below_pivot`, `curve_linear_ratio_above_pivot`, `curve_toe_power`, `curve_shoulder_power`, `curve_gamma`, `auto_gamma`, `curve_target_display_black_ratio`, `curve_target_display_white_ratio`, `base_primaries`, `disable_primaries_adjustments`, `red_inset`, `red_rotation`, `green_inset`, `green_rotation`, `blue_inset`, `blue_rotation`, `master_outset_ratio`, `master_unrotation_ratio`, `red_outset`, `red_unrotation`, `green_outset`, `green_unrotation`, `blue_outset`, `blue_unrotation`, `completely_reverse_primaries`, `target_white_from_output`, `hdr_purity` | no | no |
| `filmicrgb` | `grey_source`, `gray`, `black_ev`, `white_ev`, `contrast`, `saturation` | no | no |
| `ai_raw_denoise` | `strength`, `blend` | no | no |
| `ai_denoise` | `strength`, `detail_recovery`, `chroma_strength` | no | no |
| `ai_upscale` | `scale`, `sharpness` | no | no |
| `ai_mask` | `mode`, `prompt`, `feather`, `invert`, `export_png`, `points`, `box` | no | no |
| `colorbalancergb` | `shadows_Y`, `shadows_C`, `shadows_H`, `midtones_Y`, `midtones_C`, `midtones_H`, `highlights_Y`, `highlights_C`, `highlights_H`, `global_Y`, `global_C`, `global_H`, `shadows_weight`, `highlights_weight`, `chroma_shadows`, `chroma_midtones`, `chroma_highlights`, `chroma_global`, `saturation_shadows`, `saturation_midtones`, `saturation_highlights`, `saturation_global`, `brilliance_shadows`, `brilliance_midtones`, `brilliance_highlights`, `brilliance_global`, `mask_grey_fulcrum`, `vibrance`, `contrast`, `grey_fulcrum`, `hue_angle`, `saturation_formula` | yes | yes |
| `colorequal` | `hue_shift`, `smoothing_hue`, `threshold`, `sat`, `hue`, `bright`, `sat_red`, `hue_red`, `bright_red`, `sat_orange`, `hue_orange`, `bright_orange`, `sat_yellow`, `hue_yellow`, `bright_yellow`, `sat_green`, `hue_green`, `bright_green`, `sat_cyan`, `hue_cyan`, `bright_cyan`, `sat_blue`, `hue_blue`, `bright_blue`, `sat_lavender`, `hue_lavender`, `bright_lavender`, `sat_magenta`, `hue_magenta`, `bright_magenta` | yes | yes |
| `crop` | `cx`, `cy`, `cw`, `ch` | no | no |
| `exposure` | `exposure`, `ev`, `black` | yes | yes |
| `flip` | `orientation` | no | no |
| `rasterfile` | `mode`, `path`, `file`, `space` | no | yes |
| `rgblevels` | `black`, `gray`, `white` | no | no |
| `temperature` | `red`, `green`, `blue` | no | no |
| `curves` | `luma`, `red`, `green`, `blue`, `hue_vs_hue`, `hue_vs_sat`, `hue_vs_luma` | yes | yes |
| `colorslice` | `hue_shift`, `sat_shift`, `luma_shift`, `density`, `hue_center`, `hue_range`, `chroma_min`, `luma_min`, `luma_max`, `falloff` | yes | yes |
| `skinuniformity` | `hue_uniformity`, `chroma_uniformity`, `luma_uniformity`, `smoothness`, `anchor_hue`, `anchor_chroma`, `anchor_luma`, `hue_range` | yes | yes |
| `halation` | `halation_strength`, `bloom_strength`, `threshold`, `halation_radius`, `halation_hue`, `bloom_radius` | yes | no |

### `retouch` — non-destructive spot heal, clone and object remove

`retouch` is the one non-destructive spot editor. It runs in scene-linear FP32 on
Metal inside the spatial stage, after geometry/flip/crop/lens and **before** the
spatial cache, so a 120 Hz color scrub never re-runs it (measured `0.01 ms`
difference at 2560 px on a 24 MP Sony A7 II RAW).

* `spots[]` — each entry is `{"kind", "x", "y", "src_x", "src_y", "radius",
  "feather", "opacity", "space"}`. `kind` is one of `heal`, `clone`, `remove`; `space` is
  `upright` or `sensor`; all of `x`, `y`, `src_x`, `src_y` are finite `[0, 1]`
  normalized coordinates; `radius` is in `(0, 0.5]` (fraction of the frame short side);
  `feather` and `opacity` are `[0, 1]`. Anything else is a typed
  `INVALID_PARAM_VALUE` rejection, never a silent clamp.
* `clone` — cosine-feathered offset stamp from `(src_x, src_y)` to `(x, y)`
  with an opacity mix in linear FP32.
* `heal` — gradient-domain Poisson blend: the correction field
  `c = dst - src_sample` is pinned on the patch ring, seeded with a transfinite
  (Coons) interpolation of that ring and relaxed with damped Jacobi passes so it
  converges to the harmonic member. The composite `src_sample + c` keeps the
  low-frequency gradient of the untouched frame while the interior receives the
  sampled texture — no seam ring, no NaN/Inf.
* `remove` and `patchmatch_iters` (`1..16`, default `4`) — deterministic
  on-device Metal FP32 PatchMatch: a per-iteration search over the previous best
  offset, a propagated neighbour offset and two hash-seeded random candidates
  (seed derived from the spot geometry), followed by a confidence-weighted
  discard vote and a cosine-feathered composite. Because the seed and every
  reduction are deterministic, a `.btgrade` replay is 0-LSB identical.
* `space: "sensor"` — the spot is authored on the sensor plane and transformed
  through the active EXIF flip (1/3/6/8) and the crop rect on the host before the
  GPU upload, so the same spot lands on the same physical sensor site in every
  orientation and cropped view.

### `blazingtable dust-detect` — cross-photo sensor dust radar

`blazingtable dust-detect <dir|file...> [--min-frames N] [--sensitivity F]
[--write-grades <dir>] [--json]` (and the `dust.detect` Studio RPC) reads every
frame strictly read-only, builds a sensor-plane luminance grid from the green
sublattice, computes the normalized local attenuation residual
`(I - local_bg) / max(local_bg, eps)` while masking saturated highlights, deep
shadows and busy high-gradient edges, takes the robust **median** residual across
`>= min_frames` compatible frames, thresholds connected dark blobs (rejecting
elongated edges and the frame border band), and emits sensor-space `heal` spots
with `(x, y, radius, confidence)` plus a clean nearby `(src_x, src_y)`.
`--write-grades <out-dir>` writes/merges non-destructive `.btgrade` sidecars and
never touches the source RAW folder.

### Carried vs rendered parameters

`schema ops` publishes two kinds of parameter. A **rendered** knob (no `effect`
key, i.e. `pixels`) changes pixels when its value changes —
`bench/edit_contract.py` proves that op by op by diffing renders. A **carried**
field is published with `"effect": "carried"`: the validator accepts it, a
`.btgrade` stores it and `render --dump-grade-json` re-emits it verbatim
field-for-field, but no Metal uniform consumes it yet, so it never promises a
pixel change. The carried set is `toneequal.feathering`,
`toneequal.contrast_boost` and the `agx` extras that no uniform consumes:
`dynamic_range_scaling`, `curve_linear_ratio_below_pivot`,
`curve_linear_ratio_above_pivot`, `auto_gamma`, `master_unrotation_ratio`,
`completely_reverse_primaries`, `target_white_from_output`, `hdr_purity`.
`bench/edit_contract.py` asserts each of them survives the round trip exactly.

### `agx` primaries, hue and chroma

Every `agx` knob that reaches pixels is in the rendered set, including the whole
primary block: `base_primaries` (`0`/`1` = Rec2020, `2` = sRGB/Rec709),
`red_inset`/`green_inset`/`blue_inset`, `red_rotation`/`green_rotation`/
`blue_rotation`, `red_outset`/`green_outset`/`blue_outset`,
`red_unrotation`/`green_unrotation`/`blue_unrotation` and
`master_outset_ratio`. The inset/outset matrices are built on the CPU
(`build_agx_matrices`) and shipped as two 3x3 uniforms.

The shipped defaults reproduce Troy Sobotka's AgX Base Inset
(`red 0.7054 / green 0.4212 / blue 0.2346`, rotations
`-2.256° / +1.110° / +3.186°`) with midtone-preserving display curve defaults
(`curve_contrast_around_pivot = 2.65`, `curve_toe_power = 1.15`,
`curve_pivot_y_linear_output = 0.18`):
a positive `*_inset` widens that primary away from the white point, which is
what makes the base -> inset change of primaries a channel-mixing
(chroma-compressing) matrix before the sigmoid. Row sums are exactly the white
point for any inset/rotation, so a neutral input stays exactly neutral. The
outset is the exact inverse unless `master_outset_ratio` < 1, which blends the
un-inset back toward identity.

Two perceptual guards then run in Oklab against the **pre-inset** scene signal,
so `agx` never invents a hue it did not receive, never lets the sigmoid amplify
midtone chroma into a red surge, and never desaturates shadows/midtones below
their luminance-scaled input:

* `look_original_hue_mix_ratio` (default `0.70`) blends the post-curve hue back
  toward the pre-inset scene hue, keeping post-curve `L` and `C`. `0` = AgX
  default behaviour, `1` = full hue restoration. Near-neutral pixels are gated
  out so grey stays grey.
* `look_chroma_gain_limit` (default `0.25`) is an exponential-knee ceiling on
  post-curve chroma relative to the pre-inset scene chroma: `0` pins chroma at
  the pre-inset value, `1` allows +100%, values >= 4 effectively disable the
  guard. A highlight-gated shadow/midtone floor (attenuating to `0` across
  Oklab `L = 0.68..0.86` and scaled by `min(look_saturation, 1.0)`) prevents
  midtone skin chroma collapse while keeping authentic AgX highlight rolloff
  and full `look_saturation` desaturation control.

### DNG 1.4 color profiles & neutral viewing-flare compensation

RAW DNG inputs execute the full DNG 1.4 color pipeline on the Metal GPU (bit-exact
across fused, `--no-fusion`, and general multi-instance paths): dual-illuminant
`ColorMatrix1/2` / `ForwardMatrix1/2` / `CameraCalibration1/2`, `BaselineExposure`
+ `BaselineExposureOffset`, illuminant-interpolated 3D ProPhoto HSV
`ProfileHueSatMapData1/2` (`ProfileHueSatMapEncoding` linear/sRGB), 3D ProPhoto
HSV `ProfileLookTableData` (`ProfileLookTableEncoding` linear/sRGB), and
monotonic cubic Hermite `ProfileToneCurve`. When a RAW carries no embedded
`ProfileToneCurve` and `DefaultBlackRender != 1` (`Auto` default per DNG 1.4
spec), `colorin` applies a smooth non-crushing optical viewing-flare compensation
toe `f(p) = s * p * (p + a) / (p + k)` in linear Rec2020 (`a = 0.004`, `k = 0.016`,
anchored at 18% middle grey `f(0.18) = 0.18` with positive shadow slope `f'(0) ≈ 0.27`)
and blended smoothly back to exact identity `f(x) = x` above `0.55` (never applied to
RGB inputs or when `DefaultBlackRender = 1`).

`bilat.mode` selects the response: `1` (default) is a fulcrum-weighted bilateral
detail return that protects shadows, `2` is a plain bilateral detail boost with
the same range-gated base and no fulcrum gate.

### Programmable Pro Color Engine (`curves`, `colorslice`, `skinuniformity`, `halation`)

All four run in scene-referred linear Rec.2020 Metal FP32 **before** the view
transform (`agx`/`sigmoid`/`filmicrgb`), each honoring its own `mask`, and every
one is a strict no-op at its default values (bit-identical to the op disabled).

* `curves` — four 9-knot **Fritsch-Carlson monotone cubic** tone curves (`luma`,
  `red`, `green`, `blue`; default = the identity ramp `0, 0.125, ... 1.0`) and
  three 8-knot **C2 periodic cubic** hue curves over Oklab hue (`hue_vs_hue` deg,
  `hue_vs_sat` chroma multiplier, `hue_vs_luma` EV, knots at 45 deg spacing,
  seamless 0/360 deg wrap). The host bakes all seven curves into a 7 x 256 FP32
  LUT (7 KB) uploaded once into a shared unified-memory Metal buffer. The luma
  curve is ratio-preserving (contrast never shifts hue/chroma) and every curve
  extends above scene white along its endpoint tangent, so HDR highlights keep a
  smooth shoulder instead of clipping.
* `colorslice` — Point Color / Color Slice in Oklab/OKLCH: a smooth 3D weight
  from hue angular distance (`hue_center` +/- `hue_range`, `falloff` edge width),
  a `chroma_min` floor and a `luma_min`..`luma_max` window selects the target
  slice, then `hue_shift`/`sat_shift`/`luma_shift` act on it and `density`
  applies **Subtractive Dye Density**: positive density deepens perceptual
  lightness proportionally to chroma (`L' = L * exp(-1.6 * density * C_norm)`)
  while gently enriching dye purity, so film-like rich color never clips into neon.
* `skinuniformity` — Capture One-class 3D skin tone uniformity around an Oklab
  anchor (`anchor_hue` 42 deg, `anchor_chroma` 0.085, `anchor_luma` 0.62) with a
  `hue_range`/`smoothness` window: `hue_uniformity`, `chroma_uniformity` and
  `luma_uniformity` pull the manifold toward the anchor. The lightness pull is a
  power-law contraction that preserves multiplicative micro-contrast (no plastic
  flattening), and non-skin hues (blue sky, green foliage) are outside the window
  and stay untouched.
* `halation` — physical red-orange highlight scatter + neutral optical bloom from
  quarter-resolution separable Gaussian pyramids in linear light: `threshold`
  (linear scene highlight threshold) extracts luminance excess, `halation_strength`
  /`halation_radius`/`halation_hue` (deep crimson -30 deg .. amber +45 deg, always
  `R > G > B`) tint the additive scatter and `bloom_strength`/`bloom_radius` add a
  neutral `R = G = B` glow. Radii are authored at a 2400 px long edge and scale
  with the working resolution; dark regions stay untouched (zero add).

### ICC soft-proofing and live GPU pro scopes (display-only)

Both run strictly in display space — in the Studio drawable and on the CLI verification
export — and never change a `.btgrade` commit hash, a `pixels_sha256` or an exported
master pixel (`ViewOptions` is display-only).

* **ICC soft-proofing** — `blazingtable render ... --soft-proof
  <srgb|display-p3|adobe-rgb|rec2020|/path.icc> [--gamut-warning]` builds a cached
  33x33x33 RGBA32Float 3D LUT through Apple ColorSync / vImage
  (`src/silicon/icc_softproof.mm`, no external library): `.rgb` is the target-profile
  encoded colour, `.a` the round-trip gamut clip distance. The Metal kernels
  `softproof_colorout_{blit,pack16,pack8}_f4` apply it in FP32, optionally painting the
  hatched out-of-gamut warning overlay, and count out-of-gamut pixels across the **whole**
  frame (row 0 included). `--log-json` reports
  `"soft_proof": {"enabled", "profile", "out_of_gamut_pixels", "out_of_gamut_pct"}`;
  a missing or malformed `.icc` fails loudly with a `SOFT_PROOF*` diagnostic.
* **Live GPU pro scopes** — `clear_pro_scopes_f4` / `compute_pro_scopes_f4` /
  `render_pro_scopes_tex_f4` (`src/metal/scopes_fp32.metal`) accumulate per-pixel atomics
  and render three GPU textures on the kernel's own `MTLDevice`:
  a 256x256 **Vectorscope** (Rec.709 CbCr scatter, 75% target boxes, 123 deg I-line skin
  axis), a 256x128 **Luma Waveform** and a 384x128 **RGB Parade** (IRE graticules). The
  1024-bin histogram is unchanged. Zero CPU readback: the app borrows the textures through
  `bt_studio_get_scope_texture` / `bt_get_scope_texture` (0 vectorscope, 1 waveform,
  2 parade) and reads the atomic metrics through `bt_studio_get_scope_metrics` /
  `bt_get_scope_metrics` (skin-line %, mean hue/chroma, out-of-gamut pixels/%, luma
  min/p50/max). The `scopes.inspect` Studio RPC returns the same metrics as JSON.

## The `.btgrade` document

```json
{
  "format": "blazingtable-grade",
  "version": 1,
  "source": {"sha256": "...", "path_hint": "...", "backend": "libraw|ciraw|imageio-rgb",
             "kind": "raw|rgb", "width": 0, "height": 0,
             "camera_make": "...", "camera_model": "...", "cam_to_rec2020": []},
  "graph_hash": "...",
  "parent": null,
  "ledger_head": "...",
  "exif_orientation": 1,
  "ops": [{"op": "exposure", "instance": 0, "enabled": true, "params": {...}, "mask": {...}}],
  "output": {"format": "png", "bit_depth": 16, "quality": 95},
  "view": {...},
  "metadata": {...}
}
```

`ops[]` is byte-identical to the declarative `--edit-json` contract, so a sidecar
can be fed straight back to `render --edit-json`, `render --validate`,
`render --dump-grade-json` and `grade.*` RPC methods without translation.

### The portable `.xmp` subset (`--sidecar btgrade|xmp|both`)

`.btgrade` stays the ONE authoritative grade sidecar. `--sidecar` (default
`btgrade`, `render` / `batch` / `cull` / `match`; anything else exits `2`) adds an
optional portable packet emitted by `core/xmp_sidecar.*`:

| Field | Range / values |
|---|---|
| `xmp:Rating` | `0..5`; a rejected frame writes Adobe's `-1` |
| `xmp:Label` | `Red\|Yellow\|Green\|Blue\|Purple` |
| `bt:PickFlag` | `pick\|reject\|unflagged` (Blazingtable namespace only) |
| `dc:subject` | `<rdf:Bag>` keywords, order preserved |
| `crs:Exposure2012` | `-16..16` EV |
| `crs:WhiteBalance` | `As Shot\|Auto\|Custom` |
| `crs:Temperature`, `crs:Tint` | `1500..50000` K, `-150..150` |
| `crs:HasCrop` + `CropTop/Left/Bottom/Right` | `0..1`, `right > left`, `bottom > top` |
| `crs:CropAngle` | `-45..45` deg |

Rules the engine enforces:

* the `.xmp` packet never encodes `ops[]` and never replaces `.btgrade`;
* with `--write-grade <path>` / `--out-grade <path>` the companion path is
  `<path>.xmp`, or `<stem>.xmp` when `<path>` ends in `.btgrade`; `--sidecar xmp`
  writes only the `.xmp` (no `.btgrade` at all), `both` writes the pair;
* `batch` auto-loads `<input>.btgrade` first and only falls back to
  `<input>.xmp` in `xmp`/`both` mode, applying nothing that the packet does not
  carry (`crs:Temperature`/`crs:Tint` need the camera as-shot multipliers, so they
  round-trip but are not invented);
* unknown elements and other editors' namespaces are ignored on read, never
  preserved, and no third-party catalog or config is opened;
* parse rejects XXE (`<!DOCTYPE` / `<!ENTITY`), unbalanced XML, unknown entities,
  non-finite numbers and out-of-range values with `XMP_*` codes; writes are atomic
  and never truncate an existing packet on a failure path.

### Mask object

`schema masks` publishes the mask contract:
- `space`: `"upright"` (default, authored in upright viewer coordinates, preserved in `--dump-grade-json`,
  rotated internally to sensor coordinates across EXIF 1/3/6/8) or `"sensor"`.
- `shapes[]`: `ellipse`, `circle`, `gradient`, `brush` (open polyline; `width` sets full stroke width with `rx = width / 2`, or set half-width `rx`/`radius`, default half-width `0.01`; 3-tuple `[x,y,r]` points are rejected with `INVALID_MASK_BRUSH_POINT`), `path` (closed filled polygon with smooth edge feathering). Invalid shape types such as `"box"`/`"rect"` fail with `INVALID_MASK_SHAPE_TYPE` (use a 4-point `path`: `[[x0,y0],[x1,y0],[x1,y1],[x0,y1]]`). Allowed `shapes[].op`: `union|intersect|intersection|diff|difference` (else `INVALID_MASK_SHAPE_OP`).
- `parametric`: `Jz`/`Cz`/`hz`/`gray`/`red`/`green`/`blue`. **`hz` bounds (`min`/`low`/`high`/`max`)
  MUST be normalized in `[0.0, 1.0]` (`degrees / 360.0`)**; degree values fail validation with
  `INVALID_PARAMETRIC_HZ_RANGE`.
- `raster`: strictly `{source, instance, id, invert}` (unknown keys such as `path`/`space` fail with
  `INVALID_RASTER_MASK_REF`). Must reference an enabled `op: "rasterfile"` producer with matching `instance`
  in the same grade (orphan or disabled producer references fail with exit `3` `INVALID_RASTER_MASK_REF` in
  both CLI and `agent` RPC). The `rasterfile` producer op accepts a single full file `path` (or split `path`+`file`)
  and `space: "sensor"|"upright"` (rotates upright rasters internally across EXIF 1/3/6/8; empty path fails
  with `RASTER_PATH_EMPTY`).
- `ai` (CoreML SAM 3.1 + BiRefNet v2 — 12 modes, zero Vision fallback):
  `subject|background|sky|skin|hair|eyes|teeth|clothes|point|box|text|exemplar`. `mode: "text"` requires
  non-empty `prompt` (else `MISSING_AI_PROMPT`); `mode: "exemplar"` requires normalized `box: [x0,y0,x1,y1]`
  (else `MISSING_EXEMPLAR_BOX`). When `ai` and `shapes`/`parametric`/`raster` are both present on an op,
  they compose cleanly via `combine` (`exclusive`=intersection, `inclusive`=union; invalid values fail with `INVALID_MASK_COMBINE`).
  Mixed-light architectural surfaces: prefer an open-vocabulary `text:` mask over whole-scene
  `ai.background` (e.g. `text:floodlit brick wall` isolates the floodlit wall with zero door/step bleed,
  while `ai.background` also grabs the dark wooden door and blue-lit stone steps beside it).
- `blend_mode`: `normal|multiply|luminance|lightness|chroma` (else `INVALID_MASK_BLEND_MODE`). All mask numerics must be finite float32 values (else `INVALID_MASK_NUMERIC`).

### Boundary & runtime error codes

| code | meaning |
|---|---|
| `GRADE_COERCED` | a value was clamped/normalised into the engine's legal range |
| `GRADE_DROPPED` | an unknown op was dropped (lossy import) |
| `GRADE_UNSUPPORTED_OP` | a known op with no engine pipe equivalent |
| `GRADE_UNSUPPORTED_CONSTRUCT` | graph has constructs `.btgrade` cannot express (strict export refuses; `allow_lossy` drops) |
| `INVALID_MASK_SHAPE_TYPE` | unsupported `mask.shapes[].type` (e.g. `"box"`/`"rect"`) — suggests 4-point `path` (exit `3`) |
| `INVALID_MASK_SHAPE_OP` | unsupported `mask.shapes[].op` (allowed: `union`, `intersect`, `intersection`, `diff`, `difference`) (exit `3`) |
| `INVALID_MASK_COMBINE` | unsupported `mask.combine` (allowed: `exclusive`, `inclusive`) (exit `3`) |
| `INVALID_MASK_BLEND_MODE` | unsupported `mask.blend_mode` (allowed: `normal`, `multiply`, `luminance`, `lightness`, `chroma`) (exit `3`) |
| `INVALID_MASK_NUMERIC` | non-finite (`NaN`/`Inf`), out-of-float32-range, or non-numeric mask coordinate/radius/width/feather/opacity (exit `3`) |
| `INVALID_MASK_BRUSH_POINT` | 3-tuple `[x,y,r]` point on `brush` shape — set `width`/`rx`/`radius` at shape level instead (exit `3`) |
| `INVALID_PARAMETRIC_HZ_RANGE` | `parametric.hz` bound outside `[0.0, 1.0]` (`deg/360`) |
| `MISSING_AI_PROMPT` | `ai.mode == "text"` (or CLI `--ai-mask text:`) missing non-empty `prompt` |
| `MISSING_EXEMPLAR_BOX` | `ai.mode == "exemplar"` missing normalized `box` `[x0,y0,x1,y1]` |
| `UNKNOWN_AI_MODE` | unsupported AI mask mode in CLI `--ai-mask`, `mask.ai.mode`, or `op: "ai_mask"` (exit `3`) |
| `INVALID_AI_MASK_ARG` | malformed CLI `--ai-mask` coordinates, out-of-range/non-finite values, inverted box, or bare mode (exit `3`) |
| `INVALID_RASTER_MASK_REF` | unknown key in `mask.raster` (e.g. misplaced `path`/`space`) or missing/disabled `rasterfile` producer op (exit `3`) |
| `RASTER_PATH_EMPTY` | `rasterfile` has neither `path` nor `file` |
| `GPU_PROCESS_FAILED` | `.cube` LUT rejected: non-finite (`NaN`/`Inf`/overflow) colour entry, malformed or non-finite `DOMAIN_MIN`/`DOMAIN_MAX`, wrong `LUT_3D_SIZE`, or truncated entries (exit `1`, zero outputs) |
| `UPSCALE_HIGH_ISO_NO_DENOISE` | runtime warning (`stderr` + JSON `warnings[]`) when `--ai-upscale 4` runs on `ISO >= 1600` RAW without active denoise |
| `OPTICS_PROFILE_UNAVAILABLE` | runtime warning (`stderr` + JSON `warnings[]`) when `--auto-lens` runs on a RAW without embedded DNG/Sony SubIFD optics |
| `MODEL_NOT_INSTALLED` | required CoreML weight missing (CLI exit `4`, RPC code `42205`; run `blazingtable models install`) |
| `UNKNOWN_STYLE` | `blazingtable match --style <slug>` named a slug outside the 8 curated styles (exit `2`, lists the valid slugs) |

### P21 decisional cull report (`blazingtable cull`)

`cull` is read-only on sources and grades. Every item keeps the legacy telemetry keys
(`path`, `ok`, `backend`, `error`, `burst_id`, `cull_score`, `pick_flag`, `raw_sharpness`,
`focus_sharpness`, `face_count`, `eyes_open`, `eyes_detected_count`, `eyes_closed_count`,
`eye_closed_confidence`, `min_eye_aspect_ratio`, `mean_luma`, `clip_hi_pct`, `clip_lo_pct`,
`dynamic_range_stops`, `suggested_ev`, `suggested_wb_r`, `suggested_wb_b`, `reject_reasons`,
`suspect_reasons`, `cpu_ms`, `wall_ms`, `ms`) and adds:

| Key | Meaning |
|---|---|
| `dhash_64` | 64-bit 9x8 grayscale difference hash, decimal string so no client rounds it |
| `timestamp_sec` | EXIF capture epoch seconds (`0` = unknown) |
| `iso` | EXIF ISO speed (`0` = not present) |
| `horizon_angle_deg` | Vision horizon tilt, bounded `[-45, 45]` |
| `subject_box` | `[x, y, w, h]` normalized top-left box, only when Vision found a face or salient object |
| `composite_score` | the policy composite `0..100` (legacy `cull_score` stays) |
| `burst_policy_id` | the policy burst id (`burst-001`); legacy `burst_id` keeps the `burst_NNN` form |
| `is_burst_winner` | one winner per burst group |
| `decision_mode` | `telemetry_only` or `hybrid_decisional` (only when the model actually answered) |
| `flag`, `star_rating`, `color_label` | `pick\|review\|reject`, `0..5`, `""\|Green\|Yellow\|Red\|Blue` |
| `unresolved_review` | a noul answer inside the measured `[0.35, 0.65]` band or a near-uniform burst tie |
| `reasons`, `review_notes` | machine reason codes and the human tie-break notes |
| `keeper_score_1to10`, `blur_noul`, `under_noul`, `hiclip_noul`, `denoise_noul` | only when `--decisional` produced a verdict |
| `crop_candidates`, `auto_triggers`, `style_suggest` | only with `--crop-suggest` / `--auto-triggers` / `--style-suggest` |

Top level: `ok`, `policy` (`p21-decisional-cull`), `strictness`, `decision_mode`, `count`,
`total_ms`, `ms_per_image`, `cpu_ms_total`, `cull_to_target {pct, target, selected}`, the legacy
`summary` (counted from `pick_flag`) and `policy_summary` (counted from `flag` plus `unresolved`).

`--decisional` / `--require-model` drives `hs-decide-1-flash` (MLX Q8, one forward pass, 0
generated tokens) through the resident `tools/decide_worker.py` helper; missing weights or a
missing MLX runtime exit `4` with `[MODEL_NOT_INSTALLED]` and no telemetry-only substitution.
`--sidecar xmp|both` writes per-frame cull `.xmp` sidecars only into an explicit
`--write-sidecars <dir>` (never beside the camera RAW); `cull` never writes a `.btgrade`.
