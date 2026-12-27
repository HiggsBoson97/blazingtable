#include "core/module_catalog_internal.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iomanip>
#include <limits>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <vector>

namespace bt {
namespace mc_detail {

std::vector<std::string> ai_mode_enum() {
  std::vector<std::string> v;
  v.reserve(kSupportedAiModeCount);
  for (std::size_t i = 0; i < kSupportedAiModeCount; ++i) v.emplace_back(kSupportedAiModes[i]);
  return v;
}

const char* const kColorEqualNames[8] = {"red", "orange", "yellow", "green", "cyan", "blue", "lavender", "magenta"};
#define BT_AT(expr) [](PipeState& s) -> void* { return &(s.expr); }
#define BT_EN(expr) [](PipeState& s) -> bool* { return &(s.expr); }
#define BT_MASK(expr) [](PipeState& s) -> ModuleMask* { return &(s.expr); }
#define BT_F(op, field, def) ParamSpec{#field, ParamKind::Float, 1, def, BT_AT(op.field)}
#define BT_I(op, field, def, ...) ParamSpec{#field, ParamKind::Int, 1, def, BT_AT(op.field), {__VA_ARGS__}}
/// Carried-but-not-published fields (see ParamSpec::native_only): accepted and
/// preserved, but never published in the rendered contract.
#define BT_X_F(op, field, def) ParamSpec{#field, ParamKind::Float, 1, def, BT_AT(op.field), {}, nullptr, true}
#define BT_X_I(op, field, def) ParamSpec{#field, ParamKind::Int, 1, def, BT_AT(op.field), {}, nullptr, true}
#define BT_X_B(op, field, def) ParamSpec{#field, ParamKind::Bool, 1, def, BT_AT(op.field), {}, nullptr, true}

std::vector<OpSpec> build_all_op_specs() {
  std::vector<OpSpec> specs = {
      {"toneequal", BT_EN(toneequal.enabled), BT_MASK(toneequal.mask),
       /// feathering/contrast_boost live in the toneequal v2 blob (offsets 44 and
       /// 52) next to the guided-filter working range. They must stay carried so
       /// a loaded .btgrade re-emits them field-for-field, but the Metal
       /// tone-equalizer consumes neither of them, so they are native_only and
       /// never published as a rendered contract key.
       {ParamSpec{"ev", ParamKind::Float, 9, 0.0, BT_AT(toneequal.ev)},
        BT_F(toneequal, smoothing, 1.41421356), BT_F(toneequal, exposure_boost, 0.0),
        BT_X_F(toneequal, feathering, 1.0), BT_X_F(toneequal, contrast_boost, 0.0)},
       true},
      {"denoiseprofile", BT_EN(denoiseprofile.enabled), nullptr, {BT_F(denoiseprofile, strength, 1.0)}},
      {"diffuse", BT_EN(diffuse.enabled), BT_MASK(diffuse.mask),
       {BT_I(diffuse, iterations, 8), BT_F(diffuse, sharpness, 0.25)}},
      {"hazeremoval", BT_EN(hazeremoval.enabled), nullptr,
       {BT_F(hazeremoval, strength, 0.5), BT_F(hazeremoval, distance, 0.2)}},
      {"lens", BT_EN(lens.enabled), nullptr,
       {BT_F(lens, k1, 0.0), BT_F(lens, k2, 0.0), BT_F(lens, tca_r, 1.0), BT_F(lens, tca_b, 1.0),
        BT_F(lens, vignette_corr, 0.0), BT_F(lens, lens_sharpness, 0.0),
        ParamSpec{"auto_lens", ParamKind::Bool, 1, 0.0, BT_AT(lens.auto_lens)}}},
      {"channelmixerrgb", BT_EN(channelmixerrgb.enabled), BT_MASK(channelmixerrgb.mask),
       {BT_I(channelmixerrgb, illuminant, 7, 7), BT_I(channelmixerrgb, adaptation, 1, 1, 4),
        BT_F(channelmixerrgb, x, 0.3127), BT_F(channelmixerrgb, y, 0.3290),
        ParamSpec{"clip", ParamKind::Bool, 1, 1.0, BT_AT(channelmixerrgb.clip)}}},
      {"hotpixels", BT_EN(hotpixels.enabled), nullptr,
       {BT_F(hotpixels, strength, 0.25), BT_F(hotpixels, threshold, 0.05)}},
      {"rawdenoise", BT_EN(rawdenoise.enabled), nullptr, {}},
      {"cacorrectrgb", BT_EN(cacorrectrgb.enabled), nullptr,
       {BT_F(cacorrectrgb, radius, 8.0), BT_F(cacorrectrgb, strength, 1.0)}},
      {"ashift", BT_EN(ashift.enabled), nullptr,
       {BT_F(ashift, rotation, 0.0), BT_F(ashift, lensshift_v, 0.0), BT_F(ashift, lensshift_h, 0.0),
        BT_F(ashift, shear, 0.0)}},
      {"primaries", BT_EN(primaries.enabled), BT_MASK(primaries.mask),
       {BT_F(primaries, achromatic_tint_hue, 0.0), BT_F(primaries, achromatic_tint_purity, 0.0),
        BT_F(primaries, red_purity, 0.0), BT_F(primaries, green_purity, 0.0), BT_F(primaries, blue_purity, 0.0)}},
      {"colorharmonizer", BT_EN(colorharmonizer.enabled), BT_MASK(colorharmonizer.mask),
       {BT_F(colorharmonizer, anchor_hue, 0.0), BT_F(colorharmonizer, pull_strength, 0.25),
        BT_F(colorharmonizer, neutral_protection, 0.1)}},
      {"contrastntexture", BT_EN(contrastntexture.enabled), BT_MASK(contrastntexture.mask),
       {BT_F(contrastntexture, gain_coarse, 1.0), BT_F(contrastntexture, gain_fine, 1.0)}},
      {"lut3d", BT_EN(lut3d.enabled), BT_MASK(lut3d.mask),
       {ParamSpec{"filepath", ParamKind::String, 1, 0.0, BT_AT(lut3d.filepath)},
        BT_I(lut3d, colorspace, 0, 0, 1, 2)}},
      {"negadoctor", BT_EN(negadoctor.enabled), nullptr,
       {BT_F(negadoctor, dmax, 1.0), BT_F(negadoctor, black, -0.05), BT_F(negadoctor, gamma, 4.0),
        ParamSpec{"dmin", ParamKind::Float, 4, 1.0, BT_AT(negadoctor.dmin)},
        ParamSpec{"wb_high", ParamKind::Float, 4, 1.0, BT_AT(negadoctor.wb_high)}}},
      {"spektrafilm", BT_EN(spektrafilm.enabled), nullptr,
       {BT_F(spektrafilm, contrast, 1.15), BT_F(spektrafilm, saturation, 1.05)}},
      {"monochrome", BT_EN(monochrome.enabled), BT_MASK(monochrome.mask),
       {BT_F(monochrome, a, 0.0), BT_F(monochrome, b, 0.0)}},
      {"colorcontrast", BT_EN(colorcontrast.enabled), BT_MASK(colorcontrast.mask),
       {BT_F(colorcontrast, a_steepness, 1.0), BT_F(colorcontrast, b_steepness, 1.0)}},
      {"splittoning", BT_EN(splittoning.enabled), BT_MASK(splittoning.mask),
       {BT_F(splittoning, shadow_hue, 0.0), BT_F(splittoning, shadow_saturation, 0.0),
        BT_F(splittoning, highlight_hue, 0.2), BT_F(splittoning, highlight_saturation, 0.0),
        BT_F(splittoning, balance, 0.5)}},
      {"graduatednd", BT_EN(graduatednd.enabled), BT_MASK(graduatednd.mask),
       {BT_F(graduatednd, density, 1.0), BT_F(graduatednd, hardness, 0.0), BT_F(graduatednd, rotation, 0.0),
        BT_F(graduatednd, offset, 50.0)}},
      {"vignette", BT_EN(vignette.enabled), BT_MASK(vignette.mask),
       {BT_F(vignette, scale, 80.0), BT_F(vignette, falloff_scale, 50.0), BT_F(vignette, brightness, -1.0),
        BT_F(vignette, cx, 0.0), BT_F(vignette, cy, 0.0),
        BT_F(vignette, ratio, 1.0)}},
      {"blurs", BT_EN(blurs.enabled), BT_MASK(blurs.mask),
       {BT_I(blurs, type, 2, 1, 2), BT_I(blurs, radius, 4), BT_F(blurs, angle, 0.0)}},
      {"grain", BT_EN(grain.enabled), BT_MASK(grain.mask),
       {BT_F(grain, strength, 25.0), BT_F(grain, scale, 1600.0), BT_F(grain, midtones_bias, 1.0)}},
      {"bilat", BT_EN(bilat.enabled), BT_MASK(bilat.mask),
       {ParamSpec{"mode", ParamKind::Int, 1, 1.0, BT_AT(bilat.mode), {1, 2}},
        BT_F(bilat, sigma_r, 0.5), BT_F(bilat, sigma_s, 0.5),
        BT_F(bilat, detail, 0.25), BT_F(bilat, midtone, 0.2)}},
      {"nlmeans", BT_EN(nlmeans.enabled), BT_MASK(nlmeans.mask), {BT_F(nlmeans, strength, 50.0)}},
      {"sharpen", BT_EN(sharpen.enabled), BT_MASK(sharpen.mask),
       {BT_F(sharpen, amount, 0.5), BT_F(sharpen, threshold, 0.5)}},
      {"highpass", BT_EN(highpass.enabled), BT_MASK(highpass.mask), {BT_F(highpass, contrast, 50.0)}},
      {"lowpass", BT_EN(lowpass.enabled), BT_MASK(lowpass.mask),
       {BT_F(lowpass, radius, 10.0), BT_F(lowpass, contrast, 1.0), BT_F(lowpass, brightness, 0.0)}},
      {"soften", BT_EN(soften.enabled), BT_MASK(soften.mask), {BT_F(soften, amount, 50.0)}},
      {"censorize", BT_EN(censorize.enabled), BT_MASK(censorize.mask), {BT_F(censorize, pixelate, 12.0)}},
      {"borders", BT_EN(borders.enabled), nullptr,
       {BT_F(borders, size, 0.05), ParamSpec{"r", ParamKind::Float, 1, 1.0, BT_AT(borders.color[0])},
        ParamSpec{"g", ParamKind::Float, 1, 1.0, BT_AT(borders.color[1])},
        ParamSpec{"b", ParamKind::Float, 1, 1.0, BT_AT(borders.color[2])}}},
      {"enlargecanvas", BT_EN(enlargecanvas.enabled), nullptr,
       {BT_F(enlargecanvas, percent_left, 0.0), BT_F(enlargecanvas, percent_right, 0.0),
        BT_F(enlargecanvas, percent_top, 0.0), BT_F(enlargecanvas, percent_bottom, 0.0)}},
      {"dither", BT_EN(dither.enabled), nullptr, {}},
      {"sigmoid", BT_EN(sigmoid.enabled), nullptr,
       {BT_F(sigmoid, middle_grey_contrast, 1.5), BT_F(sigmoid, contrast_skewness, 0.0),
        BT_F(sigmoid, display_white_target, 100.0), BT_F(sigmoid, display_black_target, 0.0152),
        BT_I(sigmoid, color_processing, 0, 0, 1), BT_F(sigmoid, hue_preservation, 100.0),
        BT_F(sigmoid, red_inset, 0.0), BT_F(sigmoid, green_inset, 0.0), BT_F(sigmoid, blue_inset, 0.0)}},
      {"agx", BT_EN(agx.enabled), nullptr,
       /// Canonical agx parameter order (rendered + carried native_only fields).
       {BT_F(agx, look_lift, 0.0), BT_F(agx, look_slope, 1.0), BT_F(agx, look_brightness, 1.0),
        BT_F(agx, look_saturation, 1.0), BT_F(agx, look_original_hue_mix_ratio, 0.70),
        BT_F(agx, look_chroma_gain_limit, 0.25),
        BT_F(agx, range_black_relative_ev, -10.0),
        BT_F(agx, range_white_relative_ev, 6.5), BT_X_F(agx, dynamic_range_scaling, 0.1),
        BT_F(agx, curve_pivot_x, 0.606060606061),
        BT_F(agx, curve_pivot_y_linear_output, 0.18), BT_F(agx, curve_contrast_around_pivot, 2.65),
        BT_X_F(agx, curve_linear_ratio_below_pivot, 0.0),
        BT_X_F(agx, curve_linear_ratio_above_pivot, 0.0),
        BT_F(agx, curve_toe_power, 1.15), BT_F(agx, curve_shoulder_power, 3.3), BT_F(agx, curve_gamma, 2.2),
        BT_X_B(agx, auto_gamma, 0.0),
        BT_F(agx, curve_target_display_black_ratio, 0.0), BT_F(agx, curve_target_display_white_ratio, 1.0),
        BT_I(agx, base_primaries, 1, 0, 1, 2),
        ParamSpec{"disable_primaries_adjustments", ParamKind::Bool, 1, 0.0, BT_AT(agx.disable_primaries_adjustments)},
        BT_F(agx, red_inset, 0.7054), BT_F(agx, red_rotation, -2.256),
        BT_F(agx, green_inset, 0.4212), BT_F(agx, green_rotation, 1.110),
        BT_F(agx, blue_inset, 0.2346), BT_F(agx, blue_rotation, 3.186),
        BT_F(agx, master_outset_ratio, 1.0), BT_X_F(agx, master_unrotation_ratio, 1.0),
        BT_F(agx, red_outset, 0.0), BT_F(agx, red_unrotation, 0.0),
        BT_F(agx, green_outset, 0.0), BT_F(agx, green_unrotation, 0.0),
        BT_F(agx, blue_outset, 0.0), BT_F(agx, blue_unrotation, 0.0),
        BT_X_B(agx, completely_reverse_primaries, 0.0),
        BT_X_B(agx, target_white_from_output, 0.0),
        BT_X_F(agx, hdr_purity, 0.5)}},
      {"filmicrgb", BT_EN(filmicrgb.enabled), nullptr,
       {ParamSpec{"grey_source", ParamKind::Float, 1, 0.1845, BT_AT(filmicrgb.grey_source), {}, "gray"},
        BT_F(filmicrgb, black_ev, -8.0), BT_F(filmicrgb, white_ev, 4.0), BT_F(filmicrgb, contrast, 1.25),
        BT_F(filmicrgb, saturation, 0.0)}},
      {"ai_raw_denoise", BT_EN(ane.raw_denoise.enabled), nullptr,
       {BT_F(ane.raw_denoise, strength, 0.30), BT_F(ane.raw_denoise, blend, 0.70)}},
      {"ai_denoise", BT_EN(ane.rgb_denoise.enabled), nullptr,
       {BT_F(ane.rgb_denoise, strength, 0.65), BT_F(ane.rgb_denoise, detail_recovery, 0.35),
        BT_F(ane.rgb_denoise, chroma_strength, 0.85)}},
      {"ai_upscale", BT_EN(ane.upscale.enabled), nullptr,
       {ParamSpec{"scale", ParamKind::UInt, 1, 2.0, BT_AT(ane.upscale.scale), {2, 4}},
        BT_F(ane.upscale, sharpness, 0.0)}},
      {"ai_mask", BT_EN(ane.mask.enabled), nullptr,
       {ParamSpec{"mode", ParamKind::String, 1, 0.0, nullptr, {}, nullptr, false, false, "pixels", ai_mode_enum()},
        ParamSpec{"prompt", ParamKind::String, 1, 0.0, nullptr, {}, nullptr, false, true},
        ParamSpec{"feather", ParamKind::Float, 1, 0.02},
        ParamSpec{"invert", ParamKind::Bool, 1, 0.0, nullptr, {}, nullptr, false, false, "pixels", {}, true},
        ParamSpec{"export_png", ParamKind::String, 1, 0.0, nullptr, {}, nullptr, false, true, "writes_file"},
        ParamSpec{"points", ParamKind::Points, 1, 0.0, nullptr, {}, nullptr, false, true},
        ParamSpec{"box", ParamKind::Float, 4, 0.0, nullptr, {}, nullptr, false, true}},
       true},
      {"colorbalancergb", BT_EN(colorbalancergb.enabled), BT_MASK(colorbalancergb.mask),
       {BT_F(colorbalancergb, shadows_Y, 0.0), BT_F(colorbalancergb, shadows_C, 0.0), BT_F(colorbalancergb, shadows_H, 0.0),
        BT_F(colorbalancergb, midtones_Y, 0.0), BT_F(colorbalancergb, midtones_C, 0.0), BT_F(colorbalancergb, midtones_H, 0.0),
        BT_F(colorbalancergb, highlights_Y, 0.0), BT_F(colorbalancergb, highlights_C, 0.0), BT_F(colorbalancergb, highlights_H, 0.0),
        BT_F(colorbalancergb, global_Y, 0.0), BT_F(colorbalancergb, global_C, 0.0), BT_F(colorbalancergb, global_H, 0.0),
        BT_F(colorbalancergb, shadows_weight, 1.0), BT_F(colorbalancergb, highlights_weight, 1.0),
        BT_F(colorbalancergb, chroma_shadows, 0.0), BT_F(colorbalancergb, chroma_midtones, 0.0),
        BT_F(colorbalancergb, chroma_highlights, 0.0), BT_F(colorbalancergb, chroma_global, 0.0),
        BT_F(colorbalancergb, saturation_shadows, 0.0), BT_F(colorbalancergb, saturation_midtones, 0.0),
        BT_F(colorbalancergb, saturation_highlights, 0.0), BT_F(colorbalancergb, saturation_global, 0.0),
        BT_F(colorbalancergb, brilliance_shadows, 0.0), BT_F(colorbalancergb, brilliance_midtones, 0.0),
        BT_F(colorbalancergb, brilliance_highlights, 0.0), BT_F(colorbalancergb, brilliance_global, 0.0),
        BT_F(colorbalancergb, mask_grey_fulcrum, 0.1845), BT_F(colorbalancergb, vibrance, 0.0),
        BT_F(colorbalancergb, contrast, 0.0), BT_F(colorbalancergb, grey_fulcrum, 0.1845),
        BT_F(colorbalancergb, hue_angle, 0.0),
        ParamSpec{"saturation_formula", ParamKind::Int, 1, 1.0, BT_AT(colorbalancergb.saturation_formula)}},
       true},
      {"colorequal", BT_EN(colorequal.enabled), BT_MASK(colorequal.mask), {}, true},
      /// P18 Track B — Programmable Pro Color Engine (scene-referred Metal FP32).
      /// fixed-count FP32 arrays (zero new ParamKind); the 9-knot tone ramps carry
      /// a non-constant default (the identity ramp), so the op lowers from the
      /// PipeState struct defaults instead of a scalar ParamSpec::def.
      {"curves", BT_EN(curves.enabled), BT_MASK(curves.mask),
       {ParamSpec{"luma", ParamKind::Float, 9, 0.0, BT_AT(curves.luma)},
        ParamSpec{"red", ParamKind::Float, 9, 0.0, BT_AT(curves.red)},
        ParamSpec{"green", ParamKind::Float, 9, 0.0, BT_AT(curves.green)},
        ParamSpec{"blue", ParamKind::Float, 9, 0.0, BT_AT(curves.blue)},
        ParamSpec{"hue_vs_hue", ParamKind::Float, 8, 0.0, BT_AT(curves.hue_vs_hue)},
        ParamSpec{"hue_vs_sat", ParamKind::Float, 8, 1.0, BT_AT(curves.hue_vs_sat)},
        ParamSpec{"hue_vs_luma", ParamKind::Float, 8, 0.0, BT_AT(curves.hue_vs_luma)}},
       true},
      /// Shift/density parameters lead each op's parameter order: they are the
      /// knobs that make the window itself observable, so the published contract
      /// probes them first.
      {"colorslice", BT_EN(colorslice.enabled), BT_MASK(colorslice.mask),
       {BT_F(colorslice, hue_shift, 0.0), BT_F(colorslice, sat_shift, 0.0),
        BT_F(colorslice, luma_shift, 0.0), BT_F(colorslice, density, 0.0),
        BT_F(colorslice, hue_center, 30.0), BT_F(colorslice, hue_range, 60.0),
        BT_F(colorslice, chroma_min, 0.02), BT_F(colorslice, luma_min, 0.0),
        BT_F(colorslice, luma_max, 1.0), BT_F(colorslice, falloff, 0.35)}},
      {"skinuniformity", BT_EN(skinuniformity.enabled), BT_MASK(skinuniformity.mask),
       {BT_F(skinuniformity, hue_uniformity, 0.0), BT_F(skinuniformity, chroma_uniformity, 0.0),
        BT_F(skinuniformity, luma_uniformity, 0.0), BT_F(skinuniformity, smoothness, 0.35),
        BT_F(skinuniformity, anchor_hue, 42.0), BT_F(skinuniformity, anchor_chroma, 0.085),
        BT_F(skinuniformity, anchor_luma, 0.62), BT_F(skinuniformity, hue_range, 32.0)}},
      {"halation", BT_EN(halation.enabled), BT_MASK(halation.mask),
       {BT_F(halation, halation_strength, 0.0), BT_F(halation, bloom_strength, 0.0),
        BT_F(halation, threshold, 0.85), BT_F(halation, halation_radius, 12.0),
        BT_F(halation, halation_hue, 12.0), BT_F(halation, bloom_radius, 24.0)}},
      {"crop", BT_EN(crop.enabled), nullptr,
       {BT_F(crop, cx, 0.0), BT_F(crop, cy, 0.0), BT_F(crop, cw, 1.0), BT_F(crop, ch, 1.0)}},
      {"exposure", BT_EN(exposure.enabled), BT_MASK(exposure.mask),
       {ParamSpec{"exposure", ParamKind::Float, 1, 0.0, BT_AT(exposure.ev), {}, "ev"},
        BT_F(exposure, black, 0.0)},
       true},
      {"flip", BT_EN(flip.enabled), nullptr, {BT_I(flip, orientation, -1)}},
      {"rasterfile", nullptr, nullptr,
       {ParamSpec{"mode", ParamKind::Int}, ParamSpec{"path", ParamKind::String},
        ParamSpec{"file", ParamKind::String},
        ParamSpec{"space", ParamKind::String, 1, 0.0, nullptr, {}, nullptr, false, true, "pixels", {"sensor", "upright"}}},
       true},
      {"rgblevels", BT_EN(rgblevels.enabled), BT_MASK(rgblevels.mask),
       {ParamSpec{"black", ParamKind::Float, 1, 0.0, BT_AT(rgblevels.levels[0][0])},
        ParamSpec{"gray", ParamKind::Float, 1, 0.5, BT_AT(rgblevels.levels[0][1])},
        ParamSpec{"white", ParamKind::Float, 1, 1.0, BT_AT(rgblevels.levels[0][2])}},
       true, 0},
      {"temperature", BT_EN(temperature.enabled), nullptr,
       {ParamSpec{"red", ParamKind::Float, 1, 1.0},
        ParamSpec{"green", ParamKind::Float, 1, 1.0},
        ParamSpec{"blue", ParamKind::Float, 1, 1.0}},
       true, -1, "red and blue are stored as ratios to green"},
       /// P18 Track A — non-destructive pro retouch (spot heal / clone / on-device
      /// PatchMatch remove). `spots` is the structured spot catalog
      /// ([{kind, x, y, src_x, src_y, radius, feather, opacity, space}]).
      {"retouch", BT_EN(retouch.enabled), BT_MASK(retouch.mask),
       {ParamSpec{"patchmatch_iters", ParamKind::Int, 1, 4.0, BT_AT(retouch.patchmatch_iters),
                  {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16}},
        ParamSpec{"spots", ParamKind::RetouchSpots, 1, 0.0, BT_AT(retouch.spots)}}},
  };
  /// Append colorequal base array keys + 24 named scalar aliases (e.g. sat_red -> sat[0]).
  for (auto& spec : specs) {
    if (std::string(spec.op) != "colorequal") continue;
    spec.params = {
        BT_F(colorequal, hue_shift, 0.0),
        BT_F(colorequal, smoothing_hue, 1.0),
        BT_F(colorequal, threshold, 0.1),
        ParamSpec{"sat", ParamKind::Float, 8, 1.0, BT_AT(colorequal.sat)},
        ParamSpec{"hue", ParamKind::Float, 8, 0.0, BT_AT(colorequal.hue)},
        ParamSpec{"bright", ParamKind::Float, 8, 1.0, BT_AT(colorequal.bright)},
    };
    // SAFETY: ParamSpec::key must outlive every caller, so the 24 alias names live in
    /// one immutable table built once. A mutable function-local vector reallocated on a
    /// second build_all_op_specs() call and left the first spec's keys dangling.
    static const std::vector<std::string> kColorEqualKeyNames = [] {
      std::vector<std::string> names;
      names.reserve(24);
      for (int i = 0; i < 8; ++i) {
        for (const char* prefix : {"sat", "hue", "bright"}) {
          names.push_back(std::string(prefix) + "_" + kColorEqualNames[i]);
        }
      }
      return names;
    }();
    size_t key_index = 0;
    for (int i = 0; i < 8; ++i) {
      for (const char* prefix : {"sat", "hue", "bright"}) {
        ParamSpec alias_spec;
        alias_spec.key = kColorEqualKeyNames[key_index++].c_str();
        alias_spec.kind = ParamKind::Float;
        alias_spec.count = 1;
        alias_spec.def = (std::string(prefix) == "hue") ? 0.0 : 1.0;
        alias_spec.alias_of = std::string(prefix) + "[" + std::to_string(i) + "]";
        spec.params.push_back(std::move(alias_spec));
      }
    }
    break;
  }
  return specs;
}

const std::vector<OpSpec>& op_specs() {
  static const std::vector<OpSpec> specs = build_all_op_specs();
  return specs;
}
#undef BT_AT
#undef BT_EN
#undef BT_MASK
#undef BT_F
#undef BT_I
#undef BT_X_F
#undef BT_X_I
#undef BT_X_B

const OpSpec* find_op_spec(const std::string& op) {
  const std::string name = (op == "cacorrect") ? "cacorrectrgb" : op;
  for (const auto& s : op_specs()) if (name == s.op) return &s;
  return nullptr;
}

bool op_accepts_key(const std::string& op, const std::string& key) {
  if (const auto* spec = find_op_spec(op)) {
    for (const auto& p : spec->params)
      if (key == p.key || (p.alias && key == p.alias)) return true;
    return false;
  }
  return true;
}

bool json_matches_kind(const JsonVal& v, ParamKind kind, bool strict_bool) {
  switch (kind) {
    case ParamKind::Bool: return strict_bool ? v.is_bool() : (v.is_bool() || v.is_num());
    case ParamKind::String: return v.is_str();
    case ParamKind::Int:
    case ParamKind::UInt: return v.is_num() && v.num == std::floor(v.num);
    case ParamKind::Float: return v.is_num();
    case ParamKind::Points: return v.is_arr();
    case ParamKind::RetouchSpots: return v.is_arr();
  }
  return false;
}
/// A number is only usable if it survives the double -> float conversion the
/// PipeState structs need: JSON can carry 1e100 or a huge exponent that silently
/// becomes +Inf (or overflows an integer) after the cast.

bool number_is_float_representable(double v) {
  if (!fp_bits_finite(v)) return false;
  const double max_f = double(std::numeric_limits<float>::max());
  return v >= -max_f && v <= max_f;
}

bool number_is_int_representable(double v, bool is_unsigned) {
  if (!fp_bits_finite(v) || v != std::floor(v)) return false;
  if (is_unsigned) return v >= 0.0 && v <= double(std::numeric_limits<uint32_t>::max());
  return v >= double(std::numeric_limits<int32_t>::min()) && v <= double(std::numeric_limits<int32_t>::max());
}
/// The single gate every scalar parameter passes through, whatever its kind.

bool number_fits_kind(double v, ParamKind kind) {
  switch (kind) {
    case ParamKind::Float: return number_is_float_representable(v);
    case ParamKind::Int: return number_is_int_representable(v, false);
    case ParamKind::UInt: return number_is_int_representable(v, true);
    case ParamKind::Bool: return fp_bits_finite(v) && v >= 0.0 && v <= 1.0;
    case ParamKind::String:
    case ParamKind::Points:
    case ParamKind::RetouchSpots: return false;
  }
  return false;
}

std::string number_convert_error(const std::string& key, double v, ParamKind kind) {
  if (!fp_bits_finite(v)) {
    return "Parameter '" + key + "' must be a finite JSON number (got " +
           std::string(fp_bits_nan(v) ? "NaN" : "Infinity") + ")";
  }
  if (kind == ParamKind::Int || kind == ParamKind::UInt) {
    return "Parameter '" + key + "' must be a whole number in the representable " +
           std::string(kind == ParamKind::UInt ? "unsigned 32-bit" : "signed 32-bit") + " integer range";
  }
  return "Parameter '" + key + "' is out of the representable range [-FLT_MAX, FLT_MAX]";
}

void assign_param(const ParamSpec& p, void* dst, int idx, double v) {
  switch (p.kind) {
    case ParamKind::Float: static_cast<float*>(dst)[idx] = float(v); break;
    case ParamKind::Int: static_cast<int32_t*>(dst)[idx] = int32_t(std::llround(v)); break;
    case ParamKind::UInt: static_cast<uint32_t*>(dst)[idx] = uint32_t(std::llround(v)); break;
    case ParamKind::Bool: static_cast<bool*>(dst)[idx] = v != 0.0; break;
    case ParamKind::String:
    case ParamKind::Points:
    case ParamKind::RetouchSpots: break;
  }
}
/// P18 Track A — `retouch.spots` contract (parse + canonical emit)
///
/// Every spot is validated strictly: kind in {heal, clone, remove}, space in
/// {upright, sensor}, finite x/y/src_x/src_y in [0, 1], radius in (0, 0.5],
/// feather and opacity in [0, 1]. Anything else is a typed INVALID_PARAM_VALUE
/// diagnostic, never a silent clamp.

bool retouch_spot_kind_ok(const std::string& k) {
  return k == "heal" || k == "clone" || k == "remove";
}

bool retouch_spot_space_ok(const std::string& s) {
  return s == "upright" || s == "sensor";
}

bool retouch_spot_scalar(const JsonVal& e, const char* key, float def, float lo, float hi,
                         bool lo_open, const std::string& op, int32_t inst,
                         const std::string& ptr, std::vector<DiagnosticIssue>& diags,
                         float& out) {
  out = def;
  const JsonVal* v = e.get(key);
  if (!v) return true;
  if (!v->is_num()) {
    add_param_diag(diags, "INVALID_PARAM_VALUE", op, inst, ptr + "/" + key,
                   std::string("retouch spot field '") + key + "' must be a finite JSON number");
    return false;
  }
  const float f = float(v->num);
  const bool finite = fp_bits_finite(v->num) && std::isfinite(f);
  const bool lower_ok = lo_open ? (f > lo) : (f >= lo);
  if (!finite || !lower_ok || f > hi) {
    add_param_diag(diags, "INVALID_PARAM_VALUE", op, inst, ptr + "/" + key,
                   std::string("retouch spot field '") + key + "' must be finite and in " +
                       (lo_open ? std::string("(") : std::string("[")) + std::to_string(lo) + ", " +
                       std::to_string(hi) + "]");
    return false;
  }
  out = f;
  return true;
}

void parse_retouch_spots(const OpSpec& spec, const JsonVal& v, int32_t inst,
                         const std::string& kp, std::vector<RetouchSpot>& out,
                         std::vector<DiagnosticIssue>& diags) {
  out.clear();
  if (!v.is_arr()) {
    add_param_diag(diags, "INVALID_PARAM_VALUE", spec.op, inst, kp,
                   "Parameter 'spots' for operation '" + std::string(spec.op) +
                       "' must be an array of spot objects");
    return;
  }
  for (size_t i = 0; i < v.arr.size(); ++i) {
    const JsonVal& e = v.arr[i];
    const std::string ptr = kp + "/" + std::to_string(i);
    if (!e.is_obj()) {
      add_param_diag(diags, "INVALID_PARAM_VALUE", spec.op, inst, ptr,
                     "retouch spot must be an object {kind, x, y, src_x, src_y, radius, feather, opacity, space}");
      continue;
    }
    /// Strict schema (same as Studio Kernel): a typo'd spot key must fail loud
    /// under --validate instead of silently collapsing to defaults.
    {
      static const char* const kSpotFields[] = {"kind", "space", "x", "y", "src_x",
                                                "src_y", "radius", "feather", "opacity"};
      bool unknown = false;
      for (const auto& kvp : e.obj) {
        bool known = false;
        for (const char* f : kSpotFields) {
          if (kvp.first == f) { known = true; break; }
        }
        if (!known) {
          add_param_diag(diags, "INVALID_PARAM_VALUE", spec.op, inst, ptr,
                         "retouch spot has unknown field '" + kvp.first +
                             "' (allowed: kind, space, x, y, src_x, src_y, radius, feather, opacity)");
          unknown = true;
          break;
        }
      }
      if (unknown) continue;
    }
    RetouchSpot s;
    const JsonVal* kv = e.get("kind");
    if (kv) {
      if (!kv->is_str()) {
        add_param_diag(diags, "INVALID_PARAM_VALUE", spec.op, inst, ptr + "/kind",
                       "retouch spot field 'kind' must be a string (heal, clone, remove)");
        continue;
      }
      s.kind = kv->str;
    }
    if (!retouch_spot_kind_ok(s.kind)) {
      add_param_diag(diags, "INVALID_PARAM_VALUE", spec.op, inst, ptr + "/kind",
                     "retouch spot kind '" + s.kind + "' must be one of heal, clone, remove");
      continue;
    }
    const JsonVal* sv = e.get("space");
    if (sv) {
      if (!sv->is_str()) {
        add_param_diag(diags, "INVALID_PARAM_VALUE", spec.op, inst, ptr + "/space",
                       "retouch spot field 'space' must be a string (upright, sensor)");
        continue;
      }
      s.space = sv->str;
    }
    if (!retouch_spot_space_ok(s.space)) {
      add_param_diag(diags, "INVALID_PARAM_VALUE", spec.op, inst, ptr + "/space",
                     "retouch spot space '" + s.space + "' must be one of upright, sensor");
      continue;
    }
    bool ok = true;
    ok = ok && retouch_spot_scalar(e, "x", s.x, 0.0f, 1.0f, false, spec.op, inst, ptr, diags, s.x);
    ok = ok && retouch_spot_scalar(e, "y", s.y, 0.0f, 1.0f, false, spec.op, inst, ptr, diags, s.y);
    ok = ok && retouch_spot_scalar(e, "src_x", s.src_x, 0.0f, 1.0f, false, spec.op, inst, ptr, diags, s.src_x);
    ok = ok && retouch_spot_scalar(e, "src_y", s.src_y, 0.0f, 1.0f, false, spec.op, inst, ptr, diags, s.src_y);
    ok = ok && retouch_spot_scalar(e, "radius", s.radius, 0.0f, 0.5f, true, spec.op, inst, ptr, diags, s.radius);
    ok = ok && retouch_spot_scalar(e, "feather", s.feather, 0.0f, 1.0f, false, spec.op, inst, ptr, diags, s.feather);
    ok = ok && retouch_spot_scalar(e, "opacity", s.opacity, 0.0f, 1.0f, false, spec.op, inst, ptr, diags, s.opacity);
    if (!ok) continue;
    out.push_back(std::move(s));
  }
}

void apply_op_spec(const OpSpec& spec, PipeState& st, const JsonVal* params, int32_t inst,
                   const std::string& ptr) {
  if (!params || !params->is_obj()) return;
  for (const auto& p : spec.params) {
    if (!p.at) continue;
    void* dst = p.at(st);
    /// P18 Track A — the structured retouch spot array is the one non-scalar kind.
    if (p.kind == ParamKind::RetouchSpots) {
      const JsonVal* v = params->get(p.key);
      if (!v && p.alias) v = params->get(p.alias);
      if (!v) continue;
      parse_retouch_spots(spec, *v, inst, ptr + "/params/" + p.key,
                          *static_cast<std::vector<RetouchSpot>*>(dst), st.diagnostics);
      continue;
    }
    if (p.kind == ParamKind::String) {
      *static_cast<std::string*>(dst) = std::string();
    } else {
      for (int i = 0; i < p.count; ++i) assign_param(p, dst, i, p.def);
    }
    const JsonVal* v = params->get(p.key);
    if (!v && p.alias) v = params->get(p.alias);
    if (!v) continue;
    const std::string kp = ptr + "/params/" + p.key;
    if (p.count > 1) {
      bool ok = v->is_arr() && int(v->arr.size()) == p.count;
      for (size_t i = 0; ok && i < v->arr.size(); ++i) {
        ok = json_matches_kind(v->arr[i], p.kind) && number_fits_kind(v->arr[i].num, p.kind);
      }
      if (!ok) {
        add_param_diag(st.diagnostics, "INVALID_PARAM_VALUE", spec.op, inst, kp,
                       "Parameter '" + std::string(p.key) + "' for operation '" + spec.op + "' must be an array of " +
                           std::to_string(p.count) + " finite numbers in the representable range");
        continue;
      }
      for (int i = 0; i < p.count; ++i) assign_param(p, dst, i, v->arr[size_t(i)].num);
      continue;
    }
    if (!json_matches_kind(*v, p.kind)) {
      add_param_diag(st.diagnostics, "INVALID_PARAM_VALUE", spec.op, inst, kp,
                     "Parameter '" + std::string(p.key) + "' for operation '" + spec.op + "' has the wrong type");
      continue;
    }
    if (p.kind == ParamKind::String) {
      *static_cast<std::string*>(dst) = v->str;
      continue;
    }
    const double num = v->is_bool() ? (v->b ? 1.0 : 0.0) : v->num;
    if (!number_fits_kind(num, p.kind)) {
      add_param_diag(st.diagnostics, "INVALID_PARAM_VALUE", spec.op, inst, kp,
                     number_convert_error(std::string(p.key), num, p.kind) + " for operation '" + spec.op + "'");
      continue;
    }
    if (!p.values.empty() && std::find(p.values.begin(), p.values.end(), int(num)) == p.values.end()) {
      std::string allowed;
      for (int a : p.values) allowed += (allowed.empty() ? "" : ", ") + std::to_string(a);
      add_param_diag(st.diagnostics, "INVALID_PARAM_VALUE", spec.op, inst, kp,
                     "Parameter '" + std::string(p.key) + "' for operation '" + spec.op +
                         "' only supports: " + allowed);
      continue;
    }
    assign_param(p, dst, 0, num);
  }
  /// Every operation that owns a ModuleMask parses the shared mask contract from
  /// the operation object itself (see apply_op_obj), so a masked edit survives
  /// dump/recompile for all mask-capable operations.
}

}  // namespace mc_detail

using namespace mc_detail;

}  // namespace bt
