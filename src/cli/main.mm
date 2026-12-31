// blazingtable — ONE binary, ONE grade, ONE catalog.
//
//   blazingtable render  <input> [<grade.btgrade>] <output> [flags]
//   blazingtable batch   <input...> <output_dir> [flags]
//   blazingtable agent   --rpc '<json>' | --serve | --describe
//   blazingtable cull    <dir|file...> [--json]
//   blazingtable dust-detect <dir|file...> [--min-frames N] [--sensitivity F]
//                            [--write-grades <out-dir>] [--json]
//   blazingtable bench   [flags]
//   blazingtable schema  [edit-spec|grade|masks|ops|all]
//   blazingtable docs    [--skill|--reference <name>]
//   blazingtable list-ai-models
//   blazingtable version | help [topic]
//
// This file owns ONLY the dispatcher, the helpers shared by the subcommand
// adapters, and the engine-free introspection commands (schema / docs / cull /
// list-ai-models). Every render adapter lives in src/cli/*_cli.mm and links the
// same engine, the same catalogs and the same `.btgrade` codec.

#include "cli/cli.h"
#include "cli/stdout_guard.h"

#include "core/btgrade_codec.h"
#include "core/cull_policy.h"
#include "core/decision_backend.h"
#include "core/decisional_crop_styles.h"
#include "core/module_catalog.h"
#include "core/scene_intel.h"
#include "core/sidecar_mode.h"
#include "core/xmp_sidecar.h"
#include "silicon/ane_engine.h"
#include "silicon/ai_residency.h"
#include "silicon/decisional_engine.h"
#include "silicon/neural_denoise_sr.h"
#include "silicon/model_manager.h"

// WHY: macOS re-encodes the cull thumbnail with ImageIO + CoreGraphics. Every other host
// WHY: has no CoreGraphics/ImageIO, so the same helper compiles to a typed fail-loud instead
// WHY: of a stub that would hand the decisional model fake pixels.
#if defined(__APPLE__)
#import <CoreGraphics/CoreGraphics.h>
#import <Foundation/Foundation.h>
#import <ImageIO/ImageIO.h>
#endif

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cctype>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <sstream>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace bt {
namespace cli {

std::string xmp_path_for_grade_path(const std::string& grade_path) {
  const std::string suffix = ".btgrade";
  std::string lower = grade_path;
  std::transform(lower.begin(), lower.end(), lower.begin(), ::tolower);
  if (lower.size() > suffix.size() &&
      lower.compare(lower.size() - suffix.size(), suffix.size(), suffix) == 0) {
    return grade_path.substr(0, grade_path.size() - suffix.size()) + ".xmp";
  }
  return grade_path + ".xmp";
}

bool parse_bool_str(const std::string& s, bool def) {
  std::string l = s;
  std::transform(l.begin(), l.end(), l.begin(), ::tolower);
  if (l == "1" || l == "true" || l == "yes" || l == "on") return true;
  if (l == "0" || l == "false" || l == "no" || l == "off") return false;
  return def;
}

bool read_file_all(const std::string& path, std::string& out, std::string& err) {
  std::ifstream ifs(path, std::ios::binary);
  if (!ifs) {
    err = "Cannot open file: " + path;
    return false;
  }
  std::ostringstream ss;
  ss << ifs.rdbuf();
  out = ss.str();
  return true;
}

bool is_supported_image_ext(const std::string& path) {
  std::string e = std::filesystem::path(path).extension().string();
  std::transform(e.begin(), e.end(), e.begin(), ::tolower);
  static const std::set<std::string> kExts = {
      ".arw", ".dng", ".cr2", ".cr3", ".nef", ".raf", ".orf", ".rw2", ".pef", ".srw",
      ".jpg", ".jpeg", ".png", ".tif", ".tiff", ".heic", ".heif", ".webp"};
  return kExts.count(e) > 0;
}

void collect_images_from_path(const std::string& p_str, std::vector<std::string>& out) {
  namespace fs = std::filesystem;
  fs::path p(p_str);
  std::error_code ec;
  if (fs::is_directory(p, ec)) {
    std::vector<std::string> dir_imgs;
    for (const auto& entry : fs::directory_iterator(p, ec)) {
      if (entry.is_regular_file(ec) && is_supported_image_ext(entry.path().string())) {
        dir_imgs.push_back(entry.path().string());
      }
    }
    std::sort(dir_imgs.begin(), dir_imgs.end());
    out.insert(out.end(), dir_imgs.begin(), dir_imgs.end());
  } else {
    out.push_back(p_str);
  }
}

void print_help_subtopic(const std::string& topic) {
  if (topic == "render") {
    print_render_usage(stdout);
  } else if (topic == "icc-type") {
    std::printf(
        "Supported --icc-type values:\n"
        "  SRGB        sRGB (IEC 61966-2-1) — default\n"
        "  DISPLAYP3   Apple Display P3\n"
        "  ADOBERGB    Adobe RGB (1998)\n"
        "  REC2020     ITU-R BT.2020\n"
        "  LIN_REC2020 Linear Rec.2020 (scene-linear, no transfer function)\n");
  } else if (topic == "icc-intent") {
    std::printf(
        "Supported --icc-intent values (Apple ColorSync rendering intents):\n"
        "  PERCEPTUAL\n"
        "  RELATIVE_COLORIMETRIC\n"
        "  SATURATION\n"
        "  ABSOLUTE_COLORIMETRIC\n");
  } else if (topic == "grade") {
    std::printf(
        "The .btgrade sidecar\n"
        "\n"
        "  * JSON, format \"blazingtable-grade\", version 1\n"
        "  * `ops` is the SAME declarative array `--edit-json` accepts\n"
        "  * auto-loaded from <input>.btgrade; disable with --no-grade-autoload\n"
        "  * written with --write-grade <path> (atomic temp + rename)\n"
        "  * introspected with `blazingtable schema grade`\n"
        "\n"
        "Try: blazingtable schema grade | blazingtable render --dump-grade-json g.btgrade\n");
  } else if (topic == "sidecar") {
    std::printf(
        "Sidecar modes — --sidecar btgrade|xmp|both\n"
        "\n"
        "  btgrade  (default) the authoritative native sidecar: JSON, versioned,\n"
        "           content-addressed graph + ledger, full op array\n"
        "  xmp      optional portable interoperability subset: xmp:Rating, xmp:Label,\n"
        "           dc:subject keywords, crs:Exposure2012, crs:WhiteBalance,\n"
        "           crs:Temperature, crs:Tint, crs:HasCrop + crop rect, crs:CropAngle\n"
        "  both     write the .btgrade sidecar and its .xmp companion\n"
        "\n"
        ".xmp never replaces .btgrade and never encodes the op array. With\n"
        "--write-grade <path> the companion is <path>.xmp, or <stem>.xmp when <path>\n"
        "ends in .btgrade. In --sidecar xmp mode only the .xmp file is written.\n"
        "cull writes .xmp cull metadata only into an explicit --write-sidecars <dir>; in\n"
        "cull, --sidecar both still writes only .xmp (no .btgrade: cull is read-only).\n"
        "\n"
        "Try: blazingtable cull shots/ --sidecar xmp --write-sidecars out/xmp\n");
  } else if (topic == "cull") {
    print_cull_usage(stdout);
  } else {
    std::printf("Unknown help topic '%s'. Try: %s help grade | sidecar | cull | icc-type | icc-intent\n",
                topic.c_str(), kBinaryName);
  }
}

void print_usage(FILE* out) {
  std::fprintf(
      out,
      "blazingtable %s — Apple Silicon native RAW renderer (Metal 4 FP32)\n"
      "\n"
      "Usage:\n"
      "  blazingtable render <input> [<grade.btgrade>] <output> [flags]\n"
      "  blazingtable batch <input...> <output_dir> [flags]\n"
      "  blazingtable agent --rpc '<json>' | --rpc-file <path> | --serve | --describe\n"
      "  blazingtable cull <dir|file...> [--strictness L|M|S|E] [--cull-to-target PCT] [--decisional] [--json]\n"
      "  blazingtable dust-detect <dir|file...> [--min-frames N] [--sensitivity F] [--write-grades <out-dir>] [--json]\n"
        "  blazingtable match --source <frame> --reference <anchor> [--style <slug>] [--out-grade <path>] [--json]\n"
      "  blazingtable bench [flags]\n"
      "  blazingtable schema [edit-spec|grade|masks|ops|all]\n"
      "  blazingtable docs [--skill|--reference <name>]\n"
      "  blazingtable models list|verify|install [flags]\n"
      "  blazingtable cache status|evict|verify|selftest|precompute [flags]\n"
      "  blazingtable list-ai-models\n"
      "  blazingtable version | help [grade|sidecar|cull|icc-type|icc-intent]\n"
      "\n"
      "Run `blazingtable <subcommand> --help` for that subcommand's full flag list.\n"
      "\n"
      "Sidecars: .btgrade (JSON, diffable, versioned) is the authoritative grade\n"
      "sidecar and is auto-loaded from <input>.btgrade when present; disable with\n"
      "--no-grade-autoload. --sidecar btgrade|xmp|both adds an optional portable\n"
      ".xmp interoperability subset (cull/develop metadata only — never the op\n"
      "array, never a replacement for .btgrade). See `blazingtable help sidecar`.\n"
      "\n"
      "Exit codes:\n"
      "  0  success\n"
      "  1  IO / decode / render / export failure\n"
      "  2  malformed command line or unknown flag\n"
      "  3  grade or edit spec rejected by validation\n"
      "  4  Metal / AI backend unavailable or MODEL_NOT_INSTALLED\n",
      BLAZINGTABLE_VERSION);
}

void print_render_usage(FILE* out) {
  std::fprintf(
      out,
      "blazingtable render — RAW/RGB renderer (Metal 4 FP32, CoreML AI masks)\n"
      "\n"
      "Usage:\n"
      "  blazingtable render <input> [<grade.btgrade>] <output> [flags]\n"
      "  blazingtable render --import <path>... [<grade.btgrade>] <output_dir>\n"
      "\n"
      "Standalone inspection / validation (no render):\n"
      "  --validate <file>          Validate a .btgrade sidecar or .json edit spec; exit 3 on rejection\n"
      "  --dump-grade-json <file>   Print a .btgrade document as JSON\n"
      "  --print-schema             Print the declarative edit-spec schema\n"
      "  --list-ai-models           List installed / missing CoreML models\n"
      "\n"
      "Key flags:\n"
      "  --width N --height N --vp WxH   Output resize / viewport\n"
      "  --edit-json <file>             Apply a declarative JSON edit spec\n"
      "  --write-grade <path>           Write the resulting grade sidecar\n"
      "  --sidecar btgrade|xmp|both     Sidecar family for --write-grade (default btgrade)\n"
      "  --ai-mask skin|subject|...     AI mask (text:<prompt>, point:x,y, box:.., exemplar:..)\n"
      "  --ai-mask-out <png>            Export the AI mask matte\n"
      "  --ai-mask-overlay <jpg|png>    Export a mask overlay preview\n"
      "  --ai-raw-denoise [str] --ai-denoise [str] --ai-detail --ai-upscale 2|4\n"
      "  --auto-lens                    Neural optics correction\n"
      "  --icc-type SRGB|DISPLAYP3|ADOBERGB|REC2020|LIN_REC2020 --icc-intent ...\n"
      "  --soft-proof srgb|display-p3|adobe-rgb|rec2020|/path.icc   ColorSync ICC soft-proof render\n"
      "  --gamut-warning                Out-of-gamut magenta/cyan overlay on the soft-proof\n"
      "  --bpp 8|16 --quality F --out-ext jpg|png|tif\n"
      "  --ai-cache-mb N                Warm-AI CoreML residency budget in MiB (default 2048, 0 = no budget)\n"
      "  --ai-idle-sec N                evict a resident CoreML model idle for N s (default 600, 0 = never)\n"
      "  --overwrite --verbose/-d --no-grade-autoload --p3 --hdr-gainmap\n"
      "\n"
      "Combined validation: render <in> <grade> <out> --validate --log-json validates the\n"
      "grade pre-Metal (exit 3, no output on failure) and renders with a strict JSON log.\n"
      "\n"
      "Help topics: blazingtable render --help grade | sidecar | icc-type | icc-intent\n"
      "\n"
      "Exit codes: 0 success | 1 IO/render failure | 2 usage | 3 grade rejected | 4 model missing\n");
}

void print_cull_usage(FILE* out) {
  std::fprintf(
      out,
      "blazingtable cull — offline parallel ANE + Metal shoot culling\n"
      "\n"
      "Usage: blazingtable cull <dir|file...> [flags]\n"
      "\n"
      "Scores every supported image for eye openness, focus, luminance and\n"
      "white-balance neutrality, runs the deterministic P21 cull policy and prints\n"
      "the report as JSON on stdout. Sources are strictly read-only.\n"
      "\n"
      "Flags:\n"
      "  --json                          Report on stdout (always the default)\n"
      "  --strictness lenient|moderate|strict|extreme   Pick/reject thresholds (default moderate)\n"
      "  --cull-to-target <10..60>       Non-destructive pick a percentage of the shoot\n"
      "  --sidecar btgrade|xmp|both      Which sidecar family to write (default btgrade: none)\n"
      "  --write-sidecars <dir>          Explicit output dir for cull .xmp sidecars (never the source dir)\n"
      "  --decisional                    Ask the decision backend (hs-decide-1-flash MLX Q8 by\n"
      "                                  default); exit 4 + [MODEL_NOT_INSTALLED] if local weights are absent\n"
      "  --require-model                 Same as --decisional, never falls back to telemetry-only\n"
      "  --fast                          384 px long side for the decisional request (default 512)\n"
      "  --crop-suggest                  Add deterministic 3-5 crop candidates per frame\n"
      "  --auto-triggers                 Add the smart-pipeline auto-trigger plan per frame\n"
      "  --style-suggest                 Add the 8 curated styles and the style choice question\n"
      "  --help, -h                      This text\n"
      "\n"
      "Env: BLAZINGTABLE_CULL_SERIAL=1 pins the serial staging (benchmark A/B only);\n"
      "BLAZINGTABLE_DECIDE_MODEL_DIR / BLAZINGTABLE_DECIDE_PYTHON name the local helper.\n"
      "BLAZINGTABLE_DECIDE_BACKEND=local|jev_http (alias jev) picks the decisional transport;\n"
      "jev_http needs BLAZINGTABLE_DECIDE_ENDPOINT (http:// or https://) and sends one\n"
      "TypeSafe Jev POST /v1/decisions per frame, with BLAZINGTABLE_DECIDE_API_KEY as a\n"
      "bearer token and BLAZINGTABLE_DECIDE_MODEL as the remote model id (default jev-latest).\n"
      "\n"
      "Exit codes: 0 success | 1 failure | 2 usage | 4 decisional model or runtime missing.\n");
}

namespace {

bt::CullTelemetryInput telemetry_input_from(const bt::CullResult& r) {
  bt::CullTelemetryInput in;
  in.path = r.path;
  in.timestamp_sec = r.timestamp_sec;
  in.dhash_64 = r.dhash_64;
  in.has_dhash = r.has_dhash;
  in.raw_sharpness = r.raw_sharpness;
  in.focus_sharpness = r.focus_sharpness;
  in.face_count = r.face_count;
  in.eyes_open = r.eyes_open;
  in.eye_closed_confidence = r.eye_closed_confidence;
  in.mean_luma = r.mean_luma;
  in.clip_hi_pct = r.clip_hi_pct;
  in.clip_lo_pct = r.clip_lo_pct;
  in.iso = r.iso;
  in.has_subject_box = r.has_subject_box;
  for (int k = 0; k < 4; ++k) in.subject_box[k] = r.subject_box[k];
  return in;
}

/// P29: the compact deterministic state packet the decisional helper reads. Telemetry
/// only — every number comes from scene_intel, never from a guess. The packet drops the
/// provenance prose and the third decimal and keeps the thumbnail box, which the model
/// ties to its noise cue (dropping it drifts noisy by +0.03 in a 32-frame A/B), plus the
/// frame id "frame-0": the helper rejects an image asset no text names.
///
/// P32-2: raw_sharpness, focus_sharpness, mean_luma and iso are withheld on purpose. They
/// are uncalibrated proxies on a scale the VLM cannot verify against the pixels, and the
/// policy already blends 0.20 * telemetry on its own, so sending them anchors the model
/// against its own vision (d1-2B keeper 4.33 / blur 0.76 with them, 5.26 / 0.37 without).
std::string decisional_state_json(const bt::CullResult& r, const std::string& frame_id) {
  std::ostringstream os;
  os << std::fixed << std::setprecision(2);
  os << "{\"frame\":\"" << bt::json_escape(frame_id) << "\""
     << ",\"thumb_w\":" << r.thumb_w
     << ",\"thumb_h\":" << r.thumb_h
     << ",\"face_count\":" << r.face_count
     << ",\"eyes_open\":" << (r.eyes_open ? "true" : "false")
     << ",\"eye_closed_confidence\":" << r.eye_closed_confidence
     << ",\"highlight_clip_pct\":" << r.clip_hi_pct
     << ",\"shadow_clip_pct\":" << r.clip_lo_pct
     << "}";
  return os.str();
}

/// P21: a downscaled JPEG of the frame as base64, the image slot the decisional
/// helper judges. Empty means the frame could not be re-encoded.
std::string jpeg_thumb_base64(const std::string& path, uint32_t long_side,
                             uint32_t* out_long_side = nullptr) {
  std::string out;
  if (out_long_side) *out_long_side = 0;
#if defined(__APPLE__)
  @autoreleasepool {
    NSURL* url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:path.c_str()]];
    CGImageSourceRef src = CGImageSourceCreateWithURL((__bridge CFURLRef)url, nullptr);
    if (!src) return out;
    NSDictionary* opts = @{
      (id)kCGImageSourceCreateThumbnailFromImageAlways : @YES,
      (id)kCGImageSourceThumbnailMaxPixelSize : @(long_side),
      (id)kCGImageSourceCreateThumbnailWithTransform : @YES,
    };
    CGImageRef img = CGImageSourceCreateThumbnailAtIndex(src, 0, (__bridge CFDictionaryRef)opts);
    CFRelease(src);
    if (!img) return out;
    if (out_long_side) {
      *out_long_side = std::max(uint32_t(CGImageGetWidth(img)), uint32_t(CGImageGetHeight(img)));
    }
    NSMutableData* data = [NSMutableData data];
    CGImageDestinationRef dest =
        CGImageDestinationCreateWithData((__bridge CFMutableDataRef)data, CFSTR("public.jpeg"), 1, nullptr);
    if (dest) {
      NSDictionary* jopts = @{ (id)kCGImageDestinationLossyCompressionQuality : @0.72 };
      CGImageDestinationAddImage(dest, img, (__bridge CFDictionaryRef)jopts);
      if (CGImageDestinationFinalize(dest)) {
        // SAFETY: base64EncodedStringWithOptions may return nil, and UTF8String may
        // SAFETY: yield nullptr; never construct std::string from a null pointer.
        NSString* b64 = [(NSData*)data base64EncodedStringWithOptions:0];
        const char* utf8 = b64 ? [b64 UTF8String] : nullptr;
        if (utf8) out = std::string(utf8);
      }
      CFRelease(dest);
    }
    CGImageRelease(img);
  }
#else
  // WHY: No portable JPEG re-encoder for the cull image slot on this host yet, and a
  // WHY: zero-filled or downscaled placeholder would be pixels the model never saw. Fail
  // WHY: loud with a typed code and hand back no image slot at all.
  (void)long_side;
  std::fprintf(stderr,
               "error[THUMBNAIL_BACKEND_UNAVAILABLE]: cull --decisional needs the Apple "
               "ImageIO thumbnail path for '%s'; no image slot was produced\n",
               path.c_str());
#endif
  return out;
}

float clamp01_f(float v) { return std::isfinite(v) ? std::clamp(v, 0.0f, 1.0f) : 0.0f; }

bt::DecisionalCullScores scores_from_log(const bt::DecisionLog& log) {
  bt::DecisionalCullScores s;
  s.present = true;
  s.has_decision_meta = true;
  s.model_commit = log.checkpoint_commit;
  s.latency_ms = log.latency_ms;
  for (const auto& a : log.answers) {
    if (a.question_id == "blur") s.blur_noul = clamp01_f(float(a.noul));
    else if (a.question_id == "underexposed") s.under_noul = clamp01_f(float(a.noul));
    else if (a.question_id == "highlights_clipped") s.hiclip_noul = clamp01_f(float(a.noul));
    else if (a.question_id == "noisy") s.denoise_noul = clamp01_f(float(a.noul));
    else if (a.question_id == "keeper") {
      // WHY: helper levels are 0..9; the report and the policy speak 1..10.
      const double level = std::isfinite(a.score) ? std::clamp(a.score, 0.0, 9.0) : 0.0;
      s.keeper_score_1_10 = float(level + 1.0);
      s.choice_confidence = clamp01_f(float(a.confidence));
    }
  }
  return s;
}

std::string crop_candidates_json(const bt::CullResult& r) {
  bt::CropCandidateRequest creq;
  creq.image_w = int(r.thumb_w);
  creq.image_h = int(r.thumb_h);
  creq.horizon_angle_deg = r.horizon_angle_deg;
  if (r.has_subject_box) {
    creq.has_subject_box = true;
    for (int k = 0; k < 4; ++k) creq.subject_box[k] = r.subject_box[k];
    if (r.face_count > 0) {
      creq.face_boxes.push_back({r.subject_box[0], r.subject_box[1], r.subject_box[2], r.subject_box[3]});
    }
  }
  const std::vector<bt::CropCandidate> cands = bt::generate_crop_candidates(creq);
  if (cands.empty()) return std::string();
  std::ostringstream os;
  os << std::fixed << std::setprecision(4);
  os << "[";
  for (size_t i = 0; i < cands.size(); ++i) {
    const bt::CropCandidate& c = cands[i];
    if (i) os << ",";
    os << "{\"id\":\"" << bt::json_escape(c.id) << "\""
       << ",\"label\":\"" << bt::json_escape(c.label) << "\""
       << ",\"rect\":[" << c.rect.x0 << "," << c.rect.y0 << "," << c.rect.x1 << "," << c.rect.y1 << "]"
       << ",\"aspect\":\"" << bt::json_escape(c.aspect) << "\""
       << ",\"aspect_ratio\":" << c.aspect_ratio
       << ",\"safe_margin_score\":" << c.safe_margin_score
       << ",\"horizon_straightened\":" << (c.horizon_straightened ? "true" : "false")
       << ",\"applied_angle_deg\":" << c.applied_angle_deg
       << ",\"rationale\":\"" << bt::json_escape(c.rationale) << "\""
       << ",\"crop_op\":" << (c.crop_op_json.empty() ? std::string("{}") : c.crop_op_json) << "}";
  }
  os << "]";
  return os.str();
}

std::string auto_triggers_json(const bt::CullResult& r, const bt::DecisionalCullScores& d) {
  bt::AutoTriggerInput in;
  in.iso = r.iso;
  in.mean_luma = r.mean_luma;
  in.clip_hi_pct = r.clip_hi_pct;
  in.clip_lo_pct = r.clip_lo_pct;
  in.has_subject_box = r.has_subject_box;
  for (int k = 0; k < 4; ++k) in.subject_box[k] = r.subject_box[k];
  in.horizon_angle_deg = r.horizon_angle_deg;
  in.has_decisional = d.present;
  in.denoise_noul = d.denoise_noul;
  in.hiclip_noul = d.hiclip_noul;
  in.under_noul = d.under_noul;
  in.blur_noul = d.blur_noul;
  const bt::AutoTriggerPlan plan = bt::evaluate_auto_triggers(in);
  std::ostringstream os;
  os << std::fixed << std::setprecision(4);
  os << "{\"ansel_raw_denoise\":" << (plan.ansel_raw_denoise ? "true" : "false")
     << ",\"ansel_raw_denoise_strength\":" << plan.ansel_raw_denoise_strength
     << ",\"highlight_recovery\":" << (plan.highlight_recovery ? "true" : "false")
     << ",\"highlight_recovery_ev\":" << plan.highlight_recovery_ev
     << ",\"subject_lift\":" << (plan.subject_lift ? "true" : "false")
     << ",\"subject_lift_ev\":" << plan.subject_lift_ev
     << ",\"horizon_straighten\":" << (plan.horizon_straighten ? "true" : "false")
     << ",\"horizon_straighten_deg\":" << plan.horizon_straighten_deg
     << ",\"reasons\":[";
  for (size_t i = 0; i < plan.reasons.size(); ++i) {
    if (i) os << ",";
    os << "\"" << bt::json_escape(plan.reasons[i]) << "\"";
  }
  os << "],\"ops\":" << (plan.ops_array_json.empty() ? std::string("[]") : plan.ops_array_json)
     << ",\"edit_spec\":" << (plan.edit_spec_json.empty() ? std::string("{\"ops\":[]}") : plan.edit_spec_json)
     << "}";
  return os.str();
}

std::string style_suggest_json(const bt::CullResult& r) {
  std::ostringstream os;
  os << std::fixed << std::setprecision(3);
  os << "{\"styles\":[";
  const auto& styles = bt::curated_styles();
  for (size_t i = 0; i < styles.size(); ++i) {
    const bt::CuratedStyle& s = styles[i];
    if (i) os << ",";
    os << "{\"slug\":\"" << bt::json_escape(s.slug) << "\""
       << ",\"name\":\"" << bt::json_escape(s.name) << "\""
       << ",\"description\":\"" << bt::json_escape(s.description) << "\""
       << ",\"scene_tags\":[";
    for (size_t k = 0; k < s.scene_tags.size(); ++k) {
      if (k) os << ",";
      os << "\"" << bt::json_escape(s.scene_tags[k]) << "\"";
    }
    os << "],\"match_skin_weight\":" << s.match_skin_weight
       << ",\"match_normalize_temperature\":" << (s.match_normalize_temperature ? "true" : "false") << "}";
  }
  const std::string question = bt::build_style_choice_question_json(r.path, "style");
  os << "],\"question\":" << (question.empty() ? std::string("{}") : question) << "}";
  return os.str();
}

/// P21 Wave 3: the one decisional request for a frame, shared by the serial and the
/// pipelined staging so both ask the helper the exact same question. The requested
/// long side is clamped to the thumbnail the request really carries, so the audit
/// record never names pixels the model never saw.
bool decisional_request_for(const bt::CullResult& r, const std::string& thumb_b64,
                            uint32_t thumb_edge, bool fast_long_side,
                            bt::DecisionRequest& req, std::string& err) {
  const uint32_t edge = thumb_edge > 0 ? thumb_edge : std::max(r.thumb_w, r.thumb_h);
  const uint32_t long_side = std::clamp<uint32_t>(edge, 64u, 2048u);
  // WHY: the helper rejects an image asset no text names, so the state packet
  // WHY: carries the same "frame-0" id the asset slot is registered under.
  bt::DecisionRequestBuilder builder(decisional_state_json(r, "frame-0"));
  builder.add_image_base64("frame-0", thumb_b64);
  builder.set_fast(fast_long_side);
  builder.set_long_side(int(long_side));
  builder.add_noul("blur",
                   "Blurred by camera shake or missed focus? Judge the image itself, not the telemetry.",
                   "crisp focus, sharp detail",
                   "soft, out of focus, or motion blur");
  builder.add_score("keeper", "Rate the photo as a keeper for a client gallery on a 1-10 scale.",
                    {"1 reject", "2 poor", "3 below average", "4 average", "5 decent", "6 good",
                     "7 strong", "8 very good", "9 excellent", "10 keeper"});
  builder.add_noul("underexposed",
                   "Is the photo underexposed by a stop or more (too dark, shadow detail crushed)?");
  builder.add_noul("highlights_clipped", "Highlights clipped beyond recovery?");
  builder.add_noul("noisy", "Visibly noisy or grainy from high ISO?");
  if (!builder.ok() || !builder.build(req, err)) {
    if (!builder.error().empty()) err = builder.error();
    return false;
  }
  return true;
}

/// P29-B: the additive `decision_backend` block that names the transport which actually
/// answered this cull. It is spliced right after the report's opening brace, so every
/// legacy cull --json key keeps its exact name, order and value while a caller can tell
/// the local MLX helper from a remote TypeSafe Jev endpoint without guessing.
std::string with_decision_backend_json(const std::string& report, const std::string& backend,
                                       const std::string& model_id, double model_start_ms,
                                       const std::string& decision_mode) {
  if (report.size() < 3 || report[0] != '{') return report;
  const double started = std::isfinite(model_start_ms) ? std::max(0.0, model_start_ms) : 0.0;
  std::ostringstream frag;
  frag << std::fixed << std::setprecision(3);
  frag << "  \"decision_backend\": {\"backend\": \"" << bt::json_escape(backend) << "\""
       << ", \"model_id\": \"" << bt::json_escape(model_id) << "\""
       << ", \"model_start_ms\": " << started
       << ", \"decision_mode\": \"" << bt::json_escape(decision_mode) << "\"},\n";
  const size_t nl = report.find('\n');
  const size_t at = nl == std::string::npos ? 1 : nl + 1;
  return report.substr(0, at) + frag.str() + report.substr(at);
}

/// P21 Wave 3: one frame handed from the decode/Vision workers to the MLX consumer.
/// The state packet carries no burst_id (burst grouping needs every frame's
/// timestamp), so a frame can be judged before the burst pass has run.
struct ReadyFrame {
  bt::CullResult result;
  std::string thumb_b64;
  uint32_t thumb_edge = 0;
};

/// P21 Wave 3: bounded hand-off between the decode/Vision workers and the single MLX
/// consumer. Bounded so a slow model cannot pile the whole shoot up in resident
/// thumbnails; cancel() unblocks both sides when the model fails, so no thread hangs.
class ReadyQueue {
 public:
  explicit ReadyQueue(size_t capacity) : capacity_(capacity == 0 ? 1 : capacity) {}

  void push(ReadyFrame frame) {
    std::unique_lock<std::mutex> lock(mutex_);
    cv_.wait(lock, [&] { return cancelled_ || items_.size() < capacity_; });
    if (cancelled_) return;
    items_.push_back(std::move(frame));
    cv_.notify_all();
  }

  /// The next ready frame, or false once the producers finished or were cancelled.
  bool pop(ReadyFrame& out) {
    std::unique_lock<std::mutex> lock(mutex_);
    cv_.wait(lock, [&] { return cancelled_ || done_ || !items_.empty(); });
    if (cancelled_ || items_.empty()) return false;
    out = std::move(items_.front());
    items_.pop_front();
    cv_.notify_all();
    return true;
  }

  void finish() {
    std::lock_guard<std::mutex> lock(mutex_);
    done_ = true;
    cv_.notify_all();
  }

  void cancel() {
    std::lock_guard<std::mutex> lock(mutex_);
    cancelled_ = true;
    done_ = true;
    cv_.notify_all();
  }

 private:
  size_t capacity_;
  std::deque<ReadyFrame> items_;
  std::mutex mutex_;
  std::condition_variable cv_;
  bool done_ = false;
  bool cancelled_ = false;
};

}  // namespace

int run_cull(int argc, char** argv) {
  std::vector<std::string> targets;
  bool json_out = false;
  bt::CullPolicyOptions policy_opts;
  bool decisional = false;
  bool fast_long_side = false;
  bool crop_suggest = false;
  bool auto_triggers = false;
  bool style_suggest = false;
  bt::SidecarMode sidecar_mode = bt::SidecarMode::BtGrade;
  std::string sidecar_out_dir;

  auto usage_err = [](const std::string& code, const std::string& msg) {
    std::fprintf(stderr, "error[%s]: %s\n", code.c_str(), msg.c_str());
    return kExitUsage;
  };

  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "--help" || a == "-h") {
      print_cull_usage(stdout);
      return kExitOk;
    }
    if (a == "--json") {
      json_out = true;
      continue;
    }
    if (a == "--decisional" || a == "--require-model") {
      decisional = true;
      continue;
    }
    if (a == "--fast") {
      fast_long_side = true;
      continue;
    }
    if (a == "--crop-suggest") {
      crop_suggest = true;
      continue;
    }
    if (a == "--auto-triggers") {
      auto_triggers = true;
      continue;
    }
    if (a == "--style-suggest") {
      style_suggest = true;
      continue;
    }
    auto need = [&](std::string& dst) -> bool {
      if (i + 1 >= argc) return false;
      dst = argv[++i];
      return true;
    };
    std::string val;
    if (a == "--strictness") {
      if (!need(val)) return usage_err("MISSING_ARG", "--strictness requires lenient|moderate|strict|extreme");
      if (!bt::parse_cull_strictness(val, policy_opts.strictness)) {
        return usage_err("INVALID_ARG", "--strictness accepts only lenient|moderate|strict|extreme");
      }
      continue;
    }
    if (a == "--cull-to-target") {
      if (!need(val)) return usage_err("MISSING_ARG", "--cull-to-target requires a percent in [10, 60]");
      std::string perr;
      if (!bt::parse_cull_target_pct(val, policy_opts.cull_to_target_pct, perr)) {
        return usage_err("INVALID_ARG",
                         perr.empty() ? std::string("--cull-to-target accepts only 10..60") : perr);
      }
      continue;
    }
    if (a == "--sidecar") {
      if (!need(val)) return usage_err("MISSING_ARG", "--sidecar requires btgrade|xmp|both");
      if (!bt::parse_sidecar_mode(val, sidecar_mode)) {
        return usage_err("INVALID_ARG", "--sidecar accepts only btgrade|xmp|both");
      }
      continue;
    }
    if (a == "--write-sidecars") {
      if (!need(val) || val.empty()) {
        return usage_err("MISSING_ARG", "--write-sidecars requires an output directory");
      }
      sidecar_out_dir = val;
      continue;
    }
    if (!a.empty() && a[0] == '-') {
      std::fprintf(stderr, "blazingtable cull: unknown flag '%s'\n", a.c_str());
      return kExitUsage;
    }
    if (!std::filesystem::exists(a)) {
      std::fprintf(stderr, "error[INPUT_NOT_FOUND]: %s\n", a.c_str());
      return kExitUsage;
    }
    collect_images_from_path(a, targets);
  }
  if (targets.empty()) {
    std::fprintf(stderr, "error[NO_IMAGES]: no supported images found\n");
    return kExitUsage;
  }
  // WHY: cull is read-only on grades, so a sidecar request must name its destination;
  // WHY: a bare --sidecar xmp never drops files beside the camera RAW.
  if (sidecar_mode != bt::SidecarMode::BtGrade && sidecar_out_dir.empty()) {
    return usage_err("MISSING_ARG",
                     "--sidecar xmp|both in cull needs --write-sidecars <dir> (cull never writes into the source folder)");
  }
  if (!sidecar_out_dir.empty() && sidecar_mode == bt::SidecarMode::BtGrade) {
    return usage_err("INVALID_ARG",
                     "cull writes no .btgrade (read-only); combine --write-sidecars with --sidecar xmp|both");
  }

  double cull_ms = 0.0;
  // cull's stdout is always the JSON report, so isolate fd 1 for the whole scan:
  // CoreML / VectorKit diagnostics must never corrupt a machine-readable run.
  StdoutJsonGuard json_guard(true);

  const double t_work0 = now_ms();
  bt::CullPipelineStats pipeline;
  std::vector<bt::CullResult> res;
  std::map<std::string, bt::DecisionalCullScores> scores_by_path;
  std::string decision_backend_kind;
  std::string decision_backend_model;
  const uint32_t decisional_long_side =
      fast_long_side ? uint32_t(bt::DecisionalEngine::kFastLongSide)
                     : uint32_t(bt::DecisionalEngine::kDefaultLongSide);
  // WHY: BLAZINGTABLE_CULL_SERIAL=1 is a benchmark toggle, not a CLI flag: it keeps the
  // WHY: Wave 2 serial staging (telemetry, then model start, then one decode per frame
  // WHY: right before its inference) so an A/B run compares the two pipelines fairly.
  bool cull_serial = false;
  if (const char* s = std::getenv("BLAZINGTABLE_CULL_SERIAL"); s && s[0]) {
    cull_serial = std::string(s) == "1";
  }

  if (!decisional) {
    pipeline.mode = "telemetry_only";
    res = bt::cull_images(targets, cull_ms);
    pipeline.telemetry_ms = cull_ms;
  } else {
    /// P29-B: one pluggable decision backend (P28-A) serves both transports — the local
    /// hs-decide-1-flash MLX Q8 helper (the default, unchanged) and any BYOK TypeSafe Jev
    /// POST /v1/decisions endpoint (BLAZINGTABLE_DECIDE_BACKEND=jev_http, alias "jev").
    /// The factory validates the env BEFORE the first frame is decoded, so a bad backend
    /// name, a non-http(s) endpoint, a banned model or a malformed API key fails loud and
    /// fast, and a rejected config never falls through to the local helper.
    const bt::DecisionBackendConfig backend_cfg = bt::decision_backend_config_from_env();
    std::string factory_err;
    std::unique_ptr<bt::DecisionBackend> backend =
        bt::make_decision_backend(backend_cfg, factory_err);
    if (backend == nullptr) {
      const std::string bad = factory_err.empty()
                                  ? std::string("the decision backend could not be created")
                                  : factory_err;
      json_guard.write_json("{\"ok\":false,\"code\":\"BAD_REQUEST\",\"error\":\"" +
                            bt::json_escape(bad) + "\"}\n");
      json_guard.restore();
      std::fprintf(stderr, "error[BAD_REQUEST]: %s\n", bad.c_str());
      return kExitUsage;
    }
    decision_backend_kind = backend->backend_kind();
    decision_backend_model = backend->model_id();
    const bool local_helper = decision_backend_kind == bt::kDecisionBackendLocal;
    /// WHY: the local helper's cold load/quantize is measured apart from the infer
    /// WHY: round-trips and must fail before the first decode, so the CLI starts the very
    /// WHY: DecisionalEngine the LocalHelperDecisionBackend wraps. jev_http holds no local
    /// WHY: weights, so it is never started and pipeline.model_start_ms stays 0.0.
    bt::DecisionalEngine* local_engine = nullptr;
    if (local_helper) {
      if (auto* local = dynamic_cast<bt::LocalHelperDecisionBackend*>(backend.get())) {
        local_engine = &local->engine();
      }
    }
    /// WHY: a remote endpoint failure is data for the caller, so it reaches stdout as pure
    /// WHY: JSON through StdoutJsonGuard (never a half-written report); the local helper
    /// WHY: keeps its historical stderr-only fail-loud path and its exit codes.
    auto decisional_fail = [&](const bt::DecisionOutcome& outcome) {
      const std::string code =
          outcome.code.empty() ? std::string("DECISION_FAILED") : outcome.code;
      const std::string detail =
          outcome.err.empty() ? std::string("the decision backend gave no answer") : outcome.err;
      if (!local_helper) {
        json_guard.write_json("{\"ok\":false,\"code\":\"" + bt::json_escape(code) +
                              "\",\"error\":\"" + bt::json_escape(detail) + "\"}\n");
        json_guard.restore();
      }
      std::fprintf(stderr, "error[%s]: %s\n", code.c_str(), detail.c_str());
      return code == "MODEL_NOT_INSTALLED" ? int(kExitBackendUnavailable) : int(kExitFailure);
    };

    bt::DecisionalEngine::Config cfg;
    if (const char* md = std::getenv("BLAZINGTABLE_DECIDE_MODEL_DIR"); md && md[0]) cfg.model_dir = md;

    if (cull_serial) {
      pipeline.mode = "serial";
      res = bt::cull_images(targets, cull_ms);
      pipeline.telemetry_ms = cull_ms;
      if (local_engine != nullptr) {
        std::string serr;
        const double t_start = now_ms();
        if (!local_engine->start(cfg, serr)) {
          std::fprintf(stderr, "error[MODEL_NOT_INSTALLED]: %s\n", serr.c_str());
          return kExitBackendUnavailable;
        }
        pipeline.model_start_ms = now_ms() - t_start;
      }
      for (size_t i = 0; i < res.size(); ++i) {
        const bt::CullResult& r = res[i];
        if (!r.ok) continue;
        uint32_t thumb_edge = 0;
        const std::string b64 = jpeg_thumb_base64(r.path, decisional_long_side, &thumb_edge);
        if (b64.empty()) continue;
        bt::DecisionRequest req;
        std::string berr;
        if (!decisional_request_for(r, b64, thumb_edge, fast_long_side, req, berr)) {
          if (local_engine != nullptr) local_engine->stop();
          std::fprintf(stderr, "error[DECISION_FAILED]: %s\n", berr.c_str());
          return kExitFailure;
        }
        bt::DecisionOutcome outcome;
        const double t_infer = now_ms();
        const bool inferred = backend->infer(req, outcome);
        pipeline.infer_total_ms += now_ms() - t_infer;
        if (!inferred) {
          if (local_engine != nullptr) local_engine->stop();
          return decisional_fail(outcome);
        }
        scores_by_path[r.path] = scores_from_log(outcome.log);
      }
      if (local_engine != nullptr) local_engine->stop();
    } else {
      pipeline.mode = "pipelined";
      /// P21 Wave 3: the cold hs-decide-1-flash load/quantize must not sit behind the
      /// RAW decode phase, so the helper spawns on its own thread while the frames are
      /// decoded and measured on the Vision workers; the consumer then judges each
      /// frame the moment it lands, overlapped with the remaining decodes. A remote
      /// jev_http endpoint has no local cold start, so the frames pipeline straight
      /// into its POST round-trip and pipeline.model_start_ms honestly stays 0.0.
      std::string start_err;
      std::atomic<bool> start_ok{true};
      std::thread starter;
      if (local_engine != nullptr) {
        start_ok.store(false);
        starter = std::thread([local_engine, &cfg, &start_err, &start_ok, &pipeline] {
          const double t_start = now_ms();
          start_ok.store(local_engine->start(cfg, start_err));
          pipeline.model_start_ms = now_ms() - t_start;
        });
      }

      ReadyQueue queue(2);
      std::thread producer([&] {
        bt::CullStreamOptions opts;
        opts.thumb_long_side = decisional_long_side;
        opts.on_ready = [&queue](size_t, const bt::CullResult& r, std::string b64, uint32_t edge) {
          queue.push(ReadyFrame{r, std::move(b64), edge});
        };
        res = bt::cull_images_streaming(targets, opts, cull_ms);
        queue.finish();
      });

      if (starter.joinable()) starter.join();
      if (!start_ok.load()) {
        // WHY: the decode workers must be released before the error path returns, so
        // WHY: the queue is cancelled and the producer joined -- never a hung thread.
        queue.cancel();
        producer.join();
        std::fprintf(stderr, "error[MODEL_NOT_INSTALLED]: %s\n", start_err.c_str());
        return kExitBackendUnavailable;
      }

      ReadyFrame frame;
      while (queue.pop(frame)) {
        const bt::CullResult& r = frame.result;
        if (!r.ok || frame.thumb_b64.empty()) continue;
        bt::DecisionRequest req;
        std::string berr;
        if (!decisional_request_for(r, frame.thumb_b64, frame.thumb_edge, fast_long_side, req,
                                    berr)) {
          queue.cancel();
          producer.join();
          if (local_engine != nullptr) local_engine->stop();
          std::fprintf(stderr, "error[DECISION_FAILED]: %s\n", berr.c_str());
          return kExitFailure;
        }
        bt::DecisionOutcome outcome;
        const double t_infer = now_ms();
        const bool inferred = backend->infer(req, outcome);
        pipeline.infer_total_ms += now_ms() - t_infer;
        if (!inferred) {
          queue.cancel();
          producer.join();
          if (local_engine != nullptr) local_engine->stop();
          return decisional_fail(outcome);
        }
        scores_by_path[r.path] = scores_from_log(outcome.log);
      }
      producer.join();
      pipeline.telemetry_ms = cull_ms;
      if (local_engine != nullptr) local_engine->stop();
    }
  }

  // WHY: the results are ranked by cull_score, so a score is looked up by path and
  // WHY: never by the order a frame happened to finish in.
  std::vector<bt::DecisionalCullScores> scores(res.size());
  for (size_t i = 0; i < res.size(); ++i) {
    auto it = scores_by_path.find(res[i].path);
    if (it != scores_by_path.end()) scores[i] = it->second;
  }

  std::vector<bt::CullTelemetryInput> frames;
  frames.reserve(res.size());
  for (const auto& r : res) frames.push_back(telemetry_input_from(r));

  const std::vector<bt::CullDecisionOutput> decisions =
      bt::evaluate_cull_policy(frames, scores, policy_opts);

  std::map<std::string, bt::CullFrameExtras> extras;
  for (size_t i = 0; i < res.size(); ++i) {
    const bt::DecisionalCullScores& d = scores[i];
    bt::CullFrameExtras ex;
    ex.has_decisional = d.present;
    ex.keeper_score_1_10 = d.keeper_score_1_10;
    ex.blur_noul = d.blur_noul;
    ex.under_noul = d.under_noul;
    ex.hiclip_noul = d.hiclip_noul;
    ex.denoise_noul = d.denoise_noul;
    if (res[i].ok && crop_suggest) ex.crop_candidates_json = crop_candidates_json(res[i]);
    if (res[i].ok && auto_triggers) ex.auto_triggers_json = auto_triggers_json(res[i], d);
    if (res[i].ok && style_suggest) ex.style_suggest_json = style_suggest_json(res[i]);
    if (d.present || !ex.crop_candidates_json.empty() || !ex.auto_triggers_json.empty() ||
        !ex.style_suggest_json.empty()) {
      extras.emplace(res[i].path, std::move(ex));
    }
  }

  bool sidecars_written = false;
  std::string sidecar_err;
  if (!sidecar_out_dir.empty()) {
    std::error_code ec;
    std::filesystem::create_directories(sidecar_out_dir, ec);
    if (ec) {
      sidecar_err =
          bt::format_xmp_error("XMP_WRITE_FAILED", ec.message() + " (" + sidecar_out_dir + ")");
    }
    // WHY: every .xmp is validated and its output path resolved before the first write,
    // WHY: so a validation failure never leaves a half-written output directory.
    std::vector<std::pair<std::string, bt::XmpSidecarData>> sidecar_plan;
    std::set<std::string> taken_names;
    const std::filesystem::path out_root(sidecar_out_dir);
    for (size_t i = 0; i < res.size() && sidecar_err.empty(); ++i) {
      const bt::CullDecisionOutput& d = decisions[i];
      bt::XmpSidecarData xmp;
      // WHY: cull policy marks a reject "Red" with a 1|2 star rating, but the XMP
      // WHY: contract keeps a rejected frame at zero stars (written as xmp:Rating="-1").
      xmp.rating = (d.flag == "reject")
                       ? 0
                       : std::clamp(d.star_rating, bt::kXmpRatingMin, bt::kXmpRatingMax);
      xmp.label = d.color_label;
      xmp.pick_flag = d.flag == "pick" ? "pick" : (d.flag == "reject" ? "reject" : "unflagged");
      xmp.keywords = d.reasons;
      std::string verr;
      if (!bt::validate_xmp_data(xmp, verr)) {
        sidecar_err = bt::format_xmp_error("XMP_WRITE_FAILED", res[i].path + ": " + verr);
        break;
      }
      // EXT: `<filename>.xmp` matches batch --sidecar xmp, never `<stem>.xmp`.
      const std::string out_name =
          std::filesystem::path(res[i].path).filename().string() + bt::kXmpSidecarExtension;
      std::string name_key = out_name;
      std::transform(name_key.begin(), name_key.end(), name_key.begin(),
                     [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
      if (!taken_names.insert(name_key).second) {
        sidecar_err = bt::format_xmp_error(
            "XMP_WRITE_FAILED",
            "duplicate sidecar filename \"" + out_name + "\" in " + sidecar_out_dir);
        break;
      }
      sidecar_plan.emplace_back((out_root / out_name).string(), std::move(xmp));
    }
    if (sidecar_err.empty()) {
      for (const auto& entry : sidecar_plan) {
        std::string werr;
        if (!bt::write_xmp_file(entry.first, entry.second, werr)) {
          sidecar_err = werr;
          break;
        }
        sidecars_written = true;
      }
    }
  }

  pipeline.wall_ms = now_ms() - t_work0;
  if (!sidecar_err.empty()) {
    // WHY: a failed sidecar write must never report "ok": true on stdout.
    json_guard.write_json("{\"ok\":false,\"code\":\"XMP_WRITE_FAILED\",\"error\":\"" +
                          bt::json_escape(sidecar_err) + "\"}\n");
    json_guard.restore();
    std::fprintf(stderr, "error[XMP_WRITE_FAILED]: %s\n", sidecar_err.c_str());
    return kExitFailure;
  }
  std::string report =
      bt::format_cull_report_json(res, cull_ms, decisions, policy_opts, extras, &pipeline);
  if (decisional) {
    /// P29-B: the report names the transport that really answered, with the same mode the
    /// policy assigned per decision, so a jev_http run can never read as the local helper.
    int hybrid_decisions = 0;
    for (const auto& d : decisions) {
      if (d.decision_mode == "hybrid_decisional") ++hybrid_decisions;
    }
    const std::string decision_mode =
        hybrid_decisions == 0
            ? std::string("telemetry_only")
            : (hybrid_decisions == static_cast<int>(decisions.size())
                   ? std::string("hybrid_decisional")
                   : std::string("mixed_decisional"));
    report = with_decision_backend_json(report, decision_backend_kind, decision_backend_model,
                                        pipeline.model_start_ms, decision_mode);
  }
  json_guard.write_json(report);
  json_guard.restore();
  if (!json_out) {
    std::fprintf(stderr, "culled %zu image(s) in %.1f ms (%s%s)\n", targets.size(), cull_ms,
                 bt::cull_strictness_name(policy_opts.strictness),
                 sidecars_written ? ", .xmp sidecars written" : "");
  }
  return kExitOk;
}

int run_list_ai_models(int argc, char** argv) {
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "--help" || a == "-h") {
      std::printf("blazingtable list-ai-models — canonical v0.9.0 CoreML models and installation state\n");
      return kExitOk;
    }
  }
  std::cout << bt::format_models_list_json();
  return kExitOk;
}

// `schema` publishes the ONE op catalog, the declarative edit-spec contract, the
// .btgrade document envelope and the mask contract. No second binary and no
// second file publishes a copy of any of these.
int run_schema(int argc, char** argv) {
  std::string which = "all";
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "--help" || a == "-h") {
      std::printf(
          "blazingtable schema — publish the native contracts\n"
          "\n"
          "Usage: blazingtable schema [edit-spec|grade|masks|ops|all]\n"
          "\n"
          "  edit-spec  declarative --edit-json / .btgrade `ops` contract\n"
          "  grade      .btgrade document envelope\n"
          "  masks      mask + blend JSON contract\n"
          "  ops        native module catalog (ops, params, defaults, ranges)\n"
          "  all        every contract in one JSON object (default)\n");
      return kExitOk;
    }
    if (a == "--json" || a == "--schema") continue;  // the output is JSON by default
    if (!a.empty() && a[0] == '-') {
      std::fprintf(stderr, "blazingtable schema: unknown flag '%s'\n", a.c_str());
      return kExitUsage;
    }
    which = a;
  }
  if (which == "edit-spec" || which == "edit_spec" || which == "editspec") {
    std::cout << bt::get_edit_spec_schema();
  } else if (which == "grade" || which == "btgrade") {
    std::cout << bt::get_btgrade_schema();
  } else if (which == "masks" || which == "mask") {
    std::cout << bt::engine_mask_schema_json();
  } else if (which == "ops" || which == "catalog") {
    std::cout << bt::engine_op_catalog_json();
  } else if (which == "all") {
    std::cout << "{\"edit_spec\":" << bt::get_edit_spec_schema()
              << ",\"grade\":" << bt::get_btgrade_schema()
              << ",\"masks\":" << bt::engine_mask_schema_json()
              << ",\"ops\":" << bt::engine_op_catalog_json() << "}\n";
  } else {
    std::fprintf(stderr, "blazingtable schema: unknown contract '%s'\n", which.c_str());
    return kExitUsage;
  }
  return kExitOk;
}

namespace {

// `docs` emits an agent brief GENERATED from the live catalog, so documentation
// can never drift from the engine. `--skill` adds the skill frontmatter an agent
// harness expects; `--reference <name>` emits one contract as JSON.
std::string docs_agent_brief() {
  std::ostringstream os;
  os << "# blazingtable " << BLAZINGTABLE_VERSION << "\n"
     << "\n"
     << "One binary: `blazingtable`. One authoritative sidecar: `.btgrade`. One module\n"
     << "catalog: `blazingtable schema ops`. `--sidecar btgrade|xmp|both` adds an\n"
     << "optional portable `.xmp` interoperability subset (rating, label, keywords,\n"
     << "crs:Exposure2012 / WhiteBalance / Temperature / Tint / crop) that never\n"
     << "replaces `.btgrade` and never encodes the op array. There is no second CLI,\n"
     << "no second skill and no foreign sidecar format.\n"
     << "\n"
     << "## Render\n"
     << "\n"
     << "```\n"
     << "blazingtable render <input> [<grade.btgrade>] <output> [flags]\n"
     << "blazingtable render --edit-json <spec.json> <input> <output>   # unsaved draft\n"
     << "blazingtable render --write-grade <out.btgrade> <input> <output>\n"
     << "blazingtable render --dump-grade-json <in.btgrade>\n"
     << "blazingtable render --validate <spec.json|in.btgrade>\n"
     << "```\n"
     << "\n"
     << "`<input>.btgrade` is auto-loaded when present. Grades are validated BEFORE\n"
     << "Metal initialises, so a bad sidecar fails in microseconds with exit code 3\n"
     << "and a `GRADE_*` diagnostic, never with a half-rendered image.\n"
     << "\n"
     << "## Contracts\n"
     << "\n"
     << "```\n"
     << "blazingtable schema edit-spec   # declarative ops accepted by --edit-json / .btgrade\n"
     << "blazingtable schema grade       # .btgrade document envelope\n"
     << "blazingtable schema masks       # mask + blend JSON\n"
     << "blazingtable schema ops         # every op, param, default, range\n"
     << "```\n"
     << "\n"
     << "## Batch, agent, cull, models, bench\n"
     << "\n"
     << "```\n"
     << "blazingtable batch <input...> <output_dir> [flags]\n"
     << "blazingtable agent --rpc '<json>'      # one JSON-RPC 2.0 call\n"
     << "blazingtable agent --serve            # warm session / streaming JSON-RPC\n"
     << "blazingtable agent --describe         # method + field catalogue\n"
     << "blazingtable cull <dir|file...>       # eye/focus/EV/WB ranking\n"
     << "  [--strictness lenient|moderate|strict|extreme] [--cull-to-target 10..60]\n"
     << "  [--decisional|--require-model] [--fast] [--crop-suggest] [--auto-triggers]\n"
     << "  [--style-suggest] [--sidecar btgrade|xmp|both --write-sidecars <dir>]\n"
     << "blazingtable match --source F --reference R [--style <slug>]  # inverse grade\n"
     << "blazingtable match --list-styles      # the 8 curated parametric styles\n"
     << "blazingtable models list|verify|install # CoreML model manager (fail-loud exit 4)\n"
     << "blazingtable bench                   # roofline + export benchmark\n"
     << "```\n"
     << "\n"
     << "## Operations\n"
     << "\n";
  for (const auto& op : bt::engine_op_catalog()) {
    os << "- `" << op.op << "`";
    if (!op.params.empty()) {
      os << " — ";
      bool first = true;
      for (const auto& ps : op.params) {
        if (!first) os << ", ";
        first = false;
        os << "`" << ps.key << "`";
      }
    }
    os << "\n";
  }
  return os.str();
}

}  // namespace

void append_state_ai_mask_specs(const bt::PipeState& st, std::vector<bt::AiMaskSpec>& out) {
  auto push_if = [&](const bt::AiMaskSpec& m) {
    if (m.enabled) out.push_back(m);
  };
  if (st.ane.mask.enabled) {
    out.push_back(st.ane.mask);
  } else if (st.ane.enabled && st.ane.ai_subject_mask) {
    bt::AiMaskSpec sub;
    sub.enabled = true;
    sub.mode = "subject";
    out.push_back(std::move(sub));
  }
  if (st.exposure_instances.empty()) {
    push_if(st.exposure.mask.ai);
  } else {
    for (const auto& ep : st.exposure_instances) push_if(ep.mask.ai);
  }
  if (st.colorbalancergb_instances.empty()) {
    push_if(st.colorbalancergb.mask.ai);
  } else {
    for (const auto& cb : st.colorbalancergb_instances) push_if(cb.mask.ai);
  }
  if (st.toneequal_instances.empty()) {
    push_if(st.toneequal.mask.ai);
  } else {
    for (const auto& te : st.toneequal_instances) push_if(te.mask.ai);
  }
  push_if(st.diffuse.mask.ai);
  push_if(st.channelmixerrgb.mask.ai);
  push_if(st.colorequal.mask.ai);
  push_if(st.lut3d.mask.ai);
}

AiPrewarmPlan plan_ai_prewarm(const bt::PipeState& st) {
  AiPrewarmPlan plan;
  const auto& ane = st.ane;
  plan.ansel = ane.raw_denoise.enabled && ane.raw_denoise.strength > 1e-6f &&
               ane.raw_denoise.blend > 1e-6f;
  plan.scunet = ane.rgb_denoise.enabled && ane.rgb_denoise.strength > 1e-6f;
  if (ane.upscale.enabled) {
    if (ane.upscale.scale == 2u) plan.sr_2x = true;
    else if (ane.upscale.scale == 4u) plan.sr_4x = true;
  }
  append_state_ai_mask_specs(st, plan.masks);
  return plan;
}

void run_ai_prewarm(const AiPrewarmPlan& plan) {
  if (plan.empty()) return;
  if (plan.ansel) (void)bt::NeuralDenoiseSrEngine::prewarm_model("ansel_raw_denoise", "ai_raw_denoise");
  if (plan.scunet) (void)bt::NeuralDenoiseSrEngine::prewarm_model("scunet_rgb_denoise", "ai_denoise");
  if (plan.sr_2x) {
    (void)bt::NeuralDenoiseSrEngine::prewarm_model("realplksr_2x", "ai_upscale");
  }
  if (plan.sr_4x) {
    (void)bt::NeuralDenoiseSrEngine::prewarm_model("realplksr_4x", "ai_upscale");
  }
#if defined(__OBJC__)
  // WHY: ane_engine.h exposes bt::AneEngine to Objective-C++ TUs only: it owns an id<MTLDevice>
  // WHY: and the CoreML SAM 3.1 / BiRefNet residency. A pure C++20 TU has no such engine, and on
  // WHY: a CoreML-free host the mask stage itself fails loud with [MODEL_NOT_INSTALLED].
  if (!plan.masks.empty()) (void)bt::AneEngine::prewarm_for_specs(plan.masks);
#endif
}

int run_docs(int argc, char** argv) {
  bool skill = false;
  std::string reference;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "--help" || a == "-h") {
      std::printf(
          "blazingtable docs — engine-generated agent documentation\n"
          "\n"
          "Usage: blazingtable docs [--skill] [--reference <name>]\n"
          "\n"
          "  --skill              prepend the agent-skill frontmatter\n"
          "  --reference NAME     emit one reference contract as JSON\n"
          "                       (edit-spec | grade | masks | ops)\n");
      return kExitOk;
    }
    if (a == "--skill") {
      skill = true;
      continue;
    }
    if (a == "--reference") {
      if (i + 1 >= argc) {
        std::fprintf(stderr, "blazingtable docs: --reference requires a name\n");
        return kExitUsage;
      }
      reference = argv[++i];
      continue;
    }
    std::fprintf(stderr, "blazingtable docs: unknown flag '%s'\n", a.c_str());
    return kExitUsage;
  }
  if (!reference.empty()) {
    if (reference == "edit-spec") std::cout << bt::get_edit_spec_schema();
    else if (reference == "grade") std::cout << bt::get_btgrade_schema();
    else if (reference == "masks") std::cout << bt::engine_mask_schema_json();
    else if (reference == "ops") std::cout << bt::engine_op_catalog_json();
    else {
      std::fprintf(stderr, "blazingtable docs: unknown reference '%s'\n", reference.c_str());
      return kExitUsage;
    }
    return kExitOk;
  }
  if (skill) {
    std::cout << "---\n"
              << "name: blazingtable\n"
              << "description: Render RAW/HEIC/PNG/TIFF to images with Blazingtable's native\n"
              << "  Metal 4 FP32 pipeline, and read/write its .btgrade grade sidecars.\n"
              << "version: " << BLAZINGTABLE_VERSION << "\n"
              << "---\n\n";
  }
  std::cout << docs_agent_brief();
  return kExitOk;
}

}  // namespace cli
}  // namespace bt

int main(int argc, char** argv) {
  BT_CLI_SCOPE {
    if (argc < 2) {
      bt::cli::print_usage();
      return bt::cli::kExitUsage;
    }
    const std::string cmd = argv[1];
    char** sub_argv = argv + 1;  // argv[0] becomes the subcommand token
    const int sub_argc = argc - 1;

    if (cmd == "render") return bt::cli::run_render(sub_argc, sub_argv);
    if (cmd == "batch") return bt::cli::run_batch(sub_argc, sub_argv);
    if (cmd == "agent") return bt::cli::run_agent(sub_argc, sub_argv);
    if (cmd == "cull") return bt::cli::run_cull(sub_argc, sub_argv);
  if (cmd == "dust-detect") return bt::cli::run_dust_detect(sub_argc, sub_argv);
  if (cmd == "match") return bt::cli::run_match(sub_argc, sub_argv);
    if (cmd == "bench") return bt::cli::run_bench(sub_argc, sub_argv);
    if (cmd == "schema") return bt::cli::run_schema(sub_argc, sub_argv);
    if (cmd == "docs") return bt::cli::run_docs(sub_argc, sub_argv);
    if (cmd == "models") return bt::cli::run_models_cli(sub_argc, sub_argv);
    if (cmd == "cache") return bt::cli::run_cache_cli(sub_argc, sub_argv);
    if (cmd == "list-ai-models") return bt::cli::run_list_ai_models(sub_argc, sub_argv);

    if (cmd == "--version" || cmd == "-V" || cmd == "version") {
#if defined(__APPLE__)
      std::printf("%s %s (Apple Silicon Metal 4 FP32)\n", bt::cli::kBinaryName, BLAZINGTABLE_VERSION);
#else
      // WHY: Report the variant this binary was built into instead of claiming Apple Silicon.
      std::printf("%s %s (portable C++20, %s compute, %s decide)\n", bt::cli::kBinaryName,
                  BLAZINGTABLE_VERSION, bt::cli::kComputeBackendName, bt::cli::kDecisionBackendName);
#endif
      return bt::cli::kExitOk;
    }
    if (cmd == "--help" || cmd == "-h" || cmd == "help") {
      if (sub_argc >= 2) bt::cli::print_help_subtopic(sub_argv[1]);
      else bt::cli::print_usage(stdout);
      return bt::cli::kExitOk;
    }

    std::fprintf(stderr, "blazingtable: unknown subcommand '%s'\n\n", cmd.c_str());
    bt::cli::print_usage();
    return bt::cli::kExitUsage;
  }
}
