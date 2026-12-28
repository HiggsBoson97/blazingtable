#include "cli/cli.h"
#include "cli/cli_parse.h"

#include "core/btgrade_codec.h"
#include "core/decisional_crop_styles.h"
#include "core/diff_grader.h"
#include "core/sidecar_mode.h"
#include "core/xmp_sidecar.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <sstream>
#include <string>
#include <vector>

namespace bt {
namespace cli {

namespace {

void print_match_usage(FILE* out) {
  std::fprintf(
      out,
      "blazingtable match - differentiable Metal FP32 inverse-grading solver\n"
      "\n"
      "Usage:\n"
      "  blazingtable match --source <frame> --reference <anchor> [flags]\n"
      "\n"
      "Fits human-editable .btgrade ops (exposure, temperature, colorbalancergb,\n"
      "curves, colorslice, skinuniformity) so the source frame reproduces the\n"
      "reference look. The solved grade is plain declarative ops accepted by\n"
      "blazingtable render --edit-json and stored verbatim in a .btgrade sidecar;\n"
      "no opaque LUT is ever produced.\n"
      "\n"
      "Flags:\n"
      "  --source <path>            Source frame (RAW or RGB), read-only\n"
      "  --reference <path>         Reference / shoot-anchor frame (repeatable)\n"
      "  --anchor <path>            Alias for --reference\n"
      "  --skin-weight F            Weight of the skin-tone loss term [0..1], default 0.5\n"
      "  --out-grade <path>         Write the solved grade as a .btgrade sidecar\n"
      "  --sidecar btgrade|xmp|both Sidecar family for --out-grade (default btgrade).\n"
      "                             xmp writes <stem>.xmp only; both writes the pair.\n"
      "  --style <slug>             Handoff from the 8 curated styles: the style sets the\n"
      "                             skin weight and the temperature policy unless a flag\n"
      "                             overrides it; --style none keeps the solver defaults\n"
      "  --list-styles              Print the 8 curated styles as JSON and exit\n"
      "  --json                     Emit the machine-readable report (ops + metrics)\n"
      "  --max-dim N                Analysis pyramid long edge in px [128..512], default 256\n"
      "  --iters N                  Bounded projected L-BFGS schedule length [1..128], default 48\n"
      "  --no-temperature           Keep white balance frozen\n"
      "  --no-curves                Keep the luma curve frozen\n"
      "  --no-colorslice            Keep color slice frozen\n"
      "  --no-skinuniformity        Keep skin uniformity frozen\n"
      "  --help, -h                 This text\n"
      "\n"
      "Report fields: ok, ops[], before_de00, after_de00, skin_de00, before_skin_de00,\n"
      "skin_pixels, solve_ms, iters, temperature_solved, analysis{width,height}.\n"
      "solve_ms measures the optimization loop only (Metal init, decode, analysis\n"
      "renders, verification renders and one-time shader specialization excluded).\n");
}

std::string json_string(const std::string& s) {
  std::string o = "\"";
  for (char c : s) {
    if (c == '"' || c == '\\') { o += '\\'; o += c; }
    else if (c == '\n') o += "\\n";
    else if (c == '\r') o += "\\r";
    else if (c == '\t') o += "\\t";
    else if (static_cast<unsigned char>(c) < 0x20) {
      char buf[8];
      std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(static_cast<unsigned char>(c)));
      o += buf;
    } else {
      o += c;
    }
  }
  o += '"';
  return o;
}

float fmt_finite(float v) { return std::isfinite(v) ? v : 0.0f; }

}  // namespace

namespace {

std::string curated_styles_json() {
  std::ostringstream os;
  os << std::fixed << std::setprecision(3);
  const auto& styles = bt::curated_styles();
  os << "{\"ok\":true,\"count\":" << styles.size() << ",\"styles\":[";
  for (size_t i = 0; i < styles.size(); ++i) {
    const bt::CuratedStyle& s = styles[i];
    if (i) os << ",";
    os << "{\"slug\":" << json_string(s.slug)
       << ",\"name\":" << json_string(s.name)
       << ",\"description\":" << json_string(s.description)
       << ",\"scene_tags\":[";
    for (size_t k = 0; k < s.scene_tags.size(); ++k) {
      if (k) os << ",";
      os << json_string(s.scene_tags[k]);
    }
    os << "],\"match_skin_weight\":" << s.match_skin_weight
       << ",\"match_normalize_temperature\":" << (s.match_normalize_temperature ? "true" : "false")
       << ",\"ops\":" << (s.ops_array_json.empty() ? std::string("[]") : s.ops_array_json) << "}";
  }
  os << "]}";
  return os.str();
}

std::string valid_style_slugs() {
  std::string out;
  for (const auto& s : bt::curated_styles()) {
    if (!out.empty()) out += ", ";
    out += s.slug;
  }
  return out;
}

}  // namespace

int run_match(int argc, char** argv) {
  bt::InverseGradeOptions opts;
  std::string out_grade;
  bool json_out = false;
  bool list_styles = false;
  std::string style_slug;
  bool skin_weight_explicit = false;
  bool temperature_explicit = false;
  bool curves_explicit = false;
  bt::SidecarMode sidecar_mode = bt::SidecarMode::BtGrade;
  for (int i = 1; i < argc; ++i) {
    // WHY: pre-scan so a later --json still turns usage errors into JSON reports.
    if (std::string(argv[i]) == "--json") json_out = true;
    if (std::string(argv[i]) == "--list-styles") list_styles = true;
  }
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    auto need = [&](const char* flag) -> const char* {
      if (i + 1 >= argc) {
        std::fprintf(stderr, "blazingtable match: %s requires a value\n", flag);
        return nullptr;
      }
      return argv[++i];
    };
    if (a == "--help" || a == "-h") {
      print_match_usage(stdout);
      return kExitOk;
    } else if (a == "--list-styles") {
      list_styles = true;
    } else if (a == "--style") {
      const char* v = need("--style");
      if (!v) return kExitUsage;
      style_slug = v;
    } else if (a == "--sidecar") {
      const char* v = need("--sidecar");
      if (!v) return kExitUsage;
      if (!bt::parse_sidecar_mode(v, sidecar_mode)) {
        const std::string msg = "--sidecar accepts only btgrade|xmp|both";
        std::fprintf(stderr, "blazingtable match: %s\n", msg.c_str());
        if (json_out) {
          std::printf("{\"ok\":false,\"code\":\"USAGE\",\"error\":%s}\n", json_string(msg).c_str());
        }
        return kExitUsage;
      }
    } else if (a == "--source") {
      const char* v = need("--source");
      if (!v) return kExitUsage;
      opts.source_path = v;
    } else if (a == "--reference" || a == "--anchor") {
      const char* v = need(a.c_str());
      if (!v) return kExitUsage;
      opts.reference_paths.push_back(v);
    } else if (a == "--skin-weight") {
      const char* v = need("--skin-weight");
      if (!v) return kExitUsage;
      double d = 0.0;
      if (!parse_strict_double(v, d) || !std::isfinite(float(d))) {
        const std::string msg = "--skin-weight requires a finite number";
        std::fprintf(stderr, "blazingtable match: %s\n", msg.c_str());
        if (json_out) {
          std::printf("{\"ok\":false,\"code\":\"USAGE\",\"error\":%s}\n", json_string(msg).c_str());
        }
        return kExitUsage;
      }
      opts.skin_weight = float(d);
      skin_weight_explicit = true;
    } else if (a == "--out-grade") {
      const char* v = need("--out-grade");
      if (!v) return kExitUsage;
      out_grade = v;
    } else if (a == "--json") {
      json_out = true;
    } else if (a == "--max-dim") {
      const char* v = need("--max-dim");
      if (!v) return kExitUsage;
      uint32_t md = 0;
      if (!parse_strict_u32(v, md)) {
        const std::string msg = "--max-dim requires a non-negative integer";
        std::fprintf(stderr, "blazingtable match: %s\n", msg.c_str());
        if (json_out) {
          std::printf("{\"ok\":false,\"code\":\"USAGE\",\"error\":%s}\n", json_string(msg).c_str());
        }
        return kExitUsage;
      }
      opts.analysis_long_edge = md;
    } else if (a == "--iters") {
      const char* v = need("--iters");
      if (!v) return kExitUsage;
      int64_t it = 0;
      if (!parse_strict_i64_range(v, -2147483647LL - 1LL, 2147483647LL, it)) {
        const std::string msg = "--iters requires an integer";
        std::fprintf(stderr, "blazingtable match: %s\n", msg.c_str());
        if (json_out) {
          std::printf("{\"ok\":false,\"code\":\"USAGE\",\"error\":%s}\n", json_string(msg).c_str());
        }
        return kExitUsage;
      }
      opts.max_iters = int32_t(it);
    } else if (a == "--no-temperature") {
      opts.solve_temperature = false;
      temperature_explicit = true;
    } else if (a == "--no-curves") {
      opts.solve_curves = false;
      curves_explicit = true;
    } else if (a == "--no-colorslice") {
      opts.solve_colorslice = false;
    } else if (a == "--no-skinuniformity") {
      opts.solve_skinuniformity = false;
    } else {
      std::fprintf(stderr, "blazingtable match: unknown flag '%s'\n", a.c_str());
      if (json_out) {
        std::printf("{\"ok\":false,\"code\":\"USAGE\",\"error\":%s}\n",
                    json_string("unknown flag '" + a + "'").c_str());
      }
      return kExitUsage;
    }
  }
  if (list_styles) {
    std::fputs(curated_styles_json().c_str(), stdout);
    std::fputc('\n', stdout);
    return kExitOk;
  }
  if (!style_slug.empty() && style_slug != "none" && bt::find_curated_style(style_slug) == nullptr) {
    const std::string msg = "UNKNOWN_STYLE: unknown style slug '" + style_slug + "' (valid: " +
                            valid_style_slugs() + ")";
    std::fprintf(stderr, "error[%s]\n", msg.c_str());
    if (json_out) {
      std::printf("{\"ok\":false,\"code\":\"UNKNOWN_STYLE\",\"error\":%s,\"valid_styles\":[%s]}\n",
                  json_string(msg).c_str(), json_string(valid_style_slugs()).c_str());
    }
    return kExitUsage;
  }
  if (opts.source_path.empty()) {
    std::fprintf(stderr, "error[MISSING_ARG]: blazingtable match requires --source <path>\n");
    return kExitUsage;
  }
  if (opts.reference_paths.empty()) {
    std::fprintf(stderr,
                 "error[MISSING_ARG]: blazingtable match requires --reference <path> (or --anchor <path>)\n");
    return kExitUsage;
  }
  if (!std::filesystem::exists(opts.source_path)) {
    std::fprintf(stderr, "error[INPUT_NOT_FOUND]: %s\n", opts.source_path.c_str());
    return kExitUsage;
  }
  for (const auto& rp : opts.reference_paths) {
    if (!std::filesystem::exists(rp)) {
      std::fprintf(stderr, "error[INPUT_NOT_FOUND]: %s\n", rp.c_str());
      return kExitUsage;
    }
  }

  // WHY: --style is the curated-style handoff; plan.match_flags are the exact flags
  // WHY: the style prescribes, so they steer the solver unless a CLI flag overrode one.
  std::string style_slug_applied;
  std::string style_name_applied;
  std::string style_rationale;
  std::string style_ops_json = "[]";
  std::vector<std::string> style_match_flags;
  bool style_escaped_none = false;
  if (!style_slug.empty()) {
    const bt::AdaptiveStylePlan plan =
        bt::plan_adaptive_style(style_slug, opts.source_path, opts.reference_paths);
    style_escaped_none = plan.escaped_none;
    style_slug_applied = plan.chosen_style_slug;
    style_name_applied = plan.chosen_style_name;
    style_rationale = plan.rationale;
    style_ops_json = plan.ops_array_json.empty() ? "[]" : plan.ops_array_json;
    style_match_flags = plan.match_flags;
    if (!plan.escaped_none) {
      const bt::CuratedStyle* curated = bt::find_curated_style(plan.chosen_style_slug);
      if (curated != nullptr) {
        if (!skin_weight_explicit) opts.skin_weight = curated->match_skin_weight;
        if (!temperature_explicit) opts.solve_temperature = curated->match_normalize_temperature;
        if (!curves_explicit) opts.solve_curves = plan.normalize_exposure;
      }
    }
  }

  bt::InverseGradeResult res;
  std::string err;
  if (!bt::solve_inverse_grade(opts, res, err)) {
    int code = kExitFailure;
    if (err.rfind("INVERSE_GRADE_OPS_", 0) == 0) code = kExitGradeRejected;
    const bool bad_param = err.rfind("INVERSE_GRADE_INVALID_PARAM", 0) == 0;
    if (bad_param) code = kExitUsage;
    if (json_out) {
      const std::string code_name = bad_param ? std::string("USAGE")
                                              : err.substr(0, err.find(':'));
      std::printf("{\"ok\":false,\"code\":%s,\"error\":%s}\n",
                  json_string(code_name).c_str(), json_string(err).c_str());
    } else {
      std::fprintf(stderr, "error[INVERSE_GRADE]: %s\n", err.c_str());
    }
    return code;
  }

  // WHY: an ops envelope that is not the declared {"ops":[...]} wrapper means the
  // WHY: solver produced nothing parseable — reporting "ok" with an empty grade
  // WHY: would hand the caller a silently unsolved solve, so it fails loud before
  // WHY: any grade is written.
  const bool ops_wrapped = res.ops_json.size() >= 9 &&
                           res.ops_json.rfind("{\"ops\":[", 0) == 0 &&
                           res.ops_json.back() == '}';
  if (!ops_wrapped) {
    const std::string msg =
        "INVERSE_GRADE_OPS_ENVELOPE: solver ops payload is not a {\"ops\":[...]} object";
    std::fprintf(stderr, "blazingtable match: %s\n", msg.c_str());
    if (json_out) {
      std::printf("{\"ok\":false,\"code\":\"INVERSE_GRADE_OPS_ENVELOPE\",\"error\":%s}\n",
                  json_string(msg).c_str());
    }
    return kExitFailure;
  }
  const std::string ops_array = res.ops_json.substr(7, res.ops_json.size() - 8);

  bool wrote_grade = false;
  std::string wrote_xmp;
  if (!out_grade.empty()) {
    std::string werr;
    if (sidecar_mode != bt::SidecarMode::Xmp) {
      bt::BtGradeMeta meta = bt::make_btgrade_meta(res.source_info, out_grade, 95, 16);
      meta.out_format = "png";
      meta.out_icc = "srgb";
      meta.out_bit_depth = 16;
      if (!bt::write_btgrade_file(out_grade, res.solved_state, meta, werr)) {
        if (json_out) {
          std::printf("{\"ok\":false,\"code\":\"WRITE_GRADE_FAILED\",\"error\":%s}\n",
                      json_string(werr).c_str());
        } else {
          std::fprintf(stderr, "error[WRITE_GRADE_FAILED]: %s\n", werr.c_str());
        }
        return kExitFailure;
      }
      wrote_grade = true;
    }
    if (sidecar_mode != bt::SidecarMode::BtGrade) {
      const std::string xmp_path = xmp_path_for_grade_path(out_grade);
      const bt::XmpSidecarData xmp = bt::xmp_from_pipe_state(res.solved_state, nullptr);
      if (!bt::write_xmp_file(xmp_path, xmp, werr)) {
        if (json_out) {
          std::printf("{\"ok\":false,\"code\":\"WRITE_SIDECAR_FAILED\",\"error\":%s}\n",
                      json_string(werr).c_str());
        } else {
          std::fprintf(stderr, "error[WRITE_SIDECAR_FAILED]: %s\n", werr.c_str());
        }
        return kExitFailure;
      }
      wrote_xmp = xmp_path;
    }
  }

  const float before = fmt_finite(res.before_de00);
  const float after = fmt_finite(res.after_de00);
  const float reduction = (before > 1e-4f) ? (before - after) / before * 100.0f : 0.0f;
  const double solve_ms = std::isfinite(res.solve_ms) ? res.solve_ms : 0.0;

  if (json_out) {
    std::string o;
    o.reserve(1024 + ops_array.size());
    o += "{\"ok\":true";
    o += ",\"source\":" + json_string(opts.source_path);
    o += ",\"reference\":[";
    for (size_t i = 0; i < opts.reference_paths.size(); ++i) {
      if (i) o += ",";
      o += json_string(opts.reference_paths[i]);
    }
    o += "]";
    char buf[384];
    std::snprintf(buf, sizeof(buf), ",\"analysis\":{\"width\":%u,\"height\":%u}", res.analysis_w,
                  res.analysis_h);
    o += buf;
    o += ",\"ops\":" + ops_array;
    std::snprintf(buf, sizeof(buf),
                  ",\"before_de00\":%.4f,\"after_de00\":%.4f,\"before_skin_de00\":%.4f,"
                  "\"skin_de00\":%.4f,\"skin_pixels\":%u,\"de00_reduction_pct\":%.2f,"
                  "\"solve_ms\":%.3f,\"iters\":%d,\"temperature_solved\":%s",
                  double(before), double(after), double(fmt_finite(res.before_skin_de00)),
                  double(fmt_finite(res.skin_de00)), res.skin_pixels, double(reduction), solve_ms,
                  int(res.iters), res.temperature_solved ? "true" : "false");
    o += buf;
    if (!res.note.empty()) o += ",\"note\":" + json_string(res.note);
    o += ",\"out_grade\":";
    o += out_grade.empty() ? std::string("null") : json_string(out_grade);
    o += ",\"sidecar\":{\"mode\":" + json_string(bt::sidecar_mode_name(sidecar_mode));
    o += ",\"btgrade\":";
    o += wrote_grade ? json_string(out_grade) : std::string("null");
    o += ",\"xmp\":";
    o += wrote_xmp.empty() ? std::string("null") : json_string(wrote_xmp);
    o += "}";
    o += ",\"style\":";
    if (style_slug.empty()) {
      o += "null";
    } else {
      o += "{\"slug\":" + json_string(style_slug_applied);
      o += ",\"name\":" + json_string(style_name_applied);
      o += ",\"escaped_none\":" + std::string(style_escaped_none ? "true" : "false");
      o += ",\"rationale\":" + json_string(style_rationale);
      o += ",\"ops\":" + style_ops_json;
      o += ",\"match_flags\":[";
      for (size_t i = 0; i < style_match_flags.size(); ++i) {
        if (i) o += ",";
        o += json_string(style_match_flags[i]);
      }
      o += "]}";
    }
    o += "}\n";
    std::fputs(o.c_str(), stdout);
  } else {
    std::printf("match %s -> %s\n", opts.source_path.c_str(),
                opts.reference_paths.front().c_str());
    std::printf("  analysis %ux%u, skin pixels %u\n", res.analysis_w, res.analysis_h, res.skin_pixels);
    std::printf("  dE2000 before %.3f -> after %.3f (%.1f%% reduction)\n", double(before), double(after),
                double(reduction));
    std::printf("  skin dE2000 before %.3f -> after %.3f\n", double(fmt_finite(res.before_skin_de00)),
                double(fmt_finite(res.skin_de00)));
    std::printf("  iters %d, solve %.1f ms\n", int(res.iters), solve_ms);
    std::printf("  ops %s\n", ops_array.c_str());
    if (!res.note.empty()) std::printf("  note %s\n", res.note.c_str());
    if (wrote_grade) std::printf("  wrote grade %s\n", out_grade.c_str());
    if (!wrote_xmp.empty()) std::printf("  wrote xmp %s\n", wrote_xmp.c_str());
    if (!style_slug.empty()) std::printf("  style %s\n", style_slug_applied.c_str());
  }
  return kExitOk;
}

}  // namespace cli
}  // namespace bt
