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
#include "core/module_catalog.h"
#include "core/scene_intel.h"
#include "silicon/ane_engine.h"
#include "silicon/ai_residency.h"
#include "silicon/neural_denoise_sr.h"
#include "silicon/model_manager.h"

#include <algorithm>
#include <chrono>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <set>
#include <sstream>
#include <string>
#include <vector>

namespace bt {
namespace cli {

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
  } else {
    std::printf("Unknown help topic '%s'. Try: %s help grade | icc-type | icc-intent\n",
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
      "  blazingtable cull <dir|file...> [--json]\n"
      "  blazingtable dust-detect <dir|file...> [--min-frames N] [--sensitivity F] [--write-grades <out-dir>] [--json]\n"
        "  blazingtable match --source <frame> --reference <anchor> [--json] [--out-grade <path>]\n"
      "  blazingtable bench [flags]\n"
      "  blazingtable schema [edit-spec|grade|masks|ops|all]\n"
      "  blazingtable docs [--skill|--reference <name>]\n"
      "  blazingtable models list|verify|install [flags]\n"
      "  blazingtable cache status|evict|verify|selftest|precompute [flags]\n"
      "  blazingtable list-ai-models\n"
      "  blazingtable version | help [grade|icc-type|icc-intent]\n"
      "\n"
      "Run `blazingtable <subcommand> --help` for that subcommand's full flag list.\n"
      "\n"
      "Sidecars: Blazingtable's only sidecar is .btgrade (JSON, diffable,\n"
      "versioned). A grade is auto-loaded from <input>.btgrade when present and no\n"
      "explicit grade is given; disable with --no-grade-autoload.\n"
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
      "Help topics: blazingtable render --help grade | icc-type | icc-intent\n"
      "\n"
      "Exit codes: 0 success | 1 IO/render failure | 2 usage | 3 grade rejected | 4 model missing\n");
}

int run_cull(int argc, char** argv) {
  std::vector<std::string> targets;
  bool json_out = false;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "--help" || a == "-h") {
      std::printf(
          "blazingtable cull — offline parallel ANE + Metal shoot culling\n"
          "\n"
          "Usage: blazingtable cull <dir|file...> [--json]\n"
          "\n"
          "Scores every supported image for eye openness, focus, luminance and\n"
          "white-balance neutrality and prints the ranking as JSON on stdout.\n");
      return kExitOk;
    }
    if (a == "--json") {
      json_out = true;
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
  double cull_ms = 0.0;
  // cull's stdout is always the JSON report, so isolate fd 1 for the whole scan:
  // CoreML / VectorKit diagnostics must never corrupt a machine-readable run.
  StdoutJsonGuard json_guard(true);
  auto res = bt::cull_images(targets, cull_ms);
  json_guard.write_json(bt::format_cull_json(res, cull_ms));
  json_guard.restore();
  if (!json_out) std::fprintf(stderr, "culled %zu image(s) in %.1f ms\n", targets.size(), cull_ms);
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
     << "One binary: `blazingtable`. One sidecar: `.btgrade`. One module catalog:\n"
     << "`blazingtable schema ops`. There is no second CLI, no second skill and no\n"
     << "foreign sidecar format.\n"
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
  if (!plan.masks.empty()) (void)bt::AneEngine::prewarm_for_specs(plan.masks);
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
  @autoreleasepool {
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
      std::printf("%s %s (Apple Silicon Metal 4 FP32)\n", bt::cli::kBinaryName, BLAZINGTABLE_VERSION);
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
