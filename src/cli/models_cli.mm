/// blazingtable models — manage model weights (list / verify / install): the six CoreML bundles
/// and the MLX Q8 hs-decide-1-flash decisional model.

#include "cli/cli.h"
#include "cli/stdout_guard.h"
#include "silicon/model_manager.h"

#include <cstdio>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

namespace bt {
namespace cli {

namespace {

static std::string json_esc(const std::string& s) {
  std::string out;
  out.reserve(s.size() + 8);
  for (unsigned char c : s) {
    switch (c) {
      case '"': out += "\\\""; break;
      case '\\': out += "\\\\"; break;
      case '\n': out += "\\n"; break;
      case '\r': out += "\\r"; break;
      case '\t': out += "\\t"; break;
      default: out.push_back(char(c)); break;
    }
  }
  return out;
}

static void print_models_usage(FILE* out) {
  std::fprintf(
      out,
      "blazingtable models — fail-loud model manager (CoreML bundles + the MLX decisional model)\n"
      "\n"
      "Usage:\n"
      "  blazingtable models list [--json] [--dir <path>] [--python <path>]\n"
      "  blazingtable models verify [--model <id|all>] [--json] [--dir <path>] [--python <path>]\n"
      "  blazingtable models install [--model <id|all>] [--dir <path>] [--cache-dir <path>]\n"
      "                              [--python <path>] [--dry-run] [--skip-venv] [--json]\n"
      "\n"
      "Flags:\n"
      "  --python <path>   MLX runtime interpreter (probed for mlx, mlx_vlm, transformers, PIL,\n"
      "                    numpy) and the interpreter that runs the CoreML converter.\n"
      "  --dry-run         Print the planned venv bootstrap, pip packages and model downloads;\n"
      "                    no network and no disk writes.\n"
      "  --skip-venv       Download the pinned weights only; never bootstrap or probe the MLX venv.\n"
      "  --json            Machine-readable report including mlx_python, venv_bootstrapped and\n"
      "                    install_cmd.\n"
      "\n"
      "Canonical models:\n"
      "  sam31, birefnet_v2, ansel_raw_denoise, scunet_rgb_denoise, realplksr_2x, realplksr_4x\n"
      "  hs-decide-1-flash (MLX Q8 on the GPU; install bootstraps\n"
      "  $HOME/.local/share/blazingtable/mlx-venv automatically when no interpreter is set, and\n"
      "  CoreML-only installs never need MLX)\n"
      "\n"
      "MLX interpreter precedence (install, list, verify):\n"
      "  --python <path>  >  $BLAZINGTABLE_DECIDE_PYTHON  >  <models_dir>/../mlx-venv  >\n"
      "  $HOME/.local/share/blazingtable/mlx-venv\n");
}

static std::string format_verify_json(const ModelVerifyReport& rep) {
  std::ostringstream os;
  os << "{\n"
     << "  \"ok\": " << (rep.ok ? "true" : "false") << ",\n"
     << "  \"models_dir\": \"" << json_esc(rep.models_dir) << "\",\n"
     << "  \"mlx_python\": \"" << json_esc(rep.mlx_python) << "\",\n";
  if (!rep.ok) {
    os << "  \"code\": \"MODEL_NOT_INSTALLED\",\n"
       << "  \"error\": \"" << json_esc(rep.error) << "\",\n";
    for (const auto& m : rep.models) {
      if (!m.installed || !m.verified) {
        os << "  \"model_id\": \"" << json_esc(m.id) << "\",\n"
           << "  \"install_cmd\": \"blazingtable models install --model " << json_esc(m.id) << "\",\n";
        break;
      }
    }
  }
  os << "  \"models\": [\n";
  for (size_t i = 0; i < rep.models.size(); ++i) {
    const auto& m = rep.models[i];
    if (i) os << ",\n";
    os << "    {\"id\":\"" << json_esc(m.id)
       << "\",\"task\":\"" << json_esc(m.task)
       << "\",\"installed\":" << (m.installed ? "true" : "false")
       << ",\"verified\":" << (m.verified ? "true" : "false")
       << ",\"compute_units\":\"" << json_esc(m.compute_units)
       << "\",\"license\":\"" << json_esc(m.license) << "\""
       << ",\"missing_files\":[";
    for (size_t j = 0; j < m.missing_files.size(); ++j) {
      if (j) os << ",";
      os << "\"" << json_esc(m.missing_files[j]) << "\"";
    }
    os << "],\"issues\":[";
    for (size_t j = 0; j < m.issues.size(); ++j) {
      if (j) os << ",";
      os << "\"" << json_esc(m.issues[j]) << "\"";
    }
    os << "]}";
  }
  os << "\n  ]\n}\n";
  return os.str();
}

}  // namespace

int run_models_cli(int argc, char** argv) {
  if (argc < 2) {
    print_models_usage(stderr);
    return kExitUsage;
  }
  const std::string sub = argv[1];
  if (sub == "--help" || sub == "-h" || sub == "help") {
    print_models_usage(stdout);
    return kExitOk;
  }

  bool json_out = false;
  bool dry_run = false;
  bool skip_venv = false;
  std::string dir_override;
  std::string model_id = "all";
  std::string cache_dir;
  std::string py_path;

  for (int i = 2; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "--help" || a == "-h") {
      print_models_usage(stdout);
      return kExitOk;
    } else if (a == "--json") {
      json_out = true;
    } else if (a == "--dir" && i + 1 < argc) {
      dir_override = argv[++i];
    } else if (a == "--model" && i + 1 < argc) {
      model_id = argv[++i];
    } else if (a == "--cache-dir" && i + 1 < argc) {
      cache_dir = argv[++i];
    } else if (a == "--python" && i + 1 < argc) {
      py_path = argv[++i];
    } else if (a == "--dry-run") {
      dry_run = true;
    } else if (a == "--skip-venv") {
      skip_venv = true;
    } else {
      std::fprintf(stderr, "blazingtable models %s: unknown or incomplete flag '%s'\n",
                   sub.c_str(), a.c_str());
      return kExitUsage;
    }
  }

  StdoutJsonGuard json_guard(json_out);

  if (sub == "list") {
    if (json_out) {
      json_guard.write_json(bt::format_models_list_json(dir_override, py_path));
    } else {
      const ModelListReport rep = ModelManager::list_models(dir_override, py_path);
      std::printf("Models directory: %s\n", rep.models_dir.c_str());
      std::printf("MLX python: %s\n", rep.mlx_python.empty() ? "(none)" : rep.mlx_python.c_str());
      for (const auto& m : rep.models) {
        std::printf("  %-20s task=%-15s compute=%-11s installed=%-5s verified=%-5s license=%s\n",
                    m.id.c_str(), m.task.c_str(), m.compute_units.c_str(),
                    m.installed ? "yes" : "no", m.verified ? "yes" : "no", m.license.c_str());
      }
    }
    return kExitOk;
  }

  if (sub == "verify") {
    if (model_id != "all" && !ModelManager::find_canonical_model(model_id)) {
      std::fprintf(stderr, "blazingtable models verify: unknown model '%s'\n", model_id.c_str());
      return kExitUsage;
    }
    const ModelVerifyReport rep = ModelManager::verify_models(model_id, dir_override, py_path);
    if (json_out) {
      json_guard.write_json(format_verify_json(rep));
    } else {
      std::printf("Models directory: %s\n", rep.models_dir.c_str());
      std::printf("MLX python: %s\n", rep.mlx_python.empty() ? "(none)" : rep.mlx_python.c_str());
      for (const auto& m : rep.models) {
        std::printf("  %-20s %s\n", m.id.c_str(), (m.installed && m.verified) ? "OK" : "MISSING/INVALID");
        for (const auto& mf : m.missing_files) std::printf("    missing: %s\n", mf.c_str());
        for (const auto& is : m.issues) std::printf("    issue:   %s\n", is.c_str());
      }
      if (!rep.ok) std::fprintf(stderr, "%s\n", rep.error.c_str());
    }
    return rep.ok ? kExitOk : kExitBackendUnavailable;
  }

  if (sub == "install") {
    if (model_id != "all" && !ModelManager::find_canonical_model(model_id)) {
      std::fprintf(stderr, "blazingtable models install: unknown model '%s'\n", model_id.c_str());
      return kExitUsage;
    }
    ModelInstallOptions options;
    options.dir_override = dir_override;
    options.cache_dir = cache_dir;
    options.python_override = py_path;
    options.dry_run = dry_run;
    options.skip_venv = skip_venv;
    ModelInstallReport report;
    const bool ok = ModelManager::install_models(model_id, options, report);
    if (json_out) {
      std::ostringstream os;
      os << "{\n"
         << "  \"ok\": " << (ok ? "true" : "false") << ",\n"
         << "  \"models_dir\": \"" << json_esc(report.models_dir) << "\",\n"
         << "  \"model\": \"" << json_esc(model_id) << "\",\n"
         << "  \"dry_run\": " << (report.dry_run ? "true" : "false") << ",\n"
         << "  \"skip_venv\": " << (report.skip_venv ? "true" : "false") << ",\n"
         << "  \"mlx_python\": \"" << json_esc(report.mlx_python) << "\",\n"
         << "  \"mlx_venv_dir\": \"" << json_esc(report.mlx_venv_dir) << "\",\n"
         << "  \"venv_bootstrapped\": " << (report.venv_bootstrapped ? "true" : "false") << ",\n"
         << "  \"venv_bootstrap_cmd\": \"" << json_esc(report.venv_bootstrap_cmd) << "\",\n"
         << "  \"install_cmd\": \"" << json_esc(report.install_cmd) << "\",\n";
      if (!report.planned.empty()) {
        os << "  \"planned\": [\n";
        for (size_t i = 0; i < report.planned.size(); ++i) {
          os << "    \"" << json_esc(report.planned[i]) << "\""
             << (i + 1 < report.planned.size() ? "," : "") << "\n";
        }
        os << "  ],\n";
      }
      if (!ok) os << "  \"error\": \"" << json_esc(report.error) << "\",\n";
      os << "  \"log\": \"" << json_esc(report.log) << "\"\n"
         << "}\n";
      json_guard.write_json(os.str());
    } else {
      if (!report.log.empty()) std::cout << report.log;
      if (ok && dry_run) std::printf("install_cmd: %s\n", report.install_cmd.c_str());
      if (!ok) std::fprintf(stderr, "blazingtable models install failed: %s\n", report.error.c_str());
    }
    return ok ? kExitOk : kExitFailure;
  }

  std::fprintf(stderr, "blazingtable models: unknown subcommand '%s'\n", sub.c_str());
  print_models_usage(stderr);
  return kExitUsage;
}

}  // namespace cli
}  // namespace bt
