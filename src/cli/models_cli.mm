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
      "  blazingtable models list [--json] [--dir <path>]\n"
      "  blazingtable models verify [--model <id|all>] [--json] [--dir <path>]\n"
      "  blazingtable models install [--model <id|all>] [--dir <path>] [--cache-dir <path>] [--python <path>] [--json]\n"
      "\n"
      "Canonical models:\n"
      "  sam31, birefnet_v2, ansel_raw_denoise, scunet_rgb_denoise, realplksr_2x, realplksr_4x\n"
      "  hs-decide-1-flash (MLX Q8 on the GPU; install needs BLAZINGTABLE_DECIDE_PYTHON or\n"
      "  $HOME/.local/share/blazingtable/mlx-venv/bin/python with mlx, mlx-vlm, transformers)\n");
}

static std::string format_verify_json(const ModelVerifyReport& rep) {
  std::ostringstream os;
  os << "{\n"
     << "  \"ok\": " << (rep.ok ? "true" : "false") << ",\n"
     << "  \"models_dir\": \"" << json_esc(rep.models_dir) << "\",\n";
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
    } else {
      std::fprintf(stderr, "blazingtable models %s: unknown or incomplete flag '%s'\n",
                   sub.c_str(), a.c_str());
      return kExitUsage;
    }
  }

  StdoutJsonGuard json_guard(json_out);

  if (sub == "list") {
    if (json_out) {
      json_guard.write_json(bt::format_models_list_json(dir_override));
    } else {
      const ModelListReport rep = ModelManager::list_models(dir_override);
      std::printf("Models directory: %s\n", rep.models_dir.c_str());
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
    const ModelVerifyReport rep = ModelManager::verify_models(model_id, dir_override);
    if (json_out) {
      json_guard.write_json(format_verify_json(rep));
    } else {
      std::printf("Models directory: %s\n", rep.models_dir.c_str());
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
    std::string log_out, err;
    const bool ok = ModelManager::install_models(model_id, dir_override, cache_dir, py_path, log_out, err);
    if (json_out) {
      const std::string resolved_dir = dir_override.empty() ? ModelManager::default_models_dir() : dir_override;
      std::string payload = "{\"ok\":";
      payload += ok ? "true" : "false";
      payload += ",\"models_dir\":\"" + json_esc(resolved_dir) + "\",\"model\":\"" + json_esc(model_id) + "\"";
      if (!ok) payload += ",\"error\":\"" + json_esc(err) + "\"";
      payload += "}\n";
      json_guard.write_json(payload);
    } else {
      if (!log_out.empty()) std::cout << log_out;
      if (!ok) std::fprintf(stderr, "blazingtable models install failed: %s\n", err.c_str());
    }
    return ok ? kExitOk : kExitFailure;
  }

  std::fprintf(stderr, "blazingtable models: unknown subcommand '%s'\n", sub.c_str());
  print_models_usage(stderr);
  return kExitUsage;
}

}  // namespace cli
}  // namespace bt
