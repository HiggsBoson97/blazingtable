#pragma once

#include <map>
#include <string>
#include <vector>

namespace bt {

struct CanonicalModelSpec {
  std::string id;
  std::string task;
  std::string subdir;
  std::string compute_units;  // "ALL" or "CPU_AND_GPU"
  std::string license;
  std::string backend;
  std::string primary_artifact;
  std::vector<std::string> required_entries;
  std::vector<std::string> optional_entries;
};

struct ModelBundlePaths {
  std::string model_id;
  std::string models_root;
  std::string bundle_dir;
  std::string compute_units;
  std::string primary_path;
  std::vector<std::string> compiled_model_paths;
  std::map<std::string, std::string> named_paths;
};

struct ModelStatusEntry {
  std::string id;
  std::string task;
  std::string subdir;
  std::string compute_units;
  std::string license;
  std::string backend;
  bool installed = false;
  bool verified = false;
  std::string bundle_dir;
  std::string primary_path;
  std::vector<std::string> missing_files;
  std::vector<std::string> issues;
};

struct ModelListReport {
  std::string models_dir;
  std::string mlx_python;
  std::vector<ModelStatusEntry> models;
};

struct ModelVerifyReport {
  bool ok = true;
  std::string models_dir;
  std::string mlx_python;
  std::vector<ModelStatusEntry> models;
  std::string error;
};

struct ModelInstallOptions {
  std::string dir_override;
  std::string cache_dir;
  std::string python_override;  // --python: preferred MLX runtime and converter interpreter
  bool dry_run = false;
  bool skip_venv = false;
};

struct ModelInstallReport {
  bool ok = false;
  bool dry_run = false;
  bool skip_venv = false;
  bool venv_bootstrapped = false;
  std::string models_dir;
  std::string mlx_python;
  std::string mlx_venv_dir;
  std::string install_cmd;
  std::string venv_bootstrap_cmd;
  std::vector<std::string> planned;
  std::string log;
  std::string error;
};

class ModelManager {
 public:
  static const std::vector<CanonicalModelSpec>& canonical_models();
  static const CanonicalModelSpec* find_canonical_model(const std::string& model_id);

  // Resolves $BLAZINGTABLE_MODELS (if non-empty) else $HOME/.local/share/blazingtable/models.
  static std::string default_models_dir();

  /// The MLX Python interpreter that serves hs-decide-1-flash: $BLAZINGTABLE_DECIDE_PYTHON when
  /// set, else $HOME/.local/share/blazingtable/mlx-venv/bin/python when it exists, else "".
  static std::string default_mlx_python();

  /// Shared precedence for models install / list / verify: an explicit --python path, else
  /// $BLAZINGTABLE_DECIDE_PYTHON, else the packaged mlx-venv (respecting --dir), else "".
  static std::string resolve_mlx_python(const std::string& explicit_python,
                                        const std::string& dir_override = "");

  /// The directory that holds (or will hold) the MLX venv: $BLAZINGTABLE_MLX_VENV when set, else
  /// <models_dir>/../mlx-venv when --dir overrides cleanly, else ~/.local/share/blazingtable/mlx-venv.
  static std::string mlx_venv_dir(const std::string& dir_override);

  /// The runtime modules the MLX helper imports, and the pip distributions that provide them.
  static const std::vector<std::string>& mlx_runtime_modules();
  static const std::vector<std::string>& mlx_runtime_packages();

  /// Probes an interpreter for every MLX runtime module; false with the exact missing modules
  /// and packages when the runtime is missing or incomplete.
  static bool probe_mlx_runtime(const std::string& python,
                                std::vector<std::string>& missing_modules,
                                std::string& err);

  // Exact typed fail-loud diagnostic string (never silently falls back).
  static std::string format_model_not_installed_error(const std::string& model_id,
                                                      const std::string& task,
                                                      const std::string& models_dir);

  // Verifies all required .mlmodelc dirs / auxiliary files exist and are intact;
  // otherwise returns false with [MODEL_NOT_INSTALLED].
  static bool resolve_model_bundle(const std::string& model_id,
                                   const std::string& task,
                                   ModelBundlePaths& out,
                                   std::string& err,
                                   const std::string& dir_override = "");

  // Convenience single-path resolver returning the primary .mlmodelc path.
  static bool resolve_compiled_model(const std::string& model_id,
                                     std::string& out_path,
                                     std::string& out_err,
                                     const std::string& dir_override = "");

  static ModelListReport list_models(const std::string& dir_override = "",
                                     const std::string& python_override = "");

  static ModelVerifyReport verify_models(const std::string& model_filter = "all",
                                         const std::string& dir_override = "",
                                         const std::string& python_override = "");

  // Downloads (or reuses verified files in cache_dir), verifies SHA256 via CommonCrypto,
  // converts .anselnn/.pth via tools/convert_v090_models.py, compiles .mlpackage -> .mlmodelc
  // via xcrun coremlcompiler compile, bundles LICENSE files, and writes manifest.json atomically.
  static bool install_models(const std::string& model_filter,
                             const ModelInstallOptions& options,
                             ModelInstallReport& report);

  // SHA256 helper (lowercase hex) implemented via Apple CommonCrypto (CC_SHA256).
  static bool sha256_file(const std::string& path, std::string& hex_out, std::string& err);
};

// Backward-compatible JSON formatter for `blazingtable list-ai-models` and `blazingtable models list --json`.
std::string format_models_list_json(const std::string& dir_override = "",
                                    const std::string& python_override = "");

}  // namespace bt
