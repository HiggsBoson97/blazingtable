#import "silicon/model_manager.h"

#include "core/json.h"
#include "core/version.h"

#import <CommonCrypto/CommonDigest.h>
#import <Foundation/Foundation.h>
#include <mach-o/dyld.h>

#include <algorithm>
#include <array>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <unistd.h>

namespace bt {

namespace fs = std::filesystem;

namespace {

struct DownloadBlob {
  std::string rel_path;
  std::string url;
  std::string expected_sha256;  // optional if empty (e.g. Manifest.json / model.mlmodel / LICENSE)
};

struct MlPackageSource {
  std::string package_name;       // e.g. "RealPLKSR-2x.mlpackage"
  std::string compiled_name;      // e.g. "RealPLKSR-2x.mlmodelc"
  std::vector<std::string> cache_subdirs;
  std::vector<DownloadBlob> files;
};

struct ModelInstallRecipe {
  std::string model_id;
  bool uses_converter = false;
  std::string raw_weight_filename;
  std::string raw_weight_url;
  std::string raw_weight_sha256;
  std::string converted_package_name;
  std::string compiled_name;
  std::vector<MlPackageSource> packages;
  std::vector<DownloadBlob> aux_files;
};

static std::vector<DownloadBlob> hf_mlpackage_blobs(const std::string& base_url,
                                                    const std::string& weight_sha256) {
  return {
      {"Manifest.json", base_url + "/Manifest.json", ""},
      {"Data/com.apple.CoreML/model.mlmodel", base_url + "/Data/com.apple.CoreML/model.mlmodel", ""},
      {"Data/com.apple.CoreML/weights/weight.bin",
       base_url + "/Data/com.apple.CoreML/weights/weight.bin", weight_sha256},
  };
}

// EXT: hindsight-ai/hs-decide-1-flash tag 1127, the checkpoint every digest below is pinned to.
static const char* kDecideCommit = "209dd164ddc8a203674cd15394a6aadb5896f960";

// EXT: the seven verified files of the MLX decisional model. The helper refuses any other
// EXT: digest, and inspect_model_status re-checks them on every list/verify.
static std::vector<DownloadBlob> decide_model_blobs() {
  const std::string base =
      std::string("https://huggingface.co/hindsight-ai/hs-decide-1-flash/resolve/") + kDecideCommit;
  return {
      {"model.safetensors", base + "/model.safetensors",
       "ce12180edeec1a17b97f874f95d58e49cc04e7a113bc38e573f8802a467dee56"},
      {"decision.json", base + "/decision.json",
       "1a4e3fcb2b64768373f03406bb1e352ce40a278e6e510db7d897bf0c519be17e"},
      {"config.json", base + "/config.json",
       "4e5dff18564f80faec47129afb868b0a72d431488f0f59a79c2acb7cb1d2868e"},
      {"tokenizer.json", base + "/tokenizer.json",
       "5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42"},
      {"tokenizer_config.json", base + "/tokenizer_config.json",
       "c246f655ba11a993cdff6b9dc6619716babf95c40b0095d49b062ba0fe968e8c"},
      {"preprocessor_config.json", base + "/preprocessor_config.json",
       "27225450ac9c6529872ee1924fcb0962ff5634834f817040f444118116f4e516"},
      {"chat_template.jinja", base + "/chat_template.jinja",
       "273d8e0e683b885071fb17e08d71e5f2a5ddfb5309756181681de4f5a1822d80"},
  };
}

static const std::vector<ModelInstallRecipe>& install_recipes() {
  static const std::vector<ModelInstallRecipe> kRecipes = {
      {
          "sam31",
          false,
          "",
          "",
          "",
          "",
          "",
          {
              {
                  "SAM3.1_ImageEncoder_FP16.mlpackage",
                  "SAM3.1_ImageEncoder_FP16.mlmodelc",
                  {"sam31", "sam31-coreml-fp16"},
                  hf_mlpackage_blobs(
                      "https://huggingface.co/AllanVester/SAM3.1-CoreML-FP16/resolve/main/SAM3.1_ImageEncoder_FP16.mlpackage",
                      "e957fa30bcd5ae746ecdb8f078fc5051f053f5a4f949a71a323161cc8dd9ca05"),
              },
              {
                  "SAM3.1_TextEncoder_FP16.mlpackage",
                  "SAM3.1_TextEncoder_FP16.mlmodelc",
                  {"sam31", "sam31-coreml-fp16"},
                  hf_mlpackage_blobs(
                      "https://huggingface.co/AllanVester/SAM3.1-CoreML-FP16/resolve/main/SAM3.1_TextEncoder_FP16.mlpackage",
                      "65ffb8bfd0cbd1aa167c7cae407506649912eec1b2a376ffa8245c80f47a8505"),
              },
              {
                  "SAM3.1_Detector_FP16.mlpackage",
                  "SAM3.1_Detector_FP16.mlmodelc",
                  {"sam31", "sam31-coreml-fp16"},
                  hf_mlpackage_blobs(
                      "https://huggingface.co/AllanVester/SAM3.1-CoreML-FP16/resolve/main/SAM3.1_Detector_FP16.mlpackage",
                      "edf5213df00da221ef622e413da03057299afec99a81d61ca324cbd9c55302be"),
              },
          },
          {
              {"bpe_simple_vocab_16e6.txt.gz",
               "https://huggingface.co/appautomaton/sam3.1-multiplex-bf16-mlx/resolve/main/bpe_simple_vocab_16e6.txt.gz",
               "924691ac288e54409236115652ad4aa250f48203de50a9e4722a6ecd48d6804a"},
              {"LICENSE",
               "https://raw.githubusercontent.com/facebookresearch/sam3/main/LICENSE",
               ""},
          },
      },
      {
          "birefnet_v2",
          false,
          "",
          "",
          "",
          "",
          "",
          {
              {
                  "birefnet_v2_lite_1024_fp16.mlpackage",
                  "birefnet_v2_lite_1024_fp16.mlmodelc",
                  {"birefnet_v2", "birefnet-v2-coreml"},
                  hf_mlpackage_blobs(
                      "https://huggingface.co/BitesBytesLab/BiRefNet-V2_lite-DIS5K-CoreML/resolve/main/birefnet_v2_lite_1024_fp16.mlpackage",
                      "808d4a1461e86745fd30482fae8694e82086a569ddbcc5f702c61581b9699587"),
              },
          },
          {
              {"LICENSE",
               "https://huggingface.co/BitesBytesLab/BiRefNet-V2_lite-DIS5K-CoreML/resolve/main/LICENSE",
               ""},
          },
      },
      {
          "ansel_raw_denoise",
          true,
          "denoise-large-single-v1.anselnn",
          "https://raw.githubusercontent.com/aurelienpierreeng/ansel-denoise/master/models/denoise-large-single-v1.anselnn",
          "bc5ef61637a3d63902bee2d367995e8b1d1219d1062268458ea71d550a43ae35",
          "ansel_raw_denoise_large_512.mlpackage",
          "ansel_raw_denoise_large_512.mlmodelc",
          {},
          {},
      },
      {
          "scunet_rgb_denoise",
          true,
          "scunet_color_real_psnr.pth",
          "https://github.com/cszn/KAIR/releases/download/v1.0/scunet_color_real_psnr.pth",
          "fa78899ba2caec9d235a900e91d96c689da71c42029230c2028b00f09f809c2e",
          "scunet_color_real_psnr_256.mlpackage",
          "scunet_color_real_psnr_256.mlmodelc",
          {},
          {},
      },
      {
          "realplksr_2x",
          false,
          "",
          "",
          "",
          "",
          "",
          {
              {
                  "RealPLKSR-2x.mlpackage",
                  "RealPLKSR-2x.mlmodelc",
                  {"realplksr", "gumka-realplksr-coreml"},
                  hf_mlpackage_blobs(
                      "https://huggingface.co/gumka/realplksr-coreml/resolve/main/RealPLKSR-2x.mlpackage",
                      "929cfceaa7d06f78b2882f9e1a78266c6c72fca25426599da3440f1be4d8a1c2"),
              },
          },
          {
              {"LICENSE",
               "https://huggingface.co/gumka/realplksr-coreml/resolve/main/LICENSE",
               ""},
          },
      },
      {
          "realplksr_4x",
          false,
          "",
          "",
          "",
          "",
          "",
          {
              {
                  "RealPLKSR-4x.mlpackage",
                  "RealPLKSR-4x.mlmodelc",
                  {"realplksr", "gumka-realplksr-coreml"},
                  hf_mlpackage_blobs(
                      "https://huggingface.co/gumka/realplksr-coreml/resolve/main/RealPLKSR-4x.mlpackage",
                      "da081b4a3aad61e6533f6a900155b3b583bb0433c8f8a0e719c3c649dee4a4ec"),
              },
          },
          {
              {"LICENSE",
               "https://huggingface.co/gumka/realplksr-coreml/resolve/main/LICENSE",
               ""},
          },
      },
        {
            "hs-decide-1-flash",
          false,
          "",
          "",
          "",
          "",
          "",
          {},
          decide_model_blobs(),
      },
  };
  return kRecipes;
}

static const ModelInstallRecipe* find_recipe(const std::string& model_id) {
  for (const auto& r : install_recipes()) {
    if (r.model_id == model_id) return &r;
  }
  return nullptr;
}

static std::string json_esc(const std::string& s) {
  std::string out;
  out.reserve(s.size() + 8);
  for (unsigned char c : s) {
    switch (c) {
      case '"': out += "\\\""; break;
      case '\\': out += "\\\\"; break;
      case '\b': out += "\\b"; break;
      case '\f': out += "\\f"; break;
      case '\n': out += "\\n"; break;
      case '\r': out += "\\r"; break;
      case '\t': out += "\\t"; break;
      default:
        if (c < 0x20) {
          char buf[8];
          std::snprintf(buf, sizeof(buf), "\\u%04x", unsigned(c));
          out += buf;
        } else {
          out.push_back(char(c));
        }
        break;
    }
  }
  return out;
}

static std::string lowercase_str(std::string s) {
  std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return char(std::tolower(c)); });
  return s;
}

static bool ends_with(const std::string& s, const std::string& suffix) {
  return s.size() >= suffix.size() && s.compare(s.size() - suffix.size(), suffix.size(), suffix) == 0;
}

static bool read_text_file(const fs::path& p, std::string& out) {
  std::ifstream ifs(p, std::ios::binary);
  if (!ifs) return false;
  std::ostringstream ss;
  ss << ifs.rdbuf();
  out = ss.str();
  return true;
}

static bool write_text_file_atomic(const fs::path& p, const std::string& content, std::string& err) {
  std::error_code ec;
  fs::create_directories(p.parent_path(), ec);
  if (ec) {
    err = "Cannot create directory " + p.parent_path().string() + ": " + ec.message();
    return false;
  }
  const fs::path tmp = p.string() + ".tmp." + std::to_string(long(::getpid()));
  {
    std::ofstream ofs(tmp, std::ios::binary | std::ios::trunc);
    if (!ofs) {
      err = "Cannot open temp file for writing: " + tmp.string();
      return false;
    }
    ofs.write(content.data(), std::streamsize(content.size()));
    ofs.flush();
    if (!ofs) {
      err = "Failed writing temp file: " + tmp.string();
      fs::remove(tmp, ec);
      return false;
    }
  }
  fs::rename(tmp, p, ec);
  if (ec) {
    err = "Atomic rename failed for " + p.string() + ": " + ec.message();
    fs::remove(tmp, ec);
    return false;
  }
  return true;
}

static bool run_subprocess(const std::string& executable,
                           const std::vector<std::string>& args,
                           std::string& combined_out,
                           int& exit_code,
                           std::string& err) {
  @autoreleasepool {
    NSTask* task = [[NSTask alloc] init];
    if (executable.find('/') != std::string::npos) {
      task.executableURL = [NSURL fileURLWithPath:[NSString stringWithUTF8String:executable.c_str()]];
      NSMutableArray<NSString*>* ns_args = [NSMutableArray arrayWithCapacity:args.size()];
      for (const auto& a : args) {
        [ns_args addObject:[NSString stringWithUTF8String:a.c_str()]];
      }
      task.arguments = ns_args;
    } else {
      task.executableURL = [NSURL fileURLWithPath:@"/usr/bin/env"];
      NSMutableArray<NSString*>* ns_args = [NSMutableArray arrayWithCapacity:args.size() + 1];
      [ns_args addObject:[NSString stringWithUTF8String:executable.c_str()]];
      for (const auto& a : args) {
        [ns_args addObject:[NSString stringWithUTF8String:a.c_str()]];
      }
      task.arguments = ns_args;
    }

    NSPipe* pipe = [NSPipe pipe];
    task.standardOutput = pipe;
    task.standardError = pipe;

    NSError* launch_err = nil;
    if (![task launchAndReturnError:&launch_err]) {
      err = "Failed to launch '" + executable + "': " +
            (launch_err ? std::string(launch_err.localizedDescription.UTF8String) : "unknown error");
      return false;
    }

    NSData* data = [[pipe fileHandleForReading] readDataToEndOfFile];
    [task waitUntilExit];
    exit_code = int(task.terminationStatus);
    if (data && data.length > 0) {
      NSString* str = [[NSString alloc] initWithData:data encoding:NSUTF8StringEncoding];
      if (str) combined_out = std::string(str.UTF8String);
    } else {
      combined_out.clear();
    }
    return true;
  }
}

static std::string find_converter_script() {
  std::error_code ec;
  if (const char* env_p = std::getenv("BLAZINGTABLE_CONVERTER_SCRIPT"); env_p && env_p[0]) {
    if (fs::is_regular_file(env_p, ec)) return env_p;
  }

  std::vector<fs::path> candidates;
  uint32_t sz = 0;
  _NSGetExecutablePath(nullptr, &sz);
  if (sz > 0) {
    std::string exe_buf(sz, '\0');
    if (_NSGetExecutablePath(exe_buf.data(), &sz) == 0) {
      fs::path exe_dir = fs::weakly_canonical(fs::path(exe_buf.c_str()), ec).parent_path();
      if (!exe_dir.empty()) {
        candidates.push_back(exe_dir / "tools" / "convert_v090_models.py");
        candidates.push_back(exe_dir.parent_path() / "tools" / "convert_v090_models.py");
        candidates.push_back(exe_dir.parent_path().parent_path() / "tools" / "convert_v090_models.py");
        candidates.push_back(exe_dir.parent_path() / "share" / "blazingtable" / "convert_v090_models.py");
      }
    }
  }
  const fs::path cwd = fs::current_path(ec);
  if (!cwd.empty()) {
    candidates.push_back(cwd / "tools" / "convert_v090_models.py");
    candidates.push_back(cwd.parent_path() / "tools" / "convert_v090_models.py");
  }
  for (const auto& c : candidates) {
    if (fs::is_regular_file(c, ec)) {
      return fs::weakly_canonical(c, ec).string();
    }
  }
  return {};
}

static bool verify_mlmodelc_dir(const fs::path& mlc_dir, std::vector<std::string>& issues) {
  std::error_code ec;
  if (!fs::is_directory(mlc_dir, ec)) {
    issues.push_back("missing compiled model dir: " + mlc_dir.filename().string());
    return false;
  }
  const fs::path coremldata = mlc_dir / "coremldata.bin";
  if (!fs::is_regular_file(coremldata, ec) || fs::file_size(coremldata, ec) == 0) {
    issues.push_back("missing or empty coremldata.bin in " + mlc_dir.filename().string());
    return false;
  }
  const fs::path metadata = mlc_dir / "metadata.json";
  if (!fs::is_regular_file(metadata, ec) || fs::file_size(metadata, ec) == 0) {
    issues.push_back("missing or empty metadata.json in " + mlc_dir.filename().string());
    return false;
  }
  const fs::path weight_bin = mlc_dir / "weights" / "weight.bin";
  if (fs::exists(mlc_dir / "weights", ec)) {
    if (!fs::is_regular_file(weight_bin, ec) || fs::file_size(weight_bin, ec) == 0) {
      issues.push_back("missing or empty weights/weight.bin in " + mlc_dir.filename().string());
      return false;
    }
  }
  return true;
}

static bool parse_manifest_json(const fs::path& manifest_path, JsonVal& root_out, std::string& err) {
  std::string raw;
  if (!read_text_file(manifest_path, raw)) {
    err = "Cannot read manifest.json";
    return false;
  }
  JsonParser parser(raw);
  if (!parser.parse(root_out, err) || !root_out.is_obj()) {
    if (err.empty()) err = "manifest.json root is not a JSON object";
    return false;
  }
  return true;
}

struct ManifestContext {
  fs::path root;
  bool present = false;
  bool valid = false;
  JsonVal root_json;
  const JsonVal* models_obj = nullptr;
};

static ManifestContext load_manifest_context(const fs::path& root) {
  ManifestContext ctx;
  ctx.root = root;
  std::error_code ec;
  const fs::path manifest_path = root / "manifest.json";
  ctx.present = fs::exists(manifest_path, ec);
  std::string merr;
  ctx.valid = ctx.present ? parse_manifest_json(manifest_path, ctx.root_json, merr) : false;
  ctx.models_obj = ctx.valid ? ctx.root_json.get("models") : nullptr;
  return ctx;
}

static bool verify_file_sha256(const fs::path& file,
                               const std::string& expected_hex,
                               const std::string& label,
                               std::string& actual_hex,
                               std::string& err) {
  if (!ModelManager::sha256_file(file.string(), actual_hex, err)) return false;
  if (actual_hex != lowercase_str(expected_hex)) {
    err = "SHA256 mismatch on " + label + ": expected " + expected_hex + ", got " + actual_hex;
    return false;
  }
  return true;
}

static bool compile_mlpackage_coreml(const fs::path& mlpkg_path,
                                     const fs::path& out_dir,
                                     const std::string& label,
                                     std::string& err) {
  std::string cc_out;
  int cc_rc = -1;
  if (!run_subprocess("/usr/bin/xcrun",
                      {"coremlcompiler", "compile", mlpkg_path.string(), out_dir.string()},
                      cc_out, cc_rc, err)) {
    return false;
  }
  if (cc_rc != 0) {
    err = "xcrun coremlcompiler failed for '" + label + "' (exit " +
          std::to_string(cc_rc) + "): " + cc_out;
    return false;
  }
  return true;
}

static void inspect_model_status(const CanonicalModelSpec& spec,
                                 const ManifestContext& ctx,
                                 ModelStatusEntry& out) {
  out = ModelStatusEntry{};
  out.id = spec.id;
  out.task = spec.task;
  out.subdir = spec.subdir;
  out.compute_units = spec.compute_units;
  out.license = spec.license;
  out.backend = spec.backend;
  const fs::path bundle = ctx.root / spec.subdir;
  out.bundle_dir = bundle.string();
  out.primary_path = (bundle / spec.primary_artifact).string();

  std::error_code ec;
  bool all_present = true;
  bool all_valid = true;

  for (const auto& entry : spec.required_entries) {
    const fs::path p = bundle / entry;
    if (ends_with(entry, ".mlmodelc")) {
      if (!fs::is_directory(p, ec)) {
        all_present = false;
        all_valid = false;
        out.missing_files.push_back(entry);
      } else {
        std::vector<std::string> mlc_issues;
        if (!verify_mlmodelc_dir(p, mlc_issues)) {
          all_valid = false;
          out.issues.insert(out.issues.end(), mlc_issues.begin(), mlc_issues.end());
        }
      }
    } else {
      if (!fs::is_regular_file(p, ec) || fs::file_size(p, ec) == 0) {
        all_present = false;
        all_valid = false;
        out.missing_files.push_back(entry);
      }
    }
  }

  // Known static SHA256 checks for required files regardless of manifest.
  if (spec.id == "sam31") {
    const fs::path vocab = bundle / "bpe_simple_vocab_16e6.txt.gz";
    if (fs::is_regular_file(vocab, ec)) {
      std::string hex, herr;
      if (!verify_file_sha256(vocab, "924691ac288e54409236115652ad4aa250f48203de50a9e4722a6ecd48d6804a",
                              "bpe_simple_vocab_16e6.txt.gz", hex, herr)) {
        all_valid = false;
        out.issues.push_back("SHA256 mismatch on bpe_simple_vocab_16e6.txt.gz");
      }
    }
  }

  // WHY: hs-decide-1-flash has no CoreML bundle: every one of its seven files carries a pinned
  // WHY: digest, so a model half-downloaded or swapped on disk is reported missing/invalid.
  if (spec.id == "hs-decide-1-flash") {
    for (const auto& blob : decide_model_blobs()) {
      const fs::path p = bundle / blob.rel_path;
      if (!fs::is_regular_file(p, ec)) continue;
      std::string hex, herr;
      if (!verify_file_sha256(p, blob.expected_sha256, blob.rel_path, hex, herr)) {
        all_valid = false;
        out.issues.push_back("SHA256 mismatch on " + blob.rel_path);
      }
    }
  }

  // Check expected compiled weight.bin SHA256s for directly packaged CoreML models.
  if (const auto* recipe = find_recipe(spec.id)) {
    for (const auto& pkg : recipe->packages) {
      const fs::path wbin = bundle / pkg.compiled_name / "weights" / "weight.bin";
      for (const auto& blob : pkg.files) {
        if (blob.rel_path == "Data/com.apple.CoreML/weights/weight.bin" &&
            !blob.expected_sha256.empty() && fs::is_regular_file(wbin, ec)) {
          std::string hex, herr;
          if (!verify_file_sha256(wbin, blob.expected_sha256, pkg.compiled_name + "/weights/weight.bin", hex, herr)) {
            all_valid = false;
            out.issues.push_back("SHA256 mismatch on " + pkg.compiled_name + "/weights/weight.bin");
          }
        }
      }
    }
  }

  if (ctx.present) {
    if (!ctx.valid) {
      all_valid = false;
      out.issues.push_back("manifest.json is corrupted");
    } else if (ctx.models_obj) {
      const JsonVal* entry = ctx.models_obj->get(spec.id);
      if (entry && entry->is_obj()) {
        const JsonVal* artifacts = entry->get("artifacts");
        if (artifacts && artifacts->is_obj()) {
          for (const auto& kv : artifacts->obj) {
            if (!kv.second.is_str()) continue;
            const fs::path ap = bundle / kv.first;
            if (!fs::is_regular_file(ap, ec)) {
              all_valid = false;
              out.issues.push_back("manifest artifact missing: " + kv.first);
            } else {
              std::string hex, herr;
              if (!verify_file_sha256(ap, kv.second.str, kv.first, hex, herr)) {
                all_valid = false;
                out.issues.push_back("manifest SHA256 mismatch: " + kv.first);
              }
            }
          }
        }
      }
    }
  }

  out.installed = all_present && all_valid;
  out.verified = all_present && all_valid && ctx.present && ctx.valid &&
                 ctx.models_obj && ctx.models_obj->get(spec.id) != nullptr;
}

static bool curl_download(const std::string& url, const fs::path& dst, std::string& err) {
  std::error_code ec;
  fs::create_directories(dst.parent_path(), ec);
  const fs::path tmp = dst.string() + ".part." + std::to_string(long(::getpid()));
  fs::remove(tmp, ec);
  std::string cmd_out;
  int rc = -1;
  if (!run_subprocess("/usr/bin/curl",
                      {"-fsSL", "--retry", "3", "--retry-delay", "1", "-o", tmp.string(), url},
                      cmd_out, rc, err)) {
    fs::remove(tmp, ec);
    return false;
  }
  if (rc != 0) {
    fs::remove(tmp, ec);
    err = "curl failed (exit " + std::to_string(rc) + ") for " + url +
          (cmd_out.empty() ? "" : ": " + cmd_out);
    return false;
  }
  fs::rename(tmp, dst, ec);
  if (ec) {
    fs::remove(tmp, ec);
    err = "Failed to move downloaded file into place: " + ec.message();
    return false;
  }
  return true;
}

static fs::path find_in_cache(const fs::path& cache_dir,
                               const std::vector<std::string>& subdirs,
                               const std::string& rel_name,
                               bool want_dir) {
  if (cache_dir.empty()) return {};
  std::error_code ec;
  std::vector<fs::path> cands = {cache_dir / rel_name};
  for (const auto& sd : subdirs) {
    cands.push_back(cache_dir / sd / rel_name);
  }
  for (const auto& c : cands) {
    if (want_dir ? fs::is_directory(c, ec) : fs::is_regular_file(c, ec)) {
      return c;
    }
  }
  return {};
}

static bool copy_tree_overwrite(const fs::path& src, const fs::path& dst, std::string& err) {
  std::error_code ec;
  fs::remove_all(dst, ec);
  fs::create_directories(dst.parent_path(), ec);
  fs::copy(src, dst, fs::copy_options::recursive | fs::copy_options::overwrite_existing, ec);
  if (ec) {
    err = "Failed copying " + src.string() + " -> " + dst.string() + ": " + ec.message();
    return false;
  }
  return true;
}

static bool atomic_replace_dir(const fs::path& staged_dir, const fs::path& dst_dir, std::string& err) {
  std::error_code ec;
  fs::create_directories(dst_dir.parent_path(), ec);
  const fs::path backup = dst_dir.string() + ".bak." + std::to_string(long(::getpid()));
  fs::remove_all(backup, ec);
  bool had_existing = fs::exists(dst_dir, ec);
  if (had_existing) {
    fs::rename(dst_dir, backup, ec);
    if (ec) {
      err = "Failed moving existing directory " + dst_dir.string() + ": " + ec.message();
      return false;
    }
  }
  fs::rename(staged_dir, dst_dir, ec);
  if (ec) {
    if (had_existing) fs::rename(backup, dst_dir, ec);
    err = "Failed moving staged directory into " + dst_dir.string() + ": " + ec.message();
    return false;
  }
  if (had_existing) {
    fs::remove_all(backup, ec);
  }
  return true;
}

static void record_mlmodelc_hashes(const fs::path& bundle_dir,
                                   const std::string& mlc_name,
                                   std::map<std::string, std::string>& artifacts) {
  std::error_code ec;
  for (const char* rel : {"coremldata.bin", "metadata.json", "model.mil", "weights/weight.bin"}) {
    const fs::path p = bundle_dir / mlc_name / rel;
    if (fs::is_regular_file(p, ec)) {
      std::string hex, herr;
      if (ModelManager::sha256_file(p.string(), hex, herr)) {
        artifacts[mlc_name + "/" + rel] = hex;
      }
    }
  }
}

static std::string serialize_manifest(const std::map<std::string, JsonVal>& models_map) {
  std::ostringstream os;
  os << "{\n"
     << "  \"schema\": \"blazingtable-models-manifest\",\n"
     << "  \"version\": 1,\n"
     << "  \"blazingtable_version\": \"" << BLAZINGTABLE_VERSION << "\",\n"
     << "  \"models\": {\n";
  size_t idx = 0;
  for (const auto& [mid, val] : models_map) {
    if (idx++) os << ",\n";
    os << "    \"" << json_esc(mid) << "\": {\n"
       << "      \"id\": \"" << json_esc(val.get_s("id", mid)) << "\",\n"
       << "      \"task\": \"" << json_esc(val.get_s("task", "")) << "\",\n"
       << "      \"compute_units\": \"" << json_esc(val.get_s("compute_units", "")) << "\",\n"
       << "      \"license\": \"" << json_esc(val.get_s("license", "")) << "\"";
    const std::string src_sha = val.get_s("source_sha256", "");
    if (!src_sha.empty()) {
      os << ",\n      \"source_sha256\": \"" << json_esc(src_sha) << "\"";
    }
    os << ",\n      \"artifacts\": {\n";
    if (const auto* arts = val.get("artifacts"); arts && arts->is_obj()) {
      size_t aidx = 0;
      for (const auto& [k, v] : arts->obj) {
        if (!v.is_str()) continue;
        if (aidx++) os << ",\n";
        os << "        \"" << json_esc(k) << "\": \"" << json_esc(v.str) << "\"";
      }
    }
    os << "\n      }\n    }";
  }
  os << "\n  }\n}\n";
  return os.str();
}

}  // namespace

const std::vector<CanonicalModelSpec>& ModelManager::canonical_models() {
  static const std::vector<CanonicalModelSpec> kCanonicalModels = {
      {
          "sam31",
          "ai_mask",
          "sam31",
          "CPU_AND_GPU",
          "SAM License",
          "coreml_sam31_birefnet_gpu",
          "SAM3.1_ImageEncoder_FP16.mlmodelc",
          {"SAM3.1_ImageEncoder_FP16.mlmodelc",
           "SAM3.1_TextEncoder_FP16.mlmodelc",
           "SAM3.1_Detector_FP16.mlmodelc",
           "bpe_simple_vocab_16e6.txt.gz",
           "LICENSE"},
          {"SAM3.1_GeometryEncoder_FP16.mlmodelc"},
      },
      {
          "birefnet_v2",
          "ai_mask",
          "birefnet_v2",
          "CPU_AND_GPU",
          "MIT",
          "coreml_sam31_birefnet_gpu",
          "birefnet_v2_lite_1024_fp16.mlmodelc",
          {"birefnet_v2_lite_1024_fp16.mlmodelc", "LICENSE"},
          {},
      },
      {
          "ansel_raw_denoise",
          "ai_raw_denoise",
          "ansel_raw_denoise",
          "ALL",
          "GPL-3.0",
          "coreml_ansel_raw_ane",
          "ansel_raw_denoise_large_512.mlmodelc",
          {"ansel_raw_denoise_large_512.mlmodelc"},
          {},
      },
      {
          "scunet_rgb_denoise",
          "ai_denoise",
          "scunet_rgb_denoise",
          "CPU_AND_GPU",
          "Apache-2.0",
          "coreml_scunet_rgb_gpu",
          "scunet_color_real_psnr_256.mlmodelc",
          {"scunet_color_real_psnr_256.mlmodelc"},
          {},
      },
      {
          "realplksr_2x",
          "ai_upscale",
          "realplksr",
          "CPU_AND_GPU",
          "MIT",
          "coreml_realplksr_2x_gpu",
          "RealPLKSR-2x.mlmodelc",
          {"RealPLKSR-2x.mlmodelc", "LICENSE"},
          {},
      },
      {
          "realplksr_4x",
          "ai_upscale",
          "realplksr",
          "CPU_AND_GPU",
          "MIT",
          "coreml_realplksr_4x_gpu",
          "RealPLKSR-4x.mlmodelc",
          {"RealPLKSR-4x.mlmodelc", "LICENSE"},
          {},
      },
        {
            "hs-decide-1-flash",
          "decisional_cull",
          "hs-decide-1-flash",
          "GPU_MLX",
          "Apache-2.0",
          "mlx-q8",
          "model.safetensors",
          {"model.safetensors",
           "decision.json",
           "config.json",
           "tokenizer.json",
           "tokenizer_config.json",
           "preprocessor_config.json",
           "chat_template.jinja"},
          {},
      },
  };
  return kCanonicalModels;
}

const CanonicalModelSpec* ModelManager::find_canonical_model(const std::string& model_id) {
  for (const auto& m : canonical_models()) {
    if (m.id == model_id) return &m;
  }
  return nullptr;
}

std::string ModelManager::default_models_dir() {
  if (const char* env_d = std::getenv("BLAZINGTABLE_MODELS"); env_d && env_d[0]) {
    return env_d;
  }
  if (const char* home = std::getenv("HOME"); home && home[0]) {
    return (fs::path(home) / ".local" / "share" / "blazingtable" / "models").string();
  }
  return "/tmp/blazingtable/models";
}

/// WHY: never weakly_canonical() a venv's bin/python: it is a symlink to the base interpreter, so
/// WHY: resolving it drops the sibling pyvenv.cfg and the probe plus the helper lose the venv.
static std::string as_existing_path(const std::string& p) {
  std::error_code ec;
  if (fs::is_regular_file(p, ec)) {
    const fs::path abs = fs::absolute(p, ec);
    return fs::path(ec ? fs::path(p) : abs).lexically_normal().string();
  }
  return p;
}

/// Resolves the MLX interpreter that serves hs-decide-1-flash by running
/// tools/decide_worker.py: $BLAZINGTABLE_DECIDE_PYTHON, else the packaged mlx-venv.
std::string ModelManager::default_mlx_python() {
  if (const char* env_py = std::getenv("BLAZINGTABLE_DECIDE_PYTHON"); env_py && env_py[0]) {
    std::error_code ec;
    if (fs::is_regular_file(env_py, ec)) return as_existing_path(env_py);
    return env_py;
  }
  if (const char* home = std::getenv("HOME"); home && home[0]) {
    std::error_code ec;
    const fs::path candidate = fs::path(home) / ".local" / "share" / "blazingtable" / "mlx-venv" / "bin" / "python";
    if (fs::is_regular_file(candidate, ec)) return as_existing_path(candidate.string());
  }
  return {};
}

const std::vector<std::string>& ModelManager::mlx_runtime_modules() {
  static const std::vector<std::string> kModules = {"mlx", "mlx_vlm", "transformers", "PIL", "numpy",
                                                    "torch", "torchvision"};
  return kModules;
}

const std::vector<std::string>& ModelManager::mlx_runtime_packages() {
  // WHY: transformers 5 resolves the Qwen3-VL video sub-processor on AutoProcessor and the helper
  // WHY: asks the image processor for torch tensors, so torch and torchvision are runtime deps.
  static const std::vector<std::string> kPackages = {"mlx", "mlx-vlm", "transformers", "pillow",
                                                     "numpy", "torch", "torchvision"};
  return kPackages;
}

std::string ModelManager::mlx_venv_dir(const std::string& dir_override) {
  if (const char* env_v = std::getenv("BLAZINGTABLE_MLX_VENV"); env_v && env_v[0]) return env_v;
  if (!dir_override.empty()) {
    // WHY: a clean --dir override owns its sibling venv, but a parent that is the filesystem root
    // WHY: (or unresolvable) is never written into, so the packaged HOME venv stays the fallback.
    std::error_code ec;
    fs::path root(dir_override);
    if (root.is_relative()) root = fs::absolute(root, ec);
    const fs::path parent = root.has_parent_path() ? root.parent_path() : fs::path();
    if (!parent.empty() && parent.string() != parent.root_path().string()) {
      return (parent / "mlx-venv").string();
    }
  }
  if (const char* home = std::getenv("HOME"); home && home[0]) {
    return (fs::path(home) / ".local" / "share" / "blazingtable" / "mlx-venv").string();
  }
  return "/tmp/blazingtable/mlx-venv";
}

std::string ModelManager::resolve_mlx_python(const std::string& explicit_python,
                                             const std::string& dir_override) {
  if (!explicit_python.empty()) return as_existing_path(explicit_python);
  if (const char* env_py = std::getenv("BLAZINGTABLE_DECIDE_PYTHON"); env_py && env_py[0]) {
    return as_existing_path(env_py);
  }
  if (!dir_override.empty()) {
    std::error_code ec;
    const fs::path candidate = fs::path(mlx_venv_dir(dir_override)) / "bin" / "python";
    if (fs::is_regular_file(candidate, ec)) return as_existing_path(candidate.string());
  }
  return default_mlx_python();
}

// WHY: an interpreter that exists but lacks mlx / mlx-vlm would install weights the helper can
// WHY: never serve, so the runtime is probed by real imports instead of trusted by path.
static const char* kMlxProbeScript =
    "import importlib.util, sys\n"
    "missing = []\n"
    "for name in sys.argv[1:]:\n"
    "    try:\n"
    "        spec = importlib.util.find_spec(name)\n"
    "    except Exception:\n"
    "        spec = None\n"
    "    if spec is None:\n"
    "        missing.append(name)\n"
    "sys.stdout.write('MLX_PROBE_MISSING=' + ','.join(missing) + '\\n')\n";

// WHY: emitted hints are display-only copy-paste commands, so every dynamic path, id and package
// WHY: is POSIX single-quoted and can never expand $, backticks or shell metacharacters.
static std::string shell_quote(const std::string& s) {
  if (s.empty()) return "''";
  bool safe = true;
  for (unsigned char c : s) {
    const bool keep = (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') ||
                      c == '_' || c == '.' || c == '/' || c == ':' || c == '=' || c == '+' || c == '-';
    if (!keep) {
      safe = false;
      break;
    }
  }
  if (safe) return s;
  std::string out = "'";
  for (const char c : s) {
    if (c == '\'') {
      out += "'\\''";
    } else {
      out += c;
    }
  }
  out += "'";
  return out;
}

static std::string pip_name_for_module(const std::string& module) {
  if (module == "mlx_vlm") return "mlx-vlm";
  if (module == "PIL") return "pillow";
  return module;
}

static std::vector<std::string> split_csv(const std::string& s) {
  std::vector<std::string> out;
  std::string cur;
  for (char c : s) {
    if (c == ',') {
      if (!cur.empty()) out.push_back(cur);
      cur.clear();
    } else if (c != ' ' && c != '\n' && c != '\r' && c != '\t') {
      cur.push_back(c);
    }
  }
  if (!cur.empty()) out.push_back(cur);
  return out;
}

bool ModelManager::probe_mlx_runtime(const std::string& python,
                                     std::vector<std::string>& missing_modules,
                                     std::string& err) {
  missing_modules.clear();
  if (python.empty()) {
    err = "[MLX_RUNTIME_MISSING] No MLX Python interpreter resolved.";
    return false;
  }
  std::error_code ec;
  if (python.find('/') != std::string::npos && !fs::is_regular_file(python, ec)) {
    err = "[MLX_RUNTIME_MISSING] MLX Python interpreter '" + python + "' does not exist.";
    return false;
  }
  std::vector<std::string> args = {"-c", kMlxProbeScript};
  for (const auto& m : mlx_runtime_modules()) args.push_back(m);
  std::string out;
  int rc = -1;
  std::string launch_err;
  if (!run_subprocess(python, args, out, rc, launch_err)) {
    err = "[MLX_RUNTIME_MISSING] Cannot run MLX Python interpreter '" + python + "': " + launch_err;
    return false;
  }
  const std::string marker = "MLX_PROBE_MISSING=";
  const size_t pos = out.find(marker);
  if (rc != 0 || pos == std::string::npos) {
    err = "[MLX_RUNTIME_INVALID] MLX Python interpreter '" + python + "' failed the import probe (exit " +
          std::to_string(rc) + "): " + out;
    return false;
  }
  std::string line = out.substr(pos + marker.size());
  const size_t nl = line.find('\n');
  if (nl != std::string::npos) line = line.substr(0, nl);
  missing_modules = split_csv(line);
  if (missing_modules.empty()) return true;
  std::string mods;
  std::string pkgs;
  for (const auto& m : missing_modules) {
    if (!mods.empty()) mods += ", ";
    mods += m;
    if (!pkgs.empty()) pkgs += " ";
    pkgs += pip_name_for_module(m);
  }
  err = "[MLX_RUNTIME_INCOMPLETE] MLX Python interpreter '" + python +
        "' is missing required modules: " + mods +
        ". Install them with: " + shell_quote(python) + " -m pip install " + pkgs;
  return false;
}

std::string ModelManager::format_model_not_installed_error(const std::string& model_id,
                                                           const std::string& task,
                                                           const std::string& models_dir) {
  return "[MODEL_NOT_INSTALLED] Required model '" + model_id + "' for '" + task +
         "' is not installed in '" + models_dir +
         "'. Run: blazingtable models install --model " + shell_quote(model_id);
}

bool ModelManager::sha256_file(const std::string& path, std::string& hex_out, std::string& err) {
  std::ifstream ifs(path, std::ios::binary);
  if (!ifs) {
    err = "Cannot open file for SHA256: " + path;
    return false;
  }
  CC_SHA256_CTX ctx;
  CC_SHA256_Init(&ctx);
  std::array<char, 1 << 16> buf{};
  while (ifs) {
    ifs.read(buf.data(), std::streamsize(buf.size()));
    std::streamsize got = ifs.gcount();
    if (got > 0) CC_SHA256_Update(&ctx, buf.data(), CC_LONG(got));
  }
  if (ifs.bad()) {
    err = "IO error reading file for SHA256: " + path;
    return false;
  }
  unsigned char digest[CC_SHA256_DIGEST_LENGTH];
  CC_SHA256_Final(digest, &ctx);
  static constexpr char kHex[] = "0123456789abcdef";
  hex_out.resize(CC_SHA256_DIGEST_LENGTH * 2);
  for (size_t i = 0; i < CC_SHA256_DIGEST_LENGTH; ++i) {
    hex_out[2 * i] = kHex[(digest[i] >> 4) & 0xF];
    hex_out[2 * i + 1] = kHex[digest[i] & 0xF];
  }
  return true;
}

bool ModelManager::resolve_model_bundle(const std::string& model_id,
                                        const std::string& task,
                                        ModelBundlePaths& out,
                                        std::string& err,
                                        const std::string& dir_override) {
  out = ModelBundlePaths{};
  const std::string root = dir_override.empty() ? default_models_dir() : dir_override;
  const CanonicalModelSpec* spec = find_canonical_model(model_id);
  if (!spec) {
    err = "[MODEL_NOT_INSTALLED] Unknown canonical model '" + model_id + "' for '" + task + "'.";
    return false;
  }

  std::error_code ec;
  const ManifestContext ctx = load_manifest_context(fs::path(root));
  ModelStatusEntry status;
  inspect_model_status(*spec, ctx, status);
  if (!status.installed) {
    err = format_model_not_installed_error(model_id, task.empty() ? spec->task : task, root);
    if (!status.issues.empty()) {
      err += " (" + status.issues.front() + ")";
    }
    return false;
  }

  out.model_id = spec->id;
  out.models_root = root;
  out.bundle_dir = status.bundle_dir;
  out.compute_units = spec->compute_units;
  out.primary_path = status.primary_path;
  out.named_paths["primary"] = status.primary_path;

  const fs::path bundle(status.bundle_dir);
  for (const auto& entry : spec->required_entries) {
    const std::string full = (bundle / entry).string();
    out.named_paths[entry] = full;
    if (ends_with(entry, ".mlmodelc")) {
      out.compiled_model_paths.push_back(full);
    }
  }
  for (const auto& entry : spec->optional_entries) {
    const fs::path opt = bundle / entry;
    if (fs::exists(opt, ec)) {
      out.named_paths[entry] = opt.string();
      if (ends_with(entry, ".mlmodelc")) {
        out.compiled_model_paths.push_back(opt.string());
      }
    }
  }
  return true;
}

bool ModelManager::resolve_compiled_model(const std::string& model_id,
                                          std::string& out_path,
                                          std::string& out_err,
                                          const std::string& dir_override) {
  ModelBundlePaths bundle;
  const CanonicalModelSpec* spec = find_canonical_model(model_id);
  const std::string task = spec ? spec->task : "ai";
  if (!resolve_model_bundle(model_id, task, bundle, out_err, dir_override)) {
    out_path.clear();
    return false;
  }
  out_path = bundle.primary_path;
  return true;
}

ModelListReport ModelManager::list_models(const std::string& dir_override,
                                          const std::string& python_override) {
  ModelListReport report;
  report.models_dir = dir_override.empty() ? default_models_dir() : dir_override;
  report.mlx_python = resolve_mlx_python(python_override, dir_override);

  const ManifestContext ctx = load_manifest_context(fs::path(report.models_dir));
  for (const auto& spec : canonical_models()) {
    ModelStatusEntry entry;
    inspect_model_status(spec, ctx, entry);
    report.models.push_back(std::move(entry));
  }
  return report;
}

ModelVerifyReport ModelManager::verify_models(const std::string& model_filter,
                                              const std::string& dir_override,
                                              const std::string& python_override) {
  ModelVerifyReport report;
  report.models_dir = dir_override.empty() ? default_models_dir() : dir_override;
  report.mlx_python = resolve_mlx_python(python_override, dir_override);

  const bool all = model_filter.empty() || model_filter == "all";
  if (!all && !find_canonical_model(model_filter)) {
    report.ok = false;
    report.error = "Unknown model id '" + model_filter + "'";
    return report;
  }

  const ManifestContext ctx = load_manifest_context(fs::path(report.models_dir));
  for (const auto& spec : canonical_models()) {
    if (!all && spec.id != model_filter) continue;
    ModelStatusEntry entry;
    inspect_model_status(spec, ctx, entry);
    if (!entry.installed || !entry.verified) {
      report.ok = false;
      if (report.error.empty()) {
        report.error = format_model_not_installed_error(spec.id, spec.task, report.models_dir);
        if (!entry.issues.empty()) report.error += " (" + entry.issues.front() + ")";
      }
    }
    report.models.push_back(std::move(entry));
  }
  return report;
}

// WHY: the download / digest / manifest body runs unchanged for real installs; the MLX runtime
// WHY: preflight, venv bootstrap and the --dry-run plan live in ModelManager::install_models.
// WHY: hs-decide-1-flash needs a Python runtime the installer can hand to the resident helper,
// WHY: so one command leaves a working mlx-venv instead of failing on a missing interpreter.
static bool bootstrap_mlx_venv(const std::string& venv_dir,
                               const std::string& venv_python,
                               std::ostringstream& log,
                               std::string& err) {
  const fs::path vdir(venv_dir);
  std::error_code ec;
  fs::create_directories(vdir.parent_path(), ec);
  if (ec) {
    err = "[MLX_VENV_BOOTSTRAP_FAILED] Cannot create " + vdir.parent_path().string() + ": " + ec.message();
    return false;
  }
  std::string bootstrap_py = "python3";
  if (const char* env_bp = std::getenv("BLAZINGTABLE_BOOTSTRAP_PYTHON"); env_bp && env_bp[0]) {
    bootstrap_py = env_bp;
  }
  log << "[mlx] Creating venv: " << shell_quote(bootstrap_py) << " -m venv " << shell_quote(venv_dir)
        << "\n";
  std::string out;
  int rc = -1;
  if (!run_subprocess(bootstrap_py, {"-m", "venv", venv_dir}, out, rc, err)) {
    err = "[MLX_VENV_BOOTSTRAP_FAILED] " + err;
    return false;
  }
  if (rc != 0) {
    err = "[MLX_VENV_BOOTSTRAP_FAILED] " + shell_quote(bootstrap_py) + " -m venv " +
          shell_quote(venv_dir) + " exited " + std::to_string(rc) + ": " + out;
    return false;
  }
  if (!fs::is_regular_file(venv_python, ec)) {
    err = "[MLX_VENV_BOOTSTRAP_FAILED] venv interpreter missing after creation: " + venv_python;
    return false;
  }
  std::vector<std::string> pip_args = {"-m", "pip", "install", "--disable-pip-version-check", "--no-input"};
  log << "[mlx] Installing runtime packages: " << venv_python;
  for (const auto& pkg : ModelManager::mlx_runtime_packages()) {
    pip_args.push_back(pkg);
    log << " " << pkg;
  }
  log << "\n";
  out.clear();
  rc = -1;
  if (!run_subprocess(venv_python, pip_args, out, rc, err)) {
    err = "[MLX_VENV_BOOTSTRAP_FAILED] " + err;
    return false;
  }
  if (rc != 0) {
    err = "[MLX_VENV_BOOTSTRAP_FAILED] " + shell_quote(venv_python) + " -m pip install exited " +
          std::to_string(rc) + ": " + out;
    return false;
  }
  log << "[mlx] Installed runtime packages into " << venv_dir << "\n";
  return true;
}

static bool install_models_core(const std::string& model_filter,
                                const std::string& dir_override,
                                const std::string& cache_dir,
                                const std::string& converter_python,
                                std::string& log_out,
                                std::string& err) {
  std::ostringstream log;
  const std::string root_str = dir_override.empty() ? ModelManager::default_models_dir() : dir_override;
  const fs::path root(root_str);
  const fs::path cache(cache_dir);
  const bool all = model_filter.empty() || model_filter == "all";

  std::vector<const CanonicalModelSpec*> targets;
  if (all) {
    for (const auto& m : ModelManager::canonical_models()) targets.push_back(&m);
  } else {
    const CanonicalModelSpec* spec = ModelManager::find_canonical_model(model_filter);
    if (!spec) {
      err = "Unknown model id '" + model_filter + "'";
      return false;
    }
    targets.push_back(spec);
  }

  std::error_code ec;
  fs::create_directories(root, ec);
  if (ec) {
    err = "Cannot create models directory '" + root.string() + "': " + ec.message();
    return false;
  }

  // Load any existing manifest so single-model installs preserve sibling entries.
  std::map<std::string, JsonVal> manifest_models;
  const fs::path manifest_path = root / "manifest.json";
  if (const ManifestContext existing = load_manifest_context(root);
      existing.models_obj && existing.models_obj->is_obj()) {
    manifest_models = existing.models_obj->obj;
  }

  std::string python_bin = converter_python;
  if (python_bin.empty()) {
    if (const char* env_py = std::getenv("BLAZINGTABLE_PYTHON"); env_py && env_py[0]) {
      python_bin = env_py;
    } else {
      python_bin = "python3";
    }
  }

  const fs::path staging_root = root / (".staging_" + std::to_string(long(::getpid())));
  auto cleanup_staging = [&]() {
    std::error_code cec;
    fs::remove_all(staging_root, cec);
  };

  for (const CanonicalModelSpec* spec : targets) {
    const ModelInstallRecipe* recipe = find_recipe(spec->id);
    if (!recipe) {
      cleanup_staging();
      err = "Internal error: missing install recipe for " + spec->id;
      return false;
    }
    const fs::path stage = staging_root / spec->id;
    const fs::path stage_pkg_dir = stage / "packages";
    const fs::path stage_out = stage / "out";
    fs::create_directories(stage_pkg_dir, ec);
    fs::create_directories(stage_out, ec);

    std::string source_sha256;
    std::map<std::string, std::string> artifact_hashes;

    if (recipe->uses_converter) {
      const std::string conv_script = find_converter_script();
      if (conv_script.empty()) {
        cleanup_staging();
        err = "Cannot locate convert_v090_models.py (searched <prefix>/share/blazingtable and tools/; "
              "set BLAZINGTABLE_CONVERTER_SCRIPT to override)";
        return false;
      }

      fs::path weight_src = find_in_cache(cache, {spec->subdir, "weights"}, recipe->raw_weight_filename, false);
      fs::path staged_weight = stage / recipe->raw_weight_filename;
      if (!weight_src.empty()) {
        fs::copy_file(weight_src, staged_weight, fs::copy_options::overwrite_existing, ec);
        if (ec) {
          cleanup_staging();
          err = "Failed copying cached weight " + weight_src.string() + ": " + ec.message();
          return false;
        }
        log << "[" << spec->id << "] Using cached weight: " << weight_src.string() << "\n";
      } else {
        log << "[" << spec->id << "] Downloading " << recipe->raw_weight_url << "\n";
        if (!curl_download(recipe->raw_weight_url, staged_weight, err)) {
          cleanup_staging();
          return false;
        }
      }

      std::string actual_sha;
      if (!verify_file_sha256(staged_weight, recipe->raw_weight_sha256,
                              recipe->raw_weight_filename, actual_sha, err)) {
        cleanup_staging();
        return false;
      }
      source_sha256 = actual_sha;
      log << "[" << spec->id << "] SHA256 verified: " << actual_sha << "\n";

      const fs::path mlpkg_path = stage_pkg_dir / recipe->converted_package_name;
      std::string py_out;
      int py_rc = -1;
      if (!run_subprocess(python_bin,
                          {conv_script,
                           "--model", spec->id,
                           "--input", staged_weight.string(),
                           "--output", mlpkg_path.string(),
                           "--verify-sha256"},
                          py_out, py_rc, err)) {
        cleanup_staging();
        return false;
      }
      if (py_rc != 0) {
        cleanup_staging();
        err = "Model conversion failed for '" + spec->id + "' (exit " + std::to_string(py_rc) + "): " + py_out;
        return false;
      }
      log << "[" << spec->id << "] Converted -> " << recipe->converted_package_name << "\n";

      if (!compile_mlpackage_coreml(mlpkg_path, stage_out, spec->id, err)) {
        cleanup_staging();
        return false;
      }
      log << "[" << spec->id << "] Compiled -> " << recipe->compiled_name << "\n";
    } else {
      for (const auto& pkg : recipe->packages) {
        const fs::path staged_pkg = stage_pkg_dir / pkg.package_name;
        fs::path cached_pkg = find_in_cache(cache, pkg.cache_subdirs, pkg.package_name, true);
        if (!cached_pkg.empty()) {
          if (!copy_tree_overwrite(cached_pkg, staged_pkg, err)) {
            cleanup_staging();
            return false;
          }
          log << "[" << spec->id << "] Using cached package: " << cached_pkg.string() << "\n";
        } else {
          for (const auto& blob : pkg.files) {
            log << "[" << spec->id << "] Downloading " << blob.url << "\n";
            if (!curl_download(blob.url, staged_pkg / blob.rel_path, err)) {
              cleanup_staging();
              return false;
            }
          }
        }

        for (const auto& blob : pkg.files) {
          const fs::path bf = staged_pkg / blob.rel_path;
          if (!fs::is_regular_file(bf, ec) || fs::file_size(bf, ec) == 0) {
            cleanup_staging();
            err = "Missing or empty CoreML package file: " + pkg.package_name + "/" + blob.rel_path;
            return false;
          }
          if (!blob.expected_sha256.empty()) {
            std::string actual_sha;
            if (!verify_file_sha256(bf, blob.expected_sha256,
                                    pkg.package_name + "/" + blob.rel_path, actual_sha, err)) {
              cleanup_staging();
              return false;
            }
            log << "[" << spec->id << "] Verified " << pkg.package_name << " SHA256: " << actual_sha << "\n";
          }
        }

        if (!compile_mlpackage_coreml(staged_pkg, stage_out, pkg.package_name, err)) {
          cleanup_staging();
          return false;
        }
        log << "[" << spec->id << "] Compiled -> " << pkg.compiled_name << "\n";
      }
    }

    // EXT: fetch/copy auxiliary files (BPE vocab, LICENSEs)
    std::vector<std::string> cache_dirs_for_aux = {spec->subdir};
    for (const auto& pkg : recipe->packages) {
      cache_dirs_for_aux.insert(cache_dirs_for_aux.end(), pkg.cache_subdirs.begin(), pkg.cache_subdirs.end());
    }
    for (const auto& aux : recipe->aux_files) {
      const fs::path dst_aux = stage_out / aux.rel_path;
      fs::path cached_aux = find_in_cache(cache, cache_dirs_for_aux, aux.rel_path, false);
      if (!cached_aux.empty()) {
        fs::copy_file(cached_aux, dst_aux, fs::copy_options::overwrite_existing, ec);
        if (ec) {
          cleanup_staging();
          err = "Failed copying cached auxiliary file " + cached_aux.string() + ": " + ec.message();
          return false;
        }
        log << "[" << spec->id << "] Using cached " << aux.rel_path << "\n";
      } else {
        log << "[" << spec->id << "] Downloading " << aux.url << "\n";
        if (!curl_download(aux.url, dst_aux, err)) {
          cleanup_staging();
          return false;
        }
      }
      if (!fs::is_regular_file(dst_aux, ec) || fs::file_size(dst_aux, ec) == 0) {
        cleanup_staging();
        err = "Missing or empty auxiliary file: " + aux.rel_path;
        return false;
      }
      if (!aux.expected_sha256.empty()) {
        std::string actual_sha;
        if (!verify_file_sha256(dst_aux, aux.expected_sha256, aux.rel_path, actual_sha, err)) {
          cleanup_staging();
          return false;
        }
      }
    }

    // Move artifacts into <root>/<spec->subdir>/.
    // Note realplksr_2x and realplksr_4x share subdir "realplksr", so move each artifact atomically
    // without wiping sibling artifacts in the shared subdir.
    const fs::path final_bundle = root / spec->subdir;
    fs::create_directories(final_bundle, ec);
    if (ec) {
      cleanup_staging();
      err = "Cannot create model directory " + final_bundle.string() + ": " + ec.message();
      return false;
    }

    for (const auto& entry : spec->required_entries) {
      const fs::path src_e = stage_out / entry;
      const fs::path dst_e = final_bundle / entry;
      if (ends_with(entry, ".mlmodelc")) {
        if (!atomic_replace_dir(src_e, dst_e, err)) {
          cleanup_staging();
          return false;
        }
        record_mlmodelc_hashes(final_bundle, entry, artifact_hashes);
      } else {
        fs::path tmp_f = dst_e.string() + ".tmp." + std::to_string(long(::getpid()));
        fs::copy_file(src_e, tmp_f, fs::copy_options::overwrite_existing, ec);
        if (ec) {
          cleanup_staging();
          err = "Failed staging auxiliary file " + entry + ": " + ec.message();
          return false;
        }
        fs::rename(tmp_f, dst_e, ec);
        if (ec) {
          fs::remove(tmp_f, ec);
          cleanup_staging();
          err = "Failed installing auxiliary file " + entry + ": " + ec.message();
          return false;
        }
        std::string hex, herr;
        if (ModelManager::sha256_file(dst_e.string(), hex, herr)) {
          artifact_hashes[entry] = hex;
        }
      }
    }

    JsonVal mentry;
    mentry.kind = JsonVal::Object;
    auto make_str = [](const std::string& s) {
      JsonVal v;
      v.kind = JsonVal::String;
      v.str = s;
      return v;
    };
    mentry.obj["id"] = make_str(spec->id);
    mentry.obj["task"] = make_str(spec->task);
    mentry.obj["compute_units"] = make_str(spec->compute_units);
    mentry.obj["license"] = make_str(spec->license);
    if (!source_sha256.empty()) mentry.obj["source_sha256"] = make_str(source_sha256);
    JsonVal arts;
    arts.kind = JsonVal::Object;
    for (const auto& [k, v] : artifact_hashes) {
      arts.obj[k] = make_str(v);
    }
    mentry.obj["artifacts"] = std::move(arts);
    manifest_models[spec->id] = std::move(mentry);
  }

  cleanup_staging();

  if (!write_text_file_atomic(manifest_path, serialize_manifest(manifest_models), err)) {
    return false;
  }
  log << "Wrote manifest: " << manifest_path.string() << "\n";
  log_out = log.str();
  return true;
}

bool ModelManager::install_models(const std::string& model_filter,
                                  const ModelInstallOptions& options,
                                  ModelInstallReport& report) {
  report = ModelInstallReport{};
  report.dry_run = options.dry_run;
  report.skip_venv = options.skip_venv;
  report.models_dir = options.dir_override.empty() ? default_models_dir() : options.dir_override;
  report.mlx_venv_dir = mlx_venv_dir(options.dir_override);
  report.mlx_python = resolve_mlx_python(options.python_override, options.dir_override);
  report.install_cmd = "blazingtable models install --model " + shell_quote(model_filter);
  if (!options.dir_override.empty()) report.install_cmd += " --dir " + shell_quote(options.dir_override);
  if (options.dry_run) report.install_cmd += " --dry-run";
  if (options.skip_venv) report.install_cmd += " --skip-venv";
  const std::string venv_python = (fs::path(report.mlx_venv_dir) / "bin" / "python").string();
  report.venv_bootstrap_cmd = "python3 -m venv " + shell_quote(report.mlx_venv_dir) + " && " +
                                  shell_quote(venv_python) + " -m pip install";
  for (const auto& pkg : mlx_runtime_packages()) {
    report.venv_bootstrap_cmd += " " + shell_quote(pkg);
  }

  const bool all = model_filter.empty() || model_filter == "all";
  std::vector<const CanonicalModelSpec*> targets;
  if (all) {
    for (const auto& m : canonical_models()) targets.push_back(&m);
  } else {
    const CanonicalModelSpec* spec = find_canonical_model(model_filter);
    if (!spec) {
      report.error = "Unknown model id '" + model_filter + "'";
      return false;
    }
    targets.push_back(spec);
  }
  bool mlx_target = false;
  for (const CanonicalModelSpec* spec : targets) {
    if (spec->backend == "mlx-q8") mlx_target = true;
  }

  auto append_download_plan = [&](std::ostringstream& os) {
    for (const CanonicalModelSpec* spec : targets) {
      const ModelInstallRecipe* recipe = find_recipe(spec->id);
      if (!recipe) {
        os << "[" << spec->id << "] no install recipe found\n";
        continue;
      }
      if (recipe->uses_converter) os << "[" << spec->id << "] would download " << recipe->raw_weight_url << "\n";
      for (const auto& pkg : recipe->packages) {
        for (const auto& blob : pkg.files) {
          os << "[" << spec->id << "] would download " << blob.url << "\n";
        }
      }
      for (const auto& aux : recipe->aux_files) {
        os << "[" << spec->id << "] would download " << aux.url << "\n";
      }
    }
    os << "would write manifest: " << (fs::path(report.models_dir) / "manifest.json").string() << "\n";
  };

  if (options.dry_run) {
    std::ostringstream plan;
    plan << "dry-run: no network, no disk writes\n";
    plan << "mlx-venv: " << report.mlx_venv_dir << "\n";
    if (!mlx_target) {
      plan << "mlx: not needed (no MLX model in this install)\n";
    } else if (options.skip_venv) {
      plan << "mlx: --skip-venv, pinned weights only, runtime validation skipped\n";
    } else if (report.mlx_python.empty()) {
      plan << "mlx: would run " << report.venv_bootstrap_cmd << "\n";
    } else {
      plan << "mlx: would probe " << report.mlx_python << " for modules:";
      for (const auto& m : mlx_runtime_modules()) plan << " " << m;
      plan << "\n";
    }
    append_download_plan(plan);
    report.log = plan.str();
    std::istringstream lines(report.log);
    std::string row;
    while (std::getline(lines, row)) {
      if (!row.empty()) report.planned.push_back(row);
    }
    report.ok = true;
    return true;
  }

  std::ostringstream pre;
  if (mlx_target) {
    if (options.skip_venv) {
      pre << "[mlx] --skip-venv: installing pinned weights only; venv at " << report.mlx_venv_dir
          << " is left untouched\n";
      if (!report.mlx_python.empty()) {
        std::vector<std::string> missing;
        std::string probe_err;
        if (!probe_mlx_runtime(report.mlx_python, missing, probe_err)) {
          pre << "[mlx] warning: " << probe_err << "\n";
        }
      }
    } else if (!report.mlx_python.empty()) {
      std::vector<std::string> missing;
      if (!probe_mlx_runtime(report.mlx_python, missing, report.error)) {
        report.log = pre.str();
        return false;
      }
      pre << "[mlx] Runtime OK: " << report.mlx_python << "\n";
    } else {
      if (!bootstrap_mlx_venv(report.mlx_venv_dir, venv_python, pre, report.error)) {
        report.log = pre.str();
        return false;
      }
      report.mlx_python = as_existing_path(venv_python);
      report.venv_bootstrapped = true;
      std::vector<std::string> missing;
      if (!probe_mlx_runtime(report.mlx_python, missing, report.error)) {
        report.log = pre.str();
        return false;
      }
      pre << "[mlx] Runtime OK: " << report.mlx_python << "\n";
    }
  }

  std::string core_log;
  const bool ok = install_models_core(model_filter, options.dir_override, options.cache_dir,
                                      options.python_override, core_log, report.error);
  report.log = pre.str() + core_log;
  report.ok = ok;
  return ok;
}

std::string format_models_list_json(const std::string& dir_override,
                                    const std::string& python_override) {
  const ModelListReport rep = ModelManager::list_models(dir_override, python_override);

  auto find_installed = [&](const std::string& id) -> bool {
    for (const auto& m : rep.models) {
      if (m.id == id) return m.installed;
    }
    return false;
  };
  const bool has_mask = find_installed("sam31") && find_installed("birefnet_v2");
  const bool has_raw = find_installed("ansel_raw_denoise");
  const bool has_rgb = find_installed("scunet_rgb_denoise");
  const bool has_up2 = find_installed("realplksr_2x");
  const bool has_up4 = find_installed("realplksr_4x");

  std::ostringstream os;
  os << "{\n"
     << "  \"version\": \"" << BLAZINGTABLE_VERSION << "\",\n"
     << "  \"onnx_runtime\": false,\n"
     << "  \"apple_silicon_native\": true,\n"
     << "  \"models_dir\": \"" << json_esc(rep.models_dir) << "\",\n"
     << "  \"mlx_python\": \"" << json_esc(rep.mlx_python) << "\",\n"
     << "  \"models\": [\n";
  for (size_t i = 0; i < rep.models.size(); ++i) {
    const auto& m = rep.models[i];
    if (i) os << ",\n";
    os << "    {\"id\":\"" << json_esc(m.id)
       << "\",\"task\":\"" << json_esc(m.task)
       << "\",\"backend\":\"" << json_esc(m.backend)
       << "\",\"compute_units\":\"" << json_esc(m.compute_units)
       << "\",\"license\":\"" << json_esc(m.license)
       << "\",\"installed\":" << (m.installed ? "true" : "false")
       << ",\"verified\":" << (m.verified ? "true" : "false")
       << ",\"path\":\"" << json_esc(m.primary_path) << "\"}";
  }
  os << "\n  ],\n  \"tasks\": [\n"
     << "    {\"task\":\"ai_mask\",\"active_backend\":\"coreml_sam31_birefnet_gpu\""
     << ",\"coreml_installed\":" << (has_mask ? "true" : "false")
     << ",\"coreml_executed\":" << (has_mask ? "true" : "false")
     << ",\"modes\":[\"subject\",\"background\",\"sky\",\"skin\",\"hair\",\"eyes\",\"teeth\",\"clothes\",\"point\",\"box\",\"text\",\"exemplar\"]},\n"
     << "    {\"task\":\"ai_raw_denoise\",\"active_backend\":\"coreml_ansel_raw_ane\""
     << ",\"coreml_installed\":" << (has_raw ? "true" : "false")
     << ",\"coreml_executed\":" << (has_raw ? "true" : "false")
     << ",\"cfa\":[\"bayer\",\"xtrans\"],\"stage\":\"pre_demosaic_cfa\"},\n"
     << "    {\"task\":\"ai_denoise\",\"active_backend\":\"coreml_scunet_rgb_gpu\""
     << ",\"coreml_installed\":" << (has_rgb ? "true" : "false")
     << ",\"coreml_executed\":" << (has_rgb ? "true" : "false")
     << ",\"stage\":\"post_demosaic_rgb\"},\n"
     << "    {\"task\":\"ai_upscale\",\"active_backend\":\"coreml_realplksr_2x_gpu\""
     << ",\"active_backends\":[\"coreml_realplksr_2x_gpu\",\"coreml_realplksr_4x_gpu\"]"
     << ",\"coreml_installed\":" << ((has_up2 || has_up4) ? "true" : "false")
     << ",\"coreml_executed\":" << ((has_up2 || has_up4) ? "true" : "false")
     << ",\"scales\":[2,4],\"recommended_sharpness\":0.0}\n"
     << "  ]\n}\n";
  return os.str();
}

}  // namespace bt
