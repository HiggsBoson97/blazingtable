#import <CoreML/CoreML.h>
#import <Foundation/Foundation.h>

#include "silicon/sam31_internal.h"

#include <filesystem>
#include <string>

namespace bt {
namespace sam31_detail {

std::string model_not_installed_error(const std::string& model_id,
                                      const std::string& task,
                                      const std::string& models_dir) {
  const std::string dir = models_dir.empty() ? std::string("~/.local/share/blazingtable/models") : models_dir;
  return "[MODEL_NOT_INSTALLED] Required model '" + model_id + "' for '" + task +
         "' is not installed in '" + dir +
         "'. Run: blazingtable models install --model " + model_id;
}

bool mode_needs_birefnet(const std::string& mode) {
  return mode == "subject" || mode == "background" || mode == "hair" || mode == "clothes";
}

bool mode_needs_text_detector(const std::string& mode) {
  return mode != "exemplar" && mode != "box" && mode != "point";
}

bool acquire_sam31_model(const std::string& path, const std::string& model_id,
                         const char* label, Sam31ModelLease& lease, std::string& err) {
  lease.release();
  AiModelSpec spec;
  spec.model_id = model_id;
  spec.task = "ai_mask";
  spec.path = path;
  spec.compute_units = "CPU_AND_GPU";
  if (!AiResidency::acquire(spec, lease.residency, err)) {
    if (err.empty()) {
      err = std::string("Failed to load CoreML model '") + label + "' from '" + path + "'";
    }
    return false;
  }
  lease.model = (__bridge MLModel*)lease.residency.model();
  return lease.model != nil;
}

bool validate_sam31_installed(const Sam31ModelPaths& paths, std::string& err) {
  namespace fs = std::filesystem;
  std::error_code ec;
  const bool sam_ok =
      !paths.image_encoder_mlmodelc.empty() && fs::exists(paths.image_encoder_mlmodelc, ec) &&
      !paths.text_encoder_mlmodelc.empty() && fs::exists(paths.text_encoder_mlmodelc, ec) &&
      !paths.detector_mlmodelc.empty() && fs::exists(paths.detector_mlmodelc, ec) &&
      !paths.bpe_vocab_gz.empty() && fs::exists(paths.bpe_vocab_gz, ec);
  if (!sam_ok) {
    err = model_not_installed_error("sam31", "ai_mask", paths.models_root);
    return false;
  }
  return true;
}

bool validate_birefnet_installed(const Sam31ModelPaths& paths, std::string& err) {
  namespace fs = std::filesystem;
  std::error_code ec;
  const bool biref_ok =
      !paths.birefnet_v2_mlmodelc.empty() && fs::exists(paths.birefnet_v2_mlmodelc, ec);
  if (!biref_ok) {
    err = model_not_installed_error("birefnet_v2", "ai_mask", paths.models_root);
    return false;
  }
  return true;
}

bool validate_installed(const Sam31ModelPaths& paths, std::string& err) {
  return validate_sam31_installed(paths, err) && validate_birefnet_installed(paths, err);
}

bool image_encoder_path_ok(const Sam31ModelPaths& paths, std::string& err) {
  namespace fs = std::filesystem;
  std::error_code ec;
  if (paths.image_encoder_mlmodelc.empty() || !fs::exists(paths.image_encoder_mlmodelc, ec)) {
    err = model_not_installed_error("sam31", "ai_mask", paths.models_root);
    return false;
  }
  return true;
}

bool validate_text_detector_paths(const Sam31ModelPaths& paths, std::string& err) {
  namespace fs = std::filesystem;
  std::error_code ec;
  const bool td_ok =
      !paths.text_encoder_mlmodelc.empty() && fs::exists(paths.text_encoder_mlmodelc, ec) &&
      !paths.detector_mlmodelc.empty() && fs::exists(paths.detector_mlmodelc, ec) &&
      !paths.bpe_vocab_gz.empty() && fs::exists(paths.bpe_vocab_gz, ec);
  if (!td_ok) {
    err = model_not_installed_error("sam31", "ai_mask", paths.models_root);
    return false;
  }
  return true;
}

bool acquire_image_encoder(const Sam31ModelPaths& paths, std::string& err, Sam31ModelLease& lease) {
  if (!image_encoder_path_ok(paths, err)) return false;
  return acquire_sam31_model(paths.image_encoder_mlmodelc, "sam31_image_encoder",
                             "SAM3.1_ImageEncoder_FP16", lease, err);
}

bool acquire_detector(const Sam31ModelPaths& paths, std::string& err, Sam31ModelLease& lease) {
  if (!validate_text_detector_paths(paths, err)) return false;
  return acquire_sam31_model(paths.detector_mlmodelc, "sam31_detector",
                             "SAM3.1_Detector_FP16", lease, err);
}

bool acquire_text_encoder(const Sam31ModelPaths& paths, ClipBpeTokenizer& tokenizer, std::string& err,
                          Sam31ModelLease& lease) {
  if (!validate_text_detector_paths(paths, err)) return false;
  if (!tokenizer.is_loaded() && !tokenizer.load_vocab_gz(paths.bpe_vocab_gz, err)) {
    return false;
  }
  return acquire_sam31_model(paths.text_encoder_mlmodelc, "sam31_text_encoder",
                             "SAM3.1_TextEncoder_FP16", lease, err);
}

bool acquire_birefnet(const Sam31ModelPaths& paths, std::string& err, Sam31ModelLease& lease) {
  if (!validate_birefnet_installed(paths, err)) return false;
  return acquire_sam31_model(paths.birefnet_v2_mlmodelc, "birefnet_v2",
                             "birefnet_v2_lite_1024_fp16", lease, err);
}

/// Forces every required bundle to compile + load once, then drops the lease so
/// the models stay resident (warm) and evictable under the budget policy.
bool prewarm_models(const Sam31ModelPaths& paths, ClipBpeTokenizer& tokenizer, std::string& err) {
  Sam31ModelLease lease;
  if (!acquire_image_encoder(paths, err, lease)) return false;
  if (!acquire_detector(paths, err, lease)) return false;
  if (!acquire_text_encoder(paths, tokenizer, err, lease)) return false;
  if (!acquire_birefnet(paths, err, lease)) return false;
  lease.release();
  return true;
}

}  // namespace sam31_detail

Sam31ModelPaths Sam31ModelPaths::from_models_root(const std::string& models_root) {
  namespace fs = std::filesystem;
  Sam31ModelPaths p;
  p.models_root = models_root;
  const fs::path root(models_root);
  const fs::path sam = root / "sam31";
  p.image_encoder_mlmodelc = (sam / "SAM3.1_ImageEncoder_FP16.mlmodelc").string();
  p.text_encoder_mlmodelc = (sam / "SAM3.1_TextEncoder_FP16.mlmodelc").string();
  p.detector_mlmodelc = (sam / "SAM3.1_Detector_FP16.mlmodelc").string();
  p.geometry_encoder_mlmodelc = (sam / "SAM3.1_GeometryEncoder_FP16.mlmodelc").string();
  p.bpe_vocab_gz = (sam / "bpe_simple_vocab_16e6.txt.gz").string();
  p.birefnet_v2_mlmodelc = (root / "birefnet_v2" / "birefnet_v2_lite_1024_fp16.mlmodelc").string();
  return p;
}

}  // namespace bt
