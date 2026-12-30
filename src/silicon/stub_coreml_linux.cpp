/// Headless Linux silicon surface (P28-B5b): every Apple-only neural entry point fails loud.
///
/// A Linux build carries no CoreML, no ANE and no MLX helper: src/silicon/ane_engine.mm,
/// neural_denoise_sr.mm, sam31_*.mm and decisional_engine.mm are Apple
/// Objective-C++ translation units that simply do not exist there. This TU defines the
/// public symbols those TUs would have provided, and every inference or load entry point
/// returns false with the typed [MODEL_NOT_INSTALLED] diagnostic. Nothing here writes a
/// pixel, a mask or a score, and no excluded fallback model or non-neural path is ever
/// substituted.
///
/// Pure C++20, zero Apple headers: the same TU compiles on macOS and on Linux g++.

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <memory>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

#include "core/json.h"
#include "core/time_util.h"
#include "silicon/ane_engine.h"
#include "silicon/decisional_engine.h"
#include "silicon/model_manager.h"
#include "silicon/neural_denoise_sr.h"
#include "silicon/sam31_mask_engine.h"

namespace bt {
namespace {

/// WHY: one shared diagnostic so every Apple-only runner reports the same typed reason and a
/// WHY: caller can switch on the [MODEL_NOT_INSTALLED] prefix exactly like on macOS.
std::string coreml_unavailable(const std::string& model_id, const std::string& task) {
  return "[MODEL_NOT_INSTALLED] CoreML model '" + model_id + "' for '" + task +
         "' cannot run on this Linux build: there is no CoreML runtime, and no fallback "
         "inference is ever substituted.";
}

std::string json_quote(const std::string& s) {
  std::string out;
  out.reserve(s.size() + 2);
  out.push_back('"');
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
  out.push_back('"');
  return out;
}

std::string json_number(double value) {
  // SAFETY: JSON carries no nan/inf literals, so a non-finite caller value would emit text
  // SAFETY: every downstream JSON parser rejects; clamp it to zero instead.
  if (!std::isfinite(value)) return "0";
  char buf[64];
  std::snprintf(buf, sizeof(buf), "%.6g", value);
  return std::string(buf);
}

const char* kind_name(DecisionKind kind) {
  switch (kind) {
    case DecisionKind::Noul: return "noul";
    case DecisionKind::Score: return "score";
    case DecisionKind::Choice: return "choice";
  }
  return "noul";
}

std::atomic<bool>& scrub_flag() {
  static std::atomic<bool> flag{false};
  return flag;
}

std::mutex& scrub_mutex() {
  static std::mutex mutex;
  return mutex;
}

std::condition_variable& scrub_cv() {
  static std::condition_variable cv;
  return cv;
}

}  // namespace

/// ---------------------------------------------------------------------------
/// AI model catalog + mask export helpers (declared in silicon/ane_engine.h)
/// ---------------------------------------------------------------------------
std::string list_ai_models_json() {
  // WHY: the catalogue document is produced by the portable model manager, so the Linux and
  // WHY: macOS builds report the identical model list; per-model "installed" stays false on
  // WHY: Linux because no CoreML bundle can execute there.
  return format_models_list_json();
}

bool export_mask_png16(const std::string& out_path,
                       const float* mask_f32,
                       uint32_t width,
                       uint32_t height,
                       std::string& err) {
  if (!mask_f32 || width == 0 || height == 0) {
    err = "Invalid mask buffer for PNG export";
    return false;
  }
  // WHY: the Apple TU writes this through ImageIO; the Linux build has no writer here and
  // WHY: refuses with a typed code instead of emitting a look-alike file.
  err = "[MASK_EXPORT_UNSUPPORTED_ON_LINUX] export_mask_png16 needs the Apple ImageIO writer; '" +
        out_path + "' was not written.";
  return false;
}

bool export_mask_overlay_image(const std::string& out_path,
                               const uint8_t* bgra8_preview,
                               uint32_t preview_w,
                               uint32_t preview_h,
                               const float* mask_f32,
                               uint32_t mask_w,
                               uint32_t mask_h,
                               std::string& err,
                               uint32_t req_out_w,
                               uint32_t req_out_h) {
  (void)req_out_w;
  (void)req_out_h;
  if (!bgra8_preview || !mask_f32 || preview_w == 0 || preview_h == 0 || mask_w == 0 || mask_h == 0) {
    err = "Invalid buffers for mask overlay export";
    return false;
  }
  err = "[MASK_EXPORT_UNSUPPORTED_ON_LINUX] export_mask_overlay_image needs the Apple ImageIO "
        "writer; '" + out_path + "' was not written.";
  return false;
}

/// ---------------------------------------------------------------------------
/// NeuralDenoiseSrEngine (Ansel / SCUNet / RealPLKSR)
/// ---------------------------------------------------------------------------
struct NeuralDenoiseSrEngine::Impl {
  int unused = 0;
};

NeuralDenoiseSrEngine::NeuralDenoiseSrEngine() : impl_(std::make_unique<Impl>()) {}
NeuralDenoiseSrEngine::~NeuralDenoiseSrEngine() = default;

bool NeuralDenoiseSrEngine::run_ansel_raw_denoise_u16(const uint16_t* raw_in,
                                                      uint16_t* raw_out,
                                                      uint32_t raw_w,
                                                      uint32_t raw_h,
                                                      const RawImageInfo& raw_info,
                                                      const AiRawDenoiseParams& params,
                                                      std::string& out_backend,
                                                      double& out_ms,
                                                      std::string& err,
                                                      const std::string& models_dir_override) {
  (void)raw_in;
  (void)raw_out;
  (void)raw_w;
  (void)raw_h;
  (void)raw_info;
  (void)params;
  (void)models_dir_override;
  // SAFETY: raw_out is never touched, so a caller can not mistake an unwritten buffer for a
  // SAFETY: denoised frame; the failure is loud and typed instead.
  out_backend.clear();
  out_ms = 0.0;
  err = coreml_unavailable("ansel_raw_denoise", "ai_raw_denoise");
  return false;
}

bool NeuralDenoiseSrEngine::run_scunet_rgb_denoise_f4(const float* rgba_in,
                                                      float* rgba_out,
                                                      uint32_t width,
                                                      uint32_t height,
                                                      const AiRgbDenoiseParams& params,
                                                      std::string& out_backend,
                                                      double& out_ms,
                                                      std::string& err,
                                                      const std::string& models_dir_override,
                                                      float iso) {
  (void)rgba_in;
  (void)rgba_out;
  (void)width;
  (void)height;
  (void)params;
  (void)models_dir_override;
  (void)iso;
  out_backend.clear();
  out_ms = 0.0;
  err = coreml_unavailable("scunet_rgb_denoise", "ai_denoise");
  return false;
}

bool NeuralDenoiseSrEngine::run_realplksr_upscale_f4(const float* rgba_in,
                                                     float* rgba_out,
                                                     uint32_t width,
                                                     uint32_t height,
                                                     const AiUpscaleParams& params,
                                                     std::string& out_backend,
                                                     double& out_ms,
                                                     std::string& err,
                                                     const std::string& models_dir_override,
                                                     uint32_t out_w_override,
                                                     uint32_t out_h_override) {
  (void)rgba_in;
  (void)rgba_out;
  (void)width;
  (void)height;
  (void)params;
  (void)models_dir_override;
  (void)out_w_override;
  (void)out_h_override;
  out_backend.clear();
  out_ms = 0.0;
  err = coreml_unavailable(params.scale == 4 ? "realplksr_4x" : "realplksr_2x", "ai_upscale");
  return false;
}

void NeuralDenoiseSrEngine::clear_cache() {
  // WHY: nothing is ever cached on Linux, so there is no resident CoreML handle to release.
}

bool NeuralDenoiseSrEngine::prewarm_model(const std::string& model_id,
                                          const std::string& task,
                                          const std::string& models_dir_override,
                                          std::string* err) {
  (void)models_dir_override;
  const std::string message = coreml_unavailable(model_id, task);
  if (err != nullptr) *err = message;
  return false;
}

/// ---------------------------------------------------------------------------
/// Sam31ModelPaths / Sam31MaskEngine (CoreML SAM 3.1 + BiRefNet v2)
/// ---------------------------------------------------------------------------
/// WHY: the path layout is pure filesystem work, not CoreML, so it is identical on both
/// WHY: platforms and stays usable for diagnostics on a Linux build.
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

struct Sam31MaskEngine::Impl {
  Sam31ModelPaths paths;
};

Sam31MaskEngine::Sam31MaskEngine(Sam31ModelPaths paths)
    : impl_(std::make_unique<Impl>(Impl{std::move(paths)})) {}
Sam31MaskEngine::~Sam31MaskEngine() = default;

bool Sam31MaskEngine::validate_installed(std::string& err) const {
  // WHY: a complete CoreML bundle on disk still can not run here, so validation reports the
  // WHY: typed refusal instead of claiming the engine is usable.
  err = coreml_unavailable("sam31", "ai_mask");
  return false;
}

bool Sam31MaskEngine::ensure_loaded(std::string& err) {
  err = coreml_unavailable("sam31", "ai_mask");
  return false;
}

void Sam31MaskEngine::clear_frame_cache() {
  // WHY: no per-frame feature cache ever exists on Linux.
}

bool Sam31MaskEngine::prewarm_for_specs(const Sam31ModelPaths& paths,
                                        const std::vector<AiMaskSpec>& specs,
                                        std::string* err) {
  (void)paths;
  (void)specs;
  const std::string message = coreml_unavailable("sam31", "ai_mask");
  if (err != nullptr) *err = message;
  return false;
}

bool Sam31MaskEngine::precompute_frame_features(const uint8_t* upright_pixels,
                                                uint32_t upright_w,
                                                uint32_t upright_h,
                                                uint32_t channels,
                                                bool is_bgra,
                                                uint32_t exif_orientation,
                                                const std::vector<AiMaskSpec>& specs,
                                                Sam31FeaturePrecomputeResult& out,
                                                std::string& err) {
  (void)upright_pixels;
  (void)upright_w;
  (void)upright_h;
  (void)channels;
  (void)is_bgra;
  (void)exif_orientation;
  (void)specs;
  out = Sam31FeaturePrecomputeResult{};
  err = coreml_unavailable("sam31", "ai_mask");
  return false;
}

bool Sam31MaskEngine::compute_mask_upright_u8(const uint8_t* upright_pixels,
                                              uint32_t upright_w,
                                              uint32_t upright_h,
                                              uint32_t channels,
                                              bool is_bgra,
                                              uint32_t exif_orientation,
                                              uint32_t out_sensor_w,
                                              uint32_t out_sensor_h,
                                              const AiMaskSpec& spec,
                                              Sam31MaskResult& out,
                                              std::string& err,
                                              uint64_t frame_key,
                                              bool keep_upright_mask) {
  (void)upright_pixels;
  (void)upright_w;
  (void)upright_h;
  (void)channels;
  (void)is_bgra;
  (void)exif_orientation;
  (void)out_sensor_w;
  (void)out_sensor_h;
  (void)spec;
  (void)frame_key;
  (void)keep_upright_mask;
  // SAFETY: out stays empty, so a zero-filled mask can never be mistaken for a computed matte.
  out = Sam31MaskResult{};
  err = coreml_unavailable("sam31", "ai_mask");
  return false;
}

namespace {

bool clean_field(const std::string& text, bool allow_colon) {
  for (unsigned char c : text) {
    if (c == '\n' || c == '\r' || c == '\t') return false;
    if (c < 0x20) return false;
    if (!allow_colon && c == ':') return false;
  }
  if (text.find("IMGMARKERZQ") != std::string::npos) return false;
  return true;
}

bool clean_key(const std::string& key) {
  if (key.empty()) return false;
  for (unsigned char c : key) {
    if (c <= 0x20) return false;
    if (c == ':') return false;
    if (c == '"' || c == '\\') return false;
  }
  if (key.find("IMGMARKERZQ") != std::string::npos) return false;
  return true;
}

}  // namespace

DecisionRequestBuilder::DecisionRequestBuilder(std::string state_json)
    : state_json_(std::move(state_json)) {}

void DecisionRequestBuilder::fail(const std::string& message) {
  if (error_.empty()) error_ = message;
}

bool DecisionRequestBuilder::question_id_taken(const std::string& id) const {
  for (const auto& question : questions_) {
    if (question.id == id) return true;
  }
  return false;
}

void DecisionRequestBuilder::add_image_base64(const std::string& name, const std::string& base64) {
  if (!clean_key(name)) {
    fail("asset name '" + name + "' is not a plain identifier");
    return;
  }
  if (asset_paths_.count(name) != 0) {
    fail("asset '" + name + "' was added both as base64 and as a path");
    return;
  }
  if (base64.empty()) {
    fail("asset '" + name + "' has empty base64");
    return;
  }
  asset_base64_[name] = base64;
}

void DecisionRequestBuilder::add_image_path(const std::string& name,
                                            const std::string& relative_path) {
  if (!clean_key(name)) {
    fail("asset name '" + name + "' is not a plain identifier");
    return;
  }
  if (asset_base64_.count(name) != 0) {
    fail("asset '" + name + "' was added both as base64 and as a path");
    return;
  }
  if (relative_path.empty() || relative_path.front() == '/' ||
      relative_path.find("..") != std::string::npos) {
    fail("asset '" + name + "' needs a relative path without '..'");
    return;
  }
  asset_paths_[name] = relative_path;
}

void DecisionRequestBuilder::set_long_side(int long_side) { long_side_ = long_side; }
void DecisionRequestBuilder::set_fast(bool fast) { fast_ = fast; }

bool DecisionRequestBuilder::add_noul(const std::string& id, const std::string& instructions,
                                      const std::string& criteria_false,
                                      const std::string& criteria_true) {
  if (!clean_key(id)) {
    fail("question id '" + id + "' is not a plain identifier");
    return false;
  }
  if (question_id_taken(id)) {
    fail("question id '" + id + "' is already asked");
    return false;
  }
  if (instructions.empty() || !clean_field(instructions, true)) {
    fail("question '" + id + "' needs one-line instructions");
    return false;
  }
  if (!clean_field(criteria_false, true) || !clean_field(criteria_true, true)) {
    fail("question '" + id + "' has a criteria description with control characters");
    return false;
  }
  DecisionQuestion question;
  question.id = id;
  question.kind = DecisionKind::Noul;
  question.instructions = instructions;
  question.options = {"false", "true"};
  question.descriptions = {criteria_false, criteria_true};
  questions_.push_back(std::move(question));
  return true;
}

bool DecisionRequestBuilder::add_score(const std::string& id, const std::string& instructions,
                                       const std::vector<std::string>& levels) {
  if (!clean_key(id)) {
    fail("question id '" + id + "' is not a plain identifier");
    return false;
  }
  if (question_id_taken(id)) {
    fail("question id '" + id + "' is already asked");
    return false;
  }
  if (instructions.empty() || !clean_field(instructions, true)) {
    fail("question '" + id + "' needs one-line instructions");
    return false;
  }
  if (levels.size() < 2 || levels.size() > 10) {
    fail("question '" + id + "' needs 2 to 10 score levels");
    return false;
  }
  DecisionQuestion question;
  question.id = id;
  question.kind = DecisionKind::Score;
  question.instructions = instructions;
  for (size_t level = 0; level < levels.size(); ++level) {
    if (levels[level].empty() || !clean_field(levels[level], true)) {
      fail("question '" + id + "' has an empty or malformed score level");
      return false;
    }
    question.options.push_back(std::to_string(level));
    question.descriptions.push_back(levels[level]);
  }
  questions_.push_back(std::move(question));
  return true;
}

bool DecisionRequestBuilder::add_choice(const std::string& id, const std::string& instructions,
                                        const std::vector<std::pair<std::string, std::string>>& options,
                                        const std::string& escape_key,
                                        const std::string& escape_description) {
  if (!clean_key(id)) {
    fail("question id '" + id + "' is not a plain identifier");
    return false;
  }
  if (question_id_taken(id)) {
    fail("question id '" + id + "' is already asked");
    return false;
  }
  if (instructions.empty() || !clean_field(instructions, true)) {
    fail("question '" + id + "' needs one-line instructions");
    return false;
  }
  if (options.empty()) {
    fail("question '" + id + "' needs at least one option");
    return false;
  }
  if (options.size() + 2 > 255) {
    fail("question '" + id + "' has too many options");
    return false;
  }
  DecisionQuestion question;
  question.id = id;
  question.kind = DecisionKind::Choice;
  question.instructions = instructions;
  bool has_escape = false;
  for (const auto& [key, description] : options) {
    if (!clean_key(key)) {
      fail("question '" + id + "' has option key '" + key + "' that is not a plain identifier");
      return false;
    }
    if (!clean_field(description, true)) {
      fail("question '" + id + "' option '" + key + "' has control characters");
      return false;
    }
    for (const auto& existing : question.options) {
      if (existing == key) {
        fail("question '" + id + "' repeats option key '" + key + "'");
        return false;
      }
    }
    if (key == escape_key || key == "none_reject_all") has_escape = true;
    question.options.push_back(key);
    question.descriptions.push_back(description);
  }
  if (!has_escape && !escape_key.empty()) {
    if (!clean_key(escape_key)) {
      fail("question '" + id + "' has an escape key that is not a plain identifier");
      return false;
    }
    question.options.push_back(escape_key);
    question.descriptions.push_back(escape_description.empty() ? "none of these are usable"
                                                               : escape_description);
  }
  if (question.options.size() < 2) {
    fail("question '" + id + "' needs at least two options after the escape option");
    return false;
  }
  questions_.push_back(std::move(question));
  return true;
}

bool DecisionRequestBuilder::build(DecisionRequest& out, std::string& err) const {
  out = DecisionRequest{};
  if (!error_.empty()) {
    err = error_;
    return false;
  }
  if (state_json_.empty()) {
    err = "state_json is empty";
    return false;
  }
  JsonVal parsed;
  std::string parse_err;
  JsonParser parser(state_json_);
  if (!parser.parse(parsed, parse_err) ||
      !(parsed.is_obj() || parsed.is_arr() || parsed.is_str())) {
    err = "state_json is not a JSON object, array or string" +
          (parse_err.empty() ? std::string() : ": " + parse_err);
    return false;
  }
  if (questions_.empty()) {
    err = "a decisional request needs at least one question";
    return false;
  }
  if (asset_base64_.empty() && asset_paths_.empty()) {
    err = "a decisional request needs at least one image asset";
    return false;
  }
  std::string all_text = state_json_;
  for (const auto& question : questions_) {
    all_text += question.instructions;
    for (const auto& description : question.descriptions) all_text += description;
  }
  for (const auto& entry : asset_base64_) {
    if (all_text.find(entry.first) == std::string::npos) {
      err = "asset '" + entry.first + "' is named by no text";
      return false;
    }
  }
  for (const auto& entry : asset_paths_) {
    if (all_text.find(entry.first) == std::string::npos) {
      err = "asset '" + entry.first + "' is named by no text";
      return false;
    }
  }
  if (long_side_ < 64 || long_side_ > 2048) {
    err = "long_side must be between 64 and 2048";
    return false;
  }
  out.state_json = state_json_;
  out.questions = questions_;
  out.asset_base64 = asset_base64_;
  out.asset_paths = asset_paths_;
  out.long_side = long_side_;
  out.fast = fast_;
  return true;
}

/// ---------------------------------------------------------------------------
/// DecisionalEngine (resident hs-decide-1-flash MLX helper)
/// ---------------------------------------------------------------------------
// WHY: core/decision_backend.cpp is the one portable decision codec and links against the
// WHY: DecisionalEngine surface; on Linux the resident helper process can not exist, so the
// WHY: lifecycle calls refuse loudly while the pure threshold and audit-JSON code is the
// WHY: same code the macOS TU uses.

void route_decision_answer(DecisionKind kind, const std::vector<double>& probabilities,
                           double confidence, const DecisionCalibration& calibration,
                           DecisionRoute& out) {
  out = DecisionRoute{};
  if (kind == DecisionKind::Noul) {
    const double probability_yes = probabilities.size() == 2 ? probabilities[1] : confidence;
    const bool unresolved =
        probability_yes >= calibration.noul_low && probability_yes <= calibration.noul_high;
    out.low = calibration.noul_low;
    out.high = calibration.noul_high;
    out.confidence = probability_yes;
    out.unresolved = unresolved;
    out.route = unresolved ? "review" : "accept";
    out.reason = unresolved ? "noul_review_band" : "noul_confident";
    return;
  }
  const double minimum = kind == DecisionKind::Score ? calibration.score_min_confidence
                                                     : calibration.choice_min_confidence;
  const bool review = confidence < minimum;
  out.min_confidence = minimum;
  out.confidence = confidence;
  out.unresolved = review;
  out.route = review ? "review" : "accept";
  out.reason = std::string(kind == DecisionKind::Score ? "score" : "choice") +
               (review ? "_below_min_confidence" : "_confident");
}

std::string DecisionLog::to_json() const {
  std::string out = "{\"model\":" + json_quote(model_id) +
                    ",\"checkpoint_commit\":" + json_quote(checkpoint_commit) +
                    ",\"route\":" + json_quote(route) +
                    ",\"input_tokens\":" + std::to_string(input_tokens) +
                    ",\"output_tokens\":" + std::to_string(output_tokens) +
                    ",\"image_tokens\":" + std::to_string(image_tokens) +
                    ",\"long_side\":" + std::to_string(long_side) +
                    ",\"latency_ms\":" + json_number(latency_ms) +
                    ",\"weights_mb\":" + json_number(weights_mb) +
                    ",\"peak_metal_mb\":" + json_number(peak_metal_mb) + ",\"answers\":[";
  for (size_t index = 0; index < answers.size(); ++index) {
    const DecisionAnswer& answer = answers[index];
    if (index) out += ",";
    out += "{\"id\":" + json_quote(answer.question_id) + ",\"kind\":" + json_quote(kind_name(answer.kind)) +
           ",\"route\":" + json_quote(answer.route.route) +
           ",\"reason\":" + json_quote(answer.route.reason) +
           ",\"unresolved\":" + (answer.route.unresolved ? "true" : "false") +
           ",\"confidence\":" + json_number(answer.confidence) +
           ",\"threshold\":{\"low\":" + json_number(answer.route.low) +
           ",\"high\":" + json_number(answer.route.high) +
           ",\"min_confidence\":" + json_number(answer.route.min_confidence) + "}";
    if (answer.kind == DecisionKind::Noul) {
      out += ",\"noul\":" + json_number(answer.noul);
    } else if (answer.kind == DecisionKind::Score) {
      out += ",\"score\":" + json_number(answer.score);
    } else {
      out += ",\"choice\":" + json_quote(answer.choice);
    }
    out += ",\"probabilities\":{";
    for (size_t opt = 0; opt < answer.option_keys.size(); ++opt) {
      if (opt) out += ",";
      const double probability = opt < answer.probabilities.size() ? answer.probabilities[opt] : 0.0;
      out += json_quote(answer.option_keys[opt]) + ":" + json_number(probability);
    }
    out += "}}";
  }
  out += "]}";
  return out;
}

DecisionalEngine::DecisionalEngine() = default;

DecisionalEngine::~DecisionalEngine() = default;

DecisionalEngine& DecisionalEngine::shared() {
  static DecisionalEngine engine;
  return engine;
}

void DecisionalEngine::set_interactive_scrubbing(bool active) {
  {
    std::lock_guard<std::mutex> lock(scrub_mutex());
    scrub_flag().store(active, std::memory_order_release);
  }
  scrub_cv().notify_all();
}

bool DecisionalEngine::interactive_scrubbing() {
  return scrub_flag().load(std::memory_order_acquire);
}

bool DecisionalEngine::start(const Config& cfg, std::string& err) {
  cfg_ = cfg;
  // WHY: the helper is an MLX process the Apple build spawns on its GPU; on Linux it can not start,
  // WHY: so start() fails with the same [MODEL_NOT_INSTALLED] contract and stays stopped.
  running_.store(false);
  resident_.store(false);
  err = "[MODEL_NOT_INSTALLED] hs-decide-1-flash needs the Apple MLX helper (tools/decide_worker.py) "
        "and its weights; the Linux build provides no local decisional helper and no fallback "
        "model. Point BLAZINGTABLE_DECIDE_BACKEND=jev_http at a distant endpoint instead.";
  return false;
}

void DecisionalEngine::stop() {
  running_.store(false);
  resident_.store(false);
}

bool DecisionalEngine::running() const { return running_.load(); }
bool DecisionalEngine::resident() const { return resident_.load(); }

bool DecisionalEngine::infer(const DecisionRequest& req, DecisionOutcome& out) {
  (void)req;
  out = DecisionOutcome{};
  out.ok = false;
  out.code = "MODEL_NOT_INSTALLED";
  out.log.model_id = kModelId;
  out.log.checkpoint_commit = kCheckpointCommit;
  out.err = "[MODEL_NOT_INSTALLED] hs-decide-1-flash can not be served by the Linux build: "
            "there is no local MLX helper and no fallback model.";
  return false;
}

bool DecisionalEngine::batch_infer(const std::vector<DecisionRequest>& requests,
                                   std::vector<DecisionOutcome>& outcomes) {
  DecisionOutcome failure;
  const DecisionRequest empty;
  infer(empty, failure);
  outcomes.assign(requests.size(), failure);
  return false;
}

bool DecisionalEngine::evict(std::string* err_out) {
  // WHY: no weights are ever resident on Linux, so an eviction is a no-op success.
  if (err_out != nullptr) err_out->clear();
  return true;
}

bool DecisionalEngine::ping(std::string& out_json, std::string& err) {
  out_json.clear();
  err = "[MODEL_NOT_INSTALLED] hs-decide-1-flash has no local helper process on this Linux build.";
  return false;
}

std::string DecisionalEngine::last_log() const {
  std::lock_guard<std::mutex> lock(log_mutex_);
  return last_log_json_;
}

DecisionCalibration DecisionalEngine::calibration() const {
  std::lock_guard<std::mutex> lock(calibration_mutex_);
  return calibration_;
}

void DecisionalEngine::set_calibration(const DecisionCalibration& calibration) {
  std::lock_guard<std::mutex> lock(calibration_mutex_);
  calibration_ = calibration;
}

DecisionalStatus DecisionalEngine::status() const {
  DecisionalStatus s;
  s.model_id = kModelId;
  s.running = running_.load();
  s.resident = resident_.load();
  s.paused_for_scrub = interactive_scrubbing();
  s.cold_start_ms = cold_start_ms_.load();
  s.warm_infer_count = warm_infer_count_.load();
  return s;
}

std::string DecisionalEngine::status_light_json() const {
  const DecisionalStatus s = status();
  return "{\"model_id\":" + json_quote(s.model_id) +
         ",\"running\":" + (s.running ? "true" : "false") +
         ",\"resident\":" + (s.resident ? "true" : "false") +
         ",\"paused_for_scrub\":" + (s.paused_for_scrub ? "true" : "false") +
         ",\"cold_start_ms\":" + json_number(s.cold_start_ms) +
         ",\"warm_infer_count\":" + std::to_string(s.warm_infer_count) + "}";
}

DecisionalEngine::Config DecisionalEngine::config_from_env() {
  Config cfg;
  if (const char* md = std::getenv("BLAZINGTABLE_DECIDE_MODEL_DIR"); md && md[0]) cfg.model_dir = md;
  if (const char* py = std::getenv("BLAZINGTABLE_DECIDE_PYTHON"); py && py[0]) cfg.helper_python = py;
  if (const char* wk = std::getenv("BLAZINGTABLE_DECIDE_WORKER"); wk && wk[0]) cfg.helper_script = wk;
  if (const char* idle = std::getenv("BLAZINGTABLE_DECIDE_IDLE_EVICT_SEC"); idle && idle[0]) {
    char* end = nullptr;
    errno = 0;
    const long parsed = std::strtol(idle, &end, 10);
    if (errno == 0 && end && *end == '\0' && parsed >= 0 && parsed <= 86400) {
      cfg.idle_evict_sec = int(parsed);
    }
  }
  return cfg;
}

std::string DecisionalEngine::status_json() const {
  std::lock_guard<std::mutex> lock(io_mutex_);
  const DecisionCalibration calibration = this->calibration();
  std::string out = "{\"model\":" + json_quote(kModelId) + ",\"task\":" + json_quote(kTask) +
                    ",\"model_id\":" + json_quote(kModelId) +
                    ",\"backend\":" + json_quote(kBackend) +
                    ",\"checkpoint_commit\":" + json_quote(kCheckpointCommit) +
                    ",\"prompt_version\":" + std::to_string(kPromptVersion) +
                    ",\"bits\":" + std::to_string(bits_) +
                    ",\"running\":" + (running_.load() ? "true" : "false") +
                    ",\"resident\":" + (resident_.load() ? "true" : "false") +
                    ",\"paused_for_scrub\":" + (interactive_scrubbing() ? "true" : "false") +
                    ",\"interactive_scrubbing\":" + (interactive_scrubbing() ? "true" : "false") +
                    ",\"cold_start_ms\":" + json_number(cold_start_ms_.load()) +
                    ",\"idle_evict_sec\":" + std::to_string(cfg_.idle_evict_sec) +
                    ",\"long_side_default\":" + std::to_string(kDefaultLongSide) +
                    ",\"fast_long_side\":" + std::to_string(kFastLongSide) +
                    ",\"requests\":" + std::to_string(requests_) +
                    ",\"evictions\":" + std::to_string(evictions_) +
                    ",\"errors\":" + std::to_string(errors_) +
                    ",\"last_latency_ms\":" + json_number(last_latency_ms_) +
                    ",\"weights_mb\":" + json_number(last_weights_mb_) +
                    ",\"peak_metal_mb\":" + json_number(last_peak_metal_mb_) +
                    ",\"model_dir\":" + json_quote(model_dir_) +
                    ",\"helper_script\":" + json_quote(helper_script_) +
                    ",\"helper_python\":" + json_quote(helper_python_) +
                    ",\"calibration\":{\"noul\":{\"low\":" + json_number(calibration.noul_low) +
                    ",\"high\":" + json_number(calibration.noul_high) +
                    "},\"score\":{\"min_confidence\":" + json_number(calibration.score_min_confidence) +
                    "},\"choice\":{\"min_confidence\":" + json_number(calibration.choice_min_confidence) +
                    "}}}";
  return out;
}

}  // namespace bt
