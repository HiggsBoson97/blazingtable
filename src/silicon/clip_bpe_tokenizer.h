#pragma once

#include <array>
#include <cstdint>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace bt {

// Pure C++17 + zlib exact OpenAI CLIP BPE tokenizer matching Meta SAM 3 / 3.1
// TextEncoder input (`token_ids [1, 32] int32`, SOT=49406, EOT=49407, zero-padded).
class ClipBpeTokenizer {
 public:
  static constexpr int32_t kSotToken = 49406;
  static constexpr int32_t kEotToken = 49407;
  static constexpr std::size_t kContextLength = 32;

  ClipBpeTokenizer() = default;

  // Loads `bpe_simple_vocab_16e6.txt.gz` via zlib. Thread-safe once loaded.
  bool load_vocab_gz(const std::string& bpe_vocab_gz_path, std::string& err);
  bool is_loaded() const { return loaded_; }

  // Encodes text into the exact 32-token CLIP BPE sequence expected by
  // SAM3.1_TextEncoder_FP16 (`[SOT, ...tokens..., EOT, 0, ...]`).
  std::array<int32_t, kContextLength> encode_32(const std::string& text) const;

  // Encodes text into raw BPE token IDs without SOT/EOT/padding.
  std::vector<int32_t> encode_raw(const std::string& text) const;

 private:
  std::vector<std::string> bpe(const std::string& token_utf8) const;

  bool loaded_ = false;
  std::array<std::string, 256> byte_encoder_{};
  std::unordered_map<std::string, int32_t> encoder_;
  std::unordered_map<std::string, int32_t> bpe_ranks_;  // key = first + '\0' + second
  mutable std::mutex cache_mu_;
  mutable std::unordered_map<std::string, std::vector<std::string>> bpe_cache_;
};

}  // namespace bt
