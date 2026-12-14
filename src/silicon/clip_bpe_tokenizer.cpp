#include "silicon/clip_bpe_tokenizer.h"

#include <zlib.h>

#include <algorithm>
#include <cctype>
#include <climits>
#include <cstdlib>
#include <limits>
#include <string>
#include <vector>

namespace bt {

namespace {

std::string codepoint_to_utf8(uint32_t cp) {
  std::string out;
  if (cp <= 0x7Fu) {
    out.push_back(static_cast<char>(cp));
  } else if (cp <= 0x7FFu) {
    out.push_back(static_cast<char>(0xC0u | ((cp >> 6) & 0x1Fu)));
    out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
  } else if (cp <= 0xFFFFu) {
    out.push_back(static_cast<char>(0xE0u | ((cp >> 12) & 0x0Fu)));
    out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
    out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
  } else if (cp <= 0x10FFFFu) {
    out.push_back(static_cast<char>(0xF0u | ((cp >> 18) & 0x07u)));
    out.push_back(static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu)));
    out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
    out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
  }
  return out;
}

std::array<std::string, 256> build_bytes_to_unicode() {
  std::vector<int> bs;
  bs.reserve(256);
  for (int b = 33; b <= 126; ++b) bs.push_back(b);    // '!'..'~'
  for (int b = 161; b <= 172; ++b) bs.push_back(b);   // U+00A1..U+00AC
  for (int b = 174; b <= 255; ++b) bs.push_back(b);   // U+00AE..U+00FF
  std::vector<int> cs = bs;
  std::array<bool, 256> present{};
  for (int b : bs) present[size_t(b)] = true;
  int n = 0;
  for (int b = 0; b < 256; ++b) {
    if (!present[size_t(b)]) {
      bs.push_back(b);
      cs.push_back(256 + n);
      ++n;
    }
  }
  std::array<std::string, 256> table;
  for (size_t i = 0; i < bs.size(); ++i) {
    table[size_t(bs[i])] = codepoint_to_utf8(uint32_t(cs[i]));
  }
  return table;
}

std::string html_unescape_once(const std::string& s) {
  std::string out;
  out.reserve(s.size());
  for (size_t i = 0; i < s.size();) {
    if (s[i] == '&') {
      const size_t semi = s.find(';', i + 1);
      if (semi != std::string::npos && semi - i <= 12) {
        const std::string ent = s.substr(i + 1, semi - i - 1);
        if (ent == "amp") { out.push_back('&'); i = semi + 1; continue; }
        if (ent == "lt") { out.push_back('<'); i = semi + 1; continue; }
        if (ent == "gt") { out.push_back('>'); i = semi + 1; continue; }
        if (ent == "quot") { out.push_back('"'); i = semi + 1; continue; }
        if (ent == "apos" || ent == "#39" || ent == "#x27") { out.push_back('\''); i = semi + 1; continue; }
        if (!ent.empty() && ent[0] == '#') {
          unsigned long cp = 0;
          char* endp = nullptr;
          if (ent.size() >= 2 && (ent[1] == 'x' || ent[1] == 'X')) {
            cp = std::strtoul(ent.c_str() + 2, &endp, 16);
          } else {
            cp = std::strtoul(ent.c_str() + 1, &endp, 10);
          }
          if (endp && *endp == '\0' && cp > 0 && cp <= 0x10FFFFul) {
            out += codepoint_to_utf8(uint32_t(cp));
            i = semi + 1;
            continue;
          }
        }
      }
    }
    out.push_back(s[i++]);
  }
  return out;
}

// Matches CLIP `whitespace_clean(basic_clean(text)).lower()`:
// double HTML unescape, collapse whitespace runs to single ASCII space, trim, lowercase ASCII.
std::string clean_and_lower(const std::string& text) {
  const std::string unesc = html_unescape_once(html_unescape_once(text));
  std::string out;
  out.reserve(unesc.size());
  bool prev_space = true;
  for (unsigned char c : unesc) {
    if (std::isspace(c)) {
      if (!prev_space) {
        out.push_back(' ');
        prev_space = true;
      }
    } else {
      out.push_back(static_cast<char>(std::tolower(c)));
      prev_space = false;
    }
  }
  while (!out.empty() && out.back() == ' ') out.pop_back();
  return out;
}

inline bool is_ascii_alpha(unsigned char c) {
  return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z');
}

inline bool is_ascii_digit(unsigned char c) {
  return (c >= '0' && c <= '9');
}

inline bool is_ascii_word(unsigned char c) {
  return is_ascii_alpha(c) || is_ascii_digit(c) || c == '_';
}

// Exact scanner equivalent of OpenAI CLIP SimpleTokenizer regex on cleaned/lowercased text:
//   <\|startoftext\|>|<\|endoftext\|>|'s|'t|'re|'ve|'m|'ll|'d|[a-zA-Z]+|[0-9]|[^\s\w]+
std::vector<std::string> clip_pretokenize(const std::string& s) {
  std::vector<std::string> toks;
  const size_t n = s.size();
  size_t i = 0;
  while (i < n) {
    const unsigned char c = static_cast<unsigned char>(s[i]);
    if (std::isspace(c)) {
      ++i;
      continue;
    }
    if (s.compare(i, 15, "<|startoftext|>") == 0) {
      toks.emplace_back("<|startoftext|>");
      i += 15;
      continue;
    }
    if (s.compare(i, 13, "<|endoftext|>") == 0) {
      toks.emplace_back("<|endoftext|>");
      i += 13;
      continue;
    }
    if (c == '\'' && i + 1 < n) {
      const char c1 = s[i + 1];
      if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') {
        toks.emplace_back(s.substr(i, 2));
        i += 2;
        continue;
      }
      if (i + 2 < n) {
        const char c2 = s[i + 2];
        if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l')) {
          toks.emplace_back(s.substr(i, 3));
          i += 3;
          continue;
        }
      }
    }
    if (is_ascii_alpha(c)) {
      const size_t start = i;
      while (i < n && is_ascii_alpha(static_cast<unsigned char>(s[i]))) ++i;
      toks.emplace_back(s.substr(start, i - start));
      continue;
    }
    if (is_ascii_digit(c)) {
      toks.emplace_back(s.substr(i, 1));
      ++i;
      continue;
    }
    if (c == '_') {
      // In Python `re` with `[^\s\w]+`, '_' is in `\w` and not matched by any branch.
      ++i;
      continue;
    }
    // Non-whitespace, non-word punctuation/symbols run ([^\s\w]+)
    const size_t start = i;
    while (i < n) {
      const unsigned char ch = static_cast<unsigned char>(s[i]);
      if (std::isspace(ch) || is_ascii_word(ch)) break;
      ++i;
    }
    if (i > start) {
      toks.emplace_back(s.substr(start, i - start));
    } else {
      ++i;
    }
  }
  return toks;
}

inline std::string pair_key(const std::string& a, const std::string& b) {
  std::string k;
  k.reserve(a.size() + 1 + b.size());
  k.append(a);
  k.push_back('\0');
  k.append(b);
  return k;
}

}  // namespace

bool ClipBpeTokenizer::load_vocab_gz(const std::string& bpe_vocab_gz_path, std::string& err) {
  err.clear();
  loaded_ = false;
  encoder_.clear();
  bpe_ranks_.clear();
  {
    std::lock_guard<std::mutex> lk(cache_mu_);
    bpe_cache_.clear();
  }

  gzFile gz = gzopen(bpe_vocab_gz_path.c_str(), "rb");
  if (!gz) {
    err = "Cannot open CLIP BPE vocab file: " + bpe_vocab_gz_path;
    return false;
  }

  std::string content;
  content.reserve(4 * 1024 * 1024);
  char buf[65536];
  int nr = 0;
  while ((nr = gzread(gz, buf, sizeof(buf))) > 0) {
    content.append(buf, size_t(nr));
  }
  int zerr = Z_OK;
  const char* zmsg = gzerror(gz, &zerr);
  gzclose(gz);
  if (nr < 0) {
    err = "zlib read error on CLIP BPE vocab (" + bpe_vocab_gz_path + "): " +
          (zmsg ? zmsg : "unknown error");
    return false;
  }

  // Split into lines
  std::vector<std::string> lines;
  lines.reserve(262144);
  size_t pos = 0;
  while (pos <= content.size()) {
    size_t nl = content.find('\n', pos);
    if (nl == std::string::npos) nl = content.size();
    size_t len = nl - pos;
    if (len > 0 && content[pos + len - 1] == '\r') --len;
    lines.emplace_back(content.data() + pos, len);
    if (nl >= content.size()) break;
    pos = nl + 1;
  }

  // Exact OpenAI CLIP merge slice: merges = lines[1 : 49152 - 256 - 2 + 1] (48,894 merges)
  constexpr size_t kNumMerges = 49152u - 256u - 2u;  // 48894
  if (lines.size() < 1u + kNumMerges) {
    err = "Truncated CLIP BPE vocab file (" + bpe_vocab_gz_path + "): expected at least " +
          std::to_string(1u + kNumMerges) + " lines, got " + std::to_string(lines.size());
    return false;
  }

  byte_encoder_ = build_bytes_to_unicode();

  // Build vocab in exact OpenAI CLIP order:
  //   0..255:   bytes_to_unicode values in bs insertion order (not byte 0..255!)
  //   256..511: same + "</w>"
  //   512..49405: 48,894 merges
  //   49406:    "<|startoftext|>"
  //   49407:    "<|endoftext|>"
  std::vector<int> bs_order;
  bs_order.reserve(256);
  for (int b = 33; b <= 126; ++b) bs_order.push_back(b);
  for (int b = 161; b <= 172; ++b) bs_order.push_back(b);
  for (int b = 174; b <= 255; ++b) bs_order.push_back(b);
  std::array<bool, 256> seen{};
  for (int b : bs_order) seen[size_t(b)] = true;
  for (int b = 0; b < 256; ++b) {
    if (!seen[size_t(b)]) bs_order.push_back(b);
  }

  encoder_.reserve(50000);
  bpe_ranks_.reserve(kNumMerges + 1024);

  int32_t next_id = 0;
  for (int b : bs_order) {
    encoder_[byte_encoder_[size_t(b)]] = next_id++;
  }
  for (int b : bs_order) {
    encoder_[byte_encoder_[size_t(b)] + "</w>"] = next_id++;
  }

  for (size_t idx = 0; idx < kNumMerges; ++idx) {
    const std::string& line = lines[1u + idx];
    const size_t sp = line.find(' ');
    if (sp == std::string::npos) {
      err = "Malformed BPE merge line " + std::to_string(1u + idx) + " in " + bpe_vocab_gz_path;
      return false;
    }
    const std::string first = line.substr(0, sp);
    const std::string second = line.substr(sp + 1);
    bpe_ranks_[pair_key(first, second)] = static_cast<int32_t>(idx);
    encoder_[first + second] = next_id++;
  }

  encoder_["<|startoftext|>"] = next_id++;  // 49406
  encoder_["<|endoftext|>"] = next_id++;    // 49407

  {
    std::lock_guard<std::mutex> lk(cache_mu_);
    bpe_cache_["<|startoftext|>"] = {"<|startoftext|>"};
    bpe_cache_["<|endoftext|>"] = {"<|endoftext|>"};
  }

  loaded_ = true;
  return true;
}

std::vector<std::string> ClipBpeTokenizer::bpe(const std::string& token_utf8) const {
  {
    std::lock_guard<std::mutex> lk(cache_mu_);
    auto it = bpe_cache_.find(token_utf8);
    if (it != bpe_cache_.end()) return it->second;
  }

  // Split UTF-8 string into individual Unicode characters (each byte_encoder entry is 1 codepoint)
  std::vector<std::string> word;
  for (size_t i = 0; i < token_utf8.size();) {
    const unsigned char lead = static_cast<unsigned char>(token_utf8[i]);
    size_t clen = 1;
    if ((lead & 0xE0u) == 0xC0u) clen = 2;
    else if ((lead & 0xF0u) == 0xE0u) clen = 3;
    else if ((lead & 0xF8u) == 0xF0u) clen = 4;
    if (i + clen > token_utf8.size()) clen = token_utf8.size() - i;
    word.emplace_back(token_utf8.substr(i, clen));
    i += clen;
  }
  if (word.empty()) return {};
  word.back() += "</w>";

  if (word.size() > 1) {
    while (true) {
      int32_t best_rank = std::numeric_limits<int32_t>::max();
      std::string best_first, best_second;
      for (size_t i = 0; i + 1 < word.size(); ++i) {
        auto it = bpe_ranks_.find(pair_key(word[i], word[i + 1]));
        if (it != bpe_ranks_.end() && it->second < best_rank) {
          best_rank = it->second;
          best_first = word[i];
          best_second = word[i + 1];
        }
      }
      if (best_rank == std::numeric_limits<int32_t>::max()) break;

      std::vector<std::string> next_word;
      next_word.reserve(word.size());
      for (size_t i = 0; i < word.size();) {
        if (i + 1 < word.size() && word[i] == best_first && word[i + 1] == best_second) {
          next_word.push_back(best_first + best_second);
          i += 2;
        } else {
          next_word.push_back(word[i]);
          ++i;
        }
      }
      word = std::move(next_word);
      if (word.size() == 1) break;
    }
  }

  {
    std::lock_guard<std::mutex> lk(cache_mu_);
    bpe_cache_[token_utf8] = word;
  }
  return word;
}

std::vector<int32_t> ClipBpeTokenizer::encode_raw(const std::string& text) const {
  std::vector<int32_t> ids;
  if (!loaded_) return ids;
  const std::string cleaned = clean_and_lower(text);
  const std::vector<std::string> pretoks = clip_pretokenize(cleaned);
  for (const std::string& tok : pretoks) {
    if (tok == "<|startoftext|>" || tok == "<|endoftext|>") {
      auto it = encoder_.find(tok);
      if (it != encoder_.end()) ids.push_back(it->second);
      continue;
    }
    std::string tok_enc;
    tok_enc.reserve(tok.size() * 2);
    for (unsigned char b : tok) {
      tok_enc += byte_encoder_[size_t(b)];
    }
    for (const std::string& piece : bpe(tok_enc)) {
      auto it = encoder_.find(piece);
      if (it != encoder_.end()) ids.push_back(it->second);
    }
  }
  return ids;
}

std::array<int32_t, ClipBpeTokenizer::kContextLength> ClipBpeTokenizer::encode_32(
    const std::string& text) const {
  std::array<int32_t, kContextLength> out{};
  if (!loaded_) return out;
  out[0] = kSotToken;
  const std::vector<int32_t> raw = encode_raw(text);
  const size_t count = std::min<size_t>(raw.size(), kContextLength - 2u);  // max 30 content tokens
  for (size_t i = 0; i < count; ++i) {
    out[1u + i] = raw[i];
  }
  out[1u + count] = kEotToken;
  return out;
}

}  // namespace bt
