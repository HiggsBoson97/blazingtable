// Studio Kernel — append-only hash-chained NDJSON provenance ledger.

#include "studio/edit_ledger.h"

#include "studio/grade_graph.h"

#include <cctype>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <sstream>

#include <fcntl.h>
#include <unistd.h>

namespace bt {
namespace studio {
namespace {

constexpr const char* kLedgerTag = "blazingtable.studio/ledger_entry/v1";

std::string json_escape_local(const std::string& s) {
  std::string out;
  out.reserve(s.size() + 8);
  for (char c : s) {
    switch (c) {
      case '"': out += "\\\""; break;
      case '\\': out += "\\\\"; break;
      case '\n': out += "\\n"; break;
      case '\r': out += "\\r"; break;
      case '\t': out += "\\t"; break;
      default:
        if (static_cast<unsigned char>(c) < 0x20) {
          char buf[8];
          std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned char>(c));
          out += buf;
        } else {
          out.push_back(c);
        }
    }
  }
  return out;
}

// Minimal strict JSON object parser sufficient for the ledger's flat schema.
struct FlatJson {
  std::map<std::string, std::string> strings;
  std::map<std::string, uint64_t> numbers;
  std::map<std::string, bool> bools;
  std::map<std::string, std::vector<std::string>> arrays;
};

bool parse_flat_object(const std::string& text, FlatJson& out, std::string& err) {
  size_t i = 0;
  auto ws = [&]() {
    while (i < text.size() && (text[i] == ' ' || text[i] == '\t' || text[i] == '\n' || text[i] == '\r')) ++i;
  };
  auto parse_string = [&](std::string& s) -> bool {
    if (i >= text.size() || text[i] != '"') return false;
    ++i;
    std::string acc;
    while (i < text.size()) {
      const char c = text[i++];
      if (c == '"') {
        s = acc;
        return true;
      }
      if (c == '\\') {
        if (i >= text.size()) return false;
        const char e = text[i++];
        switch (e) {
          case '"': acc.push_back('"'); break;
          case '\\': acc.push_back('\\'); break;
          case '/': acc.push_back('/'); break;
          case 'b': acc.push_back('\b'); break;
          case 'f': acc.push_back('\f'); break;
          case 'n': acc.push_back('\n'); break;
          case 'r': acc.push_back('\r'); break;
          case 't': acc.push_back('\t'); break;
          case 'u': {
            if (i + 4 > text.size()) return false;
            unsigned code = 0;
            for (int k = 0; k < 4; ++k) {
              const char h = text[i++];
              code <<= 4;
              if (h >= '0' && h <= '9') code |= static_cast<unsigned>(h - '0');
              else if (h >= 'a' && h <= 'f') code |= static_cast<unsigned>(h - 'a' + 10);
              else if (h >= 'A' && h <= 'F') code |= static_cast<unsigned>(h - 'A' + 10);
              else return false;
            }
            // UTF-16 surrogate pair (an emoji / astral code point above the BMP)
            // -> one 4-byte UTF-8 sequence. The high surrogate must be followed
            // by a low surrogate escape ("\\uXXXX\\uXXXX").
            if (code >= 0xD800 && code <= 0xDBFF) {
              if (i + 6 > text.size() || text[i] != '\\' || text[i + 1] != 'u') return false;
              i += 2;
              unsigned low = 0;
              for (int k = 0; k < 4; ++k) {
                const char h = text[i++];
                low <<= 4;
                if (h >= '0' && h <= '9') low |= static_cast<unsigned>(h - '0');
                else if (h >= 'a' && h <= 'f') low |= static_cast<unsigned>(h - 'a' + 10);
                else if (h >= 'A' && h <= 'F') low |= static_cast<unsigned>(h - 'A' + 10);
                else return false;
              }
              if (low < 0xDC00 || low > 0xDFFF) return false;  // lone high surrogate
              code = 0x10000u + ((code - 0xD800u) << 10) + (low - 0xDC00u);
            } else if (code >= 0xDC00 && code <= 0xDFFF) {
              return false;  // lone low surrogate
            }
            // Correct UTF-8 width by code point, never by "3 bytes or nothing".
            if (code <= 0x7Fu) {
              acc.push_back(static_cast<char>(code));
            } else if (code <= 0x7FFu) {
              acc.push_back(static_cast<char>(0xC0u | (code >> 6)));
              acc.push_back(static_cast<char>(0x80u | (code & 0x3Fu)));
            } else if (code <= 0xFFFFu) {
              acc.push_back(static_cast<char>(0xE0u | (code >> 12)));
              acc.push_back(static_cast<char>(0x80u | ((code >> 6) & 0x3Fu)));
              acc.push_back(static_cast<char>(0x80u | (code & 0x3Fu)));
            } else {
              acc.push_back(static_cast<char>(0xF0u | (code >> 18)));
              acc.push_back(static_cast<char>(0x80u | ((code >> 12) & 0x3Fu)));
              acc.push_back(static_cast<char>(0x80u | ((code >> 6) & 0x3Fu)));
              acc.push_back(static_cast<char>(0x80u | (code & 0x3Fu)));
            }
            break;
          }
          default:
            return false;
        }
        continue;
      }
      acc.push_back(c);
    }
    return false;
  };

  ws();
  if (i >= text.size() || text[i] != '{') {
    err = "ledger entry is not a JSON object";
    return false;
  }
  ++i;
  ws();
  if (i < text.size() && text[i] == '}') {
    ++i;
    return true;
  }
  while (i < text.size()) {
    std::string key;
    ws();
    if (!parse_string(key)) {
      err = "malformed ledger key";
      return false;
    }
    ws();
    if (i >= text.size() || text[i] != ':') {
      err = "missing ':' in ledger entry";
      return false;
    }
    ++i;
    ws();
    if (i >= text.size()) {
      err = "truncated ledger entry";
      return false;
    }
    if (text[i] == '"') {
      std::string v;
      if (!parse_string(v)) {
        err = "malformed ledger string value";
        return false;
      }
      out.strings[key] = v;
    } else if (text[i] == '[') {
      ++i;
      ws();
      std::vector<std::string> vals;
      if (i < text.size() && text[i] == ']') {
        ++i;
      } else {
        while (i < text.size()) {
          ws();
          std::string v;
          if (!parse_string(v)) {
            err = "malformed ledger array value";
            return false;
          }
          vals.push_back(v);
          ws();
          if (i < text.size() && text[i] == ',') {
            ++i;
            continue;
          }
          if (i < text.size() && text[i] == ']') {
            ++i;
            break;
          }
          err = "malformed ledger array";
          return false;
        }
      }
      out.arrays[key] = vals;
    } else if (text.compare(i, 4, "true") == 0) {
      out.bools[key] = true;
      i += 4;
    } else if (text.compare(i, 5, "false") == 0) {
      out.bools[key] = false;
      i += 5;
    } else {
      size_t start = i;
      while (i < text.size() && (std::isdigit(static_cast<unsigned char>(text[i])) || text[i] == '-')) ++i;
      if (start == i) {
        err = "malformed ledger number value";
        return false;
      }
      out.numbers[key] = std::strtoull(text.substr(start, i - start).c_str(), nullptr, 10);
    }
    ws();
    if (i < text.size() && text[i] == ',') {
      ++i;
      continue;
    }
    if (i < text.size() && text[i] == '}') {
      ++i;
      ws();
      if (i != text.size()) {
        err = "trailing characters after ledger entry";
        return false;
      }
      return true;
    }
    err = "malformed ledger object";
    return false;
  }
  err = "truncated ledger object";
  return false;
}

const char* const kKnownFields[] = {
    "schema_version", "seq",        "entry_hash",       "prev_entry_hash", "commit_hash",
    "parent_commit_hash", "branch", "actor_kind",       "actor_id",        "actor_model",
    "message", "changed_ops",       "render_key",       "timestamp_utc",   "prompt",
    "has_prompt"};

bool is_known_field(const std::string& k) {
  for (const char* f : kKnownFields) {
    if (k == f) return true;
  }
  return false;
}

}  // namespace

const char* ledger_error_name(LedgerError e) {
  switch (e) {
    case LedgerError::Ok: return "OK";
    case LedgerError::OpenFailed: return "LEDGER_OPEN_FAILED";
    case LedgerError::WriteFailed: return "LEDGER_WRITE_FAILED";
    case LedgerError::MalformedEntry: return "LEDGER_MALFORMED_ENTRY";
    case LedgerError::EmptyChain: return "LEDGER_EMPTY";
    case LedgerError::BrokenLink: return "LEDGER_BROKEN_LINK";
    case LedgerError::HashMismatch: return "LEDGER_HASH_MISMATCH";
    case LedgerError::SequenceGap: return "LEDGER_SEQUENCE_GAP";
    case LedgerError::UnknownField: return "LEDGER_UNKNOWN_FIELD";
  }
  return "LEDGER_UNKNOWN";
}

std::string canonical_entry_body(const LedgerEntry& e) {
  std::ostringstream os;
  os << "{\"schema_version\":" << e.schema_version;
  os << ",\"seq\":" << e.seq;
  os << ",\"commit_hash\":\"" << json_escape_local(e.commit_hash) << "\"";
  os << ",\"parent_commit_hash\":\"" << json_escape_local(e.parent_commit_hash) << "\"";
  os << ",\"branch\":\"" << json_escape_local(e.branch) << "\"";
  os << ",\"actor_kind\":\"" << json_escape_local(e.actor_kind) << "\"";
  os << ",\"actor_id\":\"" << json_escape_local(e.actor_id) << "\"";
  os << ",\"actor_model\":\"" << json_escape_local(e.actor_model) << "\"";
  os << ",\"message\":\"" << json_escape_local(e.message) << "\"";
  os << ",\"changed_ops\":[";
  for (size_t i = 0; i < e.changed_ops.size(); ++i) {
    if (i) os << ",";
    os << "\"" << json_escape_local(e.changed_ops[i]) << "\"";
  }
  os << "]";
  os << ",\"render_key\":\"" << json_escape_local(e.render_key) << "\"";
  os << ",\"timestamp_utc\":\"" << json_escape_local(e.timestamp_utc) << "\"";
  os << ",\"has_prompt\":" << (e.has_prompt ? "true" : "false");
  if (e.has_prompt) os << ",\"prompt\":\"" << json_escape_local(e.prompt) << "\"";
  os << "}";
  return os.str();
}

std::string compute_entry_hash(const LedgerEntry& e) {
  std::string pre;
  pre.reserve(160);
  pre += kLedgerTag;
  pre.push_back('\n');
  pre += "prev=" + e.prev_entry_hash + "\n";
  pre += canonical_entry_body(e);
  return sha256_hex(pre);
}

std::string serialize_entry_line(const LedgerEntry& e) {
  std::string body = canonical_entry_body(e);
  // Inject entry_hash + prev_entry_hash as leading fields (canonical, stable).
  std::ostringstream os;
  os << "{\"schema_version\":" << e.schema_version;
  os << ",\"seq\":" << e.seq;
  os << ",\"entry_hash\":\"" << e.entry_hash << "\"";
  os << ",\"prev_entry_hash\":\"" << e.prev_entry_hash << "\"";
  os << ",\"commit_hash\":\"" << json_escape_local(e.commit_hash) << "\"";
  os << ",\"parent_commit_hash\":\"" << json_escape_local(e.parent_commit_hash) << "\"";
  os << ",\"branch\":\"" << json_escape_local(e.branch) << "\"";
  os << ",\"actor_kind\":\"" << json_escape_local(e.actor_kind) << "\"";
  os << ",\"actor_id\":\"" << json_escape_local(e.actor_id) << "\"";
  os << ",\"actor_model\":\"" << json_escape_local(e.actor_model) << "\"";
  os << ",\"message\":\"" << json_escape_local(e.message) << "\"";
  os << ",\"changed_ops\":[";
  for (size_t i = 0; i < e.changed_ops.size(); ++i) {
    if (i) os << ",";
    os << "\"" << json_escape_local(e.changed_ops[i]) << "\"";
  }
  os << "]";
  os << ",\"render_key\":\"" << json_escape_local(e.render_key) << "\"";
  os << ",\"timestamp_utc\":\"" << json_escape_local(e.timestamp_utc) << "\"";
  os << ",\"has_prompt\":" << (e.has_prompt ? "true" : "false");
  if (e.has_prompt) os << ",\"prompt\":\"" << json_escape_local(e.prompt) << "\"";
  os << "}\n";
  (void)body;
  return os.str();
}

bool parse_entry_line(const std::string& line, LedgerEntry& out, std::string& err) {
  FlatJson fj;
  if (!parse_flat_object(line, fj, err)) return false;
  for (const auto& [k, _] : fj.strings) {
    (void)_;
    if (!is_known_field(k)) {
      err = std::string(ledger_error_name(LedgerError::UnknownField)) + ": unknown field '" + k + "'";
      return false;
    }
  }
  for (const auto& [k, _] : fj.numbers) {
    (void)_;
    if (!is_known_field(k)) {
      err = std::string(ledger_error_name(LedgerError::UnknownField)) + ": unknown field '" + k + "'";
      return false;
    }
  }
  for (const auto& [k, _] : fj.arrays) {
    (void)_;
    if (!is_known_field(k)) {
      err = std::string(ledger_error_name(LedgerError::UnknownField)) + ": unknown field '" + k + "'";
      return false;
    }
  }
  for (const auto& [k, _] : fj.bools) {
    (void)_;
    if (!is_known_field(k)) {
      err = std::string(ledger_error_name(LedgerError::UnknownField)) + ": unknown field '" + k + "'";
      return false;
    }
  }

  auto need_str = [&](const char* k, std::string& dst) -> bool {
    auto it = fj.strings.find(k);
    if (it == fj.strings.end()) {
      err = std::string(ledger_error_name(LedgerError::MalformedEntry)) + ": missing field '" + k + "'";
      return false;
    }
    dst = it->second;
    return true;
  };
  auto need_num = [&](const char* k, uint64_t& dst) -> bool {
    auto it = fj.numbers.find(k);
    if (it == fj.numbers.end()) {
      err = std::string(ledger_error_name(LedgerError::MalformedEntry)) + ": missing field '" + k + "'";
      return false;
    }
    dst = it->second;
    return true;
  };

  uint64_t version = 0;
  if (!need_num("schema_version", version) || !need_num("seq", out.seq)) return false;
  out.schema_version = static_cast<int32_t>(version);
  if (!need_str("entry_hash", out.entry_hash)) return false;
  if (!need_str("prev_entry_hash", out.prev_entry_hash)) return false;
  if (!need_str("commit_hash", out.commit_hash)) return false;
  if (!need_str("parent_commit_hash", out.parent_commit_hash)) return false;
  if (!need_str("branch", out.branch)) return false;
  if (!need_str("actor_kind", out.actor_kind)) return false;
  if (!need_str("actor_id", out.actor_id)) return false;
  if (!need_str("actor_model", out.actor_model)) return false;
  if (!need_str("message", out.message)) return false;
  if (!need_str("render_key", out.render_key)) return false;
  if (!need_str("timestamp_utc", out.timestamp_utc)) return false;

  auto arr_it = fj.arrays.find("changed_ops");
  if (arr_it != fj.arrays.end()) out.changed_ops = arr_it->second;

  auto bp = fj.bools.find("has_prompt");
  out.has_prompt = (bp != fj.bools.end()) && bp->second;
  auto pit = fj.strings.find("prompt");
  if (pit != fj.strings.end()) out.prompt = pit->second;
  if (out.has_prompt && pit == fj.strings.end()) {
    err = std::string(ledger_error_name(LedgerError::MalformedEntry)) + ": has_prompt without prompt";
    return false;
  }
  return true;
}

EditLedger::EditLedger(std::string path) : path_(std::move(path)) {}

bool EditLedger::load_all(std::vector<LedgerEntry>& out, std::string& err) const {
  out.clear();
  err.clear();
  std::ifstream in(path_);
  if (!in) return true;  // absent ledger is a valid empty chain
  std::string line;
  size_t line_no = 0;
  while (std::getline(in, line)) {
    ++line_no;
    if (line.empty()) continue;
    LedgerEntry e;
    std::string perr;
    if (!parse_entry_line(line, e, perr)) {
      err = "line " + std::to_string(line_no) + ": " + perr;
      return false;
    }
    out.push_back(std::move(e));
  }
  return true;
}

bool EditLedger::append_raw_line(const std::string& line, std::string& err) const {
  namespace fs = std::filesystem;
  std::error_code ec;
  const fs::path p(path_);
  if (p.has_parent_path()) {
    fs::create_directories(p.parent_path(), ec);
    if (ec) {
      err = std::string(ledger_error_name(LedgerError::OpenFailed)) + ": " + ec.message();
      return false;
    }
  }
  std::ofstream out(path_, std::ios::binary | std::ios::app);
  if (!out) {
    err = std::string(ledger_error_name(LedgerError::OpenFailed)) + ": cannot open '" + path_ + "'";
    return false;
  }
  out.write(line.data(), static_cast<std::streamsize>(line.size()));
  out.flush();
  if (!out) {
    err = std::string(ledger_error_name(LedgerError::WriteFailed)) + ": short write to '" + path_ + "'";
    return false;
  }
  out.close();
  // Provenance must be durable: an audit line that survives only in the page
  // cache is worthless after a crash. fsync() the ledger file itself.
  const int fd = ::open(path_.c_str(), O_RDONLY | O_CLOEXEC);
  if (fd < 0) {
    err = std::string(ledger_error_name(LedgerError::WriteFailed)) + ": cannot reopen '" + path_ +
          "' for fsync: " + std::strerror(errno);
    return false;
  }
  const int rc = ::fsync(fd);
  const int saved = errno;
  ::close(fd);
  if (rc != 0) {
    err = std::string(ledger_error_name(LedgerError::WriteFailed)) + ": fsync '" + path_ +
          "' failed: " + std::strerror(saved);
    return false;
  }
  return true;
}

size_t EditLedger::size(std::string& err) const {
  std::vector<LedgerEntry> entries;
  if (!load_all(entries, err)) return 0;
  return entries.size();
}

bool EditLedger::append(LedgerEntry entry, LedgerEntry& out_written, std::string& err) {
  std::vector<LedgerEntry> existing;
  if (!load_all(existing, err)) return false;
  // Never extend a chain that does not verify.
  size_t bad = 0;
  std::string verify_err;
  std::vector<LedgerEntry> checked;
  if (!verify_chain(checked, bad, verify_err)) {
    err = verify_err;
    return false;
  }
  entry.schema_version = 1;
  entry.seq = existing.size();
  entry.prev_entry_hash = existing.empty() ? std::string() : existing.back().entry_hash;
  entry.entry_hash = compute_entry_hash(entry);
  const std::string line = serialize_entry_line(entry);
  if (!append_raw_line(line, err)) return false;
  out_written = entry;
  return true;
}

bool EditLedger::verify_chain(std::vector<LedgerEntry>& out, size_t& out_bad_seq, std::string& err) const {
  out_bad_seq = static_cast<size_t>(-1);
  err.clear();
  std::vector<LedgerEntry> entries;
  if (!load_all(entries, err)) {
    out_bad_seq = 0;
    return false;
  }
  std::string prev;
  for (size_t i = 0; i < entries.size(); ++i) {
    const LedgerEntry& e = entries[i];
    if (e.seq != i) {
      out_bad_seq = i;
      err = std::string(ledger_error_name(LedgerError::SequenceGap)) + ": entry " + std::to_string(i) +
            " has seq " + std::to_string(e.seq);
      return false;
    }
    if (e.prev_entry_hash != prev) {
      out_bad_seq = i;
      err = std::string(ledger_error_name(LedgerError::BrokenLink)) + ": entry " + std::to_string(i) +
            " prev_entry_hash does not match the previous entry_hash";
      return false;
    }
    const std::string expect = compute_entry_hash(e);
    if (expect != e.entry_hash) {
      out_bad_seq = i;
      err = std::string(ledger_error_name(LedgerError::HashMismatch)) + ": entry " + std::to_string(i) +
            " content does not match its entry_hash (tampered)";
      return false;
    }
    prev = e.entry_hash;
  }
  out = std::move(entries);
  return true;
}

bool EditLedger::diff_commits(const std::string& commit_a, const std::string& commit_b, CommitDiff& out,
                              std::string& err) const {
  std::vector<LedgerEntry> entries;
  size_t bad_seq = 0;
  if (!verify_chain(entries, bad_seq, err)) return false;
  out = CommitDiff{};
  err.clear();

  auto find = [&](const std::string& hash) -> const LedgerEntry* {
    for (const auto& e : entries) {
      if (e.commit_hash == hash) return &e;
    }
    return nullptr;
  };
  const LedgerEntry* a = find(commit_a);
  const LedgerEntry* b = find(commit_b);
  if (!a) {
    err = "commit not found in ledger: " + commit_a;
    return false;
  }
  if (!b) {
    err = "commit not found in ledger: " + commit_b;
    return false;
  }
  out.found_a = true;
  out.found_b = true;
  out.seq_a = a->seq;
  out.seq_b = b->seq;
  out.actor_a = a->actor_kind + ":" + a->actor_id;
  out.actor_b = b->actor_kind + ":" + b->actor_id;
  out.message_a = a->message;
  out.message_b = b->message;
  const uint64_t lo = std::min(a->seq, b->seq);
  const uint64_t hi = std::max(a->seq, b->seq);
  for (const auto& e : entries) {
    if (e.seq > lo && e.seq <= hi) out.entries_between.push_back(e);
  }
  out.changed_ops = (a->seq <= b->seq) ? b->changed_ops : a->changed_ops;
  return true;
}

}  // namespace studio
}  // namespace bt
