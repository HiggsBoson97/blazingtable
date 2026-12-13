#pragma once

// Studio Kernel — append-only, hash-chained provenance ledger (NDJSON).
//
// Every committed grade appends exactly one line to <document>.ledger.ndjson.
// Each line carries entry_hash = SHA-256(canonical entry body + prev_entry_hash),
// so removing, reordering, editing, or forging any line breaks the chain and is
// reported by verify_chain()/verify_document(). This is the substrate for the
// "AI Edit Ledger" UI and for agent provenance audits.
//
// MUST NOT depend on the sidecar codec or the module catalog headers.

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace bt {
namespace studio {

struct LedgerEntry {
  int32_t schema_version = 1;
  uint64_t seq = 0;                 // 0-based position in the chain
  std::string entry_hash;           // hex SHA-256 of this entry (chained)
  std::string prev_entry_hash;      // "" for seq 0
  std::string commit_hash;
  std::string parent_commit_hash;   // "" for the root commit
  std::string branch;
  std::string actor_kind;           // human | agent | system
  std::string actor_id;
  std::string actor_model;
  std::string message;
  std::vector<std::string> changed_ops;
  std::string render_key;
  std::string timestamp_utc;
  std::string prompt;               // optional AI prompt / request text
  bool has_prompt = false;
};

enum class LedgerError {
  Ok = 0,
  OpenFailed,
  WriteFailed,
  MalformedEntry,
  EmptyChain,
  BrokenLink,
  HashMismatch,
  SequenceGap,
  UnknownField,
};

const char* ledger_error_name(LedgerError e);

// Canonical JSON of one entry WITHOUT entry_hash (the hashed pre-image).
std::string canonical_entry_body(const LedgerEntry& entry);

// Computes entry_hash from the canonical body + prev_entry_hash.
std::string compute_entry_hash(const LedgerEntry& entry);

// Full NDJSON line (with trailing '\n').
std::string serialize_entry_line(const LedgerEntry& entry);

// Parses one NDJSON line ("{" ... "}"). Rejects unknown fields (fail loud).
bool parse_entry_line(const std::string& line, LedgerEntry& out, std::string& err);

class EditLedger {
 public:
  explicit EditLedger(std::string path);

  const std::string& path() const { return path_; }

  // Loads every entry (verifying nothing by default). Missing file -> empty, ok.
  bool load_all(std::vector<LedgerEntry>& out, std::string& err) const;

  // Appends one entry, filling seq/prev_entry_hash/entry_hash. Fails if the
  // existing chain does not verify first (never extends a corrupt ledger).
  bool append(LedgerEntry entry, LedgerEntry& out_written, std::string& err);

  // Verifies ordering, hash chain and per-entry hashes. `out_bad_seq` is the
  // index of the first offending line (SIZE_MAX when clean).
  bool verify_chain(std::vector<LedgerEntry>& out, size_t& out_bad_seq, std::string& err) const;

  // Number of entries currently on disk (0 when the file is absent).
  size_t size(std::string& err) const;

  // Structural diff between two commits recorded in the ledger.
  struct CommitDiff {
    bool found_a = false;
    bool found_b = false;
    uint64_t seq_a = 0;
    uint64_t seq_b = 0;
    std::string actor_a;
    std::string actor_b;
    std::string message_a;
    std::string message_b;
    std::vector<std::string> changed_ops;  // changed ops reported by the later entry
    std::vector<LedgerEntry> entries_between;
  };
  bool diff_commits(const std::string& commit_a, const std::string& commit_b, CommitDiff& out,
                    std::string& err) const;

 private:
  bool append_raw_line(const std::string& line, std::string& err) const;

  std::string path_;
};

}  // namespace studio
}  // namespace bt
