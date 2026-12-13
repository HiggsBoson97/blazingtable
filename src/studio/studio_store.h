#pragma once

// Studio Kernel — atomic, file-backed content-addressed object & ref store.
//
// Layout under <root>/docs/<doc_id>/:
//   objects/<2-hex>/<hash>     immutable canonical binary objects (graph, commit)
//   refs/heads/<branch>        one-line commit hash (current branch head)
//   HEAD                       "ref: refs/heads/<branch>" or a detached commit hash
//   reflog/<branch>.ndjson     per-branch undo/redo history
//   ledger.ndjson              EditLedger (managed by EditLedger, not here)
//
// All writes are temp-file + fsync + rename + parent-dir fsync, so a crash never
// yields a partial object or ref. Commits use compare-and-swap on `expect_head`
// and return REVISION_CONFLICT instead of ever silently overwriting a newer
// head. Every ref-mutating operation additionally takes an advisory
// cross-process `flock()` on <doc_dir>/.store.lock, so two Blazingtable
// processes can never interleave a CAS read/compare/write.
//
// Security: document IDs and branch names are the only caller-controlled path
// components. They are validated against a strict allow-list
// ([A-Za-z0-9._:-], <= 128 chars, no "..") before any path is built, and
// init() additionally proves the canonical document directory stays inside the
// store root, so no RPC input can escape the store.
//
// MUST NOT depend on the sidecar codec or the module catalog headers.

#include "studio/grade_graph.h"

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace bt {
namespace studio {

enum class StoreError {
  Ok = 0,
  IoError,
  NotFound,
  DocNotFound,
  BranchNotFound,
  CommitNotFound,
  RevisionConflict,
  CorruptObject,
  DetachedHead,
  InvalidArgument,
};

const char* store_error_name(StoreError e);

// ---------------------------------------------------------------------------
// Path-component validation (single authority for store, kernel, C ABI, tests)
// ---------------------------------------------------------------------------
constexpr size_t kMaxDocIdLength = 128;
constexpr size_t kMaxBranchNameLength = 128;

// Document IDs: [A-Za-z0-9._:-], 1..128 chars, no ".." anywhere. Rejects
// empty IDs, '/' and '\\' (path separators), NUL, control characters and any
// Unicode/non-ASCII byte.
bool valid_doc_id(const std::string& id);

// Branch names: same allow-list without ':' being optional, 1..128 chars, and
// never "..". A branch name is one path component under refs/heads.
bool valid_branch_name(const std::string& name);

// Human-readable rule text used in INVALID_PARAM diagnostics.
const char* doc_id_rule_text();

// ---------------------------------------------------------------------------
// Object payloads
// ---------------------------------------------------------------------------
struct StoredObject {
  std::string hash;
  std::vector<uint8_t> bytes;
};

// ---------------------------------------------------------------------------
// Reflog
// ---------------------------------------------------------------------------
enum class ReflogAction : uint8_t {
  Commit = 0,
  Checkout = 1,
  BranchCreate = 2,
  BranchDelete = 3,
  Undo = 4,
  Redo = 5,
};

const char* reflog_action_name(ReflogAction a);

struct ReflogEntry {
  uint64_t seq = 0;
  ReflogAction action = ReflogAction::Commit;
  std::string from_commit;  // may be empty (initial)
  std::string to_commit;    // may be empty (branch delete)
  std::string message;
  std::string timestamp_utc;
};

// ---------------------------------------------------------------------------
// StudioStore
// ---------------------------------------------------------------------------
class StudioStore {
 public:
  explicit StudioStore(std::string root, std::string doc_id = "default");

  // Creates the directory skeleton (idempotent). Fails with INVALID_ARGUMENT
  // when the document ID is illegal or would resolve outside the store root.
  bool init(std::string& err);

  const std::string& root() const { return root_; }
  const std::string& doc_id() const { return doc_id_; }
  std::string doc_dir() const;
  std::string ledger_path() const;

  // ---- objects ----------------------------------------------------------
  // Stores the canonical bytes of a graph/commit and returns its content hash.
  bool put_graph(const GradeGraph& graph, std::string& out_hash, std::string& err);
  bool put_commit(const GradeCommit& commit, std::string& out_hash, std::string& err);
  bool has_object(const std::string& hash) const;
  bool get_object(const std::string& hash, StoredObject& out, std::string& err) const;
  bool get_graph(const std::string& hash, GradeGraph& out, std::string& err) const;
  bool get_commit(const std::string& hash, GradeCommit& out, std::string& err) const;

  // ---- branches / HEAD --------------------------------------------------
  bool head_branch(std::string& out_branch, std::string& err) const;
  bool head_commit(std::string& out_commit, std::string& err) const;
  bool create_branch(const std::string& branch, const std::string& from_commit, std::string& err);
  bool delete_branch(const std::string& branch, std::string& err);
  bool list_branches(std::vector<std::string>& out, std::string& err) const;
  bool branch_head(const std::string& branch, std::string& out_commit, std::string& err) const;
  bool checkout(const std::string& branch, std::string& err);

  // ---- commits (compare-and-swap) --------------------------------------
  // `expect_head` must equal the current branch head, or be "*" to force.
  // Empty string means "expect an unborn branch (no commits yet)".
  bool commit_branch(const std::string& branch, const std::string& expect_head, const GradeCommit& commit,
                     std::string& out_commit_hash, std::string& err);
  bool commit_branch_code(const std::string& branch, const std::string& expect_head,
                          const GradeCommit& commit, std::string& out_commit_hash, StoreError& out_code,
                          std::string& err);

  // Convenience: commit a graph on the current branch with CAS.
  bool commit_graph(const std::string& expect_head, const GradeGraph& graph, const GradeCommit& meta,
                    std::string& out_commit_hash, std::string& err);

  // Resolves a commit's graph content.
  bool graph_of_commit(const std::string& commit_hash, GradeGraph& out_graph, std::string& out_graph_hash,
                       std::string& err) const;

  // ---- reflog (undo / redo) --------------------------------------------
  bool reflog(const std::string& branch, std::vector<ReflogEntry>& out, std::string& err) const;
  bool undo(const std::string& branch, std::string& out_commit, std::string& err);
  bool redo(const std::string& branch, std::string& out_commit, std::string& err);

 private:
  bool write_atomic(const std::string& path, const std::string& bytes, std::string& err) const;
  bool read_file(const std::string& path, std::string& out, std::string& err) const;
  bool write_ref(const std::string& branch, const std::string& commit, std::string& err) const;
  bool append_reflog(const std::string& branch, ReflogAction action, const std::string& from,
                     const std::string& to, const std::string& message, std::string& err) const;
  std::string object_path(const std::string& hash) const;
  std::string ref_path(const std::string& branch) const;
  std::string reflog_path(const std::string& branch) const;
  std::string redo_state_path(const std::string& branch) const;
  std::string lock_path() const;

  std::string root_;
  std::string doc_id_;
};

}  // namespace studio
}  // namespace bt
