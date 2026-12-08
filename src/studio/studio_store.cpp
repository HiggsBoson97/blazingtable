// Studio Kernel — atomic file-backed content-addressed object & ref store.

#include "studio/studio_store.h"

#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>

#include <fcntl.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <unistd.h>

namespace bt {
namespace studio {
namespace fs = std::filesystem;
namespace {

// Branch names and doc IDs are single path components, so the allow-list must
// never admit a separator, a NUL, a control byte, or a ".." sequence.
bool valid_component(const std::string& s, size_t max_len) {
  if (s.empty() || s.size() > max_len) return false;
  if (s == "." || s == "..") return false;
  if (s.find("..") != std::string::npos) return false;
  for (char c : s) {
    const unsigned char u = static_cast<unsigned char>(c);
    const bool alnum = (u >= 'a' && u <= 'z') || (u >= 'A' && u <= 'Z') || (u >= '0' && u <= '9');
    const bool punct = (u == '-' || u == '_' || u == '.' || u == ':');
    if (!alnum && !punct) return false;
  }
  return true;
}

bool is_hex_hash(const std::string& s) {
  if (s.size() != 64) return false;
  for (char c : s) {
    const bool ok = (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f');
    if (!ok) return false;
  }
  return true;
}

std::string io_error(const std::string& what) {
  return std::string(store_error_name(StoreError::IoError)) + ": " + what + ": " + std::strerror(errno);
}

// fsync() the file at `path` (data + metadata) and, when `dir` is non-empty,
// the directory itself so the new directory entry is durable across a crash.
bool fsync_path(const std::string& path, bool directory, std::string& err) {
  const int flags = directory ? (O_RDONLY | O_DIRECTORY | O_CLOEXEC) : (O_RDONLY | O_CLOEXEC);
  const int fd = ::open(path.c_str(), flags);
  if (fd < 0) {
    err = io_error("open for fsync '" + path + "'");
    return false;
  }
  const int rc = ::fsync(fd);
  const int saved = errno;
  ::close(fd);
  if (rc != 0) {
    errno = saved;
    err = io_error("fsync '" + path + "'");
    return false;
  }
  return true;
}

// Advisory cross-process lock: RAII around flock(LOCK_EX) on <doc>/.store.lock.
// An advisory lock cannot protect against a malicious process that ignores it,
// but it makes the CAS branch mutations (commit/undo/redo/branch create/delete)
// mutually exclusive between two cooperating Blazingtable processes.
class StoreLock {
 public:
  StoreLock() = default;
  StoreLock(const StoreLock&) = delete;
  StoreLock& operator=(const StoreLock&) = delete;
  ~StoreLock() { release(); }

  bool acquire(const std::string& path, std::string& err) {
    release();
    std::error_code ec;
    const fs::path p(path);
    if (p.has_parent_path()) {
      fs::create_directories(p.parent_path(), ec);
      if (ec) {
        err = std::string(store_error_name(StoreError::IoError)) + ": " + ec.message();
        return false;
      }
    }
    fd_ = ::open(path.c_str(), O_RDWR | O_CREAT | O_CLOEXEC, 0600);
    if (fd_ < 0) {
      err = io_error("open lock '" + path + "'");
      return false;
    }
    while (::flock(fd_, LOCK_EX) != 0) {
      if (errno == EINTR) continue;
      err = io_error("flock '" + path + "'");
      ::close(fd_);
      fd_ = -1;
      return false;
    }
    return true;
  }

  void release() {
    if (fd_ < 0) return;
    ::flock(fd_, LOCK_UN);
    ::close(fd_);
    fd_ = -1;
  }

 private:
  int fd_ = -1;
};

}  // namespace

bool valid_doc_id(const std::string& id) { return valid_component(id, kMaxDocIdLength); }

bool valid_branch_name(const std::string& name) { return valid_component(name, kMaxBranchNameLength); }

const char* doc_id_rule_text() {
  return "[A-Za-z0-9._:-]{1,128}, no '..', no '/', no control characters";
}

const char* store_error_name(StoreError e) {
  switch (e) {
    case StoreError::Ok: return "OK";
    case StoreError::IoError: return "IO_ERROR";
    case StoreError::NotFound: return "OBJECT_NOT_FOUND";
    case StoreError::DocNotFound: return "DOC_NOT_FOUND";
    case StoreError::BranchNotFound: return "BRANCH_NOT_FOUND";
    case StoreError::CommitNotFound: return "COMMIT_NOT_FOUND";
    case StoreError::RevisionConflict: return "REVISION_CONFLICT";
    case StoreError::CorruptObject: return "CORRUPT_OBJECT";
    case StoreError::DetachedHead: return "DETACHED_HEAD";
    case StoreError::InvalidArgument: return "INVALID_ARGUMENT";
  }
  return "STORE_UNKNOWN";
}

const char* reflog_action_name(ReflogAction a) {
  switch (a) {
    case ReflogAction::Commit: return "commit";
    case ReflogAction::Checkout: return "checkout";
    case ReflogAction::BranchCreate: return "branch.create";
    case ReflogAction::BranchDelete: return "branch.delete";
    case ReflogAction::Undo: return "undo";
    case ReflogAction::Redo: return "redo";
  }
  return "unknown";
}

StudioStore::StudioStore(std::string root, std::string doc_id)
    : root_(std::move(root)), doc_id_(std::move(doc_id)) {}

std::string StudioStore::doc_dir() const { return root_ + "/docs/" + doc_id_; }

std::string StudioStore::ledger_path() const { return doc_dir() + "/ledger.ndjson"; }

std::string StudioStore::object_path(const std::string& hash) const {
  return doc_dir() + "/objects/" + hash.substr(0, 2) + "/" + hash;
}

std::string StudioStore::ref_path(const std::string& branch) const {
  return doc_dir() + "/refs/heads/" + branch;
}

std::string StudioStore::reflog_path(const std::string& branch) const {
  return doc_dir() + "/reflog/" + branch + ".ndjson";
}

std::string StudioStore::redo_state_path(const std::string& branch) const {
  return doc_dir() + "/reflog/" + branch + ".redo";
}

std::string StudioStore::lock_path() const { return doc_dir() + "/.store.lock"; }

bool StudioStore::init(std::string& err) {
  err.clear();
  if (!valid_doc_id(doc_id_)) {
    err = std::string(store_error_name(StoreError::InvalidArgument)) + ": illegal document id '" + doc_id_ +
          "' (expected " + doc_id_rule_text() + ")";
    return false;
  }
  {
    // Prove the canonical document directory stays inside the store root, so no
    // caller-controlled ID can ever create a file outside it.
    std::error_code ec;
    const fs::path root_canon = fs::weakly_canonical(fs::absolute(root_, ec), ec);
    if (ec) {
      err = std::string(store_error_name(StoreError::IoError)) + ": cannot resolve store root: " + ec.message();
      return false;
    }
    fs::create_directories(root_canon, ec);
    if (ec) {
      err = std::string(store_error_name(StoreError::IoError)) + ": " + ec.message();
      return false;
    }
    const fs::path doc_canon = fs::weakly_canonical(root_canon / "docs" / doc_id_, ec);
    if (ec) {
      err = std::string(store_error_name(StoreError::IoError)) + ": cannot resolve document dir: " +
            ec.message();
      return false;
    }
    const fs::path docs_root = root_canon / "docs";
    auto ri = docs_root.begin();
    auto di = doc_canon.begin();
    for (; ri != docs_root.end(); ++ri, ++di) {
      if (di == doc_canon.end() || *ri != *di) {
        err = std::string(store_error_name(StoreError::InvalidArgument)) + ": document id '" + doc_id_ +
              "' escapes the store root";
        return false;
      }
    }
    if (di == doc_canon.end()) {
      err = std::string(store_error_name(StoreError::InvalidArgument)) + ": document id '" + doc_id_ +
            "' resolves to the docs root itself";
      return false;
    }
  }
  std::error_code ec;
  fs::create_directories(doc_dir() + "/objects", ec);
  if (ec) {
    err = std::string(store_error_name(StoreError::IoError)) + ": " + ec.message();
    return false;
  }
  fs::create_directories(doc_dir() + "/refs/heads", ec);
  if (ec) {
    err = std::string(store_error_name(StoreError::IoError)) + ": " + ec.message();
    return false;
  }
  fs::create_directories(doc_dir() + "/reflog", ec);
  if (ec) {
    err = std::string(store_error_name(StoreError::IoError)) + ": " + ec.message();
    return false;
  }
  if (!fs::exists(doc_dir() + "/HEAD")) {
    // Fresh documents start on `main` with an unborn head.
    if (!write_atomic(doc_dir() + "/HEAD", "ref: refs/heads/main\n", err)) return false;
  }
  return true;
}

bool StudioStore::write_atomic(const std::string& path, const std::string& bytes, std::string& err) const {
  const fs::path p(path);
  std::error_code ec;
  if (p.has_parent_path()) {
    fs::create_directories(p.parent_path(), ec);
    if (ec) {
      err = std::string(store_error_name(StoreError::IoError)) + ": " + ec.message();
      return false;
    }
  }
  // Temp file in the SAME directory as the target, so rename() is atomic.
  const std::string tmp = path + ".tmp." + std::to_string(::getpid()) + "." + std::to_string(std::rand());
  {
    std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
    if (!out) {
      err = std::string(store_error_name(StoreError::IoError)) + ": cannot create '" + tmp + "'";
      return false;
    }
    out.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
    out.flush();
    if (!out) {
      err = std::string(store_error_name(StoreError::IoError)) + ": short write '" + tmp + "'";
      out.close();
      fs::remove(tmp, ec);
      return false;
    }
  }
  // Data must be on the platter before the rename is published, otherwise a
  // crash can leave a renamed-but-empty ref.
  if (!fsync_path(tmp, false, err)) {
    fs::remove(tmp, ec);
    return false;
  }
  fs::rename(tmp, path, ec);
  if (ec) {
    err = std::string(store_error_name(StoreError::IoError)) + ": rename failed: " + ec.message();
    fs::remove(tmp, ec);
    return false;
  }
  // Persist the directory entry itself.
  if (p.has_parent_path() && !fsync_path(p.parent_path().string(), true, err)) return false;
  return true;
}

bool StudioStore::read_file(const std::string& path, std::string& out, std::string& err) const {
  std::ifstream in(path, std::ios::binary);
  if (!in) return false;
  std::ostringstream ss;
  ss << in.rdbuf();
  out = ss.str();
  (void)err;
  return true;
}

bool StudioStore::write_ref(const std::string& branch, const std::string& commit, std::string& err) const {
  if (!valid_branch_name(branch)) {
    err = std::string(store_error_name(StoreError::InvalidArgument)) + ": illegal branch name";
    return false;
  }
  const std::string body = commit + "\n";
  return write_atomic(ref_path(branch), body, err);
}

// ---------------------------------------------------------------------------
// Objects
// ---------------------------------------------------------------------------
bool StudioStore::put_graph(const GradeGraph& graph, std::string& out_hash, std::string& err) {
  std::vector<uint8_t> bytes;
  if (!encode_graph(graph, bytes, err)) return false;
  if (!graph_hash(graph, out_hash, err)) return false;
  if (has_object(out_hash)) return true;  // content-addressed: idempotent
  const std::string body(reinterpret_cast<const char*>(bytes.data()), bytes.size());
  return write_atomic(object_path(out_hash), body, err);
}

bool StudioStore::put_commit(const GradeCommit& commit, std::string& out_hash, std::string& err) {
  std::vector<uint8_t> bytes;
  if (!encode_commit(commit, bytes, err)) return false;
  if (!commit_hash(commit, out_hash, err)) return false;
  if (has_object(out_hash)) return true;
  const std::string body(reinterpret_cast<const char*>(bytes.data()), bytes.size());
  return write_atomic(object_path(out_hash), body, err);
}

bool StudioStore::has_object(const std::string& hash) const {
  if (!is_hex_hash(hash)) return false;
  std::error_code ec;
  return fs::exists(object_path(hash), ec);
}

bool StudioStore::get_object(const std::string& hash, StoredObject& out, std::string& err) const {
  if (!is_hex_hash(hash)) {
    err = std::string(store_error_name(StoreError::InvalidArgument)) + ": malformed object hash";
    return false;
  }
  std::string body;
  if (!read_file(object_path(hash), body, err)) {
    err = std::string(store_error_name(StoreError::NotFound)) + ": " + hash;
    return false;
  }
  out.hash = hash;
  out.bytes.assign(body.begin(), body.end());
  return true;
}

bool StudioStore::get_graph(const std::string& hash, GradeGraph& out, std::string& err) const {
  StoredObject obj;
  if (!get_object(hash, obj, err)) return false;
  if (!decode_graph(obj.bytes, out, err)) {
    err = std::string(store_error_name(StoreError::CorruptObject)) + ": " + err;
    return false;
  }
  std::string rehash;
  if (!graph_hash(out, rehash, err) || rehash != hash) {
    err = std::string(store_error_name(StoreError::CorruptObject)) + ": content hash mismatch for " + hash;
    return false;
  }
  return true;
}

bool StudioStore::get_commit(const std::string& hash, GradeCommit& out, std::string& err) const {
  StoredObject obj;
  if (!get_object(hash, obj, err)) return false;
  if (!decode_commit(obj.bytes, out, err)) {
    err = std::string(store_error_name(StoreError::CorruptObject)) + ": " + err;
    return false;
  }
  std::string rehash;
  if (!commit_hash(out, rehash, err) || rehash != hash) {
    err = std::string(store_error_name(StoreError::CorruptObject)) + ": content hash mismatch for " + hash;
    return false;
  }
  return true;
}

// ---------------------------------------------------------------------------
// HEAD / branches
// ---------------------------------------------------------------------------
bool StudioStore::head_branch(std::string& out_branch, std::string& err) const {
  std::string head;
  if (!read_file(doc_dir() + "/HEAD", head, err)) {
    err = std::string(store_error_name(StoreError::DocNotFound)) + ": no HEAD (call init())";
    return false;
  }
  const std::string prefix = "ref: refs/heads/";
  if (head.compare(0, prefix.size(), prefix) != 0) {
    err = std::string(store_error_name(StoreError::DetachedHead)) + ": HEAD is detached";
    return false;
  }
  std::string branch = head.substr(prefix.size());
  while (!branch.empty() && (branch.back() == '\n' || branch.back() == '\r')) branch.pop_back();
  if (branch.empty()) {
    err = std::string(store_error_name(StoreError::DetachedHead)) + ": HEAD ref is empty";
    return false;
  }
  out_branch = branch;
  return true;
}

bool StudioStore::branch_head(const std::string& branch, std::string& out_commit, std::string& err) const {
  err.clear();
  out_commit.clear();
  if (!valid_branch_name(branch)) {
    err = std::string(store_error_name(StoreError::InvalidArgument)) + ": illegal branch name";
    return false;
  }
  std::string body;
  if (!read_file(ref_path(branch), body, err)) return true;  // unborn branch -> empty head
  while (!body.empty() && (body.back() == '\n' || body.back() == '\r')) body.pop_back();
  if (!body.empty() && !is_hex_hash(body)) {
    err = std::string(store_error_name(StoreError::CorruptObject)) + ": malformed ref for branch " + branch;
    return false;
  }
  out_commit = body;
  return true;
}

bool StudioStore::head_commit(std::string& out_commit, std::string& err) const {
  std::string branch;
  if (!head_branch(branch, err)) return false;
  return branch_head(branch, out_commit, err);
}

bool StudioStore::create_branch(const std::string& branch, const std::string& from_commit, std::string& err) {
  if (!valid_branch_name(branch)) {
    err = std::string(store_error_name(StoreError::InvalidArgument)) + ": illegal branch name '" + branch +
          "' (expected [A-Za-z0-9._:-]{1,128}, no '..')";
    return false;
  }
  // Cross-process: the existence check and the ref write must be one atomic
  // unit, otherwise two processes can both "create" the same branch.
  StoreLock lock;
  if (!lock.acquire(lock_path(), err)) return false;
  if (fs::exists(ref_path(branch))) {
    err = std::string(store_error_name(StoreError::InvalidArgument)) + ": branch already exists: " + branch;
    return false;
  }
  std::string base = from_commit;
  if (base.empty()) {
    if (!head_commit(base, err)) return false;
  } else if (!has_object(base)) {
    err = std::string(store_error_name(StoreError::CommitNotFound)) + ": " + base;
    return false;
  }
  if (!write_ref(branch, base, err)) return false;
  return append_reflog(branch, ReflogAction::BranchCreate, std::string(), base, "create " + branch, err);
}

bool StudioStore::delete_branch(const std::string& branch, std::string& err) {
  if (!valid_branch_name(branch)) {
    err = std::string(store_error_name(StoreError::InvalidArgument)) + ": illegal branch name '" + branch +
          "' (expected [A-Za-z0-9._:-]{1,128}, no '..')";
    return false;
  }
  StoreLock lock;
  if (!lock.acquire(lock_path(), err)) return false;
  std::string current;
  if (!head_branch(current, err)) return false;
  if (current == branch) {
    err = std::string(store_error_name(StoreError::InvalidArgument)) + ": cannot delete the checked-out branch";
    return false;
  }
  if (!fs::exists(ref_path(branch))) {
    err = std::string(store_error_name(StoreError::BranchNotFound)) + ": " + branch;
    return false;
  }
  std::string head;
  if (!branch_head(branch, head, err)) return false;
  std::error_code ec;
  fs::remove(ref_path(branch), ec);
  if (ec) {
    err = std::string(store_error_name(StoreError::IoError)) + ": " + ec.message();
    return false;
  }
  // The unlink is only durable once the containing directory is synced.
  if (!fsync_path(doc_dir() + "/refs/heads", true, err)) return false;
  return append_reflog(branch, ReflogAction::BranchDelete, head, std::string(), "delete " + branch, err);
}

bool StudioStore::list_branches(std::vector<std::string>& out, std::string& err) const {
  err.clear();
  out.clear();
  std::error_code ec;
  const fs::path dir(doc_dir() + "/refs/heads");
  if (!fs::exists(dir, ec)) return true;
  for (const auto& entry : fs::directory_iterator(dir, ec)) {
    if (ec) {
      err = std::string(store_error_name(StoreError::IoError)) + ": " + ec.message();
      return false;
    }
    if (entry.is_regular_file()) out.push_back(entry.path().filename().string());
  }
  std::sort(out.begin(), out.end());
  return true;
}

bool StudioStore::checkout(const std::string& branch, std::string& err) {
  if (!valid_branch_name(branch)) {
    err = std::string(store_error_name(StoreError::InvalidArgument)) + ": illegal branch name '" + branch + "'";
    return false;
  }
  StoreLock lock;
  if (!lock.acquire(lock_path(), err)) return false;
  if (!fs::exists(ref_path(branch))) {
    err = std::string(store_error_name(StoreError::BranchNotFound)) + ": " + branch;
    return false;
  }
  std::string from;
  if (!head_commit(from, err)) return false;
  if (!write_atomic(doc_dir() + "/HEAD", "ref: refs/heads/" + branch + "\n", err)) return false;
  std::string to;
  if (!branch_head(branch, to, err)) return false;
  return append_reflog(branch, ReflogAction::Checkout, from, to, "checkout " + branch, err);
}

// ---------------------------------------------------------------------------
// Commits (compare-and-swap)
// ---------------------------------------------------------------------------
bool StudioStore::commit_branch_code(const std::string& branch, const std::string& expect_head,
                                     const GradeCommit& commit, std::string& out_commit_hash,
                                     StoreError& out_code, std::string& err) {
  out_code = StoreError::Ok;
  err.clear();
  auto fail = [&](StoreError code, const std::string& msg) {
    out_code = code;
    err = std::string(store_error_name(code)) + ": " + msg;
    return false;
  };

  if (!valid_branch_name(branch)) {
    return fail(StoreError::InvalidArgument,
                "illegal branch name '" + branch + "' (expected [A-Za-z0-9._:-]{1,128}, no '..')");
  }
  // The whole read-compare-write of the CAS below runs under one advisory
  // cross-process lock, so two Blazingtable processes can never both observe
  // the same head and then both publish a commit.
  StoreLock lock;
  if (!lock.acquire(lock_path(), err)) {
    out_code = StoreError::IoError;
    return false;
  }
  std::string current_branch;
  if (!head_branch(current_branch, err)) {
    out_code = StoreError::DetachedHead;
    return false;
  }
  const bool ref_exists = fs::exists(ref_path(branch));
  std::string current;
  if (!branch_head(branch, current, err)) return false;
  if (!ref_exists && branch != current_branch) return fail(StoreError::BranchNotFound, branch);

  if (expect_head != "*" && expect_head != current) {
    return fail(StoreError::RevisionConflict,
                "expected head " + (expect_head.empty() ? std::string("<unborn>") : expect_head) +
                    " but branch '" + branch + "' is at " +
                    (current.empty() ? std::string("<unborn>") : current));
  }

  if (!is_hex_hash(commit.graph_hash)) return fail(StoreError::InvalidArgument, "commit has no graph_hash");
  GradeGraph stored;
  std::string gerr;
  if (!get_graph(commit.graph_hash, stored, gerr)) {
    return fail(StoreError::NotFound, "graph object " + commit.graph_hash + " not in store");
  }
  for (const auto& parent : commit.parents) {
    if (!has_object(parent)) return fail(StoreError::CommitNotFound, "parent " + parent + " not in store");
  }

  std::string new_hash;
  if (!put_commit(commit, new_hash, err)) {
    out_code = StoreError::IoError;
    return false;
  }
  if (!write_ref(branch, new_hash, err)) {
    out_code = StoreError::IoError;
    return false;
  }
  if (!append_reflog(branch, ReflogAction::Commit, current, new_hash, commit.message, err)) {
    out_code = StoreError::IoError;
    return false;
  }
  out_commit_hash = new_hash;
  return true;
}

bool StudioStore::commit_branch(const std::string& branch, const std::string& expect_head,
                                const GradeCommit& commit, std::string& out_commit_hash, std::string& err) {
  StoreError code = StoreError::Ok;
  return commit_branch_code(branch, expect_head, commit, out_commit_hash, code, err);
}

bool StudioStore::commit_graph(const std::string& expect_head, const GradeGraph& graph, const GradeCommit& meta,
                               std::string& out_commit_hash, std::string& err) {
  std::string branch;
  if (!head_branch(branch, err)) return false;
  std::string gh;
  if (!put_graph(graph, gh, err)) return false;
  GradeCommit commit = meta;
  commit.graph_hash = gh;
  return commit_branch(branch, expect_head, commit, out_commit_hash, err);
}

bool StudioStore::graph_of_commit(const std::string& commit_hash_in, GradeGraph& out_graph,
                                  std::string& out_graph_hash, std::string& err) const {
  GradeCommit commit;
  if (!get_commit(commit_hash_in, commit, err)) return false;
  out_graph_hash = commit.graph_hash;
  return get_graph(commit.graph_hash, out_graph, err);
}

// ---------------------------------------------------------------------------
// Reflog + undo/redo
// ---------------------------------------------------------------------------
bool StudioStore::append_reflog(const std::string& branch, ReflogAction action, const std::string& from,
                                const std::string& to, const std::string& message, std::string& err) const {
  std::vector<ReflogEntry> entries;
  std::string perr;
  if (!reflog(branch, entries, perr)) {
    err = perr;
    return false;
  }
  std::ostringstream line;
  line << "{\"seq\":" << entries.size() << ",\"action\":\"" << reflog_action_name(action) << "\""
       << ",\"from\":\"" << from << "\",\"to\":\"" << to << "\""
       << ",\"message\":\"" << message << "\",\"timestamp_utc\":\"" << utc_now_iso8601() << "\"}\n";
  std::ofstream out(reflog_path(branch), std::ios::binary | std::ios::app);
  if (!out) {
    err = std::string(store_error_name(StoreError::IoError)) + ": cannot append reflog for " + branch;
    return false;
  }
  const std::string s = line.str();
  out.write(s.data(), static_cast<std::streamsize>(s.size()));
  out.flush();
  if (!out) {
    err = std::string(store_error_name(StoreError::IoError)) + ": reflog write failed for " + branch;
    return false;
  }
  out.close();
  // The append must survive a crash, exactly like a ref write.
  return fsync_path(reflog_path(branch), false, err);
}

bool StudioStore::reflog(const std::string& branch, std::vector<ReflogEntry>& out, std::string& err) const {
  out.clear();
  err.clear();
  std::ifstream in(reflog_path(branch));
  if (!in) return true;
  std::string line;
  while (std::getline(in, line)) {
    if (line.empty()) continue;
    auto field = [&](const char* key) -> std::string {
      const std::string needle = std::string("\"") + key + "\":";
      size_t pos = line.find(needle);
      if (pos == std::string::npos) return {};
      pos += needle.size();
      if (pos < line.size() && line[pos] == '"') {
        ++pos;
        const size_t end = line.find('"', pos);
        if (end == std::string::npos) return {};
        return line.substr(pos, end - pos);
      }
      const size_t end = line.find_first_of(",}", pos);
      if (end == std::string::npos) return line.substr(pos);
      return line.substr(pos, end - pos);
    };
    ReflogEntry e;
    e.seq = std::strtoull(field("seq").c_str(), nullptr, 10);
    const std::string action = field("action");
    for (int i = 0; i <= static_cast<int>(ReflogAction::Redo); ++i) {
      if (action == reflog_action_name(static_cast<ReflogAction>(i))) {
        e.action = static_cast<ReflogAction>(i);
        break;
      }
    }
    e.from_commit = field("from");
    e.to_commit = field("to");
    e.message = field("message");
    e.timestamp_utc = field("timestamp_utc");
    out.push_back(std::move(e));
  }
  return true;
}

namespace {

bool read_lines(const std::string& path, std::vector<std::string>& out) {
  out.clear();
  std::ifstream in(path);
  if (!in) return true;
  std::string line;
  while (std::getline(in, line)) {
    if (!line.empty()) out.push_back(line);
  }
  return true;
}

}  // namespace

bool StudioStore::undo(const std::string& branch, std::string& out_commit, std::string& err) {
  if (!valid_branch_name(branch)) {
    err = std::string(store_error_name(StoreError::InvalidArgument)) + ": illegal branch name '" + branch + "'";
    return false;
  }
  StoreLock lock;
  if (!lock.acquire(lock_path(), err)) return false;
  std::string head;
  if (!branch_head(branch, head, err)) return false;
  if (head.empty()) {
    err = std::string(store_error_name(StoreError::CommitNotFound)) + ": branch '" + branch + "' has no commits";
    return false;
  }
  std::vector<ReflogEntry> entries;
  if (!reflog(branch, entries, err)) return false;
  // Only commits and redos are undoable: the first undo of a branch must never
  // detach HEAD to the unborn state, it must fail loudly instead.
  std::string prev;
  bool found = false;
  for (auto it = entries.rbegin(); it != entries.rend(); ++it) {
    if (it->action != ReflogAction::Commit && it->action != ReflogAction::Redo) continue;
    if (it->to_commit != head) continue;
    prev = it->from_commit;
    found = true;
    break;
  }
  if (!found || prev == head) {
    err = std::string(store_error_name(StoreError::CommitNotFound)) + ": no earlier head to undo to";
    return false;
  }
  if (!write_ref(branch, prev, err)) return false;
  if (!append_reflog(branch, ReflogAction::Undo, head, prev, "undo", err)) return false;
  std::vector<std::string> stack;
  read_lines(redo_state_path(branch), stack);
  stack.push_back(head);
  std::string body;
  for (const auto& h : stack) body += h + "\n";
  if (!write_atomic(redo_state_path(branch), body, err)) return false;
  out_commit = prev;
  return true;
}

bool StudioStore::redo(const std::string& branch, std::string& out_commit, std::string& err) {
  if (!valid_branch_name(branch)) {
    err = std::string(store_error_name(StoreError::InvalidArgument)) + ": illegal branch name '" + branch + "'";
    return false;
  }
  StoreLock lock;
  if (!lock.acquire(lock_path(), err)) return false;
  std::string head;
  if (!branch_head(branch, head, err)) return false;
  std::vector<std::string> stack;
  read_lines(redo_state_path(branch), stack);
  if (stack.empty()) {
    err = std::string(store_error_name(StoreError::CommitNotFound)) + ": nothing to redo on '" + branch + "'";
    return false;
  }
  const std::string target = stack.back();
  stack.pop_back();
  if (!has_object(target)) {
    err = std::string(store_error_name(StoreError::CommitNotFound)) + ": " + target;
    return false;
  }
  std::string body;
  for (const auto& h : stack) body += h + "\n";
  if (!write_ref(branch, target, err)) return false;
  if (!write_atomic(redo_state_path(branch), body, err)) return false;
  if (!append_reflog(branch, ReflogAction::Redo, head, target, "redo", err)) return false;
  out_commit = target;
  return true;
}

}  // namespace studio
}  // namespace bt
