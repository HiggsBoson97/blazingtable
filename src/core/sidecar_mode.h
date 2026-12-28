#pragma once

/// Blazingtable — sidecar mode selector (P21 Wave 1).
///
/// `.btgrade` is Blazingtable's own versioned JSON sidecar (one format, one codec,
/// one op catalog). P21 adds a portable `.xmp` sidecar (core/xmp_sidecar.h) so a
/// grade can be exchanged with Lightroom/Bridge, Capture One and Aftershoot
/// without importing or exporting any other editor's catalog or config.
///
/// SidecarMode reports which sidecar(s) a CLI or app caller asked for. It is a
/// pure selector: it never decides what a sidecar contains.

#include <string>

namespace bt {

enum class SidecarMode {
  BtGrade = 0,  // only `<input>.btgrade` (default; unchanged pre-P21 behaviour)
  Xmp = 1,      // only `<input>.xmp`
  Both = 2,     // both `<input>.btgrade` and `<input>.xmp`
};

/// Accepts "btgrade" | "xmp" | "both", case-insensitively. Strict: anything else
/// (empty string, surrounding whitespace, an alias such as "sidecar", or a
/// leading/trailing blank) is rejected and leaves `out` untouched.
bool parse_sidecar_mode(const std::string& s, SidecarMode& out);

/// Canonical lowercase spelling for `--sidecar` output, schema and diagnostics.
const char* sidecar_mode_name(SidecarMode m);

/// Sidecar path for a source image: the extension is appended to the FULL
/// source path, so `DSC00950.ARW` -> `DSC00950.ARW.btgrade`.
///
/// WHY: that is the convention the whole codebase already uses — the CLI
/// auto-loads `<input>.btgrade` (src/cli/batch_cli.mm, src/cli/bench_cli.mm) and
/// the app reloads `photoURL.path + ".btgrade"` (PipeDocument+Workflow.swift).
/// It is also the only collision-free choice: a raw file's stem is not unique
/// across `DSC00950.ARW` / `DSC00950.NEF`, and `DSC00950.btgrade` could collide
/// with a real sibling file.
///
/// `ext` may carry a leading dot or not (`".xmp"` and `"xmp"` are identical). An
/// empty extension returns `source_path` unchanged.
std::string sidecar_path_for(const std::string& source_path, const std::string& ext);

}  // namespace bt
