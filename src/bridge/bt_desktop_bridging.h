#pragma once

// Combined Objective-C bridging header for the native Swift 6 Desktop app.
//
// SwiftUI can import exactly ONE bridging header, so this file is the single
// import surface for the two C ABIs the Desktop app is allowed to touch:
//
//   * bridge/bt_capi.h        per-image editor engine (RAW load, previews,
//                             scene intel, Media Engine export, live socket).
//                             This is the ONLY place the Desktop app may ask
//                             for a full-res export.
//   * studio/studio_capi.h    the Studio Kernel: documents, branches, commits,
//                             the AI Edit Ledger, .xmp boundary and the
//                             zero-copy viewport render. Zero duplicated state:
//                             the Desktop app, blazingtable-studio, the MCP
//                             server and the CLI all drive this same kernel.
//
// Nothing Objective-C/C++-only leaks through: both headers are plain C, so
// Swift imports them directly with no shim types.

#include "bridge/bt_capi.h"
#include "studio/studio_capi.h"
