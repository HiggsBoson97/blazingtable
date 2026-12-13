#pragma once

// Blazingtable version — ONE definition for ONE binary.
//
// CMake sets BLAZINGTABLE_VERSION from PROJECT_VERSION on the core target and
// propagates it publicly, so `blazingtable --version`, the `.btgrade`
// `software` hint, the agent descriptor and the diagnostics all report the same
// string. The fallback below only exists so a standalone `clang++ -fsyntax-only`
// of a single file still compiles.
#ifndef BLAZINGTABLE_VERSION
#define BLAZINGTABLE_VERSION "0.8.1"
#endif
