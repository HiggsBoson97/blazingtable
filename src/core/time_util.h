#pragma once

#include <chrono>

namespace bt {

// ONE monotonic wall clock for every timing field in the engine and the CLI.
// Milliseconds since the steady_clock epoch: always used as a difference, never
// as a calendar date, so a warm run can never look like a cold one.
inline double now_ms() {
  using clk = std::chrono::steady_clock;
  return std::chrono::duration<double, std::milli>(clk::now().time_since_epoch()).count();
}

}  // namespace bt
