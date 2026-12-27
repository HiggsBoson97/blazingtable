#pragma once

/// Strict, full-consumption numeric flag parsing shared by every CLI adapter.
///
/// The platform `atoi` / `atof` converters consume a prefix ("10mb" -> 10),
/// clamp overflow to 0 / INT_MAX, and pass NaN / Inf straight through. A
/// malformed numeric flag therefore degraded into a silent default budget or
/// viewport instead of failing the command. Every numeric flag adapter parses
/// through this header: the WHOLE token must be consumed, the value must be
/// finite and inside the caller's range, and a rejection is always a loud
/// `kExitUsage` — never a fallback.

#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>

namespace bt {
namespace cli {

namespace detail {

inline bool has_forbidden_lead(const char* s) {
  if (!s || !*s) return true;
  // WHY: strtoll/strtod skip leading whitespace; a flag value must not.
  return *s == ' ' || *s == '\t' || *s == '\n' || *s == '\r' || *s == '\v' ||
         *s == '\f';
}

inline bool has_hex_prefix(const char* s) {
  const char* p = s;
  if (*p == '+' || *p == '-') ++p;
  return (p[0] == '0') && (p[1] == 'x' || p[1] == 'X');
}

}  // namespace detail

/// Bytes of a budget ceiling that keeps the MiB -> byte cast inside uint64.
constexpr uint64_t kMaxBudgetBytes = 1ull << 50;  // 1 PiB
/// The same ceiling expressed in MiB (1 << 30 MiB == 1 PiB).
constexpr uint64_t kMaxBudgetMb = 1ull << 30;

/// Parses the entire token `s` as a base-10 int64. Rejects empty input,
/// leading whitespace, trailing garbage ("10abc"), and overflow.
inline bool parse_strict_i64(const char* s, int64_t& out) {
  if (detail::has_forbidden_lead(s)) return false;
  errno = 0;
  char* end = nullptr;
  const long long v = std::strtoll(s, &end, 10);
  if (end == s || *end != '\0' || errno == ERANGE) return false;
  out = static_cast<int64_t>(v);
  return true;
}

/// Range-checked int64: fails when the value is outside [lo, hi].
inline bool parse_strict_i64_range(const char* s, int64_t lo, int64_t hi, int64_t& out) {
  int64_t v = 0;
  if (!parse_strict_i64(s, v)) return false;
  if (v < lo || v > hi) return false;
  out = v;
  return true;
}

/// Parses the entire token `s` as a base-10 uint64. A leading '-' is rejected
/// outright (strtoull would otherwise wrap it into a huge value).
inline bool parse_strict_u64(const char* s, uint64_t& out) {
  if (detail::has_forbidden_lead(s) || *s == '-') return false;
  errno = 0;
  char* end = nullptr;
  const unsigned long long v = std::strtoull(s, &end, 10);
  if (end == s || *end != '\0' || errno == ERANGE) return false;
  out = static_cast<uint64_t>(v);
  return true;
}

/// Parses a non-negative integer that must fit in uint32 (`0` allowed).
inline bool parse_strict_u32(const char* s, uint32_t& out) {
  uint64_t v = 0;
  if (!parse_strict_u64(s, v)) return false;
  if (v > 0xFFFFFFFFull) return false;
  out = static_cast<uint32_t>(v);
  return true;
}

/// Parses the entire token as a finite double. Rejects empty input, leading
/// whitespace, trailing garbage, hex float literals, `nan`, `inf` and `-inf`.
inline bool parse_strict_double(const char* s, double& out) {
  if (detail::has_forbidden_lead(s) || detail::has_hex_prefix(s)) return false;
  errno = 0;
  char* end = nullptr;
  const double v = std::strtod(s, &end);
  if (end == s || *end != '\0' || errno == ERANGE || !std::isfinite(v)) return false;
  out = v;
  return true;
}

/// Range-checked double: fails when the value is outside [lo, hi].
inline bool parse_strict_double_range(const char* s, double lo, double hi, double& out) {
  double v = 0.0;
  if (!parse_strict_double(s, v)) return false;
  if (v < lo || v > hi) return false;
  out = v;
  return true;
}

/// Parses a memory budget in MiB into bytes. Only an explicit, strictly
/// positive, finite amount up to `kMaxBudgetMb` is accepted: zero is ambiguous
/// with "no override" and is rejected, so a caller can never accidentally fall
/// back to the configured default.
inline bool parse_mebibytes_to_bytes(const char* s, uint64_t& out_bytes) {
  double mb = 0.0;
  if (!parse_strict_double_range(s, 0.0, double(kMaxBudgetMb), mb)) return false;
  if (!(mb > 0.0)) return false;
  const double bytes = mb * 1048576.0;
  if (!std::isfinite(bytes) || bytes < 1.0 || bytes > double(kMaxBudgetBytes)) return false;
  out_bytes = static_cast<uint64_t>(bytes);
  return true;
}

/// Parses a `WxH` viewport pair: two full-consumption non-negative u32 values
/// separated by a single 'x'. Partial reads ("10x") are rejected.
inline bool parse_strict_viewport(const char* s, uint32_t& w, uint32_t& h) {
  if (detail::has_forbidden_lead(s)) return false;
  const char* sep = nullptr;
  for (const char* p = s; *p; ++p) {
    if (*p == 'x' || *p == 'X') {
      if (sep) return false;
      sep = p;
    }
  }
  if (!sep || sep == s || sep[1] == '\0') return false;
  char buf[32];
  const size_t head = static_cast<size_t>(sep - s);
  const size_t tail = std::strlen(sep + 1);
  if (head >= sizeof(buf) || tail >= sizeof(buf)) return false;
  buf[head] = '\0';
  for (size_t i = 0; i < head; ++i) buf[i] = s[i];
  uint32_t pw = 0, ph = 0;
  if (!parse_strict_u32(buf, pw)) return false;
  buf[tail] = '\0';
  for (size_t i = 0; i < tail; ++i) buf[i] = sep[1 + i];
  if (!parse_strict_u32(buf, ph)) return false;
  w = pw;
  h = ph;
  return true;
}

}  // namespace cli
}  // namespace bt
