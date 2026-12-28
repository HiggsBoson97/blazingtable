#include "core/cull_policy.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <numeric>
#include <string>
#include <utility>
#include <vector>

namespace bt {
namespace {

float finite_or(float v, float fallback) { return std::isfinite(v) ? v : fallback; }

float clampf(float v, float lo, float hi) {
  if (!std::isfinite(v)) return lo;
  return v < lo ? lo : (v > hi ? hi : v);
}

float clamp01(float v) { return clampf(v, 0.0f, 1.0f); }

std::string fmt3(float v) {
  if (!std::isfinite(v)) v = 0.0f;
  char buf[32];
  std::snprintf(buf, sizeof(buf), "%.3f", static_cast<double>(v));
  return std::string(buf);
}

std::string json_escape(const std::string& s) {
  std::string o;
  o.reserve(s.size() + 8);
  for (char c : s) {
    if (c == '"' || c == '\\') {
      o += '\\';
      o += c;
    } else if (c == '\n') {
      o += "\\n";
    } else if (c == '\r') {
      o += "\\r";
    } else if (c == '\t') {
      o += "\\t";
    } else if (static_cast<unsigned char>(c) < 0x20) {
      char buf[8];
      std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(static_cast<unsigned char>(c)));
      o += buf;
    } else {
      o += c;
    }
  }
  return o;
}

uint64_t popcount64(uint64_t v) {
#if defined(__clang__) || defined(__GNUC__)
  return static_cast<uint64_t>(__builtin_popcountll(v));
#else
  uint64_t c = 0;
  while (v != 0) {
    c += v & 1u;
    v >>= 1u;
  }
  return c;
#endif
}

int parse_burst_number(const std::string& id) {
  size_t i = 0;
  while (i < id.size() && !(id[i] >= '0' && id[i] <= '9')) ++i;
  int n = 0;
  for (; i < id.size() && id[i] >= '0' && id[i] <= '9'; ++i) {
    n = n * 10 + (id[i] - '0');
    if (n > 1000000) break;
  }
  return n;
}

struct Thresholds {
  float pick_min;
  float reject_max;
  bool eye_hard_reject;
};

Thresholds thresholds_for(CullStrictness s) {
  switch (s) {
    case CullStrictness::Lenient:
      return {45.0f, 18.0f, false};
    case CullStrictness::Moderate:
      return {58.0f, 28.0f, false};
    case CullStrictness::Strict:
      return {70.0f, 38.0f, true};
    case CullStrictness::Extreme:
      return {82.0f, 50.0f, true};
  }
  return {58.0f, 28.0f, false};
}

// WHY: Telemetry sub-score 0..100. Unknown signals stay neutral, never punitive.
float telemetry_score_100(const CullTelemetryInput& f) {
  const float focus_sharpness = finite_or(f.focus_sharpness, 0.0f);
  const float raw_sharpness = finite_or(f.raw_sharpness, 0.0f);
  float sharp = 0.5f;
  if (focus_sharpness > 0.0f) {
    sharp = clamp01(focus_sharpness / 100.0f);
  } else if (raw_sharpness > 0.0f) {
    sharp = clamp01(raw_sharpness / (raw_sharpness + 20.0f));
  }

  float eye = 1.0f;
  if (f.face_count > 0) {
    eye = clamp01(1.0f - clamp01(finite_or(f.eye_closed_confidence, 0.0f)));
    if (!f.eyes_open) eye = std::min(eye, 0.25f);
  }

  const float clip_hi = std::max(0.0f, finite_or(f.clip_hi_pct, 0.0f));
  const float clip_lo = std::max(0.0f, finite_or(f.clip_lo_pct, 0.0f));
  const float clip_bad = clamp01((0.6f * clip_hi + 0.4f * clip_lo) / 10.0f);

  const float luma = finite_or(f.mean_luma, 0.0f);
  float expo = 1.0f;
  if (luma > 0.0f) expo = clamp01(1.0f - std::fabs(luma - 0.45f) / 0.45f);

  const float s = 0.55f * sharp + 0.25f * eye + 0.10f * (1.0f - clip_bad) + 0.10f * expo;
  return clamp01(s) * 100.0f;
}

// WHY: Measured discriminator (12/12 on controlled pairs): keeper_score - 5*blur - 5*under.
float decision_score_100(const DecisionalCullScores& d) {
  const float keeper = clampf(finite_or(d.keeper_score_1_10, 0.0f), 0.0f, 10.0f);
  const float blur = clamp01(finite_or(d.blur_noul, 0.0f));
  const float under = clamp01(finite_or(d.under_noul, 0.0f));
  const float raw = keeper - 5.0f * blur - 5.0f * under;
  return clampf(raw / 10.0f, 0.0f, 1.0f) * 100.0f;
}

float telemetry_penalty_100(const CullTelemetryInput& f) {
  float pen = 0.0f;
  const float eye_closed = clamp01(finite_or(f.eye_closed_confidence, 0.0f));
  if (f.face_count > 0 && eye_closed >= 0.5f) pen += 18.0f * eye_closed;
  const float clip_hi = std::max(0.0f, finite_or(f.clip_hi_pct, 0.0f));
  const float clip_lo = std::max(0.0f, finite_or(f.clip_lo_pct, 0.0f));
  if (clip_hi >= 8.0f) pen += std::min(12.0f, (clip_hi - 8.0f) * 0.8f);
  if (clip_lo >= 15.0f) pen += std::min(8.0f, (clip_lo - 15.0f) * 0.5f);
  return pen;
}

struct Work {
  float composite = 0.0f;
  float hybrid_score = 0.0f;
  bool hybrid = false;
  bool band_unresolved = false;
  bool near_uniform = false;
  bool low_confidence = false;
  bool unresolved = false;
  bool is_winner = false;
  bool eyes_closed = false;
  float focus_sharpness = 0.0f;
  float raw_sharpness = 0.0f;
  float eye_closed_confidence = 0.0f;
  float clip_hi_pct = 0.0f;
  float mean_luma = 0.45f;
  std::vector<std::string> notes;
};

bool better_frame(const Work& a, const std::string& pa, const Work& b, const std::string& pb) {
  if (a.composite != b.composite) return a.composite > b.composite;
  // WHY: Deterministic telemetry tie-break: sharper focus, then cleaner eyes, then
  // WHY: cleaner highlights, then exposure closest to middle grey, then path order.
  if (a.focus_sharpness != b.focus_sharpness) return a.focus_sharpness > b.focus_sharpness;
  if (a.raw_sharpness != b.raw_sharpness) return a.raw_sharpness > b.raw_sharpness;
  if (a.eye_closed_confidence != b.eye_closed_confidence)
    return a.eye_closed_confidence < b.eye_closed_confidence;
  if (a.clip_hi_pct != b.clip_hi_pct) return a.clip_hi_pct < b.clip_hi_pct;
  const float da = std::fabs(a.mean_luma - 0.45f);
  const float db = std::fabs(b.mean_luma - 0.45f);
  if (da != db) return da < db;
  return pa < pb;
}

bool same_burst(const CullTelemetryInput& a, const CullTelemetryInput& b,
                const CullPolicyOptions& opts) {
  const double window = std::max(0.0, opts.burst_hash_window_sec);
  const double gap = b.timestamp_sec - a.timestamp_sec;
  const bool time_known = a.timestamp_sec > 0.0 && b.timestamp_sec > 0.0;
  const bool both_hash = a.has_dhash && b.has_dhash;
  const int threshold = std::max(0, std::min(64, opts.hamming_threshold));
  if (both_hash) {
    const uint64_t dist = dhash_hamming(a.dhash_64, b.dhash_64);
    if (dist <= static_cast<uint64_t>(threshold)) {
      if (!time_known) return true;
      if (gap >= 0.0 && gap <= window) return true;
    }
  }
  if (time_known && gap >= 0.0 && gap <= std::max(0.0, opts.burst_time_gap_sec)) return true;
  return false;
}

}  // namespace

uint64_t dhash_hamming(uint64_t a, uint64_t b) { return popcount64(a ^ b); }

bool parse_cull_strictness(const std::string& text, CullStrictness& out) {
  if (text == "lenient") {
    out = CullStrictness::Lenient;
    return true;
  }
  if (text == "moderate") {
    out = CullStrictness::Moderate;
    return true;
  }
  if (text == "strict") {
    out = CullStrictness::Strict;
    return true;
  }
  if (text == "extreme") {
    out = CullStrictness::Extreme;
    return true;
  }
  return false;
}

const char* cull_strictness_name(CullStrictness strictness) {
  switch (strictness) {
    case CullStrictness::Lenient:
      return "lenient";
    case CullStrictness::Moderate:
      return "moderate";
    case CullStrictness::Strict:
      return "strict";
    case CullStrictness::Extreme:
      return "extreme";
  }
  return "moderate";
}

bool validate_cull_target_pct(int pct, std::string& err) {
  if (pct == 0) return true;  // disabled
  if (pct < kCullTargetMinPct || pct > kCullTargetMaxPct) {
    err = "cull-to-target must be an integer percent in [" + std::to_string(kCullTargetMinPct) +
          ", " + std::to_string(kCullTargetMaxPct) + "] (got " + std::to_string(pct) + ")";
    return false;
  }
  return true;
}

bool parse_cull_target_pct(const std::string& text, int& out_pct, std::string& err) {
  if (text.empty()) {
    err = "cull-to-target requires an integer percent";
    return false;
  }
  size_t n = text.size();
  if (text.back() == '%') n -= 1;
  if (n == 0 || n > 3) {
    err = "cull-to-target must be an integer percent in [10, 60]";
    return false;
  }
  int v = 0;
  for (size_t i = 0; i < n; ++i) {
    if (text[i] < '0' || text[i] > '9') {
      err = "cull-to-target must be an integer percent in [10, 60]";
      return false;
    }
    v = v * 10 + (text[i] - '0');
  }
  if (v == 0 || v < kCullTargetMinPct || v > kCullTargetMaxPct) {
    err = "cull-to-target must be an integer percent in [" + std::to_string(kCullTargetMinPct) +
          ", " + std::to_string(kCullTargetMaxPct) + "] (got " + std::to_string(v) + ")";
    return false;
  }
  out_pct = v;
  return true;
}

bool validate_cull_policy_options(const CullPolicyOptions& opts, std::string& err) {
  if (!validate_cull_target_pct(opts.cull_to_target_pct, err)) return false;
  if (!std::isfinite(opts.burst_time_gap_sec) || opts.burst_time_gap_sec < 0.0) {
    err = "burst_time_gap_sec must be finite and >= 0";
    return false;
  }
  if (!std::isfinite(opts.burst_hash_window_sec) || opts.burst_hash_window_sec < 0.0) {
    err = "burst_hash_window_sec must be finite and >= 0";
    return false;
  }
  if (opts.hamming_threshold < 0 || opts.hamming_threshold > 64) {
    err = "hamming_threshold must be in [0, 64]";
    return false;
  }
  if (!std::isfinite(opts.noul_low) || !std::isfinite(opts.noul_high) ||
      opts.noul_low < 0.0f || opts.noul_high > 1.0f || opts.noul_low >= opts.noul_high) {
    err = "noul band must satisfy 0 <= low < high <= 1";
    return false;
  }
  if (!std::isfinite(opts.near_uniform_margin) || opts.near_uniform_margin < 0.0f ||
      opts.near_uniform_margin > 1.0f) {
    err = "near_uniform_margin must be in [0, 1]";
    return false;
  }
  if (!std::isfinite(opts.confidence_floor) || opts.confidence_floor < 0.0f ||
      opts.confidence_floor > 1.0f) {
    err = "confidence_floor must be in [0, 1]";
    return false;
  }
  return true;
}

std::vector<std::string> assign_burst_ids(const std::vector<CullTelemetryInput>& frames,
                                          const CullPolicyOptions& opts) {
  const size_t n = frames.size();
  std::vector<std::string> ids(n);
  if (n == 0) return ids;
  std::vector<size_t> order(n);
  std::iota(order.begin(), order.end(), size_t(0));
  std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
    if (frames[a].timestamp_sec != frames[b].timestamp_sec)
      return frames[a].timestamp_sec < frames[b].timestamp_sec;
    if (frames[a].path != frames[b].path) return frames[a].path < frames[b].path;
    return a < b;
  });
  int burst = 1;
  char buf[32];
  for (size_t k = 0; k < n; ++k) {
    if (k > 0) {
      const CullTelemetryInput& prev = frames[order[k - 1]];
      const CullTelemetryInput& cur = frames[order[k]];
      if (!same_burst(prev, cur, opts)) ++burst;
    }
    std::snprintf(buf, sizeof(buf), "burst-%03d", burst);
    ids[order[k]] = buf;
  }
  return ids;
}

int cull_target_count(size_t frame_count, int pct) {
  if (frame_count == 0 || pct <= 0) return 0;
  const double raw = (static_cast<double>(frame_count) * static_cast<double>(pct)) / 100.0;
  int target = static_cast<int>(std::ceil(raw - 1e-9));
  if (target < 0) target = 0;
  if (static_cast<size_t>(target) > frame_count) target = static_cast<int>(frame_count);
  return target;
}

std::vector<CullDecisionOutput> evaluate_cull_policy(
    const std::vector<CullTelemetryInput>& frames,
    const std::vector<DecisionalCullScores>& decisional,
    const CullPolicyOptions& opts) {
  const size_t n = frames.size();
  std::vector<CullDecisionOutput> out(n);
  if (n == 0) return out;

  CullPolicyOptions w_opts = opts;
  {
    std::string err;
    if (w_opts.cull_to_target_pct != 0 && !validate_cull_target_pct(w_opts.cull_to_target_pct, err))
      w_opts.cull_to_target_pct = 0;
    if (!std::isfinite(w_opts.noul_low) || w_opts.noul_low < 0.0f || w_opts.noul_low > 1.0f)
      w_opts.noul_low = kCullNoulBandLow;
    if (!std::isfinite(w_opts.noul_high) || w_opts.noul_high > 1.0f ||
        w_opts.noul_high <= w_opts.noul_low)
      w_opts.noul_high = kCullNoulBandHigh;
    if (!std::isfinite(w_opts.near_uniform_margin) || w_opts.near_uniform_margin < 0.0f)
      w_opts.near_uniform_margin = 0.15f;
    if (!std::isfinite(w_opts.confidence_floor) || w_opts.confidence_floor < 0.0f)
      w_opts.confidence_floor = 0.20f;
  }

  const std::vector<std::string> bids = assign_burst_ids(frames, w_opts);

  std::vector<Work> work(n);
  auto in_band = [&](float v) -> bool {
    if (!std::isfinite(v)) return false;
    return v >= w_opts.noul_low - 1e-6f && v <= w_opts.noul_high + 1e-6f;
  };

  for (size_t i = 0; i < n; ++i) {
    const CullTelemetryInput& f = frames[i];
    Work& w = work[i];
    w.focus_sharpness = finite_or(f.focus_sharpness, 0.0f);
    w.raw_sharpness = finite_or(f.raw_sharpness, 0.0f);
    w.eye_closed_confidence = clamp01(finite_or(f.eye_closed_confidence, 0.0f));
    w.clip_hi_pct = std::max(0.0f, finite_or(f.clip_hi_pct, 0.0f));
    const float luma = finite_or(f.mean_luma, 0.0f);
    w.mean_luma = luma > 0.0f ? luma : 0.45f;
    w.eyes_closed = f.face_count > 0 && (!f.eyes_open || w.eye_closed_confidence >= 0.5f);

    const float telemetry = telemetry_score_100(f);
    const bool have_dec = i < decisional.size() && decisional[i].present;
    w.hybrid = have_dec;
    float base = telemetry;
    if (have_dec) {
      const DecisionalCullScores& d = decisional[i];
      const float decision = decision_score_100(d);
      // WHY: 0.80 decisional (the verified keeper_score - 5*blur - 5*under discriminator)
      // WHY: + 0.20 telemetry keeps the verified ordering while letting focus/exposure
      // WHY: break near-ties deterministically.
      base = 0.80f * decision + 0.20f * telemetry;
      if (in_band(d.blur_noul)) {
        w.band_unresolved = true;
        w.notes.push_back("blur_noul_in_unresolved_band:" + fmt3(d.blur_noul));
      }
      if (in_band(d.under_noul)) {
        w.band_unresolved = true;
        w.notes.push_back("under_noul_in_unresolved_band:" + fmt3(d.under_noul));
      }
      if (finite_or(d.choice_confidence, 0.0f) < w_opts.confidence_floor) {
        w.low_confidence = true;
        w.notes.push_back("choice_confidence_below_floor:" + fmt3(d.choice_confidence));
      }
    }
    w.hybrid_score = base;
    w.composite = clampf(base - telemetry_penalty_100(f), 0.0f, 100.0f);
  }

  int max_burst = 0;
  for (const auto& id : bids) max_burst = std::max(max_burst, parse_burst_number(id));
  if (max_burst <= 0) max_burst = 1;
  std::vector<std::vector<size_t>> groups(static_cast<size_t>(max_burst));
  for (size_t i = 0; i < n; ++i) {
    int bnum = parse_burst_number(bids[i]);
    if (bnum < 1) bnum = 1;
    if (bnum > max_burst) bnum = max_burst;
    groups[static_cast<size_t>(bnum - 1)].push_back(i);
  }

  std::vector<std::vector<size_t>> ranked(groups.size());
  for (size_t g = 0; g < groups.size(); ++g) {
    ranked[g] = groups[g];
    std::sort(ranked[g].begin(), ranked[g].end(), [&](size_t a, size_t b) {
      return better_frame(work[a], frames[a].path, work[b], frames[b].path);
    });
    if (ranked[g].empty()) continue;
    Work& best = work[ranked[g][0]];
    best.is_winner = true;
    if (ranked[g].size() >= 2) {
      const size_t second = ranked[g][1];
      const float gap = (best.composite - work[second].composite) / 100.0f;
      if (gap < w_opts.near_uniform_margin) {
        best.near_uniform = true;
        work[second].near_uniform = true;
        best.notes.push_back("near_uniform_burst_gap:" + fmt3(gap));
        work[second].notes.push_back("near_uniform_burst_gap:" + fmt3(gap));
      }
    }
  }

  for (size_t i = 0; i < n; ++i) {
    Work& w = work[i];
    w.unresolved = w.band_unresolved || w.near_uniform || w.low_confidence;
  }

  // WHY: Deterministic telemetry tie-break is logged for every unresolved burst so a
  // WHY: human reviewer sees exactly which telemetry decided the provisional order.
  for (size_t g = 0; g < groups.size(); ++g) {
    if (ranked[g].empty()) continue;
    const size_t win = ranked[g][0];
    for (size_t idx : ranked[g]) {
      if (!work[idx].unresolved) continue;
      const Work& ww = work[win];
      std::string note = "telemetry_tiebreak:burst=" + bids[idx] + " winner=" + frames[win].path +
                         " focus_sharpness=" + fmt3(ww.focus_sharpness) +
                         " raw_sharpness=" + fmt3(ww.raw_sharpness) +
                         " eye_closed_confidence=" + fmt3(ww.eye_closed_confidence) +
                         " clip_hi_pct=" + fmt3(ww.clip_hi_pct) +
                         " mean_luma=" + fmt3(ww.mean_luma);
      work[idx].notes.push_back(note);
    }
  }

  const Thresholds th = thresholds_for(w_opts.strictness);

  std::vector<char> selected(n, 0);
  int target = 0;
  if (w_opts.cull_to_target_pct > 0) {
    target = cull_target_count(n, w_opts.cull_to_target_pct);
    struct BurstInfo {
      std::vector<size_t> order;
      bool strong = false;
      float best = 0.0f;
      std::string first_path;
    };
    std::vector<BurstInfo> infos;
    for (size_t g = 0; g < ranked.size(); ++g) {
      if (ranked[g].empty()) continue;
      BurstInfo info;
      info.order = ranked[g];
      info.best = work[ranked[g][0]].composite;
      info.strong = info.best >= th.reject_max;
      info.first_path = frames[ranked[g][0]].path;
      infos.push_back(std::move(info));
    }
    std::sort(infos.begin(), infos.end(), [](const BurstInfo& a, const BurstInfo& b) {
      if (a.strong != b.strong) return a.strong > b.strong;
      if (a.best != b.best) return a.best > b.best;
      return a.first_path < b.first_path;
    });
    // WHY: Round-robin passes: burst rank #1 of every strong burst before any burst
    // WHY: rank #2, then #3, ... and only then the weak bursts. Unresolved frames are
    // WHY: never hard-picked and simply yield their slot to the next eligible frame.
    size_t max_depth = 0;
    for (const auto& info : infos) max_depth = std::max(max_depth, info.order.size());
    size_t picked = 0;
    for (int phase = 0; phase < 2 && picked < static_cast<size_t>(target); ++phase) {
      const bool want_strong = (phase == 0);
      for (size_t depth = 0; depth < max_depth && picked < static_cast<size_t>(target); ++depth) {
        for (const auto& info : infos) {
          if (info.strong != want_strong) continue;
          if (picked >= static_cast<size_t>(target)) break;
          if (depth >= info.order.size()) continue;
          const size_t idx = info.order[depth];
          if (work[idx].unresolved) continue;  // an unresolved frame is never a hard pick
          if (selected[idx]) continue;
          selected[idx] = 1;
          ++picked;
        }
      }
    }
  }

  for (size_t i = 0; i < n; ++i) {
    const Work& w = work[i];
    CullDecisionOutput& o = out[i];
    o.path = frames[i].path;
    o.burst_id = bids[i];
    o.is_burst_winner = w.is_winner;
    o.composite_score = w.composite;
    o.decision_mode = w.hybrid ? "hybrid_decisional" : "telemetry_only";
    o.unresolved_review = w.unresolved;
    o.reasons = {};
    o.review_notes = w.notes;

    std::string flag;
    if (w_opts.cull_to_target_pct > 0) {
      if (selected[i]) {
        flag = "pick";
        o.reasons.push_back("cull_to_target_selected");
      } else if (w.unresolved) {
        flag = "review";
        o.reasons.push_back(w.is_winner ? "burst_winner_unresolved_review"
                                        : "unresolved_runner_up_review");
      } else if (w.composite >= th.reject_max) {
        flag = "review";
        o.reasons.push_back("cull_to_target_runner_up_review");
      } else {
        flag = "reject";
        o.reasons.push_back("cull_to_target_below_floor_reject");
      }
    } else if (w.unresolved) {
      flag = "review";
      o.reasons.push_back(w.is_winner ? "burst_winner_unresolved_review"
                                      : "unresolved_runner_up_review");
    } else if (th.eye_hard_reject && w.eyes_closed) {
      flag = "reject";
      o.reasons.push_back("eyes_closed_hard_reject");
    } else if (w.is_winner) {
      if (w.composite >= th.pick_min) {
        flag = "pick";
        o.reasons.push_back(w.hybrid ? "hybrid_score_above_pick_threshold"
                                     : "telemetry_score_above_pick_threshold");
      } else if (w.composite >= th.reject_max) {
        flag = "review";
        o.reasons.push_back("composite_in_review_band");
      } else {
        flag = "reject";
        o.reasons.push_back("composite_below_reject_threshold");
      }
    } else {
      // WHY: A non-winner never outranks its burst winner: it is review or reject.
      if (w.composite >= th.reject_max) {
        flag = "review";
        o.reasons.push_back("burst_runner_up_review");
      } else {
        flag = "reject";
        o.reasons.push_back("burst_runner_up_reject");
      }
    }

    o.flag = flag;
    if (flag == "pick") {
      if (w_opts.cull_to_target_pct > 0) {
        o.color_label = "Blue";
        o.star_rating = w.composite >= 88.0f ? 5 : 4;
      } else {
        o.color_label = "Green";
        o.star_rating = w.composite >= 90.0f ? 5 : 4;
      }
    } else if (flag == "review") {
      o.color_label = "Yellow";
      o.star_rating = 3;
    } else {
      o.color_label = "Red";
      o.star_rating = w.composite >= 30.0f ? 2 : 1;
    }
  }
  return out;
}

std::string format_cull_policy_json(const std::vector<CullDecisionOutput>& decisions,
                                    const CullPolicyOptions& opts) {
  int picks = 0, reviews = 0, rejects = 0, unresolved = 0, hybrid = 0;
  std::vector<std::string> burst_ids;
  for (const auto& d : decisions) {
    if (d.flag == "pick") ++picks;
    else if (d.flag == "reject") ++rejects;
    else ++reviews;
    if (d.unresolved_review) ++unresolved;
    if (d.decision_mode == "hybrid_decisional") ++hybrid;
    if (std::find(burst_ids.begin(), burst_ids.end(), d.burst_id) == burst_ids.end())
      burst_ids.push_back(d.burst_id);
  }
  std::string mode = "telemetry_only";
  if (hybrid > 0) mode = (hybrid == static_cast<int>(decisions.size())) ? "hybrid_decisional" : "mixed_decisional";
  int target = 0;
  if (opts.cull_to_target_pct > 0)
    target = cull_target_count(decisions.size(), opts.cull_to_target_pct);

  std::string os;
  os.reserve(256 + decisions.size() * 320);
  os += "{\n";
  os += "  \"ok\": true,\n";
  os += "  \"policy\": \"p21-decisional-cull\",\n";
  os += "  \"strictness\": \"" + std::string(cull_strictness_name(opts.strictness)) + "\",\n";
  os += "  \"decision_mode\": \"" + mode + "\",\n";
  os += "  \"count\": " + std::to_string(decisions.size()) + ",\n";
  os += "  \"burst_count\": " + std::to_string(burst_ids.size()) + ",\n";
  os += "  \"cull_to_target\": {\"pct\": " + std::to_string(opts.cull_to_target_pct) +
        ", \"target\": " + std::to_string(target) + ", \"selected\": " + std::to_string(picks) + "},\n";
  os += "  \"summary\": {\"picks\": " + std::to_string(picks) + ", \"reviews\": " +
        std::to_string(reviews) + ", \"rejects\": " + std::to_string(rejects) +
        ", \"unresolved\": " + std::to_string(unresolved) + "},\n";
  os += "  \"items\": [\n";
  for (size_t i = 0; i < decisions.size(); ++i) {
    const auto& d = decisions[i];
    if (i) os += ",\n";
    os += "    {\"path\": \"" + json_escape(d.path) + "\"";
    os += ", \"burst_id\": \"" + json_escape(d.burst_id) + "\"";
    os += ", \"is_burst_winner\": " + std::string(d.is_burst_winner ? "true" : "false");
    os += ", \"composite_score\": " + fmt3(d.composite_score);
    os += ", \"decision_mode\": \"" + json_escape(d.decision_mode) + "\"";
    os += ", \"flag\": \"" + json_escape(d.flag) + "\"";
    os += ", \"star_rating\": " + std::to_string(d.star_rating);
    os += ", \"color_label\": \"" + json_escape(d.color_label) + "\"";
    os += ", \"unresolved_review\": " + std::string(d.unresolved_review ? "true" : "false");
    os += ", \"reasons\": [";
    for (size_t k = 0; k < d.reasons.size(); ++k) {
      if (k) os += ", ";
      os += "\"" + json_escape(d.reasons[k]) + "\"";
    }
    os += "], \"review_notes\": [";
    for (size_t k = 0; k < d.review_notes.size(); ++k) {
      if (k) os += ", ";
      os += "\"" + json_escape(d.review_notes[k]) + "\"";
    }
    os += "]}";
  }
  os += "\n  ]\n}\n";
  return os;
}

}  // namespace bt
