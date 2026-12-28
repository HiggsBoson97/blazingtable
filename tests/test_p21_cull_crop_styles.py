#!/usr/bin/env python3
"""P21 Wave 1 Track C — decisional cull policy, crop candidates, curated styles, auto-triggers.

Compiles a standalone C++17 driver against the pure core translation units
(src/core/cull_policy.cpp + src/core/decisional_crop_styles.cpp) with
-Wall -Wextra -Werror -fno-fast-math and asserts the measured Step 0 contracts:

  * dHash Hamming distance + timestamp/hash burst clustering (2.5 s / <=10 bits / 10 s window);
  * hybrid vs telemetry-only honest decision_mode labeling;
  * unresolved band [0.35, 0.65] and near-uniform burst tie-break routing to review;
  * strictness monotonicity lenient >= moderate >= strict >= extreme (picks) and rejects;
  * cull-to-target 10/25/60 % selection + strict rejection of 5 % / 80 % / garbage;
  * 3-5 crop candidates always inside [0,1], bounded horizon straighten with an
    inscribed safe rectangle (no black corners), embedded image asset slots +
    pinned "none" escape option in the Jev choice JSON;
  * all 8 curated styles use only real catalog ops/params (live binary schema ops
    when built, else module_catalog source parse);
  * auto-trigger fires ai_raw_denoise on ISO 12800 even with flat denoise noul 0.15
    and stays off on clean ISO 100.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BUILD_DIR = Path("/tmp/bt_w1_c")

PASS = 0
FAIL = 0


def check(name: str, ok: bool, detail: str = "") -> None:
    global PASS, FAIL
    if ok:
        PASS += 1
        print(f"[PASS] {name}" + (f": {detail}" if detail else ""), flush=True)
    else:
        FAIL += 1
        print(f"[FAIL] {name}" + (f": {detail}" if detail else ""), flush=True)


DRIVER_SRC = r"""
#include "core/cull_policy.h"
#include "core/decisional_crop_styles.h"

#include <cmath>
#include <cstdio>
#include <string>
#include <utility>
#include <vector>

using namespace bt;

namespace {

std::string esc(const std::string& s) {
  std::string o;
  for (char c : s) {
    if (c == '"' || c == '\\') { o += '\\'; o += c; }
    else if (c == '\n') { o += "\\n"; }
    else if (c == '\r') { o += "\\r"; }
    else if (c == '\t') { o += "\\t"; }
    else { o += c; }
  }
  return o;
}

std::string quote(const std::string& s) { return "\"" + esc(s) + "\""; }
std::string boolean(bool b) { return b ? "true" : "false"; }

std::string fx(float v, const char* fmt) {
  if (!std::isfinite(v)) v = 0.0f;
  char b[64];
  std::snprintf(b, sizeof(b), fmt, static_cast<double>(v));
  return std::string(b);
}

std::string str_list(const std::vector<std::string>& v) {
  std::string o = "[";
  for (size_t i = 0; i < v.size(); ++i) {
    if (i) o += ",";
    o += quote(v[i]);
  }
  o += "]";
  return o;
}

std::string decisions_json(const std::vector<CullDecisionOutput>& v) {
  std::string o = "[";
  for (size_t i = 0; i < v.size(); ++i) {
    if (i) o += ",";
    const CullDecisionOutput& d = v[i];
    o += "{";
    o += "\"path\":" + quote(d.path);
    o += ",\"burst_id\":" + quote(d.burst_id);
    o += ",\"is_burst_winner\":" + boolean(d.is_burst_winner);
    o += ",\"composite_score\":" + fx(d.composite_score, "%.3f");
    o += ",\"decision_mode\":" + quote(d.decision_mode);
    o += ",\"flag\":" + quote(d.flag);
    o += ",\"star_rating\":" + std::to_string(d.star_rating);
    o += ",\"color_label\":" + quote(d.color_label);
    o += ",\"unresolved_review\":" + boolean(d.unresolved_review);
    o += ",\"reasons\":" + str_list(d.reasons);
    o += ",\"review_notes\":" + str_list(d.review_notes);
    o += "}";
  }
  o += "]";
  return o;
}

CullTelemetryInput mk(const std::string& path, double ts, uint64_t hash, bool has_hash,
                      float focus, float luma) {
  CullTelemetryInput f;
  f.path = path;
  f.timestamp_sec = ts;
  f.dhash_64 = hash;
  f.has_dhash = has_hash;
  f.raw_sharpness = focus;
  f.focus_sharpness = focus;
  f.mean_luma = luma;
  return f;
}

std::string candidate_json(const CropCandidate& c) {
  std::string o = "{";
  o += "\"id\":" + quote(c.id);
  o += ",\"label\":" + quote(c.label);
  o += ",\"aspect\":" + quote(c.aspect);
  o += ",\"aspect_ratio\":" + fx(c.aspect_ratio, "%.5f");
  o += ",\"safe_margin_score\":" + fx(c.safe_margin_score, "%.5f");
  o += ",\"horizon_straightened\":" + boolean(c.horizon_straightened);
  o += ",\"applied_angle_deg\":" + fx(c.applied_angle_deg, "%.4f");
  o += ",\"x0\":" + fx(c.rect.x0, "%.6f");
  o += ",\"y0\":" + fx(c.rect.y0, "%.6f");
  o += ",\"x1\":" + fx(c.rect.x1, "%.6f");
  o += ",\"y1\":" + fx(c.rect.y1, "%.6f");
  o += ",\"rect_valid\":" + boolean(crop_rect_valid(c.rect));
  o += ",\"rationale\":" + quote(c.rationale);
  o += ",\"crop_op\":" + c.crop_op_json;
  o += "}";
  return o;
}

std::string crop_scenario_json(const std::string& name, const CropCandidateRequest& req) {
  std::vector<CropCandidate> cands = generate_crop_candidates(req);
  std::string o = "{";
  o += "\"name\":" + quote(name);
  o += ",\"image_w\":" + std::to_string(req.image_w);
  o += ",\"image_h\":" + std::to_string(req.image_h);
  o += ",\"horizon_angle_deg\":" + fx(req.horizon_angle_deg, "%.4f");
  o += ",\"all_valid\":" + boolean(crop_candidates_all_valid(cands));
  o += ",\"candidates\":[";
  for (size_t i = 0; i < cands.size(); ++i) {
    if (i) o += ",";
    o += candidate_json(cands[i]);
  }
  o += "]}";
  return o;
}

std::string plan_json(const AutoTriggerPlan& p) {
  std::string o = "{";
  o += "\"ansel_raw_denoise\":" + boolean(p.ansel_raw_denoise);
  o += ",\"ansel_raw_denoise_strength\":" + fx(p.ansel_raw_denoise_strength, "%.4f");
  o += ",\"highlight_recovery\":" + boolean(p.highlight_recovery);
  o += ",\"highlight_recovery_ev\":" + fx(p.highlight_recovery_ev, "%.4f");
  o += ",\"subject_lift\":" + boolean(p.subject_lift);
  o += ",\"subject_lift_ev\":" + fx(p.subject_lift_ev, "%.4f");
  o += ",\"horizon_straighten\":" + boolean(p.horizon_straighten);
  o += ",\"horizon_straighten_deg\":" + fx(p.horizon_straighten_deg, "%.4f");
  o += ",\"reasons\":" + str_list(p.reasons);
  o += ",\"edit_spec\":" + p.edit_spec_json;
  o += "}";
  return o;
}

std::string style_plan_json(const AdaptiveStylePlan& p) {
  std::string o = "{";
  o += "\"chosen_style_slug\":" + quote(p.chosen_style_slug);
  o += ",\"chosen_style_name\":" + quote(p.chosen_style_name);
  o += ",\"escaped_none\":" + boolean(p.escaped_none);
  o += ",\"ops\":" + p.ops_array_json;
  o += ",\"edit_spec\":" + p.edit_spec_json;
  o += ",\"normalize_wb\":" + boolean(p.normalize_wb);
  o += ",\"normalize_exposure\":" + boolean(p.normalize_exposure);
  o += ",\"match_flags\":" + str_list(p.match_flags);
  o += ",\"rationale\":" + quote(p.rationale);
  o += "}";
  return o;
}

}  // namespace

int main() {
  std::vector<std::pair<std::string, std::string>> sec;

  // --- 1. Burst clustering (time gap 2.5 s, hash window 10 s, Hamming <= 10). ---
  {
    std::vector<CullTelemetryInput> f;
    f.push_back(mk("A.ARW", 100.0, 0xFFFFFFFFFFFFFFFFULL, true, 55.0f, 0.45f));
    f.push_back(mk("B.ARW", 101.4, 0x0000000000000000ULL, true, 60.0f, 0.45f));  // 1.4 s gap -> same burst
    f.push_back(mk("C.ARW", 108.0, 0xFFFFFFFFFF000000ULL, true, 62.0f, 0.45f));  // 6.6 s, 24 bits differ -> new burst
    f.push_back(mk("D.ARW", 109.0, 0xFFFFFFFF00000000ULL, true, 64.0f, 0.45f));  // 1.0 s -> same as C
    f.push_back(mk("E.ARW", 140.0, 0x00000000FFFFFFFFULL, true, 66.0f, 0.45f));  // 31 s -> new burst
    f.push_back(mk("F.ARW", 0.0, 0xFFFFFFFF00000000ULL, true, 67.0f, 0.45f));    // unknown time, 24 bits from E -> new
    f.push_back(mk("G.ARW", 0.0, 0xFFFFFFFF00000000ULL, true, 68.0f, 0.45f));    // unknown time, identical hash -> same
    CullPolicyOptions opts;
    std::vector<std::string> ids = assign_burst_ids(f, opts);
    std::string o = "{\"ids\":" + str_list(ids);
    o += ",\"hamming_same\":" + std::to_string(dhash_hamming(0xFFFFFFFF00000000ULL, 0xFFFFFFFF00000000ULL));
    o += ",\"hamming_two\":" + std::to_string(dhash_hamming(0xFFFFFFFF00000000ULL, 0xFFFFFFFF00000003ULL));
    o += ",\"hamming_far\":" + std::to_string(dhash_hamming(0xFFFFFFFFFFFFFFFFULL, 0ULL));
    o += "}";
    sec.emplace_back("burst", o);
  }

  // --- 2. Hybrid vs telemetry-only, controlled pair. ---
  {
    std::vector<CullTelemetryInput> f;
    f.push_back(mk("P1.ARW", 10.0, 0, false, 50.0f, 0.45f));
    f.push_back(mk("P2.ARW", 40.0, 0, false, 50.0f, 0.45f));
    std::vector<DecisionalCullScores> d(2);
    d[0].present = true;
    d[0].keeper_score_1_10 = 7.0f;
    d[0].blur_noul = 0.20f;
    d[0].under_noul = 0.20f;
    d[0].choice_confidence = 0.8f;
    d[1].present = true;
    d[1].keeper_score_1_10 = 8.0f;
    d[1].blur_noul = 0.10f;
    d[1].under_noul = 0.10f;
    d[1].choice_confidence = 0.8f;
    CullPolicyOptions opts;
    opts.strictness = CullStrictness::Lenient;
    std::vector<CullDecisionOutput> hy = evaluate_cull_policy(f, d, opts);
    std::vector<DecisionalCullScores> none;
    std::vector<CullDecisionOutput> te = evaluate_cull_policy(f, none, opts);
    std::string o = "{\"hybrid\":" + decisions_json(hy) + ",\"telemetry_only\":" + decisions_json(te) + "}";
    sec.emplace_back("hybrid_pair", o);
  }

  // --- 3. Unresolved band [0.35, 0.65] + near-uniform burst tie-break. ---
  {
    std::vector<CullTelemetryInput> f;
    f.push_back(mk("U1.ARW", 10.0, 0, false, 92.0f, 0.45f));
    f.push_back(mk("U2.ARW", 25.0, 0, false, 91.0f, 0.45f));
    f.push_back(mk("U3.ARW", 40.0, 0, false, 80.0f, 0.45f));
    std::vector<DecisionalCullScores> d(3);
    d[0].present = true;
    d[0].keeper_score_1_10 = 9.0f;
    d[0].blur_noul = 0.50f;   // inside the unresolved band
    d[0].under_noul = 0.05f;
    d[0].choice_confidence = 0.9f;
    d[1].present = true;
    d[1].keeper_score_1_10 = 8.8f;
    d[1].blur_noul = 0.10f;
    d[1].under_noul = 0.05f;
    d[1].choice_confidence = 0.9f;
    d[2].present = true;
    d[2].keeper_score_1_10 = 9.5f;
    d[2].blur_noul = 0.10f;
    d[2].under_noul = 0.10f;
    d[2].choice_confidence = 0.90f;
    CullPolicyOptions opts;
    opts.strictness = CullStrictness::Moderate;
    std::vector<CullDecisionOutput> out = evaluate_cull_policy(f, d, opts);
    std::string o = "{\"decisions\":" + decisions_json(out) + "}";
    sec.emplace_back("unresolved_band", o);
  }
  {
    // near-uniform burst: identical telemetry, no decisional verdicts at all.
    std::vector<CullTelemetryInput> f;
    f.push_back(mk("N1.ARW", 10.0, 0, false, 70.0f, 0.45f));
    f.push_back(mk("N2.ARW", 10.5, 0, false, 70.0f, 0.45f));
    CullPolicyOptions opts;
    opts.strictness = CullStrictness::Moderate;
    std::vector<DecisionalCullScores> none;
    std::vector<CullDecisionOutput> out = evaluate_cull_policy(f, none, opts);
    std::string o = "{\"decisions\":" + decisions_json(out) + "}";
    sec.emplace_back("near_uniform", o);
  }

  // --- 4. Strictness monotonicity over 20 single-frame bursts. ---
  {
    std::vector<CullTelemetryInput> f;
    for (int i = 0; i < 12; ++i) {
      CullTelemetryInput fr = mk("S" + std::to_string(i) + ".ARW", 60.0 * i, 0, false,
                                 static_cast<float>(i * 9), 0.45f);
      f.push_back(fr);
    }
    for (int i = 0; i < 8; ++i) {
      CullTelemetryInput fr = mk("L" + std::to_string(i) + ".ARW", 60.0 * (12 + i), 0, false, 0.0f, 0.90f);
      fr.face_count = 1;
      fr.eyes_open = false;
      fr.eye_closed_confidence = 1.0f;
      fr.clip_hi_pct = 12.0f;
      f.push_back(fr);
    }
    std::vector<DecisionalCullScores> none;
    std::string o = "{";
    const char* names[4] = {"lenient", "moderate", "strict", "extreme"};
    CullStrictness levels[4] = {CullStrictness::Lenient, CullStrictness::Moderate,
                                CullStrictness::Strict, CullStrictness::Extreme};
    for (int li = 0; li < 4; ++li) {
      CullPolicyOptions opts;
      opts.strictness = levels[li];
      std::vector<CullDecisionOutput> out = evaluate_cull_policy(f, none, opts);
      int picks = 0, reviews = 0, rejects = 0;
      for (const auto& dc : out) {
        if (dc.flag == "pick") ++picks;
        else if (dc.flag == "reject") ++rejects;
        else ++reviews;
      }
      if (li) o += ",";
      o += "\"" + std::string(names[li]) + "\":{\"picks\":" + std::to_string(picks) +
           ",\"reviews\":" + std::to_string(reviews) + ",\"rejects\":" + std::to_string(rejects) + "}";
    }
    o += "}";
    sec.emplace_back("strictness", o);
  }

  // --- 5. cull-to-target 10/25/60 % over 5 bursts x 4 frames + strict parser. ---
  {
    std::vector<CullTelemetryInput> f;
    for (int k = 0; k < 5; ++k) {
      for (int j = 0; j < 4; ++j) {
        const double ts = 30.0 * k + 0.5 * j;
        const float focus = static_cast<float>(8 + k * 2 + j * 28);
        f.push_back(mk("T" + std::to_string(k) + "_" + std::to_string(j) + ".ARW", ts, 0, false, focus, 0.45f));
      }
    }
    std::vector<DecisionalCullScores> none;
    std::string o = "{";
    const int pcts[3] = {10, 25, 60};
    for (int pi = 0; pi < 3; ++pi) {
      CullPolicyOptions opts;
      opts.strictness = CullStrictness::Moderate;
      opts.cull_to_target_pct = pcts[pi];
      std::vector<CullDecisionOutput> out = evaluate_cull_policy(f, none, opts);
      int picks = 0, reviews = 0, rejects = 0, blue = 0, green = 0;
      for (const auto& dc : out) {
        if (dc.flag == "pick") ++picks;
        else if (dc.flag == "reject") ++rejects;
        else ++reviews;
        if (dc.color_label == "Blue") ++blue;
        if (dc.color_label == "Green") ++green;
      }
      if (pi) o += ",";
      o += "\"" + std::to_string(pcts[pi]) + "\":{\"picks\":" + std::to_string(picks) +
           ",\"reviews\":" + std::to_string(reviews) + ",\"rejects\":" + std::to_string(rejects) +
           ",\"blue\":" + std::to_string(blue) + ",\"green\":" + std::to_string(green) +
           ",\"decisions\":" + decisions_json(out) + "}";
    }
    o += "}";
    sec.emplace_back("target", o);
  }
  {
    std::string o = "{\"cases\":[";
    struct ParseCase {
      const char* text;
      bool expect_ok;
    };
    const ParseCase cases[] = {
        {"10", true}, {"25", true}, {"25%", true}, {"60", true}, {"5", false},
        {"80", false}, {"0", false}, {"abc", false}, {"25.5", false}, {"", false}, {"100", false},
    };
    for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); ++i) {
      int pct = -1;
      std::string err;
      const bool ok = parse_cull_target_pct(cases[i].text, pct, err);
      if (i) o += ",";
      o += "{\"text\":" + quote(cases[i].text) + ",\"ok\":" + boolean(ok) +
           ",\"pct\":" + std::to_string(pct) + ",\"err\":" + quote(err) + "}";
    }
    o += "],\"validate_5\":";
    {
      std::string err;
      o += boolean(validate_cull_target_pct(5, err)) + ",\"validate_80\":" +
           boolean(validate_cull_target_pct(80, err)) + ",\"validate_30\":" +
           boolean(validate_cull_target_pct(30, err));
    }
    o += ",\"counts\":[";
    const size_t ns[3] = {20, 3, 7};
    const int ps[3] = {10, 25, 60};
    for (int i = 0; i < 3; ++i) {
      if (i) o += ",";
      o += std::to_string(cull_target_count(ns[i], ps[i]));
    }
    o += "]}";
    sec.emplace_back("target_parse", o);
  }
  {
    // unresolved top frame is never a hard pick: 6 frames, top one in the band.
    std::vector<CullTelemetryInput> f;
    for (int i = 0; i < 6; ++i) {
      f.push_back(mk("R" + std::to_string(i) + ".ARW", 20.0 * i, 0, false,
                     static_cast<float>(60 + i * 5), 0.45f));
    }
    std::vector<DecisionalCullScores> d(6);
    d[5].present = true;
    d[5].keeper_score_1_10 = 9.9f;
    d[5].blur_noul = 0.45f;
    d[5].under_noul = 0.05f;
    d[5].choice_confidence = 0.85f;
    CullPolicyOptions opts;
    opts.strictness = CullStrictness::Lenient;
    opts.cull_to_target_pct = 50;
    std::vector<CullDecisionOutput> out = evaluate_cull_policy(f, d, opts);
    std::string o = "{\"decisions\":" + decisions_json(out) + "}";
    sec.emplace_back("target_unresolved", o);
  }

  // --- 6. Crop candidates + horizon straighten. ---
  {
    std::string o = "{\"scenarios\":[";
    int idx = 0;
    auto add_scenario = [&](const std::string& name, const CropCandidateRequest& req) {
      if (idx++) o += ",";
      o += crop_scenario_json(name, req);
    };

    CropCandidateRequest a;
    a.image_w = 6000;
    a.image_h = 4000;
    a.has_subject_box = true;
    a.subject_box[0] = 0.62f;
    a.subject_box[1] = 0.33f;
    a.subject_box[2] = 0.18f;
    a.subject_box[3] = 0.30f;
    a.face_boxes.push_back({0.68f, 0.35f, 0.10f, 0.12f});
    add_scenario("landscape_subject", a);

    CropCandidateRequest b = a;
    b.horizon_angle_deg = 7.5f;
    add_scenario("landscape_tilt_7_5", b);

    CropCandidateRequest c;
    c.image_w = 4000;
    c.image_h = 6000;
    c.has_subject_box = true;
    c.subject_box[0] = 0.36f;
    c.subject_box[1] = 0.22f;
    c.subject_box[2] = 0.28f;
    c.subject_box[3] = 0.34f;
    c.face_boxes.push_back({0.42f, 0.24f, 0.14f, 0.14f});
    c.horizon_angle_deg = -2.25f;
    add_scenario("portrait_tilt", c);

    CropCandidateRequest d;
    d.image_w = 3000;
    d.image_h = 2000;
    d.horizon_angle_deg = 40.0f;
    add_scenario("landscape_tilt_clamped", d);

    CropCandidateRequest e;
    e.image_w = 4000;
    e.image_h = 4000;
    e.horizon_angle_deg = 0.2f;
    add_scenario("square_deadband", e);

    o += "],\"horizon_corrections\":[";
    const float angles[5] = {0.2f, -0.4f, 7.5f, -2.25f, 40.0f};
    for (int i = 0; i < 5; ++i) {
      if (i) o += ",";
      o += fx(horizon_straighten_correction_deg(angles[i]), "%.4f");
    }
    o += "],\"empty_dims_candidates\":";
    {
      CropCandidateRequest z;
      z.image_w = 0;
      z.image_h = 0;
      o += std::to_string(generate_crop_candidates(z).size());
    }
    o += "}";
    sec.emplace_back("crops", o);

    // Jev crop choice JSON built from the tilted landscape scenario.
    std::vector<CropCandidate> cands = generate_crop_candidates(b);
    std::string q1 = build_crop_choice_question_json("DSC2000", "crop.choice.DSC2000", cands, true);
    std::string q2 = build_crop_choice_question_json("DSC2000", "crop.choice.DSC2000", cands, true);
    std::string q3 = build_crop_choice_question_json("DSC2001", "crop.choice.DSC2001", cands, true);
    std::string q4 = build_crop_choice_question_json("DSC2000", "crop.noassets", cands, false);
    std::string co = "{\"candidate_ids\":[";
    for (size_t i = 0; i < cands.size(); ++i) {
      if (i) co += ",";
      co += quote(cands[i].id);
    }
    co += "],\"stable\":" + boolean(q1 == q2);
    co += ",\"question\":" + q1;
    co += ",\"question_other\":" + q3;
    co += ",\"question_no_assets\":" + q4;
    co += "}";
    sec.emplace_back("crop_choice", co);
  }

  // --- 7. Curated styles, style choice JSON and adaptive plans. ---
  {
    const std::vector<CuratedStyle>& styles = curated_styles();
    std::string o = "{\"styles\":[";
    for (size_t i = 0; i < styles.size(); ++i) {
      if (i) o += ",";
      const CuratedStyle& s = styles[i];
      o += "{\"slug\":" + quote(s.slug);
      o += ",\"name\":" + quote(s.name);
      o += ",\"description\":" + quote(s.description);
      o += ",\"scene_tags\":" + str_list(s.scene_tags);
      o += ",\"match_skin_weight\":" + fx(s.match_skin_weight, "%.3f");
      o += ",\"ops\":" + s.ops_array_json;
      o += "}";
    }
    o += "]}";
    sec.emplace_back("styles", o);

    std::string sc = build_style_choice_question_json("DSC2000", "style.choice.DSC2000", {"night"});
    std::string sc_nohint = build_style_choice_question_json("DSC2000", "style.choice.DSC2000", {});
    std::string so = "{\"question\":" + sc + ",\"question_no_hint\":" + sc_nohint + "}";
    sec.emplace_back("style_choice", so);

    std::vector<std::string> refs;
    refs.push_back("DSC1990.ARW");
    const AdaptiveStylePlan p1 = plan_adaptive_style("warm-editorial", "DSC2000.ARW", refs, {"portrait"});
    const AdaptiveStylePlan p2 = plan_adaptive_style("none", "DSC2000.ARW", refs, {});
    const AdaptiveStylePlan p3 = plan_adaptive_style("not-a-style", "DSC2000.ARW", refs, {});
    std::string po = "{\"warm\":" + style_plan_json(p1) + ",\"none\":" + style_plan_json(p2) +
                     ",\"unknown\":" + style_plan_json(p3) + "}";
    sec.emplace_back("style_plans", po);
  }

  // --- 8. Auto-triggers. ---
  {
    std::string o = "{";
    int idx = 0;
    auto add_trig = [&](const std::string& name, const AutoTriggerInput& in) {
      if (idx++) o += ",";
      o += quote(name) + ":" + plan_json(evaluate_auto_triggers(in));
    };
    AutoTriggerInput hi_iso;
    hi_iso.iso = 12800;
    hi_iso.mean_luma = 0.45f;
    hi_iso.has_decisional = true;
    hi_iso.denoise_noul = 0.15f;
    add_trig("iso12800_flat_noul", hi_iso);

    AutoTriggerInput clean;
    clean.iso = 100;
    clean.mean_luma = 0.45f;
    clean.has_decisional = true;
    clean.denoise_noul = 0.15f;
    add_trig("iso100_clean", clean);

    AutoTriggerInput banded;
    banded.iso = 100;
    banded.mean_luma = 0.45f;
    banded.has_decisional = true;
    banded.denoise_noul = 0.50f;
    add_trig("iso100_band", banded);

    AutoTriggerInput reinforced;
    reinforced.iso = 1600;
    reinforced.mean_luma = 0.45f;
    reinforced.has_decisional = true;
    reinforced.denoise_noul = 0.70f;
    add_trig("iso1600_reinforced", reinforced);

    AutoTriggerInput clipped;
    clipped.iso = 200;
    clipped.mean_luma = 0.45f;
    clipped.clip_hi_pct = 12.0f;
    add_trig("clipped", clipped);

    AutoTriggerInput under;
    under.iso = 400;
    under.mean_luma = 0.15f;
    under.has_subject_box = true;
    under.subject_box[0] = 0.30f;
    under.subject_box[1] = 0.25f;
    under.subject_box[2] = 0.25f;
    under.subject_box[3] = 0.40f;
    add_trig("under_subject", under);

    AutoTriggerInput tilted;
    tilted.iso = 100;
    tilted.mean_luma = 0.45f;
    tilted.horizon_angle_deg = 22.0f;
    add_trig("tilted_clamped", tilted);

    AutoTriggerInput flat;
    flat.iso = 100;
    flat.mean_luma = 0.45f;
    flat.horizon_angle_deg = 0.2f;
    add_trig("flat_deadband", flat);

    o += "}";
    sec.emplace_back("auto_triggers", o);
  }

  // --- 9. Policy report JSON. ---
  {
    std::vector<CullTelemetryInput> f;
    f.push_back(mk("RPT1.ARW", 10.0, 0, false, 92.0f, 0.45f));
    f.push_back(mk("RPT2.ARW", 10.4, 0, false, 91.0f, 0.45f));
    f.push_back(mk("RPT3.ARW", 50.0, 0, false, 40.0f, 0.45f));
    std::vector<DecisionalCullScores> d(3);
    d[0].present = true;
    d[0].keeper_score_1_10 = 9.0f;
    d[0].blur_noul = 0.50f;
    d[0].under_noul = 0.05f;
    d[0].choice_confidence = 0.9f;
    d[1].present = true;
    d[1].keeper_score_1_10 = 8.6f;
    d[1].blur_noul = 0.10f;
    d[1].under_noul = 0.05f;
    d[1].choice_confidence = 0.9f;
    CullPolicyOptions opts;
    opts.strictness = CullStrictness::Moderate;
    std::vector<CullDecisionOutput> out = evaluate_cull_policy(f, d, opts);
    sec.emplace_back("policy_report", format_cull_policy_json(out, opts));
  }

  std::string doc = "{";
  for (size_t i = 0; i < sec.size(); ++i) {
    if (i) doc += ",";
    doc += quote(sec[i].first) + ":" + sec[i].second;
  }
  doc += "}";
  std::printf("%s\n", doc.c_str());
  return 0;
}
"""


def build_driver() -> Path | None:
    clang = shutil.which("clang++")
    if not clang:
        check("clangxx_available", False, "clang++ not on PATH")
        return None
    BUILD_DIR.mkdir(parents=True, exist_ok=True)
    driver = BUILD_DIR / "driver.cpp"
    driver.write_text(DRIVER_SRC)
    binary = BUILD_DIR / "driver"
    cmd = [
        clang, "-std=c++17", "-O1", "-fno-fast-math", "-Wall", "-Wextra", "-Werror",
        "-I", str(ROOT / "src"),
        str(ROOT / "src" / "core" / "cull_policy.cpp"),
        str(ROOT / "src" / "core" / "decisional_crop_styles.cpp"),
        str(driver), "-o", str(binary),
    ]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    check("driver_compiles_clean_cpp17_werror", r.returncode == 0 and "warning:" not in r.stderr,
          (r.stderr or r.stdout)[-600:] or "no warnings")
    return binary if r.returncode == 0 else None


def run_driver(binary: Path) -> dict | None:
    r = subprocess.run([str(binary)], capture_output=True, text=True, timeout=120)
    if r.returncode != 0:
        check("driver_runs", False, f"rc={r.returncode} {r.stderr[-300:]}")
        return None
    try:
        doc = json.loads(r.stdout)
    except json.JSONDecodeError as exc:
        check("driver_emits_valid_json", False, f"{exc}: {r.stdout[:400]}")
        return None
    check("driver_emits_valid_json", True)
    return doc


# ---------------------------------------------------------------------------
# Live catalog oracle (binary schema ops, else module_catalog source parse).
# ---------------------------------------------------------------------------

def catalog_from_binary() -> dict | None:
    candidates = [ROOT / "build" / "blazingtable", Path.home() / ".local" / "bin" / "blazingtable"]
    for cli in candidates:
        if not cli.is_file() or not os.access(cli, os.X_OK):
            continue
        r = subprocess.run([str(cli), "schema", "ops"], capture_output=True, text=True, timeout=120)
        if r.returncode != 0:
            continue
        try:
            doc = json.loads(r.stdout)
        except json.JSONDecodeError:
            continue
        if isinstance(doc, dict) and doc:
            return {
                op: {
                    "params": {
                        key: {
                            "type": meta.get("type"),
                            "count": meta.get("count", 1),
                            "alias_of": meta.get("alias_of"),
                        }
                        for key, meta in (body.get("params") or {}).items()
                    }
                }
                for op, body in doc.items()
                if isinstance(body, dict)
            }
    return None


def catalog_from_source() -> dict:
    src = (ROOT / "src" / "core" / "module_catalog_ops.cpp").read_text()
    op_starts = [(m.start(), m.group(1)) for m in
                 re.finditer(r'\{"([a-z0-9_]+)",\s*(?:BT_EN|BT_MASK|nullptr)', src)]
    catalog: dict[str, dict] = {}

    def harvest(block: str) -> dict[str, dict]:
        params: dict[str, dict] = {}
        for m in re.finditer(r'BT_(?:X_)?[FIB]\(\w+,\s*(\w+),', block):
            params.setdefault(m.group(1), {"type": "number", "count": 1, "alias_of": None})
        for m in re.finditer(r'ParamSpec\{"([a-z0-9_]+)",\s*ParamKind::(\w+)(?:,\s*(\d+))?', block):
            key, kind, count = m.group(1), m.group(2), int(m.group(3) or 1)
            params.setdefault(key, {"type": kind.lower(), "count": count, "alias_of": None})
        return params

    for i, (pos, name) in enumerate(op_starts):
        end = op_starts[i + 1][0] if i + 1 < len(op_starts) else len(src)
        catalog[name] = {"params": harvest(src[pos:end])}
    # colorequal builds its parameter table after the main specs array.
    if "colorequal" in catalog:
        params = harvest(src[src.find('"colorequal"'):])
        catalog["colorequal"] = {"params": params}

    def find_engine_op(name: str) -> dict | None:
        return catalog.get("cacorrectrgb" if name == "cacorrect" else name)

    # resolve aliases declared via alias_of in ParamSpec entries is not needed:
    # BT_F keys are the canonical keys, which is what the curated styles use.
    return catalog


def load_catalog() -> tuple[dict, str]:
    cat = catalog_from_binary()
    if cat:
        return cat, "binary schema ops"
    return catalog_from_source(), "module_catalog source parse"


def validate_ops(ops: list, catalog: dict, label: str) -> list[str]:
    errors: list[str] = []
    if not isinstance(ops, list) or not ops:
        return [f"{label}: ops is not a non-empty list"]
    for i, op_obj in enumerate(ops):
        if not isinstance(op_obj, dict):
            errors.append(f"{label}[{i}]: op entry is not an object")
            continue
        op = op_obj.get("op")
        if not isinstance(op, str):
            errors.append(f"{label}[{i}]: missing op name")
            continue
        meta = catalog.get(op)
        if meta is None:
            errors.append(f"{label}[{i}]: unknown op '{op}'")
            continue
        params = meta.get("params") or {}
        entry_params = op_obj.get("params") or {}
        if not isinstance(entry_params, dict):
            errors.append(f"{label}[{i}]: params is not an object")
            continue
        for key, value in entry_params.items():
            if key not in params:
                errors.append(f"{label}[{i}]: unknown param '{key}' for op '{op}'")
                continue
            count = params[key].get("count") or 1
            if count > 1:
                if not isinstance(value, list) or len(value) != count:
                    errors.append(
                        f"{label}[{i}]: '{op}.{key}' needs array of {count}, got {value!r}")
            elif isinstance(value, (list, dict)):
                errors.append(f"{label}[{i}]: '{op}.{key}' must be scalar")
        # unknown top-level keys other than op/enabled/params/mask/instance are rejected
        allowed = {"op", "enabled", "params", "mask", "instance", "multi_name", "multi_priority"}
        for key in op_obj:
            if key not in allowed:
                errors.append(f"{label}[{i}]: unknown op object key '{key}'")
    return errors


def test_burst(doc: dict) -> None:
    b = doc["burst"]
    ids = b["ids"]
    check("burst_time_gap_merges", ids[0] == ids[1], str(ids))
    check("burst_hash_window_merge", ids[2] == ids[3], str(ids))
    check("burst_far_gap_splits", len({ids[0], ids[2], ids[4], ids[5]}) == 4, str(ids))
    check("burst_unknown_time_hash_same", ids[5] == ids[6], str(ids))
    check("burst_ids_deterministic_format",
          all(re.fullmatch(r"burst-00[1-4]", i) for i in ids), str(ids))
    check("dhash_identical_zero", b["hamming_same"] == 0)
    check("dhash_two_bits", b["hamming_two"] == 2)
    check("dhash_all_bits", b["hamming_far"] == 64)


def test_hybrid_and_policies(doc: dict) -> None:
    hp = doc["hybrid_pair"]
    hy = hp["hybrid"]
    te = hp["telemetry_only"]
    check("hybrid_mode_labeled", all(d["decision_mode"] == "hybrid_decisional" for d in hy))
    check("telemetry_only_mode_labeled", all(d["decision_mode"] == "telemetry_only" for d in te))
    scores = {d["path"]: d["composite_score"] for d in hy}
    check("controlled_pair_winner", scores["P2.ARW"] > scores["P1.ARW"],
          f"P2={scores['P2.ARW']} P1={scores['P1.ARW']}")
    winners = [d for d in hy if d["is_burst_winner"]]
    check("controlled_pair_pick_flag",
          len(winners) == 2 and all(d["flag"] == "pick" for d in winners), str(winners))
    check("hybrid_winner_is_p2",
          max(hy, key=lambda d: d["composite_score"])["path"] == "P2.ARW")
    check("telemetry_equal_scores_without_model",
          abs(te[0]["composite_score"] - te[1]["composite_score"]) < 1e-3)

    ub = doc["unresolved_band"]["decisions"]
    u1 = next(d for d in ub if d["path"] == "U1.ARW")
    u2 = next(d for d in ub if d["path"] == "U2.ARW")
    check("noul_band_routes_to_review", u1["flag"] == "review" and u1["unresolved_review"] is True,
          f"{u1['flag']} {u1['unresolved_review']}")
    check("noul_band_reason_logged",
          any("blur_noul_in_unresolved_band" in n for n in u1["review_notes"]), str(u1["review_notes"]))
    check("noul_band_tiebreak_logged",
          any("telemetry_tiebreak" in n for n in u1["review_notes"]), str(u1["review_notes"]))
    check("noul_band_color_yellow", u1["color_label"] == "Yellow")
    check("unresolved_never_picked", all(d["flag"] != "pick" for d in ub if d["unresolved_review"]))
    check("clean_second_frame_review_or_pick", u2["unresolved_review"] is False, str(u2))

    nu = doc["near_uniform"]["decisions"]
    check("near_uniform_both_unresolved", all(d["unresolved_review"] for d in nu), str(nu))
    check("near_uniform_winner_review",
          any(d["is_burst_winner"] and d["flag"] == "review" for d in nu), str(nu))
    check("near_uniform_gap_logged",
          all(any("near_uniform_burst_gap" in n for n in d["review_notes"]) for d in nu), str(nu))
    check("near_uniform_telemetry_tiebreak",
          all(any("telemetry_tiebreak" in n for n in d["review_notes"]) for d in nu))
    check("near_uniform_single_winner",
          sum(1 for d in nu if d["is_burst_winner"]) == 1)


def test_strictness(doc: dict) -> None:
    s = doc["strictness"]
    picks = [s[k]["picks"] for k in ("lenient", "moderate", "strict", "extreme")]
    rejects = [s[k]["rejects"] for k in ("lenient", "moderate", "strict", "extreme")]
    check("strictness_picks_monotone_nonincreasing",
          all(picks[i] >= picks[i + 1] for i in range(3)), str(picks))
    check("strictness_rejects_monotone_nondecreasing",
          all(rejects[i] <= rejects[i + 1] for i in range(3)), str(rejects))
    check("strictness_picks_strictly_stricter", picks[0] > picks[3], str(picks))
    check("strictness_has_rejects", rejects[-1] > 0, str(rejects))
    check("strictness_lenient_picks_most", picks[0] >= 10, str(picks))


def test_target(doc: dict) -> None:
    t = doc["target"]
    n = 20
    for pct, key in ((10, "10"), (25, "25"), (60, "60")):
        expected = (n * pct + 99) // 100
        entry = t[key]
        check(f"target_{pct}pct_count", entry["picks"] == expected,
              f"picks={entry['picks']} expected={expected}")
        check(f"target_{pct}pct_all_blue", entry["blue"] == entry["picks"] and entry["green"] == 0)
        check(f"target_{pct}pct_total", entry["picks"] + entry["reviews"] + entry["rejects"] == n)
        picks = [d for d in entry["decisions"] if d["flag"] == "pick"]
        # at least one pick per strong burst before any 2nd pick when target <= 5
        if pct in (10, 25):
            burst_picks = {}
            for d in picks:
                burst_picks[d["burst_id"]] = burst_picks.get(d["burst_id"], 0) + 1
            check(f"target_{pct}pct_burst_diversity", all(v == 1 for v in burst_picks.values()),
                  str(burst_picks))
        check(f"target_{pct}pct_ratings",
              all(d["star_rating"] in (4, 5) for d in picks), str([d["star_rating"] for d in picks]))

    tp = doc["target_parse"]["cases"]
    by_text = {c["text"]: c for c in tp}
    for text, ok in (("10", True), ("25", True), ("25%", True), ("60", True),
                     ("5", False), ("80", False), ("0", False), ("abc", False),
                     ("25.5", False), ("", False), ("100", False)):
        check(f"target_parse_{text or 'empty'}",
              by_text[text]["ok"] is ok,
              f"ok={by_text[text]['ok']} err={by_text[text]['err']}")
    check("target_parse_error_text_strict",
          "must be an integer percent in [10, 60]" in by_text["5"]["err"] or
          "must be an integer percent in [10, 60]" in by_text["80"]["err"],
          by_text["80"]["err"])
    check("validate_5_rejected", doc["target_parse"]["validate_5"] is False)
    check("validate_80_rejected", doc["target_parse"]["validate_80"] is False)
    check("validate_30_accepted", doc["target_parse"]["validate_30"] is True)
    check("target_counts_ceil", doc["target_parse"]["counts"] == [2, 1, 5],
          str(doc["target_parse"]["counts"]))

    tu = doc["target_unresolved"]["decisions"]
    unresolved = [d for d in tu if d["unresolved_review"]]
    check("target_unresolved_kept_for_review",
          len(unresolved) == 1 and unresolved[0]["path"] == "R5.ARW" and
          unresolved[0]["flag"] == "review", str(unresolved))
    picks = [d for d in tu if d["flag"] == "pick"]
    check("target_unresolved_still_reaches_target", len(picks) == 3, str(len(picks)))
    check("target_unresolved_mixed_mode_honest",
          all(d["decision_mode"] in ("hybrid_decisional", "telemetry_only") for d in tu))


def rotated_corner_inside(u: float, v: float, tilt_deg: float, w_img: float, h_img: float) -> bool:
    """True when the normalised corner (u,v) maps inside the source frame after a
    tilt_deg rotation (zero black corners)."""
    import math
    th = math.radians(tilt_deg)
    c, s = math.cos(th), math.sin(th)
    du, dv = u - 0.5, v - 0.5
    su = du * c + dv * (h_img / w_img) * s
    sv = -du * (w_img / h_img) * s + dv * c
    return abs(su) <= 0.5 + 1e-4 and abs(sv) <= 0.5 + 1e-4


def test_crops(doc: dict) -> None:
    c = doc["crops"]
    check("horizon_deadband_zero", abs(c["horizon_corrections"][0]) < 1e-6,
          str(c["horizon_corrections"]))
    check("horizon_deadband_edge_zero", abs(c["horizon_corrections"][1]) < 1e-6)
    check("horizon_positive_tilt_counters", c["horizon_corrections"][2] == -7.5)
    check("horizon_negative_tilt_counters", c["horizon_corrections"][3] == 2.25)
    check("horizon_clamped_to_15", c["horizon_corrections"][4] == -15.0,
          str(c["horizon_corrections"][4]))
    check("empty_dims_no_candidates", c["empty_dims_candidates"] == 0)

    for sc in c["scenarios"]:
        name = sc["name"]
        cands = sc["candidates"]
        check(f"crop_{name}_count_3_to_5", 3 <= len(cands) <= 5, str(len(cands)))
        ids = [x["id"] for x in cands]
        check(f"crop_{name}_distinct_ids", len(set(ids)) == len(ids), str(ids))
        check(f"crop_{name}_all_valid", sc["all_valid"] is True and all(x["rect_valid"] for x in cands))
        ok_bounds = True
        for x in cands:
            if not (0.0 <= x["x0"] < x["x1"] <= 1.0 and 0.0 <= x["y0"] < x["y1"] <= 1.0):
                ok_bounds = False
            if abs(x["applied_angle_deg"]) > 15.0 + 1e-4:
                ok_bounds = False
            if not (0.0 <= x["safe_margin_score"] <= 1.0):
                ok_bounds = False
            w, h = sc["image_w"], sc["image_h"]
            pixel_aspect = ((x["x1"] - x["x0"]) * w) / ((x["y1"] - x["y0"]) * h)
            if abs(pixel_aspect - x["aspect_ratio"]) > 0.02:
                ok_bounds = False
        check(f"crop_{name}_bounds_and_aspect", ok_bounds)
        tilt = abs(cands[0]["applied_angle_deg"])
        if tilt > 0:
            corners_ok = True
            for x in cands:
                for (u, v) in ((x["x0"], x["y0"]), (x["x0"], x["y1"]),
                               (x["x1"], x["y0"]), (x["x1"], x["y1"])):
                    if not rotated_corner_inside(u, v, tilt, sc["image_w"], sc["image_h"]):
                        corners_ok = False
            check(f"crop_{name}_no_black_corners", corners_ok, f"tilt={tilt}")
            check(f"crop_{name}_leveled_flag", all(x["horizon_straightened"] for x in cands))
        else:
            check(f"crop_{name}_not_leveled", all(not x["horizon_straightened"] for x in cands))
            check(f"crop_{name}_identity_angle", all(abs(x["applied_angle_deg"]) < 1e-6 for x in cands))
        # faces inside the tight crop when faces are present
        if name in ("landscape_subject", "landscape_tilt_7_5"):
            fx0, fy0, fw, fh = 0.68, 0.35, 0.10, 0.12
            tight = next(x for x in cands if x["id"] == "tight_portrait_or_hero")
            check(f"crop_{name}_face_inside_tight",
                  tight["x0"] <= fx0 + 1e-4 and tight["y0"] <= fy0 + 1e-4 and
                  tight["x1"] >= fx0 + fw - 1e-4 and tight["y1"] >= fy0 + fh - 1e-4,
                  f"rect=({tight['x0']},{tight['y0']},{tight['x1']},{tight['y1']})")
        if name == "portrait_tilt":
            check("crop_portrait_has_classic_4x5",
                  "classic_4x5" in ids and "wide_editorial_16x9" not in ids, str(ids))
            check("crop_portrait_has_square_with_subject", "square_social_1x1" in ids, str(ids))
        if name == "landscape_subject":
            check("crop_landscape_has_wide_16x9", "wide_editorial_16x9" in ids, str(ids))
            check("crop_landscape_has_square_with_subject", "square_social_1x1" in ids, str(ids))
        if name == "square_deadband":
            check("crop_square_4_candidates_without_subject", len(cands) == 4, str(ids))
        for x in cands:
            op = x["crop_op"]
            check_ok = (op.get("op") == "crop" and op.get("enabled") is True and
                        isinstance(op.get("params"), dict))
            if check_ok:
                p = op["params"]
                check_ok = (set(p.keys()) == {"cx", "cy", "cw", "ch"} and
                            abs(p["cx"] - x["x0"]) < 1e-3 and abs(p["cy"] - x["y0"]) < 1e-3 and
                            abs(p["cw"] - x["x1"]) < 1e-3 and abs(p["ch"] - x["y1"]) < 1e-3 and
                            p["cx"] < p["cw"] and p["cy"] < p["ch"])
            if not check_ok:
                check(f"crop_{name}_op_snippet_{x['id']}", False, str(op))

    # ---- Jev crop choice question ----
    cc = doc["crop_choice"]
    q = cc["question"]
    check("crop_choice_stable", cc["stable"] is True)
    check("crop_choice_schema", q["schema"] == "bt.jev.choice.v1" and q["type"] == "choice")
    opts = q["options"]
    real = [o for o in opts if o.get("id") != "none"]
    check("crop_choice_option_count", len(real) == len(cc["candidate_ids"]),
          f"{len(real)} vs {len(cc['candidate_ids'])}")
    check("crop_choice_none_pinned_last",
          opts[-1]["id"] == "none" and opts[-1].get("is_escape") is True and
          q.get("escape_option") == "none", str(opts[-1]))
    check("crop_choice_none_has_no_crop", opts[-1].get("crop_op") is None)
    check("crop_choice_all_real_have_image_asset",
          all(any(cr.get("type") == "image" and isinstance(cr.get("asset"), str) and
                  cr["asset"].startswith("asset://frame/DSC2000/crop/")
                  for cr in o.get("criteria", [])) for o in real),
          str([o.get("id") for o in real]))
    check("crop_choice_all_real_have_crop_op",
          all((o.get("crop_op") or {}).get("op") == "crop" for o in real))
    check("crop_choice_ids_preserved",
          sorted(o["id"] for o in real) == sorted(cc["candidate_ids"]))
    check("crop_choice_asset_slots_flag", q.get("asset_slots") is True)
    q_other = cc["question_other"]
    check("crop_choice_other_frame_asset",
          all(any(cr.get("asset", "").startswith("asset://frame/DSC2001/crop/")
                  for cr in o.get("criteria", [])) for o in q_other["options"] if o["id"] != "none"))
    q_no = cc["question_no_assets"]
    check("crop_choice_no_asset_slots_mode",
          q_no.get("asset_slots") is False and
          all(not any(cr.get("type") == "image" for cr in o.get("criteria", []))
              for o in q_no["options"]) and q_no["options"][-1]["id"] == "none")


def test_styles(doc: dict, catalog: dict, catalog_src: str) -> None:
    styles = doc["styles"]["styles"]
    slugs = [s["slug"] for s in styles]
    expected = ["clean-natural", "warm-editorial", "crisp-bw", "moody-cinema",
                "bright-airy", "golden-hour", "vivid-landscape", "film-matte"]
    check("styles_eight_exact", slugs == expected, str(slugs))
    allowed_tags = {"portrait", "landscape", "golden", "night", "bw", "editorial"}
    all_errors: list[str] = []
    for s in styles:
        if not s["name"] or not s["description"]:
            all_errors.append(f"{s['slug']}: missing name/description")
        tags = set(s["scene_tags"])
        if not tags or not tags <= allowed_tags:
            all_errors.append(f"{s['slug']}: bad tags {sorted(tags - allowed_tags)}")
        errs = validate_ops(s["ops"], catalog, s["slug"])
        all_errors.extend(errs)
        for op_obj in s["ops"]:
            if op_obj.get("op") in ("ai_denoise", "ai_upscale", "ai_mask", "ai_raw_denoise"):
                all_errors.append(f"{s['slug']}: style must not embed AI ops ({op_obj['op']})")
            if op_obj.get("enabled") is not True:
                all_errors.append(f"{s['slug']}: op {op_obj.get('op')} not enabled")
        if not (0.0 <= s["match_skin_weight"] <= 1.0):
            all_errors.append(f"{s['slug']}: skin weight out of range")
    check("styles_ops_valid_in_catalog", not all_errors, f"[{catalog_src}] " + "; ".join(all_errors[:4]))

    # style choice question
    sc = doc["style_choice"]["question"]
    sc_nohint = doc["style_choice"]["question_no_hint"]
    opts = sc["options"]
    check("style_choice_nine_options", len(opts) == 9, str(len(opts)))
    check("style_choice_none_last",
          opts[-1]["id"] == "none" and sc.get("escape_option") == "none" and
          opts[-1].get("is_escape") is True)
    real_ids = [o["id"] for o in opts[:-1]]
    check("style_choice_all_styles_present", sorted(real_ids) == sorted(expected), str(real_ids))
    check("style_choice_hint_reorders",
          opts[0].get("scene_tags") and "night" in opts[0]["scene_tags"],
          f"first={opts[0]['id']} tags={opts[0].get('scene_tags')}")
    check("style_choice_no_hint_curated_order",
          [o["id"] for o in sc_nohint["options"][:-1]] == expected)
    check("style_choice_embedded_assets",
          all(any(cr.get("type") == "image" and cr.get("asset", "").startswith("asset://frame/DSC2000/style/")
                  for cr in o.get("criteria", [])) for o in opts[:-1]))
    check("style_choice_options_carry_ops", all(o.get("ops") for o in opts[:-1]))

    # adaptive plans
    plans = doc["style_plans"]
    warm = plans["warm"]
    check("plan_warm_slug", warm["chosen_style_slug"] == "warm-editorial" and not warm["escaped_none"])
    warm_style = next(s for s in styles if s["slug"] == "warm-editorial")
    check("plan_warm_ops_match_style", warm["ops"] == warm_style["ops"])
    check("plan_warm_edit_spec_matches", warm["edit_spec"] == {"ops": warm_style["ops"]})
    check("plan_warm_match_flags",
          "--skin-weight" in warm["match_flags"] and "0.55" in warm["match_flags"],
          str(warm["match_flags"]))
    check("plan_warm_rationale_notes_tag", "portrait" in warm["rationale"], warm["rationale"])

    none_plan = plans["none"]
    check("plan_none_escape", none_plan["escaped_none"] is True and none_plan["ops"] == [] and
          none_plan["edit_spec"] == {"ops": []})
    check("plan_none_no_wb_normalize", none_plan["normalize_wb"] is False)

    unknown = plans["unknown"]
    check("plan_unknown_fallback",
          unknown["chosen_style_slug"] == "clean-natural" and "fell back" in unknown["rationale"],
          unknown["rationale"])


def test_auto_triggers(doc: dict, catalog: dict) -> None:
    t = doc["auto_triggers"]
    hi = t["iso12800_flat_noul"]
    check("auto_iso12800_fires_even_with_flat_noul",
          hi["ansel_raw_denoise"] is True and hi["ansel_raw_denoise_strength"] >= 0.45,
          f"fire={hi['ansel_raw_denoise']} strength={hi['ansel_raw_denoise_strength']}")
    hi_ops = hi["edit_spec"]["ops"]
    check("auto_iso12800_emits_ai_raw_denoise",
          any(o["op"] == "ai_raw_denoise" for o in hi_ops))
    check("auto_iso12800_ops_valid", not validate_ops(hi_ops, catalog, "auto_iso12800"),
          str(validate_ops(hi_ops, catalog, "auto_iso12800")))
    check("auto_iso12800_reason_has_iso_gate",
          any("iso_telemetry_gate" in r for r in hi["reasons"]), str(hi["reasons"]))

    clean = t["iso100_clean"]
    check("auto_iso100_does_not_fire_denoise",
          clean["ansel_raw_denoise"] is False and clean["ansel_raw_denoise_strength"] == 0.0)
    check("auto_iso100_no_ops", clean["edit_spec"]["ops"] == [], str(clean["edit_spec"]))

    banded = t["iso100_band"]
    check("auto_band_ignored", banded["ansel_raw_denoise"] is False and
          any("unresolved_band_ignored" in r for r in banded["reasons"]), str(banded["reasons"]))

    reinforced = t["iso1600_reinforced"]
    check("auto_high_noul_reinforces", reinforced["ansel_raw_denoise"] is True and
          reinforced["ansel_raw_denoise_strength"] >= 0.30, str(reinforced))

    clipped = t["clipped"]
    check("auto_clip_recovery_fires",
          clipped["highlight_recovery"] is True and -1.5 <= clipped["highlight_recovery_ev"] <= -0.1,
          f"ev={clipped['highlight_recovery_ev']}")
    clip_ops = clipped["edit_spec"]["ops"]
    check("auto_clip_emits_exposure_and_toneequal",
          any(o["op"] == "exposure" for o in clip_ops) and any(o["op"] == "toneequal" for o in clip_ops))
    check("auto_clip_ops_valid", not validate_ops(clip_ops, catalog, "auto_clip"),
          str(validate_ops(clip_ops, catalog, "auto_clip")))

    under = t["under_subject"]
    check("auto_subject_lift_fires",
          under["subject_lift"] is True and 0.10 <= under["subject_lift_ev"] <= 0.80,
          str(under))
    under_ops = under["edit_spec"]["ops"]
    check("auto_subject_lift_masked_ellipse",
          any(o["op"] == "exposure" and isinstance(o.get("mask"), dict) and
              (o["mask"].get("shapes") or [{}])[0].get("kind") == 0 for o in under_ops),
          str(under_ops))
    check("auto_subject_lift_ops_valid", not validate_ops(under_ops, catalog, "auto_subject"),
          str(validate_ops(under_ops, catalog, "auto_subject")))

    tilted = t["tilted_clamped"]
    check("auto_horizon_bounded",
          tilted["horizon_straighten"] is True and abs(tilted["horizon_straighten_deg"]) <= 15.0 + 1e-4,
          str(tilted["horizon_straighten_deg"]))
    check("auto_horizon_emits_ashift",
          any(o["op"] == "ashift" for o in tilted["edit_spec"]["ops"]))
    check("auto_horizon_clamp_reason", any("clamped" in r for r in tilted["reasons"]))

    flat = t["flat_deadband"]
    check("auto_horizon_deadband_off",
          flat["horizon_straighten"] is False and flat["edit_spec"]["ops"] == [])


def test_report(doc: dict) -> None:
    rep = doc["policy_report"]
    check("report_ok_and_policy", rep["ok"] is True and rep["policy"] == "p21-decisional-cull")
    check("report_strictness", rep["strictness"] == "moderate")
    check("report_items_count", rep["count"] == len(rep["items"]) == 3)
    check("report_unresolved_summary", rep["summary"]["unresolved"] >= 1, str(rep["summary"]))
    check("report_item_fields",
          all(set(("path", "burst_id", "is_burst_winner", "composite_score", "decision_mode",
                   "flag", "star_rating", "color_label", "unresolved_review", "reasons",
                   "review_notes")).issubset(i.keys()) for i in rep["items"]))
    check("report_star_range", all(0 <= i["star_rating"] <= 5 for i in rep["items"]))
    check("report_colors_valid",
          all(i["color_label"] in ("", "Green", "Yellow", "Red", "Blue") for i in rep["items"]))
    check("report_flags_valid",
          all(i["flag"] in ("pick", "review", "reject") for i in rep["items"]))


def test_no_absolute_paths() -> None:
    pat = re.compile("/" + "Users/|/" + "Volumes/|/" + "home/[a-z]")
    offenders = []
    for rel in ("src/core/cull_policy.h", "src/core/cull_policy.cpp",
                "src/core/decisional_crop_styles.h", "src/core/decisional_crop_styles.cpp",
                "tests/test_p21_cull_crop_styles.py"):
        text = (ROOT / rel).read_text()
        for i, line in enumerate(text.splitlines(), 1):
            if pat.search(line):
                offenders.append(f"{rel}:{i}")
    check("no_absolute_workstation_paths", not offenders, ", ".join(offenders[:5]))


def main() -> int:
    test_no_absolute_paths()
    binary = build_driver()
    if binary is None:
        print(f"[FAIL] P21 Wave 1 Track C: driver did not build ({PASS} passed, {FAIL + 1} failed)")
        return 1
    doc = run_driver(binary)
    if doc is None:
        return 1
    catalog, catalog_src = load_catalog()
    print(f"[INFO] op catalog oracle: {catalog_src} ({len(catalog)} ops)", flush=True)

    test_burst(doc)
    test_hybrid_and_policies(doc)
    test_strictness(doc)
    test_target(doc)
    test_crops(doc)
    test_styles(doc, catalog, catalog_src)
    test_auto_triggers(doc, catalog)
    test_report(doc)

    print(f"\nP21 Wave 1 Track C: {PASS} passed, {FAIL} failed", flush=True)
    return 0 if FAIL == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
