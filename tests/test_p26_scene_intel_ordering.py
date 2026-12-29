#!/usr/bin/env python3
"""P26-1 gate: Vision primary-selection ordering and cull sort comparator.

Closes the P25 cold-review advisories in src/core/scene_intel.mm:

* #1 — both Vision primary-selection loops refuse a candidate whose
  confidence / origin / size is not finite, so a NaN on element 0 can never
  poison the comparison lanes against later finite candidates;
* #2 — box tie-breaking is the strict total tuple
  (confidence, area, -x, -y, width, height) for faces and
  (area, confidence, -x, -y, width, height) for saliency, so equal-area
  transposed boxes (0.2x0.4 vs 0.4x0.2) resolve to one fixed winner;
* #3 — the cull_images_streaming comparator keeps a strict weak order when a
  cull_score is NaN or +-Inf: finite scores rank first (descending), every
  non-finite pair ties, and path breaks every remaining tie;
* #4 — the 1-space / 3-space indentation drift on those blocks is gone.

Proof is a compiled C++ probe built from the exact ordering block the engine
runs (marked between two /// sentinels in scene_intel.mm), plus source-level
invariants read from scene_intel.mm itself.
"""
from __future__ import annotations

import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SCENE_MM = ROOT / "src" / "core" / "scene_intel.mm"

PASS = 0
FAIL = 0

BEGIN_MARK = "P26 ordering probe begin"
END_MARK = "P26 ordering probe end."


def check(name: str, ok: bool, detail: str = "") -> bool:
    global PASS, FAIL
    if ok:
        PASS += 1
        print(f"[PASS] {name}" + (f": {detail}" if detail else ""), flush=True)
    else:
        FAIL += 1
        print(f"[FAIL] {name}" + (f": {detail}" if detail else ""), flush=True)
    return bool(ok)


def skip(name: str, reason: str) -> None:
    print(f"[SKIP] {name}: {reason}", flush=True)


def extract_block(text: str) -> tuple[str, str]:
    """Return the verbatim ordering block between the two P26 sentinels."""
    lines = text.splitlines()
    begin = next((i for i, ln in enumerate(lines) if BEGIN_MARK in ln), -1)
    end = next((i for i, ln in enumerate(lines) if END_MARK in ln), -1)
    if begin < 0 or end < 0 or end <= begin:
        return "", f"begin={begin} end={end}"
    return "\n".join(lines[begin + 1:end]), ""


PROBE_TEMPLATE = r'''#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <string>
#include <vector>

// <P26_BLOCK>

namespace {

void expect(bool ok, const char* name) {
  std::printf("PROBE %s %s\n", ok ? "OK" : "FAIL", name);
}

struct Candidate {
  const char* id;
  float conf, x, y, w, h;
};

int pick_face(const std::vector<Candidate>& cs) {
  int best = -1;
  float bc = 0.0f, ba = 0.0f, bx = 0.0f, by = 0.0f, bw = 0.0f, bh = 0.0f;
  for (size_t i = 0; i < cs.size(); ++i) {
    const Candidate& c = cs[i];
    if (!p26_ordering::vision_box_rankable(c.conf, c.x, c.y, c.w, c.h)) continue;
    const float area = c.w * c.h;
    if (best < 0 || p26_ordering::vision_box_better(c.conf, area, c.x, c.y, c.w, c.h,
                                                    bc, ba, bx, by, bw, bh)) {
      best = int(i);
      bc = c.conf;
      ba = area;
      bx = c.x;
      by = c.y;
      bw = c.w;
      bh = c.h;
    }
  }
  return best;
}

int pick_saliency(const std::vector<Candidate>& cs) {
  int best = -1;
  float ba = 0.0f, bc = 0.0f, bx = 0.0f, by = 0.0f, bw = 0.0f, bh = 0.0f;
  for (size_t i = 0; i < cs.size(); ++i) {
    const Candidate& c = cs[i];
    if (!p26_ordering::vision_box_rankable(c.conf, c.x, c.y, c.w, c.h)) continue;
    const float area = c.w * c.h;
    if (best < 0 || p26_ordering::vision_saliency_better(area, c.conf, c.x, c.y, c.w, c.h,
                                                        ba, bc, bx, by, bw, bh)) {
      best = int(i);
      ba = area;
      bc = c.conf;
      bx = c.x;
      by = c.y;
      bw = c.w;
      bh = c.h;
    }
  }
  return best;
}

std::vector<std::vector<size_t>> all_permutations(size_t n) {
  std::vector<size_t> idx(n);
  for (size_t i = 0; i < n; ++i) idx[i] = i;
  std::vector<std::vector<size_t>> out;
  do {
    out.push_back(idx);
  } while (std::next_permutation(idx.begin(), idx.end()));
  return out;
}

struct ScoredItem {
  std::string path;
  float score;
};

bool item_cmp(const ScoredItem& a, const ScoredItem& b) {
  return p26_ordering::cull_item_before(a.score, a.path, b.score, b.path);
}

std::vector<ScoredItem> mixed_score_items() {
  const float nan = std::numeric_limits<float>::quiet_NaN();
  const float inf = std::numeric_limits<float>::infinity();
  return {
      ScoredItem{"p0", 1.0f},  ScoredItem{"p1", nan},  ScoredItem{"p2", 0.5f},
      ScoredItem{"p3", inf},   ScoredItem{"p4", -0.25f}, ScoredItem{"p5", -inf},
      ScoredItem{"p6", 0.5f},  ScoredItem{"p7", 1.0f}, ScoredItem{"p8", 0.0f},
  };
}

std::string path_sequence(const std::vector<ScoredItem>& items) {
  std::string out;
  for (const ScoredItem& it : items) {
    if (!out.empty()) out += ",";
    out += it.path;
  }
  return out;
}

void check_nan_field(const char* field, float Candidate::*member, bool face) {
  const float nan = std::numeric_limits<float>::quiet_NaN();
  std::vector<Candidate> cs = {
      Candidate{"bad", 0.9f, 0.1f, 0.1f, 0.5f, 0.5f},
      Candidate{"good", 0.6f, 0.2f, 0.2f, 0.4f, 0.4f},
  };
  cs[0].*member = nan;
  const int got = face ? pick_face(cs) : pick_saliency(cs);
  char name[96];
  std::snprintf(name, sizeof(name), "nan_%s_%s_skips_to_finite", field,
                face ? "face" : "saliency");
  expect(got == 1, name);

  std::vector<Candidate> flipped = {cs[1], cs[0]};
  const int got2 = face ? pick_face(flipped) : pick_saliency(flipped);
  std::snprintf(name, sizeof(name), "nan_%s_%s_skips_to_finite_reversed", field,
                face ? "face" : "saliency");
  expect(got2 == 0, name);
}

void check_transposed_ties() {
  const std::vector<Candidate> base = {
      Candidate{"narrow", 0.8f, 0.1f, 0.1f, 0.2f, 0.4f},
      Candidate{"wide", 0.8f, 0.1f, 0.1f, 0.4f, 0.2f},
  };
  const auto perms = all_permutations(base.size());
  std::vector<std::string> faces, sals;
  for (const auto& order : perms) {
    std::vector<Candidate> cs;
    for (size_t i : order) cs.push_back(base[i]);
    const int f = pick_face(cs);
    const int s = pick_saliency(cs);
    faces.push_back(f < 0 ? "none" : cs[size_t(f)].id);
    sals.push_back(s < 0 ? "none" : cs[size_t(s)].id);
  }
  const bool face_same = faces[0] == faces[1];
  const bool sal_same = sals[0] == sals[1];
  expect(face_same && faces[0] == "wide", "transposed_equal_area_face_total");
  expect(sal_same && sals[0] == "wide", "transposed_equal_area_saliency_total");

  const std::vector<Candidate> three = {
      Candidate{"tall", 0.7f, 0.3f, 0.1f, 0.2f, 0.4f},
      Candidate{"wide", 0.7f, 0.3f, 0.1f, 0.4f, 0.2f},
      Candidate{"shifted", 0.7f, 0.25f, 0.1f, 0.2f, 0.4f},
  };
  std::string first_face, first_sal;
  bool face_stable = true, sal_stable = true;
  for (const auto& order : all_permutations(three.size())) {
    std::vector<Candidate> cs;
    for (size_t i : order) cs.push_back(three[i]);
    const int f = pick_face(cs);
    const int s = pick_saliency(cs);
    const std::string fid = f < 0 ? "none" : cs[size_t(f)].id;
    const std::string sid = s < 0 ? "none" : cs[size_t(s)].id;
    if (first_face.empty()) first_face = fid;
    if (first_sal.empty()) first_sal = sid;
    face_stable = face_stable && fid == first_face;
    sal_stable = sal_stable && sid == first_sal;
  }
  expect(face_stable && first_face == "shifted", "three_way_face_order_permutation_invariant");
  expect(sal_stable && first_sal == "shifted", "three_way_saliency_order_permutation_invariant");
}

void check_subject_box_guard() {
  const float nan = std::numeric_limits<float>::quiet_NaN();
  const float inf = std::numeric_limits<float>::infinity();
  struct Box4 { float x, y, w, h; };
  auto fallback = [](const Box4& b, float out[4], bool& has) {
    has = false;
    if (p26_ordering::subject_box_usable(b.x, b.y, b.w, b.h)) {
      has = true;
      out[0] = std::clamp(b.x, 0.0f, 1.0f);
      out[1] = std::clamp(1.0f - (b.y + b.h), 0.0f, 1.0f);
      out[2] = std::clamp(b.w, 0.0f, 1.0f);
      out[3] = std::clamp(b.h, 0.0f, 1.0f);
    }
  };
  const Box4 bads[] = {
      Box4{nan, 0.1f, 0.5f, 0.5f}, Box4{inf, 0.1f, 0.5f, 0.5f},
      Box4{0.1f, nan, 0.5f, 0.5f}, Box4{0.1f, -inf, 0.5f, 0.5f},
      Box4{0.1f, 0.1f, nan, 0.5f}, Box4{0.1f, 0.1f, inf, 0.5f},
      Box4{0.1f, 0.1f, 0.5f, nan}, Box4{0.1f, 0.1f, 0.5f, -inf},
      Box4{0.1f, 0.1f, 0.0f, 0.5f}, Box4{0.1f, 0.1f, 0.5f, 0.0f},
      Box4{0.1f, 0.1f, -0.5f, 0.5f}, Box4{0.1f, 0.1f, 0.5f, -0.5f},
  };
  const char* bad_names[] = {
      "subject_box_nan_origin_x_rejected", "subject_box_inf_origin_x_rejected",
      "subject_box_nan_origin_y_rejected", "subject_box_inf_origin_y_rejected",
      "subject_box_nan_width_rejected", "subject_box_inf_width_rejected",
      "subject_box_nan_height_rejected", "subject_box_inf_height_rejected",
      "subject_box_zero_width_rejected", "subject_box_zero_height_rejected",
      "subject_box_negative_width_rejected", "subject_box_negative_height_rejected",
  };
  for (size_t i = 0; i < sizeof(bads) / sizeof(bads[0]); ++i) {
    float out[4] = {-99.0f, -99.0f, -99.0f, -99.0f};
    bool has = true;
    fallback(bads[i], out, has);
    expect(!has && out[0] == -99.0f && out[1] == -99.0f && out[2] == -99.0f && out[3] == -99.0f,
           bad_names[i]);
  }
  float out[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  bool has = false;
  fallback(Box4{0.1f, 0.2f, 0.5f, 0.4f}, out, has);
  expect(has && out[0] == 0.1f && std::isfinite(out[1]) && out[2] == 0.5f && out[3] == 0.4f,
         "subject_box_finite_box_accepted");
}

void check_cull_order() {
  const std::vector<ScoredItem> items = mixed_score_items();
  bool irreflexive = true, asymmetric = true, transitive = true;
  for (size_t i = 0; i < items.size(); ++i) {
    irreflexive = irreflexive && !item_cmp(items[i], items[i]);
    for (size_t j = 0; j < items.size(); ++j) {
      if (item_cmp(items[i], items[j]) && item_cmp(items[j], items[i])) asymmetric = false;
      for (size_t k = 0; k < items.size(); ++k) {
        if (item_cmp(items[i], items[j]) && item_cmp(items[j], items[k]) &&
            !item_cmp(items[i], items[k])) {
          transitive = false;
        }
      }
    }
  }
  expect(irreflexive, "cull_comparator_irreflexive");
  expect(asymmetric, "cull_comparator_asymmetric");
  expect(transitive, "cull_comparator_transitive");

  std::string reference;
  bool stable = true;
  for (const auto& order : all_permutations(items.size())) {
    std::vector<ScoredItem> batch;
    batch.reserve(items.size());
    for (size_t i : order) batch.push_back(items[i]);
    std::sort(batch.begin(), batch.end(), item_cmp);
    const std::string seq = path_sequence(batch);
    if (reference.empty()) reference = seq;
    stable = stable && seq == reference;
  }
  expect(stable, "cull_sort_permutation_invariant");
  const std::string expected = "p0,p7,p2,p6,p8,p4,p1,p3,p5";
  expect(reference == expected, "cull_order_finite_first_then_path");
  expect(p26_ordering::cull_score_before(1.0f, 0.5f) &&
             !p26_ordering::cull_score_before(0.5f, 1.0f) &&
             p26_ordering::cull_score_before(-0.25f,
                                             std::numeric_limits<float>::quiet_NaN()) &&
             !p26_ordering::cull_score_before(std::numeric_limits<float>::signaling_NaN(),
                                              0.0f) &&
             !p26_ordering::cull_score_before(std::numeric_limits<float>::infinity(),
                                              std::numeric_limits<float>::quiet_NaN()),
         "cull_score_lane_finite_before_nonfinite");
}

}  // namespace

int main() {
  check_nan_field("conf", &Candidate::conf, true);
  check_nan_field("conf", &Candidate::conf, false);
  check_nan_field("x", &Candidate::x, true);
  check_nan_field("x", &Candidate::x, false);
  check_nan_field("y", &Candidate::y, true);
  check_nan_field("y", &Candidate::y, false);
  check_nan_field("w", &Candidate::w, true);
  check_nan_field("w", &Candidate::w, false);
  check_nan_field("h", &Candidate::h, true);
  check_nan_field("h", &Candidate::h, false);
  check_transposed_ties();
  check_subject_box_guard();
  check_cull_order();
  return 0;
}
'''


def compile_probe(block: str, workdir: Path):
    clang = shutil.which("clang++")
    if clang is None:
        return None, "clang++ unavailable"
    src = workdir / "p26_ordering_probe.cpp"
    src.write_text(PROBE_TEMPLATE.replace("// <P26_BLOCK>", block), encoding="utf-8")
    binary = workdir / "p26_ordering_probe"
    proc = subprocess.run(
        [clang, "-std=c++20", "-O2", "-fno-fast-math", str(src), "-o", str(binary)],
        capture_output=True, text=True, timeout=300)
    if proc.returncode != 0:
        return None, (proc.stderr or proc.stdout)[-1200:]
    return binary, ""


def run_probe(binary: Path) -> tuple[int, list[tuple[bool, str]], str]:
    proc = subprocess.run([str(binary)], capture_output=True, text=True, timeout=120)
    rows: list[tuple[bool, str]] = []
    for line in proc.stdout.splitlines():
        m = re.match(r"^PROBE (OK|FAIL) (.+)$", line)
        if m:
            rows.append((m.group(1) == "OK", m.group(2)))
    return proc.returncode, rows, (proc.stderr or "")[-300:]


def test_probe(block: str) -> None:
    tmp = Path(tempfile.mkdtemp(prefix="bt-p26-ordering-"))
    try:
        binary, err = compile_probe(block, tmp)
        if not check("p26 probe compiles against the extracted ordering block", binary is not None, err[-400:]):
            return
        rc, rows, err = run_probe(binary)
        check("p26 probe exits cleanly", rc == 0, err)
        check("p26 probe emitted its checks", len(rows) >= 20, f"rows={len(rows)}")
        for ok, name in rows:
            check(f"probe {name}", ok)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def block_of_lines(lines: list[str], start_anchor: str, end_anchor: str):
    start = next((i for i, ln in enumerate(lines) if start_anchor in ln), -1)
    if start < 0:
        return None
    end = next((i for i, ln in enumerate(lines) if i >= start and end_anchor in ln), -1)
    if end < 0:
        return None
    return lines[start:end + 1]


def indent_of(line: str) -> int:
    return len(line) - len(line.lstrip(" "))


def off_grid_lines(block: list[str]) -> list[tuple[int, int]]:
    """Lines starting at paren depth 0 that sit off the 2-space grid.

    Continuation lines nested inside an open call may align to any column, so
    only statement-level lines are held to the even grid the drift broke.
    """
    depth = 0
    offenders: list[tuple[int, int]] = []
    for i, line in enumerate(block):
        stripped = line.strip()
        if depth == 0 and stripped and indent_of(line) % 2 != 0:
            offenders.append((i, indent_of(line)))
        depth += line.count("(") - line.count(")")
        if depth < 0:
            depth = 0
    return offenders


def first_index(lines: list[str], needle: str, start: int = 0) -> int:
    for i in range(start, len(lines)):
        if needle in lines[i]:
            return i
    return -1


def comment_block_indents(lines: list[str], statement_index: int) -> list[int]:
    """Indents of the contiguous // comment block sitting above one statement."""
    out: list[int] = []
    j = statement_index - 1
    while j >= 0 and lines[j].strip().startswith("//"):
        out.append(indent_of(lines[j]))
        j -= 1
    return out


def test_indent_clean() -> None:
    lines = SCENE_MM.read_text(encoding="utf-8").splitlines()
    regions = {
        "vision face loop": ("VNFaceObservation* primary = nullptr;",
                             "if (primary != nullptr) bb = primary.boundingBox;"),
        "vision saliency loop": ("// WHY: salientObjects order is not guaranteed",
                                 "best_box = sbb;"),
        "cull sort comparator": ("std::sort(results.begin(), results.end(), [](const CullResult& a, const CullResult& b) {",
                                 "});"),
    }
    for name, (start_anchor, end_anchor) in regions.items():
        block = block_of_lines(lines, start_anchor, end_anchor)
        if not check(f"p26 {name} block located", block is not None):
            continue
        odd = off_grid_lines([ln for ln in block if ln.strip()])
        check(f"p26 {name} indentation on the 2-space grid", not odd,
              f"offenders={odd[:3]}")

    i_ears = first_index(lines, "std::vector<float> ears;")
    i_face = first_index(lines, "VNFaceObservation* primary = nullptr;")
    i_face_loop = first_index(lines, "for (VNFaceObservation* f in faceReq.results) {", i_face)
    i_face_body = first_index(lines, "const CGRect fb = f.boundingBox;", i_face_loop)
    i_face_last = first_index(lines, "best_h = fh;", i_face_body)
    i_face_tail = first_index(lines, "if (primary != nullptr) bb = primary.boundingBox;", i_face_last)
    i_eye_guard = first_index(lines, "if (std::isfinite(bb_x) && std::isfinite(bb_y)", i_face_tail)
    face = indent_of(lines[i_face]) if i_face >= 0 else -1
    face_close = indent_of(lines[i_face_last + 1]) if i_face_last >= 0 else -3
    check("p26 face block aligned to the enclosing statement level",
          i_ears >= 0 and face > 0
          and face == indent_of(lines[i_ears])
          and face == indent_of(lines[i_face_loop])
          and face == indent_of(lines[i_face_tail])
          and face == indent_of(lines[i_eye_guard])
          and face == face_close
          and face == indent_of(lines[i_face_last + 2]),
          f"ears={indent_of(lines[i_ears])} face={face} loop={indent_of(lines[i_face_loop])} "
          f"close={face_close} tail={indent_of(lines[i_face_tail])} guard={indent_of(lines[i_eye_guard])}")
    check("p26 face loop body is exactly one level deeper",
          face > 0 and indent_of(lines[i_face_body]) == face + 2,
          f"body={indent_of(lines[i_face_body])} base={face}")
    face_comments = comment_block_indents(lines, i_face)
    check("p26 face WHY comment block shares the statement level",
          len(face_comments) >= 8 and all(ind == face for ind in face_comments),
          f"levels={sorted(set(face_comments))} base={face}")

    i_sal_comment = first_index(lines, "// WHY: salientObjects order is not guaranteed")
    i_sal = first_index(lines, "float best_area = 0.0f;", i_sal_comment)
    i_obs = first_index(lines, "VNSaliencyImageObservation* obs = salReq.results.firstObject;")
    i_sal_loop = first_index(lines, "for (VNRectangleObservation* obj in obs.salientObjects", i_sal)
    i_sal_body = first_index(lines, "const CGRect sbb = obj.boundingBox;", i_sal_loop)
    i_sal_last = first_index(lines, "best_box = sbb;", i_sal_body)
    i_have = first_index(lines, "if (have_best) {", i_sal_last)
    sal = indent_of(lines[i_sal]) if i_sal >= 0 else -1
    sal_close = indent_of(lines[i_sal_last + 1]) if i_sal_last >= 0 else -3
    sal_comments = [indent_of(lines[i_sal_comment + k]) for k in range(4)] if i_sal_comment >= 0 else []
    check("p26 saliency block aligned to the enclosing statement level",
          i_sal_comment >= 0 and sal > 0
          and sal == indent_of(lines[i_obs])
          and sal == indent_of(lines[i_sal_loop])
          and sal == indent_of(lines[i_have])
          and sal == sal_close
          and len(sal_comments) == 4 and all(ind == sal for ind in sal_comments),
          f"obs={indent_of(lines[i_obs])} sal={sal} loop={indent_of(lines[i_sal_loop])} "
          f"close={sal_close} have={indent_of(lines[i_have])} comments={sal_comments}")
    check("p26 saliency loop body is exactly one level deeper",
          sal > 0 and indent_of(lines[i_sal_body]) == sal + 2,
          f"body={indent_of(lines[i_sal_body])} base={sal}")

    i_sort = first_index(lines, "std::sort(results.begin(), results.end(), [](const CullResult& a, const CullResult& b) {")
    i_sort_ret = i_sort + 1 if i_sort >= 0 else -1
    i_sort_close = i_sort + 2 if i_sort >= 0 else -1
    i_after = first_index(lines, "out_total_ms = now_ms() - t0;", i_sort if i_sort >= 0 else 0)
    sort_base = indent_of(lines[i_sort]) if i_sort >= 0 else -1
    sort_comments = comment_block_indents(lines, i_sort)
    check("p26 cull sort comparator aligned to the call-site level",
          i_sort >= 0 and sort_base > 0
          and sort_base == indent_of(lines[i_after])
          and indent_of(lines[i_sort_ret]) == sort_base + 2
          and "p26_ordering::cull_item_before(" in lines[i_sort_ret]
          and lines[i_sort_close].strip() == "});"
          and indent_of(lines[i_sort_close]) == sort_base
          and len(sort_comments) >= 2 and all(ind == sort_base for ind in sort_comments),
          f"base={sort_base} after={indent_of(lines[i_after])} ret={indent_of(lines[i_sort_ret])} "
          f"close={indent_of(lines[i_sort_close])} comments={sorted(set(sort_comments))}")

    block, err = extract_block(SCENE_MM.read_text(encoding="utf-8"))
    if check("p26 ordering helper block located", bool(block), err):
        odd = off_grid_lines([ln for ln in block.splitlines() if ln.strip()])
        check("p26 ordering helper block indentation on the 2-space grid", not odd,
              f"offenders={odd[:3]}")
        blines = block.splitlines()
        i_ns = first_index(blines, "namespace p26_ordering {")
        i_fn = first_index(blines, "inline bool vision_box_rankable(", i_ns)
        i_body = first_index(blines, "if (!std::isfinite(conf)", i_fn)
        check("p26 ordering helper block is namespace-scope at column 0",
              i_ns >= 0 and i_fn > i_ns and indent_of(blines[i_ns]) == 0
              and indent_of(blines[i_fn]) == 0 and indent_of(blines[i_body]) == 2,
              f"ns={indent_of(blines[i_ns]) if i_ns >= 0 else -1} fn={indent_of(blines[i_fn]) if i_fn >= 0 else -1} "
              f"body={indent_of(blines[i_body]) if i_body >= 0 else -1}")


def test_source_invariants() -> None:
    text = SCENE_MM.read_text(encoding="utf-8")
    check("p26 ordering sentinels present", BEGIN_MARK in text and END_MARK in text)
    check("p26 face loop uses rankable gate",
          "p26_ordering::vision_box_rankable(conf, fx, fy, fw, fh)" in text
          and "p26_ordering::vision_box_better(conf, area, fx, fy, fw, fh" in text)
    check("p26 saliency loop uses rankable gate",
          "p26_ordering::vision_box_rankable(conf, sx, sy, sw, sh)" in text
          and "p26_ordering::vision_saliency_better(area, conf, sx, sy, sw, sh" in text)
    check("p26 rankable gate rejects non-finite confidence and origin",
          "if (!std::isfinite(conf) || !std::isfinite(x) || !std::isfinite(y)) return false;" in text)
    check("p26 rankable gate rejects non-finite width/height and non-positive size",
          "if (!std::isfinite(w) || !std::isfinite(h) || w <= 0.0f || h <= 0.0f) return false;" in text)
    check("p26 width/height lanes close the box total order",
          "if (w != best_w) return w > best_w;" in text and "if (h != best_h) return h > best_h;" in text)
    check("p26 cull comparator routes through cull_item_before",
          "return p26_ordering::cull_item_before(a.cull_score, a.path, b.cull_score, b.path);" in text)
    check("p26 cull comparator no raw score compare remains",
          "if (a.cull_score != b.cull_score) return a.cull_score > b.cull_score;" not in text)
    check("p26 cull score lane puts finite ahead of non-finite",
          "if (a_finite != b_finite) return a_finite;" in text and "if (!a_finite) return false;" in text)
    check("p27 subject_box helper checks all four members and positive size",
          "inline bool subject_box_usable(float x, float y, float w, float h) {" in text
          and "return std::isfinite(x) && std::isfinite(y) && std::isfinite(w) && std::isfinite(h) && w > 0.0f && h > 0.0f;" in text)
    check("p27 subject_box fallback routes through the 4-member guard",
          "if (p26_ordering::subject_box_usable(bb_x, bb_y, sb_w, sb_h)) {" in text
          and "if (std::isfinite(sb_w) && std::isfinite(sb_h)" not in text)
    check("p26 eye ROI clamps guard a non-finite fallback box",
          "if (std::isfinite(bb_x) && std::isfinite(bb_y) && std::isfinite(bb_w) &&" in text
          and "std::isfinite(bb_h)) {" in text
          and "const float sb_w = float(bb.size.width), sb_h = float(bb.size.height);" in text)
    check("R2 #7 UTF8String guard intact",
          "b64 ? [b64 UTF8String] : nullptr" in text and "SAFETY:" in text)
    check("R2 #9 O(N) decision map intact",
          "decision_by_path.emplace" in text and "decision_by_path.find(results[i].path)" in text)
    local_roots = (chr(47) + "Use" + "rs" + chr(47), chr(47) + "Volu" + "mes" + chr(47))
    banned_models = ("depth anything", "depth-anything", "clip-vit", "openai/clip",
                     "lfm3", "hs-decide-1-flash")
    check("p26 no fast-math / banned-model / local-path tokens",
          "-ffast-math" not in text.lower()
          and not any(tok in text.lower() for tok in banned_models)
          and not any(root in text for root in local_roots))


def main() -> int:
    text = SCENE_MM.read_text(encoding="utf-8")
    block, err = extract_block(text)
    if not check("p26 ordering helper block extractable", bool(block), err):
        print(f"\np26 scene-intel ordering: {PASS} passed, {FAIL} failed", flush=True)
        return 1
    test_source_invariants()
    test_indent_clean()
    test_probe(block)
    print(f"\np26 scene-intel ordering: {PASS} passed, {FAIL} failed", flush=True)
    return 0 if FAIL == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
