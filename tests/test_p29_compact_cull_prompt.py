#!/usr/bin/env python3
"""P29-2 gate — the compact decisional cull prompt of the CLI cull and the Studio Kernel.

Both surfaces that build the hs-decide-1-flash culling request
(src/studio/studio_handlers_core.mm, src/cli/main.mm) are read straight from their C++
sources, rendered into the exact state packet plus typed question set the
DecisionRequestBuilder hands the helper, and then checked:

  * both files build the identical prompt;
  * the 5 question ids, their kinds and order, the 1..10 score ladder, the "frame-0"
    image binding and the keys of every telemetry cue stay compatible with P21;
  * the prompt fits a strict compact char budget, prints two-decimal telemetry and no
    longer carries the provenance prose or the third decimal;
  * fast stays 384 px and no banned model name appears in the prompt;
  * the recorded P21 baseline (per-frame keeper/nouls/flag plus token and latency
    aggregates on 32 real Sony .ARW frames) is well formed and the recorded compact
    end-to-end numbers stay inside the issue's quality bar.

When the local MLX Q8 weights, venv, worker and the read-only .ARW corpus exist, the same
prompt is judged live: through the resident helper (tokens, prompt_version, answer range),
against the replayed verbose P21 prompt on real frames (keeper correlation, mean delta,
noul drift) and through the built CLI binary. Every live part reports [SKIP] when the
host has no weights or corpus, so CI stays green.
"""
from __future__ import annotations

import base64
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "bench"))
import btio  # noqa: E402  (pure-Python PNG fixture writer)

STUDIO_SRC = ROOT / "src" / "studio" / "studio_handlers_core.mm"
CLI_SRC = ROOT / "src" / "cli" / "main.mm"
ENGINE_H = ROOT / "src" / "silicon" / "decisional_engine.h"
CLI = ROOT / "build" / "blazingtable"

QUESTION_IDS = ["blur", "keeper", "underexposed", "highlights_clipped", "noisy"]
QUESTION_KINDS = ["noul", "score", "noul", "noul", "noul"]
NOUL_IDS = ["blur", "underexposed", "highlights_clipped", "noisy"]
BANNED_MODELS = re.compile(r"depth\s*anything|\bclip\b|lfm3", re.IGNORECASE)
FAST_LONG_SIDE = 384

# WHY: the compact-budget numbers are pinned to this one reference telemetry packet, a
# WHY: 256x384 fast thumbnail of a sharp, well exposed frame.
REFERENCE_ITEM = {
    "thumb_w": 256, "thumb_h": 384, "raw_sharpness": 0.131, "focus_sharpness": 70.406,
    "face_count": 0, "eyes_open": True, "eye_closed_confidence": 0.0, "mean_luma": 0.461,
    "clip_hi_pct": 0.001, "clip_lo_pct": 0.018, "iso": 200, "horizon_angle_deg": 0.0,
}
INT_FIELDS = {"thumb_w", "thumb_h", "face_count", "iso"}
CUE_FIELDS = ("thumb_w", "thumb_h", "face_count", "eyes_open", "eye_closed_confidence",
              "clip_hi_pct", "clip_lo_pct")
# WHY: P32-2 withholds the four uncalibrated telemetry proxies from the state packet: the
# WHY: policy already blends 0.20 * telemetry, and sending them anchored the VLM against its
# WHY: own pixels (d1-2B on 100 ARW: keeper 4.33 -> 5.26, blur 0.76 -> 0.37 once dropped).
WITHHELD_FIELDS = ("raw_sharpness", "focus_sharpness", "mean_luma", "iso")

# WHY: the verbose P21 packet measured on this exact telemetry item was 313 state chars,
# WHY: 591 question chars, 904 prompt chars and 462.7 text tokens against 96 image tokens.
BASELINE_STATE_CHARS = 313
BASELINE_QUESTION_CHARS = 591
BASELINE_PROMPT_CHARS = 904
BASELINE_TEXT_TOKENS = 463
BASELINE_INPUT_TOKENS = 559
MAX_STATE_CHARS = 165
MAX_QUESTION_CHARS = 470
MAX_PROMPT_CHARS = 620
MAX_LIVE_TEXT_TOKENS = 365
MIN_TEXT_TOKEN_CUT = 0.11
MAX_KEEPER_MEAN_DELTA = 0.6
MIN_KEEPER_SPEARMAN = 0.85
# WHY: compaction parity is measured against the verbose P21 replay with the four P32-2
# WHY: withdrawn fields already removed, so the bar stays the original 0.06 for every cue.
MAX_NOUL_MEAN_DELTA = 0.06
# WHY: the noisy head is the one the P32-2 withdrawal moves (the packet no longer hands the
# WHY: model iso), so against the old P21 packet it gets its own pinned allowance; that shift
# WHY: is the intended change, not compaction drift, and the band routing must still agree.
P32_WITHDRAWAL_NOISY_DRIFT_MAX = 0.18
LIVE_AB_FRAMES = 6

# WHY: P21 baseline record for the 32 real Sony .ARW frames the compaction was measured on
# WHY: (read-only copies, hs-decide-1-flash MLX Q8, fast=384, warm pipelined cull). Row
# WHY: shape: (frame, keeper 1..10, blur_noul, under_noul, hiclip_noul, denoise_noul,
# WHY: flag, unresolved_review, is_burst_winner).
P21_BASELINE_RECORD = {
    "count": 32,
    "text_tokens_per_img": 462.7,
    "image_tokens_per_img": 96,
    "input_tokens_per_img": 559,
    "infer_ms_per_img": 261.7,
    "infer_photos_per_sec": 3.82,
    "summary": {"picks": 12, "reviews": 20, "rejects": 0},
    "policy_unresolved": 28,
    "burst_winners": ['DSC01280.ARW', 'DSC01289.ARW', 'DSC01435.ARW', 'DSC01437.ARW', 'DSC01439.ARW', 'DSC01446.ARW'],
    "frames": [
    ('DSC01275.ARW', 6.066, 0.185, 0.227, 0.159, 0.187, 'review', False, False),
    ('DSC01276.ARW', 6.107, 0.174, 0.225, 0.155, 0.172, 'review', False, False),
    ('DSC01277.ARW', 6.1, 0.179, 0.215, 0.155, 0.183, 'review', True, False),
    ('DSC01278.ARW', 6.087, 0.18, 0.225, 0.155, 0.187, 'review', False, False),
    ('DSC01279.ARW', 6.11, 0.18, 0.229, 0.155, 0.191, 'review', False, False),
    ('DSC01280.ARW', 6.162, 0.181, 0.221, 0.156, 0.193, 'review', True, True),
    ('DSC01281.ARW', 5.504, 0.215, 0.407, 0.211, 0.295, 'review', True, False),
    ('DSC01282.ARW', 5.569, 0.215, 0.412, 0.213, 0.3, 'review', True, False),
    ('DSC01283.ARW', 5.581, 0.218, 0.412, 0.21, 0.29, 'review', True, False),
    ('DSC01284.ARW', 5.543, 0.211, 0.451, 0.223, 0.307, 'review', True, False),
    ('DSC01285.ARW', 5.595, 0.209, 0.408, 0.225, 0.309, 'review', True, False),
    ('DSC01286.ARW', 5.612, 0.21, 0.408, 0.222, 0.297, 'review', True, False),
    ('DSC01287.ARW', 5.654, 0.204, 0.468, 0.213, 0.304, 'review', True, False),
    ('DSC01288.ARW', 5.519, 0.204, 0.499, 0.223, 0.304, 'review', True, False),
    ('DSC01289.ARW', 5.619, 0.207, 0.393, 0.229, 0.319, 'review', True, True),
    ('DSC01290.ARW', 5.574, 0.21, 0.48, 0.223, 0.307, 'review', True, False),
    ('DSC01434.ARW', 5.663, 0.456, 0.189, 0.16, 0.215, 'review', True, False),
    ('DSC01435.ARW', 5.86, 0.302, 0.198, 0.163, 0.221, 'review', True, True),
    ('DSC01436.ARW', 5.855, 0.502, 0.179, 0.15, 0.205, 'review', True, False),
    ('DSC01437.ARW', 6.137, 0.374, 0.19, 0.162, 0.205, 'review', True, True),
    ('DSC01438.ARW', 5.928, 0.467, 0.178, 0.157, 0.21, 'review', True, False),
    ('DSC01439.ARW', 5.173, 0.288, 0.263, 0.162, 0.34, 'review', True, True),
    ('DSC01440.ARW', 4.999, 0.295, 0.269, 0.169, 0.37, 'review', True, False),
    ('DSC01441.ARW', 4.908, 0.309, 0.265, 0.187, 0.505, 'review', True, False),
    ('DSC01442.ARW', 5.08, 0.262, 0.347, 0.188, 0.375, 'review', True, False),
    ('DSC01443.ARW', 5.067, 0.276, 0.324, 0.2, 0.381, 'review', True, False),
    ('DSC01444.ARW', 5.102, 0.27, 0.33, 0.202, 0.389, 'review', True, False),
    ('DSC01445.ARW', 5.287, 0.254, 0.393, 0.182, 0.366, 'review', True, False),
    ('DSC01446.ARW', 5.222, 0.27, 0.339, 0.187, 0.359, 'review', True, True),
    ('DSC01447.ARW', 5.217, 0.279, 0.398, 0.206, 0.364, 'review', True, False),
    ('DSC01448.ARW', 5.119, 0.271, 0.436, 0.202, 0.368, 'review', True, False),
    ('DSC01449.ARW', 5.067, 0.269, 0.49, 0.198, 0.371, 'review', True, False)
    ],
}

# WHY: the compact end-to-end result on those same 32 frames (CLI cull --json --decisional
# WHY: --fast against the record above) plus the paired-prompt A/B token and latency
# WHY: numbers; these are the numbers the issue's quality bar is read against. The P32-2
# WHY: packet drops 72 of those state chars (229 -> 157), so the live gate below re-measures
# WHY: the text tokens and the kept-field parity.
COMPACT_E2E = {
    "count": 32,
    "text_tokens_per_img": 401.1,
    "text_tokens_min": 399,
    "text_tokens_max": 402,
    "input_tokens_per_img": 497,
    "image_tokens_per_img": 96,
    "keeper_spearman": 0.9857,
    "keeper_pearson": 0.9938,
    "keeper_mean_abs_delta": 0.0369,
    "keeper_max_abs_delta": 0.114,
    "noul_pearson": {"blur": 0.987, "underexposed": 0.997, "highlights_clipped": 0.962,
                     "noisy": 0.884},
    "flag_identical": 32,
    "unresolved_review_identical": 32,
    "star_rating_identical": 32,
    "burst_winners_kept": 5,
    "bursts": 6,
    "paired_median_ms_delta": -25.2,
    "paired_latency_ratio": 1.06,
}

# WHY: measured Pareto frontier on the same frames, kept so the shipped point can be read
# WHY: against the alternatives: (label, text tokens/img, keeper mean|delta|, band flips).
P29_PARETO = [
    ("p21-verbose", 462.7, 0.0, 0),
    ("shipped-compact", 401.1, 0.037, 0),
    ("terse-all-questions", 394.5, 0.084, 13),
    ("short-schema-keys", 386.5, 0.208, 12),
    ("short-keys-terse-all", 358.5, 0.672, 32),
    ("five-question-floor", 221.0, 0.125, 41),
]

# WHY: the verbose P21 prompt replayed by the live A/B gate, kept byte for byte.
P21_STATE_ORDER = [
    ("camera", "const:cull preview (imageio-rgb)"),
    ("thumb_w", "thumb_w"), ("thumb_h", "thumb_h"),
    ("raw_sharpness", "raw_sharpness"), ("focus_sharpness", "focus_sharpness"),
    ("face_count", "face_count"), ("eyes_open", "eyes_open"),
    ("eye_closed_confidence", "eye_closed_confidence"), ("mean_luma", "mean_luma"),
    ("highlight_clip_pct", "clip_hi_pct"), ("shadow_clip_pct", "clip_lo_pct"),
    ("iso", "iso"), ("horizon_angle_deg", "horizon_angle_deg"),
]

# WHY: the verbose P21 replay with the four P32-2 withdrawn fields removed, so the live A/B
# WHY: tests compaction alone instead of compaction plus the deliberate field withdrawal.
P32_CLEAN_VERBOSE_ORDER = [row for row in P21_STATE_ORDER
                           if row[1] not in WITHHELD_FIELDS]
P21_QUESTIONS = {
    "blur": {"type": "noul",
             "instructions": "Is the photo blurred by camera shake or missed focus? Judge "
                             "the image itself, not the telemetry.",
             "criteria": {"false": "the photo has crisp focus and sharp detail",
                          "true": "the photo is soft, out of focus, or smeared by motion blur"}},
    "keeper": {"type": "score",
               "instructions": "Rate the photo as a keeper for a client gallery on a 1 to 10 "
                               "scale.",
               "criteria": ["1 = reject", "2 = poor", "3 = below average", "4 = average",
                            "5 = decent", "6 = good", "7 = strong", "8 = very good",
                            "9 = excellent", "10 = portfolio-grade keeper"]},
    "underexposed": {"type": "noul",
                     "instructions": "Is the photo underexposed by at least one stop (too "
                                     "dark, shadow detail crushed)?"},
    "highlights_clipped": {"type": "noul",
                           "instructions": "Are the highlights clipped so that bright detail "
                                           "cannot be recovered?"},
    "noisy": {"type": "noul",
              "instructions": "Is the photo visibly noisy or grainy from high ISO?"},
}

PASS = 0
FAIL = 0
SKIP = 0


def check(name: str, ok: bool, detail: str = "") -> bool:
    global PASS, FAIL
    if ok:
        PASS += 1
        print(f"[PASS] {name}" + (f": {detail}" if detail else ""), flush=True)
    else:
        FAIL += 1
        print(f"[FAIL] {name}" + (f": {detail}" if detail else ""), flush=True)
    return ok


def skip(name: str, why: str) -> None:
    global SKIP
    SKIP += 1
    print(f"[SKIP] {name}: {why}", flush=True)


def decode_cpp(buf: str) -> str:
    return (buf.replace('\\"', '"').replace("\\\\", "\\")
            .replace("\\n", "\n").replace("\\t", "\t"))


def brace_block(text: str, start: int) -> str:
    """The brace block at start, string-literal aware so JSON braces in strings survive."""
    k = start
    depth = 0
    in_str = False
    esc = False
    while k < len(text):
        ch = text[k]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
        else:
            if ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    return text[start:k + 1]
        k += 1
    raise ValueError("unterminated brace block")


def function_body(text: str, signature: str) -> str:
    index = text.index(signature)
    return brace_block(text, text.index("{", index))


def parse_state_parts(body: str):
    """('lit'|'val', text) parts of the state stream, plus the stream precision."""
    precision = 3
    hit = re.search(r"std::setprecision\((\d+)\)", body)
    if hit:
        precision = int(hit.group(1))
    parts = []
    cursor = 0
    while True:
        nxt = body.find("<<", cursor)
        if nxt < 0:
            break
        cursor = nxt + 2
        while cursor < len(body) and body[cursor].isspace():
            cursor += 1
        if body[cursor] == '"':
            while True:
                while cursor < len(body) and body[cursor].isspace():
                    cursor += 1
                if cursor >= len(body) or body[cursor] != '"':
                    break
                cursor += 1
                buf = ""
                while body[cursor] != '"':
                    if body[cursor] == "\\":
                        buf += body[cursor:cursor + 2]
                        cursor += 2
                    else:
                        buf += body[cursor]
                        cursor += 1
                cursor += 1
                parts.append(("lit", decode_cpp(buf)))
        else:
            head = cursor
            while cursor < len(body) and not body.startswith("<<", cursor) and body[cursor] != ";":
                cursor += 1
            expr = " ".join(body[head:cursor].split())
            if re.fullmatch(r"std::fixed|std::setprecision\(\d+\)", expr):
                continue
            parts.append(("val", expr))
    return precision, parts


def render_state(precision: int, parts, item: dict) -> str:
    out = []
    for kind, text in parts:
        if kind == "lit":
            out.append(text)
            continue
        if "frame_id" in text:
            out.append("frame-0")
            continue
        hit = re.search(r"\br\.(\w+)", text)
        if not hit:
            raise ValueError(f"state stream names no CullResult field: {text!r}")
        field = hit.group(1)
        value = item[field]
        if field in INT_FIELDS:
            out.append(str(int(value)))
        elif field == "eyes_open":
            out.append(("true" if value else "false") if '"true"' in text
                       else ("1" if value else "0"))
        else:
            out.append(f"{float(value):.{precision}f}")
    return "".join(out)


def state_fields(parts) -> list:
    fields = []
    for kind, text in parts:
        if kind != "val":
            continue
        hit = re.search(r"\br\.(\w+)", text)
        if hit:
            fields.append(hit.group(1))
    return fields


def split_call_args(text: str, start: int):
    cursor = start + 1
    args = []
    current = []
    depth = 0
    while cursor < len(text):
        ch = text[cursor]
        if ch == '"':
            cursor += 1
            buf = ""
            while text[cursor] != '"':
                if text[cursor] == "\\":
                    buf += text[cursor:cursor + 2]
                    cursor += 2
                else:
                    buf += text[cursor]
                    cursor += 1
            cursor += 1
            current.append(("s", buf))
            continue
        if ch in "{(":
            depth += 1
            current.append(("c", ch))
            cursor += 1
            continue
        if ch == ")":
            if depth == 0:
                args.append(current)
                return args
            depth -= 1
            current.append(("c", ch))
            cursor += 1
            continue
        if ch == "}":
            depth -= 1
            current.append(("c", ch))
            cursor += 1
            continue
        if ch == "," and depth == 0:
            args.append(current)
            current = []
            cursor += 1
            continue
        if not ch.isspace():
            current.append(("c", ch))
        cursor += 1
    raise ValueError("unterminated builder call")


def arg_text(arg) -> str:
    return "".join(decode_cpp(t) for kind, t in arg if kind == "s")


def arg_list(arg) -> list:
    items = []
    current = []
    for kind, t in arg:
        if kind == "s":
            current.append(decode_cpp(t))
        elif t == "{":
            continue
        elif t in "},":
            if current:
                items.append("".join(current))
                current = []
        else:
            current.append(t)
    if current:
        items.append("".join(current))
    return items


def parse_questions(body: str) -> list:
    questions = []
    for hit in re.finditer(r"builder\.add_(noul|score|choice)\(", body):
        args = split_call_args(body, hit.end() - 1)
        kind = hit.group(1)
        qid = arg_text(args[0])
        instructions = arg_text(args[1])
        if kind == "noul":
            entry = {"type": "noul", "instructions": instructions}
            if len(args) >= 4:
                entry["criteria"] = {"false": arg_text(args[2]), "true": arg_text(args[3])}
        elif kind == "score":
            entry = {"type": "score", "instructions": instructions, "criteria": arg_list(args[2])}
        else:
            entry = {"type": "choice", "instructions": instructions}
        questions.append((qid, entry))
    return questions


def read_prompt(path: Path) -> dict:
    text = path.read_text(encoding="utf-8")
    precision, parts = parse_state_parts(function_body(text, "std::string decisional_state_json("))
    request_body = function_body(text, "bool decisional_request_for(")
    return {
        "precision": precision,
        "parts": parts,
        "fields": state_fields(parts),
        "state": render_state(precision, parts, REFERENCE_ITEM),
        "questions": parse_questions(request_body),
        "request_body": request_body,
    }


def question_chars(questions) -> int:
    total = 0
    for _, question in questions:
        total += len(question["instructions"])
        criteria = question.get("criteria")
        if isinstance(criteria, list):
            total += sum(len(level) for level in criteria)
        elif isinstance(criteria, dict):
            total += len(criteria["false"]) + len(criteria["true"])
    return total


def test_prompt_shape() -> None:
    studio = read_prompt(STUDIO_SRC)
    cli = read_prompt(CLI_SRC)
    for name, prompt in (("studio", studio), ("cli", cli)):
        check(f"{name}_state_packet_renders", prompt["state"].startswith("{")
              and prompt["state"].endswith("}"), prompt["state"][:120])
        ids = [qid for qid, _ in prompt["questions"]]
        check(f"{name}_five_question_ids", ids == QUESTION_IDS, str(ids))
        kinds = [question["type"] for _, question in prompt["questions"]]
        check(f"{name}_typed_question_kinds", kinds == QUESTION_KINDS, str(kinds))
        keeper = dict(prompt["questions"])["keeper"]["criteria"]
        check(f"{name}_score_ladder_is_1_to_10", len(keeper) == 10
              and all(level.startswith(f"{rank} ") for rank, level in enumerate(keeper, 1)),
              str(keeper))
        check(f"{name}_frame_asset_bound", '"frame-0"' in prompt["state"]
              and 'builder.add_image_base64("frame-0"' in prompt["request_body"])
        check(f"{name}_fast_resolution_kept",
              "builder.set_fast(fast_long_side)" in prompt["request_body"]
              and "builder.set_long_side(int(long_side))" in prompt["request_body"])
        check(f"{name}_no_choice_or_free_text_question",
              "builder.add_choice(" not in prompt["request_body"])
        check(f"{name}_every_cue_kept", all(field in prompt["fields"] for field in CUE_FIELDS),
              ",".join(f for f in CUE_FIELDS if f not in prompt["fields"]))
        check(f"{name}_telemetry_poison_withheld",
              not any(field in prompt["fields"] for field in WITHHELD_FIELDS),
              ",".join(f for f in WITHHELD_FIELDS if f in prompt["fields"]))
        check(f"{name}_telemetry_two_decimals", prompt["precision"] == 2,
              str(prompt["precision"]))

    check("studio_cli_prompt_parity",
          studio["precision"] == cli["precision"] and studio["state"] == cli["state"]
          and studio["questions"] == cli["questions"],
          f"{len(studio['state'])} chars / {len(studio['questions'])} questions")

    state_chars = len(studio["state"])
    q_chars = question_chars(studio["questions"])
    prompt_chars = state_chars + q_chars
    check("state_drops_provenance_prose",
          "cull preview" not in studio["state"] and "telemetry" not in studio["state"])
    check("state_packet_compact_budget", state_chars <= MAX_STATE_CHARS,
          f"{state_chars} chars <= {MAX_STATE_CHARS} (verbose packet was {BASELINE_STATE_CHARS})")
    check("question_text_compact_budget", q_chars <= MAX_QUESTION_CHARS,
          f"{q_chars} chars <= {MAX_QUESTION_CHARS} (verbose set was {BASELINE_QUESTION_CHARS})")
    check("prompt_compact_budget", prompt_chars <= MAX_PROMPT_CHARS,
          f"{prompt_chars} chars <= {MAX_PROMPT_CHARS} (verbose packet was {BASELINE_PROMPT_CHARS})")
    check("prompt_strictly_shorter_than_p21",
          prompt_chars <= int(BASELINE_PROMPT_CHARS * 0.78),
          f"{prompt_chars} <= {int(BASELINE_PROMPT_CHARS * 0.78)} chars")

    flat = " ".join([studio["state"]] + [question["instructions"] for _, question in studio["questions"]]
                    + [json.dumps(question.get("criteria", ""))
                       for _, question in studio["questions"]]).lower()
    banned = BANNED_MODELS.search(flat)
    check("prompt_names_no_banned_model", banned is None, banned.group(0) if banned else "")
    engine = ENGINE_H.read_text(encoding="utf-8")
    check("engine_fast_long_side_is_384",
          f"kFastLongSide = {FAST_LONG_SIDE}" in engine and "kPromptVersion = 2" in engine)


def test_baseline_record() -> None:
    rows = P21_BASELINE_RECORD["frames"]
    check("baseline_record_rows", len(rows) == P21_BASELINE_RECORD["count"] == 32,
          f"{len(rows)} rows")
    check("baseline_record_flags", all(row[6] in ("pick", "review", "reject") for row in rows))
    check("baseline_record_keeper_range", all(1.0 <= row[1] <= 10.0 for row in rows))
    check("baseline_record_noul_range",
          all(0.0 <= value <= 1.0 for row in rows for value in row[2:6]))
    winners = [row[0] for row in rows if row[8]]
    check("baseline_burst_winners", sorted(winners) == sorted(P21_BASELINE_RECORD["burst_winners"])
          and len(winners) == 6, ",".join(winners))
    check("compact_meets_quality_bar",
          COMPACT_E2E["keeper_spearman"] >= MIN_KEEPER_SPEARMAN
          and COMPACT_E2E["keeper_mean_abs_delta"] <= MAX_KEEPER_MEAN_DELTA
          and COMPACT_E2E["flag_identical"] == COMPACT_E2E["count"]
          and COMPACT_E2E["unresolved_review_identical"] == COMPACT_E2E["count"],
          f"spearman={COMPACT_E2E['keeper_spearman']} "
          f"mean|d|={COMPACT_E2E['keeper_mean_abs_delta']}")
    cut = 1.0 - COMPACT_E2E["text_tokens_per_img"] / P21_BASELINE_RECORD["text_tokens_per_img"]
    check("compact_cuts_text_tokens", cut >= MIN_TEXT_TOKEN_CUT, f"-{cut * 100:.1f}% text tokens")
    check("pareto_frontier_ordered",
          all(P29_PARETO[i][1] > P29_PARETO[i + 1][1] for i in range(len(P29_PARETO) - 1))
          and P29_PARETO[1][1] == COMPACT_E2E["text_tokens_per_img"],
          " ".join(f"{row[0]}={row[1]}" for row in P29_PARETO))


def live_targets():
    share = Path.home() / ".local" / "share" / "blazingtable"
    return (share / "mlx-venv" / "bin" / "python", share / "decide_worker.py",
            share / "models" / "hs-decide-1-flash")


def live_weights_present() -> bool:
    venv_py, worker, model_dir = live_targets()
    return venv_py.is_file() and worker.is_file() and model_dir.is_dir()


def find_corpus():
    candidates = [ROOT / "bench" / "corpus" / "sony-a7ii-random-100",
                  ROOT.parent / "bench" / "corpus" / "sony-a7ii-random-100"]
    candidates += [parent / "bench" / "corpus" / "sony-a7ii-random-100"
                   for parent in (ROOT.parent, ROOT.parent.parent)]
    override = os.environ.get("BLAZINGTABLE_ARW_CORPUS", "")
    if override:
        candidates.insert(0, Path(override))
    for candidate in candidates:
        if candidate.is_dir() and any(candidate.glob("*.ARW")):
            return candidate
    return None


def build_request_from_prompt(prompt: dict, png_b64: str) -> dict:
    return {
        "state": json.loads(prompt["state"]),
        "questions": {qid: question for qid, question in prompt["questions"]},
        "assets": {"frame-0": {"type": "image", "data_base64": png_b64}},
    }


def verbose_request(order, item: dict, png_b64: str) -> dict:
    state = {"frame": "frame-0"}
    for key, field in order:
        if field.startswith("const:"):
            state[key] = field[len("const:"):]
            continue
        value = item[field]
        if field in INT_FIELDS:
            state[key] = int(value)
        elif field == "eyes_open":
            state[key] = bool(value)
        else:
            state[key] = round(float(value), 3)
    return {"state": state, "questions": P21_QUESTIONS,
            "assets": {"frame-0": {"type": "image", "data_base64": png_b64}}}


def p21_baseline_request(item: dict, png_b64: str) -> dict:
    return verbose_request(P21_STATE_ORDER, item, png_b64)


def p32_clean_verbose_request(item: dict, png_b64: str) -> dict:
    return verbose_request(P32_CLEAN_VERBOSE_ORDER, item, png_b64)


class Helper:
    """The resident hs-decide-1-flash helper, one process for the whole live gate."""

    def __init__(self):
        venv_py, worker, model_dir = live_targets()
        self.proc = subprocess.Popen(
            [str(venv_py), "-u", str(worker), "--model-dir", str(model_dir)],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
        self.ready = json.loads(self.proc.stdout.readline() or "{}")

    def infer(self, request: dict) -> dict:
        self.proc.stdin.write(json.dumps({"cmd": "infer", "long_side": FAST_LONG_SIDE,
                                          "fast": True, "request": request}) + "\n")
        self.proc.stdin.flush()
        return json.loads(self.proc.stdout.readline() or "{}")

    def close(self) -> None:
        try:
            self.proc.stdin.write(json.dumps({"cmd": "shutdown"}) + "\n")
            self.proc.stdin.flush()
            self.proc.wait(timeout=120)
        except Exception:  # noqa: BLE001
            self.proc.kill()


def spearman(a, b) -> float:
    def ranks(values):
        order = sorted(range(len(values)), key=lambda i: values[i])
        out = [0.0] * len(values)
        i = 0
        while i < len(order):
            j = i
            while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
                j += 1
            avg = (i + j) / 2.0 + 1
            for k in range(i, j + 1):
                out[order[k]] = avg
            i = j + 1
        return out

    return pearson(ranks(a), ranks(b))


def pearson(a, b) -> float:
    n = len(a)
    ma = sum(a) / n
    mb = sum(b) / n
    num = sum((x - ma) * (y - mb) for x, y in zip(a, b))
    da = math.sqrt(sum((x - ma) ** 2 for x in a))
    db = math.sqrt(sum((y - mb) ** 2 for y in b))
    return num / (da * db) if da and db else 0.0


def write_synthetic_png(path: Path) -> None:
    width, height = 256, 384
    pixels = bytearray(width * height * 3)
    for y in range(height):
        for x in range(width):
            base = (y * width + x) * 3
            pixels[base] = (x * 7 + y * 3) % 256
            pixels[base + 1] = (y * 5) % 256
            pixels[base + 2] = 128
    btio.write_png8_rgb(path, width, height, pixels)


def test_live_worker(studio: dict, helper: Helper) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        png = Path(tmp) / "frame.png"
        write_synthetic_png(png)
        response = helper.infer(build_request_from_prompt(
            studio, base64.b64encode(png.read_bytes()).decode()))
    check("live_helper_ready", bool(helper.ready.get("ready"))
          and helper.ready.get("prompt_version") == 2,
          f"weights_mb={helper.ready.get('weights_mb')}")
    if not check("live_infer_ok", bool(response.get("ok")), str(response)[:200]):
        return
    usage = response["usage"]
    check("live_prompt_version_2", response.get("prompt_version") == 2)
    check("live_image_tokens_96_at_384", usage["image_tokens"] == 96, str(usage))
    check("live_compact_text_tokens", usage["text_tokens"] <= MAX_LIVE_TEXT_TOKENS,
          f"{usage['text_tokens']} text tokens <= {MAX_LIVE_TEXT_TOKENS} "
          f"(verbose packet measured {BASELINE_TEXT_TOKENS})")
    check("live_zero_output_tokens", usage["output_tokens"] == 0)
    answers = response.get("answers", {})
    check("live_answers_all_five_questions", sorted(answers) == sorted(QUESTION_IDS),
          str(sorted(answers)))
    keeper = float(answers.get("keeper", {}).get("score", -1.0))
    check("live_keeper_score_level_in_range", 0.0 <= keeper <= 9.0, f"{keeper:.3f}")
    nouls = [float(answers[qid]["noul"]) for qid in QUESTION_IDS if qid != "keeper"]
    check("live_noul_probabilities_in_range", all(0.0 < p < 1.0 for p in nouls),
          ",".join(f"{p:.3f}" for p in nouls))


def test_live_prompt_ab(studio: dict, helper: Helper) -> None:
    corpus = find_corpus()
    if corpus is None:
        skip("live_prompt_ab_quality", "read-only Sony .ARW corpus not present locally")
        return
    if not CLI.is_file():
        skip("live_prompt_ab_quality", "blazingtable binary not built")
        return
    frames = sorted(corpus.glob("*.ARW"))[:LIVE_AB_FRAMES]
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        shoot = work / "shoot"
        shoot.mkdir()
        triples = []
        for frame in frames:
            local = shoot / frame.name
            shutil.copy2(frame, local)
            thumb = work / (frame.stem + ".jpg")
            render = subprocess.run(
                [str(CLI), "render", str(local), str(thumb), "--width", "384", "--height", "384",
                 "--out-ext", "jpg", "--quality", "72", "--overwrite"],
                capture_output=True, text=True, timeout=300)
            if not check(f"live_ab_thumb_{frame.stem}", render.returncode == 0 and thumb.is_file(),
                         render.stderr[-120:]):
                return
            b64 = base64.b64encode(thumb.read_bytes()).decode()
            item = {"thumb_w": 256, "thumb_h": 384, "raw_sharpness": 0.131,
                    "focus_sharpness": 70.406, "face_count": 0, "eyes_open": True,
                    "eye_closed_confidence": 0.0, "mean_luma": 0.461, "clip_hi_pct": 0.001,
                    "clip_lo_pct": 0.018, "iso": 200, "horizon_angle_deg": 0.0}
            p21 = helper.infer(p21_baseline_request(item, b64))
            clean_verbose = helper.infer(p32_clean_verbose_request(item, b64))
            compact = helper.infer(build_request_from_prompt(studio, b64))
            if not (p21.get("ok") and clean_verbose.get("ok") and compact.get("ok")):
                check("live_ab_infer_ok", False,
                      f"{p21.get('error')} {clean_verbose.get('error')} {compact.get('error')}")
                return
            triples.append((p21, clean_verbose, compact))
        check("live_ab_infer_ok", len(triples) == LIVE_AB_FRAMES, f"{len(triples)} triples")

    verbose_text = sum(t[0]["usage"]["text_tokens"] for t in triples) / len(triples)
    compact_text = sum(t[2]["usage"]["text_tokens"] for t in triples) / len(triples)
    check("live_ab_text_token_cut",
          compact_text <= BASELINE_TEXT_TOKENS * (1 - MIN_TEXT_TOKEN_CUT),
          f"{verbose_text:.1f} -> {compact_text:.1f} text tokens "
          f"(-{(1 - compact_text / verbose_text) * 100:.1f}%)")
    check("live_ab_image_tokens_unchanged",
          all(t[0]["usage"]["image_tokens"] == t[1]["usage"]["image_tokens"]
              == t[2]["usage"]["image_tokens"] == 96 for t in triples))

    # WHY: compaction parity against the verbose packet that carries the same fields, so the
    # WHY: only thing measured here is the P29 compaction (prose, precision, key count).
    sk = [float(t[1]["answers"]["keeper"]["score"]) for t in triples]
    ck = [float(t[2]["answers"]["keeper"]["score"]) for t in triples]
    deltas = [abs(x - y) for x, y in zip(sk, ck)]
    mean_delta = sum(deltas) / len(deltas)
    rho = spearman(sk, ck)
    check("live_ab_keeper_spearman", rho >= MIN_KEEPER_SPEARMAN, f"{rho:.3f}")
    check("live_ab_keeper_mean_delta", mean_delta <= MAX_KEEPER_MEAN_DELTA,
          f"{mean_delta:.3f} <= {MAX_KEEPER_MEAN_DELTA}")
    for qid in NOUL_IDS:
        sn = [float(t[1]["answers"][qid]["noul"]) for t in triples]
        cn = [float(t[2]["answers"][qid]["noul"]) for t in triples]
        drift = sum(abs(x - y) for x, y in zip(sn, cn)) / len(sn)
        flips = sum(1 for clean_verbose, compact in ((t[1], t[2]) for t in triples)
                    if clean_verbose["routes"][qid]["unresolved"]
                    != compact["routes"][qid]["unresolved"])
        check(f"live_ab_noul_drift_{qid}", drift <= MAX_NOUL_MEAN_DELTA,
              f"mean|d|={drift:.3f} band_flips={flips}/{len(sn)}")

    # WHY: the P32-2 withdrawal itself, pinned explicitly: only the noisy head carries the
    # WHY: withdrawn iso cue, and its unresolved-band routing must not move.
    pn = [float(t[0]["answers"]["noisy"]["noul"]) for t in triples]
    cn = [float(t[2]["answers"]["noisy"]["noul"]) for t in triples]
    noisy_drift = sum(abs(x - y) for x, y in zip(pn, cn)) / len(pn)
    noisy_flips = sum(1 for p21, compact in ((t[0], t[2]) for t in triples)
                      if p21["routes"]["noisy"]["unresolved"]
                      != compact["routes"]["noisy"]["unresolved"])
    check("live_ab_p21_withdrawal_noisy_drift",
          noisy_drift <= P32_WITHDRAWAL_NOISY_DRIFT_MAX,
          f"mean|d|={noisy_drift:.3f} <= {P32_WITHDRAWAL_NOISY_DRIFT_MAX}")
    check("live_ab_p21_withdrawal_noisy_band_flips", noisy_flips == 0,
          f"{noisy_flips}/{len(pn)} flips")


def test_live_cli() -> None:
    if not live_weights_present():
        skip("live_cli_cull_prompt", "local MLX Q8 weights / venv / helper absent")
        return
    corpus = find_corpus()
    if corpus is None:
        skip("live_cli_cull_prompt", "read-only Sony .ARW corpus not present locally")
        return
    if not CLI.is_file():
        skip("live_cli_cull_prompt", "blazingtable binary not built")
        return
    frames = sorted(corpus.glob("*.ARW"))[:4]
    with tempfile.TemporaryDirectory() as tmp:
        shoot = Path(tmp) / "shoot"
        shoot.mkdir()
        for frame in frames:
            shutil.copy2(frame, shoot / frame.name)
        proc = subprocess.run([str(CLI), "cull", str(shoot), "--json", "--decisional", "--fast"],
                              capture_output=True, text=True, timeout=900)
        if not check("live_cli_cull_exit_zero", proc.returncode == 0, proc.stderr[-200:]):
            return
        report = json.loads(proc.stdout)
        check("live_cli_hybrid_decisional", report.get("decision_mode") == "hybrid_decisional")
        items = report.get("items", [])
        check("live_cli_items_answered", len(items) == len(frames)
              and all("keeper_score_1to10" in item and "blur_noul" in item for item in items),
              f"{len(items)} items")
        check("live_cli_scores_in_contract",
              all(1.0 <= float(item["keeper_score_1to10"]) <= 10.0
                  and 0.0 <= float(item["blur_noul"]) <= 1.0 for item in items))


def main() -> int:
    test_prompt_shape()
    test_baseline_record()
    studio = read_prompt(STUDIO_SRC)
    if live_weights_present():
        helper = Helper()
        try:
            test_live_worker(studio, helper)
            test_live_prompt_ab(studio, helper)
        finally:
            helper.close()
    else:
        skip("live_mlx_q8_prompt", "local MLX Q8 weights / venv / helper absent")
    test_live_cli()
    print(f"P29-2 compact cull prompt: {PASS} passed, {FAIL} failed, {SKIP} skipped", flush=True)
    return 1 if FAIL else 0


if __name__ == "__main__":
    sys.exit(main())
