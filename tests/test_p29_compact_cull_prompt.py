#!/usr/bin/env python3
"""P29-2 gate — the compact decisional cull prompt of the CLI cull and the Studio Kernel.

The two surfaces that build the hs-decide-1-flash culling request
(src/studio/studio_handlers_core.mm and src/cli/main.mm) are read straight from their C++
sources, rendered into the exact state packet plus typed question set the
DecisionRequestBuilder hands the helper, and then checked:

  * both files build the identical prompt (parity);
  * the 5 question ids, their kinds and order, the 1..10 score ladder and the JSON
    contract stay compatible with the verbose P21 packet;
  * the "frame-0" image mention stays in the state text and bound to the asset slot,
    because the helper refuses an image asset no text names;
  * the prompt fits a strict compact char budget and cuts the text-token count of the
    verbose P21 packet (904 chars / 462.7 text tokens on the reference telemetry packet);
  * fast stays 384 px and no banned model name appears anywhere in the prompt.

When the local MLX Q8 weights, venv, worker and the read-only Sony .ARW corpus exist, the
same prompt is run through the real resident helper and through the built CLI binary;
otherwise that part reports [SKIP] so a CI host without weights stays green.
"""
from __future__ import annotations

import base64
import json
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
BANNED_MODELS = re.compile(r"depth\s*anything|\bclip\b|lfm3", re.IGNORECASE)
FAST_LONG_SIDE = 384

# WHY: the compact-budget numbers below are pinned to one reference telemetry packet,
# WHY: a 256x384 fast thumbnail of a sharp, well exposed frame.
REFERENCE_ITEM = {
    "thumb_w": 256, "thumb_h": 384, "raw_sharpness": 0.131, "focus_sharpness": 70.406,
    "face_count": 0, "eyes_open": True, "eye_closed_confidence": 0.0, "mean_luma": 0.461,
    "clip_hi_pct": 0.001, "clip_lo_pct": 0.018, "iso": 200, "horizon_angle_deg": 0.0,
}
INT_FIELDS = {"thumb_w", "thumb_h", "face_count", "iso"}

# WHY: the verbose P21 packet measured on this exact telemetry item was 313 state chars,
# WHY: 591 question chars, 904 prompt chars and 462.7 text tokens against 96 image tokens.
BASELINE_STATE_CHARS = 313
BASELINE_QUESTION_CHARS = 591
BASELINE_PROMPT_CHARS = 904
BASELINE_TEXT_TOKENS = 462.7
MAX_STATE_CHARS = 240
MAX_QUESTION_CHARS = 470
MAX_PROMPT_CHARS = 710
MAX_LIVE_TEXT_TOKENS = 420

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

    check("studio_cli_prompt_parity",
          studio["precision"] == cli["precision"] and studio["state"] == cli["state"]
          and studio["questions"] == cli["questions"],
          f"{len(studio['state'])} chars / {len(studio['questions'])} questions")

    state_chars = len(studio["state"])
    q_chars = question_chars(studio["questions"])
    prompt_chars = state_chars + q_chars
    check("state_packet_compact_budget", state_chars <= MAX_STATE_CHARS,
          f"{state_chars} chars <= {MAX_STATE_CHARS} (verbose packet was {BASELINE_STATE_CHARS})")
    check("question_text_compact_budget", q_chars <= MAX_QUESTION_CHARS,
          f"{q_chars} chars <= {MAX_QUESTION_CHARS} (verbose set was {BASELINE_QUESTION_CHARS})")
    check("prompt_compact_budget", prompt_chars <= MAX_PROMPT_CHARS,
          f"{prompt_chars} chars <= {MAX_PROMPT_CHARS} (verbose packet was {BASELINE_PROMPT_CHARS})")
    check("prompt_strictly_shorter_than_p21",
          prompt_chars <= int(BASELINE_PROMPT_CHARS * 0.8),
          f"{prompt_chars} <= {int(BASELINE_PROMPT_CHARS * 0.8)} chars")

    flat = " ".join([studio["state"]] + [question["instructions"] for _, question in studio["questions"]]
                    + [json.dumps(question.get("criteria", ""))
                       for _, question in studio["questions"]]).lower()
    banned = BANNED_MODELS.search(flat)
    check("prompt_names_no_banned_model", banned is None, banned.group(0) if banned else "")
    engine = ENGINE_H.read_text(encoding="utf-8")
    check("engine_fast_long_side_is_384",
          f"kFastLongSide = {FAST_LONG_SIDE}" in engine and "kPromptVersion = 2" in engine)


def live_targets():
    share = Path.home() / ".local" / "share" / "blazingtable"
    return (share / "mlx-venv" / "bin" / "python", share / "decide_worker.py",
            share / "models" / "hs-decide-1-flash")


def find_corpus():
    candidates = (ROOT / "bench" / "corpus" / "sony-a7ii-random-100",
                  ROOT.parent.parent / "blazingtable" / "bench" / "corpus" / "sony-a7ii-random-100")
    for candidate in candidates:
        if candidate.is_dir():
            return candidate
    return None


def build_request(prompt: dict, png_b64: str) -> dict:
    return {
        "state": json.loads(prompt["state"]),
        "questions": {qid: question for qid, question in prompt["questions"]},
        "assets": {"frame-0": {"type": "image", "data_base64": png_b64}},
    }


def test_live_worker(studio: dict) -> None:
    venv_py, worker, model_dir = live_targets()
    if not (venv_py.is_file() and worker.is_file() and model_dir.is_dir()):
        skip("live_mlx_q8_prompt", "local MLX Q8 weights / venv / helper absent")
        return
    with tempfile.TemporaryDirectory() as tmp:
        png = Path(tmp) / "frame.png"
        width, height = 256, 384
        pixels = bytearray(width * height * 3)
        for y in range(height):
            for x in range(width):
                base = (y * width + x) * 3
                pixels[base] = (x * 7 + y * 3) % 256
                pixels[base + 1] = (y * 5) % 256
                pixels[base + 2] = 128
        btio.write_png8_rgb(png, width, height, pixels)
        request = build_request(studio, base64.b64encode(png.read_bytes()).decode())
        proc = subprocess.Popen(
            [str(venv_py), "-u", str(worker), "--model-dir", str(model_dir)],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
        response = {}
        try:
            ready = json.loads(proc.stdout.readline() or "{}")
            check("live_helper_ready", bool(ready.get("ready")) and ready.get("prompt_version") == 2,
                  f"weights_mb={ready.get('weights_mb')}")
            proc.stdin.write(json.dumps({"cmd": "infer", "long_side": FAST_LONG_SIDE, "fast": True,
                                         "request": request}) + "\n")
            proc.stdin.flush()
            response = json.loads(proc.stdout.readline() or "{}")
            proc.stdin.write(json.dumps({"cmd": "shutdown"}) + "\n")
            proc.stdin.flush()
        finally:
            try:
                proc.wait(timeout=120)
            except subprocess.TimeoutExpired:
                proc.kill()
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


def test_live_cli() -> None:
    corpus = find_corpus()
    if corpus is None:
        skip("live_cli_cull_prompt", "read-only Sony .ARW corpus not present locally")
        return
    if not CLI.is_file():
        skip("live_cli_cull_prompt", "blazingtable binary not built")
        return
    frames = sorted(corpus.glob("*.ARW"))[:4]
    if not frames:
        skip("live_cli_cull_prompt", "corpus holds no .ARW frames")
        return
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
    studio = read_prompt(STUDIO_SRC)
    test_live_worker(studio)
    test_live_cli()
    print(f"P29-2 compact cull prompt: {PASS} passed, {FAIL} failed, {SKIP} skipped", flush=True)
    return 1 if FAIL else 0


if __name__ == "__main__":
    sys.exit(main())
