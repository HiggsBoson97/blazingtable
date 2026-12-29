#!/usr/bin/env python3
"""P21 Wave 1 Track A — hs-decide-1-flash decisional runtime contract suite.

CI-safe checks (no model weights, no MLX):
  * tools/decide_worker.py syntax and its pure request/rendering/readout rules: the Jev
    [Qn] (noul|score|choice) layout with readout at every ':', image mentions inside
    choice criteria (and state), single-pass softmax/max-over-spellings readout math,
    the [0.35, 0.65] unresolved review band and per-type confidence thresholds;
  * the zero-token contract (usage.output_tokens == 0, no generation path);
  * manifest / decision.json / config.json tamper rejection with exit 4 and
    MODEL_NOT_INSTALLED;
  * a fake-transport inference round trip (no MLX) through decide_worker.infer;
  * standalone C++17 compile of src/silicon/decisional_engine.mm, model_manager.mm and
    models_cli.mm with the repo flags into <tmp>/bt_w1_a;
  * digest/commit/threshold parity between the Python helper and the C++ catalog;
  * zero absolute workstation paths in every file this track wrote.

Optional live checks (only when /tmp/bt-p21-step0 holds the verified Q8 bundle and its
MLX venv): the resident helper's ping/infer/status/evict/reload/shutdown protocol, token
parity with the hs-decide-1-flash serving renderer, and the C++ DecisionalEngine talking
to the helper end to end.
"""
from __future__ import annotations

import base64
import importlib.util
import json
import os
import re
import shutil
import string
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
WORKER_PATH = ROOT / "tools" / "decide_worker.py"
ENGINE_H = ROOT / "src" / "silicon" / "decisional_engine.h"
ENGINE_MM = ROOT / "src" / "silicon" / "decisional_engine.mm"
PLATFORM_CPP = ROOT / "src" / "platform" / "platform_compat.cpp"
MODEL_MANAGER_H = ROOT / "src" / "silicon" / "model_manager.h"
MODEL_MANAGER_MM = ROOT / "src" / "silicon" / "model_manager.mm"
MODELS_CLI_MM = ROOT / "src" / "cli" / "models_cli.mm"
IMPOSSIBLE_MD = ROOT / "impossible" / "ane-full-hs-decide-1-flash.md"
LIVE_ROOT = Path("/tmp/bt-p21-step0")
LIVE_MODEL = LIVE_ROOT / "hf_model"
LIVE_PYTHON = LIVE_ROOT / "venv" / "bin" / "python"
LIVE_THUMB = LIVE_ROOT / "thumbs" / "512" / "_DSC2001.jpg"
OUT_DIR = Path(tempfile.gettempdir()) / "bt_w1_a"

PASS, FAIL = 0, 0


def check(name: str, ok: bool, detail: str = "") -> None:
    global PASS, FAIL
    if ok:
        PASS += 1
        print(f"[PASS] {name}" + (f": {detail}" if detail else ""), flush=True)
    else:
        FAIL += 1
        print(f"[FAIL] {name}" + (f": {detail}" if detail else ""), flush=True)


def load_worker():
    spec = importlib.util.spec_from_file_location("decide_worker_under_test", WORKER_PATH)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


SINGLE = {
    "no": 1, "No": 2, " no": 3, " No": 4,
    "yes": 5, "Yes": 6, " yes": 7, " Yes": 8,
    ":": 20,
    "<|im_start|>": 248045,
    "<|im_end|>": 248046,
    "<|vision_start|>": 248053,
    "<|vision_end|>": 248054,
    "<|image_pad|>": 248056,
}
for _digit in range(10):
    SINGLE[str(_digit)] = 30 + _digit
for _index, _letter in enumerate(string.ascii_uppercase):
    SINGLE[_letter] = 60 + _index
    SINGLE[" " + _letter] = 90 + _index
for _first in range(26):
    for _second in range(26):
        _pair = string.ascii_uppercase[_first] + string.ascii_uppercase[_second]
        SINGLE[_pair] = 3000 + _first * 26 + _second
        SINGLE[" " + _pair] = 4000 + _first * 26 + _second


class FakeTokenizer:
    """Character-level stand-in with the real tokenizer's single-token answer surface."""

    def __init__(self):
        self.table = dict(SINGLE)
        self.reverse = {value: key for key, value in self.table.items()}
        self.keys = sorted(self.table, key=len, reverse=True)

    def encode(self, text, add_special_tokens=False):
        ids = []
        index = 0
        while index < len(text):
            for token in self.keys:
                if text.startswith(token, index):
                    ids.append(self.table[token])
                    index += len(token)
                    break
            else:
                ids.append(1000 + ord(text[index]))
                index += 1
        return ids

    def convert_tokens_to_ids(self, tokens):
        return [self.table.get(token) for token in tokens]

    def decode(self, ids):
        return "".join(self.reverse.get(token, chr(token - 1000) if token >= 1000 else "?") for token in ids)

    def get_added_vocab(self):
        return {token: SINGLE[token] for token in SINGLE if token.startswith("<|")}


def sample_state():
    return {"photo": "img-0", "telemetry": {"laplacian_var": 452.8, "luma_mean": 51.1}}


def sample_questions():
    return {
        "blur": {
            "type": "noul",
            "instructions": "Is the photo blurred?",
            "criteria": {"true": "soft", "false": "crisp"},
        },
        "keeper": {
            "type": "score",
            "instructions": "Rate the photo.",
            "criteria": ["1 = reject", "2 = poor", "3 = average"],
        },
        "best_crop": {
            "type": "choice",
            "instructions": "Which crop works best?",
            "criteria": {"crop_A": "img-1 crop A", "none": "none of these crops work"},
        },
    }


def sample_request():
    return {"state": sample_state(), "questions": sample_questions(),
            "assets": {"img-0": {"type": "image"}, "img-1": {"type": "image"}}}


def make_png_bytes(size=(64, 48)) -> bytes:
    import struct
    import zlib

    width, height = size
    rows = b"".join(b"\x00" + bytes((180, 150, 120)) * width for _ in range(height))

    def chunk(tag, data):
        return (struct.pack(">I", len(data)) + tag + data +
                struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF))

    png = b"\x89PNG\r\n\x1a\n"
    png += chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
    png += chunk(b"sRGB", b"\x00")
    png += chunk(b"IDAT", zlib.compress(rows, 6))
    png += chunk(b"IEND", b"")
    return png


def test_prompt_rendering(worker) -> None:
    tokenizer = FakeTokenizer()
    marked_state, marked_questions, ordered = worker.mark_request(sample_request())
    check("mark_request_orders_assets_longest_first", ordered == ["img-0", "img-1"], str(ordered))
    table = worker.CodeTable(tokenizer)
    question_defs = worker.typed_questions(marked_questions, table)
    ids, slots = worker.render_prompt(tokenizer, marked_state, question_defs)
    text = tokenizer.decode(ids)
    expected = (
        "<|im_start|>user\n"
        "State:\n"
        '{"photo": " IMGMARKERZQ0Z0", "telemetry": {"laplacian_var": 452.8, "luma_mean": 51.1}}\n'
        "\n"
        "Questions:\n"
        "[Q1] (noul) Is the photo blurred?\n"
        "  no: crisp\n"
        "  yes: soft\n"
        "\n"
        "[Q2] (score) Rate the photo.\n"
        "  0: 1 = reject\n"
        "  1: 2 = poor\n"
        "  2: 3 = average\n"
        "\n"
        "[Q3] (choice) Which crop works best?\n"
        "  A: crop_A:  IMGMARKERZQ1Z0 crop A\n"
        "  B: none: none of these crops work\n"
        "\n"
        "<|im_end|>\n"
        "<|im_start|>assistant\n"
        "Q1:\n"
        "Q2:\n"
        "Q3:\n"
    )
    check("prompt_layout_matches_jev_typed_render", text == expected,
          text[-160:] if text != expected else "")
    colon = tokenizer.table[":"]
    check("readout_slots_point_at_colons", all(ids[slot] == colon for slot in slots), str(slots))
    check("question_labels_are_positions", [q["label"] for q in question_defs] == ["Q1", "Q2", "Q3"])
    check("option_codes_noul_score_choice",
          [q["codes"] for q in question_defs] == [("no", "yes"), ("0", "1", "2"), ("A", "B")],
          str([q["codes"] for q in question_defs]))
    check("one_slot_per_question", len(slots) == 3, str(slots))
    check("prompt_fits_request_window", len(ids) < worker.MAX_REQUEST_TOKENS)


def test_embedded_image_mentions(worker) -> None:
    tokenizer = FakeTokenizer()
    marked_state, marked_questions, ordered = worker.mark_request(sample_request())
    table = worker.CodeTable(tokenizer)
    question_defs = worker.typed_questions(marked_questions, table)
    ids, slots = worker.render_prompt(tokenizer, marked_state, question_defs)
    spans = worker.find_marker_spans(tokenizer, ids, ordered)
    mentions = [name for _, _, name in spans]
    check("two_image_mentions_state_and_choice_criteria", mentions == ["img-0", "img-1"], str(mentions))
    vision_start, image_pad, vision_end = tokenizer.convert_tokens_to_ids(
        ["<|vision_start|>", "<|image_pad|>", "<|vision_end|>"])
    sent, substitute_mentions, shifted = worker.substitute_image_groups(
        ids, slots, spans, (vision_start, image_pad, vision_end))
    check("mention_order_preserved_in_substitution", substitute_mentions == ["img-0", "img-1"])
    decoded = tokenizer.decode(sent)
    marker = "<|vision_start|><|image_pad|><|vision_end|>"
    check("choice_criteria_embeds_its_image_slot",
          "  A: crop_A: " + marker + " crop A" in decoded, decoded.split("Questions:")[-1][:200])
    check("state_embeds_its_image_slot", '"photo": "' + marker + '"' in decoded)
    expanded, expanded_slots = worker.expand_image_pads(sent, image_pad, [176, 176], shifted)
    check("image_pads_expanded_to_176_tokens_each",
          len(expanded) == len(sent) - 2 + 176 + 176 and sum(1 for t in expanded if t == image_pad) == 352)
    check("slots_shift_to_colons_after_expansion",
          all(expanded[slot] == tokenizer.table[":"] for slot in expanded_slots), str(expanded_slots))

    repeated = {"state": {"photo": "img-0"}, "questions": {
        "best": {"type": "choice", "instructions": "Which one?", "criteria": {
            "crop_A": "img-0 option A", "crop_B": "img-1 option B", "none": "none of these"}}},
        "assets": {"img-0": {"type": "image"}, "img-1": {"type": "image"}}}
    marked_state, marked_questions, ordered = worker.mark_request(repeated)
    question_defs = worker.typed_questions(marked_questions, table)
    ids, slots = worker.render_prompt(tokenizer, marked_state, question_defs)
    spans = worker.find_marker_spans(tokenizer, ids, ordered)
    check("asset_mentioned_twice_gets_two_slots",
          [name for _, _, name in spans] == ["img-0", "img-0", "img-1"],
          str([name for _, _, name in spans]))


def test_request_rules(worker) -> None:
    tokenizer = FakeTokenizer()
    table = worker.CodeTable(tokenizer)

    def rejects(request) -> bool:
        try:
            marked_state, marked_questions, _ = worker.mark_request(request)
            question_defs = worker.typed_questions(marked_questions, table)
            worker.render_prompt(tokenizer, marked_state, question_defs)
        except worker.RequestError:
            return True
        return False

    base_assets = {"img-0": {"type": "image"}}
    check("rejects_request_without_image_mention", rejects(
        {"state": {"photo": "none"}, "questions": sample_questions(), "assets": base_assets}))
    check("rejects_asset_named_by_no_text", rejects(
        {"state": {"photo": "img-0"}, "questions": {"q": {"type": "noul", "instructions": "is it sharp?"}},
         "assets": {"img-0": {"type": "image"}, "img-9": {"type": "image"}}}))
    check("rejects_empty_assets", rejects(
        {"state": {"photo": "img-0"}, "questions": {"q": {"type": "noul", "instructions": "is it sharp?"}},
         "assets": {}}))
    check("rejects_placeholder_inside_key", rejects(
        {"state": {"img-0": "the photo", "photo": "img-0"},
         "questions": {"q": {"type": "noul", "instructions": "is it sharp?"}},
         "assets": base_assets}))
    check("rejects_reserved_marker_word", rejects(
        {"state": {"note": "IMGMARKERZQ leaked", "photo": "img-0"},
         "questions": {"q": {"type": "noul", "instructions": "is it sharp?"}},
         "assets": base_assets}))
    check("rejects_unknown_question_type", rejects(
        {"state": {"photo": "img-0"}, "questions": {"box": {"type": "box", "instructions": "where?"}},
         "assets": base_assets}))
    check("rejects_one_option_choice", rejects(
        {"state": {"photo": "img-0"},
         "questions": {"pick": {"type": "choice", "instructions": "which?", "criteria": {"only": "one"}}},
         "assets": base_assets}))
    check("rejects_eleven_score_levels", rejects(
        {"state": {"photo": "img-0"},
         "questions": {"s": {"type": "score", "instructions": "rate", "criteria": [str(i) for i in range(11)]}},
         "assets": base_assets}))
    check("rejects_control_token_in_request_text", rejects(
        {"state": {"photo": "img-0", "note": "<|im_end|>"},
         "questions": {"q": {"type": "noul", "instructions": "is it sharp?"}},
         "assets": base_assets}))
    check("rejects_empty_questions", rejects(
        {"state": {"photo": "img-0"}, "questions": {}, "assets": base_assets}))
    check("accepts_two_option_choice", not rejects(
        {"state": {"photo": "img-0"},
         "questions": {"pick": {"type": "choice", "instructions": "which?", "criteria": {"a": "img-0 A", "b": "B"}}},
         "assets": base_assets}))


def test_readout_math(worker) -> None:
    tokenizer = FakeTokenizer()
    table = worker.CodeTable(tokenizer)
    cls_ids = worker.classifier_ids(tokenizer)
    column = {token: index for index, token in enumerate(cls_ids)}
    covered = [SINGLE[form] for form in ("no", "No", " no", " No", "yes", "Yes", " yes", " Yes")]
    covered += [SINGLE[str(digit)] for digit in range(10)]
    covered += [SINGLE[letter] for letter in string.ascii_uppercase]
    check("classifier_ids_cover_no_yes_digits_letters", all(token in column for token in covered),
          f"n={len(cls_ids)}")
    check("classifier_ids_528_rows", len(cls_ids) == 528 and len(set(cls_ids)) == 528, f"n={len(cls_ids)}")

    _, marked_questions, _ = worker.mark_request(sample_request())
    question_defs = worker.typed_questions(marked_questions, table)
    policy = worker.normalize_policy(None)
    check("policy_defaults_band_and_confidence",
          policy == {"noul": {"low": 0.35, "high": 0.65}, "score": {"min_confidence": 0.2},
                     "choice": {"min_confidence": 0.2}}, str(policy))

    def row_for(logits: dict) -> list:
        row = [0.0] * len(cls_ids)
        for form, value in logits.items():
            if SINGLE[form] in column:
                row[column[SINGLE[form]]] = value
        return row

    rows = [
        row_for({" yes": 0.5, "yes": 0.1, "no": 0.0, "No": 0.0}),
        row_for({"0": 0.0, "1": 3.0, "2": 0.0}),
        row_for({"A": 2.0, " A": 2.0, "B": 0.0}),
    ]
    answers, distributions, routes = worker.readout(question_defs, rows, cls_ids, policy)
    p_yes = 1.0 / (1.0 + pow(2.718281828459045, -0.5))
    check("noul_probability_is_softmax_over_spellings",
          abs(answers["blur"]["noul"] - p_yes) < 1e-9, f"{answers['blur']['noul']:.6f}")
    check("noul_reads_max_over_spellings",
          abs(answers["blur"]["noul"] - worker.softmax([0.0, 0.5])[1]) < 1e-12)
    check("noul_distribution_sums_to_one",
          abs(distributions["blur"]["false"] + distributions["blur"]["true"] - 1) < 1e-12)
    expected_score = (1 * pow(2.718281828459045, 3.0) + 2 * 1) / (2 + pow(2.718281828459045, 3.0))
    check("score_is_expected_level",
          abs(answers["keeper"]["score"] - expected_score) < 1e-9, f"{answers['keeper']['score']:.6f}")
    check("score_probabilities_sum_to_one",
          abs(sum(answers["keeper"]["probabilities"].values()) - 1.0) < 1e-12)
    check("score_confidence_formula",
          abs(answers["keeper"]["confidence"] - worker.score_confidence(
              list(answers["keeper"]["probabilities"].values()))) < 1e-12)
    check("score_legend_echoed",
          answers["keeper"]["legend"] == {"0": "1 = reject", "1": "2 = poor", "2": "3 = average"})
    check("choice_picks_argmax_option", answers["best_crop"]["choice"] == "crop_A")
    check("choice_confidence_formula",
          abs(answers["best_crop"]["confidence"] - worker.choice_confidence(
              list(answers["best_crop"]["probabilities"].values()))) < 1e-12)
    check("choice_escape_option_kept", "none" in answers["best_crop"]["probabilities"])
    check("unresolved_band_flags_review", routes["blur"]["unresolved"] is True
          and routes["blur"]["route"] == "review" and routes["blur"]["reason"] == "noul_review_band",
          str(routes["blur"]))
    check("confident_choice_accepts", routes["best_crop"]["route"] == "accept", str(routes["best_crop"]))

    check("band_lower_bound_inclusive_review",
          worker.route_noul(0.35, policy)["unresolved"] is True
          and worker.route_noul(0.35, policy)["route"] == "review")
    check("band_upper_bound_inclusive_review",
          worker.route_noul(0.65, policy)["unresolved"] is True
          and worker.route_noul(0.65, policy)["route"] == "review")
    check("below_band_accepts",
          worker.route_noul(0.3499, policy)["unresolved"] is False
          and worker.route_noul(0.3499, policy)["route"] == "accept")
    check("above_band_accepts",
          worker.route_noul(0.6501, policy)["unresolved"] is False
          and worker.route_noul(0.6501, policy)["route"] == "accept")
    check("choice_below_min_confidence_reviews",
          worker.route_confidence("choice", 0.19, policy)["route"] == "review"
          and worker.route_confidence("choice", 0.2, policy)["route"] == "accept")
    check("score_below_min_confidence_reviews",
          worker.route_confidence("score", 0.19, policy)["unresolved"] is True)
    check("noul_threshold_echoed",
          worker.route_noul(0.2, policy)["threshold"] == {"low": 0.35, "high": 0.65})

    uniform_rows = [[0.0] * len(cls_ids) for _ in question_defs]
    uniform_answers, _, uniform_routes = worker.readout(question_defs, uniform_rows, cls_ids, policy)
    check("uniform_distribution_all_review",
          all(route["route"] == "review" for route in uniform_routes.values()), str(uniform_routes))
    check("uniform_noul_is_half", abs(uniform_answers["blur"]["noul"] - 0.5) < 1e-12)
    custom = worker.normalize_policy({"noul": {"low": 0.1, "high": 0.2}})
    check("policy_override_merges", custom["noul"] == {"low": 0.1, "high": 0.2}
          and custom["choice"]["min_confidence"] == 0.2)
    for name, bad_policy in {
        "inverted_band": {"noul": {"low": 0.9, "high": 0.1}},
        "unknown_threshold": {"noul": {"nope": 0.5}},
        "out_of_range": {"noul": {"low": 2.0}},
    }.items():
        try:
            worker.normalize_policy(bad_policy)
            ok = False
        except worker.RequestError:
            ok = True
        check(f"policy_rejects_{name}", ok)


def test_zero_token_contract(worker) -> None:
    source = WORKER_PATH.read_text(encoding="utf-8")
    check("worker_never_generates", ".generate(" not in source and "mx.generate" not in source)
    check("worker_reads_embedding_rows_not_head",
          "embed_tokens.weight[mx.array(self.cls_ids)]" in source and "lm_head.weight" not in source)
    check("worker_declares_zero_output_tokens", '"output_tokens": 0' in source)
    check("worker_clears_cache_per_request", "mx.clear_cache()" in source and "finally:" in source)
    check("worker_keeps_fail_loud_policy",
          "no text-only" in source and "MODEL_NOT_INSTALLED" in source
          and "EXIT_MODEL_NOT_INSTALLED = 4" in source)
    try:
        import PIL  # noqa: F401
    except Exception:
        check("infer_round_trip_skipped_without_pillow", True, "PIL unavailable")
        return
    tokenizer = FakeTokenizer()
    runtime = worker.DecideRuntime(LIVE_MODEL, 8, [])
    runtime.tokenizer = tokenizer
    runtime.table = worker.CodeTable(tokenizer)
    runtime.cls_ids = worker.classifier_ids(tokenizer)
    runtime.vision_ids = tuple(tokenizer.convert_tokens_to_ids(list(worker.VISION_TOKENS)))

    class FakeMx:
        def reset_peak_memory(self):
            pass

        def get_peak_memory(self):
            return 1761.7 * 1e6

        def clear_cache(self):
            pass

    class FakeProcessor:
        def __call__(self, images, return_tensors="pt"):
            return {"pixel_values": [[0.0] * 8 for _ in images],
                    "image_grid_thw": [[1, 22, 32] for _ in images]}

    runtime.mx = FakeMx()
    runtime.resident = True
    runtime.weights_mb = 1148.0
    runtime.image_processor = FakeProcessor()
    runtime.forward = lambda ids, pixel_values, grid, slots: [
        [0.0] * len(runtime.cls_ids) for _ in slots]
    runtime.load_model = lambda: None
    encoded = base64.b64encode(make_png_bytes()).decode()
    request = {"state": sample_state(), "questions": sample_questions(),
               "assets": {"img-0": {"type": "image", "data_base64": encoded},
                          "img-1": {"type": "image", "data_base64": encoded}}}
    meta = {"checkpoint_commit": worker.CHECKPOINT_COMMIT}
    response = worker.infer(runtime, {"request": request}, meta)
    check("infer_response_ok", response["ok"] is True)
    check("infer_usage_output_tokens_zero", response["usage"]["output_tokens"] == 0, str(response["usage"]))
    check("infer_reports_input_and_image_tokens",
          response["usage"]["input_tokens"]
          == response["usage"]["text_tokens"] + response["usage"]["image_tokens"]
          and response["usage"]["image_tokens"] == 352, str(response["usage"]))
    check("infer_response_carries_distribution_and_route",
          set(response["answers"]) == {"blur", "keeper", "best_crop"}
          and set(response["distributions"]) == {"blur", "keeper", "best_crop"}
          and response["route"] == "review", response["route"])
    check("infer_logs_latency_weights_peak_commit",
          response["checkpoint_commit"] == worker.CHECKPOINT_COMMIT
          and response["weights_mb"] == 1148.0
          and response["peak_metal_mb"] == 1761.7
          and response["latency_ms"] >= 0.0 and "readout_ms" in response)
    fast = worker.infer(runtime, {"request": request, "fast": True}, meta)
    check("fast_flag_selects_384", fast["long_side"] == 384 and fast["fast"] is True, str(fast["long_side"]))
    explicit = worker.infer(runtime, {"request": request, "long_side": 768}, meta)
    check("long_side_override_honoured", explicit["long_side"] == 768)
    try:
        worker.infer(runtime, {"request": dict(request, assets={})}, meta)
        ok = False
    except worker.RequestError:
        ok = True
    check("infer_refuses_request_without_images", ok)
    try:
        worker.infer(runtime, {"request": request, "long_side": 4}, meta)
        ok = False
    except worker.RequestError:
        ok = True
    check("infer_refuses_absurd_long_side", ok)


def test_manifest_and_tamper(worker) -> None:
    contract = dict(worker.DECISION_CONTRACT)
    worker.validate_decision(json.loads(json.dumps(contract)))
    bad_cases = {
        "prompt_version": {**contract, "prompt_version": 3},
        "truncate_true": {**contract, "typed": {**contract["typed"], "truncate": True}},
        "truncate_zero": {**contract, "typed": {**contract["typed"], "truncate": 0}},
        "plain_text_false": {**contract, "typed": {**contract["typed"], "plain_text": False}},
        "codes_digits": {**contract, "typed": {**contract["typed"], "codes": "digits"}},
        "labels_names": {**contract, "typed": {**contract["typed"], "question_labels": "names"}},
        "max_tokens": {**contract, "typed": {**contract["typed"], "max_request_tokens": 8192}},
        "start_changed": {**contract, "start": "Qwen/Qwen3.5-0.8B@deadbeef"},
        "extra_field": {**contract, "note": "extra"},
        "missing_field": {"prompt_version": 2, "typed": contract["typed"]},
    }
    for name, doc in bad_cases.items():
        try:
            worker.validate_decision(doc)
            ok = False
        except worker.ModelIntegrityError:
            ok = True
        check(f"decision_contract_rejects_{name}", ok)

    config = {
        "architectures": ["Qwen3_5ForConditionalGeneration"],
        "text_config": {"layer_types": ["linear_attention"] * 18 + ["full_attention"] * 6},
        "vision_config": {"depth": 12, "patch_size": 16, "spatial_merge_size": 2},
    }
    worker.validate_config(config)
    worker.validate_config({**config, "text_config": {
        "layer_types": ["full_attention"] + ["linear_attention"] * 18 + ["full_attention"] * 5}})
    check("config_contract_accepts_any_layer_order_with_18_plus_6", True)
    for name, doc in {
        "architecture": {**config, "architectures": ["Qwen3_5ForCausalLM"]},
        "linear_layers": {**config, "text_config": {"layer_types": ["linear_attention"] * 17 + ["full_attention"] * 7}},
        "depth": {**config, "vision_config": {**config["vision_config"], "depth": 11}},
        "patch_size": {**config, "vision_config": {**config["vision_config"], "patch_size": 14}},
        "merge": {**config, "vision_config": {**config["vision_config"], "spatial_merge_size": 3}},
    }.items():
        try:
            worker.validate_config(doc)
            ok = False
        except worker.ModelIntegrityError:
            ok = True
        check(f"config_contract_rejects_{name}", ok)
    check("manifest_pins_seven_files", len(worker.MODEL_FILES) == 7, str(sorted(worker.MODEL_FILES)))
    check("manifest_pins_exact_sizes",
          worker.MODEL_FILES["model.safetensors"][0] == 1706030528
          and worker.MODEL_FILES["decision.json"][0] == 240
          and worker.MODEL_FILES["config.json"][0] == 10613)
    check("checkpoint_commit_pinned", worker.CHECKPOINT_COMMIT == "209dd164ddc8a203674cd15394a6aadb5896f960")
    check("decision_contract_pins_start", worker.DECISION_CONTRACT["start"].startswith("Qwen/Qwen3.5-0.8B@"))

    with tempfile.TemporaryDirectory() as tmp:
        empty = Path(tmp) / "empty"
        empty.mkdir()
        proc = subprocess.run([sys.executable, str(WORKER_PATH), "--verify-only", "--model-dir", str(empty)],
                              capture_output=True, text=True, timeout=60)
        doc = json.loads(proc.stdout.strip().splitlines()[-1]) if proc.stdout.strip() else {}
        check("verify_only_missing_files_exit_4",
              proc.returncode == 4 and doc.get("ok") is False and doc.get("code") == "MODEL_NOT_INSTALLED",
              f"rc={proc.returncode} {doc}")
        partial = Path(tmp) / "partial"
        partial.mkdir()
        (partial / "model.safetensors").write_bytes(b"not the weights")
        proc = subprocess.run([sys.executable, str(WORKER_PATH), "--verify-only", "--model-dir", str(partial)],
                              capture_output=True, text=True, timeout=60)
        doc = json.loads(proc.stdout.strip().splitlines()[-1]) if proc.stdout.strip() else {}
        check("verify_only_tampered_size_exit_4",
              proc.returncode == 4 and doc.get("code") == "MODEL_NOT_INSTALLED"
              and "model.safetensors" in doc.get("error", ""), str(doc)[:200])
        proc = subprocess.run([sys.executable, str(WORKER_PATH), "--model-dir", str(partial)],
                              capture_output=True, text=True, timeout=60, input="")
        doc = json.loads(proc.stdout.strip().splitlines()[-1]) if proc.stdout.strip() else {}
        check("startup_refuses_bundle_exit_4",
              proc.returncode == 4 and doc.get("code") == "MODEL_NOT_INSTALLED", f"rc={proc.returncode}")
        if (LIVE_MODEL / "model.safetensors").is_file():
            tampered = Path(tmp) / "tampered"
            tampered.mkdir()
            for name in worker.MODEL_FILES:
                source = LIVE_MODEL / name
                if name == "decision.json":
                    tampered_doc = dict(worker.DECISION_CONTRACT)
                    tampered_doc["prompt_version"] = 3
                    (tampered / name).write_text(json.dumps(tampered_doc), encoding="utf-8")
                elif source.is_file():
                    os.symlink(source, tampered / name)
            proc = subprocess.run([sys.executable, str(WORKER_PATH), "--verify-only", "--model-dir", str(tampered)],
                                  capture_output=True, text=True, timeout=180)
            doc = json.loads(proc.stdout.strip().splitlines()[-1]) if proc.stdout.strip() else {}
            check("verify_only_tampered_decision_json_exit_4",
                  proc.returncode == 4 and doc.get("code") == "MODEL_NOT_INSTALLED"
                  and "decision.json" in doc.get("error", ""), str(doc)[:200])
            proc = subprocess.run([sys.executable, str(WORKER_PATH), "--verify-only", "--model-dir", str(LIVE_MODEL)],
                                  capture_output=True, text=True, timeout=180)
            doc = json.loads(proc.stdout.strip().splitlines()[-1]) if proc.stdout.strip() else {}
            check("verify_only_accepts_verified_bundle",
                  proc.returncode == 0 and doc.get("verified") is True and doc.get("files_verified") == 7,
                  str(doc)[:160])
        else:
            check("live_bundle_tamper_check_skipped", True, "bundle absent")


def test_safe_asset_paths(worker) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "assets"
        (root / "sub").mkdir(parents=True)
        image = root / "sub" / "photo.png"
        image.write_bytes(make_png_bytes())
        (Path(tmp) / "outside.png").write_bytes(make_png_bytes())
        check("relative_path_inside_root_reads",
              worker.read_safe_asset_path("sub/photo.png", [root]) == image.read_bytes())
        for name, path in {
            "absolute": str(image),
            "parent_escape": "../outside.png",
            "dot_component": "./sub/photo.png",
            "empty_component": "sub//photo.png",
            "home_prefix": "~/.ssh/id_rsa",
            "backslash": "sub\\photo.png",
        }.items():
            try:
                worker.read_safe_asset_path(path, [root])
                ok = False
            except worker.RequestError:
                ok = True
            check(f"asset_path_rejects_{name}", ok)
        try:
            worker.read_safe_asset_path("sub/photo.png", [])
            ok = False
        except worker.RequestError:
            ok = True
        check("asset_path_disabled_without_root", ok)
        try:
            worker.read_safe_asset_path("sub/missing.png", [root])
            ok = False
        except worker.RequestError:
            ok = True
        check("asset_path_missing_file_refused", ok)



def test_worker_hardening(worker) -> None:
    """Advisory 5: decode_base64 enforces MAX_ASSET_BYTES and softmax/answer_for reject non-finite values."""
    max_encoded = 4 * ((worker.MAX_ASSET_BYTES + 2) // 3) + 4
    try:
        worker.decode_base64("A" * (max_encoded + 8))
        ok = False
    except worker.RequestError:
        ok = True
    check("decode_base64_rejects_oversized_encoded_length", ok)
    oversized = base64.b64encode(b"\x00" * (worker.MAX_ASSET_BYTES + 1)).decode("ascii")
    try:
        worker.decode_base64(oversized)
        ok = False
    except worker.RequestError:
        ok = True
    check("decode_base64_rejects_decoded_over_limit", ok)
    tiny = base64.b64encode(b"hi").decode("ascii")
    check("decode_base64_accepts_payload_under_limit",
          worker.decode_base64("data:image/png;base64," + tiny) == b"hi")
    for name, logits in {
        "nan": [0.0, float("nan")],
        "pos_inf": [0.0, float("inf")],
        "neg_inf": [float("-inf"), 1.0],
    }.items():
        try:
            worker.softmax(logits)
            ok = False
        except worker.ForwardError:
            ok = True
        check(f"softmax_rejects_{name}_logits", ok)
    check("softmax_normalises_finite_logits",
          abs(sum(worker.softmax([0.0, 0.0])) - 1.0) < 1e-12)
    policy = worker.normalize_policy(None)
    question = {"id": "sharp", "kind": "noul", "options": ["false", "true"]}
    for name, probabilities in {
        "nan_probability": [0.5, float("nan")],
        "infinite_probability": [0.5, float("inf")],
        "negative_infinite_probability": [float("-inf"), 0.5],
    }.items():
        try:
            worker.answer_for(question, probabilities, policy)
            ok = False
        except worker.ForwardError:
            ok = True
        check(f"answer_for_rejects_{name}", ok)

def test_cpp_compile() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    clang = shutil.which("clang++")
    check("clang_available", clang is not None)
    if clang is None:
        return
    flags = ["-std=c++17", "-O2", "-fno-fast-math", "-fobjc-arc", "-Wall", "-Wextra",
             "-Wno-unused-parameter", "-I", str(ROOT / "src")]
    for source in (ENGINE_MM, MODEL_MANAGER_MM, MODELS_CLI_MM, PLATFORM_CPP):
        obj = OUT_DIR / (source.stem + ".o")
        proc = subprocess.run([clang, *flags, "-c", str(source), "-o", str(obj)],
                              capture_output=True, text=True, timeout=300)
        warnings = [line for line in (proc.stderr or "").splitlines() if "warning:" in line]
        check(f"cpp_compiles_{source.name}",
              proc.returncode == 0 and not warnings,
              (proc.stderr or "")[-300:] if proc.returncode != 0 else "; ".join(warnings[:3]))
    header = ENGINE_H.read_text(encoding="utf-8")
    check("engine_header_plain_cpp17",
          "#pragma once" in header and "#import" not in header and "@interface" not in header
          and "Foundation" not in header)
    check("engine_header_declares_pause_gate", "set_interactive_scrubbing" in header)
    check("engine_header_declares_builder", "class DecisionRequestBuilder" in header)
    check("engine_header_declares_decision_log", "struct DecisionLog" in header)


def test_contract_parity(worker) -> None:
    header = ENGINE_H.read_text(encoding="utf-8")
    manager = MODEL_MANAGER_MM.read_text(encoding="utf-8")
    manager_h = MODEL_MANAGER_H.read_text(encoding="utf-8")
    cli = MODELS_CLI_MM.read_text(encoding="utf-8")
    engine = ENGINE_MM.read_text(encoding="utf-8")

    def number(pattern: str, text: str) -> float:
        match = re.search(pattern, text)
        return float(match.group(1)) if match else float("nan")

    check("band_low_parity", number(r"kNoUlReviewLow\s*=\s*([0-9.]+)", header) == worker.NOUL_REVIEW_LOW)
    check("band_high_parity", number(r"kNoUlReviewHigh\s*=\s*([0-9.]+)", header) == worker.NOUL_REVIEW_HIGH)
    check("min_confidence_parity",
          number(r"kRouteMinConfidence\s*=\s*([0-9.]+)", header) == worker.ROUTE_MIN_CONFIDENCE)
    check("checkpoint_commit_parity",
          worker.CHECKPOINT_COMMIT in header and worker.CHECKPOINT_COMMIT in manager)
    check("model_id_and_backend_in_catalog",
          '"hs-decide-1-flash"' in manager and '"mlx-q8"' in manager
          and '"GPU_MLX"' in manager and '"Apache-2.0"' in manager
          and '"decisional_cull"' in manager)
    for name, (_size, digest) in worker.MODEL_FILES.items():
        check(f"manifest_digest_in_catalog_{name}", digest in manager)
    check("required_entries_listed_in_catalog",
          all(f'"{name}"' in manager for name in worker.MODEL_FILES))
    check("worker_paths_are_relative",
          "tools/decide_worker.py" in engine and "decide_worker.py" in manager)
    check("catalog_lists_required_entries_in_spec",
          '"model.safetensors",' in manager and '"chat_template.jinja"}' in manager)
    check("impossible_record_present", IMPOSSIBLE_MD.is_file()
          and "chunked gated-delta recurrence" in IMPOSSIBLE_MD.read_text(encoding="utf-8")
          and "451 of 453" in IMPOSSIBLE_MD.read_text(encoding="utf-8"))
    check("catalog_help_names_mlx_model", "hs-decide-1-flash" in cli)
    check("install_preflight_requires_mlx_python",
          "default_mlx_python()" in manager and "default_mlx_python" in manager_h
          and "BLAZINGTABLE_DECIDE_PYTHON" in manager)
    check("engine_fail_loud_code_present",
          'format_model_not_installed_error' in engine and '"MODEL_NOT_INSTALLED"' in engine)
    check("engine_has_no_legacy_fallback", "CoreML" not in engine and "VNGenerate" not in engine)


def test_no_workstation_paths() -> None:
    needles = ["/" + "Users/", "/" + "Volumes/"]
    files = [WORKER_PATH, ENGINE_H, ENGINE_MM, MODEL_MANAGER_H, MODEL_MANAGER_MM, MODELS_CLI_MM,
             IMPOSSIBLE_MD, Path(__file__).resolve()]
    offenders = []
    for path in files:
        if not path.is_file():
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        for needle in needles:
            if needle in text:
                offenders.append(str(path.relative_to(ROOT)))
    check("zero_absolute_workstation_paths", not offenders, ", ".join(sorted(set(offenders))))


def test_comment_gate() -> None:
    script = ROOT / "scripts" / "check_comment_gate.py"
    if not script.is_file():
        check("comment_gate_script_present", False)
        return
    spec = importlib.util.spec_from_file_location("comment_gate", script)
    gate = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(gate)
    new_files = [WORKER_PATH, ENGINE_H, ENGINE_MM, Path(__file__).resolve()]
    edited_files = [MODEL_MANAGER_H, MODEL_MANAGER_MM, MODELS_CLI_MM]
    violations = []
    for path in new_files:
        if path.suffix not in (".py", ".h", ".mm"):
            continue
        text = path.read_text(encoding="utf-8")
        added = set(range(1, len(text.splitlines()) + 1))
        for line, body in gate.evaluate_file(str(path.relative_to(ROOT)), text, added):
            violations.append(f"{path.name}:{line}: {body[:60]}")
    for path in edited_files:
        rel = str(path.relative_to(ROOT))
        diff = subprocess.run(["git", "diff", "-U0", "main", "--", rel], cwd=ROOT,
                              capture_output=True, text=True, check=False)
        if diff.returncode != 0:
            continue
        added = set()
        for row in diff.stdout.splitlines():
            hit = re.match(r"@@ -\d+(?:,\d+)? \+(\d+)(?:,(\d+))? @@", row)
            if hit:
                start = int(hit.group(1))
                added.update(range(start, start + int(hit.group(2) or 1)))
        text = path.read_text(encoding="utf-8")
        for line, body in gate.evaluate_file(rel, text, added):
            violations.append(f"{path.name}:{line}: {body[:60]}")
    check("new_files_pass_comment_gate", not violations, "; ".join(violations[:4]))


LIVE_REQUEST = {
    "state": {"photo": "img-0",
              "camera": "Sony A7 II (ILCE-7M2), RAW rendered to sRGB thumbnail",
              "telemetry": {"width": 512, "height": 342, "laplacian_var": 452.8, "luma_mean": 51.1,
                            "luma_std": 52.0, "highlight_clip_pct": 0.0, "shadow_clip_pct": 12.3}},
    "questions": {
        "blur": {"type": "noul",
                 "instructions": "Is the photo blurred by camera shake or missed focus? Judge the image itself, not the telemetry.",
                 "criteria": {"true": "the photo is soft, out of focus, or smeared by motion blur",
                              "false": "the photo has crisp focus and sharp detail"}},
        "underexposed": {"type": "noul",
                         "instructions": "Is the photo underexposed by at least one stop (too dark, shadow detail crushed)?"},
    },
    "assets": {"img-0": {"type": "image", "path": "512/_DSC2001.jpg"}},
}


def run_live_worker_smoke(worker) -> None:
    commands = [
        {"cmd": "ping"},
        {"cmd": "infer", "request": LIVE_REQUEST},
        {"cmd": "status"},
        {"cmd": "evict"},
        {"cmd": "infer", "request": LIVE_REQUEST, "fast": True},
        {"cmd": "shutdown"},
    ]
    proc = subprocess.run(
        [str(LIVE_PYTHON), "-u", str(WORKER_PATH), "--model-dir", str(LIVE_MODEL),
         "--asset-root", str(LIVE_ROOT / "thumbs")],
        input="\n".join(json.dumps(command) for command in commands) + "\n",
        capture_output=True, text=True, timeout=900, cwd=str(ROOT))
    lines = [json.loads(line) for line in proc.stdout.strip().splitlines() if line.strip()]
    check("live_worker_exit_zero", proc.returncode == 0, (proc.stderr or "")[-300:])
    ready = [line for line in lines if line.get("ready")]
    check("live_worker_ready_line",
          len(ready) == 1 and ready[0]["bits"] == 8 and 1100.0 < ready[0]["weights_mb"] < 1200.0,
          str(ready[0]) if ready else "no ready line")
    pongs = [line for line in lines if line.get("pong")]
    check("live_worker_ping",
          len(pongs) == 1 and pongs[0]["checkpoint_commit"] == worker.CHECKPOINT_COMMIT
          and pongs[0]["prompt_version"] == 2)
    infers = [line for line in lines if line.get("ok") and "answers" in line]
    check("live_worker_two_infers", len(infers) == 2, str(len(infers)))
    if len(infers) == 2:
        first, second = infers
        check("live_infer_zero_output_tokens",
              first["usage"]["output_tokens"] == 0 and second["usage"]["output_tokens"] == 0)
        check("live_infer_512_and_fast_384",
              first["long_side"] == 512 and second["long_side"] == 384,
              f"{first['long_side']}/{second['long_side']}")
        check("live_infer_image_tokens_176_and_96",
              first["usage"]["image_tokens"] == 176 and second["usage"]["image_tokens"] == 96,
              f"{first['usage']['image_tokens']}/{second['usage']['image_tokens']}")
        check("live_infer_q8_weights_and_latency",
              1100.0 < first["weights_mb"] < 1200.0 and first["latency_ms"] > 20.0
              and first["peak_metal_mb"] > 1000.0,
              f"w={first['weights_mb']} ms={first['latency_ms']} peak={first['peak_metal_mb']}")
        p_blur = first["answers"]["blur"]["noul"]
        p_under = first["answers"]["underexposed"]["noul"]
        check("live_infer_noul_probabilities_in_range",
              0.0 < p_blur < 1.0 and 0.0 < p_under < 1.0, f"{p_blur:.4f}/{p_under:.4f}")
        check("live_infer_distribution_sums_to_one",
              abs(sum(first["distributions"]["blur"].values()) - 1.0) < 1e-6)
        check("live_infer_route_consistent_with_band",
              all((route["route"] == "review") == route["unresolved"] for route in first["routes"].values()))
        check("live_infer_commit_and_prompt_version",
              first["checkpoint_commit"] == worker.CHECKPOINT_COMMIT and first["prompt_version"] == 2)
    evicts = [line for line in lines if line.get("evicted")]
    check("live_worker_evict_frees_weights",
          len(evicts) == 1 and evicts[0]["freed_mb"] > 1000.0 and evicts[0]["resident"] is False,
          str(evicts[:1]))
    statuses = [line for line in lines if "requests" in line and line.get("ok") and "resident" in line]
    check("live_worker_status_counts",
          len(statuses) == 1 and statuses[0]["requests"] == 1 and statuses[0]["output_tokens_total"] == 0,
          str(statuses[:1])[:200])


def run_live_render_parity(worker) -> None:
    if not (LIVE_MODEL / "serving" / "hindsight_decision" / "typed.py").is_file():
        check("live_render_parity_skipped", True, "serving package absent")
        return
    script = OUT_DIR / "p21_render_parity.py"
    script.write_text(RENDER_PARITY_SCRIPT.replace("__WORKER__", str(WORKER_PATH))
                      .replace("__ROOT__", str(ROOT)), encoding="utf-8")
    proc = subprocess.run([str(LIVE_PYTHON), str(script)], capture_output=True, text=True,
                          timeout=600, cwd=str(ROOT))
    payload = {}
    for line in (proc.stdout or "").strip().splitlines():
        if line.startswith("{"):
            payload = json.loads(line)
    check("live_render_parity_runs", proc.returncode == 0 and bool(payload), (proc.stderr or "")[-300:])
    if payload:
        check("live_render_ids_match_serving", payload.get("ids_equal") is True, str(payload))
        check("live_render_slots_match_serving", payload.get("slots_equal") is True)
        check("live_classifier_rows_528", payload.get("cls_ids") == 528, str(payload.get("cls_ids")))
        check("live_render_tokens_expected",
              payload.get("tokens", 0) > 400 and payload.get("image_tokens") == 176, str(payload))


RENDER_PARITY_SCRIPT = r'''import base64, importlib.util, json, sys
from dataclasses import replace
from pathlib import Path
sys.path.insert(0, "/tmp/bt-p21-step0/hf_model/serving")
sys.path.insert(0, "__ROOT__")
from transformers import AutoProcessor, AutoTokenizer
from hindsight_decision import images as hi, prompt as hp
spec = importlib.util.spec_from_file_location("decide_worker", "__WORKER__")
dw = importlib.util.module_from_spec(spec)
spec.loader.exec_module(dw)
model_dir = Path("/tmp/bt-p21-step0/hf_model")
tokenizer = AutoTokenizer.from_pretrained(model_dir)
processor = AutoProcessor.from_pretrained(model_dir)
settings = hp.load_settings(model_dir)
imgset = hi.load_image_settings(model_dir, tokenizer)
thumb = Path("/tmp/bt-p21-step0/thumbs/512/_DSC2001.jpg")
request = {
    "state": {"photo": "img-0", "camera": "Sony A7 II (ILCE-7M2), RAW rendered to sRGB thumbnail",
              "telemetry": {"width": 512, "height": 342, "laplacian_var": 452.8, "luma_mean": 51.1,
                            "luma_std": 52.0, "highlight_clip_pct": 0.0, "shadow_clip_pct": 12.3}},
    "questions": {
        "blur": {"type": "noul",
                 "instructions": "Is the photo blurred by camera shake or missed focus? Judge the image itself, not the telemetry.",
                 "criteria": {"true": "the photo is soft, out of focus, or smeared by motion blur",
                              "false": "the photo has crisp focus and sharp detail"}},
        "underexposed": {"type": "noul",
                         "instructions": "Is the photo underexposed by at least one stop (too dark, shadow detail crushed)?"},
    },
    "assets": {"img-0": {"type": "image", "data_base64": base64.b64encode(thumb.read_bytes()).decode()}},
}
req = hi.VisionRequest.model_validate(request)
text = hi.render_text(tokenizer, req, settings, imgset)
loaded = {name: hi.load_image(asset, imgset) for name, asset in req.assets.items()}
prepared = {name: hi.prepare_loaded(image, 512) for name, image in loaded.items()}
plan = hi.build_render(text, replace(imgset, long_side=512), prepared)
out = processor.image_processor(images=plan.images, return_tensors="pt")
grid = out["image_grid_thw"]
rows = grid.tolist() if hasattr(grid, "tolist") else list(grid)
ntok = [int(t) * int(h) * int(w) // 4 for (t, h, w) in rows]
ids = list(plan.rendered.ids)
pad = imgset.image_pad
expanded, pad_positions, k = [], [], 0
for token in ids:
    if token == pad:
        pad_positions.append(len(expanded))
        expanded.extend([pad] * ntok[k])
        k += 1
    else:
        expanded.append(token)
pads = [index for index, token in enumerate(ids) if token == pad]
def expand_index(index):
    return index + sum(n - 1 for p, n in zip(pads, ntok) if p < index)
slots = [expand_index(question.slot) for question in plan.rendered.questions]
class Stub:
    pass
stub = Stub()
stub.tokenizer = tokenizer
stub.image_processor = processor.image_processor
stub.table = dw.CodeTable(tokenizer)
stub.cls_ids = dw.classifier_ids(tokenizer)
stub.vision_ids = tuple(int(v) for v in tokenizer.convert_tokens_to_ids(list(dw.VISION_TOKENS)))
stub.asset_roots = []
prepared_req = dw.prepare_inputs(stub, request, 512)
print(json.dumps({"ids_equal": prepared_req["ids"] == expanded,
                  "slots_equal": prepared_req["slots"] == slots,
                  "tokens": len(expanded),
                  "image_tokens": prepared_req["image_tokens"],
                  "cls_ids": len(stub.cls_ids)}))
'''


def run_live_cpp_engine_smoke() -> None:
    clang = shutil.which("clang++")
    if clang is None:
        check("cpp_engine_smoke_skipped_without_clang", True)
        return
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    source_path = OUT_DIR / "e2e_p21.cpp"
    source_path.write_text(E2E_SOURCE, encoding="utf-8")
    flags = ["-std=c++17", "-O2", "-fno-fast-math", "-fobjc-arc", "-Wall", "-Wextra",
             "-Wno-unused-parameter", "-I", str(ROOT / "src")]
    build = subprocess.run([clang, *flags, "-c", str(source_path), "-o", str(OUT_DIR / "e2e_p21.o")],
                           capture_output=True, text=True, timeout=300)
    check("cpp_e2e_compiles", build.returncode == 0, (build.stderr or "")[-300:])
    if build.returncode != 0:
        return
    link = subprocess.run([clang, str(OUT_DIR / "e2e_p21.o"), str(OUT_DIR / "decisional_engine.o"),
                           str(OUT_DIR / "model_manager.o"), str(OUT_DIR / "platform_compat.o"),
                           "-framework", "Foundation", "-lcompression",
                           "-o", str(OUT_DIR / "e2e_p21")],
                          capture_output=True, text=True, timeout=300)
    check("cpp_e2e_links", link.returncode == 0, (link.stderr or "")[-300:])
    if link.returncode != 0:
        return
    proc = subprocess.run([str(OUT_DIR / "e2e_p21")], capture_output=True, text=True, timeout=900,
                          cwd=str(ROOT))
    out = proc.stdout or ""
    check("cpp_e2e_exit_zero", proc.returncode == 0, ((proc.stderr or "") + out)[-300:])
    check("cpp_e2e_answers_three_questions",
          '"id":"blur"' in out and '"id":"keeper"' in out and '"id":"underexposed"' in out)
    check("cpp_e2e_zero_output_tokens", '"output_tokens":0' in out)
    check("cpp_e2e_choice_with_embedded_images",
          '"choice":"crop_A"' in out or '"choice":"crop_B"' in out, out[-300:])
    check("cpp_e2e_pause_gate_defers_inference", "code=DECISION_PAUSED" in out)
    check("cpp_e2e_evict_and_reload", "after evict resident=0" in out and "reload infer ok" in out)
    check("cpp_e2e_stop_is_clean", "stopped running=0" in out)
    check("cpp_e2e_route_and_thresholds_logged",
          '"threshold":{"low":0.35,"high":0.65,"min_confidence":0}' in out
          and '"reason":"noul_' in out)


E2E_SOURCE = r'''#include "silicon/decisional_engine.h"
#include <cstdio>
#include <string>
#include <vector>

int main() {
  using namespace bt;
  DecisionalEngine::Config cfg;
  cfg.model_dir = "/tmp/bt-p21-step0/hf_model";
  cfg.helper_python = "/tmp/bt-p21-step0/venv/bin/python";
  cfg.helper_script = "tools/decide_worker.py";
  cfg.asset_root = "/tmp/bt-p21-step0/thumbs";
  std::string err;
  auto& engine = DecisionalEngine::shared();
  if (!engine.start(cfg, err)) { std::printf("START FAILED: %s\n", err.c_str()); return 1; }
  std::string pong;
  if (!engine.ping(pong, err)) { std::printf("PING FAILED %s\n", err.c_str()); return 1; }
  DecisionRequestBuilder b(
      R"({"photo":"img-0","camera":"Sony A7 II (ILCE-7M2), RAW rendered to sRGB thumbnail",)"
      R"("telemetry":{"width":512,"height":342,"laplacian_var":452.8,"luma_mean":51.1,"luma_std":52.0,)"
      R"("highlight_clip_pct":0.0,"shadow_clip_pct":12.3}})");
  b.add_image_path("img-0", "512/_DSC2001.jpg");
  b.add_noul("blur",
             "Is the photo blurred by camera shake or missed focus? Judge the image itself, not the telemetry.",
             "the photo has crisp focus and sharp detail",
             "the photo is soft, out of focus, or smeared by motion blur");
  b.add_score("keeper", "Rate the photo as a keeper for a client gallery on a 1 to 10 scale.",
              {"1 = reject", "2 = poor", "3 = below average", "4 = average", "5 = decent",
               "6 = good", "7 = strong", "8 = very good", "9 = excellent", "10 = portfolio-grade keeper"});
  b.add_noul("underexposed", "Is the photo underexposed by at least one stop (too dark, shadow detail crushed)?");
  DecisionRequest req;
  if (!b.ok() || !b.build(req, err)) { std::printf("BUILD FAILED: %s\n", b.error().c_str()); return 1; }
  DecisionOutcome out;
  if (!engine.infer(req, out)) { std::printf("INFER FAILED [%s] %s\n", out.code.c_str(), out.err.c_str()); return 1; }
  std::printf("log: %s\n", out.log.to_json().c_str());

  engine.set_interactive_scrubbing(true);
  DecisionOutcome paused;
  engine.infer(req, paused);
  std::printf("gate: code=%s\n", paused.code.c_str());
  engine.set_interactive_scrubbing(false);

  DecisionRequestBuilder crops(R"({"note":"Two candidate crops of the same frame: img-0 and img-1."})");
  crops.add_image_path("img-0", "512/_DSC2001.jpg");
  crops.add_image_path("img-1", "512/_DSC0631.jpg");
  crops.add_choice("best_crop",
                   "Which candidate crop has the best composition and a level horizon? Each option shows the candidate image. Choose none if none is usable.",
                   {{"crop_A", "img-0 candidate A"}, {"crop_B", "img-1 candidate B"}});
  DecisionRequest crop_req;
  if (!crops.ok() || !crops.build(crop_req, err)) { std::printf("CROP BUILD FAILED: %s\n", crops.error().c_str()); return 1; }
  DecisionOutcome crop_out;
  if (!engine.infer(crop_req, crop_out)) { std::printf("CROP INFER FAILED [%s] %s\n", crop_out.code.c_str(), crop_out.err.c_str()); return 1; }
  std::printf("crop log: %s\n", crop_out.log.to_json().c_str());

  if (!engine.evict(&err)) { std::printf("EVICT FAILED %s\n", err.c_str()); return 1; }
  std::printf("after evict resident=%d\n", engine.resident() ? 1 : 0);
  DecisionOutcome reload;
  if (!engine.infer(req, reload)) { std::printf("RELOAD INFER FAILED [%s] %s\n", reload.code.c_str(), reload.err.c_str()); return 1; }
  std::printf("reload infer ok latency=%.1f\n", reload.log.latency_ms);
  std::printf("status: %s\n", engine.status_json().c_str());
  engine.stop();
  std::printf("stopped running=%d\n", engine.running() ? 1 : 0);
  return 0;
}
'''


PIPE_PROBE_SOURCE = r'''#include "silicon/decisional_engine.h"
#include <csignal>
#include <cstdio>
#include <limits>
#include <string>

int main(int argc, char** argv) {
  using namespace bt;
  if (argc < 5) return 2;
  const std::string python = argv[1];
  const std::string script = argv[2];
  const std::string model_dir = argv[3];
  const std::string mode = argv[4];
  ::signal(SIGPIPE, SIG_DFL);
  auto& engine = DecisionalEngine::shared();
  std::string err;
  if (mode == "nan") {
    DecisionCalibration calibration;
    calibration.noul_low = std::numeric_limits<double>::quiet_NaN();
    calibration.noul_high = std::numeric_limits<double>::infinity();
    calibration.score_min_confidence = -std::numeric_limits<double>::infinity();
    calibration.choice_min_confidence = std::numeric_limits<double>::quiet_NaN();
    engine.set_calibration(calibration);
    const std::string status = engine.status_json();
    const bool clean = status.find("nan") == std::string::npos && status.find("inf") == std::string::npos;
    std::printf("status_clean=%d\n", clean ? 1 : 0);
    std::printf("last_log_empty=%d\n", engine.last_log().empty() ? 1 : 0);
    return clean ? 0 : 1;
  }
  DecisionalEngine::Config cfg;
  cfg.model_dir = model_dir;
  cfg.helper_python = python;
  cfg.helper_script = script;
  cfg.bits = 8;
  if (mode == "closed_stdin") {
    if (!engine.start(cfg, err)) {
      std::printf("start_ok=0 err=%s\n", err.c_str());
      return 3;
    }
    std::printf("start_ok=1\n");
    DecisionRequestBuilder builder(R"({"photo":"img-0"})");
    builder.add_image_base64("img-0", "aGk=");
    builder.add_noul("sharp", "Is the photo sharp?");
    DecisionRequest request;
    if (!builder.ok() || !builder.build(request, err)) {
      std::printf("build_ok=0 err=%s\n", builder.error().c_str());
      return 4;
    }
    DecisionOutcome outcome;
    const bool inferred = engine.infer(request, outcome);
    std::printf("infer_ok=%d code=%s err=%s\n", inferred ? 1 : 0, outcome.code.c_str(), outcome.err.c_str());
    std::printf("running_after=%d resident_after=%d\n", engine.running() ? 1 : 0, engine.resident() ? 1 : 0);
    const bool second = engine.infer(request, outcome);
    std::printf("second_infer_ok=%d code=%s\n", second ? 1 : 0, outcome.code.c_str());
    engine.stop();
    std::printf("survived=1\n");
    return inferred ? 1 : 0;
  }
  if (mode == "dead_child") {
    const bool started = engine.start(cfg, err);
    std::printf("start_ok=%d err=%s\n", started ? 1 : 0, err.c_str());
    engine.stop();
    std::printf("survived=1\n");
    return started ? 1 : 0;
  }
  return 5;
}
'''


def run_engine_pipe_probe() -> None:
    """B2/Advisory 4 probe: dead helper pipes answer EPIPE instead of SIGPIPE; NaN configs stay JSON."""
    clang = shutil.which("clang++")
    check("pipe_probe_clang_available", clang is not None)
    if clang is None:
        return
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    source_path = OUT_DIR / "pipe_probe.cpp"
    source_path.write_text(PIPE_PROBE_SOURCE, encoding="utf-8")
    flags = ["-std=c++17", "-O2", "-fno-fast-math", "-fobjc-arc", "-Wall", "-Wextra",
             "-Wno-unused-parameter", "-I", str(ROOT / "src")]
    build = subprocess.run([clang, *flags, "-c", str(source_path), "-o", str(OUT_DIR / "pipe_probe.o")],
                           capture_output=True, text=True, timeout=300)
    warnings = [line for line in (build.stderr or "").splitlines() if "warning:" in line]
    check("pipe_probe_compiles", build.returncode == 0 and not warnings,
          (build.stderr or "")[-300:] if build.returncode != 0 else "; ".join(warnings[:3]))
    if build.returncode != 0:
        return
    link = subprocess.run([clang, str(OUT_DIR / "pipe_probe.o"), str(OUT_DIR / "decisional_engine.o"),
                           str(OUT_DIR / "model_manager.o"), str(OUT_DIR / "platform_compat.o"),
                           "-framework", "Foundation", "-lcompression",
                           "-o", str(OUT_DIR / "pipe_probe")],
                          capture_output=True, text=True, timeout=300)
    check("pipe_probe_links", link.returncode == 0, (link.stderr or "")[-300:])
    if link.returncode != 0:
        return
    with tempfile.TemporaryDirectory(prefix="bt_pipe_probe_") as tmp:
        root = Path(tmp)
        closed_stdin = root / "closed_stdin.py"
        closed_stdin.write_text(
            "import os, sys, time\n"
            "os.close(0)\n"
            "sys.stdout.write('{\"ready\": true, \"bits\": 8, \"weights_mb\": 0.0}\\n')\n"
            "sys.stdout.flush()\n"
            "time.sleep(5)\n",
            encoding="utf-8")
        dead_child = root / "dead_child.py"
        dead_child.write_text("import sys\nsys.exit(0)\n", encoding="utf-8")
        cases = (
            ("nan", dead_child, ["status_clean=1", "last_log_empty=1"]),
            ("closed_stdin", closed_stdin,
             ["start_ok=1", "infer_ok=0", "write failed", "running_after=0", "resident_after=0",
              "second_infer_ok=0", "survived=1"]),
            ("dead_child", dead_child, ["start_ok=0", "survived=1"]),
        )
        for mode, script, needles in cases:
            proc = subprocess.run(
                [str(OUT_DIR / "pipe_probe"), sys.executable, str(script), str(root), mode],
                capture_output=True, text=True, timeout=120, cwd=str(ROOT))
            out = proc.stdout or ""
            detail = ((proc.stderr or "") + out)[-240:]
            check(f"pipe_probe_{mode}_survives_without_sigpipe", proc.returncode == 0, detail)
            for needle in needles:
                label = needle.replace("=", "_").replace(" ", "_")
                check(f"pipe_probe_{mode}_{label}", needle in out, detail)


def main() -> int:
    worker = load_worker()
    test_prompt_rendering(worker)
    test_embedded_image_mentions(worker)
    test_request_rules(worker)
    test_readout_math(worker)
    test_zero_token_contract(worker)
    test_manifest_and_tamper(worker)
    test_safe_asset_paths(worker)
    test_worker_hardening(worker)
    test_contract_parity(worker)
    test_no_workstation_paths()
    test_comment_gate()
    test_cpp_compile()
    run_engine_pipe_probe()
    live = LIVE_PYTHON.is_file() and (LIVE_MODEL / "model.safetensors").is_file() and LIVE_THUMB.is_file()
    check("live_model_bundle_present_or_skipped", True,
          "running live smoke" if live else "bundle absent; live smoke skipped")
    if live:
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        run_live_render_parity(worker)
        run_live_worker_smoke(worker)
        run_live_cpp_engine_smoke()
    print(f"\nP21 Wave 1 Track A: {PASS} passed, {FAIL} failed", flush=True)
    return 1 if FAIL else 0


if __name__ == "__main__":
    sys.exit(main())
